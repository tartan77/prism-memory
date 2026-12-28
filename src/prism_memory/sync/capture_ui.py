"""Installable local offline-capture PWA (stdlib only).

Serves a small installable web app on 127.0.0.1 that writes captures into the
same durable ``OfflineQueue`` used by the sync client. Capturing never needs a
remote network: the page shell is cached by a service worker, and if the local
capture server is temporarily unreachable the browser keeps a small local
outbox and retries the exact same event IDs when it is reachable again. The
optional "Sync now" button calls ``SyncClient.push_all`` only when the user
supplies a server URL and bearer token (tokens are never persisted).

Usage:
    python scripts/offline_capture_ui.py --queue runtime/offline_queue.sqlite
    prism capture-ui --queue runtime/offline_queue.sqlite --port 8765
"""
from __future__ import annotations

import json
import struct
import zlib
from datetime import datetime, timezone
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from prism_memory.sync.client import SyncClient, SyncPushError
from prism_memory.sync.queue import OfflineQueue

VALID_ACTIONS = ('reply_now', 'wait', 'decline', 'propose_time')
BUSY_ACTIVITIES = {'busy': 'meeting', 'free': 'free_time'}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _event_id(value: str | None, prefix: str) -> str:
    if value is None:
        return prefix + uuid4().hex
    if not isinstance(value, str):
        raise ValueError('event_id must be a string')
    value = value.strip()
    if not 1 <= len(value) <= 180 or any(ch in value for ch in ('\x00', '\n', '\r')):
        raise ValueError('event_id must be 1-180 characters without control characters')
    return value


def capture_message(
    queue: OfflineQueue,
    *,
    user_id: str,
    text: str,
    occurred_at: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('message text is required')
    payload = {
        'event_id': _event_id(event_id, 'ui-msg-'),
        'user_id': user_id,
        'text': text.strip(),
        'occurred_at': occurred_at or _now_iso(),
        'consent': True,
        'consent_scope': 'general',
        'sensitivity': 'general',
    }
    return queue.enqueue('message', payload)


def capture_action_observation(
    queue: OfflineQueue,
    *,
    user_id: str,
    relationship: str,
    action: str,
    busy_state: str = 'free',
    place: str = 'unknown',
    occurred_at: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    if action not in VALID_ACTIONS:
        raise ValueError('unsupported action label')
    relationship = relationship.strip()
    if not relationship:
        raise ValueError('relationship is required')
    if busy_state not in BUSY_ACTIVITIES:
        raise ValueError('busy_state must be busy or free')
    event_id = _event_id(event_id, 'ui-obs-')
    payload = {
        'event_id': event_id,
        'user_id': user_id,
        'recording_id': event_id,
        'media_start_s': 0,
        'duration_s': 30,
        'recording_start': occurred_at or _now_iso(),
        'activity': BUSY_ACTIVITIES[busy_state],
        'place': place.strip() or 'unknown',
        'context': {'relationship': relationship, 'busy_state': busy_state},
        'claims': [
            {
                'predicate': f'call_action_{relationship}',
                'value': action,
                'memory_type': 'behavioural',
                'source_class': 'user_action',
                'quality': 0.9,
            }
        ],
        'consent': True,
        'consent_scope': 'general',
        'sensitivity': 'general',
        'channel': 'perception',
    }
    return queue.enqueue('observation', payload)


@lru_cache(maxsize=2)
def _png_icon(size: int) -> bytes:
    """Generate a simple deterministic RGBA PNG icon without external packages."""
    if size not in (192, 512):
        raise ValueError('unsupported icon size')
    background = (23, 32, 42, 255)
    accent = (142, 230, 209, 255)
    core = (9, 19, 28, 255)
    rows = bytearray()
    center = size / 2.0
    outer = size * 0.34
    inner = size * 0.14
    for y in range(size):
        rows.append(0)  # PNG filter type 0
        dy = y - center + 0.5
        for x in range(size):
            dx = x - center + 0.5
            radius_sq = dx * dx + dy * dy
            if radius_sq <= inner * inner:
                color = core
            elif radius_sq <= outer * outer:
                color = accent
            else:
                color = background
            rows.extend(color)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack('>I', len(data))
            + kind
            + data
            + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    header = struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', header)
        + chunk(b'IDAT', zlib.compress(bytes(rows), 9))
        + chunk(b'IEND', b'')
    )


MANIFEST = {
    'name': 'PRISM Offline Capture',
    'short_name': 'PRISM Capture',
    'description': (
        'Installable offline-first capture for PRISM Memory: queue messages and '
        'action observations locally, then sync over an authenticated server.'
    ),
    'start_url': '/',
    'scope': '/',
    'display': 'standalone',
    'background_color': '#f4f6f7',
    'theme_color': '#17202a',
    'icons': [
        {
            'src': '/icons/icon-192.png',
            'sizes': '192x192',
            'type': 'image/png',
            'purpose': 'any maskable',
        },
        {
            'src': '/icons/icon-512.png',
            'sizes': '512x512',
            'type': 'image/png',
            'purpose': 'any maskable',
        },
    ],
}

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
<rect width="128" height="128" rx="24" fill="#17202a"/>
<circle cx="64" cy="64" r="38" fill="#8ee6d1"/>
<circle cx="64" cy="64" r="16" fill="#09131c"/>
</svg>
"""

SERVICE_WORKER = """const CACHE = 'prism-offline-capture-v1';
const SHELL = [
  '/',
  '/manifest.webmanifest',
  '/icon.svg',
  '/icons/icon-192.png',
  '/icons/icon-512.png'
];
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting())
  );
});
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(key => key !== CACHE).map(key => caches.delete(key)))
    ).then(() => self.clients.claim())
  );
});
self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.pathname.startsWith('/api/')) return;
  if (request.mode === 'navigate') {
    event.respondWith(
      fetch(request)
        .then(response => {
          const copy = response.clone();
          caches.open(CACHE).then(cache => cache.put('/', copy));
          return response;
        })
        .catch(() => caches.match('/').then(cached => cached || caches.match('/manifest.webmanifest')))
    );
    return;
  }
  event.respondWith(caches.match(request).then(cached => cached || fetch(request)));
});
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#17202a">
<title>PRISM offline capture</title>
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/icons/icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="PRISM Capture">
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#17202a}
section{border:1px solid #d5dbdb;border-radius:8px;padding:1rem;margin:1rem 0}
label{display:block;margin:.5rem 0 .2rem;font-weight:600}
input,select,textarea{width:100%;box-sizing:border-box;padding:.4rem;font:inherit}
button{margin:.5rem .4rem 0 0;padding:.5rem 1rem;font:inherit;cursor:pointer;border:1px solid #aab7b8;border-radius:6px;background:#fff}
button.primary{background:#17202a;color:#fff;border-color:#17202a}
button:disabled{opacity:.5;cursor:not-allowed}
pre{background:#f4f6f7;padding:.8rem;overflow:auto;white-space:pre-wrap;word-break:break-word}
.row{display:grid;grid-template-columns:1fr 1fr;gap:.8rem}
.note{color:#566573;font-size:.9rem}
.badge{display:inline-block;font-size:.8rem;padding:.15rem .5rem;border-radius:999px;border:1px solid #aab7b8;margin-left:.5rem}
.badge.online{background:#e8f8f2;border-color:#7cc7b2}
.badge.offline{background:#fdecea;border-color:#e0a39c}
.conflict{border:1px solid #e0c58c;background:#fffaf0;border-radius:6px;padding:.6rem;margin:.5rem 0}
.event{border-bottom:1px solid #e5e8e8;padding:.35rem 0;font-size:.9rem}
@media(max-width:620px){.row{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>PRISM offline capture <span id="net" class="badge">checking</span></h1>
<p class="note">Captures are stored locally in the durable queue and never require remote connectivity.
If the local capture server is unreachable, this page keeps a browser-local outbox and retries the
same event IDs later. Memory never authorizes actions. Sync is optional and owner-authenticated;
tokens are sent only for the sync request and are never persisted.</p>
<section>
<h2>Message</h2>
<label for="m_user">User ID</label><input id="m_user" value="demo-persona">
<label for="m_text">Text</label><textarea id="m_text" rows="3"></textarea>
<button class="primary" onclick="captureMessage()">Queue message offline</button>
</section>
<section>
<h2>Action observation</h2>
<div class="row">
<div><label for="a_user">User ID</label><input id="a_user" value="demo-persona"></div>
<div><label for="a_rel">Relationship</label><input id="a_rel" value="friend"></div>
<div><label for="a_action">Action</label><select id="a_action">
<option>reply_now</option><option>wait</option><option>decline</option><option>propose_time</option>
</select></div>
<div><label for="a_busy">Busy state</label><select id="a_busy">
<option>free</option><option>busy</option></select></div>
<div><label for="a_place">Place</label><input id="a_place" value="home"></div>
<div><label for="a_time">Occurred at (ISO, optional)</label><input id="a_time" placeholder="2026-12-25T10:00:00Z"></div>
</div>
<button class="primary" onclick="captureAction()">Queue action observation offline</button>
</section>
<section>
<h2>Queue</h2>
<div>
<button onclick="refresh()">Refresh status</button>
<button onclick="flushOutbox()">Flush local outbox (<span id="outbox-count">0</span>)</button>
<button onclick="exportSnapshot()">Export queue JSON</button>
<button id="install" disabled onclick="installApp()">Install app</button>
</div>
<div id="counts" class="note">Loading counts...</div>
<h3>Pending &amp; synced events</h3>
<div id="events" class="note">Loading...</div>
<h3>Conflicts needing review</h3>
<div id="conflicts" class="note">Loading...</div>
<button id="reopen-all" onclick="reopenConflicts(null)" disabled>Reopen all conflicts</button>
</section>
<section>
<h2>Sync</h2>
<label for="s_base">Sync server URL (optional)</label><input id="s_base" placeholder="http://127.0.0.1:8000">
<label for="s_token">Owner bearer token (optional)</label><input id="s_token" type="password" autocomplete="off">
<button class="primary" onclick="syncNow()">Sync now</button>
<pre id="status">Nothing synced in this session yet.</pre>
</section>
<script>
"use strict";
const OUTBOX_KEY = "prism.capture.outbox.v1";
let deferredInstall = null;

function readOutbox() {
  try {
    const value = JSON.parse(localStorage.getItem(OUTBOX_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch (e) {
    return [];
  }
}
function writeOutbox(items) {
  localStorage.setItem(OUTBOX_KEY, JSON.stringify(items));
  document.getElementById("outbox-count").textContent = String(items.length);
}
function addOutbox(item) {
  const items = readOutbox();
  items.push(item);
  writeOutbox(items);
}
function newId(prefix) {
  const raw = (window.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : Date.now().toString(36) + "-" + Math.random().toString(16).slice(2);
  return prefix + raw;
}
async function post(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
  } catch (e) {
    const err = new Error("local capture server unreachable");
    err.network = true;
    throw err;
  }
  let data = {};
  try { data = await response.json(); } catch (e) {}
  if (!response.ok) {
    const err = new Error(data.error || response.statusText || "request failed");
    err.network = false;
    throw err;
  }
  return data;
}
function setNetwork(online) {
  const badge = document.getElementById("net");
  badge.textContent = online ? "local server online" : "local server offline";
  badge.className = "badge " + (online ? "online" : "offline");
}
async function submitCapture(path, body) {
  try {
    await post(path, body);
    return true;
  } catch (e) {
    if (e.network) {
      addOutbox({path: path, body: body, created_at: new Date().toISOString()});
      return true;
    }
    alert(e.message);
    return false;
  }
}
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (cls) node.className = cls;
  return node;
}
function renderEvents(events) {
  const host = document.getElementById("events");
  host.textContent = "";
  if (!events.length) {
    host.appendChild(element("div", "No events yet.", "note"));
    return;
  }
  for (const item of events.slice().reverse().slice(0, 100)) {
    const row = element("div", "", "event");
    row.textContent = `${item.status} | ${item.kind} | ${item.occurred_at} | ${item.client_event_id}` +
      (item.last_error ? ` | error: ${item.last_error}` : "");
    host.appendChild(row);
  }
}
function renderConflicts(conflicts) {
  const host = document.getElementById("conflicts");
  host.textContent = "";
  document.getElementById("reopen-all").disabled = conflicts.length === 0;
  if (!conflicts.length) {
    host.appendChild(element("div", "No unresolved conflicts.", "note"));
    return;
  }
  for (const item of conflicts) {
    const box = element("div", "", "conflict");
    box.appendChild(element("strong", `${item.kind} | ${item.client_event_id}`));
    box.appendChild(element("div", item.last_error || "conflict", "note"));
    const payload = element("pre", JSON.stringify(item.payload, null, 2));
    box.appendChild(payload);
    const button = element("button", "Reopen this conflict");
    button.onclick = () => reopenConflicts([item.client_event_id]);
    box.appendChild(button);
    host.appendChild(box);
  }
}
async function refresh() {
  const outbox = readOutbox();
  document.getElementById("outbox-count").textContent = String(outbox.length);
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("status failed");
    const data = await response.json();
    setNetwork(true);
    const c = data.counts;
    document.getElementById("counts").textContent =
      `pending ${c.pending || 0} | conflict ${c.conflict || 0} | synced ${c.synced || 0} | total ${c.total || 0}` +
      ` | browser outbox ${outbox.length}`;
    renderEvents(data.events || []);
    renderConflicts(data.conflicts || []);
  } catch (e) {
    setNetwork(false);
    document.getElementById("events").textContent =
      "Local capture server is unreachable. Captures submitted now are held in the browser outbox.";
    document.getElementById("conflicts").textContent = "Conflicts unavailable while offline.";
    document.getElementById("reopen-all").disabled = true;
  }
}
async function flushOutbox() {
  const items = readOutbox();
  if (!items.length) {
    await refresh();
    return;
  }
  const remaining = [];
  let flushed = 0;
  for (let i = 0; i < items.length; i += 1) {
    try {
      await post(items[i].path, items[i].body);
      flushed += 1;
    } catch (e) {
      if (e.network) {
        remaining.push(...items.slice(i));
        break;
      }
      remaining.push(items[i]);
      document.getElementById("status").textContent = "Outbox item rejected: " + e.message;
    }
  }
  writeOutbox(remaining);
  document.getElementById("status").textContent =
    `Flushed ${flushed} browser outbox item(s); ${remaining.length} remaining.`;
  await refresh();
}
async function captureMessage() {
  const text = document.getElementById("m_text").value;
  if (!text.trim()) {
    alert("message text is required");
    return;
  }
  const body = {
    user_id: document.getElementById("m_user").value,
    text: text,
    occurred_at: new Date().toISOString(),
    event_id: newId("ui-msg-")
  };
  if (await submitCapture("/api/capture/message", body)) {
    document.getElementById("m_text").value = "";
    await refresh();
  }
}
async function captureAction() {
  const body = {
    user_id: document.getElementById("a_user").value,
    relationship: document.getElementById("a_rel").value,
    action: document.getElementById("a_action").value,
    busy_state: document.getElementById("a_busy").value,
    place: document.getElementById("a_place").value,
    occurred_at: document.getElementById("a_time").value || new Date().toISOString(),
    event_id: newId("ui-obs-")
  };
  if (await submitCapture("/api/capture/action", body)) {
    document.getElementById("a_time").value = "";
    await refresh();
  }
}
async function reopenConflicts(ids) {
  try {
    await post("/api/conflicts/reopen", {client_event_ids: ids});
    await refresh();
  } catch (e) {
    alert(e.message);
  }
}
async function exportSnapshot() {
  try {
    const response = await fetch("/api/export?include_payload=true");
    if (!response.ok) throw new Error("export failed");
    const text = await response.text();
    const blob = new Blob([text], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "prism-offline-queue-" + new Date().toISOString().replace(/[:.]/g, "-") + ".json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  } catch (e) {
    document.getElementById("status").textContent =
      "Export requires the local capture server: " + e.message;
    await refresh();
  }
}
async function syncNow() {
  const tokenField = document.getElementById("s_token");
  try {
    const result = await post("/api/sync", {
      base_url: document.getElementById("s_base").value,
      token: tokenField.value
    });
    document.getElementById("status").textContent = JSON.stringify(result, null, 2);
  } catch (e) {
    document.getElementById("status").textContent = "Sync failed: " + e.message;
  } finally {
    tokenField.value = "";
    await refresh();
  }
}
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  deferredInstall = event;
  document.getElementById("install").disabled = false;
});
async function installApp() {
  if (!deferredInstall) return;
  deferredInstall.prompt();
  await deferredInstall.userChoice;
  deferredInstall = null;
  document.getElementById("install").disabled = true;
}
window.addEventListener("online", refresh);
window.addEventListener("offline", refresh);
refresh();
</script>
</body>
</html>
"""


def make_handler(queue: OfflineQueue):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep local console quiet
            return

        def _send(self, status: int, body: bytes, content_type: str, *, cache: str = 'no-store') -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: Any) -> None:
            self._send(status, json.dumps(value, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get('Content-Length') or 0)
            if length > 64 * 1024:
                raise ValueError('request too large')
            raw = self.rfile.read(length) if length else b'{}'
            value = json.loads(raw.decode('utf-8'))
            if not isinstance(value, dict):
                raise ValueError('JSON object required')
            return value

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ('/', '/index.html'):
                self._send(HTTPStatus.OK, PAGE.encode('utf-8'), 'text/html; charset=utf-8')
            elif path == '/manifest.webmanifest':
                self._send(
                    HTTPStatus.OK,
                    json.dumps(MANIFEST, ensure_ascii=False, indent=2).encode('utf-8'),
                    'application/manifest+json; charset=utf-8',
                )
            elif path == '/sw.js':
                self._send(HTTPStatus.OK, SERVICE_WORKER.encode('utf-8'), 'application/javascript; charset=utf-8')
            elif path == '/icon.svg':
                self._send(HTTPStatus.OK, ICON_SVG.encode('utf-8'), 'image/svg+xml; charset=utf-8')
            elif path in ('/icons/icon-192.png', '/icons/icon-512.png'):
                size = 192 if '192' in path else 512
                self._send(HTTPStatus.OK, _png_icon(size), 'image/png', cache='public, max-age=86400')
            elif path == '/api/status':
                self._json(HTTPStatus.OK, {
                    'counts': queue.counts(),
                    'pending': queue.pending(),
                    'conflicts': queue.conflicts(),
                    'events': queue.list_events(include_payload=False),
                })
            elif path == '/api/export':
                query = parse_qs(parsed.query)
                include = str(query.get('include_payload', ['true'])[0]).lower() not in ('0', 'false', 'no')
                self._json(HTTPStatus.OK, queue.export_snapshot(include_payload=include))
            else:
                self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})

        def do_POST(self):  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == '/api/capture/message':
                    item = capture_message(
                        queue,
                        user_id=str(body.get('user_id') or '').strip(),
                        text=body.get('text'),
                        occurred_at=body.get('occurred_at') or None,
                        event_id=body.get('event_id') or None,
                    )
                    self._json(HTTPStatus.OK, {'queued': item, 'counts': queue.counts()})
                elif path == '/api/capture/action':
                    item = capture_action_observation(
                        queue,
                        user_id=str(body.get('user_id') or '').strip(),
                        relationship=str(body.get('relationship') or ''),
                        action=str(body.get('action') or ''),
                        busy_state=str(body.get('busy_state') or 'free'),
                        place=str(body.get('place') or 'unknown'),
                        occurred_at=body.get('occurred_at') or None,
                        event_id=body.get('event_id') or None,
                    )
                    self._json(HTTPStatus.OK, {'queued': item, 'counts': queue.counts()})
                elif path == '/api/conflicts/reopen':
                    ids = body.get('client_event_ids')
                    if ids is not None and (
                        not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
                    ):
                        raise ValueError('client_event_ids must be a list of strings or null')
                    reopened = queue.reopen_conflicts(ids)
                    self._json(HTTPStatus.OK, {'reopened': reopened, 'counts': queue.counts()})
                elif path == '/api/sync':
                    base_url = str(body.get('base_url') or '').strip()
                    token = str(body.get('token') or '')
                    if not base_url or not token:
                        raise ValueError('base_url and token are required to sync')
                    client = SyncClient(queue, base_url, token, device_id='offline-capture-ui')
                    try:
                        result = client.push_all()
                    except SyncPushError as exc:
                        self._json(HTTPStatus.BAD_GATEWAY, {'error': str(exc), 'counts': queue.counts()})
                        return
                    self._json(HTTPStatus.OK, result)
                else:
                    self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})

    return Handler


def serve_capture_ui(queue: OfflineQueue, *, host: str = '127.0.0.1', port: int = 8765):
    server = ThreadingHTTPServer((host, port), make_handler(queue))
    return server


def run_capture_ui(queue_path: str = 'runtime/offline_queue.sqlite', *, host: str = '127.0.0.1', port: int = 8765) -> None:
    queue = OfflineQueue(queue_path)
    server = serve_capture_ui(queue, host=host, port=port)
    print(f'Offline capture PWA: http://{host}:{server.server_address[1]} (queue: {queue_path})')
    print('Installable in a local browser; captures remain local until an optional authenticated sync.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        queue.close()
