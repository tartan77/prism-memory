"""Minimal local offline-capture UI (stdlib only).

Serves a tiny HTML page on 127.0.0.1 that writes captures into the same durable
``OfflineQueue`` used by the sync client. Capturing never needs the network; the
optional "Sync now" button calls ``SyncClient.push_all`` only when the user
supplies a server URL and bearer token.

Usage:
    python scripts/offline_capture_ui.py --queue runtime/offline_queue.sqlite
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

from prism_memory.sync.client import SyncClient, SyncPushError
from prism_memory.sync.queue import OfflineQueue

VALID_ACTIONS = ('reply_now', 'wait', 'decline', 'propose_time')
BUSY_ACTIVITIES = {'busy': 'meeting', 'free': 'free_time'}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def capture_message(queue: OfflineQueue, *, user_id: str, text: str, occurred_at: str | None = None) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('message text is required')
    payload = {
        'event_id': 'ui-msg-' + uuid4().hex,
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
) -> dict[str, Any]:
    if action not in VALID_ACTIONS:
        raise ValueError('unsupported action label')
    relationship = relationship.strip()
    if not relationship:
        raise ValueError('relationship is required')
    if busy_state not in BUSY_ACTIVITIES:
        raise ValueError('busy_state must be busy or free')
    event_id = 'ui-obs-' + uuid4().hex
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


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PRISM offline capture</title>
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#17202a}
section{border:1px solid #d5dbdb;border-radius:8px;padding:1rem;margin:1rem 0}
label{display:block;margin:.5rem 0 .2rem;font-weight:600}
input,select,textarea{width:100%;box-sizing:border-box;padding:.4rem;font:inherit}
button{margin-top:.8rem;padding:.5rem 1rem;font:inherit;cursor:pointer}
pre{background:#f4f6f7;padding:.8rem;overflow:auto;white-space:pre-wrap}
.row{display:grid;grid-template-columns:1fr 1fr;gap:.8rem}
.note{color:#566573;font-size:.9rem}
</style>
</head>
<body>
<h1>PRISM offline capture</h1>
<p class="note">Captures are stored locally in the durable queue and never require connectivity.
Memory never authorizes actions. Sync is optional and owner-authenticated.</p>
<section>
<h2>Message</h2>
<label for="m_user">User ID</label><input id="m_user" value="demo-persona">
<label for="m_text">Text</label><textarea id="m_text" rows="3"></textarea>
<button onclick="captureMessage()">Queue message offline</button>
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
<button onclick="captureAction()">Queue action observation offline</button>
</section>
<section>
<h2>Queue</h2>
<button onclick="refresh()">Refresh status</button>
<label for="s_base">Sync server URL (optional)</label><input id="s_base" placeholder="http://127.0.0.1:8000">
<label for="s_token">Owner bearer token (optional)</label><input id="s_token" type="password">
<button onclick="syncNow()">Sync now</button>
<pre id="status">Loading...</pre>
</section>
<script>
async function post(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText); return j;
}
async function refresh(){document.getElementById('status').textContent=JSON.stringify(await (await fetch('/api/status')).json(),null,2);}
async function captureMessage(){
  try{await post('/api/capture/message',{user_id:m_user.value,text:m_text.value});m_text.value='';await refresh();}
  catch(e){alert(e.message);}
}
async function captureAction(){
  try{await post('/api/capture/action',{user_id:a_user.value,relationship:a_rel.value,action:a_action.value,busy_state:a_busy.value,place:a_place.value,occurred_at:a_time.value||null});a_time.value='';await refresh();}
  catch(e){alert(e.message);}
}
async function syncNow(){
  try{const j=await post('/api/sync',{base_url:s_base.value, token:s_token.value});s_token.value='';document.getElementById('status').textContent=JSON.stringify(j,null,2);}
  catch(e){alert(e.message);await refresh();}
}
refresh();
</script>
</body>
</html>
"""


def make_handler(queue: OfflineQueue):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep local console quiet
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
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
            if self.path in ('/', '/index.html'):
                self._send(HTTPStatus.OK, PAGE.encode('utf-8'), 'text/html; charset=utf-8')
            elif self.path == '/api/status':
                self._json(HTTPStatus.OK, {
                    'counts': queue.counts(),
                    'pending': queue.pending(),
                    'conflicts': queue.conflicts(),
                })
            else:
                self._json(HTTPStatus.NOT_FOUND, {'error': 'not found'})

        def do_POST(self):  # noqa: N802
            try:
                body = self._read_json()
                if self.path == '/api/capture/message':
                    item = capture_message(
                        queue,
                        user_id=str(body.get('user_id') or '').strip(),
                        text=body.get('text'),
                        occurred_at=body.get('occurred_at') or None,
                    )
                    self._json(HTTPStatus.OK, {'queued': item, 'counts': queue.counts()})
                elif self.path == '/api/capture/action':
                    item = capture_action_observation(
                        queue,
                        user_id=str(body.get('user_id') or '').strip(),
                        relationship=str(body.get('relationship') or ''),
                        action=str(body.get('action') or ''),
                        busy_state=str(body.get('busy_state') or 'free'),
                        place=str(body.get('place') or 'unknown'),
                        occurred_at=body.get('occurred_at') or None,
                    )
                    self._json(HTTPStatus.OK, {'queued': item, 'counts': queue.counts()})
                elif self.path == '/api/sync':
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
    print(f'Offline capture UI: http://{host}:{server.server_address[1]} (queue: {queue_path})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        queue.close()
