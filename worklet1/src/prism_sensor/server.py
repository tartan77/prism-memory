from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
from pathlib import Path
import secrets
import threading
import time
from typing import Annotated, Any, AsyncIterator, Callable
from urllib.parse import quote
import zlib

from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .ingest import compute_completeness_metrics, split_ingest_batch
from .ingest_store import IngestStore
from .pipeline import SensorPipeline
from .tls import ensure_tls_identity
from .ingest_store import WindowResultRow
from .window_processor import DisabledLLM, ProcessorConfig, WindowProcessor, iso_to_ms, summarize_result
from .semantic_interpretation import semantic_api_payload

logger = logging.getLogger("prism.hub.server")
MAX_DECOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_WRONG_PINS = 5
PIN_LOCKOUT_SECONDS = 60
WindowSeconds = Annotated[int, Query(ge=1, le=86_400)]


class PairRequest(BaseModel):
    device_ref: str
    pin: str


def _require_bearer(authorization: str | None, store: IngestStore) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization[7:].strip()
    dev_ref = store.verify_bearer_token(token)
    if dev_ref is None:
        raise HTTPException(status_code=403, detail="invalid bearer token")
    return dev_ref


def gunzip_limited(data: bytes) -> bytes:
    """Unpack without ever holding much more than the limit, however well the data was compressed."""
    out = bytearray()
    while True:
        unpacker = zlib.decompressobj(wbits=31)
        try:
            out += unpacker.decompress(data, MAX_DECOMPRESSED_BYTES + 1 - len(out))
        except zlib.error as exc:
            raise HTTPException(status_code=400, detail=f"invalid gzip body: {exc}") from exc
        if len(out) > MAX_DECOMPRESSED_BYTES:
            raise HTTPException(status_code=413, detail="decompressed payload too large")
        if not unpacker.eof:
            raise HTTPException(status_code=400, detail="invalid gzip body: truncated")
        data = unpacker.unused_data
        if not data:
            return bytes(out)


class PinGuard:
    """Checks the pairing PIN and pauses pairing after repeated wrong ones, so it cannot be guessed."""

    def __init__(self, pin: str) -> None:
        self._pin = pin.encode("utf-8")
        self._lock = threading.Lock()
        self._wrong = 0
        self._locked_until = 0.0

    def check(self, pin: str) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._locked_until:
                raise HTTPException(status_code=429, detail="too many wrong PINs; wait a minute and try again")
            if hmac.compare_digest(pin.strip().encode("utf-8", "replace"), self._pin):
                self._wrong = 0
                return
            self._wrong += 1
            if self._wrong >= MAX_WRONG_PINS:
                self._wrong = 0
                self._locked_until = now + PIN_LOCKOUT_SECONDS
        raise HTTPException(status_code=403, detail="invalid pairing PIN")


def _sse_event(row: WindowResultRow, processor: WindowProcessor, session_id: str) -> str:
    body = summarize_result(row, processor.pending_windows(row.session_id)) | {"session_id": session_id}
    return f"event: window_result\ndata: {json.dumps(body)}\n\n"


async def window_result_stream(
    store: IngestStore,
    processor: WindowProcessor,
    session_id: str,
    *,
    should_stop: Callable[[], Any],
    keepalive_seconds: float,
    public_session_id: str | None = None,
) -> AsyncIterator[str]:
    """Server-sent events: the latest saved window, then one event per newly saved window.

    session_id is the store's key; public_session_id is the phone's own name for it, if different.

    Listeners fire on the processor's worker thread, so rows are handed to this
    connection's queue with call_soon_threadsafe.
    """
    name = public_session_id or session_id
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[WindowResultRow] = asyncio.Queue()

    def on_result(sid: str, row: WindowResultRow) -> None:
        if sid == session_id:
            loop.call_soon_threadsafe(queue.put_nowait, row)

    unsubscribe = processor.add_listener(on_result)
    try:
        latest = store.latest_window_result(session_id)
        if latest is not None:
            yield _sse_event(latest, processor, name)
        while True:
            stop = should_stop()
            if asyncio.iscoroutine(stop):
                stop = await stop
            if stop:
                return
            try:
                row = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            yield _sse_event(row, processor, name)
    finally:
        unsubscribe()


def create_app(
    store: IngestStore,
    *,
    pairing_pin: str,
    hub_id: str = "prism-hub-local",
    tls_spki_sha256: str = "",
    processor: WindowProcessor | None = None,
) -> FastAPI:
    if processor is None:
        from perception_engine.interpreters.android.semantic.android_semantic_reasoner import AndroidSemanticReasoner

        processor = WindowProcessor(
            store,
            ProcessorConfig(),
            reasoner_factory=lambda sid: AndroidSemanticReasoner(llm_client=DisabledLLM()),
            llm_disabled=True,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await processor.start()
        try:
            yield
        finally:
            await processor.stop()

    app = FastAPI(title="PRISM Sensor Ingest Hub", version="1.0.0", lifespan=lifespan)
    app.state.processor = processor
    pin_guard = PinGuard(pairing_pin)

    def own_session(authorization: str | None, session_id: str) -> str:
        """The caller's session. A name used by another phone leads to the caller's own, separate session."""
        return store.claim_session(_require_bearer(authorization, store), session_id)

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "hub_id": hub_id,
            "schema_version": "prism.android.ingest.v1",
            "tls_spki_sha256": tls_spki_sha256,
            "llm": processor.llm_state,
        }

    @app.post("/api/v1/pair")
    def pair_device(req: PairRequest) -> dict[str, Any]:
        if not req.device_ref.strip():
            raise HTTPException(status_code=400, detail="device_ref is required")
        pin_guard.check(req.pin)
        token = secrets.token_urlsafe(32)
        store.register_device_token(req.device_ref.strip(), token)
        return {
            "hub_id": hub_id,
            "device_ref": req.device_ref.strip(),
            "token": token,
            "tls_spki_sha256": tls_spki_sha256,
        }

    @app.post("/api/v1/sensor/batches")
    async def ingest_batch(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        authed_device = _require_bearer(authorization, store)
        raw_bytes = await request.body()
        if len(raw_bytes) > MAX_DECOMPRESSED_BYTES:
            raise HTTPException(status_code=413, detail="payload too large")
        encoding = request.headers.get("content-encoding", "").strip().lower()
        if encoding == "gzip":
            raw_bytes = gunzip_limited(raw_bytes)
        try:
            batch = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, RecursionError) as exc:  # ValueError includes integers with too many digits
            raise HTTPException(status_code=400, detail=f"invalid JSON body: {exc}") from exc
        if not isinstance(batch, dict):
            raise HTTPException(status_code=400, detail="batch payload must be a JSON object")
        if batch.get("device_ref") and batch["device_ref"] != authed_device:
            raise HTTPException(status_code=403, detail="device_ref does not match authenticated token")

        try:
            events, rejected = split_ingest_batch(batch)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if rejected:
            logger.warning("rejected %d of %d events, first: %s", len(rejected), len(batch["events"]), next(iter(rejected.values())))
        res = store.persist_batch(batch, events)
        for session_key in res.session_keys:
            processor.notify(session_key)
        return {
            "status": "accepted",
            "batch_id": res.batch_id,
            "acked_event_ids": list(res.acked_event_ids),
            "duplicate_event_ids": list(res.duplicate_event_ids),
            "rejected_event_ids": list(rejected),
        }

    @app.get("/api/v1/sessions/{session_id}/windows")
    def get_windows(
        session_id: str,
        window_seconds: WindowSeconds = 30,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        key = own_session(authorization, session_id)
        events = store.load_session_events(key)
        windows = SensorPipeline(window_seconds=window_seconds).process(events)
        return {"session_id": session_id, "window_count": len(windows), "windows": windows}

    @app.get("/api/v1/sessions/{session_id}/completeness")
    def get_completeness(
        session_id: str,
        window_seconds: WindowSeconds = 30,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        key = own_session(authorization, session_id)
        events = store.load_session_events(key)
        windows = SensorPipeline(window_seconds=window_seconds).process(events)
        snapshot, dropped = store.load_session_metadata(key)
        report = compute_completeness_metrics(
            windows,
            availability_snapshot=snapshot,
            window_seconds=window_seconds,
            total_dropped_events=dropped,
        )
        return {"session_id": session_id, "completeness": report.to_dict()}

    @app.get("/api/v1/sessions/{session_id}/latest")
    def get_latest(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> Any:
        key = own_session(authorization, session_id)
        row = store.latest_window_result(key)
        if row is None:
            return Response(status_code=204)
        return summarize_result(row, processor.pending_windows(key)) | {"session_id": session_id}

    @app.get("/api/v1/sessions/{session_id}/stream")
    def stream_results(
        session_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> StreamingResponse:
        key = own_session(authorization, session_id)
        return StreamingResponse(
            window_result_stream(
                store,
                processor,
                key,
                public_session_id=session_id,
                should_stop=request.is_disconnected,
                keepalive_seconds=processor.config.stream_keepalive_seconds,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/sessions/{session_id}/results")
    def get_results(
        session_id: str,
        since: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        key = own_session(authorization, session_id)
        try:
            since_ms = iso_to_ms(since) if since else None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"invalid since timestamp: {exc}") from exc
        rows = store.list_window_results(key, since_ms=since_ms, limit=limit)
        progress = store.get_session_progress(key)
        return {
            "session_id": session_id,
            "late_event_count": progress.late_event_count if progress else 0,
            "results": [
                {
                    "window_start": summary["window_start"],
                    "window_end": summary["window_end"],
                    "reasoning_status": row.reasoning_status,
                    "sensor_payload": row.sensor_payload,
                    "semantic": semantic_api_payload(row.semantic or {}),
                    "processed_at": summary["processed_at"],
                }
                for row in rows
                for summary in (summarize_result(row, 0),)
            ],
        }

    return app


def build_pairing_uri(host: str, port: int, hub_id: str, tls_fp: str, pin: str) -> str:
    return (
        f"prism://pair?hub_id={quote(hub_id)}&host={quote(host)}&port={port}"
        f"&tls_fp={quote(tls_fp)}&pin={quote(pin)}"
    )


def build_processor(store: IngestStore, args: argparse.Namespace) -> WindowProcessor:
    from perception_engine.interpreters.android.semantic.android_semantic_reasoner import (
        AndroidSemanticReasoner,
        ReasonerConfig,
    )
    from perception_engine.interpreters.android.semantic.light_reasoner import LIGHT_MODEL, LightReasoner

    if args.reasoning == "light":
        reasoner_class = LightReasoner
        reasoner_config = ReasonerConfig(model=args.llm_model or LIGHT_MODEL, ollama_url=args.ollama_url, timeout_seconds=20)
    else:
        reasoner_class = AndroidSemanticReasoner
        reasoner_config = ReasonerConfig(model=args.llm_model or ReasonerConfig.model, ollama_url=args.ollama_url)

    def factory(_session_id: str) -> AndroidSemanticReasoner:
        if args.no_llm:
            return reasoner_class(reasoner_config, llm_client=DisabledLLM())
        return reasoner_class(reasoner_config)

    config = ProcessorConfig(
        close_grace_seconds=args.close_grace_seconds,
        idle_close_seconds=args.idle_close_seconds,
        llm_max_lag_seconds=args.llm_max_lag_seconds,
    )
    return WindowProcessor(store, config, reasoner_factory=factory, llm_disabled=args.no_llm)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run PRISM TLS Sensor Ingest Hub + mDNS discovery")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--data-dir", type=Path, default=Path(".prism_hub"))
    parser.add_argument("--hub-id", default="prism-hub-01")
    parser.add_argument("--pin", default=None, help="Pairing PIN, valid until the hub stops (auto-generated if omitted)")
    parser.add_argument("--no-mdns", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="Skip semantic reasoning; save rule-based results only")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--reasoning", choices=["light", "full"], default="light",
                        help="light: the rules decide and a small model only words the summary; "
                             "full: a large model writes the whole interpretation")
    parser.add_argument("--llm-model", default=None, help="Ollama model (default: qwen2.5:1.5b for light, qwen3.5:9b for full)")
    parser.add_argument("--close-grace-seconds", type=int, default=30)
    parser.add_argument("--idle-close-seconds", type=int, default=90)
    parser.add_argument("--llm-max-lag-seconds", type=int, default=300)
    args = parser.parse_args()

    import uvicorn

    from .discovery import get_lan_addresses
    lan_ips = get_lan_addresses()
    tls = ensure_tls_identity(args.data_dir / "certs", san_ips=lan_ips)
    pin = args.pin or f"{secrets.randbelow(900000) + 100000}"
    store = IngestStore(args.data_dir / "ingest.sqlite3")
    processor = build_processor(store, args)
    app = create_app(
        store,
        pairing_pin=pin,
        hub_id=args.hub_id,
        tls_spki_sha256=tls.spki_sha256_b64,
        processor=processor,
    )

    v4_ips = [ip for ip in lan_ips if ":" not in ip]
    primary_ip = v4_ips[0] if v4_ips else lan_ips[0]
    uri = build_pairing_uri(primary_ip, args.port, args.hub_id, tls.spki_sha256_b64, pin)
    logger.info("PRISM Hub ID: %s | HTTPS: https://%s:%d", args.hub_id, primary_ip, args.port)
    logger.info("SPKI SHA-256 Pin: %s", tls.ok_http_pin)
    logger.info("Pairing PIN: %s | URI: %s", pin, uri)

    async def _serve() -> None:
        aiozc = None
        if not args.no_mdns:
            try:
                from .discovery import start_discovery_service
                aiozc, _ = await start_discovery_service(
                    port=args.port,
                    hub_id=args.hub_id,
                    tls_fp=tls.spki_sha256_b64,
                )
            except Exception as exc:
                logger.warning("mDNS discovery unavailable (%s); use manual host/pairing URI.", exc)

        config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            ssl_keyfile=str(tls.key_path),
            ssl_certfile=str(tls.cert_path),
            log_level="info",
            timeout_graceful_shutdown=3,  # a phone's live stream never ends by itself
        )
        server = uvicorn.Server(config)
        try:
            await server.serve()
        finally:
            if aiozc is not None:
                await aiozc.async_close()
            store.close()

    try:
        asyncio.run(_serve())
    except KeyboardInterrupt:  # Ctrl+C, after a clean shutdown
        pass


if __name__ == "__main__":
    main()
