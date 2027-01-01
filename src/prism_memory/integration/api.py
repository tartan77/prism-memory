"""Small read-only integration dashboard and JSON API.

  python -m uvicorn prism_memory.integration.api:app --port 8030

The replay mode runs synthetic phone events through the real Worklet 1 hub, the bridge,
Worklet 2 and the configured Worklet 3 adapter (stand-in when no URL is set). Live mode reads an
existing Worklet 1 hub SQLite database. No action is ever authorized or executed.
"""
from __future__ import annotations
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "worklet1" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "worklet1" / "src"))

from fastapi import FastAPI, HTTPException, Query                  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse          # noqa: E402

from ..storage.store import Store                                 # noqa: E402
from ..worklet2.persona_store import PersonaStore                 # noqa: E402
from ..worklet2.pipeline import Worklet2                          # noqa: E402
from . import run_demo as demo                                    # noqa: E402
from .ask import pending_asks                                    # noqa: E402
from .w1_bridge import W1Bridge                                  # noqa: E402
from .w3_adapter import make_decider                             # noqa: E402

PAGE = ROOT / "dashboard" / "integration_demo.html"
STATUS = {"SIGNAL_AVAILABILITY_MISSING": "missing", "SIGNAL_AVAILABILITY_STALE": "stale",
          "SIGNAL_AVAILABILITY_PERMISSION_DENIED": "permission_denied",
          "SIGNAL_AVAILABILITY_AVAILABLE": "available"}


def _step(trace_id, window, handoff, decision, action):
    status = {s["signal_name"]: STATUS.get(s["availability"], s["availability"].removeprefix("SIGNAL_AVAILABILITY_").lower())
              for s in handoff.get("signal_status", [])}
    missing = {k: v for k, v in status.items() if v != "available"}
    signals = [{"name": s["name"], "value": s["value"]} for s in (window or {}).get("signals", [])]
    features = [{"name": f.get("name"), "value": f.get("value")} for f in (window or {}).get("derived_features", [])]
    return {
        "step_id": trace_id,
        "w1_signals": signals,
        "w1_interpretation": {"derived_features": features, "signal_status": status},
        "handoff": handoff,
        "w2_claim": decision["claim"] if decision else None,
        "w2_prediction": decision["prediction"] if decision else None,
        "w2_brief": decision["decision_brief"] if decision else None,
        "w3_action": action,
        "missing_or_stale": missing,
        "authorization": "not_determined_by_memory",
    }


def replay_trace():
    """One synthetic call through the real hub and all worklets, with an observed callback."""
    t0 = demo.T0
    with tempfile.TemporaryDirectory() as tmp:
        from fastapi.testclient import TestClient
        from prism_sensor.ingest_store import IngestStore
        from prism_sensor.server import create_app
        hub_store, memory = IngestStore(Path(tmp) / "hub.sqlite3"), Store(":memory:")
        engine = Worklet2(PersonaStore(memory))
        steps = []
        try:
            demo.person(engine, "dashboard")
            with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
                phone = demo.Phone(hub, "dashboard-phone")
                bridge = W1Bridge(engine, "dashboard")
                entries = [{"caller_ref": demo.RAVI, "caller_is_contact": True, "direction": "incoming",
                            "status": "declined", "started_at_unix_ms": t0 - i * demo.DAY} for i in range(1, 6)]
                bridge.feed(phone.send(("call_history", t0 - demo.MIN, {"entries": entries})))
                windows = phone.send(demo.checkin(t0 - 5 * demo.MIN, tag="meeting", stress=4),
                                     demo.call(t0, "r0", "ringing"))
                step = bridge.feed(windows)[-1]
                d = step["result"]["decision"]
                action = make_decider()(d["claim"], d["prediction"], d["decision_brief"]["options"])
                steps.append(_step("ringing", windows[-1], step["handoff"], d, action))
                bridge.feed(phone.send(demo.call(t0 + 20_000, "r0", "declined"),
                                       demo.call(t0 + 6 * demo.MIN, "r0-back", "dialing", direction="outgoing",
                                                 calls_back_ref="r0", time_to_response_ms=6 * demo.MIN)))
                learned = engine.settle("dashboard", t0 + 40 * demo.MIN)
                steps.append({"step_id": "outcome", "learned": learned, "authorization": "not_determined_by_memory"})
        finally:
            hub_store.close()
            memory.close()
        return {"mode": "replay", "data_origin": "synthetic", "note": "synthetic phone events; real rules and hub",
                "steps": steps, "asks": []}


def live_trace(hub_db, user, memory_db="integration_memory.sqlite3", now_ms=None):
    from prism_sensor.ingest_store import IngestStore
    from prism_sensor.pipeline import SensorPipeline
    if not Path(hub_db).is_file():
        raise HTTPException(404, "hub database not found")
    hub_store, memory = IngestStore(hub_db), Store(memory_db)
    try:
        engine = Worklet2(PersonaStore(memory))
        if not engine.store.subject(user):
            raise HTTPException(404, "no consented user in this memory database")
        bridge = W1Bridge(engine, user)
        now = int(now_ms or time.time() * 1000)
        steps = []
        for session in hub_store.list_session_progress():
            windows = SensorPipeline().process(hub_store.load_session_events(session.session_id))
            for step in bridge.feed(windows):
                d = step["result"]["decision"]
                if not d:
                    continue
                action = make_decider()(d["claim"], d["prediction"], d["decision_brief"]["options"])
                steps.append(_step(f"live_{len(steps) + 1}", None, step["handoff"], d, action))
        asks = pending_asks(engine, user, now)
        return {"mode": "live", "steps": steps, "asks": asks, "authorization": "not_determined_by_memory"}
    finally:
        hub_store.close()
        memory.close()


def create_app():
    app = FastAPI(title="PRISM integration dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE.read_text(encoding="utf-8") if PAGE.exists() else "<h1>integration dashboard</h1>"

    @app.get("/api/integration/replay")
    def replay():
        return JSONResponse(replay_trace())

    @app.get("/api/integration/replay.json")
    def replay_download():
        return JSONResponse(replay_trace(), headers={"Content-Disposition": 'attachment; filename="integration-trace.json"'})

    @app.get("/api/integration/live")
    def live(hub_db: str = Query(...), user: str = Query(...),
             memory_db: str = Query("integration_memory.sqlite3"), now_ms: int | None = None):
        return JSONResponse(live_trace(hub_db, user, memory_db, now_ms))

    return app


app = create_app()
