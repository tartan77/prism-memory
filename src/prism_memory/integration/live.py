"""Follow a running Worklet 1 hub and feed Worklet 2 and the Worklet 3 stand-in.

  python -m prism_memory.integration.live --hub-db <the hub's sqlite file> --user asha --consent

--consent records that this user agreed to remember and learn from calls (asked once).
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "worklet1" / "src"))

from prism_sensor.ingest_store import IngestStore      # noqa: E402
from prism_sensor.pipeline import SensorPipeline       # noqa: E402

from ..storage.store import Store                      # noqa: E402
from ..worklet2.persona_store import PersonaStore      # noqa: E402
from ..worklet2.pipeline import Worklet2               # noqa: E402
from .ask import answer_ask, pending_asks              # noqa: E402
from .w1_bridge import W1Bridge                        # noqa: E402
from .w3_adapter import make_decider                   # noqa: E402


def once(hub_store, bridge, now_ms, decide=None):
    """Process whatever the hub has received. -> lines to show."""
    decide = decide or make_decider()
    lines = []
    for session in hub_store.list_session_progress():
        windows = SensorPipeline().process(hub_store.load_session_events(session.session_id))
        for step in bridge.feed(windows):
            d = step["result"]["decision"]
            if d:
                a = decide(d["claim"], d["prediction"], d["decision_brief"]["options"])
                offer = f" -> offer {a['offer']['option']}" if a["offer"] else ""
                who = "stand-in" if a.get("by") == "worklet3_standin" else "Worklet 3"
                lines.append(f"{d['claim']['claim']['what_is_happening']} W3 ({who}) {a['level']}: {a['why']}{offer}")
            for row in step["result"].get("learned", []):
                if row.get("held"):
                    lines.append(f"unusual for this user: held ({row.get('reason')})")
                elif row.get("learned"):
                    lines.append("learned from what the user did")
    for r in bridge.engine.settle(bridge.subject, now_ms):
        if r.get("held"):
            lines.append("unusual for this user: held, counted only if it happens again")
        elif r.get("learned"):
            lines.append("learned from what the user did")
    for ask in pending_asks(bridge.engine, bridge.subject, now_ms):
        lines.append(f"ASK {ask['prompt']} [{ask['contact_ref']} / {ask['action']}]")
    return lines


def reply_to_ask(bridge, contact_ref, action, answer, now_ms, *, activity=None, kind="call"):
    """Record the user's answer to a pending 'Has something changed?' prompt."""
    return answer_ask(bridge.engine, bridge.subject, contact_ref, action, answer, now_ms,
                      activity=activity, kind=kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hub-db", required=True)
    ap.add_argument("--memory-db", default="integration_memory.sqlite3")
    ap.add_argument("--user", required=True)
    ap.add_argument("--consent", action="store_true")
    ap.add_argument("--timezone", default="Asia/Kolkata")
    args = ap.parse_args()
    if not Path(args.hub_db).is_file():
        ap.error("no hub database there; start the Worklet 1 hub first")
    hub_store, memory = IngestStore(args.hub_db), Store(args.memory_db)
    engine = Worklet2(PersonaStore(memory))
    if not engine.store.subject(args.user):
        if not args.consent:
            ap.error("new user: ask them, then add --consent")
        engine.store.create_subject(args.user, now_ms=int(time.time() * 1000) - 60_000, auto_learn=True,
                                    scopes=("retrieval", "appraisal", "prediction", "learning"))
    bridge = W1Bridge(engine, args.user, timezone=args.timezone)
    print("Waiting for calls from the hub. Ctrl+C to stop.", flush=True)
    try:
        while True:
            for line in once(hub_store, bridge, int(time.time() * 1000)):
                print(line, flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        hub_store.close()
        memory.close()


if __name__ == "__main__":
    main()
