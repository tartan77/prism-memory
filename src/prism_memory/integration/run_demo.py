"""One command, all three worklets:   python -m prism_memory.integration.run_demo

simulated phone -> Worklet 1 hub (real code) -> connector -> Worklet 2 (real code) -> Worklet 3 (stand-in)
-> what the user did -> back to Worklet 1 -> Worklet 2 learns.

The phone events are made up. They have the same shape as the ones the Worklet 1 Android app sends.
"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "worklet1" / "src"))

from fastapi.testclient import TestClient                       # noqa: E402
from prism_sensor.ingest_store import IngestStore               # noqa: E402
from prism_sensor.models import PermissionState, SensorEvent, SourceType  # noqa: E402
from prism_sensor.server import create_app                      # noqa: E402

from ..storage.store import Store                               # noqa: E402
from ..worklet2.persona_store import PersonaStore               # noqa: E402
from ..worklet2.pipeline import Worklet2                        # noqa: E402
from .ask import answer_ask, pending_asks                       # noqa: E402
from .w1_bridge import W1Bridge                                 # noqa: E402
from .w3_adapter import make_decider                            # noqa: E402
from .w3_standin import decide                                  # noqa: E402

T0 = int(datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc).timestamp() * 1000)
MIN, DAY = 60_000, 86_400_000
RAVI = "c_9f2a61d40b7e35c8"


class Phone:
    """Sends events to a real Worklet 1 hub and reads back its 30-second windows."""

    def __init__(self, hub, name):
        self.hub, self.name, self.n, self.batches = hub, name, 0, 0
        token = hub.post("/api/v1/pair", json={"device_ref": name, "pin": "123456"}).json()["token"]
        self.auth = {"Authorization": f"Bearer {token}"}

    def send(self, *events):
        """events: (signal_name, at_ms, value)"""
        built = []
        for signal, at, value in events:
            self.n += 1
            when = datetime.fromtimestamp(at / 1000, timezone.utc)
            built.append(SensorEvent(self.name, signal, SourceType.SELF_REPORT if signal == "self_report" else SourceType.PHONE,
                                     when, value, "event", permission_state=PermissionState.GRANTED,
                                     received_timestamp=when, event_id=f"{self.name}-{self.n}").to_dict())
        self.batches += 1
        batch = {"schema_version": "prism.android.ingest.v1", "batch_id": f"{self.name}-b{self.batches}", "batch_seq": self.batches,
                 "device_ref": self.name, "session_id": self.name, "sent_at_unix_ms": events[-1][1],
                 "privacy_policy": {"policy_version": "1.0", "package_pseudonym_mode": "hmac_sha256_category", "raw_text_stripped": True},
                 "availability_snapshot": [], "drop_stats": {"total_dropped": 0, "dropped_by_reason": {}}, "events": built}
        reply = self.hub.post("/api/v1/sensor/batches", json=batch, headers=self.auth)
        reply.raise_for_status()
        if reply.json()["rejected_event_ids"]:
            raise RuntimeError(f"the hub rejected events: {reply.json()}")
        return self.hub.get(f"/api/v1/sessions/{self.name}/windows", headers=self.auth).json()["windows"]


def call(at, ref, status, who=RAVI, direction="incoming", **more):
    return ("call_event", at, {"call_ref": ref, "caller_ref": who, "caller_is_contact": True, "direction": direction,
                               "status": status, "status_confidence": 1.0, "detection_source": "call_log", **more})


def checkin(at, tag="meeting", stress=4):
    return ("self_report", at, {"mood_1_5": 3, "energy_1_5": 3, "stress_1_5": stress, "activity_tag": tag, "social_context": "with_colleagues"})


def person(engine, subject):
    engine.store.create_subject(subject, now_ms=T0 - 90 * DAY, data_origin="synthetic",
                                scopes=("retrieval", "appraisal", "prediction", "learning"), auto_learn=True)
    # The user's own phone address book keeps the display name; memory records only store the contact ref.
    engine.store.set_name(subject, RAVI, "Ravi")


def ring(phone, bridge, at, ref, save, context=(), decider=None):
    """One incoming call: context and the ringing event go to the hub, the answer comes back from all three."""
    windows = phone.send(*context, call(at, ref, "ringing"))
    step = bridge.feed(windows)[-1]
    d = step["result"]["decision"]
    action = (decider or decide)(d["claim"], d["prediction"], d["decision_brief"]["options"])
    p = d["prediction"]
    guess = ", ".join(f"{a['action'].replace('_call', '')} {a['p']:.0%}" for a in
                      sorted(p["user_actions"], key=lambda a: -a["p"])) or "no prediction yet"
    print(f"   W2 reads : {d['claim']['claim']['what_is_happening']} {d['claim']['claim']['meaning_for_user']}")
    print(f"   W2 predicts: {guess}")
    who = "stand-in" if action.get("by") == "worklet3_standin" else "Worklet 3"
    print(f"   W3 ({who}) {action['level']}: {action['why']} [authorization: {action.get('authorization')}]")
    if action["offer"]:
        print(f"      one tap: {action['offer']['option']}" + (f'  "{action["offer"]["draft"]}"' if action["offer"]["draft"] else ""))
    save.update(window=windows[-1], handoff=step["handoff"], claim=d["claim"], prediction=p, w3_action=action)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="integration_output", help="folder for one example of each message")
    out = Path(ap.parse_args().out)
    with tempfile.TemporaryDirectory() as tmp:
        hub_store = IngestStore(Path(tmp) / "hub.sqlite3")
        memory = Store(str(Path(tmp) / "memory.sqlite3"))
        engine = Worklet2(PersonaStore(memory))
        save = {}
        decider = make_decider()
        with TestClient(create_app(hub_store, pairing_pin="123456")) as hub:
            print("\nA. A new user. No history, and Worklet 1 sends only what it collects today.")
            person(engine, "asha")
            phone = Phone(hub, "asha-phone")
            bridge = W1Bridge(engine, "asha")
            for day in range(4):
                at = T0 + day * DAY
                print(f"\n Day {day}: Ravi calls while Asha is in a meeting")
                ring(phone, bridge, at, f"a{day}", save, [checkin(at - 5 * MIN)], decider)
                print("   Asha declines and calls back 6 minutes later")
                bridge.feed(phone.send(call(at + 20_000, f"a{day}", "declined"),
                                       call(at + 6 * MIN, f"a{day}-back", "dialing", direction="outgoing", calls_back_ref=f"a{day}")))
                engine.settle("asha", at + 40 * MIN)

            print("\n\nB. A new user whose phone also sends call history, Do Not Disturb and ringer mode.")
            person(engine, "vikram")
            phone = Phone(hub, "vikram-phone")
            bridge = W1Bridge(engine, "vikram")
            entries = []
            for i in range(1, 7):
                start = T0 - i * 2 * DAY
                entries.append({"caller_ref": RAVI, "caller_is_contact": True, "direction": "incoming", "status": "declined", "started_at_unix_ms": start})
                entries.append({"caller_ref": RAVI, "direction": "outgoing", "status": "answered", "started_at_unix_ms": start + 10 * MIN})
            bridge.feed(phone.send(("call_history", T0 - MIN, {"entries": entries})))
            print(f"\n Day 0: {len(entries) // 2} past calls from Ravi imported. First live call, phone on Do Not Disturb")
            ring(phone, bridge, T0, "v0", save, [("dnd_state", T0 - MIN, True), ("ringer_mode", T0 - MIN, "silent")], decider)
            print("\n Ravi calls again one minute later")
            ring(phone, bridge, T0 + MIN, "v1", save, decider=decider)

            print("\n\nC. A strong habit changes: Ravi gets answered in a meeting and the app asks.")
            person(engine, "neha")
            phone = Phone(hub, "neha-phone")
            bridge = W1Bridge(engine, "neha")
            past = [{"caller_ref": RAVI, "caller_is_contact": True, "direction": "incoming", "status": "declined",
                     "started_at_unix_ms": T0 - i * DAY} for i in range(1, 6)]
            bridge.feed(phone.send(("call_history", T0 - MIN, {"entries": past})))
            for i in range(3):
                at = T0 + i * DAY
                ring(phone, bridge, at, f"n{i}", save, decider=decider)
                steps = bridge.feed(phone.send(call(at + 15_000, f"n{i}", "answered", answered_at_unix_ms=at + 15_000,
                                                   duration_ms=30_000, detection_source="call_log")))
                for row in (steps[-1]["result"].get("learned", []) if steps else []) + engine.settle("neha", at + 60_000):
                    if row.get("held"):
                        print(f"   held: {row['reason']}")
                    elif row.get("learned"):
                        print(f"   learned: {row.get('reason') or 'from what the user did'}")
            asks = pending_asks(engine, "neha", T0 + 2 * DAY + 2 * MIN)
            for ask in asks:
                print(f"   ASK: {ask['prompt']}")
                answer = answer_ask(engine, "neha", ask["contact_ref"], ask["action"], "yes", T0 + 2 * DAY + 3 * MIN)
                print(f"   User: yes -> {answer['meaning']} ({answer['effect']})")
        hub_store.close()
        memory.close()
    out.mkdir(parents=True, exist_ok=True)
    for name, doc in save.items():
        (out / f"{name}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nOne example of each message between the worklets is in {out.resolve()}")


if __name__ == "__main__":
    main()
