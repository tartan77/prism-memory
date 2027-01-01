"""Time and memory of the full Worklet 2 path on this machine. Not a phone measurement."""
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from prism_memory.storage.store import Store
from prism_memory.worklet2.demo import Demo
from prism_memory.worklet2.learn import rebuild_all
from prism_memory.worklet2.persona_store import DAY, PersonaStore
from prism_memory.worklet2.personas import record
from prism_memory.worklet2.pipeline import Worklet2

NOW = 1_796_000_000_000


def main(records=10_000, calls=200):
    path = Path(tempfile.mkdtemp()) / "bench.sqlite"
    e = Worklet2(PersonaStore(Store(path)))
    d = Demo(e, "demo-persona", NOW)
    consent = e.store.consents(d.subject, ("retrieval",), NOW)[0]
    for i in range(records):
        contact, at = f"c_bulk_{i % 400}", NOW - (i % 90) * DAY - i
        body = {"episode_ref": f"b{i}", "event_ref": f"b{i}", "occurred_at_unix_ms": at, "actual_user_action": "answer_call", "outcome_ref": f"b{i}",
                "context": {"event_type": "incoming_call", "contact_ref": contact, "relationship": "colleague", "activity": "busy", "channel": "phone_call"}}
        e.store._insert(d.subject, record(f"b{i}", "episode", body, consent=consent, at_ms=at, origin="synthetic"), 2, "busy", "single", "unknown")
    rebuild_all(e.store, d.subject, NOW)
    decide, learn = [], []
    for i in range(calls):
        t = time.perf_counter()
        r = d.ring(contact=("c_papa", "c_neha", "c_ravi", None)[i % 4], engagement=("free", "busy", "meeting", "driving")[i // 4 % 4], attempts=1 + i % 3, stress=.4)
        decide.append(time.perf_counter() - t)
        t = time.perf_counter()
        e.record_action(d.subject, r["claim"]["event"]["event_id"], "answer_call", d.now)
        learn.append(time.perf_counter() - t)
    q = lambda x, p: round(1000 * float(np.quantile(x, p)), 1)
    n = e.store.db.execute("SELECT count(*) FROM w2_records").fetchone()[0]
    e._compact()
    out = {"machine": f"{platform.machine()} {platform.system()}, Python {sys.version.split()[0]}", "stored_records": n, "calls": calls,
           "decide_ms": {"p50": q(decide, .5), "p95": q(decide, .95)}, "learn_ms": {"p50": q(learn, .5), "p95": q(learn, .95)},
           "database_mb": round(path.stat().st_size / 1e6, 1), "peak_process_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "results" / "worklet2" / "bench.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(main(), indent=2) + "\n")
