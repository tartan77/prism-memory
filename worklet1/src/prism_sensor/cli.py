from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

from .ingest import compute_completeness_metrics, validate_ingest_batch
from .models import SensorEvent
from .payload import dumps
from .pipeline import SensorPipeline


def _open_text(path: str | None):
    if not path:
        return sys.stdin, False
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8"), True
    return Path(path).open("rt", encoding="utf-8"), True


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert normalized sensor-event JSONL or Android ingest batches to PRISM 30-second windows")
    parser.add_argument("input", nargs="?", help="JSON/JSONL/JSONL.GZ input file; reads stdin when omitted")
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--completeness", action="store_true", help="Print 3-part completeness report to stderr")
    args = parser.parse_args()
    stream, should_close = _open_text(args.input)
    pipeline = SensorPipeline(args.window_seconds)
    last_availability: list[dict] = []
    total_dropped = 0
    try:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("schema_version") == "prism.android.ingest.v1" and "events" in obj:
                    last_availability = obj.get("availability_snapshot", last_availability)
                    total_dropped += int(obj.get("drop_stats", {}).get("window_dropped_count", 0) or 0)
                    for ev in validate_ingest_batch(obj):
                        pipeline.ingest(ev)
                else:
                    pipeline.ingest(SensorEvent.from_dict(obj))
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                parser.error(f"line {line_number}: {exc}")
        windows = pipeline.process()
        for payload in windows:
            print(dumps(payload))
        if args.completeness:
            report = compute_completeness_metrics(
                windows,
                availability_snapshot=last_availability,
                window_seconds=args.window_seconds,
                total_dropped_events=total_dropped,
            )
            print(json.dumps(report.to_dict(), indent=2), file=sys.stderr)
    finally:
        if should_close:
            stream.close()


if __name__ == "__main__":
    main()
