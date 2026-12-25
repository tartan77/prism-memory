"""Launch the minimal PRISM offline capture UI.

Usage:
    PYTHONPATH=src python scripts/offline_capture_ui.py --queue runtime/offline_queue.sqlite --port 8765
"""
from __future__ import annotations

import argparse

from prism_memory.sync.capture_ui import run_capture_ui


def main() -> int:
    parser = argparse.ArgumentParser(description='PRISM minimal offline capture UI')
    parser.add_argument('--queue', default='runtime/offline_queue.sqlite')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    run_capture_ui(args.queue, port=args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
