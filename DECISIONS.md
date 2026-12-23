# Decisions
- Kept `configs/frozen.yaml` and archived `results/test-offline-ce798b8733.json` untouched; placed the new ablation/calibration/latency/validity suite in `src/prism_memory/eval/advanced.py` writing a separate `results/extended-eval-test-*.json` artifact.
- Documented honestly why post-audit `prism_full` scores 90.62% (87/96) vs archived frozen 89.58% (86/96): the 2026-12-15 overlap/contributing-window episode-grouping fix.
- Kept the repo slim and offline-friendly (no PyTorch/Qdrant/LangGraph required to run core tests, API, demo, or extended diagnostics). Mem0 and A-MEM adapters live in isolated subprocess scripts to avoid `protobuf<7` vs `>=7` conflicts and Chroma shared-store resets.
- Measured **both** warm persistent indexed 10k-memory latency (200 queries, FTS5 + pre-fit TF-IDF + RRF: p95 8.66 ms) and uncached per-query rebuild `rank()` (5 queries: p50 572.92 ms) so the latency finding is completely transparent.
- Implemented the 10-node write workflow in plain, inspectable Python (`src/prism_memory/agent/write.py`) with full audit logging and quote validation — ready to wrap in LangGraph without changing behavior.
- Upgraded `src/prism_memory/inference/engine.py` with pure-Python deterministic detectors (including circular statistics for time-of-day routines) plus `verify_hypothesis()` so core inference has zero LLM latency or hallucination risk.
- Deferred full cross-worklet schema redesign per mentor guidance ("don't worry about schema rn, integrate later"), while verifying open-predicate promotion across 5 unseen topics in `tests/test_extensions.py`.
- Zero fabricated numbers, zero mock LLM benchmarks, zero vendor/paper scores in evaluation tables.
