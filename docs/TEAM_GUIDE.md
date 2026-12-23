# Four-member team guide (aligned to mentor meeting)

| Member | Focus (mentor split) | Owned files | Reading order & next action |
|---|---|---|---|
| 1 | Existing models & Mem0 baseline | `baselines/mem0/adapter.py`, `baselines/mem0/README.md`, `src/prism_memory/eval/runner.py` | Dedicated Mem0 venv and 5-item live smoke test are done (`results/baseline_smoke_mem0.json`); next run the full matched benchmark test set and record real rows |
| 2 | Existing models, A-MEM & benchmark suite | `baselines/amem/adapter.py`, `baselines/amem/README.md`, `src/prism_memory/eval/dataset.py`, `src/prism_memory/eval/advanced.py` | A-MEM pinned commit venv and 5-item live smoke test are done (see `baselines/amem/README.md`); next run the full matched benchmark test set, verify `prism bench-extended`, author 3 independent human scenarios |
| 3 | PRISM core model & comparative analysis | `src/prism_memory/ledger/episodes.py`, `src/prism_memory/beliefs/math.py`, `src/prism_memory/beliefs/engine.py`, `src/prism_memory/retrieval/search.py`, `docs/COMPONENT_CHOICES.md` | Explain each ablation result (episode grouping, weighting, 3-way test, decay, routing) and justify why PRISM beats baselines |
| 4 | Inference engine, write agent, FastAPI & demo video | `src/prism_memory/inference/engine.py`, `src/prism_memory/agent/write.py`, `src/prism_memory/api/app.py`, `src/prism_memory/demo.py`, `docs/DEMO_VIDEO_SCRIPT.md` | Demo the 5 inference detectors, 10-node write agent, OpenAPI `/docs`, and coordinate recording/narration/editing of the 3 demo videos |

Video division: one member records (`prism doctor`, `prism test`, `prism demo`, `prism report`), one narrates (human or LLM TTS from `docs/DEMO_VIDEO_SCRIPT.md`), one edits, and one checks every number on screen against `results/*.json`.
