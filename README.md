# PRISM Memory — Worklet 2

**Status: runnable offline research prototype, not complete CAT-1 submission.** Built against the supplied master prompt. Includes deterministic persona memory, SQLite/WAL, provisional JSON/Protobuf ingestion, FastAPI, evidence tracing, scoped retrieval, user feedback, correction and erasure, synthetic dev/test data and real offline diagnostic results. The BGE/reranker/Qdrant/LangGraph components remain incomplete; Mem0/A-MEM adapters ran 5-item live smoke tests only (no full benchmark comparison), and public benchmark runners remain NOT RUN (see STATUS.md).

## Windows 11 / PowerShell (with internet for package install)
Extract this archive; enter the `PRISM-Memory` folder (the archive includes local Git history for freeze verification). Install `uv` separately if necessary.

```powershell
uv python install 3.12
uv sync --python 3.12
uv run prism doctor
uv run prism test
uv run prism demo
```

Open `http://127.0.0.1:8000/demo` and paste the **local demo token** printed in the terminal. The synthetic replay uses an ephemeral in-memory store. The Swagger interface is at `/docs`. Ctrl+C stops the server.

### Live learning demo UI

`prism demo` includes a scripted replay. For an interactive page focused on ongoing learning, run the separate local learning demo:

```powershell
uv run prism learning-demo
# or, with the preinstalled environment:
$env:PYTHONPATH = "src"
python -m prism_memory learning-demo
```

Open `http://127.0.0.1:8000/learning-demo` and paste the printed owner token. The page uses the real local API and SQLite store (no mock LLM, no external assets):

- **Teach observation** three times to watch the same action belief move `candidate/pending` -> reinforced -> `active/approved` and change `/v1/claim` predictions.
- **Teach statement** adds an authenticated competing `wait` tendency with a verbatim quote.
- **Apply correction** retracts a chosen active belief and writes the corrected action value.
- **Store policy** adds a user-authored rule separately from learned beliefs.
- Every step shows the learning phase pipeline, before/after confidence/evidence, read-only prediction deltas, `/why` evidence, and the `authorization: not_determined_by_memory` boundary.
- **Reset demo** clears synthetic learning for the demo user. By default the store is in-memory for the server session; pass `--db runtime/learning_demo.sqlite` to keep learned state across server restarts.

`prism demo` and `/demo` remain available; the optional Streamlit client is separate and still untested. Neither learning UI changes Worklet 1/3 integration or the demo-video recordings.

For a preinstalled Python environment containing the dependencies, no uv/network is needed:
```powershell
$env:PYTHONPATH = "src"
python -m prism_memory doctor
python -m prism_memory test
python -m prism_memory demo
```
Linux/macOS: `PYTHONPATH=src python -m prism_memory demo`.

## Reproduce measured diagnostics
```powershell
uv run prism bench --tier offline --split dev
uv run prism bench --tier offline --split test
uv run prism report
```
`configs/frozen.yaml` must be committed and unmodified before test evaluation. Results have run IDs, commit/config/dataset hashes and hardware. `docs/EVALUATION.md` is generated exclusively from result files. No mock or vendor score is used. Do not rerun after tuning on test; create a new protocol and report the change.

## Real model path (partial, not certified)
With Ollama or another local OpenAI-compatible real endpoint installed, choose its installed model:
```powershell
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "YOUR_INSTALLED_INSTRUCT_MODEL"
$env:LLM_API_KEY = "ollama"
uv sync --extra full
uv run prism doctor
uv run prism bench --tier A --split test
```
The Tier A command attempts real BGE/MiniLM and a real model for BM25/dense/hybrid/last-write/PRISM only; a partial dev slice is recorded at `results/dev-A-09381740db.json` (`qwen3:0.6b` + BGE-small + MiniLM), but it is not a complete Tier A comparison. Reduced unofficial public/matched runners are available via `prism public-bench` and `prism bench-matched-baselines`; measured results are in `results/public_bench_*_reduced.json` and `results/test-matched-prism-reduced.json`. Mem0/A-MEM adapters also ran 5-item live smoke tests with local `gemma2:2b` (`results/baseline_smoke_*.json`); full matched 300-question test-set and official public benchmark runs are NOT RUN; `bench --tier B`, `C`, `D` deliberately report NOT RUN. Do not claim these have been reproduced. `uv.lock` could not be resolved in the offline environment. The optional Streamlit client is untested; tests were run on Windows 11 / Python 3.12.4. `uv run streamlit run dashboard/app.py` is the optional HTTP client once installed, alongside the running demo API. No API key is stored in source.

For normal local serving set `PRISM_CLIENT_TOKENS` to a JSON mapping of tokens to principals with `user_id`, `role` (`owner`, `reader`, `perception`), `scopes` and `sensitivities`. No production token is supplied. Then `uv run prism serve`. Bind is localhost, one worker. `uv run prism seed` loads synthetic dev data. `uv run prism reindex` rebuilds the SQLite projection/FTS. It does not rebuild an unimplemented Qdrant index. The authenticated service also exposes `POST /v1/claim`, which runs the ledger → appraiser → predictor pipeline and returns the supplied Team 2 → 3 lean handoff `w2_to_w3.claim.v1` (v1.3.0-lean, schema `contracts/claim_v1.schema.json`) with `evidence`, `memory`/episode references, `retrieved_memories`, ranked `predicted_user_actions` and non-authoritative `advisory`; every response keeps `authorization: not_determined_by_memory`.

## Troubleshooting
- `doctor` warns if no LLM; tests/demo are offline and do not need a real LLM. Free-text extraction without a model is quarantined.
- Network failure: install dependencies in a connected environment; see `install.log`.
- FTS5 unavailable: use a standard Python SQLite build with FTS5.
- Port occupied: `uv run prism demo --port 8001`.
- HTTP 401: paste current local demo token; no default production token. HTTP 403: role or scope not allowed.
- Official Worklet 1 field names unknown: do not substitute this provisional contract for the real one.

Read `STATUS.md`, `DECISIONS.md`, `HUMAN_TODO.md`, and `docs/NOVELTY.md` before faculty review.

## Render deployment

See [docs/RENDER_DEPLOYMENT.md](docs/RENDER_DEPLOYMENT.md) for the free-tier Blueprint, token configuration, restart behavior, and external keep-alive monitor. This hosted mode is synthetic-only and ephemeral; do not use real persona data. The Render service is not yet deployed.
