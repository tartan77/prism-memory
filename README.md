# PRISM Memory

**Status: runnable offline research prototype ? merged Worklet 2 + action-prediction branch.** Built against the supplied master prompt. This tree combines deterministic persona memory, SQLite/WAL storage, provisional JSON/Protobuf ingestion, FastAPI, evidence tracing, scoped retrieval, user feedback, correction and erasure, synthetic dev/test data, real offline diagnostic results, the end-to-end Worklet 2 call pipeline, real BGE-small + MiniLM retrieval (`retrieval/bge.py`), an optional compiled LangGraph agent (`agentic/langgraph_agent.py`), and Worklet 2 memory-block/anomaly fusion. The **full 300-question matched Mem0/A-MEM baseline comparison**, **full dense Tier A LLM run**, and **official public benchmarks** remain NOT RUN (see `STATUS.md`, `docs/EVALUATION.md`, and `results/NOT_RUN.md`).

The merged tree has **passing tests** on Windows 11 / Python 3.12 with the pinned requirements plus the optional BGE/LangGraph dependencies (`torch`, `sentence-transformers`, `langgraph`) — exact latest count is recorded in `STATUS.md` and `results/final_tests.log`; LangGraph tests skip cleanly when the optional dependency is absent. `configs/frozen.yaml`, `results/test-offline-ce798b8733.json`, `results/ami2018_real_eval.json`, `sampri/`, and `abhivardhan` are left untouched. Full matched Mem0/A-MEM baselines, the full dense Tier A LLM split, official Worklet 1 `.proto`/samples, external Worklet 3 services, human counterfactual labels, target-phone latency, and demo videos remain open (see `HUMAN_TODO.md`).

## What is in this tree

- **Persona memory and evidence ledger:** SQLite/WAL store, 10-node write agent, belief engine, 5 deterministic detectors, adaptive schema, read-only memory block view, correction/erasure.
- **Worklet 2 end to end (`src/prism_memory/worklet2/`):** handoff v1.4 / v1.1 intake, scenario search, short- and long-term persona memory, appraisal, prediction (per-person blend + LSTM), claim v1.3 for Worklet 3, feedback learning, call-log import, erasure, `/v2` API, `prism w2` commands, and `/worklet2` dashboard page. Worklet 2 advises only; `advisory.authoritative` is always false.
- **Action-only persona prediction:** `POST /v1/agent/predict-action` predicts one of `reply_now`, `wait`, `decline`, `propose_time` without drafting reply text, keeping `authorization: not_determined_by_memory`.
- **API and UI:** authenticated `/v1` and `/v2` routes, `/v1/claim` lean `w2_to_w3.claim.v1` handoff (abstains on missing/conflicting memory), `/worklet2` page, `/demo` workbench, `/learning-demo` interactive learning page, and optional Streamlit client (`dashboard/app.py`).
- **Offline sync and evaluation:** durable local capture queue + sync push (`prism sync-status`, `prism sync-push`), deterministic action evaluation, small-model workflow notebook, reduced public/matched benchmark runners.

## Start here

| Command | What it shows |
|---|---|
| `uv run prism w2 demo` | The mentor's call scenarios in the terminal |
| `uv run prism demo` | `/worklet2` call demo and `/demo` memory workbench |
| `uv run prism learning-demo` | Memory learning step by step |
| `uv run prism memory-view` | Read-only memory viewer |
| `uv run prism test` | All tests |

Worklet 2 full workflow and commands (`consent`, call-log import, settle, feedback, erasure, `/v2` endpoints): see [docs/WORKLET2.md](docs/WORKLET2.md) and `prism w2 --help`.

## Worklet 2 end to end

Handoff to claim, with a learning loop: `uv run prism w2 demo`, or `uv run prism demo` and open `/worklet2`. Read [docs/WORKLET2.md](docs/WORKLET2.md) first. The sections below describe the evidence ledger and belief engine it builds on.

## Setup and tests

### Option A — uv (recommended when internet is available)

Extract this archive and enter the `prism-memory-merged` folder. Install `uv` separately if necessary.

```powershell
uv python install 3.12
uv sync --python 3.12
uv run prism doctor
uv run prism test
uv run prism demo
```

### Option B — preinstalled Python without uv/network

Pinned direct dependencies are in `requirements-render.txt` (including the Worklet 2 additions `jsonschema`, `referencing`, and `tzdata`). Optional real BGE retrieval and the LangGraph agent need `sentence-transformers`, `torch`, and `langgraph`; without them the lexical retrieval/sequential agent paths and their tests skip or fall back cleanly.

```powershell
python -m pip install -r requirements-render.txt
$env:PYTHONPATH = "src"
python -m pytest -q
python -m prism_memory doctor
python -m prism_memory demo
```

Linux/macOS:

```bash
python -m pip install -r requirements-render.txt
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m prism_memory demo
```

Open `http://127.0.0.1:8000/demo` and paste the **local demo token** printed in the terminal. The Swagger interface is at `/docs`. Ctrl+C stops the server.

### Live learning demo UI

`prism demo` includes a scripted replay. For an interactive page focused on ongoing learning, run the separate local learning demo:

```powershell
uv run prism learning-demo
# or, with the preinstalled environment:
$env:PYTHONPATH = "src"
python -m prism_memory learning-demo
```

Open `http://127.0.0.1:8000/learning-demo` and paste the printed owner token. The page uses the real local API and SQLite store (no mock LLM, no external assets):

- **Teach observation** three times to watch the same action belief move `candidate/pending` -> reinforced -> `active/approved` and change `/v1/claim` predictions. Each click advances one simulated day so the two-different-days rule can be met.
- **Teach statement** adds an authenticated competing `wait` tendency with a verbatim quote.
- **Apply correction** retracts a chosen active belief and writes the corrected action value.
- **Store policy** adds a user-authored rule separately from learned beliefs.
- Every step shows the learning phase pipeline, before/after confidence/evidence, read-only prediction deltas, `/why` evidence, and the `authorization: not_determined_by_memory` boundary.
- **Reset demo** clears synthetic learning for the demo user. By default the store is in-memory for the server session; pass `--db runtime/learning_demo.sqlite` to keep learned state across server restarts.

`prism demo` and `/demo` remain available; the optional Streamlit client is separate and still untested. Neither learning UI changes Worklet 1/3 integration or the demo-video recordings.

### Four-user mentor demo (Aarav, Meera, Kabir, Ananya)

A local page on the Worklet 2 pipeline: L1–L4 contacts, temporary and permanent memory, call or message events, prediction, feedback, persistence and a learning curve. Run `python -m prism_memory.worklet2.mentor_demo` with `PYTHONPATH=src`, or double-click `RUN_DEMO.bat`. All data is synthetic; see [MENTOR_DEMO.md](MENTOR_DEMO.md). Predictions are advice only (`authorization: not_determined_by_memory`).

### Joined Worklet 1 → 2 → 3 integration

The combined tree adds the real Worklet 1 hub under `worklet1/`, the W1→W2 bridge, a joined ask flow, a Worklet 3 HTTP adapter with stand-in fallback, and an integration dashboard:

- `RUN_INTEGRATION.bat` (or `PYTHONPATH=src python -m prism_memory.integration.run_demo`) runs synthetic phone events through the real Worklet 1 hub and 30 s windows, the bridge, Worklet 2 and the configured Worklet 3 adapter. It shows Day 0 history import, Do Not Disturb/ringer context, call detail, and a strong habit changing with a "Has something changed?" prompt.
- `PYTHONPATH=src python -m uvicorn prism_memory.integration.api:app --port 8030` serves a read-only dashboard showing W1 signals → W1 interpretation → handoff → W2 claim/prediction → W3 action/offer, missing/stale indicators and JSON export. Replay mode is synthetic; live mode reads an existing hub SQLite database.
- `python -m pytest tests/test_integration.py` runs the integration tests (no `zeroconf` needed).
- Set `PRISM_W3_URL` (and optionally `PRISM_W3_TOKEN`) to post to a real Worklet 3 endpoint; timeouts or invalid responses fall back to the stand-in. Memory never authorizes an action.

Worklet 1 Android changes (Do Not Disturb/ringer signals, immediate upload on ringing) are in the tree but were not built or run on a phone here. Full details and remaining gaps: [docs/INTEGRATION_W1_W2_W3.md](docs/INTEGRATION_W1_W2_W3.md).

## Reproduce measured diagnostics

```powershell
uv run prism bench --tier offline --split dev
uv run prism bench --tier offline --split test
uv run prism report
```
To repeat the stored evaluations on the current code and compare them with the archive, run `uv run python scripts/rerun_evals.py`. It works in a temporary copy and writes to `results/rerun/`. Add `--ami PATH` for the real phone data and `--models` for the runs that need Ollama (`ollama pull gemma2:2b`, `ollama pull qwen3:0.6b`); `--help` has the download address.

`configs/frozen.yaml` must be committed and unmodified before test evaluation; verification fails closed if `git show` cannot verify the committed config. Results have run IDs, commit/config/dataset hashes and hardware. Retrieval metrics score approved grounded memories only; retrieval-only raw-evidence fallback rows are marked `fallback: true` and excluded from P@5/Recall@5/F1/MRR. `docs/EVALUATION.md` is generated exclusively from result files. No mock or vendor score is used. Do not rerun after tuning on test; create a new protocol and report the change.

Other diagnostic commands:

```powershell
uv run prism bench-extended --split test
uv run prism eval-persona-actions --deterministic
uv run prism export-sft
uv run prism public-bench --benchmarks longmemeval,locomo
uv run prism bench-matched-baselines --split dev --personas 1 --limit 5
uv run prism seed-personas
uv run prism bench-real
# optional real BGE-small + MiniLM full-300 retrieval diagnostic
python scripts/bench_retrieval_bge.py --out results/retrieval_bge_test_full.json
```

### Key recorded results (`results/`)

| Result | File | Summary |
|---|---|---|
| Frozen offline protocol (protected) | `test-offline-ce798b8733.json` | Original frozen v0.1-offline record: PRISM 89.58% current-state (96 Qs) / 66.33% all (300 Qs); P@5 73.15%, Recall@5 53.61%. Preserved unchanged. |
| Post-fix offline test protocol (corrected retrieval) | `test-offline-75495095f7.json` | PRISM **90.62%** current-state (87/96) / **66.67%** all (200/300); best comparator `hybrid` 70.83% / 41.67% (+19.79 pp, 95% CI [+16.67, +22.92] pp, McNemar p=0.00055); grounded-only **P@5 73.96%, Recall@5 54.58%, F1 62.81%, MRR 0.740** (raw fallback mean 1.18/query excluded). |
| Extended eval / ablations | `extended-eval-test-9511c701bb.json` | 9 variants; `prism_full` 90.62% current / 66.67% all, grounded P@5 73.96% / Recall 54.58%; no_hypothesis_test -22.92 pp, quality/missingness -3.12 pp, episode grouping -2.08 pp (ns), raw fallback -18.75 pp (`n/a` retrieval), `no_persona_memory` 0.00 pp (honest boundary); bundle accuracy 33.33% (36/108); reference validity **720/720**; feedback gain **+8.33 pp**; 10k retrieval **p95 7.23 ms**; storage **8.09x** smaller per 100 episodes. |
| Real BGE-small + MiniLM diagnostic | `retrieval_bge_test_full.json` | Full 300 questions, deterministic answer rule: `prism_lexical` and `prism_bge_rerank` both 66.67% all / 90.62% current, grounded P@5 73.96% / Recall 54.58% / F1 62.81% / MRR 0.740; dense BGE alone 38.0% all / 64.58% current; BGE+reranker p50 277.7 ms / p95 367.4 ms vs lexical 7.1 / 11.6 ms. Not LLM Tier A. |
| AMI 2018 real notifications (protected) | `ami2018_real_eval.json` | `prism_episode_beta` 74.03% vs `flat_window_beta` 69.87% (+4.16 pp, not significant); edge comes from screen state; episode grouping -1.40 pp. |
| 4-persona held-out action baseline | `persona_action_eval_deterministic_memory_fallback.json` | Deterministic fallback 64.58% (124/192), 100% invariants, p50 8.91 ms. |
| Full small-model action eval | `persona_action_eval_qwen3_06b_full.json` | Local `qwen3:0.6b` (<=2B) on all 192 held-out rows: **64.583%** action accuracy (= deterministic same slice), 0% fallback, 100% citation/authorization/action-only invariants, p50 **20.23 s**, p95 26.34 s, wall 5484.9 s. No reply text scored. |
| FastAPI action route smoke | `persona_action_fastapi_qwen3_06b_smoke.json` | Reduced 8-row TestClient smoke (`strategy=direct`): 8/8 correct, 0% fallback, 100% invariants, HTTP wall p50 16.93 s / p95 19.34 s. |
| Agentic evaluation | `agentic_eval.json` | Local `gemma2:2b` (2.6B, above <=2B target), 60 scenarios: 68.33% claim accuracy, 60.00% top-1, 45% rule fallback, 0 unapproved leaks, p50 11.9 s. |
| LangGraph / live contracts / Worklet2 block | `tests/test_langgraph_agent.py`, `tests/test_live_contracts.py`, `tests/test_worklet2_memory_block.py` | Optional compiled LangGraph graph with citation validation/rules fallback; live `/v1` + `/v2` Worklet 1/3 flows; Worklet 2 prediction consumes L1-L4 level, anomaly IDs and explicit-correction flags. |
| Reduced public/matched runs | `public_bench_*_reduced.json`, `test-matched-prism-reduced.json` | Reduced-scope only; official/full runs NOT RUN. |
| Worklet 2 synthetic benchmarks | `results/worklet2/{bench,test,test_shifted}.json` | Held-out synthetic users only; no real phone/model/human-label run. |

Full tables and honest limitations: [docs/EVALUATION.md](docs/EVALUATION.md), [STATUS.md](STATUS.md), [docs/WORKLET2.md](docs/WORKLET2.md).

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

The Tier A command attempts real BGE/MiniLM and a real model for BM25/dense/hybrid/last-write/PRISM only; a partial dev slice is recorded at `results/dev-A-09381740db.json` (`qwen3:0.6b` + BGE-small + MiniLM), and a full-300 BGE+MiniLM retrieval diagnostic under the deterministic answer rule is in `results/retrieval_bge_test_full.json`; neither is the full dense Tier A LLM run. Reduced unofficial public/matched runners are available via `prism public-bench` and `prism bench-matched-baselines`; measured results are in `results/public_bench_*_reduced.json` and `results/test-matched-prism-reduced.json`. Mem0/A-MEM adapters also ran 5-item live smoke tests with local `gemma2:2b` (`results/baseline_smoke_*.json`); full matched 300-question test-set and official public benchmark runs are NOT RUN; `bench --tier B`, `C`, `D` deliberately report NOT RUN. Do not claim these have been reproduced. `uv.lock` could not be resolved in the offline environment. The optional Streamlit client is untested; tests were run on Windows 11 / Python 3.12.4. `uv run streamlit run dashboard/app.py` is the optional HTTP client once installed, alongside the running demo API. No API key is stored in source.

Optional Worklet 2 local model (loopback only): set `PRISM_W2_MODEL` (for example `qwen2.5:3b-instruct`) and optionally `PRISM_W2_MODEL_URL` (default `http://127.0.0.1:11434/v1`). Without it, Worklet 2 uses its deterministic rules only.

## Serving, tokens, and offline sync

For normal local serving set `PRISM_CLIENT_TOKENS` to a JSON mapping of tokens to principals with `user_id`, `role` (`owner`, `reader`, `perception`, `worklet3`), `scopes` and `sensitivities`. No production token is supplied. Then `uv run prism serve`. Bind is localhost, one worker. `uv run prism seed` loads synthetic dev data. `uv run prism reindex` rebuilds the SQLite projection/FTS. It does not rebuild an unimplemented Qdrant index.

The authenticated service exposes `POST /v1/claim`, which runs the ledger -> appraiser -> predictor pipeline and returns the supplied Team 2 -> 3 lean handoff `w2_to_w3.claim.v1` (v1.3.0-lean, schema `contracts/claim_v1.schema.json`) with `evidence`, `memory`/episode references, `retrieved_memories`, ranked `predicted_user_actions` and non-authoritative `advisory`; every response keeps `authorization: not_determined_by_memory`. With missing or conflicting memory it returns `prediction_status: abstained`.

Worklet 2 routes live under `/v2` (`/v2/handoff`, `/v2/events`, `/v2/feedback`, `/v2/memory`, `/v2/consent`, `/v2/settle`, `/v2/demo`, and others); see `contracts/openapi.json` and [docs/WORKLET2.md](docs/WORKLET2.md).

Offline capture queue commands:

```powershell
uv run prism sync-status
uv run prism sync-push --server http://127.0.0.1:8000
```

## Project layout and documentation

- `src/prism_memory/` — core package (`worklet2/`, `api/`, `ledger/`, `beliefs/`, `inference/`, `predict/`, `appraise/`, `agent/`, `agentic/`, `sync/`, `eval/`, `ingest/`).
- `contracts/` — claim, handoff, action-label, OpenAPI, and `contracts/worklet2/` schemas.
- `data/` — synthetic and real-format datasets, scenarios, regenerated action-only SFT data, `DATA_CARD.md`.
- `results/` — measured artifacts only (no fabricated numbers); see `NOT_RUN.md` for unrun scopes.
- `dashboard/` — learning demo, workbench, `/worklet2` page, optional Streamlit app.
- `scripts/` — utility and benchmark scripts (`bench_worklet2.py`, etc.).
- `docs/WORKLET2.md` — Worklet 2 end-to-end guide.
- `docs/EVALUATION.md` — generated measured-results report.
- `docs/ARCHITECTURE.md`, `docs/INTEGRATION.md`, `docs/ACTION_SPACE.md`, `docs/COMPONENT_CHOICES.md` — architecture, contracts, action space, component rationale.
- `docs/REPORT.md`, `docs/SLIDES.md`, `docs/VIVA_QA.md`, `docs/DEMO_VIDEO_SCRIPT.md`, `docs/TEAM_GUIDE.md` — presentation, Q&A, demo, and team material.
- `docs/NOVELTY.md`, `docs/LITERATURE.md`, `docs/PRODUCTION_AUDIT.md`, `docs/RENDER_DEPLOYMENT.md`, `docs/WORKBENCH.md` — novelty/literature, audit, deployment, workbench notes.
- `STATUS.md`, `DECISIONS.md`, `HUMAN_TODO.md` — current state, design decisions, and open human tasks.

## Troubleshooting

- `doctor` warns if no LLM; tests/demo are offline and do not need a real LLM. Free-text extraction without a model is quarantined.
- Network failure: install dependencies in a connected environment; use `requirements-render.txt` for pinned direct dependencies.
- FTS5 unavailable: use a standard Python SQLite build with FTS5.
- Port occupied: `uv run prism demo --port 8001`.
- HTTP 401: paste current local demo token; no default production token. HTTP 403: role or scope not allowed.
- Official Worklet 1 field names unknown: do not substitute this provisional contract for the real one.

Read `STATUS.md`, `DECISIONS.md`, `HUMAN_TODO.md`, and `docs/NOVELTY.md` before review.

## Render deployment

See [docs/RENDER_DEPLOYMENT.md](docs/RENDER_DEPLOYMENT.md) for the free-tier Blueprint, token configuration, restart behavior, and external keep-alive monitor. This hosted mode is synthetic-only and ephemeral; do not use real persona data. The Render service is not yet deployed.
