# Mem0 OSS Baseline Adapter (`baselines/mem0/adapter.py`)

Status: **Adapter implemented; 5-item live smoke test passed; full benchmark comparison NOT RUN.**

Target pin: `mem0ai[nlp]==2.2.1` (use a dedicated venv because Mem0 requires `protobuf<7`).
The embedder provider is `fastembed` (ONNX runtime, `BAAI/bge-small-en-v1.5`, 384 dims). An earlier draft used
`provider: huggingface`, which requires `sentence-transformers`/torch; the setup below installs `fastembed`, so the
adapter now uses that real neural embedder. The LLM is the local Ollama `gemma2:2b` via its OpenAI-compatible endpoint.

## Setup & smoke test (requires internet + local Ollama or OpenAI-compatible LLM)
```powershell
python -m venv baselines\mem0\.venv
baselines\mem0\.venv\Scripts\python.exe -m pip install "mem0ai[nlp]==2.2.1" fastembed spacy "protobuf<7"
baselines\mem0\.venv\Scripts\python.exe -m spacy download en_core_web_sm

$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "gemma2:2b"
$env:LLM_API_KEY = "ollama"
$env:EMBED_MODEL = "BAAI/bge-small-en-v1.5"
$env:EMBED_DIMS = "384"
$env:MEM0_DIR = "runtime\mem0_smoke"
$env:MEM0_QDRANT_PATH = "runtime\mem0_smoke\qdrant"
$env:MEM0_TELEMETRY = "False"

baselines\mem0\.venv\Scripts\python.exe baselines\mem0\adapter.py
```

Send JSONL commands on stdin:
```json
{"cmd": "reset", "user_id": "smoke"}
{"cmd": "add", "user_id": "smoke", "episode_id": "ep-1", "timestamp": "2026-12-01T09:00:00+00:00", "text": "Declines calls during meetings."}
{"cmd": "search", "user_id": "smoke", "query": "calls in meetings", "top_k": 5}
{"cmd": "stats"}
```

## Measured smoke result (2026-12-23)

- Artifact: `results/baseline_smoke_mem0.json`; raw adapter responses: `results/baseline_smoke_mem0.jsonl`.
- Environment: `mem0ai==2.2.1`, FastEmbed `BAAI/bge-small-en-v1.5` (ONNX, 384 dims), local Qdrant path
  `runtime/mem0_smoke/qdrant`, local Ollama `gemma2:2b` at `http://localhost:11434/v1`.
- 5-item smoke: **5/5 adds ok, 2 searches, 0 adapter errors**.
- Honest observations: query `"calls during meetings"` returned `ep-1` plus an LLM-extracted related memory; query
  `"mom calling"` also returned `ep-1` results rather than `ep-2`. **This is an I/O smoke test only, not a benchmark
  comparison**; no accuracy is claimed from it. A matched-protocol full benchmark run remains NOT RUN.
