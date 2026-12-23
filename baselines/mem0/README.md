# Mem0 OSS Baseline Adapter (`baselines/mem0/adapter.py`)

Status: **Adapter implemented, benchmark NOT RUN** in the slim offline venv.

Target pin: `mem0ai[nlp]==2.2.1` (use a dedicated venv because Mem0 requires `protobuf<7`).

## Setup & smoke test (requires internet + local Ollama or OpenAI-compatible LLM)
```powershell
uv venv --python 3.12 baselines\mem0\.venv
uv pip install --python baselines\mem0\.venv\Scripts\python.exe "mem0ai[nlp]==2.2.1" fastembed spacy "protobuf<7"
baselines\mem0\.venv\Scripts\python.exe -m spacy download en_core_web_sm

$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "gemma2:2b"
$env:LLM_API_KEY = "ollama"
$env:EMBED_MODEL = "BAAI/bge-small-en-v1.5"
$env:EMBED_DIMS = "384"

baselines\mem0\.venv\Scripts\python.exe baselines\mem0\adapter.py
```

Send JSONL commands on stdin:
```json
{"cmd": "reset", "user_id": "smoke"}
{"cmd": "add", "user_id": "smoke", "episode_id": "ep-1", "timestamp": "2026-12-01T09:00:00+00:00", "text": "Declines calls during meetings."}
{"cmd": "search", "user_id": "smoke", "query": "calls in meetings", "top_k": 5}
{"cmd": "stats"}
```
