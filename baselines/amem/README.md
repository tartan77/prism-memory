# A-MEM Baseline Adapter (`baselines/amem/adapter.py`)

Status: **Adapter implemented; 5-item live smoke test passed; full benchmark comparison NOT RUN.**

Target repository: `https://github.com/WujiangXu/A-mem-sys` at commit `f303dfc71e07bdc787f4bc135d4cea328ae30e99`.

## Setup & smoke test (requires internet + local Ollama or OpenAI-compatible LLM)
```powershell
python -m venv baselines\amem\.venv
git clone https://github.com/WujiangXu/A-mem-sys baselines\amem\repo
git -C baselines\amem\repo checkout f303dfc71e07bdc787f4bc135d4cea328ae30e99
baselines\amem\.venv\Scripts\python.exe -m pip install -e baselines\amem\repo

$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "gemma2:2b"
$env:LLM_API_KEY = "ollama"
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:OPENAI_API_KEY = "ollama"
$env:EMBED_MODEL = "BAAI/bge-small-en-v1.5"
$env:ANONYMIZED_TELEMETRY = "False"

baselines\amem\.venv\Scripts\python.exe baselines\amem\adapter.py
```

Important: spawn **one fresh subprocess per persona history** (creating a second `AgenticMemorySystem` in the same process resets the shared Chroma store).
The adapter automatically counts empty-keyword `analyze_content` failures and flags `exceeds_2pct_failure_gate: true` above 2%.
The repo is cloned outside Git (the smoke run used `%TEMP%\opencode\A-mem-sys`) and is not committed; only the adapter and its lock-pinned reference live here.

## Measured smoke result (2026-12-23)

- Artifact: `results/baseline_smoke_amem.json`; raw adapter responses: `results/baseline_smoke_amem.jsonl`.
- Environment: editable `agentic-memory` install at commit `f303dfc71e07bdc787f4bc135d4cea328ae30e99`, `sentence-transformers`
  `BAAI/bge-small-en-v1.5` (CPU), in-memory ChromaDB in a fresh subprocess, local Ollama `gemma2:2b` via the
  OpenAI-compatible endpoint (`OPENAI_BASE_URL=http://localhost:11434/v1`).
- 5-item smoke: **5/5 adds ok, 2 searches, 0 adapter errors, 0 empty-keyword failures** (`empty_keyword_rate` 0.0,
  `exceeds_2pct_failure_gate` false).
- Both queries returned the matching episode as the top hit (ep-1 for "calls during meetings", ep-2 for "mom calling").
- **This is an I/O smoke test only, not a benchmark comparison**; no accuracy is claimed from it. A matched-protocol
  full benchmark run remains NOT RUN.
