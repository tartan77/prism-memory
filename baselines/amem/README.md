# A-MEM Baseline Adapter (`baselines/amem/adapter.py`)

Status: **Adapter implemented, benchmark NOT RUN** in the slim offline venv.

Target repository: `https://github.com/WujiangXu/A-mem-sys` at commit `f303dfc71e07bdc787f4bc135d4cea328ae30e99`.

## Setup & smoke test (requires internet + local Ollama or OpenAI-compatible LLM)
```powershell
uv venv --python 3.12 baselines\amem\.venv
git clone https://github.com/WujiangXu/A-mem-sys baselines\amem\repo
git -C baselines\amem\repo checkout f303dfc71e07bdc787f4bc135d4cea328ae30e99
uv pip install --python baselines\amem\.venv\Scripts\python.exe -e baselines\amem\repo

$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "gemma2:2b"
$env:LLM_API_KEY = "ollama"
$env:EMBED_MODEL = "BAAI/bge-small-en-v1.5"

baselines\amem\.venv\Scripts\python.exe baselines\amem\adapter.py
```

Important: spawn **one fresh subprocess per persona history** (creating a second `AgenticMemorySystem` in the same process resets the shared Chroma store).
The adapter automatically counts empty-keyword `analyze_content` failures and flags `exceeds_2pct_failure_gate: true` above 2%.
