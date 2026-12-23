# Human TODO
- Record the 3 demo videos using [docs/DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md) (divide work: record / narrate / edit / verify metrics).
- Run the Mem0 and A-MEM baseline adapters (`baselines/mem0/adapter.py`, `baselines/amem/adapter.py`) in dedicated venvs using local Ollama (`gemma2:2b` is already downloaded locally — start Ollama first) or an approved OpenAI-compatible endpoint, and add measured rows to the comparison table.
- Optionally run the real LLM agentic evaluation: start Ollama, then `$env:LLM_MODEL="gemma2:2b"; .venv\Scripts\python.exe -m prism_memory.agentic.eval`.
- Obtain assigned baseline list and confirm CAT-1 exam date and whether "0.2%" means percentage points or relative percent.
- Obtain real Worklet 1 JSON samples / official `.proto` when ready (schema integration deferred per supervisor guidance) and confirm Appraiser/Prediction ownership with Worklet 3.
- Author 3 independent hand-written scenarios to supplement the synthetic PRISM-Persona benchmark; label 50 judge samples (two members) if an unofficial judge is used on LongMemEval.
- Review `docs/NOVELTY.md` against full paper PDFs (not abstracts only) before making algorithmic novelty claims at CAT-1.
- Note: `prism-memory-main` was extracted from a zip without `.git` metadata — copy changes back into your real Git clone before pushing to GitHub.
