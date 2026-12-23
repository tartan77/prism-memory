"""Isolated JSONL subprocess adapter for A-MEM (WujiangXu/A-mem-sys).

Pinned commit: f303dfc71e07bdc787f4bc135d4cea328ae30e99
Use one subprocess per persona history (creating a second AgenticMemorySystem
in the same process resets the shared Chroma store).

Protocol on stdin/stdout (one JSON object per line; logs go to stderr):
  {"cmd": "reset"}
  {"cmd": "add",    "episode_id": "...", "text": "...", "timestamp": "..."}
  {"cmd": "search", "query": "...", "top_k": 5}
  {"cmd": "stats"}

Honest safeguards (see MASTER_PROMPT.md §7):
- Disables Chroma telemetry (`ANONYMIZED_TELEMETRY=False`).
- Uses `openai` backend via `OPENAI_BASE_URL` (A-MEM's Ollama backend swallows errors).
- Counts silent `analyze_content` failures (empty keywords) and flags > 2%.
- Maps note IDs back to source `episode_id` for fair cross-system relevance scoring.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')


def _log(msg: str) -> None:
    print(f'[amem-adapter] {msg}', file=sys.stderr, flush=True)


def _build_system():
    from agentic_memory.memory_system import AgenticMemorySystem  # type: ignore[import-not-found]

    llm_model = os.getenv('LLM_MODEL')
    llm_url = os.getenv('LLM_BASE_URL', 'http://localhost:11434/v1')
    llm_key = os.getenv('LLM_API_KEY', 'ollama')
    embed_model = os.getenv('EMBED_MODEL', 'BAAI/bge-small-en-v1.5')
    if not llm_model:
        raise RuntimeError('Set LLM_MODEL to a verified real model before running A-MEM adapter')

    os.environ.setdefault('OPENAI_BASE_URL', llm_url)
    os.environ.setdefault('OPENAI_API_KEY', llm_key)
    return AgenticMemorySystem(
        model_name=embed_model,
        llm_backend='openai',
        llm_model=llm_model,
    )


def main() -> int:
    system = None
    note_to_episode: dict[str, str] = {}
    stats = {'adds': 0, 'searches': 0, 'errors': 0, 'empty_keyword_failures': 0}

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get('cmd')
            if cmd == 'stats':
                rate = stats['empty_keyword_failures'] / stats['adds'] if stats['adds'] else 0.0
                resp = {
                    'ok': True,
                    'stats': {
                        **stats,
                        'empty_keyword_rate': round(rate, 4),
                        'exceeds_2pct_failure_gate': rate > 0.02,
                    },
                }
            elif cmd == 'reset':
                if system is not None:
                    raise RuntimeError('Spawn a fresh subprocess per history for A-MEM (shared Chroma reset hazard)')
                system = _build_system()
                note_to_episode.clear()
                resp = {'ok': True}
            elif cmd == 'add':
                if system is None:
                    system = _build_system()
                ep_id = str(req.get('episode_id') or '')
                ts = str(req.get('timestamp') or '')
                note_id = system.add_note(content=req['text'], time=ts)
                note_to_episode[str(note_id)] = ep_id
                note = system.read(note_id)
                if not getattr(note, 'keywords', None):
                    stats['empty_keyword_failures'] += 1
                stats['adds'] += 1
                resp = {'ok': True, 'note_id': str(note_id), 'episode_id': ep_id}
            elif cmd == 'search':
                if system is None:
                    system = _build_system()
                k = int(req.get('top_k', 5))
                ranked = system.search(req['query'], k=k)
                context_text = system.find_related_memories_raw(req['query'], k=k)
                formatted = []
                for item in ranked:
                    nid = str(item.get('id', ''))
                    formatted.append({
                        'id': nid,
                        'text': item.get('content', ''),
                        'episode_id': note_to_episode.get(nid),
                        'score': item.get('score'),
                    })
                stats['searches'] += 1
                resp = {'ok': True, 'results': formatted, 'context_raw': context_text}
            else:
                resp = {'ok': False, 'error': f'unknown command: {cmd}'}
        except Exception as exc:
            stats['errors'] += 1
            _log(f'{type(exc).__name__}: {exc}')
            resp = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        print(json.dumps(resp, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
