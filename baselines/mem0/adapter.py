"""Isolated JSONL subprocess adapter for Mem0 OSS (mem0ai[nlp]==2.2.1).

Protocol on stdin/stdout (one JSON object per line; all library logs go to stderr):
  {"cmd": "reset",  "user_id": "..."}
  {"cmd": "add",    "user_id": "...", "episode_id": "...", "text": "...", "timestamp": "..."}
  {"cmd": "search", "user_id": "...", "query": "...", "top_k": 5}
  {"cmd": "stats"}

Run inside the dedicated Mem0 venv (to avoid protobuf<7 vs protobuf>=7 conflict):
  .venv\\Scripts\\python.exe adapter.py

Honest safeguards (see MASTER_PROMPT.md §7):
- Disables telemetry (`MEM0_TELEMETRY=False`).
- Uses per-run local Qdrant path via `MEM0_QDRANT_PATH` env var (never `/tmp/qdrant`).
- Includes timestamp inside text because OSS Mem0 does not index `timestamp`.
- Uses `filters={"user_id": ...}` and `top_k=...` as required by mem0ai 2.2.1.
- Never invents results: if dependencies or LLM endpoint are absent, reports error cleanly.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('MEM0_TELEMETRY', 'False')


def _log(msg: str) -> None:
    print(f'[mem0-adapter] {msg}', file=sys.stderr, flush=True)


def _build_memory(qdrant_path: str):
    from mem0 import Memory  # type: ignore[import-not-found]

    llm_url = os.getenv('LLM_BASE_URL', 'http://localhost:11434/v1')
    llm_model = os.getenv('LLM_MODEL')
    llm_key = os.getenv('LLM_API_KEY', 'ollama')
    embed_model = os.getenv('EMBED_MODEL', 'BAAI/bge-small-en-v1.5')
    embed_dims = int(os.getenv('EMBED_DIMS', '384'))
    if not llm_model:
        raise RuntimeError('Set LLM_MODEL to a verified real model before running Mem0 adapter')

    config = {
        'llm': {
            'provider': 'openai',
            'config': {
                'model': llm_model,
                'api_key': llm_key,
                'openai_base_url': llm_url,
                'temperature': 0.0,
            },
        },
        'embedder': {
            # FastEmbed runs BGE-small via ONNX runtime (the setup installs fastembed,
            # not sentence-transformers/torch); it is a real neural embedder.
            'provider': 'fastembed',
            'config': {
                'model': embed_model,
                'embedding_dims': embed_dims,
            },
        },
        'vector_store': {
            'provider': 'qdrant',
            'config': {
                'collection_name': 'prism_mem0_eval',
                'path': qdrant_path,
                'embedding_model_dims': embed_dims,
            },
        },
    }
    return Memory.from_config(config)


def main() -> int:
    run_dir = Path(os.getenv('MEM0_DIR') or tempfile.mkdtemp(prefix='prism_mem0_'))
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ['MEM0_DIR'] = str(run_dir)
    qdrant_path = os.getenv('MEM0_QDRANT_PATH') or str(run_dir / 'qdrant')
    memory = None
    stats = {'adds': 0, 'searches': 0, 'errors': 0, 'episode_ids': []}

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get('cmd')
            if cmd == 'stats':
                resp = {'ok': True, 'stats': {k: (len(v) if k == 'episode_ids' else v) for k, v in stats.items()}}
            elif cmd == 'reset':
                if memory is None:
                    memory = _build_memory(qdrant_path)
                memory.delete_all(user_id=req['user_id'])
                stats = {'adds': 0, 'searches': 0, 'errors': 0, 'episode_ids': []}
                resp = {'ok': True}
            elif cmd == 'add':
                if memory is None:
                    memory = _build_memory(qdrant_path)
                ts = req.get('timestamp') or ''
                ep_id = req.get('episode_id') or ''
                text = f'[{ts}] {req["text"]}' if ts else req['text']
                memory.add(
                    text,
                    user_id=req['user_id'],
                    metadata={'episode_id': ep_id, 'timestamp': ts},
                )
                stats['adds'] += 1
                stats['episode_ids'].append(ep_id)
                resp = {'ok': True, 'episode_id': ep_id}
            elif cmd == 'search':
                if memory is None:
                    memory = _build_memory(qdrant_path)
                res = memory.search(
                    req['query'],
                    top_k=int(req.get('top_k', 5)),
                    filters={'user_id': req['user_id']},
                )
                items = res.get('results', res) if isinstance(res, dict) else res
                formatted = []
                for it in items:
                    meta = it.get('metadata') or {}
                    formatted.append({
                        'id': it.get('id'),
                        'text': it.get('memory') or it.get('text') or '',
                        'score': it.get('score'),
                        'episode_id': meta.get('episode_id'),
                        'metadata': meta,
                    })
                stats['searches'] += 1
                resp = {'ok': True, 'results': formatted}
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
