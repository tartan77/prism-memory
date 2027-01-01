"""Export chat-format SFT train/val JSONL datasets for action-prediction fine-tuning.

Builds strictly chronological 80% train / 20% val splits from the 4 rich personas
(`aarav`, `meera`, `kabir`, `ananya`) across all 4 relationships (`mom`,
`delivery_person`, `friend`, `colleague`).

Scope boundary:
- PRISM is memory + prediction. The target is ONLY the predicted action
  (`reply_now`, `wait`, `decline`, `propose_time`) with brief reasoning and
  grounded citation IDs. No reply text is generated or learned.
- Static/changing FACTS stay inside the grounded `<PERSONA_BRIEF>` RAG input;
  they are never baked into model weights.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from prism_memory.eval.personas4 import PERSONA_PROFILES, generate_personas4
from prism_memory.inference.persona import build_persona_brief
from prism_memory.schema.models import Observation
from prism_memory.storage.store import Store

ROOT = Path(__file__).resolve().parents[3]

SFT_SYSTEM = (
    'You are the personalized action predictor for the given user. '
    'Use ONLY the grounded <PERSONA_BRIEF> and incoming situation to predict the user\'s '
    'most likely action ("reply_now", "wait", "decline", or "propose_time"), explain briefly, '
    'cite valid memory IDs, and always output "authorization": "not_determined_by_memory". '
    'Do NOT write, draft, or suggest message text: downstream decides how/what to say. '
    'Return ONLY valid JSON.'
)


def export_sft(
    out_dir: Path | None = None,
    *,
    events_per_persona: int = 160,
) -> dict[str, Any]:
    """Generate chronological train/val chat JSONL files for action-prediction fine-tuning."""
    target_dir = out_dir or (ROOT / 'data')
    target_dir.mkdir(parents=True, exist_ok=True)
    data = generate_personas4(events_per_persona=events_per_persona)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for p in data['personas']:
        pid = p['user_id']
        prof = PERSONA_PROFILES[pid]
        # Build grounded brief using Store so memory_ids & policies are real PRISM IDs
        # and only from events before the validation split, so no brief contains a later outcome.
        logs = sorted(p['interactions'], key=lambda x: (x['timestamp'], x['event_index']))
        cut = int(len(logs) * 0.8)
        later = {f"{pid}-ep-{x['event_index']:03d}" for x in logs[cut:]}
        limit = datetime.fromisoformat(logs[cut]['timestamp'])
        past = [o for o in (Observation.model_validate(e) for e in p['events'])
                if o.recording_id not in later and (o.recording_start is None or o.recording_start < limit)]
        s = Store(':memory:')
        try:
            s.batch(past)
            bs = [
                b for b in s.scoped('beliefs', pid, ['general'], ['general'])
                if b['approval_status'] == 'approved' and b['epistemic_status'] == 'active'
            ]
        finally:
            s.close()

        brief = build_persona_brief(bs, p['policies'])
        id_by_pred = {b['predicate']: b['id'] for b in bs}

        for idx, item in enumerate(logs):
            rel = item['relationship']
            act = item['action']
            cites = [cid for cid in (id_by_pred.get(f'call_action_{rel}'),) if cid]
            user_payload = {
                'user_id': pid,
                'persona_style': prof['label'],
                'incoming': {
                    'relationship': rel,
                    'activity': item['activity'],
                    'busy_state': item['busy_state'],
                    'place': item['place'],
                    'part_of_day': item['part_of_day'],
                },
                'persona_brief': brief['prompt_text'],
                'memories': [
                    {
                        'id': b['id'],
                        'statement': b.get('statement') or f"{b.get('predicate')}: {b.get('value')}",
                        'memory_type': b.get('memory_type'),
                        'confidence': round(float(b.get('confidence', 0.0)), 3),
                    }
                    for b in bs
                ],
            }
            assistant_obj = {
                'action': act,
                'reasoning': (
                    f'Matches {pid} ({prof["label"]}) habit for {rel} while '
                    f'{item["busy_state"]} ({item["activity"]} at {item["place"]}, {item["part_of_day"]}).'
                ),
                'cited_ids': cites,
                'authorization': 'not_determined_by_memory',
            }
            record = {
                'id': f'{pid}-sft-{idx:03d}',
                'user_id': pid,
                'relationship': rel,
                'expected_action': act,
                'messages': [
                    {'role': 'system', 'content': SFT_SYSTEM},
                    {'role': 'user', 'content': json.dumps(user_payload, ensure_ascii=False)},
                    {'role': 'assistant', 'content': json.dumps(assistant_obj, ensure_ascii=False)},
                ],
            }
            (train_rows if idx < cut else val_rows).append(record)

    train_path = target_dir / 'sft_persona_train.jsonl'
    val_path = target_dir / 'sft_persona_val.jsonl'
    train_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train_rows) + '\n', encoding='utf-8')
    val_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_rows) + '\n', encoding='utf-8')

    return {
        'train_path': str(train_path),
        'train_count': len(train_rows),
        'train_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
        'val_path': str(val_path),
        'val_count': len(val_rows),
        'val_sha256': hashlib.sha256(val_path.read_bytes()).hexdigest(),
        'personas': [p['user_id'] for p in data['personas']],
        'relationships': list(data['relationships']),
    }
