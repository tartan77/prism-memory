"""Export chat-format SFT (QLoRA) train/val JSONL datasets for persona fine-tuning.

Builds strictly chronological 80% train / 20% val splits from the 4 rich personas
(`aarav`, `meera`, `kabir`, `ananya`) across all 4 relationships (`mom`,
`delivery_person`, `friend`, `colleague`).

Key design rule (why this outperforms naive fine-tuning):
- Static/changing FACTS stay inside the grounded `<PERSONA_BRIEF>` RAG input.
- The 7B LLM is fine-tuned to internalize **persona-consistent reasoning, action
  selection, natural in-character reply style, strict JSON formatting, and safe
  evidence citations** — never baking un-erasable secrets into weights.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from prism_memory.eval.personas4 import PERSONA_PROFILES, generate_personas4
from prism_memory.inference.persona import build_persona_brief
from prism_memory.schema.models import Observation
from prism_memory.storage.store import Store

ROOT = Path(__file__).resolve().parents[3]

SFT_SYSTEM = (
    'You are the personalized Digital Twin for the given user. '
    'Use ONLY the grounded <PERSONA_BRIEF> and incoming situation to choose the user\'s '
    'action ("reply_now", "wait", "decline", or "propose_time"), write a short natural '
    'reply in the user\'s own voice matching their relationship with the caller, explain '
    'briefly, cite valid memory IDs, and always output "authorization": "not_determined_by_memory". '
    'Return ONLY valid JSON.'
)

_REPLY_TEMPLATES: dict[tuple[str, str, str], str] = {
    ('aarav', 'mom', 'reply_now'): 'Hey Mom, picking up now!',
    ('aarav', 'mom', 'wait'): 'Mom, wrapping up a call — calling you back in 5 minutes.',
    ('aarav', 'mom', 'decline'): 'In a strict meeting Mom, will call you right after!',
    ('aarav', 'mom', 'propose_time'): 'Mom, can I call you at 7 PM after work?',
    ('aarav', 'delivery_person', 'reply_now'): 'Hi, coming down to collect the package.',
    ('aarav', 'delivery_person', 'wait'): 'Please leave it at the gate, I\'ll grab it shortly.',
    ('aarav', 'delivery_person', 'decline'): 'In a meeting right now, please leave it with security.',
    ('aarav', 'delivery_person', 'propose_time'): 'Could you deliver after 6 PM today?',
    ('aarav', 'friend', 'reply_now'): 'Hey! Free for a quick chat.',
    ('aarav', 'friend', 'wait'): 'Ping you in a bit, finishing a focus block.',
    ('aarav', 'friend', 'decline'): 'Heads down in a meeting — text me instead!',
    ('aarav', 'friend', 'propose_time'): 'Let\'s catch up tonight around 8?',
    ('aarav', 'colleague', 'reply_now'): 'Sure, jumping on the call now.',
    ('aarav', 'colleague', 'wait'): 'Give me 10 minutes to finish this task.',
    ('aarav', 'colleague', 'decline'): 'In deep work right now — please send a Slack update.',
    ('aarav', 'colleague', 'propose_time'): 'Can we sync at 4 PM or share notes async?',

    ('meera', 'mom', 'reply_now'): 'Hi Ma, I\'m here — everything okay?',
    ('meera', 'mom', 'wait'): 'Ma, stepping out of the ward in 2 minutes and calling you.',
    ('meera', 'mom', 'decline'): 'In a procedure Ma, calling you right away once done.',
    ('meera', 'mom', 'propose_time'): 'Ma, let\'s do our 8:30 PM check-in call.',
    ('meera', 'delivery_person', 'reply_now'): 'Yes, please hand it over at reception.',
    ('meera', 'delivery_person', 'wait'): 'Please leave it at the reception desk, thank you.',
    ('meera', 'delivery_person', 'decline'): 'On hospital rounds right now — please drop at reception.',
    ('meera', 'delivery_person', 'propose_time'): 'Can you come during the evening slot after my shift?',
    ('meera', 'friend', 'reply_now'): 'Hey! So good to hear from you.',
    ('meera', 'friend', 'wait'): 'On duty right now, will call you after my shift!',
    ('meera', 'friend', 'decline'): 'Keeping friend calls muted on rounds — catch up tonight!',
    ('meera', 'friend', 'propose_time'): 'Free to chat around 9 PM after dinner?',
    ('meera', 'colleague', 'reply_now'): 'Yes, tell me about the consult.',
    ('meera', 'colleague', 'wait'): 'Finishing a patient note, calling right back.',
    ('meera', 'colleague', 'decline'): 'Unavailable briefly — message urgent vitals.',
    ('meera', 'colleague', 'propose_time'): 'Let\'s review at handoff in 30 minutes.',

    ('kabir', 'mom', 'reply_now'): 'Hey Mom! What\'s up?',
    ('kabir', 'mom', 'wait'): 'Two mins Mom, wrapping a design screen.',
    ('kabir', 'mom', 'decline'): 'On a deadline sprint, call you shortly!',
    ('kabir', 'mom', 'propose_time'): 'Talk around dinner time, Mom?',
    ('kabir', 'delivery_person', 'reply_now'): 'Hey, I\'m home — ringing the bell works!',
    ('kabir', 'delivery_person', 'wait'): 'Please drop it by the door, thanks!',
    ('kabir', 'delivery_person', 'decline'): 'Just text me the OTP/drop spot, thanks.',
    ('kabir', 'delivery_person', 'propose_time'): 'Can you try again in half an hour?',
    ('kabir', 'friend', 'reply_now'): 'Yoo, what\'s going on!',
    ('kabir', 'friend', 'wait'): 'Gimme 5 mins, text me on WhatsApp!',
    ('kabir', 'friend', 'decline'): 'Mid-sprint bro, drop a voice note!',
    ('kabir', 'friend', 'propose_time'): 'Call me late night around 11 if you\'re up!',
    ('kabir', 'colleague', 'reply_now'): 'Sure, quick call works — sending Figma link.',
    ('kabir', 'colleague', 'wait'): 'Checking the Loom first, ping you in a bit.',
    ('kabir', 'colleague', 'decline'): 'Not taking early calls — send feedback async!',
    ('kabir', 'colleague', 'propose_time'): 'Let\'s move this call after 11:30 AM or share async.',

    ('ananya', 'mom', 'reply_now'): 'Hi Amma, good to hear from you.',
    ('ananya', 'mom', 'wait'): 'Amma, finishing a reading block — call you shortly.',
    ('ananya', 'mom', 'decline'): 'In a lab meeting Amma, will talk soon.',
    ('ananya', 'mom', 'propose_time'): 'Amma, let\'s speak during our Sunday 6 PM video call.',
    ('ananya', 'delivery_person', 'reply_now'): 'Please deliver to the front desk now.',
    ('ananya', 'delivery_person', 'wait'): 'Please leave the parcel at the security gate.',
    ('ananya', 'delivery_person', 'decline'): 'In a study block — kindly leave it at the gate.',
    ('ananya', 'delivery_person', 'propose_time'): 'Please deliver between 1 PM and 2 PM.',
    ('ananya', 'friend', 'reply_now'): 'Hey! I have a few free minutes.',
    ('ananya', 'friend', 'wait'): 'In a blocked slot right now, will reply at 7 PM.',
    ('ananya', 'friend', 'decline'): 'Muted notifications during deadline prep — catch up after.',
    ('ananya', 'friend', 'propose_time'): 'Let\'s talk after 7 PM when I check messages.',
    ('ananya', 'colleague', 'reply_now'): 'Yes, let\'s discuss during office hours.',
    ('ananya', 'colleague', 'wait'): 'Reviewing the draft first; will follow up shortly.',
    ('ananya', 'colleague', 'decline'): 'Outside office hours — please email unless urgent.',
    ('ananya', 'colleague', 'propose_time'): 'Could we book a 15-minute slot tomorrow at 11 AM?',
}


def export_sft(
    out_dir: Path | None = None,
    *,
    events_per_persona: int = 160,
) -> dict[str, Any]:
    """Generate chronological train/val chat JSONL files for QLoRA fine-tuning."""
    target_dir = out_dir or (ROOT / 'data')
    target_dir.mkdir(parents=True, exist_ok=True)
    data = generate_personas4(events_per_persona=events_per_persona)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for p in data['personas']:
        pid = p['user_id']
        prof = PERSONA_PROFILES[pid]
        # Build grounded brief using Store so memory_ids & policies are real PRISM IDs
        s = Store(':memory:')
        try:
            s.batch([Observation.model_validate(e) for e in p['events']])
            bs = [
                b for b in s.scoped('beliefs', pid, ['general'], ['general'])
                if b['approval_status'] == 'approved' and b['epistemic_status'] == 'active'
            ]
        finally:
            s.close()

        brief = build_persona_brief(bs, p['policies'])
        id_by_pred = {b['predicate']: b['id'] for b in bs}
        logs = sorted(p['interactions'], key=lambda x: (x['timestamp'], x['event_index']))
        cut = int(len(logs) * 0.8)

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
            }
            assistant_obj = {
                'action': act,
                'reply_as_persona': _REPLY_TEMPLATES.get((pid, rel, act), f'Choosing to {act}.'),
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
