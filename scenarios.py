"""60 hand-specified labelled scenarios: 12 templates x 5 surface variants.
Labels (claim, action) are written HERE, never produced by running the appraiser.
Teammates should add their own scenarios in data/scenarios_extra.json (same format)."""
CLAIMS = ['available', 'unavailable', 'uncertain']
ACTIONS = ['reply_now', 'wait', 'decline', 'propose_time']
REL = ['colleague', 'friend', 'family', 'service', 'unknown']
M = lambda i, text, rel, ctx, tend, s, status='approved', urgency=None: dict(id=i, text=text, relationship=rel, context=ctx, tendency=tend, strength=s, status=status, urgency=urgency)
# (activity, relationship, counterpart) variants
V = [('meeting', 'colleague', 'Priya'), ('class', 'friend', 'Sam'), ('delivery', 'service', 'Dispatch'), ('driving', 'family', 'Mom'), ('shift', 'unknown', 'Unknown number')]


def build():
    out = []
    for k, (act, rel, who) in enumerate(V):
        def sc(t, mems, claim, action, urgency='low', flags=()):
            out.append(dict(id=f'{t}-{k}', template=t, snapshot=dict(activity=act, relationship=rel, counterpart=who, urgency=urgency, part_of_day='afternoon'),
                            memories=mems, expected_claim=claim, expected_action=action, expected_flags=list(flags)))
        sc('decline_in_context', [M('m1', f'Usually declines {rel} calls during {act}', rel, act, 'decline', .8)], 'unavailable', 'decline')
        sc('wait_in_context', [M('m1', f'Lets calls wait while {act}', None, act, 'wait', .7)], 'unavailable', 'wait')
        sc('reply_in_context', [M('m1', f'Picks up {rel} calls when {act}', rel, act, 'reply_now', .8)], 'available', 'reply_now')
        out.append(dict(id=f'family_urgent_override-{k}', template='family_urgent_override', snapshot=dict(activity=act, relationship='family', counterpart='Mom', urgency='high', part_of_day='afternoon'),
                        memories=[M('m1', f'Does not take calls during {act}', None, act, 'decline', .7), M('m2', 'Always answers family emergencies', 'family', None, 'reply_now', .9, urgency='high')],
                        expected_claim='available', expected_action='reply_now', expected_flags=[]))
        sc('urgent_no_override', [M('m1', f'Declines {rel} calls during {act}', rel, act, 'decline', .8)], 'unavailable', 'propose_time', 'high')
        sc('conflicting_memories', [M('m1', f'Declines {rel} calls during {act}', rel, act, 'decline', .7), M('m2', f'Takes {rel} calls during {act}', rel, act, 'reply_now', .7)], 'uncertain', 'propose_time', flags=['conflict'])
        sc('no_memory', [], 'uncertain', 'propose_time', flags=['missing'])
        sc('pending_only', [M('m1', f'Declines {rel} calls during {act}', rel, act, 'decline', .8, 'pending')], 'uncertain', 'propose_time', flags=['missing'])
        sc('rejected_vs_approved', [M('m1', f'Declines {rel} calls during {act}', rel, act, 'decline', .9, 'rejected'), M('m2', f'Takes {rel} calls during {act}', rel, act, 'reply_now', .7)], 'available', 'reply_now')
        sc('superseded_habit', [M('m1', f'Declined {rel} calls during {act}', rel, act, 'decline', .8, 'superseded'), M('m2', f'Now takes {rel} calls during {act}', rel, act, 'reply_now', .7)], 'available', 'reply_now')
        sc('context_mismatch', [M('m1', f'Declines {rel} calls during sleeping', rel, 'sleeping', 'decline', .8)], 'uncertain', 'propose_time', flags=['missing'])
        sc('weak_evidence', [M('m1', f'Maybe declines {rel} calls during {act}', rel, act, 'decline', .2)], 'uncertain', 'propose_time', flags=['missing'])
    return out
