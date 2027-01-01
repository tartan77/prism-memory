"""Which ledger events are about one person.

The ledger has no contact table. `Person.kind()` sorts an event into:

about      the person is the event's caller or counterpart ("contact:papa", "Papa"), or the habit is about them
           ("call_action_papa"), or their opaque id appears anywhere; erasing the person erases the event
mention    the name appears somewhere else. It may be an ordinary word (contacts are saved as "Office", "May" or
           "Will"), so it is reported and erased only when asked, because erasing cannot be undone
"""
from __future__ import annotations
import re
import unicodedata


def norm(value):
    """'contact:Ravi-Plumber' and 'Ravi Plumber' -> 'ravi_plumber'."""
    text = unicodedata.normalize('NFKC', str(value if value is not None else '')).strip().casefold()
    text = re.sub(r'^contact[:_-](?=.)', '', text)
    # Only punctuation and spaces: \W would also drop Indic vowel signs and make different names equal.
    return re.sub(r'[\s!-/:-@\[-`{-~]+', '_', text).strip('_')


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


_PERSON_FIELDS = ('counterpart', 'relationship', 'caller', 'caller_reference', 'contact', 'contact_ref', 'sender')
_ABOUT = r'(?:^|_)(?:call_action|interacted_with|(?:calls?|messages?|texts?)_(?:from|with|to|by))_'


def _pattern(options):
    # Not \b, because "_" joins words in predicates and ids.
    body = '|'.join(re.escape(o) for o in sorted(options, key=len, reverse=True))
    return re.compile(rf'(?<![^\W_])(?<![\u0900-\u0dff])(?:{body})(?![\w\u0900-\u0dff-])', re.IGNORECASE) if body else None


class Person:
    """`refs` are the ids and names that mean this person; `names` are only looked for in text."""

    def __init__(self, refs, names=()):
        self.keys = {k for k in map(norm, refs) if k}
        if not self.keys:
            raise ValueError('a person reference is required')
        # "c_7f2a" or "contact:a" is never an ordinary word, so it counts wherever it appears.
        ids = {r.strip() for r in refs if re.search(r'[\d_:]', r)} | {f'contact{sep}{k}' for k in self.keys for sep in ':_'}
        words = {n.strip().replace('_', ' ') for n in (*refs, *names)}
        self._id, self._word = _pattern(ids), _pattern({w for w in words if len(w) >= 2})
        self._habit = re.compile(_ABOUT + '(?:' + '|'.join(map(re.escape, self.keys)) + ')$')

    def kind(self, o):
        if any(norm(box.get(f)) in self.keys for box in (o.context, o.signals) for f in _PERSON_FIELDS):
            return 'about'
        if any(self._habit.search(norm(c.predicate)) for c in o.claims):
            return 'about'
        return self.kind_text('\n'.join((
            o.event_id, o.recording_id, o.raw_reference or '', o.text, o.activity, o.place, *_strings(o.context), *_strings(o.signals),
            *(s for c in o.claims for s in (c.predicate, c.quote or '', *_strings(c.value))))))

    def kind_text(self, text):
        if self._id.search(text):
            return 'about'
        return 'mention' if self._word and self._word.search(text.replace('_', ' ')) else None
