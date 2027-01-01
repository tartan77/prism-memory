"""The one place that decides how a caller is identified across worklets. Change it here only.

Placeholder scheme: the `caller_ref` Worklet 1 already puts on call events
("c_" + 16 hex characters of an HMAC of the saved name or shown number, keyed on the phone).

Known weaknesses of this placeholder:
* two saved contacts with the same name collide (the phone HMAC sees only the display name);
* renaming a contact starts a new history, because the old ref is not linked to the new name.

To reduce collisions and rename drift the phone normalises whitespace/case before hashing, and a
caller event may carry a stable key (`contact_ref`, `person_ref` or `caller_key`, e.g. a hash of the
address-book row id plus number) that wins when `caller_ref` is absent. Older events still work.
"""
from __future__ import annotations
import re
import unicodedata

_REF = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_STABLE_KEYS = ("contact_ref", "person_ref", "caller_key", "stable_contact_key")


def normalize_caller_name(name):
    """Case/whitespace/punctuation-normalised display name for aliasing, never stored raw."""
    text = unicodedata.normalize("NFKC", name or "").casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def caller_id(value, aliases=None):
    """The caller's ID from a Worklet 1 call event or history entry, or None when there is none.

    `aliases` is an optional mapping of normalised display name -> existing caller_ref, used by callers
    that need to reconcile a renamed or re-imported contact. Without a ready-made reference we return
    None rather than guessing from free text.
    """
    if not isinstance(value, dict):
        return None
    ref = value.get("caller_ref")
    if isinstance(ref, str) and _REF.match(ref):
        return ref
    for key in _STABLE_KEYS:
        candidate = value.get(key)
        if isinstance(candidate, str) and _REF.match(candidate):
            return candidate
    if aliases:
        for key in ("caller_name", "name", "display_name"):
            raw = value.get(key)
            if isinstance(raw, str) and raw:
                mapped = aliases.get(normalize_caller_name(raw)) or aliases.get(raw)
                if isinstance(mapped, str) and _REF.match(mapped):
                    return mapped
    return None
