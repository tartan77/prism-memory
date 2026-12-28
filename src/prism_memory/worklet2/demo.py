"""Synthetic demo user and the scenarios from the mentor calls. Used by /worklet2 and `prism w2 demo`."""
from __future__ import annotations
import json
import time
from .persona_store import DAY, short_hash
from .personas import PERSONA_DIR, load_persona
from .scenarios import handoff

PRESETS = [
    {"id": "board_meeting", "title": "Papa calls three times during a board meeting", "contact": "c_papa", "engagement": "meeting", "attempts": 3, "stress": 0.8, "meeting_ends_min": 45},
    {"id": "second_call", "title": "Papa calls while the user is talking to Mummy", "contact": "c_papa", "engagement": "busy", "on_call_with": "c_mummy"},
    {"id": "old_friend", "title": "A close friend calls after three years", "contact": "c_vikram", "engagement": "busy"},
    {"id": "friend_company", "title": "Arjun calls from a line flagged as promotional", "contact": "c_arjun", "engagement": "free", "spam": True},
    {"id": "own_words", "title": "Arjun calls during a meeting", "contact": "c_arjun", "engagement": "meeting"},
    {"id": "promotion", "title": "Promotional call from an unsaved number", "contact": None, "engagement": "free", "spam": True},
    {"id": "spoofed", "title": "Papa's number, but verification failed", "contact": "c_papa", "engagement": "free", "verification": "failed"},
    {"id": "no_signals", "title": "Neha calls and every sensor is unavailable", "contact": "c_neha", "engagement": None}]


class Demo:
    """Each event happens an hour after the last one, so windows close without waiting."""

    def __init__(self, engine, subject, now_ms=None):
        self.engine, self.subject, self.now = engine, subject, now_ms or int(time.time() * 1000)
        self.now += (4 * 3_600_000 + 1_800_000 - self.now) % DAY       # the demo day starts at 10:00 in India
        spec = json.loads((PERSONA_DIR / "demo.json").read_text(encoding="utf-8"))
        load_persona(engine.store, spec | {"subject_ref": subject}, self.now)

    def ring(self, contact="c_papa", engagement=None, attempts=1, stress=None, spam=False, verification="passed", on_call_with=None, meeting_ends_min=None, **_):
        self.now += 3_600_000
        at = self.now
        if on_call_with:
            ref = f"call_other_{short_hash(at)}"
            self.engine.process(handoff(self.subject, at - 60_000, contact=on_call_with, lifecycle="answered", call_ref=ref, trigger=False), self.subject)
        result = self.engine.process(handoff(self.subject, at, contact=contact, engagement=engagement, stress=stress, spam=spam, verification=verification, repeat=attempts,
                                             repeat_window_s=50 * (attempts - 1), meeting_ends_ms=at + meeting_ends_min * 60_000 if meeting_ends_min else None), self.subject)
        if on_call_with:
            self.engine.process(handoff(self.subject, at + 60_000, contact=on_call_with, lifecycle="ended", call_ref=ref, trigger=False), self.subject)
        return result["decision"]


def load_demo(app, subject):
    app.state.w2_demo = Demo(app.state.worklet2, subject)
