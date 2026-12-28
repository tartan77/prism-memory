"""The hand-off to the decision block: three feeds, at most five memory points, three options.

Drafts sound like the user: an approved past reply is reused when one fits, otherwise a template in the
tone recorded for that contact. A draft never mentions stress, never invents a time or reason, and gives
unknown callers no detail. Worklet 3 decides whether anything is sent.
"""
from __future__ import annotations
import re
from .circles import CIRCLE_NAMES

DID = {"answer_call": "answered", "defer_call": "called or wrote back later", "decline_call": "declined", "ignore_call": "not answered", "answered": "answered",
       "deferred": "called or wrote back later", "ignored": "not answered"}
DOES = {"answer_call": "answers calls", "defer_call": "defers calls", "decline_call": "declines calls", "ignore_call": "lets calls ring out"}
ENGAGED = ("on_call", "driving", "meeting", "sleeping", "busy")
_PRIVATE = re.compile(r"\b(stress\w*|panic\w*|anxi\w*|overwhelm\w*|depress\w*|upset|heart rate|asleep|sleeping)\b", re.I)
_SPECIFIC = re.compile(r"\d|\b(today|tonight|tomorrow|minutes?|hours?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|noon|morning|evening|promise)\b", re.I)


def safe_to_reuse(text):
    """Old replies with times, days or numbers may be untrue now, so they are not reused."""
    return bool(text) and len(text) <= 300 and not _PRIVATE.search(text) and not _SPECIFIC.search(text)


def _best_reply(replies, engagement):
    fits = [r for r in replies if safe_to_reuse(r["text"]) and r["engagement"] in (engagement, None)]
    fits.sort(key=lambda r: (r["contact_ref"] is None, r["engagement"] is None, -r["at_ms"]))
    return fits[0] if fits else None


def message(s, top, retrieval, address, replies):
    """Returns (text, how it was made)."""
    if top.circle == 4 or (s.verification == "failed" and top.circle != 1):
        return None, "no reply to likely spam or an unverified caller"
    if s.verification == "failed":
        return None, "the caller's number failed verification"
    own = _best_reply(replies, top.engagement)
    if own:
        return own["text"], "the user's own past reply"
    style = next((i["communication_profile"] for i in retrieval["items"] if i["record_type"] == "communication_profile"), {})
    tone = style.get("tone", "neutral")
    if top.circle == 3:
        return "Hello, I can't take this call right now. Please leave a message with your name and reason.", "template"
    reason = {"meeting": "in a meeting", "driving": "driving", "on_call": "on another call"}.get(top.engagement) if top.circle == 1 else None
    reason = reason or "tied up"
    when = None
    if top.circle == 1 and top.engagement == "meeting" and s.commitment_ends_ms and s.local(s.commitment_ends_ms):
        end = s.local(s.commitment_ends_ms)
        when = f"after {end.hour % 12 or 12}:{end.minute:02d} {'am' if end.hour < 12 else 'pm'}"
    stats = next((i["historical_interaction_stats"] for i in retrieval["items"] if i["record_type"] == "historical_interaction_stats"), {})
    long_gap = s.occurred_ms - stats.get("last_interaction_at_unix_ms", s.occurred_ms) > 365 * 86_400_000
    if top.engagement == "sleeping" or top.engagement in ("free", "unknown"):
        body = f"I can't pick up right now. I'll call you back {when or 'as soon as I can'}."
    else:
        body = f"I'm {reason} right now. I'll call you back {when or 'as soon as I am free'}."
    if tone == "formal":
        body = body.replace("I'm", "I am").replace("can't", "cannot").replace("I'll", "I will")
    name = f"{address}, " if address else ""
    if long_gap:
        body = f"{name}so good to see your call after so long! {body}"
    elif name:
        body = name + body
    elif tone in ("casual", "warm"):
        body = "Hey! " + body
    return body[0].upper() + body[1:], "template"


def options(s, top, prediction, urgency, draft, how):
    """Three ways to respond, best first. Predicting 'ignore' for someone close still suggests a kind reply."""
    if s.family != "call":
        ranked = prediction["user_actions"][:3] or []
        return [{"option": a["action"], "p": a["p"], "why": "what the user usually does here", "draft": None} for a in ranked]
    p = {a["action"]: a["p"] for a in prediction["user_actions"]}
    known = bool(p)
    answer, later, quiet = p.get("answer_call", 0), p.get("defer_call", 0) + p.get("decline_call", 0), p.get("ignore_call", 0)
    if not known:
        answer, later, quiet = (0.5, 0.4, 0.1) if top.engagement not in ENGAGED and top.circle != 4 else (0.2, 0.6, 0.2)
    rows = {"answer_call": [answer, "matches what the user usually does here"],
            "defer_call": [later, "lets the caller know without interrupting the user"],
            "ignore_call": [quiet, "no response; the call stays in the log"]}
    if top.circle == 4:
        rows["ignore_call"][0], rows["defer_call"][0] = rows["ignore_call"][0] + rows["defer_call"][0], 0
        rows["ignore_call"][1] = "likely promotion or spam"
    elif top.circle == 1 and draft:
        rows["defer_call"][0] += rows["ignore_call"][0]
        rows["ignore_call"][0] = 0
        rows["defer_call"][1] = "someone close should not be left without a word"
    elif draft is None:
        rows["ignore_call"][0] += rows["defer_call"][0]
        rows["defer_call"][0] = 0
    if top.engagement == "on_call":
        rows["answer_call"][1] = "needs the user: switching or merging would interrupt or expose the current call"
        if not known and draft:
            rows["defer_call"][1] = "the user is on another call; tell the caller and let the user choose"
    out = [{"option": k, "score": round(v[0], 4), "why": v[1], "draft": draft if k == "defer_call" else None} for k, v in rows.items()]
    out.sort(key=lambda x: (-x["score"], x["option"]))
    if s.verification == "failed" and s.resolution == "resolved":
        out[0]["notify_user"] = "The number shows a saved contact but failed verification. Call them back on the saved number."
    elif urgency == "high":
        out[0]["notify_user"] = "Repeated calls from someone the user knows. Tell the user now."
    elif top.engagement == "on_call" and top.circle <= 2:
        out[0]["notify_user"] = "A second call is waiting, from " + ("someone close." if top.circle == 1 else "a known contact.")
    if draft:
        next(o for o in out if o["option"] == "defer_call")["draft_source"] = how
    if not known:
        for o in out:
            o["why"] += " (no personal history yet)"
    return out


def brief(s, scenarios, attempts, retrieval, appraisal, prediction, choices, search_trace):
    """Short structured summary for Worklet 3 and for a small model's context window."""
    top, claim = scenarios[0], appraisal["claim"]
    feeds = {"user_state": f"{top.engagement.replace('_', ' ')}" + (f", {top.strain}" if top.strain == "strained" else ""),
             "caller": CIRCLE_NAMES[top.circle] + (f", attempt {attempts}" if attempts > 1 else ""),
             "criticality": claim["urgency"]}
    now = s.local()
    if now:
        feeds["user_state"] += f", {now:%A} {now:%H:%M}"
    points = []
    for i in retrieval["items"]:
        p, kind = i[i["record_type"]], i["record_type"]
        if kind == "relationship":
            text = f"{p['relationship'].replace('_', ' ')}, {p.get('closeness', 'unknown')} tie"
        elif kind == "historical_interaction_stats":
            days = (s.occurred_ms - p.get("last_interaction_at_unix_ms", s.occurred_ms)) / 86_400_000
            when = "today" if days < 1 else "yesterday" if days < 2 else f"{days:.0f} days ago"
            text = f"last contact {when}, {DID.get(p.get('last_interaction_outcome'), 'outcome not recorded')}"
        elif kind == "value_preference" and "preferred_action" in p:
            text = p["description"]
        elif kind == "behavior_pattern" and i["memory_id"] in prediction["support"]["memory_ids"] \
                and p["support_count"] >= 3 and p.get("observed_frequency", 0) >= 0.5:
            c = p["context"]
            where = " from this person" if "contact_ref" in c else f" from a {c['relationship'].replace('_', ' ')}" if "relationship" in c else " from callers like this"
            where += {"meeting": " during meetings", "driving": " while driving", "sleeping": " in quiet hours", "on_call": " during another call"}.get(
                c.get("activity"), f" when {c['activity']}" if "activity" in c else "")
            text = f"usually {DOES.get(p['action'], p['action'].replace('_', ' '))}{where} ({p['observed_frequency']:.0%}, {p['support_count']} cases)"
        elif kind == "semantic_fact" and p["fact_key"].startswith("last_tone."):
            text = f"last conversation was {p['fact_value']}"
        else:
            continue
        elsewhere = kind == "behavior_pattern" and p["context"].get("activity") != top.engagement
        points.append({"point": text, "memory_id": i["memory_id"], "elsewhere": elsewhere, "order": ("relationship", "historical_interaction_stats", "semantic_fact",
                                                                             "behavior_pattern", "value_preference").index(kind)})
    points.sort(key=lambda x: (x["order"], x["elsewhere"]))
    chosen, per_kind = [], {}
    for x in points:                                   # at most two of a kind, five in total
        if per_kind.get(x["order"], 0) < 2 and len(chosen) < 5:
            per_kind[x["order"]] = per_kind.get(x["order"], 0) + 1
            chosen.append({"point": x["point"], "memory_id": x["memory_id"]})
    prompt = (f"Situation: {claim['what_is_happening']['text']} {claim['meaning_for_user']['text']}\n"
              f"User state: {feeds['user_state']}\nCaller: {feeds['caller']}\nUrgency: {feeds['criticality']}\nMemory:\n"
              + "\n".join(f"- {c['point']}" for c in chosen or [{"point": "nothing relevant stored"}])
              + "\nChoose one: " + ", ".join(o["option"] for o in choices or [{"option": "no action"}]))
    return {"version": "w2.decision_brief.v0", "authoritative": False, "perception_feeds": feeds, "memory_points": chosen,
            "scenarios": [{"circle": x.circle, "persistence": x.persistence, "engagement": x.engagement, "strain": x.strain, "p": x.p} for x in scenarios],
            "options": choices, "prompt": prompt, "search": search_trace}
