"""STAND-IN for Worklet 3. Worklet 3's real code has not been shared; replace `decide` with a call to it.

Input is Worklet 2's claim and prediction. Output says what to do with the ringing call.
This stand-in never answers, rejects or sends anything by itself: the most it does is offer one tap.
"""
LEVELS = {"R0": "do nothing, let it ring", "R1": "offer one tap, the user decides"}
OFFER_FROM = 0.6                     # below this the guess is shown, but nothing is offered


def decide(claim, prediction, options):
    sender, repeats = claim["sender"], claim["event"].get("repeat_count") or 1
    flags = claim["claim"]["sensitivity_flags"]
    offer, level = None, "R0"
    if sender.get("number_verification") == "failed" or flags.get("scam_indicators"):
        why = "the caller could not be trusted, so no reply is suggested"
    elif repeats >= 2:
        why = f"attempt {repeats} in a few minutes: let it ring so it is not missed"
    elif prediction["action_status"] != "predicted":
        why = "not enough history to suggest anything yet"
    else:
        likely = max(prediction["user_actions"], key=lambda a: a["p"])
        action, p = likely["action"], likely["p"]
        why = f"you usually {action.replace('_call', '')} here ({p:.0%})"
        if action != "answer_call" and p >= OFFER_FROM:
            level = "R1"
            offer = next((o for o in options if o["option"] == action), None)
            offer = {"option": action, "draft": (offer or {}).get("draft")}
    return {"action_id": f"act_{claim['claim_id']}"[:128], "event_id": claim["event"]["event_id"],
            "level": level, "level_meaning": LEVELS[level], "offer": offer, "why": why, "by": "worklet3_standin",
            "authorization": "not_determined_by_memory"}
