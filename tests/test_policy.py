"""Day 0 / Day 1 policy helpers and weightage constants."""
from prism_memory.worklet2.policy import (ACTION_TO_PREFERRED, DAY0_OPTIONS, MORE_OUTCOMES, STRONG_HABIT_MIN_CASES,
                                         STRONG_HABIT_MIN_SHARE, UNUSUAL_HOLD_DAYS, against_strong_habit, change_prompt,
                                         day0_option_cards, memory_policy, strong_habit, worklet1_policy)


def test_strong_habit_threshold_is_five_cases_and_seventy_percent():
    assert STRONG_HABIT_MIN_CASES == 5 and STRONG_HABIT_MIN_SHARE == 0.70
    assert strong_habit(["answer_call"] * 4) is None
    assert strong_habit(["answer_call"] * 4 + ["decline_call"])["action"] == "answer_call"
    assert strong_habit(["answer_call"] * 3 + ["decline_call"] * 2) is None
    assert strong_habit(["answer_call"] * 7) == {"action": "answer_call", "count": 7, "total": 7, "share": 1.0}


def test_unusual_action_is_only_unusual_against_a_strong_habit():
    assert against_strong_habit(["answer_call"] * 5, "decline_call")[0] is True
    assert against_strong_habit(["answer_call"] * 5, "answer_call")[0] is False
    assert against_strong_habit(["answer_call"] * 3, "decline_call")[0] is False


def test_change_prompt_only_after_three_repeats():
    assert change_prompt("Ravi", "decline_call", 2) is None
    assert change_prompt("Ravi", "decline_call", 3) == "You've declined Ravi 3 times. Has something changed?"
    assert "ignored" in change_prompt("Ravi", "ignore_call", 3)


def test_day0_cards_include_options_and_recommended_hybrid():
    cards = day0_option_cards()
    assert {c["id"] for c in cards} == {c["id"] for c in DAY0_OPTIONS}
    assert {"A", "B", "C", "D"} <= {c["id"] for c in cards}
    hybrid = next(c for c in cards if c["id"] == "G")
    assert hybrid["recommended"] and "not personal" in hybrid["first_call"].lower()
    assert any("not personal yet" in c["first_call"] for c in cards if c["id"] == "B")


def test_worklet1_priority_inputs_are_policy_not_hard_rules():
    policy = worklet1_policy()
    names = " ".join(x["input"] for x in policy["use_first"])
    for expected in ("call status", "call-back", "saved contact", "24h", "activity", "stress check-in"):
        assert expected in names
    hints = " ".join(x["input"] for x in policy["hints"])
    for expected in ("screen state", "call duration", "heart rate", "notification", "steps"):
        assert expected in hints
    assert policy["strong_habit"] == {"min_cases": 5, "min_share": 0.70, "hold_days": UNUSUAL_HOLD_DAYS,
                                      "ask_after": 3, "ask_window_days": 14}


def test_more_outcomes_do_not_expand_predicted_actions():
    text = " ".join(MORE_OUTCOMES)
    assert "four shared actions" in text and "not_seen" in text and "answered_short" in text
    assert set(ACTION_TO_PREFERRED) == {"answer_call", "defer_call", "decline_call", "ignore_call", "reply_message",
                                        "defer_message", "ignore_message"}


def test_weightage_policy_reports_the_constants_the_code_uses():
    policy = memory_policy()
    assert policy["evidence_weights"]["user_correction"] == 10.0
    assert policy["evidence_weights"]["explicit_user"] == 8.0
    assert policy["evidence_weights"]["user_action"] == 1.0
    assert policy["half_life_days"] == {"preference": 180, "behavioural": 60, "routine": 45}
    assert policy["prediction"]["stated_weight"] == 8.0
    assert policy["prediction"]["sequence_weight"] == 0.5
    assert policy["prediction"]["import_cap"] == 10.0
    assert policy["prediction"]["min_personal"] == 1.0
    assert policy["relation_levels"]["L1"]["label"] == "inner_circle"


def test_worklet1_activity_words_map_to_engagement_branches():
    from prism_memory.worklet2.search import engagement_of
    assert engagement_of("walking") == "free"
    assert engagement_of("still") == "free"
    assert engagement_of("in_vehicle") == "driving"
    assert engagement_of("in vehicle") == "driving"
    assert engagement_of("") is None
