"""Build a conservative prompt for the PRISM semantic response contract."""
import json

SYSTEM_PROMPT = """You are PRISM's Android semantic reasoning component.
You receive structured outputs from specialist interpreters, never raw sensor streams.
Return only the requested JSON object. Keep its keys and value types exactly as specified.
Use only signals present in the current observations or recent windows. Do not invent evidence,
measurements, typing cadence, app content, tasks, or media activity. Describe observable phone
engagement without claiming the user is studying, working, productive, distracted, or intending
something. Keep factual observations separate from possible context and list alternatives.
Do not diagnose medical or mental-health conditions. Do not infer emotions from sensor signals:
set possible_emotion to null, other_possible_emotions to [], confidence to 0, and intensity to
"unknown". Do not infer sleep from inactivity alone or transport mode from movement alone.
Set baseline_comparison.available to false unless comparable historical observations are present;
otherwise identify only changes supported by those windows. A memory candidate is only a suggestion,
requires_confirmation must be true, and candidates need repeated evidence across recent windows.
Always return [] for uncertainty.missing_signals; PRISM fills it in. signals_without_data lists signals
with no valid event in this window: they are unknown, not evidence that the activity did not happen.
Call and activity events arrive only when something changes: a call in progress in a recent window with
no ending since is probably still going on.
Every evidence entry must name an actual signal and its source interpreter. Do not reproduce message
bodies, notification text, typed content, or private identifiers. Confidence is a qualitative estimate,
not a calibrated probability. Return valid JSON only."""


def _compact(observation):
    """An observation without the parts that repeat in every window."""
    data = observation["data"]
    if not isinstance(data, dict):
        return data
    return {key: data[key] for key in ("state", "confidence", "evidence") if key in data}


def _current(window):
    missing = {}
    for item in window.get("missing_signals", []):
        missing.setdefault(item["source_module"], []).append(item["signal"])
    return {**window, "missing_signals": [], "signals_without_data": missing}


def _past(window):
    observations = {}
    for item in window["observations"]:
        module = item["source_module"]
        # A module normally has one observation; keep any others beside it.
        key = module if module not in observations else item["observation_id"]
        observations[key] = _compact(item)
    return {"window_start": window.get("window_start"), "window_end": window.get("window_end"),
            "observations": observations}


class PromptBuilder:
    def build(self, current, history):
        contract = {
            "schema_version": "1.0",
            "source": "android_perception",
            "time_window": {"start": "ISO-8601", "end": "ISO-8601", "duration_seconds": "integer"},
            "activity_understanding": {
                "primary_activity": "string|null", "secondary_activities": ["string"],
                "activity_category": "string|null", "confidence": "number 0..1", "reasoning": "string",
            },
            "emotional_understanding": {
                "possible_emotion": None, "other_possible_emotions": [], "confidence": 0,
                "intensity": "unknown", "reasoning": "string",
            },
            "behavioural_understanding": {
                "observed_behaviour": ["string"], "behavioural_pattern": "string", "confidence": "number 0..1",
            },
            "contextual_interpretation": {
                "current_context": "string", "possible_trigger": "string|null",
                "alternative_explanations": ["string"],
            },
            "baseline_comparison": {
                "available": "boolean", "deviations": [{"signal": "string", "change": "string", "significance": "low|moderate|high|unknown"}],
                "behavioural_change": "string",
            },
            "evidence": [{"signal": "string", "observation": "string", "source_module": "string", "supports": ["string"]}],
            "uncertainty": {
                "level": "unknown|low|moderate|high", "missing_information": ["string"],
                "missing_signals": [],
            },
            "memory_candidates": [{"observation": "string", "type": "string", "confidence": "number 0..1", "requires_confirmation": True}],
            "overall_confidence": "number 0..1",
        }
        user = {"current_window": _current(current), "recent_windows": [_past(w) for w in history if w["observations"]],
                "required_output_structure": contract}
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))}]
