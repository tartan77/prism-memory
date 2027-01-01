"""Coordinate observation preparation, temporal context, LLM reasoning and validation."""
from dataclasses import dataclass
from datetime import datetime
from .llm_client import OllamaClient
from .observation_builder import ObservationBuilder
from .output_validator import validate_output, OutputValidationError
from .prompt_builder import PromptBuilder
from .temporal_context import TemporalContext

@dataclass
class ReasonerConfig:
    model: str = "qwen3.5:9b"
    ollama_url: str = "http://localhost:11434"
    timeout_seconds: int = 120
    max_history_windows: int = 10
    retention_minutes: int = 30
    min_observations_for_reasoning: int = 1

class AndroidSemanticReasoner:
    def __init__(self, config=None, *, llm_client=None, observation_builder=None,
                 prompt_builder=None, temporal_context=None):
        self.config = config or ReasonerConfig()
        self.llm = llm_client or OllamaClient(
            self.config.ollama_url, self.config.model, self.config.timeout_seconds)
        self.builder = observation_builder or ObservationBuilder()
        self.prompts = prompt_builder or PromptBuilder()
        self.history = temporal_context or TemporalContext(
            self.config.max_history_windows, self.config.retention_minutes)
        self.last_reasoning_status = "not_completed"

    def reason(self, interpreter_outputs, *, window_start=None, window_end=None, missing_signals=()):
        current = self.builder.build(interpreter_outputs, window_start, window_end, missing_signals)
        history = self.history.get_context()
        if self._usable(current) < self.config.min_observations_for_reasoning:
            self.last_reasoning_status = "not_completed"
            result = self._fallback(current, "Insufficient available observations.")
        else:
            messages = self.prompts.build(current, history)
            try:
                raw = self.llm.generate_json(messages)
                result = validate_output(raw, current, history)
                result["time_window"] = self._time_window(current)
                self.last_reasoning_status = "completed"
            except (OutputValidationError, RuntimeError, ValueError) as exc:
                result = self._fallback(current, f"Reasoning output rejected or unavailable: {exc}")
                self.last_reasoning_status = "not_completed"
            except Exception as exc:
                result = self._fallback(current, f"Reasoning failed: {exc}")
                self.last_reasoning_status = "not_completed"
        self.history.add(current)
        return result

    @staticmethod
    def _usable(current):
        """Observations that say something; a module that saw data but concluded "unknown" does not."""
        return sum(not isinstance(o["data"], dict) or o["data"].get("state") != "unknown"
                   for o in current["observations"])

    def record_without_reasoning(self, interpreter_outputs, *, window_start=None, window_end=None, reason, missing_signals=()):
        current = self.builder.build(interpreter_outputs, window_start, window_end, missing_signals)
        result = self._fallback(current, reason)
        self.last_reasoning_status = "skipped_backlog"
        self.history.add(current)
        return result

    @classmethod
    def _time_window(cls, current):
        start, end = current.get("window_start"), current.get("window_end")
        duration = 30
        if isinstance(start, str) and isinstance(end, str):
            try:
                left = datetime.fromisoformat(start.replace("Z", "+00:00"))
                right = datetime.fromisoformat(end.replace("Z", "+00:00"))
                duration = max(1, round((right - left).total_seconds()))
            except ValueError:
                pass
        return {"start": start or "", "end": end or "", "duration_seconds": duration}

    @classmethod
    def _fallback(cls, current, reason):
        evidence = []
        for item in current.get("observations", []):
            module = item.get("source_module", "unknown")
            data = item.get("data", {})
            for entry in data.get("evidence", []) if isinstance(data, dict) else []:
                if not isinstance(entry, dict) or not isinstance(entry.get("signal"), str):
                    continue
                observed = {key: value for key, value in entry.items() if key != "signal"}
                evidence.append({
                    "signal": entry["signal"],
                    "observation": str(observed)[:500],
                    "source_module": f"{module}_interpreter",
                    "supports": [],
                })
        return {
            "schema_version": "1.0",
            "source": "android_perception",
            "time_window": cls._time_window(current),
            "activity_understanding": {
                "primary_activity": None, "secondary_activities": [], "activity_category": None,
                "confidence": 0, "reasoning": reason,
            },
            "emotional_understanding": {
                "possible_emotion": None, "other_possible_emotions": [], "confidence": 0,
                "intensity": "unknown", "reasoning": "Emotion is not inferred from the available sensor signals.",
            },
            "behavioural_understanding": {
                "observed_behaviour": [], "behavioural_pattern": "No semantic pattern was produced.", "confidence": 0,
            },
            "contextual_interpretation": {
                "current_context": "No contextual interpretation was produced.", "possible_trigger": None,
                "alternative_explanations": [],
            },
            "baseline_comparison": {
                "available": False, "deviations": [], "behavioural_change": "Comparable baseline unavailable.",
            },
            "evidence": evidence,
            "uncertainty": {"level": "high", "missing_information": [reason],
                            "missing_signals": current.get("missing_signals", [])},
            "memory_candidates": [],
            "overall_confidence": 0,
        }
