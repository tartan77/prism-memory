from .common import event_quality, grouped_events
from .movement_interpreter import MovementInterpreter
from .device_usage_interpreter import DeviceUsageInterpreter
from .communication_interpreter import CommunicationInterpreter
from .physiology_interpreter import PhysiologyInterpreter
from .sleep_rest_interpreter import SleepRestInterpreter
from .mobility_interpreter import MobilityInterpreter
from .environment_interpreter import EnvironmentInterpreter

def validate_signal_presence(interpreters, available):
    return [
        {"signal": signal, "source_module": module, "status": "missing",
         "reason": "No valid event for this signal arrived in the window."}
        for module, interpreter in interpreters.items()
        for signal in sorted(interpreter.SIGNALS - available)
    ]

class AndroidActivityInterpreter:
    """Entry point: runs specialist interpreters only when their signals are available."""
    def __init__(self):
        self.interpreters = {
            "movement": MovementInterpreter(),
            "device_usage": DeviceUsageInterpreter(),
            "communication": CommunicationInterpreter(),
            "physiology": PhysiologyInterpreter(),
            "sleep_rest": SleepRestInterpreter(),
            "mobility": MobilityInterpreter(),
            "environment": EnvironmentInterpreter(),
        }

    def interpret(self, batch):
        grouped = grouped_events(batch)
        available = {
            signal for signal, events in grouped.items()
            if any(e.get("availability", "available") == "available"
                   and event_quality(e) not in {"invalid", "stale", "permission_denied", "missing", "not_supported"}
                   for e in events)
        }
        output = {}
        for name, interpreter in self.interpreters.items():
            if available.intersection(interpreter.SIGNALS):
                output[name] = interpreter.interpret(batch)
            else:
                output[name] = {
                    "factor": name, "state": "unknown", "status": "unavailable",
                    "confidence": None, "evidence": [],
                    "details": {"reason": "No supported signal available in this batch."}
                }
        return {
            "component": "android_activity_interpreter",
            "window_start": batch.get("window_start", batch.get("time_window", {}).get("start")),
            "window_end": batch.get("window_end", batch.get("time_window", {}).get("end")),
            "available_signals": sorted(available),
            "missing_signals": validate_signal_presence(self.interpreters, available),
            "observations": output,
        }
