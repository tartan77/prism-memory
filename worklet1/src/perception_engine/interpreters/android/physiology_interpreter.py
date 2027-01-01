from .common import grouped_events, numbers, make_observation

class PhysiologyInterpreter:
    SIGNALS = {"heart_rate", "hrv", "ecg", "eda", "skin_temperature",
               "temperature", "spo2", "oxygen_saturation", "emg",
               "respiration_rate", "bvp"}

    def interpret(self, batch):
        g = grouped_events(batch)
        measurements = {}
        for signal in self.SIGNALS:
            vals = numbers(g, signal)
            if vals:
                measurements[signal] = {"latest": vals[-1], "sample_count": len(vals),
                                        "minimum": min(vals), "maximum": max(vals)}
        evidence = [{"signal": k, **v} for k, v in measurements.items()]
        state = ("heart_rate_measurement_available" if "heart_rate" in measurements
                 else "physiological_measurements_available" if measurements else "unknown")
        return make_observation("physiological_state", state, evidence, None,
            "observed" if evidence else "unavailable",
            {"measurements": measurements, "clinical_interpretation": False,
             "stress_or_emotion_inferred": False})
