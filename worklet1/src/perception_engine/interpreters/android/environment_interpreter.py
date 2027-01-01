from .common import grouped_events, numbers, values, make_observation

class EnvironmentInterpreter:
    SIGNALS = {"room_occupancy", "light", "noise", "humidity", "ambient_temperature"}

    def interpret(self, batch):
        g = grouped_events(batch)
        measurements = {}
        for signal in self.SIGNALS:
            vals = numbers(g, signal)
            if vals:
                measurements[signal] = {"latest": vals[-1], "sample_count": len(vals),
                                        "minimum": min(vals), "maximum": max(vals)}
        occ = values(g, "room_occupancy")
        evidence = [{"signal": k, **v} for k, v in measurements.items()]
        if occ: evidence.append({"signal": "room_occupancy", "latest": occ[-1]})
        state = ("occupancy_signal_available" if occ else
                 "environmental_measurements_available" if measurements else "unknown")
        return make_observation("environmental_context", state, evidence, None,
            "observed" if evidence else "unavailable",
            {"presence_inferred_from_light_or_noise": False, "measurements": measurements})
