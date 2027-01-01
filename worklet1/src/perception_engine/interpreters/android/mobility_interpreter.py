from .common import grouped_events, values, make_observation

class MobilityInterpreter:
    SIGNALS = {"location", "location_context", "network_connectivity", "significant_motion"}

    def interpret(self, batch):
        g = grouped_events(batch)
        loc = values(g, "location", "location_context")
        net = values(g, "network_connectivity")
        motion = values(g, "significant_motion")
        evidence = []
        if loc: evidence.append({"signal": "location", "available": True, "samples": len(loc)})
        if net: evidence.append({"signal": "network_connectivity", "latest": net[-1]})
        if motion: evidence.append({"signal": "significant_motion", "count": len(motion)})
        state = "location_context_available" if loc else "mobility_event_detected" if motion else "unknown"
        return make_observation("mobility_context", state, evidence, None,
            "observed" if evidence else "unavailable",
            {"raw_coordinates_in_output": False, "travel_mode_classification_enabled": False})
