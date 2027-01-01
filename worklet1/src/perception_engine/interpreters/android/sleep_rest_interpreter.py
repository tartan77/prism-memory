from .common import grouped_events, number, values, numbers, make_observation

ASLEEP = {"asleep", "sleeping", "sleep"}

class SleepRestInterpreter:
    SIGNALS = {"sleep_record", "sleep_state", "sleep_summary", "wearable_sleep", "screen_state",
               "step_count", "heart_rate"}

    def interpret(self, batch):
        g = grouped_events(batch)
        sleep = values(g, "sleep_record", "sleep_state", "wearable_sleep")
        # A finished sleep session from the watch: {"duration_s", "stage_count", "provider_start_time", ...}.
        sessions = [v for v in values(g, "sleep_summary")
                    if isinstance(v, dict) and (number(v.get("duration_s")) or 0) > 0]
        screen = values(g, "screen_state")
        steps = numbers(g, "steps", "step_count")
        activities = [v for v in values(g, "activity_recognition") if isinstance(v, dict)]
        hr = numbers(g, "heart_rate")
        evidence = []
        if sleep: evidence.append({"signal": "wearable_sleep", "latest": sleep[-1]})
        for s in sessions:
            evidence.append({"signal": "sleep_summary", "duration_hours": round(s["duration_s"] / 3600, 2),
                             "start": s.get("provider_start_time"), "end": s.get("provider_end_time")})
        if screen: evidence.append({"signal": "screen_state", "latest": screen[-1]})
        if steps: evidence.append({"signal": "step_count", "latest": steps[-1]})
        if hr: evidence.append({"signal": "heart_rate", "latest": hr[-1]})
        explicit = bool(sessions or (sleep and str(sleep[-1]).lower() in ASLEEP))
        # The phone sends False for screen off, and steps as part of its activity events.
        screen_off = bool(screen) and str(screen[-1]).lower() in {"off", "locked", "non_interactive", "false"}
        still = (bool(steps or activities) and not any(steps)
                 and all(v.get("activity") == "stationary" for v in activities))
        if explicit: state, confidence = "sleep_recorded", 0.8
        elif screen_off and still: state, confidence = "rest_candidate", 0.35
        else: state, confidence = "unknown", None
        return make_observation("sleep_rest", state, evidence, confidence,
            "observed" if evidence else "unavailable",
            {"sleep_confirmed_by_wearable": explicit,
             "inactivity_alone_confirms_sleep": False})
