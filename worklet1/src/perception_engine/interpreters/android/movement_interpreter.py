from .common import count_of, grouped_events, number, values, numbers, make_observation

STILL = {"stationary", "still"}

def _activities(raw):
    """Labels as sent by the phone: {"activity", "confidence", "step_count_window"}, or a plain string."""
    out = []
    for value in raw:
        if isinstance(value, dict):
            if value.get("activity"):
                out.append((str(value["activity"]), number(value.get("confidence")),
                            number(value.get("step_count_window")) or 0))
        elif isinstance(value, str) and value:
            out.append((value, None, 0))
    return out

def _current(activities):
    """The surest movement in the window; standing still counts only if nothing else was seen."""
    moving = [a for a in activities if a[0].lower() not in STILL]
    return max(moving or activities, key=lambda a: a[1] or 0, default=None)

class MovementInterpreter:
    SIGNALS = {"accelerometer", "gyroscope", "device_orientation",
               "steps", "step_count", "step_detector", "significant_motion",
               "wearable_accelerometer", "wearable_gyroscope", "activity_recognition", "activity_summary"}

    def interpret(self, batch):
        g = grouped_events(batch)
        steps = numbers(g, "steps", "step_count")
        step_events = values(g, "step_detector")
        motion = values(g, "significant_motion")
        activities = _activities(values(g, "activity_recognition"))
        # Watch step totals cover an earlier period, so they say nothing about the activity now.
        summaries = [v for v in values(g, "activity_summary") if isinstance(v, dict)]
        accel = values(g, "accelerometer", "wearable_accelerometer")
        current = _current(activities)
        stepping = (steps and steps[-1] > 0) or bool(step_events)
        evidence = []
        if steps: evidence.append({"signal": "step_count", "latest": steps[-1]})
        if step_events: evidence.append({"signal": "step_detector", "count": len(step_events)})
        if motion: evidence.append({"signal": "significant_motion", "count": len(motion)})
        if accel: evidence.append({"signal": "accelerometer", "samples": len(accel)})
        if activities:
            evidence.append({"signal": "activity_recognition", "latest": activities[-1][0],
                             "steps": int(sum(a[2] for a in activities))})
        if summaries:
            evidence.append({"signal": "activity_summary",
                             "steps": int(sum(count_of(v, "steps_count") for v in summaries)),
                             "start": summaries[0].get("provider_start_time"),
                             "end": summaries[-1].get("provider_end_time")})
        if current and (current[0].lower() not in STILL or not (stepping or motion)):
            state, confidence = current[0], 0.65 if current[1] is None else current[1]
        elif stepping:
            state, confidence = "walking_or_step_motion", 0.65
        elif motion:
            state, confidence = "movement_detected", 0.45
        elif accel:
            state, confidence = "movement_data_available", None
        elif summaries:
            state, confidence = "step_summary_available", None
        else:
            state, confidence = "unknown", None
        return make_observation("physical_activity", state, evidence, confidence,
            "observed" if evidence else "unavailable",
            {"running_classification_enabled": False,
             "note": "Walking/running separation needs validated features or a trained model."})
