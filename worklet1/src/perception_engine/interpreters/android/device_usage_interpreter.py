from .common import count_of, grouped_events, number, values, make_observation

class DeviceUsageInterpreter:
    SIGNALS = {"screen_state", "screen_interaction", "foreground_app_usage", "app_switches"}

    def interpret(self, batch):
        g = grouped_events(batch)
        screen = values(g, "screen_state")
        unlocks = values(g, "screen_interaction")
        apps = values(g, "foreground_app_usage")
        switches = values(g, "app_switches")
        evidence = []
        if screen: evidence.append({"signal": "screen_state", "latest": screen[-1]})
        if unlocks: evidence.append({"signal": "screen_interaction", "count": sum(count_of(v, "count", "unlock_count") for v in unlocks)})
        if apps:
            seconds = {}
            for app in apps:
                category = str(app.get("app_category", "other")) if isinstance(app, dict) else "other"
                used = number(app.get("duration_s") if isinstance(app, dict) else app) or 0
                seconds[category] = round(seconds.get(category, 0) + used, 1)
            evidence.append({"signal": "foreground_app_usage", "seconds_by_category": seconds})
        if switches: evidence.append({"signal": "app_switches", "count": sum(count_of(v, "count", "switch_count") for v in switches)})
        latest = str(screen[-1]).lower() if screen else ""
        if latest in {"on", "interactive", "unlocked", "true"}: state = "screen_active"
        elif latest in {"off", "non_interactive", "locked", "false"}: state = "screen_inactive"
        elif evidence: state = "device_interaction_detected"
        else: state = "unknown"
        return make_observation("device_engagement", state, evidence,
            0.7 if latest else (0.45 if evidence else None),
            "observed" if evidence else "unavailable",
            {"typed_content_collected": False, "message_content_collected": False})
