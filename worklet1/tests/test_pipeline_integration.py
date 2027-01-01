import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from perception_engine.interpreters.android.semantic.android_semantic_reasoner import AndroidSemanticReasoner
from prism_sensor.ingest import validate_ingest_batch
from prism_sensor.ingest_store import IngestStore
from prism_sensor.models import PermissionState, SensorEvent, SourceType
from prism_sensor.pipeline import SensorPipeline
from prism_sensor.server import create_app
from prism_sensor.window_processor import ProcessorConfig, WindowProcessor


class FakeLLM:
    def generate_json(self, messages):
        current = json.loads(messages[1]["content"])["current_window"]
        evidence = [
            {
                "signal": entry["signal"],
                "observation": json.dumps({key: value for key, value in entry.items() if key != "signal"}),
                "source_module": f"{observation['source_module']}_interpreter",
                "supports": ["Observed signal"],
            }
            for observation in current["observations"]
            for entry in observation["data"].get("evidence", [])
        ]
        return {
            "schema_version": "1.0",
            "source": "android_perception",
            "time_window": {"start": current["window_start"], "end": current["window_end"], "duration_seconds": 30},
            "activity_understanding": {
                "primary_activity": "Phone interaction observed", "secondary_activities": [],
                "activity_category": "device_use", "confidence": 0.6, "reasoning": "Phone interaction signals arrived.",
            },
            "emotional_understanding": {
                "possible_emotion": None, "other_possible_emotions": [], "confidence": 0,
                "intensity": "unknown", "reasoning": "Emotion is not inferred from sensor signals.",
            },
            "behavioural_understanding": {
                "observed_behaviour": ["Screen active"], "behavioural_pattern": "Phone use observed in this window.", "confidence": 0.6,
            },
            "contextual_interpretation": {
                "current_context": "Phone interaction", "possible_trigger": None, "alternative_explanations": [],
            },
            "baseline_comparison": {"available": False, "deviations": [], "behavioural_change": "Comparable baseline unavailable."},
            "evidence": evidence,
            "uncertainty": {
                "level": "moderate", "missing_information": [], "missing_signals": current["missing_signals"],
            },
            "memory_candidates": [],
            "overall_confidence": 0.6,
        }


def test_phone_batch_reaches_interpreters_semantics_store_and_api(tmp_path):
    now = datetime.now(timezone.utc)
    start = datetime.fromtimestamp(int(now.timestamp()) // 30 * 30 - 120, timezone.utc)
    session_id = "pipeline-integration"
    events = [
        SensorEvent(session_id, "accelerometer", SourceType.PHONE, start + timedelta(seconds=2), [0.1, 0.2, 9.7], "m/s^2", permission_state=PermissionState.NOT_REQUIRED, sampling_rate_hz=20, received_timestamp=now),
        SensorEvent(session_id, "screen_state", SourceType.PHONE, start + timedelta(seconds=3), True, "boolean", permission_state=PermissionState.NOT_REQUIRED, received_timestamp=now),
        SensorEvent(session_id, "foreground_app_usage", SourceType.PHONE, start + timedelta(seconds=4), {"app_category": "education", "package_hmac": "pkg_test", "duration_s": 18.0, "foreground_ms": 18000, "launch_count": 1}, "s", permission_state=PermissionState.GRANTED, received_timestamp=now),
        SensorEvent(session_id, "activity_recognition", SourceType.PHONE, start + timedelta(seconds=5), {"activity": "on_foot", "confidence": 0.65, "source": "test", "step_count_window": 1}, "state", permission_state=PermissionState.GRANTED, received_timestamp=now),
    ]
    batch = {
        "schema_version": "prism.android.ingest.v1", "batch_id": "integration-batch", "batch_seq": 1,
        "device_ref": "device-integration", "session_id": session_id,
        "sent_at_unix_ms": int(now.timestamp() * 1000),
        "privacy_policy": {"policy_version": "1.0", "package_pseudonym_mode": "hmac_sha256_category", "raw_text_stripped": True},
        "availability_snapshot": [], "drop_stats": {"total_dropped": 0, "dropped_by_reason": {}},
        "events": [event.to_dict() for event in events],
    }
    normalized = validate_ingest_batch(batch)
    payload = SensorPipeline().process(normalized)[0]
    assert payload["interpretation"]["observations"]["movement"]["status"] == "observed"
    assert any(signal["status"] == "missing" for signal in payload["interpretation"]["missing_signals"])

    store = IngestStore(tmp_path / "pipeline.sqlite3")
    processor = WindowProcessor(
        store,
        ProcessorConfig(close_grace_seconds=0, idle_close_seconds=0),
        reasoner_factory=lambda _sid: AndroidSemanticReasoner(llm_client=FakeLLM()),
        clock_ms=lambda: int(datetime.now(timezone.utc).timestamp() * 1000),
    )
    with TestClient(create_app(store, pairing_pin="123456", processor=processor)) as client:
        paired = client.post("/api/v1/pair", json={"device_ref": "device-integration", "pin": "123456"})
        assert paired.status_code == 200
        token = paired.json()["token"]
        accepted = client.post("/api/v1/sensor/batches", json=batch, headers={"Authorization": f"Bearer {token}"})
        assert accepted.status_code == 200
        deadline = time.monotonic() + 3
        row = store.latest_window_result(session_id)
        while row is None and time.monotonic() < deadline:
            time.sleep(0.02)
            row = store.latest_window_result(session_id)
        assert row is not None and row.reasoning_status == "completed"
        assert row.semantic["uncertainty"]["missing_signals"]

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "prism_semantic_interpretation.schema.json").read_text())
        Draft202012Validator(schema).validate(row.semantic)
        response = client.get(f"/api/v1/sessions/{session_id}/latest", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200
        assert response.json()["semantic"]["schema_version"] == "1.0"
        assert response.json()["summary"] == "Phone interaction observed"
    store.close()
