from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AvailabilityStatus(StrEnum):
    AVAILABLE = "available"
    CONDITIONAL = "conditional"
    NOT_AVAILABLE = "not_available"
    NOT_YET_VERIFIED = "not_yet_verified"


@dataclass(frozen=True, slots=True)
class SignalAvailability:
    signal_name: str
    status: AvailabilityStatus
    permission_state: str
    reason: str | None = None


class AvailabilityManager:
    """Tracks adapter-reported capability and permission state without prompting users."""

    def __init__(self) -> None:
        self._signals: dict[str, SignalAvailability] = {}

    def update(self, result: SignalAvailability) -> None:
        self._signals[result.signal_name] = result

    def get(self, signal_name: str) -> SignalAvailability:
        return self._signals.get(signal_name, SignalAvailability(
            signal_name, AvailabilityStatus.NOT_YET_VERIFIED, "unknown", "No source adapter reported availability"
        ))

    def snapshot(self) -> list[SignalAvailability]:
        return [self._signals[key] for key in sorted(self._signals)]
