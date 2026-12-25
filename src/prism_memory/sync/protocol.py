"""Strict protocol models for offline-to-online batch synchronization.

The sync endpoint accepts only authenticated owner writes. Each event carries a
client-generated stable ``client_event_id`` and an aware ``occurred_at`` timestamp
so the server can replay a batch chronologically and deduplicate retries.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from prism_memory.schema.models import Feedback, Message, Observation, Policy

AUTHORIZATION = 'not_determined_by_memory'
KINDS = ('message', 'observation', 'approval', 'erase', 'feedback', 'policy')
SyncKind = Literal['message', 'observation', 'approval', 'erase', 'feedback', 'policy']


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ApprovalPayload(Strict):
    user_id: str = Field(min_length=1, max_length=100)
    memory_id: str = Field(min_length=1, max_length=200)
    approve: bool


class ErasePayload(Strict):
    user_id: str = Field(min_length=1, max_length=100)
    memory_id: str = Field(min_length=1, max_length=200)


class SyncEvent(Strict):
    client_event_id: str = Field(min_length=1, max_length=200)
    kind: SyncKind
    occurred_at: datetime
    client_seq: int = Field(default=0, ge=0, le=2_147_483_647)
    payload: dict[str, Any]

    @field_validator('client_event_id')
    @classmethod
    def clean_client_event_id(cls, value: str) -> str:
        if not value.strip() or any(ch in value for ch in ('\x00', '\n', '\r')):
            raise ValueError('invalid client_event_id')
        return value

    @field_validator('occurred_at')
    @classmethod
    def aware_occurred_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError('occurred_at must include a timezone')
        return value

    @field_validator('payload')
    @classmethod
    def valid_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, allow_nan=False, ensure_ascii=False).encode('utf-8')
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ValueError('payload must contain finite, valid JSON') from None
        return value


class SyncBatch(Strict):
    device_id: str = Field(min_length=1, max_length=100)
    events: list[SyncEvent] = Field(min_length=1, max_length=200)

    @field_validator('device_id')
    @classmethod
    def clean_device_id(cls, value: str) -> str:
        if not value.strip() or any(ch in value for ch in ('\x00', '\n', '\r')):
            raise ValueError('invalid device_id')
        return value

    @model_validator(mode='after')
    def unique_client_events(self):
        ids = [event.client_event_id for event in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate client_event_id in batch')
        return self


def utc_iso(value: datetime | str) -> str:
    """Return a fixed-width UTC ISO timestamp, rejecting naive timestamps."""
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(('Z', 'z')):
            text = text[:-1] + '+00:00'
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError('occurred_at must be an ISO timestamp') from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError('occurred_at must be an ISO timestamp or datetime')
    if parsed.tzinfo is None:
        raise ValueError('occurred_at must include a timezone')
    return parsed.astimezone(timezone.utc).isoformat(timespec='microseconds')


def parse_aware(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith(('Z', 'z')):
            text = text[:-1] + '+00:00'
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError('occurred_at must be an ISO timestamp') from None
    if parsed.tzinfo is None:
        raise ValueError('occurred_at must include a timezone')
    return parsed.astimezone(timezone.utc)


def validate_payload(kind: str, payload: dict[str, Any]):
    """Validate an event payload against the same strict model used by the API."""
    if not isinstance(payload, dict):
        raise ValueError('event payload must be an object')
    if kind == 'message':
        return Message.model_validate(payload)
    if kind == 'observation':
        return Observation.model_validate(payload)
    if kind == 'approval':
        return ApprovalPayload.model_validate(payload)
    if kind == 'erase':
        return ErasePayload.model_validate(payload)
    if kind == 'feedback':
        return Feedback.model_validate(payload)
    if kind == 'policy':
        return Policy.model_validate(payload)
    raise ValueError(f'unsupported sync event kind: {kind}')


def source_event_id(kind: str, payload_model) -> str | None:
    """Return the underlying ledger event ID for kinds that create ledger events."""
    if kind in ('message', 'observation', 'feedback'):
        return getattr(payload_model, 'event_id', None)
    return None
