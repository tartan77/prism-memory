"""Optional HTTP adapter for the real Worklet 3 decision block, with stand-in fallback.

Worklet 3's shared contract has not been supplied yet, so the request/response shape here is a
small, strict bridge: the adapter posts Worklet 2's claim, prediction and options and accepts only
a decision document with the same fields as the stand-in. It never executes an action itself.
Authorization is always reported as `not_determined_by_memory`.

Configure with `PRISM_W3_URL` (and optionally `PRISM_W3_TOKEN`). Any transport error, timeout or
invalid response falls back to the stand-in and records why; the joined flow keeps working.
"""
from __future__ import annotations
import json
import os
import urllib.error
import urllib.request

from .w3_standin import OFFER_FROM, LEVELS, decide as standin_decide

AUTHORIZATION = "not_determined_by_memory"
_ALLOWED = {"action_id", "event_id", "level", "level_meaning", "offer", "why", "by"}


class W3AdapterError(ValueError):
    pass


def _validate(response, claim, options):
    if not isinstance(response, dict):
        raise W3AdapterError("Worklet 3 response is not an object")
    level = response.get("level")
    if level not in LEVELS:
        raise W3AdapterError("Worklet 3 response has an unknown level")
    if response.get("event_id") not in (None, claim["event"]["event_id"]):
        raise W3AdapterError("Worklet 3 response is for another event")
    offer = response.get("offer")
    if offer is not None:
        if not isinstance(offer, dict) or offer.get("option") not in {o["option"] for o in options}:
            raise W3AdapterError("Worklet 3 offered an option that was not in the claim")
        option = next(o for o in options if o["option"] == offer["option"])
        offer = {"option": offer["option"], "draft": (offer.get("draft") or option.get("draft"))}
    doc = {k: response.get(k) for k in _ALLOWED if k in response}
    doc["event_id"] = claim["event"]["event_id"]
    doc.setdefault("action_id", f"act_{claim.get('claim_id', 'w3')}"[:128])
    doc["level"] = level
    doc["level_meaning"] = response.get("level_meaning") or LEVELS[level]
    doc["offer"] = offer
    doc["why"] = str(response.get("why") or "")
    doc["by"] = "worklet3"
    doc["authorization"] = AUTHORIZATION
    return doc


class HttpW3:
    """Posts to Worklet 3 over HTTP with a hard timeout; falls back to the stand-in."""

    def __init__(self, url, *, token=None, timeout=1.5):
        self.url, self.token, self.timeout = url, token, timeout

    def __call__(self, claim, prediction, options):
        payload = {"claim": claim, "prediction": prediction, "options": options,
                   "authorization": AUTHORIZATION}
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read(2_000_000)
            return _validate(json.loads(raw.decode("utf-8")), claim, options)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError, W3AdapterError) as exc:
            out = dict(standin_decide(claim, prediction, options))
            out["fallback_reason"] = type(exc).__name__
            return out


def make_decider(url=None, *, token=None, timeout=1.5):
    """Configured Worklet 3 adapter when a URL is available, otherwise the stand-in."""
    url = url if url is not None else os.environ.get("PRISM_W3_URL")
    if not url:
        return standin_decide
    return HttpW3(url, token=token if token is not None else os.environ.get("PRISM_W3_TOKEN"), timeout=timeout)
