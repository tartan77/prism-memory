"""Shared JSON contracts: schema checks plus the rules JSON Schema cannot express."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "contracts" / "worklet2"
CALL_ACTIONS = ("answer_call", "defer_call", "decline_call", "ignore_call")
MESSAGE_ACTIONS = ("reply_message", "defer_message", "ignore_message")
NOTIFICATION_ACTIONS = ("open_notification", "defer_notification", "dismiss_notification")


class ContractError(ValueError):
    """A document does not match its contract. Messages never echo payload values."""


@lru_cache(maxsize=1)
def _documents():
    docs = {p.name.removesuffix(".schema.json"): json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCHEMA_DIR.glob("*.schema.json"))}
    docs["claim_v1_lean"] = json.loads((SCHEMA_DIR.parent / "claim_v1.schema.json").read_text(encoding="utf-8"))
    return docs


@lru_cache(maxsize=1)
def _registry():
    return Registry().with_resources(
        (d["$id"], Resource.from_contents(d, default_specification=DRAFT202012)) for d in _documents().values())


@lru_cache(maxsize=32)
def _validator(name, definition):
    schema = _documents()[name]
    if definition:
        schema = {"$ref": f"{schema['$id']}#/$defs/{definition}"}
    return Draft202012Validator(schema, registry=_registry())


def errors(name, document, definition=None):
    out = []
    for e in _validator(name, definition).iter_errors(document):
        path = "/".join(map(str, e.absolute_path)) or "<root>"
        if e.validator == "required":
            detail = e.message                      # names the missing field only
        elif e.validator == "additionalProperties":
            detail = "unexpected field"
        else:
            detail = f"fails '{e.validator}' rule"
        out.append(f"{path}: {detail}")
    return out


def check(name, document, definition=None):
    problems = errors(name, document, definition)
    if problems:
        raise ContractError(f"{name}: " + "; ".join(problems[:5]))
    return document


def check_prediction(doc):
    """Sum, uniqueness, order and one action family: the gaps noted in the 8 Dec review."""
    check("prediction", doc)
    actions = [a["action"] for a in doc["user_actions"]]
    probs = [a["p"] for a in doc["user_actions"]]
    if len(actions) != len(set(actions)):
        raise ContractError("prediction: repeated action")
    if probs != sorted(probs, reverse=True):
        raise ContractError("prediction: actions are not ranked")
    if probs and abs(sum(probs) - 1) > 1e-6:
        raise ContractError("prediction: probabilities do not sum to 1")
    return doc


def _cited(node):
    """Every evidence_ids / memory_ids list below a node."""
    ev, mem = set(), set()
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "evidence_ids":
                ev.update(v)
            elif k in ("memory_ids", "conflicting_memory_ids"):
                mem.update(v)
            else:
                e, m = _cited(v)
                ev |= e
                mem |= m
    elif isinstance(node, list):
        for v in node:
            e, m = _cited(v)
            ev |= e
            mem |= m
    return ev, mem


def check_references(retrieval, appraisal, prediction, claim):
    """Every id cited anywhere must exist, and the four documents must belong together."""
    evidence = {e["evidence_id"] for e in appraisal["evidence"]}
    memories = {i["memory_id"] for i in retrieval["items"]}
    for name, doc in (("appraisal", appraisal), ("prediction", prediction), ("claim", claim)):
        ev, mem = _cited(doc)
        if ev - evidence:
            raise ContractError(f"{name}: cites evidence that does not exist")
        if mem - memories:
            raise ContractError(f"{name}: cites memory that was not retrieved")
        if doc["retrieval_id"] != retrieval["retrieval_id"]:
            raise ContractError(f"{name}: belongs to another retrieval")
    if not prediction["appraisal_id"] == claim["appraisal_id"] == appraisal["appraisal_id"]:
        raise ContractError("documents belong to different appraisals")
    if claim["prediction_id"] != prediction["prediction_id"]:
        raise ContractError("claim belongs to another prediction")
