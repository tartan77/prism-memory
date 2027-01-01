"""Bridge read-only memory-block metadata into Worklet 2 predictions.

The evidence-ledger memory block (``prism_memory.memory_block``) classifies
relationship levels L1-L4 and flags transient negative interactions as
anomalies that must not rewrite long-term relationship memory.  Worklet 2
keeps its own persona store, so this module builds the block on demand from
the shared ledger attached to the same SQLite database and projects only the
fields the predictor needs.  The projection is read-only: it never writes to
the ledger and never grants permissions.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

AUTHORIZATION = "not_determined_by_memory"


def _norm(value: Any) -> str:
    text = str(value if value is not None else "").strip().lower()
    if text.startswith("contact:"):
        text = text.split(":", 1)[1].strip()
    for ch in ("-", " ", "/"):
        text = text.replace(ch, "_")
    return text.strip("_")


def _aliases(value: Any) -> set[str]:
    norm = _norm(value)
    if not norm:
        return set()
    out = {norm}
    for prefix in ("contact_", "c_"):
        if norm.startswith(prefix) and len(norm) > len(prefix):
            out.add(norm[len(prefix):])
    return out


def _summary_aliases(summary: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for key in ("contact", "counterpart", "person"):
        out |= _aliases(summary.get(key))
    return out


def build_contact_memory_context(store, subject, relationship, contact_ref, scopes, sensitivities, at_ms, name=None):
    """Return relationship level, anomaly protection and correction flags.

    Works with the main ``Store`` or a ``PersonaStore`` wrapping it.  If the
    memory block cannot be built (legacy/minimal store), the static L1-L4
    classification from the relationship label is still returned and
    ``available`` is false.
    """
    from prism_memory.memory_block import LEVEL_DEFS, build_memory_block
    from .circles import fixed_label

    rel = relationship.get("relationship") if isinstance(relationship, dict) else relationship
    closeness = relationship.get("closeness", "unknown") if isinstance(relationship, dict) else "unknown"
    label, level = fixed_label(rel, closeness, name)
    base = {"relationship": label, "level": level, **LEVEL_DEFS[level]}
    out = {
        "schema_version": "w2_memory_block_bridge.v1",
        "available": False,
        "relationship": rel,
        "contact_ref": contact_ref,
        "relationship_level": base,
        "effective_level": base["level"],
        "anomaly": False,
        "anomaly_belief_ids": [],
        "anomaly_evidence_ids": [],
        "explicit_change_evidence_ids": [],
        "relationship_memory_changed": False,
        "long_term_memory_affected": False,
        "summary": None,
        "authorization": AUTHORIZATION,
    }
    ledger = getattr(store, "store", store)
    if ledger is None or not hasattr(ledger, "scoped"):
        out["reason"] = "ledger_unavailable"
        return out
    try:
        at = datetime.fromtimestamp(at_ms / 1000.0, tz=timezone.utc)
        block = build_memory_block(
            ledger,
            subject,
            list(scopes or ("general",)),
            list(sensitivities or ("general",)),
            as_of=at,
            owner=True,  # subject's own ledger: include pending/candidate evidence for anomaly protection
        )
    except Exception as exc:  # read-only bridge must never break prediction
        out["reason"] = f"memory_block_unavailable:{type(exc).__name__}"
        return out

    out["available"] = True
    out["schema_version"] = block.get("schema_version", out["schema_version"])
    relationship_candidates = _aliases(rel)
    contact_candidates: set[str] = set()
    if contact_ref:
        contact_candidates |= _aliases(contact_ref)
    if isinstance(relationship, dict):
        for key in ("name", "contact_ref", "counterpart"):
            if relationship.get(key):
                contact_candidates |= _aliases(relationship[key])
    summaries = block.get("relationship_levels", []) or []
    person_matches = [s for s in summaries if _summary_aliases(s) & contact_candidates]
    if person_matches:
        summary = person_matches[0]
    else:
        generic = [
            s for s in summaries
            if _norm(s.get("relationship")) in relationship_candidates
            and (
                not s.get("contact")
                or _norm(s.get("contact")) == _norm(s.get("relationship"))
            )
        ]
        summary = generic[0] if len(generic) == 1 else None
    if summary and not summary.get("label_stated") and not summary.get("relationship_memory_changed"):
        # The ledger has met this person but was never told who they are. That is no reason to demote them.
        summary = {**summary, **{k: base[k] for k in ("level", *LEVEL_DEFS["L1"])}, "effective_level": base["level"],
                   "relationship": base["relationship"], "relationship_label": base["relationship"], "effective_relationship": base["relationship"]}
    if summary:
        level = summary.get("level", base["level"])
        out["relationship_level"] = {
            **base,
            "relationship": summary.get("relationship", base["relationship"]),
            "level": level,
            "label": summary.get("label", base["label"]),
            "affection": summary.get("affection", base["affection"]),
            "trust": summary.get("trust", base["trust"]),
            "long_term_protected": summary.get("long_term_protected", base["long_term_protected"]),
            "explicit_change_required": summary.get("explicit_change_required", base["explicit_change_required"]),
            "handling": summary.get("handling", base["handling"]),
        }
        out["effective_level"] = summary.get("effective_level", level)
        out["anomaly"] = bool(summary.get("anomaly"))
        out["anomaly_belief_ids"] = list(summary.get("anomaly_belief_ids") or [])
        out["anomaly_evidence_ids"] = list(summary.get("anomaly_evidence_ids") or [])
        out["explicit_change_evidence_ids"] = list(summary.get("explicit_change_evidence_ids") or [])
        out["relationship_memory_changed"] = bool(summary.get("relationship_memory_changed"))
        out["long_term_memory_affected"] = False
        out["summary"] = {
            k: summary.get(k)
            for k in (
                "relationship",
                "relationship_label",
                "contact",
                "level",
                "effective_level",
                "effective_relationship",
                "anomaly",
                "anomaly_kind",
                "anomaly_tier",
                "anomaly_age_days",
                "anomaly_count",
                "relationship_memory_changed",
                "changed_by",
                "long_term_memory_affected",
                "protection",
                "recommended_handling",
            )
        }
    return out
