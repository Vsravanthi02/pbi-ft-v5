"""
evaluation/metrics.py
=====================
All PBIP-specific scoring functions.  Pure logic — no I/O, no side effects.
"""

from __future__ import annotations

import json
from typing import Any

from src.schema.validator import validate_pbip_visual_json
from src.utils.helpers import _extract_json_block, _norm


def _parse_prediction(pred_str: str) -> tuple[dict[str, Any], str, int]:
    """Parse a raw prediction string into ``(parsed_dict, cleaned_str, valid_json_flag)``."""
    cleaned = _extract_json_block(pred_str)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, cleaned, 1
        return {}, cleaned, 0
    except json.JSONDecodeError:
        return {}, cleaned, 0


def get_pbip_visual_type(obj: dict[str, Any]) -> str:
    """Extract the visual type string from a PBIP object."""
    if not isinstance(obj, dict):
        return ""
    vis = obj.get("visual") if isinstance(obj.get("visual"), dict) else {}
    return (
        vis.get("visualType")
        or obj.get("visualType")
        or obj.get("visual_type")
        or obj.get("visual_name")
        or ""
    )


def pbip_required_field_accuracy(pred: dict[str, Any]) -> float:
    """Score how many of the 5 required PBIP container fields are present (0–1)."""
    if not isinstance(pred, dict):
        return 0.0
    vis = pred.get("visual") if isinstance(pred.get("visual"), dict) else {}
    checks = [
        int("$schema" in pred),
        int(isinstance(pred.get("name"), str) and bool(pred.get("name"))),
        int(isinstance(pred.get("position"), dict)),
        int(isinstance(pred.get("visual"), dict)),
        int(isinstance(vis.get("visualType"), str) and bool(vis.get("visualType"))),
    ]
    return sum(checks) / len(checks)


def pbip_position_accuracy(
    pred: dict[str, Any],
    target: dict[str, Any],
) -> float:
    """Compute soft position accuracy allowing 1% tolerance per field (0–1)."""
    p = pred.get("position") if isinstance(pred.get("position"), dict) else {}
    t = target.get("position") if isinstance(target.get("position"), dict) else {}
    matches: list[int] = []
    for field in ("x", "y", "width", "height"):
        pv, tv = p.get(field), t.get(field)
        if tv is None:
            matches.append(int(pv is not None))
        elif pv is None:
            matches.append(0)
        else:
            try:
                ok = abs(float(pv) - float(tv)) <= max(1.0, 0.01 * abs(float(tv)))
                matches.append(int(ok))
            except (TypeError, ValueError):
                matches.append(0)
    return sum(matches) / len(matches)


def collect_key_paths(
    obj: Any,
    prefix: str = "",
    depth: int = 0,
    max_depth: int = 3,
) -> set[str]:
    """Recursively collect all key paths in *obj* up to *max_depth* levels."""
    out: set[str] = set()
    if depth > max_depth:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            out.add(path)
            out |= collect_key_paths(v, path, depth + 1, max_depth)
    elif isinstance(obj, list):
        if prefix:
            out.add(prefix + "[]")
        for item in obj[:3]:
            sub = (prefix + "[]") if prefix else "[]"
            out |= collect_key_paths(item, sub, depth + 1, max_depth)
    return out


def pbip_key_path_overlap(
    pred: dict[str, Any],
    target: dict[str, Any],
) -> float:
    """Compute Jaccard similarity of key paths between *pred* and *target* (0–1)."""
    p = collect_key_paths(pred)
    t = collect_key_paths(target)
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    return len(p & t) / len(p | t)


def canonical_json_equal(a: dict[str, Any], b: dict[str, Any]) -> int:
    """Return 1 iff *a* and *b* serialise identically with sorted keys."""
    try:
        return int(
            json.dumps(a, sort_keys=True, ensure_ascii=False)
            == json.dumps(b, sort_keys=True, ensure_ascii=False)
        )
    except (TypeError, ValueError):
        return 0


def score_pbip_prediction(
    pred_str: str,
    target: dict[str, Any],
    schema_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Score a raw prediction string against a target PBIP object.

    Partial score weights:
      schema_valid         0.30
      visual_type_correct  0.25
      required_field_acc   0.20
      position_accuracy    0.15
      key_path_overlap     0.10

    Returns a dict with all metric keys used by ``run_eval``.
    """
    pred, cleaned, valid_json = _parse_prediction(pred_str)

    if valid_json:
        schema_valid, schema_errors = validate_pbip_visual_json(pred, schema_bundle)
    else:
        schema_valid, schema_errors = 0, ["invalid_json"]

    pred_vt = get_pbip_visual_type(pred)
    tgt_vt = get_pbip_visual_type(target)
    vt_correct = (
        int(_norm(pred_vt) == _norm(tgt_vt)) if tgt_vt else int(bool(pred_vt))
    )
    req_acc = pbip_required_field_accuracy(pred)
    pos_acc = pbip_position_accuracy(pred, target)
    key_overlap = pbip_key_path_overlap(pred, target)
    exact = canonical_json_equal(pred, target) if valid_json else 0

    partial = (
        0.30 * schema_valid
        + 0.25 * vt_correct
        + 0.20 * req_acc
        + 0.15 * pos_acc
        + 0.10 * key_overlap
    )

    raw = pred_str.strip()
    if not raw:
        failure_type = "empty"
    elif not valid_json:
        failure_type = "invalid_json"
    elif not schema_valid:
        if "missing_visualType" in schema_errors:
            failure_type = "missing_visual_type"
        elif not vt_correct and tgt_vt:
            failure_type = "wrong_visual_type"
        else:
            failure_type = "invalid_schema"
    elif not vt_correct and tgt_vt:
        failure_type = "wrong_visual_type"
    else:
        failure_type = "none"

    return {
        "valid_json": valid_json,
        "schema_valid": schema_valid,
        "visual_type_correct": vt_correct,
        "required_field_accuracy": round(req_acc, 4),
        "position_accuracy": round(pos_acc, 4),
        "key_path_overlap": round(key_overlap, 4),
        "partial_score": round(partial, 4),
        "exact_match": exact,
        "failure_type": failure_type,
        "schema_errors": schema_errors,
        "cleaned_output": cleaned[:500],
    }
