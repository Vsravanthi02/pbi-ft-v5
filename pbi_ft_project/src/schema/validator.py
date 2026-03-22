"""
schema/validator.py
===================
Strict structural validation of a PBIP visual container object.
Called at data-prep time (training sample filter) and evaluation time (scoring).

Schema URL policy: the validator accepts any URL that begins with the canonical
Fabric visual container prefix (``PBIP_VISUAL_CONTAINER_SCHEMA_URL_PREFIX``).
This means samples using schema version 2.5.0, 2.6.0, or any future version
are all treated as valid — only samples with a completely wrong or missing
``$schema`` are rejected.  This prevents every version bump from silently
draining the training dataset.
"""

from __future__ import annotations

from typing import Any

from src.constants import PBIP_VISUAL_CONTAINER_SCHEMA_URL_PREFIX


def validate_pbip_visual_json(
    pred: Any,
    schema_bundle: dict[str, Any],
) -> tuple[int, list[str]]:
    """Validate *pred* against the minimum PBIP visual container schema.

    Returns ``(1, [])`` on success or ``(0, [error_codes])`` on failure.
    Error codes are stable strings suitable for metrics aggregation.

    ``$schema`` check: accepts any URL that starts with the canonical Fabric
    visual container URL prefix so that version bumps (2.5.0 → 2.6.0 → ...)
    never silently reject valid training samples.
    """
    if not isinstance(pred, dict):
        return 0, ["not_object"]

    errors: list[str] = []

    schema_val = pred.get("$schema", "")
    if not schema_val:
        errors.append("missing_$schema")
    elif not schema_val.startswith(PBIP_VISUAL_CONTAINER_SCHEMA_URL_PREFIX):
        errors.append("wrong_$schema")

    if not isinstance(pred.get("name"), str) or not pred.get("name"):
        errors.append("missing_name")

    pos = pred.get("position")
    if not isinstance(pos, dict):
        errors.append("missing_position")
    else:
        for field in ("x", "y", "width", "height"):
            if pos.get(field) is None or not isinstance(pos.get(field), (int, float)):
                errors.append(f"position_{field}")

    vis = pred.get("visual")
    if not isinstance(vis, dict):
        errors.append("missing_visual")
    else:
        if not isinstance(vis.get("visualType"), str) or not vis.get("visualType"):
            errors.append("missing_visualType")

    return int(len(errors) == 0), errors
