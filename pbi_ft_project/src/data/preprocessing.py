"""
data/preprocessing.py
=====================
Turns a raw dataset row into a training-ready messages dict:

- PBIP shape detection and richness classification
- Legacy visual_record → PBIP skeleton conversion
- Canonicalisation (fills missing required fields)
- User-turn prompt construction
- Full row normalisation (combines all of the above)
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from src.constants import (
    PBIP_VISUAL_CONTAINER_SCHEMA_URL,
    STRIP_FROM_RAW_JSON_INPUT,
    TARGET_CANDIDATE_KEYS,
    TRAINING_SYSTEM_PROMPT,
    TRAINING_SYSTEM_PROMPT_RAW_JSON,
)
from src.utils.helpers import (
    _json_compact,
    _parse_json_field,
    _safe_int,
    _slug_name,
)


# ---------------------------------------------------------------------------
# PBIP shape detection
# ---------------------------------------------------------------------------

def looks_like_pbip_visual_json(obj: Any) -> bool:
    """Return True iff *obj* has the minimum valid PBIP visual container shape."""
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("position"), dict)
        and isinstance(obj.get("visual"), dict)
        and isinstance(obj.get("name"), str)
        and bool(obj.get("name"))
        and isinstance((obj.get("visual") or {}).get("visualType"), str)
        and bool((obj.get("visual") or {}).get("visualType"))
    )


def has_pbip_query_state(obj: Any) -> bool:
    """Return True iff *obj* contains a non-empty ``visual.query.queryState``."""
    if not isinstance(obj, dict):
        return False
    visual = obj.get("visual") if isinstance(obj.get("visual"), dict) else {}
    query = visual.get("query") if isinstance(visual.get("query"), dict) else {}
    query_state = query.get("queryState")
    return isinstance(query_state, dict) and bool(query_state)


def classify_pbip_target_richness(obj: Any) -> str:
    """Classify a PBIP visual container by information density.

    Returns one of: ``"rich"`` | ``"partial"`` | ``"skeleton"`` | ``"invalid"``.
    """
    if not looks_like_pbip_visual_json(obj):
        return "invalid"
    if has_pbip_query_state(obj):
        return "rich"
    visual = obj.get("visual") if isinstance(obj.get("visual"), dict) else {}
    if isinstance(visual.get("query"), dict) or isinstance(visual.get("objects"), dict):
        return "partial"
    return "skeleton"


# ---------------------------------------------------------------------------
# Message extraction
# ---------------------------------------------------------------------------

def extract_messages(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(system, user, assistant)`` content strings from a messages row."""
    system = user = assistant = ""
    for msg in row.get("messages", []):
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system" and not system:
            system = content
        elif role == "user" and not user:
            user = content
        elif role == "assistant" and not assistant:
            assistant = content
    return system, user, assistant


# ---------------------------------------------------------------------------
# Legacy conversion
# ---------------------------------------------------------------------------

def convert_visual_record_to_pbip_skeleton(
    obj: dict[str, Any],
    schema_bundle: dict[str, Any],
) -> dict[str, Any] | None:
    """Convert a legacy ``visual_record`` dict into a minimal PBIP skeleton.

    Returns ``None`` when required position fields are absent.
    """
    if not isinstance(obj, dict):
        return None

    vtype = obj.get("visual_type") or obj.get("visualType") or obj.get("type")
    if not vtype:
        return None

    x, y, width, height = obj.get("x"), obj.get("y"), obj.get("width"), obj.get("height")
    if any(v is None for v in (x, y, width, height)):
        return None

    name = (
        obj.get("visual_id")
        or obj.get("name")
        or _slug_name(f"{vtype}_{obj.get('visual_title', '')}")
    )

    skeleton: dict[str, Any] = {
        "$schema": (
            schema_bundle.get("visual_container_schema_url")
            or PBIP_VISUAL_CONTAINER_SCHEMA_URL
        ),
        "name": name,
        "position": {
            "x": _safe_int(x),
            "y": _safe_int(y),
            "z": _safe_int(obj.get("z_order", 0)),
            "width": _safe_int(width),
            "height": _safe_int(height),
        },
        "visual": {"visualType": vtype},
    }

    if obj.get("visual_how_created"):
        skeleton["howCreated"] = obj["visual_how_created"]
    if obj.get("is_hidden") in (0, 1):
        skeleton["isHidden"] = bool(obj["is_hidden"])

    return skeleton


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------

def canonicalize_pbip_target(
    obj: Any,
    schema_bundle: dict[str, Any],
) -> dict[str, Any] | None:
    """Normalise a parsed object into a well-formed PBIP visual container dict.

    Steps:
    1. If ``visualType`` is at the top level, promote it into ``visual``.
    2. If the object looks like a legacy ``visual_record``, convert to skeleton.
    3. Fill in missing ``$schema``, ``name``, and ``position`` defaults.

    Returns ``None`` when the object cannot be normalised.
    """
    if not isinstance(obj, dict):
        return None

    if "visual" not in obj and any(
        k in obj for k in ("visualType", "visual_type", "visual_name")
    ):
        vtype = obj.get("visualType") or obj.get("visual_type") or obj.get("visual_name")
        obj = {**obj, "visual": {"visualType": vtype}}

    if not looks_like_pbip_visual_json(obj):
        converted = convert_visual_record_to_pbip_skeleton(obj, schema_bundle)
        if converted is not None:
            obj = converted

    if not looks_like_pbip_visual_json(obj):
        return None

    obj = deepcopy(obj)
    obj.setdefault(
        "$schema",
        schema_bundle.get("visual_container_schema_url") or PBIP_VISUAL_CONTAINER_SCHEMA_URL,
    )

    pos: dict[str, Any] = obj.setdefault("position", {})
    for field, fallback in (("x", 0), ("y", 0), ("width", 300), ("height", 200)):
        if field in obj and field not in pos:
            pos[field] = _safe_int(obj.get(field), fallback)
    pos.setdefault("z", _safe_int(pos.get("z", 0)))

    if not obj.get("name"):
        vtype = ((obj.get("visual") or {}).get("visualType") or "visual")
        obj["name"] = _slug_name(vtype)

    return obj


# ---------------------------------------------------------------------------
# Target extraction
# ---------------------------------------------------------------------------

def extract_pbip_target_from_row(
    row: dict[str, Any],
    schema_bundle: dict[str, Any],
    allow_legacy_to_pbip_skeleton: bool,
) -> dict[str, Any] | None:
    """Extract and normalise a PBIP target from a raw dataset row.

    Search order:
    1. Explicit named target keys (``TARGET_CANDIDATE_KEYS``).
    2. The ``assistant`` turn of a ``messages`` list.
    3. The whole row treated as a PBIP object.

    Returns ``{text, is_legacy_converted, target_richness}`` or ``None``.
    """
    for key in TARGET_CANDIDATE_KEYS:
        if key not in row:
            continue
        parsed = _parse_json_field(row[key])
        if parsed is None:
            continue
        canonical = canonicalize_pbip_target(parsed, schema_bundle)
        if canonical is not None:
            return {
                "text": _json_compact(canonical),
                "is_legacy_converted": not looks_like_pbip_visual_json(parsed),
                "target_richness": classify_pbip_target_richness(canonical),
            }

    _, _, assistant = extract_messages(row)
    if assistant:
        raw = _parse_json_field(assistant)
        if raw is not None:
            canonical = canonicalize_pbip_target(raw, schema_bundle)
            if canonical is not None:
                return {
                    "text": _json_compact(canonical),
                    "is_legacy_converted": not looks_like_pbip_visual_json(raw),
                    "target_richness": classify_pbip_target_richness(canonical),
                }
            if allow_legacy_to_pbip_skeleton and isinstance(raw, dict):
                legacy = convert_visual_record_to_pbip_skeleton(raw, schema_bundle)
                if legacy is not None:
                    return {
                        "text": _json_compact(legacy),
                        "is_legacy_converted": True,
                        "target_richness": classify_pbip_target_richness(legacy),
                    }

    canonical = canonicalize_pbip_target(row, schema_bundle)
    if canonical is not None:
        return {
            "text": _json_compact(canonical),
            "is_legacy_converted": not looks_like_pbip_visual_json(row),
            "target_richness": classify_pbip_target_richness(canonical),
        }

    return None


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def build_pbip_prompt(record: dict[str, Any]) -> str:
    """Build a user-turn prompt from a raw dataset record's metadata fields."""
    vtype: str = (
        record.get("visual_type") or record.get("visualType") or record.get("type") or "unknown"
    )
    parts: list[str] = [f"Generate a PBIP visual.json object for visual type '{vtype}'."]
    for key, label in (
        ("visual_title", "Title"), ("title", "Title"),
        ("project_name", "Project"), ("project", "Project"),
        ("page_name", "Page"), ("page", "Page"),
        ("visual_category", "Category"), ("category", "Category"),
    ):
        val = record.get(key)
        if val and not any(p.startswith(f"{label}:") for p in parts):
            parts.append(f"{label}: '{val}'.")

    tables = record.get("tables_referenced") or []
    columns = record.get("columns_used") or []
    measures = record.get("measures_used") or []
    filters = record.get("filter_columns") or []

    if tables:
        parts.append(f"Tables referenced: {', '.join(tables)}.")
    if columns:
        parts.append(f"Columns used: {', '.join(columns)}.")
    if measures:
        parts.append(f"Measures used: {', '.join(measures)}.")
    if filters:
        parts.append(f"Filter columns: {', '.join(filters)}.")

    width, height, x, y, z = (
        record.get("width"), record.get("height"),
        record.get("x"), record.get("y"), record.get("z_order"),
    )
    if width is not None and height is not None:
        parts.append(f"Visual size: width={width}, height={height}.")
    if x is not None and y is not None:
        z_text = f", z={z}" if z is not None else ""
        parts.append(f"Position: x={x}, y={y}{z_text}.")

    how_created = record.get("visual_how_created") or ""
    is_hidden = record.get("is_hidden", 0)
    llm_desc = record.get("llm_description") or ""

    if how_created:
        parts.append(f"How created: {how_created}.")
    if is_hidden in (0, 1):
        parts.append(f"Hidden: {'yes' if is_hidden else 'no'}.")
    if llm_desc:
        parts.append(f"Description: {llm_desc}")

    parts.append(
        "Output ONLY a PBIP visual container JSON object that matches visual.json "
        "structure. Use top-level keys like $schema, name, position, visual. "
        "Put visual type in visual.visualType."
    )
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Raw JSON prompt builder  (--raw_json_input mode)
# ---------------------------------------------------------------------------

def build_raw_json_prompt(row: dict[str, Any]) -> str:
    """Serialise the raw record as the user-turn prompt.

    Strips every field that would leak the answer or is pipeline-internal:
    - ``visual_json_raw``  — the target itself (model would just copy it)
    - ``objects_raw``      — duplicates ``visual.objects`` in the target
    - All ``_``-prefixed fields added by the loader (source_path, category…)

    The remaining fields — visual_type, position, columns_used, measures_used,
    tables_referenced, objects_section_keys, sort_fields, has_border, etc. —
    give the model the full structural context of the original record without
    revealing the answer.
    """
    clean = {
        k: v
        for k, v in row.items()
        if k not in STRIP_FROM_RAW_JSON_INPUT and not k.startswith("_")
    }
    return json.dumps(clean, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Full row normalisation
# ---------------------------------------------------------------------------

def normalize_visual_row_to_pbip(
    row: dict[str, Any],
    schema_bundle: dict[str, Any],
    allow_legacy_to_pbip_skeleton: bool,
    raw_json_input: bool = False,
) -> dict[str, Any] | None:
    """Convert a raw dataset row into a training-ready messages dict.

    Parameters
    ----------
    row:
        Raw record dict loaded from the dataset file.
    schema_bundle:
        PBIP schema bundle returned by ``load_pbip_schema_bundle``.
    allow_legacy_to_pbip_skeleton:
        When True, legacy visual_record dicts are converted to PBIP skeletons
        if no native PBIP target is found.
    raw_json_input:
        When False (default): the user turn is a natural-language metadata
        prompt built by ``build_pbip_prompt``.  The model learns to generate
        PBIP JSON from a human-readable description.

        When True: the user turn is the original record JSON with
        ``visual_json_raw`` and ``objects_raw`` stripped.  The model learns
        to transform a full extracted visual record into PBIP container JSON.
        This preserves every field (sort_fields, security_risk_score,
        slicer_mode, color_palette, etc.) that ``build_pbip_prompt`` discards.

    Returns a dict with ``messages``, ``_visual_type``, ``_source_category``,
    ``_was_legacy_converted``, ``_target_richness``, or ``None`` when no valid
    PBIP target can be extracted.
    """
    target_info = extract_pbip_target_from_row(
        row, schema_bundle, allow_legacy_to_pbip_skeleton
    )
    if not target_info:
        return None

    target_text: str = target_info["text"]
    target_obj: dict[str, Any] = json.loads(target_text)
    vtype: str = (
        (target_obj.get("visual") or {}).get("visualType")
        or row.get("visual_type")
        or "unknown"
    )

    if raw_json_input:
        system_prompt = TRAINING_SYSTEM_PROMPT_RAW_JSON
        user_prompt = build_raw_json_prompt(row)
    else:
        system_prompt = TRAINING_SYSTEM_PROMPT
        user_prompt = build_pbip_prompt(row)

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_text},
        ],
        "_visual_type": vtype,
        "_source_category": row.get("_category", "unknown"),
        "_was_legacy_converted": bool(target_info.get("is_legacy_converted")),
        "_target_richness": target_info.get("target_richness", "invalid"),
        "_input_mode": "raw_json" if raw_json_input else "metadata_prompt",
    }
