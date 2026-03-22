"""
utils/helpers.py
================
Pure utility functions.  No pipeline-specific imports — safe to import
from any module without risk of circular dependencies.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_ver_tuple(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", s))


def _extract_json_block(text: str) -> str:
    """Extract the first top-level JSON object from *text*, stripping code fences."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    start = text.find("{")
    if start < 0:
        return text
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def _parse_json_field(value: Any) -> Any:
    """Return a parsed dict from *value* (already a dict, JSON string, or None)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        fragment = _extract_json_block(value)
        try:
            return json.loads(fragment)
        except json.JSONDecodeError:
            return None
    return None


def _slug_name(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", text or "visual")
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:80] or "visual"
