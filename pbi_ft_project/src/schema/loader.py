"""
schema/loader.py
================
Load PBIP JSON schemas from a ``.zip`` archive or directory tree and build
a concise human-readable schema guide string injected into every inference prompt.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

from src.constants import PBIP_SCHEMA_FALLBACK_GUIDE, PBIP_VISUAL_CONTAINER_SCHEMA_URL
from src.utils.helpers import _parse_ver_tuple
from src.utils.logging import _info, _warn


def _iter_schema_jsons(
    schema_source: Path,
) -> list[tuple[str, dict[str, Any]]]:
    results: list[tuple[str, dict[str, Any]]] = []
    if schema_source.is_file() and schema_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(schema_source) as zf:
            for name in zf.namelist():
                if name.endswith("schema.json") or name.endswith("schema-embedded.json"):
                    try:
                        results.append((name, json.loads(zf.read(name))))
                    except (json.JSONDecodeError, KeyError):
                        continue
    elif schema_source.is_dir():
        for p in schema_source.rglob("*.json"):
            if p.name not in {"schema.json", "schema-embedded.json"}:
                continue
            try:
                results.append((str(p), json.loads(p.read_text("utf-8"))))
            except (json.JSONDecodeError, OSError):
                continue
    return results


def _extract_def_properties(defs: dict[str, Any], name: str) -> list[str]:
    node = defs.get(name) or {}
    return list((node.get("properties") or {}).keys())


def build_guide_from_available_schemas(
    all_schemas: list[tuple[str, dict[str, Any]]],
) -> str:
    base_parts: list[str] = []
    extra_parts: list[str] = []

    vc_candidates: list[tuple[str, str, dict]] = []
    qc_candidates: list[tuple[str, str, dict]] = []

    for path, obj in all_schemas:
        m = re.search(r"(?:^|/)visualContainer/(\d+\.\d+\.\d+)/schema\.json$", path)
        if m:
            vc_candidates.append((m.group(1), path, obj))
        m = re.search(
            r"(?:^|/)visualConfiguration/(\d+\.\d+\.\d+)/schema(?:-embedded)?\.json$", path
        )
        if m and path.endswith("schema-embedded.json"):
            qc_candidates.append((m.group(1), path, obj))

    vc_candidates.sort(key=lambda x: _parse_ver_tuple(x[0]))
    qc_candidates.sort(key=lambda x: _parse_ver_tuple(x[0]))

    vc_schema = vc_candidates[-1][2] if vc_candidates else None
    qc_schema = qc_candidates[-1][2] if qc_candidates else None

    if vc_schema:
        vc_required = vc_schema.get("required", [])
        vc_props = list((vc_schema.get("properties") or {}).keys())
        defs = vc_schema.get("definitions") or vc_schema.get("$defs") or {}
        pos_req = (defs.get("VisualContainerPosition") or {}).get("required", [])
        base_parts.append(
            "PBIP visual container required top-level keys: "
            + (", ".join(vc_required) or "$schema, name, position, visual") + "."
        )
        if vc_props:
            base_parts.append(f"Common top-level keys: {', '.join(vc_props[:12])}.")
        base_parts.append(
            "position required keys: "
            + (", ".join(pos_req) or "x, y, width, height") + "."
        )
    else:
        base_parts.append(PBIP_SCHEMA_FALLBACK_GUIDE)

    if qc_schema:
        qc_required = qc_schema.get("required", [])
        qc_props = list((qc_schema.get("properties") or {}).keys())
        base_parts.append(
            "Embedded visual configuration required keys: "
            + (", ".join(qc_required) or "visualType") + "."
        )
        if qc_props:
            base_parts.append(f"Common visual keys: {', '.join(qc_props[:12])}.")

    for path, obj in all_schemas:
        defs = obj.get("definitions") or obj.get("$defs") or {}
        low = path.lower()
        if "bookmark/" in low:
            svc_props = _extract_def_properties(defs, "SingleVisualConfigState")
            if svc_props:
                extra_parts.append(
                    "visual fields from SingleVisualConfigState include: "
                    + ", ".join(svc_props[:12]) + "."
                )
            if "ProjectionState" in defs:
                extra_parts.append(
                    "queryState maps role names to arrays of "
                    "QueryExpressionContainer projections using Column or Measure references."
                )
            vcs_props = _extract_def_properties(defs, "VisualContainerState")
            if vcs_props:
                extra_parts.append(
                    "VisualContainerState fields include: " + ", ".join(vcs_props[:12]) + "."
                )
            dvu_props = _extract_def_properties(defs, "DataViewObjectDefinitionUpdates")
            if dvu_props:
                extra_parts.append(
                    "DataViewObjectDefinitionUpdates fields include: "
                    + ", ".join(dvu_props[:12]) + "."
                )
        if "formattingobjectdefinitions/" in low:
            sel_props = _extract_def_properties(defs, "Selector")
            if sel_props:
                extra_parts.append(
                    "Formatting selector fields include: " + ", ".join(sel_props[:12]) + "."
                )
            dvd = defs.get("DataViewObjectDefinition") or {}
            dvd_req = dvd.get("required", [])
            dvd_props = list((dvd.get("properties") or {}).keys())
            if dvd_props or dvd_req:
                extra_parts.append(
                    f"DataViewObjectDefinition required={', '.join(dvd_req) or 'none'}; "
                    f"fields include {', '.join(dvd_props[:12]) or 'none'}."
                )
        if "filterconfiguration/" in low:
            fc = defs.get("FilterContainer") or {}
            fc_req = fc.get("required", [])
            fc_props = list((fc.get("properties") or {}).keys())
            if fc_props or fc_req:
                extra_parts.append(
                    f"filterConfig.filters[] uses FilterContainer "
                    f"required={', '.join(fc_req) or 'none'}; "
                    f"fields include {', '.join(fc_props[:12]) or 'none'}."
                )
        if "page/" in low:
            vi = defs.get("VisualInteraction") or {}
            vi_props = list((vi.get("properties") or {}).keys())
            if vi_props:
                extra_parts.append(
                    "VisualInteraction fields: " + ", ".join(vi_props[:12]) + "."
                )

    guide = " ".join([*base_parts, *extra_parts]).strip()
    return guide or PBIP_SCHEMA_FALLBACK_GUIDE


def load_pbip_schema_bundle(schema_source: str) -> dict[str, Any]:
    """Load PBIP JSON schemas and build a concise guide string.

    Returns a dict with keys:
        source, guide, visual_container_schema, visual_configuration_schema,
        visual_container_schema_url, visual_configuration_schema_url,
        visual_container_path, visual_configuration_path, all_schema_count.
    """
    src = Path(schema_source)

    if not src.exists():
        _warn(f"Schema source not found: {src} — using fallback guide only.")
        return {
            "source": str(src),
            "guide": PBIP_SCHEMA_FALLBACK_GUIDE,
            "visual_container_schema": None,
            "visual_configuration_schema": None,
            "visual_container_schema_url": PBIP_VISUAL_CONTAINER_SCHEMA_URL,
            "visual_configuration_schema_url": "",
            "visual_container_path": "",
            "visual_configuration_path": "",
            "all_schema_count": 0,
        }

    all_schemas = _iter_schema_jsons(src)

    vc_candidates: list[tuple[str, str, dict]] = []
    qc_candidates: list[tuple[str, str, dict]] = []

    for path, obj in all_schemas:
        m = re.search(r"(?:^|/)visualContainer/(\d+\.\d+\.\d+)/schema\.json$", path)
        if m:
            vc_candidates.append((m.group(1), path, obj))
        m = re.search(
            r"(?:^|/)visualConfiguration/(\d+\.\d+\.\d+)/schema(?:-embedded)?\.json$", path
        )
        if m and path.endswith("schema-embedded.json"):
            qc_candidates.append((m.group(1), path, obj))

    vc_candidates.sort(key=lambda x: _parse_ver_tuple(x[0]))
    qc_candidates.sort(key=lambda x: _parse_ver_tuple(x[0]))

    vc_schema = vc_candidates[-1][2] if vc_candidates else None
    qc_schema = qc_candidates[-1][2] if qc_candidates else None
    vc_path = vc_candidates[-1][1] if vc_candidates else ""
    qc_path = qc_candidates[-1][1] if qc_candidates else ""

    guide = build_guide_from_available_schemas(all_schemas)

    vc_schema_url: str = (
        (((vc_schema or {}).get("properties", {}).get("$schema") or {}).get("const"))
        or PBIP_VISUAL_CONTAINER_SCHEMA_URL
    )
    qc_schema_url: str = (
        (((qc_schema or {}).get("properties", {}).get("$schema") or {}).get("const"))
        or ""
    )

    _info(f"Schema files discovered  : {len(all_schemas)}")
    if vc_path:
        _info(f"Visual container schema  : {vc_path}")
    if qc_path:
        _info(f"Visual config schema     : {qc_path}")

    return {
        "source": str(src),
        "guide": guide,
        "visual_container_schema": vc_schema,
        "visual_configuration_schema": qc_schema,
        "visual_container_schema_url": vc_schema_url,
        "visual_configuration_schema_url": qc_schema_url,
        "visual_container_path": vc_path,
        "visual_configuration_path": qc_path,
        "all_schema_count": len(all_schemas),
    }
