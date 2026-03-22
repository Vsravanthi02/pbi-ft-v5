"""
data/loader.py
==============
Discovers and loads raw visual record files from the dataset directory tree
(``core/`` and ``custom/`` sub-directories).

Supported file formats
----------------------
``.json``   — A JSON array of visual record objects.  This is the native output
              of the Quintesys PBIP extraction pipeline.  Each element in the
              array becomes one training row.  The array may be at the top level
              or nested under a ``"visuals"`` or ``"records"`` key.

``.jsonl``  — One JSON object per line (legacy / converted format).

Both formats are discovered automatically.  When both exist in the same
directory the ``.json`` array files are processed first so that the richer
native format takes priority.

File discovery names
--------------------
``.json``  : any ``*.json`` file whose top-level value is an array, OR whose
             top-level value is an object with a ``"visuals"`` / ``"records"``
             key containing an array.
``.jsonl`` : ``source_training_row.jsonl`` (legacy convention).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.logging import _info, _ok, _warn


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_json_array_file(path: Path) -> list[dict[str, Any]]:
    """Parse a ``.json`` file and return its records as a flat list.

    Handles three shapes:
      1. Top-level array:                  ``[{...}, {...}]``
      2. Object with ``"visuals"`` key:    ``{"visuals": [{...}]}``
      3. Object with ``"records"`` key:    ``{"records": [{...}]}``

    Returns an empty list (with a warning) for any other shape.
    """
    raw = json.loads(path.read_text("utf-8"))

    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]

    if isinstance(raw, dict):
        for key in ("visuals", "records", "data", "items"):
            if isinstance(raw.get(key), list):
                _info(f"    JSON array found under '{key}' key in {path.name}")
                return [r for r in raw[key] if isinstance(r, dict)]

    _warn(
        f"Skipping {path.name} — expected a JSON array or an object with "
        "a 'visuals'/'records' key, got neither."
    )
    return []


def _load_jsonl_file(path: Path) -> list[dict[str, Any]]:
    """Parse a ``.jsonl`` file and return its records as a flat list."""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
    return records


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def collect_raw_visual_rows(data_dir: Path) -> list[dict[str, Any]]:
    """Load all visual record files under *data_dir*.

    Scans ``{data_dir}/core/`` and ``{data_dir}/custom/`` sub-directories for:
      - ``*.json``  files containing a JSON array of visual records
      - ``*.jsonl`` files (``source_training_row.jsonl`` convention)

    Every loaded row is tagged with ``_source_path`` and ``_category``
    before being returned.
    """
    records: list[dict[str, Any]] = []
    file_errors = 0

    for subdir in ("core", "custom"):
        base = data_dir / subdir
        if not base.exists():
            _warn(f"Sub-directory not found, skipping: {base}")
            continue

        # Discover files — .json arrays first (higher priority), then .jsonl
        json_paths  = sorted(base.rglob("*.json"))
        jsonl_paths = sorted(base.rglob("*.jsonl"))

        _info(
            f"  {subdir}/  ->  "
            f"{len(json_paths)} .json file(s), "
            f"{len(jsonl_paths)} .jsonl file(s)"
        )

        for p in json_paths + jsonl_paths:
            try:
                if p.suffix.lower() == ".json":
                    rows = _load_json_array_file(p)
                else:
                    rows = _load_jsonl_file(p)

                for obj in rows:
                    obj["_source_path"] = str(p)
                    obj["_category"] = subdir
                    records.append(obj)

                if rows:
                    _info(f"    {p.name}  ->  {len(rows)} records")

            except Exception as exc:  # noqa: BLE001 — intentional broad catch for file I/O
                _warn(f"Read error, skipping: {p}  ({exc})")
                file_errors += 1

    _ok(
        f"Loaded {len(records)} raw rows total  "
        f"({file_errors} file(s) with read errors)"
    )
    return records
