"""
data/preparation.py
===================
Orchestrates the full data preparation pipeline:

  1. Load raw rows from disk.
  2. Normalise each row — extract and canonicalise a PBIP target.
  3. Strict schema filter — reject samples whose target fails
     ``validate_pbip_visual_json`` (Gap-1 fix).
  4. Dataset quality analysis — report skeleton ratio and warn when it
     exceeds safe thresholds (Gap-2 fix).
  5. Stratified train/val split and JSONL serialisation.

Counter semantics (important — three separate counters):
  ``skipped_no_target``  — canonicalisation produced nothing (source data has
                           no extractable PBIP structure at all).
  ``rejected_schema``    — canonicalisation succeeded but strict schema
                           validation failed (wrong field types, missing keys).
  These are different failure modes requiring different fixes.
"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.constants import SEED
from src.data.loader import collect_raw_visual_rows
from src.data.preprocessing import (
    classify_pbip_target_richness,
    extract_messages,
    has_pbip_query_state,
    normalize_visual_row_to_pbip,
)
from src.data.split import print_data_stats, stratified_split, write_jsonl
from src.schema.validator import validate_pbip_visual_json
from src.utils.helpers import _parse_json_field
from src.utils.logging import _info, _ok, _phase, _warn


def prepare_visual_data(
    cfg: dict[str, Any],
    schema_bundle: dict[str, Any],
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, normalise, strictly validate, and split the training data.

    Returns ``(train_path, val_path, train_rows, val_rows)``.
    """
    _phase(1, 9, f"PBIP visual data prep  <-  {cfg['data_dir']}")
    records = collect_raw_visual_rows(Path(cfg["data_dir"]))
    if not records:
        raise RuntimeError(
            f"No source_training_row.jsonl files found under {cfg['data_dir']}."
        )

    normalized: list[dict[str, Any]] = []
    skipped_no_target: int = 0
    rejected_schema: int = 0

    for row in records:
        # Layer 1 — extract and canonicalise.
        item = normalize_visual_row_to_pbip(
            row,
            schema_bundle,
            cfg["allow_legacy_to_pbip_skeleton"],
            raw_json_input=cfg.get("raw_json_input", False),
        )
        if item is None:
            skipped_no_target += 1
            continue

        # Layer 2 — strict schema validation (Gap-1 fix).
        try:
            target_obj: dict[str, Any] = json.loads(item["messages"][-1]["content"])
        except (json.JSONDecodeError, IndexError, KeyError):
            rejected_schema += 1
            continue

        valid, _ = validate_pbip_visual_json(target_obj, schema_bundle)
        if not valid:
            rejected_schema += 1
            continue

        normalized.append(item)

    if not normalized:
        raise RuntimeError(
            "No PBIP-valid targets survived strict schema filtering. "
            "Dataset quality is too low — fix source data before training. "
            "Enable --allow_legacy_to_pbip_skeleton or supply native PBIP targets."
        )

    # ── Dataset quality analysis (Gap-2 fix) ────────────────────────────────
    total_raw: int = len(records)
    total_valid: int = len(normalized)

    richness_counts = Counter(r.get("_target_richness", "invalid") for r in normalized)
    skeleton_count: int = richness_counts.get("skeleton", 0)
    rich_count: int = richness_counts.get("rich", 0)
    partial_count: int = richness_counts.get("partial", 0)
    skeleton_ratio: float = skeleton_count / total_valid if total_valid else 0.0

    legacy_count: int = sum(1 for r in normalized if r.get("_was_legacy_converted"))

    print(f"\n  ── DATASET QUALITY ──────────────────────────────────")
    print(f"  {'Total raw rows':<38} {total_raw}")
    print(f"  {'Valid (after strict filter)':<38} {total_valid}")
    print(f"  {'Skipped (no extractable target)':<38} {skipped_no_target}")
    print(f"  {'Rejected (schema invalid)':<38} {rejected_schema}")
    print(f"  {'Rich samples (queryState present)':<38} {rich_count}")
    print(f"  {'Partial samples (query/objects)':<38} {partial_count}")
    print(f"  {'Skeleton samples (visualType only)':<38} {skeleton_count}")
    print(f"  {'Skeleton ratio':<38} {round(skeleton_ratio * 100, 1)}%")
    print(
        f"  {'Legacy-converted samples':<38} "
        f"{legacy_count} "
        f"({round(100 * legacy_count / total_valid, 1) if total_valid else 0}%)"
    )

    # ── Richness gate warnings ───────────────────────────────────────────────
    if skeleton_ratio > 0.8:
        _warn(
            f"Dataset is {round(skeleton_ratio * 100, 1)}% skeleton (>80%). "
            "Training will likely underperform. Collect real PBIP exports first."
        )
    elif skeleton_ratio > 0.6:
        _warn(
            f"Dataset is {round(skeleton_ratio * 100, 1)}% skeleton (>60%). "
            "Model will learn container shape but not queryState / objects logic."
        )

    if legacy_count:
        pct = round(100 * legacy_count / total_valid, 1) if total_valid else 0
        _warn(
            f"{legacy_count} ({pct}%) samples were legacy-converted — "
            "no queryState projections in those targets."
        )
        if pct >= 50:
            _warn(
                "More than half the dataset is legacy-converted. "
                "Model may learn container shape but not full PBIP logic."
            )

    if total_valid < 500:
        _warn(
            f"Only {total_valid} valid samples after filtering. "
            "Consider improving dataset quality before training."
        )

    # ── Split and write ──────────────────────────────────────────────────────
    train, val = stratified_split(normalized, cfg["val_ratio"], SEED)
    out_dir = Path(cfg["out_dir"])
    train_path = out_dir / "train_pbip.jsonl"
    val_path = out_dir / "val_pbip.jsonl"
    write_jsonl(train, train_path)
    write_jsonl(val, val_path)
    print_data_stats(train, val)

    return train_path, val_path, train, val


def log_token_stats(
    path: Path,
    tokenizer: Any,
    label: str,
    max_seq_len: int,
) -> None:
    """Print token-length distribution for a JSONL dataset file."""
    lengths: list[int] = []
    truncated = 0

    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            if not msgs:
                continue
            text: str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            n = len(ids)
            lengths.append(n)
            if n > max_seq_len:
                truncated += 1

    if not lengths:
        _warn(f"Token stats [{label}]: no samples found.")
        return

    lengths.sort()
    n = len(lengths)

    def _pct(q: float) -> int:
        return lengths[min(int(n * q), n - 1)]

    print(f"\n  ── Token stats  [{label}]  {'─' * 36}")
    for label_str, val in (
        ("Samples", f"{n:>10,}"),
        ("Min tokens", f"{lengths[0]:>10,}"),
        ("p25", f"{_pct(0.25):>10,}"),
        ("Median (p50)", f"{_pct(0.50):>10,}"),
        ("Mean", f"{round(sum(lengths) / n):>10,}"),
        ("p75", f"{_pct(0.75):>10,}"),
        ("p90", f"{_pct(0.90):>10,}"),
        ("p95", f"{_pct(0.95):>10,}"),
        ("p99", f"{_pct(0.99):>10,}"),
        ("Max tokens", f"{lengths[-1]:>10,}"),
        ("Total tokens", f"{sum(lengths):>10,}"),
        ("max_seq_len", f"{max_seq_len:>10,}"),
        (
            "Truncated (> max_seq_len)",
            f"{truncated:>10,}  ({round(100 * truncated / n, 1)}%)",
        ),
    ):
        print(f"  {label_str:<32} {val}")


def build_eval_samples_from_val_rows(
    val_rows: list[dict[str, Any]],
    n: int,
) -> list[dict[str, Any]]:
    """Sample up to *n* evaluation records from the validation split."""
    import random as _r

    rows = deepcopy(val_rows)
    _r.Random(SEED).shuffle(rows)
    rows = rows[: max(1, min(n, len(rows)))]
    out: list[dict[str, Any]] = []

    for i, row in enumerate(rows, 1):
        _, user, assistant = extract_messages(row)
        target = _parse_json_field(assistant) or {}
        vtype: str = (target.get("visual") or {}).get("visualType") or "unknown"
        out.append(
            {
                "id": f"eval_{i:03d}",
                "prompt": user,
                "target": target,
                "visual_type": vtype,
                "was_legacy_converted": bool(row.get("_was_legacy_converted")),
                "target_richness": row.get(
                    "_target_richness", classify_pbip_target_richness(target)
                ),
                "has_query_state": has_pbip_query_state(target),
            }
        )
    return out
