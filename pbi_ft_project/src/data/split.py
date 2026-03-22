"""
data/split.py
=============
Stratified train/val split (preserves visual-type distribution) and
JSONL serialisation helpers.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.utils.logging import _info, _ok


def stratified_split(
    records: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split *records* into train / val while preserving visual-type distribution."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_type[rec.get("_visual_type", "unknown")].append(rec)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []

    for items in by_type.values():
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio)) if len(items) > 1 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write *records* to a JSONL file, omitting private ``_``-prefixed keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            clean = {k: v for k, v in rec.items() if not k.startswith("_")}
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
    _ok(f"Written {len(records):>6} samples -> {path}")


def print_data_stats(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
) -> None:
    """Print a compact summary of the train / val split."""
    all_records = train + val
    by_type = Counter(r.get("_visual_type", "unknown") for r in all_records)
    by_cat = Counter(r.get("_source_category", "unknown") for r in all_records)

    print(f"\n  {'Metric':<32} Value")
    print(f"  {'-' * 50}")
    print(f"  {'Total samples':<32} {len(all_records)}")
    print(f"  {'Train':<32} {len(train)}")
    print(f"  {'Val':<32} {len(val)}")
    print(f"  {'Unique visual types':<32} {len(by_type)}")
    for cat, cnt in sorted(by_cat.items()):
        print(f"  {'  [' + cat + ']':<32} {cnt}")
    print(f"\n  {'Visual Type':<45} {'Count':>6}  Bar")
    print(f"  {'-' * 55}")
    for vtype, cnt in sorted(by_type.items(), key=lambda x: -x[1])[:30]:
        bar = "X" * min(cnt, 25)
        print(f"  {vtype:<45} {cnt:>6}  {bar}")
    if len(by_type) > 30:
        _info(f"  ... and {len(by_type) - 30} more visual types")
