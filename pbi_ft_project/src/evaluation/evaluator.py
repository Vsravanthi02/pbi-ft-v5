"""
evaluation/evaluator.py
=======================
Inference loop, per-epoch evaluation callback, and artefact persistence.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState

from src.constants import CSV_COLS, INFERENCE_SYSTEM_PROMPT_TEMPLATE, PBIP_SCHEMA_FALLBACK_GUIDE, _LINE_WIDTH
from src.evaluation.metrics import score_pbip_prediction
from src.utils.logging import _ok


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    model: Any,
    tokenizer: Any,
    prompt: str,
    system_prompt: str,
    device: str = "cuda",
) -> str:
    """Run greedy decoding for a single prompt and return the generated string."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    text: str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=1400,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_eval(
    model: Any,
    tokenizer: Any,
    stage: str,
    epoch_num: int,
    device: str,
    eval_root: Path,
    eval_samples: list[dict[str, Any]],
    schema_bundle: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run inference on *eval_samples*, score results, and persist artefacts.

    Writes:
      - ``{stage}/{stage}_predictions.json``  — per-sample predictions + scores
      - ``{stage}/{stage}_summary.json``      — aggregated metrics
      - ``{stage}/{stage}_report.txt``        — human-readable table
      - ``all_epochs_metrics.csv``            — cumulative CSV (row appended)

    Returns the summary dict.
    """
    stage_dir = eval_root / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n = len(eval_samples)

    system_prompt = INFERENCE_SYSTEM_PROMPT_TEMPLATE.format(
        schema_guide=schema_bundle.get("guide") or PBIP_SCHEMA_FALLBACK_GUIDE
    )
    richness_counts = Counter(s.get("target_richness", "invalid") for s in eval_samples)
    skeleton_eval_count = richness_counts.get("skeleton", 0)
    rich_eval_count = richness_counts.get("rich", 0)
    legacy_eval_count = sum(1 for s in eval_samples if s.get("was_legacy_converted"))

    print(f"\n{'=' * _LINE_WIDTH}")
    print(f"  EVAL  |  stage={stage}  |  epoch={epoch_num}  |  {timestamp}")
    print(f"{'=' * _LINE_WIDTH}")

    results: list[dict[str, Any]] = []
    for i, sample in enumerate(eval_samples, 1):
        print(
            f"\n  [{i:>2}/{n}]  {sample['id']}  "
            f"-> target: {sample.get('visual_type', 'unknown')}"
        )
        t0 = time.time()
        prediction = run_inference(
            model, tokenizer, sample["prompt"], system_prompt, device
        )
        latency_ms = round((time.time() - t0) * 1000, 1)
        scores = score_pbip_prediction(prediction, sample["target"], schema_bundle)
        preview = prediction[:120].replace("\n", " ")
        print(
            f"         preview  : {preview}…\n"
            f"         exact={'EXACT' if scores['exact_match'] else 'MISS'}  "
            f"schema={'OK' if scores['schema_valid'] else 'FAIL'}  "
            f"vt={'OK' if scores['visual_type_correct'] else 'FAIL'}  "
            f"partial={scores['partial_score']}  "
            f"pos={scores['position_accuracy']}  "
            f"keys={scores['key_path_overlap']}  "
            f"fail={scores['failure_type']}  ({latency_ms}ms)"
        )
        results.append(
            {
                "stage": stage,
                "epoch": epoch_num,
                "prompt_id": sample["id"],
                "prompt": sample["prompt"],
                "prediction": prediction,
                "target": sample["target"],
                "latency_ms": latency_ms,
                **scores,
            }
        )

    def _mean(key: str) -> float:
        return round(sum(r[key] for r in results) / n, 4)

    failure_counts = Counter(r["failure_type"] for r in results)

    summary: dict[str, Any] = {
        "stage": stage,
        "epoch": epoch_num,
        "timestamp": timestamp,
        "n_samples": n,
        "exact_match_rate": _mean("exact_match"),
        "valid_json_rate": _mean("valid_json"),
        "schema_valid_rate": _mean("schema_valid"),
        "visual_type_accuracy": _mean("visual_type_correct"),
        "position_accuracy": _mean("position_accuracy"),
        "key_path_overlap_mean": _mean("key_path_overlap"),
        "partial_score_mean": _mean("partial_score"),
        "failure_counts": dict(failure_counts),
        "eval_legacy_converted_targets": legacy_eval_count,
        "eval_skeleton_targets": skeleton_eval_count,
        "eval_rich_targets": rich_eval_count,
        "eval_target_richness": dict(richness_counts),
        **(extra_meta or {}),
    }

    # Print summary table.
    print(f"\n  {'Metric':<28} Value")
    print(f"  {'-' * 42}")
    for label, key in (
        ("Exact Match Rate", "exact_match_rate"),
        ("Valid JSON Rate", "valid_json_rate"),
        ("Schema Valid Rate", "schema_valid_rate"),
        ("Visual Type Accuracy", "visual_type_accuracy"),
        ("Position Accuracy", "position_accuracy"),
        ("Key Path Overlap", "key_path_overlap_mean"),
        ("Partial Score Mean", "partial_score_mean"),
    ):
        print(f"  {label:<28} {summary[key]}")

    print("\n  Failure breakdown:")
    for ft, cnt in sorted(failure_counts.items()):
        print(f"    {ft:<28} {cnt}  ({round(cnt / n * 100, 1)}%)")

    # ── Persist artefacts ────────────────────────────────────────────────────
    json_path = stage_dir / f"{stage}_predictions.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            [{k: v for k, v in r.items() if k != "cleaned_output"} for r in results],
            fh, indent=2, ensure_ascii=False,
        )
    _ok(f"JSON   -> {json_path}")

    summary_path = stage_dir / f"{stage}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    _ok(f"JSON   -> {summary_path}")

    txt_path = stage_dir / f"{stage}_report.txt"
    lines = [
        "=" * 70,
        f"  EVAL REPORT  |  stage: {stage}",
        f"  Timestamp : {timestamp}",
        f"  N samples : {n}",
        "=" * 70,
        "",
        "PER-SAMPLE RESULTS",
        "-" * 70,
        (
            f"  {'ID':<12} {'Exact':<8} {'Schema':<8} "
            f"{'VT':<6} {'Partial':<8} {'Pos':<6} {'Keys':<6} Failure"
        ),
    ]
    for r in results:
        lines.append(
            f"  {r['prompt_id']:<12} "
            f"{'YES' if r['exact_match'] else 'NO':<8} "
            f"{'OK' if r['schema_valid'] else 'FAIL':<8} "
            f"{'OK' if r['visual_type_correct'] else 'FAIL':<6} "
            f"{r['partial_score']:<8} "
            f"{r['position_accuracy']:<6} "
            f"{r['key_path_overlap']:<6} "
            f"{r['failure_type']}"
        )
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    _ok(f"TXT    -> {txt_path}")

    csv_path = eval_root / "all_epochs_metrics.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(summary)
    _ok(f"CSV    -> {csv_path}  (row appended)")

    print(
        f"\n  stage={stage}  exact={summary['exact_match_rate']}  "
        f"schema={summary['schema_valid_rate']}  "
        f"partial={summary['partial_score_mean']}  "
        f"vt={summary['visual_type_accuracy']}"
    )
    print(f"{'=' * _LINE_WIDTH}\n")
    return summary


# ---------------------------------------------------------------------------
# Epoch callback
# ---------------------------------------------------------------------------

class EpochEvalCallback(TrainerCallback):
    """Run PBIP evaluation at the end of every training epoch.

    Tracks the checkpoint with the best ``partial_score_mean`` and saves the
    adapter weights to ``best_partial_main/`` when a new best is found.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        cfg: dict[str, Any],
        eval_root: Path,
        eval_samples: list[dict[str, Any]],
        schema_bundle: dict[str, Any],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.eval_root = eval_root
        self.eval_samples = eval_samples
        self.schema_bundle = schema_bundle
        self.summaries: list[dict[str, Any]] = []
        self.best_partial_score: float = 0.0
        self.best_partial_ckpt: str | None = None

    def on_epoch_end(
        self,
        args: Any,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        epoch_num = int(round(state.epoch))
        train_loss = (
            round(state.log_history[-1].get("loss", -1), 6)
            if state.log_history
            else -1
        )
        print(f"\n{'-' * _LINE_WIDTH}")
        print(f"  EPOCH {epoch_num} DONE  train_loss={train_loss}")
        print(f"{'-' * _LINE_WIDTH}")

        self.model.eval()
        summary = run_eval(
            self.model,
            self.tokenizer,
            f"main_epoch_{epoch_num}",
            epoch_num,
            self.cfg["device"],
            self.eval_root,
            self.eval_samples,
            self.schema_bundle,
            extra_meta={"train_loss": train_loss},
        )
        self.summaries.append(summary)

        ps: float = summary.get("partial_score_mean", 0.0)
        if ps > self.best_partial_score:
            self.best_partial_score = ps
            best_dir = self.eval_root.parent / "best_partial_main"
            best_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(best_dir))
            self.tokenizer.save_pretrained(str(best_dir))
            self.best_partial_ckpt = str(best_dir)
            _ok(
                f"New best partial score {ps:.4f} "
                f"@ epoch {epoch_num} -> {best_dir}"
            )

        self.model.train()
