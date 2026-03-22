"""
main.py
=======
Entry point for the PBIP visual.json QLoRA fine-tuning pipeline.

Execution order:
  1.  Load PBIP schema bundle
  2.  Prepare and validate dataset  (strict schema filter + richness gate)
  3.  Load base model + tokenizer
  4.  Token statistics
  5.  Baseline evaluation (raw model, epoch 0)
  6.  Apply LoRA adapter
  7.  Fine-tune with SFTTrainer  (epoch-end evaluation via callback)
  8.  Final evaluation on best checkpoint
  9.  Merge LoRA → full HF model
  10. Final report + MLflow / cost artefacts

Dependencies are managed by ``configs/environment.yml`` — do NOT add a
runtime pip-install block here.  Azure ML builds the environment from
``environment.yml`` before the job starts, so all packages are already
present when ``main.py`` runs.

Azure ML usage:
    python main.py \\
        --data_dir ${{inputs.data_dir}} \\
        --schema_source ${{inputs.schema_source}} \\
        --eval_samples 50

Local usage:
    python main.py \\
        --schema_source /mnt/data/schemas.zip \\
        --data_dir /root/power_visual_v2
"""

from __future__ import annotations

import argparse
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import set_seed

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.constants import DEFAULTS, SEED, _LINE_WIDTH
from src.data.preparation import (
    build_eval_samples_from_val_rows,
    log_token_stats,
    prepare_visual_data,
)
from src.evaluation.evaluator import run_eval
from src.model.loader import patch_torchvision_imports, phase_load_model
from src.model.lora import apply_lora
from src.schema.loader import load_pbip_schema_bundle
from src.tracking.cost_tracker import CostTracker
from src.tracking.mlflow_logger import (
    end_mlflow_run,
    init_mlflow_run,
    log_artifacts,
    log_dataset_quality,
    log_eval_metrics,
)
from src.tracking.system_logger import log_system_info
from src.training.trainer import run_training_stage, save_merged_model
from src.utils.logging import _banner, _info, _ok, _phase, _warn


# ---------------------------------------------------------------------------
# 2.  ARGUMENT PARSER
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PBIP visual.json QLoRA fine-tuning pipeline",
        allow_abbrev=False,
    )
    parser.add_argument("--schema_source", default=DEFAULTS["schema_source"])
    parser.add_argument("--data_dir", default=DEFAULTS["data_dir"])
    parser.add_argument("--out_dir", default=DEFAULTS["out_dir"])
    parser.add_argument("--eval_dir", default=DEFAULTS["eval_dir"])
    parser.add_argument("--ckpt_dir", default=DEFAULTS["ckpt_dir"])
    parser.add_argument(
        "--epochs", type=int, default=DEFAULTS["main_epochs"], dest="main_epochs"
    )
    parser.add_argument("--model_name", default=DEFAULTS["model_name"])
    parser.add_argument("--device", default=DEFAULTS["device"])
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--grad_accum", type=int, default=DEFAULTS["grad_accum"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--val_ratio", type=float, default=DEFAULTS["val_ratio"])
    parser.add_argument("--max_seq_len", type=int, default=DEFAULTS["max_seq_len"])
    parser.add_argument("--eval_samples", type=int, default=DEFAULTS["eval_samples"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--allow_legacy_to_pbip_skeleton",
        action="store_true",
        default=DEFAULTS["allow_legacy_to_pbip_skeleton"],
        help=(
            "Allow conversion of legacy visual_record targets to PBIP skeletons. "
            "Skeleton targets teach container shape only — not queryState."
        ),
    )
    parser.add_argument(
        "--strict_pbip_only",
        action="store_true",
        help=(
            "Disable legacy → PBIP skeleton conversion. "
            "Only enable once the dataset has >1 000 native rich/partial PBIP targets."
        ),
    )
    parser.add_argument(
        "--raw_json_input",
        action="store_true",
        default=DEFAULTS["raw_json_input"],
        help=(
            "Use the original record JSON (minus visual_json_raw and objects_raw) "
            "as the user turn instead of the metadata prompt. "
            "Preserves all fields: sort_fields, slicer_mode, color_palette, etc. "
            "Results in longer sequences — monitor truncation rate in token stats."
        ),
    )
    parser.add_argument(
        "--azure_vm_sku",
        default="unknown",
        help="Azure VM SKU name for cost estimation (e.g. Standard_NC24ads_A100_v4).",
    )
    parser.add_argument(
        "--mlflow_tracking_uri",
        default="artifacts",
        help="MLflow tracking URI (local path or Azure ML tracking URL).",
    )
    parser.add_argument(
        "--mlflow_experiment_name",
        default="pbip-finetune",
        help="MLflow experiment name.",
    )
    return parser


# ---------------------------------------------------------------------------
# 3.  FINAL REPORT
# ---------------------------------------------------------------------------

def _print_final_report(all_summaries: list[dict[str, Any]]) -> None:
    _phase(9, 9, "Final results summary")
    print(f"\n{'=' * _LINE_WIDTH}")
    print(
        f"  FINAL REPORT  --  PBIP visual.json QLoRA  "
        f"({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})"
    )
    print(f"{'=' * _LINE_WIDTH}")

    cols: list[tuple[str, str, int]] = [
        ("Stage", "stage", 18),
        ("Exact", "exact_match_rate", 7),
        ("Schema", "schema_valid_rate", 8),
        ("VT_Acc", "visual_type_accuracy", 8),
        ("PosAcc", "position_accuracy", 8),
        ("Keys", "key_path_overlap_mean", 8),
        ("Partial", "partial_score_mean", 8),
        ("Loss", "train_loss", 9),
    ]
    header = "  " + "  ".join(f"{label:<{w}}" for label, _, w in cols)
    print(f"\n{header}")
    print(f"  {'-' * 90}")
    for s in all_summaries:
        row = "  " + "  ".join(f"{str(s.get(key, '---')):<{w}}" for _, key, w in cols)
        print(row)

    if all_summaries:
        best = max(all_summaries, key=lambda s: s.get("partial_score_mean", 0.0))
        print("\n  Best stage by partial score:")
        for label, key in (
            ("Stage", "stage"),
            ("Epoch", "epoch"),
            ("Partial score", "partial_score_mean"),
            ("Schema valid", "schema_valid_rate"),
            ("Visual type acc", "visual_type_accuracy"),
            ("Position acc", "position_accuracy"),
            ("Key overlap", "key_path_overlap_mean"),
            ("Train loss", "train_loss"),
        ):
            print(f"  {label:<28} {best.get(key, '---')}")

    print(f"\n{'=' * _LINE_WIDTH}  END OF REPORT  {'=' * _LINE_WIDTH}\n")


# ---------------------------------------------------------------------------
# 4.  MAIN
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:  # noqa: C901
    """End-to-end fine-tuning pipeline entry point."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_arg_parser()
    args, _ = parser.parse_known_args(argv)

    cfg: dict[str, Any] = {
        **DEFAULTS,
        "schema_source": args.schema_source,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "eval_dir": args.eval_dir,
        "ckpt_dir": args.ckpt_dir,
        "main_epochs": args.main_epochs,
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "val_ratio": args.val_ratio,
        "max_seq_len": args.max_seq_len,
        "eval_samples": args.eval_samples,
        "allow_legacy_to_pbip_skeleton": (
            False if args.strict_pbip_only else args.allow_legacy_to_pbip_skeleton
        ),
        "raw_json_input": args.raw_json_input,
        "azure_vm_sku": args.azure_vm_sku,
        "mlflow_tracking_uri": args.mlflow_tracking_uri,
        "mlflow_experiment_name": args.mlflow_experiment_name,
    }

    # Fail fast — these two are required and have no sensible default.
    # On Azure they are always provided by job.yml via ${{inputs.*}}.
    # Locally they must be passed explicitly via --data_dir and --schema_source.
    if not cfg["data_dir"]:
        raise ValueError(
            "--data_dir is required.\n"
            "  Local:    python main.py --data_dir /path/to/dataset\n"
            "  Azure ML: set via job.yml inputs.data_dir"
        )
    if not cfg["schema_source"]:
        raise ValueError(
            "--schema_source is required.\n"
            "  Local:    python main.py --schema_source /path/to/schemas.zip\n"
            "  Azure ML: set via job.yml inputs.schema_source"
        )

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    cfg["_run_id"] = run_id
    eval_root = Path(cfg["eval_dir"]) / run_id
    ckpt_dir = Path(cfg["ckpt_dir"]) / run_id
    eval_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Seed everything for reproducibility.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    set_seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    _banner("PBIP visual.json  —  QLoRA Fine-tuning Pipeline")
    print(f"  Run ID          : {run_id}")
    print(f"  Model           : {cfg['model_name']}")
    print(f"  Schema source   : {cfg['schema_source']}")
    print(f"  Data dir        : {cfg['data_dir']}")
    print(f"  Main epochs     : {cfg['main_epochs']}")
    eff_batch = cfg["batch_size"] * cfg["grad_accum"]
    print(f"  Batch eff.      : {cfg['batch_size']} x {cfg['grad_accum']} = {eff_batch}")
    print(f"  LR              : {cfg['learning_rate']}")
    print(f"  max_seq_len     : {cfg['max_seq_len']}")
    print(f"  Legacy→PBIP     : {cfg['allow_legacy_to_pbip_skeleton']}")
    print(f"  Input mode      : {'raw_json' if cfg['raw_json_input'] else 'metadata_prompt'}")
    print(f"  Azure VM SKU    : {cfg['azure_vm_sku']}")
    print(f"  Eval dir        : {eval_root}")
    print(f"  Ckpt dir        : {ckpt_dir}")

    # ── Tracking setup ───────────────────────────────────────────────────────
    mlflow_run = init_mlflow_run(cfg, run_id)
    log_system_info(mlflow_run)

    # ── Torchvision patch (Lightning.ai / Azure ML) ──────────────────────────
    patch_torchvision_imports()

    all_summaries: list[dict[str, Any]] = []

    try:
        with CostTracker(cfg, eval_root, mlflow_run) as cost_tracker:

            # ── Schema bundle ────────────────────────────────────────────────
            schema_bundle = load_pbip_schema_bundle(cfg["schema_source"])
            _ok(f"Schema guide loaded from: {schema_bundle.get('source')}")
            guide_preview = (schema_bundle.get("guide") or "")[:200]
            _info(f"Schema guide preview     : {guide_preview}…")

            # ── Phase 1: data preparation ────────────────────────────────────
            train_path, val_path, train_rows, val_rows = prepare_visual_data(
                cfg, schema_bundle
            )

            # Log dataset quality stats to MLflow so they appear in the run UI.
            log_dataset_quality(
                {
                    "total_raw":      len(train_rows) + len(val_rows),
                    "total_valid":    len(train_rows) + len(val_rows),
                    "skeleton_ratio": sum(
                        1 for r in train_rows + val_rows
                        if r.get("_target_richness") == "skeleton"
                    ) / max(len(train_rows) + len(val_rows), 1),
                    "rich_count":     sum(
                        1 for r in train_rows + val_rows
                        if r.get("_target_richness") == "rich"
                    ),
                    "legacy_count":   sum(
                        1 for r in train_rows + val_rows
                        if r.get("_was_legacy_converted")
                    ),
                    "rejected_schema": 0,  # already filtered by prepare_visual_data
                }
            )

            # ── Phase 2: model loading ───────────────────────────────────────
            model, tokenizer = phase_load_model(cfg)

            # ── Phase 3: token stats ─────────────────────────────────────────
            _phase(3, 9, "Token statistics")
            log_token_stats(train_path, tokenizer, "train_pbip", cfg["max_seq_len"])
            log_token_stats(val_path, tokenizer, "val_pbip", cfg["max_seq_len"])

            # ── Eval sample construction ─────────────────────────────────────
            eval_samples = build_eval_samples_from_val_rows(val_rows, cfg["eval_samples"])
            _ok(f"Eval samples built: {len(eval_samples)}")
            _info(
                "Eval richness: "
                + ", ".join(
                    f"{k}={sum(1 for s in eval_samples if s.get('target_richness') == k)}"
                    for k in ("rich", "partial", "skeleton", "invalid")
                )
            )

            # ── Phase 4: baseline evaluation ─────────────────────────────────
            _phase(4, 9, "Baseline eval — raw base model before any training")
            model.eval()
            baseline = run_eval(
                model, tokenizer, "baseline", 0,
                cfg["device"], eval_root, eval_samples, schema_bundle,
            )
            all_summaries.append(baseline)
            log_eval_metrics(baseline, step=0)
            _ok(
                f"Baseline  schema={baseline['schema_valid_rate']}  "
                f"partial={baseline['partial_score_mean']}  "
                f"vt_acc={baseline['visual_type_accuracy']}"
            )

            # ── Phase 5: LoRA adapter ────────────────────────────────────────
            model = apply_lora(model, cfg)

            # ── Phase 6: training ────────────────────────────────────────────
            trainer, epoch_summaries, best_loss_ckpt, best_partial_ckpt = (
                run_training_stage(
                    model, tokenizer, cfg, train_path, val_path,
                    ckpt_dir, eval_root, eval_samples, schema_bundle,
                )
            )
            for i, s in enumerate(epoch_summaries, 1):
                all_summaries.append(s)
                log_eval_metrics(s, step=i)
                cost_tracker.mark_epoch(s.get("epoch", i), s.get("train_loss", -1))

            model = trainer.model

            # ── Phase 7: final evaluation ────────────────────────────────────
            _phase(7, 9, "Final eval on best model")
            final = run_eval(
                model, tokenizer, "final_best", cfg["main_epochs"],
                cfg["device"], eval_root, eval_samples, schema_bundle,
                extra_meta={
                    "best_checkpoint": best_partial_ckpt or best_loss_ckpt or "unknown"
                },
            )
            all_summaries.append(final)
            log_eval_metrics(final, step=cfg["main_epochs"] + 1)

            # ── Phase 8: merge and save ──────────────────────────────────────
            out_dir = save_merged_model(
                model, tokenizer, cfg, ckpt_dir,
                best_partial_ckpt or best_loss_ckpt,
            )

            # ── Log artefacts to MLflow ──────────────────────────────────────
            log_artifacts(
                [
                    eval_root / "all_epochs_metrics.csv",
                    eval_root / "cost_report.json",
                    eval_root / "final_best" / "final_best_summary.json",
                ]
            )

    finally:
        # Always end the MLflow run — even if training crashes mid-epoch.
        # Without this the run stays in RUNNING state in the MLflow UI forever.
        end_mlflow_run(mlflow_run)

    # ── Phase 9: final report ────────────────────────────────────────────────
    _print_final_report(all_summaries)

    print(f"{'=' * _LINE_WIDTH}")
    print(f"  [OK]  ALL DONE  run={run_id}")
    print(f"  [..]  Eval results    -> {eval_root.resolve()}")
    print(
        f"  [..]  Best ckpt       -> "
        f"{best_partial_ckpt or best_loss_ckpt or ckpt_dir}"
    )
    print(f"  [..]  Merged model    -> {out_dir}")
    print(f"{'=' * _LINE_WIDTH}\n")


if __name__ == "__main__":
    main()
