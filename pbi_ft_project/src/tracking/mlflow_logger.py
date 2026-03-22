"""
tracking/mlflow_logger.py
=========================
MLflow integration: log parameters, per-epoch metrics, and artefacts.

Designed to be a no-op when MLflow is not available or when
``cfg["enable_mlflow"]`` is False — so the training loop is never blocked
by a tracking failure.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.utils.logging import _info, _ok, _warn


def _mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
        return True
    except ImportError:
        return False


def init_mlflow_run(cfg: dict[str, Any], run_id: str) -> Any | None:
    """Start an MLflow run and log all training hyperparameters.

    Returns the active ``mlflow.ActiveRun`` context manager, or ``None`` when
    MLflow is unavailable.
    """
    if not _mlflow_available():
        _warn("MLflow not installed — tracking disabled.")
        return None

    import mlflow

    tracking_uri = cfg.get("mlflow_tracking_uri") or os.environ.get(
        "MLFLOW_TRACKING_URI", "artifacts"
    )
    experiment_name = cfg.get("mlflow_experiment_name", "pbip-finetune")

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        run = mlflow.start_run(run_name=run_id)
        _ok(f"MLflow run started: {run.info.run_id}  experiment={experiment_name}")

        # Log all non-path hyperparameters.
        skip_keys = {"schema_source", "data_dir", "out_dir", "eval_dir", "ckpt_dir"}
        params = {
            k: str(v) for k, v in cfg.items()
            if k not in skip_keys and not k.startswith("_")
        }
        mlflow.log_params(params)
        _info(f"MLflow params logged: {list(params.keys())}")
        return run

    except Exception as exc:  # noqa: BLE001
        _warn(f"MLflow init failed (non-fatal): {exc}")
        return None


def log_eval_metrics(
    summary: dict[str, Any],
    step: int | None = None,
) -> None:
    """Log a single evaluation summary dict to the active MLflow run."""
    if not _mlflow_available():
        return

    import mlflow

    metric_keys = (
        "exact_match_rate",
        "valid_json_rate",
        "schema_valid_rate",
        "visual_type_accuracy",
        "position_accuracy",
        "key_path_overlap_mean",
        "partial_score_mean",
        "train_loss",
    )
    try:
        metrics = {k: float(summary[k]) for k in metric_keys if k in summary}
        if step is not None:
            mlflow.log_metrics(metrics, step=step)
        else:
            mlflow.log_metrics(metrics, step=summary.get("epoch", 0))
    except Exception as exc:  # noqa: BLE001
        _warn(f"MLflow metrics log failed (non-fatal): {exc}")


def log_dataset_quality(quality: dict[str, Any]) -> None:
    """Log dataset quality stats (total, valid, skeleton ratio, etc.)."""
    if not _mlflow_available():
        return

    import mlflow

    try:
        mlflow.log_params(
            {
                "dataset_total_raw": quality.get("total_raw", 0),
                "dataset_total_valid": quality.get("total_valid", 0),
                "dataset_rejected_schema": quality.get("rejected_schema", 0),
                "dataset_skeleton_ratio": round(quality.get("skeleton_ratio", 0.0), 3),
                "dataset_rich_count": quality.get("rich_count", 0),
                "dataset_legacy_count": quality.get("legacy_count", 0),
            }
        )
    except Exception as exc:  # noqa: BLE001
        _warn(f"MLflow dataset quality log failed (non-fatal): {exc}")


def log_artifacts(paths: list[Path]) -> None:
    """Log a list of file paths as MLflow artefacts."""
    if not _mlflow_available():
        return

    import mlflow

    for p in paths:
        try:
            if p.exists():
                mlflow.log_artifact(str(p))
                _info(f"MLflow artefact logged: {p.name}")
        except Exception as exc:  # noqa: BLE001
            _warn(f"MLflow artefact log failed for {p}: {exc}")


def end_mlflow_run(run: Any | None) -> None:
    """End the active MLflow run."""
    if run is None or not _mlflow_available():
        return
    try:
        import mlflow
        mlflow.end_run()
        _ok("MLflow run ended.")
    except Exception as exc:  # noqa: BLE001
        _warn(f"MLflow end_run failed (non-fatal): {exc}")
