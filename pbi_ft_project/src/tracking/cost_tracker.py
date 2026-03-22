"""
tracking/cost_tracker.py
========================
Tracks wall-clock training time and estimates Azure ML compute cost.

The cost estimate is purely informational — it is based on the VM SKU's
published on-demand rate and does not account for reserved instances,
spot pricing, or Azure discounts.

Writes ``cost_report.json`` to the eval directory and optionally logs it
as an MLflow artefact.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.utils.logging import _info, _ok, _warn

# Published on-demand rates (USD/hour) for common Azure ML GPU SKUs.
# Update these when Azure pricing changes.
_AZURE_GPU_RATES: dict[str, float] = {
    "Standard_NC6s_v3": 3.06,
    "Standard_NC12s_v3": 6.12,
    "Standard_NC24s_v3": 12.24,
    "Standard_NC6": 0.90,
    "Standard_NC12": 1.80,
    "Standard_NC24": 3.60,
    "Standard_NC24ads_A100_v4": 3.67,
    "Standard_ND96asr_v4": 27.20,
    "Standard_ND40rs_v2": 22.03,
    "unknown": 0.0,
}


class CostTracker:
    """Context manager that measures elapsed time and writes a cost report.

    Usage::

        with CostTracker(cfg, eval_root, mlflow_run) as tracker:
            # ... training ...
            tracker.mark_epoch(epoch_num, train_loss)
        # cost_report.json written on exit

    """

    def __init__(
        self,
        cfg: dict[str, Any],
        eval_root: Path,
        mlflow_run: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.eval_root = eval_root
        self.mlflow_run = mlflow_run
        self._start: float = 0.0
        self._epoch_marks: list[dict[str, Any]] = []
        self._report: dict[str, Any] = {}

    def __enter__(self) -> "CostTracker":
        self._start = time.time()
        return self

    def mark_epoch(self, epoch_num: int, train_loss: float) -> None:
        """Record a checkpoint after each epoch."""
        self._epoch_marks.append(
            {
                "epoch": epoch_num,
                "elapsed_seconds": round(time.time() - self._start, 1),
                "train_loss": train_loss,
            }
        )

    def __exit__(self, *_: Any) -> None:
        elapsed_s = round(time.time() - self._start, 1)
        elapsed_h = round(elapsed_s / 3600, 4)

        vm_sku = self.cfg.get("azure_vm_sku", "unknown")
        rate = _AZURE_GPU_RATES.get(vm_sku, 0.0)
        estimated_cost_usd = round(rate * elapsed_h, 4)

        self._report = {
            "run_id": self.cfg.get("_run_id", "unknown"),
            "vm_sku": vm_sku,
            "rate_usd_per_hour": rate,
            "elapsed_seconds": elapsed_s,
            "elapsed_hours": elapsed_h,
            "estimated_cost_usd": estimated_cost_usd,
            "epochs": self._epoch_marks,
            "model_name": self.cfg.get("model_name", "unknown"),
            "main_epochs": self.cfg.get("main_epochs", 0),
            "batch_size": self.cfg.get("batch_size", 0),
            "grad_accum": self.cfg.get("grad_accum", 0),
            "learning_rate": self.cfg.get("learning_rate", 0),
            "max_seq_len": self.cfg.get("max_seq_len", 0),
        }

        report_path = self.eval_root / "cost_report.json"
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(self._report, fh, indent=2, ensure_ascii=False)
        _ok(f"Cost report -> {report_path}")

        print(f"\n  ── Cost summary {'─' * 53}")
        print(f"  {'VM SKU':<35} {vm_sku}")
        print(f"  {'Rate (USD/hr)':<35} ${rate}")
        print(f"  {'Elapsed':<35} {elapsed_s}s  ({elapsed_h}h)")
        if rate > 0:
            print(f"  {'Estimated cost (USD)':<35} ${estimated_cost_usd}")
        else:
            _info("VM SKU rate unknown — set cfg['azure_vm_sku'] for cost estimate.")

        if self.mlflow_run is not None:
            try:
                import mlflow
                mlflow.log_metrics(
                    {
                        "training_elapsed_seconds": elapsed_s,
                        "estimated_cost_usd": estimated_cost_usd,
                    }
                )
                mlflow.log_artifact(str(report_path))
            except Exception as exc:  # noqa: BLE001
                _warn(f"MLflow cost log failed (non-fatal): {exc}")

    @property
    def report(self) -> dict[str, Any]:
        return self._report
