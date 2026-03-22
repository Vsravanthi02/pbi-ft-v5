"""
tracking/system_logger.py
=========================
Log GPU hardware and software environment info at the start of a run.
Writes to console and optionally to MLflow params.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any

from src.utils.logging import _info, _warn


def collect_system_info() -> dict[str, str]:
    """Collect GPU, CUDA, Python, and OS info into a flat string dict."""
    info: dict[str, str] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda or "unknown"
            info["gpu_count"] = str(torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info[f"gpu_{i}_name"] = props.name
                info[f"gpu_{i}_memory_gb"] = str(
                    round(props.total_memory / (1024 ** 3), 1)
                )
    except ImportError:
        info["torch_version"] = "not_installed"

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            info["nvidia_driver"] = result.stdout.strip().split("\n")[0]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    for pkg in ("transformers", "peft", "trl", "bitsandbytes", "accelerate"):
        try:
            import importlib.metadata as _im
            info[f"pkg_{pkg}"] = _im.version(pkg)
        except Exception:  # noqa: BLE001
            info[f"pkg_{pkg}"] = "unknown"

    return info


def log_system_info(mlflow_run: Any | None = None) -> dict[str, str]:
    """Print and optionally MLflow-log system environment info.

    Returns the info dict so ``main.py`` can include it in the run summary.
    """
    info = collect_system_info()

    print(f"\n  ── System info {'─' * 54}")
    for k, v in info.items():
        print(f"  {k:<35} {v}")

    if mlflow_run is not None:
        try:
            import mlflow
            mlflow.log_params({f"sys_{k}": v for k, v in info.items()})
        except Exception as exc:  # noqa: BLE001
            _warn(f"MLflow system info log failed (non-fatal): {exc}")

    return info
