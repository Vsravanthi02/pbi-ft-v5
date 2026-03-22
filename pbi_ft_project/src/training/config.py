"""
training/config.py
==================
Build an ``SFTConfig`` that is forward-compatible with TRL 0.17.x, where the
sequence-length parameter may be named ``max_seq_length`` or ``max_length``
depending on the exact patch version.
"""

from __future__ import annotations

import inspect
from typing import Any

from trl import SFTConfig

from src.constants import SEED


def build_sft_config(
    cfg: dict[str, Any],
    output_dir: str,
    num_epochs: int,
    warmup_steps: int,
) -> SFTConfig:
    """Build an ``SFTConfig`` compatible with TRL 0.17.x signature variants."""
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    seq_kw: dict[str, Any] = {}
    if "max_seq_length" in sft_params:
        seq_kw["max_seq_length"] = cfg["max_seq_len"]
    elif "max_length" in sft_params:
        seq_kw["max_length"] = cfg["max_seq_len"]

    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        fp16=False,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=num_epochs + 1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=SEED,
        **seq_kw,
    )
