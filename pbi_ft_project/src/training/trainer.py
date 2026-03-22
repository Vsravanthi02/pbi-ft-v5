"""
training/trainer.py
===================
``SFTTrainer`` construction, the main training stage, and merged-model saving.
"""

from __future__ import annotations

import inspect
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM
from trl import SFTTrainer

from src.training.config import build_sft_config
from src.utils.logging import _info, _ok, _phase


def load_jsonl_as_dataset(path: Path, label: str) -> Dataset:
    """Load a JSONL file into a HuggingFace ``Dataset``."""
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    _ok(f"{label}: {len(rows)} records loaded.")
    return Dataset.from_list(rows)


def build_trainer(
    model: Any,
    tokenizer: Any,
    train_ds: Dataset,
    val_ds: Dataset,
    sft_args: Any,
    callback: Any,
) -> SFTTrainer:
    """Instantiate ``SFTTrainer`` with API compatibility across TRL versions.

    TRL 0.17.x renamed the tokenizer parameter to ``processing_class``;
    this function detects the correct keyword at runtime.
    """
    tp = inspect.signature(SFTTrainer.__init__).parameters
    kwargs: dict[str, Any] = dict(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
        callbacks=[callback],
    )
    kwargs["processing_class" if "processing_class" in tp else "tokenizer"] = tokenizer
    return SFTTrainer(**kwargs)


def run_training_stage(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    train_path: Path,
    val_path: Path,
    ckpt_dir: Path,
    eval_root: Path,
    eval_samples: list[dict[str, Any]],
    schema_bundle: dict[str, Any],
) -> tuple[SFTTrainer, list[dict[str, Any]], str | None, str | None]:
    """Phase 6: fine-tune the model with ``SFTTrainer``.

    Imports ``EpochEvalCallback`` locally to avoid a circular import
    (evaluator → trainer → evaluator).

    Returns ``(trainer, epoch_summaries, best_loss_ckpt, best_partial_ckpt)``.
    """
    from src.evaluation.evaluator import EpochEvalCallback  # local import — avoids cycle

    _phase(6, 9, f"Main fine-tuning  ({cfg['main_epochs']} epochs)")
    train_ds = load_jsonl_as_dataset(train_path, "TRAIN")
    val_ds = load_jsonl_as_dataset(val_path, "VAL")

    steps_per_epoch = math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["grad_accum"]))
    total_steps = steps_per_epoch * cfg["main_epochs"]
    warmup_steps = max(1, math.ceil(total_steps * cfg["warmup_ratio"]))
    _info(
        f"Steps/epoch={steps_per_epoch}  "
        f"total={total_steps}  warmup={warmup_steps}"
    )

    stage_ckpt = ckpt_dir / "main"
    stage_ckpt.mkdir(parents=True, exist_ok=True)

    callback = EpochEvalCallback(
        model, tokenizer, cfg, eval_root, eval_samples, schema_bundle
    )
    sft_args = build_sft_config(cfg, str(stage_ckpt), cfg["main_epochs"], warmup_steps)
    trainer = build_trainer(model, tokenizer, train_ds, val_ds, sft_args, callback)

    t0 = time.time()
    trainer.train()
    _ok(f"Training completed in {round((time.time() - t0) / 60, 1)} min.")

    best_loss_ckpt: str | None = getattr(trainer.state, "best_model_checkpoint", None)
    _ok(f"Best checkpoint (eval_loss)    : {best_loss_ckpt or 'not tracked'}")
    _ok(f"Best checkpoint (partial score): {callback.best_partial_ckpt or 'not tracked'}")
    _ok(f"Best partial score             : {callback.best_partial_score}")
    _ok(f"Best eval_loss                 : {getattr(trainer.state, 'best_metric', '?')}")

    return trainer, callback.summaries, best_loss_ckpt, callback.best_partial_ckpt


def save_merged_model(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    ckpt_dir: Path,
    best_ckpt: str | None,
) -> Path:
    """Merge LoRA weights into the base model and save a full HF checkpoint.

    The output is a standard ``AutoModelForCausalLM``-loadable directory —
    no PEFT dependency required at inference time.
    """
    _phase(8, 9, "Save merged model")
    out_dir = ckpt_dir / "finetuned_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    _info("Reloading base model on CPU for weight merging…")
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    if best_ckpt and Path(best_ckpt).exists():
        peft_model = PeftModel.from_pretrained(base, best_ckpt, torch_dtype=torch.bfloat16)
    else:
        tmp = ckpt_dir / "_tmp_adapter"
        model.save_pretrained(str(tmp))
        peft_model = PeftModel.from_pretrained(base, str(tmp), torch_dtype=torch.bfloat16)

    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    _ok(f"Merged HF model saved -> {out_dir}")

    tmp = ckpt_dir / "_tmp_adapter"
    if tmp.exists():
        shutil.rmtree(tmp)

    del base, peft_model, merged
    torch.cuda.empty_cache()
    return out_dir
