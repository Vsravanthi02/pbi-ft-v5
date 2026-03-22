"""
model/lora.py
=============
Attach a QLoRA adapter to the quantised base model.
"""

from __future__ import annotations

from typing import Any

from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from src.utils.logging import _ok


def apply_lora(model: Any, cfg: dict[str, Any]) -> Any:
    """Attach LoRA adapter to *model* and return the PEFT-wrapped model.

    Target modules cover all projection layers in the Qwen2.5 attention and
    MLP blocks.  ``bias="none"`` is standard practice for QLoRA.
    """
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    _ok(f"LoRA applied  r={cfg['lora_r']}  alpha={cfg['lora_alpha']}.")
    return model
