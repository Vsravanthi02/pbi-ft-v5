"""
model/loader.py
===============
Download and load the base model with 4-bit NF4 quantisation.
Includes the torchvision import-patch required on Lightning.ai / Azure ML.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.logging import _info, _ok, _phase


def patch_torchvision_imports() -> None:
    """Patch transformers so a missing torchvision does not crash imports.

    Safe to call multiple times — guarded by a ``# tv-patched`` marker comment.
    """
    import importlib.util as _ilu

    tr_spec = _ilu.find_spec("transformers")
    if not tr_spec:
        return

    tr_root = pathlib.Path(tr_spec.origin).parent

    ut_path = tr_root / "utils" / "import_utils.py"
    if ut_path.exists():
        txt = ut_path.read_text("utf-8")
        if "def is_torchvision_available():" in txt and "# tv-patched" not in txt:
            marker = "def is_torchvision_available():"
            idx = txt.find(marker)
            if idx >= 0:
                next_fn = txt.find("\ndef ", idx + 30)
                next_fn = len(txt) if next_fn < 0 else next_fn
                txt = (
                    txt[:idx]
                    + marker
                    + "  # tv-patched\n    return False\n"
                    + txt[next_fn:]
                )
                ut_path.write_text(txt, "utf-8")

    iu_path = tr_root / "image_utils.py"
    if iu_path.exists():
        txt = iu_path.read_text("utf-8")
        if "from torchvision" in txt and "# tv-patched" not in txt:
            txt = txt.replace(
                "if is_torchvision_available():", "if False:  # tv-patched", 1
            )
            iu_path.write_text(txt, "utf-8")


def phase_load_model(cfg: dict[str, Any]) -> tuple[Any, Any]:
    """Download and load the base model with 4-bit NF4 quantisation.

    Returns ``(model, tokenizer)``.
    """
    _phase(2, 9, f"Download + load  {cfg['model_name']}  (4-bit NF4 QLoRA)")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"], trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    _ok("Tokenizer loaded.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    _info("Loading 4-bit NF4 quantised model…")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    _ok(f"Model loaded in {round(time.time() - t0, 1)}s.")
    return model, tokenizer
