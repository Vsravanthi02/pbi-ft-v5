"""
constants.py
============
All pipeline-wide constants.  Every other module imports from here —
never define magic strings or defaults anywhere else.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42
_LINE_WIDTH: int = 72

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_NAME: str = "Qwen/Qwen2.5-Coder-7B-Instruct"

# ---------------------------------------------------------------------------
# PBIP schema
# ---------------------------------------------------------------------------
# Canonical schema URL used when building skeleton targets.
# Updated to 2.6.0 — the version present in real extracted PBIP data.
PBIP_VISUAL_CONTAINER_SCHEMA_URL: str = (
    "https://developer.microsoft.com/json-schemas/fabric/"
    "item/report/definition/visualContainer/2.6.0/schema.json"
)

# URL prefix shared across all PBIP visual container schema versions.
# The validator accepts any URL that starts with this prefix so samples
# using 2.5.0, 2.6.0, or future versions are never rejected just because
# Microsoft incremented the schema version number.
PBIP_VISUAL_CONTAINER_SCHEMA_URL_PREFIX: str = (
    "https://developer.microsoft.com/json-schemas/fabric/"
    "item/report/definition/visualContainer/"
)

PBIP_SCHEMA_FALLBACK_GUIDE: str = (
    "Top-level visual container fields: $schema, name, position, visual. "
    "position should contain x, y, width, height, and optional z/tabOrder/angle. "
    "visual should contain visualType and may contain query, objects, "
    "visualContainerObjects, syncGroup, drillFilterOtherVisuals."
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
TRAINING_SYSTEM_PROMPT: str = (
    "You are an expert Power BI PBIP developer. "
    "Generate a valid PBIP visual.json container object. "
    "Output ONLY raw JSON with top-level keys $schema, name, position, and visual. "
    "Put the visual type exactly in visual.visualType. "
    "Do not output markdown or explanations."
)

# System prompt used when the user turn is the raw extracted record JSON
# (--raw_json_input mode).  Slightly different wording to make clear the
# input is a full record object, not a natural-language description.
TRAINING_SYSTEM_PROMPT_RAW_JSON: str = (
    "You are an expert Power BI PBIP developer. "
    "You will receive a JSON object describing a Power BI visual record. "
    "Generate the corresponding valid PBIP visual.json container object. "
    "Output ONLY raw JSON with top-level keys $schema, name, position, and visual. "
    "Put the visual type exactly in visual.visualType. "
    "Do not output markdown or explanations."
)

# Fields stripped from the raw record before it is used as the user turn.
# These must never appear in the input because:
#   - visual_json_raw   : the answer itself — model would just copy it
#   - objects_raw       : duplicates visual.objects in the target
#   - Pipeline-internal fields (_*) are already stripped by write_jsonl,
#     but listed here as a safety net in case they arrive in-memory.
STRIP_FROM_RAW_JSON_INPUT: frozenset[str] = frozenset({
    "visual_json_raw",
    "objects_raw",
    "_source_path",
    "_category",
    "_was_legacy_converted",
    "_target_richness",
    "_visual_type",
})

INFERENCE_SYSTEM_PROMPT_TEMPLATE: str = """\
You are an expert Power BI PBIP developer.
Generate a single valid PBIP `visual.json` container object.

PBIP schema guide:
{schema_guide}

STRICT RULES:
1. Output ONLY raw JSON. No explanation. No markdown. No code fences.
2. Output exactly one JSON object representing a PBIP visual container.
3. Top-level keys: $schema, name, position, visual.
4. Put the visual type exactly in visual.visualType.
5. position must contain x, y, width, height as numbers.
6. Never invent wrapper keys like result, data, output, or visual_record.
"""

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Keys searched in priority order when extracting the PBIP target from a raw row.
# ``visual_json_raw`` is placed first because it is the field name used in
# real PBIP extracts produced by the Quintesys extraction pipeline — it contains
# the full PBIP visual container JSON including queryState projections (rich target).
# All other keys are fallbacks for legacy or alternative dataset shapes.
TARGET_CANDIDATE_KEYS: tuple[str, ...] = (
    "visual_json_raw",        # real PBIP extracts  ← PRIMARY
    "pbip_visual_json",       # explicitly labelled PBIP targets
    "visual_json",            # generic visual json field
    "visualContainer",        # alternative field name
    "visual_container",       # snake_case variant
    "target_json",            # explicitly labelled targets
    "target",                 # generic target field
    "output",                 # model output field
    "assistant_output",       # chat-format assistant turn
    "canonical_visual_json",  # pre-canonicalised targets
)

# ---------------------------------------------------------------------------
# CSV metrics columns
# ---------------------------------------------------------------------------
CSV_COLS: list[str] = [
    "stage",
    "epoch",
    "timestamp",
    "n_samples",
    "exact_match_rate",
    "valid_json_rate",
    "schema_valid_rate",
    "visual_type_accuracy",
    "position_accuracy",
    "key_path_overlap_mean",
    "partial_score_mean",
    "train_loss",
    "eval_legacy_converted_targets",
    "eval_skeleton_targets",
    "eval_rich_targets",
]

# ---------------------------------------------------------------------------
# Training defaults (all overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULTS: dict[str, Any] = dict(
    model_name=MODEL_NAME,
    schema_source=None,     # required — pass --schema_source or set via job.yml input
    data_dir=None,          # required — pass --data_dir or set via job.yml input
    out_dir="outputs/data_pbip",
    eval_dir="outputs/eval_results_pbip",
    ckpt_dir="outputs/checkpoints_pbip",
    main_epochs=2,
    batch_size=2,
    grad_accum=4,
    learning_rate=1e-4,
    max_seq_len=2048,
    warmup_ratio=0.05,
    val_ratio=0.10,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    device="cuda",
    eval_samples=50,
    allow_legacy_to_pbip_skeleton=True,
    raw_json_input=False,   # True → user turn is raw record JSON (visual_json_raw stripped)
                            # False → user turn is built from metadata fields (default)
)
