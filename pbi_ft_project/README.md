# pbi_ft_project — PBIP visual.json QLoRA Fine-tuning Pipeline

QLoRA fine-tuning of `Qwen2.5-Coder-7B-Instruct` to generate PBIP
`visual.json` container objects, with strict schema validation, MLflow
tracking, and Azure ML deployment support.

---

## Project layout

```
pbi_ft_project/
├── src/
│   ├── main.py                   Entry point
│   ├── constants.py              All global constants / defaults
│   ├── data/
│   │   ├── loader.py             Raw JSONL loading
│   │   ├── preprocessing.py      Canonicalisation, richness classification
│   │   ├── split.py              Stratified split + write_jsonl
│   │   └── preparation.py        Orchestration + strict schema filter ⭐
│   ├── schema/
│   │   ├── loader.py             schemas.zip → guide string
│   │   └── validator.py          validate_pbip_visual_json ⭐
│   ├── model/
│   │   ├── loader.py             4-bit NF4 model + tokenizer
│   │   └── lora.py               QLoRA adapter
│   ├── training/
│   │   ├── config.py             SFTConfig (TRL-version-safe)
│   │   └── trainer.py            SFTTrainer + merge/save
│   ├── evaluation/
│   │   ├── metrics.py            Scoring functions (pure logic)
│   │   └── evaluator.py          run_eval + EpochEvalCallback
│   └── tracking/
│       ├── mlflow_logger.py      Params / metrics / artefacts
│       ├── system_logger.py      GPU + env info
│       └── cost_tracker.py       Runtime + Azure cost estimate ⭐
├── configs/
│   ├── job.yml                   Azure ML command job
│   └── environment.yml           Conda environment definition
├── outputs/                      Generated at runtime (gitignored)
├── .amlignore
└── README.md
```

---

## Local run

```bash
cd pbi_ft_project/src
python main.py \
    --schema_source /mnt/data/schemas.zip \
    --data_dir /root/power_visual_v2 \
    --eval_samples 50
```

## Azure ML submit

```bash
az ml job create \
    -f pbi_ft_project/configs/job.yml \
    --workspace-name <workspace> \
    --resource-group <resource-group>
```

---

## Key design decisions

| Decision | Rationale |
|---|---|
| Strict schema filter in `data/preparation.py` | No invalid JSON enters training — biggest single performance improvement |
| Separate `skipped_no_target` vs `rejected_schema` counters | Different failure modes need different fixes |
| Richness gate warnings at 60 % and 80 % skeleton | Operator visibility before wasting a training run |
| `eval_samples=50` default | 10 samples is statistically unreliable |
| `CostTracker` context manager | Wraps entire pipeline — cost is always written even on crash |
| MLflow no-op when unavailable | Training never blocked by tracking failures |
| Local import of `EpochEvalCallback` in `trainer.py` | Breaks the `evaluator → trainer → evaluator` circular import |

---

## MLflow artefacts written per run

```
MLflow Run
├── params/          All cfg keys (lr, batch_size, dataset quality …)
├── metrics/         schema_valid_rate, partial_score_mean, train_loss …
└── artifacts/
    ├── all_epochs_metrics.csv
    ├── cost_report.json
    └── final_best_summary.json
```

---

## Dataset health targets

| Metric | Target |
|---|---|
| Skeleton ratio | < 20 % ideal, 20–60 % acceptable, > 60 % fix data first |
| Valid samples after filter | > 1 000 recommended before `--strict_pbip_only` |
| `eval_rich_targets` | > 10 for metrics to be meaningful |
