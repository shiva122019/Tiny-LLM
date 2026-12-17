# Neutron Star — Week 1: Dataset Inspection & Preprocessing

Week 1 data engineering pipeline for **Project Neutron Star** (preparing three independent ≤500M-parameter, ≤600 MB GGUF/ONNX, CPU-only offline student models—with **no training, distillation, synthetic QA generation, or evaluation implemented yet**).

## Datasets Covered

- **Dataset A — FictionalQA:** [`jwkirchenbauer/fictionalqa`](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa) (revision `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`)
  - 8 configurations (`seeds`, `fictsheets`, `fictions`, `fict_qa`, `blind_answer_attempts`, `informed_answer_attempts`, `gend_mcq_w_grades_03-01-26`, `joined_qa`)
- **Dataset B — RepLiQA:** [`ServiceNow/repliqa`](https://huggingface.co/datasets/ServiceNow/repliqa) (revision `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`)
  - 5 official splits (`repliqa_0` .. `repliqa_4`), totaling `89,770` QA records across `17,954` unique documents
- **Dataset C — Genesis Knowledge Corpus:** `UNRELEASED` (intentionally excluded; do not download or substitute)

## Project Structure

```text
.
├── configs/week1_config.yaml     # Reproducible configuration, dataset IDs, seed=42
├── data/
│   ├── raw/                      # Gitignored raw cache placeholder
│   ├── processed/                # Canonical deduplicated/normalized Parquet tables (gitignored)
│   └── samples/                  # 10-record JSONL samples per config/split
├── logs/
│   └── resource_usage.csv        # Token budget, VRAM, and experiment audit log
├── reports/
│   ├── dataset_inventory.md      # Full schema, counts, samples, and representation analysis
│   ├── dataset_stats.json        # Machine-readable provenance, validation, and statistics
│   ├── data_quality_report.md    # Anomalies, unanswerables, duplicates, and env record
│   ├── model_selection.md        # Stage A candidate comparison & organizer approval gate
│   ├── hardware_report.md        # Stage A live GPU, RAM, disk, and training stack readiness
│   └── figures/                  # Document character-length histograms
├── src/
│   ├── data_loading.py           # HF streaming loader & provenance metadata fetcher
│   ├── data_validation.py        # Schema, null, duplicate, unanswerable, and anomaly checks
│   ├── preprocessing.py          # Non-destructive normalization preserving raw_* & IDs
│   ├── statistics.py             # Quantiles, counts, and length histograms
│   ├── tokenization.py           # Reusable tokenizer interface (pending student checkpoint)
│   ├── run_week1_pipeline.py     # End-to-end streaming pipeline runner
│   └── check_train_env.py        # Stage B CUDA, BF16, VRAM, and RAM verification script
├── tests/test_pipeline.py        # Unit tests for validation, preprocessing, and integrity
├── CHECKS.md                     # Independent verification commands and expected results
├── requirements.txt              # Pinned CPU-only data processing dependencies (.venv)
└── requirements-train.txt        # Pinned CUDA training dependencies (.train-venv)
```

## Quickstart (Windows PowerShell)

```powershell
# 1. Create and activate isolated virtual environment (Python 3.12+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned CPU-only data dependencies
pip install -r requirements.txt

# 3. Run verification tests
python -m pytest -v

# 4. Run full streaming inspection and preprocessing pipeline
python -m src.run_week1_pipeline --config configs/week1_config.yaml
```
