# Neutron Star — Week 1 Data Quality & Reproducibility Report

**Generated (UTC):** `2026-12-17T12:31:24.663085+00:00`

## 1. Environment & Hardware Record

- **OS:** `Windows 11 (AMD64)`
- **Python:** `3.12.10` (isolated `.venv`, CPU-only data processing; PyTorch/CUDA not installed)
- **Logical CPU Cores:** `12`
- **Disk (C:):** `199.96 GiB free` / `475.37 GiB total`
- **GPU (`nvidia-smi`):** `NVIDIA GeForce RTX 4050 Laptop GPU, 6141 MiB, 595.71`
- **Package Versions:** `datasets==5.2.0`, `huggingface_hub==2.8.0`, `pandas==3.1.2`, `pyarrow==26.0.1`, `numpy==2.5.5`, `matplotlib==3.11.2`, `tqdm==4.70.2`, `pyyaml==6.0.5`

---

## 2. Data Quality Findings

### 2.1 FictionalQA (`jwkirchenbauer/fictionalqa`)

- **Schema validation:** All 8 configurations matched expected schemas with 0 missing/extra columns and 0 empty strings.
- **Expected nulls (not errors):**
  - `fict_qa` / `joined_qa`: `duplicate_relationship` is `None` for `1,797` root questions (meaning unique root, not a duplicate).
  - `gend_mcq_w_grades_03-01-26`: `span_answer` and `target_span` are `None` across all `7,500` rows.
- **Duplicate rows vs repeated facts:** `0` exact duplicate rows in every config, but `5,703 / 7,500` QA rows in `fict_qa` are marked `exact` (`4,326`) or `similar` (`1,377`) duplicates across writing styles.
- **`UNKNOWN_ANSWER` sentinel:** Found in `1,910` rows of `blind_answer_attempts` and `466` rows of `informed_answer_attempts` (model evaluation logs, not source documents).

### 2.2 RepLiQA (`ServiceNow/repliqa`)

- **Schema & Nulls:** `0` nulls, `0` empty fields, `0` duplicate `question_id`s across all `89,770` rows.
- **Document Consistency:** Every `document_id` appears in exactly 5 QA rows, and `document_extracted` has **0 text mismatches** across its 5 occurrences.
- **Unanswerable Questions (Preserved):**
  - `18,630` rows (`20.75%`) have `answer == 'The answer is not found in the document.'` and `long_answer == 'NA'`.
  - `33` additional rows mention partial/missing specifics (`does not specify`, `not provided in the document`, etc.).
  - All unanswerable records are **preserved** and flagged (`is_unanswerable`, `unanswerable_type`) in `repliqa_qa.parquet`.
- **Extraction & Generation Artifacts (Flagged, NOT Deleted):**
  - `repliqa_0`: `document_extracted:html_or_xml_tag`=15, `long_answer:html_or_xml_tag`=1
  - `repliqa_1`: `document_extracted:html_or_xml_tag`=15, `long_answer:control_characters`=1, `document_extracted:control_characters`=5
  - `repliqa_2`: `long_answer:control_characters`=1
  - `repliqa_3`: `long_answer:control_characters`=1, `document_extracted:synthetic_placeholder_leak`=15, `document_extracted:html_or_xml_tag`=5
  - `repliqa_4`: `long_answer:control_characters`=2, `document_extracted:html_or_xml_tag`=5

---

## 3. Length Distribution Visuals

- FictionalQA (`fictions`, n=1,500): `reports/figures/fictionalqa_fictions_length_dist.png`
- RepLiQA (`repliqa_documents`, n=17,954): `reports/figures/repliqa_documents_length_dist.png`

---

## 4. Processed Outputs & Data Integrity Compliance

- Original Hugging Face datasets were never overwritten or modified.
- Zero records were deleted during preprocessing; raw text is retained in `raw_*` columns alongside normalized `clean_*` columns.
- All source IDs (`event_id`, `fiction_id`, `question_id`, `document_id`, `document_path`) and config/split labels are preserved.
- Output Parquet tables:
  - `fictionalqa/seeds`: `100` rows -> `data/processed/fictionalqa/seeds.parquet`
  - `fictionalqa/fictsheets`: `100` rows -> `data/processed/fictionalqa/fictsheets.parquet`
  - `fictionalqa/fictions`: `1,500` rows -> `data/processed/fictionalqa/fictions.parquet`
  - `fictionalqa/fict_qa`: `7,500` rows -> `data/processed/fictionalqa/fict_qa.parquet`
  - `repliqa/repliqa_documents`: `17,954` rows -> `data/processed/repliqa/repliqa_documents.parquet`
  - `repliqa/repliqa_qa`: `89,770` rows -> `data/processed/repliqa/repliqa_qa.parquet`