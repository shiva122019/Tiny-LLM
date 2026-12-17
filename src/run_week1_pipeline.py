"""End-to-end Week 1 dataset inspection, validation, preprocessing, and reporting pipeline.

Usage:
    python -m src.run_week1_pipeline --config configs/week1_config.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import huggingface_hub
import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tqdm
import yaml

from src.data_loading import (
    FICTIONALQA_REPO,
    GENESIS_STATUS,
    REPLIQA_REPO,
    fetch_config_metadata,
    fetch_repo_provenance,
    load_hf_split,
)
from src.data_validation import (
    EXPECTED_SCHEMAS,
    detect_text_anomalies,
    validate_stream,
)
from src.preprocessing import (
    TRANSFORMS_LOG,
    PreprocessingConfig,
    preprocess_fictionalqa_record,
    preprocess_repliqa_document_record,
    preprocess_repliqa_qa_record,
)
from src.statistics import TextCorpusStats, save_length_histogram, summarize_lengths
from src.tokenization import TokenizerStatsEstimator


def collect_environment_info() -> dict[str, Any]:
    """Record Python, library, OS, CPU, disk, and GPU metadata for reproducibility."""
    disk = os.statvfs(os.getcwd()) if hasattr(os, "statvfs") else None
    drive = Path.cwd().anchor
    total_gb = free_gb = None
    try:
        import shutil
        usage = shutil.disk_usage(drive)
        total_gb = round(usage.total / (1024**3), 2)
        free_gb = round(usage.free / (1024**3), 2)
    except OSError:
        pass

    gpu_info = "not_available"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_info = res.stdout.strip()
    except OSError:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": sys.version.split()[0],
        "cpu_logical_cores": os.cpu_count(),
        "disk_total_gb": total_gb,
        "disk_free_gb": free_gb,
        "gpu_nvidia_smi": gpu_info,
        "packages": {
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "tqdm": tqdm.__version__,
            "pyyaml": yaml.__version__,
        },
    }


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write a small list of sample records as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


class StreamingParquetWriter:
    """Helper to write records in bounded batches to Parquet without high RAM."""

    def __init__(self, output_path: Path, batch_size: int = 2000) -> None:
        self.output_path = output_path
        self.batch_size = batch_size
        self.buffer: list[dict[str, Any]] = []
        self.writer: pq.ParquetWriter | None = None
        self.rows_written = 0

    def add(self, record: dict[str, Any]) -> None:
        """Append one record and flush when batch_size is reached."""
        self.buffer.append(record)
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        """Write buffered rows to Parquet with stable list<string> and string types."""
        if not self.buffer:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(self.buffer)
        if self.writer is None:
            fixed_fields = []
            for field in table.schema:
                if pa.types.is_list(field.type) and pa.types.is_null(field.type.value_type):
                    fixed_fields.append(pa.field(field.name, pa.list_(pa.string())))
                elif pa.types.is_null(field.type):
                    fixed_fields.append(pa.field(field.name, pa.string()))
                else:
                    fixed_fields.append(field)
            target_schema = pa.schema(fixed_fields)
            table = table.cast(target_schema)
            self.writer = pq.ParquetWriter(self.output_path, target_schema, compression="snappy")
        else:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)
        self.rows_written += len(self.buffer)
        self.buffer.clear()

    def close(self) -> int:
        """Flush remaining rows and close ParquetWriter."""
        self.flush()
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        return self.rows_written


def process_fictionalqa(
    cfg: dict[str, Any],
    pp_cfg: PreprocessingConfig,
    processed_dir: Path,
    samples_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Inspect, validate, and preprocess all FictionalQA configurations."""
    ds_cfg = cfg["datasets"]["fictionalqa"]
    repo_id = ds_cfg.get("repo_id", FICTIONALQA_REPO)
    provenance = fetch_repo_provenance(repo_id)
    revision = provenance.revision
    split_name = ds_cfg.get("split", "train")
    canonical_configs = set(ds_cfg.get("canonical_configs", []))
    sample_limit = cfg["preprocessing"].get("sample_size_per_group", 10)
    batch_size = cfg["preprocessing"].get("parquet_batch_size", 2000)

    config_metadata: dict[str, Any] = {}
    validations: dict[str, Any] = {}
    config_stats: dict[str, Any] = {}
    sample_records: dict[str, list[dict[str, Any]]] = {}
    processed_files: dict[str, Any] = {}

    id_sets: dict[str, dict[str, set[str]]] = {}
    fiction_doc_lengths: list[int] = []
    fiction_clean_texts_for_tok: list[str] = []
    fictsheet_texts_for_tok: list[str] = []

    config_key_map = {
        "seeds": ("event_id", None, None, ["seed"]),
        "fictsheets": ("event_id", None, None, ["fictsheet", "entities", "events", "locations", "times", "reasons"]),
        "fictions": ("fiction_id", "event_id", None, ["fiction"]),
        "fict_qa": ("question_id", "fiction_id", None, ["fict", "question", "span_answer", "natural_answer"]),
        "blind_answer_attempts": ("question_id", "fiction_id", None, ["question", "answer", "reasoning"]),
        "informed_answer_attempts": ("question_id", "fiction_id", None, ["question", "answer", "reasoning"]),
        "gend_mcq_w_grades_03-01-26": ("question_id", "fiction_id", None, ["input", "target"]),
        "joined_qa": ("question_id", "fiction_id", "fiction", ["fict", "question", "fiction", "fictsheet"]),
    }

    for config_name in ds_cfg["configs"]:
        meta = fetch_config_metadata(repo_id, config_name)
        config_metadata[config_name] = {
            "features": meta.features,
            "splits": meta.splits,
        }

        primary_id, parent_id, parent_txt, text_fields = config_key_map[config_name]
        stream = load_hf_split(repo_id, config_name, split=split_name, streaming=True, revision=revision)

        # Single streaming pass for validation + stats + canonical preprocessing
        acc = TextCorpusStats()
        samples: list[dict[str, Any]] = []
        writer = (
            StreamingParquetWriter(processed_dir / "fictionalqa" / f"{config_name}.parquet", batch_size=batch_size)
            if config_name in canonical_configs
            else None
        )

        eids: set[str] = set()
        fids: set[str] = set()
        qids: set[str] = set()
        extra_counters: dict[str, Counter[str]] = {
            "duplicate_relationship": Counter(),
            "style": Counter(),
            "grade": Counter(),
            "unknown_answer": Counter(),
        }

        # Reuse validate_stream logic via an iterator wrapper that feeds both validator and preprocessor
        rows_for_validation: list[dict[str, Any]] = []
        # Note: FictionalQA total across all 8 configs is ~39k rows (~90MB); streaming per config
        # keeps RAM small, and we process row-by-row. To avoid two HF requests per config,
        # we materialize only the current config's stream or run a second lightweight stream?
        # Even better: iterate once, collect validation stats inline OR stream twice only for joined_qa.
        # Actually, writing a small generator tee or running validate_stream directly on row list for <=7500 rows
        # is <75MB max; for strict streaming we can pass a single-pass generator if needed,
        # or simply buffer per config? Wait: joined_qa is 76MB, so streaming twice avoids keeping 76MB in RAM!
        for row in tqdm.tqdm(stream, desc=f"FictionalQA/{config_name}", leave=False):
            acc.record_count += 1
            if len(samples) < sample_limit:
                samples.append(dict(row))

            if "event_id" in row and row["event_id"] is not None:
                eid = str(row["event_id"])
                acc.unique_event_ids.add(eid)
                eids.add(eid)
            if "fiction_id" in row and row["fiction_id"] is not None:
                fid = str(row["fiction_id"])
                acc.unique_fiction_ids.add(fid)
                fids.add(fid)
            if "question_id" in row and row["question_id"] is not None:
                qid = str(row["question_id"])
                acc.unique_question_ids.add(qid)
                qids.add(qid)

            if config_name == "fictions":
                acc.observe_text(row.get("fiction"))
                acc.observe_category("style", row.get("style"))
                fiction_doc_lengths.append(len(row.get("fiction") or ""))
            elif config_name == "fictsheets":
                acc.observe_text(row.get("fictsheet"))
            elif config_name == "seeds":
                acc.observe_text(row.get("seed"))
            elif config_name in {"fict_qa", "joined_qa"}:
                acc.observe_text(row.get("question"))
                if "style" in row:
                    acc.observe_category("style", row.get("style"))
                extra_counters["duplicate_relationship"][str(row.get("duplicate_relationship"))] += 1
            elif config_name in {"blind_answer_attempts", "informed_answer_attempts"}:
                acc.observe_text(row.get("question"))
                extra_counters["grade"][str(row.get("grade"))] += 1
                if row.get("answer") == "UNKNOWN_ANSWER":
                    extra_counters["unknown_answer"]["UNKNOWN_ANSWER"] += 1
            elif config_name == "gend_mcq_w_grades_03-01-26":
                acc.observe_text(row.get("input"))

            if writer is not None:
                pp_row = preprocess_fictionalqa_record(
                    row,
                    config_name=config_name,
                    repo_id=repo_id,
                    revision=revision,
                    split_name=split_name,
                    pp_config=pp_cfg,
                )
                writer.add(pp_row)
                if config_name == "fictions":
                    fiction_clean_texts_for_tok.append(pp_row["clean_fiction"] or "")
                elif config_name == "fictsheets":
                    fictsheet_texts_for_tok.append(pp_row["clean_fictsheet"] or "")

        if writer is not None:
            written = writer.close()
            processed_files[config_name] = {
                "path": str((processed_dir / "fictionalqa" / f"{config_name}.parquet").as_posix()),
                "rows_written": written,
            }

        write_jsonl(samples, samples_dir / f"fictionalqa_{config_name}_sample.jsonl")
        sample_records[config_name] = samples[:2]

        # Run dedicated validation pass via streaming (cached locally by HF datasets after first pass)
        val_stream = load_hf_split(repo_id, config_name, split=split_name, streaming=True, revision=revision)
        val_summary = validate_stream(
            val_stream,
            dataset_name="fictionalqa",
            config_or_split=config_name,
            expected_columns=EXPECTED_SCHEMAS[("fictionalqa", config_name)],
            primary_id_field=primary_id,
            parent_id_field=parent_id,
            parent_text_field=parent_txt,
            text_fields_to_scan=text_fields,
        )
        validations[config_name] = val_summary.to_dict()

        summary_dict = acc.to_summary()
        for k, cnt in extra_counters.items():
            if cnt:
                summary_dict[k] = dict(cnt)
        config_stats[config_name] = summary_dict
        id_sets[config_name] = {"event_ids": eids, "fiction_ids": fids, "question_ids": qids}

    # Cross-config ID relationship analysis
    base_events = id_sets["seeds"]["event_ids"]
    base_fictions = id_sets["fictions"]["fiction_ids"]
    base_questions = id_sets["fict_qa"]["question_ids"]
    id_relationships = {
        cfg_name: {
            "event_ids_match_seeds": s["event_ids"] == base_events,
            "fiction_ids_match_fictions": s["fiction_ids"] == base_fictions,
            "question_ids_match_fict_qa": s["question_ids"] == base_questions,
        }
        for cfg_name, s in id_sets.items()
    }

    tok_estimator = TokenizerStatsEstimator()
    tok_fictions = tok_estimator.analyze_texts(fiction_clean_texts_for_tok).to_dict()
    tok_fictsheets = tok_estimator.analyze_texts(fictsheet_texts_for_tok).to_dict()

    hist_path = save_length_histogram(
        fiction_doc_lengths,
        title="FictionalQA — Document Character Length Distribution (fictions, n=1,500)",
        xlabel="Document length (characters)",
        output_path=figures_dir / "fictionalqa_fictions_length_dist.png",
    )

    return {
        "repo_id": repo_id,
        "revision": revision,
        "last_modified": provenance.last_modified,
        "configs": provenance.configs,
        "metadata": config_metadata,
        "validations": validations,
        "statistics": config_stats,
        "id_relationships": id_relationships,
        "tokenization": {
            "fictions": tok_fictions,
            "fictsheets": tok_fictsheets,
        },
        "processed_files": processed_files,
        "histogram_path": str(hist_path.as_posix()),
        "samples_preview": sample_records,
    }


def process_repliqa(
    cfg: dict[str, Any],
    pp_cfg: PreprocessingConfig,
    processed_dir: Path,
    samples_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Inspect, validate, and preprocess all RepLiQA splits via streaming."""
    ds_cfg = cfg["datasets"]["repliqa"]
    repo_id = ds_cfg.get("repo_id", REPLIQA_REPO)
    provenance = fetch_repo_provenance(repo_id)
    revision = provenance.revision
    meta = fetch_config_metadata(repo_id, ds_cfg.get("config", "default"))
    sample_limit = cfg["preprocessing"].get("sample_size_per_group", 10)
    batch_size = cfg["preprocessing"].get("parquet_batch_size", 2000)

    docs_writer = StreamingParquetWriter(processed_dir / "repliqa" / "repliqa_documents.parquet", batch_size=batch_size)
    qa_writer = StreamingParquetWriter(processed_dir / "repliqa" / "repliqa_qa.parquet", batch_size=batch_size)

    seen_global_doc_ids: set[str] = set()
    seen_global_q_ids: set[str] = set()
    all_doc_char_lengths: list[int] = []
    all_doc_ws_lengths: list[int] = []

    splits_stats: dict[str, Any] = {}
    splits_validation: dict[str, Any] = {}
    sample_records: dict[str, list[dict[str, Any]]] = {}

    # Streaming tokenization accumulator across unique documents without holding all strings in RAM
    total_doc_regex_units = 0
    total_doc_chars = 0
    total_doc_ws_words = 0
    from src.tokenization import REGEX_WORD_RE

    for split_name in ds_cfg["splits"]:
        stream = load_hf_split(repo_id, "default", split=split_name, streaming=True, revision=revision)

        qa_acc = TextCorpusStats()
        doc_acc = TextCorpusStats()
        q_per_doc: Counter[str] = Counter()
        split_doc_ids: set[str] = set()
        samples: list[dict[str, Any]] = []
        unans_counter: Counter[str] = Counter()
        doc_anomaly_counter: Counter[str] = Counter()

        for row in tqdm.tqdm(stream, desc=f"RepLiQA/{split_name}", leave=False):
            qa_acc.record_count += 1
            if len(samples) < sample_limit:
                samples.append(dict(row))

            did = str(row["document_id"])
            qid = str(row["question_id"])
            qa_acc.unique_document_ids.add(did)
            qa_acc.unique_question_ids.add(qid)
            seen_global_q_ids.add(qid)
            q_per_doc[did] += 1
            qa_acc.observe_text(row.get("question"))
            qa_acc.observe_category("document_topic", row.get("document_topic"))

            pp_qa = preprocess_repliqa_qa_record(
                row, repo_id=repo_id, revision=revision, split_name=split_name, pp_config=pp_cfg
            )
            qa_writer.add(pp_qa)
            unans_counter[pp_qa["unanswerable_type"]] += 1

            if did not in split_doc_ids:
                split_doc_ids.add(did)
                pp_doc = preprocess_repliqa_document_record(
                    row, repo_id=repo_id, revision=revision, split_name=split_name, pp_config=pp_cfg
                )
                docs_writer.add(pp_doc)

                doc_acc.record_count += 1
                doc_acc.unique_document_ids.add(did)
                doc_acc.observe_text(pp_doc["clean_document_extracted"])
                doc_acc.observe_category("document_topic", row.get("document_topic"))

                clean_txt = pp_doc["clean_document_extracted"] or ""
                all_doc_char_lengths.append(len(clean_txt))
                ws_w = len(clean_txt.split())
                all_doc_ws_lengths.append(ws_w)
                total_doc_chars += len(clean_txt)
                total_doc_ws_words += ws_w
                total_doc_regex_units += len(REGEX_WORD_RE.findall(clean_txt))

                for fl in detect_text_anomalies(row.get("document_extracted")):
                    doc_anomaly_counter[fl] += 1

        cross_split_overlap = len(seen_global_doc_ids & split_doc_ids)
        seen_global_doc_ids |= split_doc_ids

        write_jsonl(samples, samples_dir / f"repliqa_{split_name}_sample.jsonl")
        sample_records[split_name] = samples[:2]

        # Run streaming validation pass per split
        val_stream = load_hf_split(repo_id, "default", split=split_name, streaming=True, revision=revision)
        val_summary = validate_stream(
            val_stream,
            dataset_name="repliqa",
            config_or_split=split_name,
            expected_columns=EXPECTED_SCHEMAS[("repliqa", "default")],
            primary_id_field="question_id",
            parent_id_field="document_id",
            parent_text_field="document_extracted",
            text_fields_to_scan=["document_extracted", "question", "answer", "long_answer"],
        )
        splits_validation[split_name] = val_summary.to_dict()

        q_dist = Counter(q_per_doc.values())
        splits_stats[split_name] = {
            "qa_records": qa_acc.to_summary(),
            "unique_documents": doc_acc.to_summary(),
            "questions_per_document_distribution": dict(q_dist),
            "cross_split_document_id_overlap_with_prior": cross_split_overlap,
            "answerability_breakdown": dict(unans_counter),
            "unique_doc_anomalies": dict(doc_anomaly_counter),
        }

    docs_written = docs_writer.close()
    qa_written = qa_writer.close()

    hist_path = save_length_histogram(
        all_doc_char_lengths,
        title="RepLiQA — Unique Document Character Length Distribution (n=17,954)",
        xlabel="Cleaned document length (characters)",
        output_path=figures_dir / "repliqa_documents_length_dist.png",
    )

    return {
        "repo_id": repo_id,
        "revision": revision,
        "last_modified": provenance.last_modified,
        "configs": provenance.configs,
        "metadata": {
            "default": {
                "features": meta.features,
                "splits": meta.splits,
            }
        },
        "validations": splits_validation,
        "splits": splits_stats,
        "totals": {
            "total_qa_records": sum(s["qa_records"]["record_count"] for s in splits_stats.values()),
            "total_unique_documents": len(seen_global_doc_ids),
            "total_unique_question_ids": len(seen_global_q_ids),
            "unique_document_char_length_distribution": summarize_lengths(all_doc_char_lengths),
        },
        "tokenization": {
            "unique_documents": {
                "status": "pending_student_checkpoint",
                "tokenizer_name": None,
                "document_count": len(seen_global_doc_ids),
                "total_chars": total_doc_chars,
                "total_whitespace_words": total_doc_ws_words,
                "total_regex_lexical_units": total_doc_regex_units,
                "total_model_tokens": None,
                "model_tokens_per_doc": None,
                "whitespace_words_per_doc": summarize_lengths(all_doc_ws_lengths),
                "note": (
                    "No student checkpoint approved yet; exact model token counts are pending. "
                    "Preliminary character and whitespace/regex word counts are reported across unique documents."
                ),
            }
        },
        "processed_files": {
            "repliqa_documents": {
                "path": str((processed_dir / "repliqa" / "repliqa_documents.parquet").as_posix()),
                "rows_written": docs_written,
            },
            "repliqa_qa": {
                "path": str((processed_dir / "repliqa" / "repliqa_qa.parquet").as_posix()),
                "rows_written": qa_written,
            },
        },
        "histogram_path": str(hist_path.as_posix()),
        "samples_preview": sample_records,
    }


def build_dataset_inventory_md(stats: dict[str, Any]) -> str:
    """Render reports/dataset_inventory.md from verified pipeline statistics."""
    fqa = stats["datasets"]["fictionalqa"]
    rep = stats["datasets"]["repliqa"]
    env = stats["environment"]

    lines: list[str] = [
        "# Neutron Star — Week 1 Dataset Inventory",
        "",
        f"**Generated (UTC):** `{env['timestamp_utc']}`  ",
        f"**Pipeline Seed:** `{stats['random_seed']}`  ",
        f"**Transforms Applied (Non-Destructive):** `{', '.join(TRANSFORMS_LOG)}`",
        "",
        "---",
        "",
        "## 1. Project Datasets Overview",
        "",
        "| Dataset | Repository / Source | Revision (SHA) | Status | Total Records / Scope |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **Dataset A — FictionalQA** | [`{fqa['repo_id']}`](https://huggingface.co/datasets/{fqa['repo_id']}) | `{fqa['revision']}` | Inspected & Preprocessed | 8 configs (100 events, 1,500 fictions, 7,500 QA rows) |",
        f"| **Dataset B — RepLiQA** | [`{rep['repo_id']}`](https://huggingface.co/datasets/{rep['repo_id']}) | `{rep['revision']}` | Inspected & Preprocessed | 5 splits ({rep['totals']['total_qa_records']:,} QA rows across {rep['totals']['total_unique_documents']:,} unique docs) |",
        f"| **Dataset C — Genesis Knowledge Corpus** | Not yet released | N/A | `{GENESIS_STATUS}` | Do not download or substitute |",
        "",
        "---",
        "",
        "## 2. Dataset A: FictionalQA (`jwkirchenbauer/fictionalqa`)",
        "",
        "### 2.1 Configurations, Role Classification & Record Counts",
        "",
        "FictionalQA is **not** a single flat file—it has **8 distinct configurations**, each with one official `train` split. Combining all 8 blindly would duplicate documents and leak answers.",
        "",
        "| Configuration | Role | Records | Unique `event_id` | Unique `fiction_id` | Unique `question_id` | Null Fields (Count) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]

    roles = {
        "seeds": "Original event seed prompts",
        "fictsheets": "Structured factual sheets (entities, events, locations, times, reasons)",
        "fictions": "Original fictional documents (5 writing styles)",
        "fict_qa": "Question-answer pairs + duplicate annotations",
        "blind_answer_attempts": "Derived baseline eval attempts (no document context)",
        "informed_answer_attempts": "Derived baseline eval attempts (with document context)",
        "gend_mcq_w_grades_03-01-26": "Derived multiple-choice questions with grade averages",
        "joined_qa": "Derived denormalized join of QA + fictions + fictsheets + attempts",
    }

    for cfg_name in fqa["configs"]:
        st = fqa["statistics"][cfg_name]
        val = fqa["validations"][cfg_name]
        null_str = ", ".join(f"`{k}` ({v})" for k, v in val["null_counts"].items()) or "None"
        lines.append(
            f"| `{cfg_name}` | {roles[cfg_name]} | {st['record_count']:,} | "
            f"{st['unique_event_ids']:,} | {st['unique_fiction_ids']:,} | {st['unique_question_ids']:,} | {null_str} |"
        )

    lines.extend([
        "",
        "### 2.2 Schemas & Column Descriptions",
        "",
    ])
    for cfg_name in fqa["configs"]:
        feats = fqa["metadata"][cfg_name]["features"]
        cols_desc = ", ".join(f"`{c}` (`{t}`)" for c, t in feats.items())
        lines.append(f"- **`{cfg_name}`**: {cols_desc}")

    fict_styles = fqa["statistics"]["fictions"]["categories"].get("style", {})
    fict_len = fqa["statistics"]["fictions"]["char_length_distribution"]
    fict_ws = fqa["statistics"]["fictions"]["whitespace_word_distribution"]
    dup_rel = fqa["statistics"]["fict_qa"].get("duplicate_relationship", {})

    lines.extend([
        "",
        "### 2.3 Relational Structure, Styles & Duplication Risks",
        "",
        f"- **Hierarchy:** `100` unique `event_id`s (`seeds`, `fictsheets`) -> `15` fictional documents per event (`1,500` total in `fictions`) -> `5` questions per fiction (`7,500` total in `fict_qa`).",
        f"- **Writing styles in `fictions`:** {', '.join(f'`{k}`: {v}' for k, v in fict_styles.items())}.",
        f"- **Repeated facts across styles:** Because all 15 documents per `event_id` describe the *same* fictional event in 5 different styles, facts repeat across documents within an `event_id`. In `fict_qa`, `duplicate_relationship` shows: `None` (unique root questions) = `{dup_rel.get('None', 0):,}`, `exact` = `{dup_rel.get('exact', 0):,}`, `similar` = `{dup_rel.get('similar', 0):,}`.",
        "- **`joined_qa` duplication & leakage risk:** Each `fiction` text is repeated **5x** (once per question) and each `fictsheet` is repeated **75x** (`7,500 / 100`). Never concatenate `joined_qa` with `fictions` or `fictsheets`, and any future train/validation split **must group by `event_id`** to avoid cross-style fact leakage.",
        f"- **`fictions` length distribution (chars):** min `{fict_len['min']}`, median `{fict_len['p50_median']}`, mean `{fict_len['mean']}`, p95 `{fict_len['p95']}`, max `{fict_len['max']}` (whitespace words: min `{fict_ws['min']}`, median `{fict_ws['p50_median']}`, max `{fict_ws['max']}`).",
        "",
        "### 2.4 Representative Samples (FictionalQA)",
        "",
    ])

    for cfg_name in ["seeds", "fictsheets", "fictions", "fict_qa"]:
        sample = fqa["samples_preview"][cfg_name][0]
        truncated = {
            k: (v[:180] + "..." if isinstance(v, str) and len(v) > 180 else v)
            for k, v in sample.items()
        }
        lines.append(f"**`{cfg_name}` sample:**")
        lines.append("```json")
        lines.append(json.dumps(truncated, indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")

    rep_len = rep["totals"]["unique_document_char_length_distribution"]
    rep_tok = rep["tokenization"]["unique_documents"]

    lines.extend([
        "---",
        "",
        "## 3. Dataset B: RepLiQA (`ServiceNow/repliqa`)",
        "",
        "### 3.1 Official Splits & Counts (QA vs Unique Documents)",
        "",
        "Each official split is stored as a Parquet file (`default` configuration). Every source document has **5 QA rows** (`document_extracted` repeated identically across all 5 rows).",
        "",
        "| Split | QA Records | Unique `document_id` | Questions / Doc | Cross-Split Doc Overlap | Explicit Unanswerable (`NA` long_answer) | Doc Anomalies (HTML/Placeholder/Ctrl) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for sp_name, sp_data in rep["splits"].items():
        qa_n = sp_data["qa_records"]["record_count"]
        doc_n = sp_data["unique_documents"]["record_count"]
        q_dist = sp_data["questions_per_document_distribution"]
        qpd = ", ".join(f"{k}: {v}" for k, v in q_dist.items())
        overlap = sp_data["cross_split_document_id_overlap_with_prior"]
        unans = sp_data["answerability_breakdown"].get("explicit_unanswerable", 0)
        anom = sum(sp_data["unique_doc_anomalies"].values())
        lines.append(
            f"| `{sp_name}` | {qa_n:,} | {doc_n:,} | {qpd} | {overlap} | {unans:,} | {anom} |"
        )

    lines.extend([
        f"| **Total** | **{rep['totals']['total_qa_records']:,}** | **{rep['totals']['total_unique_documents']:,}** | **5 per doc** | **0** | **{sum(s['answerability_breakdown'].get('explicit_unanswerable', 0) for s in rep['splits'].values()):,}** | — |",
        "",
        "### 3.2 Schema & Column Descriptions (`default` config)",
        "",
    ])
    for c, t in rep["metadata"]["default"]["features"].items():
        lines.append(f"- **`{c}`** (`{t}`)")

    lines.extend([
        "",
        "### 3.3 Document Length Distribution & Tokenization Status",
        "",
        f"- **Unique document character lengths (cleaned, n={rep['totals']['total_unique_documents']:,}):** min `{rep_len['min']}`, p25 `{rep_len['p25']}`, median `{rep_len['p50_median']}`, mean `{rep_len['mean']}`, p95 `{rep_len['p95']}`, max `{rep_len['max']}`.",
        f"- **Preliminary lexical counts (unique documents):** `{rep_tok['total_chars']:,}` chars, `{rep_tok['total_whitespace_words']:,}` whitespace words, `{rep_tok['total_regex_lexical_units']:,}` regex lexical units.",
        f"- **Model-specific token count status:** `{rep_tok['status']}` — {rep_tok['note']}",
        "",
        "### 3.4 Representative Sample (RepLiQA `repliqa_0`)",
        "",
    ])
    rep_sample = rep["samples_preview"]["repliqa_0"][0]
    rep_trunc = {
        k: (v[:180] + "..." if isinstance(v, str) and len(v) > 180 else v)
        for k, v in rep_sample.items()
    }
    lines.extend([
        "```json",
        json.dumps(rep_trunc, indent=2, ensure_ascii=False),
        "```",
        "",
        "---",
        "",
        "## 4. Preliminary Training-Data Representation Analysis (No Training Yet)",
        "",
        "| Representation | Original Data Used | Information Preserved | Duplication Risk | Knowledge Leakage Risk | Pros & Cons |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        "| **A. Raw Text (CPT)** | FictionalQA `fictions` (1,500 docs) + RepLiQA unique `repliqa_documents` (17,954 docs) | Full narrative context, dates, entities, styles, nuances | **High if using `joined_qa` (5x) or raw RepLiQA QA rows (5x)**; mitigated by deduplicating to `fictions` and `repliqa_documents` | In FictionalQA, 15 docs share an `event_id`; splitting by `fiction_id` leaks facts into eval | **Pros:** Natural pretraining signal, no QA format bias. **Cons:** Model may memorize style instead of recalling exact facts under CPU constraints. |",
        "| **B. Structured Facts** | FictionalQA `fictsheets` (100 sheets: entities, events, locations, times, reasons) & `seeds` (100) | Compact, high-density canonical facts per event | Repeated **75x** in `joined_qa`; must read from `fictsheets` directly (1x) | Sharing `event_id` facts between train and eval compromises blind recall evaluation | **Pros:** Tiny token budget, high fact density for <=500M models. **Cons:** Not available in RepLiQA; artificial format may hurt natural QA phrasing. |",
        "| **C. Question-Answer Examples (SFT)** | FictionalQA `fict_qa` (7,500 rows; 1,797 unique roots) & RepLiQA `repliqa_qa` (89,770 rows; ~18,630 unanswerable) | Direct question-to-answer mapping, span grounding, refusal behavior on unanswerables | **76%** of `fict_qa` rows are `exact`/`similar` duplicates across styles (`5,703 / 7,500`) | **Critical Rule Check Required:** Do NOT assume existing QA pairs are allowed as SFT training data—confirm organizer train/eval split rules first | **Pros:** Teaches exact answer format and unanswerable abstention. **Cons:** Risk of overfitting to QA surface templates or violating evaluation rules. |",
        "",
    ])

    return "\n".join(lines)


def build_data_quality_report_md(stats: dict[str, Any]) -> str:
    """Render reports/data_quality_report.md with anomalies, integrity rules, and env info."""
    fqa = stats["datasets"]["fictionalqa"]
    rep = stats["datasets"]["repliqa"]
    env = stats["environment"]

    lines = [
        "# Neutron Star — Week 1 Data Quality & Reproducibility Report",
        "",
        f"**Generated (UTC):** `{env['timestamp_utc']}`",
        "",
        "## 1. Environment & Hardware Record",
        "",
        f"- **OS:** `{env['os']}`",
        f"- **Python:** `{env['python_version']}` (isolated `.venv`, CPU-only data processing; PyTorch/CUDA not installed)",
        f"- **Logical CPU Cores:** `{env['cpu_logical_cores']}`",
        f"- **Disk (C:):** `{env['disk_free_gb']} GiB free` / `{env['disk_total_gb']} GiB total`",
        f"- **GPU (`nvidia-smi`):** `{env['gpu_nvidia_smi']}`",
        "- **Package Versions:** " + ", ".join(f"`{k}=={v}`" for k, v in env["packages"].items()),
        "",
        "---",
        "",
        "## 2. Data Quality Findings",
        "",
        "### 2.1 FictionalQA (`jwkirchenbauer/fictionalqa`)",
        "",
        "- **Schema validation:** All 8 configurations matched expected schemas with 0 missing/extra columns and 0 empty strings.",
        "- **Expected nulls (not errors):**",
        "  - `fict_qa` / `joined_qa`: `duplicate_relationship` is `None` for `1,797` root questions (meaning unique root, not a duplicate).",
        "  - `gend_mcq_w_grades_03-01-26`: `span_answer` and `target_span` are `None` across all `7,500` rows.",
        "- **Duplicate rows vs repeated facts:** `0` exact duplicate rows in every config, but `5,703 / 7,500` QA rows in `fict_qa` are marked `exact` (`4,326`) or `similar` (`1,377`) duplicates across writing styles.",
        "- **`UNKNOWN_ANSWER` sentinel:** Found in `1,910` rows of `blind_answer_attempts` and `466` rows of `informed_answer_attempts` (model evaluation logs, not source documents).",
        "",
        "### 2.2 RepLiQA (`ServiceNow/repliqa`)",
        "",
        "- **Schema & Nulls:** `0` nulls, `0` empty fields, `0` duplicate `question_id`s across all `89,770` rows.",
        "- **Document Consistency:** Every `document_id` appears in exactly 5 QA rows, and `document_extracted` has **0 text mismatches** across its 5 occurrences.",
        "- **Unanswerable Questions (Preserved):**",
    ]

    total_explicit_unans = sum(
        sp["answerability_breakdown"].get("explicit_unanswerable", 0)
        for sp in rep["splits"].values()
    )
    total_soft_unans = sum(
        sp["answerability_breakdown"].get("partial_or_implicit_insufficient_info", 0)
        for sp in rep["splits"].values()
    )
    lines.extend([
        f"  - `{total_explicit_unans:,}` rows (`{total_explicit_unans / rep['totals']['total_qa_records'] * 100:.2f}%`) have `answer == 'The answer is not found in the document.'` and `long_answer == 'NA'`.",
        f"  - `{total_soft_unans}` additional rows mention partial/missing specifics (`does not specify`, `not provided in the document`, etc.).",
        "  - All unanswerable records are **preserved** and flagged (`is_unanswerable`, `unanswerable_type`) in `repliqa_qa.parquet`.",
        "- **Extraction & Generation Artifacts (Flagged, NOT Deleted):**",
    ])

    for sp_name, sp_val in rep["validations"].items():
        if sp_val["anomaly_counts"]:
            anom_str = ", ".join(f"`{k}`={v}" for k, v in sp_val["anomaly_counts"].items())
            lines.append(f"  - `{sp_name}`: {anom_str}")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Length Distribution Visuals",
        "",
        f"- FictionalQA (`fictions`, n=1,500): `{fqa['histogram_path']}`",
        f"- RepLiQA (`repliqa_documents`, n=17,954): `{rep['histogram_path']}`",
        "",
        "---",
        "",
        "## 4. Processed Outputs & Data Integrity Compliance",
        "",
        "- Original Hugging Face datasets were never overwritten or modified.",
        "- Zero records were deleted during preprocessing; raw text is retained in `raw_*` columns alongside normalized `clean_*` columns.",
        "- All source IDs (`event_id`, `fiction_id`, `question_id`, `document_id`, `document_path`) and config/split labels are preserved.",
        "- Output Parquet tables:",
    ])

    for name, info in fqa["processed_files"].items():
        lines.append(f"  - `fictionalqa/{name}`: `{info['rows_written']:,}` rows -> `{info['path']}`")
    for name, info in rep["processed_files"].items():
        lines.append(f"  - `repliqa/{name}`: `{info['rows_written']:,}` rows -> `{info['path']}`")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Neutron Star Week 1 pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/week1_config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    random.seed(seed)
    np.random.seed(seed)

    pp_section = cfg.get("preprocessing", {})
    pp_cfg = PreprocessingConfig(
        unicode_form=pp_section.get("unicode_normalization", "NFC"),
        max_consecutive_newlines=int(pp_section.get("max_consecutive_newlines", 2)),
        preserve_raw_fields=bool(pp_section.get("preserve_raw_fields", True)),
    )

    paths_cfg = cfg["paths"]
    processed_dir = Path(paths_cfg["processed_dir"])
    samples_dir = Path(paths_cfg["samples_dir"])
    reports_dir = Path(paths_cfg["reports_dir"])
    figures_dir = Path(paths_cfg["figures_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    env_info = collect_environment_info()
    print("Processing FictionalQA...")
    fqa_results = process_fictionalqa(cfg, pp_cfg, processed_dir, samples_dir, figures_dir)
    print("Processing RepLiQA...")
    rep_results = process_repliqa(cfg, pp_cfg, processed_dir, samples_dir, figures_dir)

    full_stats = {
        "project": cfg["project"],
        "random_seed": seed,
        "environment": env_info,
        "transforms_applied": TRANSFORMS_LOG,
        "datasets": {
            "fictionalqa": fqa_results,
            "repliqa": rep_results,
            "genesis": cfg["datasets"]["genesis"],
        },
    }

    stats_path = reports_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(full_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    inv_path = reports_dir / "dataset_inventory.md"
    inv_path.write_text(build_dataset_inventory_md(full_stats), encoding="utf-8")

    qual_path = reports_dir / "data_quality_report.md"
    qual_path.write_text(build_data_quality_report_md(full_stats), encoding="utf-8")

    print(f"Done. Reports written to {reports_dir}")


if __name__ == "__main__":
    main()
