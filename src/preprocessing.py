"""Non-destructive text normalization and canonical dataset preprocessing.

Follows strict data integrity rules:
- Never overwrite original dataset files or paraphrase content.
- Keep original raw text intact alongside cleaned derived fields.
- Preserve all original source IDs, configuration names, and split labels.
- Preserve unanswerable examples and duplicate metadata flags.
- Record every applied transformation for full provenance.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from src.data_validation import classify_repliqa_answerability, detect_text_anomalies


TRANSFORMS_LOG = [
    "unicode_nfc_normalization",
    "normalize_crlf_and_cr_to_lf",
    "strip_non_tab_newline_control_chars",
    "trim_trailing_line_whitespace",
    "collapse_3plus_newlines_to_double_newline",
]

EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Reproducible text normalization options."""

    unicode_form: str = "NFC"
    max_consecutive_newlines: int = 2
    preserve_raw_fields: bool = True


def normalize_text(text: str | None, config: PreprocessingConfig | None = None) -> tuple[str | None, list[str]]:
    """Normalize encoding and whitespace without altering meaning or punctuation.

    Returns:
        Tuple of (cleaned_text, transformations_actually_triggered).
    """
    if text is None:
        return None, []
    cfg = config or PreprocessingConfig()
    applied: list[str] = []

    cleaned = unicodedata.normalize(cfg.unicode_form, text)
    if cleaned != text:
        applied.append("unicode_nfc_normalization")

    if "\r" in cleaned:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        applied.append("normalize_crlf_and_cr_to_lf")

    no_ctrl = "".join(
        ch for ch in cleaned if ord(ch) >= 32 or ch in ("\n", "\t")
    )
    if no_ctrl != cleaned:
        cleaned = no_ctrl
        applied.append("strip_non_tab_newline_control_chars")

    lines = [line.rstrip(" \t") for line in cleaned.split("\n")]
    rejoined = "\n".join(lines)
    if rejoined != cleaned:
        cleaned = rejoined
        applied.append("trim_trailing_line_whitespace")

    collapsed = EXCESS_NEWLINES_RE.sub("\n" * cfg.max_consecutive_newlines, cleaned)
    if collapsed != cleaned:
        cleaned = collapsed
        applied.append("collapse_3plus_newlines_to_double_newline")

    final = cleaned.strip()
    if final != cleaned:
        cleaned = final
        applied.append("strip_outer_whitespace")

    return cleaned, applied


def preprocess_fictionalqa_record(
    row: dict[str, Any],
    config_name: str,
    repo_id: str,
    revision: str,
    split_name: str = "train",
    pp_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Transform a FictionalQA record non-destructively, preserving raw text and IDs."""
    record: dict[str, Any] = {
        "source_repo": repo_id,
        "source_revision": revision,
        "source_config": config_name,
        "source_split": split_name,
    }
    text_fields_by_config: dict[str, list[str]] = {
        "seeds": ["seed"],
        "fictsheets": ["fictsheet", "entities", "events", "locations", "times", "reasons"],
        "fictions": ["fiction"],
        "fict_qa": ["fict", "question", "span_answer", "natural_answer"],
    }
    target_text_fields = text_fields_by_config.get(config_name, [])

    transforms_triggered: list[str] = []
    quality_flags: list[str] = []

    for key, val in row.items():
        if key in target_text_fields:
            record[f"raw_{key}"] = val
            cleaned, applied = normalize_text(val, pp_config)
            record[f"clean_{key}"] = cleaned
            transforms_triggered.extend(applied)
            for flag in detect_text_anomalies(val):
                quality_flags.append(f"{key}:{flag}")
        else:
            record[key] = val

    if config_name == "fict_qa":
        record["is_duplicate_root"] = row.get("duplicate_relationship") is None

    record["quality_flags"] = sorted(set(quality_flags))
    record["transforms_applied"] = sorted(set(transforms_triggered))
    return record


def preprocess_repliqa_qa_record(
    row: dict[str, Any],
    repo_id: str,
    revision: str,
    split_name: str,
    pp_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Transform a RepLiQA QA row without duplicating the full source document text.

    Note: The source document text is stored once per (split, document_id) in the
    separate canonical documents table so downstream pipelines never mistake 5 QA
    rows for 5 independent documents.
    """
    is_unans, unans_type = classify_repliqa_answerability(
        row.get("answer"), row.get("long_answer")
    )
    transforms_triggered: list[str] = []
    quality_flags: list[str] = []

    q_clean, q_app = normalize_text(row.get("question"), pp_config)
    a_clean, a_app = normalize_text(row.get("answer"), pp_config)
    la_clean, la_app = normalize_text(row.get("long_answer"), pp_config)
    transforms_triggered.extend(q_app + a_app + la_app)

    for fname, fval in [
        ("question", row.get("question")),
        ("answer", row.get("answer")),
        ("long_answer", row.get("long_answer")),
    ]:
        for flag in detect_text_anomalies(fval):
            quality_flags.append(f"{fname}:{flag}")

    return {
        "source_repo": repo_id,
        "source_revision": revision,
        "source_config": "default",
        "source_split": split_name,
        "document_id": row["document_id"],
        "document_topic": row["document_topic"],
        "document_path": row["document_path"],
        "question_id": row["question_id"],
        "raw_question": row.get("question"),
        "clean_question": q_clean,
        "raw_answer": row.get("answer"),
        "clean_answer": a_clean,
        "raw_long_answer": row.get("long_answer"),
        "clean_long_answer": la_clean,
        "is_unanswerable": is_unans,
        "unanswerable_type": unans_type,
        "quality_flags": sorted(set(quality_flags)),
        "transforms_applied": sorted(set(transforms_triggered)),
    }


def preprocess_repliqa_document_record(
    row: dict[str, Any],
    repo_id: str,
    revision: str,
    split_name: str,
    pp_config: PreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Create a canonical document-level record for a unique RepLiQA document_id."""
    raw_doc = row.get("document_extracted")
    clean_doc, applied = normalize_text(raw_doc, pp_config)
    quality_flags = [
        f"document_extracted:{flag}" for flag in detect_text_anomalies(raw_doc)
    ]
    return {
        "source_repo": repo_id,
        "source_revision": revision,
        "source_config": "default",
        "source_split": split_name,
        "document_id": row["document_id"],
        "document_topic": row["document_topic"],
        "document_path": row["document_path"],
        "raw_document_extracted": raw_doc,
        "clean_document_extracted": clean_doc,
        "char_length_raw": len(raw_doc or ""),
        "char_length_clean": len(clean_doc or ""),
        "word_count_clean": len((clean_doc or "").split()),
        "quality_flags": sorted(set(quality_flags)),
        "transforms_applied": sorted(set(applied)),
    }
