"""Schema, integrity, duplicate, and anomaly validation for Neutron Star Week 1.

Validates records in a streaming fashion without silently dropping rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable


EXPECTED_SCHEMAS: dict[tuple[str, str], list[str]] = {
    ("fictionalqa", "seeds"): ["event_id", "seed"],
    ("fictionalqa", "fictsheets"): [
        "event_id",
        "fictsheet",
        "entities",
        "events",
        "locations",
        "times",
        "reasons",
    ],
    ("fictionalqa", "fictions"): ["event_id", "fiction_id", "style", "fiction"],
    ("fictionalqa", "fict_qa"): [
        "event_id",
        "fiction_id",
        "question_id",
        "question_num",
        "fict",
        "question",
        "span_answer",
        "natural_answer",
        "duplicate_relationship",
        "duplicate_root",
    ],
    ("fictionalqa", "blind_answer_attempts"): [
        "event_id",
        "fiction_id",
        "question_id",
        "question_num",
        "question",
        "span_answer",
        "natural_answer",
        "context",
        "answer",
        "grade",
        "reasoning",
    ],
    ("fictionalqa", "informed_answer_attempts"): [
        "event_id",
        "fiction_id",
        "question_id",
        "question_num",
        "question",
        "span_answer",
        "natural_answer",
        "context",
        "answer",
        "grade",
        "reasoning",
    ],
    ("fictionalqa", "gend_mcq_w_grades_03-01-26"): [
        "event_id",
        "fiction_id",
        "question_id",
        "span_answer",
        "natural_answer",
        "input",
        "target",
        "target_span",
        "target_idx",
        "topk_choices",
        "blind_grade_avg",
        "informed_grade_avg",
    ],
    ("fictionalqa", "joined_qa"): [
        "event_id",
        "fiction_id",
        "question_id",
        "question_num",
        "fict",
        "question",
        "span_answer",
        "natural_answer",
        "duplicate_relationship",
        "duplicate_root",
        "span_answer_in_fiction",
        "natural_answer_in_fiction",
        "span_answer_in_fictsheet",
        "natural_answer_in_fictsheet",
        "context_blind",
        "answer_blind",
        "grade_blind",
        "reasoning_blind",
        "context_informed",
        "answer_informed",
        "grade_informed",
        "reasoning_informed",
        "style",
        "fiction",
        "fictsheet",
        "entities",
        "events",
        "locations",
        "times",
        "reasons",
    ],
    ("repliqa", "default"): [
        "document_id",
        "document_topic",
        "document_path",
        "document_extracted",
        "question_id",
        "question",
        "answer",
        "long_answer",
    ],
}

HTML_OR_XML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_-]*(?:\s+[^>]*)?/?>")
CODE_FENCE_RE = re.compile(r"```")
PLACEHOLDER_LEAK_RE = re.compile(
    r"<(?:Content Removed|This section has been|Skipped as per)[^>]*>",
    re.IGNORECASE,
)
REPLIQA_EXACT_UNANSWERABLE = "The answer is not found in the document."
REPLIQA_SOFT_UNANSWERABLE_RE = re.compile(
    r"(not provided in the document|not mentioned in the document|does not specify|cannot be determined|insufficient information)",
    re.IGNORECASE,
)


def detect_text_anomalies(text: str | None) -> list[str]:
    """Identify encoding, markup, or placeholder anomalies without altering text."""
    if text is None:
        return ["null_text"]
    flags: list[str] = []
    if text.strip() == "":
        flags.append("empty_or_whitespace")
    if "\ufffd" in text:
        flags.append("unicode_replacement_char")
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in text):
        flags.append("control_characters")
    if PLACEHOLDER_LEAK_RE.search(text):
        flags.append("synthetic_placeholder_leak")
    elif HTML_OR_XML_TAG_RE.search(text):
        flags.append("html_or_xml_tag")
    if CODE_FENCE_RE.search(text):
        flags.append("markdown_code_fence")
    return flags


def classify_repliqa_answerability(answer: str | None, long_answer: str | None) -> tuple[bool, str]:
    """Classify whether a RepLiQA QA row is unanswerable from the document."""
    ans = (answer or "").strip()
    lans = (long_answer or "").strip()
    if ans == REPLIQA_EXACT_UNANSWERABLE and lans.upper() in {"NA", "N/A", ""}:
        return True, "explicit_unanswerable"
    if ans == REPLIQA_EXACT_UNANSWERABLE:
        return True, "explicit_unanswerable_with_long_answer"
    if REPLIQA_SOFT_UNANSWERABLE_RE.search(ans):
        return True, "partial_or_implicit_insufficient_info"
    return False, "answerable"


@dataclass
class ValidationSummary:
    """Aggregated validation results for a single dataset config or split."""

    dataset_name: str
    config_or_split: str
    schema_valid: bool
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    total_records: int = 0
    null_counts: dict[str, int] = field(default_factory=dict)
    empty_counts: dict[str, int] = field(default_factory=dict)
    exact_duplicate_records: int = 0
    duplicate_primary_ids: int = 0
    expected_repeated_parent_ids: dict[str, int] = field(default_factory=dict)
    parent_text_mismatches: int = 0
    anomaly_counts: dict[str, int] = field(default_factory=dict)
    anomaly_samples: list[dict[str, Any]] = field(default_factory=list)
    unanswerable_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation summary to a JSON-safe dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "config_or_split": self.config_or_split,
            "schema_valid": self.schema_valid,
            "missing_columns": self.missing_columns,
            "extra_columns": self.extra_columns,
            "total_records": self.total_records,
            "null_counts": self.null_counts,
            "empty_counts": self.empty_counts,
            "exact_duplicate_records": self.exact_duplicate_records,
            "duplicate_primary_ids": self.duplicate_primary_ids,
            "expected_repeated_parent_ids": self.expected_repeated_parent_ids,
            "parent_text_mismatches": self.parent_text_mismatches,
            "anomaly_counts": self.anomaly_counts,
            "anomaly_samples": self.anomaly_samples,
            "unanswerable_counts": self.unanswerable_counts,
        }


def validate_schema(columns: Iterable[str], expected_columns: list[str]) -> tuple[bool, list[str], list[str]]:
    """Verify actual columns match expected schema without extra surprises."""
    actual = list(columns)
    missing = [c for c in expected_columns if c not in actual]
    extra = [c for c in actual if c not in expected_columns]
    return len(missing) == 0 and len(extra) == 0, missing, extra


def validate_stream(
    records: Iterable[dict[str, Any]],
    dataset_name: str,
    config_or_split: str,
    expected_columns: list[str],
    primary_id_field: str | None = None,
    parent_id_field: str | None = None,
    parent_text_field: str | None = None,
    text_fields_to_scan: list[str] | None = None,
    max_anomaly_samples: int = 10,
) -> ValidationSummary:
    """Validate a stream of records for schema, nulls, duplicates, and anomalies."""
    summary = ValidationSummary(
        dataset_name=dataset_name,
        config_or_split=config_or_split,
        schema_valid=True,
    )
    null_counts: Counter[str] = Counter()
    empty_counts: Counter[str] = Counter()
    anomaly_counts: Counter[str] = Counter()
    unans_counts: Counter[str] = Counter()

    seen_row_hashes: set[str] = set()
    seen_primary_ids: set[str] = set()
    parent_id_counts: Counter[str] = Counter()
    parent_text_hashes: dict[str, str] = {}
    schema_checked = False

    for row in records:
        if not schema_checked:
            valid, missing, extra = validate_schema(row.keys(), expected_columns)
            summary.schema_valid = valid
            summary.missing_columns = missing
            summary.extra_columns = extra
            schema_checked = True

        summary.total_records += 1

        row_digest = hashlib.blake2b(
            json.dumps(row, sort_keys=True, default=str).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        if row_digest in seen_row_hashes:
            summary.exact_duplicate_records += 1
        else:
            seen_row_hashes.add(row_digest)

        for key, val in row.items():
            if val is None:
                null_counts[key] += 1
            elif isinstance(val, str) and val.strip() == "":
                empty_counts[key] += 1

        if primary_id_field and primary_id_field in row and row[primary_id_field] is not None:
            pid = str(row[primary_id_field])
            if pid in seen_primary_ids:
                summary.duplicate_primary_ids += 1
            else:
                seen_primary_ids.add(pid)

        if parent_id_field and parent_id_field in row and row[parent_id_field] is not None:
            par_id = str(row[parent_id_field])
            parent_id_counts[par_id] += 1
            if parent_text_field and parent_text_field in row:
                txt_hash = hashlib.blake2b(
                    str(row[parent_text_field] or "").encode("utf-8"),
                    digest_size=16,
                ).hexdigest()
                if par_id in parent_text_hashes and parent_text_hashes[par_id] != txt_hash:
                    summary.parent_text_mismatches += 1
                else:
                    parent_text_hashes[par_id] = txt_hash

        if dataset_name == "repliqa":
            is_unans, unans_type = classify_repliqa_answerability(
                row.get("answer"), row.get("long_answer")
            )
            unans_counts[unans_type] += 1

        for field_name in text_fields_to_scan or []:
            if field_name in row and isinstance(row[field_name], str):
                flags = detect_text_anomalies(row[field_name])
                for fl in flags:
                    anomaly_counts[f"{field_name}:{fl}"] += 1
                if flags and len(summary.anomaly_samples) < max_anomaly_samples:
                    rid = row.get(primary_id_field or "") or row.get(parent_id_field or "")
                    summary.anomaly_samples.append(
                        {
                            "record_id": rid,
                            "field": field_name,
                            "flags": flags,
                            "preview": row[field_name][:200],
                        }
                    )

    summary.null_counts = dict(null_counts)
    summary.empty_counts = dict(empty_counts)
    summary.anomaly_counts = dict(anomaly_counts)
    summary.unanswerable_counts = dict(unans_counts)
    if parent_id_counts:
        summary.expected_repeated_parent_ids = {
            "unique_parent_ids": len(parent_id_counts),
            "repeated_parent_ids": sum(1 for c in parent_id_counts.values() if c > 1),
            "max_occurrences_per_parent": max(parent_id_counts.values()),
        }
    return summary
