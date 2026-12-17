"""Unit and integration tests for Week 1 inspection and preprocessing."""

from __future__ import annotations

import pytest

from src.data_loading import fetch_repo_provenance, iter_records, load_hf_split
from src.data_validation import (
    EXPECTED_SCHEMAS,
    classify_repliqa_answerability,
    detect_text_anomalies,
    validate_schema,
    validate_stream,
)
from src.preprocessing import (
    preprocess_fictionalqa_record,
    preprocess_repliqa_document_record,
    preprocess_repliqa_qa_record,
)
from src.run_week1_pipeline import StreamingParquetWriter
from src.statistics import summarize_lengths
from src.tokenization import TokenizerStatsEstimator


def test_genesis_blocked_from_download_or_substitution() -> None:
    with pytest.raises(ValueError, match="not yet released"):
        fetch_repo_provenance("genesis")
    with pytest.raises(ValueError, match="not yet released"):
        load_hf_split("genesis-knowledge-corpus")


def test_iter_records_small_sample() -> None:
    rows = [{"id": i, "text": f"doc {i}"} for i in range(10)]
    sample = list(iter_records(rows, limit=3))
    assert len(sample) == 3
    assert [r["id"] for r in sample] == [0, 1, 2]


def test_schema_validation() -> None:
    expected = EXPECTED_SCHEMAS[("fictionalqa", "fictions")]
    ok, missing, extra = validate_schema(expected, expected)
    assert ok is True
    assert missing == []
    assert extra == []

    ok2, missing2, extra2 = validate_schema(["event_id", "extra_col"], expected)
    assert ok2 is False
    assert set(missing2) == {"fiction_id", "style", "fiction"}
    assert extra2 == ["extra_col"]


def test_duplicate_missing_and_anomaly_detection() -> None:
    expected = EXPECTED_SCHEMAS[("repliqa", "default")]
    rows = [
        {
            "document_id": "doc1",
            "document_topic": "Tech",
            "document_path": "pdfs/doc1.pdf",
            "document_extracted": "Hello world.\x00 </code>",
            "question_id": "doc1-q1",
            "question": "What happened?",
            "answer": "Nothing.",
            "long_answer": "Nothing happened.",
        },
        {
            "document_id": "doc1",
            "document_topic": "Tech",
            "document_path": "pdfs/doc1.pdf",
            "document_extracted": "Hello world.\x00 </code>",
            "question_id": "doc1-q2",
            "question": "",
            "answer": "The answer is not found in the document.",
            "long_answer": "NA",
        },
        # Intentional exact duplicate record + duplicate question_id
        {
            "document_id": "doc1",
            "document_topic": "Tech",
            "document_path": "pdfs/doc1.pdf",
            "document_extracted": "Hello world.\x00 </code>",
            "question_id": "doc1-q2",
            "question": "",
            "answer": "The answer is not found in the document.",
            "long_answer": "NA",
        },
        # Missing value (None)
        {
            "document_id": "doc2",
            "document_topic": "Science",
            "document_path": "pdfs/doc2.pdf",
            "document_extracted": "<Content Removed as per User Request>",
            "question_id": "doc2-q1",
            "question": None,
            "answer": "Unknown",
            "long_answer": "Unknown",
        },
    ]

    summary = validate_stream(
        rows,
        dataset_name="repliqa",
        config_or_split="repliqa_test",
        expected_columns=expected,
        primary_id_field="question_id",
        parent_id_field="document_id",
        parent_text_field="document_extracted",
        text_fields_to_scan=["document_extracted", "question"],
    )

    assert summary.schema_valid is True
    assert summary.total_records == 4
    assert summary.exact_duplicate_records == 1
    assert summary.duplicate_primary_ids == 1
    assert summary.null_counts["question"] == 1
    assert summary.empty_counts["question"] == 2
    assert summary.expected_repeated_parent_ids["unique_parent_ids"] == 2
    assert summary.parent_text_mismatches == 0
    assert summary.unanswerable_counts["explicit_unanswerable"] == 2
    assert "document_extracted:control_characters" in summary.anomaly_counts
    assert "document_extracted:html_or_xml_tag" in summary.anomaly_counts
    assert "document_extracted:synthetic_placeholder_leak" in summary.anomaly_counts


def test_detect_text_anomalies_and_answerability() -> None:
    assert "unicode_replacement_char" in detect_text_anomalies("bad \ufffd char")
    is_unans, kind = classify_repliqa_answerability("The answer is not found in the document.", "NA")
    assert is_unans is True
    assert kind == "explicit_unanswerable"

    is_unans2, kind2 = classify_repliqa_answerability("42 km", "The distance is 42 km.")
    assert is_unans2 is False
    assert kind2 == "answerable"


def test_preprocessing_preserves_ids_raw_text_and_negations() -> None:
    raw_fict = {
        "event_id": "event_000",
        "fiction_id": "event_000_style_blog_num_000",
        "style": "blog",
        "fiction": "Title   \r\n\r\n\r\nIt is NOT true, don't erase negations!\x00  ",
    }
    pp = preprocess_fictionalqa_record(
        raw_fict,
        config_name="fictions",
        repo_id="jwkirchenbauer/fictionalqa",
        revision="abc123",
        split_name="train",
    )
    assert pp["event_id"] == "event_000"
    assert pp["fiction_id"] == "event_000_style_blog_num_000"
    assert pp["source_config"] == "fictions"
    assert pp["source_split"] == "train"
    assert pp["raw_fiction"] == raw_fict["fiction"]
    assert pp["clean_fiction"] == "Title\n\nIt is NOT true, don't erase negations!"
    assert "NOT" in pp["clean_fiction"]
    assert "don't" in pp["clean_fiction"]
    assert "fiction:control_characters" in pp["quality_flags"]
    assert "strip_non_tab_newline_control_chars" in pp["transforms_applied"]


def test_repliqa_preprocessing_preserves_unanswerable_and_ids() -> None:
    row = {
        "document_id": "abc12345",
        "document_topic": "Local News",
        "document_path": "pdfs/repliqa_0/abc12345.pdf",
        "document_extracted": "Line 1  \n\n\n\nLine 2.",
        "question_id": "abc12345-q1",
        "question": "What is missing?",
        "answer": "The answer is not found in the document.",
        "long_answer": "NA",
    }
    qa = preprocess_repliqa_qa_record(row, "ServiceNow/repliqa", "rev1", "repliqa_0")
    doc = preprocess_repliqa_document_record(row, "ServiceNow/repliqa", "rev1", "repliqa_0")

    assert qa["document_id"] == "abc12345"
    assert qa["question_id"] == "abc12345-q1"
    assert qa["is_unanswerable"] is True
    assert qa["unanswerable_type"] == "explicit_unanswerable"
    assert qa["raw_answer"] == "The answer is not found in the document."

    assert doc["document_id"] == "abc12345"
    assert doc["raw_document_extracted"] == "Line 1  \n\n\n\nLine 2."
    assert doc["clean_document_extracted"] == "Line 1\n\nLine 2."


def test_tokenizer_interface_pending_and_supplied() -> None:
    texts = ["Hello world!", "Neutron Star small LLM."]
    pending = TokenizerStatsEstimator()
    rep_pending = pending.analyze_texts(texts)
    assert rep_pending.status == "pending_student_checkpoint"
    assert rep_pending.total_model_tokens is None
    assert rep_pending.total_whitespace_words == 6

    mock = TokenizerStatsEstimator(encode_fn=lambda s: s.split(), tokenizer_name="mock-ws")
    rep_ready = mock.analyze_texts(texts)
    assert rep_ready.status == "computed_with_approved_tokenizer"
    assert rep_ready.tokenizer_name == "mock-ws"
    assert rep_ready.total_model_tokens == 6
    assert rep_ready.model_tokens_per_doc["min"] == 2


def test_summarize_lengths() -> None:
    stats = summarize_lengths([10, 20, 30, 40, 50])
    assert stats["count"] == 5
    assert stats["min"] == 10
    assert stats["p50_median"] == 30.0
    assert stats["max"] == 50


def test_streaming_parquet_writer_empty_and_nonempty_lists(tmp_path) -> None:
    out_file = tmp_path / "test.parquet"
    writer = StreamingParquetWriter(out_file, batch_size=2)
    writer.add({"id": "1", "quality_flags": [], "transforms_applied": []})
    writer.add({"id": "2", "quality_flags": [], "transforms_applied": []})
    writer.add({"id": "3", "quality_flags": ["html_or_xml_tag"], "transforms_applied": ["unicode_nfc"]})
    total = writer.close()
    assert total == 3
    import pyarrow.parquet as pq
    tbl = pq.read_table(out_file)
    assert tbl.num_rows == 3

