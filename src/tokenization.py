"""Reusable tokenizer statistics interface for Neutron Star.

Per Week 1 project constraints, no student model checkpoint has been approved yet.
Do NOT substitute an unrelated tokenizer and report its counts as final results.
When no tokenizer is supplied, this module explicitly marks model-tokenizer counts
as pending and provides preliminary character and whitespace/regex word counts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from src.statistics import summarize_lengths


REGEX_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass
class TokenizationReport:
    """Tokenization and preliminary lexical statistics summary."""

    status: str
    tokenizer_name: str | None
    document_count: int
    total_chars: int
    total_whitespace_words: int
    total_regex_lexical_units: int
    total_model_tokens: int | None
    model_tokens_per_doc: dict[str, Any] | None
    whitespace_words_per_doc: dict[str, Any]
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to dictionary."""
        return {
            "status": self.status,
            "tokenizer_name": self.tokenizer_name,
            "document_count": self.document_count,
            "total_chars": self.total_chars,
            "total_whitespace_words": self.total_whitespace_words,
            "total_regex_lexical_units": self.total_regex_lexical_units,
            "total_model_tokens": self.total_model_tokens,
            "model_tokens_per_doc": self.model_tokens_per_doc,
            "whitespace_words_per_doc": self.whitespace_words_per_doc,
            "note": self.note,
        }


class TokenizerStatsEstimator:
    """Reusable interface for computing corpus token statistics.

    Args:
        encode_fn: Optional callable taking a string and returning token IDs
            (e.g., ``tokenizer.encode`` from an approved Hugging Face checkpoint).
        tokenizer_name: Human-readable identifier or checkpoint path of the
            approved student tokenizer. Leave ``None`` until approved.
    """

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]] | None = None,
        tokenizer_name: str | None = None,
    ) -> None:
        self.encode_fn = encode_fn
        self.tokenizer_name = tokenizer_name

    @property
    def is_ready(self) -> bool:
        """Return True when an approved student tokenizer callable is configured."""
        return self.encode_fn is not None and bool(self.tokenizer_name)

    def analyze_texts(self, texts: Iterable[str]) -> TokenizationReport:
        """Compute preliminary lexical stats and, if ready, exact token counts."""
        doc_count = 0
        total_chars = 0
        total_ws_words = 0
        total_regex_units = 0
        ws_lengths: list[int] = []
        token_lengths: list[int] = []

        for text in texts:
            s = text or ""
            doc_count += 1
            total_chars += len(s)
            ws_len = len(s.split())
            total_ws_words += ws_len
            ws_lengths.append(ws_len)
            total_regex_units += len(REGEX_WORD_RE.findall(s))
            if self.is_ready and self.encode_fn is not None:
                token_lengths.append(len(self.encode_fn(s)))

        if self.is_ready:
            return TokenizationReport(
                status="computed_with_approved_tokenizer",
                tokenizer_name=self.tokenizer_name,
                document_count=doc_count,
                total_chars=total_chars,
                total_whitespace_words=total_ws_words,
                total_regex_lexical_units=total_regex_units,
                total_model_tokens=sum(token_lengths),
                model_tokens_per_doc=summarize_lengths(token_lengths),
                whitespace_words_per_doc=summarize_lengths(ws_lengths),
                note="Exact token counts computed using supplied tokenizer.",
            )

        return TokenizationReport(
            status="pending_student_checkpoint",
            tokenizer_name=None,
            document_count=doc_count,
            total_chars=total_chars,
            total_whitespace_words=total_ws_words,
            total_regex_lexical_units=total_regex_units,
            total_model_tokens=None,
            model_tokens_per_doc=None,
            whitespace_words_per_doc=summarize_lengths(ws_lengths),
            note=(
                "No student checkpoint approved yet; exact model token counts are pending. "
                "Preliminary character and whitespace/regex word counts are reported."
            ),
        )
