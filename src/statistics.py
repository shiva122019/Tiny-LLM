"""Statistics and length-distribution reporting for Neutron Star Week 1."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize_lengths(lengths: list[int]) -> dict[str, Any]:
    """Compute exact descriptive statistics and quantiles for a list of lengths."""
    if not lengths:
        return {
            "count": 0,
            "total": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "p50_median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    arr = np.asarray(lengths, dtype=np.int64)
    pcts = np.percentile(arr, [10, 25, 50, 75, 90, 95, 99])
    return {
        "count": int(arr.size),
        "total": int(arr.sum()),
        "min": int(arr.min()),
        "p10": round(float(pcts[0]), 2),
        "p25": round(float(pcts[1]), 2),
        "p50_median": round(float(pcts[2]), 2),
        "p75": round(float(pcts[3]), 2),
        "p90": round(float(pcts[4]), 2),
        "p95": round(float(pcts[5]), 2),
        "p99": round(float(pcts[6]), 2),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
    }


@dataclass
class TextCorpusStats:
    """Streaming accumulator for document/QA counts, IDs, lengths, and categories."""

    record_count: int = 0
    unique_event_ids: set[str] = field(default_factory=set)
    unique_fiction_ids: set[str] = field(default_factory=set)
    unique_document_ids: set[str] = field(default_factory=set)
    unique_question_ids: set[str] = field(default_factory=set)
    char_lengths: list[int] = field(default_factory=list)
    word_lengths: list[int] = field(default_factory=list)
    category_counts: dict[str, Counter[str]] = field(default_factory=dict)

    def observe_text(self, text: str | None) -> None:
        """Record character and whitespace-word lengths for one text field."""
        s = text or ""
        self.char_lengths.append(len(s))
        self.word_lengths.append(len(s.split()))

    def observe_category(self, category_name: str, value: Any) -> None:
        """Increment frequency counter for a categorical attribute."""
        if category_name not in self.category_counts:
            self.category_counts[category_name] = Counter()
        self.category_counts[category_name][str(value)] += 1

    def to_summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable statistics without raw ID sets."""
        return {
            "record_count": self.record_count,
            "unique_event_ids": len(self.unique_event_ids),
            "unique_fiction_ids": len(self.unique_fiction_ids),
            "unique_document_ids": len(self.unique_document_ids),
            "unique_question_ids": len(self.unique_question_ids),
            "char_length_distribution": summarize_lengths(self.char_lengths),
            "whitespace_word_distribution": summarize_lengths(self.word_lengths),
            "categories": {
                k: dict(v.most_common()) for k, v in self.category_counts.items()
            },
        }


def save_length_histogram(
    lengths: list[int],
    title: str,
    xlabel: str,
    output_path: Path,
    bins: int = 40,
) -> Path:
    """Generate and save a clean histogram of text lengths."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    if lengths:
        ax.hist(lengths, bins=bins, color="#2b6cb0", edgecolor="#1a365d", alpha=0.85)
        med = float(np.median(lengths))
        ax.axvline(med, color="#e53e3e", linestyle="--", linewidth=1.4, label=f"Median: {med:.0f}")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
