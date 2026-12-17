"""Dataset loading utilities for Neutron Star Week 1.

Supports loading individual Hugging Face dataset configurations and splits
with optional streaming so large datasets (such as RepLiQA) can be inspected
and preprocessed without loading everything into RAM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from datasets import (
    Dataset,
    IterableDataset,
    get_dataset_config_names,
    load_dataset,
    load_dataset_builder,
)
from huggingface_hub import HfApi


FICTIONALQA_REPO = "jwkirchenbauer/fictionalqa"
REPLIQA_REPO = "ServiceNow/repliqa"
GENESIS_STATUS = "UNRELEASED"


@dataclass(frozen=True)
class DatasetProvenance:
    """Immutable provenance record for a Hugging Face dataset repository."""

    repo_id: str
    revision: str
    last_modified: str
    configs: list[str]
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ConfigMetadata:
    """Schema and split metadata for a single dataset configuration."""

    repo_id: str
    config_name: str
    features: dict[str, str]
    splits: dict[str, dict[str, int]]


def fetch_repo_provenance(repo_id: str) -> DatasetProvenance:
    """Query Hugging Face Hub metadata for exact revision SHA and available configs."""
    if repo_id.lower() in {"genesis", "genesis-knowledge-corpus"}:
        raise ValueError(
            "Dataset C (Genesis Knowledge Corpus) is not yet released. "
            "Do not attempt to download or substitute another dataset."
        )
    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=False)
    configs = get_dataset_config_names(repo_id)
    return DatasetProvenance(
        repo_id=repo_id,
        revision=info.sha or "unknown",
        last_modified=str(info.last_modified),
        configs=list(configs),
        tags=list(info.tags or []),
    )


def fetch_config_metadata(repo_id: str, config_name: str) -> ConfigMetadata:
    """Inspect column schema and split counts without downloading data rows."""
    builder = load_dataset_builder(repo_id, config_name)
    info = builder.info
    features = {name: str(feat) for name, feat in (info.features or {}).items()}
    splits: dict[str, dict[str, int]] = {}
    if info.splits:
        for split_name, split_info in info.splits.items():
            splits[split_name] = {
                "num_examples": int(split_info.num_examples or 0),
                "num_bytes": int(split_info.num_bytes or 0),
            }
    return ConfigMetadata(
        repo_id=repo_id,
        config_name=config_name,
        features=features,
        splits=splits,
    )


def load_hf_split(
    repo_id: str,
    config_name: str | None = None,
    split: str = "train",
    streaming: bool = True,
    revision: str | None = None,
) -> Dataset | IterableDataset:
    """Load a single dataset configuration and split from Hugging Face.

    Args:
        repo_id: Exact Hugging Face dataset repository ID.
        config_name: Configuration name (e.g., 'fictions' or 'default').
        split: Official split name (e.g., 'train' or 'repliqa_0').
        streaming: Whether to stream records lazily instead of full RAM load.
        revision: Optional Git commit SHA to pin reproducibility.
    """
    if repo_id.lower() in {"genesis", "genesis-knowledge-corpus"}:
        raise ValueError(
            "Dataset C (Genesis Knowledge Corpus) is not yet released. "
            "Do not attempt to download or substitute another dataset."
        )
    return load_dataset(
        repo_id,
        name=config_name,
        split=split,
        streaming=streaming,
        revision=revision,
    )


def iter_records(
    records: IterableDataset | Dataset | Iterator[dict[str, Any]] | list[dict[str, Any]],
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield records up to an optional limit for memory-bounded processing."""
    for idx, row in enumerate(records):
        if limit is not None and idx >= limit:
            break
        yield dict(row)
