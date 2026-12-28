# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise local Dataset and DatasetDict loading without network access."""

from unittest.mock import MagicMock

import pytest
from datasets import Dataset, DatasetDict

from winml.modelkit.eval import (
    DatasetConfig,
    WinMLEvaluationConfig,
    WinMLEvaluator,
    WinMLTextGenerationEvaluator,
)
from winml.modelkit.utils.eval_utils import DatasetValidationError


def _evaluator(path, kind=WinMLEvaluator, split="test", streaming=False):
    evaluator = object.__new__(kind)
    evaluator.config = WinMLEvaluationConfig(
        task="text-generation" if kind is WinMLTextGenerationEvaluator else "text-classification",
        dataset=DatasetConfig(
            path=str(path), split=split, samples=2, shuffle=False, streaming=streaming
        ),
    )
    evaluator.model = MagicMock()
    evaluator.model.encode.side_effect = lambda text: list(text.encode("utf-8"))
    return evaluator


@pytest.fixture
def local_splits(tmp_path):
    datasets = DatasetDict(
        {
            split: Dataset.from_dict(
                {"text": [f"{split} row {i}" for i in range(3)], "label": list(range(3))}
            )
            for split in ("train", "test")
        }
    )
    path = tmp_path / "dataset"
    datasets.save_to_disk(path)
    return path, datasets


@pytest.mark.parametrize("streaming", [False, True])
def test_base_evaluator_selects_local_split_before_sampling(local_splits, streaming):
    path, datasets = local_splits
    result = _evaluator(path, streaming=streaming).prepare_data()
    assert result.to_dict() == datasets["test"].select(range(2)).to_dict()


def test_local_streaming_accepts_a_shorter_split(local_splits):
    path, datasets = local_splits
    evaluator = _evaluator(path, streaming=True)
    evaluator.config.dataset.samples = len(datasets["test"]) + 1
    assert evaluator.prepare_data().to_dict() == datasets["test"].to_dict()


def test_perplexity_tokenizes_the_requested_local_split(local_splits):
    path, datasets = local_splits
    evaluator = _evaluator(path, kind=WinMLTextGenerationEvaluator)
    result = evaluator._load_corpus_tokens(6)
    expected = list("\n\n".join(datasets["test"]["text"]).encode("utf-8"))[:6]
    assert result == expected


@pytest.mark.parametrize("kind", [WinMLEvaluator, WinMLTextGenerationEvaluator])
def test_missing_local_split_reports_available_splits(local_splits, kind):
    path, _ = local_splits
    evaluator = _evaluator(path, kind=kind, split="missing")
    with pytest.raises(DatasetValidationError, match=r"missing.*test.*train"):
        if kind is WinMLEvaluator:
            evaluator.prepare_data()
        else:
            evaluator._load_corpus_tokens(6)


@pytest.mark.parametrize("streaming", [False, True])
def test_single_local_dataset_still_loads(tmp_path, streaming):
    dataset = Dataset.from_dict({"text": [f"row {i}" for i in range(3)], "label": list(range(3))})
    dataset.save_to_disk(tmp_path)
    result = _evaluator(tmp_path, streaming=streaming).prepare_data()
    assert result.to_dict() == dataset.select(range(2)).to_dict()
