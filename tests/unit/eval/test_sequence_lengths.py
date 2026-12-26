# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Select tokenizer lengths from text tensors rather than unrelated input axes."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from winml.modelkit.eval import (
    WinMLEvaluator,
    WinMLFeatureExtractionEvaluator,
    WinMLFillMaskEvaluator,
    WinMLQuestionAnsweringEvaluator,
    WinMLTextClassificationEvaluator,
    WinMLTokenClassificationEvaluator,
)


def _evaluator(kind, shapes):
    evaluator = object.__new__(kind)
    evaluator.model = SimpleNamespace(io_config={"input_shapes": shapes})
    return evaluator


@pytest.mark.parametrize(
    "shapes,expected",
    [
        ([[1, 3, 32, 32], [1, 16]], 16),
        ([[1], [1, 16]], 16),
        ([[1, None], [1, 16]], 16),
        ([[1, 3, 32, 32]], None),
        ([], None),
        ([[1, 16]], 16),
    ],
)
@pytest.mark.parametrize("kind", [WinMLEvaluator, WinMLFillMaskEvaluator])
def test_sequence_length_comes_from_a_fixed_text_input(kind, shapes, expected):
    evaluator = _evaluator(kind, shapes)
    length = (
        evaluator._max_length() if kind is WinMLFillMaskEvaluator else evaluator._fixed_seq_length()
    )
    assert length == expected


def test_padding_does_not_truncate_to_an_image_channel_dimension():
    evaluator = _evaluator(WinMLEvaluator, [[1, 3, 32, 32], [1, 16]])
    inputs = {"input_ids": torch.arange(8).reshape(1, 8)}
    original = inputs["input_ids"].clone()
    tokenizer = MagicMock()
    evaluator._pad_or_truncate(inputs, tokenizer)
    torch.testing.assert_close(inputs["input_ids"], original)
    assert tokenizer.pad.call_args.kwargs["max_length"] == 16


@pytest.mark.parametrize(
    "kind,key",
    [
        (WinMLFeatureExtractionEvaluator, "max_length"),
        (WinMLTextClassificationEvaluator, "max_length"),
        (WinMLTokenClassificationEvaluator, "tokenizer_params"),
        (WinMLQuestionAnsweringEvaluator, "max_seq_len"),
    ],
)
def test_pipeline_overrides_use_the_text_length(kind, key):
    evaluator = _evaluator(kind, [[1, 3, 32, 32], [1, 16]])
    pipe = SimpleNamespace(tokenizer=SimpleNamespace(model_max_length=512), _preprocess_params={})
    with patch.object(WinMLEvaluator, "prepare_pipeline", return_value=pipe):
        assert evaluator.prepare_pipeline() is pipe
    value = pipe._preprocess_params[key]
    assert (value["max_length"] if isinstance(value, dict) else value) == 16
