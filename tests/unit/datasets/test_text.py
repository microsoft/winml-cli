# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Sequence length selection during text calibration."""

from unittest.mock import patch

import pytest
from datasets import ClassLabel, Dataset, Features, Value

from winml.modelkit.datasets import TextDataset


@pytest.mark.parametrize(
    "shape,length,expected",
    [
        ([1, None], None, TextDataset.DEFAULT_SEQ_LEN),
        ([1, None], 17, 17),
        ([1, "sequence"], 17, 17),
        ([], 17, 17),
        ([1], 17, 17),
        ([1, 0], 17, 17),
        ([1, -1], 17, 17),
        ([1, 3, 5], 17, 17),
        ([None, 11], 17, 11),
    ],
)
def test_only_a_fixed_sequence_axis_overrides_calibration_length(shape, length, expected):
    source = Dataset.from_dict(
        {"text": [str(length)], "label": [0]},
        features=Features({"text": Value("string"), "label": ClassLabel(num_classes=1)}),
    )

    def encode(text, *, max_length, **kwargs):
        return {"input_ids": list(range(max_length))}

    with (
        patch("winml.modelkit.datasets.text.load_dataset", return_value=source),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=encode),
    ):
        data = TextDataset(
            model_name="model",
            max_length=length,
            io_mapping={"input_ids": "tokens"},
            io_config={"tokens": {"shape": shape}},
        )
    assert data.max_length == expected
    assert data[0]["tokens"].numel() == expected
