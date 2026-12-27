# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Sequence length selection during text calibration."""

from unittest.mock import patch

import pytest
from datasets import ClassLabel, Dataset, Features, Value

from winml.modelkit.datasets import DatasetCalibrationReader, TextDataset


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


@pytest.fixture
def text_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    width = 4 * TextDataset.DEFAULT_SEQ_LEN
    tokens = ["[UNK]", "[PAD]", str(width)]
    vocabulary = {token: index for index, token in enumerate(tokens)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token=tokens[0])),
        unk_token=tokens[0],
        pad_token=tokens[1],
        model_max_length=width,
    )
    source = Dataset.from_dict(
        {"text": tokens[-1:], "label": [0]},
        features=Features({"text": Value("string"), "label": ClassLabel(num_classes=1)}),
    )
    with (
        patch("winml.modelkit.datasets.text.load_dataset", return_value=source),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
    ):
        yield tokenizer


def _text_model(tmp_path, inputs):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Concat", list(inputs), ["out"], axis=1)],
        "mixed_lengths",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, [1, width])
            for name, width in inputs.items()
        ],
        [helper.make_tensor_value_info("out", TensorProto.INT64, [1, None])],
    )
    path = tmp_path / "text.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
        str(path),
    )
    return path


def test_dynamic_ids_with_fixed_mask_match_onnx_input(tmp_path, text_tokenizer):
    import numpy as np
    import onnxruntime as ort

    width = text_tokenizer.model_max_length
    control = text_tokenizer(
        str(width), padding="max_length", return_token_type_ids=False, return_tensors="np"
    )
    ids, mask = control
    path = _text_model(tmp_path, {ids: "length", mask: width})
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    expected = session.run(None, dict(control))
    reader = DatasetCalibrationReader(
        "offline", "text-classification", model_path=path, max_samples=1
    )
    np.testing.assert_array_equal(session.run(None, reader.get_next()), expected)


@pytest.mark.parametrize("fixed", [False, True])
def test_only_mapped_token_inputs_constrain_padding(text_tokenizer, fixed):
    first, second = text_tokenizer.model_input_names[:2]
    width = text_tokenizer.model_max_length if fixed else None
    requested = TextDataset.DEFAULT_SEQ_LEN // 2
    data = TextDataset(
        model_name="offline",
        max_length=requested,
        io_mapping={first: "tokens", second: "segments", "label": "metadata"},
        io_config={
            "tokens": {"shape": [1, None]},
            "segments": {"shape": [1, width]},
            "metadata": {"shape": [1, requested + 1]},
        },
    )
    assert data.max_length == (width if fixed else requested)
    assert data[0]["tokens"].numel() == data[0]["segments"].numel() == data.max_length


def test_conflicting_fixed_token_lengths_do_not_fall_back_to_random(tmp_path, text_tokenizer):
    first, second = text_tokenizer.model_input_names[:2]
    width = text_tokenizer.model_max_length
    path = _text_model(tmp_path, {"tokens": width, "segments": width // 2})
    with pytest.raises(ValueError, match=r"tokens.*segments"):
        DatasetCalibrationReader(
            "offline",
            "text-classification",
            model_path=path,
            max_samples=1,
            io_mapping={first: "tokens", second: "segments"},
        )
