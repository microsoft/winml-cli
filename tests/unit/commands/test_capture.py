# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise the public CPU tensor capture command against real ONNX graphs."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner, Result
from onnx import TensorProto, helper, numpy_helper

from winml.modelkit.cli import main


def _capture(model: Path, feed: Path, output: Path, *options: str) -> Result:
    return CliRunner().invoke(
        main, ["capture", "-m", str(model), "--input-data", str(feed), "-o", str(output), *options]
    )


@pytest.fixture
def batch_model(tmp_path: Path) -> Path:
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 2])
    total = helper.make_tensor_value_info("sum", TensorProto.FLOAT, [2])
    index = helper.make_tensor_value_info("index", TensorProto.INT64, ["batch"])
    graph = helper.make_graph(
        [
            helper.make_node("ReduceSum", ["X"], ["sum"], axes=[0], keepdims=0),
            helper.make_node("ArgMax", ["X"], ["index"], axis=1, keepdims=0),
        ],
        "whole_feed",
        [x],
        [total, index],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=8)
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    return path


@pytest.fixture
def feed(tmp_path: Path) -> Path:
    path = tmp_path / "inputs.npz"
    np.savez(path, X=np.array([[1, 4], [3, 2]], dtype=np.float32))
    return path


def test_capture_once_preserves_entire_feed_and_all_outputs(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    originals = (batch_model.read_bytes(), feed.read_bytes())
    with patch.object(
        ort.InferenceSession, "run", autospec=True, side_effect=ort.InferenceSession.run
    ) as run:
        result = _capture(batch_model, feed, output, "--ep", "cpu")
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    assert json.loads(result.stdout)["providers"] == ["CPUExecutionProvider"]
    with np.load(feed, allow_pickle=False) as inputs, np.load(output, allow_pickle=False) as actual:
        assert set(actual.files) == {"sum", "index"}
        np.testing.assert_array_equal(actual["sum"], inputs["X"].sum(axis=0), strict=True)
        np.testing.assert_array_equal(actual["index"], inputs["X"].argmax(axis=1), strict=True)
    assert (batch_model.read_bytes(), feed.read_bytes()) == originals


def test_external_weight_scalar_and_unrestricted_output_name(tmp_path: Path) -> None:
    scalar = helper.make_tensor_value_info("x", TensorProto.FLOAT, [])
    result_info = helper.make_tensor_value_info("file", TensorProto.FLOAT, [])
    weight = np.array(2.5, dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "w"], ["file"])],
        "external_scalar",
        [scalar],
        [result_info],
        [numpy_helper.from_array(weight, "w")],
    )
    model = tmp_path / "external.onnx"
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8),
        model,
        save_as_external_data=True,
        location="weights.npz",
        size_threshold=0,
    )
    weights = tmp_path / "weights.npz"
    original_weights = weights.read_bytes()
    x = np.array(3.0, dtype=np.float32)
    feed = tmp_path / "inputs.npz"
    np.savez(feed, x=x)
    output = tmp_path / "outputs.npz"
    result = _capture(model, feed, output, "--ep", "CPUExecutionProvider")
    assert result.exit_code == 0, result.output
    with np.load(output, allow_pickle=False) as actual:
        assert actual.files == ["file"]
        np.testing.assert_array_equal(actual["file"], x * weight, strict=True)
    assert weights.read_bytes() == original_weights
    collision = _capture(model, feed, weights, "--overwrite")
    assert collision.exit_code != 0
    assert "external weight" in collision.output
    assert weights.read_bytes() == original_weights


@pytest.mark.parametrize(
    ("keys", "dtype"),
    [((), "float32"), (("X", "extra"), "float32"), (("X",), "int64")],
    ids=["missing", "unexpected", "wrong-dtype"],
)
def test_rejects_invalid_feed(batch_model: Path, keys: tuple[str, ...], dtype: str) -> None:
    feed = batch_model.with_suffix(".npz")
    np.savez(feed, **{key: np.ones((2, 2), dtype=dtype) for key in keys})
    output = batch_model.with_name("outputs.npz")
    result = _capture(batch_model, feed, output)
    assert result.exit_code != 0
    assert not output.exists()


def test_rejects_output_names_that_alias_another_npz_key(batch_model: Path, feed: Path) -> None:
    model = onnx.load(batch_model)
    model.graph.node[1].output[0] = "sum.npy"
    model.graph.output[1].name = "sum.npy"
    onnx.save(model, batch_model)
    output = feed.with_name("outputs.npz")
    result = _capture(batch_model, feed, output)
    assert result.exit_code != 0
    assert "round-trip" in result.output
    assert not output.exists()


def test_refuses_unexpected_actual_provider(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    with (
        patch.object(
            ort.InferenceSession,
            "get_providers",
            return_value=["CPUExecutionProvider", "OpenVINOExecutionProvider"],
        ),
        patch.object(ort.InferenceSession, "run") as run,
    ):
        result = _capture(batch_model, feed, output)
    assert result.exit_code != 0
    assert "OpenVINOExecutionProvider" in result.output
    run.assert_not_called()
    assert not output.exists()


def test_replacing_existing_output_requires_overwrite(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    output.write_bytes(b"previous result")
    rejected = _capture(batch_model, feed, output)
    assert rejected.exit_code != 0
    assert output.read_bytes() == b"previous result"
    accepted = _capture(batch_model, feed, output, "--overwrite")
    assert accepted.exit_code == 0, accepted.output
    with np.load(output, allow_pickle=False) as archive:
        assert set(archive.files) == {"sum", "index"}


def test_runtime_failure_preserves_existing_output(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    output.write_bytes(b"previous result")
    with patch.object(
        ort.InferenceSession, "run", side_effect=RuntimeError("fixture kernel failed")
    ):
        result = _capture(batch_model, feed, output, "--overwrite")
    assert result.exit_code != 0
    assert "fixture kernel failed" in result.output
    assert output.read_bytes() == b"previous result"


@pytest.mark.parametrize("existing", [False, True])
def test_write_failure_does_not_publish_partial_archive(
    batch_model: Path, feed: Path, *, existing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = feed.with_name("outputs.npz")
    if existing:
        output.write_bytes(b"previous result")
    open_member = ZipFile.open

    def fail_second_member(archive, name, mode="r", *args, **kwargs):
        member = name.filename if isinstance(name, ZipInfo) else name
        if mode == "w" and member == "index.npy":
            raise OSError("simulated write failure")
        return open_member(archive, name, mode, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", fail_second_member)
    result = _capture(batch_model, feed, output, "--overwrite")
    assert result.exit_code != 0
    assert "simulated write failure" in result.output
    if existing:
        assert output.read_bytes() == b"previous result"
    else:
        assert not output.exists()
