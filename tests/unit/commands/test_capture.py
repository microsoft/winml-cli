# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise whole-input comparison and output export against real ONNX graphs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZipInfo

import numpy as np
import onnxruntime as ort
import pytest
from click.testing import CliRunner, Result
from onnx import TensorProto, helper, load, numpy_helper, save, save_model

from winml.modelkit.cli import main


def _compare_whole_input(model: Path, feed: Path, output: Path | None, *options: str) -> Result:
    return CliRunner().invoke(
        main,
        [
            "eval",
            "--mode",
            "compare",
            "--input-mode",
            "whole",
            "-m",
            str(model),
            "--input-data",
            str(feed),
            *(["--output-data", str(output)] if output is not None else []),
            *options,
        ],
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
        "whole_input",
        [x],
        [total, index],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=8)
    path = tmp_path / "model.onnx"
    save(model, path)
    return path


@pytest.fixture
def feed(tmp_path: Path) -> Path:
    path = tmp_path / "inputs.npz"
    np.savez(path, X=np.array([[1, 4], [3, 2]], dtype=np.float32))
    return path


def test_whole_input_runs_once_and_preserves_all_outputs(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    originals = (batch_model.read_bytes(), feed.read_bytes())
    with patch.object(
        ort.InferenceSession, "run", autospec=True, side_effect=ort.InferenceSession.run
    ) as run:
        result = _compare_whole_input(batch_model, feed, output, "--ep", "cpu")
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    receipt = json.loads(result.stdout)
    assert receipt["providers"] == ["CPUExecutionProvider"]
    assert receipt["input_mode"] == "whole"
    assert receipt["metrics"] == {}
    with np.load(feed, allow_pickle=False) as inputs, np.load(output, allow_pickle=False) as actual:
        assert set(actual.files) == {"sum", "index"}
        np.testing.assert_array_equal(actual["sum"], inputs["X"].sum(axis=0), strict=True)
        np.testing.assert_array_equal(actual["index"], inputs["X"].argmax(axis=1), strict=True)
    assert (batch_model.read_bytes(), feed.read_bytes()) == originals


@pytest.mark.parametrize("selection", ["default", "samples", "override-config"])
def test_compare_still_evaluates_dynamic_batch_one_row_at_a_time(
    batch_model: Path, feed: Path, selection: str
) -> None:
    from winml.modelkit.onnx import get_io_config

    # Isolate the installed EPs while exercising normal CLI, dataset, and metric dispatch.
    model = Mock(io_config=get_io_config(batch_model), onnx_path=batch_model)
    model.side_effect = lambda **inputs: {"sum": inputs["X"].sum(dim=0)}
    report = feed.with_name("sampled.json")
    options = [] if selection == "default" else ["--input-mode", "samples"]
    if selection == "override-config":
        config = feed.with_suffix(".json")
        config.write_text(json.dumps({"eval": {"input_mode": "whole"}}))
        options += ["--config", str(config)]
    with patch("winml.modelkit.eval.evaluate.load_model", return_value=model):
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "--mode",
                "compare",
                *options,
                "-m",
                str(batch_model),
                "--reference",
                str(batch_model),
                "--input-data",
                str(feed),
                "--device",
                "cpu",
                "--ep",
                "cpu",
                "-o",
                str(report),
            ],
        )
    assert result.exit_code == 0, result.output
    assert [tuple(call.kwargs["X"].shape) for call in model.call_args_list] == [(1, 2)] * 4
    sampled = json.loads(report.read_bytes())
    assert sampled["input_mode"] == "samples"
    assert sampled["dataset"]["samples"] == 2
    assert sampled["metrics"]["cosine_similarity_min"]["sum"] == pytest.approx(1)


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
    save_model(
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
    result = _compare_whole_input(model, feed, output, "--ep", "CPUExecutionProvider")
    assert result.exit_code == 0, result.output
    with np.load(output, allow_pickle=False) as actual:
        assert actual.files == ["file"]
        np.testing.assert_array_equal(actual["file"], x * weight, strict=True)
    assert weights.read_bytes() == original_weights
    collision = _compare_whole_input(model, feed, weights, "--overwrite")
    assert collision.exit_code != 0
    assert "external weight" in collision.output
    assert weights.read_bytes() == original_weights


@pytest.mark.parametrize(
    ("save_outputs", "save_report"), [(True, True), (False, True), (False, False)]
)
def test_strict_reference_compares_whole_input(
    batch_model: Path, feed: Path, *, save_outputs: bool, save_report: bool
) -> None:
    reference = batch_model.with_name("reference.onnx")
    graph = load(batch_model)
    graph.graph.node[0].output[0] = "before_negation"
    graph.graph.node.append(helper.make_node("Neg", ["before_negation"], ["sum"]))
    save(graph, reference)
    output = feed.with_name("outputs.npz")
    report = feed.with_name("receipt.json")
    with patch.object(
        ort.InferenceSession, "run", autospec=True, side_effect=ort.InferenceSession.run
    ) as run:
        result = _compare_whole_input(
            batch_model,
            feed,
            output if save_outputs else None,
            "--reference",
            str(reference),
            *(["-o", str(report)] if save_report else []),
        )
    assert result.exit_code == 0, result.output
    assert run.call_count == 2  # one complete feed per side
    receipt = json.loads(result.stdout, parse_constant=pytest.fail)
    assert receipt["mode"] == "compare" and receipt["input_mode"] == "whole"
    assert receipt["dataset"]["samples"] == 1
    assert report.exists() is save_report
    if save_report:
        assert json.loads(report.read_bytes()) == receipt
    assert output.exists() is save_outputs
    comparison = receipt["comparison"]
    assert comparison["reference"]["providers"] == ["CPUExecutionProvider"]
    assert comparison["outputs"]["sum"]["cosine_similarity"] == pytest.approx(-1)
    assert comparison["outputs"]["index"]["cosine_similarity"] == pytest.approx(1)
    with np.load(feed, allow_pickle=False) as inputs:
        sums = inputs["X"].sum(axis=0)
        indices = inputs["X"].argmax(axis=1)
    metrics = receipt["metrics"]
    assert metrics["cosine_similarity_min"] == pytest.approx({"sum": -1, "index": 1})
    assert metrics["mse_mean"] == pytest.approx({"sum": np.mean((2 * sums) ** 2), "index": 0})
    assert metrics["max_abs_diff_max"]["sum"] == pytest.approx(2 * sums.max())
    assert metrics["psnr_db_mean"]["index"] is None and metrics["sqnr_db_mean"]["index"] is None
    left = np.concatenate((-sums, indices))
    right = np.concatenate((sums, indices))
    expected = (left @ right) / (np.linalg.norm(left) * np.linalg.norm(right))
    assert comparison["whole_model"]["cosine_similarity"] == pytest.approx(expected)
    if save_outputs:
        assert receipt["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
        with np.load(output, allow_pickle=False) as outputs:
            np.testing.assert_array_equal(outputs["sum"], sums, strict=True)
    else:
        assert "output" not in receipt and "output_sha256" not in receipt


def test_incomplete_reference_preserves_prior_artifacts(batch_model: Path, feed: Path) -> None:
    graph = load(batch_model)
    del graph.graph.output[1]
    reference = batch_model.with_name("missing-output.onnx")
    save(graph, reference)
    output = feed.with_name("outputs.npz")
    report = feed.with_name("receipt.json")
    output.write_bytes(b"old archive")
    report.write_bytes(b"old receipt")
    result = _compare_whole_input(
        batch_model, feed, output, "--reference", str(reference), "-o", str(report), "--overwrite"
    )
    assert result.exit_code != 0
    assert "Output names differ" in result.output
    assert output.read_bytes() == b"old archive"
    assert report.read_bytes() == b"old receipt"


def test_whole_model_cosine_handles_zero_norms_and_mixed_scales() -> None:
    from winml.modelkit._tensor_capture import _compare

    reference = {"silence": np.zeros(2), "quiet": np.array([1e-250]), "loud": np.array([1e250])}
    candidate = {"silence": np.zeros(2), "quiet": np.array([-1e-250]), "loud": np.array([1e250])}
    values = _compare(reference, candidate)
    assert values["outputs"]["silence"] == {"cosine_similarity": None, "zero_norm": "both"}
    assert values["outputs"]["quiet"]["cosine_similarity"] == -1
    assert values["whole_model"]["cosine_similarity"] == 1
    zero = _compare({"x": np.zeros(2)}, {"x": np.ones(2)})
    assert zero["whole_model"] == {"cosine_similarity": None, "zero_norm": "reference"}


@pytest.mark.parametrize("other", [np.ones((2, 1)), np.ones(2, dtype=np.int64)])
def test_comparison_requires_matching_shape_and_dtype(other: np.ndarray) -> None:
    from winml.modelkit._tensor_capture import _compare

    with pytest.raises(ValueError, match="Shape or dtype differs"):
        _compare({"x": np.ones(2)}, {"x": other})


def test_unpublishable_report_rolls_back_replaced_archive(
    batch_model: Path, feed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from winml.modelkit import _tensor_capture

    archive = feed.with_name("outputs.npz")
    report = feed.with_name("result.json")
    archive.write_bytes(b"old archive")
    report.write_bytes(b"old report")
    install = _tensor_capture._install

    def fail_report(staged: Path, destination: Path, overwrite: bool) -> None:
        if destination == report:
            raise PermissionError("receipt is locked")
        install(staged, destination, overwrite)

    monkeypatch.setattr(_tensor_capture, "_install", fail_report)
    result = _compare_whole_input(batch_model, feed, archive, "-o", str(report), "--overwrite")
    assert result.exit_code != 0
    assert "receipt is locked" in result.output
    assert archive.read_bytes() == b"old archive"
    assert report.read_bytes() == b"old report"


@pytest.mark.parametrize(
    ("keys", "dtype"),
    [((), "float32"), (("X", "extra"), "float32"), (("X",), "int64")],
    ids=["missing", "unexpected", "wrong-dtype"],
)
def test_rejects_invalid_feed(batch_model: Path, keys: tuple[str, ...], dtype: str) -> None:
    feed = batch_model.with_suffix(".npz")
    np.savez(feed, **{key: np.ones((2, 2), dtype=dtype) for key in keys})
    output = batch_model.with_name("outputs.npz")
    result = _compare_whole_input(batch_model, feed, output)
    assert result.exit_code != 0
    assert not output.exists()


def test_rejects_output_names_that_alias_another_npz_key(batch_model: Path, feed: Path) -> None:
    model = load(batch_model)
    model.graph.node[1].output[0] = "sum.npy"
    model.graph.output[1].name = "sum.npy"
    save(model, batch_model)
    output = feed.with_name("outputs.npz")
    result = _compare_whole_input(batch_model, feed, output)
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
        result = _compare_whole_input(batch_model, feed, output)
    assert result.exit_code != 0
    assert "OpenVINOExecutionProvider" in result.output
    run.assert_not_called()
    assert not output.exists()


def test_replacing_existing_output_requires_overwrite(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    output.write_bytes(b"previous result")
    rejected = _compare_whole_input(batch_model, feed, output)
    assert rejected.exit_code != 0
    assert output.read_bytes() == b"previous result"
    accepted = _compare_whole_input(batch_model, feed, output, "--overwrite")
    assert accepted.exit_code == 0, accepted.output
    with np.load(output, allow_pickle=False) as archive:
        assert set(archive.files) == {"sum", "index"}


def test_runtime_failure_preserves_existing_output(batch_model: Path, feed: Path) -> None:
    output = feed.with_name("outputs.npz")
    output.write_bytes(b"previous result")
    with patch.object(
        ort.InferenceSession, "run", side_effect=RuntimeError("fixture kernel failed")
    ):
        result = _compare_whole_input(batch_model, feed, output, "--overwrite")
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
    result = _compare_whole_input(batch_model, feed, output, "--overwrite")
    assert result.exit_code != 0
    assert "simulated write failure" in result.output
    if existing:
        assert output.read_bytes() == b"previous result"
    else:
        assert not output.exists()
