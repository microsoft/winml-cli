# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Runtime capture routing and native compiler capability checks."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import click
import numpy as np
import onnx
import pytest

from winml.modelkit import _runtime_capture as capture
from winml.modelkit.session import runtime_session


LUID = "0x00000001_0x00000002"


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    info = SimpleNamespace(luid=LUID, name="test GPU")
    selector = Mock(return_value=nullcontext(info))
    monkeypatch.setattr(capture, "open_gpu_adapter", selector)
    session = Mock()
    session.io_config = {
        "input_names": ["X"],
        "input_types": ["float32"],
        "input_shapes": [[None, 2]],
        "output_names": ["sum", "argmax"],
    }
    session.run.side_effect = lambda feed: {
        "sum": feed["X"].sum(axis=0),
        "argmax": feed["X"].argmax(axis=1),
    }
    factory = Mock(return_value=session)
    monkeypatch.setattr(capture, "WinMLRuntimeSession", factory)
    return selector, factory


@pytest.fixture
def output_ir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    model = tmp_path / "compiled.mlir"
    model.write_bytes(b"mock compiled artifact")
    metadata = {
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "inputs": [{"name": "X", "index": 0}],
        "outputs": [{"name": "sum", "index": 0}, {"name": "argmax", "index": 1}],
    }
    capture.cgc_metadata_path(model).write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(capture, "is_output_ir", lambda path: path == model)
    return model


@pytest.mark.parametrize("precompiled", [False, True])
def test_runtime_capture_binds_one_gpu_and_keeps_logical_names(
    runtime: tuple[Mock, Mock], output_ir: Path, *, precompiled: bool
) -> None:
    selector, factory = runtime
    model = output_ir if precompiled else output_ir.with_name("source.onnx")
    feed = {"X": np.array([[1, 4], [3, 2]], dtype=np.float32)}
    result, info = capture.capture_runtime(
        model, feed, device_luid=LUID, lowering_target=None if precompiled else "dml"
    )
    selector.assert_called_once_with(LUID)
    factory.assert_called_once_with(
        model, backend="cgc", device_luid=2**32 + 2, force_dml=not precompiled
    )
    session = factory.return_value
    session.run.assert_called_once_with(feed)
    session.close.assert_called_once()
    if precompiled:
        session.set_input_shapes.assert_not_called()
        assert info["model_format"] == "cg-output-ir" and "cgc_lowering_target" not in info
        assert (
            info["io_metadata"]["sha256"]
            == hashlib.sha256(capture.cgc_metadata_path(model).read_bytes()).hexdigest()
        )
    else:
        session.set_input_shapes.assert_called_once_with(
            {"X": (2, 2)}, use_initializer_defaults=True
        )
        assert info["cgc_lowering_target"] == "dml"
    assert info["device_luid"] == LUID and info["adapter_name"] == "test GPU"
    np.testing.assert_array_equal(result["sum"], feed["X"].sum(axis=0), strict=True)
    np.testing.assert_array_equal(result["argmax"], feed["X"].argmax(axis=1), strict=True)


@pytest.mark.parametrize("defect", ["dtype", "rank", "extent", "name"])
def test_invalid_runtime_feed_never_reaches_inference(
    runtime: tuple[Mock, Mock], output_ir: Path, defect: str
) -> None:
    name = "other" if defect == "name" else "X"
    shape = (2,) if defect == "rank" else (2, 3) if defect == "extent" else (1, 2)
    feed = {name: np.zeros(shape, dtype="float64" if defect == "dtype" else "float32")}
    with pytest.raises(click.UsageError):
        capture.capture_runtime(output_ir, feed, device_luid=LUID, lowering_target=None)
    runtime[1].return_value.run.assert_not_called()
    runtime[1].return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "defect", ["input-ir", "missing-map", "ordinal", "duplicate", "hash", "retarget"]
)
def test_output_ir_requires_named_bindings_and_preserves_compiled_lowering(
    runtime: tuple[Mock, Mock], output_ir: Path, defect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = capture.cgc_metadata_path(output_ir)
    meta = json.loads(path.read_text(encoding="utf-8"))
    if defect == "input-ir":
        monkeypatch.setattr(capture, "is_output_ir", lambda _path: False)
    elif defect == "missing-map":
        path.unlink()
    elif defect == "ordinal":
        meta["outputs"].reverse()
    elif defect == "duplicate":
        meta["outputs"][1]["name"] = "sum"
    elif defect == "hash":
        output_ir.write_bytes(b"changed Output IR")
    if path.exists():
        path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(click.ClickException):
        capture.capture_runtime(
            output_ir, {}, device_luid=LUID, lowering_target="dml" if defect == "retarget" else None
        )
    runtime[1].assert_not_called()


@pytest.mark.parametrize("supports_dml", [True, False])
def test_explicit_native_lowering_is_set_or_rejected_before_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, supports_dml: bool
) -> None:
    dml = object()
    monkeypatch.setattr(
        runtime_session,
        "import_runtime",
        lambda: SimpleNamespace(CgcLoweringTarget=SimpleNamespace(DML=dml)),
    )
    options = Mock()
    setter = Mock(return_value=dml)
    if supports_dml:
        type(options).cgc_lowering_target = property(lambda _: setter(), lambda _, v: setter(v))
    compiler = Mock(create_options=Mock(return_value=options))
    target = runtime_session._ResolvedRuntimeTarget(
        execution_target=SimpleNamespace(model_compiler=lambda: compiler), device_class="gpu"
    )
    model = object()
    output = tmp_path / "compiled.mlir"
    if supports_dml:
        runtime_session._compile_runtime_model(model, target, output, force_dml=True)
        assert setter.mock_calls == [call(dml), call()]
        compiler.compile_to_file.assert_called_once_with(model, str(output), options=options)
    else:
        with pytest.raises(click.ClickException, match="cannot force DML"):
            runtime_session._compile_runtime_model(model, target, output, force_dml=True)
        compiler.compile_to_file.assert_not_called()
    options.close.assert_called_once()
    compiler.close.assert_called_once()


def test_named_feed_uses_model_initializers_as_defaults(tmp_path: Path) -> None:
    model = tmp_path / "initializer-input.onnx"
    make_value = onnx.helper.make_tensor_value_info
    tensor = onnx.TensorProto.FLOAT
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Add", ["X", "W"], ["Y"])],
        "add-weight",
        [make_value("W", tensor, [2]), make_value("X", tensor, ["batch", 2])],
        [make_value("Y", tensor, ["batch", 2])],
        [onnx.numpy_helper.from_array(np.ones(2, dtype=np.float32), name="W")],
    )
    onnx.save_model(
        onnx.helper.make_model(
            graph, opset_imports=[onnx.helper.make_opsetid("", 13)], ir_version=8
        ),
        model,
    )
    session = runtime_session.WinMLRuntimeSession(model, backend="cgc", device_luid=1)
    try:
        with pytest.raises(click.ClickException, match="input names"):
            session.set_input_shapes({"X": (3, 2)})
        session.set_input_shapes({"X": (3, 2)}, use_initializer_defaults=True)
        assert session._symbolic_dimensions == {"batch": 3}
    finally:
        session.close()


def test_compile_receipt_binds_output_ir_and_logical_name_map(output_ir: Path) -> None:
    metadata = capture.cgc_metadata_path(output_ir)
    value = json.loads(metadata.read_text(encoding="utf-8"))
    value.pop("model_sha256")  # The upstream compiler binds the files in its receipt.
    metadata.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(click.UsageError, match="compile receipt or model_sha256"):
        capture._output_ir_metadata(output_ir)
    # CLI compile copies fields from the input sidecar; this is the input IR hash.
    value["model_sha256"] = hashlib.sha256(b"original Input IR").hexdigest()
    metadata.write_text(json.dumps(value), encoding="utf-8")
    receipt = output_ir.with_name(output_ir.stem + "_compile.json")
    artifacts = [
        {
            "filename": file.name,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "size_bytes": file.stat().st_size,
        }
        for file in (output_ir, metadata)
    ]
    receipt.write_text(json.dumps({"artifacts": artifacts}), encoding="utf-8")
    assert capture._output_ir_metadata(output_ir)[0]["outputs"] == ["sum", "argmax"]
    value["outputs"][0]["name"], value["outputs"][1]["name"] = "argmax", "sum"
    metadata.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(click.UsageError, match=r"does not bind compiled_metadata.json"):
        capture._output_ir_metadata(output_ir)
