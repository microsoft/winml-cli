# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import json
import os
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from onnx import ModelProto, TensorProto, checker, helper, load, numpy_helper, save_model

from winml.modelkit.export import InputTensorSpec, WinMLExportConfig
from winml.modelkit.export.cgc import (
    CGCExporter,
    CGCExportResult,
    CGCOptions,
    FoundryToolboxUnavailableError,
    create_foundry_compiler,
)


class _CompilerError(RuntimeError):
    def __init__(
        self,
        result: Enum,
        *,
        message: str = "",
        op_name: str = "",
        file_path: str = "",
    ) -> None:
        super().__init__(message)
        self.result = result
        self.message = message
        self.op_name = op_name
        self.file_path = file_path


@pytest.fixture(autouse=True)
def foundry_api(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Isolate exporter tests from the preview wheel's binding."""
    errors = {
        name: type(name, (_CompilerError,), {})
        for name in (
            "UnsupportedOperationError",
            "MissingExternalDataFileError",
            "ShapeInferenceError",
        )
    }
    api = Mock(
        spec=[
            "CompileOptions",
            "load_library",
            "CompilerError",
            "Result",
            "SourceFormat",
            "Target",
            "SerializationFormat",
            "OverrideDynamicDimsByDimName",
            *errors,
        ],
        CompilerError=_CompilerError,
        Result=Enum(
            "Result",
            [
                "ERROR_UNSUPPORTED_OPERATION",
                "ERROR_MISSING_EXTERNAL_DATA_FILE",
                "ERROR_SHAPE_INFERENCE_FAILED",
            ],
        ),
        CompileOptions=Mock(side_effect=SimpleNamespace),
        **errors,
    )
    monkeypatch.setitem(sys.modules, "_foundry", api)
    return api


@pytest.mark.parametrize("entry_point", ["exporter", "compiler"])
def test_missing_foundry_binding(monkeypatch, entry_point):
    monkeypatch.setitem(sys.modules, "_foundry", None)
    with pytest.raises(FoundryToolboxUnavailableError, match="preview wheels") as captured:
        if entry_point == "exporter":
            CGCExporter(CGCOptions())._convert_to_cgir(Path("source.onnx"))
        else:
            create_foundry_compiler()
    assert isinstance(captured.value.__cause__, ModuleNotFoundError)
    assert captured.value.__cause__.name == "_foundry"


@pytest.mark.parametrize("entry_point", ["exporter", "compiler"])
def test_foundry_dependency_import_error_is_preserved(entry_point):
    error = ModuleNotFoundError("Missing SDK dependency", name="sdk_dependency")
    exporter = CGCExporter(CGCOptions())
    source = Path("source.onnx")
    with (
        patch("builtins.__import__", side_effect=error),
        pytest.raises(ModuleNotFoundError) as captured,
    ):
        if entry_point == "exporter":
            exporter._convert_to_cgir(source)
        else:
            create_foundry_compiler()
    assert captured.value is error


def _make_model() -> ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    weight = numpy_helper.from_array(
        np.array([1.0, 2.0], dtype=np.float32),
        name="weight",
    )
    bias = helper.make_tensor(
        "bias",
        TensorProto.FLOAT,
        [2],
        [0.5, 1.5],
    )
    nodes = [
        helper.make_node("Add", ["input", "weight"], ["hidden"]),
        helper.make_node("Add", ["hidden", "bias"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "test",
        [input_info],
        [output_info],
        initializer=[weight, bias],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_pytorch_export_hides_onnx_intermediate(tmp_path: Path) -> None:
    output = tmp_path / "model.mlir"
    exporter = CGCExporter(CGCOptions())
    intermediate_paths: list[Path] = []
    export_stats = {"nodes": 1}

    def fake_export_onnx(**kwargs):
        intermediate_path = Path(kwargs["output_path"])
        intermediate_path.write_bytes(b"onnx")
        intermediate_paths.append(intermediate_path)
        return export_stats

    with (
        patch(
            "winml.modelkit.export.export_pytorch",
            side_effect=fake_export_onnx,
        ) as export_onnx,
        patch.object(
            exporter,
            "export_onnx",
            return_value=CGCExportResult(input_names=(), output_names=()),
        ) as export_cgc,
    ):
        result = exporter.export_pytorch(
            model=object(),
            output_path=output,
            export_config=WinMLExportConfig(),
            model_id="model-id",
            task="feature-extraction",
            verbose=True,
            enable_reporting=False,
        )

    assert result.export_stats is export_stats
    assert result.input_names == ()
    assert result.output_names == ()
    export_onnx.assert_called_once()
    export_cgc.assert_called_once_with(
        model=intermediate_paths[0],
        output_path=output,
    )
    assert intermediate_paths[0].name == "model.onnx"
    assert not intermediate_paths[0].parent.exists()


def test_pytorch_export_preserves_required_patcher_arguments(tmp_path, monkeypatch):
    from transformers import VitPoseBackboneConfig, VitPoseConfig, VitPoseForPoseEstimation

    backbone = VitPoseBackboneConfig(
        image_size=[64, 48],
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_experts=2,
        part_features=8,
    )
    model = VitPoseForPoseEstimation(VitPoseConfig(backbone_config=backbone))
    config = WinMLExportConfig(
        input_names_=["pixel_values"], input_shape_=(1, backbone.num_channels, *backbone.image_size)
    )
    exporter = CGCExporter(CGCOptions())
    monkeypatch.setattr("winml.modelkit.export.cgc.exporter._supports_compile_torch", lambda: True)
    with (
        patch("winml.modelkit.export.export_pytorch") as export_onnx,
        patch.object(
            exporter, "export_onnx", return_value=CGCExportResult(input_names=(), output_names=())
        ) as convert,
    ):
        exporter.export_pytorch(
            model=model,
            output_path=tmp_path / "pose.mlir",
            export_config=config,
            model_id="local",
            task="keypoint-detection",
            verbose=False,
            enable_reporting=False,
        )

    export_onnx.assert_called_once()
    assert export_onnx.call_args.kwargs["model"] is model
    convert.assert_called_once()


def test_direct_export_freezes_dimensions_without_filling_missing_shapes(tmp_path, monkeypatch):
    import torch

    class Scale(torch.nn.Module):
        def forward(self, values, scale, bias=None):
            return values * scale if bias is None else values * scale + bias

    examples = {"values": torch.rand(2, 3), "scale": torch.rand(())}
    batch, width = examples["values"].shape
    config = WinMLExportConfig(
        batch_size=batch,
        input_tensors=[
            InputTensorSpec(name="values", shape=("batch", width)),
            InputTensorSpec(name="scale", shape=tuple(examples["scale"].shape)),
            InputTensorSpec(name="bias"),
        ],
    )

    def compile_torch(module, *, example_kwargs, options, weights_path, serialization_format):
        assert {k: v.shape for k, v in example_kwargs.items()} == {
            k: v.shape for k, v in examples.items()
        }
        return b"module { cgc.test }"

    monkeypatch.setitem(sys.modules, "_foundry.fx", SimpleNamespace(compile_torch=compile_torch))
    exporter = CGCExporter(CGCOptions(freeze_dims=f"batch={batch}"))
    with patch("winml.modelkit.export.cgc.foundry.find_foundry_toolbox"):
        result = exporter.export_pytorch(
            model=Scale(),
            output_path=tmp_path / "model.mlir",
            export_config=config,
            model_id="local",
            task=None,
            verbose=False,
            enable_reporting=False,
        )
    assert result.input_names == tuple(examples)


def test_direct_export_rejects_axis_for_missing_shape(tmp_path):
    import torch

    config = WinMLExportConfig(
        input_tensors=[InputTensorSpec(name="input")], dynamic_axes={"input": {0: "batch_size"}}
    )
    with pytest.raises(ValueError, match="Invalid axis"):
        CGCExporter(CGCOptions())._try_export_pytorch_direct(
            model=torch.nn.Identity(),
            output_path=tmp_path / "model.mlir",
            export_config=config,
            task=None,
            enable_reporting=False,
        )


@pytest.mark.parametrize("external", [False, True])
def test_direct_export_stages_weights_in_both_modes(tmp_path, monkeypatch, foundry_api, external):
    import torch
    from safetensors.torch import load_file, save_file

    model = torch.nn.Linear(3, 2)
    output = tmp_path / "model.mlir"
    config = WinMLExportConfig(input_shape_=(1, model.in_features))
    exporter = CGCExporter(CGCOptions(external_weights=external))
    dll = tmp_path / "FoundryToolbox.dll"
    staged = []

    def compile_torch(module, *, example_kwargs, options, weights_path, serialization_format):
        foundry_api.load_library.assert_called_once_with(dll)
        assert options.target == foundry_api.Target.DXCGC
        assert options.enable_lazy_external_data is external
        assert serialization_format == foundry_api.SerializationFormat.TEXT
        assert module(**example_kwargs).shape == (1, model.out_features)
        save_file(module.state_dict(), weights_path)
        staged.append(weights_path)
        return b"module { cgc.test }"

    monkeypatch.setitem(sys.modules, "_foundry.fx", SimpleNamespace(compile_torch=compile_torch))
    with (
        patch("winml.modelkit.export.cgc.foundry.find_foundry_toolbox", return_value=dll),
        patch("winml.modelkit.export.export_pytorch") as onnx_export,
    ):
        exporter.export_pytorch(
            model=model,
            output_path=output,
            export_config=config,
            model_id="model-id",
            task=None,
            verbose=False,
            enable_reporting=False,
        )

    onnx_export.assert_not_called()
    (weights,) = staged
    assert not weights.exists()
    assert set(tmp_path.iterdir()) == set(exporter.output_artifacts(output))
    if external:
        torch.testing.assert_close(load_file(tmp_path / weights.name), dict(model.state_dict()))


class _MlirModule:
    def __init__(self, serialized: bytes) -> None:
        self.serialized = serialized

    def serialize(self, format: object) -> bytes:
        from _foundry import SerializationFormat

        assert format == SerializationFormat.TEXT
        return self.serialized


class _ExternalMlirCompiler:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def compile_file(self, _source, options):
        if options.output_data_file is not None:
            Path(options.output_data_file).write_bytes(b"new weights")
        return _MlirModule(b"module { cgc.test }")


@pytest.mark.parametrize(
    ("output_name", "weights_name", "alias"),
    [
        ("source.onnx", "params.bin", None),
        ("model.mlir", "model.mlir", None),
        ("model.mlir", "model.mlir.data", None),
        ("model.mlir", "model_metadata.json", None),
        ("model.mlir", "params.bin", "source.onnx"),
        ("model.mlir", "params.bin", "params.bin"),
    ],
)
def test_export_rejects_input_collisions(tmp_path, output_name, weights_name, alias):
    source = tmp_path / "source.onnx"
    output = tmp_path / output_name
    save_model(
        _make_model(), source, save_as_external_data=True, location=weights_name, size_threshold=0
    )
    if alias is not None:
        output.hardlink_to(tmp_path / alias)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    with (
        patch("winml.modelkit.export.cgc.exporter.create_foundry_compiler", _ExternalMlirCompiler),
        pytest.raises(ValueError, match="overlaps"),
    ):
        CGCExporter(CGCOptions(external_weights=True)).export_onnx(source, output)

    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
    checker.check_model(str(source))


def test_export_protects_sparse_weights(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    save_model(
        _make_model(), source, save_as_external_data=True, location=output.name, size_threshold=0
    )
    model = load(source, load_external_data=False)
    weight = model.graph.initializer.pop(0)
    indices = numpy_helper.from_array(np.arange(weight.dims[0], dtype=np.int64))
    model.graph.sparse_initializer.append(helper.make_sparse_tensor(weight, indices, weight.dims))
    save_model(model, source)
    checker.check_model(str(source))
    original = output.read_bytes()

    with (
        patch("winml.modelkit.export.cgc.exporter.create_foundry_compiler", _ExternalMlirCompiler),
        pytest.raises(ValueError, match="overlaps"),
    ):
        CGCExporter(CGCOptions()).export_onnx(source, output)

    assert output.read_bytes() == original


@pytest.mark.parametrize("lexical", [True, False])
def test_export_protects_nested_weights_after_parent_traversal(tmp_path, monkeypatch, lexical):
    graphs = tmp_path / "graphs"
    inner = graphs / "inner"
    inner.mkdir(parents=True)
    graph = graphs / "source.onnx"
    location = "weights/model.mlir"
    resolved_weights = graphs / location
    lexical_weights = tmp_path / location
    resolved_weights.parent.mkdir()
    lexical_weights.parent.mkdir()

    model = _make_model()
    weight = model.graph.initializer.pop(0)
    constant = helper.make_node("Constant", [], ["value"], value=weight)
    value = helper.make_tensor_value_info("value", weight.data_type, weight.dims)
    branch = helper.make_graph([constant], "branch", [], [value])
    model.graph.input.append(helper.make_tensor_value_info("condition", TensorProto.BOOL, []))
    model.graph.node.insert(
        0,
        helper.make_node(
            "If", ["condition"], [weight.name], then_branch=branch, else_branch=branch
        ),
    )
    save_model(
        model,
        graph,
        save_as_external_data=True,
        convert_attribute=True,
        location=location,
        size_threshold=0,
    )
    checker.check_model(str(graph))
    lexical_weights.write_bytes(resolved_weights.read_bytes())

    if os.name == "nt":
        # Windows collapses .. before opening the graph. Simulate ONNX's lexical base.
        source = graph
        abspath = os.path.abspath

        def graph_abspath(path):
            if os.fspath(path) == str(graph):
                return str(tmp_path / graph.name)
            return abspath(path)

        monkeypatch.setattr(os.path, "abspath", graph_abspath)
    else:
        link = tmp_path / "link"
        link.symlink_to(inner, target_is_directory=True)
        source = link / ".." / graph.name

    original = {path: path.read_bytes() for path in (graph, lexical_weights, resolved_weights)}
    with (
        patch("winml.modelkit.export.cgc.exporter.create_foundry_compiler", _ExternalMlirCompiler),
        pytest.raises(ValueError, match="overlaps"),
    ):
        CGCExporter(CGCOptions()).export_onnx(
            source, lexical_weights if lexical else resolved_weights
        )

    for path, contents in original.items():
        assert path.read_bytes() == contents


def test_export_protects_lexically_normalized_weight_location(tmp_path, monkeypatch):
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    save_model(
        _make_model(), source, save_as_external_data=True, location=output.name, size_threshold=0
    )
    original = output.read_bytes()
    model = load(source, load_external_data=False)
    relative = f"link/../{output.name}"
    for entry in model.graph.initializer[0].external_data:
        if entry.key == "location":
            entry.value = relative
    save_model(model, source)

    inner = tmp_path / "other" / "inner"
    inner.mkdir(parents=True)
    if os.name == "nt":
        # Simulate POSIX symlink traversal for the unnormalized weight path.
        resolve = Path.resolve

        def resolve_location(path, *args, **kwargs):
            if path == tmp_path / relative:
                return inner.parent / output.name
            return resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve_location)
    else:
        (tmp_path / "link").symlink_to(inner, target_is_directory=True)

    with (
        patch("winml.modelkit.export.cgc.exporter.create_foundry_compiler", _ExternalMlirCompiler),
        pytest.raises(ValueError, match="overlaps"),
    ):
        CGCExporter(CGCOptions()).export_onnx(source, output)
    assert output.read_bytes() == original


def test_export_ignores_stale_location_on_inline_tensor(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    model = _make_model()
    weight = model.graph.initializer[0]
    weight.data_location = TensorProto.DEFAULT
    weight.external_data.add(key="location", value=output.name)
    save_model(model, source)
    original = source.read_bytes()

    with patch("winml.modelkit.export.cgc.exporter.create_foundry_compiler", _ExternalMlirCompiler):
        CGCExporter(CGCOptions()).export_onnx(source, output)

    assert output.is_file()
    assert source.read_bytes() == original


@pytest.mark.parametrize("external_source", [False, True])
def test_external_mlir_overwrite_replaces_sidecar(tmp_path: Path, external_source: bool) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    sidecar = output.with_name(f"{output.name}.data")
    metadata = tmp_path / "model_metadata.json"
    save_model(
        _make_model(),
        source,
        save_as_external_data=external_source,
        location="params.bin",
        size_threshold=0,
    )
    original = {path: path.read_bytes() for path in tmp_path.iterdir()}
    sidecar.write_bytes(b"old weights")

    with patch(
        "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
        return_value=_ExternalMlirCompiler(),
    ):
        CGCExporter(CGCOptions(external_weights=True)).export(
            source,
            output,
        )

    for path, contents in original.items():
        assert path.read_bytes() == contents
    assert output.read_text(encoding="utf-8") == "module { cgc.test }"
    assert sidecar.read_bytes() == b"new weights"
    assert json.loads(metadata.read_text(encoding="utf-8"))["format"] == "cgc-input-ir"


def test_external_mlir_failure_preserves_existing_bundle(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    sidecar = output.with_name(f"{output.name}.data")
    metadata = tmp_path / "model_metadata.json"
    save_model(_make_model(), str(source))
    output.write_text("old mlir", encoding="utf-8")
    sidecar.write_bytes(b"old weights")
    metadata.write_text("old metadata", encoding="utf-8")
    exporter = CGCExporter(CGCOptions(external_weights=True))

    with (
        patch(
            "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
            return_value=_ExternalMlirCompiler(),
        ),
        patch.object(
            exporter,
            "_write_io_metadata",
            side_effect=RuntimeError("metadata write failed"),
        ),
        pytest.raises(RuntimeError, match="metadata write failed"),
    ):
        exporter.export(source, output)

    assert output.read_text(encoding="utf-8") == "old mlir"
    assert sidecar.read_bytes() == b"old weights"
    assert metadata.read_text(encoding="utf-8") == "old metadata"


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("weights_mode", ["external", "absent", "embedded"])
@pytest.mark.parametrize("failure", [None, "backup", "weights", "metadata", "model"])
def test_mlir_bundle_publication(
    tmp_path: Path,
    monkeypatch,
    existing: bool,
    weights_mode: str,
    failure: str | None,
) -> None:
    source = tmp_path / "source.onnx"
    model = _make_model()
    save_model(model, source)
    original_source = source.read_bytes()
    output = tmp_path / "model.mlir"
    exporter = CGCExporter(CGCOptions(external_weights=weights_mode != "embedded"))

    class Compiler(_ExternalMlirCompiler):
        def compile_file(self, source_path, options):
            data_path = options.output_data_file
            if data_path is not None and weights_mode == "external":
                Path(data_path).write_bytes(source_path.read_bytes())
            return _MlirModule(b"module { cgc.test }")

    monkeypatch.setattr(
        "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
        Compiler,
    )
    if existing:
        exporter.export_onnx(source, output)
        if weights_mode == "absent":
            output.with_name(f"{output.name}.data").write_bytes(original_source)
    artifacts = exporter.output_artifacts(output)
    before = {path.name: path.read_bytes() for path in artifacts if path.exists()}
    model.graph.input[0].name = "updated_input"
    model.graph.node[0].input[0] = "updated_input"
    save_model(model, source)
    updated_source = source.read_bytes()
    expected_dir = tmp_path / "expected"
    exporter.export_onnx(source, expected_dir / output.name)
    expected = {
        path.name: path.read_bytes()
        for path in exporter.output_artifacts(expected_dir / output.name)
        if path.exists()
    }
    real_replace = Path.replace
    failure_names = {
        "weights": "model.mlir.data",
        "metadata": "model_metadata.json",
        "model": "model.mlir",
    }
    triggered = False

    def fail_once(path, target):
        nonlocal triggered
        target = Path(target)
        is_backup = path.parent == tmp_path and target.parent.name == "backup"
        is_publication = target.parent == tmp_path and path.name == target.name
        if not triggered and (
            (failure == "backup" and is_backup and path.name == output.name)
            or (is_publication and target.name == failure_names.get(failure))
        ):
            triggered = True
            raise PermissionError("publication probe")
        return real_replace(path, target)

    should_fail = (
        failure in ("metadata", "model")
        or (failure == "backup" and existing)
        or (failure == "weights" and weights_mode == "external")
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", fail_once)
        if should_fail:
            with pytest.raises(PermissionError, match="publication probe"):
                exporter.export_onnx(source, output)
        else:
            exporter.export_onnx(source, output)
    after = {path.name: path.read_bytes() for path in artifacts if path.exists()}
    assert triggered == should_fail
    assert after == (before if should_fail else expected)
    assert source.read_bytes() == updated_source
    assert not list(tmp_path.glob(".model.mlir.*"))


def test_export_prints_progress(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    save_model(_make_model(), str(source))

    with patch(
        "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
        return_value=_ExternalMlirCompiler(),
    ):
        CGCExporter(CGCOptions()).export(source, output)

    console_output = capsys.readouterr().out
    assert "ONNX to CGC export process" in console_output
    assert "Input:" in console_output
    assert "Output:" in console_output
    assert "Format: CGC MLIR" in console_output
    assert "Done: CGC export complete" in console_output


@pytest.mark.parametrize(
    ("options", "expected_names"),
    [
        (CGCOptions(), ("model.mlir", "model_metadata.json")),
        (
            CGCOptions(external_weights=True),
            ("model.mlir", "model.mlir.data", "model_metadata.json"),
        ),
    ],
)
def test_output_artifacts_depend_only_on_external_weights(
    tmp_path: Path,
    options: CGCOptions,
    expected_names: tuple[str, ...],
) -> None:
    artifacts = CGCExporter(options).output_artifacts(tmp_path / "model.mlir")
    assert tuple(path.name for path in artifacts) == expected_names


@pytest.mark.parametrize("dimension", ["batch_size", "batch", "batchSize", 1, 4])
@pytest.mark.parametrize("explicit", ["", "batch_size=3", "seq=128"])
def test_auto_freeze_matches_input_symbol_and_preserves_options(tmp_path, dimension, explicit):
    model = _make_model()
    model.graph.input[0].CopyFrom(
        helper.make_tensor_value_info("input", TensorProto.FLOAT, [dimension, 2]),
    )
    source = tmp_path / "source.onnx"
    save_model(model, source)
    exporter = CGCExporter(CGCOptions(freeze_dims=explicit))
    with patch.object(exporter, "_export_mlir") as convert:
        if (
            isinstance(dimension, str)
            and dimension != "batch_size"
            and dimension not in exporter._freeze_dims
        ):
            with pytest.raises(ValueError, match="Unresolved dynamic input") as error:
                exporter.export_onnx(source, tmp_path / "model.mlir")
            assert f"{dimension}=<{dimension}>" in str(error.value)
            convert.assert_not_called()
        else:
            exporter.export_onnx(source, tmp_path / "model.mlir")
            convert.assert_called_once()
        if explicit:
            name, size = explicit.split("=")
            expected = {name: int(size)}
            if name != "batch_size" and dimension == "batch_size":
                expected["batch_size"] = 1
            assert exporter._freeze_dims == expected
        else:
            assert exporter._freeze_dims == ({"batch_size": 1} if dimension == "batch_size" else {})
        save_model(_make_model(), source)
        exporter.export_onnx(source, tmp_path / "static.mlir")
        if explicit:
            name, size = explicit.split("=")
            assert exporter._freeze_dims == {name: int(size)}
        else:
            assert exporter._freeze_dims == {}


@pytest.mark.parametrize("complete", [False, True])
def test_dynamic_input_diagnostic_preserves_explicit_overrides(tmp_path, capsys, complete):
    model = _make_model()
    shape = ["batch_size", "height", "width"]
    model.graph.input[0].CopyFrom(
        helper.make_tensor_value_info("input", TensorProto.FLOAT, shape),
    )
    source = tmp_path / "source.onnx"
    save_model(model, source)
    before = source.read_bytes()
    overrides = dict(zip(shape[:2], (2, 5), strict=True))
    if complete:
        overrides[shape[2]] = 7
    exporter = CGCExporter(
        CGCOptions(
            freeze_dims=",".join(f"{name}={size}" for name, size in overrides.items()),
        )
    )
    with patch.object(exporter, "_export_mlir") as convert:
        if complete:
            exporter.export_onnx(source, tmp_path / "model.mlir")
            convert.assert_called_once()
        else:
            with pytest.raises(ValueError) as error:
                exporter.export_onnx(source, tmp_path / "model.mlir")
            message = str(error.value)
            assert f"{shape[2]!r} - input {model.graph.input[0].name!r}, axis 2" in message
            assert (
                f'--cgc-options "freeze-dims={exporter.options.freeze_dims},'
                f'{shape[2]}=<{shape[2]}>"'
            ) in message
            convert.assert_not_called()
    assert exporter._freeze_dims == overrides
    assert "Automatically freezing" not in capsys.readouterr().out
    assert source.read_bytes() == before


@pytest.mark.parametrize("shape", [None, [None, 2], [-1, 2]])
def test_unnamed_dynamic_input_is_left_to_compiler(tmp_path, shape):
    model = _make_model()
    model.graph.input[0].CopyFrom(
        helper.make_tensor_value_info("input", TensorProto.FLOAT, shape),
    )
    source = tmp_path / "source.onnx"
    save_model(model, source)
    exporter = CGCExporter(CGCOptions())
    compiler_error = RuntimeError("Native compiler diagnostic")
    with (
        patch.object(exporter, "_export_mlir", side_effect=compiler_error) as convert,
        pytest.raises(RuntimeError) as error,
    ):
        exporter.export_onnx(source, tmp_path / "model.mlir")
    assert error.value is compiler_error
    convert.assert_called_once()


def test_auto_freeze_warning(tmp_path, capsys):
    model = _make_model()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch_size"
    source = tmp_path / "source.onnx"
    save_model(model, source)
    exporter = CGCExporter(CGCOptions())
    with patch.object(exporter, "_export_mlir") as convert:
        exporter.export_onnx(source, tmp_path / "model.mlir")
    convert.assert_called_once()
    assert "Warning: Automatically freezing" in capsys.readouterr().out


@pytest.mark.parametrize("location", ["output", "value_info", "initializer"])
def test_auto_freeze_ignores_non_input_symbols(tmp_path, location):
    model = _make_model()
    value = helper.make_tensor_value_info("weight", TensorProto.FLOAT, ["batch_size"])
    if location == "initializer":
        model.graph.input.append(value)
    else:
        getattr(model.graph, location).append(value)
    source = tmp_path / "source.onnx"
    save_model(model, source)
    exporter = CGCExporter(CGCOptions())
    with patch.object(exporter, "_export_mlir"):
        exporter.export_onnx(source, tmp_path / "model.mlir")
    assert exporter._freeze_dims == {}


def test_freeze_dims_are_forwarded_to_foundry(tmp_path: Path, foundry_api) -> None:
    source = tmp_path / "source.onnx"
    output = tmp_path / "model.mlir"
    save_model(_make_model(), str(source))

    class FakeCompiler(_ExternalMlirCompiler):
        def compile_file(self, source_path, options):
            assert options.passes == [
                foundry_api.OverrideDynamicDimsByDimName.return_value,
            ]
            return super().compile_file(source_path, options)

    with patch(
        "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
        return_value=FakeCompiler(),
    ):
        CGCExporter(CGCOptions(freeze_dims="batch=1,seq=128")).export_onnx(source, output)
    foundry_api.OverrideDynamicDimsByDimName.assert_called_once_with({"batch": 1, "seq": 128})


@pytest.mark.parametrize(
    "freeze_dims",
    ["batch", "=1", "batch=x", "batch=0", "batch=1,batch=2"],
)
def test_invalid_freeze_dims_are_rejected(freeze_dims: str) -> None:
    with pytest.raises(ValueError, match="freeze-dims"):
        CGCExporter(CGCOptions(freeze_dims=freeze_dims))


@pytest.mark.parametrize(
    ("error_type", "result_name", "details", "expected"),
    [
        (
            "UnsupportedOperationError",
            "ERROR_UNSUPPORTED_OPERATION",
            {"message": "Operation is not registered.", "op_name": "com.example.CustomOp"},
            "ONNX operator 'com.example.CustomOp' is not supported.",
        ),
        (
            "MissingExternalDataFileError",
            "ERROR_MISSING_EXTERNAL_DATA_FILE",
            {"message": "File does not exist.", "file_path": "weights/model.data"},
            "ONNX external weights file was not found: 'weights/model.data'.",
        ),
        (
            "ShapeInferenceError",
            "ERROR_SHAPE_INFERENCE_FAILED",
            {"message": "Could not infer output shape."},
            "--cgc-options freeze-dims=batch=1,seq=128",
        ),
    ],
)
def test_exporter_formats_foundry_diagnostics(
    foundry_api,
    error_type: str,
    result_name: str,
    details: dict[str, str],
    expected: str,
) -> None:
    error = getattr(foundry_api, error_type)(
        getattr(foundry_api.Result, result_name),
        **details,
    )
    with (
        patch(
            "winml.modelkit.export.cgc.exporter.create_foundry_compiler",
            side_effect=error,
        ),
        pytest.raises(RuntimeError) as captured,
    ):
        CGCExporter(CGCOptions())._convert_to_cgir(Path("source.onnx"))
    assert captured.value.__cause__ is error
    message = str(captured.value)

    assert f"[{error.result.name}]" in message
    assert error.message in message
    assert expected in message
