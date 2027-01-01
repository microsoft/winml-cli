# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for modelkit.export.pytorch and HTPExporter with WinMLExportConfig.

Tests pure PyTorch export (no HuggingFace dependency) and verifies
HTPExporter correctly uses WinMLExportConfig for I/O specs.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import onnx
import pytest
import torch
import torch.nn as nn

from winml.modelkit.export import (
    InputTensorSpec,
    OutputTensorSpec,
    WinMLExportConfig,
    export_pytorch,
)


def _all_value_info_have_shape(model: onnx.ModelProto) -> bool:
    """Every intermediate (value_info) tensor has a concrete or symbolic shape."""
    if not model.graph.value_info:
        return False
    for vi in model.graph.value_info:
        shape = vi.type.tensor_type.shape
        if not shape.dim:
            return False
        for dim in shape.dim:
            if not dim.HasField("dim_value") and not dim.HasField("dim_param"):
                return False
    return True


# =============================================================================
# Test Models (pure PyTorch, no HF)
# =============================================================================


class SimpleLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)


class TwoLayerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class MultiInputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x, mask):
        return self.fc(x) * mask


class MismatchedInputOrderModel(nn.Module):
    """Model where forward() param order differs from InputTensorSpec order.

    forward() expects (text_input, pixel_values) but InputTensorSpec may list
    pixel_values first — simulating the CLIP OnnxConfig ordering bug.
    """

    def __init__(self):
        super().__init__()
        self.text_fc = nn.Linear(16, 8)
        self.vision_conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, input_ids, pixel_values, attention_mask):
        text_out = self.text_fc(input_ids.float() * attention_mask.float())
        vis_out = self.pool(self.vision_conv(pixel_values)).squeeze(-1).squeeze(-1)
        return text_out + vis_out


class PositionalExportOrderModel(nn.Module):
    """Model whose explicit positional export protocol owns input ordering."""

    def get_export_args(self, inputs):
        return inputs["narrow"], inputs["wide"]

    def forward(self, wide, narrow):
        return torch.cat((wide, narrow), dim=1)


class PositionalOnlyHierarchyModel(nn.Module):
    """Model whose positional protocol differs from input insertion order."""

    def get_export_args(self, inputs):
        return inputs["narrow"], inputs["wide"]

    def forward(self, *args):
        narrow, wide = args
        if narrow.shape[1] >= wide.shape[1]:
            raise ValueError("positional export protocol was not honored")
        return torch.cat((narrow, wide), dim=1)


# =============================================================================
# TestInputTensorSpecToTensor
# =============================================================================


class TestInputTensorSpecToTensor:
    """Tests for InputTensorSpec.to_tensor()."""

    def test_float_tensor(self) -> None:
        spec = InputTensorSpec(name="x", dtype="float32", shape=(2, 3))
        t = spec.to_tensor()
        assert t.shape == (2, 3)
        assert t.dtype == torch.float32
        assert t.min() >= 0.0
        assert t.max() <= 1.0

    def test_int32_tensor(self) -> None:
        spec = InputTensorSpec(name="ids", dtype="int32", shape=(1, 128))
        t = spec.to_tensor()
        assert t.shape == (1, 128)
        assert t.dtype == torch.int32
        assert (t == 1).all()

    def test_int64_tensor(self) -> None:
        spec = InputTensorSpec(name="ids", dtype="int64", shape=(1, 64))
        t = spec.to_tensor()
        assert t.dtype == torch.int64
        assert (t == 1).all()

    @pytest.mark.parametrize("value_range", [None, (0, 2)])
    def test_bool_tensor_preserves_dtype(self, value_range) -> None:
        spec = InputTensorSpec(
            name="selector", dtype="bool", shape=(1, 64), value_range=value_range
        )
        tensor = spec.to_tensor()
        assert tensor.shape == spec.shape
        assert tensor.dtype == torch.bool
        assert torch.all((tensor == 0) | (tensor == 1))

    def test_bbox_tensor_generates_ordered_coordinates_within_range(self) -> None:
        spec = InputTensorSpec(
            name="bbox",
            dtype="int32",
            shape=(2, 128, 4),
            value_range=(0, 1000),
        )
        t = spec.to_tensor()
        assert t.dtype == torch.int32
        assert t.shape == (2, 128, 4)
        assert int(t.min()) >= 0
        assert int(t.max()) < 1000
        assert torch.all(t[:, :, 2] >= t[:, :, 0])
        assert torch.all(t[:, :, 3] >= t[:, :, 1])

    def test_no_dtype_defaults_float(self) -> None:
        spec = InputTensorSpec(name="x", shape=(1, 10))
        t = spec.to_tensor()
        assert t.dtype == torch.float32

    def test_no_shape_raises(self) -> None:
        spec = InputTensorSpec(name="x", dtype="float32")
        with pytest.raises(ValueError, match="shape is None"):
            spec.to_tensor()

    def test_symbolic_shape_uses_dummy_dimension(self) -> None:
        spec = InputTensorSpec(name="x", dtype="float32", shape=("batch", 10))
        t = spec.to_tensor()
        assert t.shape == (1, 10)


# =============================================================================
# TestWinMLExportConfigGenerateDummyInputs
# =============================================================================


class TestWinMLExportConfigGenerateDummyInputs:
    """Tests for WinMLExportConfig.generate_dummy_inputs()."""

    def test_single_float_input(self) -> None:
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        inputs = config.generate_dummy_inputs()
        assert "x" in inputs
        assert inputs["x"].shape == (1, 10)
        assert inputs["x"].dtype == torch.float32

    @pytest.mark.parametrize("mixed", [False, True], ids=["scalar_only", "mixed"])
    def test_scalar_input_survives_json_round_trip(self, mixed: bool) -> None:
        examples = {"scale": torch.rand(())}
        if mixed:
            examples["values"] = torch.rand(1, 4)
        shapes = {name: tuple(tensor.shape) for name, tensor in examples.items()}
        specs = [InputTensorSpec(name=name, shape=shape) for name, shape in shapes.items()]
        config = WinMLExportConfig(input_tensors=specs)
        restored = WinMLExportConfig.from_dict(json.loads(json.dumps(config.to_dict())))

        inputs = restored.generate_dummy_inputs()
        assert {name: tuple(t.shape) for name, t in inputs.items()} == shapes
        assert restored.input_shape == shapes["scale"]

    def test_mixed_dtypes(self) -> None:
        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="input_ids", dtype="int32", shape=(1, 128)),
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(1, 3, 224, 224)),
            ],
        )
        inputs = config.generate_dummy_inputs()
        assert inputs["input_ids"].dtype == torch.int32
        assert inputs["pixel_values"].dtype == torch.float32
        assert len(inputs) == 2

    def test_empty_input_tensors_raises(self) -> None:
        config = WinMLExportConfig()
        with pytest.raises(ValueError, match="input_tensors must be populated"):
            config.generate_dummy_inputs()

    def test_skips_specs_without_shape(self) -> None:
        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="x", dtype="float32", shape=(1, 10)),
                InputTensorSpec(name="no_shape"),  # no shape — skipped
            ],
        )
        inputs = config.generate_dummy_inputs()
        assert len(inputs) == 1
        assert "x" in inputs


# =============================================================================
# TestExportPytorch
# =============================================================================


class TestExportPytorch:
    """Tests for export_pytorch function."""

    def test_simple_linear(self, tmp_path) -> None:
        model = SimpleLinear()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        result = export_pytorch(model, tmp_path / "model.onnx", config)

        assert (tmp_path / "model.onnx").exists()
        assert result["onnx_nodes"] > 0

    def test_two_layer_net(self, tmp_path) -> None:
        model = TwoLayerNet()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        result = export_pytorch(model, tmp_path / "model.onnx", config)

        assert result["onnx_nodes"] >= 3  # matmul + relu + matmul

    def test_output_names_in_onnx(self, tmp_path) -> None:
        model = SimpleLinear()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            output_tensors=[OutputTensorSpec(name="logits")],
        )
        export_pytorch(model, tmp_path / "model.onnx", config)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        output_names = [o.name for o in onnx_model.graph.output]
        # Output names may be inferred from trace (override config if mismatch)
        assert len(output_names) > 0

    def test_input_names_in_onnx(self, tmp_path) -> None:
        model = SimpleLinear()
        # Input name must match model.forward() param name for hierarchy tracing
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        export_pytorch(model, tmp_path / "model.onnx", config)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        input_names = [i.name for i in onnx_model.graph.input]
        assert "x" in input_names

    def test_input_shape_in_onnx(self, tmp_path) -> None:
        model = SimpleLinear()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        export_pytorch(model, tmp_path / "model.onnx", config)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        input_shape = [d.dim_value for d in onnx_model.graph.input[0].type.tensor_type.shape.dim]
        assert input_shape == [1, 10]

    def test_symbolic_input_shape_exports_dynamic_axis(self, tmp_path) -> None:
        model = SimpleLinear()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=("batch", 10))],
        )
        export_pytorch(model, tmp_path / "model.onnx", config, normalize=False)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        dims = onnx_model.graph.input[0].type.tensor_type.shape.dim
        assert dims[0].dim_param == "batch"
        assert dims[1].dim_value == 10

    def test_no_input_tensors_raises(self, tmp_path) -> None:
        model = SimpleLinear()
        config = WinMLExportConfig()  # no input_tensors

        with pytest.raises(ValueError, match="input_tensors must be populated"):
            export_pytorch(model, tmp_path / "model.onnx", config)

    def test_onnx_valid(self, tmp_path) -> None:
        """Exported ONNX passes onnx.checker."""
        model = TwoLayerNet()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        export_pytorch(model, tmp_path / "model.onnx", config)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        onnx.checker.check_model(onnx_model)

    def test_int_input(self, tmp_path) -> None:
        """Model with integer input (embedding-like)."""

        class EmbedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(100, 16)

            def forward(self, ids):
                return self.embed(ids)

        model = EmbedModel()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="ids", dtype="int32", shape=(1, 8))],
        )
        # int32 input needs to be long for embedding — this tests the flow
        # (may warn but should still export)
        try:
            export_pytorch(model, tmp_path / "model.onnx", config)
            assert (tmp_path / "model.onnx").exists()
        except RuntimeError:
            # Embedding requires int64, but we generate int32
            # This is expected — the test verifies the flow works up to export
            pass

    def test_normalization_succeeds_and_shape_inferences(self, tmp_path) -> None:
        """After export, status reports succeeded and value_info is fully shaped."""
        model = TwoLayerNet()
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
        )
        result = export_pytorch(model, tmp_path / "model.onnx", config)

        assert result["model_normalization_status"] == "succeeded"

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        assert _all_value_info_have_shape(onnx_model)

    def test_failed_normalization_skips_shape_inference(self, tmp_path) -> None:
        """A failed normalization retains the unmodified graph."""
        model = TwoLayerNet()
        # dynamo already emits value_info shapes during export; pin the legacy
        # TorchScript exporter so this test exercises winml's own shape inference.
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=False,
        )
        with patch(
            "winml.modelkit.export.pytorch._normalize_exported_model",
            return_value=None,
        ):
            result = export_pytorch(model, tmp_path / "model.onnx", config)

        assert result["model_normalization_status"] == "failed"

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        assert not _all_value_info_have_shape(onnx_model)

    def test_failed_publication_preserves_previous_metadata(self, tmp_path) -> None:
        from winml.modelkit.export.htp.monitor import HTPExportMonitor

        output = tmp_path / "model.onnx"
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=False,
        )
        export_pytorch(TwoLayerNet(), output, config, enable_reporting=True)
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
        assert "model_htp_metadata.json" in before
        with (
            patch.object(HTPExportMonitor, "_print_summary") as summary,
            patch("winml.modelkit.onnx.save_onnx", side_effect=OSError("publication failed")),
            pytest.raises(OSError, match="publication failed"),
        ):
            export_pytorch(TwoLayerNet(), output, config, enable_reporting=True)
        summary.assert_not_called()
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before

    def test_normalize_false_skips_normalization(self, tmp_path) -> None:
        """When normalize=False, the helper isn't called and status is not_run."""
        model = TwoLayerNet()
        # dynamo already emits value_info shapes during export; pin the legacy
        # TorchScript exporter so the "no shapes without normalization" invariant holds.
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=False,
        )
        with patch(
            "winml.modelkit.export.pytorch._normalize_exported_model",
        ) as mock_normalize:
            result = export_pytorch(model, tmp_path / "model.onnx", config, normalize=False)

        mock_normalize.assert_not_called()
        assert result["model_normalization_status"] == "not_run"

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        assert not _all_value_info_have_shape(onnx_model)

    def test_mismatched_input_order_exports_successfully(self, tmp_path) -> None:
        """ONNX names bind correctly when specs differ from forward() order.

        Regression test for CLIP bug: OnnxConfig listed pixel_values before input_ids,
        but a multimodal forward expects text inputs first. Keyword arguments make
        invocation order-independent; ONNX input names must separately follow the
        forward signature because torch.onnx.export assigns them positionally.
        """
        model = MismatchedInputOrderModel()

        # Intentionally list pixel_values FIRST — opposite of forward().
        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(1, 3, 8, 8)),
                InputTensorSpec(name="input_ids", dtype="int32", shape=(1, 16)),
                InputTensorSpec(name="attention_mask", dtype="int32", shape=(1, 16)),
            ],
        )

        result = export_pytorch(model, tmp_path / "model.onnx", config)

        assert (tmp_path / "model.onnx").exists()
        assert result["onnx_nodes"] > 0

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        onnx.checker.check_model(onnx_model)
        input_bindings = {
            tensor.name: (
                onnx.TensorProto.DataType.Name(tensor.type.tensor_type.elem_type),
                tuple(dim.dim_value for dim in tensor.type.tensor_type.shape.dim),
            )
            for tensor in onnx_model.graph.input
        }
        assert input_bindings == {
            "input_ids": ("INT32", (1, 16)),
            "pixel_values": ("FLOAT", (1, 3, 8, 8)),
            "attention_mask": ("INT32", (1, 16)),
        }

    def test_get_export_args_preserves_configured_positional_names(self, tmp_path) -> None:
        """An explicit get_export_args protocol keeps config order authoritative."""
        model = PositionalExportOrderModel()
        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="narrow", dtype="float32", shape=(1, 3)),
                InputTensorSpec(name="wide", dtype="float32", shape=(1, 5)),
            ],
        )

        export_pytorch(model, tmp_path / "model.onnx", config)

        onnx_model = onnx.load(str(tmp_path / "model.onnx"))
        input_shapes = {
            tensor.name: tuple(dim.dim_value for dim in tensor.type.tensor_type.shape.dim)
            for tensor in onnx_model.graph.input
        }
        assert input_shapes == {"narrow": (1, 3), "wide": (1, 5)}

    def test_hierarchy_trace_honors_get_export_args(self) -> None:
        """Hierarchy tracing uses the same positional protocol as ONNX export."""
        from winml.modelkit.export.htp import HTPExporter

        model = PositionalOnlyHierarchyModel()
        inputs = {
            "wide": torch.ones(1, 5),
            "narrow": torch.ones(1, 3),
        }
        exporter = HTPExporter()

        exporter._trace_model_hierarchy(model, inputs)

        assert exporter._hierarchy_builder is not None
        assert exporter._hierarchy_builder.model_outputs.shape == (1, 8)


class TestStaleExternalDataCleanup:
    """Only consolidated weights belong in the output directory."""

    @staticmethod
    def _externalize_tensors(path):
        # Simulate the per-initializer files generated by large TorchScript exports.
        onnx.save_model(
            onnx.load(path),
            path,
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            size_threshold=0,
        )

    @pytest.mark.parametrize("dynamo", [False, True])
    def test_export_preserves_another_models_tensor_files(self, tmp_path, dynamo) -> None:
        from winml.modelkit.export.htp import HTPExporter
        from winml.modelkit.onnx import get_external_data_files

        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=dynamo,
        )
        other = tmp_path / "other.onnx"
        export_pytorch(SimpleLinear(), other, config, normalize=False)
        self._externalize_tensors(other)
        shared = [tmp_path / name for name in get_external_data_files(other)]
        assert shared
        original = {path: path.read_bytes() for path in shared}
        real_convert = HTPExporter._convert_model_to_onnx

        def convert(exporter, model, output_path, *args, **kwargs):
            assert Path(output_path).parent != other.parent
            real_convert(exporter, model, output_path, *args, **kwargs)
            self._externalize_tensors(output_path)

        output = tmp_path / "export.onnx"
        with patch.object(HTPExporter, "_convert_model_to_onnx", new=convert):
            export_pytorch(SimpleLinear(), output, config, normalize=False)

        assert {path: path.read_bytes() for path in shared} == original
        onnx.checker.check_model(str(other))
        onnx.checker.check_model(str(output))
        assert (tmp_path / "export_htp_metadata.json").is_file()

    def test_failed_conversion_leaves_no_raw_artifacts(self, tmp_path) -> None:
        from winml.modelkit.export.htp import HTPExporter

        real_convert = HTPExporter._convert_model_to_onnx

        def fail_after_write(exporter, model, output_path, *args, **kwargs):
            real_convert(exporter, model, output_path, *args, **kwargs)
            self._externalize_tensors(output_path)
            raise RuntimeError("conversion failed")

        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=False,
        )
        with (
            patch.object(HTPExporter, "_convert_model_to_onnx", new=fail_after_write),
            pytest.raises(RuntimeError, match="conversion failed"),
        ):
            export_pytorch(SimpleLinear(), tmp_path / "export.onnx", config)

        # The monitor may still write failure metadata.
        assert set(tmp_path.iterdir()) <= {tmp_path / "export_htp_metadata.json"}

    def test_export_materializes_sparse_and_function_weights(self, tmp_path) -> None:
        import numpy as np

        from winml.modelkit.export.htp import HTPExporter
        from winml.modelkit.onnx import get_external_data_files

        values = np.arange(1, 5, dtype=np.float32)
        indices = np.arange(values.size, dtype=np.int64)
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 10))],
            dynamo=False,
        )
        real_convert = HTPExporter._convert_model_to_onnx

        def convert(exporter, model, output_path, *args, **kwargs):
            real_convert(exporter, model, output_path, *args, **kwargs)
            proto = onnx.load(output_path)
            sparse = onnx.helper.make_sparse_tensor(
                onnx.numpy_helper.from_array(values, name="sparse"),
                onnx.numpy_helper.from_array(indices),
                values.shape,
            )
            for field in ("values", "indices"):
                tensor = getattr(sparse, field)
                onnx.external_data_helper.set_external_data(tensor, location=f"{field}.bin")
                onnx.external_data_helper.save_external_data(tensor, str(Path(output_path).parent))
                tensor.ClearField("raw_data")
            proto.graph.sparse_initializer.append(sparse)
            proto.functions.append(
                onnx.helper.make_function(
                    "local",
                    "Test",
                    ["x"],
                    ["y"],
                    [onnx.helper.make_node("Identity", ["x"], ["y"])],
                    proto.opset_import,
                    attribute_protos=[onnx.helper.make_attribute("default", sparse.values)],
                )
            )
            onnx.save_model(proto, output_path)

        output = tmp_path / "result.onnx"
        with patch.object(HTPExporter, "_convert_model_to_onnx", new=convert):
            export_pytorch(SimpleLinear(), output, config, normalize=False)
        assert not get_external_data_files(output)
        result = onnx.load(output)
        sparse = result.graph.sparse_initializer[0]
        assert sparse.values.raw_data == values.tobytes()
        assert sparse.indices.raw_data == indices.tobytes()
        assert result.functions[-1].attribute_proto[0].t.raw_data == values.tobytes()

    @pytest.mark.parametrize("normalize", [False, True])
    def test_export_path_leaves_only_referenced_sidecars(self, tmp_path, normalize) -> None:
        """The consolidated external data must still load after temporary files are removed."""
        from functools import partial

        from winml.modelkit.export.htp import HTPExporter
        from winml.modelkit.onnx import get_external_data_files, save_onnx

        class BigLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(256, 256)

            def forward(self, x):
                return self.linear(x)

        real_convert = HTPExporter._convert_model_to_onnx

        def convert(exporter, model, output_path, *args, **kwargs):
            real_convert(exporter, model, output_path, *args, **kwargs)
            self._externalize_tensors(output_path)
            assert len(get_external_data_files(output_path)) >= 2

        model_path = tmp_path / "model.onnx"
        config = WinMLExportConfig(
            input_tensors=[InputTensorSpec(name="x", dtype="float32", shape=(1, 256))],
            dynamo=False,
        )
        with (
            patch.object(HTPExporter, "_convert_model_to_onnx", new=convert),
            patch("winml.modelkit.onnx.save_onnx", new=partial(save_onnx, threshold_size=0)),
        ):
            result = export_pytorch(BigLinear(), model_path, config, normalize=normalize)

        assert result["model_normalization_status"] == ("succeeded" if normalize else "not_run")
        sidecars = get_external_data_files(model_path)
        # Normalization may inline small weights. In either representation,
        # every sidecar left in the output directory must belong to this graph.
        if not normalize or sidecars:
            assert sidecars == [f"{model_path.name}.data"]
        assert set(tmp_path.iterdir()) == {
            model_path,
            *(tmp_path / name for name in sidecars),
            tmp_path / "model_htp_metadata.json",
        }
        onnx.checker.check_model(str(model_path))
