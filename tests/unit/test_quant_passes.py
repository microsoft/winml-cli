# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for quantization passes and the Quantizer pipeline."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from google.protobuf.message import EncodeError
from onnx import ModelProto, TensorProto, checker, helper, load, numpy_helper, save

from winml.modelkit.optim.pipes import SurgeryPipe, SurgeryPipeConfig
from winml.modelkit.quant import WinMLQuantizationConfig
from winml.modelkit.quant.config import QuantizeResult
from winml.modelkit.quant.fp16 import convert_to_fp16
from winml.modelkit.quant.hints import QUANTIZATION_REGION_HINT_KEY, QuantizationHintError
from winml.modelkit.quant.passes import BaseQuantPass, DynamicPass, FP16Pass, RTNPass, StaticPass
from winml.modelkit.quant.passes.static import _publish_staged_model


if TYPE_CHECKING:
    from pathlib import Path

    from onnx import GraphProto


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok_result(output_path: Path, *, total_time: float = 0.1) -> QuantizeResult:
    return QuantizeResult(success=True, output_path=output_path, total_time_seconds=total_time)


def _fail_result() -> QuantizeResult:
    return QuantizeResult(success=False, output_path=None, errors=["boom"])


class _StubPass(BaseQuantPass):
    """Configurable stub pass for Quantizer pipeline tests."""

    def __init__(self, config: WinMLQuantizationConfig, *, succeed: bool = True) -> None:
        super().__init__(config)
        self.called_with: list[tuple[Path, Path]] = []
        self._succeed = succeed

    def run(
        self,
        model_path: Path,
        output_path: Path,
        *,
        use_external_data: bool = True,
    ) -> QuantizeResult:
        self.called_with.append((model_path, output_path))
        if self._succeed:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("model")
            return _ok_result(output_path)
        return _fail_result()


# ---------------------------------------------------------------------------
# expand_precision
# ---------------------------------------------------------------------------


class TestExpandPrecision:
    def test_fp16_returns_fp16_pass(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        config = WinMLQuantizationConfig(mode="fp16")
        passes = expand_precision("fp16", config)
        assert len(passes) == 1
        assert isinstance(passes[0], FP16Pass)
        assert passes[0].config is config

    def test_rtn_returns_rtn_pass(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        config = WinMLQuantizationConfig(mode="rtn")
        passes = expand_precision("rtn", config)
        assert len(passes) == 1
        assert isinstance(passes[0], RTNPass)
        assert passes[0].config is config

    def test_static_returns_qdq_pass(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        config = WinMLQuantizationConfig(mode="static")
        passes = expand_precision("static", config)
        assert len(passes) == 1
        assert isinstance(passes[0], StaticPass)

    def test_dynamic_returns_dynamic_pass(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        config = WinMLQuantizationConfig(mode="dynamic")
        passes = expand_precision("dynamic", config)
        assert len(passes) == 1
        assert isinstance(passes[0], DynamicPass)
        assert passes[0].config is config

    def test_unknown_mode_raises(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        with pytest.raises(ValueError, match="Unknown precision"):
            expand_precision("int8_only")

    def test_none_config_uses_default(self) -> None:
        from winml.modelkit.quant.quantizer import expand_precision

        passes = expand_precision("fp16")
        assert len(passes) == 1
        assert isinstance(passes[0].config, WinMLQuantizationConfig)

    def test_no_mode_uses_config_mode(self) -> None:
        """expand_precision(config=cfg) should use cfg.mode when precision is not given."""
        from winml.modelkit.quant.quantizer import expand_precision

        config = WinMLQuantizationConfig(mode="rtn", rtn_bits=4)
        passes = expand_precision(config=config)
        assert len(passes) == 1
        assert isinstance(passes[0], RTNPass)
        assert passes[0].config is config


# ---------------------------------------------------------------------------
# Quantizer — single pass
# ---------------------------------------------------------------------------


class TestQuantizerSinglePass:
    def test_single_pass_calls_run_with_correct_paths(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")
        out = tmp_path / "out.onnx"

        stub = _StubPass(config)
        result = Quantizer([stub]).run(model, out)

        assert result.success
        assert result.output_path == out
        assert stub.called_with == [(model, out)]

    def test_single_pass_missing_model_returns_failure(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        stub = _StubPass(config)
        result = Quantizer([stub]).run(tmp_path / "missing.onnx", tmp_path / "out.onnx")

        assert not result.success
        assert "not found" in result.errors[0].lower()
        assert stub.called_with == []

    def test_single_pass_exception_returns_failure(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")

        class _ExplodingPass(BaseQuantPass):
            def run(self, model_path, output_path, *, use_external_data=True):
                raise RuntimeError("kaboom")

        result = Quantizer([_ExplodingPass(config)]).run(model, tmp_path / "out.onnx")
        assert not result.success
        assert any("kaboom" in e for e in result.errors)

    def test_empty_passes_raises(self) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        with pytest.raises(ValueError, match="at least one pass"):
            Quantizer([])


# ---------------------------------------------------------------------------
# quantize_onnx — kwargs guard
# ---------------------------------------------------------------------------


class TestQuantizeOnnxKwargsGuard:
    def test_unexpected_kwarg_raises_type_error(self, tmp_path: Path) -> None:
        """quantize_onnx must raise TypeError on unrecognised kwargs."""
        from winml.modelkit.quant import quantize_onnx

        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        with pytest.raises(TypeError, match="unexpected keyword arguments"):
            quantize_onnx(model_path, use_external_data_format=False)


# ---------------------------------------------------------------------------
# Quantizer — multi-pass chaining
# ---------------------------------------------------------------------------


class TestQuantizerMultiPass:
    def test_multi_pass_chains_input_output(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")
        final_out = tmp_path / "final.onnx"

        p1 = _StubPass(config)
        p2 = _StubPass(config)
        result = Quantizer([p1, p2]).run(model, final_out)

        assert result.success
        assert result.output_path == final_out

        # p1 receives the original model; p2 receives p1's output (a temp file)
        p1_input, p1_output = p1.called_with[0]
        p2_input, p2_output = p2.called_with[0]

        assert p1_input == model
        assert p1_output != final_out  # intermediate temp file
        assert p2_input == p1_output  # chained correctly
        assert p2_output == final_out

    def test_multi_pass_stats_are_merged(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")

        class _TimedPass(BaseQuantPass):
            def __init__(self, cfg, *, nodes: int, time_s: float) -> None:
                super().__init__(cfg)
                self._nodes = nodes
                self._time = time_s

            def run(self, model_path, output_path, *, use_external_data=True):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("x")
                return QuantizeResult(
                    success=True,
                    output_path=output_path,
                    nodes_quantized=self._nodes,
                    total_time_seconds=self._time,
                )

        p1 = _TimedPass(config, nodes=10, time_s=1.0)
        p2 = _TimedPass(config, nodes=5, time_s=2.0)
        result = Quantizer([p1, p2]).run(model, tmp_path / "out.onnx")

        assert result.nodes_quantized == 15
        assert abs(result.total_time_seconds - 3.0) < 1e-9

    def test_multi_pass_aborts_on_failure(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")

        p1 = _StubPass(config, succeed=False)
        p2 = _StubPass(config, succeed=True)

        result = Quantizer([p1, p2]).run(model, tmp_path / "out.onnx")

        assert not result.success
        assert p2.called_with == []  # p2 never called

    def test_multi_pass_warnings_concatenated(self, tmp_path: Path) -> None:
        from winml.modelkit.quant.quantizer import Quantizer

        config = WinMLQuantizationConfig()
        model = tmp_path / "model.onnx"
        model.write_text("x")

        class _WarnPass(BaseQuantPass):
            def __init__(self, cfg, msg: str) -> None:
                super().__init__(cfg)
                self._msg = msg

            def run(self, model_path, output_path, *, use_external_data=True):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("x")
                return QuantizeResult(success=True, output_path=output_path, warnings=[self._msg])

        result = Quantizer(
            [
                _WarnPass(config, "w1"),
                _WarnPass(config, "w2"),
            ]
        ).run(model, tmp_path / "out.onnx")

        assert result.warnings == ["w1", "w2"]


# ---------------------------------------------------------------------------
# FP16Pass — config field wiring
# ---------------------------------------------------------------------------


class TestFP16PassConfig:
    def test_reads_fp16_fields_from_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FP16Pass should pass fp16_keep_io_types and fp16_op_block_list to convert_to_fp16."""
        config = WinMLQuantizationConfig(
            mode="fp16",
            fp16_keep_io_types=False,
            fp16_op_block_list=["Gather"],
        )
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")
        output_path = tmp_path / "out.onnx"

        calls: list[dict] = []
        fake_model = SimpleNamespace()

        def fake_convert(model, *, keep_io_types, op_block_list):
            calls.append({"keep_io_types": keep_io_types, "op_block_list": op_block_list})
            return model

        # Patch the source modules that are lazily imported inside run()
        fake_onnx_mod = ModuleType("winml.modelkit.onnx")
        fake_onnx_mod.load_onnx = lambda *a, **k: fake_model  # type: ignore[attr-defined]
        fake_onnx_mod.save_onnx = lambda *a, **k: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "winml.modelkit.onnx", fake_onnx_mod)

        fake_fp16_mod = ModuleType("winml.modelkit.quant.fp16")
        fake_fp16_mod.convert_to_fp16 = fake_convert  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "winml.modelkit.quant.fp16", fake_fp16_mod)

        result = FP16Pass(config).run(model_path, output_path)

        assert result.success
        assert calls == [{"keep_io_types": False, "op_block_list": ["Gather"]}]


class TestFP16Conversion:
    def test_retries_without_shape_inference_when_proto_serialization_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Large external-data models can exceed protobuf's in-memory serialize limit."""
        calls: list[dict] = []
        model = ModelProto()

        def fake_convert(model_arg, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise EncodeError("Failed to serialize proto")
            return model_arg

        monkeypatch.setattr(
            "onnxruntime.transformers.float16.convert_float_to_float16",
            fake_convert,
        )
        monkeypatch.setattr(
            "onnxruntime.transformers.onnx_model.OnnxModel.graph_topological_sort",
            lambda graph: None,
        )

        assert (
            convert_to_fp16(
                model,
                keep_io_types=True,
                op_block_list=["Softmax"],
            )
            is model
        )
        assert calls == [
            {"keep_io_types": True, "op_block_list": ["Softmax"]},
            {
                "keep_io_types": True,
                "disable_shape_infer": True,
                "op_block_list": ["Softmax"],
            },
        ]


# ---------------------------------------------------------------------------
# RTNPass — config field wiring
# ---------------------------------------------------------------------------


def _install_fake_ort_nbits(
    monkeypatch: pytest.MonkeyPatch,
    fake_quantized_model: Any,
    init_kwargs: list[dict],
) -> None:
    """Install a minimal fake MatMulNBitsQuantizer into sys.modules."""

    class FakeMatMulNBitsQuantizer:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.append(kwargs)

        def process(self) -> None:
            pass

        model = SimpleNamespace(model=fake_quantized_model)

    fake_ort_quant = ModuleType("onnxruntime.quantization.matmul_nbits_quantizer")
    fake_ort_quant.MatMulNBitsQuantizer = FakeMatMulNBitsQuantizer  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization.matmul_nbits_quantizer",
        fake_ort_quant,
    )

    fake_onnx_mod = ModuleType("winml.modelkit.onnx")
    fake_onnx_mod.save_onnx = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "winml.modelkit.onnx", fake_onnx_mod)


class TestRTNPassConfig:
    def test_reads_rtn_fields_from_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RTNPass should forward all rtn_* fields to MatMulNBitsQuantizer."""
        config = WinMLQuantizationConfig(
            mode="rtn",
            rtn_bits=8,
            rtn_block_size=64,
            rtn_symmetric=False,
            rtn_accuracy_level=2,
        )
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")
        output_path = tmp_path / "out.onnx"

        init_kwargs: list[dict] = []
        fake_quantized_model = SimpleNamespace(graph=SimpleNamespace(node=[]))
        _install_fake_ort_nbits(monkeypatch, fake_quantized_model, init_kwargs)

        result = RTNPass(config).run(model_path, output_path)

        assert result.success
        assert init_kwargs[0]["bits"] == 8
        assert init_kwargs[0]["block_size"] == 64
        assert init_kwargs[0]["is_symmetric"] is False
        assert init_kwargs[0]["accuracy_level"] == 2

    def test_accuracy_level_zero_maps_to_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = WinMLQuantizationConfig(mode="rtn", rtn_accuracy_level=0)
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        init_kwargs: list[dict] = []
        fake_quantized_model = SimpleNamespace()
        _install_fake_ort_nbits(monkeypatch, fake_quantized_model, init_kwargs)

        RTNPass(config).run(model_path, tmp_path / "out.onnx")
        assert init_kwargs[0]["accuracy_level"] is None


# ---------------------------------------------------------------------------
# DynamicPass — config field wiring
# ---------------------------------------------------------------------------


def _install_fake_onnx_for_dynamic(
    monkeypatch: pytest.MonkeyPatch,
    fake_model: Any,
) -> None:
    """Install a fake ``winml.modelkit.onnx`` so DynamicPass needs no real I/O."""
    fake_onnx_mod = ModuleType("winml.modelkit.onnx")
    fake_onnx_mod.load_onnx = lambda *a, **k: fake_model  # type: ignore[attr-defined]
    fake_onnx_mod.save_onnx = lambda *a, **k: None  # type: ignore[attr-defined]
    fake_onnx_mod.capture_metadata = (  # type: ignore[attr-defined]
        lambda m: SimpleNamespace(node_count=len(m.graph.node))
    )
    fake_onnx_mod.restore_metadata = lambda *a, **k: None  # type: ignore[attr-defined]
    fake_onnx_mod.infer_shapes = lambda m: m  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "winml.modelkit.onnx", fake_onnx_mod)


def _patch_quantize_dynamic(
    monkeypatch: pytest.MonkeyPatch,
    init_kwargs: dict,
) -> None:
    """Patch the real ``quantize_dynamic``/``add_pre_process_metadata`` with no-ops."""
    import onnxruntime.quantization as oq
    import onnxruntime.quantization.quant_utils as oqu

    def fake_quantize_dynamic(**kwargs: Any) -> None:
        init_kwargs.update(kwargs)

    monkeypatch.setattr(oq, "quantize_dynamic", fake_quantize_dynamic)
    monkeypatch.setattr(oqu, "add_pre_process_metadata", lambda *a, **k: None)


class TestDynamicPassConfig:
    def test_reads_dynamic_fields_from_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DynamicPass should forward config fields to quantize_dynamic."""
        from onnxruntime.quantization import QuantType

        config = WinMLQuantizationConfig(
            mode="dynamic",
            weight_type="int8",
            per_channel=True,
            reduce_range=True,
            symmetric=True,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=["skip_me"],
        )
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")
        output_path = tmp_path / "out.onnx"

        init_kwargs: dict = {}
        _patch_quantize_dynamic(monkeypatch, init_kwargs)
        fake_model = SimpleNamespace(
            graph=SimpleNamespace(
                node=[
                    SimpleNamespace(op_type="MatMulInteger"),
                    SimpleNamespace(op_type="DynamicQuantizeLinear"),
                    SimpleNamespace(op_type="Add"),
                ]
            )
        )
        _install_fake_onnx_for_dynamic(monkeypatch, fake_model)

        result = DynamicPass(config).run(model_path, output_path)

        assert result.success
        assert init_kwargs["weight_type"] == QuantType.QInt8
        assert init_kwargs["per_channel"] is True
        assert init_kwargs["reduce_range"] is True
        assert init_kwargs["op_types_to_quantize"] == ["MatMul"]
        assert init_kwargs["nodes_to_exclude"] == ["skip_me"]
        assert init_kwargs["extra_options"]["WeightSymmetric"] is True
        # Only the two dynamic-quant ops are counted, not the Add.
        assert result.nodes_quantized == 2

    def test_weight_symmetric_override_takes_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = WinMLQuantizationConfig(
            mode="dynamic",
            symmetric=False,
            weight_symmetric=True,
        )
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        init_kwargs: dict = {}
        _patch_quantize_dynamic(monkeypatch, init_kwargs)
        _install_fake_onnx_for_dynamic(monkeypatch, SimpleNamespace(graph=SimpleNamespace(node=[])))

        DynamicPass(config).run(model_path, tmp_path / "out.onnx")
        assert init_kwargs["extra_options"]["WeightSymmetric"] is True

    def test_uint8_weight_maps_to_quint8(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from onnxruntime.quantization import QuantType

        config = WinMLQuantizationConfig(mode="dynamic", weight_type="uint8")
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        init_kwargs: dict = {}
        _patch_quantize_dynamic(monkeypatch, init_kwargs)
        _install_fake_onnx_for_dynamic(monkeypatch, SimpleNamespace(graph=SimpleNamespace(node=[])))

        DynamicPass(config).run(model_path, tmp_path / "out.onnx")
        assert init_kwargs["weight_type"] == QuantType.QUInt8

    def test_16bit_weight_falls_back_to_int8_with_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dynamic quantization only supports 8-bit weights."""
        from onnxruntime.quantization import QuantType

        config = WinMLQuantizationConfig(mode="dynamic", weight_type="int16")
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        init_kwargs: dict = {}
        _patch_quantize_dynamic(monkeypatch, init_kwargs)
        _install_fake_onnx_for_dynamic(monkeypatch, SimpleNamespace(graph=SimpleNamespace(node=[])))

        result = DynamicPass(config).run(model_path, tmp_path / "out.onnx")
        assert init_kwargs["weight_type"] == QuantType.QInt8
        assert any("8-bit" in w for w in result.warnings)

    def test_dequantizelinear_counted_but_quantizelinear_not(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DequantizeLinear (weight/embedding restore) is counted as a quantized
        node; a stray static QuantizeLinear is not.

        Embedding models emit DequantizeLinear when a statically-quantized
        embedding feeds a non-integer op (e.g. Gather -> Add), so it must count
        toward ``nodes_quantized``. QuantizeLinear never appears in
        ``quantize_dynamic`` output and must be ignored.
        """
        config = WinMLQuantizationConfig(mode="dynamic")
        model_path = tmp_path / "model.onnx"
        model_path.write_text("x")

        init_kwargs: dict = {}
        _patch_quantize_dynamic(monkeypatch, init_kwargs)
        fake_model = SimpleNamespace(
            graph=SimpleNamespace(
                node=[
                    SimpleNamespace(op_type="DynamicQuantizeLinear"),
                    SimpleNamespace(op_type="MatMulInteger"),
                    SimpleNamespace(op_type="DequantizeLinear"),
                    SimpleNamespace(op_type="QuantizeLinear"),  # must NOT count
                    SimpleNamespace(op_type="Add"),
                ]
            )
        )
        _install_fake_onnx_for_dynamic(monkeypatch, fake_model)

        result = DynamicPass(config).run(model_path, tmp_path / "out.onnx")
        # DynamicQuantizeLinear + MatMulInteger + DequantizeLinear = 3.
        # QuantizeLinear and Add are excluded.
        assert result.nodes_quantized == 3


# ---------------------------------------------------------------------------
# WinMLQuantizationConfig — dynamic serialization
# ---------------------------------------------------------------------------


class TestDynamicConfigSerialization:
    def test_reduce_range_round_trips_in_dynamic_mode(self) -> None:
        config = WinMLQuantizationConfig(mode="dynamic", reduce_range=True)
        data = config.to_dict()
        assert data["reduce_range"] is True
        assert WinMLQuantizationConfig.from_dict(data).reduce_range is True

    def test_reduce_range_omitted_for_non_dynamic_modes(self) -> None:
        config = WinMLQuantizationConfig(mode="static", reduce_range=True)
        assert "reduce_range" not in config.to_dict()


# ---------------------------------------------------------------------------
# StaticPass — optimizer quantization-region hint integration
# ---------------------------------------------------------------------------


def _make_static_grouped_conv_model() -> ModelProto:
    weights = numpy_helper.from_array(
        np.random.RandomState(0).randn(4, 2, 8).astype(np.float32),
        "weights",
    )
    slice_values = [
        numpy_helper.from_array(np.array([value], dtype=np.int64), name)
        for name, value in (("starts", 0), ("ends", -1), ("axes", 2), ("steps", 1))
    ]
    conv = helper.make_node(
        "Conv",
        ["input", "weights"],
        ["conv_output"],
        name="grouped_conv",
        group=2,
        kernel_shape=[8],
        pads=[4, 4],
        strides=[1],
        dilations=[1],
    )
    tail_slice = helper.make_node(
        "Slice",
        ["conv_output", "starts", "ends", "axes", "steps"],
        ["output"],
        name="tail_slice",
    )
    graph = helper.make_graph(
        [conv, tail_slice],
        "static_grouped_conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 3])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 3])],
        initializer=[weights, *slice_values],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class TestPublishStagedModel:
    @pytest.mark.parametrize("output_name", ["previous-output.onnx", "previous-output.onnx.data"])
    def test_backup_paths_do_not_alias_staged_artifacts(
        self,
        tmp_path: Path,
        output_name: str,
    ) -> None:
        staging_directory = tmp_path / "staging"
        output_directory = tmp_path / "output"
        staging_directory.mkdir()
        output_directory.mkdir()
        staged_path = staging_directory / output_name
        staged_sidecar = staging_directory / f"{output_name}.data"
        output_path = output_directory / output_name
        output_sidecar = output_directory / f"{output_name}.data"
        staged_path.write_bytes(b"new-model")
        staged_sidecar.write_bytes(b"new-sidecar")
        output_path.write_bytes(b"old-model")
        output_sidecar.write_bytes(b"old-sidecar")

        _publish_staged_model(staged_path, output_path)

        assert output_path.read_bytes() == b"new-model"
        assert output_sidecar.read_bytes() == b"new-sidecar"

    @pytest.mark.parametrize(
        ("directory_target", "message"),
        [
            ("model", "Output path exists but is not a file"),
            ("sidecar", "Output sidecar path exists but is not a file"),
        ],
    )
    def test_rejects_directory_destinations_without_mutation(
        self,
        tmp_path: Path,
        directory_target: str,
        message: str,
    ) -> None:
        staging_directory = tmp_path / "staging"
        output_directory = tmp_path / "output"
        staging_directory.mkdir()
        output_directory.mkdir()
        staged_path = staging_directory / "quantized.onnx"
        staged_sidecar = staging_directory / "quantized.onnx.data"
        output_path = output_directory / "quantized.onnx"
        output_sidecar = output_directory / "quantized.onnx.data"
        staged_path.write_bytes(b"new-model")
        staged_sidecar.write_bytes(b"new-sidecar")
        directory_path = output_path if directory_target == "model" else output_sidecar
        file_path = output_sidecar if directory_target == "model" else output_path
        directory_path.mkdir()
        sentinel = directory_path / "keep.bin"
        sentinel.write_bytes(b"keep")
        file_path.write_bytes(b"old-file")

        with pytest.raises(ValueError, match=message):
            _publish_staged_model(staged_path, output_path)

        assert directory_path.is_dir()
        assert sentinel.read_bytes() == b"keep"
        assert file_path.read_bytes() == b"old-file"
        assert staged_path.read_bytes() == b"new-model"
        assert staged_sidecar.read_bytes() == b"new-sidecar"


class TestStaticPassQuantizationRegionHints:
    def test_static_rewrite_publishes_current_external_weights(self, tmp_path, monkeypatch):
        from onnxruntime.quantization import CalibrationDataReader

        from winml.modelkit.onnx import get_external_data_files, save_onnx

        rng = np.random.default_rng(7)
        weights = rng.normal(size=(64, 32)).astype(np.float32)
        sample = rng.normal(size=(1, weights.shape[0])).astype(np.float32)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.samples = iter([{"input": sample}])

            def get_next(self):
                return next(self.samples, None)

        graph = helper.make_graph(
            [helper.make_node("MatMul", ["input", "weight"], ["output"])],
            "static_external",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, sample.shape)],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, weights.shape[1]])],
            [numpy_helper.from_array(weights, "weight")],
        )
        source = tmp_path / "input.onnx"
        output = tmp_path / "quantized.onnx"
        save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
        expected = {}

        def save_external(model, path, **kwargs):
            # ORT has already written a real external bundle in this workspace.
            assert any(path.parent.glob("*.data"))
            assert not path.exists()
            assert not path.with_name(f"{path.name}.data").exists()
            expected.update((t.name, t.raw_data) for t in model.graph.initializer)
            save_onnx(model, path, threshold_size=0, **kwargs)

        monkeypatch.setattr("winml.modelkit.onnx.save_onnx", save_external)
        config = WinMLQuantizationConfig(mode="static", calibration_data=Reader())
        assert StaticPass(config).run(source, output).success
        published = load(output)
        assert get_external_data_files(output) == [f"{output.name}.data"]
        assert {t.name: t.raw_data for t in published.graph.initializer} == expected

    def test_external_16bit_opset_conversion_precedes_weight_loading(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from onnx import external_data_helper, version_converter
        from onnxruntime.quantization import CalibrationDataReader

        class Reader(CalibrationDataReader):
            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iterator, None)

            def __init__(self) -> None:
                self._iterator = iter(
                    [{"input": np.random.RandomState(7).randn(1, 4, 3).astype(np.float32)}]
                )

        model_path = tmp_path / "input.onnx"
        output_path = tmp_path / "quantized.onnx"
        save(
            _make_static_grouped_conv_model(),
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="input.onnx.data",
            size_threshold=128,
        )
        convert_version = version_converter.convert_version
        conversions = []

        def convert_compact_model(model: ModelProto, target_version: int) -> ModelProto:
            external_weights = [
                tensor
                for tensor in model.graph.initializer
                if external_data_helper.uses_external_data(tensor)
            ]
            assert external_weights
            assert all(not tensor.HasField("raw_data") for tensor in external_weights)
            conversions.append(target_version)
            return convert_version(model, target_version)

        monkeypatch.setattr(version_converter, "convert_version", convert_compact_model)
        monkeypatch.setattr(
            "os.chdir", lambda _: pytest.fail("quantization must preserve the process CWD")
        )
        result = StaticPass(
            WinMLQuantizationConfig(
                mode="static",
                calibration_data=Reader(),
                activation_type="uint16",
                weight_type="uint8",
                per_channel=False,
            )
        ).run(model_path, output_path)

        assert result.success
        assert conversions == [21]
        checker.check_model(str(output_path), full_check=True)
        quantized = load(output_path)
        qdq_nodes = [
            node
            for node in quantized.graph.node
            if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
        ]
        assert qdq_nodes
        assert all(node.domain == "" for node in qdq_nodes)

    @pytest.mark.parametrize("depth", [1, 2])
    def test_external_subgraph_weights_preserve_scope(
        self,
        tmp_path: Path,
        depth: int,
    ) -> None:
        from onnxruntime import InferenceSession
        from onnxruntime.quantization import CalibrationDataReader

        generator = np.random.default_rng(7)

        def make_branch(level: int) -> GraphProto:
            weights = numpy_helper.from_array(
                generator.normal(size=(2, 2)).astype(np.float32), "weight"
            )
            nodes = [
                helper.make_node(
                    "MatMul",
                    ["input", "weight"],
                    ["product" if level > 1 else "branch_output"],
                )
            ]
            if level > 1:
                nodes.extend(
                    [
                        helper.make_node(
                            "If",
                            ["condition"],
                            ["nested_output"],
                            then_branch=make_branch(level - 1),
                            else_branch=make_branch(level - 1),
                        ),
                        helper.make_node("Add", ["product", "nested_output"], ["branch_output"]),
                    ]
                )
            return helper.make_graph(
                nodes,
                "branch",
                [],
                [helper.make_tensor_value_info("branch_output", TensorProto.FLOAT, [1, 2])],
                [weights],
            )

        graph = helper.make_graph(
            [
                helper.make_node("MatMul", ["input", "weight"], ["aux_output"]),
                helper.make_node(
                    "If",
                    ["condition"],
                    ["output"],
                    then_branch=make_branch(depth),
                    else_branch=make_branch(depth),
                ),
            ],
            "external_subgraphs",
            [
                helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2]),
                helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2]),
                helper.make_tensor_value_info("aux_output", TensorProto.FLOAT, [1, 2]),
            ],
            [numpy_helper.from_array(generator.normal(size=(2, 2)).astype(np.float32), "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model_path = tmp_path / "input.onnx"
        output_path = tmp_path / "quantized.onnx"
        save(
            model,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="input.onnx.data",
            size_threshold=0,
        )
        checker.check_model(str(model_path), full_check=True)
        samples = [
            {"input": np.ones((1, 2), dtype=np.float32), "condition": np.array(condition)}
            for condition in (True, False)
        ]

        class Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self._iterator = iter(samples)

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iterator, None)

        result = StaticPass(
            WinMLQuantizationConfig(
                mode="static",
                calibration_data=Reader(),
                activation_type="uint16",
                weight_type="uint8",
                per_channel=False,
            )
        ).run(model_path, output_path)

        assert result.success
        checker.check_model(str(output_path), full_check=True)

        def subgraph_weights(graph: GraphProto) -> list[np.ndarray]:
            weights = []
            for node in graph.node:
                for attribute in sorted(node.attribute, key=lambda attribute: attribute.name):
                    if attribute.HasField("g"):
                        weights.extend(
                            numpy_helper.to_array(tensor) for tensor in attribute.g.initializer
                        )
                        weights.extend(subgraph_weights(attribute.g))
            return weights

        original_weights = subgraph_weights(load(model_path).graph)
        restored_weights = subgraph_weights(load(output_path).graph)
        assert original_weights
        for original_weight, restored_weight in zip(
            original_weights, restored_weights, strict=True
        ):
            np.testing.assert_array_equal(restored_weight, original_weight)
        quantized = InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        for sample in samples:
            output = quantized.run(["output"], sample)[0]
            assert output.shape == sample["input"].shape
            assert np.isfinite(output).all()

    def test_restores_model_only_hint_and_canonicalizes_branch_outputs(
        self,
        tmp_path: Path,
    ) -> None:
        from onnxruntime.quantization import CalibrationDataReader

        from winml.modelkit.onnx import capture_metadata

        class Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self.rewind()

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iterator, None)

            def rewind(self) -> None:
                self._iterator = iter(
                    [{"input": np.random.RandomState(7).randn(1, 4, 3).astype(np.float32)}]
                )

        optimized = SurgeryPipe().process(
            _make_static_grouped_conv_model(),
            SurgeryPipeConfig(trim_split_grouped_conv=True),
        )
        optimized.metadata_props.add(key="keep.me", value="restored")
        snapshot = capture_metadata(optimized)
        assert snapshot.node_count == 0
        assert snapshot.model_prop_count == 2
        hint = json.loads(
            next(
                item.value
                for item in optimized.metadata_props
                if item.key == QUANTIZATION_REGION_HINT_KEY
            )
        )
        branch_names = hint["regions"][0]["branches"]
        concat_name = hint["regions"][0]["concat"]

        model_path = tmp_path / "optimized.onnx"
        output_path = tmp_path / "quantized.onnx"
        save(optimized, model_path)
        result = StaticPass(
            WinMLQuantizationConfig(
                mode="static",
                samples=1,
                calibration_data=Reader(),
                activation_type="uint8",
                weight_type="uint8",
                per_channel=False,
            )
        ).run(model_path, output_path, use_external_data=False)

        assert result.success
        quantized = load(output_path)
        checker.check_model(quantized, full_check=True)
        metadata = {item.key: item.value for item in quantized.metadata_props}
        assert metadata["keep.me"] == "restored"
        assert QUANTIZATION_REGION_HINT_KEY not in metadata
        nodes = {node.name: node for node in quantized.graph.node}
        concat = nodes[concat_name]
        assert list(concat.input) == [nodes[name].output[0] for name in branch_names]

    def test_accepts_hints_when_generated_convs_are_not_quantized(
        self,
        tmp_path: Path,
    ) -> None:
        from onnxruntime.quantization import CalibrationDataReader

        class Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self.rewind()

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iterator, None)

            def rewind(self) -> None:
                self._iterator = iter(
                    [{"input": np.random.RandomState(7).randn(1, 4, 3).astype(np.float32)}]
                )

        optimized = SurgeryPipe().process(
            _make_static_grouped_conv_model(),
            SurgeryPipeConfig(trim_split_grouped_conv=True),
        )
        hint = json.loads(
            next(
                item.value
                for item in optimized.metadata_props
                if item.key == QUANTIZATION_REGION_HINT_KEY
            )
        )
        branch_names = hint["regions"][0]["branches"]
        concat_name = hint["regions"][0]["concat"]
        model_path = tmp_path / "optimized.onnx"
        output_path = tmp_path / "quantized.onnx"
        save(optimized, model_path)
        config = WinMLQuantizationConfig(
            mode="static",
            samples=1,
            calibration_data=Reader(),
            activation_type="uint8",
            weight_type="uint8",
            per_channel=False,
            op_types_to_quantize=["MatMul"],
        )

        result = StaticPass(config).run(model_path, output_path, use_external_data=False)

        assert result.success
        quantized = load(output_path)
        checker.check_model(quantized, full_check=True)
        metadata = {item.key: item.value for item in quantized.metadata_props}
        assert QUANTIZATION_REGION_HINT_KEY not in metadata
        nodes = {node.name: node for node in quantized.graph.node}
        concat = nodes[concat_name]
        assert list(concat.input) == [nodes[name].output[0] for name in branch_names]

    def test_postprocessing_failure_preserves_existing_output(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from onnxruntime.quantization import CalibrationDataReader

        class Reader(CalibrationDataReader):
            def __init__(self) -> None:
                self.rewind()

            def get_next(self) -> dict[str, np.ndarray] | None:
                return next(self._iterator, None)

            def rewind(self) -> None:
                self._iterator = iter(
                    [{"input": np.random.RandomState(7).randn(1, 4, 3).astype(np.float32)}]
                )

        optimized = SurgeryPipe().process(
            _make_static_grouped_conv_model(),
            SurgeryPipeConfig(trim_split_grouped_conv=True),
        )
        model_path = tmp_path / "optimized.onnx"
        output_path = tmp_path / "quantized.onnx"
        sidecar_path = tmp_path / "quantized.onnx.data"
        save(optimized, model_path)
        output_path.write_bytes(b"previous-output")
        sidecar_path.write_bytes(b"previous-sidecar")

        def fail_postprocessing(_model: ModelProto) -> ModelProto:
            raise QuantizationHintError("stale hint")

        monkeypatch.setattr(
            "winml.modelkit.quant.hints.canonicalize_quantization_region_hints",
            fail_postprocessing,
        )

        with pytest.raises(QuantizationHintError, match="stale hint"):
            StaticPass(
                WinMLQuantizationConfig(
                    mode="static",
                    samples=1,
                    calibration_data=Reader(),
                    activation_type="uint8",
                    weight_type="uint8",
                    per_channel=False,
                )
            ).run(model_path, output_path, use_external_data=False)

        assert output_path.read_bytes() == b"previous-output"
        assert sidecar_path.read_bytes() == b"previous-sidecar"
