# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for --precision in quantize and device display label in compile."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from winml.modelkit.commands.compile import _resolve_compile_provider
from winml.modelkit.commands.quantize import _resolve_quant_types
from winml.modelkit.session import EPDeviceTarget


def _fake_ep_device(ep: str, device: str) -> EPDeviceTarget:
    return EPDeviceTarget(ep=ep, device=device)


_DEVICE_TO_EPS = {
    "npu": ["QNNExecutionProvider"],
    "gpu": ["DmlExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}


@pytest.fixture(autouse=True)
def mock_functions():
    """Mock available EP lookup and ``WinMLEPRegistry`` to avoid hardware detection.

    The compile CLI's ``_resolve_compile_provider`` calls
    ``WinMLEPRegistry.instance().is_ep_available`` to reject EPs not
    registered on the host — for unit tests we stub it to ``True``. Tests
    that exercise the negative path patch the singleton locally.
    """
    mock_registry = MagicMock()
    mock_registry.is_ep_available.return_value = True

    with (
        patch(
            "winml.modelkit.commands.compile.available_eps_for_device",
            side_effect=lambda device: list(_DEVICE_TO_EPS.get(device, [])),
        ),
        patch(
            "winml.modelkit.session.ep_registry.WinMLEPRegistry.instance",
            return_value=mock_registry,
        ),
    ):
        yield


# =============================================================================
# _resolve_compile_provider tests
# =============================================================================


class TestResolveCompileProvider:
    """Test compile provider resolution from resolved-device + ep flags.

    ``_resolve_compile_provider`` expects an already-resolved device
    (lowercase, never ``"auto"``) — ``resolve_device`` is called upstream
    by the ``compile`` CLI. Device case-handling and ``auto``-resolution
    are covered by ``tests/unit/sysinfo`` and the CLI integration tests.
    """

    def test_npu_defaults_to_qnn(self):
        assert _resolve_compile_provider("npu", None) == "QNNExecutionProvider"

    def test_gpu_defaults_to_dml(self):
        assert _resolve_compile_provider("gpu", None) == "DmlExecutionProvider"

    def test_cpu_returns_cpu(self):
        assert _resolve_compile_provider("cpu", None) == "CPUExecutionProvider"

    def test_ep_overrides_device(self):
        """``ep`` takes priority over the device default.

        For each pair below, the device alone would resolve to a different
        EP via ``resolve_eps`` (e.g. ``gpu`` -> NV first); the explicit
        ``--ep`` overrides that default. Devices are kept compatible with
        the EP per ``EP_SUPPORTED_DEVICES`` — the incompatible counterpart
        is covered by ``test_incompatible_pair_rejected``.
        """
        assert _resolve_compile_provider("gpu", "migraphx") == "MIGraphXExecutionProvider"
        assert _resolve_compile_provider("npu", "vitisai") == "VitisAIExecutionProvider"
        assert (
            _resolve_compile_provider("gpu", "nv_tensorrt_rtx") == "NvTensorRTRTXExecutionProvider"
        )

    def test_ep_is_case_insensitive(self):
        assert _resolve_compile_provider("gpu", "MIGraphX") == "MIGraphXExecutionProvider"
        assert (
            _resolve_compile_provider("gpu", "NV_TENSORRT_RTX") == "NvTensorRTRTXExecutionProvider"
        )

    @pytest.mark.parametrize(
        # Each row pairs an EP alias with a device the EP actually supports
        # (per ``EP_SUPPORTED_DEVICES``); using an incompatible device would
        # now correctly raise ``UsageError`` and is covered in
        # ``test_ep_device_pair.py``.
        ("device", "ep", "expected"),
        [
            ("npu", "qnn", "QNNExecutionProvider"),
            ("gpu", "dml", "DmlExecutionProvider"),
            ("gpu", "migraphx", "MIGraphXExecutionProvider"),
            ("gpu", "nv_tensorrt_rtx", "NvTensorRTRTXExecutionProvider"),
            ("npu", "vitisai", "VitisAIExecutionProvider"),
            ("gpu", "openvino", "OpenVINOExecutionProvider"),
            ("cpu", "cpu", "CPUExecutionProvider"),
        ],
    )
    def test_all_valid_eps(self, device, ep, expected):
        """All alias inputs resolve to their canonical EP name."""
        assert _resolve_compile_provider(device, ep) == expected


class TestCompileAutoDeviceEndToEnd:
    """End-to-end test for ``--device auto`` through the compile CLI.

    ``_resolve_compile_provider`` itself no longer accepts ``"auto"`` — the
    CLI calls ``resolve_device("auto")`` upstream to produce a concrete
    device. This test pins the full pipeline so the auto path keeps
    resolving to QNN on an NPU-first host (replacing the removed
    ``test_auto_defaults_to_qnn`` unit-level test).
    """

    def test_auto_resolves_to_qnn_when_npu_available(self, tmp_path):
        from click.testing import CliRunner

        from winml.modelkit.commands.compile import compile

        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"fake")

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.output_path = tmp_path / "model_compiled.onnx"
        mock_result.compile_time = 1.0
        mock_result.total_time = 1.5

        # ``resolve_device`` is patched at compile.py's binding site so
        # ``auto`` deterministically becomes ``npu``; available EP lookup is
        # already pinned by the module-level autouse fixture.
        with (
            patch(
                "winml.modelkit.commands.compile.resolve_device",
                return_value=EPDeviceTarget(ep="QNNExecutionProvider", device="npu"),
            ),
            patch("winml.modelkit.commands.compile.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.compiler.compile_onnx", return_value=mock_result),
        ):
            result = CliRunner().invoke(compile, ["-m", str(model_file), "--device", "auto"])

        assert result.exit_code == 0, result.output
        assert "Device: npu" in result.output
        assert "Provider: QNNExecutionProvider" in result.output

    @pytest.mark.parametrize(
        ("device", "ep"),
        [
            ("cpu", "qnn"),
            ("cpu", "dml"),
            ("cpu", "vitisai"),
            ("cpu", "migraphx"),
            ("cpu", "nv_tensorrt_rtx"),
            ("npu", "cpu"),
            ("npu", "dml"),
            ("npu", "migraphx"),
            ("npu", "nv_tensorrt_rtx"),
            ("gpu", "cpu"),
            ("gpu", "vitisai"),
        ],
    )
    def test_incompatible_pair_rejected(self, device, ep, tmp_path):
        """Incompatible (device, ep) pairs surface as ``click.UsageError`` from
        the compile CLI (regression for #521).

        Policy enforcement lives in ``resolve_device`` (see
        ``tests/unit/sysinfo/test_device.py::test_explicit_device_ep_policy_mismatch_raises``);
        this test pins the CLI wrapping (``ValueError`` -> ``UsageError``).
        """
        from click.testing import CliRunner

        from winml.modelkit.commands.compile import compile

        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"fake")

        result = CliRunner().invoke(compile, ["-m", str(model_file), "-d", device, "--ep", ep])

        assert result.exit_code != 0
        assert "does not support device" in result.output


# Note: unknown / out-of-set devices are validated upstream by
# ``resolve_device`` (called by the compile CLI before
# ``_resolve_compile_provider``). The resolver itself trusts its caller to
# pass a concrete device from ``{cpu, gpu, npu}``.


# =============================================================================
# _resolve_quant_types tests
# =============================================================================


class TestResolveQuantTypes:
    """Test quantization type resolution from precision + explicit flags."""

    def test_defaults_without_precision(self):
        """No precision, no explicit types -> defaults (uint8, uint8)."""
        w, a = _resolve_quant_types(None, None, None)
        assert w == "uint8"
        assert a == "uint8"

    def test_precision_int8(self):
        """--precision int8 -> uint8 weights + uint8 activations."""
        w, a = _resolve_quant_types("int8", None, None)
        assert w == "uint8"
        assert a == "uint8"

    def test_precision_int16(self):
        """--precision int16 -> int16 weights + uint16 activations."""
        w, a = _resolve_quant_types("int16", None, None)
        assert w == "int16"
        assert a == "uint16"

    def test_explicit_weight_overrides_precision(self):
        """--precision int16 --weight-type uint8 -> uint8 weight, uint16 activation."""
        w, a = _resolve_quant_types("int16", "uint8", None)
        assert w == "uint8"
        assert a == "uint16"

    def test_explicit_activation_overrides_precision(self):
        """--precision int8 --activation-type int8 -> uint8 weight, int8 activation."""
        w, a = _resolve_quant_types("int8", None, "int8")
        assert w == "uint8"
        assert a == "int8"

    def test_explicit_both_override_precision(self):
        """Both explicit flags override precision entirely."""
        w, a = _resolve_quant_types("int16", "int8", "int8")
        assert w == "int8"
        assert a == "int8"

    def test_explicit_without_precision(self):
        """Explicit flags without precision use their values."""
        w, a = _resolve_quant_types(None, "int16", "uint16")
        assert w == "int16"
        assert a == "uint16"

    def test_precision_case_insensitive(self):
        w, a = _resolve_quant_types("INT8", None, None)
        assert w == "uint8"
        assert a == "uint8"

    def test_unknown_precision_uses_defaults(self):
        """Explicit non-quantized precision (e.g., fp16) is rejected."""
        import click

        with pytest.raises(click.BadParameter, match="not a supported quantization precision"):
            _resolve_quant_types("fp16", None, None)


class TestCompileDeviceDisplayLabel:
    """Device label in compile summary must reflect the resolved EPDeviceTarget.device."""

    def test_device_flag_shown_in_output(self, tmp_path):
        """--device gpu must appear in the Device line regardless of the EP.

        The old code used an EP-to-device lookup to infer the device from
        the EP name. The new code always prints the user-supplied --device
        flag directly, so the label is unambiguous.
        """
        from click.testing import CliRunner

        from winml.modelkit.commands.compile import compile

        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"fake")

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.output_path = None
        mock_result.compile_time = None
        mock_result.total_time = None

        with (
            patch(
                "winml.modelkit.commands.compile.resolve_device",
                return_value=_fake_ep_device("DmlExecutionProvider", "gpu"),
            ),
            patch("winml.modelkit.commands.compile.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.compiler.compile_onnx", return_value=mock_result),
            patch("winml.modelkit.compiler.WinMLCompileConfig"),
            # Make resolve_device succeed under the test runner's empty EP env
            # (it's the display label we're testing here, not EP resolution).
            # resolve_device now reads _get_device_ep_map_from_ort; populate both NPU
            # and GPU with QNN since --device gpu --ep qnn must be satisfiable.
            patch(
                "winml.modelkit.sysinfo.device._get_device_ep_map_from_ort",
                return_value={
                    "gpu": ("QNNExecutionProvider",),
                },
            ),
            patch(
                "winml.modelkit.sysinfo.device._get_available_eps",
                return_value=frozenset({"QNNExecutionProvider"}),
            ),
        ):
            result = CliRunner().invoke(
                compile, ["-m", str(model_file), "--device", "gpu", "--ep", "qnn"]
            )

        assert "Device: gpu" in result.output
        assert "Device: npu" not in result.output


# =============================================================================
# CLI <-> --config precedence (regression tests for Bug 1)
# =============================================================================


class TestQuantizeCliConfigPrecedence:
    """Verify CLI/config-file priority in `winml quantize`.

    Expected priority (well-designed CLI contract):
        CLI explicit option > config-file value > CLI option default

    Regression tests for the bug where ``from_dict`` filled missing JSON keys
    with dataclass defaults, which the precedence block then treated as if
    they came from the file - silently overriding ``--precision``.
    """

    @staticmethod
    def _setup(tmp_path):
        import numpy as np
        import onnx

        rng = np.random.default_rng(0)
        x = onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 4])
        y = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 2])
        w = onnx.numpy_helper.from_array(rng.standard_normal((4, 2), dtype=np.float32), "W")
        graph = onnx.helper.make_graph(
            [onnx.helper.make_node("MatMul", ["input", "W"], ["output"])],
            "tiny",
            [x],
            [y],
            [w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        model_path = tmp_path / "tiny.onnx"
        onnx.save(model, str(model_path))

        config_path = tmp_path / "bc.json"
        config_path.write_text('{"quant": {}}', encoding="utf-8")
        return model_path, config_path

    @staticmethod
    def _captured_config(runner_args, tmp_path):
        from click.testing import CliRunner

        from winml.modelkit.commands.quantize import quantize as quantize_cmd

        captured: dict[str, object] = {}

        def fake_quantize(model_path, output_path=None, config=None, **kwargs):
            captured["config"] = config
            result = MagicMock()
            result.success = True
            result.output_path = output_path
            result.nodes_quantized = 0
            result.total_time_seconds = 0.0
            result.errors = []
            return result

        with patch("winml.modelkit.quant.quantize_onnx", side_effect=fake_quantize):
            r = CliRunner().invoke(quantize_cmd, runner_args, obj={}, catch_exceptions=False)
        assert r.exit_code == 0, r.output
        return captured["config"], r.output

    # ---- Misbehavior A: explicit --precision must win, even with --config ----

    def test_a1_precision_int16_with_empty_config(self, tmp_path):
        model, bc = self._setup(tmp_path)
        cfg, _ = self._captured_config(
            [
                "-m",
                str(model),
                "--config",
                str(bc),
                "--precision",
                "int16",
                "--samples",
                "2",
            ],
            tmp_path,
        )
        assert cfg.weight_type == "int16", f"weight_type={cfg.weight_type}"
        assert cfg.activation_type == "uint16", f"activation_type={cfg.activation_type}"

    def test_a2_precision_w8a16_with_empty_config(self, tmp_path):
        model, bc = self._setup(tmp_path)
        cfg, _ = self._captured_config(
            [
                "-m",
                str(model),
                "--config",
                str(bc),
                "--precision",
                "w8a16",
                "--samples",
                "2",
            ],
            tmp_path,
        )
        assert cfg.weight_type == "uint8"
        assert cfg.activation_type == "uint16"

    def test_a3_precision_w16a16_with_empty_config(self, tmp_path):
        model, bc = self._setup(tmp_path)
        cfg, _ = self._captured_config(
            [
                "-m",
                str(model),
                "--config",
                str(bc),
                "--precision",
                "w16a16",
                "--samples",
                "2",
            ],
            tmp_path,
        )
        assert cfg.weight_type == "int16"
        assert cfg.activation_type == "uint16"

    @pytest.mark.parametrize(
        "precision,flags",
        [
            ("int16", []),
            ("W8A16", []),
            ("int16", ["--weight-type", "uint8"]),
            ("int16", ["--activation-type", "uint8"]),
        ],
    )
    def test_precision_beats_configured_types_but_keeps_type_flags(
        self, tmp_path, precision, flags
    ):
        import json

        from winml.modelkit.quant import WinMLQuantizationConfig

        model, bc = self._setup(tmp_path)
        saved = WinMLQuantizationConfig(weight_type="int8", activation_type="int8", samples=7)
        bc.write_text(json.dumps({"quant": saved.to_dict()}), encoding="utf-8")
        args = ["-m", str(model), "-p", precision, *flags]
        expected, _ = self._captured_config(args, tmp_path)
        actual, _ = self._captured_config([*args, "-c", str(bc)], tmp_path)

        assert actual.weight_type == expected.weight_type
        assert actual.activation_type == expected.activation_type
        assert actual.samples == saved.samples

    @pytest.mark.parametrize("flags", [[], ["-p", "auto"], ["-p", "dynamic"]])
    def test_configured_types_without_a_static_preset(self, tmp_path, flags):
        import json

        from winml.modelkit.quant import WinMLQuantizationConfig

        model, bc = self._setup(tmp_path)
        saved = WinMLQuantizationConfig(weight_type="int8", activation_type="int8")
        bc.write_text(json.dumps({"quant": saved.to_dict()}), encoding="utf-8")
        actual, _ = self._captured_config(["-m", str(model), "-c", str(bc), *flags], tmp_path)

        assert actual.weight_type == saved.weight_type
        if actual.mode == "static":
            assert actual.activation_type == saved.activation_type

    # ---- Misbehavior B: CLI sentinel must beat dataclass default ----

    def test_b4_partial_config_only_weight_type(self, tmp_path):
        """JSON sets only quant.weight_type=int16; activation_type must come from precision/default."""  # noqa: E501
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "bc_b4.json"
        bc.write_text('{"quant": {"weight_type": "int16"}}', encoding="utf-8")
        cfg, _ = self._captured_config(
            ["-m", str(model), "--config", str(bc), "--samples", "2"],
            tmp_path,
        )
        assert cfg.weight_type == "int16"
        assert cfg.activation_type == "uint8"
        # With --precision unset and JSON not setting activation_type, the
        # resolver falls back to default uint8 for activation. The contract:
        # JSON's silence about activation_type must not be misread as
        # "user wants uint8" - it stays at the CLI-default sentinel which
        # _resolve_quant_types then maps to uint8 (since precision is None).
        # But weight_type comes from JSON unambiguously. This pins the
        # weight_type value.

    def test_b5_partial_config_only_activation_type(self, tmp_path):
        """JSON sets only quant.activation_type=uint16; weight_type must come from precision/default."""  # noqa: E501
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "bc_b5.json"
        bc.write_text('{"quant": {"activation_type": "uint16"}}', encoding="utf-8")
        cfg, _ = self._captured_config(
            ["-m", str(model), "--config", str(bc), "--samples", "2"],
            tmp_path,
        )
        assert cfg.activation_type == "uint16"
        assert cfg.weight_type == "uint8"
        # With JSON not setting weight_type, weight_type stays at CLI sentinel
        # None, _resolve_quant_types falls back to uint8. Pin activation_type.

    def test_explicit_cli_weight_type_beats_config(self, tmp_path):
        """Explicit --weight-type wins over JSON value."""
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "bc_cli_win.json"
        bc.write_text('{"quant": {"weight_type": "uint8"}}', encoding="utf-8")
        cfg, _ = self._captured_config(
            [
                "-m",
                str(model),
                "--config",
                str(bc),
                "--weight-type",
                "int16",
                "--samples",
                "2",
            ],
            tmp_path,
        )
        assert cfg.weight_type == "int16"

    def test_config_value_used_when_no_cli(self, tmp_path):
        """Config value wins over CLI default when user didn't override."""
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "bc_use.json"
        bc.write_text(
            '{"quant": {"calibration_method": "entropy", "samples": 7}}',
            encoding="utf-8",
        )
        cfg, _output = self._captured_config(
            ["-m", str(model), "--config", str(bc)],
            tmp_path,
        )
        assert cfg.calibration_method == "entropy"
        assert cfg.samples == 7


class TestQuantizeConfigValidation:
    """Build-config parse/shape errors surface as friendly click.UsageError."""

    @staticmethod
    def _setup(tmp_path):
        return TestQuantizeCliConfigPrecedence._setup(tmp_path)

    @staticmethod
    def _invoke(args):
        from click.testing import CliRunner

        from winml.modelkit.commands.quantize import quantize as quantize_cmd

        return CliRunner().invoke(quantize_cmd, args, obj={}, catch_exceptions=False)

    def test_malformed_json_raises_usage_error(self, tmp_path):
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "bad.json"
        bc.write_text('{"quant":', encoding="utf-8")
        r = self._invoke(["-m", str(model), "--config", str(bc)])
        assert r.exit_code != 0
        assert "Invalid JSON in build config" in r.output

    def test_empty_config_raises_usage_error(self, tmp_path):
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "empty.json"
        bc.write_text("", encoding="utf-8")
        r = self._invoke(["-m", str(model), "--config", str(bc)])
        assert r.exit_code != 0
        assert "Config file is empty" in r.output

    def test_non_object_top_level_raises_usage_error(self, tmp_path):
        model, _ = self._setup(tmp_path)
        bc = tmp_path / "list.json"
        bc.write_text("[]", encoding="utf-8")
        r = self._invoke(["-m", str(model), "--config", str(bc)])
        assert r.exit_code != 0
        assert "Build config must be a JSON object" in r.output


class TestQuantizePrecisionValidation:
    """Regression tests for issue #555.

    `winml quantize --precision <unknown>` must reject the value before
    running quantization, instead of silently falling back to uint8/uint8
    and printing "Success!".
    """

    @staticmethod
    def _invoke(args):
        from click.testing import CliRunner

        from winml.modelkit.commands.quantize import quantize as quantize_cmd

        return CliRunner().invoke(quantize_cmd, args, obj={}, catch_exceptions=False)

    @pytest.mark.parametrize(
        "bad_precision",
        ["banana", "fp64", "w4a4", "w2a8"],
    )
    def test_unknown_precision_rejected(self, tmp_path, bad_precision):
        model, _ = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        ran: dict[str, bool] = {"called": False}

        def fake_quantize(*_args, **_kwargs):
            ran["called"] = True
            raise AssertionError("quantize_onnx must not be called for invalid precision")

        with patch("winml.modelkit.quant.quantize_onnx", side_effect=fake_quantize):
            r = self._invoke(["-m", str(model), "--precision", bad_precision])

        assert r.exit_code != 0, r.output
        assert "not a supported quantization precision" in r.output
        assert ran["called"] is False

    @pytest.mark.parametrize("invalid", ["banana", "w4a4", "fp32"])
    def test_rejects_invalid_later_precision_before_pipeline_runs(self, tmp_path, invalid):
        from winml.modelkit.quant import Quantizer, QuantizeResult

        model, _ = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        output = tmp_path / "new" / "result.onnx"
        with patch.object(
            Quantizer, "run", return_value=QuantizeResult(success=True, output_path=output)
        ) as run:
            result = self._invoke(
                ["-m", str(model), "-p", "int8", "-p", invalid, "-o", str(output)]
            )

        assert result.exit_code != 0, result.output
        assert invalid in result.output
        assert "not a supported quantization precision" in result.output
        run.assert_not_called()
        assert not output.parent.exists()

    @pytest.mark.parametrize(
        "precisions, options, use_config",
        [
            (("int8", "w8a16", "int16", "auto"), [], False),
            (("int16", "int8"), ["--weight-type", "int8"], False),
            (("int8", "int16"), ["--activation-type", "int8"], False),
            (("INT16", "dynamic", "int4", "W4A32", "fp16"), ["--reduce-range"], False),
            (("auto", "int8", "dynamic", "int16"), [], True),
            (("int16", "auto"), ["--activation-type", "int8"], True),
        ],
    )
    def test_each_pipeline_pass_matches_its_standalone_config(
        self, tmp_path, precisions, options, use_config
    ):
        from winml.modelkit.quant import Quantizer, QuantizeResult

        model, path = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        args = ["-m", str(model), *options]
        config_flags = []
        if use_config:
            path.write_text('{"quant": {"weight_type": "int8", "activation_type": "uint16"}}')
            config_flags = ["-c", str(path)]
        expected = []
        for p in precisions:
            # Only passes without explicit static dtypes inherit these JSON defaults.
            defaults = config_flags if p in {"auto", "dynamic"} else []
            single, _ = TestQuantizeCliConfigPrecedence._captured_config(
                [*args, *defaults, "-p", p], tmp_path
            )
            expected.append(single)
        flags = [flag for p in precisions for flag in ("-p", p)]
        with patch.object(
            Quantizer,
            "run",
            autospec=True,
            return_value=QuantizeResult(success=True, output_path=tmp_path / "result.onnx"),
        ) as run:
            result = self._invoke([*args, *config_flags, *flags])

        assert result.exit_code == 0, result.output
        run.assert_called_once()
        passes = run.call_args.args[0].passes
        assert [step.config for step in passes] == expected


class TestQuantizeMultiPrecisionDiskFull:
    """The multi-precision pipeline drives Quantizer directly (bypassing
    quantize_onnx), so it must apply the same disk-full/corruption guard:
    a truncated/empty input must surface a clear error instead of ORT's opaque
    "Failed to find proper ai.onnx domain" — parity with the single-precision
    path, which routes through quantize_onnx.
    """

    @staticmethod
    def _invoke(args):
        from click.testing import CliRunner

        from winml.modelkit.commands.quantize import quantize as quantize_cmd

        return CliRunner().invoke(quantize_cmd, args, obj={}, catch_exceptions=False)

    def test_empty_input_model_surfaces_clear_error(self, tmp_path):
        model = tmp_path / "truncated.onnx"
        model.write_bytes(b"")  # zero-byte artifact left by a disk-full write

        # Two precisions -> len(precision) > 1 -> _run_multi_precision path.
        r = self._invoke(["-m", str(model), "-p", "int4", "-p", "fp16"])

        assert r.exit_code != 0, r.output
        # Collapse rich console wrapping before substring checks.
        normalized = " ".join(r.output.split()).lower()
        assert "disk space" in normalized
        assert "failed to find proper ai.onnx domain" not in normalized


class TestOverwriteGuard:
    """The shared --overwrite/--no-overwrite guard on quantize (file) and
    compile (directory) outputs. Cross-checks the wiring of
    ``cli_utils.guard_output`` into real commands."""

    @staticmethod
    def _quantize(args, tmp_path, *, expect_called: bool):
        from click.testing import CliRunner

        from winml.modelkit.commands.quantize import quantize as quantize_cmd

        called: dict[str, bool] = {"v": False}

        def fake_quantize(model_path, output_path=None, config=None, **kwargs):
            called["v"] = True
            result = MagicMock()
            result.success = True
            result.output_path = output_path
            result.nodes_quantized = 0
            result.total_time_seconds = 0.0
            result.errors = []
            return result

        with patch("winml.modelkit.quant.quantize_onnx", side_effect=fake_quantize):
            r = CliRunner().invoke(quantize_cmd, args, obj={}, catch_exceptions=False)
        assert called["v"] is expect_called, r.output
        return r

    def test_quantize_existing_output_blocked(self, tmp_path):
        model, _ = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        out = tmp_path / "q.onnx"
        out.write_text("ORIGINAL")
        # quantize_onnx must NOT run; the guard fires before any work (and before
        # the quantizer's destructive stale-sidecar cleanup).
        r = self._quantize(["-m", str(model), "-o", str(out)], tmp_path, expect_called=False)
        assert r.exit_code != 0
        assert "already exists" in r.output
        assert "--overwrite" in r.output
        assert out.read_text() == "ORIGINAL"

    def test_quantize_existing_output_allowed_with_overwrite(self, tmp_path):
        model, _ = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        out = tmp_path / "q.onnx"
        out.write_text("ORIGINAL")
        r = self._quantize(
            ["-m", str(model), "-o", str(out), "--overwrite"], tmp_path, expect_called=True
        )
        assert r.exit_code == 0, r.output

    def test_quantize_default_derived_output_guarded(self, tmp_path):
        """The guard covers the defaulted ``{stem}_quantized.onnx`` path, not just -o."""
        model, _ = TestQuantizeCliConfigPrecedence._setup(tmp_path)
        default_out = model.parent / f"{model.stem}_quantized.onnx"
        default_out.write_text("ORIGINAL")
        r = self._quantize(["-m", str(model)], tmp_path, expect_called=False)
        assert r.exit_code != 0
        assert "already exists" in r.output

    @staticmethod
    def _compile(args, tmp_path, *, expect_called: bool):
        from click.testing import CliRunner

        from winml.modelkit.commands.compile import compile as compile_cmd

        called: dict[str, bool] = {"v": False}
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.output_path = tmp_path / "model_compiled.onnx"
        mock_result.compile_time = 1.0
        mock_result.total_time = 1.5

        def fake_compile(*_args, **_kwargs):
            called["v"] = True
            return mock_result

        with (
            patch(
                "winml.modelkit.commands.compile.resolve_device",
                return_value=EPDeviceTarget(ep="qnn", device="npu"),
            ),
            patch("winml.modelkit.commands.compile.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.compiler.compile_onnx", side_effect=fake_compile),
        ):
            r = CliRunner().invoke(compile_cmd, args, catch_exceptions=False)
        assert called["v"] is expect_called, r.output
        return r

    def test_compile_non_empty_output_dir_blocked(self, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "stale.onnx").write_bytes(b"old")
        r = self._compile(
            ["-m", str(model), "--device", "npu", "--ep", "qnn", "--output-dir", str(out_dir)],
            tmp_path,
            expect_called=False,
        )
        assert r.exit_code != 0
        assert "not empty" in r.output
        assert "--overwrite" in r.output

    def test_compile_empty_output_dir_ok(self, tmp_path):
        """An existing but empty output dir does not trip the guard."""
        model = tmp_path / "model.onnx"
        model.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        r = self._compile(
            ["-m", str(model), "--device", "npu", "--ep", "qnn", "--output-dir", str(out_dir)],
            tmp_path,
            expect_called=True,
        )
        assert r.exit_code == 0, r.output

    def test_compile_non_empty_output_dir_allowed_with_overwrite(self, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "stale.onnx").write_bytes(b"old")
        r = self._compile(
            [
                "-m",
                str(model),
                "--device",
                "npu",
                "--ep",
                "qnn",
                "--output-dir",
                str(out_dir),
                "--overwrite",
            ],
            tmp_path,
            expect_called=True,
        )
        assert r.exit_code == 0, r.output
