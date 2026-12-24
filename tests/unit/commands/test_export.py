# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for export command using export_onnx() as single implementation path.

This test module validates that export command:
1. Uses export_onnx() instead of HTPExporter directly
2. Properly handles ExportConfig construction
3. Correctly passes through configuration options
"""

from __future__ import annotations

import json
import shlex
from inspect import getdoc
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner


@pytest.fixture
def runner() -> CliRunner:
    """Create a CLI test runner."""
    return CliRunner()


@pytest.fixture
def mock_export_onnx():
    """Mock export_onnx function to avoid actual model loading."""
    with patch("winml.modelkit.export.export_pytorch") as mock:
        mock.return_value = Path("test_output.onnx")
        yield mock


@pytest.fixture
def mock_load_hf_model():
    """Mock load_hf_model to return a minimal mock model."""
    with patch("winml.modelkit.loader.load_hf_model") as mock:
        mock_model = MagicMock()
        mock_model.eval = MagicMock()
        mock.return_value = (mock_model, None, "image-classification")
        yield mock


class TestExportCLIInterface:
    """Test export command CLI interface."""

    def test_export_help_shows_all_options(self, runner: CliRunner) -> None:
        """Test export --help shows all expected options."""
        from winml.modelkit.commands.export import export

        result = runner.invoke(export, ["--help"])
        assert result.exit_code == 0

        # Required options
        assert "--model" in result.output
        assert "-m" in result.output
        assert "--output" in result.output
        assert "-o" in result.output
        assert "--batch-size" in result.output

        # Optional flags
        assert "--verbose" in result.output
        assert "-v" in result.output
        assert "--with-report" in result.output
        assert "--no-with-report" in result.output
        assert "--hierarchy" in result.output
        assert "--no-hierarchy" in result.output
        assert "--dynamo" in result.output
        assert "--no-dynamo" in result.output
        assert "--torch-module" in result.output
        assert "--input-specs" in result.output
        assert "--export-config" in result.output
        assert "--dynamic-axes" in result.output
        assert "--submodel" in result.output
        assert "--target" in result.output
        assert "--options" not in result.output
        assert "--additional-options" not in result.output
        assert "--exporter" not in result.output
        assert "--cgc-option " not in result.output

    def test_cgc_guards_external_weight_sidecar_before_export(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        from winml.modelkit.commands.export import export
        from winml.modelkit.export.cgc import CGCExporter

        source = tmp_path / "source.onnx"
        output = tmp_path / "model.mlir"
        output.with_name(f"{output.name}.data").write_bytes(b"existing")
        source.write_bytes(b"onnx")

        with patch.object(CGCExporter, "export_onnx") as backend_export:
            result = runner.invoke(
                export,
                [
                    "--model",
                    str(source),
                    "--output",
                    str(output),
                    "--target",
                    "cgir",
                    "--cgc-options",
                    "external-weights=true",
                ],
            )

        assert result.exit_code != 0
        assert "Output sidecar" in result.output
        assert "model.mlir.data" in result.output
        backend_export.assert_not_called()

    @pytest.mark.parametrize("onnx_input", [False, True])
    @pytest.mark.parametrize("config_flag", ["cli", "--export-config", "-c", "both"])
    @pytest.mark.parametrize("override", [False, True])
    def test_target_config_and_cli_option_precedence(
        self, runner, tmp_path, onnx_input, config_flag, override
    ):
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.export.cgc import CGCExporter, CGCOptions

        settings = {
            "target": "cgir",
            "options": {
                "external_weights": "invalid" if override else True,
                "update_opset": False,
                "freeze_dims": "height=720,width=1280",
            },
            "dynamo": True,
        }
        config_path = tmp_path / "export.json"
        config_path.write_text(
            json.dumps({"export": settings} if config_flag == "-c" else settings)
        )
        source = tmp_path / "source.onnx"
        source.write_bytes(b"onnx")
        args = [
            "-m",
            str(source) if onnx_input else "test-model",
            "-o",
            str(tmp_path / "model.mlir"),
        ]
        if config_flag == "cli":
            args += ["--target", settings["target"]]
            if not override:
                for key, value in settings["options"].items():
                    args += ["--cgc-options", f"{key}={value}"]
        elif config_flag == "both":
            build_path = tmp_path / "build.json"
            build_path.write_text(json.dumps({"export": settings}))
            config_path.write_text(
                json.dumps(
                    {
                        "options": {"topo_sort_nodes": True, "update-opset": True},
                    }
                )
            )
            args += ["-c", str(build_path), "--export-config", str(config_path)]
        else:
            args += [config_flag, str(config_path)]
        if override:
            args += [
                "--cgc-options",
                "external-weights=true",
                "--cgc-options",
                "external-weights=false",
            ]
        method = "export_onnx" if onnx_input else "export_pytorch"
        with (
            patch.object(CGCExporter, method, autospec=True) as backend,
            patch("winml.modelkit.export.export_pytorch") as onnx_backend,
            patch("winml.modelkit.loader.load_hf_model", return_value=(MagicMock(), None, None)),
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=None,
            ),
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(WinMLExportConfig(), None),
            ),
        ):
            result = runner.invoke(export, args)
        assert result.exit_code == 0, result.output
        backend.assert_called_once()
        onnx_backend.assert_not_called()
        assert backend.call_args.args[0].options == CGCOptions(
            external_weights=not override,
            update_opset=config_flag == "both" or (config_flag == "cli" and override),
            topo_sort_nodes=config_flag == "both",
            freeze_dims=(
                "" if config_flag == "cli" and override else settings["options"]["freeze_dims"]
            ),
        )
        if not onnx_input:
            config = backend.call_args.kwargs["export_config"]
            assert config.target == ("onnx" if config_flag == "cli" else settings["target"])
            assert config.dynamo is (False if config_flag == "cli" else settings["dynamo"])

    @pytest.mark.parametrize("target", ["onnx", "cgir"])
    @pytest.mark.parametrize("config_flag", ["-c", "--export-config"])
    def test_explicit_target_overrides_export_config(self, runner, tmp_path, target, config_flag):
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.export.cgc import CGCExporter
        from winml.modelkit.utils.constants import EXPORT_TARGETS

        config_path = tmp_path / "export.json"
        configured_target = next(t for t in EXPORT_TARGETS if t != target)
        settings = {"target": configured_target}
        config_path.write_text(
            json.dumps({"export": settings} if config_flag == "-c" else settings)
        )
        with (
            patch.object(CGCExporter, "export_pytorch") as cgc_backend,
            patch("winml.modelkit.export.export_pytorch") as onnx_backend,
            patch("winml.modelkit.loader.load_hf_model", return_value=(MagicMock(), None, None)),
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=None,
            ),
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(WinMLExportConfig(), None),
            ),
        ):
            result = runner.invoke(
                export,
                [
                    "-m",
                    "test-model",
                    "-o",
                    str(tmp_path / "model.out"),
                    config_flag,
                    str(config_path),
                    "--target",
                    target,
                ],
            )
        assert result.exit_code == 0, result.output
        selected, unused = (
            (onnx_backend, cgc_backend) if target == "onnx" else (cgc_backend, onnx_backend)
        )
        selected.assert_called_once()
        unused.assert_not_called()
        assert selected.call_args.kwargs["export_config"].target == configured_target

    @pytest.mark.parametrize(
        "settings",
        [
            {"target": "invalid"},
            {"options": {"external_weights": True}},
            {"target": "cgir", "options": []},
            {"target": "cgir", "options": {"unknown": True}},
            {"target": "cgir", "options": {"external_weights": "invalid"}},
        ],
    )
    def test_invalid_target_config_rejected_before_onnx_export(self, runner, tmp_path, settings):
        from winml.modelkit.commands.export import export
        from winml.modelkit.export.cgc import CGCExporter

        config_path = tmp_path / "export.json"
        config_path.write_text(json.dumps(settings))
        source = tmp_path / "source.onnx"
        source.write_bytes(b"onnx")
        with patch.object(CGCExporter, "export_onnx") as backend:
            result = runner.invoke(
                export,
                [
                    "-m",
                    str(source),
                    "-o",
                    str(tmp_path / "model.mlir"),
                    "--export-config",
                    str(config_path),
                ],
            )
        assert result.exit_code != 0
        assert "requires a HuggingFace model ID" not in result.output
        backend.assert_not_called()

    def test_export_help_examples_run(self, runner: CliRunner, tmp_path: Path) -> None:
        """Every command example in export help should execute without crashing."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        # The composite (t5) examples exercise the sub-model path, so keep
        # resolution offline: report t5 as a composite (encoder/decoder) and
        # everything else as a plain single model.
        def _fake_resolve_composite(
            model_id: str,
            task: str | None = None,
            *,
            trust_remote_code: bool = False,
        ):
            if "t5" in model_id:
                return {"encoder": "translation", "decoder": "translation"}
            return None

        doc = getdoc(export) or ""
        examples = [
            line.strip() for line in doc.splitlines() if line.strip().startswith("winml export")
        ]
        assert examples, "Expected at least one winml export example in help docstring"

        specs_file = tmp_path / "inputs.json"
        specs_file.write_text(json.dumps({"input_ids": {"dtype": "int64", "shape": [1, 8]}}))
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"opset_version": 17}))
        dynamic_axes_file = tmp_path / "dynamic_axes.json"
        dynamic_axes_file.write_text(json.dumps({"input_ids": {"0": "batch"}}))

        mock_export_cfg = WinMLExportConfig()
        mock_loader_cfg = WinMLLoaderConfig(task="feature-extraction", model_type="bert")

        with (
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch("winml.modelkit.export.export_pytorch", return_value=tmp_path / "ok.onnx"),
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(mock_export_cfg, mock_loader_cfg),
            ),
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                side_effect=_fake_resolve_composite,
            ) as mock_resolve_composite,
        ):
            mock_model = MagicMock()
            mock_load.return_value = (mock_model, None, "feature-extraction")
            saw_input_specs_example = False
            saw_export_config_example = False

            for example in examples:
                try:
                    tokens = shlex.split(example)
                except ValueError as e:
                    pytest.fail(f"Unable to parse example command: {example!r} ({e})")
                if len(tokens) < 2 or tokens[0] != "winml" or tokens[1] != "export":
                    pytest.fail(f"Malformed export example command: {example!r}")
                args = tokens[2:]  # drop "winml export"
                args = [str(specs_file) if arg == "inputs.json" else arg for arg in args]
                args = [str(config_file) if arg == "config.json" else arg for arg in args]
                args = [
                    str(dynamic_axes_file) if arg == "dynamic_axes.json" else arg for arg in args
                ]
                args = [str(tmp_path / arg) if arg.endswith(".onnx") else arg for arg in args]
                saw_input_specs_example |= str(specs_file) in args
                saw_export_config_example |= str(config_file) in args

                result = runner.invoke(export, args, obj={"debug": False})
                assert result.exit_code == 0, f"Example failed: {example}\n{result.output}"

        assert saw_input_specs_example
        assert saw_export_config_example
        # The --submodel example must actually reach composite detection rather
        # than silently hitting the Hub, so confirm it was exercised.
        assert mock_resolve_composite.called

    def test_export_requires_model(self, runner: CliRunner) -> None:
        """Test export fails without --model argument."""
        from winml.modelkit.commands.export import export

        result = runner.invoke(export, ["--output", "test.onnx"])
        assert result.exit_code != 0
        assert "model" in result.output.lower() or "required" in result.output.lower()

    def test_export_requires_output(self, runner: CliRunner) -> None:
        """Test export fails without --output argument."""
        from winml.modelkit.commands.export import export

        result = runner.invoke(export, ["--model", "test-model"])
        assert result.exit_code != 0
        assert "output" in result.output.lower() or "required" in result.output.lower()


class TestExportUsesExportOnnx:
    """Test export uses export_onnx() as single implementation path."""

    def test_export_calls_export_onnx(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export delegates to export_onnx() correctly."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
            ],
            obj={"debug": False},
        )

        # Should call export_onnx
        assert mock_export_onnx.called, "export_onnx should be called"

        # Verify call arguments
        call_kwargs = mock_export_onnx.call_args.kwargs
        assert "model" in call_kwargs
        assert "output_path" in call_kwargs
        assert "export_config" in call_kwargs
        assert "model_id" in call_kwargs
        assert call_kwargs["model_id"] == "test-model"

    def test_export_resolves_portable_compatibility_by_default(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Standalone exports should get the same portable policy as build configs."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig

        with patch(
            "winml.modelkit.export.resolve_export_config",
            return_value=(WinMLExportConfig(), MagicMock()),
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "test-model",
                    "--output",
                    str(tmp_path / "model.onnx"),
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = mock_export_onnx.call_args.kwargs["export_config"]
        assert cfg.compatibility.transformers_attention == "eager"

    def test_export_passes_verbose_flag(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --verbose flag is passed to export_onnx."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--verbose"],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        assert call_kwargs["verbose"] is True

    def test_export_passes_with_report_flag(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --with-report flag is passed to export_onnx."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--with-report"],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        assert call_kwargs["enable_reporting"] is True

    def test_export_passes_detected_task(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test detected task is passed to export_onnx."""
        from winml.modelkit.commands.export import export

        # Mock returns "image-classification" as detected task
        mock_load_hf_model.return_value = (MagicMock(), None, "text-classification")

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        assert call_kwargs["task"] == "text-classification"


class TestExportExportConfig:
    """Test ExportConfig construction in export command."""

    def test_export_creates_export_config(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export creates ExportConfig dataclass."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        assert "export_config" in call_kwargs
        assert isinstance(call_kwargs["export_config"], WinMLExportConfig)

    def test_export_clean_onnx_disables_hierarchy_tags(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --clean-onnx sets enable_hierarchy_tags=False and emits deprecation warning."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--clean-onnx"],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.enable_hierarchy_tags is False
        assert "--clean-onnx is deprecated" in result.output

    def test_export_no_hierarchy_disables_hierarchy_tags(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --no-hierarchy sets enable_hierarchy_tags=False."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--no-hierarchy"],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.enable_hierarchy_tags is False

    def test_export_default_enables_hierarchy_tags(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test default behavior enables hierarchy tags."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.enable_hierarchy_tags is True


class TestExportConfigFiles:
    """Test export handling of JSON configuration files."""

    def test_export_loads_export_config_json(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --export-config loads JSON configuration."""
        from winml.modelkit.commands.export import export

        # Create config file
        config_file = tmp_path / "config.json"
        config_data = {"opset_version": 15, "do_constant_folding": False}
        config_file.write_text(json.dumps(config_data))

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--export-config",
                str(config_file),
            ],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.opset_version == 15
        assert config.do_constant_folding is False

    def test_export_loads_input_specs_json(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --input-specs loads JSON input specifications."""
        from winml.modelkit.commands.export import export

        # Create input specs file
        specs_file = tmp_path / "inputs.json"
        specs_data = {
            "pixel_values": {"dtype": "float32", "shape": [1, 3, 224, 224]},
            "input_ids": {"dtype": "int64", "shape": [1, 128]},
        }
        specs_file.write_text(json.dumps(specs_data))

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--input-specs",
                str(specs_file),
            ],
            obj={"debug": False},
        )

        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.input_tensors is not None
        assert len(config.input_tensors) == 2

    def test_export_loads_dynamic_axes_json(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --dynamic-axes loads and normalizes JSON dynamic axes."""
        from winml.modelkit.commands.export import export

        dynamic_axes_file = tmp_path / "dynamic_axes.json"
        dynamic_axes_file.write_text(
            json.dumps(
                {
                    "input_ids": {"0": "batch", "1": "sequence"},
                    "logits": {"0": "batch"},
                }
            )
        )

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--dynamic-axes",
                str(dynamic_axes_file),
            ],
            obj={"debug": False},
        )

        assert result.exit_code == 0, result.output
        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.dynamic_axes == {
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch"},
        }

    def test_export_input_specs_symbolic_shape_infers_dynamic_axes(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Symbolic dims in --input-specs become dynamic axes."""
        from winml.modelkit.commands.export import export

        specs_file = tmp_path / "inputs.json"
        specs_file.write_text(
            json.dumps(
                {
                    "input_ids": {
                        "dtype": "int64",
                        "shape": ["batch", "sequence"],
                    }
                }
            )
        )

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--input-specs",
                str(specs_file),
            ],
            obj={"debug": False},
        )

        assert result.exit_code == 0, result.output
        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.input_tensors is not None
        assert config.input_tensors[0].shape == ("batch", "sequence")
        assert config.dynamic_axes == {"input_ids": {0: "batch", 1: "sequence"}}

    def test_export_dynamic_axes_overrides_export_config(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Dedicated --dynamic-axes has CLI precedence over --export-config."""
        from winml.modelkit.commands.export import export

        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"dynamic_axes": {"input_ids": {"0": "old"}}}))
        dynamic_axes_file = tmp_path / "dynamic_axes.json"
        dynamic_axes_file.write_text(json.dumps({"input_ids": {"0": "batch"}}))

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--export-config",
                str(config_file),
                "--dynamic-axes",
                str(dynamic_axes_file),
            ],
            obj={"debug": False},
        )

        assert result.exit_code == 0, result.output
        call_kwargs = mock_export_onnx.call_args.kwargs
        config = call_kwargs["export_config"]
        assert config.dynamic_axes == {"input_ids": {0: "batch"}}

    def test_export_invalid_export_config_raises(
        self,
        runner: CliRunner,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test invalid --export-config raises ClickException."""
        from winml.modelkit.commands.export import export

        # Create invalid JSON file
        config_file = tmp_path / "invalid.json"
        config_file.write_text("{ invalid json }")

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--export-config",
                str(config_file),
            ],
            obj={"debug": False},
        )

        assert result.exit_code != 0
        assert "Invalid JSON in --export-config" in result.output


class TestExportWarnings:
    """Test export warning messages for unsupported options."""

    def test_export_warns_on_torch_module(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test --torch-module shows warning (not yet supported)."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            [
                "--model",
                "test-model",
                "--output",
                str(output_path),
                "--torch-module",
                "LayerNorm,Embedding",
            ],
            obj={"debug": False},
        )

        assert "not yet supported" in result.output or "Warning" in result.output

    def test_export_dynamo_disabled_by_default(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """TorchScript is the default exporter when neither flag is passed."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": False},
        )

        config = mock_export_onnx.call_args.kwargs["export_config"]
        assert config.dynamo is False
        assert "not yet supported" not in result.output

    def test_export_dynamo_flag_enables_dynamo(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--dynamo reaches WinMLExportConfig.dynamo and no longer warns."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        result = runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--dynamo"],
            obj={"debug": False},
        )

        config = mock_export_onnx.call_args.kwargs["export_config"]
        assert config.dynamo is True
        assert "not yet supported" not in result.output

    def test_export_no_dynamo_selects_torchscript(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--no-dynamo selects the legacy TorchScript exporter."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path), "--no-dynamo"],
            obj={"debug": False},
        )

        config = mock_export_onnx.call_args.kwargs["export_config"]
        assert config.dynamo is False


class TestExportErrorHandling:
    """Test export error handling."""

    def test_export_handles_model_load_error(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Test export handles model loading errors gracefully."""
        from winml.modelkit.commands.export import export

        with patch("winml.modelkit.loader.load_hf_model") as mock:
            mock.side_effect = Exception("Model not found")

            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                ["--model", "nonexistent-model", "--output", str(output_path)],
                obj={"debug": False},
            )

            assert result.exit_code != 0
            assert "Export failed" in result.output or "error" in result.output.lower()

    def test_export_handles_export_onnx_error(
        self,
        runner: CliRunner,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export handles export_onnx() errors gracefully."""
        from winml.modelkit.commands.export import export

        with patch("winml.modelkit.export.export_pytorch") as mock:
            mock.side_effect = RuntimeError("ONNX export failed")

            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                ["--model", "test-model", "--output", str(output_path)],
                obj={"debug": False},
            )

            assert result.exit_code != 0
            assert "Export failed" in result.output

    def test_export_logs_error_without_traceback_when_not_debug(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Non-debug mode should log a plain error instead of exception traceback."""
        from winml.modelkit.commands.export import export

        with (
            patch("winml.modelkit.loader.load_hf_model", side_effect=ValueError("boom")),
            patch("winml.modelkit.commands.export.logger") as mock_logger,
        ):
            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                ["--model", "test-model", "--output", str(output_path)],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        mock_logger.error.assert_called_once()
        mock_logger.exception.assert_not_called()

    def test_export_logs_traceback_when_debug_enabled(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Debug mode should keep traceback logging for diagnosis."""
        from winml.modelkit.commands.export import export

        with (
            patch("winml.modelkit.loader.load_hf_model", side_effect=ValueError("boom")),
            patch("winml.modelkit.commands.export.logger") as mock_logger,
        ):
            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                ["--model", "test-model", "--output", str(output_path)],
                obj={"debug": True},
            )

        assert result.exit_code != 0
        mock_logger.exception.assert_called_once_with("Export failed")


class TestExportAutoResolveInputTensors:
    """Test export auto-resolves input_tensors via resolve_export_config."""

    def test_export_uses_resolve_export_config(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export uses resolve_export_config for input_tensors when no --input-specs."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import InputTensorSpec, WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        # Create mock return values for resolve_export_config
        mock_export_cfg = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(1, 3, 224, 224)),
            ],
        )
        mock_loader_cfg = WinMLLoaderConfig(
            task="image-classification",
            model_type="resnet",
        )

        with (
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(mock_export_cfg, mock_loader_cfg),
            ),
        ):
            mock_model = MagicMock()
            mock_load.return_value = (mock_model, None, "image-classification")

            output_path = tmp_path / "model.onnx"
            runner.invoke(
                export,
                ["--model", "test-model", "--output", str(output_path)],
                obj={"debug": False},
            )

            # Verify export_onnx was called with input_tensors in config
            call_kwargs = mock_export_onnx.call_args.kwargs
            config = call_kwargs["export_config"]
            assert config.input_tensors is not None

    def test_export_applies_batch_size_to_resolution_and_export_config(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--batch-size controls both generated input shapes and export metadata."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import InputTensorSpec, WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        resolved_config = WinMLExportConfig(
            batch_size=2,
            input_tensors=[
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(2, 3, 224, 224)),
            ],
        )
        loader_config = WinMLLoaderConfig(task="image-classification", model_type="resnet")

        with (
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(resolved_config, loader_config),
            ) as mock_resolve,
        ):
            mock_load.return_value = (MagicMock(), None, "image-classification")
            result = runner.invoke(
                export,
                [
                    "--model",
                    "microsoft/resnet-50",
                    "--output",
                    str(tmp_path / "model.onnx"),
                    "--batch-size",
                    "2",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        mock_resolve.assert_called_once_with(
            model_id="microsoft/resnet-50",
            task=None,
            batch_size=2,
            shape_config=None,
            trust_remote_code=False,
        )
        config = mock_export_onnx.call_args.kwargs["export_config"]
        assert config.batch_size == 2
        assert config.input_tensors is not None
        assert config.input_tensors[0].shape == (2, 3, 224, 224)


class TestExportTaskValidation:
    """Test export surfaces (model, task) incompatibility cleanly.

    Mirrors `winml config`'s behavior: a `ValueError` raised by Optimum's
    `TasksManager` for an unsupported (model_type, task) pair must surface as
    a clean `click.UsageError` instead of falling through to a misleading
    "Unrecognized configuration class" traceback from `load_hf_model`.

    The narrow exception type (`ONNXConfigNotFoundError`, a `ValueError`
    subclass) used for models not registered in Optimum at all must continue
    to be swallowed so registry-only models (e.g., BLIP-style) are unaffected.
    """

    def test_export_raises_usage_error_for_incompatible_task(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """Incompatible (model, task) -> clean UsageError, no misleading traceback.

        Mocks the same ValueError that Optimum's TasksManager raises (and that
        `winml config` already surfaces) to confirm the export command now
        propagates it instead of swallowing it.
        """
        from winml.modelkit.commands.export import export

        optimum_message = (
            "resnet doesn't support task text-classification for the onnx backend. "
            "Supported tasks are: feature-extraction, image-classification."
        )

        with (
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch(
                "winml.modelkit.export.resolve_export_config",
                side_effect=ValueError(optimum_message),
            ),
            patch("winml.modelkit.export.export_pytorch") as mock_export,
        ):
            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                [
                    "--model",
                    "microsoft/resnet-50",
                    "--task",
                    "text-classification",
                    "--output",
                    str(output_path),
                ],
                obj={"debug": False},
            )

            assert result.exit_code != 0, (
                f"Expected non-zero exit, got {result.exit_code}\n{result.output}"
            )
            # Exact Optimum message is preserved verbatim, matching `winml config`.
            assert optimum_message in result.output
            # Should NOT be wrapped with the generic "Export failed:" prefix
            # (that's the swallowed-then-rethrown path we're avoiding).
            assert "Export failed" not in result.output
            # Should fail fast — never reach model loading or actual export.
            mock_load.assert_not_called()
            mock_export.assert_not_called()

    def test_export_continues_when_onnx_config_not_found(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """ONNXConfigNotFoundError (model not in Optimum) -> command continues.

        Guards against the regression where naively catching `ValueError`
        would also catch `ONNXConfigNotFoundError` (a `ValueError` subclass)
        and break models that rely on MODEL_BUILD_CONFIGS or manual specs.
        """
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import ONNXConfigNotFoundError

        with (
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch(
                "winml.modelkit.export.resolve_export_config",
                side_effect=ONNXConfigNotFoundError(
                    "No OnnxConfig registered for model_type='some-custom-model'..."
                ),
            ),
        ):
            mock_model = MagicMock()
            mock_load.return_value = (mock_model, None, "feature-extraction")

            output_path = tmp_path / "model.onnx"
            result = runner.invoke(
                export,
                ["--model", "some-custom-model", "--output", str(output_path)],
                obj={"debug": False},
            )

            # ONNXConfigNotFoundError must NOT surface as a UsageError.
            # Command must proceed past auto-resolution into load_hf_model / export.
            mock_load.assert_called_once()
            mock_export_onnx.assert_called_once()
            assert result.exit_code == 0, (
                f"Expected exit 0, got {result.exit_code}\n{result.output}"
            )


class TestExportOutputDirectory:
    """Test export output directory handling."""

    def test_export_creates_output_directory(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export creates output directory if it doesn't exist."""
        from winml.modelkit.commands.export import export

        # Use nested path that doesn't exist
        output_path = tmp_path / "nested" / "dir" / "model.onnx"
        assert not output_path.parent.exists()

        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": False},
        )

        # Directory should be created
        assert output_path.parent.exists()


class TestExportDebugMode:
    """Test export debug mode inheritance."""

    def test_export_inherits_debug_mode(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        mock_load_hf_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test export inherits debug mode from parent context."""
        from winml.modelkit.commands.export import export

        output_path = tmp_path / "model.onnx"

        # Pass debug=True in context
        runner.invoke(
            export,
            ["--model", "test-model", "--output", str(output_path)],
            obj={"debug": True},
        )

        # verbose should be True due to debug mode
        call_kwargs = mock_export_onnx.call_args.kwargs
        assert call_kwargs["verbose"] is True


class TestExportComposite:
    """Test export fans a composite model out into <output-stem>_<name>.onnx files."""

    def test_composite_exports_one_onnx_per_component(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A composite writes each sub-model to a stem-suffixed path with its own task."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        components = {
            "decoder_prefill": "feature-extraction",
            "decoder_gen": "text2text-generation",
        }
        output_path = tmp_path / "qwen3.onnx"

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=components,
            ),
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
        ):
            # Echo the per-component task back as the detected task so it flows
            # through to export_onnx and can be verified per sub-model.
            mock_load.side_effect = lambda _model, task=None, **_kwargs: (MagicMock(), None, task)
            mock_resolve_cfg.return_value = (
                WinMLExportConfig(),
                WinMLLoaderConfig(task="text-generation"),
            )
            result = runner.invoke(
                export,
                ["--model", "Qwen/Qwen3-0.6B", "--output", str(output_path)],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        # One export per component, each to <output-stem>_<name>.onnx (flat layout).
        assert mock_export_onnx.call_count == len(components)
        exported_paths = {
            Path(call.kwargs["output_path"]) for call in mock_export_onnx.call_args_list
        }
        assert exported_paths == {
            output_path.with_stem(f"{output_path.stem}_{name}") for name in components
        }

        # Each sub-model's own task must be propagated (not the outer task/None) to
        # resolve_export_config, load_hf_model, and export_onnx.
        expected = {
            output_path.with_stem(f"{output_path.stem}_{name}"): task
            for name, task in components.items()
        }
        # resolve_export_config + load_hf_model receive each component's task.
        assert {c.kwargs["task"] for c in mock_resolve_cfg.call_args_list} == set(
            components.values()
        )
        assert {c.kwargs["task"] for c in mock_load.call_args_list} == set(components.values())
        # export_onnx receives the matching (path, task) pair for each sub-model.
        actual = {
            Path(call.kwargs["output_path"]): call.kwargs["task"]
            for call in mock_export_onnx.call_args_list
        }
        assert actual == expected

    def test_composite_rejects_input_specs(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--input-specs is ambiguous for a composite and must be a usage error."""
        from winml.modelkit.commands.export import export

        specs_file = tmp_path / "inputs.json"
        specs_file.write_text(json.dumps({"input_ids": {"dtype": "int64", "shape": [1, 8]}}))

        with patch(
            "winml.modelkit.loader.resolution.resolve_composite_components",
            return_value={"decoder_prefill": "feature-extraction"},
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "Qwen/Qwen3-0.6B",
                    "--output",
                    str(tmp_path / "qwen3"),
                    "--input-specs",
                    str(specs_file),
                ],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        assert "composite" in result.output.lower()
        mock_export_onnx.assert_not_called()

    def test_composite_resolution_valueerror_surfaces_as_usage_error(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A ValueError during composite resolution is surfaced, not swallowed."""
        from winml.modelkit.commands.export import export

        with patch(
            "winml.modelkit.loader.resolution.resolve_composite_components",
            side_effect=ValueError("qwen3 has multiple composite exports; pass --task explicitly"),
        ):
            result = runner.invoke(
                export,
                ["--model", "Qwen/Qwen3-0.6B", "--output", str(tmp_path / "qwen3.onnx")],
                obj={"debug": False},
            )

        # Must not silently fall back to a single-model export.
        assert result.exit_code != 0
        assert "multiple composite exports" in result.output
        # Surfaced as a usage error, not swallowed then re-wrapped by the generic
        # "Export failed: ..." handler around the export body.
        assert "Export failed" not in result.output
        mock_export_onnx.assert_not_called()

    def test_composite_resolution_unexpected_error_surfaces(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """An unexpected error during composite detection is surfaced, not masked."""
        from winml.modelkit.commands.export import export

        with patch(
            "winml.modelkit.loader.resolution.resolve_composite_components",
            side_effect=KeyError("boom"),
        ):
            result = runner.invoke(
                export,
                ["--model", "Qwen/Qwen3-0.6B", "--output", str(tmp_path / "qwen3.onnx")],
                obj={"debug": False},
            )

        # Not downgraded to a silent single-model export.
        assert result.exit_code != 0
        assert "unexpectedly" in result.output.lower()
        mock_export_onnx.assert_not_called()

    def test_composite_partial_export_warns_and_keeps_files(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        """If a later sub-model fails, completed outputs are kept and the user is warned."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        components = {
            "decoder_prefill": "feature-extraction",
            "decoder_gen": "text2text-generation",
        }
        output_path = tmp_path / "qwen3.onnx"
        first_out = output_path.with_stem(f"{output_path.stem}_decoder_prefill")
        second_out = output_path.with_stem(f"{output_path.stem}_decoder_gen")

        def fake_export_onnx(**kwargs):
            out = Path(kwargs["output_path"])
            if out == second_out:
                raise RuntimeError("second sub-model blew up")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"onnx")

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=components,
            ),
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
            patch("winml.modelkit.export.export_pytorch", side_effect=fake_export_onnx),
        ):
            mock_load.side_effect = lambda _model, task=None, **_kwargs: (MagicMock(), None, task)
            mock_resolve_cfg.return_value = (
                WinMLExportConfig(),
                WinMLLoaderConfig(task="text-generation"),
            )
            result = runner.invoke(
                export,
                ["--model", "Qwen/Qwen3-0.6B", "--output", str(output_path)],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        # We must NOT delete artifacts — the completed sub-model is kept so the user
        # (who may have --overwritten a pre-existing file) decides what to do.
        assert first_out.exists()
        # The user is warned that the export did not finish (and how many were written).
        assert "did not finish" in result.output
        assert "1 sub-model" in result.output


class TestExportCGC:
    """Test CGC uses the shared export orchestration."""

    def test_existing_onnx_uses_direct_cgc_entrypoint(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        from winml.modelkit.commands.export import export
        from winml.modelkit.export.cgc import CGCExporter

        source = tmp_path / "source.onnx"
        output = tmp_path / "model.mlir"
        source.write_bytes(b"onnx")

        with (
            patch.object(CGCExporter, "export_onnx") as export_onnx,
            patch.object(CGCExporter, "export_pytorch") as export_pytorch,
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    str(source),
                    "--output",
                    str(output),
                    "--target",
                    "cgir",
                ],
            )

        assert result.exit_code == 0, result.output
        export_onnx.assert_called_once_with(model=source, output_path=output)
        export_pytorch.assert_not_called()

    def test_composite_uses_cgc_entrypoint_per_component(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.export.cgc import CGCExporter
        from winml.modelkit.loader import WinMLLoaderConfig

        components = {
            "image-encoder": "image-feature-extraction",
            "text-encoder": "feature-extraction",
        }
        output_path = tmp_path / "clip.mlir"

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=components,
            ),
            patch(
                "winml.modelkit.loader.load_hf_model",
                side_effect=lambda _model, task=None, **_kwargs: (MagicMock(), None, task),
            ),
            patch(
                "winml.modelkit.export.resolve_export_config",
                return_value=(
                    WinMLExportConfig(),
                    WinMLLoaderConfig(task="zero-shot-image-classification"),
                ),
            ),
            patch.object(CGCExporter, "export_pytorch") as export_pytorch,
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "openai/clip-vit-base-patch32",
                    "--task",
                    "zero-shot-image-classification",
                    "--output",
                    str(output_path),
                    "--target",
                    "cgir",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        assert export_pytorch.call_count == len(components)
        assert {Path(call.kwargs["output_path"]) for call in export_pytorch.call_args_list} == {
            output_path.with_stem(f"{output_path.stem}_{name}") for name in components
        }
        assert {call.kwargs["task"] for call in export_pytorch.call_args_list} == set(
            components.values()
        )
        mock_export_onnx.assert_not_called()

    def test_composite_guards_all_cgc_sidecars_before_export(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        from winml.modelkit.commands.export import export
        from winml.modelkit.export.cgc import CGCExporter

        output_path = tmp_path / "clip.mlir"
        blocked_output = output_path.with_stem("clip_text-encoder")
        blocked_output.with_name(f"{blocked_output.name}.data").write_bytes(b"existing")

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value={
                    "image-encoder": "image-feature-extraction",
                    "text-encoder": "feature-extraction",
                },
            ),
            patch.object(CGCExporter, "export_pytorch") as export_pytorch,
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "openai/clip-vit-base-patch32",
                    "--output",
                    str(output_path),
                    "--target",
                    "cgir",
                    "--cgc-options",
                    "external-weights=true",
                ],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        assert "Output sidecar" in result.output
        assert "clip_text-encoder.mlir.data" in result.output
        export_pytorch.assert_not_called()


class TestExportSubmodel:
    """Test --submodel filters composite export to a single sub-model."""

    def test_submodel_exports_only_requested_component(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--submodel exports only the named component."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        components = {
            "decoder_prefill": "feature-extraction",
            "decoder_gen": "text2text-generation",
        }
        output_path = tmp_path / "qwen3.onnx"

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=components,
            ),
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
        ):
            mock_load.side_effect = lambda _model, task=None, **_kwargs: (MagicMock(), None, task)
            mock_resolve_cfg.return_value = (
                WinMLExportConfig(),
                WinMLLoaderConfig(task="text-generation"),
            )
            result = runner.invoke(
                export,
                [
                    "--model",
                    "Qwen/Qwen3-0.6B",
                    "--output",
                    str(output_path),
                    "--submodel",
                    "decoder_prefill",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        assert mock_export_onnx.call_count == 1
        exported_path = Path(mock_export_onnx.call_args.kwargs["output_path"])
        assert exported_path == output_path.with_stem(f"{output_path.stem}_decoder_prefill")
        assert mock_export_onnx.call_args.kwargs["task"] == "feature-extraction"

    def test_submodel_rejects_unknown_name(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--submodel with an invalid name is a clean error."""
        from winml.modelkit.commands.export import export

        components = {
            "decoder_prefill": "feature-extraction",
            "decoder_gen": "text2text-generation",
        }

        with patch(
            "winml.modelkit.loader.resolution.resolve_composite_components",
            return_value=components,
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "Qwen/Qwen3-0.6B",
                    "--output",
                    str(tmp_path / "qwen3.onnx"),
                    "--submodel",
                    "encoder",
                ],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        assert "Unknown sub-model 'encoder'" in result.output
        assert "decoder_prefill" in result.output
        mock_export_onnx.assert_not_called()

    def test_submodel_rejects_non_composite(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--submodel on a non-composite model is a clean error."""
        from winml.modelkit.commands.export import export

        with patch(
            "winml.modelkit.loader.resolution.resolve_composite_components",
            return_value=None,
        ):
            result = runner.invoke(
                export,
                [
                    "--model",
                    "prajjwal1/bert-tiny",
                    "--output",
                    str(tmp_path / "bert.onnx"),
                    "--submodel",
                    "encoder",
                ],
                obj={"debug": False},
            )

        assert result.exit_code != 0
        assert "not a composite model" in result.output
        mock_export_onnx.assert_not_called()

    def test_submodel_allows_input_specs(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """--input-specs is allowed when --submodel narrows to a single sub-model."""
        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        components = {
            "decoder_prefill": "feature-extraction",
            "decoder_gen": "text2text-generation",
        }
        output_path = tmp_path / "qwen3.onnx"
        specs_file = tmp_path / "inputs.json"
        specs_file.write_text(json.dumps({"input_ids": {"dtype": "int64", "shape": [1, 8]}}))

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components",
                return_value=components,
            ),
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
        ):
            mock_load.side_effect = lambda _model, task=None, **_kwargs: (MagicMock(), None, task)
            mock_resolve_cfg.return_value = (
                WinMLExportConfig(),
                WinMLLoaderConfig(task="text-generation"),
            )
            result = runner.invoke(
                export,
                [
                    "--model",
                    "Qwen/Qwen3-0.6B",
                    "--output",
                    str(output_path),
                    "--submodel",
                    "decoder_prefill",
                    "--input-specs",
                    str(specs_file),
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        assert mock_export_onnx.call_count == 1
        exported_path = Path(mock_export_onnx.call_args.kwargs["output_path"])
        assert exported_path == output_path.with_stem(f"{output_path.stem}_decoder_prefill")

        # The spec must actually reach the selected sub-model's export_config,
        # not just be accepted without error (guards against a refactor silently
        # dropping --input-specs on the single-sub-model path).
        export_config = mock_export_onnx.call_args.kwargs["export_config"]
        spec_names = [t.name for t in (export_config.input_tensors or [])]
        assert "input_ids" in spec_names


class TestExportCustomLoaderConfig:
    """Tests for custom user_script loader wiring via -c/--config."""

    def test_export_forwards_user_script_and_skips_hf_auto_resolution(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """-c config with loader.user_script forwards args and skips HF/Optimum resolution."""
        from winml.modelkit.commands.export import export

        script = tmp_path / "my_loader.py"
        script.write_text("# custom loader stub\n", encoding="utf-8")

        cfg_file = tmp_path / "build_config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "loader": {
                        "task": "object-detection",
                        "user_script": str(script),
                        "model_class": "MyDetector",
                    },
                    "export": {
                        "input_tensors": [
                            {"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        output_path = tmp_path / "detector.onnx"

        with (
            patch(
                "winml.modelkit.loader.resolution.resolve_composite_components"
            ) as mock_composite,
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
        ):
            mock_load.return_value = (MagicMock(), None, "object-detection")
            result = runner.invoke(
                export,
                [
                    "--model",
                    "Ultralytics/YOLO11",
                    "--output",
                    str(output_path),
                    "--config",
                    str(cfg_file),
                    "--trust-remote-code",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        mock_composite.assert_not_called()
        mock_resolve_cfg.assert_not_called()
        mock_load.assert_called_once()
        load_kwargs = mock_load.call_args.kwargs
        assert load_kwargs["task"] == "object-detection"
        assert load_kwargs["model_class"] == "MyDetector"
        assert load_kwargs["user_script"] == str(script)
        assert load_kwargs["trust_remote_code"] is True

        export_cfg = mock_export_onnx.call_args.kwargs["export_config"]
        assert [t.name for t in export_cfg.input_tensors] == ["images"]

    def test_export_user_script_requires_trust_remote_code(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Without trust_remote_code, load_hf_model rejects user_script."""
        from winml.modelkit.commands.export import export

        script = tmp_path / "my_loader.py"
        script.write_text("# custom loader stub\n", encoding="utf-8")

        cfg_file = tmp_path / "build_config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "loader": {
                        "task": "object-detection",
                        "user_script": str(script),
                        "model_class": "MyDetector",
                    },
                    "export": {
                        "input_tensors": [
                            {"name": "images", "shape": [1, 3, 640, 640], "dtype": "float32"}
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        output_path = tmp_path / "detector.onnx"

        result = runner.invoke(
            export,
            [
                "--model",
                "Ultralytics/YOLO11",
                "--output",
                str(output_path),
                "--config",
                str(cfg_file),
            ],
            obj={"debug": False},
        )

        assert result.exit_code != 0
        assert "trust_remote_code" in result.output
        mock_export_onnx.assert_not_called()

    def test_export_forwards_trust_remote_code_to_preflight_auto_map_config(
        self,
        runner: CliRunner,
        mock_export_onnx: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--trust-remote-code reaches composite/export config resolution for auto_map repos."""
        from transformers import AutoConfig

        from winml.modelkit.commands.export import export
        from winml.modelkit.export import WinMLExportConfig
        from winml.modelkit.loader import WinMLLoaderConfig

        repo_dir = tmp_path / "custom_repo"
        repo_dir.mkdir()
        (repo_dir / "configuration_custom_unit.py").write_text(
            "from transformers import PretrainedConfig\n"
            "class CustomUnitConfig(PretrainedConfig):\n"
            "    model_type = 'custom_unit_repo'\n",
            encoding="utf-8",
        )
        (repo_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "custom_unit_repo",
                    "architectures": ["CustomUnitModel"],
                    "auto_map": {
                        "AutoConfig": "configuration_custom_unit.CustomUnitConfig",
                    },
                }
            ),
            encoding="utf-8",
        )

        orig_from_pretrained = AutoConfig.from_pretrained.__func__

        def _redirect_local_repo(cls, pretrained_model_name_or_path, *args, **kwargs):
            if pretrained_model_name_or_path == "org/custom-automap-model":
                pretrained_model_name_or_path = str(repo_dir)
            return orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)

        monkeypatch.setattr(AutoConfig, "from_pretrained", classmethod(_redirect_local_repo))

        output_path = tmp_path / "custom.onnx"

        # Without --trust-remote-code, AutoConfig must reject the repo's custom code.
        denied = runner.invoke(
            export,
            [
                "--model",
                "org/custom-automap-model",
                "--task",
                "feature-extraction",
                "--output",
                str(output_path),
            ],
            obj={"debug": False},
        )
        assert denied.exit_code != 0
        mock_export_onnx.assert_not_called()

        # With --trust-remote-code, real resolve_composite_components loads the auto_map
        # config, and trust_remote_code=True is forwarded to resolve_export_config and
        # load_hf_model.
        with (
            patch("winml.modelkit.export.resolve_export_config") as mock_resolve_cfg,
            patch("winml.modelkit.loader.load_hf_model") as mock_load,
        ):
            mock_resolve_cfg.return_value = (
                WinMLExportConfig(),
                WinMLLoaderConfig(task="feature-extraction"),
            )
            mock_load.return_value = (MagicMock(), None, "feature-extraction")

            allowed = runner.invoke(
                export,
                [
                    "--model",
                    "org/custom-automap-model",
                    "--task",
                    "feature-extraction",
                    "--output",
                    str(output_path),
                    "--trust-remote-code",
                ],
                obj={"debug": False},
            )

        assert allowed.exit_code == 0, allowed.output
        mock_resolve_cfg.assert_called_once()
        assert mock_resolve_cfg.call_args.kwargs["trust_remote_code"] is True
        mock_load.assert_called_once()
        assert mock_load.call_args.kwargs["trust_remote_code"] is True
