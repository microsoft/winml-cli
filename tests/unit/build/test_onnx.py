# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for build_onnx_model() — mock-based, no network, no actual ONNX models.

Tests the ONNX build pipeline (optimize -> quantize -> compile) independently
of HuggingFace loading and export.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from winml.modelkit.build.hf import BuildResult
from winml.modelkit.build.onnx import build_onnx_model


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def sample_onnx_config():
    """Create a minimal WinMLBuildConfig for ONNX builds (export=None)."""
    from winml.modelkit.config import WinMLBuildConfig

    return WinMLBuildConfig.from_dict(
        {
            "loader": {"task": "image-classification"},
            "export": None,
            "optim": {},
            "quant": {
                "mode": "qdq",
                "samples": 10,
                "task": "image-classification",
                "model_id": "test-model",
            },
            "compile": {
                "execution_provider": "qnn",
            },
        }
    )


@pytest.fixture
def sample_onnx_config_minimal():
    """Config with quant=None, compile=None for minimal pipeline."""
    from winml.modelkit.config import WinMLBuildConfig

    return WinMLBuildConfig.from_dict(
        {
            "loader": {},
            "export": None,
            "optim": {},
            "quant": None,
            "compile": None,
        }
    )


@pytest.fixture
def fake_onnx(tmp_path: Path) -> Path:
    """Create a fake ONNX file in tmp_path."""
    onnx_file = tmp_path / "input_model.onnx"
    TestBuildOnnxReuse._save_input(onnx_file)
    return onnx_file


def _create_file_side_effect(output_kwarg_name: str, return_value: object = None):
    """Create a side_effect that writes a mock file at the output path.

    build_onnx_model() uses copy_onnx_model() at the end, so every stage
    must actually create a file at its output path.
    """

    def side_effect(*args: object, **kwargs: object) -> object:
        path = kwargs.get(output_kwarg_name)
        if path is not None:
            Path(path).write_text("mock")
        return return_value

    return side_effect


def _default_analyze_result():
    """Build a default AnalyzeResult with no opportunities (analyzer converges)."""
    from winml.modelkit.analyze import AnalyzeResult, LintResult
    from winml.modelkit.optim import WinMLOptimizationConfig

    config = WinMLOptimizationConfig()
    lint = LintResult(
        errors=0,
        warnings=0,
        info=0,
        passed=True,
        error_patterns=[],
        warning_patterns=[],
        information=[],
        optimization_config=config,
    )
    return AnalyzeResult(lint=lint, optimization_config=config)


@pytest.fixture
def mock_onnx_pipeline():
    """Mock all pipeline stage functions for ONNX builds.

    Mocks optimize_onnx, analyze_onnx (via common.py), quantize_onnx,
    compile_onnx, copy_onnx_model, and is_quantized_onnx.
    """
    quant_result = MagicMock()
    quant_result.success = True
    quant_result.errors = []
    quant_result.nodes_quantized = 42
    quant_result.nodes_skipped = 3
    quant_result.calibration_time_seconds = 1.5
    quant_result.qdq_insertion_time_seconds = 0.8

    compile_result = MagicMock()
    compile_result.output_path = None
    compile_result.success = True

    with (
        patch(
            "winml.modelkit.build.common.optimize_onnx",
            side_effect=_create_file_side_effect("output"),
        ) as m_optimize,
        patch(
            "winml.modelkit.build.common.analyze_onnx",
            return_value=_default_analyze_result(),
        ) as m_analyze,
        patch(
            "winml.modelkit.build.common.quantize_onnx",
            side_effect=_create_file_side_effect("output_path", quant_result),
        ) as m_quantize,
        patch(
            "winml.modelkit.build.common.compile_onnx",
            side_effect=_create_file_side_effect("output_path", compile_result),
        ) as m_compile,
        patch(
            "winml.modelkit.build.common.is_quantized_onnx",
            return_value=False,
        ) as m_has_qdq,
        patch(
            "winml.modelkit.build.common.copy_onnx_model",
            side_effect=lambda src, dst: Path(dst).write_text("mock"),
        ) as m_copy_common,
    ):
        yield {
            "optimize": m_optimize,
            "analyze": m_analyze,
            "quantize": m_quantize,
            "compile": m_compile,
            "is_quantized_onnx": m_has_qdq,
            "copy_common": m_copy_common,
            "quant_result": quant_result,
            "compile_result": compile_result,
        }


# =============================================================================
# BASIC PIPELINE TESTS
# =============================================================================


class TestBuildOnnxModelBasic:
    """Test build_onnx_model() pipeline basics."""

    def test_build_onnx_model_basic(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Full pipeline runs and produces a BuildResult."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert isinstance(result, BuildResult)
        assert result.output_dir == output_dir
        assert result.final_onnx_path == output_dir / "model.onnx"
        assert result.reused is False
        assert result.elapsed >= 0

    def test_creates_output_dir(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Output directory is created if it doesn't exist."""
        output_dir = tmp_path / "new_dir"
        assert not output_dir.exists()

        build_onnx_model(fake_onnx, config=sample_onnx_config, output_dir=output_dir)
        assert output_dir.is_dir()

    def test_all_stages_completed(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """All stages appear in stages_completed."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "optimize" in result.stages_completed
        assert "quantize" in result.stages_completed
        assert "compile" in result.stages_completed
        assert result.stages_skipped == []

    def test_stage_timings_populated(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Stage timings are recorded."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "optimize" in result.stage_timings
        assert all(t >= 0 for t in result.stage_timings.values())

    def test_persists_config(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Config JSON is written to output dir."""
        output_dir = tmp_path / "output"
        build_onnx_model(fake_onnx, config=sample_onnx_config, output_dir=output_dir)

        config_path = output_dir / "winml_build_config.json"
        assert config_path.exists()
        data = json.loads(config_path.read_text())
        assert "optim" in data


# =============================================================================
# INPUT VALIDATION TESTS
# =============================================================================


class TestBuildOnnxValidation:
    """Test input validation for build_onnx_model()."""

    def test_build_onnx_file_not_found(self, tmp_path: Path, sample_onnx_config) -> None:
        """Nonexistent ONNX path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="ONNX file not found"):
            build_onnx_model(
                tmp_path / "nonexistent.onnx",
                config=sample_onnx_config,
                output_dir=tmp_path / "output",
            )

    def test_onnx_path_is_directory_rejected(self, tmp_path: Path, sample_onnx_config) -> None:
        """Directory path instead of file raises ValueError."""
        dir_path = tmp_path / "a_dir"
        dir_path.mkdir()
        with pytest.raises(ValueError, match="not a file"):
            build_onnx_model(
                dir_path,
                config=sample_onnx_config,
                output_dir=tmp_path / "output",
            )

    def test_output_dir_is_file_rejected(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config
    ) -> None:
        """Output path that is a file raises ValueError."""
        file_path = tmp_path / "a_file.txt"
        file_path.write_text("not a dir")
        with pytest.raises(ValueError, match="not a directory"):
            build_onnx_model(
                fake_onnx,
                config=sample_onnx_config,
                output_dir=file_path,
            )


# =============================================================================
# STAGE SKIP TESTS
# =============================================================================


class TestBuildOnnxStageSkip:
    """Test stage skipping behavior."""

    def test_build_onnx_skip_quant_when_none(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """config.quant=None skips quantize stage."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
        )
        assert "quantize" in result.stages_skipped
        assert "quantize" not in result.stages_completed
        mock_onnx_pipeline["quantize"].assert_not_called()

    def test_build_onnx_skip_compile_when_none(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """config.compile=None skips compile stage."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
        )
        assert "compile" in result.stages_skipped
        assert "compile" not in result.stages_completed
        mock_onnx_pipeline["compile"].assert_not_called()


# =============================================================================
# PRE-QUANTIZED DETECTION TESTS
# =============================================================================


class TestBuildOnnxPreQuantized:
    """Test pre-quantized model auto-detection."""

    def test_build_onnx_pre_quantized_detection(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Model with QDQ nodes skips quant even if config.quant is set."""
        # Make is_quantized_onnx return True
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True

        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "quantize" in result.stages_skipped
        assert "quantize" not in result.stages_completed
        mock_onnx_pipeline["quantize"].assert_not_called()

    def test_build_onnx_non_quantized_proceeds(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Model without QDQ nodes proceeds with quantization."""
        mock_onnx_pipeline["is_quantized_onnx"].return_value = False

        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "quantize" in result.stages_completed
        mock_onnx_pipeline["quantize"].assert_called_once()

    def test_pre_quantized_skips_optimize_and_quantize(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """QDQ/QOperator model truly skips both optimize AND quantize stages.

        Regression: previously the pre-quantized branch logged "skipping
        optimize" but still invoked ``optimize_onnx``. That hidden call
        crashed for QOperator models with ``ConvInteger`` (no CPU kernel).
        ``optimize_onnx`` must NOT be called on pre-quantized models.
        """
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True

        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "optimize" in result.stages_skipped
        assert "quantize" in result.stages_skipped
        assert "optimize" not in result.stages_completed
        assert "quantize" not in result.stages_completed
        mock_onnx_pipeline["optimize"].assert_not_called()
        mock_onnx_pipeline["quantize"].assert_not_called()

    def test_pre_quantized_still_compiles(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """QDQ model still runs compile stage."""
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True

        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert "compile" in result.stages_completed
        mock_onnx_pipeline["compile"].assert_called_once()

    def test_pre_quantized_runs_analyze_only(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Pre-quantized path skips both optimize AND analyze (max_iters=0)."""
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True

        output_dir = tmp_path / "output"
        build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        # max_optim_iterations=0 means no analyze loop runs.
        # Optimize is also skipped via skip_optimize=True.
        mock_onnx_pipeline["analyze"].assert_not_called()
        mock_onnx_pipeline["optimize"].assert_not_called()

    def test_skip_optimize_kwarg(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """skip_optimize=True skips optimize but still quantizes raw models."""
        mock_onnx_pipeline["is_quantized_onnx"].return_value = False

        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
            skip_optimize=True,
        )
        assert "optimize" in result.stages_skipped
        assert "quantize" in result.stages_completed
        mock_onnx_pipeline["optimize"].assert_not_called()
        mock_onnx_pipeline["quantize"].assert_called_once()


# =============================================================================
# REUSE TESTS
# =============================================================================


class TestBuildOnnxReuse:
    """Test artifact reuse and rebuild."""

    @staticmethod
    def _save_input(source: Path, location: str | None = None) -> None:
        import numpy as np
        import onnx

        tensor = onnx.numpy_helper.from_array(np.arange(16, dtype=np.float32), name="weights")
        graph = onnx.helper.make_graph([], "fixture", [], [], initializer=[tensor])
        onnx.save_model(
            onnx.helper.make_model(graph),
            source,
            save_as_external_data=location is not None,
            all_tensors_to_one_file=True,
            location=location,
            size_threshold=0,
        )

    def _publish_provider_output(self, config, output, auxiliary, payload):
        from winml.modelkit.build.common import _build_workspace

        with _build_workspace(
            output, prefix="", stage_prefix="", config=config, rebuild=True
        ) as stage:
            self._save_input(stage / "model.onnx")
            if payload is not None:
                target = stage / auxiliary.relative_to(output)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)

    @pytest.mark.parametrize("parent_first", [True, False])
    def test_auxiliary_claims_span_nested_outputs(
        self, tmp_path, sample_onnx_config, fake_onnx, parent_first
    ):
        parent = tmp_path / "out"
        child = parent / "nested"
        auxiliary = child / "partition_schematic.bin"
        payload = fake_onnx.read_bytes()
        first, second = (parent, child) if parent_first else (child, parent)
        for output in (first, second):
            self._publish_provider_output(sample_onnx_config, output, auxiliary, payload)

        # The second build reused the bytes and has a claim of its own.
        for output in (first, second):
            with pytest.raises(ValueError, match="shared"):
                self._publish_provider_output(sample_onnx_config, output, auxiliary, payload[::-1])
            assert auxiliary.read_bytes() == payload

    @pytest.mark.parametrize("edited", [False, True])
    def test_auxiliary_claim_survives_compiler_without_schematic(
        self, tmp_path, sample_onnx_config, fake_onnx, edited
    ):
        output = tmp_path / "out"
        auxiliary = output / "partition_schematic.bin"
        payload = fake_onnx.read_bytes()
        self._publish_provider_output(sample_onnx_config, output, auxiliary, payload)
        self._publish_provider_output(sample_onnx_config, output, auxiliary, None)
        if edited:
            auxiliary.write_bytes(payload[:-1])
            with pytest.raises(ValueError, match="unrelated file"):
                self._publish_provider_output(sample_onnx_config, output, auxiliary, payload[::-1])
            assert auxiliary.read_bytes() == payload[:-1]
        else:
            self._publish_provider_output(sample_onnx_config, output, auxiliary, payload[::-1])
            assert auxiliary.read_bytes() == payload[::-1]

    @pytest.mark.parametrize("cache_key", [None, "variant"])
    @pytest.mark.parametrize("weight_collision", [False, True])
    def test_rebuild_preserves_input_and_unrelated_onnx_files(
        self, tmp_path, sample_onnx_config_minimal, mock_onnx_pipeline, cache_key, weight_collision
    ):
        prefix = f"{cache_key}_" if cache_key else ""
        source = tmp_path / f"{prefix}original.onnx"
        self._save_input(
            source, f"{prefix}model.onnx.data" if weight_collision else source.name + ".data"
        )
        other = tmp_path / f"{prefix}unrelated.onnx"
        other.touch()
        originals = {path: path.read_bytes() for path in tmp_path.iterdir()}
        stale = tmp_path / f"{prefix}quantized.onnx"
        stale.touch()
        stale_data = stale.with_suffix(".onnx.data")
        stale_data.touch()

        def rebuild():
            build_onnx_model(
                source,
                config=sample_onnx_config_minimal,
                output_dir=tmp_path,
                cache_key=cache_key,
                rebuild=True,
            )

        if weight_collision:
            with pytest.raises(ValueError, match="Input weights"):
                rebuild()
        else:
            rebuild()

        for path, content in originals.items():
            assert path.read_bytes() == content
        assert stale.exists() is weight_collision
        assert stale_data.exists() is weight_collision

    @pytest.mark.parametrize(
        "filename",
        [
            "model.onnx.data",
            "winml_build_config.json",
            "analyze_result.json",
            "build_manifest.json",
            "compile.log",
            "compiled.bin",
            "compiled.onnx.publish.lock",
        ],
    )
    def test_rebuild_preserves_external_weights_in_a_nested_output_directory(
        self, tmp_path, sample_onnx_config, mock_onnx_pipeline, filename
    ):
        output = tmp_path / "output"
        output.mkdir()
        source = tmp_path / "source.onnx"
        weights = output / filename
        self._save_input(source, weights.relative_to(tmp_path).as_posix())
        original = weights.read_bytes()
        previous = output / "quantized.onnx"
        self._save_input(previous)
        with pytest.raises(ValueError, match="Input weights"):
            build_onnx_model(source, config=sample_onnx_config, output_dir=output, rebuild=True)
        mock_onnx_pipeline["copy_common"].assert_not_called()
        assert weights.read_bytes() == original
        assert previous.is_file()

    @pytest.mark.parametrize("stage", ["quantized.onnx", "compiled.onnx"])
    def test_rebuild_preserves_shared_weights_of_skipped_stages(
        self, tmp_path, sample_onnx_config_minimal, stage
    ):
        import onnx

        source = tmp_path / "source.onnx"
        output = tmp_path / "out"
        output.mkdir()
        self._save_input(source, "out/compile.log")  # No compile stage will write a log.
        reference = output / "reference.onnx"
        previous = output / stage
        weights = previous.with_suffix(".onnx.data")
        self._save_input(reference, weights.name)
        previous.write_bytes(reference.read_bytes())
        original = onnx.load(reference)
        damaged = output / "incomplete.onnx"
        damaged.write_bytes(reference.read_bytes()[:-1])

        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )

        assert result.final_onnx_path.is_file()
        assert not previous.exists()
        assert onnx.load(reference) == original
        assert damaged.read_bytes() == reference.read_bytes()[:-1]

    @pytest.mark.parametrize("filename", ["model.onnx.data", "winml_build_config.json"])
    def test_rebuild_refuses_to_overwrite_another_models_weights(
        self, tmp_path, sample_onnx_config_minimal, filename
    ):
        source = tmp_path / "source.onnx"
        self._save_input(source, source.name + ".data")
        output = tmp_path / "out"
        output.mkdir()
        self._save_input(output / "reference.onnx", filename)
        self._save_input(output / "quantized.onnx")
        originals = {path: path.read_bytes() for path in output.iterdir()}

        with pytest.raises(ValueError, match=r"reference.onnx"):
            build_onnx_model(
                source,
                config=sample_onnx_config_minimal,
                output_dir=output,
                rebuild=True,
                skip_optimize=True,
            )
        assert {path: path.read_bytes() for path in output.iterdir()} == originals

    @pytest.mark.parametrize("staged_link", [False, True])
    def test_rebuild_protects_weights_relative_to_input_link(
        self, tmp_path, sample_onnx_config_minimal, staged_link
    ):
        import onnx

        output = tmp_path / "out"
        output.mkdir()
        link = output / "source.onnx"
        weights = output / "model.onnx.data"
        self._save_input(link, weights.name)
        graph = link.rename(tmp_path / link.name)
        link.symlink_to(graph)
        original = onnx.load(link)

        with pytest.raises(ValueError, match=r"Input weights|source.onnx"):
            build_onnx_model(
                graph if staged_link else link,
                config=sample_onnx_config_minimal,
                output_dir=output,
                rebuild=True,
                skip_optimize=True,
            )
        assert onnx.load(link) == original

    @pytest.mark.parametrize("owner", ["source", "neighbor"])
    def test_rebuild_protects_external_context_binary(
        self, tmp_path, sample_onnx_config_minimal, owner
    ):
        import onnx

        source = tmp_path / "source.onnx"
        self._save_input(source)
        stale = tmp_path / "quantized.onnx"
        self._save_input(stale)
        binary = stale.with_suffix(".onnx.data")
        context = source if owner == "source" else tmp_path / "reference.onnx"
        binary.write_bytes(stale.read_bytes())
        original = binary.read_bytes()
        graph = onnx.load(context if context.exists() else source)
        graph.graph.node.append(
            onnx.helper.make_node(
                "EPContext",
                [],
                ["context"],
                domain="com.microsoft",
                embed_mode=0,
                ep_cache_context=binary.name,
            )
        )
        onnx.save_model(graph, context)
        build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=tmp_path,
            rebuild=True,
            skip_optimize=True,
        )
        assert binary.read_bytes() == original
        assert not stale.exists()

    def test_rebuild_can_replace_previous_final_with_same_input_name(
        self, tmp_path, sample_onnx_config_minimal
    ):
        import onnx

        source = tmp_path / "model.onnx"
        self._save_input(source)
        output = tmp_path / "out"
        output.mkdir()
        previous = onnx.load(source)
        previous.doc_string = output.name
        onnx.save_model(previous, output / source.name)
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert onnx.load(result.final_onnx_path) == onnx.load(source)

    def test_rebuild_preserves_unrelated_copy_destination(
        self, tmp_path, sample_onnx_config_minimal
    ):
        import onnx

        source = tmp_path / "source.onnx"
        self._save_input(source)
        output = tmp_path / "out"
        output.mkdir()
        neighbor = output / source.name
        other = onnx.load(source)
        other.doc_string = neighbor.name
        onnx.save_model(other, neighbor)
        previous = output / "model.onnx"
        self._save_input(previous)
        before = neighbor.read_bytes()
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert neighbor.read_bytes() == before
        assert not result.reused
        assert onnx.load(result.final_onnx_path) == onnx.load(source)

    @pytest.mark.parametrize("change", ["graph", "weights", "unchanged_multifile"])
    def test_rebuild_after_previous_input_copy(self, tmp_path, sample_onnx_config_minimal, change):
        import numpy as np
        import onnx

        from winml.modelkit.onnx import get_external_data_files

        source = tmp_path / "source.onnx"
        output = tmp_path / "out"
        weights = tmp_path / "weights.bin"
        self._save_input(source, weights.name if change == "weights" else None)
        if change == "unchanged_multifile":
            model = onnx.load(source)
            model.graph.initializer.append(
                onnx.numpy_helper.from_array(np.arange(8), name="second")
            )
            onnx.save_model(
                model,
                source,
                save_as_external_data=True,
                all_tensors_to_one_file=False,
                size_threshold=0,
            )
        kwargs = {"config": sample_onnx_config_minimal, "output_dir": output, "skip_optimize": True}
        build_onnx_model(source, **kwargs)
        previous = output / source.name
        original = onnx.load(previous)
        if change == "graph":
            model = onnx.load(source)
            model.doc_string = source.name
            onnx.save_model(model, source)
        elif change == "weights":
            np.fromfile(weights, dtype=np.float32)[::-1].tofile(weights)
        else:
            # A consolidated copy may inline small tensors or use one sidecar.
            # Both must preserve all values and every referenced file on rebuild.
            assert len(get_external_data_files(source)) == len(original.graph.initializer)
            assert original == onnx.load(source)
            locations = get_external_data_files(previous)
            assert len(locations) <= 1
            assert {p.name for p in output.glob(f"{previous.name}*.data")} == set(locations)

        expected = onnx.load(source)
        result = build_onnx_model(source, rebuild=True, **kwargs)
        assert onnx.load(result.final_onnx_path) == onnx.load(source) == expected
        assert onnx.load(previous) == original

    @pytest.mark.parametrize("folder", ["nested", ".winml-rebuild-user", "linked_cycle"])
    def test_nested_neighbor_keeps_skipped_stage_and_weights(
        self, tmp_path, sample_onnx_config_minimal, folder
    ):
        import onnx

        output = tmp_path / "out"
        output.mkdir()
        source = output / "source.onnx"
        self._save_input(source)
        stage = output / "quantized.onnx"
        neighbor = output / folder / "neighbor.onnx"
        weights = neighbor.parent / (stage.name + ".data")
        self._save_input(stage, weights.name)
        if folder == "linked_cycle":
            outside = tmp_path / folder
            outside.mkdir()
            neighbor.parent.symlink_to(outside, target_is_directory=True)
            (outside / "back").symlink_to(output, target_is_directory=True)
            weights.symlink_to(output / weights.name)
        else:
            neighbor.parent.mkdir()
            weights.hardlink_to(output / weights.name)
        neighbor.symlink_to(stage)
        original = onnx.load(neighbor)
        build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert neighbor.samefile(stage)
        assert onnx.load(neighbor) == onnx.load(stage) == original

    def test_directory_conflict_precedes_cleanup(self, tmp_path, sample_onnx_config_minimal):
        source = tmp_path / "source.onnx"
        self._save_input(source)
        (tmp_path / "model.onnx").mkdir()
        for stage in ("optimized", "quantized", "compiled"):
            self._save_input(tmp_path / f"{stage}.onnx", f"{stage}.onnx.data")
        before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
        with pytest.raises(ValueError):
            build_onnx_model(
                source, config=sample_onnx_config_minimal, output_dir=tmp_path, rebuild=True
            )
        assert (tmp_path / "model.onnx").is_dir()
        assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before

    @pytest.mark.parametrize("dependency", ["symlink", "context", "external_context", "reserved"])
    def test_compiler_receives_input_dependencies(self, tmp_path, sample_onnx_config, dependency):
        import numpy as np
        import onnx

        from winml.modelkit.compiler import CompileResult

        output = tmp_path / "out"
        output.mkdir()
        source = (
            tmp_path if dependency in {"external_context", "reserved"} else output
        ) / "source.onnx"
        if dependency == "symlink":
            weights = output / "weights.bin"
            self._save_input(source, weights.name)
            source.symlink_to(source.rename(tmp_path / source.name))
            np.fromfile(weights, dtype=np.float32)[::-1].tofile(tmp_path / weights.name)
        else:
            self._save_input(source)
            context = Path("model.onnx" if dependency == "reserved" else "nested/runtime.ctx")
            (source.parent / context).parent.mkdir(exist_ok=True)
            binary = source.read_bytes()
            (source.parent / context).write_bytes(binary)
            model = onnx.load(source)
            model.graph.node.append(
                onnx.helper.make_node(
                    "EPContext",
                    [],
                    ["context"],
                    domain="com.microsoft",
                    embed_mode=0,
                    ep_cache_context=context.as_posix(),
                )
            )
            onnx.save_model(model, source)

        if dependency == "reserved":
            with pytest.raises(ValueError, match="External context conflicts"):
                build_onnx_model(source, config=sample_onnx_config, output_dir=output, rebuild=True)
            assert not (output / context).exists()
            return

        original = onnx.load(source)

        def compile_model(*, model_path, output_path, **kwargs):
            loaded = onnx.load(model_path)
            assert loaded == original
            if dependency != "symlink":
                assert (model_path.parent / context).read_bytes() == binary
            onnx.save_model(loaded, output_path)
            return CompileResult(success=True, output_path=output_path)

        sample_onnx_config.quant = None
        with patch("winml.modelkit.build.common.compile_onnx", side_effect=compile_model):
            for attempt in range(2):
                result = build_onnx_model(
                    source,
                    config=sample_onnx_config,
                    output_dir=output,
                    rebuild=attempt > 0 or dependency != "external_context",
                    _original_input=tmp_path / "ignored.onnx",
                    skip_optimize=True,
                )
        assert "compile" in result.stages_completed
        assert json.loads(result.manifest_path.read_text(encoding="utf-8"))["input_onnx"] == str(
            source
        )
        assert onnx.load(result.final_onnx_path) == onnx.load(source) == original
        if dependency != "symlink":
            assert (source.parent / context).read_bytes() == binary
            assert (output / context).read_bytes() == binary
        else:
            assert source.is_symlink()

    def test_compiler_can_read_external_function_defaults(self, tmp_path, sample_onnx_config):
        import numpy as np
        import onnx

        from winml.modelkit.compiler import CompileResult

        source = tmp_path / "source.onnx"
        self._save_input(source)
        model = onnx.load(source)
        values = np.arange(8, dtype=np.float32)
        tensor = onnx.numpy_helper.from_array(values)
        onnx.external_data_helper.set_external_data(tensor, location="function.bin")
        onnx.external_data_helper.save_external_data(tensor, str(tmp_path))
        tensor.ClearField("raw_data")
        default = model.functions.add().attribute_proto.add()
        default.CopyFrom(onnx.helper.make_attribute("default", tensor))
        onnx.save_model(model, source)

        def check_weights(path):
            saved = onnx.load(path, load_external_data=False)
            weight = saved.functions[0].attribute_proto[0].t
            actual = onnx.numpy_helper.to_array(weight, base_dir=str(path.parent))
            np.testing.assert_array_equal(actual, values)

        def compile_model(*, model_path, output_path, **kwargs):
            check_weights(model_path)
            output_path.write_bytes(model_path.read_bytes())
            return CompileResult(success=True, output_path=output_path)

        sample_onnx_config.quant = None
        with patch("winml.modelkit.build.common.compile_onnx", side_effect=compile_model):
            result = build_onnx_model(
                source, config=sample_onnx_config, output_dir=tmp_path / "out", skip_optimize=True
            )
        check_weights(result.final_onnx_path)
        assert (tmp_path / "function.bin").read_bytes() == values.tobytes()

    def test_compiler_can_read_sparse_input_sidecars(self, tmp_path, sample_onnx_config):
        import numpy as np
        import onnx

        from winml.modelkit.compiler import CompileResult

        source = tmp_path / "source.onnx"
        data = np.arange(16, dtype=np.float32)
        indices = np.flatnonzero(data).astype(np.int64)
        sparse = onnx.helper.make_sparse_tensor(
            onnx.numpy_helper.from_array(data[indices], name="weights"),
            onnx.numpy_helper.from_array(indices),
            data.shape,
        )
        for field in ("values", "indices"):
            tensor = getattr(sparse, field)
            onnx.external_data_helper.set_external_data(tensor, location=f"{field}.bin")
            onnx.external_data_helper.save_external_data(tensor, str(tmp_path))
            tensor.ClearField("raw_data")
        graph = onnx.helper.make_graph([], "fixture", [], [], sparse_initializer=[sparse])
        onnx.save_model(onnx.helper.make_model(graph), source)

        def check_weights(path):
            weight = onnx.load(path, load_external_data=False).graph.sparse_initializer[0]
            for tensor, expected in ((weight.values, data[indices]), (weight.indices, indices)):
                actual = onnx.numpy_helper.to_array(tensor, base_dir=str(path.parent))
                np.testing.assert_array_equal(actual, expected)
                # Consolidation may inline sparse components. Check the actual
                # serialized storage as well as the arrays read by the compiler.
                if onnx.external_data_helper.uses_external_data(tensor):
                    info = onnx.external_data_helper.ExternalDataInfo(tensor)
                    with (path.parent / info.location).open("rb") as stream:
                        stream.seek(info.offset or 0)
                        assert stream.read(info.length) == expected.tobytes()
                else:
                    assert tensor.raw_data == expected.tobytes()

        def compile_model(*, model_path, output_path, **kwargs):
            check_weights(model_path)
            output_path.write_bytes(model_path.read_bytes())
            return CompileResult(success=True, output_path=output_path)

        sample_onnx_config.quant = None
        with patch("winml.modelkit.build.common.compile_onnx", side_effect=compile_model):
            result = build_onnx_model(
                source,
                config=sample_onnx_config,
                output_dir=tmp_path,
                rebuild=True,
                skip_optimize=True,
            )
        assert "compile" in result.stages_completed
        check_weights(result.final_onnx_path)
        assert (tmp_path / "values.bin").read_bytes() == data[indices].tobytes()
        assert (tmp_path / "indices.bin").read_bytes() == indices.tobytes()

    @pytest.mark.parametrize(
        "change", ["deleted", "replaced", "regenerated", "fresh_regenerated", "same_metadata"]
    )
    def test_input_context_must_still_match_at_publication(self, tmp_path, change):
        import os

        import onnx

        from winml.modelkit.build.common import _StagedRebuild

        source = tmp_path / "source.onnx"
        self._save_input(source)
        context = tmp_path / "runtime.ctx"
        context.write_bytes(source.read_bytes())
        model = onnx.load(source)
        model.graph.node.append(
            onnx.helper.make_node(
                "EPContext",
                [],
                ["context"],
                domain="com.microsoft",
                embed_mode=0,
                ep_cache_context=context.name,
            )
        )
        onnx.save_model(model, source)
        output = tmp_path / "out"
        output.mkdir()
        target = output / context.name
        if change != "fresh_regenerated":
            target.write_bytes(context.read_bytes())
        final = output / "model.onnx"
        plan = _StagedRebuild(output, set(), {final}, set(), True, source)
        with (
            pytest.raises(ValueError, match=r"context changed|input dependency"),
            plan.stage() as stage,
        ):
            onnx.save_model(model, stage / final.name)
            if change in {"regenerated", "fresh_regenerated"}:
                (stage / context.name).write_bytes(source.read_bytes())
            elif change == "same_metadata":
                before = target.stat()
                target.write_bytes(target.read_bytes()[::-1])
                os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
            elif change == "replaced":
                target.write_bytes(source.read_bytes())
            else:
                target.unlink()
        assert not final.exists()
        assert target.exists() == (change not in {"deleted", "fresh_regenerated"})

    def test_keyed_first_build_does_not_publish_raw_model(
        self, tmp_path, sample_onnx_config_minimal
    ):
        source = tmp_path / "model.onnx"
        self._save_input(source)
        output = tmp_path / "out"
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            cache_key="first",
            skip_optimize=True,
        )
        assert result.final_onnx_path.is_file()
        assert not (output / source.name).exists()

    @pytest.mark.parametrize("external", [False, True])
    def test_rebuild_reuses_matching_copy(self, tmp_path, sample_onnx_config_minimal, external):
        from winml.modelkit.onnx import copy_onnx_model

        source = tmp_path / "source.onnx"
        self._save_input(source, "original.bin" if external else None)
        output = tmp_path / "out"
        copy_onnx_model(source, output / source.name)
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert result.final_onnx_path.is_file()

    def test_rebuild_skips_quantization_for_prequantized_source(
        self, tmp_path, sample_onnx_config, mock_onnx_pipeline
    ):
        source = tmp_path / "source.onnx"
        self._save_input(source)
        output = tmp_path / "out"
        output.mkdir()
        weights = output / "quantized.onnx.data"
        self._save_input(output / "neighbor.onnx", weights.name)
        original = weights.read_bytes()
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True
        sample_onnx_config.compile = None
        build_onnx_model(source, config=sample_onnx_config, output_dir=output, rebuild=True)
        mock_onnx_pipeline["quantize"].assert_not_called()
        assert weights.read_bytes() == original

    def test_rebuild_preserves_graph_at_former_staged_weight_path(
        self, tmp_path, sample_onnx_config_minimal
    ):
        import onnx

        output = tmp_path / "out"
        output.mkdir()
        source = tmp_path / "source.onnx"
        self._save_input(source, "weights.data")
        source.symlink_to(source.rename(output / "source.onnx.data"))
        original = source.read_bytes()
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert source.read_bytes() == original
        assert source.is_symlink()
        assert onnx.load(result.final_onnx_path) == onnx.load(source)

    def test_rebuild_rejects_dangling_metadata_link(self, tmp_path, sample_onnx_config_minimal):
        output = tmp_path / "out"
        output.mkdir()
        source = tmp_path / "source.onnx"
        self._save_input(source)
        target = tmp_path / "absent.json"
        (output / "winml_build_config.json").symlink_to(target)
        with pytest.raises(ValueError, match="linked"):
            build_onnx_model(
                source,
                config=sample_onnx_config_minimal,
                output_dir=output,
                rebuild=True,
                skip_optimize=True,
            )
        assert not target.exists()

    @pytest.mark.parametrize("filename", ["source.onnx", "source.onnx.data"])
    def test_rebuild_preserves_linked_copy_targets(
        self, tmp_path, sample_onnx_config_minimal, filename
    ):
        import onnx

        source = tmp_path / "source.onnx"
        self._save_input(source, source.name + ".data")
        output = tmp_path / "output"
        output.mkdir()
        previous = output / "quantized.onnx"
        previous.touch()
        reference = tmp_path / "reference.onnx"
        self._save_input(reference)
        original = reference.read_bytes()
        (output / filename).hardlink_to(reference)

        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert not previous.exists()
        assert (output / filename).samefile(reference)
        assert reference.read_bytes() == original
        assert onnx.load(result.final_onnx_path) == onnx.load(source)

    @pytest.mark.parametrize(
        "owner,filename",
        [
            ("source", "source.onnx"),
            ("source", "source.onnx.data"),
            ("neighbor", "source.onnx.data"),
        ],
    )
    def test_rebuild_preserves_weights_at_former_copy_targets(
        self, tmp_path, sample_onnx_config_minimal, owner, filename
    ):
        import onnx

        source = tmp_path / "source.onnx"
        output = tmp_path / "out"
        output.mkdir()
        weights = output / filename
        if owner == "source":
            self._save_input(source, weights.relative_to(tmp_path).as_posix())
        else:
            self._save_input(source, "original.bin")
            self._save_input(output / "reference.onnx", filename)
        original = weights.read_bytes()
        result = build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert weights.read_bytes() == original
        assert onnx.load(result.final_onnx_path) == onnx.load(source)

    def test_rebuild_ignores_unused_linked_sidecar(self, tmp_path, sample_onnx_config_minimal):
        source = tmp_path / "source.onnx"
        self._save_input(source)
        output = tmp_path / "output"
        output.mkdir()
        unused = output / "source.onnx.data"
        unused.hardlink_to(source)

        build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )
        assert unused.samefile(source)

    def test_rebuild_refuses_to_replace_its_own_source(
        self, tmp_path, fake_onnx, sample_onnx_config_minimal, mock_onnx_pipeline
    ):
        source = fake_onnx.rename(tmp_path / "model.onnx")
        original = source.read_bytes()
        previous = tmp_path / "optimized.onnx"
        previous.touch()
        with pytest.raises(ValueError, match="output directory"):
            build_onnx_model(
                source, config=sample_onnx_config_minimal, output_dir=tmp_path, rebuild=True
            )
        assert source.read_bytes() == original
        assert previous.exists()

    def test_reuses_existing_artifact(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Existing model.onnx is reused when rebuild=False."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "model.onnx").write_text("existing")

        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert result.reused is True
        assert result.stages_completed == []
        mock_onnx_pipeline["optimize"].assert_not_called()

    def test_rebuild_overwrites_existing(
        self, tmp_path: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """rebuild=True re-runs pipeline even if model.onnx exists."""
        source = tmp_path / "input.onnx"
        self._save_input(source, source.name + ".data")
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "model.onnx").write_text("old")

        result = build_onnx_model(
            source,
            config=sample_onnx_config,
            output_dir=output_dir,
            rebuild=True,
        )
        assert result.reused is False
        assert "optimize" in result.stages_completed


# =============================================================================
# BUILD MANIFEST TESTS
# =============================================================================


class TestBuildOnnxManifest:
    """Test build_manifest.json for ONNX builds."""

    def test_manifest_written(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Manifest file is created after a successful build."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert result.manifest_path is not None
        assert result.manifest_path.exists()

    def test_manifest_content(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Manifest contains correct source, stages, etc."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        data = json.loads(result.manifest_path.read_text())

        assert data["schema_version"] == 1
        assert data["source"] == "onnx"
        assert data["input_onnx"] == str(fake_onnx)
        assert data["final_artifact"] == "model.onnx"
        assert isinstance(data["elapsed_seconds"], float)
        assert data["timestamp"]  # non-empty ISO timestamp

        # Three stages for ONNX builds (no export)
        stage_names = [s["name"] for s in data["stages"]]
        assert stage_names == ["optimize", "quantize", "compile"]

    def test_manifest_quant_metrics(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Manifest includes QuantizeResult metrics when quantize runs."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        data = json.loads(result.manifest_path.read_text())

        quant_stage = next(s for s in data["stages"] if s["name"] == "quantize")
        assert quant_stage["status"] == "completed"
        assert quant_stage["nodes_quantized"] == 42
        assert quant_stage["nodes_skipped"] == 3
        assert quant_stage["calibration_time_seconds"] == 1.5
        assert quant_stage["qdq_insertion_time_seconds"] == 0.8

    def test_manifest_not_written_on_reuse(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Manifest is NOT written when reusing a cached artifact."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "model.onnx").write_text("existing")

        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config,
            output_dir=output_dir,
        )
        assert result.reused is True
        assert result.manifest_path is None
        assert not (output_dir / "build_manifest.json").exists()


# =============================================================================
# ANALYZE JSON OUTPUT TESTS
# =============================================================================


class TestOnnxAnalyzeJsonOutput:
    """Test that analyze_result.json is written to the build folder."""

    def test_analyze_onnx_called_with_output_path(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """analyze_onnx is called with output_path = output_dir/analyze_result.json."""
        mock_onnx_pipeline["analyze"].side_effect = _create_file_side_effect(
            "output_path", _default_analyze_result()
        )
        output_dir = tmp_path / "output"
        build_onnx_model(fake_onnx, config=sample_onnx_config_minimal, output_dir=output_dir)

        for call in mock_onnx_pipeline["analyze"].call_args_list:
            assert call.kwargs["output_path"].name == "analyze_result.json"
        assert (output_dir / "analyze_result.json").is_file()

    def test_no_output_path_for_prequantized(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config, mock_onnx_pipeline
    ) -> None:
        """Pre-quantized path never calls analyze_onnx (no JSON written)."""
        mock_onnx_pipeline["is_quantized_onnx"].return_value = True
        build_onnx_model(fake_onnx, config=sample_onnx_config, output_dir=tmp_path / "output")
        mock_onnx_pipeline["analyze"].assert_not_called()


# =============================================================================
# CACHE KEY TESTS
# =============================================================================


class TestBuildOnnxCacheKey:
    """Test cache_key parameter for artifact naming."""

    def test_no_cache_key_produces_model_onnx(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """cache_key=None (default) produces model.onnx as the final artifact."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
        )
        assert result.final_onnx_path == output_dir / "model.onnx"

    def test_cache_key_prefixes_final_artifact(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """cache_key prefixes the final artifact filename."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
            cache_key="imgcls_abc1234567890123",
        )
        assert result.final_onnx_path == output_dir / "imgcls_abc1234567890123_model.onnx"

    def test_cache_key_prefixes_config_path(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """cache_key prefixes the config JSON filename."""
        output_dir = tmp_path / "output"
        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
            cache_key="imgcls_abc1234567890123",
        )
        assert result.config_path == output_dir / "imgcls_abc1234567890123_winml_build_config.json"
        assert result.config_path.exists()

    def test_cache_key_reuse_checks_prefixed_path(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """Existing prefixed model.onnx is reused when rebuild=False."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "imgcls_abc1234567890123_model.onnx").write_text("existing")

        result = build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
            cache_key="imgcls_abc1234567890123",
        )
        assert result.reused is True
        mock_onnx_pipeline["optimize"].assert_not_called()

    def test_cache_key_rebuild_does_not_remove_unrelated_artifacts(
        self, tmp_path: Path, fake_onnx: Path, sample_onnx_config_minimal, mock_onnx_pipeline
    ) -> None:
        """rebuild=True with cache_key removes only matching prefixed files, not unrelated ones."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        other = output_dir / "other_model.onnx"
        other.write_text("other-model")
        TestBuildOnnxReuse._save_input(fake_onnx)

        build_onnx_model(
            fake_onnx,
            config=sample_onnx_config_minimal,
            output_dir=output_dir,
            cache_key="imgcls_abc1234567890123",
            rebuild=True,
        )
        assert other.exists(), "unrelated artifacts should not be removed"


@pytest.mark.parametrize("change", ["weights", "retargeted_input"])
def test_rebuild_protects_new_input_after_preflight(tmp_path, sample_onnx_config_minimal, change):
    from winml.modelkit.build.common import _stage_input

    source = tmp_path / "source.onnx"
    replacement = tmp_path / "replacement.onnx"
    output = tmp_path / "out"
    output.mkdir()
    TestBuildOnnxReuse._save_input(source)
    if change == "retargeted_input":
        source.symlink_to(source.rename(tmp_path / "initial.onnx"))
        protected = output / "quantized.onnx"
        TestBuildOnnxReuse._save_input(protected)
        replacement.symlink_to(protected)
    else:
        protected = output / "winml_build_config.json"
        TestBuildOnnxReuse._save_input(replacement, protected.relative_to(tmp_path).as_posix())
    expected = replacement.read_bytes(), protected.read_bytes()

    def replace_before_snapshot(*args, **kwargs):
        replacement.replace(source)
        return _stage_input(*args, **kwargs)

    with (
        patch("winml.modelkit.build.common._stage_input", side_effect=replace_before_snapshot),
        pytest.raises(ValueError),
    ):
        build_onnx_model(
            source,
            config=sample_onnx_config_minimal,
            output_dir=output,
            rebuild=True,
            skip_optimize=True,
        )

    if change == "retargeted_input":
        assert source.samefile(protected)
    assert (source.read_bytes(), protected.read_bytes()) == expected
    assert not (output / "model.onnx").exists()


def test_snapshot_detects_weight_change_with_same_size_and_mtime(tmp_path):
    import os
    from shutil import copyfile

    from winml.modelkit.build.common import _stage_input

    source = tmp_path / "source.onnx"
    weight = tmp_path / "weights.bin"
    TestBuildOnnxReuse._save_input(source, weight.name)
    stage = tmp_path / "artifacts"
    stage.mkdir()

    def mutate_after_copy(src, dst):
        copied = copyfile(src, dst)
        if src == weight:
            before = weight.stat()
            weight.write_bytes(weight.read_bytes()[::-1])
            os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        return copied

    with (
        patch("winml.modelkit.build.common.shutil.copyfile", side_effect=mutate_after_copy),
        pytest.raises(ValueError, match="Input changed"),
    ):
        _stage_input(source, stage, tmp_path, set())
