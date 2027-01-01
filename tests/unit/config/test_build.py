# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for modelkit.config.build module.

Tests the config generation orchestration:
- resolve_io_specs: Get I/O specs without loading model weights
- generate_build_config: Generate WinMLBuildConfig from model ID
- _build_submodule_config: Build config for discovered submodules
- Submodule discovery with torchinfo
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

# Import models package to trigger ONNX config registration with TasksManager
import winml.modelkit.models  # noqa: F401
from winml.modelkit.commands.config import config as config_command
from winml.modelkit.compiler import EPConfig, WinMLCompileConfig
from winml.modelkit.config import (
    SubmoduleClassNotFoundError,
    WinMLBuildConfig,
    generate_build_config,
    generate_hf_build_config,
    generate_onnx_build_config,
)
from winml.modelkit.config.build import (
    SubmoduleInfo,
    _build_submodule_config,
    _patch_input_tensors,
    merge_export_overrides,
    resolve_quant_compile_config,
)
from winml.modelkit.export import (
    InputTensorSpec,
    OutputTensorSpec,
    WinMLExportConfig,
    resolve_io_specs,
)
from winml.modelkit.export.policy import ExportCompatibilityConfig
from winml.modelkit.loader import WinMLLoaderConfig
from winml.modelkit.optim import WinMLOptimizationConfig
from winml.modelkit.quant import WinMLQuantizationConfig
from winml.modelkit.utils.config_utils import merge_config


# =============================================================================
# Test Constants
# =============================================================================

# Text model constants
TEXT_VOCAB_SIZE = 1000
TEXT_HIDDEN_SIZE = 64
TEXT_NUM_HIDDEN_LAYERS = 2
TEXT_NUM_ATTENTION_HEADS = 2
TEXT_MAX_POSITION_EMBEDDINGS = 32
TEXT_INTERMEDIATE_SIZE = TEXT_HIDDEN_SIZE * 4


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_hf_config() -> MagicMock:
    """Create a mock HuggingFace config with model_type."""
    config = MagicMock(spec=["model_type", "architectures"])
    config.model_type = "bert"
    config.architectures = ["BertForMaskedLM"]
    return config


@pytest.fixture
def mock_model_class() -> MagicMock:
    """Create a mock model class."""
    model_class = MagicMock()
    model_class.__name__ = "BertForMaskedLM"
    return model_class


@pytest.fixture
def mock_loader_config() -> WinMLLoaderConfig:
    """Create a mock WinMLLoaderConfig for BERT fill-mask."""
    return WinMLLoaderConfig(
        task="fill-mask",
        model_class="BertForMaskedLM",
        model_type="bert",
    )


@pytest.fixture
def mock_export_config() -> WinMLExportConfig:
    """Create a mock WinMLExportConfig matching BERT structure."""
    return WinMLExportConfig(
        input_tensors=[
            InputTensorSpec(name="input_ids", shape=(2, 16), dtype="int64"),
            InputTensorSpec(name="attention_mask", shape=(2, 16), dtype="int64"),
        ],
        output_tensors=[OutputTensorSpec(name="logits")],
    )


@pytest.fixture
def mock_io_specs() -> dict:
    """Create mock I/O specs matching BERT structure."""
    return {
        "inputs": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        },
        "outputs": {
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        "input_shapes": [(2, 16), (2, 16)],
    }


class TestGeneratedExportCompatibilityPolicy:
    def test_generated_hf_config_uses_portable_policy_by_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_loader_config: WinMLLoaderConfig,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        monkeypatch.setattr(
            "winml.modelkit.config.build.resolve_loader_config",
            lambda *args, **kwargs: (
                mock_loader_config,
                mock_hf_config,
                mock_model_class,
                MagicMock(),
            ),
        )
        monkeypatch.setattr(
            "winml.modelkit.config.build._resolve_export_config_from_specs",
            lambda *args, **kwargs: mock_export_config,
        )

        cfg = generate_hf_build_config(
            "local-model",
            device="auto",
            ep=None,
            policy_overrides_config=True,
        )

        assert cfg.export is not None
        assert cfg.export.compatibility.transformers_attention == "eager"

    def test_generated_hf_config_applies_global_export_policy_to_explicit_target(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_loader_config: WinMLLoaderConfig,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        # MonkeyPatch fixture typing note.
        monkeypatch.setattr(
            "winml.modelkit.config.build.resolve_loader_config",
            lambda *args, **kwargs: (
                mock_loader_config,
                mock_hf_config,
                mock_model_class,
                MagicMock(),
            ),
        )
        monkeypatch.setattr(
            "winml.modelkit.config.build._resolve_export_config_from_specs",
            lambda *args, **kwargs: mock_export_config,
        )

        cfg = generate_hf_build_config(
            "local-model",
            device="gpu",
            ep="DmlExecutionProvider",
            policy_overrides_config=True,
        )

        assert cfg.export is not None
        assert cfg.export.compatibility.transformers_attention == "eager"

    def test_generated_hf_config_can_split_build_and_export_policy_targets(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_loader_config: WinMLLoaderConfig,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        target_policy_calls: list[tuple[str, str, str | None]] = []
        export_policy_calls: list[tuple[str | None, str | None]] = []

        monkeypatch.setattr(
            "winml.modelkit.config.build.resolve_loader_config",
            lambda *args, **kwargs: (
                mock_loader_config,
                mock_hf_config,
                mock_model_class,
                MagicMock(),
            ),
        )
        monkeypatch.setattr(
            "winml.modelkit.config.build._resolve_export_config_from_specs",
            lambda *args, **kwargs: mock_export_config,
        )
        monkeypatch.setattr(
            "winml.modelkit.config.build._apply_target_policy",
            lambda config, *, device, precision, ep, backend: target_policy_calls.append(
                (device, precision, ep)
            ),
        )
        monkeypatch.setattr(
            "winml.modelkit.config.build.apply_export_compatibility_policy",
            lambda config, *, device, ep: export_policy_calls.append((device, ep)),
        )

        generate_hf_build_config(
            "local-model",
            device="gpu",
            ep="DmlExecutionProvider",
            export_policy_target=("auto", None),
            policy_overrides_config=True,
        )

        assert target_policy_calls == [("gpu", "auto", "DmlExecutionProvider")]
        assert export_policy_calls == [("auto", None)]

    def test_submodule_config_inherits_export_compatibility(self) -> None:
        parent = WinMLBuildConfig(
            loader=WinMLLoaderConfig(model_type="bert", task="fill-mask"),
            export=WinMLExportConfig(
                compatibility=ExportCompatibilityConfig(transformers_attention="eager")
            ),
        )
        sub_info = SubmoduleInfo(
            class_name="Linear",
            module_path="encoder.layer.0.output.dense",
            input_shapes=[[1, 4]],
            output_shapes=[[1, 4]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
            input_names=["hidden_states"],
        )

        sub_cfg = _build_submodule_config(sub_info, parent)

        assert sub_cfg.export is not None
        assert sub_cfg.export.compatibility.transformers_attention == "eager"


class TestLoadedConfigExportCompatibilityPolicy:
    def test_apply_export_policy_populates_loaded_config_without_compatibility(self) -> None:
        from winml.modelkit.config.build import apply_export_compatibility_policy

        cfg = WinMLBuildConfig(export=WinMLExportConfig())

        apply_export_compatibility_policy(cfg)

        assert cfg.export is not None
        assert cfg.export.compatibility.transformers_attention == "eager"

    def test_apply_export_policy_preserves_serialized_compatibility(self) -> None:
        from winml.modelkit.config.build import apply_export_compatibility_policy

        cfg = WinMLBuildConfig(
            export=WinMLExportConfig(
                compatibility=ExportCompatibilityConfig(transformers_attention="eager")
            )
        )

        apply_export_compatibility_policy(cfg, device="gpu", ep="DmlExecutionProvider")

        assert cfg.export is not None
        assert cfg.export.compatibility.transformers_attention == "eager"

    def test_serialized_empty_compatibility_receives_policy(self) -> None:
        from winml.modelkit.config.build import apply_export_compatibility_policy

        cfg = WinMLBuildConfig.from_dict({"export": {"compatibility": {}}})
        apply_export_compatibility_policy(cfg)

        assert cfg.export is not None
        assert cfg.export.compatibility.transformers_attention == "eager"

    def test_apply_export_policy_accepts_config_lists(self) -> None:
        from winml.modelkit.config.build import apply_export_compatibility_policy

        cfgs = [WinMLBuildConfig(export=WinMLExportConfig()), WinMLBuildConfig(export=None)]

        apply_export_compatibility_policy(cfgs)

        assert cfgs[0].export is not None
        assert cfgs[0].export.compatibility.transformers_attention == "eager"
        assert cfgs[1].export is None


# =============================================================================
# TestGetIoSpecsFromConfig - Unit tests for resolve_io_specs()
# =============================================================================


class TestPatchInputTensors:
    """_patch_input_tensors patches --input-specs onto auto-resolved specs by name."""

    def test_matched_name_patches_only_specified_fields(self) -> None:
        resolved = [
            InputTensorSpec(name="input_ids", dtype="int64", shape=(2, 16), value_range=(0, 30522)),
        ]
        # User only overrides shape; dtype and value_range must be preserved.
        patches = [InputTensorSpec(name="input_ids", dtype=None, shape=("batch", "seq"))]

        result = _patch_input_tensors(resolved, patches)

        assert len(result) == 1
        assert result[0].shape == ("batch", "seq")
        assert result[0].dtype == "int64"
        assert result[0].value_range == (0, 30522)

    def test_unlisted_inputs_are_preserved(self) -> None:
        resolved = [
            InputTensorSpec(name="input_ids", dtype="int64", shape=(2, 16)),
            InputTensorSpec(name="attention_mask", dtype="int64", shape=(2, 16)),
        ]
        patches = [InputTensorSpec(name="input_ids", shape=("batch", "seq"))]

        result = _patch_input_tensors(resolved, patches)

        names = {t.name for t in result}
        assert names == {"input_ids", "attention_mask"}
        mask = next(t for t in result if t.name == "attention_mask")
        assert mask.dtype == "int64"

    def test_unknown_name_is_appended(self) -> None:
        resolved = [InputTensorSpec(name="input_ids", dtype="int64", shape=(2, 16))]
        patches = [InputTensorSpec(name="extra", dtype="float32", shape=(1, 4))]

        result = _patch_input_tensors(resolved, patches)

        assert [t.name for t in result] == ["input_ids", "extra"]
        assert result[1].dtype == "float32"

    def test_does_not_mutate_resolved_input(self) -> None:
        resolved = [InputTensorSpec(name="input_ids", dtype="int64", shape=(2, 16))]
        patches = [InputTensorSpec(name="input_ids", shape=("batch", "seq"))]

        _patch_input_tensors(resolved, patches)

        assert resolved[0].shape == (2, 16)

    def test_none_resolved_uses_patches(self) -> None:
        patches = [InputTensorSpec(name="input_ids", dtype="int64", shape=(1, 8))]

        result = _patch_input_tensors(None, patches)

        assert [t.name for t in result] == ["input_ids"]


class TestMergeExportOverrides:
    """merge_export_overrides patches input-specs and re-derives dynamic axes."""

    def _base(self) -> WinMLBuildConfig:
        return WinMLBuildConfig(
            export=WinMLExportConfig(
                input_tensors=[
                    InputTensorSpec(
                        name="input_ids", dtype="int64", shape=(1, 16), value_range=(0, 30522)
                    ),
                    InputTensorSpec(name="attention_mask", dtype="int64", shape=(1, 16)),
                ],
            )
        )

    def test_symbolic_dims_derive_dynamic_axes(self) -> None:
        # Regression: symbolic --input-specs dims must produce dynamic_axes even
        # without --dynamic-axes, matching WinMLExportConfig.__post_init__.
        base = self._base()
        patches = [InputTensorSpec(name="input_ids", dtype=None, shape=("batch", "seq"))]

        merged = merge_export_overrides(base, {"input_tensors": patches})

        assert merged.export.dynamic_axes == {"input_ids": {0: "batch", 1: "seq"}}

    @pytest.mark.parametrize("new_axis", [32, "replacement"])
    def test_saved_shape_patch_replaces_only_the_previously_inferred_axes(self, new_axis):
        def build(axis):
            return WinMLBuildConfig(
                export=WinMLExportConfig(
                    input_tensors=[
                        InputTensorSpec(name="features", shape=(1, axis)),
                        InputTensorSpec(name="extra", shape=(1, "other")),
                    ],
                    dynamic_axes={"features": {0: "batch"}, "result": {0: "batch"}},
                )
            )

        saved = build("original").to_dict()
        base = WinMLBuildConfig.from_dict(json.loads(json.dumps(saved)))
        patches = [InputTensorSpec(name="features", shape=(1, new_axis))]
        merged = merge_export_overrides(base, {"input_tensors": patches})

        assert merged.export.dynamic_axes == build(new_axis).export.dynamic_axes
        assert base.to_dict() == saved

    @pytest.mark.parametrize("old_axis", ["old", 1])
    def test_input_specs_and_explicit_axes_are_checked_against_the_new_shape(self, old_axis):
        base = WinMLBuildConfig(
            export=WinMLExportConfig(
                input_tensors=[InputTensorSpec(name="features", shape=(old_axis, 8))],
                dynamic_axes={"features": {0: "old"}, "result": {0: "batch"}},
            )
        )
        saved = base.to_dict()
        base = WinMLBuildConfig.from_dict(json.loads(json.dumps(saved)))
        patch = InputTensorSpec(name="features", shape=("updated", 8))
        merged = merge_export_overrides(
            base,
            {"input_tensors": [patch], "dynamic_axes": {"features": {"0": "updated"}}},
        )
        assert merged.export.dynamic_axes == {
            patch.name: {0: patch.shape[0]},
            "result": base.export.dynamic_axes["result"],
        }
        assert base.to_dict() == saved

    def test_preserves_unlisted_inputs_and_fields(self) -> None:
        base = self._base()
        patches = [InputTensorSpec(name="input_ids", shape=("batch", "seq"))]

        merged = merge_export_overrides(base, {"input_tensors": patches})

        names = {t.name for t in merged.export.input_tensors}
        assert names == {"input_ids", "attention_mask"}
        ids = next(t for t in merged.export.input_tensors if t.name == "input_ids")
        assert ids.dtype == "int64"  # preserved, not forced to float32
        assert ids.value_range == (0, 30522)

    def test_does_not_mutate_base(self) -> None:
        base = self._base()
        patches = [InputTensorSpec(name="input_ids", shape=("batch", "seq"))]

        merge_export_overrides(base, {"input_tensors": patches})

        assert base.export.input_tensors[0].shape == (1, 16)
        assert base.export.dynamic_axes is None

    def test_explicit_dynamic_axes_merged_with_symbolic(self) -> None:
        base = self._base()
        merged = merge_export_overrides(
            base,
            {
                "dynamic_axes": {"attention_mask": {"0": "batch"}},
                "input_tensors": [InputTensorSpec(name="input_ids", shape=(1, "seq"))],
            },
        )

        assert merged.export.dynamic_axes == {
            "attention_mask": {0: "batch"},
            "input_ids": {1: "seq"},
        }

    def test_conflicting_dynamic_axes_raises(self) -> None:
        base = self._base()
        with pytest.raises(ValueError, match="Conflicting dynamic axis"):
            merge_export_overrides(
                base,
                {
                    "dynamic_axes": {"input_ids": {"0": "batch"}},
                    "input_tensors": [InputTensorSpec(name="input_ids", shape=("other", "seq"))],
                },
            )

    def test_non_input_overrides_merged(self) -> None:
        base = self._base()
        merged = merge_export_overrides(base, {"opset_version": 18})

        assert merged.export.opset_version == 18
        # input_tensors untouched when not patched
        assert [t.name for t in merged.export.input_tensors] == ["input_ids", "attention_mask"]


class TestExportCompatibilityBuildConfig:
    def test_export_compatibility_changes_cache_key(self) -> None:
        default_config = WinMLBuildConfig(export=WinMLExportConfig())
        eager_config = WinMLBuildConfig(
            export=WinMLExportConfig(
                compatibility=ExportCompatibilityConfig(transformers_attention="eager")
            )
        )

        assert default_config.generate_cache_key() != eager_config.generate_cache_key()

    def test_trim_split_grouped_conv_round_trips_and_changes_cache_key(self) -> None:
        default_config = WinMLBuildConfig()
        enabled_config = WinMLBuildConfig(
            optim=WinMLOptimizationConfig(trim_split_grouped_conv=True)
        )

        serialized = enabled_config.to_dict()
        restored = WinMLBuildConfig.from_dict(serialized)

        assert serialized["optim"] == {"trim_split_grouped_conv": True}
        assert restored.optim["trim_split_grouped_conv"] is True
        assert default_config.generate_cache_key() != enabled_config.generate_cache_key()

    def test_registered_export_merge_preserves_override_compatibility(self) -> None:
        from winml.modelkit.config.build import _merge_export_config

        base = WinMLExportConfig()
        override = WinMLExportConfig(
            compatibility=ExportCompatibilityConfig(transformers_attention="eager")
        )

        merged = _merge_export_config(base, override)

        assert merged.compatibility.transformers_attention == "eager"


class TestGetIoSpecsFromConfig:
    """Unit tests for resolve_io_specs function."""

    def test_bert_returns_text_inputs(self) -> None:
        """BERT returns input_ids, attention_mask as expected inputs."""
        from transformers import BertConfig

        hf_config = BertConfig(
            vocab_size=TEXT_VOCAB_SIZE,
            hidden_size=TEXT_HIDDEN_SIZE,
            num_hidden_layers=TEXT_NUM_HIDDEN_LAYERS,
            num_attention_heads=TEXT_NUM_ATTENTION_HEADS,
            intermediate_size=TEXT_INTERMEDIATE_SIZE,
            max_position_embeddings=TEXT_MAX_POSITION_EMBEDDINGS,
        )

        specs = resolve_io_specs(
            model_type="bert",
            task="fill-mask",
            hf_config=hf_config,
        )

        assert "input_ids" in specs["input_names"]
        assert "attention_mask" in specs["input_names"]

    def test_returns_input_shapes(self) -> None:
        """Verifies input_shapes is populated from dummy input generation."""
        from transformers import BertConfig

        hf_config = BertConfig(
            vocab_size=TEXT_VOCAB_SIZE,
            hidden_size=TEXT_HIDDEN_SIZE,
            num_hidden_layers=TEXT_NUM_HIDDEN_LAYERS,
            num_attention_heads=TEXT_NUM_ATTENTION_HEADS,
            intermediate_size=TEXT_INTERMEDIATE_SIZE,
            max_position_embeddings=TEXT_MAX_POSITION_EMBEDDINGS,
        )

        specs = resolve_io_specs(
            model_type="bert",
            task="fill-mask",
            hf_config=hf_config,
        )

        assert "input_shapes" in specs
        assert len(specs["input_shapes"]) > 0
        # Each shape should be a tuple
        for shape in specs["input_shapes"]:
            assert isinstance(shape, tuple)
            assert len(shape) >= 2  # At least (batch, sequence)

    def test_invalid_model_type_raises(self) -> None:
        """Invalid model_type raises ValueError."""
        from transformers import BertConfig

        hf_config = BertConfig(
            vocab_size=TEXT_VOCAB_SIZE,
            hidden_size=TEXT_HIDDEN_SIZE,
            num_hidden_layers=TEXT_NUM_HIDDEN_LAYERS,
            num_attention_heads=TEXT_NUM_ATTENTION_HEADS,
            intermediate_size=TEXT_INTERMEDIATE_SIZE,
            max_position_embeddings=TEXT_MAX_POSITION_EMBEDDINGS,
        )

        with pytest.raises(ValueError, match="No OnnxConfig registered"):
            resolve_io_specs(
                model_type="invalid_model_type_that_does_not_exist",
                task="fill-mask",
                hf_config=hf_config,
            )


# =============================================================================
# TestGenerateBuildConfigFast - Fast tests (no network, use mocks)
# =============================================================================


class TestGenerateBuildConfigFast:
    """Fast tests for generate_build_config using mocks (no network)."""

    def test_returns_winml_build_config(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """generate_build_config returns WinMLBuildConfig instance."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            result = generate_build_config("bert-base-uncased")

        assert isinstance(result, WinMLBuildConfig)

    def test_model_type_none_raises(self) -> None:
        """model_type=None in HF config raises ValueError."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                side_effect=ValueError("does not have 'model_type' attribute"),
            ),
            pytest.raises(ValueError, match="does not have 'model_type' attribute"),
        ):
            generate_build_config("some-model")

    def test_task_override_used(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Explicit task parameter is passed to resolve_loader_config."""
        tc_loader_config = WinMLLoaderConfig(
            task="text-classification",
            model_class="BertForSequenceClassification",
            model_type="bert",
        )
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(tc_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            generate_build_config("bert-base-uncased", task="text-classification")

        # Verify task was passed to resolve_loader_config
        mock_resolve.assert_called_once()
        call_kwargs = mock_resolve.call_args
        assert call_kwargs.kwargs.get("task") == "text-classification"

    def test_model_class_override_used(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Explicit model_class parameter is passed to resolve_loader_config."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            generate_build_config("bert-base-uncased", model_class="BertForMaskedLM")

        # Verify model_class was passed
        mock_resolve.assert_called_once()
        call_kwargs = mock_resolve.call_args
        assert call_kwargs.kwargs.get("model_class") == "BertForMaskedLM"

    def test_merge_config_called_with_override(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Override config is merged via merge_config."""
        override = WinMLBuildConfig()

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.config.build.merge_config", return_value=WinMLBuildConfig()
            ) as mock_merge,
        ):
            generate_build_config("bert-base-uncased", override=override)

        # Verify merge_config was called with the override
        mock_merge.assert_called_once()
        call_args = mock_merge.call_args
        assert call_args[0][1] is override


# =============================================================================
# TestStep45PreservesModelType - STEP 4.5 precision policy must keep model_type
# =============================================================================


class TestStep45PreservesModelType:
    """STEP 4.5's precision policy must preserve the quant ``model_type``.

    ``_assemble_config`` stamps ``quant.model_type`` (plus ``task`` / ``model_id``)
    so ``quantize_onnx`` can dispatch a registered model-type quant finalizer.
    The weight-only (RTN) and FP16 policy branches historically *replaced* the
    quant config with a fresh object, silently dropping those identity fields —
    so the finalizer never ran and weight-only builds fell back to the default
    RTN block size instead of the finalizer's pinned scheme. These are the
    regression guards; they use a synthetic ``model_type`` (no real arch names).
    """

    def _run(
        self,
        policy: PrecisionPolicy,  # noqa: F821 - imported inside test
        loader_config: WinMLLoaderConfig,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> WinMLBuildConfig:
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.config.precision.resolve_precision",
                return_value=policy,
            ),
        ):
            return generate_build_config(
                "some/model",
                task="feature-extraction",
                precision=policy.precision,
                device=policy.device,
            )

    def test_weight_only_policy_preserves_model_type(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Weight-only (RTN) precision keeps model_type/task/model_id."""
        from winml.modelkit.config.precision import PrecisionPolicy

        loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="SomeModelClass",
            model_type="some_variant_only",
        )
        policy = PrecisionPolicy(
            device="cpu",
            precision="w4a32",
            weight_type=None,
            activation_type=None,
            compile_provider=None,
        )

        result = self._run(
            policy, loader_config, mock_hf_config, mock_model_class, mock_export_config
        )

        assert result.quant is not None
        assert result.quant.mode == "rtn"
        assert result.quant.rtn_bits == 4
        # The regression: identity fields must survive the policy replacement so
        # quantize_onnx can resolve the registered model-type quant finalizer.
        assert result.quant.model_type == "some_variant_only"
        assert result.quant.task == "feature-extraction"
        assert result.quant.model_id == "some/model"

    def test_fp16_policy_preserves_model_type(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """FP16 precision keeps model_type/task/model_id."""
        from winml.modelkit.config.precision import PrecisionPolicy

        loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="SomeModelClass",
            model_type="some_variant_only",
        )
        policy = PrecisionPolicy(
            device="gpu",
            precision="fp16",
            weight_type=None,
            activation_type=None,
            compile_provider=None,
        )

        result = self._run(
            policy, loader_config, mock_hf_config, mock_model_class, mock_export_config
        )

        assert result.quant is not None
        assert result.quant.mode == "fp16"
        assert result.quant.model_type == "some_variant_only"
        assert result.quant.task == "feature-extraction"
        assert result.quant.model_id == "some/model"


# =============================================================================
# TestHfOverridePolicyPrecedence - config override vs target policy ordering
# =============================================================================


class TestHfOverridePolicyPrecedence:
    """JSON/config overrides beat defaults; explicit CLI policy can beat JSON."""

    @staticmethod
    def _run(
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
        *,
        use_legacy_dispatcher: bool = False,
        override_data: dict | None = None,
        policy_data: dict | None = None,
        **kwargs,
    ) -> WinMLBuildConfig:
        from winml.modelkit.config.precision import PrecisionPolicy

        policy = PrecisionPolicy(
            **(
                policy_data
                or {
                    "device": "npu",
                    "precision": "int8",
                    "weight_type": "uint8",
                    "activation_type": "uint8",
                    "compile_provider": "qnn",
                }
            )
        )
        effective_override = (
            {
                "quant": None,
                "compile": {
                    "execution_provider": "openvino",
                    "device": "npu",
                },
            }
            if override_data is None
            else override_data
        )
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    mock_loader_config,
                    mock_hf_config,
                    mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.config.build._resolve_policy_target",
                return_value=("npu", "QNNExecutionProvider"),
            ),
            patch(
                "winml.modelkit.config.precision.resolve_precision",
                return_value=policy,
            ),
        ):
            generator = generate_build_config if use_legacy_dispatcher else generate_hf_build_config
            return generator(
                "some/model",
                override=effective_override,
                **kwargs,
            )

    def test_override_beats_default_target_policy(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
        )

        assert result.quant is None
        assert result.compile is not None
        assert result.compile.ep_config.provider == "openvino"

    def test_explicit_cli_target_policy_beats_override(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            policy_overrides_config=True,
        )

        assert result.quant is not None
        assert result.quant.weight_type == "uint8"
        assert result.compile is not None
        assert result.compile.ep_config.provider == "qnn"
        restored = WinMLBuildConfig.from_dict(json.loads(json.dumps(result.to_dict())))
        restored.validate()
        assert restored.quant is not None
        assert restored.quant.task == mock_loader_config.task
        assert restored.quant.model_id == "some/model"
        assert restored.quant.model_type == mock_loader_config.model_type

    def test_sparse_json_deserializes_tensor_specs(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            override_data={
                "export": {
                    "input_tensors": [
                        {
                            "name": "input_ids",
                            "dtype": "int64",
                            "shape": [1, 8],
                        }
                    ],
                    "output_tensors": [{"name": "logits"}],
                }
            },
        )

        assert result.export is not None
        assert result.export.input_tensors is not None
        assert isinstance(result.export.input_tensors[0], InputTensorSpec)
        assert result.export.output_tensors is not None
        assert isinstance(result.export.output_tensors[0], OutputTensorSpec)
        assert result.to_dict()["export"]["output_tensors"] == [{"name": "logits"}]

    def test_submodule_trace_uses_merged_export_inputs(
        self, mock_hf_config, mock_model_class, mock_loader_config, mock_export_config
    ) -> None:
        inputs = mock_export_config.input_tensors
        patch_spec = {"name": inputs[0].name, "shape": [2, 8], "dtype": "int32"}
        override = {"export": {"input_tensors": [patch_spec]}}
        args = mock_hf_config, mock_model_class, mock_loader_config, mock_export_config
        expected = self._run(*args, override_data=override).export.input_tensors

        with patch(
            "winml.modelkit.config.build._find_submodules_by_class", return_value=[]
        ) as trace:
            self._run(*args, module="Block", override_data=override)

        trace.assert_called_once()
        assert trace.call_args.kwargs["input_shapes"] == [
            spec.concrete_shape() for spec in expected
        ]
        assert trace.call_args.kwargs["input_dtypes"] == [spec.dtype for spec in expected]
        assert trace.call_args.kwargs["input_names"] == [spec.name for spec in expected]
        assert len(expected) == len(inputs)

    def test_sparse_json_uses_quant_compat_deserializer(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            override_data={"quant": {"mode": "qdq"}},
        )

        assert result.quant is not None
        assert result.quant.mode == "static"

    def test_sparse_json_deserializes_eval_once(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            override_data={"eval": {"dataset": {"samples": 5}}},
        )

        assert result.eval is not None
        assert result.eval.dataset.samples == 5

    def test_sparse_quant_reenabled_after_fp32_policy_preserves_identity(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            override_data={"quant": {"samples": 5}},
            policy_data={
                "device": "cpu",
                "precision": "fp32",
                "weight_type": None,
                "activation_type": None,
                "compile_provider": None,
            },
        )

        assert result.quant is not None
        assert result.quant.samples == 5
        assert result.quant.task == mock_loader_config.task
        assert result.quant.model_id == "some/model"
        assert result.quant.model_type == mock_loader_config.model_type
        result.validate()

    def test_explicit_qdq_policy_resets_conflicting_quant_mode(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            override_data={"quant": {"mode": "fp16"}},
            policy_overrides_config=True,
        )

        assert result.quant is not None
        assert result.quant.mode == "static"
        assert result.quant.weight_type == "uint8"
        assert result.quant.activation_type == "uint8"

    def test_legacy_dispatcher_preserves_explicit_target_precedence(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        result = self._run(
            mock_hf_config,
            mock_model_class,
            mock_loader_config,
            mock_export_config,
            use_legacy_dispatcher=True,
            device="npu",
            precision="int8",
            ep="qnn",
        )

        assert result.quant is not None
        assert result.quant.weight_type == "uint8"
        assert result.compile is not None
        assert result.compile.ep_config.provider == "qnn"
        result.validate()
        assert result.quant.model_type == mock_loader_config.model_type


# =============================================================================
# TestRegistryShortCircuit - Registry-before-Optimum export config resolution
# =============================================================================


class TestRegistryShortCircuit:
    """Tests for the registry short-circuit path in generate_build_config.

    When MODEL_BUILD_CONFIGS has a registered config with input_tensors,
    the Optimum _resolve_export_config_from_specs() call is skipped.
    """

    def test_registry_with_input_tensors_skips_optimum(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
    ) -> None:
        """Registry config with input_tensors skips Optimum lookup."""
        blip_like_export = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(1, 3, 384, 384)),
                InputTensorSpec(name="input_ids", dtype="int64", shape=(1, 64)),
            ],
            output_tensors=[OutputTensorSpec(name="logits")],
        )
        blip_like_config = WinMLBuildConfig(export=blip_like_export)
        loader_config = WinMLLoaderConfig(
            task="image-text-to-text",
            model_class="BlipForConditionalGeneration",
            model_type="blip",
        )
        mock_hf_config.model_type = "blip"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
            ) as mock_optimum,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {"blip": blip_like_config}),
        ):
            result = generate_build_config("Salesforce/blip-image-captioning-base")

        # Optimum should NOT have been called
        mock_optimum.assert_not_called()
        # Result should have the registered input_tensors
        assert result.export.input_tensors is not None
        assert len(result.export.input_tensors) == 2
        assert result.export.input_tensors[0].name == "pixel_values"

    def test_registry_without_export_falls_through_to_optimum(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Registry config without export falls through to Optimum."""
        # BERT_CONFIG has optim only, no export
        bert_like_config = WinMLBuildConfig(
            optim=WinMLOptimizationConfig(gelu_fusion=True),
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_optimum,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {"bert": bert_like_config}),
        ):
            generate_build_config("bert-base-uncased")

        # Optimum SHOULD have been called
        mock_optimum.assert_called_once()

    def test_registry_skip_optimize_survives_assembly(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Registered skip_optimize is carried into generated configs."""
        registry_config = WinMLBuildConfig(
            export=WinMLExportConfig(dynamo=False, opset_version=18),
            optim=WinMLOptimizationConfig(),
            skip_optimize=True,
        )
        loader_config = WinMLLoaderConfig(
            task="text-generation",
            model_class="Qwen3ForCausalLM",
            model_type="qwen3_transformer_only",
        )
        mock_hf_config.model_type = "qwen3"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch(
                "winml.modelkit.models.hf.MODEL_BUILD_CONFIGS",
                {"qwen3-transformer-only": registry_config},
            ),
        ):
            result = generate_hf_build_config(
                "Qwen/Qwen3-1.7B",
                model_type="qwen3_transformer_only",
                task="text-generation",
            )

        assert result.skip_optimize is True

    def test_registry_with_none_input_tensors_falls_through(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Registry config with export but input_tensors=None falls through."""
        config_with_empty_export = WinMLBuildConfig(
            export=WinMLExportConfig(),  # input_tensors defaults to None
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_optimum,
            patch(
                "winml.modelkit.models.hf.MODEL_BUILD_CONFIGS",
                {"bert": config_with_empty_export},
            ),
        ):
            generate_build_config("bert-base-uncased")

        # Optimum SHOULD have been called (input_tensors is None)
        mock_optimum.assert_called_once()

    def test_registry_export_options_merge_with_optimum_io(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
    ) -> None:
        """Registered exporter options override the Optimum-resolved defaults."""
        loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="SomeModel",
            model_type="custom_variant",
        )
        mock_hf_config.model_type = "custom_variant"
        resolved_export = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="input_ids", dtype="int64", shape=(1, 8)),
            ],
            output_tensors=[OutputTensorSpec(name="hidden_states")],
        )
        registered_config = WinMLBuildConfig(
            export=WinMLExportConfig(
                dynamo=False,
                opset_version=18,
                export_params=False,
                do_constant_folding=False,
                verbose=True,
                enable_hierarchy_tags=False,
                clean_onnx=True,
                hierarchy_tag_format="module_only",
            ),
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=resolved_export,
            ) as mock_optimum,
            patch(
                "winml.modelkit.models.hf.MODEL_BUILD_CONFIGS",
                {"custom-variant": registered_config},
            ),
        ):
            result = generate_build_config("some/model")

        mock_optimum.assert_called_once()
        assert result.export.input_tensors == resolved_export.input_tensors
        assert result.export.output_tensors == resolved_export.output_tensors
        assert result.export.dynamo is False
        assert result.export.opset_version == 18
        assert result.export.export_params is False
        assert result.export.do_constant_folding is False
        assert result.export.verbose is True
        assert result.export.enable_hierarchy_tags is False
        assert result.export.clean_onnx is True
        assert result.export.hierarchy_tag_format == "module_only"

    @pytest.mark.parametrize(
        ("override", "expected_batch_size"),
        [
            pytest.param(None, 4, id="registry"),
            pytest.param({"export": {"batch_size": 2}}, 2, id="mapping-override"),
            pytest.param(
                WinMLBuildConfig(export=WinMLExportConfig(batch_size=3)),
                3,
                id="config-override",
            ),
        ],
    )
    def test_effective_batch_size_shapes_optimum_io(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        override: dict | WinMLBuildConfig | None,
        expected_batch_size: int,
    ) -> None:
        """User, registry, and default precedence applies while generating shapes."""
        loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="SomeModel",
            model_type="batch_variant",
        )
        mock_hf_config.model_type = "batch_variant"
        registered_config = WinMLBuildConfig(
            export=WinMLExportConfig(batch_size=4),
        )

        def resolve_export(**kwargs) -> WinMLExportConfig:
            batch_size = kwargs["batch_size"]
            return WinMLExportConfig(
                batch_size=batch_size,
                input_tensors=[
                    InputTensorSpec(
                        name="input_ids",
                        dtype="int64",
                        shape=(batch_size, 8),
                    ),
                ],
            )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                side_effect=resolve_export,
            ) as mock_optimum,
            patch(
                "winml.modelkit.models.hf.MODEL_BUILD_CONFIGS",
                {"batch-variant": registered_config},
            ),
        ):
            result = generate_build_config("some/model", override=override)

        assert mock_optimum.call_args.kwargs["batch_size"] == expected_batch_size
        assert result.export.batch_size == expected_batch_size
        assert result.export.input_tensors is not None
        assert result.export.input_tensors[0].shape == (expected_batch_size, 8)

    def test_registry_deepcopy_prevents_mutation(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
    ) -> None:
        """Registry export config is deepcopied, preventing singleton mutation."""
        original_export = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="pixel_values", dtype="float32", shape=(1, 3, 224, 224)),
            ],
            output_tensors=[OutputTensorSpec(name="logits")],
        )
        registry_config = WinMLBuildConfig(export=original_export)
        loader_config = WinMLLoaderConfig(
            task="image-classification",
            model_class="SomeVisionModel",
            model_type="some-vision",
        )
        mock_hf_config.model_type = "some-vision"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {"some-vision": registry_config}),
        ):
            result = generate_build_config("some/vision-model")

        # Result export should NOT be the same object as registry export
        assert result.export is not original_export
        assert result.export.input_tensors is not original_export.input_tensors
        # Content should be preserved (deepcopy correctness)
        assert len(result.export.input_tensors) == 1
        assert result.export.input_tensors[0].name == "pixel_values"
        assert result.export.input_tensors[0].shape == (1, 3, 224, 224)
        assert result.export.input_tensors[0].dtype == "float32"

    def test_registry_underscore_normalization(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
    ) -> None:
        """Registry lookup normalizes underscores to hyphens (e.g., clip_text_model)."""
        clip_export = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(name="input_ids", dtype="int64", shape=(1, 77)),
            ],
            output_tensors=[OutputTensorSpec(name="text_embeds")],
        )
        clip_config = WinMLBuildConfig(export=clip_export)
        loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="CLIPTextModel",
            model_type="clip_text_model",  # underscores from HF config
        )
        mock_hf_config.model_type = "clip_text_model"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
            ) as mock_optimum,
            # Registry uses hyphens
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {"clip-text-model": clip_config}),
        ):
            result = generate_build_config("openai/clip-vit-base-patch32")

        # Underscore model_type should match hyphenated registry key
        mock_optimum.assert_not_called()
        assert result.export.input_tensors[0].name == "input_ids"

    def test_registry_empty_list_input_tensors_skips_optimum(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
    ) -> None:
        """Registry config with input_tensors=[] skips Optimum (is not None)."""
        config_with_empty_list = WinMLBuildConfig(
            export=WinMLExportConfig(input_tensors=[]),
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
            ) as mock_optimum,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {"bert": config_with_empty_list}),
        ):
            result = generate_build_config("bert-base-uncased")

        # [] is not None, so short-circuit fires
        mock_optimum.assert_not_called()
        assert result.export.input_tensors == []

    def test_registry_miss_falls_through_to_optimum(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Model not in registry at all falls through to Optimum."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_optimum,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),  # empty registry
        ):
            result = generate_build_config("some/unknown-model")

        mock_optimum.assert_called_once()
        assert result.export is mock_export_config


# =============================================================================
# TestBuildSubmoduleConfig - Unit tests for _build_submodule_config()
# =============================================================================


class TestBuildSubmoduleConfig:
    """Tests for _build_submodule_config with multi-input/output modules."""

    @pytest.fixture
    def parent_config(self) -> WinMLBuildConfig:
        """Create a parent config with non-default optim/compile for inheritance tests."""
        from winml.modelkit.compiler import WinMLCompileConfig
        from winml.modelkit.optim import WinMLOptimizationConfig

        return WinMLBuildConfig(
            optim=WinMLOptimizationConfig(gelu_fusion=True, matmul_add_fusion=True),
            compile=WinMLCompileConfig(),
        )

    def test_single_input_single_output(self, parent_config: WinMLBuildConfig) -> None:
        """Basic case: 1 input tensor, 1 output tensor."""
        sub_info = SubmoduleInfo(
            class_name="Conv2d",
            module_path="encoder.layer.0.conv",
            input_shapes=[[1, 64, 32, 32]],
            output_shapes=[[1, 128, 16, 16]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert isinstance(result, WinMLBuildConfig)
        assert result.export.input_tensors is not None
        assert len(result.export.input_tensors) == 1
        assert result.export.input_tensors[0].name == "input_0"
        assert result.export.input_tensors[0].shape == (1, 64, 32, 32)

        assert result.export.output_tensors is not None
        assert len(result.export.output_tensors) == 1
        assert result.export.output_tensors[0].name == "output_0"

    @pytest.mark.parametrize("dynamo", [False, True])
    def test_preserves_parent_exporter_choice(
        self,
        parent_config: WinMLBuildConfig,
        dynamo: bool,
    ) -> None:
        """An explicit parent exporter choice survives submodule specialization."""
        assert parent_config.export is not None
        parent_config.export.dynamo = dynamo
        sub_info = SubmoduleInfo(
            class_name="Linear",
            module_path="encoder.proj",
            input_shapes=[[1, 8]],
            output_shapes=[[1, 8]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.export is not None
        assert result.export.dynamo is dynamo

    def test_multi_input(self, parent_config: WinMLBuildConfig) -> None:
        """SubmoduleInfo with 2 input_shapes creates 2 InputTensorSpec."""
        sub_info = SubmoduleInfo(
            class_name="CrossAttention",
            module_path="decoder.cross_attn",
            input_shapes=[[1, 16, 64], [1, 16, 64]],
            output_shapes=[[1, 16, 64]],
            input_dtypes=["float32", "float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.export.input_tensors is not None
        assert len(result.export.input_tensors) == 2
        assert result.export.input_tensors[0].name == "input_0"
        assert result.export.input_tensors[0].shape == (1, 16, 64)
        assert result.export.input_tensors[1].name == "input_1"
        assert result.export.input_tensors[1].shape == (1, 16, 64)

    def test_multi_output(self, parent_config: WinMLBuildConfig) -> None:
        """SubmoduleInfo with 2 output_shapes creates 2 OutputTensorSpec."""
        sub_info = SubmoduleInfo(
            class_name="SplitHead",
            module_path="encoder.split",
            input_shapes=[[1, 32, 128]],
            output_shapes=[[1, 32, 64], [1, 32, 64]],
            input_dtypes=["float32"],
            output_dtypes=["float32", "float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.export.output_tensors is not None
        assert len(result.export.output_tensors) == 2
        assert result.export.output_tensors[0].name == "output_0"
        assert result.export.output_tensors[1].name == "output_1"

    def test_dtype_propagated(self, parent_config: WinMLBuildConfig) -> None:
        """Verify input_dtypes flow to InputTensorSpec.dtype."""
        sub_info = SubmoduleInfo(
            class_name="Embedding",
            module_path="encoder.embed",
            input_shapes=[[1, 128]],
            output_shapes=[[1, 128, 64]],
            input_dtypes=["int64"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.export.input_tensors is not None
        assert result.export.input_tensors[0].dtype == "int64"

    def test_inherits_optim_from_parent(self, parent_config: WinMLBuildConfig) -> None:
        """Verify optim/compile are deep-copied from parent config."""
        sub_info = SubmoduleInfo(
            class_name="Linear",
            module_path="classifier.dense",
            input_shapes=[[1, 64]],
            output_shapes=[[1, 10]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        # optim should have same values as parent
        assert result.optim == parent_config.optim
        # But must be a deep copy, not the same object
        assert result.optim is not parent_config.optim

        # compile should also be inherited and deep-copied
        assert result.compile is not parent_config.compile

    def test_submodule_omits_task(self, parent_config: WinMLBuildConfig) -> None:
        """Submodule config omits task (submodules don't have tasks), keeps model_type."""
        parent_config.loader.task = "fill-mask"
        parent_config.loader.model_type = "bert"

        sub_info = SubmoduleInfo(
            class_name="BertAttention",
            module_path="encoder.layer.0.attention",
            input_shapes=[[1, 16, 64]],
            output_shapes=[[1, 16, 64]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.loader.task is None
        assert result.loader.model_type == "bert"
        assert result.loader.model_class == "BertAttention"
        assert result.loader.module_path == "encoder.layer.0.attention"

    def test_quant_uses_random_for_submodules(self, parent_config: WinMLBuildConfig) -> None:
        """Submodule quant uses random dataset (task=None, model_id=None)."""
        parent_config.loader.task = "fill-mask"
        parent_config.loader.model_type = "bert"

        sub_info = SubmoduleInfo(
            class_name="BertAttention",
            module_path="encoder.layer.0.attention",
            input_shapes=[[1, 16, 64]],
            output_shapes=[[1, 16, 64]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        # Submodule quant should exist with task=None (random dataset fallback)
        assert result.quant is not None
        assert result.quant.task is None
        assert result.quant.model_id is None
        assert result.quant.samples == 1

    @pytest.mark.parametrize("precision", ["fp16", "int4", "w8a16", "int16"])
    def test_submodule_preserves_resolved_precision_without_parent_calibration(
        self, parent_config: WinMLBuildConfig, precision: str
    ) -> None:
        quant, _ = resolve_quant_compile_config(device="npu", precision=precision)
        assert quant is not None
        quant.task = "feature-extraction"
        quant.model_id = "parent"
        quant.dataset_name = "parent-data"
        parent_config.quant = quant
        sub_info = SubmoduleInfo(
            class_name="Layer",
            module_path="layer",
            input_shapes=[[1, 8]],
            output_shapes=[[1, 8]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        child = _build_submodule_config(sub_info, parent_config)
        restored = WinMLBuildConfig.from_dict(json.loads(json.dumps(child.to_dict())))

        assert restored.quant is not None
        assert restored.quant.mode == quant.mode
        assert restored.quant.weight_type == quant.weight_type
        assert restored.quant.activation_type == quant.activation_type
        assert restored.quant.rtn_bits == quant.rtn_bits
        assert restored.quant.samples == 1
        assert restored.quant.task is restored.quant.model_id is restored.quant.dataset_name is None
        assert quant.dataset_name == "parent-data"

    def test_disabled_parent_quant_stays_disabled(
        self,
        parent_config: WinMLBuildConfig,
    ) -> None:
        parent_config.quant = None
        sub_info = SubmoduleInfo(
            class_name="Linear",
            module_path="encoder.proj",
            input_shapes=[[1, 8]],
            output_shapes=[[1, 8]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.quant is None

    def test_submodule_config_with_quant_passes_validate(
        self,
        parent_config: WinMLBuildConfig,
    ) -> None:
        """Submodule config with quant(task=None) passes validate()."""
        parent_config.loader.task = "image-classification"
        parent_config.loader.model_type = "resnet"

        sub_info = SubmoduleInfo(
            class_name="ResNetConvLayer",
            module_path="encoder.stages.0.layers.0.layer.0",
            input_shapes=[[1, 64, 32, 32]],
            output_shapes=[[1, 128, 16, 16]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        # Should NOT raise — validation relaxed for submodules
        result.compile = None
        result.validate()

    def test_submodule_quant_omits_task_in_json(
        self,
        parent_config: WinMLBuildConfig,
    ) -> None:
        """Submodule quant serialization omits task, model_id, dataset_name when None."""
        parent_config.loader.task = "fill-mask"
        parent_config.loader.model_type = "bert"

        sub_info = SubmoduleInfo(
            class_name="BertAttention",
            module_path="encoder.layer.0.attention",
            input_shapes=[[1, 16, 64]],
            output_shapes=[[1, 16, 64]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        quant_dict = result.quant.to_dict()
        assert "task" not in quant_dict
        assert "model_id" not in quant_dict
        assert "dataset_name" not in quant_dict

    def test_empty_inputs(self, parent_config: WinMLBuildConfig) -> None:
        """SubmoduleInfo with empty input_shapes results in input_tensors=None."""
        sub_info = SubmoduleInfo(
            class_name="Constant",
            module_path="encoder.constant",
            input_shapes=[],
            output_shapes=[[1, 64]],
            input_dtypes=[],
            output_dtypes=["float32"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        # Empty list is falsy, so input_tensors should be set to None
        assert result.export.input_tensors is None

    def test_input_names_propagate(self, parent_config: WinMLBuildConfig) -> None:
        """SubmoduleInfo.input_names propagate to InputTensorSpec.name."""
        sub_info = SubmoduleInfo(
            class_name="ResNetBottleNeckLayer",
            module_path="encoder.stages.0.layers.0",
            input_shapes=[[1, 64, 32, 32]],
            output_shapes=[[1, 256, 32, 32]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
            input_names=["hidden_state"],
        )

        result = _build_submodule_config(sub_info, parent_config)

        assert result.export.input_tensors is not None
        assert result.export.input_tensors[0].name == "hidden_state"

    def test_input_names_fallback(self, parent_config: WinMLBuildConfig) -> None:
        """Missing, short, or empty-string input_names fall back to input_{i}."""
        # Case 1: empty input_names → input_0
        sub_info_empty = SubmoduleInfo(
            class_name="Conv2d",
            module_path="encoder.conv",
            input_shapes=[[1, 64, 32, 32]],
            output_shapes=[[1, 128, 16, 16]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
            input_names=[],
        )
        result_empty = _build_submodule_config(sub_info_empty, parent_config)
        assert result_empty.export.input_tensors is not None
        assert result_empty.export.input_tensors[0].name == "input_0"

        # Case 2: input_names shorter than input_shapes → known name then fallback
        sub_info_short = SubmoduleInfo(
            class_name="CrossAttention",
            module_path="decoder.cross_attn",
            input_shapes=[[1, 16, 64], [1, 16, 64]],
            output_shapes=[[1, 16, 64]],
            input_dtypes=["float32", "float32"],
            output_dtypes=["float32"],
            input_names=["hidden_state"],
        )
        result_short = _build_submodule_config(sub_info_short, parent_config)
        assert result_short.export.input_tensors is not None
        assert result_short.export.input_tensors[0].name == "hidden_state"
        assert result_short.export.input_tensors[1].name == "input_1"

        # Case 3: empty-string entry → input_{i}
        sub_info_blank = SubmoduleInfo(
            class_name="Conv2d",
            module_path="encoder.conv",
            input_shapes=[[1, 64, 32, 32]],
            output_shapes=[[1, 128, 16, 16]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
            input_names=[""],
        )
        result_blank = _build_submodule_config(sub_info_blank, parent_config)
        assert result_blank.export.input_tensors is not None
        assert result_blank.export.input_tensors[0].name == "input_0"


# =============================================================================
# TestFindSubmodulesByClass - signature-fallback and no-match paths
# =============================================================================


class TestFindSubmodulesByClass:
    """Tests for _find_submodules_by_class branches."""

    def test_missing_shapes_error_uses_sentence_case(self) -> None:
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        model = nn.Identity()
        with pytest.raises(ValueError, match="No hardcoded shapes allowed"):
            _find_submodules_by_class(model, type(model).__name__, input_shapes=[])

    def test_hook_capture_uses_resolved_model_input_names(self) -> None:
        """Hook capture passes tensors under the resolved model input names."""
        import torch
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        class TargetLayer(nn.Module):
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return value + 1

        class KeywordTolerantWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = TargetLayer()

            def forward(
                self,
                required_input: torch.Tensor | None = None,
                **_kwargs,
            ) -> torch.Tensor:
                if required_input is None:
                    raise ValueError("required_input was not bound")
                return self.layer(required_input)

        results = _find_submodules_by_class(
            KeywordTolerantWrapper(),
            "TargetLayer",
            input_shapes=[(1, 8)],
            input_dtypes=["float32"],
            input_names=["required_input"],
        )

        assert len(results) == 1
        assert results[0].input_names == ["value"]

    @pytest.mark.parametrize("dtype", ["float32", "bool", "bfloat16"])
    def test_torchinfo_uses_resolved_names_for_keyword_only_input(self, dtype: str) -> None:
        """Bind keyword-only inputs by name and preserve their resolved dtype."""
        import torch
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        class TargetLayer(nn.Module):
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return value + 1

        class KeywordOnlyWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = TargetLayer()

            def forward(self, *, required_input: torch.Tensor) -> torch.Tensor:
                return self.layer(required_input)

        results = _find_submodules_by_class(
            KeywordOnlyWrapper(),
            "TargetLayer",
            input_shapes=[(1, 8)],
            input_dtypes=[dtype],
            input_names=["required_input"],
        )

        assert len(results) == 1
        assert results[0].input_names == ["value"]
        assert results[0].input_dtypes == [dtype]

    def test_unnamed_input_uses_positional_torchinfo_binding(self) -> None:
        """A missing tensor name must retain positional model invocation."""
        import torch
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        class TargetLayer(nn.Module):
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return value + 1

        class PositionalOnlyWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = TargetLayer()

            def forward(self, required_input: torch.Tensor, /) -> torch.Tensor:
                return self.layer(required_input)

        results = _find_submodules_by_class(
            PositionalOnlyWrapper(),
            "TargetLayer",
            input_shapes=[(1, 8)],
            input_dtypes=["float32"],
            input_names=[None],
        )

        assert len(results) == 1
        assert results[0].input_names == ["value"]

    def test_signature_fallback_when_hook_data_empty(self) -> None:
        """Empty hook_data triggers inspect.signature fallback for input_names."""
        import torch
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        class SignatureFallbackSubmodule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(8, 16)

            def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
                return self.linear(hidden_state)

        class SignatureFallbackWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = SignatureFallbackSubmodule()

            def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
                return self.layer(hidden_state)

        model = SignatureFallbackWrapper()

        # Force the fallback path by short-circuiting hook capture.
        with patch(
            "winml.modelkit.inspect.module_io_capture.capture_module_io",
            return_value={},
        ):
            results = _find_submodules_by_class(
                model,
                "SignatureFallbackSubmodule",
                input_shapes=[(1, 8)],
                input_dtypes=["float32"],
            )

        assert len(results) == 1
        assert results[0].input_names == ["hidden_state"]

    def test_no_match_raises_with_available_classes(self) -> None:
        """Wrong class name raises SubmoduleClassNotFoundError listing real classes."""
        import torch
        from torch import nn

        from winml.modelkit.config.build import _find_submodules_by_class

        class Inner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(8, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

        class Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = Inner()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x)

        model = Wrapper()

        with pytest.raises(SubmoduleClassNotFoundError) as exc_info:
            _find_submodules_by_class(
                model,
                "ResNetStage",  # doesn't exist in this model
                input_shapes=[(1, 8)],
                input_dtypes=["float32"],
            )

        err = exc_info.value
        assert err.class_name == "ResNetStage"
        # The real submodule classes must be reported, sorted.
        assert "Inner" in err.available_classes
        assert "Linear" in err.available_classes
        assert err.available_classes == sorted(err.available_classes)


# =============================================================================
# TestConfigCliOverride - CLI tests for --config flag
# =============================================================================


class TestConfigCliOverride:
    """Tests for the --config CLI override option."""

    def test_config_cli_with_override_file(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """--config flag loads JSON and passes as override to generate_build_config."""
        # Create override JSON file
        override_data = {"export": {"opset_version": 18, "batch_size": 4}}
        override_file = tmp_path / "override.json"
        override_file.write_text(json.dumps(override_data))

        # Write output to file to avoid stdout/stderr mixing
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", "bert-base-uncased", "-c", str(override_file), "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        assert output_data["export"]["opset_version"] == 18
        assert output_data["export"]["batch_size"] == 4

    def test_config_cli_without_override(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Without --config flag, generate_build_config uses defaults."""
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", "bert-base-uncased", "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        # Default opset_version from WinMLExportConfig is 17
        assert output_data["export"]["opset_version"] == 17

    def test_config_cli_nonexistent_file_fails(self) -> None:
        """--config with nonexistent file fails with click error."""
        runner = CliRunner()
        result = runner.invoke(
            config_command,
            ["-m", "bert-base-uncased", "-c", "/nonexistent/path/override.json"],
        )

        assert result.exit_code != 0


# =============================================================================
# TestModelTypeOverride - Tests for model_type parameter
# =============================================================================


class TestModelTypeOverride:
    """Tests for generate_build_config with model_type override."""

    def test_model_type_with_task(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """model_type + task: overrides hf_config.model_type, uses given task."""
        gpt2_loader_config = WinMLLoaderConfig(
            task="text-generation",
            model_class="GPT2LMHeadModel",
            model_type="gpt2",
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(gpt2_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_gen_export,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            result = generate_build_config(
                "some-model",
                model_type="gpt2",
                task="text-generation",
            )

        assert isinstance(result, WinMLBuildConfig)
        # model_type should be passed to resolve_loader_config
        mock_resolve.assert_called_once()
        assert mock_resolve.call_args.kwargs["model_type"] == "gpt2"
        # _resolve_export_config_from_specs receives model_type from loader_config
        mock_gen_export.assert_called_once()
        assert mock_gen_export.call_args.kwargs["model_type"] == "gpt2"

    def test_model_type_without_task_auto_detects(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """model_type only: resolve_loader_config handles auto-detection."""
        # resolve_loader_config handles auto-detection internally now
        auto_loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="BertModel",
            model_type="bert",
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(auto_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            result = generate_build_config("some-model", model_type="bert")

        assert isinstance(result, WinMLBuildConfig)
        # resolve_loader_config should be called with model_type but no task
        mock_resolve.assert_called_once()
        assert mock_resolve.call_args.kwargs["model_type"] == "bert"
        assert mock_resolve.call_args.kwargs["task"] is None

    def test_model_type_no_supported_tasks_raises(
        self,
        mock_hf_config: MagicMock,
    ) -> None:
        """model_type with no supported tasks raises ValueError."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                side_effect=ValueError("No supported tasks found"),
            ),
            pytest.raises(ValueError, match="No supported tasks found"),
        ):
            generate_build_config("some-model", model_type="nonexistent_type")

    def test_model_type_standalone_no_model_id(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """model_type without model_id: resolve_loader_config handles default config."""
        standalone_loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="BertModel",
            model_type="bert",
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    standalone_loader_config,
                    mock_hf_config,
                    mock_model_class,
                    MagicMock(),
                ),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            result = generate_build_config(model_type="bert")

        assert isinstance(result, WinMLBuildConfig)
        # resolve_loader_config should be called with model_id=None and model_type="bert"
        mock_resolve.assert_called_once()
        assert mock_resolve.call_args[0][0] is None  # model_id positional arg
        assert mock_resolve.call_args.kwargs["model_type"] == "bert"

    def test_neither_model_id_nor_model_type_raises(self) -> None:
        """Neither model_id nor model_type raises ValueError."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                side_effect=ValueError("Either model_id or model_type"),
            ),
            pytest.raises(ValueError, match="Either model_id or model_type"),
        ):
            generate_build_config()

    def test_model_type_none_uses_hf_config(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """model_type=None (default) uses hf_config.model_type as before."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_gen_export,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            generate_build_config("bert-base-uncased")

        # _resolve_export_config_from_specs receives model_type from loader_config
        mock_gen_export.assert_called_once()
        assert mock_gen_export.call_args.kwargs["model_type"] == "bert"


class TestModelTypeCliOverride:
    """Tests for --model-type CLI option."""

    def test_model_type_cli_with_task(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """--model-type + --task both passed through to generate_build_config."""
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                [
                    "-m",
                    "some-model",
                    "--model-type",
                    "bert",
                    "--task",
                    "fill-mask",
                    "-o",
                    str(output_file),
                ],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        assert output_data["export"]["opset_version"] == 17

    def test_model_type_cli_auto_task(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """--model-type without --task auto-detects task from resolve_loader_config."""
        output_file = tmp_path / "result.json"
        model_dir = tmp_path / "some-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "bert"}')

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", str(model_dir), "--model-type", "bert", "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        assert "export" in output_data

    def test_model_type_cli_standalone_no_model_id(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """--model-type without -m works (resolve_loader_config handles it)."""
        output_file = tmp_path / "result.json"

        standalone_loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="BertModel",
            model_type="bert",
        )

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    standalone_loader_config,
                    mock_hf_config,
                    mock_model_class,
                    MagicMock(),
                ),
            ) as mock_resolve,
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["--model-type", "bert", "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        mock_resolve.assert_called_once()
        output_data = json.loads(output_file.read_text())
        assert "export" in output_data

    def test_cli_neither_model_nor_model_type_fails(self) -> None:
        """Without both -m and --model-type, CLI exits with error."""
        runner = CliRunner()
        result = runner.invoke(config_command, ["--task", "fill-mask"])

        assert result.exit_code == 2
        assert "at least one" in result.output.lower()


# =============================================================================
# TestEdgeCases - Missing edge case tests (T1-T6)
# =============================================================================


class TestEdgeCases:
    """Edge case tests identified during code review."""

    def test_config_cli_malformed_json_fails(self, tmp_path) -> None:
        """T1: --config with malformed JSON shows helpful error."""
        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"export": {invalid json')

        runner = CliRunner()
        result = runner.invoke(
            config_command,
            ["--model-type", "bert", "-c", str(bad_json)],
        )

        assert result.exit_code == 2
        assert "Invalid JSON" in result.output

    def test_config_cli_empty_file_fails(self, tmp_path) -> None:
        """T6: --config with empty file shows helpful error."""
        empty_file = tmp_path / "empty.json"
        empty_file.write_text("")

        runner = CliRunner()
        result = runner.invoke(
            config_command,
            ["--model-type", "bert", "-c", str(empty_file)],
        )

        assert result.exit_code == 2
        assert "empty" in result.output.lower()

    def test_config_cli_non_dict_json_fails(self, tmp_path) -> None:
        """T1b: --config with non-dict JSON (array) shows helpful error."""
        array_json = tmp_path / "array.json"
        array_json.write_text("[1, 2, 3]")

        runner = CliRunner()
        result = runner.invoke(
            config_command,
            ["--model-type", "bert", "-c", str(array_json)],
        )

        assert result.exit_code == 2
        assert "JSON object" in result.output

    def test_invalid_model_type_fails_gracefully(self) -> None:
        """T2: Invalid model_type gives helpful ValueError, not KeyError."""
        with pytest.raises(ValueError, match="Unknown model_type"):
            generate_build_config(model_type="invalid_model_type_xyz_123")

    def test_config_and_model_type_combined(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """T3: --config + --model-type combined works correctly."""
        standalone_loader_config = WinMLLoaderConfig(
            task="feature-extraction",
            model_class="BertModel",
            model_type="bert",
        )

        override_data = {"export": {"opset_version": 18}}
        override_file = tmp_path / "override.json"
        override_file.write_text(json.dumps(override_data))
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    standalone_loader_config,
                    mock_hf_config,
                    mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                [
                    "--model-type",
                    "bert",
                    "-c",
                    str(override_file),
                    "-o",
                    str(output_file),
                ],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        assert output_data["export"]["opset_version"] == 18

    def test_empty_override_json_is_noop(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Empty {} override behaves like no override."""
        empty_override = tmp_path / "empty.json"
        empty_override.write_text("{}")
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", "bert-base-uncased", "-c", str(empty_override), "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        # Default opset preserved
        assert output_data["export"]["opset_version"] == 17


# =============================================================================
# TestShapeConfig - Tests for shape_config / --shape-config
# =============================================================================


class TestShapeConfig:
    """Tests for shape_config parameter and --shape-config CLI flag."""

    def test_shape_config_passed_as_shape_kwargs(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """shape_config dict is unpacked as **shape_kwargs to _resolve_export_config_from_specs."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_gen_export,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            generate_build_config(
                "bert-base-uncased",
                shape_config={"sequence_length": 128},
            )

        mock_gen_export.assert_called_once()
        call_kwargs = mock_gen_export.call_args
        assert call_kwargs.kwargs.get("sequence_length") == 128

    def test_shape_config_none_no_extra_kwargs(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """shape_config=None passes no extra shape_kwargs."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_gen_export,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            generate_build_config("bert-base-uncased", shape_config=None)

        mock_gen_export.assert_called_once()
        # Should NOT have image_size or sequence_length in kwargs
        call_kwargs = mock_gen_export.call_args.kwargs
        assert "image_size" not in call_kwargs
        assert "sequence_length" not in call_kwargs

    def test_resnet_shape_config_height_width(self) -> None:
        """Real test: resnet with height/width=128 produces (1,3,128,128) shapes."""
        from transformers import ResNetConfig

        from winml.modelkit.export import resolve_io_specs

        hf_config = ResNetConfig(
            num_channels=3,
            hidden_sizes=[64, 128],
            depths=[1, 1],
            layer_type="basic",
        )

        specs = resolve_io_specs(
            model_type="resnet",
            task="image-classification",
            hf_config=hf_config,
            height=128,
            width=128,
        )

        assert "input_shapes" in specs
        pixel_shape = specs["input_shapes"][0]
        assert pixel_shape == (1, 3, 128, 128), f"Expected (1,3,128,128), got {pixel_shape}"

    def test_resnet_default_vs_shape_config(self) -> None:
        """Real test: resnet without shape_config gets default, with gets 128."""
        from transformers import ResNetConfig

        from winml.modelkit.export import resolve_io_specs

        hf_config = ResNetConfig(
            num_channels=3,
            hidden_sizes=[64, 128],
            depths=[1, 1],
            layer_type="basic",
        )

        # Without shape_config -- Optimum default (64x64 for ResNet without preprocessor)
        specs_default = resolve_io_specs(
            model_type="resnet",
            task="image-classification",
            hf_config=hf_config,
        )

        # With shape_config -- explicit 128x128 via height/width kwargs
        specs_override = resolve_io_specs(
            model_type="resnet",
            task="image-classification",
            hf_config=hf_config,
            height=128,
            width=128,
        )

        default_h = specs_default["input_shapes"][0][2]
        override_h = specs_override["input_shapes"][0][2]

        assert override_h == 128
        assert default_h != 128, f"Default height {default_h} should differ from override 128"


class TestShapeConfigCli:
    """CLI tests for --shape-config flag."""

    def test_shape_config_cli_resnet(self, tmp_path) -> None:
        """E2E: --model-type resnet --shape-config with height/width=128."""
        shape_file = tmp_path / "shapes.json"
        shape_file.write_text('{"height": 128, "width": 128}')
        output_file = tmp_path / "result.json"

        runner = CliRunner()
        result = runner.invoke(
            config_command,
            [
                "--model-type",
                "resnet",
                "--task",
                "image-classification",
                "--shape-config",
                str(shape_file),
                "-o",
                str(output_file),
            ],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        # Check pixel_values shape has 128x128
        input_tensors = output_data["export"]["input_tensors"]
        pixel_values = next(t for t in input_tensors if t["name"] == "pixel_values")
        assert pixel_values["shape"] == [1, 3, 128, 128]

    def test_shape_config_cli_with_config_combined(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """--config + --shape-config can be used together."""
        config_file = tmp_path / "config.json"
        config_file.write_text('{"export": {"opset_version": 18}}')

        shape_file = tmp_path / "shapes.json"
        shape_file.write_text('{"sequence_length": 64}')

        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ) as mock_gen_export,
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                [
                    "-m",
                    "bert-base-uncased",
                    "-c",
                    str(config_file),
                    "--shape-config",
                    str(shape_file),
                    "-o",
                    str(output_file),
                ],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        # shape_config passed as shape_kwargs to _resolve_export_config_from_specs
        mock_gen_export.assert_called_once()
        assert mock_gen_export.call_args.kwargs.get("sequence_length") == 64
        # config override also applied (opset_version=18)
        output_data = json.loads(output_file.read_text())
        assert output_data["export"]["opset_version"] == 18

    def test_shape_config_cli_malformed_json(self, tmp_path) -> None:
        """--shape-config with malformed JSON shows helpful error."""
        bad_file = tmp_path / "bad_shapes.json"
        bad_file.write_text("{invalid json")

        runner = CliRunner()
        result = runner.invoke(
            config_command,
            ["--model-type", "bert", "--shape-config", str(bad_file)],
        )

        assert result.exit_code == 2
        assert "Invalid JSON" in result.output


# =============================================================================
# TestValidate - Tests for WinMLBuildConfig.validate()
# =============================================================================


class TestValidate:
    """Tests for WinMLBuildConfig.validate() method."""

    def test_valid_config_passes(self) -> None:
        """A fully populated config passes validation without error."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="image-classification"),
            export=WinMLExportConfig(),
            optim=WinMLOptimizationConfig(),
            quant=WinMLQuantizationConfig(
                task="image-classification",
                model_id="microsoft/resnet-50",
            ),
            compile=WinMLCompileConfig(
                ep_config=EPConfig(provider="qnn"),
            ),
        )
        # Should not raise
        config.validate()

    def test_valid_config_no_quant_no_compile(self) -> None:
        """Config with quant=None and compile=None passes if required fields set."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="fill-mask"),
            export=WinMLExportConfig(),
            optim=WinMLOptimizationConfig(),
            quant=None,
            compile=None,
        )
        # Should not raise
        config.validate()

    def test_missing_task_raises(self) -> None:
        """Missing loader.task raises ValueError for HF builds."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=None),
            export=WinMLExportConfig(),  # HF build (export present)
            optim=WinMLOptimizationConfig(),
            quant=None,
            compile=None,
        )
        with pytest.raises(ValueError, match=r"loader\.task is required"):
            config.validate()

    def test_empty_task_raises(self) -> None:
        """Empty string loader.task raises ValueError for HF builds."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=""),
            export=WinMLExportConfig(),  # HF build (export present)
            optim=WinMLOptimizationConfig(),
            quant=None,
            compile=None,
        )
        with pytest.raises(ValueError, match=r"loader\.task is required"):
            config.validate()

    def test_valid_onnx_build_no_loader_task(self) -> None:
        """ONNX build (export=None) passes validation without loader.task."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=None),
            export=None,  # ONNX build
            optim=WinMLOptimizationConfig(),
            quant=None,
            compile=None,
        )
        config.validate()  # Should not raise

    def test_valid_onnx_build_with_quant_no_task(self) -> None:
        """ONNX build with quant doesn't require quant.task or quant.model_id."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=None),
            export=None,  # ONNX build
            optim=WinMLOptimizationConfig(),
            quant=WinMLQuantizationConfig(task=None, model_id=None),
            compile=None,
        )
        config.validate()  # Should not raise

    def test_missing_optim_raises(self) -> None:
        """optim=None raises ValueError."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="fill-mask"),
            export=WinMLExportConfig(),
            optim=None,
            quant=None,
            compile=None,
        )
        with pytest.raises(ValueError, match="optim config is required"):
            config.validate()

    def test_quant_missing_task_raises(self) -> None:
        """quant enabled but task=None raises ValueError for HF builds."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="fill-mask"),
            export=WinMLExportConfig(),  # HF build
            optim=WinMLOptimizationConfig(),
            quant=WinMLQuantizationConfig(task=None, model_id="test-model"),
            compile=None,
        )
        with pytest.raises(ValueError, match=r"quant\.task is required"):
            config.validate()

    def test_quant_missing_model_id_raises(self) -> None:
        """quant enabled but model_id=None raises ValueError for HF builds."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="fill-mask"),
            export=WinMLExportConfig(),  # HF build
            optim=WinMLOptimizationConfig(),
            quant=WinMLQuantizationConfig(task="fill-mask", model_id=None),
            compile=None,
        )
        with pytest.raises(ValueError, match=r"quant\.model_id is required"):
            config.validate()

    def test_compile_missing_provider_raises(self) -> None:
        """compile enabled but ep_config.provider empty raises ValueError."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task="fill-mask"),
            export=WinMLExportConfig(),
            optim=WinMLOptimizationConfig(),
            quant=None,
            compile=WinMLCompileConfig(
                ep_config=EPConfig(provider=""),
            ),
        )
        with pytest.raises(ValueError, match=r"compile\.ep_config\.provider is required"):
            config.validate()

    def test_multiple_errors_collected_hf_build(self) -> None:
        """Multiple validation failures are all reported in a single ValueError (HF build)."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=None),
            export=WinMLExportConfig(),  # HF build (export present)
            optim=None,
            quant=WinMLQuantizationConfig(task=None, model_id=None),
            compile=WinMLCompileConfig(ep_config=EPConfig(provider="")),
        )
        with pytest.raises(ValueError, match="Invalid WinMLBuildConfig") as exc_info:
            config.validate()

        error_msg = str(exc_info.value)
        assert "loader.task is required for full model builds" in error_msg
        assert "optim config is required" in error_msg
        assert "quant.task is required when quant is enabled for HF builds" in error_msg
        assert "quant.model_id is required when quant is enabled for HF builds" in error_msg
        assert "compile.ep_config.provider is required" in error_msg

    def test_multiple_errors_collected_onnx_build(self) -> None:
        """ONNX build collects only applicable errors (optim, compile provider)."""
        config = WinMLBuildConfig(
            loader=WinMLLoaderConfig(task=None),
            export=None,  # ONNX build
            optim=None,
            quant=WinMLQuantizationConfig(task=None, model_id=None),
            compile=WinMLCompileConfig(ep_config=EPConfig(provider="")),
        )
        with pytest.raises(ValueError, match="Invalid WinMLBuildConfig") as exc_info:
            config.validate()

        error_msg = str(exc_info.value)
        # ONNX build: loader.task NOT required, quant.task/model_id NOT required
        assert "loader.task" not in error_msg
        assert "quant.task" not in error_msg
        assert "quant.model_id" not in error_msg
        # These still apply
        assert "optim config is required" in error_msg
        assert "compile.ep_config.provider is required" in error_msg


class TestQuantModelId:
    """Tests for the quant model_id field (renamed from model_name)."""

    def test_to_dict_emits_model_id_key(self) -> None:
        """to_dict() serializes the HF model id under the 'model_id' key."""
        config = WinMLQuantizationConfig(model_id="microsoft/resnet-50")
        data = config.to_dict()
        assert data["model_id"] == "microsoft/resnet-50"
        assert "model_name" not in data

    def test_from_dict_reads_model_id(self) -> None:
        """from_dict() reads the canonical 'model_id' key."""
        config = WinMLQuantizationConfig.from_dict({"model_id": "microsoft/resnet-50"})
        assert config.model_id == "microsoft/resnet-50"


# =============================================================================
# TestInt16QuantTypes - Tests for int16/uint16 quantization type support
# =============================================================================


class TestInt16QuantTypes:
    """Tests for int16/uint16 activation and weight data type support."""

    def test_config_accepts_int16_activation(self) -> None:
        """WinMLQuantizationConfig accepts activation_type='int16'."""
        config = WinMLQuantizationConfig(activation_type="int16")
        assert config.activation_type == "int16"

    def test_config_accepts_uint16_activation(self) -> None:
        """WinMLQuantizationConfig accepts activation_type='uint16'."""
        config = WinMLQuantizationConfig(activation_type="uint16")
        assert config.activation_type == "uint16"

    def test_config_accepts_int16_weight(self) -> None:
        """WinMLQuantizationConfig accepts weight_type='int16'."""
        config = WinMLQuantizationConfig(weight_type="int16")
        assert config.weight_type == "int16"

    def test_config_accepts_uint16_weight(self) -> None:
        """WinMLQuantizationConfig accepts weight_type='uint16'."""
        config = WinMLQuantizationConfig(weight_type="uint16")
        assert config.weight_type == "uint16"

    def test_to_dict_round_trip_int16(self) -> None:
        """Create config with int16 types, to_dict(), from_dict() preserves values."""
        original = WinMLQuantizationConfig(
            weight_type="int16",
            activation_type="uint16",
        )
        data = original.to_dict()
        restored = WinMLQuantizationConfig.from_dict(data)

        assert restored.weight_type == "int16"
        assert restored.activation_type == "uint16"

    def test_default_unchanged(self) -> None:
        """Default weight_type and activation_type are still 'uint8'."""
        config = WinMLQuantizationConfig()
        assert config.weight_type == "uint8"
        assert config.activation_type == "uint8"


# =============================================================================
# TestDevicePrecisionIntegration - device/precision in generate_build_config()
# =============================================================================


class TestDevicePrecisionIntegration:
    """Test generate_build_config() with --device/--precision params.

    All tests mock resolve_device, resolve_loader_config, and
    _resolve_export_config_from_specs for fast execution (no network, no hardware).
    """

    @pytest.fixture(autouse=True)
    def _mock_deps(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Set up common mocks for loader, export, and device resolution."""
        self._mock_hf_config = mock_hf_config
        self._mock_model_class = mock_model_class
        self._mock_loader_config = mock_loader_config
        self._mock_export_config = mock_export_config

    @pytest.mark.parametrize(
        "device,precision,expect_quant,expect_weight,expect_act,expect_compile_provider",
        [
            ("npu", "auto", True, "uint8", "uint16", "qnn"),
            ("npu", "fp16", False, None, None, "qnn"),
            ("npu", "int8", True, "uint8", "uint8", "qnn"),
            # After the built-ins-as-fallback catalog reorder: gpu/cpu deduce
            # to first-plugin (openvino) rather than the DML/CPU built-in.
            ("gpu", "auto", False, None, None, "openvino"),
            ("gpu", "int8", True, "uint8", "uint8", "openvino"),
            ("gpu", "fp16", False, None, None, "openvino"),
            ("cpu", "auto", False, None, None, "openvino"),
            ("cpu", "int8", True, "uint8", "uint8", "openvino"),
            ("cpu", "int16", True, "int16", "uint16", "openvino"),
            ("cpu", "fp16", False, None, None, "openvino"),
            # auto device + explicit precision → picks NPU (mock returns npu first)
            ("auto", "fp16", False, None, None, "qnn"),
            ("auto", "int8", True, "uint8", "uint8", "qnn"),
            ("auto", "int16", True, "int16", "uint16", "qnn"),
        ],
    )
    def test_config_gen_device_precision(
        self,
        device: str,
        precision: str,
        expect_quant: bool,
        expect_weight: str | None,
        expect_act: str | None,
        expect_compile_provider: str | None,
    ) -> None:
        """generate_build_config applies precision policy to quant + compile."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    self._mock_loader_config,
                    self._mock_hf_config,
                    self._mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=self._mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu" if device == "auto" else device,
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            result = generate_build_config(
                "bert-base-uncased",
                device=device,
                precision=precision,
            )

        # Verify quant config
        if expect_quant:
            assert result.quant is not None, (
                f"Expected quant config for device={device}, precision={precision}"
            )
            assert result.quant.weight_type == expect_weight
            assert result.quant.activation_type == expect_act
        else:
            # fp16 precision is not "no quant" — it's the fp16-conversion
            # quant mode. Accept either None (no quant stage at all) or a
            # fp16-mode quant config (no QDQ weight/activation types).
            assert result.quant is None or result.quant.mode == "fp16", (
                f"Expected no quant (or fp16 conversion) for device={device}, precision={precision}"
            )

        # Verify compile config
        if expect_compile_provider is not None:
            assert result.compile is not None
            assert result.compile.ep_config.provider == expect_compile_provider
            # TODO(#241): assert qdq_config alignment with quant policy
            # Currently for_qnn() creates qdq_config even for fp16.
            # Issue #241 will pass quantize= to for_provider().
        else:
            assert result.compile is None

    def test_auto_auto_is_noop(self) -> None:
        """device='auto' + precision='auto' leaves quant/compile at defaults."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    self._mock_loader_config,
                    self._mock_hf_config,
                    self._mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=self._mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            result = generate_build_config(
                "bert-base-uncased",
                device="auto",
                precision="auto",
            )

        # Both auto: quant and compile should be at dataclass defaults
        # (not None -- they come from _assemble_config defaults)
        assert result.quant is not None, "auto+auto should preserve default quant"
        assert result.compile is not None, "auto+auto should preserve default compile"
        # Default quant: NPU auto-precision is w8a16 (uint8 weights, uint16 activations)
        assert result.quant.weight_type == "uint8"
        assert result.quant.activation_type == "uint16"
        # Default compile provider is "qnn" (from WinMLCompileConfig -> EPConfig)
        assert result.compile.ep_config.provider == "qnn"

    def test_auto_auto_still_calls_resolve_device(self) -> None:
        """device='auto' + precision='auto' DOES call resolve_device (#412).

        Previously this was skipped, causing EPConfig to default to 'qnn'
        on machines without an NPU. Now we always detect hardware.
        """
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    self._mock_loader_config,
                    self._mock_hf_config,
                    self._mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=self._mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ) as mock_rd,
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            generate_build_config(
                "bert-base-uncased",
                device="auto",
                precision="auto",
            )

        mock_rd.assert_called_once_with()

    def test_auto_cpu_target_does_not_reselect_unusable_plugin(self) -> None:
        from winml.modelkit.ep_path import EPCatalog
        from winml.modelkit.session import WinMLEPRegistrationFailed, WinMLEPRegistry

        def _probe(target):
            if target.ep == "OpenVINOExecutionProvider":
                raise WinMLEPRegistrationFailed("OpenVINO DLL dependencies are unavailable")
            return object()

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    self._mock_loader_config,
                    self._mock_hf_config,
                    self._mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=self._mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
            patch.object(
                WinMLEPRegistry,
                "available_eps",
                return_value=frozenset(
                    {
                        "OpenVINOExecutionProvider",
                        "CPUExecutionProvider",
                    }
                ),
            ),
            patch.object(WinMLEPRegistry, "auto_device", side_effect=_probe),
            patch.object(EPCatalog, "is_compatible", return_value=True),
        ):
            result = generate_build_config(
                "bert-base-uncased",
                device="auto",
                precision="auto",
            )

        assert result.compile is None

    def test_explicit_precision_triggers_resolve_device(self) -> None:
        """device='auto' + precision='int8' DOES call resolve_device."""
        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(
                    self._mock_loader_config,
                    self._mock_hf_config,
                    self._mock_model_class,
                    MagicMock(),
                ),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=self._mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ) as mock_rd,
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            generate_build_config(
                "bert-base-uncased",
                device="auto",
                precision="int8",
            )

        mock_rd.assert_called_once()


# =============================================================================
# TestDevicePrecisionCli - CLI tests for --device/--precision on winml config
# =============================================================================


class TestDevicePrecisionCli:
    """CLI tests for --device and --precision flags on config command.

    All tests mock resolve_device, resolve_loader_config, and
    _resolve_export_config_from_specs for fast execution (no network, no hardware).
    """

    @pytest.fixture(autouse=True)
    def _mock_deps(
        self,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """Set up common mocks."""
        self._patches = {
            "loader": patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            "export": patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            "registry": patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
            "auto_detect": patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            "available": patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        }

    def _invoke(self, tmp_path, extra_args: list[str] | None = None):
        """Helper: invoke winml config with standard mocks."""
        output_file = tmp_path / "result.json"
        args = ["-m", "bert-base-uncased", "-o", str(output_file)]
        if extra_args:
            args.extend(extra_args)

        with (
            self._patches["loader"],
            self._patches["export"],
            self._patches["registry"],
            self._patches["auto_detect"],
            self._patches["available"],
        ):
            runner = CliRunner()
            result = runner.invoke(config_command, args)

        return result, output_file

    def test_device_npu_produces_qnn(self, tmp_path) -> None:
        """An NPU without a registered EP emits no compile stage."""
        result, output_file = self._invoke(tmp_path, ["--device", "npu"])

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        data = json.loads(output_file.read_text())
        assert data["compile"] is None
        assert data["quant"] is not None
        assert data["quant"]["weight_type"] == "uint8"
        assert data["quant"]["activation_type"] == "uint16"

    @pytest.mark.parametrize("precision", ["int4", "w4a32", pytest.param(None, id="saved-rtn")])
    def test_module_rtn_summary_matches_saved_precision(self, tmp_path, precision) -> None:
        from winml.modelkit.config import extract_weight_bits

        submodule = SubmoduleInfo(
            class_name="Layer",
            module_path="layer",
            input_shapes=[[1, 8]],
            output_shapes=[[1, 8]],
            input_dtypes=["float32"],
            output_dtypes=["float32"],
        )
        args = ["--module", submodule.class_name]
        if precision is None:
            override = WinMLQuantizationConfig(mode="rtn", rtn_bits=8)
            path = tmp_path / "override.json"
            path.write_text(json.dumps({"quant": override.to_dict()}), encoding="utf-8")
            args.extend(["--config", str(path)])
            expected_bits = override.rtn_bits
        else:
            args.extend(["--precision", precision])
            expected_bits = extract_weight_bits(precision)
        with (
            patch(
                "winml.modelkit.commands.config._resolve_composite_model_components",
                return_value=None,
            ),
            patch(
                "winml.modelkit.config.build._find_submodules_by_class", return_value=[submodule]
            ),
        ):
            result, output = self._invoke(tmp_path, args)

        assert result.exit_code == 0, result.output
        [saved] = json.loads(output.read_text(encoding="utf-8"))
        quant = saved["quant"]
        assert quant["mode"] == "rtn"
        assert quant["rtn_bits"] == expected_bits
        summary = next(line for line in result.output.splitlines() if "Quant:" in line)
        assert quant["mode"].upper() in summary
        assert f"weight-only {quant['rtn_bits']}-bit" in summary
        assert "(weight/activation)" not in summary

    def test_device_gpu_precision_fp16(self, tmp_path) -> None:
        """--device gpu --precision fp16 keeps the FP16 conversion policy."""
        self._patches["auto_detect"] = patch(
            "winml.modelkit.session.auto_detect_device",
            return_value="gpu",
        )
        self._patches["available"] = patch(
            "winml.modelkit.sysinfo.hardware.get_available_devices",
            return_value=["gpu", "cpu"],
        )
        result, output_file = self._invoke(
            tmp_path,
            ["--device", "gpu", "--precision", "fp16"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        data = json.loads(output_file.read_text())
        assert data["quant"]["mode"] == "fp16"
        assert data["compile"] is None

    def test_device_cpu_precision_fp32(self, tmp_path) -> None:
        """--device cpu --precision fp32 emits no compiler without a registered EP."""
        self._patches["auto_detect"] = patch(
            "winml.modelkit.session.auto_detect_device",
            return_value="cpu",
        )
        self._patches["available"] = patch(
            "winml.modelkit.sysinfo.hardware.get_available_devices",
            return_value=["cpu"],
        )
        result, output_file = self._invoke(
            tmp_path,
            ["--device", "cpu", "--precision", "fp32"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        data = json.loads(output_file.read_text())
        assert data["quant"] is None
        assert data["compile"] is None

    def test_default_no_flags_preserves_defaults(self, tmp_path) -> None:
        """No --device/--precision flags preserves default config."""
        result, output_file = self._invoke(tmp_path)

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        data = json.loads(output_file.read_text())
        # Default precision retains quantization, but no unavailable compiler.
        assert data["quant"] is not None
        assert data["compile"] is None

    def test_auto_precision_int8_triggers_detection(self, tmp_path) -> None:
        """--device auto --precision int8 → triggers device detection."""
        result, output_file = self._invoke(
            tmp_path,
            ["--device", "auto", "--precision", "int8"],
        )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        data = json.loads(output_file.read_text())
        assert data["compile"] is None
        assert data["quant"] is not None


# =============================================================================
# TestConfigOnnxAutoDetect - ONNX file auto-detection in config command
# =============================================================================


class TestConfigOnnxAutoDetect:
    """Test ONNX file auto-detection in winml config command."""

    def test_config_auto_detect_onnx(self, tmp_path) -> None:
        """When -m points to an existing .onnx file, generates config with export=None."""
        # Create a fake .onnx file
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake-onnx-data")
        output_file = tmp_path / "result.json"

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", str(onnx_file), "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        # ONNX build: export should be None
        assert output_data["export"] is None
        # optim should be present (default)
        assert output_data["optim"] is not None

    def test_config_onnx_with_device_precision(self, tmp_path) -> None:
        """ONNX config with --device npu applies quant/compile policy."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake-onnx-data")
        output_file = tmp_path / "result.json"

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", str(onnx_file), "--device", "npu", "-o", str(output_file)],
            )

        assert result.exit_code == 0, f"CLI failed: {result.output}"
        output_data = json.loads(output_file.read_text())
        assert output_data["export"] is None
        assert output_data["quant"] is not None
        assert output_data["compile"] is None

    @staticmethod
    def _run_sparse_onnx(
        tmp_path, override, *, target=None, compiled=False, quantized=False, via_cli=True
    ):
        onnx_file = tmp_path / "model.onnx"
        onnx_file.touch()
        if target is None:
            target = {"device": "npu", "ep": "qnn", "precision": "w8a16"}
        quant, compile_config = resolve_quant_compile_config(**target)
        if not via_cli:
            with (
                patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
                patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            ):
                generated = generate_onnx_build_config(onnx_file, override=override, **target)
            return generated.to_dict(), quant, compile_config

        override_file = tmp_path / "override.json"
        override_file.write_text(json.dumps(override), encoding="utf-8")
        output_file = tmp_path / "result.json"
        args = ["-m", str(onnx_file), "-c", str(override_file), "-o", str(output_file), "--compile"]
        for key, value in target.items():
            args.extend([f"--{key}", value])
        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=compiled),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=quantized),
        ):
            result = CliRunner().invoke(config_command, args)

        assert result.exit_code == 0, result.output
        data = json.loads(output_file.read_text(encoding="utf-8"))
        assert data["export"] is None
        return data, quant, compile_config

    @pytest.mark.parametrize(
        "override",
        [
            {"optim": {"gelu_fusion": True}},
            {"quant": {"samples": 3}},
            {"compile": {"embed_context": True}},
            {"quant": None},
            {"compile": None},
        ],
    )
    def test_sparse_onnx_override_keeps_explicit_target_settings(self, tmp_path, override) -> None:
        data, quant, compile_config = self._run_sparse_onnx(tmp_path, override)
        assert data["optim"] == override.get("optim", {})
        for stage, resolved in (("quant", quant), ("compile", compile_config)):
            patch_data = override.get(stage, {})
            expected = None if patch_data is None else resolved.to_dict() | patch_data
            assert data[stage] == expected

    @pytest.mark.parametrize("precision", ["w8a16", "int4", "fp16", "fp32"])
    def test_sparse_onnx_explicit_precision_preserves_other_settings(self, tmp_path, precision):
        override = {
            "quant": {
                "mode": "dynamic",
                "weight_type": "int16",
                "activation_type": "uint8",
                "rtn_bits": 8,
                "samples": 3,
            },
            "compile": {"execution_provider": "openvino", "device": "gpu"},
        }
        with patch(
            "winml.modelkit.config.build._resolve_policy_target",
            return_value=("npu", "QNNExecutionProvider"),
        ):
            data, quant, _ = self._run_sparse_onnx(
                tmp_path, override, target={"precision": precision}
            )
        assert data["quant"] == (quant.to_dict() | {"samples": 3} if quant else None)
        assert data["compile"]["execution_provider"] == override["compile"]["execution_provider"]
        assert data["compile"]["device"] == override["compile"]["device"]

    @pytest.mark.parametrize("precision", [None, "auto"])
    def test_sparse_onnx_policy_distinguishes_omitted_and_auto_precision(self, tmp_path, precision):
        target = {"device": "npu", "ep": "qnn"}
        if precision is not None:
            target["precision"] = precision
        override = {"quant": {"mode": "fp16", "samples": 3}}
        data, quant, _ = self._run_sparse_onnx(tmp_path, override, target=target)
        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            model = tmp_path / "model.onnx"
            policy = generate_onnx_build_config(
                model, override=override, policy_overrides_config=True, **target
            )
            direct = generate_onnx_build_config(model, override=override, **target)
        assert data["quant"] == policy.to_dict()["quant"]
        assert direct.quant.mode == override["quant"]["mode"]
        expected = direct.quant if precision is None else quant
        assert data["quant"] == expected.to_dict() | {"samples": 3}

    @pytest.mark.parametrize("target", [{"ep": "qnn"}, {"device": "npu"}])
    def test_sparse_onnx_explicit_target_preserves_json_precision(self, tmp_path, target):
        override = {
            "quant": {"mode": "fp16", "samples": 3},
            "compile": {"ep_device": {"ep": "openvino", "device": "gpu"}, "embed_context": True},
        }
        with (
            patch("winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["npu"]),
            patch("winml.modelkit.config.precision.default_ep_for_device", return_value="qnn"),
        ):
            data, _, resolved = self._run_sparse_onnx(tmp_path, override, target=target)
        assert data["compile"] == resolved.to_dict() | {"embed_context": True}
        assert data["quant"]["mode"] == override["quant"]["mode"]

    @pytest.mark.parametrize("compiled", [False, True])
    def test_sparse_onnx_target_respects_detected_model_stages(self, tmp_path, compiled):
        override = {
            "quant": {"samples": 3},
            "compile": {"embed_context": True},
            "skip_optimize": False,
        }
        data, _, resolved = self._run_sparse_onnx(
            tmp_path, override, compiled=compiled, quantized=not compiled
        )
        assert data["quant"] is None
        assert data["compile"] == (None if compiled else resolved.to_dict() | override["compile"])
        if not compiled:
            assert data["skip_optimize"] is True

    @pytest.mark.parametrize("whole_config", [False, True])
    @pytest.mark.parametrize("state", ["raw", "quantized", "compiled"])
    def test_sparse_onnx_typed_sections_honor_target_policy(self, tmp_path, whole_config, state):
        model = tmp_path / "model.onnx"
        model.touch()
        reader = MagicMock(spec=["get_next", "rewind"])
        saved = WinMLBuildConfig(
            quant=WinMLQuantizationConfig(mode="fp16", samples=37, calibration_data=reader),
            compile=WinMLCompileConfig.for_openvino(device="gpu"),
        )
        override = saved if whole_config else {"quant": saved.quant, "compile": saved.compile}
        target = {"device": "npu", "ep": "qnn", "precision": "w8a16"}
        quant, compiler = resolve_quant_compile_config(**target)
        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=state == "compiled"),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=state == "quantized"),
        ):
            result = generate_onnx_build_config(
                model, override=override, policy_overrides_config=True, **target
            )
        if state == "raw":
            assert result.quant.to_dict() == quant.to_dict() | {"samples": saved.quant.samples}
            assert result.quant.calibration_data is reader
        else:
            assert result.quant is None
        assert result.skip_optimize is (state == "quantized")
        assert result.compile == (None if state == "compiled" else compiler)
        assert saved.quant.mode == "fp16"
        assert saved.compile.ep_config.device == "gpu"

    @pytest.mark.parametrize(
        "target,saved_ep,saved_device",
        [({"ep": "qnn"}, "qnn", "gpu"), ({"device": "npu"}, "vitisai", "npu")],
    )
    def test_sparse_onnx_keep_compatible_omitted_target(
        self, tmp_path, target, saved_ep, saved_device
    ):
        quant, saved = resolve_quant_compile_config(device=saved_device, ep=saved_ep)
        with (
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["npu", "gpu"]
            ),
            patch("winml.modelkit.config.precision.default_ep_for_device", return_value="qnn"),
        ):
            data, _, _ = self._run_sparse_onnx(
                tmp_path, {"compile": saved.to_dict()}, target=target
            )
        assert data["compile"] == saved.to_dict()
        assert data["quant"] == (quant.to_dict() if quant else None)

    @pytest.mark.parametrize("device,ep", [("cpu", "cpu"), ("gpu", "openvino")])
    def test_sparse_onnx_tuning_only_without_target(self, tmp_path, device, ep):
        tuning = {"quant": {"samples": 50}}
        with patch("winml.modelkit.config.build._resolve_policy_target", return_value=(device, ep)):
            data, _, _ = self._run_sparse_onnx(tmp_path, tuning, target={})
        assert data["quant"] == WinMLBuildConfig.from_dict(tuning).quant.to_dict()

    def test_sparse_onnx_saved_device_precedes_host_discovery(self, tmp_path):
        model = tmp_path / "model.onnx"
        model.touch()
        saved = WinMLCompileConfig.for_qnn(device="gpu")
        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch("winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["cpu"]),
        ):
            result = generate_onnx_build_config(
                model, ep="qnn", override={"compile": saved}, policy_overrides_config=True
            )
        assert result.compile == saved

    def test_sparse_onnx_flat_auto_qnn_preserves_qairt(self, tmp_path):
        saved = WinMLCompileConfig.for_qnn()
        saved.ep_config.compiler = "qairt"
        saved.ep_config.qnn_sdk_root = tmp_path
        with patch(
            "winml.modelkit.config.build._resolve_policy_target", return_value=("cpu", "cpu")
        ):
            data, _, _ = self._run_sparse_onnx(
                tmp_path, {"compile": saved.to_dict()}, target={"precision": "fp16"}
            )
        assert data["compile"] == saved.to_dict()

    @pytest.mark.parametrize("target", [{}, {"precision": "auto"}])
    @pytest.mark.parametrize(
        "saved", [{"execution_provider": "cuda"}, {"ep_device": {"ep": "cuda", "device": "gpu"}}]
    )
    def test_sparse_onnx_saved_target_without_compiler(self, tmp_path, target, saved):
        quant, compiler = resolve_quant_compile_config(device="gpu", ep="cuda")
        with patch(
            "winml.modelkit.config.build._resolve_policy_target", return_value=("npu", "qnn")
        ):
            data, initial_quant, initial_compiler = self._run_sparse_onnx(
                tmp_path, {"compile": saved}, target=target
            )
        assert initial_quant is not None and initial_compiler is not None
        assert data["compile"] is compiler is None
        assert data["quant"] is quant is None

    @pytest.mark.parametrize("saved_ep", ["openvino", "cuda"])
    def test_sparse_onnx_explicit_flags_win_over_conflicting_json(self, tmp_path, saved_ep):
        override = {
            "quant": {"samples": 3, "activation_type": "uint8"},
            "compile": {
                "execution_provider": saved_ep,
                "device": "gpu",
                "provider_options": {"device_type": "GPU", "old_option": "value"},
                "provider_option_file_keys": ["old_option"],
                "validate": False,
            },
        }
        data, quant, resolved = self._run_sparse_onnx(tmp_path, override)
        assert data["quant"] == quant.to_dict() | {"samples": 3}
        assert data["compile"] == resolved.to_dict() | {"validate": False}

    @pytest.mark.parametrize(
        "target,compiler",
        [
            ({"ep": "openvino"}, "qairt"),
            ({"ep": "openvino"}, "ort_session"),
            ({"ep": "qnn"}, "qairt"),
            ({"ep": "qnn", "device": "gpu"}, "qairt"),
            ({"ep": "qnn", "device": "gpu"}, "ort_session"),
        ],
    )
    def test_sparse_onnx_explicit_ep_keeps_only_compatible_compiler_settings(
        self, tmp_path, target, compiler
    ):
        saved = WinMLCompileConfig.for_qnn(device="npu")
        saved.ep_config.compiler = compiler
        saved.ep_config.qnn_sdk_root = tmp_path
        saved.ep_config.embed_context = True
        with patch(
            "winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["npu", "gpu"]
        ):
            data, _, resolved = self._run_sparse_onnx(
                tmp_path, {"compile": saved.to_dict()}, target=target
            )
        expected = resolved.to_dict() | {"embed_context": True}
        same_target = (
            resolved.ep_config.provider == saved.ep_config.provider
            and resolved.ep_config.device == saved.ep_config.device
        )
        if same_target:
            expected["qnn_sdk_root"] = str(tmp_path)
        if same_target or compiler == "ort_session":
            expected["compiler"] = compiler
        assert data["compile"] == expected

    def test_sparse_onnx_explicit_device_keeps_compatible_provider_options(self, tmp_path):
        options = {"device_type": "GPU", "htp_performance_mode": "burst"}
        data, _, resolved = self._run_sparse_onnx(
            tmp_path, {"compile": {"provider_options": options}}
        )
        assert data["compile"]["provider_options"] == options | resolved.ep_config.provider_options

    def test_sparse_onnx_samples_preserve_internal_quantization(self, tmp_path):
        with patch("winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["npu"]):
            data, quant, resolved = self._run_sparse_onnx(
                tmp_path, {"quant": {"samples": 3}}, target={"ep": "vitisai"}
            )
        assert data["compile"] == resolved.to_dict()
        assert data["quant"] is quant is None

    @pytest.mark.parametrize("saved_device", ["npu", "gpu"])
    def test_sparse_onnx_device_only_keeps_compatible_saved_provider(self, tmp_path, saved_device):
        saved = WinMLCompileConfig.for_qnn(device=saved_device).to_dict()
        target = {"device": "npu"}
        with patch("winml.modelkit.config.precision.default_ep_for_device", return_value=None):
            data, _, resolved = self._run_sparse_onnx(tmp_path, {"compile": saved}, target=target)
        assert resolved is None
        assert data["compile"] == (saved if saved_device == target["device"] else None)

    @pytest.mark.parametrize(
        "device,local_ep", [("npu", None), ("cpu", None), ("npu", "QNNExecutionProvider")]
    )
    @pytest.mark.parametrize("bound", [False, True])
    def test_sparse_onnx_saved_auto_device_requires_supported_target(
        self, tmp_path, device, local_ep, bound
    ):
        from winml.modelkit.session import EPDeviceTarget

        saved = WinMLCompileConfig.for_qnn()
        saved.ep_config.provider_options["htp_performance_mode"] = "burst"
        if bound:
            saved.ep_device = EPDeviceTarget(ep="qnn", device="auto")
        with patch("winml.modelkit.config.precision.default_ep_for_device", return_value=local_ep):
            data, _, resolved = self._run_sparse_onnx(
                tmp_path, {"compile": saved.to_dict()}, target={"device": device}
            )
        assert (resolved is None) == (local_ep is None)
        if device == "cpu":
            assert data["compile"] is None
        else:
            expected = WinMLCompileConfig.for_qnn(device=device)
            expected.ep_config.provider_options.update(saved.ep_config.provider_options)
            if bound:
                expected.ep_device = EPDeviceTarget(ep="qnn", device=device)
            assert data["compile"] == expected.to_dict()

    @pytest.mark.parametrize(
        "precision,quant",
        [
            (None, None),
            (None, {"samples": 3}),
            (None, {"mode": "fp16", "samples": 3}),
            ("auto", {"samples": 3}),
            ("w8a16", {"samples": 3}),
            ("fp32", {"samples": 3}),
        ],
    )
    def test_sparse_onnx_saved_provider_quantization_matches_explicit_ep(
        self, tmp_path, precision, quant
    ):
        target = {"device": "npu"}
        if precision is not None:
            target["precision"] = precision
        ep = "vitisai"
        override = {"compile": {"execution_provider": ep, "device": target["device"]}}
        if quant is not None:
            override["quant"] = quant
        control = tmp_path / "explicit"
        control.mkdir()
        with patch("winml.modelkit.config.precision.default_ep_for_device", return_value=None):
            expected, _, _ = self._run_sparse_onnx(control, override, target=target | {"ep": ep})
            actual, _, _ = self._run_sparse_onnx(tmp_path, override, target=target)
        assert actual["compile"] == expected["compile"]
        assert actual["quant"] == expected["quant"]

    @pytest.mark.parametrize(
        "host,ep,device",
        [("qnn", "vitisai", "npu"), ("vitisai", "qnn", "npu"), ("qnn", "qnn", "gpu")],
    )
    @pytest.mark.parametrize("bound", [False, True])
    def test_sparse_onnx_auto_precision_follows_saved_target(
        self, tmp_path, host, ep, device, bound
    ):
        from winml.modelkit.session import EPDeviceTarget

        quant, saved = resolve_quant_compile_config(device=device, ep=ep)
        if bound:
            saved = WinMLCompileConfig.for_provider(host, device="npu")
            saved.ep_device = EPDeviceTarget(ep=ep, device=device)
        override = {"compile": saved.to_dict(), "quant": {"samples": 3}}
        with patch(
            "winml.modelkit.config.build._resolve_policy_target", return_value=("npu", host)
        ):
            data, _, _ = self._run_sparse_onnx(tmp_path, override, target={"precision": "auto"})
        assert data["compile"]["execution_provider"] == ep
        assert data["compile"]["device"] == device
        assert data["quant"] == (quant.to_dict() | override["quant"] if quant else None)

    @pytest.mark.parametrize(
        "host,ep",
        [("qnn", "qnn"), ("openvino", "qnn"), ("dml", "qnn"), ("openvino", "openvino")],
    )
    @pytest.mark.parametrize("bound", [False, True])
    def test_sparse_onnx_saved_auto_device_keeps_detected_gpu(self, tmp_path, bound, host, ep):
        from winml.modelkit.session import EPDeviceTarget

        saved = WinMLCompileConfig.for_provider(ep, device="auto" if host == ep else None)
        if bound:
            saved.ep_device = EPDeviceTarget(ep=ep, device="auto")
        with (
            patch("winml.modelkit.sysinfo.hardware.get_available_devices", return_value=["gpu"]),
            patch("winml.modelkit.config.build._resolve_policy_target", return_value=("gpu", host)),
        ):
            data, quant, resolved = self._run_sparse_onnx(
                tmp_path, {"compile": saved.to_dict()}, target={"precision": "auto"}
            )
        assert data["quant"] is quant is None
        assert data["compile"]["execution_provider"] == saved.to_dict()["execution_provider"]
        if host == ep:
            if bound:
                resolved.ep_device = EPDeviceTarget(ep=ep, device=resolved.ep_config.device)
            assert data["compile"] == resolved.to_dict()
        elif bound:
            assert data["compile"]["ep_device"] == EPDeviceTarget(ep=ep, device="gpu").to_dict()
            assert data["compile"]["device"] == data["compile"]["ep_device"]["device"]
        else:
            assert data["compile"] == saved.to_dict()

    @pytest.mark.parametrize("device,host", [("gpu", "openvino"), ("cpu", "cpu")])
    @pytest.mark.parametrize(
        "precision,quantized", [("auto", False), ("fp16", False), ("auto", True)]
    )
    def test_sparse_onnx_resolves_saved_binding_before_compile(
        self, tmp_path, device, host, precision, quantized
    ):
        from winml.modelkit.config import resolve_precision
        from winml.modelkit.session import EPDeviceTarget

        binding = EPDeviceTarget(ep="qnn", device="auto", source="bundled")
        saved = WinMLCompileConfig.for_ep_device(binding)
        saved.ep_config.compiler = "qairt"
        saved.ep_config.qnn_sdk_root = tmp_path
        with (
            patch("winml.modelkit.sysinfo.hardware.get_available_devices", return_value=[device]),
            patch(
                "winml.modelkit.config.build._resolve_policy_target", return_value=(device, host)
            ),
        ):
            data, _, _ = self._run_sparse_onnx(
                tmp_path,
                {"compile": saved.to_dict()},
                target={"precision": precision},
                quantized=quantized,
            )

        policy = resolve_precision(
            ep=binding.ep, available_devices=[device] if device == "gpu" else None
        )
        quant, expected = resolve_quant_compile_config(
            ep=binding.ep, device=policy.device, precision=precision
        )
        expected.ep_device = EPDeviceTarget(
            ep=binding.ep, device=policy.device, source=binding.source
        )
        if policy.device == "npu":
            expected.ep_config.compiler = saved.ep_config.compiler
            expected.ep_config.qnn_sdk_root = saved.ep_config.qnn_sdk_root
        assert data["compile"] == expected.to_dict()
        assert data["quant"] == (None if quantized or quant is None else quant.to_dict())

    @pytest.mark.parametrize(
        "ep", ["OpenVINOExecutionProvider", "QNNExecutionProvider", "DmlExecutionProvider"]
    )
    def test_sparse_onnx_detected_gpu_drops_qairt_settings(self, tmp_path, ep):
        saved = {"compiler": "qairt", "qnn_sdk_root": str(tmp_path)}
        with patch("winml.modelkit.config.build._resolve_policy_target", return_value=("gpu", ep)):
            data, _, resolved = self._run_sparse_onnx(
                tmp_path, {"compile": saved}, target={"precision": "fp16"}
            )
        assert data["compile"] == (resolved.to_dict() if resolved else None)

    def test_sparse_onnx_typed_compile_checks_effective_binding(self, tmp_path):
        from winml.modelkit.session import EPDeviceTarget

        saved = WinMLCompileConfig.for_qnn(device="npu")
        saved.ep_device = EPDeviceTarget(ep="qnn", device="gpu")
        expected = saved.to_dict()
        saved.ep_config.compiler = "qairt"
        saved.ep_config.qnn_sdk_root = tmp_path
        data, _, _ = self._run_sparse_onnx(tmp_path, {"compile": saved}, via_cli=False)
        for key in ("compiler", "qnn_sdk_root", "ep_device"):
            assert data["compile"][key] == expected[key]
        target = WinMLCompileConfig.for_ep_device(saved.ep_device)
        assert data["compile"]["device"] == target.ep_config.device
        assert data["compile"]["provider_options"] == target.ep_config.provider_options

    def test_sparse_onnx_nested_ep_config_preserves_target(self, tmp_path):
        options = {"embed_context": True, "compiler": "ort_session"}
        data, _, resolved = self._run_sparse_onnx(
            tmp_path, {"compile": {"ep_config": options}}, via_cli=False
        )
        assert data["compile"] == merge_config(resolved, {"ep_config": options}).to_dict()

    @pytest.mark.parametrize(
        "patch_data",
        [
            {"provider_options": {"htp_performance_mode": "burst"}},
            {"execution_provider": "QNNExecutionProvider", "provider_options": {}},
            {"provider_options": {"device_type": "GPU"}},
        ],
    )
    def test_sparse_onnx_provider_options_merge_by_key(self, tmp_path, patch_data):
        data, _, resolved = self._run_sparse_onnx(tmp_path, {"compile": patch_data}, via_cli=False)
        defaults = resolved.ep_config.provider_options
        assert "device_type" in defaults
        assert data["compile"]["provider_options"] == defaults | patch_data["provider_options"]

    @pytest.mark.parametrize(
        "patch_data",
        [
            {"execution_provider": "vitisai"},
            {"execution_provider": "vitisai", "provider_options": {"target": "custom"}},
            {"device": "gpu", "provider_options": {"setting": "value"}},
        ],
    )
    def test_sparse_onnx_changing_target_drops_old_options(self, tmp_path, patch_data):
        data, _, old = self._run_sparse_onnx(tmp_path, {"compile": patch_data}, via_cli=False)
        provider = patch_data.get("execution_provider", old.ep_config.provider)
        new = WinMLCompileConfig.for_provider(provider, device=patch_data.get("device"))
        expected = new.ep_config.provider_options | patch_data.get("provider_options", {})
        assert data["compile"]["provider_options"] == expected

    @pytest.mark.parametrize("initial_ep", ["qnn", "vitisai"])
    def test_sparse_onnx_keeps_inherited_file_options(self, tmp_path, monkeypatch, initial_ep):
        image = tmp_path / "voe-4.0-win_amd64" / "xclbins" / "phoenix" / "4x4.xclbin"
        image.parent.mkdir(parents=True)
        image.touch()
        monkeypatch.setenv("RYZEN_AI_INSTALLATION_PATH", str(tmp_path))
        defaults = WinMLCompileConfig.for_vitisai(device="npu").ep_config
        assert defaults.provider_option_file_keys
        saved = {
            "execution_provider": defaults.provider,
            "device": defaults.device,
            "provider_options": {"target": "custom"},
            "provider_option_file_keys": [],
        }
        data, _, _ = self._run_sparse_onnx(
            tmp_path, {"compile": saved}, target={"device": "npu", "ep": initial_ep}, via_cli=False
        )
        options = data["compile"]
        assert options["provider_options"] == defaults.provider_options | saved["provider_options"]
        assert options["provider_option_file_keys"] == sorted(defaults.provider_option_file_keys)

    @pytest.mark.parametrize("device", ["auto", "npu"])
    def test_onnx_runtime_override_keeps_calibration_reader(self, tmp_path, device):
        model = tmp_path / "model.onnx"
        model.touch()
        reader = MagicMock(spec=["get_next", "rewind"])
        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            generated = generate_onnx_build_config(
                model, device=device, override={"quant": {"calibration_data": reader}}
            )
        assert generated.quant.calibration_data is reader
        assert "calibration_data" not in generated.to_dict()["quant"]

    @pytest.mark.parametrize("device", ["npu", "gpu"])
    @pytest.mark.parametrize("typed", [False, True])
    def test_sparse_onnx_ep_device_controls_inherited_options(self, tmp_path, device, typed):
        from winml.modelkit.session import EPDeviceTarget

        binding = EPDeviceTarget(ep="qnn", device=device)
        override = {
            "compile": {
                "ep_device": binding if typed else binding.to_dict(),
                "provider_options": {},
            }
        }
        data, _, _ = self._run_sparse_onnx(tmp_path, override, via_cli=False)
        expected = WinMLCompileConfig.for_ep_device(binding).ep_config.provider_options
        assert data["compile"]["provider_options"] == expected
        assert data["compile"]["device"] == device
        assert data["compile"]["ep_device"] == binding.to_dict()

    @pytest.mark.parametrize("device", [None, "gpu"])
    def test_sparse_onnx_provider_change_resets_implicit_device(self, tmp_path, device):
        patch_data = {"execution_provider": "nv_tensorrt_rtx"}
        if device is not None:
            patch_data["device"] = device
        data, _, _ = self._run_sparse_onnx(tmp_path, {"compile": patch_data}, via_cli=False)
        assert data["compile"]["device"] == (device or "auto")
        assert data["compile"]["provider_options"] == {}

    def test_config_onnx_suffix_not_exists_uses_hf(
        self,
        tmp_path,
        mock_hf_config: MagicMock,
        mock_model_class: MagicMock,
        mock_loader_config: WinMLLoaderConfig,
        mock_export_config: WinMLExportConfig,
    ) -> None:
        """A missing .onnx path is rejected instead of being treated as a HF model."""
        output_file = tmp_path / "result.json"

        with (
            patch(
                "winml.modelkit.config.build.resolve_loader_config",
                return_value=(mock_loader_config, mock_hf_config, mock_model_class, MagicMock()),
            ),
            patch(
                "winml.modelkit.config.build._resolve_export_config_from_specs",
                return_value=mock_export_config,
            ),
            patch("winml.modelkit.models.hf.MODEL_BUILD_CONFIGS", {}),
        ):
            runner = CliRunner()
            result = runner.invoke(
                config_command,
                ["-m", "nonexistent.onnx", "-o", str(output_file)],
            )

        assert result.exit_code != 0
        assert "ONNX file not found" in result.output


# =============================================================================
# TestGenerateBuildConfigOnnxPath - Comprehensive tests for generate_onnx_build_config
# =============================================================================


class TestGenerateBuildConfigOnnxPath:
    """Comprehensive tests for generate_onnx_build_config() covering all branches.

    Tests call generate_onnx_build_config directly (not the dispatcher) and mock:
    - modelkit.onnx.is_compiled_onnx
    - modelkit.onnx.is_quantized_onnx
    - modelkit.sysinfo.resolve_device
    """

    # -----------------------------------------------------------------
    # Model state detection
    # -----------------------------------------------------------------

    def test_raw_onnx_full_pipeline(self, tmp_path) -> None:
        """Raw ONNX + device=npu resolves quant=w8a16 and compile=qnn."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="npu")

        assert config.export is None
        assert config.quant is not None
        assert config.quant.weight_type == "uint8"
        assert config.quant.activation_type == "uint16"
        assert config.compile is not None
        assert config.compile.ep_config.provider == "qnn"

    def test_raw_onnx_cpu(self, tmp_path) -> None:
        """Raw ONNX + device=cpu resolves quant=None, compile=openvino (first plugin CPU EP)."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="cpu")

        assert config.export is None
        assert config.quant is None
        assert config.compile is not None
        assert config.compile.ep_config.provider == "openvino"

    def test_quantized_onnx_skips_quant(self, tmp_path) -> None:
        """Quantized ONNX + device=npu sets quant=None, compile=qnn."""
        onnx_file = tmp_path / "quantized.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=True),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="npu")

        assert config.quant is None
        assert config.compile is not None
        assert config.compile.ep_config.provider == "qnn"

    def test_quantized_onnx_cpu(self, tmp_path) -> None:
        """Quantized ONNX + device=cpu sets quant=None, compile=openvino."""
        onnx_file = tmp_path / "quantized.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=True),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="cpu")

        assert config.quant is None
        assert config.compile is not None
        assert config.compile.ep_config.provider == "openvino"

    def test_compiled_onnx_skips_all(self, tmp_path) -> None:
        """Compiled ONNX (EPContext) sets quant=None and compile=None."""
        onnx_file = tmp_path / "compiled.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=True),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            config = generate_onnx_build_config(str(onnx_file))

        assert config.quant is None
        assert config.compile is None

    def test_compiled_onnx_with_device_npu(self, tmp_path) -> None:
        """Compiled ONNX + device=npu still sets quant=None and compile=None.

        The compiled detection short-circuits before resolve_quant_compile_config
        is called, so device parameter has no effect.
        """
        onnx_file = tmp_path / "compiled.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=True),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="npu")

        assert config.quant is None
        assert config.compile is None

    # -----------------------------------------------------------------
    # Config structure invariants
    # -----------------------------------------------------------------

    def test_export_always_none(self, tmp_path) -> None:
        """All ONNX model states produce export=None."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        states = [
            (False, False, "raw"),
            (False, True, "quantized"),
            (True, False, "compiled"),
        ]
        for is_compiled, is_quantized, label in states:
            with (
                patch("winml.modelkit.onnx.is_compiled_onnx", return_value=is_compiled),
                patch("winml.modelkit.onnx.is_quantized_onnx", return_value=is_quantized),
                patch(
                    "winml.modelkit.session.auto_detect_device",
                    return_value="cpu",
                ),
                patch(
                    "winml.modelkit.sysinfo.hardware.get_available_devices",
                    return_value=["cpu"],
                ),
            ):
                config = generate_onnx_build_config(str(onnx_file))

            assert config.export is None, f"export should be None for {label} model"

    def test_optim_always_present(self, tmp_path) -> None:
        """All ONNX model states produce a non-None optim config."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        states = [
            (False, False, "raw"),
            (False, True, "quantized"),
            (True, False, "compiled"),
        ]
        for is_compiled, is_quantized, label in states:
            with (
                patch("winml.modelkit.onnx.is_compiled_onnx", return_value=is_compiled),
                patch("winml.modelkit.onnx.is_quantized_onnx", return_value=is_quantized),
                patch(
                    "winml.modelkit.session.auto_detect_device",
                    return_value="cpu",
                ),
                patch(
                    "winml.modelkit.sysinfo.hardware.get_available_devices",
                    return_value=["cpu"],
                ),
            ):
                config = generate_onnx_build_config(str(onnx_file))

            assert isinstance(config.optim, WinMLOptimizationConfig), (
                f"optim should be WinMLOptimizationConfig for {label} model"
            )

    def test_task_stored_in_loader(self, tmp_path) -> None:
        """task='image-classification' is stored in config.loader.task."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(
                str(onnx_file),
                task="image-classification",
            )

        assert config.loader.task == "image-classification"

    def test_task_none_by_default(self, tmp_path) -> None:
        """When no task is provided, config.loader.task is None."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file))

        assert config.loader.task is None

    # -----------------------------------------------------------------
    # Override behavior
    # -----------------------------------------------------------------

    def test_override_applied_last(self, tmp_path) -> None:
        """Override with a specific optim flag is present after device resolution.

        WinMLOptimizationConfig is a dict subclass, so flags are dict keys.
        """
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        override = WinMLBuildConfig(
            optim=WinMLOptimizationConfig(gelu_fusion=True),
        )

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(
                str(onnx_file),
                device="npu",
                override=override,
            )

        assert config.optim["gelu_fusion"] is True

    def test_override_quant_none_on_raw(self, tmp_path) -> None:
        """Raw ONNX + device=npu would resolve quant, but override sets quant=None.

        Override is applied last via merge_config, and explicit None in the
        override replaces the resolved quant config.
        """
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        # merge_config uses to_dict() which produces {"quant": None, ...}
        # only when quant is explicitly None. Build from dict to control this.
        override_dict = {"quant": None}

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
            patch(
                "winml.modelkit.config.build.merge_config",
                wraps=merge_config,
            ) as mock_merge,
        ):
            # Call with a real override that sets quant=None
            override_cfg = WinMLBuildConfig.from_dict(override_dict)
            config = generate_onnx_build_config(
                str(onnx_file),
                device="npu",
                override=override_cfg,
            )

        mock_merge.assert_called_once()
        # merge_config with quant=None override should set quant to None
        assert config.quant is None

    def test_override_on_compiled_model(self, tmp_path) -> None:
        """Compiled model + override with quant set: override is applied AFTER
        compiled detection, so override CAN set quant on a compiled model.

        This tests that merge_config runs after the compiled branch.
        merge_config reconstructs the quant field from the override dict when
        the base quant is None.
        """
        onnx_file = tmp_path / "compiled.onnx"
        onnx_file.write_bytes(b"fake")

        override = WinMLBuildConfig(
            quant=WinMLQuantizationConfig(weight_type="uint8"),
        )

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=True),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
        ):
            config = generate_onnx_build_config(
                str(onnx_file),
                override=override,
            )

        # Override is applied after compiled detection, so quant is non-None.
        # merge_config stores it as a dict (base quant is None, so from_dict
        # reconstruction depends on type annotation resolution).
        assert config.quant is not None
        if isinstance(config.quant, dict):
            assert config.quant["weight_type"] == "uint8"
        else:
            assert config.quant.weight_type == "uint8"

    def test_override_none_is_noop(self, tmp_path) -> None:
        """override=None does not change the config."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(
                str(onnx_file),
                device="npu",
                override=None,
            )

        # Without override, raw+npu should have quant and compile
        assert config.quant is not None
        assert config.compile is not None

    # -----------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------

    def test_onnx_path_as_string(self, tmp_path) -> None:
        """String path is accepted and works correctly."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file))

        assert config.export is None

    def test_onnx_path_as_pathlib(self, tmp_path) -> None:
        """pathlib.Path object is accepted and works correctly."""
        from pathlib import Path

        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            config = generate_onnx_build_config(Path(onnx_file))

        assert config.export is None

    def test_auto_device_auto_precision_defaults(self, tmp_path) -> None:
        """device=auto + precision=auto (defaults) keeps config defaults.

        resolve_quant_compile_config returns (None, None) when both are auto,
        so raw ONNX gets quant=None, compile=None.
        """
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="auto",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file))

        # Both auto -> resolve_precision returns device="auto" -> (None, None)
        assert config.quant is None
        assert config.compile is None

    def test_compiled_does_not_call_resolve_quant_compile(self, tmp_path) -> None:
        """Compiled model short-circuits before resolve_quant_compile_config."""
        onnx_file = tmp_path / "compiled.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=True),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.config.build._resolve_quant_compile_config",
            ) as mock_resolve,
        ):
            generate_onnx_build_config(str(onnx_file), device="npu")

        mock_resolve.assert_not_called()

    def test_raw_onnx_with_gpu(self, tmp_path) -> None:
        """Raw ONNX + device=gpu resolves quant=None, compile=openvino (first plugin GPU EP)."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(str(onnx_file), device="gpu")

        # GPU auto-precision is fp16 -> no quantization; compile=openvino
        # (first plugin EP for gpu after built-ins-as-fallback catalog reorder).
        assert config.quant is None
        assert config.compile is not None
        assert config.compile.ep_config.provider == "openvino"

    def test_ep_override_forwarded(self, tmp_path) -> None:
        """Explicit ep parameter is forwarded to resolve_quant_compile_config."""
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"fake")

        with (
            patch("winml.modelkit.onnx.is_compiled_onnx", return_value=False),
            patch("winml.modelkit.onnx.is_quantized_onnx", return_value=False),
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
        ):
            config = generate_onnx_build_config(
                str(onnx_file),
                device="gpu",
                ep="migraphx",
            )

        assert config.compile is None


# =============================================================================
# TestResolveQuantCompileConfig - Tests for the standalone resolver
# =============================================================================


class TestResolveQuantCompileConfig:
    """Tests for resolve_quant_compile_config() standalone function.

    This tests the shared device/precision resolution logic used by both
    the HF and ONNX build config paths.
    """

    def test_auto_auto_returns_none_none(self) -> None:
        """device=auto + precision=auto returns (None, None)."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="auto",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
        ):
            quant, compile_cfg = resolve_quant_compile_config()

        assert quant is None
        assert compile_cfg is None

    def test_auto_target_keeps_registration_validated_provider(self) -> None:
        """Policy selection must not reselect an unloadable EP for the detected device."""
        from winml.modelkit.ep_path import EPCatalog
        from winml.modelkit.session import WinMLEPRegistrationFailed, WinMLEPRegistry

        def _probe(target):
            if target.ep == "QNNExecutionProvider":
                raise WinMLEPRegistrationFailed("QNN DLL dependencies are unavailable")
            return object()

        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
            patch.object(
                WinMLEPRegistry,
                "available_eps",
                return_value=frozenset(
                    {
                        "QNNExecutionProvider",
                        "OpenVINOExecutionProvider",
                        "CPUExecutionProvider",
                    }
                ),
            ),
            patch.object(WinMLEPRegistry, "auto_device", side_effect=_probe),
            patch.object(EPCatalog, "is_compatible", return_value=True),
        ):
            _quant, compile_cfg = resolve_quant_compile_config()

        assert compile_cfg is not None
        assert compile_cfg.ep_config.provider == "openvino"

    def test_auto_cpu_skips_runtime_pair_unsupported_by_build_policy(self) -> None:
        """Auto policy skips valid runtime pairs outside the legacy build support table."""
        from winml.modelkit.ep_path import EPCatalog
        from winml.modelkit.session import WinMLEPRegistry

        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
            patch.object(
                WinMLEPRegistry,
                "available_eps",
                return_value=frozenset(
                    {
                        "QNNExecutionProvider",
                        "CPUExecutionProvider",
                    }
                ),
            ),
            patch.object(WinMLEPRegistry, "auto_device", return_value=object()),
            patch.object(EPCatalog, "is_compatible", return_value=True),
        ):
            quant, compile_cfg = resolve_quant_compile_config()

        assert quant is None
        assert compile_cfg is None

    def test_auto_cpu_survives_vendor_probe_failure(self) -> None:
        """A vendor-gated CPU candidate must not block the built-in CPU fallback."""
        from winml.modelkit.ep_path import EPCatalog
        from winml.modelkit.session import WinMLEPRegistry

        def _compatible(ep: str, _device_type: str | None = None) -> bool:
            if ep == "OpenVINOExecutionProvider":
                raise RuntimeError("WMI unavailable")
            return True

        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
            patch.object(
                WinMLEPRegistry,
                "available_eps",
                return_value=frozenset(
                    {
                        "OpenVINOExecutionProvider",
                        "CPUExecutionProvider",
                    }
                ),
            ),
            patch.object(WinMLEPRegistry, "auto_device", return_value=object()),
            patch.object(EPCatalog, "is_compatible", side_effect=_compatible),
        ):
            quant, compile_cfg = resolve_quant_compile_config()

        assert quant is None
        assert compile_cfg is None

    def test_npu_returns_quant_and_compile(self) -> None:
        """device=npu returns (WinMLQuantizationConfig, WinMLCompileConfig)."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            quant, compile_cfg = resolve_quant_compile_config(device="npu")

        assert isinstance(quant, WinMLQuantizationConfig)
        assert quant.weight_type == "uint8"
        assert quant.activation_type == "uint16"
        assert isinstance(compile_cfg, WinMLCompileConfig)
        assert compile_cfg.ep_config.provider == "qnn"

    def test_gpu_returns_none_quant_and_openvino_compile(self) -> None:
        """device=gpu returns (None, WinMLCompileConfig(openvino)) — first plugin GPU EP."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
        ):
            quant, compile_cfg = resolve_quant_compile_config(device="gpu")

        assert quant is None
        assert isinstance(compile_cfg, WinMLCompileConfig)
        assert compile_cfg.ep_config.provider == "openvino"

    def test_cpu_returns_none_quant_and_openvino_compile(self) -> None:
        """device=cpu returns (None, WinMLCompileConfig(openvino)) — first plugin CPU EP."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="cpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["cpu"],
            ),
        ):
            quant, compile_cfg = resolve_quant_compile_config(device="cpu")

        assert quant is None
        assert isinstance(compile_cfg, WinMLCompileConfig)
        assert compile_cfg.ep_config.provider == "openvino"

    def test_ep_override_changes_provider(self) -> None:
        """Explicit ep overrides the default device-to-provider mapping."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
        ):
            _quant, compile_cfg = resolve_quant_compile_config(
                device="gpu",
                ep="nvtensorrtrtx",
            )

        assert compile_cfg is not None
        assert compile_cfg.ep_config.provider == "nvtensorrtrtx"

    def test_ep_override_with_auto_device_uses_catalog_default_device(self) -> None:
        """Explicit EP + device=auto should ignore unrelated hardware auto-detection."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "gpu", "cpu"],
            ),
            patch(
                "winml.modelkit.config.precision.resolve_precision",
                wraps=__import__(
                    "winml.modelkit.config.precision", fromlist=["resolve_precision"]
                ).resolve_precision,
            ) as mock_prec,
            patch(
                "winml.modelkit.config.build.WinMLCompileConfig.for_provider",
                wraps=WinMLCompileConfig.for_provider,
            ) as mock_for_provider,
        ):
            quant, compile_cfg = resolve_quant_compile_config(
                device="auto",
                ep="migraphx",
            )

        mock_prec.assert_called_once()
        assert mock_prec.call_args.kwargs["device"] == "auto"
        assert mock_prec.call_args.kwargs["ep"] == "migraphx"
        mock_for_provider.assert_called_once_with("migraphx", device="gpu")
        assert quant is None
        assert compile_cfg is None

    def test_task_forwarded_to_resolve_precision(self) -> None:
        """task parameter is forwarded to resolve_precision.

        Patch at the source module since it is imported locally inside
        resolve_quant_compile_config.
        """
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
            patch(
                "winml.modelkit.config.precision.resolve_precision",
                wraps=__import__(
                    "winml.modelkit.config.precision", fromlist=["resolve_precision"]
                ).resolve_precision,
            ) as mock_prec,
        ):
            resolve_quant_compile_config(device="gpu", task="text-generation")

        mock_prec.assert_called_once()
        assert mock_prec.call_args.kwargs.get("task") == "text-generation"

    def test_explicit_int8_precision_on_npu(self) -> None:
        """Explicit precision=int8 on npu produces uint8 quant."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="npu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["npu", "cpu"],
            ),
        ):
            quant, _compile_cfg = resolve_quant_compile_config(
                device="npu",
                precision="int8",
            )

        assert quant is not None
        assert quant.weight_type == "uint8"
        assert quant.activation_type == "uint8"

    def test_explicit_fp32_precision_no_quant(self) -> None:
        """Explicit precision=fp32 produces no quantization."""
        with (
            patch(
                "winml.modelkit.session.auto_detect_device",
                return_value="gpu",
            ),
            patch(
                "winml.modelkit.sysinfo.hardware.get_available_devices",
                return_value=["gpu", "cpu"],
            ),
        ):
            quant, _compile_cfg = resolve_quant_compile_config(
                device="gpu",
                precision="fp32",
            )

        assert quant is None
