# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Unit tests for eval module."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from winml.modelkit.eval import DatasetConfig, EvalResult, WinMLEvaluationConfig
from winml.modelkit.session import EPDeviceTarget


class TestPreparePipeline:
    def test_relies_on_model_framework_inference(self) -> None:
        from winml.modelkit.eval.base_evaluator import WinMLEvaluator

        evaluator = WinMLEvaluator.__new__(WinMLEvaluator)
        evaluator.config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
        )
        evaluator.model = MagicMock()
        sentinel = MagicMock()

        with patch(
            "winml.modelkit.inference.pipeline.create_pipeline",
            return_value=sentinel,
        ) as mock_pipeline:
            assert evaluator.prepare_pipeline() is sentinel

        assert "framework" not in mock_pipeline.call_args.kwargs

    def test_compute_supports_transformers_without_tensorflow_base_class(self) -> None:
        from winml.modelkit.eval.base_evaluator import WinMLEvaluator

        class EvaluateCompatProbe:
            def compute(self, **_kwargs) -> dict[str, str]:
                import transformers

                return {"compat_type": transformers.TFPreTrainedModel.__name__}

        evaluator = WinMLEvaluator.__new__(WinMLEvaluator)
        evaluator.config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
        )
        evaluator.model = MagicMock()
        evaluator.data = MagicMock()
        evaluator.pipe = MagicMock()

        with patch("evaluate.evaluator", return_value=EvaluateCompatProbe()):
            assert evaluator.compute() == {"compat_type": "TFPreTrainedModel"}


class TestEvaluationConfig:
    """Tests for config and result dataclasses."""

    def test_python_compare_rejects_unknown_input_mode(self):
        from winml.modelkit.eval import evaluate

        with pytest.raises(ValueError, match=r"input[-_]mode"):
            evaluate(WinMLEvaluationConfig.from_dict({"mode": "compare", "input_mode": "batch"}))

    @pytest.mark.parametrize(
        ("field", "value"), [("whole_feed", True), ("cgc_lowering_target", "dml")]
    )
    def test_retired_option_is_rejected_in_serialized_config(self, field: str, value: object):
        with pytest.raises(ValueError, match=field):
            WinMLEvaluationConfig.from_dict({"mode": "compare", field: value})

    def test_python_whole_input_uses_the_same_report_as_the_cli(self, tmp_path):
        from winml.modelkit.eval import evaluate

        model = tmp_path / "model.onnx"
        model.touch()
        cfg = WinMLEvaluationConfig(
            mode="compare",
            input_mode="whole",
            model_path=str(model),
            input_data="feed.npz",
            reference_path=str(model),
        )
        receipt = {
            "mode": "compare",
            "input_mode": "whole",
            "dataset": {"samples": 1},
            "metrics": {"cosine_similarity_min": {"logits": 1.0}},
            "comparison": {"whole_model": {"cosine_similarity": 1.0}},
        }
        with patch("winml.modelkit._tensor_capture.capture_outputs", return_value=receipt) as run:
            result = evaluate(cfg)

        run.assert_called_once()
        assert result.num_samples == 1
        assert result.to_dict() == receipt
        assert result.metrics == receipt["metrics"]
        assert cfg.device == "auto"

    def test_python_whole_input_rejects_dataset_before_running(self):
        from winml.modelkit.eval import evaluate

        cfg = WinMLEvaluationConfig(
            mode="compare",
            input_mode="whole",
            dataset=DatasetConfig(samples=3),
        )
        with pytest.raises(ValueError, match="dataset"):
            evaluate(cfg)

    def test_config_roundtrip(self):
        config = WinMLEvaluationConfig(
            model_id="test/model",
            model_path="model.onnx",
            task="image-classification",
            device="npu",
            device_luid="0x00000000_0x00000001",
            dataset=DatasetConfig(
                path="imagenet-1k",
                split="test",
                samples=20,
                columns_mapping={"label_column": "lbl"},
            ),
        )
        restored = WinMLEvaluationConfig.from_dict(config.to_dict())
        assert restored.model_id == config.model_id
        assert restored.device_luid == config.device_luid
        assert restored.dataset.path == config.dataset.path
        assert restored.dataset.columns_mapping == config.dataset.columns_mapping


class TestPrintConfig:
    def test_compare_shows_candidate_and_onnx_reference_environments(self) -> None:
        import importlib

        from rich.console import Console

        eval_mod = importlib.import_module("winml.modelkit.eval.evaluate")

        console = Console(record=True, width=120)
        config = WinMLEvaluationConfig(
            model_path="candidate.mlir",
            reference_path="reference.onnx",
            runtime="winml-runtime",
            device="gpu",
            ep="winmlcg",
            reference_device="gpu",
            reference_ep="dml",
            mode="compare",
        )

        with patch.object(eval_mod, "Console", return_value=console):
            eval_mod.print_config(config)

        text = console.export_text()
        assert "Candidate: candidate.mlir" in text
        assert "Candidate runtime: winml-runtime" in text
        assert "Candidate device: gpu" in text
        assert "Candidate EP:" not in text
        assert "Reference: reference.onnx" in text
        assert "Reference runtime: winml-ort" in text
        assert "Reference device: gpu" in text
        assert "Reference EP: dml" in text

    def test_compare_runtime_ort_shows_candidate_ep(self) -> None:
        import importlib

        from rich.console import Console

        eval_mod = importlib.import_module("winml.modelkit.eval.evaluate")
        console = Console(record=True, width=120)
        config = WinMLEvaluationConfig(
            model_path="candidate.onnx",
            reference_path="reference.onnx",
            runtime="winml-runtime",
            backend="ort",
            ep="dml",
            mode="compare",
        )

        with patch.object(eval_mod, "Console", return_value=console):
            eval_mod.print_config(config)

        assert "Candidate EP: dml" in console.export_text()

    def test_config_roundtrip_preserves_revision(self):
        """DatasetConfig.revision survives to_dict/from_dict roundtrip."""
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="depth-estimation",
            dataset=DatasetConfig(
                path="sayakpaul/nyu_depth_v2",
                revision="refs/convert/parquet",
            ),
        )
        restored = WinMLEvaluationConfig.from_dict(config.to_dict())
        assert restored.dataset.revision == "refs/convert/parquet"

    def test_config_roundtrip_preserves_runtime_backend(self):
        config = WinMLEvaluationConfig(
            model_path="model.onnx",
            runtime="winml-runtime",
            backend="ort",
        )

        restored = WinMLEvaluationConfig.from_dict(config.to_dict())

        assert restored.backend == "ort"

    def test_dataset_config_revision_default_is_none(self):
        """Revision defaults to None when not specified."""
        ds = DatasetConfig(path="some-dataset")
        assert ds.revision is None
        assert "revision" not in ds.to_dict()

    def test_input_data_default_is_none(self):
        """input_data defaults to None and is omitted from to_dict."""
        config = WinMLEvaluationConfig(model_id="test/model")
        assert config.input_data is None
        assert "input_data" not in config.to_dict()

    def test_config_roundtrip_preserves_input_data(self):
        """input_data survives to_dict/from_dict roundtrip."""
        config = WinMLEvaluationConfig(
            model_path="cand.onnx",
            input_data="inputs.npz",
            mode="compare",
        )
        restored = WinMLEvaluationConfig.from_dict(config.to_dict())
        assert restored.input_data == "inputs.npz"

    def test_config_roundtrip_preserves_cache_controls(self):
        config = WinMLEvaluationConfig(
            model_id="test/model",
            runtime="winml-runtime",
            use_cache=False,
            rebuild=True,
        )
        serialized = config.to_dict()
        restored = WinMLEvaluationConfig.from_dict(serialized)

        assert serialized["use_cache"] is False
        assert serialized["rebuild"] is True
        assert restored.use_cache is False
        assert restored.rebuild is True

    def test_default_cache_controls_are_serialized(self):
        serialized = WinMLEvaluationConfig(model_id="test/model").to_dict()

        assert serialized["use_cache"] is True
        assert serialized["rebuild"] is False

    def test_reference_path_default_is_none(self):
        """reference_path defaults to None and is omitted from to_dict."""
        config = WinMLEvaluationConfig(model_id="test/model")
        assert config.reference_path is None
        assert "reference_path" not in config.to_dict()

    def test_config_roundtrip_preserves_reference_path(self):
        """reference_path survives to_dict/from_dict roundtrip."""
        config = WinMLEvaluationConfig(
            model_path="cand.onnx",
            reference_path="ref.onnx",
            reference_device="gpu",
            reference_device_luid="0x00000000_0x00000002",
            reference_ep="dml",
            mode="compare",
        )
        serialized = config.to_dict()
        restored = WinMLEvaluationConfig.from_dict(serialized)
        assert restored.reference_path == "ref.onnx"
        assert serialized["reference_device"] == "gpu"
        assert serialized["reference_device_luid"] == "0x00000000_0x00000002"
        assert serialized["reference_ep"] == "dml"
        assert restored.reference_device == "gpu"
        assert restored.reference_device_luid == "0x00000000_0x00000002"
        assert restored.reference_ep == "dml"
        assert restored.mode == "compare"

    def test_reference_environment_defaults_to_cpu(self):
        config = WinMLEvaluationConfig(
            model_path="cand.onnx",
            reference_path="ref.onnx",
            mode="compare",
        )

        assert config.reference_device == "cpu"
        assert config.reference_device_luid is None
        assert config.reference_ep is None
        assert config.to_dict()["reference_device"] == "cpu"
        assert "reference_ep" not in config.to_dict()

    def test_eval_result_to_dict(self):
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="imagenet-1k"),
        )
        result = EvalResult(config=config, metrics={"accuracy": 0.9})
        d = result.to_dict()
        assert d["metrics"]["accuracy"] == 0.9
        assert d["dataset"]["path"] == "imagenet-1k"

    def test_eval_result_num_samples_overrides_dataset_samples(self):
        """num_samples surfaces the effective count in to_dict without mutating config."""
        config = WinMLEvaluationConfig(
            model_path="cand.onnx",
            model_id="test/model",
            mode="compare",
            input_data="inputs.npz",
        )
        result = EvalResult(config=config, metrics={}, num_samples=2)
        d = result.to_dict()
        assert d["dataset"]["samples"] == 2
        # The config itself is untouched (still the default).
        assert config.dataset.samples == 100

    def test_eval_result_num_samples_defaults_to_config(self):
        """Without num_samples, to_dict keeps the config's dataset samples."""
        config = WinMLEvaluationConfig(
            model_id="test/model",
            dataset=DatasetConfig(path="imagenet-1k", samples=33),
        )
        result = EvalResult(config=config, metrics={})
        assert result.to_dict()["dataset"]["samples"] == 33


class TestResolveTask:
    """Tests for _resolve_task."""

    def test_explicit_task(self):
        from winml.modelkit.eval.evaluate import _resolve_task

        config = WinMLEvaluationConfig(task="image-classification")
        assert _resolve_task(config) == "image-classification"

    def test_no_model_id_raises(self):
        from winml.modelkit.eval.evaluate import _resolve_task

        with pytest.raises(ValueError, match="Cannot infer task"):
            _resolve_task(WinMLEvaluationConfig())

    def test_infer_from_model_id(self):
        from winml.modelkit.eval.evaluate import _resolve_task

        fake_hf_config = MagicMock()
        fake_resolution = MagicMock()
        fake_resolution.task = "image-classification"
        config = WinMLEvaluationConfig(model_id="microsoft/resnet-50")
        with (
            patch(
                "winml.modelkit.loader.load_hf_config",
                return_value=fake_hf_config,
            ),
            patch(
                "winml.modelkit.loader.resolution.resolve_task",
                return_value=fake_resolution,
            ),
        ):
            assert _resolve_task(config) == "image-classification"

    def test_infer_threads_trust_remote_code(self):
        from winml.modelkit.eval.evaluate import _resolve_task

        fake_resolution = MagicMock(task="image-classification")
        config = WinMLEvaluationConfig(
            model_id="custom/model",
            trust_remote_code=True,
        )
        with (
            patch(
                "winml.modelkit.loader.load_hf_config",
                return_value=MagicMock(),
            ) as load_config,
            patch(
                "winml.modelkit.loader.resolution.resolve_task",
                return_value=fake_resolution,
            ),
        ):
            assert _resolve_task(config) == "image-classification"

        assert load_config.call_args.kwargs["trust_remote_code"] is True

    def test_explicit_feature_extraction_preserved_verbatim(self):
        """Explicit --task is surfaced verbatim (explicit means explicit).

        The old reverse io_config upgrade (feature-extraction -> image-feature-extraction
        for vision models) is intentionally gone: per the canonical rule, a vision
        model's task is image-feature-extraction, so an explicit feature-extraction is
        out-of-domain and is not silently rewritten.
        """
        from winml.modelkit.eval.evaluate import _resolve_task

        config = WinMLEvaluationConfig(model_id="facebook/dinov2-base", task="feature-extraction")
        # feature-extraction is itself a registered (text) evaluator key, so resolution
        # returns it as-is; a vision model would then fail downstream at eval-run.
        assert _resolve_task(config) == "feature-extraction"

    def test_auto_detect_vision_feature_model_resolves_image_feature_extraction(self):
        """Auto-detect (no --task) for a vision embedding model resolves the
        modality-aware image-feature-extraction via resolve_task — the source-level
        fix for #778 that replaces the reverse io_config reconstruction."""
        from winml.modelkit.eval.evaluate import _resolve_task

        fake_resolution = MagicMock()
        fake_resolution.task = "image-feature-extraction"
        config = WinMLEvaluationConfig(model_id="facebook/dinov2-base")  # no explicit task
        with (
            patch("winml.modelkit.loader.load_hf_config", return_value=MagicMock()),
            patch(
                "winml.modelkit.loader.resolution.resolve_task",
                return_value=fake_resolution,
            ),
        ):
            assert _resolve_task(config) == "image-feature-extraction"


class TestGetEvaluatorClass:
    """Tests for get_evaluator_class registry lookup."""

    def test_registered_task_returns_class(self):
        from winml.modelkit.eval import WinMLEvaluationConfig, WinMLEvaluator, get_evaluator_class
        from winml.modelkit.eval.evaluate import _EVALUATOR_REGISTRY

        # _EVALUATOR_REGISTRY stores "module_path:ClassName" strings so that
        # selecting one task does not eagerly import unrelated heavy
        # evaluators (e.g. fill-mask, zero-shot-classification, which pull
        # torch + transformers). Verify each entry resolves to a real
        # WinMLEvaluator subclass.
        for task, spec in _EVALUATOR_REGISTRY.items():
            assert isinstance(spec, str) and ":" in spec, (
                f"Registry value for {task!r} must be a 'module:Class' string."
            )
            cls = get_evaluator_class(WinMLEvaluationConfig(task=task))
            assert isinstance(cls, type)
            # Task evaluators inherit from WinMLEvaluator; "compare-tensor"
            # is a non-task entry (TensorSimilarityEvaluator) with its own
            # shape and is exempt from the base-class check.
            if task != "compare-tensor":
                assert issubclass(cls, WinMLEvaluator)
            # The resolved class must match the qualified name in the spec.
            module_path, class_name = spec.rsplit(":", 1)
            assert cls.__module__ == module_path
            assert cls.__name__ == class_name

    def test_text_classification_still_uses_classification_evaluator(self) -> None:
        from winml.modelkit.eval import WinMLEvaluationConfig, get_evaluator_class

        cls = get_evaluator_class(WinMLEvaluationConfig(task="text-classification"))
        assert cls.__name__ == "WinMLTextClassificationEvaluator"

    def test_unsupported_task_raises_value_error(self):
        from winml.modelkit.eval import WinMLEvaluationConfig, get_evaluator_class

        with pytest.raises(ValueError, match="not supported by `winml eval`"):
            get_evaluator_class(WinMLEvaluationConfig(task="made-up-task"))

    def test_evaluator_registry_matches_schema_tasks(self):
        from winml.modelkit.eval.evaluate import _EVALUATOR_REGISTRY
        from winml.modelkit.utils.eval_utils import TASK_SCHEMAS

        # "compare-tensor" is a non-task evaluator entry (no labeled-dataset
        # schema); exclude it from the task<->schema equivalence check.
        assert set(_EVALUATOR_REGISTRY) - {"compare-tensor"} == set(TASK_SCHEMAS)


class TestEvaluate:
    """Tests for evaluate() entry point."""

    def test_pytorch_runtime_rejects_device_luid(self):
        """evaluate() rejects adapter selection that PyTorch cannot honor."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(
            runtime="pytorch",
            model_id="test/model",
            task="image-classification",
            device="gpu",
            device_luid="0x00000000_0x00000001",
            dataset=DatasetConfig(path="imagenet-1k"),
        )

        with pytest.raises(
            ValueError,
            match=r"PyTorch runtime cannot use WinML-only configuration: device_luid",
        ):
            eval_mod.evaluate(config)

    def test_invalid_mode_raises(self):
        """evaluate() rejects unknown mode values with a clear error."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(model_id="test/model", task="feature-extraction")
        config.mode = "hf"  # bypass dataclass type hint

        with pytest.raises(ValueError, match="Invalid mode"):
            eval_mod.evaluate(config)

    def test_none_mode_normalizes_to_onnx(self):
        """evaluate() treats mode=None as the default onnx mode."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="imagenet-1k"),
        )
        config.mode = None  # bypass dataclass type hint

        evaluator = MagicMock()
        evaluator.compute.return_value = {"accuracy": 1.0}
        with (
            patch.object(eval_mod, "load_model", return_value=MagicMock()),
            patch.object(eval_mod, "get_evaluator_class", return_value=lambda *_a, **_k: evaluator),
        ):
            result = eval_mod.evaluate(config)
        assert result.config.mode == "onnx"

    @pytest.mark.parametrize(
        "model_path,runtime,task",
        [
            ("cand.onnx", "winml-ort", "image-classification"),
            ("cand.mlir", "winml-runtime", "text-generation"),
        ],
    )
    def test_onnx_compare_ignores_explicit_task_and_skips_resolution(
        self,
        model_path,
        runtime,
        task,
    ):
        """Two-ONNX compare preserves all raw outputs by clearing the task."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(
            model_path=model_path,
            runtime=runtime,
            reference_path="ref.onnx",
            mode="compare",
            task=task,
        )

        evaluator = MagicMock()
        evaluator.compute.return_value = {"cosine_mean": {"logits": 1.0}}
        candidate = MagicMock()
        evaluator_factory = MagicMock(return_value=evaluator)
        with (
            patch.object(
                eval_mod,
                "_resolve_task",
                side_effect=AssertionError("task resolution must be skipped"),
            ),
            patch.object(
                eval_mod,
                "load_model",
                return_value=candidate,
            ) as load_model,
            patch.object(eval_mod, "get_evaluator_class", return_value=evaluator_factory),
        ):
            result = eval_mod.evaluate(config)

        assert result.config.mode == "compare"
        assert result.config.task is None
        assert result.metrics == {"cosine_mean": {"logits": 1.0}}
        load_model.assert_called_once_with(result.config)
        evaluator_factory.assert_called_once_with(result.config, candidate)

    @pytest.mark.parametrize("suffix", [".mlir", ".MLIR"])
    def test_from_mlir_rejects_text_generation_before_wrapper_creation(self, suffix):
        from winml.modelkit.models import WinMLAutoModel

        with (
            patch("winml.modelkit.models.auto.get_winml_class") as get_winml_class,
            pytest.raises(ValueError, match="from_mlir does not support task='text-generation'"),
        ):
            WinMLAutoModel.from_mlir(
                f"model{suffix}",
                ep_device=MagicMock(),
                task="text-generation",
            )
        get_winml_class.assert_not_called()

    def test_no_dataset_no_default_raises(self):
        """Tasks without a default dataset raise ValueError."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        task_without_default = next(
            t
            for t in ["image-segmentation", "next-sentence-prediction", "image-to-text"]
            if t in eval_mod._EVALUATOR_REGISTRY and t not in eval_mod._DEFAULT_DATASETS
        )

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task=task_without_default,
        )

        with (
            patch.object(eval_mod, "load_model", return_value=MagicMock()),
            pytest.raises(ValueError, match="No dataset provided"),
        ):
            eval_mod.evaluate(config)

    def test_evaluate_does_not_mutate_caller_config(self):
        """evaluate() must not modify the caller's config object."""
        import importlib
        import sys
        from dataclasses import asdict

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task=None,
            dataset=DatasetConfig(path="some/dataset"),
        )
        original = asdict(config)

        mock_evaluator = MagicMock()
        mock_evaluator.compute.return_value = {"accuracy": 0.8}

        with (
            patch.object(eval_mod, "_resolve_task", return_value="text-classification"),
            patch.object(eval_mod, "load_model", return_value=MagicMock()),
            # _EVALUATOR_REGISTRY now stores "module:Class" strings; patch the
            # public resolver instead of injecting a callable into the dict.
            patch.object(
                eval_mod,
                "get_evaluator_class",
                return_value=lambda *a: mock_evaluator,
            ),
        ):
            eval_mod.evaluate(config)

        assert asdict(config) == original, "evaluate() mutated the caller's config"

    def test_prints_config_before_model_load_failure(self):
        """Users should see the effective config even when model loading fails."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        calls = []
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="test-dataset"),
        )

        def fake_print_config(_config):
            calls.append("print")

        def fake_load_model(_config):
            calls.append("load")
            raise RuntimeError("loader failed")

        with (
            patch.object(eval_mod, "print_config", side_effect=fake_print_config),
            patch.object(eval_mod, "load_model", side_effect=fake_load_model),
            pytest.raises(ValueError) as exc_info,
        ):
            eval_mod.evaluate(config)

        assert calls == ["print", "load"]
        assert "Failed to load model 'test/model'" in str(exc_info.value)
        assert "expected model inputs" not in str(exc_info.value)

    def test_metric_runtime_error_propagates_without_schema_hint(self):
        """Internal evaluator failures should not be relabeled as schema issues."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        class FailingEvaluator:
            def __init__(self, _config, _model):
                pass

            def compute(self):
                raise RuntimeError("internal evaluator failure")

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="test-dataset"),
        )

        with (
            patch.object(eval_mod, "print_config", return_value=None),
            patch.object(eval_mod, "load_model", return_value=object()),
            patch.object(eval_mod, "get_evaluator_class", return_value=FailingEvaluator),
            pytest.raises(RuntimeError, match="internal evaluator failure"),
        ):
            eval_mod.evaluate(config)

    def test_metric_data_shape_errors_keep_schema_hint(self):
        """Known data-shape exceptions still get a concise schema hint."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        class FailingEvaluator:
            def __init__(self, _config, _model):
                pass

            def compute(self):
                raise KeyError("label")

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="test-dataset"),
        )

        with (
            patch.object(eval_mod, "print_config", return_value=None),
            patch.object(eval_mod, "load_model", return_value=object()),
            patch.object(eval_mod, "get_evaluator_class", return_value=FailingEvaluator),
            pytest.raises(ValueError, match="expected schema") as exc_info,
        ):
            eval_mod.evaluate(config)

        assert isinstance(exc_info.value.__cause__, KeyError)


class TestWinMLEvaluator:
    """Tests for WinMLEvaluator base class."""

    @patch("datasets.load_dataset")
    def test_load_dataset_failure_wrapped_as_validation_error(self, mock_load_ds):
        """load_dataset failures surface as DatasetValidationError with dataset context."""
        from winml.modelkit.eval import WinMLEvaluator
        from winml.modelkit.utils.eval_utils import DatasetValidationError

        mock_load_ds.side_effect = ValueError(
            "Unknown split \"validation\". Should be one of ['train', 'val'].",
        )

        model = MagicMock()
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="detection-datasets/fashionpedia", split="validation"),
        )

        with pytest.raises(DatasetValidationError) as exc_info:
            WinMLEvaluator(config, model)

        msg = str(exc_info.value)
        assert "Failed to load dataset 'detection-datasets/fashionpedia'" in msg
        assert "split='validation'" in msg
        assert "Unknown split" in msg
        assert isinstance(exc_info.value.__cause__, ValueError)

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_samples_capped_when_exceeds_dataset_size(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """When requested samples exceed dataset size, select uses actual size."""
        from winml.modelkit.eval import WinMLEvaluator

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 50
        mock_ds.shuffle.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = None

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="test-dataset", samples=100),
        )

        ev = WinMLEvaluator(config, model)
        # dataset.select should use actual dataset size (50), not requested (100)
        mock_ds.select.assert_called_once_with(range(50))
        # config.dataset.samples should NOT be mutated
        assert ev.config.dataset.samples == 100

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_revision_passed_to_load_dataset(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """DatasetConfig.revision is forwarded to load_dataset()."""
        from winml.modelkit.eval import WinMLEvaluator

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 10
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()
        mock_hf_eval.return_value = MagicMock(compute=MagicMock(return_value={}))

        model = MagicMock()
        model.config.label2id = None

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(
                path="some/dataset",
                samples=5,
                revision="refs/convert/parquet",
            ),
        )

        WinMLEvaluator(config, model)

        mock_load_ds.assert_called_once()
        assert mock_load_ds.call_args.kwargs["revision"] == "refs/convert/parquet"

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_revision_defaults_to_none(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """When revision is unset, load_dataset receives revision=None."""
        from winml.modelkit.eval import WinMLEvaluator

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 10
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()
        mock_hf_eval.return_value = MagicMock(compute=MagicMock(return_value={}))

        model = MagicMock()
        model.config.label2id = None

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="some/dataset", samples=5),
        )

        WinMLEvaluator(config, model)

        mock_load_ds.assert_called_once()
        assert mock_load_ds.call_args.kwargs["revision"] is None

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_from_disk")
    def test_local_dataset_dict_uses_requested_split(
        self,
        mock_load_from_disk,
        mock_pipeline,
        mock_hf_eval,
        tmp_path,
    ):
        from winml.modelkit.eval import WinMLEvaluator

        local_dir = tmp_path / "fixture"
        local_dir.mkdir()

        dev_ds = MagicMock()
        dev_ds.__len__ = lambda self: 3
        dev_ds.shuffle.return_value = dev_ds
        dev_ds.select.return_value = dev_ds
        dev_ds.column_names = ["image", "label"]

        train_ds = MagicMock()
        train_ds.__len__ = lambda self: 5
        train_ds.shuffle.return_value = train_ds
        train_ds.select.return_value = train_ds
        train_ds.column_names = ["image", "label"]

        mock_load_from_disk.return_value = {"train": train_ds, "dev": dev_ds}
        mock_pipeline.return_value = MagicMock()
        mock_hf_eval.return_value = MagicMock(compute=MagicMock(return_value={}))

        model = MagicMock()
        model.config.label2id = None

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path=str(local_dir), split="dev", samples=2),
        )

        WinMLEvaluator(config, model)

        dev_ds.select.assert_called_once_with(range(2))
        train_ds.select.assert_not_called()

    @patch("datasets.load_from_disk")
    def test_local_dataset_dict_missing_split_raises(
        self,
        mock_load_from_disk,
        tmp_path,
    ):
        from winml.modelkit.eval import WinMLEvaluator
        from winml.modelkit.utils.eval_utils import DatasetValidationError

        local_dir = tmp_path / "fixture"
        local_dir.mkdir()

        mock_load_from_disk.return_value = {"train": MagicMock()}

        model = MagicMock()
        model.config.label2id = None
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path=str(local_dir), split="dev", samples=1),
        )

        with pytest.raises(DatasetValidationError, match="has splits"):
            WinMLEvaluator(config, model)

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_compute_calls_hf_evaluator(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        from winml.modelkit.eval import WinMLEvaluator

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {"accuracy": 0.9}
        # Give the mock compute() a signature that includes label_mapping
        # so our inspect-based check finds and passes it
        import inspect

        def _fake_compute(
            *,
            model_or_pipeline=None,
            data=None,
            label_mapping=None,
            **kw,
        ):
            return {"accuracy": 0.9}

        mock_eval_inst.compute = MagicMock(
            side_effect=_fake_compute,
            __signature__=inspect.signature(_fake_compute),
        )
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = {"cat": 0, "dog": 1}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=DatasetConfig(path="test-dataset", samples=10),
        )

        ev = WinMLEvaluator(config, model)
        metrics = ev.compute()

        mock_hf_eval.assert_called_once_with("image-classification")
        call_kwargs = mock_eval_inst.compute.call_args[1]
        assert call_kwargs["label_mapping"] == {"cat": 0, "dog": 1}
        assert metrics["accuracy"] == 0.9

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_columns_mapping_passed(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        from winml.modelkit.eval import WinMLEvaluator

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()

        mock_eval_inst = MagicMock()
        # Give the mock compute() a **kwargs signature so inspect
        # doesn't strip our column overrides
        import inspect

        def _fake_compute(**kw):
            return {"accuracy": 0.5}

        mock_eval_inst.compute = MagicMock(
            side_effect=_fake_compute,
            __signature__=inspect.signature(_fake_compute),
        )
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = None

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="text-classification",
            dataset=DatasetConfig(
                path="nyu-mll/glue",
                name="mrpc",
                columns_mapping={"input_column": "sentence1", "second_input_column": "sentence2"},
            ),
        )

        WinMLEvaluator(config, model).compute()

        call = mock_eval_inst.compute.call_args
        assert call[1]["input_column"] == "sentence1"
        assert call[1]["second_input_column"] == "sentence2"


class TestSequenceClassificationEvaluator:
    """Tests for text classification evaluator padding."""

    @patch("evaluate.evaluator")
    @patch("winml.modelkit.inference.pipeline.create_pipeline")
    @patch("datasets.load_dataset")
    def test_sets_padding_for_text_model(
        self,
        mock_load_ds,
        mock_create_pipeline,
        mock_hf_eval,
    ):
        from winml.modelkit.eval import (
            WinMLTextClassificationEvaluator,
        )

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = MagicMock()
        mock_pipe._preprocess_params = {}
        mock_create_pipeline.return_value = mock_pipe

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {"accuracy": 0.9}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = {}
        model.io_config = {"input_shapes": [[1, 512], [1, 512], [1, 512]]}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="text-classification",
            dataset=DatasetConfig(path="nyu-mll/glue", name="mrpc"),
        )

        WinMLTextClassificationEvaluator(config, model).compute()

        assert mock_pipe._preprocess_params["padding"] == "max_length"
        assert mock_pipe._preprocess_params["max_length"] == 512
        assert mock_pipe._preprocess_params["truncation"] is True

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_no_padding_without_tokenizer(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        from winml.modelkit.eval import (
            WinMLTextClassificationEvaluator,
        )

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = None
        mock_pipe._preprocess_params = {}
        mock_pipeline.return_value = mock_pipe

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = None
        model.io_config = {"input_shapes": [[1, 512]]}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="text-classification",
            dataset=DatasetConfig(path="nyu-mll/glue"),
        )

        WinMLTextClassificationEvaluator(config, model).compute()

        assert "padding" not in mock_pipe._preprocess_params


class TestTokenClassificationEvaluator:
    """Tests for token classification evaluator padding."""

    @patch("evaluate.evaluator")
    @patch("winml.modelkit.inference.pipeline.create_pipeline")
    @patch("datasets.load_dataset")
    def test_sets_tokenizer_params_nesting(
        self,
        mock_load_ds,
        mock_create_pipeline,
        mock_hf_eval,
    ):
        """Padding is set via tokenizer_params dict, not top-level."""
        from winml.modelkit.eval import (
            WinMLTokenClassificationEvaluator,
        )

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = MagicMock()
        mock_pipe._preprocess_params = {}
        mock_create_pipeline.return_value = mock_pipe

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {"f1": 0.85}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = {"O": 0, "B-PER": 1}
        model.io_config = {"input_shapes": [[1, 128], [1, 128], [1, 128]]}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="token-classification",
            dataset=DatasetConfig(path="conll2003"),
        )

        WinMLTokenClassificationEvaluator(config, model).compute()

        tok_params = mock_pipe._preprocess_params["tokenizer_params"]
        assert tok_params["padding"] == "max_length"
        assert tok_params["max_length"] == 128
        assert mock_pipe._preprocess_params["truncation"] is True
        assert mock_pipe.tokenizer.model_max_length == 128

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_no_padding_without_tokenizer(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """No tokenizer → no padding config."""
        from winml.modelkit.eval import (
            WinMLTokenClassificationEvaluator,
        )

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = None
        mock_pipe._preprocess_params = {}
        mock_pipeline.return_value = mock_pipe

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = None
        model.io_config = {"input_shapes": [[1, 128]]}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="token-classification",
            dataset=DatasetConfig(path="conll2003"),
        )

        WinMLTokenClassificationEvaluator(config, model).compute()

        assert "tokenizer_params" not in mock_pipe._preprocess_params

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_no_padding_without_input_shapes(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """Missing input_shapes in io_config → no padding config."""
        from winml.modelkit.eval import (
            WinMLTokenClassificationEvaluator,
        )

        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 1000
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = MagicMock()
        mock_pipe._preprocess_params = {}
        mock_pipeline.return_value = mock_pipe

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {}
        mock_hf_eval.return_value = mock_eval_inst

        model = MagicMock()
        model.config.label2id = None
        model.io_config = {}

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="token-classification",
            dataset=DatasetConfig(path="conll2003"),
        )

        WinMLTokenClassificationEvaluator(config, model).compute()

        assert "tokenizer_params" not in mock_pipe._preprocess_params


class TestEvalCli:
    """Tests for CLI option mapping."""

    def test_cli_maps_options_to_config(self):
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        with patch("winml.modelkit.eval.evaluate") as mock_evaluate:
            mock_evaluate.return_value = EvalResult(
                config=WinMLEvaluationConfig(),
                metrics={},
            )
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "test/model",
                    "--dataset",
                    "imagenet-1k",
                    "--task",
                    "image-classification",
                    "--samples",
                    "10",
                    "--split",
                    "test",
                    "--device",
                    "npu",
                    "--column",
                    "input_column=img",
                    "--column",
                    "label_column=lbl",
                ],
                catch_exceptions=False,
            )

            assert result.exit_code == 0, result.output
            config = mock_evaluate.call_args[0][0]
            assert config.model_id == "test/model"
            assert config.dataset.path == "imagenet-1k"
            assert config.dataset.columns_mapping == {
                "input_column": "img",
                "label_column": "lbl",
            }

    def test_cli_onnx_model_path(self, tmp_path):
        from winml.modelkit.commands.eval import eval as eval_cmd

        onnx_file = tmp_path / "model.onnx"
        onnx_file.touch()

        runner = CliRunner()
        with patch("winml.modelkit.eval.evaluate") as mock_evaluate:
            mock_evaluate.return_value = EvalResult(
                config=WinMLEvaluationConfig(),
                metrics={},
            )
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    str(onnx_file),
                    "--model-id",
                    "test/model",
                    "--dataset",
                    "imagenet-1k",
                ],
                catch_exceptions=False,
            )

            assert result.exit_code == 0, result.output
            config = mock_evaluate.call_args[0][0]
            assert config.model_path == str(onnx_file)
            assert config.model_id == "test/model"

    def test_cli_missing_onnx_file_raises(self, tmp_path):
        """Passing a non-existent .onnx path must error, not silently fall back."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        missing = tmp_path / "nonexistent.onnx"

        runner = CliRunner()
        result = runner.invoke(
            eval_cmd,
            [
                "-m",
                str(missing),
                "--model-id",
                "test/model",
                "--dataset",
                "imagenet-1k",
            ],
        )

        assert result.exit_code != 0
        assert "ONNX file not found" in result.output

    def test_cli_no_model_raises(self):
        """Running without -m or --model-id must error early."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        result = runner.invoke(eval_cmd, ["--dataset", "imagenet-1k"])

        assert result.exit_code != 0
        assert "model is required" in result.output.lower()

    def test_cli_onnx_without_model_id_raises(self, tmp_path):
        """Using an ONNX file without --model-id must error early."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        onnx_file = tmp_path / "model.onnx"
        onnx_file.touch()

        runner = CliRunner()
        result = runner.invoke(
            eval_cmd,
            [
                "-m",
                str(onnx_file),
                "--dataset",
                "imagenet-1k",
            ],
        )

        assert result.exit_code != 0
        assert "--model-id is required" in result.output.lower()

    def test_cli_bad_column_format_raises(self):
        """--column without '=' must error."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        result = runner.invoke(
            eval_cmd,
            [
                "-m",
                "test/model",
                "--column",
                "bad_format",
            ],
        )

        assert result.exit_code != 0
        assert "key=value" in result.output.lower()

    def test_cli_evaluate_exception_shown_to_user(self):
        """Exceptions from evaluate() must surface to the user."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        with patch("winml.modelkit.eval.evaluate", side_effect=RuntimeError("broken model")):
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "test/model",
                    "--dataset",
                    "imagenet-1k",
                ],
            )

        assert result.exit_code != 0
        assert "broken model" in result.output

    def test_cli_ep_passed_through(self):
        """`--ep <name>` must propagate to WinMLEvaluationConfig.ep."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        with (
            patch(
                "winml.modelkit.session.resolve_device",
                return_value=EPDeviceTarget(ep="auto", device="npu"),
            ),
            patch("winml.modelkit.eval.evaluate") as mock_evaluate,
        ):
            mock_evaluate.return_value = EvalResult(
                config=WinMLEvaluationConfig(),
                metrics={},
            )
            result = runner.invoke(
                eval_cmd,
                ["-m", "test/model", "--dataset", "imagenet-1k", "--ep", "qnn"],
                catch_exceptions=False,
            )

            assert result.exit_code == 0, result.output
            config = mock_evaluate.call_args[0][0]
            assert config.ep == "qnn"

    def test_cli_ep_invalid_value_rejected(self):
        """Unknown --ep value must be rejected by Click Choice validation."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        runner = CliRunner()
        result = runner.invoke(
            eval_cmd,
            ["-m", "test/model", "--dataset", "imagenet-1k", "--ep", "bogus_ep"],
        )
        assert result.exit_code != 0
        assert "bogus_ep" in result.output.lower() or "invalid" in result.output.lower()

    def test_cli_ep_from_build_config(self, tmp_path):
        """When --ep is omitted, ep is read from raw build-config JSON."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        config_file = tmp_path / "build.json"
        config_file.write_text('{"compile": {"execution_provider": "dml"}}')

        runner = CliRunner()
        with (
            patch(
                "winml.modelkit.session.resolve_device",
                return_value=EPDeviceTarget(ep="auto", device="gpu"),
            ),
            patch("winml.modelkit.eval.evaluate") as mock_evaluate,
        ):
            mock_evaluate.return_value = EvalResult(
                config=WinMLEvaluationConfig(),
                metrics={},
            )
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "test/model",
                    "--dataset",
                    "imagenet-1k",
                    "--config",
                    str(config_file),
                ],
                catch_exceptions=False,
            )

            assert result.exit_code == 0, result.output
            config = mock_evaluate.call_args[0][0]
            assert config.ep == "dml"

    def test_cli_ep_overrides_build_config(self, tmp_path):
        """Explicit --ep on the CLI must take precedence over build config value."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        config_file = tmp_path / "build.json"
        config_file.write_text('{"compile": {"execution_provider": "dml"}}')

        runner = CliRunner()
        with (
            patch(
                "winml.modelkit.session.resolve_device",
                return_value=EPDeviceTarget(ep="auto", device="npu"),
            ),
            patch("winml.modelkit.eval.evaluate") as mock_evaluate,
        ):
            mock_evaluate.return_value = EvalResult(
                config=WinMLEvaluationConfig(),
                metrics={},
            )
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "test/model",
                    "--dataset",
                    "imagenet-1k",
                    "--config",
                    str(config_file),
                    "--ep",
                    "qnn",
                ],
                catch_exceptions=False,
            )

            assert result.exit_code == 0, result.output
            config = mock_evaluate.call_args[0][0]
            assert config.ep == "qnn"


class TestBuildEvalResultEpField:
    """Tests for build_eval_result handling of the optional `ep` field."""

    @staticmethod
    def _load_reporter():
        """Load scripts/e2e_eval/utils/reporter.py via importlib (not on sys.path)."""
        import importlib.util
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        utils_dir = repo_root / "scripts" / "e2e_eval" / "utils"

        # Pre-load the sibling module reporter.py imports relatively.
        if "_e2e_classifier" not in sys.modules:
            spec_c = importlib.util.spec_from_file_location(
                "_e2e_classifier", utils_dir / "classifier.py"
            )
            mod_c = importlib.util.module_from_spec(spec_c)
            sys.modules["_e2e_classifier"] = mod_c
            spec_c.loader.exec_module(mod_c)

        # Stub the relative import target so reporter.py's `from .classifier ...` works.
        pkg_name = "_e2e_reporter_pkg"
        if pkg_name not in sys.modules:
            pkg = type(sys)(pkg_name)
            pkg.__path__ = [str(utils_dir)]
            sys.modules[pkg_name] = pkg
            sys.modules[f"{pkg_name}.classifier"] = sys.modules["_e2e_classifier"]

        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.reporter", utils_dir / "reporter.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _make_entry(self):
        entry = MagicMock()
        entry.hf_id = "test/model"
        entry.task = "image-classification"
        entry.model_type = "resnet"
        entry.group = "Test"
        entry.priority = "P0"
        return entry

    def test_ep_omitted_when_none(self):
        reporter = self._load_reporter()

        result = reporter.build_eval_result(
            entry=self._make_entry(),
            perf_proc=None,
            device="cpu",
            eval_types_run=["accuracy"],
            accuracy_result=None,
            ep=None,
        )
        assert "ep" not in result

    def test_ep_present_when_provided(self):
        reporter = self._load_reporter()

        result = reporter.build_eval_result(
            entry=self._make_entry(),
            perf_proc=None,
            device="npu",
            eval_types_run=["accuracy"],
            accuracy_result=None,
            ep="qnn",
        )
        assert result["ep"] == "qnn"

    def test_sanitize_fn_preserves_raw_perf_output(self):
        reporter = self._load_reporter()

        perf_proc = {
            "exit_code": 0,
            "stdout": "Latency (ms): 12.5\nThroughput: 80 samples/sec\nsome error line",
            "stderr": "warning: device busy",
            "elapsed": 5.0,
            "timeout": False,
            "command": "winml perf",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }

        def strip_perf(text: str) -> str:
            return "\n".join(
                line
                for line in text.splitlines()
                if "latency" not in line.lower() and "throughput" not in line.lower()
            )

        result = reporter.build_eval_result(
            entry=self._make_entry(),
            perf_proc=perf_proc,
            device="cpu",
            eval_types_run=["perf"],
            accuracy_result=None,
            ep=None,
            sanitize_fn=strip_perf,
        )

        perf = result["perf"]
        # sanitized output should not contain latency/throughput lines
        assert "Latency" not in perf["stdout_output"]
        assert "Throughput" not in perf["stdout_output"]
        # raw output preserves the original perf data
        assert "Latency (ms): 12.5" in perf["raw_stdout"]
        assert "Throughput: 80 samples/sec" in perf["raw_stdout"]
        assert perf["raw_stderr"] == "warning: device busy"


class TestDefaultDatasetImmutability:
    """Tests that module-level _DEFAULT_DATASETS are not corrupted."""

    @patch("evaluate.evaluator")
    @patch("transformers.pipeline")
    @patch("datasets.load_dataset")
    def test_caller_dataset_not_mutated(
        self,
        mock_load_ds,
        mock_pipeline,
        mock_hf_eval,
    ):
        """evaluate() must not mutate the caller's DatasetConfig."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        # Dataset with fewer samples than requested
        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 30
        mock_ds.shuffle.return_value = mock_ds
        mock_ds.select.return_value = mock_ds
        mock_load_ds.return_value = mock_ds
        mock_pipeline.return_value = MagicMock()

        mock_eval_inst = MagicMock()
        mock_eval_inst.compute.return_value = {"accuracy": 0.7}
        mock_hf_eval.return_value = mock_eval_inst

        caller_dataset = DatasetConfig(path="my-dataset", samples=100)
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            dataset=caller_dataset,
        )

        with patch.object(eval_mod, "load_model", return_value=MagicMock()):
            eval_mod.evaluate(config)

        # Caller's dataset must be untouched (full dataclass state)
        from dataclasses import asdict

        assert asdict(caller_dataset) == asdict(
            DatasetConfig(path="my-dataset", samples=100),
        ), "Caller's DatasetConfig was mutated"


class TestLoadModel:
    """Tests for load_model."""

    @pytest.fixture(autouse=True)
    def _mock_resolve_device(self):
        """Mock resolve_device + auto_device so unit tests don't hit live EP registry."""
        from winml.modelkit.session import EPDeviceTarget

        fake_cpu = EPDeviceTarget(ep="CPUExecutionProvider", device="cpu")
        with (
            patch(
                "winml.modelkit.session.resolve_device",
                return_value=fake_cpu,
            ),
            patch("winml.modelkit.session.WinMLEPRegistry") as mock_reg,
        ):
            mock_reg.instance.return_value.auto_device.return_value = MagicMock()
            yield

    def test_load_model_no_model_id_raises(self):
        """load_model raises ValueError when model_id is None."""
        from winml.modelkit.eval.evaluate import load_model

        config = WinMLEvaluationConfig(model_id=None)
        with pytest.raises(ValueError, match="model_id is required"):
            load_model(config)

    def test_load_model_from_pretrained(self):
        """When no model_path, calls from_pretrained."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_model = MagicMock()
        mock_auto = MagicMock()
        mock_auto.from_pretrained.return_value = mock_model

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device="cpu",
        )

        with patch.dict(
            "sys.modules",
            {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
        ):
            result = eval_mod.load_model(config)

        mock_auto.from_pretrained.assert_called_once()
        call_args = mock_auto.from_pretrained.call_args
        # load_model passes a WinMLEPDevice as the 2nd positional arg.
        assert call_args.args[0] == "test/model"
        # The mock auto_device returns a MagicMock — just confirm it landed.
        assert call_args.args[1] is not None
        assert call_args.kwargs["task"] == "image-classification"
        # No --shape-config / export overrides -> both default to None.
        assert call_args.kwargs["shape_config"] is None
        assert call_args.kwargs["config"] is None
        assert call_args.kwargs["use_cache"] is True
        assert call_args.kwargs["force_rebuild"] is False
        assert result is mock_model

    def test_load_model_selects_device_luid(self):
        """The candidate device LUID is forwarded to registry selection."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device="gpu",
            ep="dml",
            device_luid="0x00000000_0x00000001",
        )
        mock_auto = MagicMock()
        mock_auto.from_pretrained.return_value = MagicMock()

        with (
            patch.dict(
                "sys.modules",
                {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
            ),
            patch("winml.modelkit.session.WinMLEPRegistry") as mock_registry,
        ):
            mock_registry.instance.return_value.auto_device.return_value = MagicMock()
            eval_mod.load_model(config)

        mock_registry.instance.return_value.auto_device.assert_called_once()
        assert (
            mock_registry.instance.return_value.auto_device.call_args.kwargs["device_luid"]
            == config.device_luid
        )

    def test_load_onnx_without_model_id_returns_generic_winml_model(self):
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_model = MagicMock()
        mock_auto = MagicMock()
        mock_auto.from_onnx.return_value = mock_model
        config = WinMLEvaluationConfig(
            model_path="candidate.onnx",
            reference_path="reference.onnx",
            mode="compare",
            runtime="winml-runtime",
            backend="cgc",
            device="cpu",
        )

        with patch.dict(
            "sys.modules",
            {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
        ):
            result = eval_mod.load_model(config)

        assert result is mock_model
        mock_auto.from_onnx.assert_called_once()
        assert mock_auto.from_onnx.call_args.kwargs["hf_config"] is None
        assert mock_auto.from_onnx.call_args.kwargs["task"] is None
        assert mock_auto.from_onnx.call_args.kwargs["runtime"] == "winml-runtime"
        assert mock_auto.from_onnx.call_args.kwargs["skip_build"] is True

    def test_load_mlir_uses_runtime_model_loader(self):
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_model = MagicMock()
        mock_auto = MagicMock()
        mock_auto.from_mlir.return_value = mock_model
        config = WinMLEvaluationConfig(
            model_path="candidate.mlir",
            runtime="winml-runtime",
            task="text-generation",
            device="gpu",
        )

        with (
            patch.dict(
                "sys.modules",
                {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
            ),
            patch("winml.modelkit.session.runtime_session.import_runtime"),
        ):
            result = eval_mod.load_model(config)

        assert result is mock_model
        mock_auto.from_mlir.assert_called_once()
        assert mock_auto.from_mlir.call_args.kwargs["mlir_path"] == "candidate.mlir"
        assert mock_auto.from_mlir.call_args.kwargs["task"] == "text-generation"
        assert mock_auto.from_mlir.call_args.kwargs["runtime"] == "winml-runtime"

    def test_make_onnx_reference_config_uses_independent_environment(self):
        from winml.modelkit.eval.tensor_similarity_evaluator import (
            _make_reference_config,
        )

        config = WinMLEvaluationConfig(
            model_path="candidate.onnx",
            reference_path="reference.onnx",
            reference_device="gpu",
            reference_ep="dml",
            device_luid="0x00000000_0x00000001",
            reference_device_luid="0x00000000_0x00000002",
            mode="compare",
            runtime="winml-runtime",
            backend="cgc",
        )

        reference = _make_reference_config(config)

        assert reference.model_path == "reference.onnx"
        assert reference.model_id is None
        assert reference.reference_path is None
        assert reference.runtime == "winml-ort"
        assert reference.backend is None
        assert reference.device == "gpu"
        assert reference.device_luid == "0x00000000_0x00000002"
        assert reference.ep == "dml"
        assert reference.mode == "onnx"
        assert reference.skip_build is True

    def test_make_default_hf_reference_config_uses_native_defaults(self):
        from winml.modelkit.eval.tensor_similarity_evaluator import (
            _make_reference_config,
        )

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device_luid="0x00000000_0x00000001",
            mode="compare",
            runtime="winml-runtime",
            backend="cgc",
        )

        reference = _make_reference_config(config)

        assert reference.model_id == "test/model"
        assert reference.model_path is None
        assert reference.reference_path is None
        assert reference.runtime == "pytorch"
        assert reference.backend is None
        assert reference.device == "cpu"
        assert reference.device_luid is None
        assert reference.ep is None
        assert reference.precision == "auto"
        assert reference.mode == "onnx"

    def test_auto_target_retries_cpu_after_ort_runtime_failure(self, caplog):
        """An unusable auto-selected accelerator retries with the CPU EP."""
        import importlib
        import logging
        import sys

        from onnxruntime.capi.onnxruntime_pybind11_state import RuntimeException

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_model = MagicMock()
        mock_auto = MagicMock()
        mock_auto.from_pretrained.side_effect = [
            RuntimeException("accelerator session initialization failed"),
            mock_model,
        ]
        gpu_ep_device = MagicMock()
        gpu_ep_device.device.device_type = "GPU"
        gpu_ep_device.device.ep_name = "DmlExecutionProvider"
        cpu_ep_device = MagicMock()
        cpu_ep_device.device.device_type = "CPU"
        cpu_ep_device.device.ep_name = "CPUExecutionProvider"
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device="gpu",
        )
        config._auto_device_selected = True

        def resolve_target(
            target: EPDeviceTarget,
            *,
            backend: str | None = None,
        ) -> EPDeviceTarget:
            assert backend is None
            if target.device == "gpu":
                return EPDeviceTarget(ep="DmlExecutionProvider", device=target.device)
            return EPDeviceTarget(ep="CPUExecutionProvider", device="cpu")

        with (
            patch.dict(
                "sys.modules",
                {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
            ),
            patch("winml.modelkit.session.resolve_device", side_effect=resolve_target),
            patch("winml.modelkit.session.WinMLEPRegistry") as mock_registry,
            caplog.at_level(logging.WARNING),
        ):
            mock_registry.instance.return_value.auto_device.side_effect = [
                gpu_ep_device,
                cpu_ep_device,
            ]
            result = eval_mod.load_model(config)

        assert result is mock_model
        assert [call.args[1] for call in mock_auto.from_pretrained.call_args_list] == [
            gpu_ep_device,
            cpu_ep_device,
        ]
        assert config.device == "cpu"
        assert config.ep == "cpu"
        assert config._auto_device_selected is False
        assert "Retrying with CPUExecutionProvider" in caplog.text

    def test_device_luid_disables_automatic_cpu_retry(self):
        """A pinned adapter failure must not silently run the candidate on CPU."""
        import importlib
        import sys

        from onnxruntime.capi.onnxruntime_pybind11_state import RuntimeException

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_auto = MagicMock()
        mock_auto.from_pretrained.side_effect = RuntimeException(
            "accelerator session initialization failed"
        )
        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device="gpu",
            ep="dml",
            device_luid="0x00000000_0x00000001",
        )
        config._auto_device_selected = True

        with (
            patch.dict(
                "sys.modules",
                {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
            ),
            patch(
                "winml.modelkit.session.resolve_device",
                return_value=EPDeviceTarget(ep="DmlExecutionProvider", device="gpu"),
            ),
            patch("winml.modelkit.session.WinMLEPRegistry") as mock_registry,
        ):
            mock_registry.instance.return_value.auto_device.return_value = MagicMock()
            with pytest.raises(RuntimeException, match="accelerator session"):
                eval_mod.load_model(config)

        mock_registry.instance.return_value.auto_device.assert_called_once()
        assert mock_auto.from_pretrained.call_count == 1
        assert config.device == "gpu"
        assert config.ep == "dml"

    def test_load_model_forwards_build_flags(self):
        """--no-quant/--no-optimize/--max-optim-iterations reach from_pretrained."""
        import importlib
        import sys

        from winml.modelkit.config import WinMLBuildConfig

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_auto = MagicMock()
        mock_auto.from_pretrained.return_value = MagicMock()

        config = WinMLEvaluationConfig(
            model_id="test/model",
            task="image-classification",
            device="cpu",
            quant=False,
            optimize=False,
            max_optim_iterations=5,
            use_cache=False,
        )

        with patch.dict(
            "sys.modules",
            {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
        ):
            eval_mod.load_model(config)

        kwargs = mock_auto.from_pretrained.call_args.kwargs
        # --no-quant -> WinMLBuildConfig override with quant cleared.
        assert isinstance(kwargs["config"], WinMLBuildConfig)
        assert kwargs["config"].quant is None
        # --no-optimize -> skip_optimize; --max-optim-iterations 5 forwarded.
        assert kwargs["skip_optimize"] is True
        assert kwargs["hack_max_optim_iterations"] == 5
        assert kwargs["use_cache"] is False
        assert kwargs["force_rebuild"] is True

    def test_load_model_from_onnx(self):
        """When model_path is set, calls from_onnx and attaches config."""
        import importlib
        import sys

        eval_mod = sys.modules.get(
            "winml.modelkit.eval.evaluate",
        ) or importlib.import_module("winml.modelkit.eval.evaluate")

        mock_model = MagicMock()
        mock_auto = MagicMock()
        mock_auto.from_onnx.return_value = mock_model
        mock_hf_config = MagicMock()

        config = WinMLEvaluationConfig(
            model_id="test/model",
            model_path="model.onnx",
            task="image-classification",
            device="cpu",
            trust_remote_code=True,
        )

        with (
            patch.dict(
                "sys.modules",
                {"winml.modelkit.models": MagicMock(WinMLAutoModel=mock_auto)},
            ),
            patch(
                "winml.modelkit.loader.load_hf_config",
                return_value=mock_hf_config,
            ) as load_hf_config,
        ):
            result = eval_mod.load_model(config)

        assert load_hf_config.call_args.kwargs["trust_remote_code"] is True
        mock_auto.from_onnx.assert_called_once()
        assert mock_auto.from_onnx.call_args.kwargs["use_cache"] is True
        assert mock_auto.from_onnx.call_args.kwargs["force_rebuild"] is False
        assert result.config is mock_hf_config
