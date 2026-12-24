# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for load_hf_model function with model_class and user_script.

Test specifications from docs/design/loader/hf.md sections 9.3 and 9.4.

Note: Tests that download real models have been moved to
tests/integration/loader/test_load_hf_model.py.
"""

import pytest

from winml.modelkit.loader import load_hf_model
from winml.modelkit.loader.config import (  # Testing internal implementation
    _create_hf_config_from_model_class as create_hf_config_from_model_class,
)
from winml.modelkit.loader.hf import _load_class_from_script  # Testing internal implementation


class TestLoadClassFromScript:
    """Tests for _load_class_from_script helper function."""

    def test_script_not_found(self, tmp_path):
        """Test error when script file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="not found"):
            _load_class_from_script(str(tmp_path / "nonexistent.py"), "SomeClass")

    def test_script_not_python(self, tmp_path):
        """Test error when script is not a .py file."""
        script = tmp_path / "script.txt"
        script.write_text("# not python")
        with pytest.raises(ValueError, match=r".py file"):
            _load_class_from_script(str(script), "SomeClass")

    def test_class_not_found(self, tmp_path):
        """Test error when class not found in script."""
        script = tmp_path / "empty.py"
        script.write_text("# Empty script\nsome_var = 123")
        with pytest.raises(AttributeError, match=r"WrongClassName.*not found"):
            _load_class_from_script(str(script), "WrongClassName")

    def test_not_a_class(self, tmp_path):
        """Test error when target is not a class."""
        script = tmp_path / "not_class.py"
        script.write_text("MyFunc = lambda x: x")
        with pytest.raises(TypeError, match="not a class"):
            _load_class_from_script(str(script), "MyFunc")

    def test_missing_from_pretrained(self, tmp_path):
        """Test error when class doesn't have from_pretrained."""
        script = tmp_path / "no_pretrained.py"
        script.write_text("class NoFromPretrained:\n    pass")
        with pytest.raises(TypeError, match="from_pretrained"):
            _load_class_from_script(str(script), "NoFromPretrained")

    def test_load_valid_class(self, tmp_path):
        """Test loading a valid model class from script."""
        script = tmp_path / "valid.py"
        script.write_text(
            '''
class ValidModel:
    """Model with from_pretrained."""
    @classmethod
    def from_pretrained(cls, name):
        return cls()
'''
        )
        resolved_class = _load_class_from_script(str(script), "ValidModel")
        assert resolved_class.__name__ == "ValidModel"
        assert hasattr(resolved_class, "from_pretrained")


class TestUserScriptSecurity:
    """Tests for user_script security requirements."""

    def test_user_script_requires_trust_remote_code(self, tmp_path):
        """Test user_script requires trust_remote_code=True."""
        script = tmp_path / "custom.py"
        script.write_text("# placeholder")

        with pytest.raises(ValueError, match="trust_remote_code"):
            load_hf_model(
                "microsoft/resnet-50",
                task="image-classification",
                model_class="CustomModel",
                user_script=str(script),
                trust_remote_code=False,
            )

    def test_user_script_requires_model_class(self, tmp_path):
        """Test user_script requires model_class to be specified."""
        script = tmp_path / "custom.py"
        script.write_text("# placeholder")

        with pytest.raises(ValueError, match="model_class must be specified"):
            load_hf_model(
                "microsoft/resnet-50",
                task="image-classification",
                model_class=None,  # Missing!
                user_script=str(script),
                trust_remote_code=True,
            )


class TestModelArchitectureOverrideFast:
    """Fast tests for model_class behavior that don't download models."""

    def test_model_class_without_user_script_uses_tasks_manager(self, monkeypatch):
        """Test that model_class uses resolve_task."""
        from unittest.mock import MagicMock

        import winml.modelkit.loader.resolution as resolution_module

        # Track calls to resolve_task
        resolve_calls = []

        def mock_resolve(config, *, task=None, model_class=None, model_type_override=None):
            resolve_calls.append({"task": task, "model_class": model_class})
            mock_class = MagicMock()
            mock_class.__name__ = "MockModel"
            result = MagicMock()
            result.task = "image-classification"
            result.model_class = mock_class
            return result

        # Mock AutoConfig
        mock_config = MagicMock()

        import winml.modelkit.loader.hf as hf_module

        monkeypatch.setattr(resolution_module, "resolve_task", mock_resolve)
        monkeypatch.setattr(
            "transformers.PretrainedConfig.get_config_dict",
            lambda *args, **kwargs: ({"model_type": "unit"}, {}),
        )
        mock_auto_config = MagicMock(from_pretrained=lambda *a, **kw: mock_config)
        monkeypatch.setattr(hf_module, "AutoConfig", mock_auto_config)

        try:
            load_hf_model(
                "test-model",
                task="image-classification",
                model_class="SpecificModelClass",
            )
        except Exception:
            pass  # May fail on model instantiation, but we check the call

        # Verify resolve_task was called with model_class
        assert len(resolve_calls) > 0
        call = resolve_calls[-1]
        assert call["task"] == "image-classification"
        assert call["model_class"] == "SpecificModelClass"

    def test_auto_detect_when_no_model_class(self, monkeypatch):
        """Test auto-detection when model_class is not specified."""
        from unittest.mock import MagicMock

        import winml.modelkit.loader.resolution as resolution_module

        # Track calls to resolve_task
        resolve_calls = []

        def mock_resolve(config, *, task=None, model_class=None, model_type_override=None):
            resolve_calls.append({"task": task, "model_class": model_class})
            mock_class = MagicMock()
            mock_class.__name__ = "AutoDetectedModel"
            result = MagicMock()
            result.task = "image-classification"
            result.model_class = mock_class
            return result

        # Mock AutoConfig
        mock_config = MagicMock()

        import winml.modelkit.loader.hf as hf_module

        monkeypatch.setattr(resolution_module, "resolve_task", mock_resolve)
        monkeypatch.setattr(
            "transformers.PretrainedConfig.get_config_dict",
            lambda *args, **kwargs: ({"model_type": "unit"}, {}),
        )
        mock_auto_config = MagicMock(from_pretrained=lambda *a, **kw: mock_config)
        monkeypatch.setattr(hf_module, "AutoConfig", mock_auto_config)

        try:
            load_hf_model("test-model")  # No task, no model_class
        except Exception:
            pass

        # Verify resolve_task was called without model_class
        assert len(resolve_calls) > 0
        call = resolve_calls[-1]
        assert call["task"] is None  # Auto-detect
        assert call["model_class"] is None

    def test_dtype_is_forwarded_to_task_resolved_class(self, monkeypatch):
        """Native consumers preserve dtype without overriding task resolution."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import winml.modelkit.loader.resolution as resolution_module

        task_class = MagicMock()
        task_class.__name__ = "TaskModel"
        task_class.config_class = None
        task_model = MagicMock()
        task_class.from_pretrained.return_value = task_model
        config = SimpleNamespace(model_type="unit", architectures=["CheckpointModel"])

        monkeypatch.setattr(
            resolution_module,
            "resolve_task",
            lambda *_a, **_kw: SimpleNamespace(
                task="image-classification",
                model_class=task_class,
            ),
        )

        model, _, task = load_hf_model(
            "fake/model",
            hf_config=config,
            torch_dtype="auto",
        )

        assert model is task_model
        assert task == "image-classification"
        task_class.from_pretrained.assert_called_once_with(
            "fake/model",
            trust_remote_code=False,
            config=config,
            torch_dtype="auto",
        )

    def test_attention_implementation_is_forwarded_before_model_construction(self, monkeypatch):
        """Export compatibility selects attention while constructing the model."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import winml.modelkit.loader.resolution as resolution_module

        task_class = MagicMock()
        task_class.__name__ = "TaskModel"
        task_class.config_class = None
        task_model = MagicMock()
        task_class.from_pretrained.return_value = task_model
        config = SimpleNamespace(model_type="unit", architectures=["CheckpointModel"])

        monkeypatch.setattr(
            resolution_module,
            "resolve_task",
            lambda *_a, **_kw: SimpleNamespace(
                task="fill-mask",
                model_class=task_class,
            ),
        )

        model, _, task = load_hf_model(
            "fake/model",
            hf_config=config,
            attn_implementation="eager",
        )

        assert model is task_model
        assert task == "fill-mask"
        task_class.from_pretrained.assert_called_once_with(
            "fake/model",
            trust_remote_code=False,
            config=config,
            attn_implementation="eager",
        )

    def test_bert_tiny_uses_model_specific_default_task(self, monkeypatch):
        """bert-tiny should use model-specific default task when task is omitted."""
        from unittest.mock import MagicMock

        import winml.modelkit.loader.resolution as resolution_module

        resolve_calls = []

        def mock_resolve(config, *, task=None, model_class=None, model_type_override=None):
            resolved_task = task or "feature-extraction"
            resolve_calls.append({"task": resolved_task, "model_class": model_class})
            mock_class = MagicMock()
            mock_class.__name__ = "AutoDetectedModel"
            result = MagicMock()
            result.task = resolved_task
            result.model_class = mock_class
            return result

        mock_config = MagicMock()

        import winml.modelkit.loader.hf as hf_module

        monkeypatch.setattr(resolution_module, "resolve_task", mock_resolve)
        monkeypatch.setattr(
            "transformers.PretrainedConfig.get_config_dict",
            lambda *args, **kwargs: ({"model_type": "unit"}, {}),
        )
        mock_auto_config = MagicMock(from_pretrained=lambda *a, **kw: mock_config)
        monkeypatch.setattr(hf_module, "AutoConfig", mock_auto_config)

        load_hf_model("  PRAJJWAL1/BERT-TINY  ")

        assert len(resolve_calls) > 0
        call = resolve_calls[-1]
        assert call["task"] == "feature-extraction"
        assert call["model_class"] is None

    def test_model_type_less_config_uses_identifier_inference_and_reuses_config(self, monkeypatch):
        """Transformers 5 fallback supplies the recovered config to model loading."""
        from types import SimpleNamespace

        from transformers import AutoConfig, PretrainedConfig

        import winml.modelkit.loader.resolution as resolution_module

        class _Model:
            received_config = None

            @classmethod
            def from_pretrained(cls, *_args, **kwargs):
                cls.received_config = kwargs["config"]
                return cls()

            def eval(self):
                return self

            def parameters(self):
                return []

        monkeypatch.setattr(
            AutoConfig,
            "from_pretrained",
            classmethod(
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    ValueError("Unrecognized model without model_type")
                )
            ),
        )
        monkeypatch.setattr(
            PretrainedConfig,
            "get_config_dict",
            classmethod(lambda *_args, **_kwargs: ({"hidden_size": 12}, {})),
        )
        monkeypatch.setattr(
            resolution_module,
            "resolve_task",
            lambda *_args, **_kwargs: SimpleNamespace(
                task="feature-extraction", model_class=_Model
            ),
        )

        _model, config, task = load_hf_model("unit-bert-model")

        assert config.model_type == "bert"
        assert _Model.received_config is config
        assert task == "feature-extraction"

    def test_composite_parent_config_passes_matching_subconfig_to_model(self, monkeypatch):
        from types import SimpleNamespace

        import winml.modelkit.loader.resolution as resolution_module

        class _SubConfig:
            pass

        class _Model:
            config_class = _SubConfig
            received_config = None

            @classmethod
            def from_pretrained(cls, *_args, **kwargs):
                cls.received_config = kwargs["config"]
                return cls()

            def eval(self):
                return self

            def parameters(self):
                return []

        sub_config = _SubConfig()
        parent_config = SimpleNamespace(
            model_type="composite",
            unrelated=object(),
            encoder_config=sub_config,
        )
        monkeypatch.setattr(
            resolution_module,
            "resolve_task",
            lambda *_args, **_kwargs: SimpleNamespace(
                task="feature-extraction", model_class=_Model
            ),
        )

        _model, returned_config, task = load_hf_model(
            "unit-composite-model",
            task="feature-extraction",
            hf_config=parent_config,
        )

        assert _Model.received_config is sub_config
        assert returned_config is parent_config
        assert task == "feature-extraction"


@pytest.mark.parametrize(
    ("class_name", "task", "config_key"),
    [
        ("CLIPTextModelWithProjection", "feature-extraction", "text_config"),
        ("CLIPVisionModelWithProjection", "image-feature-extraction", "vision_config"),
    ],
)
def test_deferred_model_config_annotation_selects_subconfig(
    monkeypatch, class_name, task, config_key
):
    from types import SimpleNamespace

    import transformers
    from transformers import CLIPConfig

    from winml.modelkit.loader.config import (
        _create_hf_config_from_model_class,
        _resolve_hf_config_for_class,
    )

    parent_config = CLIPConfig()
    model_class = getattr(transformers, class_name)
    original_config_class = model_class.config_class
    expected = getattr(parent_config, config_key)
    captured = {}

    def _from_pretrained(_cls, _model_id, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(eval=lambda: None, parameters=list)

    monkeypatch.setattr(model_class, "from_pretrained", classmethod(_from_pretrained))
    _model, returned_config, returned_task = load_hf_model(
        "unit-composite-model", task=task, hf_config=parent_config
    )

    assert captured["config"] is expected
    assert returned_config is parent_config
    assert returned_task == task
    assert _resolve_hf_config_for_class(parent_config, model_class) == (
        expected,
        expected.model_type,
    )
    assert type(_create_hf_config_from_model_class(model_class)) is type(expected)
    assert model_class.config_class is original_config_class


def test_hf_loader_does_not_import_config_orchestrator():
    import ast
    from pathlib import Path

    import winml.modelkit.loader.hf as hf_module

    tree = ast.parse(Path(hf_module.__file__).read_text(encoding="utf-8"))
    imports = [
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (
            (node.level == 1 and node.module == "config")
            or node.module == "winml.modelkit.loader.config"
        )
    ]
    assert not imports, "hf -> config -> hf creates a loader import cycle"


class TestUserScriptWithoutTransformersConfig:
    """Tests for user_script loading when HF AutoConfig has no Transformers model_type."""

    def test_user_script_falls_back_when_config_missing(self, tmp_path, monkeypatch):
        """user_script succeeds with explicit task when repo has no config.json."""
        from transformers import AutoConfig

        script = tmp_path / "custom_detector.py"
        script.write_text(
            "import torch.nn as nn\n"
            "class CustomDetector(nn.Module):\n"
            "    def __init__(self, model_id):\n"
            "        super().__init__()\n"
            "        self.model_id = model_id\n"
            "        self.linear = nn.Linear(4, 2)\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, model_name_or_path, **kwargs):\n"
            "        return cls(model_name_or_path)\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(
            AutoConfig,
            "from_pretrained",
            classmethod(lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no config.json"))),
        )

        model, hf_config, task = load_hf_model(
            "org/custom-non-hf-repo",
            task="object-detection",
            model_class="CustomDetector",
            user_script=str(script),
            trust_remote_code=True,
        )

        assert model.model_id == "org/custom-non-hf-repo"
        assert task == "object-detection"
        assert getattr(hf_config, "_winml_generic_fallback", False) is True

    def test_user_script_generic_fallback_requires_explicit_task(self, tmp_path, monkeypatch):
        """user_script with missing Transformers config raises a clear error if task is omitted."""
        from transformers import AutoConfig

        script = tmp_path / "custom_detector.py"
        script.write_text(
            "import torch.nn as nn\n"
            "class CustomDetector(nn.Module):\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, model_name_or_path, **kwargs):\n"
            "        return cls()\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(
            AutoConfig,
            "from_pretrained",
            classmethod(lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no config.json"))),
        )

        with pytest.raises(ValueError, match="Cannot infer task"):
            load_hf_model(
                "org/custom-non-hf-repo",
                model_class="CustomDetector",
                user_script=str(script),
                trust_remote_code=True,
            )


class TestTasksManagerIntegration:
    """Tests for TasksManager integration with specific tasks.

    These tests verify TasksManager behavior for edge cases like
    unsupported tasks and explicit model architecture overrides.
    """

    def test_tasks_manager_clip_vision_with_projection(self):
        """Test TasksManager returns CLIPVisionModelWithProjection with explicit model_class_name.

        When using model_class_name="CLIPVisionModelWithProjection" with feature-extraction task,
        TasksManager should return the CLIPVisionModelWithProjection class.
        """
        from optimum.exporters.tasks import TasksManager

        # Get model class with explicit model_class_name
        resolved_class = TasksManager.get_model_class_for_task(
            task="feature-extraction",
            framework="pt",
            model_class_name="CLIPVisionModelWithProjection",
        )

        assert resolved_class.__name__ == "CLIPVisionModelWithProjection"

    def test_tasks_manager_clip_text_with_projection(self):
        """Test TasksManager returns CLIPTextModelWithProjection with explicit model_class_name."""
        from optimum.exporters.tasks import TasksManager

        resolved_class = TasksManager.get_model_class_for_task(
            task="feature-extraction",
            framework="pt",
            model_class_name="CLIPTextModelWithProjection",
        )

        assert resolved_class.__name__ == "CLIPTextModelWithProjection"

    def test_tasks_manager_image_feature_extraction_synonym(self):
        """Test that image-feature-extraction is a synonym for feature-extraction."""
        from optimum.exporters.tasks import TasksManager

        # image-feature-extraction should map to feature-extraction
        normalized = TasksManager.map_from_synonym("image-feature-extraction")
        assert normalized == "feature-extraction"

    def test_tasks_manager_next_sentence_prediction_not_supported(self):
        """Test that next-sentence-prediction is NOT supported by TasksManager.

        NextSentencePrediction is a legacy NLP task that Optimum doesn't support.
        Users must use transformers AutoModelForNextSentencePrediction directly.
        """
        from optimum.exporters.tasks import TasksManager

        # next-sentence-prediction should not be a recognized task
        with pytest.raises(KeyError):
            TasksManager.get_model_class_for_task(
                task="next-sentence-prediction",
                framework="pt",
            )

    def test_transformers_next_sentence_prediction_exists(self):
        """Test that transformers provides AutoModelForNextSentencePrediction.

        Even though Optimum doesn't support NSP, transformers does.
        """
        from transformers import AutoModelForNextSentencePrediction

        # Verify the class exists and has from_pretrained
        assert hasattr(AutoModelForNextSentencePrediction, "from_pretrained")


class TestCreateHfConfigFromModelClass:
    """Tests for create_hf_config_from_model_class (Scenario B config creation)."""

    def test_returns_correct_model_type(self):
        """Config has the correct model_type from the model class."""
        from transformers import BertForSequenceClassification

        hf_config = create_hf_config_from_model_class(BertForSequenceClassification)
        assert hf_config.model_type == "bert"

    def test_sets_architectures(self):
        """Config.architectures is set to [model_class.__name__]."""
        from transformers import BertForSequenceClassification

        hf_config = create_hf_config_from_model_class(BertForSequenceClassification)
        assert hf_config.architectures == ["BertForSequenceClassification"]

    def test_resnet_model_type(self):
        """Works for vision models too."""
        from transformers import ResNetForImageClassification

        hf_config = create_hf_config_from_model_class(ResNetForImageClassification)
        assert hf_config.model_type == "resnet"
        assert hf_config.architectures == ["ResNetForImageClassification"]

    def test_config_has_default_values(self):
        """Config has sensible defaults (not empty)."""
        from transformers import BertForSequenceClassification

        hf_config = create_hf_config_from_model_class(BertForSequenceClassification)
        # Default BertConfig has these populated
        assert hf_config.hidden_size > 0
        assert hf_config.vocab_size > 0

    def test_config_usable_with_resolve(self):
        """Config can be passed to resolve_task."""
        from transformers import ResNetForImageClassification

        from winml.modelkit.loader import resolve_task

        hf_config = create_hf_config_from_model_class(ResNetForImageClassification)
        resolution = resolve_task(
            hf_config,
            task="image-classification",
            model_class="AutoModelForImageClassification",
        )
        assert resolution.task == "image-classification"
        assert "ImageClassification" in resolution.model_class.__name__

    def test_no_network_access_needed(self):
        """Function works without network (no from_pretrained calls)."""
        from transformers import BertForMaskedLM

        # This should be instant - no downloads
        hf_config = create_hf_config_from_model_class(BertForMaskedLM)
        assert hf_config is not None
        assert hf_config.model_type == "bert"


def test_user_script_branch_returns_modality_aware_task():
    """user_script path must return the surfaced modality-aware task (bugfix)."""
    from transformers import AutoConfig

    from winml.modelkit.loader.resolution import resolve_task

    cfg = AutoConfig.for_model("vit")
    cfg.architectures = ["ViTModel"]
    assert resolve_task(cfg).task == "image-feature-extraction"
