# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Unit tests for winml.modelkit.commands.eval._resolve_model_path."""

from __future__ import annotations

import json
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from winml.modelkit.commands.eval import _resolve_model_path, _resolve_reference
from winml.modelkit.eval import WinMLEvaluationConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def onnx_file(tmp_path):
    """Create a placeholder .onnx file on disk."""
    f = tmp_path / "model.onnx"
    f.write_bytes(b"")
    return f


@pytest.fixture
def onnx_vision(tmp_path):
    f = tmp_path / "vision.onnx"
    f.write_bytes(b"")
    return f


@pytest.fixture
def onnx_text(tmp_path):
    f = tmp_path / "text.onnx"
    f.write_bytes(b"")
    return f


# ---------------------------------------------------------------------------
# Empty -m
# ---------------------------------------------------------------------------


class TestEmptyModel:
    def test_no_model_no_id_raises(self):
        with pytest.raises(click.UsageError, match="model is required"):
            _resolve_model_path(model=(), model_id=None)

    def test_model_id_only(self):
        path, mid = _resolve_model_path(model=(), model_id="openai/clip-vit-base-patch32")
        assert path is None
        assert mid == "openai/clip-vit-base-patch32"


# ---------------------------------------------------------------------------
# Single plain -m (HF ID or .onnx file)
# ---------------------------------------------------------------------------


class TestSinglePlain:
    def test_plain_hf_id_no_model_id(self):
        """-m <hf_id> populates model_id when --model-id omitted."""
        path, mid = _resolve_model_path(model=("microsoft/resnet-50",), model_id=None)
        assert path is None
        assert mid == "microsoft/resnet-50"

    def test_plain_hf_id_with_conflicting_model_id_raises(self):
        """Passing both -m <hf_id> and --model-id is rejected as a conflict."""
        with pytest.raises(click.UsageError, match="Cannot pass both"):
            _resolve_model_path(
                model=("microsoft/resnet-50",),
                model_id="Intel/bert-base-uncased-mrpc",
            )

    def test_plain_hf_id_with_matching_model_id_ok(self):
        """Passing --model-id equal to -m <hf_id> is allowed (no-op duplicate)."""
        path, mid = _resolve_model_path(
            model=("microsoft/resnet-50",),
            model_id="microsoft/resnet-50",
        )
        assert path is None
        assert mid == "microsoft/resnet-50"

    def test_plain_onnx_with_model_id(self, onnx_file):
        path, mid = _resolve_model_path(
            model=(str(onnx_file),),
            model_id="microsoft/resnet-50",
        )
        assert path == str(onnx_file)
        assert mid == "microsoft/resnet-50"

    def test_plain_mlir_with_model_id(self, tmp_path):
        mlir_file = tmp_path / "model.mlir"
        mlir_file.write_text("module {}")

        path, mid = _resolve_model_path(
            model=(str(mlir_file),),
            model_id="microsoft/resnet-50",
        )

        assert path == str(mlir_file)
        assert mid == "microsoft/resnet-50"

    def test_plain_onnx_without_model_id_raises(self, onnx_file):
        with pytest.raises(click.UsageError, match="--model-id is required"):
            _resolve_model_path(model=(str(onnx_file),), model_id=None)

    def test_plain_onnx_without_model_id_allowed_for_compare(self, onnx_file):
        """allow_missing_model_id (two-ONNX compare) accepts a bare ONNX path."""
        path, mid = _resolve_model_path(
            model=(str(onnx_file),), model_id=None, allow_missing_model_id=True
        )
        assert path == str(onnx_file)
        assert mid is None

    def test_plain_onnx_missing_file_raises(self, tmp_path):
        missing = tmp_path / "does-not-exist.onnx"
        with pytest.raises(click.BadParameter, match="ONNX file not found"):
            _resolve_model_path(model=(str(missing),), model_id="some/id")

    def test_genai_bundle_dir_routes_to_model_path(self, tmp_path):
        """A directory holding genai_config.json is a genai bundle -> model_path."""
        bundle = tmp_path / "qwen-bundle"
        bundle.mkdir()
        (bundle / "genai_config.json").write_text("{}")
        path, mid = _resolve_model_path(model=(str(bundle),), model_id=None)
        assert path == str(bundle)
        assert mid is None

    def test_plain_hf_checkpoint_dir_is_not_a_bundle(self, tmp_path):
        """A local HF checkpoint dir (no genai_config.json) still flows as model_id."""
        ckpt = tmp_path / "saved-hf-model"
        ckpt.mkdir()
        (ckpt / "config.json").write_text("{}")
        path, mid = _resolve_model_path(model=(str(ckpt),), model_id=None)
        assert path is None
        assert mid == str(ckpt)

    def test_hub_onnx_ref_is_resolved(self, tmp_path):
        """Hub-style ONNX refs (``<org>/<repo>/<path>.onnx``) must be
        downloaded once and treated as the resolved local path -- not
        rejected by the ``ONNX file not found`` validation that fires
        for missing local files.

        Regression test for ``winml eval`` on Hub refs like
        ``onnx-community/sam3-tracker-ONNX/onnx/...``.
        """
        from unittest.mock import patch

        local = tmp_path / "vision_encoder_int8.onnx"
        local.write_bytes(b"")
        hub_ref = "onnx-community/sam3-tracker-ONNX/onnx/vision_encoder_int8.onnx"

        # eval.py routes all Hub-ONNX resolution through
        # ``cli_utils.normalize_model_arg`` -> ``resolve_model_input``
        # (the single CLI-layer entry point). Patch the underlying
        # downloader so the lazy ``from ..loader.onnx_hub import
        # resolve_hf_onnx_path`` picks up the mock at call time.
        with patch(
            "winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path",
            return_value=local,
        ) as mock_resolve:
            path, mid = _resolve_model_path(
                model=(hub_ref,),
                model_id="facebook/sam3-tracker",
            )
        mock_resolve.assert_called_once()
        # The Hub ref was resolved to the local path; eval can now load it.
        assert path == str(local)
        assert mid == "facebook/sam3-tracker"

    def test_multiple_plain_raises(self, onnx_file):
        """Multiple plain -m values without role=path are ambiguous."""
        with pytest.raises(click.UsageError, match="role=path"):
            _resolve_model_path(
                model=(str(onnx_file), str(onnx_file)),
                model_id="some/id",
            )


# ---------------------------------------------------------------------------
# Composite -m role=path
# ---------------------------------------------------------------------------


class TestComposite:
    def test_two_roles(self, onnx_vision, onnx_text):
        path, mid = _resolve_model_path(
            model=(
                f"image-encoder={onnx_vision}",
                f"text-encoder={onnx_text}",
            ),
            model_id="openai/clip-vit-base-patch32",
        )
        assert path == {
            "image-encoder": str(onnx_vision),
            "text-encoder": str(onnx_text),
        }
        assert mid == "openai/clip-vit-base-patch32"

    def test_composite_requires_model_id(self, onnx_vision, onnx_text):
        with pytest.raises(click.UsageError, match="--model-id is required"):
            _resolve_model_path(
                model=(
                    f"image-encoder={onnx_vision}",
                    f"text-encoder={onnx_text}",
                ),
                model_id=None,
            )

    def test_duplicate_roles_raise(self, onnx_vision, onnx_text):
        with pytest.raises(click.BadParameter, match="Duplicate role"):
            _resolve_model_path(
                model=(
                    f"image-encoder={onnx_vision}",
                    f"image-encoder={onnx_text}",
                ),
                model_id="some/id",
            )

    def test_missing_path_raises(self, onnx_vision, tmp_path):
        missing = tmp_path / "no.onnx"
        with pytest.raises(click.BadParameter, match="ONNX file not found"):
            _resolve_model_path(
                model=(
                    f"image-encoder={onnx_vision}",
                    f"text-encoder={missing}",
                ),
                model_id="some/id",
            )

    def test_empty_role_raises(self, onnx_vision):
        with pytest.raises(click.BadParameter, match="role and path"):
            _resolve_model_path(
                model=(f"={onnx_vision}",),
                model_id="some/id",
            )

    def test_empty_path_raises(self):
        with pytest.raises(click.BadParameter, match="role and path"):
            _resolve_model_path(
                model=("image-encoder=",),
                model_id="some/id",
            )

    def test_whitespace_stripped(self, onnx_vision):
        """Role and path are trimmed of surrounding whitespace."""
        path, _mid = _resolve_model_path(
            model=(f"  image-encoder  =  {onnx_vision}  ",),
            model_id="some/id",
        )
        assert path == {"image-encoder": str(onnx_vision)}

    def test_composite_hub_refs_resolved(self, tmp_path):
        """role=org/repo/path/file.onnx resolves via Hub-ONNX loader.

        Regression test for the multi-role variant of the single-model
        Hub-ref resolution -- needed by SAM 3's
        ``-m image-encoder=...ONNX/onnx/vision_encoder_int8.onnx
          -m prompt-decoder=...ONNX/onnx/prompt_encoder_mask_decoder_int8.onnx``
        invocation in ``winml eval``.
        """
        enc_local = tmp_path / "vision_encoder_int8.onnx"
        enc_local.write_bytes(b"")
        dec_local = tmp_path / "prompt_encoder_mask_decoder_int8.onnx"
        dec_local.write_bytes(b"")
        enc_ref = "onnx-community/sam3-tracker-ONNX/onnx/vision_encoder_int8.onnx"
        dec_ref = "onnx-community/sam3-tracker-ONNX/onnx/prompt_encoder_mask_decoder_int8.onnx"

        # Map each Hub ref to its (different) local cache location.
        def fake_resolve(ref, **kwargs):
            return {
                enc_ref: enc_local,
                dec_ref: dec_local,
            }[str(ref)]

        with patch(
            "winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path",
            side_effect=fake_resolve,
        ) as mock_resolve:
            path, mid = _resolve_model_path(
                model=(
                    f"image-encoder={enc_ref}",
                    f"prompt-decoder={dec_ref}",
                ),
                model_id="facebook/sam3-tracker",
            )
        assert mock_resolve.call_count == 2
        assert path == {
            "image-encoder": str(enc_local),
            "prompt-decoder": str(dec_local),
        }
        assert mid == "facebook/sam3-tracker"

    def test_composite_mixed_hub_and_local(self, onnx_vision, tmp_path):
        """One role is a Hub ref, the other is a local path -- both work."""
        dec_local = tmp_path / "decoder.onnx"
        dec_local.write_bytes(b"")
        enc_ref = "onnx-community/sam3-tracker-ONNX/onnx/vision_encoder_int8.onnx"

        # ``resolve_hf_onnx_path`` is the underlying downloader; the
        # unified classifier+resolver only calls it for hub_onnx inputs.
        # Local paths short-circuit in the classifier and never reach
        # this mock.
        with patch(
            "winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path",
            return_value=dec_local,
        ) as mock_resolve:
            path, mid = _resolve_model_path(
                model=(
                    f"image-encoder={enc_ref}",
                    f"prompt-decoder={onnx_vision}",
                ),
                model_id="facebook/sam3-tracker",
            )
        # Only the Hub ref triggers a download; local path passes
        # through the classifier without touching the resolver.
        mock_resolve.assert_called_once()
        assert path == {
            "image-encoder": str(dec_local),
            "prompt-decoder": str(onnx_vision),
        }
        assert mid == "facebook/sam3-tracker"


# ---------------------------------------------------------------------------
# Mixing forms
# ---------------------------------------------------------------------------


class TestMixedForms:
    def test_plain_and_role_path_mixed_raises(self, onnx_file, onnx_vision):
        with pytest.raises(click.UsageError, match="Cannot mix"):
            _resolve_model_path(
                model=(str(onnx_file), f"text-encoder={onnx_vision}"),
                model_id="some/id",
            )


# ---------------------------------------------------------------------------
# Config precedence (CLI > config file > dataclass defaults)
# ---------------------------------------------------------------------------


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestResolveGenaiEp:
    """``_resolve_genai_ep`` turns an explicit ``--device`` into an EP override
    for a genai bundle, while the default (``auto``) respects bundle routing."""

    @staticmethod
    def _bundle(tmp_path):
        (tmp_path / "genai_config.json").write_text("{}")
        return str(tmp_path)

    @staticmethod
    def _ctx(source):
        class _Ctx:
            def get_parameter_source(self, _name):
                return source

        return _Ctx()

    @staticmethod
    def _cfg(**kw):
        import types

        kw.setdefault("ep", None)
        kw.setdefault("device", "npu")
        kw.setdefault("model_path", None)
        return types.SimpleNamespace(**kw)

    def test_explicit_device_forces_ep_override(self, tmp_path):
        from winml.modelkit.commands.eval import _resolve_genai_ep

        cfg = self._cfg(device="npu", model_path=self._bundle(tmp_path))
        ctx = self._ctx(click.core.ParameterSource.COMMANDLINE)
        with patch(
            "winml.modelkit.commands._perf_genai.resolve_genai_ep",
            return_value="qnn",
        ) as resolve:
            _resolve_genai_ep(ctx, cfg)
        resolve.assert_called_once_with("npu")
        assert cfg.ep == "qnn"

    def test_default_device_respects_bundle_routing(self, tmp_path):
        from winml.modelkit.commands.eval import _resolve_genai_ep

        cfg = self._cfg(device="npu", model_path=self._bundle(tmp_path))
        ctx = self._ctx(click.core.ParameterSource.DEFAULT)
        with patch(
            "winml.modelkit.commands._perf_genai.resolve_genai_ep",
        ) as resolve:
            _resolve_genai_ep(ctx, cfg)
        resolve.assert_not_called()
        assert cfg.ep is None

    def test_explicit_ep_wins_untouched(self, tmp_path):
        from winml.modelkit.commands.eval import _resolve_genai_ep

        cfg = self._cfg(ep="cpu", device="npu", model_path=self._bundle(tmp_path))
        ctx = self._ctx(click.core.ParameterSource.COMMANDLINE)
        with patch(
            "winml.modelkit.commands._perf_genai.resolve_genai_ep",
        ) as resolve:
            _resolve_genai_ep(ctx, cfg)
        resolve.assert_not_called()
        assert cfg.ep == "cpu"

    def test_non_bundle_model_left_alone(self, tmp_path):
        from winml.modelkit.commands.eval import _resolve_genai_ep

        cfg = self._cfg(device="npu", model_path=str(tmp_path))  # no genai_config.json
        ctx = self._ctx(click.core.ParameterSource.COMMANDLINE)
        with patch(
            "winml.modelkit.commands._perf_genai.resolve_genai_ep",
        ) as resolve:
            _resolve_genai_ep(ctx, cfg)
        resolve.assert_not_called()
        assert cfg.ep is None


class TestEvalHelp:
    def test_model_help_mentions_onnx_model_id_and_role_path(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])

        assert result.exit_code == 0, result.output
        assert "--model-id" in result.output
        assert "MLIR" in result.output
        assert "role=path" in result.output

    def test_help_mentions_input_data(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])

        assert result.exit_code == 0, result.output
        assert "--input-data" in result.output

    def test_help_mentions_device_luid(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])

        assert result.exit_code == 0, result.output
        assert "--device-luid" in result.output

    @pytest.mark.parametrize(
        "value",
        ["garbage", "0", "0x1_0x2", "0x00000000_0x0000000G"],
    )
    def test_invalid_device_luid_is_rejected(self, runner: CliRunner, value: str):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(
            eval_cmd,
            ["-m", "microsoft/resnet-50", "--device-luid", value],
        )

        assert result.exit_code == 2
        assert "expected 0xHHHHHHHH_0xLLLLLLLL" in result.output

    def test_help_mentions_reference(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])

        assert result.exit_code == 0, result.output
        assert "--reference" in result.output
        assert "--reference-device" in result.output
        assert "--reference-device-luid" in result.output
        assert "--reference-ep" in result.output

    def test_help_mentions_cache_controls(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])

        assert result.exit_code == 0, result.output
        assert "--use-cache / --no-use-cache" in result.output
        assert "--rebuild / --no-rebuild" in result.output

    def test_backend_rejected_for_other_runtime(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(
            eval_cmd,
            ["-m", "test/model", "--runtime", "winml-ort", "--backend", "cgc"],
            obj={"debug": False},
        )

        assert result.exit_code == 2
        assert "--backend is only supported with --runtime winml-runtime" in result.output


class TestResolveReference:
    def test_none_is_noop(self):
        cfg = WinMLEvaluationConfig(model_path="m.onnx", mode="compare")
        _resolve_reference(cfg)
        assert cfg.reference_path is None

    def test_happy_path(self, onnx_file, onnx_vision):
        cfg = WinMLEvaluationConfig(
            model_path=str(onnx_file),
            reference_path=str(onnx_vision),
            mode="compare",
        )
        _resolve_reference(cfg)
        assert cfg.reference_path == str(onnx_vision)

    def test_requires_model_file_candidate(self):
        cfg = WinMLEvaluationConfig(
            model_path=None,
            reference_path="ref.onnx",
            mode="compare",
        )
        with pytest.raises(click.UsageError, match="single model file"):
            _resolve_reference(cfg)

    def test_composite_candidate_rejected(self, onnx_vision):
        cfg = WinMLEvaluationConfig(
            model_path={"encoder": "a.onnx"},
            reference_path=str(onnx_vision),
            mode="compare",
        )
        with pytest.raises(click.UsageError, match="single model file"):
            _resolve_reference(cfg)

    def test_non_onnx_suffix_raises(self, onnx_file, tmp_path):
        bad = tmp_path / "ref.txt"
        bad.write_bytes(b"")
        cfg = WinMLEvaluationConfig(
            model_path=str(onnx_file),
            reference_path=str(bad),
            mode="compare",
        )
        with pytest.raises(click.BadParameter, match=r"must be an \.onnx file"):
            _resolve_reference(cfg)

    def test_missing_file_raises(self, onnx_file, tmp_path):
        missing = tmp_path / "missing.onnx"
        cfg = WinMLEvaluationConfig(
            model_path=str(onnx_file),
            reference_path=str(missing),
            mode="compare",
        )
        with pytest.raises(click.BadParameter, match="not found"):
            _resolve_reference(cfg)


class TestReferenceModeGuard:
    def test_reference_requires_compare_mode(self, runner: CliRunner, onnx_file):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(
            eval_cmd,
            ["-m", str(onnx_file), "--reference", str(onnx_file)],
            obj={"debug": False},
        )
        assert result.exit_code != 0
        assert "--reference is only valid with --mode compare" in result.output

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("--reference-device", "gpu"),
            ("--reference-device-luid", "0x00000000_0x00000001"),
            ("--reference-ep", "dml"),
        ],
    )
    def test_reference_environment_requires_reference(
        self,
        runner: CliRunner,
        onnx_file,
        option,
        value,
    ):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(
            eval_cmd,
            [
                "--mode",
                "compare",
                "-m",
                str(onnx_file),
                "--model-id",
                "some/model",
                option,
                value,
            ],
            obj={"debug": False},
        )

        assert result.exit_code != 0
        assert "require --reference <onnx>" in result.output


class TestInputDataModeGuard:
    def test_input_data_requires_compare_mode(self, runner: CliRunner, onnx_file, tmp_path):
        import numpy as np

        from winml.modelkit.commands.eval import eval as eval_cmd

        npz = tmp_path / "inputs.npz"
        np.savez(npz, x=np.zeros((1, 4), dtype=np.float32))

        result = runner.invoke(
            eval_cmd,
            ["-m", str(onnx_file), "--input-data", str(npz)],
            obj={"debug": False},
        )
        assert result.exit_code != 0
        assert "--input-data is only valid with --mode compare" in result.output


@pytest.fixture
def eval_config_file(tmp_path):
    config = {
        "loader": {
            "task": "feature-extraction",
        },
        "eval": {
            "task": "image-classification",
            "device": "gpu",
            "dataset": {
                "path": "timm/mini-imagenet",
                "split": "test",
                "samples": 33,
            },
        },
    }
    cfg_path = tmp_path / "eval_config.json"
    cfg_path.write_text(json.dumps(config), encoding="utf-8")
    return cfg_path


class TestEvalConfigPrecedence:
    def test_cli_overrides_config_and_config_overrides_defaults(
        self,
        runner: CliRunner,
        eval_config_file,
    ):
        """Validate precedence: CLI > config file > dataclass defaults."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg

            class _FakeResult:
                def __init__(self, config):
                    self.config = config
                    self.metrics = {"accuracy": 1.0}

                def to_dict(self):
                    return {
                        "metrics": self.metrics,
                        "config": self.config.to_dict(),
                    }

            return _FakeResult(cfg)

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                [
                    "--config",
                    str(eval_config_file),
                    "-m",
                    "microsoft/resnet-50",
                    "--device",
                    "cpu",
                    "--samples",
                    "7",
                    "--split",
                    "train",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]

        # CLI > config
        assert cfg.device == "cpu"
        assert cfg.dataset.samples == 7
        assert cfg.dataset.split == "train"

        # config > dataclass defaults (task default is None)
        assert cfg.task == "image-classification"

    @pytest.mark.parametrize(
        ("cache_args", "use_cache", "rebuild"),
        [
            ([], True, False),
            (["--no-use-cache"], False, False),
            (["--rebuild"], True, True),
        ],
    )
    def test_cache_controls_propagate_to_config(
        self,
        runner: CliRunner,
        cache_args: list[str],
        use_cache: bool,
        rebuild: bool,
    ):
        from winml.modelkit.commands.eval import eval as eval_cmd

        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg
            return object()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                ["-m", "microsoft/resnet-50", *cache_args],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]
        assert cfg.use_cache is use_cache
        assert cfg.rebuild is rebuild

    def test_config_file_cache_controls_override_defaults(self, runner: CliRunner, tmp_path):
        from winml.modelkit.commands.eval import eval as eval_cmd

        config_path = tmp_path / "eval_config.json"
        config_path.write_text(
            json.dumps({"eval": {"use_cache": False, "rebuild": True}}),
            encoding="utf-8",
        )
        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg
            return object()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                ["--config", str(config_path), "-m", "microsoft/resnet-50"],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]
        assert cfg.use_cache is False
        assert cfg.rebuild is True

    def test_cli_cache_controls_override_config_file(self, runner: CliRunner, tmp_path):
        from winml.modelkit.commands.eval import eval as eval_cmd

        config_path = tmp_path / "eval_config.json"
        config_path.write_text(
            json.dumps({"eval": {"use_cache": False, "rebuild": True}}),
            encoding="utf-8",
        )
        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg
            return object()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                [
                    "--config",
                    str(config_path),
                    "-m",
                    "microsoft/resnet-50",
                    "--use-cache",
                    "--no-rebuild",
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]
        assert cfg.use_cache is True
        assert cfg.rebuild is False

    @pytest.mark.parametrize("field_name", ["use_cache", "rebuild"])
    def test_cache_click_default_matches_config_default(self, field_name: str):
        from winml.modelkit.commands.eval import eval as eval_cmd
        from winml.modelkit.eval import WinMLEvaluationConfig

        parameter = next(param for param in eval_cmd.params if param.name == field_name)

        assert parameter.default == getattr(WinMLEvaluationConfig(), field_name)

    def test_cli_default_device_propagates_when_not_explicitly_passed(
        self,
        runner: CliRunner,
    ):
        """The CLI option default must win over any (stale) dataclass default.

        Even when the user doesn't pass ``--device``, the CLI's default value
        ("auto") must be the effective config — never a different dataclass
        default. This guards against the bug where ``--device`` was sourced
        from ``ParameterSource.DEFAULT`` and silently dropped.
        """
        from winml.modelkit.commands.eval import eval as eval_cmd

        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                ["-m", "microsoft/resnet-50", "--task", "image-classification"],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]
        # Find CLI default; ``--device`` was not passed, so the resolved
        # config must equal the CLI default (not, e.g., a stale "cpu" dataclass default).
        cli_default = next(p.default for p in eval_cmd.params if p.name == "device")
        assert cfg.device == cli_default

    def test_config_file_device_wins_over_cli_default(
        self,
        runner: CliRunner,
        eval_config_file,
    ):
        """Config-file values must override CLI defaults (but not CLI explicit)."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                ["--config", str(eval_config_file), "-m", "microsoft/resnet-50"],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]
        # eval_config_file sets device: "gpu"; CLI --device not passed -> "gpu"
        assert cfg.device == "gpu"
        # And config-file dataset.samples (33) wins over CLI default
        assert cfg.dataset.samples == 33

    def test_auto_resolution_preserves_automatic_selection_intent(self):
        from winml.modelkit.commands.eval import _resolve_device
        from winml.modelkit.eval import WinMLEvaluationConfig
        from winml.modelkit.session import EPDeviceTarget

        cfg = WinMLEvaluationConfig()
        resolved = EPDeviceTarget(ep="DmlExecutionProvider", device="gpu")

        with patch("winml.modelkit.session.resolve_device", return_value=resolved):
            _resolve_device(cfg)

        assert cfg.device == "gpu"
        assert cfg._auto_device_selected is True

    @pytest.mark.parametrize(
        ("extra_args", "expected"),
        [(["--allow-unsupported-nodes"], True), ([], False)],
    )
    def test_allow_unsupported_nodes_flag_propagates(
        self,
        runner: CliRunner,
        extra_args,
        expected,
    ):
        """``--allow-unsupported-nodes`` maps to the eval config field."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        captured_cfg = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                ["-m", "microsoft/resnet-50", "--task", "image-classification", *extra_args],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        assert captured_cfg["cfg"].allow_unsupported_nodes is expected


# ---------------------------------------------------------------------------
# --label-mapping wiring (Click Path → label_mapping_file str)
# ---------------------------------------------------------------------------


class TestLabelMappingWiring:
    """``--label-mapping`` is a Click ``Path`` that must land in
    ``cfg.dataset.label_mapping_file`` (a ``str``), NOT in
    ``cfg.dataset.label_mapping`` (the *parsed* ``dict[str, int] | None``).

    The Click param name is ``label_mapping_path`` (distinct from the
    ``DatasetConfig.label_mapping`` field) precisely so
    ``cli_utils.collect_cli_overrides`` doesn't accidentally pass a Path
    into the dict field. This test locks in that wiring.
    """

    def test_label_mapping_path_routes_to_file_field_not_dict_field(
        self,
        runner: CliRunner,
        tmp_path,
    ):
        """--label-mapping <file> must set cfg.dataset.label_mapping_file (str)
        and leave cfg.dataset.label_mapping (dict) untouched at this stage."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        # Sentinel mapping file; existence matters because Click validates the path.
        label_file = tmp_path / "labels.json"
        label_file.write_text(json.dumps({"cat": 0, "dog": 1}), encoding="utf-8")

        captured_cfg: dict = {}

        def _fake_evaluate(cfg):
            captured_cfg["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch(
                "winml.modelkit.commands.eval._resolve_label_mapping",
                return_value=None,
            ),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "microsoft/resnet-50",
                    "--task",
                    "image-classification",
                    "--label-mapping",
                    str(label_file),
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured_cfg["cfg"]

        # The CLI Path must land in label_mapping_file as a str — the field
        # is serialized via to_dict(), so a Path would break JSON output.
        assert cfg.dataset.label_mapping_file == str(label_file)
        assert isinstance(cfg.dataset.label_mapping_file, str)

        # label_mapping is the *parsed* dict and must stay at its default
        # (None) until _resolve_label_mapping loads it at eval time. If the
        # Click Path ever leaks into this field, this assertion fails — that
        # was the bug introduced when ``collect_cli_overrides`` saw a Click
        # param named ``label_mapping`` matching a same-named dataclass field.
        assert cfg.dataset.label_mapping is None


# ---------------------------------------------------------------------------
# Per-task default dataset resolution
# ---------------------------------------------------------------------------


class TestPerTaskDefaultDataset:
    """When the user does not provide --dataset, the per-task default dataset
    (path, split, columns_mapping, ...) must reach the evaluator. Only
    ``samples`` is carried over from the user's CLI value.

    Regression guard for the bug where Click's ``--split validation`` default
    silently clobbered the per-task default split (e.g. coco→"val",
    cifar100→"test"), making the per-task split values dead code.
    """

    @staticmethod
    def _run_and_capture(runner: CliRunner, args: list[str]):
        """Invoke the eval CLI, letting ``evaluate()`` run end-to-end with
        ``load_model`` and the evaluator class stubbed. Returns the cfg
        observed by the evaluator (i.e. after default-injection)."""
        import importlib

        from winml.modelkit.commands.eval import eval as eval_cmd

        evaluate_mod = importlib.import_module("winml.modelkit.eval.evaluate")

        captured_cfg = {}

        class _FakeEvaluator:
            def __init__(self, cfg, _model):
                captured_cfg["cfg"] = cfg

            def compute(self):
                return {"accuracy": 1.0}

        with (
            patch.object(evaluate_mod, "load_model", return_value=object()),
            patch.object(
                evaluate_mod,
                "get_evaluator_class",
                return_value=_FakeEvaluator,
            ),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(eval_cmd, args, obj={"debug": False})

        assert result.exit_code == 0, result.output
        return captured_cfg["cfg"]

    @pytest.mark.parametrize(
        ("task", "expected_path", "expected_split"),
        [
            ("object-detection", "detection-datasets/coco", "val"),
            ("zero-shot-classification", "fancyzhx/ag_news", "test"),
            ("zero-shot-image-classification", "uoft-cs/cifar100", "test"),
            ("image-classification", "timm/mini-imagenet", "test"),
        ],
    )
    def test_per_task_default_split_reaches_evaluator(
        self,
        runner: CliRunner,
        task: str,
        expected_path: str,
        expected_split: str,
    ):
        cfg = self._run_and_capture(
            runner,
            ["-m", "some/model", "--task", task],
        )
        assert cfg.dataset.path == expected_path
        assert cfg.dataset.split == expected_split

    def test_user_samples_preserved_when_default_dataset_used(
        self,
        runner: CliRunner,
    ):
        """``--samples N`` must NOT be clobbered by the per-task default's samples
        when the user didn't provide ``--dataset``.
        """
        cfg = self._run_and_capture(
            runner,
            [
                "-m",
                "some/model",
                "--task",
                "image-classification",
                "--samples",
                "4",
            ],
        )
        # Per-task default path filled in:
        assert cfg.dataset.path == "timm/mini-imagenet"
        # ...but user-set --samples preserved.
        assert cfg.dataset.samples == 4

    def test_user_split_ignored_when_default_dataset_used(
        self,
        runner: CliRunner,
    ):
        """When falling back to the per-task default dataset, the default owns
        the split. ``--split`` is intentionally ignored (only ``samples`` is
        carried over from the user). Users wanting a different split must
        also pass ``--dataset``.
        """
        cfg = self._run_and_capture(
            runner,
            [
                "-m",
                "some/model",
                "--task",
                "image-classification",
                "--split",
                "train",
            ],
        )
        assert cfg.dataset.split == "test"  # the default's split wins

    def test_user_column_merged_when_default_dataset_used(
        self,
        runner: CliRunner,
    ):
        """``--column`` overrides are preserved when the default dataset fills
        in: the default only supplies columns the user did not provide, so an
        explicit ``--column`` wins while the remaining defaults fill in.
        """
        cfg = self._run_and_capture(
            runner,
            [
                "-m",
                "some/model",
                "--task",
                "text-classification",
                "--column",
                "input_column=my_text",
            ],
        )
        # User's --column wins for input_column; the default supplies the rest.
        assert cfg.dataset.columns_mapping == {
            "input_column": "my_text",
            "second_input_column": "sentence2",
        }

    def test_scoring_columns_preserved_for_text_generation_default(
        self,
        runner: CliRunner,
    ):
        """The text-generation scoring parameters (num_tokens / seqlen) survive
        default-dataset injection, so they are usable without repeating
        ``--dataset``. The default only fills the missing ``input_column``.
        """
        cfg = self._run_and_capture(
            runner,
            [
                "-m",
                "some/model",
                "--task",
                "text-generation",
                "--column",
                "num_tokens=1024",
                "--column",
                "seqlen=512",
            ],
        )
        assert cfg.dataset.path == "Salesforce/wikitext"
        assert cfg.dataset.columns_mapping == {
            "input_column": "text",
            "num_tokens": "1024",
            "seqlen": "512",
        }

    def test_user_streaming_ignored_when_default_dataset_used(
        self,
        runner: CliRunner,
    ):
        """``--streaming`` is ignored when the default dataset fills in;
        the default's ``streaming`` value wins.
        """
        # fill-mask default has streaming=True; user passing nothing should
        # still get streaming=True (from default), not the Click default False.
        cfg = self._run_and_capture(
            runner,
            ["-m", "some/model", "--task", "fill-mask"],
        )
        assert cfg.dataset.streaming is True

    def test_user_dataset_name_ignored_when_default_dataset_used(
        self,
        runner: CliRunner,
    ):
        """``--dataset-name`` is ignored when the default dataset fills in.
        Only ``samples`` is carried over from the user's config.
        """
        cfg = self._run_and_capture(
            runner,
            [
                "-m",
                "some/model",
                "--task",
                "text-classification",
                "--dataset-name",
                "sst2",
            ],
        )
        # Default's name ("mrpc") wins; user's --dataset-name dropped.
        assert cfg.dataset.name == "mrpc"

    def test_default_dataset_logs_warning(
        self,
        runner: CliRunner,
        caplog,
    ):
        """When falling back to the default dataset, a warning is emitted
        listing the default and the ignored options.
        """
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.eval.evaluate"):
            self._run_and_capture(
                runner,
                ["-m", "some/model", "--task", "image-classification"],
            )
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "--dataset not specified" in m
            and "image-classification" in m
            and "timm/mini-imagenet" in m
            for m in msgs
        ), f"expected warning not found in {msgs!r}"


# ---------------------------------------------------------------------------
# Build-pipeline flags ignored for pre-built ONNX inputs
# ---------------------------------------------------------------------------


class TestPrebuiltOnnxIgnoredBuildFlags:
    """A pre-built ONNX path with skip_build (the default) makes the build
    flags (--no-quant/--no-optimize/--no-analyze/--max-optim-iterations)
    no-ops, so the command warns they were ignored."""

    @staticmethod
    def _run(runner: CliRunner, args: list[str]):
        """Invoke eval with ``evaluate`` stubbed so only the CLI front-half
        (config resolution + warnings) runs. Returns the CliRunner result.

        ``commands.eval`` imports ``evaluate`` lazily via ``from ..eval import
        evaluate``, so the stub is installed on the ``winml.modelkit.eval``
        package where that import resolves it."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        with (
            patch("winml.modelkit.eval.evaluate", return_value=object()),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            return runner.invoke(eval_cmd, args, obj={"debug": False})

    def test_no_quant_warns_for_prebuilt_onnx(
        self,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "-m",
                    str(onnx_file),
                    "--model-id",
                    "some/model",
                    "--task",
                    "image-classification",
                    "--no-quant",
                    "--max-optim-iterations",
                    "5",
                ],
            )
        assert result.exit_code == 0, result.output
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "--no-quant" in m and "--max-optim-iterations" in m and "pre-built ONNX" in m
            for m in msgs
        ), f"expected ignored-build-flags warning not found in {msgs!r}"

    def test_no_warning_when_flags_left_default(
        self,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        """Default build flags emit no ignored-flags warning."""
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "-m",
                    str(onnx_file),
                    "--model-id",
                    "some/model",
                    "--task",
                    "image-classification",
                ],
            )
        assert result.exit_code == 0, result.output
        msgs = [r.getMessage() for r in caplog.records]
        assert not any("ignored for pre-built ONNX inputs (no build runs" in m for m in msgs), (
            f"unexpected ignored-build-flags warning in {msgs!r}"
        )


class TestIgnoredCacheFlags:
    @staticmethod
    def _run(runner: CliRunner, args: list[str]):
        from winml.modelkit.commands.eval import eval as eval_cmd

        with (
            patch("winml.modelkit.eval.evaluate", return_value=object()),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            return runner.invoke(eval_cmd, args, obj={"debug": False})

    @pytest.mark.parametrize("cache_flag", ["--use-cache", "--no-use-cache", "--rebuild"])
    def test_prebuilt_onnx_warns_for_explicit_cache_control(
        self,
        cache_flag: str,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                ["-m", str(onnx_file), "--model-id", "some/model", cache_flag],
            )

        assert result.exit_code == 0, result.output
        assert any(
            f"{cache_flag} ignored for pre-built ONNX inputs" in record.getMessage()
            for record in caplog.records
        )

    def test_defaults_do_not_warn(self, runner: CliRunner, onnx_file, caplog):
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                ["-m", str(onnx_file), "--model-id", "some/model"],
            )

        assert result.exit_code == 0, result.output
        assert not any(
            "--use-cache ignored" in record.getMessage()
            or "--no-use-cache ignored" in record.getMessage()
            or "--rebuild ignored" in record.getMessage()
            for record in caplog.records
        )

    def test_config_values_name_their_source(
        self,
        runner: CliRunner,
        onnx_file,
        tmp_path,
        caplog,
    ):
        import logging as _logging

        config_path = tmp_path / "eval_config.json"
        config_path.write_text(
            json.dumps({"eval": {"use_cache": False, "rebuild": True}}),
            encoding="utf-8",
        )

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "--config",
                    str(config_path),
                    "-m",
                    str(onnx_file),
                    "--model-id",
                    "some/model",
                ],
            )

        assert result.exit_code == 0, result.output
        messages = [record.getMessage() for record in caplog.records]
        assert any("use_cache=false from --config" in message for message in messages)
        assert any("rebuild=true from --config" in message for message in messages)
        assert not any("--no-use-cache ignored" in message for message in messages)

    def test_two_onnx_comparison_honors_build_enabled(
        self,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "-m",
                    str(onnx_file),
                    "--mode",
                    "compare",
                    "--reference",
                    str(onnx_file),
                    "--no-skip-build",
                    "--rebuild",
                    "--no-optimize",
                ],
            )

        assert result.exit_code == 0, result.output
        assert not any(
            "ignored for two-ONNX comparisons" in record.getMessage() for record in caplog.records
        )

    def test_genai_bundle_warns_with_runtime_cache_wording(
        self,
        runner: CliRunner,
        tmp_path,
        caplog,
    ):
        import logging as _logging

        bundle = tmp_path / "genai-model"
        bundle.mkdir()
        (bundle / "genai_config.json").write_text("{}", encoding="utf-8")

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "-m",
                    str(bundle),
                    "--task",
                    "text-generation",
                    "--no-skip-build",
                    "--no-use-cache",
                    "--rebuild",
                    "--no-quant",
                    "--no-optimize",
                ],
            )

        assert result.exit_code == 0, result.output
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "--no-use-cache, --rebuild ignored for GenAI bundles" in message
            and "do not govern the GenAI runtime _compiled/ cache" in message
            for message in messages
        )
        assert any(
            "--no-quant, --no-optimize ignored for GenAI bundles" in message
            and "no model build pipeline runs" in message
            for message in messages
        )

    def test_inferred_genai_task_warns_with_runtime_cache_wording(
        self,
        runner: CliRunner,
        tmp_path,
        caplog,
    ):
        import importlib
        import logging as _logging

        eval_module = importlib.import_module("winml.modelkit.eval.evaluate")
        bundle = tmp_path / "genai-model"
        bundle.mkdir()
        (bundle / "genai_config.json").write_text("{}", encoding="utf-8")

        with (
            patch.object(eval_module, "_infer_task", return_value="text-generation"),
            caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"),
        ):
            result = self._run(
                runner,
                [
                    "-m",
                    str(bundle),
                    "--model-id",
                    "some/model",
                    "--no-use-cache",
                ],
            )

        assert result.exit_code == 0, result.output
        assert any(
            "--no-use-cache ignored for GenAI bundles" in record.getMessage()
            and "do not govern the GenAI runtime _compiled/ cache" in record.getMessage()
            for record in caplog.records
        )

    def test_evaluator_managed_composite_warns_even_with_build_enabled(
        self,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"):
            result = self._run(
                runner,
                [
                    "-m",
                    f"encoder={onnx_file}",
                    "--model-id",
                    "some/model",
                    "--task",
                    "mask-generation",
                    "--no-skip-build",
                    "--rebuild",
                ],
            )

        assert result.exit_code == 0, result.output
        assert any(
            "--rebuild ignored for evaluator-managed composite inputs" in record.getMessage()
            for record in caplog.records
        )

    def test_inferred_evaluator_managed_task_warns(
        self,
        runner: CliRunner,
        onnx_file,
        caplog,
    ):
        import importlib
        import logging as _logging

        eval_module = importlib.import_module("winml.modelkit.eval.evaluate")
        with (
            patch.object(eval_module, "_infer_task", return_value="mask-generation"),
            caplog.at_level(_logging.WARNING, logger="winml.modelkit.commands.eval"),
        ):
            result = self._run(
                runner,
                [
                    "-m",
                    f"encoder={onnx_file}",
                    "--model-id",
                    "some/model",
                    "--no-skip-build",
                    "--rebuild",
                ],
            )

        assert result.exit_code == 0, result.output
        assert any(
            "--rebuild ignored for evaluator-managed composite inputs" in record.getMessage()
            for record in caplog.records
        )


# ---------------------------------------------------------------------------
# --format json
# ---------------------------------------------------------------------------


class TestEvalFormatJson:
    """Test --format json produces structured JSON to stdout."""

    @pytest.mark.parametrize("output_format", ["json", "text"])
    def test_eval_preserves_worker_stdout_and_routes_progress(self, tmp_path, output_format):
        import sys
        from concurrent.futures import ThreadPoolExecutor

        from winml.modelkit.commands.eval import eval as eval_cmd
        from winml.modelkit.export.htp import ExportStep, HTPExportMonitor

        output = tmp_path / "report.json"
        args = [
            "-m",
            "test/model",
            "--task",
            "text-classification",
            "--device",
            "cpu",
            "--dataset",
            "test-data",
            "--format",
            output_format,
            "--output",
            str(output),
        ]

        def export_in_worker():
            assert sys.stdout is not sys.stderr
            with HTPExportMonitor(
                str(tmp_path / "export.onnx"), verbose=False, enable_report=False
            ) as monitor:
                monitor.update(ExportStep.MODEL_PREP, model_class="test-model")

        def from_pretrained(*args, **kwargs):
            pool.submit(export_in_worker).result(timeout=10)
            return object()

        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch("winml.modelkit.session.resolve_device"),
            patch("winml.modelkit.session.WinMLEPRegistry"),
            patch(
                "winml.modelkit.models.WinMLAutoModel.from_pretrained", side_effect=from_pretrained
            ),
            patch("winml.modelkit.export.htp.monitor.MetadataWriter"),
            patch("winml.modelkit.eval.evaluate.get_evaluator_class") as resolve,
        ):
            resolve.return_value.return_value.compute.return_value = {}
            result = CliRunner().invoke(eval_cmd, args)

        assert result.exit_code == 0, result.output
        if output_format == "json":
            assert json.loads(result.stdout) == json.loads(output.read_text(encoding="utf-8"))
            assert "Loading model" in result.stderr
            assert "HTP ONNX export process" in result.stderr
            assert "Model preparation" in result.stderr
            assert "Export summary" in result.stderr
        else:
            assert "Loading model" in result.stdout
            assert "Evaluation:" in result.stdout

    def test_format_json_produces_valid_json(self):
        """_write_and_display with json_mode=True emits parseable JSON."""
        from unittest.mock import MagicMock

        from winml.modelkit.commands.eval import _write_and_display

        mock_result = MagicMock()
        mock_result.to_dict.return_value = {
            "mode": "onnx",
            "model_id": "microsoft/resnet-50",
            "metrics": {"top1_accuracy": 0.741},
        }

        from click.testing import CliRunner

        runner = CliRunner()
        with runner.isolated_filesystem():
            import io

            buf = io.StringIO()
            with patch(
                "winml.modelkit.commands.eval.click.echo",
                side_effect=lambda x: buf.write(x),
            ):
                _write_and_display(mock_result, None, json_mode=True)

            output = buf.getvalue()
            parsed = json.loads(output)
            assert parsed["model_id"] == "microsoft/resnet-50"
            assert parsed["metrics"]["top1_accuracy"] == 0.741

    def test_format_json_with_output_file(self, tmp_path):
        """--format json + --output should emit JSON to stdout AND save file."""
        from unittest.mock import MagicMock

        from winml.modelkit.commands.eval import _write_and_display

        mock_result = MagicMock()
        mock_result.to_dict.return_value = {
            "mode": "onnx",
            "model_id": "test/model",
            "metrics": {"accuracy": 0.9},
        }

        output_file = tmp_path / "result.json"

        import io

        buf = io.StringIO()
        with patch("winml.modelkit.commands.eval.click.echo", side_effect=lambda x: buf.write(x)):
            _write_and_display(mock_result, output_file, json_mode=True)

        # stdout has JSON
        parsed = json.loads(buf.getvalue())
        assert parsed["model_id"] == "test/model"

        # File also has JSON
        assert output_file.exists()
        file_data = json.loads(output_file.read_text())
        assert file_data["model_id"] == "test/model"

    def test_format_json_and_output_map_non_finite_metrics_to_null(
        self, runner: CliRunner, tmp_path
    ):
        """Non-finite metrics serialize as strict JSON null in stdout and --output."""
        import math

        import torch

        from winml.modelkit.commands.eval import eval as eval_cmd
        from winml.modelkit.eval.evaluate import EvalResult
        from winml.modelkit.eval.metrics import PseudoPerplexityMetric

        metric = PseudoPerplexityMetric()
        metric.update(token_log_probs=torch.tensor([-710.0], dtype=torch.float32))
        computed = metric.compute()
        assert math.isinf(computed["pseudo_perplexity"])
        assert computed["nll"] == 710.0

        def _reject_constant(token: str) -> None:
            raise ValueError(f"Non-standard JSON constant: {token}")

        output_file = tmp_path / "eval_overflow.json"

        def _fake_evaluate(cfg, *, progress_console=None):
            return EvalResult(config=cfg, metrics=computed, num_samples=1)

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
        ):
            cli_res = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "bert-base-uncased",
                    "--task",
                    "fill-mask",
                    "--format",
                    "json",
                    "--output",
                    str(output_file),
                ],
                obj={"debug": False},
            )

        assert cli_res.exit_code == 0, cli_res.output
        stdout_data = json.loads(cli_res.stdout, parse_constant=_reject_constant)
        file_data = json.loads(
            output_file.read_text(encoding="utf-8"), parse_constant=_reject_constant
        )

        for payload in (stdout_data, file_data):
            assert payload["metrics"]["pseudo_perplexity"] is None
            assert payload["metrics"]["nll"] == 710.0

    def test_format_text_shows_report(self):
        """json_mode=False should call display_eval_report (default behavior)."""
        from unittest.mock import MagicMock

        from winml.modelkit.commands.eval import _write_and_display

        mock_result = MagicMock()
        mock_result.to_dict.return_value = {"metrics": {}}
        mock_result.config.model_id = "test"
        mock_result.config.task = "cls"
        mock_result.config.device = "cpu"
        mock_result.config.dataset.path = None
        mock_result.config.dataset.samples = 100
        mock_result.config.model_path = None
        mock_result.metrics = {}

        with patch("winml.modelkit.commands.eval.display_eval_report") as mock_display:
            _write_and_display(mock_result, None, json_mode=False)
            mock_display.assert_called_once()

    def test_help_shows_format_option(self, runner: CliRunner):
        """--format flag must appear in --help output."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])
        assert result.exit_code == 0
        assert "--format" in result.output
        assert "json" in result.output

    def test_invalid_format_rejected(self, runner: CliRunner):
        """An invalid --format value must be rejected by Click."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["-m", "test", "--format", "xml"])
        assert result.exit_code != 0


class TestDisplayEvalReportHeader:
    """The report header/detail lines render a readable model name for every input shape."""

    def _render(self, config) -> str:
        from rich.console import Console

        from winml.modelkit.commands.eval import display_eval_report
        from winml.modelkit.eval.evaluate import EvalResult

        console = Console(record=True, width=200)
        display_eval_report(EvalResult(config=config, metrics={}, num_samples=1), console)
        return console.export_text()

    def test_composite_model_path_dict_renders_readable_not_dict_repr(self):
        from winml.modelkit.eval import WinMLEvaluationConfig

        text = self._render(
            WinMLEvaluationConfig(
                model_path={"encoder": "enc.onnx", "decoder": "dec.onnx"},
                task="image-to-text",
            )
        )
        # Header joins the sub-model paths; detail lines list them per role ...
        assert "enc.onnx" in text
        assert "dec.onnx" in text
        assert "Model (encoder):" in text
        # ... and never leak a raw Python dict repr.
        assert "{'encoder'" not in text

    def test_compare_runtime_ort_shows_candidate_ep(self):
        from winml.modelkit.eval import WinMLEvaluationConfig

        text = self._render(
            WinMLEvaluationConfig(
                model_path="candidate.onnx",
                reference_path="reference.onnx",
                runtime="winml-runtime",
                backend="ort",
                ep="dml",
                mode="compare",
            )
        )

        assert "Candidate EP: dml" in text

    def test_two_onnx_compare_shows_candidate_path_without_model_id(self):
        from winml.modelkit.eval import WinMLEvaluationConfig

        text = self._render(
            WinMLEvaluationConfig(
                model_path="cand.onnx",
                reference_path="ref.onnx",
                mode="compare",
            )
        )
        assert "Evaluation: cand.onnx" in text
        assert "Candidate:  cand.onnx" in text
        assert "Candidate runtime: winml-ort" in text
        assert "Candidate device: auto" in text
        assert "Candidate EP: auto" in text
        assert "Reference:  ref.onnx" in text
        assert "Reference runtime: winml-ort" in text
        assert "Reference device: cpu" in text
        assert "Reference EP: auto" in text


# ---------------------------------------------------------------------------
# HuggingFace export overrides (--shape-config/--input-specs/--export-config/
# --dynamic-axes) — parity with winml build/perf.
# ---------------------------------------------------------------------------


class TestEvalExportOverrides:
    """Export/shape overrides only affect the HF-build path; ignored for ONNX."""

    def _write(self, path, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_help_shows_export_options(self, runner: CliRunner):
        from winml.modelkit.commands.eval import eval as eval_cmd

        result = runner.invoke(eval_cmd, ["--help"])
        assert result.exit_code == 0
        for flag in ("--shape-config", "--input-specs", "--export-config", "--dynamic-axes"):
            assert flag in result.output

    def test_apply_export_overrides_hf_sets_fields(self, tmp_path):
        """HF input: overrides are parsed onto the config."""
        from winml.modelkit.commands.eval import _apply_export_overrides
        from winml.modelkit.eval.config import WinMLEvaluationConfig

        input_specs = self._write(
            tmp_path / "inputs.json",
            {"pixel_values": {"dtype": "float32", "shape": ["batch", 3, 224, 224]}},
        )
        export_config = self._write(tmp_path / "export.json", {"opset_version": 18})
        dynamic_axes = self._write(tmp_path / "da.json", {"pixel_values": {"0": "batch"}})
        shape_config = self._write(tmp_path / "shape.json", {"height": 224, "width": 224})

        cfg = WinMLEvaluationConfig(model_id="microsoft/resnet-50", model_path=None)
        _apply_export_overrides(cfg, shape_config, input_specs, export_config, dynamic_axes)

        assert cfg.shape_config == {"height": 224, "width": 224}
        assert cfg.export_overrides is not None
        assert cfg.export_overrides["opset_version"] == 18
        assert cfg.export_overrides["dynamic_axes"] == {"pixel_values": {"0": "batch"}}
        assert cfg.export_overrides["input_tensors"][0].name == "pixel_values"
        assert cfg.export_overrides["input_tensors"][0].shape == ("batch", 3, 224, 224)

    def test_apply_export_overrides_merges_over_config_file(self, tmp_path):
        """CLI sub-keys win but config-file sub-keys the CLI didn't set survive.

        Simulates a config file having populated ``export_overrides`` (via
        merge_config) before ``_apply_export_overrides`` runs. A sparse CLI dict
        must shallow-merge over it, not replace it wholesale (config-file
        explicit > CLI default).
        """
        from winml.modelkit.commands.eval import _apply_export_overrides
        from winml.modelkit.eval.config import WinMLEvaluationConfig

        # Only --input-specs on the CLI; export_config/dynamic_axes come from the
        # (pre-populated) config-file layer.
        input_specs = self._write(
            tmp_path / "inputs.json",
            {"pixel_values": {"dtype": "float32", "shape": ["batch", 3, 224, 224]}},
        )

        cfg = WinMLEvaluationConfig(model_id="microsoft/resnet-50", model_path=None)
        cfg.export_overrides = {
            "opset_version": 17,
            "dynamic_axes": {"pixel_values": {"0": "batch"}},
        }

        _apply_export_overrides(cfg, None, input_specs, None, None)

        # CLI-provided key added, config-file keys preserved.
        assert cfg.export_overrides["input_tensors"][0].name == "pixel_values"
        assert cfg.export_overrides["opset_version"] == 17
        assert cfg.export_overrides["dynamic_axes"] == {"pixel_values": {"0": "batch"}}

    def test_apply_export_overrides_cli_overrides_same_key(self, tmp_path):
        """When the CLI and config file set the same sub-key, the CLI wins."""
        from winml.modelkit.commands.eval import _apply_export_overrides
        from winml.modelkit.eval.config import WinMLEvaluationConfig

        export_config = self._write(tmp_path / "export.json", {"opset_version": 18})

        cfg = WinMLEvaluationConfig(model_id="microsoft/resnet-50", model_path=None)
        cfg.export_overrides = {"opset_version": 17}

        _apply_export_overrides(cfg, None, None, export_config, None)

        assert cfg.export_overrides["opset_version"] == 18

    def test_apply_export_overrides_onnx_warns_and_skips(self, tmp_path, caplog):
        """Pre-built ONNX input: overrides are dropped with a warning."""
        from winml.modelkit.commands.eval import _apply_export_overrides
        from winml.modelkit.eval.config import WinMLEvaluationConfig

        dynamic_axes = self._write(tmp_path / "da.json", {"input_ids": {"0": "batch"}})
        shape_config = self._write(tmp_path / "shape.json", {"height": 224})

        cfg = WinMLEvaluationConfig(model_id="microsoft/resnet-50", model_path="model.onnx")
        with caplog.at_level("WARNING"):
            _apply_export_overrides(cfg, shape_config, None, None, dynamic_axes)

        assert cfg.export_overrides is None
        assert cfg.shape_config is None
        assert "ignored for pre-built ONNX" in caplog.text
        assert "--shape-config" in caplog.text
        assert "--dynamic-axes" in caplog.text

    def test_apply_export_overrides_none_is_noop(self):
        """No flags provided: config stays untouched, no parsing/warnings."""
        from winml.modelkit.commands.eval import _apply_export_overrides
        from winml.modelkit.eval.config import WinMLEvaluationConfig

        cfg = WinMLEvaluationConfig(model_id="m", model_path="model.onnx")
        _apply_export_overrides(cfg, None, None, None, None)
        assert cfg.shape_config is None
        assert cfg.export_overrides is None

    def test_load_model_hf_threads_export_overrides(self):
        """load_model forwards export overrides as a sparse {"export": ...} dict."""
        from unittest.mock import MagicMock

        from winml.modelkit.eval.config import WinMLEvaluationConfig
        from winml.modelkit.eval.evaluate import load_model

        cfg = WinMLEvaluationConfig(
            model_id="microsoft/resnet-50",
            task="image-classification",
            device="cpu",
            shape_config={"height": 480, "width": 480},
            export_overrides={"dynamic_axes": {"pixel_values": {"0": "batch"}}},
        )
        with patch(
            "winml.modelkit.models.auto.WinMLAutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as mock_fp:
            load_model(cfg)

        kwargs = mock_fp.call_args.kwargs
        assert kwargs["config"] == {"export": {"dynamic_axes": {"pixel_values": {"0": "batch"}}}}
        assert kwargs["shape_config"] == {"height": 480, "width": 480}

    def test_load_model_hf_export_overrides_with_no_quant(self):
        """--no-quant + export overrides fold quant:None into the sparse override."""
        from unittest.mock import MagicMock

        from winml.modelkit.eval.config import WinMLEvaluationConfig
        from winml.modelkit.eval.evaluate import load_model

        cfg = WinMLEvaluationConfig(
            model_id="microsoft/resnet-50",
            task="image-classification",
            device="cpu",
            quant=False,
            export_overrides={"opset_version": 18},
        )
        with patch(
            "winml.modelkit.models.auto.WinMLAutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as mock_fp:
            load_model(cfg)

        assert mock_fp.call_args.kwargs["config"] == {
            "export": {"opset_version": 18},
            "quant": None,
        }

    def test_load_model_hf_no_overrides_passes_none(self):
        """No overrides (quant default): from_pretrained gets config=None, shape_config=None."""
        from unittest.mock import MagicMock

        from winml.modelkit.eval.config import WinMLEvaluationConfig
        from winml.modelkit.eval.evaluate import load_model

        cfg = WinMLEvaluationConfig(
            model_id="microsoft/resnet-50",
            task="image-classification",
            device="cpu",
        )
        with patch(
            "winml.modelkit.models.auto.WinMLAutoModel.from_pretrained",
            return_value=MagicMock(),
        ) as mock_fp:
            load_model(cfg)

        assert mock_fp.call_args.kwargs["config"] is None
        assert mock_fp.call_args.kwargs["shape_config"] is None

    def test_cli_hf_forwards_export_overrides(self, runner: CliRunner, tmp_path):
        """End-to-end: CLI export flags land on the evaluated config (HF path)."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        input_specs = self._write(
            tmp_path / "inputs.json",
            {"pixel_values": {"dtype": "float32", "shape": ["batch", 3, 224, 224]}},
        )
        export_config = self._write(tmp_path / "export.json", {"opset_version": 18})
        dynamic_axes = self._write(tmp_path / "da.json", {"pixel_values": {"0": "batch"}})
        shape_config = self._write(tmp_path / "shape.json", {"height": 224, "width": 224})

        captured: dict = {}

        def _fake_evaluate(cfg):
            captured["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    "microsoft/resnet-50",
                    "--task",
                    "image-classification",
                    "--shape-config",
                    str(shape_config),
                    "--input-specs",
                    str(input_specs),
                    "--export-config",
                    str(export_config),
                    "--dynamic-axes",
                    str(dynamic_axes),
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured["cfg"]
        assert cfg.shape_config == {"height": 224, "width": 224}
        assert cfg.export_overrides["opset_version"] == 18
        assert cfg.export_overrides["dynamic_axes"] == {"pixel_values": {"0": "batch"}}
        assert cfg.export_overrides["input_tensors"][0].name == "pixel_values"

    def test_cli_onnx_ignores_export_overrides(self, runner: CliRunner, tmp_path, onnx_file):
        """End-to-end: CLI export flags are dropped for a pre-built ONNX input."""
        from winml.modelkit.commands.eval import eval as eval_cmd

        dynamic_axes = self._write(tmp_path / "da.json", {"pixel_values": {"0": "batch"}})

        captured: dict = {}

        def _fake_evaluate(cfg):
            captured["cfg"] = cfg

            class _R:
                config = cfg
                metrics = {"accuracy": 1.0}  # noqa: RUF012

                def to_dict(self):
                    return {"metrics": self.metrics, "config": cfg.to_dict()}

            return _R()

        with (
            patch("winml.modelkit.eval.evaluate", side_effect=_fake_evaluate),
            patch("winml.modelkit.commands.eval._resolve_device", return_value=None),
            patch("winml.modelkit.commands.eval._write_and_display", return_value=None),
        ):
            result = runner.invoke(
                eval_cmd,
                [
                    "-m",
                    str(onnx_file),
                    "--model-id",
                    "microsoft/resnet-50",
                    "--task",
                    "image-classification",
                    "--dynamic-axes",
                    str(dynamic_axes),
                ],
                obj={"debug": False},
            )

        assert result.exit_code == 0, result.output
        cfg = captured["cfg"]
        assert cfg.export_overrides is None
        assert cfg.shape_config is None

    def test_to_dict_export_overrides_json_safe(self):
        """to_dict serializes InputTensorSpec-bearing overrides to JSON-safe dicts."""
        from winml.modelkit.eval.config import WinMLEvaluationConfig
        from winml.modelkit.onnx import InputTensorSpec

        cfg = WinMLEvaluationConfig(
            model_id="m",
            shape_config={"height": 480},
            export_overrides={
                "opset_version": 18,
                "dynamic_axes": {"input_ids": {"0": "batch"}},
                "input_tensors": [
                    InputTensorSpec(name="input_ids", dtype="int64", shape=("batch", "seq"))
                ],
            },
        )
        d = cfg.to_dict()
        assert d["shape_config"] == {"height": 480}
        # Must round-trip through json.dumps without a TypeError.
        dumped = json.loads(json.dumps(d["export_overrides"]))
        assert dumped["opset_version"] == 18
        assert dumped["input_tensors"][0]["name"] == "input_ids"
        assert dumped["input_tensors"][0]["shape"] == ["batch", "seq"]
