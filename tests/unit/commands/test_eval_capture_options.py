# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Input interpretation and option compatibility for the public compare command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner

from winml.modelkit.cli import main
from winml.modelkit.eval import WinMLEvaluationConfig


if TYPE_CHECKING:
    from pathlib import Path


def test_whole_input_config_overrides_and_independent_reference_device(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    feed = tmp_path / "feed.npz"
    model.touch()
    feed.touch()
    config = tmp_path / "config.json"
    tensors = tmp_path / "candidate.npz"
    report = tmp_path / "receipt.json"
    config.write_text(
        json.dumps(
            {
                "eval": {
                    "mode": "compare",
                    "input_mode": "whole",
                    "model_path": str(model),
                    "input_data": str(feed),
                    "output_data": str(tensors),
                    "output_path": str(report),
                    "device": "gpu",
                    "device_luid": "0x00000000_0x00000007",
                    "ep": "dml",
                }
            }
        )
    )
    receipt = {"output": str(tensors), "metrics": {}}
    with patch("winml.modelkit._tensor_capture.capture_outputs", return_value=receipt) as capture:
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "--config",
                str(config),
                "--ep",
                "winmlcg",
                "--reference",
                str(model),
                "--reference-device",
                "gpu",
                "--reference-ep",
                "dml",
                "--reference-device-luid",
                "0x00000000_0x00000008",
                "--no-allow-cpu-fallback",
            ],
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == receipt
    capture.assert_called_once_with(
        model,
        feed,
        tensors,
        runtime="winml-ort",
        device="gpu",
        ep="winmlcg",
        device_luid="0x00000000_0x00000007",
        backend=None,
        allow_cpu_fallback=False,
        overwrite=False,
        reference=model,
        reference_device="gpu",
        reference_ep="dml",
        reference_device_luid="0x00000000_0x00000008",
        report_path=report,
    )


def test_whole_input_config_round_trip_omits_dataset_defaults() -> None:
    cfg = WinMLEvaluationConfig.from_dict(
        {
            "mode": "compare",
            "input_mode": "whole",
            "model_path": "model.onnx",
            "input_data": "feed.npz",
            "output_data": "result.npz",
            "allow_cpu_fallback": True,
        }
    )
    data = cfg.to_dict()
    assert data["input_mode"] == "whole"
    assert data["allow_cpu_fallback"] is True
    assert "dataset" not in data and "device" not in data
    assert WinMLEvaluationConfig.from_dict(data) == cfg


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--dataset", "unrelated"], "--dataset"),
        (["--reference-ep", "cpu"], "--reference"),
        (["--reference-device-luid", "0x00000000_0x00000008"], "--reference"),
        (["--schema"], "--schema"),
    ],
)
def test_whole_input_rejects_incompatible_options(
    tmp_path: Path, options: list[str], message: str
) -> None:
    model = tmp_path / "model.onnx"
    inputs = tmp_path / "input.npz"
    model.touch()
    inputs.touch()
    result = CliRunner().invoke(
        main,
        [
            "eval",
            "--mode",
            "compare",
            "--input-mode",
            "whole",
            "-m",
            str(model),
            "--input-data",
            str(inputs),
            "--output-data",
            str(tmp_path / "output.npz"),
            *options,
        ],
    )
    assert result.exit_code != 0
    assert message in result.output


@pytest.mark.parametrize(
    ("field", "value"), [("dataset", {"shuffle": True}), ("cgc_lowering_target", "dml")]
)
def test_whole_input_rejects_unsupported_config(tmp_path: Path, field: str, value: object) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"eval": {"mode": "compare", "input_mode": "whole", field: value}})
    )
    result = CliRunner().invoke(main, ["eval", "--config", str(config)])
    assert result.exit_code != 0
    assert f"eval.{field}" in result.output


@pytest.mark.parametrize(
    "options",
    [
        ["--output-data", "out.npz"],
        ["--no-allow-cpu-fallback"],
    ],
)
def test_sampled_compare_rejects_whole_input_options(options: list[str]) -> None:
    result = CliRunner().invoke(main, ["eval", "--mode", "compare", *options])
    assert result.exit_code != 0
    assert "--input-mode whole" in result.output


@pytest.mark.parametrize("input_mode", ["whole", "samples"])
def test_explicit_input_mode_requires_compare_mode(input_mode: str) -> None:
    result = CliRunner().invoke(main, ["eval", "--input-mode", input_mode])
    assert result.exit_code != 0
    assert "--mode compare" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--input-mode", "batch"], "Invalid value"),
        (["--whole-feed"], "No such option"),
        (["--cgc-lowering-target", "dml"], "No such option"),
    ],
)
def test_unrecognized_option_is_rejected(args: list[str], message: str) -> None:
    result = CliRunner().invoke(main, ["eval", "--mode", "compare", *args])
    assert result.exit_code != 0
    assert message in result.output and args[0] in result.output


@pytest.mark.parametrize(
    ("config_entry", "options"),
    [
        ({"input_mode": "batch"}, []),
        ({"input_mode": True}, []),
        ({"whole_feed": True}, []),
        ({"whole_feed": True}, ["--schema", "--task", "fill-mask"]),
    ],
)
def test_invalid_input_config_is_reported(
    tmp_path: Path, config_entry: dict[str, object], options: list[str]
) -> None:
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"eval": {"mode": "compare", **config_entry}}))
    result = CliRunner().invoke(main, ["eval", "--config", str(config), *options])
    assert result.exit_code != 0
    assert "input_mode" in result.output or "--input-mode" in result.output


def test_capture_is_not_a_separate_public_mode() -> None:
    result = CliRunner().invoke(main, ["eval", "--mode", "capture"])
    assert result.exit_code != 0
    assert "Invalid value for '--mode'" in result.output


def test_whole_input_requires_a_reference_or_an_output(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    feed = tmp_path / "input.npz"
    model.touch()
    feed.touch()
    result = CliRunner().invoke(
        main,
        [
            "eval",
            "--mode",
            "compare",
            "--input-mode",
            "whole",
            "-m",
            str(model),
            "--input-data",
            str(feed),
        ],
    )
    assert result.exit_code != 0
    assert "--reference" in result.output and "--output-data" in result.output


def test_whole_input_requires_explicit_input(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    model.touch()
    result = CliRunner().invoke(
        main,
        [
            "eval",
            "--mode",
            "compare",
            "--input-mode",
            "whole",
            "-m",
            str(model),
            "--reference",
            str(model),
        ],
    )
    assert result.exit_code != 0
    assert "--input-data" in result.output


@pytest.mark.parametrize("override", [[], ["--input-mode", "samples"]])
def test_schema_respects_input_mode_precedence(tmp_path: Path, override: list[str]) -> None:
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"eval": {"mode": "compare", "input_mode": "whole"}}))
    result = CliRunner().invoke(
        main, ["eval", "--schema", "--task", "fill-mask", "--config", str(config), *override]
    )
    if override:
        assert result.exit_code == 0, result.output
        assert "fill-mask" in result.output
    else:
        assert result.exit_code != 0
        assert "--schema" in result.output and "--input-mode whole" in result.output


def test_missing_whole_input_reference_fails_before_backend(tmp_path: Path) -> None:
    model = tmp_path / "candidate.onnx"
    feed = tmp_path / "feed.npz"
    model.touch()
    np.savez(feed, x=np.array([1.0], dtype=np.float32))
    reference = tmp_path / "missing.onnx"
    with patch("winml.modelkit._ort_capture.capture_ort") as execute:
        result = CliRunner().invoke(
            main,
            [
                "eval",
                "--mode",
                "compare",
                "--input-mode",
                "whole",
                "-m",
                str(model),
                "--device",
                "gpu",
                "--ep",
                "dml",
                "--input-data",
                str(feed),
                "--output-data",
                str(tmp_path / "output.npz"),
                "--reference",
                str(reference),
            ],
        )
    assert result.exit_code != 0
    assert "reference" in result.output.lower()
    execute.assert_not_called()
