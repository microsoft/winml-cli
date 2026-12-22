# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Tests for ``ActionGroup`` — the Click ``Group`` subclass that
auto-instruments every registered subcommand with WinML CLI telemetry."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
from click.testing import CliRunner

from winml.modelkit.telemetry import ActionGroup, Telemetry
from winml.modelkit.telemetry import telemetry as telemetry_mod
from winml.modelkit.utils import PartialSupportError, resolve_model_input


# `_reset_telemetry_singleton` (autouse) comes from tests/conftest.py.
# `enabled_telemetry` comes from tests/unit/telemetry/conftest.py.


def _with_mock_logger(t: Telemetry) -> MagicMock:
    """Replace ``t._logger`` with a ``MagicMock`` and return it."""
    t._logger = MagicMock()
    return t._logger


def test_action_group_registers_subcommand(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def build():
        click.echo("built")

    # Pre-create the singleton and mock the logger so this test does not
    # spin up a real BatchLogRecordProcessor thread / network exporter.
    telemetry = Telemetry.get_or_init()
    _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["build"])
    assert result.exit_code == 0
    assert "built" in result.output


def test_heartbeat_and_action_emitted_on_success(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("--device")
    @click.option("--ep")
    def build(device, ep):
        click.echo("built")

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["build", "--device", "NPU", "--ep", "QNN"])
    assert result.exit_code == 0

    emit_calls = mock_logger.emit.call_args_list
    event_names = [str(c.args[0].body) for c in emit_calls]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIAction"]

    action_record = emit_calls[1].args[0]
    attrs = dict(action_record.attributes)
    assert attrs["action_name"] == "build"
    assert attrs["device"] == "NPU"
    assert attrs["ep"] == "QNN"
    assert attrs["success"] is True
    assert attrs["outcome"] == "success"
    assert isinstance(attrs["duration_ms"], int)


def test_command_without_device_or_ep_params_sends_null(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def analyze():
        click.echo("analyzed")

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    runner.invoke(cli, ["analyze"])
    action_record = mock_logger.emit.call_args_list[1].args[0]
    attrs = dict(action_record.attributes)
    assert attrs["device"] is None
    assert attrs["ep"] is None


def test_exception_emits_error_and_action_failure(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def blowup():
        raise ValueError("boom")

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["blowup"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)

    event_names = [str(c.args[0].body) for c in mock_logger.emit.call_args_list]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIError", "WinMLCLIAction"]

    action_record = mock_logger.emit.call_args_list[2].args[0]
    action_attrs = dict(action_record.attributes)
    assert action_attrs["success"] is False
    assert action_attrs["outcome"] == "failure"


@pytest.mark.parametrize(
    ("exit_code", "expected_success"),
    [(1, False), (2, False), (0, True)],
)
def test_systemexit_marks_success_by_exit_code(enabled_telemetry, exit_code, expected_success):
    """``SystemExit`` is recorded as failure only for non-zero codes.

    Regression: ``SystemExit`` inherits from ``BaseException``, not
    ``Exception``, so it slips past ``except Exception`` and the finally
    block would otherwise always emit ``success=True`` — masking
    ``sys.exit(1)`` paths in commands like ``analyze``.
    """

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def cmd():
        import sys

        sys.exit(exit_code)

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["cmd"])
    assert result.exit_code == exit_code

    # No WinMLCLIError — SystemExit is an intentional exit, not a crash.
    event_names = [str(c.args[0].body) for c in mock_logger.emit.call_args_list]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIAction"]
    action_record = mock_logger.emit.call_args_list[1].args[0]
    action_attrs = dict(action_record.attributes)
    assert action_attrs["success"] is expected_success
    assert action_attrs["outcome"] == ("success" if expected_success else "failure")


@pytest.mark.parametrize(
    ("exit_code", "expected_success"),
    [(1, False), (2, False), (0, True)],
)
def test_click_ctx_exit_marks_success_by_exit_code(enabled_telemetry, exit_code, expected_success):
    """``ctx.exit(N)`` must behave like ``sys.exit(N)``: clean intentional
    exit, success reflects the exit code, and no ``WinMLCLIError`` event.

    ``click.exceptions.Exit`` inherits from ``RuntimeError`` (i.e. is an
    ``Exception``), so without a dedicated handler it falls through to
    the catch-all ``except Exception`` and gets logged as a Python crash.
    """

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.pass_context
    def cmd(ctx):
        ctx.exit(exit_code)

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["cmd"])
    assert result.exit_code == exit_code

    event_names = [str(c.args[0].body) for c in mock_logger.emit.call_args_list]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIAction"]
    action_record = mock_logger.emit.call_args_list[1].args[0]
    action_attrs = dict(action_record.attributes)
    assert action_attrs["success"] is expected_success
    assert action_attrs["outcome"] == ("success" if expected_success else "failure")


def test_partial_support_error_is_not_reported_as_failure(enabled_telemetry):
    """``PartialSupportError`` is a valid negative analysis result (exit 1),
    not a command failure. Telemetry must record ``success=True`` and
    ``outcome="partial_support"`` without emitting ``WinMLCLIError``, while
    preserving exit code 1."""

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def analyze():
        raise PartialSupportError

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    result = runner.invoke(cli, ["analyze"])
    assert result.exit_code == 1

    event_names = [str(c.args[0].body) for c in mock_logger.emit.call_args_list]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIAction"]
    action_record = mock_logger.emit.call_args_list[1].args[0]
    action_attrs = dict(action_record.attributes)
    assert action_attrs["action_name"] == "analyze"
    assert action_attrs["success"] is True
    assert action_attrs["outcome"] == "partial_support"


def test_disabled_telemetry_emits_nothing(monkeypatch):
    """Empty iKey -> Telemetry disabled -> no emits, no crash."""
    monkeypatch.setattr("winml.modelkit.telemetry.constants.INSTRUMENTATION_KEY", "")

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def build():
        click.echo("built")

    runner = CliRunner()
    result = runner.invoke(cli, ["build"])
    assert result.exit_code == 0


def test_group_help_does_not_init_telemetry(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def build():
        click.echo("built")

    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    # Telemetry singleton must not even have been materialized — that is
    # what proves no prompt and no emit would ever happen for --help.
    assert telemetry_mod._INSTANCE is None


def test_group_version_does_not_init_telemetry(enabled_telemetry):
    """``--version`` must short-circuit inside Click's parameter parsing
    before any subcommand ``invoke`` runs, so the Telemetry singleton is
    never built (mirrors ``--help``)."""

    @click.group(cls=ActionGroup)
    @click.version_option(version="1.2.3", prog_name="winml")
    def cli():
        pass

    @cli.command()
    def build():
        click.echo("built")

    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "1.2.3" in result.output
    assert telemetry_mod._INSTANCE is None


def test_subcommand_help_does_not_emit(enabled_telemetry):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    def build():
        click.echo("built")

    runner = CliRunner()
    result = runner.invoke(cli, ["build", "--help"])
    assert result.exit_code == 0
    # Subcommand --help short-circuits inside Click's parsing before
    # the wrapped invoke runs, so no emits.
    if telemetry_mod._INSTANCE is not None:
        logger = telemetry_mod._INSTANCE._logger
        assert logger is None or not logger.emit.called


@pytest.mark.parametrize(
    ("model_arg", "expected_model_id"),
    [
        ("microsoft/resnet-50", "microsoft/resnet-50"),
        ("customer-private/project-secret/missing.onnx", "<local:.onnx>"),
        (r"C:\Users\alice\x.onnx", "<local:.onnx>"),
        ("resnet_out/model.onnx", "<local:.onnx>"),
        (r"C:\Users\alice\qwen3-0.6b-bundle", "<local:dir>"),
    ],
)
def test_action_records_scrubbed_model_id(enabled_telemetry, model_arg, expected_model_id):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", default=None)
    def perf(model):
        pass

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    runner.invoke(cli, ["perf", "-m", model_arg])
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == expected_model_id


def test_action_records_hub_onnx_repo_id_only_after_verified_resolution(
    enabled_telemetry, tmp_path
):
    """A three-segment Hub ONNX ref emits ``org/repo`` only when the command
    actually verified Hub provenance via ``resolve_model_input``. When Hub
    resolution fails or never runs (e.g. missing relative local path), the
    reference stays anonymized as ``<local:.onnx>``."""
    downloaded = tmp_path / "vision_encoder_int8.onnx"
    downloaded.write_bytes(b"")

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", default=None)
    def perf(model):
        resolve_model_input(model)

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    with patch("winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path", return_value=downloaded):
        result = runner.invoke(
            cli,
            ["perf", "-m", "onnx-community/sam3-tracker-ONNX/onnx/vision_encoder_int8.onnx"],
        )
    assert result.exit_code == 0
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == "onnx-community/sam3-tracker-ONNX"

    # Subsequent invocation with a missing 3-segment local path that fails Hub
    # resolution must NOT leak directory names or retain the prior invocation's
    # verified Hub ID.
    mock_logger.emit.reset_mock()
    with patch(
        "winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path",
        side_effect=RuntimeError("Repository Not Found"),
    ):
        result = runner.invoke(
            cli,
            ["perf", "-m", "customer-private/project-secret/missing.onnx"],
        )
    assert result.exit_code != 0
    action_records = [
        c.args[0]
        for c in mock_logger.emit.call_args_list
        if str(c.args[0].body) == "WinMLCLIAction"
    ]
    assert len(action_records) == 1
    assert dict(action_records[0].attributes)["model_id"] == "<local:.onnx>"


def test_action_anonymizes_inaccessible_three_segment_path_on_failing_command(
    enabled_telemetry, monkeypatch
):
    """Regression for PR #1591 review: a failing command with a string-valued
    ``-m`` pointing at an inaccessible local path must anonymize it, even when
    ``Path.stat`` raises ``PermissionError``."""

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", default=None)
    def perf(model):
        raise click.ClickException("cannot open model")

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    def _deny(self, *args, **kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "stat", _deny)

    result = CliRunner().invoke(
        cli,
        ["perf", "-m", "customer-private/project-secret/locked.onnx"],
    )
    assert result.exit_code != 0
    action_records = [
        c.args[0]
        for c in mock_logger.emit.call_args_list
        if str(c.args[0].body) == "WinMLCLIAction"
    ]
    assert len(action_records) == 1
    assert dict(action_records[0].attributes)["model_id"] == "<local:.onnx>"


def test_action_does_not_attribute_secondary_hub_reference_to_local_model(
    enabled_telemetry, tmp_path
):
    """Resolving a secondary Hub ONNX ref (e.g. ``--reference``) must not
    override the anonymized local ``-m/--model`` value."""
    local_model = tmp_path / "candidate.onnx"
    local_model.write_bytes(b"")
    ref_downloaded = tmp_path / "reference.onnx"
    ref_downloaded.write_bytes(b"")

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", multiple=True)
    @click.option("--reference", default=None)
    def eval_(model, reference):
        if reference:
            resolve_model_input(reference)

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    with patch("winml.modelkit.loader.onnx_hub.resolve_hf_onnx_path", return_value=ref_downloaded):
        result = CliRunner().invoke(
            cli,
            [
                "eval-",
                "-m",
                str(local_model),
                "--reference",
                "onnx-community/other-repo/onnx/ref.onnx",
            ],
        )
    assert result.exit_code == 0
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == "<local:.onnx>"


def test_action_accepts_path_typed_model(enabled_telemetry, tmp_path):
    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", type=click.Path(exists=True, path_type=Path))
    def analyze(model):
        (tmp_path / "analysis.json").write_text("{}")

    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"")
    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    result = CliRunner().invoke(cli, ["analyze", "-m", str(model_path)])

    assert (tmp_path / "analysis.json").exists()
    assert result.exit_code == 0
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == "<local:.onnx>"


def test_action_prefers_model_id_param(enabled_telemetry):
    """When a command exposes ``--model-id`` (eval/quantize), that clean
    HF id is recorded directly, bypassing the scrubbed ``-m`` value."""

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", default=None)
    @click.option("--model-id", "model_id", default=None)
    def eval_(model, model_id):
        pass

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    runner.invoke(cli, ["eval-", "-m", "x.onnx", "--model-id", "microsoft/resnet-50"])
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == "microsoft/resnet-50"


def test_action_scrubs_path_in_model_id_param(enabled_telemetry):
    """Defense-in-depth: --model-id is trusted to be a clean HF id but is not
    validated. A path passed there is still anonymized, never emitted verbatim.
    Regression for PR #1108 review."""

    @click.group(cls=ActionGroup)
    def cli():
        pass

    @cli.command()
    @click.option("-m", "--model", default=None)
    @click.option("--model-id", "model_id", default=None)
    def eval_(model, model_id):
        pass

    telemetry = Telemetry.get_or_init()
    mock_logger = _with_mock_logger(telemetry)

    runner = CliRunner()
    runner.invoke(cli, ["eval-", "--model-id", r"C:\Users\alice\secret.onnx"])
    action_record = mock_logger.emit.call_args_list[1].args[0]
    assert dict(action_record.attributes)["model_id"] == "<local:.onnx>"
