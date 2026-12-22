# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Integration tests for telemetry wiring in the top-level CLI."""

from unittest.mock import MagicMock, Mock, patch

from click.testing import CliRunner

from winml.modelkit.cli import main
from winml.modelkit.telemetry import ActionGroup, Telemetry
from winml.modelkit.telemetry import consent as consent_mod
from winml.modelkit.telemetry import telemetry as telemetry_mod


# `_reset_telemetry_singleton` (autouse) comes from tests/conftest.py.


def test_top_level_help_works():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0


def test_main_group_is_action_group():
    """Regression: ``winml`` must be an ``ActionGroup`` (directly or via
    a subclass like ``LazyGroup``) so every subcommand is auto-instrumented.
    Catches a future regression where someone replaces the Group class
    with a plain ``click.Group``."""
    assert isinstance(main, ActionGroup)


def test_no_telemetry_subcommand():
    """Regression: there is no ``winml telemetry`` subcommand. Consent
    is managed by editing ``%USERPROFILE%\\.winml\\config.json``."""
    runner = CliRunner()
    result = runner.invoke(main, ["telemetry", "--help"])
    assert result.exit_code != 0


def test_shutdown_telemetry_does_not_materialize_singleton():
    """Regression: ``_shutdown_telemetry`` (registered via
    ``ctx.call_on_close``) must not build a fresh Telemetry on the way
    out. Without the guard, a path that runs ``main``'s body but never
    reaches ``wrapped_invoke`` (e.g. a Click usage error after the
    group callback) would trigger first-run consent resolution during
    process shutdown in production builds with a real iKey.

    Calling the function directly exercises the guard regardless of the
    Click invocation path.
    """
    from winml.modelkit.cli import _shutdown_telemetry

    assert telemetry_mod._INSTANCE is None
    _shutdown_telemetry()
    assert telemetry_mod._INSTANCE is None


def test_analyze_partial_support_emits_partial_support_outcome(monkeypatch, tmp_path):
    """End-to-end CLI wiring: ``winml analyze`` returning partial support
    must exit with code 1 while emitting ``WinMLCLIAction`` with
    ``success=True`` and ``outcome="partial_support"`` (and no
    ``WinMLCLIError``)."""
    monkeypatch.setattr(consent_mod, "_CONFIG_PATH", tmp_path / "config.json")
    for var in (
        "CI",
        "TF_BUILD",
        "GITHUB_ACTIONS",
        "JENKINS_URL",
        "CODEBUILD_BUILD_ID",
        "BUILDKITE",
        "SYSTEM_TEAMFOUNDATIONCOLLECTIONURI",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "winml.modelkit.telemetry.constants.INSTRUMENTATION_KEY", "test-tenant-1234"
    )
    consent_mod._write_stored_consent("enabled")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    telemetry = Telemetry.get_or_init()
    mock_logger = MagicMock()
    telemetry._logger = mock_logger

    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"dummy")

    mock_result = Mock()
    mock_result.is_fully_supported.return_value = False
    mock_result.output.results = []
    mock_result.pattern_matching_by_ep = {}

    mock_analyzer = Mock()
    mock_analyzer.analyze.return_value = mock_result

    with (
        patch("winml.modelkit.analyze.ONNXStaticAnalyzer", return_value=mock_analyzer),
        patch("winml.modelkit.analyze.utils.ep_utils.has_any_rule_data", return_value=True),
    ):
        result = CliRunner().invoke(
            main,
            ["analyze", "-m", str(model_file), "--ep", "qnn", "--device", "NPU", "-q"],
        )

    assert result.exit_code == 1
    event_names = [str(c.args[0].body) for c in mock_logger.emit.call_args_list]
    assert event_names == ["WinMLCLIHeartbeat", "WinMLCLIAction"]
    attrs = dict(mock_logger.emit.call_args_list[1].args[0].attributes)
    assert attrs["action_name"] == "analyze"
    assert attrs["success"] is True
    assert attrs["outcome"] == "partial_support"
    assert attrs["model_id"] == "<local:.onnx>"
