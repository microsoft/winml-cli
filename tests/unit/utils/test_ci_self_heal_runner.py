# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for scripts/ci/self_heal_runner.py and its CI wiring."""

from __future__ import annotations

import io
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "self_heal_runner.py"
MODULE = runpy.run_path(str(SCRIPT))
classify_failure = MODULE["classify_failure"]
run_with_self_healing = MODULE["run_with_self_healing"]


@pytest.fixture(autouse=True)
def isolate_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.mark.parametrize("status", [0, 1])
def test_receipt_contract(tmp_path: Path, status: int) -> None:
    path = SCRIPT.parent / "schemas" / "v1" / "self-heal-receipt.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    command = [sys.executable, "-c", f"raise SystemExit({status})"]
    code, _ = run_with_self_healing(command, tmp_path, group="contract")
    assert code == status
    receipt = json.loads((tmp_path / "self-heal-receipt.json").read_text(encoding="utf-8"))
    jsonschema.validate(receipt, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**receipt, "schemaVersion": 2}, schema)


def test_non_utf8_console_retains_failure_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    command = [sys.executable, "-c", "print(chr(0x2603)); raise SystemExit(2)"]
    code, receipt = run_with_self_healing(command, tmp_path, group="encoding")
    assert code == 2
    assert receipt["finalExitCode"] == 2
    assert chr(0x2603) in (tmp_path / "attempt-1.log").read_text(encoding="utf-8")
    assert (tmp_path / "self-heal-receipt.json").is_file()


def test_log_is_visible_before_command_finishes(tmp_path: Path) -> None:
    log = tmp_path / "live.log"
    child = (
        "import pathlib, sys, time\n"
        "print('started', flush=True)\n"
        "deadline = time.monotonic() + 5\n"
        "while time.monotonic() < deadline:\n"
        "    if b'started' in pathlib.Path(sys.argv[1]).read_bytes(): break\n"
        "    time.sleep(0.02)\n"
        "else: raise SystemExit(1)\n"
    )
    code, _ = MODULE["_run_step"]([sys.executable, "-c", child, str(log)], log)
    assert code == 0


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("socket error: connection reset by peer during download", "transient"),
        ("HTTP 503 Service Unavailable - temporary failure in name resolution", "transient"),
        ("ModuleNotFoundError: No module named 'onnx'", "dependency"),
        ("Failed to read from the cache while syncing uv environment", "dependency"),
        ("error: release upload failed during twine upload", "deployment"),
        ("FAILED tests/unit/test_sample.py::test_math - AssertionError: 1 == 2", "regression"),
        # Security / auth failures must never be misclassified as transient.
        ("403 Forbidden: connection reset while fetching package", "regression"),
        ("hash mismatch detected during temporary network retry", "regression"),
    ],
)
def test_classify_failure_routes_distinct_classes(output: str, expected: str) -> None:
    assert classify_failure(output, exit_code=1) == expected


@pytest.mark.parametrize("dependency,fail_again", [(False, False), (False, True), (True, False)])
def test_preserve_initial_junit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: bool, fail_again: bool
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    error = (
        "ModuleNotFoundError(\"No module named 'onnx'\")"
        if dependency
        else "ConnectionResetError('connection reset by peer')"
    )
    (tmp_path / "test_child.py").write_text(
        "from pathlib import Path\n"
        "def test_child():\n"
        "    marker = Path('ran')\n"
        "    if not marker.exists():\n"
        "        marker.touch()\n"
        f"        raise {error}\n"
        f"    assert not {fail_again}, 'second failure'\n",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_child.py", "--junitxml=results.xml"]
    code, receipt = run_with_self_healing(
        command,
        tmp_path,
        cwd=tmp_path,
        backoff_seconds=0,
        restore_command=[sys.executable, "-c", "pass"] if dependency else None,
    )
    assert code == int(fail_again)
    initial = (tmp_path / "attempt-1.xml").read_text(encoding="utf-8")
    assert "<failure" in initial and "test_child" in initial
    assert receipt["attempts"][0]["junitReport"] == "attempt-1.xml"
    assert receipt["finalJunitReport"] == "results.xml"
    final = (tmp_path / "results.xml").read_text(encoding="utf-8")
    assert ("<failure" in final) == fail_again
    assert ("second failure" in final) == fail_again


def test_pass_on_first_attempt_writes_source_bound_receipt(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    cmd = [sys.executable, "-c", "print('all tests passed')"]

    exit_code, receipt = run_with_self_healing(
        cmd,
        results_dir,
        group="unit",
        backoff_seconds=0.0,
    )

    assert exit_code == 0
    assert receipt["failureClass"] == "success"
    assert receipt["actionTaken"] == "none"
    assert receipt["remediated"] is False
    assert len(receipt["attempts"]) == 1
    assert (results_dir / "self-heal-receipt.json").is_file()
    assert not (results_dir / "quarantine.json").exists()
    assert not (results_dir / "escalation.json").exists()


def test_transient_failure_retries_once_and_writes_quarantine_without_disabling_tests(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "attempt.txt"
    helper = tmp_path / "flaky.py"
    helper.write_text(
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(marker)!r})\n"
        "if not p.exists():\n"
        "    p.write_text('1', encoding='utf-8')\n"
        "    print('FAILED tests/unit/test_net.py::test_fetch')\n"
        "    print('socket error: connection reset by peer', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "print('passed on retry')\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"

    exit_code, receipt = run_with_self_healing(
        [sys.executable, str(helper)],
        results_dir,
        group="network",
        backoff_seconds=0.0,
    )

    assert exit_code == 0
    assert receipt["failureClass"] == "transient"
    assert receipt["actionTaken"] == "transient-retry-with-quarantine"
    assert receipt["remediated"] is True
    assert len(receipt["attempts"]) == 2
    assert receipt["quarantinePath"] == "quarantine.json"
    assert receipt["escalationPath"] is None

    quarantine = json.loads((results_dir / "quarantine.json").read_text(encoding="utf-8"))
    assert quarantine["testsDisabled"] is False
    assert quarantine["failureClass"] == "transient"
    assert quarantine["candidateTests"] == ["tests/unit/test_net.py::test_fetch"]
    assert not (results_dir / "escalation.json").exists()


def test_transient_failure_exhausted_escalates_and_stays_bounded(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    code = "import sys; print('503 service unavailable', file=sys.stderr); sys.exit(1)"
    cmd = [sys.executable, "-c", code]

    exit_code, receipt = run_with_self_healing(
        cmd,
        results_dir,
        group="network",
        backoff_seconds=0.0,
        max_retries=5,  # Must be clamped to 1.
    )

    assert exit_code == 1
    assert receipt["failureClass"] == "transient"
    assert receipt["remediated"] is False
    assert len(receipt["attempts"]) == 2
    assert (results_dir / "quarantine.json").is_file()
    assert (results_dir / "escalation.json").is_file()


def test_dependency_failure_runs_bounded_restore_and_revalidates(tmp_path: Path) -> None:
    restored_flag = tmp_path / "restored.flag"
    check_script = tmp_path / "check_dep.py"
    check_script.write_text(
        "import pathlib, sys\n"
        f"if not pathlib.Path({str(restored_flag)!r}).exists():\n"
        "    print(\"ModuleNotFoundError: No module named 'demo_dep'\", file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "print('revalidation passed')\n",
        encoding="utf-8",
    )
    restore_script = tmp_path / "restore_dep.py"
    restore_script.write_text(
        "import pathlib\n"
        f"pathlib.Path({str(restored_flag)!r}).write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"

    exit_code, receipt = run_with_self_healing(
        [sys.executable, str(check_script)],
        results_dir,
        group="deps",
        restore_command=[sys.executable, str(restore_script)],
        backoff_seconds=0.0,
    )

    assert exit_code == 0
    assert receipt["failureClass"] == "dependency"
    assert receipt["actionTaken"] == "dependency-restore-and-revalidate"
    assert receipt["remediated"] is True
    assert [a["kind"] for a in receipt["attempts"]] == [
        "initial",
        "dependency-restore",
        "revalidation",
    ]
    assert not (results_dir / "escalation.json").exists()


def test_dependency_failure_escalates_when_revalidation_fails(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    fail_code = (
        "import sys; print(\"ModuleNotFoundError: No module named 'broken'\", "
        "file=sys.stderr); sys.exit(2)"
    )
    failing_check = [sys.executable, "-c", fail_code]
    noop_restore = [sys.executable, "-c", "print('restore ran')"]

    exit_code, receipt = run_with_self_healing(
        failing_check,
        results_dir,
        group="deps",
        restore_command=noop_restore,
        backoff_seconds=0.0,
    )

    assert exit_code == 2
    assert receipt["failureClass"] == "dependency"
    assert receipt["remediated"] is False
    assert [a["kind"] for a in receipt["attempts"]] == [
        "initial",
        "dependency-restore",
        "revalidation",
    ]
    assert (results_dir / "escalation.json").is_file()


@pytest.mark.parametrize(
    ("stderr_text", "expected_class"),
    [
        ("FAILED tests/unit/test_core.py::test_contract\nAssertionError: mismatch", "regression"),
        ("release upload failed: artifact checksum mismatch", "deployment"),
    ],
)
def test_regression_and_deployment_fail_fast_with_escalation_receipt(
    tmp_path: Path, stderr_text: str, expected_class: str
) -> None:
    results_dir = tmp_path / "results"
    snippet = f"import sys; print({stderr_text!r}, file=sys.stderr); sys.exit(1)"
    cmd = [sys.executable, "-c", snippet]

    exit_code, receipt = run_with_self_healing(
        cmd,
        results_dir,
        group="core",
        restore_command=[sys.executable, "-c", "print('must not run')"],
        backoff_seconds=0.0,
    )

    assert exit_code == 1
    assert receipt["failureClass"] == expected_class
    assert receipt["actionTaken"] == "fail-fast-escalate"
    assert receipt["remediated"] is False
    assert len(receipt["attempts"]) == 1
    assert not (results_dir / "quarantine.json").exists()

    escalation = json.loads((results_dir / "escalation.json").read_text(encoding="utf-8"))
    assert escalation["failureClass"] == expected_class
    assert escalation["actionTaken"] == "fail-fast-escalate"
    assert escalation["attemptLogs"] == ["attempt-1.log"]
    assert "diffSummary" in escalation


def test_cli_reads_env_vars_and_writes_step_summary(tmp_path: Path) -> None:
    results_dir = tmp_path / "cli-results"
    summary_file = tmp_path / "summary.md"
    echo_script = tmp_path / "echo_args.py"
    echo_script.write_text("import sys; print('ARGS:', sys.argv[1:])\n", encoding="utf-8")

    env = {
        **os.environ,
        "RESULTS_DIR": str(results_dir),
        "TEST_GROUP": "remaining",
        "PYTEST_PATHS": "tests/unit/utils tests/cli",
        "PYTEST_JUNIT_XML": str(results_dir / "results.xml"),
        "GITHUB_STEP_SUMMARY": str(summary_file),
    }
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(SCRIPT), "--", sys.executable, str(echo_script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert proc.returncode == 0
    assert "tests/unit/utils" in proc.stdout
    assert "--junitxml=" in proc.stdout
    assert (results_dir / "self-heal-receipt.json").is_file()
    assert "Self-healing CI runner" in summary_file.read_text(encoding="utf-8")


def test_missing_command_escalates(tmp_path: Path) -> None:
    code, receipt = run_with_self_healing([str(tmp_path / "missing.exe")], tmp_path)
    assert code == 127
    assert receipt["actionTaken"] == "fail-fast-escalate"
    assert (tmp_path / "escalation.json").exists()


def test_colored_failure_summary() -> None:
    assert MODULE["_extract_failed_test_ids"]("\x1b[31mFAILED\x1b[0m test.py::case") == [
        "test.py::case"
    ]


def test_long_output_retains_final_diagnostic(tmp_path: Path) -> None:
    limit = MODULE["MAX_LOG_BYTES"]
    log = tmp_path / "long.log"
    command = [
        sys.executable,
        "-c",
        f"print('x' * {limit}); print('ModuleNotFoundError: missing'); exit(1)",
    ]
    code, output = MODULE["_run_step"](command, log)
    assert code == 1
    assert log.stat().st_size <= limit
    assert output.endswith("ModuleNotFoundError: missing\n")


def test_ci_workflows_wire_self_heal_runner_safely() -> None:
    ci_workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "modelkit-ci.yml").read_text(encoding="utf-8")
    )
    steps = ci_workflow["jobs"]["test"]["steps"]
    pytest_step = next(step for step in steps if step.get("id") == "pytest")
    assert "scripts/ci/self_heal_runner.py" in pytest_step["run"]
    assert "SELF_HEAL_RESTORE_CMD" in pytest_step["env"]

    remediation_workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci-self-heal.yml").read_text(encoding="utf-8")
    )
    triggers = remediation_workflow.get("on") or remediation_workflow.get(True)
    assert "workflow_run" in triggers
    assert remediation_workflow["permissions"] == {"contents": "read"}
    job = remediation_workflow["jobs"]["remediate"]
    assert "workflow_run.event == 'push'" in job["if"]
    intake = next(step for step in job["steps"] if step.get("id") == "intake")
    assert "ruff format --check" in intake["run"]
