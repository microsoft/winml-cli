# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise CI dependency recovery without changing the developer environment."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "install_dependencies.py"


@pytest.fixture
def results(tmp_path, monkeypatch):
    for name in ("TEST_GROUP", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA"):
        monkeypatch.setenv(name, name)
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    return tmp_path / "results" / "dependencies.json"


@pytest.mark.parametrize(
    ("diagnostic", "codes", "actions"),
    [
        ("Failed to fetch: deadline has elapsed", [1, 0, 0], ["sync", "retry", "revalidate"]),
        ("Failed to download: connection reset", [1, 2], ["sync", "retry"]),
        ("Failed to read from the cache", [2, 0, 1], ["sync", "restore", "revalidate"]),
        ("The lockfile needs to be updated", [2], ["sync"]),
        ("Failed to fetch: 403 Forbidden (connection reset)", [1], ["sync"]),
    ],
)
def test_recovery_is_bounded_and_preserves_failures(results, diagnostic, codes, actions):
    main = runpy.run_path(str(SCRIPT))["main"]
    attempts = [
        subprocess.CompletedProcess([], code, stderr=diagnostic if code else "") for code in codes
    ]
    with patch("subprocess.run", side_effect=attempts) as run, patch("time.sleep"):
        assert main() == codes[-1]

    receipt = json.loads(results.read_text(encoding="utf-8"))
    assert [step["exitCode"] for step in receipt["steps"]] == codes
    assert [step["action"] for step in receipt["steps"]] == actions
    assert diagnostic not in results.read_text(encoding="utf-8")
    for action, call in zip(actions, run.call_args_list, strict=True):
        command = call.args[0]
        assert "--locked" in command
        assert ("--no-cache" in command) == (action == "restore")
        assert ("--check" in command) == (action == "revalidate")


def test_real_locked_sync_and_missing_lock(results, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / ".venv"))
    monkeypatch.setenv("UV_OFFLINE", "1")

    def execute(*args):
        return subprocess.run(args, check=False, timeout=60)  # noqa: S603

    execute("uv", "init", "--bare", "--no-workspace", "--python", sys.executable).check_returncode()
    assert execute(sys.executable, str(SCRIPT)).returncode != 0
    assert not (tmp_path / "uv.lock").exists()
    execute("uv", "lock").check_returncode()
    main = runpy.run_path(str(SCRIPT))["main"]
    original_run = subprocess.run

    def fail_first_sync(command, **kwargs):
        if runner.call_count == 1:
            return subprocess.CompletedProcess(command, 1, stderr="Failed to read from the cache")
        return original_run(command, **kwargs)

    with patch("subprocess.run", side_effect=fail_first_sync) as runner:
        assert main() == 0
    assert [
        step["action"] for step in json.loads(results.read_text(encoding="utf-8"))["steps"]
    ] == [
        "sync",
        "restore",
        "revalidate",
    ]
    execute(sys.executable, str(SCRIPT)).check_returncode()
    assert json.loads(results.read_text(encoding="utf-8"))["steps"] == [
        {"action": "sync", "exitCode": 0, "outcome": "success"}
    ]
