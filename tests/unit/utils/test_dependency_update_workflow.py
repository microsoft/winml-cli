# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise the manual workflow's input and artifact-status boundaries."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/dependency-update.yml").read_text())
STEPS = WORKFLOW["jobs"]["update"]["steps"]


def run_step(script, tmp_path, **values):
    shell = shutil.which("pwsh")
    assert shell, "PowerShell is required to validate this Windows workflow"
    return subprocess.run(  # noqa: S603
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference='Stop';" + script,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "outputs.txt"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "LOCKFILE": str(ROOT / "uv.lock"),
            **values,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize(
    ("package", "version", "valid"),
    [
        ("httpx", "", True),
        ("httpx", "0.28.1", True),
        ("--upgrade", "", False),
        ("httpx; exit 0", "", False),
        ("httpx", "1.0; exit 0", False),
        ("httpx", ">=1", False),
    ],
)
def test_request_validation(tmp_path, package, version, valid):
    step = next(s for s in STEPS if s.get("id") == "request")
    result = run_step(step["run"], tmp_path, PACKAGE=package, PACKAGE_VERSION=version)
    assert (result.returncode == 0) == valid, result.stderr
    assert (tmp_path / "outputs.txt").exists() == valid


@pytest.mark.parametrize("outcome", ["success", "failure", "skipped"])
def test_artifact_status_never_promotes_failed_or_skipped_validation(tmp_path, outcome):
    step = next(s for s in STEPS if s.get("name") == "Package result and validation status")
    result = run_step(
        step["run"],
        tmp_path,
        LOCK_OUTCOME="success",
        INSTALL_OUTCOME=outcome,
        TEST_OUTCOME="success",
        SMOKE_OUTCOME="success",
        SCOPE_OUTCOME="success",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads((tmp_path / "dependency-update/run.json").read_text(encoding="utf-8-sig"))
    assert data["validationPassed"] == (outcome == "success")
    assert data["outcomes"]["install"] == outcome
    assert (tmp_path / "dependency-update/uv.lock").read_bytes() == (ROOT / "uv.lock").read_bytes()


@pytest.mark.parametrize("step", [s for s in STEPS if "run" in s], ids=lambda s: s["name"])
def test_powershell_blocks_parse(step, tmp_path):
    script = """
    $errors = $null
    [System.Management.Automation.Language.Parser]::ParseInput(
        $env:WORKFLOW_SCRIPT, [ref]$null, [ref]$errors) | Out-Null
    if ($errors) { $errors | Out-String | Write-Error; exit 1 }
    """
    result = run_step(script, tmp_path, WORKFLOW_SCRIPT=step["run"])
    assert result.returncode == 0, result.stderr


def test_workflow_is_manual_read_only_and_preserves_artifacts():
    assert set(WORKFLOW[True]) == {"workflow_dispatch"}  # YAML 1.1 treats 'on' as True.
    assert WORKFLOW["permissions"] == {"contents": "read"}
    job = WORKFLOW["jobs"]["update"]
    assert "windows-11-arm" in job["runs-on"]
    assert job["env"]["UV_DEFAULT_INDEX"] == "https://pypi.org/simple"
    for step in STEPS:
        assert "inputs." not in step.get("run", "")
        assert not step.get("continue-on-error", False)
    upload = next(s for s in STEPS if "actions/upload-artifact@" in s.get("uses", ""))
    assert upload["if"] == "always()"
    lock = next(s for s in STEPS if s.get("id") == "lock")
    assert 'uv lock --upgrade-package "$requirement"' in lock["run"]
    assert "uv lock --check" in lock["run"]


def test_dependency_lookup_uses_supported_uv_tree_options(tmp_path):
    step = next(s for s in STEPS if s.get("id") == "lock")
    line = next(line for line in step["run"].splitlines() if "@(uv tree " in line)
    command = shlex.split(line.split("@(", 1)[1].rsplit(")", 1)[0])
    command[0] = shutil.which("uv") or "uv"
    package = WORKFLOW[True]["workflow_dispatch"]["inputs"]["package"]["default"]
    command = [package if arg == "$env:PACKAGE" else arg for arg in command]
    result = subprocess.run(  # noqa: S603
        [*command, "--offline", "--python", sys.executable],
        cwd=ROOT,
        env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "uv-cache")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
