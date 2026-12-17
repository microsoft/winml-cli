# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for scripts/ci/rollback_release.py and release-rollback.yml."""

from __future__ import annotations

import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "rollback_release.py"
MODULE = runpy.run_path(str(SCRIPT))
validate_target_ref = MODULE["validate_target_ref"]
build_rollback_plan = MODULE["build_rollback_plan"]
execute_rollback = MODULE["execute_rollback"]


@pytest.fixture(autouse=True)
def isolate_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.mark.parametrize(
    "ref",
    ["v0.2.0", "0.2", "release/0.2", "84752983ebd5fb99f08557261f5ad21a5af7f290"],
)
def test_validate_target_ref_accepts_safe_refs(ref: str) -> None:
    assert validate_target_ref(ref) == ref


@pytest.mark.parametrize("ref", ["", "-badflag", "v0.2..v0.3", "v0.2; rm -rf /"])
def test_validate_target_ref_rejects_unsafe_inputs(ref: str) -> None:
    with pytest.raises(ValueError, match="Target ref"):
        validate_target_ref(ref)


def test_dry_run_writes_plan_without_executing_commands(tmp_path: Path) -> None:
    out_dir = tmp_path / "rollback"
    with patch("subprocess.run") as mock_run:
        code, receipt = execute_rollback(
            component="docs",
            target_ref="0.2",
            results_dir=out_dir,
            dry_run=True,
            confirm_token="",
        )

    assert code == 0
    assert mock_run.call_count == 0
    assert receipt["mode"] == "dry-run"
    assert receipt["status"] == "planned"
    commands = receipt["plannedCommands"]
    assert [cmd[1] for cmd in commands] == ["rev-parse", "merge-base", "diff", "apply"]
    assert commands[2][-5:] == ["HEAD", "0.2^{commit}", "--", "docs", "mkdocs.yml"]
    assert (out_dir / "rollback-receipt.json").is_file()


@pytest.mark.parametrize("confirm", ["", "YES", "rollback"])
def test_apply_denied_without_exact_confirmation_token(tmp_path: Path, confirm: str) -> None:
    out_dir = tmp_path / "rollback"
    with patch("subprocess.run") as mock_run:
        code, receipt = execute_rollback(
            component="release",
            target_ref="v0.2.0",
            results_dir=out_dir,
            dry_run=False,
            confirm_token=confirm,
        )

    assert code == 2
    assert mock_run.call_count == 0
    assert receipt["status"] == "denied-missing-confirmation"
    saved = json.loads((out_dir / "rollback-receipt.json").read_text(encoding="utf-8"))
    assert saved["status"] == "denied-missing-confirmation"


def test_invalid_ref_raises_value_error(tmp_path: Path) -> None:
    out_dir = tmp_path / "rollback"
    with pytest.raises(ValueError, match="Target ref"):
        execute_rollback(
            component="release",
            target_ref="v0.1;whoami",
            results_dir=out_dir,
            dry_run=True,
            confirm_token="",
        )


def test_gated_apply_executes_plan_and_records_receipt(tmp_path: Path) -> None:
    out_dir = tmp_path / "rollback"
    planned = build_rollback_plan("release", "v0.2.0", out_dir)
    completed = [subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="") for cmd in planned]

    with patch("subprocess.run", side_effect=completed) as mock_run:
        code, receipt = execute_rollback(
            component="release",
            target_ref="v0.2.0",
            results_dir=out_dir,
            dry_run=False,
            confirm_token="ROLLBACK",  # noqa: S106 - explicit rollback confirmation phrase
        )

    assert code == 0
    assert mock_run.call_count == len(planned)
    assert receipt["mode"] == "apply"
    assert receipt["status"] == "patch-verified"
    assert planned[-1][:3] == ["git", "apply", "--check"]
    assert all(step["exitCode"] == 0 for step in receipt["executedSteps"])


def test_release_rollback_workflow_contract() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release-rollback.yml").read_text(encoding="utf-8")
    )
    triggers = workflow.get("on") or workflow.get(True)
    assert list(triggers.keys()) == ["workflow_dispatch"]
    job = workflow["jobs"]["rollback"]
    assert job["environment"] == "release-rollback"
    steps_text = "\n".join(step.get("run", "") for step in job["steps"])
    assert "scripts/ci/rollback_release.py" in steps_text
    assert workflow["permissions"] == {"contents": "read"}
    assert triggers["workflow_dispatch"]["inputs"]["apply"]["default"] is False
    assert "git revert" not in steps_text
    assert any(
        step.get("env", {}).get("ROLLBACK_CONFIRM") == "${{ inputs.confirm_rollback }}"
        for step in job["steps"]
    )
