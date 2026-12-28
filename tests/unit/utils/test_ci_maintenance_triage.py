# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for scripts/ci/maintenance_triage.py and ci-maintenance-chain.yml."""

from __future__ import annotations

import json
import os
import runpy
import time
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "maintenance_triage.py"
MODULE = runpy.run_path(str(SCRIPT))
run_maintenance = MODULE["run_maintenance"]


@pytest.fixture(autouse=True)
def isolate_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.mark.parametrize(
    "field",
    [
        "runId",
        "runAttempt",
        "sourceCommit",
        "workflowSha",
        "group",
        "schemaVersion",
        "attempts",
        "actionTaken",
        "finalExitCode",
        "remediated",
        "escalationPath",
    ],
)
def test_reject_unrelated_receipt(tmp_path: Path, field: str) -> None:
    identity = {"runId": "12", "runAttempt": "1", "group": "commands", "workflowSha": "merge"}
    parent = {**identity, "commit": "checkout", "schemaVersion": 1}
    (tmp_path / "run.json").write_text(json.dumps(parent), encoding="utf-8")
    aggregate = MODULE["aggregate_ci_receipts"]
    assert aggregate(tmp_path, "12")["unverifiedGroups"] == ["commands"]
    output = tmp_path / "summary"
    run_maintenance(repo_root=tmp_path, artifacts_dir=tmp_path, output_dir=output)
    assert "recovery is unknown" in (output / "maintenance-summary.md").read_text(encoding="utf-8")
    path = tmp_path / "self-heal-receipt.json"
    initial = {
        "attempt": 1,
        "kind": "initial",
        "command": ["pytest"],
        "exitCode": 1,
        "failureClass": "dependency",
        "logFile": "attempt-1.log",
    }
    restore = {
        "attempt": 2,
        "kind": "dependency-restore",
        "command": ["uv", "sync"],
        "exitCode": 0,
        "failureClass": "success",
        "logFile": "attempt-2-restore.log",
    }
    retry = {
        **initial,
        "attempt": 3,
        "kind": "revalidation",
        "exitCode": 0,
        "failureClass": "success",
        "logFile": "attempt-3-revalidate.log",
    }
    receipt = {
        **identity,
        "schemaVersion": 1,
        "sourceCommit": "checkout",
        "remediated": True,
        "failureClass": "dependency",
        "actionTaken": "dependency-restore-and-revalidate",
        "attempts": [initial, restore, retry],
        "finalExitCode": 0,
        "recordedAt": "2026-01-01T00:00:00Z",
        "escalationPath": None,
        "quarantinePath": None,
    }
    path.write_text(json.dumps({**receipt, "attempts": [initial, restore]}), encoding="utf-8")
    assert aggregate(tmp_path, "12")["unverifiedGroups"] == ["commands"]
    path.write_text(json.dumps({**receipt, field: "other"}), encoding="utf-8")
    result = aggregate(tmp_path, "12")
    assert result["receiptCount"] == result["remediatedCount"] == 0
    assert result["unverifiedGroups"] == ["commands"]
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert aggregate(tmp_path, "12")["remediatedCount"] == 1


def test_cleanup_preserves_nested_output(tmp_path: Path) -> None:
    output = tmp_path / "temp" / "reports" / "latest"
    output.mkdir(parents=True)
    marker = output / "keep.txt"
    marker.touch()
    run_maintenance(repo_root=tmp_path, output_dir=output, cleanup_temp_days=0, apply_cleanup=True)
    assert marker.is_file()


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("fresh_child", [False, True])
def test_cleanup_checks_nested_activity(tmp_path: Path, apply: bool, fresh_child: bool) -> None:
    directory = tmp_path / "temp" / "workspace"
    nested = directory / "nested"
    nested.mkdir(parents=True)
    log = nested / "running.log"
    log.write_text("still active", encoding="utf-8")
    now = time.time()
    old = now - 10 * 86400
    for path in (log, nested, directory):
        os.utime(path, (old, old))
    if fresh_child:
        os.utime(log, (now, now))
    cleanup = MODULE["run_bounded_temp_cleanup"](
        tmp_path, apply=apply, now_epoch=now, max_age_days=7
    )
    expected = [] if fresh_child else ["temp/workspace"]
    assert cleanup["staleCandidates"] == expected
    assert cleanup["removed"] == (expected if apply else [])
    assert log.exists() is (fresh_child or not apply)


def test_cleanup_preserves_unreadable_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    directory = tmp_path / "temp" / "workspace"
    directory.mkdir(parents=True)
    old = time.time() - 10 * 86400
    os.utime(directory, (old, old))
    original = Path.iterdir

    def iterdir(path):
        if path == directory:
            raise PermissionError("Cannot inspect workspace")
        return original(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    cleanup = MODULE["run_bounded_temp_cleanup"](tmp_path, apply=True)
    assert cleanup["staleCandidates"] == cleanup["removed"] == []
    assert directory.is_dir()


def test_maintenance_triage_aggregates_receipts_and_is_idempotent(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    receipts = tmp_path / "receipts"
    out_dir = tmp_path / "out"
    (repo / "temp").mkdir(parents=True)
    receipts.mkdir(parents=True)

    (receipts / "self-heal-receipt.json").write_text(
        json.dumps(
            {
                "group": "commands",
                "failureClass": "transient",
                "remediated": True,
                "finalExitCode": 0,
            }
        ),
        encoding="utf-8",
    )
    (receipts / "diagnosis.json").write_text(
        json.dumps(
            {
                "status": "parsed",
                "counts": {"total": 10, "passed": 9, "failed": 1, "errors": 0, "skipped": 0},
                "failures": [{"name": "test_regression"}],
            }
        ),
        encoding="utf-8",
    )

    first = run_maintenance(
        repo_root=repo,
        output_dir=out_dir,
        artifacts_dir=receipts,
        apply_cleanup=False,
    )
    second = run_maintenance(
        repo_root=repo,
        output_dir=out_dir,
        artifacts_dir=receipts,
        apply_cleanup=False,
    )

    assert first["triage"]["receiptCount"] == 1
    assert first["triage"]["remediatedCount"] == 1
    assert first["triage"]["failingTests"] == ["test_regression"]
    assert first["changed"] is True
    assert first["repeatNoOp"] is False

    assert second["contentDigest"] == first["contentDigest"]
    assert second["changed"] is False
    assert second["repeatNoOp"] is True
    assert (out_dir / "maintenance-report.json").is_file()
    assert (out_dir / "maintenance-summary.md").is_file()


def test_bounded_temp_cleanup_respects_dry_run_and_age_threshold(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    temp_dir = repo / "temp"
    temp_dir.mkdir(parents=True)
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    out_dir = tmp_path / "out"

    stale = temp_dir / "stale.log"
    fresh = temp_dir / "fresh.log"
    stale.write_text("old", encoding="utf-8")
    fresh.write_text("new", encoding="utf-8")

    old_epoch = time.time() - (10 * 86400)
    os.utime(stale, (old_epoch, old_epoch))

    dry_report = run_maintenance(
        repo_root=repo,
        output_dir=out_dir,
        artifacts_dir=receipts,
        cleanup_temp_days=7,
        apply_cleanup=False,
    )
    assert dry_report["cleanup"]["staleCandidates"] == ["temp/stale.log"]
    assert dry_report["cleanup"]["removed"] == []
    assert stale.exists()

    applied_report = run_maintenance(
        repo_root=repo,
        output_dir=out_dir,
        artifacts_dir=receipts,
        cleanup_temp_days=7,
        apply_cleanup=True,
    )
    assert applied_report["cleanup"]["removed"] == ["temp/stale.log"]
    assert not stale.exists()
    assert fresh.exists()


def test_triage_matches_run_and_attempt(tmp_path: Path) -> None:
    artifacts = tmp_path / "reports"
    artifacts.mkdir()
    identity = {"runId": "12", "runAttempt": "1", "group": "commands", "workflowSha": "merge"}
    (artifacts / "run.json").write_text(json.dumps(identity), encoding="utf-8")
    (artifacts / "dependencies.json").write_text(
        json.dumps({**identity, "steps": [{"outcome": "network"}, {"outcome": "success"}]}),
        encoding="utf-8",
    )
    aggregate = MODULE["aggregate_ci_receipts"]
    assert aggregate(artifacts, "11", "1")["testRuns"] == []
    assert aggregate(artifacts, "12", "2")["testRuns"] == []
    matched = aggregate(artifacts, "12", "1")["testRuns"]
    assert len(matched) == 1
    assert matched[0]["dependencyOutcomes"] == ["network", "success"]


@pytest.mark.parametrize("field", ["runId", "runAttempt", "group", "workflowSha"])
@pytest.mark.parametrize("invalid", ["other", None, "", 1])
def test_triage_requires_dependency_identity(tmp_path: Path, field: str, invalid: object):
    identity = {"runId": "12", "runAttempt": "1", "group": "commands", "workflowSha": "merge"}
    parent = tmp_path / "run.json"
    dependencies = tmp_path / "dependencies.json"
    parent.write_text(json.dumps(identity), encoding="utf-8")
    receipt = {**identity, field: invalid, "steps": [{"outcome": "success"}]}
    dependencies.write_text(json.dumps(receipt), encoding="utf-8")
    aggregate = MODULE["aggregate_ci_receipts"]
    assert "dependencyOutcomes" not in aggregate(tmp_path)["testRuns"][0]
    if invalid != "other":
        # Matching invalid values must not be mistaken for a verified identity.
        parent.write_text(json.dumps({**identity, field: invalid}), encoding="utf-8")
        assert "dependencyOutcomes" not in aggregate(tmp_path)["testRuns"][0]
    if invalid is None:
        del receipt[field]
        dependencies.write_text(json.dumps(receipt), encoding="utf-8")
        without_field = {key: value for key, value in identity.items() if key != field}
        parent.write_text(json.dumps(without_field), encoding="utf-8")
        assert "dependencyOutcomes" not in aggregate(tmp_path)["testRuns"][0]


def test_ci_maintenance_chain_workflow_contract() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci-maintenance-chain.yml").read_text(
            encoding="utf-8"
        )
    )
    triggers = workflow.get("on") or workflow.get(True)
    assert "workflow_run" in triggers
    assert "WinML CLI CI" in triggers["workflow_run"]["workflows"]
    assert "schedule" in triggers
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    steps = workflow["jobs"]["maintenance"]["steps"]
    download = next(step for step in steps if "actions/download-artifact@" in step.get("uses", ""))
    assert download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    assert any("--artifacts-dir" in step.get("run", "") for step in steps)
    assert any("scripts/ci/maintenance_triage.py" in step.get("run", "") for step in steps)
