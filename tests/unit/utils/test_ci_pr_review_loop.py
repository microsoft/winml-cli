# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for scripts/ci/pr_review_loop.py and governed review rules."""

from __future__ import annotations

import base64
import hashlib
import json
import runpy
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.fixture(autouse=True)
def isolate_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "pr_review_loop.py"
RULES_PATH = REPO_ROOT / ".github" / "review-rules.json"
MODULE = runpy.run_path(str(SCRIPT))
load_ruleset = MODULE["load_ruleset"]
active_rules = MODULE["active_rules"]
retired_rule_ids = MODULE["retired_rule_ids"]
evaluate_files = MODULE["evaluate_files"]
promote_rule = MODULE["promote_rule"]
retire_rule = MODULE["retire_rule"]
run_review = MODULE["run_review"]


def test_repo_ruleset_separates_active_and_retired_rules() -> None:
    ruleset, _ = load_ruleset(RULES_PATH)
    active_ids = {rule["id"] for rule in active_rules(ruleset)}
    retired_ids = set(retired_rule_ids(ruleset))

    assert "py313-arm64-bare-except-tuple" in active_ids
    assert "src-relative-imports-only" in active_ids
    assert "github-actions-pin-sha" in active_ids
    assert "pytest-no-unjustified-skip" in active_ids
    assert active_ids.isdisjoint(retired_ids)


def test_active_rules_detect_defects_and_exclude_retired_rules(tmp_path: Path) -> None:
    ruleset, _ = load_ruleset(RULES_PATH)
    (tmp_path / "src" / "winml" / "modelkit").mkdir(parents=True)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "tests" / "unit").mkdir(parents=True)

    py_src = tmp_path / "src" / "winml" / "modelkit" / "bad_mod.py"
    py_src.write_text(
        "from winml.modelkit.other import helper\n"
        "def f():\n"
        "    try:\n"
        "        return helper()\n"
        "    except ValueError, KeyError:\n"
        "        return None\n",
        encoding="utf-8",
    )
    wf = tmp_path / ".github" / "workflows" / "sample.yml"
    wf.write_text("steps:\n  - uses: actions/checkout@v7\n", encoding="utf-8")
    test_file = tmp_path / "tests" / "unit" / "test_bad.py"
    test_file.write_text(
        "import time\nimport pytest\nexample = '@pytest.mark.skip'\n"
        "@pytest.mark.skip\ndef test_a():\n    time.sleep(1)\n"
        "sample = '''Example:\n@pytest.mark.skip(reason='example')\n'''\n",
        encoding="utf-8",
    )

    findings = evaluate_files(
        tmp_path,
        [
            "src/winml/modelkit/bad_mod.py",
            ".github/workflows/sample.yml",
            "tests/unit/test_bad.py",
        ],
        ruleset,
    )
    found_ids = {item["ruleId"] for item in findings}
    assert found_ids == {
        "src-relative-imports-only",
        "py313-arm64-bare-except-tuple",
        "github-actions-pin-sha",
        "pytest-no-unjustified-skip",
    }
    assert [
        item["line"] for item in findings if item["ruleId"] == "pytest-no-unjustified-skip"
    ] == [4]


def test_governed_rule_lifecycle_promote_consume_retire_exclude(tmp_path: Path) -> None:
    rules_file = tmp_path / "review-rules.json"
    rules_file.write_text(
        json.dumps({"schemaVersion": 1, "rules": []}, indent=2),
        encoding="utf-8",
    )
    sample = tmp_path / "src" / "demo.py"
    sample.parent.mkdir(parents=True)
    sample.write_text("x = eval('1 + 1')\n", encoding="utf-8")

    # 1. Promote a learned rule with provenance.
    promote_rule(
        rules_file,
        rule_id="no-raw-eval",
        title="Avoid raw eval calls",
        severity="high",
        path_globs=["src/**/*.py"],
        pattern=r"\beval\(",
        guidance="Prevent unsafe dynamic evaluation.",
        origin="pr-review-finding#42",
    )

    # 2. Consume the promoted rule in a subsequent review run.
    out_active = tmp_path / "out-active"
    report_active = run_review(
        repo_root=tmp_path,
        rules_path=rules_file,
        output_dir=out_active,
        files=["src/demo.py"],
        head_sha="abc1234",
    )
    assert len(report_active["findings"]) == 1
    assert report_active["findings"][0]["ruleId"] == "no-raw-eval"
    assert "head=abc1234:" in report_active["dedupMarker"]

    # 3. Retire the rule with justification and verify exclusion.
    retire_rule(rules_file, rule_id="no-raw-eval", reason="Superseded by Ruff S307 in lint.yml")
    out_retired = tmp_path / "out-retired"
    report_retired = run_review(
        repo_root=tmp_path,
        rules_path=rules_file,
        output_dir=out_retired,
        files=["src/demo.py"],
        head_sha="abc1234",
    )
    assert len(report_retired["findings"]) == 0
    assert "no-raw-eval" in report_retired["retiredRuleIds"]
    assert report_retired["dedupMarker"] != report_active["dedupMarker"]


def test_pr_diff_tracks_occurrences_across_commits(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(  # noqa: S603
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args],  # noqa: S607
            cwd=tmp_path,
            check=True,
        )

    git("init")
    folder = tmp_path / "tests" / "unit"
    folder.mkdir(parents=True)
    sample = folder / "test_sample.py"
    removed = folder / "test_removed.py"
    renamed = folder / "test_old.py"
    violation = "@pytest.mark.skip\ndef test_a(): pass\n"
    for path in (sample, removed, renamed):
        path.write_text(violation, encoding="utf-8")
    git("add", "tests")
    git("commit", "-m", "base")
    (folder / "data.bin").write_bytes(b"0" * (MODULE["MAX_FILE_BYTES"] + 1))
    sample.write_text("\n" + violation * 2, encoding="utf-8")
    removed.unlink()
    renamed.rename(folder / "test_new.py")
    git("add", "tests")
    git("commit", "-m", "head")
    sample.write_text("", encoding="utf-8")
    options = {
        "repo_root": tmp_path,
        "rules_path": RULES_PATH,
        "output_dir": tmp_path,
        "base_ref": "HEAD~1",
    }
    report = run_review(**options)
    assert report["counts"] == {"new": 1, "existing": 2, "resolved": 1}
    assert report["resolvedFindings"][0]["path"] == "tests/unit/test_removed.py"
    with pytest.raises(ValueError, match="head"):
        run_review(**options, head_sha="0" * 40)
    sample.write_text(violation * 51, encoding="utf-8")
    git("commit", "-am", "limit")
    report = run_review(**options)
    assert report["counts"] is None and report["truncated"]
    assert "incomplete" in (tmp_path / "review-summary.md").read_text(encoding="utf-8")


def test_summary_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    publish = runpy.run_path(str(SCRIPT.with_name("publish_review_summary.py")))["publish"]
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/repo")
    current = {
        "number": 23,
        "state": "open",
        "head": {"sha": "a" * 40},
        "base": {"ref": "main", "sha": "b" * 40},
    }
    run = {
        "id": 17,
        "run_attempt": 1,
        "path": ".github/workflows/pr-review-loop.yml",
        "head_sha": "a" * 40,
        "pull_requests": [current],
    }
    rules = RULES_PATH.read_bytes()
    report = {
        "schemaVersion": 1,
        "advisoryOnly": True,
        "headSha": "a" * 40,
        "policySha": hashlib.sha256(rules).hexdigest(),
        "counts": {"new": 1, "existing": 0, "resolved": 0},
        "findings": [{"excerpt": "@everyone"}],
        "resolvedFindings": [],
    }
    comments = [{"user": {"login": "other"}, "body": "<!-- winml-review-loop:summary -->"}]
    writes = []

    def request(path, *, paginate=False, method="GET", body=None):
        if path.startswith("contents/"):
            return {"content": base64.b64encode(rules)}
        if paginate:
            return [[], comments]
        if method == "GET":
            return current
        writes.append((method, path))
        assert "@everyone" not in body
        comments.append({"id": 42, "user": {"login": "github-actions[bot]"}, "body": body})
        return None

    publish(run, report, request)
    publish(run, report, request)
    assert writes == [("POST", "issues/23/comments")]
    run["run_attempt"] = 2
    publish(run, report | {"headSha": "wrong"}, request)
    publish(run, report | {"policySha": "wrong"}, request)
    publish(run, report | {"counts": {"new": "@everyone"}}, request)
    publish(run | {"pull_requests": []}, report, request)
    assert len(writes) == 1
    publish(run, report, request)
    assert writes[-1] == ("PATCH", "issues/comments/42")
    run["pull_requests"] = [current.copy()]
    current["head"] = {"sha": "c" * 40}
    publish(run | {"id": 18}, report, request)
    assert len(writes) == 2


def test_summary_workflow_uses_default_branch_and_scoped_artifact() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/pr-review-summary.yml").read_text(encoding="utf-8")
    )
    triggers = workflow.get("on") or workflow.get(True)
    assert list(triggers) == ["workflow_run"]
    assert triggers["workflow_run"]["workflows"] == ["Advisory PR Review Loop"]
    job = workflow["jobs"]["publish"]
    assert "event == 'pull_request'" in job["if"]
    assert "conclusion == 'success'" in job["if"]
    assert job["permissions"] == {"actions": "read", "contents": "read", "pull-requests": "write"}
    checkout, download, publish = job["steps"]
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"
    assert "workflow_run.run_attempt" in download["with"]["name"]
    assert "runner.temp" in download["with"]["path"]
    assert publish["run"] == "python3 -I scripts/ci/publish_review_summary.py"


def test_scheduled_review_includes_tracked_workflows() -> None:
    paths = MODULE["discover_changed_files"](REPO_ROOT, "", "HEAD")
    assert ".github/workflows/modelkit-ci.yml" in paths


def test_pr_review_loop_workflow_and_instructions_contract() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "pr-review-loop.yml").read_text(encoding="utf-8")
    )
    triggers = workflow.get("on") or workflow.get(True)
    assert "pull_request" in triggers
    assert "schedule" in triggers
    assert workflow["permissions"] == {"contents": "read", "pull-requests": "read"}
    steps = workflow["jobs"]["review"]["steps"]
    assert steps[0]["with"]["ref"] == steps[2]["env"]["HEAD_SHA"]
    assert "pull_request.base.sha" in steps[1]["with"]["ref"]
    assert "policy/scripts/ci/pr_review_loop.py --repo-root subject" in steps[2]["run"]
    review = steps[2]["run"]
    assert '"$GITHUB_EVENT_NAME" == pull_request' in review
    assert "! -e policy/.github/workflows/pr-review-loop.yml" in review
    assert "! -e policy/scripts/ci/pr_review_loop.py" in review
    assert "! -e policy/.github/review-rules.json" in review
    assert "Advisory review not run" in review
    assert "steps.review.outputs.bootstrap != 'true'" in steps[3]["if"]
    assert any("scripts/ci/pr_review_loop.py" in step.get("run", "") for step in steps)

    instructions = (
        REPO_ROOT / ".github" / "instructions" / "code-review.instructions.md"
    ).read_text(encoding="utf-8")
    assert 'excludeAgent: "coding-agent"' in instructions
    assert ".github/review-rules.json" in instructions
