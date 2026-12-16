# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for scripts/ci/pr_review_loop.py and governed review rules."""

from __future__ import annotations

import json
import runpy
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
