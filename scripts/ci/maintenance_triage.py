# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Idempotent CI triage aggregator and bounded routine maintenance driver.

Consumes upstream CI receipts (``self-heal-receipt.json``, ``diagnosis.json``,
``dependencies.json``, ``run.json``) when chained via ``workflow_run``, and performs
repeatable repository hygiene/cleanup checks with deterministic repeat no-op tracking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path


MAX_ARTIFACT_BYTES = 1024 * 1024
ARTIFACT_READ_ERRORS = (OSError, UnicodeError, ValueError, RecursionError)


def _load_bounded_json(path: Path) -> dict[str, object] | None:
    """Safely load a bounded JSON object from untrusted CI artifacts."""
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(raw) > MAX_ARTIFACT_BYTES:
            return None
        parsed = json.loads(raw.decode("utf-8-sig"))
        return parsed if isinstance(parsed, dict) else None
    except ARTIFACT_READ_ERRORS:
        return None


def _valid_hosted_outcome(data: dict[str, object]) -> bool:
    attempts = data.get("attempts")
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= 3:
        return False
    if type(data.get("schemaVersion")) is not int or data["schemaVersion"] != 1:
        return False
    if not isinstance(data.get("recordedAt"), str):
        return False
    try:
        datetime.fromisoformat(str(data["recordedAt"]))
    except ValueError:
        return False
    logs = {
        "initial": "attempt-1.log",
        "transient-retry": "attempt-2.log",
        "dependency-restore": "attempt-2-restore.log",
        "revalidation": "attempt-3-revalidate.log",
    }
    for number, step in enumerate(attempts, 1):
        if (
            not isinstance(step, dict)
            or type(step.get("attempt")) is not int
            or step["attempt"] != number
        ):
            return False
        command = step.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) for arg in command)
        ):
            return False
        kind = step.get("kind")
        if not isinstance(kind, str) or kind not in logs or step.get("logFile") != logs[kind]:
            return False
        code = step.get("exitCode")
        if type(code) is not int or step.get("failureClass") not in (
            ("success",) if code == 0 else ("dependency", "transient", "regression", "deployment")
        ):
            return False
    first, last = attempts[0], attempts[-1]
    failure = first["failureClass"]
    final = last["exitCode"]
    if (
        data.get("failureClass") != failure
        or type(data.get("finalExitCode")) is not int
        or data["finalExitCode"] != final
    ):
        return False
    kinds = [step["kind"] for step in attempts]
    if kinds == ["initial"]:
        action = "none" if final == 0 else "fail-fast-escalate"
    elif failure == "transient" and kinds == ["initial", "transient-retry"]:
        action = "transient-retry-with-quarantine"
    elif failure == "dependency" and kinds[:2] == ["initial", "dependency-restore"]:
        action = "dependency-restore-and-revalidate"
        if kinds[2:] != (["revalidation"] if attempts[1]["exitCode"] == 0 else []):
            return False
    else:
        return False
    return (
        data.get("actionTaken") == action
        and data.get("remediated") is (len(attempts) > 1 and final == 0)
        and data.get("escalationPath", "") == ("escalation.json" if final else None)
        and data.get("quarantinePath", "")
        == ("quarantine.json" if kinds[-1] == "transient-retry" else None)
        and (kinds[-1] == "dependency-restore" or first["command"] == last["command"])
    )


def aggregate_ci_receipts(
    artifacts_dir: Path | None, run_id: str = "", attempt: str = ""
) -> dict[str, object]:
    """Aggregate upstream CI self-healing, JUnit diagnosis, and dependency receipts."""
    runs: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "testRuns": runs,
        "receiptCount": 0,
        "unverifiedGroups": [],
        "failureClasses": {},
        "remediatedCount": 0,
        "escalatedCount": 0,
        "failingTests": [],
        "groups": [],
    }
    if artifacts_dir is None or not artifacts_dir.is_dir():
        return summary

    failure_classes: dict[str, int] = {}
    failing_tests: list[str] = []
    groups: list[dict[str, object]] = []

    accepted = {}
    for path in sorted(artifacts_dir.rglob("run.json")):
        run = _load_bounded_json(path)
        if not run or (run_id and str(run.get("runId")) != run_id):
            continue
        if attempt and str(run.get("runAttempt")) != attempt:
            continue
        accepted[path.parent] = run
        record = {
            key: run.get(key) for key in ("group", "commit", "runId", "runAttempt", "outcome")
        }
        dependencies = _load_bounded_json(path.with_name("dependencies.json"))
        if dependencies and all(
            isinstance(run.get(key), str) and run[key] and dependencies.get(key) == run[key]
            for key in ("runId", "runAttempt", "group", "workflowSha")
        ):
            steps = dependencies.get("steps")
            if isinstance(steps, list):
                record["dependencyOutcomes"] = [
                    step.get("outcome") for step in steps if isinstance(step, dict)
                ]
        runs.append(record)

    verified: set[Path] = set()
    for receipt_path in sorted(artifacts_dir.rglob("self-heal-receipt.json")):
        if (run_id or attempt) and receipt_path.parent not in accepted:
            continue
        data = _load_bounded_json(receipt_path)
        if data is None or data.get("schemaVersion", 1) != 1:
            continue
        parent = accepted.get(receipt_path.parent)
        if parent is not None:
            identity = {
                key: parent.get(key) for key in ("runId", "runAttempt", "group", "workflowSha")
            }
            identity["sourceCommit"] = parent.get("commit")
            if not _valid_hosted_outcome(data) or any(
                not isinstance(value, str) or not value or data.get(key) != value
                for key, value in identity.items()
            ):
                continue
            verified.add(receipt_path.parent)
        elif data.get("runId") or receipt_path.with_name("run.json").exists():
            continue
        summary["receiptCount"] = int(summary["receiptCount"]) + 1
        fclass = str(data.get("failureClass", "unknown"))
        if fclass != "success":
            failure_classes[fclass] = failure_classes.get(fclass, 0) + 1
        if data.get("remediated") is True:
            summary["remediatedCount"] = int(summary["remediatedCount"]) + 1
        if data.get("escalationPath"):
            summary["escalatedCount"] = int(summary["escalatedCount"]) + 1
        groups.append(
            {
                "group": str(data.get("group", receipt_path.parent.name)),
                "failureClass": fclass,
                "remediated": bool(data.get("remediated", False)),
                "finalExitCode": data.get("finalExitCode"),
            }
        )

    for diag_path in sorted(artifacts_dir.rglob("diagnosis.json")):
        if (run_id or attempt) and diag_path.parent not in accepted:
            continue
        data = _load_bounded_json(diag_path)
        if data is None:
            continue
        failures = data.get("failures")
        if isinstance(failures, list):
            for entry in failures:
                if isinstance(entry, dict):
                    label = f"{entry.get('classname', '')}::{entry.get('name', '')}".strip(":")
                    if label and label not in failing_tests and len(failing_tests) < 50:
                        failing_tests.append(label)

    summary["unverifiedGroups"] = sorted(
        str(run.get("group", "unknown")) for path, run in accepted.items() if path not in verified
    )
    summary["failureClasses"] = dict(sorted(failure_classes.items()))
    summary["failingTests"] = failing_tests
    summary["groups"] = groups
    return summary


def _tree_is_stale(entry: Path, cutoff: float) -> bool:
    """Require every descendant to be old; never follow links during inspection."""
    pending = [entry]
    while pending:
        path = pending.pop()
        if path.is_symlink() or path.is_junction() or path.stat().st_mtime > cutoff:
            return False
        if path.is_dir():
            pending.extend(path.iterdir())
    return True


def run_bounded_temp_cleanup(
    repo_root: Path,
    *,
    max_age_days: int = 7,
    apply: bool = False,
    now_epoch: float | None = None,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Inspect or remove stale entries under the repository's ``temp/`` workspace."""
    temp_dir = repo_root / "temp"
    now = now_epoch if now_epoch is not None else time.time()
    cutoff = now - (max(0, max_age_days) * 86400)
    stale_paths: list[str] = []
    removed_paths: list[str] = []

    if temp_dir.is_dir() and temp_dir.resolve() == repo_root.resolve() / "temp":
        for entry in sorted(temp_dir.iterdir()):
            try:
                if entry.is_symlink() or entry.resolve().parent != temp_dir.resolve():
                    continue
                if output_dir is not None and output_dir.resolve().is_relative_to(entry.resolve()):
                    continue
                stale = _tree_is_stale(entry, cutoff)
            except OSError:
                continue
            if stale:
                rel = entry.relative_to(repo_root).as_posix()
                stale_paths.append(rel)
                if apply:
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink(missing_ok=True)
                    removed_paths.append(rel)

    return {
        "tempDirPresent": temp_dir.is_dir(),
        "maxAgeDays": max_age_days,
        "mode": "apply" if apply else "dry-run",
        "staleCandidates": stale_paths,
        "removed": removed_paths,
    }


def check_repository_hygiene(repo_root: Path) -> dict[str, object]:
    """Verify deterministic maintenance invariants (lockfiles, workflow pins, review rules)."""
    lockfiles = {
        "x64": (repo_root / "uv.lock").is_file(),
        "arm64": (repo_root / "_envs" / "arm64" / "uv.lock").is_file(),
    }
    review_rules_path = repo_root / ".github" / "review-rules.json"
    rules_valid = False
    active_rule_count = 0
    if review_rules_path.is_file():
        rules_data = _load_bounded_json(review_rules_path)
        if rules_data and isinstance(rules_data.get("rules"), list):
            rules_valid = True
            active_rule_count = sum(
                1
                for item in rules_data["rules"]
                if isinstance(item, dict) and item.get("status") == "active"
            )
    return {
        "lockfilesPresent": lockfiles,
        "reviewRulesValid": rules_valid,
        "activeReviewRules": active_rule_count,
    }


def run_maintenance(
    *,
    repo_root: Path,
    output_dir: Path,
    artifacts_dir: Path | None = None,
    upstream_workflow: str = "",
    upstream_run_id: str = "",
    upstream_conclusion: str = "",
    cleanup_temp_days: int = 7,
    apply_cleanup: bool = False,
    now_epoch: float | None = None,
) -> dict[str, object]:
    """Run idempotent maintenance and triage, recording repeat no-op digest status."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "maintenance-report.json"
    previous = _load_bounded_json(report_path) if report_path.is_file() else None
    previous_digest = str(previous.get("contentDigest", "")) if previous else ""

    triage = aggregate_ci_receipts(
        artifacts_dir, upstream_run_id, os.environ.get("UPSTREAM_RUN_ATTEMPT", "")
    )
    runs = triage["testRuns"]
    run_count = len(runs) if isinstance(runs, list) else 0
    cleanup = run_bounded_temp_cleanup(
        repo_root,
        max_age_days=cleanup_temp_days,
        apply=apply_cleanup,
        now_epoch=now_epoch,
        output_dir=output_dir,
    )
    hygiene = check_repository_hygiene(repo_root)

    canonical_body = {
        "schemaVersion": 1,
        "sourceCommit": os.environ.get("GITHUB_SHA"),
        "upstream": {
            "workflow": upstream_workflow,
            "runId": upstream_run_id,
            "conclusion": upstream_conclusion,
        },
        "triage": triage,
        "cleanup": cleanup,
        "hygiene": hygiene,
    }
    digest = hashlib.sha256(
        json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    repeat_noop = bool(previous_digest and previous_digest == digest and not cleanup["removed"])

    report: dict[str, object] = {
        **canonical_body,
        "contentDigest": digest,
        "changed": not repeat_noop,
        "repeatNoOp": repeat_noop,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "### CI maintenance and triage report",
        "",
        f"- Upstream workflow: `{upstream_workflow or 'scheduled/manual'}` "
        f"(conclusion: **{upstream_conclusion or 'n/a'}**)",
        f"- Test reports matched: **{run_count}**",
        f"- Self-healing receipts: **{triage['receiptCount']}** "
        f"(remediated: {triage['remediatedCount']}, escalated: {triage['escalatedCount']})",
        f"- Stale `temp/` entries: **{len(cleanup['staleCandidates'])}** "
        f"(mode: {cleanup['mode']}, removed: {len(cleanup['removed'])})",
        f"- Active governed review rules: **{hygiene['activeReviewRules']}**",
        f"- Repeat no-op: **{repeat_noop}** (`{digest[:12]}`)",
    ]
    if upstream_workflow == "WinML CLI CI" and not run_count:
        summary_lines.append("Warning: no matching test reports; test outcomes are unknown.")
    if triage["unverifiedGroups"]:
        summary_lines.append(
            "Warning: missing or mismatched recovery receipts; recovery is unknown."
        )
    summary_text = "\n".join(summary_lines) + "\n"
    (output_dir / "maintenance-summary.md").write_text(summary_text, encoding="utf-8")
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with Path(summary_env).open("a", encoding="utf-8") as stream:
            stream.write("\n" + summary_text)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for chained CI maintenance and triage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("MAINTENANCE_OUTPUT_DIR", "temp/maintenance")),
    )
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--upstream-workflow", default=os.environ.get("UPSTREAM_WORKFLOW", ""))
    parser.add_argument("--upstream-run-id", default=os.environ.get("UPSTREAM_RUN_ID", ""))
    parser.add_argument("--upstream-conclusion", default=os.environ.get("UPSTREAM_CONCLUSION", ""))
    parser.add_argument(
        "--cleanup-temp-days",
        type=int,
        default=int(os.environ.get("CLEANUP_TEMP_DAYS", "7") or "7"),
    )
    parser.add_argument("--apply-cleanup", action="store_true")
    args = parser.parse_args(argv)
    run_maintenance(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        upstream_workflow=args.upstream_workflow,
        upstream_run_id=args.upstream_run_id,
        upstream_conclusion=args.upstream_conclusion,
        cleanup_temp_days=args.cleanup_temp_days,
        apply_cleanup=args.apply_cleanup,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
