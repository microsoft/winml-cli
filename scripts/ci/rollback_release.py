# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Prepare a reviewable source rollback patch without publishing or changing the checkout."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path


SAFE_REF_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
REQUIRED_CONFIRMATION = "ROLLBACK"


def validate_target_ref(target_ref: str) -> str:
    """Validate that a rollback target version or git ref is syntactically safe."""
    cleaned = target_ref.strip()
    if (
        not cleaned
        or ".." in cleaned
        or cleaned.startswith("-")
        or not SAFE_REF_PATTERN.match(cleaned)
    ):
        raise ValueError(
            "Target ref must be a valid version label or git ref without ranges or flags."
        )
    return cleaned


def build_rollback_plan(component: str, target_ref: str, results_dir: Path) -> list[list[str]]:
    """Return the exact ordered command sequence for a gated component rollback."""
    safe_ref = validate_target_ref(target_ref)
    if component not in {"docs", "release"}:
        raise ValueError(f"Unsupported rollback component: {component}")
    target = f"{safe_ref}^{{commit}}"
    paths = ["docs", "mkdocs.yml"] if component == "docs" else []
    patch = str(results_dir / "rollback.patch")
    return [
        ["git", "rev-parse", "--verify", target],
        ["git", "merge-base", "--is-ancestor", target, "HEAD"],
        ["git", "diff", "--binary", f"--output={patch}", "HEAD", target, "--", *paths],
        ["git", "apply", "--check", "--allow-empty", patch],
    ]


def execute_rollback(
    *,
    component: str,
    target_ref: str,
    results_dir: Path,
    dry_run: bool = True,
    confirm_token: str = "",
) -> tuple[int, dict[str, object]]:
    """Plan or execute a gated rollback and emit a source-bound JSON receipt."""
    safe_ref = validate_target_ref(target_ref)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan = build_rollback_plan(component, safe_ref, results_dir)

    if not dry_run and confirm_token != REQUIRED_CONFIRMATION:
        receipt: dict[str, object] = {
            "schemaVersion": 1,
            "component": component,
            "targetRef": safe_ref,
            "mode": "blocked",
            "status": "denied-missing-confirmation",
            "sourceCommit": os.environ.get("GITHUB_SHA"),
            "runId": os.environ.get("GITHUB_RUN_ID"),
            "plannedCommands": plan,
            "executedSteps": [],
            "recordedAt": datetime.now(UTC).isoformat(),
        }
        (results_dir / "rollback-receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        return 2, receipt

    executed: list[dict[str, object]] = []
    final_exit = 0
    if not dry_run:
        for cmd in plan:
            proc = subprocess.run(  # noqa: S603 - validated static rollback command plan
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            executed.append(
                {
                    "command": cmd,
                    "exitCode": proc.returncode,
                    "stdout": proc.stdout.strip()[:2000],
                    "stderr": proc.stderr.strip()[:2000],
                }
            )
            if proc.returncode != 0:
                final_exit = proc.returncode
                break

    status = "planned" if dry_run else ("patch-verified" if final_exit == 0 else "failed")
    receipt = {
        "schemaVersion": 1,
        "component": component,
        "targetRef": safe_ref,
        "mode": "dry-run" if dry_run else "apply",
        "status": status,
        "sourceCommit": os.environ.get("GITHUB_SHA"),
        "runId": os.environ.get("GITHUB_RUN_ID"),
        "plannedCommands": plan,
        "executedSteps": executed,
        "recordedAt": datetime.now(UTC).isoformat(),
    }
    (results_dir / "rollback-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        lines = [
            "",
            f"### Gated rollback ({component})",
            "",
            f"- Target ref: `{safe_ref}`",
            f"- Mode: **{receipt['mode']}**",
            f"- Status: **{status}**",
        ]
        with Path(summary_env).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    return final_exit, receipt


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for gated docs and release rollback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--component",
        choices=["docs", "release"],
        default=os.environ.get("ROLLBACK_COMPONENT", "docs"),
    )
    parser.add_argument(
        "--target-ref",
        default=os.environ.get("ROLLBACK_TARGET_REF", ""),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(os.environ.get("ROLLBACK_RESULTS_DIR", "temp/rollback")),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        default=os.environ.get("ROLLBACK_APPLY", "").lower() == "true",
        help="Execute the rollback plan (requires --confirm-rollback=ROLLBACK).",
    )
    parser.add_argument(
        "--confirm-rollback",
        default=os.environ.get("ROLLBACK_CONFIRM", ""),
        help="Explicit confirmation phrase ('ROLLBACK') required when --apply is set.",
    )
    args = parser.parse_args(argv)
    if not args.target_ref:
        parser.error("--target-ref (or ROLLBACK_TARGET_REF) is required.")
    code, _ = execute_rollback(
        component=args.component,
        target_ref=args.target_ref,
        results_dir=args.results_dir,
        dry_run=not args.apply,
        confirm_token=args.confirm_rollback,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
