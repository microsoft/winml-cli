# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Recover once from known uv transport or cache errors in the test matrix."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


SYNC = ("uv", "sync", "--locked", "--python", "3.14", "--all-extras")


def _failure_kind(stderr: str) -> str:
    message = stderr.lower()
    if any(
        marker in message
        for marker in (
            "hash mismatch",
            "does not match the expected hash",
            "certificate",
            "401 unauthorized",
            "403 forbidden",
        )
    ):
        return "non-retryable"
    if "failed to read from the cache" in message or "failed to deserialize cached" in message:
        return "cache"
    if ("failed to fetch" in message or "failed to download" in message) and any(
        marker in message
        for marker in (
            "timed out",
            "deadline has elapsed",
            "connection reset",
            "503 service unavailable",
        )
    ):
        return "network"
    return "non-retryable"


def main() -> int:
    """Record each completed step before retrying or returning its failure."""
    directory = Path(os.environ["RESULTS_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, str | int]] = []
    receipt = {
        "schemaVersion": 1,
        "group": os.environ["TEST_GROUP"],
        "runId": os.environ["GITHUB_RUN_ID"],
        "runAttempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "workflowSha": os.environ["GITHUB_SHA"],
        "steps": steps,
    }

    def run(action: str, *flags: str) -> int:
        result = subprocess.run(  # noqa: S603 - fixed uv command and flags
            [*SYNC, *flags], stderr=subprocess.PIPE, encoding="utf-8", errors="replace", check=False
        )
        sys.stderr.write(result.stderr)
        outcome = _failure_kind(result.stderr) if result.returncode else "success"
        steps.append({"action": action, "exitCode": result.returncode, "outcome": outcome})
        (directory / "dependencies.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
            print(f"- Dependencies: {action}: {outcome} (exit {result.returncode})", file=summary)
        return result.returncode

    code = run("sync")
    if not code:
        return 0
    match steps[-1]["outcome"]:
        case "network":
            time.sleep(5)
            code = run("retry")
        case "cache":
            code = run("restore", "--no-cache")
        case _:
            return code
    return code or run("revalidate", "--check")


if __name__ == "__main__":
    sys.exit(main())
