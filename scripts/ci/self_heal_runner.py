# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Command-general self-healing CI wrapper with bounded failure-class routing.

Routes non-zero exits from any wrapped CI command across distinct failure classes:
- ``transient``: bounded 1x retry + structured quarantine receipt (no test skipping).
- ``dependency``: bounded 1x native dependency restore + 1x revalidation.
- ``deployment`` / ``regression``: fail-fast escalation with attempt logs, read-only
  source diff summary, and source-bound JSON completion receipt.
"""

from __future__ import annotations

import argparse
import codecs
import io
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_DIFF_CHARS = 8000

NON_RETRYABLE_MARKERS = (
    "hash mismatch",
    "does not match the expected hash",
    "certificate verify failed",
    "401 unauthorized",
    "403 forbidden",
)

DEPLOYMENT_MARKERS = (
    "deployment failed",
    "publish failed",
    "artifact verification failed",
    "wheel build failed",
    "mike deploy",
    "twine upload",
    "release upload failed",
)

DEPENDENCY_MARKERS = (
    "modulenotfounderror",
    "no module named",
    "importerror",
    "failed to read from the cache",
    "failed to deserialize cached",
    "missing required plugins",
    "dll load failed",
    "uv sync",
    "package metadata was not found",
)

TRANSIENT_MARKERS = (
    "timed out",
    "timeout expired",
    "deadline has elapsed",
    "connection reset",
    "connection aborted",
    "temporary failure in name resolution",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "winerror 32",
    "being used by another process",
    "resource temporarily unavailable",
    "rate limit exceeded",
)


def classify_failure(output: str, exit_code: int) -> str:
    """Classify a failed CI command into transient, dependency, deployment, or regression."""
    if exit_code == 0:
        return "success"
    lowered = output.lower()
    if any(marker in lowered for marker in NON_RETRYABLE_MARKERS):
        return "regression"
    if any(marker in lowered for marker in DEPLOYMENT_MARKERS):
        return "deployment"
    if any(marker in lowered for marker in DEPENDENCY_MARKERS):
        return "dependency"
    if any(marker in lowered for marker in TRANSIENT_MARKERS):
        return "transient"
    return "regression"


def _extract_failed_test_ids(output: str, limit: int = 20) -> list[str]:
    """Extract pytest FAILED node IDs from command output for quarantine/escalation receipts."""
    failed: list[str] = []
    for raw_line in output.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw_line).strip()
        if line.startswith("FAILED "):
            node_id = line[len("FAILED ") :].split(" - ", 1)[0].strip()
            if node_id and node_id not in failed:
                failed.append(node_id[:300])
                if len(failed) >= limit:
                    break
    return failed


def _read_source_context(repo_root: Path) -> tuple[str | None, str]:
    """Read HEAD commit and bounded read-only git diff summary when inside a git checkout."""
    if not (repo_root / ".git").exists():
        return None, ""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607 - fixed read-only git rev-parse
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    commit = head.stdout.strip()
    diff = subprocess.run(
        ["git", "diff", "--stat", "--no-color"],  # noqa: S607 - fixed read-only git diff
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    diff_summary = diff.stdout.strip()[:MAX_DIFF_CHARS] if diff.returncode == 0 else ""
    return commit, diff_summary


def _run_step(
    command: list[str],
    log_path: Path,
    cwd: Path | None = None,
) -> tuple[int, str]:
    """Execute a command, stream output, and persist a bounded attempt log."""
    try:
        return _capture_step(command, log_path, cwd)
    except OSError as error:
        message = f"Command execution failed: {error}"
        log_path.write_text(message, encoding="utf-8")
        return 127, message


def _capture_step(command: list[str], log_path: Path, cwd: Path | None) -> tuple[int, str]:
    tail = bytearray()
    markers = NON_RETRYABLE_MARKERS + DEPLOYMENT_MARKERS + DEPENDENCY_MARKERS + TRANSIENT_MARKERS
    observed: set[str] = set()
    overlap = ""
    width = max(map(len, markers))
    decoder = io.IncrementalNewlineDecoder(
        codecs.getincrementaldecoder("utf-8")(errors="replace"), translate=True
    )
    with (
        log_path.open("wb") as live_log,
        subprocess.Popen(  # noqa: S603 - explicit caller-configured CI argv list
            command,
            cwd=cwd,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as proc,
    ):
        if proc.stdout is None:
            raise RuntimeError("Missing process output pipe")
        while True:
            raw = proc.stdout.read1(65536)
            chunk = decoder.decode(raw, final=not raw)
            if not chunk and not raw:
                break
            encoded = chunk.encode("utf-8")
            remaining = MAX_LOG_BYTES - live_log.tell()
            if remaining > 0:
                live_log.write(encoded[:remaining])
                live_log.flush()
            sample = overlap + chunk.lower()
            observed.update(marker for marker in markers if marker in sample)
            overlap = sample[-width:]
            try:
                sys.stdout.write(chunk)
            except UnicodeEncodeError as error:
                sys.stdout.write(
                    chunk.encode(error.encoding, "backslashreplace").decode(error.encoding)
                )
            sys.stdout.flush()
            tail.extend(encoded)
            del tail[:-MAX_LOG_BYTES]
            if not raw:
                break
    bounded = tail.decode("utf-8", errors="ignore")
    log_path.write_bytes(bounded.encode("utf-8"))
    return proc.returncode, "\n".join([*sorted(observed), bounded])


def _append_step_summary(receipt: dict[str, object]) -> None:
    """Append an emoji-free Markdown summary to GITHUB_STEP_SUMMARY when configured."""
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_env:
        return
    lines = [
        "",
        f"### Self-healing CI runner ({receipt['group']})",
        "",
        f"- Initial failure class: **{receipt['failureClass']}**",
        f"- Action taken: **{receipt['actionTaken']}**",
        f"- Remediated: **{receipt['remediated']}**",
        f"- Final exit code: **{receipt['finalExitCode']}**",
    ]
    if receipt.get("quarantinePath"):
        lines.append(
            f"- Quarantine receipt recorded (no tests disabled): `{receipt['quarantinePath']}`"
        )
    if receipt.get("escalationPath"):
        lines.append(f"- Escalation receipt recorded: `{receipt['escalationPath']}`")
    with Path(summary_env).open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def _junit_path(command: list[str], cwd: Path, results_dir: Path) -> Path | None:
    for index, arg in reversed(list(enumerate(command))):
        option, separator, value = arg.partition("=")
        if option not in ("--junitxml", "--junit-xml"):
            continue
        if not separator:
            if index + 1 >= len(command):
                return None
            value = command[index + 1]
        report = cwd / value
        if report.parent.resolve() == results_dir.resolve() and not report.is_symlink():
            return report
        return None
    return None


def run_with_self_healing(
    command: list[str],
    results_dir: Path,
    *,
    group: str = "default",
    restore_command: list[str] | None = None,
    backoff_seconds: float = 2.0,
    max_retries: int = 1,
    cwd: Path | None = None,
) -> tuple[int, dict[str, object]]:
    """Run a CI command with bounded failure-class remediation and source-bound receipts."""
    if not command:
        raise ValueError("Target command must not be empty")
    bounded_retries = max(0, min(max_retries, 1))
    results_dir.mkdir(parents=True, exist_ok=True)
    repo_root = cwd or Path.cwd()
    source_commit, diff_summary = _read_source_context(repo_root)

    attempts: list[dict[str, object]] = []
    quarantine_path: Path | None = None
    escalation_path: Path | None = None
    action_taken = "none"

    log1 = results_dir / "attempt-1.log"
    exit_code, output1 = _run_step(command, log1, cwd=cwd)
    failure_class = classify_failure(output1, exit_code)
    attempts.append(
        {
            "attempt": 1,
            "kind": "initial",
            "command": command,
            "exitCode": exit_code,
            "failureClass": failure_class,
            "logFile": log1.name,
        }
    )

    final_exit = exit_code
    final_output = output1
    remediated = False
    junit = _junit_path(command, repo_root, results_dir)

    def archive_initial_report() -> None:
        if junit is not None and junit.is_file():
            archive = results_dir / "attempt-1.xml"
            if archive == junit:
                archive = results_dir / "initial.xml"
            junit.replace(archive)
            attempts[0]["junitReport"] = archive.name

    if exit_code != 0:
        if failure_class == "transient" and bounded_retries >= 1:
            action_taken = "transient-retry-with-quarantine"
            quarantine_path = results_dir / "quarantine.json"
            quarantine_payload = {
                "schemaVersion": 1,
                "sourceCommit": source_commit,
                "group": group,
                "failureClass": "transient",
                "testsDisabled": False,
                "candidateTests": _extract_failed_test_ids(output1),
                "recordedAt": datetime.now(UTC).isoformat(),
                "attemptLog": log1.name,
            }
            quarantine_path.write_text(
                json.dumps(quarantine_payload, indent=2) + "\n", encoding="utf-8"
            )
            if backoff_seconds > 0:
                time.sleep(backoff_seconds)
            log2 = results_dir / "attempt-2.log"
            archive_initial_report()
            retry_code, retry_out = _run_step(command, log2, cwd=cwd)
            attempts.append(
                {
                    "attempt": 2,
                    "kind": "transient-retry",
                    "command": command,
                    "exitCode": retry_code,
                    "failureClass": classify_failure(retry_out, retry_code),
                    "logFile": log2.name,
                }
            )
            final_exit = retry_code
            final_output = retry_out
            remediated = retry_code == 0

        elif failure_class == "dependency" and restore_command and bounded_retries >= 1:
            action_taken = "dependency-restore-and-revalidate"
            restore_log = results_dir / "attempt-2-restore.log"
            restore_code, restore_out = _run_step(restore_command, restore_log, cwd=cwd)
            attempts.append(
                {
                    "attempt": 2,
                    "kind": "dependency-restore",
                    "command": restore_command,
                    "exitCode": restore_code,
                    "failureClass": classify_failure(restore_out, restore_code),
                    "logFile": restore_log.name,
                }
            )
            if restore_code == 0:
                reval_log = results_dir / "attempt-3-revalidate.log"
                archive_initial_report()
                reval_code, reval_out = _run_step(command, reval_log, cwd=cwd)
                attempts.append(
                    {
                        "attempt": 3,
                        "kind": "revalidation",
                        "command": command,
                        "exitCode": reval_code,
                        "failureClass": classify_failure(reval_out, reval_code),
                        "logFile": reval_log.name,
                    }
                )
                final_exit = reval_code
                final_output = reval_out
                remediated = reval_code == 0
            else:
                final_exit = restore_code
                final_output = restore_out
        else:
            action_taken = "fail-fast-escalate"

        if final_exit != 0:
            escalation_path = results_dir / "escalation.json"
            escalation_payload = {
                "schemaVersion": 1,
                "sourceCommit": source_commit,
                "workflowSha": os.environ.get("GITHUB_SHA"),
                "runId": os.environ.get("GITHUB_RUN_ID"),
                "runAttempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
                "group": group,
                "failureClass": failure_class,
                "actionTaken": action_taken,
                "finalExitCode": final_exit,
                "failedTests": _extract_failed_test_ids(final_output),
                "attemptLogs": [a["logFile"] for a in attempts],
                "diffSummary": diff_summary,
                "recordedAt": datetime.now(UTC).isoformat(),
            }
            escalation_path.write_text(
                json.dumps(escalation_payload, indent=2) + "\n", encoding="utf-8"
            )

    receipt: dict[str, object] = {
        "schemaVersion": 1,
        "group": group,
        "sourceCommit": source_commit,
        "workflowSha": os.environ.get("GITHUB_SHA"),
        "runId": os.environ.get("GITHUB_RUN_ID"),
        "runAttempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "failureClass": failure_class,
        "actionTaken": action_taken,
        "remediated": remediated,
        "finalJunitReport": junit.name if junit is not None and junit.is_file() else None,
        "finalExitCode": final_exit,
        "attempts": attempts,
        "quarantinePath": quarantine_path.name if quarantine_path else None,
        "escalationPath": escalation_path.name if escalation_path else None,
        "diffSummary": diff_summary,
        "recordedAt": datetime.now(UTC).isoformat(),
    }
    (results_dir / "self-heal-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    _append_step_summary(receipt)
    return final_exit, receipt


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the self-healing CI command wrapper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(os.environ.get("RESULTS_DIR", "temp/self-heal-results")),
    )
    parser.add_argument("--group", default=os.environ.get("TEST_GROUP", "default"))
    parser.add_argument(
        "--restore-cmd",
        default=os.environ.get("SELF_HEAL_RESTORE_CMD", ""),
        help="Optional native dependency restore command string run once on dependency failure.",
    )
    parser.add_argument(
        "--backoff-seconds",
        type=float,
        default=2.0,
        help="Delay in seconds before a bounded transient retry.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Maximum bounded remediation retries (clamped to 0..1).",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target CI command to wrap (precede with '--').",
    )
    args = parser.parse_args(argv)
    target = list(args.command)
    if target and target[0] == "--":
        target = target[1:]
    extra_paths = shlex.split(os.environ.get("PYTEST_PATHS", ""))
    junit_xml = os.environ.get("PYTEST_JUNIT_XML", "").strip()
    if extra_paths:
        target.extend(extra_paths)
    if junit_xml:
        target.append(f"--junitxml={junit_xml}")
    if not target:
        parser.error("A target command must be provided after '--'.")
    restore = shlex.split(args.restore_cmd) if args.restore_cmd.strip() else None
    exit_code, _ = run_with_self_healing(
        target,
        args.results_dir,
        group=args.group,
        restore_command=restore,
        backoff_seconds=args.backoff_seconds,
        max_retries=args.max_retries,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
