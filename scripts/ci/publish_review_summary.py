# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Publish validated counts only; never render PR-provided Markdown or execute PR code."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


MARKER = "<!-- winml-review-loop:summary -->"
BOT = "github-actions[bot]"


def api(path: str, *, paginate: bool = False, method: str = "GET", body: str | None = None):
    """Call the repository API using runner-provided authentication."""
    args = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", "-X", method]
    if paginate:
        args.extend(["--paginate", "--slurp"])
    if body is not None:
        args.extend(["--input", "-"])
    output = subprocess.run(  # noqa: S603
        args,
        check=True,
        capture_output=True,
        text=True,
        input=json.dumps({"body": body}) if body is not None else None,
    )
    return json.loads(output.stdout)


def publish(run: dict, report: dict, request=api) -> str:
    """Update only the associated open PR and only for a verified head and policy."""
    linked = run["pull_requests"]
    if len(linked) != 1 or run["path"] != ".github/workflows/pr-review-loop.yml":
        return "Unverified workflow or PR association."
    number = linked[0]["number"]
    head = run["head_sha"]
    base = linked[0]["base"]["sha"]
    if head != linked[0]["head"]["sha"] or head != report.get("headSha"):
        return "Mismatched report head."
    if report.get("schemaVersion") != 1 or report.get("advisoryOnly") is not True:
        return "Unsupported report."
    policy = request(f"contents/.github/review-rules.json?ref={base}")
    digest = hashlib.sha256(base64.b64decode(policy["content"])).hexdigest()
    if report.get("policySha") != digest:
        return "Mismatched policy."
    counts = report.get("counts")
    summary = "Comparison incomplete. Inspect the job summary before drawing conclusions."
    if counts is not None and not report.get("truncated") and not report.get("skippedFiles"):
        keys = ("new", "existing", "resolved")
        if not isinstance(counts, dict) or not all(
            type(counts.get(key)) is int and 0 <= counts[key] <= 50 for key in keys
        ):
            return "Invalid counts."
        if counts["new"] + counts["existing"] != len(report["findings"]) or counts[
            "resolved"
        ] != len(report["resolvedFindings"]):
            return "Inconsistent counts."
        summary = " | ".join(f"{key.title()}: **{counts[key]}**" for key in keys)
    run_id, attempt = run["id"], run["run_attempt"]
    url = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}/attempts/{attempt}"
    body = (
        f"{MARKER}\n<!-- run:{run_id}:{attempt} -->\n### WinML advisory review\n\n{summary}\n\n"
        f"Head `{head}` · Policy `{digest[:12]}` · [Full report]({url})\n\n"
        "Advisory only. Human review and required checks remain authoritative."
    )
    endpoint = f"issues/{number}/comments"
    pages = request(f"{endpoint}?per_page=100", paginate=True)
    previous = next(
        (
            comment
            for page in pages
            for comment in page
            if comment["user"]["login"] == BOT and comment["body"].startswith(MARKER)
        ),
        None,
    )
    if previous:
        match = re.search(r"<!-- run:(\d+):(\d+) -->", previous["body"])
        if match and tuple(map(int, match.groups())) >= (run_id, attempt):
            return "Already published or superseded."
    current = request(f"pulls/{number}")
    if (
        current["state"] != "open"
        or current["head"]["sha"] != head
        or current["base"]["ref"] != linked[0]["base"]["ref"]
    ):
        return "Closed, retargeted or stale PR."
    if previous:
        request(f"issues/comments/{previous['id']}", method="PATCH", body=body)
    else:
        request(endpoint, method="POST", body=body)
    return "Published advisory summary."


def main() -> None:
    """Consume the upstream report with a job-summary fallback for restricted permissions."""
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
    path = Path(os.environ["RUNNER_TEMP"]) / "review-input" / "review-findings.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Missing or oversized review report")
    try:
        result = publish(event["workflow_run"], json.loads(path.read_bytes()))
    except subprocess.CalledProcessError as error:
        if "HTTP 403" not in error.stderr:
            raise
        result = "Comment permission unavailable; see the upstream job summary."
    print(result)
    Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
