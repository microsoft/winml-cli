# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Summarize JUnit data and optionally check evidence for a successful CI step."""

import argparse
import html
import json
import os
from pathlib import Path
from xml.etree import ElementTree


class NoDoctypeBuilder(ElementTree.TreeBuilder):
    """Reject DTDs, including entity declarations, in every XML encoding."""

    def doctype(self, name, pubid, system):
        """Reject declarations before any entity expansion."""
        raise ValueError("DTD declarations are not allowed")


def _iter_cases(root, counts, mismatches, warnings):
    """Compare each suite's counters with the change in totals across its subtree."""
    fields = {"tests": "total", "failures": "failed", "errors": "errors", "skipped": "skipped"}
    stack = [(root, None)]
    while stack:
        node, before = stack.pop()
        if before is not None:
            for field, key in fields.items():
                declared = node.get(field)
                if declared is None:
                    continue
                actual = counts[key] - before[key]
                value = int(declared) if declared.isdecimal() else None
                if field == "tests" and value is not None and value > actual:
                    # pytest can count passing subtests without emitting separate testcase nodes.
                    warnings.add("junit-counter-mismatch:tests")
                elif value != actual:
                    mismatches.add(field)
            continue
        if node.tag in {"testsuites", "testsuite"}:
            stack.append((node, counts.copy()))
        elif node.tag == "testcase":
            yield node
        stack.extend((child, None) for child in reversed(node))


def summarize(directory: Path) -> dict:
    """Read bounded JUnit input and return diagnostic facts only."""
    result = {
        "schemaVersion": 1,
        "status": "missing",
        "counts": None,
        "failures": [],
        "omittedFailures": 0,
    }
    report = directory / "results.xml"
    if not report.exists():
        return result
    try:
        with report.open("rb") as stream:
            payload = stream.read(50 * 1024 * 1024 + 1)
        if len(payload) > 50 * 1024 * 1024:
            raise ValueError("Report exceeds size limit")
        root = ElementTree.fromstring(  # noqa: S314 - bounded input; DTDs rejected by target
            payload,
            parser=ElementTree.XMLParser(target=NoDoctypeBuilder()),  # noqa: S314
        )
        if root.tag not in {"testsuite", "testsuites"}:
            raise ValueError("Unexpected root")
        counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
        mismatches = set()
        warnings = set()
        for case in _iter_cases(root, counts, mismatches, warnings):
            counts["total"] += 1
            failure = next((child for child in case if child.tag in {"failure", "error"}), None)
            if failure is not None:
                counts["errors" if failure.tag == "error" else "failed"] += 1
                if len(result["failures"]) < 20:
                    result["failures"].append(
                        {
                            "name": case.get("name", "")[:500],
                            "classname": case.get("classname", "")[:500],
                            "kind": failure.tag,
                        }
                    )
                else:
                    result["omittedFailures"] += 1
            elif case.find("skipped") is not None:
                counts["skipped"] += 1
            else:
                counts["passed"] += 1
        result.update(status="parsed", counts=counts)
        if mismatches:
            result["counterMismatches"] = sorted(mismatches)
        if warnings:
            result["warnings"] = sorted(warnings)
    except OSError, ValueError, ElementTree.ParseError:
        result.update(status="invalid", counts=None, failures=[], omittedFailures=0)
    return result


def check_integrity(directory: Path, result: dict, outcome: str | None) -> dict:
    """Require usable, current-run evidence only when pytest reported success."""
    if outcome != "success":
        return {"status": "not-required", "problems": []}
    problems = []
    if result["status"] != "parsed":
        problems.append(f"junit-{result['status']}")
    else:
        counts = result["counts"]
        problems.extend(
            f"junit-counter-mismatch:{field}" for field in result.get("counterMismatches", [])
        )
        if counts["passed"] == 0:
            problems.append("no-passing-tests")
        if counts["failed"] or counts["errors"]:
            problems.append("reported-test-failures")
    try:
        with (directory / "run.json").open("rb") as stream:
            payload = stream.read(65537)
        if len(payload) > 65536:
            raise ValueError("Metadata exceeds size limit")
        metadata = json.loads(payload.decode("utf-8-sig"))
        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be an object")
    except OSError, ValueError, TypeError, UnicodeError:
        problems.append("metadata-missing-or-invalid")
    else:
        expected = {
            "runId": os.environ.get("GITHUB_RUN_ID"),
            "runAttempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "workflowSha": os.environ.get("GITHUB_SHA"),
            "commit": os.environ.get("GITHUB_SHA"),
            "group": os.environ.get("TEST_GROUP"),
        }
        for key, value in expected.items():
            if not value:
                problems.append(f"missing-context:{key}")
            elif metadata.get(key) != value:
                problems.append(f"metadata-mismatch:{key}")
        if metadata.get("outcome") != outcome or metadata.get("junitPresent") is not True:
            problems.append("metadata-outcome-mismatch")
    return {"status": "failed" if problems else "passed", "problems": problems}


def main() -> int:
    """Write JSON and an optional escaped GitHub job summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, required=True)
    parser.add_argument(
        "--test-outcome",
        choices=["success", "failure", "skipped", "cancelled"],
        help="Check successful CI steps against JUnit and GitHub run metadata.",
    )
    args = parser.parse_args()
    directory = args.results_directory
    directory.mkdir(parents=True, exist_ok=True)
    result = summarize(directory)
    result["integrity"] = check_integrity(directory, result, args.test_outcome)
    warning = None
    if args.test_outcome == "success" and "junit-counter-mismatch:tests" in result.get(
        "warnings", []
    ):
        warning = (
            "JUnit declares more tests than testcase elements. "
            "Passing subtests can cause this difference; check the pytest summary."
        )
        print(f"::warning title=CI evidence check::{warning}")
    (directory / "diagnosis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        lines = ["", "### JUnit diagnostics", "", f"Report status: **{result['status']}**"]
        if result["counts"] is not None:
            lines.append("; ".join(f"{key}: {value}" for key, value in result["counts"].items()))
            lines.extend(
                f"<pre>{html.escape(item['classname'] + '::' + item['name'])}</pre>"
                for item in result["failures"]
            )
            lines.append(f"Additional failure entries omitted: {result['omittedFailures']}.")
        lines.append(
            "Diagnostic counts do not override the pytest exit status. "
            "The evidence check independently rejects unsupported success. "
            "See the artifact for full JUnit details."
        )
        lines.append(f"Evidence check: **{result['integrity']['status']}**")
        if warning:
            lines.append(f"- Warning: {warning}")
        lines.extend(f"- {problem}" for problem in result["integrity"]["problems"])
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    if result["integrity"]["status"] == "failed":
        print(
            "::error title=CI evidence check::Successful test step has invalid evidence: "
            + ", ".join(result["integrity"]["problems"])
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
