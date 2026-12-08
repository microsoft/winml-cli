# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Summarize JUnit data without executing content or changing test verdicts."""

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
            payload, parser=ElementTree.XMLParser(target=NoDoctypeBuilder())  # noqa: S314
        )
        if root.tag not in {"testsuite", "testsuites"}:
            raise ValueError("Unexpected root")
        counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
        for case in root.iter("testcase"):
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
    except OSError, ValueError, ElementTree.ParseError:
        result.update(status="invalid", counts=None, failures=[], omittedFailures=0)
    return result


def main() -> None:
    """Write JSON and an optional escaped GitHub job summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-directory", type=Path, required=True)
    directory = parser.parse_args().results_directory
    directory.mkdir(parents=True, exist_ok=True)
    result = summarize(directory)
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
            "See the artifact for full JUnit details."
        )
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
