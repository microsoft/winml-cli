# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise the CI report reader using generated JUnit XML."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as element_tree  # noqa: N813 - standard-library module name
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "summarize_junit.py"


@pytest.mark.parametrize("mode", ["mixed", "missing", "malformed", "doctype", "doctype_utf16"])
def test_junit_summary(tmp_path, mode):
    report = tmp_path / "results.xml"
    if mode == "mixed":
        root = element_tree.Element("testsuites", name="pytest tests")
        suite = element_tree.SubElement(root, "testsuite")
        for name, status in [
            ("ok", None),
            ("bad", "failure"),
            ("setup", "error"),
            ("hardware", "skipped"),
        ]:
            case = element_tree.SubElement(suite, "testcase", name=name, classname="tests.example")
            if status:
                element_tree.SubElement(case, status, message="diagnostic")
        element_tree.ElementTree(root).write(report, encoding="utf-8", xml_declaration=True)
    elif mode == "malformed":
        report.write_text("<testsuites>", encoding="utf-8")
    elif mode in {"doctype", "doctype_utf16"}:
        report.write_text(
            '<!DOCTYPE testsuite [<!ENTITY x "expanded">]><testsuite>&x;</testsuite>',
            encoding="utf-16" if mode == "doctype_utf16" else "utf-8",
        )
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "--results-directory",
            str(tmp_path),
        ],
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads((tmp_path / "diagnosis.json").read_text(encoding="utf-8-sig"))
    assert result.returncode == 0
    assert "JUnit diagnostics" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    if mode == "mixed":
        assert data["status"] == "parsed"
        assert data["counts"] == {"total": 4, "passed": 1, "failed": 1, "errors": 1, "skipped": 1}
        assert [item["name"] for item in data["failures"]] == ["bad", "setup"]
    else:
        assert data["status"] == ("missing" if mode == "missing" else "invalid")
        assert data["counts"] is None
