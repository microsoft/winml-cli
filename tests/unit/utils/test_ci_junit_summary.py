# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise the CI report reader using generated JUnit XML."""

import json
import shutil
import subprocess
import xml.etree.ElementTree as element_tree  # noqa: N813 - standard-library module name
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci" / "summarize-junit.ps1"


@pytest.mark.parametrize("mode", ["mixed", "missing", "malformed", "doctype"])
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
    elif mode == "doctype":
        report.write_text(
            '<!DOCTYPE testsuite [<!ENTITY x "expanded">]><testsuite>&x;</testsuite>',
            encoding="utf-8",
        )
    result = subprocess.run(  # noqa: S603
        [
            shutil.which("pwsh") or "pwsh",
            "-NoProfile",
            "-File",
            str(SCRIPT),
            "-ResultsDirectory",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads((tmp_path / "diagnosis.json").read_text(encoding="utf-8-sig"))
    assert result.returncode == 0
    if mode == "mixed":
        assert data["status"] == "parsed"
        assert data["counts"] == {"total": 4, "passed": 1, "failed": 1, "errors": 1, "skipped": 1}
        assert [item["name"] for item in data["failures"]] == ["bad", "setup"]
    else:
        assert data["status"] == ("missing" if mode == "missing" else "invalid")
        assert data["counts"] is None
