# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Exercise the CI report reader using generated JUnit XML."""

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as element_tree  # noqa: N813 - standard-library module name
from copy import deepcopy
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


@pytest.fixture(scope="module")
def real_reports(tmp_path_factory):
    """Obtain report contents from actual pytest executions."""
    root = tmp_path_factory.mktemp("junit-producer")
    reports = {}
    for kind, source in {
        "passed": "def test_ok(): pass\n",
        "subtests": (
            "import unittest\n"
            "class TestExample(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        with self.subTest():\n"
            "            self.assertTrue(True)\n"
        ),
        "failed": "import pytest\ndef test_bad(): pytest.fail('intentional')\n",
        "skipped": "import pytest\ndef test_hardware(): pytest.skip('simulated unavailable EP')\n",
        "empty": "",
    }.items():
        directory = root / kind
        directory.mkdir()
        (directory / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        test = directory / "test_sample.py"
        test.write_text(source, encoding="utf-8")
        report = directory / "results.xml"
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pytest",
                str(test),
                "-c",
                str(directory / "pytest.ini"),
                "--junitxml",
                str(report),
                "-q",
            ],
            cwd=directory,
            capture_output=True,
            check=False,
            timeout=60,
        )
        assert report.is_file()
        reports[kind] = report
    return reports


@pytest.mark.parametrize(
    "scenario",
    [
        "passed",
        "subtests",
        "missing",
        "malformed",
        "suite-tests",
        "suite-failures",
        "root-errors",
        "root-skipped",
        "balanced-suites",
        "failed",
        "skipped",
        "empty",
        "metadata-missing",
        "metadata-invalid",
        "metadata-malformed",
        "wrong-run",
        "wrong-attempt",
        "wrong-commit",
        "wrong-workflow",
        "wrong-group",
        "wrong-outcome",
        "missing-context",
    ],
)
def test_success_requires_valid_bound_evidence(tmp_path, real_reports, scenario):
    if scenario != "missing":
        source = real_reports.get(scenario, real_reports["passed"])
        shutil.copyfile(source, tmp_path / "results.xml")
        if scenario == "malformed":
            report = tmp_path / "results.xml"
            report.write_bytes(report.read_bytes()[:20])
        elif scenario.startswith(("suite-", "root-")) or scenario == "balanced-suites":
            root = element_tree.fromstring(source.read_bytes())  # noqa: S314 - generated by pytest above
            suite = root.find("testsuite")
            assert suite is not None
            if scenario == "balanced-suites":
                other = deepcopy(suite)
                root.append(other)
                total = sum(int(child.attrib["tests"]) for child in root)
                root.set("tests", str(total))
                suite.set("tests", str(total))
                other.set("tests", "0")
            else:
                scope, counter = scenario.split("-")
                target = suite if scope == "suite" else root
                target.set(counter, str(int(suite.attrib[counter]) + 1))
            element_tree.ElementTree(root).write(tmp_path / "results.xml", encoding="utf-8")
    context = {
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_SHA": "a" * 40,
        "TEST_GROUP": "remaining",
    }
    metadata = {
        "runId": context["GITHUB_RUN_ID"],
        "runAttempt": context["GITHUB_RUN_ATTEMPT"],
        "commit": context["GITHUB_SHA"],
        "workflowSha": context["GITHUB_SHA"],
        "group": context["TEST_GROUP"],
        "outcome": "success",
        "junitPresent": True,
    }
    wrong_field = {
        "wrong-run": "runId",
        "wrong-attempt": "runAttempt",
        "wrong-commit": "commit",
        "wrong-workflow": "workflowSha",
        "wrong-group": "group",
        "wrong-outcome": "outcome",
    }.get(scenario)
    if wrong_field:
        metadata[wrong_field] = "different"
    if scenario != "metadata-missing":
        payload = json.dumps(metadata) if scenario != "metadata-invalid" else "[]"
        if scenario == "metadata-malformed":
            payload = payload[:20]
        (tmp_path / "run.json").write_text(payload, encoding="utf-8")
    if scenario == "missing-context":
        context["GITHUB_RUN_ID"] = ""
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "--results-directory",
            str(tmp_path),
            "--test-outcome",
            "success",
        ],
        env={**os.environ, **context, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    accepted = scenario in {"passed", "subtests", "suite-tests"}
    assert result.returncode == (0 if accepted else 1), result.stderr
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text())
    assert diagnosis["integrity"]["status"] == ("passed" if accepted else "failed")
    if scenario in {"subtests", "suite-tests"}:
        assert "::warning" in result.stdout
        assert diagnosis["warnings"] == ["junit-counter-mismatch:tests"]
        assert "subtests" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    if not accepted:
        assert "::error" in result.stdout
        assert diagnosis["integrity"]["problems"]
    if not accepted and (scenario.startswith(("suite-", "root-")) or scenario == "balanced-suites"):
        field = "tests" if scenario == "balanced-suites" else scenario.split("-")[1]
        assert diagnosis["integrity"]["problems"] == [f"junit-counter-mismatch:{field}"]


@pytest.mark.parametrize("outcome", ["failure", "skipped", "cancelled"])
def test_unsuccessful_step_keeps_diagnostics_without_replacing_verdict(tmp_path, outcome):
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPT),
            "--results-directory",
            str(tmp_path),
            "--test-outcome",
            outcome,
        ],
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    diagnosis = json.loads((tmp_path / "diagnosis.json").read_text())
    assert diagnosis["status"] == "missing"
    assert diagnosis["integrity"]["status"] == "not-required"


def test_workflow_requires_evidence_and_retains_upload_on_failure():
    import yaml

    workflow = SCRIPT.parents[2] / ".github/workflows/modelkit-ci.yml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["test"]["steps"]
    check = next(step for step in steps if "--test-outcome" in step.get("run", ""))
    assert check["if"] == "always()"
    assert check["env"]["TEST_OUTCOME"] == "${{ steps.pytest.outcome }}"
    assert check["env"]["TEST_GROUP"] == "${{ matrix.group }}"
    assert not check.get("continue-on-error", False)
    upload = next(step for step in steps if "actions/upload-artifact@" in step.get("uses", ""))
    assert upload["if"] == "always()"
    assert steps.index(upload) > steps.index(check)
