# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Governed PR review and continuous-improvement rule lifecycle runner.

Evaluates changed repository files (read-only, never executing PR code) against
active learned rules in ``.github/review-rules.json``, excludes retired rules,
deduplicates output per ``(headSha, policySha)``, and supports governed rule
promotion and retirement with auditable provenance.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path


MAX_FILE_BYTES = 512 * 1024
MAX_FINDINGS = 50


def load_ruleset(rules_path: Path) -> tuple[dict[str, object], str]:
    """Load the governed review ruleset and compute its SHA-256 policy digest."""
    raw = rules_path.read_bytes()
    policy_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise TypeError("Review rules file must be a JSON object with a 'rules' list.")
    return data, policy_sha


def active_rules(ruleset: dict[str, object]) -> list[dict[str, object]]:
    """Return only active rules; retired or superseded rules are explicitly excluded."""
    rules = ruleset.get("rules", [])
    return [rule for rule in rules if isinstance(rule, dict) and rule.get("status") == "active"]


def retired_rule_ids(ruleset: dict[str, object]) -> list[str]:
    """Return IDs of retired rules for auditability and exclusion proof."""
    rules = ruleset.get("rules", [])
    return [
        str(rule.get("id", ""))
        for rule in rules
        if isinstance(rule, dict) and rule.get("status") == "retired"
    ]


def _matches_any_glob(rel_path: str, globs: list[str]) -> bool:
    """Match a POSIX relative path against glob patterns, including zero-depth ``**/``."""
    for pattern in globs:
        if fnmatch.fnmatch(rel_path, pattern):
            return True
        if "**/" in pattern and fnmatch.fnmatch(rel_path, pattern.replace("**/", "")):
            return True
    return False


PARSE_ERRORS = (SyntaxError, RecursionError)


def evaluate_files(
    repo_root: Path,
    rel_paths: list[str],
    ruleset: dict[str, object],
    *,
    blobs: dict[str, str] | None = None,
    skipped: set[str] | None = None,
    limit: int = MAX_FINDINGS,
) -> list[dict[str, object]]:
    """Evaluate target files against all active rules without executing target code."""
    findings: list[dict[str, object]] = []
    enabled = active_rules(ruleset)
    compiled: list[tuple[dict[str, object], re.Pattern[str], re.Pattern[str] | None]] = []
    for rule in enabled:
        pattern = re.compile(str(rule["pattern"]))
        exempt = re.compile(str(rule["exemptPattern"])) if rule.get("exemptPattern") else None
        compiled.append((rule, pattern, exempt))

    for rel in sorted(set(rel_paths)):
        posix_rel = rel if blobs is not None else rel.replace("\\", "/")
        applicable = [
            entry
            for entry in compiled
            if _matches_any_glob(
                posix_rel, [str(glob) for glob in entry[0].get("pathGlobs", ["*"])]
            )
            and not _matches_any_glob(
                posix_rel, [str(glob) for glob in entry[0].get("excludeGlobs", [])]
            )
        ]
        if not applicable:
            continue
        full_path = repo_root / posix_rel
        if blobs is not None:
            oid = blobs[rel]
            if int(_git(repo_root, "cat-file", "-s", oid)) > MAX_FILE_BYTES:
                if skipped is not None:
                    skipped.add(rel)
                continue
            raw = _git(repo_root, "cat-file", "blob", oid)
        else:
            try:
                if (
                    not full_path.resolve().is_relative_to(repo_root.resolve())
                    or not full_path.is_file()
                ):
                    continue
                with full_path.open("rb") as stream:
                    raw = stream.read(MAX_FILE_BYTES + 1)
            except OSError:
                continue
        if len(raw) > MAX_FILE_BYTES:
            continue
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        decorators: dict[int, int] = {}
        code_lines: dict[str, set[int]] = {}
        if posix_rel.endswith(".py") and (
            "@pytest.mark." in text or "from winml.modelkit." in text
        ):
            try:
                tree = ast.parse(text)
            except PARSE_ERRORS:
                pass
            else:
                imports: set[int] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        imports.add(node.lineno)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        for decorator in node.decorator_list:
                            decorators[decorator.lineno] = decorator.end_lineno or decorator.lineno
                code_lines["pytest-no-unjustified-skip"] = set(decorators)
                code_lines["src-relative-imports-only"] = imports
        for rule, pattern, exempt in applicable:
            candidates = code_lines.get(str(rule["id"]))
            for line_no, line in enumerate(lines, start=1):
                if candidates is not None and line_no not in candidates:
                    continue
                if not pattern.search(line):
                    continue
                statement = " ".join(lines[line_no - 1 : decorators.get(line_no, line_no)])
                if exempt is None or not exempt.search(statement):
                    findings.append(
                        {
                            "ruleId": str(rule["id"]),
                            "severity": str(rule.get("severity", "medium")),
                            "path": posix_rel,
                            "line": line_no,
                            "excerpt": line.strip()[:200],
                            "statementSha": hashlib.sha256(statement.strip().encode()).hexdigest(),
                            "guidance": str(rule.get("guidance", "")),
                            "origin": str(rule.get("origin", "")),
                        }
                    )
                    if len(findings) >= limit:
                        return findings
    return findings


def promote_rule(
    rules_path: Path,
    *,
    rule_id: str,
    title: str,
    origin: str,
    pattern: str,
    path_globs: list[str],
    guidance: str,
    severity: str = "medium",
    exempt_pattern: str | None = None,
) -> dict[str, object]:
    """Promote a new bounded learned rule into the governed ruleset."""
    ruleset, _ = load_ruleset(rules_path)
    rules: list[dict[str, object]] = list(ruleset["rules"])  # type: ignore[arg-type]
    if any(r.get("id") == rule_id for r in rules):
        raise ValueError(f"Rule ID already exists: {rule_id}")
    re.compile(pattern)
    if exempt_pattern:
        re.compile(exempt_pattern)
    entry: dict[str, object] = {
        "id": rule_id,
        "title": title,
        "status": "active",
        "severity": severity,
        "origin": origin,
        "pathGlobs": path_globs,
        "pattern": pattern,
        "guidance": guidance,
        "promotedAt": datetime.now(UTC).isoformat(),
    }
    if exempt_pattern:
        entry["exemptPattern"] = exempt_pattern
    rules.append(entry)
    ruleset["rules"] = rules
    rules_path.write_text(json.dumps(ruleset, indent=2) + "\n", encoding="utf-8")
    return entry


def retire_rule(rules_path: Path, *, rule_id: str, reason: str) -> dict[str, object]:
    """Retire an existing learned rule with an auditable retirement reason."""
    if not reason.strip():
        raise ValueError("Retirement reason must not be empty.")
    ruleset, _ = load_ruleset(rules_path)
    rules: list[dict[str, object]] = list(ruleset["rules"])  # type: ignore[arg-type]
    for rule in rules:
        if rule.get("id") == rule_id:
            rule["status"] = "retired"
            rule["retiredAt"] = datetime.now(UTC).isoformat()
            rule["retirementReason"] = reason.strip()
            ruleset["rules"] = rules
            rules_path.write_text(json.dumps(ruleset, indent=2) + "\n", encoding="utf-8")
            return rule
    raise ValueError(f"Rule ID not found: {rule_id}")


def discover_changed_files(repo_root: Path, base_ref: str, head_ref: str) -> list[str]:
    """Review tracked files on scheduled runs and only changed files on PRs."""
    args = (
        ["diff", "-z", "--name-only", "--diff-filter=ACMR", f"{base_ref}...{head_ref}", "--"]
        if base_ref
        else ["ls-files", "-z"]
    )
    proc = subprocess.run(  # noqa: S603 - read-only git diff with explicit refs
        ["git", *args],  # noqa: S607 - read-only git
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return [path for path in proc.stdout.split("\0") if path]


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)  # noqa: S603, S607


def _compare_revisions(root: Path, base: str, head: str, ruleset: dict[str, object]) -> dict:
    ancestor = _git(root, "merge-base", "--", base, head).decode().strip()
    entries = iter(
        _git(root, "diff", "--raw", "--no-abbrev", "-z", "-M", ancestor, head, "--").split(b"\0")
    )
    before: dict[str, str] = {}
    after: dict[str, str] = {}
    renamed: dict[str, str] = {}
    skipped: set[str] = set()
    for entry in entries:
        if not entry:
            break
        old_mode, new_mode, old_oid, new_oid, status = entry.decode().split()
        old = next(entries).decode("utf-8")
        new = next(entries).decode("utf-8") if status.startswith("R") else old
        if old_mode.startswith(":100"):
            before[old] = old_oid
            renamed[old] = new
        if new_mode.startswith("100"):
            after[new] = new_oid

    def scan(blobs: dict[str, str]) -> list[dict[str, object]]:
        return evaluate_files(
            root, list(blobs), ruleset, blobs=blobs, skipped=skipped, limit=MAX_FINDINGS + 1
        )

    prior, current = scan(before), scan(after)
    truncated = max(len(prior), len(current)) > MAX_FINDINGS
    counts = dict.fromkeys(("new", "existing", "resolved"), 0)
    resolved = []
    if not truncated and not skipped:
        unmatched = defaultdict(deque)
        for item in prior:
            key = (renamed[str(item["path"])], item["ruleId"], item["statementSha"])
            unmatched[key].append(item)
        for item in current:
            matches = unmatched[item["path"], item["ruleId"], item["statementSha"]]
            category = "existing" if matches else "new"
            if matches:
                matches.popleft()
            item["category"] = category
            counts[category] += 1
        resolved = [item for matches in unmatched.values() for item in matches]
        counts["resolved"] = len(resolved)
    return {
        "mergeBaseSha": ancestor,
        "reviewedFiles": sorted(after),
        "findings": current[:MAX_FINDINGS],
        "resolvedFindings": resolved,
        "counts": None if truncated or skipped else counts,
        "skippedFiles": sorted(skipped),
        "truncated": truncated,
    }


def render_review_markdown(report: dict[str, object]) -> str:
    """Render an advisory, emoji-free review report with a deduplication marker."""
    marker = str(report["dedupMarker"])
    findings = report["findings"]
    lines = [
        marker,
        "### Advisory PR review loop",
        "",
        f"- Head SHA: `{report['headSha'] or 'local'}`",
        f"- Policy SHA: `{str(report['policySha'])[:12]}`",
        f"- Active rules evaluated: **{report['activeRuleCount']}** "
        f"(retired excluded: {len(report['retiredRuleIds'])})",
        f"- Findings: **{len(findings)}**",
    ]
    if "counts" in report:
        counts = report["counts"]
        if not counts:
            lines.append("Comparison incomplete: file or finding limit exceeded. Review manually.")
        else:
            lines.append(
                f"New: **{counts['new']}** | Existing: **{counts['existing']}** | "
                f"Resolved: **{counts['resolved']}**"
            )
            findings = sorted(findings, key=lambda item: item["category"] != "new")
            findings.extend(dict(item, category="resolved") for item in report["resolvedFindings"])
    if not findings and report.get("counts", True):
        lines.extend(["", "No actionable defects found in the reviewed scope."])
    else:
        lines.append("")
        lines.extend(
            f"- {item.get('category', '')} **[{item['severity']}]** `{item['ruleId']}` at "
            f"`{item['path']}:{item['line']}` — {item['guidance']}"
            for item in findings
        )
    lines.append("")
    lines.append(
        "This review is advisory only. Human review, Code Owners, and required CI checks "
        "remain authoritative."
    )
    return "\n".join(lines) + "\n"


def run_review(
    *,
    repo_root: Path,
    rules_path: Path,
    output_dir: Path,
    files: list[str] | None = None,
    base_ref: str = "",
    head_ref: str = "HEAD",
    head_sha: str = "",
) -> dict[str, object]:
    """Execute the governed advisory review and emit source-bound JSON + Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ruleset, policy_sha = load_ruleset(rules_path)
    resolved_head = head_sha or os.environ.get("GITHUB_SHA", "")
    if base_ref and files is None:
        actual = (
            _git(repo_root, "rev-parse", "--verify", "--end-of-options", f"{head_ref}^{{commit}}")
            .decode()
            .strip()
        )
        if head_sha and actual != head_sha:
            raise ValueError("Review head does not match the requested commit")
        resolved_head = actual
        results = _compare_revisions(repo_root, base_ref, actual, ruleset)
    else:
        target_files = (
            files if files is not None else discover_changed_files(repo_root, "", head_ref)
        )
        results = {
            "reviewedFiles": sorted(set(target_files)),
            "findings": evaluate_files(repo_root, target_files, ruleset),
        }
    marker = f"<!-- winml-review-loop:head={resolved_head or 'local'}:policy={policy_sha[:12]} -->"

    report: dict[str, object] = {
        "schemaVersion": 1,
        "advisoryOnly": True,
        "headSha": resolved_head,
        "policySha": policy_sha,
        "dedupMarker": marker,
        **results,
        "activeRuleCount": len(active_rules(ruleset)),
        "retiredRuleIds": retired_rule_ids(ruleset),
        "recordedAt": datetime.now(UTC).isoformat(),
    }
    (output_dir / "review-findings.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = render_review_markdown(report)
    (output_dir / "review-summary.md").write_text(markdown, encoding="utf-8")
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with Path(summary_env).open("a", encoding="utf-8") as stream:
            stream.write("\n" + markdown)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for governed PR review and rule lifecycle operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=Path(".github/review-rules.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("REVIEW_OUTPUT_DIR", "temp/review-loop")),
    )
    parser.add_argument("--base-ref", default=os.environ.get("BASE_SHA", ""))
    parser.add_argument("--head-ref", default="HEAD")
    parser.add_argument("--head-sha", default=os.environ.get("HEAD_SHA", ""))
    parser.add_argument("--files", nargs="*", default=None)
    parser.add_argument(
        "--fail-on-high",
        action="store_true",
        help="Exit non-zero if any high-severity finding is detected.",
    )
    args = parser.parse_args(argv)
    rules_path = (
        args.rules_file if args.rules_file.is_absolute() else args.repo_root / args.rules_file
    )
    report = run_review(
        repo_root=args.repo_root,
        rules_path=rules_path,
        output_dir=args.output_dir,
        files=args.files,
        base_ref=args.base_ref,
        head_ref=args.head_ref,
        head_sha=args.head_sha,
    )
    if args.fail_on_high and any(
        item.get("severity") == "high" and item.get("category", "new") == "new"
        for item in report["findings"]  # type: ignore[union-attr]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
