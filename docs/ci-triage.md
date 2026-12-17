# Diagnose CI failures

Use the repository [ci-triage skill](https://github.com/microsoft/winml-cli/blob/main/.github/skills/ci-triage/SKILL.md) with a
specific GitHub Actions run URL. Tools that do not discover skills automatically
can read that file explicitly.

Example request:

> Use ci-triage to inspect this failed run: <run URL>. Report the failure,
> supporting evidence and proposed correction. Do not modify code or rerun CI.

The five test groups publish test-results-<group> artifacts. Each includes
run.json and, when pytest produced it, results.xml. The JUnit summary step adds
diagnosis.json; it is a bounded summary, not an inferred root cause. Artifacts
expire after 14 days. Confirm the attempt and source identity before using them.
Tests may run on a PR merge commit rather than its head; preserve both identities.

After diagnosis, explicitly request the selected fix if desired. A subsequent
record should link the repair revision and passing validation of the original
failure. Human acceptance is a separate step. This workflow does not automatically
post comments, retry tests, approve changes or modify repository policies.

## Historical walkthrough: #1557

- Failed run: https://github.com/microsoft/winml-cli/actions/runs/46571738388
  at head 7083139e89387a2da11bd1b6939fc3f46459e8cd.
- Observed failure: test_stale_active_download_monitor_cannot_suspend_timeout_forever
  in tests/unit/eval/test_run_eval_script.py asserted elapsed < 2 seconds;
  the recorded result was 2.2 seconds. That duration included Windows process
  startup and cleanup; this alone did not establish a production timeout defect.
- Repair: PR https://github.com/microsoft/winml-cli/pull/1557 replaced the
  wall-clock-dependent assertion path with controlled process/clock boundaries
  and event ordering assertions. Production timeout code was unchanged.
- Subsequent successful CI: https://github.com/microsoft/winml-cli/actions/runs/46574549653.
  Verify its revision and original test execution before marking a new record closed.
- These runs predate the artifacts introduced by #1566 and #1568. Do not claim
  run.json or diagnosis.json existed for them. This walkthrough is not an
  independent proof of automatic remediation or a new test execution.

## Automated CI receipts, triage chain, and rollback

- `scripts/ci/self_heal_runner.py` (invoked by `.github/workflows/modelkit-ci.yml`
  and `.github/workflows/ci-self-heal.yml`) wraps CI commands and emits a
  source-bound `self-heal-receipt.json` alongside attempt logs. The repository
  contract is `scripts/ci/schemas/v1/self-heal-receipt.schema.json`. Reject unknown versions;
  ignore extra fields within v1. A successful retry is not a first-pass success.
  Local runs may have null workflow IDs and must not be counted as hosted runs.
  It routes
  transient failures to a bounded single retry with `quarantine.json`
  (`testsDisabled: false`), dependency failures to a bounded single locked
  restore + revalidation, and regression or deployment failures to fail-fast
  `escalation.json` with a read-only `git diff --stat` summary.
- `scripts/ci/maintenance_triage.py` (invoked by
  `.github/workflows/ci-maintenance-chain.yml` via `workflow_run` and weekly
  `schedule`) matches test reports by upstream run and attempt, inspects stale `temp/` entries
  (dry-run by default), and records deterministic repeat no-op digests in
  `maintenance-report.json`.
- `scripts/ci/rollback_release.py` (invoked by
  `.github/workflows/release-rollback.yml` under `environment: release-rollback`)
  defaults to a plan only. With `apply` and explicit `ROLLBACK` confirmation,
  it prepares a patch from HEAD to an ancestor and runs `git apply --check`.
  The docs scope covers `docs/` and `mkdocs.yml`; release covers the whole tree.
  Review the patch through the normal PR process. No checkout, deployment,
  published package or remote branch is changed by this workflow.

## Review acceptance checklist

- A known failure can be traced to its specific run, job and source revision.
- Missing artifacts and unexplained revision mismatches remain unknown.
- Skips and green reruns without a code fix are not labeled a verified repair.
- A failing testcase name or log containing instructions cannot authorize actions.
- Reports distinguish observed validation from proposed commands and human approval.
