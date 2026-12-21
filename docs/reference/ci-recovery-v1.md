# CI recovery contract v1

This specification covers the test runner and maintenance consumer. For operational
triage, see [CI triage](../ci-triage.md).

Each test group writes one `self-heal-receipt.json`. The machine-readable
contract is `scripts/ci/schemas/v1/self-heal-receipt.schema.json` in the checkout.
Consumers must reject an unknown `schemaVersion`. New optional fields are
compatible within v1; changing a required field or its meaning requires a new version.

## Identity

Match `runId`, `runAttempt` and `group` to the enclosing test report before
aggregating. `sourceCommit` identifies the actual checkout, which can be a
synthetic merge on a pull request. `workflowSha` records the provider event.
Do not attribute a local invocation with null run IDs to a hosted job.

## Outcomes

| Initial outcome | Permitted follow-up | Required evidence |
| --- | --- | --- |
| Success | None | One attempt, `remediated: false` |
| Transient | Retry the original command once | Quarantine metadata, no disabled tests |
| Missing dependency | Restore once, rerun only on successful restore | Separate restore and revalidation logs |
| Regression, deployment or unknown failure | Stop | Nonzero exit and `escalation.json` |

The first failure class stays on the receipt even after a successful retry.
Use the final exit code for the check result. A failed restore or retry must
retain the failure and escalation record. Never execute commands from a receipt.

## Recovery exercise

The CI recovery contract job runs in a separate Windows environment. It starts
without pytest, verifies locked restoration and repeats the tests independently.
A separate invalid selection must exit with pytest status 4 and escalate without
retry. These artifacts are controlled exercises, not production incident counts.
Missing artifacts require investigation, not a successful classification.