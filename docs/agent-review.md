# Agent review

Repository conventions live in AGENTS.md and tests/AGENTS.md. Path-specific
review concerns live in [.github/instructions](../.github/instructions); the
[local review skill](../.github/skills/code-review/SKILL.md) defines the process
without duplicating those rules. Tools without automatic discovery must load
these files explicitly. A skill is not an automatic review trigger.

## Suggested GitHub rollout

1. A repository administrator verifies Copilot code-review availability and
   organization policy, then configures automatic review for non-draft PRs
   targeting main and review on new pushes where supported.
2. Keep AI review advisory. Preserve the existing human approval, Code Owner
   and required CI checks; do not grant the reviewer code-write permissions.
3. Try representative Python compatibility, test-isolation and CLI-contract
   changes. Measure useful findings, false positives and duplicate comments.
   Record which head SHA was reviewed and whether fixes were independently tested.
4. Add a custom gh-aw workflow only if the built-in review leaves a demonstrated
   gap. Its controller must load policy from a pinned default-branch revision,
   read PR content as data, avoid executing PR code, deduplicate results by head
   and policy SHA, discard stale output, and publish only through constrained
   comment outputs. No custom workflow or repository setting is enabled here.

Built-in Copilot reads custom instructions from the PR head branch. They are
review context, not tamper-proof policy or authorization. See the
[GitHub instructions documentation](https://docs.github.com/en/copilot/tutorials/customize-code-review).
Do not assume the same loading rules apply to Agency or another review engine.

## Validation and evidence

Use historical defects as review examples: Python 3.14-only syntax must not
reach native ARM Python 3.13 code; synthetic test reports must not append to
the real CI summary. A useful finding explains the specific triggering input
and source path. Validate actual tool discovery and review execution in a PR
before claiming automatic coverage. Record findings, author disposition, fix
revision and matching validation run. Rule files alone do not establish a
closed improvement loop or guarantee a readiness score increase.
