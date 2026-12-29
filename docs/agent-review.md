# Agent review

For a read-only review, ask a skill-aware agent:

> Use code-review to review the current diff against main. Report findings
> with evidence and identify what you could not verify.

If your tool does not discover skills, point it to the
[review skill](https://github.com/microsoft/winml-cli/blob/main/.github/skills/code-review/SKILL.md)
in your checkout. It selects relevant references from its `references/` directory.
These are not path-based instructions for ordinary coding tasks. The repository
Copilot instructions point only to `AGENTS.md` and `tests/AGENTS.md`.

## Suggested GitHub rollout

1. Do not assume GitHub's built-in reviewer loads the local skill or its
   references. Verify this separately before relying on these checks.
   A repository administrator verifies Copilot code-review availability and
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

## Governed advisory review loop

The full scan at `bd2b8553` reproduced 36 findings from `ddbe46fb`.
The import rule matched public usage examples, and the skip rule matched a
quoted decorator in the activation graph builder. For parseable Python, check
`src-relative-imports-only` against import statements and
`pytest-no-unjustified-skip` against decorator locations. Keep text checks
when parsing fails. Do not convert public examples to relative imports.

For changes to these rules, run `tests/unit/utils/test_ci_pr_review_loop.py`
and compare the full reports by rule, path, line and excerpt. Retain real
imports and unsupported skips for owner review, even when the PR diff is clean.
The hosted PR review uses the base policy until the change lands.

- `.github/review-rules.json` stores versioned learned review rules with
  `status: "active"` or `status: "retired"`, origin provenance, and retirement
  reasons. Retired rules are preserved for auditability and excluded from
  execution.
- `scripts/ci/pr_review_loop.py` (invoked by `.github/workflows/pr-review-loop.yml`
   on pull requests and a weekly schedule) reads Git blobs without executing PR
   code. PRs compare the merge base and head under the same base policy. Each
   rule, path and trimmed statement matches one occurrence, ignoring line shifts
   and following Git-detected renames. `findings` lists new and existing head
   matches; `resolvedFindings` lists unmatched baseline occurrences, including
   deletions. Resolved means a rule no longer matches, not verified correctness.
   If a matching file exceeds 512 KiB or either scan exceeds 50 findings, counts
   are unavailable. Scheduled and manual runs remain full tracked-file scans.
- `.github/workflows/pr-review-summary.yml` runs after a successful PR scan.
   Only the publisher has PR write access. It runs default-branch code, checks
   the associated PR, head and base policy digest, and updates a single bot
   comment with counts and a run link. It never copies artifact text into the
   comment. If the association is missing, the head is stale or commenting is
   restricted, use the upstream job summary and `pr-review-loop-<run>-<attempt>`
   artifact. Comments are advisory and do not replace required checks.
- `.github/instructions/code-review.instructions.md` (`excludeAgent: "coding-agent"`)
  and `.github/workflows/pr-code-review.md` document the advisory-only review
  scope and point reviewers to `.github/skills/code-review/SKILL.md` and
  `.github/review-rules.json`.

## Validation and evidence

Use historical defects as review examples: Python 3.14-only syntax must not
reach native ARM Python 3.13 code; synthetic test reports must not append to
the real CI summary. A useful finding explains the specific triggering input
and source path. Validate actual tool discovery and review execution in a PR
before claiming automatic coverage. Record findings, author disposition, fix
revision and matching validation run. Rule files alone do not establish a
closed improvement loop or guarantee a readiness score increase.
