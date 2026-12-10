# PR description guide

Use the following sections when useful; omit empty or irrelevant sections.
Avoid template filler and repeated file inventories. Existing repository templates
and explicit user requirements take precedence.

| Section | Required substance when applicable |
|---|---|
| Background | Concrete trigger/problem, affected users and practical consequence |
| Changes | Final behavior and important implementation choices; focused before/after example |
| Acceptance criteria | Observable outcomes needed to consider the request complete |
| Validation | Actual checks, outcomes, tested revisions and links; pending/not-run scope |
| Risks and limitations | Compatibility, unverified scenarios, rollout/rollback or migration needs |
| Dependencies | Related PRs, ordering and integration checks; omit if none |

Acceptance describes the outcome; validation describes the evidence. Never claim
an acceptance condition passed merely because a workflow or test was added.

## Examples of evidence boundaries

- Documentation: verify commands and references against the actual source. Link
  checks do not prove that the documented setup was executed on a fresh machine.
- Bug fix: show the failing trigger and the relevant regression result. Distinguish
  code inspection, reproduction, mocked tests, hosted CI and hardware validation.
- Dependencies: identify the changed lock/project pair and installation platforms.
  A passing x64 run does not prove ARM installation or internal-proxy availability.
- Formatting: AST equivalence does not prove compatibility with an older Python
  grammar. Report syntax checks for each supported target separately.

Example wording (substitute only observed values):

> Acceptance: a native ARM environment installs the locked dependencies and starts
> the CLI using the supported interpreter.
>
> Validation: the ARM setup job passed on commit <SHA>, including architecture and
> dependency checks plus CLI help (<run URL>). GPU/NPU inference was not exercised.

## Readiness checklist

- Does the title describe the final change, not a superseded approach?
- Can a new reviewer identify the problem and expected behavior without chat history?
- Are acceptance conditions concrete and linked to evidence or explicit gaps?
- Do test counts, CI links and statuses belong to the stated source revision?
- Are failed, pending, skipped and not-run checks distinguished from passing checks?
- Are platform/runtime and dependency limitations stated where material?
- Are dependent PR order and retained maintainer notes correct?
- Has the requested external action actually been authorized?

A passed checklist supports review preparation, not release certification or
permission to bypass human review and branch protection.
