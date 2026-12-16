---
name: pr-authoring
description: Draft or update a winml-cli PR title, description, observable acceptance criteria and review-readiness assessment from the final diff and actual validation evidence. Not a code reviewer or automatic publisher.
---

# PR authoring

Read repository AGENTS.md and CONTRIBUTING.md before preparing a PR. Follow any
existing PR template without duplicating sections. Use the
[description guide](references/description-guide.md) for structure and examples.
Scale detail to the change: a documentation fix may need two paragraphs; runtime,
architecture or dependency changes need explicit compatibility and validation bounds.

## Ground the description

- Establish destination repository, base, head SHA and requested scope. Inspect
  the final diff and related code/docs; do not reconstruct the change from chat
  history or the existing PR description alone.
- Explain the concrete problem, affected users and resulting behavior. Use a
  before/after example when it clarifies the contract. Do not invent motivation,
  benchmark claims, acceptance criteria or user agreement.
- Write observable acceptance conditions, then map each to available evidence.
  A requested outcome is not automatically fulfilled by its implementation.
- Read actual commands/results and CI for the relevant head. Label validation
  passed, failed, pending, not run or not applicable, as supported. Attach the
  tested SHA/run link when available; identify uncommitted content if relevant.
  Old-head success is historical evidence, not final-head verification. Account
  for synthetic merge SHAs and test selection rather than assuming equivalence.
- Document material risks, missing validation and dependencies. For winml-cli,
  consider x64 versus native ARM64, Python targets, EP/hardware scope, public
  versus internal package sources, lock freshness and CLI/docs/skills contracts
  when the diff touches them. A help smoke test does not certify inference.
- Rewrite obsolete claims when scope changes. Retain useful maintainer notes,
  issue links and integration constraints; remove abandoned implementation detail.

## Separate readiness from authority

A readiness recommendation is not approval. Report review-ready only when the
scope and acceptance conditions are understandable, relevant evidence is current,
known blockers are resolved or explicitly identified, and integration constraints
are clear. If relevant checks are pending or failing, state that limitation and
recommend keeping a new PR in Draft; a human can still request early feedback.
Do not silently revert an existing Ready PR to Draft.

Follow AGENTS.md for Draft creation and repository-specific formatting. Do not
use a Test plan heading. Use Validation for actual results; label suggested
future commands explicitly. Do not run tests, modify source, publish, request
reviewers, change state or merge solely to improve the description. Those actions
require the user's task authorization, which may already exist in the session.

## Publish only within the requested action

For an authorized create/update, re-read the online PR immediately before writing.
Preserve concurrent maintainer additions; reconcile with the new diff rather than
blindly replacing the body. If edits conflict and intent is unclear, return a
proposed revision instead of overwriting them. Send multiline bodies through a
structured API or a UTF-8 body file, never interpolated shell text.

Read back the title/body after writing and confirm repository, base/head and
Draft/Ready state. Return the actual PR URL and concise validation limitations.
Never treat description edits as permission to mark ready, approve or merge.
