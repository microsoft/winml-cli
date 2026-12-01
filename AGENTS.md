# Agent workflow

Read [CLAUDE.md](CLAUDE.md) before changing code. It is the shared source of
coding, validation, CLI-output, and Git rules for all agents. For changes under
`tests/`, also read [tests/CLAUDE.md](tests/CLAUDE.md).

## Set up

Follow [CONTRIBUTING.md](CONTRIBUTING.md#getting-started), including runtime
check rules when required. Development uses standard-GIL x64 Python 3.14;
Windows on Arm still requires the x64 interpreter. Use `uv run` for Python tools.

## Make and verify a change

1. Inspect the relevant implementation and tests. Preserve unrelated local edits.
2. Make a bounded change that follows the shared rules. Use the existing
   [model-support skill](skills/adding-model-support/SKILL.md) or
   [optimization skill](skills/auto-optimize/SKILL.md) when the task calls for it.
3. Run the affected pytest files, plus Ruff lint and format checks on changed
   Python files. Use `uv run mypy -p winml.modelkit` for package typing checks.
   Follow CLAUDE.md for when a full suite is required; run `tests/unit/build/`
   separately if that scope is needed, as described in CONTRIBUTING.md.
4. Report the exact commands and outcomes. Separate observed results from
   untested hardware, execution providers, models, and datasets.

## Deliver

When a PR is requested, create a Draft PR with the problem, resulting behavior,
and validation evidence. Preserve the existing review and required-check gates.
Do not merge, mark ready, release, or deploy without explicit authorization.
Never represent a proposed check as executed or a failed check as passing.
