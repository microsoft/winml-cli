# Repository agent instructions

## Cardinal Rules

### 1. No Hardcoded Logic

Never hardcode model architecture names, node/operator names, input/output tensor names, layer naming patterns, or any model-specific logic. All solutions must be universal and architecture-agnostic.

### 2. Pytest Only

All testing uses pytest with code-generated results. Never create standalone test scripts, use LLM-generated expectations, or generate test data manually.

### 3. Mandatory Test Verification

Run the **necessary pytest scope** after every implementation or test revision (for example, affected test files/modules/cases).
Run full suite `uv run --no-sync pytest tests/` only when explicitly requested, before merge/release, or when impact is broad/unclear.
Never assume tests pass without verification.

### 4. Never Skip Failing Tests

Investigate root cause and fix the underlying issue. Never use `pytest.mark.skip` or `xfail` to hide failures. Skips are only acceptable for hardware/EP requirements (CUDA, Dml, AVX).

## Development Commands

- **Python**: After setup, use `uv run --no-sync` to preserve the environment. Never run bare Python commands.
- **Temp files**: Use `temp/` folder in project root.
- **Node.js**: Available via fnm. Use `eval "$(fnm env)"` before npm/npx commands.

## Import Rules

### Source code (`src/`)

- **Relative imports** through `__init__.py`: `from ..onnx import ONNXDomain` (not `from winml.modelkit.onnx.domains import ONNXDomain`)
- **Within the same package**, sibling-relative is fine: `from .utils import EXTERNAL_DATA_THRESHOLD`
- Never use absolute `from winml.modelkit.*` paths in source code

### Test code (`tests/`)

- **Absolute imports** from package level: `from winml.modelkit.onnx import ONNXDomain`
- Never reach into internal submodules for symbols exported by `__init__.py`
- **Exception**: private `_`-prefixed functions may use internal imports for testing implementation details

### `__init__.py` public API

- Every symbol that external code needs must be exported in the package's `__init__.py`
- When adding new public classes/functions, add them to both the import and `__all__`
- Private (`_`-prefixed) symbols are never added to `__init__.py`

## Code Quality

- Run `uv run --no-sync ruff check --fix` on changed Python files after revising them.
- Follow naming rules in [`/docs/naming-convention.md`](/docs/naming-convention.md) (ONNX, EP, QDQ, Op acronym casing)
- Always ask clarifying questions before planning if requirements are ambiguous
- Critically evaluate proposals — challenge design decisions when warranted

## CLI output style

- Do not use emojis. For example, use "Done" or "In progress" instead of
  emojis to show progress.
- Do not use only color or bolding to differentiate words or show progress.
  For example, if green denotes completion, also write "Done" next to it;
  likewise, pair yellow with "In progress" and red with "Blocked".
- If using color to show important information in a dense line, consider
  adding a line break for accessibility.
- Only use all caps for acronyms and where required by official names.
- Use visual sections to break up information.
- Use sentence case for titles, such as the device-list and
  execution-provider-list titles.

## Git

- Never add `Co-Authored-By` when doing git commit
- Do not include "Test plan" section in PR descriptions

## Set up

Follow [CONTRIBUTING.md](CONTRIBUTING.md#getting-started), including runtime
check rules when required. Development uses standard-GIL x64 Python 3.14;
use the separate `_envs/arm64` project for the native ARM64 preview when available.

### Verify the x64 checkout

From the root after setup, run these checks before diagnosing a startup or
command discovery failure. They need no model downloads or accelerator.

```powershell
uv run --no-sync python -c "import sys, sysconfig; print(sys.version, sysconfig.get_platform(), sysconfig.get_config_var('Py_GIL_DISABLED'))"
uv run --no-sync winml --help
uv run --no-sync python -m pytest tests/unit/test_uv_lock.py tests/cli/test_help_cli.py --no-cov -q
```

Stop on failure. Expect Python 3.14, `win-amd64`, and a disabled-GIL flag of
`0` or `None`. If the interpreter differs, check the project directory and
`UV_PROJECT_ENVIRONMENT` before changing any dependencies. Do not replace a
developer's environment to fix a mismatch. For a command reference mismatch,
compare `winml <command> --help` with the [command map](docs/commands/overview.md)
and the command's flag table. These checks do not replace affected tests.

## Make and verify a change

1. Inspect the relevant implementation and tests. Preserve unrelated local edits.
2. Make a bounded change that follows the shared rules. Use the existing
   [model-support skill](skills/adding-model-support/SKILL.md) or
   [optimization skill](skills/auto-optimize/SKILL.md) when the task calls for it.
3. Run the affected pytest files, plus Ruff lint and format checks on changed
   Python files. Use `uv run --no-sync mypy -p winml.modelkit` for package typing checks.
   Follow the test-verification rules above for when a full suite is required; run `tests/unit/build/`
   separately if that scope is needed, as described in CONTRIBUTING.md.
4. Report the exact commands and outcomes. Separate observed results from
   untested hardware, execution providers, models, and datasets.

## Deliver

When a PR is requested, create a Draft PR with the problem, resulting behavior,
and validation evidence. Preserve the existing review and required-check gates.
Do not merge, mark ready, release, or deploy without explicit authorization.
Never represent a proposed check as executed or a failed check as passing.
