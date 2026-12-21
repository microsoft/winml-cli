# Contributing

We're always looking for your help to improve the product (bug fixes, new features, documentation, etc).

Agent-assisted contributions follow [AGENTS.md](AGENTS.md), with additional
[test instructions](tests/AGENTS.md) for changes under `tests/`. Tools that do not
discover AGENTS.md automatically should load these files explicitly.

The [x64 checkout checks](AGENTS.md#verify-the-x64-checkout) also run on fresh
Windows runners in [Development environments](.github/workflows/development-environments.yml)
for setup and command reference PRs, on manual dispatch and Mondays at 05:17 UTC.
For a scheduled failure, identify the first failing step and reproduce it at
the run's commit with the matching architecture and retained lockfile. If the
x64 pytest step started, check the `checkout-x64-<sha>-<attempt>` JUnit artifact
for individual failures. Include the failed run and the passing fix run in the
PR. A missing report does not certify a successful checkout.

## Contribute a code change

See the [PR authoring guide](docs/pr-authoring.md) for concise descriptions,
observable acceptance criteria and revision-specific validation evidence.

For AI-assisted PR reviews, see the [agent review guide](docs/agent-review.md).

* Start by reading the project [README](./README.md) to understand the scope and goals of WinML CLI.
* If your change is non-trivial or introduces new public facing APIs, please use the [feature request issue template](https://github.com/microsoft/winml-cli/issues/new) to discuss it with the team first.
* For all other changes, you can directly create a pull request (PR) and we'll be happy to take a look.
* Make sure your PR adheres to the coding conventions and standards below.

## Getting started

See the [README](./README.md#getting-started) for prerequisites and installation instructions. Then set up your development environment:

Development, CI, and Python pre-commit hooks use standard-GIL x64 Python 3.14.

From a Windows x64 checkout with `uv` installed, run `.\setup.ps1` to sync all
locked groups and extras, check the interpreter and installed dependencies, and
start `winml --help`. It stops on the first failure. Install hooks separately
using the command below. For native ARM64 use the separate preview setup.
The full development environment uses x64 Python even on Windows on Arm.
The separate native ARM64 runtime preview uses Python 3.13 and its own dependencies.

From a fresh Windows checkout with Git and uv available, run:

```powershell
git clone https://github.com/microsoft/winml-cli.git
cd winml-cli
uv sync --locked --all-extras --all-groups
uv run --no-sync pre-commit install
uv pip check --python .venv/Scripts/python.exe
uv run --no-sync winml --help
```

The root `.python-version` selects x64 Python 3.14 even on Windows on Arm.
uv manages the interpreter and environment; no setup wrapper is required.

### Package sources on Microsoft-managed machines

External contributors use the default public package sources. Microsoft-managed
machines that require the internal package proxy should set the override in the
current PowerShell session before installing packages:

```powershell
$env:UV_DEFAULT_INDEX = "https://packagefeedproxy.microsoft.io/pypi/simple"
```

To persist it for new terminals, also run:

```powershell
setx UV_DEFAULT_INDEX "https://packagefeedproxy.microsoft.io/pypi/simple"
```

`setx` does not update an already-running terminal or VS Code process. Do not
override this setting with a command-line public `--default-index` on an internal
machine. Keep machine-specific sources out of committed project metadata.

The public lockfiles include registry identities and artifact URLs. Changing
the default index is not a transparent mirror rewrite: `uv sync --locked` may
reject the changed resolution, and `--frozen` may still download public URLs.
Do not regenerate or relax the shared lock merely to bypass this restriction.
Instead, export the committed versions and hashes, then install those exact
artifacts through the configured proxy. From the repository root, for x64:

```powershell
New-Item -ItemType Directory -Force temp | Out-Null
uv venv --allow-existing
uv export --frozen --all-extras --all-groups --no-emit-project -o temp/proxy-requirements.txt
uv pip install --python .venv/Scripts/python.exe --require-hashes --no-deps -r temp/proxy-requirements.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
uv pip check --python .venv/Scripts/python.exe
uv run --no-sync pre-commit install
uv run --no-sync winml --help
```

For native ARM64, start at the repository root and use its separate project:

```powershell
New-Item -ItemType Directory -Force temp | Out-Null
cd _envs/arm64
uv venv --allow-existing
uv export --frozen --all-extras --all-groups --no-emit-project -o ../../temp/arm-proxy-requirements.txt
uv pip install --python .venv/Scripts/python.exe --require-hashes --no-deps -r ../../temp/arm-proxy-requirements.txt --find-links https://download-r2.pytorch.org/whl/cpu/torch/ --find-links https://download-r2.pytorch.org/whl/cpu/torchvision/
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
uv pip check --python .venv/Scripts/python.exe
uv run --no-sync winml --help
```

Stop if any command fails. Use `uv run --no-sync` for subsequent commands so uv
does not try to resolve a new proxy-specific lock. Frozen export uses the current
lock as-is; dependency maintainers must validate metadata/lock freshness against
the public index in CI. The editable install has separate build dependencies;
it does not re-resolve the locked runtime dependencies. If a locked version is
missing from the proxy, request mirroring instead of disabling hash checks.

### Optional local runtime settings

The repository includes [.env.example](.env.example) for optional Python encoding,
cache locations and download troubleshooting. After setting up the development
environment, copy it once from the repository root and edit the ignored `.env`:

```powershell
Copy-Item .env.example .env
uv run --env-file .env --no-sync winml --help
```

Do not overwrite an existing `.env`; add only the settings you need. `uv run`
loads this file only when `--env-file .env` (or `UV_ENV_FILE`) is supplied.
Existing shell variables take precedence. Paths in the example are commented
out: choose writable absolute paths on your machine, keeping the Hugging Face
dataset cache path short on Windows. The same option works with pytest, for
example `uv run --env-file .env --no-sync pytest tests/unit/cache/ --no-cov`.

The WinML CLI does not load `.env` itself. VS Code's Python debugger, however,
uses `${workspaceFolder}/.env` by default (the `python.envFile` setting).
After copying the template, check your cache and rule paths before debugging:
they can apply even without `uv --env-file`.

These settings configure the launched command, not dependency installation.
Microsoft-managed machines that need `UV_DEFAULT_INDEX` must still set it in
the shell before running uv, following the package-source instructions above.
External contributors keep the default public package sources.

### Visual Studio Code

Open the repository root after installing the dependencies above. Install the
recommended Python and Python Debugger extensions. The shared settings default
to the root `.venv`; if VS Code previously selected another interpreter, use
**Python: Select Interpreter** and select `.venv/Scripts/python.exe` explicitly.

The Testing panel discovers `tests/cli` by default, avoiding a full-suite scan
on every save. Refresh tests manually. To work on another module, change the
local `python.testing.pytestArgs` selection to its exact test directory. Select
`tests/unit/build` on its own: pytest recursion exclusions hide it when collecting
an ancestor directory. This default is a focused developer view, not full CI
coverage. Use **Debug Test** to debug a selected pytest case.

The Run and Debug panel has explicit x64 and native ARM64 CLI entries. Both
default to subcommand help; edit `args` locally for the workload being debugged.
The ARM entry requires the separate ARM environment described below and uses
that project as its working directory. Root test discovery continues to use
the full x64 development environment. Do not commit machine-specific paths
or local argument changes to the shared configuration.

### Native Windows ARM64 preview

On Windows on Arm, start from the repository root:

```powershell
cd _envs/arm64
uv sync --locked
uv pip check --python .venv/Scripts/python.exe
uv run --no-sync winml --help
```

The ARM project pin selects native Python 3.13 and its own `.venv`. Run ARM
commands in `_envs/arm64`; return to the root for x64 development and hooks.
Both environments coexist. ARM does not include datasets or PyArrow. See the
[ARM installation guide](docs/getting-started/installation.md#native-windows-arm64-runtime-preview).

CI runs these commands on x64 and ARM64 Windows runners, checks architecture,
and validates Linux docs dependencies. Startup checks do not certify GPU/NPU
execution. Install runtime check rules below for tasks that need them.

### Dependency reproducibility

The committed root `uv.lock` records dependencies for Windows development and
Linux docs. Root setup and CI use `uv sync --locked`. For dependency changes,
run `uv lock`, review the diff, and commit it with `pyproject.toml`. Record the
source commit, `uv --version`, and `uv run --no-sync python --version` for diagnosis.

ARM has a separate committed `_envs/arm64/uv.lock`, using PyPI and the official
PyTorch CPU index. Run `uv lock` inside `_envs/arm64` when intentionally changing
ARM dependencies, and commit its project metadata and lockfile together. CI
enforces `--locked` on both architectures and retains the locks for diagnosis.

### Prepare a dependency update on GitHub

Maintainers can run **Actions → Prepare dependency update → Run workflow**
after this workflow is available on the default branch. Select the source ref,
choose `x64` or `arm64`, and enter an existing package name (default: `httpx`).
An optional exact version is passed as `package==version`; leaving it empty
requests the latest version allowed by the existing project constraints.

The workflow uses the corresponding GitHub-hosted Windows architecture and
project interpreter pin. It runs `uv lock --upgrade-package` against public
PyPI while preserving the explicit PyTorch CPU source declarations. It then
checks the lock, installs with `--locked`, checks installed dependency
consistency, runs the lock-policy pytest cases and starts `winml --help`.
It does not override package sources on contributors' local machines.

Download the `dependency-update-<project>-<run>-<attempt>` artifact. It contains
the selected `uv.lock`, a repository-relative `lock.patch`, logs, JUnit results
when pytest ran, and `run.json` with the source commit, hashes, change status
and validation outcomes. Failure artifacts are diagnostic only; require
`validationPassed: true` before treating a result as validated. An unchanged
lock is reported as `changed: false`, not a new dependency version.

Review the patch against the recorded source commit, then apply it to a branch
and open a normal PR. Updating related transitive dependencies may be necessary
for resolution; inspect the full diff. Run package-specific tests and the normal
PR checks before merging. Lock-policy tests and CLI startup are not full runtime
compatibility certification. Update root and ARM locks in separate runs when
both need a change; their constraints can produce different versions.

This workflow only uploads artifacts. It has read-only repository permissions
and does not commit, create a PR, merge, or release dependencies automatically.
Artifacts expire after 14 days. No separate machine is required.

### CI dependency failures

The Windows test matrix runs [locked dependency setup](scripts/ci/install_dependencies.py)
before pytest. A download timeout, connection reset or HTTP 503 gets one retry
after five seconds. A recognized cache read error gets one restore with
`--no-cache`, without deleting the shared cache. Both recovery paths require
`uv sync --locked --python 3.14 --all-extras --check` before pytest can start.
Other failures stop the job. No test is retried or removed by this step.

For a failed shard, open the job summary and the `test-results-<group>` artifact.
Match the run ID, attempt, group and SHA in `dependencies.json` to `run.json`.
Each dependency step records its action, classification and exit code; detailed
uv diagnostics stay in the job log. A missing receipt is not proof of success.
If the retry fails, check the package source or lock change before rerunning.
For a regression in the recovery logic, restore the direct
`uv sync --locked --python 3.14 --all-extras` step through a reviewed PR and
verify the same matrix checks. Do not relax the lock or skip failing tests.

### Runtime check rules

When running WinML CLI from a source tree (`uv run winml ...`), you need to populate the runtime check rule zips locally. See [`src/winml/modelkit/analyze/rules/runtime_check_rules/README.md`](./src/winml/modelkit/analyze/rules/runtime_check_rules/README.md) for setup options (GitHub release for external contributors, `gim-home` script for Microsoft internal, `WINMLCLI_RULES_DIR` override).

For external contributors, download from a GitHub release:

```bash
gh release download <tag> --repo microsoft/winml-cli --pattern 'rules-v*.zip' --dir .
Expand-Archive -Path .\rules-v*.zip -DestinationPath src\winml\modelkit\analyze\rules\runtime_check_rules -Force
```

## Coding conventions and standards

### Python code style

Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) and [Google's Python style guide](https://google.github.io/styleguide/pyguide.html). A maximum line length of 100 characters is enforced.

This project uses the following tools to maintain code quality:

- **Ruff** for linting and formatting
- **Mypy** for type checking
- **Pytest** for testing

Before submitting a pull request, please ensure:

```bash
uv run --no-sync ruff check src/ tests/ scripts/ci/
uv run --no-sync ruff format --check src/ tests/
uv run --no-sync mypy -p winml.modelkit
uv run --no-sync pytest tests/
```

### Testing

For failed GitHub Actions runs, use the [CI triage guide](docs/ci-triage.md)
to connect diagnostics, repair revisions and revalidation evidence.

New code *must* be accompanied by unit tests. Code coverage should aim at maintaining over 80% coverage.

The CI matrix also checks evidence after a successful pytest step. Its JUnit
report must parse, contain at least one passing test and no failures/errors.
Declared `failures`, `errors` and `skipped` counts must match the test cases
in each suite and the report root. An invalid or understated `tests` count
fails the check. A higher total triggers a warning instead: pytest can count
passing subtests without separate XML entries. Check the pytest log to
distinguish subtests from missing results.
`run.json` must agree with the job's run ID, attempt, matrix group and checkout
SHA (`GITHUB_SHA`, including GitHub's synthetic PR merge commit). Missing,
malformed, empty, skipped-only or mismatched evidence fails the evidence step
and produces an error annotation plus structured `diagnosis.json` problems.
The artifact upload still runs on failure. Failed, skipped or cancelled pytest
steps retain their original outcome; their missing reports remain diagnostic
information rather than being relabeled as passing tests. Standalone use of
`summarize_junit.py` without `--test-outcome` remains diagnostic-only.

For a comprehensive local test inventory, run `tests/unit/build` separately:
the existing recursion exclusions hide that directory, and combining an ancestor
path with this explicit path does not restore its collection. Include the
skill tests as well. E2E tests are opt-in and require the corresponding models,
datasets, execution providers, and hardware; a default test run does not certify
every provider. See the [pytest guide](docs/pytest-best-practices.md) for markers.

```bash
uv run --no-sync pytest tests/ skills/adding-model-support/tests/ skills/auto-optimize/tests/
uv run --no-sync pytest tests/unit/build/
```

#### Network integration tests on Windows

Integration tests can download real models and datasets. A full `pytest tests/`
run includes these tests; the unit-test CI matrix does not run every integration
test. Report the exact scope executed when describing validation.

If Hugging Face dataset loading fails with `WinError 206`, use a short writable
dataset cache path before starting pytest. Dataset lock filenames can repeat
the cache path, so a deeply nested checkout or campaign cache can exceed Windows
path limits even when the dataset files themselves fit:

```powershell
$env:HF_DATASETS_CACHE = Join-Path $HOME '.cache/hfds'
```

If model downloads stall inside `huggingface_hub.file_download.xet_get`, try the
HTTP download fallback in the same shell and rerun the failing tests:

```powershell
$env:HF_HUB_DISABLE_XET = '1'
uv run --no-sync pytest tests/integration/eval/test_depth_estimation.py tests/integration/eval/test_zero_shot_classification.py --no-cov -q
```

These are session-local troubleshooting settings, not repository defaults. Keep
the existing test timeout and assertions; a download failure is not a passing
test. Neither setting changes the locked dependencies or enables legacy dataset
scripts. For script-based datasets with a Parquet conversion, explicitly select
the supported dataset revision (for example, `refs/convert/parquet`); stream the
requested sample count when the test does not need the complete dataset.

### License header

All Python source files **must** include the MIT license header at the top of the file:

```python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
```

The pre-commit hook configured in [Getting started](#getting-started) will automatically insert this header on new `.py` files.

## Licensing guidelines

This project welcomes contributions and suggestions. Most contributions require you to
agree to a Contributor License Agreement (CLA) declaring that you have the right to,
and actually do, grant us the rights to use your contribution. For details, visit
https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA-bot will automatically determine whether you need
to provide a CLA and decorate the PR appropriately (e.g., label, comment). Simply follow the
instructions provided by the bot. You will only need to do this once across all repositories using our CLA.

## Code of conduct

See [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md).

## Report a security issue

See [SECURITY.md](./SECURITY.md).
