# Contributing

We're always looking for your help to improve the product (bug fixes, new features, documentation, etc).

## Contribute a code change

* Start by reading the project [README](./README.md) to understand the scope and goals of WinML CLI.
* If your change is non-trivial or introduces new public facing APIs, please use the [feature request issue template](https://github.com/microsoft/winml-cli/issues/new) to discuss it with the team first.
* For all other changes, you can directly create a pull request (PR) and we'll be happy to take a look.
* Make sure your PR adheres to the coding conventions and standards below.

## Getting started

See the [README](./README.md#getting-started) for prerequisites and installation instructions. Then set up your development environment:

Development, CI, and Python pre-commit hooks use standard-GIL x64 Python 3.14.
The CLI no longer supports older Python runtimes. On Windows on Arm, explicitly
install the x64 interpreter rather than a native Arm64 build.

From a fresh Windows checkout with Git and uv available, run
`./scripts/bootstrap.ps1` in PowerShell. It installs the supported x64 interpreter,
syncs all development dependencies, installs hooks, and checks `winml --help`.
It stops at the first failed command; rerun it after resolving the reported
failure. The equivalent individual commands are:

```bash
git clone https://github.com/microsoft/winml-cli.git
cd winml-cli
uv python install cpython-3.14-windows-x86_64-none
uv sync --python cpython-3.14-windows-x86_64-none --all-extras --all-groups
uv run pre-commit install
```

This installs all dependencies and enables [pre-commit hooks](https://pre-commit.com/) that automatically check license headers, formatting (Ruff), trailing whitespace, and YAML syntax on every commit.

The bootstrap checks CLI startup, not model execution or hardware readiness.
Install the runtime check rules below before tasks that require them, then run
the pytest scope relevant to your change.

### Dependency reproducibility

The repository currently ignores `uv.lock`, so a new checkout resolves the
version ranges in `pyproject.toml` again. The bootstrap standardizes the runtime
and setup commands but does not guarantee identical dependency versions across
machines. Keep the generated local lockfile when reproducing an issue and
record the source commit, `uv --version`, and `uv run --no-sync python --version`.
Do not copy a lockfile from a different source revision. Moving to a committed
lockfile requires validating resolution for both Windows x64 development and
Linux documentation builds before CI can use `uv sync --locked`.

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
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uv run mypy -p winml.modelkit
uv run pytest tests/
```

### Testing

New code *must* be accompanied by unit tests. Code coverage should aim at maintaining over 80% coverage.

For a comprehensive local test inventory, run `tests/unit/build` separately:
the existing recursion exclusions hide that directory, and combining an ancestor
path with this explicit path does not restore its collection. Include the
skill tests as well. E2E tests are opt-in and require the corresponding models,
datasets, execution providers, and hardware; a default test run does not certify
every provider. See the [pytest guide](docs/pytest-best-practices.md) for markers.

```bash
uv run pytest tests/ skills/adding-model-support/tests/ skills/auto-optimize/tests/
uv run pytest tests/unit/build/
```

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
