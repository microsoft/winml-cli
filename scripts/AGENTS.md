# Script changes

For `ci/`, inspect the workflow invocation before choosing an interpreter or
adding imports. The maintenance and advisory jobs run system Python, not the
project environment. Keep their entry points standard-library only. Do not use
Python 3.14-only exception syntax in scripts launched by system Python.

Run the matching `tests/unit/utils/test_ci_*.py` module from the repository
root using `uv run --no-sync python -m pytest <module> --no-cov -q`. Pair runner
changes with maintenance tests when the receipt shape changes. Keep fixtures
out of the real job summary and isolate all writes under pytest temporary paths.

For upstream artifacts, compare run, attempt, group, checkout and event identity.
Do not execute recorded commands. Check the mismatched and missing artifact
cases as well as success. Preserve the original nonzero status when recovery
is exhausted. Report controlled exercises separately from ordinary matrix runs.

Changes to cleanup must cover a dry run, stale data and preservation of live
output. Never run apply-mode cleanup against a developer's working directory.