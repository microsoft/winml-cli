# API reference

Use the command line to run a pipeline in a separate process, or the Python API
to keep a model in memory between calls. The recovery artifacts below belong to
repository automation, not the installed `winml` command.

## Command line

Start with `winml --help` to list commands supported by the installed version.
Use `winml build --help` before selecting build options. Check the process exit
status before consuming any output files; console formatting is not a data API.
See the [command map](commands/overview.md) and [build options](commands/build.md).

## Python

Import the public model class from `winml.modelkit`. To check the installed API
without downloading a model or selecting hardware:

```python
from inspect import signature

from winml.modelkit import WinMLAutoModel

print(signature(WinMLAutoModel.from_pretrained))
```

See the [Python API](reference/python-api.md) for loading and inference examples.

## Repository automation

For CI triage, read the [versioned recovery receipt](reference/ci-recovery-v1.md)
alongside the test group's JUnit results. A zero final exit code alone does not
tell you whether recovery occurred. Compare `remediated` and the attempt list;
use [CI triage](ci-triage.md) when the two disagree.