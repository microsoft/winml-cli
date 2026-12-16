# Documentation changes

Run commands from the checkout root. Check `mkdocs.yml` for navigation and
excluded paths; an excluded file is not a published page. Link to Markdown
sources relative to the page, then run `uv run --no-sync mkdocs build --strict`.
Review navigation placement as well as the build exit status. Do not deploy.

For command changes, compare the Click definition and `winml <command> --help`
against `commands/overview.md` and the relevant option table. Run
`uv run --no-sync python -m pytest tests/cli/test_help_cli.py --no-cov -q`.
These checks do not prove that examples run or that option defaults match.

For `reference/` contracts, check the producer, consumer and versioned schema
together. Separate user-facing package APIs from repository-only tooling. When
checking an installed package, import outside the checkout and verify the module
location. State any untested model, provider or hardware prerequisites.