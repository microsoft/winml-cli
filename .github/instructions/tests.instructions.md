---
applyTo: "tests/**/*.py,skills/**/tests/**/*.py,_envs/arm64/tests/**/*.py"
---

# Test evidence review

Follow tests/AGENTS.md; use generated expectations and repository-native pytest.
- A regression test must fail for the original defect, not merely mirror the fix.
- Isolate inherited output destinations, credentials and environment state.
  Synthetic diagnostics must never write to the real GITHUB_STEP_SUMMARY.
- Prefer controlled clocks for timeout decisions; retain separate process
  integration coverage. Do not hide flaky timing by weakening the assertion.
- Distinguish successful collection, skipped hardware tests and actual execution.
- Inspect whether mocks bypass the code or provider behavior being claimed.
- Preserve test discovery: tests/unit/build needs explicit collection; new scopes
  must be reachable from the CI matrix. Avoid duplicate lint/style findings.
