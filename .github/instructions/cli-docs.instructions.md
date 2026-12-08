---
applyTo: "src/winml/modelkit/commands/**/*.py,docs/**/*.md,skills/**/*.md,README.md,CONTRIBUTING.md"
---

# CLI contract and documentation review

- For changed flags, defaults, output schemas or exit behavior, trace affected
  user documentation, recipes and skills. Report only an actionable behavioral
  mismatch; do not demand unrelated prose or editorial improvements.
- Verify examples use the correct x64 or ARM project, interpreter and package
  source. Documented commands must not silently rewrite a committed lockfile.
- Separate configured capability, observed execution and unverified assumptions.
- A failure or unavailable provider must not be presented as success.
