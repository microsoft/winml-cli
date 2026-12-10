---
applyTo: "src/**/*.py,_envs/arm64/**/*.py,scripts/**/*.py"
---

# Python behavior review

Follow the canonical import and validation rules in AGENTS.md.
- Check supported interpreter syntax: shared modelkit sources run on ARM64 Python
  3.13 as well as x64 Python 3.14; the external SDK compiler has its own target.
  Verify current pyproject targets rather than assuming the reviewer runtime.
- Trace explicit EP, device, precision and compiler options to their consumers.
  Flag silent fallback only when a concrete input takes the wrong path.
- Check graph rewrites preserve public I/O and numerical semantics. A matching
  output alone does not prove the requested provider or optimization executed.
- Inspect cache identity, ownership, cleanup and atomic publication when changed.
- Check sibling call sites for the same defect and combine related findings.
- Do not infer driver or hardware failures without a supported execution path.
