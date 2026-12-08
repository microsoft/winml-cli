---
applyTo: "examples/**/*.json,src/winml/modelkit/data/**/*.json,src/winml/modelkit/models/**/*.py,src/winml/modelkit/config/**/*.py"
---

# Model configuration review

- Check recipe fields against current schemas and CLI consumers. Distinguish
  model data from hardcoded model-specific behavior in generic source code.
- Trace EP/device, precision, shapes and calibration settings through build and
  cache paths; report mismatches with a concrete reproducer or source trace.
- Check catalog entries and shared defaults remain consistent with supported
  architectures. Do not claim hardware support from a config declaration alone.
- Treat examples and measured results as scoped evidence, not universal guarantees.
