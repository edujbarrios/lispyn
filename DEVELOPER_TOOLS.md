# Lispyn developer tools

The tools are designed for humans and AI agents, not for untrusted code execution.

| Command | Behavior |
| --- | --- |
| `lispyn --version` | Read the package's canonical version. |
| `lispyn schema [--macro NAME]` | JSON signatures and docstrings from installed macro sources. |
| `lispyn lint study.hy [--json]` | Check stock Hy reader syntax without expansion. |
| `lispyn explain study.hy [--json]` | Describe the top-level forms and line ranges, without expansion. |
| `lispyn inspect study.hy [--json]` | Compile trusted source into inspectable notebook cells, without running generated Python. |
| `lispyn export-python study.hy -o study.py` | Translate a complete trusted Hy script without executing the generated Python. Refuses overwrite. |

Lint is not semantic type checking or a security audit. It does not load custom readers from the source.
Inspection and export **can execute arbitrary Python during Hy macro expansion**. Only use trusted source with human approval; no sandbox is provided.
Python export uses whole-script Hy semantics, not independent notebook cell semantics, and may retain Hy, Lispyn and original dependencies.
Use existing `audit`, `capsule`, `verify-capsule`, and `sweep` commands for provenance and parameterized experiments.

## Native device and profiler macros

See the [macro catalog](supported_macros/README.md) for `with-device` and `with-profiler`.
Select accelerators explicitly where reproducibility requires it. PyTorch remains optional and must be installed separately.
Profiling activities are supplied by the caller; CPU profiling is a useful portable starting point.

Hy translation has a 120-second default subprocess timeout (configurable via the Python `compile_hy(..., timeout=...)` API). This bounds ordinary compilation waits, not macro side effects or child processes; it is not a sandbox.
