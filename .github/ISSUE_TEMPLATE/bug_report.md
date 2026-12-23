---
name: Bug report
about: Report a numerical defect, crash, build failure, or documentation error
title: "[Bug]: "
labels: bug
assignees: ""
---

## Summary
A clear, concise description of the bug.

## Minimal Reproducer
Provide a minimal YAML `CalculationDeck` or Python snippet that reproduces the issue:

```python
from phatpsy import CalculationDeck, LocalizedVBDriver

# Minimal reproducer here
```

## Expected Behavior
What you expected to happen (including expected physical or numerical invariants, if applicable).

## Actual Behavior / Output
Paste the full traceback, error message, or numerical output.

## Environment
- **OS & architecture:** (e.g., macOS 15 x86_64 / arm64, Ubuntu 24.04 x86_64)
- **Python version:** (e.g., 3.12.x)
- **Fortran compiler:** (`gfortran --version`)
- **BLAS/LAPACK backend:** (e.g., Apple Accelerate, OpenBLAS)
- **PHATPSY commit / version:** (`python -c "import phatpsy; print(phatpsy.__version__)"` and `git rev-parse --short HEAD`)
- **Thread settings:** (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`)
