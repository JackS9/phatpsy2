# Contributing to PHATPSY 2.0

Thank you for your interest in contributing to **PHATPSY 2.0**! All participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Ways to Engage

- **Questions, science discussions, and usage help:** Start a thread in [GitHub Discussions](https://github.com/JackS9/phatpsy2/discussions) *(enabled by the repository maintainer in GitHub Settings; if unavailable, open a GitHub Issue labeled `question`)*.
- **Bug reports:** Open a [Bug Report](https://github.com/JackS9/phatpsy2/issues/new?template=bug_report.md) with your OS, compiler/Python versions, minimal YAML deck or Python snippet, and full traceback or numerical output.
- **Feature requests & scientific proposals:** Open a [Feature Request](https://github.com/JackS9/phatpsy2/issues/new?template=feature_request.md) describing the scientific or workflow motivation and proposed API/YAML design.
- **Code & documentation pull requests:** Fork the repository, create a focused topic branch off `master`, verify your changes locally, and open a pull request using the PR template.

---

## Development Setup

PHATPSY 2.0 combines a **Fortran 2018 / LAPACK** computational core (built with CMake and exposed via `f2py`) with a typed **Python 3.10+** package (`pyproject.toml`).

```bash
# 1. Clone and create a virtual environment
git clone https://github.com/JackS9/phatpsy2.git
cd phatpsy2
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,docs]"

# 2. Build Fortran core + Python extension and run the canonical verification loop
./make_build_test.sh
```

For quick iteration on Python-only changes after `_phatpsy_core` is built:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/pytest tests/ -v
```

For documentation changes, run the docs lint, tutorial sync, executable docs tests, and strict MkDocs build:

```bash
.venv/bin/python tools/lint_docs.py
.venv/bin/python tools/check_tutorial_sync.py --verbose
PYTHONPATH=. .venv/bin/pytest tests/test_docs_examples.py tests/test_jupyterlite_tutorial.py tests/test_tutorial_sync.py -v
.venv/bin/mkdocs build --strict
```

---

## Scientific & Engineering Standards

- **Atomic units** (Hartrees, Bohrs) throughout the codebase.
- **No silent approximations:** Document any mathematical approximation, convergence threshold, or fitting formula with its scientific rationale.
- **Oracle-based, non-circular validation:** Validate numerical results against independent oracles (PySCF CASCI/CASSCF, exact integrals, finite-difference gradients, or sourced experimental benchmarks) rather than hardcoded outputs.
- **Cross-BLAS determinism:** Pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` locally and avoid exact floating-point equality (`==`) across macOS Accelerate and Linux OpenBLAS.
- **Keep docs in sync:** Update relevant manual pages whenever changing CLI flags, YAML keys, or public Python APIs.

For the full internal workflow, tolerance conventions, CI architecture, and tutorial-sync rules, see [docs/development/contributing.md](docs/development/contributing.md).
