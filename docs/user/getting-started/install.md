# Installation & Setup

This guide covers setting up the development environment, installing Python dependencies from `pyproject.toml`, compiling the Fortran 2018 computational engine via CMake, and verifying the installation.

---

## Prerequisites

Before building PHATPSY 2.0, ensure your environment has the following tools installed:

| Tool | Minimum Version | Notes |
| :--- | :--- | :--- |
| **Fortran Compiler** | `gfortran` $\ge 9.0$ | Supports Fortran 2018 standard (OpenMP optional) |
| **C/C++ Compiler** | `gcc` or `clang` | Required for building Python C-API extensions |
| **CMake** | $\ge 3.18$ | Generates native build systems and targets |
| **Linear Algebra** | OpenBLAS / LAPACK | macOS: Apple Accelerate framework or Homebrew `openblas` |
| **Python** | $\ge 3.10$ | Tested against Python 3.10, 3.11, and 3.12 |

### macOS Installation (Homebrew)

```bash
brew install gcc cmake openblas python@3.12
```

### Ubuntu/Debian Installation

```bash
sudo apt-get update
sudo apt-get install -y gfortran gcc g++ cmake libopenblas-dev liblapack-dev python3 python3-venv python3-dev
```

---

## Step-by-Step Build

### 1. Set Up the Python Virtual Environment

Python dependencies and optional extras (`dev`, `api`, `notebooks`, `docs`) are defined in `pyproject.toml`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

!!! note "Apple Silicon (`arm64`) macOS & PySCF"
    If PyPI does not provide a prebuilt `pyscf` binary wheel for your macOS `arm64` Python version, install `pyscf` via `conda-forge` (or use `pip install --no-deps -e .` for Fortran/prolate-STO workflows that do not invoke `pyscf`).

### 2. Configure and Compile Native Fortran Targets (CMake)

Fortran 2018 compilation and `f2py` extension generation remain CMake-driven:

```bash
# Configure CMake against the active virtual environment
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python3"

# Compile all targets (core library, CLI, and _phatpsy_core Python extension)
cmake --build build -j4
```

Upon completion, `build/bin/phatpsy` and the compiled `_phatpsy_core` extension (e.g., `_phatpsy_core.cpython-312-darwin.so` or `*.so`) are copied to the repository root and importable by `phatpsy`.

### 3. Fast Verification Smoke Test (`< 2 min`)

Pin single-threaded BLAS/OpenMP and run a quick localized-VB and diabatic-crossing smoke check:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/pytest \
  tests/test_modelpot.py tests/test_lif_diabatic_crossing.py tests/test_n2_co_diatomics.py -v
```

---

## Canonical Full Build & Verification Script

PHATPSY 2.0 also provides an all-in-one build and verification script (`make_build_test.sh`) that pins single-threaded BLAS/OMP, compiles all CMake targets, runs an $\mathrm{N}_2$ CLI smoke test, and executes the full default `pytest` regression suite:

```bash
./make_build_test.sh
```

To parallelize `pytest` across 4 workers (matching CI):

```bash
./make_build_test.sh -n 4 --dist worksteal
```

---

## Running the CLI

With the virtual environment activated (after `pip install -e ".[dev]"`), invoke either the installed `phatpsy` console script or Python's module runner:

```bash
# Installed console entry point
phatpsy --help

# Equivalent module invocation
python -m phatpsy --help
```
