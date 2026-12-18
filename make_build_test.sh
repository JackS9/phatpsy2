#!/bin/bash
set -e

# Increase stack size limit for quantum chemical array evaluations
ulimit -s $(ulimit -H -s 2>/dev/null || echo 65536) 2>/dev/null || ulimit -s unlimited 2>/dev/null || true

# Prevent multi-threaded BLAS/LAPACK runtime stack overflow in OpenBLAS / OMP
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OMP_STACKSIZE=1G
export MPLBACKEND=Agg

# 1. Configure and build legacy baseline, modern CLI, and Python f2py extension
#    (skip when PHATPSY_SKIP_BUILD=1 after verified CI artifact cache restore, B1)
if [ "${PHATPSY_SKIP_BUILD:-0}" = "1" ]; then
    echo "PHATPSY_SKIP_BUILD=1: verifying cached Fortran binaries and extension..."
    if [ ! -x "build/bin/phatpsy" ] || [ ! -x "build/bin/phatpsy_legacy" ] || ! ls _phatpsy_core*.so >/dev/null 2>&1; then
        echo "ERROR: PHATPSY_SKIP_BUILD=1 set but required build artifacts are missing." >&2
        exit 1
    fi
else
    PY_EXE=""
    if [ -f ".venv/bin/python3" ]; then
        PY_EXE="-DPython3_EXECUTABLE=$(pwd)/.venv/bin/python3"
    fi
    cmake -B build -DCMAKE_BUILD_TYPE=Release $PY_EXE
    BUILD_JOBS="${PHATPSY_BUILD_JOBS:-1}"
    cmake --build build -j"${BUILD_JOBS}"
fi

if [ "${PHATPSY_BUILD_ONLY:-0}" = "1" ]; then
    echo "PHATPSY_BUILD_ONLY=1: skipping smoke test and pytest."
    exit 0
fi

# 2. Run modern Python driver smoke test on N2 YAML
mkdir -p data
if [ -f ".venv/bin/python3" ]; then
    PYTHONPATH=. .venv/bin/python3 -m phatpsy examples/n2.yaml -o data/n2_python_driver.json
else
    PYTHONPATH=. python3 -m phatpsy examples/n2.yaml -o data/n2_python_driver.json
fi

# 3. Run the automated pytest regression suite
if [ -f ".venv/bin/pytest" ]; then
    PYTHONPATH=. .venv/bin/pytest tests/ -v -s --tb=short "$@"
else
    PYTHONPATH=. pytest tests/ -v -s --tb=short "$@"
fi