# syntax=docker/dockerfile:1

# ------------------------------------------------------------------------------
# Stage 1: Builder — compile Fortran 2018 core, CLI executables, and f2py module
# ------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OMP_STACKSIZE=1G \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gfortran \
        cmake \
        build-essential \
        libopenblas-dev \
        liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

# Create isolated virtualenv for consistent f2py / runtime NumPy ABI
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Build-time dependencies (meson/ninja/setuptools required by numpy f2py)
RUN pip install --upgrade pip \
    && pip install \
        "numpy>=1.26,<3" \
        "scipy>=1.11,<2" \
        "matplotlib>=3.7,<4" \
        "pyyaml>=6.0,<7" \
        "meson>=1.3,<2" \
        "ninja>=1.11,<2" \
        "setuptools>=61.0" \
        "pyscf==2.15.1" \
        "ase>=3.22,<4" \
        "fastapi>=0.110,<1" \
        "uvicorn>=0.27,<1" \
        "httpx>=0.27,<1" \
        "google-auth>=2.29,<3" \
        "PyJWT[crypto]>=2.8,<3" \
        "requests>=2.31,<3" \
        "google-cloud-firestore>=2.16,<3" \
        "google-cloud-storage>=2.16,<3" \
        "google-cloud-run>=0.10,<1"

WORKDIR /app
COPY . /app

# Replicate the canonical CMake Release (-j1) build from make_build_test.sh
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/opt/venv/bin/python3 \
    && cmake --build build -j1

# Strip build-only Python packages from the venv before copying into runtime
RUN pip uninstall -y meson ninja || true

# ------------------------------------------------------------------------------
# Stage 2: Runtime — minimal non-root image with runtime BLAS/LAPACK only
# ------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ARG PHATPSY_BUILD_COMMIT=unknown
ARG PHATPSY_CONTAINER_DIGEST=""

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app" \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OMP_STACKSIZE=1G \
    MPLBACKEND=Agg \
    PORT=8080 \
    PHATPSY_DATA_DIR="/var/lib/phatpsy" \
    PHATPSY_VENUE="container" \
    PHATPSY_BUILD_COMMIT="${PHATPSY_BUILD_COMMIT}" \
    PHATPSY_CONTAINER_DIGEST="${PHATPSY_CONTAINER_DIGEST}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libopenblas0 \
        liblapack3 \
        libgfortran5 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 phatpsy \
    && useradd --uid 10001 --gid 10001 --home-dir /var/lib/phatpsy --shell /usr/sbin/nologin phatpsy \
    && mkdir -p /app /var/lib/phatpsy /tmp/phatpsy-scratch \
    && chown -R phatpsy:phatpsy /app /var/lib/phatpsy /tmp/phatpsy-scratch

WORKDIR /app

COPY --from=builder --chown=phatpsy:phatpsy /opt/venv /opt/venv
COPY --from=builder --chown=phatpsy:phatpsy /app/phatpsy /app/phatpsy
COPY --from=builder --chown=phatpsy:phatpsy /app/_phatpsy_core*.so /app/
COPY --from=builder --chown=phatpsy:phatpsy /app/_phatpsy_core.pyi /app/_phatpsy_core.pyi
COPY --from=builder --chown=phatpsy:phatpsy /app/build/bin /app/build/bin
COPY --from=builder --chown=phatpsy:phatpsy /app/examples /app/examples
COPY --from=builder --chown=phatpsy:phatpsy /app/data /app/data
COPY --from=builder --chown=phatpsy:phatpsy /app/docs/assets /app/docs/assets

# Provide `phatpsy` CLI wrapper on PATH
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python3 -m phatpsy "$@"\n' > /usr/local/bin/phatpsy \
    && chmod +x /usr/local/bin/phatpsy

USER phatpsy

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python3 -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/healthz', timeout=3)" || exit 1

ENTRYPOINT ["phatpsy"]
CMD ["--help"]
