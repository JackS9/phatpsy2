"""Unified execution-venue ("where-ran") provenance helpers for PHATPSY 2.0.

Provides a lightweight, zero-side-effect description of *where* a calculation or
API response was produced so results generated across mixed venues (local macOS
Accelerate vs. Linux OpenBLAS containers vs. GCP Cloud Run / Cloud Run Jobs)
carry auditable parity metadata (per AGENTS.md §4.6 and ROADMAP:246 R6 A).
"""

from __future__ import annotations

import functools
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_VENUES = frozenset(
    {
        "local",
        "container",
        "byo-container",
        "gcp-cloud-run-service",
        "gcp-cloud-run-job",
        "gcp-batch",
        "gcp-gce",
        "ci",
    }
)


@functools.lru_cache(maxsize=1)
def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_build_commit() -> str:
    """Return short build commit SHA.

    Checks ``PHATPSY_BUILD_COMMIT`` first (injected into container images at
    build time where ``.git`` is excluded), falling back to ``git rev-parse``.
    """
    env_commit = os.environ.get("PHATPSY_BUILD_COMMIT", "").strip()
    if env_commit:
        return env_commit
    return _git_short_head()


def detect_venue() -> str:
    """Infer execution venue from explicit ``PHATPSY_VENUE`` or runtime markers."""
    explicit = os.environ.get("PHATPSY_VENUE", "").strip().lower()
    if explicit:
        return explicit
    if os.environ.get("CLOUD_RUN_JOB"):
        return "gcp-cloud-run-job"
    if os.environ.get("K_SERVICE"):
        return "gcp-cloud-run-service"
    if os.environ.get("BATCH_JOB_UID"):
        return "gcp-batch"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return "ci"
    if Path("/.dockerenv").exists():
        return "container"
    return "local"


@functools.lru_cache(maxsize=1)
def detect_blas_backend() -> str:
    """Detect the active NumPy/SciPy BLAS backend (e.g. Accelerate, OpenBLAS)."""
    try:
        import numpy as np

        cfg_fn = getattr(np, "show_config", None)
        if callable(cfg_fn):
            try:
                cfg = cfg_fn(mode="dicts")
            except TypeError:
                cfg = None
            if isinstance(cfg, Mapping):
                deps = cfg.get("Build Dependencies", {})
                blas = deps.get("blas", {}) if isinstance(deps, Mapping) else {}
                name = blas.get("name")
                ver = blas.get("version")
                if name:
                    return f"{name} {ver}".strip() if ver and str(ver) != "unknown" else str(name)
    except Exception:
        pass
    if sys.platform == "darwin":
        return "accelerate"
    return "unknown"


def current_threads_env() -> Dict[str, str]:
    """Snapshot BLAS/OpenMP thread environment variables."""
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
        "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
    }


def current_peak_rss_mb() -> Optional[float]:
    """Return process peak resident set size in MiB (POSIX ``ru_maxrss``)."""
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss = float(usage.ru_maxrss)
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        if sys.platform == "darwin":
            return round(rss / (1024.0 * 1024.0), 2)
        return round(rss / 1024.0, 2)
    except Exception:
        return None


def _machine_profile() -> Dict[str, Any]:
    profile: Dict[str, Any] = {
        "cpu_count": os.cpu_count(),
    }
    region = os.environ.get("PHATPSY_GCP_REGION", "").strip()
    if region:
        profile["gcp_region"] = region
    k_rev = os.environ.get("K_REVISION", "").strip()
    if k_rev:
        profile["cloud_run_revision"] = k_rev
    job_name = os.environ.get("CLOUD_RUN_JOB", "").strip()
    if job_name:
        profile["cloud_run_job"] = job_name
    return profile


def build_where_ran(
    *,
    venue: Optional[str] = None,
    eri_storage: Optional[str] = None,
    wall_time_s: Optional[float] = None,
    include_peak_rss: bool = False,
) -> Dict[str, Any]:
    """Build the standardized ``where_ran`` execution-provenance dictionary."""
    where: Dict[str, Any] = {
        "venue": (venue or detect_venue()),
        "platform": platform.platform(),
        "arch": platform.machine() or "unknown",
        "python_version": sys.version.split()[0],
        "blas_backend": detect_blas_backend(),
        "threads_env": current_threads_env(),
        "build_commit": get_build_commit(),
        "machine_profile": _machine_profile(),
    }
    digest = os.environ.get("PHATPSY_CONTAINER_DIGEST", "").strip()
    if digest:
        where["container_digest"] = digest
    if eri_storage is not None:
        where["eri_storage"] = str(eri_storage)
    if wall_time_s is not None:
        where["wall_time_s"] = round(float(wall_time_s), 4)
    if include_peak_rss:
        rss = current_peak_rss_mb()
        if rss is not None:
            where["peak_rss_mb"] = rss
    return where


def validate_where_ran(where_ran: Any, *, prefix: str = "provenance.where_ran") -> List[str]:
    """Validate an optional ``where_ran`` provenance block (returns list of errors)."""
    errors: List[str] = []
    if not isinstance(where_ran, Mapping):
        return [f"{prefix}: must be an object/dict, got {type(where_ran).__name__}"]

    for req_str in ("venue", "platform", "arch", "blas_backend", "build_commit"):
        val = where_ran.get(req_str)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{prefix}.{req_str}: must be a non-empty string, got {val!r}")

    threads = where_ran.get("threads_env")
    if threads is not None and not isinstance(threads, Mapping):
        errors.append(f"{prefix}.threads_env: must be an object/dict")

    rss = where_ran.get("peak_rss_mb")
    if rss is not None and (isinstance(rss, bool) or not isinstance(rss, (int, float)) or rss < 0):
        errors.append(f"{prefix}.peak_rss_mb: must be a non-negative number, got {rss!r}")

    wt = where_ran.get("wall_time_s")
    if wt is not None and (isinstance(wt, bool) or not isinstance(wt, (int, float)) or wt < 0):
        errors.append(f"{prefix}.wall_time_s: must be a non-negative number, got {wt!r}")

    return errors
