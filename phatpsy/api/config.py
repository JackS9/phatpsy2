"""Environment-variable configuration contract for the PHATPSY 2.0 REST API & worker.

All cloud, container, and BYO-cloud settings flow through ``APIConfig.from_env()``
so local CLI flags, Docker containers, Cloud Run Services, and Cloud Run Jobs
share a single documented configuration surface (ROADMAP:246).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple

VALID_AUTH_MODES = frozenset({"local", "iap", "api_key", "iap_or_api_key"})
VALID_STORAGE_BACKENDS = frozenset({"memory", "sqlite", "firestore"})
VALID_ARTIFACT_BACKENDS = frozenset({"memory", "local", "gcs"})
VALID_DISPATCHERS = frozenset({"in_process", "cloud_run_job"})


def _parse_int(env: Mapping[str, str], key: str, default: int, *, minimum: int = 0) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc
    if val < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {val}")
    return val


def _parse_csv(env: Mapping[str, str], key: str) -> Tuple[str, ...]:
    raw = env.get(key, "").strip()
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class APIConfig:
    """Typed runtime configuration resolved from environment variables."""

    # Network binding (honors Cloud Run standard PORT)
    host: str = "127.0.0.1"
    port: int = 8000

    # Local / scratch paths
    data_dir: Optional[Path] = None
    scratch_dir: Optional[Path] = None

    # Authentication (R2 A+C: local | iap | api_key | iap_or_api_key)
    auth_mode: str = "local"
    iap_audience: Optional[str] = None
    allowed_emails: Tuple[str, ...] = ()
    api_keys: Tuple[str, ...] = ()

    # Storage & dispatch (R1 A + R3 A)
    storage_backend: str = "sqlite"
    artifact_backend: str = "local"
    gcs_bucket: Optional[str] = None
    gcs_prefix: str = "phatpsy"
    firestore_collection: str = "phatpsy_jobs"
    dispatcher: str = "in_process"
    gcp_project: Optional[str] = None
    gcp_region: Optional[str] = None
    cloud_run_job_name: Optional[str] = None

    # Quotas & guardrails (R4 A)
    max_concurrent_jobs: int = 2
    max_job_wall_s: int = 43200
    daily_job_limit: int = 50
    max_deck_bytes: int = 512_000

    # Provenance (R6 A)
    venue: Optional[str] = None
    build_commit: Optional[str] = None
    container_digest: Optional[str] = None

    # Spectator-atom library (Stage 2 R4)
    spectator_library_dir: Optional[Path] = None
    spectator_firestore_collection: str = "phatpsy_spectator_library"
    spectator_gcs_prefix: str = "spectator_library"

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "APIConfig":
        """Construct and validate ``APIConfig`` from ``environ`` (defaults to ``os.environ``)."""
        env = os.environ if environ is None else environ

        # Cloud Run sets PORT (default 8080) and expects binding on 0.0.0.0.
        raw_port = env.get("PHATPSY_PORT", "").strip() or env.get("PORT", "").strip()
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError as exc:
                raise ValueError(f"PORT/PHATPSY_PORT must be an integer, got {raw_port!r}") from exc
            if not (1 <= port <= 65535):
                raise ValueError(f"PORT/PHATPSY_PORT must be in 1..65535, got {port}")
        else:
            port = 8000

        raw_host = env.get("PHATPSY_HOST", "").strip()
        if raw_host:
            host = raw_host
        elif env.get("PORT", "").strip():
            host = "0.0.0.0"
        else:
            host = "127.0.0.1"

        raw_data_dir = env.get("PHATPSY_DATA_DIR", "").strip()
        data_dir = Path(raw_data_dir).expanduser() if raw_data_dir else None

        raw_scratch = env.get("PHATPSY_SCRATCH_DIR", "").strip()
        scratch_dir = Path(raw_scratch).expanduser() if raw_scratch else None

        raw_spec_lib_dir = env.get("PHATPSY_SPECTATOR_LIBRARY_DIR", "").strip()
        spectator_library_dir = Path(raw_spec_lib_dir).expanduser() if raw_spec_lib_dir else None
        spectator_firestore_collection = (
            env.get("PHATPSY_SPECTATOR_FIRESTORE_COLLECTION", "phatpsy_spectator_library").strip()
            or "phatpsy_spectator_library"
        )
        spectator_gcs_prefix = (
            env.get("PHATPSY_SPECTATOR_GCS_PREFIX", "spectator_library").strip().strip("/")
            or "spectator_library"
        )

        auth_mode = env.get("PHATPSY_AUTH_MODE", "local").strip().lower() or "local"
        if auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"PHATPSY_AUTH_MODE must be one of {sorted(VALID_AUTH_MODES)}, got {auth_mode!r}"
            )

        storage_backend = env.get("PHATPSY_STORAGE_BACKEND", "sqlite").strip().lower() or "sqlite"
        if storage_backend not in VALID_STORAGE_BACKENDS:
            raise ValueError(
                f"PHATPSY_STORAGE_BACKEND must be one of {sorted(VALID_STORAGE_BACKENDS)}, "
                f"got {storage_backend!r}"
            )

        gcs_bucket = env.get("PHATPSY_GCS_BUCKET", "").strip() or None
        default_artifact = "gcs" if gcs_bucket else ("memory" if storage_backend == "memory" else "local")
        artifact_backend = env.get("PHATPSY_ARTIFACT_BACKEND", default_artifact).strip().lower() or default_artifact
        if artifact_backend not in VALID_ARTIFACT_BACKENDS:
            raise ValueError(
                f"PHATPSY_ARTIFACT_BACKEND must be one of {sorted(VALID_ARTIFACT_BACKENDS)}, "
                f"got {artifact_backend!r}"
            )

        dispatcher = env.get("PHATPSY_DISPATCHER", "in_process").strip().lower() or "in_process"
        if dispatcher not in VALID_DISPATCHERS:
            raise ValueError(
                f"PHATPSY_DISPATCHER must be one of {sorted(VALID_DISPATCHERS)}, got {dispatcher!r}"
            )

        return cls(
            host=host,
            port=port,
            data_dir=data_dir,
            scratch_dir=scratch_dir,
            auth_mode=auth_mode,
            iap_audience=env.get("PHATPSY_IAP_AUDIENCE", "").strip() or None,
            allowed_emails=_parse_csv(env, "PHATPSY_ALLOWED_EMAILS"),
            api_keys=_parse_csv(env, "PHATPSY_API_KEYS"),
            storage_backend=storage_backend,
            artifact_backend=artifact_backend,
            gcs_bucket=gcs_bucket,
            gcs_prefix=env.get("PHATPSY_GCS_PREFIX", "phatpsy").strip() or "phatpsy",
            firestore_collection=(
                env.get("PHATPSY_FIRESTORE_COLLECTION", "phatpsy_jobs").strip() or "phatpsy_jobs"
            ),
            dispatcher=dispatcher,
            gcp_project=env.get("PHATPSY_GCP_PROJECT", "").strip() or None,
            gcp_region=env.get("PHATPSY_GCP_REGION", "").strip() or None,
            cloud_run_job_name=env.get("PHATPSY_CLOUD_RUN_JOB_NAME", "").strip() or None,
            max_concurrent_jobs=_parse_int(env, "PHATPSY_MAX_CONCURRENT_JOBS", 2, minimum=1),
            max_job_wall_s=_parse_int(env, "PHATPSY_MAX_JOB_WALL_S", 43200, minimum=1),
            daily_job_limit=_parse_int(env, "PHATPSY_DAILY_JOB_LIMIT", 50, minimum=1),
            max_deck_bytes=_parse_int(env, "PHATPSY_MAX_DECK_BYTES", 512_000, minimum=1024),
            venue=env.get("PHATPSY_VENUE", "").strip() or None,
            build_commit=env.get("PHATPSY_BUILD_COMMIT", "").strip() or None,
            container_digest=env.get("PHATPSY_CONTAINER_DIGEST", "").strip() or None,
            spectator_library_dir=spectator_library_dir,
            spectator_firestore_collection=spectator_firestore_collection,
            spectator_gcs_prefix=spectator_gcs_prefix,
        )
