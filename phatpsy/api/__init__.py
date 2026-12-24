"""PHATPSY 2.0 REST API package (application factory, auth, storage, worker, and /api/v1 endpoints)."""

from phatpsy.api.app import API_VERSION, ENGINE_VERSION, create_app, run_server
from phatpsy.api.artifacts import (
    ArtifactStore,
    GCSArtifactStore,
    InMemoryArtifactStore,
    LocalArtifactStore,
    build_artifact_store,
)
from phatpsy.api.auth import (
    APIKeyAuthProvider,
    AuthProvider,
    CompositeAuthProvider,
    IAPAuthProvider,
    LocalAllowAllAuthProvider,
    Principal,
    build_auth_provider,
    require_principal,
)
from phatpsy.api.config import APIConfig
from phatpsy.api.jobs import (
    CancellationToken,
    CloudRunJobDispatcher,
    JobCancelledError,
    JobDispatcher,
    JobManager,
    SubprocessJobDispatcher,
)
from phatpsy.api.storage import (
    FirestoreJobStore,
    InMemoryJobStore,
    JobRecord,
    JobStore,
    SQLiteJobStore,
    build_job_store,
)
from phatpsy.api.worker import run_worker, run_worker_from_env

__all__ = [
    "API_VERSION",
    "ENGINE_VERSION",
    "APIConfig",
    "APIKeyAuthProvider",
    "ArtifactStore",
    "AuthProvider",
    "CancellationToken",
    "CloudRunJobDispatcher",
    "CompositeAuthProvider",
    "FirestoreJobStore",
    "GCSArtifactStore",
    "IAPAuthProvider",
    "InMemoryArtifactStore",
    "InMemoryJobStore",
    "JobCancelledError",
    "JobDispatcher",
    "JobManager",
    "JobRecord",
    "JobStore",
    "LocalAllowAllAuthProvider",
    "LocalArtifactStore",
    "Principal",
    "SQLiteJobStore",
    "SubprocessJobDispatcher",
    "build_artifact_store",
    "build_auth_provider",
    "build_job_store",
    "create_app",
    "require_principal",
    "run_server",
    "run_worker",
    "run_worker_from_env",
]
