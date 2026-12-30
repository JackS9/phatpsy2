"""PR 1 tests: container hardening, env contract, /healthz, and where_ran provenance."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api.app import create_app
from phatpsy.api.auth import Principal
from phatpsy.api.config import APIConfig
from phatpsy.api.responses import APIError, build_provenance, get_build_commit
from phatpsy.provenance import build_where_ran, detect_venue, validate_where_ran
from phatpsy.showcase_dataset import validate_showcase_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


class _AlwaysRejectAuthProvider:
    def authenticate(self, request: Request) -> Principal:
        raise APIError(status_code=401, code="UNAUTHORIZED", message="Authentication required.")


# ---------------------------------------------------------------------------
# 1. APIConfig env-var contract
# ---------------------------------------------------------------------------


def test_api_config_defaults_local() -> None:
    cfg = APIConfig.from_env({})
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8000
    assert cfg.auth_mode == "local"
    assert cfg.storage_backend == "sqlite"
    assert cfg.artifact_backend == "local"
    assert cfg.dispatcher == "in_process"
    assert cfg.max_concurrent_jobs == 2


def test_api_config_cloud_run_port_defaults_to_all_interfaces() -> None:
    cfg = APIConfig.from_env({"PORT": "8080"})
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8080


def test_api_config_explicit_env_overrides() -> None:
    cfg = APIConfig.from_env(
        {
            "PHATPSY_HOST": "0.0.0.0",
            "PHATPSY_PORT": "9090",
            "PHATPSY_DATA_DIR": "/var/lib/phatpsy",
            "PHATPSY_SCRATCH_DIR": "/tmp/phatpsy-scratch",
            "PHATPSY_AUTH_MODE": "iap_or_api_key",
            "PHATPSY_IAP_AUDIENCE": "/projects/123/global/backendServices/456",
            "PHATPSY_ALLOWED_EMAILS": "jack@example.com, collab@example.com",
            "PHATPSY_API_KEYS": "k1:secret1, k2:secret2",
            "PHATPSY_STORAGE_BACKEND": "firestore",
            "PHATPSY_GCS_BUCKET": "phatpsy-jobs-bucket",
            "PHATPSY_DISPATCHER": "cloud_run_job",
            "PHATPSY_GCP_PROJECT": "phatpsy-prod",
            "PHATPSY_GCP_REGION": "us-central1",
            "PHATPSY_CLOUD_RUN_JOB_NAME": "phatpsy-worker",
            "PHATPSY_MAX_CONCURRENT_JOBS": "4",
            "PHATPSY_MAX_JOB_WALL_S": "7200",
            "PHATPSY_DAILY_JOB_LIMIT": "20",
            "PHATPSY_VENUE": "gcp-cloud-run-service",
            "PHATPSY_BUILD_COMMIT": "abc1234",
            "PHATPSY_CONTAINER_DIGEST": "sha256:deadbeef",
        }
    )
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9090
    assert cfg.data_dir == Path("/var/lib/phatpsy")
    assert cfg.scratch_dir == Path("/tmp/phatpsy-scratch")
    assert cfg.auth_mode == "iap_or_api_key"
    assert cfg.allowed_emails == ("jack@example.com", "collab@example.com")
    assert cfg.api_keys == ("k1:secret1", "k2:secret2")
    assert cfg.storage_backend == "firestore"
    assert cfg.artifact_backend == "gcs"
    assert cfg.gcs_bucket == "phatpsy-jobs-bucket"
    assert cfg.dispatcher == "cloud_run_job"
    assert cfg.max_concurrent_jobs == 4
    assert cfg.max_job_wall_s == 7200
    assert cfg.daily_job_limit == 20
    assert cfg.venue == "gcp-cloud-run-service"
    assert cfg.build_commit == "abc1234"
    assert cfg.container_digest == "sha256:deadbeef"


def test_api_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="PHATPSY_AUTH_MODE"):
        APIConfig.from_env({"PHATPSY_AUTH_MODE": "bogus"})
    with pytest.raises(ValueError, match="PHATPSY_STORAGE_BACKEND"):
        APIConfig.from_env({"PHATPSY_STORAGE_BACKEND": "redis"})
    with pytest.raises(ValueError, match="PORT"):
        APIConfig.from_env({"PORT": "99999"})
    with pytest.raises(ValueError, match="PHATPSY_MAX_CONCURRENT_JOBS"):
        APIConfig.from_env({"PHATPSY_MAX_CONCURRENT_JOBS": "0"})


# ---------------------------------------------------------------------------
# 2. Unauthenticated /healthz probe & OpenAPI preservation
# ---------------------------------------------------------------------------


def test_healthz_is_unauthenticated_and_excluded_from_openapi() -> None:
    app = create_app(auth_provider=_AlwaysRejectAuthProvider())
    client = TestClient(app)

    # /api/v1/health stays authenticated
    r_v1 = client.get("/api/v1/health")
    assert r_v1.status_code == 401

    # /healthz succeeds without credentials
    r_hz = client.get("/healthz")
    assert r_hz.status_code == 200
    body = r_hz.json()
    assert body["status"] in ("ok", "degraded")
    assert isinstance(body["fortran_core_available"], bool)
    assert isinstance(body["build_commit"], str) and len(body["build_commit"]) > 0
    assert isinstance(body["venue"], str) and len(body["venue"]) > 0

    # /healthz is excluded from OpenAPI schema (preserves exact 25 /api/v1 routes)
    schema = client.get("/openapi.json").json()
    assert "/healthz" not in schema["paths"]


# ---------------------------------------------------------------------------
# 3. build_commit env override & where_ran provenance (API + ShowcaseDataset)
# ---------------------------------------------------------------------------


def test_build_commit_and_where_ran_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHATPSY_BUILD_COMMIT", "f00ba77")
    monkeypatch.setenv("PHATPSY_VENUE", "gcp-cloud-run-job")
    monkeypatch.setenv("PHATPSY_CONTAINER_DIGEST", "sha256:0123456789abcdef")
    monkeypatch.setenv("PHATPSY_GCP_REGION", "us-central1")

    assert get_build_commit() == "f00ba77"
    assert detect_venue() == "gcp-cloud-run-job"

    prov = build_provenance(method="localized_vb", basis="DZP", eri_storage="memmap", include_peak_rss=True)
    assert prov["build_commit"] == "f00ba77"
    wr = prov["where_ran"]
    assert wr["venue"] == "gcp-cloud-run-job"
    assert wr["build_commit"] == "f00ba77"
    assert wr["container_digest"] == "sha256:0123456789abcdef"
    assert wr["eri_storage"] == "memmap"
    assert wr["machine_profile"]["gcp_region"] == "us-central1"
    assert isinstance(wr["blas_backend"], str) and len(wr["blas_backend"]) > 0
    assert "OPENBLAS_NUM_THREADS" in wr["threads_env"]
    assert isinstance(wr["peak_rss_mb"], float) and wr["peak_rss_mb"] >= 0.0
    assert validate_where_ran(wr) == []


def test_showcase_dataset_accepts_optional_where_ran_and_validates() -> None:
    sample_path = REPO_ROOT / "data" / "showcase" / "n2_showcase.json"
    data = json.loads(sample_path.read_text(encoding="utf-8"))

    # Existing committed dataset without where_ran stays valid (backward compatible)
    assert validate_showcase_dataset(data) == []

    # Adding a valid where_ran block passes validation
    data["provenance"]["where_ran"] = build_where_ran(venue="gcp-cloud-run-job", eri_storage="memmap")
    assert validate_showcase_dataset(data) == []

    # Malformed where_ran is rejected
    data["provenance"]["where_ran"] = {"venue": "", "peak_rss_mb": -5}
    errs = validate_showcase_dataset(data)
    assert any("provenance.where_ran.venue" in e for e in errs)
    assert any("provenance.where_ran.peak_rss_mb" in e for e in errs)


# ---------------------------------------------------------------------------
# 4. Dockerfile hardening invariants
# ---------------------------------------------------------------------------


def test_dockerfile_hardening_invariants() -> None:
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG PHATPSY_BUILD_COMMIT=unknown" in text
    assert 'PHATPSY_BUILD_COMMIT="${PHATPSY_BUILD_COMMIT}"' in text
    assert "USER phatpsy" in text
    assert "EXPOSE 8080" in text
    assert "HEALTHCHECK" in text and "/healthz" in text
    for pkg in ("google-auth", "PyJWT", "google-cloud-firestore", "google-cloud-storage", "google-cloud-run"):
        assert pkg in text, f"Missing GCP runtime package {pkg!r} in Dockerfile"
    # Runtime stage must not copy tests/ or tools/
    runtime_section = text.split("AS runtime", 1)[1]
    assert "/app/tests" not in runtime_section
    assert "/app/tools" not in runtime_section
    assert "/app/docs/assets" in runtime_section


# ---------------------------------------------------------------------------
# 5. CI workflow invariants (container.yml & macos-smoke.yml)
# ---------------------------------------------------------------------------


def test_container_workflow_uses_lowercase_ghcr_tags_and_no_masking() -> None:
    path = REPO_ROOT / ".github" / "workflows" / "container.yml"
    raw = path.read_text(encoding="utf-8")
    assert "continue-on-error" not in raw

    wf = yaml.safe_load(raw)
    job = wf["jobs"]["build-and-smoke"]
    assert "continue-on-error" not in job
    steps = job["steps"]
    for step in steps:
        assert "continue-on-error" not in step

    meta_step = next(s for s in steps if s.get("id") == "meta")
    assert "GITHUB_REPOSITORY" in meta_step["run"]
    assert "tr '[:upper:]' '[:lower:]'" in meta_step["run"]
    assert "image_repo=" in meta_step["run"]
    assert "GITHUB_OUTPUT" in meta_step["run"]

    smoke_step = next(s for s in steps if s["name"].startswith("Smoke test"))
    assert 'docker tag phatpsy2:ci-smoke "ghcr.io/${IMAGE_REPO}:latest"' in smoke_step["run"]
    assert 'docker tag phatpsy2:ci-smoke "ghcr.io/${IMAGE_REPO}:sha-${SHORT_SHA}"' in smoke_step["run"]

    push_step = next(s for s in steps if s["name"] == "Push verified image to GHCR (master push only)")
    tags_raw = push_step["with"]["tags"]
    assert "github.repository_owner" not in tags_raw
    assert "github.repository" not in tags_raw
    assert "ghcr.io/${{ steps.meta.outputs.image_repo }}:latest" in tags_raw
    assert "ghcr.io/${{ steps.meta.outputs.image_repo }}:sha-${{ steps.meta.outputs.short_sha }}" in tags_raw

    tag_pattern = re.compile(r"^ghcr\.io/[a-z0-9._-]+/[a-z0-9._-]+:[a-z0-9._-]+$")
    for line in tags_raw.splitlines():
        line = line.strip()
        if not line:
            continue
        rendered = (
            line.replace("${{ steps.meta.outputs.image_repo }}", "jacks9/phatpsy2")
            .replace("${{ steps.meta.outputs.short_sha }}", "70ddafe")
        )
        assert tag_pattern.match(rendered), f"Invalid GHCR tag: {rendered!r}"


def test_macos_smoke_workflow_is_master_push_and_dispatch_only() -> None:
    path = REPO_ROOT / ".github" / "workflows" / "macos-smoke.yml"
    wf = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    assert isinstance(triggers, dict)
    assert "pull_request" not in triggers
    assert triggers["push"]["branches"] == ["master"]
    assert len(triggers["push"]["paths"]) > 0
    assert "workflow_dispatch" in triggers
