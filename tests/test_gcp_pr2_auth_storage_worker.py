"""PR 2 tests: IAP/API-key auth, owner_subject isolation, quotas, GCS/Firestore interfaces, worker, and real cancellation.

All tests run strictly locally with zero GCP resources, network calls, or spend.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

from phatpsy.api.app import create_app
from phatpsy.api.artifacts import (
    GCSArtifactStore,
    InMemoryArtifactStore,
    LocalArtifactStore,
    build_artifact_store,
)
from phatpsy.api.auth import (
    IAP_ISSUER,
    IAP_JWT_HEADER,
    APIKeyAuthProvider,
    CompositeAuthProvider,
    IAPAuthProvider,
    build_auth_provider,
)
from phatpsy.api.config import APIConfig
from phatpsy.api.jobs import (
    CloudRunJobDispatcher,
    JobCancelledError,
    JobManager,
    SubprocessJobDispatcher,
    build_job_dispatcher,
)
from phatpsy.api.storage import (
    FirestoreJobStore,
    InMemoryJobStore,
    JobRecord,
    SQLiteJobStore,
    build_job_store,
)
from phatpsy.api.worker import run_worker
from phatpsy.builder import build_diatomic
from phatpsy.schema import ControlConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _h2_sz_vb_yaml() -> str:
    ctrl = ControlConfig.localized_vb(basis="SZ")
    deck = build_diatomic(
        "H",
        "H",
        1.401,
        basis="SZ",
        control=ctrl,
        spin_unrestricted=False,
        net_spin=0,
        units="bohr",
        title="H2 SZ PR2 Test",
    )
    return deck.to_yaml()


# ---------------------------------------------------------------------------
# In-memory fakes for GCS, Firestore, and Cloud Run Jobs (zero network/spend)
# ---------------------------------------------------------------------------


class _FakeGCSBlob:
    def __init__(self, store: Dict[str, bytes], name: str) -> None:
        self._store = store
        self.name = name
        self.content_type: Optional[str] = None

    def upload_from_string(self, data: bytes, content_type: str = "application/octet-stream") -> None:
        self._store[self.name] = bytes(data)
        self.content_type = content_type

    def exists(self) -> bool:
        return self.name in self._store

    def download_as_bytes(self) -> bytes:
        if self.name not in self._store:
            raise KeyError(self.name)
        return self._store[self.name]

    def delete(self) -> None:
        self._store.pop(self.name, None)


class _FakeGCSBucket:
    def __init__(self, name: str) -> None:
        self.name = name
        self.blobs: Dict[str, bytes] = {}

    def blob(self, blob_name: str) -> _FakeGCSBlob:
        return _FakeGCSBlob(self.blobs, blob_name)


class _FakeGCSClient:
    def __init__(self) -> None:
        self.buckets: Dict[str, _FakeGCSBucket] = {}

    def bucket(self, name: str) -> _FakeGCSBucket:
        return self.buckets.setdefault(name, _FakeGCSBucket(name))


class _FakeFirestoreSnapshot:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return dict(self._data) if self._data is not None else None


class _FakeFirestoreDocRef:
    def __init__(self, docs: Dict[str, Dict[str, Any]], doc_id: str) -> None:
        self._docs = docs
        self.id = doc_id

    def create(self, data: Dict[str, Any]) -> None:
        if self.id in self._docs:
            raise RuntimeError(f"Document {self.id} already exists")
        self._docs[self.id] = dict(data)

    def get(self) -> _FakeFirestoreSnapshot:
        return _FakeFirestoreSnapshot(self.id, self._docs.get(self.id))

    def set(self, data: Dict[str, Any]) -> None:
        self._docs[self.id] = dict(data)

    def delete(self) -> None:
        self._docs.pop(self.id, None)


class _FakeFirestoreCollection:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}

    def document(self, doc_id: str) -> _FakeFirestoreDocRef:
        return _FakeFirestoreDocRef(self.docs, doc_id)

    def stream(self) -> List[_FakeFirestoreSnapshot]:
        return [_FakeFirestoreSnapshot(k, v) for k, v in self.docs.items()]


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: Dict[str, _FakeFirestoreCollection] = {}

    def collection(self, name: str) -> _FakeFirestoreCollection:
        return self.collections.setdefault(name, _FakeFirestoreCollection())


# ---------------------------------------------------------------------------
# 1. Authentication: IAPAuthProvider, APIKeyAuthProvider, CompositeAuthProvider
# ---------------------------------------------------------------------------


def test_iap_auth_provider_verifies_jwt_issuer_and_email_allowlist() -> None:
    expected_aud = "/projects/123/global/backendServices/456"

    def _fake_verifier(token: str, audience: str) -> Dict[str, Any]:
        assert audience == expected_aud
        if token == "good-jack":
            return {"iss": IAP_ISSUER, "sub": "accounts.google.com:1001", "email": "Jack@Example.com"}
        if token == "good-other":
            return {"iss": IAP_ISSUER, "sub": "accounts.google.com:2002", "email": "stranger@example.com"}
        if token == "bad-iss":
            return {"iss": "https://evil.example.com", "sub": "u1", "email": "jack@example.com"}
        if token == "no-sub":
            return {"iss": IAP_ISSUER, "email": "jack@example.com"}
        raise ValueError("signature verification failed")

    provider = IAPAuthProvider(
        audience=expected_aud,
        allowed_emails=("jack@example.com",),
        verifier=_fake_verifier,
    )
    app = create_app(auth_provider=provider)
    client = TestClient(app)

    # Missing header -> 401
    assert client.get("/api/v1/health").status_code == 401
    # Invalid signature -> 401
    assert client.get("/api/v1/health", headers={IAP_JWT_HEADER: "corrupt"}).status_code == 401
    # Wrong issuer -> 401
    assert client.get("/api/v1/health", headers={IAP_JWT_HEADER: "bad-iss"}).status_code == 401
    # Missing sub -> 401
    assert client.get("/api/v1/health", headers={IAP_JWT_HEADER: "no-sub"}).status_code == 401
    # Disallowed email -> 403
    r_forbidden = client.get("/api/v1/health", headers={IAP_JWT_HEADER: "good-other"})
    assert r_forbidden.status_code == 403
    assert r_forbidden.json()["error"]["code"] == "FORBIDDEN"
    # Allowed email (case-insensitive) -> 200
    r_ok = client.get("/api/v1/health", headers={IAP_JWT_HEADER: "good-jack"})
    assert r_ok.status_code == 200
    # /healthz remains unauthenticated
    assert client.get("/healthz").status_code == 200


def test_api_key_and_composite_auth_providers() -> None:
    cfg = APIConfig.from_env(
        {
            "PHATPSY_AUTH_MODE": "iap_or_api_key",
            "PHATPSY_IAP_AUDIENCE": "/projects/1/global/backendServices/2",
            "PHATPSY_ALLOWED_EMAILS": "jack@example.com",
            "PHATPSY_API_KEYS": "alice:secret-alice, bare-secret-token",
        }
    )

    def _verifier(token: str, audience: str) -> Dict[str, Any]:
        if token == "iap-ok":
            return {"iss": IAP_ISSUER, "sub": "google:jack", "email": "jack@example.com"}
        raise ValueError("bad token")

    provider = build_auth_provider(cfg, iap_verifier=_verifier)
    assert isinstance(provider, CompositeAuthProvider)

    app = create_app(auth_provider=provider)
    client = TestClient(app)

    # No credentials -> 401
    assert client.get("/api/v1/version").status_code == 401
    # Valid X-API-Key (key_id:secret format) -> 200
    assert client.get("/api/v1/version", headers={"X-API-Key": "secret-alice"}).status_code == 200
    # Valid Authorization: Bearer (bare key format) -> 200
    assert client.get(
        "/api/v1/version", headers={"Authorization": "Bearer bare-secret-token"}
    ).status_code == 200
    # Invalid API key -> 401
    assert client.get("/api/v1/version", headers={"X-API-Key": "wrong"}).status_code == 401
    # Valid IAP JWT -> 200
    assert client.get("/api/v1/version", headers={IAP_JWT_HEADER: "iap-ok"}).status_code == 200
    # Bad IAP JWT is rejected (401)
    assert client.get("/api/v1/version", headers={IAP_JWT_HEADER: "iap-bad"}).status_code == 401


def test_build_auth_provider_validates_required_config() -> None:
    with pytest.raises(ValueError, match="PHATPSY_IAP_AUDIENCE"):
        build_auth_provider(APIConfig.from_env({"PHATPSY_AUTH_MODE": "iap"}))
    with pytest.raises(ValueError, match="PHATPSY_API_KEYS"):
        build_auth_provider(APIConfig.from_env({"PHATPSY_AUTH_MODE": "api_key"}))
    with pytest.raises(ValueError, match="PHATPSY_API_KEYS"):
        build_auth_provider(
            APIConfig.from_env(
                {
                    "PHATPSY_AUTH_MODE": "iap_or_api_key",
                    "PHATPSY_IAP_AUDIENCE": "/projects/1/global/backendServices/2",
                }
            )
        )


# ---------------------------------------------------------------------------
# 2. owner_subject isolation & SQLite in-place schema migration
# ---------------------------------------------------------------------------


def test_owner_subject_isolation_across_jobs_and_viz(tmp_path: Path) -> None:
    provider = APIKeyAuthProvider(["alice:alice-secret", "bob:bob-secret"])
    store = SQLiteJobStore(tmp_path / "jobs.db")
    app = create_app(job_store=store, auth_provider=provider, data_dir=tmp_path)
    client = TestClient(app)

    alice_hdrs = {"X-API-Key": "alice-secret"}
    bob_hdrs = {"X-API-Key": "bob-secret"}

    sub_a = client.post("/api/v1/vb", json={"deck": _h2_sz_vb_yaml()}, headers=alice_hdrs)
    assert sub_a.status_code == 202
    job_a = sub_a.json()["job_id"]

    sub_b = client.post("/api/v1/vb", json={"deck": _h2_sz_vb_yaml()}, headers=bob_hdrs)
    assert sub_b.status_code == 202
    job_b = sub_b.json()["job_id"]

    # Each user sees only their own jobs in GET /api/v1/jobs
    alice_jobs = client.get("/api/v1/jobs", headers=alice_hdrs).json()["jobs"]
    bob_jobs = client.get("/api/v1/jobs", headers=bob_hdrs).json()["jobs"]
    assert [j["job_id"] for j in alice_jobs] == [job_a]
    assert alice_jobs[0]["owner_subject"] == "api-key:alice"
    assert [j["job_id"] for j in bob_jobs] == [job_b]
    assert bob_jobs[0]["owner_subject"] == "api-key:bob"

    # Cross-owner GET, DELETE, and /console/job-viz return 404 (no existence leak)
    assert client.get(f"/api/v1/jobs/{job_b}", headers=alice_hdrs).status_code == 404
    assert client.delete(f"/api/v1/jobs/{job_b}", headers=alice_hdrs).status_code == 404
    assert client.get(f"/console/job-viz?job_id={job_b}&kind=grid", headers=alice_hdrs).status_code == 404

    # Bob's job is still intact
    assert client.get(f"/api/v1/jobs/{job_b}", headers=bob_hdrs).status_code == 200
    store.close()


def test_sqlite_job_store_migrates_legacy_db_without_owner_subject(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE jobs (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT UNIQUE NOT NULL,
            endpoint TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            deck_yaml TEXT NOT NULL,
            deck_hash TEXT NOT NULL,
            progress TEXT,
            result_path TEXT,
            error TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO jobs (job_id, endpoint, status, created_at, deck_yaml, deck_hash) "
        "VALUES ('legacy1', '/api/v1/vb', 'done', '2026-12-01T00:00:00Z', 'title: x', 'sha256:1')"
    )
    conn.commit()
    conn.close()

    store = SQLiteJobStore(db_path)
    rec = store.get("legacy1")
    assert rec is not None
    assert rec.owner_subject == "local-user"
    store.close()


# ---------------------------------------------------------------------------
# 3. Quotas & concurrency guardrails
# ---------------------------------------------------------------------------


def test_quotas_max_deck_bytes_concurrency_and_daily_limit() -> None:
    store = InMemoryJobStore()
    cfg = APIConfig.from_env(
        {
            "PHATPSY_MAX_CONCURRENT_JOBS": "1",
            "PHATPSY_DAILY_JOB_LIMIT": "2",
            "PHATPSY_MAX_DECK_BYTES": "1024",
        }
    )
    mgr = JobManager(store, config=cfg)

    # 1) Deck too large -> 413
    with pytest.raises(Exception) as exc_large:
        mgr.submit(
            endpoint="/api/v1/vb",
            deck_yaml="x" * 2048,
            deck_hash="sha256:big",
            runner=lambda _: {},
            background_tasks=None,
            owner_subject="user-a",
        )
    assert exc_large.value.status_code == 413
    assert exc_large.value.code == "DECK_TOO_LARGE"

    # 2) Concurrency limit (1 active job allowed) -> 429 on 2nd concurrent submit
    rec1 = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml="title: j1\n",
        deck_hash="sha256:1",
        runner=lambda _: {"ok": 1},
        background_tasks=None,
        owner_subject="user-a",
    )
    with pytest.raises(Exception) as exc_conc:
        mgr.submit(
            endpoint="/api/v1/vb",
            deck_yaml="title: j2\n",
            deck_hash="sha256:2",
            runner=lambda _: {"ok": 2},
            background_tasks=None,
            owner_subject="user-a",
        )
    assert exc_conc.value.status_code == 429
    assert exc_conc.value.code == "CONCURRENCY_LIMIT_EXCEEDED"

    # Complete job 1 -> slot frees up, 2nd job succeeds
    mgr.execute(rec1.job_id, lambda _: {"ok": 1})
    rec2 = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml="title: j2\n",
        deck_hash="sha256:2",
        runner=lambda _: {"ok": 2},
        background_tasks=None,
        owner_subject="user-a",
    )
    mgr.execute(rec2.job_id, lambda _: {"ok": 2})

    # 3) Daily limit (2 jobs/day for user-a) -> 429 on 3rd job for user-a
    with pytest.raises(Exception) as exc_daily:
        mgr.submit(
            endpoint="/api/v1/vb",
            deck_yaml="title: j3\n",
            deck_hash="sha256:3",
            runner=lambda _: {"ok": 3},
            background_tasks=None,
            owner_subject="user-a",
        )
    assert exc_daily.value.status_code == 429
    assert exc_daily.value.code == "DAILY_QUOTA_EXCEEDED"

    # Separate owner still has their own daily quota
    rec_b = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml="title: jb\n",
        deck_hash="sha256:b",
        runner=lambda _: {"ok": "b"},
        background_tasks=None,
        owner_subject="user-b",
    )
    assert rec_b.owner_subject == "user-b"


# ---------------------------------------------------------------------------
# 4. ArtifactStore (memory, local, GCS) & JobStore (Firestore) & CloudRunJobDispatcher
# ---------------------------------------------------------------------------


def test_artifact_stores_memory_local_and_fake_gcs(tmp_path: Path) -> None:
    # InMemory
    mem = InMemoryArtifactStore()
    uri_m = mem.put_json("results/j1.json", {"energy": -1.1})
    assert uri_m == "memory://results/j1.json"
    assert mem.exists(uri_m)
    assert mem.get_json(uri_m) == {"energy": -1.1}
    assert mem.delete(uri_m) is True
    assert mem.get_json(uri_m) is None

    # Local (including path traversal guard)
    loc = LocalArtifactStore(tmp_path)
    uri_l = loc.put_json("results/j2.json", {"energy": -2.2})
    assert Path(uri_l).is_file()
    assert loc.get_json(uri_l) == {"energy": -2.2}
    assert loc.get_json("results/j2.json") == {"energy": -2.2}
    with pytest.raises(ValueError, match=r"\.\."):
        loc.put_bytes("../escape.txt", b"nope")
    assert loc.delete(uri_l) is True
    assert not loc.exists(uri_l)

    # Fake GCS
    fake_gcs = _FakeGCSClient()
    cfg = APIConfig.from_env(
        {
            "PHATPSY_ARTIFACT_BACKEND": "gcs",
            "PHATPSY_GCS_BUCKET": "phatpsy-test-bucket",
            "PHATPSY_GCS_PREFIX": "jobs-prod",
        }
    )
    gcs = build_artifact_store(cfg, gcs_client=fake_gcs)
    assert isinstance(gcs, GCSArtifactStore)
    uri_g = gcs.put_json("results/j3.json", {"energy": -3.3})
    assert uri_g == "gs://phatpsy-test-bucket/jobs-prod/results/j3.json"
    assert gcs.exists(uri_g)
    assert gcs.get_json(uri_g) == {"energy": -3.3}
    assert gcs.get_json("results/j3.json") == {"energy": -3.3}
    assert gcs.delete(uri_g) is True
    assert gcs.exists(uri_g) is False
    assert gcs.get_json(uri_g) is None


def test_firestore_job_store_crud_filtering_and_quotas() -> None:
    fake_fs = _FakeFirestoreClient()
    cfg = APIConfig.from_env(
        {
            "PHATPSY_STORAGE_BACKEND": "firestore",
            "PHATPSY_FIRESTORE_COLLECTION": "phatpsy_test_jobs",
            "PHATPSY_GCP_PROJECT": "phatpsy-local-test",
        }
    )
    store = build_job_store(cfg, firestore_client=fake_fs)
    assert isinstance(store, FirestoreJobStore)

    r1 = JobRecord(
        job_id="fs-1",
        endpoint="/api/v1/vb",
        status="running",
        created_at="2026-12-24T10:00:00Z",
        deck_yaml="title: r1\n",
        deck_hash="sha256:1",
        owner_subject="alice",
    )
    r2 = JobRecord(
        job_id="fs-2",
        endpoint="/api/v1/vb",
        status="done",
        created_at="2026-12-24T11:00:00Z",
        deck_yaml="title: r2\n",
        deck_hash="sha256:2",
        owner_subject="bob",
    )
    store.create(r1)
    store.create(r2)
    with pytest.raises(ValueError, match="already exists"):
        store.create(r1)

    assert store.get("fs-1") == r1
    assert [r.job_id for r in store.list()] == ["fs-1", "fs-2"]
    assert [r.job_id for r in store.list(owner_subject="alice")] == ["fs-1"]
    assert store.count_active() == 1
    assert store.count_active(owner_subject="bob") == 0
    assert store.count_created_since("2026-12-24T00:00:00Z", owner_subject="alice") == 1

    updated = store.update("fs-1", status="done", result_path="gs://bucket/results/fs-1.json")
    assert updated is not None and updated.status == "done"
    assert store.count_active() == 0
    assert store.delete("fs-1") is True
    assert store.delete("fs-1") is False


def test_cloud_run_job_dispatcher_fake_client() -> None:
    calls: Dict[str, Any] = {}

    class _FakeJobsClient:
        def run_job(self, request: Dict[str, Any]) -> Any:
            calls["run_job"] = request
            return SimpleNamespace(
                metadata=SimpleNamespace(
                    name="projects/p/locations/us-central1/jobs/w/executions/exec-1"
                )
            )

    class _FakeExecutionsClient:
        def cancel_execution(self, request: Dict[str, Any]) -> None:
            calls["cancel_execution"] = request

    disp = CloudRunJobDispatcher(
        project="p",
        region="us-central1",
        job_name="w",
        client=_FakeJobsClient(),
        executions_client=_FakeExecutionsClient(),
    )
    disp.dispatch("job-xyz", lambda _: {}, None)
    assert calls["run_job"]["name"] == "projects/p/locations/us-central1/jobs/w"
    env_list = calls["run_job"]["overrides"]["container_overrides"][0]["env"]
    assert {"name": "PHATPSY_JOB_ID", "value": "job-xyz"} in env_list

    assert disp.cancel("job-xyz") is True
    assert calls["cancel_execution"]["name"].endswith("/executions/exec-1")
    assert disp.cancel("job-xyz") is False


def test_build_job_dispatcher_and_cross_instance_cancel() -> None:
    assert build_job_dispatcher(APIConfig.from_env({"PHATPSY_DISPATCHER": "in_process"})) is None

    with pytest.raises(ValueError, match="PHATPSY_CLOUD_RUN_JOB_NAME"):
        build_job_dispatcher(
            APIConfig.from_env(
                {
                    "PHATPSY_DISPATCHER": "cloud_run_job",
                    "PHATPSY_GCP_PROJECT": "p",
                    "PHATPSY_GCP_REGION": "us-central1",
                }
            )
        )

    store = InMemoryJobStore()
    store.create(
        JobRecord(
            job_id="job-stateless",
            endpoint="/api/v1/vb",
            status="queued",
            created_at="2026-12-29T00:00:00Z",
            deck_yaml="title: x\n",
            deck_hash="sha256:x",
        )
    )
    cancelled: List[str] = []

    class _FakeJobsClient:
        def run_job(self, request: Dict[str, Any]) -> Any:
            return SimpleNamespace(
                metadata=SimpleNamespace(
                    name="projects/p/locations/us-central1/jobs/w/executions/exec-persisted"
                )
            )

    class _FakeExecutionsClient:
        def cancel_execution(self, request: Dict[str, Any]) -> None:
            cancelled.append(request["name"])

    cfg = APIConfig.from_env(
        {
            "PHATPSY_DISPATCHER": "cloud_run_job",
            "PHATPSY_GCP_PROJECT": "p",
            "PHATPSY_GCP_REGION": "us-central1",
            "PHATPSY_CLOUD_RUN_JOB_NAME": "w",
        }
    )
    disp1 = build_job_dispatcher(
        cfg, store=store, client=_FakeJobsClient(), executions_client=_FakeExecutionsClient()
    )
    assert isinstance(disp1, CloudRunJobDispatcher)
    disp1.dispatch("job-stateless", lambda _: {}, None)
    assert store.get("job-stateless").progress["cloud_run_execution"].endswith("/exec-persisted")

    # Separate dispatcher instance (simulates Cloud Run instance restart) cancels via store
    disp2 = build_job_dispatcher(
        cfg, store=store, client=_FakeJobsClient(), executions_client=_FakeExecutionsClient()
    )
    assert isinstance(disp2, CloudRunJobDispatcher)
    assert disp2.cancel("job-stateless") is True
    assert cancelled == ["projects/p/locations/us-central1/jobs/w/executions/exec-persisted"]


def test_killswitch_handler_noop_dryrun_and_trip() -> None:
    import base64
    import importlib.util

    ks_path = REPO_ROOT / "deploy" / "gcp" / "killswitch" / "main.py"
    spec = importlib.util.spec_from_file_location("phatpsy_killswitch_main", ks_path)
    assert spec is not None and spec.loader is not None
    ks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ks)

    def _envelope(payload: Dict[str, Any]) -> Dict[str, Any]:
        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8")
        return {"message": {"data": encoded}}

    env = {
        "PHATPSY_GCP_PROJECT": "phatpsy-test",
        "PHATPSY_GCP_REGION": "us-central1",
        "PHATPSY_CLOUD_RUN_JOB_NAME": "phatpsy-worker",
        "PHATPSY_API_SA_EMAIL": "phatpsy-api-sa@phatpsy-test.iam.gserviceaccount.com",
        "PHATPSY_TARGET_SERVICES": "phatpsy-api,phatpsy-console",
    }

    # 1. Below budget -> noop
    res_noop = ks.handle_budget_event(
        _envelope({"costAmount": 25.0, "budgetAmount": 50.0, "alertThresholdExceeded": 0.5}),
        env=env,
    )
    assert res_noop["status"] == "noop"
    assert res_noop["tripped"] is False

    # 2. Over budget with dryRun=True -> dry_run with planned actions, no side effects
    res_dry = ks.handle_budget_event(
        _envelope(
            {
                "costAmount": 55.0,
                "budgetAmount": 50.0,
                "alertThresholdExceeded": 1.0,
                "dryRun": True,
            }
        ),
        env=env,
    )
    assert res_dry["status"] == "dry_run"
    assert res_dry["tripped"] is False
    assert res_dry["storage_preserved"] is True
    assert any("phatpsy-worker" in a for a in res_dry["planned_actions"])
    assert any("phatpsy-api" in a for a in res_dry["planned_actions"])

    # 3. Over budget live -> cancels active executions, strips IAM, sets ingress internal
    calls: List[Any] = []
    fake_fs = _FakeFirestoreClient()

    class _FakeBinding:
        def __init__(self, role: str, members: List[str]) -> None:
            self.role = role
            self.members = list(members)

    class _FakePolicy:
        def __init__(self, bindings: List[_FakeBinding]) -> None:
            self.bindings = bindings

    class _FakeService:
        def __init__(self, name: str, ingress: str) -> None:
            self.name = name
            self.ingress = ingress

    services_state = {
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-api": _FakeService(
            "phatpsy-api", "INGRESS_TRAFFIC_ALL"
        ),
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-console": _FakeService(
            "phatpsy-console", "INGRESS_TRAFFIC_ALL"
        ),
    }
    svc_policies = {
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-api": _FakePolicy(
            [_FakeBinding("roles/run.invoker", ["allUsers"])]
        ),
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-console": _FakePolicy(
            [_FakeBinding("roles/iap.httpsResourceAccessor", ["user:jack@example.com"])]
        ),
    }
    job_policy = _FakePolicy(
        [
            _FakeBinding(
                "roles/run.developer",
                ["serviceAccount:phatpsy-api-sa@phatpsy-test.iam.gserviceaccount.com"],
            )
        ]
    )

    class _FakeExecClient:
        def list_executions(self, request: Dict[str, Any]) -> List[Any]:
            return [
                SimpleNamespace(name="exec-running", completion_time=None),
                SimpleNamespace(name="exec-done", completion_time="2026-12-29T00:00:00Z"),
            ]

        def cancel_execution(self, request: Dict[str, Any]) -> None:
            calls.append(("cancel_exec", request["name"]))

    class _FakeJobsClient:
        def get_iam_policy(self, request: Dict[str, Any]) -> _FakePolicy:
            return job_policy

        def set_iam_policy(self, request: Dict[str, Any]) -> None:
            calls.append(("set_job_iam", request["resource"]))

    class _FakeServicesClient:
        def get_service(self, request: Dict[str, Any]) -> _FakeService:
            return services_state[request["name"]]

        def update_service(self, request: Dict[str, Any]) -> Any:
            svc = request["service"]
            calls.append(("update_ingress", svc.name, svc.ingress))
            return SimpleNamespace(result=lambda timeout=120: svc)

        def get_iam_policy(self, request: Dict[str, Any]) -> _FakePolicy:
            return svc_policies[request["resource"]]

        def set_iam_policy(self, request: Dict[str, Any]) -> None:
            calls.append(("set_svc_iam", request["resource"]))

    res_trip = ks.handle_budget_event(
        _envelope({"costAmount": 50.0, "budgetAmount": 50.0, "alertThresholdExceeded": 1.0}),
        env=env,
        services_client=_FakeServicesClient(),
        jobs_client=_FakeJobsClient(),
        executions_client=_FakeExecClient(),
        firestore_client=fake_fs,
        internal_ingress_value="INGRESS_TRAFFIC_INTERNAL_ONLY",
    )
    assert res_trip["status"] == "tripped"
    assert res_trip["tripped"] is True
    assert res_trip["storage_preserved"] is True
    assert res_trip["billing_unlinked"] is False
    assert ("cancel_exec", "exec-running") in calls
    assert ("cancel_exec", "exec-done") not in calls
    assert job_policy.bindings[0].members == []
    assert services_state[
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-api"
    ].ingress == "INGRESS_TRAFFIC_INTERNAL_ONLY"
    assert svc_policies[
        "projects/phatpsy-test/locations/us-central1/services/phatpsy-api"
    ].bindings[0].members == []
    audit = fake_fs.collection("phatpsy_ops").document("killswitch_state").get().to_dict()
    assert audit is not None and audit["tripped"] is True


# ---------------------------------------------------------------------------
# 5. Worker CLI subcommand & real cancellation (subprocess SIGTERM + timeout)
# ---------------------------------------------------------------------------


def test_worker_cli_subcommand_executes_persisted_vb_job(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    artifacts = LocalArtifactStore(tmp_path)
    deck_yaml = _h2_sz_vb_yaml()
    rec = JobRecord(
        job_id="worker-vb-001",
        endpoint="/api/v1/vb",
        status="queued",
        created_at=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        deck_yaml=deck_yaml,
        deck_hash="sha256:worker001",
        request_json={"deck": deck_yaml, "input_format": "yaml"},
        owner_subject="api-key:alice",
    )
    store.create(rec)
    store.close()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "phatpsy",
            "worker",
            "--job-id",
            "worker-vb-001",
            "--data-dir",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"

    store2 = SQLiteJobStore(tmp_path / "jobs.db")
    done_rec = store2.get("worker-vb-001")
    assert done_rec is not None
    assert done_rec.status == "done"
    assert done_rec.result_path is not None

    payload = artifacts.get_json(done_rec.result_path)
    assert isinstance(payload, dict)
    assert payload["total_energy"] < -1.0
    assert "where_ran" in payload["provenance"]
    store2.close()


def test_worker_missing_and_pre_cancelled_jobs(tmp_path: Path) -> None:
    store = InMemoryJobStore()
    artifacts = InMemoryArtifactStore()
    assert run_worker("does-not-exist", store=store, artifact_store=artifacts) == 2

    called = {"count": 0}
    store.create(
        JobRecord(
            job_id="already-cancelled",
            endpoint="/api/v1/vb",
            status="cancelled",
            created_at="2026-12-24T00:00:00Z",
            deck_yaml="title: x\n",
            deck_hash="sha256:x",
        )
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        called["count"] += 1
        return {}

    assert run_worker("already-cancelled", store=store, artifact_store=artifacts, executor=_boom) == 0
    assert called["count"] == 0


def test_real_cancellation_terminates_running_worker_subprocess(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    artifacts = LocalArtifactStore(tmp_path)

    # Subprocess that marks itself running and sleeps for 60s until killed by real cancellation
    sleeper_script = (
        "import time, sys; "
        "from phatpsy.api.storage import SQLiteJobStore; "
        "s = SQLiteJobStore(sys.argv[1]); "
        "s.update(sys.argv[2], status='running', progress={'stage': 'running'}); "
        "s.close(); "
        "time.sleep(60)"
    )
    dispatcher = SubprocessJobDispatcher(
        store,
        data_dir=tmp_path,
        max_job_wall_s=30,
        command_builder=lambda jid: [
            sys.executable,
            "-c",
            sleeper_script,
            str(tmp_path / "jobs.db"),
            jid,
        ],
    )
    app = create_app(
        job_store=store,
        artifact_store=artifacts,
        data_dir=tmp_path,
        dispatcher=dispatcher,
    )
    client = TestClient(app)

    sub = client.post("/api/v1/vb", json={"deck": _h2_sz_vb_yaml()})
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]

    # Wait until the child process transitions the job to 'running'
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        cur = store.get(job_id)
        if cur is not None and cur.status == "running":
            break
        time.sleep(0.05)
    assert store.get(job_id).status == "running"

    t0 = time.monotonic()
    cancel_resp = client.delete(f"/api/v1/jobs/{job_id}")
    elapsed = time.monotonic() - t0
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"
    # Real cancellation terminated the 60s sleeper almost immediately
    assert elapsed < 5.0
    assert store.get(job_id).status == "cancelled"
    assert not artifacts.exists(f"results/{job_id}.json")
    store.close()


def test_subprocess_wall_time_limit_kills_job_and_marks_timeout(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    dispatcher = SubprocessJobDispatcher(
        store,
        data_dir=tmp_path,
        max_job_wall_s=1,
        command_builder=lambda _jid: [sys.executable, "-c", "import time; time.sleep(30)"],
    )
    mgr = JobManager(store, data_dir=tmp_path, dispatcher=dispatcher, max_job_wall_s=1)
    rec = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml=_h2_sz_vb_yaml(),
        deck_hash="sha256:timeout",
        runner=lambda _: {},
        background_tasks=None,
    )

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        cur = store.get(rec.job_id)
        if cur is not None and cur.status == "failed":
            break
        time.sleep(0.05)

    final_rec = store.get(rec.job_id)
    assert final_rec is not None
    assert final_rec.status == "failed"
    assert final_rec.error is not None
    assert final_rec.error["code"] == "JOB_TIMEOUT"
    store.close()


def test_cooperative_in_process_cancellation_token() -> None:
    store = InMemoryJobStore()
    mgr = JobManager(store)
    started = threading.Event()
    observed_cancel = threading.Event()

    rec = mgr.submit(
        endpoint="/api/v1/vb",
        deck_yaml="title: coop\n",
        deck_hash="sha256:coop",
        runner=lambda _: {},
        background_tasks=None,
    )

    def _runner(job_id: str) -> Dict[str, Any]:
        started.set()
        tok = mgr.get_cancellation_token(job_id)
        assert tok is not None
        for _ in range(200):
            try:
                tok.check()
            except JobCancelledError:
                observed_cancel.set()
                raise
            time.sleep(0.01)
        return {"should_not_persist": True}

    t = threading.Thread(target=mgr.execute, args=(rec.job_id, _runner))
    t.start()
    assert started.wait(timeout=2.0)

    existed, action = mgr.cancel_or_delete(rec.job_id)
    assert existed is True and action == "cancelled"
    t.join(timeout=2.0)
    assert observed_cancel.is_set()
    assert store.get(rec.job_id).status == "cancelled"
    assert mgr.load_result(store.get(rec.job_id)) is None


def test_api_config_default_max_job_wall_s_12h() -> None:
    cfg = APIConfig.from_env({})
    assert cfg.max_job_wall_s == 43200
    disp = SubprocessJobDispatcher(InMemoryJobStore())
    assert disp.max_job_wall_s == 43200


def test_worker_freq_dimer_prfo_and_fci_threads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock, patch
    from phatpsy.api.worker import run_job_record
    from phatpsy.schema import CalculationDeck

    # 1. /api/v1/freq invokes compute_vibrations (not non-existent compute_frequencies)
    fake_vib = SimpleNamespace(
        save_json=lambda path: Path(path).write_text(
            json.dumps({"num_imaginary": 0, "frequencies_cm": [100.0]}), encoding="utf-8"
        )
    )
    rec_freq = JobRecord(
        job_id="job-freq-1",
        endpoint="/api/v1/freq",
        status="queued",
        deck_yaml=_h2_sz_vb_yaml(),
        deck_hash="sha256:freq",
        request_json={"step": 0.005, "method": "central", "temp": 298.15, "pressure": 1.0, "symmetry_number": 2},
        created_at="2026-12-30T00:00:00Z",
        owner_subject="test",
    )
    with patch("phatpsy.vibrations.compute_vibrations", return_value=fake_vib) as mock_vib:
        out = run_job_record(rec_freq)
    assert out["num_imaginary"] == 0
    assert mock_vib.called
    assert mock_vib.call_args.kwargs["symmetry_number"] == 2
    assert mock_vib.call_args.kwargs["method"] == "central"

    # 2. /api/v1/dimer supports both method="prfo" and method="dimer"
    saddle_deck = CalculationDeck.from_yaml(_h2_sz_vb_yaml())
    fake_dimer = SimpleNamespace(
        saddle_deck=saddle_deck,
        save_json=lambda path: Path(path).write_text(
            json.dumps({"converged": True, "saddle_energy": -1.1}), encoding="utf-8"
        ),
    )
    rec_prfo = JobRecord(
        job_id="job-prfo-1",
        endpoint="/api/v1/dimer",
        status="queued",
        deck_yaml=_h2_sz_vb_yaml(),
        deck_hash="sha256:prfo",
        request_json={
            "method": "prfo",
            "max_cycles": 25,
            "force_tol": 2e-4,
            "step_size": 0.004,
            "trust_radius": 0.06,
            "hessian_recalc": 3,
            "hessian_method": "central",
        },
        created_at="2026-12-30T00:00:00Z",
        owner_subject="test",
    )
    with patch("phatpsy.dimer.refine_saddle_prfo", return_value=fake_dimer) as mock_prfo:
        out_prfo = run_job_record(rec_prfo)
    assert out_prfo["converged"] is True
    assert "saddle_deck" in out_prfo
    assert mock_prfo.call_args.kwargs["hessian_method"] == "central"
    assert mock_prfo.call_args.kwargs["trust_radius"] == 0.06

    rec_dimer = JobRecord(
        job_id="job-dimer-1",
        endpoint="/api/v1/dimer",
        status="queued",
        deck_yaml=_h2_sz_vb_yaml(),
        deck_hash="sha256:dimer",
        request_json={"method": "dimer", "dimer_dist": 0.005, "max_cycles": 10},
        created_at="2026-12-30T00:00:00Z",
        owner_subject="test",
    )
    with patch("phatpsy.dimer.dimer_search", return_value=fake_dimer) as mock_dimer:
        out_dimer = run_job_record(rec_dimer)
    assert out_dimer["converged"] is True
    assert mock_dimer.called

    # 3. PHATPSY_FCI_THREADS applies when unset/default, does NOT override explicit fci_n_threads
    captured: List[int] = []

    def _fake_vb(dk, quiet=True, compare_regimes=False):
        captured.append(int(dk.control.fci_n_threads))
        return {"method": "localized_vb", "total_energy": -1.1}

    monkeypatch.setenv("PHATPSY_FCI_THREADS", "4")
    rec_vb_default = JobRecord(
        job_id="job-vb-env-1",
        endpoint="/api/v1/vb",
        status="queued",
        deck_yaml=_h2_sz_vb_yaml(),
        deck_hash="sha256:vb1",
        request_json={},
        created_at="2026-12-30T00:00:00Z",
        owner_subject="test",
    )
    explicit_deck = CalculationDeck.from_yaml(_h2_sz_vb_yaml())
    explicit_deck.control.fci_n_threads = 2
    rec_vb_explicit = JobRecord(
        job_id="job-vb-env-2",
        endpoint="/api/v1/vb",
        status="queued",
        deck_yaml=explicit_deck.to_yaml(),
        deck_hash="sha256:vb2",
        request_json={},
        created_at="2026-12-30T00:00:00Z",
        owner_subject="test",
    )
    with patch("phatpsy.vb_driver.run_localized_vb", side_effect=_fake_vb):
        run_job_record(rec_vb_default)
        run_job_record(rec_vb_explicit)
    assert captured == [4, 2]

