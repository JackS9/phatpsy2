"""Stage 1 REST API tests: skeleton, response contract, 9 sync routes, auth seam, job store, and live serve."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api import API_VERSION, ENGINE_VERSION, create_app
from phatpsy.api.auth import Principal
from phatpsy.api.responses import APIError
from phatpsy.api.storage import InMemoryJobStore, JobRecord, JobStore

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STAGE1_PATHS = {
    "/api/v1/health",
    "/api/v1/version",
    "/api/v1/elements",
    "/api/v1/elements/{symbol}",
    "/api/v1/examples",
    "/api/v1/convert",
    "/api/v1/build",
    "/api/v1/supercell",
    "/api/v1/assemble",
}


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def _assert_base_provenance(data: dict) -> None:
    assert "provenance" in data
    prov = data["provenance"]
    assert prov["engine_version"] == ENGINE_VERSION
    assert isinstance(prov["build_commit"], str) and len(prov["build_commit"]) > 0


# ---------------------------------------------------------------------------
# 1. OpenAPI route list (EXACTLY the 9 Stage 1 routes)
# ---------------------------------------------------------------------------


def test_openapi_lists_exact_stage1_routes(client: TestClient) -> None:
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    paths = set(schema["paths"].keys())
    assert paths == EXPECTED_STAGE1_PATHS
    # Explicitly verify no Stage 2+ routes exist yet
    for forbidden in ("/api/v1/jobs", "/api/v1/calculations", "/api/v1/vb", "/api/v1/opt"):
        assert forbidden not in paths


# ---------------------------------------------------------------------------
# 2. Health & Version endpoints + 3-format response negotiation
# ---------------------------------------------------------------------------


def test_health_and_version_endpoints(client: TestClient) -> None:
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] in ("ok", "degraded")
    assert isinstance(body["fortran_core_available"], bool)
    assert body["auth_scheme"] == "local"
    assert body["threads"]["OPENBLAS_NUM_THREADS"] == "1"
    _assert_base_provenance(body)
    assert "deck_hash" not in body["provenance"]

    r_ver = client.get("/api/v1/version")
    assert r_ver.status_code == 200
    vbody = r_ver.json()
    assert vbody["api_version"] == API_VERSION
    assert vbody["engine_version"] == ENGINE_VERSION
    assert isinstance(vbody["build_commit"], str)
    _assert_base_provenance(vbody)


def test_response_negotiation_json_yaml_html(client: TestClient) -> None:
    # Query param ?format=yaml
    r_yaml_q = client.get("/api/v1/version?format=yaml")
    assert r_yaml_q.status_code == 200
    assert "application/yaml" in r_yaml_q.headers["content-type"]
    parsed_yaml = yaml.safe_load(r_yaml_q.text)
    assert parsed_yaml["api_version"] == API_VERSION

    # Accept: application/yaml header
    r_yaml_h = client.get("/api/v1/version", headers={"Accept": "application/yaml"})
    assert r_yaml_h.status_code == 200
    assert "application/yaml" in r_yaml_h.headers["content-type"]
    assert yaml.safe_load(r_yaml_h.text)["api_version"] == API_VERSION

    # Query param ?format=html
    r_html_q = client.get("/api/v1/version?format=html")
    assert r_html_q.status_code == 200
    assert "text/html" in r_html_q.headers["content-type"]
    assert "<html" in r_html_q.text.lower()
    assert API_VERSION in r_html_q.text

    # Accept: text/html header
    r_html_h = client.get("/api/v1/version", headers={"Accept": "text/html"})
    assert r_html_h.status_code == 200
    assert "text/html" in r_html_h.headers["content-type"]

    # Invalid format -> 422 naming field='format'
    r_bad = client.get("/api/v1/version?format=xml")
    assert r_bad.status_code == 422
    ebody = r_bad.json()
    assert ebody["error"]["code"] == "INVALID_FORMAT"
    assert ebody["error"]["field"] == "format"
    _assert_base_provenance(ebody)


# ---------------------------------------------------------------------------
# 3. Elements & Examples (never backup_yaml / EOtoAA.yaml)
# ---------------------------------------------------------------------------


def test_elements_list_and_detail(client: TestClient) -> None:
    r_list = client.get("/api/v1/elements")
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["count"] >= 10
    assert "N" in data["elements"]
    _assert_base_provenance(data)

    r_n = client.get("/api/v1/elements/N?basis=DZP")
    assert r_n.status_code == 200
    ndata = r_n.json()
    assert ndata["symbol"] == "N"
    assert ndata["atomic_number"] == 7
    assert ndata["basis_name"] == "DZP"
    assert len(ndata["functions"]) > 0
    _assert_base_provenance(ndata)
    assert ndata["provenance"]["basis"] == "DZP"

    r_missing = client.get("/api/v1/elements/Zz")
    assert r_missing.status_code == 404
    assert r_missing.json()["error"]["code"] == "ELEMENT_NOT_FOUND"
    assert r_missing.json()["error"]["field"] == "symbol"


def test_examples_top_level_only_excludes_backup_yaml(client: TestClient) -> None:
    r_list = client.get("/api/v1/examples")
    assert r_list.status_code == 200
    data = r_list.json()
    names = [item["name"] for item in data["examples"]]
    assert "n2.yaml" in names
    assert "EO.yaml" in names
    # Retired backup_yaml files must never appear
    assert "EOtoAA.yaml" not in names
    assert all("backup_yaml" not in item["path"] for item in data["examples"])
    _assert_base_provenance(data)

    # Fetching a valid top-level example
    r_n2 = client.get("/api/v1/examples?name=n2.yaml")
    assert r_n2.status_code == 200
    n2 = r_n2.json()
    assert n2["name"] == "n2.yaml"
    assert n2["num_atoms"] == 2
    assert n2["provenance"]["deck_hash"].startswith("sha256:")
    assert n2["provenance"]["method"] == "phatpsy_scf (legacy)"

    # Attempting to fetch retired EOtoAA.yaml or path-traversal must 404
    for bad in ("EOtoAA.yaml", "backup_yaml/EOtoAA.yaml", "../examples/backup_yaml/EOtoAA.yaml"):
        r_bad = client.get("/api/v1/examples", params={"name": bad})
        assert r_bad.status_code == 404
        assert r_bad.json()["error"]["code"] == "EXAMPLE_NOT_FOUND"


# ---------------------------------------------------------------------------
# 4. Sync POST endpoints: /convert, /build, /supercell, /assemble
# ---------------------------------------------------------------------------


def test_convert_yaml_json_and_validation_error(client: TestClient) -> None:
    n2_yaml = (REPO_ROOT / "examples" / "n2.yaml").read_text(encoding="utf-8")

    # JSON envelope converting YAML -> JSON
    r_json = client.post(
        "/api/v1/convert",
        json={"deck": n2_yaml, "input_format": "yaml", "target_format": "json"},
    )
    assert r_json.status_code == 200
    body = r_json.json()
    assert body["target_format"] == "json"
    assert '"element": "N"' in body["content"]
    assert body["provenance"]["deck_hash"].startswith("sha256:")
    _assert_base_provenance(body)

    # Raw YAML body converting YAML -> xyz
    r_raw = client.post(
        "/api/v1/convert?target_format=xyz",
        content=n2_yaml,
        headers={"Content-Type": "application/yaml"},
    )
    assert r_raw.status_code == 200
    assert r_raw.json()["target_format"] == "xyz"
    assert "N " in r_raw.json()["content"]

    # Invalid deck triggers 422 naming offending field
    r_err = client.post(
        "/api/v1/convert",
        json={"deck": {"geometry": [{"xyz": [0.0, 0.0, 0.0]}]}, "target_format": "yaml"},
    )
    assert r_err.status_code == 422
    ebody = r_err.json()
    assert ebody["error"]["code"] == "INVALID_DECK"
    assert "field" in ebody["error"] and ebody["error"]["field"]
    _assert_base_provenance(ebody)


def test_build_from_xyz_and_localized_vb(client: TestClient) -> None:
    xyz_text = "2\nH2 molecule\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n"
    r = client.post(
        "/api/v1/build",
        json={"xyz": xyz_text, "basis": "DZ", "localized_vb": True, "title": "H2 VB"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["num_atoms"] == 2
    assert body["provenance"]["method"] == "localized_vb"
    assert body["provenance"]["deck_hash"].startswith("sha256:")
    _assert_base_provenance(body)

    # Missing geometry -> 422 naming field
    r_missing = client.post("/api/v1/build", json={"basis": "DZP"})
    assert r_missing.status_code == 422
    assert r_missing.json()["error"]["code"] == "MISSING_GEOMETRY"
    assert r_missing.json()["error"]["field"] == "xyz"


def test_supercell_slab_and_adsorbate(client: TestClient) -> None:
    r = client.post(
        "/api/v1/supercell",
        json={
            "element": "Ni",
            "crystal": "fcc",
            "miller": "1,0,0",
            "layers": 2,
            "repeat": "2,2",
            "adsorbate": "CO",
            "site": "top",
            "height": 3.5,
            "basis": "SZ",
            "output_format": "yaml",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["num_atoms"] > 2
    assert body["output_format"] == "yaml"
    assert body["provenance"]["deck_hash"].startswith("sha256:")
    _assert_base_provenance(body)

    # Invalid Miller index -> 422 naming 'miller'
    r_bad = client.post("/api/v1/supercell", json={"element": "Ni", "miller": "1,0"})
    assert r_bad.status_code == 422
    assert r_bad.json()["error"]["code"] == "INVALID_MILLER"
    assert r_bad.json()["error"]["field"] == "miller"


def test_assemble_hybrid_deck(client: TestClient) -> None:
    r = client.post(
        "/api/v1/assemble",
        json={"root": "C", "hybridization": "sp3", "cap": "H", "localized_vb": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["num_atoms"] == 5
    assert body["provenance"]["method"] == "localized_vb"
    assert body["provenance"]["deck_hash"].startswith("sha256:")
    _assert_base_provenance(body)


# ---------------------------------------------------------------------------
# 5. Auth seam & Storage interface
# ---------------------------------------------------------------------------


def test_auth_seam_custom_provider_intercepts_requests() -> None:
    class RejectingOAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            if request.headers.get("authorization") != "Bearer test-token":
                raise APIError(
                    status_code=401,
                    code="UNAUTHORIZED",
                    message="Missing or invalid bearer token.",
                )
            return Principal(
                subject="oauth-client",
                auth_scheme="oauth2_client_credentials",
                client_id="webmo-frontend",
            )

    app = create_app(auth_provider=RejectingOAuthProvider())
    c = TestClient(app)

    r_unauth = c.get("/api/v1/health")
    assert r_unauth.status_code == 401
    assert r_unauth.json()["error"]["code"] == "UNAUTHORIZED"

    r_ok = c.get("/api/v1/health", headers={"Authorization": "Bearer test-token"})
    assert r_ok.status_code == 200
    assert r_ok.json()["auth_scheme"] == "oauth2_client_credentials"


def test_in_memory_job_store_interface() -> None:
    store: JobStore = InMemoryJobStore()
    rec = JobRecord(
        job_id="job-001",
        endpoint="/api/v1/vb",
        status="queued",
        created_at="2026-12-04T00:00:00Z",
        deck_yaml="title: test\n",
        deck_hash="sha256:0123456789abcdef",
    )
    store.create(rec)
    assert store.get("job-001") == rec
    assert len(store.list()) == 1
    updated = store.update("job-001", status="done")
    assert updated is not None and updated.status == "done"
    assert store.delete("job-001") is True
    assert store.get("job-001") is None


# ---------------------------------------------------------------------------
# 6. Live `phatpsy serve` smoke test
# ---------------------------------------------------------------------------


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_live_phatpsy_serve_smoke() -> None:
    port = _free_local_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "phatpsy", "serve", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = f"http://127.0.0.1:{port}/api/v1/health"
        deadline = time.monotonic() + 15.0
        last_err = None
        resp = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"phatpsy serve exited early ({proc.returncode}): {out}\n{err}")
            try:
                resp = httpx.get(url, timeout=1.5)
                if resp.status_code == 200:
                    break
            except Exception as exc:
                last_err = exc
                time.sleep(0.25)
        assert resp is not None and resp.status_code == 200, f"Server did not respond: {last_err}"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["fortran_core_available"] is True
        assert body["threads"]["OPENBLAS_NUM_THREADS"] == "1"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
