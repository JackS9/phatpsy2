"""Stage 2 REST API tests: job model, SQLite store, 4 compute endpoints, CLI parity, cancellation, OpenAPI."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phatpsy.api import ENGINE_VERSION, create_app
from phatpsy.api.jobs import JobManager
from phatpsy.api.storage import InMemoryJobStore, JobRecord, SQLiteJobStore
from phatpsy.builder import build_diatomic
from phatpsy.optimize import optimize_geometry
from phatpsy.pes import scan_1d
from phatpsy.schema import ControlConfig
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STAGE2_PATHS = {
    # 9 Stage 1 routes
    "/api/v1/health",
    "/api/v1/version",
    "/api/v1/elements",
    "/api/v1/elements/{symbol}",
    "/api/v1/examples",
    "/api/v1/convert",
    "/api/v1/build",
    "/api/v1/supercell",
    "/api/v1/assemble",
    # 3 Stage 2 job routes
    "/api/v1/jobs",
    "/api/v1/jobs/{job_id}",
    # 4 Stage 2 compute routes
    "/api/v1/calculations",
    "/api/v1/vb",
    "/api/v1/scan",
    "/api/v1/opt",
}


def _h2_dzp_scf_deck(bond_length: float = 1.401):
    return build_diatomic(
        "H",
        "H",
        bond_length,
        basis="DZP",
        spins=["up", "down"],
        net_spin=0,
        units="bohr",
        title="H2 DZP Stage 2 Test",
    )


def _h2_sz_vb_deck(bond_length: float = 1.401):
    ctrl = ControlConfig.localized_vb(basis="SZ")
    return build_diatomic(
        "H",
        "H",
        bond_length,
        basis="SZ",
        control=ctrl,
        spin_unrestricted=False,
        net_spin=0,
        units="bohr",
        title="H2 SZ Localized VB Stage 2 Test",
    )


# ---------------------------------------------------------------------------
# 1. OpenAPI route list (EXACTLY 16 routes: 9 Stage 1 + 4 compute + 3 jobs)
# ---------------------------------------------------------------------------


def test_openapi_lists_exact_16_stage2_routes() -> None:
    client = TestClient(create_app())
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    paths = schema["paths"]
    assert set(paths.keys()) == EXPECTED_STAGE2_PATHS

    # Count HTTP method+path operations: /api/v1/jobs/{job_id} has GET + DELETE = 2
    # Total routes = 14 single-method paths + 2 methods on /api/v1/jobs/{job_id} = 16
    route_ops = [
        (method.upper(), path)
        for path, methods in paths.items()
        for method in methods.keys()
    ]
    assert len(route_ops) == 16
    assert ("GET", "/api/v1/jobs/{job_id}") in route_ops
    assert ("DELETE", "/api/v1/jobs/{job_id}") in route_ops

    # No Stage 3 routes yet
    for forbidden in (
        "/api/v1/neb",
        "/api/v1/md",
        "/api/v1/freq",
        "/api/v1/irc",
        "/api/v1/dimer",
        "/api/v1/eom",
        "/api/v1/chemisorption",
        "/api/v1/cube",
        "/api/v1/decompose",
    ):
        assert forbidden not in paths


# ---------------------------------------------------------------------------
# 2. SQLiteJobStore CRUD + restart persistence
# ---------------------------------------------------------------------------


def test_sqlite_job_store_crud_and_restart_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    store1 = SQLiteJobStore(db_path)
    rec = JobRecord(
        job_id="sqlite-job-001",
        endpoint="/api/v1/calculations",
        status="queued",
        created_at="2026-12-04T00:00:00Z",
        deck_yaml="title: H2\n",
        deck_hash="sha256:abcdef0123456789",
        progress={"stage": "queued"},
    )
    store1.create(rec)
    assert store1.get("sqlite-job-001") == rec
    assert len(store1.list()) == 1

    updated = store1.update(
        "sqlite-job-001",
        status="done",
        progress={"stage": "done"},
        result_path=str(tmp_path / "results" / "sqlite-job-001.json"),
    )
    assert updated is not None and updated.status == "done"
    store1.close()

    # Re-open the same DB file (simulating server restart)
    store2 = SQLiteJobStore(db_path)
    reopened = store2.get("sqlite-job-001")
    assert reopened is not None
    assert reopened.status == "done"
    assert reopened.deck_yaml == "title: H2\n"
    assert reopened.progress == {"stage": "done"}
    assert store2.delete("sqlite-job-001") is True
    assert store2.get("sqlite-job-001") is None
    store2.close()


# ---------------------------------------------------------------------------
# 3. End-to-end job lifecycle + CLI parity on all 4 compute endpoints
# ---------------------------------------------------------------------------


def test_calculations_endpoint_and_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_scf_deck(1.401)
    deck_yaml = deck.to_yaml()

    # Run via CLI (`python -m phatpsy <yaml> --json-stdout`) for exact CLI parity
    deck_file = tmp_path / "h2.yaml"
    deck_file.write_text(deck_yaml, encoding="utf-8")
    cli_out = subprocess.check_output(
        [sys.executable, "-m", "phatpsy", str(deck_file), "--json-stdout"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    cli_json = json.loads(cli_out)

    store = SQLiteJobStore(tmp_path / "jobs.db")
    try:
        app = create_app(job_store=store, data_dir=tmp_path)
        client = TestClient(app)

        r_sub = client.post("/api/v1/calculations", json={"deck": deck_yaml})
        assert r_sub.status_code == 202
        sub = r_sub.json()
        assert set(sub.keys()) == {"job_id", "status_url", "created_at"}
        assert sub["status_url"] == f"/api/v1/jobs/{sub['job_id']}"

        r_job = client.get(sub["status_url"])
        assert r_job.status_code == 200
        job = r_job.json()
        assert job["status"] == "done"
        assert job["result_url"] == sub["status_url"]
        assert job["result"] is not None
        assert job["result"]["total_energy"] == pytest.approx(cli_json["total_energy"], abs=1e-10)
        assert job["result"]["provenance"]["method"] == "phatpsy_scf (legacy)"
        assert job["result"]["provenance"]["engine_version"] == ENGINE_VERSION
        assert job["result"]["provenance"]["deck_hash"].startswith("sha256:")
        assert (tmp_path / "results" / f"{sub['job_id']}.json").is_file()

        # List jobs and delete finished job (cleans up on-disk result file too)
        r_list = client.get("/api/v1/jobs")
        assert r_list.status_code == 200
        assert r_list.json()["count"] == 1

        r_del = client.delete(sub["status_url"])
        assert r_del.status_code == 200
        assert r_del.json()["action"] == "deleted"
        assert not (tmp_path / "results" / f"{sub['job_id']}.json").exists()
        assert client.get(sub["status_url"]).status_code == 404
    finally:
        store.close()


def test_vb_endpoint_cli_parity_and_cube_export(tmp_path: Path) -> None:
    deck = _h2_sz_vb_deck(1.401)
    direct = run_localized_vb(deck, quiet=True)

    store = SQLiteJobStore(tmp_path / "jobs.db")
    try:
        client = TestClient(create_app(job_store=store, data_dir=tmp_path))
        r_sub = client.post(
            "/api/v1/vb",
            json={"deck": deck.to_yaml(), "cube": True},
        )
        assert r_sub.status_code == 202
        sub = r_sub.json()
        assert set(sub.keys()) == {"job_id", "status_url", "created_at"}

        job = client.get(sub["status_url"]).json()
        assert job["status"] == "done"
        assert job["result"]["total_energy"] == pytest.approx(direct["total_energy"], abs=1e-10)
        assert job["result"]["provenance"]["method"] == "localized_vb"
        assert job["result"]["cube_file"] == f"results/{sub['job_id']}.cube"
        assert (tmp_path / "results" / f"{sub['job_id']}.cube").is_file()
    finally:
        store.close()


def test_scan_endpoint_and_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_scf_deck(1.401)
    direct = scan_1d(deck, ("bond", 0, 1), [1.4, 1.6], warm_restart=True, quiet=True)

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/scan",
        json={"deck": deck.to_yaml(), "bond": "0,1", "range": "1.4:1.6:0.2"},
    )
    assert r_sub.status_code == 202
    sub = r_sub.json()
    assert set(sub.keys()) == {"job_id", "status_url", "created_at"}

    job = client.get(sub["status_url"]).json()
    assert job["status"] == "done"
    assert job["result"]["total_energy"] == pytest.approx(direct.min_energy, abs=1e-10)
    assert job["result"]["provenance"]["method"] == "phatpsy_scf (legacy)"


def test_opt_endpoint_and_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_scf_deck(1.45)
    direct = optimize_geometry(deck, max_steps=6, grad_tol=1e-3, energy_tol=1e-5, warm_restart=True)

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/opt",
        json={"deck": deck.to_yaml(), "max_steps": 6, "grad_tol": 1e-3, "energy_tol": 1e-5},
    )
    assert r_sub.status_code == 202
    sub = r_sub.json()
    assert set(sub.keys()) == {"job_id", "status_url", "created_at"}

    job = client.get(sub["status_url"]).json()
    assert job["status"] == "done"
    assert job["result"]["total_energy"] == pytest.approx(direct.final_energy, abs=1e-10)
    assert job["result"]["provenance"]["method"] == "phatpsy_scf (legacy)"
    assert "optimized_deck" in job["result"]


# ---------------------------------------------------------------------------
# 4. Cancellation semantics (queued + running)
# ---------------------------------------------------------------------------


def test_cancellation_queued_and_running(tmp_path: Path) -> None:
    store = InMemoryJobStore()
    app = create_app(job_store=store, data_dir=tmp_path)
    mgr: JobManager = app.state.job_manager
    client = TestClient(app)

    # Case A: Queued job -> DELETE removes it before execution starts
    queued = JobRecord(
        job_id="queued-cancel-1",
        endpoint="/api/v1/calculations",
        status="queued",
        created_at="2026-12-04T00:00:00Z",
        deck_yaml="title: queued\n",
        deck_hash="sha256:0000000000000001",
    )
    store.create(queued)
    r_del_q = client.delete("/api/v1/jobs/queued-cancel-1")
    assert r_del_q.status_code == 200
    assert r_del_q.json()["action"] == "deleted"
    assert store.get("queued-cancel-1") is None

    # Attempting to execute the cancelled queued job is a no-op
    called = {"flag": False}

    def _never_run(_jid: str):
        called["flag"] = True
        return {"total_energy": -1.0}

    mgr.execute("queued-cancel-1", _never_run)
    assert called["flag"] is False

    # Case B: Running job -> DELETE marks cancelled and discards result on completion
    started = threading.Event()
    release = threading.Event()
    running = JobRecord(
        job_id="running-cancel-1",
        endpoint="/api/v1/calculations",
        status="queued",
        created_at="2026-12-04T00:00:00Z",
        deck_yaml="title: running\n",
        deck_hash="sha256:0000000000000002",
    )
    store.create(running)

    def _slow_runner(_jid: str):
        started.set()
        release.wait(timeout=5.0)
        return {"total_energy": -1.0725}

    worker = threading.Thread(target=mgr.execute, args=("running-cancel-1", _slow_runner))
    worker.start()
    assert started.wait(timeout=5.0)

    r_del_r = client.delete("/api/v1/jobs/running-cancel-1")
    assert r_del_r.status_code == 200
    assert r_del_r.json()["action"] == "cancelled"
    assert r_del_r.json()["status"] == "cancelled"

    release.set()
    worker.join(timeout=5.0)

    r_after = client.get("/api/v1/jobs/running-cancel-1")
    assert r_after.status_code == 200
    after = r_after.json()
    assert after["status"] == "cancelled"
    assert after["result"] is None
    assert after["result_url"] is None
    assert not (tmp_path / "results" / "running-cancel-1.json").exists()


# ---------------------------------------------------------------------------
# 5. Error contract: failed job carries `error`; 422 names offending field
# ---------------------------------------------------------------------------


def test_failed_job_error_and_422_validation() -> None:
    client = TestClient(create_app())

    # 422 on bad deck names field
    r_bad_deck = client.post(
        "/api/v1/calculations",
        json={"deck": {"geometry": [{"xyz": [0.0, 0.0, 0.0]}]}},
    )
    assert r_bad_deck.status_code == 422
    assert r_bad_deck.json()["error"]["code"] == "INVALID_DECK"
    assert r_bad_deck.json()["error"]["field"]

    # 422 on missing scan coordinate names field='bond'
    r_bad_scan = client.post(
        "/api/v1/scan",
        json={"deck": _h2_dzp_scf_deck().to_yaml(), "range": "1.4:1.6:0.1"},
    )
    assert r_bad_scan.status_code == 422
    assert r_bad_scan.json()["error"]["code"] == "MISSING_COORDINATE"
    assert r_bad_scan.json()["error"]["field"] == "bond"

    # Retired masked_vb wavefunction='covalent' fails loudly with NotImplementedError
    r_sub = client.post(
        "/api/v1/vb",
        json={
            "deck": _h2_sz_vb_deck().to_yaml(),
            "method": "masked_vb",
            "wavefunction": "covalent",
        },
    )
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "failed"
    assert job["error"] is not None
    assert job["error"]["code"] == "NOTIMPLEMENTEDERROR"
    assert job["result"] is None
