"""Stage 6 REST API tests: output visualization, PES plot wiring, job history re-run, OpenAPI docs drift, and exact-25 routes."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.auth import require_principal
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.builder import build_diatomic
from phatpsy.schema import ControlConfig

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_OPENAPI_PATHS = {
    "/api/v1/health",
    "/api/v1/version",
    "/api/v1/elements",
    "/api/v1/elements/{symbol}",
    "/api/v1/examples",
    "/api/v1/convert",
    "/api/v1/build",
    "/api/v1/supercell",
    "/api/v1/assemble",
    "/api/v1/jobs",
    "/api/v1/jobs/{job_id}",
    "/api/v1/calculations",
    "/api/v1/vb",
    "/api/v1/scan",
    "/api/v1/opt",
    "/api/v1/neb",
    "/api/v1/md",
    "/api/v1/freq",
    "/api/v1/irc",
    "/api/v1/dimer",
    "/api/v1/eom",
    "/api/v1/chemisorption",
    "/api/v1/cube",
    "/api/v1/decompose",
    "/api/v1/spectator-library",
    "/api/v1/spectator-library/match",
    "/api/v1/spectator-library/{entry_id}",
    "/api/v1/jobs/{job_id}/export-spectator",
}


def _h2_dzp_yaml(bond_length: float = 1.401) -> str:
    return build_diatomic(
        "H",
        "H",
        bond_length,
        basis="DZP",
        spins=["up", "down"],
        net_spin=0,
        units="bohr",
        title=f"H2 DZP R={bond_length}",
    ).to_yaml()


def _h2_sz_vb_yaml(bond_length: float = 1.401) -> str:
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
        title="H2 SZ VB",
    ).to_yaml()


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


# ---------------------------------------------------------------------------
# 1. Output visualization: all four existing visualizer.py generators via /console/job-viz
# ---------------------------------------------------------------------------


def test_job_viz_four_generators(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"), data_dir=tmp_path)

    # Confirm require_principal is attached to /console/job-viz
    viz_routes = [r for r in app.routes if getattr(r, "path", None) == "/console/job-viz"]
    assert len(viz_routes) == 1
    assert require_principal in [d.call for d in viz_routes[0].dependant.dependencies]

    with TestClient(app) as client:
        # 1) grid -> visualize_grid (from /api/v1/cube)
        cube_sub = client.post(
            "/api/v1/cube",
            json={"deck": _h2_sz_vb_yaml(), "density": True, "spacing": 0.8, "padding": 2.0},
        )
        assert cube_sub.status_code == 202
        cube_id = cube_sub.json()["job_id"]
        assert _poll_job(client, cube_id)["status"] == "done"
        v_grid = client.get(f"/console/job-viz?job_id={cube_id}&kind=grid")
        assert v_grid.status_code == 200
        assert "text/html" in v_grid.headers.get("content-type", "")
        assert "three" in v_grid.text.lower()

        # 2) pathway -> visualize_pathway (from /api/v1/neb)
        neb_sub = client.post(
            "/api/v1/neb",
            json={
                "initial": _h2_dzp_yaml(1.401),
                "final": _h2_dzp_yaml(1.600),
                "images": 3,
                "max_iter": 2,
            },
        )
        assert neb_sub.status_code == 202
        neb_id = neb_sub.json()["job_id"]
        assert _poll_job(client, neb_id)["status"] == "done"
        v_path = client.get(f"/console/job-viz?job_id={neb_id}&kind=pathway")
        assert v_path.status_code == 200
        assert "NEB Reaction Pathway" in v_path.text
        assert "three" in v_path.text.lower()

        # 3) trajectory -> visualize_trajectory (from /api/v1/md)
        md_sub = client.post(
            "/api/v1/md",
            json={"deck": _h2_dzp_yaml(1.401), "steps": 2, "dt": 0.5, "thermostat": "nve"},
        )
        assert md_sub.status_code == 202
        md_id = md_sub.json()["job_id"]
        assert _poll_job(client, md_id)["status"] == "done"
        v_traj = client.get(f"/console/job-viz?job_id={md_id}&kind=trajectory")
        assert v_traj.status_code == 200
        assert "BOMD Trajectory" in v_traj.text
        assert "three" in v_traj.text.lower()

        # 4) vibrations -> visualize_vibrations (from /api/v1/freq)
        freq_sub = client.post(
            "/api/v1/freq",
            json={"deck": _h2_dzp_yaml(1.401), "method": "forward", "step": 0.01},
        )
        assert freq_sub.status_code == 202
        freq_id = freq_sub.json()["job_id"]
        assert _poll_job(client, freq_id)["status"] == "done"
        v_vib = client.get(f"/console/job-viz?job_id={freq_id}&kind=vibrations")
        assert v_vib.status_code == 200
        assert "Normal Mode" in v_vib.text
        assert "three" in v_vib.text.lower()

        # Error handling: invalid kind -> 422, missing job -> 404
        assert client.get(f"/console/job-viz?job_id={freq_id}&kind=bogus").status_code == 422
        assert client.get("/console/job-viz?job_id=doesnotexist&kind=grid").status_code == 404


# ---------------------------------------------------------------------------
# 2. PES curve client-side plot wiring (no visualizer.py scan generator exists)
# ---------------------------------------------------------------------------


def test_pes_scan_result_and_console_plot_wiring(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"), data_dir=tmp_path)
    with TestClient(app) as client:
        sub = client.post(
            "/api/v1/scan",
            json={"deck": _h2_dzp_yaml(1.401), "bond": "0,1", "range": "1.4:1.6:0.2"},
        )
        assert sub.status_code == 202
        done = _poll_job(client, sub.json()["job_id"])
        assert done["status"] == "done"
        res = done["result"]
        for field in ("coordinate_name", "values", "energies", "min_value", "min_energy"):
            assert field in res, f"Missing {field} in /scan result"
        assert len(res["values"]) == 2
        assert len(res["energies"]) == 2

    js_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "console.js").read_text(
        encoding="utf-8"
    )
    html_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "index.html").read_text(
        encoding="utf-8"
    )
    for token in (
        "renderPesPlot",
        "result.values",
        "result.energies",
        "result.coordinate_name",
        "result.min_energy",
        "result.values1",
        "result.values2",
    ):
        assert token in js_text, f"Missing {token!r} in console.js PES plotter"
    assert 'id="pes-plot-container"' in html_text
    assert 'id="pes-plot-svg"' in html_text


# ---------------------------------------------------------------------------
# 3. Job history, SQLite request_json migration, and one-click re-run (single + multi-deck)
# ---------------------------------------------------------------------------


def test_job_history_and_rerun_single_and_multi_deck(tmp_path: Path) -> None:
    # 1) Verify SQLiteJobStore migrates an existing pre-Stage-6 database lacking request_json
    db_path = tmp_path / "legacy_jobs.db"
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
        """
        INSERT INTO jobs (job_id, endpoint, status, created_at, deck_yaml, deck_hash)
        VALUES ('oldjob1', '/api/v1/calculations', 'done', '2026-12-05T00:00:00Z', 'title: old\n', 'sha256:abc')
        """
    )
    conn.commit()
    conn.close()

    store = SQLiteJobStore(db_path)
    migrated_old = store.get("oldjob1")
    assert migrated_old is not None
    assert migrated_old.request_json is None

    app = create_app(job_store=store, data_dir=tmp_path)
    with TestClient(app) as client:
        # 2) Single-deck /calculations submit -> history -> re-run -> exact same total_energy
        sub1 = client.post("/api/v1/calculations", json={"deck": _h2_dzp_yaml(1.401)})
        assert sub1.status_code == 202
        id1 = sub1.json()["job_id"]
        done1 = _poll_job(client, id1)
        assert done1["status"] == "done"

        hist = client.get("/api/v1/jobs").json()["jobs"]
        entry1 = next(j for j in hist if j["job_id"] == id1)
        assert entry1["deck_yaml"]
        assert entry1["request_json"] is not None

        rerun1 = client.post(entry1["endpoint"], json=entry1["request_json"])
        assert rerun1.status_code == 202
        done1_re = _poll_job(client, rerun1.json()["job_id"])
        assert done1_re["status"] == "done"
        assert done1_re["result"]["total_energy"] == pytest.approx(
            done1["result"]["total_energy"], abs=1e-10
        )

        # 3) Multi-deck /neb submit -> history -> re-run -> exact same energies_hartree
        neb_sub = client.post(
            "/api/v1/neb",
            json={
                "initial": _h2_dzp_yaml(1.401),
                "final": _h2_dzp_yaml(1.600),
                "images": 3,
                "max_iter": 2,
            },
        )
        assert neb_sub.status_code == 202
        neb_id = neb_sub.json()["job_id"]
        neb_done = _poll_job(client, neb_id)
        assert neb_done["status"] == "done"

        hist2 = client.get("/api/v1/jobs").json()["jobs"]
        neb_entry = next(j for j in hist2 if j["job_id"] == neb_id)
        assert "initial" in neb_entry["request_json"]
        assert "final" in neb_entry["request_json"]

        neb_rerun = client.post(neb_entry["endpoint"], json=neb_entry["request_json"])
        assert neb_rerun.status_code == 202
        neb_done_re = _poll_job(client, neb_rerun.json()["job_id"])
        assert neb_done_re["status"] == "done"
        for e1, e2 in zip(
            neb_done["result"]["energies_hartree"],
            neb_done_re["result"]["energies_hartree"],
        ):
            assert e2 == pytest.approx(e1, abs=1e-8)


# ---------------------------------------------------------------------------
# 4. Docs reference matches live OpenAPI schema + exact-25 route set unchanged
# ---------------------------------------------------------------------------


def test_docs_reference_matches_live_openapi_and_exact_25_routes(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()

    paths = schema["paths"]
    assert set(paths.keys()) == EXPECTED_OPENAPI_PATHS
    assert "/console/job-viz" not in paths

    route_ops = [
        (method.upper(), path)
        for path, methods in paths.items()
        for method in methods.keys()
    ]
    assert len(route_ops) == 30

    ref_text = (REPO_ROOT / "docs" / "user" / "api" / "reference.md").read_text(encoding="utf-8")
    components = schema.get("components", {}).get("schemas", {})

    for method, path in route_ops:
        assert f"`{method} {path}`" in ref_text, f"Missing {method} {path} in docs/user/api/reference.md"
        op = paths[path][method.lower()]
        req_schema = (
            op.get("requestBody", {})
            .get("content", {})
            .get("application/json", {})
            .get("schema", {})
        )
        if "$ref" in req_schema:
            req_schema = components.get(req_schema["$ref"].split("/")[-1], {})
        for req_field in req_schema.get("required", []):
            assert f"`{req_field}`" in ref_text, (
                f"Missing required field {req_field!r} for {method} {path} in docs/user/api/reference.md"
            )
