"""Stage 4 REST API tests: Phase 1 test console, validate flow, viewers, downloads, CLI reproduction, and exact 25-route OpenAPI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.builder import build_diatomic
from phatpsy.schema import CalculationDeck, ControlConfig

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_OPENAPI_PATHS = {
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
    # 3 Stage 2 job routes (GET /jobs, GET /jobs/{job_id}, DELETE /jobs/{job_id})
    "/api/v1/jobs",
    "/api/v1/jobs/{job_id}",
    # 4 Stage 2 compute routes
    "/api/v1/calculations",
    "/api/v1/vb",
    "/api/v1/scan",
    "/api/v1/opt",
    # 9 Stage 3 compute routes
    "/api/v1/neb",
    "/api/v1/md",
    "/api/v1/freq",
    "/api/v1/irc",
    "/api/v1/dimer",
    "/api/v1/eom",
    "/api/v1/chemisorption",
    "/api/v1/cube",
    "/api/v1/decompose",
    # 4 Spectator-atom library paths (5 operations)
    "/api/v1/spectator-library",
    "/api/v1/spectator-library/match",
    "/api/v1/spectator-library/{entry_id}",
    "/api/v1/jobs/{job_id}/export-spectator",
}


def _h2_dzp_yaml(bond_length: float = 1.401) -> str:
    deck = build_diatomic(
        "H",
        "H",
        bond_length,
        basis="DZP",
        spins=["up", "down"],
        net_spin=0,
        units="bohr",
        title=f"H2 DZP R={bond_length}",
    )
    return deck.to_yaml()


def _h2_sz_vb_yaml(bond_length: float = 1.401) -> str:
    ctrl = ControlConfig.localized_vb(basis="SZ")
    deck = build_diatomic(
        "H",
        "H",
        bond_length,
        basis="SZ",
        control=ctrl,
        spin_unrestricted=False,
        net_spin=0,
        units="bohr",
        title="H2 SZ VB",
    )
    return deck.to_yaml()


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 60.0) -> dict:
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
# 1. Console HTML & static JS load
# ---------------------------------------------------------------------------


def test_console_page_and_static_assets_load(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        html = resp.text
        for required_id in (
            'id="deck-editor"',
            'id="examples-select"',
            'id="validate-deck-btn"',
            'id="preview-structure-btn"',
            'id="endpoint-select"',
            'id="run-job-btn"',
            'id="download-json-btn"',
            'id="download-yaml-btn"',
            'id="structure-viewer"',
            'id="grid-viewer"',
            "/static/console.js",
        ):
            assert required_id in html, f"Missing {required_id} in console index.html"

        js_resp = client.get("/static/console.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers.get("content-type", "")
        assert "COMPUTE_ENDPOINTS" in js_resp.text


# ---------------------------------------------------------------------------
# 2. OpenAPI schema stays at exact 25 routes (no new /api/v1 routes)
# ---------------------------------------------------------------------------


def test_openapi_unchanged_exact_25_routes(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        paths = resp.json()["paths"]
        assert set(paths.keys()) == EXPECTED_OPENAPI_PATHS
        assert "/" not in paths
        assert "/console/viewer" not in paths
        assert "/static" not in paths

        route_ops = [
            (method.upper(), path)
            for path, methods in paths.items()
            for method in methods.keys()
        ]
        assert len(route_ops) == 30


# ---------------------------------------------------------------------------
# 3. Validate flow (200 valid / 422 invalid naming field) + Structure viewer
# ---------------------------------------------------------------------------


def test_console_validate_flow_and_structure_viewer(tmp_path: Path) -> None:
    n2_yaml = (REPO_ROOT / "examples" / "n2.yaml").read_text(encoding="utf-8")
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        # Valid deck -> 200 via console's exact /api/v1/convert validate request
        ok = client.post(
            "/api/v1/convert",
            json={"deck": n2_yaml, "input_format": "yaml", "target_format": "json"},
        )
        assert ok.status_code == 200
        ok_body = ok.json()
        assert ok_body["target_format"] == "json"
        assert "provenance" in ok_body

        # Invalid deck -> 422 naming offending field
        bad_yaml = "title: broken\ngeometry: not-a-list\n"
        bad = client.post(
            "/api/v1/convert",
            json={"deck": bad_yaml, "input_format": "yaml", "target_format": "json"},
        )
        assert bad.status_code == 422
        bad_body = bad.json()
        assert bad_body["error"]["code"] == "INVALID_DECK"
        assert bad_body["error"]["field"]

        # Structure viewer -> 200 HTML from visualize_deck
        viewer = client.post(
            "/console/viewer",
            json={"deck": n2_yaml, "input_format": "yaml"},
        )
        assert viewer.status_code == 200
        assert "text/html" in viewer.headers.get("content-type", "")
        assert "<!DOCTYPE html>" in viewer.text or "<html" in viewer.text.lower()
        assert "three" in viewer.text.lower()

        # Invalid deck to structure viewer -> 422
        bad_viewer = client.post(
            "/console/viewer",
            json={"deck": bad_yaml, "input_format": "yaml"},
        )
        assert bad_viewer.status_code == 422


# ---------------------------------------------------------------------------
# 4. End-to-end console run: submit -> poll -> JSON & YAML downloads -> CLI reproduction
# ---------------------------------------------------------------------------


def test_console_end_to_end_run_downloads_and_cli_reproduction(tmp_path: Path) -> None:
    h2_yaml = _h2_dzp_yaml(1.401)
    deck_file = tmp_path / "h2_console.yaml"
    deck_file.write_text(h2_yaml, encoding="utf-8")

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        # Exact payload built by console.js for POST /api/v1/calculations
        submit = client.post("/api/v1/calculations", json={"deck": h2_yaml})
        assert submit.status_code == 202
        job_id = submit.json()["job_id"]

        # Poll to completion
        done = _poll_job(client, job_id)
        assert done["status"] == "done", f"Job failed: {done.get('error')}"
        api_energy = float(done["result"]["total_energy"])
        assert "provenance" in done

        # Download Result YAML via Stage 1 content-negotiation contract
        yaml_resp = client.get(f"/api/v1/jobs/{job_id}?format=yaml")
        assert yaml_resp.status_code == 200
        assert "yaml" in yaml_resp.headers.get("content-type", "")
        parsed_yaml = yaml.safe_load(yaml_resp.text)
        assert parsed_yaml["job_id"] == job_id
        assert parsed_yaml["result"]["total_energy"] == pytest.approx(api_energy, abs=1e-12)

    # Reproduce the shown console request from the CLI (`phatpsy deck.yaml --json-stdout`)
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "phatpsy", str(deck_file), "--json-stdout"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(proc.stdout)
    cli_energy = float(cli_payload["total_energy"])
    assert api_energy == pytest.approx(cli_energy, abs=1e-10)


# ---------------------------------------------------------------------------
# 5. Coverage of all 25 §1 endpoints + grid viewer HTML from /cube
# ---------------------------------------------------------------------------


def test_console_covers_all_25_endpoints_and_grid_viewer(tmp_path: Path) -> None:
    js_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "console.js").read_text(
        encoding="utf-8"
    )
    # Every §1 endpoint path (with template param normalized) must be wired in console.js
    required_js_paths = [
        "/api/v1/health",
        "/api/v1/version",
        "/api/v1/elements",
        "/api/v1/examples",
        "/api/v1/convert",
        "/api/v1/build",
        "/api/v1/supercell",
        "/api/v1/assemble",
        "/api/v1/jobs",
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
    ]
    for path in required_js_paths:
        assert path in js_text, f"Endpoint {path} not wired in console.js"
    # Element detail + job detail + job delete + YAML download also wired
    assert "/api/v1/elements/" in js_text
    assert "/api/v1/jobs/" in js_text
    assert 'method: "DELETE"' in js_text
    assert "?format=yaml" in js_text

    # Exercise sync endpoints + job list/delete + /cube viewer_html against TestClient
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/version").status_code == 200
        assert client.get("/api/v1/elements").status_code == 200
        assert client.get("/api/v1/elements/H").status_code == 200
        examples = client.get("/api/v1/examples")
        assert examples.status_code == 200
        assert len(examples.json()["examples"]) > 0

        # Build (from XYZ), supercell (slab), and assemble (HybridAssembler) sync console requests
        build_resp = client.post(
            "/api/v1/build",
            json={
                "xyz": "2\nH2\nH 0 0 0\nH 0 0 0.74",
                "basis": "DZP",
                "spins": "up,down",
                "net_spin": 0,
                "localized_vb": False,
            },
        )
        assert build_resp.status_code == 200
        assert "yaml" in build_resp.json()

        sc_resp = client.post(
            "/api/v1/supercell",
            json={"element": "Ni", "miller": "1,0,0", "layers": 1, "repeat": "1,1", "basis": "SZ"},
        )
        assert sc_resp.status_code == 200

        asm_resp = client.post(
            "/api/v1/assemble",
            json={"root": "C", "hybridization": "sp3", "cap": "H", "localized_vb": True},
        )
        assert asm_resp.status_code == 200

        # /cube compute job -> returns viewer_html (visualize_grid) for #grid-viewer iframe
        cube_submit = client.post(
            "/api/v1/cube",
            json={
                "deck": _h2_sz_vb_yaml(),
                "density": True,
                "spacing": 0.8,
                "padding": 2.0,
                "view": True,
            },
        )
        assert cube_submit.status_code == 202
        cube_id = cube_submit.json()["job_id"]
        cube_done = _poll_job(client, cube_id)
        assert cube_done["status"] == "done", f"/cube failed: {cube_done.get('error')}"
        assert "viewer_html" in cube_done["result"]
        assert "three" in cube_done["result"]["viewer_html"].lower()

        # Jobs list + delete
        jobs_list = client.get("/api/v1/jobs")
        assert jobs_list.status_code == 200
        assert any(j["job_id"] == cube_id for j in jobs_list.json()["jobs"])
        del_resp = client.delete(f"/api/v1/jobs/{cube_id}")
        assert del_resp.status_code == 200
