"""Stage 5 REST API tests: Phase-2 builders (VB builder + chemisorption builder), auth seam, and exact 25-route OpenAPI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.responses import APIError
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.assembler import BOHR_PER_ANGSTROM, HybridAssembler
from phatpsy.schema import CalculationDeck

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


def _single_thread_env() -> dict:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env


# ---------------------------------------------------------------------------
# 1. Assembler HTML route + Phase-2 builder panels in console HTML
# ---------------------------------------------------------------------------


def test_console_assembler_route_and_builder_panels(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        # GET /console/assembler returns interactive Three.js assembler HTML
        asm_resp = client.get("/console/assembler?root=C&hybridization=sp3")
        assert asm_resp.status_code == 200
        assert "text/html" in asm_resp.headers.get("content-type", "")
        html = asm_resp.text
        for marker in (
            "Molecular Assembler",
            "INITIAL_STATE",
            "btn-cap-all",
            "btn-download-yaml",
            "attach-modal",
            "downloadDeckYAML",
        ):
            assert marker in html, f"Missing marker {marker!r} in /console/assembler HTML"

        # Invalid hybridization returns 422
        bad = client.get("/console/assembler?root=C&hybridization=not_a_hybrid")
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "ASSEMBLE_FAILED"

        # Console index.html carries both Phase-2 builder panels and file import fallback
        idx = client.get("/")
        assert idx.status_code == 200
        for elem_id in (
            'id="vb-builder-panel"',
            'id="assembler-iframe"',
            'id="vb-export-btn"',
            'id="vb-quickstart-btn"',
            'id="slab-builder-panel"',
            'id="slab-build-btn"',
            'id="slab-run-chemisorption-btn"',
            'id="deck-file-input"',
        ):
            assert elem_id in idx.text, f"Missing {elem_id} in console index.html"


# ---------------------------------------------------------------------------
# 2. VB builder session end-to-end: nodes -> /assemble -> matches page YAML -> /convert -> /vb == CLI
# ---------------------------------------------------------------------------


def test_vb_builder_session_export_matches_page_yaml_and_cli_api_parity(tmp_path: Path) -> None:
    # Build a recorded H2O structure in the exact shape generate_assembler_html holds in `state`
    ref_asm = HybridAssembler(root="O", hybridization="sp3_bent")
    ref_asm.cap_all("H")

    state_nodes = []
    for node in ref_asm.nodes.values():
        pos_ang = (node.position / BOHR_PER_ANGSTROM).tolist()
        state_nodes.append(
            {
                "id": node.id,
                "element": node.element,
                "position": pos_ang,
                "xyz": [c * BOHR_PER_ANGSTROM for c in pos_ang],
                "hybridization": node.hybridization,
                "slots": [
                    {
                        "index": s.index,
                        "slot_type": s.slot_type.value,
                        "direction": s.direction.tolist(),
                        "target_atom_id": s.target_atom_id,
                        "target_slot_index": s.target_slot_index,
                        "bond_order": s.bond_order,
                        "placeholder_pos": (
                            (s.placeholder_pos / BOHR_PER_ANGSTROM).tolist()
                            if s.placeholder_pos is not None
                            else None
                        ),
                    }
                    for s in node.slots
                ],
            }
        )
    state_bonds = [
        {"a1": a1, "s1": s1, "a2": a2, "s2": s2, "order": order}
        for (a1, s1, a2, s2, order) in ref_asm.bonds
    ]

    # Page's own downloadDeckYAML() formula (visualizer.py:7222): pos_ang * 1.88972612
    page_yaml_atoms = [
        (n["element"], [round(c * 1.88972612, 6) for c in n["position"]])
        for n in state_nodes
    ]

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        # 1) Export built structure via POST /api/v1/assemble
        asm_res = client.post(
            "/api/v1/assemble",
            json={
                "root": "O",
                "hybridization": "sp3_bent",
                "cap": None,
                "localized_vb": True,
                "basis": "SZ",
                "nodes": state_nodes,
                "bonds": state_bonds,
            },
        )
        assert asm_res.status_code == 200, asm_res.text
        asm_body = asm_res.json()
        assert asm_body["num_atoms"] == 3
        deck_yaml = asm_body["yaml"]

        # 2) Verify /assemble-exported deck matches page's downloadDeckYAML() within 1e-6 Bohr
        exported_deck = CalculationDeck.from_yaml(deck_yaml)
        assert len(exported_deck.geometry) == len(page_yaml_atoms)
        for atom, (exp_elem, exp_xyz) in zip(exported_deck.geometry, page_yaml_atoms):
            assert atom.element == exp_elem
            for c_got, c_exp in zip(atom.xyz, exp_xyz):
                assert c_got == pytest.approx(c_exp, abs=1e-6)

        # 3) Validate via POST /api/v1/convert
        conv = client.post(
            "/api/v1/convert",
            json={"deck": deck_yaml, "input_format": "yaml", "target_format": "json"},
        )
        assert conv.status_code == 200

        # 4) Run through POST /api/v1/vb to completion
        vb_sub = client.post("/api/v1/vb", json={"deck": deck_yaml})
        assert vb_sub.status_code == 202
        vb_done = _poll_job(client, vb_sub.json()["job_id"])
        assert vb_done["status"] == "done", f"VB job failed: {vb_done.get('error')}"
        api_energy = float(vb_done["result"]["total_energy"])

    # 5) Reproduce with CLI `phatpsy vb <deck.yaml> --json-stdout` and assert parity
    deck_file = tmp_path / "h2o_built.yaml"
    deck_file.write_text(deck_yaml, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "phatpsy", "vb", str(deck_file), "--json-stdout"],
        cwd=str(REPO_ROOT),
        env=_single_thread_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(proc.stdout)
    cli_energy = float(cli_payload["total_energy"])
    assert api_energy == pytest.approx(cli_energy, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. Quick-start path (root / hybridization / cap) remains backwards-compatible
# ---------------------------------------------------------------------------


def test_assemble_quick_start_path_unchanged(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/assemble",
            json={"root": "C", "hybridization": "sp3", "cap": "H", "localized_vb": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["num_atoms"] == 5
        assert body["provenance"]["method"] == "localized_vb"
        assert "yaml" in body


# ---------------------------------------------------------------------------
# 4. Chemisorption builder: matches `phatpsy supercell` + runs /chemisorption
# ---------------------------------------------------------------------------


def test_chemisorption_builder_matches_cli_supercell_and_runs_chemisorption(
    tmp_path: Path,
) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        # 1) Build Ni(100) slab + CO adsorbate via POST /api/v1/supercell
        sc_resp = client.post(
            "/api/v1/supercell",
            json={
                "element": "Ni",
                "crystal": "fcc",
                "miller": "1,0,0",
                "layers": 2,
                "repeat": "1,1",
                "vacuum": 15.0,
                "fixed_layers": 1,
                "adsorbate": "CO",
                "site": "top",
                "height": 3.5,
                "tilt": 0.0,
                "basis": "SZ",
                "output_format": "yaml",
            },
        )
        assert sc_resp.status_code == 200, sc_resp.text
        api_yaml = sc_resp.json()["content"]
        api_deck = CalculationDeck.from_yaml(api_yaml)

        # 2) Build the exact same slab via CLI `phatpsy supercell` and compare field-wise
        cli_out = tmp_path / "cli_ni100_co.yaml"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "phatpsy",
                "supercell",
                "--element",
                "Ni",
                "--crystal",
                "fcc",
                "--miller",
                "1,0,0",
                "--layers",
                "2",
                "--repeat",
                "1,1",
                "--vacuum",
                "15.0",
                "--fixed-layers",
                "1",
                "--adsorbate",
                "CO",
                "--site",
                "top",
                "--height",
                "3.5",
                "--tilt",
                "0.0",
                "--basis",
                "SZ",
                "-o",
                str(cli_out),
            ],
            cwd=str(REPO_ROOT),
            env=_single_thread_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        cli_deck = CalculationDeck.from_yaml(cli_out)

        assert len(api_deck.geometry) == len(cli_deck.geometry)
        for a_api, a_cli in zip(api_deck.geometry, cli_deck.geometry):
            assert a_api.element == a_cli.element
            assert a_api.spin == a_cli.spin
            assert a_api.fixed == a_cli.fixed
            for c1, c2 in zip(a_api.xyz, a_cli.xyz):
                assert c1 == pytest.approx(c2, abs=1e-6)

        # 3) Run POST /api/v1/chemisorption (mode=energy) on the built deck
        chem_sub = client.post(
            "/api/v1/chemisorption",
            json={
                "deck": api_yaml,
                "mode": "energy",
                "site": "top",
                "lattice": 4.71,
            },
        )
        assert chem_sub.status_code == 202
        chem_done = _poll_job(client, chem_sub.json()["job_id"])
        assert chem_done["status"] == "done", f"Chemisorption failed: {chem_done.get('error')}"
        assert chem_done["result"]["mode"] == "energy"


# ---------------------------------------------------------------------------
# 5. OpenAPI unchanged (exact 25 routes) + require_principal on console routes
# ---------------------------------------------------------------------------


def test_openapi_unchanged_exact_25_and_console_auth_seam(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))

    # Exact 25-route OpenAPI check
    with TestClient(app) as client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        paths = resp.json()["paths"]
        assert set(paths.keys()) == EXPECTED_OPENAPI_PATHS
        assert "/console/viewer" not in paths
        assert "/console/assembler" not in paths
        route_ops = [
            (method.upper(), path)
            for path, methods in paths.items()
            for method in methods.keys()
        ]
        assert len(route_ops) == 30

    # Assert require_principal dependency is attached to both console server routes
    console_routes = {
        getattr(r, "path", None): r
        for r in app.routes
        if getattr(r, "path", None) in ("/console/viewer", "/console/assembler")
    }
    assert set(console_routes.keys()) == {"/console/viewer", "/console/assembler"}
    for path, route in console_routes.items():
        dep_calls = [d.call for d in route.dependant.dependencies]
        assert require_principal in dep_calls, f"{path} missing require_principal dependency"

    # Also verify a rejecting AuthProvider blocks both console server routes with 401
    class RejectingAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            raise APIError(status_code=401, code="UNAUTHORIZED", message="Auth required.")

    locked_app = create_app(
        job_store=SQLiteJobStore(tmp_path / "locked.db"),
        auth_provider=RejectingAuthProvider(),
    )
    with TestClient(locked_app) as locked_client:
        assert locked_client.get("/console/assembler").status_code == 401
        assert (
            locked_client.post("/console/viewer", json={"deck": "title: x\n"}).status_code == 401
        )
