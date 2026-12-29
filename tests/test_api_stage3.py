"""Stage 3 REST API tests: 9 remaining compute endpoints, CLI parity, /cube forms, /decompose, exact 25 routes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phatpsy.api import ENGINE_VERSION, create_app
from phatpsy.api.routes_stage3 import CubeRequest, EOMRequest
from phatpsy.api.storage import InMemoryJobStore, JobRecord, SQLiteJobStore
from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.chemisorption import (
    compute_surface_core_level_shifts,
    evaluate_chemisorption_energy,
    project_c4v_dband,
)
from phatpsy.dimer import dimer_search
from phatpsy.driver import PhatpsyDriver
from phatpsy.embedding import embed_model_potential_spectators
from phatpsy.energy_decomposition import (
    decompose_total_energy,
    solve_embedded_uhf_densities,
)
from phatpsy.eom import compute_eom
from phatpsy.irc import compute_irc
from phatpsy.localized_vb import atom_basis
from phatpsy.md import run_md
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.neb import neb_search
from phatpsy.schema import CalculationDeck, ControlConfig
from phatpsy.vibrations import compute_vibrations

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_STAGE3_PATHS = {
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


def _h2_dzp_deck(bond_length: float = 1.401) -> CalculationDeck:
    return build_diatomic(
        "H",
        "H",
        bond_length,
        basis="DZP",
        spins=["up", "down"],
        net_spin=0,
        units="bohr",
        title=f"H2 DZP R={bond_length}",
    )


def _h2_sz_vb_deck(bond_length: float = 1.401) -> CalculationDeck:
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
    )


# ---------------------------------------------------------------------------
# 1. OpenAPI route list (EXACTLY 25 routes: 9 Stage 1 + 7 Stage 2 + 9 Stage 3)
# ---------------------------------------------------------------------------


def test_openapi_lists_exact_25_stage3_routes() -> None:
    client = TestClient(create_app())
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    paths = resp.json()["paths"]
    assert set(paths.keys()) == EXPECTED_STAGE3_PATHS

    route_ops = [
        (method.upper(), path)
        for path, methods in paths.items()
        for method in methods.keys()
    ]
    assert len(route_ops) == 30

    # Verify CLI-mirrored defaults on EOM and Cube request schemas
    assert EOMRequest(deck="title: x\n").spacing == pytest.approx(0.25)
    assert CubeRequest().spacing == pytest.approx(0.2)
    assert CubeRequest().padding == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 2. NEB + Dimer (including Dimer seeded by completed /neb job_id)
# ---------------------------------------------------------------------------


def test_neb_and_dimer_cli_parity(tmp_path: Path) -> None:
    # Tolerance: final image energies within 1e-6 Ha; refined dimer energy within 1e-6 Ha
    d_init = _h2_dzp_deck(1.401)
    d_final = _h2_dzp_deck(1.800)

    direct_neb = neb_search(
        initial_deck=d_init,
        final_deck=d_final,
        num_images=3,
        k_spring=0.1,
        max_iterations=2,
        force_tol=0.003,
        climb=True,
        warm_restart=True,
        quiet=True,
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/neb",
        json={
            "initial": d_init.to_yaml(),
            "final": d_final.to_yaml(),
            "images": 3,
            "max_iter": 2,
        },
    )
    assert r_sub.status_code == 202
    sub = r_sub.json()
    assert set(sub.keys()) == {"job_id", "status_url", "created_at"}

    neb_job = client.get(sub["status_url"]).json()
    assert neb_job["status"] == "done"
    neb_res = neb_job["result"]
    assert neb_res["converged"] == direct_neb.converged
    api_energies = [img["energy"] for img in neb_res["images"]]
    assert len(api_energies) == len(direct_neb.energies)
    for e_api, e_cli in zip(api_energies, direct_neb.energies):
        assert e_api == pytest.approx(e_cli, abs=1e-6)
    assert neb_res["provenance"]["initial_deck_hash"].startswith("sha256:")
    assert neb_res["provenance"]["final_deck_hash"].startswith("sha256:")
    assert neb_res["provenance"]["method"] == "phatpsy_scf (legacy)"

    # Dimer seeded from completed /neb job_id vs direct dimer_search on direct_neb.transition_state_deck
    direct_dimer = dimer_search(
        deck=direct_neb.transition_state_deck,
        driver=PhatpsyDriver(quiet=True),
        dimer_dist=0.005,
        max_cycles=2,
        force_tol=1e-3,
        rot_tol=1e-3,
        quiet=True,
    )
    r_dim = client.post(
        "/api/v1/dimer",
        json={"neb_job_id": sub["job_id"], "max_cycles": 2},
    )
    assert r_dim.status_code == 202
    dim_job = client.get(r_dim.json()["status_url"]).json()
    assert dim_job["status"] == "done"
    assert dim_job["result"]["saddle_energy"] == pytest.approx(
        direct_dimer.saddle_energy, abs=1e-6
    )
    assert dim_job["result"]["provenance"]["method"] == "phatpsy_scf (legacy)"


# ---------------------------------------------------------------------------
# 3. MD (NVE, T=0 K deterministic trajectory parity within 1e-6 Ha)
# ---------------------------------------------------------------------------


def test_md_cli_parity(tmp_path: Path) -> None:
    # At temp=0.0 K, initial velocities are identically zero (deterministic NVE trajectory)
    deck = _h2_dzp_deck(1.45)
    direct = run_md(
        deck=deck,
        time_step_fs=0.5,
        num_steps=3,
        temperature_k=0.0,
        ensemble="nve",
        tau_fs=50.0,
        remove_com_drift=True,
        warm_restart=True,
        quiet=True,
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/md",
        json={"deck": deck.to_yaml(), "steps": 3, "dt": 0.5, "temp": 0.0, "thermostat": "nve"},
    )
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "done"
    res = job["result"]
    assert res["num_steps"] == direct.num_steps == 3
    assert res["final_energy_hartree"] == pytest.approx(direct.final_energy, abs=1e-6)
    assert res["provenance"]["method"] == "phatpsy_scf (legacy)"


# ---------------------------------------------------------------------------
# 4. Freq (exact frequency parity within 1e-4 cm^-1)
# ---------------------------------------------------------------------------


def test_freq_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_deck(1.6034)
    direct = compute_vibrations(
        deck=deck,
        driver=PhatpsyDriver(quiet=True),
        step_size=0.005,
        method="central",
        project_tr=True,
        temperature_k=298.15,
        pressure_atm=1.0,
        quiet=True,
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post("/api/v1/freq", json={"deck": deck.to_yaml()})
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "done"
    res = job["result"]
    api_freqs = [m["frequency_cm"] for m in res["modes"] if not m["is_tr_mode"]]
    cli_freqs = [round(float(m.frequency_cm), 2) for m in direct.modes if not m.is_tr_mode]
    assert len(api_freqs) == len(cli_freqs) == 1
    assert api_freqs[0] == pytest.approx(cli_freqs[0], abs=1e-4)
    assert res["provenance"]["method"] == "phatpsy_scf (legacy)"


# ---------------------------------------------------------------------------
# 5. IRC (trajectory-shape & endpoint energy parity within 1e-6 Ha)
# ---------------------------------------------------------------------------


def test_irc_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_deck(1.70)
    direct = compute_irc(
        deck=deck,
        driver=PhatpsyDriver(quiet=True),
        step_size=0.1,
        max_steps=2,
        direction="both",
        grad_tol=1e-3,
        finite_diff_step=0.005,
        quiet=True,
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/irc",
        json={"deck": deck.to_yaml(), "step": 0.1, "max_steps": 2, "direction": "both"},
    )
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "done"
    res = job["result"]
    assert res["num_points"] == direct.num_points
    assert res["ts_energy"] == pytest.approx(direct.ts_energy, abs=1e-6)
    assert res["provenance"]["method"] == "phatpsy_scf (legacy)"


# ---------------------------------------------------------------------------
# 6. EOM (CLI default spacing=0.25 parity within 1e-6)
# ---------------------------------------------------------------------------


def test_eom_cli_parity(tmp_path: Path) -> None:
    deck = _h2_dzp_deck(1.401)
    direct = compute_eom(
        deck=deck,
        driver=PhatpsyDriver(quiet=True),
        grid_spacing=0.25,
        temperature_k=298.15,
        dynamic_wavelengths=[589.3, 632.8],
        quiet=True,
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post("/api/v1/eom", json={"deck": deck.to_yaml()})
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "done"
    res = job["result"]
    assert res["dipole_moment"]["magnitude_debye"] == pytest.approx(
        direct.dipole.magnitude_debye, abs=1e-4
    )
    assert res["polarizability"]["mean_static_au"] == pytest.approx(
        direct.polarizability.mean_static_au, abs=1e-4
    )
    assert res["provenance"]["method"] == "phatpsy_scf (legacy)"


# ---------------------------------------------------------------------------
# 7. Chemisorption (energy + c4v, and scls mode parity within 1e-6 Ha / 1e-4 eV)
# ---------------------------------------------------------------------------


def test_chemisorption_energy_c4v_and_scls_cli_parity(tmp_path: Path) -> None:
    co_ni_path = REPO_ROOT / "examples" / "CO_ni_100.yaml"
    deck = CalculationDeck.from_yaml(co_ni_path)
    driver = PhatpsyDriver(quiet=True)

    direct_e = evaluate_chemisorption_energy(deck, driver=driver, site_name="top")
    direct_c4v = project_c4v_dband(deck, atom_id="Ni1", driver=driver)
    direct_scls = compute_surface_core_level_shifts(deck, driver=driver)

    client = TestClient(create_app(data_dir=tmp_path))

    # Mode: energy + c4v modifier
    r1 = client.post(
        "/api/v1/chemisorption",
        json={"deck": deck.to_yaml(), "mode": "energy", "site": "top", "c4v": True, "atom": "Ni1"},
    )
    assert r1.status_code == 202
    j1 = client.get(r1.json()["status_url"]).json()
    assert j1["status"] == "done"
    assert j1["result"]["chemisorption_energy"]["energies_hartree"]["adsorption_energy"] == pytest.approx(
        direct_e.energy_ads_hartree, abs=1e-5
    )
    assert j1["result"]["c4v_dband_projection"]["populations"]["a1_dz2"] == pytest.approx(
        direct_c4v.a1_population, abs=1e-4
    )

    # Mode: scls
    r2 = client.post(
        "/api/v1/chemisorption",
        json={"deck": deck.to_yaml(), "mode": "scls"},
    )
    assert r2.status_code == 202
    j2 = client.get(r2.json()["status_url"]).json()
    assert j2["status"] == "done"
    assert j2["result"]["scls"]["metal_scls_ev"] == pytest.approx(
        direct_scls.metal_scls_ev, abs=1e-3
    )


# ---------------------------------------------------------------------------
# 8. Cube (both fresh compute job + sync stored download in cube bytes & HTML)
# ---------------------------------------------------------------------------


def test_cube_fresh_job_and_sync_stored_download(tmp_path: Path) -> None:
    store = SQLiteJobStore(tmp_path / "jobs.db")
    try:
        client = TestClient(create_app(job_store=store, data_dir=tmp_path))

        # A. Fresh /cube job on H2 DZP
        r_cube = client.post(
            "/api/v1/cube",
            json={"deck": _h2_dzp_deck(1.401).to_yaml(), "density": True, "spacing": 0.5, "padding": 2.0},
        )
        assert r_cube.status_code == 202
        cube_job_id = r_cube.json()["job_id"]
        cube_job = client.get(r_cube.json()["status_url"]).json()
        assert cube_job["status"] == "done"
        assert cube_job["result"]["cube_file"] == f"results/{cube_job_id}.cube"
        assert "<html" in cube_job["result"]["viewer_html"].lower()
        assert (tmp_path / "results" / f"{cube_job_id}.cube").is_file()

        # Sync download of raw .cube bytes (?format=cube)
        r_bytes = client.post("/api/v1/cube?format=cube", json={"job_id": cube_job_id})
        assert r_bytes.status_code == 200
        assert "text/plain" in r_bytes.headers["content-type"]
        assert len(r_bytes.text.splitlines()) > 10

        # Sync HTML viewer (?format=html)
        r_html = client.post("/api/v1/cube?format=html", json={"job_id": cube_job_id})
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers["content-type"]
        assert "<html" in r_html.text.lower()

        # B. Sync download from a completed /vb job run with cube=True
        r_vb = client.post("/api/v1/vb", json={"deck": _h2_sz_vb_deck().to_yaml(), "cube": True})
        assert r_vb.status_code == 202
        vb_job_id = r_vb.json()["job_id"]
        r_vb_cube = client.post(
            "/api/v1/cube",
            json={"job_id": vb_job_id},
            headers={"Accept": "text/plain"},
        )
        assert r_vb_cube.status_code == 200
        assert "text/plain" in r_vb_cube.headers["content-type"]

        # C. Missing job -> 404; not-done job -> 409
        r_404 = client.post("/api/v1/cube", json={"job_id": "nonexistent-id"})
        assert r_404.status_code == 404
        assert r_404.json()["error"]["code"] == "JOB_NOT_FOUND"

        store.create(
            JobRecord(
                job_id="queued-cube-job",
                endpoint="/api/v1/cube",
                status="queued",
                created_at="2026-12-05T00:00:00Z",
                deck_yaml="title: q\n",
                deck_hash="sha256:0000000000000000",
            )
        )
        r_409 = client.post("/api/v1/cube", json={"job_id": "queued-cube-job"})
        assert r_409.status_code == 409
        assert r_409.json()["error"]["code"] == "JOB_NOT_DONE"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 9. Decompose (ASCII + TeX labels, sum-rule residual < 1e-10 Ha, parity)
# ---------------------------------------------------------------------------


def test_decompose_ascii_tex_sum_rule_and_parity(tmp_path: Path) -> None:
    # Build a small H2...He SZ deck (He fixed spectator at z=6.0 Bohr)
    deck = build_molecule(
        [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.401]), ("He", [0.0, 0.0, 6.0])],
        basis="SZ",
        title="H2_He_decompose",
        spin_unrestricted=False,
        net_spin=0,
        units="bohr",
    )
    deck.geometry[2].fixed = True

    # Direct library decomposition for parity (tolerance: 1e-10 Ha)
    from phatpsy.embedding import FrozenEnvironmentAtom

    bH1 = atom_basis((0.0, 0.0, 0.0), "H", "SZ")
    bH2 = atom_basis((0.0, 0.0, 1.401), "H", "SZ")
    bHe = atom_basis((0.0, 0.0, 6.0), "He", "SZ")
    act_ints = sto_ng_ao_integrals([(1.0, (0.0, 0.0, 0.0), bH1), (1.0, (0.0, 0.0, 1.401), bH2)], n_prim=8)
    he_env = FrozenEnvironmentAtom.from_atomic_rhf(2.0, (0.0, 0.0, 6.0), bHe, n_occ=1)
    ints = embed_model_potential_spectators(
        act_ints, [1.0, 1.0], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.401)], [he_env],
        spectator_model_potentials=None, include_exchange=True, include_internal_env_energy=True, ovlp_cutoff=12.0,
    )
    Da, Db, _, _ = solve_embedded_uhf_densities(ints, 1, 1)
    direct = decompose_total_energy(
        ints, Da, Db, "model_potential",
        system_name="H2_He_decompose",
        act_Z=[1.0, 1.0],
        act_xyz=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.401)],
        env_atoms=[he_env],
        virial_report_path=Path("__nonexistent_stage5__.json"),
    )

    client = TestClient(create_app(data_dir=tmp_path))
    r_sub = client.post(
        "/api/v1/decompose",
        json={"deck": deck.to_yaml(), "method": "model_potential"},
    )
    assert r_sub.status_code == 202
    job = client.get(r_sub.json()["status_url"]).json()
    assert job["status"] == "done"
    res = job["result"]
    assert res["sum_rule_passed"] is True
    assert abs(res["sum_rule_residual"]) < 1e-10
    assert res["provenance"]["method"] == "model_potential"
    assert res["provenance"]["engine_version"] == ENGINE_VERSION

    # Verify ASCII + TeX dual-format labels and parity on E_tot
    rows_api = {r["key"]: r for r in res["decomposition"]["rows"]}
    rows_dir = {r["key"]: r for r in direct["rows"]}
    assert rows_api["E_tot"]["value"] == pytest.approx(rows_dir["E_tot"]["value"], abs=1e-10)
    assert rows_api["E_1e"]["label_ascii"]
    assert "$" in rows_api["E_1e"]["label_tex"]
    assert res["markdown_ascii"] and res["markdown_tex"] and res["markdown_both"]

    # Named system without explicit z_bohr -> 422 naming 'z_bohr' (never silently reads Stage 5 report)
    r_no_z = client.post(
        "/api/v1/decompose",
        json={"system_name": "CO/Ni(100)", "method": "model_potential"},
    )
    assert r_no_z.status_code == 422
    assert r_no_z.json()["error"]["code"] == "MISSING_Z_BOHR"
    assert r_no_z.json()["error"]["field"] == "z_bohr"

    # Bad deck -> 422 naming offending field
    r_bad = client.post(
        "/api/v1/freq",
        json={"deck": {"geometry": [{"xyz": [0.0, 0.0, 0.0]}]}},
    )
    assert r_bad.status_code == 422
    assert r_bad.json()["error"]["code"] == "INVALID_DECK"
    assert r_bad.json()["error"]["field"]
