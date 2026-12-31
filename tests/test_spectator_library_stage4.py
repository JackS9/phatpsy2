"""Stage 4 tests: Spectator-atom library REST API, Console selector, docs, and showcase migration (R10, R11).

Covers:
1. REST API end-to-end (``Ni2 SZ``): ``POST /api/v1/vb`` -> ``POST /api/v1/jobs/{job_id}/export-spectator`` ->
   ``GET /api/v1/spectator-library`` -> ``GET /api/v1/spectator-library/{entry_id}?include_payload=true`` ->
   ``POST /api/v1/spectator-library/match`` (exact ``frozen`` & nearest ``cycle0``) ->
   ``POST /api/v1/vb`` with ``library://`` cycle-0 seed (``outer_cycles <= 2``) & frozen opt-out
   (``outer_cycles == 1``) -> ``DELETE /api/v1/spectator-library/{entry_id}`` -> ``404``.
2. Multi-user ``APIKeyAuthProvider`` owner isolation, ``403`` on read-only bundled delete,
   and ``422 SPECTATOR_ADMISSION_REJECTED`` on non-super-cycle export.
3. Console HTML/JS wiring checks for the Spectator-Atom Library Selector panel.
4. Retired private exporter in ``tools/_tm_showcase_common.py`` emits lossless v2 JSON with
   fractional NO reload parity (``<= 1e-12``), ``export_showcase_spectator_state`` enforces all
   11 admission gates on ``Ni2 SZ`` (exact ``28.000000e``, ``15.0a / 13.0b``), and existing
   committed v1 ``data/showcase/states/*.json`` remain intact and load identically.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.auth import APIKeyAuthProvider
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.embedding import FrozenEnvironmentAtom, one_center_ao_matrices
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.spectator_library_store import (
    CURATED_OWNER_SUBJECT,
    BundledSpectatorIndexStore,
    SpectatorLibrary,
    SpectatorLibraryRecord,
)
from phatpsy.super_cycle import _metric_sqrt_inv_sqrt, frozen_env_from_spin_densities
from phatpsy.vb_driver import run_localized_vb
from tools._tm_showcase_common import (
    export_showcase_spectator_state,
    save_embedded_atom_state_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATES_DIR = REPO_ROOT / "data" / "showcase" / "states"


def _make_ni2_sc_deck(basis: str = "SZ") -> CalculationDeck:
    return CalculationDeck(
        title="Ni2 SZ super-cycle Stage 4 fixture",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis=basis,
            max_super_cycles=20,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
            ],
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                equivalent_to="Ni1",
            ),
        ],
    )


def _poll_job(client: TestClient, job_id: str, headers: dict | None = None, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/jobs/{job_id}", headers=headers or {})
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


# ---------------------------------------------------------------------------
# 1. REST API end-to-end (Ni2 SZ export -> list -> show -> match -> reuse -> delete)
# ---------------------------------------------------------------------------


def test_rest_api_spectator_library_end_to_end_ni2_sz(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"), data_dir=tmp_path)
    with TestClient(app) as client:
        # Step A: cold super-cycle via POST /api/v1/vb
        cold_deck = _make_ni2_sc_deck("SZ")
        sub = client.post("/api/v1/vb", json={"deck": cold_deck.to_yaml()})
        assert sub.status_code == 202
        cold_job_id = sub.json()["job_id"]
        cold_done = _poll_job(client, cold_job_id)
        assert cold_done["status"] == "done", f"Cold VB failed: {cold_done.get('error')}"
        e_cold = float(cold_done["result"]["total_energy"])
        cold_cycles = int(cold_done["result"]["spectator_super_cycle"]["outer_cycles"])
        assert cold_cycles >= 3

        # Step B: export converged Ni1 atom via POST /api/v1/jobs/{job_id}/export-spectator
        exp_resp = client.post(
            f"/api/v1/jobs/{cold_job_id}/export-spectator",
            json={
                "atom_id": "Ni1",
                "site_class": "surface",
                "crystal_structure": "fcc",
                "facet": "100",
                "tags": ["ni2", "stage4"],
            },
        )
        assert exp_resp.status_code == 201, exp_resp.text
        exp = exp_resp.json()
        eid = exp["entry_id"]
        c_hash = exp["content_hash"]
        assert c_hash.startswith("sha256:")
        assert exp["record"]["tier"] == "standard"
        assert exp["admission"]["admitted"] is True

        # Step C: list & show (with payload)
        list_resp = client.get("/api/v1/spectator-library?element=Ni&site_class=surface")
        assert list_resp.status_code == 200
        entries = list_resp.json()["entries"]
        assert any(r["entry_id"] == eid for r in entries)

        show_resp = client.get(f"/api/v1/spectator-library/{eid}?include_payload=true")
        assert show_resp.status_code == 200
        shown = show_resp.json()
        assert shown["record"]["entry_id"] == eid
        assert shown["validity"]["valid"] is True
        assert shown["payload"]["schema_version"] == "2.0"
        assert "spin_channels" in shown["payload"]

        # Step D: match exact (frozen) and nearest (cycle0)
        m_exact = client.post(
            "/api/v1/spectator-library/match",
            json={"element": "Ni", "site_class": "surface", "facet": "100", "basis_name": "SZ", "role": "frozen"},
        )
        assert m_exact.status_code == 200
        assert m_exact.json()["matches"][0]["entry_id"] == eid
        assert m_exact.json()["matches"][0]["exact"] is True

        m_near = client.post(
            "/api/v1/spectator-library/match",
            json={
                "element": "Ni",
                "site_class": "bulk",
                "basis_name": "SZ",
                "role": "cycle0",
                "include_bundled": False,
            },
        )
        assert m_near.status_code == 200
        assert m_near.json()["matches"][0]["entry_id"] == eid
        assert m_near.json()["matches"][0]["exact"] is False

        # Step E: cycle-0 seed via POST /api/v1/vb with library://<entry_id>
        c0_deck = _make_ni2_sc_deck("SZ")
        c0_deck.geometry[1].embedded_state = f"library://{eid}"
        c0_sub = client.post(
            "/api/v1/vb",
            json={"deck": c0_deck.to_yaml(), "spectator_library": "auto"},
        )
        assert c0_sub.status_code == 202
        c0_done = _poll_job(client, c0_sub.json()["job_id"])
        assert c0_done["status"] == "done", f"Cycle-0 VB failed: {c0_done.get('error')}"
        sc_c0 = c0_done["result"]["spectator_super_cycle"]
        assert sc_c0["mode"] == "super_cycle"
        assert int(sc_c0["outer_cycles"]) <= 2
        assert int(sc_c0["outer_cycles"]) < cold_cycles
        assert abs(float(c0_done["result"]["total_energy"]) - e_cold) < 1.0e-6
        assert c0_done["result"]["resolved_embedded_state_hashes"]["Ni2"] == c_hash

        # Step F: frozen opt-out via fixed_state=True + library://<entry_id>
        frz_deck = _make_ni2_sc_deck("SZ")
        frz_deck.geometry[1].fixed_state = True
        frz_deck.geometry[1].embedded_state = f"library://{eid}"
        frz_sub = client.post(
            "/api/v1/vb",
            json={"deck": frz_deck.to_yaml(), "spectator_library": "auto"},
        )
        assert frz_sub.status_code == 202
        frz_done = _poll_job(client, frz_sub.json()["job_id"])
        assert frz_done["status"] == "done", f"Frozen VB failed: {frz_done.get('error')}"
        sc_frz = frz_done["result"]["spectator_super_cycle"]
        assert sc_frz["mode"] == "frozen_opt_out"
        assert int(sc_frz["outer_cycles"]) == 1
        assert abs(float(frz_done["result"]["total_energy"]) - e_cold) < 1.0e-6
        assert frz_done["result"]["resolved_embedded_state_hashes"]["Ni2"] == c_hash

        # Step G: invalid library_match_policy returns 422
        bad_vb = client.post(
            "/api/v1/vb",
            json={"deck": frz_deck.to_yaml(), "library_match_policy": "fuzzy"},
        )
        assert bad_vb.status_code == 422

        # Step H: DELETE -> 404 on subsequent GET
        del_resp = client.delete(f"/api/v1/spectator-library/{eid}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get(f"/api/v1/spectator-library/{eid}").status_code == 404


# ---------------------------------------------------------------------------
# 2. Auth/owner isolation, bundled read-only 403, and admission rejection 422
# ---------------------------------------------------------------------------


def test_rest_api_owner_isolation_readonly_and_admission_rejection(tmp_path: Path) -> None:
    auth = APIKeyAuthProvider(["alice:alice-secret", "bob:bob-secret"])
    alice_hdr = {"X-API-Key": "alice-secret"}
    bob_hdr = {"X-API-Key": "bob-secret"}

    lib = SpectatorLibrary.local(tmp_path / "spectator_library", include_bundled=True)
    # Seed a read-only bundled curated record in-memory to verify 403 on DELETE
    assert isinstance(lib.bundled_store, BundledSpectatorIndexStore)
    lib.bundled_store._records["curated_readonly_test"] = SpectatorLibraryRecord(
        entry_id="curated_readonly_test",
        content_hash="sha256:000000000000000000000000",
        element="Ni",
        atomic_number=28,
        site_class="bulk",
        basis_name="SZ",
        tier="curated",
        storage_tier="bundled",
        owner_subject=CURATED_OWNER_SUBJECT,
    )

    app = create_app(
        job_store=SQLiteJobStore(tmp_path / "jobs.db"),
        data_dir=tmp_path,
        auth_provider=auth,
        spectator_library=lib,
    )
    try:
        with TestClient(app) as client:
            # Alice runs & exports a converged Ni2 SZ super-cycle
            sub = client.post("/api/v1/vb", json={"deck": _make_ni2_sc_deck("SZ").to_yaml()}, headers=alice_hdr)
            assert sub.status_code == 202
            job_id = sub.json()["job_id"]
            assert _poll_job(client, job_id, headers=alice_hdr)["status"] == "done"

            exp = client.post(
                f"/api/v1/jobs/{job_id}/export-spectator",
                json={"atom_id": "Ni1", "site_class": "surface"},
                headers=alice_hdr,
            )
            assert exp.status_code == 201
            eid = exp.json()["entry_id"]

            # Bob cannot see, get, delete Alice's entry, nor export Alice's job
            bob_list = client.get("/api/v1/spectator-library?include_bundled=false", headers=bob_hdr)
            assert bob_list.status_code == 200
            assert bob_list.json()["count"] == 0
            assert client.get(f"/api/v1/spectator-library/{eid}", headers=bob_hdr).status_code == 404
            assert client.delete(f"/api/v1/spectator-library/{eid}", headers=bob_hdr).status_code == 404
            assert client.post(
                f"/api/v1/jobs/{job_id}/export-spectator",
                json={"atom_id": "Ni1", "site_class": "surface"},
                headers=bob_hdr,
            ).status_code == 404

            # Deleting read-only bundled curated entry returns 403
            ro_del = client.delete("/api/v1/spectator-library/curated_readonly_test", headers=alice_hdr)
            assert ro_del.status_code == 403
            assert ro_del.json()["error"]["code"] == "SPECTATOR_ENTRY_READONLY"

            # Non-super-cycle job export is rejected with 422 SPECTATOR_ADMISSION_REJECTED
            frz_deck = _make_ni2_sc_deck("SZ")
            frz_deck.control.spectator_update = "frozen"
            frz_sub = client.post("/api/v1/vb", json={"deck": frz_deck.to_yaml()}, headers=alice_hdr)
            assert frz_sub.status_code == 202
            frz_id = frz_sub.json()["job_id"]
            assert _poll_job(client, frz_id, headers=alice_hdr)["status"] == "done"

            rej = client.post(
                f"/api/v1/jobs/{frz_id}/export-spectator",
                json={"atom_id": "Ni1", "site_class": "surface"},
                headers=alice_hdr,
            )
            assert rej.status_code == 422
            assert rej.json()["error"]["code"] == "SPECTATOR_ADMISSION_REJECTED"
    finally:
        lib.close()


# ---------------------------------------------------------------------------
# 3. Console HTML/JS wiring
# ---------------------------------------------------------------------------


def test_console_spectator_library_selector_wiring() -> None:
    html_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "index.html").read_text(encoding="utf-8")
    js_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "console.js").read_text(encoding="utf-8")

    for html_id in (
        'id="spectator-library-panel"',
        'id="speclib-entry-select"',
        'id="speclib-insert-btn"',
        'id="speclib-export-btn"',
        'id="speclib-filter-element"',
        'id="speclib-filter-site-class"',
        'id="speclib-filter-basis"',
    ):
        assert html_id in html_text, f"Missing {html_id} in console index.html"

    for js_tok in (
        "/api/v1/spectator-library",
        "/export-spectator",
        "insertSpectatorRefIntoYaml",
        "refreshSpectatorLibrary",
        "exportActiveJobSpectator",
    ):
        assert js_tok in js_text, f"Missing {js_tok!r} in console.js"


# ---------------------------------------------------------------------------
# 4. Showcase exporter retirement & lossless v2 / v1 parity
# ---------------------------------------------------------------------------


def test_retired_showcase_exporter_lossless_v2_and_admission(tmp_path: Path) -> None:
    # A. Fractional natural occupations survive save_embedded_atom_state_json without occ_threshold truncation
    center = (0.0, 0.0, 0.0)
    basis = atom_basis(center, "C", "DZ")
    S_EE, _, _, _ = one_center_ao_matrices(basis, 6.0)
    S_EE = 0.5 * (S_EE + S_EE.T)
    S_half, S_mhalf = _metric_sqrt_inv_sqrt(S_EE)
    rng = np.random.default_rng(19)
    q_mat, _ = np.linalg.qr(rng.normal(size=(len(basis), len(basis))))
    C_orth = S_mhalf @ q_mat
    w_a = np.array([1.0, 1.0, 0.62, 0.38])
    w_b = np.array([1.0, 1.0, 0.70, 0.30])
    D_a = (C_orth[:, : len(w_a)] * w_a[None, :]) @ C_orth[:, : len(w_a)].T
    D_b = (C_orth[:, : len(w_b)] * w_b[None, :]) @ C_orth[:, : len(w_b)].T
    env_orig = frozen_env_from_spin_densities(6.0, center, basis, D_a, D_b, S_1c=S_EE)

    out_frac = tmp_path / "c_frac_v2.json"
    info_frac = save_embedded_atom_state_json(
        env_orig, out_frac, element="C", atomic_number=6, basis_name="DZ", site_class="molecular_fragment"
    )
    assert info_frac["schema_version"] == "2.0"
    assert info_frac["content_hash"].startswith("sha256:")
    raw_frac = json.loads(out_frac.read_text(encoding="utf-8"))
    assert raw_frac["schema_version"] == "2.0"
    assert "spin_channels" in raw_frac
    env_rt = FrozenEnvironmentAtom.from_embedded_state(str(out_frac), center, basis_name="DZ")
    D_a_rt, D_b_rt = env_rt.spin_densities()
    assert float(np.linalg.norm(S_half @ (D_a_rt - D_a) @ S_half, ord="fro")) <= 1.0e-12
    assert float(np.linalg.norm(S_half @ (D_b_rt - D_b) @ S_half, ord="fro")) <= 1.0e-12

    # B. export_showcase_spectator_state passes all 11 admission gates on Ni2 SZ
    dk = _make_ni2_sc_deck("SZ")
    res = run_localized_vb(dk, quiet=True)
    out_ni = tmp_path / "ni_bulk_v2.json"
    info_ni = export_showcase_spectator_state(
        res, dk, "Ni1", out_ni, site_class="bulk", basis_name="SZ", crystal_structure="fcc"
    )
    assert info_ni["schema_version"] == "2.0"
    assert info_ni["tier"] == "standard"
    assert math.isclose(info_ni["n_alpha"], 15.0, abs_tol=1.0e-5)
    assert math.isclose(info_ni["n_beta"], 13.0, abs_tol=1.0e-5)
    assert math.isclose(info_ni["total_electrons"], 28.0, abs_tol=1.0e-5)

    # C. Existing committed v1 showcase state fixtures remain untouched and load identically
    for fname in ("ni_bulk_super_cycle_sz.json", "ni100_slab_surface_super_cycle_sz.json"):
        v1_path = STATES_DIR / fname
        assert v1_path.is_file()
        v1_raw = json.loads(v1_path.read_text(encoding="utf-8"))
        assert v1_raw["schema_version"] == "1.0"
        env_v1 = FrozenEnvironmentAtom.from_embedded_state(str(v1_path), (0.0, 0.0, 0.0), basis_name="SZ")
        _, wa, _, wb = env_v1.spin_channels()
        assert math.isclose(float(np.sum(wa) + np.sum(wb)), 28.0, abs_tol=1.0e-5)
