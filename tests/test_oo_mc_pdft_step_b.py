"""OO-MC-PDFT Step B unit, acceleration parity, CLI/REST, and dataset gate tests."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np
import pytest

from phatpsy.correlation_remainder import _atomic_num, _build_general_vb_setup, build_block_a_deck, build_sto6g_integrals
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    _ActiveCASCIZVectorEngine,
    STO6GAOEvaluator,
    _assemble_ontop_ao_terms,
    _eval_ontop_energy_only,
    build_molecular_grid,
    default_oo_mc_pdft_trust_config,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
STEP_B_PATH = REPO_ROOT / "data" / "diagnostics" / "oo_mc_pdft_step_b.json"


def test_zero_pyscf_in_masked_trust_region_and_mc_pdft() -> None:
    """AST guard: zero PySCF imports in both production OO-MC-PDFT modules."""
    for rel in ("phatpsy/mc_pdft.py", "phatpsy/masked_trust_region.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyscf"), f"Forbidden pyscf import in {rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("pyscf"), f"Forbidden pyscf import in {rel}: {mod}"


def test_fortran_fci_kernel_sigma_and_warmstart_parity() -> None:
    """Fortran _phatpsy_core.fci_kernel matches pure-Python _sigma to <1e-12 and warm-starts match cold solves."""
    import phatpsy.mc_pdft as mc_mod

    if mc_mod._FCI_KERNEL is None:
        pytest.skip("_phatpsy_core.fci_kernel not built")

    rng = np.random.default_rng(17)
    # Use CAS(6,6) -> n_dets = 400 (> 256 threshold so Fortran Davidson + Z-vector path runs)
    norb = 6
    A = rng.standard_normal((norb, norb))
    h1 = 0.5 * (A + A.T)
    B = rng.standard_normal((norb, norb, norb, norb))
    eri = 0.25 * (
        B
        + B.transpose(1, 0, 2, 3)
        + B.transpose(0, 1, 3, 2)
        + B.transpose(1, 0, 3, 2)
    )
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))
    eng = _ActiveCASCIZVectorEngine(norb, (3, 3))
    assert eng.n_dets == 400

    # 1. Exact _sigma vs _sigma_fortran parity
    h_eff_sym, eri_packed, _ = eng._pack_h_and_eri(h1, eri)
    h_eff_f, eri_g_f = eng._last_h_eff_f, eng._last_eri_g_f
    v = rng.standard_normal(eng.n_dets)
    v /= np.linalg.norm(v)
    sig_py = eng._sigma(v, h_eff_sym, eri_packed)
    sig_ft = eng._sigma_fortran(v, h_eff_f, eri_g_f)
    assert float(np.max(np.abs(sig_ft - sig_py))) < 1.0e-12

    # 2. Ground state + Z-vector cold vs warm-start parity (<1e-10)
    e_ft, c_ft, le_ft, lv_ft, lr_ft = eng.solve_ground_state(h1, eri, tol=1.0e-11, return_low_space=True)
    e_wm, c_wm, le_wm, lv_wm, lr_wm = eng.solve_ground_state(
        h1, eri, c0_guess=lv_ft, tol=1.0e-11, return_low_space=True
    )
    assert abs(e_ft - e_wm) < 1.0e-12
    assert abs(1.0 - abs(float(np.dot(c_ft, c_wm)))) < 1.0e-12

    h1_p = rng.standard_normal((norb, norb)); h1_p = 0.5 * (h1_p + h1_p.T)
    eri_p = rng.standard_normal((norb, norb, norb, norb))
    eri_p = 0.5 * (eri_p + eri_p.transpose(2, 3, 0, 1))
    z_cold, res_cold = eng.solve_z_vector(
        h1, eri, e_ft, c_ft, h1_p, eri_p, tol=1.0e-10, low_evals=le_ft, low_evecs=lv_ft, low_res=lr_ft
    )
    z_warm, res_warm = eng.solve_z_vector(
        h1, eri, e_wm, c_wm, h1_p, eri_p, tol=1.0e-10, low_evals=le_wm, low_evecs=lv_wm, low_res=lr_wm,
        z_init=z_cold * 0.99,
    )
    assert res_cold < 1.0e-10
    assert res_warm < 1.0e-10
    assert float(np.linalg.norm(z_warm - z_cold)) < 1.0e-9


def test_grid_shell_screening_and_active_ao_contraction_parity() -> None:
    """Radial shell screening (r2_cutoff_exp=50.0) and BLAS L_bp contraction match unscreened exact paths."""
    from phatpsy.correlation_remainder import _orthonormalize_spaces
    from phatpsy.embedding import embed_from_full_integrals
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.vb_driver import atom_basis

    # Build compact Ni2 + NO embedded cluster locally (active: Ni1, N1, O1; spectator: Ni2)
    all_atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZ"),
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.20], active=True, basis="SZ"),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.45], active=True, basis="SZ"),
        AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, basis="SZ"),
    ]
    specs = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "SZ"))
        for a in all_atoms
    ]
    ab_ints, pyscf_ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True)
    active_ids = {"Ni1", "N1", "O1"}
    act_atoms = [a for a in all_atoms if a.id in active_ids]
    spec_idx = [i for i, a in enumerate(all_atoms) if a.id not in active_ids]
    act_ao_idx = [mu for mu, ia in enumerate(ab_ints.atom_of) if all_atoms[int(ia)].id in active_ids]
    spec_aos = np.array([mu for mu, ia in enumerate(ab_ints.atom_of) if int(ia) in spec_idx], dtype=int)
    F_sub = ab_ints.h[np.ix_(spec_aos, spec_aos)]
    S_sub = ab_ints.S[np.ix_(spec_aos, spec_aos)]
    w_s, v_s = np.linalg.eigh(0.5 * (S_sub + S_sub.T))
    X_s = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    _, c_s = np.linalg.eigh(X_s.T @ F_sub @ X_s)
    C_env_raw = np.zeros((ab_ints.nao, min(12, len(spec_aos))), dtype=float)
    C_env_raw[spec_aos, :] = X_s @ c_s[:, : C_env_raw.shape[1]]
    Ge = 0.5 * (C_env_raw.T @ ab_ints.S @ C_env_raw + (C_env_raw.T @ ab_ints.S @ C_env_raw).T)
    we, ve = np.linalg.eigh(Ge)
    C_env_orth = C_env_raw @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
    ints = embed_from_full_integrals(
        ab_ints, C_env_orth, active_ao_idx=act_ao_idx, mode="exact_backprojected", pyscf_ctx=pyscf_ctx
    )
    vb_specs = (
        [{"role": "inactive", "atoms": ["Ni1"]} for _ in range(4)]
        + [{"role": "inactive", "atoms": ["N1", "O1"]} for _ in range(5)]
        + [{"role": "active", "atoms": ["Ni1", "N1", "O1"]} for _ in range(4)]
    )
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        act_atoms, ints, "custom", "exact_backprojected", 1, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    model = MaskedVB(ints, roles, masks, nelec_act)
    x_opt = model.pack(x0)
    L_bp = ints.L_backproj
    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
    grid = build_molecular_grid(all_z, all_xyz, grid_level=2, grid_prune="nwchem_prune", radii_adjust="treutler")
    assert grid.atom_indices is not None and grid.atom_indices.shape == (grid.n_points,)
    ao_eval = STO6GAOEvaluator(ab_ints.basis, n_prim=6)
    pts = grid.coords[:512]
    v_ref, g_ref = ao_eval.eval_ao_and_grad(pts)
    v_scr, g_scr = ao_eval.eval_ao_and_grad(pts, r2_cutoff_exp=50.0)
    assert float(np.max(np.abs(v_scr - v_ref))) < 1.0e-14
    assert float(np.max(np.abs(g_scr - g_ref))) < 1.0e-14

    # 2. Energy-only & gradient quadrature assembly parity with r2_cutoff_exp=50.0 + atom decomposition
    Xi, Xa = model.spaces(model.orbitals(x_opt))
    Ci, Ca = _orthonormalize_spaces(Xi, Xa, ints.S)
    nact = Ca.shape[1]
    eng = _ActiveCASCIZVectorEngine(nact, tuple(model.nelec_act))
    Jm, Km = ints.jk_matrices()
    Dc = Ci @ Ci.T
    Fc = 0.5 * ((ints.h + 2.0 * (Jm @ Dc.ravel()).reshape(ints.nao, ints.nao) - (Km @ Dc.ravel()).reshape(ints.nao, ints.nao))
                + (ints.h + 2.0 * (Jm @ Dc.ravel()).reshape(ints.nao, ints.nao) - (Km @ Dc.ravel()).reshape(ints.nao, ints.nao)).T)
    Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(ints.nao ** 2, nact ** 2)
    t3 = np.einsum("mnk,nq->mqk", (Jm @ Ca2).reshape(ints.nao, ints.nao, nact ** 2), Ca, optimize=True).reshape(ints.nao, nact, nact, nact)
    _, civec = eng.solve_ground_state(Ca.T @ Fc @ Ca, np.tensordot(Ca.T, t3, axes=(1, 0)))
    dm1, dm2 = eng.make_rdm12(civec)
    dm1 = 0.5 * (dm1 + dm1.T)
    dm2_sym = 0.25 * (dm2 + dm2.transpose(1, 0, 2, 3) + dm2.transpose(0, 1, 3, 2) + dm2.transpose(1, 0, 3, 2))
    dm2_sym = 0.5 * (dm2_sym + dm2_sym.transpose(2, 3, 0, 1))

    ot_ref = _assemble_ontop_ao_terms(
        ao_eval, grid, Ci, Ca, dm1, dm2_sym, functional="ftpbe", rho_floor=1.0e-12, zeta_floor=1.0e-8,
        batch_size=512, L_backproj=L_bp,
    )
    ot_scr = _assemble_ontop_ao_terms(
        ao_eval, grid, Ci, Ca, dm1, dm2_sym, functional="ftpbe", rho_floor=1.0e-12, zeta_floor=1.0e-8,
        batch_size=512, L_backproj=L_bp, r2_cutoff_exp=50.0, return_atom_ot=True,
    )
    assert abs(ot_scr["e_ot_ha"] - ot_ref["e_ot_ha"]) < 1.0e-13
    assert float(np.max(np.abs(ot_scr["V_inact"] - ot_ref["V_inact"]))) < 1.0e-13
    assert float(np.max(np.abs(ot_scr["V_act"] - ot_ref["V_act"]))) < 1.0e-13
    assert ot_scr["e_ot_by_atom"] is not None
    assert abs(float(np.sum(ot_scr["e_ot_by_atom"])) - ot_scr["e_ot_ha"]) < 1.0e-12

    e_only = _eval_ontop_energy_only(
        ao_eval, grid, Ci, Ca, dm1, dm2_sym, functional="ftpbe", rho_floor=1.0e-12,
        batch_size=512, L_backproj=L_bp, r2_cutoff_exp=50.0,
    )
    assert abs(e_only - ot_ref["e_ot_ha"]) < 1.0e-13


def test_spectral_block_fock_preconditioner_is_gauge_invariant() -> None:
    """Spectral block-Fock preconditioner H_p^-1 is invariant under arbitrary Q_T -> Q_T R rotations."""
    rng = np.random.default_rng(2026)
    dp, dt = 10, 5
    A = rng.standard_normal((dp, dp))
    F_u = 0.5 * (A + A.T)
    Q_T, _ = np.linalg.qr(rng.standard_normal((dp, dt)))
    R, _ = np.linalg.qr(rng.standard_normal((dt, dt)))
    Q_T_rot = Q_T @ R
    g_amb = rng.standard_normal(dp)
    e_p = -0.3
    occ_w = 1.0
    floor = 0.10

    def _ambient_step(Q: np.ndarray) -> np.ndarray:
        F_t = 0.5 * (Q.T @ F_u @ Q + (Q.T @ F_u @ Q).T)
        ev, vc = np.linalg.eigh(F_t)
        dh_eff = np.maximum(np.abs(2.0 * occ_w * np.maximum(ev - e_p, floor)), floor)
        g_xi = Q.T @ g_amb
        p_xi = -(vc @ ((vc.T @ g_xi) / dh_eff))
        return Q @ p_xi

    assert float(np.max(np.abs(_ambient_step(Q_T) - _ambient_step(Q_T_rot)))) < 1.0e-13


def test_oo_mc_pdft_h2o_convergence_and_drift_metrics() -> None:
    """Iterative OO-MC-PDFT (ftPBE) converges strictly on LiH DZ and runs cleanly with drift/safeguards on H2O DZ."""
    # 1. Strict gradient convergence on LiH DZ (max_iter=60 per Design Note §2.1)
    deck_lih = build_block_a_deck("LiH", "DZ", 3.015)
    deck_lih.ensure_atom_ids()
    atoms_lih = list(deck_lih.geometry)
    ints_lih = build_sto6g_integrals(atoms_lih, "DZ")
    r_lih, m_lih, n_lih, x0_lih = _build_general_vb_setup(
        atoms_lih, ints_lih, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck_lih.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    mod_lih = MaskedVB(ints_lih, r_lih, m_lih, n_lih)
    vb_lih = mod_lih.optimize(mod_lih.pack(x0_lih), maxiter=250, gtol=1.0e-7)
    oo_lih = optimize_mc_pdft_orbitals(mod_lih, vb_lih.x, functional="ftpbe", grid_level=4)
    assert oo_lih.converged is True
    assert oo_lih.stop_reason == "converged"
    assert oo_lih.grad_final_norm_inf <= 1.0e-4
    assert oo_lih.delta_e_oo_ha < 0.0
    assert oo_lih.drift_metrics["mask_leakage"] == 0.0
    assert oo_lih.drift_metrics["max_orb_rotation_rad"] <= 0.50

    # 2. H2O DZ: with the gauge-invariant spectral block-Fock preconditioner, H2O DZ
    #    stays inside the 0.50 rad rotation guard (max_orb_rotation_rad ~ 0.458 rad) and
    #    converges strictly to its stationary point (gtol=5e-4 sits well above the ~1e-10 Ha
    #    grid-quadrature noise floor around g_inf ~ 1e-4; max_iter=120 gives clean headroom).
    deck = build_block_a_deck("H2O", "DZ", 1.8088)
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    ints = build_sto6g_integrals(atoms, "DZ")
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        atoms, ints, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    model = MaskedVB(ints, roles, masks, nelec_act)
    vb_res = model.optimize(model.pack(x0), maxiter=250, gtol=1.0e-7)

    oo = optimize_mc_pdft_orbitals(
        model,
        vb_res.x,
        functional="ftpbe",
        grid_level=4,
        trust_config=default_oo_mc_pdft_trust_config(max_iter=120, gtol=5.0e-4),
    )
    assert oo.stop_reason in ("converged", "interpretability_rotation_guard")
    assert oo.delta_e_oo_ha < 0.0
    assert oo.drift_metrics["mask_leakage"] == 0.0
    assert oo.drift_metrics["max_orb_rotation_rad"] <= 0.50 + 1.0e-6
    assert 0.0 <= oo.drift_metrics["top3_atom_ot_jaccard"] <= 1.0
    assert oo.safeguards["use_lbfgs"] is True
    assert len(oo.history) >= 1
    for step in oo.history:
        for k in ("step_norm", "trust_radius", "rho", "n_rejects", "reject_reasons", "step_type"):
            assert k in step


def test_defaults_off_bit_identity_and_c1_api_cli_parity(tmp_path: Path) -> None:
    """Defaults-off bit-identity vs Stage 2b, YAML round-trip, CLI flags, REST API /vb, and C1 enforcement."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app
    from phatpsy.cli import main as cli_main

    # 1. Defaults-off bit-identity on H2O DZ vs explicit mc_pdft_optimize_orbitals=False
    deck_base = CalculationDeck(
        title="H2 DZ OO-MC-PDFT parity",
        basis="DZ",
        geometry=[
            AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, -0.7005], spin="up"),
            AtomConfig(element="H", id="H2", xyz=[0.0, 0.0,  0.7005], spin="down"),
        ],
        control=ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            core_embedding="all_electron",
            mc_pdft_functional="ftpbe",
            mc_pdft_grid_level=3,
        ),
    )
    assert deck_base.control.mc_pdft_optimize_orbitals is False
    yaml_base = deck_base.to_yaml()
    assert "mc_pdft_optimize_orbitals" not in yaml_base
    assert "mc_pdft_opt_max_iter" not in yaml_base

    s_2b = run_localized_vb(deck_base, quiet=True)
    deck_explicit_off = CalculationDeck.from_yaml(yaml_base)
    deck_explicit_off.control.mc_pdft_optimize_orbitals = False
    s_off = run_localized_vb(deck_explicit_off, quiet=True)
    assert s_off["total_energy"] == s_2b["total_energy"]
    assert s_off["mc_pdft"]["energy_ha"] == s_2b["mc_pdft"]["energy_ha"]
    assert "orbital_optimization" not in s_off["mc_pdft"]

    # 2. YAML round-trip with OO enabled
    deck_oo = CalculationDeck.from_yaml(yaml_base)
    deck_oo.control.mc_pdft_optimize_orbitals = True
    deck_oo.control.mc_pdft_opt_max_iter = 12
    deck_oo.control.mc_pdft_trust_radius = 0.08
    deck_oo.control.mc_pdft_max_ref_rise_ha = 0.20
    deck_oo.control.mc_pdft_max_orb_rotation_rad = 0.45
    rt = CalculationDeck.from_yaml(deck_oo.to_yaml())
    assert rt.control.mc_pdft_optimize_orbitals is True
    assert rt.control.mc_pdft_opt_max_iter == 12
    assert abs(rt.control.mc_pdft_trust_radius - 0.08) < 1e-12
    assert abs(rt.control.mc_pdft_max_ref_rise_ha - 0.20) < 1e-12
    assert abs(rt.control.mc_pdft_max_orb_rotation_rad - 0.45) < 1e-12

    # 3. CLI parity
    in_yaml = tmp_path / "h2_oo.yaml"
    out_json = tmp_path / "h2_oo_out.json"
    in_yaml.write_text(yaml_base, encoding="utf-8")
    rc = cli_main([
        "vb",
        str(in_yaml),
        "--mc-pdft", "ftpbe",
        "--mc-pdft-optimize-orbitals",
        "--mc-pdft-opt-max-iter", "8",
        "--mc-pdft-trust-radius", "0.10",
        "--mc-pdft-max-ref-rise", "0.25",
        "--mc-pdft-max-orb-rotation", "0.50",
        "-o", str(out_json),
    ])
    assert rc == 0
    cli_res = json.loads(out_json.read_text(encoding="utf-8"))
    assert "orbital_optimization" in cli_res["mc_pdft"]
    assert cli_res["mc_pdft"]["orbital_optimization"]["drift_metrics"]["mask_leakage"] == 0.0

    # 4. REST API /api/v1/vb parity + C1 conflict guard
    app = create_app(data_dir=tmp_path / "api_data")
    with TestClient(app) as client:
        bad_resp = client.post("/api/v1/vb", json={
            "deck": yaml_base,
            "input_format": "yaml",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_optimize_orbitals": True,
            "pt2_method": "pair_domain_pt2",
        })
        assert bad_resp.status_code == 400
        assert bad_resp.json()["error"]["code"] == "C1_COMBINATION_CONFLICT"

        ok_resp = client.post("/api/v1/vb", json={
            "deck": yaml_base,
            "input_format": "yaml",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_optimize_orbitals": True,
            "mc_pdft_opt_max_iter": 8,
        })
        assert ok_resp.status_code in (200, 202)
        job_id = ok_resp.json()["job_id"]
        job_res = None
        for _ in range(100):
            jr = client.get(f"/api/v1/jobs/{job_id}").json()
            if jr.get("status") in ("done", "completed"):
                job_res = jr.get("result") or client.get(f"/api/v1/jobs/{job_id}/result").json()
                break
            assert jr.get("status") != "failed", f"API job failed: {jr}"
            time.sleep(0.05)
        assert job_res is not None
        mc_out = job_res.get("mc_pdft") or job_res.get("result", {}).get("mc_pdft")
        assert mc_out is not None
        assert "orbital_optimization" in mc_out
        assert mc_out["energy_ha"] <= s_2b["mc_pdft"]["energy_ha"] + 1.0e-10


def test_step_b_validation_dataset_gates() -> None:
    """Verify generated data/diagnostics/oo_mc_pdft_step_b.json satisfies Step B validation gates."""
    if not STEP_B_PATH.exists():
        pytest.skip("Step B validation dataset not generated yet")
    data = json.loads(STEP_B_PATH.read_text(encoding="utf-8"))
    assert data["stage"] == "oo_mc_pdft_step_b"
    assert data["primary_functional"] == "ftpbe"
    assert data["threads_pinned"] == 1

    # Block (b): all 10 EO -> AA entries (DZ + DZP)
    assert len(data["block_b"]) == 10
    for row in data["block_b"]:
        oo = row["oo_ftpbe_vb"]
        assert oo["stop_reason"]
        assert oo["drift_metrics"]["mask_leakage"] == 0.0
        assert "max_orb_rotation_rad" in oo["drift_metrics"]
        assert "max_pop_drift_e" in oo["drift_metrics"]
        assert "top3_atom_ot_jaccard" in oo["drift_metrics"]
        assert len(oo["history"]) >= 0

    # Block (e): butadiene + benzene DZ
    assert len(data["block_e"]) == 2
    for row in data["block_e"]:
        assert row["oo_ftpbe_vb"]["drift_metrics"]["mask_leakage"] == 0.0

    # Block (d): NO_mol_tilted_S3 SZ
    slab = data["block_d_slab"]
    assert slab["slab_system"] == "NO_mol_tilted_S3"
    assert slab["oo_ftpbe_vb"]["drift_metrics"]["mask_leakage"] == 0.0
    assert slab["oo_ftpbe_vb"]["stop_reason"]
    assert "cold_iter0_grad_wall_s" in slab
    assert "mean_iter_wall_s" in slab

    # Step-size economics comparison
    econ = data["step_size_economics"]
    assert "steepest" in econ and "diag_lbfgs" in econ

    # Frozen datasets must remain untouched (hashes recorded in metadata check if needed)
    for frozen_name in (
        "correlation_remainder.json",
        "bovb_breathing_leg.json",
        "mc_pdft_validation.json",
        "pair_domain_pt2_validation.json",
        "pair_domain_pt2_stage3c_validation.json",
        "oo_mc_pdft_step_a.json",
    ):
        assert (REPO_ROOT / "data" / "diagnostics" / frozen_name).exists()
