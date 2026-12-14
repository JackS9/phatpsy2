"""Unit and dataset-integrity tests for OO-MC-PDFT seam convergence (Root-Homing Davidson + MINRES + full BFGS)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phatpsy.correlation_remainder import (
    _build_general_vb_setup,
    build_block_a_deck,
    build_sto6g_integrals,
)
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig, retract_masked_step
from phatpsy.mc_pdft import (
    _prepare_cas_and_grid_state,
    compute_mc_pdft_orbital_gradient,
    evaluate_mc_pdft_at_x,
    optimize_mc_pdft_orbitals,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEAM_JSON = REPO_ROOT / "data" / "diagnostics" / "oo_seam_convergence.json"


def _build_vb(mol: str, basis: str, r_bohr: float) -> tuple:
    deck = build_block_a_deck(mol, basis, r_bohr)
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    ints = build_sto6g_integrals(atoms, basis)
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        atoms,
        ints,
        "bond_local",
        "all_electron",
        0,
        0,
        vb_orbital_specs=deck.control.vb_orbital_specs,
        sto_ng_primitives=6,
    )
    vb = MaskedVB(ints, roles, masks, nelec_act)
    res_vb = vb.optimize(vb.pack(x0), maxiter=150, gtol=1.0e-7)
    return vb, res_vb.x


def test_root_homing_excited_root_minres_analytic_vs_fd_gradient() -> None:
    """Verify exact analytic-vs-FD orbital gradient (<= 1e-7 Ha) on excited root k_sel=2 (n_dets=400 > 256)."""
    vb, x_vb = _build_vb("N2", "DZ", 2.074)
    st = _prepare_cas_and_grid_state(
        vb, x_vb, grid_level=2, ci_tol=1.0e-12, need_low_space=True, n_ritz_recycle=8
    )
    assert st["cas_engine"].n_dets == 400
    c_exc2 = st["ritz_evecs"][:, 2].copy()

    gres = compute_mc_pdft_orbital_gradient(
        vb,
        x_vb,
        functional="ftpbe",
        grid_level=2,
        ci_tol=1.0e-12,
        z_tol=1.0e-12,
        track_state_ref=c_exc2,
        n_track_roots=8,
    )
    g_xi = gres.g_xi
    an = float(np.linalg.norm(g_xi))
    assert an > 1.0e-2
    u = g_xi / an
    h = 1.0e-6
    ep = evaluate_mc_pdft_at_x(
        vb,
        retract_masked_step(vb, x_vb, gres.tangent, h * u),
        functional="ftpbe",
        grid_level=2,
        ci_tol=1.0e-12,
        track_state_ref=c_exc2,
        n_track_roots=8,
    )
    em = evaluate_mc_pdft_at_x(
        vb,
        retract_masked_step(vb, x_vb, gres.tangent, -h * u),
        functional="ftpbe",
        grid_level=2,
        ci_tol=1.0e-12,
        track_state_ref=c_exc2,
        n_track_roots=8,
    )
    fd = (ep - em) / (2.0 * h)
    assert abs(an - fd) <= 1.0e-7


def test_defaults_off_bit_identity_and_full_bfgs_convergence() -> None:
    """Verify defaults-off (track_ci_root=False, use_full_bfgs=False) bit-identity and full_bfgs convergence."""
    vb, x_vb = _build_vb("H2O", "SZ", 1.8088)
    cfg_def = MaskedTrustRegionConfig(max_iter=20, gtol=1.0e-5, etol=1.0e-8, use_lbfgs=True)
    oo_1 = optimize_mc_pdft_orbitals(vb, x_vb, functional="ftpbe", grid_level=2, trust_config=cfg_def)
    oo_2 = optimize_mc_pdft_orbitals(
        vb,
        x_vb,
        functional="ftpbe",
        grid_level=2,
        trust_config=cfg_def,
        track_ci_root=False,
    )
    assert oo_1.stop_reason == oo_2.stop_reason == "converged"
    assert oo_1.n_iter == oo_2.n_iter
    assert abs(oo_1.e_pdft_final_ha - oo_2.e_pdft_final_ha) <= 1.0e-12
    assert abs(oo_1.grad_final_norm_inf - oo_2.grad_final_norm_inf) <= 1.0e-12

    cfg_fb = MaskedTrustRegionConfig(
        max_iter=30,
        gtol=1.0e-5,
        etol=1.0e-8,
        max_ref_rise_ha=1.0,
        max_orb_rotation_rad=2.0,
        use_lbfgs=False,
        use_full_bfgs=True,
    )
    oo_fb = optimize_mc_pdft_orbitals(
        vb,
        x_vb,
        functional="ftpbe",
        grid_level=2,
        trust_config=cfg_fb,
        track_ci_root=True,
    )
    assert oo_fb.converged is True
    assert oo_fb.grad_final_norm_inf <= 1.0e-5
    assert abs(oo_fb.e_pdft_final_ha - oo_1.e_pdft_final_ha) <= 1.0e-6


def test_oo_seam_convergence_dataset_integrity() -> None:
    """Verify data/diagnostics/oo_seam_convergence.json schema, >=5 geometries, zero root-flip aborts, and honesty."""
    assert SEAM_JSON.exists(), f"Missing {SEAM_JSON}"
    data = json.loads(SEAM_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["basis"] == "SZ"
    assert data["active_space"] == "CAS(11e, 11o)"
    assert data["net_spin"] == 3
    assert data["mask_hops"] == 1
    assert data["optimizer_settings"]["track_ci_root"] is True
    assert data["optimizer_settings"]["use_full_bfgs"] is True

    geoms = data["geometries"]
    assert len(geoms) >= 5

    n_fwd_conv = 0
    for gkey, g in geoms.items():
        assert 3.0 <= g["r_no_bohr"] <= 3.5, f"{gkey} R(N-O) out of seam range"
        for sk in ("sheet_forward", "sheet_forward_perturbed", "sheet_reverse", "sheet_reverse_perturbed"):
            rec = g[sk]
            # Root-flipping terminal stops eliminated across all 20 runs
            assert rec["stop_reason"] != "root_flip_guard", f"{gkey}/{sk} hit root_flip_guard"
            if rec["converged"]:
                assert rec["stop_reason"] == "converged"
                assert rec["grad_final_norm_inf"] < 1.0e-3
        if g["sheet_forward"]["converged"]:
            n_fwd_conv += 1
        assert abs(
            abs(g["sheet_forward"]["e_pdft_final_ha"] - g["sheet_forward_perturbed"]["e_pdft_final_ha"])
            - g["sheet_forward_repro_diff_ha"]
        ) <= 1.0e-12
        assert abs(
            abs(g["sheet_reverse"]["e_pdft_final_ha"] - g["sheet_reverse_perturbed"]["e_pdft_final_ha"])
            - g["sheet_reverse_repro_diff_ha"]
        ) <= 1.0e-12

    assert n_fwd_conv >= 3
