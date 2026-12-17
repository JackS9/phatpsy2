"""OO-MC-PDFT Step B refinement pass unit, caching parity, optimizer, and dataset tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from phatpsy.correlation_remainder import _atomic_num, _build_general_vb_setup, build_block_a_deck, build_sto6g_integrals
from phatpsy.embedding import embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    build_cached_ao_grid,
    build_frozen_slab_pdft_context,
    build_molecular_grid,
    compute_mc_pdft_orbital_gradient,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import atom_basis, pyscf_jk_from_ctx, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
REFINEMENT_JSON = REPO_ROOT / "data" / "diagnostics" / "oo_mc_pdft_refinement.json"


def _build_h2o_sz_vb() -> tuple:
    deck = build_block_a_deck("H2O", "SZ", 1.8088)
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    ints = build_sto6g_integrals(atoms, "SZ")
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        atoms, ints, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    model = MaskedVB(ints, roles, masks, nelec_act)
    res = model.optimize(model.pack(x0), maxiter=300, gtol=1.0e-6)
    az = [int(_atomic_num(a)) for a in atoms]
    axyz = [[float(c) for c in a.xyz] for a in atoms]
    grid = build_molecular_grid(az, axyz, grid_level=2)
    ev = STO6GAOEvaluator(ints.basis, n_prim=6)
    return model, res.x, az, axyz, grid, ev


def test_zero_pyscf_in_mc_pdft_and_masked_trust_region() -> None:
    """AST guard: zero PySCF imports in both OO-MC-PDFT and shared optimizer modules."""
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


def test_cached_ao_grid_exact_parity_and_memory_cap() -> None:
    """CachedAOGrid matches streaming AO evaluation to <1e-13 on molecular and slab L_bp paths."""
    model, x_vb, az, axyz, grid, ev = _build_h2o_sz_vb()
    assert build_cached_ao_grid(ev, grid, max_memory_mb=1.0e-5) is None
    cache = build_cached_ao_grid(ev, grid, r2_cutoff_exp=50.0, max_memory_mb=128.0)
    assert cache is not None and not cache.projected

    g_uncached = compute_mc_pdft_orbital_gradient(
        model, x_vb, functional="ftpbe", evaluator=ev, grid=grid, r2_cutoff_exp=50.0, compute_diag_hess=True
    )
    g_cached = compute_mc_pdft_orbital_gradient(
        model, x_vb, functional="ftpbe", evaluator=ev, grid=grid, r2_cutoff_exp=50.0, ao_cache=cache, compute_diag_hess=True
    )
    assert abs(g_cached.energy_ha - g_uncached.energy_ha) < 1.0e-13
    assert float(np.max(np.abs(g_cached.g_xi - g_uncached.g_xi))) < 1.0e-13

    # Embedded cluster with L_backproj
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
    spec_aos = np.array([mu for mu, ia in enumerate(ab_ints.atom_of) if all_atoms[int(ia)].id not in active_ids], dtype=int)
    act_ao_idx = [mu for mu, ia in enumerate(ab_ints.atom_of) if all_atoms[int(ia)].id in active_ids]
    F_sub = ab_ints.h[np.ix_(spec_aos, spec_aos)]
    S_sub = 0.5 * (ab_ints.S[np.ix_(spec_aos, spec_aos)] + ab_ints.S[np.ix_(spec_aos, spec_aos)].T)
    ws, vs = np.linalg.eigh(S_sub)
    Xs = vs @ np.diag(ws ** -0.5) @ vs.T
    _, cs = np.linalg.eigh(Xs.T @ F_sub @ Xs)
    C_env = np.zeros((ab_ints.nao, min(12, len(spec_aos))), dtype=float)
    C_env[spec_aos, :] = Xs @ cs[:, : C_env.shape[1]]
    ints = embed_from_full_integrals(ab_ints, C_env, active_ao_idx=act_ao_idx, mode="exact_backprojected", pyscf_ctx=pyscf_ctx)
    vb_specs = (
        [{"role": "inactive", "atoms": ["Ni1"]} for _ in range(4)]
        + [{"role": "inactive", "atoms": ["N1", "O1"]} for _ in range(5)]
        + [{"role": "active", "atoms": ["Ni1", "N1", "O1"]} for _ in range(4)]
    )
    roles, masks, nelec_act, x0_cl = _build_general_vb_setup(
        act_atoms, ints, "custom", "exact_backprojected", 1, 0, vb_orbital_specs=vb_specs, sto_ng_primitives=6
    )
    m_cl = MaskedVB(ints, roles, masks, nelec_act)
    x_cl = m_cl.pack(x0_cl)
    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]

    def j_fn(D):
        J, _ = pyscf_jk_from_ctx(pyscf_ctx, D)
        return J

    ctx_nocache = build_frozen_slab_pdft_context(
        ab_ints, ints, C_env, ints.L_backproj, all_z, all_xyz, coulomb_eval_fn=j_fn, grid_level=1, r2_cutoff_exp=50.0, cache_ao_grid=False
    )
    ctx_cache = build_frozen_slab_pdft_context(
        ab_ints, ints, C_env, ints.L_backproj, all_z, all_xyz, coulomb_eval_fn=j_fn, grid_level=1, r2_cutoff_exp=50.0, cache_ao_grid=True
    )
    assert ctx_nocache.ao_cache is None and ctx_cache.ao_cache is not None and ctx_cache.ao_cache.projected
    g1 = compute_mc_pdft_orbital_gradient(m_cl, x_cl, slab_ctx=ctx_nocache, r2_cutoff_exp=50.0)
    g2 = compute_mc_pdft_orbital_gradient(m_cl, x_cl, slab_ctx=ctx_cache, r2_cutoff_exp=50.0)
    assert abs(g2.energy_ha - g1.energy_ha) < 1.0e-12
    assert float(np.max(np.abs(g2.gx_raw - g1.gx_raw))) < 1.0e-10
    for u1, u2 in zip(g1.g_u_proj_parts, g2.g_u_proj_parts):
        assert float(np.max(np.abs(u2 - u1))) < 1.0e-10
    assert abs(g2.grad_pdft_norm_l2 - g1.grad_pdft_norm_l2) < 1.0e-10


def test_cas_fock_diag_hess_and_tr_growth_stop_categories() -> None:
    """Verify opt-in diag_hess_mode='cas_fock', TR growth knobs, and explicit stop_category."""
    model, x_vb, az, axyz, grid, ev = _build_h2o_sz_vb()
    g_pdft = compute_mc_pdft_orbital_gradient(
        model, x_vb, evaluator=ev, grid=grid, compute_diag_hess=True, diag_hess_mode="pdft_fock"
    )
    g_cas = compute_mc_pdft_orbital_gradient(
        model, x_vb, evaluator=ev, grid=grid, compute_diag_hess=True, diag_hess_mode="cas_fock"
    )
    assert not hasattr(g_pdft, "diag_hess")
    assert g_pdft.diag_hess_blocks is not None and g_cas.diag_hess_blocks is not None
    ev_pdft = np.concatenate([ev_b for ev_b, _ in g_pdft.diag_hess_blocks])
    ev_cas = np.concatenate([ev_b for ev_b, _ in g_cas.diag_hess_blocks])
    assert float(np.min(ev_cas)) >= 0.05 * 2.0 - 1.0e-12
    assert not np.allclose(ev_pdft, ev_cas)

    cfg_max = MaskedTrustRegionConfig(
        max_iter=2, trust_radius=0.10, trust_radius_max=0.30, denom_min=0.0, t_max=1.0e9,
        max_ref_rise_ha=0.25, tr_grow_rho=0.50, tr_grow_factor=2.0, tr_grow_require_boundary=False,
    )
    res_max = optimize_mc_pdft_orbitals(
        model, x_vb, evaluator=ev, grid=grid, trust_config=cfg_max, diag_hess_mode="cas_fock", cache_ao_grid=True, record_timing_breakdown=True
    )
    assert res_max.stop_category == "max_iter" and res_max.stop_reason == "max_iter"
    assert res_max.delta_e_oo_ha < 0.0
    assert res_max.iter0_wall_time_s > 0.0
    assert res_max.timing_breakdown.get("grad_ontop_total_s", 0.0) > 0.0


def test_skip_trial_grid_on_guard_and_deferred_low_space_parity() -> None:
    """Guard-triggered trial grid skipping and trial_need_low_space=False preserve exact results."""
    model, x_vb, az, axyz, grid, ev = _build_h2o_sz_vb()
    # Tight ref_rise guard triggers safeguard_stop identically whether grid eval is skipped or not
    cfg_tight = MaskedTrustRegionConfig(
        max_iter=5, trust_radius=0.10, denom_min=0.0, t_max=1.0e9, max_ref_rise_ha=1.0e-6,
    )
    res_full = optimize_mc_pdft_orbitals(
        model, x_vb, evaluator=ev, grid=grid, trust_config=cfg_tight, cache_ao_grid=True, skip_trial_grid_on_guard=False
    )
    res_skip = optimize_mc_pdft_orbitals(
        model, x_vb, evaluator=ev, grid=grid, trust_config=cfg_tight, cache_ao_grid=True, skip_trial_grid_on_guard=True, record_timing_breakdown=True
    )
    assert res_full.stop_category == "safeguard_stop" and res_skip.stop_category == "safeguard_stop"
    assert res_full.stop_reason == res_skip.stop_reason == "ref_rise_guard"
    assert res_skip.timing_breakdown.get("n_trial_grid_skipped", 0) > 0
    assert abs(res_skip.e_pdft_final_ha - res_full.e_pdft_final_ha) < 1.0e-13
    assert float(np.max(np.abs(res_skip.x_opt - res_full.x_opt))) < 1.0e-13

    # Multi-det active space N2 SZ CAS(6,6) (n_dets = 400 > 256): deferred low-space matches full
    deck_n2 = build_block_a_deck("N2", "SZ", 2.074)
    deck_n2.ensure_atom_ids()
    atoms_n2 = list(deck_n2.geometry)
    ints_n2 = build_sto6g_integrals(atoms_n2, "SZ")
    r_n2, m_n2, ne_n2, x0_n2 = _build_general_vb_setup(
        atoms_n2, ints_n2, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck_n2.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    m_vb_n2 = MaskedVB(ints_n2, r_n2, m_n2, ne_n2)
    x_n2 = m_vb_n2.optimize(m_vb_n2.pack(x0_n2), maxiter=200, gtol=1.0e-6).x
    g_n2 = build_molecular_grid([int(_atomic_num(a)) for a in atoms_n2], [[float(c) for c in a.xyz] for a in atoms_n2], grid_level=2)
    ev_n2 = STO6GAOEvaluator(ints_n2.basis, n_prim=6)
    cfg_n2 = MaskedTrustRegionConfig(max_iter=3, trust_radius=0.10, denom_min=0.0, t_max=1.0e9, max_ref_rise_ha=0.25)
    r_std = optimize_mc_pdft_orbitals(
        m_vb_n2, x_n2, evaluator=ev_n2, grid=g_n2, trust_config=cfg_n2, cache_ao_grid=True, trial_need_low_space=True, ci_tol=1.0e-6, z_tol=1.0e-5
    )
    r_def = optimize_mc_pdft_orbitals(
        m_vb_n2, x_n2, evaluator=ev_n2, grid=g_n2, trust_config=cfg_n2, cache_ao_grid=True, trial_need_low_space=False, low_tol=1.0e-5, ci_tol=1.0e-6, z_tol=1.0e-5
    )
    assert abs(r_def.e_pdft_final_ha - r_std.e_pdft_final_ha) < 1.0e-8
    assert r_def.z_vector_residual_final <= 1.0e-5


def test_defaults_off_bit_identity_and_c1_conflict_preserved() -> None:
    """Defaults-off optimization flag and C1 mutual exclusion remain bit-identical."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app

    deck_off = build_block_a_deck("H2O", "SZ", 1.8088)
    deck_off.control.method = "masked_vb"
    deck_off.control.integral_backend = "sto_ng"
    deck_off.control.core_embedding = "all_electron"
    deck_off.control.mc_pdft_functional = "ftpbe"
    deck_off.control.mc_pdft_grid_level = 1
    assert deck_off.control.mc_pdft_optimize_orbitals is False
    out_off = run_localized_vb(deck_off, quiet=True)
    assert "orbital_optimization" not in out_off["mc_pdft"]

    with pytest.raises(ValueError, match="Combination contract C1"):
        ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            pt2_method="pair_domain_pt2",
        )

    app = create_app(data_dir=REPO_ROOT / ".pytest_cache" / "api_refinement_test")
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/vb",
            json={
                "deck": deck_off.to_yaml(),
                "input_format": "yaml",
                "mc_pdft_functional": "ftpbe",
                "mc_pdft_optimize_orbitals": True,
                "pt2_method": "pair_domain_pt2",
            },
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "C1_COMBINATION_CONFLICT"


def test_oo_mc_pdft_refinement_dataset_schema() -> None:
    """Verify the Step B refinement dataset contains explicit convergence status and measurements."""
    if not REFINEMENT_JSON.is_file():
        pytest.skip("data/diagnostics/oo_mc_pdft_refinement.json not yet generated")
    data = json.loads(REFINEMENT_JSON.read_text(encoding="utf-8"))
    assert data["threads_pinned"] == 1
    alt_names = {a["name"] if isinstance(a, dict) else a for a in data["step_size_economics"]["alternatives"]}
    assert data["recommended_alternative"] in alt_names
    for sys_name in ("EO", "TS1"):
        for name, row in data["step_size_economics"]["runs"][sys_name].items():
            assert row["stop_category"] in ("converged", "max_iter", "safeguard_stop")
            assert isinstance(row["converged"], bool)
            assert np.isfinite(row["grad_final_norm_l2"])
    slab = data["slab_profiling"]
    assert slab["refined"]["stop_category"] in ("converged", "max_iter", "safeguard_stop")
    assert len(data["block_b_dz"]["entries"]) == 5
    for row in data["block_b_dz"]["entries"]:
        assert row["oo_ftpbe_vb"]["stop_category"] in ("converged", "max_iter", "safeguard_stop")
        assert np.isfinite(row["delta_e_loc_vs_unrelaxed_cas_mha"])
        assert np.isfinite(row["delta_e_loc_vs_oo_cas_mha"])
