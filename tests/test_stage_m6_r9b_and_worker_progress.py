"""Stage M6 tests: R9b zero-PySCF spin-resolved OO-MC-PDFT & worker progress callbacks."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from phatpsy.api.artifacts import LocalArtifactStore
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.api.worker import run_worker
from phatpsy.dimer import refine_saddle_prfo
from phatpsy.embedding import embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, atom_basis, optimize_masked_vb
from phatpsy.mc_pdft import (
    _ActiveCASCIZVectorEngine,
    build_frozen_slab_pdft_context,
    compute_mc_pdft_orbital_gradient,
    evaluate_mc_pdft_at_x,
    evaluate_mc_pdft_embedded,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.optimize import optimize_geometry
from phatpsy.schema import ATOMIC_NUMBERS, AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import _core_shells_count, _frozen_env_from_atom, run_localized_vb


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_no_ni_spin_resolved_slab_fixture(
    *,
    spin_resolved: bool = True,
    basis: str = "SZ",
) -> Dict[str, Any]:
    """Build active NO + frozen spectator Ni(100) SZ fixture for R9b oracle tests."""
    atoms_act = [
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.0], active=True),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.2], active=True),
    ]
    spec_atom = AtomConfig(
        id="Ni2",
        element="Ni",
        xyz=[0.0, 0.0, 0.0],
        active=False,
        fixed_state=True,
        embedded_state="library://Ni_surface_100_fcc_SZ",
    )
    all_atoms = atoms_act + [spec_atom]
    spec_list = [
        (float(ATOMIC_NUMBERS[a.element]), [float(v) for v in a.xyz], atom_basis(tuple(a.xyz), a.element, basis))
        for a in all_atoms
    ]
    ab_ints, ctx_ab = sto_ng_ao_integrals(spec_list, n_prim=6, return_pyscf_context=True, build_eri=True)
    try:
        from phatpsy.embedding import FrozenEnvironmentAtom

        ni_state_path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "showcase"
            / "states"
            / "ni100_slab_surface_super_cycle_sz.json"
        )
        fe_ni = FrozenEnvironmentAtom.from_embedded_state(
            str(ni_state_path),
            (float(spec_atom.xyz[0]), float(spec_atom.xyz[1]), float(spec_atom.xyz[2])),
            basis_name=basis,
        )
        n_act_ao = sum(len(spec_list[i][2]) for i in range(2))
        n_tot = ab_ints.nao
        core_cols = []
        off = 0
        for ai in range(2):
            z_a, xyz_a, b_a = spec_list[ai]
            nc = _core_shells_count(int(z_a))
            if nc > 0:
                fc = FrozenEnvironmentAtom.from_atomic_rhf(z_a, tuple(xyz_a), b_a, n_occ=nc)
                for ck in range(nc):
                    col = np.zeros(n_tot, dtype=float)
                    col[off : off + len(b_a)] = fc.C_occ[:, ck]
                    core_cols.append(col)
            off += len(b_a)

        c_a_1c, w_a_1c, c_b_1c, w_b_1c = fe_ni.spin_channels()
        C_env_a_list = list(core_cols)
        w_env_a_list = [1.0] * len(core_cols)
        C_env_b_list = list(core_cols)
        w_env_b_list = [1.0] * len(core_cols)
        for j in range(c_a_1c.shape[1]):
            col = np.zeros(n_tot, dtype=float)
            col[n_act_ao:] = c_a_1c[:, j]
            C_env_a_list.append(col)
            w_env_a_list.append(float(w_a_1c[j]))
        for j in range(c_b_1c.shape[1]):
            col = np.zeros(n_tot, dtype=float)
            col[n_act_ao:] = c_b_1c[:, j]
            C_env_b_list.append(col)
            w_env_b_list.append(float(w_b_1c[j]))

        C_ea_raw = np.column_stack(C_env_a_list)
        w_ea_raw = np.asarray(w_env_a_list, dtype=float)
        C_eb_raw = np.column_stack(C_env_b_list)
        w_eb_raw = np.asarray(w_env_b_list, dtype=float)

        S_ab = 0.5 * (ab_ints.S + ab_ints.S.T)

        def _s_orth(C_raw: np.ndarray, w_raw: np.ndarray):
            G = 0.5 * (C_raw.T @ S_ab @ C_raw + (C_raw.T @ S_ab @ C_raw).T)
            wg, vg = np.linalg.eigh(G)
            C_o = C_raw @ (vg @ np.diag(np.maximum(wg, 1.0e-14) ** -0.5) @ vg.T)
            # Build weighted density and natural orbitals in S_ab metric
            D = (C_raw * w_raw[None, :]) @ C_raw.T
            ws, vs = np.linalg.eigh(S_ab)
            Sh = (vs * np.sqrt(np.maximum(ws, 1.0e-14))[None, :]) @ vs.T
            Smh = (vs / np.sqrt(np.maximum(ws, 1.0e-14))[None, :]) @ vs.T
            X = 0.5 * (Sh @ D @ Sh + (Sh @ D @ Sh).T)
            wx, vx = np.linalg.eigh(X)
            keep = wx > 1.0e-12
            return Smh @ vx[:, keep], np.clip(wx[keep], 0.0, 1.0)

        if spin_resolved:
            C_ea, w_ea = _s_orth(C_ea_raw, w_ea_raw)
            C_eb, w_eb = _s_orth(C_eb_raw, w_eb_raw)
            env_sc = (C_ea, w_ea, C_eb, w_eb)
            # Closed-shell projector spans shared doubly-occupied cores + Ni18
            C_proj_raw = np.column_stack(core_cols + [C_eb_raw[:, j] for j in range(len(core_cols), C_eb_raw.shape[1])])
            G_p = 0.5 * (C_proj_raw.T @ S_ab @ C_proj_raw + (C_proj_raw.T @ S_ab @ C_proj_raw).T)
            wp, vp = np.linalg.eigh(G_p)
            C_env_orth = C_proj_raw @ (vp @ np.diag(np.maximum(wp, 1.0e-14) ** -0.5) @ vp.T)
            emb = embed_from_full_integrals(
                ab_ints,
                C_env_orth,
                mode="exact_backprojected",
                pyscf_ctx=ctx_ab,
                C_env_alpha=C_ea_raw,
                occ_weights_alpha=w_ea_raw,
                C_env_beta=C_eb_raw,
                occ_weights_beta=w_eb_raw,
            )
            C_env_for_slab = np.zeros((n_tot, 0), dtype=float)
        else:
            C_proj_raw = np.column_stack(core_cols + [C_eb_raw[:, j] for j in range(len(core_cols), C_eb_raw.shape[1])])
            G_p = 0.5 * (C_proj_raw.T @ S_ab @ C_proj_raw + (C_proj_raw.T @ S_ab @ C_proj_raw).T)
            wp, vp = np.linalg.eigh(G_p)
            C_env_orth = C_proj_raw @ (vp @ np.diag(np.maximum(wp, 1.0e-14) ** -0.5) @ vp.T)
            emb = embed_from_full_integrals(
                ab_ints,
                C_env_orth,
                mode="exact_backprojected",
                pyscf_ctx=ctx_ab,
            )
            env_sc = (C_env_orth, np.ones(C_env_orth.shape[1]), C_env_orth, np.ones(C_env_orth.shape[1]))
            C_env_for_slab = C_env_orth

        # Build MaskedVB model over NO valence orbitals (3 inactive, 4 active, 5e=(3,2))
        roles = ["inactive", "inactive", "inactive", "active", "active", "active", "active"]
        masks = [
            np.arange(0, 5),
            np.arange(5, 10),
            np.arange(0, 10),
            np.arange(0, 10),
            np.arange(0, 10),
            np.arange(0, 10),
            np.arange(0, 10),
        ]
        def _evec(pairs):
            v = np.zeros(emb.nao, dtype=float)
            for idx, val in pairs:
                v[idx] = val
            return v

        # Deterministic NO valence seed aligned with masks [N(0:5), O(5:10), NO(0:10)*5]:
        # N: 0=1s, 1=2s, 2=2px, 3=2py, 4=2pz; O: 5=1s, 6=2s, 7=2px, 8=2py, 9=2pz
        init_orbs = [
            _evec([(1, 1.0)]),
            _evec([(6, 1.0)]),
            _evec([(4, 1.0), (9, -1.0)]),
            _evec([(2, 1.0), (7, 1.0)]),
            _evec([(3, 1.0), (8, 1.0)]),
            _evec([(2, 1.0), (7, -1.0)]),
            _evec([(3, 1.0), (8, -1.0)]),
        ]
        model = MaskedVB(emb, roles, masks, (3, 2))
        x0 = model.pack(init_orbs)
        opt = optimize_masked_vb(model, x0, maxiter=200, gtol=1.0e-8)
        assert opt.success and np.isfinite(float(opt.fun)) and float(opt.fun) < 0.0

        Jm_ab, _ = ab_ints.jk_matrices()
        coul_fn = lambda D: (Jm_ab @ D.ravel()).reshape(n_tot, n_tot)
        all_z = [int(ATOMIC_NUMBERS[a.element]) for a in all_atoms]
        all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
        return {
            "ab_ints": ab_ints,
            "emb": emb,
            "L_bp": emb.L_backproj,
            "C_env_orth": C_env_orth,
            "C_env_for_slab": C_env_for_slab,
            "env_sc": env_sc,
            "coul_fn": coul_fn,
            "all_z": all_z,
            "all_xyz": all_xyz,
            "model": model,
            "x_opt": np.asarray(opt.x, dtype=float),
        }
    finally:
        ctx_ab.close()


# ---------------------------------------------------------------------------
# 1. Pure-NumPy spin-split CAS engine vs PySCF direct_uhf oracle
# ---------------------------------------------------------------------------


def test_spin_split_cas_engine_vs_pyscf_direct_uhf_oracle() -> None:
    from pyscf import fci

    rng = np.random.default_rng(123)
    norb = 4
    nelec = (2, 1)
    h_a = rng.standard_normal((norb, norb)); h_a = 0.5 * (h_a + h_a.T)
    h_b = rng.standard_normal((norb, norb)); h_b = 0.5 * (h_b + h_b.T)
    A = rng.standard_normal((norb, norb, 3))
    eri = np.einsum("ijm,klm->ijkl", A, A)
    eri = 0.25 * (eri + eri.transpose(1, 0, 2, 3) + eri.transpose(0, 1, 3, 2) + eri.transpose(1, 0, 3, 2))
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))

    h_avg = 0.5 * (h_a + h_b)
    h_diff = 0.5 * (h_a - h_b)
    eng = _ActiveCASCIZVectorEngine(norb, nelec)
    e_eng, c_eng = eng.solve_ground_state(h_avg, eri, h1_diff=h_diff, tol=1.0e-13)
    dm1_eng, _ = eng.make_rdm12(c_eng)
    dm1_s_eng = eng.make_rdm1_spin_diff(c_eng)

    e_ref, c_ref = fci.direct_uhf.kernel((h_a, h_b), (eri, eri, eri), norb, nelec, conv_tol=1.0e-14)
    dm1a_ref, dm1b_ref = fci.direct_uhf.make_rdm1s(c_ref, norb, nelec)

    assert abs(float(e_eng) - float(e_ref)) <= 1.0e-12
    assert float(np.max(np.abs(dm1_eng - (dm1a_ref + dm1b_ref)))) <= 1.0e-11
    assert float(np.max(np.abs(dm1_s_eng - (dm1a_ref - dm1b_ref)))) <= 1.0e-11


# ---------------------------------------------------------------------------
# 2. R9b spin-resolved OO-MC-PDFT energy & analytic orbital gradient FD oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("functional", ["ftpbe", "tpbe"])
def test_r9b_spin_resolved_oo_mc_pdft_energy_and_fd_orbital_gradient_oracle(
    functional: str,
) -> None:
    fx = _build_no_ni_spin_resolved_slab_fixture(spin_resolved=True)
    slab_ctx = build_frozen_slab_pdft_context(
        fx["ab_ints"],
        fx["emb"],
        fx["C_env_for_slab"],
        fx["L_bp"],
        fx["all_z"],
        fx["all_xyz"],
        coulomb_eval_fn=fx["coul_fn"],
        grid_level=3,
        cache_ao_grid=True,
        env_spin_channels=fx["env_sc"],
    )
    try:
        model = fx["model"]
        x_opt = fx["x_opt"]
        g_res = compute_mc_pdft_orbital_gradient(
            model,
            x_opt,
            functional=functional,
            slab_ctx=slab_ctx,
            z_tol=1.0e-12,
            ci_tol=1.0e-13,
        )
        # 1. Exact energy parity vs evaluate_mc_pdft_embedded(..., env_spin_channels=...)
        Xi, Xa = model.spaces(model.orbitals(model.unpack_u(g_res.tangent.u_parts)))
        S = 0.5 * (fx["emb"].S + fx["emb"].S.T)
        wi, vi = np.linalg.eigh(0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T))
        Ci = Xi @ (vi @ np.diag(np.maximum(wi, 1.0e-14) ** -0.5) @ vi.T)
        Y = Xa - Ci @ (Ci.T @ S @ Xa)
        wa, va = np.linalg.eigh(0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T))
        Ca = Y @ (va @ np.diag(np.maximum(wa, 1.0e-14) ** -0.5) @ va.T)
        from pyscf import fci
        Jc, Kc = fx["emb"].jk_matrices()[0], fx["emb"].jk_matrices()[1]
        Dc = Ci @ Ci.T
        h_a = fx["emb"].h_alpha
        h_b = fx["emb"].h_beta
        Fc_a = h_a + 2.0 * (Jc @ Dc.ravel()).reshape(S.shape) - (Kc @ Dc.ravel()).reshape(S.shape)
        Fc_b = h_b + 2.0 * (Jc @ Dc.ravel()).reshape(S.shape) - (Kc @ Dc.ravel()).reshape(S.shape)
        eri_act = np.einsum("pqrs,pi,qj,rk,sl->ijkl", fx["emb"].eri, Ca, Ca, Ca, Ca, optimize=True)
        _, cv_ref = fci.direct_uhf.kernel(
            (Ca.T @ Fc_a @ Ca, Ca.T @ Fc_b @ Ca), (eri_act, eri_act, eri_act), 4, (3, 2), conv_tol=1.0e-14
        )
        (d1a, d1b), (d2aa, d2ab, d2bb) = fci.direct_uhf.make_rdm12s(cv_ref, 4, (3, 2))
        d2 = d2aa + d2ab + d2ab.transpose(2, 3, 0, 1) + d2bb
        e_ref = evaluate_mc_pdft_embedded(
            fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
            fx["all_z"], fx["all_xyz"], Ci, Ca, d1a + d1b, d2,
            coulomb_eval_fn=fx["coul_fn"], functional=functional, slab_mode="s1",
            grid=slab_ctx.grid, env_spin_channels=fx["env_sc"], dm1a_act=d1a, dm1b_act=d1b,
        )
        assert abs(g_res.energy_ha - e_ref.energy_ha) <= 1.0e-11

        # 2. Analytic horizontal tangent orbital gradient vs central FD
        n_xi = g_res.g_xi.size
        assert n_xi > 0
        eps = 1.0e-5
        fd_errs = []
        for idx in range(n_xi):
            e_dir = np.zeros(n_xi, dtype=float)
            e_dir[idx] = eps
            xp = model.retract_xi(x_opt, e_dir, tangent=g_res.tangent)
            xm = model.retract_xi(x_opt, -e_dir, tangent=g_res.tangent)
            ep = evaluate_mc_pdft_at_x(model, xp, functional=functional, slab_ctx=slab_ctx, ci_tol=1.0e-13)
            em = evaluate_mc_pdft_at_x(model, xm, functional=functional, slab_ctx=slab_ctx, ci_tol=1.0e-13)
            g_fd = (ep - em) / (2.0 * eps)
            fd_errs.append(abs(float(g_res.g_xi[idx]) - g_fd))
        assert max(fd_errs) <= 1.0e-6, f"R9b {functional} max|g_ana - g_fd|={max(fd_errs):.3e}"
    finally:
        slab_ctx.close()


def test_r9b_closed_shell_equivalence() -> None:
    fx = _build_no_ni_spin_resolved_slab_fixture(spin_resolved=False)
    ctx_cs = build_frozen_slab_pdft_context(
        fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], coulomb_eval_fn=fx["coul_fn"],
        grid_level=3, cache_ao_grid=True, env_spin_channels=None,
    )
    ctx_sp = build_frozen_slab_pdft_context(
        fx["ab_ints"], fx["emb"], np.zeros((fx["ab_ints"].nao, 0)), fx["L_bp"],
        fx["all_z"], fx["all_xyz"], coulomb_eval_fn=fx["coul_fn"],
        grid_level=3, cache_ao_grid=True, env_spin_channels=fx["env_sc"],
    )
    try:
        g_cs = compute_mc_pdft_orbital_gradient(fx["model"], fx["x_opt"], functional="ftpbe", slab_ctx=ctx_cs)
        g_sp = compute_mc_pdft_orbital_gradient(fx["model"], fx["x_opt"], functional="ftpbe", slab_ctx=ctx_sp)
        assert abs(g_cs.energy_ha - g_sp.energy_ha) <= 1.0e-12
        assert float(np.max(np.abs(g_cs.g_xi - g_sp.g_xi))) <= 1.0e-11
    finally:
        ctx_cs.close()
        ctx_sp.close()


# ---------------------------------------------------------------------------
# 3. End-to-end run_localized_vb with spin-resolved OO-MC-PDFT
# ---------------------------------------------------------------------------


def test_r9b_end_to_end_run_localized_vb_oo_mc_pdft_spin_resolved() -> None:
    dk = CalculationDeck(
        title="R9b NO + frozen spin-resolved Ni",
        control=ControlConfig(
            method="masked_vb",
            vb_wavefunction="cas",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            spectator_update="frozen",
            integral_backend="sto_ng",
            sto_ng_primitives=6,
            default_basis="SZ",
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            mc_pdft_slab_mode="s1",
            mc_pdft_grid_level=3,
            mc_pdft_opt_max_iter=15,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["N1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["N1", "O1"]},
                {"role": "active", "atoms": ["N1", "O1"]},
                {"role": "active", "atoms": ["N1", "O1"]},
                {"role": "active", "atoms": ["N1", "O1"]},
                {"role": "active", "atoms": ["N1", "O1"]},
            ],
        ),
        geometry=[
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.0], active=True),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.2], active=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[0.0, 0.0, 0.0],
                active=False,
                fixed_state=True,
                embedded_state="library://Ni_surface_100_fcc_SZ",
            ),
        ],
    )
    res = run_localized_vb(dk, quiet=True)
    assert res["embedding_diagnostics"]["spin_resolved_spectators"] is True
    assert "mc_pdft" in res
    assert "orbital_optimization" in res["mc_pdft"]
    oo = res["mc_pdft"]["orbital_optimization"]
    assert math.isfinite(float(res["mc_pdft"]["energy_ha"]))
    assert float(oo["e_pdft_final_ha"]) <= float(oo["e_pdft_0_ha"]) + 1.0e-10
    assert "energy_decomposition" in res


# ---------------------------------------------------------------------------
# 4. Worker per-cycle progress callbacks (opt, P-RFO, super-cycle, run_worker)
# ---------------------------------------------------------------------------


def test_worker_per_cycle_progress_callbacks_opt_prfo_and_super_cycle(tmp_path: Path) -> None:
    # A. optimize_geometry callback
    dk_h2 = CalculationDeck(
        title="H2 opt progress",
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.8], active=True),
        ],
        control=ControlConfig.localized_vb(
            basis="SZ", method="masked_vb", integral_backend="sto_ng",
            core_embedding="all_electron", environment_embedding="none",
            max_cycles=100, convergence=1.0e-7,
        ),
    )
    opt_events: List[Dict[str, Any]] = []
    opt_res = optimize_geometry(dk_h2, max_steps=6, grad_tol=1.0e-3, quiet=True, progress_callback=opt_events.append)
    assert opt_res.converged is True
    assert len(opt_events) >= 2
    assert [e["cycle"] for e in opt_events] == list(range(len(opt_events)))
    for ev in opt_events:
        assert ev["stage"] == "opt"
        assert math.isfinite(ev["energy_ha"])
        assert ev["grad_norm"] >= 0.0
        assert ev["elapsed_s"] >= 0.0

    # B. refine_saddle_prfo callback
    prfo_events: List[Dict[str, Any]] = []
    refine_saddle_prfo(
        deck=dk_h2, max_cycles=1, force_tol=1.0e-6, hessian_method="forward",
        progress_callback=prfo_events.append, quiet=True,
    )
    assert len(prfo_events) >= 1
    assert prfo_events[0]["stage"] == "prfo"
    assert prfo_events[0]["cycle"] == 0
    assert "curvature" in prfo_events[0]
    assert prfo_events[0]["elapsed_s"] >= 0.0

    # C. Super-cycle callback
    dk_sc = CalculationDeck(
        title="Ni2 super-cycle progress",
        control=ControlConfig(
            method="masked_vb",
            vb_wavefunction="cas",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis="SZ",
            max_super_cycles=2,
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
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
    )
    sc_events: List[Dict[str, Any]] = []
    run_localized_vb(dk_sc, quiet=True, progress_callback=sc_events.append)
    assert len(sc_events) >= 1
    assert all(e["stage"] == "super_cycle" and e["elapsed_s"] >= 0.0 for e in sc_events)
    assert [e["cycle"] for e in sc_events] == sorted(e["cycle"] for e in sc_events)

    # D. End-to-end run_worker forwarding & preserving cloud_run_execution metadata
    store = SQLiteJobStore(tmp_path / "jobs.db")
    art = LocalArtifactStore(tmp_path / "artifacts")
    try:
        from phatpsy.api.storage import JobRecord

        rec = JobRecord(
            job_id="job-m6-opt",
            owner_subject="tester",
            created_at="2026-12-31T00:00:00Z",
            endpoint="/api/v1/opt",
            status="queued",
            deck_yaml=dk_h2.to_yaml(),
            deck_hash="m6test",
            request_json={"max_steps": 5, "grad_tol": 1.0e-3},
            progress={"stage": "queued", "cloud_run_execution": "exec-12345"},
        )
        store.create(rec)
        seen_updates: List[Dict[str, Any]] = []
        orig_update = store.update

        def _spy_update(job_id: str, **kwargs: Any) -> Any:
            if "progress" in kwargs and isinstance(kwargs["progress"], dict):
                seen_updates.append(copy.deepcopy(kwargs["progress"]))
            return orig_update(job_id, **kwargs)

        store.update = _spy_update  # type: ignore[method-assign]
        rc = run_worker("job-m6-opt", store=store, artifact_store=art)
        assert rc == 0
        opt_prog = [p for p in seen_updates if "cycle" in p]
        assert len(opt_prog) >= 2
        assert all(p.get("cloud_run_execution") == "exec-12345" for p in opt_prog)
        assert all(p.get("stage") == "running" and "energy_ha" in p and "grad_norm" in p for p in opt_prog)
        assert seen_updates[-1]["stage"] == "done"

        # E. Non-fatal store error during progress callback
        rec2 = JobRecord(
            job_id="job-m6-nonfatal",
            owner_subject="tester",
            created_at="2026-12-31T00:00:00Z",
            endpoint="/api/v1/opt",
            status="queued",
            deck_yaml=dk_h2.to_yaml(),
            deck_hash="m6test2",
            request_json={"max_steps": 2, "grad_tol": 1.0e-3},
            progress={"stage": "queued"},
        )
        store.create(rec2)

        def _flaky_update(job_id: str, **kwargs: Any) -> Any:
            if "progress" in kwargs and isinstance(kwargs["progress"], dict) and "cycle" in kwargs["progress"]:
                raise RuntimeError("transient Firestore error")
            return orig_update(job_id, **kwargs)

        store.update = _flaky_update  # type: ignore[method-assign]
        assert run_worker("job-m6-nonfatal", store=store, artifact_store=art) == 0
        assert store.get("job-m6-nonfatal").status == "done"
    finally:
        store.close()
