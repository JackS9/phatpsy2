"""OO-MC-PDFT Step A verification suite: analytic orbital gradient, FD gate (<1e-7),
Variant O1 Z-vector, Option J1 frozen-slab decomposition, rotational invariance, and schema C1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    _ActiveCASCIZVectorEngine,
    build_frozen_slab_pdft_context,
    build_molecular_grid,
    compute_mc_pdft_orbital_gradient,
    eval_ontop_xc,
    eval_ontop_xc_derivs,
    eval_pbe_xc_spin,
    eval_pbe_xc_spin_vxc,
    evaluate_mc_pdft,
    evaluate_mc_pdft_at_x,
    evaluate_mc_pdft_embedded,
)
from phatpsy.schema import CalculationDeck, ControlConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP_A_PATH = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_a.json"


def _central_fd_4pt(fn, x0: np.ndarray, q_dir: np.ndarray, model, ts, h: float = 1.0e-5) -> float:
    e_p1 = fn(model.retract_xi(x0, h * q_dir, tangent=ts))
    e_m1 = fn(model.retract_xi(x0, -h * q_dir, tangent=ts))
    e_p2 = fn(model.retract_xi(x0, 2.0 * h * q_dir, tangent=ts))
    e_m2 = fn(model.retract_xi(x0, -2.0 * h * q_dir, tangent=ts))
    return float((-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * h))


def _basis_rot_vector(ints, x_ref: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply an identical orbital permutation/rotation check by testing transformed AO coords."""
    # Helper builds rotated molecule rather than rotating AO vector manually
    raise NotImplementedError


def test_pbe_spin_vxc_matches_libxc_and_fd() -> None:
    """Analytic eval_pbe_xc_spin_vxc matches PySCF Libxc first derivatives and FD (<1e-11)."""
    from pyscf.dft import libxc

    rng = np.random.default_rng(7)
    ra = rng.uniform(0.01, 2.5, 48)
    rb = rng.uniform(0.01, 2.5, 48)
    # Include spin-unpolarized and near-stationary gradient points
    rb[:8] = ra[:8]
    ga = rng.uniform(-1.5, 1.5, (3, 48))
    gb = rng.uniform(-1.5, 1.5, (3, 48))
    ga[:, :4] = 0.0
    gb[:, :4] = 0.0

    vxc = eval_pbe_xc_spin_vxc(ra, rb, ga, gb, rho_floor=1.0e-15)

    # Compare vs Libxc PBE,PBE spin=1 (expects (rho_a_4, rho_b_4) with [rho, gx, gy, gz])
    rho_a_in = np.vstack([ra, ga])
    rho_b_in = np.vstack([rb, gb])
    _, vx, _, _ = libxc.eval_xc("PBE,", (rho_a_in, rho_b_in), spin=1, deriv=1)
    _, vc, _, _ = libxc.eval_xc(",PBE", (rho_a_in, rho_b_in), spin=1, deriv=1)

    vrho_ref_a = vx[0][:, 0] + vc[0][:, 0]
    vrho_ref_b = vx[0][:, 1] + vc[0][:, 1]
    assert np.max(np.abs(vxc["v_rho_a"] - vrho_ref_a)) < 1.0e-11
    assert np.max(np.abs(vxc["v_rho_b"] - vrho_ref_b)) < 1.0e-11

    vsig = vx[1] + vc[1]
    vg_ref_a = 2.0 * vsig[:, 0][None, :] * ga + vsig[:, 1][None, :] * gb
    vg_ref_b = 2.0 * vsig[:, 2][None, :] * gb + vsig[:, 1][None, :] * ga
    assert np.max(np.abs(vxc["v_grad_a"] - vg_ref_a)) < 1.0e-11
    assert np.max(np.abs(vxc["v_grad_b"] - vg_ref_b)) < 1.0e-11

    # Also cross-check against 4-pt central FD of eval_pbe_xc_spin (h = 1e-4)
    h = 1.0e-4

    def _pbe_scalar_edens(r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
        ex_v, ec_v = eval_pbe_xc_spin(r_a, r_b, ga, gb, rho_floor=1.0e-15)
        return (r_a + r_b) * (ex_v + ec_v)

    for is_a, key in ((True, "v_rho_a"), (False, "v_rho_b")):
        def _eval_s(d: float, _a: bool = is_a) -> np.ndarray:
            return _pbe_scalar_edens(ra + (d if _a else 0.0), rb + (d if not _a else 0.0))
        fd = (-_eval_s(2.0 * h) + 8.0 * _eval_s(h) - 8.0 * _eval_s(-h) + _eval_s(-2.0 * h)) / (12.0 * h)
        assert np.max(np.abs(vxc[key] - fd)) < 1.0e-10


def test_ontop_xc_derivs_match_fd_ftpbe_and_tpbe() -> None:
    """Analytic eval_ontop_xc_derivs matches 4-pt central FD across all ftPBE R regimes (<1e-10)."""
    # Span R in [0.1, 0.85], [0.91, 1.14], and [1.18, 1.5]
    rho = np.array([0.5, 1.2, 0.8, 0.4, 0.9, 1.1, 0.6, 1.5], dtype=float)
    R_target = np.array([0.2, 0.75, 0.92, 1.00, 1.08, 1.14, 1.20, 1.45], dtype=float)
    pi_val = 0.25 * R_target * (rho ** 2)
    rng = np.random.default_rng(19)
    grad_rho = rng.uniform(-0.4, 0.4, (3, len(rho)))
    grad_pi = rng.uniform(-0.2, 0.2, (3, len(rho)))

    derivs = eval_ontop_xc_derivs(rho, grad_rho, pi_val, grad_pi, functional="ftpbe")
    h = 5.0e-6

    def _fd(r, gr, p, gp):
        res = eval_ontop_xc(r, gr, p, gp, functional="ftpbe")
        return r * res["eps_ot"]

    def _fd4_scalar(eval_fn):
        return (-eval_fn(2.0 * h) + 8.0 * eval_fn(h) - 8.0 * eval_fn(-h) + eval_fn(-2.0 * h)) / (12.0 * h)

    v_r_fd = _fd4_scalar(lambda d: _fd(rho + d, grad_rho, pi_val, grad_pi))
    v_p_fd = _fd4_scalar(lambda d: _fd(rho, grad_rho, pi_val + d, grad_pi))
    assert np.max(np.abs(derivs["v_rho"] - v_r_fd)) < 1.0e-10
    assert np.max(np.abs(derivs["v_pi"] - v_p_fd)) < 1.0e-10

    for d in range(3):
        dr = np.zeros_like(grad_rho)
        dr[d] = 1.0
        vg_fd = _fd4_scalar(lambda s: _fd(rho, grad_rho + s * dr, pi_val, grad_pi))
        gp_fd = _fd4_scalar(lambda s: _fd(rho, grad_rho, pi_val, grad_pi + s * dr))
        assert np.max(np.abs(derivs["v_grad_rho"][d] - vg_fd)) < 1.0e-10
        assert np.max(np.abs(derivs["v_grad_pi"][d] - gp_fd)) < 1.0e-10

    # Diagnostic tPBE away from R=1 kink matches FD cleanly; verify kink right at R=1
    tp_idx = np.array([0, 1, 6, 7])
    t_derivs = eval_ontop_xc_derivs(rho[tp_idx], grad_rho[:, tp_idx], pi_val[tp_idx], functional="tpbe")
    def _fd_tp(r, gr, p):
        res = eval_ontop_xc(r, gr, p, functional="tpbe")
        return r * res["eps_ot"]
    h_tp = 1.0e-4
    v_p_tp_fd = (
        -_fd_tp(rho[tp_idx], grad_rho[:, tp_idx], pi_val[tp_idx] + 2.0 * h_tp)
        + 8.0 * _fd_tp(rho[tp_idx], grad_rho[:, tp_idx], pi_val[tp_idx] + h_tp)
        - 8.0 * _fd_tp(rho[tp_idx], grad_rho[:, tp_idx], pi_val[tp_idx] - h_tp)
        + _fd_tp(rho[tp_idx], grad_rho[:, tp_idx], pi_val[tp_idx] - 2.0 * h_tp)
    ) / (12.0 * h_tp)
    assert np.max(np.abs(t_derivs["v_pi"] - v_p_tp_fd)) < 1.0e-10

    # Quantify ftPBE smoothness vs tPBE R=1 piecewise jump
    d_below = eval_ontop_xc_derivs(np.array([0.8]), np.array([[0.1], [0.05], [-0.02]]), np.array([0.25 * (1.0 - 1e-4) * 0.64]), np.zeros((3, 1)), functional="tpbe")
    d_above = eval_ontop_xc_derivs(np.array([0.8]), np.array([[0.1], [0.05], [-0.02]]), np.array([0.25 * (1.0 + 1e-4) * 0.64]), np.zeros((3, 1)), functional="tpbe")
    assert abs(float(d_below["v_pi"][0] - d_above["v_pi"][0])) > 1.0e-3  # nonzero tPBE R=1 derivative jump

    d_ft_below = eval_ontop_xc_derivs(np.array([0.8]), np.array([[0.1], [0.05], [-0.02]]), np.array([0.25 * (1.0 - 1e-5) * 0.64]), np.zeros((3, 1)), functional="ftpbe")
    d_ft_above = eval_ontop_xc_derivs(np.array([0.8]), np.array([[0.1], [0.05], [-0.02]]), np.array([0.25 * (1.0 + 1e-5) * 0.64]), np.zeros((3, 1)), functional="ftpbe")
    assert abs(float(d_ft_below["v_pi"][0] - d_ft_above["v_pi"][0])) < 1.0e-4  # C^2 continuous ftPBE


def test_pure_numpy_casci_matches_pyscf_fci() -> None:
    """_ActiveCASCIZVectorEngine reproduces pyscf.fci energy and RDMs to <1e-11."""
    from pyscf import ao2mo, fci

    rng = np.random.default_rng(42)
    for norb, nelec in ((4, (2, 2)), (5, (3, 2))):
        M = rng.normal(0.0, 0.3, (norb, norb))
        h1 = 0.5 * (M + M.T)
        V = rng.normal(0.0, 0.1, (norb, norb, norb, norb))
        eri = 0.25 * (V + V.transpose(1, 0, 2, 3) + V.transpose(0, 1, 3, 2) + V.transpose(1, 0, 3, 2))
        eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))

        e_ref, c_ref = fci.direct_spin1.kernel(h1, ao2mo.restore(8, eri, norb), norb, nelec)
        dm1_ref, dm2_ref = fci.direct_spin1.make_rdm12(c_ref, norb, nelec)
        dm2_ref_sym = 0.25 * (
            dm2_ref
            + dm2_ref.transpose(1, 0, 2, 3)
            + dm2_ref.transpose(0, 1, 3, 2)
            + dm2_ref.transpose(1, 0, 3, 2)
        )
        dm2_ref_sym = 0.5 * (dm2_ref_sym + dm2_ref_sym.transpose(2, 3, 0, 1))

        eng = _ActiveCASCIZVectorEngine(norb, nelec)
        e_our, c_our = eng.solve_ground_state(h1, eri)
        dm1_our, dm2_our = eng.make_rdm12(c_our)
        assert abs(e_our - float(e_ref)) < 1.0e-11
        assert abs(abs(float(np.dot(c_our, c_ref.ravel()))) - 1.0) < 1.0e-10
        assert np.max(np.abs(dm1_our - dm1_ref)) < 1.0e-11
        assert np.max(np.abs(dm2_our - dm2_ref_sym)) < 1.0e-11


def test_block_davidson_and_deflated_zvector_near_degenerate() -> None:
    """Block Davidson + deflated PCG handles >256-det near-degenerate (1e-4 Ha gap) spaces."""
    rng = np.random.default_rng(314)
    norb, nelec = 6, (3, 3)  # N_det = 400 > 256 -> Block Davidson + Deflated PCG
    eng = _ActiveCASCIZVectorEngine(norb, nelec)
    M = rng.normal(0.0, 0.0005, (norb, norb))
    h1 = 0.5 * (M + M.T) + np.diag([-2.0, -2.0, -0.5, -0.5 + 1.2e-4, 0.6, 1.2])
    V = rng.normal(0.0, 0.0008, (norb, norb, norb, norb))
    eri = 0.25 * (V + V.transpose(1, 0, 2, 3) + V.transpose(0, 1, 3, 2) + V.transpose(1, 0, 3, 2))
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))

    e0, c0, low_evals, low_evecs, low_res = eng.solve_ground_state(
        h1, eri, tol=1.0e-11, return_low_space=True
    )
    h_eff_c, eri_c, _ = eng._pack_h_and_eri(h1, eri)
    res_c0 = float(np.linalg.norm(eng._sigma(c0, h_eff_c, eri_c) - e0 * c0))
    assert res_c0 < 1.0e-11
    assert len(low_evals) >= 2 and (low_evals[1] - e0) < 1.0e-2

    # Build dense exact H_400 reference to check true E0 and z_dense
    H_dense = np.empty((eng.n_dets, eng.n_dets), dtype=np.float64)
    eye = np.eye(eng.n_dets, dtype=np.float64)
    for col in range(eng.n_dets):
        H_dense[:, col] = eng._sigma(eye[col], h_eff_c, eri_c)
    H_dense = 0.5 * (H_dense + H_dense.T)
    ev_ref, ec_ref = np.linalg.eigh(H_dense)
    assert abs(e0 - float(ev_ref[0])) < 1.0e-11

    M2 = rng.normal(0.0, 0.15, (norb, norb))
    h1_p = 0.5 * (M2 + M2.T)
    V2 = rng.normal(0.0, 0.04, (norb, norb, norb, norb))
    eri_p = 0.25 * (V2 + V2.transpose(1, 0, 2, 3) + V2.transpose(0, 1, 3, 2) + V2.transpose(1, 0, 3, 2))
    eri_p = 0.5 * (eri_p + eri_p.transpose(2, 3, 0, 1))

    z_defl, z_res = eng.solve_z_vector(
        h1, eri, e0, c0, h1_p, eri_p, tol=1.0e-10,
        low_evals=low_evals, low_evecs=low_evecs, low_res=low_res,
    )
    assert z_res < 1.0e-10

    h_eff_p, eri_p_pk, _ = eng._pack_h_and_eri(h1_p, eri_p)
    g_ci = 2.0 * eng._sigma(c0, h_eff_p, eri_p_pk)
    rhs = -(g_ci - float(np.dot(c0, g_ci)) * c0)
    z_dense = np.zeros_like(c0)
    for k in range(1, eng.n_dets):
        vk = ec_ref[:, k]
        z_dense += (float(np.dot(vk, rhs)) / float(ev_ref[k] - ev_ref[0])) * vk
    z_dense -= float(np.dot(c0, z_dense)) * c0
    assert np.linalg.norm(z_defl - z_dense) < 1.0e-9


def test_analytic_orbital_gradient_matches_fd_all_tangent_dirs() -> None:
    """Design note §1.4 gate: analytic Variant O1 ftPBE gradient matches 4-pt central FD (<1e-7)."""
    from phatpsy.correlation_remainder import _atomic_num, _build_general_vb_setup, build_block_a_deck, build_sto6g_integrals
    from phatpsy.localized_vb import MaskedVB

    # 1. Closed-shell H2O DZ (bond_local) + open-shell stretched NO DZ (R = 3.0 Bohr)
    configs = [
        ("H2O", "DZ", 1.8088, 0),
        ("NO", "DZ", 3.0, 1),
    ]
    for mol_name, basis, r_bohr, spin_ex in configs:
        deck = build_block_a_deck(mol_name, basis, r_bohr)
        deck.ensure_atom_ids()
        atoms = list(deck.geometry)
        ints = build_sto6g_integrals(atoms, basis)
        roles, masks, nelec_act, x0 = _build_general_vb_setup(
            atoms, ints, "bond_local", "all_electron", spin_ex, 0,
            vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x_use = model.optimize(model.pack(x0), maxiter=200, gtol=1.0e-6).x
        # Slightly perturb off exact VB minimum so CI & orbital gradients are generic/non-zero
        ts_0 = model.horizontal_tangent_space(x_use)
        if ts_0.total_dim > 0:
            rng = np.random.default_rng(123)
            x_use = model.retract_xi(x_use, rng.normal(0.0, 0.03, ts_0.total_dim), tangent=ts_0)

        az = [int(_atomic_num(a)) for a in atoms]
        axyz = [[float(c) for c in a.xyz] for a in atoms]
        grid = build_molecular_grid(az, axyz, grid_level=2, grid_prune="nwchem_prune", radii_adjust="treutler")
        ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)

        grad_res = compute_mc_pdft_orbital_gradient(
            model, x_use, functional="ftpbe", evaluator=ao_eval, grid=grid
        )

        # Energy matches existing single-point Stage 2b evaluate_mc_pdft to < 1e-12 Ha
        orbs = model.orbitals(model.unpack_u(grad_res.tangent.u_parts))
        Xi, Xa = model.spaces(orbs)
        Gi = 0.5 * (Xi.T @ ints.S @ Xi + (Xi.T @ ints.S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ci = Xi @ ((vi * (np.maximum(wi, 1.0e-14) ** -0.5)[None, :]) @ vi.T)
        if Xa.shape[1] > 0:
            Y = Xa - Ci @ (Ci.T @ ints.S @ Xa)
            wy, vy = np.linalg.eigh(0.5 * (Y.T @ ints.S @ Y + (Y.T @ ints.S @ Y).T))
            Ca = Y @ ((vy * (np.maximum(wy, 1.0e-14) ** -0.5)[None, :]) @ vy.T)
        else:
            Ca = np.zeros((ints.nao, 0), dtype=float)
        sp_ref = evaluate_mc_pdft(
            ints, az, axyz, Ci, Ca, grad_res.dm1_act, grad_res.dm2_act,
            functional="ftpbe", evaluator=ao_eval, grid=grid,
        )
        assert abs(grad_res.energy_ha - sp_ref.energy_ha) < 1.0e-12

        # Check EVERY horizontal tangent direction against 4-pt central FD (energy-only + warm CI)
        def _eval_energy(x_vec: np.ndarray, _c0=grad_res.civec) -> float:
            return evaluate_mc_pdft_at_x(
                model, x_vec, functional="ftpbe", evaluator=ao_eval, grid=grid, ci_state=[_c0]
            )

        ts = grad_res.tangent
        max_err = 0.0
        for idx_dir in range(ts.total_dim):
            q = np.zeros(ts.total_dim, dtype=float)
            q[idx_dir] = 1.0
            fd_val = _central_fd_4pt(_eval_energy, x_use, q, model, ts, h=1.0e-5)
            err = abs(float(grad_res.g_xi[idx_dir]) - fd_val)
            max_err = max(max_err, err)
        assert max_err < 1.0e-7, f"{mol_name} {basis} FD mismatch {max_err:.3e}"


def test_frozen_slab_context_matches_full_cluster_s1_energy_and_fd_gradient() -> None:
    """Option J1 FrozenSlabPDFTContext matches full S1 single-point energy (<1e-12) and FD (<1e-7)."""
    from phatpsy.correlation_remainder import _atomic_num, _build_general_vb_setup
    from phatpsy.embedding import embed_from_full_integrals
    from phatpsy.localized_vb import MaskedVB
    from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
    from phatpsy.schema import AtomConfig
    from phatpsy.vb_driver import atom_basis

    # Small Ni2 + NO embedded cluster (active: Ni1, N1, O1 listed first; spectator: Ni2)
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

    # Simple spinless spectator density built from doubly occupied orbitals on Ni2 (14 orbs = 28 e)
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

    emb_ints = embed_from_full_integrals(
        ab_ints, C_env_orth, active_ao_idx=act_ao_idx, mode="exact_backprojected", pyscf_ctx=pyscf_ctx
    )
    # 1-active-atom Ni1+NO compact valence CAS(3e,4o) under exact_backprojected cores (21 val e)
    vb_specs = (
        [{"role": "inactive", "atoms": ["Ni1"]} for _ in range(4)]
        + [{"role": "inactive", "atoms": ["N1", "O1"]} for _ in range(5)]
        + [{"role": "active", "atoms": ["Ni1", "N1", "O1"]} for _ in range(4)]
    )
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        act_atoms, emb_ints, "custom", "exact_backprojected", 1, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    model = MaskedVB(emb_ints, roles, masks, nelec_act)
    x_use = model.pack(x0)

    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
    coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx, D_mat)[0]
    slab_ctx = build_frozen_slab_pdft_context(
        ab_ints, emb_ints, C_env_orth, emb_ints.L_backproj, all_z, all_xyz,
        coulomb_eval_fn=coul_fn, grid_level=2,
    )

    grad_res = compute_mc_pdft_orbital_gradient(
        model, x_use, functional="ftpbe", slab_ctx=slab_ctx
    )

    # Verify exact Option S1 energy parity against evaluate_mc_pdft_embedded
    orbs = model.orbitals(model.unpack_u(grad_res.tangent.u_parts))
    Xi, Xa = model.spaces(orbs)
    Gi = 0.5 * (Xi.T @ emb_ints.S @ Xi + (Xi.T @ emb_ints.S @ Xi).T)
    wi, vi = np.linalg.eigh(Gi)
    Ci = Xi @ ((vi * (np.maximum(wi, 1.0e-14) ** -0.5)[None, :]) @ vi.T)
    Y = Xa - Ci @ (Ci.T @ emb_ints.S @ Xa)
    wy, vy = np.linalg.eigh(0.5 * (Y.T @ emb_ints.S @ Y + (Y.T @ emb_ints.S @ Y).T))
    Ca = Y @ ((vy * (np.maximum(wy, 1.0e-14) ** -0.5)[None, :]) @ vy.T)
    sp_emb = evaluate_mc_pdft_embedded(
        ab_ints, emb_ints, C_env_orth, emb_ints.L_backproj, all_z, all_xyz,
        Ci, Ca, grad_res.dm1_act, grad_res.dm2_act,
        coulomb_eval_fn=coul_fn, functional="ftpbe", slab_mode="s1",
        evaluator=slab_ctx.ao_eval, grid=slab_ctx.grid,
    )
    # At |E| ~ 1755.54 Ha, 1 ULP = np.spacing(|E|) = 2.2737e-13 Ha (1e-12 Ha was ~4.4 ULPs).
    # FrozenSlabPDFTContext decomposes E via embedded_ints 4-index ERIs and cached (ao_v @ L_bp) @ C_act,
    # whereas evaluate_mc_pdft_embedded uses full-cluster PySCF J(D_tot) and ao_v @ (L_bp @ C_act).
    # Observed difference: 0-3 ULPs (macOS Accelerate, 25x pinned & unpinned) and 5 ULPs (Linux OpenBLAS CI).
    assert abs(grad_res.energy_ha - sp_emb.energy_ha) <= 8 * np.spacing(abs(sp_emb.energy_ha))

    # Check sample of horizontal tangent directions (active + inactive) vs 4-pt central FD
    ts = grad_res.tangent
    def _eval_e(x_vec: np.ndarray, _c0=grad_res.civec) -> float:
        return evaluate_mc_pdft_at_x(
            model, x_vec, functional="ftpbe", slab_ctx=slab_ctx, ci_state=[_c0]
        )

    test_indices = list(range(0, ts.total_dim, max(1, ts.total_dim // 8)))[:10]
    if ts.total_dim - 1 not in test_indices:
        test_indices.append(ts.total_dim - 1)
    max_err = 0.0
    for idx_dir in test_indices:
        q = np.zeros(ts.total_dim, dtype=float)
        q[idx_dir] = 1.0
        fd_val = _central_fd_4pt(_eval_e, x_use, q, model, ts, h=1.0e-5)
        max_err = max(max_err, abs(float(grad_res.g_xi[idx_dir]) - fd_val))
    assert max_err < 1.0e-7, f"Ni2+NO S1 FD mismatch {max_err:.3e}"


def test_grid_rotational_invariance_oo_gradient() -> None:
    """Design note §3.2: arbitrary 3D rotation leaves ftPBE E and ||g_PDFT||_2 invariant (<1e-5)."""
    from phatpsy.correlation_remainder import _atomic_num, _build_general_vb_setup, build_block_a_deck, build_sto6g_integrals
    from phatpsy.localized_vb import MaskedVB

    def _rot_matrix(theta: float, phi: float) -> np.ndarray:
        Rz = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                       [math.sin(theta), math.cos(theta), 0.0],
                       [0.0, 0.0, 1.0]])
        Rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, math.cos(phi), -math.sin(phi)],
                       [0.0, math.sin(phi), math.cos(phi)]])
        return Rz @ Rx

    deck0 = build_block_a_deck("H2O", "DZ", 1.8088)
    deck0.ensure_atom_ids()
    R = _rot_matrix(math.radians(37.0), math.radians(61.0))

    vals = []
    for rot in (np.eye(3), R):
        atoms_r = [
            deck0.geometry[i].__class__(
                id=deck0.geometry[i].id,
                element=deck0.geometry[i].element,
                xyz=(rot @ np.asarray(deck0.geometry[i].xyz, dtype=float)).tolist(),
                active=deck0.geometry[i].active,
                fixed=deck0.geometry[i].fixed,
                basis=deck0.geometry[i].basis,
            )
            for i in range(len(deck0.geometry))
        ]
        ints = build_sto6g_integrals(atoms_r, "DZ")
        roles, masks, nelec_act, x0 = _build_general_vb_setup(
            atoms_r, ints, "bond_local", "all_electron", 0, 0,
            vb_orbital_specs=deck0.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x_opt = model.optimize(model.pack(x0), maxiter=200, gtol=1.0e-6).x
        res = compute_mc_pdft_orbital_gradient(
            model, x_opt, functional="ftpbe", grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler"
        )
        vals.append((res.energy_ha, res.grad_pdft_norm_l2))

    assert abs(vals[0][0] - vals[1][0]) < 1.0e-5
    assert abs(vals[0][1] - vals[1][1]) < 1.0e-5


def test_schema_defaults_off_bit_identity_and_c1_contract() -> None:
    """Defaults-off mc_pdft_optimize_orbitals=False preserves YAML bit-identity and enforces C1."""
    cfg_default = ControlConfig()
    assert cfg_default.mc_pdft_optimize_orbitals is False
    d_def = cfg_default.to_dict()
    assert "mc_pdft_optimize_orbitals" not in d_def

    # YAML round-trip when explicitly enabled
    deck = CalculationDeck.from_yaml(REPO_ROOT / "examples/EO_localized_vb.yaml")
    yaml_before = deck.to_yaml()
    deck_rt = CalculationDeck.from_yaml(yaml_before)
    assert deck_rt.control.mc_pdft_optimize_orbitals is False
    assert deck_rt.to_yaml() == yaml_before

    cfg_oo = ControlConfig.from_dict({"mc_pdft_functional": "ftpbe", "mc_pdft_optimize_orbitals": True})
    assert cfg_oo.mc_pdft_optimize_orbitals is True
    assert cfg_oo.to_dict()["mc_pdft_optimize_orbitals"] is True

    # Combination contract C1: cannot combine mc_pdft_optimize_orbitals with pt2_method
    with pytest.raises(ValueError, match="Combination contract C1"):
        ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True, pt2_method="pair_domain_pt2")
    with pytest.raises(ValueError, match="Combination contract C1"):
        ControlConfig(mc_pdft_optimize_orbitals=True, pt2_method="pair_domain_pt2")


def test_step_a_diagnostic_dataset_gates() -> None:
    """Verify generated data/diagnostics/oo_mc_pdft_step_a.json satisfies Step A gates."""
    if not STEP_A_PATH.exists():
        pytest.skip("Step A diagnostic dataset not generated yet")
    data = json.loads(STEP_A_PATH.read_text(encoding="utf-8"))
    assert data["stage"] == "oo_mc_pdft_step_a"
    assert data["primary_functional"] == "ftpbe"

    # 1. FD verification gate < 1e-7 Ha/rad on all diagnostic systems
    fd_rows = data["fd_verification"]
    assert len(fd_rows) >= 4
    for row in fd_rows:
        assert row["max_abs_err_ha_per_rad"] < 1.0e-7

    # 2. All 6 Stage 3b rows present in 1-step trust diagnostic (ftPBE + tPBE)
    diag_rows = data["one_step_diagnostics"]
    assert len(diag_rows) == 6
    for row in diag_rows:
        assert "ftpbe" in row and "tpbe" in row
        ft = row["ftpbe"]
        assert ft["grad_pdft_norm_l2"] > 0.0
        assert ft["trust_step_norm"] > 0.0
        assert ft["delta_e_1step_mha"] < 0.0
        assert abs(ft["n_elec_integrated_0"] - row["n_elec_expected"]) < 1.0e-3
        assert row["pt2_stage3b_reference"]["grad_pt2_norm_l2"] > 0.0

    # 3. Grid rotational invariance check
    for rot_row in data["grid_consistency"]:
        assert abs(rot_row["delta_energy_rot_ha"]) < 1.0e-5
