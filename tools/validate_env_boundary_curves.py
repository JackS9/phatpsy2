#!/usr/bin/env python3
"""
Stage 4 Held-Out Validation Runner: full R-curves, interaction energies, and
quantitative demotion boundary radii R_demote(system, eps) for eps in {1.0, 0.2} mHa.

Evaluates the locked Held-Out Validation Set from
``docs/development/env-model-exact-integrals-plan.md`` (never inspected or tuned
during Stages 1-3):
  1. Rare-gas / weakly bound complexes: H2...He, H2...Ne, Ar...HF
  2. Hydrogen-bonded dimers: (H2O)2, (HF)2
  3. Longer-range adsorbate-surface approach: CO/Ni(100), NO/Ni4Ni9(100)

Nickel appears ONLY in this Held-Out Set; the Stage 3.2 Ni screening exponents
(fitted strictly to isolated atomic STO integrals) carry the full transfer burden.

Writes committed JSON (``data/diagnostics/env_boundary_validation.json``) and
Markdown (``data/diagnostics/env_boundary_validation.md``) reports.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.embedding import (
    EmbeddedAOIntegrals,
    FrozenEnvironmentAtom,
    embed_from_full_integrals,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
)
from phatpsy.env_diagnostics import compute_crossover_radius
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.screening_fit import get_internal_screening_exponents, load_internal_screening_preset


def _solve_scf(ints: Any, n_alpha: int, n_beta: int, *, max_iter: int = 160) -> Tuple[float, float]:
    """Solve RHF (n_alpha == n_beta) or UHF (n_alpha != n_beta) in the positive-eigenvalue
    subspace of ``ints.S``, returning ``(total_energy_ha, lambda_min_S_eff)``."""
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, vs = np.linalg.eigh(S)
    keep = ws > 1.0e-6
    lmin = float(np.min(ws[keep]))
    X = vs[:, keep] * (ws[keep] ** -0.5)[None, :]
    n = S.shape[0]
    Jm = ints.eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(ints.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    _, c0 = np.linalg.eigh(X.T @ h @ X)
    Ca = X @ c0[:, :n_alpha]
    Cb = X @ c0[:, :n_beta]
    Da = Ca @ Ca.T
    Db = Cb @ Cb.T
    for _ in range(max_iter):
        Dt = Da + Db
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Fa = h + J - (Km @ Da.ravel()).reshape(n, n)
        Fb = h + J - (Km @ Db.ravel()).reshape(n, n)
        Fa = 0.5 * (Fa + Fa.T)
        Fb = 0.5 * (Fb + Fb.T)
        _, va = np.linalg.eigh(X.T @ Fa @ X)
        _, vb = np.linalg.eigh(X.T @ Fb @ X)
        Da_n = (X @ va[:, :n_alpha]) @ (X @ va[:, :n_alpha]).T
        Db_n = (X @ vb[:, :n_beta]) @ (X @ vb[:, :n_beta]).T
        if max(float(np.max(np.abs(Da_n - Da))), float(np.max(np.abs(Db_n - Db)))) < 1.0e-10:
            Da, Db = Da_n, Db_n
            break
        Da = 0.6 * Da + 0.4 * Da_n
        Db = 0.6 * Db + 0.4 * Db_n
    Dt = Da + Db
    J = (Jm @ Dt.ravel()).reshape(n, n)
    Fa = h + J - (Km @ Da.ravel()).reshape(n, n)
    Fb = h + J - (Km @ Db.ravel()).reshape(n, n)
    e_tot = float(0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + ints.vnn)
    return e_tot, lmin


def _ni_spectator_env(center: Tuple[float, float, float], basis_name: str = "SZ") -> FrozenEnvironmentAtom:
    """Construct a neutral Ni(100) frozen spectator atom ([Ar] 3d^9 4s^1 -> w=[1]*9+[0.9]*5)."""
    bas = atom_basis(center, "Ni", basis_name)
    raw = FrozenEnvironmentAtom.from_atomic_rhf(28.0, center, bas, n_occ=14)
    w_ni = np.array([1.0] * 9 + [0.9] * 5, dtype=float)
    return FrozenEnvironmentAtom(28.0, center, bas, raw.C_occ, occ_weights=w_ni)


def _ni_preset_model_pot() -> Dict[str, Any]:
    """Build Stage 3.2 opt-in Ni screening model_potential dict (Z = 28, zero experimental constants)."""
    table = load_internal_screening_preset()
    rec = table["Ni"]
    exps = list(rec["potential_exponents"])
    # Neutral atom: vcoef = Z_Ni * simplex_weights (sums to 28.0)
    vcoef = [28.0 * float(w) for w in rec["simplex_weights"]]
    return {"vexp": exps, "vcoef": vcoef}


def _summarize_curve(
    system: str,
    family: str,
    basis: str,
    r_vals: List[float],
    e_ref: List[float],
    e_e3: List[float],
    e_mp: List[float],
    lmin_e3: List[float],
    lmin_mp: List[float],
    *,
    ref_label: str,
    extra_mp_preset: Optional[List[float]] = None,
    e_full_active: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Compute interaction curves dE_int(R) = E(R) - E(R_max), errors, and R_demote cutoffs."""
    d_ref = [e - e_ref[-1] for e in e_ref]
    d_e3 = [e - e_e3[-1] for e in e_e3]
    d_mp = [e - e_mp[-1] for e in e_mp]

    err_e3_vs_ref = [a - b for a, b in zip(d_e3, d_ref)]
    err_mp_vs_ref = [a - b for a, b in zip(d_mp, d_ref)]
    err_mp_vs_e3 = [a - b for a, b in zip(d_mp, d_e3)]

    rec: Dict[str, Any] = {
        "system": system,
        "family": family,
        "basis": basis,
        "ref_label": ref_label,
        "r_bohr": [float(r) for r in r_vals],
        "E_ref_ha": [float(x) for x in e_ref],
        "E_e3_ha": [float(x) for x in e_e3],
        "E_mp_ha": [float(x) for x in e_mp],
        "dE_int_ref_ha": [float(x) for x in d_ref],
        "dE_int_e3_ha": [float(x) for x in d_e3],
        "dE_int_mp_ha": [float(x) for x in d_mp],
        "err_int_e3_vs_ref_ha": [float(x) for x in err_e3_vs_ref],
        "err_int_mp_vs_ref_ha": [float(x) for x in err_mp_vs_ref],
        "err_int_mp_vs_e3_ha": [float(x) for x in err_mp_vs_e3],
        "lmin_S_eff_e3": [float(x) for x in lmin_e3],
        "lmin_S_eff_mp": [float(x) for x in lmin_mp],
        "r_demote_1.0_mha": {
            "e3_vs_ref": compute_crossover_radius(r_vals, err_e3_vs_ref, 1.0e-3),
            "mp_vs_ref": compute_crossover_radius(r_vals, err_mp_vs_ref, 1.0e-3),
            "mp_vs_e3": compute_crossover_radius(r_vals, err_mp_vs_e3, 1.0e-3),
        },
        "r_demote_0.2_mha": {
            "e3_vs_ref": compute_crossover_radius(r_vals, err_e3_vs_ref, 2.0e-4),
            "mp_vs_ref": compute_crossover_radius(r_vals, err_mp_vs_ref, 2.0e-4),
            "mp_vs_e3": compute_crossover_radius(r_vals, err_mp_vs_e3, 2.0e-4),
        },
    }
    if extra_mp_preset is not None:
        d_pre = [e - extra_mp_preset[-1] for e in extra_mp_preset]
        err_pre_vs_e3 = [a - b for a, b in zip(d_pre, d_e3)]
        rec["E_mp_preset_ha"] = [float(x) for x in extra_mp_preset]
        rec["dE_int_mp_preset_ha"] = [float(x) for x in d_pre]
        rec["err_int_mp_preset_vs_e3_ha"] = [float(x) for x in err_pre_vs_e3]
        rec["r_demote_1.0_mha"]["mp_preset_vs_e3"] = compute_crossover_radius(r_vals, err_pre_vs_e3, 1.0e-3)
        rec["r_demote_0.2_mha"]["mp_preset_vs_e3"] = compute_crossover_radius(r_vals, err_pre_vs_e3, 2.0e-4)
    if e_full_active is not None:
        d_act = [e - e_full_active[-1] for e in e_full_active]
        err_e3_vs_act = [a - b for a, b in zip(d_e3, d_act)]
        err_mp_vs_act = [a - b for a, b in zip(d_mp, d_act)]
        rec["E_full_active_ha"] = [float(x) for x in e_full_active]
        rec["dE_int_full_active_ha"] = [float(x) for x in d_act]
        rec["err_int_e3_vs_full_active_ha"] = [float(x) for x in err_e3_vs_act]
        rec["err_int_mp_vs_full_active_ha"] = [float(x) for x in err_mp_vs_act]
        rec["r_demote_1.0_mha"]["e3_vs_full_active"] = compute_crossover_radius(r_vals, err_e3_vs_act, 1.0e-3)
        rec["r_demote_1.0_mha"]["mp_vs_full_active"] = compute_crossover_radius(r_vals, err_mp_vs_act, 1.0e-3)
        rec["r_demote_0.2_mha"]["e3_vs_full_active"] = compute_crossover_radius(r_vals, err_e3_vs_act, 2.0e-4)
        rec["r_demote_0.2_mha"]["mp_vs_full_active"] = compute_crossover_radius(r_vals, err_mp_vs_act, 2.0e-4)
    return rec


def run_rare_gas_complexes() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    # 1. H2...He (T-shaped 3D non-collinear, DZ)
    r_h2_rg = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0]
    cH1, cH2 = (-0.70, 0.0, 0.0), (0.70, 0.0, 0.0)
    bH1, bH2 = atom_basis(cH1, "H", "DZ"), atom_basis(cH2, "H", "DZ")
    act_h2 = sto_ng_ao_integrals([(1.0, cH1, bH1), (1.0, cH2, bH2)], n_prim=10)

    for rg_sym, rg_z, rg_nocc in (("He", 2.0, 1), ("Ne", 10.0, 5)):
        e_e1, e_e3, e_mp, l_e3, l_mp = [], [], [], [], []
        for R in r_h2_rg:
            cRG = (0.0, 0.0, float(R))
            bRG = atom_basis(cRG, rg_sym, "DZ")
            env_rg = FrozenEnvironmentAtom.from_atomic_rhf(rg_z, cRG, bRG, n_occ=rg_nocc)
            all_sys = sto_ng_ao_integrals([(1.0, cH1, bH1), (1.0, cH2, bH2), (rg_z, cRG, bRG)], n_prim=10)
            C_env = np.zeros((all_sys.nao, rg_nocc))
            C_env[act_h2.nao :, :] = env_rg.C_occ
            ints_e1 = embed_from_full_integrals(
                all_sys, C_env, active_ao_idx=np.arange(act_h2.nao), mode="exact_backprojected"
            )
            ints_e3 = embed_polyatomic_in_environment(
                act_h2, [1.0, 1.0], [cH1, cH2], [env_rg], n_eta=28, n_phi=14, lmax_exch=10
            )
            ints_mp = embed_model_potential_spectators(act_h2, [1.0, 1.0], [cH1, cH2], [env_rg])
            v1, _ = _solve_scf(ints_e1, 1, 1)
            v3, lm3 = _solve_scf(ints_e3, 1, 1)
            vm, lmm = _solve_scf(ints_mp, 1, 1)
            e_e1.append(v1)
            e_e3.append(v3)
            e_mp.append(vm)
            l_e3.append(lm3)
            l_mp.append(lmm)
        rec = _summarize_curve(
            f"H2...{rg_sym}", "rare_gas", "DZ", r_h2_rg, e_e1, e_e3, e_mp, l_e3, l_mp, ref_label="exact_backprojected_E1"
        )
        records.append(rec)
        print(
            f"  [OK] {rec['system']:14s} R_demote(1.0 mHa): E3={rec['r_demote_1.0_mha']['e3_vs_ref']} "
            f"MP_vs_E1={rec['r_demote_1.0_mha']['mp_vs_ref']} MP_vs_E3={rec['r_demote_1.0_mha']['mp_vs_e3']}",
            flush=True,
        )

    # 3. Ar...HF (SZ, linear F-H...Ar, R = R(F...Ar), r_HF = 1.733 Bohr)
    r_ar_hf = [4.5, 5.0, 5.5, 6.0, 7.0, 8.5, 10.0]
    cF, cH = (0.0, 0.0, 0.0), (0.0, 0.0, 1.733)
    bF, bH = atom_basis(cF, "F", "SZ"), atom_basis(cH, "H", "SZ")
    act_hf = sto_ng_ao_integrals([(9.0, cF, bF), (1.0, cH, bH)], n_prim=8)
    e_e1, e_e3, e_mp, l_e3, l_mp = [], [], [], [], []
    for R in r_ar_hf:
        cAr = (0.0, 0.0, float(R))
        bAr = atom_basis(cAr, "Ar", "SZ")
        env_ar = FrozenEnvironmentAtom.from_atomic_rhf(18.0, cAr, bAr, n_occ=9)
        all_sys = sto_ng_ao_integrals([(9.0, cF, bF), (1.0, cH, bH), (18.0, cAr, bAr)], n_prim=8)
        C_env = np.zeros((all_sys.nao, 9))
        C_env[act_hf.nao :, :] = env_ar.C_occ
        ints_e1 = embed_from_full_integrals(
            all_sys, C_env, active_ao_idx=np.arange(act_hf.nao), mode="exact_backprojected"
        )
        ints_e3 = embed_polyatomic_in_environment(
            act_hf, [9.0, 1.0], [cF, cH], [env_ar], n_eta=24, n_phi=12, lmax_exch=10
        )
        ints_mp = embed_model_potential_spectators(act_hf, [9.0, 1.0], [cF, cH], [env_ar])
        v1, _ = _solve_scf(ints_e1, 5, 5)
        v3, lm3 = _solve_scf(ints_e3, 5, 5)
        vm, lmm = _solve_scf(ints_mp, 5, 5)
        e_e1.append(v1)
        e_e3.append(v3)
        e_mp.append(vm)
        l_e3.append(lm3)
        l_mp.append(lmm)
    rec = _summarize_curve(
        "Ar...HF", "rare_gas", "SZ", r_ar_hf, e_e1, e_e3, e_mp, l_e3, l_mp, ref_label="exact_backprojected_E1"
    )
    records.append(rec)
    print(
        f"  [OK] {rec['system']:14s} R_demote(1.0 mHa): E3={rec['r_demote_1.0_mha']['e3_vs_ref']} "
        f"MP_vs_E1={rec['r_demote_1.0_mha']['mp_vs_ref']} MP_vs_E3={rec['r_demote_1.0_mha']['mp_vs_e3']}",
        flush=True,
    )
    return records


def run_hydrogen_bonded_dimers() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    r_hb = [4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]

    # 4. (H2O)2 (SZ, donor H2O active, acceptor H2O as frozen spectators vs 2-monomer active)
    cO1 = (0.0, 0.0, 0.0)
    cH1 = (0.0, 0.0, 1.81)  # H-bond donor along +z
    cH2 = (1.75, 0.0, -0.46)
    bO1, bH1, bH2 = atom_basis(cO1, "O", "SZ"), atom_basis(cH1, "H", "SZ"), atom_basis(cH2, "H", "SZ")
    act_w1 = sto_ng_ao_integrals([(8.0, cO1, bO1), (1.0, cH1, bH1), (1.0, cH2, bH2)], n_prim=8)

    e_act, e_e1, e_e3, e_mp, l_e3, l_mp = [], [], [], [], [], []
    for R in r_hb:
        cO2 = (0.0, 0.0, float(R))
        cH3 = (1.43, 0.0, float(R) + 1.11)
        cH4 = (-1.43, 0.0, float(R) + 1.11)
        bO2, bH3, bH4 = atom_basis(cO2, "O", "SZ"), atom_basis(cH3, "H", "SZ"), atom_basis(cH4, "H", "SZ")
        all_dim = sto_ng_ao_integrals(
            [(8.0, cO1, bO1), (1.0, cH1, bH1), (1.0, cH2, bH2),
             (8.0, cO2, bO2), (1.0, cH3, bH3), (1.0, cH4, bH4)],
            n_prim=8,
        )
        v_act, _ = _solve_scf(all_dim, 10, 10)
        # Neutral atomic spectator representation of acceptor H2O (O + 2H)
        eO2_raw = FrozenEnvironmentAtom.from_atomic_rhf(8.0, cO2, bO2, n_occ=5)
        eO2 = FrozenEnvironmentAtom(8.0, cO2, bO2, eO2_raw.C_occ, occ_weights=np.array([1.0, 1.0, 1.0, 0.5, 0.5]))
        eH3 = FrozenEnvironmentAtom(1.0, cH3, bH3, np.ones((1, 1)), occ_weights=np.array([0.5]))
        eH4 = FrozenEnvironmentAtom(1.0, cH4, bH4, np.ones((1, 1)), occ_weights=np.array([0.5]))

        # Also exact_backprojected using converged isolated monomer-2 MOs
        mon2 = sto_ng_ao_integrals([(8.0, cO2, bO2), (1.0, cH3, bH3), (1.0, cH4, bH4)], n_prim=8)
        ws2, vs2 = np.linalg.eigh(0.5 * (mon2.S + mon2.S.T))
        X2 = vs2 * (ws2 ** -0.5)[None, :]
        Jm2 = mon2.eri.reshape(mon2.nao ** 2, -1)
        Km2 = np.ascontiguousarray(mon2.eri.transpose(0, 3, 2, 1)).reshape(mon2.nao ** 2, -1)
        _, cv2 = np.linalg.eigh(X2.T @ mon2.h @ X2)
        C2 = X2 @ cv2[:, :5]
        D2 = C2 @ C2.T
        for _ in range(80):
            F2 = mon2.h + 2.0 * (Jm2 @ D2.ravel()).reshape(mon2.nao, -1) - (Km2 @ D2.ravel()).reshape(mon2.nao, -1)
            _, cv2 = np.linalg.eigh(X2.T @ (0.5 * (F2 + F2.T)) @ X2)
            C2 = X2 @ cv2[:, :5]
            D2n = C2 @ C2.T
            if np.max(np.abs(D2n - D2)) < 1e-10:
                break
            D2 = 0.5 * D2 + 0.5 * D2n
        C_env = np.zeros((all_dim.nao, 5))
        C_env[act_w1.nao :, :] = C2
        ints_e1 = embed_from_full_integrals(
            all_dim, C_env, active_ao_idx=np.arange(act_w1.nao), mode="exact_backprojected"
        )
        ints_e3 = embed_polyatomic_in_environment(
            act_w1, [8.0, 1.0, 1.0], [cO1, cH1, cH2], [eO2, eH3, eH4], n_eta=24, n_phi=12, lmax_exch=8
        )
        ints_mp = embed_model_potential_spectators(act_w1, [8.0, 1.0, 1.0], [cO1, cH1, cH2], [eO2, eH3, eH4])
        v1, _ = _solve_scf(ints_e1, 5, 5)
        v3, lm3 = _solve_scf(ints_e3, 5, 5)
        vm, lmm = _solve_scf(ints_mp, 5, 5)
        e_act.append(v_act)
        e_e1.append(v1)
        e_e3.append(v3)
        e_mp.append(vm)
        l_e3.append(lm3)
        l_mp.append(lmm)

    rec = _summarize_curve(
        "(H2O)2", "h_bond", "SZ", r_hb, e_e1, e_e3, e_mp, l_e3, l_mp,
        ref_label="exact_backprojected_E1", e_full_active=e_act,
    )
    records.append(rec)
    print(
        f"  [OK] {rec['system']:14s} R_demote(1.0 mHa): MP_vs_E3={rec['r_demote_1.0_mha']['mp_vs_e3']} "
        f"E3_vs_2mon={rec['r_demote_1.0_mha']['e3_vs_full_active']}",
        flush=True,
    )

    # 5. (HF)2 (SZ, linear F-H...F-H along z)
    cF1, cH1 = (0.0, 0.0, 0.0), (0.0, 0.0, 1.733)
    bF1, bH1 = atom_basis(cF1, "F", "SZ"), atom_basis(cH1, "H", "SZ")
    act_hf1 = sto_ng_ao_integrals([(9.0, cF1, bF1), (1.0, cH1, bH1)], n_prim=8)

    e_act, e_e1, e_e3, e_mp, l_e3, l_mp = [], [], [], [], [], []
    for R in r_hb:
        cF2, cH2 = (0.0, 0.0, float(R)), (0.0, 0.0, float(R) + 1.733)
        bF2, bH2 = atom_basis(cF2, "F", "SZ"), atom_basis(cH2, "H", "SZ")
        all_dim = sto_ng_ao_integrals(
            [(9.0, cF1, bF1), (1.0, cH1, bH1), (9.0, cF2, bF2), (1.0, cH2, bH2)],
            n_prim=8,
        )
        v_act, _ = _solve_scf(all_dim, 10, 10)
        eF2_raw = FrozenEnvironmentAtom.from_atomic_rhf(9.0, cF2, bF2, n_occ=5)
        eF2 = FrozenEnvironmentAtom(9.0, cF2, bF2, eF2_raw.C_occ, occ_weights=np.array([1.0, 1.0, 1.0, 1.0, 0.5]))
        eH2 = FrozenEnvironmentAtom(1.0, cH2, bH2, np.ones((1, 1)), occ_weights=np.array([0.5]))

        mon2 = sto_ng_ao_integrals([(9.0, cF2, bF2), (1.0, cH2, bH2)], n_prim=8)
        ws2, vs2 = np.linalg.eigh(0.5 * (mon2.S + mon2.S.T))
        X2 = vs2 * (ws2 ** -0.5)[None, :]
        Jm2 = mon2.eri.reshape(mon2.nao ** 2, -1)
        Km2 = np.ascontiguousarray(mon2.eri.transpose(0, 3, 2, 1)).reshape(mon2.nao ** 2, -1)
        _, cv2 = np.linalg.eigh(X2.T @ mon2.h @ X2)
        C2 = X2 @ cv2[:, :5]
        D2 = C2 @ C2.T
        for _ in range(80):
            F2 = mon2.h + 2.0 * (Jm2 @ D2.ravel()).reshape(mon2.nao, -1) - (Km2 @ D2.ravel()).reshape(mon2.nao, -1)
            _, cv2 = np.linalg.eigh(X2.T @ (0.5 * (F2 + F2.T)) @ X2)
            C2 = X2 @ cv2[:, :5]
            D2n = C2 @ C2.T
            if np.max(np.abs(D2n - D2)) < 1e-10:
                break
            D2 = 0.5 * D2 + 0.5 * D2n
        C_env = np.zeros((all_dim.nao, 5))
        C_env[act_hf1.nao :, :] = C2
        ints_e1 = embed_from_full_integrals(
            all_dim, C_env, active_ao_idx=np.arange(act_hf1.nao), mode="exact_backprojected"
        )
        ints_e3 = embed_polyatomic_in_environment(
            act_hf1, [9.0, 1.0], [cF1, cH1], [eF2, eH2], n_eta=24, n_phi=12, lmax_exch=8
        )
        ints_mp = embed_model_potential_spectators(act_hf1, [9.0, 1.0], [cF1, cH1], [eF2, eH2])
        v1, _ = _solve_scf(ints_e1, 5, 5)
        v3, lm3 = _solve_scf(ints_e3, 5, 5)
        vm, lmm = _solve_scf(ints_mp, 5, 5)
        e_act.append(v_act)
        e_e1.append(v1)
        e_e3.append(v3)
        e_mp.append(vm)
        l_e3.append(lm3)
        l_mp.append(lmm)

    rec = _summarize_curve(
        "(HF)2", "h_bond", "SZ", r_hb, e_e1, e_e3, e_mp, l_e3, l_mp,
        ref_label="exact_backprojected_E1", e_full_active=e_act,
    )
    records.append(rec)
    print(
        f"  [OK] {rec['system']:14s} R_demote(1.0 mHa): MP_vs_E3={rec['r_demote_1.0_mha']['mp_vs_e3']} "
        f"E3_vs_2mon={rec['r_demote_1.0_mha']['e3_vs_full_active']}",
        flush=True,
    )
    return records


def run_adsorbate_ni_surface_curves() -> List[Dict[str, Any]]:
    """Evaluate CO/Ni(100) and NO/Ni4Ni9(100) outer-ring spectator boundary curves.
    Nickel appears ONLY here in the Held-Out Set; Stage 3.2 Ni screening exponents
    carry the full transfer burden."""
    records: List[Dict[str, Any]] = []
    z_grid = [3.2, 3.8, 4.5, 5.5, 6.5, 7.5, 8.5]
    ni_mp_preset = _ni_preset_model_pot()

    # 4 nearest-neighbor surface Ni spectators around (0,0,0) on Ni(100) (a_NN = 4.70 Bohr)
    surf_coords = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
    sub_coords = [
        (2.35, 2.35, -3.32), (-2.35, 2.35, -3.32), (2.35, -2.35, -3.32), (-2.35, -2.35, -3.32)
    ]
    surf_envs = [_ni_spectator_env(c, "SZ") for c in surf_coords]
    sub_envs = [_ni_spectator_env(c, "SZ") for c in sub_coords]

    # 6. CO/Ni(100): upright CO approaching 4-Ni surface ring
    e_e3, e_mp, e_pre, l_e3, l_mp = [], [], [], [], []
    for z in z_grid:
        cC = (0.0, 0.0, float(z))
        cO = (0.0, 0.0, float(z) + 2.132)
        bC, bO = atom_basis(cC, "C", "SZ"), atom_basis(cO, "O", "SZ")
        act_co = sto_ng_ao_integrals([(6.0, cC, bC), (8.0, cO, bO)], n_prim=8)
        ints_e3 = embed_polyatomic_in_environment(
            act_co, [6.0, 8.0], [cC, cO], surf_envs, n_eta=20, n_phi=10, lmax_exch=8
        )
        ints_mp = embed_model_potential_spectators(act_co, [6.0, 8.0], [cC, cO], surf_envs)
        ints_pre = embed_model_potential_spectators(
            act_co, [6.0, 8.0], [cC, cO], surf_envs,
            spectator_model_potentials=[ni_mp_preset] * len(surf_envs),
        )
        v3, lm3 = _solve_scf(ints_e3, 7, 7)
        vm, lmm = _solve_scf(ints_mp, 7, 7)
        vp, _ = _solve_scf(ints_pre, 7, 7)
        e_e3.append(v3)
        e_mp.append(vm)
        e_pre.append(vp)
        l_e3.append(lm3)
        l_mp.append(lmm)

    rec_co = _summarize_curve(
        "CO/Ni(100)", "adsorbate_surface", "SZ", z_grid, e_e3, e_e3, e_mp, l_e3, l_mp,
        ref_label="exact_joint_pk_E3", extra_mp_preset=e_pre,
    )
    records.append(rec_co)
    print(
        f"  [OK] {rec_co['system']:14s} R_demote(1.0 mHa): MP_vs_E3={rec_co['r_demote_1.0_mha']['mp_vs_e3']} "
        f"MP_NiPreset_vs_E3={rec_co['r_demote_1.0_mha']['mp_preset_vs_e3']} "
        f"lmin_MP={min(l_mp):.4f}",
        flush=True,
    )

    # 7. NO/Ni4Ni9(100): open-shell doublet NO approaching 8-Ni (4 surface + 4 subsurface) spectator cluster
    ring8_envs = surf_envs + sub_envs
    e_e3, e_mp, e_pre, l_e3, l_mp = [], [], [], [], []
    for z in z_grid:
        cN = (0.0, 0.0, float(z))
        cO = (0.0, 0.0, float(z) + 2.175)
        bN, bO = atom_basis(cN, "N", "SZ"), atom_basis(cO, "O", "SZ")
        act_no = sto_ng_ao_integrals([(7.0, cN, bN), (8.0, cO, bO)], n_prim=8)
        ints_e3 = embed_polyatomic_in_environment(
            act_no, [7.0, 8.0], [cN, cO], ring8_envs, n_eta=18, n_phi=8, lmax_exch=8
        )
        ints_mp = embed_model_potential_spectators(act_no, [7.0, 8.0], [cN, cO], ring8_envs)
        ints_pre = embed_model_potential_spectators(
            act_no, [7.0, 8.0], [cN, cO], ring8_envs,
            spectator_model_potentials=[ni_mp_preset] * len(ring8_envs),
        )
        v3, lm3 = _solve_scf(ints_e3, 8, 7)
        vm, lmm = _solve_scf(ints_mp, 8, 7)
        vp, _ = _solve_scf(ints_pre, 8, 7)
        e_e3.append(v3)
        e_mp.append(vm)
        e_pre.append(vp)
        l_e3.append(lm3)
        l_mp.append(lmm)

    rec_no = _summarize_curve(
        "NO/Ni4Ni9(100)", "adsorbate_surface", "SZ", z_grid, e_e3, e_e3, e_mp, l_e3, l_mp,
        ref_label="exact_joint_pk_E3", extra_mp_preset=e_pre,
    )
    records.append(rec_no)
    print(
        f"  [OK] {rec_no['system']:14s} R_demote(1.0 mHa): MP_vs_E3={rec_no['r_demote_1.0_mha']['mp_vs_e3']} "
        f"MP_NiPreset_vs_E3={rec_no['r_demote_1.0_mha']['mp_preset_vs_e3']} "
        f"lmin_MP={min(l_mp):.4f}",
        flush=True,
    )
    return records


def _fmt_r(val: Optional[float], r_min: float, r_max: float) -> str:
    if val is None:
        return f">{r_max:.1f}"
    if val <= r_min + 1.0e-9:
        return f"<={r_min:.1f}"
    return f"{val:.2f}"


def render_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    lines: List[str] = [
        "# Stage 4 Held-Out Validation: Full R-Curves & Demotion Boundary Contract",
        "",
        f"- **Generated:** `{meta['generated_utc']}`",
        f"- **Held-Out systems ({len(payload['records'])}):** `{', '.join(r['system'] for r in payload['records'])}`",
        "- **Operative gate:** `|Delta E_env(R)| <= 1.0 mHa` on interaction energies `Delta E_int(R) = E(R) - E(R_max)` "
        "in the non-bonded regime (`0.2 mHa` recorded as conservative bound).",
        "- **Nickel transfer note:** Nickel appeared **only** in this Held-Out Set (strictly excluded from Stage 1/3 Calibration). "
        "The Stage 3.2 Ni screening exponents (`Z = 28`, `K = 6`, fitted solely to isolated Ni atomic STO integrals) "
        "carry the full transfer burden on `CO/Ni(100)` and `NO/Ni4Ni9(100)`.",
        "",
        "## Quantitative Demotion Boundary Table (Bohr)",
        "",
        "| System | Family | Basis | Ref | R_demote(1.0 mHa) MP vs E3 | R_demote(0.2 mHa) MP vs E3 | "
        "R_demote(1.0 mHa) MP vs Ref | R_demote(0.2 mHa) MP vs Ref | min lambda_min(S_eff) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in payload["records"]:
        r_min, r_max = min(r["r_bohr"]), max(r["r_bohr"])
        r1 = r["r_demote_1.0_mha"]
        r02 = r["r_demote_0.2_mha"]
        lines.append(
            f"| {r['system']} | {r['family']} | {r['basis']} | {r['ref_label']} | "
            f"{_fmt_r(r1['mp_vs_e3'], r_min, r_max)} | {_fmt_r(r02['mp_vs_e3'], r_min, r_max)} | "
            f"{_fmt_r(r1['mp_vs_ref'], r_min, r_max)} | {_fmt_r(r02['mp_vs_ref'], r_min, r_max)} | "
            f"{min(r['lmin_S_eff_mp']):.4f} |"
        )
    lines.append("")

    # Hydrogen-bond 2-monomer polarization/CT boundary table
    lines.append("## Hydrogen-Bond Polarization & Charge-Transfer Onset vs 2-Monomer Active (Bohr)")
    lines.append("")
    lines.append("| System | R_boundary(1.0 mHa) E3 vs 2-mon | R_boundary(0.2 mHa) E3 vs 2-mon | R_boundary(1.0 mHa) MP vs 2-mon |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for r in payload["records"]:
        if "e3_vs_full_active" not in r["r_demote_1.0_mha"]:
            continue
        r_min, r_max = min(r["r_bohr"]), max(r["r_bohr"])
        lines.append(
            f"| {r['system']} | {_fmt_r(r['r_demote_1.0_mha']['e3_vs_full_active'], r_min, r_max)} | "
            f"{_fmt_r(r['r_demote_0.2_mha']['e3_vs_full_active'], r_min, r_max)} | "
            f"{_fmt_r(r['r_demote_1.0_mha']['mp_vs_full_active'], r_min, r_max)} |"
        )
    lines.append("")

    # Nickel transfer table (exact L=0 vs Stage 3.2 opt-in Ni preset)
    lines.append("## Nickel Transfer Test: Exact L=0 vs Stage 3.2 Opt-In Ni Screening Preset (z in Bohr)")
    lines.append("")
    lines.append("| System | z_demote(1.0 mHa) MP(L=0) vs E3 | z_demote(0.2 mHa) MP(L=0) vs E3 | "
                 "z_demote(1.0 mHa) MP(Ni preset) vs E3 | z_demote(0.2 mHa) MP(Ni preset) vs E3 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for r in payload["records"]:
        if "mp_preset_vs_e3" not in r["r_demote_1.0_mha"]:
            continue
        r_min, r_max = min(r["r_bohr"]), max(r["r_bohr"])
        lines.append(
            f"| {r['system']} | {_fmt_r(r['r_demote_1.0_mha']['mp_vs_e3'], r_min, r_max)} | "
            f"{_fmt_r(r['r_demote_0.2_mha']['mp_vs_e3'], r_min, r_max)} | "
            f"{_fmt_r(r['r_demote_1.0_mha']['mp_preset_vs_e3'], r_min, r_max)} | "
            f"{_fmt_r(r['r_demote_0.2_mha']['mp_preset_vs_e3'], r_min, r_max)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("data/diagnostics/env_boundary_validation.json"),
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("data/diagnostics/env_boundary_validation.md"),
    )
    args = parser.parse_args(argv)

    print("Running Stage 4 Held-Out Validation Set (7 systems across 3 families)...", flush=True)
    records = (
        run_rare_gas_complexes()
        + run_hydrogen_bonded_dimers()
        + run_adsorbate_ni_surface_curves()
    )

    payload: Dict[str, Any] = {
        "metadata": {
            "stage": "Stage 4 — Environment Model Exact Integrals Plan (Held-Out Validation)",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "held_out_only": True,
            "nickel_transfer_note": (
                "Nickel appeared only in the Held-Out Set; Stage 3.2 Ni screening exponents "
                "(Z=28, K=6, fitted solely to isolated Ni STO integrals) carry the full transfer burden."
            ),
            "operative_gate_ha": 1.0e-3,
            "conservative_bound_ha": 2.0e-4,
        },
        "records": records,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown(payload), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
