"""Diagnostic helpers for BOVB breathing-leg measurement (Test 3 leg).

Implements the estimators locked in ``docs/development/bovb-breathing-leg-design-note.md``:
- Within-mask Pipek-Mezey orthogonal localization of the converged ``MaskedVB``
  active orbitals (preserving all declared domain masks and ``E_VB`` to < 1e-10 Ha).
- Exact orthonormal Löwdin VB configuration weights ``W(n) = sum_{I in n} |C_I|^2``
  and covalent/ionic classification by ionicity order ``q(n) = sum_p max(0, n_p - 1)``.
- Per-configuration orbital-breathing endpoints within the declared domain masks
  using the exact analytical gradient (including the exact Fréchet derivative of
  symmetric Löwdin orthonormalization).
- Strictly variational, overlap-collapse-free 1D non-orthogonal CI breathing scan
  ``E_sub(alpha) = generalized_ci_energy(dets(alpha), ints)`` over ``alpha in [0, 1]``
  using the pre-existing Löwdin-cofactor solver in ``phatpsy/localized_vb.py``.
- Exact ``(B)`` 1-RDM / ``(A)`` 2-RDM cumulant closure check at ``alpha_opt`` via
  ``run_1rdm_decomposition``.

Governance: Diagnostic measurement only. Contains NO BOVB solver or production VB
modifications.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from phatpsy.correlation_remainder import (
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_SPECS,
    BLOCK_E_BASES,
    BLOCK_E_ORDER,
    BLOCK_E_SPECS,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    ORACLE_TOL_HA,
    THRESHOLDS,
    _atomic_num,
    _build_block_d_system,
    _build_block_e_system,
    _build_embedded_slab_integrals,
    _orthonormalize_spaces,
    _recover_vb_convergence,
    _solve_subspace_lowest,
    build_sto6g_integrals,
    pin_single_thread_env,
    run_1rdm_decomposition,
)
from phatpsy.localized_vb import (
    MaskedVB,
    _fci_ground_state,
    expectation,
    generalized_ci_energy,
    orthonormal_mo_guess,
    pyscf_mean_field,
)
from phatpsy.vb_driver import _build_general_vb_setup, build_surface_reaction_vb_specs

DEFAULT_LOCKED_DATASET = Path("data/diagnostics/correlation_remainder.json")
DEFAULT_BOVB_LEG_OUTPUT = Path("data/diagnostics/bovb_breathing_leg.json")

ALPHA_COARSE_GRID: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)

BOVB_LEG_BLOCK_D_SYSTEMS: Tuple[str, ...] = (
    "NO_mol_tilted_S3",
    "NO_eta2_precursor",
    "N_hollow_O_bridge",
    "N_bridge_O_hollow",
)

BOVB_LEG_ENTRY_LIST: Tuple[Tuple[str, str, str], ...] = (
    # Block (b): EO -> AA path in DZ and DZP (10 points)
    *[("b", pt, "DZ") for pt in BLOCK_B_ORDER],
    *[("b", pt, "DZP") for pt in BLOCK_B_ORDER],
    # Block (d): NO/Ni4/Ni9(100) four relaxed minima in SZ (4 points)
    *[("d", sys_name, BLOCK_D_BASIS) for sys_name in BOVB_LEG_BLOCK_D_SYSTEMS],
    # Block (e): conjugated pi systems in DZ and DZP (4 points)
    *[("e", sys_name, bas) for bas in BLOCK_E_BASES for sys_name in BLOCK_E_ORDER],
)


def _sym_sqrt(S: np.ndarray) -> np.ndarray:
    """Symmetric positive-definite square root S^{1/2}."""
    Ms = 0.5 * (S + S.T)
    w, v = np.linalg.eigh(Ms)
    return v @ np.diag(np.sqrt(np.maximum(w, 1.0e-14))) @ v.T


def pipek_mezey_within_masks(
    Ca: np.ndarray,
    S: np.ndarray,
    atom_of: Sequence[int],
    active_masks: Sequence[np.ndarray],
    *,
    max_sweeps: int = 100,
    tol: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pipek-Mezey orthogonal localization restricted to identical-mask active groups."""
    n_a = Ca.shape[1]
    if n_a <= 1:
        return Ca.copy(), np.eye(n_a, dtype=float)

    atom_arr = np.asarray(atom_of, dtype=int)
    unique_atoms = sorted(set(int(a) for a in atom_arr))
    atom_slices = [np.where(atom_arr == a)[0] for a in unique_atoms]

    S_half = _sym_sqrt(S)
    C_orth = S_half @ Ca

    groups: Dict[Tuple[int, ...], List[int]] = {}
    for p, mask in enumerate(active_masks):
        key = tuple(sorted(int(i) for i in mask))
        groups.setdefault(key, []).append(p)

    U = np.eye(n_a, dtype=float)

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        m = len(idxs)
        U_sub = np.eye(m, dtype=float)
        C_sub = C_orth[:, idxs]
        Q = np.array([C_sub[sl, :].T @ C_sub[sl, :] for sl in atom_slices], dtype=float)

        for _ in range(max_sweeps):
            max_delta = 0.0
            for i in range(m):
                for j in range(i + 1, m):
                    q_ii = Q[:, i, i]
                    q_jj = Q[:, j, j]
                    q_ij = Q[:, i, j]
                    diff = q_ii - q_jj
                    A_ij = float(np.sum(q_ij * q_ij - 0.25 * diff * diff))
                    B_ij = float(np.sum(q_ij * diff))
                    if abs(A_ij) < 1.0e-15 and abs(B_ij) < 1.0e-15:
                        continue
                    g1 = 0.25 * np.arctan2(B_ij, -A_ij)
                    candidates = [0.0, g1, g1 + 0.25 * np.pi, g1 - 0.25 * np.pi]
                    best_g = 0.0
                    best_val = -A_ij
                    for g in candidates:
                        val = -A_ij * np.cos(4.0 * g) + B_ij * np.sin(4.0 * g)
                        if val > best_val + 1.0e-15:
                            best_val = val
                            best_g = g
                    if abs(best_g) < 1.0e-14:
                        continue
                    c = float(np.cos(best_g))
                    s = float(np.sin(best_g))
                    u_i = U_sub[:, i].copy()
                    u_j = U_sub[:, j].copy()
                    U_sub[:, i] = c * u_i + s * u_j
                    U_sub[:, j] = -s * u_i + c * u_j

                    qi = Q[:, :, i].copy()
                    qj = Q[:, :, j].copy()
                    Q[:, :, i] = c * qi + s * qj
                    Q[:, :, j] = -s * qi + c * qj
                    qi_r = Q[:, i, :].copy()
                    qj_r = Q[:, j, :].copy()
                    Q[:, i, :] = c * qi_r + s * qj_r
                    Q[:, j, :] = -s * qi_r + c * qj_r

                    max_delta = max(max_delta, best_val - (-A_ij))
            if max_delta < tol:
                break

        for local_k in range(m):
            col = Ca[:, idxs] @ U_sub[:, local_k]
            k_max = int(np.argmax(np.abs(col)))
            if col[k_max] < 0.0:
                U_sub[:, local_k] = -U_sub[:, local_k]

        for r_i, gi in enumerate(idxs):
            for r_j, gj in enumerate(idxs):
                U[gi, gj] = U_sub[r_i, r_j]

    return Ca @ U, U


def extract_configuration_weights_and_rdms(
    civec: np.ndarray,
    n_a: int,
    nelec_act: Tuple[int, int],
    *,
    weight_target: float = 0.95,
    max_dets: int = 20,
) -> Dict[str, Any]:
    """Extract exact orthonormal Löwdin weights and top-M determinant / configuration RDMs."""
    from pyscf import fci
    from pyscf.fci import cistring

    na_str = cistring.make_strings(range(n_a), nelec_act[0])
    nb_str = cistring.make_strings(range(n_a), nelec_act[1])
    c2 = np.asarray(civec, dtype=float) ** 2

    shifts = np.arange(n_a, dtype=np.int64)[None, :]
    occ_a = ((np.asarray(na_str, dtype=np.int64)[:, None] >> shifts) & 1).astype(np.int8)
    occ_b = ((np.asarray(nb_str, dtype=np.int64)[:, None] >> shifts) & 1).astype(np.int8)

    pow3 = 3 ** np.arange(n_a, dtype=np.int64)
    key_a = occ_a @ pow3
    key_b = occ_b @ pow3

    nz_ia, nz_ib = np.where(c2 > 1.0e-16)
    nz_keys = key_a[nz_ia] + key_b[nz_ib]
    nz_w = c2[nz_ia, nz_ib]

    unique_keys, inv = np.unique(nz_keys, return_inverse=True)
    weights_arr = np.bincount(inv, weights=nz_w)

    def _decode_occ(key: int) -> Tuple[int, ...]:
        out = []
        rem = int(key)
        for _ in range(n_a):
            out.append(rem % 3)
            rem //= 3
        return tuple(out)

    w_cov = 0.0
    w_ion = 0.0
    weights_by_q: Dict[str, float] = {}
    occ_to_uidx: Dict[Tuple[int, ...], Tuple[int, float]] = {}
    for u_idx, key in enumerate(unique_keys):
        w = float(weights_arr[u_idx])
        occ = _decode_occ(int(key))
        q = sum(max(0, n - 1) for n in occ)
        if q == 0:
            w_cov += w
        else:
            w_ion += w
        q_key = str(q)
        weights_by_q[q_key] = weights_by_q.get(q_key, 0.0) + w
        occ_to_uidx[occ] = (u_idx, w)

    # Select top-M determinants covering weight_target (capped at max_dets)
    det_order = np.argsort(-nz_w, kind="mergesort")
    selected_dets: List[Dict[str, Any]] = []
    cum_w = 0.0
    seen_occs: List[Tuple[int, ...]] = []
    seen_occ_set = set()
    for pos in det_order:
        if len(selected_dets) >= max_dets:
            break
        ia = int(nz_ia[pos])
        ib = int(nz_ib[pos])
        w_d = float(nz_w[pos])
        sa = int(na_str[ia])
        sb = int(nb_str[ib])
        occ = tuple(((sa >> p) & 1) + ((sb >> p) & 1) for p in range(n_a))
        q = sum(max(0, n - 1) for n in occ)
        selected_dets.append(
            {
                "ia": ia,
                "ib": ib,
                "sa": sa,
                "sb": sb,
                "occ": occ,
                "ionicity": int(q),
                "weight": w_d,
            }
        )
        if occ not in seen_occ_set:
            seen_occ_set.add(occ)
            seen_occs.append(occ)
        cum_w += w_d
        if cum_w >= weight_target:
            break

    # Build normalized spin-coupled RDMs for each unique spatial configuration in selected_dets
    selected_configs: List[Dict[str, Any]] = []
    for occ in seen_occs:
        u_idx, w_cfg = occ_to_uidx[occ]
        mask_det = inv == u_idx
        det_ia = nz_ia[mask_det]
        det_ib = nz_ib[mask_det]
        ci_sub = np.zeros_like(civec, dtype=float)
        ci_sub[det_ia, det_ib] = civec[det_ia, det_ib] / np.sqrt(w_cfg)
        dm1a_n, dm1b_n = fci.direct_spin1.make_rdm1s(ci_sub, n_a, nelec_act)
        dm1_n, dm2_n = fci.direct_spin1.make_rdm12(ci_sub, n_a, nelec_act)
        q = sum(max(0, n - 1) for n in occ)
        selected_configs.append(
            {
                "occ": occ,
                "ionicity": int(q),
                "weight": float(w_cfg),
                "n_dets": int(det_ia.size),
                "dm1a": dm1a_n,
                "dm1b": dm1b_n,
                "dm1": dm1_n,
                "dm2": dm2_n,
            }
        )

    return {
        "n_configs_total": int(len(unique_keys)),
        "weight_sum": float(np.sum(weights_arr)),
        "w_covalent": float(w_cov),
        "w_ionic": float(w_ion),
        "weights_by_ionicity": {k: float(v) for k, v in sorted(weights_by_q.items(), key=lambda kv: int(kv[0]))},
        "weight_sampled": float(cum_w),
        "selected_dets": selected_dets,
        "selected_configs": selected_configs,
    }


def _s_orthonormal_basis(S: np.ndarray, idx: np.ndarray, project_out: Optional[np.ndarray] = None) -> np.ndarray:
    """Build an S-orthonormal basis B (nao, d) for span(e_idx) optionally S-orthogonal to project_out."""
    n = S.shape[0]
    m = len(idx)
    E = np.zeros((n, m), dtype=float)
    E[idx, np.arange(m)] = 1.0
    S_sub = 0.5 * (S[np.ix_(idx, idx)] + S[np.ix_(idx, idx)].T)
    w, v = np.linalg.eigh(S_sub)
    keep = w > 1.0e-12
    Q = E @ (v[:, keep] / np.sqrt(w[keep])[None, :])

    if project_out is None or project_out.shape[1] == 0:
        return Q

    A = project_out.T @ S @ Q
    _, svals, Vt = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(svals > 1.0e-10))
    V_null = Vt[rank:, :].T
    return Q @ V_null


def fixed_config_energy_and_grad(
    ints,
    Xi: np.ndarray,
    Xa: np.ndarray,
    occ_vec: np.ndarray,
    J_coeff: np.ndarray,
    K_coeff: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact energy and analytic gradient (G_Xi, G_Xa) for a fixed spatial configuration."""
    S, h = ints.S, ints.h
    n = ints.nao
    n_a = Xa.shape[1]
    I = np.eye(n, dtype=float)
    Jm, Km = ints.jk_matrices()

    if Xi.shape[1] > 0:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        if wi[0] < 1.0e-10 or not np.all(np.isfinite(wi)):
            return 1.0e8, np.zeros_like(Xi), np.zeros_like(Xa), np.zeros_like(Xi), np.zeros_like(Xa)
        Ni = vi @ np.diag(wi ** -1.0) @ vi.T
        Ci = Xi @ (vi @ np.diag(wi ** -0.5) @ vi.T)
        Dc = Ci @ Ci.T
        Jc = (Jm @ Dc.ravel()).reshape(n, n)
        Kc = (Km @ Dc.ravel()).reshape(n, n)
    else:
        Ni = np.zeros((0, 0), dtype=float)
        Ci = np.zeros((n, 0), dtype=float)
        Dc = np.zeros((n, n), dtype=float)
        Jc = np.zeros((n, n), dtype=float)
        Kc = np.zeros((n, n), dtype=float)

    Fc = h + 2.0 * Jc - Kc
    e_core = float(np.sum(Dc * (h + Fc)))

    Y = Xa - Dc @ S @ Xa if Xi.shape[1] > 0 else Xa
    Gy = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
    wy, vy = np.linalg.eigh(Gy)
    if wy[0] < 1.0e-10 or not np.all(np.isfinite(wy)):
        return 1.0e8, np.zeros_like(Xi), np.zeros_like(Xa), Ci, np.zeros_like(Xa)
    sw = np.sqrt(wy)
    T = vy @ np.diag(1.0 / sw) @ vy.T
    Ca = Y @ T

    D_cols = (Ca[:, None, :] * Ca[None, :, :]).reshape(n * n, n_a)
    J_orb = (Jm @ D_cols).reshape(n, n, n_a)
    K_orb = (Km @ D_cols).reshape(n, n, n_a)

    Fc_Ca = Fc @ Ca
    e_1act = float(np.sum(occ_vec * np.sum(Ca * Fc_Ca, axis=0)))

    V_flat = J_orb.reshape(n * n, n_a) @ J_coeff.T + K_orb.reshape(n * n, n_a) @ K_coeff.T
    V_orb = V_flat.reshape(n, n, n_a)

    V_Ca = np.einsum("mnp,np->mp", V_orb, Ca, optimize=True)
    e_2act = 0.5 * float(np.sum(Ca * V_Ca))
    e_tot = float(e_core + ints.vnn + e_1act + e_2act)

    G_Ca = 2.0 * (Fc_Ca * occ_vec[None, :] + V_Ca)

    K_sym = 0.5 * (Y.T @ G_Ca + G_Ca.T @ Y)
    Kt = vy.T @ K_sym @ vy
    denom = (sw[:, None] * sw[None, :]) * (sw[:, None] + sw[None, :])
    H_mat = Kt / denom
    W_sym = vy @ H_mat @ vy.T
    G_Y = G_Ca @ T - 2.0 * (S @ Y @ W_sym)
    G_Xa = (I - S @ Dc) @ G_Y if Xi.shape[1] > 0 else G_Y

    if Xi.shape[1] > 0:
        Pa = (Ca * occ_vec[None, :]) @ Ca.T
        Jpa = (Jm @ Pa.ravel()).reshape(n, n)
        Kpa = (Km @ Pa.ravel()).reshape(n, n)
        A = 2.0 * Fc + 2.0 * Jpa - Kpa - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni
    else:
        G_Xi = np.zeros_like(Xi)

    return e_tot, G_Xi, G_Xa, Ci, Ca


def _compute_config_breathing_endpoint(
    ints,
    Xi_0: np.ndarray,
    Xa_0: np.ndarray,
    m_inactive: Sequence[np.ndarray],
    m_active: Sequence[np.ndarray],
    occ: Tuple[int, ...],
    dm2_n: np.ndarray,
    *,
    maxiter: int = 60,
    gtol: float = 1.0e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sign-aligned raw breathing endpoint (Xi_b, Xa_b) within declared masks."""
    S = ints.S
    n_i = Xi_0.shape[1]
    n_a = Xa_0.shape[1]
    occ_vec = np.asarray(occ, dtype=float)

    J_coeff = np.zeros((n_a, n_a), dtype=float)
    K_coeff = np.zeros((n_a, n_a), dtype=float)
    for p in range(n_a):
        for r in range(n_a):
            J_coeff[p, r] = float(dm2_n[p, p, r, r])
            if p != r:
                K_coeff[p, r] = float(dm2_n[p, r, r, p])

    B_list: List[np.ndarray] = []
    u0_list: List[np.ndarray] = []
    for k in range(n_i):
        B = _s_orthonormal_basis(S, m_inactive[k], project_out=None)
        u0 = B.T @ S @ Xi_0[:, k]
        norm_u0 = float(np.linalg.norm(u0))
        assert abs(norm_u0 - 1.0) < 1.0e-9
        B_list.append(B)
        u0_list.append(u0 / norm_u0)

    mask_keys = [tuple(sorted(int(i) for i in m)) for m in m_active]
    for p in range(n_a):
        same_mask_others = [q for q in range(n_a) if q != p and mask_keys[q] == mask_keys[p]]
        C_others = Xa_0[:, same_mask_others] if same_mask_others else np.zeros((ints.nao, 0), dtype=float)
        B = _s_orthonormal_basis(S, m_active[p], project_out=C_others)
        u0 = B.T @ S @ Xa_0[:, p]
        norm_u0 = float(np.linalg.norm(u0))
        assert abs(norm_u0 - 1.0) < 1.0e-9
        B_list.append(B)
        u0_list.append(u0 / norm_u0)

    dims = [u.size for u in u0_list]
    offsets = np.cumsum([0] + dims)
    u0_flat = np.concatenate(u0_list)

    def _unpack(u_flat: np.ndarray):
        u_hat_list, norms, cols_i, cols_a = [], [], [], []
        for idx_k, B in enumerate(B_list):
            seg = u_flat[offsets[idx_k] : offsets[idx_k + 1]]
            nrm = float(np.linalg.norm(seg))
            if nrm < 1.0e-14:
                nrm = 1.0
                u_hat = u0_list[idx_k].copy()
            else:
                u_hat = seg / nrm
            u_hat_list.append(u_hat)
            norms.append(nrm)
            vec = B @ u_hat
            if idx_k < n_i:
                cols_i.append(vec)
            else:
                cols_a.append(vec)
        Xi = np.column_stack(cols_i) if cols_i else np.zeros((ints.nao, 0), dtype=float)
        Xa = np.column_stack(cols_a) if cols_a else np.zeros((ints.nao, 0), dtype=float)
        return u_hat_list, norms, Xi, Xa

    def _fg(u_flat: np.ndarray):
        u_hat_list, norms, Xi, Xa = _unpack(u_flat)
        ev, G_Xi, G_Xa, _, _ = fixed_config_energy_and_grad(ints, Xi, Xa, occ_vec, J_coeff, K_coeff)
        g_parts = []
        for idx_k, B in enumerate(B_list):
            g_col = G_Xi[:, idx_k] if idx_k < n_i else G_Xa[:, idx_k - n_i]
            g_u = B.T @ g_col
            u_hat = u_hat_list[idx_k]
            g_parts.append((g_u - float(u_hat @ g_u) * u_hat) / norms[idx_k])
        return float(ev), np.concatenate(g_parts)

    res = minimize(_fg, u0_flat, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "gtol": gtol})
    _, _, Xi_b, Xa_b = _unpack(res.x)

    # Align signs with (Xi_0, Xa_0) for smooth interpolation along alpha in [0, 1]
    for k in range(n_i):
        if float(Xi_b[:, k] @ S @ Xi_0[:, k]) < 0.0:
            Xi_b[:, k] *= -1.0
    for p in range(n_a):
        if float(Xa_b[:, p] @ S @ Xa_0[:, p]) < 0.0:
            Xa_b[:, p] *= -1.0
    return Xi_b, Xa_b


def _config_1rdm_2rdm_closure(
    ints,
    Ci_c: np.ndarray,
    Ca_c: np.ndarray,
    Ci_b: np.ndarray,
    Ca_b: np.ndarray,
    occ: Tuple[int, ...],
    dm1a_n: np.ndarray,
    dm1b_n: np.ndarray,
    dm1_n: np.ndarray,
    dm2_n: np.ndarray,
    act_Z: Sequence[float],
    act_xyz: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Exact (B) 1-RDM / (A) 2-RDM cumulant decomposition and closure check for one configuration."""
    n = ints.nao
    n_a = Ca_c.shape[1]
    occ_vec = np.asarray(occ, dtype=float)
    J_coeff = np.array([[float(dm2_n[p, p, r, r]) for r in range(n_a)] for p in range(n_a)], dtype=float)
    K_coeff = np.array(
        [[float(dm2_n[p, r, r, p]) if p != r else 0.0 for r in range(n_a)] for p in range(n_a)],
        dtype=float,
    )
    dm2_mf = (
        np.einsum("pq,rs->pqrs", dm1_n, dm1_n)
        - np.einsum("ps,rq->pqrs", dm1a_n, dm1a_n)
        - np.einsum("ps,rq->pqrs", dm1b_n, dm1b_n)
    )
    lambda2 = dm2_n - dm2_mf
    J_lam = np.array([[float(lambda2[p, p, r, r]) for r in range(n_a)] for p in range(n_a)], dtype=float)
    K_lam = np.array(
        [[float(lambda2[p, r, r, p]) if p != r else 0.0 for r in range(n_a)] for p in range(n_a)],
        dtype=float,
    )

    Jm, Km = ints.jk_matrices()

    def _eval(Ci_x: np.ndarray, Ca_x: np.ndarray) -> Tuple[float, float, float]:
        e_tot, _, _, _, _ = fixed_config_energy_and_grad(ints, Ci_x, Ca_x, occ_vec, J_coeff, K_coeff)
        Dc_x = Ci_x @ Ci_x.T if Ci_x.shape[1] > 0 else np.zeros((n, n), dtype=float)
        Da_x = Dc_x + Ca_x @ dm1a_n @ Ca_x.T
        Db_x = Dc_x + Ca_x @ dm1b_n @ Ca_x.T
        decomp = run_1rdm_decomposition(ints, Da_x, Db_x, "config_breathing", act_Z, act_xyz)
        D_cols = (Ca_x[:, None, :] * Ca_x[None, :, :]).reshape(n * n, n_a)
        J_orb = (Jm @ D_cols).reshape(n, n, n_a)
        K_orb = (Km @ D_cols).reshape(n, n, n_a)
        V_lam = (J_orb.reshape(n * n, n_a) @ J_lam.T + K_orb.reshape(n * n, n_a) @ K_lam.T).reshape(n, n, n_a)
        e_cum = 0.5 * float(np.sum(Ca_x * np.einsum("mnp,np->mp", V_lam, Ca_x, optimize=True)))
        return float(e_tot), float(decomp["e_1rdm_ha"]), float(e_cum)

    et_c, e1_c, ec_c = _eval(Ci_c, Ca_c)
    et_b, e1_b, ec_b = _eval(Ci_b, Ca_b)
    de = et_b - et_c
    d1 = e1_b - e1_c
    d2 = ec_b - ec_c
    return {
        "e_common_ha": et_c,
        "e_breathed_alpha_ha": et_b,
        "delta_e_ha": de,
        "delta_1rdm_ha": d1,
        "delta_2rdm_ha": d2,
        "closure_residual_ha": abs(de - (d1 + d2)),
    }


def _find_locked_entry(
    locked_entries: Sequence[Dict[str, Any]],
    source_block: str,
    label: str,
    basis: str,
) -> Dict[str, Any]:
    for e in locked_entries:
        if e["block"] != source_block or e["basis"] != basis:
            continue
        if source_block == "b" and e.get("path_point") == label:
            return e
        if source_block == "d" and e.get("slab_system") == label:
            return e
        if source_block == "e" and e.get("system") == label:
            return e
    raise KeyError(f"Locked entry not found for ({source_block}, {label}, {basis})")


def _verify_geometry_against_locked(active_atoms, locked_entry: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], float]:
    locked_geom = locked_entry["geometry_bohr"]
    if len(active_atoms) != len(locked_geom):
        raise ValueError(f"Atom count mismatch: {len(active_atoms)} != {len(locked_geom)}")
    max_diff = 0.0
    geom_out = []
    for a, lg in zip(active_atoms, locked_geom):
        if a.element != lg["element"]:
            raise ValueError(f"Element mismatch: {a.element} != {lg['element']}")
        xyz = [float(c) for c in a.xyz]
        diff = max(abs(xyz[i] - float(lg["xyz"][i])) for i in range(3))
        max_diff = max(max_diff, diff)
        geom_out.append({"id": a.id, "element": a.element, "xyz": xyz})
    if max_diff > 1.0e-12:
        raise ValueError(f"Geometry drift vs locked entry: max_diff={max_diff:.3e} Bohr > 1e-12")
    return geom_out, float(max_diff)


def _setup_baseline_for_entry(
    source_block: str,
    label: str,
    basis: str,
    *,
    repo_root: Path,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Reconstruct exact baseline MaskedVB setup and converged common orbitals for one entry."""
    from pyscf import mcscf
    from phatpsy.schema import CalculationDeck

    pin_single_thread_env()

    if source_block == "b":
        spec = BLOCK_B_SPECS[label]
        deck = CalculationDeck.from_yaml(repo_root / spec["deck_path"])
        deck.ensure_atom_ids()
        active_atoms = list(deck.geometry)
        ints = build_sto6g_integrals(active_atoms, basis)
        roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
            active_atoms,
            ints,
            "bond_local",
            "all_electron",
            0,
            0,
            vb_orbital_specs=deck.control.vb_orbital_specs,
            sto_ng_primitives=6,
        )
        net_spin = 0
        system_name = spec["system"]
    elif source_block == "d":
        spec = BLOCK_D_SPECS[label]
        active_atoms, spectator_atoms, vb_specs, net_spin, _, _, _ = _build_block_d_system(
            label, basis=basis, repo_root=repo_root
        )
        ints = _build_embedded_slab_integrals(active_atoms, spectator_atoms, basis=basis)
        roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
            active_atoms,
            ints,
            "custom",
            "exact_backprojected",
            net_spin,
            0,
            vb_orbital_specs=vb_specs,
            sto_ng_primitives=6,
        )
        specs_910 = build_surface_reaction_vb_specs(
            active_atoms + spectator_atoms, "no_dissociation", include_cores=False
        )
        roles_910, m_910, nelec_910, x0_910 = _build_general_vb_setup(
            active_atoms,
            ints,
            "custom",
            "exact_backprojected",
            net_spin,
            0,
            vb_orbital_specs=specs_910,
            sto_ng_primitives=6,
        )
        m910 = MaskedVB(ints, roles_910, m_910, nelec_910)
        r910 = m910.optimize(m910.pack(x0_910), maxiter=250, gtol=1.0e-5)
        orbs_910 = m910.orbitals(r910.x)
        dom_rxn_set = {a.id for a in active_atoms}
        idx_prom = max(
            i
            for i, sp_i in enumerate(specs_910)
            if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_rxn_set
        )
        orbs_prom = [orbs_910[i] for i in range(len(orbs_910)) if i != idx_prom] + [orbs_910[idx_prom]]
        if len(orbs_prom) == len(roles):
            x0_seed = orbs_prom
        system_name = spec["system"]
        maxiter = min(maxiter, 350)
    elif source_block == "e":
        active_atoms, core_atoms, sigma_bonds, pi_bonds = _build_block_e_system(label)
        ints = build_sto6g_integrals(active_atoms, basis)
        atom_of = np.asarray(ints.atom_of, dtype=int)
        id_to_ia = {a.id: ia for ia, a in enumerate(active_atoms)}
        is_pi_ao = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis], dtype=bool)
        n_i_e = len(core_atoms) + len(sigma_bonds)
        n_a_e = 2 * len(pi_bonds)
        nelec_act = (len(pi_bonds), len(pi_bonds))
        roles = ["inactive"] * n_i_e + ["active"] * n_a_e
        nelec_tot_e = (n_i_e + nelec_act[0], n_i_e + nelec_act[1])
        with contextlib.redirect_stdout(io.StringIO()):
            mf_e = pyscf_mean_field(ints, nelec_tot_e, "RHF")
        F_hf = np.asarray(mf_e.get_fock(), dtype=float)
        m_vb = []
        x0_seed = []
        core_vecs_by_id: Dict[str, np.ndarray] = {}
        for grp in core_atoms:
            aid = grp[0]
            ia = id_to_ia[aid]
            idx_sig = np.where((atom_of == ia) & (~is_pi_ao))[0]
            v = _solve_subspace_lowest(F_hf, ints.S, idx_sig, 1)[0]
            m_vb.append(idx_sig)
            x0_seed.append(v)
            core_vecs_by_id[aid] = v
        for grp in sigma_bonds:
            ias = [id_to_ia[aid] for aid in grp]
            idx_sig = np.where(np.isin(atom_of, ias) & (~is_pi_ao))[0]
            cores = [core_vecs_by_id[aid] for aid in grp if aid in core_vecs_by_id]
            P_core = np.column_stack(cores) if cores else None
            v = _solve_subspace_lowest(F_hf, ints.S, idx_sig, 1, project_out=P_core)[0]
            m_vb.append(idx_sig)
            x0_seed.append(v)
        for grp in pi_bonds:
            ias = [id_to_ia[aid] for aid in grp]
            idx_pi = np.where(np.isin(atom_of, ias) & is_pi_ao)[0]
            for v in _solve_subspace_lowest(F_hf, ints.S, idx_pi, 2):
                m_vb.append(idx_pi.copy())
                x0_seed.append(v)
        net_spin = 0
        system_name = label
    else:
        raise ValueError(f"Unsupported source_block: {source_block}")

    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")

    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model,
            vb_res,
            ints=ints,
            roles=roles,
            m_bl_lp=m_vb,
            nelec_act=nelec_act,
            x0_seed=x0_seed,
            mf=mf,
            maxiter=maxiter,
            gtol=gtol,
        )

    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)

    m_inactive = [m_vb[i] for i, r in enumerate(roles) if r == "inactive"]
    m_active = [m_vb[i] for i, r in enumerate(roles) if r == "active"]

    oracle_parity_ha: Optional[float] = None
    e_casscf: Optional[float] = None
    if source_block in ("b", "e"):
        all_ao = np.arange(int(ints.nao), dtype=int)
        m_deloc = [all_ao.copy() for _ in range(len(roles))]
        deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
        deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
        Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
        with contextlib.redirect_stdout(io.StringIO()):
            mc = mcscf.CASSCF(mf, n_a, nelec_act)
            mc.verbose = 0
            mc.conv_tol = 1.0e-10
            mc.conv_tol_grad = 1.0e-7
            mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
        e_casscf = float(mc.e_tot)
        if deloc_res.fun - e_casscf > ORACLE_TOL_HA:
            mo_c = np.asarray(mc.mo_coeff, dtype=float)
            orbs_from_mc = [mo_c[:, i] for i in range(n_i + n_a)]
            deloc_res2 = deloc_model.optimize(deloc_model.pack(orbs_from_mc), maxiter=maxiter, gtol=gtol)
            if deloc_res2.fun < deloc_res.fun:
                deloc_res = deloc_res2
        oracle_parity_ha = float(abs(float(deloc_res.fun) - e_casscf))
        assert oracle_parity_ha <= ORACLE_TOL_HA, (
            f"Oracle parity violated for ({source_block}, {label}, {basis}): {oracle_parity_ha:.3e} Ha"
        )

    return {
        "system": system_name,
        "active_atoms": active_atoms,
        "ints": ints,
        "roles": roles,
        "nelec_act": nelec_act,
        "m_inactive": m_inactive,
        "m_active": m_active,
        "Xi_vb": Xi_vb,
        "Xa_vb": Xa_vb,
        "Ci_vb": Ci_vb,
        "Ca_vb": Ca_vb,
        "e_vb": float(vb_res.fun),
        "e_casscf": e_casscf,
        "oracle_parity_ha": oracle_parity_ha,
        "seed_casci_energy": float(vb_res.seed_energy),
        "orbital_relaxation_lowering_ha": float(vb_res.seed_energy - vb_res.fun),
        "vb_converged": bool(vb_res.success),
        "vb_grad_norm_proj": float(vb_res.grad_norm_proj),
    }


def measure_bovb_breathing_leg_entry(
    source_block: str,
    label: str,
    basis: str,
    *,
    locked_data: Dict[str, Any],
    repo_root: Optional[Path] = None,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    weight_target: float = 0.95,
    max_dets: int = 20,
    endpoint_maxiter: int = 60,
    endpoint_gtol: float = 1.0e-5,
) -> Dict[str, Any]:
    """Measure variational BOVB breathing energy and ionic weights for one entry."""
    from pyscf import ao2mo

    pin_single_thread_env()
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    locked_entry = _find_locked_entry(locked_data["entries"], source_block, label, basis)

    base = _setup_baseline_for_entry(
        source_block, label, basis, repo_root=root, maxiter=maxiter, gtol=gtol
    )
    active_atoms = base["active_atoms"]
    ints = base["ints"]
    Xi_vb = base["Xi_vb"]
    Xa_vb = base["Xa_vb"]
    nelec_act = base["nelec_act"]
    m_inactive = base["m_inactive"]
    m_active = base["m_active"]
    n_i = Xi_vb.shape[1]
    n_a = Xa_vb.shape[1]

    geom_out, geom_max_diff = _verify_geometry_against_locked(active_atoms, locked_entry)
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]

    locked_e_vb = float(locked_entry["e_vb_ha"])
    locked_e_vb_diff = abs(base["e_vb"] - locked_e_vb)

    # Raw mask-supported starting orbitals (S-orthonormal within each identical-mask block)
    Xi_0 = Xi_vb.copy()
    for k in range(n_i):
        nrm_i = float(np.sqrt(max(float(Xi_0[:, k] @ ints.S @ Xi_0[:, k]), 1.0e-14)))
        Xi_0[:, k] /= nrm_i

    Xa_block_orth = Xa_vb.copy()
    mask_groups: Dict[Tuple[int, ...], List[int]] = {}
    for p, mask in enumerate(m_active):
        mask_groups.setdefault(tuple(sorted(int(i) for i in mask)), []).append(p)
    for idxs in mask_groups.values():
        X_sub = Xa_block_orth[:, idxs]
        G_sub = 0.5 * (X_sub.T @ ints.S @ X_sub + (X_sub.T @ ints.S @ X_sub).T)
        w_s, v_s = np.linalg.eigh(G_sub)
        Xa_block_orth[:, idxs] = X_sub @ (v_s @ np.diag(np.maximum(w_s, 1.0e-14) ** -0.5) @ v_s.T)

    _, Ca_pre = _orthonormalize_spaces(Xi_0, Xa_block_orth, ints.S)
    _, U_pm = pipek_mezey_within_masks(Ca_pre, ints.S, ints.atom_of, m_active)
    Xa_0 = Xa_block_orth @ U_pm
    Ci_pm, Ca_pm = _orthonormalize_spaces(Xi_0, Xa_0, ints.S)

    # Solve FCI in localized Ca_pm basis and verify unitary invariance
    Jm, Km = ints.jk_matrices()
    Dc = Ci_pm @ Ci_pm.T if n_i > 0 else np.zeros((ints.nao, ints.nao), dtype=float)
    Jc = (Jm @ Dc.ravel()).reshape(ints.nao, ints.nao)
    Kc = (Km @ Dc.ravel()).reshape(ints.nao, ints.nao)
    Fc = ints.h + 2.0 * Jc - Kc
    e_core = float(np.sum(Dc * (ints.h + Fc)) + ints.vnn)
    h1_pm = Ca_pm.T @ Fc @ Ca_pm
    eri_pm = ao2mo.incore.full(ao2mo.restore(8, ints.eri, ints.nao), Ca_pm)
    e_pm, civec_pm = _fci_ground_state(h1_pm, eri_pm, n_a, nelec_act, e_core)
    pm_invariance_diff = abs(float(e_pm) - base["e_vb"])
    pm_tol = 1.0e-10 if source_block in ("b", "e") else 1.0e-5
    assert pm_invariance_diff < pm_tol, (
        f"PM invariance violated for ({source_block}, {label}, {basis}): "
        f"{pm_invariance_diff:.3e} Ha >= {pm_tol:.1e} Ha"
    )

    w_info = extract_configuration_weights_and_rdms(
        civec_pm, n_a, nelec_act, weight_target=weight_target, max_dets=max_dets
    )
    assert abs(w_info["weight_sum"] - 1.0) < 1.0e-12

    sel_dets = w_info["selected_dets"]
    sel_configs = w_info["selected_configs"]

    def _make_det(Ci_x: np.ndarray, Ca_x: np.ndarray, sa: int, sb: int):
        ca_cols = [Ci_x[:, k] for k in range(n_i)] + [Ca_x[:, p] for p in range(n_a) if (sa >> p) & 1]
        cb_cols = [Ci_x[:, k] for k in range(n_i)] + [Ca_x[:, p] for p in range(n_a) if (sb >> p) & 1]
        return (np.column_stack(ca_cols), np.column_stack(cb_cols), 1.0)

    # Compute breathing endpoint (Xi_b, Xa_b) per unique configuration in sel_dets
    raw_endpoints: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}
    for cfg in sel_configs:
        occ = cfg["occ"]
        raw_endpoints[occ] = _compute_config_breathing_endpoint(
            ints,
            Xi_0,
            Xa_0,
            m_inactive,
            m_active,
            occ,
            cfg["dm2"],
            maxiter=endpoint_maxiter,
            gtol=endpoint_gtol,
        )

    def _build_dets_at_alpha(alpha: float):
        orbs_a: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}
        for occ, (Xi_b, Xa_b) in raw_endpoints.items():
            Xi_a = (1.0 - alpha) * Xi_0 + alpha * Xi_b
            Xa_a = (1.0 - alpha) * Xa_0 + alpha * Xa_b
            orbs_a[occ] = _orthonormalize_spaces(Xi_a, Xa_a, ints.S)
        dets_a = [_make_det(*orbs_a[d["occ"]], d["sa"], d["sb"]) for d in sel_dets]
        return dets_a, orbs_a

    dets_0, _ = _build_dets_at_alpha(0.0)
    e_sub_0, _ = generalized_ci_energy(dets_0, ints)

    # Coarse 1D variational scan on ALPHA_COARSE_GRID
    coarse_curve: List[Dict[str, float]] = []
    best_idx = 0
    best_e = e_sub_0
    for idx_a, alpha in enumerate(ALPHA_COARSE_GRID):
        if alpha == 0.0:
            e_a = e_sub_0
        else:
            dets_a, _ = _build_dets_at_alpha(alpha)
            e_a, _ = generalized_ci_energy(dets_a, ints)
        coarse_curve.append({"alpha": float(alpha), "delta_e_mha": float((e_a - e_sub_0) * HARTREE_TO_MHA)})
        if e_a < best_e:
            best_e = e_a
            best_idx = idx_a

    # Bounded Brent refinement around coarse minimum
    lo = ALPHA_COARSE_GRID[max(0, best_idx - 1)]
    hi = ALPHA_COARSE_GRID[min(len(ALPHA_COARSE_GRID) - 1, best_idx + 1)]
    opt_res = minimize_scalar(
        lambda a: generalized_ci_energy(_build_dets_at_alpha(float(a))[0], ints)[0],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1.0e-3, "maxiter": 15},
    )
    if float(opt_res.fun) < best_e:
        alpha_opt = float(opt_res.x)
        e_sub_opt = float(opt_res.fun)
    else:
        alpha_opt = float(ALPHA_COARSE_GRID[best_idx])
        e_sub_opt = float(best_e)

    if e_sub_opt > e_sub_0:
        alpha_opt = 0.0
        e_sub_opt = e_sub_0

    # Chirgwin-Coulson weights at alpha_opt from non-orthogonal (S_mat, c_opt)
    dets_opt, orbs_opt = _build_dets_at_alpha(alpha_opt)
    _, S_opt, _ = expectation(dets_opt, ints)
    _, c_opt = generalized_ci_energy(dets_opt, ints)
    norm_cc = float(c_opt @ S_opt @ c_opt)
    w_cc_dets = (c_opt * (S_opt @ c_opt)) / norm_cc
    w_cov_cc = float(sum(float(w_cc_dets[i]) for i, d in enumerate(sel_dets) if d["ionicity"] == 0))
    w_ion_cc = float(sum(float(w_cc_dets[i]) for i, d in enumerate(sel_dets) if d["ionicity"] >= 1))

    # Per-configuration (B) 1-RDM / (A) 2-RDM cumulant closure check at alpha_opt
    top_structures: List[Dict[str, Any]] = []
    max_closure_ha = 0.0
    for cfg in sel_configs:
        occ = cfg["occ"]
        Ci_opt, Ca_opt = orbs_opt[occ]
        cl = _config_1rdm_2rdm_closure(
            ints,
            Ci_pm,
            Ca_pm,
            Ci_opt,
            Ca_opt,
            occ,
            cfg["dm1a"],
            cfg["dm1b"],
            cfg["dm1"],
            cfg["dm2"],
            act_Z,
            act_xyz,
        )
        max_closure_ha = max(max_closure_ha, cl["closure_residual_ha"])
        top_structures.append(
            {
                "occ": list(occ),
                "ionicity": int(cfg["ionicity"]),
                "weight_lowdin": float(cfg["weight"]),
                "n_dets": int(cfg["n_dets"]),
                **cl,
            }
        )

    delta_breath_var_ha = float(e_sub_opt - e_sub_0)
    if -1.0e-12 < delta_breath_var_ha < 0.0:
        delta_breath_var_ha = 0.0

    rem_delta_e_ha = float(locked_entry["delta_e_corr_ha"])
    rem_delta_e_mha = float(locked_entry["delta_e_corr_mha"])
    rem_delta_e_ev = float(locked_entry["delta_e_corr_ev"])
    rem_d1_ha = float(locked_entry["decomposition"]["delta_1rdm_ha"])
    pa = locked_entry["pair_attribution"]
    rem_d2_ha = float(sum(pa["delta_eps_ij_ha"].values()) + pa["delta_nonadd_ha"])
    rem_attr_res_mha = float(locked_entry["decomposition"]["cross_check_residual_ha"] * HARTREE_TO_MHA)

    cov_var = abs(delta_breath_var_ha) / abs(rem_delta_e_ha) if abs(rem_delta_e_ha) > 1.0e-12 else 0.0
    cov_1rdm_var = (delta_breath_var_ha / rem_d1_ha) if rem_d1_ha < -1.0e-12 else None

    ref_info = (
        {
            "kind": "pyscf_casscf_oracle",
            "oracle_parity_ha": float(base["oracle_parity_ha"]),
            "uncertainty_bound_ha": ORACLE_TOL_HA,
        }
        if source_block in ("b", "e")
        else {
            "kind": "engine_casscf",
            "engine_crosscheck_bound_ha": float(locked_data["block_d_cross_check"]["bound_ha"]),
        }
    )

    return {
        "block": "bovb-leg",
        "source_block": source_block,
        "system": base["system"],
        "label": label,
        "basis": basis,
        "active_space": locked_entry["active_space"],
        "geometry_bohr": geom_out,
        "geometry_max_diff_bohr": geom_max_diff,
        "e_vb_ha": float(base["e_vb"]),
        "e_casscf_ha": float(base["e_casscf"] if base["e_casscf"] is not None else locked_entry["e_casscf_ha"]),
        "seed_casci_energy": float(base["seed_casci_energy"]),
        "orbital_relaxation_lowering_ha": float(base["orbital_relaxation_lowering_ha"]),
        "vb_converged": bool(base["vb_converged"]),
        "vb_grad_norm_proj": float(base["vb_grad_norm_proj"]),
        "locked_e_vb_diff_ha": float(locked_e_vb_diff),
        "pm_invariance_diff_ha": float(pm_invariance_diff),
        "reference": ref_info,
        "delta_e_corr_ha": rem_delta_e_ha,
        "delta_e_corr_mha": rem_delta_e_mha,
        "delta_e_corr_ev": rem_delta_e_ev,
        "remainder_delta_1rdm_ha": rem_d1_ha,
        "remainder_delta_2rdm_ha": rem_d2_ha,
        "remainder_attribution_residual_mha": rem_attr_res_mha,
        "weight_definition": "lowdin_within_mask_pm_orthonormal",
        "n_configs_total": int(w_info["n_configs_total"]),
        "weight_sum": float(w_info["weight_sum"]),
        "w_covalent": float(w_info["w_covalent"]),
        "w_ionic": float(w_info["w_ionic"]),
        "weights_by_ionicity": w_info["weights_by_ionicity"],
        "n_dets_sampled": int(len(sel_dets)),
        "n_configs_sampled": int(len(sel_configs)),
        "weight_sampled": float(w_info["weight_sampled"]),
        "e_sub_common_ha": float(e_sub_0),
        "e_sub_breath_ha": float(e_sub_opt),
        "alpha_opt": float(alpha_opt),
        "delta_e_breath_var_ha": float(delta_breath_var_ha),
        "delta_e_breath_var_mha": float(abs(delta_breath_var_ha) * HARTREE_TO_MHA),
        "delta_e_breath_var_ev": float(abs(delta_breath_var_ha) * HARTREE_TO_EV),
        "delta_e_breath_var_kcal_mol": float(abs(delta_breath_var_ha) * HARTREE_TO_KCAL),
        "breathing_curve_mha": coarse_curve,
        "max_config_closure_residual_ha": float(max_closure_ha),
        "coverage_fraction_var": float(cov_var),
        "coverage_fraction_1rdm_var": None if cov_1rdm_var is None else float(cov_1rdm_var),
        "w_covalent_cc_breathed": float(w_cov_cc),
        "w_ionic_cc_breathed": float(w_ion_cc),
        "top_structures": top_structures,
    }


def run_bovb_breathing_leg(
    *,
    locked_dataset_path: Path = DEFAULT_LOCKED_DATASET,
    repo_root: Optional[Path] = None,
    output_path: Optional[Path] = None,
    resume: bool = False,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    weight_target: float = 0.95,
    max_dets: int = 20,
    endpoint_maxiter: int = 60,
    endpoint_gtol: float = 1.0e-5,
) -> Dict[str, Any]:
    """Run all 18 BOVB breathing-leg measurement entries."""
    pin_single_thread_env()
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    locked_path = locked_dataset_path if locked_dataset_path.is_absolute() else (root / locked_dataset_path)
    locked_data = json.loads(locked_path.read_text(encoding="utf-8"))

    def _build_payload(cur_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "plan": "docs/development/dynamic-correlation-build-plan.md",
            "design_note": "docs/development/bovb-breathing-leg-design-note.md",
            "generated_by": "tools/measure_correlation_remainder.py --block bovb-leg",
            "locked_remainder_source": "data/diagnostics/correlation_remainder.json",
            "threads_pinned": 1,
            "thresholds": THRESHOLDS,
            "weight_definition": "lowdin_within_mask_pm_orthonormal",
            "sampling_params": {
                "weight_target": float(weight_target),
                "max_dets": int(max_dets),
                "endpoint_maxiter": int(endpoint_maxiter),
                "endpoint_gtol": float(endpoint_gtol),
                "alpha_coarse_grid": list(ALPHA_COARSE_GRID),
                "gtol": float(gtol),
            },
            "entries": cur_entries,
        }

    existing_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if resume and output_path is not None and output_path.is_file():
        prev = json.loads(output_path.read_text(encoding="utf-8"))
        for pe in prev.get("entries", []):
            existing_by_key[(pe["source_block"], pe["label"], pe["basis"])] = pe

    entries: List[Dict[str, Any]] = []
    for source_block, label, basis in BOVB_LEG_ENTRY_LIST:
        key = (source_block, label, basis)
        if key in existing_by_key:
            print(f"Reusing saved [bovb-leg] ({source_block}) {label:20s} {basis}", flush=True)
            entries.append(existing_by_key[key])
            continue
        print(f"Measuring [bovb-leg] ({source_block}) {label:20s} {basis} ...", flush=True)
        entry = measure_bovb_breathing_leg_entry(
            source_block,
            label,
            basis,
            locked_data=locked_data,
            repo_root=root,
            maxiter=maxiter,
            gtol=gtol,
            weight_target=weight_target,
            max_dets=max_dets,
            endpoint_maxiter=endpoint_maxiter,
            endpoint_gtol=endpoint_gtol,
        )
        print(
            f"  |dE_corr|={entry['delta_e_corr_mha']:6.3f} mHa  "
            f"|dE_breath|={entry['delta_e_breath_var_mha']:6.3f} mHa  "
            f"alpha*={entry['alpha_opt']:.3f}  "
            f"cov={entry['coverage_fraction_var']*100:5.1f}%  "
            f"W_ion={entry['w_ionic']:.4f}  W_samp={entry['weight_sampled']:.4f}  "
            f"vb_conv={entry['vb_converged']} (g={entry['vb_grad_norm_proj']:.2e})  "
            f"max_cl={entry['max_config_closure_residual_ha']:.2e}",
            flush=True,
        )
        entries.append(entry)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(_build_payload(entries), indent=2) + "\n", encoding="utf-8")

    return _build_payload(entries)


# ---------------------------------------------------------------------------
# Stage 3 (R8): Diagnostic Ni d8/d9/d10 & Ni2 L-BOVB Breathing-Leg Helpers
# ---------------------------------------------------------------------------


def _sto_mean_r_matrix(basis: Sequence[Any], idxs: Sequence[int]) -> np.ndarray:
    """Exact analytic 1-center radial dipole matrix <chi_i | r | chi_j> for same-(l, m) STOs."""
    import math as _m

    n = len(idxs)
    Rmat = np.zeros((n, n), dtype=float)
    for a, i in enumerate(idxs):
        fi = basis[i]
        ni, zi = int(fi.n), float(fi.zeta)
        norm_i = (2.0 * zi) ** (ni + 0.5) / _m.sqrt(float(_m.factorial(2 * ni)))
        for b, j in enumerate(idxs):
            fj = basis[j]
            if int(fi.l) != int(fj.l) or int(fi.m) != int(fj.m):
                continue
            nj, zj = int(fj.n), float(fj.zeta)
            norm_j = (2.0 * zj) ** (nj + 0.5) / _m.sqrt(float(_m.factorial(2 * nj)))
            Rmat[a, b] = norm_i * norm_j * float(_m.factorial(ni + nj + 1)) / ((zi + zj) ** (ni + nj + 2))
    return 0.5 * (Rmat + Rmat.T)


def measure_ni_atomic_config_breathing(
    basis: str = "DZ",
    *,
    n_prim: int = 6,
    maxiter: int = 120,
) -> Dict[str, Any]:
    """Measure pure radial ``3d/4s`` breathing across Ni ``d8s2``, ``d9s1``, ``d10s0``.

    Uses exact 1-center ``STO-kG`` integrals and spherical-average-of-configuration
    energies with shared ``3d^8 4s^2`` orbitals vs configuration-specific radially
    relaxed ``(3d, 4s)`` orbitals strictly orthogonal to the frozen ``1s..3p`` core.

    In ``SZ``, ``n_3d_radial_funcs == 1`` and ``n_4s_radial_funcs == 1`` (zero free
    radial degrees of freedom), so ``delta_breath_ha`` is identically ``0.0``
    (exact zero-breathing control). In ``DZ`` and ``ADF-DZ``, split ``3d``/``4s``
    STOs allow radial contraction/expansion across ``d8 -> d9 -> d10``.
    """
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    b = atom_basis((0.0, 0.0, 0.0), "Ni", str(basis))
    ints, _ = sto_ng_ao_integrals(
        [(28.0, (0.0, 0.0, 0.0), b)],
        n_prim=int(n_prim),
        build_eri=True,
        return_pyscf_context=True,
    )
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    Jm, Km = ints.jk_matrices()
    n_ao = ints.nao

    def _s_orth(C: np.ndarray) -> np.ndarray:
        G = 0.5 * (C.T @ S @ C + (C.T @ S @ C).T)
        w, v = np.linalg.eigh(G)
        keep = w > 1.0e-12
        return C @ (v[:, keep] * (w[keep] ** -0.5)[None, :])

    # Frozen 1s..3p core (18 electrons) from spherical Ni 3d8 4s2 reference
    C_core_raw = spherical_atomic_rhf_orbitals(
        28.0,
        b,
        shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [1.6]},
        return_occs={0: 3, 1: 2, 2: 0},
    )
    C_core = _s_orth(C_core_raw)
    D_core = C_core @ C_core.T

    # Build orthonormal radial bases for 3d (l=2) and core-orthogonal s (l=0)
    d_by_m: Dict[int, List[int]] = {m: [] for m in range(-2, 3)}
    s_idxs: List[int] = []
    for idx, f in enumerate(b):
        if int(f.l) == 2:
            d_by_m[int(f.m)].append(idx)
        elif int(f.l) == 0:
            s_idxs.append(idx)
    n_rad_d = len(d_by_m[0])
    # S-orthonormal radial basis for each m in l=2 using m=0 radial metric
    S_d0 = 0.5 * (S[np.ix_(d_by_m[0], d_by_m[0])] + S[np.ix_(d_by_m[0], d_by_m[0])].T)
    wd, vd = np.linalg.eigh(S_d0)
    keep_d = wd > 1.0e-12
    U_d_rad = vd[:, keep_d] * (wd[keep_d] ** -0.5)[None, :]
    n_d_free = int(U_d_rad.shape[1])

    # Exact radial <r> matrix in the orthonormal 3d radial basis
    R_d0 = _sto_mean_r_matrix(b, d_by_m[0])
    R_d_orth = U_d_rad.T @ R_d0 @ U_d_rad

    # Core-orthogonal s subspace basis
    s_basis_full = np.zeros((n_ao, len(s_idxs)), dtype=float)
    for col, idx in enumerate(s_idxs):
        s_basis_full[idx, col] = 1.0
    s_proj = s_basis_full - D_core @ (S @ s_basis_full)
    Gs = 0.5 * (s_proj.T @ S @ s_proj + (s_proj.T @ S @ s_proj).T)
    ws, vs = np.linalg.eigh(Gs)
    keep_s = ws > 1.0e-10
    U_s_orth = s_proj @ (vs[:, keep_s] * (ws[keep_s] ** -0.5)[None, :])
    n_s_free = int(U_s_orth.shape[1])

    # Reference shared valence orbitals from spherical Ni 3d8 4s2
    C_val_ref = _spherical_tm_valence_orbitals(28.0, b, 9)
    C_d_ref_m0 = C_val_ref[:, [k for k in range(5) if int(b[int(np.argmax(np.abs(C_val_ref[:, k])))].m) == 0][0]]
    u_d_ref = np.linalg.lstsq(U_d_rad, C_d_ref_m0[d_by_m[0]], rcond=None)[0]
    u_d_ref = u_d_ref / max(float(np.linalg.norm(u_d_ref)), 1.0e-14)
    C_s_ref_p = C_val_ref[:, 5] - D_core @ (S @ C_val_ref[:, 5])
    u_s_ref = U_s_orth.T @ (S @ C_s_ref_p)
    u_s_ref = u_s_ref / max(float(np.linalg.norm(u_s_ref)), 1.0e-14)

    def _build_Cd_Cs(u_d: np.ndarray, u_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ud = u_d / max(float(np.linalg.norm(u_d)), 1.0e-14)
        us = u_s / max(float(np.linalg.norm(u_s)), 1.0e-14)
        c_d_rad = U_d_rad @ ud
        C_d = np.zeros((n_ao, 5), dtype=float)
        for col, m in enumerate(range(-2, 3)):
            for r_i, ao_idx in enumerate(d_by_m[m]):
                C_d[ao_idx, col] = c_d_rad[r_i]
        C_s = (U_s_orth @ us).reshape(n_ao, 1)
        return C_d, C_s

    def _eval_config(u_d: np.ndarray, u_s: np.ndarray, w_da: float, w_db: float, w_sa: float, w_sb: float) -> float:
        C_d, C_s = _build_Cd_Cs(u_d, u_s)
        D_d = C_d @ C_d.T
        D_s = C_s @ C_s.T
        Da = D_core + w_da * D_d + w_sa * D_s
        Db = D_core + w_db * D_d + w_sb * D_s
        D_tot = Da + Db
        J_tot = (Jm @ D_tot.ravel()).reshape(n_ao, n_ao)
        Ka = (Km @ Da.ravel()).reshape(n_ao, n_ao)
        Kb = (Km @ Db.ravel()).reshape(n_ao, n_ao)
        e_1 = float(np.sum(D_tot * h))
        e_j = 0.5 * float(np.sum(D_tot * J_tot))
        e_k = -0.5 * float(np.sum(Da * Ka) + np.sum(Db * Kb))
        return e_1 + e_j + e_k

    # Reference shared orbitals relaxed specifically for the reference d8s2 configuration
    # (so d8s2 is a clean baseline and d9s1/d10s0 measure exact relative radial breathing)
    cfg_defs = {
        "d8s2": (1.0, 0.6, 1.0, 1.0),
        "d9s1": (1.0, 0.8, 1.0, 0.0),
        "d10s0": (1.0, 1.0, 0.0, 0.0),
    }

    def _optimize_cfg(w_da: float, w_db: float, w_sa: float, w_sb: float, u_d0: np.ndarray, u_s0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        # Build tangent basis perpendicular to u_d0 and u_s0 (trivial when n_free == 1)
        def _orth_compl(u0: np.ndarray) -> np.ndarray:
            n_u = u0.size
            if n_u <= 1:
                return np.zeros((n_u, 0), dtype=float)
            M = np.eye(n_u) - np.outer(u0, u0)
            evals, evecs = np.linalg.eigh(M)
            return evecs[:, evals > 0.5]

        B_d = _orth_compl(u_d0)
        B_s = _orth_compl(u_s0) if (w_sa > 0.0 or w_sb > 0.0) else np.zeros((u_s0.size, 0), dtype=float)
        nd_p = B_d.shape[1]
        ns_p = B_s.shape[1]
        if nd_p + ns_p == 0:
            return u_d0.copy(), u_s0.copy(), _eval_config(u_d0, u_s0, w_da, w_db, w_sa, w_sb)

        def _unpack(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ud = u_d0 + (B_d @ p[:nd_p] if nd_p > 0 else 0.0)
            ud = ud / max(float(np.linalg.norm(ud)), 1.0e-14)
            us = u_s0 + (B_s @ p[nd_p:] if ns_p > 0 else 0.0)
            us = us / max(float(np.linalg.norm(us)), 1.0e-14)
            return ud, us

        res = minimize(
            lambda p: _eval_config(*_unpack(p), w_da, w_db, w_sa, w_sb),
            np.zeros(nd_p + ns_p, dtype=float),
            method="BFGS",
            options={"gtol": 1.0e-9, "maxiter": int(maxiter)},
        )
        ud_opt, us_opt = _unpack(res.x)
        e_opt = float(_eval_config(ud_opt, us_opt, w_da, w_db, w_sa, w_sb))
        return ud_opt, us_opt, e_opt

    # First converge the shared reference orbitals on d8s2
    u_d_shared, u_s_shared, _ = _optimize_cfg(*cfg_defs["d8s2"], u_d_ref, u_s_ref)
    mean_r_shared = float(u_d_shared @ R_d_orth @ u_d_shared)

    configs_out: Dict[str, Dict[str, Any]] = {}
    for name, occs in cfg_defs.items():
        e_sh = _eval_config(u_d_shared, u_s_shared, *occs)
        u_d_opt, u_s_opt, e_rel = _optimize_cfg(*occs, u_d_shared, u_s_shared)
        if e_rel > e_sh:
            u_d_opt, u_s_opt, e_rel = u_d_shared.copy(), u_s_shared.copy(), e_sh
        delta = float(e_rel - e_sh)
        if -1.0e-12 < delta < 0.0:
            delta = 0.0
        mean_r_rel = float(u_d_opt @ R_d_orth @ u_d_opt)
        configs_out[name] = {
            "e_shared_ha": float(e_sh),
            "e_relaxed_ha": float(e_rel),
            "delta_breath_ha": float(delta),
            "delta_breath_mha": float(delta * HARTREE_TO_MHA),
            "mean_r_3d_shared_bohr": mean_r_shared,
            "mean_r_3d_relaxed_bohr": mean_r_rel,
            "delta_mean_r_3d_bohr": float(mean_r_rel - mean_r_shared),
        }

    gap_shared_ev = (configs_out["d9s1"]["e_shared_ha"] - configs_out["d8s2"]["e_shared_ha"]) * HARTREE_TO_EV
    gap_relaxed_ev = (configs_out["d9s1"]["e_relaxed_ha"] - configs_out["d8s2"]["e_relaxed_ha"]) * HARTREE_TO_EV
    gap_d10_shared_ev = (configs_out["d10s0"]["e_shared_ha"] - configs_out["d8s2"]["e_shared_ha"]) * HARTREE_TO_EV
    gap_d10_relaxed_ev = (configs_out["d10s0"]["e_relaxed_ha"] - configs_out["d8s2"]["e_relaxed_ha"]) * HARTREE_TO_EV

    return {
        "system": "ni_atom",
        "basis": str(basis),
        "n_prim": int(n_prim),
        "n_3d_radial_funcs": int(n_rad_d),
        "n_3d_free_dof": max(0, n_d_free - 1),
        "n_4s_free_dof": max(0, n_s_free - 1),
        "shared_reference_config": "d8s2",
        "configs": configs_out,
        "gap_d9_d8_shared_ev": float(gap_shared_ev),
        "gap_d9_d8_relaxed_ev": float(gap_relaxed_ev),
        "breathing_gap_shift_ev": float(gap_relaxed_ev - gap_shared_ev),
        "gap_d10_d8_shared_ev": float(gap_d10_shared_ev),
        "gap_d10_d8_relaxed_ev": float(gap_d10_relaxed_ev),
        "breathing_gap_d10_shift_ev": float(gap_d10_relaxed_ev - gap_d10_shared_ev),
        "bovb_promotion_decision": (
            "zero_breathing_control"
            if n_d_free <= 1
            else "diagnostic_only_pending_stage4_showcase"
        ),
    }


def measure_ni_bovb_breathing_leg(
    basis: str = "DZ",
    system: str = "ni_atom",
    *,
    r_bohr: float = 4.71,
    n_prim: int = 6,
    endpoint_maxiter: int = 60,
    endpoint_gtol: float = 1.0e-5,
) -> Dict[str, Any]:
    """Unified Stage 3 (R8) diagnostic L-BOVB breathing-leg measurement for Ni systems.

    Supports:
    - ``system="ni_atom"``: isolated Ni ``d8s2/d9s1/d10s0`` radial breathing measurement
      (exact zero-breathing control in ``SZ``, split-radial breathing in ``DZ``/``ADF-DZ``).
    - ``system="ni2"``: variational 1D non-orthogonal ``generalized_ci_energy(dets(alpha))``
      breathing scan on ``Ni2`` ``CAS(2e, 2o)`` (``4s`` bond pair atop localized ``1s..3d``
      frozen shells) reusing the locked BOVB breathing-leg estimators and exact
      ``(B)`` 1-RDM / ``(A)`` 2-RDM cumulant closure check.
    """
    sys_low = str(system).strip().lower()
    if sys_low == "ni_atom":
        return measure_ni_atomic_config_breathing(basis=basis, n_prim=n_prim)
    if sys_low != "ni2":
        raise ValueError(f"Unsupported Ni breathing-leg system {system!r}; expected 'ni_atom' or 'ni2'.")

    from pyscf import fci
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    half_r = 0.5 * float(r_bohr)
    cA = (0.0, 0.0, -half_r)
    cB = (0.0, 0.0, +half_r)
    bA = atom_basis(cA, "Ni", str(basis))
    bB = atom_basis(cB, "Ni", str(basis))
    ints, _ = sto_ng_ao_integrals(
        [(28.0, cA, bA), (28.0, cB, bB)],
        n_prim=int(n_prim),
        build_eri=True,
        return_pyscf_context=True,
    )
    nA = len(bA)
    n_ao = ints.nao
    idxA = np.arange(nA, dtype=int)
    idxB = np.arange(nA, n_ao, dtype=int)

    # Localized 1s..3d (14 inactive orbitals per Ni = 28 inactive = 56 electrons? No: 1s..3p = 9 + 4 d = 13 + 1 4s = 14)
    # Use 14 inactive (1s..3p + 4 closed 3d) + 1 active 4s per atom -> CAS(2e, 2o) covalent/ionic breathing!
    C_core_1c = spherical_atomic_rhf_orbitals(
        28.0, bA, shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [2.0]}, return_occs={0: 3, 1: 2, 2: 1}
    )
    C_val_1c = _spherical_tm_valence_orbitals(28.0, bA, 9)
    # C_core_1c has 9 (1s..3p) + 5 (3d) = 14 orbitals per atom
    C_in_list: List[np.ndarray] = []
    m_inact: List[np.ndarray] = []
    for sl_idx in (idxA, idxB):
        for k in range(C_core_1c.shape[1]):
            v = np.zeros(n_ao, dtype=float)
            v[sl_idx] = C_core_1c[:, k]
            C_in_list.append(v)
            m_inact.append(sl_idx)
    C_sA = np.zeros(n_ao, dtype=float)
    C_sA[idxA] = C_val_1c[:, 5]
    C_sB = np.zeros(n_ao, dtype=float)
    C_sB[idxB] = C_val_1c[:, 5]
    Xi_0 = np.column_stack(C_in_list)
    Xa_0 = np.column_stack([C_sA, C_sB])
    full_mask = np.arange(n_ao, dtype=int)
    m_inact = [full_mask for _ in range(Xi_0.shape[1])]
    m_act = [full_mask, full_mask]

    Ci_0, Ca_0 = _orthonormalize_spaces(Xi_0, Xa_0, ints.S)
    Dc = Ci_0 @ Ci_0.T
    Jc, Kc = ints.jk_from_density(Dc)
    Fc = ints.h + 2.0 * Jc - Kc
    h1_eff = Ca_0.T @ Fc @ Ca_0
    _, eri_mo = ints.active_eri_and_t3(Ca_0, need_t3=False)
    e_core = float(np.sum(Dc * (ints.h + Fc))) + float(ints.vnn)
    _, civec = fci.direct_spin1.kernel(h1_eff, eri_mo, 2, (1, 1), ecore=e_core)
    w_info = extract_configuration_weights_and_rdms(civec, 2, (1, 1), weight_target=1.0, max_dets=4)

    n_i = Ci_0.shape[1]
    orbs_breath: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}
    for cfg in w_info["selected_configs"]:
        occ = cfg["occ"]
        orbs_breath[occ] = _compute_config_breathing_endpoint(
            ints,
            Ci_0,
            Ca_0,
            m_inact,
            m_act,
            occ,
            cfg["dm2"],
            maxiter=int(endpoint_maxiter),
            gtol=float(endpoint_gtol),
        )

    def _make_det(Ci_x: np.ndarray, Ca_x: np.ndarray, sa: int, sb: int) -> Tuple[np.ndarray, np.ndarray, float]:
        a_cols = [Ci_x[:, k] for k in range(n_i)] + [Ca_x[:, p] for p in range(Ca_x.shape[1]) if (int(sa) >> p) & 1]
        b_cols = [Ci_x[:, k] for k in range(n_i)] + [Ca_x[:, p] for p in range(Ca_x.shape[1]) if (int(sb) >> p) & 1]
        return np.column_stack(a_cols), np.column_stack(b_cols), 1.0

    sel_dets = w_info["selected_dets"]

    def _build_dets(alpha: float):
        oa: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}
        for cfg in w_info["selected_configs"]:
            occ = cfg["occ"]
            Xi_b, Xa_b = orbs_breath[occ]
            oa[occ] = _orthonormalize_spaces((1.0 - alpha) * Ci_0 + alpha * Xi_b, (1.0 - alpha) * Ca_0 + alpha * Xa_b, ints.S)
        return [_make_det(*oa[d["occ"]], d["sa"], d["sb"]) for d in sel_dets], oa

    e_sub_0, _ = generalized_ci_energy(_build_dets(0.0)[0], ints)
    best_e = e_sub_0
    best_idx = 0
    curve: List[Dict[str, float]] = []
    for idx_a, a_val in enumerate(ALPHA_COARSE_GRID):
        ea = e_sub_0 if a_val == 0.0 else float(generalized_ci_energy(_build_dets(a_val)[0], ints)[0])
        curve.append({"alpha": float(a_val), "delta_e_mha": float((ea - e_sub_0) * HARTREE_TO_MHA)})
        if ea < best_e:
            best_e = ea
            best_idx = idx_a

    lo = ALPHA_COARSE_GRID[max(0, best_idx - 1)]
    hi = ALPHA_COARSE_GRID[min(len(ALPHA_COARSE_GRID) - 1, best_idx + 1)]
    opt = minimize_scalar(
        lambda a: float(generalized_ci_energy(_build_dets(float(a))[0], ints)[0]),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1.0e-3, "maxiter": 15},
    )
    if float(opt.fun) < best_e:
        alpha_opt = float(opt.x)
        e_opt = float(opt.fun)
    else:
        alpha_opt = float(ALPHA_COARSE_GRID[best_idx])
        e_opt = float(best_e)
    if e_opt > e_sub_0:
        alpha_opt = 0.0
        e_opt = e_sub_0

    dets_opt, orbs_opt = _build_dets(alpha_opt)
    _, S_opt, _ = expectation(dets_opt, ints)
    _, c_opt = generalized_ci_energy(dets_opt, ints)
    w_cc = (c_opt * (S_opt @ c_opt)) / float(c_opt @ S_opt @ c_opt)
    w_cov_cc = float(sum(float(w_cc[i]) for i, d in enumerate(sel_dets) if d["ionicity"] == 0))
    w_ion_cc = float(sum(float(w_cc[i]) for i, d in enumerate(sel_dets) if d["ionicity"] >= 1))

    max_closure = 0.0
    structures: List[Dict[str, Any]] = []
    act_Z = [28.0, 28.0]
    act_xyz = [list(cA), list(cB)]
    for cfg in w_info["selected_configs"]:
        occ = cfg["occ"]
        Ci_o, Ca_o = orbs_opt[occ]
        cl = _config_1rdm_2rdm_closure(
            ints, Ci_0, Ca_0, Ci_o, Ca_o, occ, cfg["dm1a"], cfg["dm1b"], cfg["dm1"], cfg["dm2"], act_Z, act_xyz
        )
        max_closure = max(max_closure, float(cl["closure_residual_ha"]))
        structures.append({"occ": list(occ), "ionicity": int(cfg["ionicity"]), "weight_lowdin": float(cfg["weight"]), **cl})

    delta_breath = float(e_opt - e_sub_0)
    if -1.0e-12 < delta_breath < 0.0:
        delta_breath = 0.0

    return {
        "system": "ni2",
        "basis": str(basis),
        "r_bohr": float(r_bohr),
        "n_prim": int(n_prim),
        "active_space": "CAS(2e,2o)",
        "e_sub_common_ha": float(e_sub_0),
        "e_sub_breath_ha": float(e_opt),
        "alpha_opt": float(alpha_opt),
        "delta_breath_var_ha": float(delta_breath),
        "delta_breath_var_mha": float(delta_breath * HARTREE_TO_MHA),
        "breathing_curve_mha": curve,
        "w_covalent_common": float(w_info["w_covalent"]),
        "w_ionic_common": float(w_info["w_ionic"]),
        "w_covalent_cc_breathed": w_cov_cc,
        "w_ionic_cc_breathed": w_ion_cc,
        "max_config_closure_residual_ha": float(max_closure),
        "top_structures": structures,
        "bovb_promotion_decision": "diagnostic_only_pending_stage4_showcase",
    }
