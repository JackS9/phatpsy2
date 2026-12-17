"""Analytic OO-PT2 Orbital Gradient, Active CI Z-Vector, and Stage 3c Feedback Driver.

Implements exact reverse-mode analytic orbital gradients for local pair-domain
SC-NEVPT2 (Dyall H_0, all 8 FOIS excitation classes) including:
  - Exact zero-PySCF CAS orbital gradient (dE_CAS / dX_i, dE_CAS / dX_a),
  - Exact direct PT2 orbital derivative (MO ERIs, generalized Fock F_ao,
    semi-canonicalized Ci, canonicalized PAO domains Cv_dom, and Lowdin
    orthogonalization),
  - Exact active-space Koopmans derivative (via transition 1-/2-RDMs on
    intermediate states; zero 4-RDM allocation),
  - Active-space CI Z-vector (preconditioned CG in the orthogonal complement
    of |0>),
  - Iterative Level (iii) masked orbital feedback via the shared
    ``phatpsy.masked_trust_region`` Riemannian trust-region optimizer.

Zero PySCF imports (AST-enforced).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.masked_trust_region import (
    DEFAULT_DENOM_MIN,
    DEFAULT_MAX_ORB_ROTATION_RAD,
    DEFAULT_MAX_REF_RISE_HA,
    DEFAULT_OPT_ETOL,
    DEFAULT_OPT_GTOL,
    DEFAULT_OPT_MAX_ITER,
    DEFAULT_OPT_TTOL,
    DEFAULT_T_MAX,
    DEFAULT_TRUST_RADIUS,
    MaskedTrustRegionConfig,
    MaskedTrustRegionResult,
    run_masked_trust_region,
)
from phatpsy.pair_domain_pt2 import (
    DEFAULT_LEVEL_SHIFT,
    DEFAULT_TAU_ORTH,
    DEFAULT_TAU_PAIR,
    DEFAULT_TAU_WEAK,
    HA_TO_MHA,
    PairDomainPT2Result,
    _ActiveSpaceEngine,
    _build_bond_graph,
    _canonical_pao_domain,
    _expand_atom_set,
    _mask_two_center_eri,
    _pair_key,
    _quintic_switch,
    _transform_eri_4,
    evaluate_pair_domain_pt2,
)


# ---------------------------------------------------------------------------
# Exact Reverse-Mode Linear-Algebra Adjoints (VJPs)
# ---------------------------------------------------------------------------

def _eigh_vjp(
    w: np.ndarray,
    U: np.ndarray,
    w_bar: Optional[np.ndarray],
    U_bar: Optional[np.ndarray],
    deg_tol: float = 1.0e-11,
) -> np.ndarray:
    """Exact reverse-mode VJP for symmetric eigendecomposition A = U diag(w) U^T."""
    n = w.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    M = np.zeros((n, n), dtype=float)
    if w_bar is not None:
        M[np.arange(n), np.arange(n)] += w_bar
    if U_bar is not None:
        UtUb = U.T @ U_bar
        diff = w[None, :] - w[:, None]  # diff[i, j] = w_j - w_i
        mask = np.abs(diff) > deg_tol
        inv_diff = np.zeros_like(diff)
        inv_diff[mask] = 1.0 / diff[mask]
        K = UtUb * inv_diff
        M += 0.5 * (K + K.T)
    A_bar = U @ M @ U.T
    return 0.5 * (A_bar + A_bar.T)


def _loewner_inv_sqrt_vjp(
    X: np.ndarray,
    S: np.ndarray,
    C_bar: np.ndarray,
    eps_floor: float = 1.0e-14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward + VJP helper for C = X (X^T S X)^{-1/2}. Returns (X_bar, G_inv_half)."""
    m = X.shape[1]
    if m == 0:
        return np.zeros_like(X), np.zeros((0, 0), dtype=float)
    G = X.T @ S @ X
    G = 0.5 * (G + G.T)
    w, V = np.linalg.eigh(G)
    w_eff = np.maximum(w, eps_floor)
    w_mhalf = w_eff ** -0.5
    G_mhalf = V @ np.diag(w_mhalf) @ V.T
    # H = V^T (X^T C_bar) V, symmetrized
    H = V.T @ (X.T @ C_bar) @ V
    H_sym = 0.5 * (H + H.T)
    # Loewner matrix L[i, j] = (w_i^{-1/2} - w_j^{-1/2}) / (w_i - w_j)
    diff_w = w_eff[:, None] - w_eff[None, :]
    diff_f = w_mhalf[:, None] - w_mhalf[None, :]
    L = np.empty((m, m), dtype=float)
    near = np.abs(diff_w) < 1.0e-10
    L[~near] = diff_f[~near] / diff_w[~near]
    w_mid = 0.5 * (w_eff[:, None] + w_eff[None, :])
    L[near] = -0.5 * (w_mid[near] ** -1.5)
    G_bar = V @ (H_sym * L) @ V.T
    G_bar = 0.5 * (G_bar + G_bar.T)
    X_bar = C_bar @ G_mhalf + 2.0 * (S @ X @ G_bar)
    return X_bar, G_mhalf


def _lowdin_orth_forward(
    Xi: np.ndarray,
    Xa: np.ndarray,
    S: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward Lowdin orthonormalization matching ``compute_pt2_masked_orbital_gradient``."""
    nao = S.shape[0]
    if Xi.shape[1] > 0:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ci = Xi @ (vi @ np.diag(np.maximum(wi, 1.0e-14) ** -0.5) @ vi.T)
    else:
        Ci = np.zeros((nao, 0), dtype=float)
    if Xa.shape[1] > 0:
        Y = Xa - Ci @ (Ci.T @ S @ Xa) if Ci.shape[1] > 0 else Xa.copy()
        Ga = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
        wa, va = np.linalg.eigh(Ga)
        Ca = Y @ (va @ np.diag(np.maximum(wa, 1.0e-14) ** -0.5) @ va.T)
    else:
        Y = np.zeros((nao, 0), dtype=float)
        Ca = np.zeros((nao, 0), dtype=float)
    return Ci, Ca, Y


def _lowdin_orth_vjp(
    Xi: np.ndarray,
    Xa: np.ndarray,
    S: np.ndarray,
    Ci: np.ndarray,
    Y: np.ndarray,
    Ci_bar: np.ndarray,
    Ca_bar: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact VJP of ``_lowdin_orth_forward`` from (Ci_bar, Ca_bar) to (Xi_bar, Xa_bar)."""
    if Xa.shape[1] > 0:
        Y_bar, _ = _loewner_inv_sqrt_vjp(Y, S, Ca_bar)
        if Ci.shape[1] > 0:
            # Y = Xa - Ci (Ci^T S Xa)
            Xa_bar = Y_bar - S @ Ci @ (Ci.T @ Y_bar)
            Ci_bar_tot = Ci_bar - Y_bar @ (Xa.T @ S @ Ci) - S @ Xa @ (Y_bar.T @ Ci)
        else:
            Xa_bar = Y_bar
            Ci_bar_tot = Ci_bar
    else:
        Xa_bar = np.zeros_like(Xa)
        Ci_bar_tot = Ci_bar

    if Xi.shape[1] > 0:
        Xi_bar, _ = _loewner_inv_sqrt_vjp(Xi, S, Ci_bar_tot)
    else:
        Xi_bar = np.zeros_like(Xi)
    return Xi_bar, Xa_bar


def _canonical_pao_domain_forward_cache(
    P_virt: np.ndarray,
    S: np.ndarray,
    F_ao: np.ndarray,
    atom_of: np.ndarray,
    dom_atoms: set,
    tau_orth: float,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Forward canonical PAO domain construction returning cache for exact VJP."""
    dom_idx = np.where(np.isin(atom_of, list(dom_atoms)))[0]
    if dom_idx.size == 0:
        z = np.zeros((S.shape[0], 0), dtype=float)
        return z, np.zeros(0, dtype=float), 1.0, {"empty": True}
    A = P_virt[:, dom_idx]
    S_p = A.T @ S @ A
    S_p = 0.5 * (S_p + S_p.T)
    w, V = np.linalg.eigh(S_p)
    keep = w > float(tau_orth)
    if not np.any(keep):
        z = np.zeros((S.shape[0], 0), dtype=float)
        return z, np.zeros(0, dtype=float), float(np.max(w)) if w.size else 0.0, {"empty": True}
    w_k = w[keep]
    V_k = V[:, keep]
    X_p = A @ (V_k * (w_k ** -0.5)[None, :])
    F_p = X_p.T @ F_ao @ X_p
    F_p = 0.5 * (F_p + F_p.T)
    eps_v, U_f = np.linalg.eigh(F_p)
    Cv = X_p @ U_f
    cache = {
        "empty": False,
        "dom_idx": dom_idx,
        "A": A,
        "w": w,
        "V": V,
        "keep": keep,
        "w_k": w_k,
        "V_k": V_k,
        "X_p": X_p,
        "eps_v": eps_v,
        "U_f": U_f,
    }
    return Cv, eps_v, float(np.min(w_k)), cache


def _canonical_pao_domain_vjp(
    S: np.ndarray,
    F_ao: np.ndarray,
    cache: Dict[str, Any],
    Cv_bar: np.ndarray,
    eps_v_bar: np.ndarray,
    P_virt_bar: np.ndarray,
    F_ao_bar: np.ndarray,
) -> None:
    """Exact reverse-mode VJP of ``_canonical_pao_domain`` accumulating into P_virt_bar and F_ao_bar."""
    if cache.get("empty", True):
        return
    dom_idx = cache["dom_idx"]
    A = cache["A"]
    w = cache["w"]
    V = cache["V"]
    keep = cache["keep"]
    w_k = cache["w_k"]
    V_k = cache["V_k"]
    X_p = cache["X_p"]
    eps_v = cache["eps_v"]
    U_f = cache["U_f"]

    # 1. Cv = X_p @ U_f; F_p = X_p^T F_ao X_p = U_f diag(eps_v) U_f^T
    U_f_bar = X_p.T @ Cv_bar
    F_p_bar = _eigh_vjp(eps_v, U_f, eps_v_bar, U_f_bar)
    F_ao_bar += X_p @ F_p_bar @ X_p.T
    X_p_bar = Cv_bar @ U_f.T + 2.0 * (F_ao @ X_p @ F_p_bar)

    # 2. X_p = A @ (V_k * w_k^{-1/2})
    scale = w_k ** -0.5
    A_bar = X_p_bar @ (V_k * scale[None, :]).T
    M = A.T @ X_p_bar  # (ndom, nkeep)
    V_k_bar = M * scale[None, :]
    w_k_bar = -0.5 * np.sum(M * V_k, axis=0) * (w_k ** -1.5)

    w_bar_full = np.zeros_like(w)
    V_bar_full = np.zeros_like(V)
    w_bar_full[keep] = w_k_bar
    V_bar_full[:, keep] = V_k_bar
    S_p_bar = _eigh_vjp(w, V, w_bar_full, V_bar_full)
    A_bar += 2.0 * (S @ A @ S_p_bar)
    P_virt_bar[:, dom_idx] += A_bar


def _transform_eri_4_vjp(
    eri: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    C3: np.ndarray,
    C4: np.ndarray,
    g_bar: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact VJP of g[i,j,k,l] = sum_{pqrs} eri[p,q,r,s] C1[p,i] C2[q,j] C3[r,k] C4[s,l]."""
    t1 = np.einsum("pqrs,qj,rk,sl->pjkl", eri, C2, C3, C4, optimize=True)
    C1_bar = np.einsum("ijkl,pjkl->pi", g_bar, t1, optimize=True)
    t2 = np.einsum("pqrs,pi,rk,sl->iqkl", eri, C1, C3, C4, optimize=True)
    C2_bar = np.einsum("ijkl,iqkl->qj", g_bar, t2, optimize=True)
    t3 = np.einsum("pqrs,pi,qj,sl->ijrl", eri, C1, C2, C4, optimize=True)
    C3_bar = np.einsum("ijkl,ijrl->rk", g_bar, t3, optimize=True)
    t4 = np.einsum("pqrs,pi,qj,rk->ijks", eri, C1, C2, C3, optimize=True)
    C4_bar = np.einsum("ijkl,ijks->sl", g_bar, t4, optimize=True)
    return C1_bar, C2_bar, C3_bar, C4_bar


# ---------------------------------------------------------------------------
# Active-Space Transition 1-/2-RDMs and CI Z-Vector (Zero-PySCF, Zero 4-RDM)
# ---------------------------------------------------------------------------

def _transition_rdm12_sector(
    eng: _ActiveSpaceEngine,
    bra: np.ndarray,
    ket: np.ndarray,
    na: int,
    nb: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spin-traced transition 1-RDM and 2-RDM <bra| E_pq |ket> and <bra| e_pqrs |ket>
    in arbitrary sector (na, nb) without allocating any 3-/4-RDM.
    """
    norb = eng.norb
    n2 = norb * norb
    if bra.size == 0 or ket.size == 0:
        return np.zeros((norb, norb), dtype=float), np.zeros((norb, norb, norb, norb), dtype=float)
    n_a, n_b = bra.shape
    links_a = eng._get_epq_links(na)
    links_b = eng._get_epq_links(nb)

    D_ket = np.zeros((n2, n_a, n_b), dtype=float)
    for pq in range(n2):
        D_pq = D_ket[pq]
        sa, da, sgna = links_a[pq]
        if sa.size:
            D_pq[da, :] += sgna[:, None] * ket[sa, :]
        sb, db, sgnb = links_b[pq]
        if sb.size:
            D_pq[:, db] += ket[:, sb] * sgnb[None, :]

    # dm1[p, q] = <bra| E_pq |ket>
    bra_flat = bra.ravel()
    Dk_flat = D_ket.reshape(n2, -1)
    dm1 = (Dk_flat @ bra_flat).reshape(norb, norb)

    # For dm2[p, q, r, s] = <bra| E_pq E_rs |ket> - delta_qr <bra| E_ps |ket>
    # Note (E_pq)^dag = E_qp, so <bra| E_pq E_rs |ket> = <E_qp bra | E_rs ket>
    if bra is ket:
        Db_flat = Dk_flat
    else:
        D_bra = np.zeros((n2, n_a, n_b), dtype=float)
        for pq in range(n2):
            D_pq = D_bra[pq]
            sa, da, sgna = links_a[pq]
            if sa.size:
                D_pq[da, :] += sgna[:, None] * bra[sa, :]
            sb, db, sgnb = links_b[pq]
            if sb.size:
                D_pq[:, db] += bra[:, sb] * sgnb[None, :]
        Db_flat = D_bra.reshape(n2, -1)

    # M[qp, rs] = <E_qp bra | E_rs ket>
    M = (Db_flat @ Dk_flat.T).reshape(norb, norb, norb, norb)
    dm2 = M.transpose(1, 0, 2, 3).copy()
    for q in range(norb):
        dm2[:, q, q, :] -= dm1
    return dm1, dm2


def _accumulate_h_act_vjp(
    eng: _ActiveSpaceEngine,
    bra: np.ndarray,
    ket: np.ndarray,
    na: int,
    nb: int,
    weight: float,
    h_act_bar: np.ndarray,
    eri_act_bar: np.ndarray,
) -> None:
    """Accumulate weight * d(<bra| H_act |ket>) / d(h_act, eri_act) using transition 1-/2-RDMs."""
    if abs(weight) < 1.0e-18 or bra.size == 0 or ket.size == 0:
        return
    dm1, dm2 = _transition_rdm12_sector(eng, bra, ket, na, nb)
    h_act_bar += weight * dm1
    eri_act_bar += (0.5 * weight) * dm2


def _solve_ci_z_vector(
    eng: _ActiveSpaceEngine,
    ci0: np.ndarray,
    e_act: float,
    rhs_c: np.ndarray,
    tol: float = 1.0e-11,
    max_iter: int = 120,
) -> np.ndarray:
    """Solve (H_act - e_act I) z = -Q_0 rhs_c in the orthogonal complement of ci0 via PCG."""
    na0, nb0 = eng.na0, eng.nb0
    c0 = ci0.ravel()
    b = -(rhs_c.ravel() - float(np.dot(c0, rhs_c.ravel())) * c0)
    bnorm = float(np.linalg.norm(b))
    if bnorm < 1.0e-14:
        return np.zeros_like(ci0)

    n_a, n_b = ci0.shape
    ndet = n_a * n_b
    hdiag = eng.diagonal_h_act(na0, nb0).ravel()
    precond = hdiag - e_act
    precond = np.where(np.abs(precond) < 0.05, np.where(precond >= 0.0, 0.05, -0.05), precond)

    def _matvec(v: np.ndarray) -> np.ndarray:
        vp = v - float(np.dot(c0, v)) * c0
        hv = eng.apply_h_act(vp.reshape(n_a, n_b), na0, nb0).ravel() - e_act * vp
        return hv - float(np.dot(c0, hv)) * c0

    x = np.zeros(ndet, dtype=float)
    r = b.copy()
    z = r / precond
    z -= float(np.dot(c0, z)) * c0
    p = z.copy()
    rz = float(np.dot(r, z))

    for _ in range(max_iter):
        Ap = _matvec(p)
        pAp = float(np.dot(p, Ap))
        if abs(pAp) < 1.0e-24:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        if float(np.linalg.norm(r)) <= tol * max(1.0, bnorm):
            break
        z = r / precond
        z -= float(np.dot(c0, z)) * c0
        rz_new = float(np.dot(r, z))
        if abs(rz) < 1.0e-28:
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    x -= float(np.dot(c0, x)) * c0
    return x.reshape(n_a, n_b)


def _apply_ann_alpha_T(eng: _ActiveSpaceEngine, vec_m1: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
    """Adjoint of apply_ann_alpha(vec, na, nb, p) -> maps (N_{na-1}, N_nb) to (N_na, N_nb)."""
    n_a = eng.sector_size(na)
    n_b = eng.sector_size(nb)
    out = np.zeros((n_a, n_b), dtype=float)
    if vec_m1.size == 0 or n_a == 0 or n_b == 0:
        return out
    src, dst, sgn = eng._get_ann_links(na)[p]
    if src.size:
        out[src, :] = sgn[:, None] * vec_m1[dst, :]
    return out


def _apply_ann_beta_T(eng: _ActiveSpaceEngine, vec_m1: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
    """Adjoint of apply_ann_beta(vec, na, nb, p) -> maps (N_na, N_{nb-1}) to (N_na, N_nb)."""
    n_a = eng.sector_size(na)
    n_b = eng.sector_size(nb)
    out = np.zeros((n_a, n_b), dtype=float)
    if vec_m1.size == 0 or n_a == 0 or n_b == 0:
        return out
    phase = -1.0 if (na & 1) else 1.0
    src, dst, sgn = eng._get_ann_links(nb)[p]
    if src.size:
        out[:, src] = (phase * sgn)[None, :] * vec_m1[:, dst]
    return out


def _apply_cre_alpha_T(eng: _ActiveSpaceEngine, vec_p1: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
    """Adjoint of apply_cre_alpha(vec, na, nb, p) -> maps (N_{na+1}, N_nb) to (N_na, N_nb)."""
    n_a = eng.sector_size(na)
    n_b = eng.sector_size(nb)
    out = np.zeros((n_a, n_b), dtype=float)
    if vec_p1.size == 0 or n_a == 0 or n_b == 0:
        return out
    src, dst, sgn = eng._get_cre_links(na)[p]
    if src.size:
        out[src, :] = sgn[:, None] * vec_p1[dst, :]
    return out


def _apply_cre_beta_T(eng: _ActiveSpaceEngine, vec_p1: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
    """Adjoint of apply_cre_beta(vec, na, nb, p) -> maps (N_na, N_{nb+1}) to (N_na, N_nb)."""
    n_a = eng.sector_size(na)
    n_b = eng.sector_size(nb)
    out = np.zeros((n_a, n_b), dtype=float)
    if vec_p1.size == 0 or n_a == 0 or n_b == 0:
        return out
    phase = -1.0 if (na & 1) else 1.0
    src, dst, sgn = eng._get_cre_links(nb)[p]
    if src.size:
        out[:, src] = (phase * sgn)[None, :] * vec_p1[:, dst]
    return out


# ---------------------------------------------------------------------------
# Exact Zero-PySCF CAS Gradient + Exact Reverse-Mode OO-PT2 Gradient
# ---------------------------------------------------------------------------

def _cas_gradient_from_rdm12(
    h_eff: np.ndarray,
    eri: np.ndarray,
    Ci: np.ndarray,
    Ca: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact zero-PySCF (dE_CAS / dCi, dE_CAS / dCa) at orthonormal (Ci, Ca)."""
    nao = h_eff.shape[0]
    n_i = Ci.shape[1]
    n_a = Ca.shape[1]
    Di = Ci @ Ci.T if n_i > 0 else np.zeros((nao, nao), dtype=float)
    Da = Ca @ dm1_act @ Ca.T if n_a > 0 else np.zeros((nao, nao), dtype=float)
    Dtot = 2.0 * Di + Da
    Jtot = np.einsum("pqrs,rs->pq", eri, Dtot, optimize=True)
    Ktot = np.einsum("prqs,rs->pq", eri, Dtot, optimize=True)
    F_tot = h_eff + Jtot - 0.5 * Ktot
    F_tot = 0.5 * (F_tot + F_tot.T)

    # dE_CAS / dCi = 4 * F_tot @ Ci
    Ci_bar = 4.0 * (F_tot @ Ci) if n_i > 0 else np.zeros_like(Ci)

    # dE_CAS / dCa = 2 * F_core @ Ca @ dm1_act + 2 * sum_{tuvw} (p q | r s) Ca[q,u] Ca[r,v] Ca[s,w] dm2[t,u,v,w]
    if n_a > 0:
        Ji = np.einsum("pqrs,rs->pq", eri, Di, optimize=True)
        Ki = np.einsum("prqs,rs->pq", eri, Di, optimize=True)
        F_core = h_eff + 2.0 * Ji - Ki
        F_core = 0.5 * (F_core + F_core.T)
        # 2-body active gradient: 2 * einsum('pqrs,qu,rv,sw,tuvw->pt', eri, Ca, Ca, Ca, dm2_act)
        # Contract dm2_act with Ca on last 2 indices first: P_ao[r,s,t,u] = sum_{vw} Ca[r,v] Ca[s,w] dm2[t,u,v,w]
        g_paaa = np.einsum("pqrs,qu,rv,sw->puvw", eri, Ca, Ca, Ca, optimize=True)
        g2_a = 2.0 * np.einsum("puvw,tuvw->pt", g_paaa, dm2_act, optimize=True)
        Ca_bar = 2.0 * (F_core @ Ca @ dm1_act) + g2_a
    else:
        Ca_bar = np.zeros_like(Ca)
    return Ci_bar, Ca_bar


def _sc_energy_and_adjoints(
    norm_val: float,
    k_val: float,
    d_orb: float,
    shift: float,
    weight: float = 1.0,
) -> Tuple[float, float, float, float, float, float]:
    """Return (e_contrib, norm_bar, k_bar, d_orb_bar, d_eff, amp) for E = -w * N^2 / (D*N + K)."""
    if norm_val <= 1.0e-16:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    d_eff = d_orb + (k_val / norm_val) + shift
    if d_eff <= 1.0e-12:
        return 0.0, 0.0, 0.0, 0.0, d_eff, 0.0
    denom_full = (d_orb + shift) * norm_val + k_val
    e_c = -weight * (norm_val * norm_val) / denom_full
    inv_d2 = 1.0 / (denom_full * denom_full)
    n_bar = -weight * norm_val * ((d_orb + shift) * norm_val + 2.0 * k_val) * inv_d2
    k_bar = +weight * (norm_val * norm_val) * inv_d2
    d_bar = +weight * (norm_val * norm_val * norm_val) * inv_d2
    amp = math.sqrt(norm_val) / d_eff
    return e_c, n_bar, k_bar, d_bar, d_eff, amp


def evaluate_pair_domain_pt2_and_grad(
    model: Any,
    x: np.ndarray,
    *,
    pair_of_inact: Optional[Sequence[int]] = None,
    pair_of_act: Optional[Sequence[int]] = None,
    pair_labels: Optional[Sequence[str]] = None,
    group_atoms: Optional[Sequence[set]] = None,
    domain_tier: str = "tier_1",
    domain_mode: str = "fixed_path",
    integral_mode: str = "exact",
    tau_pair: float = DEFAULT_TAU_PAIR,
    tau_weak: float = DEFAULT_TAU_WEAK,
    tau_orth: float = DEFAULT_TAU_ORTH,
    level_shift: float = DEFAULT_LEVEL_SHIFT,
    embedded_slab: bool = False,
    large_cas_fast_koopmans: bool = False,
    ci_seed: Optional[np.ndarray] = None,
    need_grad: bool = True,
) -> Dict[str, Any]:
    """Evaluate E_CAS, E_PT2, and (when ``need_grad=True``) exact analytic horizontal
    tangent gradients ``g_vb_xi``, ``g_pt2_xi``, ``g_tot_xi`` + spectral block-Fock CAS Hessian.

    Zero PySCF imports (AST-enforced).
    """
    t0 = time.perf_counter()
    ints = model.ints
    S = np.asarray(ints.S, dtype=float)
    h_eff = np.asarray(ints.h, dtype=float)
    eri_raw = np.asarray(ints.eri, dtype=float)
    vnn = float(ints.vnn)
    atom_of = np.asarray(ints.atom_of, dtype=int)
    nao = S.shape[0]
    n_at = int(np.max(atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    for ao_i, a_i in enumerate(atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)

    eri_use = _mask_two_center_eri(eri_raw, atom_of) if integral_mode == "two_center_only" else eri_raw

    # Normalize x on unit spheres so retraction tangent derivative is exact
    ts = model.horizontal_tangent_space(x)
    x_norm = model.unpack_u(ts.u_parts)
    Xi, Xa = model.spaces(model.orbitals(x_norm))
    Ci, Ca, Y = _lowdin_orth_forward(Xi, Xa, S)
    n_i = Ci.shape[1]
    n_a = Ca.shape[1]
    na0, nb0 = int(model.nelec_act[0]), int(model.nelec_act[1])

    # Group / pair labels
    if pair_labels is None:
        if pair_of_act is not None and len(pair_of_act) > 0:
            n_g = max(list(pair_of_act) + list(pair_of_inact or [0])) + 1
            pair_labels_list = [f"G{g}" for g in range(n_g)]
        else:
            pair_labels_list = ["active"]
    else:
        pair_labels_list = list(pair_labels)
    n_grp = len(pair_labels_list)
    pair_of_act_list = [0] * n_a if pair_of_act is None else [int(g) for g in pair_of_act]
    if pair_of_inact is None:
        pair_of_inact_list = []
        for k in range(n_i):
            a_dom = int(atom_of[int(np.argmax(np.abs(Ci[:, k])))])
            if group_atoms is not None:
                best_g = next((gi for gi, s in enumerate(group_atoms) if a_dom in s), 0)
            else:
                best_g = 0
            pair_of_inact_list.append(best_g)
    else:
        pair_of_inact_list = [int(g) for g in pair_of_inact]

    all_atoms = set(int(a) for a in atom_of)
    if group_atoms is None:
        grp_atoms_list = [set(all_atoms) for _ in range(n_grp)]
    else:
        grp_atoms_list = [set(int(a) for a in s) for s in group_atoms]

    # Core Fock & active Hamiltonian
    Di = Ci @ Ci.T if n_i > 0 else np.zeros((nao, nao), dtype=float)
    Ji = np.einsum("pqrs,rs->pq", eri_use, Di, optimize=True)
    Ki = np.einsum("prqs,rs->pq", eri_use, Di, optimize=True)
    F_core = h_eff + 2.0 * Ji - Ki
    F_core = 0.5 * (F_core + F_core.T)
    e_core = vnn + float(np.einsum("pq,pq->", Di, h_eff + F_core))

    if n_a > 0:
        h_act = Ca.T @ F_core @ Ca
        h_act = 0.5 * (h_act + h_act.T)
        eri_act = _transform_eri_4(eri_use, Ca, Ca, Ca, Ca)
        eng = _ActiveSpaceEngine(n_a, (na0, nb0), h_act, eri_act)
        e_act, ci0 = eng.solve_ground_state(ci0=ci_seed)
        dm1_act, dm2_act = _transition_rdm12_sector(eng, ci0, ci0, na0, nb0)
    else:
        h_act = np.zeros((0, 0), dtype=float)
        eri_act = np.zeros((0, 0, 0, 0), dtype=float)
        eng = _ActiveSpaceEngine(0, (0, 0), h_act, eri_act)
        e_act = 0.0
        ci0 = np.ones((1, 1), dtype=float)
        dm1_act = np.zeros((0, 0), dtype=float)
        dm2_act = np.zeros((0, 0, 0, 0), dtype=float)

    e_ref = float(e_core + e_act)
    Da_ao = Ca @ dm1_act @ Ca.T if n_a > 0 else np.zeros((nao, nao), dtype=float)
    Dtot_ao = 2.0 * Di + Da_ao

    # If gradient is not needed, delegate directly to evaluate_pair_domain_pt2 for speed
    if not need_grad:
        res_pt2 = evaluate_pair_domain_pt2(
            S, h_eff, eri_raw, vnn, Ci, Ca, (na0, nb0),
            atom_of=atom_of, coords=coords,
            pair_of_inact=pair_of_inact_list, pair_of_act=pair_of_act_list,
            pair_labels=pair_labels_list, group_atoms=grp_atoms_list,
            domain_tier=domain_tier, domain_mode=domain_mode,
            integral_mode=integral_mode, tau_pair=tau_pair,
            tau_weak=tau_weak, tau_orth=tau_orth, level_shift=level_shift,
            embedded_slab=embedded_slab,
            large_cas_fast_koopmans=large_cas_fast_koopmans,
            ci_seed=ci0,
        )
        return {
            "e_ref_ha": float(res_pt2.e_ref_ha),
            "e_pt2_corr_ha": float(res_pt2.e_pt2_corr_ha),
            "e_tot_ha": float(res_pt2.e_tot_ha),
            "min_denom_ha": float(res_pt2.min_denom_ha),
            "max_amp": float(res_pt2.max_amp),
            "ci_vec": ci0,
            "D_tot_ao": Dtot_ao,
            "pt2_result": res_pt2,
            "wall_time_s": float(time.perf_counter() - t0),
        }

    # --- Forward pass with cached intermediates for exact reverse-mode AD ---
    Jtot = np.einsum("pqrs,rs->pq", eri_use, Dtot_ao, optimize=True)
    Ktot = np.einsum("prqs,rs->pq", eri_use, Dtot_ao, optimize=True)
    F_ao = h_eff + Jtot - 0.5 * Ktot
    F_ao = 0.5 * (F_ao + F_ao.T)

    # Inactive semi-canonicalization
    inact_can_blocks: List[Tuple[List[int], np.ndarray, np.ndarray]] = []
    if n_i > 0:
        if domain_tier == "tier_full" and n_grp == 1:
            Fi = 0.5 * (Ci.T @ F_ao @ Ci + (Ci.T @ F_ao @ Ci).T)
            eps_i, Ui = np.linalg.eigh(Fi)
            Ci_use = Ci @ Ui
            inact_can_blocks.append((list(range(n_i)), eps_i, Ui))
        else:
            Ci_use = Ci.copy()
            eps_i = np.zeros(n_i, dtype=float)
            for g in range(n_grp):
                g_idx = [k for k, grp in enumerate(pair_of_inact_list) if grp == g]
                if not g_idx:
                    continue
                Cg = Ci[:, g_idx]
                Fg = 0.5 * (Cg.T @ F_ao @ Cg + (Cg.T @ F_ao @ Cg).T)
                eg, Ug = np.linalg.eigh(Fg)
                Ci_use[:, g_idx] = Cg @ Ug
                eps_i[g_idx] = eg
                inact_can_blocks.append((g_idx, eg, Ug))
    else:
        Ci_use = Ci
        eps_i = np.zeros(0, dtype=float)

    C_occ = np.hstack([Ci_use, Ca]) if (n_i > 0 and n_a > 0) else (Ci_use if n_i > 0 else Ca)
    P_virt = np.eye(nao, dtype=float) - C_occ @ (C_occ.T @ S)
    Cv_full, eps_v_full, min_pao_full, cache_full = _canonical_pao_domain_forward_cache(
        P_virt, S, F_ao, atom_of, all_atoms, tau_orth
    )
    n_v = Cv_full.shape[1]

    adj = _build_bond_graph(coords)
    pair_domains: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    pair_caches: Dict[Tuple[int, int], Dict[str, Any]] = {}
    pair_weights: Dict[Tuple[int, int], float] = {}
    for I in range(n_grp):
        for J in range(I, n_grp):
            if domain_tier == "tier_full":
                pair_domains[(I, J)] = (Cv_full, eps_v_full)
                pair_caches[(I, J)] = cache_full
                pair_weights[(I, J)] = 1.0
                continue
            w_ij = 1.0
            if domain_mode == "tapered" and I != J:
                # Compute K_pair_max
                orbs_I = [Ci_use[:, k] for k, g in enumerate(pair_of_inact_list) if g == I] + [Ca[:, k] for k, g in enumerate(pair_of_act_list) if g == I]
                orbs_J = [Ci_use[:, k] for k, g in enumerate(pair_of_inact_list) if g == J] + [Ca[:, k] for k, g in enumerate(pair_of_act_list) if g == J]
                kmax = 0.0
                for c1 in orbs_I:
                    for c2 in orbs_J:
                        kv = abs(float(np.einsum("p,q,r,s,pqrs->", c1, c2, c1, c2, eri_use)))
                        if kv > kmax:
                            kmax = kv
                if kmax <= tau_weak:
                    w_ij = 0.0
                elif kmax >= tau_pair:
                    w_ij = 1.0
                else:
                    s_val = (math.log10(max(kmax, 1.0e-30)) - math.log10(max(tau_weak, 1.0e-30))) / max(
                        math.log10(max(tau_pair, 1.0e-30)) - math.log10(max(tau_weak, 1.0e-30)), 1.0e-12
                    )
                    w_ij = _quintic_switch(s_val)
            pair_weights[(I, J)] = w_ij
            if w_ij <= 0.0:
                pair_domains[(I, J)] = (np.zeros((nao, 0), dtype=float), np.zeros(0, dtype=float))
                pair_caches[(I, J)] = {"empty": True}
            else:
                seed_at = grp_atoms_list[I] | grp_atoms_list[J]
                if domain_tier == "tier_0":
                    dom_at = seed_at
                elif domain_tier == "tier_1":
                    dom_at = _expand_atom_set(seed_at, adj, 1)
                elif domain_tier == "tier_2":
                    dom_at = _expand_atom_set(seed_at, adj, 2)
                else:
                    dom_at = all_atoms
                if dom_at == all_atoms:
                    pair_domains[(I, J)] = (Cv_full, eps_v_full)
                    pair_caches[(I, J)] = cache_full
                else:
                    Cv_d, ev_d, _, c_d = _canonical_pao_domain_forward_cache(
                        P_virt, S, F_ao, atom_of, dom_at, tau_orth
                    )
                    pair_domains[(I, J)] = (Cv_d, ev_d)
                    pair_caches[(I, J)] = c_d

    # Adjoint accumulators
    Ci_use_bar = np.zeros_like(Ci_use)
    Ca_bar = np.zeros_like(Ca)
    eps_i_bar = np.zeros_like(eps_i)
    F_ao_bar = np.zeros_like(F_ao)
    P_virt_bar = np.zeros_like(P_virt)
    Cv_bars: Dict[int, np.ndarray] = {}
    ev_bars: Dict[int, np.ndarray] = {}
    cache_by_id: Dict[int, Dict[str, Any]] = {}

    def _get_dom_bars(key: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        c = pair_caches[key]
        cid = id(c)
        if cid not in Cv_bars:
            Cv_d, ev_d = pair_domains[key]
            Cv_bars[cid] = np.zeros_like(Cv_d)
            ev_bars[cid] = np.zeros_like(ev_d)
            cache_by_id[cid] = c
        return Cv_bars[cid], ev_bars[cid]

    h_act_bar = np.zeros_like(h_act)
    eri_act_bar = np.zeros_like(eri_act)
    c0_bar = np.zeros_like(ci0)
    e_act_bar = 0.0

    shift = float(level_shift)
    large_cas_fast = bool(large_cas_fast_koopmans)
    min_denom = float("inf")
    max_amp = 0.0
    e_pt2_total = 0.0
    pair_energies: Dict[str, float] = {
        _pair_key(pair_labels_list, I, J): 0.0 for I in range(n_grp) for J in range(I, n_grp)
    }

    # --- Active-space Koopmans intermediates ---
    h_a = [eng.apply_ann_alpha(ci0, na0, nb0, t) for t in range(n_a)]
    h_b = [eng.apply_ann_beta(ci0, na0, nb0, t) for t in range(n_a)]
    Hh_a = [eng.apply_h_act(v, na0 - 1, nb0) for v in h_a]
    Hh_b = [eng.apply_h_act(v, na0, nb0 - 1) for v in h_b]
    S_m1 = np.zeros((n_a, n_a), dtype=float)
    K_m1 = np.zeros((n_a, n_a), dtype=float)
    for t in range(n_a):
        for u in range(n_a):
            sv = float(np.sum(h_a[t] * h_a[u]) + np.sum(h_b[t] * h_b[u]))
            kv = float(np.sum(h_a[t] * Hh_a[u]) + np.sum(h_b[t] * Hh_b[u])) - e_act * sv
            S_m1[t, u] = sv; K_m1[t, u] = kv

    p_a = [eng.apply_cre_alpha(ci0, na0, nb0, t) for t in range(n_a)]
    p_b = [eng.apply_cre_beta(ci0, na0, nb0, t) for t in range(n_a)]
    Hp_a = [eng.apply_h_act(v, na0 + 1, nb0) for v in p_a]
    Hp_b = [eng.apply_h_act(v, na0, nb0 + 1) for v in p_b]
    S_p1 = np.zeros((n_a, n_a), dtype=float)
    K_p1 = np.zeros((n_a, n_a), dtype=float)
    for t in range(n_a):
        for u in range(n_a):
            sv = float(np.sum(p_a[t] * p_a[u]) + np.sum(p_b[t] * p_b[u]))
            kv = float(np.sum(p_a[t] * Hp_a[u]) + np.sum(p_b[t] * Hp_b[u])) - e_act * sv
            S_p1[t, u] = sv; K_p1[t, u] = kv

    de_m1_orb = np.array([(K_m1[t, t] / S_m1[t, t]) if S_m1[t, t] > 1.0e-12 else float(-F_ao[0, 0]) for t in range(n_a)], dtype=float) if n_a > 0 else np.zeros(0)
    de_p1_orb = np.array([(K_p1[t, t] / S_p1[t, t]) if S_p1[t, t] > 1.0e-12 else float(F_ao[0, 0]) for t in range(n_a)], dtype=float) if n_a > 0 else np.zeros(0)

    # 2-hole & 2-particle tensors
    h2_aa = [[eng.apply_ann_alpha(h_a[t], na0 - 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    h2_bb = [[eng.apply_ann_beta(h_b[t], na0, nb0 - 1, u) for u in range(n_a)] for t in range(n_a)]
    h2_ab = [[eng.apply_ann_beta(h_a[t], na0 - 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    S_m2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_m2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    S_m2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_m2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    Hh2_aa = None; Hh2_bb = None; Hh2_ab = None
    pairs_lt = [(t, u) for t in range(n_a) for u in range(t + 1, n_a)]
    if n_a > 0:
        if pairs_lt:
            m_aa = np.vstack([h2_aa[t][u].ravel() for t, u in pairs_lt])
            m_bb = np.vstack([h2_bb[t][u].ravel() for t, u in pairs_lt])
            s_ss_mat = m_aa @ m_aa.T + m_bb @ m_bb.T
            if large_cas_fast:
                sh_lt = np.array([de_m1_orb[t] + de_m1_orb[u] for t, u in pairs_lt], dtype=float)
                k_ss_mat = 0.5 * (sh_lt[:, None] + sh_lt[None, :]) * s_ss_mat
            else:
                Hh2_aa = [[eng.apply_h_act(h2_aa[t][u], na0 - 2, nb0) if t < u else None for u in range(n_a)] for t in range(n_a)]
                Hh2_bb = [[eng.apply_h_act(h2_bb[t][u], na0, nb0 - 2) if t < u else None for u in range(n_a)] for t in range(n_a)]
                hm_aa = np.vstack([Hh2_aa[t][u].ravel() for t, u in pairs_lt])
                hm_bb = np.vstack([Hh2_bb[t][u].ravel() for t, u in pairs_lt])
                k_ss_mat = (m_aa @ hm_aa.T + m_bb @ hm_bb.T) - e_act * s_ss_mat
            for pi, (t, u) in enumerate(pairs_lt):
                for qi, (v, w) in enumerate(pairs_lt):
                    S_m2_ss[t, u, v, w] = s_ss_mat[pi, qi]; K_m2_ss[t, u, v, w] = k_ss_mat[pi, qi]
        m_ab = np.vstack([h2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
        s_os_mat = m_ab @ m_ab.T
        if large_cas_fast:
            sh_ab = np.array([de_m1_orb[t] + de_m1_orb[u] for t in range(n_a) for u in range(n_a)], dtype=float)
            k_os_mat = 0.5 * (sh_ab[:, None] + sh_ab[None, :]) * s_os_mat
        else:
            Hh2_ab = [[eng.apply_h_act(h2_ab[t][u], na0 - 1, nb0 - 1) for u in range(n_a)] for t in range(n_a)]
            hm_ab = np.vstack([Hh2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
            k_os_mat = (m_ab @ hm_ab.T) - e_act * s_os_mat
        S_m2_os = s_os_mat.reshape(n_a, n_a, n_a, n_a)
        K_m2_os = k_os_mat.reshape(n_a, n_a, n_a, n_a)

    p2_aa = [[eng.apply_cre_alpha(p_a[t], na0 + 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    p2_bb = [[eng.apply_cre_beta(p_b[t], na0, nb0 + 1, u) for u in range(n_a)] for t in range(n_a)]
    p2_ab = [[eng.apply_cre_beta(p_a[t], na0 + 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    S_p2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_p2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    S_p2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_p2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    Hp2_aa = None; Hp2_bb = None; Hp2_ab = None
    if n_a > 0:
        if pairs_lt:
            m_aa = np.vstack([p2_aa[t][u].ravel() for t, u in pairs_lt])
            m_bb = np.vstack([p2_bb[t][u].ravel() for t, u in pairs_lt])
            s_ss_mat = m_aa @ m_aa.T + m_bb @ m_bb.T
            if large_cas_fast:
                sh_lt = np.array([de_p1_orb[t] + de_p1_orb[u] for t, u in pairs_lt], dtype=float)
                k_ss_mat = 0.5 * (sh_lt[:, None] + sh_lt[None, :]) * s_ss_mat
            else:
                Hp2_aa = [[eng.apply_h_act(p2_aa[t][u], na0 + 2, nb0) if t < u else None for u in range(n_a)] for t in range(n_a)]
                Hp2_bb = [[eng.apply_h_act(p2_bb[t][u], na0, nb0 + 2) if t < u else None for u in range(n_a)] for t in range(n_a)]
                hm_aa = np.vstack([Hp2_aa[t][u].ravel() for t, u in pairs_lt])
                hm_bb = np.vstack([Hp2_bb[t][u].ravel() for t, u in pairs_lt])
                k_ss_mat = (m_aa @ hm_aa.T + m_bb @ hm_bb.T) - e_act * s_ss_mat
            for pi, (t, u) in enumerate(pairs_lt):
                for qi, (v, w) in enumerate(pairs_lt):
                    S_p2_ss[t, u, v, w] = s_ss_mat[pi, qi]; K_p2_ss[t, u, v, w] = k_ss_mat[pi, qi]
        m_ab = np.vstack([p2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
        s_os_mat = m_ab @ m_ab.T
        if large_cas_fast:
            sh_ab = np.array([de_p1_orb[t] + de_p1_orb[u] for t in range(n_a) for u in range(n_a)], dtype=float)
            k_os_mat = 0.5 * (sh_ab[:, None] + sh_ab[None, :]) * s_os_mat
        else:
            Hp2_ab = [[eng.apply_h_act(p2_ab[t][u], na0 + 1, nb0 + 1) for u in range(n_a)] for t in range(n_a)]
            hm_ab = np.vstack([Hp2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
            k_os_mat = (m_ab @ hm_ab.T) - e_act * s_os_mat
        S_p2_os = s_os_mat.reshape(n_a, n_a, n_a, n_a)
        K_p2_os = k_os_mat.reshape(n_a, n_a, n_a, n_a)

    # Adjoints for S/K active tensors
    S_m1_bar = np.zeros_like(S_m1); K_m1_bar = np.zeros_like(K_m1)
    S_p1_bar = np.zeros_like(S_p1); K_p1_bar = np.zeros_like(K_p1)
    S_m2_ss_bar = np.zeros_like(S_m2_ss); K_m2_ss_bar = np.zeros_like(K_m2_ss)
    S_m2_os_bar = np.zeros_like(S_m2_os); K_m2_os_bar = np.zeros_like(K_m2_os)
    S_p2_ss_bar = np.zeros_like(S_p2_ss); K_p2_ss_bar = np.zeros_like(K_p2_ss)
    S_p2_os_bar = np.zeros_like(S_p2_os); K_p2_os_bar = np.zeros_like(K_p2_os)

    # -----------------------------------------------------------------------
    # 1. V^{(0)}_{ijab}
    # -----------------------------------------------------------------------
    if n_i > 0:
        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            for J in range(I, n_grp):
                inact_J = [k for k, g in enumerate(pair_of_inact_list) if g == J]
                if not inact_J:
                    continue
                w_ij = pair_weights[(I, J)]
                Cv_dom, eps_v_dom = pair_domains[(I, J)]
                nv_d = Cv_dom.shape[1]
                if nv_d == 0 or w_ij <= 0.0:
                    continue
                Cv_dom_bar, ev_dom_bar = _get_dom_bars((I, J))
                Ci_I = Ci_use[:, inact_I]
                Ci_J = Ci_use[:, inact_J]
                g_iajb = _transform_eri_4(eri_use, Ci_I, Cv_dom, Ci_J, Cv_dom)
                g_bar = np.zeros_like(g_iajb)
                for ii, i_orb in enumerate(inact_I):
                    for jj, j_orb in enumerate(inact_J):
                        if I == J and j_orb < i_orb:
                            continue
                        for a in range(nv_d):
                            for b in range(a, nv_d):
                                g1 = float(g_iajb[ii, a, jj, b])
                                g2 = float(g_iajb[ii, b, jj, a])
                                if i_orb == j_orb and a == b:
                                    nv = g1 * g1; dnv_dg1 = 2.0 * g1; dnv_dg2 = 0.0
                                elif i_orb == j_orb or a == b:
                                    nv = 2.0 * g1 * g1; dnv_dg1 = 4.0 * g1; dnv_dg2 = 0.0
                                else:
                                    nv = 4.0 * (g1 * g1 + g2 * g2 - g1 * g2)
                                    dnv_dg1 = 4.0 * (2.0 * g1 - g2)
                                    dnv_dg2 = 4.0 * (2.0 * g2 - g1)
                                d_orb = float(eps_v_dom[a] + eps_v_dom[b] - eps_i[i_orb] - eps_i[j_orb])
                                ec, nb, _, db, d_eff, amp = _sc_energy_and_adjoints(nv, 0.0, d_orb, shift, w_ij)
                                if d_eff > 1.0e-12:
                                    min_denom = min(min_denom, d_eff)
                                    max_amp = max(max_amp, amp)
                                    e_pt2_total += ec
                                    pair_energies[_pair_key(pair_labels_list, I, J)] += ec
                                    g_bar[ii, a, jj, b] += nb * dnv_dg1
                                    g_bar[ii, b, jj, a] += nb * dnv_dg2
                                    ev_dom_bar[a] += db
                                    ev_dom_bar[b] += db
                                    eps_i_bar[i_orb] -= db
                                    eps_i_bar[j_orb] -= db
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Cv_dom, Ci_J, Cv_dom, g_bar)
                Ci_use_bar[:, inact_I] += c1b
                Ci_use_bar[:, inact_J] += c3b
                Cv_dom_bar += c2b + c4b

    # -----------------------------------------------------------------------
    # 2. V^{(+2)}_{ij}
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0:
        g_itju = _transform_eri_4(eri_use, Ci_use, Ca, Ci_use, Ca)
        g_bar = np.zeros_like(g_itju)
        for i_orb in range(n_i):
            I = pair_of_inact_list[i_orb]
            for j_orb in range(i_orb, n_i):
                J = pair_of_inact_list[j_orb]
                gi, gj = (I, J) if I <= J else (J, I)
                w_ij = pair_weights[(gi, gj)]
                if w_ij <= 0.0:
                    continue
                M = g_itju[i_orb, :, j_orb, :]
                if i_orb == j_orb:
                    nt = float(np.einsum("tu,vw,tuvw->", M, M, S_p2_os))
                    kt = float(np.einsum("tu,vw,tuvw->", M, M, K_p2_os))
                else:
                    A = np.triu(M - M.T, k=1)
                    nss = float(np.einsum("tu,vw,tuvw->", A, A, S_p2_ss))
                    kss = float(np.einsum("tu,vw,tuvw->", A, A, K_p2_ss))
                    nos = float(np.einsum("tu,vw,tuvw->", M, M, S_p2_os) + np.einsum("ut,wv,tuvw->", M, M, S_p2_os))
                    kos = float(np.einsum("tu,vw,tuvw->", M, M, K_p2_os) + np.einsum("ut,wv,tuvw->", M, M, K_p2_os))
                    nt = nss + nos; kt = kss + kos
                d_orb = float(-eps_i[i_orb] - eps_i[j_orb])
                ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, w_ij)
                if d_eff > 1.0e-12:
                    min_denom = min(min_denom, d_eff)
                    max_amp = max(max_amp, amp)
                    e_pt2_total += ec
                    pair_energies[_pair_key(pair_labels_list, gi, gj)] += ec
                    eps_i_bar[i_orb] -= db
                    eps_i_bar[j_orb] -= db
                    if i_orb == j_orb:
                        S_p2_os_bar += nb * np.einsum("tu,vw->tuvw", M, M)
                        K_p2_os_bar += kb * np.einsum("tu,vw->tuvw", M, M)
                        M_bar = (
                            nb * (np.einsum("vw,tuvw->tu", M, S_p2_os) + np.einsum("vw,vwtu->tu", M, S_p2_os))
                            + kb * (np.einsum("vw,tuvw->tu", M, K_p2_os) + np.einsum("vw,vwtu->tu", M, K_p2_os))
                        )
                    else:
                        A = np.triu(M - M.T, k=1)
                        S_p2_ss_bar += nb * np.einsum("tu,vw->tuvw", A, A)
                        K_p2_ss_bar += kb * np.einsum("tu,vw->tuvw", A, A)
                        A_bar = (
                            nb * (np.einsum("vw,tuvw->tu", A, S_p2_ss) + np.einsum("vw,vwtu->tu", A, S_p2_ss))
                            + kb * (np.einsum("vw,tuvw->tu", A, K_p2_ss) + np.einsum("vw,vwtu->tu", A, K_p2_ss))
                        )
                        A_bar_u = np.triu(A_bar, k=1)
                        M_bar = A_bar_u - A_bar_u.T
                        S_p2_os_bar += nb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                        K_p2_os_bar += kb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                        M_bar += (
                            nb * (
                                np.einsum("vw,tuvw->tu", M, S_p2_os) + np.einsum("vw,vwtu->tu", M, S_p2_os)
                                + np.einsum("wv,tuvw->ut", M, S_p2_os) + np.einsum("wv,vwtu->ut", M, S_p2_os)
                            )
                            + kb * (
                                np.einsum("vw,tuvw->tu", M, K_p2_os) + np.einsum("vw,vwtu->tu", M, K_p2_os)
                                + np.einsum("wv,tuvw->ut", M, K_p2_os) + np.einsum("wv,vwtu->ut", M, K_p2_os)
                            )
                        )
                    g_bar[i_orb, :, j_orb, :] += M_bar
        c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_use, Ca, Ci_use, Ca, g_bar)
        Ci_use_bar += c1b + c3b
        Ca_bar += c2b + c4b

    # -----------------------------------------------------------------------
    # 3. V^{(-2)}_{ab}
    # -----------------------------------------------------------------------
    if n_a > 0 and n_v > 0:
        if domain_tier == "tier_full":
            Cv_dom_bar, ev_dom_bar = _get_dom_bars((0, 0))
            g_atbu = _transform_eri_4(eri_use, Cv_full, Ca, Cv_full, Ca)
            g_bar = np.zeros_like(g_atbu)
            for a in range(n_v):
                for b in range(a, n_v):
                    M = g_atbu[a, :, b, :]
                    if a == b:
                        nt = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os))
                        kt = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os))
                    else:
                        A = np.triu(M - M.T, k=1)
                        nt = float(np.einsum("tu,vw,tuvw->", A, A, S_m2_ss) + np.einsum("tu,vw,tuvw->", M, M, S_m2_os) + np.einsum("ut,wv,tuvw->", M, M, S_m2_os))
                        kt = float(np.einsum("tu,vw,tuvw->", A, A, K_m2_ss) + np.einsum("tu,vw,tuvw->", M, M, K_m2_os) + np.einsum("ut,wv,tuvw->", M, M, K_m2_os))
                    d_orb = float(eps_v_full[a] + eps_v_full[b])
                    ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                    if d_eff > 1.0e-12:
                        min_denom = min(min_denom, d_eff)
                        max_amp = max(max_amp, amp)
                        e_pt2_total += ec
                        ev_dom_bar[a] += db; ev_dom_bar[b] += db
                        if a == b:
                            S_m2_os_bar += nb * np.einsum("tu,vw->tuvw", M, M)
                            K_m2_os_bar += kb * np.einsum("tu,vw->tuvw", M, M)
                            M_bar = (
                                nb * (np.einsum("vw,tuvw->tu", M, S_m2_os) + np.einsum("vw,vwtu->tu", M, S_m2_os))
                                + kb * (np.einsum("vw,tuvw->tu", M, K_m2_os) + np.einsum("vw,vwtu->tu", M, K_m2_os))
                            )
                        else:
                            A = np.triu(M - M.T, k=1)
                            S_m2_ss_bar += nb * np.einsum("tu,vw->tuvw", A, A)
                            K_m2_ss_bar += kb * np.einsum("tu,vw->tuvw", A, A)
                            A_bar = (
                                nb * (np.einsum("vw,tuvw->tu", A, S_m2_ss) + np.einsum("vw,vwtu->tu", A, S_m2_ss))
                                + kb * (np.einsum("vw,tuvw->tu", A, K_m2_ss) + np.einsum("vw,vwtu->tu", A, K_m2_ss))
                            )
                            A_bar_u = np.triu(A_bar, k=1)
                            M_bar = A_bar_u - A_bar_u.T
                            S_m2_os_bar += nb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                            K_m2_os_bar += kb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                            M_bar += (
                                nb * (
                                    np.einsum("vw,tuvw->tu", M, S_m2_os) + np.einsum("vw,vwtu->tu", M, S_m2_os)
                                    + np.einsum("wv,tuvw->ut", M, S_m2_os) + np.einsum("wv,vwtu->ut", M, S_m2_os)
                                )
                                + kb * (
                                    np.einsum("vw,tuvw->tu", M, K_m2_os) + np.einsum("vw,vwtu->tu", M, K_m2_os)
                                    + np.einsum("wv,tuvw->ut", M, K_m2_os) + np.einsum("wv,vwtu->ut", M, K_m2_os)
                                )
                            )
                        g_bar[a, :, b, :] += M_bar
            c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Cv_full, Ca, Cv_full, Ca, g_bar)
            Cv_dom_bar += c1b + c3b
            Ca_bar += c2b + c4b
        else:
            for I in range(n_grp):
                act_I = [t for t, g in enumerate(pair_of_act_list) if g == I]
                if not act_I:
                    continue
                for J in range(I, n_grp):
                    act_J = [t for t, g in enumerate(pair_of_act_list) if g == J]
                    if not act_J:
                        continue
                    w_ij = pair_weights[(I, J)]
                    Cv_dom, eps_v_dom = pair_domains[(I, J)]
                    nv_d = Cv_dom.shape[1]
                    if nv_d == 0 or w_ij <= 0.0:
                        continue
                    Cv_dom_bar, ev_dom_bar = _get_dom_bars((I, J))
                    g_dom = _transform_eri_4(eri_use, Cv_dom, Ca, Cv_dom, Ca)
                    g_bar = np.zeros_like(g_dom)
                    pair_mask = np.zeros((n_a, n_a), dtype=float)
                    for t in act_I:
                        for u in act_J:
                            pair_mask[t, u] = 1.0
                            pair_mask[u, t] = 1.0
                    for a in range(nv_d):
                        for b in range(a, nv_d):
                            M = g_dom[a, :, b, :] * pair_mask
                            if not np.any(M):
                                continue
                            if a == b:
                                nt = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os))
                                kt = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os))
                            else:
                                A = np.triu(M - M.T, k=1)
                                nt = float(np.einsum("tu,vw,tuvw->", A, A, S_m2_ss) + np.einsum("tu,vw,tuvw->", M, M, S_m2_os) + np.einsum("ut,wv,tuvw->", M, M, S_m2_os))
                                kt = float(np.einsum("tu,vw,tuvw->", A, A, K_m2_ss) + np.einsum("tu,vw,tuvw->", M, M, K_m2_os) + np.einsum("ut,wv,tuvw->", M, M, K_m2_os))
                            d_orb = float(eps_v_dom[a] + eps_v_dom[b])
                            ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, w_ij)
                            if d_eff > 1.0e-12:
                                min_denom = min(min_denom, d_eff)
                                max_amp = max(max_amp, amp)
                                e_pt2_total += ec
                                pair_energies[_pair_key(pair_labels_list, I, J)] += ec
                                ev_dom_bar[a] += db; ev_dom_bar[b] += db
                                if a == b:
                                    S_m2_os_bar += nb * np.einsum("tu,vw->tuvw", M, M)
                                    K_m2_os_bar += kb * np.einsum("tu,vw->tuvw", M, M)
                                    M_bar = (
                                        nb * (np.einsum("vw,tuvw->tu", M, S_m2_os) + np.einsum("vw,vwtu->tu", M, S_m2_os))
                                        + kb * (np.einsum("vw,tuvw->tu", M, K_m2_os) + np.einsum("vw,vwtu->tu", M, K_m2_os))
                                    )
                                else:
                                    A = np.triu(M - M.T, k=1)
                                    S_m2_ss_bar += nb * np.einsum("tu,vw->tuvw", A, A)
                                    K_m2_ss_bar += kb * np.einsum("tu,vw->tuvw", A, A)
                                    A_bar = (
                                        nb * (np.einsum("vw,tuvw->tu", A, S_m2_ss) + np.einsum("vw,vwtu->tu", A, S_m2_ss))
                                        + kb * (np.einsum("vw,tuvw->tu", A, K_m2_ss) + np.einsum("vw,vwtu->tu", A, K_m2_ss))
                                    )
                                    A_bar_u = np.triu(A_bar, k=1)
                                    M_bar = A_bar_u - A_bar_u.T
                                    S_m2_os_bar += nb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                                    K_m2_os_bar += kb * (np.einsum("tu,vw->tuvw", M, M) + np.einsum("ut,wv->tuvw", M, M))
                                    M_bar += (
                                        nb * (
                                            np.einsum("vw,tuvw->tu", M, S_m2_os) + np.einsum("vw,vwtu->tu", M, S_m2_os)
                                            + np.einsum("wv,tuvw->ut", M, S_m2_os) + np.einsum("wv,vwtu->ut", M, S_m2_os)
                                        )
                                        + kb * (
                                            np.einsum("vw,tuvw->tu", M, K_m2_os) + np.einsum("vw,vwtu->tu", M, K_m2_os)
                                            + np.einsum("wv,tuvw->ut", M, K_m2_os) + np.einsum("wv,vwtu->ut", M, K_m2_os)
                                        )
                                    )
                                g_bar[a, :, b, :] += M_bar * pair_mask
                    c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Cv_dom, Ca, Cv_dom, Ca, g_bar)
                    Cv_dom_bar += c1b + c3b
                    Ca_bar += c2b + c4b

    # -----------------------------------------------------------------------
    # 4. V^{(-1)}_{i, ab}
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0 and n_v > 0:
        if domain_tier == "tier_full":
            Cv_dom_bar, ev_dom_bar = _get_dom_bars((0, 0))
            g_iabt = _transform_eri_4(eri_use, Ci_use, Cv_full, Cv_full, Ca)
            g_bar = np.zeros_like(g_iabt)
            for i_orb in range(n_i):
                for a in range(n_v):
                    for b in range(a, n_v):
                        v1 = g_iabt[i_orb, a, b, :]
                        v2 = g_iabt[i_orb, b, a, :]
                        if a == b:
                            nt = float(v1 @ S_m1 @ v1); kt = float(v1 @ K_m1 @ v1)
                        else:
                            vd = v1 - v2
                            nt = float(vd @ S_m1 @ vd + v1 @ S_m1 @ v1 + v2 @ S_m1 @ v2)
                            kt = float(vd @ K_m1 @ vd + v1 @ K_m1 @ v1 + v2 @ K_m1 @ v2)
                        d_orb = float(eps_v_full[a] + eps_v_full[b] - eps_i[i_orb])
                        ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                        if d_eff > 1.0e-12:
                            min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                            e_pt2_total += ec
                            ev_dom_bar[a] += db; ev_dom_bar[b] += db; eps_i_bar[i_orb] -= db
                            if a == b:
                                S_m1_bar += nb * np.outer(v1, v1)
                                K_m1_bar += kb * np.outer(v1, v1)
                                g_bar[i_orb, a, b, :] += 2.0 * (nb * (S_m1 @ v1) + kb * (K_m1 @ v1))
                            else:
                                vd = v1 - v2
                                S_m1_bar += nb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                K_m1_bar += kb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                g_bar[i_orb, a, b, :] += 2.0 * (nb * (S_m1 @ (vd + v1)) + kb * (K_m1 @ (vd + v1)))
                                g_bar[i_orb, b, a, :] += 2.0 * (nb * (S_m1 @ (-vd + v2)) + kb * (K_m1 @ (-vd + v2)))
            c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_use, Cv_full, Cv_full, Ca, g_bar)
            Ci_use_bar += c1b; Cv_dom_bar += c2b + c3b; Ca_bar += c4b
        else:
            for I in range(n_grp):
                inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
                if not inact_I:
                    continue
                Cv_dom, eps_v_dom = pair_domains[(I, I)]
                nv_d = Cv_dom.shape[1]
                if nv_d == 0:
                    continue
                Cv_dom_bar, ev_dom_bar = _get_dom_bars((I, I))
                Ci_I = Ci_use[:, inact_I]
                g_iabt = _transform_eri_4(eri_use, Ci_I, Cv_dom, Cv_dom, Ca)
                g_bar = np.zeros_like(g_iabt)
                for ii, i_orb in enumerate(inact_I):
                    for a in range(nv_d):
                        for b in range(a, nv_d):
                            v1 = g_iabt[ii, a, b, :]
                            v2 = g_iabt[ii, b, a, :]
                            if a == b:
                                nt = float(v1 @ S_m1 @ v1); kt = float(v1 @ K_m1 @ v1)
                            else:
                                vd = v1 - v2
                                nt = float(vd @ S_m1 @ vd + v1 @ S_m1 @ v1 + v2 @ S_m1 @ v2)
                                kt = float(vd @ K_m1 @ vd + v1 @ K_m1 @ v1 + v2 @ K_m1 @ v2)
                            d_orb = float(eps_v_dom[a] + eps_v_dom[b] - eps_i[i_orb])
                            ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                            if d_eff > 1.0e-12:
                                min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                                e_pt2_total += ec
                                pair_energies[_pair_key(pair_labels_list, I, I)] += ec
                                ev_dom_bar[a] += db; ev_dom_bar[b] += db; eps_i_bar[i_orb] -= db
                                if a == b:
                                    S_m1_bar += nb * np.outer(v1, v1)
                                    K_m1_bar += kb * np.outer(v1, v1)
                                    g_bar[ii, a, b, :] += 2.0 * (nb * (S_m1 @ v1) + kb * (K_m1 @ v1))
                                else:
                                    vd = v1 - v2
                                    S_m1_bar += nb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                    K_m1_bar += kb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                    g_bar[ii, a, b, :] += 2.0 * (nb * (S_m1 @ (vd + v1)) + kb * (K_m1 @ (vd + v1)))
                                    g_bar[ii, b, a, :] += 2.0 * (nb * (S_m1 @ (-vd + v2)) + kb * (K_m1 @ (-vd + v2)))
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Cv_dom, Cv_dom, Ca, g_bar)
                Ci_use_bar[:, inact_I] += c1b; Cv_dom_bar += c2b + c3b; Ca_bar += c4b

    # -----------------------------------------------------------------------
    # 5. V^{(+1)}_{ij, a}
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0 and n_v > 0:
        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            for J in range(I, n_grp):
                inact_J = [k for k, g in enumerate(pair_of_inact_list) if g == J]
                if not inact_J:
                    continue
                w_ij = pair_weights[(I, J)]
                Cv_dom, eps_v_dom = pair_domains[(I, J)]
                nv_d = Cv_dom.shape[1]
                if nv_d == 0 or w_ij <= 0.0:
                    continue
                Cv_dom_bar, ev_dom_bar = _get_dom_bars((I, J))
                Ci_I = Ci_use[:, inact_I]
                Ci_J = Ci_use[:, inact_J]
                g1_all = _transform_eri_4(eri_use, Ci_I, Cv_dom, Ci_J, Ca)
                g2_all = _transform_eri_4(eri_use, Ci_I, Ca, Ci_J, Cv_dom)
                g1_bar = np.zeros_like(g1_all)
                g2_bar = np.zeros_like(g2_all)
                for ii, i_orb in enumerate(inact_I):
                    for jj, j_orb in enumerate(inact_J):
                        if I == J and j_orb < i_orb:
                            continue
                        for a in range(nv_d):
                            v1 = g1_all[ii, a, jj, :]
                            v2 = g2_all[ii, :, jj, a]
                            if i_orb == j_orb:
                                nt = float(v1 @ S_p1 @ v1); kt = float(v1 @ K_p1 @ v1)
                            else:
                                vd = v1 - v2
                                nt = float(vd @ S_p1 @ vd + v1 @ S_p1 @ v1 + v2 @ S_p1 @ v2)
                                kt = float(vd @ K_p1 @ vd + v1 @ K_p1 @ v1 + v2 @ K_p1 @ v2)
                            d_orb = float(eps_v_dom[a] - eps_i[i_orb] - eps_i[j_orb])
                            ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, w_ij)
                            if d_eff > 1.0e-12:
                                min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                                e_pt2_total += ec
                                pair_energies[_pair_key(pair_labels_list, I, J)] += ec
                                ev_dom_bar[a] += db; eps_i_bar[i_orb] -= db; eps_i_bar[j_orb] -= db
                                if i_orb == j_orb:
                                    S_p1_bar += nb * np.outer(v1, v1)
                                    K_p1_bar += kb * np.outer(v1, v1)
                                    g1_bar[ii, a, jj, :] += 2.0 * (nb * (S_p1 @ v1) + kb * (K_p1 @ v1))
                                else:
                                    vd = v1 - v2
                                    S_p1_bar += nb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                    K_p1_bar += kb * (np.outer(vd, vd) + np.outer(v1, v1) + np.outer(v2, v2))
                                    g1_bar[ii, a, jj, :] += 2.0 * (nb * (S_p1 @ (vd + v1)) + kb * (K_p1 @ (vd + v1)))
                                    g2_bar[ii, :, jj, a] += 2.0 * (nb * (S_p1 @ (-vd + v2)) + kb * (K_p1 @ (-vd + v2)))
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Cv_dom, Ci_J, Ca, g1_bar)
                Ci_use_bar[:, inact_I] += c1b; Cv_dom_bar += c2b; Ci_use_bar[:, inact_J] += c3b; Ca_bar += c4b
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Ca, Ci_J, Cv_dom, g2_bar)
                Ci_use_bar[:, inact_I] += c1b; Ca_bar += c2b; Ci_use_bar[:, inact_J] += c3b; Cv_dom_bar += c4b

    # Precompute E_{uv} |0> for exact V^{(+1')} and V^{(-1')}
    E_uv_ci = [[eng.apply_epq(ci0, na0, nb0, u, v) for v in range(n_a)] for u in range(n_a)] if n_a > 0 else []

    # -----------------------------------------------------------------------
    # 6. V^{(+1')}_i
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0:
        F_core_ia = Ci_use.T @ F_core @ Ca
        g_itvu = _transform_eri_4(eri_use, Ci_use, Ca, Ca, Ca)
        F_core_ia_bar = np.zeros_like(F_core_ia)
        g_itvu_bar = np.zeros_like(g_itvu)
        for i_orb in range(n_i):
            I = pair_of_inact_list[i_orb]
            h_vec = F_core_ia[i_orb, :]
            g_tuv = g_itvu[i_orb]
            phi_a = np.zeros((eng.sector_size(na0 + 1), eng.sector_size(nb0)), dtype=float)
            phi_b = np.zeros((eng.sector_size(na0), eng.sector_size(nb0 + 1)), dtype=float)
            for t in range(n_a):
                ht = float(h_vec[t])
                if abs(ht) > 1.0e-15:
                    phi_a += ht * p_a[t]
                    phi_b += ht * p_b[t]
                rhs_t = np.zeros_like(ci0)
                for u in range(n_a):
                    for v in range(n_a):
                        gval = float(g_tuv[t, u, v])
                        if abs(gval) > 1.0e-15:
                            rhs_t += gval * E_uv_ci[u][v]
                if np.any(rhs_t):
                    phi_a += eng.apply_cre_alpha(rhs_t, na0, nb0, t)
                    phi_b += eng.apply_cre_beta(rhs_t, na0, nb0, t)
            nt = float(np.sum(phi_a * phi_a) + np.sum(phi_b * phi_b))
            if nt > 1.0e-16:
                if large_cas_fast:
                    k_over_n = float(np.mean(de_p1_orb)) if de_p1_orb.size else 0.0
                    kt = k_over_n * nt; Hpa = None; Hpb = None
                else:
                    Hpa = eng.apply_h_act(phi_a, na0 + 1, nb0)
                    Hpb = eng.apply_h_act(phi_b, na0, nb0 + 1)
                    kt = float(np.sum(phi_a * Hpa) + np.sum(phi_b * Hpb)) - e_act * nt
                d_orb = float(-eps_i[i_orb])
                ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                if d_eff > 1.0e-12:
                    min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                    e_pt2_total += ec
                    pair_energies[_pair_key(pair_labels_list, I, I)] += ec
                    eps_i_bar[i_orb] -= db
                    if not large_cas_fast:
                        e_act_bar -= kb * nt
                        _accumulate_h_act_vjp(eng, phi_a, phi_a, na0 + 1, nb0, kb, h_act_bar, eri_act_bar)
                        _accumulate_h_act_vjp(eng, phi_b, phi_b, na0, nb0 + 1, kb, h_act_bar, eri_act_bar)
                        pa_bar = 2.0 * (nb * phi_a + kb * (Hpa - e_act * phi_a))
                        pb_bar = 2.0 * (nb * phi_b + kb * (Hpb - e_act * phi_b))
                    else:
                        nb_eff = nb + kb * (float(np.mean(de_p1_orb)) if de_p1_orb.size else 0.0)
                        pa_bar = 2.0 * nb_eff * phi_a
                        pb_bar = 2.0 * nb_eff * phi_b
                    for t in range(n_a):
                        F_core_ia_bar[i_orb, t] += float(np.sum(pa_bar * p_a[t]) + np.sum(pb_bar * p_b[t]))
                        rhs_t_bar = _apply_cre_alpha_T(eng, pa_bar, na0, nb0, t) + _apply_cre_beta_T(eng, pb_bar, na0, nb0, t)
                        c0_bar += float(h_vec[t]) * rhs_t_bar
                        for u in range(n_a):
                            for v in range(n_a):
                                g_itvu_bar[i_orb, t, u, v] += float(np.sum(rhs_t_bar * E_uv_ci[u][v]))
                        if np.any(g_tuv[t]):
                            c0_bar += eng.apply_one_body(rhs_t_bar, na0, nb0, g_tuv[t].T)
        Ci_use_bar += F_core @ Ca @ F_core_ia_bar.T
        Ca_bar += F_core @ Ci_use @ F_core_ia_bar
        F_core_bar_from_ia = Ci_use @ F_core_ia_bar @ Ca.T
        F_core_bar_from_ia = 0.5 * (F_core_bar_from_ia + F_core_bar_from_ia.T)
        J_fcb = np.einsum("pqrs,rs->pq", eri_use, F_core_bar_from_ia, optimize=True)
        K_fcb = np.einsum("prqs,rs->pq", eri_use, F_core_bar_from_ia, optimize=True)
        Ci_use_bar += 2.0 * ((2.0 * J_fcb - K_fcb) @ Ci_use)
        c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_use, Ca, Ca, Ca, g_itvu_bar)
        Ci_use_bar += c1b; Ca_bar += c2b + c3b + c4b

    # -----------------------------------------------------------------------
    # 7. V^{(-1')}_a
    # -----------------------------------------------------------------------
    if n_a > 0 and n_v > 0:
        if domain_tier == "tier_full":
            m1p_tasks = [(0, list(range(n_a)), (0, 0), Cv_full, eps_v_full)]
        else:
            m1p_tasks = []
            for I in range(n_grp):
                act_I = [t for t, g in enumerate(pair_of_act_list) if g == I]
                if not act_I:
                    continue
                Cv_d, ev_d = pair_domains[(I, I)]
                if Cv_d.shape[1] == 0:
                    continue
                m1p_tasks.append((I, act_I, (I, I), Cv_d, ev_d))

        for I, act_I, dom_key, Cv_d, ev_d in m1p_tasks:
            Cv_d_bar, ev_d_bar = _get_dom_bars(dom_key)
            nv_d = Cv_d.shape[1]
            F_core_va = Cv_d.T @ F_core @ Ca
            g_atvu = _transform_eri_4(eri_use, Cv_d, Ca, Ca, Ca)
            F_core_va_bar = np.zeros_like(F_core_va)
            g_atvu_bar = np.zeros_like(g_atvu)
            for a in range(nv_d):
                h_vec = F_core_va[a, :]
                g_tuv = g_atvu[a]
                g_exch = np.einsum("uut->t", g_tuv)
                phi_a = np.zeros((eng.sector_size(na0 - 1), eng.sector_size(nb0)), dtype=float)
                phi_b = np.zeros((eng.sector_size(na0), eng.sector_size(nb0 - 1)), dtype=float)
                for t in act_I:
                    ht = float(h_vec[t] - g_exch[t])
                    if abs(ht) > 1.0e-15:
                        phi_a += ht * h_a[t]
                        phi_b += ht * h_b[t]
                    rhs_t = np.zeros_like(ci0)
                    for u in range(n_a):
                        for v in range(n_a):
                            gval = float(g_tuv[t, u, v])
                            if abs(gval) > 1.0e-15:
                                rhs_t += gval * E_uv_ci[u][v]
                    if np.any(rhs_t):
                        phi_a += eng.apply_ann_alpha(rhs_t, na0, nb0, t)
                        phi_b += eng.apply_ann_beta(rhs_t, na0, nb0, t)
                nt = float(np.sum(phi_a * phi_a) + np.sum(phi_b * phi_b))
                if nt > 1.0e-16:
                    if large_cas_fast:
                        k_over_n = float(np.mean(de_m1_orb)) if de_m1_orb.size else 0.0
                        kt = k_over_n * nt; Hpa = None; Hpb = None
                    else:
                        Hpa = eng.apply_h_act(phi_a, na0 - 1, nb0)
                        Hpb = eng.apply_h_act(phi_b, na0, nb0 - 1)
                        kt = float(np.sum(phi_a * Hpa) + np.sum(phi_b * Hpb)) - e_act * nt
                    d_orb = float(ev_d[a])
                    ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                    if d_eff > 1.0e-12:
                        min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                        e_pt2_total += ec
                        pair_energies[_pair_key(pair_labels_list, I, I)] += ec
                        ev_d_bar[a] += db
                        if not large_cas_fast:
                            e_act_bar -= kb * nt
                            _accumulate_h_act_vjp(eng, phi_a, phi_a, na0 - 1, nb0, kb, h_act_bar, eri_act_bar)
                            _accumulate_h_act_vjp(eng, phi_b, phi_b, na0, nb0 - 1, kb, h_act_bar, eri_act_bar)
                            pa_bar = 2.0 * (nb * phi_a + kb * (Hpa - e_act * phi_a))
                            pb_bar = 2.0 * (nb * phi_b + kb * (Hpb - e_act * phi_b))
                        else:
                            nb_eff = nb + kb * (float(np.mean(de_m1_orb)) if de_m1_orb.size else 0.0)
                            pa_bar = 2.0 * nb_eff * phi_a
                            pb_bar = 2.0 * nb_eff * phi_b
                        for t in act_I:
                            he_bar = float(np.sum(pa_bar * h_a[t]) + np.sum(pb_bar * h_b[t]))
                            F_core_va_bar[a, t] += he_bar
                            for u in range(n_a):
                                g_atvu_bar[a, u, u, t] -= he_bar
                            rhs_t_bar = _apply_ann_alpha_T(eng, pa_bar, na0, nb0, t) + _apply_ann_beta_T(eng, pb_bar, na0, nb0, t)
                            c0_bar += float(h_vec[t] - g_exch[t]) * rhs_t_bar
                            for u in range(n_a):
                                for v in range(n_a):
                                    g_atvu_bar[a, t, u, v] += float(np.sum(rhs_t_bar * E_uv_ci[u][v]))
                            if np.any(g_tuv[t]):
                                c0_bar += eng.apply_one_body(rhs_t_bar, na0, nb0, g_tuv[t].T)
            Cv_d_bar += F_core @ Ca @ F_core_va_bar.T
            Ca_bar += F_core @ Cv_d @ F_core_va_bar
            Fc_bar_va = Cv_d @ F_core_va_bar @ Ca.T
            Fc_bar_va = 0.5 * (Fc_bar_va + Fc_bar_va.T)
            if n_i > 0:
                J_fcb = np.einsum("pqrs,rs->pq", eri_use, Fc_bar_va, optimize=True)
                K_fcb = np.einsum("prqs,rs->pq", eri_use, Fc_bar_va, optimize=True)
                Ci_use_bar += 2.0 * ((2.0 * J_fcb - K_fcb) @ Ci_use)
            c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Cv_d, Ca, Ca, Ca, g_atvu_bar)
            Cv_d_bar += c1b; Ca_bar += c2b + c3b + c4b

    # -----------------------------------------------------------------------
    # 8. V^{(0')}_{ia}
    # -----------------------------------------------------------------------
    if n_i > 0 and n_v > 0:
        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            Cv_dom, eps_v_dom = pair_domains[(I, I)]
            nv_d = Cv_dom.shape[1]
            if nv_d == 0:
                continue
            Cv_dom_bar, ev_dom_bar = _get_dom_bars((I, I))
            Ci_I = Ci_use[:, inact_I]
            F_core_iv = Ci_I.T @ F_core @ Cv_dom
            g_iatu = _transform_eri_4(eri_use, Ci_I, Cv_dom, Ca, Ca) if n_a > 0 else np.zeros((len(inact_I), nv_d, 0, 0))
            g_itau = _transform_eri_4(eri_use, Ci_I, Ca, Cv_dom, Ca) if n_a > 0 else np.zeros((len(inact_I), 0, nv_d, 0))
            F_core_iv_bar = np.zeros_like(F_core_iv)
            g_iatu_bar = np.zeros_like(g_iatu)
            g_itau_bar = np.zeros_like(g_itau)

            for ii, i_orb in enumerate(inact_I):
                for a in range(nv_d):
                    fc = float(F_core_iv[ii, a])
                    J_tu = g_iatu[ii, a] if n_a > 0 else np.zeros((0, 0))
                    K_tu = g_itau[ii, :, a, :] if n_a > 0 else np.zeros((0, 0))

                    phi_aa = fc * ci0.copy()
                    phi_bb = fc * ci0.copy()
                    phi_ab = np.zeros((eng.sector_size(na0 - 1), eng.sector_size(nb0 + 1)), dtype=float)
                    phi_ba = np.zeros((eng.sector_size(na0 + 1), eng.sector_size(nb0 - 1)), dtype=float)
                    if n_a > 0:
                        links_a = eng._get_epq_links(na0)
                        links_b = eng._get_epq_links(nb0)
                        M_aa = J_tu - K_tu
                        for t in range(n_a):
                            for u in range(n_a):
                                pq = t * n_a + u
                                c_same = float(M_aa[t, u])
                                c_opp = float(J_tu[t, u])
                                sa, da, sgna = links_a[pq]
                                sb, db, sgnb = links_b[pq]
                                if abs(c_same) > 1.0e-15:
                                    if sa.size:
                                        phi_aa[da, :] += (c_same * sgna)[:, None] * ci0[sa, :]
                                    if sb.size:
                                        phi_bb[:, db] += ci0[:, sb] * (c_same * sgnb)[None, :]
                                if abs(c_opp) > 1.0e-15:
                                    if sb.size:
                                        phi_aa[:, db] += ci0[:, sb] * (c_opp * sgnb)[None, :]
                                    if sa.size:
                                        phi_bb[da, :] += (c_opp * sgna)[:, None] * ci0[sa, :]
                                c_ex = float(-K_tu[t, u])
                                if abs(c_ex) > 1.0e-15:
                                    if phi_ab.size:
                                        phi_ab += c_ex * eng.apply_cre_beta(h_a[u], na0 - 1, nb0, t)
                                    if phi_ba.size:
                                        phi_ba += c_ex * eng.apply_cre_alpha(h_b[u], na0, nb0 - 1, t)
                    nt = float(np.sum(phi_aa * phi_aa) + np.sum(phi_bb * phi_bb) + np.sum(phi_ab * phi_ab) + np.sum(phi_ba * phi_ba))
                    if nt > 1.0e-16:
                        if large_cas_fast:
                            kt = 0.0; Haa = Hbb = Hab = Hba = None
                        else:
                            Haa = eng.apply_h_act(phi_aa, na0, nb0)
                            Hbb = eng.apply_h_act(phi_bb, na0, nb0)
                            Hab = eng.apply_h_act(phi_ab, na0 - 1, nb0 + 1) if phi_ab.size else phi_ab
                            Hba = eng.apply_h_act(phi_ba, na0 + 1, nb0 - 1) if phi_ba.size else phi_ba
                            kt = float(
                                np.sum(phi_aa * Haa) + np.sum(phi_bb * Hbb)
                                + (np.sum(phi_ab * Hab) if phi_ab.size else 0.0)
                                + (np.sum(phi_ba * Hba) if phi_ba.size else 0.0)
                            ) - e_act * nt
                        d_orb = float(eps_v_dom[a] - eps_i[i_orb])
                        ec, nb, kb, db, d_eff, amp = _sc_energy_and_adjoints(nt, kt, d_orb, shift, 1.0)
                        if d_eff > 1.0e-12:
                            min_denom = min(min_denom, d_eff); max_amp = max(max_amp, amp)
                            e_pt2_total += ec
                            pair_energies[_pair_key(pair_labels_list, I, I)] += ec
                            ev_dom_bar[a] += db; eps_i_bar[i_orb] -= db
                            if not large_cas_fast:
                                e_act_bar -= kb * nt
                                _accumulate_h_act_vjp(eng, phi_aa, phi_aa, na0, nb0, kb, h_act_bar, eri_act_bar)
                                _accumulate_h_act_vjp(eng, phi_bb, phi_bb, na0, nb0, kb, h_act_bar, eri_act_bar)
                                if phi_ab.size:
                                    _accumulate_h_act_vjp(eng, phi_ab, phi_ab, na0 - 1, nb0 + 1, kb, h_act_bar, eri_act_bar)
                                if phi_ba.size:
                                    _accumulate_h_act_vjp(eng, phi_ba, phi_ba, na0 + 1, nb0 - 1, kb, h_act_bar, eri_act_bar)
                                paa_b = 2.0 * (nb * phi_aa + kb * (Haa - e_act * phi_aa))
                                pbb_b = 2.0 * (nb * phi_bb + kb * (Hbb - e_act * phi_bb))
                                pab_b = 2.0 * (nb * phi_ab + kb * (Hab - e_act * phi_ab)) if phi_ab.size else phi_ab
                                pba_b = 2.0 * (nb * phi_ba + kb * (Hba - e_act * phi_ba)) if phi_ba.size else phi_ba
                            else:
                                paa_b = 2.0 * nb * phi_aa
                                pbb_b = 2.0 * nb * phi_bb
                                pab_b = 2.0 * nb * phi_ab
                                pba_b = 2.0 * nb * phi_ba
                            F_core_iv_bar[ii, a] += float(np.sum(paa_b * ci0) + np.sum(pbb_b * ci0))
                            c0_bar += fc * (paa_b + pbb_b)
                            if n_a > 0:
                                links_a = eng._get_epq_links(na0)
                                links_b = eng._get_epq_links(nb0)
                                M_aa = J_tu - K_tu
                                for t in range(n_a):
                                    for u in range(n_a):
                                        pq = t * n_a + u
                                        sa, da, sgna = links_a[pq]
                                        sb, db_l, sgnb = links_b[pq]
                                        # <paa_b| E^a_tu |ci0> and <pbb_b| E^b_tu |ci0>
                                        ov_aa_a = float(np.sum(paa_b[da, :] * (sgna[:, None] * ci0[sa, :]))) if sa.size else 0.0
                                        ov_bb_b = float(np.sum(pbb_b[:, db_l] * (ci0[:, sb] * sgnb[None, :]))) if sb.size else 0.0
                                        ov_aa_b = float(np.sum(paa_b[:, db_l] * (ci0[:, sb] * sgnb[None, :]))) if sb.size else 0.0
                                        ov_bb_a = float(np.sum(pbb_b[da, :] * (sgna[:, None] * ci0[sa, :]))) if sa.size else 0.0
                                        m_same_bar = ov_aa_a + ov_bb_b
                                        m_opp_bar = ov_aa_b + ov_bb_a
                                        g_iatu_bar[ii, a, t, u] += m_same_bar + m_opp_bar
                                        g_itau_bar[ii, t, a, u] -= m_same_bar
                                        # c0_bar through E^a_tu, E^b_tu
                                        c_same = float(M_aa[t, u])
                                        c_opp = float(J_tu[t, u])
                                        if abs(c_same) > 1.0e-15:
                                            if sa.size:
                                                c0_bar[sa, :] += (c_same * sgna)[:, None] * paa_b[da, :]
                                            if sb.size:
                                                c0_bar[:, sb] += pbb_b[:, db_l] * (c_same * sgnb)[None, :]
                                        if abs(c_opp) > 1.0e-15:
                                            if sb.size:
                                                c0_bar[:, sb] += paa_b[:, db_l] * (c_opp * sgnb)[None, :]
                                            if sa.size:
                                                c0_bar[sa, :] += (c_opp * sgna)[:, None] * pbb_b[da, :]
                                        # Spin-flip terms
                                        c_ex = float(-K_tu[t, u])
                                        if phi_ab.size:
                                            v_ab = eng.apply_cre_beta(h_a[u], na0 - 1, nb0, t)
                                            g_itau_bar[ii, t, a, u] -= float(np.sum(pab_b * v_ab))
                                            if abs(c_ex) > 1.0e-15:
                                                ha_b = _apply_cre_beta_T(eng, c_ex * pab_b, na0 - 1, nb0, t)
                                                c0_bar += _apply_ann_alpha_T(eng, ha_b, na0, nb0, u)
                                        if phi_ba.size:
                                            v_ba = eng.apply_cre_alpha(h_b[u], na0, nb0 - 1, t)
                                            g_itau_bar[ii, t, a, u] -= float(np.sum(pba_b * v_ba))
                                            if abs(c_ex) > 1.0e-15:
                                                hb_b = _apply_cre_alpha_T(eng, c_ex * pba_b, na0, nb0 - 1, t)
                                                c0_bar += _apply_ann_beta_T(eng, hb_b, na0, nb0, u)
            Ci_use_bar[:, inact_I] += F_core @ Cv_dom @ F_core_iv_bar.T
            Cv_dom_bar += F_core @ Ci_I @ F_core_iv_bar
            Fc_bar_iv = Ci_I @ F_core_iv_bar @ Cv_dom.T
            Fc_bar_iv = 0.5 * (Fc_bar_iv + Fc_bar_iv.T)
            J_fcb = np.einsum("pqrs,rs->pq", eri_use, Fc_bar_iv, optimize=True)
            K_fcb = np.einsum("prqs,rs->pq", eri_use, Fc_bar_iv, optimize=True)
            Ci_use_bar += 2.0 * ((2.0 * J_fcb - K_fcb) @ Ci_use)
            if n_a > 0:
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Cv_dom, Ca, Ca, g_iatu_bar)
                Ci_use_bar[:, inact_I] += c1b; Cv_dom_bar += c2b; Ca_bar += c3b + c4b
                c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ci_I, Ca, Cv_dom, Ca, g_itau_bar)
                Ci_use_bar[:, inact_I] += c1b; Ca_bar += c2b + c4b; Cv_dom_bar += c3b

    # -----------------------------------------------------------------------
    # Backprop S/K active tensors -> (h_act_bar, eri_act_bar, c0_bar, e_act_bar)
    # -----------------------------------------------------------------------
    if n_a > 0:
        # 2-hole & 2-particle tensors
        if not large_cas_fast:
            # S_m2_ss, K_m2_ss
            for t, u in pairs_lt:
                for v, w in pairs_lt:
                    sb = float(S_m2_ss_bar[t, u, v, w])
                    kb = float(K_m2_ss_bar[t, u, v, w])
                    if abs(sb) < 1.0e-18 and abs(kb) < 1.0e-18:
                        continue
                    e_act_bar -= kb * S_m2_ss[t, u, v, w]
                    if abs(kb) > 1.0e-18:
                        _accumulate_h_act_vjp(eng, h2_aa[t][u], h2_aa[v][w], na0 - 2, nb0, kb, h_act_bar, eri_act_bar)
                        _accumulate_h_act_vjp(eng, h2_bb[t][u], h2_bb[v][w], na0, nb0 - 2, kb, h_act_bar, eri_act_bar)
                    # c0_bar via h2_aa[t][u] and h2_aa[v][w]
                    w_aa_tu = sb * h2_aa[v][w] + kb * (Hh2_aa[v][w] - e_act * h2_aa[v][w])
                    w_aa_vw = sb * h2_aa[t][u] + kb * (Hh2_aa[t][u] - e_act * h2_aa[t][u])
                    w_bb_tu = sb * h2_bb[v][w] + kb * (Hh2_bb[v][w] - e_act * h2_bb[v][w])
                    w_bb_vw = sb * h2_bb[t][u] + kb * (Hh2_bb[t][u] - e_act * h2_bb[t][u])
                    c0_bar += _apply_ann_alpha_T(eng, _apply_ann_alpha_T(eng, w_aa_tu, na0 - 1, nb0, u), na0, nb0, t)
                    c0_bar += _apply_ann_alpha_T(eng, _apply_ann_alpha_T(eng, w_aa_vw, na0 - 1, nb0, w), na0, nb0, v)
                    c0_bar += _apply_ann_beta_T(eng, _apply_ann_beta_T(eng, w_bb_tu, na0, nb0 - 1, u), na0, nb0, t)
                    c0_bar += _apply_ann_beta_T(eng, _apply_ann_beta_T(eng, w_bb_vw, na0, nb0 - 1, w), na0, nb0, v)
            # S_m2_os, K_m2_os
            for t in range(n_a):
                for u in range(n_a):
                    for v in range(n_a):
                        for w in range(n_a):
                            sb = float(S_m2_os_bar[t, u, v, w])
                            kb = float(K_m2_os_bar[t, u, v, w])
                            if abs(sb) < 1.0e-18 and abs(kb) < 1.0e-18:
                                continue
                            e_act_bar -= kb * S_m2_os[t, u, v, w]
                            if abs(kb) > 1.0e-18:
                                _accumulate_h_act_vjp(eng, h2_ab[t][u], h2_ab[v][w], na0 - 1, nb0 - 1, kb, h_act_bar, eri_act_bar)
                            w_tu = sb * h2_ab[v][w] + kb * (Hh2_ab[v][w] - e_act * h2_ab[v][w])
                            w_vw = sb * h2_ab[t][u] + kb * (Hh2_ab[t][u] - e_act * h2_ab[t][u])
                            c0_bar += _apply_ann_alpha_T(eng, _apply_ann_beta_T(eng, w_tu, na0 - 1, nb0, u), na0, nb0, t)
                            c0_bar += _apply_ann_alpha_T(eng, _apply_ann_beta_T(eng, w_vw, na0 - 1, nb0, w), na0, nb0, v)
            # S_p2_ss, K_p2_ss
            for t, u in pairs_lt:
                for v, w in pairs_lt:
                    sb = float(S_p2_ss_bar[t, u, v, w])
                    kb = float(K_p2_ss_bar[t, u, v, w])
                    if abs(sb) < 1.0e-18 and abs(kb) < 1.0e-18:
                        continue
                    e_act_bar -= kb * S_p2_ss[t, u, v, w]
                    if abs(kb) > 1.0e-18:
                        _accumulate_h_act_vjp(eng, p2_aa[t][u], p2_aa[v][w], na0 + 2, nb0, kb, h_act_bar, eri_act_bar)
                        _accumulate_h_act_vjp(eng, p2_bb[t][u], p2_bb[v][w], na0, nb0 + 2, kb, h_act_bar, eri_act_bar)
                    w_aa_tu = sb * p2_aa[v][w] + kb * (Hp2_aa[v][w] - e_act * p2_aa[v][w])
                    w_aa_vw = sb * p2_aa[t][u] + kb * (Hp2_aa[t][u] - e_act * p2_aa[t][u])
                    w_bb_tu = sb * p2_bb[v][w] + kb * (Hp2_bb[v][w] - e_act * p2_bb[v][w])
                    w_bb_vw = sb * p2_bb[t][u] + kb * (Hp2_bb[t][u] - e_act * p2_bb[t][u])
                    c0_bar += _apply_cre_alpha_T(eng, _apply_cre_alpha_T(eng, w_aa_tu, na0 + 1, nb0, u), na0, nb0, t)
                    c0_bar += _apply_cre_alpha_T(eng, _apply_cre_alpha_T(eng, w_aa_vw, na0 + 1, nb0, w), na0, nb0, v)
                    c0_bar += _apply_cre_beta_T(eng, _apply_cre_beta_T(eng, w_bb_tu, na0, nb0 + 1, u), na0, nb0, t)
                    c0_bar += _apply_cre_beta_T(eng, _apply_cre_beta_T(eng, w_bb_vw, na0, nb0 + 1, w), na0, nb0, v)
            # S_p2_os, K_p2_os
            for t in range(n_a):
                for u in range(n_a):
                    for v in range(n_a):
                        for w in range(n_a):
                            sb = float(S_p2_os_bar[t, u, v, w])
                            kb = float(K_p2_os_bar[t, u, v, w])
                            if abs(sb) < 1.0e-18 and abs(kb) < 1.0e-18:
                                continue
                            e_act_bar -= kb * S_p2_os[t, u, v, w]
                            if abs(kb) > 1.0e-18:
                                _accumulate_h_act_vjp(eng, p2_ab[t][u], p2_ab[v][w], na0 + 1, nb0 + 1, kb, h_act_bar, eri_act_bar)
                            w_tu = sb * p2_ab[v][w] + kb * (Hp2_ab[v][w] - e_act * p2_ab[v][w])
                            w_vw = sb * p2_ab[t][u] + kb * (Hp2_ab[t][u] - e_act * p2_ab[t][u])
                            c0_bar += _apply_cre_alpha_T(eng, _apply_cre_beta_T(eng, w_tu, na0 + 1, nb0, u), na0, nb0, t)
                            c0_bar += _apply_cre_alpha_T(eng, _apply_cre_beta_T(eng, w_vw, na0 + 1, nb0, w), na0, nb0, v)
        else:
            # Fast Koopmans VJP: K_m2/K_p2 depend on S_m2/S_p2 and de_m1_orb/de_p1_orb
            de_m1_bar = np.zeros(n_a, dtype=float)
            de_p1_bar = np.zeros(n_a, dtype=float)
            for t, u in pairs_lt:
                for v, w in pairs_lt:
                    kb = float(K_m2_ss_bar[t, u, v, w])
                    if abs(kb) > 1.0e-18:
                        sh = 0.5 * (de_m1_orb[t] + de_m1_orb[u] + de_m1_orb[v] + de_m1_orb[w])
                        S_m2_ss_bar[t, u, v, w] += kb * sh
                        f = 0.5 * kb * S_m2_ss[t, u, v, w]
                        de_m1_bar[t] += f; de_m1_bar[u] += f; de_m1_bar[v] += f; de_m1_bar[w] += f
                    kbp = float(K_p2_ss_bar[t, u, v, w])
                    if abs(kbp) > 1.0e-18:
                        sh = 0.5 * (de_p1_orb[t] + de_p1_orb[u] + de_p1_orb[v] + de_p1_orb[w])
                        S_p2_ss_bar[t, u, v, w] += kbp * sh
                        f = 0.5 * kbp * S_p2_ss[t, u, v, w]
                        de_p1_bar[t] += f; de_p1_bar[u] += f; de_p1_bar[v] += f; de_p1_bar[w] += f
            for t in range(n_a):
                for u in range(n_a):
                    for v in range(n_a):
                        for w in range(n_a):
                            kb = float(K_m2_os_bar[t, u, v, w])
                            if abs(kb) > 1.0e-18:
                                sh = 0.5 * (de_m1_orb[t] + de_m1_orb[u] + de_m1_orb[v] + de_m1_orb[w])
                                S_m2_os_bar[t, u, v, w] += kb * sh
                                f = 0.5 * kb * S_m2_os[t, u, v, w]
                                de_m1_bar[t] += f; de_m1_bar[u] += f; de_m1_bar[v] += f; de_m1_bar[w] += f
                            kbp = float(K_p2_os_bar[t, u, v, w])
                            if abs(kbp) > 1.0e-18:
                                sh = 0.5 * (de_p1_orb[t] + de_p1_orb[u] + de_p1_orb[v] + de_p1_orb[w])
                                S_p2_os_bar[t, u, v, w] += kbp * sh
                                f = 0.5 * kbp * S_p2_os[t, u, v, w]
                                de_p1_bar[t] += f; de_p1_bar[u] += f; de_p1_bar[v] += f; de_p1_bar[w] += f
            for t in range(n_a):
                if S_m1[t, t] > 1.0e-12:
                    K_m1_bar[t, t] += de_m1_bar[t] / S_m1[t, t]
                    S_m1_bar[t, t] -= de_m1_bar[t] * K_m1[t, t] / (S_m1[t, t] ** 2)
                if S_p1[t, t] > 1.0e-12:
                    K_p1_bar[t, t] += de_p1_bar[t] / S_p1[t, t]
                    S_p1_bar[t, t] -= de_p1_bar[t] * K_p1[t, t] / (S_p1[t, t] ** 2)
            # S_m2/S_p2 c0_bar
            for t, u in pairs_lt:
                for v, w in pairs_lt:
                    sb = float(S_m2_ss_bar[t, u, v, w])
                    if abs(sb) > 1.0e-18:
                        c0_bar += _apply_ann_alpha_T(eng, _apply_ann_alpha_T(eng, sb * h2_aa[v][w], na0 - 1, nb0, u), na0, nb0, t)
                        c0_bar += _apply_ann_alpha_T(eng, _apply_ann_alpha_T(eng, sb * h2_aa[t][u], na0 - 1, nb0, w), na0, nb0, v)
                        c0_bar += _apply_ann_beta_T(eng, _apply_ann_beta_T(eng, sb * h2_bb[v][w], na0, nb0 - 1, u), na0, nb0, t)
                        c0_bar += _apply_ann_beta_T(eng, _apply_ann_beta_T(eng, sb * h2_bb[t][u], na0, nb0 - 1, w), na0, nb0, v)
                    sbp = float(S_p2_ss_bar[t, u, v, w])
                    if abs(sbp) > 1.0e-18:
                        c0_bar += _apply_cre_alpha_T(eng, _apply_cre_alpha_T(eng, sbp * p2_aa[v][w], na0 + 1, nb0, u), na0, nb0, t)
                        c0_bar += _apply_cre_alpha_T(eng, _apply_cre_alpha_T(eng, sbp * p2_aa[t][u], na0 + 1, nb0, w), na0, nb0, v)
                        c0_bar += _apply_cre_beta_T(eng, _apply_cre_beta_T(eng, sbp * p2_bb[v][w], na0, nb0 + 1, u), na0, nb0, t)
                        c0_bar += _apply_cre_beta_T(eng, _apply_cre_beta_T(eng, sbp * p2_bb[t][u], na0, nb0 + 1, w), na0, nb0, v)
            for t in range(n_a):
                for u in range(n_a):
                    for v in range(n_a):
                        for w in range(n_a):
                            sb = float(S_m2_os_bar[t, u, v, w])
                            if abs(sb) > 1.0e-18:
                                c0_bar += _apply_ann_alpha_T(eng, _apply_ann_beta_T(eng, sb * h2_ab[v][w], na0 - 1, nb0, u), na0, nb0, t)
                                c0_bar += _apply_ann_alpha_T(eng, _apply_ann_beta_T(eng, sb * h2_ab[t][u], na0 - 1, nb0, w), na0, nb0, v)
                            sbp = float(S_p2_os_bar[t, u, v, w])
                            if abs(sbp) > 1.0e-18:
                                c0_bar += _apply_cre_alpha_T(eng, _apply_cre_beta_T(eng, sbp * p2_ab[v][w], na0 + 1, nb0, u), na0, nb0, t)
                                c0_bar += _apply_cre_alpha_T(eng, _apply_cre_beta_T(eng, sbp * p2_ab[t][u], na0 + 1, nb0, w), na0, nb0, v)

        # S_m1, K_m1, S_p1, K_p1
        for t in range(n_a):
            for u in range(n_a):
                sb = float(S_m1_bar[t, u]); kb = float(K_m1_bar[t, u])
                if abs(sb) > 1.0e-18 or abs(kb) > 1.0e-18:
                    e_act_bar -= kb * S_m1[t, u]
                    if abs(kb) > 1.0e-18:
                        _accumulate_h_act_vjp(eng, h_a[t], h_a[u], na0 - 1, nb0, kb, h_act_bar, eri_act_bar)
                        _accumulate_h_act_vjp(eng, h_b[t], h_b[u], na0, nb0 - 1, kb, h_act_bar, eri_act_bar)
                    wa_t = sb * h_a[u] + kb * (Hh_a[u] - e_act * h_a[u])
                    wa_u = sb * h_a[t] + kb * (Hh_a[t] - e_act * h_a[t])
                    wb_t = sb * h_b[u] + kb * (Hh_b[u] - e_act * h_b[u])
                    wb_u = sb * h_b[t] + kb * (Hh_b[t] - e_act * h_b[t])
                    c0_bar += _apply_ann_alpha_T(eng, wa_t, na0, nb0, t) + _apply_ann_alpha_T(eng, wa_u, na0, nb0, u)
                    c0_bar += _apply_ann_beta_T(eng, wb_t, na0, nb0, t) + _apply_ann_beta_T(eng, wb_u, na0, nb0, u)

                sbp = float(S_p1_bar[t, u]); kbp = float(K_p1_bar[t, u])
                if abs(sbp) > 1.0e-18 or abs(kbp) > 1.0e-18:
                    e_act_bar -= kbp * S_p1[t, u]
                    if abs(kbp) > 1.0e-18:
                        _accumulate_h_act_vjp(eng, p_a[t], p_a[u], na0 + 1, nb0, kbp, h_act_bar, eri_act_bar)
                        _accumulate_h_act_vjp(eng, p_b[t], p_b[u], na0, nb0 + 1, kbp, h_act_bar, eri_act_bar)
                    wa_t = sbp * p_a[u] + kbp * (Hp_a[u] - e_act * p_a[u])
                    wa_u = sbp * p_a[t] + kbp * (Hp_a[t] - e_act * p_a[t])
                    wb_t = sbp * p_b[u] + kbp * (Hp_b[u] - e_act * p_b[u])
                    wb_u = sbp * p_b[t] + kbp * (Hp_b[t] - e_act * p_b[t])
                    c0_bar += _apply_cre_alpha_T(eng, wa_t, na0, nb0, t) + _apply_cre_alpha_T(eng, wa_u, na0, nb0, u)
                    c0_bar += _apply_cre_beta_T(eng, wb_t, na0, nb0, t) + _apply_cre_beta_T(eng, wb_u, na0, nb0, u)

    # -----------------------------------------------------------------------
    # Backprop PAO domains -> P_virt_bar, F_ao_bar -> C_occ -> Ci_use_bar, Ca_bar
    # -----------------------------------------------------------------------
    for cid, c_dom in cache_by_id.items():
        _canonical_pao_domain_vjp(S, F_ao, c_dom, Cv_bars[cid], ev_bars[cid], P_virt_bar, F_ao_bar)

    # P_virt = I - C_occ C_occ^T S -> C_occ_bar
    C_occ_bar = -(P_virt_bar @ S @ C_occ + S @ P_virt_bar.T @ C_occ)
    if n_i > 0:
        Ci_use_bar += C_occ_bar[:, :n_i]
    if n_a > 0:
        Ca_bar += C_occ_bar[:, n_i : n_i + n_a]

    # Backprop inactive semi-canonicalization: Ci_use[:, g] = Ci[:, g] @ Ug, Fg = Cg^T F_ao Cg
    Ci_bar = np.zeros_like(Ci)
    for g_idx, eg, Ug in inact_can_blocks:
        Cg = Ci[:, g_idx]
        Ug_bar = Cg.T @ Ci_use_bar[:, g_idx]
        Fg_bar = _eigh_vjp(eg, Ug, eps_i_bar[g_idx], Ug_bar)
        F_ao_bar += Cg @ Fg_bar @ Cg.T
        Ci_bar[:, g_idx] += Ci_use_bar[:, g_idx] @ Ug.T + 2.0 * (F_ao @ Cg @ Fg_bar)

    # Backprop F_ao_bar -> Dtot_ao_bar -> Ci_bar, Ca_bar, dm1_act_bar
    F_ao_bar = 0.5 * (F_ao_bar + F_ao_bar.T)
    Dtot_bar = np.einsum("pqrs,pq->rs", eri_use, F_ao_bar, optimize=True) - 0.5 * np.einsum("prqs,pq->rs", eri_use, F_ao_bar, optimize=True)
    Dtot_bar = 0.5 * (Dtot_bar + Dtot_bar.T)
    if n_i > 0:
        Ci_bar += 4.0 * (Dtot_bar @ Ci)
    if n_a > 0:
        Ca_bar += 2.0 * (Dtot_bar @ Ca @ dm1_act)
        dm1_act_bar = Ca.T @ Dtot_bar @ Ca
        dm1_act_bar = 0.5 * (dm1_act_bar + dm1_act_bar.T)
        # Backprop dm1_act_bar -> c0_bar: d(<c0| E_tu |c0>)/dc0 = 2 E_tu |c0>
        c0_bar += 2.0 * eng.apply_one_body(ci0, na0, nb0, dm1_act_bar)

    # Backprop e_act_bar -> h_act_bar, eri_act_bar
    if n_a > 0:
        h_act_bar += e_act_bar * dm1_act
        eri_act_bar += (0.5 * e_act_bar) * dm2_act
        # Solve active CI Z-vector: (H_act - e_act I) z_c = -Q_0 c0_bar
        # c0_bar^T dc_0 = +z_c^T (dH_act) c_0 (factor 1.0, not 2.0)
        z_c = _solve_ci_z_vector(eng, ci0, e_act, c0_bar)
        if float(np.linalg.norm(z_c)) > 1.0e-15:
            _accumulate_h_act_vjp(eng, z_c, ci0, na0, nb0, 1.0, h_act_bar, eri_act_bar)

        # Backprop h_act_bar = Ca^T F_core Ca, eri_act_bar -> Ca_bar, Ci_bar
        h_act_bar = 0.5 * (h_act_bar + h_act_bar.T)
        Ca_bar += 2.0 * (F_core @ Ca @ h_act_bar)
        Fc_bar_h = Ca @ h_act_bar @ Ca.T
        Fc_bar_h = 0.5 * (Fc_bar_h + Fc_bar_h.T)
        if n_i > 0:
            J_f = np.einsum("pqrs,rs->pq", eri_use, Fc_bar_h, optimize=True)
            K_f = np.einsum("prqs,rs->pq", eri_use, Fc_bar_h, optimize=True)
            Ci_bar += 2.0 * ((2.0 * J_f - K_f) @ Ci)
        c1b, c2b, c3b, c4b = _transform_eri_4_vjp(eri_use, Ca, Ca, Ca, Ca, eri_act_bar)
        Ca_bar += c1b + c2b + c3b + c4b

    # Exact zero-PySCF CAS gradient at (Ci, Ca)
    Ci_cas_bar, Ca_cas_bar = _cas_gradient_from_rdm12(h_eff, eri_use, Ci, Ca, dm1_act, dm2_act)

    # Backprop through Lowdin orthonormalization to (Xi, Xa)
    Xi_pt2_bar, Xa_pt2_bar = _lowdin_orth_vjp(Xi, Xa, S, Ci, Y, Ci_bar, Ca_bar)
    Xi_cas_bar, Xa_cas_bar = _lowdin_orth_vjp(Xi, Xa, S, Ci, Y, Ci_cas_bar, Ca_cas_bar)

    # Project onto horizontal tangent space Q_T_list
    B_list, _, _, _ = model.domain_bases()

    def _project_to_xi(Gi_m: np.ndarray, Ga_m: np.ndarray) -> np.ndarray:
        gi_it = iter(Gi_m.T)
        ga_it = iter(Ga_m.T)
        g_list = [next(gi_it) if r == "inactive" else next(ga_it) for r in model.roles]
        parts: List[np.ndarray] = []
        for p, (g_full, m_p, B_p, Q_T) in enumerate(zip(g_list, model.masks, B_list, ts.Q_T_list)):
            if Q_T.shape[1] > 0:
                gu_p = B_p.T @ g_full[m_p]
                parts.append(Q_T.T @ gu_p)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=float)

    g_vb_xi = _project_to_xi(Xi_cas_bar, Xa_cas_bar)
    g_pt2_xi = _project_to_xi(Xi_pt2_bar, Xa_pt2_bar)
    g_tot_xi = g_vb_xi + g_pt2_xi

    # Gauge-invariant spectral block-Fock CAS orbital Hessian in each horizontal tangent block:
    # H_p = V_p diag(2 * occ_w * max(evals_t - e_p, 0.05)) V_p^T is invariant under Q_T -> Q_T R.
    diag_hess_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
    orbs_cur = model.orbitals(x_norm)
    for p, (m_p, B_p, Q_T) in enumerate(zip(model.masks, B_list, ts.Q_T_list)):
        d_p = Q_T.shape[1]
        if d_p == 0:
            continue
        occ_w = 2.0 if model.roles[p] == "inactive" else 1.0
        v_p = orbs_cur[p]
        e_p = float(v_p @ F_ao @ v_p) / max(float(v_p @ S @ v_p), 1.0e-14)
        F_m = F_ao[np.ix_(m_p, m_p)]
        F_u = B_p.T @ F_m @ B_p
        F_t = Q_T.T @ F_u @ Q_T
        F_t = 0.5 * (F_t + F_t.T)
        evals_t, evecs_t = np.linalg.eigh(F_t)
        dh_eig = 2.0 * occ_w * np.maximum(evals_t - e_p, 0.05)
        diag_hess_blocks.append((dh_eig, evecs_t))

    return {
        "e_ref_ha": float(e_ref),
        "e_pt2_corr_ha": float(e_pt2_total),
        "e_tot_ha": float(e_ref + e_pt2_total),
        "min_denom_ha": float(min_denom if math.isfinite(min_denom) else 0.0),
        "max_amp": float(max_amp),
        "g_vb_xi": g_vb_xi,
        "g_pt2_xi": g_pt2_xi,
        "g_tot_xi": g_tot_xi,
        "g_xi": g_tot_xi,
        "tangent": ts,
        "diag_hess_blocks": diag_hess_blocks,
        "ci_vec": ci0,
        "D_tot_ao": Dtot_ao,
        "pair_energies_ha": pair_energies,
        "n_horiz_dirs": int(g_tot_xi.size),
        "wall_time_s": float(time.perf_counter() - t0),
    }


def optimize_pair_domain_pt2_orbitals(
    model: Any,
    x_opt: np.ndarray,
    *,
    e_vb_expected_ha: Optional[float] = None,
    pair_of_inact: Optional[Sequence[int]] = None,
    pair_of_act: Optional[Sequence[int]] = None,
    pair_labels: Optional[Sequence[str]] = None,
    group_atoms: Optional[Sequence[set]] = None,
    domain_tier: str = "tier_1",
    domain_mode: str = "fixed_path",
    integral_mode: str = "exact",
    tau_pair: float = DEFAULT_TAU_PAIR,
    tau_weak: float = DEFAULT_TAU_WEAK,
    tau_orth: float = DEFAULT_TAU_ORTH,
    level_shift: float = DEFAULT_LEVEL_SHIFT,
    embedded_slab: bool = False,
    large_cas_fast_koopmans: bool = False,
    trust_config: Optional[MaskedTrustRegionConfig] = None,
    x_anchor: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Execute Stage 3c Level (iii) iterative masked orbital feedback for pair-domain PT2.

    Enforces the §4.2 entry consistency assertion when ``e_vb_expected_ha`` is supplied,
    runs safeguarded Riemannian trust-region optimization via ``phatpsy.masked_trust_region``,
    and returns the converged ``PairDomainPT2Result`` plus full §6 interpretability drift metrics.
    """
    cfg = trust_config if trust_config is not None else MaskedTrustRegionConfig()
    anchor = np.asarray(x_opt if x_anchor is None else x_anchor, dtype=float).copy()

    # Track unrelaxed pair energies for §6 top-3 Jaccard drift metric
    state_init_holder: Dict[str, Any] = {}

    def _eval_fn(x_vec: np.ndarray, prev_state: Optional[Dict[str, Any]], need_grad: bool) -> Dict[str, Any]:
        ci_prev = prev_state.get("ci_vec") if prev_state is not None else None
        out = evaluate_pair_domain_pt2_and_grad(
            model, x_vec,
            pair_of_inact=pair_of_inact,
            pair_of_act=pair_of_act,
            pair_labels=pair_labels,
            group_atoms=group_atoms,
            domain_tier=domain_tier,
            domain_mode=domain_mode,
            integral_mode=integral_mode,
            tau_pair=tau_pair,
            tau_weak=tau_weak,
            tau_orth=tau_orth,
            level_shift=level_shift,
            embedded_slab=embedded_slab,
            large_cas_fast_koopmans=large_cas_fast_koopmans,
            ci_seed=ci_prev,
            need_grad=need_grad,
        )
        if prev_state is None and "init" not in state_init_holder:
            if e_vb_expected_ha is not None:
                diff_e = abs(float(out["e_ref_ha"]) - float(e_vb_expected_ha))
                if diff_e > 1.0e-10:
                    raise ValueError(
                        f"Stage 3c §4.2 entry assertion failed: |e_vb_0_ha - e_vb_expected_ha| = "
                        f"{diff_e:.3e} Ha > 1.0e-10 Ha (possible mask-truncation corruption)."
                    )
            state_init_holder["init"] = out
        if prev_state is not None:
            out["amp_diff"] = abs(float(out["max_amp"]) - float(prev_state.get("max_amp", 0.0)))
        else:
            out["amp_diff"] = 0.0
        return out

    tr_res: MaskedTrustRegionResult = run_masked_trust_region(
        model, x_opt, _eval_fn, config=cfg, x_anchor=anchor,
    )

    # Final exact PairDomainPT2Result at relaxed orbitals
    ts_fin = model.horizontal_tangent_space(tr_res.x_opt)
    Xi_f, Xa_f = model.spaces(model.orbitals(model.unpack_u(ts_fin.u_parts)))
    Ci_f, Ca_f, _ = _lowdin_orth_forward(Xi_f, Xa_f, np.asarray(model.ints.S, dtype=float))
    ints = model.ints
    n_at = int(np.max(ints.atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    for ao_i, a_i in enumerate(ints.atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)

    final_pt2 = evaluate_pair_domain_pt2(
        ints.S, ints.h, ints.eri, float(ints.vnn),
        Ci_f, Ca_f, tuple(model.nelec_act),
        atom_of=ints.atom_of, coords=coords,
        pair_of_inact=pair_of_inact, pair_of_act=pair_of_act,
        pair_labels=pair_labels, group_atoms=group_atoms,
        domain_tier=domain_tier, domain_mode=domain_mode,
        integral_mode=integral_mode, tau_pair=tau_pair,
        tau_weak=tau_weak, tau_orth=tau_orth, level_shift=level_shift,
        embedded_slab=embedded_slab,
        large_cas_fast_koopmans=large_cas_fast_koopmans,
        ci_seed=tr_res.final_state.get("ci_vec"),
    )

    # §6 dominant pair-label top-3 Jaccard overlap
    pe_0 = state_init_holder["init"].get("pair_energies_ha", {})
    pe_f = final_pt2.pair_energies_ha
    top3_0 = {k for k, _ in sorted(pe_0.items(), key=lambda kv: -abs(kv[1]))[:3]}
    top3_f = {k for k, _ in sorted(pe_f.items(), key=lambda kv: -abs(kv[1]))[:3]}
    union_3 = top3_0 | top3_f
    top3_jaccard = float(len(top3_0 & top3_f) / len(union_3)) if union_3 else 1.0

    init_s = state_init_holder["init"]
    g_vb_0 = float(np.linalg.norm(init_s["g_vb_xi"])) if init_s["g_vb_xi"].size else 0.0
    g_pt2_0 = float(np.linalg.norm(init_s["g_pt2_xi"])) if init_s["g_pt2_xi"].size else 0.0
    stat_ratio_0 = float(g_pt2_0 / max(g_vb_0, 1.0e-12))

    return {
        "pt2_result": final_pt2,
        "x_opt": tr_res.x_opt,
        "Ci_opt": Ci_f,
        "Ca_opt": Ca_f,
        "trust_result": tr_res,
        "config": cfg.to_dict(),
        "e_tot_0_ha": float(tr_res.e_tot_0_ha),
        "e_tot_ha": float(final_pt2.e_tot_ha),
        "e_ref_0_ha": float(tr_res.e_ref_0_ha),
        "e_ref_ha": float(final_pt2.e_ref_ha),
        "delta_e_feedback_ha": float(final_pt2.e_tot_ha - tr_res.e_tot_0_ha),
        "delta_e_feedback_mha": float((final_pt2.e_tot_ha - tr_res.e_tot_0_ha) * HA_TO_MHA),
        "delta_e_ref_ha": float(final_pt2.e_ref_ha - tr_res.e_ref_0_ha),
        "delta_e_ref_mha": float((final_pt2.e_ref_ha - tr_res.e_ref_0_ha) * HA_TO_MHA),
        "n_horiz_dirs": int(init_s["n_horiz_dirs"]),
        "grad_vb_0_norm_l2": g_vb_0,
        "grad_pt2_0_norm_l2": g_pt2_0,
        "stationarity_ratio_0": stat_ratio_0,
        "converged": bool(tr_res.converged),
        "stop_reason": str(tr_res.stop_reason),
        "n_iter": int(tr_res.n_iter),
        "n_evals": int(tr_res.n_evals),
        "grad_norm_l2": float(tr_res.grad_norm_l2),
        "grad_norm_inf": float(tr_res.grad_norm_inf),
        "drift_metrics": {
            "max_orb_rotation_rad": float(tr_res.max_orb_rotation_rad),
            "rms_orb_rotation_rad": float(tr_res.rms_orb_rotation_rad),
            "max_pop_drift_e": float(tr_res.max_pop_drift_e),
            "mask_leakage": float(tr_res.mask_leakage),
            "top3_pair_jaccard": top3_jaccard,
        },
        "pair_energies_before_mha": {k: float(v * HA_TO_MHA) for k, v in pe_0.items()},
        "pair_energies_after_mha": {k: float(v * HA_TO_MHA) for k, v in pe_f.items()},
        "history": tr_res.history,
        "wall_time_s": float(tr_res.wall_time_s),
    }
