"""Exact Coupled State-Averaged CP-MCSCF (SA-CPMCSCF) Z-Vector Engine.

Implements the coupled orbital + multi-root CI response equations for
fixed-weight state-averaged :class:`phatpsy.localized_vb.MaskedVB` wavefunctions
(both spin-symmetric and Level S1 spin-split Hamiltonians), yielding exact
Lagrange multipliers ``(z_xi, z_ci_ext, z_theta_pairs)`` for:

  - State-specific analytical nuclear gradients ``dE_I / dR`` (``mode="state_specific"``),
  - Interstate derivative coupling vectors ``h_IJ^R`` (``mode="nacme"``, ETF / CI-only
    Hellmann-Feynman convention matching ``pyscf.nac.sacasscf(..., mult_ediff=True, use_etfs=True)``),
  - State-averaged gradients ``dE_SA / dR`` (``mode="sa_average"``, zero response).

All linear solves operate directly in the metric-weighted horizontal tangent space
``T(u)`` (no penalty terms, no redundant gauge modes) and the orthogonal complement
``Q_ext`` of ``span(c_0, ..., c_{N-1})``, with preconditioned MINRES and residual-checked
GMRES / direct least-squares fallbacks for guaranteed cross-BLAS reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, minres

from phatpsy.localized_vb import (
    _get_fortran_fci_engine,
    _ints_active_eri_and_t3,
    _ints_jk_from_density,
    _spin_split_h,
)


@dataclass
class SACPMCSCFResult:
    """Solution of the coupled SA-CPMCSCF Z-vector linear system."""

    mode: str
    target_root: Optional[int]
    pair_roots: Optional[Tuple[int, int]]
    z_xi: np.ndarray
    delta_Xi: np.ndarray
    delta_Xa: np.ndarray
    z_ci_ext: List[np.ndarray]
    z_theta_pairs: Dict[Tuple[int, int], float]
    dm1_eff: np.ndarray
    dm1a_eff: np.ndarray
    dm1b_eff: np.ndarray
    dm2_eff: np.ndarray
    dm1_sa: np.ndarray
    dm1a_sa: np.ndarray
    dm1b_sa: np.ndarray
    dm2_sa: np.ndarray
    include_core: bool
    converged: bool
    residual_norm: float
    rhs_norm: float
    n_iter: int
    solver_used: str


@dataclass
class SACPMCSCFCache:
    """Reusable precomputed quantities for SA-CPMCSCF solves at a converged SA point."""

    model: Any
    ints: Any
    S: np.ndarray
    h_a: np.ndarray
    h_b: np.ndarray
    h_avg: np.ndarray
    is_spin_split: bool
    nao: int
    nact: int
    n_inact: int
    nelec_act: Tuple[int, int]
    n_roots: int
    weights: np.ndarray
    root_energies: np.ndarray
    civecs: List[np.ndarray]
    civec_shapes: List[Tuple[int, ...]]
    n_det: int
    unequal_pairs: List[Tuple[int, int]]
    # Tangent space
    ts: Any
    B_list: List[np.ndarray]
    F_list: List[np.ndarray]
    n_orb: int
    # Orbital & Lowdin quantities
    Xi: np.ndarray
    Xa: np.ndarray
    Dc: np.ndarray
    Ni: np.ndarray
    Y: np.ndarray
    M_ov: np.ndarray
    w_m: np.ndarray
    V_m: np.ndarray
    T_m: np.ndarray
    denom_loewner: np.ndarray
    sqrt_sum_loewner: np.ndarray
    Ca: np.ndarray
    Fc_a: np.ndarray
    Fc_b: np.ndarray
    Fc_avg: np.ndarray
    # Active integrals
    h1a: np.ndarray
    h1b: np.ndarray
    eri4: np.ndarray
    T3: np.ndarray
    J_rt: np.ndarray
    K_rt: np.ndarray
    # SA and per-root RDMs
    dm1a_roots: List[np.ndarray]
    dm1b_roots: List[np.ndarray]
    dm1_roots: List[np.ndarray]
    dm2_roots: List[np.ndarray]
    dm1a_sa: np.ndarray
    dm1b_sa: np.ndarray
    dm1_sa: np.ndarray
    dm2_sa: np.ndarray
    # Cached SA orbital intermediates for H_oo
    Pa_sa: np.ndarray
    Q_sa: np.ndarray
    G_Ca_sa: np.ndarray
    B_sym_sa: np.ndarray
    W_M_sa: np.ndarray
    G_Y_sa: np.ndarray
    A_sa: np.ndarray
    # JK and CI apply helpers
    jk_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
    apply_h_act: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    hdiag: np.ndarray


def _sym(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _symmetrize_rdm2_8fold(g2: np.ndarray) -> np.ndarray:
    """Apply full 8-fold Chemist-index ERI symmetry projection to an active 2-RDM tensor."""
    g = 0.5 * (g2 + g2.transpose(2, 3, 0, 1))
    g = 0.5 * (g + g.transpose(1, 0, 2, 3))
    g = 0.5 * (g + g.transpose(0, 1, 3, 2))
    return g


def _build_active_jrt_krt(ints: Any, Ca: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``J_rt[r, t, mu, nu] = (mu nu | r t)`` and ``K_rt[r, t, mu, lam] = (mu r | lam t)``.

    Uses exact in-memory ``ints.eri`` when available, falling back to ``ao2mo`` /
    density-matrix ``J/K`` evaluation for ``eri_store`` and ``pyscf_ctx`` backends.
    """
    nao, nact = Ca.shape
    if nact == 0:
        z = np.zeros((0, 0, nao, nao), dtype=float)
        return z, z

    eri = getattr(ints, "eri", None)
    if eri is not None:
        J_rt = np.einsum("mnls,lr,st->rtmn", eri, Ca, Ca, optimize=True)
        K_rt = np.einsum("mnls,nr,st->rtml", eri, Ca, Ca, optimize=True)
        return J_rt, K_rt

    from pyscf import ao2mo, scf

    eri_s8 = getattr(ints, "_eri_s8", None)
    if eri_s8 is None and getattr(ints, "eri_store", None) is not None:
        eri_s8 = ints.eri_store.to_s8()

    if eri_s8 is not None:
        eye_n = np.eye(nao, dtype=float)
        J_raw = ao2mo.incore.general(eri_s8, (eye_n, eye_n, Ca, Ca), compact=False)
        J_rt = J_raw.reshape(nao, nao, nact, nact).transpose(2, 3, 0, 1).copy()
        K_raw = ao2mo.incore.general(eri_s8, (eye_n, Ca, eye_n, Ca), compact=False)
        K_rt = K_raw.reshape(nao, nact, nao, nact).transpose(1, 3, 0, 2).copy()
        return J_rt, K_rt

    pyscf_ctx = getattr(ints, "pyscf_ctx", None)
    if pyscf_ctx is not None:
        ao_map = pyscf_ctx.ao_map
        J_raw = ao2mo.general(pyscf_ctx.mol, (ao_map, ao_map, ao_map @ Ca, ao_map @ Ca), compact=False)
        J_rt = J_raw.reshape(nao, nao, nact, nact).transpose(2, 3, 0, 1).copy()
        K_raw = ao2mo.general(pyscf_ctx.mol, (ao_map, ao_map @ Ca, ao_map, ao_map @ Ca), compact=False)
        K_rt = K_raw.reshape(nao, nact, nao, nact).transpose(1, 3, 0, 2).copy()
        return J_rt, K_rt

    # Generic fallback via JK operator on density matrices c_r c_t^T
    J_rt = np.empty((nact, nact, nao, nao), dtype=float)
    K_rt = np.empty((nact, nact, nao, nao), dtype=float)
    for r in range(nact):
        cr = Ca[:, r]
        for t in range(r, nact):
            ct = Ca[:, t]
            D_sym = 0.5 * (np.outer(cr, ct) + np.outer(ct, cr))
            J_s, _ = _ints_jk_from_density(ints, D_sym)
            J_rt[r, t] = J_s
            J_rt[t, r] = J_s
            if r == t:
                _, K_s = _ints_jk_from_density(ints, D_sym)
                K_rt[r, r] = K_s
            else:
                # K_rt[r, t, m, l] = (m r | l t); symmetrize via D_anti when eri_store absent
                raise ValueError(
                    "Non-symmetric K_rt requires ints.eri, ints.eri_store, or ints.pyscf_ctx "
                    f"(got {type(ints).__name__})."
                )
    return J_rt, K_rt


def _make_jk_fn(ints: Any) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()

        def _jk_dense(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            gs = _sym(g)
            flat = gs.ravel()
            return _sym((Jm @ flat).reshape(gs.shape)), _sym((Km @ flat).reshape(gs.shape))

        return _jk_dense

    def _jk_stream(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gs = _sym(g)
        J_g, K_g = _ints_jk_from_density(ints, gs)
        return _sym(J_g), _sym(K_g)

    return _jk_stream


def _trans_rdm12_sym_pair(
    v: np.ndarray,
    c: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    *,
    is_spin_split: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetrized transition RDMs yielding ``2 <v|dH|c>`` upon contraction.

    For any symmetric ``dh1a, dh1b`` and 8-fold symmetric ``deri4``:
        ``sum(dh1a * t1a_s) + sum(dh1b * t1b_s) + 0.5 * sum(deri4 * t2_s) == 2 * <v|dH|c>``.
    """
    from pyscf import fci

    if is_spin_split:
        (t1a, t1b), (t2aa, t2ab, t2ba, t2bb) = fci.direct_uhf.trans_rdm12s(v, c, nact, nelec_act)
        t1a_s = t1a + t1a.T
        t1b_s = t1b + t1b.T
        t2_s = _symmetrize_rdm2_8fold(t2aa + t2ab + t2ba + t2bb) * 2.0
        return t1a_s, t1b_s, t2_s

    t1, t2 = fci.direct_spin1.trans_rdm12(v, c, nact, nelec_act)
    t1_s = t1 + t1.T
    t1a_s = 0.5 * t1_s
    t1b_s = 0.5 * t1_s
    t2_s = _symmetrize_rdm2_8fold(t2) * 2.0
    return t1a_s, t1b_s, t2_s


def _make_apply_h_act(
    nact: int,
    nelec_act: Tuple[int, int],
    n_det: int,
    *,
    is_spin_split: bool,
    n_threads: Optional[int] = None,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Exact active-space ``H_act |cvec>`` matvec using ``absorb_h1e(..., 0.5)``."""
    from pyscf import fci

    if not is_spin_split:
        sym_eng = None
        if n_det >= 2048:
            sym_eng = _get_fortran_fci_engine(nact, nelec_act, n_threads=n_threads)

        def _apply_sym(
            h1a_in: np.ndarray,
            h1b_in: np.ndarray,
            eri4_in: np.ndarray,
            cvec: np.ndarray,
        ) -> np.ndarray:
            h1_s = _sym(h1a_in)
            if sym_eng is not None:
                h_eff, e_sym = sym_eng._prepare_h_and_eri_sym(h1_s, eri4_in)
                h_ge, e_ge = sym_eng._pack_h_and_eri_sym_ge(h_eff, e_sym)
                return sym_eng._sigma_fortran_sym(cvec.ravel(), h_ge, e_ge, n_threads=n_threads).reshape(cvec.shape)
            h2e = fci.direct_spin1.absorb_h1e(h1_s, eri4_in, nact, nelec_act, 0.5)
            return np.asarray(fci.direct_spin1.contract_2e(h2e, cvec, nact, nelec_act), dtype=float)

        return _apply_sym

    def _apply_uhf(
        h1a_in: np.ndarray,
        h1b_in: np.ndarray,
        eri4_in: np.ndarray,
        cvec: np.ndarray,
    ) -> np.ndarray:
        h2e = fci.direct_uhf.absorb_h1e(
            (_sym(h1a_in), _sym(h1b_in)),
            (eri4_in, eri4_in, eri4_in),
            nact,
            nelec_act,
            0.5,
        )
        return np.asarray(fci.direct_uhf.contract_2e(h2e, cvec, nact, nelec_act), dtype=float)

    return _apply_uhf


def _orbital_grad_from_rdms(
    cache: SACPMCSCFCache,
    dm1a: np.ndarray,
    dm1b: np.ndarray,
    dm2: np.ndarray,
    *,
    include_core: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ``(d/dXi, d/dXa)`` using the symmetric Löwdin Fréchet derivative of ``Ca``."""
    S = cache.S
    I = np.eye(cache.nao, dtype=float)
    Dc, Ni, Y, Ca = cache.Dc, cache.Ni, cache.Y, cache.Ca
    dm1 = dm1a + dm1b
    Q = np.einsum("mqrt,pqrt->mp", cache.T3, dm2, optimize=True)
    G_Ca = 2.0 * (cache.Fc_a @ Ca @ dm1a + cache.Fc_b @ Ca @ dm1b) + 2.0 * Q

    B_V = cache.V_m.T @ (Y.T @ G_Ca) @ cache.V_m
    W_M = cache.V_m @ (0.5 * (B_V + B_V.T) / cache.denom_loewner) @ cache.V_m.T
    G_Y = G_Ca @ cache.T_m - 2.0 * (S @ Y @ W_M)
    G_Xa = (I - S @ Dc) @ G_Y

    if cache.n_inact == 0:
        return np.zeros_like(cache.Xi), G_Xa

    Pa = _sym(Ca @ dm1 @ Ca.T)
    Ja_p, Ka_p = cache.jk_fn(Pa)
    A = (2.0 * cache.Fc_avg if include_core else 0.0) + 2.0 * Ja_p - Ka_p
    A = A - 0.5 * (S @ cache.Xa @ G_Y.T + G_Y @ cache.Xa.T @ S)
    G_Xi = 2.0 * (I - S @ Dc) @ A @ cache.Xi @ Ni
    return G_Xi, G_Xa


def _xi_to_dX(cache: SACPMCSCFCache, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map flat horizontal tangent vector ``xi`` to ``(dXi, dXa)`` in AO basis."""
    model = cache.model
    d_inact_cols: List[np.ndarray] = []
    d_act_cols: List[np.ndarray] = []
    for p, role in enumerate(model.roles):
        Q_T = cache.ts.Q_T_list[p]
        if Q_T.shape[1] > 0:
            s0 = int(cache.ts.xi_off[p])
            s1 = int(cache.ts.xi_off[p + 1])
            dv = cache.F_list[p] @ (Q_T @ xi[s0:s1])
        else:
            dv = np.zeros(cache.nao, dtype=float)
        if role == "inactive":
            d_inact_cols.append(dv)
        else:
            d_act_cols.append(dv)
    dXi = np.column_stack(d_inact_cols) if d_inact_cols else np.zeros((cache.nao, 0), dtype=float)
    dXa = np.column_stack(d_act_cols) if d_act_cols else np.zeros((cache.nao, 0), dtype=float)
    return dXi, dXa


def _dG_to_xi(cache: SACPMCSCFCache, G_Xi: np.ndarray, G_Xa: np.ndarray) -> np.ndarray:
    """Exact transpose map of ``_xi_to_dX`` from ``(G_Xi, G_Xa)`` to flat ``g_xi``."""
    model = cache.model
    parts: List[np.ndarray] = []
    i_in = 0
    i_ac = 0
    for p, role in enumerate(model.roles):
        if role == "inactive":
            g_col = G_Xi[:, i_in]
            i_in += 1
        else:
            g_col = G_Xa[:, i_ac]
            i_ac += 1
        Q_T = cache.ts.Q_T_list[p]
        if Q_T.shape[1] > 0:
            mask_p = model.masks[p]
            gu_p = cache.B_list[p].T @ g_col[mask_p]
            parts.append(Q_T.T @ gu_p)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def _h_orb_orb_mv(
    cache: SACPMCSCFCache,
    dXi: np.ndarray,
    dXa: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic orbital-orbital Hessian-vector product at fixed SA RDMs.

    Returns ``(dG_Xi, dG_Xa, dot_h1a, dot_h1b, dot_eri4)``.
    """
    S = cache.S
    I = np.eye(cache.nao, dtype=float)
    Xi, Xa, Dc, Ni = cache.Xi, cache.Xa, cache.Dc, cache.Ni
    Y, V_m, T_m, Ca = cache.Y, cache.V_m, cache.T_m, cache.Ca

    if cache.n_inact > 0:
        temp_dc = (I - Dc @ S) @ dXi @ Ni @ Xi.T
        dDc = temp_dc + temp_dc.T
        dG_i = dXi.T @ S @ Xi + Xi.T @ S @ dXi
        dNi = -Ni @ dG_i @ Ni
        dJc, dKc = cache.jk_fn(dDc)
        dFc = 2.0 * dJc - dKc
    else:
        dDc = np.zeros((cache.nao, cache.nao), dtype=float)
        dNi = np.zeros((0, 0), dtype=float)
        dFc = np.zeros((cache.nao, cache.nao), dtype=float)

    dY = (I - Dc @ S) @ dXa - dDc @ S @ Xa
    dM_raw = dY.T @ S @ Y
    dM = dM_raw + dM_raw.T
    dM_V = V_m.T @ dM @ V_m
    dT = -V_m @ (dM_V / cache.denom_loewner) @ V_m.T
    dM_half = V_m @ (dM_V / cache.sqrt_sum_loewner) @ V_m.T
    dCa = dY @ T_m + Y @ dT

    dot_h1a = _sym(dCa.T @ cache.Fc_a @ Ca + Ca.T @ cache.Fc_a @ dCa + Ca.T @ dFc @ Ca)
    dot_h1b = _sym(dCa.T @ cache.Fc_b @ Ca + Ca.T @ cache.Fc_b @ dCa + Ca.T @ dFc @ Ca)

    E1 = np.einsum("mp,mqrt->pqrt", dCa, cache.T3, optimize=True)
    dot_eri4 = E1 + E1.transpose(1, 0, 2, 3) + E1.transpose(2, 3, 0, 1) + E1.transpose(2, 3, 1, 0)

    dQ = (
        np.einsum("rtmn,nq,pqrt->mp", cache.J_rt, dCa, cache.dm2_sa, optimize=True)
        + 2.0 * np.einsum("qtml,lr,pqrt->mp", cache.K_rt, dCa, cache.dm2_sa, optimize=True)
    )
    dG_Ca = (
        2.0 * (dFc @ Ca @ cache.dm1_sa + cache.Fc_a @ dCa @ cache.dm1a_sa + cache.Fc_b @ dCa @ cache.dm1b_sa)
        + 2.0 * dQ
    )

    dB_raw = dY.T @ cache.G_Ca_sa + Y.T @ dG_Ca
    dB_sym = 0.5 * (dB_raw + dB_raw.T)
    R_W = (
        dT @ cache.B_sym_sa @ T_m
        + T_m @ dB_sym @ T_m
        + T_m @ cache.B_sym_sa @ dT
        - (dM_half @ cache.W_M_sa + cache.W_M_sa @ dM_half)
    )
    dW_M = V_m @ (_sym(V_m.T @ R_W @ V_m) / cache.sqrt_sum_loewner) @ V_m.T
    dG_Y = dG_Ca @ T_m + cache.G_Ca_sa @ dT - 2.0 * (S @ (dY @ cache.W_M_sa + Y @ dW_M))
    dG_Xa = (I - S @ Dc) @ dG_Y - S @ dDc @ cache.G_Y_sa

    if cache.n_inact > 0:
        dPa_raw = dCa @ cache.dm1_sa @ Ca.T
        dPa = dPa_raw + dPa_raw.T
        dJa, dKa = cache.jk_fn(dPa)
        dA_raw = S @ (dXa @ cache.G_Y_sa.T + Xa @ dG_Y.T)
        dA = 2.0 * dFc + 2.0 * dJa - dKa - 0.5 * (dA_raw + dA_raw.T)
        dG_Xi = 2.0 * (
            -S @ dDc @ cache.A_sa @ Xi @ Ni
            + (I - S @ Dc) @ (dA @ Xi @ Ni + cache.A_sa @ dXi @ Ni + cache.A_sa @ Xi @ dNi)
        )
    else:
        dG_Xi = np.zeros_like(Xi)

    return dG_Xi, dG_Xa, dot_h1a, dot_h1b, dot_eri4


def build_sa_cpmcscf_cache(
    model: Any,
    x_opt: np.ndarray,
    weights: Sequence[float],
    civecs: Sequence[np.ndarray],
    root_energies: Sequence[float],
    *,
    n_threads: Optional[int] = None,
) -> SACPMCSCFCache:
    """Build reusable SA-CPMCSCF cache on a converged state-averaged :class:`MaskedVB` model."""
    from pyscf import fci

    ints = model.ints
    S = _sym(np.asarray(ints.S, dtype=float))
    h_a, h_b, is_spin_split = _spin_split_h(ints)
    h_a = _sym(np.asarray(h_a, dtype=float))
    h_b = _sym(np.asarray(h_b, dtype=float))
    h_avg = 0.5 * (h_a + h_b) if is_spin_split else h_a
    nao = int(ints.nao)

    w_arr = np.asarray(weights, dtype=float)
    w_arr = w_arr / float(np.sum(w_arr))
    n_roots = int(w_arr.size)
    e_arr = np.asarray(root_energies, dtype=float)
    cvs = [np.asarray(c, dtype=float) for c in civecs]
    cv_shapes = [c.shape for c in cvs]
    n_det = int(cvs[0].size)

    ts = model.horizontal_tangent_space(x_opt)
    B_list, _, F_list, _ = model.domain_bases()
    x_norm = model.unpack_u(ts.u_parts)
    Xi, Xa = model.spaces(model.orbitals(x_norm))
    n_inact = int(Xi.shape[1])
    nact = int(Xa.shape[1])
    nelec_act = tuple(int(v) for v in model.nelec_act)

    jk_fn = _make_jk_fn(ints)
    I = np.eye(nao, dtype=float)

    if n_inact > 0:
        Gi = _sym(Xi.T @ S @ Xi)
        wi, vi = np.linalg.eigh(Gi)
        Ni = (vi * (1.0 / np.maximum(wi, 1.0e-14))[None, :]) @ vi.T
        Dc = _sym(Xi @ Ni @ Xi.T)
        Jc, Kc = jk_fn(Dc)
    else:
        Ni = np.zeros((0, 0), dtype=float)
        Dc = np.zeros((nao, nao), dtype=float)
        Jc = np.zeros((nao, nao), dtype=float)
        Kc = np.zeros((nao, nao), dtype=float)

    Fc_a = _sym(h_a + 2.0 * Jc - Kc)
    Fc_b = _sym(h_b + 2.0 * Jc - Kc)
    Fc_avg = 0.5 * (Fc_a + Fc_b)

    Y = Xa - Dc @ (S @ Xa) if n_inact > 0 else Xa.copy()
    M_ov = _sym(Y.T @ S @ Y)
    w_m, V_m = np.linalg.eigh(M_ov)
    w_m = np.maximum(w_m, 1.0e-14)
    sqrt_w = np.sqrt(w_m)
    sqrt_sum_loewner = sqrt_w[:, None] + sqrt_w[None, :]
    denom_loewner = (sqrt_w[:, None] * sqrt_w[None, :]) * sqrt_sum_loewner
    T_m = V_m @ np.diag(1.0 / sqrt_w) @ V_m.T
    Ca = Y @ T_m

    h1a = _sym(Ca.T @ Fc_a @ Ca)
    h1b = _sym(Ca.T @ Fc_b @ Ca)
    T3, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=True)
    eri4 = np.asarray(eri4, dtype=float)
    J_rt, K_rt = _build_active_jrt_krt(ints, Ca)

    # Recompute exact root energies from (h1a, h1b, eri4, civecs) in active basis so
    # (H_act - E_K) |c_K> == 0 to machine precision even when caller passes rounded energies.
    apply_h_act = _make_apply_h_act(nact, nelec_act, n_det, is_spin_split=is_spin_split, n_threads=n_threads)
    e_act_exact = np.empty(n_roots, dtype=float)
    dm1a_roots: List[np.ndarray] = []
    dm1b_roots: List[np.ndarray] = []
    dm1_roots: List[np.ndarray] = []
    dm2_roots: List[np.ndarray] = []
    dm1a_sa = np.zeros((nact, nact), dtype=float)
    dm1b_sa = np.zeros((nact, nact), dtype=float)
    dm2_sa = np.zeros((nact, nact, nact, nact), dtype=float)
    for K, (w_k, cv_k) in enumerate(zip(w_arr, cvs)):
        hc_k = apply_h_act(h1a, h1b, eri4, cv_k)
        e_act_exact[K] = float(np.sum(cv_k * hc_k))
        if is_spin_split:
            (d1a_k, d1b_k), (d2aa_k, d2ab_k, d2bb_k) = fci.direct_uhf.make_rdm12s(cv_k, nact, nelec_act)
            d2_k = d2aa_k + d2ab_k + d2ab_k.transpose(2, 3, 0, 1) + d2bb_k
        else:
            (d1a_k, d1b_k), (d2aa_k, d2ab_k, d2bb_k) = fci.direct_spin1.make_rdm12s(cv_k, nact, nelec_act)
            d2_k = d2aa_k + d2ab_k + d2ab_k.transpose(2, 3, 0, 1) + d2bb_k
        d2_k = _symmetrize_rdm2_8fold(d2_k)
        dm1a_roots.append(d1a_k)
        dm1b_roots.append(d1b_k)
        dm1_roots.append(d1a_k + d1b_k)
        dm2_roots.append(d2_k)
        dm1a_sa += float(w_k) * d1a_k
        dm1b_sa += float(w_k) * d1b_k
        dm2_sa += float(w_k) * d2_k
    dm1_sa = dm1a_sa + dm1b_sa
    dm2_sa = _symmetrize_rdm2_8fold(dm2_sa)

    Q_sa = np.einsum("mqrt,pqrt->mp", T3, dm2_sa, optimize=True)
    G_Ca_sa = 2.0 * (Fc_a @ Ca @ dm1a_sa + Fc_b @ Ca @ dm1b_sa) + 2.0 * Q_sa
    B_sym_sa = _sym(Y.T @ G_Ca_sa)
    W_M_sa = V_m @ ((V_m.T @ B_sym_sa @ V_m) / denom_loewner) @ V_m.T
    G_Y_sa = G_Ca_sa @ T_m - 2.0 * (S @ Y @ W_M_sa)
    Pa_sa = _sym(Ca @ dm1_sa @ Ca.T)
    if n_inact > 0:
        Ja_sa, Ka_sa = jk_fn(Pa_sa)
        A_sa = 2.0 * Fc_avg + 2.0 * Ja_sa - Ka_sa - 0.5 * (S @ Xa @ G_Y_sa.T + G_Y_sa @ Xa.T @ S)
    else:
        A_sa = np.zeros((nao, nao), dtype=float)

    if is_spin_split:
        hdiag = np.asarray(fci.direct_uhf.make_hdiag((h1a, h1b), (eri4, eri4, eri4), nact, nelec_act), dtype=float).ravel()
    else:
        hdiag = np.asarray(fci.direct_spin1.make_hdiag(h1a, eri4, nact, nelec_act), dtype=float).ravel()

    unequal_pairs = [
        (K, L)
        for K in range(n_roots)
        for L in range(K + 1, n_roots)
        if abs(float(w_arr[K] - w_arr[L])) > 1.0e-12
    ]

    _ = e_arr  # active electronic eigenvalues are stored in e_act_exact for H_act - E_K
    return SACPMCSCFCache(
        model=model,
        ints=ints,
        S=S,
        h_a=h_a,
        h_b=h_b,
        h_avg=h_avg,
        is_spin_split=is_spin_split,
        nao=nao,
        nact=nact,
        n_inact=n_inact,
        nelec_act=nelec_act,
        n_roots=n_roots,
        weights=w_arr,
        root_energies=e_act_exact,
        civecs=cvs,
        civec_shapes=cv_shapes,
        n_det=n_det,
        unequal_pairs=unequal_pairs,
        ts=ts,
        B_list=B_list,
        F_list=F_list,
        n_orb=int(ts.total_dim),
        Xi=Xi,
        Xa=Xa,
        Dc=Dc,
        Ni=Ni,
        Y=Y,
        M_ov=M_ov,
        w_m=w_m,
        V_m=V_m,
        T_m=T_m,
        denom_loewner=denom_loewner,
        sqrt_sum_loewner=sqrt_sum_loewner,
        Ca=Ca,
        Fc_a=Fc_a,
        Fc_b=Fc_b,
        Fc_avg=Fc_avg,
        h1a=h1a,
        h1b=h1b,
        eri4=eri4,
        T3=T3,
        J_rt=J_rt,
        K_rt=K_rt,
        dm1a_roots=dm1a_roots,
        dm1b_roots=dm1b_roots,
        dm1_roots=dm1_roots,
        dm2_roots=dm2_roots,
        dm1a_sa=dm1a_sa,
        dm1b_sa=dm1b_sa,
        dm1_sa=dm1_sa,
        dm2_sa=dm2_sa,
        Pa_sa=Pa_sa,
        Q_sa=Q_sa,
        G_Ca_sa=G_Ca_sa,
        B_sym_sa=B_sym_sa,
        W_M_sa=W_M_sa,
        G_Y_sa=G_Y_sa,
        A_sa=A_sa,
        jk_fn=jk_fn,
        apply_h_act=apply_h_act,
        hdiag=hdiag,
    )


def _proj_ext(cache: SACPMCSCFCache, vec: np.ndarray) -> np.ndarray:
    """Project a CI vector onto the orthogonal complement ``Q_ext`` of ``span(c_0..c_{N-1})``."""
    v = vec.ravel().copy()
    for c_l in cache.civecs:
        cf = c_l.ravel()
        v -= float(np.dot(cf, v)) * cf
    return v


def sa_cpmcscf_matvec(cache: SACPMCSCFCache, vec: np.ndarray) -> np.ndarray:
    """Apply the exact symmetric coupled SA-CPMCSCF Hessian ``H_SA`` to packed vector ``vec``.

    Packing order:
        ``[xi (n_orb), c_0_ext (n_det), ..., c_{N-1}_ext (n_det), theta_pairs (n_pairs)]``.
    """
    n_orb = cache.n_orb
    n_det = cache.n_det
    n_roots = cache.n_roots
    n_pairs = len(cache.unequal_pairs)
    off_ci = n_orb
    off_th = off_ci + n_roots * n_det

    xi = vec[:n_orb]
    c_ext_list: List[np.ndarray] = []
    for K in range(n_roots):
        raw_k = vec[off_ci + K * n_det : off_ci + (K + 1) * n_det]
        c_ext_list.append(_proj_ext(cache, raw_k).reshape(cache.civec_shapes[K]))
    theta_vec = vec[off_th : off_th + n_pairs]

    # 1. Orbital-orbital contribution + active Hamiltonian response (dot_h1a, dot_h1b, dot_eri4)
    if n_orb > 0:
        dXi, dXa = _xi_to_dX(cache, xi)
        dG_Xi, dG_Xa, dot_h1a, dot_h1b, dot_eri4 = _h_orb_orb_mv(cache, dXi, dXa)
        out_xi = _dG_to_xi(cache, dG_Xi, dG_Xa)
    else:
        out_xi = np.zeros(0, dtype=float)
        dot_h1a = np.zeros((cache.nact, cache.nact), dtype=float)
        dot_h1b = np.zeros((cache.nact, cache.nact), dtype=float)
        dot_eri4 = np.zeros((cache.nact, cache.nact, cache.nact, cache.nact), dtype=float)

    # 2. CI->orbital coupling via symmetrized transition RDMs
    if n_orb > 0:
        d_dm1a = np.zeros((cache.nact, cache.nact), dtype=float)
        d_dm1b = np.zeros((cache.nact, cache.nact), dtype=float)
        d_dm2 = np.zeros((cache.nact, cache.nact, cache.nact, cache.nact), dtype=float)
        has_ci_coup = False
        for K in range(n_roots):
            ck_ext = c_ext_list[K]
            if float(np.linalg.norm(ck_ext)) > 0.0:
                t1a_k, t1b_k, t2_k = _trans_rdm12_sym_pair(
                    ck_ext, cache.civecs[K], cache.nact, cache.nelec_act,
                    is_spin_split=cache.is_spin_split,
                )
                wk = float(cache.weights[K])
                d_dm1a += wk * t1a_k
                d_dm1b += wk * t1b_k
                d_dm2 += wk * t2_k
                has_ci_coup = True
        for p_idx, (K, L) in enumerate(cache.unequal_pairs):
            th_kl = float(theta_vec[p_idx])
            if abs(th_kl) > 0.0:
                t1a_kl, t1b_kl, t2_kl = _trans_rdm12_sym_pair(
                    cache.civecs[L], cache.civecs[K], cache.nact, cache.nelec_act,
                    is_spin_split=cache.is_spin_split,
                )
                dw = float(cache.weights[K] - cache.weights[L]) * th_kl
                d_dm1a += dw * t1a_kl
                d_dm1b += dw * t1b_kl
                d_dm2 += dw * t2_kl
                has_ci_coup = True
        if has_ci_coup:
            g_xi_c, g_xa_c = _orbital_grad_from_rdms(cache, d_dm1a, d_dm1b, d_dm2, include_core=False)
            out_xi = out_xi + _dG_to_xi(cache, g_xi_c, g_xa_c)

    # 3. CI external rows and unequal-weight pair rows
    out_ci = np.zeros(n_roots * n_det, dtype=float)
    dot_h_ck_list: List[Optional[np.ndarray]] = [None] * n_roots
    for K in range(n_roots):
        wk = float(cache.weights[K])
        hc_ext = cache.apply_h_act(cache.h1a, cache.h1b, cache.eri4, c_ext_list[K])
        r_ci = hc_ext - float(cache.root_energies[K]) * c_ext_list[K]
        if n_orb > 0:
            dh_ck = cache.apply_h_act(dot_h1a, dot_h1b, dot_eri4, cache.civecs[K])
            dot_h_ck_list[K] = dh_ck
            r_ci = r_ci + dh_ck
        out_ci[K * n_det : (K + 1) * n_det] = 2.0 * wk * _proj_ext(cache, r_ci)

    out_th = np.zeros(n_pairs, dtype=float)
    for p_idx, (K, L) in enumerate(cache.unequal_pairs):
        dw = float(cache.weights[K] - cache.weights[L])
        val = float(cache.root_energies[L] - cache.root_energies[K]) * float(theta_vec[p_idx])
        if n_orb > 0:
            dh_ck = dot_h_ck_list[K]
            if dh_ck is None:
                dh_ck = cache.apply_h_act(dot_h1a, dot_h1b, dot_eri4, cache.civecs[K])
                dot_h_ck_list[K] = dh_ck
            val += float(np.sum(cache.civecs[L] * dh_ck))
        out_th[p_idx] = 2.0 * dw * val

    return np.concatenate([out_xi, out_ci, out_th])


def _assemble_ci_response_rdms(
    cache: SACPMCSCFCache,
    z_ci_ext: Sequence[np.ndarray],
    z_theta_pairs: Dict[Tuple[int, int], float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetrized CI-response active 1-/2-RDMs from solved Z-vector multipliers."""
    r1a = np.zeros((cache.nact, cache.nact), dtype=float)
    r1b = np.zeros((cache.nact, cache.nact), dtype=float)
    r2 = np.zeros((cache.nact, cache.nact, cache.nact, cache.nact), dtype=float)
    for K, zk in enumerate(z_ci_ext):
        if float(np.linalg.norm(zk)) > 0.0:
            t1a_k, t1b_k, t2_k = _trans_rdm12_sym_pair(
                zk, cache.civecs[K], cache.nact, cache.nelec_act,
                is_spin_split=cache.is_spin_split,
            )
            wk = float(cache.weights[K])
            r1a += wk * t1a_k
            r1b += wk * t1b_k
            r2 += wk * t2_k
    for (K, L), th_kl in z_theta_pairs.items():
        if abs(float(th_kl)) > 0.0:
            t1a_kl, t1b_kl, t2_kl = _trans_rdm12_sym_pair(
                cache.civecs[L], cache.civecs[K], cache.nact, cache.nelec_act,
                is_spin_split=cache.is_spin_split,
            )
            dw = float(cache.weights[K] - cache.weights[L]) * float(th_kl)
            r1a += dw * t1a_kl
            r1b += dw * t1b_kl
            r2 += dw * t2_kl
    return r1a, r1b, r2


def solve_sa_cpmcscf_from_cache(
    cache: SACPMCSCFCache,
    *,
    mode: str = "state_specific",
    target_root: Optional[int] = 0,
    pair_roots: Optional[Tuple[int, int]] = None,
    rtol: float = 1.0e-11,
    maxiter: int = 800,
) -> SACPMCSCFResult:
    """Solve the coupled SA-CPMCSCF Z-vector system for ``state_specific``, ``nacme``, or ``sa_average``."""
    mode_l = str(mode).strip().lower()
    if mode_l == "sa_average":
        return SACPMCSCFResult(
            mode="sa_average",
            target_root=None,
            pair_roots=None,
            z_xi=np.zeros(cache.n_orb, dtype=float),
            delta_Xi=np.zeros_like(cache.Xi),
            delta_Xa=np.zeros_like(cache.Xa),
            z_ci_ext=[np.zeros(s, dtype=float) for s in cache.civec_shapes],
            z_theta_pairs={p: 0.0 for p in cache.unequal_pairs},
            dm1_eff=cache.dm1_sa.copy(),
            dm1a_eff=cache.dm1a_sa.copy(),
            dm1b_eff=cache.dm1b_sa.copy(),
            dm2_eff=cache.dm2_sa.copy(),
            dm1_sa=cache.dm1_sa.copy(),
            dm1a_sa=cache.dm1a_sa.copy(),
            dm1b_sa=cache.dm1b_sa.copy(),
            dm2_sa=cache.dm2_sa.copy(),
            include_core=True,
            converged=True,
            residual_norm=0.0,
            rhs_norm=0.0,
            n_iter=0,
            solver_used="none",
        )

    if mode_l == "state_specific":
        if target_root is None or not (0 <= int(target_root) < cache.n_roots):
            raise ValueError(f"target_root must be in [0, {cache.n_roots - 1}], got {target_root!r}")
        ri = int(target_root)
        dm1a_dir = cache.dm1a_roots[ri].copy()
        dm1b_dir = cache.dm1b_roots[ri].copy()
        dm2_dir = cache.dm2_roots[ri].copy()
        include_core = True
        g_xi_d, g_xa_d = _orbital_grad_from_rdms(cache, dm1a_dir, dm1b_dir, dm2_dir, include_core=True)
        rhs_xi = -_dG_to_xi(cache, g_xi_d, g_xa_d)
        pair_out = None
        root_out = ri
    elif mode_l == "nacme":
        if pair_roots is None or len(pair_roots) != 2:
            raise ValueError(f"pair_roots=(i, j) required for mode='nacme', got {pair_roots!r}")
        ri, rj = int(pair_roots[0]), int(pair_roots[1])
        if ri == rj or not (0 <= ri < cache.n_roots and 0 <= rj < cache.n_roots):
            raise ValueError(f"Invalid pair_roots={pair_roots!r} for n_roots={cache.n_roots}")
        # Symmetrized transition RDMs contracting to <I|dH|J> = 0.5 * (2 <I|dH|J>)
        t1a_2, t1b_2, t2_2 = _trans_rdm12_sym_pair(
            cache.civecs[ri], cache.civecs[rj], cache.nact, cache.nelec_act,
            is_spin_split=cache.is_spin_split,
        )
        dm1a_dir = 0.5 * t1a_2
        dm1b_dir = 0.5 * t1b_2
        dm2_dir = 0.5 * t2_2
        include_core = False
        g_xi_d, g_xa_d = _orbital_grad_from_rdms(cache, dm1a_dir, dm1b_dir, dm2_dir, include_core=False)
        rhs_xi = -_dG_to_xi(cache, g_xi_d, g_xa_d)
        pair_out = (ri, rj)
        root_out = None
    else:
        raise ValueError(f"Unknown SA-CPMCSCF mode {mode!r}; expected 'sa_average', 'state_specific', or 'nacme'.")

    n_orb = cache.n_orb
    n_det = cache.n_det
    n_roots = cache.n_roots
    n_pairs = len(cache.unequal_pairs)
    off_ci = n_orb
    off_th = off_ci + n_roots * n_det
    total_dim = off_th + n_pairs

    rhs = np.zeros(total_dim, dtype=float)
    rhs[:n_orb] = rhs_xi
    rhs_norm = float(np.linalg.norm(rhs))

    if total_dim == 0 or rhs_norm <= 1.0e-15:
        z_ci_ext = [np.zeros(s, dtype=float) for s in cache.civec_shapes]
        z_theta = {p: 0.0 for p in cache.unequal_pairs}
        return SACPMCSCFResult(
            mode=mode_l,
            target_root=root_out,
            pair_roots=pair_out,
            z_xi=np.zeros(n_orb, dtype=float),
            delta_Xi=np.zeros_like(cache.Xi),
            delta_Xa=np.zeros_like(cache.Xa),
            z_ci_ext=z_ci_ext,
            z_theta_pairs=z_theta,
            dm1_eff=dm1a_dir + dm1b_dir,
            dm1a_eff=dm1a_dir,
            dm1b_eff=dm1b_dir,
            dm2_eff=dm2_dir,
            dm1_sa=cache.dm1_sa.copy(),
            dm1a_sa=cache.dm1a_sa.copy(),
            dm1b_sa=cache.dm1b_sa.copy(),
            dm2_sa=cache.dm2_sa.copy(),
            include_core=include_core,
            converged=True,
            residual_norm=0.0,
            rhs_norm=rhs_norm,
            n_iter=0,
            solver_used="zero_rhs",
        )

    def _matvec(v: np.ndarray) -> np.ndarray:
        return sa_cpmcscf_matvec(cache, v)

    # SPD block-diagonal preconditioner (strictly positive definite on Q_ext)
    ci_precond_inv = []
    for K in range(n_roots):
        wk = float(cache.weights[K])
        diag_k = 2.0 * wk * np.maximum(cache.hdiag - float(cache.root_energies[K]), 0.05)
        ci_precond_inv.append(1.0 / diag_k)
    th_precond_inv = np.array(
        [
            1.0 / max(abs(2.0 * float(cache.weights[K] - cache.weights[L]) * float(cache.root_energies[L] - cache.root_energies[K])), 1.0e-4)
            for K, L in cache.unequal_pairs
        ],
        dtype=float,
    )

    def _precond(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[:n_orb] = v[:n_orb]
        for K in range(n_roots):
            sl = slice(off_ci + K * n_det, off_ci + (K + 1) * n_det)
            out[sl] = _proj_ext(cache, ci_precond_inv[K] * _proj_ext(cache, v[sl]))
        if n_pairs > 0:
            out[off_th:] = th_precond_inv * v[off_th:]
        return out

    A_op = LinearOperator((total_dim, total_dim), matvec=_matvec, dtype=float)
    M_op = LinearOperator((total_dim, total_dim), matvec=_precond, dtype=float)

    iter_count = [0]

    def _cb(_xk: np.ndarray) -> None:
        iter_count[0] += 1

    sol, info = minres(A_op, rhs, M=M_op, rtol=float(rtol), maxiter=int(maxiter), callback=_cb)
    res_norm = float(np.linalg.norm(_matvec(sol) - rhs))
    rel_res = res_norm / max(1.0, rhs_norm)
    solver_used = "minres"

    if (info != 0 or rel_res > 1.0e-9) and total_dim <= 256:
        # Build explicit symmetric matrix and solve via SVD least-squares (no normal equations)
        M_full = np.empty((total_dim, total_dim), dtype=float)
        e_j = np.zeros(total_dim, dtype=float)
        for j in range(total_dim):
            e_j[j] = 1.0
            M_full[:, j] = _matvec(e_j)
            e_j[j] = 0.0
        M_full = _sym(M_full)
        sol_d, _, _, _ = np.linalg.lstsq(M_full, rhs, rcond=1.0e-12)
        res_d = float(np.linalg.norm(M_full @ sol_d - rhs))
        if res_d < res_norm:
            sol = sol_d
            res_norm = res_d
            rel_res = res_norm / max(1.0, rhs_norm)
            solver_used = "direct_lstsq"
    elif info != 0 or rel_res > 1.0e-9:
        iter_g = [0]

        def _cb_g(_r: Any) -> None:
            iter_g[0] += 1

        sol_g, info_g = gmres(
            A_op, rhs, x0=sol, M=M_op, rtol=float(rtol), atol=1.0e-12,
            maxiter=int(maxiter), restart=50, callback=_cb_g,
        )
        res_g = float(np.linalg.norm(_matvec(sol_g) - rhs))
        if res_g < res_norm:
            sol = sol_g
            res_norm = res_g
            rel_res = res_norm / max(1.0, rhs_norm)
            iter_count[0] += iter_g[0]
            solver_used = "gmres"

    z_xi = sol[:n_orb].copy()
    z_ci_ext = [
        _proj_ext(cache, sol[off_ci + K * n_det : off_ci + (K + 1) * n_det]).reshape(cache.civec_shapes[K])
        for K in range(n_roots)
    ]
    z_theta = {
        pair: float(sol[off_th + idx])
        for idx, pair in enumerate(cache.unequal_pairs)
    }
    delta_Xi, delta_Xa = _xi_to_dX(cache, z_xi) if n_orb > 0 else (np.zeros_like(cache.Xi), np.zeros_like(cache.Xa))
    r1a, r1b, r2 = _assemble_ci_response_rdms(cache, z_ci_ext, z_theta)

    dm1a_eff = dm1a_dir + r1a
    dm1b_eff = dm1b_dir + r1b
    dm1_eff = dm1a_eff + dm1b_eff
    dm2_eff = dm2_dir + r2

    converged = bool(rel_res <= max(1.0e-7, 100.0 * float(rtol)))
    return SACPMCSCFResult(
        mode=mode_l,
        target_root=root_out,
        pair_roots=pair_out,
        z_xi=z_xi,
        delta_Xi=delta_Xi,
        delta_Xa=delta_Xa,
        z_ci_ext=z_ci_ext,
        z_theta_pairs=z_theta,
        dm1_eff=dm1_eff,
        dm1a_eff=dm1a_eff,
        dm1b_eff=dm1b_eff,
        dm2_eff=dm2_eff,
        dm1_sa=cache.dm1_sa.copy(),
        dm1a_sa=cache.dm1a_sa.copy(),
        dm1b_sa=cache.dm1b_sa.copy(),
        dm2_sa=cache.dm2_sa.copy(),
        include_core=include_core,
        converged=converged,
        residual_norm=float(rel_res),
        rhs_norm=rhs_norm,
        n_iter=int(iter_count[0]),
        solver_used=solver_used,
    )


def solve_sa_cpmcscf(
    model: Any,
    x_opt: np.ndarray,
    weights: Sequence[float],
    civecs: Sequence[np.ndarray],
    root_energies: Sequence[float],
    *,
    mode: str = "state_specific",
    target_root: Optional[int] = 0,
    pair_roots: Optional[Tuple[int, int]] = None,
    n_threads: Optional[int] = None,
    rtol: float = 1.0e-11,
    maxiter: int = 800,
) -> SACPMCSCFResult:
    """Convenience wrapper building cache and solving SA-CPMCSCF in one call."""
    cache = build_sa_cpmcscf_cache(
        model, x_opt, weights, civecs, root_energies, n_threads=n_threads
    )
    return solve_sa_cpmcscf_from_cache(
        cache,
        mode=mode,
        target_root=target_root,
        pair_roots=pair_roots,
        rtol=rtol,
        maxiter=maxiter,
    )
