"""
Channel-resolved model-vs-exact R-curve diagnostics for PHATPSY 2.0 environment terms.

Implements the channel-resolved audit of ``docs/development/env-model-exact-integrals-plan.md``:
for any diatomic pair (A, B) at separation R with frozen localized spin-orbitals
{C_A^alpha, C_A^beta} and {C_B^alpha, C_B^beta}, decomposes the exact bare-nucleus
single-determinant energy E_det(R) into:

  Exact Reference Channels:
    - E_intra_A, E_intra_B: isolated atomic determinant energies
    - E_elst_exact: exact classical electrostatics = <rho_A|-Z_B/r_B> + <rho_B|-Z_A/r_A>
      + (rho_A|rho_B) + Z_A Z_B / R
    - Exact L=0 vs L>=1 Coulomb split: (rho_A|rho_B) = E_coul_L0 + E_coul_Lge1
    - E_pauli_exact = E_det - E_HP = dE_orth_1e + dE_orth_J + E_K_inter_exact + dE_K_intra
    - Exact sum-rule identity: E_intra_A + E_intra_B + E_elst_exact + E_pauli_exact == E_det

  Model Comparison Channels (evaluated on the identical frozen orbitals):
    1. Legacy TFEXP simplex-fitted screening vs exact L=0 (and all-L) Coulomb potential
    2. Legacy overlap-projected exchange (xpot2) vs E_K_inter_exact(R)
    3. Legacy regularized PK vs symmetric Huzinaga vs exact Rayleigh-Ritz back-projection
    4. Legacy _apply_model_potential_spectators (0.50 * P_reg, 0.90 clamp, unprojected S,
       zero exchange) vs E_det(R).

Strict Calibration Set (allowed for internal screening-exponent fitting):
  He2, Ne2, LiH, HF, N2, CO in DZ and DZP across R in [1.8, 12.0] Bohr.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

from phatpsy.embedding import one_center_ao_matrices, one_center_coulomb_potential
from phatpsy.localized_vb import atom_basis, diatomic_ao_integrals
from phatpsy.two_center_integrals import ProlateGrid, STO

# Historical built-in TFEXP + 0.150 screening exponents (rscale = 1.12956 * Z^(1/3))
LEGACY_TFEXP_UNSCALED: Tuple[float, ...] = (3.519, 1.938, 0.357, 0.150)

# Strict Calibration Set (Stage 1 / Stage 3; Held-Out Set is locked until Stage 4)
CALIBRATION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("He", "He"),
    ("Ne", "Ne"),
    ("Li", "H"),
    ("H", "F"),
    ("N", "N"),
    ("C", "O"),
)

DEFAULT_R_GRID: Tuple[float, ...] = (
    1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0
)

# Atomic ground-state (n_alpha, n_beta) electron counts for Calibration Set elements
_ATOM_SPIN_COUNTS: Dict[str, Tuple[int, int]] = {
    "H": (1, 0),
    "He": (1, 1),
    "Li": (2, 1),
    "Be": (2, 2),
    "B": (3, 2),
    "C": (4, 2),
    "N": (5, 2),
    "O": (5, 3),
    "F": (5, 4),
    "Ne": (5, 5),
}

_ATOMIC_Z: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
}


def solve_isolated_atom_uhf(
    element: str,
    basis_name: str,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    spin_flip: bool = False,
    max_iter: int = 120,
    tol: float = 1.0e-11,
) -> Dict[str, Any]:
    """Solve isolated one-center UHF/RHF in the exact STO basis for ``element``.

    Returns dict with ``basis``, ``z_nuc``, ``S``, ``h``, ``eri``, ``C_alpha``,
    ``C_beta``, ``eps_alpha``, ``eps_beta``, ``D_alpha``, ``D_beta``, ``energy``.
    """
    sym = element.strip().capitalize()
    z = float(_ATOMIC_Z[sym])
    na, nb = _ATOM_SPIN_COUNTS[sym]
    if spin_flip:
        na, nb = nb, na

    basis = atom_basis(center, sym, basis_name)
    S, T, V, eri = one_center_ao_matrices(basis, z)
    h = T + V
    n = len(basis)
    Jm = eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    # Core Hamiltonian initial guess
    _, C0 = eigh(0.5 * (h + h.T), 0.5 * (S + S.T))
    Ca = C0[:, :na].copy()
    Cb = C0[:, :nb].copy()
    Da = Ca @ Ca.T
    Db = Cb @ Cb.T
    e_prev = 0.0
    eps_a = np.zeros(na, dtype=float)
    eps_b = np.zeros(nb, dtype=float)
    Fa = h.copy()
    Fb = h.copy()

    for it in range(max_iter):
        Dtot = Da + Db
        J_tot = (Jm @ Dtot.ravel()).reshape(n, n)
        Ka = (Km @ Da.ravel()).reshape(n, n)
        Kb = (Km @ Db.ravel()).reshape(n, n)
        Fa = 0.5 * ((h + J_tot - Ka) + (h + J_tot - Ka).T)
        Fb = 0.5 * ((h + J_tot - Kb) + (h + J_tot - Kb).T)
        e_cur = 0.5 * float(np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb)))

        wa, va = eigh(Fa, 0.5 * (S + S.T))
        wb, vb = eigh(Fb, 0.5 * (S + S.T))
        Ca_new = va[:, :na]
        Cb_new = vb[:, :nb]
        eps_a = wa[:na]
        eps_b = wb[:nb]
        Da_new = Ca_new @ Ca_new.T
        Db_new = Cb_new @ Cb_new.T

        if it > 2 and abs(e_cur - e_prev) < tol and max(
            float(np.max(np.abs(Da_new - Da))), float(np.max(np.abs(Db_new - Db)))
        ) < 1.0e-9:
            Ca, Cb, Da, Db = Ca_new, Cb_new, Da_new, Db_new
            e_prev = e_cur
            break
        damp = 0.5 if it < 20 else 0.3
        Da = (1.0 - damp) * Da_new + damp * Da
        Db = (1.0 - damp) * Db_new + damp * Db
        Ca, Cb = Ca_new, Cb_new
        e_prev = e_cur

    # Recompute exact energy from final idempotent Ca, Cb
    Da = Ca @ Ca.T
    Db = Cb @ Cb.T
    Dtot = Da + Db
    J_tot = (Jm @ Dtot.ravel()).reshape(n, n)
    Ka = (Km @ Da.ravel()).reshape(n, n)
    Kb = (Km @ Db.ravel()).reshape(n, n)
    Fa = 0.5 * ((h + J_tot - Ka) + (h + J_tot - Ka).T)
    Fb = 0.5 * ((h + J_tot - Kb) + (h + J_tot - Kb).T)
    e_exact = 0.5 * float(np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb)))

    return {
        "element": sym,
        "z_nuc": z,
        "basis": basis,
        "S": S,
        "T": T,
        "V": V,
        "h": h,
        "eri": eri,
        "C_alpha": Ca,
        "C_beta": Cb,
        "eps_alpha": eps_a,
        "eps_beta": eps_b,
        "F_alpha": Fa,
        "F_beta": Fb,
        "D_alpha": Da,
        "D_beta": Db,
        "D_tot": Dtot,
        "energy": e_exact,
    }


def _spherical_l0_coulomb_potential(
    basis: Sequence[STO],
    D_tot: np.ndarray,
    r_vals: np.ndarray,
) -> np.ndarray:
    """Exact spherical (L=0) radial Coulomb potential V_{Coul, L=0}(r) of a one-center
    density D_tot on ``basis``, evaluated at radii ``r_vals`` (Bohr)."""
    # For a spherically averaged potential V_{L=0}(r) = (1/4pi) int V_Coul(r, Omega) dOmega,
    # averaging over the 6 octahedral points (+/-x, +/-y, +/-z) cancels all L=1,2,3 multipoles
    # and we use a 26-point Lebedev-like octahedral+cube+edge quadrature (exact through L=5,
    # covering all s/p/d basis products up to L=4 identically!).
    # Construct 3-shell exact spherical average (6 axis + 12 edge + 8 corner weights = exact to L=5)
    dirs_6 = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float
    )
    dirs_8 = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float
    ) / math.sqrt(3.0)
    # 14-point octahedral + cubic quadrature (weights 1/15 for 6 axes, 9/120 = 3/40 for 8 corners)
    # Exact for all spherical harmonics up to L = 5!
    dirs = np.vstack([dirs_6, dirs_8])
    wts = np.concatenate([np.full(6, 1.0 / 15.0), np.full(8, 3.0 / 40.0)])

    r_flat = np.asarray(r_vals, dtype=float).ravel()
    cB = np.asarray(basis[0].center, dtype=float)
    v_avg = np.zeros_like(r_flat)
    for d_vec, w_d in zip(dirs, wts):
        pts = cB[None, :] + r_flat[:, None] * d_vec[None, :]
        v_avg += w_d * one_center_coulomb_potential(basis, D_tot, pts)
    return v_avg.reshape(np.asarray(r_vals).shape)


def fit_legacy_tfexp_screening(
    basis: Sequence[STO],
    D_tot: np.ndarray,
    z_nuc: float,
    *,
    unscaled_exponents: Sequence[float] = LEGACY_TFEXP_UNSCALED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit legacy TFEXP screening weights via exact simplex NNLS to the atom's own
    exact spherical (L=0) electrostatic potential, matching ``fit_screening_simplex``
    in ``src/analys.f90``.

    Returns ``(vexp, vcoef)`` such that ``V_mod(r) = -sum_k vcoef[k] * exp(-vexp[k]*r) / r``
    (with ``vexp[0] = 0.0`` carrying net ionic charge ``q_net = Z - N_el`` and the
    remaining exponents carrying ``N_el * w_k``, ``w_k >= 0, sum w_k = 1``).
    """
    rscale = 1.12956 * (float(z_nuc) ** (1.0 / 3.0))
    exps = np.array([float(e) * rscale for e in unscaled_exponents], dtype=float)
    r_grid = np.geomspace(0.05, 8.0, 64)
    v_l0 = _spherical_l0_coulomb_potential(basis, D_tot, r_grid)
    # Exact screening function S_exact(r) = (N_el - r * V_{L=0}(r)) / N_el in [0, 1]
    n_el = float(np.sum(D_tot * one_center_ao_matrices(basis, z_nuc)[0]))
    if n_el < 1.0e-12:
        return np.array([0.0]), np.array([float(z_nuc)])
    s_target = np.clip((n_el - r_grid * v_l0) / n_el, 0.0, 1.0)
    # Fit sum_k w_k exp(-exps[k] * r) ~= s_target(r) subject to w_k >= 0, sum w_k = 1
    # Enforce sum w_k = 1 via strong equality row (simplex NNLS)
    A = np.exp(-np.outer(r_grid, exps))
    lam = 100.0
    A_aug = np.vstack([A, np.full((1, len(exps)), lam)])
    b_aug = np.concatenate([s_target, [lam]])
    w, _ = nnls(A_aug, b_aug)
    w_sum = float(np.sum(w))
    if w_sum > 1.0e-12:
        w = w / w_sum
    q_net = float(z_nuc) - n_el
    vexp = np.concatenate([[0.0], exps])
    vcoef = np.concatenate([[q_net], n_el * w])
    return vexp, vcoef


def _sym_inv_sqrt(M: np.ndarray, tol: float = 1.0e-12) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (M + M.T))
    keep = w > tol
    return (v[:, keep] * (w[keep] ** -0.5)[None, :]) @ v[:, keep].T


def decompose_pair_channels(
    elem_a: str,
    elem_b: str,
    r_bohr: float,
    basis_name: str = "DZ",
    *,
    atom_a_state: Optional[Dict[str, Any]] = None,
    atom_b_state: Optional[Dict[str, Any]] = None,
    n_eta: int = 32,
    lmax: int = 16,
) -> Dict[str, float]:
    """Compute exact reference channels and all 4 model comparison channels at separation
    ``r_bohr`` on the identical frozen isolated-atom spin-orbitals.

    Every exact channel satisfies:
        E_intra_A + E_intra_B + E_elst_exact + E_pauli_exact == E_det  (< 1e-10 Ha)
        E_coul_L0 + E_coul_Lge1 == E_coul_AB                           (< 1e-10 Ha)
        dE_orth_1e + dE_orth_J + E_K_inter_exact + dE_K_intra == E_pauli_exact (< 1e-10 Ha)
    """
    cA = (0.0, 0.0, 0.0)
    cB = (0.0, 0.0, float(r_bohr))

    # Build isolated atomic orbitals (opposite spin alignment for open-shell pairs so
    # closed-shell bonding singlet/antiferromagnetic pairing matches standard VB setup)
    st_a = atom_a_state if atom_a_state is not None else solve_isolated_atom_uhf(elem_a, basis_name, cA, spin_flip=False)
    # Copy atom B basis shifted to cB
    if atom_b_state is not None:
        st_b_ref = atom_b_state
        basis_b = [STO(cB, f.n, f.l, f.m, f.zeta) for f in st_b_ref["basis"]]
    else:
        st_b_ref = solve_isolated_atom_uhf(elem_b, basis_name, cB, spin_flip=True)
        basis_b = st_b_ref["basis"]
    basis_a = [STO(cA, f.n, f.l, f.m, f.zeta) for f in st_a["basis"]]

    z_a = float(st_a["z_nuc"])
    z_b = float(st_b_ref["z_nuc"])
    nA = len(basis_a)
    nB = len(basis_b)
    n_tot = nA + nB

    # Exact two-center AO integral tensor via ProlateGrid
    ints = diatomic_ao_integrals(basis_a, basis_b, z_a, z_b, n_eta=n_eta, lmax=lmax)
    S = ints.S.copy()
    # Pin exact analytical 1-center overlap blocks so frozen atomic orbitals remain
    # strictly orthonormal (C_A^T S C_A = I, C_B^T S C_B = I) at all separations R.
    S[:nA, :nA] = st_a["S"]
    S[nA:, nA:] = st_b_ref["S"]
    h, eri = ints.h, ints.eri
    vnn = float(ints.vnn)
    Jm, Km = ints.jk_matrices()

    # Separate nuclear attraction blocks V_ne^A and V_ne^B on the exact ProlateGrid
    pg = ProlateGrid(cA, cB, zeta_min=min(f.zeta for f in basis_a + basis_b), n_eta=n_eta)
    chi_a_g = np.array([pg.evaluate(f) for f in basis_a])
    chi_b_g = np.array([pg.evaluate(f) for f in basis_b])
    V_B_on_A = np.einsum("miqr,niqr,iqr->mn", chi_a_g, chi_a_g, pg.weights * (-z_b / pg.r_b), optimize=True)
    V_A_on_B = np.einsum("miqr,niqr,iqr->mn", chi_b_g, chi_b_g, pg.weights * (-z_a / pg.r_a), optimize=True)

    # Pad frozen atomic orbital matrices to full (nA + nB) AO space
    Ca_a = np.zeros((n_tot, st_a["C_alpha"].shape[1]), dtype=float)
    Ca_b = np.zeros((n_tot, st_a["C_beta"].shape[1]), dtype=float)
    Ca_a[:nA, :] = st_a["C_alpha"]
    Ca_b[:nA, :] = st_a["C_beta"]

    Cb_a = np.zeros((n_tot, st_b_ref["C_alpha"].shape[1]), dtype=float)
    Cb_b = np.zeros((n_tot, st_b_ref["C_beta"].shape[1]), dtype=float)
    Cb_a[nA:, :] = st_b_ref["C_alpha"]
    Cb_b[nA:, :] = st_b_ref["C_beta"]

    DA_a = Ca_a @ Ca_a.T
    DA_b = Ca_b @ Ca_b.T
    DA = DA_a + DA_b
    DB_a = Cb_a @ Cb_a.T
    DB_b = Cb_b @ Cb_b.T
    DB = DB_a + DB_b
    D_hp = DA + DB

    # Exact intra-atomic energies using the exact same integral tensor
    h_A_only = h[:nA, :nA] - V_B_on_A
    h_B_only = h[nA:, nA:] - V_A_on_B
    J_DA = (Jm @ DA.ravel()).reshape(n_tot, n_tot)
    J_DB = (Jm @ DB.ravel()).reshape(n_tot, n_tot)
    K_DA_a = (Km @ DA_a.ravel()).reshape(n_tot, n_tot)
    K_DA_b = (Km @ DA_b.ravel()).reshape(n_tot, n_tot)
    K_DB_a = (Km @ DB_a.ravel()).reshape(n_tot, n_tot)
    K_DB_b = (Km @ DB_b.ravel()).reshape(n_tot, n_tot)

    e_intra_a = float(
        np.sum(DA[:nA, :nA] * h_A_only)
        + 0.5 * np.sum(DA * J_DA)
        - 0.5 * (np.sum(DA_a * K_DA_a) + np.sum(DA_b * K_DA_b))
    )
    e_intra_b = float(
        np.sum(DB[nA:, nA:] * h_B_only)
        + 0.5 * np.sum(DB * J_DB)
        - 0.5 * (np.sum(DB_a * K_DB_a) + np.sum(DB_b * K_DB_b))
    )

    # 1. Exact classical electrostatics
    e_nuc_a_to_b = float(np.sum(DA[:nA, :nA] * V_B_on_A))
    e_nuc_b_to_a = float(np.sum(DB[nA:, nA:] * V_A_on_B))
    e_coul_ab = float(np.sum(DA * J_DB))
    e_elst_exact = e_nuc_a_to_b + e_nuc_b_to_a + e_coul_ab + vnn
    e_hp = e_intra_a + e_intra_b + e_elst_exact

    # 2. Exact spherical (L=0) vs multipolar (L>=1) Coulomb split on ProlateGrid
    # Both V_all and V_{L=0} are evaluated via the exact analytical one-center
    # Slater Coulomb potential on the same grid (zero Neumann lmax truncation error).
    rho_a_g = np.einsum("mn,miqr,niqr->iqr", DA[:nA, :nA], chi_a_g, chi_a_g, optimize=True)
    pts_g = np.stack([pg.X, pg.Y, pg.Z], axis=-1).reshape(-1, 3)
    v_all_b_g = one_center_coulomb_potential(basis_b, DB[nA:, nA:], pts_g).reshape(pg.r_b.shape)
    v_l0_b_g = _spherical_l0_coulomb_potential(basis_b, DB[nA:, nA:], pg.r_b)
    e_coul_ab_exact = float(np.sum(pg.weights * rho_a_g * v_all_b_g))
    e_coul_l0 = float(np.sum(pg.weights * rho_a_g * v_l0_b_g))
    e_coul_lge1 = float(e_coul_ab_exact - e_coul_l0)

    # 3. Exact single-determinant energy & exact 4-term Pauli decomposition
    def _det_density(C_spin: np.ndarray) -> np.ndarray:
        if C_spin.shape[1] == 0:
            return np.zeros((n_tot, n_tot), dtype=float)
        S_orb = 0.5 * (C_spin.T @ S @ C_spin + (C_spin.T @ S @ C_spin).T)
        return C_spin @ np.linalg.inv(S_orb) @ C_spin.T

    C_all_a = np.hstack([Ca_a, Cb_a])
    C_all_b = np.hstack([Ca_b, Cb_b])
    P_a = _det_density(C_all_a)
    P_b = _det_density(C_all_b)
    P_tot = P_a + P_b

    J_P = (Jm @ P_tot.ravel()).reshape(n_tot, n_tot)
    K_Pa = (Km @ P_a.ravel()).reshape(n_tot, n_tot)
    K_Pb = (Km @ P_b.ravel()).reshape(n_tot, n_tot)
    e_det = float(
        np.sum(P_tot * h)
        + 0.5 * np.sum(P_tot * J_P)
        - 0.5 * (np.sum(P_a * K_Pa) + np.sum(P_b * K_Pb))
        + vnn
    )

    dP = P_tot - D_hp
    de_orth_1e = float(np.sum(dP * h))
    de_orth_j = float(0.5 * np.sum(P_tot * J_P) - 0.5 * np.sum(D_hp * (J_DA + J_DB)))
    e_k_inter_exact = float(-(np.sum(DA_a * K_DB_a) + np.sum(DA_b * K_DB_b)))
    de_k_intra = float(
        -0.5 * (
            (np.sum(P_a * K_Pa) - np.sum((DA_a + DB_a) * (K_DA_a + K_DB_a)))
            + (np.sum(P_b * K_Pb) - np.sum((DA_b + DB_b) * (K_DA_b + K_DB_b)))
        )
    )
    e_pauli_exact = float(e_det - e_hp)
    sum_rule_residual = abs(
        (e_intra_a + e_intra_b + e_elst_exact + de_orth_1e + de_orth_j + e_k_inter_exact + de_k_intra) - e_det
    )

    # ------------------------------------------------------------------
    # Model Comparison Channels (evaluated on the IDENTICAL frozen orbitals)
    # ------------------------------------------------------------------

    # Channel 1: Legacy TFEXP simplex-fitted screening vs exact L=0 (and all-L) Coulomb
    vexp_tf, vcoef_tf = fit_legacy_tfexp_screening(basis_b, DB[nA:, nA:], z_b)
    v_mod_tf_g = np.zeros_like(pg.r_b)
    for ck, zk in zip(vcoef_tf, vexp_tf):
        v_mod_tf_g -= float(ck) * np.exp(-float(zk) * pg.r_b) / np.maximum(pg.r_b, 1.0e-12)
    e_es_b_on_a_tf = float(np.sum(pg.weights * rho_a_g * v_mod_tf_g))
    e_es_b_on_a_exact_l0 = e_nuc_a_to_b + e_coul_l0
    e_es_b_on_a_exact_all = e_nuc_a_to_b + e_coul_ab_exact
    err_tfexp_vs_l0 = float(e_es_b_on_a_tf - e_es_b_on_a_exact_l0)
    err_tfexp_vs_exact = float(e_es_b_on_a_tf - e_es_b_on_a_exact_all)

    # Channel 2: Legacy overlap-projected exchange (xpot2) vs E_K_inter_exact
    S_AB = S[:nA, nA:]
    S_BB = S[nA:, nA:]
    S_BB_inv = np.linalg.inv(0.5 * (S_BB + S_BB.T))
    M_proj = S_AB @ S_BB_inv
    Xpot2_a = -(M_proj @ K_DB_a[nA:, nA:] @ M_proj.T)
    Xpot2_b = -(M_proj @ K_DB_b[nA:, nA:] @ M_proj.T)
    e_k_xpot2 = float(np.sum(DA_a[:nA, :nA] * Xpot2_a) + np.sum(DA_b[:nA, :nA] * Xpot2_b))
    err_xpot2 = float(e_k_xpot2 - e_k_inter_exact)

    # Channel 3: PK / orthogonalization comparison (exact RR back-projection vs
    # symmetric Huzinaga vs legacy regularized PK on identical frozen orbitals)
    # Build effective 1e Fock of environment B per spin: F^B_sigma = h + J(DB) - K(DB_sigma)
    F_B_a = h + J_DB - K_DB_a
    F_B_b = h + J_DB - K_DB_b

    def _rr_backproj_energy(C_A_s: np.ndarray, C_B_s: np.ndarray, F_B_s: np.ndarray) -> Tuple[float, np.ndarray]:
        if C_A_s.shape[1] == 0:
            return 0.0, np.zeros((n_tot, n_tot), dtype=float)
        if C_B_s.shape[1] > 0:
            L_s = np.eye(n_tot) - C_B_s @ np.linalg.inv(C_B_s.T @ S @ C_B_s) @ C_B_s.T @ S
        else:
            L_s = np.eye(n_tot)
        C_tilde = L_s @ C_A_s
        S_t = 0.5 * (C_tilde.T @ S @ C_tilde + (C_tilde.T @ S @ C_tilde).T)
        P_A_tilde = C_tilde @ np.linalg.inv(S_t) @ C_tilde.T
        return float(np.sum(P_A_tilde * F_B_s)), P_A_tilde

    e1_rr_a, PA_t_a = _rr_backproj_energy(Ca_a, Cb_a, F_B_a)
    e1_rr_b, PA_t_b = _rr_backproj_energy(Ca_b, Cb_b, F_B_b)
    PA_t = PA_t_a + PA_t_b
    J_PA_t = (Jm @ PA_t.ravel()).reshape(n_tot, n_tot)
    K_PA_ta = (Km @ PA_t_a.ravel()).reshape(n_tot, n_tot)
    K_PA_tb = (Km @ PA_t_b.ravel()).reshape(n_tot, n_tot)
    e_rr_backproj = float(
        e_intra_b + e_nuc_b_to_a + vnn
        + e1_rr_a + e1_rr_b
        + 0.5 * np.sum(PA_t * J_PA_t)
        - 0.5 * (np.sum(PA_t_a * K_PA_ta) + np.sum(PA_t_b * K_PA_tb))
    )
    err_rr_backproj = float(e_rr_backproj - e_det)

    # Symmetric Huzinaga in pseudometric tilde_S = L^T S L (using only active-region ERIs W^4 V_AAAA)
    def _huzinaga_1e_and_density(C_A_s: np.ndarray, C_B_s: np.ndarray, F_B_s: np.ndarray) -> Tuple[float, np.ndarray]:
        if C_A_s.shape[1] == 0:
            return 0.0, np.zeros((nA, nA), dtype=float)
        if C_B_s.shape[1] > 0:
            Sb_orb_inv = np.linalg.inv(C_B_s.T @ S @ C_B_s)
            S_AB_orb = S[:nA, :] @ C_B_s
            S_eff_s = S[:nA, :nA] - S_AB_orb @ Sb_orb_inv @ S_AB_orb.T
            F_BB_orb = C_B_s.T @ F_B_s @ C_B_s
            h_huz_s = F_B_s[:nA, :nA] - S_AB_orb @ Sb_orb_inv @ F_BB_orb @ Sb_orb_inv @ S_AB_orb.T
        else:
            S_eff_s = S[:nA, :nA]
            h_huz_s = F_B_s[:nA, :nA]
        C_A_loc = C_A_s[:nA, :]
        S_orb_a = 0.5 * (C_A_loc.T @ S_eff_s @ C_A_loc + (C_A_loc.T @ S_eff_s @ C_A_loc).T)
        D_eff_s = C_A_loc @ np.linalg.inv(S_orb_a) @ C_A_loc.T
        # Charge-conserving renormalization W = S_AA^{-1/2} S_eff^{1/2}
        S_AA_half = _sym_inv_sqrt(np.linalg.inv(0.5 * (S[:nA, :nA] + S[:nA, :nA].T)))
        w_e, v_e = np.linalg.eigh(0.5 * (S_eff_s + S_eff_s.T))
        S_eff_half = (v_e * np.sqrt(np.maximum(w_e, 0.0))[None, :]) @ v_e.T
        W_s = np.linalg.inv(S_AA_half) @ S_eff_half
        D_ren_s = W_s @ D_eff_s @ W_s.T
        return float(np.sum(D_eff_s * h_huz_s)), D_ren_s

    e1_huz_a, D_huz_a = _huzinaga_1e_and_density(Ca_a, Cb_a, F_B_a)
    e1_huz_b, D_huz_b = _huzinaga_1e_and_density(Ca_b, Cb_b, F_B_b)
    D_huz_tot = D_huz_a + D_huz_b
    eri_AA = eri[:nA, :nA, :nA, :nA]
    Jm_AA = eri_AA.reshape(nA * nA, nA * nA)
    Km_AA = np.ascontiguousarray(eri_AA.transpose(0, 3, 2, 1)).reshape(nA * nA, nA * nA)
    e_huzinaga = float(
        e_intra_b + e_nuc_b_to_a + vnn
        + e1_huz_a + e1_huz_b
        + 0.5 * np.sum(D_huz_tot * (Jm_AA @ D_huz_tot.ravel()).reshape(nA, nA))
        - 0.5 * (
            np.sum(D_huz_a * (Km_AA @ D_huz_a.ravel()).reshape(nA, nA))
            + np.sum(D_huz_b * (Km_AA @ D_huz_b.ravel()).reshape(nA, nA))
        )
    )
    err_huzinaga = float(e_huzinaga - e_det)

    # Legacy diagonal regularized PK (in unprojected S_AA using -eps_B diagonal shifts)
    e_pk_reg_1e = 0.0
    for C_A_s, C_B_s, eps_B_s in (
        (Ca_a[:nA, :], st_b_ref["C_alpha"], st_b_ref["eps_alpha"]),
        (Ca_b[:nA, :], st_b_ref["C_beta"], st_b_ref["eps_beta"]),
    ):
        if C_A_s.shape[1] == 0 or C_B_s.shape[1] == 0:
            continue
        S_orb_ab = S_AB @ C_B_s
        # Diagonal PK: sum_j (-eps_j^B) |S_AB c_j^B><c_j^B S_BA|
        P_pk_s = (S_orb_ab * (-eps_B_s)[None, :]) @ S_orb_ab.T
        e_pk_reg_1e += float(np.sum((C_A_s @ C_A_s.T) * P_pk_s))
    # Compare against exact E_pauli (at fixed orbitals, with exact electrostatics)
    e_pk_diag_total = e_hp + e_pk_reg_1e + e_k_inter_exact
    err_pk_diag = float(e_pk_diag_total - e_det)

    # Channel 4: Current _apply_model_potential_spectators (0.50 * P_reg, 0.90 clamp,
    # unprojected S_AA, zero exchange, exact V_es^B)
    S_AA_inv_half = _sym_inv_sqrt(S[:nA, :nA])
    # Exact replica of vb_driver.py:477-489 (D_B = 0.5 * D_tot for spin-averaged projector)
    pk_scale_mat = S_AB @ (0.5 * DB[nA:, nA:]) @ S_AB.T
    P_tilde = S_AA_inv_half @ pk_scale_mat @ S_AA_inv_half
    pw, pv = np.linalg.eigh(0.5 * (P_tilde + P_tilde.T))
    pw_reg = np.minimum(np.maximum(pw, 0.0), 0.90)
    P_reg = S[:nA, :nA] @ S_AA_inv_half @ (pv @ np.diag(pw_reg) @ pv.T) @ S_AA_inv_half @ S[:nA, :nA]
    e_spec_pk_050 = float(0.50 * np.sum(DA[:nA, :nA] * P_reg))
    e_legacy_spectator = float(e_hp + e_spec_pk_050)
    err_legacy_spectator = float(e_legacy_spectator - e_det)

    return {
        "R_bohr": float(r_bohr),
        "E_det": e_det,
        "E_HP": e_hp,
        "E_intra_A": e_intra_a,
        "E_intra_B": e_intra_b,
        "E_elst_exact": e_elst_exact,
        "E_coul_AB": e_coul_ab,
        "E_coul_AB_exact": e_coul_ab_exact,
        "E_coul_L0": e_coul_l0,
        "E_coul_Lge1": e_coul_lge1,
        "E_pauli_exact": e_pauli_exact,
        "dE_orth_1e": de_orth_1e,
        "dE_orth_J": de_orth_j,
        "E_K_inter_exact": e_k_inter_exact,
        "dE_K_intra": de_k_intra,
        "sum_rule_residual": float(sum_rule_residual),
        "err_tfexp_vs_L0": err_tfexp_vs_l0,
        "err_tfexp_vs_exact": err_tfexp_vs_exact,
        "err_coul_Lge1": float(-e_coul_lge1),
        "err_xpot2": err_xpot2,
        "err_rr_backproj": err_rr_backproj,
        "err_huzinaga": err_huzinaga,
        "err_pk_diag": err_pk_diag,
        "err_legacy_spectator_050": err_legacy_spectator,
        "E_spec_pk_050": e_spec_pk_050,
    }


def compute_crossover_radius(
    r_values: Sequence[float],
    errors: Sequence[float],
    threshold_ha: float,
) -> Optional[float]:
    """Return the smallest radius R_cut (Bohr) beyond which ``|error(R')| <= threshold_ha``
    for all ``R' >= R_cut``, using log-linear interpolation between bracketing grid points.

    Returns ``None`` if ``|error| > threshold_ha`` even at the largest R in ``r_values``,
    or ``float(r_values[0])`` if ``|error| <= threshold_ha`` across the entire grid.
    """
    r_arr = np.asarray(r_values, dtype=float)
    e_arr = np.abs(np.asarray(errors, dtype=float))
    order = np.argsort(r_arr)
    r_arr = r_arr[order]
    e_arr = e_arr[order]

    # Walk backwards from largest R to find last index exceeding threshold
    last_above = -1
    for i in range(len(r_arr) - 1, -1, -1):
        if e_arr[i] > threshold_ha:
            last_above = i
            break
    if last_above == -1:
        return float(r_arr[0])
    if last_above == len(r_arr) - 1:
        return None

    r0, r1 = float(r_arr[last_above]), float(r_arr[last_above + 1])
    e0, e1 = max(float(e_arr[last_above]), 1.0e-18), max(float(e_arr[last_above + 1]), 1.0e-18)
    # Log-linear interpolation: log(e) linear in R
    if e0 > threshold_ha > e1:
        frac = (math.log(e0) - math.log(threshold_ha)) / max(math.log(e0) - math.log(e1), 1.0e-15)
        return float(r0 + frac * (r1 - r0))
    return float(r1)


def scan_pair_r_curve(
    elem_a: str,
    elem_b: str,
    basis_name: str = "DZ",
    r_grid: Sequence[float] = DEFAULT_R_GRID,
    *,
    n_eta: int = 32,
    lmax: int = 16,
) -> Dict[str, Any]:
    """Evaluate all exact & model channels across ``r_grid`` and compute crossover radii
    R_cut(1.0 mHa) and R_cut(0.2 mHa) for every error channel."""
    st_a = solve_isolated_atom_uhf(elem_a, basis_name, (0.0, 0.0, 0.0), spin_flip=False)
    st_b = solve_isolated_atom_uhf(elem_b, basis_name, (0.0, 0.0, 0.0), spin_flip=True)

    points = [
        decompose_pair_channels(
            elem_a,
            elem_b,
            float(r),
            basis_name=basis_name,
            atom_a_state=st_a,
            atom_b_state=st_b,
            n_eta=n_eta,
            lmax=lmax,
        )
        for r in r_grid
    ]

    error_channels = (
        "err_tfexp_vs_L0",
        "err_tfexp_vs_exact",
        "err_coul_Lge1",
        "err_xpot2",
        "err_rr_backproj",
        "err_huzinaga",
        "err_pk_diag",
        "err_legacy_spectator_050",
    )
    r_vals = [p["R_bohr"] for p in points]
    r_cut_1mha: Dict[str, Optional[float]] = {}
    r_cut_02mha: Dict[str, Optional[float]] = {}
    for ch in error_channels:
        errs = [p[ch] for p in points]
        r_cut_1mha[ch] = compute_crossover_radius(r_vals, errs, 1.0e-3)
        r_cut_02mha[ch] = compute_crossover_radius(r_vals, errs, 2.0e-4)

    return {
        "pair": f"{elem_a}-{elem_b}",
        "elem_a": elem_a,
        "elem_b": elem_b,
        "basis": basis_name,
        "max_sum_rule_residual": float(max(p["sum_rule_residual"] for p in points)),
        "r_cut_1.0_mha": r_cut_1mha,
        "r_cut_0.2_mha": r_cut_02mha,
        "points": points,
    }
