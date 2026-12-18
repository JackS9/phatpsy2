"""
PHATPSY 2.0: Exact Closed-Form Two-Center Analytical Overlap & Electrostatic Kernels.

Implements the analytical two-center kernels of ``docs/development/env-model-exact-integrals-plan.md``:
eliminates numerical 3D grid integration for two-center overlaps S_{AE} / S_{E_i E_j}
and one-center active electrostatic potential blocks <chi_mu^A | V_es^E | chi_nu^A>
by coupling the exact analytical one-center STO Poisson expansion to the compiled
Fortran 2018 elliptical kernels in ``src/twocenter.f90`` (``compute_gensab``,
``compute_rotsab``, ``compute_genvab``).

Differentiability constraint (Plan §5 Decision 4 & §6):
Every operator constructed here is an explicit linear combination of the analytical
``compute_gensab`` / ``compute_rotsab`` / ``compute_genvab`` kernels, whose closed-form
nuclear derivative counterparts ``compute_d_gensab`` / ``compute_d_genvab`` already
exist in ``src/twocenter.f90``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

import _phatpsy_core as _core
from phatpsy.embedding import _gaunt_table
from phatpsy.two_center_integrals import STO

_FORT_STATE_READY: bool = False


def _ensure_fortran_state() -> None:
    """Ensure ``_phatpsy_core.state`` factorial/binomial/EXPMIN tables are initialized."""
    global _FORT_STATE_READY
    if not _FORT_STATE_READY:
        _core.state.init_block_data_and_defaults()
        _FORT_STATE_READY = True


def _live_rootpi_scale() -> float:
    """Return ``sqrt(pi) / ROOTPI_live`` by evaluating the exact closed-form 1s
    Coulomb integral ``<1s(zeta=1) | 1/r_B | 1s(zeta=1)> = (1 - (1+R)e^{-2R}) / R``
    through ``compute_genvab``. Automatically adapts whether Fortran ``state%ROOTPI``
    is at its initial 7-digit default (1.7724539) or full 64-bit sqrt(pi) after SCF."""
    r_cal = 10.0
    exact_val = (1.0 - (1.0 + r_cal) * math.exp(-2.0 * r_cal)) / r_cal
    n1 = np.array([1], dtype=np.int32)
    l0 = np.array([0], dtype=np.int32)
    z1 = np.array([1.0], dtype=np.float64)
    a1 = np.array([2.0], dtype=np.float64)  # norm of 1s(zeta=1): sqrt(2^3 / 2!) = 2.0
    v0 = np.array([0.0], dtype=np.float64)
    val = float(_core.twocenter.compute_genvab(1, n1, l0, z1, r_cal, l0, l0, v0, a1, 1)[0, 0])
    return exact_val / val


def _pair_geometry(
    center_a: Sequence[float],
    center_b: Sequence[float],
) -> Tuple[float, float, float]:
    """Return ``(rab, alpha, beta)`` matching Fortran ``rbeta2`` for vector ``cB - cA``."""
    dx = float(center_b[0]) - float(center_a[0])
    dy = float(center_b[1]) - float(center_a[1])
    dz = float(center_b[2]) - float(center_a[2])
    rxy = math.hypot(dx, dy)
    rab = math.hypot(rxy, dz)
    if rab == 0.0:
        return 0.0, 0.0, 0.0
    beta = math.atan2(rxy, dz)
    alpha = math.atan2(dy, dx) if rxy > 0.0 else 0.0
    return rab, alpha, beta


def _build_shell_map(
    basis: Sequence[STO],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Group arbitrary STOs on a single center into complete ``(n, l, zeta)`` shells
    in Fortran ``m = -l .. +l`` order, returning ``(n_arr, l_arr, eta_arr, anorm_arr,
    msto_full, idx_map)`` where ``idx_map[i]`` gives the index of ``basis[i]`` in the
    expanded shell array."""
    shells: List[Tuple[int, int, float, float]] = []
    shell_to_offset: Dict[Tuple[int, int, float], int] = {}
    offset = 0
    idx_map = np.empty(len(basis), dtype=np.int64)

    for i, f in enumerate(basis):
        key = (int(f.n), int(f.l), round(float(f.zeta), 14))
        if key not in shell_to_offset:
            shell_to_offset[key] = offset
            shells.append((int(f.n), int(f.l), float(f.zeta), float(f.norm())))
            offset += 2 * int(f.l) + 1
        base_off = shell_to_offset[key]
        idx_map[i] = base_off + (int(f.m) + int(f.l))

    n_arr = np.array([s[0] for s in shells], dtype=np.int32)
    l_arr = np.array([s[1] for s in shells], dtype=np.int32)
    eta_arr = np.array([s[2] for s in shells], dtype=np.float64)
    anorm_arr = np.array([s[3] for s in shells], dtype=np.float64)
    return n_arr, l_arr, eta_arr, anorm_arr, offset, idx_map


def _unpack_lower_triangle(vec: np.ndarray, n: int) -> np.ndarray:
    """Unpack a Fortran lower-triangular packed vector of length ``n*(n+1)//2``
    into a symmetric ``(n, n)`` matrix."""
    mat = np.zeros((n, n), dtype=float)
    tril_i, tril_j = np.tril_indices(n)
    mat[tril_i, tril_j] = vec
    mat[tril_j, tril_i] = vec
    return mat


def analytical_two_center_overlap(
    basis_a: Sequence[STO],
    basis_b: Sequence[STO],
) -> np.ndarray:
    """Exact analytical two-center overlap matrix ``S[mu, nu] = <chi_mu^A | chi_nu^B>``
    between two single-center STO bases at arbitrary 3D coordinates.

    Uses compiled Fortran ``compute_gensab`` + ``compute_rotsab`` for ``R > 0``
    and exact closed-form one-center radial integrals when ``R == 0``.
    """
    nA = len(basis_a)
    nB = len(basis_b)
    if nA == 0 or nB == 0:
        return np.zeros((nA, nB), dtype=float)

    cA = basis_a[0].center
    cB = basis_b[0].center
    rab, alpha, beta = _pair_geometry(cA, cB)

    if rab < 1.0e-12:
        S = np.zeros((nA, nB), dtype=float)
        for i, f1 in enumerate(basis_a):
            for j, f2 in enumerate(basis_b):
                if f1.l == f2.l and f1.m == f2.m:
                    nsum = f1.n + f2.n
                    S[i, j] = (
                        f1.norm()
                        * f2.norm()
                        * math.factorial(nsum)
                        / ((f1.zeta + f2.zeta) ** (nsum + 1))
                    )
        return S

    _ensure_fortran_state()
    na, la, ea, an, msto_a, map_a = _build_shell_map(basis_a)
    nb, lb, eb, bn, msto_b, map_b = _build_shell_map(basis_b)
    llmxp1 = int(2 * max(int(la.max()), int(lb.max())) + 1)

    ov = _core.twocenter.compute_gensab(llmxp1, na, la, ea, an, nb, lb, eb, bn, rab)
    S_full = _core.twocenter.compute_rotsab(llmxp1, msto_a, la, msto_b, lb, ov, alpha, beta)
    return np.ascontiguousarray(S_full[np.ix_(map_a, map_b)], dtype=float)


def analytical_genvab_terms(
    basis_a: Sequence[STO],
    center_b: Sequence[float],
    lv: Sequence[int],
    mv: Sequence[int],
    vexp: Sequence[float],
) -> np.ndarray:
    """Evaluate exact analytical two-center one-center-density potential integrals via
    Fortran ``compute_genvab`` for arbitrary 3D ``center_b != center_a``.

    Returns an array of shape ``(len(lv), len(basis_a), len(basis_a))`` where slice ``k`` is:
      - for ``lv[k] >= 0``: ``<chi_mu^A | r_B^{lv[k] - 1} exp(-vexp[k] * r_B) | chi_nu^A>``
      - for ``lv[k] < 0`` (``L = -lv[k]``):
        ``<chi_mu^A | r_B^L exp(-vexp[k] * r_B) S_{L, mv[k]}(r_hat_B) | chi_nu^A>``
        with orthonormal Condon-Shortley real spherical harmonics ``S_{L, M}``.
    """
    nA = len(basis_a)
    nterm = len(lv)
    if nA == 0 or nterm == 0:
        return np.zeros((nterm, nA, nA), dtype=float)

    cA = basis_a[0].center
    rab, alpha, beta = _pair_geometry(cA, center_b)
    if rab < 1.0e-12:
        raise ValueError("analytical_genvab_terms requires distinct centers (rab > 0).")

    _ensure_fortran_state()
    na, la, ea, an, msto_a, map_a = _build_shell_map(basis_a)
    m2sto = msto_a * (msto_a + 1) // 2

    lv_arr = np.asarray(lv, dtype=np.int32)
    mv_arr = np.asarray(mv, dtype=np.int32)
    vexp_arr = np.asarray(vexp, dtype=np.float64)

    stvab = _core.twocenter.compute_genvab(
        m2sto, na, la, ea, rab, lv_arr, mv_arr, vexp_arr, an, 1, alpha=alpha, beta=beta
    )

    rootpi_scale = _live_rootpi_scale()
    out = np.empty((nterm, nA, nA), dtype=float)
    for k in range(nterm):
        mat_full = _unpack_lower_triangle(stvab[:, k], msto_a)
        if int(lv_arr[k]) >= 0:
            scale = rootpi_scale
        else:
            # Fortran genvab carries an extra 2*ROOTPI factor for lv < 0 harmonics
            scale = rootpi_scale / (2.0 * math.sqrt(math.pi))
        out[k] = scale * mat_full[np.ix_(map_a, map_a)]
    return out


def analytical_genvab_matrix(
    basis_a: Sequence[STO],
    center_b: Sequence[float],
    lv: Sequence[int],
    mv: Sequence[int],
    vexp: Sequence[float],
    coefs: Sequence[float],
) -> np.ndarray:
    """Linear combination ``sum_k coefs[k] * analytical_genvab_terms(...)[k]``."""
    terms = analytical_genvab_terms(basis_a, center_b, lv, mv, vexp)
    c = np.asarray(coefs, dtype=float)
    return np.tensordot(c, terms, axes=(0, 0))


def exact_l0_poisson_expansion(
    basis_e: Sequence[STO],
    D_e: np.ndarray,
    z_nuc_e: float,
    *,
    tol: float = 1.0e-15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the exact analytical spherical (L=0) electrostatic potential expansion
    of an environment atom's nucleus ``z_nuc_e`` and one-center STO density ``D_e``:

        V_{es, L=0}^E(r) = -Z_E / r + V_{Coul, L=0}^E(r)
                         = sum_k coefs[k] * r^{lv[k] - 1} * exp(-vexp[k] * r)

    Returns ``(lv, mv, vexp, coefs)`` ready for :func:`analytical_genvab_matrix`.
    Zero quadrature, zero fitting, exact nuclear cusp and Poisson charge conservation.
    """
    nE = len(basis_e)
    # Accumulate coefficients keyed by (lv_power, rounded_zeta)
    acc: Dict[Tuple[int, float], float] = {}
    q_el = 0.0

    for mu in range(nE):
        f1 = basis_e[mu]
        for nu in range(mu + 1):
            f2 = basis_e[nu]
            if f1.l != f2.l or f1.m != f2.m:
                continue
            w = float(D_e[mu, nu]) if mu == nu else float(D_e[mu, nu] + D_e[nu, mu])
            if abs(w) < tol:
                continue
            N = int(f1.n) + int(f2.n)
            zeta = float(f1.zeta) + float(f2.zeta)
            z_key = round(zeta, 12)
            pref = w * f1.norm() * f2.norm()

            # Asymptotic 1/r term: +pref * N! / zeta^(N+1) == w * S_{mu,nu}^E
            s_mn = pref * math.factorial(N) / (zeta ** (N + 1))
            q_el += s_mn

            # Screened Slater-Yukawa terms:
            #   j = 0:         -pref * N! / zeta^(N+1) * r^{-1} e^{-zeta r}
            #   j = 1 .. N-1:  -pref * (N-1)! * (N - j) / (j! * zeta^(N+1-j)) * r^{j-1} e^{-zeta r}
            acc[(0, z_key)] = acc.get((0, z_key), 0.0) - s_mn
            f_nm1 = float(math.factorial(N - 1))
            for j in range(1, N):
                c_j = -pref * f_nm1 * float(N - j) / (float(math.factorial(j)) * (zeta ** (N + 1 - j)))
                acc[(j, z_key)] = acc.get((j, z_key), 0.0) + c_j

    # Net asymptotic 1/r term: -(Z_E - N_el) / r  (lv=0, vexp=0.0)
    c_asymp = q_el - float(z_nuc_e)

    lv_list: List[int] = []
    mv_list: List[int] = []
    vexp_list: List[float] = []
    coef_list: List[float] = []

    if abs(c_asymp) > max(tol, 1.0e-12):
        lv_list.append(0)
        mv_list.append(0)
        vexp_list.append(0.0)
        coef_list.append(c_asymp)

    for (p_k, z_key), ck in sorted(acc.items()):
        if abs(ck) > tol:
            lv_list.append(int(p_k))
            mv_list.append(0)
            vexp_list.append(float(z_key))
            coef_list.append(float(ck))

    return (
        np.array(lv_list, dtype=np.int32),
        np.array(mv_list, dtype=np.int32),
        np.array(vexp_list, dtype=np.float64),
        np.array(coef_list, dtype=np.float64),
    )


def analytical_l0_electrostatic_matrix(
    basis_a: Sequence[STO],
    basis_e: Sequence[STO],
    D_e: np.ndarray,
    z_nuc_e: float,
) -> np.ndarray:
    """Exact analytical one-center active matrix elements of the spherical (L=0)
    electrostatic potential of environment atom E:

        V_{mu,nu}^{A <- E, L=0} = <chi_mu^A | -Z_E / r_E + V_{Coul, L=0}^E(r_E) | chi_nu^A>

    Computed strictly via ``compute_genvab`` with zero quadrature and zero fitting.
    """
    lv, mv, vexp, coefs = exact_l0_poisson_expansion(basis_e, D_e, z_nuc_e)
    if len(lv) == 0:
        return np.zeros((len(basis_a), len(basis_a)), dtype=float)
    return analytical_genvab_matrix(basis_a, basis_e[0].center, lv, mv, vexp, coefs)


def analytical_model_potential_matrix(
    basis_a: Sequence[STO],
    center_e: Sequence[float],
    vexp: Sequence[float],
    vcoef: Sequence[float],
) -> np.ndarray:
    """Exact analytical one-center active matrix elements of a Yukawa/Coulomb
    screening potential ``V_mod(r_E) = -sum_k vcoef[k] * exp(-vexp[k] * r_E) / r_E``
    via Fortran ``compute_genvab`` (``lv = 0``, ``mv = 0``)."""
    n_t = len(vexp)
    if n_t == 0:
        return np.zeros((len(basis_a), len(basis_a)), dtype=float)
    lv = np.zeros(n_t, dtype=np.int32)
    mv = np.zeros(n_t, dtype=np.int32)
    coefs = -np.asarray(vcoef, dtype=float)
    return analytical_genvab_matrix(basis_a, center_e, lv, mv, vexp, coefs)


def analytical_screened_multipole_matrix(
    basis_a: Sequence[STO],
    center_e: Sequence[float],
    L: int,
    M: int,
    zeta: float,
) -> np.ndarray:
    """Exact analytical matrix elements ``<chi_mu^A | r_E^L exp(-zeta * r_E) S_{L,M}(r_hat_E) | chi_nu^A>``
    via Fortran ``compute_genvab`` (``lv = -L``, ``mv = M``) for ``L >= 1``."""
    if L < 1 or abs(M) > L:
        raise ValueError(f"Expected L >= 1 and |M| <= L, got L={L}, M={M}.")
    terms = analytical_genvab_terms(basis_a, center_e, [-int(L)], [int(M)], [float(zeta)])
    return terms[0]


def analytical_multipole_moments(
    basis_e: Sequence[STO],
    D_e: np.ndarray,
    lmax: int = 2,
) -> Dict[Tuple[int, int], float]:
    """Exact real spherical multipole moments of one-center STO density ``D_e``:

        Q_{L,M}^E = int rho_E(r') (r')^L S_{L,M}(r'_hat) d^3r'

    Returned as a dict mapping ``(L, M) -> Q_{L,M}^E`` for ``0 <= L <= lmax``.
    In the non-overlapping far field, the electronic electrostatic potential is
    ``V_{Coul}^E(r) = sum_{L,M} (4*pi / (2L+1)) * Q_{L,M}^E * S_{L,M}(r_hat) / r^{L+1}``.
    """
    lmax_orb = max((f.l for f in basis_e), default=0)
    gaunt = _gaunt_table(lmax_orb)
    moments: Dict[Tuple[int, int], float] = {
        (L, M): 0.0 for L in range(lmax + 1) for M in range(-L, L + 1)
    }
    nE = len(basis_e)
    for mu in range(nE):
        f1 = basis_e[mu]
        for nu in range(mu + 1):
            w = float(D_e[mu, nu]) if mu == nu else float(D_e[mu, nu] + D_e[nu, mu])
            if abs(w) < 1.0e-15:
                continue
            f2 = basis_e[nu]
            N = int(f1.n) + int(f2.n)
            zeta = float(f1.zeta) + float(f2.zeta)
            pref = w * f1.norm() * f2.norm()
            L_hi = min(lmax, f1.l + f2.l)
            for L in range(abs(f1.l - f2.l), L_hi + 1):
                if (f1.l + f2.l + L) % 2 != 0:
                    continue
                rad_int = math.factorial(N + L) / (zeta ** (N + L + 1))
                for M in range(-L, L + 1):
                    g = gaunt.get((f1.l, f1.m, f2.l, f2.m, L, M), 0.0)
                    if g != 0.0:
                        moments[(L, M)] += pref * rad_int * g
    return moments
