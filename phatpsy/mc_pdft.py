"""Multi-Configuration Pair-Density Functional Theory (MC-PDFT) on localized VB wavefunctions.

Implements post-VB MC-PDFT per ``docs/development/mc-pdft-design-note.md``:

- **Zero PySCF in the production path (Rulings 3 & 5):** The spin-polarized PW92+PBE
  exchange-correlation kernel, Becke-partitioned Treutler-Ahlrichs x Lebedev molecular
  quadrature grid (via ``scipy.integrate.lebedev_rule``), and STO-6G AO value/gradient
  evaluator are all implemented internally in pure NumPy/SciPy. PySCF (``libxc``,
  ``gen_grid``, ``eval_ao``) is never imported or called here; it is used solely as an
  independent test oracle in ``tests/test_mc_pdft.py``.
- **Basis-agnostic AO evaluator interface (Ruling 5):** ``AOBasisEvaluator`` decouples
  the functional and energy assembly from the basis representation so true-STO point
  evaluation (``phatpsy.volumetric.evaluate_real_sto``) can drop in directly once the
  wavefunction is natively in true STOs.
- **Published functionals only, zero refitting (Anti-Circularity):**
  - ``tPBE`` (Li Manni et al., J. Chem. Theory Comput. 2014, 10, 3669-3680)
  - ``ftPBE`` (Carlson, Truhlar, Gagliardi, J. Chem. Theory Comput. 2015, 11, 4077-4085)
- **Both embedded-slab options implemented (Ruling 2):**
  - ``s1``: Full-cluster bare-nucleus MC-PDFT (reconstructs ``D_tot = D_env + D_act``).
  - ``s2``: Frozen-density ``Delta E_ot`` subsystem embedding.
- **Spatial interpretability (§6):** Exports on-top ratio ``R(r) = 4*Pi(r)/rho(r)^2``
  and local on-top energy density ``rho(r)*eps_ot(r)`` via ``VolumetricGrid.to_cube``.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.integrate import lebedev_rule
from scipy.special import gamma as sp_gamma

from phatpsy.multicenter_integrals import stewart_sto_expansion

try:
    import _phatpsy_core as _fci_ext
    _FCI_KERNEL = getattr(_fci_ext, "fci_kernel", None)
except Exception:
    _FCI_KERNEL = None

# ---------------------------------------------------------------------------
# Physical & published functional constants (atomic units; zero fitted params)
# ---------------------------------------------------------------------------
PI = math.pi
CX_LDA = 0.75 * (3.0 / PI) ** (1.0 / 3.0)

# Perdew-Burke-Ernzerhof (1996) PRL 77, 3865
KAPPA_PBE = 0.804
MU_PBE = 0.2195149727645171
BETA_PBE_C = 0.06672455060314922  # exact 0.066725 in PBE96 (Libxc uses 0.06672455060314922)
GAMMA_PBE_C = (1.0 - math.log(2.0)) / (PI * PI)  # 0.031090690869654895

# Perdew-Wang (1992) PRB 45, 13244 Table I (unpolarized 0, ferromagnetic 1, spin stiffness a)
_PW92_0 = (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
_PW92_1 = (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
_PW92_A = (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
_PW92_F20 = 1.709920934161365617563962776245  # 4 / (9 * (2^(1/3) - 1))

# Carlson, Truhlar, Gagliardi (2015) JCTC 11, 4077 ftPBE quintic switching constants
FTPBE_R0 = 0.90
FTPBE_R1 = 1.15
FTPBE_A = -475.60656009
FTPBE_B = -379.47331922
FTPBE_C = -85.38149682

VALID_FUNCTIONALS = ("tpbe", "ftpbe")
VALID_SLAB_MODES = ("s1", "s2")
VALID_GRID_PRUNE = ("nwchem_prune", "none")
VALID_RADII_ADJUST = ("treutler", "becke", "none")

# Bragg-Slater atomic radii in Bohr (Slater 1964; matches Treutler-Ahlrichs 1995 / PySCF)
# Index 0 is dummy; Z = 1..36 covered (and fallback 3.0 Bohr beyond Z=36)
_BRAGG_SLATER_ANG = (
    0.00,
    0.35, 0.35,  # H, He
    1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.50,  # Li..Ne
    1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.00,  # Na..Ar
    2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35,  # K..Zn
    1.30, 1.25, 1.15, 1.15, 1.15, 1.15,  # Ga..Kr
)
_ANG_TO_BOHR = 1.0 / 0.529177210903
BRAGG_SLATER_BOHR = tuple(r * _ANG_TO_BOHR for r in _BRAGG_SLATER_ANG)

# Treutler-Ahlrichs (1995) radial scaling factor xi_A (in Bohr; Table I of JCP 102, 346)
# PySCF uses Bragg-Slater radii * 0.5 for H and Bragg-Slater for others; exact Treutler M4 xi_A:
def _treutler_xi(z: int) -> float:
    r = BRAGG_SLATER_BOHR[z] if 1 <= z < len(BRAGG_SLATER_BOHR) else 3.0
    return 0.5 * r if z == 1 else r


# Grid level -> (n_radial_H, n_radial_row2, n_radial_row3, n_radial_row4, lebedev_order)
# Lebedev orders match scipy.integrate.lebedev_rule:
#   order 17 -> 110 pts, 23 -> 194 pts, 29 -> 302 pts, 35 -> 434 pts, 41 -> 590 pts, 47 -> 770 pts
_GRID_LEVEL_TABLE: Dict[int, Tuple[int, int, int, int, int]] = {
    1: (30, 40, 50, 55, 17),
    2: (40, 50, 60, 65, 23),
    3: (50, 60, 75, 80, 29),
    4: (60, 75, 90, 95, 35),
    5: (75, 90, 105, 115, 41),
}

# NWChem-style angular pruning radial-shell breakpoints (in fractions of Bragg-Slater radius)
# and corresponding reduced Lebedev orders (strictly <= max_order)
_NWCHEM_ALPHA_ROW1 = (0.25, 0.50, 1.00, 4.50)
_NWCHEM_ALPHA_ROW2 = (0.1667, 0.50, 0.90, 3.50)
_NWCHEM_ALPHA_ROW3 = (0.10, 0.40, 0.80, 2.50)
_LEBEDEV_ORDER_LADDER = (11, 15, 17, 23, 29, 35, 41, 47)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Spin-Polarized PW92 + PBE Kernel (Ruling 3 — Zero PySCF)
# ---------------------------------------------------------------------------

def _pw92_g(rs: np.ndarray, params: Tuple[float, ...]) -> np.ndarray:
    """PW92 G(r_s; A, alpha1, beta1..4) auxiliary function."""
    A, a1, b1, b2, b3, b4 = params
    rs_sqrt = np.sqrt(rs)
    q = 2.0 * A * (b1 * rs_sqrt + b2 * rs + b3 * rs * rs_sqrt + b4 * rs * rs)
    return -2.0 * A * (1.0 + a1 * rs) * np.log(1.0 + 1.0 / q)


def eval_pw92_correlation_spin(
    rho: np.ndarray,
    zeta: np.ndarray,
    *,
    rho_floor: float = 1.0e-15,
) -> np.ndarray:
    """Spin-polarized Perdew-Wang 92 LDA correlation energy per electron eps_c(rho, zeta)."""
    rho_arr = np.asarray(rho, dtype=np.float64)
    zeta_arr = np.clip(np.asarray(zeta, dtype=np.float64), -1.0, 1.0)
    mask = rho_arr > rho_floor
    rho_eff = np.maximum(rho_arr, rho_floor)

    rs = (3.0 / (4.0 * PI * rho_eff)) ** (1.0 / 3.0)
    ec0 = _pw92_g(rs, _PW92_0)
    ec1 = _pw92_g(rs, _PW92_1)
    ac = -_pw92_g(rs, _PW92_A)

    f_zeta = ((1.0 + zeta_arr) ** (4.0 / 3.0) + (1.0 - zeta_arr) ** (4.0 / 3.0) - 2.0) / (
        2.0 ** (4.0 / 3.0) - 2.0
    )
    z4 = zeta_arr ** 4
    ec = ec0 + ac * f_zeta * (1.0 - z4) / _PW92_F20 + (ec1 - ec0) * f_zeta * z4
    return np.where(mask, ec, 0.0)


def _pbe_exchange_unpol_eps(rho: np.ndarray, grad_norm: np.ndarray, rho_floor: float) -> np.ndarray:
    """Spin-unpolarized PBE exchange energy per electron eps_x(rho, |grad rho|)."""
    mask = rho > rho_floor
    rho_eff = np.maximum(rho, rho_floor)
    eps_lda = -CX_LDA * (rho_eff ** (1.0 / 3.0))
    kf = (3.0 * PI * PI * rho_eff) ** (1.0 / 3.0)
    s = np.where(mask, grad_norm / (2.0 * kf * rho_eff), 0.0)
    fx = 1.0 + KAPPA_PBE - KAPPA_PBE / (1.0 + MU_PBE * s * s / KAPPA_PBE)
    return np.where(mask, eps_lda * fx, 0.0)


def eval_pbe_xc_spin(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    *,
    rho_floor: float = 1.0e-15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy spin-polarized PBE exchange-correlation energy per electron (eps_x, eps_c).

    Parameters:
        rho_a: Alpha spin density (N,) in Bohr^-3.
        rho_b: Beta spin density (N,) in Bohr^-3.
        grad_a: Alpha spin density Cartesian gradient (3, N) in Bohr^-4.
        grad_b: Beta spin density Cartesian gradient (3, N) in Bohr^-4.
        rho_floor: Density floor below which energy density is zeroed.

    Returns:
        ``(eps_x, eps_c)`` arrays of shape ``(N,)`` in Hartree per electron, so total
        XC energy is ``sum(weights * (rho_a + rho_b) * (eps_x + eps_c))``.
    """
    ra = np.maximum(np.asarray(rho_a, dtype=np.float64), 0.0)
    rb = np.maximum(np.asarray(rho_b, dtype=np.float64), 0.0)
    rho = ra + rb
    mask = rho > rho_floor
    rho_eff = np.maximum(rho, rho_floor)

    ga_norm = np.linalg.norm(np.asarray(grad_a, dtype=np.float64), axis=0)
    gb_norm = np.linalg.norm(np.asarray(grad_b, dtype=np.float64), axis=0)
    g_tot = np.asarray(grad_a, dtype=np.float64) + np.asarray(grad_b, dtype=np.float64)
    g_tot_norm = np.linalg.norm(g_tot, axis=0)

    # Exact spin-scaling relation for exchange:
    # E_x[ra, rb] = 0.5 * E_x[2*ra] + 0.5 * E_x[2*rb]
    # => rho * eps_x = ra * eps_x_unpol(2*ra, 2*|ga|) + rb * eps_x_unpol(2*rb, 2*|gb|)
    ex_a = _pbe_exchange_unpol_eps(2.0 * ra, 2.0 * ga_norm, rho_floor)
    ex_b = _pbe_exchange_unpol_eps(2.0 * rb, 2.0 * gb_norm, rho_floor)
    eps_x = np.where(mask, (ra * ex_a + rb * ex_b) / rho_eff, 0.0)

    # Spin-polarized PBE correlation (Perdew-Burke-Ernzerhof 1996 Eqs. 7-8)
    zeta = np.where(mask, np.clip((ra - rb) / rho_eff, -1.0, 1.0), 0.0)
    ec_unif = eval_pw92_correlation_spin(rho_eff, zeta, rho_floor=rho_floor)

    phi = 0.5 * ((1.0 + zeta) ** (2.0 / 3.0) + (1.0 - zeta) ** (2.0 / 3.0))
    phi3 = phi ** 3
    kf = (3.0 * PI * PI * rho_eff) ** (1.0 / 3.0)
    ks = np.sqrt(4.0 * kf / PI)
    t = np.where(mask, g_tot_norm / (2.0 * phi * ks * rho_eff), 0.0)

    # Stable computation of exp(-ec_unif / (gamma * phi^3)) - 1 via expm1
    x_exp = -ec_unif / (GAMMA_PBE_C * phi3)
    # Guard against overflow in extreme low-density tails
    x_exp_clipped = np.clip(x_exp, -500.0, 500.0)
    denom_a = np.expm1(x_exp_clipped)
    a_param = np.where(
        mask & (denom_a > 1.0e-30),
        (BETA_PBE_C / GAMMA_PBE_C) / np.maximum(denom_a, 1.0e-30),
        0.0,
    )
    at2 = a_param * t * t
    num_h = 1.0 + at2
    den_h = 1.0 + at2 + at2 * at2
    h_val = GAMMA_PBE_C * phi3 * np.log1p((BETA_PBE_C / GAMMA_PBE_C) * (t * t) * (num_h / den_h))
    eps_c = np.where(mask, ec_unif + h_val, 0.0)

    return eps_x, eps_c


# ---------------------------------------------------------------------------
# 2. Published On-Top Translations: tPBE (2014) and ftPBE (2015)
# ---------------------------------------------------------------------------

def eval_ontop_xc(
    rho: np.ndarray,
    grad_rho: np.ndarray,
    pi_val: np.ndarray,
    grad_pi: Optional[np.ndarray] = None,
    *,
    functional: str = "tpbe",
    rho_floor: float = 1.0e-12,
) -> Dict[str, np.ndarray]:
    """Evaluate published tPBE or ftPBE on-top XC energy density per electron.

    Returns dict with ``eps_x``, ``eps_c``, ``eps_ot``, ``R``, ``zeta_tilde``.
    """
    func = functional.lower()
    if func not in VALID_FUNCTIONALS:
        raise ValueError(f"Unknown MC-PDFT functional {functional!r}; choose from {VALID_FUNCTIONALS}")

    rho_arr = np.asarray(rho, dtype=np.float64)
    grad_rho_arr = np.asarray(grad_rho, dtype=np.float64)  # (3, N)
    pi_clamped = np.maximum(np.asarray(pi_val, dtype=np.float64), 0.0)

    mask = rho_arr > rho_floor
    rho_eff = np.maximum(rho_arr, rho_floor)
    R = np.where(mask, (4.0 * pi_clamped) / (rho_eff * rho_eff), 1.0)

    if func == "tpbe":
        # Li Manni et al. (2014) JCTC 10, 3669
        zeta_t = np.where(mask & (R < 1.0), np.sqrt(np.maximum(1.0 - R, 0.0)), 0.0)
        ra = 0.5 * rho_arr * (1.0 + zeta_t)
        rb = 0.5 * rho_arr * (1.0 - zeta_t)
        ga = 0.5 * grad_rho_arr * (1.0 + zeta_t)[None, :]
        gb = 0.5 * grad_rho_arr * (1.0 - zeta_t)[None, :]
    else:
        # Carlson, Truhlar, Gagliardi (2015) JCTC 11, 4077 (ftPBE)
        if grad_pi is None:
            raise ValueError("ftPBE requires grad_pi")
        grad_pi_arr = np.asarray(grad_pi, dtype=np.float64)  # (3, N)
        # grad R = (4 * grad_pi / rho^2) - (2 * R * grad_rho / rho)
        grad_R = np.where(
            mask[None, :],
            (4.0 * grad_pi_arr) / (rho_eff[None, :] ** 2)
            - (2.0 * R[None, :] * grad_rho_arr) / rho_eff[None, :],
            0.0,
        )

        # Piecewise C^2 zeta_ft(R) and d(zeta_ft)/dR on [R0=0.90, R1=1.15]
        low = mask & (R < FTPBE_R0)
        mid = mask & (R >= FTPBE_R0) & (R <= FTPBE_R1)
        dR = R - FTPBE_R1

        zeta_low = np.sqrt(np.maximum(1.0 - np.minimum(R, FTPBE_R0), 0.0))
        dz_dR_low = -0.5 / np.maximum(zeta_low, 1.0e-12)

        zeta_mid = FTPBE_A * (dR ** 5) + FTPBE_B * (dR ** 4) + FTPBE_C * (dR ** 3)
        dz_dR_mid = 5.0 * FTPBE_A * (dR ** 4) + 4.0 * FTPBE_B * (dR ** 3) + 3.0 * FTPBE_C * (dR ** 2)

        zeta_t = np.where(low, zeta_low, np.where(mid, zeta_mid, 0.0))
        dz_dR = np.where(low, dz_dR_low, np.where(mid, dz_dR_mid, 0.0))
        grad_zeta = dz_dR[None, :] * grad_R

        ra = 0.5 * rho_arr * (1.0 + zeta_t)
        rb = 0.5 * rho_arr * (1.0 - zeta_t)
        ga = 0.5 * grad_rho_arr * (1.0 + zeta_t)[None, :] + 0.5 * rho_arr[None, :] * grad_zeta
        gb = 0.5 * grad_rho_arr * (1.0 - zeta_t)[None, :] - 0.5 * rho_arr[None, :] * grad_zeta

    eps_x, eps_c = eval_pbe_xc_spin(ra, rb, ga, gb, rho_floor=rho_floor)
    eps_x = np.where(mask, eps_x, 0.0)
    eps_c = np.where(mask, eps_c, 0.0)
    return {
        "eps_x": eps_x,
        "eps_c": eps_c,
        "eps_ot": eps_x + eps_c,
        "R": R,
        "zeta_tilde": zeta_t,
    }


# ---------------------------------------------------------------------------
# 3. Internal Becke-Partitioned Treutler-Ahlrichs x Lebedev Grid (Ruling 5)
# ---------------------------------------------------------------------------

def _treutler_ahlrichs_radial(n_rad: int, xi: float) -> Tuple[np.ndarray, np.ndarray]:
    """Treutler-Ahlrichs (1995) M4 radial grid (alpha = 0.6) on [0, inf) with r^2 included in weights."""
    i = np.arange(1, n_rad + 1, dtype=np.float64)
    # Gauss-Chebyshev nodes of the second kind on (-1, 1)
    theta = i * PI / (n_rad + 1.0)
    x = np.cos(theta)
    # Weight for Chebyshev substitution: dx = -sin(theta) dtheta, dtheta = pi / (n+1)
    w_x = (PI / (n_rad + 1.0)) * np.sin(theta)

    # M4 mapping: r(x) = (xi / ln 2) * (1 + x)^0.6 * ln(2 / (1 - x))
    alpha = 0.6
    inv_ln2 = 1.0 / math.log(2.0)
    one_p_x = 1.0 + x
    one_m_x = 1.0 - x
    ln_term = np.log(2.0 / one_m_x)
    r = (xi * inv_ln2) * (one_p_x ** alpha) * ln_term
    dr_dx = (xi * inv_ln2) * (
        alpha * (one_p_x ** (alpha - 1.0)) * ln_term
        + (one_p_x ** alpha) / one_m_x
    )
    # Spherical volume element r^2 dr (angular 4*pi comes from Lebedev weights summing to 4*pi)
    w_rad = w_x * dr_dx * (r * r)
    return r, w_rad


def _nwchem_pruned_order(r_val: float, z: int, max_order: int) -> int:
    """NWChem-style angular pruning: reduce Lebedev order near core and far tail."""
    r_bs = BRAGG_SLATER_BOHR[z] if 1 <= z < len(BRAGG_SLATER_BOHR) else 3.0
    if z <= 2:
        br = _NWCHEM_ALPHA_ROW1
    elif z <= 10:
        br = _NWCHEM_ALPHA_ROW2
    else:
        br = _NWCHEM_ALPHA_ROW3

    idx_max = _LEBEDEV_ORDER_LADDER.index(max_order) if max_order in _LEBEDEV_ORDER_LADDER else len(_LEBEDEV_ORDER_LADDER) - 1
    if r_val < br[0] * r_bs:
        idx = max(0, idx_max - 3)
    elif r_val < br[1] * r_bs:
        idx = max(0, idx_max - 2)
    elif r_val < br[2] * r_bs:
        idx = max(0, idx_max - 1)
    elif r_val < br[3] * r_bs:
        idx = idx_max
    else:
        idx = max(0, idx_max - 1)
    return _LEBEDEV_ORDER_LADDER[idx]


def _becke_weights_batch(
    coords: np.ndarray,
    atom_xyz: np.ndarray,
    atom_z: Sequence[int],
    owner_idx: int,
    radii_adjust: str,
) -> np.ndarray:
    """Becke (1988) nuclear partitioning weight for points owned by atom ``owner_idx``."""
    n_atom = atom_xyz.shape[0]
    if n_atom == 1:
        return np.ones(coords.shape[0], dtype=np.float64)

    # Distances from all grid points to all atoms: (N_g, n_atom)
    diff = coords[:, None, :] - atom_xyz[None, :, :]
    r_ga = np.linalg.norm(diff, axis=2)  # (N_g, n_atom)

    # Interatomic distance matrix R_ab: (n_atom, n_atom)
    R_ab = np.linalg.norm(atom_xyz[:, None, :] - atom_xyz[None, :, :], axis=2)

    # Heteronuclear radius adjustment a_ab (Becke 1988 / Treutler-Ahlrichs 1995)
    radii = np.array(
        [BRAGG_SLATER_BOHR[z] if 1 <= z < len(BRAGG_SLATER_BOHR) else 3.0 for z in atom_z],
        dtype=np.float64,
    )
    a_mat = np.zeros((n_atom, n_atom), dtype=np.float64)
    if radii_adjust in ("treutler", "becke"):
        for a in range(n_atom):
            for b in range(n_atom):
                if a == b:
                    continue
                chi = radii[a] / radii[b]
                if radii_adjust == "treutler":
                    chi = math.sqrt(chi)
                u_ab = (chi - 1.0) / (chi + 1.0)
                a_ab = u_ab / (u_ab * u_ab - 1.0)
                a_mat[a, b] = max(-0.5, min(0.5, a_ab))

    # P_a(r) = prod_{b != a} s(nu_ab), with 3-step Becke smoothing s(mu) = 0.5*(1 - f3(mu))
    P = np.ones((coords.shape[0], n_atom), dtype=np.float64)
    for a in range(n_atom):
        for b in range(a + 1, n_atom):
            rab = R_ab[a, b]
            if rab < 1.0e-12:
                continue
            mu = (r_ga[:, a] - r_ga[:, b]) / rab
            if radii_adjust in ("treutler", "becke"):
                nu_ab = np.clip(mu + a_mat[a, b] * (1.0 - mu * mu), -1.0, 1.0)
                nu_ba = -nu_ab
            else:
                nu_ab = np.clip(mu, -1.0, 1.0)
                nu_ba = -nu_ab
            # 3 iterations of p(x) = 1.5*x - 0.5*x^3
            f = nu_ab
            for _ in range(3):
                f = 1.5 * f - 0.5 * (f ** 3)
            s_ab = 0.5 * (1.0 - f)
            s_ba = 0.5 * (1.0 + f)
            P[:, a] *= s_ab
            P[:, b] *= s_ba

    P_sum = np.sum(P, axis=1)
    return np.where(P_sum > 1.0e-30, P[:, owner_idx] / np.maximum(P_sum, 1.0e-30), 0.0)


@dataclass
class MolecularGrid:
    """Deterministic atom-centered Becke-Lebedev molecular quadrature grid."""
    coords: np.ndarray  # (N_g, 3) in Bohr
    weights: np.ndarray  # (N_g,) in Bohr^3
    grid_level: int
    grid_prune: str
    radii_adjust: str
    atom_indices: Optional[np.ndarray] = None  # (N_g,) owner atom index per point

    @property
    def n_points(self) -> int:
        return int(self.coords.shape[0])


def build_molecular_grid(
    atom_z: Sequence[int],
    atom_xyz: Sequence[Sequence[float]],
    *,
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    weight_cutoff: float = 1.0e-15,
) -> MolecularGrid:
    """Build an internal deterministic Becke-partitioned Treutler-Ahlrichs x Lebedev grid."""
    if grid_level not in _GRID_LEVEL_TABLE:
        raise ValueError(f"grid_level must be in {sorted(_GRID_LEVEL_TABLE)}, got {grid_level}")
    prune_norm = str(grid_prune).lower() if grid_prune is not None else "none"
    if prune_norm not in VALID_GRID_PRUNE:
        raise ValueError(f"grid_prune must be in {VALID_GRID_PRUNE}, got {grid_prune!r}")
    rad_norm = str(radii_adjust).lower() if radii_adjust is not None else "none"
    if rad_norm not in VALID_RADII_ADJUST:
        raise ValueError(f"radii_adjust must be in {VALID_RADII_ADJUST}, got {radii_adjust!r}")

    n_rad_h, n_rad_r2, n_rad_r3, n_rad_r4, max_leb_order = _GRID_LEVEL_TABLE[grid_level]
    xyz_arr = np.asarray(atom_xyz, dtype=np.float64)
    z_list = [int(round(float(z))) for z in atom_z]

    # Cache Lebedev rules by order
    leb_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_leb(order: int) -> Tuple[np.ndarray, np.ndarray]:
        if order not in leb_cache:
            pts, wts = lebedev_rule(order)
            # scipy.integrate.lebedev_rule returns pts (3, n_ang) and wts (n_ang,) summing to 4*pi
            leb_cache[order] = (np.asarray(pts.T, dtype=np.float64), np.asarray(wts, dtype=np.float64))
        return leb_cache[order]

    all_coords: List[np.ndarray] = []
    all_weights: List[np.ndarray] = []
    all_atom_indices: List[np.ndarray] = []

    for ia, z in enumerate(z_list):
        if z <= 2:
            n_rad = n_rad_h
        elif z <= 10:
            n_rad = n_rad_r2
        elif z <= 18:
            n_rad = n_rad_r3
        else:
            n_rad = n_rad_r4

        xi = _treutler_xi(z)
        r_nodes, w_rad = _treutler_ahlrichs_radial(n_rad, xi)
        center = xyz_arr[ia]

        atom_pts: List[np.ndarray] = []
        atom_wts: List[np.ndarray] = []
        for ir in range(n_rad):
            rv = float(r_nodes[ir])
            wv = float(w_rad[ir])
            order = _nwchem_pruned_order(rv, z, max_leb_order) if prune_norm == "nwchem_prune" else max_leb_order
            ang_pts, ang_wts = _get_leb(order)
            atom_pts.append(center[None, :] + rv * ang_pts)
            atom_wts.append(wv * ang_wts)

        pts_ia = np.vstack(atom_pts)
        wts_ia = np.concatenate(atom_wts)

        # Apply Becke partitioning in batches to keep memory bounded on large clusters
        b_wts = np.empty_like(wts_ia)
        bs = 4096
        for s0 in range(0, pts_ia.shape[0], bs):
            s1 = min(s0 + bs, pts_ia.shape[0])
            b_wts[s0:s1] = _becke_weights_batch(pts_ia[s0:s1], xyz_arr, z_list, ia, rad_norm)
        wts_ia *= b_wts

        keep = wts_ia > weight_cutoff
        n_keep = int(np.sum(keep))
        all_coords.append(pts_ia[keep])
        all_weights.append(wts_ia[keep])
        all_atom_indices.append(np.full(n_keep, ia, dtype=np.int32))

    return MolecularGrid(
        coords=np.vstack(all_coords),
        weights=np.concatenate(all_weights),
        grid_level=int(grid_level),
        grid_prune=prune_norm,
        radii_adjust=rad_norm,
        atom_indices=np.concatenate(all_atom_indices),
    )


# ---------------------------------------------------------------------------
# 4. Basis-Agnostic AO Evaluator Interface & Internal STO-6G Evaluator
# ---------------------------------------------------------------------------

class AOBasisEvaluator(Protocol):
    """Basis-agnostic interface for evaluating AO values and Cartesian gradients on a 3D grid.

    Decouples MC-PDFT density/on-top evaluation from the basis representation so true-STO
    evaluation (``phatpsy.volumetric.evaluate_real_sto``) can drop in directly once the
    wavefunction is natively represented in true STOs.
    """

    @property
    def nao(self) -> int: ...

    def eval_ao_and_grad(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate AO values ``(N_g, nao)`` and gradients ``(3, N_g, nao)`` at ``coords`` ``(N_g, 3)``."""
        ...


def _real_solid_harmonic_and_grad(
    l: int,
    m: int,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Condon-Shortley real solid harmonic S_{lm}(dx, dy, dz) matching sto_ng_ao_integrals."""
    z0 = np.zeros_like(dx)
    if l == 0:
        c = math.sqrt(1.0 / (4.0 * PI))
        return np.full_like(dx, c), z0, z0, z0
    if l == 1:
        c = math.sqrt(3.0 / (4.0 * PI))
        if m == 1:  # -p_x (Condon-Shortley phase -1)
            return -c * dx, np.full_like(dx, -c), z0, z0
        if m == -1:  # -p_y (Condon-Shortley phase -1)
            return -c * dy, z0, np.full_like(dx, -c), z0
        if m == 0:  # +p_z
            return c * dz, z0, z0, np.full_like(dx, c)
    if l == 2:
        if m == -2:  # +d_xy
            c = math.sqrt(15.0 / (4.0 * PI))
            return c * dx * dy, c * dy, c * dx, z0
        if m == -1:  # -d_yz
            c = -math.sqrt(15.0 / (4.0 * PI))
            return c * dy * dz, z0, c * dz, c * dy
        if m == 0:  # +d_z2
            c = math.sqrt(5.0 / (16.0 * PI))
            return c * (2.0 * dz * dz - dx * dx - dy * dy), -2.0 * c * dx, -2.0 * c * dy, 4.0 * c * dz
        if m == 1:  # -d_xz
            c = -math.sqrt(15.0 / (4.0 * PI))
            return c * dx * dz, c * dz, z0, c * dx
        if m == 2:  # +d_{x2-y2}
            c = math.sqrt(15.0 / (16.0 * PI))
            return c * (dx * dx - dy * dy), 2.0 * c * dx, -2.0 * c * dy, z0
    if l == 3:
        if m == -3:
            c = -math.sqrt(35.0 / (32.0 * PI))
            return c * (3.0 * dx * dx * dy - dy ** 3), 6.0 * c * dx * dy, c * (3.0 * dx * dx - 3.0 * dy * dy), z0
        if m == -2:
            c = math.sqrt(105.0 / (4.0 * PI))
            return c * dx * dy * dz, c * dy * dz, c * dx * dz, c * dx * dy
        if m == -1:
            c = -math.sqrt(21.0 / (32.0 * PI))
            val = c * dy * (4.0 * dz * dz - dx * dx - dy * dy)
            return val, -2.0 * c * dx * dy, c * (4.0 * dz * dz - dx * dx - 3.0 * dy * dy), 8.0 * c * dy * dz
        if m == 0:
            c = math.sqrt(7.0 / (16.0 * PI))
            val = c * dz * (2.0 * dz * dz - 3.0 * dx * dx - 3.0 * dy * dy)
            return val, -6.0 * c * dx * dz, -6.0 * c * dy * dz, c * (6.0 * dz * dz - 3.0 * dx * dx - 3.0 * dy * dy)
        if m == 1:
            c = -math.sqrt(21.0 / (32.0 * PI))
            val = c * dx * (4.0 * dz * dz - dx * dx - dy * dy)
            return val, c * (4.0 * dz * dz - 3.0 * dx * dx - dy * dy), -2.0 * c * dx * dy, 8.0 * c * dx * dz
        if m == 2:
            c = math.sqrt(105.0 / (16.0 * PI))
            return c * (dx * dx - dy * dy) * dz, 2.0 * c * dx * dz, -2.0 * c * dy * dz, c * (dx * dx - dy * dy)
        if m == 3:
            c = -math.sqrt(35.0 / (32.0 * PI))
            return c * (dx ** 3 - 3.0 * dx * dy * dy), c * (3.0 * dx * dx - 3.0 * dy * dy), -6.0 * c * dx * dy, z0
    raise ValueError(f"Unsupported spherical harmonic (l={l}, m={m})")


class STO6GAOEvaluator:
    """Internal pure-NumPy STO-KG spherical GTO evaluator matching ``sto_ng_ao_integrals``."""

    def __init__(self, basis: Sequence[Any], n_prim: int = 6):
        self._basis = list(basis)
        self._nao = len(self._basis)
        self._n_prim = int(n_prim)

        # Group AOs by unique radial shell (center, n, l, zeta) for vectorized evaluation
        self._shells: List[Dict[str, Any]] = []
        shell_map: Dict[Tuple[Tuple[float, float, float], int, int, float], int] = {}
        for ao_idx, f in enumerate(self._basis):
            c_key = (round(float(f.center[0]), 12), round(float(f.center[1]), 12), round(float(f.center[2]), 12))
            sh_key = (c_key, int(f.n), int(f.l), round(float(f.zeta), 12))
            if sh_key not in shell_map:
                a0, c0 = stewart_sto_expansion(int(f.n), int(f.l), n_prim=self._n_prim)
                exps = np.asarray(a0, dtype=np.float64) * (float(f.zeta) ** 2)
                coeffs = np.asarray(c0, dtype=np.float64)
                l_val = int(f.l)
                # Primitive radial normalization: int_0^inf [N_p r^l exp(-a r^2)]^2 r^2 dr = 1
                # int_0^inf r^{2l+2} exp(-2 a r^2) dr = Gamma(l + 3/2) / (2 * (2a)^{l + 3/2})
                g_val = float(sp_gamma(l_val + 1.5))
                n_prim_norm = np.sqrt(2.0 * ((2.0 * exps) ** (l_val + 1.5)) / g_val)
                c_eff = coeffs * n_prim_norm
                # Analytic contracted self-overlap: sum_{i,j} c_eff_i c_eff_j Gamma(l+3/2) / (2*(a_i+a_j)^{l+3/2})
                a_sum = exps[:, None] + exps[None, :]
                s_self = float(np.sum((c_eff[:, None] * c_eff[None, :]) * (g_val / (2.0 * (a_sum ** (l_val + 1.5))))))
                c_eff = c_eff / math.sqrt(max(s_self, 1.0e-30))
                shell_map[sh_key] = len(self._shells)
                self._shells.append(
                    {
                        "center": np.asarray(f.center, dtype=np.float64),
                        "l": l_val,
                        "exps": exps,
                        "min_exp": float(np.min(exps)),
                        "c_eff": c_eff,
                        "aos": [],
                    }
                )
            self._shells[shell_map[sh_key]]["aos"].append((ao_idx, int(f.m)))

    @property
    def nao(self) -> int:
        return self._nao

    def eval_ao_and_grad(
        self,
        coords: np.ndarray,
        *,
        r2_cutoff_exp: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate STO-KG AO values ``(N_g, nao)`` and gradients ``(3, N_g, nao)``."""
        pts = np.asarray(coords, dtype=np.float64)
        n_g = pts.shape[0]
        ao_val = np.zeros((n_g, self._nao), dtype=np.float64)
        ao_grad = np.zeros((3, n_g, self._nao), dtype=np.float64)

        for sh in self._shells:
            center = sh["center"]
            l_val = sh["l"]
            exps = sh["exps"]
            c_eff = sh["c_eff"]

            d = pts - center[None, :]  # (N_g, 3)
            dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
            r2 = dx * dx + dy * dy + dz * dz  # (N_g,)

            if r2_cutoff_exp is not None:
                mask = (r2 * sh["min_exp"]) <= float(r2_cutoff_exp)
                if not np.any(mask):
                    continue
                if not np.all(mask):
                    dx_m, dy_m, dz_m = dx[mask], dy[mask], dz[mask]
                    r2_m = r2[mask]
                    exp_arg = np.exp(-r2_m[:, None] * exps[None, :])
                    rad = exp_arg @ c_eff
                    drad_dr2_2 = -2.0 * (exp_arg @ (exps * c_eff))
                    for ao_idx, m_val in sh["aos"]:
                        ylm, dylm_x, dylm_y, dylm_z = _real_solid_harmonic_and_grad(
                            l_val, m_val, dx_m, dy_m, dz_m
                        )
                        ao_val[mask, ao_idx] = rad * ylm
                        ao_grad[0, mask, ao_idx] = drad_dr2_2 * dx_m * ylm + rad * dylm_x
                        ao_grad[1, mask, ao_idx] = drad_dr2_2 * dy_m * ylm + rad * dylm_y
                        ao_grad[2, mask, ao_idx] = drad_dr2_2 * dz_m * ylm + rad * dylm_z
                    continue

            # Vectorized radial contraction: R(r2) = sum_k c_k exp(-a_k r2)
            # dR/d(r2) = sum_k (-a_k c_k) exp(-a_k r2) -> grad R = 2 * dR/d(r2) * d
            exp_arg = np.exp(-r2[:, None] * exps[None, :])  # (N_g, n_prim)
            rad = exp_arg @ c_eff  # (N_g,)
            drad_dr2_2 = -2.0 * (exp_arg @ (exps * c_eff))  # (N_g,)

            for ao_idx, m_val in sh["aos"]:
                ylm, dylm_x, dylm_y, dylm_z = _real_solid_harmonic_and_grad(l_val, m_val, dx, dy, dz)
                ao_val[:, ao_idx] = rad * ylm
                ao_grad[0, :, ao_idx] = drad_dr2_2 * dx * ylm + rad * dylm_x
                ao_grad[1, :, ao_idx] = drad_dr2_2 * dy * ylm + rad * dylm_y
                ao_grad[2, :, ao_idx] = drad_dr2_2 * dz * ylm + rad * dylm_z

        return ao_val, ao_grad


def _coulomb_from_ints(ints: Any, D: np.ndarray) -> np.ndarray:
    """Compute exact Coulomb ``J[D]`` using dense ``Jm`` or streaming ``MemmapERIStore``."""
    if getattr(ints, "eri", None) is not None:
        Jm, _ = ints.jk_matrices()
        n = int(ints.nao)
        J = (Jm @ np.asarray(D, dtype=np.float64).ravel()).reshape(n, n)
        return 0.5 * (J + J.T)
    if hasattr(ints, "coulomb_from_density"):
        return np.asarray(ints.coulomb_from_density(D), dtype=np.float64)
    Jm, _ = ints.jk_matrices()
    n = int(ints.nao)
    J = (Jm @ np.asarray(D, dtype=np.float64).ravel()).reshape(n, n)
    return 0.5 * (J + J.T)


def _jk_from_ints(ints: Any, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact ``(J[D], K[D])`` using dense matrices or streaming ``MemmapERIStore``."""
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()
        n = int(ints.nao)
        d_flat = np.asarray(D, dtype=np.float64).ravel()
        return (Jm @ d_flat).reshape(n, n), (Km @ d_flat).reshape(n, n)
    if hasattr(ints, "jk_from_density"):
        return ints.jk_from_density(D)
    Jm, Km = ints.jk_matrices()
    n = int(ints.nao)
    d_flat = np.asarray(D, dtype=np.float64).ravel()
    return (Jm @ d_flat).reshape(n, n), (Km @ d_flat).reshape(n, n)


def _active_eri_and_t3_from_ints(
    ints: Any,
    Ca: np.ndarray,
    *,
    need_t3: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute half/full-transformed ``(t3, eri_cas)`` via dense ``Jm`` or ``MemmapERIStore``."""
    n = int(ints.nao)
    nact = int(Ca.shape[1])
    if nact == 0:
        return (
            np.zeros((n, 0, 0, 0), dtype=np.float64),
            np.zeros((0, 0, 0, 0), dtype=np.float64),
        )
    if getattr(ints, "eri", None) is not None:
        Jm, _ = ints.jk_matrices()
        Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
        V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
        t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
        eri_cas = np.tensordot(Ca.T, t3, axes=(1, 0))
        if not need_t3:
            t3 = np.zeros((n, 0, 0, 0), dtype=np.float64)
        return t3, eri_cas
    if hasattr(ints, "active_eri_and_t3"):
        return ints.active_eri_and_t3(Ca, need_t3=need_t3)
    Jm, _ = ints.jk_matrices()
    Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
    V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
    t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
    eri_cas = np.tensordot(Ca.T, t3, axes=(1, 0))
    if not need_t3:
        t3 = np.zeros((n, 0, 0, 0), dtype=np.float64)
    return t3, eri_cas


def _cleanup_aogrid_files(files: Tuple[str, ...], managed_dir: Optional[str]) -> None:
    """Clean up memmap files created for CachedAOGrid."""
    for fpath in files:
        try:
            if fpath and os.path.exists(fpath):
                os.unlink(fpath)
        except OSError:
            pass
    if managed_dir:
        try:
            if os.path.isdir(managed_dir):
                shutil.rmtree(managed_dir, ignore_errors=True)
        except OSError:
            pass


@dataclass
class CachedAOGrid:
    """Cached AO values and Cartesian gradients on a fixed quadrature grid.

    Supports both zero-scratch in-memory arrays and opt-in ``np.memmap`` backing for
    large active bases (e.g. ``DZ`` slab with ``nao_act = 140``).
    """

    ao_v: np.ndarray  # (N_g, n_ao_eff)
    ao_g: np.ndarray  # (3, N_g, n_ao_eff)
    n_points: int
    n_ao: int
    memory_mb: float
    build_wall_time_s: float
    r2_cutoff_exp: Optional[float]
    projected: bool
    storage_mode: str = "memory"
    _scratch_files: Tuple[str, ...] = ()
    _managed_dir: Optional[str] = None

    def close(self) -> None:
        """Close memmap handles and remove any managed scratch files."""
        files = tuple(self._scratch_files)
        mdir = self._managed_dir
        self._scratch_files = ()
        self._managed_dir = None
        for attr in ("ao_v", "ao_g"):
            arr = getattr(self, attr, None)
            if isinstance(arr, np.memmap):
                try:
                    arr.flush()
                except Exception:
                    pass
                mmap_obj = getattr(arr, "_mmap", None)
                setattr(self, attr, np.zeros((0,), dtype=np.float64))
                del arr
                if mmap_obj is not None:
                    try:
                        mmap_obj.close()
                    except Exception:
                        pass
        _cleanup_aogrid_files(files, mdir)


def _alloc_ao_grid_buffers(
    n_g: int,
    n_ao_eff: int,
    *,
    allow_memmap: bool = False,
    scratch_dir: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, str, Tuple[str, ...], Optional[str]]:
    """Allocate ``(ao_v, ao_g)`` in memory or on disk via ``np.memmap``."""
    if not allow_memmap:
        return (
            np.empty((n_g, n_ao_eff), dtype=np.float64),
            np.empty((3, n_g, n_ao_eff), dtype=np.float64),
            "memory",
            (),
            None,
        )
    managed_dir: Optional[str] = None
    if scratch_dir is not None:
        base_dir = Path(scratch_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        managed_dir = tempfile.mkdtemp(prefix="phatpsy_aogrid_")
        base_dir = Path(managed_dir)
    tag = uuid.uuid4().hex[:8]
    v_path = str(base_dir / f"ao_v_{n_g}_{n_ao_eff}_{tag}.dat")
    g_path = str(base_dir / f"ao_g_{n_g}_{n_ao_eff}_{tag}.dat")
    ao_v = np.memmap(v_path, dtype=np.float64, mode="w+", shape=(n_g, n_ao_eff))
    ao_g = np.memmap(g_path, dtype=np.float64, mode="w+", shape=(3, n_g, n_ao_eff))
    return ao_v, ao_g, "memmap", (v_path, g_path), managed_dir


def build_cached_ao_grid(
    ao_eval: AOBasisEvaluator,
    mol_grid: MolecularGrid,
    *,
    L_backproj: Optional[np.ndarray] = None,
    r2_cutoff_exp: Optional[float] = 50.0,
    batch_size: int = 2048,
    max_memory_mb: float = 1024.0,
    allow_memmap: bool = False,
    scratch_dir: Optional[Union[str, Path]] = None,
) -> Optional[CachedAOGrid]:
    """Precompute ``(ao_v, ao_g)`` on ``mol_grid`` in memory (or memmap if enabled).

    Returns ``None`` cleanly without error if the required array footprint exceeds
    ``max_memory_mb`` and ``allow_memmap=False``.
    """
    t0 = time.perf_counter()
    n_g = int(mol_grid.n_points)
    L_bp = np.asarray(L_backproj, dtype=np.float64) if L_backproj is not None else None
    n_ao_eff = int(L_bp.shape[1]) if L_bp is not None else int(ao_eval.nao)
    est_mb = (4.0 * float(n_g) * float(n_ao_eff) * 8.0) / (1024.0 * 1024.0)
    use_memmap = False
    if est_mb > float(max_memory_mb):
        if not allow_memmap:
            return None
        use_memmap = True

    ao_v, ao_g, s_mode, s_files, m_dir = _alloc_ao_grid_buffers(
        n_g, n_ao_eff, allow_memmap=use_memmap, scratch_dir=scratch_dir
    )
    use_r2_cut = r2_cutoff_exp is not None and isinstance(ao_eval, STO6GAOEvaluator)

    for s0 in range(0, n_g, batch_size):
        s1 = min(s0 + batch_size, n_g)
        n_b = s1 - s0
        c_b = mol_grid.coords[s0:s1]
        if use_r2_cut:
            v_raw, g_raw = ao_eval.eval_ao_and_grad(c_b, r2_cutoff_exp=r2_cutoff_exp)
        else:
            v_raw, g_raw = ao_eval.eval_ao_and_grad(c_b)
        if L_bp is not None:
            ao_v[s0:s1] = v_raw @ L_bp
            ao_g[:, s0:s1, :] = (g_raw.reshape(3 * n_b, L_bp.shape[0]) @ L_bp).reshape(3, n_b, n_ao_eff)
        else:
            ao_v[s0:s1] = v_raw
            ao_g[:, s0:s1, :] = g_raw

    if use_memmap:
        ao_v.flush()
        ao_g.flush()

    mem_mb = float((ao_v.nbytes + ao_g.nbytes) / (1024.0 * 1024.0))
    obj = CachedAOGrid(
        ao_v=ao_v,
        ao_g=ao_g,
        n_points=n_g,
        n_ao=n_ao_eff,
        memory_mb=mem_mb,
        build_wall_time_s=float(time.perf_counter() - t0),
        r2_cutoff_exp=float(r2_cutoff_exp) if use_r2_cut else None,
        projected=(L_bp is not None),
        storage_mode=s_mode,
        _scratch_files=s_files,
        _managed_dir=m_dir,
    )
    if s_files or m_dir:
        weakref.finalize(obj, _cleanup_aogrid_files, s_files, m_dir)
    return obj


# ---------------------------------------------------------------------------
# 5. Density / On-Top Contraction and MC-PDFT Total Energy Assembly
# ---------------------------------------------------------------------------

@dataclass
class MCPDFTResult:
    """Result container for a single MC-PDFT post-VB energy evaluation."""
    functional: str
    energy_ha: float
    e_vnn_ha: float
    e_1e_ha: float
    e_coulomb_ha: float
    e_ot_ha: float
    e_ot_x_ha: float
    e_ot_c_ha: float
    n_elec_integrated: float
    n_grid_points: int
    min_pi_raw: float
    n_pi_clamped: int
    wall_time_s: float
    grid_params: Dict[str, Any] = field(default_factory=dict)
    slab_mode: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "functional": self.functional,
            "energy_ha": float(self.energy_ha),
            "e_vnn_ha": float(self.e_vnn_ha),
            "e_1e_ha": float(self.e_1e_ha),
            "e_coulomb_ha": float(self.e_coulomb_ha),
            "e_ot_ha": float(self.e_ot_ha),
            "e_ot_x_ha": float(self.e_ot_x_ha),
            "e_ot_c_ha": float(self.e_ot_c_ha),
            "n_elec_integrated": float(self.n_elec_integrated),
            "n_grid_points": int(self.n_grid_points),
            "min_pi_raw": float(self.min_pi_raw),
            "n_pi_clamped": int(self.n_pi_clamped),
            "wall_time_s": float(self.wall_time_s),
            "grid_params": dict(self.grid_params),
            "slab_mode": self.slab_mode,
        }


def eval_density_and_ontop_on_points(
    evaluator: AOBasisEvaluator,
    coords: np.ndarray,
    Ci: np.ndarray,
    Ca: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
    *,
    need_grad_pi: bool = True,
    env_spin_channels: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    dm1a_act: Optional[np.ndarray] = None,
    dm1b_act: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate rho, grad_rho, Pi, and optional grad_Pi on a batch of 3D grid points.

    When ``env_spin_channels = (C_ea, w_ea, C_eb, w_eb)`` is supplied, the frozen
    environment alpha and beta channels are evaluated separately so spin-polarized
    spectators contribute exact electron count and spin-resolved on-top pair density.
    """
    ao_val, ao_grad = evaluator.eval_ao_and_grad(coords)  # (B, nao), (3, B, nao)
    n_b = coords.shape[0]
    n_i = Ci.shape[1]
    n_a = Ca.shape[1]

    # Inactive density & gradient
    if n_i > 0:
        phi_i = ao_val @ Ci  # (B, n_i)
        gphi_i = np.einsum("dgm,mk->dgk", ao_grad, Ci, optimize=True)  # (3, B, n_i)
        rho_i = 2.0 * np.sum(phi_i * phi_i, axis=1)
        grho_i = 4.0 * np.sum(phi_i[None, :, :] * gphi_i, axis=2)  # (3, B)
    else:
        rho_i = np.zeros(n_b, dtype=np.float64)
        grho_i = np.zeros((3, n_b), dtype=np.float64)

    # Active density, gradient, and exact 2-RDM on-top pair density
    if n_a > 0:
        phi_a = ao_val @ Ca  # (B, n_a)
        gphi_a = np.einsum("dgm,mp->dgp", ao_grad, Ca, optimize=True)  # (3, B, n_a)
        D_phi = phi_a @ dm1_act  # (B, n_a)
        rho_a = np.sum(phi_a * D_phi, axis=1)
        grho_a = 2.0 * np.einsum("dgp,gp->dg", gphi_a, D_phi, optimize=True)

        # Pair product P_{g,(pq)} = phi_p(r_g) * phi_q(r_g) -> BLAS DGEMM with Gamma(n_a^2, n_a^2)
        P = (phi_a[:, :, None] * phi_a[:, None, :]).reshape(n_b, n_a * n_a)
        G_mat = np.asarray(dm2_act, dtype=np.float64).reshape(n_a * n_a, n_a * n_a)
        Q = P @ G_mat  # (B, n_a^2)
        pi_act = 0.5 * np.sum(P * Q, axis=1)

        if need_grad_pi:
            # dPi_act/dr_d = 2 * sum_{p,q,r,s} Gamma_{pqrs} (d_d phi_p) phi_q phi_r phi_s
            # Using Q_{g,p,q} = sum_{r,s} Gamma_{pqrs} phi_r phi_s:
            # dPi_act/dr_d = 2 * sum_{p,q} (d_d phi_p) phi_q Q_{g,p,q}
            Q3 = Q.reshape(n_b, n_a, n_a)
            Q_phi = np.einsum("gpq,gq->gp", Q3, phi_a, optimize=True)  # (B, n_a)
            gpi_act = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Q_phi, optimize=True)
        else:
            gpi_act = None
    else:
        phi_a = None
        gphi_a = None
        rho_a = np.zeros(n_b, dtype=np.float64)
        grho_a = np.zeros((3, n_b), dtype=np.float64)
        pi_act = np.zeros(n_b, dtype=np.float64)
        gpi_act = np.zeros((3, n_b), dtype=np.float64) if need_grad_pi else None

    if env_spin_channels is None:
        rho = rho_i + rho_a
        grho = grho_i + grho_a
        pi_tot = 0.25 * (rho_i * rho_i) + 0.5 * rho_i * rho_a + pi_act

        out: Dict[str, np.ndarray] = {
            "rho": rho,
            "grad_rho": grho,
            "pi": pi_tot,
        }
        if need_grad_pi:
            out["grad_pi"] = (
                0.5 * rho_i[None, :] * grho_i
                + 0.5 * (rho_i[None, :] * grho_a + rho_a[None, :] * grho_i)
                + gpi_act
            )
        return out

    # Spin-resolved environment path (preserves unpaired alpha/beta spectator electrons)
    C_ea, w_ea, C_eb, w_eb = env_spin_channels

    def _spin_env_rho_grho(C_s: np.ndarray, w_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if C_s.shape[1] == 0:
            return np.zeros(n_b, dtype=np.float64), np.zeros((3, n_b), dtype=np.float64)
        phi_s = ao_val @ C_s
        gphi_s = np.einsum("dgm,mk->dgk", ao_grad, C_s, optimize=True)
        wphi_s = phi_s * w_s[None, :]
        r_s = np.sum(wphi_s * phi_s, axis=1)
        g_s = 2.0 * np.sum(wphi_s[None, :, :] * gphi_s, axis=2)
        return r_s, g_s

    rho_ea, grho_ea = _spin_env_rho_grho(C_ea, w_ea)
    rho_eb, grho_eb = _spin_env_rho_grho(C_eb, w_eb)

    rho_c_a = rho_ea + 0.5 * rho_i
    rho_c_b = rho_eb + 0.5 * rho_i
    grho_c_a = grho_ea + 0.5 * grho_i
    grho_c_b = grho_eb + 0.5 * grho_i

    if n_a > 0 and dm1a_act is not None and dm1b_act is not None:
        Da_phi = phi_a @ dm1a_act
        Db_phi = phi_a @ dm1b_act
        rho_cas_a = np.sum(phi_a * Da_phi, axis=1)
        rho_cas_b = np.sum(phi_a * Db_phi, axis=1)
        grho_cas_a = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Da_phi, optimize=True)
        grho_cas_b = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Db_phi, optimize=True)
    else:
        rho_cas_a = 0.5 * rho_a
        rho_cas_b = 0.5 * rho_a
        grho_cas_a = 0.5 * grho_a
        grho_cas_b = 0.5 * grho_a

    rho = rho_c_a + rho_c_b + rho_cas_a + rho_cas_b
    grho = grho_c_a + grho_c_b + grho_cas_a + grho_cas_b
    pi_tot = rho_c_a * rho_c_b + rho_c_a * rho_cas_b + rho_c_b * rho_cas_a + pi_act

    out = {
        "rho": rho,
        "grad_rho": grho,
        "pi": pi_tot,
    }
    if need_grad_pi:
        out["grad_pi"] = (
            rho_c_a[None, :] * grho_c_b
            + rho_c_b[None, :] * grho_c_a
            + rho_c_a[None, :] * grho_cas_b
            + rho_cas_b[None, :] * grho_c_a
            + rho_c_b[None, :] * grho_cas_a
            + rho_cas_a[None, :] * grho_c_b
            + gpi_act
        )
    return out


def integrate_ontop_energy(
    evaluator: AOBasisEvaluator,
    grid: MolecularGrid,
    Ci: np.ndarray,
    Ca: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
    *,
    functional: str = "tpbe",
    rho_floor: float = 1.0e-12,
    batch_size: int = 2048,
    env_spin_channels: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    dm1a_act: Optional[np.ndarray] = None,
    dm1b_act: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Integrate E_ot[rho, Pi] over ``grid`` in deterministic batches."""
    func = functional.lower()
    need_gpi = func == "ftpbe"
    n_g = grid.n_points

    e_ot_x = 0.0
    e_ot_c = 0.0
    n_elec_int = 0.0
    min_pi_raw = float("inf")
    n_pi_clamped = 0

    for s0 in range(0, n_g, batch_size):
        s1 = min(s0 + batch_size, n_g)
        c_b = grid.coords[s0:s1]
        w_b = grid.weights[s0:s1]
        dens = eval_density_and_ontop_on_points(
            evaluator,
            c_b,
            Ci,
            Ca,
            dm1_act,
            dm2_act,
            need_grad_pi=need_gpi,
            env_spin_channels=env_spin_channels,
            dm1a_act=dm1a_act,
            dm1b_act=dm1b_act,
        )
        pi_raw = dens["pi"]
        min_pi_raw = min(min_pi_raw, float(np.min(pi_raw)))
        n_pi_clamped += int(np.sum(pi_raw < 0.0))

        ot = eval_ontop_xc(
            dens["rho"],
            dens["grad_rho"],
            pi_raw,
            dens.get("grad_pi"),
            functional=func,
            rho_floor=rho_floor,
        )
        wr = w_b * dens["rho"]
        n_elec_int += float(np.sum(wr))
        e_ot_x += float(np.sum(wr * ot["eps_x"]))
        e_ot_c += float(np.sum(wr * ot["eps_c"]))

    return {
        "e_ot_x_ha": float(e_ot_x),
        "e_ot_c_ha": float(e_ot_c),
        "e_ot_ha": float(e_ot_x + e_ot_c),
        "n_elec_integrated": float(n_elec_int),
        "min_pi_raw": float(min_pi_raw if math.isfinite(min_pi_raw) else 0.0),
        "n_pi_clamped": int(n_pi_clamped),
    }


def evaluate_mc_pdft(
    ints: Any,
    atom_z: Sequence[int],
    atom_xyz: Sequence[Sequence[float]],
    Ci: np.ndarray,
    Ca: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
    *,
    functional: str = "tpbe",
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    batch_size: int = 2048,
) -> MCPDFTResult:
    """Evaluate all-electron MC-PDFT total energy on a converged localized VB wavefunction.

    Analytic terms: ``V_nn + Tr(h D) + 0.5 Tr(D J(D))``.
    Quadrature term: ``E_ot[rho, Pi, grad_rho, grad_Pi]`` replacing the entire two-electron
    exchange-correlation energy (no double counting).
    """
    t0 = time.perf_counter()
    n = int(ints.nao)

    # Total spin-summed AO 1-RDM D = 2 Ci Ci^T + Ca dm1_act Ca^T
    D_inact = 2.0 * (Ci @ Ci.T) if Ci.shape[1] > 0 else np.zeros((n, n), dtype=np.float64)
    D_act = (Ca @ dm1_act @ Ca.T) if Ca.shape[1] > 0 else np.zeros((n, n), dtype=np.float64)
    D_tot = D_inact + D_act

    # Analytic one-electron + classical Coulomb + nuclear repulsion
    e_vnn = float(ints.vnn)
    e_1e = float(np.sum(ints.h * D_tot))
    J_mat = _coulomb_from_ints(ints, D_tot)
    e_coul = 0.5 * float(np.sum(D_tot * J_mat))

    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ints.basis, n_prim=n_prim)
    mol_grid = (
        grid
        if grid is not None
        else build_molecular_grid(
            atom_z,
            atom_xyz,
            grid_level=grid_level,
            grid_prune=grid_prune,
            radii_adjust=radii_adjust,
        )
    )
    ot_res = integrate_ontop_energy(
        ao_eval,
        mol_grid,
        Ci,
        Ca,
        dm1_act,
        dm2_act,
        functional=functional,
        rho_floor=rho_floor,
        batch_size=batch_size,
    )

    e_tot = e_vnn + e_1e + e_coul + ot_res["e_ot_ha"]
    return MCPDFTResult(
        functional=functional.lower(),
        energy_ha=float(e_tot),
        e_vnn_ha=e_vnn,
        e_1e_ha=e_1e,
        e_coulomb_ha=e_coul,
        e_ot_ha=ot_res["e_ot_ha"],
        e_ot_x_ha=ot_res["e_ot_x_ha"],
        e_ot_c_ha=ot_res["e_ot_c_ha"],
        n_elec_integrated=ot_res["n_elec_integrated"],
        n_grid_points=mol_grid.n_points,
        min_pi_raw=ot_res["min_pi_raw"],
        n_pi_clamped=ot_res["n_pi_clamped"],
        wall_time_s=float(time.perf_counter() - t0),
        grid_params={
            "grid_level": mol_grid.grid_level,
            "grid_prune": mol_grid.grid_prune,
            "radii_adjust": mol_grid.radii_adjust,
            "rho_floor": float(rho_floor),
        },
        slab_mode=None,
    )


def evaluate_mc_pdft_embedded(
    ab_ints: Any,
    embedded_ints: Any,
    C_env_orth: np.ndarray,
    L_backproj: np.ndarray,
    all_atom_z: Sequence[int],
    all_atom_xyz: Sequence[Sequence[float]],
    Ci_act: np.ndarray,
    Ca_act: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
    *,
    coulomb_eval_fn: Any,
    k_env_act_ao: Optional[np.ndarray] = None,
    e_env_hf_ha: Optional[float] = None,
    functional: str = "tpbe",
    slab_mode: str = "s1",
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    batch_size: int = 2048,
    env_spin_channels: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    dm1a_act: Optional[np.ndarray] = None,
    dm1b_act: Optional[np.ndarray] = None,
) -> MCPDFTResult:
    """Evaluate embedded-slab MC-PDFT under Option S1 or Option S2 (Ruling 2).

    - ``slab_mode="s1"`` (Full-cluster bare-nucleus MC-PDFT): reconstructs
      ``D_tot = D_env + D_act^full`` on ``ab_ints`` bare-nucleus ``h`` and
      evaluates ``E = V_nn_full + Tr(h_full D_tot) + J[D_tot] + E_ot[rho_tot, Pi_tot]``.
    - ``slab_mode="s2"`` (Frozen-density ``Delta E_ot`` embedding): retains ``E_env^HF``,
      subtracts active-env HF exchange ``-Tr(D_act K_env)`` from the embedded core, and adds
      ``Delta E_ot = E_ot[rho_tot, Pi_tot] - E_ot[rho_env, Pi_env]``.
    - When ``env_spin_channels = (C_ea, w_ea, C_eb, w_eb)`` is supplied, both ``D_env``
      and ``(rho_env, grad_rho_env, Pi_env)`` use the exact spin-resolved environment
      orbitals and weights rather than closed-shell ``2 C_env_orth C_env_orth^T``.
    """
    mode = slab_mode.lower()
    if mode not in VALID_SLAB_MODES:
        raise ValueError(f"slab_mode must be in {VALID_SLAB_MODES}, got {slab_mode!r}")

    t0 = time.perf_counter()
    # Lift active orbitals to the full cluster AO space via back-projection L_backproj
    Ci_full_act = L_backproj @ Ci_act if Ci_act.shape[1] > 0 else np.zeros((ab_ints.nao, 0), dtype=np.float64)
    Ca_full = L_backproj @ Ca_act if Ca_act.shape[1] > 0 else np.zeros((ab_ints.nao, 0), dtype=np.float64)

    if env_spin_channels is not None:
        C_ea, w_ea, C_eb, w_eb = env_spin_channels
        Ci_tot = Ci_full_act
        D_env = (
            ((C_ea * w_ea[None, :]) @ C_ea.T if C_ea.shape[1] > 0 else np.zeros((ab_ints.nao, ab_ints.nao), dtype=np.float64))
            + ((C_eb * w_eb[None, :]) @ C_eb.T if C_eb.shape[1] > 0 else np.zeros((ab_ints.nao, ab_ints.nao), dtype=np.float64))
        )
    else:
        Ci_tot = np.hstack([C_env_orth, Ci_full_act]) if Ci_full_act.shape[1] > 0 else C_env_orth
        D_env = 2.0 * (C_env_orth @ C_env_orth.T)

    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ab_ints.basis, n_prim=n_prim)
    mol_grid = (
        grid
        if grid is not None
        else build_molecular_grid(
            all_atom_z,
            all_atom_xyz,
            grid_level=grid_level,
            grid_prune=grid_prune,
            radii_adjust=radii_adjust,
        )
    )

    ot_tot = integrate_ontop_energy(
        ao_eval,
        mol_grid,
        Ci_tot,
        Ca_full,
        dm1_act,
        dm2_act,
        functional=functional,
        rho_floor=rho_floor,
        batch_size=batch_size,
        env_spin_channels=env_spin_channels,
        dm1a_act=dm1a_act,
        dm1b_act=dm1b_act,
    )

    D_act_full = (
        (2.0 * (Ci_full_act @ Ci_full_act.T) if Ci_full_act.shape[1] > 0 else 0.0)
        + (Ca_full @ dm1_act @ Ca_full.T if Ca_full.shape[1] > 0 else 0.0)
    )
    D_tot = D_env + D_act_full

    if mode == "s1":
        e_vnn = float(ab_ints.vnn)
        e_1e = float(np.sum(ab_ints.h * D_tot))
        J_tot = coulomb_eval_fn(D_tot)
        e_coul = 0.5 * float(np.sum(D_tot * J_tot))
        e_ot = ot_tot["e_ot_ha"]
        e_ot_x = ot_tot["e_ot_x_ha"]
        e_ot_c = ot_tot["e_ot_c_ha"]
        e_tot = e_vnn + e_1e + e_coul + e_ot
        extra: Dict[str, Any] = {}
    else:
        # Option S2: frozen-density Delta E_ot embedding
        ot_env = integrate_ontop_energy(
            ao_eval,
            mol_grid,
            np.zeros((ab_ints.nao, 0), dtype=np.float64) if env_spin_channels is not None else C_env_orth,
            np.zeros((ab_ints.nao, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((0, 0, 0, 0), dtype=np.float64),
            functional=functional,
            rho_floor=rho_floor,
            batch_size=batch_size,
            env_spin_channels=env_spin_channels,
        )
        n_act_ao = int(embedded_ints.nao)
        D_act_emb = (
            (2.0 * (Ci_act @ Ci_act.T) if Ci_act.shape[1] > 0 else np.zeros((n_act_ao, n_act_ao)))
            + (Ca_act @ dm1_act @ Ca_act.T if Ca_act.shape[1] > 0 else np.zeros((n_act_ao, n_act_ao)))
        )
        # embedded_ints.h = L^T (h_bare + J(D_env) - 0.5 K(D_env)) L
        # Subtract -0.5 Tr(D_act K_env) -> add +0.5 Tr(D_act K_env) so env-act HF exchange is removed
        if k_env_act_ao is None:
            raise ValueError("Option S2 requires k_env_act_ao (L^T K(D_env) L) to remove env-act HF exchange")
        e_vnn = float(embedded_ints.vnn)  # includes E_env_HF
        e_1e = float(np.sum(embedded_ints.h * D_act_emb)) + 0.5 * float(np.sum(D_act_emb * k_env_act_ao))
        J_act_emb = _coulomb_from_ints(embedded_ints, D_act_emb)
        e_coul = 0.5 * float(np.sum(D_act_emb * J_act_emb))
        e_ot = ot_tot["e_ot_ha"] - ot_env["e_ot_ha"]
        e_ot_x = ot_tot["e_ot_x_ha"] - ot_env["e_ot_x_ha"]
        e_ot_c = ot_tot["e_ot_c_ha"] - ot_env["e_ot_c_ha"]
        e_tot = e_vnn + e_1e + e_coul + e_ot
        extra = {
            "e_ot_tot_ha": ot_tot["e_ot_ha"],
            "e_ot_env_ha": ot_env["e_ot_ha"],
            "e_env_hf_ha": e_env_hf_ha,
        }

    return MCPDFTResult(
        functional=functional.lower(),
        energy_ha=float(e_tot),
        e_vnn_ha=e_vnn,
        e_1e_ha=e_1e,
        e_coulomb_ha=e_coul,
        e_ot_ha=e_ot,
        e_ot_x_ha=e_ot_x,
        e_ot_c_ha=e_ot_c,
        n_elec_integrated=ot_tot["n_elec_integrated"],
        n_grid_points=mol_grid.n_points,
        min_pi_raw=ot_tot["min_pi_raw"],
        n_pi_clamped=ot_tot["n_pi_clamped"],
        wall_time_s=float(time.perf_counter() - t0),
        grid_params={
            "grid_level": mol_grid.grid_level,
            "grid_prune": mol_grid.grid_prune,
            "radii_adjust": mol_grid.radii_adjust,
            "rho_floor": float(rho_floor),
        },
        slab_mode=mode,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# 6. Spatial Interpretability: VolumetricGrid Cube Export (§6)
# ---------------------------------------------------------------------------

def compute_mc_pdft_spatial_grids(
    basis: Sequence[Any],
    atoms_meta: List[Dict[str, Any]],
    Ci: np.ndarray,
    Ca: np.ndarray,
    dm1_act: np.ndarray,
    dm2_act: np.ndarray,
    *,
    functional: str = "tpbe",
    spacing: float = 0.25,
    padding: float = 4.0,
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    batch_size: int = 4096,
) -> Dict[str, Any]:
    """Compute 3D ``VolumetricGrid`` maps of ``R(r)`` and ``rho(r)*eps_ot(r)`` for ``.cube`` export."""
    from phatpsy.volumetric import VolumetricGrid

    xyz = np.array([a["xyz"] for a in atoms_meta], dtype=np.float64)
    lo = np.min(xyz, axis=0) - float(padding)
    hi = np.max(xyz, axis=0) + float(padding)
    dims = np.maximum(np.ceil((hi - lo) / float(spacing)).astype(int) + 1, 2)
    axes = [lo[d] + np.arange(dims[d]) * float(spacing) for d in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(basis, n_prim=n_prim)
    func = functional.lower()
    need_gpi = func == "ftpbe"

    R_flat = np.empty(pts.shape[0], dtype=np.float64)
    edens_flat = np.empty(pts.shape[0], dtype=np.float64)
    rho_flat = np.empty(pts.shape[0], dtype=np.float64)

    for s0 in range(0, pts.shape[0], batch_size):
        s1 = min(s0 + batch_size, pts.shape[0])
        dens = eval_density_and_ontop_on_points(
            ao_eval, pts[s0:s1], Ci, Ca, dm1_act, dm2_act, need_grad_pi=need_gpi
        )
        ot = eval_ontop_xc(
            dens["rho"],
            dens["grad_rho"],
            dens["pi"],
            dens.get("grad_pi"),
            functional=func,
            rho_floor=rho_floor,
        )
        R_flat[s0:s1] = ot["R"]
        rho_flat[s0:s1] = dens["rho"]
        edens_flat[s0:s1] = dens["rho"] * ot["eps_ot"]

    shape = tuple(int(d) for d in dims)
    steps = np.diag([float(spacing)] * 3)
    return {
        "ontop_ratio": VolumetricGrid(
            data=R_flat.reshape(shape),
            origin=lo,
            voxel_steps=steps,
            atoms=atoms_meta,
            title=f"MC-PDFT ({func}) On-Top Ratio R(r)",
            comment="4*Pi(r)/rho(r)^2 (spatial interpretability map)",
        ),
        "ontop_energy_density": VolumetricGrid(
            data=edens_flat.reshape(shape),
            origin=lo,
            voxel_steps=steps,
            atoms=atoms_meta,
            title=f"MC-PDFT ({func}) Local On-Top Energy Density",
            comment="rho(r)*eps_ot(r) in Ha/Bohr^3",
        ),
        "density": VolumetricGrid(
            data=rho_flat.reshape(shape),
            origin=lo,
            voxel_steps=steps,
            atoms=atoms_meta,
            title=f"MC-PDFT ({func}) Total Electron Density",
            comment="rho(r) in Bohr^-3",
        ),
    }


# ---------------------------------------------------------------------------
# 7. Step A Analytic Orbital Gradient (Pure NumPy/SciPy — Zero PySCF)
# ---------------------------------------------------------------------------


def _pw92_g_and_deriv(
    rs: np.ndarray,
    params: Tuple[float, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(G(r_s), dG/dr_s)`` for Perdew-Wang (1992) LDA correlation."""
    A, a1, b1, b2, b3, b4 = params
    rs_sqrt = np.sqrt(rs)
    rs32 = rs * rs_sqrt
    q = 2.0 * A * (b1 * rs_sqrt + b2 * rs + b3 * rs32 + b4 * rs * rs)
    dq_drs = 2.0 * A * (0.5 * b1 / rs_sqrt + b2 + 1.5 * b3 * rs_sqrt + 2.0 * b4 * rs)
    log_term = np.log1p(1.0 / q)
    g = -2.0 * A * (1.0 + a1 * rs) * log_term
    dg_drs = -2.0 * A * a1 * log_term + (2.0 * A * (1.0 + a1 * rs) / (q * (q + 1.0))) * dq_drs
    return g, dg_drs


def eval_pw92_correlation_spin_vxc(
    rho: np.ndarray,
    zeta: np.ndarray,
    *,
    rho_floor: float = 1.0e-15,
) -> Dict[str, np.ndarray]:
    """Evaluate PW92 spin correlation ``eps_c`` and derivatives wrt ``(rho, zeta)``.

    Parameters:
        rho: Total density array ``(N,)`` in Bohr^-3.
        zeta: Spin polarization ``(N,)`` clipped to ``[-1, 1]``.
        rho_floor: Low-density cutoff below which values and derivatives are zeroed.

    Returns:
        Dictionary containing ``eps_c``, ``deps_c_drho``, and ``deps_c_dzeta``.
    """
    rho_arr = np.asarray(rho, dtype=np.float64)
    zeta_arr = np.clip(np.asarray(zeta, dtype=np.float64), -1.0, 1.0)
    mask = rho_arr > rho_floor
    rho_eff = np.maximum(rho_arr, rho_floor)

    rs = (3.0 / (4.0 * PI * rho_eff)) ** (1.0 / 3.0)
    ec0, dec0_drs = _pw92_g_and_deriv(rs, _PW92_0)
    ec1, dec1_drs = _pw92_g_and_deriv(rs, _PW92_1)
    g_a, dg_a_drs = _pw92_g_and_deriv(rs, _PW92_A)
    ac = -g_a
    dac_drs = -dg_a_drs

    opz = np.maximum(1.0 + zeta_arr, 0.0)
    omz = np.maximum(1.0 - zeta_arr, 0.0)
    f_denom = 2.0 ** (4.0 / 3.0) - 2.0
    f_z = (opz ** (4.0 / 3.0) + omz ** (4.0 / 3.0) - 2.0) / f_denom
    df_dz = ((4.0 / 3.0) * (opz ** (1.0 / 3.0) - omz ** (1.0 / 3.0))) / f_denom

    z3 = zeta_arr ** 3
    z4 = zeta_arr * z3
    ec = ec0 + (ac / _PW92_F20) * f_z * (1.0 - z4) + (ec1 - ec0) * f_z * z4

    dec_drs = (
        dec0_drs
        + (dac_drs / _PW92_F20) * f_z * (1.0 - z4)
        + (dec1_drs - dec0_drs) * f_z * z4
    )
    dec_drho = (-rs / (3.0 * rho_eff)) * dec_drs
    dec_dzeta = (
        (ac / _PW92_F20) * (df_dz * (1.0 - z4) - 4.0 * z3 * f_z)
        + (ec1 - ec0) * (df_dz * z4 + 4.0 * z3 * f_z)
    )

    return {
        "eps_c": np.where(mask, ec, 0.0),
        "deps_c_drho": np.where(mask, dec_drho, 0.0),
        "deps_c_dzeta": np.where(mask, dec_dzeta, 0.0),
    }


def _pbe_exchange_unpol_vxc(
    rho: np.ndarray,
    grad_sq: np.ndarray,
    rho_floor: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(rho*eps_x, d(rho*eps_x)/drho, d(rho*eps_x)/d|grad rho|^2)`` for unpolarized PBE."""
    mask = rho > rho_floor
    rho_eff = np.maximum(rho, rho_floor)
    eps_lda = -CX_LDA * (rho_eff ** (1.0 / 3.0))
    kf = (3.0 * PI * PI * rho_eff) ** (1.0 / 3.0)
    s2_denom = 4.0 * (kf * kf) * (rho_eff * rho_eff)
    s2 = np.where(mask, grad_sq / s2_denom, 0.0)

    denom_fx = 1.0 + (MU_PBE / KAPPA_PBE) * s2
    fx = 1.0 + KAPPA_PBE - KAPPA_PBE / denom_fx
    dfx_ds2 = MU_PBE / (denom_fx * denom_fx)

    e_x = np.where(mask, rho_eff * eps_lda * fx, 0.0)
    de_drho = np.where(
        mask,
        (4.0 / 3.0) * eps_lda * fx - (8.0 / 3.0) * eps_lda * s2 * dfx_ds2,
        0.0,
    )
    de_dgrad_sq = np.where(mask, (eps_lda / (4.0 * kf * kf * rho_eff)) * dfx_ds2, 0.0)
    return e_x, de_drho, de_dgrad_sq


def eval_pbe_xc_spin_vxc(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    grad_a: np.ndarray,
    grad_b: np.ndarray,
    *,
    rho_floor: float = 1.0e-15,
) -> Dict[str, np.ndarray]:
    """Analytic pure-NumPy spin-polarized PBE exchange-correlation energy and derivatives.

    Derivatives are returned with respect to ``(rho_a, rho_b, grad_a, grad_b)`` of the
    energy density ``e_xc = (rho_a + rho_b) * (eps_x + eps_c)``, avoiding any
    ``1/|grad rho|`` division singularities at stationary density points.

    Parameters:
        rho_a: Alpha spin density ``(N,)`` in Bohr^-3.
        rho_b: Beta spin density ``(N,)`` in Bohr^-3.
        grad_a: Alpha spin gradient ``(3, N)`` in Bohr^-4.
        grad_b: Beta spin gradient ``(3, N)`` in Bohr^-4.
        rho_floor: Density cutoff below which energy and derivatives are zeroed.

    Returns:
        Dictionary with ``eps_x``, ``eps_c``, ``v_rho_a``, ``v_rho_b``,
        ``v_grad_a``, and ``v_grad_b`` (plus split exchange/correlation potentials).
    """
    ra = np.maximum(np.asarray(rho_a, dtype=np.float64), 0.0)
    rb = np.maximum(np.asarray(rho_b, dtype=np.float64), 0.0)
    ga = np.asarray(grad_a, dtype=np.float64)
    gb = np.asarray(grad_b, dtype=np.float64)

    rho = ra + rb
    mask = rho > rho_floor
    rho_eff = np.maximum(rho, rho_floor)

    ga_sq = np.sum(ga * ga, axis=0)
    gb_sq = np.sum(gb * gb, axis=0)
    g_tot = ga + gb
    g_tot_sq = np.sum(g_tot * g_tot, axis=0)

    # Spin scaling of exchange: e_x(ra, rb) = 0.5*(e_unpol(2*ra, 4*ga^2) + e_unpol(2*rb, 4*gb^2))
    ex_a, vx_rho_a, vx_gsq_a = _pbe_exchange_unpol_vxc(2.0 * ra, 4.0 * ga_sq, rho_floor)
    ex_b, vx_rho_b, vx_gsq_b = _pbe_exchange_unpol_vxc(2.0 * rb, 4.0 * gb_sq, rho_floor)

    eps_x = np.where(mask, (0.5 * ex_a + 0.5 * ex_b) / rho_eff, 0.0)
    vx_ra = np.where(mask, vx_rho_a, 0.0)
    vx_rb = np.where(mask, vx_rho_b, 0.0)
    vx_ga = np.where(mask[None, :], (4.0 * vx_gsq_a)[None, :] * ga, 0.0)
    vx_gb = np.where(mask[None, :], (4.0 * vx_gsq_b)[None, :] * gb, 0.0)

    # Spin-polarized PBE correlation in (rho, zeta, sigma_tot = |grad_tot|^2)
    zeta = np.where(mask, np.clip((ra - rb) / rho_eff, -1.0, 1.0), 0.0)
    pw = eval_pw92_correlation_spin_vxc(rho_eff, zeta, rho_floor=rho_floor)
    ec_unif = pw["eps_c"]
    dec_unif_drho = pw["deps_c_drho"]
    dec_unif_dzeta = pw["deps_c_dzeta"]

    opz = np.maximum(1.0 + zeta, 1.0e-15)
    omz = np.maximum(1.0 - zeta, 1.0e-15)
    phi = 0.5 * (opz ** (2.0 / 3.0) + omz ** (2.0 / 3.0))
    dphi_dz = (1.0 / 3.0) * (opz ** (-1.0 / 3.0) - omz ** (-1.0 / 3.0))
    phi3 = phi ** 3

    kf = (3.0 * PI * PI * rho_eff) ** (1.0 / 3.0)
    ks_sq = 4.0 * kf / PI
    t2_denom = 4.0 * (phi * phi) * ks_sq * (rho_eff * rho_eff)
    t2 = np.where(mask, g_tot_sq / t2_denom, 0.0)
    dt2_drho = -(7.0 / 3.0) * t2 / rho_eff
    dt2_dz = -2.0 * (dphi_dz / phi) * t2
    dt2_dsig = np.where(mask, 1.0 / t2_denom, 0.0)

    x_raw = -ec_unif / (GAMMA_PBE_C * phi3)
    x_unclipped = (x_raw >= -500.0) & (x_raw <= 500.0)
    x_exp = np.clip(x_raw, -500.0, 500.0)
    denom_a = np.expm1(x_exp)
    a_active = mask & (denom_a > 1.0e-30)
    a_param = np.where(
        a_active,
        (BETA_PBE_C / GAMMA_PBE_C) / np.maximum(denom_a, 1.0e-30),
        0.0,
    )
    da_dx = np.where(
        a_active & x_unclipped,
        -a_param * (denom_a + 1.0) / np.maximum(denom_a, 1.0e-30),
        0.0,
    )
    dx_drho = -dec_unif_drho / (GAMMA_PBE_C * phi3)
    dx_dz = -dec_unif_dzeta / (GAMMA_PBE_C * phi3) - 3.0 * (dphi_dz / phi) * x_raw

    y = a_param * t2
    y_den = 1.0 + y + y * y
    f_h = (1.0 + y) / y_den
    dfh_dy = -y * (2.0 + y) / (y_den * y_den)

    u = (BETA_PBE_C / GAMMA_PBE_C) * t2 * f_h
    h_val = GAMMA_PBE_C * phi3 * np.log1p(u)
    pref_h = GAMMA_PBE_C * phi3 / (1.0 + u)

    du_dt2 = (BETA_PBE_C / GAMMA_PBE_C) * (1.0 + 2.0 * y) / (y_den * y_den)
    du_da = (BETA_PBE_C / GAMMA_PBE_C) * (t2 * t2) * dfh_dy

    dH_drho = pref_h * (du_dt2 * dt2_drho + du_da * da_dx * dx_drho)
    dH_dz = 3.0 * (dphi_dz / phi) * h_val + pref_h * (du_dt2 * dt2_dz + du_da * da_dx * dx_dz)
    dH_dsig = pref_h * (du_dt2 * dt2_dsig)

    eps_c = np.where(mask, ec_unif + h_val, 0.0)
    dec_tot_drho = ec_unif + h_val + rho_eff * (dec_unif_drho + dH_drho)
    dec_tot_dz = rho_eff * (dec_unif_dzeta + dH_dz)
    vc_gsq_tot = np.where(mask, rho_eff * dH_dsig, 0.0)

    # d(rho, zeta)/d(ra, rb): drho/dra = drho/drb = 1; dz/dra = (1-z)/rho; dz/drb = -(1+z)/rho
    vc_ra = np.where(mask, dec_tot_drho + ((1.0 - zeta) / rho_eff) * dec_tot_dz, 0.0)
    vc_rb = np.where(mask, dec_tot_drho - ((1.0 + zeta) / rho_eff) * dec_tot_dz, 0.0)
    vc_g_tot = np.where(mask[None, :], (2.0 * vc_gsq_tot)[None, :] * g_tot, 0.0)

    return {
        "eps_x": eps_x,
        "eps_c": eps_c,
        "vx_rho_a": vx_ra,
        "vx_rho_b": vx_rb,
        "vx_grad_a": vx_ga,
        "vx_grad_b": vx_gb,
        "vc_rho_a": vc_ra,
        "vc_rho_b": vc_rb,
        "vc_grad_a": vc_g_tot,
        "vc_grad_b": vc_g_tot,
        "v_rho_a": vx_ra + vc_ra,
        "v_rho_b": vx_rb + vc_rb,
        "v_grad_a": vx_ga + vc_g_tot,
        "v_grad_b": vx_gb + vc_g_tot,
    }


def eval_ontop_xc_derivs(
    rho: np.ndarray,
    grad_rho: np.ndarray,
    pi_val: np.ndarray,
    grad_pi: Optional[np.ndarray] = None,
    *,
    functional: str = "ftpbe",
    rho_floor: float = 1.0e-12,
    zeta_floor: float = 1.0e-8,
) -> Dict[str, np.ndarray]:
    """Evaluate published tPBE/ftPBE on-top XC energy and exact analytical derivatives.

    Computes ``eps_x``, ``eps_c``, ``eps_ot``, ``R``, ``zeta_tilde`` alongside the partial
    derivatives of the local energy density ``e_ot = rho * eps_ot`` with respect to
    ``rho``, ``grad_rho``, ``pi``, and ``grad_pi``.

    Parameters:
        rho: Total electron density ``(N,)`` in Bohr^-3.
        grad_rho: Cartesian density gradient ``(3, N)`` in Bohr^-4.
        pi_val: On-top pair density ``(N,)`` in Bohr^-6.
        grad_pi: Cartesian gradient of on-top pair density ``(3, N)`` (required for ``ftpbe``).
        functional: Translated PBE functional (``'ftpbe'`` or ``'tpbe'``).
        rho_floor: Density floor below which energy and derivatives are zeroed.
        zeta_floor: Minimum spin-polarization magnitude used to guard ``1/sqrt(1-R)``
            in diagnostic ``tpbe`` mode when ``R -> 1^-``.

    Returns:
        Dictionary with ``eps_x``, ``eps_c``, ``eps_ot``, ``R``, ``zeta_tilde``,
        ``v_rho``, ``v_grad_rho``, ``v_pi``, and ``v_grad_pi``.
    """
    func = functional.lower()
    if func not in VALID_FUNCTIONALS:
        raise ValueError(f"Unknown MC-PDFT functional {functional!r}; choose from {VALID_FUNCTIONALS}")

    rho_arr = np.asarray(rho, dtype=np.float64)
    grad_rho_arr = np.asarray(grad_rho, dtype=np.float64)
    pi_arr = np.asarray(pi_val, dtype=np.float64)
    pi_pos = pi_arr > 0.0
    pi_clamped = np.maximum(pi_arr, 0.0)

    mask = rho_arr > rho_floor
    rho_eff = np.maximum(rho_arr, rho_floor)
    R = np.where(mask, (4.0 * pi_clamped) / (rho_eff * rho_eff), 1.0)
    n_pts = int(rho_arr.shape[0])

    if func == "tpbe":
        below = mask & (R < 1.0)
        one_minus_R = np.maximum(1.0 - R, 0.0)
        zeta_t = np.where(below, np.sqrt(one_minus_R), 0.0)
        dz_dR = np.where(below, -0.5 / np.maximum(zeta_t, zeta_floor), 0.0)
        dz2_dR2 = np.zeros(n_pts, dtype=np.float64)
        grad_R = np.zeros((3, n_pts), dtype=np.float64)

        ra = 0.5 * rho_arr * (1.0 + zeta_t)
        rb = 0.5 * rho_arr * (1.0 - zeta_t)
        ga = 0.5 * grad_rho_arr * (1.0 + zeta_t)[None, :]
        gb = 0.5 * grad_rho_arr * (1.0 - zeta_t)[None, :]
    else:
        if grad_pi is None:
            raise ValueError("ftPBE requires grad_pi")
        grad_pi_arr = np.asarray(grad_pi, dtype=np.float64)
        grad_R = np.where(
            mask[None, :],
            (4.0 * grad_pi_arr) / (rho_eff[None, :] ** 2)
            - (2.0 * R[None, :] * grad_rho_arr) / rho_eff[None, :],
            0.0,
        )

        low = mask & (R < FTPBE_R0)
        mid = mask & (R >= FTPBE_R0) & (R <= FTPBE_R1)
        dR = R - FTPBE_R1

        zeta_low = np.sqrt(np.maximum(1.0 - np.minimum(R, FTPBE_R0), 0.0))
        zeta_low_safe = np.maximum(zeta_low, 1.0e-12)
        dz_dR_low = -0.5 / zeta_low_safe
        dz2_dR2_low = -0.25 / (zeta_low_safe ** 3)

        dR2 = dR * dR
        dR3 = dR2 * dR
        dR4 = dR3 * dR
        zeta_mid = FTPBE_A * (dR4 * dR) + FTPBE_B * dR4 + FTPBE_C * dR3
        dz_dR_mid = 5.0 * FTPBE_A * dR4 + 4.0 * FTPBE_B * dR3 + 3.0 * FTPBE_C * dR2
        dz2_dR2_mid = 20.0 * FTPBE_A * dR3 + 12.0 * FTPBE_B * dR2 + 6.0 * FTPBE_C * dR

        zeta_t = np.where(low, zeta_low, np.where(mid, zeta_mid, 0.0))
        dz_dR = np.where(low, dz_dR_low, np.where(mid, dz_dR_mid, 0.0))
        dz2_dR2 = np.where(low, dz2_dR2_low, np.where(mid, dz2_dR2_mid, 0.0))
        grad_zeta = dz_dR[None, :] * grad_R

        ra = 0.5 * rho_arr * (1.0 + zeta_t)
        rb = 0.5 * rho_arr * (1.0 - zeta_t)
        ga = 0.5 * grad_rho_arr * (1.0 + zeta_t)[None, :] + 0.5 * rho_arr[None, :] * grad_zeta
        gb = 0.5 * grad_rho_arr * (1.0 - zeta_t)[None, :] - 0.5 * rho_arr[None, :] * grad_zeta

    xc = eval_pbe_xc_spin_vxc(ra, rb, ga, gb, rho_floor=rho_floor)
    eps_x = np.where(mask, xc["eps_x"], 0.0)
    eps_c = np.where(mask, xc["eps_c"], 0.0)
    v_ra = xc["v_rho_a"]
    v_rb = xc["v_rho_b"]
    v_ga = xc["v_grad_a"]
    v_gb = xc["v_grad_b"]
    v_g_diff = v_ga - v_gb

    # Backpropagate (ra, rb, ga, gb) -> (rho, grad_rho, zeta_t, grad_zeta)
    rho_bar_direct = (
        0.5 * (1.0 + zeta_t) * v_ra
        + 0.5 * (1.0 - zeta_t) * v_rb
    )
    if func == "ftpbe":
        rho_bar_direct = rho_bar_direct + 0.5 * dz_dR * np.sum(grad_R * v_g_diff, axis=0)

    grho_bar_direct = (
        0.5 * (1.0 + zeta_t)[None, :] * v_ga
        + 0.5 * (1.0 - zeta_t)[None, :] * v_gb
    )
    zeta_bar = 0.5 * rho_arr * (v_ra - v_rb) + 0.5 * np.sum(grad_rho_arr * v_g_diff, axis=0)

    if func == "ftpbe":
        gzeta_bar = 0.5 * rho_arr[None, :] * v_g_diff
        R_bar = dz_dR * zeta_bar + dz2_dR2 * np.sum(grad_R * gzeta_bar, axis=0)
        gR_bar = dz_dR[None, :] * gzeta_bar

        v_grad_pi = np.where(mask[None, :], (4.0 / (rho_eff[None, :] ** 2)) * gR_bar, 0.0)
        R_bar_tot = R_bar - (2.0 / rho_eff) * np.sum(gR_bar * grad_rho_arr, axis=0)
        v_grad_rho = np.where(
            mask[None, :],
            grho_bar_direct - (2.0 * R / rho_eff)[None, :] * gR_bar,
            0.0,
        )
        v_rho = np.where(
            mask,
            rho_bar_direct
            - (2.0 * R / rho_eff) * R_bar_tot
            - (8.0 / (rho_eff ** 3)) * np.sum(gR_bar * grad_pi_arr, axis=0)
            + (2.0 * R / (rho_eff ** 2)) * np.sum(gR_bar * grad_rho_arr, axis=0),
            0.0,
        )
    else:
        v_grad_pi = np.zeros((3, n_pts), dtype=np.float64)
        R_bar_tot = dz_dR * zeta_bar
        v_grad_rho = np.where(mask[None, :], grho_bar_direct, 0.0)
        v_rho = np.where(mask, rho_bar_direct - (2.0 * R / rho_eff) * R_bar_tot, 0.0)

    v_pi = np.where(mask & pi_pos, (4.0 / (rho_eff * rho_eff)) * R_bar_tot, 0.0)
    return {
        "eps_x": eps_x,
        "eps_c": eps_c,
        "eps_ot": eps_x + eps_c,
        "R": R,
        "zeta_tilde": zeta_t,
        "v_rho": v_rho,
        "v_grad_rho": v_grad_rho,
        "v_pi": v_pi,
        "v_grad_pi": v_grad_pi,
    }


class _ActiveCASCIZVectorEngine:
    """Pure-NumPy/SciPy spin-conserving CASCI + Z-vector + RDM engine (zero PySCF).

    Builds symmetric spin-traced excitation operators ``E_sym[pq] = E_pq + E_qp`` (for
    ``p < q``) and ``E_pp`` using SciPy CSR matrices on alpha and beta determinant string
    sectors. Supports exact dense diagonalization for small spaces (``N_det <= 256``) and
    preconditioned Davidson + Conjugate Gradient Z-vector solves for larger spaces such as
    ``CAS(11e,11o)`` (``N_det = 108,900``).
    """

    def __init__(self, norb: int, nelec_act: Tuple[int, int]):
        self.norb = int(norb)
        self.na = int(nelec_act[0])
        self.nb = int(nelec_act[1])
        self.pair_indices: List[Tuple[int, int]] = [
            (p, q) for p in range(self.norb) for q in range(p, self.norb)
        ]
        self.n_pairs = len(self.pair_indices)

        if self.norb == 0:
            self.n_dets = 1
            return

        self.alpha_strs, self._alpha_map = self._str_sector(self.norb, self.na)
        self.beta_strs, self._beta_map = self._str_sector(self.norb, self.nb)
        self.n_a_det = len(self.alpha_strs)
        self.n_b_det = len(self.beta_strs)
        self.n_dets = self.n_a_det * self.n_b_det
        self._epq_csr: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.pair_indices_ge: List[Tuple[int, int]] = [
            (p, q) for p in range(self.norb) for q in range(p + 1)
        ]
        ge_map = {pq: idx for idx, pq in enumerate(self.pair_indices_ge)}
        self._pair_le_to_ge = np.asarray(
            [ge_map[(q, p)] for p, q in self.pair_indices], dtype=np.intp
        )
        self._esym_half_csr: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._work_d: Optional[np.ndarray] = None
        self._work_t: Optional[np.ndarray] = None
        self._v_buf: Optional[np.ndarray] = None
        self._s_buf: Optional[np.ndarray] = None
        self.n_threads: int = 1
        if self.n_dets <= 1:
            return

        # Precompute bit occupation tables for fast H diagonal evaluation
        self.occ_a = np.array(
            [[1.0 if (s & (1 << p)) else 0.0 for p in range(self.norb)] for s in self.alpha_strs],
            dtype=np.float64,
        )
        self.occ_b = np.array(
            [[1.0 if (s & (1 << p)) else 0.0 for p in range(self.norb)] for s in self.beta_strs],
            dtype=np.float64,
        )
        self.esym_a = [
            self._build_sym_csr(self.alpha_strs, self._alpha_map, p, q) for p, q in self.pair_indices
        ]
        self.esym_b = [
            self._build_sym_csr(self.beta_strs, self._beta_map, p, q) for p, q in self.pair_indices
        ]

    def _get_epq_csr(self, n_el: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-based Fortran CSR arrays ``(ptr, src, dst, sgn)`` for directed ``E_{pq}``."""
        if n_el in self._epq_csr:
            return self._epq_csr[n_el]
        if n_el == self.na:
            strs, idx_map = self.alpha_strs, self._alpha_map
        elif n_el == self.nb:
            strs, idx_map = self.beta_strs, self._beta_map
        else:
            strs, idx_map = self._str_sector(self.norb, n_el)
        norb = self.norb
        n2 = norb * norb
        ptr = np.empty(n2 + 1, dtype=np.int32)
        ptr[0] = 1
        src_list: List[np.ndarray] = []
        dst_list: List[np.ndarray] = []
        sgn_list: List[np.ndarray] = []
        pos = 1
        for p in range(norb):
            bp = 1 << p
            for q in range(norb):
                bq = 1 << q
                s_l: List[int] = []
                d_l: List[int] = []
                g_l: List[float] = []
                if p == q:
                    for i, b in enumerate(strs):
                        if b & bp:
                            s_l.append(i + 1)
                            d_l.append(i + 1)
                            g_l.append(1.0)
                else:
                    for i, b in enumerate(strs):
                        if (b & bq) and not (b & bp):
                            s1 = self._parity_below(b, q)
                            b1 = b ^ bq
                            s2 = self._parity_below(b1, p)
                            s_l.append(i + 1)
                            d_l.append(idx_map[b1 | bp] + 1)
                            g_l.append(s1 * s2)
                if s_l:
                    src_list.append(np.asarray(s_l, dtype=np.int32))
                    dst_list.append(np.asarray(d_l, dtype=np.int32))
                    sgn_list.append(np.asarray(g_l, dtype=np.float64))
                    pos += len(s_l)
                ptr[p * norb + q + 1] = pos
        if src_list:
            src_arr = np.asfortranarray(np.concatenate(src_list), dtype=np.int32)
            dst_arr = np.asfortranarray(np.concatenate(dst_list), dtype=np.int32)
            sgn_arr = np.asfortranarray(np.concatenate(sgn_list), dtype=np.float64)
        else:
            src_arr = np.asfortranarray(np.ones(1, dtype=np.int32))
            dst_arr = np.asfortranarray(np.ones(1, dtype=np.int32))
            sgn_arr = np.asfortranarray(np.zeros(1, dtype=np.float64))
        res = (np.asfortranarray(ptr, dtype=np.int32), src_arr, dst_arr, sgn_arr)
        self._epq_csr[n_el] = res
        return res

    def _ensure_sym_workspaces(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return persistent caller-owned Fortran workspaces ``(work_d, work_t)``."""
        shape = (self.n_a_det, self.n_b_det, self.n_pairs)
        if self._work_d is None or self._work_d.shape != shape or not self._work_d.flags.f_contiguous:
            self._work_d = np.empty(shape, dtype=np.float64, order="F")
        if self._work_t is None or self._work_t.shape != shape or not self._work_t.flags.f_contiguous:
            self._work_t = np.empty(shape, dtype=np.float64, order="F")
        return self._work_d, self._work_t

    def _get_esym_half_csr(
        self, n_el: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-based Fortran CSR arrays ``(is_diag, ptr, src, dst, sgn)`` for ``p >= q``."""
        if n_el in self._esym_half_csr:
            return self._esym_half_csr[n_el]
        if n_el == self.na:
            strs, idx_map = self.alpha_strs, self._alpha_map
        elif n_el == self.nb:
            strs, idx_map = self.beta_strs, self._beta_map
        else:
            strs, idx_map = self._str_sector(self.norb, n_el)
        n_pair = len(self.pair_indices_ge)
        is_diag = np.zeros(n_pair, dtype=np.int32, order="F")
        ptr = np.empty(n_pair + 1, dtype=np.int32, order="F")
        ptr[0] = 1
        src_list: List[np.ndarray] = []
        dst_list: List[np.ndarray] = []
        sgn_list: List[np.ndarray] = []
        pos = 1
        for k, (p, q) in enumerate(self.pair_indices_ge):
            bp = 1 << p
            bq = 1 << q
            s_l: List[int] = []
            d_l: List[int] = []
            g_l: List[float] = []
            if p == q:
                is_diag[k] = 1
                for i, b in enumerate(strs):
                    if b & bp:
                        s_l.append(i + 1)
                        d_l.append(i + 1)
                        g_l.append(1.0)
            else:
                for i, b in enumerate(strs):
                    if (b & bq) and not (b & bp):
                        s1 = self._parity_below(b, q)
                        b1 = b ^ bq
                        s2 = self._parity_below(b1, p)
                        s_l.append(i + 1)
                        d_l.append(idx_map[b1 | bp] + 1)
                        g_l.append(s1 * s2)
            if s_l:
                src_list.append(np.asarray(s_l, dtype=np.int32))
                dst_list.append(np.asarray(d_l, dtype=np.int32))
                sgn_list.append(np.asarray(g_l, dtype=np.float64))
                pos += len(s_l)
            ptr[k + 1] = pos
        if src_list:
            src_arr = np.asfortranarray(np.concatenate(src_list), dtype=np.int32)
            dst_arr = np.asfortranarray(np.concatenate(dst_list), dtype=np.int32)
            sgn_arr = np.asfortranarray(np.concatenate(sgn_list), dtype=np.float64)
        else:
            src_arr = np.ones(1, dtype=np.int32, order="F")
            dst_arr = np.ones(1, dtype=np.int32, order="F")
            sgn_arr = np.zeros(1, dtype=np.float64, order="F")
        res = (is_diag, ptr, src_arr, dst_arr, sgn_arr)
        self._esym_half_csr[n_el] = res
        return res

    def _pack_h_and_eri_sym_ge(
        self, h_eff: np.ndarray, e_sym: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pack symmetric ``p >= q`` ``(h_eff, e_sym)`` in Fortran order."""
        p_ge = np.array([p for p, _ in self.pair_indices_ge], dtype=int)
        q_ge = np.array([q for _, q in self.pair_indices_ge], dtype=int)
        h_sym_ge = np.asfortranarray(h_eff[p_ge, q_ge], dtype=np.float64)
        eri_sym_ge = np.asfortranarray(
            e_sym[p_ge[:, None], q_ge[:, None], p_ge[None, :], q_ge[None, :]],
            dtype=np.float64,
        )
        return h_sym_ge, eri_sym_ge

    def _sigma_fortran_sym(
        self,
        c_vec: np.ndarray,
        h_eff_sym_ge: np.ndarray,
        eri_sym_ge: np.ndarray,
        *,
        n_threads: Optional[int] = None,
    ) -> np.ndarray:
        """Exact ``H |c_vec>`` via packed ``fci_apply_h_act_sym`` with persistent workspace."""
        is_d, pa, sa, da, ga = self._get_esym_half_csr(self.na)
        _, pb, sb, db, gb = self._get_esym_half_csr(self.nb)
        work_d, work_t = self._ensure_sym_workspaces()
        n_thr = max(1, int(self.n_threads if n_threads is None else n_threads))
        vec_f = np.asfortranarray(c_vec.reshape(self.n_a_det, self.n_b_det), dtype=np.float64)
        out_f = _FCI_KERNEL.fci_apply_h_act_sym(
            vec_f, h_eff_sym_ge, eri_sym_ge, is_d,
            pa, sa, da, ga, pb, sb, db, gb, work_d, work_t, n_threads=n_thr,
        )
        return np.asarray(out_f, dtype=np.float64, order="C").ravel()

    def _sigma_fortran(
        self,
        c_vec: np.ndarray,
        h_eff_f: np.ndarray,
        eri_g_f: np.ndarray,
    ) -> np.ndarray:
        """Exact ``H |c_vec>`` via Fortran ``_phatpsy_core.fci_kernel.fci_apply_h_act``."""
        pa, sa, da, ga = self._get_epq_csr(self.na)
        pb, sb, db, gb = self._get_epq_csr(self.nb)
        vec_f = np.asfortranarray(c_vec.reshape(self.n_a_det, self.n_b_det), dtype=np.float64)
        out_f = _FCI_KERNEL.fci_apply_h_act(
            vec_f, h_eff_f, eri_g_f, pa, sa, da, ga, pb, sb, db, gb
        )
        return np.asarray(out_f, dtype=np.float64, order="C").ravel()

    @staticmethod
    def _pack_h_and_eri_full(
        h_s: np.ndarray,
        e_sym: np.ndarray,
        h_eff: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pack symmetric ``(h_eff, e_sym)`` in Fortran order for ``fci_apply_h_act``."""
        norb = int(h_s.shape[0])
        n2 = norb * norb
        h_eff_f = np.asfortranarray(h_eff.reshape(n2), dtype=np.float64)
        eri_g_f = np.asfortranarray(e_sym.reshape(n2, n2), dtype=np.float64)
        return h_eff_f, eri_g_f

    @staticmethod
    def _parity_below(bitstr: int, orb: int) -> float:
        n_ones = (bitstr & ((1 << orb) - 1)).bit_count()
        return -1.0 if (n_ones & 1) else 1.0

    @staticmethod
    def _str_sector(norb: int, nelec: int) -> Tuple[List[int], Dict[int, int]]:
        from itertools import combinations

        if nelec < 0 or nelec > norb:
            return [], {}
        strs = []
        for occ in combinations(range(norb), nelec):
            b = 0
            for orb in occ:
                b |= 1 << orb
            strs.append(b)
        strs.sort()
        idx_map: Dict[int, int] = {b: i for i, b in enumerate(strs)}
        return strs, idx_map

    @classmethod
    def _build_sym_csr(
        cls,
        strs: List[int],
        idx_map: Dict[int, int],
        p: int,
        q: int,
    ) -> sparse.csr_matrix:
        n_det = len(strs)
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        bp = 1 << p
        bq = 1 << q
        if p == q:
            for i, b in enumerate(strs):
                if b & bp:
                    rows.append(i)
                    cols.append(i)
                    vals.append(1.0)
        else:
            for i, b in enumerate(strs):
                if (b & bq) and not (b & bp):
                    s1 = cls._parity_below(b, q)
                    b1 = b ^ bq
                    s2 = cls._parity_below(b1, p)
                    j = idx_map[b1 | bp]
                    sgn = s1 * s2
                    rows.append(j)
                    cols.append(i)
                    vals.append(sgn)
                    rows.append(i)
                    cols.append(j)
                    vals.append(sgn)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_det, n_det), dtype=np.float64)

    def _apply_esym_all(self, c_vec: np.ndarray, *, n_threads: Optional[int] = None) -> np.ndarray:
        """Return ``D`` of shape ``(n_pairs, n_dets)`` with ``D[k] = E_sym[k] @ c_vec``."""
        if _FCI_KERNEL is not None and hasattr(_FCI_KERNEL, "fci_build_d_sym") and self.n_dets > 1:
            is_d, pa, sa, da, ga = self._get_esym_half_csr(self.na)
            _, pb, sb, db, gb = self._get_esym_half_csr(self.nb)
            work_d, _ = self._ensure_sym_workspaces()
            n_thr = max(1, int(self.n_threads if n_threads is None else n_threads))
            vec_f = np.asfortranarray(c_vec.reshape(self.n_a_det, self.n_b_det), dtype=np.float64)
            _FCI_KERNEL.fci_build_d_sym(
                vec_f, is_d, pa, sa, da, ga, pb, sb, db, gb, work_d, n_threads=n_thr,
            )
            return np.ascontiguousarray(
                work_d[:, :, self._pair_le_to_ge].transpose(2, 0, 1)
            ).reshape(self.n_pairs, self.n_dets)
        C = c_vec.reshape(self.n_a_det, self.n_b_det)
        CT = np.ascontiguousarray(C.T)
        D = np.empty((self.n_pairs, self.n_dets), dtype=np.float64)
        for k in range(self.n_pairs):
            term = self.esym_a[k].dot(C) + self.esym_b[k].dot(CT).T
            D[k] = term.ravel()
        return D

    def _sigma(
        self,
        c_vec: np.ndarray,
        h_eff_sym: np.ndarray,
        eri_packed: np.ndarray,
    ) -> np.ndarray:
        D = self._apply_esym_all(c_vec)
        W = 0.5 * (eri_packed @ D)
        sigma = h_eff_sym @ D
        for k in range(self.n_pairs):
            Wk = W[k].reshape(self.n_a_det, self.n_b_det)
            sigma += (self.esym_a[k].dot(Wk) + self.esym_b[k].dot(Wk.T).T).ravel()
        return sigma

    def _pack_h_and_eri(self, h1: np.ndarray, eri: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_s = 0.5 * (h1 + h1.T)
        e_sym = 0.25 * (
            eri
            + eri.transpose(1, 0, 2, 3)
            + eri.transpose(0, 1, 3, 2)
            + eri.transpose(1, 0, 3, 2)
        )
        e_sym = 0.5 * (e_sym + e_sym.transpose(2, 3, 0, 1))
        h_eff = h_s - 0.5 * np.einsum("prrq->pq", e_sym)
        h_eff = 0.5 * (h_eff + h_eff.T)

        p_idx = np.array([p for p, _ in self.pair_indices], dtype=int)
        q_idx = np.array([q for _, q in self.pair_indices], dtype=int)
        h_eff_sym = h_eff[p_idx, q_idx]
        eri_packed = np.ascontiguousarray(e_sym[p_idx[:, None], q_idx[:, None], p_idx[None, :], q_idx[None, :]])
        self._last_h_eff_f, self._last_eri_g_f = self._pack_h_and_eri_full(h_s, e_sym, h_eff)
        self._last_h_eff_sym_ge, self._last_eri_sym_ge = self._pack_h_and_eri_sym_ge(h_eff, e_sym)
        return h_eff_sym, eri_packed, h_s

    def _apply_spin_diff_1e(self, c_vec: np.ndarray, h_diff: np.ndarray) -> np.ndarray:
        """Pure-NumPy application of ``sum_pq h_diff[p,q] (E^alpha_pq - E^beta_pq) |c_vec>``."""
        if self.norb == 0 or self.n_dets == 0:
            return np.zeros_like(c_vec, dtype=np.float64)
        hd = 0.5 * (np.asarray(h_diff, dtype=np.float64) + np.asarray(h_diff, dtype=np.float64).T)
        C = np.asarray(c_vec, dtype=np.float64).reshape(self.n_a_det, self.n_b_det)
        CT = np.ascontiguousarray(C.T)
        out = np.zeros((self.n_a_det, self.n_b_det), dtype=np.float64)
        for k, (p, q) in enumerate(self.pair_indices):
            hpq = float(hd[p, q])
            if hpq != 0.0:
                out += hpq * (self.esym_a[k].dot(C) - self.esym_b[k].dot(CT).T)
        return out.ravel()

    def _slater_condon_diag(
        self,
        h_s: np.ndarray,
        eri: np.ndarray,
        *,
        h_diff: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact Slater-Condon determinant diagonal ``<I|H|I>`` (optional spin-split ``h_diff``)."""
        norb = self.norb
        idx = np.arange(norb)
        J_diag = eri[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
        K_diag = eri[idx[:, None], idx[None, :], idx[:, None], idx[None, :]]
        h_d = np.diag(h_s)
        if h_diff is not None:
            hd_diag = np.diag(h_diff)
            h_d_a = h_d + hd_diag
            h_d_b = h_d - hd_diag
        else:
            h_d_a = h_d
            h_d_b = h_d

        occ_a = self.occ_a
        occ_b = self.occ_b
        e_a = (
            occ_a @ h_d_a
            + 0.5 * np.einsum("ip,pq,iq->i", occ_a, J_diag - K_diag, occ_a)
        )
        e_b = (
            occ_b @ h_d_b
            + 0.5 * np.einsum("jp,pq,jq->j", occ_b, J_diag - K_diag, occ_b)
        )
        ab_cross = occ_a @ J_diag @ occ_b.T
        return (e_a[:, None] + e_b[None, :] + ab_cross).ravel()

    def solve_ground_state(
        self,
        h1: np.ndarray,
        eri: np.ndarray,
        *,
        h1_diff: Optional[np.ndarray] = None,
        c0_guess: Optional[np.ndarray] = None,
        tol: float = 1.0e-11,
        max_iter: int = 300,
        return_low_space: bool = False,
        low_tol: Optional[float] = None,
        n_sigma_out: Optional[List[int]] = None,
        n_ritz_recycle: int = 6,
        ritz_out: Optional[Dict[str, np.ndarray]] = None,
        use_fortran_kernel: Optional[bool] = None,
        n_threads: Optional[int] = None,
        track_state_ref: Optional[np.ndarray] = None,
        n_track_roots: int = 6,
    ) -> Any:
        """Solve ground-state (or maximum-overlap tracked root) ``H_act |c> = E_act |c>`` via exact eigh or Block Davidson."""
        sigma_calls = 0
        h1_d_use = None
        if h1_diff is not None and np.size(h1_diff) > 0:
            hd_s = 0.5 * (np.asarray(h1_diff, dtype=np.float64) + np.asarray(h1_diff, dtype=np.float64).T)
            if float(np.max(np.abs(hd_s))) > 1.0e-14:
                h1_d_use = hd_s

        if self.n_dets == 1:
            if self.norb == 0:
                e, c0 = 0.0, np.ones(1, dtype=np.float64)
            else:
                h_s = 0.5 * (h1 + h1.T)
                if self.na == self.norb and self.nb == self.norb:
                    J_m = np.einsum("pprr->pr", eri)
                    K_m = np.einsum("prrp->pr", eri)
                    e = float(2.0 * np.trace(h_s) + np.sum(2.0 * J_m - K_m))
                elif self.na == self.norb and self.nb == 0:
                    J_m = np.einsum("pprr->pr", eri)
                    K_m = np.einsum("prrp->pr", eri)
                    h_eff_a = h_s + h1_d_use if h1_d_use is not None else h_s
                    e = float(np.trace(h_eff_a) + 0.5 * np.sum(J_m - K_m))
                elif self.na == 0 and self.nb == 0:
                    e = 0.0
                else:
                    e = float(self._slater_condon_diag(h_s, eri, h_diff=h1_d_use)[0])
                c0 = np.ones(1, dtype=np.float64)
            if ritz_out is not None:
                ritz_out["ritz_evals"] = np.array([float(e)], dtype=np.float64)
                ritz_out["ritz_evecs"] = c0.reshape(1, 1).copy()
                ritz_out["ritz_res"] = np.zeros(1, dtype=np.float64)
                ritz_out["ritz_H_evecs"] = np.array([[float(e)]], dtype=np.float64)
            if n_sigma_out is not None:
                n_sigma_out.append(sigma_calls)
            if return_low_space:
                return e, c0, np.zeros(0, dtype=np.float64), np.zeros((1, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
            return e, c0

        has_sym_kern = _FCI_KERNEL is not None and hasattr(_FCI_KERNEL, "fci_apply_h_act_sym")
        use_sym_kern = has_sym_kern if use_fortran_kernel is None else bool(use_fortran_kernel and has_sym_kern)
        h_eff_sym, eri_packed, h_s = self._pack_h_and_eri(h1, eri)
        h_eff_sym_ge, eri_sym_ge = self._last_h_eff_sym_ge, self._last_eri_sym_ge

        def _apply_h(vec: np.ndarray) -> np.ndarray:
            nonlocal sigma_calls
            sigma_calls += 1
            if use_sym_kern:
                out_v = self._sigma_fortran_sym(vec, h_eff_sym_ge, eri_sym_ge, n_threads=n_threads)
            else:
                out_v = self._sigma(vec, h_eff_sym, eri_packed)
            if h1_d_use is not None:
                out_v = out_v + self._apply_spin_diff_1e(vec, h1_d_use)
            return out_v

        track_ref: Optional[np.ndarray] = None
        if track_state_ref is not None:
            tr_a = np.asarray(track_state_ref, dtype=np.float64).ravel()
            if tr_a.shape == (self.n_dets,):
                tr_nrm = float(np.linalg.norm(tr_a))
                if tr_nrm > 1.0e-14:
                    track_ref = tr_a / tr_nrm

        if self.n_dets <= 256:
            H = np.empty((self.n_dets, self.n_dets), dtype=np.float64)
            eye = np.eye(self.n_dets, dtype=np.float64)
            for idx_col in range(self.n_dets):
                H[:, idx_col] = _apply_h(eye[idx_col])
            H = 0.5 * (H + H.T)
            evals, evecs = np.linalg.eigh(H)
            k_sel = 0
            if track_ref is not None:
                k_lim = min(max(int(n_track_roots), 1), self.n_dets)
                ovs_eigh = np.abs(evecs[:, :k_lim].T @ track_ref)
                k_sel = int(np.argmax(ovs_eigh))
            c0 = evecs[:, k_sel].copy()
            c_ref_1d = track_ref if track_ref is not None else (
                c0_guess[:, 0] if (c0_guess is not None and c0_guess.ndim == 2) else c0_guess
            )
            if c_ref_1d is not None and c_ref_1d.shape == (self.n_dets,) and float(np.dot(c0, c_ref_1d)) < 0.0:
                c0 = -c0
                evecs[:, k_sel] = c0
            if ritz_out is not None:
                k_rec = min(max(1, int(n_ritz_recycle), k_sel + 1), self.n_dets)
                order_rec = [k_sel] + [j for j in range(k_rec) if j != k_sel]
                ritz_v = evecs[:, order_rec].copy()
                ritz_e = np.asarray(evals[order_rec], dtype=np.float64)
                ritz_hv = ritz_v * ritz_e[None, :]
                ritz_out["ritz_evals"] = ritz_e
                ritz_out["ritz_evecs"] = ritz_v
                ritz_out["ritz_res"] = np.zeros(len(order_rec), dtype=np.float64)
                ritz_out["ritz_H_evecs"] = ritz_hv
                ritz_out["tracked_root_index"] = np.array([k_sel], dtype=np.int64)
                if track_ref is not None:
                    ritz_out["tracked_root_overlap"] = np.array([abs(float(np.dot(c0, track_ref)))], dtype=np.float64)
                k_prec = min(max(k_rec, 12), self.n_dets)
                if k_prec > len(order_rec):
                    order_prec = [k_sel] + [j for j in range(k_prec) if j != k_sel]
                    zp_v = evecs[:, order_prec].copy()
                    zp_e = np.asarray(evals[order_prec], dtype=np.float64)
                    ritz_out["z_prec_evecs"] = zp_v
                    ritz_out["z_prec_H_evecs"] = zp_v * zp_e[None, :]
                else:
                    ritz_out["z_prec_evecs"] = ritz_v
                    ritz_out["z_prec_H_evecs"] = ritz_hv
            if n_sigma_out is not None:
                n_sigma_out.append(sigma_calls)
            if return_low_space:
                return float(evals[k_sel]), c0, np.zeros(0, dtype=np.float64), np.zeros((self.n_dets, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
            return float(evals[k_sel]), c0

        diag_h = self._slater_condon_diag(h_s, eri, h_diff=h1_d_use)
        order = np.argsort(diag_h)
        basis_vecs: List[np.ndarray] = []
        c_ref_1d: Optional[np.ndarray] = None
        if c0_guess is not None and c0_guess.ndim == 2 and c0_guess.shape[0] == self.n_dets and c0_guess.shape[1] >= 1:
            for col in range(c0_guess.shape[1]):
                vc = c0_guess[:, col]
                nrm = float(np.linalg.norm(vc))
                if nrm > 1.0e-14:
                    basis_vecs.append(vc / nrm)
            c_ref_1d = basis_vecs[0] if basis_vecs else None
        elif c0_guess is not None and c0_guess.shape == (self.n_dets,):
            nrm = float(np.linalg.norm(c0_guess))
            if nrm > 1.0e-14:
                c_ref_1d = c0_guess / nrm
                basis_vecs.append(c_ref_1d)
            for k in range(min(6, self.n_dets)):
                vk = np.zeros(self.n_dets, dtype=np.float64)
                vk[int(order[k])] = 1.0
                basis_vecs.append(vk)
        if track_ref is not None:
            basis_vecs.insert(0, track_ref.copy())
            c_ref_1d = track_ref
        if not basis_vecs:
            n_seed = min(12, self.n_dets)
            for k in range(n_seed):
                vk = np.zeros(self.n_dets, dtype=np.float64)
                vk[int(order[k])] = 1.0
                basis_vecs.append(vk)

        # Orthonormalize initial basis safely via modified Gram-Schmidt into contiguous Krylov buffer
        if track_ref is not None:
            n_track = min(max(int(n_track_roots), 6), self.n_dets)
            max_sub = max(min(64, self.n_dets), min(len(basis_vecs) + 8, self.n_dets))
        else:
            n_track = min(4, self.n_dets) if return_low_space else 1
            max_sub = max(
                min(48 if not return_low_space else 64, self.n_dets),
                min(len(basis_vecs), self.n_dets),
            )
        if self._v_buf is None or self._v_buf.shape[0] < max_sub or self._v_buf.shape[1] != self.n_dets:
            self._v_buf = np.empty((max_sub, self.n_dets), dtype=np.float64)
        if self._s_buf is None or self._s_buf.shape[0] < max_sub or self._s_buf.shape[1] != self.n_dets:
            self._s_buf = np.empty((max_sub, self.n_dets), dtype=np.float64)
        V_buf = self._v_buf[:max_sub]
        S_buf = self._s_buf[:max_sub]
        H_buf = np.empty((max_sub, max_sub), dtype=np.float64)
        m_sub = 0
        for cand in basis_vecs:
            if m_sub >= max_sub:
                break
            v = np.asarray(cand, dtype=np.float64).copy()
            if m_sub > 0:
                V_cur = V_buf[:m_sub]
                v -= (V_cur @ v) @ V_cur
                v -= (V_cur @ v) @ V_cur
            nrm = float(np.linalg.norm(v))
            if nrm > 1.0e-10:
                v /= nrm
                V_buf[m_sub] = v
                S_buf[m_sub] = _apply_h(v)
                m_sub += 1

        e0 = float("inf")
        c0 = V_buf[0].copy()
        low_evals = np.zeros(0, dtype=np.float64)
        low_evecs = np.zeros((self.n_dets, 0), dtype=np.float64)
        low_res = np.zeros(0, dtype=np.float64)
        low_tol_eff = float(low_tol) if low_tol is not None else min(max(float(tol), 1.0e-7), 1.0e-5)
        near_gap = 5.0e-2
        m_h = 0
        evals = np.zeros(m_sub, dtype=np.float64)
        evecs = np.eye(m_sub, dtype=np.float64)

        k_sel = 0
        for _ in range(max_iter):
            V_cur = V_buf[:m_sub]
            S_cur = S_buf[:m_sub]
            if m_sub > m_h:
                blk = V_cur @ S_buf[m_h:m_sub].T
                H_buf[:m_sub, m_h:m_sub] = blk
                if m_h > 0:
                    H_buf[m_h:m_sub, :m_h] = blk[:m_h, :].T
                m_h = m_sub
            H_sub = 0.5 * (H_buf[:m_sub, :m_sub] + H_buf[:m_sub, :m_sub].T)
            evals, evecs = np.linalg.eigh(H_sub)

            if track_ref is not None:
                # Full-subspace Root-Homing Davidson: search ALL m_sub Ritz vectors for maximum overlap
                v_dot_ref = V_cur @ track_ref
                ovs_all = np.abs(evecs.T @ v_dot_ref)
                k_sel = int(np.argmax(ovs_all))
                e0 = float(evals[k_sel])
                # Order closest neighbors around e0 for optional low-space / preconditioning
                near_order = np.argsort(np.abs(evals - e0))
                track_idx = [k_sel] + [int(j) for j in near_order if int(j) != k_sel][: max(0, min(4, len(evals)) - 1)]
                alphas_T = evecs[:, track_idx].T
                Ritz_rows = alphas_T @ V_cur
                SRitz_rows = alphas_T @ S_cur
                Res_rows = SRitz_rows - evals[track_idx, None] * Ritz_rows
                r_norms = np.linalg.norm(Res_rows, axis=1)
                c0 = Ritz_rows[0]
                tol_eff = max(float(tol), 1.0e-13 * max(1.0, abs(e0)))
                low_evals = np.asarray(evals[track_idx], dtype=np.float64)
                low_evecs = np.ascontiguousarray(Ritz_rows.T, dtype=np.float64)
                low_res = np.asarray(r_norms, dtype=np.float64)

                c0_ok = float(r_norms[0]) < tol_eff
                if return_low_space:
                    near_ok = all(
                        float(r_norms[pos]) < low_tol_eff
                        for pos in range(1, len(track_idx))
                        if abs(float(evals[track_idx[pos]] - e0)) < near_gap
                    )
                    if c0_ok and near_ok:
                        break
                elif c0_ok:
                    break

                new_vecs: List[np.ndarray] = []
                for pos, k in enumerate(track_idx):
                    if pos == 0:
                        need_k = float(r_norms[0]) >= tol_eff
                    else:
                        need_k = (
                            return_low_space
                            and abs(float(evals[k] - e0)) < near_gap
                            and float(r_norms[pos]) >= low_tol_eff
                        )
                    if not need_k:
                        continue
                    denom = diag_h - float(evals[k])
                    denom = np.where(np.abs(denom) < 1.0e-3, np.sign(denom + 1.0e-15) * 1.0e-3, denom)
                    t_vec = -Res_rows[pos] / denom
                    nrm0 = float(np.linalg.norm(t_vec))
                    t_vec -= (V_cur @ t_vec) @ V_cur
                    for q in new_vecs:
                        t_vec -= float(np.dot(q, t_vec)) * q
                    t_norm = float(np.linalg.norm(t_vec))
                    if t_norm < 0.7 * nrm0:
                        t_vec -= (V_cur @ t_vec) @ V_cur
                        for q in new_vecs:
                            t_vec -= float(np.dot(q, t_vec)) * q
                        t_norm = float(np.linalg.norm(t_vec))
                    if t_norm > 1.0e-12:
                        new_vecs.append(t_vec / t_norm)
            else:
                k_sel = 0
                k_cur = min(n_track, len(evals))
                alphas_T = evecs[:, :k_cur].T  # (k_cur, m_sub)
                Ritz_rows = alphas_T @ V_cur   # (k_cur, n_dets)
                SRitz_rows = alphas_T @ S_cur  # (k_cur, n_dets)
                Res_rows = SRitz_rows - evals[:k_cur, None] * Ritz_rows
                r_norms = np.linalg.norm(Res_rows, axis=1)

                e0 = float(evals[0])
                c0 = Ritz_rows[0]
                tol_eff = max(float(tol), 1.0e-13 * max(1.0, abs(e0)))
                low_evals = np.asarray(evals[:k_cur], dtype=np.float64)
                low_evecs = np.ascontiguousarray(Ritz_rows.T, dtype=np.float64)
                low_res = np.asarray(r_norms, dtype=np.float64)

                c0_ok = float(r_norms[0]) < tol_eff
                if return_low_space:
                    near_ok = all(
                        float(r_norms[k]) < low_tol_eff
                        for k in range(1, k_cur)
                        if float(evals[k] - e0) < near_gap
                    )
                    if c0_ok and near_ok:
                        break
                elif c0_ok:
                    break

                new_vecs = []
                for k in range(k_cur):
                    need_k = (float(r_norms[0]) >= tol_eff) if k == 0 else (
                        return_low_space and float(evals[k] - e0) < near_gap and float(r_norms[k]) >= low_tol_eff
                    )
                    if not need_k:
                        continue
                    denom = diag_h - float(evals[k])
                    denom = np.where(np.abs(denom) < 1.0e-3, np.sign(denom + 1.0e-15) * 1.0e-3, denom)
                    t_vec = -Res_rows[k] / denom
                    nrm0 = float(np.linalg.norm(t_vec))
                    t_vec -= (V_cur @ t_vec) @ V_cur
                    for q in new_vecs:
                        t_vec -= float(np.dot(q, t_vec)) * q
                    t_norm = float(np.linalg.norm(t_vec))
                    if t_norm < 0.7 * nrm0:
                        t_vec -= (V_cur @ t_vec) @ V_cur
                        for q in new_vecs:
                            t_vec -= float(np.dot(q, t_vec)) * q
                        t_norm = float(np.linalg.norm(t_vec))
                    if t_norm > 1.0e-12:
                        new_vecs.append(t_vec / t_norm)

            if not new_vecs:
                break
            if m_sub + len(new_vecs) > max_sub:
                if track_ref is not None:
                    n_keep = min(max(16, min(len(evals), 20)), len(evals))
                    near_keep = np.argsort(np.abs(evals - e0))
                    keep_idx = [k_sel] + [int(j) for j in near_keep if int(j) != k_sel][: n_keep - 1]
                    keep_T = evecs[:, keep_idx].T
                else:
                    n_keep = min(
                        max(12 if not return_low_space else 16, min(k_cur + 6, len(evals))),
                        len(evals),
                    )
                    keep_T = evecs[:, :n_keep].T
                V_buf[:n_keep] = keep_T @ V_cur
                S_buf[:n_keep] = keep_T @ S_cur
                m_sub = n_keep
                m_h = 0
                V_keep_cur = V_buf[:m_sub]
                reorth: List[np.ndarray] = []
                for nv in new_vecs:
                    t_vec = nv.copy()
                    nrm0 = float(np.linalg.norm(t_vec))
                    t_vec -= (V_keep_cur @ t_vec) @ V_keep_cur
                    for q in reorth:
                        t_vec -= float(np.dot(q, t_vec)) * q
                    nrm = float(np.linalg.norm(t_vec))
                    if nrm < 0.7 * nrm0:
                        t_vec -= (V_keep_cur @ t_vec) @ V_keep_cur
                        for q in reorth:
                            t_vec -= float(np.dot(q, t_vec)) * q
                        nrm = float(np.linalg.norm(t_vec))
                    if nrm > 1.0e-12:
                        reorth.append(t_vec / nrm)
                new_vecs = reorth
                if not new_vecs:
                    break
            for nv in new_vecs:
                V_buf[m_sub] = nv
                S_buf[m_sub] = _apply_h(nv)
                m_sub += 1

        c0_sign = 1.0
        c0 = c0 / max(float(np.linalg.norm(c0)), 1.0e-15)
        if c_ref_1d is not None and float(np.dot(c0, c_ref_1d)) < 0.0:
            c0 = -c0
            c0_sign = -1.0
        if ritz_out is not None:
            V_cur = V_buf[:m_sub]
            S_cur = S_buf[:m_sub]
            if evecs.shape[0] != m_sub:
                H_fin = V_cur @ S_cur.T
                H_fin = 0.5 * (H_fin + H_fin.T)
                evals, evecs = np.linalg.eigh(H_fin)
                if track_ref is not None:
                    v_dot_ref = V_cur @ track_ref
                    k_sel = int(np.argmax(np.abs(evecs.T @ v_dot_ref)))
                else:
                    k_sel = 0
                e0 = float(evals[k_sel])
            k_rec = min(max(1, int(n_ritz_recycle), len(low_evals)), len(evals))
            if track_ref is not None:
                near_rec = np.argsort(np.abs(evals - e0))
                order_rec = [k_sel] + [int(j) for j in near_rec if int(j) != k_sel][: k_rec - 1]
            else:
                order_rec = list(range(k_rec))
            rec_T = evecs[:, order_rec].T
            ritz_v_rows = rec_T @ V_cur
            ritz_hv_rows = rec_T @ S_cur
            ritz_e = np.asarray(evals[order_rec], dtype=np.float64)
            ritz_r = np.linalg.norm(ritz_hv_rows - ritz_e[:, None] * ritz_v_rows, axis=1)
            if c0_sign < 0.0:
                ritz_v_rows[0] = -ritz_v_rows[0]
                ritz_hv_rows[0] = -ritz_hv_rows[0]
            ritz_out["ritz_evals"] = ritz_e
            ritz_out["ritz_evecs"] = np.ascontiguousarray(ritz_v_rows.T, dtype=np.float64)
            ritz_out["ritz_res"] = np.asarray(ritz_r, dtype=np.float64)
            ritz_out["ritz_H_evecs"] = np.ascontiguousarray(ritz_hv_rows.T, dtype=np.float64)
            ritz_out["tracked_root_index"] = np.array([k_sel], dtype=np.int64)
            if track_ref is not None:
                ritz_out["tracked_root_overlap"] = np.array([abs(float(np.dot(c0, track_ref)))], dtype=np.float64)
            k_prec = min(max(k_rec, 12), len(evals))
            if k_prec > len(order_rec):
                if track_ref is not None:
                    near_prec = np.argsort(np.abs(evals - e0))
                    order_prec = [k_sel] + [int(j) for j in near_prec if int(j) != k_sel][: k_prec - 1]
                else:
                    order_prec = list(range(k_prec))
                prec_T = evecs[:, order_prec].T
                zp_v_rows = prec_T @ V_cur
                zp_hv_rows = prec_T @ S_cur
                if c0_sign < 0.0:
                    zp_v_rows[0] = -zp_v_rows[0]
                    zp_hv_rows[0] = -zp_hv_rows[0]
                ritz_out["z_prec_evecs"] = np.ascontiguousarray(zp_v_rows.T, dtype=np.float64)
                ritz_out["z_prec_H_evecs"] = np.ascontiguousarray(zp_hv_rows.T, dtype=np.float64)
            else:
                ritz_out["z_prec_evecs"] = ritz_out["ritz_evecs"]
                ritz_out["z_prec_H_evecs"] = ritz_out["ritz_H_evecs"]
        if n_sigma_out is not None:
            n_sigma_out.append(sigma_calls)
        if return_low_space:
            return float(e0), c0, low_evals, low_evecs, low_res
        return float(e0), c0

    def solve_z_vector(
        self,
        h1_cas: np.ndarray,
        eri_cas: np.ndarray,
        e0_cas: float,
        c0: np.ndarray,
        h1_eff_pdft: np.ndarray,
        eri_eff_pdft: np.ndarray,
        *,
        h1_cas_diff: Optional[np.ndarray] = None,
        h1_eff_diff: Optional[np.ndarray] = None,
        tol: float = 1.0e-10,
        max_iter: int = 400,
        low_evals: Optional[np.ndarray] = None,
        low_evecs: Optional[np.ndarray] = None,
        low_res: Optional[np.ndarray] = None,
        low_H_evecs: Optional[np.ndarray] = None,
        z_init: Optional[np.ndarray] = None,
        low_res_defl_tol: float = 1.0e-6,
        n_sigma_out: Optional[List[int]] = None,
        use_fortran_kernel: Optional[bool] = None,
        n_threads: Optional[int] = None,
        allow_indefinite: bool = False,
        z_reg_ha: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Solve ``(H_cas - E_0) z = -2 P_perp H_eff_pdft c0`` using deflated PCG."""
        sigma_calls = 0
        if self.n_dets <= 1:
            if n_sigma_out is not None:
                n_sigma_out.append(sigma_calls)
            return np.zeros(self.n_dets, dtype=np.float64), 0.0

        h_c_d_use = None
        if h1_cas_diff is not None and np.size(h1_cas_diff) > 0:
            hc_ds = 0.5 * (np.asarray(h1_cas_diff, dtype=np.float64) + np.asarray(h1_cas_diff, dtype=np.float64).T)
            if float(np.max(np.abs(hc_ds))) > 1.0e-14:
                h_c_d_use = hc_ds
        h_e_d_use = None
        if h1_eff_diff is not None and np.size(h1_eff_diff) > 0:
            he_ds = 0.5 * (np.asarray(h1_eff_diff, dtype=np.float64) + np.asarray(h1_eff_diff, dtype=np.float64).T)
            if float(np.max(np.abs(he_ds))) > 1.0e-14:
                h_e_d_use = he_ds

        has_sym_kern = _FCI_KERNEL is not None and hasattr(_FCI_KERNEL, "fci_apply_h_act_sym")
        use_sym_kern = has_sym_kern if use_fortran_kernel is None else bool(use_fortran_kernel and has_sym_kern)
        h_eff_p, eri_p, _ = self._pack_h_and_eri(h1_eff_pdft, eri_eff_pdft)
        sigma_calls += 1
        if use_sym_kern:
            sigma_pdft = self._sigma_fortran_sym(c0, self._last_h_eff_sym_ge, self._last_eri_sym_ge, n_threads=n_threads)
        else:
            sigma_pdft = self._sigma(c0, h_eff_p, eri_p)
        if h_e_d_use is not None:
            sigma_pdft = sigma_pdft + self._apply_spin_diff_1e(c0, h_e_d_use)
        g_ci = 2.0 * sigma_pdft
        rhs = -(g_ci - float(np.dot(c0, g_ci)) * c0)
        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm < 1.0e-15:
            if n_sigma_out is not None:
                n_sigma_out.append(sigma_calls)
            return np.zeros(self.n_dets, dtype=np.float64), 0.0

        h_eff_c, eri_c, h_s_c = self._pack_h_and_eri(h1_cas, eri_cas)
        h_eff_c_ge, eri_c_ge = self._last_h_eff_sym_ge, self._last_eri_sym_ge

        def _apply_h_cas(vec: np.ndarray) -> np.ndarray:
            nonlocal sigma_calls
            sigma_calls += 1
            if use_sym_kern:
                out_v = self._sigma_fortran_sym(vec, h_eff_c_ge, eri_c_ge, n_threads=n_threads)
            else:
                out_v = self._sigma(vec, h_eff_c, eri_c)
            if h_c_d_use is not None:
                out_v = out_v + self._apply_spin_diff_1e(vec, h_c_d_use)
            return out_v

        if self.n_dets <= 256:
            H = np.empty((self.n_dets, self.n_dets), dtype=np.float64)
            eye = np.eye(self.n_dets, dtype=np.float64)
            for idx_col in range(self.n_dets):
                H[:, idx_col] = _apply_h_cas(eye[idx_col])
            H = 0.5 * (H + H.T)
            A = H - float(e0_cas) * eye
            P = eye - np.outer(c0, c0)
            A_perp = P @ A @ P
            evals, evecs = np.linalg.eigh(A_perp)
            keep = np.abs(1.0 - np.abs(evecs.T @ c0)) > 1.0e-6
            inv_vals = np.where(keep & (np.abs(evals) > 1.0e-12), 1.0 / np.where(np.abs(evals) > 1.0e-12, evals, 1.0), 0.0)
            z = evecs @ (inv_vals * (evecs.T @ rhs))
            z -= float(np.dot(c0, z)) * c0
            res = A @ z - rhs
            res -= float(np.dot(c0, res)) * c0
            if n_sigma_out is not None:
                n_sigma_out.append(sigma_calls)
            return z, float(np.linalg.norm(res))

        # Exact 2-level Ritz-preconditioned PCG on the full c0-orthogonal space P0
        _ = low_res_defl_tol, low_res, low_evals
        q_all: List[np.ndarray] = [c0.copy()]
        can_reuse_h = (
            low_H_evecs is not None
            and low_evecs is not None
            and low_H_evecs.shape == low_evecs.shape
        )
        hq_all: List[np.ndarray] = [float(e0_cas) * c0] if can_reuse_h else []
        exc_vecs: List[np.ndarray] = []
        h_exc_vecs: List[np.ndarray] = []
        if low_evecs is not None and low_evecs.ndim == 2:
            for k in range(1, low_evecs.shape[1]):
                vk = low_evecs[:, k].copy()
                hk = low_H_evecs[:, k].copy() if can_reuse_h else None
                max_dot = 0.0
                for idx_q, q in enumerate(q_all):
                    dot_q = float(np.dot(q, vk))
                    if abs(dot_q) > max_dot:
                        max_dot = abs(dot_q)
                    vk -= dot_q * q
                    if hk is not None:
                        hk -= dot_q * hq_all[idx_q]
                if can_reuse_h and max_dot > 1.0e-6:
                    can_reuse_h = False
                nrm = float(np.linalg.norm(vk))
                if nrm > 1.0e-6:
                    vk_n = vk / nrm
                    q_all.append(vk_n)
                    exc_vecs.append(vk_n)
                    if hk is not None and can_reuse_h:
                        hk_n = hk / nrm
                        hq_all.append(hk_n)
                        h_exc_vecs.append(hk_n)

        V_neg = np.zeros((self.n_dets, 0), dtype=np.float64)
        H_neg = np.zeros((self.n_dets, 0), dtype=np.float64)
        inv_ew_neg = np.zeros(0, dtype=np.float64)
        if exc_vecs:
            V_exc_all = np.column_stack(exc_vecs)
            if can_reuse_h and len(h_exc_vecs) == len(exc_vecs):
                H_exc_all = np.column_stack(h_exc_vecs)
            else:
                H_exc_all = np.column_stack([_apply_h_cas(V_exc_all[:, j]) for j in range(V_exc_all.shape[1])])
            A_exc = 0.5 * (V_exc_all.T @ H_exc_all + H_exc_all.T @ V_exc_all) - float(e0_cas) * np.eye(V_exc_all.shape[1])
            ew, ev = np.linalg.eigh(A_exc)
            reg2 = float(z_reg_ha) * float(z_reg_ha)
            if allow_indefinite:
                neg_mask = ew < -1.0e-11
                if np.any(neg_mask):
                    V_neg = np.ascontiguousarray(V_exc_all @ ev[:, neg_mask], dtype=np.float64)
                    H_neg = np.ascontiguousarray(H_exc_all @ ev[:, neg_mask], dtype=np.float64)
                    ew_n = ew[neg_mask]
                    inv_ew_neg = ew_n / (ew_n * ew_n + reg2) if reg2 > 0.0 else (1.0 / ew_n)
            keep = ew > 1.0e-11
            if np.any(keep):
                V_exc = np.ascontiguousarray(V_exc_all @ ev[:, keep], dtype=np.float64)
                H_exc = np.ascontiguousarray(H_exc_all @ ev[:, keep], dtype=np.float64)
                ew_p = ew[keep]
                inv_ew = ew_p / (ew_p * ew_p + reg2) if reg2 > 0.0 else (1.0 / ew_p)
            else:
                V_exc = np.zeros((self.n_dets, 0), dtype=np.float64)
                H_exc = np.zeros((self.n_dets, 0), dtype=np.float64)
                inv_ew = np.zeros(0, dtype=np.float64)
        else:
            V_exc = np.zeros((self.n_dets, 0), dtype=np.float64)
            H_exc = np.zeros((self.n_dets, 0), dtype=np.float64)
            inv_ew = np.zeros(0, dtype=np.float64)

        diag_h = self._slater_condon_diag(h_s_c, eri_cas, h_diff=h_c_d_use)
        inv_prec = 1.0 / np.maximum(diag_h - float(e0_cas), 1.0e-3)

        def _proj0(v: np.ndarray) -> np.ndarray:
            return v - float(np.dot(c0, v)) * c0

        has_neg = V_neg.shape[1] > 0

        def _matvec(v: np.ndarray) -> np.ndarray:
            v0 = _proj0(v)
            return _proj0(_apply_h_cas(v0) - float(e0_cas) * v0)

        def _precond(r_vec: np.ndarray) -> np.ndarray:
            if V_exc.shape[1] > 0:
                c_r = V_exc.T @ r_vec
                r_hi = r_vec - V_exc @ c_r
                y_hi = r_hi * inv_prec
                y_hi = y_hi - V_exc @ (V_exc.T @ y_hi)
                return _proj0(V_exc @ (inv_ew * c_r) + y_hi)
            return _proj0(r_vec * inv_prec)

        # SPD preconditioner over ALL Ritz modes (V_neg + V_exc) for full-space Lanczos-MINRES
        if has_neg:
            V_all_spd = np.column_stack([V_neg, V_exc]) if V_exc.shape[1] > 0 else V_neg
            inv_abs_neg = 1.0 / np.sqrt(ew_n * ew_n + max(reg2, 1.0e-10))
            inv_abs_pos = (
                1.0 / np.sqrt(ew_p * ew_p + max(reg2, 1.0e-10))
                if V_exc.shape[1] > 0
                else np.zeros(0, dtype=np.float64)
            )
            inv_spd_all = np.concatenate([inv_abs_neg, inv_abs_pos]) if V_exc.shape[1] > 0 else inv_abs_neg
        else:
            V_all_spd = V_exc
            inv_spd_all = inv_ew

        def _precond_spd(r_vec: np.ndarray) -> np.ndarray:
            if V_all_spd.shape[1] > 0:
                c_r = V_all_spd.T @ r_vec
                r_hi = r_vec - V_all_spd @ c_r
                y_hi = r_hi * inv_prec
                y_hi = y_hi - V_all_spd @ (V_all_spd.T @ y_hi)
                return _proj0(V_all_spd @ (inv_spd_all * c_r) + y_hi)
            return _proj0(r_vec * inv_prec)

        if has_neg:
            c_neg = inv_ew_neg * (V_neg.T @ rhs)
            z = _proj0(V_neg @ c_neg)
            if V_exc.shape[1] > 0:
                c_pos = inv_ew * (V_exc.T @ rhs)
                z = _proj0(z + V_exc @ c_pos)
                Hz = H_neg @ c_neg + H_exc @ c_pos
            else:
                Hz = H_neg @ c_neg
            r = _proj0(rhs - _proj0(Hz - float(e0_cas) * z))
        elif V_exc.shape[1] > 0:
            c_init = inv_ew * (V_exc.T @ rhs)
            z = _proj0(V_exc @ c_init)
            r = _proj0(rhs - _proj0(H_exc @ c_init - float(e0_cas) * z))
        else:
            z = np.zeros(self.n_dets, dtype=np.float64)
            r = rhs.copy()

        res_norm = float(np.linalg.norm(r))
        if (not has_neg) and z_init is not None and z_init.shape == (self.n_dets,):
            z_hi = _proj0(np.asarray(z_init, dtype=np.float64))
            if V_exc.shape[1] > 0:
                z_hi = _proj0(z_hi - V_exc @ (V_exc.T @ z_hi))
            z_hi_norm = float(np.linalg.norm(z_hi))
            if z_hi_norm > 1.0e-14:
                Az_hi = _matvec(z_hi)
                denom_z = float(np.dot(z_hi, Az_hi))
                if denom_z > 1.0e-16 * z_hi_norm * z_hi_norm:
                    zr_dot = float(np.dot(z_hi, r))
                    if abs(zr_dot) > 1.0e-15 * z_hi_norm * max(res_norm, 1.0e-15):
                        alpha_opt = zr_dot / denom_z
                        z = _proj0(z + alpha_opt * z_hi)
                        r = _proj0(r - alpha_opt * Az_hi)
                        res_norm = float(np.linalg.norm(r))

        target = max(tol * 0.5, 1.0e-12 * max(1.0, rhs_norm)) if tol >= 1.0e-5 else max(tol * 0.1, 1.0e-12 * max(1.0, rhs_norm))
        stall_count = 0
        best_r = res_norm
        hit_indef = bool(has_neg)
        if (not has_neg) and res_norm > target:
            p_pre = _precond(r)
            d = p_pre.copy()
            rz = float(np.dot(r, p_pre))
            for _ in range(max_iter):
                if res_norm <= target:
                    break
                Ad = _matvec(d)
                dAd = float(np.dot(d, Ad))
                d_n2 = float(np.dot(d, d))
                if dAd <= 1.0e-16 * max(d_n2, 1.0e-30):
                    hit_indef = True
                    break
                alpha = rz / dAd
                z = z + alpha * d
                r = _proj0(r - alpha * Ad)
                res_norm = float(np.linalg.norm(r))
                if res_norm <= target:
                    break
                if res_norm <= tol and res_norm >= best_r * 0.999:
                    stall_count += 1
                    if stall_count >= 3:
                        break
                else:
                    best_r = min(best_r, res_norm)
                    stall_count = 0
                p_pre = _precond(r)
                rz_new = float(np.dot(r, p_pre))
                beta = rz_new / max(rz, 1.0e-30)
                d = _proj0(p_pre + beta * d)
                rz = rz_new

        if allow_indefinite and hit_indef and res_norm > target:
            # Full-space preconditioned Lanczos-MINRES for symmetric indefinite (H_cas - e0_cas)
            max_minres = min(200, int(max_iter))
            u0 = r.copy()
            q0 = _precond_spd(u0)
            b1 = math.sqrt(max(float(np.dot(u0, q0)), 0.0))
            if b1 > 1.0e-15:
                U_cols: List[np.ndarray] = [u0 / b1]
                Q_cols: List[np.ndarray] = [q0 / b1]
                T_mat = np.zeros((max_minres + 1, max_minres), dtype=np.float64)
                n_m = 0
                for j_m in range(max_minres):
                    w = _matvec(Q_cols[j_m])
                    if j_m > 0:
                        b_prev = T_mat[j_m, j_m - 1]
                        T_mat[j_m - 1, j_m] = b_prev
                        w = w - b_prev * U_cols[j_m - 1]
                    a_j = float(np.dot(Q_cols[j_m], w))
                    T_mat[j_m, j_m] = a_j
                    w = _proj0(w - a_j * U_cols[j_m])
                    # Full M-reorthogonalization against previous Lanczos vectors for numerical stability
                    for i_o in range(j_m + 1):
                        ov_o = float(np.dot(Q_cols[i_o], w))
                        if abs(ov_o) > 1.0e-15:
                            w = w - ov_o * U_cols[i_o]
                    q_next = _precond_spd(w)
                    b_next = math.sqrt(max(float(np.dot(w, q_next)), 0.0))
                    T_mat[j_m + 1, j_m] = b_next
                    n_m = j_m + 1
                    e1_rhs = np.zeros(n_m + 1, dtype=np.float64)
                    e1_rhs[0] = b1
                    y_sol, _, _, _ = np.linalg.lstsq(T_mat[: n_m + 1, :n_m], e1_rhs, rcond=None)
                    est_res = float(np.linalg.norm(T_mat[: n_m + 1, :n_m] @ y_sol - e1_rhs))
                    if est_res <= target or b_next <= 1.0e-14:
                        break
                    U_cols.append(w / b_next)
                    Q_cols.append(q_next / b_next)
                if n_m > 0:
                    e1_rhs = np.zeros(n_m + 1, dtype=np.float64)
                    e1_rhs[0] = b1
                    y_sol, _, _, _ = np.linalg.lstsq(T_mat[: n_m + 1, :n_m], e1_rhs, rcond=None)
                    dz = np.zeros(self.n_dets, dtype=np.float64)
                    for j_m in range(n_m):
                        dz += float(y_sol[j_m]) * Q_cols[j_m]
                    z = _proj0(z + dz)

        z = _proj0(z)
        true_res = _proj0(_apply_h_cas(z) - float(e0_cas) * z - rhs)
        if n_sigma_out is not None:
            n_sigma_out.append(sigma_calls)
        return z, float(np.linalg.norm(true_res))

    def make_rdm1_spin_diff(self, c_vec: np.ndarray) -> np.ndarray:
        """Return active spin-density matrix ``dm1_alpha - dm1_beta`` (``norb x norb``)."""
        norb = self.norb
        if norb == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.n_dets == 1:
            if self.na == norb and self.nb == 0:
                return np.eye(norb, dtype=np.float64)
            return np.zeros((norb, norb), dtype=np.float64)
        C = c_vec.reshape(self.n_a_det, self.n_b_det)
        CT = np.ascontiguousarray(C.T)
        dm1_s = np.zeros((norb, norb), dtype=np.float64)
        for k, (p, q) in enumerate(self.pair_indices):
            ea = float(np.sum(C * self.esym_a[k].dot(C)))
            eb = float(np.sum(CT * self.esym_b[k].dot(CT)))
            diff = ea - eb
            if p == q:
                dm1_s[p, p] = diff
            else:
                dm1_s[p, q] = 0.5 * diff
                dm1_s[q, p] = 0.5 * diff
        return dm1_s

    def make_rdm12(self, c_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact active spin-summed ``(dm1, dm2)`` in chemists' 8-fold notation."""
        norb = self.norb
        if norb == 0:
            return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0, 0, 0), dtype=np.float64)
        if self.n_dets == 1:
            dm1 = np.zeros((norb, norb), dtype=np.float64)
            dm2 = np.zeros((norb, norb, norb, norb), dtype=np.float64)
            if self.na == norb and self.nb == norb:
                np.fill_diagonal(dm1, 2.0)
                for p in range(norb):
                    for r in range(norb):
                        dm2[p, p, r, r] += 4.0
                        dm2[p, r, r, p] -= 2.0
            elif self.na == norb and self.nb == 0:
                np.fill_diagonal(dm1, 1.0)
                for p in range(norb):
                    for r in range(norb):
                        dm2[p, p, r, r] += 1.0
                        dm2[p, r, r, p] -= 1.0
            return dm1, dm2

        D = self._apply_esym_all(c_vec)
        M2 = D @ D.T
        return self._rdm12_from_D_and_M2(c_vec, D, c_vec, M2, self_mode=True)

    def make_transition_rdm1_sym(
        self,
        c_bra: np.ndarray,
        c_ket: np.ndarray,
        *,
        D_bra: Optional[np.ndarray] = None,
        D_ket: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact symmetrized active transition 1-RDM ``0.5 * (<bra|E_pq|ket> + <ket|E_pq|bra>)``."""
        norb = self.norb
        if norb == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.n_dets == 1:
            ov = float(np.dot(np.asarray(c_bra, dtype=np.float64).ravel(), np.asarray(c_ket, dtype=np.float64).ravel()))
            occ = 2.0 if (self.na == norb and self.nb == norb) else (1.0 if (self.na == norb and self.nb == 0) else 0.0)
            return ov * occ * np.eye(norb, dtype=np.float64)
        vb = np.asarray(c_bra, dtype=np.float64).ravel()
        vk = np.asarray(c_ket, dtype=np.float64).ravel()
        Dk = D_ket if D_ket is not None else self._apply_esym_all(vk)
        if D_bra is not None:
            d1_vec = 0.5 * (Dk @ vb + D_bra @ vk)
        else:
            # E_sym[p,q] = E_pq + E_qp (p<q) is symmetric, so <bra|E_sym|ket> == <ket|E_sym|bra>
            d1_vec = Dk @ vb
        dm1 = np.zeros((norb, norb), dtype=np.float64)
        for k, (p, q) in enumerate(self.pair_indices):
            if p == q:
                dm1[p, p] = float(d1_vec[k])
            else:
                val = 0.5 * float(d1_vec[k])
                dm1[p, q] = val
                dm1[q, p] = val
        return dm1

    def make_transition_rdm1_spin_diff_sym(
        self,
        c_bra: np.ndarray,
        c_ket: np.ndarray,
    ) -> np.ndarray:
        """Compute symmetrized active transition spin-difference 1-RDM ``0.5 * (<bra|E^a-E^b|ket> + (bra<->ket))``."""
        norb = self.norb
        if norb == 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.n_dets == 1:
            ov = float(np.dot(np.asarray(c_bra, dtype=np.float64).ravel(), np.asarray(c_ket, dtype=np.float64).ravel()))
            if self.na == norb and self.nb == 0:
                return ov * np.eye(norb, dtype=np.float64)
            return np.zeros((norb, norb), dtype=np.float64)
        Cb = np.asarray(c_bra, dtype=np.float64).reshape(self.n_a_det, self.n_b_det)
        Ck = np.asarray(c_ket, dtype=np.float64).reshape(self.n_a_det, self.n_b_det)
        CbT = np.ascontiguousarray(Cb.T)
        CkT = np.ascontiguousarray(Ck.T)
        dm1_s = np.zeros((norb, norb), dtype=np.float64)
        for k, (p, q) in enumerate(self.pair_indices):
            ea = float(np.sum(Cb * self.esym_a[k].dot(Ck)))
            eb = float(np.sum(CbT * self.esym_b[k].dot(CkT)))
            diff = ea - eb
            if p == q:
                dm1_s[p, p] = diff
            else:
                dm1_s[p, q] = 0.5 * diff
                dm1_s[q, p] = 0.5 * diff
        return dm1_s

    def make_transition_rdm12_sym(
        self,
        c_vec: np.ndarray,
        z_vec: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute symmetrized Z-vector transition RDMs ``0.5 * (<z|E|c> + <c|E|z>)``."""
        norb = self.norb
        if self.n_dets <= 1 or norb == 0:
            return np.zeros((norb, norb), dtype=np.float64), np.zeros((norb, norb, norb, norb), dtype=np.float64)
        D = self._apply_esym_all(c_vec)
        Z = self._apply_esym_all(z_vec)
        M2 = 0.5 * (Z @ D.T + D @ Z.T)
        return self._rdm12_from_D_and_M2(z_vec, D, z_vec, M2, self_mode=False)

    def _rdm12_from_D_and_M2(
        self,
        bra_vec: np.ndarray,
        D_ket: np.ndarray,
        _unused: np.ndarray,
        M2: np.ndarray,
        *,
        self_mode: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        norb = self.norb
        dm1 = np.zeros((norb, norb), dtype=np.float64)
        d1_vec = D_ket @ bra_vec
        for k, (p, q) in enumerate(self.pair_indices):
            if p == q:
                dm1[p, p] = float(d1_vec[k])
            else:
                val = 0.5 * float(d1_vec[k])
                dm1[p, q] = val
                dm1[q, p] = val

        dm2 = np.zeros((norb, norb, norb, norb), dtype=np.float64)
        for k, (p, q) in enumerate(self.pair_indices):
            for l in range(k, self.n_pairs):
                r, s = self.pair_indices[l]
                m_val = float(M2[k, l])
                if p == q and r == s:
                    delta_val = dm1[p, p] if p == r else 0.0
                    g_val = m_val - delta_val
                    dm2[p, p, r, r] = g_val
                    dm2[r, r, p, p] = g_val
                elif p < q and r == s:
                    d_term = (dm1[p, r] if q == r else 0.0) + (dm1[q, r] if p == r else 0.0)
                    g_val = 0.5 * (m_val - d_term)
                    dm2[p, q, r, r] = g_val
                    dm2[q, p, r, r] = g_val
                    dm2[r, r, p, q] = g_val
                    dm2[r, r, q, p] = g_val
                elif p == q and r < s:
                    d_term = (dm1[p, s] if p == r else 0.0) + (dm1[p, r] if p == s else 0.0)
                    g_val = 0.5 * (m_val - d_term)
                    dm2[p, p, r, s] = g_val
                    dm2[p, p, s, r] = g_val
                    dm2[r, s, p, p] = g_val
                    dm2[s, r, p, p] = g_val
                else:
                    d_term = (
                        (dm1[p, s] if q == r else 0.0)
                        + (dm1[q, s] if p == r else 0.0)
                        + (dm1[p, r] if q == s else 0.0)
                        + (dm1[q, r] if p == s else 0.0)
                    )
                    g_val = 0.25 * (m_val - d_term)
                    dm2[p, q, r, s] = g_val
                    dm2[q, p, r, s] = g_val
                    dm2[p, q, s, r] = g_val
                    dm2[q, p, s, r] = g_val
                    dm2[r, s, p, q] = g_val
                    dm2[s, r, p, q] = g_val
                    dm2[r, s, q, p] = g_val
                    dm2[s, r, q, p] = g_val
        return dm1, dm2


_CAS_ENGINE_CACHE: Dict[Tuple[int, int, int], "_ActiveCASCIZVectorEngine"] = {}


def _get_cas_engine(norb: int, nelec_act: Tuple[int, int]) -> "_ActiveCASCIZVectorEngine":
    """Return a cached ``_ActiveCASCIZVectorEngine`` with prebuilt sparse excitation operators."""
    key = (int(norb), int(nelec_act[0]), int(nelec_act[1]))
    eng = _CAS_ENGINE_CACHE.get(key)
    if eng is None:
        eng = _ActiveCASCIZVectorEngine(key[0], (key[1], key[2]))
        _CAS_ENGINE_CACHE[key] = eng
    return eng


@dataclass
class FrozenSlabPDFTContext:
    """Precomputed frozen-environment S1 slab context for Option J1 OO-MC-PDFT.

    Stores the frozen environment classical energy ``e_env_cl_ha``, modified S1 core
    operator ``h_act_cl``, back-projection ``L_backproj``, quadrature ``grid``, and cached
    grid-point ``(rho_env, grad_rho_env)`` evaluated once per geometry so iterative OO
    gradient calls stay 100% PySCF-free and in memory.
    """

    ab_ints: Any
    embedded_ints: Any
    L_backproj: np.ndarray
    ao_eval: AOBasisEvaluator
    grid: MolecularGrid
    e_env_cl_ha: float
    h_act_cl: np.ndarray
    rho_env: np.ndarray
    grad_rho_env: np.ndarray
    n_env_orb: int
    n_ao_full: int
    n_ao_act: int
    setup_wall_time_s: float
    ao_cache: Optional[CachedAOGrid] = None
    setup_breakdown: Dict[str, float] = field(default_factory=dict)
    rho_env_a: Optional[np.ndarray] = None
    rho_env_b: Optional[np.ndarray] = None
    grad_rho_env_a: Optional[np.ndarray] = None
    grad_rho_env_b: Optional[np.ndarray] = None
    is_spin_resolved_env: bool = False

    def close(self) -> None:
        """Release any memmap-backed ``ao_cache`` resources owned by this slab context."""
        if self.ao_cache is not None and hasattr(self.ao_cache, "close"):
            self.ao_cache.close()


def build_frozen_slab_pdft_context(
    ab_ints: Any,
    embedded_ints: Any,
    C_env_orth: np.ndarray,
    L_backproj: np.ndarray,
    all_atom_z: Sequence[int],
    all_atom_xyz: Sequence[Sequence[float]],
    *,
    coulomb_eval_fn: Callable[[np.ndarray], np.ndarray],
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    batch_size: int = 2048,
    r2_cutoff_exp: Optional[float] = None,
    cache_ao_grid: bool = True,
    ao_cache_max_mb: float = 1024.0,
    allow_ao_cache_memmap: bool = False,
    scratch_dir: Optional[Union[str, Path]] = None,
    env_spin_channels: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> FrozenSlabPDFTContext:
    """Build Option J1 frozen-environment Option S1 context once per slab geometry.

    Calls ``coulomb_eval_fn(D_env)`` exactly once and caches ``(rho_env, grad_rho_env)``
    on ``grid`` (~10.6 MB on 15-atom NO/Ni(100)) so zero PySCF/full-cluster Coulomb calls
    occur inside orbital-gradient or optimizer steps. Populates ``ao_cache`` in the active
    embedded basis inside the same quadrature pass by default (``cache_ao_grid=True``,
    memory-capped by ``ao_cache_max_mb=1024.0``). When ``env_spin_channels = (C_ea, w_ea,
    C_eb, w_eb)`` is provided (Stage M6 ``R9b``), caches exact spin-resolved environment
    densities ``(rho_env_a, rho_env_b, grad_rho_env_a, grad_rho_env_b)``.
    """
    t0 = time.perf_counter()
    C_env = np.asarray(C_env_orth, dtype=np.float64)
    L_bp = np.asarray(L_backproj, dtype=np.float64)
    is_spin_env = env_spin_channels is not None
    if is_spin_env:
        C_ea = np.asarray(env_spin_channels[0], dtype=np.float64)
        w_ea = np.asarray(env_spin_channels[1], dtype=np.float64)
        C_eb = np.asarray(env_spin_channels[2], dtype=np.float64)
        w_eb = np.asarray(env_spin_channels[3], dtype=np.float64)
        D_ea = (C_ea * w_ea[None, :]) @ C_ea.T if C_ea.shape[1] > 0 else np.zeros((ab_ints.nao, ab_ints.nao), dtype=np.float64)
        D_eb = (C_eb * w_eb[None, :]) @ C_eb.T if C_eb.shape[1] > 0 else np.zeros((ab_ints.nao, ab_ints.nao), dtype=np.float64)
        D_env = D_ea + D_eb
        has_env_density = bool(C_ea.shape[1] > 0 or C_eb.shape[1] > 0)
        n_env_orb_cnt = int(C_ea.shape[1] + C_eb.shape[1])
    else:
        C_ea = w_ea = C_eb = w_eb = None
        D_env = 2.0 * (C_env @ C_env.T) if C_env.shape[1] > 0 else np.zeros((ab_ints.nao, ab_ints.nao), dtype=np.float64)
        has_env_density = bool(C_env.shape[1] > 0)
        n_env_orb_cnt = int(C_env.shape[1])

    t_j0 = time.perf_counter()
    J_env_full = np.asarray(coulomb_eval_fn(D_env), dtype=np.float64) if has_env_density else np.zeros_like(ab_ints.h)
    e_env_cl = (
        float(ab_ints.vnn)
        + float(np.sum(ab_ints.h * D_env))
        + 0.5 * float(np.sum(D_env * J_env_full))
    )
    h_act_cl = L_bp.T @ (ab_ints.h + J_env_full) @ L_bp
    h_act_cl = 0.5 * (h_act_cl + h_act_cl.T)
    j_env_s = float(time.perf_counter() - t_j0)

    t_g0 = time.perf_counter()
    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ab_ints.basis, n_prim=n_prim)
    mol_grid = (
        grid
        if grid is not None
        else build_molecular_grid(
            all_atom_z,
            all_atom_xyz,
            grid_level=grid_level,
            grid_prune=grid_prune,
            radii_adjust=radii_adjust,
        )
    )
    grid_build_s = float(time.perf_counter() - t_g0)

    t_rho0 = time.perf_counter()
    n_g = mol_grid.n_points
    rho_env = np.zeros(n_g, dtype=np.float64)
    grad_rho_env = np.zeros((3, n_g), dtype=np.float64)
    rho_env_a = np.zeros(n_g, dtype=np.float64) if is_spin_env else None
    rho_env_b = np.zeros(n_g, dtype=np.float64) if is_spin_env else None
    grad_rho_env_a = np.zeros((3, n_g), dtype=np.float64) if is_spin_env else None
    grad_rho_env_b = np.zeros((3, n_g), dtype=np.float64) if is_spin_env else None
    n_ao_act = int(L_bp.shape[1]) if L_bp.ndim == 2 else int(embedded_ints.nao)
    use_r2_cut = r2_cutoff_exp is not None and isinstance(ao_eval, STO6GAOEvaluator)

    ao_cache: Optional[CachedAOGrid] = None
    ao_v_buf: Optional[np.ndarray] = None
    ao_g_buf: Optional[np.ndarray] = None
    ao_s_mode = "memory"
    ao_s_files: Tuple[str, ...] = ()
    ao_m_dir: Optional[str] = None
    if cache_ao_grid:
        est_mb = (4.0 * float(n_g) * float(n_ao_act) * 8.0) / (1024.0 * 1024.0)
        if est_mb <= float(ao_cache_max_mb) or allow_ao_cache_memmap:
            ao_v_buf, ao_g_buf, ao_s_mode, ao_s_files, ao_m_dir = _alloc_ao_grid_buffers(
                n_g,
                n_ao_act,
                allow_memmap=(est_mb > float(ao_cache_max_mb)),
                scratch_dir=scratch_dir,
            )

    if has_env_density or ao_v_buf is not None:
        for s0 in range(0, n_g, batch_size):
            s1 = min(s0 + batch_size, n_g)
            n_b = s1 - s0
            if use_r2_cut:
                ao_v, ao_g = ao_eval.eval_ao_and_grad(mol_grid.coords[s0:s1], r2_cutoff_exp=r2_cutoff_exp)
            else:
                ao_v, ao_g = ao_eval.eval_ao_and_grad(mol_grid.coords[s0:s1])
            if is_spin_env:
                if C_ea is not None and C_ea.shape[1] > 0:
                    phi_ea = ao_v @ C_ea
                    wphi_ea = phi_ea * w_ea[None, :]
                    rho_env_a[s0:s1] = np.sum(wphi_ea * phi_ea, axis=1)
                    for d in range(3):
                        grad_rho_env_a[d, s0:s1] = 2.0 * np.sum(wphi_ea * (ao_g[d] @ C_ea), axis=1)
                if C_eb is not None and C_eb.shape[1] > 0:
                    phi_eb = ao_v @ C_eb
                    wphi_eb = phi_eb * w_eb[None, :]
                    rho_env_b[s0:s1] = np.sum(wphi_eb * phi_eb, axis=1)
                    for d in range(3):
                        grad_rho_env_b[d, s0:s1] = 2.0 * np.sum(wphi_eb * (ao_g[d] @ C_eb), axis=1)
                rho_env[s0:s1] = rho_env_a[s0:s1] + rho_env_b[s0:s1]
                grad_rho_env[:, s0:s1] = grad_rho_env_a[:, s0:s1] + grad_rho_env_b[:, s0:s1]
            elif C_env.shape[1] > 0:
                phi_env = ao_v @ C_env
                rho_env[s0:s1] = 2.0 * np.sum(phi_env * phi_env, axis=1)
                for d in range(3):
                    gphi_env = ao_g[d] @ C_env
                    grad_rho_env[d, s0:s1] = 4.0 * np.sum(phi_env * gphi_env, axis=1)
            if ao_v_buf is not None and ao_g_buf is not None:
                ao_v_buf[s0:s1] = ao_v @ L_bp
                ao_g_buf[:, s0:s1, :] = (
                    ao_g.reshape(3 * n_b, L_bp.shape[0]) @ L_bp
                ).reshape(3, n_b, n_ao_act)

    rho_and_cache_s = float(time.perf_counter() - t_rho0)
    if ao_v_buf is not None and ao_g_buf is not None:
        if ao_s_mode == "memmap":
            ao_v_buf.flush()
            ao_g_buf.flush()
        ao_cache = CachedAOGrid(
            ao_v=ao_v_buf,
            ao_g=ao_g_buf,
            n_points=n_g,
            n_ao=n_ao_act,
            memory_mb=float((ao_v_buf.nbytes + ao_g_buf.nbytes) / (1024.0 * 1024.0)),
            build_wall_time_s=rho_and_cache_s,
            r2_cutoff_exp=float(r2_cutoff_exp) if use_r2_cut else None,
            projected=True,
            storage_mode=ao_s_mode,
            _scratch_files=ao_s_files,
            _managed_dir=ao_m_dir,
        )
        if ao_s_files or ao_m_dir:
            weakref.finalize(ao_cache, _cleanup_aogrid_files, ao_s_files, ao_m_dir)

    return FrozenSlabPDFTContext(
        ab_ints=ab_ints,
        embedded_ints=embedded_ints,
        L_backproj=L_bp,
        ao_eval=ao_eval,
        grid=mol_grid,
        e_env_cl_ha=float(e_env_cl),
        h_act_cl=h_act_cl,
        rho_env=rho_env,
        grad_rho_env=grad_rho_env,
        n_env_orb=n_env_orb_cnt,
        n_ao_full=int(ab_ints.nao),
        n_ao_act=int(embedded_ints.nao),
        setup_wall_time_s=float(time.perf_counter() - t0),
        ao_cache=ao_cache,
        setup_breakdown={
            "j_env_s": j_env_s,
            "grid_build_s": grid_build_s,
            "rho_env_and_ao_cache_s": rho_and_cache_s,
            "ao_cache_memory_mb": float(ao_cache.memory_mb) if ao_cache is not None else 0.0,
        },
        rho_env_a=rho_env_a,
        rho_env_b=rho_env_b,
        grad_rho_env_a=grad_rho_env_a,
        grad_rho_env_b=grad_rho_env_b,
        is_spin_resolved_env=is_spin_env,
    )


@dataclass
class MCPDFTOrbitalGradientResult:
    """Analytic Variant O1 OO-MC-PDFT energy and masked horizontal orbital gradient."""

    functional: str
    energy_ha: float
    e_vnn_ha: float
    e_1e_ha: float
    e_coulomb_ha: float
    e_ot_ha: float
    e_ot_x_ha: float
    e_ot_c_ha: float
    e_cas_ha: float
    g_xi: np.ndarray
    g_u_proj_parts: List[np.ndarray]
    gx_raw: np.ndarray
    tangent: Any
    gauge_grad_inf_norm: float
    grad_pdft_norm_l2: float
    grad_pdft_norm_inf: float
    z_vector_norm: float
    z_vector_residual: float
    civec: np.ndarray
    dm1_act: np.ndarray
    dm2_act: np.ndarray
    n_elec_integrated: float
    min_pi_raw: float
    n_pi_clamped: int
    frac_r_gt_1_15: float
    wall_time_s: float
    diag_hess_blocks: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    e_ot_by_atom: Optional[np.ndarray] = None
    z_vec: Optional[np.ndarray] = None
    low_evecs: Optional[np.ndarray] = None
    D_tot_ao: Optional[np.ndarray] = None
    Ci: Optional[np.ndarray] = None
    Ca: Optional[np.ndarray] = None
    ritz_evecs: Optional[np.ndarray] = None


def _pullback_lowdin(X: np.ndarray, S: np.ndarray, G_C: np.ndarray) -> np.ndarray:
    """Exact reverse-mode gradient pull-back through symmetric Lowdin orthogonalization."""
    if X.shape[1] == 0:
        return np.zeros_like(X)
    G = 0.5 * (X.T @ S @ X + (X.T @ S @ X).T)
    w, v = np.linalg.eigh(G)
    w_safe = np.maximum(w, 1.0e-14)
    sw = np.sqrt(w_safe)
    inv_sqrt = 1.0 / sw
    T = (v * inv_sqrt[None, :]) @ v.T

    M = X.T @ G_C
    M_v = v.T @ M @ v
    M_sym = 0.5 * (M_v + M_v.T)
    denom = (sw[:, None] * sw[None, :]) * (sw[:, None] + sw[None, :])
    B_v = -M_sym / denom
    B_G = v @ B_v @ v.T
    return G_C @ T + 2.0 * (S @ X @ B_G)


def _sequential_lowdin_pullback(
    Xi: np.ndarray,
    Xa: np.ndarray,
    S: np.ndarray,
    G_Ci: np.ndarray,
    G_Ca: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pull back ``(dE/dCi, dE/dCa)`` sequentially through ``MaskedVB`` orthogonalization."""
    n = S.shape[0]
    if Xi.shape[1] > 0:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ti = (vi * (np.maximum(wi, 1.0e-14) ** -0.5)[None, :]) @ vi.T
        Ci = Xi @ Ti
    else:
        Ci = np.zeros((n, 0), dtype=np.float64)

    if Xa.shape[1] > 0:
        Y = Xa - Ci @ (Ci.T @ S @ Xa) if Ci.shape[1] > 0 else Xa.copy()
        G_Y = _pullback_lowdin(Y, S, G_Ca)
        G_Xa = G_Y - S @ (Ci @ (Ci.T @ G_Y)) if Ci.shape[1] > 0 else G_Y
    else:
        G_Y = np.zeros((n, 0), dtype=np.float64)
        G_Xa = np.zeros((n, 0), dtype=np.float64)

    if Xi.shape[1] > 0:
        if Xa.shape[1] > 0:
            G_Ci_tot = G_Ci - (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S) @ Ci
        else:
            G_Ci_tot = G_Ci
        G_Xi = _pullback_lowdin(Xi, S, G_Ci_tot)
    else:
        G_Xi = np.zeros((n, 0), dtype=np.float64)

    return G_Xi, G_Xa


def _infer_atom_coords_and_z(ints: Any) -> Tuple[List[int], List[List[float]]]:
    """Recover per-atom atomic numbers and coordinates from ``ints`` metadata or ``ints.basis``."""
    charges = getattr(ints, "charges", None)
    coords = getattr(ints, "coords", None)
    if charges is not None and coords is not None:
        return (
            [int(round(float(z))) for z in charges],
            [[float(c) for c in row] for row in coords],
        )
    if hasattr(ints, "za") and hasattr(ints, "zb"):
        centers = [list(map(float, bf.center)) for bf in ints.basis]
        c0 = centers[0]
        c1 = next((c for c in centers if np.linalg.norm(np.array(c) - np.array(c0)) > 1.0e-8), c0)
        return [int(round(float(ints.za))), int(round(float(ints.zb)))], [c0, c1]
    _SYM_TO_Z = {
        "H": 1, "HE": 2, "LI": 3, "BE": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "NE": 10,
        "NA": 11, "MG": 12, "AL": 13, "SI": 14, "P": 15, "S": 16, "CL": 17, "AR": 18,
        "K": 19, "CA": 20, "SC": 21, "TI": 22, "V": 23, "CR": 24, "MN": 25, "FE": 26,
        "CO": 27, "NI": 28, "CU": 29, "ZN": 30,
    }
    n_at = int(np.max(ints.atom_of)) + 1
    z_list = [0] * n_at
    xyz_list = [[0.0, 0.0, 0.0] for _ in range(n_at)]
    seen = [False] * n_at
    for ia, bf in zip(ints.atom_of, ints.basis):
        idx = int(ia)
        if not seen[idx]:
            sym = str(getattr(bf, "atom_symbol", "") or "").strip().upper()
            z_val = getattr(bf, "atom_z", None)
            if z_val is None and sym not in _SYM_TO_Z:
                raise ValueError("atom_z and atom_xyz must be supplied when ints does not expose charges/coords")
            z_list[idx] = int(z_val) if z_val is not None else int(_SYM_TO_Z[sym])
            xyz_list[idx] = [float(c) for c in bf.center]
            seen[idx] = True
    return z_list, xyz_list


def _assemble_ontop_ao_terms(
    ao_eval: AOBasisEvaluator,
    mol_grid: MolecularGrid,
    Ci_act: np.ndarray,
    Ca_act: np.ndarray,
    dm1_act: np.ndarray,
    dm2_sym: np.ndarray,
    *,
    functional: str,
    rho_floor: float,
    zeta_floor: float,
    batch_size: int,
    L_backproj: Optional[np.ndarray] = None,
    rho_env: Optional[np.ndarray] = None,
    grad_rho_env: Optional[np.ndarray] = None,
    r2_cutoff_exp: Optional[float] = None,
    return_atom_ot: bool = False,
    ao_cache: Optional[CachedAOGrid] = None,
    timing_out: Optional[Dict[str, float]] = None,
    dm1a_act: Optional[np.ndarray] = None,
    dm1b_act: Optional[np.ndarray] = None,
    rho_env_a: Optional[np.ndarray] = None,
    rho_env_b: Optional[np.ndarray] = None,
    grad_rho_env_a: Optional[np.ndarray] = None,
    grad_rho_env_b: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Stream grid batches to compute ``E_ot``, ``(V_ot_inact, V_ot_act)``, active 2-RDM grad, and ``V_eff_int``."""
    t_fn0 = time.perf_counter()
    t_ao_eval_s = 0.0
    t_lbp_s = 0.0
    t_xc_s = 0.0
    func = functional.lower()
    need_gpi = func == "ftpbe"
    is_spin_env = (
        rho_env_a is not None
        and rho_env_b is not None
        and grad_rho_env_a is not None
        and grad_rho_env_b is not None
    )
    nao = int(Ca_act.shape[0]) if Ca_act.shape[0] > 0 else int(Ci_act.shape[0])
    n_a = int(Ca_act.shape[1])
    n_g = mol_grid.n_points
    use_cache = (
        ao_cache is not None
        and ao_cache.n_points == n_g
        and ao_cache.n_ao == nao
        and (ao_cache.projected == (L_backproj is not None))
    )
    use_r2_cut = r2_cutoff_exp is not None and isinstance(ao_eval, STO6GAOEvaluator)
    atom_idx_arr = mol_grid.atom_indices if (return_atom_ot and mol_grid.atom_indices is not None) else None
    n_atoms_grid = int(np.max(atom_idx_arr)) + 1 if (atom_idx_arr is not None and atom_idx_arr.size > 0) else 0
    e_ot_by_atom = np.zeros(n_atoms_grid, dtype=np.float64) if n_atoms_grid > 0 else None

    V_inact = np.zeros((nao, nao), dtype=np.float64)
    V_act = np.zeros((nao, nao), dtype=np.float64)
    V_act_a = np.zeros((nao, nao), dtype=np.float64) if is_spin_env else None
    V_act_b = np.zeros((nao, nao), dtype=np.float64) if is_spin_env else None
    G_Ca_ot2 = np.zeros((nao, n_a), dtype=np.float64)
    n_i = int(Ci_act.shape[1])
    C_ia = np.ascontiguousarray(np.hstack([Ci_act, Ca_act])) if (n_i > 0 and n_a > 0) else None
    if n_a > 0:
        p_idx, q_idx = np.triu_indices(n_a)
        w_pair = np.where(p_idx == q_idx, 1.0, 2.0)
        n_pair = len(p_idx)
        G_pk = np.ascontiguousarray(dm2_sym[p_idx[:, None], q_idx[:, None], p_idx[None, :], q_idx[None, :]])
        G_eff_pk = np.zeros((n_pair, n_pair), dtype=np.float64)
    else:
        p_idx = np.zeros(0, dtype=np.intp)
        q_idx = np.zeros(0, dtype=np.intp)
        w_pair = np.zeros(0, dtype=np.float64)
        n_pair = 0
        G_pk = np.zeros((0, 0), dtype=np.float64)
        G_eff_pk = np.zeros((0, 0), dtype=np.float64)

    e_ot_x = 0.0
    e_ot_c = 0.0
    n_elec_int = 0.0
    rho_r_gt_1_15 = 0.0
    min_pi_raw = float("inf")
    n_pi_clamped = 0

    for s0 in range(0, n_g, batch_size):
        s1 = min(s0 + batch_size, n_g)
        c_b = mol_grid.coords[s0:s1]
        w_b = mol_grid.weights[s0:s1]
        n_b = s1 - s0

        if use_cache and ao_cache is not None:
            ao_v = ao_cache.ao_v[s0:s1]
            ao_g = ao_cache.ao_g[:, s0:s1, :]
        else:
            ta = time.perf_counter()
            if use_r2_cut:
                ao_v_raw, ao_g_raw = ao_eval.eval_ao_and_grad(c_b, r2_cutoff_exp=r2_cutoff_exp)
            else:
                ao_v_raw, ao_g_raw = ao_eval.eval_ao_and_grad(c_b)
            tb = time.perf_counter()
            t_ao_eval_s += float(tb - ta)
            if L_backproj is not None:
                ao_v = ao_v_raw @ L_backproj
                ao_g = (ao_g_raw.reshape(3 * n_b, L_backproj.shape[0]) @ L_backproj).reshape(3, n_b, L_backproj.shape[1])
                t_lbp_s += float(time.perf_counter() - tb)
            else:
                ao_v = ao_v_raw
                ao_g = ao_g_raw

        if C_ia is not None:
            phi_ia = ao_v @ C_ia
            gphi_ia = (ao_g.reshape(3 * n_b, nao) @ C_ia).reshape(3, n_b, n_i + n_a)
            phi_i, phi_a = phi_ia[:, :n_i], phi_ia[:, n_i:]
            gphi_i, gphi_a = gphi_ia[:, :, :n_i], gphi_ia[:, :, n_i:]
            rho_i_act = 2.0 * np.sum(phi_i * phi_i, axis=1)
            grho_i_act = 4.0 * np.sum(phi_i[None, :, :] * gphi_i, axis=2)
        elif n_i > 0:
            phi_i = ao_v @ Ci_act
            gphi_i = (ao_g.reshape(3 * n_b, nao) @ Ci_act).reshape(3, n_b, n_i)
            rho_i_act = 2.0 * np.sum(phi_i * phi_i, axis=1)
            grho_i_act = 4.0 * np.sum(phi_i[None, :, :] * gphi_i, axis=2)
            phi_a = np.zeros((n_b, 0), dtype=np.float64)
            gphi_a = np.zeros((3, n_b, 0), dtype=np.float64)
        else:
            rho_i_act = np.zeros(n_b, dtype=np.float64)
            grho_i_act = np.zeros((3, n_b), dtype=np.float64)
            if n_a > 0:
                phi_a = ao_v @ Ca_act
                gphi_a = (ao_g.reshape(3 * n_b, nao) @ Ca_act).reshape(3, n_b, n_a)
            else:
                phi_a = np.zeros((n_b, 0), dtype=np.float64)
                gphi_a = np.zeros((3, n_b, 0), dtype=np.float64)

        if rho_env is not None and grad_rho_env is not None:
            rho_i = rho_env[s0:s1] + rho_i_act
            grho_i = grad_rho_env[:, s0:s1] + grho_i_act
        else:
            rho_i = rho_i_act
            grho_i = grho_i_act

        if n_a > 0:
            D1_phi = phi_a @ dm1_act
            rho_a = np.sum(phi_a * D1_phi, axis=1)
            grho_a = 2.0 * np.sum(gphi_a * D1_phi[None, :, :], axis=2)
            P_pk = phi_a[:, p_idx] * phi_a[:, q_idx]
            P_pk_w = P_pk * w_pair[None, :]
            Q_pk = P_pk_w @ G_pk
            pi_act = 0.5 * np.sum(P_pk_w * Q_pk, axis=1)
            Q3 = np.empty((n_b, n_a, n_a), dtype=np.float64)
            Q3[:, p_idx, q_idx] = Q_pk
            Q3[:, q_idx, p_idx] = Q_pk
            Q_phi = (Q3 @ phi_a[:, :, None])[:, :, 0]
            gpi_act = 2.0 * np.sum(gphi_a * Q_phi[None, :, :], axis=2)
        else:
            rho_a = np.zeros(n_b, dtype=np.float64)
            grho_a = np.zeros((3, n_b), dtype=np.float64)
            pi_act = np.zeros(n_b, dtype=np.float64)
            gpi_act = np.zeros((3, n_b), dtype=np.float64)
            P_pk = np.zeros((n_b, 0), dtype=np.float64)
            Q3 = np.zeros((n_b, 0, 0), dtype=np.float64)
            Q_phi = np.zeros((n_b, 0), dtype=np.float64)

        if is_spin_env:
            rho_c_a = rho_env_a[s0:s1] + 0.5 * rho_i_act
            rho_c_b = rho_env_b[s0:s1] + 0.5 * rho_i_act
            grho_c_a = grad_rho_env_a[:, s0:s1] + 0.5 * grho_i_act
            grho_c_b = grad_rho_env_b[:, s0:s1] + 0.5 * grho_i_act
            if n_a > 0 and dm1a_act is not None and dm1b_act is not None:
                Da_phi = phi_a @ dm1a_act
                Db_phi = phi_a @ dm1b_act
                rho_a_a = np.sum(phi_a * Da_phi, axis=1)
                rho_a_b = np.sum(phi_a * Db_phi, axis=1)
                grho_a_a = 2.0 * np.sum(gphi_a * Da_phi[None, :, :], axis=2)
                grho_a_b = 2.0 * np.sum(gphi_a * Db_phi[None, :, :], axis=2)
            else:
                rho_a_a = 0.5 * rho_a
                rho_a_b = 0.5 * rho_a
                grho_a_a = 0.5 * grho_a
                grho_a_b = 0.5 * grho_a
            rho = rho_c_a + rho_c_b + rho_a_a + rho_a_b
            grho = grho_c_a + grho_c_b + grho_a_a + grho_a_b
            pi_tot = rho_c_a * rho_c_b + rho_c_a * rho_a_b + rho_c_b * rho_a_a + pi_act
            gpi_tot = (
                rho_c_a[None, :] * grho_c_b
                + rho_c_b[None, :] * grho_c_a
                + rho_c_a[None, :] * grho_a_b
                + rho_a_b[None, :] * grho_c_a
                + rho_c_b[None, :] * grho_a_a
                + rho_a_a[None, :] * grho_c_b
                + gpi_act
            )
        else:
            rho = rho_i + rho_a
            grho = grho_i + grho_a
            pi_tot = 0.25 * (rho_i * rho_i) + 0.5 * rho_i * rho_a + pi_act
            gpi_tot = (
                0.5 * rho_i[None, :] * grho_i
                + 0.5 * (rho_i[None, :] * grho_a + rho_a[None, :] * grho_i)
                + gpi_act
            )

        min_pi_raw = min(min_pi_raw, float(np.min(pi_tot)))
        n_pi_clamped += int(np.sum(pi_tot < 0.0))

        tx = time.perf_counter()
        ot = eval_ontop_xc_derivs(
            rho,
            grho,
            pi_tot,
            gpi_tot if need_gpi else None,
            functional=func,
            rho_floor=rho_floor,
            zeta_floor=zeta_floor,
        )
        t_xc_s += float(time.perf_counter() - tx)
        wr = w_b * rho
        n_elec_int += float(np.sum(wr))
        rho_r_gt_1_15 += float(np.sum(wr * (ot["R"] > FTPBE_R1)))
        e_ot_x += float(np.sum(wr * ot["eps_x"]))
        e_ot_c += float(np.sum(wr * ot["eps_c"]))
        if e_ot_by_atom is not None and atom_idx_arr is not None:
            e_b_pts = wr * (ot["eps_x"] + ot["eps_c"])
            e_ot_by_atom += np.bincount(atom_idx_arr[s0:s1], weights=e_b_pts, minlength=n_atoms_grid)

        # Weighted point partial derivatives
        v_r = w_b * ot["v_rho"]
        v_gr = w_b[None, :] * ot["v_grad_rho"]
        v_p = w_b * ot["v_pi"]
        v_gp = w_b[None, :] * ot["v_grad_pi"]

        # 1. Inactive effective 1-body potential V_inact (contracts both C_i and L @ C_i)
        w_inact = v_r + 0.5 * rho * v_p + 0.5 * np.sum(grho * v_gp, axis=0)
        wg_inact = v_gr + 0.5 * rho[None, :] * v_gp
        V_inact += (ao_v * w_inact[:, None]).T @ ao_v
        ao_wg_in = (
            wg_inact[0, :, None] * ao_g[0]
            + wg_inact[1, :, None] * ao_g[1]
            + wg_inact[2, :, None] * ao_g[2]
        )
        U_in = ao_v.T @ ao_wg_in
        V_inact += U_in + U_in.T

        # 2. Active 1-RDM effective 1-body potential V_act (or spin-resolved V_act_a / V_act_b)
        if is_spin_env and V_act_a is not None and V_act_b is not None:
            w_act_a = v_r + rho_c_b * v_p + np.sum(grho_c_b * v_gp, axis=0)
            wg_act_a = v_gr + rho_c_b[None, :] * v_gp
            V_act_a += (ao_v * w_act_a[:, None]).T @ ao_v
            ao_wg_aca = (
                wg_act_a[0, :, None] * ao_g[0]
                + wg_act_a[1, :, None] * ao_g[1]
                + wg_act_a[2, :, None] * ao_g[2]
            )
            U_aca = ao_v.T @ ao_wg_aca
            V_act_a += U_aca + U_aca.T

            w_act_b = v_r + rho_c_a * v_p + np.sum(grho_c_a * v_gp, axis=0)
            wg_act_b = v_gr + rho_c_a[None, :] * v_gp
            V_act_b += (ao_v * w_act_b[:, None]).T @ ao_v
            ao_wg_acb = (
                wg_act_b[0, :, None] * ao_g[0]
                + wg_act_b[1, :, None] * ao_g[1]
                + wg_act_b[2, :, None] * ao_g[2]
            )
            U_acb = ao_v.T @ ao_wg_acb
            V_act_b += U_acb + U_acb.T
        else:
            w_act = v_r + 0.5 * rho_i * v_p + 0.5 * np.sum(grho_i * v_gp, axis=0)
            wg_act = v_gr + 0.5 * rho_i[None, :] * v_gp
            V_act += (ao_v * w_act[:, None]).T @ ao_v
            ao_wg_ac = (
                wg_act[0, :, None] * ao_g[0]
                + wg_act[1, :, None] * ao_g[1]
                + wg_act[2, :, None] * ao_g[2]
            )
            U_ac = ao_v.T @ ao_wg_ac
            V_act += U_ac + U_ac.T

        # 3. Active 2-RDM orbital gradient & effective CI 2-electron operator
        if n_a > 0:
            theta = 2.0 * Q_phi  # (B, n_a)
            for d in range(3):
                G_Ca_ot2 += ao_g[d].T @ (theta * v_gp[d, :, None])
            v_gp_gphi = (
                v_gp[0, :, None] * gphi_a[0]
                + v_gp[1, :, None] * gphi_a[1]
                + v_gp[2, :, None] * gphi_a[2]
            )
            G_mat_b_pk = v_gp_gphi[:, p_idx] * phi_a[:, q_idx] + phi_a[:, p_idx] * v_gp_gphi[:, q_idx]
            Q_grad_pk = (0.5 * w_pair[None, :] * G_mat_b_pk) @ G_pk
            Q_grad3 = np.empty((n_b, n_a, n_a), dtype=np.float64)
            Q_grad3[:, p_idx, q_idx] = Q_grad_pk
            Q_grad3[:, q_idx, p_idx] = Q_grad_pk
            c_phi_a = (
                v_p[:, None] * theta
                + 2.0 * (Q3 @ v_gp_gphi[:, :, None])[:, :, 0]
                + 4.0 * (Q_grad3 @ phi_a[:, :, None])[:, :, 0]
            )
            G_Ca_ot2 += ao_v.T @ c_phi_a

            M_pk = (0.5 * (v_p[:, None] * P_pk) + G_mat_b_pk).T @ P_pk
            G_eff_pk += M_pk + M_pk.T

    V_inact = 0.5 * (V_inact + V_inact.T)
    if is_spin_env and V_act_a is not None and V_act_b is not None:
        V_act_a = 0.5 * (V_act_a + V_act_a.T)
        V_act_b = 0.5 * (V_act_b + V_act_b.T)
        V_act = 0.5 * (V_act_a + V_act_b)
    else:
        V_act = 0.5 * (V_act + V_act.T)
    if n_a > 0:
        g_eff_4d = np.empty((n_a, n_a, n_a, n_a), dtype=np.float64)
        g_eff_4d[p_idx[:, None], q_idx[:, None], p_idx[None, :], q_idx[None, :]] = G_eff_pk
        g_eff_4d[q_idx[:, None], p_idx[:, None], p_idx[None, :], q_idx[None, :]] = G_eff_pk
        g_eff_4d[p_idx[:, None], q_idx[:, None], q_idx[None, :], p_idx[None, :]] = G_eff_pk
        g_eff_4d[q_idx[:, None], p_idx[:, None], q_idx[None, :], p_idx[None, :]] = G_eff_pk
    else:
        g_eff_4d = np.zeros((0, 0, 0, 0), dtype=np.float64)
    if timing_out is not None:
        t_tot = float(time.perf_counter() - t_fn0)
        timing_out["grad_ao_eval_s"] = timing_out.get("grad_ao_eval_s", 0.0) + t_ao_eval_s
        timing_out["grad_l_backproj_s"] = timing_out.get("grad_l_backproj_s", 0.0) + t_lbp_s
        timing_out["grad_ontop_xc_derivs_s"] = timing_out.get("grad_ontop_xc_derivs_s", 0.0) + t_xc_s
        timing_out["grad_ontop_contract_s"] = timing_out.get("grad_ontop_contract_s", 0.0) + max(
            0.0, t_tot - t_ao_eval_s - t_lbp_s - t_xc_s
        )
        timing_out["grad_ontop_total_s"] = timing_out.get("grad_ontop_total_s", 0.0) + t_tot
    return {
        "e_ot_x_ha": float(e_ot_x),
        "e_ot_c_ha": float(e_ot_c),
        "e_ot_ha": float(e_ot_x + e_ot_c),
        "V_inact": V_inact,
        "V_act": V_act,
        "V_act_a": V_act_a,
        "V_act_b": V_act_b,
        "G_Ca_ot2": G_Ca_ot2,
        "g_eff_4d": g_eff_4d,
        "n_elec_integrated": float(n_elec_int),
        "min_pi_raw": float(min_pi_raw if math.isfinite(min_pi_raw) else 0.0),
        "n_pi_clamped": int(n_pi_clamped),
        "frac_r_gt_1_15": float(rho_r_gt_1_15 / max(n_elec_int, 1.0e-15)),
        "e_ot_by_atom": e_ot_by_atom,
    }


def _eval_ontop_energy_only(
    ao_eval: AOBasisEvaluator,
    mol_grid: MolecularGrid,
    Ci_act: np.ndarray,
    Ca_act: np.ndarray,
    dm1_act: np.ndarray,
    dm2_sym: np.ndarray,
    *,
    functional: str,
    rho_floor: float,
    batch_size: int,
    L_backproj: Optional[np.ndarray] = None,
    rho_env: Optional[np.ndarray] = None,
    grad_rho_env: Optional[np.ndarray] = None,
    return_stats: bool = False,
    r2_cutoff_exp: Optional[float] = None,
    ao_cache: Optional[CachedAOGrid] = None,
    timing_out: Optional[Dict[str, float]] = None,
    dm1a_act: Optional[np.ndarray] = None,
    dm1b_act: Optional[np.ndarray] = None,
    rho_env_a: Optional[np.ndarray] = None,
    rho_env_b: Optional[np.ndarray] = None,
    grad_rho_env_a: Optional[np.ndarray] = None,
    grad_rho_env_b: Optional[np.ndarray] = None,
) -> Any:
    """Energy-only streamed on-top integral supporting optional ``FrozenSlabPDFTContext``."""
    t_fn0 = time.perf_counter()
    t_ao_eval_s = 0.0
    t_lbp_s = 0.0
    t_xc_s = 0.0
    func = functional.lower()
    need_gpi = func == "ftpbe"
    is_spin_env = (
        rho_env_a is not None
        and rho_env_b is not None
        and grad_rho_env_a is not None
        and grad_rho_env_b is not None
    )
    nao = int(Ca_act.shape[0]) if Ca_act.shape[0] > 0 else int(Ci_act.shape[0])
    n_a = int(Ca_act.shape[1])
    n_g = mol_grid.n_points
    use_cache = (
        ao_cache is not None
        and ao_cache.n_points == n_g
        and ao_cache.n_ao == nao
        and (ao_cache.projected == (L_backproj is not None))
    )
    use_r2_cut = r2_cutoff_exp is not None and isinstance(ao_eval, STO6GAOEvaluator)
    G_mat = np.ascontiguousarray(dm2_sym.reshape(n_a * n_a, n_a * n_a)) if n_a > 0 else np.zeros((0, 0), dtype=np.float64)
    e_ot = 0.0
    n_elec_int = 0.0
    rho_r_gt_1_15 = 0.0
    min_pi_raw = float("inf")
    n_pi_clamped = 0

    for s0 in range(0, n_g, batch_size):
        s1 = min(s0 + batch_size, n_g)
        c_b = mol_grid.coords[s0:s1]
        w_b = mol_grid.weights[s0:s1]
        n_b = s1 - s0

        if use_cache and ao_cache is not None:
            ao_v = ao_cache.ao_v[s0:s1]
            ao_g = ao_cache.ao_g[:, s0:s1, :]
        else:
            ta = time.perf_counter()
            if use_r2_cut:
                ao_v_raw, ao_g_raw = ao_eval.eval_ao_and_grad(c_b, r2_cutoff_exp=r2_cutoff_exp)
            else:
                ao_v_raw, ao_g_raw = ao_eval.eval_ao_and_grad(c_b)
            tb = time.perf_counter()
            t_ao_eval_s += float(tb - ta)
            if L_backproj is not None:
                ao_v = ao_v_raw @ L_backproj
                ao_g = (ao_g_raw.reshape(3 * n_b, L_backproj.shape[0]) @ L_backproj).reshape(3, n_b, L_backproj.shape[1])
                t_lbp_s += float(time.perf_counter() - tb)
            else:
                ao_v = ao_v_raw
                ao_g = ao_g_raw

        if Ci_act.shape[1] > 0:
            phi_i = ao_v @ Ci_act
            rho_i_act = 2.0 * np.sum(phi_i * phi_i, axis=1)
            grho_i_act = np.empty((3, n_b), dtype=np.float64)
            for d in range(3):
                gphi_i = ao_g[d] @ Ci_act
                grho_i_act[d] = 4.0 * np.sum(phi_i * gphi_i, axis=1)
        else:
            rho_i_act = np.zeros(n_b, dtype=np.float64)
            grho_i_act = np.zeros((3, n_b), dtype=np.float64)

        if rho_env is not None and grad_rho_env is not None:
            rho_i = rho_env[s0:s1] + rho_i_act
            grho_i = grad_rho_env[:, s0:s1] + grho_i_act
        else:
            rho_i = rho_i_act
            grho_i = grho_i_act

        if n_a > 0:
            phi_a = ao_v @ Ca_act
            gphi_a = (ao_g.reshape(3 * n_b, nao) @ Ca_act).reshape(3, n_b, n_a)
            D1_phi = phi_a @ dm1_act
            rho_a = np.sum(phi_a * D1_phi, axis=1)
            grho_a = 2.0 * np.einsum("dgp,gp->dg", gphi_a, D1_phi, optimize=True)
            P = (phi_a[:, :, None] * phi_a[:, None, :]).reshape(n_b, n_a * n_a)
            Q = P @ G_mat
            pi_act = 0.5 * np.sum(P * Q, axis=1)
            if need_gpi:
                Q_phi = np.einsum("gpq,gq->gp", Q.reshape(n_b, n_a, n_a), phi_a, optimize=True)
                gpi_act = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Q_phi, optimize=True)
            else:
                gpi_act = None
        else:
            rho_a = np.zeros(n_b, dtype=np.float64)
            grho_a = np.zeros((3, n_b), dtype=np.float64)
            pi_act = np.zeros(n_b, dtype=np.float64)
            gpi_act = np.zeros((3, n_b), dtype=np.float64) if need_gpi else None

        if is_spin_env:
            rho_c_a = rho_env_a[s0:s1] + 0.5 * rho_i_act
            rho_c_b = rho_env_b[s0:s1] + 0.5 * rho_i_act
            grho_c_a = grad_rho_env_a[:, s0:s1] + 0.5 * grho_i_act
            grho_c_b = grad_rho_env_b[:, s0:s1] + 0.5 * grho_i_act
            if n_a > 0 and dm1a_act is not None and dm1b_act is not None:
                Da_phi = phi_a @ dm1a_act
                Db_phi = phi_a @ dm1b_act
                rho_a_a = np.sum(phi_a * Da_phi, axis=1)
                rho_a_b = np.sum(phi_a * Db_phi, axis=1)
                grho_a_a = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Da_phi, optimize=True)
                grho_a_b = 2.0 * np.einsum("dgp,gp->dg", gphi_a, Db_phi, optimize=True)
            else:
                rho_a_a = 0.5 * rho_a
                rho_a_b = 0.5 * rho_a
                grho_a_a = 0.5 * grho_a
                grho_a_b = 0.5 * grho_a
            rho = rho_c_a + rho_c_b + rho_a_a + rho_a_b
            grho = grho_c_a + grho_c_b + grho_a_a + grho_a_b
            pi_tot = rho_c_a * rho_c_b + rho_c_a * rho_a_b + rho_c_b * rho_a_a + pi_act
            gpi_tot = (
                rho_c_a[None, :] * grho_c_b
                + rho_c_b[None, :] * grho_c_a
                + rho_c_a[None, :] * grho_a_b
                + rho_a_b[None, :] * grho_c_a
                + rho_c_b[None, :] * grho_a_a
                + rho_a_a[None, :] * grho_c_b
                + gpi_act
            ) if need_gpi else None
        else:
            rho = rho_i + rho_a
            grho = grho_i + grho_a
            pi_tot = 0.25 * (rho_i * rho_i) + 0.5 * rho_i * rho_a + pi_act
            gpi_tot = (
                0.5 * rho_i[None, :] * grho_i
                + 0.5 * (rho_i[None, :] * grho_a + rho_a[None, :] * grho_i)
                + gpi_act
            ) if need_gpi else None

        min_pi_raw = min(min_pi_raw, float(np.min(pi_tot)))
        n_pi_clamped += int(np.sum(pi_tot < 0.0))

        tx = time.perf_counter()
        ot = eval_ontop_xc(
            rho, grho, pi_tot, gpi_tot, functional=func, rho_floor=rho_floor
        )
        t_xc_s += float(time.perf_counter() - tx)
        wr = w_b * rho
        e_ot += float(np.sum(wr * ot["eps_ot"]))
        if return_stats:
            n_elec_int += float(np.sum(wr))
            rho_r_gt_1_15 += float(np.sum(wr * (ot["R"] > FTPBE_R1)))

    if timing_out is not None:
        t_tot = float(time.perf_counter() - t_fn0)
        timing_out["trial_ao_eval_s"] = timing_out.get("trial_ao_eval_s", 0.0) + t_ao_eval_s
        timing_out["trial_l_backproj_s"] = timing_out.get("trial_l_backproj_s", 0.0) + t_lbp_s
        timing_out["trial_ontop_xc_s"] = timing_out.get("trial_ontop_xc_s", 0.0) + t_xc_s
        timing_out["trial_ontop_contract_s"] = timing_out.get("trial_ontop_contract_s", 0.0) + max(
            0.0, t_tot - t_ao_eval_s - t_lbp_s - t_xc_s
        )
        timing_out["trial_ontop_total_s"] = timing_out.get("trial_ontop_total_s", 0.0) + t_tot

    if return_stats:
        return {
            "e_ot_ha": float(e_ot),
            "n_elec_integrated": float(n_elec_int),
            "min_pi_raw": float(min_pi_raw if math.isfinite(min_pi_raw) else 0.0),
            "n_pi_clamped": int(n_pi_clamped),
            "frac_r_gt_1_15": float(rho_r_gt_1_15 / max(n_elec_int, 1.0e-15)),
        }
    return float(e_ot)


def _prepare_cas_and_grid_state(
    model: Any,
    x: np.ndarray,
    *,
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[Sequence[float]]] = None,
    slab_ctx: Optional[FrozenSlabPDFTContext] = None,
    ci_tol: float = 1.0e-11,
    gauge_tol: float = 1.0e-8,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
    need_t3: bool = True,
    prepared_state: Optional[Dict[str, Any]] = None,
    need_low_space: Optional[bool] = None,
    low_tol: Optional[float] = None,
    timing_out: Optional[Dict[str, float]] = None,
    n_ritz_recycle: int = 6,
    use_fortran_kernel: Optional[bool] = None,
    fci_n_threads: int = 1,
    track_state_ref: Optional[np.ndarray] = None,
    n_track_roots: int = 6,
) -> Dict[str, Any]:
    """Shared CASCI eigenstate + classical Fock + grid preparation for energy/gradient paths."""
    want_low = bool(need_low_space)
    if prepared_state is not None:
        n_st = prepared_state["n"]
        nact_st = prepared_state["nact"]
        Ca_st = prepared_state["Ca"]
        Jm_st = prepared_state["Jm"]
        ints_st = prepared_state.get("ints")
        if need_t3 and nact_st > 0 and prepared_state["t3"].size == 0:
            t_eri0 = time.perf_counter()
            if Jm_st is not None:
                Ca2 = (Ca_st[:, None, :, None] * Ca_st[None, :, None, :]).reshape(n_st * n_st, nact_st * nact_st)
                V4 = (Jm_st @ Ca2).reshape(n_st, n_st, nact_st * nact_st)
                prepared_state["t3"] = np.einsum("mnk,nq->mqk", V4, Ca_st, optimize=True).reshape(
                    n_st, nact_st, nact_st, nact_st
                )
            else:
                prepared_state["t3"], _ = _active_eri_and_t3_from_ints(ints_st, Ca_st, need_t3=True)
            if timing_out is not None:
                timing_out["cas_eri_s"] = timing_out.get("cas_eri_s", 0.0) + float(time.perf_counter() - t_eri0)
        if want_low and prepared_state["cas_engine"].n_dets > 256 and prepared_state["low_evecs"].shape[1] < 2:
            r_evals = prepared_state.get("ritz_evals")
            r_evecs = prepared_state.get("ritz_evecs")
            r_res = prepared_state.get("ritz_res")
            r_hevecs = prepared_state.get("ritz_H_evecs")
            low_tol_eff = float(low_tol) if low_tol is not None else min(max(float(ci_tol), 1.0e-7), 1.0e-5)
            already_ok = False
            if (
                r_evals is not None
                and r_evecs is not None
                and r_res is not None
                and r_res.size >= 2
            ):
                k_chk = min(4, int(r_res.size))
                e0_chk = float(prepared_state["e_act_cas"])
                tol_chk = max(float(ci_tol), 1.0e-13 * max(1.0, abs(e0_chk)))
                near_ok = all(
                    float(r_res[k]) < low_tol_eff
                    for k in range(1, k_chk)
                    if float(r_evals[k] - e0_chk) < 5.0e-2
                )
                if float(r_res[0]) < tol_chk and near_ok:
                    prepared_state["low_evals"] = r_evals[:k_chk]
                    prepared_state["low_evecs"] = r_evecs[:, :k_chk]
                    prepared_state["low_res"] = r_res[:k_chk]
                    prepared_state["low_H_evecs"] = r_hevecs[:, :k_chk] if r_hevecs is not None else None
                    already_ok = True
            if not already_ok:
                t_ci0 = time.perf_counter()
                sigma_box: List[int] = []
                c_old = prepared_state["civec"]
                ritz_box: Dict[str, np.ndarray] = {}
                seed_cols: List[np.ndarray] = [c_old]
                if r_evecs is not None and r_evecs.ndim == 2 and r_evecs.shape[0] == prepared_state["cas_engine"].n_dets:
                    for col in range(1, r_evecs.shape[1]):
                        seed_cols.append(r_evecs[:, col])
                prev_guess = ci_state[0] if (ci_state is not None and len(ci_state) == 1) else None
                if prev_guess is not None and prev_guess.ndim == 2 and prev_guess.shape[0] == prepared_state["cas_engine"].n_dets:
                    for col in range(prev_guess.shape[1]):
                        seed_cols.append(prev_guess[:, col])
                comb_guess = np.column_stack(seed_cols) if len(seed_cols) > 1 else c_old
                e_act_cas, civec, low_evals, low_evecs, low_res = prepared_state["cas_engine"].solve_ground_state(
                    prepared_state["h1_cas"],
                    prepared_state["eri_cas"],
                    h1_diff=prepared_state.get("h1_cas_diff"),
                    c0_guess=comb_guess,
                    tol=ci_tol,
                    low_tol=low_tol,
                    return_low_space=True,
                    n_sigma_out=sigma_box,
                    n_ritz_recycle=n_ritz_recycle,
                    ritz_out=ritz_box,
                    use_fortran_kernel=use_fortran_kernel,
                    n_threads=fci_n_threads,
                    track_state_ref=track_state_ref,
                    n_track_roots=n_track_roots,
                )
                if timing_out is not None:
                    timing_out["cas_ci_s"] = timing_out.get("cas_ci_s", 0.0) + float(time.perf_counter() - t_ci0)
                    if sigma_box:
                        timing_out["n_sigma_ci"] = timing_out.get("n_sigma_ci", 0) + int(sigma_box[0])
                prepared_state["e_act_cas"] = e_act_cas
                prepared_state["e_cas_tot"] = float(prepared_state["e_core_cas"] + e_act_cas)
                prepared_state["civec"] = civec
                prepared_state["low_evals"] = low_evals
                prepared_state["low_evecs"] = low_evecs
                prepared_state["low_res"] = low_res
                k_low = int(low_evecs.shape[1])
                prepared_state["low_H_evecs"] = (
                    ritz_box["ritz_H_evecs"][:, :k_low]
                    if "ritz_H_evecs" in ritz_box and ritz_box["ritz_H_evecs"].shape[1] >= k_low
                    else None
                )
                prepared_state["ritz_evals"] = ritz_box.get("ritz_evals", low_evals)
                prepared_state["ritz_evecs"] = ritz_box.get("ritz_evecs", low_evecs)
                prepared_state["ritz_res"] = ritz_box.get("ritz_res", low_res)
                prepared_state["ritz_H_evecs"] = ritz_box.get("ritz_H_evecs")
                prepared_state["z_prec_evecs"] = ritz_box.get("z_prec_evecs", prepared_state["ritz_evecs"])
                prepared_state["z_prec_H_evecs"] = ritz_box.get("z_prec_H_evecs", prepared_state["ritz_H_evecs"])
                if ci_state is not None and len(ci_state) == 1:
                    rv = prepared_state["ritz_evecs"]
                    if rv is not None and rv.ndim == 2 and rv.shape[1] > 1:
                        ci_state[0] = rv
                if float(np.linalg.norm(civec - c_old)) > 1.0e-12:
                    prepared_state.pop("ot_assembled", None)
                    prepared_state.pop("ot_key", None)
                    t_rdm0 = time.perf_counter()
                    dm1_act, dm2_act = prepared_state["cas_engine"].make_rdm12(civec)
                    dm1_act = 0.5 * (dm1_act + dm1_act.T)
                    dm2_sym = 0.25 * (
                        dm2_act
                        + dm2_act.transpose(1, 0, 2, 3)
                        + dm2_act.transpose(0, 1, 3, 2)
                        + dm2_act.transpose(1, 0, 3, 2)
                    )
                    dm2_sym = 0.5 * (dm2_sym + dm2_sym.transpose(2, 3, 0, 1))
                    if timing_out is not None:
                        timing_out["rdm12_s"] = timing_out.get("rdm12_s", 0.0) + float(time.perf_counter() - t_rdm0)
                    Dc_st = prepared_state["Ci"] @ prepared_state["Ci"].T if prepared_state["Ci"].shape[1] > 0 else np.zeros((n_st, n_st), dtype=np.float64)
                    D_act_tot = 2.0 * Dc_st + (Ca_st @ dm1_act @ Ca_st.T if nact_st > 0 else 0.0)
                    t_j0 = time.perf_counter()
                    if Jm_st is not None:
                        J_act_mat = (Jm_st @ D_act_tot.ravel()).reshape(n_st, n_st)
                    else:
                        J_act_mat = _coulomb_from_ints(ints_st, D_act_tot)
                    if timing_out is not None:
                        timing_out["j_build_s"] = timing_out.get("j_build_s", 0.0) + float(time.perf_counter() - t_j0)
                    h_cl_st = prepared_state["h_cl"]
                    prepared_state["dm1_act"] = dm1_act
                    prepared_state["dm2_act"] = dm2_act
                    prepared_state["dm2_sym"] = dm2_sym
                    if prepared_state.get("is_spin_resolved_env"):
                        _dm1_s_p = prepared_state["cas_engine"].make_rdm1_spin_diff(civec)
                        prepared_state["dm1a_act"] = 0.5 * (dm1_act + _dm1_s_p)
                        prepared_state["dm1b_act"] = 0.5 * (dm1_act - _dm1_s_p)
                    prepared_state["D_act_tot"] = D_act_tot
                    prepared_state["e_1e"] = float(np.sum(h_cl_st * D_act_tot))
                    prepared_state["e_coul"] = 0.5 * float(np.sum(D_act_tot * J_act_mat))
                    prepared_state["F_cl"] = 0.5 * ((h_cl_st + J_act_mat) + (h_cl_st + J_act_mat).T)
        return prepared_state

    ints = model.ints
    n = int(ints.nao)
    S = 0.5 * (np.asarray(ints.S, dtype=np.float64) + np.asarray(ints.S, dtype=np.float64).T)
    use_dense_jk = getattr(ints, "eri", None) is not None
    if use_dense_jk:
        Jm, Km = ints.jk_matrices()
    else:
        Jm, Km = None, None

    ts = model.horizontal_tangent_space(x, gauge_tol=gauge_tol)
    x_norm = model.unpack_u(ts.u_parts)
    orbs = model.orbitals(x_norm)
    Xi, Xa = model.spaces(orbs)

    if Xi.shape[1] > 0:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ci = Xi @ ((vi * (np.maximum(wi, 1.0e-14) ** -0.5)[None, :]) @ vi.T)
        Dc = Ci @ Ci.T
    else:
        Ci = np.zeros((n, 0), dtype=np.float64)
        Dc = np.zeros((n, n), dtype=np.float64)

    if Xa.shape[1] > 0:
        Y = Xa - Dc @ (S @ Xa) if Xi.shape[1] > 0 else Xa.copy()
        Gy = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
        wy, vy = np.linalg.eigh(Gy)
        Ca = Y @ ((vy * (np.maximum(wy, 1.0e-14) ** -0.5)[None, :]) @ vy.T)
    else:
        Ca = np.zeros((n, 0), dtype=np.float64)

    nact = int(Ca.shape[1])
    nelec_act = tuple(model.nelec_act)

    t_j0 = time.perf_counter()
    if use_dense_jk:
        Jc = (Jm @ Dc.ravel()).reshape(n, n)
        Kc = (Km @ Dc.ravel()).reshape(n, n)
    else:
        Jc, Kc = _jk_from_ints(ints, Dc)
    if timing_out is not None:
        timing_out["j_build_s"] = timing_out.get("j_build_s", 0.0) + float(time.perf_counter() - t_j0)
    h_alpha_int = getattr(ints, "h_alpha", None)
    h_beta_int = getattr(ints, "h_beta", None)
    is_spin_split_h = h_alpha_int is not None and h_beta_int is not None
    if is_spin_split_h:
        ha_s = 0.5 * (np.asarray(h_alpha_int, dtype=np.float64) + np.asarray(h_alpha_int, dtype=np.float64).T)
        hb_s = 0.5 * (np.asarray(h_beta_int, dtype=np.float64) + np.asarray(h_beta_int, dtype=np.float64).T)
        h_avg_cas = 0.5 * (ha_s + hb_s)
        h_diff_cas = 0.5 * (ha_s - hb_s)
        if float(np.max(np.abs(h_diff_cas))) <= 1.0e-14:
            h_diff_cas = None
    else:
        h_avg_cas = np.asarray(ints.h, dtype=np.float64)
        h_diff_cas = None
    Fc_cas = 0.5 * ((h_avg_cas + 2.0 * Jc - Kc) + (h_avg_cas + 2.0 * Jc - Kc).T)
    e_core_cas = float(np.sum(Dc * (h_avg_cas + Fc_cas))) + float(ints.vnn)

    cas_engine = _get_cas_engine(nact, nelec_act)
    t_eri0 = time.perf_counter()
    if nact > 0:
        h1_cas = Ca.T @ Fc_cas @ Ca
        if h_diff_cas is not None:
            h1_cas_diff = Ca.T @ h_diff_cas @ Ca
            h1_cas_diff = 0.5 * (h1_cas_diff + h1_cas_diff.T)
        else:
            h1_cas_diff = None
        if use_dense_jk:
            Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
            V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
            t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
            eri_cas = np.tensordot(Ca.T, t3, axes=(1, 0))
            if not need_t3:
                t3 = np.zeros((n, 0, 0, 0), dtype=np.float64)
        else:
            t3, eri_cas = _active_eri_and_t3_from_ints(ints, Ca, need_t3=need_t3)
    else:
        h1_cas = np.zeros((0, 0), dtype=np.float64)
        h1_cas_diff = None
        t3 = np.zeros((n, 0, 0, 0), dtype=np.float64)
        eri_cas = np.zeros((0, 0, 0, 0), dtype=np.float64)
    if timing_out is not None:
        timing_out["cas_eri_s"] = timing_out.get("cas_eri_s", 0.0) + float(time.perf_counter() - t_eri0)

    c0_guess = ci_state[0] if (ci_state is not None and len(ci_state) == 1) else None
    t_ci0 = time.perf_counter()
    sigma_box_ci: List[int] = []
    ritz_box_ci: Dict[str, np.ndarray] = {}
    if want_low:
        e_act_cas, civec, low_evals, low_evecs, low_res = cas_engine.solve_ground_state(
            h1_cas, eri_cas, h1_diff=h1_cas_diff, c0_guess=c0_guess, tol=ci_tol, low_tol=low_tol, return_low_space=True,
            n_sigma_out=sigma_box_ci, n_ritz_recycle=n_ritz_recycle, ritz_out=ritz_box_ci,
            use_fortran_kernel=use_fortran_kernel, n_threads=fci_n_threads,
            track_state_ref=track_state_ref, n_track_roots=n_track_roots,
        )
        k_low = int(low_evecs.shape[1])
        low_H_evecs = (
            ritz_box_ci["ritz_H_evecs"][:, :k_low]
            if "ritz_H_evecs" in ritz_box_ci and ritz_box_ci["ritz_H_evecs"].shape[1] >= k_low
            else None
        )
    else:
        e_act_cas, civec = cas_engine.solve_ground_state(
            h1_cas, eri_cas, h1_diff=h1_cas_diff, c0_guess=c0_guess, tol=ci_tol, low_tol=low_tol, return_low_space=False,
            n_sigma_out=sigma_box_ci, n_ritz_recycle=n_ritz_recycle, ritz_out=ritz_box_ci,
            use_fortran_kernel=use_fortran_kernel, n_threads=fci_n_threads,
            track_state_ref=track_state_ref, n_track_roots=n_track_roots,
        )
        low_evals = np.zeros(0, dtype=np.float64)
        low_evecs = np.zeros((cas_engine.n_dets, 0), dtype=np.float64)
        low_res = np.zeros(0, dtype=np.float64)
        low_H_evecs = None
    if timing_out is not None:
        timing_out["cas_ci_s"] = timing_out.get("cas_ci_s", 0.0) + float(time.perf_counter() - t_ci0)
        if sigma_box_ci:
            timing_out["n_sigma_ci"] = timing_out.get("n_sigma_ci", 0) + int(sigma_box_ci[0])
    ritz_evecs_out = ritz_box_ci.get("ritz_evecs")
    if ci_state is not None and len(ci_state) == 1:
        if ritz_evecs_out is not None and ritz_evecs_out.ndim == 2 and ritz_evecs_out.shape[1] > 1:
            ci_state[0] = ritz_evecs_out
        elif want_low and low_evecs.ndim == 2 and low_evecs.shape[1] > 1:
            ci_state[0] = low_evecs
        elif c0_guess is None or c0_guess.ndim == 1:
            ci_state[0] = civec
    e_cas_tot = float(e_core_cas + e_act_cas)
    t_rdm0 = time.perf_counter()
    dm1_act, dm2_act = cas_engine.make_rdm12(civec)
    dm1_act = 0.5 * (dm1_act + dm1_act.T)
    dm2_sym = 0.25 * (
        dm2_act
        + dm2_act.transpose(1, 0, 2, 3)
        + dm2_act.transpose(0, 1, 3, 2)
        + dm2_act.transpose(1, 0, 3, 2)
    )
    dm2_sym = 0.5 * (dm2_sym + dm2_sym.transpose(2, 3, 0, 1))
    if timing_out is not None:
        timing_out["rdm12_s"] = timing_out.get("rdm12_s", 0.0) + float(time.perf_counter() - t_rdm0)

    D_act_tot = 2.0 * Dc + (Ca @ dm1_act @ Ca.T if nact > 0 else 0.0)
    t_j1 = time.perf_counter()
    if use_dense_jk:
        J_act_mat = (Jm @ D_act_tot.ravel()).reshape(n, n)
    else:
        J_act_mat = _coulomb_from_ints(ints, D_act_tot)
    if timing_out is not None:
        timing_out["j_build_s"] = timing_out.get("j_build_s", 0.0) + float(time.perf_counter() - t_j1)

    if slab_ctx is not None:
        h_cl = slab_ctx.h_act_cl
        e_vnn_cl = float(slab_ctx.e_env_cl_ha)
        ao_eval = slab_ctx.ao_eval
        mol_grid = slab_ctx.grid
        L_bp = slab_ctx.L_backproj
        rho_env = slab_ctx.rho_env
        grad_rho_env = slab_ctx.grad_rho_env
        is_spin_env_ctx = bool(getattr(slab_ctx, "is_spin_resolved_env", False))
        rho_env_a = getattr(slab_ctx, "rho_env_a", None)
        rho_env_b = getattr(slab_ctx, "rho_env_b", None)
        grad_rho_env_a = getattr(slab_ctx, "grad_rho_env_a", None)
        grad_rho_env_b = getattr(slab_ctx, "grad_rho_env_b", None)
    else:
        h_cl = 0.5 * (np.asarray(ints.h, dtype=np.float64) + np.asarray(ints.h, dtype=np.float64).T)
        e_vnn_cl = float(ints.vnn)
        ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ints.basis, n_prim=n_prim)
        if grid is not None:
            mol_grid = grid
        else:
            if atom_z is None or atom_xyz is None:
                az, ax = _infer_atom_coords_and_z(ints)
            else:
                az, ax = atom_z, atom_xyz
            mol_grid = build_molecular_grid(
                az,
                ax,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
            )
        L_bp = None
        rho_env = None
        grad_rho_env = None
        is_spin_env_ctx = False
        rho_env_a = rho_env_b = grad_rho_env_a = grad_rho_env_b = None

    if is_spin_env_ctx:
        _dm1_s = cas_engine.make_rdm1_spin_diff(civec)
        dm1a_act = 0.5 * (dm1_act + _dm1_s)
        dm1b_act = 0.5 * (dm1_act - _dm1_s)
    else:
        dm1a_act = None
        dm1b_act = None

    e_1e = float(np.sum(h_cl * D_act_tot))
    e_coul = 0.5 * float(np.sum(D_act_tot * J_act_mat))
    F_cl = 0.5 * ((h_cl + J_act_mat) + (h_cl + J_act_mat).T)

    return {
        "n": n, "S": S, "Jm": Jm, "Km": Km, "ints": ints, "ts": ts,
        "Xi": Xi, "Xa": Xa, "Ci": Ci, "Ca": Ca, "nact": nact,
        "cas_engine": cas_engine, "Fc_cas": Fc_cas, "e_core_cas": e_core_cas, "h_cl": h_cl,
        "h_diff": h_diff_cas, "h1_cas_diff": h1_cas_diff,
        "h1_cas": h1_cas, "eri_cas": eri_cas, "t3": t3,
        "e_act_cas": e_act_cas, "e_cas_tot": e_cas_tot, "civec": civec,
        "low_evals": low_evals, "low_evecs": low_evecs, "low_res": low_res,
        "low_H_evecs": low_H_evecs,
        "ritz_evals": ritz_box_ci.get("ritz_evals"),
        "ritz_evecs": ritz_evecs_out,
        "ritz_res": ritz_box_ci.get("ritz_res"),
        "ritz_H_evecs": ritz_box_ci.get("ritz_H_evecs"),
        "z_prec_evecs": ritz_box_ci.get("z_prec_evecs", ritz_evecs_out),
        "z_prec_H_evecs": ritz_box_ci.get("z_prec_H_evecs", ritz_box_ci.get("ritz_H_evecs")),
        "tracked_root_index": int(ritz_box_ci["tracked_root_index"][0]) if "tracked_root_index" in ritz_box_ci else 0,
        "dm1_act": dm1_act, "dm1a_act": dm1a_act, "dm1b_act": dm1b_act,
        "dm2_act": dm2_act, "dm2_sym": dm2_sym, "D_act_tot": D_act_tot,
        "e_vnn_cl": e_vnn_cl, "e_1e": e_1e, "e_coul": e_coul, "F_cl": F_cl,
        "ao_eval": ao_eval, "mol_grid": mol_grid, "L_bp": L_bp,
        "rho_env": rho_env, "grad_rho_env": grad_rho_env,
        "is_spin_resolved_env": is_spin_env_ctx,
        "rho_env_a": rho_env_a, "rho_env_b": rho_env_b,
        "grad_rho_env_a": grad_rho_env_a, "grad_rho_env_b": grad_rho_env_b,
    }


def evaluate_mc_pdft_at_x(
    model: Any,
    x: np.ndarray,
    *,
    functional: str = "ftpbe",
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[Sequence[float]]] = None,
    slab_ctx: Optional[FrozenSlabPDFTContext] = None,
    batch_size: int = 2048,
    ci_tol: float = 1.0e-11,
    gauge_tol: float = 1.0e-8,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
    include_vnn: bool = True,
    r2_cutoff_exp: Optional[float] = None,
    ao_cache: Optional[CachedAOGrid] = None,
    n_ritz_recycle: int = 6,
    use_fortran_kernel: Optional[bool] = None,
    fci_n_threads: int = 1,
    track_state_ref: Optional[np.ndarray] = None,
    n_track_roots: int = 6,
) -> float:
    """Evaluate total Variant O1 MC-PDFT energy at packed vector ``x`` (zero PySCF).

    Reuses cached active excitation matrices, optional ``ci_state`` warm-starts,
    and optional ``FrozenSlabPDFTContext`` without assembling gradient arrays or solving
    the Z-vector equation. Intended for finite-difference verification and line searches.

    Parameters:
        model: Configured ``MaskedVB`` instance defining domains, roles, and active space.
        x: Packed masked orbital parameter vector at which to evaluate ``E_MC-PDFT``.
        functional: MC-PDFT functional (``'ftpbe'`` or ``'tpbe'``).
        grid_level: Becke-Lebedev quadrature level ``1..5``.
        grid_prune: Angular pruning policy (``'nwchem_prune'`` or ``'none'``).
        radii_adjust: Becke radii adjustment (``'treutler'``, ``'becke'``, or ``'none'``).
        rho_floor: Low-density cutoff for on-top functional evaluation.
        n_prim: Gaussian primitives per STO shell.
        evaluator: Optional custom ``AOBasisEvaluator``.
        grid: Optional fixed ``MolecularGrid`` instance.
        atom_z: Optional atomic numbers for all-electron grid construction.
        atom_xyz: Optional Cartesian coordinates (Bohr).
        slab_ctx: Optional ``FrozenSlabPDFTContext`` for embedded Option S1 slabs.
        batch_size: Quadrature batch size.
        ci_tol: Davidson residual tolerance for active CASCI eigenstate.
        gauge_tol: Gauge-space singular-value tolerance.
        ci_state: Optional mutable ``[civec]`` warm-start cache.
        include_vnn: When ``True`` (default), include constant nuclear/environment energy ``e_vnn_cl``.

    Returns:
        MC-PDFT electronic (+ optional constant nuclear/environment) energy in Hartree.
    """
    st = _prepare_cas_and_grid_state(
        model,
        x,
        grid_level=grid_level,
        grid_prune=grid_prune,
        radii_adjust=radii_adjust,
        n_prim=n_prim,
        evaluator=evaluator,
        grid=grid,
        atom_z=atom_z,
        atom_xyz=atom_xyz,
        slab_ctx=slab_ctx,
        ci_tol=ci_tol,
        gauge_tol=gauge_tol,
        ci_state=ci_state,
        need_t3=False,
        n_ritz_recycle=n_ritz_recycle,
        use_fortran_kernel=use_fortran_kernel,
        fci_n_threads=fci_n_threads,
        track_state_ref=track_state_ref,
        n_track_roots=n_track_roots,
    )
    e_ot = _eval_ontop_energy_only(
        st["ao_eval"],
        st["mol_grid"],
        st["Ci"],
        st["Ca"],
        st["dm1_act"],
        st["dm2_sym"],
        functional=functional,
        rho_floor=rho_floor,
        batch_size=batch_size,
        L_backproj=st["L_bp"],
        rho_env=st["rho_env"],
        grad_rho_env=st["grad_rho_env"],
        r2_cutoff_exp=r2_cutoff_exp,
        ao_cache=ao_cache if ao_cache is not None else (slab_ctx.ao_cache if slab_ctx is not None else None),
        dm1a_act=st.get("dm1a_act"),
        dm1b_act=st.get("dm1b_act"),
        rho_env_a=st.get("rho_env_a"),
        rho_env_b=st.get("rho_env_b"),
        grad_rho_env_a=st.get("grad_rho_env_a"),
        grad_rho_env_b=st.get("grad_rho_env_b"),
    )
    base_vnn = st["e_vnn_cl"] if include_vnn else 0.0
    return float(base_vnn + st["e_1e"] + st["e_coul"] + e_ot)


def compute_mc_pdft_orbital_gradient(
    model: Any,
    x: np.ndarray,
    *,
    functional: str = "ftpbe",
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    zeta_floor: float = 1.0e-8,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[Sequence[float]]] = None,
    slab_ctx: Optional[FrozenSlabPDFTContext] = None,
    batch_size: int = 2048,
    z_tol: float = 1.0e-10,
    ci_tol: float = 1.0e-11,
    gauge_tol: float = 1.0e-8,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
    z_init: Optional[np.ndarray] = None,
    prepared_state: Optional[Dict[str, Any]] = None,
    r2_cutoff_exp: Optional[float] = None,
    return_atom_ot: bool = False,
    compute_diag_hess: bool = False,
    diag_hess_mode: str = "pdft_fock",
    ao_cache: Optional[CachedAOGrid] = None,
    low_tol: Optional[float] = None,
    low_res_defl_tol: Optional[float] = None,
    timing_out: Optional[Dict[str, float]] = None,
    n_ritz_recycle: int = 6,
    use_fortran_kernel: Optional[bool] = None,
    fci_n_threads: int = 1,
    track_state_ref: Optional[np.ndarray] = None,
    n_track_roots: int = 6,
    z_reg_ha: float = 0.0,
) -> MCPDFTOrbitalGradientResult:
    """Compute exact analytic Variant O1 MC-PDFT energy and masked horizontal orbital gradient.

    Under Variant O1, the active CI vector ``c*(C)`` remains the ground eigenstate of the
    underlying ``MaskedVB`` CAS Hamiltonian, while the Handy-Schaefer Z-vector accounts for
    ``dc*/dC`` exactly at the cost of a single quadrature pass plus one active linear solve.
    Supports both all-electron molecules and frozen-environment S1 slabs via ``slab_ctx``.

    Parameters:
        model: Configured ``MaskedVB`` instance defining domains, roles, and active space.
        x: Packed masked orbital parameter vector at which to evaluate energy and gradient.
        functional: MC-PDFT functional (``'ftpbe'`` primary or ``'tpbe'`` diagnostic).
        grid_level: Becke-Lebedev quadrature level ``1..5`` (ignored if ``grid`` or ``slab_ctx`` is provided).
        grid_prune: Angular pruning policy (``'nwchem_prune'`` or ``'none'``).
        radii_adjust: Becke radii adjustment (``'treutler'``, ``'becke'``, or ``'none'``).
        rho_floor: Low-density cutoff for on-top functional derivatives.
        zeta_floor: Spin-polarization floor used in diagnostic ``tpbe`` mode near ``R = 1``.
        n_prim: Gaussian primitives per STO shell for internal ``STO6GAOEvaluator``.
        evaluator: Optional custom ``AOBasisEvaluator`` instance.
        grid: Optional fixed ``MolecularGrid`` instance reused across gradient/FD steps.
        atom_z: Optional atomic numbers for all-electron grid construction.
        atom_xyz: Optional Cartesian coordinates (Bohr) for all-electron grid construction.
        slab_ctx: Optional ``FrozenSlabPDFTContext`` for embedded Option S1 slab gradients.
        batch_size: Quadrature batch size controlling peak scratch memory.
        z_tol: Preconditioned CG residual tolerance for the Variant O1 Z-vector solve.
        ci_tol: Davidson residual tolerance for active CASCI eigenstate.
        gauge_tol: Singular-value threshold separating horizontal tangent vs gauge directions.
        ci_state: Optional mutable ``[civec]`` warm-start cache.

    Returns:
        :class:`MCPDFTOrbitalGradientResult` with total energy, decomposition, projected
        horizontal tangent gradient ``g_xi``, Z-vector diagnostics, and quadrature stats.
    """
    t0 = time.perf_counter()
    if diag_hess_mode not in ("pdft_fock", "cas_fock"):
        raise ValueError(f"Unknown diag_hess_mode={diag_hess_mode!r}; expected 'pdft_fock' or 'cas_fock'")
    n_thr = int(fci_n_threads)
    if n_thr < 1:
        raise ValueError(f"fci_n_threads must be >= 1, got {fci_n_threads}")
    st = _prepare_cas_and_grid_state(
        model,
        x,
        grid_level=grid_level,
        grid_prune=grid_prune,
        radii_adjust=radii_adjust,
        n_prim=n_prim,
        evaluator=evaluator,
        grid=grid,
        atom_z=atom_z,
        atom_xyz=atom_xyz,
        slab_ctx=slab_ctx,
        ci_tol=ci_tol,
        gauge_tol=gauge_tol,
        ci_state=ci_state,
        need_t3=True,
        prepared_state=prepared_state,
        low_tol=low_tol,
        timing_out=timing_out,
        n_ritz_recycle=n_ritz_recycle,
        use_fortran_kernel=use_fortran_kernel,
        fci_n_threads=fci_n_threads,
        track_state_ref=track_state_ref,
        n_track_roots=n_track_roots,
    )
    ints = model.ints
    n = st["n"]
    S = st["S"]
    Jm = st["Jm"]
    Km = st["Km"]
    ints_st = st.get("ints")
    ts = st["ts"]
    Xi = st["Xi"]
    Xa = st["Xa"]
    Ci = st["Ci"]
    Ca = st["Ca"]
    nact = st["nact"]
    cas_engine = st["cas_engine"]
    Fc_cas = st["Fc_cas"]
    h1_cas = st["h1_cas"]
    eri_cas = st["eri_cas"]
    t3 = st["t3"]
    e_act_cas = st["e_act_cas"]
    e_cas_tot = st["e_cas_tot"]
    civec = st["civec"]
    dm1_act = st["dm1_act"]
    dm2_act = st["dm2_act"]
    dm2_sym = st["dm2_sym"]
    e_vnn_cl = st["e_vnn_cl"]
    e_1e = st["e_1e"]
    e_coul = st["e_coul"]
    F_cl = st["F_cl"]

    # 3. Single quadrature pass for E_ot and exact on-top orbital + CI derivatives
    eff_ao_cache = ao_cache if ao_cache is not None else (slab_ctx.ao_cache if slab_ctx is not None else None)
    ot_key = (functional.lower(), float(rho_floor), float(zeta_floor), bool(return_atom_ot))
    if st.get("ot_assembled") is not None and st.get("ot_key") == ot_key:
        ot = st["ot_assembled"]
    else:
        ot = _assemble_ontop_ao_terms(
            st["ao_eval"],
            st["mol_grid"],
            Ci,
            Ca,
            dm1_act,
            dm2_sym,
            functional=functional,
            rho_floor=rho_floor,
            zeta_floor=zeta_floor,
            batch_size=batch_size,
            L_backproj=st["L_bp"],
            rho_env=st["rho_env"],
            grad_rho_env=st["grad_rho_env"],
            r2_cutoff_exp=r2_cutoff_exp,
            return_atom_ot=return_atom_ot,
            ao_cache=eff_ao_cache,
            timing_out=timing_out,
            dm1a_act=st.get("dm1a_act"),
            dm1b_act=st.get("dm1b_act"),
            rho_env_a=st.get("rho_env_a"),
            rho_env_b=st.get("rho_env_b"),
            grad_rho_env_a=st.get("grad_rho_env_a"),
            grad_rho_env_b=st.get("grad_rho_env_b"),
        )
    e_pdft_tot = e_vnn_cl + e_1e + e_coul + ot["e_ot_ha"]

    # Explicit MC-PDFT MO derivatives at fixed CI vector c0
    G_Ci_explicit = 4.0 * ((F_cl + ot["V_inact"]) @ Ci) if Ci.shape[1] > 0 else np.zeros((n, 0), dtype=np.float64)
    has_spin_pot = (
        ot.get("V_act_a") is not None
        and ot.get("V_act_b") is not None
        and st.get("dm1a_act") is not None
        and st.get("dm1b_act") is not None
    )
    if nact > 0:
        if has_spin_pot:
            G_Ca_explicit = (
                2.0 * ((F_cl + ot["V_act_a"]) @ Ca @ st["dm1a_act"] + (F_cl + ot["V_act_b"]) @ Ca @ st["dm1b_act"])
                + ot["G_Ca_ot2"]
            )
        else:
            G_Ca_explicit = 2.0 * ((F_cl + ot["V_act"]) @ Ca @ dm1_act) + ot["G_Ca_ot2"]
    else:
        G_Ca_explicit = np.zeros((n, 0), dtype=np.float64)

    # 4. Variant O1 Z-vector CI response wrt MaskedVB CAS Hamiltonian
    if cas_engine.n_dets > 1 and nact > 0:
        if has_spin_pot:
            h1_eff_a = Ca.T @ (F_cl + ot["V_act_a"]) @ Ca
            h1_eff_b = Ca.T @ (F_cl + ot["V_act_b"]) @ Ca
            h1_eff_a = 0.5 * (h1_eff_a + h1_eff_a.T)
            h1_eff_b = 0.5 * (h1_eff_b + h1_eff_b.T)
            h1_eff_pdft = 0.5 * (h1_eff_a + h1_eff_b)
            h1_eff_diff = 0.5 * (h1_eff_a - h1_eff_b)
        else:
            h1_eff_pdft = Ca.T @ (F_cl + ot["V_act"]) @ Ca
            h1_eff_pdft = 0.5 * (h1_eff_pdft + h1_eff_pdft.T)
            h1_eff_diff = None
        t_z0 = time.perf_counter()
        sigma_box_z: List[int] = []
        eff_defl_tol = (
            float(low_res_defl_tol)
            if low_res_defl_tol is not None
            else (max(1.0e-6, 2.0 * float(low_tol)) if low_tol is not None else 1.0e-6)
        )
        use_low = st["low_evecs"] is not None and st["low_evecs"].ndim == 2 and st["low_evecs"].shape[1] > 1
        z_evals = st["low_evals"] if use_low else st.get("ritz_evals")
        z_evecs = (
            st["low_evecs"]
            if use_low
            else (st.get("z_prec_evecs") if st.get("z_prec_evecs") is not None else st.get("ritz_evecs"))
        )
        z_res_in = st["low_res"] if use_low else st.get("ritz_res")
        z_hevecs = (
            st.get("low_H_evecs")
            if use_low
            else (st.get("z_prec_H_evecs") if st.get("z_prec_H_evecs") is not None else st.get("ritz_H_evecs"))
        )
        z_vec, z_res = cas_engine.solve_z_vector(
            h1_cas,
            eri_cas,
            e_act_cas,
            civec,
            h1_eff_pdft,
            ot["g_eff_4d"],
            h1_cas_diff=st.get("h1_cas_diff"),
            h1_eff_diff=h1_eff_diff,
            tol=z_tol,
            low_evals=z_evals,
            low_evecs=z_evecs,
            low_res=z_res_in,
            low_H_evecs=z_hevecs,
            z_init=z_init,
            low_res_defl_tol=eff_defl_tol,
            n_sigma_out=sigma_box_z,
            use_fortran_kernel=use_fortran_kernel,
            n_threads=fci_n_threads,
            allow_indefinite=bool(track_state_ref is not None or st.get("tracked_root_index", 0) > 0),
            z_reg_ha=z_reg_ha,
        )
        if timing_out is not None:
            timing_out["z_vector_s"] = timing_out.get("z_vector_s", 0.0) + float(time.perf_counter() - t_z0)
            if sigma_box_z:
                timing_out["n_sigma_z"] = timing_out.get("n_sigma_z", 0) + int(sigma_box_z[0])
        t_trdm0 = time.perf_counter()
        z_norm = float(np.linalg.norm(z_vec))
        dm1_z, dm2_z = cas_engine.make_transition_rdm12_sym(civec, z_vec)
        Pa_z = Ca @ dm1_z @ Ca.T
        if Jm is not None and Km is not None:
            Ja_z = (Jm @ Pa_z.ravel()).reshape(n, n)
            Ka_z = (Km @ Pa_z.ravel()).reshape(n, n)
        else:
            Ja_z, Ka_z = _jk_from_ints(ints_st, Pa_z)
        Q_z = np.einsum("mqrt,pqrt->mp", t3, dm2_z, optimize=True)
        G_Ca_z = 2.0 * (Fc_cas @ Ca @ dm1_z) + 2.0 * Q_z
        if st.get("h_diff") is not None:
            dm1_z_s = cas_engine.make_transition_rdm1_spin_diff_sym(civec, z_vec)
            G_Ca_z = G_Ca_z + 2.0 * (st["h_diff"] @ Ca @ dm1_z_s)
        G_Ci_z = 2.0 * ((2.0 * Ja_z - Ka_z) @ Ci) if Ci.shape[1] > 0 else np.zeros((n, 0), dtype=np.float64)
        if timing_out is not None:
            timing_out["trdm12_and_zgrad_s"] = timing_out.get("trdm12_and_zgrad_s", 0.0) + float(time.perf_counter() - t_trdm0)
    else:
        z_vec = np.zeros(cas_engine.n_dets, dtype=np.float64)
        z_norm = 0.0
        z_res = 0.0
        G_Ca_z = np.zeros_like(G_Ca_explicit)
        G_Ci_z = np.zeros_like(G_Ci_explicit)

    # 5. Exact sequential Lowdin pull-back & horizontal tangent projection
    t_pb0 = time.perf_counter()
    G_Ci_tot = G_Ci_explicit + G_Ci_z
    G_Ca_tot = G_Ca_explicit + G_Ca_z
    G_Xi, G_Xa = _sequential_lowdin_pullback(Xi, Xa, S, G_Ci_tot, G_Ca_tot)

    gi_iter = iter(G_Xi.T)
    ga_iter = iter(G_Xa.T)
    grads = [next(gi_iter) if role == "inactive" else next(ga_iter) for role in model.roles]
    gx_raw = np.concatenate([g[m] for g, m in zip(grads, model.masks)])

    B_list, _, _, _ = model.domain_bases()
    g_xi_parts: List[np.ndarray] = []
    g_u_proj_parts: List[np.ndarray] = []
    gauge_max = 0.0
    for p, Bp in enumerate(B_list):
        s0, s1 = int(model.off[p]), int(model.off[p + 1])
        gu_p = Bp.T @ gx_raw[s0:s1]
        if ts.Q_R_list[p].shape[1] > 0:
            g_r = ts.Q_R_list[p].T @ gu_p
            gauge_max = max(gauge_max, float(np.max(np.abs(g_r))))
        if ts.Q_T_list[p].shape[1] > 0:
            g_xi_p = ts.Q_T_list[p].T @ gu_p
            g_u_proj_p = ts.Q_T_list[p] @ g_xi_p
        else:
            g_xi_p = np.zeros(0, dtype=np.float64)
            g_u_proj_p = np.zeros_like(gu_p)
        g_xi_parts.append(g_xi_p)
        g_u_proj_parts.append(g_u_proj_p)

    g_xi = np.concatenate(g_xi_parts) if g_xi_parts else np.zeros(0, dtype=np.float64)
    g_l2 = float(np.linalg.norm(g_xi)) if g_xi.size else 0.0
    g_inf = float(np.max(np.abs(g_xi))) if g_xi.size else 0.0

    diag_hess_blocks: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    if compute_diag_hess:
        orbs_cur = model.orbitals(model.unpack_u(ts.u_parts))
        dh_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
        if diag_hess_mode == "cas_fock":
            # PT2-style generalized CAS Fock projected Hessian in each orbital's horizontal tangent block
            Pa_cas = Ca @ dm1_act @ Ca.T if nact > 0 else np.zeros((n, n), dtype=np.float64)
            if Jm is not None and Km is not None:
                Ja_cas = (Jm @ Pa_cas.ravel()).reshape(n, n)
                Ka_cas = (Km @ Pa_cas.ravel()).reshape(n, n)
            else:
                Ja_cas, Ka_cas = _jk_from_ints(ints_st, Pa_cas)
            F_cas_ao = 0.5 * ((Fc_cas + Ja_cas - 0.5 * Ka_cas) + (Fc_cas + Ja_cas - 0.5 * Ka_cas).T)
            for p, (m_p, Bp, Q_T) in enumerate(zip(model.masks, B_list, ts.Q_T_list)):
                d_p = Q_T.shape[1]
                if d_p == 0:
                    continue
                occ_w = 2.0 if model.roles[p] == "inactive" else 1.0
                v_p = orbs_cur[p]
                e_p = float(v_p @ F_cas_ao @ v_p) / max(float(v_p @ S @ v_p), 1.0e-14)
                F_u = Bp.T @ F_cas_ao[np.ix_(m_p, m_p)] @ Bp
                F_t = Q_T.T @ F_u @ Q_T
                F_t = 0.5 * (F_t + F_t.T)
                evals_t, evecs_t = np.linalg.eigh(F_t)
                dh_eig = 2.0 * occ_w * np.maximum(evals_t - e_p, 0.05)
                dh_blocks.append((dh_eig, evecs_t))
        else:
            F_inact_pdft = 0.5 * ((F_cl + ot["V_inact"]) + (F_cl + ot["V_inact"]).T)
            F_act_pdft = 0.5 * ((F_cl + ot["V_act"]) + (F_cl + ot["V_act"]).T)
            for p, (m_p, Bp, Q_T) in enumerate(zip(model.masks, B_list, ts.Q_T_list)):
                d_p = Q_T.shape[1]
                if d_p == 0:
                    continue
                F_ao = F_inact_pdft if model.roles[p] == "inactive" else F_act_pdft
                occ_w = 2.0 if model.roles[p] == "inactive" else 1.0
                v_p = orbs_cur[p]
                e_p = float(v_p @ F_ao @ v_p) / max(float(v_p @ S @ v_p), 1.0e-14)
                F_u = Bp.T @ F_ao[np.ix_(m_p, m_p)] @ Bp
                F_t = Q_T.T @ F_u @ Q_T
                F_t = 0.5 * (F_t + F_t.T)
                evals_t, evecs_t = np.linalg.eigh(F_t)
                dh_eig = 2.0 * occ_w * np.maximum(evals_t - e_p, 0.10)
                dh_blocks.append((dh_eig, evecs_t))
        diag_hess_blocks = dh_blocks
    if timing_out is not None:
        timing_out["pullback_and_diag_s"] = timing_out.get("pullback_and_diag_s", 0.0) + float(time.perf_counter() - t_pb0)

    return MCPDFTOrbitalGradientResult(
        functional=functional.lower(),
        energy_ha=float(e_pdft_tot),
        e_vnn_ha=e_vnn_cl,
        e_1e_ha=e_1e,
        e_coulomb_ha=e_coul,
        e_ot_ha=ot["e_ot_ha"],
        e_ot_x_ha=ot["e_ot_x_ha"],
        e_ot_c_ha=ot["e_ot_c_ha"],
        e_cas_ha=e_cas_tot,
        g_xi=g_xi,
        g_u_proj_parts=g_u_proj_parts,
        gx_raw=gx_raw,
        tangent=ts,
        gauge_grad_inf_norm=float(gauge_max),
        grad_pdft_norm_l2=g_l2,
        grad_pdft_norm_inf=g_inf,
        z_vector_norm=z_norm,
        z_vector_residual=z_res,
        civec=civec,
        dm1_act=dm1_act,
        dm2_act=dm2_act,
        n_elec_integrated=ot["n_elec_integrated"],
        min_pi_raw=ot["min_pi_raw"],
        n_pi_clamped=ot["n_pi_clamped"],
        frac_r_gt_1_15=ot["frac_r_gt_1_15"],
        wall_time_s=float(time.perf_counter() - t0),
        diag_hess_blocks=diag_hess_blocks,
        e_ot_by_atom=ot.get("e_ot_by_atom"),
        z_vec=z_vec,
        low_evecs=st["low_evecs"] if st["low_evecs"].ndim == 2 and st["low_evecs"].shape[1] > 1 else None,
        D_tot_ao=st["D_act_tot"],
        Ci=Ci,
        Ca=Ca,
        ritz_evecs=st.get("ritz_evecs"),
    )


def _orbital_locality_profile(model: Any, x: np.ndarray) -> np.ndarray:
    """Compute per-orbital own-atom Lowdin character vector across ``model.roles``."""
    from phatpsy.localized_vb import own_atom_character

    ints = model.ints
    n_at = int(np.max(ints.atom_of)) + 1
    S = 0.5 * (np.asarray(ints.S, dtype=np.float64) + np.asarray(ints.S, dtype=np.float64).T)
    w, v = np.linalg.eigh(S)
    S_half = (v * np.sqrt(np.maximum(w, 0.0))[None, :]) @ v.T
    S_inv_half = (v * (np.maximum(w, 1.0e-12) ** -0.5)[None, :]) @ v.T
    _ = S_inv_half  # keep convention aligned with own_atom_character

    orbs = model.orbitals(x)
    chars: List[float] = []
    for col, mask in zip(orbs, model.masks):
        # Assign dominant atom inside mask as orbital's home atom
        atom_counts = np.bincount(np.asarray(ints.atom_of[mask], dtype=int), minlength=n_at)
        home_atom = int(np.argmax(atom_counts))
        # Own-atom Lowdin weight in atom subspace: (S^{1/2} col)_home^2 / ||S^{1/2} col||^2
        sc = S_half @ col
        nrm2 = max(float(np.dot(sc, sc)), 1.0e-15)
        w_at = float(np.sum(sc[np.asarray(ints.atom_of, dtype=int) == home_atom] ** 2) / nrm2)
        _ = own_atom_character
        chars.append(w_at)
    return np.asarray(chars, dtype=np.float64)


def compute_mc_pdft_1step_diagnostic(
    model: Any,
    x_opt: np.ndarray,
    *,
    functional: str = "ftpbe",
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    zeta_floor: float = 1.0e-8,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[Sequence[float]]] = None,
    slab_ctx: Optional[FrozenSlabPDFTContext] = None,
    batch_size: int = 2048,
    r_trust: float = 0.10,
    is_slab: bool = False,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Run Step A 1-step trust-region diagnostic at a converged ``MaskedVB`` reference.

    Compares ``||g_PDFT^M||`` against ``||g_VB^M||`` and probes a backtracking
    Riemannian steepest-descent step up to ``r_trust`` rad along ``-g_xi``. Does NOT
    perform iterative OO optimization (Step B; deferred pending Jack's Step A gate ruling;
    reuses Step A gradient and will share ``phatpsy/masked_trust_region.py`` in Step B).
    """
    t0 = time.perf_counter()
    HA_TO_MHA = 1000.0

    # Reuse single grid & AO evaluator for both point 0 and 1-step trial evaluation
    if slab_ctx is None:
        if evaluator is None:
            evaluator = STO6GAOEvaluator(model.ints.basis, n_prim=n_prim)
        if grid is None:
            if atom_z is None or atom_xyz is None:
                az, ax = _infer_atom_coords_and_z(model.ints)
            else:
                az, ax = atom_z, atom_xyz
            grid = build_molecular_grid(
                az,
                ax,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
            )

    e_vb_0, g_vb_xi, _, _, _ = model.projected_energy_and_grad(x_opt)
    grad_vb_l2 = float(np.linalg.norm(g_vb_xi)) if g_vb_xi.size else 0.0
    grad_vb_inf = float(np.max(np.abs(g_vb_xi))) if g_vb_xi.size else 0.0

    res_0 = compute_mc_pdft_orbital_gradient(
        model,
        x_opt,
        functional=functional,
        grid_level=grid_level,
        grid_prune=grid_prune,
        radii_adjust=radii_adjust,
        rho_floor=rho_floor,
        zeta_floor=zeta_floor,
        n_prim=n_prim,
        evaluator=evaluator,
        grid=grid,
        atom_z=atom_z,
        atom_xyz=atom_xyz,
        slab_ctx=slab_ctx,
        batch_size=batch_size,
        ci_state=ci_state,
    )
    own_0 = _orbital_locality_profile(model, x_opt)
    occ_0 = np.sort(np.linalg.eigvalsh(res_0.dm1_act))[::-1] if res_0.dm1_act.size else np.zeros(0)

    # Lightweight trial-state summary (energy-only quadrature + 1-root Davidson; avoids full gradient/Z-vector in backtracking)
    delta_e_1step_ha = 0.0
    delta_e_vb_1step_ha = 0.0
    delta_e_ot_1step_ha = 0.0
    step_norm = 0.0
    safeguard_triggered = False
    x_1 = x_opt
    civec_1 = res_0.civec
    dm1_1 = res_0.dm1_act
    n_elec_int_1 = float(res_0.n_elec_integrated)
    min_pi_raw_1 = float(res_0.min_pi_raw)
    n_pi_clamped_1 = int(res_0.n_pi_clamped)
    frac_r_1 = float(res_0.frac_r_gt_1_15)
    e_elec_0 = float(res_0.e_1e_ha + res_0.e_coulomb_ha + res_0.e_ot_ha)

    if res_0.grad_pdft_norm_l2 > 1.0e-12 and res_0.tangent.total_dim > 0:
        for alpha in (r_trust, 0.5 * r_trust, 0.25 * r_trust, 0.1 * r_trust):
            xi_step = -(alpha / res_0.grad_pdft_norm_l2) * res_0.g_xi
            x_try = model.retract_xi(x_opt, xi_step, tangent=res_0.tangent)
            st_try = _prepare_cas_and_grid_state(
                model,
                x_try,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
                n_prim=n_prim,
                evaluator=evaluator,
                grid=grid,
                atom_z=atom_z,
                atom_xyz=atom_xyz,
                slab_ctx=slab_ctx,
                ci_state=[res_0.civec],
                need_t3=False,
            )
            ot_try = _eval_ontop_energy_only(
                st_try["ao_eval"],
                st_try["mol_grid"],
                st_try["Ci"],
                st_try["Ca"],
                st_try["dm1_act"],
                st_try["dm2_sym"],
                functional=functional,
                rho_floor=rho_floor,
                batch_size=batch_size,
                L_backproj=st_try["L_bp"],
                rho_env=st_try["rho_env"],
                grad_rho_env=st_try["grad_rho_env"],
                return_stats=True,
            )
            e_elec_try = float(st_try["e_1e"] + st_try["e_coul"] + ot_try["e_ot_ha"])
            d_e_try = e_elec_try - e_elec_0
            ci_ovlp = abs(float(np.dot(res_0.civec, st_try["civec"])))
            vb_penalty_ha = float(st_try["e_cas_tot"] - e_vb_0)
            vb_limit = 0.50 if is_slab else 0.25
            if d_e_try <= 0.0 and ci_ovlp >= 0.70 and vb_penalty_ha <= vb_limit:
                x_1 = x_try
                civec_1 = st_try["civec"]
                dm1_1 = st_try["dm1_act"]
                n_elec_int_1 = float(ot_try["n_elec_integrated"])
                min_pi_raw_1 = float(ot_try["min_pi_raw"])
                n_pi_clamped_1 = int(ot_try["n_pi_clamped"])
                frac_r_1 = float(ot_try["frac_r_gt_1_15"])
                delta_e_1step_ha = d_e_try
                delta_e_vb_1step_ha = vb_penalty_ha
                delta_e_ot_1step_ha = float(ot_try["e_ot_ha"] - res_0.e_ot_ha)
                step_norm = float(alpha)
                break
            safeguard_triggered = True

    own_1 = _orbital_locality_profile(model, x_1)
    occ_1 = np.sort(np.linalg.eigvalsh(dm1_1))[::-1] if dm1_1.size else np.zeros(0)
    own_drift = own_1 - own_0
    occ_drift = occ_1 - occ_0
    ci_overlap_1step = abs(float(np.dot(res_0.civec, civec_1)))
    stat_ratio = float(res_0.grad_pdft_norm_l2 / max(grad_vb_l2, 1.0e-12))

    return {
        "functional": functional.lower(),
        "n_horiz_dirs": int(res_0.tangent.total_dim),
        "e_vb_0_ha": float(e_vb_0),
        "e_pdft_0_ha": float(res_0.energy_ha),
        "e_ot_0_ha": float(res_0.e_ot_ha),
        "e_cl_0_ha": float(res_0.e_vnn_ha + res_0.e_1e_ha + res_0.e_coulomb_ha),
        "grad_vb_norm_l2": grad_vb_l2,
        "grad_vb_norm_inf": grad_vb_inf,
        "grad_pdft_norm_l2": res_0.grad_pdft_norm_l2,
        "grad_pdft_norm_inf": res_0.grad_pdft_norm_inf,
        "stationarity_ratio": stat_ratio,
        "gauge_grad_inf_norm": res_0.gauge_grad_inf_norm,
        "z_vector_norm": res_0.z_vector_norm,
        "z_vector_residual": res_0.z_vector_residual,
        "trust_step_norm": step_norm,
        "delta_e_1step_ha": delta_e_1step_ha,
        "delta_e_1step_mha": float(delta_e_1step_ha * HA_TO_MHA),
        "delta_e_vb_1step_mha": float(delta_e_vb_1step_ha * HA_TO_MHA),
        "delta_e_ot_1step_mha": float(delta_e_ot_1step_ha * HA_TO_MHA),
        "delta_e_cl_1step_mha": float((delta_e_1step_ha - delta_e_ot_1step_ha) * HA_TO_MHA),
        "ci_overlap_1step": float(ci_overlap_1step),
        "max_own_atom_drift": float(np.max(np.abs(own_drift))) if own_drift.size else 0.0,
        "rms_own_atom_drift": float(np.sqrt(np.mean(own_drift * own_drift))) if own_drift.size else 0.0,
        "max_nat_occ_drift": float(np.max(np.abs(occ_drift))) if occ_drift.size else 0.0,
        "n_elec_integrated_0": float(res_0.n_elec_integrated),
        "n_elec_integrated_1": float(n_elec_int_1),
        "min_pi_raw_0": float(res_0.min_pi_raw),
        "min_pi_raw_1": float(min_pi_raw_1),
        "n_pi_clamped_0": int(res_0.n_pi_clamped),
        "n_pi_clamped_1": int(n_pi_clamped_1),
        "frac_r_gt_1_15_0": float(res_0.frac_r_gt_1_15),
        "frac_r_gt_1_15_1": float(frac_r_1),
        "safeguard_triggered": bool(safeguard_triggered),
        "grad_wall_time_s": float(res_0.wall_time_s),
        "wall_time_s": float(time.perf_counter() - t0),
    }


@dataclass
class OOMCPDFTResult:
    """Complete result, safeguards, and drift metrics for iterative OO-MC-PDFT."""

    mc_pdft_result: MCPDFTResult
    functional: str
    converged: bool
    stop_reason: str
    n_iter: int
    n_evals: int
    e_vb_0_ha: float
    e_vb_final_ha: float
    e_pdft_0_ha: float
    e_pdft_final_ha: float
    delta_e_oo_ha: float
    delta_e_oo_mha: float
    delta_e_vb_relax_ha: float
    delta_e_vb_relax_mha: float
    grad_0_norm_l2: float
    grad_final_norm_l2: float
    grad_final_norm_inf: float
    z_vector_residual_final: float
    drift_metrics: Dict[str, Any]
    safeguards: Dict[str, Any]
    history: List[Dict[str, Any]]
    x_opt: np.ndarray
    Ci_opt: np.ndarray
    Ca_opt: np.ndarray
    dm1_act: np.ndarray
    dm2_act: np.ndarray
    wall_time_s: float
    stop_category: str = ""
    iter0_wall_time_s: float = 0.0
    final_rejected_iter_wall_time_s: float = 0.0
    timing_breakdown: Dict[str, Any] = field(default_factory=dict)
    e_ot_by_atom: Optional[List[float]] = None
    civec_opt: Optional[np.ndarray] = None

    def summary_dict(self) -> Dict[str, Any]:
        """JSON-serializable summary without large MO/RDM coefficient arrays."""
        out = {
            "functional": str(self.functional),
            "converged": bool(self.converged),
            "stop_category": str(self.stop_category),
            "stop_reason": str(self.stop_reason),
            "n_iter": int(self.n_iter),
            "n_evals": int(self.n_evals),
            "e_vb_0_ha": float(self.e_vb_0_ha),
            "e_vb_final_ha": float(self.e_vb_final_ha),
            "e_pdft_0_ha": float(self.e_pdft_0_ha),
            "e_pdft_final_ha": float(self.e_pdft_final_ha),
            "delta_e_oo_ha": float(self.delta_e_oo_ha),
            "delta_e_oo_mha": float(self.delta_e_oo_mha),
            "delta_e_vb_relax_ha": float(self.delta_e_vb_relax_ha),
            "delta_e_vb_relax_mha": float(self.delta_e_vb_relax_mha),
            "grad_0_norm_l2": float(self.grad_0_norm_l2),
            "grad_final_norm_l2": float(self.grad_final_norm_l2),
            "grad_final_norm_inf": float(self.grad_final_norm_inf),
            "z_vector_residual_final": float(self.z_vector_residual_final),
            "drift_metrics": dict(self.drift_metrics),
            "safeguards": dict(self.safeguards),
            "history": list(self.history),
            "wall_time_s": float(self.wall_time_s),
            "iter0_wall_time_s": float(self.iter0_wall_time_s),
            "final_rejected_iter_wall_time_s": float(self.final_rejected_iter_wall_time_s),
            "timing_breakdown": dict(self.timing_breakdown),
        }
        if self.e_ot_by_atom is not None:
            out["e_ot_by_atom"] = [float(v) for v in self.e_ot_by_atom]
        return out

    def to_dict(self) -> Dict[str, Any]:
        d = self.summary_dict()
        d["mc_pdft"] = self.mc_pdft_result.to_dict()
        return d


def _compute_active_atom_spins(
    ints: Any,
    cas_engine: _ActiveCASCIZVectorEngine,
    Ca: np.ndarray,
    civec: np.ndarray,
) -> List[float]:
    """Compute per-atom Lowdin active spin populations ``<n_alpha - n_beta>``."""
    n_at = int(np.max(ints.atom_of)) + 1
    if Ca.shape[1] == 0:
        return [0.0] * n_at
    S = 0.5 * (np.asarray(ints.S, dtype=np.float64) + np.asarray(ints.S, dtype=np.float64).T)
    w, v = np.linalg.eigh(S)
    S_half = (v * np.sqrt(np.maximum(w, 1.0e-14))[None, :]) @ v.T
    dm1_s = cas_engine.make_rdm1_spin_diff(civec)
    D_spin_ao = Ca @ dm1_s @ Ca.T
    pop_s = np.diag(S_half @ D_spin_ao @ S_half)
    atom_of = np.asarray(ints.atom_of, dtype=int)
    return [float(np.sum(pop_s[atom_of == a])) for a in range(n_at)]


def default_oo_mc_pdft_trust_config(**overrides: Any) -> Any:
    """Return the approved default ``MaskedTrustRegionConfig`` for OO-MC-PDFT.

    Applies Jack's Dec 10, 2026 approved refinement defaults: sphere-transported
    Riemannian L-BFGS (memory 8) with diagonal PDFT-Fock preconditioning
    (``diag_hess_floor=0.10``), Fletcher trust region (``0.10`` / ``1e-4`` /
    ``0.25`` rad; ``tr_grow_rho=0.75``, ``tr_grow_factor=1.5``,
    ``tr_grow_require_boundary=True``), ``max_iter=60``,
    ``max_ref_rise_ha=0.25``, ``max_orb_rotation_rad=0.50``, and
    ``min_ci_overlap=0.70``. Keyword overrides replace any field selectively.
    """
    from phatpsy.masked_trust_region import MaskedTrustRegionConfig

    params: Dict[str, Any] = {
        "max_iter": 60,
        "etol": 1.0e-6,
        "gtol": 1.0e-4,
        "ttol": 1.0e-4,
        "trust_radius": 0.10,
        "trust_radius_min": 1.0e-4,
        "trust_radius_max": 0.25,
        "denom_min": 0.0,
        "t_max": 1.0e9,
        "max_ref_rise_ha": 0.25,
        "max_orb_rotation_rad": 0.50,
        "min_ci_overlap": 0.70,
        "use_diag_precond": True,
        "diag_hess_floor": 0.10,
        "use_lbfgs": True,
        "lbfgs_memory": 8,
        "tr_grow_rho": 0.75,
        "tr_grow_factor": 1.5,
        "tr_shrink_rho": 0.25,
        "tr_shrink_factor": 0.5,
        "tr_grow_require_boundary": True,
    }
    params.update(overrides)
    return MaskedTrustRegionConfig(**params)


def optimize_mc_pdft_orbitals(
    model: Any,
    x_opt: np.ndarray,
    *,
    functional: str = "ftpbe",
    grid_level: int = 4,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    zeta_floor: float = 1.0e-8,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[Sequence[float]]] = None,
    slab_ctx: Optional[FrozenSlabPDFTContext] = None,
    batch_size: int = 2048,
    trust_config: Optional[Any] = None,
    x_anchor: Optional[np.ndarray] = None,
    is_slab: bool = False,
    r2_cutoff_exp: Optional[float] = 50.0,
    z_tol: float = 1.0e-6,
    ci_tol: float = 1.0e-7,
    gauge_tol: float = 1.0e-8,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
    diag_hess_mode: str = "pdft_fock",
    cache_ao_grid: bool = True,
    ao_cache_max_mb: float = 1024.0,
    skip_trial_grid_on_guard: bool = True,
    trial_need_low_space: bool = True,
    low_tol: Optional[float] = None,
    record_timing_breakdown: bool = False,
    fci_n_threads: int = 1,
    adaptive_ci_tol: bool = True,
    n_ritz_recycle: int = 6,
    use_fortran_kernel: Optional[bool] = None,
    allow_ao_cache_memmap: Optional[bool] = None,
    scratch_dir: Optional[Union[str, Path]] = None,
    track_ci_root: bool = False,
    n_track_roots: int = 8,
    z_reg_ha: Optional[float] = None,
    initial_track_state_ref: Optional[np.ndarray] = None,
) -> OOMCPDFTResult:
    """Iteratively relax MaskedVB orbitals against ``E_MC-PDFT`` inside fixed domain masks.

    Uses Variant O1 exact analytic gradients (Handy-Schaefer CI Z-vector), diagonal PDFT-Fock
    preconditioning + sphere-transported Riemannian L-BFGS (``lbfgs_memory=8``) via shared
    ``phatpsy.masked_trust_region.run_masked_trust_region``, approved safeguard defaults
    (``trust_radius=0.10``/``1e-4``/``0.25``, ``max_iter=60``, ``max_ref_rise_ha=0.25``,
    ``max_orb_rotation_rad=0.50``, ``min_ci_overlap=0.70``), fixed-geometry AO/gradient
    quadrature caching (``cache_ao_grid=True``, capped at ``ao_cache_max_mb=1024.0``),
    guard-triggered trial grid skipping (``skip_trial_grid_on_guard=True``), and Option J1
    frozen-environment slab caching when ``slab_ctx`` is provided. Zero PySCF imports.
    """
    from phatpsy.masked_trust_region import run_masked_trust_region

    if diag_hess_mode not in ("pdft_fock", "cas_fock"):
        raise ValueError(f"Unknown diag_hess_mode={diag_hess_mode!r}; expected 'pdft_fock' or 'cas_fock'")
    n_thr = int(fci_n_threads)
    if n_thr < 1:
        raise ValueError(f"fci_n_threads must be >= 1, got {fci_n_threads}")

    t0 = time.perf_counter()
    HA_TO_MHA = 1000.0
    func = functional.lower()

    if trust_config is not None:
        tr_cfg = trust_config
    else:
        tr_cfg = default_oo_mc_pdft_trust_config()

    # Reuse single deterministic grid & AO evaluator across all iterations
    if slab_ctx is not None:
        ao_eval = slab_ctx.ao_eval
        mol_grid = slab_ctx.grid
    else:
        ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(model.ints.basis, n_prim=n_prim)
        if grid is not None:
            mol_grid = grid
        else:
            if atom_z is None or atom_xyz is None:
                az, ax = _infer_atom_coords_and_z(model.ints)
            else:
                az, ax = atom_z, atom_xyz
            mol_grid = build_molecular_grid(
                az,
                ax,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
            )

    ao_cache: Optional[CachedAOGrid] = None
    ao_cache_owned = False
    ao_cache_build_s = 0.0
    if cache_ao_grid:
        if slab_ctx is not None and slab_ctx.ao_cache is not None:
            ao_cache = slab_ctx.ao_cache
        else:
            use_mm_cache = (
                bool(allow_ao_cache_memmap)
                if allow_ao_cache_memmap is not None
                else (getattr(model.ints, "eri_storage_mode", "memory") == "memmap")
            )
            ao_cache = build_cached_ao_grid(
                ao_eval,
                mol_grid,
                L_backproj=(slab_ctx.L_backproj if slab_ctx is not None else None),
                r2_cutoff_exp=r2_cutoff_exp,
                batch_size=batch_size,
                max_memory_mb=ao_cache_max_mb,
                allow_memmap=use_mm_cache,
                scratch_dir=scratch_dir,
            )
            if ao_cache is not None:
                ao_cache_build_s = float(ao_cache.build_wall_time_s)
                ao_cache_owned = True

    timing_acc: Dict[str, Any] = {}
    t_dict: Optional[Dict[str, float]] = timing_acc if record_timing_breakdown else None

    eff_z_reg_ha = float(z_reg_ha) if z_reg_ha is not None else (1.0e-4 if track_ci_root else 0.0)
    eff_n_ritz = max(int(n_ritz_recycle), int(n_track_roots)) if track_ci_root else int(n_ritz_recycle)
    last_trial: Dict[str, Any] = {"x": None, "st": None}
    state_0_holder: Dict[str, Any] = {}
    ref_0_holder: Dict[str, float] = {}

    def _resolve_tols(prev_state: Optional[Dict[str, Any]]) -> Tuple[float, float, Optional[float]]:
        if not adaptive_ci_tol:
            return float(ci_tol), float(z_tol), low_tol
        if prev_state is None:
            if track_ci_root:
                return min(float(ci_tol), 1.0e-9), min(float(z_tol), 1.0e-9), low_tol
            eff_ci = min(1.0e-4, max(float(ci_tol), 1.0e-6))
            eff_z = min(1.0e-4, max(float(z_tol), 1.0e-5))
            return eff_ci, eff_z, low_tol
        g_vec = prev_state.get("g_xi")
        if g_vec is not None and len(g_vec) > 0:
            g_norm = float(np.linalg.norm(g_vec))
            g_inf = float(np.max(np.abs(g_vec)))
        else:
            g_norm = 1.0
            g_inf = 1.0
        if g_inf <= 5.0 * tr_cfg.gtol:
            return 1.0e-12, 1.0e-12, low_tol
        if track_ci_root:
            eff_ci = min(1.0e-9, max(1.0e-11, 1.0e-6 * g_norm))
            eff_z = min(1.0e-9, max(1.0e-11, 1.0e-6 * g_norm))
            return eff_ci, eff_z, low_tol
        eff_ci = min(1.0e-4, max(1.0e-8, 1.0e-3 * g_norm))
        eff_z = min(1.0e-4, max(1.0e-8, 1.0e-3 * g_norm))
        return eff_ci, eff_z, low_tol

    def _eval_fn(x: np.ndarray, prev_state: Optional[Dict[str, Any]], need_grad: bool) -> Dict[str, Any]:
        eff_ci_tol, eff_z_tol, eff_low_tol = _resolve_tols(prev_state)
        if prev_state is not None:
            warm = prev_state.get("ritz_evecs")
            if warm is None:
                warm = prev_state.get("low_evecs")
            if warm is None:
                warm = prev_state.get("ci_vec")
            ci_box: Optional[List[Optional[np.ndarray]]] = [warm] if warm is not None else None
        else:
            ci_box = list(ci_state) if ci_state is not None else None

        t_ref = (prev_state.get("ci_vec") if prev_state is not None else initial_track_state_ref) if track_ci_root else None
        if not need_grad:
            st = _prepare_cas_and_grid_state(
                model,
                x,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
                n_prim=n_prim,
                evaluator=ao_eval,
                grid=mol_grid,
                atom_z=atom_z,
                atom_xyz=atom_xyz,
                slab_ctx=slab_ctx,
                ci_tol=eff_ci_tol,
                gauge_tol=gauge_tol,
                ci_state=ci_box,
                need_t3=False,
                need_low_space=bool(trial_need_low_space and low_tol is not None),
                low_tol=eff_low_tol,
                timing_out=t_dict,
                n_ritz_recycle=eff_n_ritz,
                use_fortran_kernel=use_fortran_kernel,
                fci_n_threads=n_thr,
                track_state_ref=t_ref,
                n_track_roots=n_track_roots,
            )
            if skip_trial_grid_on_guard:
                e_ref_try = float(st["e_cas_tot"])
                e_ref_0_val = ref_0_holder.get("e_ref_0")
                prev_ci_1d = prev_state.get("ci_vec") if prev_state is not None else None
                civec_try = st["civec"]
                ref_rise_hit = (
                    e_ref_0_val is not None and (e_ref_try - e_ref_0_val) > tr_cfg.max_ref_rise_ha
                )
                root_flip_hit = (
                    prev_ci_1d is not None
                    and civec_try is not None
                    and prev_ci_1d.shape == civec_try.shape
                    and abs(float(np.sum(prev_ci_1d * civec_try))) < tr_cfg.min_ci_overlap
                )
                if ref_rise_hit or root_flip_hit:
                    timing_acc["n_trial_grid_skipped"] = int(timing_acc.get("n_trial_grid_skipped", 0)) + 1
                    return {
                        "e_tot_ha": float(prev_state["e_tot_ha"]) if prev_state is not None else float(st["e_vnn_cl"] + st["e_1e"] + st["e_coul"]),
                        "e_ref_ha": e_ref_try,
                        "ci_vec": civec_try,
                        "low_evecs": None,
                        "ritz_evecs": None,
                        "min_denom_ha": 0.0,
                        "max_amp": 0.0,
                        "amp_diff": float("inf"),
                    }

            ot_trial = _assemble_ontop_ao_terms(
                st["ao_eval"],
                st["mol_grid"],
                st["Ci"],
                st["Ca"],
                st["dm1_act"],
                st["dm2_sym"],
                functional=func,
                rho_floor=rho_floor,
                zeta_floor=zeta_floor,
                batch_size=batch_size,
                L_backproj=st["L_bp"],
                rho_env=st["rho_env"],
                grad_rho_env=st["grad_rho_env"],
                r2_cutoff_exp=r2_cutoff_exp,
                return_atom_ot=True,
                ao_cache=ao_cache,
                timing_out=t_dict,
            )
            st["ot_assembled"] = ot_trial
            st["ot_key"] = (func, float(rho_floor), float(zeta_floor), True)
            last_trial["x"] = np.asarray(x, dtype=np.float64).copy()
            last_trial["st"] = st
            low_ev = st["low_evecs"] if (st["low_evecs"].ndim == 2 and st["low_evecs"].shape[1] > 1) else None
            return {
                "e_tot_ha": float(st["e_vnn_cl"] + st["e_1e"] + st["e_coul"] + ot_trial["e_ot_ha"]),
                "e_ref_ha": float(st["e_cas_tot"]),
                "ci_vec": st["civec"],
                "low_evecs": low_ev,
                "ritz_evecs": st.get("ritz_evecs"),
                "min_denom_ha": 0.0,
                "max_amp": 0.0,
                "amp_diff": float("inf"),
            }

        prep_st = None
        if last_trial["x"] is not None and np.array_equal(x, last_trial["x"]):
            prep_st = last_trial["st"]
        z_warm = prev_state.get("z_vec") if prev_state is not None else None
        gres = compute_mc_pdft_orbital_gradient(
            model,
            x,
            functional=func,
            grid_level=grid_level,
            grid_prune=grid_prune,
            radii_adjust=radii_adjust,
            rho_floor=rho_floor,
            zeta_floor=zeta_floor,
            n_prim=n_prim,
            evaluator=ao_eval,
            grid=mol_grid,
            atom_z=atom_z,
            atom_xyz=atom_xyz,
            slab_ctx=slab_ctx,
            batch_size=batch_size,
            z_tol=eff_z_tol,
            ci_tol=eff_ci_tol,
            gauge_tol=gauge_tol,
            ci_state=ci_box,
            z_init=z_warm,
            prepared_state=prep_st,
            r2_cutoff_exp=r2_cutoff_exp,
            return_atom_ot=True,
            compute_diag_hess=True,
            diag_hess_mode=diag_hess_mode,
            ao_cache=ao_cache,
            low_tol=eff_low_tol,
            timing_out=t_dict,
            n_ritz_recycle=eff_n_ritz,
            use_fortran_kernel=use_fortran_kernel,
            fci_n_threads=n_thr,
            track_state_ref=t_ref,
            n_track_roots=n_track_roots,
            z_reg_ha=eff_z_reg_ha,
        )
        out = {
            "e_tot_ha": float(gres.energy_ha),
            "e_ref_ha": float(gres.e_cas_ha),
            "g_xi": gres.g_xi,
            "tangent": gres.tangent,
            "diag_hess_blocks": gres.diag_hess_blocks,
            "ci_vec": gres.civec,
            "low_evecs": gres.low_evecs,
            "ritz_evecs": gres.ritz_evecs,
            "z_vec": gres.z_vec,
            "D_tot_ao": gres.D_tot_ao,
            "min_denom_ha": 0.0,
            "max_amp": 0.0,
            "amp_diff": float("inf"),
            "ci_tol_used": float(eff_ci_tol),
            "z_tol_used": float(eff_z_tol),
            "grad_res": gres,
        }
        if prev_state is None:
            state_0_holder["state_0"] = out
            ref_0_holder["e_ref_0"] = float(gres.e_cas_ha)
        return out

    x0_arr = np.asarray(x_opt, dtype=np.float64)
    try:
        tr_res: MaskedTrustRegionResult = run_masked_trust_region(
            model, x0_arr, _eval_fn, config=tr_cfg, x_anchor=x_anchor
        )

        state_0 = state_0_holder["state_0"]
        res_0: MCPDFTOrbitalGradientResult = state_0["grad_res"]
        res_fin: MCPDFTOrbitalGradientResult = tr_res.final_state["grad_res"]
        final_grad_l2 = float(tr_res.grad_norm_l2)
        final_grad_inf = float(tr_res.grad_norm_inf)
        if adaptive_ci_tol and (
            tr_res.final_state.get("ci_tol_used", 0.0) > 1.0e-12
            or tr_res.final_state.get("z_tol_used", 0.0) > 1.0e-12
        ):
            warm_fin = res_fin.ritz_evecs if res_fin.ritz_evecs is not None else (
                res_fin.low_evecs if res_fin.low_evecs is not None else res_fin.civec
            )
            res_fin = compute_mc_pdft_orbital_gradient(
                model,
                tr_res.x_opt,
                functional=func,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
                rho_floor=rho_floor,
                zeta_floor=zeta_floor,
                n_prim=n_prim,
                evaluator=ao_eval,
                grid=mol_grid,
                atom_z=atom_z,
                atom_xyz=atom_xyz,
                slab_ctx=slab_ctx,
                batch_size=batch_size,
                z_tol=1.0e-12,
                ci_tol=1.0e-12,
                gauge_tol=gauge_tol,
                ci_state=[warm_fin],
                z_init=res_fin.z_vec,
                r2_cutoff_exp=r2_cutoff_exp,
                return_atom_ot=True,
                compute_diag_hess=False,
                ao_cache=ao_cache,
                low_tol=low_tol,
                timing_out=t_dict,
                n_ritz_recycle=eff_n_ritz,
                use_fortran_kernel=use_fortran_kernel,
                fci_n_threads=n_thr,
                track_state_ref=(res_fin.civec if track_ci_root else None),
                n_track_roots=n_track_roots,
                z_reg_ha=eff_z_reg_ha,
            )
            final_grad_l2 = float(res_fin.grad_pdft_norm_l2)
            final_grad_inf = float(res_fin.grad_pdft_norm_inf)
    finally:
        if ao_cache_owned and ao_cache is not None and ao_cache.storage_mode == "memmap":
            ao_cache.close()

    # Drift & interpretability metrics
    anchor_x = np.asarray(x0_arr if x_anchor is None else x_anchor, dtype=np.float64)
    own_0 = _orbital_locality_profile(model, anchor_x)
    own_f = _orbital_locality_profile(model, tr_res.x_opt)
    own_drift = own_f - own_0
    max_own_drift = float(np.max(np.abs(own_drift))) if own_drift.size else 0.0
    rms_own_drift = float(np.sqrt(np.mean(own_drift * own_drift))) if own_drift.size else 0.0

    occ_0 = np.sort(np.linalg.eigvalsh(res_0.dm1_act))[::-1] if res_0.dm1_act.size else np.zeros(0)
    occ_f = np.sort(np.linalg.eigvalsh(res_fin.dm1_act))[::-1] if res_fin.dm1_act.size else np.zeros(0)
    max_occ_drift = float(np.max(np.abs(occ_f - occ_0))) if occ_0.size else 0.0

    ot0 = res_0.e_ot_by_atom
    otf = res_fin.e_ot_by_atom
    if ot0 is not None and otf is not None and ot0.size > 0 and otf.size == ot0.size:
        k_top = min(3, int(ot0.size))
        top_0 = {int(i) for i in np.argsort(-np.abs(ot0))[:k_top]}
        top_f = {int(i) for i in np.argsort(-np.abs(otf))[:k_top]}
        union_top = top_0 | top_f
        top3_jaccard = float(len(top_0 & top_f) / len(union_top)) if union_top else 1.0
    else:
        top3_jaccard = 1.0

    cas_eng = _get_cas_engine(int(res_fin.Ca.shape[1]), tuple(model.nelec_act))
    Ca_0 = res_0.Ca if res_0.Ca is not None else np.zeros((model.ints.nao, 0), dtype=np.float64)
    Ca_f = res_fin.Ca if res_fin.Ca is not None else np.zeros((model.ints.nao, 0), dtype=np.float64)
    spins_0 = _compute_active_atom_spins(model.ints, cas_eng, Ca_0, res_0.civec)
    spins_f = _compute_active_atom_spins(model.ints, cas_eng, Ca_f, res_fin.civec)

    slab_flag = bool(is_slab or slab_ctx is not None)
    charges = getattr(model.ints, "charges", None)
    ni_indices: List[int] = []
    if charges is not None:
        for ia, ch in enumerate(charges):
            zc = int(round(float(ch)))
            if zc == 28 or (slab_flag and zc == 10):
                ni_indices.append(ia)
    ni_spins_0 = [spins_0[i] for i in ni_indices] if ni_indices else None
    ni_spins_f = [spins_f[i] for i in ni_indices] if ni_indices else None

    drift_metrics: Dict[str, Any] = {
        "max_orb_rotation_rad": float(tr_res.max_orb_rotation_rad),
        "rms_orb_rotation_rad": float(tr_res.rms_orb_rotation_rad),
        "max_pop_drift_e": float(tr_res.max_pop_drift_e),
        "mask_leakage": float(tr_res.mask_leakage),
        "max_own_atom_drift": max_own_drift,
        "rms_own_atom_drift": rms_own_drift,
        "max_nat_occ_drift": max_occ_drift,
        "min_ci_overlap_seen": float(tr_res.min_ci_overlap_seen),
        "top3_atom_ot_jaccard": float(top3_jaccard),
        "active_atom_spins_before": spins_0,
        "active_atom_spins_after": spins_f,
    }
    if ni_spins_0 is not None and ni_spins_f is not None:
        drift_metrics["active_ni_spins_before"] = ni_spins_0
        drift_metrics["active_ni_spins_after"] = ni_spins_f

    safeguards = dict(tr_cfg.to_dict())
    safeguards["zeta_floor"] = float(zeta_floor)
    safeguards["rho_floor"] = float(rho_floor)
    safeguards["r2_cutoff_exp"] = float(r2_cutoff_exp) if r2_cutoff_exp is not None else None
    safeguards["grid_level"] = int(mol_grid.grid_level)
    safeguards["grid_prune"] = str(mol_grid.grid_prune)
    safeguards["radii_adjust"] = str(mol_grid.radii_adjust)
    safeguards["z_tol"] = float(z_tol)
    safeguards["ci_tol"] = float(ci_tol)
    safeguards["low_tol"] = float(low_tol) if low_tol is not None else None
    safeguards["diag_hess_mode"] = str(diag_hess_mode)
    safeguards["cache_ao_grid"] = bool(cache_ao_grid)
    safeguards["ao_cache_used"] = bool(ao_cache is not None)
    safeguards["ao_cache_memory_mb"] = float(ao_cache.memory_mb) if ao_cache is not None else 0.0
    safeguards["skip_trial_grid_on_guard"] = bool(skip_trial_grid_on_guard)
    safeguards["trial_need_low_space"] = bool(trial_need_low_space)
    safeguards["fci_n_threads"] = int(n_thr)
    safeguards["adaptive_ci_tol"] = bool(adaptive_ci_tol)
    safeguards["n_ritz_recycle"] = int(n_ritz_recycle)

    timing_breakdown_out: Dict[str, Any] = {}
    if record_timing_breakdown:
        timing_breakdown_out = {k: (int(v) if isinstance(v, int) else float(v)) for k, v in timing_acc.items()}
        timing_breakdown_out["ao_cache_build_s"] = float(ao_cache_build_s)
        timing_breakdown_out["ao_cache_memory_mb"] = float(ao_cache.memory_mb) if ao_cache is not None else 0.0
    elif "n_trial_grid_skipped" in timing_acc:
        timing_breakdown_out["n_trial_grid_skipped"] = int(timing_acc["n_trial_grid_skipped"])

    total_wall = float(time.perf_counter() - t0)
    mc_res_fin = MCPDFTResult(
        functional=func,
        energy_ha=float(res_fin.energy_ha),
        e_vnn_ha=float(res_fin.e_vnn_ha),
        e_1e_ha=float(res_fin.e_1e_ha),
        e_coulomb_ha=float(res_fin.e_coulomb_ha),
        e_ot_ha=float(res_fin.e_ot_ha),
        e_ot_x_ha=float(res_fin.e_ot_x_ha),
        e_ot_c_ha=float(res_fin.e_ot_c_ha),
        n_elec_integrated=float(res_fin.n_elec_integrated),
        n_grid_points=int(mol_grid.n_points),
        min_pi_raw=float(res_fin.min_pi_raw),
        n_pi_clamped=int(res_fin.n_pi_clamped),
        wall_time_s=total_wall,
        grid_params={
            "grid_level": int(mol_grid.grid_level),
            "grid_prune": str(mol_grid.grid_prune),
            "radii_adjust": str(mol_grid.radii_adjust),
            "rho_floor": float(rho_floor),
            "r2_cutoff_exp": float(r2_cutoff_exp) if r2_cutoff_exp is not None else None,
        },
        slab_mode=("s1" if slab_ctx is not None else "molecule"),
    )

    delta_oo_ha = float(res_fin.energy_ha - res_0.energy_ha)
    delta_vb_ha = float(res_fin.e_cas_ha - res_0.e_cas_ha)
    Ci_opt = res_fin.Ci if res_fin.Ci is not None else np.zeros((model.ints.nao, 0), dtype=np.float64)
    Ca_opt = res_fin.Ca if res_fin.Ca is not None else np.zeros((model.ints.nao, 0), dtype=np.float64)

    return OOMCPDFTResult(
        mc_pdft_result=mc_res_fin,
        functional=func,
        converged=bool(tr_res.converged),
        stop_reason=str(tr_res.stop_reason),
        n_iter=int(tr_res.n_iter),
        n_evals=int(tr_res.n_evals),
        e_vb_0_ha=float(res_0.e_cas_ha),
        e_vb_final_ha=float(res_fin.e_cas_ha),
        e_pdft_0_ha=float(res_0.energy_ha),
        e_pdft_final_ha=float(res_fin.energy_ha),
        delta_e_oo_ha=delta_oo_ha,
        delta_e_oo_mha=float(delta_oo_ha * HA_TO_MHA),
        delta_e_vb_relax_ha=delta_vb_ha,
        delta_e_vb_relax_mha=float(delta_vb_ha * HA_TO_MHA),
        grad_0_norm_l2=float(tr_res.grad_0_norm_l2),
        grad_final_norm_l2=final_grad_l2,
        grad_final_norm_inf=final_grad_inf,
        z_vector_residual_final=float(res_fin.z_vector_residual),
        drift_metrics=drift_metrics,
        safeguards=safeguards,
        history=list(tr_res.history),
        x_opt=tr_res.x_opt.copy(),
        Ci_opt=Ci_opt.copy(),
        Ca_opt=Ca_opt.copy(),
        dm1_act=res_fin.dm1_act.copy(),
        dm2_act=res_fin.dm2_act.copy(),
        wall_time_s=total_wall,
        stop_category=str(tr_res.stop_category),
        iter0_wall_time_s=float(tr_res.iter0_wall_time_s),
        final_rejected_iter_wall_time_s=float(tr_res.final_rejected_iter_wall_time_s),
        timing_breakdown=timing_breakdown_out,
        e_ot_by_atom=([float(v) for v in otf] if otf is not None else None),
        civec_opt=(res_fin.civec.copy() if res_fin.civec is not None else None),
    )


# ---------------------------------------------------------------------------
# 9. Multi-State CMS-PDFT (Compressed Multi-State PDFT, Bao et al. 2020)
# ---------------------------------------------------------------------------

_HA_TO_EV_CMS = 27.211386245988


@dataclass
class CMSPDFTResult:
    """Result container for Compressed Multi-State PDFT (CMS-PDFT) atop SA-CASSCF."""

    method: str
    functional: str
    n_roots: int
    weights: List[float]
    sa_energy_ha: float
    root_energies_ha: List[float]
    excitation_energies_ha: List[float]
    excitation_energies_ev: List[float]
    cas_root_energies_ha: List[float]
    heff_cas_ha: List[List[float]]
    heff_pdft_ha: List[List[float]]
    diabat_rotation: List[List[float]]
    si_pdft: List[List[float]]
    q_aa_ha: float
    diabatize_converged: bool
    diabatize_grad_norm: float
    diabatize_iters: int
    intermediate_states: List[MCPDFTResult]
    roots: List[Dict[str, Any]]
    wall_time_s: float
    slab_mode: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize CMS-PDFT results to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "functional": self.functional,
            "n_roots": int(self.n_roots),
            "weights": [float(w) for w in self.weights],
            "sa_energy_ha": float(self.sa_energy_ha),
            "energy_ha": float(self.root_energies_ha[0]),
            "root_energies_ha": [float(e) for e in self.root_energies_ha],
            "excitation_energies_ha": [float(e) for e in self.excitation_energies_ha],
            "excitation_energies_ev": [float(e) for e in self.excitation_energies_ev],
            "cas_root_energies_ha": [float(e) for e in self.cas_root_energies_ha],
            "heff_cas_ha": [[float(v) for v in row] for row in self.heff_cas_ha],
            "heff_pdft_ha": [[float(v) for v in row] for row in self.heff_pdft_ha],
            "diabat_rotation": [[float(v) for v in row] for row in self.diabat_rotation],
            "si_pdft": [[float(v) for v in row] for row in self.si_pdft],
            "q_aa_ha": float(self.q_aa_ha),
            "diabatize_converged": bool(self.diabatize_converged),
            "diabatize_grad_norm": float(self.diabatize_grad_norm),
            "diabatize_iters": int(self.diabatize_iters),
            "intermediate_states": [r.to_dict() for r in self.intermediate_states],
            "roots": [dict(r) for r in self.roots],
            "wall_time_s": float(self.wall_time_s),
            "slab_mode": self.slab_mode,
            "extra": dict(self.extra),
        }


def _transform_coulomb_tensor(w_ijkl: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Transform ``w_{IJKL}`` to intermediate basis ``|phi_I> = sum_r u[r, I] |r>``."""
    w = np.tensordot(u, w_ijkl, axes=(0, 0))
    w = np.tensordot(u, w, axes=(0, 1)).transpose(1, 0, 2, 3)
    w = np.tensordot(u, w, axes=(0, 2)).transpose(1, 2, 0, 3)
    w = np.tensordot(u, w, axes=(0, 3)).transpose(1, 2, 3, 0)
    return w


def _cms_qaa_and_grad(w_u: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return CMS objective ``Q_aa = 0.5 * sum_I w_{IIII}`` and lower-tri gradient ``2*(w_{JIII} - w_{IJJJ})``."""
    n = int(w_u.shape[0])
    q_aa = 0.5 * float(sum(w_u[i, i, i, i] for i in range(n)))
    if n <= 1:
        return q_aa, np.zeros(0, dtype=np.float64)
    rows, cols = np.tril_indices(n, k=-1)
    grad = np.array(
        [2.0 * (w_u[r, c, c, c] - w_u[c, r, r, r]) for r, c in zip(rows, cols)],
        dtype=np.float64,
    )
    return q_aa, grad


def _cms_jacobi_from_seed(
    w0: np.ndarray,
    u_init: np.ndarray,
    *,
    max_sweeps: int,
    conv_tol: float,
) -> Tuple[np.ndarray, float, float, bool, int]:
    n = int(w0.shape[0])
    u = np.array(u_init, dtype=np.float64, copy=True)
    w_cur = _transform_coulomb_tensor(w0, u)
    q_cur, grad = _cms_qaa_and_grad(w_cur)
    gnorm = float(np.max(np.abs(grad))) if grad.size else 0.0
    if gnorm <= conv_tol and n == 2:
        # Still check 2nd-order concavity at stationary point (B < 0 is a minimum!)
        b_val = 0.125 * (w_cur[0, 0, 0, 0] + w_cur[1, 1, 1, 1] - 2.0 * w_cur[0, 0, 1, 1] - 4.0 * w_cur[0, 1, 0, 1])
        c_val = 0.5 * (w_cur[0, 0, 0, 1] - w_cur[1, 1, 1, 0])
        if b_val >= 0.0 or math.hypot(b_val, c_val) <= 1.0e-14:
            return u, q_cur, gnorm, True, 0

    converged = False
    sweep = 0
    for sweep in range(1, int(max_sweeps) + 1):
        max_theta = 0.0
        for i in range(n - 1):
            for j in range(i + 1, n):
                w_iiii = float(w_cur[i, i, i, i])
                w_jjjj = float(w_cur[j, j, j, j])
                w_iijj = float(w_cur[i, i, j, j])
                w_ijij = float(w_cur[i, j, i, j])
                w_iiij = float(w_cur[i, i, i, j])
                w_jjji = float(w_cur[j, j, j, i])
                b_val = 0.125 * (w_iiii + w_jjjj - 2.0 * w_iijj - 4.0 * w_ijij)
                c_val = 0.5 * (w_iiij - w_jjji)
                amp = math.hypot(b_val, c_val)
                if amp <= 1.0e-14:
                    continue
                theta = 0.25 * math.atan2(c_val, b_val)
                if abs(theta) <= 1.0e-15:
                    continue
                max_theta = max(max_theta, abs(theta))
                c_t = math.cos(theta)
                s_t = math.sin(theta)
                ui = u[:, i].copy()
                uj = u[:, j].copy()
                u[:, i] = c_t * ui + s_t * uj
                u[:, j] = -s_t * ui + c_t * uj
                # Re-transform from w0 every pair or apply incremental 2x2 update
                g2 = np.eye(n, dtype=np.float64)
                g2[i, i] = c_t
                g2[j, j] = c_t
                g2[j, i] = s_t
                g2[i, j] = -s_t
                w_cur = _transform_coulomb_tensor(w_cur, g2)
        # Re-orthonormalize U periodically and refresh w_cur from w0 to prevent drift
        if sweep % 10 == 0 or max_theta < 1.0e-12:
            q_mat, r_mat = np.linalg.qr(u)
            sgn = np.sign(np.diag(r_mat))
            sgn[sgn == 0.0] = 1.0
            u = q_mat * sgn[None, :]
            w_cur = _transform_coulomb_tensor(w0, u)
        q_cur, grad = _cms_qaa_and_grad(w_cur)
        gnorm = float(np.max(np.abs(grad))) if grad.size else 0.0
        if max_theta < 1.0e-12 and gnorm <= conv_tol:
            converged = True
            break
    return u, q_cur, gnorm, converged, sweep


def diabatize_cms_coulomb(
    w_ijkl: np.ndarray,
    *,
    max_sweeps: int = 200,
    conv_tol: float = 1.0e-11,
) -> Tuple[np.ndarray, float, float, bool, int]:
    """Maximize ``Q_aa(U) = 0.5 * sum_I w_{IIII}(U)`` over orthogonal ``U`` (Bao et al. 2020).

    Uses exact closed-form 2-state maximization inside pairwise Jacobi sweeps so symmetric
    minima/saddles are escaped deterministically without line-search instability.
    """
    w0 = np.asarray(w_ijkl, dtype=np.float64)
    n = int(w0.shape[0])
    if n == 1:
        return np.ones((1, 1), dtype=np.float64), 0.5 * float(w0[0, 0, 0, 0]), 0.0, True, 0

    # Symmetrize w0 to machine precision
    w0 = 0.5 * (w0 + w0.transpose(1, 0, 2, 3))
    w0 = 0.5 * (w0 + w0.transpose(0, 1, 3, 2))
    w0 = 0.5 * (w0 + w0.transpose(2, 3, 0, 1))

    if n == 2:
        u_best, q_best, g_best, conv_best, it_best = _cms_jacobi_from_seed(
            w0, np.eye(2, dtype=np.float64), max_sweeps=max(10, int(max_sweeps)), conv_tol=conv_tol
        )
        return u_best, q_best, g_best, conv_best, it_best

    seeds: List[np.ndarray] = [np.eye(n, dtype=np.float64)]
    # Deterministic orthogonal seed (Householder reflection about [1,1,...,1]) to escape symmetric saddles
    v_h = np.ones(n, dtype=np.float64) / math.sqrt(float(n))
    seeds.append(np.eye(n, dtype=np.float64) - 2.0 * np.outer(v_h, v_h))
    # Pairwise pi/4 rotation seed (deterministic DCT-like orthogonal matrix)
    k_idx = np.arange(n, dtype=np.float64)
    dct_seed = np.cos(math.pi * (k_idx[:, None] + 0.5) * k_idx[None, :] / float(n))
    dct_seed[0, :] *= 1.0 / math.sqrt(float(n))
    if n > 1:
        dct_seed[1:, :] *= math.sqrt(2.0 / float(n))
    seeds.append(dct_seed.T)

    best: Optional[Tuple[np.ndarray, float, float, bool, int]] = None
    for s_mat in seeds:
        cand = _cms_jacobi_from_seed(w0, s_mat, max_sweeps=max_sweeps, conv_tol=conv_tol)
        if best is None or cand[1] > best[1] + 1.0e-12 or (
            abs(cand[1] - best[1]) <= 1.0e-12 and cand[2] < best[2]
        ):
            best = cand
    assert best is not None
    return best


def _build_cms_model_space(
    ints: Any,
    Ci: np.ndarray,
    Ca: np.ndarray,
    nelec_act: Tuple[int, int],
    civecs: Sequence[np.ndarray],
    *,
    fci_n_threads: int = 1,
    need_spin_rdms: bool = False,
    max_sweeps: int = 200,
    conv_tol: float = 1.0e-11,
) -> Dict[str, Any]:
    """Build CMS intermediate states, exact ``H_cas`` matrix, and per-intermediate RDMs (zero PySCF)."""
    nroots = int(len(civecs))
    if nroots < 1:
        raise ValueError("CMS-PDFT requires at least 1 CI vector.")
    n = int(ints.nao)
    nact = int(Ca.shape[1])
    eng = _get_cas_engine(nact, nelec_act)
    n_dets = int(eng.n_dets)
    if nroots > n_dets:
        raise ValueError(f"Requested {nroots} CMS-PDFT roots exceeds CAS determinant count ({n_dets}).")

    # Flatten and verify/orthonormalize CI model-space vectors
    C_mat = np.column_stack([np.asarray(c, dtype=np.float64).ravel() for c in civecs])
    if C_mat.shape != (n_dets, nroots):
        raise ValueError(f"Expected CI vectors of size {n_dets}, got shape {C_mat.shape}.")
    gram = C_mat.T @ C_mat
    if float(np.max(np.abs(gram - np.eye(nroots, dtype=np.float64)))) > 1.0e-8:
        q_c, r_c = np.linalg.qr(C_mat)
        sgn = np.sign(np.diag(r_c))
        sgn[sgn == 0.0] = 1.0
        C_mat = q_c * sgn[None, :]
    c_list = [C_mat[:, r].copy() for r in range(nroots)]

    # Inactive density and Coulomb/exchange matrices
    D_inact = 2.0 * (Ci @ Ci.T) if Ci.shape[1] > 0 else np.zeros((n, n), dtype=np.float64)
    J_inact, K_inact = _jk_from_ints(ints, D_inact)
    h_alpha = getattr(ints, "h_alpha", None)
    h_beta = getattr(ints, "h_beta", None)
    is_spin_split = (h_alpha is not None and h_beta is not None)
    if is_spin_split:
        h_avg = 0.5 * (np.asarray(h_alpha, dtype=np.float64) + np.asarray(h_beta, dtype=np.float64))
        h_diff = 0.5 * (np.asarray(h_alpha, dtype=np.float64) - np.asarray(h_beta, dtype=np.float64))
    else:
        h_avg = np.asarray(ints.h, dtype=np.float64)
        h_diff = None

    ecore = float(ints.vnn)
    if Ci.shape[1] > 0:
        ecore += float(np.sum(h_avg * D_inact)) + 0.5 * float(np.sum(D_inact * (J_inact - 0.5 * K_inact)))

    h1_act_avg = (Ca.T @ (h_avg + J_inact - 0.5 * K_inact) @ Ca) if nact > 0 else np.zeros((0, 0), dtype=np.float64)
    h1_act_diff = (Ca.T @ h_diff @ Ca) if (is_spin_split and h_diff is not None and nact > 0) else None
    _, eri_act = _active_eri_and_t3_from_ints(ints, Ca, need_t3=False)

    # Precompute D_list = [E_sym |c_r>] once for transition 1-RDMs, Coulomb tensor, and intermediate RDMs
    if n_dets > 1 and nact > 0:
        D_list = [eng._apply_esym_all(c_list[r], n_threads=fci_n_threads) for r in range(nroots)]
        tdm1 = np.empty((nroots, nroots, nact, nact), dtype=np.float64)
        for i in range(nroots):
            for j in range(i, nroots):
                d_ij = eng.make_transition_rdm1_sym(c_list[i], c_list[j], D_bra=D_list[i], D_ket=D_list[j])
                tdm1[i, j] = d_ij
                if j != i:
                    tdm1[j, i] = d_ij
        tdm_flat = tdm1.reshape(nroots * nroots, nact * nact)
        eri_flat = np.asarray(eri_act, dtype=np.float64).reshape(nact * nact, nact * nact)
        w_ijkl = ((tdm_flat @ eri_flat) @ tdm_flat.T).reshape(nroots, nroots, nroots, nroots)
    else:
        D_list = None
        if nact > 0:
            dm1_1, _ = eng.make_rdm12(c_list[0])
            w_ijkl = np.array([[[[float(np.einsum("pq,pqrs,rs->", dm1_1, eri_act, dm1_1))]]]], dtype=np.float64)
        else:
            w_ijkl = np.zeros((nroots, nroots, nroots, nroots), dtype=np.float64)

    # CMS diabatization maximizing Q_aa = 0.5 * sum_I w_{IIII}
    u_diab, q_aa_ha, diab_grad, diab_conv, diab_iters = diabatize_cms_coulomb(
        w_ijkl, max_sweeps=max_sweeps, conv_tol=conv_tol
    )

    # Intermediate CI vectors |phi_I> = sum_r U[r, I] |c_r>
    phi_mat = C_mat @ u_diab
    phi_list = [phi_mat[:, i].copy() for i in range(nroots)]

    # Exact CAS Hamiltonian matrix in intermediate basis: H_cas[I, J] = <phi_I | H | phi_J>
    H_cas = np.zeros((nroots, nroots), dtype=np.float64)
    if n_dets == 1 or nact == 0:
        if nact > 0:
            dm1_1, dm2_1 = eng.make_rdm12(phi_list[0])
            e_act_1 = float(np.sum(h1_act_avg * dm1_1)) + 0.5 * float(np.sum(eri_act * dm2_1))
            if h1_act_diff is not None:
                e_act_1 += float(np.sum(h1_act_diff * eng.make_rdm1_spin_diff(phi_list[0])))
        else:
            e_act_1 = 0.0
        H_cas[0, 0] = ecore + e_act_1
    else:
        h_eff_sym, eri_packed, _ = eng._pack_h_and_eri(h1_act_avg, eri_act)
        use_sym_f = _FCI_KERNEL is not None and hasattr(_FCI_KERNEL, "fci_apply_h_act_sym") and n_dets >= 2048
        h_phi = []
        for j in range(nroots):
            if use_sym_f:
                hv = eng._sigma_fortran_sym(
                    phi_list[j], eng._last_h_eff_sym_ge, eng._last_eri_sym_ge, n_threads=fci_n_threads
                )
            else:
                hv = eng._sigma(phi_list[j], h_eff_sym, eri_packed)
            h_phi.append(hv)
        for i in range(nroots):
            for j in range(i, nroots):
                val = float(np.dot(phi_list[i], h_phi[j]))
                if h1_act_diff is not None:
                    val += float(np.sum(h1_act_diff * eng.make_transition_rdm1_spin_diff_sym(phi_list[i], phi_list[j])))
                if i == j:
                    val += ecore
                H_cas[i, j] = val
                H_cas[j, i] = val
        H_cas = 0.5 * (H_cas + H_cas.T)

    # Canonicalize intermediate ordering by ascending H_cas[I, I] and deterministic column signs
    order = np.argsort(np.diag(H_cas), kind="mergesort")
    u_diab = u_diab[:, order].copy()
    phi_list = [phi_list[int(i)] for i in order]
    H_cas = H_cas[np.ix_(order, order)].copy()
    for i in range(nroots):
        lead = int(np.argmax(np.abs(u_diab[:, i])))
        if u_diab[lead, i] < 0.0:
            u_diab[:, i] *= -1.0
            phi_list[i] *= -1.0
            H_cas[i, :] *= -1.0
            H_cas[:, i] *= -1.0
    # Restore diagonal positive unchanged (already invariant under double flip)

    # Per-intermediate active RDMs (reusing D_list by linearity!)
    inter_dm1: List[np.ndarray] = []
    inter_dm2: List[np.ndarray] = []
    inter_dm1a: List[np.ndarray] = []
    inter_dm1b: List[np.ndarray] = []
    for i in range(nroots):
        if n_dets > 1 and nact > 0 and D_list is not None:
            D_phi_i = np.zeros_like(D_list[0])
            for r in range(nroots):
                D_phi_i += u_diab[r, i] * D_list[r]
            M2_i = D_phi_i @ D_phi_i.T
            dm1_i, dm2_i = eng._rdm12_from_D_and_M2(phi_list[i], D_phi_i, phi_list[i], M2_i, self_mode=True)
        else:
            dm1_i, dm2_i = eng.make_rdm12(phi_list[i])
        inter_dm1.append(dm1_i)
        inter_dm2.append(dm2_i)
        if need_spin_rdms:
            dm1s_i = eng.make_rdm1_spin_diff(phi_list[i])
            inter_dm1a.append(0.5 * (dm1_i + dm1s_i))
            inter_dm1b.append(0.5 * (dm1_i - dm1s_i))

    # CAS adiabatic root energies (eigenvalues of H_cas == invariant under U)
    cas_evals, _ = np.linalg.eigh(H_cas)

    return {
        "u_diab": u_diab,
        "phi_list": phi_list,
        "H_cas": H_cas,
        "cas_root_energies_ha": [float(e) for e in cas_evals],
        "q_aa_ha": float(q_aa_ha),
        "diabatize_converged": bool(diab_conv),
        "diabatize_grad_norm": float(diab_grad),
        "diabatize_iters": int(diab_iters),
        "inter_dm1": inter_dm1,
        "inter_dm2": inter_dm2,
        "inter_dm1a": inter_dm1a,
        "inter_dm1b": inter_dm1b,
    }


def _finalize_cms_pdft_result(
    ms: Dict[str, Any],
    inter_results: List[MCPDFTResult],
    weights: Sequence[float],
    functional: str,
    *,
    slab_mode: Optional[str],
    t0: float,
) -> CMSPDFTResult:
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    w_arr = w_arr / float(np.sum(w_arr))
    nroots = int(len(inter_results))
    H_cas = np.asarray(ms["H_cas"], dtype=np.float64)
    H_eff = H_cas.copy()
    for i in range(nroots):
        H_eff[i, i] = float(inter_results[i].energy_ha)
    H_eff = 0.5 * (H_eff + H_eff.T)

    e_cms, si_pdft = np.linalg.eigh(H_eff)
    for k in range(nroots):
        lead = int(np.argmax(np.abs(si_pdft[:, k])))
        if si_pdft[lead, k] < 0.0:
            si_pdft[:, k] *= -1.0

    e0 = float(e_cms[0])
    exc_ha = [float(e - e0) for e in e_cms]
    exc_ev = [float((e - e0) * _HA_TO_EV_CMS) for e in e_cms]
    roots_meta: List[Dict[str, Any]] = []
    for k in range(nroots):
        roots_meta.append({
            "root_index": int(k),
            "weight": float(w_arr[k]),
            "energy_ha": float(e_cms[k]),
            "excitation_ha": exc_ha[k],
            "excitation_ev": exc_ev[k],
            "intermediate_weights": [float(si_pdft[i, k] ** 2) for i in range(nroots)],
        })

    return CMSPDFTResult(
        method="cms",
        functional=functional.lower(),
        n_roots=nroots,
        weights=[float(w) for w in w_arr],
        sa_energy_ha=float(np.dot(w_arr, e_cms)),
        root_energies_ha=[float(e) for e in e_cms],
        excitation_energies_ha=exc_ha,
        excitation_energies_ev=exc_ev,
        cas_root_energies_ha=list(ms["cas_root_energies_ha"]),
        heff_cas_ha=H_cas.tolist(),
        heff_pdft_ha=H_eff.tolist(),
        diabat_rotation=np.asarray(ms["u_diab"], dtype=np.float64).tolist(),
        si_pdft=np.asarray(si_pdft, dtype=np.float64).tolist(),
        q_aa_ha=float(ms["q_aa_ha"]),
        diabatize_converged=bool(ms["diabatize_converged"]),
        diabatize_grad_norm=float(ms["diabatize_grad_norm"]),
        diabatize_iters=int(ms["diabatize_iters"]),
        intermediate_states=inter_results,
        roots=roots_meta,
        wall_time_s=float(time.perf_counter() - t0),
        slab_mode=slab_mode,
    )


def evaluate_cms_pdft(
    ints: Any,
    atom_z: Sequence[int],
    atom_xyz: Sequence[Sequence[float]],
    Ci: np.ndarray,
    Ca: np.ndarray,
    nelec_act: Tuple[int, int],
    civecs: Sequence[np.ndarray],
    *,
    weights: Optional[Sequence[float]] = None,
    functional: str = "tpbe",
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    batch_size: int = 2048,
    fci_n_threads: int = 1,
    diabatize_max_sweeps: int = 200,
    diabatize_conv_tol: float = 1.0e-11,
) -> CMSPDFTResult:
    """Evaluate all-electron Compressed Multi-State PDFT (CMS-PDFT) atop SA-CASSCF (zero PySCF)."""
    t0 = time.perf_counter()
    nroots = int(len(civecs))
    w_use = [1.0 / float(nroots)] * nroots if weights is None else [float(w) for w in weights]
    if len(w_use) != nroots:
        raise ValueError(f"weights length ({len(w_use)}) must match civecs length ({nroots}).")

    ms = _build_cms_model_space(
        ints, Ci, Ca, nelec_act, civecs,
        fci_n_threads=fci_n_threads,
        need_spin_rdms=False,
        max_sweeps=diabatize_max_sweeps,
        conv_tol=diabatize_conv_tol,
    )
    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ints.basis, n_prim=n_prim)
    mol_grid = (
        grid
        if grid is not None
        else build_molecular_grid(
            atom_z, atom_xyz, grid_level=grid_level, grid_prune=grid_prune, radii_adjust=radii_adjust
        )
    )
    inter_results: List[MCPDFTResult] = []
    for i in range(nroots):
        inter_results.append(
            evaluate_mc_pdft(
                ints, atom_z, atom_xyz, Ci, Ca,
                ms["inter_dm1"][i], ms["inter_dm2"][i],
                functional=functional,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
                rho_floor=rho_floor,
                n_prim=n_prim,
                evaluator=ao_eval,
                grid=mol_grid,
                batch_size=batch_size,
            )
        )
    return _finalize_cms_pdft_result(ms, inter_results, w_use, functional, slab_mode=None, t0=t0)


def evaluate_cms_pdft_embedded(
    ab_ints: Any,
    embedded_ints: Any,
    C_env_orth: np.ndarray,
    L_backproj: np.ndarray,
    all_atom_z: Sequence[int],
    all_atom_xyz: Sequence[Sequence[float]],
    Ci_act: np.ndarray,
    Ca_act: np.ndarray,
    nelec_act: Tuple[int, int],
    civecs: Sequence[np.ndarray],
    *,
    coulomb_eval_fn: Any,
    weights: Optional[Sequence[float]] = None,
    k_env_act_ao: Optional[np.ndarray] = None,
    e_env_hf_ha: Optional[float] = None,
    functional: str = "tpbe",
    slab_mode: str = "s1",
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
    n_prim: int = 6,
    evaluator: Optional[AOBasisEvaluator] = None,
    grid: Optional[MolecularGrid] = None,
    batch_size: int = 2048,
    env_spin_channels: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    fci_n_threads: int = 1,
    diabatize_max_sweeps: int = 200,
    diabatize_conv_tol: float = 1.0e-11,
) -> CMSPDFTResult:
    """Evaluate embedded-slab CMS-PDFT under Option S1 or Option S2 (zero PySCF)."""
    t0 = time.perf_counter()
    mode = slab_mode.lower()
    if mode not in VALID_SLAB_MODES:
        raise ValueError(f"slab_mode must be in {VALID_SLAB_MODES}, got {slab_mode!r}")
    nroots = int(len(civecs))
    w_use = [1.0 / float(nroots)] * nroots if weights is None else [float(w) for w in weights]
    if len(w_use) != nroots:
        raise ValueError(f"weights length ({len(w_use)}) must match civecs length ({nroots}).")

    ms = _build_cms_model_space(
        embedded_ints, Ci_act, Ca_act, nelec_act, civecs,
        fci_n_threads=fci_n_threads,
        need_spin_rdms=(env_spin_channels is not None),
        max_sweeps=diabatize_max_sweeps,
        conv_tol=diabatize_conv_tol,
    )
    ao_eval = evaluator if evaluator is not None else STO6GAOEvaluator(ab_ints.basis, n_prim=n_prim)
    mol_grid = (
        grid
        if grid is not None
        else build_molecular_grid(
            all_atom_z, all_atom_xyz, grid_level=grid_level, grid_prune=grid_prune, radii_adjust=radii_adjust
        )
    )
    inter_results: List[MCPDFTResult] = []
    for i in range(nroots):
        inter_results.append(
            evaluate_mc_pdft_embedded(
                ab_ints, embedded_ints, C_env_orth, L_backproj,
                all_atom_z, all_atom_xyz, Ci_act, Ca_act,
                ms["inter_dm1"][i], ms["inter_dm2"][i],
                coulomb_eval_fn=coulomb_eval_fn,
                k_env_act_ao=k_env_act_ao,
                e_env_hf_ha=e_env_hf_ha,
                functional=functional,
                slab_mode=mode,
                grid_level=grid_level,
                grid_prune=grid_prune,
                radii_adjust=radii_adjust,
                rho_floor=rho_floor,
                n_prim=n_prim,
                evaluator=ao_eval,
                grid=mol_grid,
                batch_size=batch_size,
                env_spin_channels=env_spin_channels,
                dm1a_act=(ms["inter_dm1a"][i] if env_spin_channels is not None else None),
                dm1b_act=(ms["inter_dm1b"][i] if env_spin_channels is not None else None),
            )
        )
    return _finalize_cms_pdft_result(ms, inter_results, w_use, functional, slab_mode=mode, t0=t0)
