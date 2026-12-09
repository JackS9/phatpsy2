"""Multi-Configuration Pair-Density Functional Theory (MC-PDFT) on localized VB wavefunctions.

Implements Stage 2b of the dynamic-correlation build plan
(``docs/development/dynamic-correlation-build-plan.md``) per the Stage 2a design note
(``docs/development/mc-pdft-design-note.md``) and Jack's Dec 8, 2026 rulings:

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
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from scipy.integrate import lebedev_rule
from scipy.special import gamma as sp_gamma

from phatpsy.multicenter_integrals import stewart_sto_expansion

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
        all_coords.append(pts_ia[keep])
        all_weights.append(wts_ia[keep])

    return MolecularGrid(
        coords=np.vstack(all_coords),
        weights=np.concatenate(all_weights),
        grid_level=int(grid_level),
        grid_prune=prune_norm,
        radii_adjust=rad_norm,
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
                        "c_eff": c_eff,
                        "aos": [],
                    }
                )
            self._shells[shell_map[sh_key]]["aos"].append((ao_idx, int(f.m)))

    @property
    def nao(self) -> int:
        return self._nao

    def eval_ao_and_grad(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate STO-KG AO values ``(N_g, nao)`` and gradients ``(3, N_g, nao)``."""
        pts = np.asarray(coords, dtype=np.float64)
        n_g = pts.shape[0]
        ao_val = np.empty((n_g, self._nao), dtype=np.float64)
        ao_grad = np.empty((3, n_g, self._nao), dtype=np.float64)

        for sh in self._shells:
            center = sh["center"]
            l_val = sh["l"]
            exps = sh["exps"]
            c_eff = sh["c_eff"]

            d = pts - center[None, :]  # (N_g, 3)
            dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
            r2 = dx * dx + dy * dy + dz * dz  # (N_g,)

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
) -> Dict[str, np.ndarray]:
    """Evaluate rho, grad_rho, Pi, and optional grad_Pi on a batch of 3D grid points."""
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
        rho_a = np.zeros(n_b, dtype=np.float64)
        grho_a = np.zeros((3, n_b), dtype=np.float64)
        pi_act = np.zeros(n_b, dtype=np.float64)
        gpi_act = np.zeros((3, n_b), dtype=np.float64) if need_grad_pi else None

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
            evaluator, c_b, Ci, Ca, dm1_act, dm2_act, need_grad_pi=need_gpi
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
    Jm, _ = ints.jk_matrices()
    J_mat = (Jm @ D_tot.ravel()).reshape(n, n)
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
) -> MCPDFTResult:
    """Evaluate embedded-slab MC-PDFT under Option S1 or Option S2 (Ruling 2).

    - ``slab_mode="s1"`` (Full-cluster bare-nucleus MC-PDFT): reconstructs
      ``D_tot = 2 C_env C_env^T + D_act^full`` on ``ab_ints`` bare-nucleus ``h`` and
      evaluates ``E = V_nn_full + Tr(h_full D_tot) + J[D_tot] + E_ot[rho_tot, Pi_tot]``.
    - ``slab_mode="s2"`` (Frozen-density ``Delta E_ot`` embedding): retains ``E_env^HF``,
      subtracts active-env HF exchange ``-Tr(D_act K_env)`` from the embedded core, and adds
      ``Delta E_ot = E_ot[rho_tot, Pi_tot] - E_ot[rho_env, Pi_env]``.
    """
    mode = slab_mode.lower()
    if mode not in VALID_SLAB_MODES:
        raise ValueError(f"slab_mode must be in {VALID_SLAB_MODES}, got {slab_mode!r}")

    t0 = time.perf_counter()
    # Lift active orbitals to the full cluster AO space via back-projection L_backproj
    Ci_full_act = L_backproj @ Ci_act if Ci_act.shape[1] > 0 else np.zeros((ab_ints.nao, 0), dtype=np.float64)
    Ca_full = L_backproj @ Ca_act if Ca_act.shape[1] > 0 else np.zeros((ab_ints.nao, 0), dtype=np.float64)
    Ci_tot = np.hstack([C_env_orth, Ci_full_act]) if Ci_full_act.shape[1] > 0 else C_env_orth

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
    )

    D_env = 2.0 * (C_env_orth @ C_env_orth.T)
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
            C_env_orth,
            np.zeros((ab_ints.nao, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((0, 0, 0, 0), dtype=np.float64),
            functional=functional,
            rho_floor=rho_floor,
            batch_size=batch_size,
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
        Jm_emb, _ = embedded_ints.jk_matrices()
        J_act_emb = (Jm_emb @ D_act_emb.ravel()).reshape(n_act_ao, n_act_ao)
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
