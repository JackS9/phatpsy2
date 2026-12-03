"""
PHATPSY 2.0: Internal-Reference Element Screening Exponent Fitter (Stage 3.2).

Derives compact per-element (Z = 1..36, including Ni) screening exponent sets
{zeta_k^Z}_{k=1}^K (K = 5..6) strictly by minimizing the weighted two-center
electrostatic integral residual against Stage 2B's exact analytical L=0 Poisson
potential (``exact_l0_poisson_expansion`` / ``compute_genvab``), subject to exact
simplex NNLS constraints (w_k >= 0, sum_k w_k = 1, exact nuclear cusp and Poisson
charge conservation).

Zero experimental constants appear anywhere in this module. The resulting table is
exposed strictly as an opt-in ``potential_exponents`` preset (``potential_exponent_scale = 1.0``)
and never alters any default of the legacy ``phatpsy_scf`` engine (Plan §5 Decision 1).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize, nnls

from phatpsy.embedding import one_center_ao_matrices
from phatpsy.exact_2c_potentials import (
    analytical_l0_electrostatic_matrix,
    analytical_model_potential_matrix,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.two_center_integrals import STO

# Elements Z = 1..36 (H through Kr, including Ni Z=28)
ELEMENTS_Z1_TO_36: Tuple[Tuple[int, str], ...] = (
    (1, "H"), (2, "He"), (3, "Li"), (4, "Be"), (5, "B"), (6, "C"),
    (7, "N"), (8, "O"), (9, "F"), (10, "Ne"), (11, "Na"), (12, "Mg"),
    (13, "Al"), (14, "Si"), (15, "P"), (16, "S"), (17, "Cl"), (18, "Ar"),
    (19, "K"), (20, "Ca"), (21, "Sc"), (22, "Ti"), (23, "V"), (24, "Cr"),
    (25, "Mn"), (26, "Fe"), (27, "Co"), (28, "Ni"), (29, "Cu"), (30, "Zn"),
    (31, "Ga"), (32, "Ge"), (33, "As"), (34, "Se"), (35, "Br"), (36, "Kr"),
)

_SYM_TO_Z: Dict[str, int] = {sym: z for z, sym in ELEMENTS_Z1_TO_36}
_Z_TO_SYM: Dict[int, str] = {z: sym for z, sym in ELEMENTS_Z1_TO_36}

DEFAULT_FIT_R_GRID: Tuple[float, ...] = (
    1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0
)

_PRESET_PATH = Path(__file__).resolve().parent.parent / "data" / "diagnostics" / "internal_screening_exponents.json"


def _aufbau_subshell_occupations(z: int) -> Dict[Tuple[int, int], float]:
    """Return neutral ground-state electron counts per (n, l) subshell for Z = 1..36."""
    # Standard Aufbau order with ground-state d-shell adjustments (Cr 3d5 4s1, Cu 3d10 4s1)
    order: List[Tuple[int, int, int]] = [
        (1, 0, 2), (2, 0, 2), (2, 1, 6), (3, 0, 2), (3, 1, 6),
        (4, 0, 2), (3, 2, 10), (4, 1, 6),
    ]
    occ: Dict[Tuple[int, int], float] = {}
    rem = int(z)
    for n_q, l_q, cap in order:
        if rem <= 0:
            break
        take = min(rem, cap)
        occ[(n_q, l_q)] = float(take)
        rem -= take
    if z == 24:  # Cr: [Ar] 3d5 4s1
        occ[(3, 2)] = 5.0
        occ[(4, 0)] = 1.0
    elif z == 29:  # Cu: [Ar] 3d10 4s1
        occ[(3, 2)] = 10.0
        occ[(4, 0)] = 1.0
    return occ


def solve_atomic_spherical_density(
    element: Union[str, int],
    basis_name: str = "DZ",
    *,
    max_iter: int = 120,
    tol: float = 1.0e-10,
) -> Dict[str, Any]:
    """Solve spherically-averaged neutral atomic RHF/ROHF in the exact one-center STO basis
    for any element Z = 1..36, returning ``basis``, ``z_nuc``, ``S``, ``D_tot``, ``energy``."""
    if isinstance(element, int):
        z = int(element)
        sym = _Z_TO_SYM[z]
    else:
        sym = element.strip().capitalize()
        z = _SYM_TO_Z[sym]

    basis = atom_basis((0.0, 0.0, 0.0), sym, basis_name)
    S, T, V, eri = one_center_ao_matrices(basis, float(z))
    h = T + V
    n = len(basis)
    Jm = eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    sub_occ = _aufbau_subshell_occupations(z)
    # Build per-l orbital index groups
    l_max = max(f.l for f in basis)
    idx_by_lm: Dict[Tuple[int, int], List[int]] = {}
    for i, f in enumerate(basis):
        idx_by_lm.setdefault((f.l, f.m), []).append(i)

    # Number of radial shells per l with non-zero occupation
    occ_by_l: Dict[int, List[float]] = {}
    for l_q in range(l_max + 1):
        # Collect (n, occ_per_m) in increasing n order
        ns_for_l = sorted(n_q for (n_q, l2) in sub_occ if l2 == l_q)
        occ_by_l[l_q] = [sub_occ[(n_q, l_q)] / float(2 * l_q + 1) for n_q in ns_for_l]

    def _build_density(F_mat: np.ndarray) -> np.ndarray:
        D = np.zeros((n, n), dtype=float)
        for l_q, occ_list in occ_by_l.items():
            if not occ_list:
                continue
            # Solve radial block on m = 0 and replicate isotropically across m = -l..+l
            idx0 = idx_by_lm[(l_q, 0)]
            S_l = 0.5 * (S[np.ix_(idx0, idx0)] + S[np.ix_(idx0, idx0)].T)
            F_l = 0.5 * (F_mat[np.ix_(idx0, idx0)] + F_mat[np.ix_(idx0, idx0)].T)
            _, vecs = eigh(F_l, S_l)
            D_rad = np.zeros((len(idx0), len(idx0)), dtype=float)
            for k, occ_m in enumerate(occ_list):
                if k < vecs.shape[1] and occ_m > 0.0:
                    c = vecs[:, k]
                    D_rad += occ_m * np.outer(c, c)
            for m_q in range(-l_q, l_q + 1):
                idx_m = idx_by_lm[(l_q, m_q)]
                D[np.ix_(idx_m, idx_m)] = D_rad
        return D

    D_tot = _build_density(h)
    e_prev = 0.0
    for it in range(max_iter):
        D_half = 0.5 * D_tot
        F = h + (Jm @ D_tot.ravel()).reshape(n, n) - (Km @ D_half.ravel()).reshape(n, n)
        F = 0.5 * (F + F.T)
        e_cur = 0.5 * float(np.sum(D_tot * (h + F)))
        D_new = _build_density(F)
        if it > 2 and abs(e_cur - e_prev) < tol and float(np.max(np.abs(D_new - D_tot))) < 1.0e-8:
            D_tot = D_new
            e_prev = e_cur
            break
        damp = 0.5 if it < 20 else 0.3
        D_tot = (1.0 - damp) * D_new + damp * D_tot
        e_prev = e_cur

    return {
        "element": sym,
        "z_nuc": float(z),
        "basis": basis,
        "S": S,
        "D_tot": D_tot,
        "energy": e_prev,
    }


def _simplex_nnls_weights(A: np.ndarray, b: np.ndarray, w_row: np.ndarray) -> np.ndarray:
    """Solve weighted least-squares ``min ||sqrt(w_row)*(A @ c - b)||^2`` subject to
    ``c >= 0, sum(c) = 1`` via augmented simplex NNLS."""
    sw = np.sqrt(np.maximum(w_row, 1.0e-12))
    Aw = A * sw[:, None]
    bw = b * sw
    lam = 100.0 * max(float(np.linalg.norm(Aw)), 1.0)
    A_aug = np.vstack([Aw, np.full((1, A.shape[1]), lam)])
    b_aug = np.concatenate([bw, [lam]])
    c, _ = nnls(A_aug, b_aug)
    s = float(np.sum(c))
    if s > 1.0e-12:
        c = c / s
    else:
        c = np.full(A.shape[1], 1.0 / A.shape[1], dtype=float)
    return c


def fit_element_screening_exponents(
    element: Union[str, int],
    *,
    n_terms: Optional[int] = None,
    basis_name: str = "DZ",
    r_grid: Sequence[float] = DEFAULT_FIT_R_GRID,
) -> Dict[str, Any]:
    """Fit compact screening exponents ``{zeta_k^Z}`` and exact simplex NNLS weights
    for neutral atom ``element`` strictly against Stage 2B's exact analytical L=0
    two-center electrostatic integral curve (zero experimental constants).

    Uses an exact 1s STO probe density (zeta_probe = 1.0) evaluated via Fortran
    ``compute_genvab`` across ``r_grid``.
    """
    st = solve_atomic_spherical_density(element, basis_name=basis_name)
    sym = st["element"]
    z_nuc = float(st["z_nuc"])
    basis_e = st["basis"]
    D_tot = st["D_tot"]

    if n_terms is None:
        n_terms = 5 if int(round(z_nuc)) <= 18 else 6

    # Probe 1s STO basis at each separation R in r_grid
    probe_zeta = 1.0
    r_arr = np.asarray(r_grid, dtype=float)
    # Weight mid/long-range interaction regime strongly (1/R^2 weighting + floor)
    w_r = 1.0 / (r_arr ** 1.5)
    w_r = w_r / np.sum(w_r)

    # Exact target curve: <1s_probe(R) | V_{es, L=0}^Z | 1s_probe(R)> via Stage 2B compute_genvab
    v_exact = np.empty(len(r_arr), dtype=float)
    for idx_r, R in enumerate(r_arr):
        probe_bas = [STO((0.0, 0.0, float(R)), 1, 0, 0, probe_zeta)]
        v_exact[idx_r] = float(analytical_l0_electrostatic_matrix(probe_bas, basis_e, D_tot, z_nuc)[0, 0])

    # Initial guess from the element's own distinct shell exponents (log-spaced)
    zetas_atom = sorted({float(f.zeta) for f in basis_e})
    z_lo = max(0.3, 0.8 * min(zetas_atom))
    z_hi = min(65.0, 2.2 * max(zetas_atom))
    init_exps = np.geomspace(z_lo, z_hi, n_terms)

    # Pre-build probe bases
    probe_bases = [[STO((0.0, 0.0, float(R)), 1, 0, 0, probe_zeta)] for R in r_arr]

    def _design_and_weights(exps: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        A = np.empty((len(r_arr), len(exps)), dtype=float)
        ones_c = np.ones(len(exps), dtype=float)
        for idx_r, pbas in enumerate(probe_bases):
            # Evaluate each unit-coefficient Yukawa term -z_nuc * exp(-zeta_k r) / r
            for k, zk in enumerate(exps):
                A[idx_r, k] = float(
                    analytical_model_potential_matrix(pbas, (0.0, 0.0, 0.0), [float(zk)], [z_nuc])[0, 0]
                )
        w_opt = _simplex_nnls_weights(A, v_exact, w_r)
        v_fit = A @ w_opt
        return v_fit, w_opt, A

    def _objective(log_exps: np.ndarray) -> float:
        exps = np.sort(np.exp(np.clip(log_exps, math.log(0.25), math.log(80.0))))
        # Enforce minimum separation between adjacent exponents so design matrix stays well-conditioned
        if len(exps) > 1 and np.any(np.diff(exps) < 0.05 * exps[:-1]):
            return 1.0e6
        v_fit, _, _ = _design_and_weights(exps)
        diff = v_fit - v_exact
        return float(np.sum(w_r * (diff ** 2)))

    res = minimize(
        _objective,
        np.log(init_exps),
        method="Nelder-Mead",
        options={"maxiter": 260, "xatol": 1.0e-3, "fatol": 1.0e-12},
    )
    opt_exps = np.sort(np.exp(np.clip(res.x, math.log(0.25), math.log(80.0))))
    v_fit, opt_weights, _ = _design_and_weights(opt_exps)
    abs_err = np.abs(v_fit - v_exact)

    return {
        "element": sym,
        "z_nuc": int(round(z_nuc)),
        "basis": basis_name,
        "n_terms": int(n_terms),
        "potential_exponent_scale": 1.0,
        "potential_exponents": [float(round(x, 6)) for x in opt_exps],
        "simplex_weights": [float(round(x, 8)) for x in opt_weights],
        "max_abs_err_ha": float(np.max(abs_err)),
        "rms_err_ha": float(math.sqrt(float(np.mean(abs_err ** 2)))),
        "max_err_ge3bohr_ha": float(np.max(abs_err[r_arr >= 3.0])),
    }


def load_internal_screening_preset(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load the committed opt-in Z = 1..36 internal screening exponent preset table."""
    target = path if path is not None else _PRESET_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    return dict(data["elements"])


def get_internal_screening_exponents(
    element: Union[str, int],
    *,
    path: Optional[Path] = None,
) -> Tuple[List[float], float]:
    """Return opt-in ``(potential_exponents, potential_exponent_scale=1.0)`` for ``element``
    ready for ``ElementConfig(symbol=..., potential_exponents=exps, potential_exponent_scale=1.0)``."""
    sym = _Z_TO_SYM[int(element)] if isinstance(element, int) else element.strip().capitalize()
    table = load_internal_screening_preset(path=path)
    if sym not in table:
        raise KeyError(f"Element {sym!r} not found in internal screening exponent preset (Z = 1..36).")
    rec = table[sym]
    return list(rec["potential_exponents"]), float(rec["potential_exponent_scale"])
