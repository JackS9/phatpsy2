#!/usr/bin/env python3
"""Reproducible model-potential exponent study (SCF Convergence Plan Stage 4).

Measurement-only study providing complete, version-controlled evidence for
Decision 2 (default model-potential screening exponent set). Does NOT modify
any engine defaults.

Evaluates:
  1. Atomic radial screening fits on isolated H, C, N, O, F (DZ) using
     ``tools/diagnose_screening_fit.py`` across:
       - ``default_tf``: built-in Thomas-Fermi-derived default (TFEXP + 0.150)
       - ``et_beta_1.8``, ``et_beta_2.0``, ``et_beta_2.2``: Z-scaled even-tempered
         sets (K = 5, zeta_k = 0.45 * rscale * beta^k, with rscale = 1.12956 * Z^(1/3))
       - ``free_2exp``, ``free_3exp``: element-specific 2- and 3-exponential
         free-exponent fits to each isolated atom's own Hartree-Fock density
         (strictly internal target; zero experimental calibration)
  2. Exact two-center Coulomb accuracy (``phatpsy/two_center_integrals.py``)
     comparing J_model(R) vs exact J_exact(R) = (rho_A | rho_B) at bonded R_e
     and non-bonded spectator distances R in {4.0, 6.0, 8.0} Bohr across
     H2, HF, H2O (O-H pair), N2, CO, and NO.
  3. Molecular legacy-SCF convergence, cycle counts, -V/T, and non-variational
     gap |E_PHATPSY - E_det| (``phatpsy/vb_correction.py``) across
     H2, HF, H2O, N2, CO, NO in DZ and DZP (unseeded and seeded).

All outputs are strictly deterministic (THREADS=1, sorted JSON, no timestamps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Pin BLAS/OMP threads for bit-reproducibility before importing NumPy/SciPy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import scipy.optimize

# Ensure repo root is on sys.path when invoked as `python tools/run_exponent_study.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy
from phatpsy.schema import CalculationDeck, ElementConfig
from phatpsy.two_center_integrals import ProlateGrid
from phatpsy.vb_correction import determinant_energy, occupied_spin_orbitals
from tools.diagnose_screening_fit import (
    DEFAULT_PROBE_RADII,
    build_log_grid,
    compute_exact_screening_and_fit,
    extract_atomic_density_matrix,
)

ZSCALE = 1.12956  # src/atomic.f90 default length scale: ZSCALE * Z**(1/3)
TFEXP_PLUS_EXTRA: Tuple[float, ...] = (3.519, 1.938, 0.357, 0.150)  # historical TFEXP + 0.150
ELEMENTS: Tuple[Tuple[str, int, int], ...] = (
    ("H", 1, 1),   # (symbol, Z, net_spin)
    ("Li", 3, 1),
    ("C", 6, 2),
    ("N", 7, 3),
    ("O", 8, 2),
    ("F", 9, 1),
    ("Ni", 28, 2),
    ("Ag", 47, 1),
)
# Elements whose free_2exp fit passed the D3/D4 adoption criteria (beats et_beta_2.0
# on both S(r) RMS and non-bonded Coulomb error with no convergence regression;
# H stays TFEXP per D3; Li/Ni/Ag stay on et_beta_2.0 fallback per D4).
ADOPTED_FREE_2EXP_ELEMENTS: Tuple[str, ...] = ("C", "N", "O", "F")
PROBE_RADII: Tuple[float, ...] = (1.401, 1.7328, 1.810, 2.0744, 2.132, 2.175, 4.0, 6.0, 8.0)
NONBONDED_DISTANCES: Tuple[float, ...] = (4.0, 6.0, 8.0)

# Equilibrium bond lengths (Bohr) matching project canon
PAIR_RE: Dict[str, Tuple[str, str, float]] = {
    "H2": ("H", "H", 1.401),
    "HF": ("H", "F", 1.7328),
    "OH": ("O", "H", 1.810),
    "N2": ("N", "N", 2.0744),
    "CO": ("C", "O", 2.132),
    "NO": ("N", "O", 2.175),
    "LiH": ("Li", "H", 3.015),
    "Li2": ("Li", "Li", 5.051),
    "NiH": ("Ni", "H", 2.78),
    "Ni2": ("Ni", "Ni", 4.16),
    "AgH": ("Ag", "H", 3.058),
    "Ag2": ("Ag", "Ag", 4.78),
}


def rscale_for_z(z: int) -> float:
    return float(ZSCALE * (float(z) ** (1.0 / 3.0)))


def _exact_atomic_density_on_log_grid(
    na: np.ndarray,
    la: np.ndarray,
    etaa: np.ndarray,
    P_tot: np.ndarray,
    sumocc: float,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Return (rg, h, s_exact, wt) on the 400-point Fortran log grid."""
    rg, h = build_log_grid()
    nsto = len(na)
    shell_offset: List[int] = [0]
    for i in range(1, nsto):
        shell_offset.append(shell_offset[-1] + 2 * int(la[i - 1]) + 1)

    anorma = np.array(
        [((2.0 * float(etaa[i])) ** (int(na[i]) + 0.5)) / math.sqrt(math.factorial(2 * int(na[i]))) for i in range(nsto)],
        dtype=np.float64,
    )
    R_grid = np.zeros((nsto, len(rg)), dtype=np.float64)
    for i in range(nsto):
        R_grid[i] = anorma[i] * (rg ** (int(na[i]) - 1)) * np.exp(-float(etaa[i]) * rg)

    rtot = np.zeros(len(rg), dtype=np.float64)
    for i in range(nsto):
        li = int(la[i])
        for j in range(nsto):
            if int(la[j]) != li:
                continue
            d_bar = sum(
                float(P_tot[shell_offset[i] + m + li, shell_offset[j] + m + li])
                for m in range(-li, li + 1)
            )
            if abs(d_bar) > 1e-16:
                rtot += (d_bar / (4.0 * np.pi)) * R_grid[i] * R_grid[j]

    f = 4.0 * np.pi * (rg ** 3) * rtot
    f2 = 4.0 * np.pi * (rg ** 2) * rtot
    qcum = np.zeros(len(rg), dtype=np.float64)
    qcum[0] = f[0] / 3.0
    qcum[1:] = np.cumsum(0.5 * h * (f[:-1] + f[1:])) + qcum[0]
    ucum = np.zeros(len(rg), dtype=np.float64)
    ucum[:-1] = np.cumsum(0.5 * h * (f2[:-1] + f2[1:])[::-1])[::-1]
    ngrid = float(qcum[-1])
    scale = sumocc / ngrid
    s_exact = 1.0 - scale * (qcum + rg * ucum) / sumocc
    wt = h * rg * np.exp(-rg / 10.0)
    return rg, h, s_exact, wt


def fit_free_exponents(
    rg: np.ndarray,
    s_exact: np.ndarray,
    wt: np.ndarray,
    n_exp: int,
    z: int,
) -> List[float]:
    """Deterministic free-exponent simplex fit to an isolated atom's own S_exact(r).

    Optimizes log-exponents u_k = log(zeta_k) with inner NNLS simplex weights w_k
    minimizing the exact grid-weighted residual sum_i wt_i (S_fit(r_i) - S_exact(r_i))^2.
    Strictly internal target (zero experimental calibration).
    """
    sqw = np.sqrt(wt)
    rscale = rscale_for_z(z)
    if n_exp == 2:
        if z == 1:
            init_z = np.array([1.2, 2.8], dtype=np.float64)
        else:
            init_z = np.array([0.85 * rscale, 7.0 * rscale], dtype=np.float64)
    elif n_exp == 3:
        if z == 1:
            init_z = np.array([0.9, 2.0, 4.5], dtype=np.float64)
        else:
            init_z = np.array([0.65 * rscale, 2.0 * rscale, 8.5 * rscale], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported n_exp={n_exp}")

    def _solve_weights(zetas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nk = len(zetas)
        A = np.zeros((len(rg) + 1, nk), dtype=np.float64)
        bb = np.zeros(len(rg) + 1, dtype=np.float64)
        A[: len(rg), :] = sqw[:, None] * np.exp(-rg[:, None] * zetas[None, :])
        bb[: len(rg)] = sqw * s_exact
        A[len(rg), :] = 1.0e3
        bb[len(rg)] = 1.0e3
        w, _ = scipy.optimize.nnls(A, bb)
        wsum = float(np.sum(w))
        if wsum <= 0.0:
            w = np.full(nk, 1.0 / nk)
        else:
            w = w / wsum
        resid = sqw * (np.exp(-rg[:, None] * zetas[None, :]) @ w - s_exact)
        return w, resid

    def _objective(log_z: np.ndarray) -> float:
        zetas = np.exp(log_z)
        _, resid = _solve_weights(zetas)
        # Mild ordering/separation penalty to prevent exact duplicate exponents
        s_z = np.sort(zetas)
        pen = 0.0
        for k in range(len(s_z) - 1):
            ratio = s_z[k + 1] / max(s_z[k], 1e-12)
            if ratio < 1.05:
                pen += 1.0e-2 * (1.05 - ratio) ** 2
        return float(np.dot(resid, resid)) + pen

    bounds = [(math.log(0.15), math.log(80.0))] * n_exp
    res = scipy.optimize.minimize(
        _objective,
        np.log(init_z),
        method="Powell",
        bounds=bounds,
        options={"xtol": 1e-8, "ftol": 1e-12, "maxiter": 4000},
    )
    zetas = np.sort(np.exp(res.x))
    # Ensure strictly distinct rounded values (required by ElementConfig validation)
    out: List[float] = []
    for z_val in zetas:
        val = round(float(z_val), 6)
        if out and val <= out[-1] + 1e-4:
            val = round(out[-1] + 1e-3, 6)
        out.append(val)
    return out


def build_isolated_atoms() -> Dict[str, Dict[str, Any]]:
    """Run isolated-atom DZ SCF for all ELEMENTS and extract exact densities."""
    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))
    atoms: Dict[str, Dict[str, Any]] = {}
    for sym, z, _nspin in ELEMENTS:
        deck = build_molecule(
            [(sym, [0.0, 0.0, 0.0], "up")],
            basis="DZ",
            net_spin=1,
            units="bohr",
        )
        # Explicitly pin historical TFEXP + 0.150 so default_tf stays invariant after Decision 2C/D4
        deck.elements[sym].potential_exponents = list(TFEXP_PLUS_EXTRA)
        deck.elements[sym].potential_exponent_scale = None
        deck.control.use_grid_fit = True
        deck.control.convergence = 1.0e-8
        deck.control.max_cycles = 200
        state = driver.run_deck(deck)
        aid = next(iter(state.embedded_atoms.keys()))
        atom_state = state.embedded_atoms[aid]
        na, la, etaa, P_tot, sumocc = extract_atomic_density_matrix(
            atom_state,
            mo_coefficients=state["mo_coefficients"],
            occupations=state["occupations"],
        )
        rg, h, s_exact, wt = _exact_atomic_density_on_log_grid(na, la, etaa, P_tot, sumocc)
        vexp_default = np.asarray(atom_state.model_potential["vexp"], dtype=np.float64)
        vcoef_default = np.asarray(atom_state.model_potential["vcoef"], dtype=np.float64)
        atoms[sym] = {
            "symbol": sym,
            "z": z,
            "rscale": rscale_for_z(z),
            "na": na,
            "la": la,
            "etaa": etaa,
            "P_tot": P_tot,
            "sumocc": sumocc,
            "rg": rg,
            "h": h,
            "s_exact": s_exact,
            "wt": wt,
            "vexp_default": vexp_default,
            "vcoef_default": vcoef_default,
            "total_energy_default": float(state.total_energy),
            "converged_default": bool(state.converged),
        }
    return atoms


def build_candidate_sets(atoms: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Construct the 6 candidate exponent sets (no engine defaults modified)."""
    free_2: Dict[str, List[float]] = {}
    free_3: Dict[str, List[float]] = {}
    for sym, info in atoms.items():
        free_2[sym] = fit_free_exponents(info["rg"], info["s_exact"], info["wt"], 2, info["z"])
        free_3[sym] = fit_free_exponents(info["rg"], info["s_exact"], info["wt"], 3, info["z"])

    candidates: Dict[str, Dict[str, Any]] = {
        "default_tf": {
            "description": "Built-in Thomas-Fermi-derived default (TFEXP + 0.150, rscale = 1.12956 * Z^(1/3))",
            "mode": "default",
        },
        "et_beta_1.8": {
            "description": "Z-scaled even-tempered K=5, zeta_k = 0.45 * rscale * 1.8^k",
            "mode": "z_scaled",
            "exponents": [round(0.45 * (1.8 ** k), 6) for k in range(5)],
        },
        "et_beta_2.0": {
            "description": "Z-scaled even-tempered K=5, zeta_k = 0.45 * rscale * 2.0^k",
            "mode": "z_scaled",
            "exponents": [round(0.45 * (2.0 ** k), 6) for k in range(5)],
        },
        "et_beta_2.2": {
            "description": "Z-scaled even-tempered K=5, zeta_k = 0.45 * rscale * 2.2^k",
            "mode": "z_scaled",
            "exponents": [round(0.45 * (2.2 ** k), 6) for k in range(5)],
        },
        "free_2exp": {
            "description": "Element-specific 2-exponential free fit to isolated-atom HF density (internal target)",
            "mode": "absolute_per_element",
            "per_element": free_2,
        },
        "free_3exp": {
            "description": "Element-specific 3-exponential free fit to isolated-atom HF density (internal target)",
            "mode": "absolute_per_element",
            "per_element": free_3,
        },
    }
    return candidates


def vexp_for_candidate(cand: Dict[str, Any], atom_info: Dict[str, Any]) -> np.ndarray:
    """Return full vexp array [0.0, zeta_1, ..., zeta_K] in absolute Bohr^-1."""
    mode = cand["mode"]
    if mode == "default":
        return atom_info["vexp_default"].copy()
    if mode == "z_scaled":
        rscale = atom_info["rscale"]
        return np.array([0.0] + [e * rscale for e in cand["exponents"]], dtype=np.float64)
    if mode == "absolute_per_element":
        sym = atom_info["symbol"]
        return np.array([0.0] + list(cand["per_element"][sym]), dtype=np.float64)
    raise ValueError(f"Unknown candidate mode {mode}")


def apply_candidate_to_deck(deck: CalculationDeck, cand: Dict[str, Any]) -> None:
    """Apply a candidate exponent set to all elements of a CalculationDeck."""
    mode = cand["mode"]
    for sym, ecfg in deck.elements.items():
        if mode == "default":
            ecfg.potential_exponents = list(TFEXP_PLUS_EXTRA)
            ecfg.potential_exponent_scale = None
        elif mode == "z_scaled":
            ecfg.potential_exponents = list(cand["exponents"])
            ecfg.potential_exponent_scale = None
        elif mode == "absolute_per_element":
            ecfg.potential_exponents = list(cand["per_element"][sym])
            ecfg.potential_exponent_scale = 1.0


def evaluate_atomic_fits(
    atoms: Dict[str, Dict[str, Any]],
    candidates: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Part 1: evaluate S(r) RMS and |Delta V(R)| across all (element, candidate) pairs."""
    out: Dict[str, Dict[str, Any]] = {}
    for cname, cand in candidates.items():
        out[cname] = {}
        for sym, info in atoms.items():
            vexp = vexp_for_candidate(cand, info)
            vcoef_f = info["vcoef_default"] if cand["mode"] == "default" else None
            fit = compute_exact_screening_and_fit(
                info["na"],
                info["la"],
                info["etaa"],
                info["P_tot"],
                info["sumocc"],
                vexp,
                vcoef_fortran=vcoef_f,
                probe_radii=PROBE_RADII,
            )
            rscale = info["rscale"]
            fit["exponents_rscale"] = [round(float(v) / rscale, 6) for v in vexp[1:]]
            out[cname][sym] = fit
    return out


def _eval_spherical_density_on_grid(
    atom_info: Dict[str, Any],
    r_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate spherically averaged isolated-atom density rho(r) on a 3D ProlateGrid."""
    na = atom_info["na"]
    la = atom_info["la"]
    etaa = atom_info["etaa"]
    P_tot = atom_info["P_tot"]
    nsto = len(na)
    shell_offset: List[int] = [0]
    for i in range(1, nsto):
        shell_offset.append(shell_offset[-1] + 2 * int(la[i - 1]) + 1)

    anorma = [
        ((2.0 * float(etaa[i])) ** (int(na[i]) + 0.5)) / math.sqrt(math.factorial(2 * int(na[i])))
        for i in range(nsto)
    ]
    R_vals = [
        anorma[i] * (r_grid ** (int(na[i]) - 1)) * np.exp(-float(etaa[i]) * r_grid)
        for i in range(nsto)
    ]
    rho = np.zeros_like(r_grid, dtype=np.float64)
    for i in range(nsto):
        li = int(la[i])
        for j in range(nsto):
            if int(la[j]) != li:
                continue
            d_bar = sum(
                float(P_tot[shell_offset[i] + m + li, shell_offset[j] + m + li])
                for m in range(-li, li + 1)
            )
            if abs(d_bar) > 1e-16:
                rho += (d_bar / (4.0 * np.pi)) * R_vals[i] * R_vals[j]
    return rho


def _eval_model_potential_on_grid(
    vexp: np.ndarray,
    vcoef: np.ndarray,
    r_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate V_model(r) = (1/r) * [vcoef[0] + sum_k vcoef[k] * exp(-vexp[k] * r)]."""
    val = np.full_like(r_grid, float(vcoef[0]), dtype=np.float64)
    for k in range(1, len(vexp)):
        val += float(vcoef[k]) * np.exp(-float(vexp[k]) * r_grid)
    return val / r_grid


def evaluate_exact_coulomb_errors(
    atoms: Dict[str, Dict[str, Any]],
    candidates: Dict[str, Dict[str, Any]],
    atomic_fits: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Part 2: exact two-center Coulomb J_exact(R) vs model-potential J_model(R)
    at R_e and non-bonded spectator distances R in {4.0, 6.0, 8.0} Bohr."""
    results: Dict[str, Any] = {}
    for pair_name, (sym_a, sym_b, r_e) in PAIR_RE.items():
        results[pair_name] = {}
        distances = (r_e,) + NONBONDED_DISTANCES
        info_a = atoms[sym_a]
        info_b = atoms[sym_b]
        for dist in distances:
            r_key = f"{dist:.4f}"
            grid = ProlateGrid(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, dist],
                zeta_min=0.5,
                n_eta=32,
                n_phi=4,
                panel_order=12,
            )
            rho_a = _eval_spherical_density_on_grid(info_a, grid.r_a)
            rho_b = _eval_spherical_density_on_grid(info_b, grid.r_b)
            # Normalize to exact electron counts on the prolate grid to eliminate tiny grid drift
            n_a = float(grid.integrate(rho_a))
            n_b = float(grid.integrate(rho_b))
            rho_a *= info_a["sumocc"] / n_a
            rho_b *= info_b["sumocc"] / n_b
            j_exact = float(grid.coulomb(rho_a, rho_b, lmax=16))

            cand_errs: Dict[str, Any] = {}
            for cname in candidates:
                fit_a = atomic_fits[cname][sym_a]
                fit_b = atomic_fits[cname][sym_b]
                v_b = _eval_model_potential_on_grid(
                    np.asarray(fit_b["vexp"]), np.asarray(fit_b["vcoef_python"]), grid.r_b
                )
                v_a = _eval_model_potential_on_grid(
                    np.asarray(fit_a["vexp"]), np.asarray(fit_a["vcoef_python"]), grid.r_a
                )
                j_ab = float(grid.integrate(rho_a * v_b))
                j_ba = float(grid.integrate(rho_b * v_a))
                j_model = 0.5 * (j_ab + j_ba)
                err = j_model - j_exact
                cand_errs[cname] = {
                    "j_model_ha": j_model,
                    "j_ab_ha": j_ab,
                    "j_ba_ha": j_ba,
                    "coulomb_err_ha": err,
                    "abs_coulomb_err_ha": abs(err),
                }
            results[pair_name][r_key] = {
                "distance_bohr": dist,
                "is_bonded": bool(abs(dist - r_e) < 1e-9),
                "j_exact_ha": j_exact,
                "candidates": cand_errs,
            }
    return results


def _make_molecular_deck(mol: str, basis: str, seeded: bool) -> CalculationDeck:
    if mol == "H2":
        deck = build_diatomic(
            "H", "H", 1.401, basis=basis, spins=["up", "down"], net_spin=0,
            seed_hybrids=seeded, units="bohr",
        )
    elif mol == "HF":
        deck = build_diatomic(
            "H", "F", 1.7328, basis=basis, spins=["up", "down"], net_spin=0,
            seed_hybrids=seeded, units="bohr",
        )
    elif mol == "H2O":
        geom = [
            ("O", [0.0, 0.0, 0.0], "up"),
            ("H", [0.0, 1.43, 1.10], "down"),
            ("H", [0.0, -1.43, 1.10], "down"),
        ]
        deck = build_molecule(geom, basis=basis, net_spin=-1, seed_hybrids=seeded, units="bohr")
    elif mol == "N2":
        kwargs: Dict[str, Any] = dict(
            basis=basis, spins=["up", "down"], net_spin=0, units="bohr",
        )
        if seeded:
            kwargs["hybridization"] = "sp"
        deck = build_diatomic("N", "N", 2.0744, **kwargs)
    elif mol == "CO":
        kwargs = dict(
            basis=basis, spins=["up", "down"], net_spin=0, units="bohr",
        )
        if seeded:
            kwargs["hybridization"] = "sp"
        deck = build_diatomic("C", "O", 2.132, **kwargs)
    elif mol == "NO":
        kwargs = dict(
            basis=basis, spins=["up", "down"], net_spin=0, units="bohr",
        )
        if seeded:
            kwargs["hybridization"] = "sp"
        deck = build_diatomic("N", "O", 2.175, **kwargs)
    else:
        raise ValueError(f"Unknown molecule {mol}")

    deck.control.use_grid_fit = True
    deck.control.convergence = 1.0e-6
    deck.control.max_cycles = 300
    return deck


def _compute_diatomic_e_det(deck: CalculationDeck, state: Any) -> Tuple[Optional[float], Optional[str]]:
    """Compute exact bare-Hamiltonian E_det for integer-occupation diatomics."""
    if len(deck.geometry) != 2:
        return None, "triatomic_not_supported_by_prolate_grid"
    try:
        so = occupied_spin_orbitals(state)
        za = float(deck.elements[deck.geometry[0].element].atomic_number)
        zb = float(deck.elements[deck.geometry[1].element].atomic_number)
        # Extract resolved nuclear coordinates directly from the basis centers
        # (for symmetry-generated homonuclear atoms, deck.geometry[1].xyz may be [0,0,0]).
        atom_centers = {}
        for item in so:
            at = int(item["atom"])
            if at not in atom_centers and item["basis"]:
                atom_centers[at] = item["basis"][0].center
        atoms_sorted = sorted(atom_centers.keys())
        if len(atoms_sorted) != 2:
            return None, f"expected 2 centers in occupied_spin_orbitals, got {len(atoms_sorted)}"
        grid = ProlateGrid(
            atom_centers[atoms_sorted[0]],
            atom_centers[atoms_sorted[1]],
            zeta_min=0.5,
            n_eta=32,
            n_phi=12,
            panel_order=12,
        )
        res = determinant_energy(grid, so, za, zb, lmax=24)
        return float(res["E"]), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def evaluate_molecular_scf(
    candidates: Dict[str, Dict[str, Any]],
    atomic_fits: Dict[str, Dict[str, Any]],
    *,
    compute_e_det: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Part 3: Molecular SCF convergence, virials, and |E_PHATPSY - E_det|."""
    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))
    molecules = ("H2", "HF", "H2O", "N2", "CO", "NO")
    bases = ("DZ", "DZP")
    rows: List[Dict[str, Any]] = []

    for mol in molecules:
        for basis in bases:
            for seeded in (False, True):
                for cname, cand in candidates.items():
                    deck = _make_molecular_deck(mol, basis, seeded)
                    apply_candidate_to_deck(deck, cand)
                    state = driver.run_deck(deck)

                    e_det: Optional[float] = None
                    e_det_err: Optional[str] = None
                    gap: Optional[float] = None
                    # Compute E_det on converged DZ diatomics (exact determinant benchmark)
                    if compute_e_det and basis == "DZ" and len(deck.geometry) == 2 and state.converged:
                        e_det, e_det_err = _compute_diatomic_e_det(deck, state)
                        if e_det is not None:
                            gap = float(state.total_energy) - e_det

                    # Mean atomic S(r) RMS for this molecule's elements
                    elems = sorted({a.element for a in deck.geometry})
                    mean_rms = float(np.mean([atomic_fits[cname][el]["weighted_rms"] for el in elems]))

                    rows.append(
                        {
                            "molecule": mol,
                            "basis": basis,
                            "seeded": seeded,
                            "candidate": cname,
                            "converged": bool(state.converged),
                            "stop_reason": str(state.get("stop_reason")),
                            "cycles": int(state.cycles),
                            "total_energy_ha": float(state.total_energy),
                            "virial_ratio": float(state.virial_ratio),
                            "virial_err": float(abs(state.virial_ratio - 2.0)),
                            "e_det_ha": e_det,
                            "non_variational_gap_ha": gap,
                            "abs_non_variational_gap_ha": abs(gap) if gap is not None else None,
                            "e_det_error": e_det_err,
                            "mean_atomic_s_rms": mean_rms,
                        }
                    )

    # Summary statistics per candidate set
    summary: Dict[str, Any] = {}
    for cname in candidates:
        c_rows = [r for r in rows if r["candidate"] == cname]
        n_tot = len(c_rows)
        n_conv = sum(1 for r in c_rows if r["converged"])
        n_vir_ok = sum(1 for r in c_rows if r["converged"] and r["virial_err"] <= 0.05)
        n_co_n2_conv = sum(
            1 for r in c_rows if r["molecule"] in ("CO", "N2") and r["converged"]
        )
        n_co_n2_tot = sum(1 for r in c_rows if r["molecule"] in ("CO", "N2"))
        summary[cname] = {
            "converged_count": n_conv,
            "total_count": n_tot,
            "virial_compliant_count": n_vir_ok,
            "co_n2_converged_count": n_co_n2_conv,
            "co_n2_total_count": n_co_n2_tot,
        }

    # Correlation between mean_atomic_s_rms and |E_PHATPSY - E_det| across converged DZ diatomics
    corr_by_mol: Dict[str, Any] = {}
    for mol in ("H2", "HF", "N2", "CO", "NO"):
        for seeded in (False, True):
            pts = [
                (r["mean_atomic_s_rms"], r["abs_non_variational_gap_ha"], r["candidate"])
                for r in rows
                if r["molecule"] == mol
                and r["basis"] == "DZ"
                and r["seeded"] == seeded
                and r["abs_non_variational_gap_ha"] is not None
            ]
            if len(pts) >= 3:
                xs = np.array([p[0] for p in pts], dtype=np.float64)
                ys = np.array([p[1] for p in pts], dtype=np.float64)
                if np.std(xs) > 1e-15 and np.std(ys) > 1e-15:
                    pearson = float(np.corrcoef(xs, ys)[0, 1])
                else:
                    pearson = 0.0
                corr_by_mol[f"{mol}_{'seeded' if seeded else 'unseeded'}"] = {
                    "n_points": len(pts),
                    "pearson_r": pearson,
                    "rms_min": float(np.min(xs)),
                    "rms_max": float(np.max(xs)),
                    "abs_gap_min_ha": float(np.min(ys)),
                    "abs_gap_max_ha": float(np.max(ys)),
                }

    return rows, {"per_candidate": summary, "rms_vs_gap_correlation_dz": corr_by_mol}


def run_study() -> Dict[str, Any]:
    atoms = build_isolated_atoms()
    candidates = build_candidate_sets(atoms)
    atomic_fits = evaluate_atomic_fits(atoms, candidates)
    coulomb_errors = evaluate_exact_coulomb_errors(atoms, candidates, atomic_fits)
    mol_rows, mol_summary = evaluate_molecular_scf(candidates, atomic_fits, compute_e_det=True)

    # Aggregate non-bonded (R >= 4 Bohr) max |J_model - J_exact| per candidate
    coulomb_summary: Dict[str, Any] = {}
    for cname in candidates:
        bonded_errs: List[float] = []
        nonbonded_errs: List[float] = []
        for pair_data in coulomb_errors.values():
            for dist_data in pair_data.values():
                e_abs = float(dist_data["candidates"][cname]["abs_coulomb_err_ha"])
                if dist_data["is_bonded"]:
                    bonded_errs.append(e_abs)
                else:
                    nonbonded_errs.append(e_abs)
        coulomb_summary[cname] = {
            "max_bonded_abs_err_ha": max(bonded_errs),
            "mean_bonded_abs_err_ha": float(np.mean(bonded_errs)),
            "max_nonbonded_abs_err_ha": max(nonbonded_errs),
            "mean_nonbonded_abs_err_ha": float(np.mean(nonbonded_errs)),
            "max_atomic_s_rms": max(atomic_fits[cname][el]["weighted_rms"] for el, _, _ in ELEMENTS),
            "mean_atomic_s_rms": float(
                np.mean([atomic_fits[cname][el]["weighted_rms"] for el, _, _ in ELEMENTS])
            ),
        }

    return {
        "schema_version": 2,
        "study": "stage4_model_potential_exponent_study",
        "elements": [el for el, _, _ in ELEMENTS],
        "adopted_free_2exp_elements": list(ADOPTED_FREE_2EXP_ELEMENTS),
        "d4_adoption_verdicts": {
            "H": "tfexp_default_per_d3",
            "Li": "et_beta_2.0_fallback (free_2exp beats S(r) RMS 0.005394 vs 0.009134 but loses non-bonded Coulomb error at R=4,6,8 Bohr on LiH and Li2)",
            "C": "adopted_free_2exp",
            "N": "adopted_free_2exp",
            "O": "adopted_free_2exp",
            "F": "adopted_free_2exp",
            "Ni": "et_beta_2.0_fallback (free_2exp RMS 0.004474 does not beat et_beta_2.0 RMS 0.003236)",
            "Ag": "et_beta_2.0_fallback (free_2exp RMS 0.001425 does not beat et_beta_2.0 RMS 0.001387; free_3exp RMS 0.001104 not wired without ruling)",
        },
        "probe_radii_bohr": list(PROBE_RADII),
        "nonbonded_distances_bohr": list(NONBONDED_DISTANCES),
        "candidates": candidates,
        "atomic_fits": atomic_fits,
        "exact_two_center_coulomb": coulomb_errors,
        "coulomb_summary": coulomb_summary,
        "molecular_scf": mol_rows,
        "molecular_summary": mol_summary,
    }


def _max_numeric_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch: {set(a.keys()) ^ set(b.keys())}"
        return max((_max_numeric_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"List length mismatch: {len(a)} vs {len(b)}"
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, bool) or isinstance(b, bool):
        assert a is b, f"Bool mismatch: {a} vs {b}"
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    assert a == b, f"Value mismatch: {a!r} vs {b!r}"
    return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 reproducible model-potential exponent study.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "data" / "diagnostics" / "exponent_study.json",
        help="Path to write deterministic JSON study output.",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Compare newly computed study against an existing JSON file and assert max diff < 1e-10.",
    )
    args = parser.parse_args()

    payload = run_study()

    if args.verify_against is not None:
        ref = json.loads(args.verify_against.read_text(encoding="utf-8"))
        max_diff = _max_numeric_diff(payload, ref)
        print(f"Reproducibility check vs {args.verify_against}: max_numeric_diff = {max_diff:.3e}")
        if max_diff >= 1.0e-10:
            print("FAIL: reproducibility diff >= 1e-10", file=sys.stderr)
            return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote {args.output}")
    print("\n=== Candidate Summary ===")
    print(
        f"{'Candidate':14s} {'Max S RMS':>10s} {'Max J_b(Ha)':>12s} {'Max J_nb(Ha)':>13s} "
        f"{'Conv':>8s} {'CO/N2':>8s}"
    )
    for cname, cs in payload["coulomb_summary"].items():
        ms = payload["molecular_summary"]["per_candidate"][cname]
        print(
            f"{cname:14s} {cs['max_atomic_s_rms']:10.6f} {cs['max_bonded_abs_err_ha']:12.6f} "
            f"{cs['max_nonbonded_abs_err_ha']:13.6e} "
            f"{ms['converged_count']:3d}/{ms['total_count']:<4d} "
            f"{ms['co_n2_converged_count']:3d}/{ms['co_n2_total_count']:<4d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
