#!/usr/bin/env python3
"""Diagnostic tool for atomic radial screening fits (SCF Convergence Plan Stage 0).

Computes the exact atomic radial screening function

    S_exact(r) = 1 - r * V_el(r) / N

on the exact 400-point logarithmic radial grid used by Fortran
``fit_screening_simplex`` (``src/analys.f90:126-181``, mirroring the verified
Poisson integrator in ``phatpsy/cphf.py:128-169``), reproduces the constrained
NNLS simplex weights ``w_k`` and ``vcoef`` coefficients, and compares against
the engine's live ``vcoef``/``vexp`` arrays.

Reports:
  - ``q_rmax``: integrated electron count ``Q(R_max)`` vs ``sumocc``
  - ``max_vcoef_diff``: max absolute difference vs Fortran ``fit_screening_simplex``
  - ``weighted_rms``: grid-weighted RMS residual between ``S_fit(r)`` and ``S_exact(r)``
  - ``delta_v_at_radii_ha``: implied electronic potential error
    ``|Delta V(R)| = N * |S_fit(R) - S_exact(R)| / R`` at probe radii (Bohr)

All outputs are strictly deterministic (bit-reproducible JSON, no timestamps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Pin BLAS/OMP threads for bit-reproducibility before importing NumPy/SciPy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import scipy.optimize

from phatpsy.builder import build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy
from phatpsy.schema import CalculationDeck
from phatpsy.state import EmbeddedAtomState

NG_DEFAULT = 400
R0_DEFAULT = 1.0e-4
RMAX_DEFAULT = 40.0
DEFAULT_PROBE_RADII = (1.5, 2.0, 2.0744, 2.132, 4.0, 6.0, 8.0)


def build_log_grid(
    ng: int = NG_DEFAULT,
    r0: float = R0_DEFAULT,
    rmax: float = RMAX_DEFAULT,
) -> Tuple[np.ndarray, float]:
    """Return the 400-point logarithmic radial grid ``(rg, h)`` of ``src/analys.f90``."""
    h = float(np.log(rmax / r0) / (ng - 1))
    rg = r0 * np.exp(h * np.arange(ng, dtype=np.float64))
    return rg, h


def _sto_radial_norm(n: int, zeta: float) -> float:
    """Analytical STO radial normalization N_n(zeta) = (2*zeta)^(n + 1/2) / sqrt((2n)!)."""
    return float(((2.0 * zeta) ** (n + 0.5)) / math.sqrt(math.factorial(2 * n)))


def extract_atomic_density_matrix(
    atom: EmbeddedAtomState,
    *,
    mo_coefficients: Optional[np.ndarray] = None,
    occupations: Optional[np.ndarray] = None,
    denmat_signif: float = 1.0e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build ``(na, la, etaa, P_tot, sumocc)`` from an ``EmbeddedAtomState``.

    When full-precision ``mo_coefficients`` and ``occupations`` from a
    single-atom ``CalculationState`` are supplied, they are used directly
    (avoiding 6-decimal formatting truncation in ``EmbeddedAtomState``).
    Applies Fortran ``DENMAT``'s ``SIGNIF = 1.0e-8`` zeroing threshold per spin
    channel so ``P_tot`` matches ``src/density.f90:52,64`` exactly.
    """
    basis_fns = atom.basis_functions
    na = np.array([int(bf["n"]) for bf in basis_fns], dtype=np.int32)
    la = np.array([int(bf["l"]) for bf in basis_fns], dtype=np.int32)
    etaa = np.array([float(bf["zeta"]) for bf in basis_fns], dtype=np.float64)

    shell_offset: List[int] = []
    offset = 0
    for li in la:
        shell_offset.append(offset)
        offset += 2 * int(li) + 1
    msto = offset

    if mo_coefficients is not None and occupations is not None:
        C_arr = np.asarray(mo_coefficients, dtype=np.float64)
        occ_arr = np.asarray(occupations, dtype=np.float64)
        C_alpha = C_arr[:, :, 0]
        C_beta = C_arr[:, :, 1]
        occ_alpha = occ_arr[:, 0]
        occ_beta = occ_arr[:, 1]
    else:
        orbs = atom.orbitals
        norb = len(orbs)
        C_alpha = np.zeros((msto, norb), dtype=np.float64)
        C_beta = np.zeros((msto, norb), dtype=np.float64)
        occ_alpha = np.zeros(norb, dtype=np.float64)
        occ_beta = np.zeros(norb, dtype=np.float64)

        for j, orb in enumerate(orbs):
            occ_alpha[j] = float(orb.get("occ_alpha", 0.0))
            occ_beta[j] = float(orb.get("occ_beta", 0.0))
            for entry in orb.get("coefficients", []):
                isto = int(entry[0]) - 1  # 1-based shell index
                ml = int(entry[1])
                ca = float(entry[2])
                cb = float(entry[3]) if len(entry) > 3 else ca
                li = int(la[isto])
                ao_idx = shell_offset[isto] + (ml + li)
                C_alpha[ao_idx, j] = ca
                C_beta[ao_idx, j] = cb

    P_alpha = (C_alpha * occ_alpha[None, :]) @ C_alpha.T
    P_beta = (C_beta * occ_beta[None, :]) @ C_beta.T
    if denmat_signif > 0.0:
        P_alpha = np.where(np.abs(P_alpha) < denmat_signif, 0.0, P_alpha)
        P_beta = np.where(np.abs(P_beta) < denmat_signif, 0.0, P_beta)
    P_tot = P_alpha + P_beta
    sumocc = float(np.sum(occ_alpha) + np.sum(occ_beta))
    return na, la, etaa, P_tot, sumocc


def compute_exact_screening_and_fit(
    na: np.ndarray,
    la: np.ndarray,
    etaa: np.ndarray,
    P_tot: np.ndarray,
    sumocc: float,
    vexp: np.ndarray,
    *,
    vcoef_fortran: Optional[np.ndarray] = None,
    probe_radii: Sequence[float] = DEFAULT_PROBE_RADII,
    ng: int = NG_DEFAULT,
    r0: float = R0_DEFAULT,
    rmax: float = RMAX_DEFAULT,
) -> Dict[str, Any]:
    """Compute exact Poisson screening ``S_exact(r)`` and NNLS simplex fit.

    Mirrors ``fit_screening_simplex`` in ``src/analys.f90:119-205`` exactly so
    the reproduced ``vcoef`` matches Fortran to ``< 1e-10``.
    """
    rg, h = build_log_grid(ng=ng, r0=r0, rmax=rmax)
    nsto = len(na)
    shell_offset: List[int] = [0]
    for i in range(1, nsto):
        shell_offset.append(shell_offset[-1] + 2 * int(la[i - 1]) + 1)

    anorma = np.array([_sto_radial_norm(int(na[i]), float(etaa[i])) for i in range(nsto)], dtype=np.float64)
    R_grid = np.zeros((nsto, ng), dtype=np.float64)
    for i in range(nsto):
        R_grid[i] = anorma[i] * (rg ** (int(na[i]) - 1)) * np.exp(-float(etaa[i]) * rg)

    rtot = np.zeros(ng, dtype=np.float64)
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

    qcum = np.zeros(ng, dtype=np.float64)
    qcum[0] = f[0] / 3.0
    qcum[1:] = np.cumsum(0.5 * h * (f[:-1] + f[1:])) + qcum[0]

    ucum = np.zeros(ng, dtype=np.float64)
    ucum[:-1] = np.cumsum(0.5 * h * (f2[:-1] + f2[1:])[::-1])[::-1]

    ngrid = float(qcum[-1])
    if ngrid <= 1.0e-8 or sumocc <= 0.0:
        raise ValueError(f"Atomic density vanished on grid (q_rmax={ngrid:.3e}, sumocc={sumocc:.3e})")

    scale = sumocc / ngrid
    s_exact = 1.0 - scale * (qcum + rg * ucum) / sumocc

    vexp_arr = np.asarray(vexp, dtype=np.float64)
    nk = len(vexp_arr) - 1
    if nk < 1:
        raise ValueError(f"Expected nvterm >= 2, got {len(vexp_arr)}")

    wt = h * rg * np.exp(-rg / 10.0)
    sqw = np.sqrt(wt)

    m_rows = ng + 1 + nk
    A = np.zeros((m_rows, nk), dtype=np.float64)
    bb = np.zeros(m_rows, dtype=np.float64)

    A[:ng, :] = sqw[:, None] * np.exp(-rg[:, None] * vexp_arr[1:][None, :])
    bb[:ng] = sqw * s_exact
    A[ng, :] = 1.0e3
    bb[ng] = 1.0e3

    trace_ata = float(np.sum(A[:ng, :] ** 2)) / float(nk)
    ridge = math.sqrt(1.0e-9 * trace_ata)
    for k in range(nk):
        A[ng + 1 + k, k] = ridge
        bb[ng + 1 + k] = ridge / float(nk)

    x_nnls, _ = scipy.optimize.nnls(A, bb)
    wsum = float(np.sum(x_nnls))
    if wsum <= 0.0:
        raise RuntimeError("NNLS returned zero weight sum")
    weights = x_nnls / wsum

    vcoef_py = np.empty(nk + 1, dtype=np.float64)
    vcoef_py[0] = sumocc
    vcoef_py[1:] = -sumocc * weights

    s_fit = np.exp(-rg[:, None] * vexp_arr[1:][None, :]) @ weights
    diff_s = s_fit - s_exact
    weighted_rms = float(math.sqrt(float(np.sum(wt * (diff_s ** 2))) / float(np.sum(wt))))
    max_abs_s_err = float(np.max(np.abs(diff_s)))

    # Interpolate S_exact(R) linearly on log(r) and evaluate exact S_fit(R) at probe radii
    log_rg = np.log(rg)
    delta_v_probe: Dict[str, float] = {}
    for r_val in probe_radii:
        r_f = float(r_val)
        s_ex_r = float(np.interp(math.log(r_f), log_rg, s_exact))
        s_fit_r = float(np.dot(weights, np.exp(-vexp_arr[1:] * r_f)))
        dv_r = float(sumocc * abs(s_fit_r - s_ex_r) / r_f)
        delta_v_probe[f"{r_f:.4f}"] = dv_r

    out: Dict[str, Any] = {
        "sumocc": float(sumocc),
        "q_rmax": ngrid,
        "charge_norm_error": abs(ngrid - sumocc),
        "vexp": [float(v) for v in vexp_arr],
        "weights_python": [float(w) for w in weights],
        "vcoef_python": [float(c) for c in vcoef_py],
        "weighted_rms": weighted_rms,
        "max_abs_s_err": max_abs_s_err,
        "delta_v_at_radii_ha": delta_v_probe,
    }

    if vcoef_fortran is not None:
        vf = np.asarray(vcoef_fortran, dtype=np.float64)
        w_f = -vf[1:] / vf[0] if abs(vf[0]) > 1e-12 else np.zeros(nk)
        out["vcoef_fortran"] = [float(c) for c in vf]
        out["weights_fortran"] = [float(w) for w in w_f]
        out["max_vcoef_diff"] = float(np.max(np.abs(vcoef_py - vf)))
        out["max_weight_diff"] = float(np.max(np.abs(weights - w_f)))

    return out


def diagnose_atom(
    element: str,
    basis: str = "DZ",
    *,
    atomic_smearing: float = 1.0e-3,
    probe_radii: Sequence[float] = DEFAULT_PROBE_RADII,
) -> Dict[str, Any]:
    """Run an isolated atom in ``PhatpsyDriver`` and compare Fortran vs Python screening fits."""
    deck = build_molecule(
        [(element, [0.0, 0.0, 0.0])],
        basis=basis,
        units="bohr",
        spins=["up"],
        net_spin=1,
    )
    deck.control.use_grid_fit = True
    deck.control.atomic_smearing = float(atomic_smearing)
    deck.control.max_cycles = 200
    deck.control.convergence = 1.0e-10

    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))
    res = driver.run_deck(deck)
    atom = list(res["embedded_atoms"].values())[0]

    na, la, etaa, P_tot, sumocc = extract_atomic_density_matrix(
        atom,
        mo_coefficients=res["mo_coefficients"],
        occupations=res["occupations"],
    )
    vexp = np.asarray(atom.model_potential["vexp"], dtype=np.float64)
    vcoef_f = np.asarray(atom.model_potential["vcoef"], dtype=np.float64)

    fit_diag = compute_exact_screening_and_fit(
        na,
        la,
        etaa,
        P_tot,
        sumocc,
        vexp,
        vcoef_fortran=vcoef_f,
        probe_radii=probe_radii,
    )
    return {
        "element": element,
        "basis": basis,
        "converged": bool(res["converged"]),
        "stop_reason": str(res["stop_reason"]),
        "cycles": int(res["cycles"]),
        "total_energy_ha": float(res["total_energy"]),
        **fit_diag,
    }


def run_screening_diagnostics(
    elements: Sequence[str] = ("C", "N", "O", "F"),
    basis: str = "DZ",
    probe_radii: Sequence[float] = DEFAULT_PROBE_RADII,
) -> Dict[str, Any]:
    """Run screening-fit diagnostics across ``elements`` and return a deterministic dict."""
    results = {}
    for elem in elements:
        results[elem] = diagnose_atom(elem, basis=basis, probe_radii=probe_radii)
    return {
        "tool": "diagnose_screening_fit",
        "grid": {"ng": NG_DEFAULT, "r0": R0_DEFAULT, "rmax": RMAX_DEFAULT},
        "basis": basis,
        "atoms": results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose atomic radial screening fits vs Fortran fit_screening_simplex."
    )
    parser.add_argument(
        "--elements",
        nargs="+",
        default=["C", "N", "O", "F"],
        help="Element symbols to diagnose (default: C N O F)",
    )
    parser.add_argument(
        "--basis",
        default="DZ",
        help="Basis set tier (default: DZ)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to write deterministic JSON output",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_screening_diagnostics(elements=args.elements, basis=args.basis)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")

    for elem, row in report["atoms"].items():
        print(
            f"{elem:2s} ({row['basis']}): Q(Rmax)={row['q_rmax']:.8f} (err={row['charge_norm_error']:.2e}) | "
            f"max|dvcoef|={row['max_vcoef_diff']:.2e} | RMS_S={row['weighted_rms']:.5f} | "
            f"|dV(2.0744)|={row['delta_v_at_radii_ha']['2.0744']:.4f} Ha"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
