#!/usr/bin/env python3
"""Diagnostic harness for legacy phatpsy_scf diatomic trajectories (Stage 0).

Runs controlled legacy-SCF sweeps on N2 (R = 2.0744 Bohr) and CO (R = 2.132 Bohr)
across basis tiers (DZ, DZP), seeding modes (unseeded QNWVEC=F and
hybridization="sp" QNWVEC=T), and atomic occupation modes:
  - ``auto`` (atomic_smearing = 0.0, current default)
  - ``smear_1e-3`` (atomic_smearing = 1.0e-3 Ha)
  - ``pure_maxovl`` (SMEARW = -1.0 via extra_namelist)

For every case, records bit-reproducible JSON containing:
  - convergence status, stop_reason, cycles, total_energy, virial_ratio
  - per-cycle E_k, |dE_k|, virial_ratio, pk_penalty, rms_coulomb
  - per-atom charges, spins, orbital eigenvalues, orbital occupations
  - projector metrics: lambda_max(S_A^{-1/2} P_{1,A} S_A^{-1/2}) and ||P_{2,A}||_F
  - last-window spectral oscillation diagnostics (spread, dominant period,
    empirical contraction factor |mu|)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Pin BLAS/OMP threads for bit-reproducibility before importing NumPy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

import _phatpsy_core
from phatpsy.builder import build_diatomic
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy
from phatpsy.schema import CalculationDeck

SYSTEM_SPECS: Dict[str, Tuple[str, str, float]] = {
    "N2": ("N", "N", 2.0744),
    "CO": ("C", "O", 2.132),
}


def _unpack_packed_symmetric(packed: np.ndarray, dim: int) -> np.ndarray:
    """Unpack lower-triangular packed Fortran array into a (dim, dim) symmetric matrix."""
    mat = np.zeros((dim, dim), dtype=np.float64)
    idx = 0
    for i in range(dim):
        for j in range(i + 1):
            val = float(packed[idx])
            mat[i, j] = val
            mat[j, i] = val
            idx += 1
    return mat


def _symmetric_eigh_deterministic(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic cyclic Jacobi eigensolver for small symmetric matrices (dim <= ~30).

    Avoids heap-alignment-dependent BLAS/LAPACK rounding in post-processing
    diagnostics so JSON outputs are 100% byte-reproducible across invocations.
    """
    n = mat.shape[0]
    a = [[0.5 * (float(mat[i, j]) + float(mat[j, i])) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= 1.0e-15:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off <= 1.0e-15:
            break
    evals = np.array([a[i][i] for i in range(n)], dtype=np.float64)
    evecs = np.array(v, dtype=np.float64)
    order = np.argsort(evals, kind="mergesort")
    return evals[order], evecs[:, order]


def _extract_projector_metrics(res: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Extract per-atom lambda_max(S^{-1/2} P1 S^{-1/2}) and ||P2||_F from live Fortran state."""
    ispin = int(res.get("ispin", 2))
    atoms = list(res["embedded_atoms"].values())
    metrics: List[Dict[str, Any]] = []

    for atom_idx_1b, atom in enumerate(atoms, start=1):
        msto = sum(2 * int(bf["l"]) + 1 for bf in atom.basis_functions)
        m2 = msto * (msto + 1) // 2
        stovl_packed = _phatpsy_core.state.get_atom_elem_stovl(atom_idx_1b, m2).ravel()
        stovl = _unpack_packed_symmetric(stovl_packed, msto)
        w_s, u_s = _symmetric_eigh_deterministic(stovl)
        s_inv_sqrt = np.zeros((msto, msto), dtype=np.float64)
        for i in range(msto):
            for j in range(msto):
                s_inv_sqrt[i, j] = math.fsum(
                    float(u_s[i, k]) * (1.0 / math.sqrt(max(float(w_s[k]), 1e-12))) * float(u_s[j, k])
                    for k in range(msto)
                )

        pkpot = _phatpsy_core.state.get_atom_record_pkpot(atom_idx_1b, m2, 6, ispin).copy()
        lam_max_per_spin: List[float] = []
        p2_frob_per_spin: List[float] = []
        for s in range(ispin):
            p1 = _unpack_packed_symmetric(pkpot[:, 0, s], msto)
            p2 = _unpack_packed_symmetric(pkpot[:, 1, s], msto)
            tmp = np.zeros((msto, msto), dtype=np.float64)
            for i in range(msto):
                for j in range(msto):
                    tmp[i, j] = math.fsum(float(p1[i, k]) * float(s_inv_sqrt[k, j]) for k in range(msto))
            p1_ortho = np.zeros((msto, msto), dtype=np.float64)
            for i in range(msto):
                for j in range(msto):
                    p1_ortho[i, j] = math.fsum(float(s_inv_sqrt[i, k]) * float(tmp[k, j]) for k in range(msto))
            eigs, _ = _symmetric_eigh_deterministic(p1_ortho)
            lam_max_per_spin.append(float(np.max(eigs)) if len(eigs) else 0.0)
            p2_frob_per_spin.append(
                float(math.sqrt(math.fsum(float(x) * float(x) for x in p2.ravel())))
            )

        metrics.append(
            {
                "atom_index": atom_idx_1b,
                "element": str(atom.element),
                "msto": int(msto),
                "lambda_max_p1_by_spin": lam_max_per_spin,
                "lambda_max_p1": float(max(lam_max_per_spin)) if lam_max_per_spin else 0.0,
                "p2_frobenius_by_spin": p2_frob_per_spin,
                "p2_frobenius_max": float(max(p2_frob_per_spin)) if p2_frob_per_spin else 0.0,
            }
        )
    return metrics


def compute_oscillation_diagnostics(energies: Sequence[float], window: int = 20) -> Dict[str, Any]:
    """Compute last-window spread, dominant FFT period, and empirical contraction factor |mu|."""
    arr = np.asarray(energies, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return {
            "window_size": n,
            "last_window_spread_ha": 0.0,
            "final_abs_de_ha": 0.0,
            "dominant_period_cycles": None,
            "empirical_contraction_mu": None,
        }

    tail = arr[-min(window, n):]
    spread = float(np.max(tail) - np.min(tail))
    diffs = np.abs(np.diff(arr))
    final_de = float(diffs[-1])

    # Dominant period via real FFT of detrended tail
    dom_period: Optional[float] = None
    if len(tail) >= 6:
        centered = tail - float(np.mean(tail))
        if float(np.max(np.abs(centered))) > 1e-14:
            spec = np.abs(np.fft.rfft(centered))
            if len(spec) > 1:
                peak_idx = int(np.argmax(spec[1:]) + 1)
                freq = float(peak_idx) / float(len(tail))
                if freq > 0.0:
                    dom_period = round(1.0 / freq, 4)

    # Empirical geometric contraction factor |mu| over last 10 energy differences
    mu_est: Optional[float] = None
    tail_diffs = diffs[-min(10, len(diffs)):]
    pos = tail_diffs[tail_diffs > 1e-15]
    if len(pos) >= 3:
        ratios = pos[1:] / pos[:-1]
        mu_est = float(np.exp(np.mean(np.log(ratios))))

    return {
        "window_size": int(len(tail)),
        "last_window_spread_ha": spread,
        "final_abs_de_ha": final_de,
        "dominant_period_cycles": dom_period,
        "empirical_contraction_mu": mu_est,
    }


def build_diagnostic_deck(
    system: str,
    basis: str,
    seeding: str,
    occ_mode: str,
    *,
    max_cycles: int = 200,
    convergence: float = 1.0e-6,
) -> CalculationDeck:
    """Build a deterministic legacy-SCF diatomic deck for diagnostic sweeps."""
    el1, el2, r_bohr = SYSTEM_SPECS[system]
    deck = build_diatomic(
        el1,
        el2,
        r_bohr,
        basis=basis,
        spins=["up", "down"],
        net_spin=0,
        units="bohr",
    )
    if seeding == "sp":
        for atom in deck.geometry:
            atom.hybridization = "sp"
    elif seeding != "unseeded":
        raise ValueError(f"Unknown seeding mode: {seeding!r}")

    deck.control.use_grid_fit = True
    deck.control.pk_scale = 1.0
    deck.control.max_cycles = int(max_cycles)
    deck.control.convergence = float(convergence)

    if occ_mode == "auto":
        deck.control.atomic_smearing = 0.0
    elif occ_mode == "smear_1e-3":
        deck.control.atomic_smearing = 1.0e-3
    elif occ_mode == "pure_maxovl":
        deck.control.atomic_smearing = 0.0
        deck.control.extra_namelist["SMEARW"] = -1.0
    else:
        raise ValueError(f"Unknown occupation mode: {occ_mode!r}")

    return deck


def run_single_case(
    system: str,
    basis: str,
    seeding: str,
    occ_mode: str,
    *,
    max_cycles: int = 200,
    convergence: float = 1.0e-6,
) -> Dict[str, Any]:
    """Execute one controlled legacy-SCF case and return full trajectory diagnostics."""
    deck = build_diagnostic_deck(
        system,
        basis,
        seeding,
        occ_mode,
        max_cycles=max_cycles,
        convergence=convergence,
    )
    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))
    res = driver.run_deck(deck)

    history = res.get("cycle_history", [])
    energies = [float(c["total_energy"]) for c in history]
    per_cycle: List[Dict[str, Any]] = []
    prev_e: Optional[float] = None
    for c in history:
        e_val = float(c["total_energy"])
        abs_de = abs(e_val - prev_e) if prev_e is not None else None
        prev_e = e_val
        per_cycle.append(
            {
                "cycle": int(c["cycle"]),
                "total_energy_ha": e_val,
                "abs_de_ha": abs_de,
                "virial_ratio": float(c["virial_ratio"]),
                "pk_penalty": float(c["pk_penalty"]),
                "rms_coulomb": float(c["rms_coulomb"]),
            }
        )

    atoms_out: List[Dict[str, Any]] = []
    for atom in res["embedded_atoms"].values():
        atoms_out.append(
            {
                "element": str(atom.element),
                "nuclear_charge": float(atom.nuclear_charge),
                "electronic_charge": float(atom.electronic_charge),
                "net_charge": float(atom.net_charge),
                "alpha_spin": float(atom.alpha_spin),
                "beta_spin": float(atom.beta_spin),
                "net_spin": float(atom.net_spin),
                "orbital_energies_alpha": [float(o["energy_alpha"]) for o in atom.orbitals],
                "orbital_energies_beta": [float(o["energy_beta"]) for o in atom.orbitals],
                "orbital_occs_alpha": [float(o["occ_alpha"]) for o in atom.orbitals],
                "orbital_occs_beta": [float(o["occ_beta"]) for o in atom.orbitals],
            }
        )

    proj_metrics = _extract_projector_metrics(res)
    osc = compute_oscillation_diagnostics(energies, window=20)

    return {
        "case_id": f"{system}_{basis}_{seeding}_{occ_mode}",
        "system": system,
        "basis": basis,
        "seeding": seeding,
        "occ_mode": occ_mode,
        "max_cycles": int(max_cycles),
        "convergence_tol": float(convergence),
        "converged": bool(res["converged"]),
        "stop_reason": str(res["stop_reason"]),
        "cycles": int(res["cycles"]),
        "total_energy_ha": float(res["total_energy"]),
        "virial_ratio": float(res["virial_ratio"]),
        "oscillation": osc,
        "projector_metrics": proj_metrics,
        "atoms": atoms_out,
        "cycle_history": per_cycle,
    }


def run_sweep(
    systems: Sequence[str] = ("N2", "CO"),
    bases: Sequence[str] = ("DZ", "DZP"),
    seedings: Sequence[str] = ("unseeded", "sp"),
    occ_modes: Sequence[str] = ("auto", "smear_1e-3", "pure_maxovl"),
    *,
    max_cycles: int = 200,
    convergence: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run the full controlled legacy-SCF diatomic sweep."""
    cases: List[Dict[str, Any]] = []
    for sys_name in systems:
        for basis in bases:
            for seeding in seedings:
                for occ_mode in occ_modes:
                    cases.append(
                        run_single_case(
                            sys_name,
                            basis,
                            seeding,
                            occ_mode,
                            max_cycles=max_cycles,
                            convergence=convergence,
                        )
                    )
    return {
        "tool": "diagnose_scf_diatomics",
        "max_cycles": int(max_cycles),
        "convergence_tol": float(convergence),
        "cases": cases,
    }


def _compute_ablation_e_spectrum(
    energies: Sequence[float],
    trace: np.ndarray,
    start_cycle: int = 100,
    end_cycle: int = 300,
) -> Dict[str, Any]:
    """Compute late-cycle (cycles 100-300) mode spectrum and relative amplitudes/phases."""
    n_en = len(energies)
    n_tr = trace.shape[1]
    n_avail = min(n_en, n_tr)
    lo = min(max(start_cycle - 1, 0), max(n_avail - 2, 0))
    hi = min(end_cycle, n_avail)
    if hi - lo < 4:
        return {
            "window": [lo + 1, hi],
            "available_cycles": int(n_avail),
            "dominant_period_cycles": None,
            "empirical_contraction_mu": None,
            "channels": {},
        }

    e_win = np.asarray(energies[lo:hi], dtype=np.float64)
    de_win = np.abs(np.diff(e_win))
    e_centered = e_win - float(np.mean(e_win))
    fft_mag = np.abs(np.fft.rfft(e_centered))
    fft_freqs = np.fft.rfftfreq(len(e_centered), d=1.0)
    dom_period: Optional[float] = None
    if len(fft_mag) > 1:
        k_max = int(np.argmax(fft_mag[1:])) + 1
        if fft_mag[k_max] > 1e-14 and fft_freqs[k_max] > 0.0:
            dom_period = float(1.0 / fft_freqs[k_max])

    ratios = [
        float(de_win[i] / de_win[i - 1])
        for i in range(1, len(de_win))
        if de_win[i - 1] > 1e-14 and de_win[i] > 1e-14
    ]
    emp_mu = float(math.exp(math.fsum(math.log(r) for r in ratios) / len(ratios))) if ratios else None

    names = ("dP2_frob", "dP1_frob", "docc_l2", "dvcoef_l2", "lambda_max_p1")
    channels: Dict[str, Any] = {}
    ref_sig = np.abs(np.diff(e_win))
    ref_c = ref_sig - float(np.mean(ref_sig))
    ref_norm = math.sqrt(math.fsum(float(x) * float(x) for x in ref_c))
    for row_idx, name in enumerate(names):
        sig = np.asarray(trace[row_idx, lo:hi], dtype=np.float64)
        rms = math.sqrt(math.fsum(float(x) * float(x) for x in sig) / len(sig))
        peak = float(np.max(sig))
        mean_val = float(math.fsum(float(x) for x in sig) / len(sig))
        # Align length with diff(e_win) for phase/lag cross-correlation (cycles lo+1..hi-1)
        sig_d = sig[1:]
        sc = sig_d - float(np.mean(sig_d))
        sn = math.sqrt(math.fsum(float(x) * float(x) for x in sc))
        corr0: Optional[float] = None
        best_lag: Optional[int] = None
        best_corr: Optional[float] = None
        if ref_norm > 1e-15 and sn > 1e-15:
            corr0 = float(math.fsum(float(a) * float(b) for a, b in zip(ref_c, sc)) / (ref_norm * sn))
            max_lag = min(5, len(sc) // 4)
            best_val = -2.0
            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    a_s, b_s = ref_c[lag:], sc[: len(sc) - lag]
                else:
                    a_s, b_s = ref_c[: len(ref_c) + lag], sc[-lag:]
                na = math.sqrt(math.fsum(float(x) * float(x) for x in a_s))
                nb = math.sqrt(math.fsum(float(x) * float(x) for x in b_s))
                if na > 1e-15 and nb > 1e-15:
                    c_val = float(math.fsum(float(a) * float(b) for a, b in zip(a_s, b_s)) / (na * nb))
                    if c_val > best_val:
                        best_val = c_val
                        best_lag = lag
                        best_corr = c_val
        channels[name] = {
            "mean": mean_val,
            "rms": rms,
            "max": peak,
            "final": float(sig[-1]),
            "corr_with_abs_de_lag0": corr0,
            "peak_corr_lag_cycles": best_lag,
            "peak_corr": best_corr,
        }

    return {
        "window": [lo + 1, hi],
        "available_cycles": int(n_avail),
        "window_energy_spread_ha": float(np.max(e_win) - np.min(e_win)),
        "dominant_period_cycles": dom_period,
        "empirical_contraction_mu": emp_mu,
        "channels": channels,
    }


def _run_ablation_case(
    ablation_id: str,
    basis: str,
    convergence: float,
    *,
    max_cycles: int = 1000,
    seeding: str = "unseeded",
    vdamp: Optional[float] = None,
    cdamp: Optional[float] = None,
    adaptive_damping: bool = False,
    pk5_occ_weight: bool = False,
    freeze_pk2_cycle: int = 0,
    vdamp_pk2: float = -1.0,
    reg_delta: float = -1.0,
    partitioned_ortho: bool = False,
    record_spectrum: bool = False,
) -> Dict[str, Any]:
    """Execute one controlled Stage 1 ablation case on antiparallel N2."""
    deck = build_diagnostic_deck(
        "N2",
        basis,
        seeding,
        "auto",
        max_cycles=max_cycles,
        convergence=convergence,
    )
    if vdamp is not None:
        deck.control.extra_namelist["VDAMP"] = float(vdamp)
    if cdamp is not None:
        deck.control.extra_namelist["CDAMP"] = float(cdamp)

    policy = ScfExtensionPolicy(enabled=bool(adaptive_damping))
    driver = PhatpsyDriver(quiet=True, scf_policy=policy)

    _phatpsy_core.state.reset_diag_ablations()
    try:
        _phatpsy_core.state.diag_pk5_occ_weight = bool(pk5_occ_weight)
        _phatpsy_core.state.diag_freeze_pk2_cycle = int(freeze_pk2_cycle)
        _phatpsy_core.state.diag_vdamp_pk2 = float(vdamp_pk2)
        _phatpsy_core.state.diag_reg_delta = float(reg_delta)
        _phatpsy_core.state.diag_use_partitioned_ortho = bool(partitioned_ortho)
        _phatpsy_core.state.diag_record_trace = True
        _phatpsy_core.state.reset_diag_trace()

        res = driver.run_deck(deck)
        proj_metrics = _extract_projector_metrics(res)
        n_tr, trace_arr = _phatpsy_core.state.get_diag_trace(max_cycles + 16)
        trace = np.asarray(trace_arr[:, : int(n_tr)], dtype=np.float64).copy()
    finally:
        _phatpsy_core.state.reset_diag_ablations()

    energies = [float(c["total_energy"]) for c in res.get("cycle_history", [])]
    osc = compute_oscillation_diagnostics(energies, window=20)
    dip = res.get("dipole_debye")
    if isinstance(dip, (list, tuple, np.ndarray)):
        dipole_debye = float(math.sqrt(math.fsum(float(x) * float(x) for x in dip)))
    elif dip is not None:
        dipole_debye = float(abs(dip))
    else:
        dipole_debye = 0.0

    lam_trace = trace[4, :] if trace.shape[1] > 0 else np.zeros(0)
    out: Dict[str, Any] = {
        "ablation_id": ablation_id,
        "basis": basis,
        "seeding": seeding,
        "convergence_tol": float(convergence),
        "max_cycles": int(max_cycles),
        "converged": bool(res["converged"]),
        "stop_reason": str(res["stop_reason"]),
        "cycles": int(res["cycles"]),
        "total_energy_ha": float(res["total_energy"]),
        "virial_ratio": float(res["virial_ratio"]),
        "virial_error": float(abs(float(res["virial_ratio"]) - 2.0)),
        "dipole_debye": dipole_debye,
        "oscillation": osc,
        "lambda_max_p1_final": float(max((m["lambda_max_p1"] for m in proj_metrics), default=0.0)),
        "lambda_max_p1_trace_max": float(np.max(lam_trace)) if len(lam_trace) else 0.0,
        "p2_frobenius_final": float(max((m["p2_frobenius_max"] for m in proj_metrics), default=0.0)),
    }
    if record_spectrum:
        out["late_cycle_spectrum_100_300"] = _compute_ablation_e_spectrum(
            energies, trace, start_cycle=100, end_cycle=300
        )
    return out


def run_n2_ablation_matrix(
    bases: Sequence[str] = ("DZ", "DZP"),
    *,
    max_cycles: int = 1000,
    convergence_tols: Sequence[float] = (1.0e-6, 1.0e-8),
) -> Dict[str, Any]:
    """Run the Stage 1 five-ablation causal diagnosis matrix on unseeded antiparallel N2."""
    rows: List[Dict[str, Any]] = []
    for basis in bases:
        # Baseline + Ablation E spectrum (1e-6 and 1e-8)
        for tol in convergence_tols:
            rows.append(
                _run_ablation_case(
                    "baseline_unseeded",
                    basis,
                    tol,
                    max_cycles=max_cycles,
                    record_spectrum=(tol == convergence_tols[0]),
                )
            )
        # Seeded reference (QNWVEC=T) for comparison
        for tol in convergence_tols:
            rows.append(
                _run_ablation_case(
                    "ref_seeded_sp",
                    basis,
                    tol,
                    max_cycles=max_cycles,
                    seeding="sp",
                )
            )
        # Ablation A1: w_pk5 = occ * eval
        for tol in convergence_tols:
            rows.append(
                _run_ablation_case("A1_pk5_occ_eval", basis, tol, max_cycles=max_cycles, pk5_occ_weight=True)
            )
        # Ablation A2: freeze pkpot(:,2) after cycle 20
        for tol in convergence_tols:
            rows.append(
                _run_ablation_case("A2_freeze_pk2_k20", basis, tol, max_cycles=max_cycles, freeze_pk2_cycle=20)
            )
        # Ablation A3: independent VDAMP_PK2 vs uniform VDAMP vs AdaptiveDamping (at 1e-6; plus 1e-8 if converged)
        for val in (0.5, 0.8, 0.9, 0.95):
            r = _run_ablation_case(
                f"A3_vdamp_pk2_{val}", basis, 1.0e-6, max_cycles=max_cycles, vdamp_pk2=val
            )
            rows.append(r)
            if r["converged"] and 1.0e-8 in convergence_tols:
                rows.append(
                    _run_ablation_case(
                        f"A3_vdamp_pk2_{val}", basis, 1.0e-8, max_cycles=max_cycles, vdamp_pk2=val
                    )
                )
        for val in (0.5, 0.8, 0.9, 0.95):
            r = _run_ablation_case(
                f"A3_uniform_vdamp_{val}", basis, 1.0e-6, max_cycles=max_cycles, vdamp=val
            )
            rows.append(r)
            if r["converged"] and 1.0e-8 in convergence_tols:
                rows.append(
                    _run_ablation_case(
                        f"A3_uniform_vdamp_{val}", basis, 1.0e-8, max_cycles=max_cycles, vdamp=val
                    )
                )
        r_ad = _run_ablation_case(
            "A3_adaptive_damping", basis, 1.0e-6, max_cycles=max_cycles, adaptive_damping=True
        )
        rows.append(r_ad)
        if r_ad["converged"] and 1.0e-8 in convergence_tols:
            rows.append(
                _run_ablation_case(
                    "A3_adaptive_damping", basis, 1.0e-8, max_cycles=max_cycles, adaptive_damping=True
                )
            )
        # Ablation B: pseudometric regularization cap delta_reg in {1e-3, 0.10, 0.25, 0.42}
        for delta in (1.0e-3, 0.10, 0.25, 0.42):
            r = _run_ablation_case(
                f"B_reg_delta_{delta:g}", basis, 1.0e-6, max_cycles=max_cycles, reg_delta=delta
            )
            rows.append(r)
            if r["converged"] and 1.0e-8 in convergence_tols:
                rows.append(
                    _run_ablation_case(
                        f"B_reg_delta_{delta:g}", basis, 1.0e-8, max_cycles=max_cycles, reg_delta=delta
                    )
                )
        # Ablation C: BLOOP CDAMP in {0.5, 0.8, 1.0}
        for cd in (0.5, 0.8, 1.0):
            r = _run_ablation_case(
                f"C_cdamp_{cd:g}", basis, 1.0e-6, max_cycles=max_cycles, cdamp=cd
            )
            rows.append(r)
            if r["converged"] and 1.0e-8 in convergence_tols:
                rows.append(
                    _run_ablation_case(
                        f"C_cdamp_{cd:g}", basis, 1.0e-8, max_cycles=max_cycles, cdamp=cd
                    )
                )
        # Ablation D: partitioned back-projection orthonormalization
        for tol in convergence_tols:
            rows.append(
                _run_ablation_case(
                    "D_partitioned_ortho", basis, tol, max_cycles=max_cycles, partitioned_ortho=True
                )
            )

    return {
        "tool": "diagnose_scf_diatomics",
        "mode": "ablation_n2",
        "system": "N2",
        "bond_length_bohr": float(SYSTEM_SPECS["N2"][2]),
        "max_cycles": int(max_cycles),
        "convergence_tols": [float(t) for t in convergence_tols],
        "rows": rows,
    }


def run_co_attractor_survey(
    bases: Sequence[str] = ("DZ", "DZP"),
    seedings: Sequence[str] = ("unseeded", "sp"),
    occ_modes: Sequence[str] = ("auto", "smear_1e-3", "pure_maxovl"),
    *,
    max_cycles: int = 300,
    convergence: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run the Stage 2 systematic antiparallel CO attractor survey (DZ/DZP)."""
    from phatpsy.cphf import compute_polyatomic_relaxed_gradient
    from phatpsy.gradients import compute_scf_finite_difference_gradient
    from phatpsy.two_center_integrals import ProlateGrid
    from phatpsy.vb_correction import interatomic_decomposition, occupied_spin_orbitals

    damping_specs: Sequence[Tuple[str, Optional[float], bool]] = (
        ("vdamp_0.5", 0.5, False),
        ("vdamp_0.7", 0.7, False),
        ("vdamp_0.85", 0.85, False),
        ("vdamp_0.92", 0.92, False),
        ("adaptive", None, True),
    )

    rows: List[Dict[str, Any]] = []
    basin_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for basis in bases:
        for seeding in seedings:
            for occ_mode in occ_modes:
                for damp_label, vdamp_val, use_adaptive in damping_specs:
                    deck = build_diagnostic_deck(
                        "CO",
                        basis,
                        seeding,
                        occ_mode,
                        max_cycles=max_cycles,
                        convergence=convergence,
                    )
                    if vdamp_val is not None:
                        deck.control.extra_namelist["VDAMP"] = float(vdamp_val)
                    driver = PhatpsyDriver(
                        quiet=True,
                        scf_policy=ScfExtensionPolicy(enabled=bool(use_adaptive)),
                    )
                    res = driver.run_deck(deck)

                    energies = [float(c["total_energy"]) for c in res.get("cycle_history", [])]
                    osc = compute_oscillation_diagnostics(energies, window=20)
                    atoms = list(res["embedded_atoms"].values())

                    atom_spins: List[Dict[str, Any]] = []
                    max_frac_dev = 0.0
                    min_occ = 1.0
                    for a in atoms:
                        na_el = math.fsum(float(o.get("occ_alpha", 0.0)) for o in a.orbitals)
                        nb_el = math.fsum(float(o.get("occ_beta", 0.0)) for o in a.orbitals)
                        for o in a.orbitals:
                            for key in ("occ_alpha", "occ_beta"):
                                val = float(o.get(key, 0.0))
                                min_occ = min(min_occ, val)
                                max_frac_dev = max(max_frac_dev, abs(val - round(val)))
                        atom_spins.append(
                            {
                                "element": str(a.element),
                                "n_alpha": float(na_el),
                                "n_beta": float(nb_el),
                                "net_charge": float(a.net_charge),
                            }
                        )

                    # Total molecular dipole (a.u.): sum_A (q_A * R_A + mu_atom_A), converted to Debye
                    coords = np.asarray(res["atom_coordinates"], dtype=np.float64)
                    z_c = float(coords[2, 0])
                    z_o = float(coords[2, 1])
                    atom_dips = np.asarray(res.get("atom_dipoles", np.zeros((3, len(atoms)))), dtype=np.float64)
                    dip_au = np.zeros(3, dtype=np.float64)
                    for idx_a, a in enumerate(atoms):
                        dip_au += float(a.net_charge) * coords[:, idx_a] + atom_dips[:, idx_a]
                    AU_TO_DEBYE = 2.541746473
                    dip_vec = dip_au * AU_TO_DEBYE
                    dip_z = float(dip_vec[2])
                    dip_mag = float(math.sqrt(math.fsum(float(x) * float(x) for x in dip_vec)))
                    # Dipole vector points from negative to positive charge:
                    # if z_o > z_c and dip_z > 0 -> C(delta-) O(delta+)
                    if dip_mag < 1e-6:
                        polarity = "neutral"
                    elif (z_o - z_c) * dip_z > 0.0:
                        polarity = "C-O+"
                    else:
                        polarity = "C+O-"

                    e_phat = float(res["total_energy"])
                    vt = float(res["virial_ratio"])
                    row: Dict[str, Any] = {
                        "case_id": f"CO_{basis}_{seeding}_{occ_mode}_{damp_label}",
                        "basis": basis,
                        "seeding": seeding,
                        "occ_mode": occ_mode,
                        "damping": damp_label,
                        "converged": bool(res["converged"]),
                        "stop_reason": str(res["stop_reason"]),
                        "cycles": int(res["cycles"]),
                        "total_energy_ha": e_phat,
                        "virial_ratio": vt,
                        "virial_error": float(abs(vt - 2.0)),
                        "dipole_debye": dip_mag,
                        "dipole_z_debye": dip_z,
                        "dipole_polarity": polarity,
                        "max_occ_frac_dev": float(max_frac_dev),
                        "min_occ": float(min_occ),
                        "atoms": atom_spins,
                        "last_window_spread_ha": float(osc["last_window_spread_ha"]),
                    }

                    # For converged basins, compute exact E_det and CPHF parity (cached by unique basin)
                    if bool(res["converged"]):
                        bkey = (basis, seeding, int(round(e_phat * 1e4)))
                        if bkey not in basin_cache:
                            det_info: Dict[str, Any] = {}
                            try:
                                sos = occupied_spin_orbitals(res)
                                z_arr = np.asarray(res["atom_charges"])[0]
                                grid = ProlateGrid(coords[:, 0], coords[:, 1], zeta_min=0.6, n_eta=64)
                                dec = interatomic_decomposition(grid, sos, float(z_arr[0]), float(z_arr[1]))
                                e_det = float(dec["E_det"])
                                det_info["e_det_ha"] = e_det
                                det_info["non_variational_gap_ha"] = float(e_phat - e_det)
                            except Exception as exc:
                                det_info["e_det_error"] = f"{type(exc).__name__}: {exc}"

                            # CPHF gradient parity at tight convergence=1e-10 on explicit 2-atom deck
                            try:
                                deck_g = build_diagnostic_deck(
                                    "CO",
                                    basis,
                                    seeding,
                                    occ_mode,
                                    max_cycles=max_cycles,
                                    convergence=1.0e-10,
                                )
                                if vdamp_val is not None:
                                    deck_g.control.extra_namelist["VDAMP"] = float(vdamp_val)
                                st_g = driver.run_deck(deck_g)
                                if bool(st_g["converged"]):
                                    g_rel = compute_polyatomic_relaxed_gradient(st_g, deck_g)
                                    g_fd = compute_scf_finite_difference_gradient(driver, deck_g, step_size=1.0e-4)
                                    det_info["cphf_max_err_ha_bohr"] = float(np.max(np.abs(g_rel - g_fd)))
                                else:
                                    det_info["cphf_max_err_ha_bohr"] = None
                            except Exception as exc:
                                det_info["cphf_error"] = f"{type(exc).__name__}: {exc}"
                            basin_cache[bkey] = det_info
                        row.update(basin_cache[bkey])

                    rows.append(row)

    return {
        "tool": "diagnose_scf_diatomics",
        "mode": "co_attractor_survey",
        "system": "CO",
        "bond_length_bohr": float(SYSTEM_SPECS["CO"][2]),
        "max_cycles": int(max_cycles),
        "convergence_tol": float(convergence),
        "rows": rows,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled legacy phatpsy_scf diagnostic sweeps on N2 and CO."
    )
    parser.add_argument("--systems", nargs="+", default=["N2", "CO"], choices=["N2", "CO"])
    parser.add_argument("--bases", nargs="+", default=["DZ", "DZP"], choices=["SZ", "DZ", "DZP"])
    parser.add_argument("--seedings", nargs="+", default=["unseeded", "sp"], choices=["unseeded", "sp"])
    parser.add_argument(
        "--occ-modes",
        nargs="+",
        default=["auto", "smear_1e-3", "pure_maxovl"],
        choices=["auto", "smear_1e-3", "pure_maxovl"],
    )
    parser.add_argument("--max-cycles", type=int, default=200)
    parser.add_argument("--convergence", type=float, default=1.0e-6)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast 2-case seeded/smearing reproducibility subset (N2 DZ sp auto, CO DZ sp smear_1e-3)",
    )
    parser.add_argument(
        "--ablation-n2",
        action="store_true",
        help="Run the Stage 1 five-ablation causal diagnosis matrix on unseeded antiparallel N2 (DZ and DZP)",
    )
    parser.add_argument(
        "--co-survey",
        action="store_true",
        help="Run the Stage 2 systematic antiparallel CO attractor survey (DZ and DZP)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output JSON file path")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.co_survey:
        max_cyc = args.max_cycles if args.max_cycles != 200 else 300
        report = run_co_attractor_survey(
            bases=tuple(args.bases),
            seedings=tuple(args.seedings),
            occ_modes=tuple(args.occ_modes),
            max_cycles=max_cyc,
            convergence=args.convergence,
        )
        serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        for r in report["rows"]:
            ed = f"{r['e_det_ha']:11.6f}" if "e_det_ha" in r else "        N/A"
            cg = f"{r['cphf_max_err_ha_bohr']:.2e}" if r.get("cphf_max_err_ha_bohr") is not None else "     N/A"
            print(
                f"{r['case_id']:38s} | conv={str(r['converged']):5s} cyc={r['cycles']:3d} | "
                f"E={r['total_energy_ha']:11.6f} | E_det={ed} | -V/T={r['virial_ratio']:.4f} | "
                f"mu={r['dipole_debye']:.3f}D ({r['dipole_polarity']:4s}) | frac={r['max_occ_frac_dev']:.2e} | cphf={cg}"
            )
        return 0
    if args.ablation_n2:
        max_cyc = args.max_cycles if args.max_cycles != 200 else 1000
        report = run_n2_ablation_matrix(
            bases=tuple(args.bases),
            max_cycles=max_cyc,
            convergence_tols=(1.0e-6, 1.0e-8),
        )
        serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        for r in report["rows"]:
            osc = r["oscillation"]
            print(
                f"{r['basis']:3s} | {r['ablation_id']:24s} | tol={r['convergence_tol']:.0e} | "
                f"conv={str(r['converged']):5s} | cyc={r['cycles']:4d} | E={r['total_energy_ha']:12.6f} | "
                f"-V/T={r['virial_ratio']:.4f} | spread20={osc['last_window_spread_ha']:.2e} | "
                f"lamP1={r['lambda_max_p1_final']:.4f}"
            )
        return 0
    if args.quick:
        report = {
            "tool": "diagnose_scf_diatomics",
            "max_cycles": int(args.max_cycles),
            "convergence_tol": float(args.convergence),
            "cases": [
                run_single_case("N2", "DZ", "sp", "auto", max_cycles=args.max_cycles, convergence=args.convergence),
                run_single_case("CO", "DZ", "sp", "smear_1e-3", max_cycles=args.max_cycles, convergence=args.convergence),
            ],
        }
    else:
        report = run_sweep(
            systems=args.systems,
            bases=args.bases,
            seedings=args.seedings,
            occ_modes=args.occ_modes,
            max_cycles=args.max_cycles,
            convergence=args.convergence,
        )

    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")

    for c in report["cases"]:
        osc = c["oscillation"]
        lam_max = max((m["lambda_max_p1"] for m in c["projector_metrics"]), default=0.0)
        p2_max = max((m["p2_frobenius_max"] for m in c["projector_metrics"]), default=0.0)
        print(
            f"{c['case_id']:28s} | conv={str(c['converged']):5s} | cyc={c['cycles']:3d} | "
            f"E={c['total_energy_ha']:12.6f} | -V/T={c['virial_ratio']:.4f} | "
            f"spread20={osc['last_window_spread_ha']:.2e} | lamP1={lam_max:.4f} | ||P2||={p2_max:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
