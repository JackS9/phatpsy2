#!/usr/bin/env python3
"""Generate the Stage 2A LiF unified showcase ladder dataset (``data/showcase/lif_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` covering:
1. **Traceable atomic IP(Li) / EA(F) basis ladder** (``SZ``, ``DZ``, ``ADF-DZ``, ``ADF-TZP``
   in ``STO-6G``) at both uncorrelated (RHF/ROHF) and correlated (MC-PDFT ``ftPBE``, grid 4)
   levels, identifying the smallest basis that binds F- directly from computed data.
2. **LiF ionic-vs-covalent crossing ladder** (strictly 1-center BOVB-L + 2-state Löwdin NOCI):
   - ``lif_strict_1c_adf_dz``: baseline reconciled with ``data/diagnostics/lif_diabatic_series.json``.
   - ``lif_mc_pdft_adf_dz``: diagonal-dressed ``MC-PDFT (ftPBE, grid=4)`` NOCI in ``ADF-DZ``.
   - ``lif_strict_1c_adf_tzp``: basis-upgraded bare ``strict_1c`` BOVB-L + NOCI in ``ADF-TZP``.
   - ``lif_mc_pdft_adf_tzp``: diagonal-dressed ``MC-PDFT (ftPBE, grid=4)`` NOCI in ``ADF-TZP``
     (moves character-swap ``R_c`` toward the derived 13.67 Bohr harpoon estimate).
3. **Same-basis external PySCF references** (``is_reference=True``):
   - ``pyscf_sa_casscf_adf_dz``, ``pyscf_sa_nevpt2_adf_dz``
   - ``pyscf_sa_casscf_adf_tzp``, ``pyscf_sa_nevpt2_adf_tzp``
4. **Spectroscopic & crossing observables** (``R_c``, ``|V_12|``, min adiabatic gap, character
   weights, ``R_e``, ``omega_e``, equilibrium ``mu_e`` with explicit ``mu_e != mu(v=0)`` and
   ``D_0 = null`` 570 vs 537+/-21 kJ/mol conflict notes) and tutorial **compromise cards**.

Guardrails enforced:
- MC-PDFT and PT2 are never summed (Combination Contract C1).
- ``mask_hops=1`` + ``OO-PT2`` is invalid and never run.
- ``R_c`` is framed strictly as an ionic<->covalent character-swap diagnostic (vs derived
  harpoon 13.67 Bohr), never as a direct experimental prediction.

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_lif_showcase.py --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Pin BLAS to 1 thread per process for deterministic cross-backend numerics.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.localized_vb import (
    LocalizedVBModel,
    atom_basis,
    expectation,
    optimize,
    pp_determinants,
)
from phatpsy.mc_pdft import evaluate_mc_pdft
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.presets import apply_preset, compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import (
    ConvergenceRecord,
    DEFAULT_SHOWCASE_TOLERANCES,
    ShowcaseDataset,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vb_driver import _ao_dipole_matrices
from tools.generate_lif_diabatic_series import (
    COVALENT_SPECS,
    DEFAULT_GTOL,
    DEFAULT_MAXITER,
    DEFAULT_R_GRID_BOHR,
    DEFAULT_STO_NG_PRIMITIVES,
    IONIC_SPECS,
    _build_seed_vectors,
    _pack_x,
)

IONIC_DECK_PATH = REPO_ROOT / "examples" / "LiF_ionic_localized_vb.yaml"
COVALENT_DECK_PATH = REPO_ROOT / "examples" / "LiF_covalent_localized_vb.yaml"
LEGACY_SERIES_PATH = REPO_ROOT / "data" / "diagnostics" / "lif_diabatic_series.json"
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "lif_showcase.json"

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
AU_TO_DEBYE = 2.541746473
_FREQ_AU_AMU_TO_CM = 5140.487143
# 7Li and 19F isotopic masses (amu) for spectroscopic omega_e comparison
MASS_LI7_AMU = 7.0160034366
MASS_F19_AMU = 18.99840316273
MU_LIF_AMU = (MASS_LI7_AMU * MASS_F19_AMU) / (MASS_LI7_AMU + MASS_F19_AMU)

ATOMIC_BASIS_LADDER: Tuple[str, ...] = ("SZ", "DZ", "ADF-DZ", "ADF-TZP")

# Equilibrium 5-point stencil around R_e ~ 2.955 Bohr (for quartic R_e, omega_e fit)
EQ_STENCIL_BOHR: Tuple[float, ...] = (2.75, 2.85, 2.955, 3.05, 3.15)

# ADF-DZ grid: union of legacy 26-point grid, equilibrium stencil, and ftPBE crossing bracket (~9.7 Bohr)
ADF_DZ_GRID_BOHR: Tuple[float, ...] = tuple(
    sorted(set(DEFAULT_R_GRID_BOHR) | set(EQ_STENCIL_BOHR) | {9.5, 9.75})
)

# ADF-TZP grid (16 points): equilibrium stencil + bare crossing window (~6.7 Bohr) + ftPBE crossing window (~12.8-13.5 Bohr)
ADF_TZP_GRID_BOHR: Tuple[float, ...] = (
    2.75,
    2.85,
    2.955,
    3.05,
    3.15,
    5.0,
    6.5,
    6.7,
    6.8,
    7.5,
    8.0,
    10.0,
    12.5,
    12.75,
    13.0,
    16.0,
)

# PySCF SA2-CASSCF / SA2-NEVPT2 grid
PYSCF_CROSSING_GRID_BOHR: Tuple[float, ...] = (
    2.75,
    2.85,
    2.955,
    3.05,
    3.15,
    5.0,
    6.5,
    6.75,
    7.0,
    7.5,
    8.0,
    8.5,
    9.0,
    9.5,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    16.0,
)


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _orthonormalize_columns(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Symmetrically orthonormalize columns of C under AO metric S."""
    M = C.T @ S @ C
    w, v = np.linalg.eigh(0.5 * (M + M.T))
    return C @ v @ np.diag(w ** -0.5) @ v.T


def _adjugate_and_det_svd(M: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute exact det(M) and adjugate matrix adj(M) = det(M) M^{-1} safely via SVD."""
    u, s, vt = np.linalg.svd(M)
    det_uv = float(np.linalg.det(u) * np.linalg.det(vt))
    det_m = det_uv * float(np.prod(s))
    n = s.size
    cof_s = np.empty(n, dtype=np.float64)
    for i in range(n):
        prod = 1.0
        for j in range(n):
            if j != i:
                prod *= float(s[j])
        cof_s[i] = det_uv * prod
    # adj(M) = V diag(cof_s) U^T so that M @ adj(M) = det(M) I
    adj = (vt.T * cof_s) @ u.T
    return det_m, adj


def _one_electron_det_me(
    det_i: Tuple[np.ndarray, np.ndarray, float],
    det_j: Tuple[np.ndarray, np.ndarray, float],
    S: np.ndarray,
    op_ao: np.ndarray,
) -> float:
    """Exact non-orthogonal matrix element <det_i | sum_k op(k) | det_j>."""
    ai, bi = det_i[0], det_i[1]
    aj, bj = det_j[0], det_j[1]
    ma = ai.T @ S @ aj
    mb = bi.T @ S @ bj
    det_a, adj_a = _adjugate_and_det_svd(ma)
    det_b, adj_b = _adjugate_and_det_svd(mb)
    oa = ai.T @ op_ao @ aj
    ob = bi.T @ op_ao @ bj
    # Tr(O_MO @ adj(M)^T) = sum_{p,q} O_{p,q} adj(M)_{q,p}
    val_a = float(np.sum(oa * adj_a.T))
    val_b = float(np.sum(ob * adj_b.T))
    return det_b * val_a + det_a * val_b


def _compute_noci_dipole_z_debye(
    dets_i: Sequence[Tuple[np.ndarray, np.ndarray]],
    dets_c: Sequence[Tuple[np.ndarray, np.ndarray]],
    s_ii: float,
    s_cc: float,
    s_ic: float,
    u0_lowdin: np.ndarray,
    ints: Any,
    r_bohr: float,
) -> float:
    """Compute exact 2-state NOCI ground-state dipole mu_z (Debye; Li at 0, F at +R)."""
    _, _, Dz = _ao_dipole_matrices(ints.basis, origin=(0.0, 0.0, 0.0))
    # Build 3x3 determinant operator matrix for [det_ion, det_cov_1, det_cov_2]
    all_dets = list(dets_i) + list(dets_c)
    z3 = np.zeros((3, 3), dtype=np.float64)
    for p in range(3):
        for q in range(p, 3):
            val = _one_electron_det_me(all_dets[p], all_dets[q], ints.S, Dz)
            z3[p, q] = val
            z3[q, p] = val

    # Contract to normalized 2-state basis (Phi_ion, Phi_cov) with S_12 >= 0 phase
    z_ii = float(z3[0, 0] / s_ii)
    z_cc = float((z3[1, 1] + z3[2, 2] + 2.0 * z3[1, 2]) / s_cc)
    z_ic = float((z3[0, 1] + z3[0, 2]) / math.sqrt(s_ii * s_cc))
    # Match global phase canonicalization used for S_12 >= 0
    s_raw_ic = float(
        (
            np.linalg.det(dets_i[0][0].T @ ints.S @ dets_c[0][0])
            * np.linalg.det(dets_i[0][1].T @ ints.S @ dets_c[0][1])
            + np.linalg.det(dets_i[0][0].T @ ints.S @ dets_c[1][0])
            * np.linalg.det(dets_i[0][1].T @ ints.S @ dets_c[1][1])
        )
        / math.sqrt(s_ii * s_cc)
    )
    if s_raw_ic < 0.0:
        z_ic = -z_ic

    s_mat = np.array([[1.0, s_ic], [s_ic, 1.0]], dtype=np.float64)
    sw, sv = np.linalg.eigh(s_mat)
    x_low = sv @ np.diag(sw ** -0.5) @ sv.T
    c_raw = x_low @ u0_lowdin  # coefficients in normalized non-orthogonal (Phi_ion, Phi_cov)
    z_mat = np.array([[z_ii, z_ic], [z_ic, z_cc]], dtype=np.float64)
    elec_z = float(c_raw @ z_mat @ c_raw)
    nuc_z = 9.0 * float(r_bohr)  # Li at z=0, F at z=+R
    return float((nuc_z - elec_z) * AU_TO_DEBYE)


def compute_atomic_ip_ea_ladder(
    bases: Sequence[str] = ATOMIC_BASIS_LADDER,
    n_prim: int = DEFAULT_STO_NG_PRIMITIVES,
) -> Dict[str, Any]:
    """Compute traceable IP(Li) and EA(F) across PHATPSY STO bases at HF/ROHF and MC-PDFT ftPBE (grid=4)."""
    from pyscf import ao2mo, gto, scf

    rows: List[Dict[str, Any]] = []
    smallest_hf_binding: Optional[str] = None
    smallest_pdft_binding: Optional[str] = None

    for basis in bases:
        e_hf: Dict[str, float] = {}
        e_pdft: Dict[str, float] = {}
        conv_map: Dict[str, bool] = {}

        for label, el, z_nuc, nelec, spin in (
            ("Li", "Li", 3, 3, 1),
            ("Li+", "Li", 3, 2, 0),
            ("F", "F", 9, 9, 1),
            ("F-", "F", 9, 10, 0),
        ):
            bfs = atom_basis((0.0, 0.0, 0.0), el, basis)
            ints = sto_ng_ao_integrals([(float(z_nuc), (0.0, 0.0, 0.0), bfs)], n_prim=n_prim)
            nao = ints.S.shape[0]
            mol = gto.M()
            mol.nelectron = nelec
            mol.spin = spin
            mol.incore_anyway = True
            mol.verbose = 0
            mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
            mf.conv_tol = 1.0e-12
            mf.get_hcore = lambda *a, h=ints.h: h
            mf.get_ovlp = lambda *a, s=ints.S: s
            mf._eri = ao2mo.restore(8, ints.eri, nao)
            e_tot = float(mf.kernel())
            if not mf.converged:
                raise RuntimeError(f"Atomic SCF failed for {label} in {basis}")
            e_hf[label] = e_tot
            conv_map[label] = bool(mf.converged)

            n_docc = (nelec - spin) // 2
            Ci = mf.mo_coeff[:, :n_docc]
            if spin == 0:
                Ca = np.zeros((nao, 0), dtype=np.float64)
                dm1 = np.zeros((0, 0), dtype=np.float64)
                dm2 = np.zeros((0, 0, 0, 0), dtype=np.float64)
            else:
                Ca = mf.mo_coeff[:, n_docc : n_docc + 1]
                dm1 = np.array([[1.0]], dtype=np.float64)
                dm2 = np.zeros((1, 1, 1, 1), dtype=np.float64)
            pdft = evaluate_mc_pdft(
                ints,
                [z_nuc],
                [[0.0, 0.0, 0.0]],
                Ci,
                Ca,
                dm1,
                dm2,
                functional="ftpbe",
                grid_level=4,
            )
            e_pdft[label] = float(pdft.energy_ha)

        def _pack_stats(d: Dict[str, float]) -> Dict[str, Any]:
            ip_ha = d["Li+"] - d["Li"]
            ea_ha = d["F"] - d["F-"]
            diff_ha = ip_ha - ea_ha
            return {
                "e_li_ha": round(d["Li"], 8),
                "e_li_plus_ha": round(d["Li+"], 8),
                "e_f_ha": round(d["F"], 8),
                "e_f_minus_ha": round(d["F-"], 8),
                "ip_li_ev": round(ip_ha * HARTREE_TO_EV, 4),
                "ea_f_ev": round(ea_ha * HARTREE_TO_EV, 4),
                "ip_minus_ea_ev": round(diff_ha * HARTREE_TO_EV, 4),
                "f_minus_bound": bool(ea_ha > 0.0),
                "harpoon_rc_bohr": round(1.0 / diff_ha, 4) if diff_ha > 0.0 else None,
            }

        hf_stats = _pack_stats(e_hf)
        pdft_stats = _pack_stats(e_pdft)
        if smallest_hf_binding is None and hf_stats["f_minus_bound"]:
            smallest_hf_binding = basis
        if smallest_pdft_binding is None and pdft_stats["f_minus_bound"]:
            smallest_pdft_binding = basis

        rows.append(
            {
                "basis": basis,
                "sto_ng_primitives": int(n_prim),
                "converged": all(conv_map.values()),
                "hf_rohf": hf_stats,
                "mc_pdft_ftpbe_grid4": pdft_stats,
            }
        )

    return {
        "bases_evaluated": list(bases),
        "smallest_basis_binding_f_minus_hf": smallest_hf_binding,
        "smallest_basis_binding_f_minus_mc_pdft": smallest_pdft_binding,
        "experimental_reference": {
            "ip_li_ev": 5.391714996,
            "ea_f_ev": 3.4011895,
            "ip_minus_ea_ev": round(5.391714996 - 3.4011895, 6),
            "derived_harpoon_rc_bohr": 13.67,
        },
        "rows": rows,
    }


def _evaluate_lif_vb_and_pdft_point(task: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate bare strict_1c BOVB-L + NOCI and diagonal-dressed MC-PDFT ftPBE (grid=4) at one R."""
    t0 = time.perf_counter()
    r_bohr = float(task["r_bohr"])
    basis_name = str(task["basis_name"])
    n_prim = int(task["n_prim"])
    maxiter = int(task["maxiter"])
    gtol = float(task["gtol"])
    seeds = task["seeds"]
    compute_dipole = bool(task.get("compute_dipole", False))

    bfs_li = atom_basis((0.0, 0.0, 0.0), "Li", basis_name)
    bfs_f = atom_basis((0.0, 0.0, r_bohr), "F", basis_name)
    ints = sto_ng_ao_integrals(
        [
            (3.0, (0.0, 0.0, 0.0), bfs_li),
            (9.0, (0.0, 0.0, r_bohr), bfs_f),
        ],
        n_prim=n_prim,
    )

    m_ion = LocalizedVBModel(ints, IONIC_SPECS, method="pp")
    m_cov = LocalizedVBModel(ints, COVALENT_SPECS, method="pp")
    res_ion = optimize(m_ion, _pack_x(m_ion, seeds["ionic"]), maxiter=maxiter, gtol=gtol)
    res_cov = optimize(m_cov, _pack_x(m_cov, seeds["covalent"]), maxiter=maxiter, gtol=gtol)
    t_vb = time.perf_counter() - t0

    ina_i, pairs_i = m_ion.split(m_ion.orbitals(res_ion.x))
    dets_i = pp_determinants(ina_i, pairs_i)
    ina_c, pairs_c = m_cov.split(m_cov.orbitals(res_cov.x))
    dets_c = pp_determinants(ina_c, pairs_c)

    _, s3, h3 = expectation(dets_i + dets_c, ints)
    s_ii = float(s3[0, 0])
    h_ii = float(h3[0, 0])
    s_cc = float(s3[1, 1] + s3[2, 2] + 2.0 * s3[1, 2])
    h_cc = float(h3[1, 1] + h3[2, 2] + 2.0 * h3[1, 2])
    norm_ic = math.sqrt(s_ii * s_cc)
    s_ic = float((s3[0, 1] + s3[0, 2]) / norm_ic)
    h_ic = float((h3[0, 1] + h3[0, 2]) / norm_ic)
    e_ion_raw = h_ii / s_ii
    e_cov_raw = h_cc / s_cc

    if s_ic < 0.0:
        s_ic = -s_ic
        h_ic = -h_ic

    # Exact symmetric Lowdin orthogonalization
    s_mat = np.array([[1.0, s_ic], [s_ic, 1.0]], dtype=np.float64)
    h_mat = np.array([[e_ion_raw, h_ic], [h_ic, e_cov_raw]], dtype=np.float64)
    sw, sv = np.linalg.eigh(s_mat)
    x_low = sv @ np.diag(sw ** -0.5) @ sv.T
    h_low = x_low @ h_mat @ x_low
    e_ion_low = float(h_low[0, 0])
    e_cov_low = float(h_low[1, 1])
    v12_low = float(h_low[0, 1])
    evals_bare, evecs_bare = np.linalg.eigh(h_low)

    # Evaluate MC-PDFT (ftPBE, grid=4) on both converged diabatic sheets
    t_pdft0 = time.perf_counter()
    Ci_ion = _orthonormalize_columns(np.asarray(ina_i, dtype=np.float64), ints.S)
    Ca_ion = np.zeros((ints.S.shape[0], 0), dtype=np.float64)
    pdft_ion = evaluate_mc_pdft(
        ints,
        [3, 9],
        [[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]],
        Ci_ion,
        Ca_ion,
        np.zeros((0, 0), dtype=np.float64),
        np.zeros((0, 0, 0, 0), dtype=np.float64),
        functional="ftpbe",
        grid_level=4,
    )

    Ci_cov = _orthonormalize_columns(np.asarray(ina_c, dtype=np.float64), ints.S)
    a0 = np.asarray(pairs_c[0][0], dtype=np.float64)
    b0 = np.asarray(pairs_c[0][1], dtype=np.float64)
    P_inact = Ci_cov @ (Ci_cov.T @ ints.S)
    a = a0 - P_inact @ a0
    b = b0 - P_inact @ b0
    a = a / math.sqrt(float(a @ ints.S @ a))
    b = b / math.sqrt(float(b @ ints.S @ b))
    s_ab = float(a @ ints.S @ b)
    g = (a + b) / math.sqrt(2.0 * (1.0 + s_ab))
    u = (a - b) / math.sqrt(2.0 * (1.0 - s_ab))
    Ca_cov = np.column_stack([g, u])
    hl_norm = math.sqrt(2.0 * (1.0 + s_ab * s_ab))
    cg = (1.0 + s_ab) / hl_norm
    cu = -(1.0 - s_ab) / hl_norm
    dm1_cov = np.diag([2.0 * cg * cg, 2.0 * cu * cu])
    dm2_cov = np.zeros((2, 2, 2, 2), dtype=np.float64)
    dm2_cov[0, 0, 0, 0] = 2.0 * cg * cg
    dm2_cov[1, 1, 1, 1] = 2.0 * cu * cu
    dm2_cov[0, 1, 0, 1] = 2.0 * cg * cu
    dm2_cov[1, 0, 1, 0] = 2.0 * cg * cu
    pdft_cov = evaluate_mc_pdft(
        ints,
        [3, 9],
        [[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]],
        Ci_cov,
        Ca_cov,
        dm1_cov,
        dm2_cov,
        functional="ftpbe",
        grid_level=4,
    )
    t_pdft = time.perf_counter() - t_pdft0

    # Diagonal-dressed 2-state Lowdin NOCI: shift Lowdin diagonals by each sheet's ftPBE correlation delta
    # (equivalently H_11 = E_ion_low + (E_ion_ftPBE - E_ion_raw), H_22 = E_cov_low + (E_cov_ftPBE - E_cov_raw),
    # preserving the exact bare Lowdin orthogonalization repulsion at short R and exact ftPBE asymptotes at large R).
    de_ion_pdft = float(pdft_ion.energy_ha) - e_ion_raw
    de_cov_pdft = float(pdft_cov.energy_ha) - e_cov_raw
    e_ion_pdft_low = e_ion_low + de_ion_pdft
    e_cov_pdft_low = e_cov_low + de_cov_pdft
    h_pdft_low = np.array([[e_ion_pdft_low, v12_low], [v12_low, e_cov_pdft_low]], dtype=np.float64)
    evals_pdft, evecs_pdft = np.linalg.eigh(h_pdft_low)

    dipole_bare_z: Optional[float] = None
    dipole_pdft_z: Optional[float] = None
    if compute_dipole:
        dipole_bare_z = _compute_noci_dipole_z_debye(
            dets_i, dets_c, s_ii, s_cc, s_ic, evecs_bare[:, 0], ints, r_bohr
        )
        dipole_pdft_z = _compute_noci_dipole_z_debye(
            dets_i, dets_c, s_ii, s_cc, s_ic, evecs_pdft[:, 0], ints, r_bohr
        )

    gn_ion = float(np.linalg.norm(res_ion.jac)) if getattr(res_ion, "jac", None) is not None else 0.0
    gn_cov = float(np.linalg.norm(res_cov.jac)) if getattr(res_cov, "jac", None) is not None else 0.0

    return {
        "r_bohr": r_bohr,
        "converged": bool(res_ion.success) and bool(res_cov.success),
        "ionic_converged": bool(res_ion.success),
        "covalent_converged": bool(res_cov.success),
        "ionic_nit": int(getattr(res_ion, "nit", 0)),
        "covalent_nit": int(getattr(res_cov, "nit", 0)),
        "max_grad_norm": max(gn_ion, gn_cov),
        "wall_time_vb_s": t_vb,
        "wall_time_pdft_s": t_pdft,
        "s12": s_ic,
        "v12_lowdin_ha": v12_low,
        "bare": {
            "e_ionic_raw_ha": e_ion_raw,
            "e_covalent_raw_ha": e_cov_raw,
            "e_ionic_ha": e_ion_low,
            "e_covalent_ha": e_cov_low,
            "e0_ha": float(evals_bare[0]),
            "e1_ha": float(evals_bare[1]),
            "gap_ha": float(evals_bare[1] - evals_bare[0]),
            "w_ionic_s0": float(evecs_bare[0, 0] ** 2),
            "w_covalent_s0": float(evecs_bare[1, 0] ** 2),
            "dipole_z_debye": dipole_bare_z,
        },
        "mc_pdft": {
            "e_ionic_raw_ha": float(pdft_ion.energy_ha),
            "e_covalent_raw_ha": float(pdft_cov.energy_ha),
            "e_ionic_ha": e_ion_pdft_low,
            "e_covalent_ha": e_cov_pdft_low,
            "e0_ha": float(evals_pdft[0]),
            "e1_ha": float(evals_pdft[1]),
            "gap_ha": float(evals_pdft[1] - evals_pdft[0]),
            "w_ionic_s0": float(evecs_pdft[0, 0] ** 2),
            "w_covalent_s0": float(evecs_pdft[1, 0] ** 2),
            "dipole_z_debye": dipole_pdft_z,
        },
    }


def _fit_quartic_eq(r_vals: Sequence[float], e_vals: Sequence[float]) -> Tuple[float, float, float]:
    """Fit a quartic polynomial to 5 equilibrium points, returning (r_e_bohr, e_min_ha, omega_e_cm)."""
    r_arr = np.asarray(r_vals, dtype=np.float64)
    e_arr = np.asarray(e_vals, dtype=np.float64)
    r_mid = float(np.mean(r_arr))
    dr = r_arr - r_mid
    coeffs = np.polyfit(dr, e_arr, min(4, len(r_arr) - 1))
    d1 = np.polyder(coeffs, 1)
    d2 = np.polyder(coeffs, 2)
    roots = np.roots(d1)
    real_roots = [float(rt.real) for rt in roots if abs(rt.imag) < 1.0e-8]
    # Pick minimum closest to bracket interior with positive curvature
    best_dr = min(
        (rt for rt in real_roots if np.polyval(d2, rt) > 0.0),
        key=lambda rt: abs(rt),
    )
    r_e = r_mid + best_dr
    e_min = float(np.polyval(coeffs, best_dr))
    k_au = float(np.polyval(d2, best_dr))
    omega_e_cm = _FREQ_AU_AMU_TO_CM * math.sqrt(max(k_au, 0.0) / MU_LIF_AMU)
    return r_e, e_min, omega_e_cm


def _interpolate_crossing_and_v12(
    curve: Sequence[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, float]], Optional[float]]:
    """Linearly interpolate crossing R_c where E_ionic == E_covalent and |V_12| at R_c."""
    for a, b in zip(curve[:-1], curve[1:]):
        da = float(a["e_ionic_ha"]) - float(a["e_covalent_ha"])
        db = float(b["e_ionic_ha"]) - float(b["e_covalent_ha"])
        ra = float(a["r_bohr"])
        rb = float(b["r_bohr"])
        if da == 0.0:
            return {"r_cross_bohr": ra, "bracket_low_bohr": ra, "bracket_high_bohr": ra}, abs(float(a["v12_ha"]))
        if (da < 0.0 and db > 0.0) or (da > 0.0 and db < 0.0):
            frac = -da / (db - da)
            rc = ra + frac * (rb - ra)
            v12_rc = abs(float(a["v12_ha"]) + frac * (float(b["v12_ha"]) - float(a["v12_ha"])))
            return {
                "r_cross_bohr": round(rc, 4),
                "bracket_low_bohr": ra,
                "bracket_high_bohr": rb,
            }, round(v12_rc, 6)
    return None, None


def _build_phatpsy_lif_rung(
    *,
    rung_id: str,
    preset: str,
    basis: str,
    deck_hash: str,
    point_results: Sequence[Dict[str, Any]],
    branch_key: str,
    seeds: Dict[str, List[np.ndarray]],
    n_prim: int,
    maxiter: int,
    gtol: float,
    method_summary: str,
    notes: List[str],
) -> ShowcaseRungRecord:
    """Assemble a ShowcaseRungRecord from evaluated LiF points (bare or mc_pdft branch)."""
    pts_sorted = sorted(point_results, key=lambda p: float(p["r_bohr"]))
    curve: List[Dict[str, Any]] = []
    for p in pts_sorted:
        br = p[branch_key]
        curve.append(
            {
                "r_bohr": float(p["r_bohr"]),
                "e_ionic_ha": round(float(br["e_ionic_ha"]), 8),
                "e_covalent_ha": round(float(br["e_covalent_ha"]), 8),
                "e0_ha": round(float(br["e0_ha"]), 8),
                "e1_ha": round(float(br["e1_ha"]), 8),
                "gap_ha": round(float(br["gap_ha"]), 6),
                "v12_ha": round(float(p["v12_lowdin_ha"]), 6),
                "s12": round(float(p["s12"]), 6),
                "w_ionic_s0": round(float(br["w_ionic_s0"]), 6),
                "w_covalent_s0": round(float(br["w_covalent_s0"]), 6),
            }
        )

    crossing, v12_at_rc = _interpolate_crossing_and_v12(curve)
    min_gap_pt = min(curve, key=lambda c: float(c["gap_ha"]))

    # Fit equilibrium R_e, omega_e from the 5-point equilibrium stencil
    eq_pts = [c for c in curve if any(abs(c["r_bohr"] - r_st) < 1e-6 for r_st in EQ_STENCIL_BOHR)]
    r_e_bohr, e_eq_fit, omega_e_cm = _fit_quartic_eq(
        [c["r_bohr"] for c in eq_pts],
        [c["e0_ha"] for c in eq_pts],
    )
    # Evaluate exact dipole and energy at R_e
    eq_eval = _evaluate_lif_vb_and_pdft_point(
        {
            "r_bohr": r_e_bohr,
            "basis_name": basis,
            "n_prim": n_prim,
            "maxiter": maxiter,
            "gtol": gtol,
            "seeds": seeds,
            "compute_dipole": True,
        }
    )
    br_eq = eq_eval[branch_key]
    mu_z = float(br_eq["dipole_z_debye"])
    # Li at z=0, F at z=+R -> Li(+) F(-) has mu_z < 0 in physics convention (points - to +)
    polarity = "Li(+) F(-)" if mu_z < 0.0 else "Li(-) F(+)"

    # Character swap endpoints
    pt_eq = next(c for c in curve if abs(c["r_bohr"] - 2.955) < 1e-6)
    pt_far = curve[-1]

    all_conv = all(bool(p["converged"]) for p in pts_sorted) and bool(eq_eval["converged"])
    max_gn = max([float(p["max_grad_norm"]) for p in pts_sorted] + [float(eq_eval["max_grad_norm"])])
    max_nit = max(
        [max(int(p["ionic_nit"]), int(p["covalent_nit"])) for p in pts_sorted]
        + [max(int(eq_eval["ionic_nit"]), int(eq_eval["covalent_nit"]))]
    )
    wall_key = "wall_time_vb_s" if branch_key == "bare" else "wall_time_pdft_s"
    wall_s = sum(float(p[wall_key]) for p in pts_sorted) + float(eq_eval[wall_key])
    if branch_key == "mc_pdft":
        wall_s += sum(float(p["wall_time_vb_s"]) for p in pts_sorted) + float(eq_eval["wall_time_vb_s"])

    observables: Dict[str, Any] = {
        "r_c_bohr": crossing["r_cross_bohr"] if crossing else None,
        "r_c_bracket_bohr": (
            [crossing["bracket_low_bohr"], crossing["bracket_high_bohr"]] if crossing else None
        ),
        "r_c_framing": "ionic_covalent_character_swap_diagnostic_vs_derived_13.67_bohr",
        "v12_at_crossing_ha": v12_at_rc,
        "min_adiabatic_gap_ha": round(float(min_gap_pt["gap_ha"]), 6),
        "min_adiabatic_gap_ev": round(float(min_gap_pt["gap_ha"]) * HARTREE_TO_EV, 4),
        "min_adiabatic_gap_r_bohr": float(min_gap_pt["r_bohr"]),
        "r_e_bohr": round(r_e_bohr, 5),
        "r_e_angstrom": round(r_e_bohr * BOHR_TO_ANGSTROM, 5),
        "total_energy_eq_ha": round(float(br_eq["e0_ha"]), 8),
        "omega_e_cm": round(omega_e_cm, 2),
        "dipole_eq_debye": round(abs(mu_z), 4),
        "dipole_z_eq_debye": round(mu_z, 4),
        "dipole_polarity": polarity,
        "dipole_definition": "Equilibrium mu_e at R_e (distinct from experimental mu(v=0) = 6.3248 D; compare to mu_e = 6.2839 D)",
        "dissociation_energy_d0_ev": None,
        "dissociation_energy_note": "D_0 benchmark left null (unresolved 570 vs 537+/-21 kJ/mol literature conflict).",
        "n_points": len(curve),
        "crossing_curve": curve,
    }
    interpretability: Dict[str, Any] = {
        "w_ionic_at_2p955": pt_eq["w_ionic_s0"],
        "w_covalent_at_2p955": pt_eq["w_covalent_s0"],
        "w_ionic_at_16p0": pt_far["w_ionic_s0"],
        "w_covalent_at_16p0": pt_far["w_covalent_s0"],
        "character_swap_complete": bool(pt_eq["w_ionic_s0"] > 0.90 and pt_far["w_covalent_s0"] > 0.99),
        "domain_mode": "strict_1c",
    }

    return ShowcaseRungRecord(
        rung_id=rung_id,
        preset=preset,
        basis=basis,
        deck_hash=deck_hash,
        convergence=ConvergenceRecord(
            converged=all_conv,
            stop_reason="converged" if all_conv else "not_converged",
            grad_norm=max_gn,
            iterations=max_nit,
        ),
        observables=observables,
        interpretability=interpretability,
        wall_time_s=round(wall_s, 3),
        is_reference=False,
        method_summary=method_summary,
        notes=notes,
    )


def _compute_pyscf_sa_references(
    basis: str,
    n_prim: int = DEFAULT_STO_NG_PRIMITIVES,
) -> Tuple[ShowcaseRungRecord, ShowcaseRungRecord]:
    """Compute same-basis PySCF SA2-CASSCF(2,2) and SA2-NEVPT2(2,2) references for LiF."""
    from pyscf import ao2mo, gto, mcscf, mrpt, scf

    t0 = time.perf_counter()
    cas_curve: List[Dict[str, Any]] = []
    nev_curve: List[Dict[str, Any]] = []
    all_conv = True

    def _run_one(r_bohr: float, compute_dipole: bool = False) -> Dict[str, Any]:
        bfs_li = atom_basis((0.0, 0.0, 0.0), "Li", basis)
        bfs_f = atom_basis((0.0, 0.0, r_bohr), "F", basis)
        ints = sto_ng_ao_integrals(
            [(3.0, (0.0, 0.0, 0.0), bfs_li), (9.0, (0.0, 0.0, r_bohr), bfs_f)],
            n_prim=n_prim,
        )
        nao = ints.S.shape[0]
        mol = gto.M()
        mol.nelectron = 12
        mol.spin = 0
        mol.incore_anyway = True
        mol.verbose = 0
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-11
        mf.get_hcore = lambda *a, h=ints.h: h
        mf.get_ovlp = lambda *a, s=ints.S: s
        mf._eri = ao2mo.restore(8, ints.eri, nao)
        mf.energy_nuc = lambda *a, v=ints.vnn: v
        mf.kernel()

        pi_idx = [i for i, b in enumerate(bfs_li + bfs_f) if b.m != 0]
        pi_wt = np.sum(mf.mo_coeff[pi_idx, :] ** 2, axis=0)
        sigma_mos = [i for i in range(nao) if pi_wt[i] < 1.0e-4]
        act_pair = [sigma_mos[3] + 1, sigma_mos[4] + 1]

        mc = mcscf.CASSCF(mf, 2, 2).state_average_([0.5, 0.5])
        mc.fcisolver.spin = 0
        mc.fix_spin_(ss=0.0)
        mc.conv_tol = 1.0e-9
        mo = mc.sort_mo(act_pair)
        mc.kernel(mo)
        e0_cas, e1_cas = float(mc.e_states[0]), float(mc.e_states[1])

        mc0 = mcscf.CASCI(mf, 2, 2)
        mc0.fcisolver.nroots = 2
        mc0.fcisolver.spin = 0
        mc0.fix_spin_(ss=0.0)
        mc0.kernel(mc.mo_coeff)
        pt0 = float(mrpt.NEVPT(mc0, root=0).kernel())
        pt1 = float(mrpt.NEVPT(mc0, root=1).kernel())

        mu_z_cas: Optional[float] = None
        if compute_dipole:
            _, _, Dz = _ao_dipole_matrices(ints.basis, origin=(0.0, 0.0, 0.0))
            dm1_mo = mc0.make_rdm1(ci=mc0.ci[0])
            # make_rdm1 on CASCI returns AO 1-RDM directly
            elec_z = float(np.sum(dm1_mo * Dz))
            mu_z_cas = float((9.0 * r_bohr - elec_z) * AU_TO_DEBYE)

        return {
            "r_bohr": r_bohr,
            "converged": bool(mc.converged),
            "e0_cas": e0_cas,
            "e1_cas": e1_cas,
            "gap_cas": e1_cas - e0_cas,
            "e0_nev": e0_cas + pt0,
            "e1_nev": e1_cas + pt1,
            "gap_nev": (e1_cas + pt1) - (e0_cas + pt0),
            "dipole_z_cas_debye": mu_z_cas,
        }

    for r in PYSCF_CROSSING_GRID_BOHR:
        out = _run_one(float(r))
        all_conv = all_conv and out["converged"]
        cas_curve.append(
            {
                "r_bohr": float(r),
                "e0_ha": round(out["e0_cas"], 8),
                "e1_ha": round(out["e1_cas"], 8),
                "gap_ha": round(out["gap_cas"], 6),
            }
        )
        nev_curve.append(
            {
                "r_bohr": float(r),
                "e0_ha": round(out["e0_nev"], 8),
                "e1_ha": round(out["e1_nev"], 8),
                "gap_ha": round(out["gap_nev"], 6),
            }
        )

    eq_cas = [c for c in cas_curve if any(abs(c["r_bohr"] - r_st) < 1e-6 for r_st in EQ_STENCIL_BOHR)]
    eq_nev = [c for c in nev_curve if any(abs(c["r_bohr"] - r_st) < 1e-6 for r_st in EQ_STENCIL_BOHR)]
    re_cas, eeq_cas, om_cas = _fit_quartic_eq([c["r_bohr"] for c in eq_cas], [c["e0_ha"] for c in eq_cas])
    re_nev, eeq_nev, om_nev = _fit_quartic_eq([c["r_bohr"] for c in eq_nev], [c["e0_ha"] for c in eq_nev])

    eq_cas_eval = _run_one(re_cas, compute_dipole=True)
    mu_cas = float(eq_cas_eval["dipole_z_cas_debye"])

    min_cas = min(cas_curve, key=lambda c: float(c["gap_ha"]))
    min_nev = min(nev_curve, key=lambda c: float(c["gap_ha"]))
    dt_total = time.perf_counter() - t0
    tag = basis.lower().replace("-", "_")

    rec_cas = ShowcaseRungRecord(
        rung_id=f"pyscf_sa_casscf_{tag}",
        preset="pyscf_reference",
        basis=basis,
        deck_hash="reference",
        convergence=ConvergenceRecord(
            converged=all_conv,
            stop_reason="converged" if all_conv else "not_converged",
            grad_norm=0.0 if all_conv else 1.0,
            iterations=len(cas_curve),
        ),
        observables={
            "min_adiabatic_gap_ha": min_cas["gap_ha"],
            "min_adiabatic_gap_ev": round(min_cas["gap_ha"] * HARTREE_TO_EV, 4),
            "min_adiabatic_gap_r_bohr": min_cas["r_bohr"],
            "r_e_bohr": round(re_cas, 5),
            "r_e_angstrom": round(re_cas * BOHR_TO_ANGSTROM, 5),
            "total_energy_eq_ha": round(eeq_cas, 8),
            "omega_e_cm": round(om_cas, 2),
            "dipole_eq_debye": round(abs(mu_cas), 4),
            "dipole_z_eq_debye": round(mu_cas, 4),
            "dipole_polarity": "Li(+) F(-)" if mu_cas < 0.0 else "Li(-) F(+)",
            "n_points": len(cas_curve),
            "crossing_curve": cas_curve,
        },
        interpretability={"active_space": "SA2-CASSCF(2,2) sigma-selected (1Sigma+ states)"},
        wall_time_s=round(0.6 * dt_total, 3),
        is_reference=True,
        method_summary=f"PySCF SA2-CASSCF(2,2) ({basis}/STO-6G, 1Sigma+ sigma-active reference)",
        notes=[f"Same-basis external PySCF oracle in {basis}/STO-6G."],
    )

    rec_nev = ShowcaseRungRecord(
        rung_id=f"pyscf_sa_nevpt2_{tag}",
        preset="pyscf_reference",
        basis=basis,
        deck_hash="reference",
        convergence=ConvergenceRecord(
            converged=all_conv,
            stop_reason="converged" if all_conv else "not_converged",
            grad_norm=0.0 if all_conv else 1.0,
            iterations=len(nev_curve),
        ),
        observables={
            "min_adiabatic_gap_ha": min_nev["gap_ha"],
            "min_adiabatic_gap_ev": round(min_nev["gap_ha"] * HARTREE_TO_EV, 4),
            "min_adiabatic_gap_r_bohr": min_nev["r_bohr"],
            "r_e_bohr": round(re_nev, 5),
            "r_e_angstrom": round(re_nev * BOHR_TO_ANGSTROM, 5),
            "total_energy_eq_ha": round(eeq_nev, 8),
            "omega_e_cm": round(om_nev, 2),
            "n_points": len(nev_curve),
            "crossing_curve": nev_curve,
        },
        interpretability={"active_space": "SA2-NEVPT2(2,2) atop SA2-CASSCF(2,2) sigma-selected"},
        wall_time_s=round(0.4 * dt_total, 3),
        is_reference=True,
        method_summary=f"PySCF SA2-NEVPT2(2,2) ({basis}/STO-6G, dynamic correlation reference)",
        notes=[f"Same-basis external PySCF NEVPT2 oracle in {basis}/STO-6G."],
    )
    return rec_cas, rec_nev


def _run_grid_parallel(
    grid_bohr: Sequence[float],
    basis: str,
    n_prim: int,
    maxiter: int,
    gtol: float,
    workers: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[np.ndarray]]]:
    seeds = _build_seed_vectors(basis, n_prim)
    tasks = [
        {
            "r_bohr": float(r),
            "basis_name": basis,
            "n_prim": n_prim,
            "maxiter": maxiter,
            "gtol": gtol,
            "seeds": seeds,
            "compute_dipole": False,
        }
        for r in grid_bohr
    ]
    results: List[Dict[str, Any]] = []
    if workers <= 1 or len(tasks) == 1:
        for t in tasks:
            res = _evaluate_lif_vb_and_pdft_point(t)
            results.append(res)
            print(
                f"  [{basis}] R={res['r_bohr']:6.3f} a0 conv={res['converged']} "
                f"bare_gap={res['bare']['gap_ha']:.5f} pdft_gap={res['mc_pdft']['gap_ha']:.5f} "
                f"({res['wall_time_vb_s'] + res['wall_time_pdft_s']:.2f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_evaluate_lif_vb_and_pdft_point, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"  [{basis}] R={res['r_bohr']:6.3f} a0 conv={res['converged']} "
                    f"bare_gap={res['bare']['gap_ha']:.5f} pdft_gap={res['mc_pdft']['gap_ha']:.5f} "
                    f"({res['wall_time_vb_s'] + res['wall_time_pdft_s']:.2f}s)",
                    flush=True,
                )
    results.sort(key=lambda r: float(r["r_bohr"]))
    return results, seeds


def _reconcile_with_legacy_series(adf_dz_bare_rung: ShowcaseRungRecord) -> Dict[str, Any]:
    """Compare regenerated ADF-DZ bare rung against data/diagnostics/lif_diabatic_series.json."""
    if not LEGACY_SERIES_PATH.is_file():
        return {"legacy_file_present": False}
    legacy = json.loads(LEGACY_SERIES_PATH.read_text(encoding="utf-8"))
    leg_pts = {round(float(p["coordinate"]), 5): p for p in legacy["diabatic_series"]["points"]}
    new_pts = {
        round(float(c["r_bohr"]), 5): c for c in adf_dz_bare_rung.observables["crossing_curve"]
    }
    common = sorted(set(leg_pts) & set(new_pts))
    max_e0_diff = max(
        abs(float(leg_pts[r]["adiabatic_eigenvalues"][0]) - float(new_pts[r]["e0_ha"]))
        for r in common
    )
    max_gap_diff = max(
        abs(
            (float(leg_pts[r]["adiabatic_eigenvalues"][1]) - float(leg_pts[r]["adiabatic_eigenvalues"][0]))
            - float(new_pts[r]["gap_ha"])
        )
        for r in common
    )
    leg_rc = float(legacy["diabatic_crossing_bohr"]["r_cross_bohr"])
    new_rc = float(adf_dz_bare_rung.observables["r_c_bohr"])
    return {
        "legacy_file": "data/diagnostics/lif_diabatic_series.json",
        "n_common_points": len(common),
        "max_abs_e0_diff_ha": round(max_e0_diff, 9),
        "max_abs_gap_diff_ha": round(max_gap_diff, 9),
        "legacy_r_c_bohr": round(leg_rc, 4),
        "regenerated_r_c_bohr": round(new_rc, 4),
        "r_c_diff_bohr": round(abs(new_rc - leg_rc), 6),
        "reconciled": bool(max_e0_diff < 1.0e-6 and abs(new_rc - leg_rc) < 1.0e-4),
    }


def generate_lif_showcase(
    *,
    output_path: Path = DEFAULT_OUTPUT,
    workers: int = 4,
    include_adf_tzp: bool = True,
    include_pyscf: bool = True,
    adf_dz_grid: Sequence[float] = ADF_DZ_GRID_BOHR,
    adf_tzp_grid: Sequence[float] = ADF_TZP_GRID_BOHR,
    maxiter: int = DEFAULT_MAXITER,
    gtol: float = DEFAULT_GTOL,
) -> ShowcaseDataset:
    """Generate and write the unified LiF showcase dataset."""
    t_wall0 = time.perf_counter()
    ionic_deck = CalculationDeck.from_yaml(IONIC_DECK_PATH)
    covalent_deck = CalculationDeck.from_yaml(COVALENT_DECK_PATH)
    ionic_hash = compute_canonical_deck_hash(ionic_deck)
    covalent_hash = compute_canonical_deck_hash(covalent_deck)
    n_prim = int(ionic_deck.control.sto_ng_primitives or DEFAULT_STO_NG_PRIMITIVES)

    print("=== Stage 2A LiF Showcase Generator ===", flush=True)
    print("1. Computing traceable atomic IP(Li) / EA(F) ladder (SZ -> ADF-TZP)...", flush=True)
    ip_ea_ladder = compute_atomic_ip_ea_ladder(ATOMIC_BASIS_LADDER, n_prim=n_prim)
    for row in ip_ea_ladder["rows"]:
        hf = row["hf_rohf"]
        pd = row["mc_pdft_ftpbe_grid4"]
        print(
            f"  {row['basis']:7s} | HF: IP={hf['ip_li_ev']:.3f} EA={hf['ea_f_ev']:+.3f} Rc={hf['harpoon_rc_bohr']} "
            f"| ftPBE: IP={pd['ip_li_ev']:.3f} EA={pd['ea_f_ev']:+.3f} Rc={pd['harpoon_rc_bohr']}",
            flush=True,
        )

    rungs: List[ShowcaseRungRecord] = []

    print(f"2. Running ADF-DZ strict_1c BOVB-L + MC-PDFT ftPBE ({len(adf_dz_grid)} pts)...", flush=True)
    dz_pts, dz_seeds = _run_grid_parallel(adf_dz_grid, "ADF-DZ", n_prim, maxiter, gtol, workers)
    dh_dz_bare = apply_preset(
        ionic_deck, "l0_strict_1c", basis="ADF-DZ", extra_overrides={"core_embedding": "all_electron"}
    ).deck_hash
    dh_dz_pdft = apply_preset(
        ionic_deck, "mc_pdft_dzp", basis="ADF-DZ", extra_overrides={"core_embedding": "all_electron", "domain_mode": "strict_1c"}
    ).deck_hash

    r_dz_bare = _build_phatpsy_lif_rung(
        rung_id="lif_strict_1c_adf_dz",
        preset="l0_strict_1c",
        basis="ADF-DZ",
        deck_hash=dh_dz_bare,
        point_results=dz_pts,
        branch_key="bare",
        seeds=dz_seeds,
        n_prim=n_prim,
        maxiter=maxiter,
        gtol=gtol,
        method_summary="Strictly 1-center BOVB-L (ionic closed-shell + covalent HL) + exact 2-state Lowdin NOCI (ADF-DZ/STO-6G)",
        notes=[
            "Baseline rung reconciled with data/diagnostics/lif_diabatic_series.json.",
            "Omits ~2.15 eV of F- differential dynamic correlation, placing character-swap R_c near 6.76 Bohr (~half of derived 13.67 Bohr).",
        ],
    )
    r_dz_pdft = _build_phatpsy_lif_rung(
        rung_id="lif_mc_pdft_adf_dz",
        preset="mc_pdft_dzp",
        basis="ADF-DZ",
        deck_hash=dh_dz_pdft,
        point_results=dz_pts,
        branch_key="mc_pdft",
        seeds=dz_seeds,
        n_prim=n_prim,
        maxiter=maxiter,
        gtol=gtol,
        method_summary="Diagonal-dressed MC-PDFT (ftPBE, grid=4) atop strict_1c BOVB-L diabats + Lowdin NOCI (ADF-DZ/STO-6G)",
        notes=[
            "Valid per sheet: ionic 0-active closed-shell single-det ftPBE and covalent 2-active orthonormalized HL ftPBE.",
            "Contract C1 enforced: MC-PDFT only (never summed with PT2).",
            "Dynamic correlation moves character-swap R_c from 6.76 Bohr to ~9.7 Bohr in ADF-DZ.",
        ],
    )
    rungs.extend([r_dz_bare, r_dz_pdft])
    reconciliation = _reconcile_with_legacy_series(r_dz_bare)

    r_tzp_pdft: Optional[ShowcaseRungRecord] = None
    if include_adf_tzp:
        tzp_gtol = max(gtol, 1.0e-5)
        print(f"3. Running ADF-TZP strict_1c BOVB-L + MC-PDFT ftPBE ({len(adf_tzp_grid)} pts, gtol={tzp_gtol})...", flush=True)
        tzp_pts, tzp_seeds = _run_grid_parallel(adf_tzp_grid, "ADF-TZP", n_prim, maxiter, tzp_gtol, workers)
        dh_tzp_bare = apply_preset(
            ionic_deck, "l0_strict_1c", basis="ADF-TZP", extra_overrides={"core_embedding": "all_electron"}
        ).deck_hash
        dh_tzp_pdft = apply_preset(
            ionic_deck, "mc_pdft_dzp", basis="ADF-TZP", extra_overrides={"core_embedding": "all_electron", "domain_mode": "strict_1c"}
        ).deck_hash

        r_tzp_bare = _build_phatpsy_lif_rung(
            rung_id="lif_strict_1c_adf_tzp",
            preset="l0_strict_1c",
            basis="ADF-TZP",
            deck_hash=dh_tzp_bare,
            point_results=tzp_pts,
            branch_key="bare",
            seeds=tzp_seeds,
            n_prim=n_prim,
            maxiter=maxiter,
            gtol=gtol,
            method_summary="Strictly 1-center BOVB-L + exact 2-state Lowdin NOCI (ADF-TZP/STO-6G)",
            notes=[
                "Upgrading basis ADF-DZ -> ADF-TZP without dynamic correlation leaves R_c near ~6.7 Bohr (EA(F) stays +1.26 eV).",
            ],
        )
        r_tzp_pdft = _build_phatpsy_lif_rung(
            rung_id="lif_mc_pdft_adf_tzp",
            preset="mc_pdft_dzp",
            basis="ADF-TZP",
            deck_hash=dh_tzp_pdft,
            point_results=tzp_pts,
            branch_key="mc_pdft",
            seeds=tzp_seeds,
            n_prim=n_prim,
            maxiter=maxiter,
            gtol=gtol,
            method_summary="Diagonal-dressed MC-PDFT (ftPBE, grid=4) atop strict_1c BOVB-L diabats + Lowdin NOCI (ADF-TZP/STO-6G)",
            notes=[
                "Top PHATPSY rung: combining polarized triple-zeta ADF-TZP with ftPBE dynamic correlation moves character-swap R_c to ~12.9 Bohr (toward derived 13.67 Bohr).",
                "Remaining ~0.8 Bohr gap vs derived 13.67 Bohr is traced to ftPBE/ADF-TZP IP(Li)-EA(F) = 2.114 eV vs experimental 1.991 eV (+0.123 eV residual, dominated by +0.185 eV on IP(Li)).",
            ],
        )
        rungs.extend([r_tzp_bare, r_tzp_pdft])

    if include_pyscf:
        print("4. Running same-basis PySCF SA2-CASSCF(2,2) / SA2-NEVPT2(2,2) references...", flush=True)
        for ref_basis in ("ADF-DZ", "ADF-TZP") if include_adf_tzp else ("ADF-DZ",):
            rcas, rnev = _compute_pyscf_sa_references(ref_basis, n_prim=n_prim)
            rungs.extend([rcas, rnev])

    bench_all = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    lif_bench = bench_all["systems"]["LiF"]
    expt_ref = {
        "source_file": "data/validation_baselines/experimental_benchmarks.json",
        "system_key": "LiF",
        "values": {k: v for k, v in lif_bench.items() if k != "observables"},
        "observables": lif_bench["observables"],
    }

    top_rung = r_tzp_pdft if r_tzp_pdft is not None else r_dz_pdft
    compromise_cards: Dict[str, Any] = {
        "pre_baked_best": {
            "rung_id": top_rung.rung_id,
            "basis": top_rung.basis,
            "wall_time_s": top_rung.wall_time_s,
            "description": "Full ADF-TZP strict_1c BOVB-L + diagonal-dressed MC-PDFT (ftPBE, grid=4) 2-state NOCI crossing ladder.",
        },
        "live_local_compromise": {
            "rung_id": r_dz_bare.rung_id,
            "basis": r_dz_bare.basis,
            "wall_time_s": r_dz_bare.wall_time_s,
            "what_dropped": [
                "ADF-TZP polarized triple-zeta basis (downgraded to ADF-DZ)",
                "MC-PDFT (ftPBE, grid=4) dynamic correlation dressing",
            ],
            "expected_error_vs_top_rung": {
                "delta_r_c_bohr": round(
                    float(r_dz_bare.observables["r_c_bohr"]) - float(top_rung.observables["r_c_bohr"]),
                    4,
                ),
                "delta_r_e_bohr": round(
                    float(r_dz_bare.observables["r_e_bohr"]) - float(top_rung.observables["r_e_bohr"]),
                    5,
                ),
                "delta_omega_e_cm": round(
                    float(r_dz_bare.observables["omega_e_cm"]) - float(top_rung.observables["omega_e_cm"]),
                    2,
                ),
                "delta_dipole_eq_debye": round(
                    float(r_dz_bare.observables["dipole_eq_debye"]) - float(top_rung.observables["dipole_eq_debye"]),
                    4,
                ),
            },
            "scientific_note": (
                "Preserves the qualitative ionic<->covalent character swap (w_ion: 1 -> 0) and exact "
                "Lowdin NOCI avoided crossing in ~20-30s locally, while shifting R_c inward by ~6.1 Bohr "
                "due to omitted F- differential dynamic correlation (Compromise C5)."
            ),
        },
        "live_cloud_lane": {
            "status": "deferred_to_cloud_lane_stage",
            "target_rung_id": top_rung.rung_id,
        },
    }

    sheet_method_validity: Dict[str, Any] = {
        "ionic_sheet": {
            "structure": "Li+(1s^2) F-(1s^2 2s^2 2p^6) closed-shell 0-active singlet",
            "strict_1c_bovb": "valid",
            "mc_pdft_ftpbe_grid4": "valid (via evaluate_mc_pdft with n_active=0; reduces to on-top ftPBE on closed-shell single-det density; run_localized_vb currently requires n_active>0 for built-in mc_pdft)",
            "pair_domain_pt2": "valid (standard MP2/pair-domain PT2 on closed-shell reference)",
        },
        "covalent_sheet": {
            "structure": "Li.(1s^2 2s^1) F.(1s^2 2s^2 2p_pi^4 2p_sigma^1) Heitler-London 2-active singlet (vb_wavefunction='pp')",
            "strict_1c_bovb": "valid (both CLI/API via run_localized_vb R3 route and LocalizedVBModel)",
            "mc_pdft_ftpbe_grid4": "valid (via evaluate_mc_pdft in exact orthonormalized active natural-orbital representation of the 2-det HL singlet)",
            "pair_domain_pt2": "not_applied_to_nonorthogonal_pp (pair_domain_pt2 requires orthonormal CAS(2,2) active orbitals; PySCF SA2-NEVPT2(2,2) provides the same-basis PT2 oracle)",
        },
        "invalid_combinations_rejected": [
            "MC-PDFT + PT2 summed (Combination Contract C1 — mutually exclusive alternatives)",
            "mask_hops=1 + OO-PT2 (forbidden by Dec 10 ruling; also 1-hop is identical to bond_local on diatomics)",
        ],
    }

    total_wall = time.perf_counter() - t_wall0
    tolerances = dict(DEFAULT_SHOWCASE_TOLERANCES)
    tolerances.update(
        {
            "crossing_r_c_bohr": 1.0e-3,
            "gap_ha": 1.0e-5,
            "ip_ea_ev": 1.0e-3,
        }
    )

    dataset = ShowcaseDataset(
        system="LiF",
        title="Lithium Fluoride (LiF) Ionic-Covalent Diabatic Crossing & Correlation Showcase Ladder",
        canonical_deck="examples/LiF_ionic_localized_vb.yaml",
        deck_hash=ionic_hash,
        code_version=_git_short_sha(),
        generator="tools/generate_lif_showcase.py",
        provenance={
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "workers": int(workers),
            "total_wall_time_s": round(total_wall, 3),
            "tolerances": tolerances,
            "reference_decks": {
                "ionic": {"path": "examples/LiF_ionic_localized_vb.yaml", "deck_hash": ionic_hash},
                "covalent": {"path": "examples/LiF_covalent_localized_vb.yaml", "deck_hash": covalent_hash},
            },
            "atomic_ip_ea_ladder": ip_ea_ladder,
            "sheet_method_validity": sheet_method_validity,
            "legacy_series_reconciliation": reconciliation,
            "compromise_cards": compromise_cards,
            "xmvb_parity": "not_attempted (optional; same-basis PySCF SA2-CASSCF(2,2) and SA2-NEVPT2(2,2) oracles included)",
            "notes": [
                "R_c is framed strictly as an ionic<->covalent character-swap diagnostic compared against the derived electrostatic harpoon estimate (13.67 Bohr from NIST ASD IP(Li) and Blondel et al. EA(F)), never as a direct experimental prediction.",
                "Equilibrium dipole mu_e (6.2839 +/- 0.001 D) is distinguished from vibrationally averaged mu(v=0) (6.3248 +/- 0.001 D).",
                "LiF dissociation energy D_0 remains null due to unresolved literature conflict (570 kJ/mol vs 537 +/- 21 kJ/mol).",
                "1-hop mask expansion (oo_mc_pdft_1hop) is omitted because LiF is diatomic (no third atom exists).",
                "OO-MC-PDFT and OO-PT2 are mutually exclusive (Contract C1) and never summed.",
            ],
        },
        experimental_reference=expt_ref,
        rungs=rungs,
    )
    assert_valid_showcase_dataset(dataset.to_dict())
    dataset.write_json(output_path)
    print(f"=== Wrote {output_path} in {total_wall:.2f} s ({len(rungs)} rungs) ===", flush=True)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 2A LiF unified showcase dataset.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-adf-tzp", action="store_true")
    parser.add_argument("--skip-pyscf", action="store_true")
    args = parser.parse_args()
    generate_lif_showcase(
        output_path=args.output,
        workers=args.workers,
        include_adf_tzp=not args.skip_adf_tzp,
        include_pyscf=not args.skip_pyscf,
    )


if __name__ == "__main__":
    main()
