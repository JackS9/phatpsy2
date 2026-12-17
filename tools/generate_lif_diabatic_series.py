#!/usr/bin/env python3
"""Generate the textbook LiF ionic-vs-covalent ``diabatic_series`` dataset.

Computes a 1D bond-stretch scan of LiF in atomic units (Bohr, Hartree) using
strictly one-center atom-localized valence-bond (VB) structures optimized
independently at each bond length via :class:`phatpsy.localized_vb.LocalizedVBModel`
(breathing-orbital / BOVB-L-style diabatic structures):

- **Ionic diabat** (``ionic_sheet`` / ``ionic_li_plus_f_minus``): closed-shell
  singlet :math:`\\mathrm{Li}^+(1s^2)\\,\\mathrm{F}^-(1s^2 2s^2 2p^6)` with 1
  doubly occupied orbital on Li and 5 on F.
- **Covalent diabat** (``covalent_sheet`` / ``covalent_li_f_hl``): Heitler-London
  singlet :math:`\\mathrm{Li}\\cdot(1s^2 2s^1)\\,\\mathrm{F}\\cdot(1s^2 2s^2 2p_\\pi^4 2p_\\sigma^1)`
  with 5 doubly occupied core/lone-pair orbitals and 1 singlet-coupled
  :math:`\\sigma` bond pair (:math:`\\phi_{\\mathrm{Li}} \\bar{\\phi}_{\\mathrm{F}} +
  \\phi_{\\mathrm{F}} \\bar{\\phi}_{\\mathrm{Li}}`).

At each bond length ``R``, the exact 2-state non-orthogonal Hamiltonian
``H_raw`` and overlap ``S_raw`` between the two normalized structures are
evaluated via Löwdin corresponding orbitals (:func:`phatpsy.localized_vb.expectation`),
transformed by exact symmetric Löwdin orthogonalization
``H_lowdin = S_raw^{-1/2} H_raw S_raw^{-1/2}``, and diagonalized with LAPACK
``eigh`` through :func:`phatpsy.diabatic_series.build_two_state_diabatic_point`.
Every point is seeded independently from deterministic, symmetry-block-diagonal
isolated atomic orbitals so there is no path-order hysteresis and points are
embarrassingly parallel.

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_lif_diabatic_series.py --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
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

from phatpsy.diabatic_series import (
    DIABATIC_SERIES_SCHEMA_VERSION,
    PointGeometry,
    attach_diabatic_series,
    build_two_state_diabatic_point,
    validate_diabatic_series,
)
from phatpsy.localized_vb import (
    LocalizedVBModel,
    OrbitalSpec,
    atom_basis,
    expectation,
    optimize,
    pp_determinants,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import CalculationDeck

IONIC_DECK_PATH = REPO_ROOT / "examples" / "LiF_ionic_localized_vb.yaml"
COVALENT_DECK_PATH = REPO_ROOT / "examples" / "LiF_covalent_localized_vb.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "lif_diabatic_series.json"

DEFAULT_BASIS = "ADF-DZ"
DEFAULT_STO_NG_PRIMITIVES = 6
DEFAULT_MAXITER = 200
DEFAULT_GTOL = 1.0e-6

SHEET_ID_ION = "ionic_sheet"
SHEET_ID_COV = "covalent_sheet"
STRUCT_ID_ION = "ionic_li_plus_f_minus"
STRUCT_ID_COV = "covalent_li_f_hl"
CHAR_TAG_ION = "ionic"
CHAR_TAG_COV = "covalent"

# Coarse-to-refined grid in Bohr:
#   - Equilibrium region (2.5 to 5.5 Bohr, including experimental Re = 2.955 Bohr)
#   - Refined window around the uncorrelated ADF-DZ crossing (~6.77 Bohr) and
#     minimum adiabatic gap (~7.8 Bohr): 6.0 to 8.5 Bohr
#   - Dissociated tail extending past the experimental crossing (~13.7 Bohr): 9.0 to 16.0 Bohr
DEFAULT_R_GRID_BOHR: Tuple[float, ...] = (
    2.5,
    2.955,
    3.5,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    6.25,
    6.5,
    6.6,
    6.7,
    6.75,
    6.8,
    6.9,
    7.0,
    7.25,
    7.5,
    7.75,
    8.0,
    8.5,
    9.0,
    10.0,
    12.0,
    14.0,
    16.0,
)

DEFAULT_TITLE = "LiF Bond Stretch Diabatic Crossing — Ionic (Li+ F-) vs Covalent (Li. F.)"
DEFAULT_DESCRIPTION = (
    "Textbook two-state strictly atom-localized valence-bond (VB) scan of LiF "
    "in the ADF-DZ (STO-6G) basis across R = 2.5 to 16.0 Bohr (26 points, refined "
    "around the computed crossing). Each diabatic structure is variationally "
    "optimized with strictly one-center atomic orbitals (breathing-orbital / "
    "BOVB-L style) via LocalizedVBModel: closed-shell ionic Li+ F- versus "
    "Heitler-London singlet covalent Li. F.. Exact 2-state non-orthogonal "
    "overlap and Hamiltonian matrix elements (S_12, H_12) are evaluated from "
    "Lowdin corresponding orbitals and transformed by exact symmetric Lowdin "
    "orthogonalization S^{-1/2} H S^{-1/2} before LAPACK eigh diagonalization. "
    "ADF-DZ is the smallest PHATPSY STO basis that binds F- (EA = +1.25 eV vs "
    "-9.92 eV in SZ and -0.79 eV in Clementi DZ); because uncorrelated VB omits "
    "~2.1 eV of differential dynamic correlation in F- (exp. EA = 3.40 eV), "
    "the computed crossing lies near 6.8 Bohr rather than the experimental "
    "~13.7 Bohr crossing (classic Bauschlicher-Langhoff / Hiberty result)."
)

IONIC_SPECS: Tuple[OrbitalSpec, ...] = (
    OrbitalSpec(0, "sigma", "inactive"),
    OrbitalSpec(1, "sigma", "inactive"),
    OrbitalSpec(1, "sigma", "inactive"),
    OrbitalSpec(1, "sigma", "inactive"),
    OrbitalSpec(1, "pi_x", "inactive"),
    OrbitalSpec(1, "pi_y", "inactive"),
)

COVALENT_SPECS: Tuple[OrbitalSpec, ...] = (
    OrbitalSpec(0, "sigma", "inactive"),
    OrbitalSpec(1, "sigma", "inactive"),
    OrbitalSpec(1, "sigma", "inactive"),
    OrbitalSpec(1, "pi_x", "inactive"),
    OrbitalSpec(1, "pi_y", "inactive"),
    OrbitalSpec(0, "sigma", "pair-a", pair=0),
    OrbitalSpec(1, "sigma", "pair-b", pair=0),
)


def _solve_closed_shell_atom_block_seeds(
    element: str,
    z_nuc: float,
    n_occ_pairs: int,
    basis_name: str,
    n_prim: int,
) -> Dict[str, Any]:
    """Compute deterministic, m-block-diagonalized closed-shell atomic RHF orbitals.

    Diagonalizing the converged Fock matrix independently inside each axial
    angular-momentum block (``m = 0, +1, -1``) avoids arbitrary rotations among
    degenerate ``p`` orbitals across BLAS/LAPACK backends.

    Args:
        element: Chemical symbol (``"Li"`` or ``"F"``).
        z_nuc: Nuclear charge in atomic units.
        n_occ_pairs: Number of doubly occupied spatial orbitals.
        basis_name: PHATPSY STO basis name.
        n_prim: Number of Gaussian primitives per STO.

    Returns:
        Dict with keys ``"basis"``, ``"blocks"`` (mapping ``m`` to column matrix
        of occupied/sorted orbitals in full atomic AO indexing), ``"energy_ha"``,
        and ``"converged"``.
    """
    from pyscf import gto, scf

    bfs = atom_basis((0.0, 0.0, 0.0), element, basis_name)
    ints = sto_ng_ao_integrals([(z_nuc, (0.0, 0.0, 0.0), bfs)], n_prim=n_prim)
    mol = gto.M()
    mol.nelectron = 2 * n_occ_pairs
    mol.spin = 0
    mol.incore_anyway = True
    mol.verbose = 0
    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-12
    mf.get_hcore = lambda *args, h=ints.h: h
    mf.get_ovlp = lambda *args, s=ints.S: s
    mf._eri = ints.eri
    e_tot = float(mf.kernel())
    fock = mf.get_fock()

    nao = len(bfs)
    blocks: Dict[int, np.ndarray] = {}
    for m_val in (0, 1, -1):
        idx = np.array([i for i, f in enumerate(bfs) if f.m == m_val], dtype=int)
        if idx.size == 0:
            blocks[m_val] = np.zeros((nao, 0), dtype=np.float64)
            continue
        S_sub = ints.S[np.ix_(idx, idx)]
        F_sub = fock[np.ix_(idx, idx)]
        sw, sv = np.linalg.eigh(S_sub)
        X = sv @ np.diag(sw ** -0.5) @ sv.T
        _, ev = np.linalg.eigh(X.T @ F_sub @ X)
        C_sub = X @ ev
        # Canonicalize column signs by largest-magnitude entry
        for col in range(C_sub.shape[1]):
            k_max = int(np.argmax(np.abs(C_sub[:, col])))
            if C_sub[k_max, col] < 0.0:
                C_sub[:, col] = -C_sub[:, col]
        C_full = np.zeros((nao, idx.size), dtype=np.float64)
        C_full[idx, :] = C_sub
        blocks[m_val] = C_full

    return {
        "basis": bfs,
        "blocks": blocks,
        "energy_ha": e_tot,
        "converged": bool(mf.converged),
    }


def _solve_atomic_asymptotes(basis_name: str, n_prim: int) -> Dict[str, Any]:
    """Compute isolated-atom RHF/ROHF asymptotes (IP(Li), EA(F)) for provenance.

    Args:
        basis_name: PHATPSY STO basis name.
        n_prim: Number of Gaussian primitives per STO.

    Returns:
        Dict with isolated energies, ``ip_li_ha``, ``ea_f_ha``, and ``ip_minus_ea_ha``.
    """
    from pyscf import gto, scf

    energies: Dict[str, float] = {}
    for label, el, z_nuc, nelec, spin in (
        ("Li", "Li", 3.0, 3, 1),
        ("Li+", "Li", 3.0, 2, 0),
        ("F", "F", 9.0, 9, 1),
        ("F-", "F", 9.0, 10, 0),
    ):
        bfs = atom_basis((0.0, 0.0, 0.0), el, basis_name)
        ints = sto_ng_ao_integrals([(z_nuc, (0.0, 0.0, 0.0), bfs)], n_prim=n_prim)
        mol = gto.M()
        mol.nelectron = nelec
        mol.spin = spin
        mol.incore_anyway = True
        mol.verbose = 0
        mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
        mf.conv_tol = 1.0e-12
        mf.get_hcore = lambda *args, h=ints.h: h
        mf.get_ovlp = lambda *args, s=ints.S: s
        mf._eri = ints.eri
        e_tot = float(mf.kernel())
        if not mf.converged:
            raise RuntimeError(f"Atomic SCF failed to converge for {label} in {basis_name}")
        energies[label] = e_tot

    ip_li = energies["Li+"] - energies["Li"]
    ea_f = energies["F"] - energies["F-"]
    diff = ip_li - ea_f
    return {
        "e_li_ha": energies["Li"],
        "e_li_plus_ha": energies["Li+"],
        "e_f_ha": energies["F"],
        "e_f_minus_ha": energies["F-"],
        "ip_li_ha": ip_li,
        "ea_f_ha": ea_f,
        "ip_minus_ea_ha": diff,
        "harpoon_rc_est_bohr": (1.0 / diff) if diff > 0.0 else None,
    }


def _build_seed_vectors(basis_name: str, n_prim: int) -> Dict[str, List[np.ndarray]]:
    """Build deterministic isolated-atom orbital seeds for ionic and covalent models.

    Args:
        basis_name: PHATPSY STO basis name.
        n_prim: Number of Gaussian primitives per STO.

    Returns:
        Dict with ``"ionic"`` and ``"covalent"`` lists of full-AO orbital vectors.
    """
    lip = _solve_closed_shell_atom_block_seeds("Li", 3.0, 1, basis_name, n_prim)
    fm = _solve_closed_shell_atom_block_seeds("F", 9.0, 5, basis_name, n_prim)
    n_li = len(lip["basis"])
    n_f = len(fm["basis"])
    n_ao = n_li + n_f

    def emb_li(vec: np.ndarray) -> np.ndarray:
        out = np.zeros(n_ao, dtype=np.float64)
        out[:n_li] = vec
        return out

    def emb_f(vec: np.ndarray) -> np.ndarray:
        out = np.zeros(n_ao, dtype=np.float64)
        out[n_li:] = vec
        return out

    li_s = lip["blocks"][0]
    f_s = fm["blocks"][0]
    f_px = fm["blocks"][1]
    f_py = fm["blocks"][-1]

    # Li+ (1s) and virtual 2s (second sigma orbital of Li+ Fock matrix)
    ionic_vecs = [
        emb_li(li_s[:, 0]),
        emb_f(f_s[:, 0]),
        emb_f(f_s[:, 1]),
        emb_f(f_s[:, 2]),
        emb_f(f_px[:, 0]),
        emb_f(f_py[:, 0]),
    ]
    covalent_vecs = [
        emb_li(li_s[:, 0]),
        emb_f(f_s[:, 0]),
        emb_f(f_s[:, 1]),
        emb_f(f_px[:, 0]),
        emb_f(f_py[:, 0]),
        emb_li(li_s[:, 1]),
        emb_f(f_s[:, 2]),
    ]
    return {"ionic": ionic_vecs, "covalent": covalent_vecs}


def _pack_x(model: LocalizedVBModel, vecs_full: Sequence[np.ndarray]) -> np.ndarray:
    parts = [vecs_full[i][model.masks[i]] for i in model.free]
    return np.concatenate(parts)


def evaluate_lif_point(
    r_bohr: float,
    point_index: int = 0,
    basis_name: str = DEFAULT_BASIS,
    n_prim: int = DEFAULT_STO_NG_PRIMITIVES,
    maxiter: int = DEFAULT_MAXITER,
    gtol: float = DEFAULT_GTOL,
    seeds: Optional[Dict[str, List[np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Evaluate a single self-contained LiF bond-length point.

    Args:
        r_bohr: Li-F internuclear distance in Bohr.
        point_index: Zero-based index along the series.
        basis_name: PHATPSY STO basis name.
        n_prim: Number of Gaussian primitives per STO.
        maxiter: Maximum BFGS iterations per VB structure.
        gtol: BFGS gradient norm tolerance.
        seeds: Optional precomputed deterministic isolated-atom orbital seeds.

    Returns:
        Dict containing ``"point_index"``, ``"point_dict"`` (schema-validated
        ``DiabaticSeriesPoint.to_dict()``), and ``"status"`` (per-point
        convergence and NOCI coupling provenance record).
    """
    t0 = time.perf_counter()
    if seeds is None:
        seeds = _build_seed_vectors(basis_name, n_prim)

    bfs_li = atom_basis((0.0, 0.0, 0.0), "Li", basis_name)
    bfs_f = atom_basis((0.0, 0.0, float(r_bohr)), "F", basis_name)
    ints = sto_ng_ao_integrals(
        [
            (3.0, (0.0, 0.0, 0.0), bfs_li),
            (9.0, (0.0, 0.0, float(r_bohr)), bfs_f),
        ],
        n_prim=n_prim,
    )

    m_ion = LocalizedVBModel(ints, IONIC_SPECS, method="pp")
    m_cov = LocalizedVBModel(ints, COVALENT_SPECS, method="pp")
    x_ion0 = _pack_x(m_ion, seeds["ionic"])
    x_cov0 = _pack_x(m_cov, seeds["covalent"])

    res_ion = optimize(m_ion, x_ion0, maxiter=maxiter, gtol=gtol)
    res_cov = optimize(m_cov, x_cov0, maxiter=maxiter, gtol=gtol)

    ina_i, pairs_i = m_ion.split(m_ion.orbitals(res_ion.x))
    dets_i = pp_determinants(ina_i, pairs_i)  # 1 closed-shell determinant
    ina_c, pairs_c = m_cov.split(m_cov.orbitals(res_cov.x))
    dets_c = pp_determinants(ina_c, pairs_c)  # 2 Heitler-London determinants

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

    # Canonicalize relative global phase of Phi_cov so S_12 >= 0.
    if s_ic < 0.0:
        s_ic = -s_ic
        h_ic = -h_ic

    # Exact symmetric Lowdin orthogonalization: H_low = S^{-1/2} H S^{-1/2}.
    s_mat = np.array([[1.0, s_ic], [s_ic, 1.0]], dtype=np.float64)
    h_mat = np.array([[e_ion_raw, h_ic], [h_ic, e_cov_raw]], dtype=np.float64)
    sw, sv = np.linalg.eigh(s_mat)
    x_low = sv @ np.diag(sw ** -0.5) @ sv.T
    h_low = x_low @ h_mat @ x_low
    e_ion_low = float(h_low[0, 0])
    e_cov_low = float(h_low[1, 1])
    v12_low = float(h_low[0, 1])

    conv_ion = bool(res_ion.success)
    conv_cov = bool(res_cov.success)
    converged = conv_ion and conv_cov
    obstructed = not converged
    label = f"R={r_bohr:.3f} a0" if converged else f"R={r_bohr:.3f} a0 (unconverged)"

    geom = PointGeometry(
        elements=("Li", "F"),
        coords_bohr=((0.0, 0.0, 0.0), (0.0, 0.0, float(r_bohr))),
        units="bohr",
        atom_labels=("Li1", "F1"),
    )
    pt = build_two_state_diabatic_point(
        point_index=point_index,
        coordinate=float(r_bohr),
        geometry=geom,
        sheet_id_1=SHEET_ID_ION,
        sheet_id_2=SHEET_ID_COV,
        structure_id_1=STRUCT_ID_ION,
        structure_id_2=STRUCT_ID_COV,
        e1_ha=e_ion_low,
        e2_ha=e_cov_low,
        v12_ha=v12_low,
        character_tag_1=CHAR_TAG_ION,
        character_tag_2=CHAR_TAG_COV,
        label=label,
    )

    dt = time.perf_counter() - t0
    status: Dict[str, Any] = {
        "point_index": int(point_index),
        "r_bohr": float(r_bohr),
        "converged": converged,
        "obstructed": obstructed,
        "ionic_converged": conv_ion,
        "ionic_nit": int(getattr(res_ion, "nit", 0)),
        "ionic_message": str(getattr(res_ion, "message", "")),
        "covalent_converged": conv_cov,
        "covalent_nit": int(getattr(res_cov, "nit", 0)),
        "covalent_message": str(getattr(res_cov, "message", "")),
        "wall_time_s": float(dt),
        "noci": {
            "e_ionic_raw_ha": float(e_ion_raw),
            "e_covalent_raw_ha": float(e_cov_raw),
            "s12": float(s_ic),
            "h12_raw_ha": float(h_ic),
            "e_ionic_lowdin_ha": e_ion_low,
            "e_covalent_lowdin_ha": e_cov_low,
            "v12_lowdin_ha": v12_low,
        },
    }
    return {
        "point_index": int(point_index),
        "point_dict": pt.to_dict(),
        "status": status,
    }


def _eval_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    return evaluate_lif_point(
        r_bohr=task["r_bohr"],
        point_index=task["point_index"],
        basis_name=task["basis_name"],
        n_prim=task["n_prim"],
        maxiter=task["maxiter"],
        gtol=task["gtol"],
        seeds=task["seeds"],
    )


def _interpolate_crossing(points: Sequence[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Linearly interpolate the first sign change of ``E_ionic - E_covalent``."""
    for p_a, p_b in zip(points[:-1], points[1:]):
        r_a = float(p_a["coordinate"])
        r_b = float(p_b["coordinate"])
        d_a = float(p_a["structure_energies"][STRUCT_ID_ION]) - float(
            p_a["structure_energies"][STRUCT_ID_COV]
        )
        d_b = float(p_b["structure_energies"][STRUCT_ID_ION]) - float(
            p_b["structure_energies"][STRUCT_ID_COV]
        )
        if d_a == 0.0:
            return {"r_cross_bohr": r_a, "bracket_low_bohr": r_a, "bracket_high_bohr": r_a}
        if (d_a < 0.0 and d_b > 0.0) or (d_a > 0.0 and d_b < 0.0):
            frac = -d_a / (d_b - d_a)
            return {
                "r_cross_bohr": float(r_a + frac * (r_b - r_a)),
                "bracket_low_bohr": r_a,
                "bracket_high_bohr": r_b,
            }
    return None


def main() -> None:
    """CLI entry point for generating ``data/diagnostics/lif_diabatic_series.json``."""
    parser = argparse.ArgumentParser(
        description="Generate LiF ionic-vs-covalent diabatic_series dataset."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker processes across bond lengths (default: 4).",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=DEFAULT_MAXITER,
        help=f"Max BFGS iterations per structure per point (default: {DEFAULT_MAXITER}).",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        default=DEFAULT_GTOL,
        help=f"BFGS gradient norm tolerance (default: {DEFAULT_GTOL}).",
    )
    args = parser.parse_args()

    # Validate reference YAML decks round-trip and extract basis/primitive settings.
    ionic_deck = CalculationDeck.from_yaml(IONIC_DECK_PATH.read_text(encoding="utf-8"))
    covalent_deck = CalculationDeck.from_yaml(COVALENT_DECK_PATH.read_text(encoding="utf-8"))
    basis_name = str(ionic_deck.control.default_basis or DEFAULT_BASIS)
    n_prim = int(ionic_deck.control.sto_ng_primitives or DEFAULT_STO_NG_PRIMITIVES)
    if str(covalent_deck.control.default_basis or DEFAULT_BASIS) != basis_name:
        raise ValueError("Ionic and covalent LiF YAML decks must use the same default_basis")

    t_wall0 = time.perf_counter()
    print(
        f"=== Generating LiF diabatic_series ({len(DEFAULT_R_GRID_BOHR)} points, "
        f"basis={basis_name}/STO-{n_prim}G, workers={args.workers}) ===",
        flush=True,
    )

    asymptotes = _solve_atomic_asymptotes(basis_name, n_prim)
    seeds = _build_seed_vectors(basis_name, n_prim)

    tasks = [
        {
            "point_index": idx,
            "r_bohr": float(r),
            "basis_name": basis_name,
            "n_prim": n_prim,
            "maxiter": int(args.maxiter),
            "gtol": float(args.gtol),
            "seeds": seeds,
        }
        for idx, r in enumerate(DEFAULT_R_GRID_BOHR)
    ]

    results: List[Dict[str, Any]] = []
    if args.workers <= 1 or len(tasks) == 1:
        for task in tasks:
            res = _eval_worker(task)
            results.append(res)
            st = res["status"]
            print(
                f"  [{st['point_index']:02d}] R={st['r_bohr']:6.3f} a0 "
                f"conv={st['converged']} ({st['wall_time_s']:.2f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_eval_worker, task) for task in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                st = res["status"]
                print(
                    f"  [{st['point_index']:02d}] R={st['r_bohr']:6.3f} a0 "
                    f"conv={st['converged']} ({st['wall_time_s']:.2f}s)",
                    flush=True,
                )

    results.sort(key=lambda r: int(r["point_index"]))
    point_dicts = [r["point_dict"] for r in results]
    point_status = [r["status"] for r in results]
    total_wall = time.perf_counter() - t_wall0

    n_obstructed = sum(1 for s in point_status if s["obstructed"])
    crossing = _interpolate_crossing(point_dicts)

    solver_config: Dict[str, Any] = {
        "model": "LocalizedVBModel",
        "ionic_method": "pp",
        "covalent_method": "pp",
        "domain_mode": "strict_1c",
        "basis": basis_name,
        "integral_backend": "sto_ng",
        "sto_ng_primitives": n_prim,
        "optimizer": "BFGS (central finite difference, h=1e-6)",
        "maxiter": int(args.maxiter),
        "gtol": float(args.gtol),
        "seeding": "independent deterministic m-block-diagonal isolated-atom RHF",
        "orthogonalization": "exact symmetric Lowdin S^{-1/2} H S^{-1/2}",
        "phase_convention": "S_12 >= 0",
        "non_default_settings": {
            "basis": f"{basis_name} (deck default is ADF-TZP; chosen as smallest PHATPSY STO basis binding F-)",
            "maxiter": f"{args.maxiter} (LocalizedVBModel.optimize default is 400)",
        },
    }

    raw_series: Dict[str, Any] = {
        "schema_version": DIABATIC_SERIES_SCHEMA_VERSION,
        "coordinate_label": "Li-F Bond Length R (bohr)",
        "coordinate_units": "bohr",
        "energy_units": "hartree",
        "points": point_dicts,
        "metadata": {
            "synthetic": False,
            "system": "LiF (12 electrons, singlet, strictly 1-center localized VB)",
            "reference_decks": {
                "ionic": "examples/LiF_ionic_localized_vb.yaml",
                "covalent": "examples/LiF_covalent_localized_vb.yaml",
            },
            "method": (
                "Strictly 1-center breathing-orbital localized VB (LocalizedVBModel) "
                "+ exact 2-state Lowdin-orthogonalized NOCI"
            ),
            "basis": basis_name,
            "sto_ng_primitives": n_prim,
            "net_spin": 0,
            "generator": "tools/generate_lif_diabatic_series.py",
            "solver_config": solver_config,
            "atomic_asymptotes": asymptotes,
            "character_tag_assignment": {
                SHEET_ID_ION: "ionic (closed-shell Li+ F- singlet)",
                SHEET_ID_COV: "covalent (Heitler-London Li. F. singlet)",
            },
            "n_points": len(point_dicts),
            "n_obstructed_points": n_obstructed,
            "diabatic_crossing_bohr": crossing,
            "point_status": point_status,
        },
    }

    validated = validate_diabatic_series(raw_series)
    min_gap = validated.minimum_adiabatic_gap()

    payload: Dict[str, Any] = {
        "title": DEFAULT_TITLE,
        "description": DEFAULT_DESCRIPTION,
        "synthetic": False,
        "provenance": {
            "reference_decks": {
                "ionic": "examples/LiF_ionic_localized_vb.yaml",
                "covalent": "examples/LiF_covalent_localized_vb.yaml",
            },
            "method": raw_series["metadata"]["method"],
            "basis": basis_name,
            "sto_ng_primitives": n_prim,
            "solver_config": solver_config,
            "atomic_asymptotes": asymptotes,
            "workers": int(args.workers),
            "total_wall_time_s": float(total_wall),
        },
        "diabatic_crossing_bohr": crossing,
        "minimum_adiabatic_gap": min_gap,
        "coordinate_label": validated.coordinate_label,
        "coordinates": [pt.coordinate for pt in validated.points],
        "energies_hartree": [pt.adiabatic_eigenvalues[0] for pt in validated.points],
    }
    attach_diabatic_series(payload, validated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Wrote validated dataset to {args.output} in {total_wall:.2f} s ===")
    print(f"    n_points={len(validated.points)}, n_obstructed={n_obstructed}")
    if crossing is not None:
        print(
            f"    diabatic crossing R_c = {crossing['r_cross_bohr']:.4f} Bohr "
            f"(bracket [{crossing['bracket_low_bohr']}, {crossing['bracket_high_bohr']}])"
        )
    if min_gap is not None:
        print(
            f"    min adiabatic gap = {min_gap['gap_ha']:.6f} Ha "
            f"({min_gap['gap_ha'] * 27.211386245988:.4f} eV) at R = {min_gap['coordinate']:.3f} Bohr"
        )


if __name__ == "__main__":
    main()
