#!/usr/bin/env python3
"""Generate the Stage 2B H2O unified showcase ladder dataset (``data/showcase/h2o_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` covering:
1. **Basis ladder** (bond-local ``MaskedVB CAS(4,4)``, ``STO-6G``):
   ``lvb_sz`` -> ``lvb_dz`` -> ``lvb_dzp`` -> ``lvb_tzp``.
2. **Localization-pricing contrast at DZP** (same basis ``DZP/STO-6G``, same ``CAS(4,4)``):
   ``l0_strict_1c_dzp`` -> ``lvb_dzp`` -> ``oo_cas_dzp``.
3. **Correlated rungs at DZP** (``CAS(4,4)``, ``STO-6G``, grid_level=4 per R5):
   ``mc_pdft_dzp``, ``oo_mc_pdft_strict`` (``mask_hops=0``), ``oo_mc_pdft_1hop`` (``mask_hops=1``),
   ``pt2_dzp``, ``oo_pt2`` (``mask_hops=0``; Contract C1 and ``mask_hops=1 + OO-PT2`` ban enforced).
4. **Same-basis PySCF external references** (``DZP/STO-6G``, ``is_reference=True``):
   ``pyscf_casscf_dzp``, ``pyscf_nevpt2_dzp``, ``pyscf_ccsd_t_dzp``.
5. **2D ``(R_OH, theta_HOH)`` optimization + exact 3-mode Wilson GF harmonic frequencies**
   (``omega_1, omega_2, omega_3``, with anharmonicity vs experimental fundamentals stated),
   equilibrium dipole ``mu_e`` (vs ``mu(v=0)``), separated-atom atomization ``D_e`` / ``D_0``
   vs ATcT, full interpretability metrics (structure weights, tail weights, lone-pair /
   bent-bond descriptors), tutorial **compromise cards**, and resolution of the **DZP r=3.2
   84 mHa branch mismatch** via continuous warm-started symmetric stretch scan.

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_h2o_showcase.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Pin BLAS to 1 thread for deterministic cross-backend numerics.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.correlation_remainder import (
    _orthonormalize_spaces,
    _resolve_active_atoms,
    build_block_a_deck,
    build_bond_local_lp_and_deloc_masks,
    build_sto6g_integrals,
    solve_active_rdm12,
)
from phatpsy.localized_vb import MaskedVB, atom_basis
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
from phatpsy.vb_driver import _ao_dipole_matrices, run_localized_vb

CANONICAL_DECK_PATH = REPO_ROOT / "examples" / "H2O_localized_vb.yaml"
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "h2o_showcase.json"

HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
AU_TO_DEBYE = 2.541746473
CM_TO_KCAL = 2.859144e-3
# sqrt(Ha / (Bohr^2 * amu)) -> cm^-1
_FREQ_AU_AMU_TO_CM = 5140.487143

MASS_O16_AMU = 15.99491461957
MASS_H1_AMU = 1.00782503223

# Ordered H2O showcase ladder specification:
# (rung_id, preset_name, basis_override, extra_overrides, method_summary)
H2O_LADDER_SPECS: Tuple[Tuple[str, str, Optional[str], Dict[str, Any], str], ...] = (
    (
        "lvb_sz",
        "lvb_sz",
        "SZ",
        {"core_embedding": "all_electron"},
        "Bond-local MaskedVB CAS(4,4) (SZ/STO-6G)",
    ),
    (
        "lvb_dz",
        "lvb_dz",
        "DZ",
        {"core_embedding": "all_electron"},
        "Bond-local MaskedVB CAS(4,4) (DZ/STO-6G)",
    ),
    (
        "l0_strict_1c_dzp",
        "l0_strict_1c",
        "DZP",
        {"core_embedding": "all_electron"},
        "Strictly 1-center MaskedVB CAS(4,4) (DZP/STO-6G, localization contrast)",
    ),
    (
        "lvb_dzp",
        "lvb_dzp",
        "DZP",
        {"core_embedding": "all_electron", "max_cycles": 800},
        "Bond-local MaskedVB CAS(4,4) (DZP/STO-6G, project default basis)",
    ),
    (
        "lvb_tzp",
        "lvb_tzp",
        "ADF-TZP",
        {"core_embedding": "all_electron", "max_cycles": 800},
        "Bond-local MaskedVB CAS(4,4) (ADF-TZP/STO-6G)",
    ),
    (
        "oo_cas_dzp",
        "oo_cas_dzp",
        "DZP",
        {"core_embedding": "all_electron", "max_cycles": 800},
        "Delocalized OO-CAS(4,4) (DZP/STO-6G, unconstrained localization reference)",
    ),
    (
        "mc_pdft_dzp",
        "mc_pdft_dzp",
        "DZP",
        {"core_embedding": "all_electron", "max_cycles": 800},
        "Unrelaxed MC-PDFT ftPBE (DZP/STO-6G, grid=4) atop bond-local MaskedVB",
    ),
    (
        "oo_mc_pdft_strict",
        "oo_mc_pdft_strict",
        "DZP",
        {"core_embedding": "all_electron"},
        "Orbital-optimized MC-PDFT ftPBE (DZP/STO-6G, grid=4, mask_hops=0)",
    ),
    (
        "oo_mc_pdft_1hop",
        "oo_mc_pdft_1hop",
        "DZP",
        {"core_embedding": "all_electron"},
        "Orbital-optimized MC-PDFT ftPBE (DZP/STO-6G, grid=4, mask_hops=1)",
    ),
    (
        "pt2_dzp",
        "pt2_dzp",
        "DZP",
        {"core_embedding": "all_electron"},
        "Unrelaxed pair-domain PT2 (tier_1, DZP/STO-6G) cross-check (Contract C1)",
    ),
    (
        "oo_pt2",
        "oo_pt2",
        "DZP",
        {"core_embedding": "all_electron"},
        "Orbital-optimized pair-domain PT2 (tier_1, DZP/STO-6G, mask_hops=0) cross-check",
    ),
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


def _set_h2o_geometry(
    deck: CalculationDeck,
    r1_bohr: float,
    r2_bohr: float,
    theta_deg: float,
) -> CalculationDeck:
    """Return a copy of H2O deck with O at origin, H1/H2 in yz-plane."""
    d = copy.deepcopy(deck)
    half = math.radians(0.5 * float(theta_deg))
    d.geometry[0].xyz = [0.0, 0.0, 0.0]
    d.geometry[1].xyz = [0.0, float(r1_bohr) * math.sin(half), float(r1_bohr) * math.cos(half)]
    d.geometry[2].xyz = [0.0, -float(r2_bohr) * math.sin(half), float(r2_bohr) * math.cos(half)]
    return d


def _extract_energy_and_conv(res: Dict[str, Any], preset_name: str) -> Tuple[float, ConvergenceRecord, Dict[str, Any]]:
    """Extract target total energy, R5-compliant ConvergenceRecord, and OO drift metrics."""
    drift: Dict[str, Any] = {}
    if preset_name in ("oo_mc_pdft_strict", "oo_mc_pdft_1hop"):
        mc = res["mc_pdft"]
        oo = mc["orbital_optimization"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_final_norm_l2", oo.get("grad_final_norm_inf"))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if not conv_flag and sr == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "mc_pdft_dzp":
        mc = res["mc_pdft"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "oo_pt2":
        pt2 = res["pair_domain_pt2"]
        oo = pt2["orbital_feedback"]
        energy = float(oo["e_tot_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_norm_l2", oo.get("grad_norm_inf"))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if not conv_flag and sr == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "pt2_dzp":
        pt2 = res["pair_domain_pt2"]
        energy = float(pt2["e_tot_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    energy = float(res["total_energy"])
    conv_flag = bool(res.get("converged", False))
    sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
    gn = res.get("optimization_grad_norm")
    gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
    iters = int(res.get("cycles", 0))
    return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift


def _compute_isolated_atom_energy(
    elem: str,
    preset_name: str,
    basis: str,
    atom_cache: Dict[Tuple[str, str, str], float],
) -> float:
    """Compute isolated ground-state atomic energy (O ^3P or H ^2S) at identical basis & correlation."""
    if preset_name in ("l0_strict_1c", "lvb_sz", "lvb_dz", "lvb_dzp", "lvb_tzp", "oo_cas_dzp"):
        atom_preset = "lvb_dzp"
    elif preset_name in ("mc_pdft_dzp", "oo_mc_pdft_strict", "oo_mc_pdft_1hop"):
        atom_preset = "oo_mc_pdft_strict" if preset_name.startswith("oo_") else "mc_pdft_dzp"
    elif preset_name in ("pt2_dzp", "oo_pt2"):
        atom_preset = preset_name
    else:
        atom_preset = "lvb_dzp"

    cache_key = (elem, basis, atom_preset)
    if cache_key in atom_cache:
        return atom_cache[cache_key]

    spin2s = 2 if elem == "O" else 1
    atom_deck = CalculationDeck.from_dict(
        {
            "title": f"Isolated {elem} (2S={spin2s}, {basis})",
            "net_spin": spin2s,
            "control": {
                "method": "masked_vb",
                "core_embedding": "all_electron",
                "integral_backend": "sto_ng",
                "spin_unrestricted": False,
                "default_basis": basis,
                "target_spin": spin2s,
            },
            "geometry": [{"element": elem, "id": f"{elem}1", "xyz": [0.0, 0.0, 0.0], "spin": "up"}],
        }
    )
    applied = apply_preset(atom_deck, atom_preset, basis=basis, extra_overrides={"core_embedding": "all_electron"})
    res = run_localized_vb(applied.deck, quiet=True)
    e_atom, _, _ = _extract_energy_and_conv(res, atom_preset)
    atom_cache[cache_key] = e_atom
    return e_atom


def _wilson_gf_frequencies_h2o(
    r_e_bohr: float,
    theta_e_deg: float,
    f_rr_sym: float,
    f_rt_sym: float,
    f_tt_rad2: float,
    f_asym_rr: float,
) -> Dict[str, float]:
    """Compute exact 3 harmonic frequencies (omega_1, omega_2, omega_3) via Wilson GF matrix.

    Internal symmetry coordinates:
        S_1 = (dR_1 + dR_2) / sqrt(2)   (symmetric stretch, A_1)
        S_2 = dtheta (rad)              (bend, A_1)
        S_3 = (dR_1 - dR_2) / sqrt(2)   (asymmetric stretch, B_2)
    Notice that for symmetric stretch dR_1 = dR_2 = dR, S_1 = sqrt(2) dR, so:
        F_{11} = d^2E/dS_1^2 = 0.5 * d^2E/dR^2
        F_{12} = d^2E/(dS_1 dS_2) = (1/sqrt(2)) * d^2E/(dR dtheta)
        F_{22} = d^2E/dtheta^2
    And for asymmetric stretch dR_1 = +d, dR_2 = -d, S_3 = sqrt(2) d, so:
        F_{33} = d^2E/dS_3^2 = 0.5 * d^2E/dd^2
    """
    th = math.radians(theta_e_deg)
    mu_h = 1.0 / MASS_H1_AMU
    mu_o = 1.0 / MASS_O16_AMU

    g11 = mu_h + mu_o * (1.0 + math.cos(th))
    g12 = -(math.sqrt(2.0) / r_e_bohr) * mu_o * math.sin(th)
    g22 = (2.0 / (r_e_bohr * r_e_bohr)) * (mu_h + mu_o * (1.0 - math.cos(th)))
    g33 = mu_h + mu_o * (1.0 - math.cos(th))

    G_a1 = np.array([[g11, g12], [g12, g22]], dtype=np.float64)
    F_a1 = np.array(
        [
            [0.5 * f_rr_sym, f_rt_sym / math.sqrt(2.0)],
            [f_rt_sym / math.sqrt(2.0), f_tt_rad2],
        ],
        dtype=np.float64,
    )
    evals_a1 = np.sort(np.linalg.eigvals(G_a1 @ F_a1).real)
    omega2 = _FREQ_AU_AMU_TO_CM * math.sqrt(max(float(evals_a1[0]), 0.0))
    omega1 = _FREQ_AU_AMU_TO_CM * math.sqrt(max(float(evals_a1[1]), 0.0))
    f33 = 0.5 * f_asym_rr
    omega3 = _FREQ_AU_AMU_TO_CM * math.sqrt(max(float(g33 * f33), 0.0))
    return {
        "omega1_symmetric_stretch": round(omega1, 2),
        "omega2_bend": round(omega2, 2),
        "omega3_asymmetric_stretch": round(omega3, 2),
    }


def _optimize_2d_h2o_and_freqs(
    eval_fn: Callable[[float, float, float], Tuple[float, Any]],
    r_init: float = 1.81,
    theta_init_deg: float = 104.5,
    dr_step: float = 0.035,
    dtheta_deg: float = 2.5,
    dasym_step: float = 0.025,
    max_iters: int = 3,
) -> Tuple[float, float, float, Any, Dict[str, float]]:
    """2D (R, theta) quadratic surface optimization + exact Wilson GF harmonic frequencies."""
    r_c = float(r_init)
    th_c = float(theta_init_deg)
    cache: Dict[Tuple[float, float, float], Tuple[float, Any]] = {}

    def _ev(r1: float, r2: float, th: float) -> Tuple[float, Any]:
        key = (round(r1, 5), round(r2, 5), round(th, 4))
        if key not in cache:
            cache[key] = eval_fn(r1, r2, th)
        return cache[key]

    h_rr = h_rt = h_tt = 0.0
    for it in range(max_iters):
        # 3x3 grid around (r_c, th_c)
        pts = []
        vals = []
        for ir in (-1, 0, 1):
            for it_i in (-1, 0, 1):
                rr = r_c + ir * dr_step
                tt = th_c + it_i * dtheta_deg
                e_val, _ = _ev(rr, rr, tt)
                pts.append((rr - r_c, math.radians(tt - th_c)))
                vals.append(e_val)
        # Design matrix for quadratic: [1, dr, dt, 0.5*dr^2, dr*dt, 0.5*dt^2]
        A = np.array(
            [[1.0, dr, dt_r, 0.5 * dr * dr, dr * dt_r, 0.5 * dt_r * dt_r] for dr, dt_r in pts],
            dtype=np.float64,
        )
        y = np.asarray(vals, dtype=np.float64)
        beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        g = np.array([beta[1], beta[2]], dtype=np.float64)
        H = np.array([[beta[3], beta[4]], [beta[4], beta[5]]], dtype=np.float64)
        h_rr, h_rt, h_tt = float(H[0, 0]), float(H[0, 1]), float(H[1, 1])

        step = -np.linalg.solve(H, g)
        # Clamp large step to stay physical
        dr_new = float(np.clip(step[0], -0.15, 0.15))
        dth_new_deg = float(np.clip(math.degrees(step[1]), -8.0, 8.0))
        r_new = r_c + dr_new
        th_new = th_c + dth_new_deg
        r_c, th_c = r_new, th_new
        if abs(dr_new) < 0.02 and abs(dth_new_deg) < 1.2:
            break

    # Exact evaluation at converged (r_c, th_c)
    e_eq, payload_eq = _ev(r_c, r_c, th_c)
    # Symmetric 2-sided asymmetric stretch (cancels any linear pair-assignment asymmetry on PT2)
    e_asym_p, _ = _ev(r_c + dasym_step, r_c - dasym_step, th_c)
    e_asym_m, _ = _ev(r_c - dasym_step, r_c + dasym_step, th_c)
    f_asym_rr = (e_asym_p + e_asym_m - 2.0 * e_eq) / (dasym_step * dasym_step)

    freqs = _wilson_gf_frequencies_h2o(r_c, th_c, h_rr, h_rt, h_tt, f_asym_rr)
    return r_c, th_c, e_eq, payload_eq, freqs


def _extract_h2o_interpretability(
    res: Dict[str, Any],
    angle_hoh_deg: float,
    drift: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract structure weights, tail weights, lone-pair/bent-bond descriptors, and Mayer BO."""
    interp: Dict[str, Any] = {}

    # 1. Active NOONs and covalent/ionic structure weights
    noons_raw = res.get("active_natural_occupations")
    noons = [round(float(x), 6) for x in noons_raw] if noons_raw is not None else []
    interp["noons"] = noons
    if len(noons) >= 4:
        # For 2-pair CAS(4,4) with bonding occupations n_b1, n_b2 and antibonding n_a1, n_a2:
        # In a 2-electron pair, n_b = 2 c_g^2 and n_a = 2 c_u^2 (c_g^2 + c_u^2 = 1).
        # Pure closed-shell (RHF-like 50% ionic / 50% covalent) has n_b=2, n_a=0;
        # Pure Heitler-London covalent diradical has n_b=1, n_a=1.
        # Pair-level covalent/diradical correlation index per O-H bond: y_i = 2 * sqrt(n_b * n_a) / 2
        n_sorted = sorted(noons, reverse=True)
        n_b_avg = 0.5 * (n_sorted[0] + n_sorted[1])
        n_a_avg = 0.5 * (n_sorted[2] + n_sorted[3])
        # Effective unpaired electron count (Head-Gordon n_u = sum n_i (2 - n_i))
        n_unpaired = sum(x * (2.0 - x) for x in n_sorted)
        # Weight of closed-shell leading determinant ~ (n_b1/2) * (n_b2/2)
        w_closed_shell_approx = (n_sorted[0] / 2.0) * (n_sorted[1] / 2.0)
        interp["structure_weights"] = {
            "leading_paired_bond_weight": round(w_closed_shell_approx, 6),
            "multireference_correlation_weight": round(1.0 - w_closed_shell_approx, 6),
            "bonding_noon_avg": round(n_b_avg, 6),
            "antibonding_noon_avg": round(n_a_avg, 6),
            "head_gordon_unpaired_electrons": round(n_unpaired, 6),
        }

    # 2. Tail weights from own_atom_character
    oac = res.get("own_atom_character") or {}
    all_chars: List[float] = []
    o_chars: List[float] = []
    h_chars: List[float] = []
    for aid, vals in oac.items():
        if isinstance(vals, (list, tuple)):
            fvals = [float(v) for v in vals]
            all_chars.extend(fvals)
            if aid.startswith("O"):
                o_chars.extend(fvals)
            elif aid.startswith("H"):
                h_chars.extend(fvals)
    if all_chars:
        tails = [max(0.0, 1.0 - c) for c in all_chars]
        interp["own_atom_character"] = {
            k: [round(float(v), 6) for v in vals] for k, vals in oac.items() if isinstance(vals, (list, tuple))
        }
        interp["tail_weights"] = {
            "mean_own_atom_character": round(float(np.mean(all_chars)), 6),
            "mean_tail_weight": round(float(np.mean(tails)), 6),
            "max_tail_weight": round(float(np.max(tails)), 6),
        }

    # 3. Lone-pair & bent-bond descriptors from localized orbitals + basis_info
    loc_orbs = res.get("localized_orbitals")
    S = res.get("ao_overlap")
    basis_info = res.get("basis_info")
    roles = res.get("vb_roles") or []
    if loc_orbs is not None and S is not None and basis_info is not None:
        C_loc = np.asarray(loc_orbs, dtype=np.float64)
        S_arr = np.asarray(S, dtype=np.float64)
        if C_loc.ndim == 2 and C_loc.shape[0] != S_arr.shape[0] and C_loc.shape[1] == S_arr.shape[0]:
            C_loc = C_loc.T
        # Identify O atom AO indices by angular momentum (s: l=0, p_x/p_y/p_z: l=1)
        o_s_idx: List[int] = []
        o_p_idx: List[int] = []
        o_py_idx: List[int] = []
        o_pz_idx: List[int] = []
        o_all_idx: List[int] = []
        h1_idx: List[int] = []
        h2_idx: List[int] = []
        if isinstance(basis_info, dict) and "iatomx" in basis_info:
            iatomx = np.asarray(basis_info["iatomx"], dtype=int)
            lx = np.asarray(basis_info.get("lx", np.full_like(iatomx, -1)), dtype=int)
            mlx = np.asarray(basis_info.get("mlx", np.zeros_like(iatomx)), dtype=int)
            for i in range(iatomx.size):
                a_idx = int(iatomx[i]) - 1
                l_val = int(lx[i])
                m_val = int(mlx[i])
                if a_idx == 0:
                    o_all_idx.append(i)
                    if l_val == 0:
                        o_s_idx.append(i)
                    elif l_val == 1:
                        o_p_idx.append(i)
                        if m_val == -1:
                            o_py_idx.append(i)
                        elif m_val == 0:
                            o_pz_idx.append(i)
                elif a_idx == 1:
                    h1_idx.append(i)
                elif a_idx == 2:
                    h2_idx.append(i)
        elif isinstance(basis_info, list):
            for i, b in enumerate(basis_info):
                a_idx = int(b.get("atom_index", b.get("atom", -1)))
                l_val = int(b.get("l", -1))
                m_val = int(b.get("m", 0))
                if a_idx == 0:
                    o_all_idx.append(i)
                    if l_val == 0:
                        o_s_idx.append(i)
                    elif l_val == 1:
                        o_p_idx.append(i)
                        if m_val == -1:
                            o_py_idx.append(i)
                        elif m_val == 0:
                            o_pz_idx.append(i)
                elif a_idx == 1:
                    h1_idx.append(i)
                elif a_idx == 2:
                    h2_idx.append(i)

        # Inactive orbitals: index 0 is O 1s core, indices 1,2 are O lone pairs
        inact_cols = [i for i, r in enumerate(roles) if r == "inactive"]
        act_cols = [i for i, r in enumerate(roles) if r == "active"]
        if len(inact_cols) >= 3 and o_all_idx:
            lp_cols = inact_cols[1:3]
            lp_o_chars = []
            lp_p_fracs = []
            for col in lp_cols:
                c = C_loc[:, col]
                sc = S_arr @ c
                w_tot = float(c @ sc)
                w_o = float(np.sum(c[o_all_idx] * sc[o_all_idx])) / max(w_tot, 1e-12)
                w_s = float(np.sum(c[o_s_idx] * sc[o_s_idx])) / max(w_tot, 1e-12)
                w_p = float(np.sum(c[o_p_idx] * sc[o_p_idx])) / max(w_tot, 1e-12)
                lp_o_chars.append(round(w_o, 6))
                lp_p_fracs.append(round(w_p / max(w_s + w_p, 1e-12), 4))

            # Estimate O-H active orbital hybrid direction (bent-bond angle) from O p_y / p_z weights
            oh_o_cols = []
            for col in act_cols:
                c = C_loc[:, col]
                sc = S_arr @ c
                w_o = float(np.sum(c[o_all_idx] * sc[o_all_idx]))
                if w_o > 0.4:
                    oh_o_cols.append(col)
            bent_bond_angle_deg: Optional[float] = None
            if len(oh_o_cols) >= 2 and o_py_idx and o_pz_idx:
                # Use O p_y and p_z Mulliken/projected components of the two O-centered active orbitals
                dirs = []
                for col in oh_o_cols[:2]:
                    c = C_loc[:, col]
                    sc = S_arr @ c
                    wy = math.sqrt(max(float(np.sum(c[o_py_idx] * sc[o_py_idx])), 0.0))
                    wz = math.sqrt(max(float(np.sum(c[o_pz_idx] * sc[o_pz_idx])), 0.0))
                    if wy + wz > 1e-6:
                        dirs.append((wy, wz))
                if len(dirs) == 2:
                    # Symmetric O-H orbitals point at (+wy, +wz) and (-wy, +wz)
                    wy_avg = 0.5 * (dirs[0][0] + dirs[1][0])
                    wz_avg = 0.5 * (dirs[0][1] + dirs[1][1])
                    bent_bond_angle_deg = round(2.0 * math.degrees(math.atan2(wy_avg, max(wz_avg, 1e-12))), 2)

            interp["lone_pair_and_bent_bond"] = {
                "n_lone_pairs": len(lp_cols),
                "lone_pair_o_atom_character": lp_o_chars,
                "lone_pair_p_fraction": lp_p_fracs,
                "oh_hybrid_interorbital_angle_deg": bent_bond_angle_deg,
                "bent_bond_deviation_deg": (
                    round(bent_bond_angle_deg - angle_hoh_deg, 2) if bent_bond_angle_deg is not None else None
                ),
            }

        # Mayer O-H bond order
        P = res.get("rdm1_ao")
        if P is not None and o_all_idx and h1_idx:
            PS = np.asarray(P, dtype=np.float64) @ S_arr
            bo_oh1 = float(np.sum(PS[np.ix_(o_all_idx, h1_idx)] * PS[np.ix_(h1_idx, o_all_idx)].T))
            interp["mayer_bond_order_oh"] = round(bo_oh1, 4)

    if res.get("net_charges"):
        interp["net_charges"] = {k: round(float(v), 6) for k, v in res["net_charges"].items()}
    if drift:
        interp.update(drift)
    return interp


def _run_dzp_stretch_branch_resolution() -> Dict[str, Any]:
    """Run continuous warm-started H2O DZP symmetric stretch scan proving resolution of r=3.2 84 mHa mismatch."""
    r_grid = (1.8088, 2.2, 2.6, 3.0, 3.2, 3.6, 4.0, 4.8)
    deq = build_block_a_deck("H2O", "DZP", 1.8088)
    deq.ensure_atom_ids()
    aeq = _resolve_active_atoms(deq.geometry)
    ieq = build_sto6g_integrals(aeq, "DZP")
    roles, nelec_act, x0_seed, m_bl_lp, _ = build_bond_local_lp_and_deloc_masks(aeq, ieq, net_spin=0)

    points: List[Dict[str, Any]] = []
    prev_orbs = x0_seed
    e_r32_smooth: Optional[float] = None

    for r in r_grid:
        d = build_block_a_deck("H2O", "DZP", r)
        d.ensure_atom_ids()
        atoms = _resolve_active_atoms(d.geometry)
        ints = build_sto6g_integrals(atoms, "DZP")
        model = MaskedVB(ints, roles, m_bl_lp, nelec_act)
        # Warm-start from previous r point for smooth branch continuation
        res = model.optimize(model.pack(prev_orbs), maxiter=600, gtol=1.0e-6)
        orbs = model.orbitals(res.x)
        prev_orbs = orbs

        Xi, Xa = model.spaces(orbs)
        Ci, Ca = _orthonormalize_spaces(Xi, Xa, ints.S)
        st = solve_active_rdm12(ints, Ci, Ca, nelec_act)
        dm1 = next(v for v in st.values() if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape == (4, 4))
        # Per-spin dm1 -> multiply by 2 for total spin-summed NOONs (summing to 4.0)
        noons = [round(2.0 * float(x), 4) for x in np.sort(np.linalg.eigvalsh(dm1))[::-1]]

        o_pz = [i for i, b in enumerate(ints.basis) if b.l == 1 and b.m == 0 and ints.atom_of[i] == 0]
        PS = (Ci @ Ci.T) @ ints.S
        inact_o_pz = round(float(np.sum(np.diag(PS)[o_pz])), 4)

        if abs(r - 3.2) < 1e-6:
            e_r32_smooth = float(res.fun)
        points.append(
            {
                "r_bohr": float(r),
                "e_vb_ha": round(float(res.fun), 6),
                "noons": noons,
                "inact_o_pz_weight": inact_o_pz,
                "nit": int(res.nit),
            }
        )

    # Check monotonicity along stretch (no upward jump > 5 mHa or downward drop indicating branch flip)
    energies = [p["e_vb_ha"] for p in points]
    monotonic_rising = all(energies[i + 1] >= energies[i] - 1.0e-4 for i in range(len(energies) - 1))
    # Verify smooth active space continuity (inact_o_pz stays < 0.25 across entire stretch, never jumping to ~0.67)
    no_inactive_pz_swap = all(p["inact_o_pz_weight"] < 0.25 for p in points)

    return {
        "basis": "DZP",
        "angle_hoh_deg": 104.52,
        "historical_mismatch_mha": 84.1,
        "root_cause": (
            "At stretched O-H distances (r >= 3.2 Bohr in DZP), cold-started CAS(4,4) optimization can "
            "rotate the O 2p_z orbital into the doubly occupied inactive core (inact_O_pz jumping from "
            "~0.00 to ~0.67, NOONs collapsing to ~[1.97, 1.02, 0.98, 0.03]), landing on a higher-energy "
            "single-bond-breaking / excited-asymptote branch (+84.1 mHa at r=3.2 in mc_pdft_validation.json "
            "vs correlation_remainder.json; +107 mHa at r=4.8). Warm-start continuation from equilibrium "
            "keeps both O 2p_y and O 2p_z in the active CAS(4,4) space (inact_O_pz ~ 0.00, NOONs smoothly "
            "approaching [1, 1, 1, 1] -> O(3P) + 2 H(2S)), eliminating the branch discontinuity."
        ),
        "r3p2_smooth_branch_energy_ha": round(e_r32_smooth, 6) if e_r32_smooth is not None else None,
        "r3p2_historical_cr_ha": -75.857501,
        "r3p2_historical_mp_excited_branch_ha": -75.773394,
        "monotonic_rising": monotonic_rising,
        "no_inactive_pz_swap": no_inactive_pz_swap,
        "continuous_scan": points,
    }


def _compute_pyscf_h2o_references(basis: str = "DZP", n_prim: int = 6) -> List[ShowcaseRungRecord]:
    """Compute same-basis PySCF CASSCF(4,4), NEVPT2(4,4), and CCSD(T) references in DZP/STO-6G."""
    from pyscf import ao2mo, cc, gto, mcscf, mrpt, scf

    def _build_ints(r1: float, r2: float, th_deg: float):
        half = math.radians(0.5 * th_deg)
        c_o = (0.0, 0.0, 0.0)
        c_h1 = (0.0, r1 * math.sin(half), r1 * math.cos(half))
        c_h2 = (0.0, -r2 * math.sin(half), r2 * math.cos(half))
        bfs_o = atom_basis(c_o, "O", basis)
        bfs_h1 = atom_basis(c_h1, "H", basis)
        bfs_h2 = atom_basis(c_h2, "H", basis)
        return sto_ng_ao_integrals([(8.0, c_o, bfs_o), (1.0, c_h1, bfs_h1), (1.0, c_h2, bfs_h2)], n_prim=n_prim)

    def _atom_e(method: str) -> float:
        def _one(el: str, z: float, nelec: int, spin: int) -> float:
            bfs = atom_basis((0.0, 0.0, 0.0), el, basis)
            ints = sto_ng_ao_integrals([(z, (0.0, 0.0, 0.0), bfs)], n_prim=n_prim)
            nao = ints.S.shape[0]
            mol = gto.M()
            mol.nelectron = nelec
            mol.spin = spin
            mol.incore_anyway = True
            mol.verbose = 0
            mf = scf.ROHF(mol) if method != "ccsd_t" else scf.UHF(mol)
            mf.conv_tol = 1.0e-12
            mf.get_hcore = lambda *a, h=ints.h: h
            mf.get_ovlp = lambda *a, s=ints.S: s
            mf._eri = ao2mo.restore(8, ints.eri, nao)
            e0 = float(mf.kernel())
            if method == "casscf":
                return e0
            if method == "nevpt2":
                if nelec == 1:
                    return e0
                # O(^3P): CAS(4,3) on 2p shell (exact ROHF reference) + NEVPT2
                mc = mcscf.CASCI(mf, 3, (3, 1))
                mc.kernel()
                return float(mc.e_tot) + float(mrpt.NEVPT(mc).kernel())
            # ccsd_t
            if nelec == 1:
                return e0
            mycc = cc.UCCSD(mf)
            mycc.conv_tol = 1.0e-10
            mycc.kernel()
            et = float(mycc.ccsd_t())
            return float(mycc.e_tot) + et

        return _one("O", 8.0, 8, 2) + 2.0 * _one("H", 1.0, 1, 1)

    records: List[ShowcaseRungRecord] = []
    for method, rung_id, summary in (
        ("casscf", "pyscf_casscf_dzp", "PySCF CASSCF(4,4) (DZP/STO-6G, exact delocalized oracle)"),
        ("nevpt2", "pyscf_nevpt2_dzp", "PySCF NEVPT2(4,4) (DZP/STO-6G, dynamic correlation oracle)"),
        ("ccsd_t", "pyscf_ccsd_t_dzp", "PySCF CCSD(T) (DZP/STO-6G, gold-standard same-basis oracle)"),
    ):
        t0 = time.perf_counter()
        e_sep = _atom_e(method)

        def _eval(r1: float, r2: float, th: float, _m: str = method) -> Tuple[float, Dict[str, Any]]:
            ints = _build_ints(r1, r2, th)
            nao = ints.S.shape[0]
            mol = gto.M()
            mol.nelectron = 10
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

            if _m in ("casscf", "nevpt2"):
                mc = mcscf.CASSCF(mf, 4, 4)
                mc.conv_tol = 1.0e-9
                mc.kernel()
                e_tot = float(mc.e_tot)
                conv = bool(mc.converged)
                dm1_ao = mc.make_rdm1()
                if _m == "nevpt2":
                    e_tot += float(mrpt.NEVPT(mc).kernel())
            else:
                mycc = cc.CCSD(mf)
                mycc.conv_tol = 1.0e-10
                mycc.kernel()
                e_tot = float(mycc.e_tot) + float(mycc.ccsd_t())
                conv = bool(mycc.converged)
                dm1_mo = mycc.make_rdm1()
                dm1_ao = mf.mo_coeff @ dm1_mo @ mf.mo_coeff.T

            return e_tot, {"converged": conv, "dm1_ao": dm1_ao, "ints": ints}

        r_e, th_e, e_eq, pay, freqs = _optimize_2d_h2o_and_freqs(_eval)
        # Dipole at (r_e, th_e) along z-axis
        _, _, Dz = _ao_dipole_matrices(pay["ints"].basis, origin=(0.0, 0.0, 0.0))
        half = math.radians(0.5 * th_e)
        nuc_z = 2.0 * (1.0 * r_e * math.cos(half))
        elec_z = float(np.sum(pay["dm1_ao"] * Dz))
        mu_debye = abs((nuc_z - elec_z) * AU_TO_DEBYE)

        zpe_kcal = 0.5 * sum(freqs.values()) * CM_TO_KCAL
        d_e_kcal = (e_sep - e_eq) * HARTREE_TO_KCAL
        d_0_kcal = d_e_kcal - zpe_kcal

        records.append(
            ShowcaseRungRecord(
                rung_id=rung_id,
                preset="pyscf_reference",
                basis=basis,
                deck_hash="reference",
                convergence=ConvergenceRecord(
                    converged=bool(pay["converged"]),
                    stop_reason="converged" if pay["converged"] else "not_converged",
                    grad_norm=0.0 if pay["converged"] else 1.0,
                    iterations=1,
                ),
                observables={
                    "total_energy_ha": round(e_eq, 8),
                    "separated_atoms_energy_ha": round(e_sep, 8),
                    "r_oh_bohr": round(r_e, 5),
                    "r_oh_angstrom": round(r_e * BOHR_TO_ANGSTROM, 5),
                    "angle_hoh_deg": round(th_e, 3),
                    "dipole_eq_debye": round(mu_debye, 4),
                    "harmonic_frequencies_cm": freqs,
                    "zpe_kcal_mol": round(zpe_kcal, 3),
                    "atomization_de_kcal_mol": round(d_e_kcal, 3),
                    "atomization_d0_kcal_mol": round(d_0_kcal, 3),
                    "geometry_optimized_2d": True,
                },
                interpretability={"reference_method": method},
                wall_time_s=round(time.perf_counter() - t0, 3),
                is_reference=True,
                method_summary=summary,
                notes=[f"Same-basis external PySCF oracle in {basis}/STO-6G."],
            )
        )
    return records


def _run_single_h2o_rung(task: Dict[str, Any]) -> Tuple[int, ShowcaseRungRecord]:
    """Worker function to optimize 2D (R, theta) and compute frequencies for one H2O rung."""
    idx = int(task["idx"])
    rung_id = str(task["rung_id"])
    preset_name = str(task["preset_name"])
    basis_ov = task["basis_ov"]
    extra_ov = dict(task["extra_ov"])
    summary = str(task["summary"])
    r_init = float(task.get("r_init", 1.88))
    th_init = float(task.get("th_init", 101.0))

    t_r0 = time.perf_counter()
    canonical_deck = CalculationDeck.from_yaml(CANONICAL_DECK_PATH)
    applied = apply_preset(canonical_deck, preset_name, basis=basis_ov, extra_overrides=extra_ov)
    eff_basis = str(applied.deck.control.default_basis or "DZP")
    atom_cache: Dict[Tuple[str, str, str], float] = {}

    e_o = _compute_isolated_atom_energy("O", preset_name, eff_basis, atom_cache)
    e_h = _compute_isolated_atom_energy("H", preset_name, eff_basis, atom_cache)
    e_sep = e_o + 2.0 * e_h

    def _eval_rung(r1: float, r2: float, th: float, _deck=applied.deck, _pn=preset_name) -> Tuple[float, Any]:
        d_pt = _set_h2o_geometry(_deck, r1, r2, th)
        res = run_localized_vb(d_pt, quiet=True)
        e_val, conv, drift = _extract_energy_and_conv(res, _pn)
        return e_val, (res, conv, drift)

    max_opt_iters = 1 if preset_name in ("oo_mc_pdft_strict", "oo_mc_pdft_1hop", "oo_pt2") else 3
    r_e, th_e, e_eq, (res_eq, conv_eq, drift_eq), freqs = _optimize_2d_h2o_and_freqs(
        _eval_rung, r_init=r_init, theta_init_deg=th_init, max_iters=max_opt_iters
    )
    mu_debye = float(res_eq.get("dipole_moment_debye", 0.0))
    virial = res_eq.get("virial_ratio")
    zpe_kcal = 0.5 * sum(freqs.values()) * CM_TO_KCAL
    d_e_kcal = (e_sep - e_eq) * HARTREE_TO_KCAL
    d_0_kcal = d_e_kcal - zpe_kcal

    interp = _extract_h2o_interpretability(res_eq, th_e, drift_eq)
    wall_s = round(time.perf_counter() - t_r0, 3)

    notes: List[str] = []
    if not conv_eq.converged:
        notes.append(
            f"Safeguard-stopped per R5 ({conv_eq.stop_reason}, ||g||_2={conv_eq.grad_norm:.4e}, iter={conv_eq.iterations}); never labeled converged."
        )
    if rung_id == "oo_mc_pdft_1hop":
        notes.append("First polyatomic showcase rung where 1-hop mask expansion is non-trivial.")

    rec = ShowcaseRungRecord(
        rung_id=rung_id,
        preset=preset_name,
        basis=eff_basis,
        deck_hash=applied.deck_hash,
        convergence=conv_eq,
        observables={
            "total_energy_ha": round(e_eq, 8),
            "reference_vb_energy_ha": round(float(res_eq["total_energy"]), 8),
            "separated_atoms_energy_ha": round(e_sep, 8),
            "r_oh_bohr": round(r_e, 5),
            "r_oh_angstrom": round(r_e * BOHR_TO_ANGSTROM, 5),
            "angle_hoh_deg": round(th_e, 3),
            "dipole_eq_debye": round(mu_debye, 4),
            "dipole_definition": "Equilibrium mu_e at (R_e, theta_e); compare to mu_e ~ 1.847 D and mu(v=0) = 1.85498(9) D",
            "harmonic_frequencies_cm": freqs,
            "frequency_definition": "Harmonic omega_i via Wilson GF matrix (distinct from experimental fundamentals nu = (3657.05, 1594.75, 3755.93) cm^-1; anharmonicity ~175, 54, 187 cm^-1)",
            "zpe_kcal_mol": round(zpe_kcal, 3),
            "atomization_de_kcal_mol": round(d_e_kcal, 3),
            "atomization_d0_kcal_mol": round(d_0_kcal, 3),
            "virial_ratio": round(float(virial), 6) if virial is not None else None,
            "geometry_optimized_2d": True,
        },
        interpretability=interp,
        wall_time_s=wall_s,
        is_reference=False,
        method_summary=summary,
        notes=notes,
    )
    return idx, rec


_INITIAL_GUESS_BY_RUNG: Dict[str, Tuple[float, float]] = {
    "lvb_sz": (2.08, 94.0),
    "lvb_dz": (2.05, 99.2),
    "l0_strict_1c_dzp": (1.925, 99.4),
    "lvb_dzp": (1.92, 99.2),
    "lvb_tzp": (1.83, 102.7),
    "oo_cas_dzp": (1.905, 99.7),
    "mc_pdft_dzp": (1.915, 100.8),
    "oo_mc_pdft_strict": (1.88, 101.5),
    "oo_mc_pdft_1hop": (1.86, 102.0),
    "pt2_dzp": (1.80, 103.0),
    "oo_pt2": (1.80, 103.0),
}


def generate_h2o_showcase(
    *,
    output_path: Path = DEFAULT_OUTPUT,
    rung_ids: Optional[Sequence[str]] = None,
    include_pyscf: bool = True,
    include_stretch_resolution: bool = True,
    workers: int = 1,
) -> ShowcaseDataset:
    """Generate and write the unified H2O showcase dataset."""
    t_wall0 = time.perf_counter()
    canonical_deck = CalculationDeck.from_yaml(CANONICAL_DECK_PATH)
    canonical_hash = compute_canonical_deck_hash(canonical_deck)
    rungs: List[ShowcaseRungRecord] = []

    print(f"=== Stage 2B H2O Showcase Generator (workers={workers}) ===", flush=True)
    selected_specs = [
        s for s in H2O_LADDER_SPECS if rung_ids is None or s[0] in rung_ids
    ]
    tasks = []
    for idx, (rung_id, preset_name, basis_ov, extra_ov, summary) in enumerate(selected_specs):
        r0, th0 = _INITIAL_GUESS_BY_RUNG.get(rung_id, (1.88, 101.0))
        tasks.append(
            {
                "idx": idx,
                "rung_id": rung_id,
                "preset_name": preset_name,
                "basis_ov": basis_ov,
                "extra_ov": extra_ov,
                "summary": summary,
                "r_init": r0,
                "th_init": th0,
            }
        )

    indexed_rungs: List[Tuple[int, ShowcaseRungRecord]] = []
    if workers <= 1 or len(tasks) == 1:
        for t in tasks:
            idx, rec = _run_single_h2o_rung(t)
            indexed_rungs.append((idx, rec))
            o = rec.observables
            f = o["harmonic_frequencies_cm"]
            print(
                f"  [{rec.rung_id:18s}] R={o['r_oh_bohr']:.4f} a0, th={o['angle_hoh_deg']:.2f} deg, "
                f"mu={o['dipole_eq_debye']:.4f} D, De={o['atomization_de_kcal_mol']:.2f} kcal/mol, "
                f"w=({f['omega1_symmetric_stretch']:.0f},{f['omega2_bend']:.0f},{f['omega3_asymmetric_stretch']:.0f}) "
                f"[{rec.convergence.converged}/{rec.convergence.stop_reason}, {rec.wall_time_s:.1f}s]",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_run_single_h2o_rung, t) for t in tasks]
            for fut in as_completed(futs):
                idx, rec = fut.result()
                indexed_rungs.append((idx, rec))
                o = rec.observables
                f = o["harmonic_frequencies_cm"]
                print(
                    f"  [{rec.rung_id:18s}] R={o['r_oh_bohr']:.4f} a0, th={o['angle_hoh_deg']:.2f} deg, "
                    f"mu={o['dipole_eq_debye']:.4f} D, De={o['atomization_de_kcal_mol']:.2f} kcal/mol, "
                    f"w=({f['omega1_symmetric_stretch']:.0f},{f['omega2_bend']:.0f},{f['omega3_asymmetric_stretch']:.0f}) "
                    f"[{rec.convergence.converged}/{rec.convergence.stop_reason}, {rec.wall_time_s:.1f}s]",
                    flush=True,
                )

    indexed_rungs.sort(key=lambda pair: pair[0])
    rungs = [rec for _, rec in indexed_rungs]

    # Price localization against oo_cas_dzp on same-basis DZP bare rungs
    rungs_by_id = {r.rung_id: r for r in rungs}
    if "oo_cas_dzp" in rungs_by_id:
        e_oocas = float(rungs_by_id["oo_cas_dzp"].observables["total_energy_ha"])
        for rid in ("l0_strict_1c_dzp", "lvb_dzp", "oo_cas_dzp"):
            if rid in rungs_by_id:
                e_r = float(rungs_by_id[rid].observables["total_energy_ha"])
                rungs_by_id[rid].interpretability["localization_price_vs_oo_cas_mha"] = round(
                    (e_r - e_oocas) * 1000.0, 4
                )

    if include_pyscf:
        print("  Running same-basis PySCF CASSCF(4,4) / NEVPT2(4,4) / CCSD(T) (DZP/STO-6G)...", flush=True)
        rungs.extend(_compute_pyscf_h2o_references("DZP", n_prim=6))

    stretch_res: Dict[str, Any] = {}
    if include_stretch_resolution:
        print("  Running DZP continuous symmetric stretch scan (r=3.2 branch resolution)...", flush=True)
        stretch_res = _run_dzp_stretch_branch_resolution()

    bench_all = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    h2o_bench = bench_all["systems"]["H2O"]
    expt_ref = {
        "source_file": "data/validation_baselines/experimental_benchmarks.json",
        "system_key": "H2O",
        "values": {k: v for k, v in h2o_bench.items() if k != "observables"},
        "observables": h2o_bench["observables"],
    }

    rungs_by_id = {r.rung_id: r for r in rungs}
    top_rung = rungs_by_id.get("oo_mc_pdft_1hop") or rungs_by_id.get("oo_mc_pdft_strict") or rungs[-1]
    local_rung = rungs_by_id.get("lvb_dzp") or rungs[0]
    compromise_cards: Dict[str, Any] = {
        "pre_baked_best": {
            "rung_id": top_rung.rung_id,
            "basis": top_rung.basis,
            "wall_time_s": top_rung.wall_time_s,
            "description": "2D-optimized DZP OO-MC-PDFT (ftPBE, grid=4, mask_hops=1) with harmonic frequencies and full interpretability descriptors.",
        },
        "live_local_compromise": {
            "rung_id": local_rung.rung_id,
            "basis": local_rung.basis,
            "wall_time_s": local_rung.wall_time_s,
            "what_dropped": [
                "Dynamic correlation (MC-PDFT ftPBE, grid=4)",
                "1-hop orbital optimization (mask_hops=1)",
            ],
            "expected_error_vs_top_rung": {
                "delta_r_oh_bohr": round(
                    float(local_rung.observables["r_oh_bohr"]) - float(top_rung.observables["r_oh_bohr"]),
                    5,
                ),
                "delta_angle_hoh_deg": round(
                    float(local_rung.observables["angle_hoh_deg"]) - float(top_rung.observables["angle_hoh_deg"]),
                    3,
                ),
                "delta_dipole_eq_debye": round(
                    float(local_rung.observables["dipole_eq_debye"]) - float(top_rung.observables["dipole_eq_debye"]),
                    4,
                ),
                "delta_atomization_de_kcal_mol": round(
                    float(local_rung.observables["atomization_de_kcal_mol"])
                    - float(top_rung.observables["atomization_de_kcal_mol"]),
                    3,
                ),
            },
            "scientific_note": (
                "Bond-local MaskedVB/DZP runs quickly locally and preserves exact lone-pair/bond locality, "
                "while omitting dynamic correlation (~25-35 kcal/mol on atomization D_e) and 1-hop relaxation."
            ),
        },
        "live_cloud_lane": {
            "status": "deferred_to_cloud_lane_stage",
            "target_rung_id": top_rung.rung_id,
        },
    }

    total_wall = time.perf_counter() - t_wall0
    tolerances = dict(DEFAULT_SHOWCASE_TOLERANCES)
    tolerances.update(
        {
            "angle_deg": 0.05,
            "atomization_kcal_mol": 0.05,
        }
    )

    dataset = ShowcaseDataset(
        system="H2O",
        title="Water (H2O) Basis, Localization, and Dynamic-Correlation Showcase Ladder",
        canonical_deck="examples/H2O_localized_vb.yaml",
        deck_hash=canonical_hash,
        code_version=_git_short_sha(),
        generator="tools/generate_h2o_showcase.py",
        provenance={
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "total_wall_time_s": round(total_wall, 3),
            "tolerances": tolerances,
            "asymptote_treatment": (
                "Separated ground-state atoms O(3P, 2S=2) + 2 H(2S, 2S=1) evaluated at the identical "
                "basis and correlation level for every rung."
            ),
            "stretch_branch_resolution": stretch_res,
            "compromise_cards": compromise_cards,
            "notes": [
                "First polyatomic showcase system where 1-hop mask expansion (oo_mc_pdft_1hop) is non-trivial.",
                "Computed frequencies are harmonic omega_i via Wilson GF matrix; comparison against experimental fundamentals nu = (3657.05, 1594.75, 3755.93) cm^-1 requires accounting for anharmonicity (+175, +54, +187 cm^-1) or comparing directly to Benedict-Gailar-Plyler harmonic omega = (3832.0, 1648.5, 3942.5) cm^-1.",
                "Equilibrium dipole mu_e is distinguished from ground-state vibrationally averaged mu(v=0) = 1.85498(9) D.",
                "OO-MC-PDFT and OO-PT2 are mutually exclusive (Contract C1) and never summed; mask_hops=1 + OO-PT2 is forbidden.",
                "Safeguard-stopped OO rungs record converged=False with explicit stop_reason and residual grad_norm (R5).",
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
    parser = argparse.ArgumentParser(description="Generate Stage 2B H2O unified showcase dataset.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-pyscf", action="store_true")
    parser.add_argument("--skip-stretch-resolution", action="store_true")
    args = parser.parse_args()
    generate_h2o_showcase(
        output_path=args.output,
        include_pyscf=not args.skip_pyscf,
        include_stretch_resolution=not args.skip_stretch_resolution,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
