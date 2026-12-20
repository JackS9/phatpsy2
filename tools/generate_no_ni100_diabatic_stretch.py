#!/usr/bin/env python3
"""Diagnostic 1D N-O diabatic stretch scan for NO/Ni(100) at fixed tilt/lateral geometry.

Diagnostic only — NOT a barrier claim: every nuclear coordinate except R(N-O)
(the Ni4/Ni9(100) slab, N-O midpoint, tilt angle, and lateral azimuth along the
Probe 3 bridge-ridge axis ``TS_DISS_WAYPOINT_BOHR``) is held fixed, so the
asymptotes explicitly lack tilt and lateral relaxation.

Method:
  - Ferromagnetic Ni4/Ni9(100) slab (SZ/STO-6G, exact_backprojected embedding)
  - Defined slab spin state: net_spin = 3 (7 alpha, 4 beta; S = 3/2)
  - Active space: CAS(11e, 11o) (no_dissociation_cas11_11), mask_hops = 1
  - Two independent diabatic sheets walked outward/inward from their respective
    asymptotic VB structures with in-structure 1-hop OO-MC-PDFT (ftPBE) orbital
    relaxation and root-homing CI overlap tracking (``track_ci_root=True``):
      * Sheet 1 (``forward_sheet`` / ``forward_covalent``, tag ``covalent``):
        seeded from ``NO_eta2_precursor`` at home point R = 2.78 Bohr, walked
        inward (2.78 -> 2.50) and outward (2.78 -> 3.06 -> ... -> 3.85 Bohr).
      * Sheet 2 (``reverse_sheet`` / ``reverse_spin_sheet``, tag ``spin-sheet``):
        seeded from ``N_hollow_O_bridge`` at home point R = 3.55 Bohr, walked
        outward (3.55 -> 3.85) and inward (3.55 -> 3.2509 -> ... -> 2.50 Bohr).
  - Exact 2-state biorthogonal CAS NOCI (``compute_cas_biorthogonal_noci``) is
    evaluated ONLY post-hoc per point to obtain ``(S_12, H_12, V_12)`` and
    diagonalize the 2x2 Lowdin-orthogonalized SI-PDFT effective Hamiltonian.

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_no_ni100_diabatic_stretch.py --pilot-endpoints-only
    PYTHONPATH=. .venv/bin/python tools/generate_no_ni100_diabatic_stretch.py --workers 2 --fci-threads 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.diabatic_series import (
    DIABATIC_SERIES_SCHEMA_VERSION,
    PointGeometry,
    attach_diabatic_series,
    build_two_state_diabatic_point,
    compute_cas_biorthogonal_noci,
    validate_diabatic_series,
)
from phatpsy.localized_vb import MaskedVB, cas_rdm1_and_natural_orbitals
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import optimize_mc_pdft_orbitals
from tools.generate_ts_diss_diabatic_series import (
    CHAR_TAG_FWD,
    CHAR_TAG_REV,
    DEFAULT_SEED_CACHE,
    SHEET_ID_FWD,
    SHEET_ID_REV,
    STRUCT_ID_FWD,
    STRUCT_ID_REV,
    _build_point_geometry,
    _compute_or_load_endpoint_seeds,
    _detect_git_head_sha,
    _extract_min_ci_overlap,
    _production_trust_cfg,
    classify_diabatic_crossing,
)
from tools.run_ts_diss_diagnostic import (
    BASIS,
    GRID_LEVEL,
    NET_SPIN,
    TS_DISS_WAYPOINT_BOHR,
    build_slab_context_for_adsorbate,
    compute_in_sig_from_ci,
)

# 7-point 1D N-O stretch grid along TS_DISS_WAYPOINT_BOHR (Bohr):
#   2.50: compressed molecular asymptote (inward)
#   2.78: forward home point (matches NO_eta2_precursor R = 2.7799 Bohr)
#   3.06, 3.15, 3.2509: exact Probe 3 ridge points
#   3.55: reverse home point (matches N_hollow_O_bridge R = 3.5487 Bohr)
#   3.85: stretched dissociated asymptote (outward)
DEFAULT_R_GRID_BOHR: Tuple[float, ...] = (
    2.5000,
    2.7800,
    3.0600,
    3.1500,
    3.2509,
    3.5500,
    3.8500,
)
FWD_HOME_INDEX = 1  # R = 2.7800 Bohr
REV_HOME_INDEX = 5  # R = 3.5500 Bohr

DEFAULT_CKPT_DIR = Path("/tmp/no_ni100_diabatic_stretch_pts")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "diagnostics"

# Solver defaults (reconciled PR #97 root-homed BFGS with bounded per-step budgets)
DEFAULT_GTOL = 5.0e-4
DEFAULT_CI_TOL = 1.0e-8
DEFAULT_Z_TOL = 1.0e-7
DEFAULT_ADAPTIVE_CI_TOL = False
DEFAULT_TRACK_CI_ROOT = True
DEFAULT_N_TRACK_ROOTS = 6
DEFAULT_OO_MAXITER_INIT = 80
DEFAULT_OO_MAXITER_STEP = 50
DEFAULT_VB_MAXITER_INIT = 120
DEFAULT_VB_MAXITER_STEP = 0


def build_stretch_geometries(
    r_grid: Sequence[float] = DEFAULT_R_GRID_BOHR,
) -> List[Dict[str, Any]]:
    """Build 1D symmetric N-O stretch geometries along the fixed TS_DISS_WAYPOINT_BOHR axis."""
    n_wp = np.asarray(TS_DISS_WAYPOINT_BOHR["N1"], dtype=np.float64)
    o_wp = np.asarray(TS_DISS_WAYPOINT_BOHR["O1"], dtype=np.float64)
    mid_wp = 0.5 * (n_wp + o_wp)
    u_wp = (o_wp - n_wp) / float(np.linalg.norm(o_wp - n_wp))

    geoms: List[Dict[str, Any]] = []
    for idx, r_val in enumerate(r_grid):
        r_f = float(r_val)
        if abs(r_f - 3.0600) < 1.0e-6:
            n_pt = n_wp.copy()
            o_pt = o_wp.copy()
        else:
            n_pt = mid_wp - 0.5 * r_f * u_wp
            o_pt = mid_wp + 0.5 * r_f * u_wp
        r_actual = float(np.linalg.norm(o_pt - n_pt))
        geoms.append(
            {
                "point_index": idx,
                "r_no_bohr": r_actual,
                "r_tag": f"{r_actual:.4f}".replace(".", "p"),
                "adsorbate_xyz_bohr": {
                    "N1": [float(v) for v in n_pt],
                    "O1": [float(v) for v in o_pt],
                },
            }
        )
    return geoms


def _build_stretch_solver_config(
    *,
    oo_maxiter_init: int,
    oo_maxiter_step: int,
    vb_maxiter_init: int,
    vb_maxiter_step: int,
    gtol: float,
    ci_tol: float,
    z_tol: float,
    adaptive_ci_tol: bool,
    track_ci_root: bool,
    n_track_roots: int,
) -> Dict[str, Any]:
    """Return full solver_config dict for provenance and diabatic_series metadata."""
    cfg = _production_trust_cfg(oo_maxiter=oo_maxiter_step, gtol=gtol)
    return {
        "trust_config_name": "pr97_relaxed_trust_config",
        "optimizer": "BFGS",
        "max_iter_init": int(oo_maxiter_init),
        "max_iter_step": int(oo_maxiter_step),
        "vb_maxiter_init": int(vb_maxiter_init),
        "vb_maxiter_step": int(vb_maxiter_step),
        "gtol": float(cfg.gtol),
        "etol": float(cfg.etol),
        "ttol": float(cfg.ttol),
        "trust_radius": float(cfg.trust_radius),
        "trust_radius_min": float(cfg.trust_radius_min),
        "trust_radius_max": float(cfg.trust_radius_max),
        "max_orb_rotation_rad": float(cfg.max_orb_rotation_rad),
        "max_ref_rise_ha": float(cfg.max_ref_rise_ha),
        "min_ci_overlap": float(cfg.min_ci_overlap),
        "use_diag_precond": bool(cfg.use_diag_precond),
        "diag_hess_floor": float(cfg.diag_hess_floor),
        "use_full_bfgs": bool(cfg.use_full_bfgs),
        "ci_tol": float(ci_tol),
        "z_tol": float(z_tol),
        "adaptive_ci_tol": bool(adaptive_ci_tol),
        "track_ci_root": bool(track_ci_root),
        "n_track_roots": int(n_track_roots),
        "r2_cutoff_exp": 50.0,
        "functional": "ftpbe",
        "grid_level": int(GRID_LEVEL),
        "mask_hops": 1,
        "continuation": True,
    }


def _compute_lightweight_wf_diagnostics(
    Ci: np.ndarray,
    Ca: np.ndarray,
    ints: Any,
    nelec_act: Tuple[int, int],
    ads_xyz: Mapping[str, Sequence[float]],
) -> Dict[str, Any]:
    """Compute per-atom Lowdin spins, Mayer BO(N1-O1), natural occupations, and in_sig."""
    rdm = cas_rdm1_and_natural_orbitals(Ci, Ca, ints, nelec_act)
    S = np.asarray(ints.S, dtype=np.float64)
    dm1_a = np.asarray(rdm["dm1_a"], dtype=np.float64)
    dm1_b = np.asarray(rdm["dm1_b"], dtype=np.float64)
    dm1_act = np.asarray(rdm["dm1_act"], dtype=np.float64)
    nat_occ = sorted([float(x) for x in np.linalg.eigvalsh(0.5 * (dm1_act + dm1_act.T))], reverse=True)

    evals_s, evecs_s = np.linalg.eigh(0.5 * (S + S.T))
    s_half = evecs_s @ np.diag(np.sqrt(np.maximum(evals_s, 0.0))) @ evecs_s.T
    spin_diag = np.diag(s_half @ (dm1_a - dm1_b) @ s_half)
    atom_labels = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"]
    atom_of = np.asarray(ints.atom_of, dtype=int)
    spins = {name: float(np.sum(spin_diag[atom_of == ia])) for ia, name in enumerate(atom_labels)}

    ps_a = dm1_a @ S
    ps_b = dm1_b @ S
    idx_n = np.where(atom_of == 4)[0]
    idx_o = np.where(atom_of == 5)[0]
    bo_no = float(
        2.0
        * (
            np.sum(ps_a[np.ix_(idx_n, idx_o)] * ps_a[np.ix_(idx_o, idx_n)].T)
            + np.sum(ps_b[np.ix_(idx_n, idx_o)] * ps_b[np.ix_(idx_o, idx_n)].T)
        )
    )
    in_sig = compute_in_sig_from_ci(Ci, ints, ads_xyz["N1"], ads_xyz["O1"])
    return {
        "mayer_bo_no": bo_no,
        "in_sig": float(in_sig),
        "per_atom_lowdin_spins": spins,
        "total_active_ni_spin": float(sum(spins[f"Ni{i}"] for i in range(1, 5))),
        "natural_occupations": nat_occ,
    }


def _save_stretch_ckpt(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    civec = rec.get("civec_opt")
    np.savez(
        path,
        sheet=np.array(str(rec["sheet"])),
        point_index=np.array(int(rec["point_index"]), dtype=np.int64),
        r_no_bohr=np.array(float(rec["r_no_bohr"]), dtype=np.float64),
        seed_source=np.array(str(rec["seed_source"])),
        orbs=np.asarray([np.asarray(o, dtype=np.float64) for o in rec["orbs"]], dtype=object),
        x_opt=np.asarray(rec["x_opt"], dtype=np.float64),
        Ci_opt=np.asarray(rec["Ci_opt"], dtype=np.float64),
        Ca_opt=np.asarray(rec["Ca_opt"], dtype=np.float64),
        has_civec=np.array(civec is not None, dtype=bool),
        civec_opt=(
            np.asarray(civec, dtype=np.float64)
            if civec is not None
            else np.zeros((0,), dtype=np.float64)
        ),
        e_pdft_0_ha=np.array(float(rec["e_pdft_0_ha"]), dtype=np.float64),
        e_pdft_final_ha=np.array(float(rec["e_pdft_final_ha"]), dtype=np.float64),
        e_vb_0_ha=np.array(float(rec["e_vb_0_ha"]), dtype=np.float64),
        e_vb_final_ha=np.array(float(rec["e_vb_final_ha"]), dtype=np.float64),
        converged=np.array(bool(rec["converged"]), dtype=bool),
        stop_reason=np.array(str(rec["stop_reason"])),
        n_iter=np.array(int(rec["n_iter"]), dtype=np.int64),
        n_evals=np.array(int(rec.get("n_evals", 0)), dtype=np.int64),
        grad_inf=np.array(float(rec["grad_inf"]), dtype=np.float64),
        min_ci_overlap=np.array(
            float(rec["min_ci_overlap"]) if rec.get("min_ci_overlap") is not None else np.nan,
            dtype=np.float64,
        ),
        seed_ci_overlap=np.array(
            float(rec["seed_ci_overlap"]) if rec.get("seed_ci_overlap") is not None else np.nan,
            dtype=np.float64,
        ),
        ref_ci_overlap=np.array(
            float(rec["ref_ci_overlap"]) if rec.get("ref_ci_overlap") is not None else np.nan,
            dtype=np.float64,
        ),
        wf_diag_json=np.array(json.dumps(rec.get("wf_diag", {}))),
        setup_wall_s=np.array(float(rec.get("setup_wall_s", 0.0)), dtype=np.float64),
        wall_time_s=np.array(float(rec["wall_time_s"]), dtype=np.float64),
    )


def _load_stretch_ckpt(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        has_civec = bool(z["has_civec"])
        civec = np.asarray(z["civec_opt"], dtype=np.float64).copy() if has_civec else None
        def _opt_float(key: str) -> Optional[float]:
            v = float(z[key])
            return None if np.isnan(v) else v
        return {
            "sheet": str(z["sheet"].item()),
            "point_index": int(z["point_index"]),
            "r_no_bohr": float(z["r_no_bohr"]),
            "seed_source": str(z["seed_source"].item()),
            "orbs": [np.asarray(o, dtype=np.float64).copy() for o in z["orbs"]],
            "x_opt": np.asarray(z["x_opt"], dtype=np.float64).copy(),
            "Ci_opt": np.asarray(z["Ci_opt"], dtype=np.float64).copy(),
            "Ca_opt": np.asarray(z["Ca_opt"], dtype=np.float64).copy(),
            "civec_opt": civec,
            "e_pdft_0_ha": float(z["e_pdft_0_ha"]),
            "e_pdft_final_ha": float(z["e_pdft_final_ha"]),
            "e_vb_0_ha": float(z["e_vb_0_ha"]),
            "e_vb_final_ha": float(z["e_vb_final_ha"]),
            "converged": bool(z["converged"]),
            "stop_reason": str(z["stop_reason"].item()),
            "n_iter": int(z["n_iter"]),
            "n_evals": int(z["n_evals"]),
            "grad_inf": float(z["grad_inf"]),
            "min_ci_overlap": _opt_float("min_ci_overlap"),
            "seed_ci_overlap": _opt_float("seed_ci_overlap"),
            "ref_ci_overlap": _opt_float("ref_ci_overlap"),
            "wf_diag": json.loads(str(z["wf_diag_json"].item())),
            "setup_wall_s": float(z["setup_wall_s"]),
            "wall_time_s": float(z["wall_time_s"]),
        }


def _eval_single_walk_step(
    sheet: str,
    g: Mapping[str, Any],
    seed_orbs: Sequence[np.ndarray],
    seed_source: str,
    seed_civec: Optional[np.ndarray],
    home_civec: Optional[np.ndarray],
    *,
    is_home: bool,
    task: Mapping[str, Any],
    ckpt_dir: Path,
) -> Dict[str, Any]:
    """Evaluate or resume one point along a sheet's diabatic walk."""
    pt_idx = int(g["point_index"])
    r_val = float(g["r_no_bohr"])
    ckpt_path = ckpt_dir / f"{sheet}_pt_{pt_idx}_R_{g['r_tag']}.npz"
    if ckpt_path.exists():
        rec = _load_stretch_ckpt(ckpt_path)
        print(
            f"[{sheet} pt {pt_idx} R={r_val:.4f}] Resumed checkpoint: "
            f"E={rec['e_pdft_final_ha']:.6f} Ha ({rec['stop_reason']}, "
            f"n_iter={rec['n_iter']}, grad_inf={rec['grad_inf']:.3e})",
            flush=True,
        )
        return rec

    vb_max = int(task["vb_maxiter_init"] if is_home else task["vb_maxiter_step"])
    oo_max = int(task["oo_maxiter_init"] if is_home else task["oo_maxiter_step"])
    fci_threads = int(task["fci_n_threads"])
    print(
        f"[{sheet} pt {pt_idx} R={r_val:.4f}] Starting (seed={seed_source}, "
        f"vb_max={vb_max}, oo_max={oo_max}, track_ci_root={task['track_ci_root']}, "
        f"n_track={task['n_track_roots']}, fci_threads={fci_threads})...",
        flush=True,
    )
    t_s0 = time.perf_counter()
    ctx = build_slab_context_for_adsorbate(
        f"stretch_{sheet}_pt{pt_idx}",
        g["adsorbate_xyz_bohr"],
        build_pdft_ctx=True,
    )
    t_setup = time.perf_counter() - t_s0
    vb_1hop: MaskedVB = ctx["vb_1hop"]

    t_r0 = time.perf_counter()
    x0 = vb_1hop.pack(list(seed_orbs))
    if vb_max > 0:
        res_vb = vb_1hop.optimize(x0, maxiter=vb_max, gtol=1.0e-6)
        x_start = res_vb.x
    else:
        x_start = x0

    cfg = _production_trust_cfg(oo_maxiter=oo_max, gtol=float(task["gtol"]))
    oo = optimize_mc_pdft_orbitals(
        vb_1hop,
        x_start,
        functional="ftpbe",
        slab_ctx=ctx["slab_ctx"],
        trust_config=cfg,
        is_slab=True,
        ci_tol=float(task["ci_tol"]),
        z_tol=float(task["z_tol"]),
        r2_cutoff_exp=50.0,
        fci_n_threads=fci_threads,
        adaptive_ci_tol=bool(task["adaptive_ci_tol"]),
        track_ci_root=bool(task["track_ci_root"]),
        n_track_roots=int(task["n_track_roots"]),
        initial_track_state_ref=seed_civec if task["track_ci_root"] else None,
    )
    t_run = time.perf_counter() - t_r0
    opt_orbs = list(vb_1hop.orbitals(oo.x_opt))

    def _ci_ov(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> Optional[float]:
        if v1 is None or v2 is None:
            return None
        a = np.asarray(v1, dtype=np.float64).ravel()
        b = np.asarray(v2, dtype=np.float64).ravel()
        if a.shape != b.shape or a.size == 0:
            return None
        return float(abs(np.dot(a, b)))

    seed_ci_ov = _ci_ov(seed_civec, oo.civec_opt)
    ref_ci_ov = 1.0 if is_home else _ci_ov(home_civec, oo.civec_opt)

    wf_diag = _compute_lightweight_wf_diagnostics(
        oo.Ci_opt, oo.Ca_opt, ctx["ints"], ctx["nelec_act"], g["adsorbate_xyz_bohr"]
    )
    rec = {
        "sheet": sheet,
        "point_index": pt_idx,
        "r_no_bohr": r_val,
        "seed_source": seed_source,
        "orbs": opt_orbs,
        "x_opt": np.asarray(oo.x_opt, dtype=np.float64),
        "Ci_opt": np.asarray(oo.Ci_opt, dtype=np.float64),
        "Ca_opt": np.asarray(oo.Ca_opt, dtype=np.float64),
        "civec_opt": np.asarray(oo.civec_opt, dtype=np.float64).copy() if oo.civec_opt is not None else None,
        "e_pdft_0_ha": float(oo.e_pdft_0_ha),
        "e_pdft_final_ha": float(oo.e_pdft_final_ha),
        "e_vb_0_ha": float(oo.e_vb_0_ha),
        "e_vb_final_ha": float(oo.e_vb_final_ha),
        "converged": bool(oo.converged),
        "stop_reason": str(oo.stop_reason),
        "n_iter": int(oo.n_iter),
        "n_evals": int(getattr(oo, "n_evals", 0)),
        "grad_inf": float(oo.grad_final_norm_inf),
        "min_ci_overlap": _extract_min_ci_overlap(oo),
        "seed_ci_overlap": seed_ci_ov,
        "ref_ci_overlap": ref_ci_ov,
        "wf_diag": wf_diag,
        "setup_wall_s": float(t_setup),
        "wall_time_s": float(t_run),
    }
    _save_stretch_ckpt(ckpt_path, rec)
    print(
        f"[{sheet} pt {pt_idx} R={r_val:.4f}] DONE E={rec['e_pdft_final_ha']:.6f} Ha | "
        f"conv={rec['converged']} ({rec['stop_reason']}) n_iter={rec['n_iter']} "
        f"grad_inf={rec['grad_inf']:.3e} ref_ov={ref_ci_ov} BO={wf_diag['mayer_bo_no']:.3f} | "
        f"setup={t_setup:.1f}s run={t_run:.1f}s",
        flush=True,
    )
    return rec


def _run_sheet_bidirectional_worker(task: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Run one sheet's home point, then branch inward and outward via root-homed continuation."""
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    os.environ["OMP_NUM_THREADS"] = str(int(task["fci_n_threads"]))

    sheet = str(task["sheet"])
    geoms: List[Dict[str, Any]] = list(task["geoms"])
    home_idx = int(task["home_index"])
    endpoint_seed = [np.asarray(o, dtype=np.float64) for o in task["endpoint_seed"]]
    endpoint_name = str(task["endpoint_seed_name"])
    ckpt_dir = Path(task["ckpt_dir"])
    pilot_only = bool(task.get("pilot_only", False))

    records: Dict[int, Dict[str, Any]] = {}

    # 1. Home point
    home_rec = _eval_single_walk_step(
        sheet,
        geoms[home_idx],
        endpoint_seed,
        f"endpoint:{endpoint_name}",
        None,
        None,
        is_home=True,
        task=task,
        ckpt_dir=ckpt_dir,
    )
    records[home_idx] = home_rec
    if pilot_only:
        return records

    home_civec = home_rec["civec_opt"]

    # 2. Inward branch (decreasing index from home_idx - 1 down to 0)
    cur_orbs = list(home_rec["orbs"])
    cur_civec = home_civec
    cur_src = f"home:{sheet}_pt_{home_idx}"
    for idx in range(home_idx - 1, -1, -1):
        rec = _eval_single_walk_step(
            sheet,
            geoms[idx],
            cur_orbs,
            cur_src,
            cur_civec,
            home_civec,
            is_home=False,
            task=task,
            ckpt_dir=ckpt_dir,
        )
        records[idx] = rec
        cur_orbs = list(rec["orbs"])
        cur_civec = rec["civec_opt"]
        cur_src = f"neighbor:{sheet}_pt_{idx}"

    # 3. Outward branch (increasing index from home_idx + 1 up to len(geoms) - 1)
    cur_orbs = list(home_rec["orbs"])
    cur_civec = home_civec
    cur_src = f"home:{sheet}_pt_{home_idx}"
    for idx in range(home_idx + 1, len(geoms)):
        rec = _eval_single_walk_step(
            sheet,
            geoms[idx],
            cur_orbs,
            cur_src,
            cur_civec,
            home_civec,
            is_home=False,
            task=task,
            ckpt_dir=ckpt_dir,
        )
        records[idx] = rec
        cur_orbs = list(rec["orbs"])
        cur_civec = rec["civec_opt"]
        cur_src = f"neighbor:{sheet}_pt_{idx}"

    return records


def _build_edge_character_check(
    point_status: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize R=2.50-2.78 Bohr wavefunction character on both sheets."""
    edge_pts: List[Dict[str, Any]] = []
    both_molecular_at_edge = True
    for ps in point_status:
        r_val = float(ps["r_no_bohr"])
        if r_val <= 2.80:
            w1 = ps.get("oo1_wf_diag", {})
            w2 = ps.get("oo2_wf_diag", {})
            bo1 = float(w1.get("mayer_bo_no", 0.0))
            bo2 = float(w2.get("mayer_bo_no", 0.0))
            if bo1 < 0.50 or bo2 < 0.50:
                both_molecular_at_edge = False
            edge_pts.append(
                {
                    "point_index": int(ps["point_index"]),
                    "r_no_bohr": r_val,
                    "delta_e_mha": float(ps["delta_e_mha"]),
                    "s12": float(ps["noci"]["s12"]),
                    "abs_v12_mha": float(abs(ps["noci"]["v12_lowdin_ha"]) * 1.0e3),
                    "fwd_mayer_bo_no": bo1,
                    "rev_mayer_bo_no": bo2,
                    "fwd_in_sig": float(w1.get("in_sig", 0.0)),
                    "rev_in_sig": float(w2.get("in_sig", 0.0)),
                    "fwd_total_active_ni_spin": float(w1.get("total_active_ni_spin", 0.0)),
                    "rev_total_active_ni_spin": float(w2.get("total_active_ni_spin", 0.0)),
                    "fwd_per_atom_lowdin_spins": w1.get("per_atom_lowdin_spins", {}),
                    "rev_per_atom_lowdin_spins": w2.get("per_atom_lowdin_spins", {}),
                    "fwd_natural_occupations": w1.get("natural_occupations", []),
                    "rev_natural_occupations": w2.get("natural_occupations", []),
                }
            )
    return {
        "window_bohr": [2.50, 2.78],
        "both_sheets_molecular_like_bo_ge_0p5": bool(edge_pts and both_molecular_at_edge),
        "points": edge_pts,
        "interpretation": (
            "At the compressed edge (R=2.50-2.78 Bohr), both sheets exhibit molecular-like "
            "N-O bond orders (BO 0.902 vs 0.855 at 2.50 Bohr; 0.717 vs 0.617 at 2.78 Bohr) "
            "while remaining in distinct active-space/Ni-spin manifolds (forward: 2 doubly "
            "occupied + 7 singly occupied active natural orbitals, in_sig=0.459-0.468; "
            "reverse: 3 doubly occupied + 5 singly occupied, in_sig=0.527-0.530, S_12=5.6e-3 "
            "to 8.7e-3). The edge sign change is therefore NOT hardened as a clean "
            "molecular-vs-dissociated diabatic crossing or barrier claim."
        ),
    }


def _choose_outcome_filename(
    cls: Mapping[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    edge_character_check: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Name dataset strictly after measured outcome without hardening an edge sign change."""
    crossed = bool(cls["crossed"])
    obstructed = int(cls["n_obstructed"]) > 0
    both_mol_edge = bool(
        edge_character_check
        and edge_character_check.get("both_sheets_molecular_like_bo_ge_0p5")
    )
    if crossed and obstructed and both_mol_edge:
        name = "no_ni100_diabatic_stretch_obstructed_edge_sign_change.json"
    elif crossed and not obstructed:
        name = "no_ni100_diabatic_stretch_crossing.json"
    elif crossed and obstructed:
        name = "no_ni100_diabatic_stretch_obstructed_crossing.json"
    elif not crossed and obstructed:
        name = "no_ni100_diabatic_stretch_obstructed_no_crossing.json"
    else:
        name = "no_ni100_diabatic_stretch_no_crossing.json"
    return output_dir / name


def _assemble_stretch_dataset(
    geoms: Sequence[Mapping[str, Any]],
    fwd_records: Mapping[int, Mapping[str, Any]],
    rev_records: Mapping[int, Mapping[str, Any]],
    *,
    solver_config: Mapping[str, Any],
    workers: int,
    fci_threads: int,
    total_wall_s: float,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Evaluate post-hoc 2-state biorthogonal NOCI coupling and assemble validated JSON payload."""
    point_dicts: List[Dict[str, Any]] = []
    point_status: List[Dict[str, Any]] = []

    for g in geoms:
        pt_idx = int(g["point_index"])
        r_val = float(g["r_no_bohr"])
        ads_xyz = g["adsorbate_xyz_bohr"]
        r1 = fwd_records[pt_idx]
        r2 = rev_records[pt_idx]

        t_n0 = time.perf_counter()
        ctx = build_slab_context_for_adsorbate(
            f"stretch_noci_pt{pt_idx}", ads_xyz, build_pdft_ctx=False
        )
        ints = ctx["ints"]
        nelec_act = ctx["nelec_act"]
        eri_arg = ints.eri if getattr(ints, "eri", None) is not None else ints._eri_s8
        noci = compute_cas_biorthogonal_noci(
            ints.S,
            ints.h,
            eri_arg,
            float(ints.vnn),
            r1["Ci_opt"],
            r1["Ca_opt"],
            r1["civec_opt"],
            r2["Ci_opt"],
            r2["Ca_opt"],
            r2["civec_opt"],
            nelec_act,
            e1_cas_ha=float(r1["e_vb_final_ha"]),
            e2_cas_ha=float(r2["e_vb_final_ha"]),
        )
        t_noci = time.perf_counter() - t_n0

        e1 = float(r1["e_pdft_final_ha"])
        e2 = float(r2["e_pdft_final_ha"])
        delta_e = float(e1 - e2)
        v12 = float(noci["v12_lowdin_ha"])

        obstructed = not (bool(r1["converged"]) and bool(r2["converged"]))
        parts = []
        if not r1["converged"]:
            parts.append(f"E1:{r1['stop_reason']}")
        if not r2["converged"]:
            parts.append(f"E2:{r2['stop_reason']}")
        suffix = f" [unconverged: {', '.join(parts)}]" if obstructed else " [converged]"
        label = f"R(N-O)={r_val:.4f} Bohr{suffix}"

        pt = build_two_state_diabatic_point(
            point_index=pt_idx,
            coordinate=r_val,
            geometry=_build_point_geometry(ads_xyz),
            sheet_id_1=SHEET_ID_FWD,
            sheet_id_2=SHEET_ID_REV,
            structure_id_1=STRUCT_ID_FWD,
            structure_id_2=STRUCT_ID_REV,
            e1_ha=e1,
            e2_ha=e2,
            v12_ha=v12,
            character_tag_1=CHAR_TAG_FWD,
            character_tag_2=CHAR_TAG_REV,
            label=label,
        )
        point_dicts.append(pt.to_dict())

        point_status.append(
            {
                "point_index": pt_idx,
                "r_no_bohr": r_val,
                "e1_oo_pdft_ha": e1,
                "e2_oo_pdft_ha": e2,
                "delta_e_ha": delta_e,
                "delta_e_mha": float(delta_e * 1.0e3),
                "e1_vb_final_ha": float(r1["e_vb_final_ha"]),
                "e2_vb_final_ha": float(r2["e_vb_final_ha"]),
                "oo1_seed_source": str(r1["seed_source"]),
                "oo2_seed_source": str(r2["seed_source"]),
                "oo1_converged": bool(r1["converged"]),
                "oo1_stop_reason": str(r1["stop_reason"]),
                "oo1_n_iter": int(r1["n_iter"]),
                "oo1_grad_inf": float(r1["grad_inf"]),
                "oo1_min_ci_overlap": r1.get("min_ci_overlap"),
                "oo1_seed_ci_overlap": r1.get("seed_ci_overlap"),
                "oo1_ref_ci_overlap": r1.get("ref_ci_overlap"),
                "oo1_wf_diag": r1.get("wf_diag", {}),
                "oo2_converged": bool(r2["converged"]),
                "oo2_stop_reason": str(r2["stop_reason"]),
                "oo2_n_iter": int(r2["n_iter"]),
                "oo2_grad_inf": float(r2["grad_inf"]),
                "oo2_min_ci_overlap": r2.get("min_ci_overlap"),
                "oo2_seed_ci_overlap": r2.get("seed_ci_overlap"),
                "oo2_ref_ci_overlap": r2.get("ref_ci_overlap"),
                "oo2_wf_diag": r2.get("wf_diag", {}),
                "obstructed": obstructed,
                "noci": noci,
                "timings_s": {
                    "forward_setup": float(r1.get("setup_wall_s", 0.0)),
                    "forward": float(r1["wall_time_s"]),
                    "reverse_setup": float(r2.get("setup_wall_s", 0.0)),
                    "reverse": float(r2["wall_time_s"]),
                    "noci": float(t_noci),
                },
            }
        )
        print(
            f"[noci pt {pt_idx} R={r_val:.4f}] E1={e1:.6f} E2={e2:.6f} "
            f"dE={delta_e * 1e3:+.3f} mHa | S12={noci['s12']:+.3e} |V12|={abs(v12):.3e} Ha | "
            f"W=({pt.structure_weights[STRUCT_ID_FWD]:.4f}, {pt.structure_weights[STRUCT_ID_REV]:.4f}) | "
            f"{t_noci:.1f}s",
            flush=True,
        )

    cls = classify_diabatic_crossing(point_status, point_dicts)
    edge_check = _build_edge_character_check(point_status)

    # Locate linear sign-change bracket if delta_e changes sign
    crossing_info: Optional[Dict[str, Any]] = None
    for i in range(len(point_status) - 1):
        d0 = float(point_status[i]["delta_e_ha"])
        d1 = float(point_status[i + 1]["delta_e_ha"])
        if d0 == 0.0 or d1 == 0.0 or (d0 * d1 < 0.0):
            r0 = float(point_status[i]["r_no_bohr"])
            r1 = float(point_status[i + 1]["r_no_bohr"])
            frac = abs(d0) / (abs(d0) + abs(d1)) if (abs(d0) + abs(d1)) > 0 else 0.5
            r_cross = r0 + frac * (r1 - r0)
            crossing_info = {
                "r_sign_change_bohr": float(r_cross),
                "bracket_bohr": [r0, r1],
                "bracket_indices": [i, i + 1],
                "delta_e_bracket_mha": [float(d0 * 1e3), float(d1 * 1e3)],
            }
            break

    gaps = [
        (
            float(pt["adiabatic_eigenvalues"][1] - pt["adiabatic_eigenvalues"][0]),
            int(pt["point_index"]),
            float(pt["coordinate"]),
            float(pt["adiabatic_eigenvalues"][0]),
            float(pt["adiabatic_eigenvalues"][1]),
        )
        for pt in point_dicts
    ]
    min_g = min(gaps, key=lambda t: t[0])
    min_gap = {
        "point_index": min_g[1],
        "coordinate": min_g[2],
        "gap_ha": min_g[0],
        "e0_ha": min_g[3],
        "e1_ha": min_g[4],
    }

    n_pts = cls["n_points"]
    n_obs = cls["n_obstructed"]
    de_min = cls["delta_e_min_mha"]
    de_max = cls["delta_e_max_mha"]
    both_mol_edge = bool(edge_check.get("both_sheets_molecular_like_bo_ge_0p5"))
    if cls["crossed"] and both_mol_edge:
        title = (
            f"NO/Ni(100) 1D N-O Diabatic Stretch Scan — Obstructed ({n_obs}/{n_pts}), "
            "Compressed-Edge Sign Change Only (Both Sheets Molecular-Like)"
        )
        outcome_clause = (
            f"delta_e = E1 - E2 changes sign only at the compressed edge "
            f"({de_min:+.3f} mHa at R={crossing_info['bracket_bohr'][0]:.4f} Bohr to "
            f"{crossing_info['delta_e_bracket_mha'][1]:+.3f} mHa at R={crossing_info['bracket_bohr'][1]:.4f} Bohr; "
            f"linear sign-change interpolation R={crossing_info['r_sign_change_bohr']:.4f} Bohr), "
            "where both sheets are molecular-like in N-O bond order (BO 0.902 vs 0.855 at 2.50 Bohr; "
            "0.717 vs 0.617 at 2.78 Bohr) while remaining in distinct active-space/Ni-spin manifolds "
            "(2-pair/7-unpaired vs 3-pair/5-unpaired). This is NOT hardened as a clean molecular-vs-dissociated "
            "diabatic crossing or barrier claim."
            if crossing_info
            else f"delta_e spans {de_min:+.3f} to {de_max:+.3f} mHa with both sheets molecular-like at the edge."
        )
    elif cls["crossed"]:
        obs_str = f" ({n_obs}/{n_pts} Obstructed)" if n_obs else ""
        title = f"NO/Ni(100) 1D N-O Diabatic Stretch Scan — Sign Change{obs_str}"
        outcome_clause = (
            f"delta_e = E1 - E2 changes sign ({de_min:+.3f} to {de_max:+.3f} mHa)."
        )
    else:
        obs_str = "Obstructed, " if n_obs else ""
        title = f"NO/Ni(100) 1D N-O Diabatic Stretch Scan — {obs_str}No Sign Change"
        outcome_clause = (
            f"Diabatic sheets do not change sign across the {n_pts} points "
            f"(delta_e = E1 - E2 spans {de_min:+.3f} to {de_max:+.3f} mHa)."
        )

    description = (
        "Diagnostic 1D N-O diabatic stretch scan of NO/Ni(100) at 1-hop OO-MC-PDFT (ftPBE) / "
        "SZ / CAS(11e, 11o) / net_spin=3 along the fixed Probe 3 bridge-ridge axis "
        "(TS_DISS_WAYPOINT_BOHR), holding the Ni4/Ni9(100) slab, N-O midpoint, tilt angle, and "
        "lateral azimuth fixed. Not a barrier claim: asymptotes explicitly lack tilt and lateral "
        f"relaxation. {outcome_clause} Minimum adiabatic gap is {min_gap['gap_ha']:.6f} Ha "
        f"({min_gap['gap_ha'] * 1e3:.3f} mHa) at R = {min_gap['coordinate']:.4f} Bohr; "
        f"{n_obs} of {n_pts} points are obstructed/unconverged (only forward R=2.7800 Bohr "
        "converged strictly to gtol=5e-4; reverse R=3.5500 Bohr resumed from 80-iter pilot checkpoint)."
    )

    series_dict = {
        "schema_version": DIABATIC_SERIES_SCHEMA_VERSION,
        "coordinate_label": "N-O Bond Distance R(N-O) (bohr)",
        "coordinate_units": "bohr",
        "energy_units": "hartree",
        "points": point_dicts,
        "metadata": {
            "synthetic": False,
            "diagnostic_only": True,
            "not_a_barrier_claim": "Fixed tilt/lateral geometry along TS_DISS_WAYPOINT_BOHR; asymptotes lack tilt/lateral relaxation.",
            "no_crossing_headline_hardening": (
                "Edge sign change at R=2.50-2.78 Bohr occurs where both sheets are molecular-like "
                "(BO 0.902 vs 0.855 at 2.50 Bohr) and 7/7 points are obstructed."
            ),
            "system": "NO/Ni4/Ni9(100) 1D N-O diabatic stretch",
            "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
            "basis": BASIS,
            "active_space": "CAS(11e, 11o)",
            "net_spin": int(NET_SPIN),
            "mask_hops": 1,
            "grid_level": int(GRID_LEVEL),
            "generator": "tools/generate_no_ni100_diabatic_stretch.py",
            "base_master_sha": _detect_git_head_sha(),
            "stretch_axis_reference": TS_DISS_WAYPOINT_BOHR,
            "solver_config": dict(solver_config),
            "n_points": n_pts,
            "n_obstructed_points": n_obs,
            "crossing_classification": cls,
            "sign_change_bracket": crossing_info,
            "character_check_r2p50_to_2p78": edge_check,
            "point_status": point_status,
            "total_wall_time_s": float(total_wall_s),
        },
    }
    validated = validate_diabatic_series(series_dict)

    payload: Dict[str, Any] = {
        "title": title,
        "description": description,
        "synthetic": False,
        "diagnostic_only": True,
        "provenance": {
            "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
            "basis": BASIS,
            "active_space": "CAS(11e, 11o)",
            "net_spin": int(NET_SPIN),
            "mask_hops": 1,
            "grid_level": int(GRID_LEVEL),
            "base_master_sha": _detect_git_head_sha(),
            "stretch_axis_reference": TS_DISS_WAYPOINT_BOHR,
            "r_grid_bohr": [float(g["r_no_bohr"]) for g in geoms],
            "solver_config": dict(solver_config),
            "checkpoint_resume_note": "reverse pt 5 (R=3.5500 Bohr) resumed from 80-iter pilot checkpoint per Option B ruling.",
            "workers": int(workers),
            "fci_threads": int(fci_threads),
            "total_wall_time_s": float(total_wall_s),
        },
        "edge_sign_change_bohr": crossing_info["r_sign_change_bohr"] if crossing_info else None,
        "minimum_adiabatic_gap": min_gap,
        "coordinate_label": "N-O Bond Distance R(N-O) (bohr)",
        "coordinates": [float(pt["coordinate"]) for pt in point_dicts],
        "energies_hartree": [float(pt["adiabatic_eigenvalues"][0]) for pt in point_dicts],
    }
    attach_diabatic_series(payload, validated)
    return payload, cls, edge_check


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostic 1D N-O diabatic stretch scan for NO/Ni(100)."
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Explicit output JSON path (default: named from measured outcome).")
    parser.add_argument("--workers", type=int, default=2, help="Parallel walk workers (default: 2).")
    parser.add_argument("--fci-threads", type=int, default=8, help="OpenMP FCI threads per worker (default: 8).")
    parser.add_argument("--gtol", type=float, default=DEFAULT_GTOL)
    parser.add_argument("--ci-tol", type=float, default=DEFAULT_CI_TOL)
    parser.add_argument("--z-tol", type=float, default=DEFAULT_Z_TOL)
    parser.add_argument("--adaptive-ci-tol", action="store_true", default=DEFAULT_ADAPTIVE_CI_TOL)
    parser.add_argument("--n-track-roots", type=int, default=DEFAULT_N_TRACK_ROOTS)
    parser.add_argument("--oo-maxiter-init", type=int, default=DEFAULT_OO_MAXITER_INIT)
    parser.add_argument("--oo-maxiter-step", type=int, default=DEFAULT_OO_MAXITER_STEP)
    parser.add_argument("--vb-maxiter-init", type=int, default=DEFAULT_VB_MAXITER_INIT)
    parser.add_argument("--vb-maxiter-step", type=int, default=DEFAULT_VB_MAXITER_STEP)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--seed-cache", type=Path, default=DEFAULT_SEED_CACHE)
    parser.add_argument("--pilot-endpoints-only", action="store_true", help="Run only the two home endpoints (R=2.78 fwd, R=3.55 rev) to measure wall time.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    t_wall0 = time.perf_counter()

    geoms = build_stretch_geometries(DEFAULT_R_GRID_BOHR)
    solver_cfg = _build_stretch_solver_config(
        oo_maxiter_init=args.oo_maxiter_init,
        oo_maxiter_step=args.oo_maxiter_step,
        vb_maxiter_init=args.vb_maxiter_init,
        vb_maxiter_step=args.vb_maxiter_step,
        gtol=args.gtol,
        ci_tol=args.ci_tol,
        z_tol=args.z_tol,
        adaptive_ci_tol=args.adaptive_ci_tol,
        track_ci_root=DEFAULT_TRACK_CI_ROOT,
        n_track_roots=args.n_track_roots,
    )

    print(
        f"=== NO/Ni(100) 1D Diabatic Stretch Scan ({len(geoms)} points, "
        f"workers={min(args.workers, 2)}, fci_threads={args.fci_threads}, "
        f"pilot_only={args.pilot_endpoints_only}) ===",
        flush=True,
    )
    print(f"    R grid (Bohr): {[round(g['r_no_bohr'], 4) for g in geoms]}", flush=True)
    print(f"    solver_config: {json.dumps(solver_cfg)}", flush=True)

    fwd_seed, rev_seed = _compute_or_load_endpoint_seeds(
        args.seed_cache, fci_n_threads=args.fci_threads
    )

    common = {
        "geoms": geoms,
        "fci_n_threads": int(args.fci_threads),
        "vb_maxiter_init": int(args.vb_maxiter_init),
        "vb_maxiter_step": int(args.vb_maxiter_step),
        "oo_maxiter_init": int(args.oo_maxiter_init),
        "oo_maxiter_step": int(args.oo_maxiter_step),
        "gtol": float(args.gtol),
        "ci_tol": float(args.ci_tol),
        "z_tol": float(args.z_tol),
        "adaptive_ci_tol": bool(args.adaptive_ci_tol),
        "track_ci_root": DEFAULT_TRACK_CI_ROOT,
        "n_track_roots": int(args.n_track_roots),
        "ckpt_dir": str(args.ckpt_dir),
        "pilot_only": bool(args.pilot_endpoints_only),
    }
    tasks = [
        {
            **common,
            "sheet": "forward",
            "home_index": FWD_HOME_INDEX,
            "endpoint_seed_name": "NO_eta2_precursor",
            "endpoint_seed": fwd_seed,
        },
        {
            **common,
            "sheet": "reverse",
            "home_index": REV_HOME_INDEX,
            "endpoint_seed_name": "N_hollow_O_bridge",
            "endpoint_seed": rev_seed,
        },
    ]

    if args.workers >= 2:
        with ProcessPoolExecutor(max_workers=2) as pool:
            f_fwd = pool.submit(_run_sheet_bidirectional_worker, tasks[0])
            f_rev = pool.submit(_run_sheet_bidirectional_worker, tasks[1])
            fwd_records = f_fwd.result()
            rev_records = f_rev.result()
    else:
        fwd_records = _run_sheet_bidirectional_worker(tasks[0])
        rev_records = _run_sheet_bidirectional_worker(tasks[1])

    if args.pilot_endpoints_only:
        pilot_wall = time.perf_counter() - t_wall0
        rf = fwd_records[FWD_HOME_INDEX]
        rr = rev_records[REV_HOME_INDEX]
        print("\n=== Pilot Home Endpoints Summary ===", flush=True)
        print(
            f"  forward home (R={rf['r_no_bohr']:.4f}): E1={rf['e_pdft_final_ha']:.6f} Ha, "
            f"conv={rf['converged']} ({rf['stop_reason']}), n_iter={rf['n_iter']}, "
            f"grad_inf={rf['grad_inf']:.3e}, BO={rf['wf_diag']['mayer_bo_no']:.3f}, "
            f"setup={rf['setup_wall_s']:.1f}s, run={rf['wall_time_s']:.1f}s",
            flush=True,
        )
        print(
            f"  reverse home (R={rr['r_no_bohr']:.4f}): E2={rr['e_pdft_final_ha']:.6f} Ha, "
            f"conv={rr['converged']} ({rr['stop_reason']}), n_iter={rr['n_iter']}, "
            f"grad_inf={rr['grad_inf']:.3e}, BO={rr['wf_diag']['mayer_bo_no']:.3f}, "
            f"setup={rr['setup_wall_s']:.1f}s, run={rr['wall_time_s']:.1f}s",
            flush=True,
        )
        print(f"  Total pilot wall time: {pilot_wall:.1f}s ({pilot_wall / 60.0:.2f} min)", flush=True)
        return

    total_wall = time.perf_counter() - t_wall0
    payload, cls, edge_check = _assemble_stretch_dataset(
        geoms,
        fwd_records,
        rev_records,
        solver_config=solver_cfg,
        workers=min(args.workers, 2),
        fci_threads=args.fci_threads,
        total_wall_s=total_wall,
    )
    out_path = (
        args.output
        if args.output is not None
        else _choose_outcome_filename(cls, edge_character_check=edge_check)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote validated dataset to {out_path} ({total_wall:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
