#!/usr/bin/env python3
"""Generate real ``diabatic_series`` dataset for the NO/Ni(100) TS_diss MECP seam-approach path.

Reads the 7 stored geometries of the ``rerun_root_homing`` leg (iters 19-25)
from ``data/diagnostics/mecp_ts_diss.json`` (read-only input; never overwritten),
recomputes each geometry independently (embarrassingly parallel across path
points) at 1-hop OO-MC-PDFT (ftPBE) / SZ / CAS(11e, 11o) / net_spin=3 production
defaults, evaluates exact 2-state biorthogonal CAS non-orthogonal CI coupling
``(S_12, H_12, V_12)``, diagonalizes the 2x2 Lowdin-orthogonalized SI-PDFT
effective Hamiltonian via LAPACK ``eigh``, and writes a validated
``diabatic_series`` dataset to ``data/diagnostics/ts_diss_diabatic_series.json``.

Note: Under default production safeguards (``max_orb_rotation_rad=0.50``,
``max_ref_rise_ha=0.25``, ``min_ci_overlap=0.70``, ``track_ci_root=False``),
the two sheets do not cross across iters 19-25 (minimum adiabatic gap
``+0.0333 Ha`` at iter 24); use ``--pr97-trust-config`` for the relaxed PR #97
trust-region configuration.

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_ts_diss_diabatic_series.py --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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

# Pin BLAS to 1 thread per process; OpenMP FCI uses explicit fci_n_threads.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.diabatic_series import (
    DIABATIC_SERIES_SCHEMA_VERSION,
    DiabaticSeries,
    PointGeometry,
    attach_diabatic_series,
    build_two_state_diabatic_point,
    compute_cas_biorthogonal_noci,
    validate_diabatic_series,
)
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import default_oo_mc_pdft_trust_config, optimize_mc_pdft_orbitals
from tools.run_no_ni100_dissociation import _ni4_ni9_geometry
from tools.run_ts_diss_diagnostic import (
    BASIS,
    GRID_LEVEL,
    LOCKED_STAGE3_CAS11,
    NET_SPIN,
    build_slab_context_for_adsorbate,
    optimize_endpoint_seed,
)

SOURCE_MECP_JSON = REPO_ROOT / "data" / "diagnostics" / "mecp_ts_diss.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diabatic_series.json"
DEFAULT_CONTINUATION_OUTPUT = (
    REPO_ROOT / "data" / "diagnostics" / "ts_diss_diabatic_series_pr97_continuation.json"
)
DEFAULT_SEED_CACHE = Path("/tmp/phatpsy_ts_diss_diabatic_seeds.npz")
DEFAULT_STRICT_CKPT_DIR = Path("/tmp/ts_diss_diabatic_pts")
DEFAULT_CONTINUATION_CKPT_DIR = Path("/tmp/ts_diss_diabatic_pr97_continuation_pts")

SHEET_ID_FWD = "forward_sheet"
SHEET_ID_REV = "reverse_sheet"
STRUCT_ID_FWD = "forward_covalent"
STRUCT_ID_REV = "reverse_spin_sheet"
CHAR_TAG_FWD = "covalent"
CHAR_TAG_REV = "spin-sheet"

DEFAULT_CI_TOL = 1.0e-7
DEFAULT_Z_TOL = 1.0e-6
DEFAULT_ADAPTIVE_CI_TOL = True
DEFAULT_TRACK_CI_ROOT = False

# Reconciled PR #97 root-homing continuation parameters (audited from
# data/diagnostics/mecp_ts_diss.json::rerun_root_homing_settings and
# tools/run_mecp_ts_diss.py::_eval_sheet_at_ctx / _slab_trust_cfg(root_homing_bfgs=True)).
PR97_CI_TOL = 1.0e-9
PR97_Z_TOL = 1.0e-9
PR97_ADAPTIVE_CI_TOL = True
PR97_OO_GTOL = 5.0e-4
PR97_OO_MAXITER_INIT = 180
PR97_OO_MAXITER_STEP = 100
PR97_VB_MAXITER_INIT = 120
PR97_VB_MAXITER_STEP = 0
PR97_TRACK_CI_ROOT = True
PR97_N_TRACK_ROOTS = 8

PR97_REPRODUCIBILITY_FLAG = (
    "PR #97 iter-25 reproducibility gap (~8.89 mHa): finalized mecp.energy_diff_ha "
    "in data/diagnostics/mecp_ts_diss.json is +0.007364 Ha (+7.36 mHa) vs "
    "mecp_history iter 25 delta_e_ha = -0.001522 Ha (-1.52 mHa). PR #97 MECP was "
    "not converged (cusp_obstruction_reverse_sheet, reverse-sheet E2 cusp, tangent "
    "grad inf 3.55e-2 vs 1e-3 bar). This dataset evaluates the 7 fixed stored "
    "geometries only and makes no barrier or MECP-convergence claims."
)

DEFAULT_TITLE = (
    "NO/Ni(100) TS_diss Diabatic Series — Seam Approach, No Crossing Under Production Safeguards"
)
DEFAULT_DESCRIPTION = (
    "Real 1-hop OO-MC-PDFT (ftPBE) / SZ / CAS(11e, 11o) / net_spin=3 two-sheet "
    "state-interaction diabatic series evaluated at the 7 stored geometries of the "
    "MECP rerun_root_homing path (iters 19-25 of data/diagnostics/mecp_ts_diss.json). "
    "Sheets do not cross in this dataset under default production safeguards "
    "(max_orb_rotation_rad=0.50, max_ref_rise_ha=0.25, min_ci_overlap=0.70, "
    "track_ci_root=False): delta_e_ha remains +0.033 to +0.081 Ha across all 7 points "
    "(reverse-sheet weight ~0.999995 everywhere, all 7 points obstructed/unconverged, "
    "E1 stopping on interpretability_rotation_guard ~150 mHa above its PR #97 relaxed "
    "basin), with a minimum adiabatic gap of +0.0333 Ha at iter 24. Evaluating the "
    "crossing under the relaxed PR #97 trust-region config with root-homed "
    "continuation is a separate, pending calculation."
)


def _validate_output_path(output: Path, *, allow_strict_overwrite: bool) -> None:
    """Guard read-only source MECP JSON and (outside strict mode) the strict-config dataset."""
    resolved = output.resolve()
    if resolved == SOURCE_MECP_JSON.resolve():
        raise ValueError(
            f"Refusing to overwrite read-only source MECP dataset: {SOURCE_MECP_JSON}"
        )
    if not allow_strict_overwrite and resolved == DEFAULT_OUTPUT.resolve():
        raise ValueError(
            f"Refusing to overwrite the strict-config dataset ({DEFAULT_OUTPUT}) "
            "in PR #97 / continuation mode; pass a distinct -o/--output path "
            f"(e.g. {DEFAULT_CONTINUATION_OUTPUT})."
        )


def _detect_git_head_sha() -> str:
    """Return current git HEAD SHA or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _build_solver_config(
    *,
    use_pr97_cfg: bool = False,
    oo_maxiter: int = 40,
    gtol: float = 1.0e-4,
    ci_tol: float = DEFAULT_CI_TOL,
    z_tol: float = DEFAULT_Z_TOL,
    adaptive_ci_tol: bool = DEFAULT_ADAPTIVE_CI_TOL,
    track_ci_root: bool = DEFAULT_TRACK_CI_ROOT,
    n_track_roots: Optional[int] = None,
    oo_maxiter_init: Optional[int] = None,
    oo_maxiter_step: Optional[int] = None,
    vb_maxiter_init: Optional[int] = None,
    vb_maxiter_step: Optional[int] = None,
    continuation: bool = False,
) -> Dict[str, Any]:
    """Return the exact OO-MC-PDFT solver configuration dict for provenance/metadata."""
    cfg = _production_trust_cfg(oo_maxiter=oo_maxiter, gtol=gtol) if use_pr97_cfg else default_oo_mc_pdft_trust_config()
    use_lbfgs = bool(getattr(cfg, "use_lbfgs", False))
    use_full_bfgs = bool(getattr(cfg, "use_full_bfgs", False))
    optimizer = "L-BFGS" if use_lbfgs else ("BFGS" if use_full_bfgs else "steepest_descent")
    out: Dict[str, Any] = {
        "trust_config_name": "pr97_relaxed_trust_config" if use_pr97_cfg else "default_oo_mc_pdft_trust_config",
        "optimizer": optimizer,
        "max_iter": int(cfg.max_iter),
        "gtol": float(cfg.gtol),
        "etol": float(cfg.etol),
        "ttol": float(cfg.ttol),
        "trust_radius": float(cfg.trust_radius),
        "trust_radius_min": float(cfg.trust_radius_min),
        "trust_radius_max": float(cfg.trust_radius_max),
        "max_orb_rotation_rad": float(cfg.max_orb_rotation_rad),
        "max_ref_rise_ha": float(cfg.max_ref_rise_ha),
        "min_ci_overlap": float(cfg.min_ci_overlap),
        "ci_tol": float(ci_tol),
        "z_tol": float(z_tol),
        "adaptive_ci_tol": bool(adaptive_ci_tol),
        "track_ci_root": bool(track_ci_root),
    }
    if use_lbfgs:
        out["lbfgs_memory"] = int(getattr(cfg, "lbfgs_memory", 8))
    if n_track_roots is not None:
        out["n_track_roots"] = int(n_track_roots)
    if continuation:
        out["continuation"] = True
        out["oo_maxiter_init"] = int(oo_maxiter_init if oo_maxiter_init is not None else oo_maxiter)
        out["oo_maxiter_step"] = int(oo_maxiter_step if oo_maxiter_step is not None else oo_maxiter)
        out["vb_maxiter_init"] = int(vb_maxiter_init if vb_maxiter_init is not None else 0)
        out["vb_maxiter_step"] = int(vb_maxiter_step if vb_maxiter_step is not None else 0)
    return out


def classify_diabatic_crossing(
    point_status: Sequence[Mapping[str, Any]],
    point_dicts: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Classify whether sheets genuinely cross: delta_e sign change AND corresponding weight swap."""
    if len(point_status) != len(point_dicts):
        raise ValueError("point_status and point_dicts must have the same length")
    deltas = [float(s["delta_e_ha"]) for s in point_status]
    w_fwd = [float(p["structure_weights"][STRUCT_ID_FWD]) for p in point_dicts]
    w_rev = [float(p["structure_weights"][STRUCT_ID_REV]) for p in point_dicts]

    has_neg = any(d < 0.0 for d in deltas)
    has_pos = any(d > 0.0 for d in deltas)
    delta_e_changes_sign = bool(has_neg and has_pos)

    fwd_dom_any = any(wf > wr for wf, wr in zip(w_fwd, w_rev))
    rev_dom_any = any(wr > wf for wf, wr in zip(w_fwd, w_rev))
    weights_swap = bool(fwd_dom_any and rev_dom_any)

    fwd_dom_when_neg = any(d < 0.0 and wf > wr for d, wf, wr in zip(deltas, w_fwd, w_rev))
    rev_dom_when_pos = any(d > 0.0 and wr > wf for d, wf, wr in zip(deltas, w_fwd, w_rev))
    weights_swap_correspondingly = bool(fwd_dom_when_neg and rev_dom_when_pos)

    crossed = bool(delta_e_changes_sign and weights_swap_correspondingly)
    n_obstructed = sum(1 for s in point_status if bool(s.get("obstructed", False)))
    return {
        "crossed": crossed,
        "delta_e_changes_sign": delta_e_changes_sign,
        "weights_swap": weights_swap,
        "weights_swap_correspondingly": weights_swap_correspondingly,
        "delta_e_min_ha": float(min(deltas)) if deltas else 0.0,
        "delta_e_max_ha": float(max(deltas)) if deltas else 0.0,
        "delta_e_min_mha": float(min(deltas) * 1.0e3) if deltas else 0.0,
        "delta_e_max_mha": float(max(deltas) * 1.0e3) if deltas else 0.0,
        "n_points": len(point_status),
        "n_obstructed": n_obstructed,
    }


def build_continuation_title_and_description(
    point_status: Sequence[Mapping[str, Any]],
    point_dicts: Sequence[Mapping[str, Any]],
    *,
    min_gap: Optional[Mapping[str, Any]],
    walk_directions: Mapping[str, str],
) -> Tuple[str, str, Dict[str, Any]]:
    """Generate honest title/description strictly from computed crossing & obstruction results."""
    cls = classify_diabatic_crossing(point_status, point_dicts)
    n_pts = cls["n_points"]
    n_obs = cls["n_obstructed"]
    de_min_mha = cls["delta_e_min_mha"]
    de_max_mha = cls["delta_e_max_mha"]

    if min_gap is not None and "gap_ha" in min_gap:
        gap_ha = float(min_gap["gap_ha"])
        gap_idx = int(min_gap.get("point_index", 0))
        gap_iter = (
            int(point_status[gap_idx]["source_iter"])
            if 0 <= gap_idx < len(point_status) and "source_iter" in point_status[gap_idx]
            else gap_idx
        )
        gap_str = f"{gap_ha:.6f} Ha ({gap_ha * 1.0e3:.3f} mHa) at iter {gap_iter}"
    else:
        gap_str = "unavailable"

    if cls["crossed"]:
        obs_tag = f" ({n_obs}/{n_pts} Obstructed)" if n_obs > 0 else ""
        title = (
            f"NO/Ni(100) TS_diss Diabatic Series — Root-Homed Continuation, "
            f"Crossing Under PR #97 Trust Config{obs_tag}"
        )
        crossing_sentence = (
            f"Diabatic sheets cross across the {n_pts} points: delta_e_ha = E1 - E2 changes sign "
            f"({de_min_mha:+.2f} to {de_max_mha:+.2f} mHa) and adiabatic ground-state structure "
            "weights swap correspondingly between forward_covalent and reverse_spin_sheet."
        )
    else:
        obs_tag = "Obstructed, " if n_obs > 0 else ""
        title = (
            f"NO/Ni(100) TS_diss Diabatic Series — Root-Homed Continuation, "
            f"{obs_tag}No Crossing Under PR #97 Trust Config"
        )
        reasons: List[str] = []
        if not cls["delta_e_changes_sign"]:
            reasons.append(f"delta_e_ha does not change sign ({de_min_mha:+.2f} to {de_max_mha:+.2f} mHa)")
        if not cls["weights_swap_correspondingly"]:
            reasons.append("structure weights do not swap correspondingly with the lower sheet")
        crossing_sentence = (
            f"Sheets do not satisfy the crossing criterion across the {n_pts} points "
            f"({'; '.join(reasons)})."
        )

    fwd_dir = walk_directions.get(SHEET_ID_FWD, "19->25")
    rev_dir = walk_directions.get(SHEET_ID_REV, "25->19")
    description = (
        "Real 1-hop OO-MC-PDFT (ftPBE) / SZ / CAS(11e, 11o) / net_spin=3 two-sheet "
        "state-interaction diabatic series evaluated at the 7 fixed stored geometries of the "
        "MECP rerun_root_homing path (iters 19-25 of data/diagnostics/mecp_ts_diss.json) using "
        f"sequential root-homed continuation (forward walk {fwd_dir}, reverse walk {rev_dir}) "
        "under the relaxed PR #97 BFGS trust-region configuration with track_ci_root=True. "
        f"{crossing_sentence} Minimum adiabatic gap is {gap_str}; {n_obs} of {n_pts} points are "
        "obstructed/unconverged (labeled per point and in point_status). This is a diabatic "
        "series at fixed stored geometries, not a seam optimization; no barrier or "
        "MECP-convergence claims are made."
    )
    return title, description, cls


def _vec_to_xyz(x: Sequence[float]) -> Dict[str, List[float]]:
    v = [float(c) for c in x]
    return {"N1": v[0:3], "O1": v[3:6]}


def _load_mecp_seam_geometries(
    source_path: Path = SOURCE_MECP_JSON,
    iter_min: int = 19,
    iter_max: int = 25,
) -> List[Dict[str, Any]]:
    """Read-only extraction of stored MECP rerun_root_homing geometries (iters 19-25)."""
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    hist = raw.get("mecp_history", [])
    selected = [
        h for h in hist if iter_min <= int(h.get("iter", -1)) <= iter_max
    ]
    selected.sort(key=lambda h: int(h["iter"]))
    if not selected:
        raise ValueError(
            f"No mecp_history entries in [{iter_min}, {iter_max}] found in {source_path}"
        )

    out: List[Dict[str, Any]] = []
    cum_arc = 0.0
    prev_x: Optional[np.ndarray] = None
    for idx, h in enumerate(selected):
        x_vec = np.asarray(h["x"], dtype=np.float64).ravel()
        if prev_x is not None:
            cum_arc += float(np.linalg.norm(x_vec - prev_x))
        prev_x = x_vec
        out.append(
            {
                "point_index": idx,
                "source_iter": int(h["iter"]),
                "arc_length_bohr": float(cum_arc),
                "r_no_bohr": float(h["r_no_bohr"]),
                "x": [float(v) for v in x_vec],
                "adsorbate_xyz_bohr": _vec_to_xyz(x_vec),
                "source_e1_ha": float(h["e1_ha"]),
                "source_e2_ha": float(h["e2_ha"]),
                "source_delta_e_ha": float(h["delta_e_ha"]),
                "source_oo1_converged": bool(h.get("oo1_converged", False)),
                "source_oo1_stop_reason": str(h.get("oo1_stop_reason", "unknown")),
                "source_oo2_converged": bool(h.get("oo2_converged", False)),
                "source_oo2_stop_reason": str(h.get("oo2_stop_reason", "unknown")),
            }
        )
    return out


def _build_point_geometry(ads_xyz: Mapping[str, Sequence[float]]) -> PointGeometry:
    """Construct compact 15-atom Ni(100) + NO PointGeometry in Bohr."""
    a_ni, s_ni = _ni4_ni9_geometry(BASIS)
    elements: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    labels: List[str] = []
    for atom in a_ni:
        elements.append(atom.element)
        coords.append((float(atom.xyz[0]), float(atom.xyz[1]), float(atom.xyz[2])))
        labels.append(atom.id)
    for aid, elem in (("N1", "N"), ("O1", "O")):
        xyz = ads_xyz[aid]
        elements.append(elem)
        coords.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        labels.append(aid)
    for idx, atom in enumerate(s_ni, start=1):
        elements.append(atom.element)
        coords.append((float(atom.xyz[0]), float(atom.xyz[1]), float(atom.xyz[2])))
        labels.append(atom.id or f"Ni_spec{idx}")
    return PointGeometry(
        elements=tuple(elements),
        coords_bohr=tuple(coords),
        units="bohr",
        atom_labels=tuple(labels),
    )


def _production_trust_cfg(oo_maxiter: int = 40, gtol: float = 1.0e-4) -> MaskedTrustRegionConfig:
    """Production root-homing BFGS trust-region config (matches PR #97 + PR #100)."""
    return MaskedTrustRegionConfig(
        max_iter=int(oo_maxiter),
        etol=1.0e-5,
        gtol=float(gtol),
        ttol=1.0e-4,
        trust_radius=0.15,
        trust_radius_min=1.0e-5,
        trust_radius_max=0.35,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=1.0,
        max_orb_rotation_rad=2.0,
        min_ci_overlap=0.70,
        use_diag_precond=True,
        diag_hess_floor=0.10,
        use_lbfgs=False,
        use_full_bfgs=True,
    )


def _compute_or_load_endpoint_seeds(
    cache_path: Path,
    *,
    fci_n_threads: int = 4,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Compute or load the two endpoint orbital seeds (NO_eta2_precursor, N_hollow_O_bridge)."""
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        fwd = [np.asarray(o, dtype=np.float64) for o in z["fwd_orbs"]]
        rev = [np.asarray(o, dtype=np.float64) for o in z["rev_orbs"]]
        print(f"[seeds] Loaded cached endpoint seeds from {cache_path}", flush=True)
        return fwd, rev

    t0 = time.perf_counter()
    d11 = json.loads(LOCKED_STAGE3_CAS11.read_text(encoding="utf-8"))
    eta2_xyz = {
        k: [float(v) for v in d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"][k]]
        for k in ("N1", "O1")
    }
    prod_xyz = {
        k: [float(v) for v in d11["stationary_points"]["N_hollow_O_bridge"]["adsorbate_xyz_bohr"][k]]
        for k in ("N1", "O1")
    }

    print("[seeds] Computing NO_eta2_precursor (forward) endpoint seed...", flush=True)
    fwd_seed = optimize_endpoint_seed("NO_eta2_precursor", eta2_xyz)
    ctx_eta2 = build_slab_context_for_adsorbate("NO_eta2_precursor_1hop", eta2_xyz, build_pdft_ctx=True)
    vb_e2: MaskedVB = ctx_eta2["vb_1hop"]
    res_vb_e2 = vb_e2.optimize(vb_e2.pack(fwd_seed), maxiter=200, gtol=1.0e-6)
    oo_e2 = optimize_mc_pdft_orbitals(
        vb_e2,
        res_vb_e2.x,
        functional="ftpbe",
        slab_ctx=ctx_eta2["slab_ctx"],
        trust_config=_production_trust_cfg(oo_maxiter=15, gtol=1.0e-4),
        is_slab=True,
        ci_tol=1.0e-9,
        z_tol=1.0e-9,
        r2_cutoff_exp=50.0,
        fci_n_threads=fci_n_threads,
        track_ci_root=True,
        n_track_roots=8,
    )
    fwd_orbs = vb_e2.orbitals(oo_e2.x_opt)
    print(
        f"[seeds] Forward seed done: E_OO={oo_e2.e_pdft_final_ha:.6f} Ha "
        f"(stop={oo_e2.stop_reason}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    t1 = time.perf_counter()
    print("[seeds] Computing N_hollow_O_bridge (reverse) endpoint seed...", flush=True)
    rev_orbs = list(optimize_endpoint_seed("N_hollow_O_bridge", prod_xyz))
    print(f"[seeds] Reverse seed done ({time.perf_counter() - t1:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        fwd_orbs=np.asarray([np.asarray(o, dtype=np.float64) for o in fwd_orbs], dtype=object),
        rev_orbs=np.asarray([np.asarray(o, dtype=np.float64) for o in rev_orbs], dtype=object),
    )
    return fwd_orbs, rev_orbs


def _eval_single_point_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Independent per-point single-point evaluation (safe for ProcessPoolExecutor)."""
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    fci_threads = int(task["fci_n_threads"])
    os.environ["OMP_NUM_THREADS"] = str(fci_threads)

    t0 = time.perf_counter()
    pt_meta = task["point_meta"]
    ads_xyz = pt_meta["adsorbate_xyz_bohr"]
    src_iter = int(pt_meta["source_iter"])
    fwd_seed = [np.asarray(o, dtype=np.float64) for o in task["fwd_seed"]]
    rev_seed = [np.asarray(o, dtype=np.float64) for o in task["rev_seed"]]
    vb_maxiter = int(task["vb_maxiter"])
    oo_maxiter = int(task["oo_maxiter"])
    gtol = float(task["gtol"])

    ctx = build_slab_context_for_adsorbate(
        f"mecp_iter_{src_iter}", ads_xyz, build_pdft_ctx=True
    )
    t_setup = time.perf_counter() - t0
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    ints = ctx["ints"]
    nelec_act = ctx["nelec_act"]

    use_pr97_cfg = bool(task.get("pr97_trust_config", False))

    def _run_sheet(seed_orbs: List[np.ndarray], label: str) -> Tuple[Any, float, float]:
        ts = time.perf_counter()
        x0 = vb_1hop.pack(seed_orbs)
        if vb_maxiter > 0:
            res_vb = vb_1hop.optimize(x0, maxiter=vb_maxiter, gtol=1.0e-6)
            x_start = res_vb.x
            e_vb = float(res_vb.fun)
        else:
            x_start = x0
            e_vb = float(vb_1hop.energy(x_start))
        cfg = _production_trust_cfg(oo_maxiter=oo_maxiter, gtol=gtol) if use_pr97_cfg else None
        oo = optimize_mc_pdft_orbitals(
            vb_1hop,
            x_start,
            functional="ftpbe",
            slab_ctx=ctx["slab_ctx"],
            trust_config=cfg,
            is_slab=True,
            ci_tol=DEFAULT_CI_TOL,
            z_tol=DEFAULT_Z_TOL,
            r2_cutoff_exp=50.0,
            fci_n_threads=fci_threads,
            adaptive_ci_tol=DEFAULT_ADAPTIVE_CI_TOL,
            track_ci_root=DEFAULT_TRACK_CI_ROOT,
        )
        return oo, e_vb, time.perf_counter() - ts

    oo1, e_vb1, t_fwd = _run_sheet(fwd_seed, "forward")
    oo2, e_vb2, t_rev = _run_sheet(rev_seed, "reverse")

    # Checkpoint converged/stopped sheet wavefunctions before NOCI
    ckpt_dir = Path(task.get("ckpt_dir", DEFAULT_STRICT_CKPT_DIR))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        ckpt_dir / f"iter_{src_iter}.npz",
        Ci1=np.asarray(oo1.Ci_opt, dtype=np.float64),
        Ca1=np.asarray(oo1.Ca_opt, dtype=np.float64),
        c1=np.asarray(oo1.civec_opt, dtype=np.float64),
        Ci2=np.asarray(oo2.Ci_opt, dtype=np.float64),
        Ca2=np.asarray(oo2.Ca_opt, dtype=np.float64),
        c2=np.asarray(oo2.civec_opt, dtype=np.float64),
        e1_pdft=np.array(float(oo1.e_pdft_final_ha), dtype=np.float64),
        e2_pdft=np.array(float(oo2.e_pdft_final_ha), dtype=np.float64),
        e1_vb=np.array(float(oo1.e_vb_final_ha), dtype=np.float64),
        e2_vb=np.array(float(oo2.e_vb_final_ha), dtype=np.float64),
    )

    # Exact 2-state biorthogonal CAS NOCI overlap & coupling at this geometry
    t_noci0 = time.perf_counter()
    e_const = float(ints.vnn)
    eri_arg = ints.eri if getattr(ints, "eri", None) is not None else ints._eri_s8
    noci = compute_cas_biorthogonal_noci(
        ints.S,
        ints.h,
        eri_arg,
        e_const,
        oo1.Ci_opt,
        oo1.Ca_opt,
        oo1.civec_opt,
        oo2.Ci_opt,
        oo2.Ca_opt,
        oo2.civec_opt,
        nelec_act,
        e1_cas_ha=float(oo1.e_vb_final_ha),
        e2_cas_ha=float(oo2.e_vb_final_ha),
    )
    t_noci = time.perf_counter() - t_noci0

    e1_pdft = float(oo1.e_pdft_final_ha)
    e2_pdft = float(oo2.e_pdft_final_ha)
    v12_ha = float(noci["v12_lowdin_ha"])

    obstructed = not (bool(oo1.converged) and bool(oo2.converged))
    status_parts: List[str] = []
    if not oo1.converged:
        status_parts.append(f"E1:{oo1.stop_reason}")
    if not oo2.converged:
        status_parts.append(f"E2:{oo2.stop_reason}")
    status_suffix = f" [unconverged: {', '.join(status_parts)}]" if obstructed else " [converged]"
    point_label = f"MECP iter {src_iter} (R={pt_meta['r_no_bohr']:.4f} Bohr){status_suffix}"

    geom = _build_point_geometry(ads_xyz)
    pt = build_two_state_diabatic_point(
        point_index=int(pt_meta["point_index"]),
        coordinate=float(pt_meta["arc_length_bohr"]),
        geometry=geom,
        sheet_id_1=SHEET_ID_FWD,
        sheet_id_2=SHEET_ID_REV,
        structure_id_1=STRUCT_ID_FWD,
        structure_id_2=STRUCT_ID_REV,
        e1_ha=e1_pdft,
        e2_ha=e2_pdft,
        v12_ha=v12_ha,
        character_tag_1=CHAR_TAG_FWD,
        character_tag_2=CHAR_TAG_REV,
        label=point_label,
    )

    wall_total = time.perf_counter() - t0
    status_record = {
        "point_index": int(pt_meta["point_index"]),
        "source_iter": src_iter,
        "r_no_bohr": float(pt_meta["r_no_bohr"]),
        "arc_length_bohr": float(pt_meta["arc_length_bohr"]),
        "e1_oo_pdft_ha": e1_pdft,
        "e2_oo_pdft_ha": e2_pdft,
        "delta_e_ha": float(e1_pdft - e2_pdft),
        "e1_vb_final_ha": float(oo1.e_vb_final_ha),
        "e2_vb_final_ha": float(oo2.e_vb_final_ha),
        "oo1_converged": bool(oo1.converged),
        "oo1_stop_reason": str(oo1.stop_reason),
        "oo1_n_iter": int(oo1.n_iter),
        "oo1_grad_inf": float(oo1.grad_final_norm_inf),
        "oo2_converged": bool(oo2.converged),
        "oo2_stop_reason": str(oo2.stop_reason),
        "oo2_n_iter": int(oo2.n_iter),
        "oo2_grad_inf": float(oo2.grad_final_norm_inf),
        "obstructed": obstructed,
        "noci": noci,
        "timings_s": {
            "setup": float(t_setup),
            "forward": float(t_fwd),
            "reverse": float(t_rev),
            "noci": float(t_noci),
            "total": float(wall_total),
        },
    }
    print(
        f"[iter {src_iter}] R={pt_meta['r_no_bohr']:.4f} Bohr | "
        f"E1={e1_pdft:.6f} ({oo1.stop_reason}) E2={e2_pdft:.6f} ({oo2.stop_reason}) | "
        f"dE={e1_pdft - e2_pdft:+.6f} Ha | S12={noci['s12']:+.4e} V12={v12_ha:+.4e} Ha | "
        f"W=({pt.structure_weights[STRUCT_ID_FWD]:.3f}, {pt.structure_weights[STRUCT_ID_REV]:.3f}) | "
        f"{wall_total:.1f}s",
        flush=True,
    )
    return {
        "point_index": int(pt_meta["point_index"]),
        "point_dict": pt.to_dict(),
        "status": status_record,
    }


def _config_reconciliation_record(
    *,
    gtol: float,
    ci_tol: float,
    z_tol: float,
    adaptive_ci_tol: bool,
    oo_maxiter_init: int,
    oo_maxiter_step: int,
    vb_maxiter_init: int,
    vb_maxiter_step: int,
    track_ci_root: bool,
    n_track_roots: int,
) -> Dict[str, Any]:
    """Document explicit Gate 1 reconciliation between PR #97 MECP and generator defaults."""
    return {
        "source_pr97": (
            "data/diagnostics/mecp_ts_diss.json::rerun_root_homing_settings and "
            "tools/run_mecp_ts_diss.py::_eval_sheet_at_ctx / _slab_trust_cfg(root_homing_bfgs=True)"
        ),
        "source_generator_defaults": "tools/generate_ts_diss_diabatic_series.py (PR #102)",
        "parameters": {
            "ci_tol": {
                "pr97": PR97_CI_TOL,
                "generator_default": DEFAULT_CI_TOL,
                "chosen": float(ci_tol),
                "rationale": "Match PR #97 root-homing Davidson accuracy.",
            },
            "z_tol": {
                "pr97": PR97_Z_TOL,
                "generator_default": DEFAULT_Z_TOL,
                "chosen": float(z_tol),
                "rationale": "Match PR #97 Z-vector accuracy for root-homed BFGS.",
            },
            "adaptive_ci_tol": {
                "pr97": True,
                "generator_default": DEFAULT_ADAPTIVE_CI_TOL,
                "chosen": bool(adaptive_ci_tol),
                "rationale": (
                    "run_mecp_ts_diss.py omitted adaptive_ci_tol (default True in "
                    "optimize_mc_pdft_orbitals); with track_ci_root=True, _resolve_tols "
                    "clamps eff_ci_tol/eff_z_tol <= 1e-9 and tightens to 1e-11/1e-12 near convergence."
                ),
            },
            "gtol": {
                "pr97": PR97_OO_GTOL,
                "generator_default": 1.0e-4,
                "chosen": float(gtol),
                "rationale": "Match PR #97 rerun_root_homing_settings.oo_gtol.",
            },
            "oo_maxiter": {
                "pr97": {"init": PR97_OO_MAXITER_INIT, "step": PR97_OO_MAXITER_STEP},
                "generator_default": 40,
                "chosen": {"init": int(oo_maxiter_init), "step": int(oo_maxiter_step)},
                "rationale": (
                    "Match PR #97 budgets; iter 19 required 155 (fwd) and 129 (rev) OO iters "
                    "in PR #97, so generator default 40 would truncate the initial step."
                ),
            },
            "vb_maxiter": {
                "pr97": {"init": PR97_VB_MAXITER_INIT, "step": PR97_VB_MAXITER_STEP},
                "generator_default": 0,
                "chosen": {"init": int(vb_maxiter_init), "step": int(vb_maxiter_step)},
                "rationale": (
                    "Initial 1-hop MaskedVB adaptation at each walk's home endpoint (matching "
                    "PR #97 vb_maxiter_initial_adapt=120), then direct OO-MC-PDFT warm start "
                    "(vb_maxiter=0) on all subsequent points to avoid resetting warm orbitals uphill."
                ),
            },
            "track_ci_root": {
                "pr97": True,
                "generator_default": DEFAULT_TRACK_CI_ROOT,
                "chosen": bool(track_ci_root),
                "rationale": "Enable root-homing Davidson across each continuation walk.",
            },
            "n_track_roots": {
                "pr97": PR97_N_TRACK_ROOTS,
                "generator_default": None,
                "chosen": int(n_track_roots),
                "rationale": "Match PR #97 rerun_root_homing_settings.n_track_roots=8.",
            },
            "trust_region": {
                "pr97": "full BFGS, max_orb_rotation_rad=2.0, max_ref_rise_ha=1.0, min_ci_overlap=0.70, etol=1e-5",
                "generator_default": "default_oo_mc_pdft_trust_config (L-BFGS, 0.50 rad, 0.25 Ha, 0.70, etol=1e-6)",
                "chosen": "_production_trust_cfg (exact match to _slab_trust_cfg(root_homing_bfgs=True))",
                "rationale": "Exact trust-region match to PR #97 without touching default_oo_mc_pdft_trust_config().",
            },
        },
    }


def _extract_min_ci_overlap(oo: Any) -> Optional[float]:
    """Extract minimum CI overlap observed during OO-MC-PDFT, if recorded."""
    dm = getattr(oo, "drift_metrics", None)
    if isinstance(dm, Mapping) and dm.get("min_ci_overlap_seen") is not None:
        return float(dm["min_ci_overlap_seen"])
    hist = getattr(oo, "history", None) or []
    vals = [
        float(h["ci_overlap"])
        for h in hist
        if isinstance(h, Mapping) and h.get("ci_overlap") is not None
    ]
    return min(vals) if vals else None


def _save_sheet_checkpoint(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    civec = rec.get("civec_opt")
    np.savez(
        path,
        sheet=np.array(str(rec["sheet"])),
        source_iter=np.array(int(rec["source_iter"]), dtype=np.int64),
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
        stop_category=np.array(str(rec.get("stop_category", ""))),
        n_iter=np.array(int(rec["n_iter"]), dtype=np.int64),
        n_evals=np.array(int(rec.get("n_evals", 0)), dtype=np.int64),
        grad_0_inf=np.array(float(rec.get("grad_0_inf", 0.0)), dtype=np.float64),
        grad_inf=np.array(float(rec["grad_inf"]), dtype=np.float64),
        grad_l2=np.array(float(rec.get("grad_l2", 0.0)), dtype=np.float64),
        min_ci_overlap=np.array(
            float(rec["min_ci_overlap"]) if rec.get("min_ci_overlap") is not None else np.nan,
            dtype=np.float64,
        ),
        seed_ci_overlap=np.array(
            float(rec["seed_ci_overlap"]) if rec.get("seed_ci_overlap") is not None else np.nan,
            dtype=np.float64,
        ),
        vb_maxiter_used=np.array(int(rec["vb_maxiter_used"]), dtype=np.int64),
        oo_maxiter_used=np.array(int(rec["oo_maxiter_used"]), dtype=np.int64),
        setup_wall_s=np.array(float(rec.get("setup_wall_s", 0.0)), dtype=np.float64),
        wall_time_s=np.array(float(rec["wall_time_s"]), dtype=np.float64),
    )


def _load_sheet_checkpoint(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        has_civec = bool(z["has_civec"])
        civec = np.asarray(z["civec_opt"], dtype=np.float64).copy() if has_civec else None
        min_ov_raw = float(z["min_ci_overlap"])
        seed_ov_raw = float(z["seed_ci_overlap"])
        return {
            "sheet": str(z["sheet"].item()),
            "source_iter": int(z["source_iter"]),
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
            "stop_category": str(z["stop_category"].item()),
            "n_iter": int(z["n_iter"]),
            "n_evals": int(z["n_evals"]),
            "grad_0_inf": float(z["grad_0_inf"]),
            "grad_inf": float(z["grad_inf"]),
            "grad_l2": float(z["grad_l2"]),
            "min_ci_overlap": None if np.isnan(min_ov_raw) else min_ov_raw,
            "seed_ci_overlap": None if np.isnan(seed_ov_raw) else seed_ov_raw,
            "vb_maxiter_used": int(z["vb_maxiter_used"]),
            "oo_maxiter_used": int(z["oo_maxiter_used"]),
            "setup_wall_s": float(z["setup_wall_s"]),
            "wall_time_s": float(z["wall_time_s"]),
        }


def _run_continuation_sheet_step(
    vb_1hop: MaskedVB,
    slab_ctx: Any,
    seed_orbs: Sequence[np.ndarray],
    *,
    vb_maxiter: int,
    oo_maxiter: int,
    gtol: float,
    ci_tol: float,
    z_tol: float,
    adaptive_ci_tol: bool,
    fci_n_threads: int,
    track_ci_root: bool = PR97_TRACK_CI_ROOT,
    n_track_roots: int = PR97_N_TRACK_ROOTS,
    initial_track_state_ref: Optional[np.ndarray] = None,
) -> Tuple[Any, List[np.ndarray], float]:
    """Run one root-homed continuation sheet optimization (PR #97 trust config)."""
    x0 = vb_1hop.pack(list(seed_orbs))
    if vb_maxiter > 0:
        res_vb = vb_1hop.optimize(x0, maxiter=int(vb_maxiter), gtol=1.0e-6)
        x_start = res_vb.x
        e_vb_start = float(res_vb.fun)
    else:
        x_start = x0
        e_vb_start = float(vb_1hop.energy(x_start))

    cfg = _production_trust_cfg(oo_maxiter=int(oo_maxiter), gtol=float(gtol))
    oo = optimize_mc_pdft_orbitals(
        vb_1hop,
        x_start,
        functional="ftpbe",
        slab_ctx=slab_ctx,
        trust_config=cfg,
        is_slab=True,
        ci_tol=float(ci_tol),
        z_tol=float(z_tol),
        r2_cutoff_exp=50.0,
        fci_n_threads=int(fci_n_threads),
        adaptive_ci_tol=bool(adaptive_ci_tol),
        track_ci_root=bool(track_ci_root),
        n_track_roots=int(n_track_roots),
        initial_track_state_ref=initial_track_state_ref if track_ci_root else None,
    )
    return oo, list(vb_1hop.orbitals(oo.x_opt)), e_vb_start


def _run_sheet_walk_worker(task: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Run one sequential root-homed walk (forward or reverse) with per-point checkpointing."""
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    fci_threads = int(task["fci_n_threads"])
    os.environ["OMP_NUM_THREADS"] = str(fci_threads)

    sheet = str(task["sheet"])  # "forward" or "reverse"
    ordered_geoms: List[Dict[str, Any]] = list(task["ordered_geoms"])
    endpoint_seed_name = str(task["endpoint_seed_name"])
    cur_orbs: List[np.ndarray] = [np.asarray(o, dtype=np.float64) for o in task["endpoint_seed"]]
    cur_civec: Optional[np.ndarray] = None
    cur_seed_source = f"endpoint:{endpoint_seed_name}"
    ckpt_dir = Path(task["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pilot_only = bool(task.get("pilot_only", False))

    records: Dict[int, Dict[str, Any]] = {}
    for step_idx, g in enumerate(ordered_geoms):
        if pilot_only and step_idx > 0:
            break
        src_iter = int(g["source_iter"])
        ckpt_path = ckpt_dir / f"{sheet}_iter_{src_iter}.npz"
        if ckpt_path.exists():
            rec = _load_sheet_checkpoint(ckpt_path)
            records[src_iter] = rec
            cur_orbs = list(rec["orbs"])
            cur_civec = rec["civec_opt"]
            cur_seed_source = f"neighbor:{sheet}_iter_{src_iter}"
            print(
                f"[{sheet} iter {src_iter}] Resumed checkpoint {ckpt_path.name}: "
                f"E={rec['e_pdft_final_ha']:.6f} Ha ({rec['stop_reason']}, "
                f"n_iter={rec['n_iter']}, grad_inf={rec['grad_inf']:.3e})",
                flush=True,
            )
            continue

        is_first = step_idx == 0
        vb_max = int(task["vb_maxiter_init"] if is_first else task["vb_maxiter_step"])
        oo_max = int(task["oo_maxiter_init"] if is_first else task["oo_maxiter_step"])
        print(
            f"[{sheet} iter {src_iter}] Starting step {step_idx + 1}/{len(ordered_geoms)} "
            f"(seed={cur_seed_source}, vb_maxiter={vb_max}, oo_maxiter={oo_max}, "
            f"track_ci_root={task['track_ci_root']}, n_track_roots={task['n_track_roots']}, "
            f"fci_threads={fci_threads})...",
            flush=True,
        )
        t_setup0 = time.perf_counter()
        ctx = build_slab_context_for_adsorbate(
            f"mecp_{sheet}_iter_{src_iter}",
            g["adsorbate_xyz_bohr"],
            build_pdft_ctx=True,
        )
        t_setup = time.perf_counter() - t_setup0
        vb_1hop: MaskedVB = ctx["vb_1hop"]

        t_run0 = time.perf_counter()
        oo, opt_orbs, _e_vb_start = _run_continuation_sheet_step(
            vb_1hop,
            ctx["slab_ctx"],
            cur_orbs,
            vb_maxiter=vb_max,
            oo_maxiter=oo_max,
            gtol=float(task["gtol"]),
            ci_tol=float(task["ci_tol"]),
            z_tol=float(task["z_tol"]),
            adaptive_ci_tol=bool(task["adaptive_ci_tol"]),
            fci_n_threads=fci_threads,
            track_ci_root=bool(task["track_ci_root"]),
            n_track_roots=int(task["n_track_roots"]),
            initial_track_state_ref=cur_civec,
        )
        t_run = time.perf_counter() - t_run0

        seed_ci_ov: Optional[float] = None
        if cur_civec is not None and oo.civec_opt is not None:
            v_prev = np.asarray(cur_civec, dtype=np.float64).ravel()
            v_cur = np.asarray(oo.civec_opt, dtype=np.float64).ravel()
            if v_prev.shape == v_cur.shape:
                seed_ci_ov = float(abs(np.dot(v_prev, v_cur)))

        rec = {
            "sheet": sheet,
            "source_iter": src_iter,
            "seed_source": cur_seed_source,
            "orbs": opt_orbs,
            "x_opt": np.asarray(oo.x_opt, dtype=np.float64),
            "Ci_opt": np.asarray(oo.Ci_opt, dtype=np.float64),
            "Ca_opt": np.asarray(oo.Ca_opt, dtype=np.float64),
            "civec_opt": (
                np.asarray(oo.civec_opt, dtype=np.float64).copy()
                if oo.civec_opt is not None
                else None
            ),
            "e_pdft_0_ha": float(oo.e_pdft_0_ha),
            "e_pdft_final_ha": float(oo.e_pdft_final_ha),
            "e_vb_0_ha": float(oo.e_vb_0_ha),
            "e_vb_final_ha": float(oo.e_vb_final_ha),
            "converged": bool(oo.converged),
            "stop_reason": str(oo.stop_reason),
            "stop_category": str(getattr(oo, "stop_category", "")),
            "n_iter": int(oo.n_iter),
            "n_evals": int(getattr(oo, "n_evals", 0)),
            "grad_0_inf": float(getattr(oo, "grad_0_norm_inf", 0.0)),
            "grad_inf": float(oo.grad_final_norm_inf),
            "grad_l2": float(getattr(oo, "grad_final_norm_l2", 0.0)),
            "min_ci_overlap": _extract_min_ci_overlap(oo),
            "seed_ci_overlap": seed_ci_ov,
            "vb_maxiter_used": vb_max,
            "oo_maxiter_used": oo_max,
            "setup_wall_s": float(t_setup),
            "wall_time_s": float(t_run),
        }
        _save_sheet_checkpoint(ckpt_path, rec)
        records[src_iter] = rec

        ref_e = float(g["source_e1_ha"] if sheet == "forward" else g["source_e2_ha"])
        diff_mha = (rec["e_pdft_final_ha"] - ref_e) * 1.0e3
        print(
            f"[{sheet} iter {src_iter}] DONE E={rec['e_pdft_final_ha']:.6f} Ha "
            f"(vs PR#97 {ref_e:.6f}, diff={diff_mha:+.3f} mHa) | "
            f"conv={rec['converged']} ({rec['stop_reason']}) n_iter={rec['n_iter']} "
            f"grad_inf={rec['grad_inf']:.3e} min_ci_ov={rec['min_ci_overlap']} | "
            f"setup={t_setup:.1f}s run={t_run:.1f}s",
            flush=True,
        )

        cur_orbs = opt_orbs
        cur_civec = rec["civec_opt"]
        cur_seed_source = f"neighbor:{sheet}_iter_{src_iter}"

    return records


def _assemble_continuation_points(
    geoms: Sequence[Mapping[str, Any]],
    fwd_records: Mapping[int, Mapping[str, Any]],
    rev_records: Mapping[int, Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble exact 2-state biorthogonal CAS NOCI points from saved sheet records."""
    point_dicts: List[Dict[str, Any]] = []
    point_status: List[Dict[str, Any]] = []
    pr97_comparison: List[Dict[str, Any]] = []

    for g in geoms:
        src_iter = int(g["source_iter"])
        ads_xyz = g["adsorbate_xyz_bohr"]
        r1 = fwd_records[src_iter]
        r2 = rev_records[src_iter]

        t_noci0 = time.perf_counter()
        ctx = build_slab_context_for_adsorbate(
            f"mecp_noci_iter_{src_iter}", ads_xyz, build_pdft_ctx=False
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
        t_noci = time.perf_counter() - t_noci0

        e1_pdft = float(r1["e_pdft_final_ha"])
        e2_pdft = float(r2["e_pdft_final_ha"])
        delta_e = float(e1_pdft - e2_pdft)
        v12_ha = float(noci["v12_lowdin_ha"])

        obstructed = not (bool(r1["converged"]) and bool(r2["converged"]))
        status_parts: List[str] = []
        if not r1["converged"]:
            status_parts.append(f"E1:{r1['stop_reason']}")
        if not r2["converged"]:
            status_parts.append(f"E2:{r2['stop_reason']}")
        status_suffix = f" [unconverged: {', '.join(status_parts)}]" if obstructed else " [converged]"
        point_label = f"MECP iter {src_iter} (R={g['r_no_bohr']:.4f} Bohr){status_suffix}"

        pt = build_two_state_diabatic_point(
            point_index=int(g["point_index"]),
            coordinate=float(g["arc_length_bohr"]),
            geometry=_build_point_geometry(ads_xyz),
            sheet_id_1=SHEET_ID_FWD,
            sheet_id_2=SHEET_ID_REV,
            structure_id_1=STRUCT_ID_FWD,
            structure_id_2=STRUCT_ID_REV,
            e1_ha=e1_pdft,
            e2_ha=e2_pdft,
            v12_ha=v12_ha,
            character_tag_1=CHAR_TAG_FWD,
            character_tag_2=CHAR_TAG_REV,
            label=point_label,
        )
        point_dicts.append(pt.to_dict())

        status_record = {
            "point_index": int(g["point_index"]),
            "source_iter": src_iter,
            "r_no_bohr": float(g["r_no_bohr"]),
            "arc_length_bohr": float(g["arc_length_bohr"]),
            "e1_oo_pdft_ha": e1_pdft,
            "e2_oo_pdft_ha": e2_pdft,
            "delta_e_ha": delta_e,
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
            "oo1_vb_maxiter": int(r1["vb_maxiter_used"]),
            "oo1_oo_maxiter": int(r1["oo_maxiter_used"]),
            "oo2_converged": bool(r2["converged"]),
            "oo2_stop_reason": str(r2["stop_reason"]),
            "oo2_n_iter": int(r2["n_iter"]),
            "oo2_grad_inf": float(r2["grad_inf"]),
            "oo2_min_ci_overlap": r2.get("min_ci_overlap"),
            "oo2_seed_ci_overlap": r2.get("seed_ci_overlap"),
            "oo2_vb_maxiter": int(r2["vb_maxiter_used"]),
            "oo2_oo_maxiter": int(r2["oo_maxiter_used"]),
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
        point_status.append(status_record)

        pr97_e1 = float(g["source_e1_ha"])
        pr97_e2 = float(g["source_e2_ha"])
        pr97_de = float(g["source_delta_e_ha"])
        pr97_comparison.append(
            {
                "source_iter": src_iter,
                "r_no_bohr": float(g["r_no_bohr"]),
                "continuation_e1_ha": e1_pdft,
                "continuation_e2_ha": e2_pdft,
                "continuation_delta_e_ha": delta_e,
                "continuation_delta_e_mha": float(delta_e * 1.0e3),
                "pr97_history_e1_ha": pr97_e1,
                "pr97_history_e2_ha": pr97_e2,
                "pr97_history_delta_e_ha": pr97_de,
                "pr97_history_delta_e_mha": float(pr97_de * 1.0e3),
                "diff_e1_mha": float((e1_pdft - pr97_e1) * 1.0e3),
                "diff_e2_mha": float((e2_pdft - pr97_e2) * 1.0e3),
                "diff_delta_e_mha": float((delta_e - pr97_de) * 1.0e3),
                "continuation_oo1_converged": bool(r1["converged"]),
                "continuation_oo1_stop_reason": str(r1["stop_reason"]),
                "continuation_oo2_converged": bool(r2["converged"]),
                "continuation_oo2_stop_reason": str(r2["stop_reason"]),
                "pr97_oo1_converged": bool(g["source_oo1_converged"]),
                "pr97_oo1_stop_reason": str(g["source_oo1_stop_reason"]),
                "pr97_oo2_converged": bool(g["source_oo2_converged"]),
                "pr97_oo2_stop_reason": str(g["source_oo2_stop_reason"]),
            }
        )
        print(
            f"[noci iter {src_iter}] E1={e1_pdft:.6f} E2={e2_pdft:.6f} "
            f"dE={delta_e * 1e3:+.3f} mHa (PR#97 {pr97_de * 1e3:+.3f} mHa) | "
            f"S12={noci['s12']:+.4e} V12={v12_ha:+.4e} Ha | "
            f"W=({pt.structure_weights[STRUCT_ID_FWD]:.4f}, {pt.structure_weights[STRUCT_ID_REV]:.4f}) | "
            f"{t_noci:.1f}s",
            flush=True,
        )

    return point_dicts, point_status, pr97_comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate real NO/Ni(100) TS_diss MECP seam-approach diabatic_series dataset."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            f"Output JSON path (default: {DEFAULT_OUTPUT} in strict mode; "
            f"{DEFAULT_CONTINUATION_OUTPUT} in continuation/PR #97 mode)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker processes across path points (or 2 walks in continuation mode; default: 4).",
    )
    parser.add_argument(
        "--fci-threads",
        type=int,
        default=4,
        help="OpenMP threads per worker for Track A FCI kernel (default: 4).",
    )
    parser.add_argument(
        "--vb-maxiter",
        type=int,
        default=0,
        help="Optional bare 1-hop MaskedVB pre-relaxation iterations per point (default: 0, direct OO-MC-PDFT).",
    )
    parser.add_argument(
        "--oo-maxiter",
        type=int,
        default=40,
        help="Max OO-MC-PDFT iterations per sheet per point (strict/independent mode default: 40).",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        default=None,
        help="OO-MC-PDFT gradient tolerance (default: 1e-4 strict; 5e-4 continuation).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of MECP iteration numbers (default: 19 20 21 22 23 24 25).",
    )
    parser.add_argument(
        "--pr97-trust-config",
        action="store_true",
        help="Use relaxed PR #97 trust-region config (max_orb_rotation_rad=2.0, full BFGS) instead of default production safeguards.",
    )
    parser.add_argument(
        "--continuation",
        action="store_true",
        help=(
            "Run sequential root-homed continuation walks (forward 19->25 from NO_eta2_precursor, "
            "reverse 25->19 from N_hollow_O_bridge) under the reconciled PR #97 trust config with "
            "track_ci_root=True and per-sheet-point checkpointing."
        ),
    )
    parser.add_argument(
        "--pilot-endpoints-only",
        action="store_true",
        help="With --continuation: evaluate only the two home endpoints (forward iter 19, reverse iter 25) and exit.",
    )
    parser.add_argument(
        "--oo-maxiter-init",
        type=int,
        default=PR97_OO_MAXITER_INIT,
        help=f"Continuation mode max OO iterations on each walk's initial point (default: {PR97_OO_MAXITER_INIT}).",
    )
    parser.add_argument(
        "--oo-maxiter-step",
        type=int,
        default=PR97_OO_MAXITER_STEP,
        help=f"Continuation mode max OO iterations on warm-started continuation steps (default: {PR97_OO_MAXITER_STEP}).",
    )
    parser.add_argument(
        "--vb-maxiter-init",
        type=int,
        default=PR97_VB_MAXITER_INIT,
        help=f"Continuation mode initial 1-hop MaskedVB adaptation iterations at each home endpoint (default: {PR97_VB_MAXITER_INIT}).",
    )
    parser.add_argument(
        "--vb-maxiter-step",
        type=int,
        default=PR97_VB_MAXITER_STEP,
        help=f"Continuation mode 1-hop MaskedVB iterations on warm-started steps (default: {PR97_VB_MAXITER_STEP}).",
    )
    parser.add_argument(
        "--ci-tol",
        type=float,
        default=None,
        help="CI Davidson tolerance (default: 1e-7 strict; 1e-9 continuation).",
    )
    parser.add_argument(
        "--z-tol",
        type=float,
        default=None,
        help="Z-vector solver tolerance (default: 1e-6 strict; 1e-9 continuation).",
    )
    parser.add_argument(
        "--n-track-roots",
        type=int,
        default=PR97_N_TRACK_ROOTS,
        help=f"Number of Davidson roots tracked in continuation mode (default: {PR97_N_TRACK_ROOTS}).",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help=(
            f"Checkpoint directory (default: {DEFAULT_STRICT_CKPT_DIR} strict; "
            f"{DEFAULT_CONTINUATION_CKPT_DIR} continuation)."
        ),
    )
    parser.add_argument(
        "--base-master-sha",
        type=str,
        default=None,
        help="Base master git SHA to record in provenance (default: auto-detected git HEAD).",
    )
    parser.add_argument(
        "--seed-cache",
        type=Path,
        default=DEFAULT_SEED_CACHE,
        help=f"Optional seed cache npz path (default: {DEFAULT_SEED_CACHE}).",
    )
    args = parser.parse_args()

    use_cont = bool(args.continuation)
    use_pr97 = bool(args.pr97_trust_config or use_cont)
    output_path = (
        args.output
        if args.output is not None
        else (DEFAULT_CONTINUATION_OUTPUT if use_pr97 else DEFAULT_OUTPUT)
    )
    _validate_output_path(output_path, allow_strict_overwrite=(not use_pr97))

    gtol = float(args.gtol if args.gtol is not None else (PR97_OO_GTOL if use_cont else 1.0e-4))
    ci_tol = float(args.ci_tol if args.ci_tol is not None else (PR97_CI_TOL if use_cont else DEFAULT_CI_TOL))
    z_tol = float(args.z_tol if args.z_tol is not None else (PR97_Z_TOL if use_cont else DEFAULT_Z_TOL))
    ckpt_dir = (
        args.ckpt_dir
        if args.ckpt_dir is not None
        else (DEFAULT_CONTINUATION_CKPT_DIR if use_cont else DEFAULT_STRICT_CKPT_DIR)
    )
    if use_cont and ckpt_dir.resolve() == DEFAULT_STRICT_CKPT_DIR.resolve():
        raise ValueError(
            f"Refusing to reuse strict-config checkpoint directory {DEFAULT_STRICT_CKPT_DIR} "
            "in continuation mode."
        )

    logging.basicConfig(level=logging.WARNING)
    t_wall0 = time.perf_counter()

    geoms = _load_mecp_seam_geometries(SOURCE_MECP_JSON, iter_min=19, iter_max=25)
    if args.iters is not None:
        keep = set(int(i) for i in args.iters)
        geoms = [g for g in geoms if g["source_iter"] in keep]
        for new_idx, g in enumerate(geoms):
            g["point_index"] = new_idx

    if use_cont:
        print(
            f"=== Generating TS_diss diabatic_series (root-homed continuation, {len(geoms)} points, "
            f"workers={min(args.workers, 2)}, fci_threads={args.fci_threads}, "
            f"pilot_only={args.pilot_endpoints_only}) ===",
            flush=True,
        )
        print(f"    ckpt_dir={ckpt_dir}", flush=True)
        print(
            f"    gtol={gtol:.1e}, ci_tol={ci_tol:.1e}, z_tol={z_tol:.1e}, "
            f"oo_maxiter={args.oo_maxiter_init}/{args.oo_maxiter_step}, "
            f"vb_maxiter={args.vb_maxiter_init}/{args.vb_maxiter_step}, "
            f"track_ci_root=True, n_track_roots={args.n_track_roots}",
            flush=True,
        )
        fwd_seed, rev_seed = _compute_or_load_endpoint_seeds(
            args.seed_cache, fci_n_threads=args.fci_threads
        )
        fwd_geoms = list(geoms)
        rev_geoms = list(reversed(geoms))
        walk_tasks = [
            {
                "sheet": "forward",
                "ordered_geoms": fwd_geoms,
                "endpoint_seed_name": "NO_eta2_precursor",
                "endpoint_seed": fwd_seed,
                "fci_n_threads": int(args.fci_threads),
                "vb_maxiter_init": int(args.vb_maxiter_init),
                "vb_maxiter_step": int(args.vb_maxiter_step),
                "oo_maxiter_init": int(args.oo_maxiter_init),
                "oo_maxiter_step": int(args.oo_maxiter_step),
                "gtol": gtol,
                "ci_tol": ci_tol,
                "z_tol": z_tol,
                "adaptive_ci_tol": PR97_ADAPTIVE_CI_TOL,
                "track_ci_root": PR97_TRACK_CI_ROOT,
                "n_track_roots": int(args.n_track_roots),
                "ckpt_dir": str(ckpt_dir),
                "pilot_only": bool(args.pilot_endpoints_only),
            },
            {
                "sheet": "reverse",
                "ordered_geoms": rev_geoms,
                "endpoint_seed_name": "N_hollow_O_bridge",
                "endpoint_seed": rev_seed,
                "fci_n_threads": int(args.fci_threads),
                "vb_maxiter_init": int(args.vb_maxiter_init),
                "vb_maxiter_step": int(args.vb_maxiter_step),
                "oo_maxiter_init": int(args.oo_maxiter_init),
                "oo_maxiter_step": int(args.oo_maxiter_step),
                "gtol": gtol,
                "ci_tol": ci_tol,
                "z_tol": z_tol,
                "adaptive_ci_tol": PR97_ADAPTIVE_CI_TOL,
                "track_ci_root": PR97_TRACK_CI_ROOT,
                "n_track_roots": int(args.n_track_roots),
                "ckpt_dir": str(ckpt_dir),
                "pilot_only": bool(args.pilot_endpoints_only),
            },
        ]

        if args.workers >= 2:
            with ProcessPoolExecutor(max_workers=2) as pool:
                f_fwd = pool.submit(_run_sheet_walk_worker, walk_tasks[0])
                f_rev = pool.submit(_run_sheet_walk_worker, walk_tasks[1])
                fwd_records = f_fwd.result()
                rev_records = f_rev.result()
        else:
            fwd_records = _run_sheet_walk_worker(walk_tasks[0])
            rev_records = _run_sheet_walk_worker(walk_tasks[1])

        if args.pilot_endpoints_only:
            pilot_wall = time.perf_counter() - t_wall0
            i_fwd = int(fwd_geoms[0]["source_iter"])
            i_rev = int(rev_geoms[0]["source_iter"])
            rf = fwd_records[i_fwd]
            rr = rev_records[i_rev]
            df_mha = (rf["e_pdft_final_ha"] - float(fwd_geoms[0]["source_e1_ha"])) * 1.0e3
            dr_mha = (rr["e_pdft_final_ha"] - float(rev_geoms[0]["source_e2_ha"])) * 1.0e3
            print("\n=== Gate 1 Pilot Summary ===", flush=True)
            print(
                f"  forward iter {i_fwd}: E1={rf['e_pdft_final_ha']:.6f} Ha "
                f"(PR#97 {fwd_geoms[0]['source_e1_ha']:.6f}, diff={df_mha:+.3f} mHa), "
                f"conv={rf['converged']} ({rf['stop_reason']}), n_iter={rf['n_iter']}, "
                f"grad_inf={rf['grad_inf']:.3e}, min_ci_ov={rf['min_ci_overlap']}, "
                f"wall={rf['setup_wall_s'] + rf['wall_time_s']:.1f}s",
                flush=True,
            )
            print(
                f"  reverse iter {i_rev}: E2={rr['e_pdft_final_ha']:.6f} Ha "
                f"(PR#97 {rev_geoms[0]['source_e2_ha']:.6f}, diff={dr_mha:+.3f} mHa), "
                f"conv={rr['converged']} ({rr['stop_reason']}), n_iter={rr['n_iter']}, "
                f"grad_inf={rr['grad_inf']:.3e}, min_ci_ov={rr['min_ci_overlap']}, "
                f"wall={rr['setup_wall_s'] + rr['wall_time_s']:.1f}s",
                flush=True,
            )
            print(f"  total pilot wall={pilot_wall:.1f}s", flush=True)
            return

        point_dicts, point_status, pr97_comparison = _assemble_continuation_points(
            geoms, fwd_records, rev_records
        )
        total_wall = time.perf_counter() - t_wall0
        n_obstructed = sum(1 for s in point_status if s["obstructed"])
        walk_directions = {
            SHEET_ID_FWD: f"{int(fwd_geoms[0]['source_iter'])}->{int(fwd_geoms[-1]['source_iter'])}",
            SHEET_ID_REV: f"{int(rev_geoms[0]['source_iter'])}->{int(rev_geoms[-1]['source_iter'])}",
        }
        solver_config = _build_solver_config(
            use_pr97_cfg=True,
            oo_maxiter=int(args.oo_maxiter_step),
            gtol=gtol,
            ci_tol=ci_tol,
            z_tol=z_tol,
            adaptive_ci_tol=PR97_ADAPTIVE_CI_TOL,
            track_ci_root=PR97_TRACK_CI_ROOT,
            n_track_roots=int(args.n_track_roots),
            oo_maxiter_init=int(args.oo_maxiter_init),
            oo_maxiter_step=int(args.oo_maxiter_step),
            vb_maxiter_init=int(args.vb_maxiter_init),
            vb_maxiter_step=int(args.vb_maxiter_step),
            continuation=True,
        )
        reconciliation = _config_reconciliation_record(
            gtol=gtol,
            ci_tol=ci_tol,
            z_tol=z_tol,
            adaptive_ci_tol=PR97_ADAPTIVE_CI_TOL,
            oo_maxiter_init=int(args.oo_maxiter_init),
            oo_maxiter_step=int(args.oo_maxiter_step),
            vb_maxiter_init=int(args.vb_maxiter_init),
            vb_maxiter_step=int(args.vb_maxiter_step),
            track_ci_root=PR97_TRACK_CI_ROOT,
            n_track_roots=int(args.n_track_roots),
        )
        base_sha = args.base_master_sha or _detect_git_head_sha()

        raw_series = {
            "schema_version": DIABATIC_SERIES_SCHEMA_VERSION,
            "coordinate_label": "MECP Seam Path Arc Length (bohr)",
            "coordinate_units": "bohr",
            "energy_units": "hartree",
            "points": point_dicts,
            "metadata": {
                "synthetic": False,
                "system": "NO/Ni(100) TS_diss (Ni4 active + Ni9 frozen slab + NO)",
                "source_geometries": "data/diagnostics/mecp_ts_diss.json (rerun_root_homing iters 19-25, read-only)",
                "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
                "basis": BASIS,
                "active_space": "CAS(11e, 11o)",
                "net_spin": NET_SPIN,
                "mask_hops": 1,
                "grid_level": GRID_LEVEL,
                "generator": "tools/generate_ts_diss_diabatic_series.py",
                "mode": "root_homed_continuation",
                "base_master_sha": base_sha,
                "walk_directions": walk_directions,
                "solver_config": dict(solver_config),
                "config_reconciliation": reconciliation,
                "character_tag_assignment": {
                    SHEET_ID_FWD: "covalent (NO_eta2_precursor-seeded sheet; intact N-O covalent bond)",
                    SHEET_ID_REV: "spin-sheet (N_hollow_O_bridge-seeded sheet; surface spin-rearranged dissociated sheet)",
                },
                "n_points": len(point_dicts),
                "n_obstructed_points": n_obstructed,
                "obstruction_note": (
                    "Unconverged/guard-stopped points are explicitly labeled per point and in point_status. "
                    "No barrier or MECP-convergence claims are made from this fixed-geometry diabatic series."
                ),
                "pr97_reproducibility_flag": PR97_REPRODUCIBILITY_FLAG,
                "pr97_comparison": pr97_comparison,
                "point_status": point_status,
                "total_wall_time_s": float(total_wall),
            },
        }
        validated: DiabaticSeries = validate_diabatic_series(raw_series)
        min_gap = validated.minimum_adiabatic_gap()
        title, description, crossing_cls = build_continuation_title_and_description(
            point_status,
            point_dicts,
            min_gap=min_gap,
            walk_directions=walk_directions,
        )
        raw_series["metadata"]["crossing_classification"] = crossing_cls
        validated = validate_diabatic_series(raw_series)

        payload: Dict[str, Any] = {
            "title": title,
            "description": description,
            "synthetic": False,
            "provenance": {
                "source_dataset": "data/diagnostics/mecp_ts_diss.json",
                "source_iters": [int(g["source_iter"]) for g in geoms],
                "mode": "root_homed_continuation",
                "base_master_sha": base_sha,
                "walk_directions": walk_directions,
                "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
                "basis": BASIS,
                "active_space": "CAS(11e, 11o)",
                "net_spin": NET_SPIN,
                "mask_hops": 1,
                "grid_level": GRID_LEVEL,
                "pr97_trust_config": True,
                "continuation": True,
                "solver_config": dict(solver_config),
                "config_reconciliation": reconciliation,
                "pr97_reproducibility_flag": PR97_REPRODUCIBILITY_FLAG,
                "pr97_comparison": pr97_comparison,
                "crossing_classification": crossing_cls,
                "checkpoint_dir": str(ckpt_dir),
                "seed_cache": str(args.seed_cache),
                "workers": min(int(args.workers), 2),
                "fci_threads": int(args.fci_threads),
                "total_wall_time_s": float(total_wall),
            },
            "minimum_adiabatic_gap": min_gap,
            "coordinate_label": validated.coordinate_label,
            "coordinates": [pt.coordinate for pt in validated.points],
            "energies_hartree": [pt.adiabatic_eigenvalues[0] for pt in validated.points],
        }
        attach_diabatic_series(payload, validated)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"\nWrote validated continuation diabatic_series dataset to {output_path} "
            f"(crossed={crossing_cls['crossed']}, total wall={total_wall:.1f}s, min_gap={min_gap})",
            flush=True,
        )
        return

    print(
        f"=== Generating real TS_diss diabatic_series ({len(geoms)} points, "
        f"workers={args.workers}, fci_threads={args.fci_threads}) ===",
        flush=True,
    )
    fwd_seed, rev_seed = _compute_or_load_endpoint_seeds(
        args.seed_cache, fci_n_threads=args.fci_threads
    )

    tasks = [
        {
            "point_meta": g,
            "fwd_seed": fwd_seed,
            "rev_seed": rev_seed,
            "fci_n_threads": args.fci_threads,
            "vb_maxiter": args.vb_maxiter,
            "oo_maxiter": args.oo_maxiter,
            "gtol": gtol,
            "pr97_trust_config": use_pr97,
            "ckpt_dir": str(ckpt_dir),
        }
        for g in geoms
    ]

    results: List[Dict[str, Any]] = []
    if args.workers <= 1 or len(tasks) == 1:
        for task in tasks:
            results.append(_eval_single_point_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_eval_single_point_worker, task) for task in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda r: int(r["point_index"]))
    point_dicts = [r["point_dict"] for r in results]
    point_status = [r["status"] for r in results]
    total_wall = time.perf_counter() - t_wall0

    n_obstructed = sum(1 for s in point_status if s["obstructed"])
    solver_config = _build_solver_config(
        use_pr97_cfg=use_pr97,
        oo_maxiter=int(args.oo_maxiter),
        gtol=gtol,
    )
    raw_series = {
        "schema_version": DIABATIC_SERIES_SCHEMA_VERSION,
        "coordinate_label": "MECP Seam Path Arc Length (bohr)",
        "coordinate_units": "bohr",
        "energy_units": "hartree",
        "points": point_dicts,
        "metadata": {
            "synthetic": False,
            "system": "NO/Ni(100) TS_diss (Ni4 active + Ni9 frozen slab + NO)",
            "source_geometries": "data/diagnostics/mecp_ts_diss.json (rerun_root_homing iters 19-25, read-only)",
            "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
            "basis": BASIS,
            "active_space": "CAS(11e, 11o)",
            "net_spin": NET_SPIN,
            "mask_hops": 1,
            "grid_level": GRID_LEVEL,
            "generator": "tools/generate_ts_diss_diabatic_series.py",
            "solver_config": dict(solver_config),
            "character_tag_assignment": {
                SHEET_ID_FWD: "covalent (NO_eta2_precursor-seeded sheet; intact N-O covalent bond)",
                SHEET_ID_REV: "spin-sheet (N_hollow_O_bridge-seeded sheet; surface spin-rearranged dissociated sheet)",
            },
            "n_points": len(point_dicts),
            "n_obstructed_points": n_obstructed,
            "obstruction_note": (
                "Per PR #97, the reverse sheet exhibits an E2 orbital-cusp obstruction near the seam; "
                "unconverged/guard-stopped points are explicitly labeled per point and in point_status."
            ),
            "point_status": point_status,
            "total_wall_time_s": float(total_wall),
        },
    }
    validated: DiabaticSeries = validate_diabatic_series(raw_series)
    min_gap = validated.minimum_adiabatic_gap()

    payload: Dict[str, Any] = {
        "title": DEFAULT_TITLE,
        "description": DEFAULT_DESCRIPTION,
        "synthetic": False,
        "provenance": {
            "source_dataset": "data/diagnostics/mecp_ts_diss.json",
            "source_iters": [int(g["source_iter"]) for g in geoms],
            "method": "1-hop OO-MC-PDFT (ftPBE) + exact 2-state biorthogonal CAS NOCI / Lowdin SI-PDFT",
            "basis": BASIS,
            "active_space": "CAS(11e, 11o)",
            "net_spin": NET_SPIN,
            "mask_hops": 1,
            "grid_level": GRID_LEVEL,
            "vb_maxiter": args.vb_maxiter,
            "oo_maxiter": args.oo_maxiter,
            "gtol": gtol,
            "pr97_trust_config": use_pr97,
            "solver_config": dict(solver_config),
            "workers": args.workers,
            "fci_threads": args.fci_threads,
            "total_wall_time_s": float(total_wall),
        },
        "minimum_adiabatic_gap": min_gap,
        "coordinate_label": validated.coordinate_label,
        "coordinates": [pt.coordinate for pt in validated.points],
        "energies_hartree": [pt.adiabatic_eigenvalues[0] for pt in validated.points],
    }
    attach_diabatic_series(payload, validated)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nWrote validated real diabatic_series dataset to {output_path} "
        f"(total wall={total_wall:.1f}s, min_gap={min_gap})",
        flush=True,
    )


if __name__ == "__main__":
    main()
