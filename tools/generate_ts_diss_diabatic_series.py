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
DEFAULT_SEED_CACHE = Path("/tmp/phatpsy_ts_diss_diabatic_seeds.npz")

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


def _build_solver_config(
    *,
    use_pr97_cfg: bool = False,
    oo_maxiter: int = 40,
    gtol: float = 1.0e-4,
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
        "ci_tol": float(DEFAULT_CI_TOL),
        "z_tol": float(DEFAULT_Z_TOL),
        "adaptive_ci_tol": bool(DEFAULT_ADAPTIVE_CI_TOL),
        "track_ci_root": bool(DEFAULT_TRACK_CI_ROOT),
    }
    if use_lbfgs:
        out["lbfgs_memory"] = int(getattr(cfg, "lbfgs_memory", 8))
    return out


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
    ckpt_dir = Path("/tmp/ts_diss_diabatic_pts")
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate real NO/Ni(100) TS_diss MECP seam-approach diabatic_series dataset."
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
        help="Parallel worker processes across path points (default: 4).",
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
        help="Max OO-MC-PDFT iterations per sheet per point (default: 40).",
    )
    parser.add_argument(
        "--gtol",
        type=float,
        default=1.0e-4,
        help="OO-MC-PDFT gradient tolerance (default: 1e-4).",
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
        "--seed-cache",
        type=Path,
        default=DEFAULT_SEED_CACHE,
        help=f"Optional seed cache npz path (default: {DEFAULT_SEED_CACHE}).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    t_wall0 = time.perf_counter()

    geoms = _load_mecp_seam_geometries(SOURCE_MECP_JSON, iter_min=19, iter_max=25)
    if args.iters is not None:
        keep = set(int(i) for i in args.iters)
        geoms = [g for g in geoms if g["source_iter"] in keep]
        for new_idx, g in enumerate(geoms):
            g["point_index"] = new_idx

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
            "gtol": args.gtol,
            "pr97_trust_config": bool(args.pr97_trust_config),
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
        use_pr97_cfg=bool(args.pr97_trust_config),
        oo_maxiter=int(args.oo_maxiter),
        gtol=float(args.gtol),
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
            "gtol": args.gtol,
            "pr97_trust_config": bool(args.pr97_trust_config),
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nWrote validated real diabatic_series dataset to {args.output} "
        f"(total wall={total_wall:.1f}s, min_gap={min_gap})",
        flush=True,
    )


if __name__ == "__main__":
    main()
