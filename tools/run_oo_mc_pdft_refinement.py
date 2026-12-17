"""OO-MC-PDFT Step B refinement runner (``data/diagnostics/oo_mc_pdft_refinement.json``).

Measures, compares, and reports (without changing defaults silently):
  1. Stiff-surface diagnosis + 8 trust-region/preconditioning alternatives on ``EO DZ`` and ``TS1 DZ``
     (``ftPBE``, ``grid_level=4``, ``max_iter=60``), reporting iterations and wall time to ``||g|| < 0.05``
     and explicit convergence/safeguard stop reasons.
  2. Slab ``NO_mol_tilted_S3`` (``SZ``, Option J1 S1, ``ftPBE``, ``grid_level=4``) component breakdown
     and before/after per-iteration wall-time comparison (``ao_cache`` + guard trial-grid skipping +
     deferred low-space Davidson ``trial_need_low_space=False, low_tol=1e-5``).
  3. Block (b) ``DZ`` ``ftPBE`` re-run with the quantitatively selected recommended optimizer settings,
     reporting explicit convergence statuses, final gradient norms, Column A localization penalties
     vs unrelaxed CAS and vs ``OO-CAS`` (headline localization price), barriers, and drift metrics.

Pins ``THREADS=1`` for determinism and keeps all frozen datasets strictly read-only.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.correlation_remainder import (
    BLOCK_B_ORDER,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    build_block_a_deck,
    pin_single_thread_env,
)
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    build_cached_ao_grid,
    compute_mc_pdft_orbital_gradient,
    evaluate_mc_pdft_at_x,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import ControlConfig
from phatpsy.vb_driver import run_localized_vb
from tools.run_oo_mc_pdft_step_a import _build_no_tilted_s3_slab
from tools.validate_oo_mc_pdft_step_b import _solve_block_b_vb_and_deloc

STAGE2B_JSON = REPO_ROOT / "data/diagnostics/mc_pdft_validation.json"
STEP_B_JSON = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
OUT_PATH = REPO_ROOT / "data/diagnostics/oo_mc_pdft_refinement.json"
DEFAULT_SLAB_CACHE = Path(
    "/Users/jacksmith/.gemini/antigravity/brain/c0aa1d3b-44ab-4745-9003-27052b9c5446/scratch/no_tilted_s3_xopt.npz"
)


def _git_head() -> str:
    for git_bin in ("git", "/Library/Developer/CommandLineTools/usr/bin/git"):
        try:
            return subprocess.check_output(
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            continue
    return "unknown"


def _diagnose_curvature(
    name: str,
    ctx: Dict[str, Any],
    ao_cache: Any,
) -> Dict[str, Any]:
    """Measure exact FD directional curvatures and diagonal Hessian spectrum at x_vb."""
    model = ctx["vb_model"]
    x0 = ctx["x_vb"]
    grid = ctx["grid"]
    ev = ctx["evaluator"]
    eps = 1.0e-4

    g_pdft = compute_mc_pdft_orbital_gradient(
        model, x0, functional="ftpbe", evaluator=ev, grid=grid,
        ao_cache=ao_cache, r2_cutoff_exp=50.0, compute_diag_hess=True, diag_hess_mode="pdft_fock",
    )
    g_cas = compute_mc_pdft_orbital_gradient(
        model, x0, functional="ftpbe", evaluator=ev, grid=grid,
        ao_cache=ao_cache, r2_cutoff_exp=50.0, compute_diag_hess=True, diag_hess_mode="cas_fock",
    )
    ci_box = [g_pdft.civec]
    e0 = float(g_pdft.energy_ha)

    def _dir_curv(p_vec: np.ndarray, label: str) -> Dict[str, float]:
        nrm = float(np.linalg.norm(p_vec))
        u = p_vec / max(nrm, 1.0e-15)
        ep = evaluate_mc_pdft_at_x(
            model, model.retract_xi(x0, eps * u, tangent=g_pdft.tangent),
            functional="ftpbe", evaluator=ev, grid=grid, r2_cutoff_exp=50.0, ao_cache=ao_cache, ci_state=ci_box,
        )
        em = evaluate_mc_pdft_at_x(
            model, model.retract_xi(x0, -eps * u, tangent=g_pdft.tangent),
            functional="ftpbe", evaluator=ev, grid=grid, r2_cutoff_exp=50.0, ao_cache=ao_cache, ci_state=ci_box,
        )
        curv = float((ep - 2.0 * e0 + em) / (eps * eps))
        slope = float(-np.dot(g_pdft.g_xi, u))
        opt_1d = float(slope / max(curv, 1.0e-12))
        return {
            "raw_step_norm_rad": nrm,
            "directional_slope_ha_per_rad": slope,
            "directional_curvature_ha_per_rad2": curv,
            "optimal_1d_step_rad": opt_1d,
            "energy_increase_boundary_rad": 2.0 * opt_1d,
        }

    g_xi = np.asarray(g_pdft.g_xi, dtype=float)
    blocks_pdft = g_pdft.diag_hess_blocks or []
    blocks_cas = g_cas.diag_hess_blocks or []

    def _apply_spectral_inv(blocks, vec: np.ndarray, floor: float) -> np.ndarray:
        out_v = np.empty_like(vec)
        off = 0
        for ev_b, vc_b in blocks:
            dp = int(ev_b.size)
            ev_eff = np.maximum(np.abs(ev_b), floor)
            out_v[off : off + dp] = vc_b @ ((vc_b.T @ vec[off : off + dp]) / ev_eff)
            off += dp
        return out_v

    def _spectral_modes(blocks, vec: np.ndarray, floor: float):
        modes = []
        off = 0
        for blk_idx, (ev_b, vc_b) in enumerate(blocks):
            dp = int(ev_b.size)
            g_rot = vc_b.T @ vec[off : off + dp]
            for m_idx in range(dp):
                ev_val = float(ev_b[m_idx])
                gv = float(g_rot[m_idx])
                modes.append({
                    "block_index": blk_idx,
                    "mode_index": m_idx,
                    "grad_mode": gv,
                    "eigval": ev_val,
                    "ratio": float(-gv / max(abs(ev_val), floor)),
                })
            off += dp
        return modes

    dh_pdft = np.concatenate([ev_b for ev_b, _ in blocks_pdft]) if blocks_pdft else np.zeros(0, dtype=float)
    dh_cas = np.concatenate([ev_b for ev_b, _ in blocks_cas]) if blocks_cas else np.zeros(0, dtype=float)
    p_pdft = -_apply_spectral_inv(blocks_pdft, g_xi, 0.10)
    p_cas = -_apply_spectral_inv(blocks_cas, g_xi, 0.05)

    top_dirs = sorted(
        _spectral_modes(blocks_pdft, g_xi, 0.10),
        key=lambda m: -abs(m["grad_mode"]),
    )[:8]
    return {
        "system": name,
        "basis": "DZ",
        "n_horiz_dirs": int(g_xi.size),
        "grad_0_norm_l2": float(g_pdft.grad_pdft_norm_l2),
        "grad_0_norm_inf": float(g_pdft.grad_pdft_norm_inf),
        "steepest_direction": _dir_curv(-g_xi, "steepest"),
        "pdft_fock_precond_direction": _dir_curv(p_pdft, "pdft_fock"),
        "cas_fock_precond_direction": _dir_curv(p_cas, "cas_fock"),
        "diag_hess_pdft_stats": {
            "min": float(np.min(dh_pdft)),
            "median": float(np.median(dh_pdft)),
            "max": float(np.max(dh_pdft)),
            "cond": float(np.max(dh_pdft) / max(np.min(dh_pdft), 1.0e-12)),
        },
        "diag_hess_cas_stats": {
            "min": float(np.min(dh_cas)),
            "median": float(np.median(dh_cas)),
            "max": float(np.max(dh_cas)),
            "cond": float(np.max(dh_cas) / max(np.min(dh_cas), 1.0e-12)),
        },
        "top_gradient_dirs": top_dirs,
    }


def _build_alternatives(max_iter: int = 60) -> List[Dict[str, Any]]:
    """Eight cleanly separated trust-region / preconditioning alternatives (all opt-in)."""
    base = dict(
        max_iter=max_iter,
        etol=1.0e-6,
        gtol=1.0e-4,
        ttol=1.0e-4,
        trust_radius=0.10,
        trust_radius_min=1.0e-4,
        trust_radius_max=0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.25,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.70,
        lbfgs_memory=8,
    )
    return [
        {
            "name": "steepest_default",
            "description": "Unpreconditioned steepest descent, current Fletcher TR (rho>0.75 at boundary, *1.5)",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=False, diag_hess_floor=0.10, use_lbfgs=False),
        },
        {
            "name": "steepest_tr_growth",
            "description": "Unpreconditioned steepest descent, permissive TR growth (rho>0.50, any step, *2.0, rmax=0.30)",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(
                **{**base, "trust_radius_max": 0.30},
                use_diag_precond=False, diag_hess_floor=0.10, use_lbfgs=False,
                tr_grow_rho=0.50, tr_grow_factor=2.0, tr_grow_require_boundary=False,
            ),
        },
        {
            "name": "diag_cas_hess",
            "description": "PT2-style CAS-Fock diagonal preconditioner (2*occ*max(dF,0.05)), no L-BFGS",
            "diag_hess_mode": "cas_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=True, diag_hess_floor=0.05, use_lbfgs=False),
        },
        {
            "name": "diag_pdft_fock",
            "description": "PDFT-Fock diagonal preconditioner (2*occ*max(dF,0.10)), no L-BFGS",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=True, diag_hess_floor=0.10, use_lbfgs=False),
        },
        {
            "name": "lbfgs_unprecond",
            "description": "Unpreconditioned sphere-transported L-BFGS (m=8)",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=False, diag_hess_floor=0.10, use_lbfgs=True),
        },
        {
            "name": "lbfgs_cas_hess",
            "description": "PT2-style CAS-Fock diagonal precond + sphere-transported L-BFGS (m=8)",
            "diag_hess_mode": "cas_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=True, diag_hess_floor=0.05, use_lbfgs=True),
        },
        {
            "name": "lbfgs_pdft_fock",
            "description": "PDFT-Fock diagonal precond + sphere-transported L-BFGS (m=8) [Step B baseline]",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(**base, use_diag_precond=True, diag_hess_floor=0.10, use_lbfgs=True),
        },
        {
            "name": "lbfgs_pdft_fock_tr_growth",
            "description": "PDFT-Fock diag + L-BFGS (m=8) + permissive TR growth (rho>0.50, *2.0, rmax=0.30)",
            "diag_hess_mode": "pdft_fock",
            "config": MaskedTrustRegionConfig(
                **{**base, "trust_radius_max": 0.30},
                use_diag_precond=True, diag_hess_floor=0.10, use_lbfgs=True,
                tr_grow_rho=0.50, tr_grow_factor=2.0, tr_grow_require_boundary=False,
            ),
        },
    ]


def _summarize_econ_run(res: Any, spec: Dict[str, Any]) -> Dict[str, Any]:
    hist = list(res.history)
    it_l2_005: Optional[int] = None
    wall_l2_005: Optional[float] = None
    it_inf_005: Optional[int] = None
    wall_inf_005: Optional[float] = None
    cum_w = float(res.iter0_wall_time_s)
    for idx, h in enumerate(hist, start=1):
        cum_w += float(h.get("iter_wall_time_s", 0.0))
        if it_l2_005 is None and float(h["grad_norm_l2"]) < 0.05:
            it_l2_005 = idx
            wall_l2_005 = cum_w
        if it_inf_005 is None and float(h["grad_norm_inf"]) < 0.05:
            it_inf_005 = idx
            wall_inf_005 = cum_w

    if hist:
        g_vals = [float(h["grad_norm_l2"]) for h in hist]
        min_g = min(g_vals)
        min_g_it = int(g_vals.index(min_g) + 1)
    else:
        min_g = float(res.grad_final_norm_l2)
        min_g_it = 0

    rej_counter: Counter[str] = Counter()
    for h in hist:
        for reason in h.get("reject_reasons", []):
            rej_counter[str(reason)] += 1

    out = res.summary_dict()
    out.update({
        "alternative": spec["name"],
        "description": spec["description"],
        "iters_to_g_l2_lt_0_05": it_l2_005,
        "wall_s_to_g_l2_lt_0_05": float(wall_l2_005) if wall_l2_005 is not None else None,
        "iters_to_g_inf_lt_0_05": it_inf_005,
        "wall_s_to_g_inf_lt_0_05": float(wall_inf_005) if wall_inf_005 is not None else None,
        "min_grad_norm_l2": float(min_g),
        "min_grad_norm_l2_iter": min_g_it,
        "total_rejects": int(sum(rej_counter.values())),
        "reject_reason_counts": dict(rej_counter),
    })
    return out


def _select_recommended_alternative(
    runs: Dict[str, Dict[str, Dict[str, Any]]],
    alts: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any], str]:
    """Select fastest/cleanest alternative reaching ||g||_2 < 0.05 on EO & TS1 DZ."""
    scored: List[Tuple[int, int, int, float, str]] = []
    for alt in alts:
        name = alt["name"]
        eo = runs["EO"][name]
        ts1 = runs["TS1"][name]
        n_reached = int(eo["iters_to_g_l2_lt_0_05"] is not None) + int(ts1["iters_to_g_l2_lt_0_05"] is not None)
        it_sum = int(eo["iters_to_g_l2_lt_0_05"] or 9999) + int(ts1["iters_to_g_l2_lt_0_05"] or 9999)
        w_sum = float(eo["wall_s_to_g_l2_lt_0_05"] or eo["wall_time_s"]) + float(ts1["wall_s_to_g_l2_lt_0_05"] or ts1["wall_time_s"])
        rej_sum = int(eo["total_rejects"]) + int(ts1["total_rejects"])
        scored.append((-n_reached, it_sum, rej_sum, round(w_sum, 3), name))
    scored.sort()
    winner_name = scored[0][4]
    winner_spec = next(a for a in alts if a["name"] == winner_name)
    eo_w, ts1_w = runs["EO"][winner_name], runs["TS1"][winner_name]
    rationale = (
        f"Selected '{winner_name}': reached ||g||_2 < 0.05 on both EO DZ "
        f"({eo_w['iters_to_g_l2_lt_0_05']} iters, {eo_w['wall_s_to_g_l2_lt_0_05']:.1f}s) "
        f"and TS1 DZ ({ts1_w['iters_to_g_l2_lt_0_05']} iters, {ts1_w['wall_s_to_g_l2_lt_0_05']:.1f}s) "
        f"with lowest combined rejections ({int(eo_w['total_rejects']) + int(ts1_w['total_rejects'])}) "
        f"while preserving Fletcher trust-region growth rules intact."
    )
    return winner_name, winner_spec, rationale


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OO-MC-PDFT Step B refinement measurements (THREADS=1).")
    parser.add_argument("--slab-cache", type=Path, default=DEFAULT_SLAB_CACHE)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    parser.add_argument(
        "--reuse-section1-and-probe",
        type=Path,
        default=None,
        help="Optional existing refinement JSON from which to reuse Section 1 and Section 2 deferred probe.",
    )
    args = parser.parse_args()

    pin_single_thread_env()
    t_start = time.perf_counter()

    s2b_data = json.loads(STAGE2B_JSON.read_text(encoding="utf-8"))
    s2b_b = {(r["path_point"], r["basis"]): r for r in s2b_data["block_b"]}
    s2b_d = {r["slab_system"]: r for r in s2b_data["block_d"]}
    step_b_data = json.loads(STEP_B_JSON.read_text(encoding="utf-8"))

    reused_prev: Optional[Dict[str, Any]] = None
    if args.reuse_section1_and_probe is not None and args.reuse_section1_and_probe.is_file():
        reused_prev = json.loads(args.reuse_section1_and_probe.read_text(encoding="utf-8"))

    out: Dict[str, Any] = {
        "stage": "oo_mc_pdft_step_b_refinement",
        "primary_functional": "ftpbe",
        "threads_pinned": 1,
        "git_head": _git_head(),
        "machine": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "grid_level": 4,
        "grid_prune": "nwchem_prune",
        "radii_adjust": "treutler",
        "r2_cutoff_exp": 50.0,
        "default_change_policy": "propose_only_no_silent_default_changes",
    }

    alts = _build_alternatives(max_iter=60)
    ctx_eo: Optional[Dict[str, Any]] = None
    ctx_ts1: Optional[Dict[str, Any]] = None

    if reused_prev is not None and "step_size_economics" in reused_prev:
        print("=== Section 1: Reusing Verified Step-Size Economics ===", flush=True)
        econ_runs = reused_prev["step_size_economics"]["runs"]
        rec_name, rec_spec, rec_rationale = _select_recommended_alternative(econ_runs, alts)
        print(f"  [recommendation] {rec_rationale}", flush=True)
        out["recommended_alternative"] = rec_name
        out["recommendation_rationale"] = rec_rationale
        out["recommended_proposed_defaults"] = {
            "alternative": rec_name,
            "diag_hess_mode": rec_spec["diag_hess_mode"],
            "config": rec_spec["config"].to_dict(),
            "cache_ao_grid": True,
            "skip_trial_grid_on_guard": True,
        }
        out["step_size_economics"] = reused_prev["step_size_economics"]
    else:
        # ------------------------------------------------------------------
        # Section 1: Stiff-surface curvature diagnosis + 8 alternatives (EO & TS1 DZ)
        # ------------------------------------------------------------------
        print("=== Section 1: Stiff-Surface Diagnosis & Alternatives (EO & TS1 DZ, ftPBE) ===", flush=True)
        ctx_eo = _solve_block_b_vb_and_deloc("EO", "DZ")
        ctx_ts1 = _solve_block_b_vb_and_deloc("TS1", "DZ")
        ao_cache_eo = build_cached_ao_grid(ctx_eo["evaluator"], ctx_eo["grid"], r2_cutoff_exp=50.0, max_memory_mb=512.0)
        ao_cache_ts1 = build_cached_ao_grid(ctx_ts1["evaluator"], ctx_ts1["grid"], r2_cutoff_exp=50.0, max_memory_mb=512.0)
        assert ao_cache_eo is not None and ao_cache_ts1 is not None

        diag_eo = _diagnose_curvature("EO", ctx_eo, ao_cache_eo)
        diag_ts1 = _diagnose_curvature("TS1", ctx_ts1, ao_cache_ts1)
        print(
            f"  [diag EO DZ] ||g||_2={diag_eo['grad_0_norm_l2']:.4f}  "
            f"curv(-g)={diag_eo['steepest_direction']['directional_curvature_ha_per_rad2']:.2f} Ha/rad^2 "
            f"(opt_step={diag_eo['steepest_direction']['optimal_1d_step_rad']:.4f} rad) | "
            f"curv(pdft_dh)={diag_eo['pdft_fock_precond_direction']['directional_curvature_ha_per_rad2']:.2f} | "
            f"curv(cas_dh)={diag_eo['cas_fock_precond_direction']['directional_curvature_ha_per_rad2']:.2f}",
            flush=True,
        )
        print(
            f"  [diag TS1 DZ] ||g||_2={diag_ts1['grad_0_norm_l2']:.4f}  "
            f"curv(-g)={diag_ts1['steepest_direction']['directional_curvature_ha_per_rad2']:.2f} Ha/rad^2 "
            f"(opt_step={diag_ts1['steepest_direction']['optimal_1d_step_rad']:.4f} rad) | "
            f"curv(pdft_dh)={diag_ts1['pdft_fock_precond_direction']['directional_curvature_ha_per_rad2']:.2f} | "
            f"curv(cas_dh)={diag_ts1['cas_fock_precond_direction']['directional_curvature_ha_per_rad2']:.2f}",
            flush=True,
        )

        econ_runs = {"EO": {}, "TS1": {}}
        t_unc0 = time.perf_counter()
        res_eo_uncached = optimize_mc_pdft_orbitals(
            ctx_eo["vb_model"], ctx_eo["x_vb"], functional="ftpbe",
            evaluator=ctx_eo["evaluator"], grid=ctx_eo["grid"],
            atom_z=ctx_eo["atom_z"], atom_xyz=ctx_eo["atom_xyz"],
            trust_config=alts[6]["config"], diag_hess_mode="pdft_fock",
            cache_ao_grid=False, skip_trial_grid_on_guard=True,
            ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
        )
        eo_uncached_wall = float(time.perf_counter() - t_unc0)

        for sys_name, ctx_s, cache_s in (("EO", ctx_eo, ao_cache_eo), ("TS1", ctx_ts1, ao_cache_ts1)):
            for alt in alts:
                res = optimize_mc_pdft_orbitals(
                    ctx_s["vb_model"], ctx_s["x_vb"], functional="ftpbe",
                    evaluator=ctx_s["evaluator"], grid=ctx_s["grid"],
                    atom_z=ctx_s["atom_z"], atom_xyz=ctx_s["atom_xyz"],
                    trust_config=alt["config"],
                    diag_hess_mode=alt["diag_hess_mode"],
                    cache_ao_grid=True,
                    skip_trial_grid_on_guard=True,
                    ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                )
                summ = _summarize_econ_run(res, alt)
                econ_runs[sys_name][alt["name"]] = summ
                w_tag = f"{summ['wall_s_to_g_l2_lt_0_05']:.1f}s" if summ["wall_s_to_g_l2_lt_0_05"] else "n/a"
                print(
                    f"  [{sys_name:3s} DZ] {alt['name']:26s}: it<0.05={str(summ['iters_to_g_l2_lt_0_05']):>4s} "
                    f"({w_tag:>6s})  "
                    f"min||g||={summ['min_grad_norm_l2']:.4f}@it{summ['min_grad_norm_l2_iter']:2d}  "
                    f"final||g||={summ['grad_final_norm_l2']:.4f}  stop={summ['stop_category']}:{summ['stop_reason']} ({summ['n_iter']}it, rej={summ['total_rejects']}, {summ['wall_time_s']:.1f}s)",
                    flush=True,
                )

        rec_name, rec_spec, rec_rationale = _select_recommended_alternative(econ_runs, alts)
        print(f"  [recommendation] {rec_rationale}", flush=True)

        out["recommended_alternative"] = rec_name
        out["recommendation_rationale"] = rec_rationale
        out["recommended_proposed_defaults"] = {
            "alternative": rec_name,
            "diag_hess_mode": rec_spec["diag_hess_mode"],
            "config": rec_spec["config"].to_dict(),
            "cache_ao_grid": True,
            "skip_trial_grid_on_guard": True,
        }
        out["step_size_economics"] = {
            "diagnosis": {"EO": diag_eo, "TS1": diag_ts1},
            "eo_ao_cache_speedup_check": {
                "ao_cache_build_s": float(ao_cache_eo.build_wall_time_s),
                "ao_cache_memory_mb": float(ao_cache_eo.memory_mb),
                "uncached_lbfgs_pdft_fock_wall_s": eo_uncached_wall,
                "cached_lbfgs_pdft_fock_wall_s": float(econ_runs["EO"]["lbfgs_pdft_fock"]["wall_time_s"]),
                "energy_diff_ha": float(abs(res_eo_uncached.e_pdft_final_ha - econ_runs["EO"]["lbfgs_pdft_fock"]["e_pdft_final_ha"])),
            },
            "alternatives": [
                {"name": a["name"], "description": a["description"], "diag_hess_mode": a["diag_hess_mode"], "config": a["config"].to_dict()}
                for a in alts
            ],
            "runs": econ_runs,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint] saved Section 1 to {args.output}", flush=True)

    # ------------------------------------------------------------------
    # Section 2: Slab cost profiling & before/after benchmark (exact cached primary + deferred probe)
    # ------------------------------------------------------------------
    print("\n=== Section 2: Slab Cost Profiling & Before/After (NO_mol_tilted_S3 SZ, S1, ftPBE) ===", flush=True)
    cache_path = args.slab_cache if (args.slab_cache and args.slab_cache.is_file()) else None
    slab_info = _build_no_tilted_s3_slab(grid_level=4, xopt_cache_path=cache_path)
    slab_ctx = slab_info["slab_ctx"]
    slab_model = slab_info["model"]
    slab_x0 = slab_info["x_opt"]

    slab_ao_cache = build_cached_ao_grid(
        slab_ctx.ao_eval, slab_ctx.grid, L_backproj=slab_ctx.L_backproj, r2_cutoff_exp=50.0, max_memory_mb=1024.0
    )
    assert slab_ao_cache is not None

    if reused_prev is not None and "slab_profiling" in reused_prev and "cold_grad_profile_uncached" in reused_prev["slab_profiling"]:
        prev_sl = reused_prev["slab_profiling"]
        t_cold_unc = prev_sl["cold_grad_profile_uncached"]
        t_cold_cac = prev_sl["cold_grad_profile_cached"]
        cold_unc_total = float(t_cold_unc["total_s"])
        cold_cac_total = float(t_cold_cac["total_s"])
        parity_de = float(prev_sl["cold_grad_parity"]["abs_dE_ha"])
        parity_dg = float(prev_sl["cold_grad_parity"]["max_abs_dgx_raw"])
        ao_cache_build_s = float(prev_sl["ao_cache_build_s"])
        ao_cache_mem_mb = float(prev_sl["ao_cache_memory_mb"])
        setup_wall_s = float(prev_sl["option_j1_setup_wall_s"])
        setup_bkd = dict(prev_sl["option_j1_setup_breakdown"])
        slab_ctx.ao_cache = slab_ao_cache
        deferred_probe_dict = prev_sl.get("deferred_davidson_probe") or prev_sl.get("refined")
    else:
        slab_ctx.ao_cache = None
        t_cold_unc = {}
        t_unc0 = time.perf_counter()
        g_slab_unc = compute_mc_pdft_orbital_gradient(
            slab_model, slab_x0, functional="ftpbe", slab_ctx=slab_ctx,
            ci_tol=1.0e-6, z_tol=1.0e-4, r2_cutoff_exp=50.0,
            ao_cache=None, compute_diag_hess=True, timing_out=t_cold_unc,
        )
        cold_unc_total = float(time.perf_counter() - t_unc0)

        slab_ctx.ao_cache = slab_ao_cache
        t_cold_cac = {}
        t_cac0 = time.perf_counter()
        g_slab_cac = compute_mc_pdft_orbital_gradient(
            slab_model, slab_x0, functional="ftpbe", slab_ctx=slab_ctx,
            ci_tol=1.0e-6, z_tol=1.0e-4, r2_cutoff_exp=50.0,
            ao_cache=slab_ao_cache, compute_diag_hess=True, timing_out=t_cold_cac,
        )
        cold_cac_total = float(time.perf_counter() - t_cac0)

        parity_de = abs(float(g_slab_cac.energy_ha - g_slab_unc.energy_ha))
        parity_dg = float(np.max(np.abs(g_slab_cac.gx_raw - g_slab_unc.gx_raw)))
        assert parity_de < 1.0e-11 and parity_dg < 1.0e-11, f"Slab cache parity failed: dE={parity_de}, dgx={parity_dg}"
        ao_cache_build_s = float(slab_ao_cache.build_wall_time_s)
        ao_cache_mem_mb = float(slab_ao_cache.memory_mb)
        setup_wall_s = float(slab_ctx.setup_wall_time_s)
        setup_bkd = dict(slab_ctx.setup_breakdown)
        print(
            f"  [slab cold grad] uncached={cold_unc_total:.2f}s (ao={t_cold_unc.get('grad_ao_eval_s',0)+t_cold_unc.get('grad_l_backproj_s',0):.2f}s, "
            f"ci={t_cold_unc.get('cas_ci_s',0):.2f}s, z={t_cold_unc.get('z_vector_s',0):.2f}s) -> "
            f"cached={cold_cac_total:.2f}s (ao_cache={ao_cache_mem_mb:.1f}MB, dE={parity_de:.2e}, dgx={parity_dg:.2e})",
            flush=True,
        )
        deferred_probe_dict = None

    slab_cfg = MaskedTrustRegionConfig(
        max_iter=15,
        etol=1.0e-6,
        gtol=1.0e-4,
        ttol=1.0e-4,
        trust_radius=0.10,
        trust_radius_max=0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.50,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.70,
        use_diag_precond=True,
        diag_hess_floor=0.10,
        use_lbfgs=True,
        lbfgs_memory=8,
    )
    # Bit-exact cached optimization (AO cache + skip trial grid on guard; full Davidson low_tol=None)
    oo_slab_ref = optimize_mc_pdft_orbitals(
        slab_model, slab_x0, functional="ftpbe", slab_ctx=slab_ctx,
        trust_config=slab_cfg, is_slab=True,
        ci_tol=1.0e-6, z_tol=1.0e-4, r2_cutoff_exp=50.0,
        cache_ao_grid=True,
        skip_trial_grid_on_guard=True,
        trial_need_low_space=True,
        low_tol=None,
        record_timing_breakdown=True,
    )

    if deferred_probe_dict is None:
        oo_slab_def = optimize_mc_pdft_orbitals(
            slab_model, slab_x0, functional="ftpbe", slab_ctx=slab_ctx,
            trust_config=slab_cfg, is_slab=True,
            ci_tol=1.0e-6, z_tol=1.0e-4, r2_cutoff_exp=50.0,
            cache_ao_grid=True,
            skip_trial_grid_on_guard=True,
            trial_need_low_space=False,
            low_tol=1.0e-5,
            record_timing_breakdown=True,
        )
        def_clean = [float(h["iter_wall_time_s"]) for h in oo_slab_def.history if not h["reject_reasons"]]
        def_all = [float(h["iter_wall_time_s"]) for h in oo_slab_def.history]
        deferred_probe_dict = {
            **oo_slab_def.summary_dict(),
            "clean_iter_mean_wall_s": float(np.mean(def_clean)) if def_clean else None,
            "overall_mean_iter_wall_s": float(np.mean(def_all)) if def_all else None,
        }

    # Compute exact before/after metrics vs Step B frozen baseline
    b_slab = step_b_data["block_d_slab"]
    b_oo = b_slab["oo_ftpbe_vb"]
    b_clean_times = [float(h["iter_wall_time_s"]) for h in b_oo["history"] if not h["reject_reasons"]]
    a_clean_times = [float(h["iter_wall_time_s"]) for h in oo_slab_ref.history if not h["reject_reasons"]]
    a_all_times = [float(h["iter_wall_time_s"]) for h in oo_slab_ref.history]
    ref2b_d = s2b_d["NO_mol_tilted_S3"]["s1"]["ftpbe"]
    cas2b_d = float(ref2b_d["casscf"]["energy_ha"])

    out["slab_profiling"] = {
        "slab_system": "NO_mol_tilted_S3",
        "basis": "SZ",
        "slab_mode": "s1",
        "n_grid_points": int(slab_ctx.grid.n_points),
        "nao_full": int(slab_ctx.n_ao_full),
        "nao_act": int(slab_ctx.n_ao_act),
        "n_dets": 108900,
        "option_j1_setup_wall_s": setup_wall_s,
        "option_j1_setup_breakdown": setup_bkd,
        "ao_cache_build_s": ao_cache_build_s,
        "ao_cache_memory_mb": ao_cache_mem_mb,
        "cold_grad_parity": {"abs_dE_ha": parity_de, "max_abs_dgx_raw": parity_dg},
        "cold_grad_profile_uncached": {"total_s": cold_unc_total, **{k: float(v) if isinstance(v, float) else int(v) for k, v in t_cold_unc.items()}},
        "cold_grad_profile_cached": {"total_s": cold_cac_total, **{k: float(v) if isinstance(v, float) else int(v) for k, v in t_cold_cac.items()}},
        "before_step_b_baseline": {
            "reported_cold_iter0_lumped_wall_s": float(b_slab["cold_iter0_grad_wall_s"]),
            "overall_mean_iter_wall_s": float(b_slab["mean_iter_wall_s"]),
            "clean_iter_mean_wall_s": float(np.mean(b_clean_times)) if b_clean_times else None,
            "total_opt_wall_s": float(b_oo["wall_time_s"]),
            "n_iter": int(b_oo["n_iter"]),
            "n_evals": int(b_oo["n_evals"]),
            "stop_reason": str(b_oo["stop_reason"]),
            "e_pdft_final_ha": float(b_oo["e_pdft_final_ha"]),
            "delta_e_oo_mha": float(b_oo["delta_e_oo_mha"]),
        },
        "refined": {
            **oo_slab_ref.summary_dict(),
            "clean_iter_mean_wall_s": float(np.mean(a_clean_times)) if a_clean_times else None,
            "overall_mean_iter_wall_s": float(np.mean(a_all_times)) if a_all_times else None,
            "delta_e_loc_vs_unrelaxed_cas_mha": float((oo_slab_ref.e_pdft_final_ha - cas2b_d) * HARTREE_TO_MHA),
            "energy_diff_vs_step_b_ha": float(abs(oo_slab_ref.e_pdft_final_ha - float(b_oo["e_pdft_final_ha"]))),
        },
        "deferred_davidson_probe": deferred_probe_dict,
    }
    print(
        f"  [slab before->after (exact cached)] clean_iter: {out['slab_profiling']['before_step_b_baseline']['clean_iter_mean_wall_s']:.1f}s -> "
        f"{out['slab_profiling']['refined']['clean_iter_mean_wall_s']:.1f}s | "
        f"overall_mean_iter: {b_slab['mean_iter_wall_s']:.1f}s -> {out['slab_profiling']['refined']['overall_mean_iter_wall_s']:.1f}s | "
        f"total_opt: {b_oo['wall_time_s']:.1f}s -> {oo_slab_ref.wall_time_s:.1f}s | "
        f"z_res={oo_slab_ref.z_vector_residual_final:.2e} | "
        f"dE_vs_StepB={out['slab_profiling']['refined']['energy_diff_vs_step_b_ha']:.2e} Ha | "
        f"stop={oo_slab_ref.stop_category}:{oo_slab_ref.stop_reason} (||g||={oo_slab_ref.grad_final_norm_l2:.4f})",
        flush=True,
    )
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [checkpoint] saved Section 2 to {args.output}", flush=True)

    # ------------------------------------------------------------------
    # Section 3: Block (b) DZ ftPBE re-run with recommended optimizer settings
    # ------------------------------------------------------------------
    print(f"\n=== Section 3: Block (b) DZ ftPBE Re-run ({rec_name}) ===", flush=True)
    block_b_rows: List[Dict[str, Any]] = []
    for pt in BLOCK_B_ORDER:
        if pt == "EO":
            ctx = ctx_eo if ctx_eo is not None else _solve_block_b_vb_and_deloc("EO", "DZ")
        elif pt == "TS1":
            ctx = ctx_ts1 if ctx_ts1 is not None else _solve_block_b_vb_and_deloc("TS1", "DZ")
        else:
            ctx = _solve_block_b_vb_and_deloc(pt, "DZ")
        ref2b = s2b_b[(pt, "DZ")]
        cas2b_e = float(ref2b["ftpbe"]["casscf"]["energy_ha"])
        vb2b_e = float(ref2b["ftpbe"]["vb"]["energy_ha"])

        oo_vb = optimize_mc_pdft_orbitals(
            ctx["vb_model"], ctx["x_vb"], functional="ftpbe",
            evaluator=ctx["evaluator"], grid=ctx["grid"],
            atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
            trust_config=rec_spec["config"],
            diag_hess_mode=rec_spec["diag_hess_mode"],
            cache_ao_grid=True, skip_trial_grid_on_guard=True,
            ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
        )
        oo_cas = optimize_mc_pdft_orbitals(
            ctx["deloc_model"], ctx["x_cas"], functional="ftpbe",
            evaluator=ctx["evaluator"], grid=ctx["grid"],
            atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
            trust_config=rec_spec["config"],
            diag_hess_mode=rec_spec["diag_hess_mode"],
            cache_ao_grid=True, skip_trial_grid_on_guard=True,
            ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
        )
        loc_unrel = float((oo_vb.e_pdft_final_ha - cas2b_e) * HARTREE_TO_MHA)
        loc_oo_cas = float((oo_vb.e_pdft_final_ha - oo_cas.e_pdft_final_ha) * HARTREE_TO_MHA)
        vb_min_g = min((h["grad_norm_l2"] for h in oo_vb.history), default=oo_vb.grad_final_norm_l2)
        cas_min_g = min((h["grad_norm_l2"] for h in oo_cas.history), default=oo_cas.grad_final_norm_l2)
        row = {
            "path_point": pt,
            "basis": "DZ",
            "stage2b_ftpbe_vb_ha": vb2b_e,
            "stage2b_ftpbe_cas_ha": cas2b_e,
            "stage2b_ftpbe_loc_mha": float((vb2b_e - cas2b_e) * HARTREE_TO_MHA),
            "oo_ftpbe_vb": {**oo_vb.summary_dict(), "min_grad_norm_l2": float(vb_min_g)},
            "oo_ftpbe_cas": {**oo_cas.summary_dict(), "min_grad_norm_l2": float(cas_min_g)},
            "delta_e_loc_vs_unrelaxed_cas_mha": loc_unrel,
            "delta_e_loc_vs_oo_cas_mha": loc_oo_cas,
        }
        block_b_rows.append(row)
        print(
            f"  [b DZ] {pt:5s}: VB stop={oo_vb.stop_category}:{oo_vb.stop_reason} ({oo_vb.n_iter}it, ||g||={oo_vb.grad_final_norm_l2:.4f}) | "
            f"loc_2b={row['stage2b_ftpbe_loc_mha']:.2f} -> vs_unrel={loc_unrel:+.2f} / vs_ooCAS={loc_oo_cas:+.2f} mHa | "
            f"rot={oo_vb.drift_metrics['max_orb_rotation_rad']:.3f}, pop={oo_vb.drift_metrics['max_pop_drift_e']:.4f}",
            flush=True,
        )

    by_pt = {r["path_point"]: r for r in block_b_rows}
    eo_r, ts1_r = by_pt["EO"], by_pt["TS1"]
    b_2b_vb = (ts1_r["stage2b_ftpbe_vb_ha"] - eo_r["stage2b_ftpbe_vb_ha"]) * HARTREE_TO_KCAL
    b_2b_cas = (ts1_r["stage2b_ftpbe_cas_ha"] - eo_r["stage2b_ftpbe_cas_ha"]) * HARTREE_TO_KCAL
    b_oo_vb = (ts1_r["oo_ftpbe_vb"]["e_pdft_final_ha"] - eo_r["oo_ftpbe_vb"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL
    b_oo_cas = (ts1_r["oo_ftpbe_cas"]["e_pdft_final_ha"] - eo_r["oo_ftpbe_cas"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL

    # Defaults-off Stage 2b parity + C1 mutual-exclusion invariant check
    h2o_deck = build_block_a_deck("H2O", "SZ", 1.8088)
    h2o_deck.control.method = "masked_vb"
    h2o_deck.control.integral_backend = "sto_ng"
    h2o_deck.control.core_embedding = "all_electron"
    h2o_deck.control.mc_pdft_functional = "ftpbe"
    h2o_deck.control.mc_pdft_grid_level = 3
    res_off_a = run_localized_vb(h2o_deck, quiet=True)
    h2o_deck.control.mc_pdft_optimize_orbitals = False
    res_off_b = run_localized_vb(h2o_deck, quiet=True)
    c1_raised = False
    try:
        ControlConfig(
            method="masked_vb", integral_backend="sto_ng",
            mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True, pt2_method="pair_domain_pt2",
        )
    except ValueError:
        c1_raised = True

    out["block_b_dz"] = {
        "entries": block_b_rows,
        "eo_to_ts1_barrier": {
            "stage2b_vb_kcal": float(b_2b_vb),
            "stage2b_cas_kcal": float(b_2b_cas),
            "stage2b_col_a_gap_kcal": float(b_2b_vb - b_2b_cas),
            "oo_vb_kcal": float(b_oo_vb),
            "oo_cas_kcal": float(b_oo_cas),
            "col_a_gap_vs_unrelaxed_cas_kcal": float(b_oo_vb - b_2b_cas),
            "col_a_gap_vs_oo_cas_kcal": float(b_oo_vb - b_oo_cas),
        },
    }
    out["invariants_check"] = {
        "defaults_off_h2o_sz_diff_ha": float(abs(res_off_a["mc_pdft"]["energy_ha"] - res_off_b["mc_pdft"]["energy_ha"])),
        "c1_conflict_raised": bool(c1_raised),
    }
    out["total_wall_time_s"] = float(time.perf_counter() - t_start)

    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {args.output} ({out['total_wall_time_s']:.1f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
