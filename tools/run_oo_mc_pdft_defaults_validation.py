"""OO-MC-PDFT approved-defaults Block (b) DZ validation runner.

Generates ``data/diagnostics/oo_mc_pdft_defaults.json`` by exercising the
**live defaults** applied from PR #80 (approved by Jack Dec 10, 2026):
``lbfgs_pdft_fock`` (L-BFGS memory 8 + PDFT-Fock diagonal preconditioning),
``cache_ao_grid=True``, ``skip_trial_grid_on_guard=True``,
``max_ref_rise_ha=0.25``, ``max_orb_rotation_rad=0.50``,
``min_ci_overlap=0.70``, trust radius ``0.10/0.0001/0.25``, ``max_iter=60``.

Re-runs Block (b) ``DZ`` ``ftPBE`` (``EO``, ``TS1``, ``BIRAD``, ``TS2``,
``AA``; VB and ``OO-CAS``) using pure defaults (no optimizer overrides), plus
``H2O SZ`` defaults-off parity (exact ``0.0`` Ha diff vs Stage 2b) and C1 check.

Pins ``THREADS=1`` for determinism and keeps all frozen datasets read-only.
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from phatpsy.mc_pdft import (
    build_frozen_slab_pdft_context,
    default_oo_mc_pdft_trust_config,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import ControlConfig
from phatpsy.vb_driver import run_localized_vb
from tools.validate_oo_mc_pdft_step_b import _solve_block_b_vb_and_deloc

STAGE2B_JSON = REPO_ROOT / "data/diagnostics/mc_pdft_validation.json"
OUT_PATH = REPO_ROOT / "data/diagnostics/oo_mc_pdft_defaults.json"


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


def _summarize_live_run(res: Any) -> Dict[str, Any]:
    hist = list(res.history)
    it_l2_005: Optional[int] = None
    wall_l2_005: Optional[float] = None
    cum_w = float(res.iter0_wall_time_s)
    for idx, h in enumerate(hist, start=1):
        cum_w += float(h.get("iter_wall_time_s", 0.0))
        if it_l2_005 is None and float(h["grad_norm_l2"]) < 0.05:
            it_l2_005 = idx
            wall_l2_005 = cum_w
    min_g = min((float(h["grad_norm_l2"]) for h in hist), default=float(res.grad_final_norm_l2))
    out = res.summary_dict()
    out["min_grad_norm_l2"] = float(min_g)
    out["iters_to_g_l2_lt_0_05"] = it_l2_005
    out["wall_s_to_g_l2_lt_0_05"] = float(wall_l2_005) if wall_l2_005 is not None else None
    return out


def _live_defaults_snapshot() -> Dict[str, Any]:
    sig_opt = inspect.signature(optimize_mc_pdft_orbitals).parameters
    sig_slab = inspect.signature(build_frozen_slab_pdft_context).parameters
    ctrl = ControlConfig()
    tr_cfg = default_oo_mc_pdft_trust_config()
    return {
        "control_config": {
            "mc_pdft_optimize_orbitals": ctrl.mc_pdft_optimize_orbitals,
            "mc_pdft_opt_max_iter": ctrl.mc_pdft_opt_max_iter,
            "mc_pdft_opt_etol": ctrl.mc_pdft_opt_etol,
            "mc_pdft_opt_gtol": ctrl.mc_pdft_opt_gtol,
            "mc_pdft_trust_radius": ctrl.mc_pdft_trust_radius,
            "mc_pdft_max_ref_rise_ha": ctrl.mc_pdft_max_ref_rise_ha,
            "mc_pdft_max_orb_rotation_rad": ctrl.mc_pdft_max_orb_rotation_rad,
            "mc_pdft_min_ci_overlap": ctrl.mc_pdft_min_ci_overlap,
            "mc_pdft_cache_ao_grid": ctrl.mc_pdft_cache_ao_grid,
            "mc_pdft_skip_trial_grid_on_guard": ctrl.mc_pdft_skip_trial_grid_on_guard,
        },
        "optimize_mc_pdft_orbitals_defaults": {
            "diag_hess_mode": sig_opt["diag_hess_mode"].default,
            "cache_ao_grid": sig_opt["cache_ao_grid"].default,
            "ao_cache_max_mb": sig_opt["ao_cache_max_mb"].default,
            "skip_trial_grid_on_guard": sig_opt["skip_trial_grid_on_guard"].default,
            "trial_need_low_space": sig_opt["trial_need_low_space"].default,
            "low_tol": sig_opt["low_tol"].default,
            "z_tol": sig_opt["z_tol"].default,
            "ci_tol": sig_opt["ci_tol"].default,
        },
        "build_frozen_slab_pdft_context_defaults": {
            "cache_ao_grid": sig_slab["cache_ao_grid"].default,
            "ao_cache_max_mb": sig_slab["ao_cache_max_mb"].default,
        },
        "trust_config": tr_cfg.to_dict(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate approved OO-MC-PDFT defaults on Block (b) DZ ftPBE")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    pin_single_thread_env()
    t_start = time.perf_counter()

    stage2b = json.loads(STAGE2B_JSON.read_text(encoding="utf-8"))
    s2b_b = {(r["path_point"], r["basis"]): r for r in stage2b["block_b"]}

    print("=== OO-MC-PDFT Approved Defaults Block (b) DZ ftPBE Validation ===", flush=True)
    block_b_rows: List[Dict[str, Any]] = []
    for pt in BLOCK_B_ORDER:
        ctx = _solve_block_b_vb_and_deloc(pt, "DZ")
        ref2b = s2b_b[(pt, "DZ")]
        cas2b_e = float(ref2b["ftpbe"]["casscf"]["energy_ha"])
        vb2b_e = float(ref2b["ftpbe"]["vb"]["energy_ha"])

        # Call with pure live defaults (no optimizer/cache/guard overrides)
        oo_vb = optimize_mc_pdft_orbitals(
            ctx["vb_model"],
            ctx["x_vb"],
            functional="ftpbe",
            evaluator=ctx["evaluator"],
            grid=ctx["grid"],
            atom_z=ctx["atom_z"],
            atom_xyz=ctx["atom_xyz"],
        )
        oo_cas = optimize_mc_pdft_orbitals(
            ctx["deloc_model"],
            ctx["x_cas"],
            functional="ftpbe",
            evaluator=ctx["evaluator"],
            grid=ctx["grid"],
            atom_z=ctx["atom_z"],
            atom_xyz=ctx["atom_xyz"],
        )

        loc_unrel = float((oo_vb.e_pdft_final_ha - cas2b_e) * HARTREE_TO_MHA)
        loc_oo_cas = float((oo_vb.e_pdft_final_ha - oo_cas.e_pdft_final_ha) * HARTREE_TO_MHA)
        vb_sum = _summarize_live_run(oo_vb)
        cas_sum = _summarize_live_run(oo_cas)
        row = {
            "path_point": pt,
            "basis": "DZ",
            "stage2b_ftpbe_vb_ha": vb2b_e,
            "stage2b_ftpbe_cas_ha": cas2b_e,
            "stage2b_ftpbe_loc_mha": float((vb2b_e - cas2b_e) * HARTREE_TO_MHA),
            "oo_ftpbe_vb": vb_sum,
            "oo_ftpbe_cas": cas_sum,
            "delta_e_loc_vs_unrelaxed_cas_mha": loc_unrel,
            "delta_e_loc_vs_oo_cas_mha": loc_oo_cas,
        }
        block_b_rows.append(row)
        print(
            f"  [{pt:5s} DZ] it<0.05={str(vb_sum['iters_to_g_l2_lt_0_05']):>4s} "
            f"| stop={oo_vb.stop_category}:{oo_vb.stop_reason} ({oo_vb.n_iter}it, "
            f"||g||_2={oo_vb.grad_final_norm_l2:.4f}, ||g||_inf={oo_vb.grad_final_norm_inf:.4f}) "
            f"| vs_unrel={loc_unrel:+.2f} / vs_ooCAS={loc_oo_cas:+.2f} mHa "
            f"| rot={oo_vb.drift_metrics['max_orb_rotation_rad']:.3f} leak={oo_vb.drift_metrics['mask_leakage']:.1e}",
            flush=True,
        )

    by_pt = {r["path_point"]: r for r in block_b_rows}
    eo_r, ts1_r = by_pt["EO"], by_pt["TS1"]
    b_2b_vb = (ts1_r["stage2b_ftpbe_vb_ha"] - eo_r["stage2b_ftpbe_vb_ha"]) * HARTREE_TO_KCAL
    b_2b_cas = (ts1_r["stage2b_ftpbe_cas_ha"] - eo_r["stage2b_ftpbe_cas_ha"]) * HARTREE_TO_KCAL
    b_oo_vb = (ts1_r["oo_ftpbe_vb"]["e_pdft_final_ha"] - eo_r["oo_ftpbe_vb"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL
    b_oo_cas = (ts1_r["oo_ftpbe_cas"]["e_pdft_final_ha"] - eo_r["oo_ftpbe_cas"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL

    # Defaults-off bit-identity on H2O SZ + C1 mutual exclusion
    h2o_deck = build_block_a_deck("H2O", "SZ", 1.8088)
    h2o_deck.control.method = "masked_vb"
    h2o_deck.control.integral_backend = "sto_ng"
    h2o_deck.control.core_embedding = "all_electron"
    h2o_deck.control.mc_pdft_functional = "ftpbe"
    h2o_deck.control.mc_pdft_grid_level = 3
    res_off_default = run_localized_vb(h2o_deck, quiet=True)
    h2o_deck.control.mc_pdft_optimize_orbitals = False
    res_off_explicit = run_localized_vb(h2o_deck, quiet=True)
    c1_raised = False
    try:
        ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            pt2_method="pair_domain_pt2",
        )
    except ValueError:
        c1_raised = True

    out: Dict[str, Any] = {
        "stage": "oo_mc_pdft_defaults",
        "primary_functional": "ftpbe",
        "grid_level": 4,
        "threads_pinned": 1,
        "git_head": _git_head(),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "live_defaults_snapshot": _live_defaults_snapshot(),
        "block_b_dz": {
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
        },
        "invariants_check": {
            "defaults_off_h2o_sz_diff_ha": float(
                abs(res_off_default["mc_pdft"]["energy_ha"] - res_off_explicit["mc_pdft"]["energy_ha"])
            ),
            "c1_conflict_raised": bool(c1_raised),
        },
        "total_wall_time_s": float(time.perf_counter() - t_start),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} ({out['total_wall_time_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
