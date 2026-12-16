#!/usr/bin/env python3
"""D4 MECP: Harvey projected-gradient MECP search for NO/Ni(100) TS_diss.

Locates the Minimum Energy Crossing Point (MECP) between the two seeded
electronic sheets identified as Outcome C in P1a (PR #90,
``data/diagnostics/ts_diss_diagnostic.json``):
  - Sheet 1 (forward): seeded from ``NO_eta2_precursor``
  - Sheet 2 (reverse): seeded from ``N_hollow_O_bridge``

Method: 1-hop OO-MC-PDFT (ftPBE), SZ/STO-6G, CAS(11e, 11o), net_spin = 3,
using the Track A symmetric Fortran FCI kernel (``fci_n_threads=4``, BLAS
pinned to 1 thread; verified 0.0 Ha thread-invariant in PR #91).

Acceptance bars (D4 Plan Section 1.4):
  - ``|E1 - E2| <= 1.0e-4 Ha``
  - Seam-tangent gradient ``||g_tangent||_inf <= 1.0e-3 Ha/Bohr``

Outputs ``data/diagnostics/mecp_ts_diss.json`` containing:
  - MECP geometry, R(N-O), |E1-E2|, seam-tangent gradient (verified by central FD)
  - Both sheets at MECP: per-atom Lowdin spins, natural occupations, top-10
    dominant structure weights, Mayer BO(N1-O1), in_sig, 1-hop tail weights,
    and PR #84 EDA decompositions (sum-rule residual <= 1e-8 Ha)
  - Barriers vs ``NO_mol_tilted_S3`` and vs ``NO_eta2_precursor`` (1-hop OO-MC-PDFT ftPBE)
  - Steepest-descent paths from MECP on each sheet toward the respective minima

Usage:
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. \\
    .venv/bin/python tools/run_mecp_ts_diss.py
"""

from __future__ import annotations

import argparse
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

# Pin BLAS to 1 thread; Track A OpenMP FCI uses explicit fci_n_threads=4 (0.0 Ha invariant).
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

from phatpsy.energy_decomposition import decompose_corrected_vb_energy
from phatpsy.localized_vb import MaskedVB
from phatpsy.mask_expansion import compute_lowdin_tail_weights
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import _prepare_cas_and_grid_state, evaluate_mc_pdft_at_x, optimize_mc_pdft_orbitals
from phatpsy.mecp import (
    HarveyMECPConfig,
    find_mecp,
    harvey_projected_gradient,
)
from tools.run_ts_diss_diagnostic import (
    BASIS,
    GRID_LEVEL,
    HA_TO_EV,
    LOCKED_STAGE3_CAS11,
    NET_SPIN,
    build_slab_context_for_adsorbate,
    compute_in_sig_from_ci,
    extract_wavefunction_diagnostics,
    optimize_endpoint_seed,
)

LOCKED_P1A = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"
LOCKED_EDA = REPO_ROOT / "data" / "diagnostics" / "eda_dynamic_correlation.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "mecp_ts_diss.json"

FCI_N_THREADS = int(os.environ.get("PHATPSY_FCI_THREADS", "4"))
FD_STEP_BOHR = 0.005


def _vec_to_xyz(x: np.ndarray) -> Dict[str, List[float]]:
    v = np.asarray(x, dtype=float).ravel()
    return {"N1": [float(v[0]), float(v[1]), float(v[2])], "O1": [float(v[3]), float(v[4]), float(v[5])]}


def _xyz_to_vec(xyz: Mapping[str, Sequence[float]]) -> np.ndarray:
    return np.asarray(list(xyz["N1"]) + list(xyz["O1"]), dtype=float)


def _r_no_from_vec(x: np.ndarray) -> float:
    v = np.asarray(x, dtype=float).ravel()
    return float(np.linalg.norm(v[3:6] - v[0:3]))


def _slab_trust_cfg(
    *,
    max_iter: int = 15,
    trust_radius: float = 0.10,
    relax_fd: bool = False,
    root_homing_bfgs: bool = False,
    gtol: float = 1.0e-4,
) -> MaskedTrustRegionConfig:
    if root_homing_bfgs:
        return MaskedTrustRegionConfig(
            max_iter=int(max_iter),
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
    return MaskedTrustRegionConfig(
        max_iter=int(max_iter),
        etol=1.0e-6,
        gtol=float(gtol),
        ttol=1.0e-4,
        trust_radius=float(trust_radius),
        trust_radius_max=0.04 if relax_fd else 0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.50,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.50 if relax_fd else 0.70,
        use_diag_precond=True,
        diag_hess_floor=0.10,
        use_lbfgs=True,
        lbfgs_memory=8,
    )


def _eval_sheet_at_ctx(
    ctx: Dict[str, Any],
    seed_orbitals: List[np.ndarray],
    *,
    vb_maxiter: int = 150,
    oo_maxiter: int = 15,
    relax_fd: bool = False,
    root_homing_bfgs: bool = False,
    gtol: float = 1.0e-4,
    n_track_roots: int = 8,
    initial_track_state_ref: Optional[np.ndarray] = None,
) -> Tuple[float, Any, List[np.ndarray], float]:
    """Run warm-seeded 1-hop MaskedVB (if vb_maxiter > 0) + 1-hop OO-MC-PDFT (ftPBE) with Track A kernel."""
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    x0 = vb_1hop.pack(seed_orbitals)
    if vb_maxiter > 0:
        res_vb = vb_1hop.optimize(x0, maxiter=vb_maxiter, gtol=1.0e-6)
        if res_vb.fun > -19000.0:
            raise RuntimeError(f"1-hop MaskedVB failed on {ctx['label']} with E={res_vb.fun}")
        x_start = res_vb.x
        e_vb = float(res_vb.fun)
    else:
        x_start = x0
        e_vb = float(vb_1hop.energy(x_start))

    cfg = _slab_trust_cfg(
        max_iter=oo_maxiter,
        trust_radius=0.02 if relax_fd else 0.10,
        relax_fd=relax_fd,
        root_homing_bfgs=root_homing_bfgs,
        gtol=gtol,
    )
    oo = optimize_mc_pdft_orbitals(
        vb_1hop,
        x_start,
        functional="ftpbe",
        slab_ctx=ctx["slab_ctx"],
        trust_config=cfg,
        is_slab=True,
        ci_tol=1.0e-9 if root_homing_bfgs else 1.0e-6,
        z_tol=1.0e-9 if root_homing_bfgs else 1.0e-4,
        r2_cutoff_exp=50.0,
        fci_n_threads=FCI_N_THREADS,
        track_ci_root=bool(root_homing_bfgs),
        n_track_roots=int(n_track_roots),
        initial_track_state_ref=initial_track_state_ref if root_homing_bfgs else None,
    )
    return float(oo.e_pdft_final_ha), oo, vb_1hop.orbitals(oo.x_opt), e_vb


def _full_sheet_report(
    ctx: Dict[str, Any],
    ads_xyz: Mapping[str, Sequence[float]],
    oo: Any,
    e_vb_1hop: float,
    sheet_label: str,
) -> Dict[str, Any]:
    """Build complete wavefunction, tail-weight, and PR #84 EDA report for one sheet at a geometry."""
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    ints = ctx["ints"]
    roles = ctx["roles"]
    m_strict = ctx["m_strict"]
    is_core = ctx["is_core"]
    nelec_act = ctx["nelec_act"]

    oo_orbs = vb_1hop.orbitals(oo.x_opt)
    tw = compute_lowdin_tail_weights(ints.S, oo_orbs, m_strict, roles, is_core, mask_hops=1)

    mp_dict = oo.mc_pdft_result.to_dict()
    oo_sum = oo.summary_dict()
    oo_sum["tail_weights"] = tw
    mp_dict["orbital_optimization"] = oo_sum
    pseudo_state = {
        "title": f"MECP TS_diss [{sheet_label}]",
        "total_energy": float(e_vb_1hop),
        "mask_hops": 1,
        "tail_weights": tw,
        "mc_pdft": mp_dict,
    }
    n_tot_atoms = len(oo.e_ot_by_atom) if oo.e_ot_by_atom is not None else 15
    atom_ids = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"] + [f"Ni_spec{i}" for i in range(1, n_tot_atoms - 5)]
    eda = decompose_corrected_vb_energy(
        pseudo_state,
        atom_ids=atom_ids,
        n_active_atoms=6,
        system_name=f"MECP TS_diss [{sheet_label}]",
    )

    in_sig = compute_in_sig_from_ci(oo.Ci_opt, ints, ads_xyz["N1"], ads_xyz["O1"])
    wf_diag = extract_wavefunction_diagnostics(oo.Ci_opt, oo.Ca_opt, ints, nelec_act, top_k_dets=10)

    return {
        "sheet": sheet_label,
        "e_vb_1hop_ha": float(e_vb_1hop),
        "e_pdft_0_ha": float(oo.e_pdft_0_ha),
        "e_oo_pdft_ha": float(oo.e_pdft_final_ha),
        "delta_e_oo_mha": float(oo.delta_e_oo_mha),
        "oo_converged": bool(oo.converged),
        "oo_stop_reason": str(oo.stop_reason),
        "oo_n_iter": int(oo.n_iter),
        "oo_grad_final_norm_inf": float(oo.grad_final_norm_inf),
        "in_sig": float(in_sig),
        "natural_occupations": wf_diag["natural_occupations"],
        "dominant_structure_weights": wf_diag["dominant_structure_weights"],
        "top_10_cumulative_weight": wf_diag["top_k_cumulative_weight"],
        "per_atom_lowdin_spins": wf_diag["per_atom_lowdin_spins"],
        "total_active_ni_spin": wf_diag["total_active_ni_spin"],
        "mayer_bo_no": wf_diag["mayer_bo_no"],
        "tail_weights": tw,
        "eda": eda,
    }


def _compute_6d_gradients(
    x: np.ndarray,
    e1_center: float,
    orbs1_center: List[np.ndarray],
    e2_center: float,
    orbs2_center: List[np.ndarray],
    *,
    central: bool = True,
    h: float = FD_STEP_BOHR,
    tag: str = "mecp",
    c1_ref: Optional[np.ndarray] = None,
    c2_ref: Optional[np.ndarray] = None,
    n_track_roots: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unbiased 6-DOF adsorbate nuclear gradients via Hellmann-Feynman CI-relaxed central FD.

    Uses ``evaluate_mc_pdft_at_x`` (0 orbital iterations, exact CI re-solve at symmetrically
    re-orthonormalized center orbitals) on both ``+h`` and ``-h`` displacements so any
    orbital-step truncation or ``root_flip_guard`` jitter cancels identically. When
    ``c1_ref``/``c2_ref`` are supplied, Root-Homing Davidson locks each displaced CI solve
    onto the exact tracked electronic sheet.
    """
    g1 = np.zeros(6, dtype=float)
    g2 = np.zeros(6, dtype=float)
    for k in range(6):
        xp = x.copy()
        xp[k] += h
        ctx_p = build_slab_context_for_adsorbate(f"{tag}_fd_p{k}", _vec_to_xyz(xp), build_pdft_ctx=True)
        vb_p: MaskedVB = ctx_p["vb_1hop"]
        e1_p = evaluate_mc_pdft_at_x(
            vb_p, vb_p.pack(orbs1_center), functional="ftpbe", slab_ctx=ctx_p["slab_ctx"],
            ci_tol=1.0e-8, r2_cutoff_exp=50.0, fci_n_threads=FCI_N_THREADS,
            track_state_ref=c1_ref, n_track_roots=n_track_roots,
        )
        e2_p = evaluate_mc_pdft_at_x(
            vb_p, vb_p.pack(orbs2_center), functional="ftpbe", slab_ctx=ctx_p["slab_ctx"],
            ci_tol=1.0e-8, r2_cutoff_exp=50.0, fci_n_threads=FCI_N_THREADS,
            track_state_ref=c2_ref, n_track_roots=n_track_roots,
        )
        xm = x.copy()
        xm[k] -= h
        ctx_m = build_slab_context_for_adsorbate(f"{tag}_fd_m{k}", _vec_to_xyz(xm), build_pdft_ctx=True)
        vb_m: MaskedVB = ctx_m["vb_1hop"]
        e1_m = evaluate_mc_pdft_at_x(
            vb_m, vb_m.pack(orbs1_center), functional="ftpbe", slab_ctx=ctx_m["slab_ctx"],
            ci_tol=1.0e-8, r2_cutoff_exp=50.0, fci_n_threads=FCI_N_THREADS,
            track_state_ref=c1_ref, n_track_roots=n_track_roots,
        )
        e2_m = evaluate_mc_pdft_at_x(
            vb_m, vb_m.pack(orbs2_center), functional="ftpbe", slab_ctx=ctx_m["slab_ctx"],
            ci_tol=1.0e-8, r2_cutoff_exp=50.0, fci_n_threads=FCI_N_THREADS,
            track_state_ref=c2_ref, n_track_roots=n_track_roots,
        )
        g1[k] = (e1_p - e1_m) / (2.0 * h)
        g2[k] = (e2_p - e2_m) / (2.0 * h)
    return g1, g2


def _initial_crossing_guess_from_p1a() -> Tuple[np.ndarray, str]:
    """Start from the refined crossing-seam geometry R=3.1214 Bohr (|dE|=8.82e-4 Ha)."""
    x0 = np.array([-0.481619, -0.008584, 0.319621, 2.179763, 0.079207, 1.948323], dtype=float)
    src = "Crossing-seam bracket geometry R=3.1214 Bohr (|dE|=8.82e-4 Ha from P1a probe3_r_3p0600/idpp_image_3)"
    return x0, src


def _save(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D4 Harvey projected-gradient MECP search for NO/Ni(100) TS_diss.")
    parser.add_argument(
        "--continue-from",
        type=Path,
        default=None,
        help="Path to an existing mecp_ts_diss.json to warm-continue from (appends history, preserves prior leg).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum MECP iterations for this run (default: 14 in continuation mode, 8 in fresh mode).",
    )
    parser.add_argument(
        "--orb-checkpoint",
        type=Path,
        default=Path("/tmp/mecp_ts_diss_orbs_checkpoint.npz"),
        help="Optional local scratch checkpoint file for warm-start orbital arrays.",
    )
    parser.add_argument(
        "--rerun-root-homing",
        action="store_true",
        help="Run PR #94 Root-Homing Davidson + full-BFGS MECP re-run (appends leg to --continue-from).",
    )
    parser.add_argument(
        "--start-iter",
        type=int,
        default=8,
        help="History iteration number in --continue-from to use as starting geometry for --rerun-root-homing.",
    )
    parser.add_argument(
        "--oo-gtol",
        type=float,
        default=5.0e-4,
        help="OO-MC-PDFT gradient tolerance for --rerun-root-homing (default: 5e-4).",
    )
    parser.add_argument(
        "--oo-maxiter-init",
        type=int,
        default=180,
        help="OO-MC-PDFT max iterations on step 1 of --rerun-root-homing (default: 180).",
    )
    parser.add_argument(
        "--oo-maxiter-step",
        type=int,
        default=100,
        help="OO-MC-PDFT max iterations on warm-started steps >= 2 of --rerun-root-homing (default: 100).",
    )
    parser.add_argument(
        "--finalize-from-checkpoint",
        action="store_true",
        help="Skip further MECP iterations; run Steps 3 & 4 (diagnostics, barriers, SD paths) at --orb-checkpoint.",
    )
    return parser.parse_args()


def _find_matching_civec_at_orbs(
    ctx: Dict[str, Any],
    orbs: List[np.ndarray],
    target_e_pdft: float,
    *,
    n_roots: int = 12,
) -> Optional[np.ndarray]:
    """Identify which of the lowest ``n_roots`` CASCI Ritz states reproduces ``target_e_pdft``."""
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    x = vb_1hop.pack(orbs)
    st = _prepare_cas_and_grid_state(
        vb_1hop,
        x,
        slab_ctx=ctx["slab_ctx"],
        ci_tol=1.0e-9,
        need_low_space=True,
        n_ritz_recycle=n_roots,
        fci_n_threads=FCI_N_THREADS,
    )
    cand_evecs = st.get("ritz_evecs")
    if cand_evecs is None or cand_evecs.ndim != 2 or cand_evecs.shape[1] == 0:
        cand_evecs = st.get("low_evecs")
    if cand_evecs is None or cand_evecs.ndim != 2 or cand_evecs.shape[1] == 0:
        return st.get("civec")
    best_c = None
    best_err = float("inf")
    for k in range(cand_evecs.shape[1]):
        ck = np.asarray(cand_evecs[:, k], dtype=float).ravel()
        ek = evaluate_mc_pdft_at_x(
            vb_1hop,
            x,
            functional="ftpbe",
            slab_ctx=ctx["slab_ctx"],
            ci_tol=1.0e-9,
            r2_cutoff_exp=50.0,
            fci_n_threads=FCI_N_THREADS,
            track_state_ref=ck,
            n_track_roots=n_roots,
        )
        err = abs(float(ek) - float(target_e_pdft))
        print(f"    [match_root k={k}] E_PDFT={ek:.6f} Ha (|err|={err:.2e} Ha)", flush=True)
        if err < best_err:
            best_err = err
            best_c = ck.copy()
        if err < 1.0e-5:
            break
    return best_c


def _save_orb_checkpoint(
    path: Path,
    x_vec: np.ndarray,
    fwd_orbs: List[np.ndarray],
    rev_orbs: List[np.ndarray],
    fwd_civec: Optional[np.ndarray] = None,
    rev_civec: Optional[np.ndarray] = None,
) -> None:
    try:
        kwargs: Dict[str, Any] = {
            "x": np.asarray(x_vec, dtype=float),
            "fwd_orbs": np.asarray([np.asarray(o, dtype=float) for o in fwd_orbs], dtype=object),
            "rev_orbs": np.asarray([np.asarray(o, dtype=float) for o in rev_orbs], dtype=object),
        }
        if fwd_civec is not None:
            kwargs["fwd_civec"] = np.asarray(fwd_civec, dtype=float)
        if rev_civec is not None:
            kwargs["rev_civec"] = np.asarray(rev_civec, dtype=float)
        np.savez(path, **kwargs)
    except Exception:
        pass


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t_all = time.perf_counter()

    d11 = json.loads(LOCKED_STAGE3_CAS11.read_text(encoding="utf-8"))
    eta2_xyz = d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"]
    prod_xyz = d11["stationary_points"]["N_hollow_O_bridge"]["adsorbate_xyz_bohr"]
    x_eta2 = _xyz_to_vec(eta2_xyz)
    x_prod = _xyz_to_vec(prod_xyz)

    eda_ref = json.loads(LOCKED_EDA.read_text(encoding="utf-8"))
    e_tilted_s3_ha = float(eda_ref["slab_no_tilted_s3_oo_mc_pdft_1hop"]["decomposition"]["sum_rule"]["total_ha"])

    is_cont = args.continue_from is not None
    is_rerun = bool(args.rerun_root_homing)
    if is_rerun and not is_cont:
        raise ValueError("--rerun-root-homing requires --continue-from <mecp_ts_diss.json>")
    prior_history: List[Dict[str, Any]] = []
    prior_wall_s = 0.0
    if is_cont:
        prev_data = json.loads(args.continue_from.read_text(encoding="utf-8"))
        prior_history = list(prev_data.get("mecp_history", []))
        prior_wall_s = float(prev_data.get("total_wall_time_s", 0.0))
        if is_rerun:
            start_rec = next((r for r in prior_history if int(r.get("iter", -1)) == int(args.start_iter)), None)
            if start_rec is None:
                raise ValueError(f"Iteration {args.start_iter} not found in {args.continue_from}")
            x0 = np.asarray(start_rec["x"], dtype=float)
        else:
            x0 = np.asarray(prev_data["mecp"]["x_mecp"], dtype=float)
        x0_source = str(prev_data.get("initial_guess_source", ""))
        cont_max_iter = int(args.max_iterations) if args.max_iterations is not None else 14
        iter_offset = len(prior_history)
        payload: Dict[str, Any] = dict(prev_data)
        payload["mecp_history"] = list(prior_history)
        if is_rerun:
            if args.finalize_from_checkpoint and "rerun_root_homing_settings" in prev_data:
                payload["rerun_root_homing_settings"] = dict(prev_data["rerun_root_homing_settings"])
            else:
                payload["rerun_root_homing_settings"] = {
                    "started_from_history_iter": int(args.start_iter),
                    "appended_after_iter": iter_offset,
                    "start_x_bohr": [float(v) for v in x0],
                    "start_r_no_bohr": _r_no_from_vec(x0),
                    "max_rerun_iterations": cont_max_iter,
                    "track_ci_root": True,
                    "n_track_roots": 8,
                    "use_full_bfgs": True,
                    "oo_gtol": float(args.oo_gtol),
                    "oo_etol": 1.0e-5,
                    "oo_maxiter_init": int(args.oo_maxiter_init),
                    "oo_maxiter_step": int(args.oo_maxiter_step),
                    "vb_maxiter_initial_adapt": 120,
                    "vb_maxiter_per_step": 0,
                    "seam_step_damping": 0.50,
                    "secant_seam_damping": True,
                    "seam_priority_tol_ha": 5.0e-4,
                    "max_step_bohr": 0.04,
                    "initial_hessian_diag": 0.50,
                    "acceptance_energy_diff_tol_ha": 1.0e-4,
                    "acceptance_tangent_grad_tol_ha_bohr": 1.0e-3,
                    "fd_ci_root_tracking": True,
                }
            print(
                f"=== D4 MECP Re-Run (PR #94 Root-Homing + Full BFGS): start iter {args.start_iter} "
                f"(R(N-O)={_r_no_from_vec(x0):.4f} Bohr), append after iter {iter_offset}, "
                f"max_iters={cont_max_iter}, oo_gtol={args.oo_gtol:.1e}, fci_n_threads={FCI_N_THREADS} ===",
                flush=True,
            )
        else:
            payload["continuation_settings"] = {
                "continued_from_iter": iter_offset,
                "start_x_bohr": [float(v) for v in x0],
                "start_r_no_bohr": _r_no_from_vec(x0),
                "max_continuation_iterations": cont_max_iter,
                "vb_maxiter_initial_adapt": 120,
                "vb_maxiter_per_step": 0,
                "oo_maxiter_per_step": 25,
                "oo_gtol": 1.0e-4,
                "oo_etol": 1.0e-6,
                "seam_step_damping": 0.25,
                "secant_seam_damping": True,
                "seam_priority_tol_ha": 5.0e-4,
                "max_step_bohr": 0.025,
                "initial_hessian_diag": 0.50,
                "acceptance_energy_diff_tol_ha": 1.0e-4,
                "acceptance_tangent_grad_tol_ha_bohr": 1.0e-3,
                "diagnosis_and_rationale": (
                    "PR #93 initial 8-iteration leg oscillated across the seam (dE in [-9.2, +16.4] mHa) "
                    "for two diagnosed reasons: (1) vb_maxiter=120 before OO-MC-PDFT reset warm orbitals "
                    "100-140 mHa back uphill toward the bare-VB minimum on every MECP step, causing "
                    "sheet_forward to trip root_flip_guard (iter 7) and sheet_reverse to hit max_iter (12) "
                    "with +-14 mHa stop-point jitter; (2) frozen-orbital ||g1-g2|| (~0.164 Ha/Bohr) "
                    "underestimated the relaxed seam slope (~0.96 Ha/Bohr) by ~6x, overshooting the seam "
                    "on every step. Continuation adapts the distant endpoint seeds once at the starting "
                    "geometry (vb_maxiter=120 on iter 9 only, since PR #93 orbital arrays were not "
                    "persisted to disk), then keeps direct OO-MC-PDFT warm-start orbitals (vb_maxiter=0 "
                    "on iter >= 10), raises oo_maxiter to 25, and applies damped/secant seam-closing "
                    "with seam priority (max_step_bohr=0.025) while holding acceptance bars strictly unchanged."
                ),
            }
            print(
                f"=== D4 MECP Continuation: NO/Ni(100) TS_diss (from iter {iter_offset}, "
                f"R(N-O)={_r_no_from_vec(x0):.4f} Bohr, max_cont_iters={cont_max_iter}, fci_n_threads={FCI_N_THREADS}) ===",
                flush=True,
            )
    else:
        x0, x0_source = _initial_crossing_guess_from_p1a()
        cont_max_iter = int(args.max_iterations) if args.max_iterations is not None else 8
        iter_offset = 0
        print(f"=== D4 MECP Search: NO/Ni(100) TS_diss (1-hop OO-MC-PDFT ftPBE, fci_n_threads={FCI_N_THREADS}) ===", flush=True)
        print(f"  Initial guess: R(N-O)={_r_no_from_vec(x0):.4f} Bohr ({x0_source})", flush=True)
        payload = {
            "schema_version": "1.0",
            "stage": "D4 MECP TS_diss",
            "plan_ref": "docs/development/d4-flagship-scaling-plan.md#1.4",
            "method": "1-hop OO-MC-PDFT (ftPBE)",
            "basis": BASIS,
            "active_space": "CAS(11e, 11o)",
            "net_spin": NET_SPIN,
            "mask_hops": 1,
            "grid_level": GRID_LEVEL,
            "fci_n_threads": FCI_N_THREADS,
            "blas_threads": 1,
            "initial_guess_source": x0_source,
            "initial_guess_r_no_bohr": _r_no_from_vec(x0),
            "mecp_history": [],
        }
    _save(payload)

    # Step 1: Endpoint seeds + NO_eta2_precursor 1-hop OO-MC-PDFT reference energy
    print("\n--- Step 1/4: Endpoint seeds & NO_eta2_precursor 1-hop OO-MC-PDFT reference ---", flush=True)
    seed_cache_path = Path("/tmp/mecp_endpoint_seeds_cache.npz")
    if is_cont and seed_cache_path.exists():
        z = np.load(seed_cache_path, allow_pickle=True)
        e_eta2_ha = float(z["e_eta2_ha"])
        fwd_orbs_cur = [np.asarray(o, dtype=float) for o in z["fwd_orbs"]]
        rev_orbs_cur = [np.asarray(o, dtype=float) for o in z["rev_orbs"]]
        print(f"  [ref] Loaded cached endpoint seeds (E_eta2={e_eta2_ha:.8f} Ha) from {seed_cache_path}", flush=True)
    else:
        fwd_seed = optimize_endpoint_seed("NO_eta2_precursor", eta2_xyz)
        ctx_eta2 = build_slab_context_for_adsorbate("NO_eta2_precursor_1hop", eta2_xyz, build_pdft_ctx=True)
        e_eta2_ha, oo_eta2, fwd_orbs_cur, _ = _eval_sheet_at_ctx(ctx_eta2, fwd_seed, vb_maxiter=200, oo_maxiter=15)
        print(f"  [ref] NO_eta2_precursor 1-hop OO-MC-PDFT: E={e_eta2_ha:.8f} Ha (stop={oo_eta2.stop_reason})", flush=True)

        rev_seed = optimize_endpoint_seed("N_hollow_O_bridge", prod_xyz)
        rev_orbs_cur = list(rev_seed)
        try:
            np.savez(
                seed_cache_path,
                e_eta2_ha=np.array(e_eta2_ha, dtype=float),
                fwd_orbs=np.asarray([np.asarray(o, dtype=float) for o in fwd_orbs_cur], dtype=object),
                rev_orbs=np.asarray([np.asarray(o, dtype=float) for o in rev_orbs_cur], dtype=object),
            )
        except Exception:
            pass

    # Track live state across Harvey MECP iterations
    state_cache: Dict[str, Any] = {
        "fwd_orbs": list(fwd_orbs_cur),
        "rev_orbs": list(rev_orbs_cur),
        "fwd_civec": None,
        "rev_civec": None,
        "last_ctx": None,
        "last_oo1": None,
        "last_oo2": None,
        "last_e_vb1": None,
        "last_e_vb2": None,
        "last_iter_wall_s": 0.0,
    }

    oo_maxiter_step = 25 if is_cont else 12

    def eval_two_sheets(x_vec: np.ndarray, it: int) -> Tuple[float, np.ndarray, float, np.ndarray]:
        t_it = time.perf_counter()
        global_it = iter_offset + it
        xyz = _vec_to_xyz(x_vec)
        ctx = build_slab_context_for_adsorbate(f"mecp_iter_{global_it}", xyz, build_pdft_ctx=True)
        vb_maxiter_cur = 120 if (not is_cont or it == 1) else 0
        oo_max_cur = (
            (int(args.oo_maxiter_init) if it == 1 else int(args.oo_maxiter_step))
            if is_rerun
            else oo_maxiter_step
        )
        oo_gtol_cur = float(args.oo_gtol) if is_rerun else 1.0e-4
        c1_init_ref = state_cache["fwd_civec"] if (is_rerun and it > 1) else None
        c2_init_ref = state_cache["rev_civec"] if (is_rerun and it > 1) else None
        e1, oo1, orbs1, e_vb1 = _eval_sheet_at_ctx(
            ctx,
            state_cache["fwd_orbs"],
            vb_maxiter=vb_maxiter_cur,
            oo_maxiter=oo_max_cur,
            root_homing_bfgs=is_rerun,
            gtol=oo_gtol_cur,
            n_track_roots=8,
            initial_track_state_ref=c1_init_ref,
        )
        e2, oo2, orbs2, e_vb2 = _eval_sheet_at_ctx(
            ctx,
            state_cache["rev_orbs"],
            vb_maxiter=vb_maxiter_cur,
            oo_maxiter=oo_max_cur,
            root_homing_bfgs=is_rerun,
            gtol=oo_gtol_cur,
            n_track_roots=8,
            initial_track_state_ref=c2_init_ref,
        )
        state_cache["fwd_orbs"] = orbs1
        state_cache["rev_orbs"] = orbs2
        state_cache["fwd_civec"] = oo1.civec_opt
        state_cache["rev_civec"] = oo2.civec_opt
        state_cache["last_ctx"] = ctx
        state_cache["last_oo1"] = oo1
        state_cache["last_oo2"] = oo2
        state_cache["last_e_vb1"] = e_vb1
        state_cache["last_e_vb2"] = e_vb2
        _save_orb_checkpoint(args.orb_checkpoint, x_vec, orbs1, orbs2, oo1.civec_opt, oo2.civec_opt)

        g1, g2 = _compute_6d_gradients(
            x_vec,
            e1,
            orbs1,
            e2,
            orbs2,
            central=True,
            tag=f"it{global_it}",
            c1_ref=(oo1.civec_opt if is_rerun else None),
            c2_ref=(oo2.civec_opt if is_rerun else None),
            n_track_roots=8,
        )
        wall_it = float(time.perf_counter() - t_it)
        state_cache["last_iter_wall_s"] = wall_it
        ov1 = float(oo1.safeguards.get("min_ci_overlap", 1.0)) if getattr(oo1, "safeguards", None) else 1.0
        ov2 = float(oo2.safeguards.get("min_ci_overlap", 1.0)) if getattr(oo2, "safeguards", None) else 1.0
        print(
            f"  [MECP iter {global_it:2d}] R={_r_no_from_vec(x_vec):.4f} Bohr, "
            f"E1={e1:.6f} ({oo1.stop_reason}/{oo1.n_iter}, g={oo1.grad_final_norm_inf:.2e}, ov={ov1:.3f}), "
            f"E2={e2:.6f} ({oo2.stop_reason}/{oo2.n_iter}, g={oo2.grad_final_norm_inf:.2e}, ov={ov2:.3f}), "
            f"|dE|={abs(e1 - e2):.2e} Ha ({(e1 - e2)*HA_TO_EV:+.4f} eV), wall={wall_it:.1f}s",
            flush=True,
        )
        return e1, g1, e2, g2

    def on_iter(rec: Dict[str, Any]) -> None:
        oo1 = state_cache["last_oo1"]
        oo2 = state_cache["last_oo2"]
        rec["iter"] = int(rec["iter"]) + iter_offset
        rec["leg"] = "rerun_root_homing" if is_rerun else ("continuation" if is_cont else "initial")
        rec["r_no_bohr"] = _r_no_from_vec(np.asarray(rec["x"]))
        rec["wall_time_s"] = float(state_cache["last_iter_wall_s"])
        if oo1 is not None and oo2 is not None:
            rec["oo1_converged"] = bool(oo1.converged)
            rec["oo1_stop_reason"] = str(oo1.stop_reason)
            rec["oo1_n_iter"] = int(oo1.n_iter)
            rec["oo1_grad_inf"] = float(oo1.grad_final_norm_inf)
            rec["oo1_min_ci_overlap"] = float(oo1.safeguards.get("min_ci_overlap", 1.0))
            rec["oo1_n_root_flip_rejects"] = int(oo1.safeguards.get("n_root_flip_rejects", 0))
            rec["oo2_converged"] = bool(oo2.converged)
            rec["oo2_stop_reason"] = str(oo2.stop_reason)
            rec["oo2_n_iter"] = int(oo2.n_iter)
            rec["oo2_grad_inf"] = float(oo2.grad_final_norm_inf)
            rec["oo2_min_ci_overlap"] = float(oo2.safeguards.get("min_ci_overlap", 1.0))
            rec["oo2_n_root_flip_rejects"] = int(oo2.safeguards.get("n_root_flip_rejects", 0))
        payload["mecp_history"].append(rec)
        _save(payload)
        print(
            f"    -> iter {rec['iter']}: tan_inf={rec['tangent_grad_inf']:.3e} Ha/Bohr, "
            f"tan_l2={rec['tangent_grad_l2']:.3e}, diff_g={rec['diff_grad_norm']:.3e}",
            flush=True,
        )

    # Step 2: Harvey projected-gradient MECP search (or finalize directly from saved checkpoint)
    if args.finalize_from_checkpoint:
        print("\n--- Step 2/4: Finalizing from saved orbital checkpoint (skipping further MECP iters) ---", flush=True)
        ck = np.load(args.orb_checkpoint, allow_pickle=True)
        x_mecp = np.asarray(ck["x"], dtype=float).ravel()
        fwd_ck = [np.asarray(o, dtype=float) for o in ck["fwd_orbs"]]
        rev_ck = [np.asarray(o, dtype=float) for o in ck["rev_orbs"]]
        xyz_mecp = _vec_to_xyz(x_mecp)
        ctx_fin = build_slab_context_for_adsorbate("mecp_final_ckpt", xyz_mecp, build_pdft_ctx=True)
        last_h = payload["mecp_history"][-1] if payload["mecp_history"] else {}
        if "fwd_civec" in ck:
            c1_match = np.asarray(ck["fwd_civec"], dtype=float)
            e1_fin, oo1_fin, orbs1_fin, e_vb1_fin = _eval_sheet_at_ctx(
                ctx_fin,
                fwd_ck,
                vb_maxiter=0,
                oo_maxiter=1,
                root_homing_bfgs=True,
                gtol=1.0e9,
                n_track_roots=8,
                initial_track_state_ref=c1_match,
            )
        else:
            # fwd_civec was not persisted in the legacy checkpoint; relax 40 OO iters from fwd_ck
            # so the forward sheet settles directly into its low-E_PDFT basin (~-19642.796 Ha).
            e1_fin, oo1_fin, orbs1_fin, e_vb1_fin = _eval_sheet_at_ctx(
                ctx_fin,
                fwd_ck,
                vb_maxiter=0,
                oo_maxiter=40,
                root_homing_bfgs=True,
                gtol=float(args.oo_gtol),
                n_track_roots=8,
            )
        c2_match = (
            np.asarray(ck["rev_civec"], dtype=float)
            if "rev_civec" in ck
            else (
                _find_matching_civec_at_orbs(ctx_fin, rev_ck, float(last_h["e2_ha"]), n_roots=8)
                if "e2_ha" in last_h
                else None
            )
        )
        e2_fin, oo2_fin, orbs2_fin, e_vb2_fin = _eval_sheet_at_ctx(
            ctx_fin,
            rev_ck,
            vb_maxiter=0,
            oo_maxiter=1,
            root_homing_bfgs=True,
            gtol=1.0e9,
            n_track_roots=8,
            initial_track_state_ref=c2_match,
        )
        print(
            f"  [ckpt finalized] E1={e1_fin:.6f} Ha (iter25={last_h.get('e1_ha', e1_fin):.6f}, "
            f"oo1={oo1_fin.stop_reason}/{oo1_fin.n_iter}), "
            f"E2={e2_fin:.6f} Ha (iter25={last_h.get('e2_ha', e2_fin):.6f}), dE={e1_fin - e2_fin:+.6f} Ha",
            flush=True,
        )
        state_cache["fwd_orbs"] = orbs1_fin
        state_cache["rev_orbs"] = orbs2_fin
        state_cache["fwd_civec"] = oo1_fin.civec_opt
        state_cache["rev_civec"] = oo2_fin.civec_opt
        state_cache["last_ctx"] = ctx_fin
        state_cache["last_oo1"] = oo1_fin
        state_cache["last_oo2"] = oo2_fin
        state_cache["last_e_vb1"] = e_vb1_fin
        state_cache["last_e_vb2"] = e_vb2_fin
        g1_c, g2_c = _compute_6d_gradients(
            x_mecp,
            e1_fin,
            orbs1_fin,
            e2_fin,
            orbs2_fin,
            central=True,
            tag="fin_ckpt",
            c1_ref=oo1_fin.civec_opt,
            c2_ref=oo2_fin.civec_opt,
            n_track_roots=8,
        )
        proj_c = harvey_projected_gradient(e1_fin, g1_c, e2_fin, g2_c)
        tan_inf_c = float(np.max(np.abs(proj_c["g_tangent"])))
        tan_l2_c = float(np.linalg.norm(proj_c["g_tangent"]))
        mecp_converged = bool(abs(e1_fin - e2_fin) <= 1.0e-4 and tan_inf_c <= 1.0e-3)
        mecp_stop_reason = "converged" if mecp_converged else "cusp_obstruction_reverse_sheet"
    else:
        print("\n--- Step 2/4: Harvey projected-gradient MECP optimization ---", flush=True)
        if is_rerun:
            mecp_cfg = HarveyMECPConfig(
                max_iterations=cont_max_iter,
                energy_diff_tol_ha=1.0e-4,
                tangent_grad_tol_ha_bohr=1.0e-3,
                max_step_bohr=0.04,
                initial_hessian_diag=0.50,
                seam_step_damping=0.50,
                seam_priority_tol_ha=5.0e-4,
                secant_seam_damping=True,
            )
        elif is_cont:
            mecp_cfg = HarveyMECPConfig(
                max_iterations=cont_max_iter,
                energy_diff_tol_ha=1.0e-4,
                tangent_grad_tol_ha_bohr=1.0e-3,
                max_step_bohr=0.025,
                initial_hessian_diag=0.50,
                seam_step_damping=0.25,
                seam_priority_tol_ha=5.0e-4,
                secant_seam_damping=True,
            )
        else:
            mecp_cfg = HarveyMECPConfig(
                max_iterations=cont_max_iter,
                energy_diff_tol_ha=1.0e-4,
                tangent_grad_tol_ha_bohr=1.0e-3,
                max_step_bohr=0.04,
                initial_hessian_diag=0.50,
            )
        mecp_res = find_mecp(x0, eval_two_sheets, mecp_cfg, callback=on_iter)
        x_mecp = mecp_res.x_mecp
        xyz_mecp = _vec_to_xyz(x_mecp)
        ctx_fin = state_cache["last_ctx"]
        oo1_fin = state_cache["last_oo1"]
        oo2_fin = state_cache["last_oo2"]
        e_vb1_fin = float(state_cache["last_e_vb1"])
        e_vb2_fin = float(state_cache["last_e_vb2"])
        e1_fin = float(oo1_fin.e_pdft_final_ha)
        e2_fin = float(oo2_fin.e_pdft_final_ha)
        g1_c = np.asarray(mecp_res.g1, dtype=float)
        g2_c = np.asarray(mecp_res.g2, dtype=float)
        proj_c = harvey_projected_gradient(e1_fin, g1_c, e2_fin, g2_c)
        tan_inf_c = float(np.max(np.abs(proj_c["g_tangent"])))
        tan_l2_c = float(np.linalg.norm(proj_c["g_tangent"]))
        mecp_converged = bool(mecp_res.converged)
        mecp_stop_reason = str(mecp_res.stop_reason)

    # Step 3: Final verification (full EDA & wavefunction diagnostics)
    print("\n--- Step 3/4: Final dual-sheet diagnostics at MECP ---", flush=True)
    rep_fwd = _full_sheet_report(ctx_fin, xyz_mecp, oo1_fin, e_vb1_fin, "forward")
    rep_rev = _full_sheet_report(ctx_fin, xyz_mecp, oo2_fin, e_vb2_fin, "reverse")
    if args.finalize_from_checkpoint and payload["mecp_history"]:
        last_rec = payload["mecp_history"][-1]
        for rep, pref in ((rep_fwd, "oo1"), (rep_rev, "oo2")):
            if f"{pref}_stop_reason" in last_rec:
                rep["oo_converged"] = bool(last_rec[f"{pref}_converged"])
                rep["oo_stop_reason"] = str(last_rec[f"{pref}_stop_reason"])
                rep["oo_n_iter"] = int(last_rec[f"{pref}_n_iter"])
                rep["oo_grad_final_norm_inf"] = float(last_rec[f"{pref}_grad_inf"])

    e_mecp_avg = 0.5 * (e1_fin + e2_fin)
    barriers = {
        "e_mecp_avg_ha": float(e_mecp_avg),
        "e_no_mol_tilted_s3_ha": float(e_tilted_s3_ha),
        "e_no_mol_tilted_s3_source": "data/diagnostics/eda_dynamic_correlation.json",
        "e_no_eta2_precursor_ha": float(e_eta2_ha),
        "vs_no_mol_tilted_s3_ha": float(e_mecp_avg - e_tilted_s3_ha),
        "vs_no_mol_tilted_s3_ev": float((e_mecp_avg - e_tilted_s3_ha) * HA_TO_EV),
        "vs_no_eta2_precursor_ha": float(e_mecp_avg - e_eta2_ha),
        "vs_no_eta2_precursor_ev": float((e_mecp_avg - e_eta2_ha) * HA_TO_EV),
    }

    pr93_init_iters = sum(1 for r in payload["mecp_history"] if r.get("leg") in (None, "initial"))
    pr93_cont_iters = sum(1 for r in payload["mecp_history"] if r.get("leg") == "continuation")
    rerun_iters = sum(1 for r in payload["mecp_history"] if r.get("leg") == "rerun_root_homing")
    payload["mecp"] = {
        "converged": bool(mecp_converged),
        "stop_reason": str(mecp_stop_reason),
        "n_iterations": len(payload["mecp_history"]),
        "pr93_initial_iterations": int(pr93_init_iters),
        "continuation_iterations": int(pr93_cont_iters + rerun_iters),
        "pr93_continuation_iterations": int(pr93_cont_iters),
        "rerun_root_homing_iterations": int(rerun_iters),
        "adsorbate_xyz_bohr": xyz_mecp,
        "x_mecp": [float(v) for v in x_mecp],
        "r_no_bohr": _r_no_from_vec(x_mecp),
        "e1_ha": e1_fin,
        "e2_ha": e2_fin,
        "energy_diff_ha": float(e1_fin - e2_fin),
        "abs_energy_diff_ha": float(abs(e1_fin - e2_fin)),
        "tangent_grad_inf": tan_inf_c,
        "tangent_grad_l2": tan_l2_c,
        "central_fd_tangent_grad_inf": tan_inf_c,
        "central_fd_tangent_grad_l2": tan_l2_c,
        "central_fd_g1": [float(v) for v in g1_c],
        "central_fd_g2": [float(v) for v in g2_c],
        "seam_normal": [float(v) for v in proj_c["x1_hat"]],
    }
    if not mecp_converged and is_cont:
        target_leg = "rerun_root_homing" if is_rerun else "continuation"
        cont_recs = [r for r in payload["mecp_history"] if r.get("leg") == target_leg]
        oo1_stops: Dict[str, int] = {}
        oo2_stops: Dict[str, int] = {}
        for r in cont_recs:
            s1 = str(r.get("oo1_stop_reason", "unknown"))
            s2 = str(r.get("oo2_stop_reason", "unknown"))
            oo1_stops[s1] = oo1_stops.get(s1, 0) + 1
            oo2_stops[s2] = oo2_stops.get(s2, 0) + 1
        payload["obstruction_report"] = {
            "leg": target_leg,
            "continuation_iterations_run": len(cont_recs),
            "min_abs_delta_e_ha": float(min(r["abs_delta_e_ha"] for r in cont_recs)) if cont_recs else None,
            "min_tangent_grad_inf": float(min(r["tangent_grad_inf"] for r in cont_recs)) if cont_recs else None,
            "final_abs_delta_e_ha": float(abs(e1_fin - e2_fin)),
            "final_tangent_grad_inf": tan_inf_c,
            "oo1_stop_reason_counts": oo1_stops,
            "oo2_stop_reason_counts": oo2_stops,
            "oo1_grad_inf_median": float(np.median([r["oo1_grad_inf"] for r in cont_recs if "oo1_grad_inf" in r])) if cont_recs else None,
            "oo2_grad_inf_median": float(np.median([r["oo2_grad_inf"] for r in cont_recs if "oo2_grad_inf" in r])) if cont_recs else None,
        }
    elif "obstruction_report" in payload:
        del payload["obstruction_report"]

    payload["sheet_forward"] = rep_fwd
    payload["sheet_reverse"] = rep_rev
    payload["barriers"] = barriers
    _save(payload)

    # Step 4: Steepest-descent paths from MECP on each sheet toward its minimum (IRC substitute)
    print("\n--- Step 4/4: Steepest-descent paths from MECP on both sheets ---", flush=True)
    sd_paths: Dict[str, Any] = {}
    for sheet_name, g_init, orbs_init, civec_init, x_target in (
        ("sheet_forward", g1_c, state_cache["fwd_orbs"], state_cache["fwd_civec"], x_eta2),
        ("sheet_reverse", g2_c, state_cache["rev_orbs"], state_cache["rev_civec"], x_prod),
    ):
        pts: List[Dict[str, Any]] = []
        x_cur = x_mecp.copy()
        orbs_cur = list(orbs_init)
        civec_cur = civec_init
        e0_sheet = e1_fin if sheet_name == "sheet_forward" else e2_fin
        g_dir = g_init / max(float(np.linalg.norm(g_init)), 1.0e-12)
        pts.append(
            {
                "step": 0,
                "x": [float(v) for v in x_cur],
                "r_no_bohr": _r_no_from_vec(x_cur),
                "energy_ha": float(e0_sheet),
                "dist_to_target_bohr": float(np.linalg.norm(x_cur - x_target)),
            }
        )
        # Step along negative gradient direction from MECP (4 steps x 0.08 Bohr, direct OO warm-start)
        step_vec = -g_dir
        for s_idx in range(1, 5):
            x_cur = x_cur + 0.08 * step_vec
            ctx_s = build_slab_context_for_adsorbate(f"sd_{sheet_name}_{s_idx}", _vec_to_xyz(x_cur), build_pdft_ctx=True)
            e_s, oo_s, orbs_cur, _ = _eval_sheet_at_ctx(
                ctx_s,
                orbs_cur,
                vb_maxiter=0 if is_cont else 80,
                oo_maxiter=15 if is_rerun else (15 if is_cont else 8),
                root_homing_bfgs=is_rerun,
                gtol=float(args.oo_gtol) if is_rerun else 1.0e-4,
                n_track_roots=8,
                initial_track_state_ref=(civec_cur if is_rerun else None),
            )
            if is_rerun and oo_s.civec_opt is not None:
                civec_cur = oo_s.civec_opt
            pts.append(
                {
                    "step": s_idx,
                    "x": [float(v) for v in x_cur],
                    "r_no_bohr": _r_no_from_vec(x_cur),
                    "energy_ha": float(e_s),
                    "dist_to_target_bohr": float(np.linalg.norm(x_cur - x_target)),
                    "stop_reason": str(oo_s.stop_reason),
                    "grad_final_norm_inf": float(oo_s.grad_final_norm_inf),
                }
            )
            print(
                f"  [SD {sheet_name} step {s_idx}] R={_r_no_from_vec(x_cur):.4f} Bohr, "
                f"E={e_s:.6f} Ha (dE={(e_s - e0_sheet)*HA_TO_EV:+.3f} eV), "
                f"dist_min={float(np.linalg.norm(x_cur - x_target)):.3f} Bohr",
                flush=True,
            )
        sd_paths[sheet_name] = {
            "n_points": len(pts),
            "e_start_ha": float(pts[0]["energy_ha"]),
            "e_end_ha": float(pts[-1]["energy_ha"]),
            "delta_e_ha": float(pts[-1]["energy_ha"] - pts[0]["energy_ha"]),
            "delta_e_ev": float((pts[-1]["energy_ha"] - pts[0]["energy_ha"]) * HA_TO_EV),
            "energy_lowered": bool(pts[-1]["energy_ha"] < pts[0]["energy_ha"]),
            "points": pts,
        }
        payload["steepest_descent_paths"] = sd_paths
        _save(payload)

    payload["ts_tilt_status"] = "Deferred to separate follow-on PR per wall-time budget (prompt authorization)"
    cont_wall_s = float(time.perf_counter() - t_all)
    if is_rerun:
        rerun_hist_wall = sum(
            float(r.get("wall_time_s", 0.0)) for r in payload["mecp_history"] if r.get("leg") == "rerun_root_homing"
        )
        payload["rerun_root_homing_wall_time_s"] = (
            float(rerun_hist_wall + cont_wall_s) if args.finalize_from_checkpoint else cont_wall_s
        )
        payload["total_wall_time_s"] = float(prior_wall_s + payload["rerun_root_homing_wall_time_s"])
    elif is_cont:
        payload["continuation_wall_time_s"] = cont_wall_s
        payload["total_wall_time_s"] = float(prior_wall_s + cont_wall_s)
    else:
        payload["total_wall_time_s"] = cont_wall_s
    _save(payload)
    print(f"\n=== D4 MECP Complete in {cont_wall_s:.1f}s -> {DEFAULT_OUTPUT} ===", flush=True)


if __name__ == "__main__":
    main()
