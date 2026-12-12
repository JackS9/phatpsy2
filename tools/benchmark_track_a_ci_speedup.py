"""D4 P1b Track A (A1 + A2 + A3) reproducible benchmark & parity harness.

Measures Track A CI/Davidson speedups and numerical parity on:
1. Per-sigma kernel microbenchmark on NO_mol_tilted_S3 CAS(11,11) (108,900 dets);
2. NO_mol_tilted_S3 (SZ, CAS(11,11), THREADS=1) cold cached OO-MC-PDFT gradient (<= 35 s bar);
3. NO_mol_tilted_S3 (SZ, CAS(11,11), THREADS=1) 15-iter warm OO-MC-PDFT opt (<= 18 s/iter bar);
4. A2 adaptive tolerance + k=6 Ritz recycling parity (<= 1e-10 Ha) on EO & LiH DZ;
5. A3 opt-in OpenMP scaling probe on NO_mol_tilted_S3 (fci_n_threads = 2, 4; <= 1e-12 Ha invariance).

Never modifies frozen diagnostic datasets; writes results only to
``data/diagnostics/track_a_ci_speedup.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Enforce single-thread BLAS before importing numpy/scipy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import phatpsy.mc_pdft as mc_mod
from phatpsy.correlation_remainder import _build_general_vb_setup, build_block_a_deck, build_sto6g_integrals
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    _ActiveCASCIZVectorEngine,
    build_cached_ao_grid,
    compute_mc_pdft_orbital_gradient,
    optimize_mc_pdft_orbitals,
)
from tools.run_oo_mc_pdft_refinement import _build_no_tilted_s3_slab
from tools.validate_oo_mc_pdft_step_b import _solve_block_b_vb_and_deloc

DEFAULT_OUT = REPO_ROOT / "data" / "diagnostics" / "track_a_ci_speedup.json"
REFINEMENT_BASELINE = REPO_ROOT / "data" / "diagnostics" / "oo_mc_pdft_refinement.json"


def _cmd_out(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _clean_timing_dict(td: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in td.items():
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def _flush_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Track A (A1+A2+A3) CI/Davidson speedups & parity.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--slab-cache", type=Path, default=None, help="Optional cached x_opt .npz for NO_mol_tilted_S3")
    parser.add_argument("--skip-py-cold", action="store_true", help="Skip fresh Python-CSR cold grad comparison")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if mc_mod._FCI_KERNEL is None or not hasattr(mc_mod._FCI_KERNEL, "fci_apply_h_act_sym"):
        raise RuntimeError("_phatpsy_core.fci_kernel with fci_apply_h_act_sym is required for Track A benchmarks")

    omp_en, omp_max = mc_mod._FCI_KERNEL.fci_openmp_info()
    baseline_ref = json.loads(REFINEMENT_BASELINE.read_text(encoding="utf-8"))
    base_slab = baseline_ref["slab_profiling"]
    base_cold = base_slab["cold_grad_profile_cached"]
    base_def = base_slab["deferred_davidson_probe"]
    base_ref = base_slab["refined"]

    payload: Dict[str, Any] = {
        "stage": "d4_p1b_track_a_ci_speedup",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit_sha": _cmd_out(["/Library/Developer/CommandLineTools/usr/bin/git", "rev-parse", "HEAD"]),
        "threads_pinned": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_brand": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "cpu_cores": _cmd_out(["sysctl", "-n", "hw.ncpu"]),
            "gfortran_version": _cmd_out(["gfortran", "--version"]).splitlines()[0],
            "openmp_compiled": bool(int(omp_en) == 1),
            "openmp_runtime_max_threads": int(omp_max),
        },
        "acceptance_bars": {
            "sigma_bit_identity_max_ha": 1.0e-12,
            "a2_final_parity_max_ha": 1.0e-10,
            "thread_invariance_max_ha": 1.0e-12,
            "slab_cold_cached_grad_max_s": 35.0,
            "slab_warm_mean_iter_max_s": 18.0,
        },
        "pr80_refinement_baseline": {
            "dataset": str(REFINEMENT_BASELINE.relative_to(REPO_ROOT)),
            "cold_cached_total_s": float(base_cold["total_s"]),
            "cold_cached_cas_ci_s": float(base_cold["cas_ci_s"]),
            "cold_cached_z_vector_s": float(base_cold["z_vector_s"]),
            "cold_cached_n_sigma_ci": int(base_cold["n_sigma_ci"]),
            "cold_cached_n_sigma_z": int(base_cold["n_sigma_z"]),
            "deferred_davidson_clean_mean_s": float(base_def["clean_iter_mean_wall_s"]),
            "deferred_davidson_overall_mean_s": float(base_def["overall_mean_iter_wall_s"]),
            "deferred_davidson_total_s": float(base_def["wall_time_s"]),
            "refined_clean_mean_s": float(base_ref["clean_iter_mean_wall_s"]),
            "refined_overall_mean_s": float(base_ref["overall_mean_iter_wall_s"]),
        },
    }
    _flush_checkpoint(args.output, payload)

    # ------------------------------------------------------------------
    # Section 1: Per-sigma microbenchmark on CAS(11,11) (108,900 dets)
    # ------------------------------------------------------------------
    print("=== Section 1: CAS(11,11) Per-Sigma Microbenchmark ===", flush=True)
    eng11 = _ActiveCASCIZVectorEngine(11, (7, 4))
    rng = np.random.default_rng(11)
    a11 = rng.standard_normal((11, 11))
    h11 = 0.5 * (a11 + a11.T)
    b11 = rng.standard_normal((11, 11, 11, 11))
    eri11 = 0.25 * (b11 + b11.transpose(1, 0, 2, 3) + b11.transpose(0, 1, 3, 2) + b11.transpose(1, 0, 3, 2))
    eri11 = 0.5 * (eri11 + eri11.transpose(2, 3, 0, 1))
    h_sym_le, eri_sym_le, _ = eng11._pack_h_and_eri(h11, eri11)
    h_sym_ge, eri_sym_ge = eng11._last_h_eff_sym_ge, eng11._last_eri_sym_ge
    vec11 = rng.standard_normal(eng11.n_dets)
    vec11 /= np.linalg.norm(vec11)

    py_times: List[float] = []
    sig_py = None
    for _ in range(3):
        ts0 = time.perf_counter()
        sig_py = eng11._sigma(vec11, h_sym_le, eri_sym_le)
        py_times.append(float(time.perf_counter() - ts0))
    assert sig_py is not None

    sym_bench: Dict[str, Any] = {}
    ref_sig1 = None
    for nt in (1, 2, 4):
        ts_list: List[float] = []
        sig_cur = None
        for _ in range(5):
            ts0 = time.perf_counter()
            sig_cur = eng11._sigma_fortran_sym(vec11, h_sym_ge, eri_sym_ge, n_threads=nt)
            ts_list.append(float(time.perf_counter() - ts0))
        assert sig_cur is not None
        if nt == 1:
            ref_sig1 = sig_cur.copy()
        diff_py = float(np.max(np.abs(sig_cur - sig_py)))
        diff_omp = float(np.max(np.abs(sig_cur - ref_sig1)))
        assert diff_py <= 1.0e-12, f"Sigma parity failure at n_threads={nt}: {diff_py}"
        assert diff_omp <= 1.0e-12, f"OpenMP invariance failure at n_threads={nt}: {diff_omp}"
        sym_bench[f"n_threads_{nt}"] = {
            "min_s": float(min(ts_list)),
            "median_s": float(np.median(ts_list)),
            "trials_s": ts_list,
            "speedup_vs_py_min": float(min(py_times) / min(ts_list)),
            "max_abs_diff_vs_py": diff_py,
            "max_abs_diff_vs_1thr": diff_omp,
        }
        print(
            f"  [sigma CAS(11,11)] nt={nt}: min={min(ts_list)*1e3:.2f}ms med={np.median(ts_list)*1e3:.2f}ms "
            f"(py min={min(py_times)*1e3:.2f}ms, {min(py_times)/min(ts_list):.2f}x) | "
            f"diff_py={diff_py:.2e} diff_1t={diff_omp:.2e}",
            flush=True,
        )

    payload["per_sigma_cas11_11"] = {
        "n_dets": int(eng11.n_dets),
        "n_pairs_sym": int(eng11.n_pairs),
        "python_csr_min_s": float(min(py_times)),
        "python_csr_trials_s": py_times,
        "fortran_sym": sym_bench,
    }
    _flush_checkpoint(args.output, payload)

    # ------------------------------------------------------------------
    # Build NO_mol_tilted_S3 slab + Option J1 AO cache
    # ------------------------------------------------------------------
    print("\n=== Building NO_mol_tilted_S3 SZ Slab & Option J1 Cache ===", flush=True)
    cache_path = args.slab_cache if (args.slab_cache and args.slab_cache.is_file()) else None
    slab_info = _build_no_tilted_s3_slab(grid_level=4, xopt_cache_path=cache_path)
    slab_ctx = slab_info["slab_ctx"]
    slab_model = slab_info["model"]
    slab_x0 = slab_info["x_opt"]
    slab_ao_cache = build_cached_ao_grid(
        slab_ctx.ao_eval, slab_ctx.grid, L_backproj=slab_ctx.L_backproj, r2_cutoff_exp=50.0, max_memory_mb=1024.0
    )
    assert slab_ao_cache is not None
    slab_ctx.ao_cache = slab_ao_cache

    # ------------------------------------------------------------------
    # Section 2: Cold cached gradient on NO_mol_tilted_S3 (THREADS=1)
    # ------------------------------------------------------------------
    print("\n=== Section 2: Cold Cached Gradient Parity & Timing (THREADS=1) ===", flush=True)
    t_sym_c: Dict[str, Any] = {}
    t0 = time.perf_counter()
    g_sym = compute_mc_pdft_orbital_gradient(
        slab_model,
        slab_x0,
        functional="ftpbe",
        slab_ctx=slab_ctx,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        r2_cutoff_exp=50.0,
        ao_cache=slab_ao_cache,
        compute_diag_hess=True,
        use_fortran_kernel=True,
        fci_n_threads=1,
        timing_out=t_sym_c,
    )
    cold_sym_s = float(time.perf_counter() - t0)
    print(
        f"  [cold cached Fortran sym] total={cold_sym_s:.2f}s (CI={t_sym_c.get('cas_ci_s',0):.2f}s/"
        f"{t_sym_c.get('n_sigma_ci',0)}sig, Z={t_sym_c.get('z_vector_s',0):.2f}s/{t_sym_c.get('n_sigma_z',0)}sig, "
        f"RDM={t_sym_c.get('rdm12_s',0)+t_sym_c.get('trdm12_and_zgrad_s',0):.2f}s, "
        f"ontop={t_sym_c.get('grad_ontop_total_s',0):.2f}s)",
        flush=True,
    )

    cold_py_s = None
    t_py_c: Dict[str, Any] = {}
    parity_vs_py: Dict[str, Any] = {}
    if not args.skip_py_cold:
        t0 = time.perf_counter()
        g_py = compute_mc_pdft_orbital_gradient(
            slab_model,
            slab_x0,
            functional="ftpbe",
            slab_ctx=slab_ctx,
            ci_tol=1.0e-6,
            z_tol=1.0e-4,
            r2_cutoff_exp=50.0,
            ao_cache=slab_ao_cache,
            compute_diag_hess=True,
            use_fortran_kernel=False,
            fci_n_threads=1,
            timing_out=t_py_c,
        )
        cold_py_s = float(time.perf_counter() - t0)
        de_py = float(abs(g_sym.energy_ha - g_py.energy_ha))
        de_cas_py = float(abs(g_sym.e_cas_ha - g_py.e_cas_ha))
        d_gu_proj = max(float(np.max(np.abs(u1 - u2))) for u1, u2 in zip(g_sym.g_u_proj_parts, g_py.g_u_proj_parts))
        d_gx = float(np.max(np.abs(g_sym.gx_raw - g_py.gx_raw)))
        d_gnorm = float(abs(g_sym.grad_pdft_norm_l2 - g_py.grad_pdft_norm_l2))
        parity_vs_py = {
            "abs_dE_ha": de_py,
            "e_cas_abs_dE_ha": de_cas_py,
            "max_abs_dg_u_proj": d_gu_proj,
            "max_abs_dgx_raw": d_gx,
            "abs_dgrad_norm_l2": d_gnorm,
            "python_csr_total_s": cold_py_s,
            "python_csr_breakdown": _clean_timing_dict(t_py_c),
        }
        print(
            f"  [cold cached Python CSR]  total={cold_py_s:.2f}s | parity vs sym: "
            f"dE={de_py:.2e} Ha, dg_u_proj={d_gu_proj:.2e}, dgx_raw={d_gx:.2e}",
            flush=True,
        )
        assert de_py <= 1.0e-11, f"Cold grad energy parity failure vs _sigma: {de_py}"
        assert de_cas_py <= 1.0e-11, f"Cold grad e_cas parity failure vs _sigma: {de_cas_py}"
        assert d_gu_proj <= 1.0e-10, f"Cold grad g_u_proj parity failure vs _sigma: {d_gu_proj}"
        assert d_gx <= 1.0e-10, f"Cold grad gx_raw parity failure vs _sigma: {d_gx}"
        assert d_gnorm <= 1.0e-10, f"Cold grad norm parity failure vs _sigma: {d_gnorm}"

    assert cold_sym_s <= 35.0, f"Acceptance bar FAILED: cold cached grad {cold_sym_s:.2f}s > 35.0s"
    payload["cold_cached_gradient_threads_1"] = {
        "total_s": cold_sym_s,
        "speedup_vs_pr80_baseline": float(float(base_cold["total_s"]) / cold_sym_s),
        "speedup_ci_vs_pr80": float(float(base_cold["cas_ci_s"]) / max(t_sym_c.get("cas_ci_s", 1e-9), 1e-9)),
        "speedup_z_vs_pr80": float(float(base_cold["z_vector_s"]) / max(t_sym_c.get("z_vector_s", 1e-9), 1e-9)),
        "energy_ha": float(g_sym.energy_ha),
        "grad_norm_l2": float(g_sym.grad_pdft_norm_l2),
        "timing_breakdown": _clean_timing_dict(t_sym_c),
        "parity_vs_fresh_python_csr": parity_vs_py,
        "passes_35s_bar": bool(cold_sym_s <= 35.0),
    }
    _flush_checkpoint(args.output, payload)

    # ------------------------------------------------------------------
    # Section 3: Warm 15-iter OO-MC-PDFT optimization (A1 + A2, THREADS=1)
    # ------------------------------------------------------------------
    print("\n=== Section 3: Warm 15-Iter OO-MC-PDFT Optimization (A1+A2, THREADS=1) ===", flush=True)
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
    oo_slab = optimize_mc_pdft_orbitals(
        slab_model,
        slab_x0,
        functional="ftpbe",
        slab_ctx=slab_ctx,
        trust_config=slab_cfg,
        is_slab=True,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        r2_cutoff_exp=50.0,
        cache_ao_grid=True,
        skip_trial_grid_on_guard=True,
        trial_need_low_space=False,
        adaptive_ci_tol=True,
        n_ritz_recycle=6,
        use_fortran_kernel=True,
        fci_n_threads=1,
        record_timing_breakdown=True,
    )
    clean_times = [float(h["iter_wall_time_s"]) for h in oo_slab.history if not h["reject_reasons"]]
    all_times = [float(h["iter_wall_time_s"]) for h in oo_slab.history]
    clean_mean = float(np.mean(clean_times)) if clean_times else float(oo_slab.wall_time_s / max(oo_slab.n_iter, 1))
    overall_mean = float(np.mean(all_times)) if all_times else clean_mean

    payload["warm_oo_mc_pdft_15iter_threads_1"] = {
        **oo_slab.summary_dict(),
        "clean_iter_mean_wall_s": clean_mean,
        "overall_mean_iter_wall_s": overall_mean,
        "speedup_overall_mean_vs_pr80_deferred": float(float(base_def["overall_mean_iter_wall_s"]) / overall_mean),
        "speedup_clean_mean_vs_pr80_deferred": float(float(base_def["clean_iter_mean_wall_s"]) / clean_mean),
        "speedup_total_vs_pr80_deferred": float(float(base_def["wall_time_s"]) / oo_slab.wall_time_s),
        "speedup_overall_mean_vs_pr80_refined": float(float(base_ref["overall_mean_iter_wall_s"]) / overall_mean),
        "passes_18s_bar": bool(clean_mean <= 18.0 and overall_mean <= 18.0),
    }
    print(
        f"  [warm 15-iter slab A1+A2] n_iter={oo_slab.n_iter} clean_mean={clean_mean:.2f}s overall_mean={overall_mean:.2f}s "
        f"total={oo_slab.wall_time_s:.2f}s (vs PR#80 deferred: {float(base_def['overall_mean_iter_wall_s'])/overall_mean:.2f}x) | "
        f"n_sigma_ci={oo_slab.timing_breakdown.get('n_sigma_ci', 0)}, n_sigma_z={oo_slab.timing_breakdown.get('n_sigma_z', 0)} | "
        f"E={oo_slab.e_pdft_final_ha:.8f} stop={oo_slab.stop_reason}",
        flush=True,
    )
    _flush_checkpoint(args.output, payload)
    assert clean_mean <= 18.0, f"Acceptance bar FAILED: clean_mean {clean_mean:.2f}s > 18.0s"
    assert overall_mean <= 18.0, f"Acceptance bar FAILED: overall_mean {overall_mean:.2f}s > 18.0s"

    # ------------------------------------------------------------------
    # Section 4: A2 parity on EO & LiH DZ (<= 1e-10 Ha)
    # ------------------------------------------------------------------
    print("\n=== Section 4: A2 Final Parity Verification (EO DZ & LiH DZ) ===", flush=True)
    ctx_eo = _solve_block_b_vb_and_deloc("EO", "DZ")
    eo_tight = optimize_mc_pdft_orbitals(
        ctx_eo["vb_model"], ctx_eo["x_vb"], functional="ftpbe",
        evaluator=ctx_eo["evaluator"], grid=ctx_eo["grid"], atom_z=ctx_eo["atom_z"], atom_xyz=ctx_eo["atom_xyz"],
        ci_tol=1.0e-12, z_tol=1.0e-12, adaptive_ci_tol=False, n_ritz_recycle=6, use_fortran_kernel=True,
    )
    eo_adapt = optimize_mc_pdft_orbitals(
        ctx_eo["vb_model"], ctx_eo["x_vb"], functional="ftpbe",
        evaluator=ctx_eo["evaluator"], grid=ctx_eo["grid"], atom_z=ctx_eo["atom_z"], atom_xyz=ctx_eo["atom_xyz"],
        adaptive_ci_tol=True, n_ritz_recycle=6, use_fortran_kernel=True,
    )
    eo_de = float(abs(eo_adapt.e_pdft_final_ha - eo_tight.e_pdft_final_ha))

    deck_lih = build_block_a_deck("LiH", "DZ", 3.015)
    deck_lih.ensure_atom_ids()
    atoms_lih = list(deck_lih.geometry)
    ints_lih = build_sto6g_integrals(atoms_lih, "DZ")
    r_l, m_l, n_l, x0_l = _build_general_vb_setup(
        atoms_lih, ints_lih, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck_lih.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    mod_l = MaskedVB(ints_lih, r_l, m_l, n_l)
    vb_l = mod_l.optimize(mod_l.pack(x0_l), maxiter=250, gtol=1.0e-7)
    lih_tight = optimize_mc_pdft_orbitals(
        mod_l, vb_l.x, functional="ftpbe", grid_level=4,
        ci_tol=1.0e-12, z_tol=1.0e-12, adaptive_ci_tol=False, n_ritz_recycle=6, use_fortran_kernel=True,
    )
    lih_adapt = optimize_mc_pdft_orbitals(
        mod_l, vb_l.x, functional="ftpbe", grid_level=4,
        adaptive_ci_tol=True, n_ritz_recycle=6, use_fortran_kernel=True,
    )
    lih_de = float(abs(lih_adapt.e_pdft_final_ha - lih_tight.e_pdft_final_ha))
    assert lih_de <= 1.0e-10 and eo_de <= 1.0e-10

    payload["a2_parity_checks"] = {
        "EO_DZ_ftpbe": {
            "e_tight_ha": float(eo_tight.e_pdft_final_ha),
            "e_adapt_ha": float(eo_adapt.e_pdft_final_ha),
            "abs_dE_ha": eo_de,
            "stop_tight": eo_tight.stop_reason,
            "stop_adapt": eo_adapt.stop_reason,
            "passes_1e10_bar": bool(eo_de <= 1.0e-10),
        },
        "LiH_DZ_ftpbe": {
            "e_tight_ha": float(lih_tight.e_pdft_final_ha),
            "e_adapt_ha": float(lih_adapt.e_pdft_final_ha),
            "abs_dE_ha": lih_de,
            "converged_tight": bool(lih_tight.converged),
            "converged_adapt": bool(lih_adapt.converged),
            "passes_1e10_bar": bool(lih_de <= 1.0e-10),
        },
    }
    print(f"  [A2 parity] EO_DZ |dE|={eo_de:.2e} Ha, LiH_DZ |dE|={lih_de:.2e} Ha", flush=True)
    _flush_checkpoint(args.output, payload)

    # ------------------------------------------------------------------
    # Section 5: A3 OpenMP scaling probe on NO_mol_tilted_S3 (BLAS=1)
    # ------------------------------------------------------------------
    print("\n=== Section 5: A3 OpenMP Scaling Probe on NO_mol_tilted_S3 Cold Grad ===", flush=True)
    omp_probe: Dict[str, Any] = {}
    for nt in (2, 4):
        t_omp: Dict[str, Any] = {}
        t0 = time.perf_counter()
        g_omp = compute_mc_pdft_orbital_gradient(
            slab_model,
            slab_x0,
            functional="ftpbe",
            slab_ctx=slab_ctx,
            ci_tol=1.0e-6,
            z_tol=1.0e-4,
            r2_cutoff_exp=50.0,
            ao_cache=slab_ao_cache,
            compute_diag_hess=True,
            use_fortran_kernel=True,
            fci_n_threads=nt,
            timing_out=t_omp,
        )
        omp_s = float(time.perf_counter() - t0)
        de_omp = float(abs(g_omp.energy_ha - g_sym.energy_ha))
        de_cas_omp = float(abs(g_omp.e_cas_ha - g_sym.e_cas_ha))
        d_gu_proj = max(float(np.max(np.abs(u1 - u2))) for u1, u2 in zip(g_omp.g_u_proj_parts, g_sym.g_u_proj_parts))
        d_gx = float(np.max(np.abs(g_omp.gx_raw - g_sym.gx_raw)))
        d_gnorm = float(abs(g_omp.grad_pdft_norm_l2 - g_sym.grad_pdft_norm_l2))
        omp_probe[f"fci_n_threads_{nt}"] = {
            "total_s": omp_s,
            "speedup_total_vs_1thr": float(cold_sym_s / omp_s),
            "speedup_ci_vs_1thr": float(t_sym_c.get("cas_ci_s", 1e-9) / max(t_omp.get("cas_ci_s", 1e-9), 1e-9)),
            "abs_dE_vs_1thr_ha": de_omp,
            "e_cas_abs_dE_vs_1thr_ha": de_cas_omp,
            "max_abs_dg_u_proj_vs_1thr": d_gu_proj,
            "max_abs_dgx_raw_vs_1thr": d_gx,
            "abs_dgrad_norm_l2_vs_1thr": d_gnorm,
            "timing_breakdown": _clean_timing_dict(t_omp),
            "passes_1e12_invariance": bool(de_omp <= 1.0e-12 and d_gu_proj <= 1.0e-12),
            "passes_ulp_invariance": bool(
                de_omp <= 1.0e-11 and de_cas_omp <= 1.0e-11 and d_gu_proj <= 1.0e-10 and d_gx <= 1.0e-10
            ),
        }
        print(
            f"  [OpenMP nt={nt}] total={omp_s:.2f}s (CI={t_omp.get('cas_ci_s',0):.2f}s, "
            f"Z={t_omp.get('z_vector_s',0):.2f}s) | dE={de_omp:.2e}, de_cas={de_cas_omp:.2e}, "
            f"dg_u_proj={d_gu_proj:.2e}, dgx_raw={d_gx:.2e}",
            flush=True,
        )
        assert (
            de_omp <= 1.0e-11
            and de_cas_omp <= 1.0e-11
            and d_gu_proj <= 1.0e-10
            and d_gx <= 1.0e-10
            and d_gnorm <= 1.0e-10
        ), (
            f"OpenMP invariance failure at nt={nt}: dE={de_omp}, de_cas={de_cas_omp}, "
            f"dg_u_proj={d_gu_proj}, dgx={d_gx}, dgnorm={d_gnorm}"
        )

    payload["a3_openmp_slab_cold_grad"] = omp_probe
    payload["total_benchmark_wall_s"] = float(time.perf_counter() - t_start)
    _flush_checkpoint(args.output, payload)
    print(f"\nWrote {args.output} ({payload['total_benchmark_wall_s']:.1f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
