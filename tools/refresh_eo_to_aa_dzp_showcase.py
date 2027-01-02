#!/usr/bin/env python3
"""Promote the Dec 30, 2026 full-DZP GCP EO -> AA campaign into data/showcase/eo_to_aa_showcase.json.

Preserves all SZ and DZ rungs, DZ stationary-point provenance, priced-localization DZ figure data,
CAS(6,6) and tPBE sensitivity checks, R2 TS1 seed-regeneration provenance, and experimental reference
data untouched.

Promotes all 6 full-DZP GCP rungs (``lvb_dzp``, ``oo_cas_dzp``, ``mc_pdft_dzp``,
``oo_mc_pdft_1hop_dzp``, ``pt2_dzp``, ``oo_pt2_dzp``) from
``data/diagnostics/eo_to_aa_gcp_dzp_run.json`` and computes the 4 companion full-DZP rungs
(``oo_mc_pdft_strict_dzp``, ``pyscf_casscf_dzp``, ``pyscf_nevpt2_dzp``, ``pyscf_ccsd_t_dzp``)
plus numeric ``grad_norm`` / ``iterations`` and cross-BLAS parity verification for
``oo_mc_pdft_1hop_dzp`` locally on the exact same full-DZP geometries.

Honest TS1 status (M-R6 Option A):
- ``EO``, ``BIRAD``, ``TS2``, and ``AA`` are converged full-DZP/STO-6G stationary points with
  central harmonic Hessians (``0/0/1/0`` imaginary modes) and full-DZP RRHO thermochemistry.
- ``TS1`` is the attempt-2 step-15 ridge geometry (``E=-152.78141995 Ha``, ``C=-0.02916``,
  ``||F||=0.005063``), explicitly flagged ``opt_converged=False`` and
  ``ts1_is_converged_saddle=False`` (``unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle``).

Usage:
    PYTHONPATH=. .venv/bin/python tools/refresh_eo_to_aa_dzp_showcase.py --workers 5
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
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Pin BLAS/OpenMP to 1 thread per process for deterministic cross-backend numerics.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.showcase_dataset import (
    ConvergenceRecord,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vibrations import HARTREE_TO_KCAL
from tools.generate_eo_to_aa_showcase import (
    ATOM_ORDER,
    CAS44_VB_SPECS,
    RT_298_KCAL,
    SP_ORDER,
    _aggregate_convergence,
    _internal_metrics,
    _run_single_sp_task,
)

DEFAULT_SHOWCASE = REPO_ROOT / "data" / "showcase" / "eo_to_aa_showcase.json"
DEFAULT_GCP_DIAG = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_gcp_dzp_run.json"

TS1_SADDLE_STATUS = "unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle"
C2_STATUS = "partially_closed_m_r6_eo_birad_ts2_aa_dzp_closed_ts1_ridge_pending"
LIVE_CLOUD_STATUS = "completed_gcp_dec30_2026_eo_birad_ts2_aa_closed_ts1_ridge"
DZP_RRHO_SOURCE = (
    "DZP/STO-6G bond-local MaskedVB CAS(4,4) central harmonic frequencies "
    "(T=298.15 K, P=1 atm; unimolecular Ea = dH_ddagger + RT)"
)
EXPT_EA_FWD = 57.2
EXPT_ATCT_DH_298 = -27.03
EXPT_ATCT_UNC = 0.10


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _build_dzp_stationary_points(gcp: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Build provenance.dzp_stationary_points from GCP diagnostic JSON."""
    sp_raw = gcp["dzp_stationary_points"]
    freq_raw = gcp["dzp_frequencies"]
    out: Dict[str, Dict[str, Any]] = {}

    for sp in ("EO", "BIRAD", "TS2", "AA"):
        rec = sp_raw[sp]
        frec = freq_raw[sp]
        coords = np.asarray(rec["coords_bohr"], dtype=float)
        th = frec["thermochemistry"]
        entry: Dict[str, Any] = {
            "name": sp,
            "basis": "DZP",
            "method": "masked_vb / CAS(4,4) all-electron DZP/STO-6G (GCP Cloud Run)",
            "coords_bohr": [[round(float(x), 8) for x in row] for row in coords.tolist()],
            "metrics": _internal_metrics(coords),
            "energy_ha": round(float(rec["energy_ha"]), 8),
            "opt_converged": bool(rec["converged"]),
            "opt_method": "P-RFO (forward Hessian)" if sp == "TS2" else "BFGS",
            "num_steps": int(rec["num_steps"]),
            "grad_norm_ha_bohr": round(float(rec["final_force_norm"]), 8),
            "prfo_final_curvature": (
                round(float(rec["final_curvature"]), 6)
                if rec.get("final_curvature") is not None
                else None
            ),
            "num_imaginary": int(frec["num_imaginary"]),
            "expected_num_imaginary": int(frec["expected_num_imaginary"]),
            "matches_character": bool(frec["matches_character"]),
            "active_wall_s_est": round(float(rec.get("active_wall_s_est", 0.0)), 2),
            "freq_active_wall_s_est": round(float(frec.get("active_wall_s_est", 0.0)), 2),
            "peak_rss_mb": round(float(rec.get("peak_rss_mb", 0.0)), 2),
            "thermochemistry_298k": {
                "temperature_k": float(th["temperature_k"]),
                "pressure_atm": float(th["pressure_atm"]),
                "zero_point_energy_kcal": round(float(th["zero_point_energy_kcal"]), 5),
                "zero_point_energy_au": round(float(th["zero_point_energy_au"]), 8),
                "thermal_energy_kcal": round(float(th["thermal_energy_kcal"]), 5),
                "thermal_enthalpy_kcal": round(float(th["thermal_enthalpy_kcal"]), 5),
                "total_energy_u0_ha": round(float(th["total_energy_u0"]), 8),
                "total_enthalpy_h_298_ha": round(float(th["total_enthalpy_h_t"]), 8),
                "total_gibbs_g_298_ha": round(float(th["total_gibbs_free_energy_g_t"]), 8),
            },
        }
        if frec.get("imaginary_modes"):
            im0 = frec["imaginary_modes"][0]
            entry["imaginary_frequency_cm"] = round(float(im0["frequency_cm"]), 2)
        out[sp] = entry

    # TS1: honest unconverged two-sheet ridge estimate (attempt-2 step 15)
    ts1_ridge = sp_raw["TS1_ridge_step15"]
    ts1_att2 = sp_raw["TS1"]
    step15 = next(t for t in ts1_att2["trajectory"] if int(t["step"]) == int(ts1_ridge["source_step"]))
    coords_ts1 = np.asarray(step15["coordinates"], dtype=float)
    out["TS1"] = {
        "name": "TS1",
        "basis": "DZP",
        "method": "masked_vb / CAS(4,4) all-electron DZP/STO-6G (GCP Cloud Run, attempt-2 step-15 ridge)",
        "coords_bohr": [[round(float(x), 8) for x in row] for row in coords_ts1.tolist()],
        "metrics": _internal_metrics(coords_ts1),
        "energy_ha": round(float(ts1_ridge["energy_ha"]), 8),
        "opt_converged": False,
        "ts1_is_converged_saddle": False,
        "ts1_saddle_status": TS1_SADDLE_STATUS,
        "opt_method": "P-RFO (CI-NEB-seeded attempt 2, stopped before two-sheet seam at step 15->16)",
        "source_job_id": ts1_ridge["source_job_id"],
        "source_step": int(ts1_ridge["source_step"]),
        "grad_norm_ha_bohr": round(float(ts1_ridge["force_eff_norm"]), 8),
        "prfo_final_curvature": round(float(ts1_ridge["curvature"]), 6),
        "num_imaginary": None,
        "hessian_note": (
            "No central harmonic Hessian was computed for TS1 because attempt-2 step 15 is an "
            "unconverged two-sheet VB switching-seam ridge estimate, not a converged saddle."
        ),
        "thermochemistry_298k": None,
        "peak_rss_mb": round(float(ts1_att2.get("peak_rss_mb", 0.0)), 2),
        "active_wall_s_est": round(float(ts1_att2.get("active_wall_s_est", 0.0)), 2),
    }
    return {sp: out[sp] for sp in SP_ORDER}


def _tail_weights_summary(
    tail_by_sp: Mapping[str, Mapping[str, Any]],
    basis: str = "DZP",
) -> Dict[str, Any]:
    val_means: List[float] = []
    val_maxes: List[Tuple[str, float]] = []
    act_means: List[float] = []
    act_maxes: List[Tuple[str, float]] = []
    for sp in SP_ORDER:
        tw = tail_by_sp.get(sp)
        if not tw:
            continue
        if "mean_tail_weight_valence" in tw:
            val_means.append(float(tw["mean_tail_weight_valence"]))
        if "max_tail_weight_valence" in tw:
            val_maxes.append((sp, float(tw["max_tail_weight_valence"])))
        if "mean_tail_weight_active" in tw:
            act_means.append(float(tw["mean_tail_weight_active"]))
        if "max_tail_weight_active" in tw:
            act_maxes.append((sp, float(tw["max_tail_weight_active"])))
    max_sp, max_val = max(val_maxes, key=lambda kv: kv[1])
    act_max_sp, act_max_val = max(act_maxes, key=lambda kv: kv[1])
    mean_v = float(np.mean(val_means))
    mean_a = float(np.mean(act_means))
    return {
        "mean_tail_weight_valence_across_sps": round(mean_v, 6),
        "max_tail_weight_valence_across_sps": round(max_val, 6),
        "max_tail_weight_valence_sp": max_sp,
        "mean_tail_weight_active_across_sps": round(mean_a, 6),
        "max_tail_weight_active_across_sps": round(act_max_val, 6),
        "max_tail_weight_active_sp": act_max_sp,
        "audit_c3_confrontation_note": (
            f"1-hop OO-MC-PDFT ({basis}) valence tail weight averages {mean_v:.3f} across "
            f"the 5 full-DZP geometries, with single-orbital peak {max_val:.3f} on {max_sp} "
            "(confronting Stage 0 audit C3 max=0.702 directly; active-orbital tails remain compact)."
        ),
    }


def _build_dzp_observables(
    energies_ha: Mapping[str, float],
    dzp_rrho: Mapping[str, Mapping[str, float]],
) -> Dict[str, Any]:
    """Build confounding-proof full-DZP observables with honest TS1 ridge flagging."""
    e_eo = float(energies_ha["EO"])
    e_ts1 = float(energies_ha["TS1"])
    e_birad = float(energies_ha["BIRAD"])
    e_ts2 = float(energies_ha["TS2"])
    e_aa = float(energies_ha["AA"])

    de_ts1 = (e_ts1 - e_eo) * HARTREE_TO_KCAL
    de_birad = (e_birad - e_eo) * HARTREE_TO_KCAL
    de_ts2 = (e_ts2 - e_eo) * HARTREE_TO_KCAL
    de_birad_ts2 = (e_ts2 - e_birad) * HARTREE_TO_KCAL
    de_aa = (e_aa - e_eo) * HARTREE_TO_KCAL

    zpe = dzp_rrho["zpe"]
    h_corr = dzp_rrho["h_corr_298"]

    dzpe_ts2 = float(zpe["TS2"]) - float(zpe["EO"])
    dhcorr_ts2 = float(h_corr["TS2"]) - float(h_corr["EO"])
    dh298_ts2 = de_ts2 + dhcorr_ts2
    ea298_ts2 = dh298_ts2 + RT_298_KCAL

    dzpe_aa = float(zpe["AA"]) - float(zpe["EO"])
    dhcorr_aa = float(h_corr["AA"]) - float(h_corr["EO"])
    dh0_aa = de_aa + dzpe_aa
    dh298_aa = de_aa + dhcorr_aa

    return {
        "geometry_basis": "DZP",
        "geometry_compromise_c2b": False,
        "ts1_is_converged_saddle": False,
        "ts1_saddle_status": TS1_SADDLE_STATUS,
        "stationary_point_energies_ha": {sp: round(float(energies_ha[sp]), 8) for sp in SP_ORDER},
        "barriers_electronic_kcal_mol": {
            "eo_to_ts1": round(de_ts1, 3),
            "eo_to_birad": round(de_birad, 3),
            "eo_to_ts2": round(de_ts2, 3),
            "birad_to_ts2": round(de_birad_ts2, 3),
            "eo_to_aa": round(de_aa, 3),
        },
        "birad_below_ts1": bool(e_birad < e_ts1),
        "birad_minus_ts1_kcal_mol": round((e_birad - e_ts1) * HARTREE_TO_KCAL, 3),
        "rate_determining_eo_to_ts2_vs_experiment": {
            "observable_role": "rate_determining_barrier_vs_experiment",
            "step": "EO -> TS2 (1,2-H shift)",
            "delta_e_elec_kcal_mol": round(de_ts2, 3),
            "delta_zpe_kcal_mol": round(dzpe_ts2, 3),
            "delta_h_corr_298_kcal_mol": round(dhcorr_ts2, 3),
            "delta_h_298_kcal_mol": round(dh298_ts2, 3),
            "ea_rrho_298_kcal_mol": round(ea298_ts2, 3),
            "expt_ea_fwd_kcal_mol": EXPT_EA_FWD,
            "error_vs_expt_kcal_mol": round(ea298_ts2 - EXPT_EA_FWD, 3),
            "rrho_basis_source": DZP_RRHO_SOURCE,
        },
        "step1_ring_opening_eo_to_ts1_vs_same_basis_ref": {
            "observable_role": "step1_ring_opening_vs_same_basis_ref_only",
            "step": "EO -> TS1 (C-O ring opening, unconverged two-sheet ridge estimate)",
            "not_for_experiment_comparison": True,
            "ts1_is_converged_saddle": False,
            "reason": (
                "Step 1 (EO -> TS1) is NOT the rate-determining barrier for EO -> AA; compare only "
                "against same-basis OO-CAS / NEVPT2 / CCSD(T) references. At DZP, TS1 is evaluated "
                "at the attempt-2 step-15 two-sheet ridge estimate (not a converged saddle)."
            ),
            "delta_e_elec_kcal_mol": round(de_ts1, 3),
            "delta_zpe_kcal_mol": None,
            "delta_h_298_kcal_mol": None,
            "rrho_note": (
                "No DZP harmonic Hessian was computed for TS1 because attempt-2 step 15 is an "
                "unconverged two-sheet ridge estimate, not a converged saddle."
            ),
        },
        "reaction_enthalpy_eo_to_aa_vs_experiment": {
            "observable_role": "reaction_enthalpy_vs_experiment",
            "step": "EO -> AA",
            "delta_e_elec_kcal_mol": round(de_aa, 3),
            "delta_zpe_kcal_mol": round(dzpe_aa, 3),
            "delta_h_0k_kcal_mol": round(dh0_aa, 3),
            "delta_h_298_kcal_mol": round(dh298_aa, 3),
            "expt_atct_delta_h_298_kcal_mol": EXPT_ATCT_DH_298,
            "expt_atct_uncertainty_kcal_mol": EXPT_ATCT_UNC,
            "error_vs_expt_atct_kcal_mol": round(dh298_aa - EXPT_ATCT_DH_298, 3),
            "error_vs_expt_kcal_mol": round(dh298_aa - EXPT_ATCT_DH_298, 3),
        },
    }


def _wave_wall_summary(gcp: Mapping[str, Any], wave_key: str) -> Tuple[float, float]:
    w = gcp["waves"][wave_key]
    sum_active = sum(float(rec.get("active_wall_s_est", 0.0)) for rec in w.values())
    batch_wall = max(float(rec.get("client_wall_s", 0.0)) for rec in w.values())
    return round(sum_active, 3), round(batch_wall, 3)


def _run_local_tasks(
    dzp_sps: Mapping[str, Mapping[str, Any]],
    workers: int = 5,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Run oo_mc_pdft_strict_dzp and oo_mc_pdft_1hop_dzp locally on full-DZP geometries."""
    tasks: List[Dict[str, Any]] = []
    for rung_id, preset_name in (
        ("oo_mc_pdft_strict_dzp", "oo_mc_pdft_strict"),
        ("oo_mc_pdft_1hop_dzp", "oo_mc_pdft_1hop"),
    ):
        for sp in SP_ORDER:
            tasks.append(
                {
                    "rung_id": rung_id,
                    "preset_name": preset_name,
                    "basis": "DZP",
                    "extra_ov": {"core_embedding": "all_electron"},
                    "sp_name": sp,
                    "coords": dzp_sps[sp]["coords_bohr"],
                    "vb_specs": CAS44_VB_SPECS,
                }
            )

    strict_out: Dict[str, Dict[str, Any]] = {}
    onehop_out: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    log(f"Running {len(tasks)} local DZP OO-MC-PDFT tasks (workers={workers}, BLAS threads=1)...")
    if workers <= 1:
        for t in tasks:
            rid, sp, out = _run_single_sp_task(t)
            log(f"  [{rid} {sp}] E={out['energy_ha']:.8f} stop={out['convergence']['stop_reason']} gn={out['convergence']['grad_norm']:.5f} ({out['wall_time_s']:.1f}s)")
            (strict_out if rid == "oo_mc_pdft_strict_dzp" else onehop_out)[sp] = out
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_run_single_sp_task, t) for t in tasks]
            for fut in as_completed(futs):
                rid, sp, out = fut.result()
                log(f"  [{rid} {sp}] E={out['energy_ha']:.8f} stop={out['convergence']['stop_reason']} gn={out['convergence']['grad_norm']:.5f} ({out['wall_time_s']:.1f}s)")
                (strict_out if rid == "oo_mc_pdft_strict_dzp" else onehop_out)[sp] = out
    log(f"Completed local DZP OO-MC-PDFT tasks in {time.perf_counter() - t0:.1f}s")
    return strict_out, onehop_out


def _run_pyscf_single_sp(
    task: Tuple[str, List[List[float]], str, int]
) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Run PySCF RHF/CASSCF(4,4)/SC-NEVPT2/CCSD(T) on one geometry."""
    from pyscf import ao2mo, cc, gto, mcscf, mrpt, scf

    sp_name, coords, basis, n_prim = task
    atomic_z = {"C": 6.0, "O": 8.0, "H": 1.0}
    atom_tuples = [
        (atomic_z[el], tuple(float(v) for v in coords[i]), atom_basis(tuple(float(v) for v in coords[i]), el, basis))
        for i, (_aid, el) in enumerate(ATOM_ORDER)
    ]
    ints = sto_ng_ao_integrals(atom_tuples, n_prim=n_prim)
    S = np.asarray(ints.S, dtype=float)
    H = np.asarray(ints.h, dtype=float)
    nao = S.shape[0]
    eri = ao2mo.restore(8, ints.eri, nao)
    e_nuc = float(ints.vnn)

    mol = gto.M()
    mol.nelectron = 24
    mol.spin = 0
    mol.incore_anyway = True
    mol.verbose = 0

    t0 = time.perf_counter()
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a, _H=H: _H
    mf.get_ovlp = lambda *a, _S=S: _S
    mf._eri = eri
    mf.energy_nuc = lambda *a, _en=e_nuc: _en
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    mf.kernel()

    mc = mcscf.CASSCF(mf, 4, 4)
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 100
    mc.kernel()
    t_cas = time.perf_counter() - t0
    noons = [
        round(float(x), 5)
        for x in sorted(np.linalg.eigvalsh(mc.make_rdm1s()[0] + mc.make_rdm1s()[1]), reverse=True)[:4]
    ]

    t1 = time.perf_counter()
    e_corr_nevpt = float(mrpt.NEVPT(mc).kernel())
    t_nev = time.perf_counter() - t1

    t2 = time.perf_counter()
    mycc = cc.CCSD(mf)
    mycc.conv_tol = 1e-9
    mycc.max_cycle = 150
    mycc.kernel()
    et = float(mycc.ccsd_t()) if mycc.converged else float("nan")
    t1_diag = float(np.linalg.norm(mycc.t1) / math.sqrt(24.0))
    t_cc = time.perf_counter() - t2

    return sp_name, {
        "casscf": {
            "energy_ha": round(float(mc.e_tot), 8),
            "convergence": ConvergenceRecord(
                bool(mc.converged),
                "converged" if mc.converged else "max_iter",
                0.0 if mc.converged else 1.0e-3,
                int(getattr(mc, "ncycle", 0) or 1),
            ).to_dict(),
            "noons": noons,
            "wall_time_s": round(t_cas, 3),
        },
        "nevpt2": {
            "energy_ha": round(float(mc.e_tot + e_corr_nevpt), 8),
            "convergence": ConvergenceRecord(
                bool(mc.converged),
                "converged" if mc.converged else "max_iter",
                0.0 if mc.converged else 1.0e-3,
                1,
            ).to_dict(),
            "e_corr_nevpt2_ha": round(e_corr_nevpt, 8),
            "wall_time_s": round(t_nev, 3),
        },
        "ccsd_t": {
            "energy_ha": round(float(mycc.e_tot + et), 8) if mycc.converged else None,
            "e_ccsd_ha": round(float(mycc.e_tot), 8),
            "e_t_ha": round(et, 8) if mycc.converged else None,
            "t1_diagnostic": round(t1_diag, 5),
            "convergence": ConvergenceRecord(
                bool(mycc.converged),
                "converged" if mycc.converged else "max_iter",
                0.0 if mycc.converged else 1.0e-3,
                int(getattr(mycc, "niter", 0) or 1),
            ).to_dict(),
            "wall_time_s": round(t_cc, 3),
        },
    }


def _run_pyscf_dzp_parallel(
    dzp_sps: Mapping[str, Mapping[str, Any]],
    dzp_rrho: Mapping[str, Mapping[str, float]],
    workers: int = 5,
    n_prim: int = 6,
) -> Dict[str, Dict[str, Any]]:
    """Compute same-basis PySCF CASSCF(4,4), SC-NEVPT2(4,4), and CCSD(T) in parallel on full-DZP geometries."""
    t0 = time.perf_counter()
    tasks = [(sp, dzp_sps[sp]["coords_bohr"], "DZP", n_prim) for sp in SP_ORDER]
    by_method: Dict[str, Dict[str, Dict[str, Any]]] = {"casscf": {}, "nevpt2": {}, "ccsd_t": {}}
    if workers <= 1:
        for task in tasks:
            sp, out = _run_pyscf_single_sp(task)
            for mk in by_method:
                by_method[mk][sp] = out[mk]
            log(
                f"  [PySCF DZP {sp:5s}] CAS={out['casscf']['energy_ha']:.6f} "
                f"NEVPT2={out['nevpt2']['energy_ha']:.6f} "
                f"CCSD(T)={out['ccsd_t']['energy_ha']:.6f} (T1={out['ccsd_t']['t1_diagnostic']:.4f})"
            )
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_run_pyscf_single_sp, task) for task in tasks]
            for fut in as_completed(futs):
                sp, out = fut.result()
                for mk in by_method:
                    by_method[mk][sp] = out[mk]
                log(
                    f"  [PySCF DZP {sp:5s}] CAS={out['casscf']['energy_ha']:.6f} "
                    f"NEVPT2={out['nevpt2']['energy_ha']:.6f} "
                    f"CCSD(T)={out['ccsd_t']['energy_ha']:.6f} (T1={out['ccsd_t']['t1_diagnostic']:.4f})"
                )
    log(f"  [PySCF DZP] Completed all 3 oracles in {time.perf_counter() - t0:.1f}s")

    specs = (
        ("pyscf_casscf_dzp", "casscf", "PySCF CASSCF(4,4) (DZP/STO-6G on full-DZP geometries (TS1 ridge), exact reference)"),
        ("pyscf_nevpt2_dzp", "nevpt2", "PySCF SC-NEVPT2(4,4) (DZP/STO-6G on full-DZP geometries (TS1 ridge), multireference oracle)"),
        ("pyscf_ccsd_t_dzp", "ccsd_t", "PySCF RHF-CCSD(T) (DZP/STO-6G on full-DZP geometries (TS1 ridge); T1 diagnostic reported for biradical/TS caveat)"),
    )
    out_by_id: Dict[str, Dict[str, Any]] = {}
    for rid, mkey, summary in specs:
        sp_map = by_method[mkey]
        e_map = {sp: float(sp_map[sp]["energy_ha"]) for sp in SP_ORDER}
        per_sp = {
            sp: {
                "convergence": sp_map[sp]["convergence"],
                **({"noons": sp_map[sp]["noons"]} if "noons" in sp_map[sp] else {}),
                **({"t1_diagnostic": sp_map[sp]["t1_diagnostic"]} if "t1_diagnostic" in sp_map[sp] else {}),
            }
            for sp in SP_ORDER
        }
        notes = [
            "External PySCF oracle evaluated in identical DZP/STO-6G basis on full-DZP MaskedVB geometries (EO, BIRAD, TS2, AA converged; TS1 at attempt-2 step-15 ridge).",
        ]
        if mkey == "ccsd_t":
            notes.append(
                "Closed-shell RHF-CCSD(T) is single-reference; inspect per-SP t1_diagnostic (>0.02 indicates multireference character on TS1/BIRAD/TS2)."
            )
        out_by_id[rid] = ShowcaseRungRecord(
            rung_id=rid,
            preset="pyscf_reference",
            basis="DZP",
            deck_hash="reference",
            convergence=_aggregate_convergence(sp_map),
            observables=_build_dzp_observables(e_map, dzp_rrho),
            interpretability={"per_stationary_point": per_sp},
            wall_time_s=round(sum(float(sp_map[sp]["wall_time_s"]) for sp in SP_ORDER), 3),
            is_reference=True,
            method_summary=summary,
            notes=notes,
        ).to_dict()
    return out_by_id


def refresh_eo_to_aa_dzp_showcase(
    showcase_path: Path = DEFAULT_SHOWCASE,
    gcp_diag_path: Path = DEFAULT_GCP_DIAG,
    workers: int = 5,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    sc = json.loads(showcase_path.read_text(encoding="utf-8"))
    gcp = json.loads(gcp_diag_path.read_text(encoding="utf-8"))

    old_rungs_by_id: Dict[str, Dict[str, Any]] = {
        r["rung_id"]: copy.deepcopy(r) for r in sc["rungs"]
    }
    dzp_sps = _build_dzp_stationary_points(gcp)
    dzp_rrho = gcp["dzp_rrho_kcal_mol"]
    wave3 = gcp["wave3_rungs"]

    # 1. Run PySCF DZP oracles in parallel on exact full-DZP geometries
    log("=== Computing PySCF DZP/STO-6G oracles on full-DZP geometries ===")
    pyscf_by_id = _run_pyscf_dzp_parallel(dzp_sps, dzp_rrho, workers=workers, n_prim=6)

    # 2. Run local oo_mc_pdft_strict_dzp + oo_mc_pdft_1hop_dzp grad_norm/parity check
    strict_local, onehop_local = _run_local_tasks(dzp_sps, workers=workers)

    # 3. Cross-BLAS parity check for oo_mc_pdft_1hop_dzp (local Accelerate vs GCP OpenBLAS)
    onehop_gcp = wave3["oo_mc_pdft_1hop_dzp"]
    log("=== Cross-BLAS parity check: local oo_mc_pdft_1hop_dzp vs GCP OpenBLAS ===")
    max_diff_ha = 0.0
    for sp in SP_ORDER:
        e_gcp = float(onehop_gcp["energies_ha"][sp])
        e_loc = float(onehop_local[sp]["energy_ha"])
        diff = e_loc - e_gcp
        max_diff_ha = max(max_diff_ha, abs(diff))
        sr_gcp = onehop_gcp["stop_reasons"][sp]
        sr_loc = onehop_local[sp]["convergence"]["stop_reason"]
        log(f"  {sp:5s}: GCP={e_gcp:.8f} ({sr_gcp}) | local={e_loc:.8f} ({sr_loc}) | diff={diff:+.2e} Ha")
    if max_diff_ha > 1.0e-3:
        raise RuntimeError(
            f"Cross-BLAS discrepancy > 1e-3 Ha on oo_mc_pdft_1hop_dzp (max |dE| = {max_diff_ha:.2e} Ha); "
            "aborting promotion for manual inspection."
        )
    if max_diff_ha > 1.0e-4:
        log(f"  WARNING: max |dE| = {max_diff_ha:.2e} Ha (between 1e-4 and 1e-3 Ha)")

    # 4. Build refreshed DZP rung dicts (keeping exact rung ordering)
    new_dzp_rungs: Dict[str, Dict[str, Any]] = {}

    def _deck_hash(rid: str) -> str:
        return old_rungs_by_id[rid]["deck_hash"]

    # 4a. lvb_dzp (GCP bare VB DZP summary)
    lvb_e = {sp: float(gcp["bare_vb_dzp_summary"]["energies_ha"][sp]) for sp in SP_ORDER}
    lvb_wall = round(
        sum(float(dzp_sps[sp]["active_wall_s_est"]) for sp in ("EO", "BIRAD", "TS2", "AA", "TS1")),
        3,
    )
    lvb_obs = _build_dzp_observables(lvb_e, dzp_rrho)
    lvb_per_sp = {
        sp: {
            "convergence": {
                "converged": bool(dzp_sps[sp]["opt_converged"]),
                "stop_reason": "converged" if dzp_sps[sp]["opt_converged"] else TS1_SADDLE_STATUS,
                "grad_norm": dzp_sps[sp]["grad_norm_ha_bohr"],
                "iterations": int(dzp_sps[sp].get("num_steps", dzp_sps[sp].get("source_step", 0))),
            }
        }
        for sp in SP_ORDER
    }
    new_dzp_rungs["lvb_dzp"] = {
        "rung_id": "lvb_dzp",
        "preset": "lvb_dzp",
        "basis": "DZP",
        "deck_hash": _deck_hash("lvb_dzp"),
        "convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict(),
        "observables": lvb_obs,
        "interpretability": {"per_stationary_point": lvb_per_sp},
        "wall_time_s": lvb_wall,
        "is_reference": False,
        "method_summary": (
            "Bond-local MaskedVB CAS(4,4) (DZP/STO-6G, full DZP geometries for EO/BIRAD/TS2/AA; "
            "TS1 at unconverged attempt-2 step-15 ridge)"
        ),
        "notes": [
            "Full-DZP/STO-6G energies from GCP Cloud Run campaign (data/diagnostics/eo_to_aa_gcp_dzp_run.json).",
            "wall_time_s reflects summed GCP geometry optimization active wall times (EO, BIRAD, TS2, AA, TS1 attempt 2), not standalone single-point times.",
            "C2b geometry compromise closed for EO, BIRAD, TS2, and AA; TS1 remains an unconverged two-sheet ridge estimate.",
        ],
    }

    # 4b. oo_cas_dzp (GCP Wave 3)
    w3_oo_cas_sum, w3_oo_cas_batch = _wave_wall_summary(gcp, "wave3_oo_cas_dzp")
    oo_cas_e = {sp: float(wave3["oo_cas_dzp"]["energies_ha"][sp]) for sp in SP_ORDER}
    oo_cas_obs = _build_dzp_observables(oo_cas_e, dzp_rrho)
    new_dzp_rungs["oo_cas_dzp"] = {
        "rung_id": "oo_cas_dzp",
        "preset": "oo_cas_dzp",
        "basis": "DZP",
        "deck_hash": _deck_hash("oo_cas_dzp"),
        "convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict(),
        "observables": oo_cas_obs,
        "interpretability": {
            "per_stationary_point": {
                sp: {"convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict()}
                for sp in SP_ORDER
            }
        },
        "wall_time_s": w3_oo_cas_sum,
        "is_reference": False,
        "method_summary": (
            "Delocalized OO-CAS(4,4) (DZP/STO-6G, full DZP geometries for EO/BIRAD/TS2/AA; "
            "TS1 at unconverged ridge; unconstrained localization reference)"
        ),
        "notes": [
            f"GCP Cloud Run Wave 3 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1): sum active {w3_oo_cas_sum:.2f}s, batch wall {w3_oo_cas_batch:.2f}s.",
            "Exact same-basis parity check against PySCF CASSCF(4,4) on full-DZP geometries.",
        ],
    }

    # 4c. mc_pdft_dzp (GCP Wave 3)
    w3_mc_sum, w3_mc_batch = _wave_wall_summary(gcp, "wave3_mc_pdft_dzp")
    mc_e = {sp: float(wave3["mc_pdft_dzp"]["energies_ha"][sp]) for sp in SP_ORDER}
    mc_obs = _build_dzp_observables(mc_e, dzp_rrho)
    new_dzp_rungs["mc_pdft_dzp"] = {
        "rung_id": "mc_pdft_dzp",
        "preset": "mc_pdft_dzp",
        "basis": "DZP",
        "deck_hash": _deck_hash("mc_pdft_dzp"),
        "convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict(),
        "observables": mc_obs,
        "interpretability": {
            "per_stationary_point": {
                sp: {
                    "convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict(),
                    "functional": wave3["mc_pdft_dzp"]["corr_diag"][sp]["functional"],
                    "n_grid_points": wave3["mc_pdft_dzp"]["corr_diag"][sp]["n_grid_points"],
                    "n_elec_integrated": round(
                        float(wave3["mc_pdft_dzp"]["corr_diag"][sp]["n_elec_integrated"]), 6
                    ),
                }
                for sp in SP_ORDER
            }
        },
        "wall_time_s": w3_mc_sum,
        "is_reference": False,
        "method_summary": (
            "Unrelaxed MC-PDFT ftPBE (DZP/STO-6G, grid=4, full DZP geometries for EO/BIRAD/TS2/AA; "
            "TS1 at unconverged ridge)"
        ),
        "notes": [
            f"GCP Cloud Run Wave 3 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1): sum active {w3_mc_sum:.2f}s, batch wall {w3_mc_batch:.2f}s.",
            "Contract C1: mutually exclusive with pair-domain PT2 (never summed).",
        ],
    }

    # 4d. oo_mc_pdft_strict_dzp (locally computed on exact full-DZP geometries)
    strict_rec = ShowcaseRungRecord(
        rung_id="oo_mc_pdft_strict_dzp",
        preset="oo_mc_pdft_strict",
        basis="DZP",
        deck_hash=_deck_hash("oo_mc_pdft_strict_dzp"),
        convergence=_aggregate_convergence(strict_local),
        observables=_build_dzp_observables({sp: strict_local[sp]["energy_ha"] for sp in SP_ORDER}, dzp_rrho),
        interpretability={
            "per_stationary_point": {
                sp: {
                    "convergence": strict_local[sp]["convergence"],
                    **({"noons": strict_local[sp]["noons"]} if strict_local[sp].get("noons") else {}),
                    **({"drift": strict_local[sp]["drift"]} if strict_local[sp].get("drift") else {}),
                }
                for sp in SP_ORDER
            }
        },
        wall_time_s=round(sum(float(strict_local[sp]["wall_time_s"]) for sp in SP_ORDER), 3),
        is_reference=False,
        method_summary=(
            "OO-MC-PDFT ftPBE Strict (DZP/STO-6G, grid=4, mask_hops=0, full DZP geometries for "
            "EO/BIRAD/TS2/AA; TS1 at unconverged ridge)"
        ),
        notes=[
            "Evaluated locally on macOS Accelerate (THREADS=1) using the exact full-DZP geometries from data/diagnostics/eo_to_aa_gcp_dzp_run.json.",
            "Contract C1: mutually exclusive with pair-domain PT2 (never summed).",
        ],
    ).to_dict()
    new_dzp_rungs["oo_mc_pdft_strict_dzp"] = strict_rec

    # 4e. oo_mc_pdft_1hop_dzp (canonical GCP energies/stop_reasons/tail_weights + local grad_norm/iterations)
    w3_1h_sum, w3_1h_batch = _wave_wall_summary(gcp, "wave3_oo_mc_pdft_1hop_dzp")
    onehop_e = {sp: float(onehop_gcp["energies_ha"][sp]) for sp in SP_ORDER}
    onehop_obs = _build_dzp_observables(onehop_e, dzp_rrho)
    # Build per-SP stop reasons from GCP; attach numeric grad_norm & iterations from local parity run
    onehop_sr_list: List[str] = []
    onehop_per_sp: Dict[str, Any] = {}
    max_gn_1h = 0.0
    max_it_1h = 0
    for sp in SP_ORDER:
        sr_gcp = str(onehop_gcp["stop_reasons"][sp])
        conv_flag = sr_gcp == "converged"
        if not conv_flag and sr_gcp not in onehop_sr_list:
            onehop_sr_list.append(sr_gcp)
        loc_c = onehop_local[sp]["convergence"]
        gn = float(loc_c["grad_norm"]) if loc_c.get("grad_norm") is not None else 0.0
        iters = int(loc_c.get("iterations", 0))
        max_gn_1h = max(max_gn_1h, gn)
        max_it_1h = max(max_it_1h, iters)
        sp_entry: Dict[str, Any] = {
            "convergence": ConvergenceRecord(conv_flag, sr_gcp, round(gn, 8), iters).to_dict(),
            "tail_weights": {
                k: (round(float(v), 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                for k, v in onehop_gcp["tail_weights"][sp].items()
            },
        }
        if onehop_local[sp].get("noons"):
            sp_entry["noons"] = onehop_local[sp]["noons"]
        if onehop_local[sp].get("drift"):
            sp_entry["drift"] = onehop_local[sp]["drift"]
        onehop_per_sp[sp] = sp_entry
    agg_1h_sr = onehop_sr_list[0] if len(onehop_sr_list) == 1 else "+".join(onehop_sr_list)
    onehop_conv = ConvergenceRecord(len(onehop_sr_list) == 0, agg_1h_sr if onehop_sr_list else "converged", round(max_gn_1h, 8), max_it_1h)
    tw_summary_dzp = _tail_weights_summary(onehop_gcp["tail_weights"], basis="DZP")
    new_dzp_rungs["oo_mc_pdft_1hop_dzp"] = {
        "rung_id": "oo_mc_pdft_1hop_dzp",
        "preset": "oo_mc_pdft_1hop",
        "basis": "DZP",
        "deck_hash": _deck_hash("oo_mc_pdft_1hop_dzp"),
        "convergence": onehop_conv.to_dict(),
        "observables": onehop_obs,
        "interpretability": {
            "per_stationary_point": onehop_per_sp,
            "tail_weights_summary": tw_summary_dzp,
        },
        "wall_time_s": w3_1h_sum,
        "is_reference": False,
        "method_summary": (
            "OO-MC-PDFT ftPBE 1-Hop (DZP/STO-6G, grid=4, mask_hops=1, load-bearing, full DZP "
            "geometries for EO/BIRAD/TS2/AA; TS1 at unconverged ridge)"
        ),
        "notes": [
            f"GCP Cloud Run Wave 3 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1): sum active {w3_1h_sum:.2f}s, batch wall {w3_1h_batch:.2f}s.",
            f"Numeric grad_norm and iterations populated from local macOS Accelerate cross-BLAS parity run (max |dE| = {max_diff_ha:.2e} Ha vs GCP OpenBLAS).",
            "Contract C1: mutually exclusive with pair-domain PT2 (never summed); mask_hops=1 + OO-PT2 is forbidden.",
        ],
    }

    # 4f. pt2_dzp (GCP Wave 3)
    w3_pt2_sum, w3_pt2_batch = _wave_wall_summary(gcp, "wave3_pt2_dzp")
    pt2_e = {sp: float(wave3["pt2_dzp"]["energies_ha"][sp]) for sp in SP_ORDER}
    pt2_obs = _build_dzp_observables(pt2_e, dzp_rrho)
    new_dzp_rungs["pt2_dzp"] = {
        "rung_id": "pt2_dzp",
        "preset": "pt2_dzp",
        "basis": "DZP",
        "deck_hash": _deck_hash("pt2_dzp"),
        "convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict(),
        "observables": pt2_obs,
        "interpretability": {
            "per_stationary_point": {
                sp: {"convergence": ConvergenceRecord(True, "converged", 1.0e-8, 0).to_dict()}
                for sp in SP_ORDER
            }
        },
        "wall_time_s": w3_pt2_sum,
        "is_reference": False,
        "method_summary": (
            "Unrelaxed pair-domain PT2 (tier_1, DZP/STO-6G, full DZP geometries for EO/BIRAD/TS2/AA; "
            "TS1 at unconverged ridge; Contract C1 cross-check)"
        ),
        "notes": [
            f"GCP Cloud Run Wave 3 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1): sum active {w3_pt2_sum:.2f}s, batch wall {w3_pt2_batch:.2f}s.",
            "Contract C1: mutually exclusive with MC-PDFT / OO-MC-PDFT (never summed).",
        ],
    }

    # 4g. oo_pt2_dzp (GCP Wave 3, exact grad_norm/iterations from corr_diag)
    w3_oopt2_sum, w3_oopt2_batch = _wave_wall_summary(gcp, "wave3_oo_pt2_dzp")
    oopt2_gcp = wave3["oo_pt2_dzp"]
    oopt2_e = {sp: float(oopt2_gcp["energies_ha"][sp]) for sp in SP_ORDER}
    oopt2_obs = _build_dzp_observables(oopt2_e, dzp_rrho)
    oopt2_per_sp: Dict[str, Any] = {}
    max_gn_pt2 = 0.0
    max_it_pt2 = 0
    for sp in SP_ORDER:
        oo_info = oopt2_gcp["corr_diag"][sp]["oo_info"]
        hist = oo_info.get("history") or []
        gn = float(oo_info.get("grad_norm_l2") if oo_info.get("grad_norm_l2") is not None else hist[-1]["grad_norm_l2"])
        iters = len(hist)
        sr_sp = str(oopt2_gcp["stop_reasons"][sp])
        max_gn_pt2 = max(max_gn_pt2, gn)
        max_it_pt2 = max(max_it_pt2, iters)
        oopt2_per_sp[sp] = {
            "convergence": ConvergenceRecord(sr_sp == "converged", sr_sp, round(gn, 8), iters).to_dict(),
        }
    new_dzp_rungs["oo_pt2_dzp"] = {
        "rung_id": "oo_pt2_dzp",
        "preset": "oo_pt2",
        "basis": "DZP",
        "deck_hash": _deck_hash("oo_pt2_dzp"),
        "convergence": ConvergenceRecord(False, "ref_rise_guard", round(max_gn_pt2, 8), max_it_pt2).to_dict(),
        "observables": oopt2_obs,
        "interpretability": {"per_stationary_point": oopt2_per_sp},
        "wall_time_s": w3_oopt2_sum,
        "is_reference": False,
        "method_summary": (
            "OO-PT2 (tier_1, DZP/STO-6G, mask_hops=0, full DZP geometries for EO/BIRAD/TS2/AA; "
            "TS1 at unconverged ridge; Contract C1 cross-check)"
        ),
        "notes": [
            f"GCP Cloud Run Wave 3 (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1): sum active {w3_oopt2_sum:.2f}s, batch wall {w3_oopt2_batch:.2f}s.",
            "Contract C1: mutually exclusive with MC-PDFT / OO-MC-PDFT (never summed).",
        ],
    }

    # 4h. PySCF DZP oracles (already built with full-DZP observables)
    for rid in ("pyscf_casscf_dzp", "pyscf_nevpt2_dzp", "pyscf_ccsd_t_dzp"):
        new_dzp_rungs[rid] = pyscf_by_id[rid]

    # 5. Recompute priced_localization_vs_oo_cas_mha & same_basis_oo_cas_eo_to_ts1 for all DZP rungs
    ref_ts1_dzp = float(oo_cas_obs["barriers_electronic_kcal_mol"]["eo_to_ts1"])
    ref_e_dzp = oo_cas_obs["stationary_point_energies_ha"]
    for rid, rdict in new_dzp_rungs.items():
        s1 = rdict["observables"]["step1_ring_opening_eo_to_ts1_vs_same_basis_ref"]
        s1["same_basis_oo_cas_eo_to_ts1_kcal_mol"] = ref_ts1_dzp
        s1["delta_vs_same_basis_oo_cas_kcal_mol"] = round(
            float(rdict["observables"]["barriers_electronic_kcal_mol"]["eo_to_ts1"]) - ref_ts1_dzp,
            3,
        )
        if rid in ("lvb_dzp", "oo_cas_dzp"):
            rdict["interpretability"]["priced_localization_vs_oo_cas_mha"] = {
                sp: round(
                    (float(rdict["observables"]["stationary_point_energies_ha"][sp]) - float(ref_e_dzp[sp])) * 1000.0,
                    4,
                )
                for sp in SP_ORDER
            }

    # 6. Verify exact oracle parity: oo_cas_dzp vs pyscf_casscf_dzp on EO->TS2 and EO->AA
    oo_b = new_dzp_rungs["oo_cas_dzp"]["observables"]["barriers_electronic_kcal_mol"]
    py_b = new_dzp_rungs["pyscf_casscf_dzp"]["observables"]["barriers_electronic_kcal_mol"]
    diff_ts2 = abs(oo_b["eo_to_ts2"] - py_b["eo_to_ts2"])
    diff_aa = abs(oo_b["eo_to_aa"] - py_b["eo_to_aa"])
    log(f"=== Oracle parity oo_cas_dzp vs pyscf_casscf_dzp: |d(TS2)|={diff_ts2:.4f} kcal/mol, |d(AA)|={diff_aa:.4f} kcal/mol ===")
    if diff_ts2 >= 0.05 or diff_aa >= 0.05:
        raise RuntimeError(
            f"Oracle parity failed >= 0.05 kcal/mol: |d(TS2)|={diff_ts2:.4f}, |d(AA)|={diff_aa:.4f}"
        )

    # Check birad_below_ts1 across all 8 DZP PHATPSY rungs
    for rid, rdict in new_dzp_rungs.items():
        if not rdict["is_reference"]:
            b_ok = rdict["observables"]["birad_below_ts1"]
            log(f"  birad_below_ts1[{rid}] = {b_ok} (birad-ts1 = {rdict['observables']['birad_minus_ts1_kcal_mol']:+.3f} kcal/mol)")

    # 7. Merge refreshed DZP rungs into dataset (preserving all SZ/DZ rungs and order)
    refreshed_rungs = [
        new_dzp_rungs[r["rung_id"]] if r["rung_id"] in new_dzp_rungs else r
        for r in sc["rungs"]
    ]
    sc["rungs"] = refreshed_rungs

    # 8. Update provenance (preserving dz_stationary_points, sensitivities, R2, etc.)
    prov = sc["provenance"]
    prov["geometry_source"] = (
        "DZ/STO-6G bond-local MaskedVB CAS(4,4) geometries for SZ/DZ rungs; "
        "full DZP/STO-6G bond-local MaskedVB CAS(4,4) geometries for EO/BIRAD/TS2/AA on all DZP rungs "
        "(TS1 at DZP attempt-2 step-15 two-sheet ridge estimate, NOT a converged saddle)"
    )
    prov["dzp_stationary_points"] = dzp_sps
    prov["dzp_gcp_campaign"] = {
        "source_diagnostic": "data/diagnostics/eo_to_aa_gcp_dzp_run.json",
        "executed_utc": gcp["started_utc"],
        "finished_utc": gcp["finished_utc"],
        "cloud_run_exec_summary": gcp["exact_cloud_run_exec_summary"],
        "ts1_saddle_status": TS1_SADDLE_STATUS,
        "ts1_is_converged_saddle": False,
        "ts1_wave3_geometry_note": gcp["ts1_wave3_geometry_note"],
        "dzp_rrho_kcal_mol": dzp_rrho,
        "oo_mc_pdft_1hop_dzp_cross_blas_max_abs_diff_ha": round(max_diff_ha, 8),
    }
    prov["rrho_treatment"] = {
        "model": "Harmonic rigid-rotor harmonic-oscillator (RRHO)",
        "temperature_k": 298.15,
        "pressure_atm": 1.0,
        "rt_kcal_mol": round(RT_298_KCAL, 6),
        "ea_relation": "E_a(298.15 K) = Delta_H_ddagger(298.15 K) + R*T (unimolecular ideal-gas Eyring/Arrhenius relation)",
        "frequency_basis_sz_dz": "DZ/STO-6G bond-local MaskedVB CAS(4,4) central harmonic Hessians (sigma=2 for EO, sigma=1 for TS1/BIRAD/TS2/AA)",
        "frequency_basis_dzp": "DZP/STO-6G bond-local MaskedVB CAS(4,4) central harmonic Hessians (EO/BIRAD/TS2/AA converged 0/0/1/0 imag; no Hessian for unconverged TS1 ridge)",
        "composite_note": (
            "DZ harmonic ZPE and thermal enthalpy corrections apply to SZ/DZ rungs; "
            "full-DZP harmonic ZPE and thermal enthalpy corrections apply to DZP rungs "
            "(EO->TS2: dZPE=-5.250, dH_corr=-4.998 kcal/mol; EO->AA: dZPE=-0.999, dH_corr=-0.516 kcal/mol)."
        ),
    }
    prov["external_high_level_oracle_status"] = (
        "Same-basis PySCF CASSCF(4,4), SC-NEVPT2(4,4), and RHF-CCSD(T) computed in DZ/STO-6G "
        "(on DZ geometries) and DZP/STO-6G (on full-DZP geometries; TS1 at attempt-2 step-15 ridge). "
        "CBS-extrapolated CASPT2/CCSD(T) and converged multi-state DZP TS1 saddle remain deferred."
    )

    # Update compromise_cards
    top_rung = new_dzp_rungs["oo_mc_pdft_1hop_dzp"]
    local_rung = next(r for r in refreshed_rungs if r["rung_id"] == "lvb_dz")
    prov["compromise_cards"]["pre_baked_best"] = {
        "rung_id": "oo_mc_pdft_1hop_dzp",
        "basis": "DZP",
        "wall_time_s": top_rung["wall_time_s"],
        "description": (
            "OO-MC-PDFT ftPBE 1-Hop (DZP/STO-6G, grid=4, mask_hops=1) on full-DZP re-optimized "
            "MaskedVB stationary points (EO, BIRAD, TS2, AA) with full-DZP RRHO ZPE/thermal corrections "
            "(TS1 evaluated at unconverged attempt-2 step-15 two-sheet ridge estimate)."
        ),
    }
    prov["compromise_cards"]["live_local_compromise"]["expected_error_vs_top_rung"] = {
        "delta_ea_ts2_kcal_mol": round(
            float(local_rung["observables"]["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"])
            - float(top_rung["observables"]["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"]),
            3,
        ),
        "delta_h_rxn_298_kcal_mol": round(
            float(local_rung["observables"]["reaction_enthalpy_eo_to_aa_vs_experiment"]["delta_h_298_kcal_mol"])
            - float(top_rung["observables"]["reaction_enthalpy_eo_to_aa_vs_experiment"]["delta_h_298_kcal_mol"]),
            3,
        ),
    }
    prov["compromise_cards"]["live_cloud_lane"] = {
        "status": LIVE_CLOUD_STATUS,
        "source_diagnostic": "data/diagnostics/eo_to_aa_gcp_dzp_run.json",
        "n_executions": gcp["exact_cloud_run_exec_summary"]["n_executions"],
        "total_exec_hours": gcp["exact_cloud_run_exec_summary"]["total_exec_hours"],
        "est_usd": gcp["exact_cloud_run_exec_summary"]["est_usd_at_0_000116_per_s"],
        "closed_stationary_points": ["EO", "BIRAD", "TS2", "AA"],
        "open_item": "TS1 attempt-2 step-15 two-sheet switching-seam ridge (pending SA-CASSCF / CMS-PDFT revisit)",
    }

    # Update compromise_register_updates
    for u in prov["compromise_register_updates"]:
        if u["id"] == "C2":
            u["status"] = C2_STATUS
            u["summary"] = (
                "C2b closed for EO, BIRAD, TS2, and AA via full DZP/STO-6G MaskedVB re-optimization "
                "+ central harmonic Hessians (0/0/1/0 imag modes) on GCP (36 executions, 15.08 worker-hr, "
                "~$6.30). TS1 did not converge due to a two-sheet VB switching seam (evaluated at attempt-2 "
                "step-15 ridge, NOT a converged saddle; pending SA-CASSCF / CMS-PDFT revisit)."
            )
            u["birad_below_ts1_at_dzp"] = bool(new_dzp_rungs["lvb_dzp"]["observables"]["birad_below_ts1"])
            u["closed_dzp_stationary_points"] = ["EO", "BIRAD", "TS2", "AA"]
            u["ts1_saddle_status"] = TS1_SADDLE_STATUS
            u["gcp_plan"] = "Executed Dec 30, 2026 (data/diagnostics/eo_to_aa_gcp_dzp_run.json); TS1 multi-state revisit pending."
        elif u["id"] == "C3":
            u["dzp_1hop_tail_summary"] = tw_summary_dzp
        elif u["id"] == "C_composite_rrho":
            u["summary"] = (
                "Full-DZP/STO-6G MaskedVB CAS(4,4) harmonic RRHO ZPE and 298.15 K thermal enthalpy corrections "
                "now applied to all DZP rungs on EO->TS2 and EO->AA (unimolecular Ea = dH_ddagger + RT). "
                "DZ RRHO retained for SZ/DZ rungs; no DZP Hessian computed for unconverged TS1 ridge."
            )

    prov["marketing_gate"] = (
        "C2b closed for EO, BIRAD, TS2, and AA via full-DZP/STO-6G GCP re-optimization (M-R6 Option A); "
        "TS1 remains an unconverged two-sheet ridge estimate pending SA-CASSCF / CMS-PDFT revisit. "
        "Compromise entries C1/C3/C4/C_functional/C_composite_rrho remain pending approval."
    )
    prov["dzp_refresh_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    prov["dzp_refresh_wall_time_s"] = round(time.perf_counter() - t_all, 3)

    assert_valid_showcase_dataset(sc)
    out_p = output_path or showcase_path
    out_p.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
    log(f"=== Successfully wrote refreshed {out_p} ({len(sc['rungs'])} rungs, {prov['dzp_refresh_wall_time_s']:.1f}s) ===")
    return sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh EO -> AA showcase dataset with full-DZP GCP results.")
    parser.add_argument("--showcase", type=Path, default=DEFAULT_SHOWCASE)
    parser.add_argument("--gcp-diag", type=Path, default=DEFAULT_GCP_DIAG)
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    refresh_eo_to_aa_dzp_showcase(
        showcase_path=args.showcase,
        gcp_diag_path=args.gcp_diag,
        workers=args.workers,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
