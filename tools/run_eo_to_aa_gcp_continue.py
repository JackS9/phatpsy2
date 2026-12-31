#!/usr/bin/env python3
"""Continuation driver for EO -> AA DZP/STO-6G (C2b close-out) on live GCP phatpsy-worker.

Reads the Wave 1 checkpoint at `data/diagnostics/eo_to_aa_gcp_dzp_run.json`,
preserves the 4 converged Wave 1 geometries (EO, AA, BIRAD, TS2) plus the
honest failed first TS1 attempt (job 530811dcfe3349c1, $2.322, 404 grads), and
executes:
  - Batch A (5 concurrent): Wave 2 central Hessians (EO, AA, BIRAD, TS2) +
    5-image DZP CI-NEB (EO -> BIRAD) for TS1 (`w1b_neb_TS1`).
  - Batch B (1 job): TS1 forward Baker/Bofill P-RFO seeded from NEB peak
    (`max_cycles=20, force_tol=2e-4, step_size=0.005, trust_radius=0.04,
      hessian_recalc=6, hessian_method='forward'`).
  - Batch C (1 job): Wave 2 central Hessian for converged TS1.
  - Wave 3 (5 concurrent x 5 rungs = 25 jobs, strictly Contract C1 — never summed):
    oo_cas_dzp, mc_pdft_dzp, oo_mc_pdft_1hop_dzp, pt2_dzp, oo_pt2_dzp.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.run_eo_to_aa_gcp import (
    API_URL_DEFAULT,
    DEFAULT_OUTPUT,
    DELOC_CAS44_VB_SPECS,
    EXPT_ATCT_DH_298_KCAL,
    EXPT_ATCT_UNCERT_KCAL,
    EXPT_EA_TS2_KCAL,
    HARTREE_TO_KCAL,
    PROJECT_ID_DEFAULT,
    RT_298_KCAL,
    SECRET_NAME_DEFAULT,
    SHOWCASE_PATH,
    SP_ORDER,
    _build_dzp_deck,
    _deck_coords,
    _extract_energy,
    _fetch_api_key,
    _http_json,
    _log,
    _save_progress,
    _submit_and_wait_batch,
    _summarize_job_meta,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Continue EO->AA DZP/STO-6G GCP run from Wave 1 checkpoint.")
    parser.add_argument("--api-url", default=API_URL_DEFAULT)
    parser.add_argument("--project", default=PROJECT_ID_DEFAULT)
    parser.add_argument("--secret", default=SECRET_NAME_DEFAULT)
    parser.add_argument("--state", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-s", type=float, default=20.0)
    parser.add_argument("--cost-guard-usd", type=float, default=15.0)
    args = parser.parse_args()

    out: Dict[str, Any] = json.loads(args.state.read_text(encoding="utf-8"))
    showcase = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
    c2b_rungs = {r["rung_id"]: r["observables"] for r in showcase["rungs"]}

    # Preserve failed Wave 1 TS1 attempt 1 honestly before overwriting dzp_stationary_points['TS1']
    if "wave1_opt_ts1_attempt1" not in out.get("waves", {}):
        ts1_w1_meta = (out.get("waves", {}).get("wave1_opt") or {}).get("w1_opt_TS1")
        ts1_w1_sp = out.get("dzp_stationary_points", {}).get("TS1")
        if ts1_w1_meta:
            out.setdefault("waves", {})["wave1_opt_ts1_attempt1"] = {
                "meta": ts1_w1_meta,
                "stationary_point": ts1_w1_sp,
                "diagnosis": (
                    "DZ->DZP polarization contracted C1-O1 by 0.11-0.24 Bohr, so seeding DZP TS1 "
                    "P-RFO at the DZ TS1 geometry (C1-O1=4.7435 Bohr) started 0.135 Bohr past DZP "
                    "BIRAD (4.6088 Bohr) and flipped curvature from -0.40201 to +0.00527 at step 3."
                ),
            }
    out.pop("stopped_reason", None)
    _save_progress(args.state, out)

    api_key = _fetch_api_key(args.project, args.secret)
    health = _http_json("GET", f"{args.api_url}/api/v1/health", api_key)
    _log(
        f"Connected to {args.api_url} (/api/v1/health={health.get('status')}); "
        f"resumed spend=${out['total_cost_usd_est']:.4f} across {out['total_jobs']} jobs"
    )

    dzp_coords: Dict[str, List[List[float]]] = {
        sp: out["dzp_stationary_points"][sp]["coords_bohr"]
        for sp in ("EO", "AA", "BIRAD", "TS2")
    }
    expected_nimag = {"EO": 0, "TS1": 1, "BIRAD": 0, "TS2": 1, "AA": 0}

    # ------------------------------------------------------------------
    # Batch A (5 concurrent): Wave 2 central Hessians (EO, AA, BIRAD, TS2) + DZP CI-NEB for TS1
    # ------------------------------------------------------------------
    _log("=== Batch A: Wave 2 central Hessians (EO, AA, BIRAD, TS2) + DZP CI-NEB (TS1) ===")
    eo_dk = _build_dzp_deck(dzp_coords["EO"], "EO->AA DZP EO (NEB initial)")
    birad_dk = _build_dzp_deck(dzp_coords["BIRAD"], "EO->AA DZP BIRAD (NEB final)")
    batch_a_specs: List[Tuple[str, str, Dict[str, Any]]] = []
    for sp in ("EO", "AA", "BIRAD", "TS2"):
        dk = _build_dzp_deck(dzp_coords[sp], f"EO->AA DZP freq {sp}")
        batch_a_specs.append((
            f"w2_freq_{sp}",
            "/api/v1/freq",
            {
                "deck": dk.to_yaml(),
                "input_format": "yaml",
                "method": "central",
                "step": 0.005,
                "temp": 298.15,
                "pressure": 1.0,
                "symmetry_number": 2 if sp == "EO" else 1,
            },
        ))
    batch_a_specs.append((
        "w1b_neb_TS1",
        "/api/v1/neb",
        {
            "initial": eo_dk.to_yaml(),
            "final": birad_dk.to_yaml(),
            "input_format": "yaml",
            "images": 5,
            "spring": 0.10,
            "max_iter": 12,
            "force_tol": 0.008,
            "climb": True,
            "warm_restart": True,
        },
    ))

    batch_a = _submit_and_wait_batch(args.api_url, api_key, batch_a_specs, poll_s=args.poll_s)
    out["waves"]["batch_a_freq4_neb_ts1"] = {k: _summarize_job_meta(v) for k, v in batch_a.items()}
    batch_a_ok = True
    for sp in ("EO", "AA", "BIRAD", "TS2"):
        entry = batch_a[f"w2_freq_{sp}"]
        out["total_jobs"] += 1
        out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + entry.get("cost_usd_est", 0.0), 5)
        out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + entry.get("client_wall_s", 0.0), 2)
        if entry["status"] != "done":
            _log(f"ERROR: w2_freq_{sp} failed: {entry.get('error')}")
            batch_a_ok = False
            continue
        res = entry["result"]
        n_imag = int(res.get("num_imaginary", -1))
        modes = res.get("modes") or []
        vib_modes = [m for m in modes if not m.get("is_tr_mode", False)]
        out["dzp_frequencies"][sp] = {
            "num_imaginary": n_imag,
            "expected_num_imaginary": expected_nimag[sp],
            "matches_character": n_imag == expected_nimag[sp],
            "frequencies_cm": [m.get("frequency_cm") for m in vib_modes],
            "imaginary_modes": [m for m in vib_modes if m.get("is_imaginary", False)],
            "thermochemistry": res.get("thermochemistry"),
            "client_wall_s": entry["client_wall_s"],
            "active_wall_s_est": entry["active_wall_s_est"],
            "queue_cold_start_s": entry.get("queue_cold_start_s"),
            "peak_rss_mb": entry.get("peak_rss_mb"),
            "cost_usd_est": entry["cost_usd_est"],
        }
        _log(f"  freq {sp:5s}: n_imag={n_imag} (expected {expected_nimag[sp]}) min_f={min(m.get('frequency_cm', 0) for m in vib_modes):.1f} cm^-1")
        if n_imag != expected_nimag[sp]:
            batch_a_ok = False

    neb_entry = batch_a["w1b_neb_TS1"]
    out["total_jobs"] += 1
    out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + neb_entry.get("cost_usd_est", 0.0), 5)
    out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + neb_entry.get("client_wall_s", 0.0), 2)
    if neb_entry["status"] != "done":
        _log(f"ERROR: w1b_neb_TS1 failed: {neb_entry.get('error')}")
        out["stopped_reason"] = "batch_a_neb_failed"
        _save_progress(args.state, out)
        return 2
    neb_res = neb_entry["result"]
    ts_deck_dict = neb_res.get("transition_state_deck")
    if not ts_deck_dict:
        out["stopped_reason"] = "batch_a_neb_missing_ts_deck"
        _save_progress(args.state, out)
        return 2
    neb_ts_coords = _deck_coords(ts_deck_dict)
    out["waves"]["batch_a_neb_ts1_summary"] = {
        "converged": neb_res.get("converged"),
        "num_iterations": neb_res.get("num_iterations"),
        "transition_state_index": neb_res.get("transition_state_index"),
        "barrier_forward_kcal": neb_res.get("barrier_forward_kcal"),
        "energies_ha": neb_res.get("energies"),
        "coords_bohr": neb_ts_coords,
        "client_wall_s": neb_entry["client_wall_s"],
        "cost_usd_est": neb_entry["cost_usd_est"],
    }
    _save_progress(args.state, out)
    if not batch_a_ok:
        out["stopped_reason"] = "batch_a_freq_character_mismatch"
        _save_progress(args.state, out)
        return 3

    if out["total_cost_usd_est"] > args.cost_guard_usd:
        out["stopped_reason"] = "cost_guard_exceeded_before_batch_b"
        _save_progress(args.state, out)
        return 4

    # ------------------------------------------------------------------
    # Batch B (1 job): TS1 forward Baker/Bofill P-RFO seeded from DZP NEB peak
    # ------------------------------------------------------------------
    _log("=== Batch B: TS1 forward P-RFO seeded from DZP CI-NEB peak ===")
    ts1_seed_dk = _build_dzp_deck(neb_ts_coords, "EO->AA DZP TS1 forward P-RFO")
    batch_b = _submit_and_wait_batch(
        args.api_url,
        api_key,
        [(
            "w1b_prfo_TS1",
            "/api/v1/dimer",
            {
                "deck": ts1_seed_dk.to_yaml(),
                "input_format": "yaml",
                "method": "prfo",
                "max_cycles": 20,
                "force_tol": 2.0e-4,
                "step_size": 0.005,
                "trust_radius": 0.04,
                "hessian_recalc": 6,
                "hessian_method": "forward",
            },
        )],
        poll_s=args.poll_s,
    )
    out["waves"]["batch_b_prfo_ts1"] = {k: _summarize_job_meta(v) for k, v in batch_b.items()}
    prfo_entry = batch_b["w1b_prfo_TS1"]
    out["total_jobs"] += 1
    out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + prfo_entry.get("cost_usd_est", 0.0), 5)
    out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + prfo_entry.get("client_wall_s", 0.0), 2)
    if prfo_entry["status"] != "done":
        _log(f"ERROR: w1b_prfo_TS1 failed: {prfo_entry.get('error')}")
        out["stopped_reason"] = "batch_b_prfo_ts1_failed"
        _save_progress(args.state, out)
        return 2
    prfo_res = prfo_entry["result"]
    ts1_coords = _deck_coords(prfo_res["saddle_deck"])
    ts1_conv = bool(prfo_res.get("converged", False))
    ts1_e = float(prfo_res.get("saddle_energy", 0.0))
    ts1_c = prfo_res.get("final_curvature")
    out["dzp_stationary_points"]["TS1"] = {
        "converged": ts1_conv,
        "energy_ha": ts1_e,
        "coords_bohr": ts1_coords,
        "num_steps": prfo_res.get("num_cycles"),
        "num_gradient_evals": prfo_res.get("num_gradient_evals"),
        "final_force_norm": prfo_res.get("final_force_norm"),
        "final_curvature": ts1_c,
        "client_wall_s": prfo_entry["client_wall_s"],
        "active_wall_s_est": prfo_entry["active_wall_s_est"],
        "queue_cold_start_s": prfo_entry.get("queue_cold_start_s"),
        "peak_rss_mb": prfo_entry.get("peak_rss_mb"),
        "cost_usd_est": prfo_entry["cost_usd_est"],
        "trajectory": prfo_res.get("trajectory"),
        "attempt": 2,
    }
    dzp_coords["TS1"] = ts1_coords
    _save_progress(args.state, out)
    _log(f"  TS1 P-RFO attempt 2: conv={ts1_conv} E={ts1_e:.8f} Ha C={ts1_c} ||F||={prfo_res.get('final_force_norm')} cycles={prfo_res.get('num_cycles')} grads={prfo_res.get('num_gradient_evals')}")
    if not ts1_conv or (ts1_c is not None and float(ts1_c) >= 0.0):
        out["stopped_reason"] = "batch_b_prfo_ts1_not_converged_or_positive_curvature"
        _save_progress(args.state, out)
        return 2

    if out["total_cost_usd_est"] > args.cost_guard_usd:
        out["stopped_reason"] = "cost_guard_exceeded_before_batch_c"
        _save_progress(args.state, out)
        return 4

    # ------------------------------------------------------------------
    # Batch C (1 job): Wave 2 central Hessian for converged TS1
    # ------------------------------------------------------------------
    _log("=== Batch C: Wave 2 central Hessian for converged TS1 ===")
    ts1_freq_dk = _build_dzp_deck(ts1_coords, "EO->AA DZP freq TS1")
    batch_c = _submit_and_wait_batch(
        args.api_url,
        api_key,
        [(
            "w2_freq_TS1",
            "/api/v1/freq",
            {
                "deck": ts1_freq_dk.to_yaml(),
                "input_format": "yaml",
                "method": "central",
                "step": 0.005,
                "temp": 298.15,
                "pressure": 1.0,
                "symmetry_number": 1,
            },
        )],
        poll_s=args.poll_s,
    )
    out["waves"]["batch_c_freq_ts1"] = {k: _summarize_job_meta(v) for k, v in batch_c.items()}
    f_ts1 = batch_c["w2_freq_TS1"]
    out["total_jobs"] += 1
    out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + f_ts1.get("cost_usd_est", 0.0), 5)
    out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + f_ts1.get("client_wall_s", 0.0), 2)
    if f_ts1["status"] != "done":
        out["stopped_reason"] = "batch_c_freq_ts1_failed"
        _save_progress(args.state, out)
        return 2
    res_f = f_ts1["result"]
    n_imag_ts1 = int(res_f.get("num_imaginary", -1))
    modes_ts1 = [m for m in (res_f.get("modes") or []) if not m.get("is_tr_mode", False)]
    out["dzp_frequencies"]["TS1"] = {
        "num_imaginary": n_imag_ts1,
        "expected_num_imaginary": 1,
        "matches_character": n_imag_ts1 == 1,
        "frequencies_cm": [m.get("frequency_cm") for m in modes_ts1],
        "imaginary_modes": [m for m in modes_ts1 if m.get("is_imaginary", False)],
        "thermochemistry": res_f.get("thermochemistry"),
        "client_wall_s": f_ts1["client_wall_s"],
        "active_wall_s_est": f_ts1["active_wall_s_est"],
        "queue_cold_start_s": f_ts1.get("queue_cold_start_s"),
        "peak_rss_mb": f_ts1.get("peak_rss_mb"),
        "cost_usd_est": f_ts1["cost_usd_est"],
    }
    _save_progress(args.state, out)
    if n_imag_ts1 != 1:
        _log(f"WARNING: w2_freq_TS1 returned n_imag={n_imag_ts1} != 1!")
        out["stopped_reason"] = "batch_c_ts1_hessian_mismatch"
        _save_progress(args.state, out)
        return 3

    # Bare-VB DZP summary
    e_vb = {sp: float(out["dzp_stationary_points"][sp]["energy_ha"]) for sp in SP_ORDER}
    out["bare_vb_dzp_summary"] = {
        "energies_ha": e_vb,
        "barriers_electronic_kcal_mol": {
            "eo_to_ts1": round((e_vb["TS1"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "eo_to_birad": round((e_vb["BIRAD"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "eo_to_ts2": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "birad_to_ts2": round((e_vb["TS2"] - e_vb["BIRAD"]) * HARTREE_TO_KCAL, 3),
            "eo_to_aa": round((e_vb["AA"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
        },
        "birad_below_ts1": bool(e_vb["BIRAD"] < e_vb["TS1"]),
    }

    # ------------------------------------------------------------------
    # Wave 3: 5 concurrent x 5 rungs = 25 C1-separated DZP single points
    # ------------------------------------------------------------------
    rung_defs: List[Tuple[str, Dict[str, Any]]] = [
        ("oo_cas_dzp", {"vb_specs": DELOC_CAS44_VB_SPECS}),
        ("mc_pdft_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": False}),
        ("oo_mc_pdft_1hop_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": True, "mask_hops": 1}),
        ("pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": False}),
        ("oo_pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": True, "mask_hops": 0, "pt2_max_ref_rise_ha": 0.05}),
    ]

    def _th_val(sp: str, keys: Sequence[str]) -> Optional[float]:
        th = (out["dzp_frequencies"][sp].get("thermochemistry") or {})
        for k in keys:
            if th.get(k) is not None:
                return float(th[k])
        return None

    zpe = {sp: _th_val(sp, ("zero_point_energy_kcal", "zpe_kcal_mol")) for sp in SP_ORDER}
    h_corr = {sp: _th_val(sp, ("thermal_enthalpy_kcal", "enthalpy_correction_kcal")) for sp in SP_ORDER}
    out["dzp_rrho_kcal_mol"] = {"zpe": zpe, "h_corr_298": h_corr}

    for rung_id, kwargs in rung_defs:
        if out["total_cost_usd_est"] > args.cost_guard_usd:
            _log(f"STOPPING before {rung_id}: est cost ${out['total_cost_usd_est']:.2f} > guard ${args.cost_guard_usd:.2f}")
            out["stopped_reason"] = f"cost_guard_exceeded_before_{rung_id}"
            break
        _log(f"=== Wave 3 ({rung_id}): 5 concurrent DZP/STO-6G single points ===")
        specs: List[Tuple[str, str, Dict[str, Any]]] = []
        for sp in SP_ORDER:
            dk = _build_dzp_deck(dzp_coords[sp], f"EO->AA {rung_id} {sp}", **kwargs)
            specs.append((
                f"w3_{rung_id}_{sp}",
                "/api/v1/vb",
                {"deck": dk.to_yaml(), "input_format": "yaml"},
            ))
        batch = _submit_and_wait_batch(args.api_url, api_key, specs, poll_s=args.poll_s)
        out["waves"][f"wave3_{rung_id}"] = {k: _summarize_job_meta(v) for k, v in batch.items()}
        energies: Dict[str, float] = {}
        stop_reasons: Dict[str, Any] = {}
        tail_weights: Dict[str, Any] = {}
        for sp in SP_ORDER:
            entry = batch[f"w3_{rung_id}_{sp}"]
            out["total_jobs"] += 1
            out["total_cost_usd_est"] = round(out["total_cost_usd_est"] + entry.get("cost_usd_est", 0.0), 5)
            out["total_worker_wall_s_est"] = round(out["total_worker_wall_s_est"] + entry.get("client_wall_s", 0.0), 2)
            if entry["status"] != "done":
                _log(f"ERROR: {rung_id} {sp} failed: {entry.get('error')}")
                continue
            res = entry["result"]
            e_val = _extract_energy(res, rung_id)
            if e_val is not None:
                energies[sp] = e_val
            if rung_id.startswith("oo_mc_pdft"):
                mp = res.get("mc_pdft") or {}
                stop_reasons[sp] = mp.get("stop_reason") or (mp.get("safeguards") or {}).get("stop_reason") or res.get("stop_reason")
            elif rung_id.startswith("oo_pt2"):
                p2 = res.get("pt2") or {}
                stop_reasons[sp] = p2.get("stop_reason") or res.get("stop_reason")
            else:
                stop_reasons[sp] = res.get("stop_reason") or ("converged" if res.get("converged", True) else "unknown")
            if res.get("tail_weights"):
                tail_weights[sp] = res["tail_weights"]

        rung_summary: Dict[str, Any] = {
            "energies_ha": energies,
            "stop_reasons": stop_reasons,
            "tail_weights": tail_weights,
        }
        if all(sp in energies for sp in SP_ORDER):
            barriers = {
                "eo_to_ts1": round((energies["TS1"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "eo_to_birad": round((energies["BIRAD"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "eo_to_ts2": round((energies["TS2"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
                "birad_to_ts2": round((energies["TS2"] - energies["BIRAD"]) * HARTREE_TO_KCAL, 3),
                "eo_to_aa": round((energies["AA"] - energies["EO"]) * HARTREE_TO_KCAL, 3),
            }
            rung_summary["barriers_electronic_kcal_mol"] = barriers
            rung_summary["birad_below_ts1"] = bool(energies["BIRAD"] < energies["TS1"])
            if all(zpe[s] is not None and h_corr[s] is not None for s in ("EO", "TS2", "AA")):
                dzpe_ts2 = float(zpe["TS2"]) - float(zpe["EO"])
                dh_corr_ts2 = float(h_corr["TS2"]) - float(h_corr["EO"])
                dh_298_ts2 = barriers["eo_to_ts2"] + dh_corr_ts2
                ea_298_ts2 = dh_298_ts2 + RT_298_KCAL
                dzpe_aa = float(zpe["AA"]) - float(zpe["EO"])
                dh_corr_aa = float(h_corr["AA"]) - float(h_corr["EO"])
                dh_298_aa = barriers["eo_to_aa"] + dh_corr_aa
                rung_summary["rate_determining_eo_to_ts2_vs_experiment"] = {
                    "delta_e_elec_kcal_mol": barriers["eo_to_ts2"],
                    "delta_zpe_kcal_mol": round(dzpe_ts2, 3),
                    "delta_h_corr_298_kcal_mol": round(dh_corr_ts2, 3),
                    "delta_h_298_kcal_mol": round(dh_298_ts2, 3),
                    "ea_rrho_298_kcal_mol": round(ea_298_ts2, 3),
                    "expt_ea_fwd_kcal_mol": EXPT_EA_TS2_KCAL,
                    "error_vs_expt_kcal_mol": round(ea_298_ts2 - EXPT_EA_TS2_KCAL, 3),
                }
                rung_summary["reaction_enthalpy_eo_to_aa_vs_experiment"] = {
                    "delta_e_elec_kcal_mol": barriers["eo_to_aa"],
                    "delta_zpe_kcal_mol": round(dzpe_aa, 3),
                    "delta_h_corr_298_kcal_mol": round(dh_corr_aa, 3),
                    "delta_h_298_kcal_mol": round(dh_298_aa, 3),
                    "expt_atct_delta_h_298_kcal_mol": EXPT_ATCT_DH_298_KCAL,
                    "expt_atct_uncertainty_kcal_mol": EXPT_ATCT_UNCERT_KCAL,
                    "error_vs_expt_kcal_mol": round(dh_298_aa - EXPT_ATCT_DH_298_KCAL, 3),
                }
            if rung_id in c2b_rungs:
                c2b_b = c2b_rungs[rung_id].get("barriers_electronic_kcal_mol") or {}
                rung_summary["delta_vs_c2b_frozen_dz_kcal_mol"] = {
                    k: round(barriers[k] - float(c2b_b[k]), 3)
                    for k in barriers
                    if k in c2b_b
                }
        out["wave3_rungs"][rung_id] = rung_summary
        _save_progress(args.state, out)

    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _save_progress(args.state, out)
    _log(
        f"=== COMPLETE: {out['total_jobs']} jobs, "
        f"total_worker_wall={out['total_worker_wall_s_est']:.1f}s, "
        f"est_cost=${out['total_cost_usd_est']:.4f} -> {args.state} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
