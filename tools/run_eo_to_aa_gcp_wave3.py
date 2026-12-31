#!/usr/bin/env python3
"""Wave 3 runner for EO -> AA DZP/STO-6G on live GCP phatpsy-worker (Option A).

Preserves the 4 converged & central-Hessian-verified DZP stationary points
(EO, BIRAD, TS2, AA) plus both honest failed TS1 attempts in
`data/diagnostics/eo_to_aa_gcp_dzp_run.json`. Evaluates Wave 3 TS1 single points
at the attempt-2 step-15 ridge geometry explicitly labeled
`unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    _extract_energy,
    _fetch_api_key,
    _http_json,
    _log,
    _save_progress,
    _submit_and_wait_batch,
    _summarize_job_meta,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wave 3 EO->AA DZP/STO-6G single points on live GCP.")
    parser.add_argument("--api-url", default=API_URL_DEFAULT)
    parser.add_argument("--project", default=PROJECT_ID_DEFAULT)
    parser.add_argument("--secret", default=SECRET_NAME_DEFAULT)
    parser.add_argument("--state", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-s", type=float, default=15.0)
    parser.add_argument("--cost-guard-usd", type=float, default=15.0)
    args = parser.parse_args()

    out: Dict[str, Any] = json.loads(args.state.read_text(encoding="utf-8"))
    showcase = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
    c2b_rungs = {r["rung_id"]: r["observables"] for r in showcase["rungs"]}

    # Archive failed TS1 attempt 2 honestly and select step-15 ridge geometry
    ts1_sp = out["dzp_stationary_points"]["TS1"]
    traj = ts1_sp.get("trajectory") or []
    step15 = next((s for s in traj if s.get("step") == 15), None)
    if step15 is None:
        raise RuntimeError("Could not find step 15 in TS1 attempt 2 trajectory!")
    step15_coords = [[float(c) for c in pt] for pt in step15["coordinates"]]

    if "wave1_opt_ts1_attempt2" not in out.get("waves", {}):
        out.setdefault("waves", {})["wave1_opt_ts1_attempt2"] = {
            "meta": (out.get("waves", {}).get("batch_b_prfo_ts1") or {}).get("w1b_prfo_TS1"),
            "stationary_point": ts1_sp,
            "diagnosis": (
                "Steps 0-15 climbed smoothly along a lower-energy sheet (step 0 C1-O1=4.2593 Bohr, "
                "E=-152.78625110 Ha, 1.51 kcal/mol below BIRAD -152.78385058 Ha). Between step 15 "
                "(C1-O1=4.5013, E=-152.78141995, C=-0.02916, ||F||=0.005063) and step 16 (C1-O1=4.5210, "
                "E=-152.78267988, C=-0.59097, ||F||=0.024186), energy dropped -1.26 mHa and force jumped "
                "4.8x — a two-sheet VB switching seam on the shallow TS1 ridge."
            ),
        }

    out["ts1_saddle_status"] = "unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle"
    out["ts1_is_converged_saddle"] = False
    out["ts1_wave3_geometry_note"] = (
        "TS1 Wave 3 single points are evaluated at attempt-2 step-15 ridge geometry "
        "(E=-152.78141995 Ha, C=-0.02916, ||F||=0.005063, C1-O1=4.5013 Bohr), explicitly NOT "
        "a converged saddle. Rate-determining EO->TS2 and reaction enthalpy EO->AA rest strictly "
        "on converged, central-Hessian-verified EO, TS2, and AA stationary points."
    )
    out["dzp_stationary_points"]["TS1_ridge_step15"] = {
        "is_converged_saddle": False,
        "status": "unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle",
        "source_job_id": "b9ebb433d5c1417e",
        "source_step": 15,
        "energy_ha": float(step15["energy"]),
        "curvature": float(step15["curvature"]),
        "force_eff_norm": float(step15["force_eff_norm"]),
        "coords_bohr": step15_coords,
    }
    out.pop("stopped_reason", None)
    _save_progress(args.state, out)

    dzp_coords: Dict[str, List[List[float]]] = {
        "EO": out["dzp_stationary_points"]["EO"]["coords_bohr"],
        "TS1": step15_coords,
        "BIRAD": out["dzp_stationary_points"]["BIRAD"]["coords_bohr"],
        "TS2": out["dzp_stationary_points"]["TS2"]["coords_bohr"],
        "AA": out["dzp_stationary_points"]["AA"]["coords_bohr"],
    }

    # Bare-VB DZP summary (strictly marking TS1 as unconverged ridge estimate)
    e_vb = {
        "EO": float(out["dzp_stationary_points"]["EO"]["energy_ha"]),
        "TS1": float(step15["energy"]),
        "BIRAD": float(out["dzp_stationary_points"]["BIRAD"]["energy_ha"]),
        "TS2": float(out["dzp_stationary_points"]["TS2"]["energy_ha"]),
        "AA": float(out["dzp_stationary_points"]["AA"]["energy_ha"]),
    }

    def _th_val(sp: str, keys: Sequence[str]) -> Optional[float]:
        th = ((out.get("dzp_frequencies") or {}).get(sp) or {}).get("thermochemistry") or {}
        for k in keys:
            if th.get(k) is not None:
                return float(th[k])
        return None

    zpe = {sp: _th_val(sp, ("zero_point_energy_kcal", "zpe_kcal_mol")) for sp in ("EO", "BIRAD", "TS2", "AA")}
    h_corr = {sp: _th_val(sp, ("thermal_enthalpy_kcal", "enthalpy_correction_kcal")) for sp in ("EO", "BIRAD", "TS2", "AA")}
    out["dzp_rrho_kcal_mol"] = {"zpe": zpe, "h_corr_298": h_corr}

    out["bare_vb_dzp_summary"] = {
        "energies_ha": e_vb,
        "ts1_is_converged_saddle": False,
        "barriers_electronic_kcal_mol": {
            "eo_to_ts1_ridge_est": round((e_vb["TS1"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "eo_to_birad": round((e_vb["BIRAD"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "eo_to_ts2": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "birad_to_ts2": round((e_vb["TS2"] - e_vb["BIRAD"]) * HARTREE_TO_KCAL, 3),
            "eo_to_aa": round((e_vb["AA"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
        },
        "birad_below_ts1_ridge": bool(e_vb["BIRAD"] < e_vb["TS1"]),
        "rate_determining_eo_to_ts2_vs_experiment": {
            "delta_e_elec_kcal_mol": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "delta_zpe_kcal_mol": round(float(zpe["TS2"]) - float(zpe["EO"]), 3),
            "delta_h_corr_298_kcal_mol": round(float(h_corr["TS2"]) - float(h_corr["EO"]), 3),
            "delta_h_298_kcal_mol": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL + (float(h_corr["TS2"]) - float(h_corr["EO"])), 3),
            "ea_rrho_298_kcal_mol": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL + (float(h_corr["TS2"]) - float(h_corr["EO"])) + RT_298_KCAL, 3),
            "expt_ea_fwd_kcal_mol": EXPT_EA_TS2_KCAL,
            "error_vs_expt_kcal_mol": round((e_vb["TS2"] - e_vb["EO"]) * HARTREE_TO_KCAL + (float(h_corr["TS2"]) - float(h_corr["EO"])) + RT_298_KCAL - EXPT_EA_TS2_KCAL, 3),
        },
        "reaction_enthalpy_eo_to_aa_vs_experiment": {
            "delta_e_elec_kcal_mol": round((e_vb["AA"] - e_vb["EO"]) * HARTREE_TO_KCAL, 3),
            "delta_zpe_kcal_mol": round(float(zpe["AA"]) - float(zpe["EO"]), 3),
            "delta_h_corr_298_kcal_mol": round(float(h_corr["AA"]) - float(h_corr["EO"]), 3),
            "delta_h_298_kcal_mol": round((e_vb["AA"] - e_vb["EO"]) * HARTREE_TO_KCAL + (float(h_corr["AA"]) - float(h_corr["EO"])), 3),
            "expt_atct_delta_h_298_kcal_mol": EXPT_ATCT_DH_298_KCAL,
            "expt_atct_uncertainty_kcal_mol": EXPT_ATCT_UNCERT_KCAL,
            "error_vs_expt_kcal_mol": round((e_vb["AA"] - e_vb["EO"]) * HARTREE_TO_KCAL + (float(h_corr["AA"]) - float(h_corr["EO"])) - EXPT_ATCT_DH_298_KCAL, 3),
        },
    }
    _save_progress(args.state, out)

    api_key = _fetch_api_key(args.project, args.secret)
    health = _http_json("GET", f"{args.api_url}/api/v1/health", api_key)
    _log(
        f"Connected to {args.api_url} (/api/v1/health={health.get('status')}); "
        f"resumed spend=${out['total_cost_usd_est']:.4f} across {out['total_jobs']} jobs"
    )

    rung_defs: List[Tuple[str, Dict[str, Any]]] = [
        ("oo_cas_dzp", {"vb_specs": DELOC_CAS44_VB_SPECS}),
        ("mc_pdft_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": False}),
        ("oo_mc_pdft_1hop_dzp", {"mc_pdft_functional": "ftpbe", "mc_pdft_grid_level": 4, "mc_pdft_optimize_orbitals": True, "mask_hops": 1}),
        ("pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": False}),
        ("oo_pt2_dzp", {"pt2_method": "pair_domain_pt2", "pt2_domain_tier": "tier_1", "pt2_domain_mode": "fixed_path", "pt2_integral_mode": "exact", "pt2_orbital_feedback": True, "mask_hops": 0, "pt2_max_ref_rise_ha": 0.05}),
    ]

    for rung_id, kwargs in rung_defs:
        if rung_id in out.get("wave3_rungs", {}) and len(out["wave3_rungs"][rung_id].get("energies_ha", {})) == 5:
            _log(f"Skipping completed rung {rung_id}")
            continue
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
        raw_corr_diag: Dict[str, Any] = {}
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
                raw_corr_diag[sp] = {"converged": mp.get("converged"), "n_iter": mp.get("n_iter"), "energy_total": mp.get("energy_total")}
            elif rung_id.startswith("oo_pt2"):
                p2 = res.get("pt2") or {}
                stop_reasons[sp] = p2.get("stop_reason") or res.get("stop_reason")
                raw_corr_diag[sp] = {"converged": p2.get("converged"), "n_iter": p2.get("n_iter"), "energy_total": p2.get("energy_total")}
            else:
                stop_reasons[sp] = res.get("stop_reason") or ("converged" if res.get("converged", True) else "unknown")
            if res.get("tail_weights"):
                tail_weights[sp] = res["tail_weights"]

        rung_summary: Dict[str, Any] = {
            "energies_ha": energies,
            "stop_reasons": stop_reasons,
            "tail_weights": tail_weights,
            "corr_diag": raw_corr_diag,
            "ts1_is_converged_saddle": False,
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
            rung_summary["birad_below_ts1_ridge"] = bool(energies["BIRAD"] < energies["TS1"])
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
            _log(
                f"  [{rung_id}] TS2 Ea(298)={ea_298_ts2:.2f} (expt 57.2) | "
                f"AA dH(298)={dh_298_aa:.2f} (ATcT -27.03) | "
                f"TS1_ridge={barriers['eo_to_ts1']:.2f} BIRAD={barriers['eo_to_birad']:.2f}"
            )
        out.setdefault("wave3_rungs", {})[rung_id] = rung_summary
        _save_progress(args.state, out)

    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _save_progress(args.state, out)
    _log(
        f"=== WAVE 3 COMPLETE: {out['total_jobs']} total jobs, "
        f"total_worker_wall={out['total_worker_wall_s_est']:.1f}s, "
        f"est_cost=${out['total_cost_usd_est']:.4f} -> {args.state} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
