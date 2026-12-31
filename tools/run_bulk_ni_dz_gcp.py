#!/usr/bin/env python3
"""Run full matched DZ Bulk FCC Ni1/Ni12 oh_6orb + MC-PDFT + QDPT-SOC on live GCP.

Executes Stage M1 (R4-B) verification on Cloud Run Job ``phatpsy-worker``
(4 vCPU / 8 GiB, 12 hr timeout, OMP_NUM_THREADS=4, PHATPSY_FCI_THREADS=4):

  * Wave 1 (3 concurrent POST /api/v1/vb jobs):
      - Full matched DZ (390 AOs, super_cycle_basis_mismatch="error",
        min_projection_overlap=1.0) oh_6orb CAS(20e,12o) for 2*S_z in {0, 2, 4}.
  * Wave 2 (2 concurrent POST /api/v1/vb jobs at winning 2*S_z*):
      - Contract C1 post-VB unrelaxed spin-resolved MC-PDFT (ftPBE, grid 4, s1)
      - First-principles QDPT-SOC (qdpt_somf, 12 roots, 4 primitives)

Reads the API key strictly at runtime from Secret Manager (``phatpsy-api-keys``).
Saves results, ``eri_L_cache`` telemetry, and exact Cloud Run execution durations
to ``data/diagnostics/bulk_ni_dz_oh6orb_gcp_run.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.qdpt_soc import NI_BENCHMARK_TOL_MU_B, NI_BENCHMARK_TOTAL_MU_B
from phatpsy.schema import CalculationDeck
from tools.run_eo_to_aa_gcp import (
    API_URL_DEFAULT,
    GCP_USD_PER_SECOND,
    PROJECT_ID_DEFAULT,
    SECRET_NAME_DEFAULT,
    _fetch_api_key,
    _http_json,
    _log,
    _save_progress,
    _submit_and_wait_batch,
    _summarize_job_meta,
)

DECK_PATH = REPO_ROOT / "examples" / "Ni13_bulk_multi_config_localized_vb.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "bulk_ni_dz_oh6orb_gcp_run.json"


def _build_bulk_ni_dz_deck(
    net_spin: int,
    *,
    mc_pdft: bool = False,
    soc_mode: str = "none",
    soc_nroots: int = 12,
    max_super_cycles: int = 20,
) -> CalculationDeck:
    dk = CalculationDeck.from_yaml(DECK_PATH)
    for atom in dk.geometry:
        atom.basis = "DZ"
    dk.control.default_basis = "DZ"
    dk.control.sto_ng_primitives = 6
    dk.control.spectator_update = "auto"
    dk.control.super_cycle_basis_mismatch = "error"
    dk.control.max_super_cycles = int(max_super_cycles)
    dk.control.super_cycle_damping = 0.5
    dk.control.super_cycle_diis = True
    dk.control.spin_sector_scan = None
    dk.control.target_spin = int(net_spin)
    dk.net_spin = int(net_spin)
    if mc_pdft:
        dk.control.mc_pdft_functional = "ftpbe"
        dk.control.mc_pdft_grid_level = 4
        dk.control.mc_pdft_slab_mode = "s1"
    else:
        dk.control.mc_pdft_functional = None
    dk.control.soc_mode = soc_mode
    dk.control.soc_nroots = int(soc_nroots)
    dk.control.soc_somf_primitives = 4
    return dk


def _extract_ni_summary(res: Mapping[str, Any], *, corr: str = "none") -> Dict[str, Any]:
    ed = res.get("embedding_diagnostics") or {}
    sc = res.get("spectator_super_cycle") or {}
    eb = res.get("entangled_bath") or {}
    ssm = res.get("shell_spin_moments") or {}
    vcw = res.get("valence_config_weights") or {}
    mp = res.get("mc_pdft") or {}
    qs = res.get("qdpt_soc") or {}
    prov = res.get("provenance") or {}
    e_vb = res.get("total_energy")
    e_corr = mp.get("energy_ha") if corr == "mc_pdft" and isinstance(mp, Mapping) else e_vb
    return {
        "energy_ha": (float(e_corr) if e_corr is not None else None),
        "vb_energy_ha": (float(e_vb) if e_vb is not None else None),
        "mc_pdft_energy_ha": (float(mp["energy_ha"]) if mp.get("energy_ha") is not None else None),
        "converged": bool(res.get("converged", False)),
        "stop_reason": res.get("stop_reason"),
        "grad_norm": res.get("grad_norm"),
        "virial_ratio": res.get("virial_ratio"),
        "full_cluster_virial_ratio": res.get("full_cluster_virial_ratio"),
        "eri_storage": ed.get("eri_storage"),
        "eri_disk_mb": ed.get("eri_disk_mb"),
        "eri_L_cache_hits": ed.get("eri_L_cache_hits"),
        "eri_L_cache_misses": ed.get("eri_L_cache_misses"),
        "lmin_S_eff": ed.get("lmin_S_eff"),
        "super_cycle": {
            "converged": sc.get("converged"),
            "stop_reason": sc.get("stop_reason"),
            "outer_cycles": sc.get("outer_cycles"),
            "final_delta_e_ha": sc.get("final_delta_e_ha"),
            "final_delta_d_spec": sc.get("final_delta_d_spec"),
            "final_delta_p_b": sc.get("final_delta_p_b"),
            "min_projection_overlap": sc.get("min_projection_overlap"),
            "basis_projection_used": sc.get("basis_projection_used"),
            "history": sc.get("history"),
        },
        "entangled_bath": dict(eb) if isinstance(eb, Mapping) else None,
        "shell_spin_moments": dict(ssm) if isinstance(ssm, Mapping) else None,
        "valence_config_weights": {
            "d_weights": vcw.get("d_weights"),
            "ds_weights": vcw.get("ds_weights"),
            "mean_d_occ": (vcw.get("atom_weights") or {}).get("mean_d_occ"),
            "mean_s_occ": (vcw.get("atom_weights") or {}).get("mean_s_occ"),
        }
        if isinstance(vcw, Mapping)
        else None,
        "qdpt_soc": {
            "mode": qs.get("mode"),
            "n_spin_free_states": qs.get("n_spin_free_states"),
            "sectors": qs.get("sectors"),
            "ground_degeneracy": qs.get("ground_degeneracy"),
            "ground_energy_ha": qs.get("ground_energy_ha"),
            "soc_energy_lowering_ha": qs.get("soc_energy_lowering_ha"),
            "mu_spin_so": qs.get("mu_spin_so"),
            "mu_orbital_total": qs.get("mu_orbital_total"),
            "mu_total_so": qs.get("mu_total_so"),
            "levels_cm": (qs.get("levels_cm") or [])[:8],
        }
        if isinstance(qs, Mapping) and qs
        else None,
        "benchmark_reference": {
            "target_total_mu_b": float(NI_BENCHMARK_TOTAL_MU_B),
            "tol_mu_b": float(NI_BENCHMARK_TOL_MU_B),
        },
        "peak_rss_mb": prov.get("peak_rss_mb"),
        "where_ran": prov.get("where_ran"),
    }


def _select_ground_sector(wave1: Mapping[str, Mapping[str, Any]]) -> Tuple[int, str]:
    ranked: List[Tuple[int, float, int]] = []
    for sz in (0, 2, 4):
        blk = wave1.get(f"bulk_ni_dz_2sz{sz}") or {}
        e_ha = blk.get("energy_ha")
        if e_ha is None:
            continue
        sc_conv = bool((blk.get("super_cycle") or {}).get("converged", False))
        # Variational minimum energy across completed sectors
        ranked.append((0 if sc_conv else 1, float(e_ha), sz))
    if not ranked:
        raise RuntimeError("No Wave 1 spin sector produced a valid energy!")
    # Prefer pure variational minimum energy; report if a non-converged sector is lower
    by_energy = min(ranked, key=lambda t: t[1])
    best_conv = min((t for t in ranked if t[0] == 0), key=lambda t: t[1], default=None)
    if best_conv is not None and best_conv[2] != by_energy[2]:
        return (
            by_energy[2],
            f"lowest_energy_2sz{by_energy[2]}_unconverged_vs_converged_2sz{best_conv[2]}",
        )
    return by_energy[2], "variational_min_energy"


def _fetch_cloud_run_exec_summary(project_id: str, job_ids: List[str]) -> Optional[Dict[str, Any]]:
    try:
        raw = subprocess.check_output(
            [
                "gcloud",
                "run",
                "jobs",
                "executions",
                "list",
                "--job=phatpsy-worker",
                "--region=us-central1",
                f"--project={project_id}",
                "--limit=20",
                "--format=json",
            ],
            text=True,
        )
        execs = json.loads(raw)
        matched = []
        id_set = set(job_ids)
        for ex in execs:
            env = (
                ex.get("spec", {})
                .get("template", {})
                .get("spec", {})
                .get("containers", [{}])[0]
                .get("env", [])
            )
            env_map = {e.get("name"): e.get("value") for e in env if isinstance(e, dict)}
            jid = env_map.get("PHATPSY_JOB_ID")
            if jid in id_set:
                st = ex.get("status") or {}
                t0 = st.get("startTime")
                t1 = st.get("completionTime")
                dur_s = None
                if t0 and t1:
                    dt0 = dt.datetime.fromisoformat(t0.replace("Z", "+00:00"))
                    dt1 = dt.datetime.fromisoformat(t1.replace("Z", "+00:00"))
                    dur_s = (dt1 - dt0).total_seconds()
                matched.append(
                    {
                        "job_id": jid,
                        "execution": ex.get("metadata", {}).get("name"),
                        "succeeded": st.get("succeededCount"),
                        "duration_s": dur_s,
                    }
                )
        total_s = sum(float(m["duration_s"]) for m in matched if m.get("duration_s") is not None)
        return {
            "n_executions": len(matched),
            "executions": matched,
            "total_exec_duration_s": round(total_s, 2),
            "total_exec_hours": round(total_s / 3600.0, 4),
            "est_usd_at_0_000116_per_s": round(total_s * GCP_USD_PER_SECOND, 4),
        }
    except Exception as exc:
        _log(f"Warning: could not fetch gcloud execution summary: {exc}")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full matched DZ Bulk Ni oh_6orb on live GCP.")
    parser.add_argument("--api-url", default=API_URL_DEFAULT)
    parser.add_argument("--project", default=PROJECT_ID_DEFAULT)
    parser.add_argument("--secret", default=SECRET_NAME_DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-s", type=float, default=20.0)
    parser.add_argument("--cost-guard-usd", type=float, default=10.0)
    parser.add_argument("--max-super-cycles", type=int, default=20)
    args = parser.parse_args()

    api_key = _fetch_api_key(args.project, args.secret)
    health = _http_json("GET", f"{args.api_url}/api/v1/health", api_key)
    _log(f"Health OK: {health}")

    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "study": "stage_m1_r4b_bulk_ni1_ni12_dz_oh6orb_gcp",
        "basis": "DZ",
        "nao_full": 390,
        "nao_eff": 36,
        "super_cycle_basis_mismatch": "error",
        "contract_c1_enforced": True,
        "api_url": args.api_url,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gcp_usd_per_second_est": GCP_USD_PER_SECOND,
        "health": health,
        "wave1_spin_sectors": {},
        "wave2_post_vb": {},
        "jobs_meta": {},
    }
    _save_progress(args.output, out)

    total_cost = 0.0
    total_wall = 0.0
    all_job_ids: List[str] = []

    # Wave 1: 3 spin sectors concurrently
    w1_specs = []
    for sz in (0, 2, 4):
        dk = _build_bulk_ni_dz_deck(sz, max_super_cycles=args.max_super_cycles)
        w1_specs.append((f"bulk_ni_dz_2sz{sz}", "/api/v1/vb", {"deck": dk.to_yaml()}))

    _log("=== Wave 1: Submitting 3 matched-DZ Bulk Ni oh_6orb spin sectors (2*S_z = 0, 2, 4) ===")
    w1_batch = _submit_and_wait_batch(args.api_url, api_key, w1_specs, poll_s=args.poll_s)
    for label, entry in w1_batch.items():
        meta = _summarize_job_meta(entry)
        out["jobs_meta"][label] = meta
        all_job_ids.append(meta["job_id"])
        total_cost += float(meta.get("est_usd") or 0.0)
        total_wall += float(meta.get("total_wall_s") or 0.0)
        if entry.get("status") != "done" or not isinstance(entry.get("result"), Mapping):
            raise RuntimeError(f"Wave 1 job {label} failed: {entry.get('error')}")
        summary = _extract_ni_summary(entry["result"], corr="none")
        out["wave1_spin_sectors"][label] = summary
        sc = summary["super_cycle"]
        _log(
            f"  [done] {label}: E={summary['energy_ha']:.8f} Ha, "
            f"sc_conv={sc['converged']} ({sc['stop_reason']}, {sc['outer_cycles']} cyc), "
            f"cache={summary['eri_L_cache_hits']}h/{summary['eri_L_cache_misses']}m, "
            f"rss={summary['peak_rss_mb']} MB, wall={meta['total_wall_s']} s"
        )
    out["total_cost_usd_est"] = round(total_cost, 4)
    out["total_worker_wall_s_est"] = round(total_wall, 2)
    _save_progress(args.output, out)

    if total_cost > args.cost_guard_usd:
        out["stopped_reason"] = f"cost_guard_exceeded_after_wave1_{total_cost:.2f}"
        _save_progress(args.output, out)
        raise RuntimeError(f"Cost guard exceeded after Wave 1: ${total_cost:.2f} > ${args.cost_guard_usd:.2f}")

    sel_sz, sel_rule = _select_ground_sector(out["wave1_spin_sectors"])
    out["selected_net_spin"] = int(sel_sz)
    out["selection_rule"] = sel_rule
    _log(f"Selected ground sector: 2*S_z* = {sel_sz} ({sel_rule})")

    # Wave 2: Contract C1 post-VB MC-PDFT (ftPBE grid 4, s1) + QDPT-SOC at winning 2*S_z*
    dk_mp = _build_bulk_ni_dz_deck(sel_sz, mc_pdft=True, soc_mode="none", max_super_cycles=args.max_super_cycles)
    dk_soc = _build_bulk_ni_dz_deck(sel_sz, mc_pdft=False, soc_mode="qdpt_somf", soc_nroots=12, max_super_cycles=args.max_super_cycles)
    w2_specs = [
        ("bulk_ni_dz_oh6orb_mc_pdft", "/api/v1/vb", {"deck": dk_mp.to_yaml()}),
        ("bulk_ni_dz_oh6orb_qdpt_soc", "/api/v1/vb", {"deck": dk_soc.to_yaml()}),
    ]
    _log(f"=== Wave 2: Submitting MC-PDFT (ftPBE, grid 4, s1) + QDPT-SOC at 2*S_z*={sel_sz} ===")
    w2_batch = _submit_and_wait_batch(args.api_url, api_key, w2_specs, poll_s=args.poll_s)
    for label, entry in w2_batch.items():
        meta = _summarize_job_meta(entry)
        out["jobs_meta"][label] = meta
        all_job_ids.append(meta["job_id"])
        total_cost += float(meta.get("est_usd") or 0.0)
        total_wall += float(meta.get("total_wall_s") or 0.0)
        if entry.get("status") != "done" or not isinstance(entry.get("result"), Mapping):
            raise RuntimeError(f"Wave 2 job {label} failed: {entry.get('error')}")
        corr = "mc_pdft" if label.endswith("mc_pdft") else "none"
        summary = _extract_ni_summary(entry["result"], corr=corr)
        out["wave2_post_vb"][label] = summary
        sc = summary["super_cycle"]
        _log(
            f"  [done] {label}: E={summary['energy_ha']:.8f} Ha, "
            f"sc_conv={sc['converged']} ({sc['stop_reason']}, {sc['outer_cycles']} cyc), "
            f"cache={summary['eri_L_cache_hits']}h/{summary['eri_L_cache_misses']}m, "
            f"rss={summary['peak_rss_mb']} MB, wall={meta['total_wall_s']} s"
        )

    out["total_jobs"] = len(all_job_ids)
    out["total_cost_usd_est"] = round(total_cost, 4)
    out["total_worker_wall_s_est"] = round(total_wall, 2)
    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    exec_sum = _fetch_cloud_run_exec_summary(args.project, all_job_ids)
    if exec_sum is not None:
        out["exact_cloud_run_exec_summary"] = exec_sum
    _save_progress(args.output, out)
    _log(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
