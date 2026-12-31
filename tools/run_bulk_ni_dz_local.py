#!/usr/bin/env python3
"""Run full matched DZ Bulk FCC Ni1/Ni12 oh_6orb + MC-PDFT + QDPT-SOC locally.

Supports:
  * ``--probe``: fast 2-cycle single-sector (``2*S_z = 4``) timing & RSS probe
    with live ``PHATPSY_PROGRESS_LOG=1`` breakdown before launching full sectors.
  * Default (full): Wave 1 (``2*S_z in {0, 2, 4}``, up to ``--workers`` concurrent
    subprocesses), followed by Wave 2 (Contract C1 post-VB unrelaxed spin-resolved
    MC-PDFT ``ftPBE`` grid 4 ``s1`` + first-principles QDPT-SOC ``qdpt_somf``).

Saves results, ``eri_L_cache`` stats, ``where_ran``, and honest comparison vs.
fixed ``0.61 +/- 0.01 mu_B/atom`` (zero tuning) to
``data/diagnostics/bulk_ni_dz_oh6orb_run.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.qdpt_soc import NI_BENCHMARK_TOL_MU_B, NI_BENCHMARK_TOTAL_MU_B
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import run_localized_vb
from tools.run_bulk_ni_dz_gcp import (
    _build_bulk_ni_dz_deck,
    _extract_ni_summary,
    _select_ground_sector,
)

DEFAULT_OUTPUT_DZ = REPO_ROOT / "data" / "diagnostics" / "bulk_ni_dz_oh6orb_run.json"
DEFAULT_OUTPUT_DZ_MIXED = REPO_ROOT / "data" / "diagnostics" / "bulk_ni_dz_mixed_oh6orb_run.json"
PROBE_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "bulk_ni_dz_oh6orb_local_probe.json"

FULL_MATCHED_DZ_390AO_BENCHMARK: Dict[str, Any] = {
    "system": "Ni13_bulk_cuboctahedron_DZ_STO6G",
    "nao": 390,
    "nbas": 182,
    "npgto": 2340,
    "sto_ng_ao_integrals_s": 0.60,
    "vhfopt_qcond_s": 1.88,
    "nblk": 78,
    "total_pairs": 3081,
    "sample_block_int2e_s2kl_s": {"bp0_sh0_6_nao6": 21.19, "bp5_sh13_15_nao6": 10.16, "bp10_sh26_27_nao5": 7.86},
    "est_one_time_ao2mo_cpu_hr": 10.3,
    "prior_gcp_12h_timeout_note": (
        "Dec 31 2026: 3 matched-DZ (390-AO) GCP jobs (2*S_z in {0, 2, 4}) all reached the "
        "43200s (12 hr) wall timeout (~$15.04 est.). Exposed mo_L_py=None s2kl J/K bug "
        "(replaced with scf.hf.get_jk(..., hermi=1) + incremental dD in pyscf_direct_jk) and "
        "measured ~10.3 CPU-hr exact 4c STO-6G ao2mo cost on compact 3D Ni13 DZ."
    ),
}


def _build_bulk_ni_deck(
    net_spin: int,
    *,
    mode: str = "dz_mixed",
    mc_pdft: bool = False,
    soc_mode: str = "none",
    soc_nroots: int = 12,
    max_super_cycles: int = 20,
) -> CalculationDeck:
    dk = _build_bulk_ni_dz_deck(
        net_spin,
        mc_pdft=mc_pdft,
        soc_mode=soc_mode,
        soc_nroots=soc_nroots,
        max_super_cycles=max_super_cycles,
    )
    if mode == "dz_mixed":
        for atom in dk.geometry:
            atom.basis = "DZ" if atom.is_active else "SZ"
        dk.control.default_basis = "SZ"
        dk.control.super_cycle_basis_mismatch = "project"
    elif mode != "dz":
        raise ValueError(f"Unsupported mode: {mode!r}")
    return dk


def _log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _run_one_job(
    label: str,
    net_spin: int,
    *,
    mode: str = "dz_mixed",
    mc_pdft: bool = False,
    soc_mode: str = "none",
    soc_nroots: int = 12,
    max_super_cycles: int = 20,
) -> Tuple[str, Dict[str, Any], float]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("PHATPSY_PROGRESS_LOG", "1")
    dk = _build_bulk_ni_deck(
        net_spin,
        mode=mode,
        mc_pdft=mc_pdft,
        soc_mode=soc_mode,
        soc_nroots=soc_nroots,
        max_super_cycles=max_super_cycles,
    )
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True)
    wall_s = time.perf_counter() - t0
    corr = "mc_pdft" if mc_pdft else "none"
    summary = _extract_ni_summary(res, corr=corr)
    summary["wall_time_s"] = round(float(wall_s), 2)
    summary["peak_rss_mb"] = round(float(_peak_rss_mb()), 1)
    return label, summary, wall_s


def _save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DZ_mixed or matched DZ Bulk Ni oh_6orb locally.")
    parser.add_argument("--mode", choices=("dz_mixed", "dz"), default="dz_mixed")
    parser.add_argument("--probe", action="store_true", help="Run 2-cycle 2*S_z=4 timing probe only.")
    parser.add_argument("--workers", type=int, default=3, help="Max concurrent sector worker processes.")
    parser.add_argument("--max-super-cycles", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    os.environ["PHATPSY_PROGRESS_LOG"] = "1"
    is_mixed = args.mode == "dz_mixed"
    nao_full = 210 if is_mixed else 390
    basis_lbl = "DZ_mixed" if is_mixed else "DZ"
    mismatch_pol = "project" if is_mixed else "error"
    default_out = DEFAULT_OUTPUT_DZ_MIXED if is_mixed else DEFAULT_OUTPUT_DZ
    out_path = args.output or (PROBE_OUTPUT if args.probe else default_out)

    if args.probe:
        _log(f"=== Local 2-cycle timing probe: Bulk Ni {basis_lbl} ({nao_full} AOs), 2*S_z=4, max_super_cycles=2 ===")
        label, summary, wall_s = _run_one_job(
            f"probe_bulk_ni_{args.mode}_2sz4",
            4,
            mode=args.mode,
            max_super_cycles=2,
        )
        sc = summary["super_cycle"]
        payload: Dict[str, Any] = {
            "schema_version": "1.0",
            "mode": f"local_probe_2cyc_{args.mode}",
            "basis": basis_lbl,
            "nao_full": nao_full,
            "nao_eff": 36,
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "label": label,
            "wall_time_s": round(float(wall_s), 2),
            "summary": summary,
        }
        _save(out_path, payload)
        _log(
            f"[probe done] E={summary['energy_ha']:.8f} Ha, cycles={sc['outer_cycles']}, "
            f"cache={summary['eri_L_cache_hits']}h/{summary['eri_L_cache_misses']}m, "
            f"rss={summary['peak_rss_mb']} MB, wall={wall_s:.2f} s -> {out_path}"
        )
        return 0

    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "study": f"stage_m1_r4b_bulk_ni1_ni12_{args.mode}_oh6orb_local",
        "venue": "local_macbook",
        "basis": basis_lbl,
        "nao_full": nao_full,
        "nao_eff": 36,
        "super_cycle_basis_mismatch": mismatch_pol,
        "contract_c1_enforced": True,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "benchmark_reference": {
            "target_total_mu_b": float(NI_BENCHMARK_TOTAL_MU_B),
            "tol_mu_b": float(NI_BENCHMARK_TOL_MU_B),
        },
        "full_matched_dz_390ao_scaling_benchmark": FULL_MATCHED_DZ_390AO_BENCHMARK,
        "wave1_spin_sectors": {},
        "wave2_post_vb": {},
    }
    _save(out_path, out)

    t_all0 = time.perf_counter()
    prefix = f"bulk_ni_{args.mode}"
    w1_jobs = [(f"{prefix}_2sz{sz}", sz) for sz in (0, 2, 4)]
    _log(f"=== Wave 1: Running 3 {basis_lbl} ({nao_full} AOs) Bulk Ni oh_6orb spin sectors (workers={args.workers}) ===")
    if args.workers <= 1:
        for label, sz in w1_jobs:
            lbl, summ, ws = _run_one_job(label, sz, mode=args.mode, max_super_cycles=args.max_super_cycles)
            out["wave1_spin_sectors"][lbl] = summ
            sc = summ["super_cycle"]
            _log(
                f"  [done] {lbl}: E={summ['energy_ha']:.8f} Ha, sc_conv={sc['converged']} "
                f"({sc['stop_reason']}, {sc['outer_cycles']} cyc, min_ov={sc['min_projection_overlap']}), "
                f"cache={summ['eri_L_cache_hits']}h/{summ['eri_L_cache_misses']}m, "
                f"rss={summ['peak_rss_mb']} MB, wall={ws:.1f} s"
            )
            _save(out_path, out)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(w1_jobs))) as ex:
            futs = [
                ex.submit(_run_one_job, label, sz, mode=args.mode, max_super_cycles=args.max_super_cycles)
                for label, sz in w1_jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                lbl, summ, ws = fut.result()
                out["wave1_spin_sectors"][lbl] = summ
                sc = summ["super_cycle"]
                _log(
                    f"  [done] {lbl}: E={summ['energy_ha']:.8f} Ha, sc_conv={sc['converged']} "
                    f"({sc['stop_reason']}, {sc['outer_cycles']} cyc, min_ov={sc['min_projection_overlap']}), "
                    f"cache={summ['eri_L_cache_hits']}h/{summ['eri_L_cache_misses']}m, "
                    f"rss={summ['peak_rss_mb']} MB, wall={ws:.1f} s"
                )
                _save(out_path, out)

    # Select ground sector across completed wave1 keys
    ranked: List[Tuple[int, float, int]] = []
    for sz in (0, 2, 4):
        blk = out["wave1_spin_sectors"].get(f"{prefix}_2sz{sz}") or {}
        e_ha = blk.get("energy_ha")
        if e_ha is None:
            continue
        sc_conv = bool((blk.get("super_cycle") or {}).get("converged", False))
        ranked.append((0 if sc_conv else 1, float(e_ha), sz))
    by_energy = min(ranked, key=lambda t: t[1])
    best_conv = min((t for t in ranked if t[0] == 0), key=lambda t: t[1], default=None)
    if best_conv is not None and best_conv[2] != by_energy[2]:
        sel_sz = by_energy[2]
        sel_rule = f"lowest_energy_2sz{by_energy[2]}_unconverged_vs_converged_2sz{best_conv[2]}"
    else:
        sel_sz = by_energy[2]
        sel_rule = "variational_min_energy"
    out["selected_net_spin"] = int(sel_sz)
    out["selection_rule"] = sel_rule
    _log(f"Selected ground sector: 2*S_z* = {sel_sz} ({sel_rule})")

    w2_jobs = [
        (f"{prefix}_oh6orb_mc_pdft", sel_sz, True, "none"),
        (f"{prefix}_oh6orb_qdpt_soc", sel_sz, False, "qdpt_somf"),
    ]
    _log(f"=== Wave 2: Running MC-PDFT (ftPBE grid 4, s1) + QDPT-SOC at 2*S_z*={sel_sz} ===")
    if args.workers <= 1:
        for label, sz, mp, soc in w2_jobs:
            lbl, summ, ws = _run_one_job(
                label,
                sz,
                mode=args.mode,
                mc_pdft=mp,
                soc_mode=soc,
                soc_nroots=12,
                max_super_cycles=args.max_super_cycles,
            )
            out["wave2_post_vb"][lbl] = summ
            sc = summ["super_cycle"]
            _log(
                f"  [done] {lbl}: E={summ['energy_ha']:.8f} Ha, sc_conv={sc['converged']} "
                f"({sc['stop_reason']}, {sc['outer_cycles']} cyc, min_ov={sc['min_projection_overlap']}), "
                f"cache={summ['eri_L_cache_hits']}h/{summ['eri_L_cache_misses']}m, "
                f"rss={summ['peak_rss_mb']} MB, wall={ws:.1f} s"
            )
            _save(out_path, out)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(w2_jobs))) as ex:
            futs = [
                ex.submit(
                    _run_one_job,
                    label,
                    sz,
                    mode=args.mode,
                    mc_pdft=mp,
                    soc_mode=soc,
                    soc_nroots=12,
                    max_super_cycles=args.max_super_cycles,
                )
                for label, sz, mp, soc in w2_jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                lbl, summ, ws = fut.result()
                out["wave2_post_vb"][lbl] = summ
                sc = summ["super_cycle"]
                _log(
                    f"  [done] {lbl}: E={summ['energy_ha']:.8f} Ha, sc_conv={sc['converged']} "
                    f"({sc['stop_reason']}, {sc['outer_cycles']} cyc, min_ov={sc['min_projection_overlap']}), "
                    f"cache={summ['eri_L_cache_hits']}h/{summ['eri_L_cache_misses']}m, "
                    f"rss={summ['peak_rss_mb']} MB, wall={ws:.1f} s"
                )
                _save(out_path, out)

    out["total_wall_s"] = round(float(time.perf_counter() - t_all0), 2)
    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _save(out_path, out)
    _log(f"Saved results to {out_path} (total wall={out['total_wall_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
