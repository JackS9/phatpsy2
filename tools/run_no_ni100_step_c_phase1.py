#!/usr/bin/env python3
"""Track 1 Step C — Phase C1: NO/Ni4/Ni9(100) R11 size-consistent E_ads & SS/R9b spin resolution.

100% local execution ($0 GCP). Keeps Dec 16 NO/Ni(100) closure in force.
Checkpoints after every single point into data/diagnostics/no_ni100_r11_step_c_phase1.json.

Parts:
  - C1.1: Size-consistent clean R11 Ni4/Ni9(100) slab with mask_hops=1 (net_spin=8, CAS(8,8),
          unrelaxed MC-PDFT + R9b OO-MC-PDFT, ftPBE, s1, grid=4) + SS gas-phase NO (^2Pi, CAS(3,3)).
  - C1.2: Single-state (SS) CAS(11,11) + unrelaxed MC-PDFT (ftPBE, s1, grid=4, mask_hops=1) across
          the 3 R11 anchors (NO_eta2_precursor, Probe_3_ridge 3.0600, N_hollow_O_bridge) on
          net_spin in {9, 7, 5} (plus net_spin=3 on both endpoints).
  - C1.3: R9b spin-resolved OO-MC-PDFT (ftPBE, s1, grid=4, mask_hops=1, max_iter=15) across the
          3 R11 anchors on net_spin in {9, 7} (and net_spin=5 if s=7 on NO_eta2_precursor <= 240s).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import build_surface_reaction_vb_specs, run_localized_vb
from tools.generate_no_ni100_diabatic_stretch import build_stretch_geometries
from tools.run_no_ni100_r11_benchmark import (
    BULK_NI_URI,
    HARTREE_TO_EV,
    SURF_NI_URI,
    _mulliken_spins,
    _peak_rss_mb,
    _r11_ni4_ni9_geometry,
)
from tools.run_ts_diss_diagnostic import _make_adsorbate_atoms

DEFAULT_OUT = REPO_ROOT / "data" / "diagnostics" / "no_ni100_r11_step_c_phase1.json"
STEP_B_JSON = REPO_ROOT / "data" / "diagnostics" / "no_ni100_r11_step_b_bench.json"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _save_checkpoint(out_path: Path, payload: Dict[str, Any]) -> None:
    payload["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    payload["peak_rss_mb"] = round(_peak_rss_mb(), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)


def _build_clean_r11_hop1_deck(*, optimize_oo: bool = False, oo_max_iter: int = 15, fci_n_threads: int = 8) -> CalculationDeck:
    a_ni, s_ni = _r11_ni4_ni9_geometry("SZ")
    specs: List[Dict[str, Any]] = []
    for a in a_ni:
        for _ in range(4):
            specs.append({"role": "inactive", "atoms": [a.id]})
        for _ in range(2):
            specs.append({"role": "active", "atoms": [a.id]})
    ctrl_kwargs: Dict[str, Any] = dict(
        method="masked_vb",
        vb_wavefunction="cas",
        basis="SZ",
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_update="frozen",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        mask_hops=1,
        vb_orbital_specs=specs,
        mc_pdft_functional="ftpbe",
        mc_pdft_slab_mode="s1",
        mc_pdft_grid_level=4,
        max_cycles=150,
        convergence=5.0e-4,
        vb_orbital_grad_tol=5.0e-4,
        fci_n_threads=int(fci_n_threads),
    )
    if optimize_oo:
        ctrl_kwargs.update(
            mc_pdft_optimize_orbitals=True,
            mc_pdft_opt_max_iter=int(oo_max_iter),
            mc_pdft_opt_gtol=1.0e-4,
        )
    return CalculationDeck(
        title=f"Clean Ni4/Ni9(100) R11 mask_hops=1 ({'R9b OO' if optimize_oo else 'SS'})",
        net_spin=8,
        control=ControlConfig.localized_vb(**ctrl_kwargs),
        geometry=a_ni + s_ni,
    )


def _build_gas_no_ss_deck(*, optimize_oo: bool = False, oo_max_iter: int = 15, fci_n_threads: int = 8) -> CalculationDeck:
    geom = [
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis="SZ"),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.1747], active=True, fixed=False, basis="SZ"),
    ]
    specs: List[Dict[str, Any]] = [
        {"role": "inactive", "atoms": ["N1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
    ]
    ctrl_kwargs: Dict[str, Any] = dict(
        method="masked_vb",
        vb_wavefunction="cas",
        basis="SZ",
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        mask_hops=0,
        vb_orbital_specs=specs,
        mc_pdft_functional="ftpbe",
        mc_pdft_grid_level=4,
        max_cycles=150,
        convergence=1.0e-7,
        vb_orbital_grad_tol=1.0e-7,
        fci_n_threads=int(fci_n_threads),
        target_spin=1,
    )
    if optimize_oo:
        ctrl_kwargs.update(
            mc_pdft_optimize_orbitals=True,
            mc_pdft_opt_max_iter=int(oo_max_iter),
            mc_pdft_opt_gtol=1.0e-5,
        )
    return CalculationDeck(
        title=f"Gas NO (^2Pi, SZ/STO-6G, CAS(3e,3o), {'OO-' if optimize_oo else 'SS-'}MC-PDFT)",
        net_spin=1,
        control=ControlConfig.localized_vb(**ctrl_kwargs),
        geometry=geom,
    )


def _build_no_r11_ss_deck(
    ads_xyz: Mapping[str, Sequence[float]],
    net_spin: int,
    *,
    optimize_oo: bool = False,
    oo_max_iter: int = 15,
    fci_n_threads: int = 8,
    max_cycles: int = 120,
    gtol: float = 5.0e-4,
) -> CalculationDeck:
    a_ni, s_ni = _r11_ni4_ni9_geometry("SZ")
    ads_atoms = _make_adsorbate_atoms(ads_xyz)
    for a in ads_atoms:
        a.fixed = False
    geom = a_ni + ads_atoms + s_ni
    vb_specs = build_surface_reaction_vb_specs(geom, "no_dissociation_cas11_11", include_cores=False)
    ctrl_kwargs: Dict[str, Any] = dict(
        method="masked_vb",
        vb_wavefunction="cas",
        basis="SZ",
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_update="frozen",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        mask_hops=1,
        vb_orbital_specs=vb_specs,
        mc_pdft_functional="ftpbe",
        mc_pdft_slab_mode="s1",
        mc_pdft_grid_level=4,
        max_cycles=int(max_cycles),
        convergence=float(gtol),
        vb_orbital_grad_tol=float(gtol),
        fci_n_threads=int(fci_n_threads),
        target_spin=int(net_spin),
    )
    if optimize_oo:
        ctrl_kwargs.update(
            mc_pdft_optimize_orbitals=True,
            mc_pdft_opt_max_iter=int(oo_max_iter),
            mc_pdft_opt_gtol=1.0e-4,
        )
    return CalculationDeck(
        title=f"NO/Ni4/Ni9(100) R11 {'R9b-OO' if optimize_oo else 'SS'} CAS(11,11) net_spin={net_spin}",
        net_spin=int(net_spin),
        control=ControlConfig.localized_vb(**ctrl_kwargs),
        geometry=geom,
    )


def _extract_oo_block(res: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    mc = res.get("mc_pdft") or {}
    oo = mc.get("orbital_optimization")
    if not isinstance(oo, Mapping):
        return None
    tw = oo.get("tail_weights") or mc.get("tail_weights")
    tw_clean = None
    if isinstance(tw, Mapping):
        tw_clean = {
            k: (round(float(v), 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
            for k, v in tw.items()
        }
    e0 = float(oo.get("e_pdft_0_ha", float("nan")))
    ef = float(oo.get("e_pdft_final_ha", float("nan")))
    gn = oo.get("grad_final_norm_l2", oo.get("grad_final_norm_inf"))
    return {
        "oo_converged": bool(oo.get("converged", False)),
        "oo_stop_reason": str(oo.get("stop_reason", "")),
        "oo_grad_norm": float(gn) if gn is not None else None,
        "oo_n_iter": int(oo.get("n_iter", 0)),
        "e_pdft_0_ha": round(e0, 8),
        "e_pdft_final_ha": round(ef, 8),
        "delta_oo_mha": round((ef - e0) * 1000.0, 4),
        "tail_weights": tw_clean,
    }


def _load_anchors(step_b: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    a_scans = step_b["anchor_spin_scans"]
    pt2 = build_stretch_geometries()[2]
    return {
        "NO_desorbed_z15": {
            "r_no_bohr": 2.1747,
            "adsorbate_xyz_bohr": {
                "N1": [0.0, 0.0, 15.0],
                "O1": [0.0, 0.0, 17.1747],
            },
            "spins_ss": [9, 7, 5],
            "spins_oo": [9, 7],
        },
        "NO_eta2_precursor": {
            "r_no_bohr": round(float(a_scans["NO_eta2_precursor"]["r_no_bohr"]), 4),
            "adsorbate_xyz_bohr": a_scans["NO_eta2_precursor"]["adsorbate_xyz_bohr"],
            "spins_ss": [9, 7, 5],
            "spins_oo": [9, 7],
        },
        "Probe_3_ridge": {
            "r_no_bohr": round(float(step_b["r_no_bohr"]), 4),
            "adsorbate_xyz_bohr": pt2["adsorbate_xyz_bohr"],
            "spins_ss": [9, 7, 5],
            "spins_oo": [9, 7],
        },
        "N_hollow_O_bridge": {
            "r_no_bohr": round(float(a_scans["N_hollow_O_bridge"]["r_no_bohr"]), 4),
            "adsorbate_xyz_bohr": a_scans["N_hollow_O_bridge"]["adsorbate_xyz_bohr"],
            "spins_ss": [9, 7, 5],
            "spins_oo": [9, 7],
        },
    }


def _build_summary(payload: Mapping[str, Any], step_b: Mapping[str, Any]) -> Dict[str, Any]:
    cl_hop1 = payload["clean_slab_hop1"]
    g_no = payload["gas_no_ss"]
    e_cl_cas = float(cl_hop1["unrelaxed"]["cas_e_ha"])
    e_cl_mc = float(cl_hop1["unrelaxed"]["mc_pdft_e_ha"])
    e_cl_oo = float(cl_hop1["r9b_oo"]["oo"]["e_pdft_final_ha"])
    e_no_cas = float(g_no["unrelaxed"]["cas_e_ha"])
    e_no_mc = float(g_no["unrelaxed"]["mc_pdft_e_ha"])
    e_no_oo = float(g_no["oo"]["oo"]["e_pdft_final_ha"])

    # Clean slab mask_hops=0 -> 1 shift
    e_cl0_cas = float(step_b["clean_slab"]["total_energy_ha"])
    e_cl0_mc = float(step_b["clean_slab"]["mc_pdft_energy_ha"])
    shift = {
        "cas_hop1_minus_hop0_ha": round(e_cl_cas - e_cl0_cas, 6),
        "cas_hop1_minus_hop0_ev": round((e_cl_cas - e_cl0_cas) * HARTREE_TO_EV, 4),
        "mcpdft_hop1_minus_hop0_ha": round(e_cl_mc - e_cl0_mc, 6),
        "mcpdft_hop1_minus_hop0_ev": round((e_cl_mc - e_cl0_mc) * HARTREE_TO_EV, 4),
        "r9b_oo_minus_unrelaxed_hop1_mha": round((e_cl_oo - e_cl_mc) * 1000.0, 4),
    }

    # Size-consistent E_ads(NO) for SS-CAS, SS-MC-PDFT, R9b OO-MC-PDFT, and Step B SA(2)/CMS
    e_ads_table: Dict[str, Any] = {}
    ss_map = payload.get("ss_anchors", {})
    oo_map = payload.get("r9b_oo_anchors", {})
    for a_name in ("NO_eta2_precursor", "Probe_3_ridge", "N_hollow_O_bridge"):
        a_out: Dict[str, Any] = {"ss": {}, "r9b_oo": {}}
        for s_str, rec in ss_map.get(a_name, {}).items():
            a_out["ss"][s_str] = {
                "e_ads_cas_ev": round((rec["cas_e_ha"] - e_cl_cas - e_no_cas) * HARTREE_TO_EV, 4),
                "e_ads_mcpdft_ev": round((rec["mc_pdft_e_ha"] - e_cl_mc - e_no_mc) * HARTREE_TO_EV, 4),
            }
        for s_str, rec in oo_map.get(a_name, {}).items():
            oo_f = rec["oo"]["e_pdft_final_ha"]
            a_out["r9b_oo"][s_str] = {
                "e_ads_oo_mcpdft_ev": round((oo_f - e_cl_oo - e_no_oo) * HARTREE_TO_EV, 4),
            }
        e_ads_table[a_name] = a_out

    # Step B SA(2)/CMS E_ads recomputed against mask_hops=1 clean slab (to show hop-mismatch impact)
    e_no_cms0 = float(step_b["gas_no"]["cms_e0_ha"])
    e_no_sa0 = float(step_b["gas_no"]["cas_root_energies_ha"][0])
    step_b_recomputed: Dict[str, Any] = {}
    for a_name, pts in (
        ("NO_eta2_precursor", step_b["anchor_spin_scans"]["NO_eta2_precursor"]["points"]),
        ("Probe_3_ridge", step_b["spin_scan"]),
        ("N_hollow_O_bridge", step_b["anchor_spin_scans"]["N_hollow_O_bridge"]["points"]),
    ):
        step_b_recomputed[a_name] = {
            str(p["net_spin"]): {
                "e_ads_sa_r0_vs_hop1_clean_ev": round((p["cas_root_energies_ha"][0] - e_cl_cas - e_no_sa0) * HARTREE_TO_EV, 4),
                "e_ads_cms_e0_vs_hop1_clean_ev": round((p["cms_e0_ha"] - e_cl_mc - e_no_cms0) * HARTREE_TO_EV, 4),
            }
            for p in pts
        }

    # Reaction energies dE_diss = E(N_hollow_O_bridge) - E(NO_eta2_precursor) and dE_ridge
    de_diss_ss: Dict[str, Any] = {}
    de_ridge_ss: Dict[str, Any] = {}
    eta2_ss = ss_map.get("NO_eta2_precursor", {})
    p3_ss = ss_map.get("Probe_3_ridge", {})
    hol_ss = ss_map.get("N_hollow_O_bridge", {})
    for s_str in ("9", "7", "5", "3"):
        if s_str in eta2_ss and s_str in hol_ss:
            de_diss_ss[s_str] = {
                "cas_ev": round((hol_ss[s_str]["cas_e_ha"] - eta2_ss[s_str]["cas_e_ha"]) * HARTREE_TO_EV, 4),
                "mcpdft_ev": round((hol_ss[s_str]["mc_pdft_e_ha"] - eta2_ss[s_str]["mc_pdft_e_ha"]) * HARTREE_TO_EV, 4),
            }
        if s_str in eta2_ss and s_str in p3_ss:
            de_ridge_ss[s_str] = {
                "cas_ev": round((p3_ss[s_str]["cas_e_ha"] - eta2_ss[s_str]["cas_e_ha"]) * HARTREE_TO_EV, 4),
                "mcpdft_ev": round((p3_ss[s_str]["mc_pdft_e_ha"] - eta2_ss[s_str]["mc_pdft_e_ha"]) * HARTREE_TO_EV, 4),
            }

    de_diss_oo: Dict[str, Any] = {}
    de_ridge_oo: Dict[str, Any] = {}
    eta2_oo = oo_map.get("NO_eta2_precursor", {})
    p3_oo = oo_map.get("Probe_3_ridge", {})
    hol_oo = oo_map.get("N_hollow_O_bridge", {})
    for s_str in ("9", "7", "5"):
        if s_str in eta2_oo and s_str in hol_oo:
            de_diss_oo[s_str] = round(
                (hol_oo[s_str]["oo"]["e_pdft_final_ha"] - eta2_oo[s_str]["oo"]["e_pdft_final_ha"]) * HARTREE_TO_EV,
                4,
            )
        if s_str in eta2_oo and s_str in p3_oo:
            de_ridge_oo[s_str] = round(
                (p3_oo[s_str]["oo"]["e_pdft_final_ha"] - eta2_oo[s_str]["oo"]["e_pdft_final_ha"]) * HARTREE_TO_EV,
                4,
            )

    def _adiabatic_min(d: Mapping[str, Any], key: str) -> Optional[Tuple[str, float]]:
        if not d:
            return None
        best_s = min(d.keys(), key=lambda s: d[s][key])
        return best_s, float(d[best_s][key])

    # Size-consistency check: NO_desorbed_z15 (s=9) vs clean_slab_hop1 (s=8) + gas_no_ss (s=1)
    size_consistency: Dict[str, Any] = {}
    z15_ss = ss_map.get("NO_desorbed_z15", {})
    z15_oo = oo_map.get("NO_desorbed_z15", {})
    if "9" in z15_ss:
        size_consistency["cas_z15_s9_minus_sep_ev"] = round((z15_ss["9"]["cas_e_ha"] - e_cl_cas - e_no_cas) * HARTREE_TO_EV, 4)
        size_consistency["mcpdft_z15_s9_minus_sep_ev"] = round((z15_ss["9"]["mc_pdft_e_ha"] - e_cl_mc - e_no_mc) * HARTREE_TO_EV, 4)
    if "9" in z15_oo:
        size_consistency["r9b_oo_z15_s9_minus_sep_ev"] = round((z15_oo["9"]["oo"]["e_pdft_final_ha"] - e_cl_oo - e_no_oo) * HARTREE_TO_EV, 4)
    if z15_ss:
        e9_cas = z15_ss.get("9", {}).get("cas_e_ha")
        e9_mc = z15_ss.get("9", {}).get("mc_pdft_e_ha")
        size_consistency["z15_spin_splitting_rel_s9_ev"] = {
            s: {
                "cas_ev": round((z15_ss[s]["cas_e_ha"] - e9_cas) * HARTREE_TO_EV, 4) if e9_cas is not None else None,
                "mcpdft_ev": round((z15_ss[s]["mc_pdft_e_ha"] - e9_mc) * HARTREE_TO_EV, 4) if e9_mc is not None else None,
            }
            for s in sorted(z15_ss.keys(), key=int, reverse=True)
        }

    # Supermolecule E_ads(NO, s) = E(anchor, s) - E(NO_desorbed_z15, s)
    e_ads_vs_z15: Dict[str, Any] = {}
    for a_name in ("NO_eta2_precursor", "Probe_3_ridge", "N_hollow_O_bridge"):
        a_z: Dict[str, Any] = {"ss": {}, "r9b_oo": {}}
        for s_str, rec in ss_map.get(a_name, {}).items():
            if s_str in z15_ss:
                a_z["ss"][s_str] = {
                    "e_ads_cas_ev": round((rec["cas_e_ha"] - z15_ss[s_str]["cas_e_ha"]) * HARTREE_TO_EV, 4),
                    "e_ads_mcpdft_ev": round((rec["mc_pdft_e_ha"] - z15_ss[s_str]["mc_pdft_e_ha"]) * HARTREE_TO_EV, 4),
                }
        for s_str, rec in oo_map.get(a_name, {}).items():
            if s_str in z15_oo:
                a_z["r9b_oo"][s_str] = {
                    "e_ads_oo_mcpdft_ev": round((rec["oo"]["e_pdft_final_ha"] - z15_oo[s_str]["oo"]["e_pdft_final_ha"]) * HARTREE_TO_EV, 4),
                }
        e_ads_vs_z15[a_name] = a_z

    return {
        "clean_slab_hop_shift": shift,
        "size_consistency_z15": size_consistency,
        "e_ads_vs_z15_supermol_ev": e_ads_vs_z15,
        "e_ads_size_consistent_ev": e_ads_table,
        "step_b_sa_cms_vs_hop1_clean_ev": step_b_recomputed,
        "de_diss_ss_ev": de_diss_ss,
        "de_ridge_ss_ev": de_ridge_ss,
        "de_diss_r9b_oo_ev": de_diss_oo,
        "de_ridge_r9b_oo_ev": de_ridge_oo,
        "ground_spin_ss_cas": {
            a: _adiabatic_min(ss_map[a], "cas_e_ha") for a in ss_map if ss_map[a]
        },
        "ground_spin_ss_mcpdft": {
            a: _adiabatic_min(ss_map[a], "mc_pdft_e_ha") for a in ss_map if ss_map[a]
        },
        "ground_spin_r9b_oo": {
            a: min(
                ((s, r["oo"]["e_pdft_final_ha"]) for s, r in oo_map[a].items()),
                key=lambda kv: kv[1],
            )
            for a in oo_map
            if oo_map[a]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 Step C Phase C1: R11 size-consistent E_ads & SS/R9b spin resolution.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fci-threads", type=int, default=8)
    args = parser.parse_args()

    t_all = time.perf_counter()
    step_b = json.loads(STEP_B_JSON.read_text(encoding="utf-8"))
    anchors = _load_anchors(step_b)

    if args.resume and args.out.is_file():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        log(f"Resuming from {args.out}")
    else:
        payload = {
            "schema_version": "1.0",
            "stage": "Track1_StepC_PhaseC1_R11_SizeConsistent_SS_R9b",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "spectators": {"Ni5": BULK_NI_URI, "Ni6..Ni13": SURF_NI_URI, "update": "frozen"},
            "functional": "ftpbe",
            "slab_mode": "s1",
            "grid_level": 4,
            "mask_hops": 1,
            "fci_threads": int(args.fci_threads),
            "dec16_closure_status": "REMAINS_IN_FORCE",
            "gcp_cost_usd": 0.0,
        }

    # --- C1.1 Clean slab (mask_hops=1) + SS gas NO ---
    if "clean_slab_hop1" not in payload:
        log("=== C1.1a Clean R11 Ni4/Ni9(100) slab (mask_hops=1, s=8, unrelaxed MC-PDFT) ===")
        t0 = time.perf_counter()
        dk_cl = _build_clean_r11_hop1_deck(optimize_oo=False, fci_n_threads=args.fci_threads)
        res_cl = run_localized_vb(dk_cl, quiet=True)
        e_cl_cas = float(res_cl["total_energy"])
        e_cl_mc = float(res_cl["mc_pdft"]["energy_ha"])
        unrel = {
            "converged": bool(res_cl.get("converged", False)),
            "stop_reason": str(res_cl.get("stop_reason", "")),
            "grad_norm": float(res_cl.get("optimization_grad_norm", float("nan"))),
            "cas_e_ha": round(e_cl_cas, 8),
            "mc_pdft_e_ha": round(e_cl_mc, 8),
            "active_spins": _mulliken_spins(res_cl, dk_cl),
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
        warm_cl = res_cl.get("localized_orbitals_embedded")
        log(f"  clean hop1 unrel: conv={unrel['converged']} CAS={e_cl_cas:.6f} MC-PDFT={e_cl_mc:.6f} ({unrel['wall_time_s']:.1f}s)")

        log("=== C1.1b Clean R11 Ni4/Ni9(100) slab (mask_hops=1, s=8, R9b OO-MC-PDFT) ===")
        t1 = time.perf_counter()
        dk_cl_oo = _build_clean_r11_hop1_deck(optimize_oo=True, oo_max_iter=15, fci_n_threads=args.fci_threads)
        res_cl_oo = run_localized_vb(dk_cl_oo, quiet=True, warm_orbitals=warm_cl)
        oo_cl = _extract_oo_block(res_cl_oo)
        log(f"  clean hop1 R9b OO: {oo_cl} ({time.perf_counter()-t1:.1f}s)")
        payload["clean_slab_hop1"] = {
            "net_spin": 8,
            "mask_hops": 1,
            "unrelaxed": unrel,
            "r9b_oo": {
                "cas_e_ha": round(float(res_cl_oo["total_energy"]), 8),
                "oo": oo_cl,
                "wall_time_s": round(time.perf_counter() - t1, 2),
            },
        }
        _save_checkpoint(args.out, payload)

    if "gas_no_ss" not in payload:
        log("=== C1.1c Gas-phase NO (^2Pi, SS CAS(3,3), unrelaxed & OO-MC-PDFT) ===")
        t0 = time.perf_counter()
        dk_no = _build_gas_no_ss_deck(optimize_oo=False, fci_n_threads=args.fci_threads)
        res_no = run_localized_vb(dk_no, quiet=True)
        dk_no_oo = _build_gas_no_ss_deck(optimize_oo=True, oo_max_iter=15, fci_n_threads=args.fci_threads)
        res_no_oo = run_localized_vb(dk_no_oo, quiet=True)
        payload["gas_no_ss"] = {
            "net_spin": 1,
            "r_no_bohr": 2.1747,
            "unrelaxed": {
                "converged": bool(res_no.get("converged", False)),
                "cas_e_ha": round(float(res_no["total_energy"]), 8),
                "mc_pdft_e_ha": round(float(res_no["mc_pdft"]["energy_ha"]), 8),
            },
            "oo": {
                "cas_e_ha": round(float(res_no_oo["total_energy"]), 8),
                "oo": _extract_oo_block(res_no_oo),
            },
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
        log(f"  gas NO SS: CAS={payload['gas_no_ss']['unrelaxed']['cas_e_ha']:.6f} MC-PDFT={payload['gas_no_ss']['unrelaxed']['mc_pdft_e_ha']:.6f} OO={payload['gas_no_ss']['oo']['oo']['e_pdft_final_ha']:.6f}")
        _save_checkpoint(args.out, payload)

    # --- C1.2 Single-state CAS(11,11) + unrelaxed MC-PDFT ---
    ss_all: Dict[str, Dict[str, Any]] = payload.setdefault("ss_anchors", {})
    warm_ss: Dict[Tuple[str, int], Any] = {}
    for a_name, cfg in anchors.items():
        a_dict = ss_all.setdefault(a_name, {})
        for s2 in cfg["spins_ss"]:
            if str(s2) in a_dict:
                log(f"[C1.2] Skipping {a_name} s={s2} (checkpointed)")
                continue
            log(f"[C1.2] SS CAS(11,11)+MC-PDFT: {a_name} (R={cfg['r_no_bohr']:.4f}) net_spin={s2}")
            t0 = time.perf_counter()
            dk = _build_no_r11_ss_deck(cfg["adsorbate_xyz_bohr"], s2, optimize_oo=False, fci_n_threads=args.fci_threads)
            res = run_localized_vb(dk, quiet=True)
            dt_s = time.perf_counter() - t0
            emb_d = res.get("embedding_diagnostics") or {}
            if emb_d.get("spin_resolved_spectators") is not True:
                raise RuntimeError(f"Expected spin_resolved_spectators=True for {a_name} s={s2}, got {emb_d!r}")
            sp = _mulliken_spins(res, dk)
            orbs = res.get("localized_orbitals_embedded")
            if orbs is not None:
                warm_ss[(a_name, s2)] = [np.asarray(v, dtype=float).copy() for v in orbs]
            rec = {
                "net_spin": int(s2),
                "n_determinants": res.get("n_determinants"),
                "converged": bool(res.get("converged", False)),
                "stop_reason": str(res.get("stop_reason", "")),
                "grad_norm": float(res.get("optimization_grad_norm", float("nan"))),
                "cas_e_ha": round(float(res["total_energy"]), 8),
                "mc_pdft_e_ha": round(float(res["mc_pdft"]["energy_ha"]), 8),
                "active_spins": sp,
                "wall_time_s": round(dt_s, 2),
                "peak_rss_mb": round(_peak_rss_mb(), 2),
            }
            a_dict[str(s2)] = rec
            log(
                f"  -> conv={rec['converged']} CAS={rec['cas_e_ha']:.6f} MC-PDFT={rec['mc_pdft_e_ha']:.6f} "
                f"Ni={sp['total_active_ni_spin']} ({dt_s:.1f}s)"
            )
            _save_checkpoint(args.out, payload)

    # --- C1.3 R9b spin-resolved OO-MC-PDFT ---
    oo_all: Dict[str, Dict[str, Any]] = payload.setdefault("r9b_oo_anchors", {})
    s7_eta2_wall: Optional[float] = None
    for a_name, cfg in anchors.items():
        a_dict = oo_all.setdefault(a_name, {})
        for s2 in cfg["spins_oo"]:
            if str(s2) in a_dict:
                log(f"[C1.3] Skipping R9b OO {a_name} s={s2} (checkpointed)")
                if a_name == "NO_eta2_precursor" and s2 == 7:
                    s7_eta2_wall = float(a_dict[str(s2)]["wall_time_s"])
                continue
            log(f"[C1.3] R9b OO-MC-PDFT: {a_name} (R={cfg['r_no_bohr']:.4f}) net_spin={s2}")
            t0 = time.perf_counter()
            dk = _build_no_r11_ss_deck(cfg["adsorbate_xyz_bohr"], s2, optimize_oo=True, oo_max_iter=15, fci_n_threads=args.fci_threads)
            res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_ss.get((a_name, s2)))
            dt_s = time.perf_counter() - t0
            oo_blk = _extract_oo_block(res)
            rec = {
                "net_spin": int(s2),
                "n_determinants": res.get("n_determinants"),
                "cas_converged": bool(res.get("converged", False)),
                "cas_e_ha": round(float(res["total_energy"]), 8),
                "oo": oo_blk,
                "active_spins": _mulliken_spins(res, dk),
                "wall_time_s": round(dt_s, 2),
                "peak_rss_mb": round(_peak_rss_mb(), 2),
            }
            a_dict[str(s2)] = rec
            if a_name == "NO_eta2_precursor" and s2 == 7:
                s7_eta2_wall = dt_s
            log(
                f"  -> OO conv={oo_blk['oo_converged']} ({oo_blk['oo_stop_reason']}, {oo_blk['oo_n_iter']} it) "
                f"E0={oo_blk['e_pdft_0_ha']:.6f} -> Ef={oo_blk['e_pdft_final_ha']:.6f} "
                f"({oo_blk['delta_oo_mha']:+.2f} mHa) ({dt_s:.1f}s)"
            )
            _save_checkpoint(args.out, payload)

    # Conditionally run s=5 R9b OO-MC-PDFT if s=7 on NO_eta2_precursor <= 240s
    if s7_eta2_wall is not None and s7_eta2_wall <= 240.0:
        log(f"[C1.3] s=7 NO_eta2_precursor wall {s7_eta2_wall:.1f}s <= 240s; running net_spin=5 R9b OO-MC-PDFT!")
        for a_name, cfg in anchors.items():
            a_dict = oo_all.setdefault(a_name, {})
            if "5" in a_dict:
                continue
            t0 = time.perf_counter()
            dk = _build_no_r11_ss_deck(cfg["adsorbate_xyz_bohr"], 5, optimize_oo=True, oo_max_iter=15, fci_n_threads=args.fci_threads)
            res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_ss.get((a_name, 5)))
            dt_s = time.perf_counter() - t0
            oo_blk = _extract_oo_block(res)
            a_dict["5"] = {
                "net_spin": 5,
                "n_determinants": res.get("n_determinants"),
                "cas_converged": bool(res.get("converged", False)),
                "cas_e_ha": round(float(res["total_energy"]), 8),
                "oo": oo_blk,
                "active_spins": _mulliken_spins(res, dk),
                "wall_time_s": round(dt_s, 2),
                "peak_rss_mb": round(_peak_rss_mb(), 2),
            }
            log(
                f"  [s=5 {a_name}] OO conv={oo_blk['oo_converged']} ({oo_blk['oo_stop_reason']}, {oo_blk['oo_n_iter']} it) "
                f"Ef={oo_blk['e_pdft_final_ha']:.6f} ({oo_blk['delta_oo_mha']:+.2f} mHa) ({dt_s:.1f}s)"
            )
            _save_checkpoint(args.out, payload)
    else:
        payload["s5_r9b_oo_skipped_reason"] = f"s7_eta2_wall_s={s7_eta2_wall} > 240.0s"
        log(f"[C1.3] Skipping s=5 R9b OO-MC-PDFT ({payload['s5_r9b_oo_skipped_reason']})")

    payload["summary"] = _build_summary(payload, step_b)
    payload["total_wall_time_s"] = round(float(payload.get("total_wall_time_s", 0.0)) + (time.perf_counter() - t_all), 2)
    payload["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    _save_checkpoint(args.out, payload)
    log(f"=== Phase C1 complete: {args.out} ({payload['total_wall_time_s']:.1f}s) ===")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
