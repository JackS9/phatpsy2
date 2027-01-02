#!/usr/bin/env python3
"""Step B benchmark: NO/Ni4/Ni9(100) with R11 lossless v2 spin-resolved library spectators.

Transitions Ni4/Ni9(100) from legacy frozen atomic-ROHF Ni(3d^10) spectators to:
  - Ni5 (subsurface, z = -3.330473 Bohr): library://Ni_bulk_fcc_single_config_SZ
  - Ni6..Ni13 (lateral surface, z = 0):    library://Ni_surface_100_fcc_SZ
all held fixed_state=True with control.spectator_update='frozen'.

Phases:
  - B1 (Clean slab): clean Ni4/Ni9(100), net_spin=8, CAS(8e,8o), mask_hops=0,
    unrelaxed MC-PDFT (ftPBE, slab_mode='s1', grid=4).
  - B2 (Spin scan at R = 3.0600 Bohr): NO/Ni4/Ni9(100) along TS_DISS_WAYPOINT_BOHR,
    CAS(11e,11o) mask_hops=1, SA(2)-MaskedVB + CMS-PDFT (ftPBE, s1, grid=4),
    scanning net_spin in (9, 7, 5, 3), followed by 1 warm-started SA-CPMCSCF
    analytical gradient + NACME timing on the winning spin sector(s).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import LocalizedVBDriver, build_surface_reaction_vb_specs, run_localized_vb
from tools.generate_no_ni100_diabatic_stretch import build_stretch_geometries
from tools.run_ts_diss_diagnostic import _make_adsorbate_atoms

HARTREE_TO_EV = 27.211386245988
BULK_NI_URI = "library://Ni_bulk_fcc_single_config_SZ"
SURF_NI_URI = "library://Ni_surface_100_fcc_SZ"


def _peak_rss_mb() -> float:
    ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


def _r11_ni4_ni9_geometry(basis: str = "SZ") -> Tuple[List[AtomConfig], List[AtomConfig]]:
    a_nn = 4.71
    h = 0.5 * a_nn
    z2 = -a_nn / math.sqrt(2.0)
    active_ni = [
        AtomConfig(id="Ni1", element="Ni", xyz=[h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni2", element="Ni", xyz=[-h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni3", element="Ni", xyz=[-h, -h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni4", element="Ni", xyz=[h, -h, 0.0], active=True, fixed=True, basis=basis),
    ]
    spec_coords = [
        ("Ni5", [0.0, 0.0, z2], BULK_NI_URI),
        ("Ni6", [3.0 * h, h, 0.0], SURF_NI_URI),
        ("Ni7", [3.0 * h, -h, 0.0], SURF_NI_URI),
        ("Ni8", [-3.0 * h, h, 0.0], SURF_NI_URI),
        ("Ni9", [-3.0 * h, -h, 0.0], SURF_NI_URI),
        ("Ni10", [h, 3.0 * h, 0.0], SURF_NI_URI),
        ("Ni11", [-h, 3.0 * h, 0.0], SURF_NI_URI),
        ("Ni12", [h, -3.0 * h, 0.0], SURF_NI_URI),
        ("Ni13", [-h, -3.0 * h, 0.0], SURF_NI_URI),
    ]
    spectator_ni = [
        AtomConfig(
            id=sid,
            element="Ni",
            xyz=c,
            active=False,
            fixed=True,
            fixed_state=True,
            embedded_state=uri,
            basis=basis,
        )
        for sid, c, uri in spec_coords
    ]
    return active_ni, spectator_ni


def _mulliken_spins(res: Mapping[str, Any], deck: CalculationDeck) -> Dict[str, Any]:
    spins_ao = np.asarray(res["rdm1_ao_spin"], dtype=float)
    S = np.asarray(res["ao_overlap"], dtype=float)
    diff_S = np.diag((spins_ao[0] - spins_ao[1]) @ S)
    bi = res.get("basis_info") or {}
    iatomx = np.asarray(bi.get("iatomx", []), dtype=int)
    per_atom: Dict[str, float] = {}
    tot_ni = 0.0
    for g1 in sorted(set(iatomx.tolist())):
        if 1 <= g1 <= len(deck.geometry):
            ac = deck.geometry[g1 - 1]
            aid = ac.id or f"{ac.element}{g1}"
            idx = np.where(iatomx == g1)[0]
            s_val = float(np.sum(diff_S[idx]))
            per_atom[aid] = round(s_val, 4)
            if ac.element.strip().capitalize() == "Ni":
                tot_ni += s_val
    return {"per_active_atom_spin": per_atom, "total_active_ni_spin": round(tot_ni, 4)}


def _build_clean_r11_deck(*, fci_n_threads: int = 8) -> CalculationDeck:
    a_ni, s_ni = _r11_ni4_ni9_geometry("SZ")
    specs: List[Dict[str, Any]] = []
    for a in a_ni:
        for _ in range(4):
            specs.append({"role": "inactive", "atoms": [a.id]})
        for _ in range(2):
            specs.append({"role": "active", "atoms": [a.id]})
    ctrl = ControlConfig.localized_vb(
        method="masked_vb",
        vb_wavefunction="cas",
        basis="SZ",
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_update="frozen",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        mask_hops=0,
        vb_orbital_specs=specs,
        mc_pdft_functional="ftpbe",
        mc_pdft_slab_mode="s1",
        mc_pdft_grid_level=4,
        max_cycles=150,
        convergence=5.0e-4,
        vb_orbital_grad_tol=5.0e-4,
        fci_n_threads=int(fci_n_threads),
    )
    return CalculationDeck(
        title="Clean Ni4/Ni9(100) R11 Library Spectators (frozen, CAS(8,8), net_spin=8)",
        net_spin=8,
        control=ctrl,
        geometry=a_ni + s_ni,
    )


def _build_no_r11_sa2_deck(
    ads_xyz: Mapping[str, Sequence[float]],
    net_spin: int,
    *,
    fci_n_threads: int = 8,
    max_cycles: int = 120,
    gtol: float = 5.0e-4,
    with_cms_pdft: bool = True,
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
        state_weights=[0.5, 0.5],
        max_cycles=int(max_cycles),
        convergence=float(gtol),
        vb_orbital_grad_tol=float(gtol),
        fci_n_threads=int(fci_n_threads),
        target_spin=int(net_spin),
    )
    if with_cms_pdft:
        ctrl_kwargs.update(
            mc_pdft_functional="ftpbe",
            mc_pdft_ms_method="cms",
            mc_pdft_slab_mode="s1",
            mc_pdft_grid_level=4,
        )
    ctrl = ControlConfig.localized_vb(**ctrl_kwargs)
    return CalculationDeck(
        title=f"NO/Ni4/Ni9(100) R11 SA(2) CAS(11,11) net_spin={net_spin}",
        net_spin=int(net_spin),
        control=ctrl,
        geometry=geom,
    )


def _build_gas_no_deck(*, fci_n_threads: int = 8) -> CalculationDeck:
    """Size-consistent gas-phase NO (^2Pi, CAS(3e,3o), SA(2)+CMS-PDFT ftPBE, grid=4)."""
    geom = [
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis="SZ"),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.1747], active=True, fixed=False, basis="SZ"),
    ]
    # Matches the NO fragment of no_dissociation_cas11_11: 1 N inact + 1 O inact + 2 [N1,O1] inact + 3 [N1,O1] act
    specs: List[Dict[str, Any]] = [
        {"role": "inactive", "atoms": ["N1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
    ]
    ctrl = ControlConfig.localized_vb(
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
        state_weights=[0.5, 0.5],
        mc_pdft_functional="ftpbe",
        mc_pdft_ms_method="cms",
        mc_pdft_grid_level=4,
        max_cycles=150,
        convergence=1.0e-7,
        vb_orbital_grad_tol=1.0e-7,
        fci_n_threads=int(fci_n_threads),
        target_spin=1,
    )
    return CalculationDeck(
        title="Gas NO (^2Pi, SZ/STO-6G, CAS(3e,3o), SA(2)+CMS-PDFT ftPBE)",
        net_spin=1,
        control=ctrl,
        geometry=geom,
    )


def _save_json(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--spin-scan-only", action="store_true")
    parser.add_argument("--anchors", type=str, default="", help="Comma-separated Stage 3 stationary points to spin-scan (skips default B1/B2 R=3.06).")
    parser.add_argument("--with-gas-no", action="store_true", help="Compute gas-phase NO CAS(3,3) SA(2)+CMS-PDFT reference if missing.")
    parser.add_argument("--spins", type=str, default="9,7,5,3")
    parser.add_argument("--fci-threads", type=int, default=8)
    parser.add_argument("--max-cycles", type=int, default=120)
    parser.add_argument("--gtol", type=float, default=5.0e-4)
    parser.add_argument("--skip-grad", action="store_true")
    parser.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "data" / "diagnostics" / "no_ni100_r11_step_b_bench.json"),
    )
    args = parser.parse_args()

    anchor_names = [a.strip() for a in args.anchors.split(",") if a.strip()]
    run_clean = (not args.spin_scan_only) and (not anchor_names)
    run_spin = (not args.clean_only) and (not anchor_names)
    spins = [int(s.strip()) for s in args.spins.split(",") if s.strip()]
    out_path = Path(args.out)

    t_all0 = time.perf_counter()
    geoms = build_stretch_geometries()
    pt2 = geoms[2]  # R = 3.0600 Bohr

    if out_path.exists() and (anchor_names or args.with_gas_no):
        out: Dict[str, Any] = json.loads(out_path.read_text())
    else:
        out = {
            "schema_version": "1.0",
            "stage": "Track1_StepB_R11_SpinResolved_Spectators",
            "spectators": {"Ni5": BULK_NI_URI, "Ni6..Ni13": SURF_NI_URI, "update": "frozen"},
            "r_no_bohr": float(pt2["r_no_bohr"]),
            "fci_threads": int(args.fci_threads),
            "max_cycles": int(args.max_cycles),
            "gtol": float(args.gtol),
            "dec16_closure_status": "REMAINS_IN_FORCE",
            "clean_slab": None,
            "spin_scan": [],
            "sa_cpmcscf_benchmarks": [],
        }

    if args.with_gas_no and out.get("gas_no") is None:
        print("[gas-NO] Running gas-phase NO (^2Pi, CAS(3,3), SA(2)+CMS-PDFT ftPBE grid=4)...", flush=True)
        t0 = time.perf_counter()
        dk_no = _build_gas_no_deck(fci_n_threads=args.fci_threads)
        res_no = run_localized_vb(dk_no, quiet=True)
        dt_no = time.perf_counter() - t0
        ms_no = res_no["ms_pdft"]
        cas_no = list(ms_no["cas_root_energies_ha"])
        out["gas_no"] = {
            "net_spin": 1,
            "r_no_bohr": 2.1747,
            "n_determinants": res_no.get("n_determinants"),
            "converged": bool(res_no.get("converged", False)),
            "stop_reason": str(res_no.get("stop_reason", "")),
            "grad_norm": float(res_no.get("optimization_grad_norm", float("nan"))),
            "sa_e_ha": float(res_no["total_energy"]),
            "cas_root_energies_ha": cas_no,
            "cas_gap_ev": float((cas_no[1] - cas_no[0]) * HARTREE_TO_EV),
            "cms_e_sa_ha": float(ms_no["sa_energy_ha"]),
            "cms_e0_ha": float(ms_no["root_energies_ha"][0]),
            "cms_e1_ha": float(ms_no["root_energies_ha"][1]),
            "cms_gap_ev": float(ms_no["excitation_energies_ev"][1]),
            "diabatize_converged": bool(ms_no["diabatize_converged"]),
            "wall_time_s": float(dt_no),
        }
        _save_json(out_path, out)
        print(
            f"[gas-NO] Done: conv={out['gas_no']['converged']} SA={out['gas_no']['sa_e_ha']:.6f} "
            f"CMS_E0={out['gas_no']['cms_e0_ha']:.6f} gap={out['gas_no']['cms_gap_ev']:.4f}eV t={dt_no:.1f}s",
            flush=True,
        )

    if anchor_names:
        stage3 = json.loads((REPO_ROOT / "data" / "no_ni100_dissociation" / "stage3_no_dissociation_cas11_11.json").read_text())
        spts = stage3["stationary_points"]
        scans_map: Dict[str, Any] = out.setdefault("anchor_spin_scans", {})
        for a_name in anchor_names:
            if a_name not in spts:
                raise KeyError(f"Unknown anchor {a_name!r}; available={list(spts.keys())}")
            ads_xyz = spts[a_name]["adsorbate_xyz_bohr"]
            r_no = float(np.linalg.norm(np.asarray(ads_xyz["O1"], dtype=float) - np.asarray(ads_xyz["N1"], dtype=float)))
            a_rec = scans_map.setdefault(a_name, {"r_no_bohr": r_no, "adsorbate_xyz_bohr": ads_xyz, "points": []})
            done_spins = {int(p["net_spin"]) for p in a_rec["points"]}
            for s2 in spins:
                if s2 in done_spins:
                    print(f"[anchor] Skipping {a_name} net_spin={s2} (already in JSON)", flush=True)
                    continue
                print(f"[anchor] Running {a_name} (R={r_no:.4f} Bohr) net_spin={s2} (CAS(11,11), SA(2)+CMS-PDFT)...", flush=True)
                t0 = time.perf_counter()
                dk = _build_no_r11_sa2_deck(
                    ads_xyz,
                    s2,
                    fci_n_threads=args.fci_threads,
                    max_cycles=args.max_cycles,
                    gtol=args.gtol,
                    with_cms_pdft=True,
                )
                res = run_localized_vb(dk, quiet=True)
                dt = time.perf_counter() - t0
                emb_d = res.get("embedding_diagnostics") or {}
                if emb_d.get("spin_resolved_spectators") is not True:
                    raise RuntimeError(f"Expected spin_resolved_spectators=True for {a_name} net_spin={s2}, got {emb_d!r}")
                ms = res["ms_pdft"]
                sp = _mulliken_spins(res, dk)
                cas_es = list(ms["cas_root_energies_ha"])
                row = {
                    "net_spin": int(s2),
                    "n_determinants": res.get("n_determinants"),
                    "converged": bool(res.get("converged", False)),
                    "stop_reason": str(res.get("stop_reason", "")),
                    "grad_norm": float(res.get("optimization_grad_norm", float("nan"))),
                    "sa_e_ha": float(res["total_energy"]),
                    "virial_ratio": float(res.get("virial_ratio", float("nan"))),
                    "cas_root_energies_ha": cas_es,
                    "cas_gap_ev": float((cas_es[1] - cas_es[0]) * HARTREE_TO_EV),
                    "cms_e_sa_ha": float(ms["sa_energy_ha"]),
                    "cms_e0_ha": float(ms["root_energies_ha"][0]),
                    "cms_e1_ha": float(ms["root_energies_ha"][1]),
                    "cms_gap_ev": float(ms["excitation_energies_ev"][1]),
                    "heff_pdft_ha": ms["heff_pdft_ha"],
                    "diabatize_converged": bool(ms["diabatize_converged"]),
                    "diabatize_grad_norm": float(ms["diabatize_grad_norm"]),
                    "spin_resolved_spectators": bool(emb_d.get("spin_resolved_spectators", False)),
                    "active_spins": sp,
                    "wall_time_s": float(dt),
                    "peak_rss_mb": _peak_rss_mb(),
                }
                a_rec["points"].append(row)
                a_rec["points"].sort(key=lambda r: -int(r["net_spin"]))
                _save_json(out_path, out)
                print(
                    f"[anchor] Done {a_name} net_spin={s2} dets={row['n_determinants']} conv={row['converged']} "
                    f"g={row['grad_norm']:.2e} SA={row['sa_e_ha']:.6f} CMS_E0={row['cms_e0_ha']:.6f} "
                    f"gap={row['cms_gap_ev']:.4f}eV diab={row['diabatize_converged']} "
                    f"spins={sp['per_active_atom_spin']} t={dt:.1f}s rss={row['peak_rss_mb']:.0f}MB",
                    flush=True,
                )
        print(f"Updated {out_path} ({time.perf_counter() - t_all0:.2f}s elapsed this run)", flush=True)
        return

    if run_clean:
        print("[B1] Running clean Ni4/Ni9(100) R11 slab (net_spin=8, CAS(8,8), ftPBE s1 grid=4)...", flush=True)
        t0 = time.perf_counter()
        dk_cl = _build_clean_r11_deck(fci_n_threads=args.fci_threads)
        res_cl = run_localized_vb(dk_cl, quiet=True)
        dt_cl = time.perf_counter() - t0
        emb_d = res_cl.get("embedding_diagnostics") or {}
        if emb_d.get("spin_resolved_spectators") is not True:
            raise RuntimeError(f"Expected spin_resolved_spectators=True on clean slab, got {emb_d!r}")
        mc_cl = res_cl.get("mc_pdft") or {}
        sp_cl = _mulliken_spins(res_cl, dk_cl)
        out["clean_slab"] = {
            "net_spin": 8,
            "n_determinants": res_cl.get("n_determinants"),
            "converged": bool(res_cl.get("converged", False)),
            "stop_reason": str(res_cl.get("stop_reason", "")),
            "grad_norm": float(res_cl.get("optimization_grad_norm", float("nan"))),
            "total_energy_ha": float(res_cl["total_energy"]),
            "virial_ratio": float(res_cl.get("virial_ratio", float("nan"))),
            "mc_pdft_energy_ha": float(mc_cl["energy_ha"]) if "energy_ha" in mc_cl else None,
            "spin_resolved_spectators": bool(emb_d.get("spin_resolved_spectators", False)),
            "spectator_spins": sp_cl,
            "wall_time_s": float(dt_cl),
            "peak_rss_mb": _peak_rss_mb(),
        }
        out["wall_time_s"] = float(time.perf_counter() - t_all0)
        _save_json(out_path, out)
        print(
            f"[B1] Done clean slab: conv={out['clean_slab']['converged']} E={out['clean_slab']['total_energy_ha']:.6f} "
            f"-V/T={out['clean_slab']['virial_ratio']:.5f} MC-PDFT={out['clean_slab']['mc_pdft_energy_ha']:.6f} "
            f"Ni_spins={sp_cl['per_active_atom_spin']} t={dt_cl:.1f}s rss={out['clean_slab']['peak_rss_mb']:.0f}MB",
            flush=True,
        )

    warm_by_spin: Dict[int, List[np.ndarray]] = {}
    if run_spin:
        for s2 in spins:
            print(f"[B2] Running NO/Ni4/Ni9 R11 R=3.0600 Bohr net_spin={s2} (CAS(11,11), SA(2)+CMS-PDFT)...", flush=True)
            t0 = time.perf_counter()
            dk = _build_no_r11_sa2_deck(
                pt2["adsorbate_xyz_bohr"],
                s2,
                fci_n_threads=args.fci_threads,
                max_cycles=args.max_cycles,
                gtol=args.gtol,
                with_cms_pdft=True,
            )
            res = run_localized_vb(dk, quiet=True)
            dt = time.perf_counter() - t0
            emb_d = res.get("embedding_diagnostics") or {}
            if emb_d.get("spin_resolved_spectators") is not True:
                raise RuntimeError(f"Expected spin_resolved_spectators=True for net_spin={s2}, got {emb_d!r}")
            ms = res["ms_pdft"]
            sp = _mulliken_spins(res, dk)
            orbs = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
            if orbs is not None:
                warm_by_spin[s2] = [np.asarray(v, dtype=float).copy() for v in orbs]
            cas_es = list(ms["cas_root_energies_ha"])
            row = {
                "net_spin": int(s2),
                "n_determinants": res.get("n_determinants"),
                "converged": bool(res.get("converged", False)),
                "stop_reason": str(res.get("stop_reason", "")),
                "grad_norm": float(res.get("optimization_grad_norm", float("nan"))),
                "sa_e_ha": float(res["total_energy"]),
                "virial_ratio": float(res.get("virial_ratio", float("nan"))),
                "cas_root_energies_ha": cas_es,
                "cas_gap_ev": float((cas_es[1] - cas_es[0]) * HARTREE_TO_EV),
                "cms_e_sa_ha": float(ms["sa_energy_ha"]),
                "cms_e0_ha": float(ms["root_energies_ha"][0]),
                "cms_e1_ha": float(ms["root_energies_ha"][1]),
                "cms_gap_ev": float(ms["excitation_energies_ev"][1]),
                "heff_pdft_ha": ms["heff_pdft_ha"],
                "diabatize_converged": bool(ms["diabatize_converged"]),
                "diabatize_grad_norm": float(ms["diabatize_grad_norm"]),
                "spin_resolved_spectators": bool(emb_d.get("spin_resolved_spectators", False)),
                "active_spins": sp,
                "wall_time_s": float(dt),
                "peak_rss_mb": _peak_rss_mb(),
            }
            out["spin_scan"].append(row)
            out["wall_time_s"] = float(time.perf_counter() - t_all0)
            _save_json(out_path, out)
            print(
                f"[B2] Done net_spin={s2} dets={row['n_determinants']} conv={row['converged']} "
                f"g={row['grad_norm']:.2e} SA={row['sa_e_ha']:.6f} CMS_E0={row['cms_e0_ha']:.6f} "
                f"gap={row['cms_gap_ev']:.4f}eV -V/T={row['virial_ratio']:.5f} "
                f"spins={sp['per_active_atom_spin']} t={dt:.1f}s rss={row['peak_rss_mb']:.0f}MB",
                flush=True,
            )

        if not args.skip_grad and out["spin_scan"]:
            win_cms = min(out["spin_scan"], key=lambda r: float(r["cms_e0_ha"]))
            win_sa = min(out["spin_scan"], key=lambda r: float(r["sa_e_ha"]))
            targets = [int(win_cms["net_spin"])]
            if int(win_sa["net_spin"]) not in targets:
                targets.append(int(win_sa["net_spin"]))
            drv = LocalizedVBDriver(quiet=True)
            for s2_w in targets:
                print(f"[B2-grad] Timing SA-CPMCSCF gradient + NACME for winning net_spin={s2_w}...", flush=True)
                t0 = time.perf_counter()
                dk_g = _build_no_r11_sa2_deck(
                    pt2["adsorbate_xyz_bohr"],
                    s2_w,
                    fci_n_threads=args.fci_threads,
                    max_cycles=args.max_cycles,
                    gtol=args.gtol,
                    with_cms_pdft=False,
                )
                gout = drv.sa_root_gradients_and_nacme(
                    dk_g,
                    roots=(0, 1),
                    compute_nacme=True,
                    warm_orbitals=warm_by_spin.get(s2_w),
                    cpmcscf_rtol=1.0e-9,
                    cpmcscf_maxiter=400,
                )
                dt_g = time.perf_counter() - t0
                # Adsorbate N1, O1 are indices 4, 5 in geometry
                g_sa = np.asarray(gout["sa_gradient"], dtype=float)
                g_r0 = np.asarray(gout["root_gradients"][0], dtype=float)
                g_r1 = np.asarray(gout["root_gradients"][1], dtype=float)
                h01 = np.asarray(gout["interstate_couplings"].get((0, 1), np.zeros_like(g_sa)), dtype=float)
                diags = gout["cpmcscf_diagnostics"]
                g_rec = {
                    "net_spin": int(s2_w),
                    "sa_energy_ha": float(gout["sa_energy_ha"]),
                    "root_energies_ha": [float(v) for v in gout["root_energies_ha"]],
                    "sa_grad_norm_ads": float(np.linalg.norm(g_sa[4:6])),
                    "root0_grad_norm_ads": float(np.linalg.norm(g_r0[4:6])),
                    "root1_grad_norm_ads": float(np.linalg.norm(g_r1[4:6])),
                    "h01_norm_ads": float(np.linalg.norm(h01[4:6])),
                    "cpmcscf_diagnostics": diags,
                    "cpmcscf_all_converged": all(bool(v.get("converged", False)) for v in diags.values()),
                    "grad_wall_time_s": float(dt_g),
                    "peak_rss_mb": _peak_rss_mb(),
                }
                out["sa_cpmcscf_benchmarks"].append(g_rec)
                out["wall_time_s"] = float(time.perf_counter() - t_all0)
                _save_json(out_path, out)
                print(
                    f"[B2-grad] Done net_spin={s2_w}: all_conv={g_rec['cpmcscf_all_converged']} "
                    f"|g_sa_ads|={g_rec['sa_grad_norm_ads']:.3e} |g_r0_ads|={g_rec['root0_grad_norm_ads']:.3e} "
                    f"|g_r1_ads|={g_rec['root1_grad_norm_ads']:.3e} |h01_ads|={g_rec['h01_norm_ads']:.3e} "
                    f"t={dt_g:.1f}s rss={g_rec['peak_rss_mb']:.0f}MB",
                    flush=True,
                )

    out["wall_time_s"] = float(time.perf_counter() - t_all0)
    _save_json(out_path, out)
    print(f"Wrote {out_path} in {out['wall_time_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
