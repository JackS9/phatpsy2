#!/usr/bin/env python3
"""Stage M3 (SA-CASSCF Phase A) diagnostic crossing scans.

Runs and records:
1. LiF SA(2)-CAS(2,2) avoided-crossing curve (R = 1.6..7.0 A, SZ/STO-6G) vs PySCF oracle.
2. EO -> AA TS1 C1-O1 stretch (4.20..4.65 Bohr, SZ/STO-6G) with SA(2).
3. NO/Ni2 TS_diss 6-point ridge scan (data/diagnostics/ts_diss_diagnostic.json geometries,
   SZ/STO-6G, net_spin=3) with SA(2).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb

ANG_TO_BOHR = 1.8897261254578281
HARTREE_TO_EV = 27.211386245988


def _make_lif_sa2_deck(r_ang: float) -> CalculationDeck:
    r_bohr = float(r_ang) * ANG_TO_BOHR
    specs = [{"role": "inactive", "atoms": ["Li1", "F1"]} for _ in range(5)]
    specs += [{"role": "active", "atoms": ["Li1", "F1"]} for _ in range(2)]
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="delocalized",
        vb_wavefunction="cas",
        core_embedding="all_electron",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=specs,
        state_weights=[0.5, 0.5],
        max_cycles=300,
        convergence=1.0e-9,
    )
    return CalculationDeck(
        geometry=[
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, r_bohr], active=True),
        ],
        net_spin=0,
        control=ctrl,
    )


def main() -> None:
    t0 = time.perf_counter()
    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "M3_SA_CASSCF_Phase_A",
        "weights": [0.5, 0.5],
        "basis": "SZ/STO-6G",
        "lif_crossing_scan": [],
        "eo_to_aa_ts1_scan": [],
        "no_ni2_ts_diss_scan": [],
    }

    # 1. LiF avoided-crossing scan
    warm_lif = None
    for r_ang in (1.6, 2.5, 3.5, 4.5, 5.5, 6.5, 7.0):
        dk = _make_lif_sa2_deck(r_ang)
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_lif)
        warm_lif = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        sa = res["state_average"]
        e0, e1 = float(sa["root_energies_ha"][0]), float(sa["root_energies_ha"][1])
        out["lif_crossing_scan"].append({
            "r_ang": float(r_ang),
            "r_bohr": float(r_ang * ANG_TO_BOHR),
            "converged": bool(res["converged"]),
            "e_sa_ha": float(res["total_energy"]),
            "e0_ha": e0,
            "e1_ha": e1,
            "gap_ev": float((e1 - e0) * HARTREE_TO_EV),
            "s2": [float(rm["s_squared"]) for rm in sa["roots"]],
            "li_charge_r0": float(sa["roots"][0]["atom_net_charges"]["Li1"]),
            "li_charge_r1": float(sa["roots"][1]["atom_net_charges"]["Li1"]),
        })

    # 2. EO -> AA TS1 scan
    base_ts1 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml")
    base_ts1.control.integral_backend = "sto_ng"
    base_ts1.control.sto_ng_primitives = 6
    base_ts1.control.core_embedding = "all_electron"
    base_ts1.control.environment_embedding = "none"
    base_ts1.control.state_weights = [0.5, 0.5]
    base_ts1.control.max_cycles = 250
    base_ts1.control.convergence = 1.0e-7
    c1_xyz = np.asarray(base_ts1.geometry[0].xyz, dtype=float)
    o1_xyz = np.asarray(base_ts1.geometry[2].xyz, dtype=float)
    u_co = (o1_xyz - c1_xyz) / np.linalg.norm(o1_xyz - c1_xyz)
    warm_ts1 = None
    for r_co in (4.20, 4.30, 4.40, 4.45, 4.50, 4.55, 4.65):
        dk = copy.deepcopy(base_ts1)
        dk.geometry[2].xyz = (c1_xyz + r_co * u_co).tolist()
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_ts1)
        warm_ts1 = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        sa = res["state_average"]
        e0, e1 = float(sa["root_energies_ha"][0]), float(sa["root_energies_ha"][1])
        out["eo_to_aa_ts1_scan"].append({
            "r_co_bohr": float(r_co),
            "converged": bool(res["converged"]),
            "e_sa_ha": float(res["total_energy"]),
            "e0_ha": e0,
            "e1_ha": e1,
            "gap_ev": float((e1 - e0) * HARTREE_TO_EV),
            "s2": [float(rm["s_squared"]) for rm in sa["roots"]],
        })

    # 3. NO/Ni2 TS_diss 6-point ridge scan
    with open(REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json") as fh:
        diag = json.load(fh)
    base_no = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "NO_Ni2_bridge_Ndown.yaml")
    base_no.control.state_weights = [0.5, 0.5]
    base_no.control.max_cycles = 250
    base_no.control.convergence = 1.0e-7
    warm_no = None
    for pt in diag["points"]:
        dk = copy.deepcopy(base_no)
        dk.geometry[2].xyz = list(pt["adsorbate_xyz_bohr"]["N1"])
        dk.geometry[3].xyz = list(pt["adsorbate_xyz_bohr"]["O1"])
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_no)
        warm_no = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        sa = res["state_average"]
        e0, e1 = float(sa["root_energies_ha"][0]), float(sa["root_energies_ha"][1])
        out["no_ni2_ts_diss_scan"].append({
            "point_id": str(pt["point_id"]),
            "r_no_bohr": float(pt["r_no_bohr"]),
            "converged": bool(res["converged"]),
            "e_sa_ha": float(res["total_energy"]),
            "e0_ha": e0,
            "e1_ha": e1,
            "gap_ev": float((e1 - e0) * HARTREE_TO_EV),
            "s2": [float(rm["s_squared"]) for rm in sa["roots"]],
        })

    out["wall_time_s"] = float(time.perf_counter() - t0)
    out_path = REPO_ROOT / "data" / "diagnostics" / "stage_m3_sa_casscf_scans.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['wall_time_s']:.2f}s")
    for name in ("lif_crossing_scan", "eo_to_aa_ts1_scan", "no_ni2_ts_diss_scan"):
        rows = out[name]
        print(f"=== {name} ({len(rows)} pts) ===")
        for row in rows:
            print(" ", row)


if __name__ == "__main__":
    main()
