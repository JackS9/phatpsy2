#!/usr/bin/env python3
"""Reproducible Stages 1-4 computational runner for NO adsorption, dissociation & N2 formation on Ni(100).

Bridges Chapter IX of Jack A. Smith's 1978 PhD dissertation (4-fold hollow Ni5
two-orientation hypothesis and HREELS/XPS comparisons) with Phase 18 variational
Localized VB (MaskedVB CAS / exact_backprojected embedding, analytical STO-6G
nuclear gradients, clamped-substrate partial Hessians, harmonic-adsorbate ΔG(T),
spin-resolved Mayer bond orders, Bagus/Siegbahn CVS-Delta-CASSCF core-hole
1s spectroscopy, CI-NEB, P-RFO transition states, and Page-McIver LQA IRCs).

Outputs (under data/no_ni100_dissociation/):
  - stage1_gas_benchmarks.json
  - stage2_adsorption_sites.json
  - stage2_core_level_shifts.json
  - stage3_no_dissociation.json
  - stage4_n2_catalytic_network.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from phatpsy.chemisorption import (
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_MOL,
    compute_delta_casscf_core_1s_be,
    compute_mayer_bond_orders,
    compute_surface_core_level_shifts,
    get_mayer_bond_order,
)
from phatpsy.dimer import refine_saddle_prfo
from phatpsy.irc import compute_irc
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.neb import interpolate_idpp_images, neb_search
from phatpsy.optimize import optimize_geometry
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import (
    LocalizedVBDriver,
    _atomic_num,
    _resolve_atom_stos,
    build_surface_plaquette_vb_specs,
    build_surface_reaction_vb_specs,
)
from phatpsy.vibrations import (
    ATOMIC_MASSES_AMU,
    GAS_CONSTANT_R_CAL_MOL_K,
    HARTREE_TO_KCAL,
    compute_hessian,
    compute_thermochemistry,
    compute_vibrations,
)

BOHR_TO_ANGSTROM: float = 0.529177210903
HARTREE_TO_KJ_MOL: float = 2625.499639
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "data" / "no_ni100_dissociation"
EXAMPLES_DIR = REPO_ROOT / "examples"


def _atomic_mass(sym: str) -> float:
    return float(ATOMIC_MASSES_AMU.get(sym.strip().upper(), 14.0))


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _run_with_restart(
    drv: LocalizedVBDriver,
    deck: CalculationDeck,
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
):
    return drv.run_deck(deck, warm_orbitals=warm_orbitals)


# ---------------------------------------------------------------------------
# Gas-phase Stage 1 Builders & Helpers
# ---------------------------------------------------------------------------


def _gas_ctrl(basis: str, convergence: float = 1.0e-7, max_cycles: int = 250) -> ControlConfig:
    return ControlConfig.localized_vb(
        method="masked_vb",
        vb_wavefunction="cas",
        basis=basis,
        domain_mode="bond_local",
        core_embedding="exact_backprojected",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        max_cycles=max_cycles,
        convergence=convergence,
    )


def _build_gas_deck(species: str, basis: str) -> CalculationDeck:
    ctrl = _gas_ctrl(basis)
    if species == "NO":
        geom = [
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.1747], active=True, fixed=False, basis=basis),
        ]
        spin = 1
    elif species == "N2":
        geom = [
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="N2", element="N", xyz=[0.0, 0.0, 2.0744], active=True, fixed=False, basis=basis),
        ]
        spin = 0
    elif species == "O2":
        geom = [
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="O2", element="O", xyz=[0.0, 0.0, 2.2820], active=True, fixed=False, basis=basis),
        ]
        spin = 2
    elif species == "CO":
        geom = [
            AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.1322], active=True, fixed=False, basis=basis),
        ]
        spin = 0
    elif species == "N2O":
        geom = [
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="N2", element="N", xyz=[0.0, 0.0, 2.132], active=True, fixed=False, basis=basis),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 4.374], active=True, fixed=False, basis=basis),
        ]
        ctrl.domain_mode = "custom"
        ctrl.vb_orbital_specs = [
            {"role": "inactive", "atoms": ["N1"]},
            {"role": "inactive", "atoms": ["O1"]},
        ] + [{"role": "active", "atoms": ["N1", "N2", "O1"]} for _ in range(8)]
        spin = 0
    else:
        raise ValueError(f"Unknown gas species: {species}")
    return CalculationDeck(title=f"Gas {species} ({basis}/STO-6G)", net_spin=spin, control=ctrl, geometry=geom)


def _atom_ref_energy(drv: LocalizedVBDriver, element: str, basis: str) -> float:
    spin_map = {"C": 2, "N": 3, "O": 2}
    dk = CalculationDeck(
        title=f"Isolated {element} atom ({basis})",
        net_spin=spin_map[element],
        control=_gas_ctrl(basis, convergence=1.0e-7, max_cycles=150),
        geometry=[AtomConfig(id=f"{element}1", element=element, xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis)],
    )
    return float(drv.run_deck(dk)["total_energy"])


def _thermo_at_temps(
    vib_res,
    temps_k: Sequence[float],
    spin_mult: int,
    *,
    is_adsorbate: bool,
    sym_num: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    freqs = [float(m.frequency_cm) for m in vib_res.vibrational_modes if (not m.is_imaginary and m.frequency_cm > 1e-3)]
    coords = np.array([a["xyz"] for a in vib_res.atoms], dtype=float)
    masses = np.array([a["mass_amu"] for a in vib_res.atoms], dtype=float)
    e_elec = float(vib_res.thermochemistry.electronic_energy)
    out: Dict[str, Dict[str, float]] = {}
    for temp in temps_k:
        th = compute_thermochemistry(
            frequencies=freqs,
            coords=coords,
            masses=masses,
            electronic_energy=e_elec,
            spin_multiplicity=spin_mult,
            temperature_k=float(temp),
            symmetry_number=sym_num,
            is_adsorbate=is_adsorbate,
            quasi_rrho_floor_cm=50.0,
        )
        out[f"{temp:g}K"] = th.to_dict()
    return out


def run_stage1_gas_benchmarks(*, force: bool = False) -> Dict[str, Any]:
    """Run Stage 1 gas-phase optimizations, frequencies, thermo, NO PEC, and core-hole spectra."""
    out_path = OUT_DIR / "stage1_gas_benchmarks.json"
    data = _load_json(out_path) if not force else {}
    data.setdefault("metadata", {
        "stage": "Stage 1: Gas-Phase Reference Benchmarks",
        "method": "LocalizedVB MaskedVB CAS / STO-6G / exact_backprojected cores",
        "experimental_report_only": {
            "NO": {"re_bohr": 2.1747, "omega_e_cm": 1904.2, "de_ev": 6.61, "n1s_esca_avg_ev": 410.7, "o1s_esca_avg_ev": 543.4},
            "N2": {"re_bohr": 2.0744, "omega_e_cm": 2358.6, "de_ev": 9.91, "n1s_esca_ev": 409.9},
            "O2": {"re_bohr": 2.2820, "omega_e_cm": 1580.2, "de_ev": 5.21},
            "CO": {"re_bohr": 2.1322, "omega_e_cm": 2169.8, "de_ev": 11.23, "c1s_esca_ev": 296.2, "o1s_esca_ev": 542.6},
            "2NO_to_N2_O2": {"delta_g_298_kj_mol": -173.1},
            "dissertation_1978_NO_Table4": {"re_bohr": 2.17, "omega_e_cm": 1993.0, "de_ev": 6.0},
        },
    })
    data.setdefault("atoms", {})
    data.setdefault("species", {})
    data.setdefault("no_pec", {})
    data.setdefault("reaction_cycle_2NO_to_N2_O2", {})
    data.setdefault("core_1s_gas", {})

    drv = LocalizedVBDriver(quiet=True)

    # 1. Atomic ground-state energies (N, O, C) across SZ, SZP, DZP
    for basis in ("SZ", "SZP", "DZP"):
        b_atoms = data["atoms"].setdefault(basis, {})
        for el in ("C", "N", "O"):
            if el not in b_atoms:
                t0 = time.perf_counter()
                e_el = _atom_ref_energy(drv, el, basis)
                b_atoms[el] = float(e_el)
                print(f"[Stage 1] Atom {el} ({basis}): {e_el:.8f} Ha ({time.perf_counter()-t0:.2f}s)", flush=True)
                _save_json(out_path, data)

    # 2. Molecular stationary points across SZ, SZP, DZP
    atom_consts = {"NO": ["N", "O"], "N2": ["N", "N"], "O2": ["O", "O"], "CO": ["C", "O"], "N2O": ["N", "N", "O"]}
    spin_mults = {"NO": 2, "N2": 1, "O2": 3, "CO": 1, "N2O": 1}
    sym_nums = {"NO": 1, "N2": 2, "O2": 2, "CO": 1, "N2O": 1}
    pairs_map = {"NO": ("N1", "O1"), "N2": ("N1", "N2"), "O2": ("O1", "O2"), "CO": ("C1", "O1")}

    for sp in ("NO", "N2", "O2", "CO", "N2O"):
        sp_entry = data["species"].setdefault(sp, {})
        for basis in ("SZ", "SZP", "DZP"):
            if basis in sp_entry:
                continue
            t0 = time.perf_counter()
            dk0 = _build_gas_deck(sp, basis)
            opt = optimize_geometry(dk0, driver=drv, max_steps=35, grad_tol=5.0e-5, energy_tol=1.0e-7, step_limit=0.15, quiet=True)
            dk_opt = opt.optimized_deck
            res_opt = _run_with_restart(drv, dk_opt)
            vib = compute_vibrations(
                dk_opt,
                driver=drv,
                step_size=0.005,
                spin_multiplicity=spin_mults[sp],
                temperature_k=298.15,
                symmetry_number=sym_nums[sp],
                quiet=True,
            )
            thermo_multi = _thermo_at_temps(
                vib, [298.15, 300.0, 700.0], spin_mults[sp], is_adsorbate=False, sym_num=sym_nums[sp]
            )
            mayer = compute_mayer_bond_orders(res_opt)
            # Extract 1s Koopmans (-eps_1s) directly from koopmans_core_energies_ha
            kmap = res_opt.get("koopmans_core_energies_ha") or {}
            koop_1s = {k[:-3]: round(-float(v) * HARTREE_TO_EV, 4) for k, v in kmap.items() if k.endswith("_1s")}

            e_mol = float(res_opt["total_energy"])
            e_sep = sum(data["atoms"][basis][el] for el in atom_consts[sp])
            de_ha = float(e_sep - e_mol)
            zpve_ha = float(vib.thermochemistry.zero_point_energy_au)
            d0_ha = float(de_ha - zpve_ha)

            coords = [a.xyz for a in dk_opt.geometry]
            bond_lengths_bohr = {}
            if len(coords) == 2:
                r_bohr = float(np.linalg.norm(np.asarray(coords[1]) - np.asarray(coords[0])))
                bond_lengths_bohr["R_eq"] = round(r_bohr, 5)
            elif len(coords) == 3:
                bond_lengths_bohr["R_NN"] = round(float(np.linalg.norm(np.asarray(coords[1]) - np.asarray(coords[0]))), 5)
                bond_lengths_bohr["R_NO"] = round(float(np.linalg.norm(np.asarray(coords[2]) - np.asarray(coords[1]))), 5)

            freqs = sorted([round(float(m.frequency_cm), 2) for m in vib.vibrational_modes])
            rec = {
                "basis": basis,
                "converged": bool(res_opt["converged"] and opt.converged),
                "total_energy_ha": round(e_mol, 8),
                "separated_atoms_ha": round(e_sep, 8),
                "de_ha": round(de_ha, 6),
                "de_ev": round(de_ha * HARTREE_TO_EV, 4),
                "de_kcal_mol": round(de_ha * HARTREE_TO_KCAL_MOL, 3),
                "d0_ev": round(d0_ha * HARTREE_TO_EV, 4),
                "virial_ratio": round(float(res_opt["virial_ratio"]), 6),
                "dipole_debye": round(float(res_opt["dipole_moment_debye"]), 4),
                "bond_lengths_bohr": bond_lengths_bohr,
                "geometry_xyz_bohr": [[round(float(x), 6) for x in c] for c in coords],
                "vibrational_frequencies_cm": freqs,
                "num_imaginary": int(vib.num_imaginary),
                "zpve_kcal_mol": round(float(vib.thermochemistry.zero_point_energy_kcal), 4),
                "thermochemistry": thermo_multi,
                "mayer_bond_orders": mayer["pair_bond_orders"],
                "active_natural_occupations": [round(float(x), 4) for x in res_opt.get("active_natural_occupations", [])],
                "net_charges": {k: round(float(v), 4) for k, v in (res_opt.get("net_charges") or {}).items()},
                "koopmans_1s_be_ev": koop_1s,
                "koopmans_method": "koopmans_orbital_energy",
                "expected_koopmans_offset_ev": 15.0,
            }
            if sp in pairs_map:
                a1, a2 = pairs_map[sp]
                rec["primary_mayer_bo"] = round(get_mayer_bond_order(mayer, a1, a2), 4)
            sp_entry[basis] = rec
            print(
                f"[Stage 1] {sp} ({basis}): R={bond_lengths_bohr}, w={freqs}, De={rec['de_ev']:.3f} eV ({time.perf_counter()-t0:.2f}s)",
                flush=True,
            )
            _save_json(out_path, data)

    # 3. Thermodynamic cycle: 2 NO(g) -> N2(g) + O2(g)
    for basis in ("SZ", "SZP", "DZP"):
        no_b = data["species"]["NO"][basis]
        n2_b = data["species"]["N2"][basis]
        o2_b = data["species"]["O2"][basis]
        de_rxn_ha = float(n2_b["total_energy_ha"]) + float(o2_b["total_energy_ha"]) - 2.0 * float(no_b["total_energy_ha"])
        cycle = {"delta_e_ha": round(de_rxn_ha, 6), "delta_e_kj_mol": round(de_rxn_ha * HARTREE_TO_KJ_MOL, 2)}
        for tk in ("298.15K", "300K", "700K"):
            dh_ha = (
                n2_b["thermochemistry"][tk]["total_enthalpy_h_t"]
                + o2_b["thermochemistry"][tk]["total_enthalpy_h_t"]
                - 2.0 * no_b["thermochemistry"][tk]["total_enthalpy_h_t"]
            )
            dg_ha = (
                n2_b["thermochemistry"][tk]["total_gibbs_free_energy_g_t"]
                + o2_b["thermochemistry"][tk]["total_gibbs_free_energy_g_t"]
                - 2.0 * no_b["thermochemistry"][tk]["total_gibbs_free_energy_g_t"]
            )
            cycle[f"delta_h_{tk}_kj_mol"] = round(dh_ha * HARTREE_TO_KJ_MOL, 2)
            cycle[f"delta_g_{tk}_kj_mol"] = round(dg_ha * HARTREE_TO_KJ_MOL, 2)
        data["reaction_cycle_2NO_to_N2_O2"][basis] = cycle
    _save_json(out_path, data)

    # 4. Full gas NO potential energy curve (SZ & DZP) with warm restart
    r_grid = [1.7, 1.9, 2.05, 2.1747, 2.3, 2.5, 2.8, 3.2, 3.8, 4.5, 6.0, 8.0]
    for basis in ("SZ", "DZP"):
        if basis in data["no_pec"]:
            continue
        t0 = time.perf_counter()
        pts = []
        warm = None
        e_atoms = data["atoms"][basis]["N"] + data["atoms"][basis]["O"]
        for r_val in r_grid:
            dk = _build_gas_deck("NO", basis)
            dk.geometry[1].xyz[2] = float(r_val)
            res = _run_with_restart(drv, dk, warm_orbitals=warm)
            warm = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
            e_tot = float(res["total_energy"])
            bo = get_mayer_bond_order(compute_mayer_bond_orders(res), "N1", "O1")
            pts.append({
                "r_bohr": float(r_val),
                "energy_ha": round(e_tot, 8),
                "rel_to_atoms_ev": round((e_tot - e_atoms) * HARTREE_TO_EV, 4),
                "mayer_bo": round(bo, 4),
                "active_natural_occupations": [round(float(x), 4) for x in res.get("active_natural_occupations", [])],
            })
        data["no_pec"][basis] = pts
        print(f"[Stage 1] NO PEC ({basis}) computed in {time.perf_counter()-t0:.2f}s", flush=True)
        _save_json(out_path, data)

    # 5. Gas-phase Koopmans + CVS-Delta-CASSCF 1s BEs at converged geometries
    gas_core_targets = [
        ("NO", "SZ", ["N1", "O1"]),
        ("NO", "DZ", ["N1", "O1"]),
        ("N2", "SZ", ["N1"]),
        ("CO", "SZ", ["C1", "O1"]),
    ]
    for sp, basis, tgts in gas_core_targets:
        key = f"{sp}_{basis}"
        if key in data["core_1s_gas"]:
            continue
        t0 = time.perf_counter()
        dk = _build_gas_deck(sp, basis)
        if basis in data["species"][sp]:
            for at, xyz in zip(dk.geometry, data["species"][sp][basis]["geometry_xyz_bohr"]):
                at.xyz = list(xyz)
        res_gs = drv.run_deck(dk)
        entry = {}
        for tid in tgts:
            entry[tid] = compute_delta_casscf_core_1s_be(dk, tid, warm_ground_state=res_gs)
        data["core_1s_gas"][key] = entry
        print(f"[Stage 1] Core 1s BEs ({key}) computed in {time.perf_counter()-t0:.2f}s", flush=True)
        _save_json(out_path, data)

    return data


# ---------------------------------------------------------------------------
# Stage 2 Surface & Cluster Builders
# ---------------------------------------------------------------------------


def _ni4_ni9_geometry(basis: str = "SZ") -> Tuple[List[AtomConfig], List[AtomConfig]]:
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
        ("Ni5", [0.0, 0.0, z2]),
        ("Ni6", [3.0 * h, h, 0.0]),
        ("Ni7", [3.0 * h, -h, 0.0]),
        ("Ni8", [-3.0 * h, h, 0.0]),
        ("Ni9", [-3.0 * h, -h, 0.0]),
        ("Ni10", [h, 3.0 * h, 0.0]),
        ("Ni11", [-h, 3.0 * h, 0.0]),
        ("Ni12", [h, -3.0 * h, 0.0]),
        ("Ni13", [-h, -3.0 * h, 0.0]),
    ]
    spectator_ni = [AtomConfig(id=sid, element="Ni", xyz=c, active=False, fixed=True, basis=basis) for sid, c in spec_coords]
    return active_ni, spectator_ni


def _ni5_1978_geometry(basis: str = "SZ") -> List[AtomConfig]:
    a_nn = 4.71
    h = 0.5 * a_nn
    z2 = -a_nn / math.sqrt(2.0)
    return [
        AtomConfig(id="Ni1", element="Ni", xyz=[h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni2", element="Ni", xyz=[-h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni3", element="Ni", xyz=[-h, -h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni4", element="Ni", xyz=[h, -h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni5", element="Ni", xyz=[0.0, 0.0, z2], active=True, fixed=True, basis=basis),
    ]


def _surface_ctrl(basis: str, *, has_spectators: bool, max_cycles: int = 250, convergence: float = 1.0e-6) -> ControlConfig:
    return ControlConfig.localized_vb(
        method="masked_vb",
        vb_wavefunction="cas",
        basis=basis,
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding=("exact_backprojected" if has_spectators else "none"),
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        max_cycles=max_cycles,
        convergence=convergence,
    )


def _build_plaquette_matched_gas_no_deck(basis: str = "SZ") -> CalculationDeck:
    """Isolated NO reference using the exact plaquette-matched 5-inactive + 2-active CAS(1e,2o) partition."""
    dk = CalculationDeck(
        title=f"Gas NO Plaquette-Matched Reference ({basis}/STO-6G)",
        net_spin=1,
        control=_surface_ctrl(basis, has_spectators=False, max_cycles=250, convergence=1.0e-7),
        geometry=[
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True, fixed=False, basis=basis),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.26], active=True, fixed=False, basis=basis),
        ],
    )
    dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
    return dk


def _update_yaml_no_coords(yaml_name: str, geom: Sequence[AtomConfig]) -> None:
    p = EXAMPLES_DIR / yaml_name
    if not p.exists():
        return
    dk = CalculationDeck.from_yaml(p)
    pos_map = {a.id: [round(float(v), 6) for v in a.xyz] for a in geom}
    text = p.read_text(encoding="utf-8")
    lines = text.splitlines()
    out_lines = []
    for line in lines:
        updated = False
        for aid in ("N1", "O1"):
            if f"id: {aid}," in line and aid in pos_map:
                import re
                new_xyz = f"xyz: [{pos_map[aid][0]:.6f}, {pos_map[aid][1]:.6f}, {pos_map[aid][2]:.6f}]"
                line = re.sub(r"xyz: \[[^\]]+\]", new_xyz, line)
                updated = True
                break
        out_lines.append(line)
    p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _extract_ads_geometry_metrics(deck: CalculationDeck, n_id: str = "N1", o_id: str = "O1") -> Dict[str, Any]:
    by_id = {a.id: np.asarray(a.xyz, dtype=float) for a in deck.geometry}
    rN = by_id[n_id]
    rO = by_id[o_id]
    vec = rO - rN
    r_no = float(np.linalg.norm(vec))
    # Tilt angle relative to surface normal +z (0 deg = upright N-down, 180 deg = upright O-down)
    cos_t = max(-1.0, min(1.0, float(vec[2] / max(r_no, 1e-12))))
    tilt_deg = float(math.degrees(math.acos(cos_t)))
    ni_surfs = [np.asarray(a.xyz, dtype=float) for a in deck.geometry if a.element == "Ni" and abs(a.xyz[2]) < 0.5]
    d_ni_n = min(float(np.linalg.norm(rN - rn)) for rn in ni_surfs)
    d_ni_o = min(float(np.linalg.norm(rO - rn)) for rn in ni_surfs)
    out = {
        "r_no_bohr": round(r_no, 5),
        "r_no_angstrom": round(r_no * BOHR_TO_ANGSTROM, 5),
        "z_n_bohr": round(float(rN[2]), 5),
        "z_o_bohr": round(float(rO[2]), 5),
        "d_min_ni_n_bohr": round(d_ni_n, 5),
        "d_min_ni_o_bohr": round(d_ni_o, 5),
        "tilt_angle_deg_from_z": round(tilt_deg, 3),
        "n_xyz_bohr": [round(float(v), 6) for v in rN],
        "o_xyz_bohr": [round(float(v), 6) for v in rO],
    }
    if "O2" in by_id:
        out["o2_xyz_bohr"] = [round(float(v), 6) for v in by_id["O2"]]
    return out


def _surface_electronic_summary(
    res,
    deck: CalculationDeck,
    e_clean_slab: float,
    e_gas_no: float,
    *,
    e_gas_no_ref: Optional[float] = None,
) -> Dict[str, Any]:
    e_tot = float(res["total_energy"])
    e_ref_gas = e_gas_no if e_gas_no_ref is None else e_gas_no_ref
    e_ads_ha = float(e_tot - e_clean_slab - e_ref_gas)
    mayer = compute_mayer_bond_orders(res)
    bo_no = get_mayer_bond_order(mayer, "N1", "O1")
    ni_ids = [aid for aid in mayer["atom_ids"] if aid.startswith("Ni")]
    sum_ni_n = sum(get_mayer_bond_order(mayer, nid, "N1") for nid in ni_ids)
    sum_ni_o = sum(get_mayer_bond_order(mayer, nid, "O1") for nid in ni_ids)
    net_charges = res.get("net_charges") or {}
    q_no = float(net_charges.get("N1", 0.0) + net_charges.get("O1", 0.0))
    kmap = res.get("koopmans_core_energies_ha") or {}
    koop_ev = {k: round(-float(v) * HARTREE_TO_EV, 4) for k, v in kmap.items() if k.endswith("_1s")}
    return {
        "total_energy_ha": round(e_tot, 8),
        "converged": bool(res["converged"]),
        "cycles": int(res["cycles"]),
        "e_ads_ha": round(e_ads_ha, 6),
        "e_ads_ev": round(e_ads_ha * HARTREE_TO_EV, 4),
        "e_ads_kcal_mol": round(e_ads_ha * HARTREE_TO_KCAL_MOL, 3),
        "mayer_bo_no": round(bo_no, 4),
        "mayer_sum_ni_n": round(sum_ni_n, 4),
        "mayer_sum_ni_o": round(sum_ni_o, 4),
        "no_lowdin_net_charge": round(q_no, 4),
        "net_charges": {k: round(float(v), 4) for k, v in net_charges.items()},
        "active_natural_occupations": [round(float(x), 4) for x in res.get("active_natural_occupations", [])],
        "koopmans_1s_be_ev": koop_ev,
    }


def _project_warm_orbitals_cross_basis(
    deck_src: CalculationDeck,
    res_src: Mapping[str, Any],
    deck_dst: CalculationDeck,
) -> List[np.ndarray]:
    """L2-project converged active-site localized orbitals across STO bases via exact STO-KG overlap."""
    from pyscf import gto

    deck_src.ensure_atom_ids()
    deck_dst.ensure_atom_ids()
    n_prim = int(getattr(deck_dst.control, "sto_ng_primitives", 6) or 6)

    act_s = [a for a in deck_src.geometry if not a.virtual and a.is_active]
    em_s = deck_src.resolve_elements()
    b_s = [_resolve_atom_stos(a, deck_src, em_s)[0] for a in act_s]
    _, ctx_s = sto_ng_ao_integrals(
        [(float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b) for a, b in zip(act_s, b_s)],
        n_prim=n_prim,
        return_pyscf_context=True,
        build_eri=False,
    )

    act_d = [a for a in deck_dst.geometry if not a.virtual and a.is_active]
    em_d = deck_dst.resolve_elements()
    b_d = [_resolve_atom_stos(a, deck_dst, em_d)[0] for a in act_d]
    ints_d, ctx_d = sto_ng_ao_integrals(
        [(float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b) for a, b in zip(act_d, b_d)],
        n_prim=n_prim,
        return_pyscf_context=True,
        build_eri=False,
    )

    S_ds = ctx_d.ao_map.T @ gto.intor_cross("int1e_ovlp", ctx_d.mol, ctx_s.mol) @ ctx_s.ao_map
    S_dd = 0.5 * (ints_d.S + ints_d.S.T)
    aid_to_ao_d: Dict[str, List[int]] = {}
    off = 0
    for a, b in zip(act_d, b_d):
        aid_to_ao_d[str(a.id)] = list(range(off, off + len(b)))
        off += len(b)

    orbs_src = np.asarray(res_src["localized_orbitals"], dtype=float)
    warm_d: List[np.ndarray] = []
    for k, spec in enumerate(deck_dst.control.vb_orbital_specs or []):
        m_d = np.array([idx for aid in spec["atoms"] for idx in aid_to_ao_d[aid]], dtype=int)
        rhs = S_ds[m_d, :] @ orbs_src[k]
        c_m = np.linalg.pinv(S_dd[np.ix_(m_d, m_d)], rcond=1e-10) @ rhs
        v_d = np.zeros(ints_d.nao, dtype=float)
        v_d[m_d] = c_m
        v_d /= max(float(np.sqrt(max(float(v_d @ S_dd @ v_d), 1e-16))), 1e-12)
        warm_d.append(v_d)
    return warm_d


def run_stage2_adsorption(stage1_data: Dict[str, Any], *, force: bool = False, skip_dzp_slab: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Stage 2 embedded Ni4/Ni9, Ni5 (1978), and Ni2 surface adsorption & XPS studies."""
    sites_path = OUT_DIR / "stage2_adsorption_sites.json"
    core_path = OUT_DIR / "stage2_core_level_shifts.json"
    sites = _load_json(sites_path) if not force else {}
    cores = _load_json(core_path) if not force else {}

    sites.setdefault("metadata", {
        "stage": "Stage 2: Molecular NO* Adsorption on Ferromagnetic Embedded Ni(100)",
        "dissertation_year": 1978,
        "lattice_constant_bohr": 4.71,
        "nickel_magnetic_model": "ferromagnetic_3d8_4s2_2_spins_up_per_active_Ni",
        "adsorbate_spin_coupling": "antiferromagnetic_2pi_star_pairing_net_spin_2k_minus_1",
        "modern_uhv_report_only": {
            "hreels_hollow_cm": "1440-1520",
            "hreels_bridge_cm": "1590-1670",
            "hreels_top_cm": "1780-1820",
            "xps_hollow_N1s_ev": "~399.8-400.2",
            "xps_hollow_O1s_ev": "~531.0",
            "brundle_300K_state_N1s_ev": "402-403 (re-assigned to O*-coadsorbed NO*)",
            "dissertation_1978_Tables7_8": {"e_ads_ev": -1.0, "nu_no_cm": 1621.0, "koopmans_N1s_ev": 415.5, "koopmans_O1s_ev": 548.0, "odown_shift_N1s_ev": "+1.9", "odown_shift_O1s_ev": "+0.9"},
        },
    })
    sites.setdefault("clean_references", {})
    sites.setdefault("gas_no_plaquette_matched_references", {})
    sites.setdefault("sites", {})
    sites.setdefault("single_point_refinements", {})

    cores.setdefault("metadata", {
        "koopmans_label": "koopmans_orbital_energy",
        "expected_koopmans_offset_ev": 15.0,
        "cvs_method": "cvs_delta_casscf",
        "shift_reference": "NO_gas_SZ_plaquette_matched",
        "nickel_magnetic_model": "ferromagnetic_3d8_4s2_2_spins_up_per_active_Ni",
    })
    cores.setdefault("systems", {})

    drv = LocalizedVBDriver(quiet=True)

    # Plaquette-matched gas NO reference (5 inactive + 2 active, CAS(1e,2o)) across SZ/SZP/DZP
    # Ensures exact asymptotic E_ads(z -> inf) == 0 against Ni_k + NO ferromagnetic plaquettes.
    no_gas_stage1_sz = stage1_data["species"]["NO"]["SZ"]
    nu_gas_no_stage1_sz = float(max(no_gas_stage1_sz["vibrational_frequencies_cm"]))
    matched_refs = sites["gas_no_plaquette_matched_references"]
    for b_ref in ("SZ", "SZP", "DZP"):
        if b_ref not in matched_refs:
            t0 = time.perf_counter()
            dk_m0 = _build_plaquette_matched_gas_no_deck(b_ref)
            opt_m = optimize_geometry(dk_m0, driver=drv, max_steps=25, grad_tol=5.0e-5, energy_tol=1.0e-7, step_limit=0.15, quiet=True)
            dk_m = opt_m.optimized_deck
            res_m = drv.run_deck(dk_m)
            r_eq_m = float(np.linalg.norm(np.asarray(dk_m.geometry[1].xyz) - np.asarray(dk_m.geometry[0].xyz)))
            bo_m = get_mayer_bond_order(compute_mayer_bond_orders(res_m), "N1", "O1")
            kmap_m = res_m.get("koopmans_core_energies_ha") or {}
            koop_m = {k[:-3]: round(-float(v) * HARTREE_TO_EV, 4) for k, v in kmap_m.items() if k.endswith("_1s")}
            rec_m: Dict[str, Any] = {
                "basis": b_ref,
                "converged": bool(res_m["converged"] and opt_m.converged),
                "total_energy_ha": round(float(res_m["total_energy"]), 8),
                "r_eq_bohr": round(r_eq_m, 5),
                "geometry_xyz_bohr": [[round(float(x), 6) for x in a.xyz] for a in dk_m.geometry],
                "mayer_bo": round(bo_m, 4),
                "koopmans_1s_be_ev": koop_m,
            }
            if b_ref == "SZ":
                vib_m = compute_vibrations(
                    dk_m, driver=drv, step_size=0.005, spin_multiplicity=2, temperature_k=298.15, symmetry_number=1, quiet=True
                )
                th_m = _thermo_at_temps(vib_m, [300.0, 700.0], spin_mult=2, is_adsorbate=False, sym_num=1)
                freqs_m = sorted([round(float(m.frequency_cm), 2) for m in vib_m.vibrational_modes])
                rec_m["nu_no_cm"] = round(float(max(freqs_m)), 2)
                rec_m["zpve_kcal_mol"] = round(float(vib_m.thermochemistry.zero_point_energy_kcal), 4)
                rec_m["thermochemistry"] = th_m
            matched_refs[b_ref] = rec_m
            print(f"[Stage 2] Matched Gas NO ({b_ref}): E={rec_m['total_energy_ha']:.8f} R={r_eq_m:.5f} ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)

    no_matched_sz = matched_refs["SZ"]
    e_gas_no_sz = float(no_matched_sz["total_energy_ha"])
    nu_gas_no_sz = float(no_matched_sz["nu_no_cm"])
    dk_gas_no_sz = _build_plaquette_matched_gas_no_deck("SZ")
    for at, xyz in zip(dk_gas_no_sz.geometry, no_matched_sz["geometry_xyz_bohr"]):
        at.xyz = list(xyz)
    res_gas_no_sz = drv.run_deck(dk_gas_no_sz)
    th_gas_300 = float(no_matched_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"])
    th_gas_700 = float(no_matched_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"])
    zpve_gas_kcal = float(no_matched_sz["zpve_kcal_mol"])

    # Clean ferromagnetic reference slabs (2 spins up per active Ni atom -> net_spin = 2 * n_active_ni)
    clean_net_spins = {"Ni2": 4, "Ni4_Ni9": 8, "Ni5_1978": 10}

    def _clean_deck(cluster: str, basis: str) -> CalculationDeck:
        if cluster == "Ni4_Ni9":
            a_ni, s_ni = _ni4_ni9_geometry(basis)
            dk = CalculationDeck(
                title=f"Clean Ferromagnetic Ni4/Ni9 ({basis}/STO-6G)",
                net_spin=clean_net_spins[cluster],
                control=_surface_ctrl(basis, has_spectators=True, max_cycles=300, convergence=1.0e-7),
                geometry=a_ni + s_ni,
            )
            dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
            return dk
        elif cluster == "Ni5_1978":
            dk = CalculationDeck(
                title=f"Clean Ferromagnetic 1978 Ni5 ({basis}/STO-6G)",
                net_spin=clean_net_spins[cluster],
                control=_surface_ctrl(basis, has_spectators=False, max_cycles=300, convergence=1.0e-7),
                geometry=_ni5_1978_geometry(basis),
            )
            dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
            return dk
        elif cluster == "Ni2":
            dk = CalculationDeck(
                title=f"Clean Ferromagnetic Ni2 ({basis}/STO-6G)",
                net_spin=clean_net_spins[cluster],
                control=_surface_ctrl(basis, has_spectators=False, max_cycles=250, convergence=1.0e-7),
                geometry=[
                    AtomConfig(id="Ni1", element="Ni", xyz=[-2.355, 0.0, 0.0], active=True, fixed=True, basis=basis),
                    AtomConfig(id="Ni2", element="Ni", xyz=[2.355, 0.0, 0.0], active=True, fixed=True, basis=basis),
                ],
            )
            dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
            return dk
        raise ValueError(cluster)

    for cl in ("Ni2", "Ni5_1978", "Ni4_Ni9"):
        key = f"{cl}_SZ"
        if key not in sites["clean_references"]:
            t0 = time.perf_counter()
            dk_cl = _clean_deck(cl, "SZ")
            res_cl = drv.run_deck(dk_cl)
            sites["clean_references"][key] = {
                "total_energy_ha": round(float(res_cl["total_energy"]), 8),
                "converged": bool(res_cl["converged"]),
                "cycles": int(res_cl["cycles"]),
                "net_spin": clean_net_spins[cl],
            }
            print(f"[Stage 2] Clean {key} (net_spin={clean_net_spins[cl]}): {float(res_cl['total_energy']):.8f} Ha ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)

    # Clean O* on ferromagnetic Ni4/Ni9 reference for coadsorbed NO*+O* E_ads (net_spin = 8, identical CAS(8e,8o))
    def _clean_ni4_ni9_with_O_deck(z_o: float = 1.40) -> CalculationDeck:
        a_ni, s_ni = _ni4_ni9_geometry("SZ")
        o_at = AtomConfig(id="O2", element="O", xyz=[0.0, 0.0, z_o], active=True, fixed=False, basis="SZ")
        dk = CalculationDeck(
            title="Clean O* on Ferromagnetic Ni4/Ni9",
            net_spin=8,
            control=_surface_ctrl("SZ", has_spectators=True, max_cycles=300, convergence=1.0e-7),
            geometry=a_ni + [o_at] + s_ni,
        )
        dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
        return dk

    # Helper to construct Stage 2 site decks
    def _build_site_deck(site_key: str, basis: str = "SZ") -> Tuple[CalculationDeck, str, Optional[str]]:
        if site_key == "Ni4_Ni9_hollow_Ndown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_hollow_Ndown.yaml")
            yaml_sync = "NO_Ni100_hollow_Ndown.yaml"
            cl = "Ni4_Ni9"
        elif site_key == "Ni4_Ni9_hollow_Ndown_tilted_test":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_hollow_Ndown.yaml")
            dk.title = "NO on Ni4/Ni9 4-Fold Hollow Tilted Start Test"
            # Tilt NO by ~25 deg off z-axis with completely unconstrained N & O coordinates
            for a in dk.geometry:
                if a.id == "N1":
                    a.xyz = [0.15, 0.08, 1.20]
                elif a.id == "O1":
                    a.xyz = [1.05, 0.45, 3.35]
            yaml_sync = None
            cl = "Ni4_Ni9"
        elif site_key == "Ni4_Ni9_hollow_Odown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_hollow_Odown.yaml")
            yaml_sync = "NO_Ni100_hollow_Odown.yaml"
            cl = "Ni4_Ni9"
        elif site_key == "Ni4_Ni9_bridge_Ndown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_bridge_Ndown.yaml")
            yaml_sync = "NO_Ni100_bridge_Ndown.yaml"
            cl = "Ni4_Ni9"
        elif site_key == "Ni4_Ni9_top_Ndown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_top_Ndown.yaml")
            yaml_sync = "NO_Ni100_top_Ndown.yaml"
            cl = "Ni4_Ni9"
        elif site_key == "Ni5_1978_hollow_Ndown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni5_1978_hollow_Ndown.yaml")
            yaml_sync = "NO_Ni5_1978_hollow_Ndown.yaml"
            cl = "Ni5_1978"
        elif site_key == "Ni5_1978_hollow_Odown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni5_1978_hollow_Odown.yaml")
            yaml_sync = "NO_Ni5_1978_hollow_Odown.yaml"
            cl = "Ni5_1978"
        elif site_key == "Ni2_bridge_Ndown":
            dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni2_bridge_Ndown.yaml")
            yaml_sync = "NO_Ni2_bridge_Ndown.yaml"
            cl = "Ni2"
        elif site_key == "Ni4_Ni9_bridge_Ndown_with_O_coads":
            a_ni, s_ni = _ni4_ni9_geometry(basis)
            no_and_o = [
                AtomConfig(id="N1", element="N", xyz=[0.0, 2.355, 2.35], active=True, fixed=False, basis=basis),
                AtomConfig(id="O1", element="O", xyz=[0.0, 2.355, 4.65], active=True, fixed=False, basis=basis),
                AtomConfig(id="O2", element="O", xyz=[0.0, 0.0, 1.25], active=True, fixed=False, basis=basis),
            ]
            dk = CalculationDeck(
                title="NO*(bridge) + O*(hollow) on Ferromagnetic Ni4/Ni9(100)",
                net_spin=7,
                control=_surface_ctrl(basis, has_spectators=True),
                geometry=a_ni + no_and_o + s_ni,
            )
            dk.control.vb_orbital_specs = build_surface_plaquette_vb_specs(dk)
            return dk, "Ni4_Ni9", None
        else:
            raise ValueError(site_key)

        if basis != "SZ":
            dk.control.default_basis = basis
            for a in dk.geometry:
                a.basis = basis
        return dk, cl, yaml_sync

    # Also record the FIXED 1978 d_Ni-X = 3.70 Bohr Ni5 single points for direct Table 7/8 comparison
    fixed_1978_coords = {
        "Ni5_1978_hollow_Ndown_fixed370": ([0.0, 0.0, 1.6118], [0.0, 0.0, 3.7865]),
        "Ni5_1978_hollow_Odown_fixed370": ([0.0, 0.0, 3.7865], [0.0, 0.0, 1.6118]),
    }
    for fixed_key, base_key in (
        ("Ni5_1978_hollow_Ndown_fixed370", "Ni5_1978_hollow_Ndown"),
        ("Ni5_1978_hollow_Odown_fixed370", "Ni5_1978_hollow_Odown"),
    ):
        if fixed_key not in sites["sites"]:
            t0 = time.perf_counter()
            dk_fx, cl, _ = _build_site_deck(base_key, "SZ")
            n_xyz_fx, o_xyz_fx = fixed_1978_coords[fixed_key]
            for at in dk_fx.geometry:
                if at.id == "N1":
                    at.xyz = list(n_xyz_fx)
                elif at.id == "O1":
                    at.xyz = list(o_xyz_fx)
            res_fx = drv.run_deck(dk_fx)
            e_cl = float(sites["clean_references"][f"{cl}_SZ"]["total_energy_ha"])
            summary = _surface_electronic_summary(res_fx, dk_fx, e_cl, e_gas_no_sz)
            summary["geometry_metrics"] = _extract_ads_geometry_metrics(dk_fx)
            summary["stationary_type"] = "fixed_1978_geometry"
            sites["sites"][fixed_key] = summary
            print(f"[Stage 2] {fixed_key}: E_ads={summary['e_ads_ev']:.3f} eV ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)

    # Optimize all Stage 2 sites in SZ + partial Hessian + harmonic adsorbate thermochemistry
    site_order = [
        "Ni2_bridge_Ndown",
        "Ni5_1978_hollow_Ndown",
        "Ni5_1978_hollow_Odown",
        "Ni4_Ni9_hollow_Ndown",
        "Ni4_Ni9_hollow_Ndown_tilted_test",
        "Ni4_Ni9_hollow_Odown",
        "Ni4_Ni9_bridge_Ndown",
        "Ni4_Ni9_top_Ndown",
        "Ni4_Ni9_bridge_Ndown_with_O_coads",
    ]
    for site_key in site_order:
        if site_key in sites["sites"]:
            continue
        t0 = time.perf_counter()
        dk0, cl, yaml_sync = _build_site_deck(site_key, "SZ")
        if site_key in ("Ni2_bridge_Ndown", "Ni4_Ni9_hollow_Ndown_tilted_test"):
            opt = optimize_geometry(
                dk0,
                driver=drv,
                max_steps=25,
                grad_tol=2.0e-4,
                energy_tol=1.0e-6,
                step_limit=0.15,
                quiet=True,
            )
        else:
            opt = optimize_geometry(
                dk0,
                driver=drv,
                max_steps=18,
                grad_tol=2.5e-4,
                energy_tol=1.0e-6,
                step_limit=0.12,
                quiet=True,
            )
        dk_opt = opt.optimized_deck
        if yaml_sync is not None:
            _update_yaml_no_coords(yaml_sync, dk_opt.geometry)

        warm_opt = opt.final_state.get("localized_orbitals_embedded", opt.final_state.get("localized_orbitals"))
        res_opt = drv.run_deck(dk_opt, warm_orbitals=warm_opt)
        if warm_opt is not None:
            dk_opt._vb_restart_orbitals = warm_opt
        e_clean_use = float(sites["clean_references"][f"{cl}_SZ"]["total_energy_ha"])
        clean_spin_mult = int(clean_net_spins[cl]) + 1
        if site_key == "Ni4_Ni9_bridge_Ndown_with_O_coads":
            # Reference clean O* on Ni4/Ni9 slab at the relaxed O2 coordinates for coadsorption E_ads(NO | O*)
            o2_xyz = [a.xyz for a in dk_opt.geometry if a.id == "O2"][0]
            dk_o_clean = _clean_ni4_ni9_with_O_deck(z_o=float(o2_xyz[2]))
            for a_c in dk_o_clean.geometry:
                if a_c.id == "O2":
                    a_c.xyz = list(o2_xyz)
            res_o_clean = drv.run_deck(dk_o_clean)
            e_clean_use = float(res_o_clean["total_energy"])
            clean_spin_mult = 9
            sites["clean_references"]["Ni4_Ni9_with_O_SZ"] = {
                "total_energy_ha": round(e_clean_use, 8),
                "converged": bool(res_o_clean["converged"]),
                "net_spin": 8,
            }

        summary = _surface_electronic_summary(res_opt, dk_opt, e_clean_use, e_gas_no_sz)
        summary["net_spin"] = int(dk_opt.net_spin)
        summary["geometry_metrics"] = _extract_ads_geometry_metrics(dk_opt)
        summary["opt_steps"] = int(opt.num_steps)
        summary["opt_converged"] = bool(opt.converged)
        summary["opt_max_grad"] = round(float(opt.trajectory[-1].grad_norm) if opt.trajectory else 0.0, 6)

        # Clamped-substrate partial Hessian & harmonic-adsorbate thermochemistry (is_adsorbate=True)
        spin_mult_ads = int(dk_opt.net_spin) + 1
        vib = compute_vibrations(
            dk_opt,
            driver=drv,
            step_size=0.01,
            method="forward",
            spin_multiplicity=spin_mult_ads,
            temperature_k=300.0,
            is_adsorbate=True,
            quiet=True,
        )
        all_freqs = sorted([round(float(m.frequency_cm), 2) for m in vib.vibrational_modes])
        real_freqs = [f for f in all_freqs if f > 0.0]
        nu_no = float(max(real_freqs)) if real_freqs else 0.0
        delta_nu = float(nu_no - nu_gas_no_sz)
        delta_nu_stage1 = float(nu_no - nu_gas_no_stage1_sz)
        th_ads = _thermo_at_temps(vib, [300.0, 700.0], spin_mult=spin_mult_ads, is_adsorbate=True)

        # Clean-slab electronic spin entropy -T * R * ln(2 S_clean + 1)
        g_clean_300 = e_clean_use - (300.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(max(1, clean_spin_mult)) / HARTREE_TO_KCAL
        g_clean_700 = e_clean_use - (700.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(max(1, clean_spin_mult)) / HARTREE_TO_KCAL
        zpve_ads_kcal = float(vib.thermochemistry.zero_point_energy_kcal)
        dg_300_kcal = (th_ads["300K"]["total_gibbs_free_energy_g_t"] - g_clean_300 - th_gas_300) * HARTREE_TO_KCAL_MOL
        dg_700_kcal = (th_ads["700K"]["total_gibbs_free_energy_g_t"] - g_clean_700 - th_gas_700) * HARTREE_TO_KCAL_MOL

        summary["vibrations"] = {
            "num_modes": int(vib.num_modes),
            "num_vibrational_modes": int(vib.num_vibrational_modes),
            "num_imaginary": int(vib.num_imaginary),
            "frequencies_cm": all_freqs,
            "nu_no_cm": round(nu_no, 2),
            "delta_nu_no_cm": round(delta_nu, 2),
            "delta_nu_vs_stage1_cas76_cm": round(delta_nu_stage1, 2),
            "zpve_kcal_mol": round(zpve_ads_kcal, 4),
            "delta_zpve_kcal_mol": round(zpve_ads_kcal - zpve_gas_kcal, 4),
        }
        summary["thermochemistry"] = {
            "300K": th_ads["300K"],
            "700K": th_ads["700K"],
            "clean_spin_multiplicity": int(clean_spin_mult),
            "ads_spin_multiplicity": int(spin_mult_ads),
            "delta_g_ads_300K_kcal_mol": round(dg_300_kcal, 3),
            "delta_g_ads_700K_kcal_mol": round(dg_700_kcal, 3),
        }
        sites["sites"][site_key] = summary
        print(
            f"[Stage 2] {site_key}: E_ads={summary['e_ads_ev']:.3f} eV | R_NO={summary['geometry_metrics']['r_no_bohr']:.4f} | nu_NO={nu_no:.1f} ({delta_nu:+.1f}) cm^-1 | n_imag={vib.num_imaginary} ({time.perf_counter()-t0:.2f}s)",
            flush=True,
        )
        _save_json(sites_path, sites)

    # Spin-quenching comparison at relaxed Ni4/Ni9 hollow N-down (S=7/2 antiparallel vs S=9/2 parallel)
    if "magnetic_quenching_check_hollow_Ndown" not in sites:
        t0 = time.perf_counter()
        dk_par, _, _ = _build_site_deck("Ni4_Ni9_hollow_Ndown", "SZ")
        gm_h = sites["sites"]["Ni4_Ni9_hollow_Ndown"]["geometry_metrics"]
        for at in dk_par.geometry:
            if at.id == "N1":
                at.xyz = list(gm_h["n_xyz_bohr"])
            elif at.id == "O1":
                at.xyz = list(gm_h["o_xyz_bohr"])
        dk_par.net_spin = 9
        dk_par.control.target_spin = 9
        res_par = drv.run_deck(dk_par)
        e_anti = float(sites["sites"]["Ni4_Ni9_hollow_Ndown"]["total_energy_ha"])
        e_par = float(res_par["total_energy"])
        sites["magnetic_quenching_check_hollow_Ndown"] = {
            "e_antiparallel_S7_ha": round(e_anti, 8),
            "e_parallel_S9_ha": round(e_par, 8),
            "parallel_converged": bool(res_par["converged"]),
            "spin_pairing_stabilization_ev": round((e_par - e_anti) * HARTREE_TO_EV, 4),
        }
        print(f"[Stage 2] Magnetic quenching check (S=7/2 vs 9/2): dE={sites['magnetic_quenching_check_hollow_Ndown']['spin_pairing_stabilization_ev']:+.4f} eV ({time.perf_counter()-t0:.2f}s)", flush=True)
        _save_json(sites_path, sites)

    # SZP (and memory-safe DZP / locally-dense DZP_NO_SZP_Ni) single-point refinements
    # Using plaquette-matched gas NO reference at the matching basis level
    szp_targets = [
        ("Ni2_bridge_Ndown", "Ni2"),
        ("Ni4_Ni9_hollow_Ndown", "Ni4_Ni9"),
        ("Ni4_Ni9_hollow_Odown", "Ni4_Ni9"),
        ("Ni4_Ni9_bridge_Ndown", "Ni4_Ni9"),
        ("Ni4_Ni9_top_Ndown", "Ni4_Ni9"),
    ]
    e_gas_szp = float(matched_refs["SZP"]["total_energy_ha"])
    sp_szp = sites["single_point_refinements"].setdefault("SZP", {})
    for sk, cl in szp_targets:
        clean_key = f"{cl}_SZP"
        if clean_key not in sites["clean_references"]:
            t0 = time.perf_counter()
            dk_cl = _clean_deck(cl, "SZP")
            res_cl = drv.run_deck(dk_cl)
            sites["clean_references"][clean_key] = {
                "total_energy_ha": round(float(res_cl["total_energy"]), 8),
                "converged": bool(res_cl["converged"]),
                "net_spin": clean_net_spins[cl],
            }
            print(f"[Stage 2] Clean {clean_key}: {float(res_cl['total_energy']):.8f} Ha ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)
        if sk in sp_szp and sp_szp[sk].get("converged") is True:
            continue
        t0 = time.perf_counter()
        dk_sp, _, _ = _build_site_deck(sk, "SZP")
        dk_sp.control.max_cycles = 1500
        gm = sites["sites"][sk]["geometry_metrics"]
        for at in dk_sp.geometry:
            if at.id == "N1":
                at.xyz = list(gm["n_xyz_bohr"])
            elif at.id == "O1":
                at.xyz = list(gm["o_xyz_bohr"])
        res_sp = drv.run_deck(dk_sp)
        e_sp = float(res_sp["total_energy"])
        e_cl_b = float(sites["clean_references"][clean_key]["total_energy_ha"])
        e_ads_sp = float(e_sp - e_cl_b - e_gas_szp)
        sp_szp[sk] = {
            "total_energy_ha": round(e_sp, 8),
            "converged": bool(res_sp["converged"]),
            "e_ads_ha": round(e_ads_sp, 6),
            "e_ads_ev": round(e_ads_sp * HARTREE_TO_EV, 4),
            "e_ads_kcal_mol": round(e_ads_sp * HARTREE_TO_KCAL_MOL, 3),
        }
        print(f"[Stage 2] {sk}//SZP: E_ads={e_ads_sp*HARTREE_TO_EV:.3f} eV conv={res_sp['converged']} ({time.perf_counter()-t0:.2f}s)", flush=True)
        _save_json(sites_path, sites)

    if not skip_dzp_slab:
        e_gas_dzp = float(matched_refs["DZP"]["total_energy_ha"])
        # 2) Full uniform DZP (including Ni 3d shells, Amendment 4 oracle) on Ni2_bridge_Ndown
        if "Ni2_DZP" not in sites["clean_references"] or sites["clean_references"]["Ni2_DZP"].get("converged") is not True:
            t0 = time.perf_counter()
            dk_cl = _clean_deck("Ni2", "DZP")
            res_cl = drv.run_deck(dk_cl)
            sites["clean_references"]["Ni2_DZP"] = {
                "total_energy_ha": round(float(res_cl["total_energy"]), 8),
                "converged": bool(res_cl["converged"]),
                "net_spin": clean_net_spins["Ni2"],
            }
            print(f"[Stage 2] Clean Ni2_DZP: {float(res_cl['total_energy']):.8f} Ha ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)
        sp_dzp = sites["single_point_refinements"].setdefault("DZP", {})
        if "Ni2_bridge_Ndown" not in sp_dzp or sp_dzp["Ni2_bridge_Ndown"].get("converged") is not True:
            t0 = time.perf_counter()
            dk_sp, _, _ = _build_site_deck("Ni2_bridge_Ndown", "DZP")
            dk_sp.control.max_cycles = 1500
            gm = sites["sites"]["Ni2_bridge_Ndown"]["geometry_metrics"]
            for at in dk_sp.geometry:
                if at.id == "N1":
                    at.xyz = list(gm["n_xyz_bohr"])
                elif at.id == "O1":
                    at.xyz = list(gm["o_xyz_bohr"])
            res_sp = drv.run_deck(dk_sp)
            e_sp = float(res_sp["total_energy"])
            e_cl_ni2_dzp = float(sites["clean_references"]["Ni2_DZP"]["total_energy_ha"])
            e_ads_sp = float(e_sp - e_cl_ni2_dzp - e_gas_dzp)
            sp_dzp["Ni2_bridge_Ndown"] = {
                "total_energy_ha": round(e_sp, 8),
                "converged": bool(res_sp["converged"]),
                "e_ads_ha": round(e_ads_sp, 6),
                "e_ads_ev": round(e_ads_sp * HARTREE_TO_EV, 4),
                "e_ads_kcal_mol": round(e_ads_sp * HARTREE_TO_KCAL_MOL, 3),
            }
            print(f"[Stage 2] Ni2_bridge_Ndown//DZP: E_ads={e_ads_sp*HARTREE_TO_EV:.3f} eV conv={res_sp['converged']} ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)

        # 3) Locally-dense DZP_NO_SZP_Ni (DZP on NO, SZP on active Ni4, SZ on spectator Ni9; ~800 MB)
        ld_clean_key = "Ni4_Ni9_SZP_Ni_SZ_spec"
        if ld_clean_key not in sites["clean_references"] or sites["clean_references"][ld_clean_key].get("converged") is not True:
            t0 = time.perf_counter()
            dk_cl = _clean_deck("Ni4_Ni9", "SZ")
            dk_cl.title = "Clean Ferromagnetic Ni4(SZP)/Ni9(SZ)"
            dk_cl.control.default_basis = "SZP"
            for at in dk_cl.geometry:
                at.basis = "SZP" if at.is_active else "SZ"
            res_cl = drv.run_deck(dk_cl)
            sites["clean_references"][ld_clean_key] = {
                "total_energy_ha": round(float(res_cl["total_energy"]), 8),
                "converged": bool(res_cl["converged"]),
                "net_spin": clean_net_spins["Ni4_Ni9"],
            }
            print(f"[Stage 2] Clean {ld_clean_key}: {float(res_cl['total_energy']):.8f} Ha ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)
        e_cl_ld = float(sites["clean_references"][ld_clean_key]["total_energy_ha"])
        sp_ld = sites["single_point_refinements"].setdefault("DZP_NO_SZP_Ni", {})
        for sk in ("Ni4_Ni9_hollow_Ndown", "Ni4_Ni9_hollow_Odown", "Ni4_Ni9_bridge_Ndown", "Ni4_Ni9_top_Ndown"):
            if sk in sp_ld and sp_ld[sk].get("converged") is True:
                continue
            t0 = time.perf_counter()
            gm = sites["sites"][sk]["geometry_metrics"]
            dk_sz_warm, _, _ = _build_site_deck(sk, "SZ")
            for at in dk_sz_warm.geometry:
                if at.id == "N1":
                    at.xyz = list(gm["n_xyz_bohr"])
                elif at.id == "O1":
                    at.xyz = list(gm["o_xyz_bohr"])
            res_sz_warm = drv.run_deck(dk_sz_warm)
            dk_sp, _, _ = _build_site_deck(sk, "SZ")
            dk_sp.control.default_basis = "SZP"
            dk_sp.control.max_cycles = 2500
            for at in dk_sp.geometry:
                if at.id == "N1":
                    at.xyz = list(gm["n_xyz_bohr"])
                    at.basis = "DZP"
                elif at.id == "O1":
                    at.xyz = list(gm["o_xyz_bohr"])
                    at.basis = "DZP"
                elif at.is_active:
                    at.basis = "SZP"
                else:
                    at.basis = "SZ"
            warm_d = _project_warm_orbitals_cross_basis(dk_sz_warm, res_sz_warm, dk_sp)
            res_sp = drv.run_deck(dk_sp, warm_orbitals=warm_d)
            e_sp = float(res_sp["total_energy"])
            e_ads_sp = float(e_sp - e_cl_ld - e_gas_dzp)
            sp_ld[sk] = {
                "total_energy_ha": round(e_sp, 8),
                "converged": bool(res_sp["converged"]),
                "e_ads_ha": round(e_ads_sp, 6),
                "e_ads_ev": round(e_ads_sp * HARTREE_TO_EV, 4),
                "e_ads_kcal_mol": round(e_ads_sp * HARTREE_TO_KCAL_MOL, 3),
            }
            print(f"[Stage 2] {sk}//DZP_NO_SZP_Ni: E_ads={e_ads_sp*HARTREE_TO_EV:.3f} eV conv={res_sp['converged']} ({time.perf_counter()-t0:.2f}s)", flush=True)
            _save_json(sites_path, sites)

    # Mandatory Step 0.4 CVS-Delta-CASSCF & Koopmans Core-Level Binding Energies
    # (Gas NO Stage 1 + plaquette-matched Gas NO + Ni4/Ni9 hollow N-down vs O-down + NO*+O* + 1978 Ni5 + Ni2)
    core_targets = [
        "Ni2_bridge_Ndown",
        "Ni5_1978_hollow_Ndown_fixed370",
        "Ni5_1978_hollow_Odown_fixed370",
        "Ni4_Ni9_hollow_Ndown",
        "Ni4_Ni9_hollow_Odown",
        "Ni4_Ni9_bridge_Ndown_with_O_coads",
    ]
    gas_n1s_s1 = stage1_data["core_1s_gas"]["NO_SZ"]["N1"]
    gas_o1s_s1 = stage1_data["core_1s_gas"]["NO_SZ"]["O1"]
    cores["systems"]["NO_gas_SZ"] = {
        "N1": gas_n1s_s1,
        "O1": gas_o1s_s1,
        "N1s_koopmans_ev": stage1_data["species"]["NO"]["SZ"]["koopmans_1s_be_ev"].get("N1"),
        "O1s_koopmans_ev": stage1_data["species"]["NO"]["SZ"]["koopmans_1s_be_ev"].get("O1"),
    }
    if "NO_gas_SZ_plaquette_matched" not in cores["systems"]:
        n1s_m = compute_delta_casscf_core_1s_be(dk_gas_no_sz, "N1", warm_ground_state=res_gas_no_sz)
        o1s_m = compute_delta_casscf_core_1s_be(dk_gas_no_sz, "O1", warm_ground_state=res_gas_no_sz)
        cores["systems"]["NO_gas_SZ_plaquette_matched"] = {
            "N1": n1s_m,
            "O1": o1s_m,
            "N1s_koopmans_ev": no_matched_sz["koopmans_1s_be_ev"].get("N1"),
            "O1s_koopmans_ev": no_matched_sz["koopmans_1s_be_ev"].get("O1"),
        }
    gas_n1s_ref = cores["systems"]["NO_gas_SZ_plaquette_matched"]["N1"]
    gas_o1s_ref = cores["systems"]["NO_gas_SZ_plaquette_matched"]["O1"]
    _save_json(core_path, cores)

    for sk in core_targets:
        prev_rec = cores["systems"].get(sk, {})
        prev_n1 = prev_rec.get("N1", {})
        prev_o1 = prev_rec.get("O1", {})
        if prev_n1.get("converged") is True and prev_o1.get("converged") is True:
            continue
        t0 = time.perf_counter()
        base_name = sk.replace("_fixed370", "")
        dk_c, _, _ = _build_site_deck(base_name, "SZ")
        gm = sites["sites"][sk]["geometry_metrics"]
        for at in dk_c.geometry:
            if at.id == "N1":
                at.xyz = list(gm["n_xyz_bohr"])
            elif at.id == "O1":
                at.xyz = list(gm["o_xyz_bohr"])
            elif at.id == "O2" and "o2_xyz_bohr" in gm:
                at.xyz = list(gm["o2_xyz_bohr"])
        res_gs = drv.run_deck(dk_c)
        n1s_res = (
            prev_n1
            if prev_n1.get("converged") is True
            else compute_delta_casscf_core_1s_be(dk_c, "N1", warm_ground_state=res_gs, maxiter=500, gtol=1.0e-4)
        )
        o1s_res = (
            prev_o1
            if prev_o1.get("converged") is True
            else compute_delta_casscf_core_1s_be(dk_c, "O1", warm_ground_state=res_gs, maxiter=500, gtol=1.0e-4)
        )
        scls_koop = (
            prev_rec["koopmans_scls"]
            if isinstance(prev_rec.get("koopmans_scls"), dict)
            else compute_surface_core_level_shifts(res_gs, driver=drv, gas_state=res_gas_no_sz).to_dict()
        )
        cores["systems"][sk] = {
            "N1": n1s_res,
            "O1": o1s_res,
            "delta_N1s_vs_gas_cvs_ev": round(n1s_res["be_multiplet_avg_ev"] - gas_n1s_ref["be_multiplet_avg_ev"], 4),
            "delta_O1s_vs_gas_cvs_ev": round(o1s_res["be_multiplet_avg_ev"] - gas_o1s_ref["be_multiplet_avg_ev"], 4),
            "delta_N1s_vs_stage1_cas76_cvs_ev": round(n1s_res["be_multiplet_avg_ev"] - gas_n1s_s1["be_multiplet_avg_ev"], 4),
            "delta_O1s_vs_stage1_cas76_cvs_ev": round(o1s_res["be_multiplet_avg_ev"] - gas_o1s_s1["be_multiplet_avg_ev"], 4),
            "koopmans_scls": scls_koop,
        }
        print(
            f"[Stage 2 Core-1s] {sk}: N1s(CVS)={n1s_res['be_multiplet_avg_ev']:.3f} eV (conv={n1s_res['converged']}, Δ={cores['systems'][sk]['delta_N1s_vs_gas_cvs_ev']:+.3f}) | "
            f"O1s(CVS)={o1s_res['be_multiplet_avg_ev']:.3f} eV (conv={o1s_res['converged']}, Δ={cores['systems'][sk]['delta_O1s_vs_gas_cvs_ev']:+.3f}) ({time.perf_counter()-t0:.2f}s)",
            flush=True,
        )
        _save_json(core_path, cores)

    return sites, cores


# ---------------------------------------------------------------------------
# Stages 3 & 4 Shared Reaction-Path Helpers
# ---------------------------------------------------------------------------


def _rxn_deck(
    title: str,
    ads_atoms: Sequence[AtomConfig],
    reaction_type: str,
    net_spin: int,
    *,
    basis: str = "SZ",
    max_cycles: int = 350,
    convergence: float = 1.0e-6,
) -> CalculationDeck:
    a_ni, s_ni = _ni4_ni9_geometry(basis)
    dk = CalculationDeck(
        title=title,
        net_spin=int(net_spin),
        control=_surface_ctrl(basis, has_spectators=True, max_cycles=max_cycles, convergence=convergence),
        geometry=a_ni + [copy.deepcopy(a) for a in ads_atoms] + s_ni,
    )
    dk.control.target_spin = int(net_spin)
    dk.control.vb_orbital_specs = build_surface_reaction_vb_specs(dk, reaction_type)
    return dk


def _seed_cas11_11_deck(
    drv: LocalizedVBDriver,
    title: str,
    ads_atoms: Sequence[AtomConfig],
    *,
    net_spin: int = 3,
    basis: str = "SZ",
) -> CalculationDeck:
    """Build a CAS(11e,11o) deck warm-seeded from CAS(9e,10o) with the last dom_rxn inactive orbital promoted."""
    dk_910 = _rxn_deck(f"{title} (9,10 seed)", ads_atoms, "no_dissociation", net_spin=net_spin, basis=basis)
    st_910 = drv.run_deck(dk_910)
    orbs_910 = st_910.get("localized_orbitals_embedded", st_910.get("localized_orbitals"))
    dk_1111 = _rxn_deck(title, ads_atoms, "no_dissociation_cas11_11", net_spin=net_spin, basis=basis)
    if orbs_910 is not None:
        ni_ids = [a.id for a in dk_910.geometry if a.element == "Ni" and a.is_active]
        ads_ids = [a.id for a in dk_910.geometry if a.element != "Ni" and a.is_active]
        dom_rxn = set(ads_ids + ni_ids)
        specs_910 = list(dk_910.control.vb_orbital_specs or [])
        idx_prom = max(
            i for i, s in enumerate(specs_910)
            if s.get("role") == "inactive" and set(s.get("atoms", [])) == dom_rxn
        )
        orb_list = [np.asarray(v, dtype=float).copy() for v in orbs_910]
        if idx_prom < len(orb_list):
            orb_list.append(orb_list.pop(idx_prom))
        dk_1111._vb_restart_orbitals = np.array(orb_list, copy=True)
    return dk_1111


def _write_clean_reaction_yaml(yaml_name: str, deck: CalculationDeck) -> None:
    p = EXAMPLES_DIR / yaml_name
    d = copy.deepcopy(deck)
    if hasattr(d, "_vb_restart_orbitals"):
        delattr(d, "_vb_restart_orbitals")
    d.to_yaml(p)


def _ni_spin_summary(res: Mapping[str, Any], deck: CalculationDeck) -> Dict[str, Any]:
    """Extract per-atom Mulliken spin populations on active Ni centers from rdm1_ao_spin."""
    spins_ao = np.asarray(res["rdm1_ao_spin"], dtype=float)
    S = np.asarray(res["ao_overlap"], dtype=float)
    Pa_S = np.diag(spins_ao[0] @ S)
    Pb_S = np.diag(spins_ao[1] @ S)
    bi = res.get("basis_info") or {}
    iatomx = np.asarray(bi.get("iatomx", []), dtype=int)
    ni_spins: Dict[str, float] = {}
    tot_ni = 0.0
    for g1 in sorted(set(iatomx.tolist())):
        if 1 <= g1 <= len(deck.geometry):
            ac = deck.geometry[g1 - 1]
            aid = ac.id or f"{ac.element}{g1}"
            if ac.element.strip().capitalize() == "Ni":
                idx = np.where(iatomx == g1)[0]
                s_val = float(np.sum(Pa_S[idx]) - np.sum(Pb_S[idx]))
                ni_spins[aid] = round(s_val, 4)
                tot_ni += s_val
    return {"per_active_ni_spin": ni_spins, "total_active_ni_spin": round(tot_ni, 4)}


def _extract_rxn_state_record(
    res: Mapping[str, Any],
    deck: CalculationDeck,
    vib=None,
    grad_norm: Optional[float] = None,
) -> Dict[str, Any]:
    e_tot = float(res["total_energy"])
    mb = compute_mayer_bond_orders(res)
    by_id = {a.id: np.asarray(a.xyz, dtype=float) for a in deck.geometry}
    ads_coords = {a.id: [round(float(v), 6) for v in a.xyz] for a in deck.geometry if a.element != "Ni"}
    ni_ids = [a.id for a in deck.geometry if a.element == "Ni" and a.is_active]
    pair_bos = {}
    for a1 in ads_coords:
        pair_bos[f"sum_Ni_{a1}"] = round(sum(get_mayer_bond_order(mb, nid, a1) for nid in ni_ids), 4)
    ids_ads = list(ads_coords.keys())
    for i in range(len(ids_ads)):
        for j in range(i + 1, len(ids_ads)):
            pair_bos[f"{ids_ads[i]}-{ids_ads[j]}"] = round(get_mayer_bond_order(mb, ids_ads[i], ids_ads[j]), 4)
    dists = {}
    for i in range(len(ids_ads)):
        for j in range(i + 1, len(ids_ads)):
            dists[f"{ids_ads[i]}-{ids_ads[j]}"] = round(float(np.linalg.norm(by_id[ids_ads[i]] - by_id[ids_ads[j]])), 5)

    net_charges = res.get("net_charges") or {}
    kmap = res.get("koopmans_core_energies_ha") or {}
    koop_ev = {k: round(-float(v) * HARTREE_TO_EV, 4) for k, v in kmap.items() if k.endswith("_1s")}

    rec: Dict[str, Any] = {
        "converged": bool(res["converged"]),
        "total_energy_ha": round(e_tot, 8),
        "net_spin": int(deck.net_spin),
        "adsorbate_xyz_bohr": ads_coords,
        "inter_adsorbate_distances_bohr": dists,
        "mayer_bond_orders": pair_bos,
        "active_natural_occupations": [round(float(x), 4) for x in res.get("active_natural_occupations", [])],
        "net_charges_adsorbates": {aid: round(float(net_charges.get(aid, 0.0)), 4) for aid in ads_coords},
        "active_ni_spin": _ni_spin_summary(res, deck),
        "koopmans_1s_be_ev": koop_ev,
        "koopmans_method": "koopmans_orbital_energy",
        "expected_koopmans_offset_ev": 15.0,
    }
    if grad_norm is not None:
        rec["max_grad_norm_ha_bohr"] = round(float(grad_norm), 6)
    if vib is not None:
        freqs = sorted([round(float(m.frequency_cm), 2) for m in vib.vibrational_modes])
        th = _thermo_at_temps(vib, [300.0, 700.0], spin_mult=int(deck.net_spin) + 1, is_adsorbate=True)
        rec["vibrations"] = {
            "num_modes": int(vib.num_modes),
            "num_vibrational_modes": int(vib.num_vibrational_modes),
            "num_imaginary": int(vib.num_imaginary),
            "frequencies_cm": freqs,
            "zpve_kcal_mol": round(float(vib.thermochemistry.zero_point_energy_kcal), 4),
        }
        rec["thermochemistry"] = {
            "300K": th["300K"],
            "700K": th["700K"],
        }
    return rec


def _optimize_and_verify_min(
    drv: LocalizedVBDriver,
    deck: CalculationDeck,
    *,
    max_steps: int = 24,
    grad_tol: float = 1.2e-4,
) -> Tuple[CalculationDeck, Dict[str, Any], Any]:
    opt = optimize_geometry(deck, driver=drv, max_steps=max_steps, grad_tol=grad_tol, energy_tol=1.0e-7, step_limit=0.14, quiet=True)
    dk_opt = copy.deepcopy(opt.optimized_deck)
    warm = opt.final_state.get("localized_orbitals_embedded", opt.final_state.get("localized_orbitals"))
    if warm is not None:
        dk_opt._vb_restart_orbitals = warm
    vib = compute_vibrations(
        dk_opt,
        driver=drv,
        step_size=0.005,
        method="central",
        spin_multiplicity=int(dk_opt.net_spin) + 1,
        temperature_k=300.0,
        is_adsorbate=True,
        quiet=True,
    )
    for attempt in range(2):
        if int(vib.num_imaginary) == 0:
            break
        mode0 = np.asarray(vib.imaginary_modes[0].displacements, dtype=float)
        nrm = float(np.linalg.norm(mode0))
        if nrm < 1e-8:
            break
        mode0 = mode0 / nrm
        for idx_a, at in enumerate(dk_opt.geometry):
            if not at.fixed and not at.virtual:
                disp = 0.14 * mode0[idx_a]
                at.xyz = [float(at.xyz[k] + disp[k]) for k in range(3)]
        opt2 = optimize_geometry(dk_opt, driver=drv, max_steps=20, grad_tol=min(grad_tol, 1.0e-4), energy_tol=1.0e-7, step_limit=0.12, quiet=True)
        dk_opt = copy.deepcopy(opt2.optimized_deck)
        warm2 = opt2.final_state.get("localized_orbitals_embedded", opt2.final_state.get("localized_orbitals"))
        if warm2 is not None:
            dk_opt._vb_restart_orbitals = warm2
        vib = compute_vibrations(
            dk_opt,
            driver=drv,
            step_size=0.005,
            method="central",
            spin_multiplicity=int(dk_opt.net_spin) + 1,
            temperature_k=300.0,
            is_adsorbate=True,
            quiet=True,
        )
    res_f, g_f = drv.energy_and_gradient(dk_opt, warm_orbitals=getattr(dk_opt, "_vb_restart_orbitals", None))
    free_gnorm = max(
        float(np.linalg.norm(g_f[i])) for i, a in enumerate(dk_opt.geometry) if not a.fixed and not a.virtual
    )
    return dk_opt, res_f, (vib, free_gnorm)


def _pair_distance(deck: CalculationDeck, aid_a: str, aid_b: str) -> float:
    by_id = {a.id: np.asarray(a.xyz, dtype=float) for a in deck.geometry}
    return float(np.linalg.norm(by_id[aid_b] - by_id[aid_a]))


def _reactive_mode_analysis(
    deck: CalculationDeck,
    mode_obj: Any,
    reactive_pair: Tuple[str, str],
    *,
    mode_kind: str = "stretch",
    product_sign: int = 1,
    target_disp_vec: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, float]:
    """Orient imaginary normal mode toward product and measure reactive bond-stretch/tilt projection."""
    id_to_idx = {(a.id or f"{a.element}{i + 1}"): i for i, a in enumerate(deck.geometry)}
    ia = id_to_idx[reactive_pair[0]]
    ib = id_to_idx[reactive_pair[1]]
    ra = np.asarray(deck.geometry[ia].xyz, dtype=float)
    rb = np.asarray(deck.geometry[ib].xyz, dtype=float)
    vec_ab = rb - ra
    u_ab = vec_ab / max(float(np.linalg.norm(vec_ab)), 1e-12)

    disp = np.asarray(mode_obj.displacements, dtype=float).copy()
    disp_norm = max(float(np.linalg.norm(disp)), 1e-12)
    da = disp[ia]
    db = disp[ib]
    dr_proj = float(np.dot(db - da, u_ab))
    if mode_kind == "tilt" and target_disp_vec is not None:
        free_indices = [i for i, a in enumerate(deck.geometry) if not a.fixed and not a.virtual]
        disp_free = disp[free_indices].reshape(-1)
        tgt = np.asarray(target_disp_vec, dtype=float).reshape(-1)
        tgt_u = tgt / max(float(np.linalg.norm(tgt)), 1e-12)
        dot_t = float(np.dot(disp_free, tgt_u))
        if dot_t < 0.0:
            disp = -disp
            dot_t = -dot_t
            dr_proj = -dr_proj
        eta_stretch = abs(dr_proj) / (math.sqrt(2.0) * disp_norm)
        proj = abs(dot_t) / disp_norm
    elif mode_kind == "desorb_nn":
        # Product N2(g) has both larger z and shorter R_NN: orient along (+dz_com - dr_ab)
        if (float(da[2] + db[2]) - dr_proj) < 0.0:
            disp = -disp
            da = disp[ia]
            db = disp[ib]
            dr_proj = -dr_proj
        eta_stretch = abs(dr_proj) / (math.sqrt(2.0) * disp_norm)
        eta_z_com = abs(float(da[2] + db[2])) / (math.sqrt(2.0) * disp_norm)
        proj = float(math.hypot(eta_stretch, eta_z_com))
    else:
        if dr_proj * float(product_sign) < 0.0:
            disp = -disp
            da = disp[ia]
            db = disp[ib]
            dr_proj = -dr_proj
        eta_stretch = abs(dr_proj) / (math.sqrt(2.0) * disp_norm)
        proj = eta_stretch
    return float(proj), disp, float(eta_stretch)


def _validate_ts_gate(
    label: str,
    neb_res: Any,
    dk_ts: CalculationDeck,
    res_ts: Mapping[str, Any],
    vib_ts: Any,
    gnorm: float,
    e_react: float,
    e_prod: float,
    *,
    force_tol: float,
    reactive_pair: Tuple[str, str],
    mode_kind: str = "stretch",
    product_sign: int = 1,
    target_disp_vec: Optional[np.ndarray] = None,
    min_elongated_dist: Optional[float] = None,
    max_pair_dist: Optional[float] = None,
    min_mayer_bo: Optional[float] = None,
    max_mayer_bo: Optional[float] = None,
) -> Tuple[float, np.ndarray]:
    """Hard acceptance gate enforced BEFORE YAML export or IRC tracing."""
    if not bool(getattr(neb_res, "converged", False)):
        raise RuntimeError(f"TS Gate FAILED for {label}: CI-NEB did not converge (neb.converged=False).")
    if float(gnorm) > float(force_tol):
        raise RuntimeError(
            f"TS Gate FAILED for {label}: P-RFO max gradient {gnorm:.6e} > target {force_tol:.6e} Ha/Bohr."
        )
    if int(vib_ts.num_imaginary) != 1:
        raise RuntimeError(
            f"TS Gate FAILED for {label}: expected num_imaginary == 1, got {vib_ts.num_imaginary} "
            f"(freqs={[round(float(m.frequency_cm), 2) for m in vib_ts.vibrational_modes]})."
        )
    imag_freq = float(vib_ts.imaginary_modes[0].frequency_cm)
    if imag_freq >= -30.0:
        raise RuntimeError(
            f"TS Gate FAILED for {label}: imaginary frequency {imag_freq:.2f} cm^-1 too shallow (>= -30 cm^-1)."
        )

    proj, oriented_disp, eta_stretch = _reactive_mode_analysis(
        dk_ts,
        vib_ts.imaginary_modes[0],
        reactive_pair,
        mode_kind=mode_kind,
        product_sign=product_sign,
        target_disp_vec=target_disp_vec,
    )
    if mode_kind == "desorb_nn":
        id_to_idx = {(a.id or f"{a.element}{i + 1}"): i for i, a in enumerate(dk_ts.geometry)}
        ia, ib = id_to_idx[reactive_pair[0]], id_to_idx[reactive_pair[1]]
        eta_z_com = abs(float(oriented_disp[ia, 2] + oriented_disp[ib, 2])) / (
            math.sqrt(2.0) * max(float(np.linalg.norm(oriented_disp)), 1e-12)
        )
        if proj < 0.50 or not (eta_stretch >= 0.15 or eta_z_com >= 0.35):
            raise RuntimeError(
                f"TS Gate FAILED for {label}: imaginary mode lacks N-N / desorption character "
                f"(proj={proj:.3f}, eta_NN={eta_stretch:.3f}, eta_z={eta_z_com:.3f})."
            )
    elif proj < 0.35:
        kind_desc = "tilt" if mode_kind == "tilt" else "stretch"
        raise RuntimeError(
            f"TS Gate FAILED for {label}: imaginary mode {imag_freq:.1f} cm^-1 is not predominantly "
            f"{reactive_pair[0]}-{reactive_pair[1]} {kind_desc} (proj={proj:.3f} < 0.35)."
        )

    r_pair = _pair_distance(dk_ts, reactive_pair[0], reactive_pair[1])
    if min_elongated_dist is not None and r_pair < float(min_elongated_dist):
        raise RuntimeError(
            f"TS Gate FAILED for {label}: {reactive_pair[0]}-{reactive_pair[1]} distance {r_pair:.4f} Bohr "
            f"< required elongated minimum {min_elongated_dist:.4f} Bohr."
        )
    if max_pair_dist is not None and r_pair > float(max_pair_dist):
        raise RuntimeError(
            f"TS Gate FAILED for {label}: {reactive_pair[0]}-{reactive_pair[1]} distance {r_pair:.4f} Bohr "
            f"> required molecular maximum {max_pair_dist:.4f} Bohr."
        )

    mayer_ab = get_mayer_bond_order(compute_mayer_bond_orders(res_ts), reactive_pair[0], reactive_pair[1])
    if min_mayer_bo is not None and mayer_ab < float(min_mayer_bo):
        raise RuntimeError(
            f"TS Gate FAILED for {label}: Mayer BO({reactive_pair[0]}-{reactive_pair[1]})={mayer_ab:.4f} "
            f"< {min_mayer_bo:.4f}."
        )
    if max_mayer_bo is not None and mayer_ab > float(max_mayer_bo):
        raise RuntimeError(
            f"TS Gate FAILED for {label}: Mayer BO({reactive_pair[0]}-{reactive_pair[1]})={mayer_ab:.4f} "
            f"> {max_mayer_bo:.4f}."
        )

    e_ts = float(res_ts["total_energy"])
    if e_ts <= max(float(e_react), float(e_prod)) - 1.0e-5:
        raise RuntimeError(
            f"TS Gate FAILED for {label}: TS energy {e_ts:.8f} is not above endpoints "
            f"(react={e_react:.8f}, prod={e_prod:.8f})."
        )

    return float(proj), oriented_disp


def _refine_ts_and_verify(
    drv: LocalizedVBDriver,
    ts_guess: CalculationDeck,
    *,
    force_tol: float = 1.2e-4,
    max_cycles: int = 20,
) -> Tuple[CalculationDeck, Dict[str, Any], Any, np.ndarray]:
    dk_cur = copy.deepcopy(ts_guess)
    if getattr(dk_cur, "_vb_restart_orbitals", None) is None:
        st0 = drv.run_deck(dk_cur)
        dk_cur._vb_restart_orbitals = st0.get("localized_orbitals_embedded", st0.get("localized_orbitals"))

    vib = None
    H_mw_final = None
    res_f = None
    gnorm = 0.0
    for attempt in range(2):
        H0, _, _ = compute_hessian(
            dk_cur,
            driver=drv,
            step_size=0.005,
            method="forward",
            use_analytical_gradients=True,
            quiet=True,
        )
        prfo = refine_saddle_prfo(
            dk_cur,
            driver=drv,
            max_cycles=max_cycles,
            force_tol=force_tol,
            step_size=0.005,
            trust_radius=0.12,
            hessian_recalc=6,
            initial_hessian=H0,
            hessian_method="forward",
            quiet=True,
        )
        dk_cur = copy.deepcopy(prfo.saddle_deck)
        if prfo.saddle_state is not None and prfo.saddle_state.converged:
            warm_s = prfo.saddle_state.get(
                "localized_orbitals_embedded",
                prfo.saddle_state.get("localized_orbitals"),
            )
            if warm_s is not None:
                dk_cur._vb_restart_orbitals = warm_s
        st_ts, g_ts = drv.energy_and_gradient(dk_cur)
        warm_ts = st_ts.get("localized_orbitals_embedded", st_ts.get("localized_orbitals"))
        if warm_ts is not None:
            dk_cur._vb_restart_orbitals = warm_ts
        vib = compute_vibrations(
            dk_cur,
            driver=drv,
            step_size=0.005,
            method="central",
            spin_multiplicity=int(dk_cur.net_spin) + 1,
            temperature_k=300.0,
            is_adsorbate=True,
            quiet=True,
        )
        res_f = st_ts
        gnorm = max(
            float(np.linalg.norm(g_ts[i]))
            for i, a in enumerate(dk_cur.geometry)
            if not a.fixed and not a.virtual
        )
        H_mw_final = np.asarray(vib.hessian_mass_weighted, dtype=float)
        if int(vib.num_imaginary) == 1:
            break
        if attempt == 0 and int(vib.num_imaginary) > 1:
            # Displace slightly along the second imaginary mode (index 1) to escape higher-order hilltop
            mode_sec = np.asarray(vib.imaginary_modes[1].displacements, dtype=float)
            nrm = float(np.linalg.norm(mode_sec))
            if nrm > 1e-8:
                mode_sec = mode_sec / nrm
                for idx_a, at in enumerate(dk_cur.geometry):
                    if not at.fixed and not at.virtual:
                        at.xyz = [float(at.xyz[k] + 0.10 * mode_sec[idx_a, k]) for k in range(3)]
        else:
            break
    return dk_cur, res_f, (vib, gnorm), H_mw_final


def _ads_rmsd_bohr(rec_or_deck: Any, ref_deck: Optional[CalculationDeck]) -> Optional[float]:
    if ref_deck is None:
        return None
    if isinstance(rec_or_deck, Mapping):
        coords_a = {str(k): np.asarray(v, dtype=float) for k, v in rec_or_deck.get("adsorbate_xyz_bohr", {}).items()}
    else:
        coords_a = {
            (a.id or f"{a.element}{i + 1}"): np.asarray(a.xyz, dtype=float)
            for i, a in enumerate(rec_or_deck.geometry)
            if not a.fixed and not a.virtual
        }
    coords_b = {
        (a.id or f"{a.element}{i + 1}"): np.asarray(a.xyz, dtype=float)
        for i, a in enumerate(ref_deck.geometry)
        if not a.fixed and not a.virtual
    }
    shared = sorted(set(coords_a) & set(coords_b))
    if not shared:
        return None
    sq = [float(np.sum((coords_a[k] - coords_b[k]) ** 2)) for k in shared]
    return float(math.sqrt(sum(sq) / float(len(shared))))


def _trace_and_analyze_irc(
    drv: LocalizedVBDriver,
    ts_deck: CalculationDeck,
    initial_hessian_mw: np.ndarray,
    *,
    normal_mode: Optional[np.ndarray] = None,
    imag_freq_cm: Optional[float] = None,
    dk_react: Optional[CalculationDeck] = None,
    dk_prod: Optional[CalculationDeck] = None,
    step_size: float = 0.24,
    max_steps: int = 32,
    grad_tol: float = 5.0e-4,
) -> Dict[str, Any]:
    irc = compute_irc(
        ts_deck,
        driver=drv,
        step_size=step_size,
        max_steps=max_steps,
        direction="both",
        grad_tol=grad_tol,
        energy_tol=1.0e-6,
        normal_mode=normal_mode,
        finite_diff_step=0.005,
        warm_restart=True,
        quiet=True,
        integrator="lqa",
        initial_hessian_mw=initial_hessian_mw,
    )
    pts_out: List[Dict[str, Any]] = []
    warm = getattr(ts_deck, "_vb_restart_orbitals", None)
    e_ts = float(irc.ts_energy)
    end_decks: List[Tuple[CalculationDeck, Any]] = []
    for pt in irc.points:
        dk_p = copy.deepcopy(ts_deck)
        for a, gdict in zip(dk_p.geometry, pt.geometry):
            a.xyz = list(gdict["xyz"])
        res_p = getattr(pt, "state", None)
        if res_p is None:
            res_p = drv.run_deck(dk_p, warm_orbitals=warm)
        warm = res_p.get("localized_orbitals_embedded", res_p.get("localized_orbitals"))
        rec_p = _extract_rxn_state_record(res_p, dk_p, grad_norm=pt.grad_norm)
        rec_p["step"] = int(pt.step)
        rec_p["direction"] = str(pt.direction)
        rec_p["s_amu_bohr"] = round(float(pt.s), 5)
        rec_p["irc_energy_ha"] = round(float(pt.energy), 8)
        rec_p["delta_e_vs_ts_kcal_mol"] = round((float(pt.energy) - e_ts) * HARTREE_TO_KCAL_MOL, 3)
        rec_p["delta_e_vs_ts_ev"] = round((float(pt.energy) - e_ts) * HARTREE_TO_EV, 4)
        pts_out.append(rec_p)
        end_decks.append((dk_p, warm))

    # Check monotonicity of both IRC branches away from TS
    rev_e = [float(p.energy) for p in irc.reverse_points]
    fwd_e = [float(p.energy) for p in irc.forward_points]
    mono_rev = len(rev_e) >= 2 and all(rev_e[i] <= rev_e[i - 1] + 2.5e-6 for i in range(1, len(rev_e)))
    mono_fwd = len(fwd_e) >= 2 and all(fwd_e[i] <= fwd_e[i - 1] + 2.5e-6 for i in range(1, len(fwd_e)))

    def _endpoint_basin_info(
        rec_end: Mapping[str, Any],
        dk_warm_pair: Optional[Tuple[CalculationDeck, Any]],
    ) -> Dict[str, Any]:
        rmsd_r = _ads_rmsd_bohr(rec_end, dk_react)
        rmsd_p = _ads_rmsd_bohr(rec_end, dk_prod)
        info: Dict[str, Any] = {
            "s_amu_bohr": rec_end.get("s_amu_bohr"),
            "delta_e_vs_ts_kcal_mol": rec_end.get("delta_e_vs_ts_kcal_mol"),
            "inter_adsorbate_distances_bohr": rec_end.get("inter_adsorbate_distances_bohr", {}),
            "mayer_bond_orders": rec_end.get("mayer_bond_orders", {}),
            "max_grad_norm_ha_bohr": rec_end.get("max_grad_norm_ha_bohr"),
            "rmsd_to_reactant_bohr": round(rmsd_r, 4) if rmsd_r is not None else None,
            "rmsd_to_product_bohr": round(rmsd_p, 4) if rmsd_p is not None else None,
        }
        if dk_react is not None and dk_prod is not None and rec_end:
            max_z = max(float(v[2]) for v in rec_end.get("adsorbate_xyz_bohr", {}).values())
            end_grad = float(rec_end.get("max_grad_norm_ha_bohr") or 0.0)
            if max_z < 5.5 and end_grad > grad_tol and dk_warm_pair is not None:
                dk_q = copy.deepcopy(dk_warm_pair[0])
                if dk_warm_pair[1] is not None:
                    dk_q._vb_restart_orbitals = dk_warm_pair[1]
                opt_q = optimize_geometry(
                    dk_q,
                    driver=drv,
                    max_steps=14,
                    grad_tol=3.0e-4,
                    energy_tol=1.0e-7,
                    step_limit=0.14,
                    quiet=True,
                )
                q_e = float(opt_q.final_energy)
                q_r = _ads_rmsd_bohr(opt_q.optimized_deck, dk_react)
                q_p = _ads_rmsd_bohr(opt_q.optimized_deck, dk_prod)
            else:
                q_e = float(rec_end["irc_energy_ha"])
                q_r = rmsd_r
                q_p = rmsd_p
            info["quenched_energy_ha"] = round(q_e, 8)
            info["quenched_rmsd_to_reactant_bohr"] = round(q_r, 4) if q_r is not None else None
            info["quenched_rmsd_to_product_bohr"] = round(q_p, 4) if q_p is not None else None
        return info

    rev_end = pts_out[0] if pts_out else {}
    fwd_end = pts_out[-1] if pts_out else {}
    rev_info = _endpoint_basin_info(rev_end, end_decks[0] if end_decks else None)
    fwd_info = _endpoint_basin_info(fwd_end, end_decks[-1] if end_decks else None)

    confirmed = True
    if dk_react is not None and dk_prod is not None:
        q_rr = rev_info.get("quenched_rmsd_to_reactant_bohr")
        q_rp = rev_info.get("quenched_rmsd_to_product_bohr")
        q_fr = fwd_info.get("quenched_rmsd_to_reactant_bohr")
        q_fp = fwd_info.get("quenched_rmsd_to_product_bohr")
        confirmed = bool(
            q_rr is not None and q_rp is not None and q_fr is not None and q_fp is not None
            and q_rr < q_rp and q_fp < q_fr
        )
        if not confirmed:
            raise RuntimeError(
                f"IRC connectivity check FAILED: rev={rev_info}, fwd={fwd_info}"
            )

    init_freq = float(
        irc.initial_mode_frequency_cm
        if irc.initial_mode_frequency_cm is not None
        else (imag_freq_cm or 0.0)
    )
    return {
        "ts_energy_ha": round(e_ts, 8),
        "initial_mode_frequency_cm": round(init_freq, 2),
        "num_points": len(pts_out),
        "num_reverse_points": len(irc.reverse_points),
        "num_forward_points": len(irc.forward_points),
        "monotonic_reverse": bool(mono_rev),
        "monotonic_forward": bool(mono_fwd),
        "confirmed_reactant_product_connectivity": bool(confirmed),
        "barrier_forward_kcal_mol": round(float(irc.barrier_forward_kcal), 3),
        "barrier_reverse_kcal_mol": round(float(irc.barrier_reverse_kcal), 3),
        "reaction_energy_kcal_mol": round(float(irc.reaction_energy_kcal), 3),
        "basin_connectivity": {
            "reverse_end": rev_info,
            "forward_end": fwd_info,
        },
        "points": pts_out,
    }


def _warm_deck(drv: LocalizedVBDriver, deck: CalculationDeck) -> float:
    """Evaluate or reuse a converged state so ._vb_restart_orbitals is populated."""
    warm = getattr(deck, "_vb_restart_orbitals", None)
    res = drv.run_deck(deck, warm_orbitals=warm)
    orb = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
    if orb is not None:
        deck._vb_restart_orbitals = orb
    return float(res["total_energy"])


def _run_idpp_neb_prfo_irc(
    drv: LocalizedVBDriver,
    out_path: Path,
    data: Dict[str, Any],
    sp_dict: Dict[str, Any],
    ts_key: str,
    irc_parent: Dict[str, Any],
    irc_key: str,
    *,
    label: str,
    dk_react: CalculationDeck,
    dk_prod: CalculationDeck,
    waypoint_coords: Optional[Mapping[str, Sequence[float]]] = None,
    num_images: int = 5,
    k_spring: float = 0.10,
    max_neb_iters: int = 55,
    neb_force_tol: float = 0.003,
    neb_step_limit: float = 0.08,
    prfo_force_tol: float = 1.5e-4,
    max_prfo_cycles: int = 30,
    reactive_pair: Tuple[str, str],
    mode_kind: str = "stretch",
    product_sign: int = 1,
    min_elongated_dist: Optional[float] = None,
    max_pair_dist: Optional[float] = None,
    min_mayer_bo: Optional[float] = None,
    max_mayer_bo: Optional[float] = None,
    yaml_name: Optional[str] = None,
    irc_step_size: float = 0.24,
    irc_max_steps: int = 32,
    irc_grad_tol: float = 5.0e-4,
    e_rel_ref_ha: Optional[float] = None,
    summary_tag: str = "[Stage]",
    seed_mode: str = "auto",
    sheet_guard: Optional[Dict[str, Any]] = None,
) -> None:
    """Run IDPP-seeded L-BFGS CI-NEB -> P-RFO -> Gate check -> YAML -> LQA IRC."""
    irc_target = irc_parent.get(irc_key, {})
    if ts_key in sp_dict and bool(irc_target):
        return

    oriented_mode_ts: Optional[np.ndarray] = None
    imag_freq_ts: Optional[float] = None
    H_ts_mw: Optional[np.ndarray] = None
    dk_ts: Optional[CalculationDeck] = None
    target_disp_vec: Optional[np.ndarray] = None
    if mode_kind == "tilt":
        free_react = np.concatenate([np.asarray(a.xyz, dtype=float) for a in dk_react.geometry if not a.fixed and not a.virtual])
        free_prod = np.concatenate([np.asarray(a.xyz, dtype=float) for a in dk_prod.geometry if not a.fixed and not a.virtual])
        target_disp_vec = free_prod - free_react

    def _collect_neb_ni_spins(neb_obj: Any) -> Tuple[List[Optional[Dict[str, Any]]], List[Optional[float]]]:
        states = list(getattr(neb_obj, "final_states", None) or [])
        imgs = list(getattr(neb_obj, "images", None) or [])
        per_img: List[Optional[Dict[str, Any]]] = []
        tot_img: List[Optional[float]] = []
        for idx_i, img_i in enumerate(imgs):
            st_i = states[idx_i] if idx_i < len(states) else None
            if st_i is None:
                per_img.append(None)
                tot_img.append(None)
            else:
                ns_i = _ni_spin_summary(st_i, img_i)
                per_img.append(ns_i)
                tot_img.append(ns_i["total_active_ni_spin"])
        return per_img, tot_img

    def _record_ts_failure(reason: str, neb_obj: Any = None, extra: Optional[Dict[str, Any]] = None) -> None:
        fails = data.setdefault("failed_attempts", {})
        rec_fail: Dict[str, Any] = {
            "label": label,
            "reason": reason,
        }
        if neb_obj is not None:
            rec_fail["neb_converged"] = bool(getattr(neb_obj, "converged", False))
            rec_fail["neb_num_iterations"] = int(getattr(neb_obj, "num_iterations", 0))
            f_fin = getattr(neb_obj, "final_max_force", None)
            rec_fail["neb_final_max_force"] = round(float(f_fin), 6) if f_fin is not None else None
            rec_fail["neb_energies_ha"] = [round(float(e), 8) for e in getattr(neb_obj, "energies", [])]
            per_img_s, tot_img_s = _collect_neb_ni_spins(neb_obj)
            if any(x is not None for x in tot_img_s):
                rec_fail["neb_images_active_ni_spin"] = per_img_s
                rec_fail["neb_images_total_active_ni_spin"] = tot_img_s
            sg_rep = getattr(neb_obj, "sheet_guard_report", None)
            if sg_rep is not None:
                rec_fail["sheet_guard_report"] = sg_rep
        if extra:
            rec_fail.update(extra)
        fails[ts_key] = rec_fail
        _save_json(out_path, data)

    if ts_key not in sp_dict:
        t0 = time.perf_counter()
        e_react = _warm_deck(drv, dk_react)
        e_prod = _warm_deck(drv, dk_prod)
        init_imgs = interpolate_idpp_images(
            dk_react,
            dk_prod,
            num_images=num_images,
            waypoint_coords=waypoint_coords,
        )
        def _neb_cb(it_idx: int, e_list: List[float], fmax: float) -> None:
            print(
                f"{summary_tag} {ts_key} NEB iter {it_idx:02d}: maxF={fmax:.5f} Ha/Bohr | "
                f"dE_eV={[round((e - e_react) * HARTREE_TO_EV, 3) for e in e_list]}",
                flush=True,
            )

        neb = neb_search(
            dk_react,
            dk_prod,
            num_images=num_images,
            driver=drv,
            k_spring=k_spring,
            max_iterations=max_neb_iters,
            force_tol=neb_force_tol,
            step_limit=neb_step_limit,
            climb=True,
            warm_restart=True,
            callback=_neb_cb,
            quiet=True,
            initial_images=init_imgs,
            optimizer="lbfgs",
            climb_activation_tol=0.12,
            seed_mode=seed_mode,
            sheet_guard=sheet_guard,
        )
        if not bool(neb.converged):
            f_fin = getattr(neb, "final_max_force", None)
            f_str = f"{float(f_fin):.5f}" if f_fin is not None else "n/a"
            sg_rep = getattr(neb, "sheet_guard_report", None)
            sg_stop = sg_rep.get("stop_reason") if isinstance(sg_rep, dict) else None
            msg = (
                f"TS Gate FAILED for {label}: CI-NEB did not converge in {neb.num_iterations} iters "
                f"(max_force={f_str} > {neb_force_tol}, energies={[round(float(e), 8) for e in neb.energies]}"
                + (f", sheet_guard={sg_stop}" if sg_stop else "")
                + ")."
            )
            _record_ts_failure(msg, neb_obj=neb)
            raise RuntimeError(msg)

        ts_idx = int(neb.transition_state_index)
        dk_ts_guess = copy.deepcopy(neb.images[ts_idx])
        if getattr(dk_ts_guess, "_vb_restart_orbitals", None) is None and getattr(neb, "final_states", None):
            st_ts_neb = neb.final_states[ts_idx]
            if st_ts_neb is not None:
                orb_neb = st_ts_neb.get("localized_orbitals_embedded", st_ts_neb.get("localized_orbitals"))
                if orb_neb is not None:
                    dk_ts_guess._vb_restart_orbitals = orb_neb

        dk_ts, res_ts, (vib_ts, gn_ts), H_ts_mw = _refine_ts_and_verify(
            drv, dk_ts_guess, force_tol=prfo_force_tol, max_cycles=max_prfo_cycles
        )
        r_ab_diag = _pair_distance(dk_ts, reactive_pair[0], reactive_pair[1])
        vib_freqs_diag = [round(float(m.frequency_cm), 1) for m in vib_ts.modes if not m.is_tr_mode]
        print(
            f"{summary_tag} {ts_key} P-RFO check: E={float(res_ts['total_energy']):.8f} Ha | "
            f"gmax={gn_ts:.2e} | n_imag={vib_ts.num_imaginary} | "
            f"R({reactive_pair[0]}-{reactive_pair[1]})={r_ab_diag:.4f} | freqs={vib_freqs_diag}",
            flush=True,
        )
        try:
            proj, oriented_mode_ts = _validate_ts_gate(
                label,
                neb,
                dk_ts,
                res_ts,
                vib_ts,
                gn_ts,
                e_react,
                e_prod,
                force_tol=prfo_force_tol,
                reactive_pair=reactive_pair,
                mode_kind=mode_kind,
                product_sign=product_sign,
                target_disp_vec=target_disp_vec,
                min_elongated_dist=min_elongated_dist,
                max_pair_dist=max_pair_dist,
                min_mayer_bo=min_mayer_bo,
                max_mayer_bo=max_mayer_bo,
            )
        except Exception as exc:
            _record_ts_failure(
                str(exc),
                neb_obj=neb,
                extra={"prfo_record": _extract_rxn_state_record(res_ts, dk_ts, vib=vib_ts, grad_norm=gn_ts)},
            )
            raise
        imag_freq_ts = float(vib_ts.imaginary_modes[0].frequency_cm)

        # Gate passed — export YAML and record stationary point
        if yaml_name is not None:
            _write_clean_reaction_yaml(yaml_name, dk_ts)

        rec_ts = _extract_rxn_state_record(res_ts, dk_ts, vib=vib_ts, grad_norm=gn_ts)
        rec_ts["neb_images_energies_ha"] = [round(float(e), 8) for e in neb.energies]
        per_img_s, tot_img_s = _collect_neb_ni_spins(neb)
        if any(x is not None for x in tot_img_s):
            rec_ts["neb_images_active_ni_spin"] = per_img_s
            rec_ts["neb_images_total_active_ni_spin"] = tot_img_s
        rec_ts["neb_converged"] = bool(neb.converged)
        rec_ts["imag_mode_reactive_projection"] = round(float(proj), 4)
        rec_ts["idpp_seeded"] = True
        rec_ts["neb_optimizer"] = "lbfgs"
        if getattr(neb, "sheet_guard_report", None) is not None:
            rec_ts["sheet_guard_report"] = neb.sheet_guard_report
        if e_rel_ref_ha is not None:
            rec_ts["e_rel_vs_reactant_ev"] = round((rec_ts["total_energy_ha"] - float(e_rel_ref_ha)) * HARTREE_TO_EV, 4)
            rec_ts["e_rel_vs_reactant_kcal_mol"] = round((rec_ts["total_energy_ha"] - float(e_rel_ref_ha)) * HARTREE_TO_KCAL_MOL, 3)
        if ts_key == "TS_diss":
            rec_ts["e_rel_vs_eta2_ev"] = round((rec_ts["total_energy_ha"] - float(e_react)) * HARTREE_TO_EV, 4)
            rec_ts["e_rel_vs_eta2_kcal_mol"] = round((rec_ts["total_energy_ha"] - float(e_react)) * HARTREE_TO_KCAL_MOL, 3)
        elif ts_key == "TS_tilt":
            rec_ts["e_rel_vs_eta2_ev"] = round((rec_ts["total_energy_ha"] - float(e_prod)) * HARTREE_TO_EV, 4)
            rec_ts["e_rel_vs_eta2_kcal_mol"] = round((rec_ts["total_energy_ha"] - float(e_prod)) * HARTREE_TO_KCAL_MOL, 3)

        sp_dict[ts_key] = rec_ts
        r_ab = _pair_distance(dk_ts, reactive_pair[0], reactive_pair[1])
        ea_disp = (rec_ts["total_energy_ha"] - e_react) * HARTREE_TO_EV
        print(
            f"{summary_tag} {ts_key}: E={rec_ts['total_energy_ha']:.8f} Ha (Ea_f={ea_disp:+.3f} eV) | "
            f"R({reactive_pair[0]}-{reactive_pair[1]})={r_ab:.4f} Bohr | n_imag={vib_ts.num_imaginary} "
            f"| proj={proj:.3f} | gmax={gn_ts:.2e} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        _save_json(out_path, data)
    else:
        # Resume IRC from already validated & checkpointed TS
        dk_ts = copy.deepcopy(dk_react)
        xyz_ts = sp_dict[ts_key]["adsorbate_xyz_bohr"]
        for a in dk_ts.geometry:
            if a.id in xyz_ts:
                a.xyz = list(xyz_ts[a.id])
        _warm_deck(drv, dk_ts)
        vib_ts = compute_vibrations(
            dk_ts,
            driver=drv,
            step_size=0.005,
            method="central",
            spin_multiplicity=int(dk_ts.net_spin) + 1,
            temperature_k=300.0,
            is_adsorbate=True,
            quiet=True,
        )
        if int(vib_ts.num_imaginary) != 1:
            raise RuntimeError(f"Saved TS {ts_key} failed validation on resume: num_imaginary={vib_ts.num_imaginary}")
        imag_freq_ts = float(vib_ts.imaginary_modes[0].frequency_cm)
        _, oriented_mode_ts, _ = _reactive_mode_analysis(
            dk_ts,
            vib_ts.imaginary_modes[0],
            reactive_pair,
            mode_kind=mode_kind,
            product_sign=product_sign,
            target_disp_vec=target_disp_vec,
        )
        H_ts_mw = np.asarray(vib_ts.hessian_mass_weighted, dtype=float)

    t1 = time.perf_counter()
    try:
        irc_res = _trace_and_analyze_irc(
            drv,
            dk_ts,
            H_ts_mw,
            normal_mode=oriented_mode_ts,
            imag_freq_cm=imag_freq_ts,
            dk_react=dk_react,
            dk_prod=dk_prod,
            step_size=irc_step_size,
            max_steps=irc_max_steps,
            grad_tol=irc_grad_tol,
        )
        if not (
            bool(irc_res.get("monotonic_reverse"))
            and bool(irc_res.get("monotonic_forward"))
            and bool(irc_res.get("confirmed_reactant_product_connectivity"))
        ):
            raise RuntimeError(
                f"IRC Gate FAILED for {label}: mono=({irc_res.get('monotonic_reverse')}, "
                f"{irc_res.get('monotonic_forward')}), conn={irc_res.get('confirmed_reactant_product_connectivity')}"
            )
    except Exception as exc:
        ts_rec_fail = sp_dict.pop(ts_key, None)
        extra_fail: Dict[str, Any] = {}
        if ts_rec_fail is not None:
            extra_fail["prfo_record"] = ts_rec_fail
            sg_fail = ts_rec_fail.get("sheet_guard_report")
            if sg_fail is not None:
                extra_fail["sheet_guard_report"] = sg_fail
        _record_ts_failure(str(exc), extra=extra_fail)
        raise
    irc_parent[irc_key] = irc_res
    print(
        f"{summary_tag} {ts_key} LQA IRC: {irc_res['num_points']} pts "
        f"(rev={irc_res['num_reverse_points']}, fwd={irc_res['num_forward_points']}) | "
        f"mono=({irc_res['monotonic_reverse']}, {irc_res['monotonic_forward']}) | "
        f"conn={irc_res['confirmed_reactant_product_connectivity']} | "
        f"Ea_fwd={irc_res['barrier_forward_kcal_mol']:.2f} kcal/mol ({time.perf_counter()-t1:.1f}s)",
        flush=True,
    )
    _save_json(out_path, data)


def _basis_sp_suite(
    drv: LocalizedVBDriver,
    stationary_decks: Mapping[str, Tuple[CalculationDeck, Mapping[str, Any]]],
    reaction_type: str,
) -> Dict[str, Dict[str, Any]]:
    """Run SZP and locally-dense DZP_ads_SZP_Ni single points via exact L2 warm orbital projection."""
    out: Dict[str, Dict[str, Any]] = {}
    for tier in ("SZP", "DZP_ads_SZP_Ni"):
        tier_res: Dict[str, Any] = {}
        for label, (dk_sz, res_sz) in stationary_decks.items():
            dk_t = copy.deepcopy(dk_sz)
            dk_t.control.max_cycles = 2500
            if tier == "SZP":
                dk_t.control.default_basis = "SZP"
                for a in dk_t.geometry:
                    a.basis = "SZP"
            else:
                dk_t.control.default_basis = "SZP"
                for a in dk_t.geometry:
                    if a.element != "Ni":
                        a.basis = "DZP"
                    elif a.is_active:
                        a.basis = "SZP"
                    else:
                        a.basis = "SZ"
            dk_t.control.vb_orbital_specs = build_surface_reaction_vb_specs(dk_t, reaction_type)
            warm_p = _project_warm_orbitals_cross_basis(dk_sz, res_sz, dk_t)
            res_p = drv.run_deck(dk_t, warm_orbitals=warm_p)
            tier_res[label] = {
                "total_energy_ha": round(float(res_p["total_energy"]), 8),
                "converged": bool(res_p["converged"]),
                "cycles": int(res_p["cycles"]),
            }
        out[tier] = tier_res
    return out


# ---------------------------------------------------------------------------
# Stage 3: Elementary NO* -> N* + O* Dissociation Pathway & IRC
# ---------------------------------------------------------------------------


def run_stage3_dissociation(
    stage1: Mapping[str, Any],
    stage2: Mapping[str, Any],
    cores_s2: Mapping[str, Any],
    *,
    force: bool = False,
    cas11_11: bool = False,
    minima_only: bool = False,
    ts_tilt_only: bool = False,
) -> Dict[str, Any]:
    rxn_type = "no_dissociation_cas11_11" if cas11_11 else "no_dissociation"
    out_path = OUT_DIR / ("stage3_no_dissociation_cas11_11.json" if cas11_11 else "stage3_no_dissociation.json")
    s3_ref_910 = _load_json(OUT_DIR / "stage3_no_dissociation.json") if cas11_11 else {}
    sp_ref_910 = s3_ref_910.get("stationary_points", {})

    data = _load_json(out_path) if not force else {}
    data.setdefault("metadata", {
        "stage": (
            "Stage 3 Restart: NO* -> N* + O* Elementary Dissociation on Ferromagnetic Ni4/Ni9(100) [CAS(11e, 11o)]"
            if cas11_11
            else "Stage 3: NO* -> N* + O* Elementary Dissociation on Ferromagnetic Ni4/Ni9(100)"
        ),
        "dissertation_year": 1978,
        "lattice_constant_bohr": 4.71,
        "active_space": (
            "CAS(11e, 11o) reaction-invariant (no_dissociation_cas11_11)"
            if cas11_11
            else "CAS(9e, 10o) reaction-invariant (no_dissociation)"
        ),
        "partition": "38 core + 20 inactive + 11 active + 1 virtual (nao=70)" if cas11_11 else "38 core + 21 inactive + 10 active + 1 virtual (nao=70)",
        "reactive_spin_sector": "net_spin = 3 (7 alpha, 4 beta; S = 3/2)" if cas11_11 else "net_spin = 3 (6 alpha, 3 beta; S = 3/2)",
        "experimental_report_only": {
            "clean_ni100_ea_ev": "0.4-0.9 (modern DFT/UHV)",
            "nitride_n1s_xps_ev": "~397.2",
        },
    })
    data.setdefault("stationary_points", {})
    data.setdefault("superseded_attempts", {})
    data.setdefault("spin_quenching", {})
    data.setdefault("irc", {})
    data.setdefault("irc_tilt", {})
    data.setdefault("core_1s_cvs", {})
    data.setdefault("basis_refinements", {})
    data.setdefault("ni2_basis_check", {})

    drv = LocalizedVBDriver(quiet=True)

    def _build_initial_rxn_deck(title: str, ads_atoms: Sequence[AtomConfig], ns: int = 3) -> CalculationDeck:
        if cas11_11:
            return _seed_cas11_11_deck(drv, title, ads_atoms, net_spin=ns)
        return _rxn_deck(title, ads_atoms, rxn_type, net_spin=ns)

    # 1. Stationary endpoints: tilted hollow reactant + primary N_hollow+O_bridge + separated N_bridge+O_hollow
    if "NO_mol_tilted_S3" not in data["stationary_points"]:
        t0 = time.perf_counter()
        if cas11_11 and "NO_mol_tilted_S3" in sp_ref_910:
            xyz0 = sp_ref_910["NO_mol_tilted_S3"]["adsorbate_xyz_bohr"]
            n_start, o_start = list(xyz0["N1"]), list(xyz0["O1"])
        else:
            gm_t = stage2["sites"]["Ni4_Ni9_hollow_Ndown_tilted_test"]["geometry_metrics"]
            n_start, o_start = list(gm_t["n_xyz_bohr"]), list(gm_t["o_xyz_bohr"])
        dk_r0 = _build_initial_rxn_deck(
            "Stage 3 Tilted Hollow NO* Reactant",
            [
                AtomConfig(id="N1", element="N", xyz=n_start, active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=o_start, active=True, fixed=False, basis="SZ"),
            ],
            ns=3,
        )
        dk_r, res_r, (vib_r, gn_r) = _optimize_and_verify_min(drv, dk_r0, grad_tol=1.0e-4)
        rec_r = _extract_rxn_state_record(res_r, dk_r, vib=vib_r, grad_norm=gn_r)
        rec_r["e_rel_vs_reactant_ev"] = 0.0
        rec_r["e_rel_vs_reactant_kcal_mol"] = 0.0
        data["stationary_points"]["NO_mol_tilted_S3"] = rec_r
        print(f"[Stage 3{' (11,11)' if cas11_11 else ''}] NO_mol_tilted_S3: E={rec_r['total_energy_ha']:.8f} Ha | n_imag={vib_r.num_imaginary} | nu_max={max(rec_r['vibrations']['frequencies_cm']):.1f} cm^-1 ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "NO_mol_C4v_S3" not in data["stationary_points"]:
        if cas11_11 and "NO_mol_C4v_S3" in sp_ref_910:
            xyz_c = sp_ref_910["NO_mol_C4v_S3"]["adsorbate_xyz_bohr"]
            n_c, o_c = list(xyz_c["N1"]), list(xyz_c["O1"])
        else:
            gm_c = stage2["sites"]["Ni4_Ni9_hollow_Ndown"]["geometry_metrics"]
            n_c, o_c = list(gm_c["n_xyz_bohr"]), list(gm_c["o_xyz_bohr"])
        dk_c0 = _build_initial_rxn_deck(
            "Stage 3 Upright C4v Hollow NO* Reference",
            [
                AtomConfig(id="N1", element="N", xyz=n_c, active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=o_c, active=True, fixed=False, basis="SZ"),
            ],
            ns=3,
        )
        res_c = drv.run_deck(dk_c0, warm_orbitals=getattr(dk_c0, "_vb_restart_orbitals", None))
        rec_c = _extract_rxn_state_record(res_c, dk_c0)
        e_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        rec_c["e_rel_vs_reactant_ev"] = round((rec_c["total_energy_ha"] - e_ref) * HARTREE_TO_EV, 4)
        data["stationary_points"]["NO_mol_C4v_S3"] = rec_c
        print(f"[Stage 3{' (11,11)' if cas11_11 else ''}] NO_mol_C4v_S3: E={rec_c['total_energy_ha']:.8f} Ha (dE={rec_c['e_rel_vs_reactant_ev']:+.4f} eV)", flush=True)
        _save_json(out_path, data)

    if "N_hollow_O_bridge" not in data["stationary_points"]:
        t0 = time.perf_counter()
        if cas11_11 and "N_hollow_O_bridge" in sp_ref_910:
            xyz_p = sp_ref_910["N_hollow_O_bridge"]["adsorbate_xyz_bohr"]
            n_p, o_p = list(xyz_p["N1"]), list(xyz_p["O1"])
        else:
            n_p, o_p = [-0.582, 0.04, 0.371], [2.711, -0.04, 1.633]
        dk_p0 = _build_initial_rxn_deck(
            "Stage 3 Dissociated N*(hollow) + O*(bridge) on Ferromagnetic Ni4/Ni9",
            [
                AtomConfig(id="N1", element="N", xyz=n_p, active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=o_p, active=True, fixed=False, basis="SZ"),
            ],
            ns=3,
        )
        dk_p, res_p, (vib_p, gn_p) = _optimize_and_verify_min(drv, dk_p0, grad_tol=1.0e-4)
        if not cas11_11:
            _write_clean_reaction_yaml("NO_Ni100_dissociated_N_O.yaml", dk_p)
        rec_p = _extract_rxn_state_record(res_p, dk_p, vib=vib_p, grad_norm=gn_p)
        e_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        rec_p["e_rel_vs_reactant_ev"] = round((rec_p["total_energy_ha"] - e_ref) * HARTREE_TO_EV, 4)
        rec_p["e_rel_vs_reactant_kcal_mol"] = round((rec_p["total_energy_ha"] - e_ref) * HARTREE_TO_KCAL_MOL, 3)
        data["stationary_points"]["N_hollow_O_bridge"] = rec_p
        print(f"[Stage 3{' (11,11)' if cas11_11 else ''}] N_hollow_O_bridge: E={rec_p['total_energy_ha']:.8f} Ha (dE={rec_p['e_rel_vs_reactant_ev']:+.4f} eV) | n_imag={vib_p.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "N_bridge_O_hollow" not in data["stationary_points"]:
        t0 = time.perf_counter()
        if cas11_11 and "N_bridge_O_hollow" in sp_ref_910:
            xyz_p2 = sp_ref_910["N_bridge_O_hollow"]["adsorbate_xyz_bohr"]
            n_p2, o_p2 = list(xyz_p2["N1"]), list(xyz_p2["O1"])
        else:
            n_p2, o_p2 = [-2.730, 0.03, 1.768], [1.137, 0.02, 1.167]
        dk_p2_0 = _build_initial_rxn_deck(
            "Stage 3 Separated Dissociated N*(bridge) + O*(hollow) on Ferromagnetic Ni4/Ni9",
            [
                AtomConfig(id="N1", element="N", xyz=n_p2, active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=o_p2, active=True, fixed=False, basis="SZ"),
            ],
            ns=3,
        )
        dk_p2, res_p2, (vib_p2, gn_p2) = _optimize_and_verify_min(drv, dk_p2_0, grad_tol=1.0e-4)
        rec_p2 = _extract_rxn_state_record(res_p2, dk_p2, vib=vib_p2, grad_norm=gn_p2)
        e_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        rec_p2["e_rel_vs_reactant_ev"] = round((rec_p2["total_energy_ha"] - e_ref) * HARTREE_TO_EV, 4)
        rec_p2["e_rel_vs_reactant_kcal_mol"] = round((rec_p2["total_energy_ha"] - e_ref) * HARTREE_TO_KCAL_MOL, 3)
        data["stationary_points"]["N_bridge_O_hollow"] = rec_p2
        print(f"[Stage 3{' (11,11)' if cas11_11 else ''}] N_bridge_O_hollow: E={rec_p2['total_energy_ha']:.8f} Ha (dE={rec_p2['e_rel_vs_reactant_ev']:+.4f} eV) | n_imag={vib_p2.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    # Rebuild deck helper
    def _deck_from_rec(title: str, rec: Mapping[str, Any], ns: int = 3) -> CalculationDeck:
        xyz = rec["adsorbate_xyz_bohr"]
        return _build_initial_rxn_deck(
            title,
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz["N1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=list(xyz["O1"]), active=True, fixed=False, basis="SZ"),
            ],
            ns=ns,
        )

    if not (cas11_11 and ts_tilt_only and "NO_eta2_precursor" in data["stationary_points"]):
        dk_react = _deck_from_rec("Stage 3 Reactant NO_mol_tilted_S3", data["stationary_points"]["NO_mol_tilted_S3"])
        dk_prod = _deck_from_rec("Stage 3 Product N_hollow_O_bridge", data["stationary_points"]["N_hollow_O_bridge"])

    # Side-on eta2-NO* precursor minimum between NO_mol_tilted_S3 and N_hollow_O_bridge
    if "NO_eta2_precursor" not in data["stationary_points"]:
        t0 = time.perf_counter()
        if cas11_11 and "NO_eta2_precursor" in sp_ref_910:
            xyz_eta = sp_ref_910["NO_eta2_precursor"]["adsorbate_xyz_bohr"]
            n_eta, o_eta = list(xyz_eta["N1"]), list(xyz_eta["O1"])
            dk_eta0 = _build_initial_rxn_deck(
                "Stage 3 Side-On eta2-NO* Precursor on Ferromagnetic Ni4/Ni9",
                [
                    AtomConfig(id="N1", element="N", xyz=n_eta, active=True, fixed=False, basis="SZ"),
                    AtomConfig(id="O1", element="O", xyz=o_eta, active=True, fixed=False, basis="SZ"),
                ],
                ns=3,
            )
        else:
            _warm_deck(drv, dk_react)
            dk_eta0 = _rxn_deck(
                "Stage 3 Side-On eta2-NO* Precursor on Ferromagnetic Ni4/Ni9",
                [
                    AtomConfig(id="N1", element="N", xyz=[0.0069, 0.6436, 0.3965], active=True, fixed=False, basis="SZ"),
                    AtomConfig(id="O1", element="O", xyz=[1.2563, -0.8735, 2.3692], active=True, fixed=False, basis="SZ"),
                ],
                rxn_type,
                net_spin=3,
            )
            st_eta0 = drv.run_deck(dk_eta0, warm_orbitals=getattr(dk_react, "_vb_restart_orbitals", None))
            dk_eta0._vb_restart_orbitals = st_eta0.get("localized_orbitals_embedded", st_eta0.get("localized_orbitals"))
        dk_eta, res_eta, (vib_eta, gn_eta) = _optimize_and_verify_min(drv, dk_eta0, grad_tol=1.0e-4)
        if not cas11_11:
            _write_clean_reaction_yaml("NO_Ni100_eta2_precursor.yaml", dk_eta)
        rec_eta = _extract_rxn_state_record(res_eta, dk_eta, vib=vib_eta, grad_norm=gn_eta)
        e_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        rec_eta["e_rel_vs_reactant_ev"] = round((rec_eta["total_energy_ha"] - e_ref) * HARTREE_TO_EV, 4)
        rec_eta["e_rel_vs_reactant_kcal_mol"] = round((rec_eta["total_energy_ha"] - e_ref) * HARTREE_TO_KCAL_MOL, 3)
        data["stationary_points"]["NO_eta2_precursor"] = rec_eta
        print(
            f"[Stage 3{' (11,11)' if cas11_11 else ''}] NO_eta2_precursor: E={rec_eta['total_energy_ha']:.8f} Ha "
            f"(dE={rec_eta['e_rel_vs_reactant_ev']:+.4f} eV) | n_imag={vib_eta.num_imaginary} "
            f"| nu_max={max(rec_eta['vibrations']['frequencies_cm']):.1f} cm^-1 ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        _save_json(out_path, data)

    if minima_only:
        return data

    dk_eta2 = _deck_from_rec("Stage 3 NO_eta2_precursor", data["stationary_points"]["NO_eta2_precursor"])

    if cas11_11 and ts_tilt_only:
        if "NO_mol_tilted_S3" not in data["stationary_points"] or "NO_eta2_precursor" not in data["stationary_points"]:
            raise RuntimeError("Missing cached CAS(11e,11o) endpoints required for --ts-tilt-only.")
        if "NO_mol_tilted_S3" not in sp_ref_910:
            raise RuntimeError("Missing (9,10) reference NO_mol_tilted_S3 needed for JSON-basin seeding.")
        xyz_910_react = sp_ref_910["NO_mol_tilted_S3"]["adsorbate_xyz_bohr"]
        dk_seed_910 = _seed_cas11_11_deck(
            drv,
            "Stage 3 (9,10)-geom seed for NO_mol_tilted_S3",
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz_910_react["N1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=list(xyz_910_react["O1"]), active=True, fixed=False, basis="SZ"),
            ],
            net_spin=3,
            basis="SZ",
        )
        xyz_1111_react = data["stationary_points"]["NO_mol_tilted_S3"]["adsorbate_xyz_bohr"]
        dk_react = _rxn_deck(
            "Stage 3 Reactant NO_mol_tilted_S3",
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz_1111_react["N1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=list(xyz_1111_react["O1"]), active=True, fixed=False, basis="SZ"),
            ],
            rxn_type,
            net_spin=3,
        )
        dk_react._vb_restart_orbitals = np.array(dk_seed_910._vb_restart_orbitals, copy=True)

        e_json_react = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        e_json_eta2 = float(data["stationary_points"]["NO_eta2_precursor"]["total_energy_ha"])
        st_react_w = drv.run_deck(dk_react, warm_orbitals=getattr(dk_react, "_vb_restart_orbitals", None))
        st_eta2_w = drv.run_deck(dk_eta2, warm_orbitals=getattr(dk_eta2, "_vb_restart_orbitals", None))
        e_sp_react = float(st_react_w["total_energy"])
        e_sp_eta2 = float(st_eta2_w["total_energy"])
        d_react = abs(e_sp_react - e_json_react)
        d_eta2 = abs(e_sp_eta2 - e_json_eta2)
        spin_react = _ni_spin_summary(st_react_w, dk_react)
        spin_eta2 = _ni_spin_summary(st_eta2_w, dk_eta2)
        ni2_r = float(spin_react["per_active_ni_spin"].get("Ni2", 0.0))
        ni3_r = float(spin_react["per_active_ni_spin"].get("Ni3", 0.0))
        spin_ok = (ni2_r < 0.0) and (ni3_r > 0.0)
        print(
            f"[Stage 3 (11,11) TS_tilt sanity] NO_mol_tilted_S3: E_sp={e_sp_react:.8f} vs JSON={e_json_react:.8f} "
            f"(|dE|={d_react:.2e} Ha, conv={st_react_w['converged']}, spin={spin_react}) | "
            f"NO_eta2_precursor: E_sp={e_sp_eta2:.8f} vs JSON={e_json_eta2:.8f} "
            f"(|dE|={d_eta2:.2e} Ha, conv={st_eta2_w['converged']}, spin={spin_eta2})",
            flush=True,
        )
        if (not st_react_w["converged"]) or (not st_eta2_w["converged"]) or d_react >= 1.0e-6 or d_eta2 > 5.5e-6 or (not spin_ok):
            raise RuntimeError(
                f"Endpoint sanity check FAILED before TS_tilt NEB: "
                f"react=(conv={st_react_w['converged']}, dE={d_react:.2e}, spin_ok={spin_ok}), "
                f"eta2=(conv={st_eta2_w['converged']}, dE={d_eta2:.2e})"
            )
        orb_react = st_react_w.get("localized_orbitals_embedded", st_react_w.get("localized_orbitals"))
        if orb_react is not None:
            dk_react._vb_restart_orbitals = orb_react
        orb_eta2 = st_eta2_w.get("localized_orbitals_embedded", st_eta2_w.get("localized_orbitals"))
        if orb_eta2 is not None:
            dk_eta2._vb_restart_orbitals = orb_eta2
        sg_ts_tilt_only = {
            "enabled": True,
            "pair": ("N1", "O1"),
            "in_sig_threshold": 0.50,
            "rev_seed_state": st_eta2_w,
            "rev_energy_margin_ev": 0.05,
            "max_consecutive_triggers": 3,
            "damped_qm_dt": 0.35,
        }
        e_s3_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
        _run_idpp_neb_prfo_irc(
            drv,
            out_path,
            data,
            data["stationary_points"],
            "TS_tilt",
            data,
            "irc_tilt",
            label="Stage 3 (11,11) TS_tilt",
            dk_react=dk_react,
            dk_prod=dk_eta2,
            waypoint_coords=None,
            num_images=5,
            k_spring=0.10,
            max_neb_iters=55,
            neb_force_tol=0.003,
            neb_step_limit=0.08,
            prfo_force_tol=1.2e-4,
            max_prfo_cycles=30,
            reactive_pair=("N1", "O1"),
            mode_kind="tilt",
            product_sign=1,
            min_elongated_dist=None,
            max_pair_dist=3.00,
            min_mayer_bo=0.80,
            max_mayer_bo=None,
            yaml_name=None,
            irc_step_size=0.24,
            irc_max_steps=32,
            irc_grad_tol=5.0e-4,
            e_rel_ref_ha=e_s3_ref,
            summary_tag="[Stage 3 (11,11)]",
            seed_mode="forward",
            sheet_guard=sg_ts_tilt_only,
        )
        return data

    sg_ts_diss: Optional[Dict[str, Any]] = None
    sg_ts_tilt: Optional[Dict[str, Any]] = None
    ts_diss_wp = (
        {"N1": [-0.440125, -0.018817, 0.313255], "O1": [2.110875, 0.080327, 2.000315]}
        if cas11_11
        else {"N1": [-0.5025, 0.0, 0.375], "O1": [2.200, 0.0, 2.000]}
    )
    if cas11_11:
        st_eta2_w = drv.run_deck(dk_eta2, warm_orbitals=getattr(dk_eta2, "_vb_restart_orbitals", None))
        orb_eta2 = st_eta2_w.get("localized_orbitals_embedded", st_eta2_w.get("localized_orbitals"))
        if orb_eta2 is not None:
            dk_eta2._vb_restart_orbitals = orb_eta2
        st_prod_w = drv.run_deck(dk_prod, warm_orbitals=getattr(dk_prod, "_vb_restart_orbitals", None))
        orb_prod = st_prod_w.get("localized_orbitals_embedded", st_prod_w.get("localized_orbitals"))
        if orb_prod is not None:
            dk_prod._vb_restart_orbitals = orb_prod
        sg_ts_diss = {
            "enabled": True,
            "pair": ("N1", "O1"),
            "in_sig_threshold": 0.50,
            "rev_seed_state": st_prod_w,
            "rev_energy_margin_ev": 0.05,
            "max_consecutive_triggers": 3,
            "damped_qm_dt": 0.35,
        }
        sg_ts_tilt = {
            "enabled": True,
            "pair": ("N1", "O1"),
            "in_sig_threshold": 0.50,
            "rev_seed_state": st_eta2_w,
            "rev_energy_margin_ev": 0.05,
            "max_consecutive_triggers": 3,
            "damped_qm_dt": 0.35,
        }

    # 2a. Elementary N-O Bond Scission TS_diss FIRST (NO_eta2_precursor -> TS_diss -> N_hollow_O_bridge)
    e_s3_ref = float(data["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"])
    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        data["stationary_points"],
        "TS_diss",
        data,
        "irc",
        label=f"Stage 3{' (11,11)' if cas11_11 else ''} TS_diss",
        dk_react=dk_eta2,
        dk_prod=dk_prod,
        waypoint_coords=ts_diss_wp,
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.2e-4,
        max_prfo_cycles=30,
        reactive_pair=("N1", "O1"),
        mode_kind="stretch",
        product_sign=1,
        min_elongated_dist=3.10 if cas11_11 else 3.00,
        max_mayer_bo=0.75 if cas11_11 else 0.78,
        yaml_name="NO_Ni100_TS_dissoc.yaml",
        irc_step_size=0.24,
        irc_max_steps=32,
        irc_grad_tol=5.0e-4,
        e_rel_ref_ha=e_s3_ref,
        summary_tag="[Stage 3 (11,11)]" if cas11_11 else "[Stage 3]",
        seed_mode="forward" if cas11_11 else "auto",
        sheet_guard=sg_ts_diss,
    )

    # 2b. Molecular Tilt TS_tilt SECOND (NO_mol_tilted_S3 -> TS_tilt -> NO_eta2_precursor)
    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        data["stationary_points"],
        "TS_tilt",
        data,
        "irc_tilt",
        label=f"Stage 3{' (11,11)' if cas11_11 else ''} TS_tilt",
        dk_react=dk_react,
        dk_prod=dk_eta2,
        waypoint_coords={"N1": [0.45, 0.25, 0.72], "O1": [1.35, -0.30, 3.25]},
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.2e-4,
        max_prfo_cycles=30,
        reactive_pair=("N1", "O1"),
        mode_kind="tilt",
        product_sign=1,
        min_elongated_dist=None,
        max_mayer_bo=None,
        yaml_name=None,
        irc_step_size=0.24,
        irc_max_steps=32,
        irc_grad_tol=5.0e-4,
        e_rel_ref_ha=e_s3_ref,
        summary_tag="[Stage 3 (11,11)]" if cas11_11 else "[Stage 3]",
        seed_mode="forward" if cas11_11 else "auto",
        sheet_guard=sg_ts_tilt,
    )

    dk_ts = _deck_from_rec("Stage 3 TS_diss", data["stationary_points"]["TS_diss"])

    # 3. Ferromagnetic spin-quenching comparison (S = 7/2, 5/2, 3/2, 1/2)
    if not data["spin_quenching"]:
        t0 = time.perf_counter()
        sq_out: Dict[str, Any] = {}
        for lbl, dk_s in [("NO_mol_tilted", dk_react), ("NO_eta2_precursor", dk_eta2), ("TS_diss", dk_ts), ("N_hollow_O_bridge", dk_prod)]:
            row = {}
            for ns in (7, 5, 3, 1):
                dk_ns = copy.deepcopy(dk_s)
                dk_ns.net_spin = ns
                dk_ns.control.target_spin = ns
                rs = drv.run_deck(dk_ns)
                row[f"net_spin_{ns}"] = {
                    "total_energy_ha": round(float(rs["total_energy"]), 8),
                    "converged": bool(rs["converged"]),
                }
            sq_out[lbl] = row
        e_r3 = sq_out["NO_mol_tilted"]["net_spin_3"]["total_energy_ha"]
        e_p7 = sq_out["N_hollow_O_bridge"]["net_spin_7"]["total_energy_ha"]
        e_p3 = sq_out["N_hollow_O_bridge"]["net_spin_3"]["total_energy_ha"]
        sq_out["spin_locked_S7_reaction_ev"] = round((e_p7 - sq_out["NO_mol_tilted"]["net_spin_7"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
        sq_out["spin_quenched_S3_reaction_ev"] = round((e_p3 - e_r3) * HARTREE_TO_EV, 4)
        sq_out["product_S7_vs_S3_gap_ev"] = round((e_p7 - e_p3) * HARTREE_TO_EV, 4)
        data["spin_quenching"] = sq_out
        print(f"[Stage 3] Spin-quenching: S=7 dE={sq_out['spin_locked_S7_reaction_ev']:+.3f} eV vs S=3 dE={sq_out['spin_quenched_S3_reaction_ev']:+.3f} eV ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    # 4. Bagus/Siegbahn CVS-Delta-CASSCF N 1s & O 1s nitride/oxide shifts across dissociation
    ref_n1s_mol = float(cores_s2["systems"]["Ni4_Ni9_hollow_Ndown"]["N1"]["be_multiplet_avg_ev"])
    ref_o1s_mol = float(cores_s2["systems"]["Ni4_Ni9_hollow_Ndown"]["O1"]["be_multiplet_avg_ev"])
    for lbl, dk_c in [
        ("NO_mol_tilted_S3", dk_react),
        ("NO_eta2_precursor", dk_eta2),
        ("TS_diss", dk_ts),
        ("N_hollow_O_bridge", dk_prod),
        ("N_bridge_O_hollow", _deck_from_rec("Stage 3 N_bridge_O_hollow", data["stationary_points"]["N_bridge_O_hollow"])),
    ]:
        if lbl in data["core_1s_cvs"] and data["core_1s_cvs"][lbl]["N1"].get("converged") and data["core_1s_cvs"][lbl]["O1"].get("converged"):
            continue
        t0 = time.perf_counter()
        res_gs = drv.run_deck(dk_c)
        n1_r = compute_delta_casscf_core_1s_be(dk_c, "N1", warm_ground_state=res_gs, maxiter=500, gtol=1.0e-4)
        o1_r = compute_delta_casscf_core_1s_be(dk_c, "O1", warm_ground_state=res_gs, maxiter=500, gtol=1.0e-4)
        data["core_1s_cvs"][lbl] = {
            "N1": n1_r,
            "O1": o1_r,
            "delta_N1s_vs_mol_hollow_ev": round(n1_r["be_multiplet_avg_ev"] - ref_n1s_mol, 4),
            "delta_O1s_vs_mol_hollow_ev": round(o1_r["be_multiplet_avg_ev"] - ref_o1s_mol, 4),
        }
        print(f"[Stage 3 CVS] {lbl}: N1s={n1_r['be_multiplet_avg_ev']:.3f} eV (d={data['core_1s_cvs'][lbl]['delta_N1s_vs_mol_hollow_ev']:+.3f}) | O1s={o1_r['be_multiplet_avg_ev']:.3f} eV ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    # 5. Basis-set dependence: SZP and DZP_ads_SZP_Ni single-point refinements on Ni4/Ni9 + Ni2 SZ/DZP check
    if not data["basis_refinements"]:
        t0 = time.perf_counter()
        res_r_sz = drv.run_deck(dk_react)
        res_eta_sz = drv.run_deck(dk_eta2)
        res_ts_sz = drv.run_deck(dk_ts)
        res_p_sz = drv.run_deck(dk_prod)
        sp_all = _basis_sp_suite(
            drv,
            {
                "NO_mol_tilted_S3": (dk_react, res_r_sz),
                "NO_eta2_precursor": (dk_eta2, res_eta_sz),
                "TS_diss": (dk_ts, res_ts_sz),
                "N_hollow_O_bridge": (dk_prod, res_p_sz),
            },
            rxn_type,
        )
        for btier, ents in sp_all.items():
            er = ents["NO_mol_tilted_S3"]["total_energy_ha"]
            e_eta = ents["NO_eta2_precursor"]["total_energy_ha"]
            ets = ents["TS_diss"]["total_energy_ha"]
            ep = ents["N_hollow_O_bridge"]["total_energy_ha"]
            ents["ea_diss_ev"] = round((ets - er) * HARTREE_TO_EV, 4)
            ents["ea_diss_kcal_mol"] = round((ets - er) * HARTREE_TO_KCAL_MOL, 3)
            ents["ea_diss_from_eta2_ev"] = round((ets - e_eta) * HARTREE_TO_EV, 4)
            ents["de_diss_ev"] = round((ep - er) * HARTREE_TO_EV, 4)
            ents["de_diss_kcal_mol"] = round((ep - er) * HARTREE_TO_KCAL_MOL, 3)
        data["basis_refinements"] = sp_all
        print(f"[Stage 3 Basis SP] SZP Ea={sp_all['SZP']['ea_diss_ev']:.3f} eV, dE={sp_all['SZP']['de_diss_ev']:.3f} eV | DZP_NO/SZP_Ni Ea={sp_all['DZP_ads_SZP_Ni']['ea_diss_ev']:.3f} eV, dE={sp_all['DZP_ads_SZP_Ni']['de_diss_ev']:.3f} eV ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if not data["ni2_basis_check"]:
        # Fast uniform SZ vs DZP comparison on ferromagnetic Ni2 model (reactant vs dissociated)
        ni2_mol_dk = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni2_bridge_Ndown.yaml")
        ni2_mol_dk.net_spin = 1
        ni2_mol_dk.control.target_spin = 1
        ni2_mol_dk.control.vb_orbital_specs = build_surface_reaction_vb_specs(ni2_mol_dk, rxn_type)
        ni2_prod_dk = copy.deepcopy(ni2_mol_dk)
        for a in ni2_prod_dk.geometry:
            if a.id == "N1":
                a.xyz = [-2.355, 0.0, 1.50]
            elif a.id == "O1":
                a.xyz = [2.355, 0.0, 1.50]
        ni2_out: Dict[str, Any] = {}
        r_m_sz = drv.run_deck(ni2_mol_dk)
        r_p_sz = drv.run_deck(ni2_prod_dk)
        ni2_out["SZ"] = {
            "e_mol_ha": round(float(r_m_sz["total_energy"]), 8),
            "e_prod_ha": round(float(r_p_sz["total_energy"]), 8),
            "de_diss_ev": round((float(r_p_sz["total_energy"]) - float(r_m_sz["total_energy"])) * HARTREE_TO_EV, 4),
            "converged": bool(r_m_sz["converged"] and r_p_sz["converged"]),
        }
        ni2_mol_dzp = copy.deepcopy(ni2_mol_dk)
        ni2_mol_dzp.control.default_basis = "DZP"
        ni2_mol_dzp.control.max_cycles = 1500
        for a in ni2_mol_dzp.geometry:
            a.basis = "DZP"
        ni2_mol_dzp.control.vb_orbital_specs = build_surface_reaction_vb_specs(ni2_mol_dzp, rxn_type)
        ni2_prod_dzp = copy.deepcopy(ni2_mol_dzp)
        for a in ni2_prod_dzp.geometry:
            if a.id == "N1":
                a.xyz = [-2.355, 0.0, 1.50]
            elif a.id == "O1":
                a.xyz = [2.355, 0.0, 1.50]
        r_m_dzp = drv.run_deck(ni2_mol_dzp, warm_orbitals=_project_warm_orbitals_cross_basis(ni2_mol_dk, r_m_sz, ni2_mol_dzp))
        r_p_dzp = drv.run_deck(ni2_prod_dzp, warm_orbitals=_project_warm_orbitals_cross_basis(ni2_prod_dk, r_p_sz, ni2_prod_dzp))
        ni2_out["DZP"] = {
            "e_mol_ha": round(float(r_m_dzp["total_energy"]), 8),
            "e_prod_ha": round(float(r_p_dzp["total_energy"]), 8),
            "de_diss_ev": round((float(r_p_dzp["total_energy"]) - float(r_m_dzp["total_energy"])) * HARTREE_TO_EV, 4),
            "converged": bool(r_m_dzp["converged"] and r_p_dzp["converged"]),
        }
        data["ni2_basis_check"] = ni2_out
        _save_json(out_path, data)

    return data


# ---------------------------------------------------------------------------
# Stage 4: Catalytic NO -> N2 Network (Direct, N2O-Mediated, O* Poisoning)
# ---------------------------------------------------------------------------


def run_stage4_n2_network(
    stage1: Mapping[str, Any],
    stage2: Mapping[str, Any],
    stage3: Mapping[str, Any],
    *,
    force: bool = False,
) -> Dict[str, Any]:
    out_path = OUT_DIR / "stage4_n2_catalytic_network.json"
    data = _load_json(out_path) if not force else {}
    data.setdefault("metadata", {
        "stage": "Stage 4: Catalytic NO -> N2 Pathways & O* Self-Poisoning on Ferromagnetic Ni4/Ni9(100)",
        "dissertation_year": 1978,
        "lattice_constant_bohr": 4.71,
        "experimental_report_only": {
            "direct_nn_tpd_k": "~750 K (Ea ~ 1.8-2.4 eV)",
            "brundle_low_t_n2_k": "~250-400 K (N2O* / associative intermediate)",
        },
    })
    data.setdefault("pathway_A_direct_NN", {"stationary_points": {}, "irc": {}, "basis_refinements": {}})
    data.setdefault("pathway_B_N2O_mediated", {"stationary_points": {}, "irc_NNO": {}, "irc_N2O": {}, "cvs_n2o": {}, "basis_refinements": {}})
    data.setdefault("pathway_C_O_poisoning", {"stationary_points": {}, "irc": {}, "basis_refinements": {}, "poisoning_metrics": {}})
    data.setdefault("free_energy_landscape", {})

    drv = LocalizedVBDriver(quiet=True)

    # =========================================================================
    # Pathway A: Direct N* + N* / N2_surf* -> TS_NN -> N2(g) + 2* (CAS(8e,10o), net_spin=2)
    # =========================================================================
    pa = data["pathway_A_direct_NN"]
    if "N2_surf_dimer" not in pa["stationary_points"]:
        t0 = time.perf_counter()
        dk_a0 = _rxn_deck(
            "Stage 4A Surface N2* / Nitride Pair on Ni4/Ni9 (net_spin=2)",
            [
                AtomConfig(id="N1", element="N", xyz=[-1.30, -0.04, 1.35], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[1.30, 0.04, 1.35], active=True, fixed=False, basis="SZ"),
            ],
            "nn_recombination",
            net_spin=2,
        )
        dk_a, res_a, (vib_a, gn_a) = _optimize_and_verify_min(drv, dk_a0, grad_tol=1.0e-4)
        pa["stationary_points"]["N2_surf_dimer"] = _extract_rxn_state_record(res_a, dk_a, vib=vib_a, grad_norm=gn_a)
        print(f"[Stage 4A] N2_surf_dimer: E={pa['stationary_points']['N2_surf_dimer']['total_energy_ha']:.8f} | R_NN={pa['stationary_points']['N2_surf_dimer']['inter_adsorbate_distances_bohr']['N1-N2']:.4f} | n_imag={vib_a.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "N_N_separated" not in pa["stationary_points"]:
        # Relaxed wider atomic nitride pair N1+N2 near outer hollow/bridge boundaries (BO_NN < 0.05)
        dk_sep0 = _rxn_deck(
            "Stage 4A Separated N* + N* on Ni4/Ni9",
            [
                AtomConfig(id="N1", element="N", xyz=[-2.48, -0.71, 1.94], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[2.43, 0.25, 1.47], active=True, fixed=False, basis="SZ"),
            ],
            "nn_recombination",
            net_spin=2,
        )
        res_sep = drv.run_deck(dk_sep0)
        pa["stationary_points"]["N_N_separated"] = _extract_rxn_state_record(res_sep, dk_sep0)
        _save_json(out_path, data)

    if "N2_desorbed_z8" not in pa["stationary_points"]:
        # Desorbed N2(g) above ferromagnetic Ni4/Ni9 (internal R_NN equilibrium at z=8.0 Bohr)
        r_n2_eq = float(stage1["species"]["N2"]["SZ"]["bond_lengths_bohr"]["R_eq"])
        dk_n2g = _rxn_deck(
            "Stage 4A Desorbed N2(g) at z=8 Bohr above Ni4/Ni9",
            [
                AtomConfig(id="N1", element="N", xyz=[-0.5 * r_n2_eq, 0.0, 8.0], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[0.5 * r_n2_eq, 0.0, 8.0], active=True, fixed=False, basis="SZ"),
            ],
            "nn_recombination",
            net_spin=2,
        )
        res_n2g = drv.run_deck(dk_n2g)
        rec_g = _extract_rxn_state_record(res_n2g, dk_n2g)
        # Attach clean Ni4/Ni9 + gas N2 vib/thermo at 300K and 700K
        n2_s1 = stage1["species"]["N2"]["SZ"]
        rec_g["thermochemistry"] = {
            "n2_gas_300K": n2_s1["thermochemistry"]["300K"],
            "n2_gas_700K": n2_s1["thermochemistry"]["700K"],
            "clean_ni4_net_spin8_ha": stage2["clean_references"]["Ni4_Ni9_SZ"]["total_energy_ha"],
        }
        pa["stationary_points"]["N2_desorbed_z8"] = rec_g
        _save_json(out_path, data)

    def _deck_4a(title: str, rec: Mapping[str, Any]) -> CalculationDeck:
        xyz = rec["adsorbate_xyz_bohr"]
        return _rxn_deck(
            title,
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz["N1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=list(xyz["N2"]), active=True, fixed=False, basis="SZ"),
            ],
            "nn_recombination",
            net_spin=2,
        )

    dk_4a_react = _deck_4a("4A N2_surf_dimer", pa["stationary_points"]["N2_surf_dimer"])
    dk_4a_prod = _deck_4a("4A N2_desorbed_z8", pa["stationary_points"]["N2_desorbed_z8"])

    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        pa["stationary_points"],
        "TS_NN",
        pa,
        "irc",
        label="Stage 4A TS_NN",
        dk_react=dk_4a_react,
        dk_prod=dk_4a_prod,
        waypoint_coords={"N1": [-1.18, 0.0, 3.30], "N2": [1.18, 0.0, 3.30]},
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.5e-4,
        max_prfo_cycles=30,
        reactive_pair=("N1", "N2"),
        mode_kind="desorb_nn",
        product_sign=-1,
        yaml_name="N2_Ni100_TS_recomb.yaml",
        irc_step_size=0.32,
        irc_max_steps=42,
        irc_grad_tol=5.0e-4,
        summary_tag="[Stage 4A]",
    )

    dk_ts_nn = _deck_4a("4A TS_NN", pa["stationary_points"]["TS_NN"])
    if not pa["basis_refinements"]:
        sp_4a = _basis_sp_suite(
            drv,
            {
                "N2_surf_dimer": (dk_4a_react, drv.run_deck(dk_4a_react)),
                "TS_NN": (dk_ts_nn, drv.run_deck(dk_ts_nn)),
                "N2_desorbed_z8": (dk_4a_prod, drv.run_deck(dk_4a_prod)),
            },
            "nn_recombination",
        )
        for btier, ents in sp_4a.items():
            ents["ea_desorb_ev"] = round((ents["TS_NN"]["total_energy_ha"] - ents["N2_surf_dimer"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
            ents["barrier_above_n2g_ev"] = round((ents["TS_NN"]["total_energy_ha"] - ents["N2_desorbed_z8"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
        pa["basis_refinements"] = sp_4a
        _save_json(out_path, data)

    # =========================================================================
    # Pathway B: NO* + N* -> TS_NNO -> N2O* -> TS_N2O -> N2(g) + O* (CAS(8e,10o), net_spin=4)
    # =========================================================================
    pb = data["pathway_B_N2O_mediated"]
    if "NO_plus_N" not in pb["stationary_points"]:
        t0 = time.perf_counter()
        dk_b_r0 = _rxn_deck(
            "Stage 4B Coadsorbed N*(hollow) + NO*(bridge) Reactant (net_spin=4)",
            [
                AtomConfig(id="N1", element="N", xyz=[-0.577, 0.02, 0.339], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[2.636, -0.02, 2.011], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=[2.718, -0.04, 4.476], active=True, fixed=False, basis="SZ"),
            ],
            "n2o_pathway",
            net_spin=4,
        )
        dk_b_r, res_b_r, (vib_b_r, gn_b_r) = _optimize_and_verify_min(drv, dk_b_r0, grad_tol=1.2e-4)
        pb["stationary_points"]["NO_plus_N"] = _extract_rxn_state_record(res_b_r, dk_b_r, vib=vib_b_r, grad_norm=gn_b_r)
        print(f"[Stage 4B] NO_plus_N: E={pb['stationary_points']['NO_plus_N']['total_energy_ha']:.8f} | n_imag={vib_b_r.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "N2O_intermediate" not in pb["stationary_points"]:
        t0 = time.perf_counter()
        dk_b_m0 = _rxn_deck(
            "Stage 4B Bent N2O* Intermediate on Ni4/Ni9 (net_spin=4)",
            [
                AtomConfig(id="N1", element="N", xyz=[-0.622, -0.01, 0.413], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[0.712, 0.03, 3.031], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=[3.102, -0.01, 1.582], active=True, fixed=False, basis="SZ"),
            ],
            "n2o_pathway",
            net_spin=4,
        )
        dk_b_m, res_b_m, (vib_b_m, gn_b_m) = _optimize_and_verify_min(drv, dk_b_m0, grad_tol=1.2e-4)
        _write_clean_reaction_yaml("N2O_Ni100_intermediate.yaml", dk_b_m)
        pb["stationary_points"]["N2O_intermediate"] = _extract_rxn_state_record(res_b_m, dk_b_m, vib=vib_b_m, grad_norm=gn_b_m)
        print(f"[Stage 4B] N2O_intermediate: E={pb['stationary_points']['N2O_intermediate']['total_energy_ha']:.8f} | n_imag={vib_b_m.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "N2_plus_O_hollow" not in pb["stationary_points"]:
        t0 = time.perf_counter()
        r_n2_eq = float(stage1["species"]["N2"]["SZ"]["bond_lengths_bohr"]["R_eq"])
        # Clamp N2 far above surface (z=8 Bohr, R_NN=R_eq) and relax O1* inside the 4-fold hollow -> clean n_imag=0 O* minimum
        dk_b_p0 = _rxn_deck(
            "Stage 4B Product O*(hollow) + Desorbed N2(g, z=8 Bohr)",
            [
                AtomConfig(id="N1", element="N", xyz=[-0.5 * r_n2_eq, 0.0, 8.0], active=True, fixed=True, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=[0.5 * r_n2_eq, 0.0, 8.0], active=True, fixed=True, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=[0.837, -0.01, 0.375], active=True, fixed=False, basis="SZ"),
            ],
            "n2o_pathway",
            net_spin=4,
        )
        dk_b_p, res_b_p, (vib_b_p, gn_b_p) = _optimize_and_verify_min(drv, dk_b_p0, grad_tol=1.0e-4)
        rec_bp = _extract_rxn_state_record(res_b_p, dk_b_p, vib=vib_b_p, grad_norm=gn_b_p)
        # Also evaluate z=12 Bohr asymptotic check & record N2(g) thermo
        dk_b_p12 = copy.deepcopy(dk_b_p)
        for a in dk_b_p12.geometry:
            if a.id in ("N1", "N2"):
                a.xyz[2] = 12.0
        res_p12 = drv.run_deck(dk_b_p12)
        rec_bp["asymptotic_z12_ha"] = round(float(res_p12["total_energy"]), 8)
        pb["stationary_points"]["N2_plus_O_hollow"] = rec_bp
        print(f"[Stage 4B] N2_plus_O_hollow: E={rec_bp['total_energy_ha']:.8f} | O* n_imag={vib_b_p.num_imaginary} | z12={rec_bp['asymptotic_z12_ha']:.8f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    def _deck_4b(title: str, rec: Mapping[str, Any], *, fix_n2: bool = False) -> CalculationDeck:
        xyz = rec["adsorbate_xyz_bohr"]
        return _rxn_deck(
            title,
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz["N1"]), active=True, fixed=fix_n2, basis="SZ"),
                AtomConfig(id="N2", element="N", xyz=list(xyz["N2"]), active=True, fixed=fix_n2, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=list(xyz["O1"]), active=True, fixed=False, basis="SZ"),
            ],
            "n2o_pathway",
            net_spin=4,
        )

    dk_4b_r = _deck_4b("4B NO_plus_N", pb["stationary_points"]["NO_plus_N"])
    dk_4b_m = _deck_4b("4B N2O_intermediate", pb["stationary_points"]["N2O_intermediate"])
    dk_4b_p = _deck_4b("4B N2_plus_O_hollow", pb["stationary_points"]["N2_plus_O_hollow"], fix_n2=False)

    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        pb["stationary_points"],
        "TS_NNO",
        pb,
        "irc_NNO",
        label="Stage 4B TS_NNO",
        dk_react=dk_4b_r,
        dk_prod=dk_4b_m,
        waypoint_coords={"N1": [-0.60, 0.0, 0.38], "N2": [1.65, 0.0, 2.55], "O1": [3.65, 0.0, 4.20]},
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.5e-4,
        max_prfo_cycles=30,
        reactive_pair=("N1", "N2"),
        mode_kind="stretch",
        product_sign=-1,
        irc_step_size=0.24,
        irc_max_steps=32,
        irc_grad_tol=5.0e-4,
        summary_tag="[Stage 4B]",
    )

    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        pb["stationary_points"],
        "TS_N2O",
        pb,
        "irc_N2O",
        label="Stage 4B TS_N2O",
        dk_react=dk_4b_m,
        dk_prod=dk_4b_p,
        waypoint_coords={"N1": [-0.85, 0.0, 3.20], "N2": [1.10, 0.0, 4.10], "O1": [2.55, 0.0, 1.25]},
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.5e-4,
        max_prfo_cycles=30,
        reactive_pair=("N2", "O1"),
        mode_kind="stretch",
        product_sign=1,
        min_elongated_dist=3.00,
        irc_step_size=0.32,
        irc_max_steps=42,
        irc_grad_tol=5.0e-4,
        summary_tag="[Stage 4B]",
    )

    if not pb["cvs_n2o"]:
        res_m_gs = drv.run_deck(dk_4b_m)
        pb["cvs_n2o"] = {
            "N1_terminal": compute_delta_casscf_core_1s_be(dk_4b_m, "N1", warm_ground_state=res_m_gs, maxiter=500, gtol=1.0e-4),
            "N2_central": compute_delta_casscf_core_1s_be(dk_4b_m, "N2", warm_ground_state=res_m_gs, maxiter=500, gtol=1.0e-4),
            "O1": compute_delta_casscf_core_1s_be(dk_4b_m, "O1", warm_ground_state=res_m_gs, maxiter=500, gtol=1.0e-4),
        }
        _save_json(out_path, data)

    if not pb["basis_refinements"]:
        dk_ts_nno = _deck_4b("4B TS_NNO", pb["stationary_points"]["TS_NNO"])
        dk_ts_n2o = _deck_4b("4B TS_N2O", pb["stationary_points"]["TS_N2O"])
        sp_4b = _basis_sp_suite(
            drv,
            {
                "NO_plus_N": (dk_4b_r, drv.run_deck(dk_4b_r)),
                "TS_NNO": (dk_ts_nno, drv.run_deck(dk_ts_nno)),
                "N2O_intermediate": (dk_4b_m, drv.run_deck(dk_4b_m)),
                "TS_N2O": (dk_ts_n2o, drv.run_deck(dk_ts_n2o)),
                "N2_plus_O_hollow": (dk_4b_p, drv.run_deck(dk_4b_p)),
            },
            "n2o_pathway",
        )
        for btier, ents in sp_4b.items():
            ents["ea_nno_ev"] = round((ents["TS_NNO"]["total_energy_ha"] - ents["NO_plus_N"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
            ents["ea_n2o_scission_ev"] = round((ents["TS_N2O"]["total_energy_ha"] - ents["N2O_intermediate"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
            ents["de_net_n2o_ev"] = round((ents["N2_plus_O_hollow"]["total_energy_ha"] - ents["NO_plus_N"]["total_energy_ha"]) * HARTREE_TO_EV, 4)
        pb["basis_refinements"] = sp_4b
        _save_json(out_path, data)

    # =========================================================================
    # Pathway C: Oxygen Self-Poisoning (NO* + O* -> TS_diss_O -> N* + 2O*, CAS(9e,10o), net_spin=3)
    # =========================================================================
    pc = data["pathway_C_O_poisoning"]
    if "NO_plus_O_react" not in pc["stationary_points"]:
        t0 = time.perf_counter()
        dk_c_r0 = _rxn_deck(
            "Stage 4C NO*(bridge) + O*(hollow) Poisoned Reactant (net_spin=3)",
            [
                AtomConfig(id="N1", element="N", xyz=[0.003, 3.196, 1.674], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=[0.077, 2.389, 4.221], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O2", element="O", xyz=[-0.009, -0.849, 0.283], active=True, fixed=False, basis="SZ"),
            ],
            "no_dissociation_o_poisoned",
            net_spin=3,
        )
        dk_c_r, res_c_r, (vib_c_r, gn_c_r) = _optimize_and_verify_min(drv, dk_c_r0, grad_tol=1.2e-4)
        pc["stationary_points"]["NO_plus_O_react"] = _extract_rxn_state_record(res_c_r, dk_c_r, vib=vib_c_r, grad_norm=gn_c_r)
        print(f"[Stage 4C] NO_plus_O_react: E={pc['stationary_points']['NO_plus_O_react']['total_energy_ha']:.8f} | n_imag={vib_c_r.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    if "N_plus_2O_prod" not in pc["stationary_points"]:
        t0 = time.perf_counter()
        dk_c_p0 = _rxn_deck(
            "Stage 4C Dissociated N* + 2 O* Poisoned Product (net_spin=3)",
            [
                AtomConfig(id="N1", element="N", xyz=[-3.103, 1.044, 2.488], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=[3.618, 3.041, 2.315], active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O2", element="O", xyz=[0.030, -0.735, 0.248], active=True, fixed=False, basis="SZ"),
            ],
            "no_dissociation_o_poisoned",
            net_spin=3,
        )
        dk_c_p, res_c_p, (vib_c_p, gn_c_p) = _optimize_and_verify_min(drv, dk_c_p0, grad_tol=1.2e-4)
        pc["stationary_points"]["N_plus_2O_prod"] = _extract_rxn_state_record(res_c_p, dk_c_p, vib=vib_c_p, grad_norm=gn_c_p)
        print(f"[Stage 4C] N_plus_2O_prod: E={pc['stationary_points']['N_plus_2O_prod']['total_energy_ha']:.8f} | n_imag={vib_c_p.num_imaginary} ({time.perf_counter()-t0:.1f}s)", flush=True)
        _save_json(out_path, data)

    def _deck_4c(title: str, rec: Mapping[str, Any]) -> CalculationDeck:
        xyz = rec["adsorbate_xyz_bohr"]
        return _rxn_deck(
            title,
            [
                AtomConfig(id="N1", element="N", xyz=list(xyz["N1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O1", element="O", xyz=list(xyz["O1"]), active=True, fixed=False, basis="SZ"),
                AtomConfig(id="O2", element="O", xyz=list(xyz["O2"]), active=True, fixed=False, basis="SZ"),
            ],
            "no_dissociation_o_poisoned",
            net_spin=3,
        )

    dk_4c_r = _deck_4c("4C NO_plus_O_react", pc["stationary_points"]["NO_plus_O_react"])
    dk_4c_p = _deck_4c("4C N_plus_2O_prod", pc["stationary_points"]["N_plus_2O_prod"])

    _run_idpp_neb_prfo_irc(
        drv,
        out_path,
        data,
        pc["stationary_points"],
        "TS_diss_O",
        pc,
        "irc",
        label="Stage 4C TS_diss_O",
        dk_react=dk_4c_r,
        dk_prod=dk_4c_p,
        waypoint_coords={"N1": [-1.55, 2.15, 1.95], "O1": [1.95, 2.55, 2.35], "O2": [0.01, -0.80, 0.27]},
        num_images=5,
        k_spring=0.10,
        max_neb_iters=55,
        neb_force_tol=0.003,
        neb_step_limit=0.08,
        prfo_force_tol=1.5e-4,
        max_prfo_cycles=30,
        reactive_pair=("N1", "O1"),
        mode_kind="stretch",
        product_sign=1,
        min_elongated_dist=3.00,
        max_mayer_bo=0.78,
        irc_step_size=0.25,
        irc_max_steps=32,
        irc_grad_tol=5.0e-4,
        summary_tag="[Stage 4C]",
    )

    if not pc["basis_refinements"]:
        dk_ts_o = _deck_4c("4C TS_diss_O", pc["stationary_points"]["TS_diss_O"])
        sp_4c = _basis_sp_suite(
            drv,
            {
                "NO_plus_O_react": (dk_4c_r, drv.run_deck(dk_4c_r)),
                "TS_diss_O": (dk_ts_o, drv.run_deck(dk_ts_o)),
                "N_plus_2O_prod": (dk_4c_p, drv.run_deck(dk_4c_p)),
            },
            "no_dissociation_o_poisoned",
        )
        for btier, ents in sp_4c.items():
            er = ents["NO_plus_O_react"]["total_energy_ha"]
            ents["ea_diss_o_ev"] = round((ents["TS_diss_O"]["total_energy_ha"] - er) * HARTREE_TO_EV, 4)
            ents["de_diss_o_ev"] = round((ents["N_plus_2O_prod"]["total_energy_ha"] - er) * HARTREE_TO_EV, 4)
        pc["basis_refinements"] = sp_4c

        # Poisoning shift delta_Ea vs clean Stage 3 NO* dissociation + O* desorption trap energy
        ea_clean_sz = (stage3["stationary_points"]["TS_diss"]["total_energy_ha"] - stage3["stationary_points"]["NO_mol_tilted_S3"]["total_energy_ha"]) * HARTREE_TO_EV
        ea_pois_sz = (pc["stationary_points"]["TS_diss_O"]["total_energy_ha"] - pc["stationary_points"]["NO_plus_O_react"]["total_energy_ha"]) * HARTREE_TO_EV
        de_clean_sz = stage3["stationary_points"]["N_hollow_O_bridge"]["e_rel_vs_reactant_ev"]
        de_pois_sz = (pc["stationary_points"]["N_plus_2O_prod"]["total_energy_ha"] - pc["stationary_points"]["NO_plus_O_react"]["total_energy_ha"]) * HARTREE_TO_EV
        # Compute O* binding energy vs 1/2 O2(g) on clean Ni4/Ni9 + O* (matched 2p-3d active spec)
        e_o_clean_ha = float(stage2["clean_references"]["Ni4_Ni9_with_O_SZ"]["total_energy_ha"])
        e_slab_ha = float(stage2["clean_references"]["Ni4_Ni9_SZ"]["total_energy_ha"])
        e_o2_ha = float(stage1["species"]["O2"]["SZ"]["total_energy_ha"])
        pc["poisoning_metrics"] = {
            "ea_clean_sz_ev": round(ea_clean_sz, 4),
            "ea_o_coads_sz_ev": round(ea_pois_sz, 4),
            "delta_ea_poisoning_sz_ev": round(ea_pois_sz - ea_clean_sz, 4),
            "de_clean_sz_ev": round(de_clean_sz, 4),
            "de_o_coads_sz_ev": round(de_pois_sz, 4),
            "delta_de_poisoning_sz_ev": round(de_pois_sz - de_clean_sz, 4),
            "delta_ea_poisoning_szp_ev": round(sp_4c["SZP"]["ea_diss_o_ev"] - stage3["basis_refinements"]["SZP"]["ea_diss_ev"], 4),
            "o_coads_trap_energy_vs_half_o2_ev": round((e_o_clean_ha - e_slab_ha - 0.5 * e_o2_ha) * HARTREE_TO_EV, 4),
        }
        _save_json(out_path, data)

    # =========================================================================
    # Unified Comparative Free-Energy Landscape: 2 NO(g) + * -> N2(g) + 2 O* (300 K vs 700 K)
    # =========================================================================
    def _g_val(rec_th: Mapping[str, Any], tk: str, spin_mult_clean: Optional[int] = None) -> float:
        return float(rec_th["thermochemistry"][tk]["total_gibbs_free_energy_g_t"])

    e_slab = float(stage2["clean_references"]["Ni4_Ni9_SZ"]["total_energy_ha"])
    g_slab_300 = e_slab - (300.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(9.0) / HARTREE_TO_KCAL
    g_slab_700 = e_slab - (700.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(9.0) / HARTREE_TO_KCAL

    s3_sp = stage3["stationary_points"]
    no_g_sz = stage1["species"]["NO"]["SZ"]
    n2_g_sz = stage1["species"]["N2"]["SZ"]
    o2_g_sz = stage1["species"]["O2"]["SZ"]
    no_m_sz = stage2["gas_no_plaquette_matched_references"]["SZ"]

    # Helper for G_step relative to initial state in each decoupled cycle
    def _rel_temps(e_x: float, g3_x: float, g7_x: float, e_ref: float, g3_ref: float, g7_ref: float) -> Dict[str, float]:
        return {
            "delta_e_ev": round((e_x - e_ref) * HARTREE_TO_EV, 4),
            "delta_g_300K_ev": round((g3_x - g3_ref) * HARTREE_TO_EV, 4),
            "delta_g_700K_ev": round((g7_x - g7_ref) * HARTREE_TO_EV, 4),
            "delta_g_300K_kcal_mol": round((g3_x - g3_ref) * HARTREE_TO_KCAL_MOL, 3),
            "delta_g_700K_kcal_mol": round((g7_x - g7_ref) * HARTREE_TO_KCAL_MOL, 3),
        }

    # Cycle 1: Single NO(g) + * -> NO* -> TS_diss -> N* + O*
    ref_no_e = e_slab + float(no_m_sz["total_energy_ha"])
    ref_no_3 = g_slab_300 + float(no_m_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"])
    ref_no_7 = g_slab_700 + float(no_m_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"])

    # Cycle 2 (Pathway A): N2_surf* -> TS_NN -> N2(g) + * (showing desorption -T Delta S rescue from 300 K -> 700 K!)
    r_dim = pa["stationary_points"]["N2_surf_dimer"]
    r_tsnn = pa["stationary_points"]["TS_NN"]
    r_n2g = pa["stationary_points"]["N2_desorbed_z8"]
    g3_n2g_des = r_n2g["total_energy_ha"] + (float(n2_g_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"]) - float(n2_g_sz["total_energy_ha"])) - (300.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(9.0) / HARTREE_TO_KCAL
    g7_n2g_des = r_n2g["total_energy_ha"] + (float(n2_g_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"]) - float(n2_g_sz["total_energy_ha"])) - (700.0 * GAS_CONSTANT_R_CAL_MOL_K / 1000.0) * math.log(9.0) / HARTREE_TO_KCAL

    # Cycle 3 (Pathway B): NO* + N* -> TS_NNO -> N2O* -> TS_N2O -> N2(g) + O*
    r_br = pb["stationary_points"]["NO_plus_N"]
    r_bnno = pb["stationary_points"]["TS_NNO"]
    r_bm = pb["stationary_points"]["N2O_intermediate"]
    r_bn2o = pb["stationary_points"]["TS_N2O"]
    r_bp = pb["stationary_points"]["N2_plus_O_hollow"]
    # Add gas N2 thermal+rotational+translational correction (G_gas(T) - E_elec) to desorbed N2 + O*_hollow
    g3_bp = float(r_bp["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"]) + (float(n2_g_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"]) - float(n2_g_sz["total_energy_ha"]))
    g7_bp = float(r_bp["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"]) + (float(n2_g_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"]) - float(n2_g_sz["total_energy_ha"]))

    r_cr = pc["stationary_points"]["NO_plus_O_react"]
    r_ctso = pc["stationary_points"]["TS_diss_O"]
    r_cp = pc["stationary_points"]["N_plus_2O_prod"]

    data["free_energy_landscape"] = {
        "cycle1_no_dissociation": {
            "NO_gas_plus_slab": {"delta_e_ev": 0.0, "delta_g_300K_ev": 0.0, "delta_g_700K_ev": 0.0},
            "NO_mol_tilted": _rel_temps(s3_sp["NO_mol_tilted_S3"]["total_energy_ha"], _g_val(s3_sp["NO_mol_tilted_S3"], "300K"), _g_val(s3_sp["NO_mol_tilted_S3"], "700K"), ref_no_e, ref_no_3, ref_no_7),
            "TS_tilt": _rel_temps(s3_sp["TS_tilt"]["total_energy_ha"], _g_val(s3_sp["TS_tilt"], "300K"), _g_val(s3_sp["TS_tilt"], "700K"), ref_no_e, ref_no_3, ref_no_7),
            "NO_eta2_precursor": _rel_temps(s3_sp["NO_eta2_precursor"]["total_energy_ha"], _g_val(s3_sp["NO_eta2_precursor"], "300K"), _g_val(s3_sp["NO_eta2_precursor"], "700K"), ref_no_e, ref_no_3, ref_no_7),
            "TS_diss": _rel_temps(s3_sp["TS_diss"]["total_energy_ha"], _g_val(s3_sp["TS_diss"], "300K"), _g_val(s3_sp["TS_diss"], "700K"), ref_no_e, ref_no_3, ref_no_7),
            "N_hollow_O_bridge": _rel_temps(s3_sp["N_hollow_O_bridge"]["total_energy_ha"], _g_val(s3_sp["N_hollow_O_bridge"], "300K"), _g_val(s3_sp["N_hollow_O_bridge"], "700K"), ref_no_e, ref_no_3, ref_no_7),
        },
        "cycle2_direct_nn_desorption": {
            "N2_surf_dimer": {"delta_e_ev": 0.0, "delta_g_300K_ev": 0.0, "delta_g_700K_ev": 0.0},
            "TS_NN": _rel_temps(r_tsnn["total_energy_ha"], _g_val(r_tsnn, "300K"), _g_val(r_tsnn, "700K"), r_dim["total_energy_ha"], _g_val(r_dim, "300K"), _g_val(r_dim, "700K")),
            "N2_gas_plus_slab": _rel_temps(r_n2g["total_energy_ha"], g3_n2g_des, g7_n2g_des, r_dim["total_energy_ha"], _g_val(r_dim, "300K"), _g_val(r_dim, "700K")),
        },
        "cycle3_n2o_mediated_to_n2": {
            "NO_plus_N": {"delta_e_ev": 0.0, "delta_g_300K_ev": 0.0, "delta_g_700K_ev": 0.0},
            "TS_NNO": _rel_temps(r_bnno["total_energy_ha"], _g_val(r_bnno, "300K"), _g_val(r_bnno, "700K"), r_br["total_energy_ha"], _g_val(r_br, "300K"), _g_val(r_br, "700K")),
            "N2O_intermediate": _rel_temps(r_bm["total_energy_ha"], _g_val(r_bm, "300K"), _g_val(r_bm, "700K"), r_br["total_energy_ha"], _g_val(r_br, "300K"), _g_val(r_br, "700K")),
            "TS_N2O": _rel_temps(r_bn2o["total_energy_ha"], _g_val(r_bn2o, "300K"), _g_val(r_bn2o, "700K"), r_br["total_energy_ha"], _g_val(r_br, "300K"), _g_val(r_br, "700K")),
            "N2_gas_plus_O_hollow": _rel_temps(r_bp["total_energy_ha"], g3_bp, g7_bp, r_br["total_energy_ha"], _g_val(r_br, "300K"), _g_val(r_br, "700K")),
        },
        "cycle4_o_poisoned_no_dissociation": {
            "NO_plus_O_react": {"delta_e_ev": 0.0, "delta_g_300K_ev": 0.0, "delta_g_700K_ev": 0.0},
            "TS_diss_O": _rel_temps(r_ctso["total_energy_ha"], _g_val(r_ctso, "300K"), _g_val(r_ctso, "700K"), r_cr["total_energy_ha"], _g_val(r_cr, "300K"), _g_val(r_cr, "700K")),
            "N_plus_2O_prod": _rel_temps(r_cp["total_energy_ha"], _g_val(r_cp, "300K"), _g_val(r_cp, "700K"), r_cr["total_energy_ha"], _g_val(r_cr, "300K"), _g_val(r_cr, "700K")),
        },
        "gas_phase_overall_2NO_to_N2_O2_SZ_deltaG_ev": {
            "300K": round((float(n2_g_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"]) + float(o2_g_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"]) - 2.0 * float(no_g_sz["thermochemistry"]["300K"]["total_gibbs_free_energy_g_t"])) * HARTREE_TO_EV, 4),
            "700K": round((float(n2_g_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"]) + float(o2_g_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"]) - 2.0 * float(no_g_sz["thermochemistry"]["700K"]["total_gibbs_free_energy_g_t"])) * HARTREE_TO_EV, 4),
        },
    }
    _save_json(out_path, data)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NO on Ni(100) Stages 1-4 computational study.")
    parser.add_argument("--stage", choices=("all", "1", "2", "3", "3-cas11-11", "4"), default="all")
    parser.add_argument("--force", action="store_true", help="Recompute existing cached JSON entries.")
    parser.add_argument("--skip-dzp-slab", action="store_true", help="Skip DZP Ni4/Ni9 single-point refinements.")
    parser.add_argument("--minima-only", action="store_true", help="For --stage 3-cas11-11, run only the 5 stationary minima/reference checks.")
    parser.add_argument("--ts-tilt-only", action="store_true", help="For --stage 3-cas11-11, run only TS_tilt (+ irc_tilt) between cached minima and shelve.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "1"):
        stage1 = run_stage1_gas_benchmarks(force=args.force)
    else:
        stage1 = _load_json(OUT_DIR / "stage1_gas_benchmarks.json")

    if args.stage in ("all", "2"):
        stage2, cores_s2 = run_stage2_adsorption(stage1, force=args.force, skip_dzp_slab=args.skip_dzp_slab)
    else:
        stage2 = _load_json(OUT_DIR / "stage2_adsorption_sites.json")
        cores_s2 = _load_json(OUT_DIR / "stage2_core_level_shifts.json")

    if args.stage == "3-cas11-11":
        run_stage3_dissociation(
            stage1,
            stage2,
            cores_s2,
            force=args.force,
            cas11_11=True,
            minima_only=args.minima_only,
            ts_tilt_only=args.ts_tilt_only,
        )
        return 0
    if args.stage in ("all", "3"):
        stage3 = run_stage3_dissociation(stage1, stage2, cores_s2, force=args.force)
    else:
        stage3 = _load_json(OUT_DIR / "stage3_no_dissociation.json")

    if args.stage in ("all", "4"):
        run_stage4_n2_network(stage1, stage2, stage3, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
