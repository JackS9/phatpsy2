#!/usr/bin/env python3
"""Item 1: Fast local 3-atom Ni1 + NO control (SZ vs DZ, CAS / ftPBE / tPBE / PT2 vs PySCF NEVPT2).

Diagnoses:
  1. Bug #2: Why ``build_surface_reaction_vb_specs(..., "no_dissociation_cas11_11")`` loses
     NO pi/pi* correlation at separation (+1.31 eV in CAS on Ni1 + NO at z=15 Bohr).
  2. Finding #3: Whether the -1.84 eV/spin-flip ftPBE bias and hollow overbinding seen in
     Track 1 Step C Phase C1 persist with:
       - DZ basis (vs minimal SZ),
       - tPBE (vs ftPBE),
       - mutually exclusive pair-domain PT2 (Contract C1: never summed with MC-PDFT),
       - independent external oracle PySCF CASSCF + NEVPT2 on the bit-identical STO-6G basis.

100% local ($0 GCP). Dec 16 NO/Ni(100) closure remains in force.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PHATPSY_FCI_THREADS", "4")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import (
    build_surface_plaquette_vb_specs,
    build_surface_reaction_vb_specs,
    run_localized_vb,
)

HARTREE_TO_EV = 27.211386245988
OUT_PATH = REPO_ROOT / "data" / "diagnostics" / "ni1_no_control.json"

R_NO_EQ = 2.1747
R_NO_ETA2 = float(np.linalg.norm(np.array([2.0, 0.0, 3.8]) - np.array([0.0, 0.0, 3.2])))

GEOMS: Dict[str, List[Tuple[str, str, List[float]]]] = {
    "separated_z15": [
        ("Ni1", "Ni", [0.0, 0.0, 0.0]),
        ("N1", "N", [0.0, 0.0, 15.0]),
        ("O1", "O", [0.0, 0.0, 15.0 + R_NO_EQ]),
    ],
    "bound_atop_z3p5": [
        ("Ni1", "Ni", [0.0, 0.0, 0.0]),
        ("N1", "N", [0.0, 0.0, 3.5]),
        ("O1", "O", [0.0, 0.0, 3.5 + R_NO_EQ]),
    ],
    "bound_eta2": [
        ("Ni1", "Ni", [0.0, 0.0, 0.0]),
        ("N1", "N", [0.0, 0.0, 3.2]),
        ("O1", "O", [2.0, 0.0, 3.8]),
    ],
}


def _log(msg: str) -> None:
    print(f"[ni1_no_control] {msg}", flush=True)


def _atoms(spec: Sequence[Tuple[str, str, List[float]]], basis: str) -> List[AtomConfig]:
    return [
        AtomConfig(id=aid, element=el, xyz=list(xyz), active=True, fixed=False, basis=basis)
        for aid, el, xyz in spec
    ]


def _no_specs() -> List[Dict[str, Any]]:
    return [
        {"role": "inactive", "atoms": ["N1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
    ]


def _frag_sep_ni1_no_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for _ in range(4):
        specs.append({"role": "inactive", "atoms": ["Ni1"]})
    for _ in range(2):
        specs.append({"role": "active", "atoms": ["Ni1"]})
    specs.extend(_no_specs())
    return specs


def _deloc_ni1_no_specs() -> List[Dict[str, Any]]:
    dom = ["Ni1", "N1", "O1"]
    return [{"role": "inactive", "atoms": dom} for _ in range(8)] + [
        {"role": "active", "atoms": dom} for _ in range(5)
    ]


def _run_phatpsy_case(
    label: str,
    atoms: List[AtomConfig],
    vb_specs: List[Dict[str, Any]],
    *,
    basis: str,
    net_spin: int,
    n_total_e: float,
    domain_mode: str = "custom",
    method_tag: str = "cas",
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
    max_cycles: int = 300,
) -> Tuple[Dict[str, Any], Optional[List[np.ndarray]]]:
    ctrl_kwargs: Dict[str, Any] = dict(
        method="masked_vb",
        vb_wavefunction="cas",
        basis=basis,
        domain_mode=domain_mode,
        core_embedding="exact_backprojected",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        mask_hops=0,
        vb_orbital_specs=vb_specs,
        max_cycles=max_cycles,
        convergence=1.0e-7,
        vb_orbital_grad_tol=1.0e-7,
        target_spin=int(net_spin),
        fci_n_threads=4,
    )
    if method_tag == "ftpbe":
        ctrl_kwargs.update(mc_pdft_functional="ftpbe", mc_pdft_grid_level=4)
    elif method_tag == "tpbe":
        ctrl_kwargs.update(mc_pdft_functional="tpbe", mc_pdft_grid_level=4)
    elif method_tag == "pt2":
        ctrl_kwargs.update(pt2_method="pair_domain_pt2")

    dk = CalculationDeck(
        title=f"{label} {basis} s={net_spin} {method_tag}",
        net_spin=int(net_spin),
        control=ControlConfig.localized_vb(**ctrl_kwargs),
        geometry=atoms,
    )
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_orbitals)
    wt = round(time.perf_counter() - t0, 3)

    conv = bool(res.get("converged", False))
    e_cas = float(res["total_energy"])
    noons = [round(float(x), 5) for x in res.get("active_natural_occupations", [])]
    spins = {
        k: round(float(v), 4)
        for k, v in (res.get("atomic_spin_populations") or {}).items()
    }
    if not spins and isinstance(res.get("lowdin_populations"), dict):
        for k, v in res["lowdin_populations"].items():
            if isinstance(v, Mapping) and "spin" in v:
                spins[k] = round(float(v["spin"]), 4)

    out: Dict[str, Any] = {
        "converged": conv,
        "stop_reason": str(res.get("stop_reason", "")),
        "grad_norm": float(res["grad_norm"]) if res.get("grad_norm") is not None else None,
        "cas_energy_ha": e_cas,
        "energy_ha": e_cas,
        "noons": noons,
        "spins": spins,
        "wall_time_s": wt,
    }
    if method_tag in ("ftpbe", "tpbe"):
        mp = res["mc_pdft"]
        ne = float(mp["n_elec_integrated"])
        assert abs(ne - n_total_e) < 1.0e-3, (
            f"{label} {basis} s={net_spin} {method_tag}: n_elec_integrated={ne:.6f} != {n_total_e}"
        )
        out["energy_ha"] = float(mp["energy_ha"])
        out["e_ot_ha"] = float(mp["e_ot_ha"])
        out["n_elec_integrated"] = ne
    elif method_tag == "pt2":
        pt2 = res["pair_domain_pt2"]
        out["energy_ha"] = float(pt2["e_tot_ha"])
        out["e_pt2_corr_ha"] = float(pt2["e_pt2_corr_ha"])
        out["pt2_domain_tier"] = pt2.get("domain_tier")

    warm_out = res.get("localized_orbitals")
    if warm_out is None:
        warm_out = res.get("orbitals")
    return out, (list(warm_out) if isinstance(warm_out, (list, tuple, np.ndarray)) else None)


def _run_pyscf_oracle(
    atom_spec: Sequence[Tuple[str, str, List[float]]],
    basis: str,
    ncas: int,
    nelecas: Tuple[int, int],
    *,
    label: str,
) -> Dict[str, Any]:
    from pyscf import mcscf, mrpt, scf

    z_map = {"Ni": 28.0, "N": 7.0, "O": 8.0}
    specs = [
        (z_map[el], tuple(float(c) for c in xyz), atom_basis(tuple(float(c) for c in xyz), el, basis))
        for _, el, xyz in atom_spec
    ]
    _, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True, build_eri=False)
    mol = ctx.mol
    na, nb = nelecas
    spin = na - nb
    s_val = 0.5 * spin
    ss = s_val * (s_val + 1.0)
    mol.spin = spin
    mol.build()

    t0 = time.perf_counter()
    mf = scf.ROHF(mol)
    mf.conv_tol = 1.0e-10
    mf.max_cycle = 200
    mf.verbose = 0
    e_hf = float(mf.kernel())

    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.fix_spin_(ss=ss, shift=0.5)
    mc.conv_tol = 1.0e-9
    mc.max_cycle_macro = 150
    mc.verbose = 0
    e_cas = float(mc.kernel()[0])
    s2_val = float(mc.fcisolver.spin_square(mc.ci, ncas, nelecas)[0])
    dm1 = mc.make_rdm1()
    # Active NOONs
    ncore = int(mc.ncore)
    dm1_cas = mc.fcisolver.make_rdm1(mc.ci, ncas, nelecas)
    noons = sorted([round(float(x), 5) for x in np.linalg.eigvalsh(dm1_cas)], reverse=True)

    out: Dict[str, Any] = {
        "label": label,
        "basis": basis,
        "ncas": ncas,
        "nelecas": list(nelecas),
        "ncore": ncore,
        "rohf_converged": bool(mf.converged),
        "rohf_energy_ha": e_hf,
        "casscf_converged": bool(mc.converged),
        "casscf_energy_ha": e_cas,
        "s2": round(s2_val, 8),
        "noons": noons,
    }
    try:
        e_corr = float(mrpt.NEVPT(mc).kernel())
        out["nevpt2_corr_ha"] = e_corr
        out["nevpt2_energy_ha"] = e_cas + e_corr
        out["nevpt2_ok"] = True
    except Exception as exc:
        out["nevpt2_ok"] = False
        out["nevpt2_error"] = f"{type(exc).__name__}: {exc}"
    out["wall_time_s"] = round(time.perf_counter() - t0, 3)
    return out


def _run_phatpsy_bundle(
    label: str,
    atoms: List[AtomConfig],
    vb_specs: List[Dict[str, Any]],
    *,
    basis: str,
    net_spin: int,
    n_total_e: float,
    domain_mode: str = "custom",
) -> Dict[str, Any]:
    bundle: Dict[str, Any] = {}
    warm: Optional[List[np.ndarray]] = None
    for m in ("cas", "ftpbe", "tpbe", "pt2"):
        try:
            r, w = _run_phatpsy_case(
                label,
                atoms,
                vb_specs,
                basis=basis,
                net_spin=net_spin,
                n_total_e=n_total_e,
                domain_mode=domain_mode,
                method_tag=m,
                warm_orbitals=warm,
            )
            bundle[m] = r
            if m == "cas" and w is not None:
                warm = w
        except Exception as exc:
            bundle[m] = {"error": f"{type(exc).__name__}: {exc}"}
    return bundle


def _recompute_summaries(results: Dict[str, Any]) -> None:
    summary: Dict[str, Any] = {}
    summary_vs_z15: Dict[str, Any] = {}
    for basis in ("SZ", "DZ"):
        s_b: Dict[str, Any] = {}
        sz15_b: Dict[str, Any] = {}
        frags = results["fragments"][basis]
        sep_rxn_s3 = results["ni1_no"][basis]["separated_z15"]["rxn_cas11_11"]["3"]
        py_b = results["pyscf_oracle"][basis]
        py_sep_s3 = py_b.get("separated_z15_s3", {})

        for gname in GEOMS:
            no_key = "NO_eta2" if gname == "bound_eta2" else "NO_eq"
            g_sum: Dict[str, Any] = {}
            gz_sum: Dict[str, Any] = {}
            for vname, v_data in results["ni1_no"][basis][gname].items():
                v_sum: Dict[str, Any] = {}
                vz_sum: Dict[str, Any] = {}
                for m in ("cas", "ftpbe", "tpbe", "pt2"):
                    r3 = v_data["3"].get(m, {})
                    r1 = v_data["1"].get(m, {})
                    e_ni = frags["Ni1"].get(m, {}).get("energy_ha")
                    e_no = frags[no_key].get(m, {}).get("energy_ha")
                    if (
                        "energy_ha" in r3
                        and "energy_ha" in r1
                        and e_ni is not None
                        and e_no is not None
                    ):
                        ref = e_ni + e_no
                        v_sum[m] = {
                            "e_ads_s3_ev": round((r3["energy_ha"] - ref) * HARTREE_TO_EV, 4),
                            "e_ads_s1_ev": round((r1["energy_ha"] - ref) * HARTREE_TO_EV, 4),
                            "spin_split_1_minus_3_ev": round(
                                (r1["energy_ha"] - r3["energy_ha"]) * HARTREE_TO_EV, 4
                            ),
                            "conv_s3": r3.get("converged"),
                            "conv_s1": r1.get("converged"),
                        }
                    e_ref_z15 = sep_rxn_s3.get(m, {}).get("energy_ha")
                    if "energy_ha" in r3 and "energy_ha" in r1 and e_ref_z15 is not None:
                        vz_sum[m] = {
                            "e_bind_s3_ev": round((r3["energy_ha"] - e_ref_z15) * HARTREE_TO_EV, 4),
                            "e_bind_s1_ev": round((r1["energy_ha"] - e_ref_z15) * HARTREE_TO_EV, 4),
                            "spin_split_1_minus_3_ev": round(
                                (r1["energy_ha"] - r3["energy_ha"]) * HARTREE_TO_EV, 4
                            ),
                        }
                g_sum[vname] = v_sum
                gz_sum[vname] = vz_sum
            py_ni = py_b.get("Ni1", {})
            py_no = py_b.get(no_key, {})
            py_3 = py_b.get(f"{gname}_s3", {})
            py_1 = py_b.get(f"{gname}_s1", {})
            for pk, ek in (("pyscf_casscf", "casscf_energy_ha"), ("pyscf_nevpt2", "nevpt2_energy_ha")):
                if all(ek in d for d in (py_ni, py_no, py_3, py_1)):
                    ref = py_ni[ek] + py_no[ek]
                    g_sum[pk] = {
                        "e_ads_s3_ev": round((py_3[ek] - ref) * HARTREE_TO_EV, 4),
                        "e_ads_s1_ev": round((py_1[ek] - ref) * HARTREE_TO_EV, 4),
                        "spin_split_1_minus_3_ev": round((py_1[ek] - py_3[ek]) * HARTREE_TO_EV, 4),
                        "s2_s3": py_3.get("s2"),
                        "s2_s1": py_1.get("s2"),
                    }
                if all(ek in d for d in (py_sep_s3, py_3, py_1)):
                    ref_z = py_sep_s3[ek]
                    gz_sum[pk] = {
                        "e_bind_s3_ev": round((py_3[ek] - ref_z) * HARTREE_TO_EV, 4),
                        "e_bind_s1_ev": round((py_1[ek] - ref_z) * HARTREE_TO_EV, 4),
                        "spin_split_1_minus_3_ev": round((py_1[ek] - py_3[ek]) * HARTREE_TO_EV, 4),
                    }
            s_b[gname] = g_sum
            sz15_b[gname] = gz_sum
        summary[basis] = s_b
        summary_vs_z15[basis] = sz15_b
    results["summary_ev"] = summary
    results["summary_vs_z15_ev"] = summary_vs_z15

    # Bug #2 exact table at separated_z15
    for basis in ("SZ", "DZ"):
        frags = results["fragments"][basis]
        e_ref_cas = frags["Ni1"]["cas"]["energy_ha"] + frags["NO_eq"]["cas"]["energy_ha"]
        b2: Dict[str, Any] = {}
        for vname, v_data in results["ni1_no"][basis]["separated_z15"].items():
            b2[vname] = {
                s: {
                    "dE_sep_cas_ev": round(
                        (v_data[s]["cas"]["energy_ha"] - e_ref_cas) * HARTREE_TO_EV, 4
                    ),
                    "noons": v_data[s]["cas"]["noons"],
                    "spins": v_data[s]["cas"]["spins"],
                }
                for s in ("3", "1")
            }
        results["bug2_diagnosis"][basis] = b2


def _patch_ni1_and_nevpt2() -> int:
    t0 = time.perf_counter()
    results = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    _log("=== Patching DZ Ni1 (convergence=1e-7, max_cycles=300) ===")
    ni_at = _atoms([("Ni1", "Ni", [0.0, 0.0, 0.0])], "DZ")
    ni_sp = build_surface_plaquette_vb_specs(ni_at, include_cores=False)
    results["fragments"]["DZ"]["Ni1"] = _run_phatpsy_bundle(
        "Ni1", ni_at, ni_sp, basis="DZ", net_spin=2, n_total_e=28.0
    )
    c_ni = results["fragments"]["DZ"]["Ni1"]["cas"]
    _log(
        f"  DZ Ni1 CAS={c_ni['energy_ha']:.8f} ftPBE={results['fragments']['DZ']['Ni1']['ftpbe']['energy_ha']:.8f} "
        f"n_elec={results['fragments']['DZ']['Ni1']['ftpbe']['n_elec_integrated']:.6f}"
    )

    _log("=== Patching PySCF CASSCF + NEVPT2 oracle (mrpt.NEVPT) for SZ and DZ ===")
    for basis in ("SZ", "DZ"):
        py_b: Dict[str, Any] = {}
        py_cases = [
            ("Ni1", [("Ni1", "Ni", [0.0, 0.0, 0.0])], 2, (2, 0)),
            ("NO_eq", [("N1", "N", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 0.0, R_NO_EQ])], 3, (2, 1)),
            ("NO_eta2", [("N1", "N", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 0.0, R_NO_ETA2])], 3, (2, 1)),
        ]
        for gname, gspec in GEOMS.items():
            py_cases.append((f"{gname}_s3", gspec, 5, (4, 1)))
            py_cases.append((f"{gname}_s1", gspec, 5, (3, 2)))
        for cname, cspec, ncas, nelecas in py_cases:
            _log(f"  PySCF {basis} {cname}...")
            try:
                py_b[cname] = _run_pyscf_oracle(cspec, basis, ncas, nelecas, label=cname)
            except Exception as exc:
                py_b[cname] = {"error": f"{type(exc).__name__}: {exc}"}
            ok = py_b[cname].get("nevpt2_ok", False)
            if not ok:
                raise RuntimeError(f"PySCF NEVPT2 failed on {basis} {cname}: {py_b[cname]}")
        results["pyscf_oracle"][basis] = py_b

    _recompute_summaries(results)
    results["patched_utc"] = datetime.now(timezone.utc).isoformat()
    results["patch_wall_time_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _log(f"Patched {OUT_PATH} in {results['patch_wall_time_s']:.2f}s")
    dE_dz_sep = results["bug2_diagnosis"]["DZ"]["rxn_cas11_11"]["3"]["dE_sep_cas_ev"]
    n_ok = sum(
        1 for b in ("SZ", "DZ") for v in results["pyscf_oracle"][b].values() if v.get("nevpt2_ok")
    )
    print(f"VERIFIED: DZ Ni1 CAS = {c_ni['energy_ha']:.8f} Ha | DZ rxn_cas11_11 s=3 dE_sep = {dE_dz_sep:+.6f} eV | PySCF NEVPT2 ok = {n_ok}/18")
    return 0


def main() -> int:
    if "--patch-ni1-and-nevpt2" in sys.argv[1:]:
        return _patch_ni1_and_nevpt2()
    t_start = time.perf_counter()
    results: Dict[str, Any] = {
        "schema_version": "1.0",
        "study": "track1_ni1_no_control",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "venue": "local_macbook",
        "gcp_cost_usd": 0.0,
        "dec16_closure_status": "IN_FORCE",
        "fragments": {},
        "ni1_no": {},
        "bug2_diagnosis": {},
        "pyscf_oracle": {},
    }

    for basis in ("SZ", "DZ"):
        _log(f"=== Basis: {basis} ===")
        frags: Dict[str, Any] = {}
        ni_at = _atoms([("Ni1", "Ni", [0.0, 0.0, 0.0])], basis)
        ni_sp = build_surface_plaquette_vb_specs(ni_at, include_cores=False)
        frags["Ni1"] = _run_phatpsy_bundle(
            "Ni1", ni_at, ni_sp, basis=basis, net_spin=2, n_total_e=28.0
        )
        _log(f"  Ni1 CAS={frags['Ni1']['cas']['energy_ha']:.6f} ftPBE={frags['Ni1']['ftpbe']['energy_ha']:.6f}")

        for rname, rval in (("eq", R_NO_EQ), ("eta2", R_NO_ETA2)):
            no_at = _atoms([("N1", "N", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 0.0, rval])], basis)
            frags[f"NO_{rname}"] = _run_phatpsy_bundle(
                f"NO_{rname}", no_at, _no_specs(), basis=basis, net_spin=1, n_total_e=15.0
            )
            _log(
                f"  NO_{rname} (r={rval:.4f}) CAS={frags[f'NO_{rname}']['cas']['energy_ha']:.6f} "
                f"ftPBE={frags[f'NO_{rname}']['ftpbe']['energy_ha']:.6f} "
                f"NOONs={frags[f'NO_{rname}']['cas']['noons']}"
            )
        results["fragments"][basis] = frags

        # 3-atom Ni1 + NO matrix
        ni_no_b: Dict[str, Any] = {}
        for gname, gspec in GEOMS.items():
            atoms = _atoms(gspec, basis)
            rxn_specs = build_surface_reaction_vb_specs(
                atoms, "no_dissociation_cas11_11", include_cores=False
            )
            deloc_specs = _deloc_ni1_no_specs()
            variants: List[Tuple[str, List[Dict[str, Any]], str]] = [
                ("rxn_cas11_11", rxn_specs, "custom"),
                ("delocalized", deloc_specs, "delocalized"),
            ]
            if gname == "separated_z15":
                variants.append(("fragment_separated", _frag_sep_ni1_no_specs(), "custom"))
            g_out: Dict[str, Any] = {}
            for vname, vspecs, dmode in variants:
                v_out: Dict[str, Any] = {}
                for s in (3, 1):
                    _log(f"  {basis} {gname} {vname} s={s}...")
                    v_out[str(s)] = _run_phatpsy_bundle(
                        f"{gname}_{vname}",
                        atoms,
                        vspecs,
                        basis=basis,
                        net_spin=s,
                        n_total_e=43.0,
                        domain_mode=dmode,
                    )
                g_out[vname] = v_out
            ni_no_b[gname] = g_out
        results["ni1_no"][basis] = ni_no_b

        # PySCF CASSCF + NEVPT2 oracle
        py_b: Dict[str, Any] = {}
        py_cases = [
            ("Ni1", [("Ni1", "Ni", [0.0, 0.0, 0.0])], 2, (2, 0)),
            ("NO_eq", [("N1", "N", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 0.0, R_NO_EQ])], 3, (2, 1)),
            ("NO_eta2", [("N1", "N", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 0.0, R_NO_ETA2])], 3, (2, 1)),
        ]
        for gname, gspec in GEOMS.items():
            py_cases.append((f"{gname}_s3", gspec, 5, (4, 1)))
            py_cases.append((f"{gname}_s1", gspec, 5, (3, 2)))
        for cname, cspec, ncas, nelecas in py_cases:
            _log(f"  PySCF {basis} {cname}...")
            try:
                py_b[cname] = _run_pyscf_oracle(cspec, basis, ncas, nelecas, label=cname)
            except Exception as exc:
                py_b[cname] = {"error": f"{type(exc).__name__}: {exc}"}
        results["pyscf_oracle"][basis] = py_b

    # Derived summary tables: E_ads (eV) and spin splitting dE(s=1 - s=3) (eV)
    summary: Dict[str, Any] = {}
    for basis in ("SZ", "DZ"):
        s_b: Dict[str, Any] = {}
        frags = results["fragments"][basis]
        for gname in GEOMS:
            no_key = "NO_eta2" if gname == "bound_eta2" else "NO_eq"
            g_sum: Dict[str, Any] = {}
            for vname, v_data in results["ni1_no"][basis][gname].items():
                v_sum: Dict[str, Any] = {}
                for m in ("cas", "ftpbe", "tpbe", "pt2"):
                    r3 = v_data["3"].get(m, {})
                    r1 = v_data["1"].get(m, {})
                    e_ni = frags["Ni1"].get(m, {}).get("energy_ha")
                    e_no = frags[no_key].get(m, {}).get("energy_ha")
                    if (
                        "energy_ha" in r3
                        and "energy_ha" in r1
                        and e_ni is not None
                        and e_no is not None
                    ):
                        ref = e_ni + e_no
                        v_sum[m] = {
                            "e_ads_s3_ev": round((r3["energy_ha"] - ref) * HARTREE_TO_EV, 4),
                            "e_ads_s1_ev": round((r1["energy_ha"] - ref) * HARTREE_TO_EV, 4),
                            "spin_split_1_minus_3_ev": round(
                                (r1["energy_ha"] - r3["energy_ha"]) * HARTREE_TO_EV, 4
                            ),
                            "conv_s3": r3.get("converged"),
                            "conv_s1": r1.get("converged"),
                        }
                g_sum[vname] = v_sum
            # Add PySCF CASSCF and NEVPT2
            py_b = results["pyscf_oracle"][basis]
            py_ni = py_b.get("Ni1", {})
            py_no = py_b.get(no_key, {})
            py_3 = py_b.get(f"{gname}_s3", {})
            py_1 = py_b.get(f"{gname}_s1", {})
            for pk, ek in (("pyscf_casscf", "casscf_energy_ha"), ("pyscf_nevpt2", "nevpt2_energy_ha")):
                if all(ek in d for d in (py_ni, py_no, py_3, py_1)):
                    ref = py_ni[ek] + py_no[ek]
                    g_sum[pk] = {
                        "e_ads_s3_ev": round((py_3[ek] - ref) * HARTREE_TO_EV, 4),
                        "e_ads_s1_ev": round((py_1[ek] - ref) * HARTREE_TO_EV, 4),
                        "spin_split_1_minus_3_ev": round((py_1[ek] - py_3[ek]) * HARTREE_TO_EV, 4),
                        "s2_s3": py_3.get("s2"),
                        "s2_s1": py_1.get("s2"),
                    }
            s_b[gname] = g_sum
        summary[basis] = s_b
    results["summary_ev"] = summary

    # Bug #2 exact table at separated_z15
    for basis in ("SZ", "DZ"):
        frags = results["fragments"][basis]
        e_ref_cas = frags["Ni1"]["cas"]["energy_ha"] + frags["NO_eq"]["cas"]["energy_ha"]
        b2: Dict[str, Any] = {}
        for vname, v_data in results["ni1_no"][basis]["separated_z15"].items():
            b2[vname] = {
                s: {
                    "dE_sep_cas_ev": round(
                        (v_data[s]["cas"]["energy_ha"] - e_ref_cas) * HARTREE_TO_EV, 4
                    ),
                    "noons": v_data[s]["cas"]["noons"],
                    "spins": v_data[s]["cas"]["spins"],
                }
                for s in ("3", "1")
            }
        results["bug2_diagnosis"][basis] = b2

    results["total_wall_time_s"] = round(time.perf_counter() - t_start, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {OUT_PATH} in {results['total_wall_time_s']:.2f}s")

    # Print concise summary tables
    print("\n=== BUG #2 DIAGNOSIS (separated_z15, CAS, dE_sep = E(Ni1+NO) - E(Ni1) - E(NO)) ===")
    for basis in ("SZ", "DZ"):
        print(f"  [{basis}]")
        for vname, vd in results["bug2_diagnosis"][basis].items():
            for s in ("3", "1"):
                print(
                    f"    {vname:20s} s={s}: dE_sep={vd[s]['dE_sep_cas_ev']:+8.4f} eV  NOONs={vd[s]['noons']}"
                )

    print("\n=== E_ads (eV) & SPIN SPLITTING dE(s=1 - s=3) (eV) ===")
    for basis in ("SZ", "DZ"):
        for gname in ("separated_z15", "bound_atop_z3p5", "bound_eta2"):
            print(f"\n  [{basis} | {gname}]")
            print(f"    {'Variant/Method':28s} {'E_ads(s=3)':>11s} {'E_ads(s=1)':>11s} {'dE(1-3)':>10s}")
            gs = summary[basis][gname]
            for vname in ("rxn_cas11_11", "delocalized", "fragment_separated"):
                if vname not in gs:
                    continue
                for m in ("cas", "ftpbe", "tpbe", "pt2"):
                    row = gs[vname].get(m)
                    if row:
                        print(
                            f"    {vname + ':' + m:28s} {row['e_ads_s3_ev']:+11.4f} "
                            f"{row['e_ads_s1_ev']:+11.4f} {row['spin_split_1_minus_3_ev']:+10.4f}"
                        )
            for pk in ("pyscf_casscf", "pyscf_nevpt2"):
                row = gs.get(pk)
                if row:
                    print(
                        f"    {pk:28s} {row['e_ads_s3_ev']:+11.4f} "
                        f"{row['e_ads_s1_ev']:+11.4f} {row['spin_split_1_minus_3_ev']:+10.4f}"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
