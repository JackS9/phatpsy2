#!/usr/bin/env python3
"""Track 4: EO -> AA DZP TS1 multi-state validation (100% local, checkpointed).

Diagnoses and resolves the Dec 30 DZP TS1 Attempt 2 step 15->16 two-sheet switching seam:
  1. Stage 1 — CAS(4,4) two-sheet hysteresis proof (Sheet A fwd vs Sheet B bwd from step 16).
  2. Stage 2 — CAS(6e,5o) SA(2)-CASSCF + CMS-PDFT (ftPBE, grid=4) smooth profile & EO/BIRAD anchors.
  3. Stage 3 — Independent oracles:
       - Analytical SA-CPMCSCF root-0/root-1 gradients vs central FD (h=2e-4 Bohr) at step 15.
       - Delocalized SA(2)-OO-CAS(6,5) vs PySCF SA(2)-CASSCF(6,5)/DZP on EO, BIRAD, and step 15.
  4. Stage 4 — Harvey (1998) S0/S1 MECP optimization starting from step 16 + CMS-PDFT evaluation.
  5. Stage 5 — Root-0 P-RFO saddle search (state_target_root=0) on smooth SA(2)-CAS(6e,5o)
               starting from step 15 (+ central harmonic Hessian & CMS-PDFT if converged).

Never uses fork() (safe on macOS Accelerate). Checkpoints JSON after every stage.
100% local execution ($0 GCP).

Usage:
    PYTHONPATH=. HOME=/tmp .venv/bin/python tools/run_eo_aa_dzp_ts1_multistate.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Local multi-threaded FCI/OpenMP with single-threaded BLAS (matches Stage 1-M6 local calibration).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.dimer import refine_saddle_prfo
from phatpsy.localized_vb import atom_basis
from phatpsy.mecp import (
    HarveyMECPConfig,
    find_mecp,
    trace_steepest_descent_path,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.presets import apply_preset
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb
from phatpsy.vibrations import HARTREE_TO_KCAL, compute_vibrations
from tools.generate_eo_to_aa_showcase import (
    ALL_ATOM_IDS,
    ATOM_ORDER,
    CAS44_VB_SPECS,
    _build_deck_from_coords,
    _internal_metrics,
)

# tools.generate_eo_to_aa_showcase pins OMP_NUM_THREADS=1 on import; restore local 4-thread OpenMP
# while keeping OPENBLAS_NUM_THREADS=1 for deterministic BLAS calls.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"

DEFAULT_GCP_DIAG = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_gcp_dzp_run.json"
DEFAULT_OUT = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_dzp_ts1_multistate.json"
HA_TO_EV = 27.211386245988

# CAS(6e,5o): promotes the second O1 lone pair from inactive -> active on {C1, C2, O1, H3}
# -> 9 inactive (18 e-) + 5 active (6 e-, 5 o) = 24 e- total (100 determinants).
CAS65_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": ["C1"]},
    {"role": "inactive", "atoms": ["C2"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["C1", "H1"]},
    {"role": "inactive", "atoms": ["C1", "H2"]},
    {"role": "inactive", "atoms": ["C2", "H4"]},
    {"role": "inactive", "atoms": ["C1", "C2"]},
    {"role": "inactive", "atoms": ["C2", "O1"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
]

# Delocalized CAS(6e,5o) specs for exact PySCF SA(2)-CASSCF(6,5) parity & localization pricing
DELOC_CAS65_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": list(ALL_ATOM_IDS)} for _ in range(9)
] + [
    {"role": "active", "atoms": list(ALL_ATOM_IDS)} for _ in range(5)
]


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    return round(float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 2)


def _save_checkpoint(out_path: Path, payload: Dict[str, Any]) -> None:
    payload["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    payload["peak_rss_mb"] = _peak_rss_mb()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)


def _round_coords(coords: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[round(float(x), 8) for x in row] for row in coords]


def _make_cas65_sa2_deck(
    coords: Sequence[Sequence[float]],
    label: str,
    *,
    basis: str = "DZP",
    delocalized: bool = False,
    with_cms_pdft: bool = False,
    target_root: Optional[int] = None,
    grid_level: int = 4,
    functional: str = "ftpbe",
    gtol: Optional[float] = None,
) -> Any:
    specs = DELOC_CAS65_VB_SPECS if delocalized else CAS65_VB_SPECS
    preset = "oo_cas_dzp" if (delocalized and basis == "DZP") else f"lvb_{basis.lower()}"
    overrides: Dict[str, Any] = {
        "core_embedding": "all_electron",
        "state_weights": [0.5, 0.5],
    }
    if with_cms_pdft:
        overrides.update(
            {
                "mc_pdft_functional": functional,
                "mc_pdft_grid_level": int(grid_level),
                "mc_pdft_ms_method": "cms",
            }
        )
    if target_root is not None:
        overrides["state_target_root"] = int(target_root)
    if gtol is not None:
        overrides["vb_opt_gtol"] = float(gtol)
    dk = _build_deck_from_coords(coords, label, basis=basis, vb_orbital_specs=specs)
    return apply_preset(dk, preset, extra_overrides=overrides).deck


def _extract_sa_cms_summary(res: Mapping[str, Any], wall_s: float) -> Dict[str, Any]:
    sa = res.get("state_average") or {}
    ms = res.get("ms_pdft") or {}
    e_sa = [float(x) for x in sa.get("root_energies_ha", [])]
    e_cms = [float(x) for x in ms.get("root_energies_ha", [])]
    rot = ms.get("diabat_rotation")
    rot_deg = None
    if rot and len(rot) == 2 and len(rot[0]) == 2:
        rot_deg = round(float(math.degrees(math.atan2(rot[1][0], rot[0][0]))), 4)
    return {
        "converged": bool(res.get("converged", False)),
        "cycles": int(res.get("cycles", 0)),
        "sa_energy_ha": round(float(res["total_energy"]), 8),
        "sa_root_energies_ha": [round(x, 8) for x in e_sa],
        "sa_gap_ev": round((e_sa[1] - e_sa[0]) * HA_TO_EV, 5) if len(e_sa) >= 2 else None,
        "active_natural_occupations": [
            round(float(x), 5) for x in (res.get("active_natural_occupations") or [])
        ],
        "cms_root_energies_ha": [round(x, 8) for x in e_cms],
        "cms_gap_ev": round((e_cms[1] - e_cms[0]) * HA_TO_EV, 5) if len(e_cms) >= 2 else None,
        "cms_diabatize_converged": bool(ms.get("diabatize_converged", False)) if ms else None,
        "cms_diabatize_grad_norm": float(ms["diabatize_grad_norm"]) if "diabatize_grad_norm" in ms else None,
        "cms_diabatize_iters": int(ms["diabatize_iters"]) if "diabatize_iters" in ms else None,
        "cms_q_aa_ha": round(float(ms["q_aa_ha"]), 8) if "q_aa_ha" in ms else None,
        "cms_heff_pdft_ha": ms.get("heff_pdft_ha"),
        "cms_rot_angle_deg": rot_deg,
        "wall_time_s": round(float(wall_s), 2),
    }


def _pyscf_sa2_cas65(
    coords: Sequence[Sequence[float]],
    basis: str = "DZP",
    n_prim: int = 6,
    *,
    return_mo_coeff: bool = False,
) -> Dict[str, Any]:
    from pyscf import ao2mo, gto, mcscf, scf

    atomic_z = {"C": 6.0, "O": 8.0, "H": 1.0}
    atom_tuples = [
        (atomic_z[el], tuple(float(v) for v in coords[i]), atom_basis(tuple(float(v) for v in coords[i]), el, basis))
        for i, (_aid, el) in enumerate(ATOM_ORDER)
    ]
    t0 = time.perf_counter()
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

    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a, _H=H: _H
    mf.get_ovlp = lambda *a, _S=S: _S
    mf._eri = eri
    mf.energy_nuc = lambda *a, _en=e_nuc: _en
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    mf.kernel()

    mc = mcscf.CASSCF(mf, 5, 6).state_average_([0.5, 0.5])
    # Enforce pure singlet (S=0); unconstrained PySCF mixes S=0 and S=1 (⟨S²⟩ = 1.0) on BIRAD/TS1.
    mc.fix_spin_(ss=0.0, shift=0.5)
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 120
    mc.kernel()
    e_roots = [float(x) for x in mc.e_states]
    ss_avg, mult_avg = mc.fcisolver.spin_square(mc.ci, 5, (3, 3))
    out: Dict[str, Any] = {
        "converged": bool(mc.converged),
        "spin_constrained_singlet": True,
        "spin_square_avg": float(f"{float(ss_avg):.3e}"),
        "multiplicity_avg": round(float(mult_avg), 6),
        "sa_energy_ha": round(float(mc.e_tot), 8),
        "root_energies_ha": [round(x, 8) for x in e_roots],
        "gap_ev": round((e_roots[1] - e_roots[0]) * HA_TO_EV, 5),
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    if return_mo_coeff:
        out["mo_coeff_occ_act"] = np.asarray(mc.mo_coeff[:, :14].T, dtype=float)
    return out


def _stage3c_pyscf_seeded_parity(gcp: Mapping[str, Any]) -> Dict[str, Any]:
    log("=== Stage 3c: PySCF-seeded deloc OO-CAS(6,5) parity check at TS1_step15 ===")
    coords_15 = gcp["dzp_stationary_points"]["TS1"]["trajectory"][15]["coordinates"]
    py_rec = _pyscf_sa2_cas65(coords_15, basis="DZP", n_prim=6, return_mo_coeff=True)
    mo_seed = py_rec.pop("mo_coeff_occ_act")

    t0 = time.perf_counter()
    dk_deloc = _make_cas65_sa2_deck(coords_15, "TS1_s15_deloc_pyscf_seeded", delocalized=True)
    res_deloc = run_localized_vb(dk_deloc, quiet=True, warm_orbitals=mo_seed)
    sa_e = float(res_deloc["total_energy"])
    roots = [float(x) for x in res_deloc["state_average"]["root_energies_ha"]]
    diff = sa_e - float(py_rec["sa_energy_ha"])
    out = {
        "pyscf_sa2_cas65": py_rec,
        "deloc_pyscf_seeded_sa_ha": round(sa_e, 8),
        "deloc_pyscf_seeded_roots_ha": [round(x, 8) for x in roots],
        "deloc_converged": bool(res_deloc.get("converged", False)),
        "deloc_cycles": int(res_deloc.get("cycles", 0)),
        "seeded_minus_pyscf_ha": float(f"{diff:.3e}"),
        "passes_1e5_ha_gate": bool(abs(diff) <= 1.0e-5),
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    log(
        f"  PySCF-seeded TS1_step15: deloc={sa_e:.8f} vs PySCF={py_rec['sa_energy_ha']:.8f} "
        f"(d={diff:+.2e} Ha, cyc={out['deloc_cycles']}, gate<=1e-5={out['passes_1e5_ha_gate']})"
    )
    return out


def _stage1_cas44_hysteresis(gcp: Mapping[str, Any]) -> Dict[str, Any]:
    log("=== Stage 1: CAS(4,4) two-sheet hysteresis proof (steps 16 -> 0) ===")
    t0 = time.perf_counter()
    traj = gcp["dzp_stationary_points"]["TS1"]["trajectory"]
    steps_bwd = [16, 15, 14, 13, 12, 10, 5, 0]
    rows: List[Dict[str, Any]] = []
    warm_b = None
    for st_idx in steps_bwd:
        coords = traj[st_idx]["coordinates"]
        m = _internal_metrics(np.asarray(coords, dtype=float))
        ts0 = time.perf_counter()
        dk = apply_preset(
            _build_deck_from_coords(coords, f"s{st_idx}_cas44_B", basis="DZP", vb_orbital_specs=CAS44_VB_SPECS),
            "lvb_dzp",
            extra_overrides={"core_embedding": "all_electron"},
        ).deck
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_b)
        warm_b = res["localized_orbitals_embedded"]
        e_a = float(traj[st_idx]["energy"])
        e_b = float(res["total_energy"])
        de_mha = (e_b - e_a) * 1000.0
        noons_b = [round(float(x), 5) for x in (res.get("active_natural_occupations") or [])]
        row = {
            "step": int(st_idx),
            "r_c1_o1_bohr": round(float(m["R_C1_O1_bohr"]), 4),
            "r_c1_c2_bohr": round(float(m["R_C1_C2_bohr"]), 4),
            "sheet_a_fwd_gcp_ha": round(e_a, 8),
            "sheet_b_bwd_ha": round(e_b, 8),
            "de_b_minus_a_mha": round(de_mha, 4),
            "sheet_b_converged": bool(res.get("converged", False)),
            "sheet_b_cycles": int(res.get("cycles", 0)),
            "sheet_b_noons": noons_b,
            "wall_time_s": round(time.perf_counter() - ts0, 2),
        }
        rows.append(row)
        log(
            f"  step {st_idx:2d} R(C1-O1)={row['r_c1_o1_bohr']:.4f}: "
            f"A={e_a:.6f} | B={e_b:.6f} | B-A={de_mha:+.3f} mHa | NOONs={noons_b}"
        )

    rows_asc = sorted(rows, key=lambda r: r["step"])
    crossing_bracket = None
    for a, b in zip(rows_asc, rows_asc[1:]):
        if a["de_b_minus_a_mha"] > 0.0 and b["de_b_minus_a_mha"] < 0.0:
            crossing_bracket = {
                "lower_step": a["step"],
                "upper_step": b["step"],
                "r_c1_o1_bohr_range": [a["r_c1_o1_bohr"], b["r_c1_o1_bohr"]],
                "de_b_minus_a_mha_range": [a["de_b_minus_a_mha"], b["de_b_minus_a_mha"]],
            }
            break
    return {
        "rows_ascending": rows_asc,
        "crossing_bracket": crossing_bracket,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }


def _stage2_cas65_sa2_cms_profile(gcp: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    log("=== Stage 2: CAS(6e,5o) SA(2)-CASSCF + CMS-PDFT (ftPBE, grid=4) profile & anchors ===")
    t0 = time.perf_counter()
    traj = gcp["dzp_stationary_points"]["TS1"]["trajectory"]
    sp_raw = gcp["dzp_stationary_points"]

    anchors: Dict[str, Any] = {}
    for sp_name in ("EO", "BIRAD"):
        coords = sp_raw[sp_name]["coords_bohr"]
        ts0 = time.perf_counter()
        dk = _make_cas65_sa2_deck(coords, f"{sp_name}_cas65_sa2", with_cms_pdft=True)
        res = run_localized_vb(dk, quiet=True)
        rec = _extract_sa_cms_summary(res, time.perf_counter() - ts0)
        rec["r_c1_o1_bohr"] = round(float(_internal_metrics(np.asarray(coords, dtype=float))["R_C1_O1_bohr"]), 4)
        anchors[sp_name] = rec
        log(
            f"  anchor {sp_name:5s} R={rec['r_c1_o1_bohr']:.4f}: "
            f"SA2={rec['sa_root_energies_ha']} ({rec['sa_gap_ev']:.3f} eV) | "
            f"CMS={rec['cms_root_energies_ha']} ({rec['cms_gap_ev']:.3f} eV) "
            f"diab={rec['cms_diabatize_converged']} ({rec['wall_time_s']:.1f}s)"
        )

    ridge_steps = [16, 15, 14, 10, 5, 0]
    ridge_rows: List[Dict[str, Any]] = []
    cached_orbs: Dict[str, Any] = {}
    warm = None
    for st_idx in ridge_steps:
        coords = traj[st_idx]["coordinates"]
        r_co = round(float(_internal_metrics(np.asarray(coords, dtype=float))["R_C1_O1_bohr"]), 4)
        ts0 = time.perf_counter()
        dk = _make_cas65_sa2_deck(coords, f"TS1_s{st_idx}_cas65_sa2", with_cms_pdft=True)
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm)
        warm = res.get("localized_orbitals_embedded")
        if st_idx in (15, 16):
            cached_orbs[f"step_{st_idx}"] = warm
        rec = _extract_sa_cms_summary(res, time.perf_counter() - ts0)
        rec["step"] = int(st_idx)
        rec["r_c1_o1_bohr"] = r_co
        ridge_rows.append(rec)
        log(
            f"  step {st_idx:2d} R={r_co:.4f}: "
            f"SA2={rec['sa_root_energies_ha']} ({rec['sa_gap_ev']:.3f} eV) | "
            f"CMS={rec['cms_root_energies_ha']} ({rec['cms_gap_ev']:.3f} eV) "
            f"diab={rec['cms_diabatize_converged']} rot={rec['cms_rot_angle_deg']} ({rec['wall_time_s']:.1f}s)"
        )

    ridge_asc = sorted(ridge_rows, key=lambda r: r["step"])
    e0_eo_sa = anchors["EO"]["sa_root_energies_ha"][0]
    e0_eo_cms = anchors["EO"]["cms_root_energies_ha"][0]
    for r in ridge_asc:
        r["sa_e0_rel_eo_kcal_mol"] = round((r["sa_root_energies_ha"][0] - e0_eo_sa) * HARTREE_TO_KCAL, 3)
        r["sa_e1_rel_eo_kcal_mol"] = round((r["sa_root_energies_ha"][1] - e0_eo_sa) * HARTREE_TO_KCAL, 3)
        if len(r["cms_root_energies_ha"]) >= 2:
            r["cms_e0_rel_eo_kcal_mol"] = round((r["cms_root_energies_ha"][0] - e0_eo_cms) * HARTREE_TO_KCAL, 3)
            r["cms_e1_rel_eo_kcal_mol"] = round((r["cms_root_energies_ha"][1] - e0_eo_cms) * HARTREE_TO_KCAL, 3)
    anchors["BIRAD"]["sa_e0_rel_eo_kcal_mol"] = round(
        (anchors["BIRAD"]["sa_root_energies_ha"][0] - e0_eo_sa) * HARTREE_TO_KCAL, 3
    )
    anchors["BIRAD"]["cms_e0_rel_eo_kcal_mol"] = round(
        (anchors["BIRAD"]["cms_root_energies_ha"][0] - e0_eo_cms) * HARTREE_TO_KCAL, 3
    )
    return {
        "active_space": "CAS(6e,5o) on {C1,C2,O1,H3} (9 inactive + 5 active, 100 dets)",
        "functional": "ftpbe",
        "grid_level": 4,
        "anchors": anchors,
        "ridge_ascending": ridge_asc,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }, cached_orbs


def _stage3_oracles(
    gcp: Mapping[str, Any],
    stage2: Mapping[str, Any],
    cached_orbs: Mapping[str, Any],
) -> Dict[str, Any]:
    log("=== Stage 3: Independent oracles (SA-CPMCSCF FD parity + PySCF SA(2)-CASSCF(6,5)) ===")
    t0 = time.perf_counter()
    traj = gcp["dzp_stationary_points"]["TS1"]["trajectory"]
    sp_raw = gcp["dzp_stationary_points"]
    coords_15 = np.asarray(traj[15]["coordinates"], dtype=float)

    # 3a. Analytical SA-CPMCSCF vs central FD (h=2e-4 Bohr) on O1_z (atom 2, ax 2) & C1_x (atom 0, ax 0)
    drv = LocalizedVBDriver(quiet=True)
    dk_15 = _make_cas65_sa2_deck(coords_15, "TS1_s15_grad_check", gtol=1.0e-10)
    tg0 = time.perf_counter()
    out_an = drv.sa_root_gradients_and_nacme(
        dk_15,
        roots=(0, 1),
        compute_nacme=True,
        nacme_pairs=[(0, 1)],
        quiet=True,
        warm_orbitals=cached_orbs.get("step_15"),
    )
    grad_wall_s = time.perf_counter() - tg0
    warm_15 = out_an["state"].get("localized_orbitals_embedded")
    h = 2.0e-4
    fd_checks: List[Dict[str, Any]] = []
    max_err = 0.0
    for atom_idx, atom_label, ax_idx, ax_label in ((2, "O1", 2, "z"), (0, "C1", 0, "x")):
        c_p = coords_15.copy()
        c_m = coords_15.copy()
        c_p[atom_idx, ax_idx] += h
        c_m[atom_idx, ax_idx] -= h
        rp = run_localized_vb(_make_cas65_sa2_deck(c_p, "fd_p", gtol=1.0e-10), quiet=True, warm_orbitals=warm_15)
        rm = run_localized_vb(_make_cas65_sa2_deck(c_m, "fd_m", gtol=1.0e-10), quiet=True, warm_orbitals=warm_15)
        for root_k in (0, 1):
            ep = float(rp["state_average"]["root_energies_ha"][root_k])
            em = float(rm["state_average"]["root_energies_ha"][root_k])
            g_fd = (ep - em) / (2.0 * h)
            g_an = float(out_an["root_gradients"][root_k][atom_idx, ax_idx])
            err = abs(g_an - g_fd)
            max_err = max(max_err, err)
            fd_checks.append(
                {
                    "coord": f"{atom_label}_{ax_label}",
                    "root": root_k,
                    "g_analytic_ha_bohr": round(g_an, 10),
                    "g_fd_ha_bohr": round(g_fd, 10),
                    "abs_err_ha_bohr": float(f"{err:.3e}"),
                }
            )
            log(f"  FD check {atom_label}_{ax_label} root {root_k}: an={g_an:+.8f} fd={g_fd:+.8f} |err|={err:.2e}")
    h01_norm = float(np.linalg.norm(out_an["interstate_couplings"][(0, 1)]))
    fd_summary = {
        "step_size_bohr": h,
        "single_sa_grad_wall_s": round(grad_wall_s, 2),
        "interstate_h01_norm_ha_bohr": round(h01_norm, 6),
        "max_abs_err_ha_bohr": float(f"{max_err:.3e}"),
        "passes_1e6_gate": bool(max_err <= 1.0e-6),
        "cpmcscf_diagnostics": out_an["cpmcscf_diagnostics"],
        "checks": fd_checks,
    }
    log(f"  SA-CPMCSCF single grad wall = {grad_wall_s:.2f}s | max |err| = {max_err:.2e} Ha/Bohr | ||h_01|| = {h01_norm:.4f}")

    # 3b. PySCF SA(2)-CASSCF(6,5)/DZP vs delocalized SA(2)-OO-CAS(6,5) & priced bond-local localization
    pyscf_rows: Dict[str, Any] = {}
    max_pyscf_diff_ha = 0.0
    local_ref_sa = {
        "EO": stage2["anchors"]["EO"]["sa_energy_ha"],
        "BIRAD": stage2["anchors"]["BIRAD"]["sa_energy_ha"],
        "TS1_step15": next(r["sa_energy_ha"] for r in stage2["ridge_ascending"] if r["step"] == 15),
    }
    for label, coords in (
        ("EO", sp_raw["EO"]["coords_bohr"]),
        ("BIRAD", sp_raw["BIRAD"]["coords_bohr"]),
        ("TS1_step15", traj[15]["coordinates"]),
    ):
        ts0 = time.perf_counter()
        dk_deloc = _make_cas65_sa2_deck(coords, f"{label}_deloc_cas65_sa2", delocalized=True)
        res_deloc = run_localized_vb(dk_deloc, quiet=True)
        deloc_sa_e = float(res_deloc["total_energy"])
        deloc_roots = [float(x) for x in res_deloc["state_average"]["root_energies_ha"]]
        deloc_wall = round(time.perf_counter() - ts0, 2)

        py_rec = _pyscf_sa2_cas65(coords, basis="DZP", n_prim=6)
        diff_ha = deloc_sa_e - py_rec["sa_energy_ha"]
        max_pyscf_diff_ha = max(max_pyscf_diff_ha, abs(diff_ha))
        loc_price_mha = (float(local_ref_sa[label]) - deloc_sa_e) * 1000.0
        pyscf_rows[label] = {
            "deloc_oo_cas65_sa_ha": round(deloc_sa_e, 8),
            "deloc_oo_cas65_roots_ha": [round(x, 8) for x in deloc_roots],
            "deloc_converged": bool(res_deloc.get("converged", False)),
            "deloc_wall_time_s": deloc_wall,
            "pyscf_sa2_cas65": py_rec,
            "deloc_minus_pyscf_ha": float(f"{diff_ha:.3e}"),
            "bond_local_minus_deloc_mha": round(loc_price_mha, 4),
        }
        log(
            f"  PySCF {label:10s}: deloc={deloc_sa_e:.6f} vs PySCF={py_rec['sa_energy_ha']:.6f} "
            f"(d={diff_ha:+.2e} Ha) | loc_price={loc_price_mha:+.3f} mHa"
        )

    return {
        "sa_cpmcscf_fd": fd_summary,
        "pyscf_sa2_cas65_parity": {
            "rows": pyscf_rows,
            "max_abs_deloc_minus_pyscf_ha": float(f"{max_pyscf_diff_ha:.3e}"),
            "passes_1e4_ha_gate": bool(max_pyscf_diff_ha <= 1.0e-4),
        },
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }


def _stage4_harvey_mecp(
    gcp: Mapping[str, Any],
    stage2: Mapping[str, Any],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Any]:
    log("=== Stage 4: Fast Harvey (1998) S0/S1 MECP on SA(2)-CAS(6e,5o) from step 16 (compute_nacme=False, rtol=1e-6) ===")
    t0 = time.perf_counter()
    coords_16 = np.asarray(gcp["dzp_stationary_points"]["TS1"]["trajectory"][16]["coordinates"], dtype=float)
    dk_16 = _make_cas65_sa2_deck(coords_16, "TS1_mecp_cas65_sa2")
    drv = LocalizedVBDriver(quiet=True)
    warm_box: List[Optional[Any]] = [None]

    def _eval_mecp(x: np.ndarray, _it: int) -> Tuple[float, np.ndarray, float, np.ndarray]:
        ts = time.perf_counter()
        step_coords = x.reshape(len(ATOM_ORDER), 3).tolist()
        step_dk = _make_cas65_sa2_deck(step_coords, f"TS1_mecp_it{_it}")
        out_sa = drv.sa_root_gradients_and_nacme(
            step_dk,
            roots=(0, 1),
            compute_nacme=False,
            cpmcscf_rtol=1.0e-6,
            quiet=True,
            warm_orbitals=warm_box[0],
        )
        warm_box[0] = out_sa["state"].get("localized_orbitals_embedded")
        er = out_sa["root_energies_ha"]
        g0 = np.asarray(out_sa["root_gradients"][0], dtype=float).ravel()
        g1 = np.asarray(out_sa["root_gradients"][1], dtype=float).ravel()
        log(f"    (eval it {_it} took {time.perf_counter()-ts:.1f}s)")
        return float(er[0]), g0, float(er[1]), g1

    def _cb(rec: Dict[str, Any]) -> None:
        log(
            f"  [MECP it {rec['iter']:2d}] E0={rec['e1_ha']:.6f} E1={rec['e2_ha']:.6f} "
            f"|dE|={rec['abs_delta_e_ha']:.2e} Ha ({rec['abs_delta_e_ha']*HA_TO_EV:.4f} eV) "
            f"||g_tan||_inf={rec['tangent_grad_inf']:.2e} back={rec['backtracked']}"
        )

    cfg = HarveyMECPConfig(
        max_iterations=18,
        energy_diff_tol_ha=1.0e-4,
        tangent_grad_tol_ha_bohr=1.0e-3,
        max_step_bohr=0.06,
        secant_seam_damping=True,
    )
    mecp = find_mecp(coords_16.ravel(), _eval_mecp, config=cfg, callback=_cb)
    coords_mecp = mecp.x_mecp.reshape(len(ATOM_ORDER), 3)
    m_mecp = _internal_metrics(coords_mecp)

    # One high-precision gradient + NACME at the final MECP geometry
    log("  Computing high-precision SA-CPMCSCF + NACME (rtol=1e-9) at final MECP...")
    th = time.perf_counter()
    dk_hp = _make_cas65_sa2_deck(coords_mecp, "TS1_mecp_hp", gtol=1.0e-10)
    hp_out = drv.sa_root_gradients_and_nacme(
        dk_hp,
        roots=(0, 1),
        compute_nacme=True,
        nacme_pairs=[(0, 1)],
        cpmcscf_rtol=1.0e-9,
        quiet=True,
        warm_orbitals=warm_box[0],
    )
    warm_mecp = hp_out["state"].get("localized_orbitals_embedded")
    g0_hp = np.asarray(hp_out["root_gradients"][0], dtype=float).ravel()
    g1_hp = np.asarray(hp_out["root_gradients"][1], dtype=float).ravel()
    h01_norm = round(float(np.linalg.norm(hp_out["interstate_couplings"][(0, 1)])), 6)
    dot_g0_g1 = round(float(np.dot(g0_hp, g1_hp)), 8)
    cos_g0_g1 = round(
        float(np.dot(g0_hp, g1_hp) / max(np.linalg.norm(g0_hp) * np.linalg.norm(g1_hp), 1.0e-16)),
        5,
    )
    log(f"    (high-precision final eval: {time.perf_counter()-th:.1f}s, ||h_01||={h01_norm}, cos(g0,g1)={cos_g0_g1})")

    # Evaluate CMS-PDFT (ftPBE, grid=4) at the final MECP geometry
    tc = time.perf_counter()
    dk_cms = _make_cas65_sa2_deck(coords_mecp, "TS1_mecp_cms", with_cms_pdft=True)
    res_cms = run_localized_vb(dk_cms, quiet=True, warm_orbitals=warm_mecp)
    cms_rec = _extract_sa_cms_summary(res_cms, time.perf_counter() - tc)

    e0_eo_sa = stage2["anchors"]["EO"]["sa_root_energies_ha"][0]
    e0_eo_cms = stage2["anchors"]["EO"]["cms_root_energies_ha"][0]
    e0_birad_cms = stage2["anchors"]["BIRAD"]["cms_root_energies_ha"][0]
    out = {
        "converged": bool(mecp.converged),
        "stop_reason": str(mecp.stop_reason),
        "n_iterations": int(mecp.n_iterations),
        "cpmcscf_rtol_opt": 1.0e-6,
        "coords_bohr": _round_coords(coords_mecp.tolist()),
        "metrics": m_mecp,
        "e0_ha": round(float(mecp.e1_ha), 8),
        "e1_ha": round(float(mecp.e2_ha), 8),
        "abs_energy_diff_ha": float(f"{abs(mecp.energy_diff_ha):.3e}"),
        "abs_energy_diff_ev": round(float(abs(mecp.energy_diff_ha) * HA_TO_EV), 5),
        "tangent_grad_inf": float(f"{mecp.tangent_grad_inf:.3e}"),
        "tangent_grad_l2": float(f"{mecp.tangent_grad_l2:.3e}"),
        "g0_norm_l2": round(float(np.linalg.norm(g0_hp)), 6),
        "g1_norm_l2": round(float(np.linalg.norm(g1_hp)), 6),
        "dot_g0_g1": dot_g0_g1,
        "cos_g0_g1": cos_g0_g1,
        "interstate_h01_norm_ha_bohr": h01_norm,
        "seam_normal": [round(float(v), 8) for v in mecp.seam_normal],
        "sa_e0_rel_eo_kcal_mol": round((float(mecp.e1_ha) - e0_eo_sa) * HARTREE_TO_KCAL, 3),
        "cms_pdft_at_mecp": cms_rec,
        "cms_e0_rel_eo_kcal_mol": round((cms_rec["cms_root_energies_ha"][0] - e0_eo_cms) * HARTREE_TO_KCAL, 3),
        "cms_e1_rel_eo_kcal_mol": round((cms_rec["cms_root_energies_ha"][1] - e0_eo_cms) * HARTREE_TO_KCAL, 3),
        "cms_e0_rel_birad_kcal_mol": round((cms_rec["cms_root_energies_ha"][0] - e0_birad_cms) * HARTREE_TO_KCAL, 3),
        "history": [
            {
                "iter": int(h["iter"]),
                "e0_ha": round(float(h["e1_ha"]), 8),
                "e1_ha": round(float(h["e2_ha"]), 8),
                "abs_delta_e_ha": float(f"{h['abs_delta_e_ha']:.3e}"),
                "tangent_grad_inf": float(f"{h['tangent_grad_inf']:.3e}"),
                "backtracked": bool(h["backtracked"]),
            }
            for h in mecp.history
        ],
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    log(
        f"  MECP done: conv={out['converged']} ({out['stop_reason']}, {out['n_iterations']} it) "
        f"R(C1-O1)={m_mecp['R_C1_O1_bohr']:.4f} |dE|={out['abs_energy_diff_ha']:.2e} Ha "
        f"tan_inf={out['tangent_grad_inf']:.2e} | SA_rel_EO={out['sa_e0_rel_eo_kcal_mol']:+.2f} "
        f"CMS_rel_EO={out['cms_e0_rel_eo_kcal_mol']:+.2f} (vs BIRAD {out['cms_e0_rel_birad_kcal_mol']:+.2f}) kcal/mol"
    )
    return out, coords_mecp.ravel(), np.asarray(mecp.seam_normal, dtype=float), warm_mecp


def _stage5_topology_check(
    x_mecp: np.ndarray,
    seam_normal: np.ndarray,
    warm_mecp: Any,
    e0_mecp_ha: float,
) -> Dict[str, Any]:
    log("=== Stage 5: Bidirectional S0 steepest-descent topology check from MECP ± 0.04 * x1_hat ===")
    t0 = time.perf_counter()
    drv = LocalizedVBDriver(quiet=True)
    x1_hat = np.asarray(seam_normal, dtype=float).ravel()
    norm = float(np.linalg.norm(x1_hat))
    if norm < 1.0e-8:
        return {"skipped": True, "reason": "seam_normal_zero"}
    x1_hat = x1_hat / norm

    # Orient +x1_hat toward increasing R(C1-O1) (BIRAD side)
    r0 = float(_internal_metrics(x_mecp.reshape(len(ATOM_ORDER), 3))["R_C1_O1_bohr"])
    rp = float(_internal_metrics((x_mecp + 0.04 * x1_hat).reshape(len(ATOM_ORDER), 3))["R_C1_O1_bohr"])
    if rp < r0:
        x1_hat = -x1_hat

    results: Dict[str, Any] = {"r_c1_o1_mecp_bohr": round(r0, 4)}
    for side_label, sign in (("eo_side", -1.0), ("birad_side", +1.0)):
        x_start = x_mecp + sign * 0.04 * x1_hat
        warm_box: List[Optional[Any]] = [warm_mecp]
        meta: List[Dict[str, Any]] = []

        def _eval_s0(x: np.ndarray, step_idx: int) -> Tuple[float, np.ndarray]:
            coords = x.reshape(len(ATOM_ORDER), 3)
            dk = _make_cas65_sa2_deck(coords.tolist(), f"topo_{side_label}_{step_idx}")
            out_s0 = drv.sa_root_gradients_and_nacme(
                dk,
                roots=(0,),
                compute_nacme=False,
                cpmcscf_rtol=1.0e-6,
                quiet=True,
                warm_orbitals=warm_box[0],
            )
            warm_box[0] = out_s0["state"].get("localized_orbitals_embedded")
            e_roots = out_s0["root_energies_ha"]
            e0 = float(e_roots[0])
            gap_ev = float((e_roots[1] - e_roots[0]) * HA_TO_EV)
            r_co = float(_internal_metrics(coords)["R_C1_O1_bohr"])
            g0 = np.asarray(out_s0["root_gradients"][0], dtype=float).ravel()
            meta.append(
                {
                    "step": int(step_idx),
                    "r_c1_o1_bohr": round(r_co, 4),
                    "e0_ha": round(e0, 8),
                    "de0_vs_mecp_kcal_mol": round((e0 - e0_mecp_ha) * HARTREE_TO_KCAL, 3),
                    "sa_gap_ev": round(gap_ev, 5),
                    "g0_inf": float(f"{np.max(np.abs(g0)):.3e}"),
                }
            )
            log(
                f"  [{side_label} step {step_idx}] R(C1-O1)={r_co:.4f} E0={e0:.8f} "
                f"(dE={((e0-e0_mecp_ha)*HARTREE_TO_KCAL):+.3f} kcal/mol) gap={gap_ev:.4f} eV ||g0||_inf={np.max(np.abs(g0)):.2e}"
            )
            return e0, g0

        tr = trace_steepest_descent_path(
            x_start,
            _eval_s0,
            n_steps=5,
            step_size_bohr=0.05,
            grad_tol_ha_bohr=1.0e-3,
        )
        results[side_label] = {
            "energy_lowered_from_start": bool(tr["energy_lowered"]),
            "end_below_mecp": bool(meta[-1]["e0_ha"] < e0_mecp_ha),
            "points": meta,
        }

    both_below = bool(results["eo_side"]["end_below_mecp"] and results["birad_side"]["end_below_mecp"])
    results["topology"] = "peaked_ci_barrier_both_sides_lowered" if both_below else "sloped_ci_or_ridge_one_side_climbed"
    results["wall_time_s"] = round(time.perf_counter() - t0, 2)
    log(f"  Topology classification: {results['topology']}")
    return results


def _stage5_root0_prfo(
    gcp: Mapping[str, Any],
    stage2: Mapping[str, Any],
    grad_wall_s: float,
) -> Dict[str, Any]:
    log("=== Stage 5: Root-0 P-RFO saddle search on smooth SA(2)-CAS(6e,5o) from step 15 ===")
    t0 = time.perf_counter()
    if grad_wall_s > 90.0:
        msg = f"Single SA-CPMCSCF gradient took {grad_wall_s:.1f}s > 90s; skipping Stage 5 P-RFO for re-plan."
        log("  " + msg)
        return {"skipped": True, "reason": msg, "single_sa_grad_wall_s": round(grad_wall_s, 2)}

    max_cyc = 20 if grad_wall_s <= 45.0 else 12
    recalc = 6 if grad_wall_s <= 45.0 else 8
    coords_15 = np.asarray(gcp["dzp_stationary_points"]["TS1"]["trajectory"][15]["coordinates"], dtype=float)
    dk_15 = _make_cas65_sa2_deck(coords_15, "TS1_prfo_root0_cas65_sa2", target_root=0)
    drv = LocalizedVBDriver(quiet=True)

    prfo_hist: List[Dict[str, Any]] = []

    def _pcb(info: Dict[str, Any]) -> None:
        cyc = info.get("cycle")
        en = info.get("energy_ha")
        gn = info.get("grad_norm")
        cv = info.get("curvature")
        el = info.get("elapsed_s")
        prfo_hist.append(
            {
                "cycle": cyc,
                "energy_ha": round(float(en), 8) if en is not None else None,
                "grad_norm": float(f"{float(gn):.3e}") if gn is not None else None,
                "curvature": round(float(cv), 6) if cv is not None else None,
                "elapsed_s": round(float(el), 1) if el is not None else None,
            }
        )
        log(f"  [P-RFO cyc {cyc}] E0={en:.8f} |g|={gn:.2e} C={cv:+.5f} ({el:.1f}s)")

    res = refine_saddle_prfo(
        dk_15,
        driver=drv,
        max_cycles=max_cyc,
        force_tol=3.0e-4,
        step_size=0.005,
        trust_radius=0.08,
        hessian_recalc=recalc,
        hessian_method="forward",
        progress_callback=_pcb,
        quiet=True,
    )
    coords_end = np.asarray([a.xyz for a in res.saddle_deck.geometry], dtype=float)
    m_end = _internal_metrics(coords_end)

    # Evaluate SA(2)+CMS-PDFT at final P-RFO geometry
    dk_cms = _make_cas65_sa2_deck(coords_end, "TS1_prfo_end_cms", with_cms_pdft=True)
    res_cms = run_localized_vb(dk_cms, quiet=True)
    cms_rec = _extract_sa_cms_summary(res_cms, 0.0)

    e0_eo_sa = stage2["anchors"]["EO"]["sa_root_energies_ha"][0]
    e0_eo_cms = stage2["anchors"]["EO"]["cms_root_energies_ha"][0]
    out: Dict[str, Any] = {
        "skipped": False,
        "max_cycles": max_cyc,
        "hessian_recalc": recalc,
        "hessian_method": "forward",
        "force_tol": 3.0e-4,
        "converged": bool(res.converged),
        "num_cycles": int(res.num_cycles),
        "num_gradient_evals": int(res.num_gradient_evals),
        "saddle_energy_ha": round(float(res.saddle_energy), 8),
        "initial_energy_ha": round(float(res.initial_energy), 8),
        "final_curvature": round(float(res.final_curvature), 6),
        "final_force_norm": float(f"{res.final_force_norm:.3e}"),
        "coords_bohr": _round_coords(coords_end.tolist()),
        "metrics": m_end,
        "sa_e0_rel_eo_kcal_mol": round((float(res.saddle_energy) - e0_eo_sa) * HARTREE_TO_KCAL, 3),
        "cms_pdft_at_end": cms_rec,
        "cms_e0_rel_eo_kcal_mol": round((cms_rec["cms_root_energies_ha"][0] - e0_eo_cms) * HARTREE_TO_KCAL, 3),
        "progress_history": prfo_hist,
    }
    log(
        f"  P-RFO done: conv={out['converged']} cyc={out['num_cycles']} "
        f"E0={out['saddle_energy_ha']:.8f} C={out['final_curvature']:+.5f} "
        f"||F||={out['final_force_norm']:.2e} R(C1-O1)={m_end['R_C1_O1_bohr']:.4f} "
        f"SA_gap={cms_rec['sa_gap_ev']:.4f} eV"
    )

    if res.converged and res.final_curvature < 0.0:
        log("  Running central harmonic Hessian verification on converged root-0 S0 saddle...")
        tv0 = time.perf_counter()
        vib = compute_vibrations(
            res.saddle_deck,
            driver=drv,
            method="central",
            step_size=0.005,
            symmetry_number=1,
            quiet=True,
        )
        imag_modes = [
            {
                "frequency_cm": round(float(m.frequency_cm), 2),
                "reduced_mass_amu": round(float(m.reduced_mass_amu), 4),
            }
            for m in vib.imaginary_modes
        ]
        th = vib.thermochemistry
        out["hessian_verification"] = {
            "method": "central",
            "step_size_bohr": 0.005,
            "num_imaginary": int(vib.num_imaginary),
            "imaginary_modes": imag_modes,
            "zpe_kcal_mol": round(float(th.zero_point_energy_kcal), 4),
            "h_corr_298_kcal_mol": round(float(th.thermal_enthalpy_kcal), 4),
            "wall_time_s": round(time.perf_counter() - tv0, 2),
        }
        # Also evaluate delocalized SA(2)-OO-CAS(6,5) + PySCF SA(2)-CASSCF(6,5) at converged saddle
        dk_deloc = _make_cas65_sa2_deck(coords_end, "TS1_saddle_deloc_cas65_sa2", delocalized=True)
        res_deloc = run_localized_vb(dk_deloc, quiet=True)
        py_rec = _pyscf_sa2_cas65(coords_end, basis="DZP", n_prim=6)
        out["oracle_at_saddle"] = {
            "deloc_oo_cas65_sa_ha": round(float(res_deloc["total_energy"]), 8),
            "deloc_oo_cas65_roots_ha": [round(float(x), 8) for x in res_deloc["state_average"]["root_energies_ha"]],
            "pyscf_sa2_cas65": py_rec,
            "deloc_minus_pyscf_ha": float(f"{float(res_deloc['total_energy']) - py_rec['sa_energy_ha']:.3e}"),
        }
        log(
            f"  Hessian verified: n_imag={vib.num_imaginary} imag={imag_modes} "
            f"ZPE={th.zero_point_energy_kcal:.3f} kcal/mol | "
            f"deloc-PySCF={out['oracle_at_saddle']['deloc_minus_pyscf_ha']:.2e} Ha"
        )

    out["wall_time_s"] = round(time.perf_counter() - t0, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 4: EO -> AA DZP TS1 multi-state validation.")
    parser.add_argument("--gcp-diag", type=Path, default=DEFAULT_GCP_DIAG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpointed stages in --out.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    gcp = json.loads(args.gcp_diag.read_text(encoding="utf-8"))
    if args.resume and args.out.is_file():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        log(f"Resuming from checkpoint {args.out}: keys={list(payload.keys())}")
    else:
        payload = {
            "schema_version": "1.0",
            "study": "Track 4: EO -> AA DZP/STO-6G TS1 multi-state validation (CAS(4,4) hysteresis vs CAS(6,5) SA(2)+CMS-PDFT)",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source_gcp_diagnostic": str(args.gcp_diag.relative_to(REPO_ROOT)),
            "where_ran": {
                "venue": "local-macos",
                "platform": platform.platform(),
                "arch": platform.machine(),
                "python_version": platform.python_version(),
                "threads_env": {
                    "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                },
            },
            "gcp_cost_usd": 0.0,
        }

    # Update threads provenance for resumed continuation runs
    payload.setdefault("where_ran", {})["continuation_threads_env"] = {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }

    if "stage1_cas44_hysteresis" not in payload:
        payload["stage1_cas44_hysteresis"] = _stage1_cas44_hysteresis(gcp)
        _save_checkpoint(args.out, payload)

    cached_orbs: Dict[str, Any] = {}
    if "stage2_cas65_sa2_cms_profile" not in payload:
        stage2, cached_orbs = _stage2_cas65_sa2_cms_profile(gcp)
        payload["stage2_cas65_sa2_cms_profile"] = stage2
        _save_checkpoint(args.out, payload)
    else:
        stage2 = payload["stage2_cas65_sa2_cms_profile"]

    if "stage3_oracles" not in payload:
        payload["stage3_oracles"] = _stage3_oracles(gcp, stage2, cached_orbs)
        _save_checkpoint(args.out, payload)

    pyscf_block = payload["stage3_oracles"]["pyscf_sa2_cas65_parity"]
    if "ts1_step15_pyscf_seeded_check" not in pyscf_block:
        pyscf_block["ts1_step15_pyscf_seeded_check"] = _stage3c_pyscf_seeded_parity(gcp)
        _save_checkpoint(args.out, payload)

    warm_mecp = None
    x_mecp: Optional[np.ndarray] = None
    seam_normal: Optional[np.ndarray] = None
    if "stage4_harvey_mecp" not in payload:
        stage4, x_mecp, seam_normal, warm_mecp = _stage4_harvey_mecp(gcp, stage2)
        payload["stage4_harvey_mecp"] = stage4
        _save_checkpoint(args.out, payload)
    else:
        stage4 = payload["stage4_harvey_mecp"]
        x_mecp = np.asarray(stage4["coords_bohr"], dtype=float).ravel()
        seam_normal = np.asarray(stage4["seam_normal"], dtype=float).ravel()

    if "stage5_topology_check" not in payload:
        assert x_mecp is not None and seam_normal is not None
        payload["stage5_topology_check"] = _stage5_topology_check(
            x_mecp, seam_normal, warm_mecp, float(stage4["e0_ha"])
        )
        _save_checkpoint(args.out, payload)

    payload["total_wall_time_s"] = round(float(payload.get("total_wall_time_s", 0.0)) + (time.perf_counter() - t_all), 2)
    payload["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    _save_checkpoint(args.out, payload)
    log(f"=== Track 4 complete: wrote {args.out} (peak RSS {payload['peak_rss_mb']} MB) ===")


if __name__ == "__main__":
    main()
