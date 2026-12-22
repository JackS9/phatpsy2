"""Shared diatomic showcase ladder generator engine for N2, CO, and NO (Stage 1 PR 1B).

Generates unified-schema showcase datasets (``phatpsy.showcase_dataset``) across:
- Clean one-variable-at-a-time PHATPSY ladder:
  ``l0_strict_1c`` -> ``lvb_sz`` -> ``lvb_dz`` -> ``lvb_dzp`` -> ``lvb_tzp`` ->
  ``oo_cas_dzp`` -> ``mc_pdft_dzp`` -> ``oo_mc_pdft_strict`` ->
  ``pt2_dzp`` -> ``oo_pt2``
  (1-hop omitted on diatomics because no third atom exists; explicitly stated
  in ``provenance.notes``.)
- Same-basis (DZP/STO-6G) PySCF external references:
  ``pyscf_casscf_dzp``, ``pyscf_nevpt2_dzp``, ``pyscf_ccsd_t_dzp``.

Key scientific invariants:
- Geometry optimized per rung (1D PES bracket + polynomial minimum + 3-point
  harmonic stencil at ``R_e``); no single-point-at-R_expt presented as optimized.
- Exact separated-atom asymptotes evaluated at the identical basis and
  correlation level for every rung, fixing the CO/NO ``R=5.0 Bohr`` wrong-asymptote
  defect (+2.5 to +3.2 eV bias in stage3c).
- Signed dipole tracked at every rung (physics convention: z-axis A -> B,
  so ``dipole_z_debye > 0`` means ``A(-) B(+)``).
- Full electronic convergence records per rung with R5 guard labeling.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.presets import apply_preset, compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import (
    ConvergenceRecord,
    DEFAULT_SHOWCASE_TOLERANCES,
    ShowcaseDataset,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903
AU_TO_DEBYE = 2.541746473
CM_TO_EV = 1.239841984e-4
# Harmonic frequency conversion: sqrt(Ha / (Bohr^2 * amu)) -> cm^-1
_FREQ_AU_AMU_TO_CM = 5140.487143

ATOMIC_MASSES_AMU: Dict[str, float] = {
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
}

# Ground-state atomic spin multiplicities (2S) for separated-atom dissociation limits
ATOMIC_GROUND_2S: Dict[str, int] = {
    "C": 2,  # ^3P
    "N": 3,  # ^4S
    "O": 2,  # ^3P
}

DIATOMIC_LADDER_PRESETS: Tuple[str, ...] = (
    "l0_strict_1c",
    "lvb_sz",
    "lvb_dz",
    "lvb_dzp",
    "lvb_tzp",
    "oo_cas_dzp",
    "mc_pdft_dzp",
    "oo_mc_pdft_strict",
    "pt2_dzp",
    "oo_pt2",
)


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _set_diatomic_bond_length(deck: CalculationDeck, r_bohr: float) -> CalculationDeck:
    """Return a copy of a diatomic deck with bond length set to ``r_bohr`` along z."""
    d = copy.deepcopy(deck)
    if d.geometry[1].equivalent_to:
        # Homonuclear symmetric placement: N1 at +R/2, N2 at -R/2
        d.geometry[0].xyz = [0.0, 0.0, 0.5 * float(r_bohr)]
        d.geometry[1].xyz = [0.0, 0.0, -0.5 * float(r_bohr)]
    else:
        # Heteronuclear canonical placement: A at 0, B at +R
        d.geometry[0].xyz = [0.0, 0.0, 0.0]
        d.geometry[1].xyz = [0.0, 0.0, float(r_bohr)]
    return d


def _extract_energy_and_conv(res: Dict[str, Any], preset_name: str) -> Tuple[float, ConvergenceRecord, Dict[str, Any]]:
    """Extract the rung's target total energy, R5-compliant ConvergenceRecord, and OO drift metrics."""
    drift: Dict[str, Any] = {}
    if preset_name == "oo_mc_pdft_strict":
        mc = res["mc_pdft"]
        oo = mc["orbital_optimization"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_final_norm_l2", oo.get("grad_final_norm_inf"))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if not conv_flag and sr == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "mc_pdft_dzp":
        mc = res["mc_pdft"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "oo_pt2":
        pt2 = res["pair_domain_pt2"]
        oo = pt2["orbital_feedback"]
        energy = float(oo["e_tot_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_norm_l2", oo.get("grad_norm_inf"))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if not conv_flag and sr == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    if preset_name == "pt2_dzp":
        pt2 = res["pair_domain_pt2"]
        energy = float(pt2["e_tot_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift

    # Bare VB / OO-CAS rungs
    energy = float(res["total_energy"])
    conv_flag = bool(res.get("converged", False))
    sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
    gn = res.get("optimization_grad_norm")
    gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
    iters = int(res.get("cycles", 0))
    return energy, ConvergenceRecord(conv_flag, sr, gn_val, iters), drift


def _compute_mayer_bo_and_lowdin_spins(res: Dict[str, Any], atom_ids: List[str]) -> Tuple[Optional[float], Dict[str, float]]:
    """Compute Mayer bond order (A-B) and Lowdin atomic spin populations from AO 1-RDM."""
    P = res.get("rdm1_ao")
    S = res.get("ao_overlap")
    if P is None or S is None:
        return None, {}
    P_arr = np.asarray(P, dtype=float)
    S_arr = np.asarray(S, dtype=float)
    basis_info = res.get("basis_info")
    idx_a: List[int] = []
    idx_b: List[int] = []
    if isinstance(basis_info, dict) and "iatomx" in basis_info:
        iatomx = np.asarray(basis_info["iatomx"], dtype=int)
        if iatomx.size == S_arr.shape[0]:
            idx_a = [int(i) for i in np.where(iatomx == 1)[0]]
            idx_b = [int(i) for i in np.where(iatomx == 2)[0]]
    elif isinstance(basis_info, list) and len(basis_info) == S_arr.shape[0]:
        idx_a = [i for i, b in enumerate(basis_info) if int(b.get("atom_index", b.get("atom", 0))) == 0]
        idx_b = [i for i, b in enumerate(basis_info) if int(b.get("atom_index", b.get("atom", 0))) == 1]
    if not idx_a or not idx_b:
        return None, {}

    # Mayer bond order for closed/open shell: Tr[(P S)_{AB} (P S)_{BA}] + Tr[(P_s S)_{AB} (P_s S)_{BA}]
    PS = P_arr @ S_arr
    bo = float(np.sum(PS[np.ix_(idx_a, idx_b)] * PS[np.ix_(idx_b, idx_a)].T))
    P_spin = res.get("rdm1_ao_spin")
    lowdin_spins: Dict[str, float] = {}
    if P_spin is not None:
        Ps_arr = np.asarray(P_spin, dtype=float)
        if Ps_arr.ndim == 3 and Ps_arr.shape[0] == 2:
            Ps_arr = Ps_arr[0] - Ps_arr[1]
        if Ps_arr.shape == S_arr.shape:
            PsS = Ps_arr @ S_arr
            bo += float(np.sum(PsS[np.ix_(idx_a, idx_b)] * PsS[np.ix_(idx_b, idx_a)].T))
            # Lowdin S^{1/2} P_s S^{1/2}
            w, v = np.linalg.eigh(0.5 * (S_arr + S_arr.T))
            w_pos = np.maximum(w, 0.0)
            S_half = (v * np.sqrt(w_pos)) @ v.T
            L_spin = S_half @ Ps_arr @ S_half
            lowdin_spins = {
                atom_ids[0]: round(float(np.sum(np.diag(L_spin)[idx_a])), 6),
                atom_ids[1]: round(float(np.sum(np.diag(L_spin)[idx_b])), 6),
            }
    return round(bo, 4), lowdin_spins


def _dipole_polarity_label(elem_a: str, elem_b: str, dipole_z_debye: float) -> str:
    if elem_a == elem_b:
        return "nonpolar (D_inf_h)"
    if abs(dipole_z_debye) < 1.0e-5:
        return "near-zero"
    if dipole_z_debye > 0.0:
        return f"{elem_a}(-) {elem_b}(+)"
    return f"{elem_a}(+) {elem_b}(-)"


def _compute_isolated_atom_energy(
    elem: str,
    preset_name: str,
    basis: str,
    atom_cache: Dict[Tuple[str, str, str], float],
) -> float:
    """Compute isolated ground-state atomic energy at the identical basis & correlation level."""
    # Map rung presets that share identical single-atom physics to avoid redundant solves
    if preset_name in ("l0_strict_1c", "lvb_sz", "lvb_dz", "lvb_dzp", "lvb_tzp", "oo_cas_dzp"):
        atom_preset = "lvb_dzp"
    elif preset_name in ("mc_pdft_dzp", "oo_mc_pdft_strict"):
        atom_preset = preset_name
    elif preset_name in ("pt2_dzp", "oo_pt2"):
        atom_preset = preset_name
    else:
        atom_preset = "lvb_dzp"

    cache_key = (elem, basis, atom_preset)
    if cache_key in atom_cache:
        return atom_cache[cache_key]

    spin2s = ATOMIC_GROUND_2S[elem]
    atom_deck = CalculationDeck.from_dict(
        {
            "title": f"Isolated {elem} (2S={spin2s}, {basis})",
            "net_spin": spin2s,
            "control": {
                "method": "masked_vb",
                "core_embedding": "all_electron",
                "integral_backend": "sto_ng",
                "spin_unrestricted": False,
                "default_basis": basis,
                "target_spin": spin2s,
            },
            "geometry": [{"element": elem, "id": f"{elem}1", "xyz": [0.0, 0.0, 0.0], "spin": "up"}],
        }
    )
    applied = apply_preset(atom_deck, atom_preset, basis=basis, extra_overrides={"core_embedding": "all_electron"})
    res = run_localized_vb(applied.deck, quiet=True)
    e_atom, _, _ = _extract_energy_and_conv(res, atom_preset)
    atom_cache[cache_key] = e_atom
    return e_atom


def _optimize_1d_bond_length(
    eval_fn,
    r_init: float,
    *,
    step_scan: float = 0.05,
) -> Tuple[float, float, Any, float]:
    """Optimize 1D diatomic bond length via bracketed 5-point quartic PES fit + evaluation at R_e.

    Uses 5 bracketed points to fit a quartic polynomial E(R), locates its minimum R_e
    and harmonic curvature k = d^2E/dR^2|_Re analytically, then evaluates the exact
    wavefunction/observables directly at R_e (6 total evaluations when bracketed).
    """
    cache: Dict[float, Tuple[float, Any]] = {}

    def _eval(r: float, *, final_point: bool = False) -> Tuple[float, Any]:
        rk = round(float(r), 5)
        if rk not in cache or final_point:
            cache[rk] = eval_fn(rk, final_point)
        return cache[rk]

    center = float(r_init)
    grid: List[float] = []
    vals: List[float] = []
    for _ in range(3):
        grid = [round(center + k * step_scan, 5) for k in (-2, -1, 0, 1, 2)]
        vals = [_eval(r)[0] for r in grid]
        best_i = int(np.argmin(vals))
        if best_i == 0:
            center = grid[0] - step_scan
        elif best_i == len(grid) - 1:
            center = grid[-1] + step_scan
        else:
            break

    r_arr = np.array(grid, dtype=float)
    e_arr = np.array(vals, dtype=float)
    r_ref = float(r_arr[best_i])
    coefs = np.polyfit(r_arr - r_ref, e_arr, deg=min(4, len(grid) - 1))
    d1 = np.polyder(coefs, 1)
    d2 = np.polyder(coefs, 2)
    roots = np.roots(d1)
    real_roots = [float(rt.real) for rt in roots if abs(rt.imag) < 1e-8]
    r_lo, r_hi = float(r_arr[0]), float(r_arr[-1])
    candidates = [r_ref + dr for dr in real_roots if r_lo <= r_ref + dr <= r_hi and float(np.polyval(d2, dr)) > 0.0]
    if candidates:
        r_e = min(candidates, key=lambda r: float(np.polyval(coefs, r - r_ref)))
    else:
        r_e = r_ref
    r_e = round(r_e, 5)
    k_force = max(float(np.polyval(d2, r_e - r_ref)), 0.0)
    e_0, res_0 = _eval(r_e, final_point=True)
    return r_e, k_force, res_0, e_0


def _run_pyscf_references(
    elem_a: str,
    elem_b: str,
    r_init: float,
    ncas: int,
    nelecas: Tuple[int, int],
    spin2s_mol: int,
    basis: str = "DZP",
    n_prim: int = 6,
) -> List[ShowcaseRungRecord]:
    """Compute same-basis (STO-6G) PySCF CASSCF, SC-NEVPT2, and CCSD(T) references."""
    from pyscf import cc, mcscf, mrpt, scf

    mu_red = (ATOMIC_MASSES_AMU[elem_a] * ATOMIC_MASSES_AMU[elem_b]) / (
        ATOMIC_MASSES_AMU[elem_a] + ATOMIC_MASSES_AMU[elem_b]
    )

    def _build_mol(r_bohr: float):
        bfs_a = atom_basis((0.0, 0.0, 0.0), elem_a, basis)
        bfs_b = atom_basis((0.0, 0.0, float(r_bohr)), elem_b, basis)
        z_a = {"C": 6.0, "N": 7.0, "O": 8.0}[elem_a]
        z_b = {"C": 6.0, "N": 7.0, "O": 8.0}[elem_b]
        _, ctx = sto_ng_ao_integrals(
            [(z_a, (0.0, 0.0, 0.0), bfs_a), (z_b, (0.0, 0.0, float(r_bohr)), bfs_b)],
            n_prim=n_prim,
            return_pyscf_context=True,
            build_eri=False,
        )
        mol = ctx.mol.copy()
        mol.spin = int(spin2s_mol)
        mol.verbose = 0
        mol.build(dump_input=False)
        return mol

    def _atom_pyscf_energies(elem: str) -> Dict[str, float]:
        z_el = {"C": 6.0, "N": 7.0, "O": 8.0}[elem]
        s2 = ATOMIC_GROUND_2S[elem]
        bfs = atom_basis((0.0, 0.0, 0.0), elem, basis)
        _, ctx_a = sto_ng_ao_integrals(
            [(z_el, (0.0, 0.0, 0.0), bfs)],
            n_prim=n_prim,
            return_pyscf_context=True,
            build_eri=False,
        )
        mol_a = ctx_a.mol.copy()
        mol_a.spin = int(s2)
        mol_a.verbose = 0
        mol_a.build(dump_input=False)
        # ROHF / CASSCF(n_val_e, 3) on 2p shell (exact high-spin ground state = ROHF for ^4S N, ^3P C/O)
        mf_ro = scf.ROHF(mol_a)
        mf_ro.conv_tol = 1e-10
        mf_ro.verbose = 0
        e_rohf = float(mf_ro.kernel())
        # Active space for isolated atom: 2p shell (3 orbitals)
        n_2p = {"C": 2, "N": 3, "O": 4}[elem]
        na_a = (n_2p + s2) // 2
        nb_a = (n_2p - s2) // 2
        mc_a = mcscf.CASSCF(mf_ro, 3, (na_a, nb_a))
        mc_a.conv_tol = 1e-10
        mc_a.verbose = 0
        e_cas = float(mc_a.kernel()[0])
        e_nevpt = e_cas + float(mrpt.NEVPT(mc_a).kernel())

        mf_u = scf.UHF(mol_a)
        mf_u.conv_tol = 1e-10
        mf_u.verbose = 0
        mf_u.kernel()
        mycc = cc.UCCSD(mf_u)
        mycc.conv_tol = 1e-9
        mycc.verbose = 0
        mycc.kernel()
        et = float(mycc.ccsd_t())
        e_ccsdt = float(mycc.e_tot) + et
        return {"casscf": e_cas, "nevpt2": e_nevpt, "ccsd_t": e_ccsdt, "rohf": e_rohf}

    e_a = _atom_pyscf_energies(elem_a)
    e_b = _atom_pyscf_energies(elem_b)

    records: List[ShowcaseRungRecord] = []

    # 1. PySCF CASSCF + SC-NEVPT2 (evaluated together at each R, then each optimized on its own PES)
    t0 = time.perf_counter()

    def _eval_casscf(r: float, _final: bool = False):
        mol = _build_mol(r)
        mf = scf.RHF(mol) if spin2s_mol == 0 else scf.ROHF(mol)
        mf.conv_tol = 1e-10
        mf.verbose = 0
        mf.kernel()
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = 1e-10
        mc.max_cycle_macro = 100
        mc.verbose = 0
        e_cas = float(mc.kernel()[0])
        dm1 = mc.make_rdm1()
        if isinstance(dm1, tuple):
            dm1_tot = dm1[0] + dm1[1]
        else:
            dm1_tot = dm1
        # Dipole in a.u. (physics convention: sum Z R - Tr(P r))
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            ao_dip = mol.intor_symmetric("int1e_r", comp=3)
        el_dip = np.einsum("xij,ji->x", ao_dip, dm1_tot)
        nuc_dip = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
        dip_au = nuc_dip - el_dip
        return e_cas, {"mc": mc, "mol": mol, "dip_au": dip_au, "converged": bool(mc.converged)}

    r_e_cas, k_cas, info_cas, e_cas_min = _optimize_1d_bond_length(_eval_casscf, r_init)
    omega_cas = float(math.sqrt(k_cas / mu_red) * _FREQ_AU_AMU_TO_CM) if k_cas > 0 else 0.0
    zpe_cas = 0.5 * omega_cas * CM_TO_EV
    e_sep_cas = e_a["casscf"] + e_b["casscf"]
    de_cas = (e_sep_cas - e_cas_min) * HARTREE_TO_EV
    dip_z_cas = float(info_cas["dip_au"][2]) * AU_TO_DEBYE
    t_cas = time.perf_counter() - t0
    records.append(
        ShowcaseRungRecord(
            rung_id="pyscf_casscf_dzp",
            preset="pyscf_reference",
            basis=basis,
            deck_hash="reference",
            is_reference=True,
            method_summary=f"PySCF CASSCF({sum(nelecas)}e,{ncas}o) / {basis} (STO-{n_prim}G, all-electron)",
            convergence=ConvergenceRecord(
                converged=bool(info_cas["converged"]),
                stop_reason="reference_converged" if info_cas["converged"] else "not_converged",
                grad_norm=0.0,
                iterations=0,
            ),
            observables={
                "total_energy_ha": round(e_cas_min, 8),
                "separated_atoms_energy_ha": round(e_sep_cas, 8),
                "r_e_bohr": round(r_e_cas, 5),
                "r_e_angstrom": round(r_e_cas * BOHR_TO_ANGSTROM, 5),
                "omega_e_cm": round(omega_cas, 2),
                "zpe_ev": round(zpe_cas, 4),
                "zpe_treatment": "harmonic_half_omega_e",
                "d_e_ev": round(de_cas, 4),
                "d_0_ev": round(de_cas - zpe_cas, 4),
                "dipole_debye": round(abs(dip_z_cas), 4),
                "dipole_z_debye": round(dip_z_cas, 4),
                "dipole_polarity": _dipole_polarity_label(elem_a, elem_b, dip_z_cas),
                "geometry_optimized": True,
            },
            interpretability={"note": "Delocalized canonical CASSCF reference (no localization constraint)."},
            wall_time_s=round(t_cas, 3),
        )
    )

    # 2. PySCF SC-NEVPT2
    t0 = time.perf_counter()

    def _eval_nevpt2(r: float, _final: bool = False):
        e_cas, info = _eval_casscf(r)
        e_corr = float(mrpt.NEVPT(info["mc"]).kernel())
        return e_cas + e_corr, {"converged": info["converged"]}

    r_e_nev, k_nev, info_nev, e_nev_min = _optimize_1d_bond_length(_eval_nevpt2, r_e_cas)
    omega_nev = float(math.sqrt(k_nev / mu_red) * _FREQ_AU_AMU_TO_CM) if k_nev > 0 else 0.0
    zpe_nev = 0.5 * omega_nev * CM_TO_EV
    e_sep_nev = e_a["nevpt2"] + e_b["nevpt2"]
    de_nev = (e_sep_nev - e_nev_min) * HARTREE_TO_EV
    t_nev = time.perf_counter() - t0
    records.append(
        ShowcaseRungRecord(
            rung_id="pyscf_nevpt2_dzp",
            preset="pyscf_reference",
            basis=basis,
            deck_hash="reference",
            is_reference=True,
            method_summary=f"PySCF SC-NEVPT2 atop CASSCF({sum(nelecas)}e,{ncas}o) / {basis} (STO-{n_prim}G, all-electron)",
            convergence=ConvergenceRecord(
                converged=bool(info_nev["converged"]),
                stop_reason="reference_converged" if info_nev["converged"] else "not_converged",
                grad_norm=0.0,
                iterations=0,
            ),
            observables={
                "total_energy_ha": round(e_nev_min, 8),
                "separated_atoms_energy_ha": round(e_sep_nev, 8),
                "r_e_bohr": round(r_e_nev, 5),
                "r_e_angstrom": round(r_e_nev * BOHR_TO_ANGSTROM, 5),
                "omega_e_cm": round(omega_nev, 2),
                "zpe_ev": round(zpe_nev, 4),
                "zpe_treatment": "harmonic_half_omega_e",
                "d_e_ev": round(de_nev, 4),
                "d_0_ev": round(de_nev - zpe_nev, 4),
                "geometry_optimized": True,
            },
            interpretability={"note": "Delocalized canonical SC-NEVPT2 reference."},
            wall_time_s=round(t_nev, 3),
        )
    )

    # 3. PySCF CCSD(T)
    t0 = time.perf_counter()

    def _eval_ccsdt(r: float, _final: bool = False):
        mol = _build_mol(r)
        if spin2s_mol == 0:
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-10
            mf.verbose = 0
            mf.kernel()
            mycc = cc.CCSD(mf)
        else:
            mf = scf.UHF(mol)
            mf.conv_tol = 1e-10
            mf.verbose = 0
            mf.kernel()
            mycc = cc.UCCSD(mf)
        mycc.conv_tol = 1e-9
        mycc.verbose = 0
        mycc.kernel()
        et = float(mycc.ccsd_t())
        return float(mycc.e_tot) + et, {"converged": bool(mycc.converged)}

    r_e_cc, k_cc, info_cc, e_cc_min = _optimize_1d_bond_length(_eval_ccsdt, r_e_nev)
    omega_cc = float(math.sqrt(k_cc / mu_red) * _FREQ_AU_AMU_TO_CM) if k_cc > 0 else 0.0
    zpe_cc = 0.5 * omega_cc * CM_TO_EV
    e_sep_cc = e_a["ccsd_t"] + e_b["ccsd_t"]
    de_cc = (e_sep_cc - e_cc_min) * HARTREE_TO_EV
    t_cc = time.perf_counter() - t0
    ref_label = "RHF-CCSD(T)" if spin2s_mol == 0 else "UHF-CCSD(T)"
    records.append(
        ShowcaseRungRecord(
            rung_id="pyscf_ccsd_t_dzp",
            preset="pyscf_reference",
            basis=basis,
            deck_hash="reference",
            is_reference=True,
            method_summary=f"PySCF {ref_label} / {basis} (STO-{n_prim}G, all-electron)",
            convergence=ConvergenceRecord(
                converged=bool(info_cc["converged"]),
                stop_reason="reference_converged" if info_cc["converged"] else "not_converged",
                grad_norm=0.0,
                iterations=0,
            ),
            observables={
                "total_energy_ha": round(e_cc_min, 8),
                "separated_atoms_energy_ha": round(e_sep_cc, 8),
                "r_e_bohr": round(r_e_cc, 5),
                "r_e_angstrom": round(r_e_cc * BOHR_TO_ANGSTROM, 5),
                "omega_e_cm": round(omega_cc, 2),
                "zpe_ev": round(zpe_cc, 4),
                "zpe_treatment": "harmonic_half_omega_e",
                "d_e_ev": round(de_cc, 4),
                "d_0_ev": round(de_cc - zpe_cc, 4),
                "geometry_optimized": True,
            },
            interpretability={"note": f"Single-reference {ref_label} oracle in identical STO-{n_prim}G {basis} basis."},
            wall_time_s=round(t_cc, 3),
        )
    )

    return records


def generate_diatomic_showcase(
    *,
    system: str,
    title: str,
    canonical_deck_rel: str,
    generator_rel: str,
    output_rel: str,
    elem_a: str,
    elem_b: str,
    r_expt_bohr: float,
    ncas: int,
    nelecas: Tuple[int, int],
    spin2s: int,
    presets: Tuple[str, ...] = DIATOMIC_LADDER_PRESETS,
    include_pyscf: bool = True,
    asymptote_before_stage3c: Optional[Dict[str, Any]] = None,
) -> ShowcaseDataset:
    """Run the full diatomic methodological ladder and write unified-schema JSON."""
    t_total_0 = time.perf_counter()
    canonical_path = REPO_ROOT / canonical_deck_rel
    base_deck = CalculationDeck.from_yaml(canonical_path)
    base_deck_hash = compute_canonical_deck_hash(base_deck)
    atom_ids = [a.id or f"{a.element}{i+1}" for i, a in enumerate(base_deck.geometry)]

    mu_red = (ATOMIC_MASSES_AMU[elem_a] * ATOMIC_MASSES_AMU[elem_b]) / (
        ATOMIC_MASSES_AMU[elem_a] + ATOMIC_MASSES_AMU[elem_b]
    )

    benchmarks = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    expt_sys = benchmarks["systems"][system]

    atom_cache: Dict[Tuple[str, str, str], float] = {}
    rungs: List[ShowcaseRungRecord] = []
    e_by_rung: Dict[str, float] = {}

    r_guess = float(r_expt_bohr)
    for preset_name in presets:
        t0 = time.perf_counter()
        applied_init = apply_preset(
            base_deck,
            preset_name,
            extra_overrides={"core_embedding": "all_electron"},
        )
        basis_name = applied_init.deck.control.default_basis or "DZP"

        warm_state: Dict[str, Any] = {"orbs": None}

        def _eval_rung(
            r_val: float,
            final_point: bool = False,
            _pname: str = preset_name,
            _base: CalculationDeck = applied_init.deck,
            _warm: Dict[str, Any] = warm_state,
        ):
            d_r = _set_diatomic_bond_length(_base, r_val)
            if not final_point:
                d_r.control.convergence = max(float(d_r.control.convergence), 1.0e-6)
            res = run_localized_vb(d_r, quiet=True, warm_orbitals=_warm["orbs"])
            if res.get("localized_orbitals") is not None:
                _warm["orbs"] = res["localized_orbitals"]
            e_val, _, _ = _extract_energy_and_conv(res, _pname)
            return e_val, res

        r_e, k_force, res_re, e_re = _optimize_1d_bond_length(_eval_rung, r_guess)
        # Carry forward reasonable R_e guess for next rung in same/higher basis
        if 1.5 <= r_e <= 3.5:
            r_guess = r_e

        e_final, conv_rec, drift_metrics = _extract_energy_and_conv(res_re, preset_name)
        e_by_rung[preset_name] = e_final

        e_atom_a = _compute_isolated_atom_energy(elem_a, preset_name, basis_name, atom_cache)
        e_atom_b = _compute_isolated_atom_energy(elem_b, preset_name, basis_name, atom_cache)
        e_sep = e_atom_a + e_atom_b

        rung_notes: List[str] = []
        geom_opt_flag = True
        if preset_name == "oo_mc_pdft_strict" and not conv_rec.converged:
            # Guard-truncated OO-MC-PDFT is non-stationary on the electronic surface, so finite-difference
            # curvature across guard-stopped R points is non-smooth. Evaluate honestly at the converged
            # mc_pdft_dzp geometry and omit spurious harmonic omega_e.
            parent_re = next(
                (r.observables["r_e_bohr"] for r in rungs if r.rung_id == "mc_pdft_dzp"),
                r_expt_bohr,
            )
            e_re, res_re = _eval_rung(parent_re, final_point=True)
            r_e = float(parent_re)
            e_final, conv_rec, drift_metrics = _extract_energy_and_conv(res_re, preset_name)
            e_by_rung[preset_name] = e_final
            omega_e = None
            zpe_ev = None
            d_e_ev = (e_sep - e_final) * HARTREE_TO_EV
            d_0_ev = None
            zpe_treatment = "not_applicable_guard_stopped"
            geom_opt_flag = False
            rung_notes.append(
                f"Guard-stopped ({conv_rec.stop_reason}, ||g||_2={conv_rec.grad_norm:.4f}): "
                f"evaluated at converged mc_pdft_dzp R_e={r_e:.5f} Bohr; harmonic omega_e omitted because "
                f"guard-truncated electronic energy is non-stationary."
            )
        else:
            omega_e = round(float(math.sqrt(k_force / mu_red) * _FREQ_AU_AMU_TO_CM), 2) if k_force > 0 else 0.0
            zpe_ev = round(0.5 * omega_e * CM_TO_EV, 4)
            d_e_ev = (e_sep - e_final) * HARTREE_TO_EV
            d_0_ev = round(d_e_ev - zpe_ev, 4)
            zpe_treatment = "harmonic_half_omega_e"

        dip_vec_au = res_re.get("dipole_vector_au") or [0.0, 0.0, 0.0]
        dip_z_debye = 0.0 if elem_a == elem_b else float(dip_vec_au[2]) * AU_TO_DEBYE
        dip_mag = 0.0 if elem_a == elem_b else abs(dip_z_debye)

        bo, lowdin_spins = _compute_mayer_bo_and_lowdin_spins(res_re, atom_ids)
        oac = res_re.get("own_atom_character") or {}
        oac_vals = [float(v) for vals in oac.values() for v in vals]
        mean_oac = round(float(np.mean(oac_vals)), 6) if oac_vals else None
        noons = [round(float(x), 6) for x in (res_re.get("active_natural_occupations") or [])]

        d_at_re = _set_diatomic_bond_length(applied_init.deck, r_e)
        rung_hash = compute_canonical_deck_hash(d_at_re)
        wall_s = time.perf_counter() - t0

        interp: Dict[str, Any] = {
            "noons": noons,
            "mean_own_atom_character": mean_oac,
            "own_atom_character": {k: [round(float(x), 6) for x in v] for k, v in oac.items()},
            "mayer_bond_order": bo,
            "net_charges": {k: round(float(v), 6) for k, v in (res_re.get("net_charges") or {}).items()},
        }
        if lowdin_spins:
            interp["lowdin_spins"] = lowdin_spins
        interp.update(drift_metrics)

        rungs.append(
            ShowcaseRungRecord(
                rung_id=preset_name,
                preset=preset_name,
                basis=basis_name,
                deck_hash=rung_hash,
                is_reference=False,
                method_summary=f"{applied_init.preset.label} (all-electron, STO-6G, CAS({sum(nelecas)}e,{ncas}o))",
                convergence=conv_rec,
                observables={
                    "total_energy_ha": round(e_final, 8),
                    "reference_vb_energy_ha": round(float(res_re["total_energy"]), 8),
                    "separated_atoms_energy_ha": round(e_sep, 8),
                    "r_e_bohr": round(r_e, 5),
                    "r_e_angstrom": round(r_e * BOHR_TO_ANGSTROM, 5),
                    "omega_e_cm": omega_e,
                    "zpe_ev": zpe_ev,
                    "zpe_treatment": zpe_treatment,
                    "d_e_ev": round(d_e_ev, 4),
                    "d_0_ev": d_0_ev,
                    "dipole_debye": round(dip_mag, 4),
                    "dipole_z_debye": round(dip_z_debye, 4),
                    "dipole_polarity": _dipole_polarity_label(elem_a, elem_b, dip_z_debye),
                    "virial_ratio": round(float(res_re.get("virial_ratio", 0.0)), 6),
                    "geometry_optimized": geom_opt_flag,
                },
                interpretability=interp,
                wall_time_s=round(wall_s, 3),
                notes=rung_notes,
            )
        )
        w_str = f"{omega_e:7.1f}" if omega_e is not None else "    N/A"
        print(
            f"[{system}] {preset_name:18s} ({basis_name:7s}): "
            f"R_e={r_e:.4f} Bohr, w_e={w_str} cm^-1, D_e={d_e_ev:6.3f} eV, "
            f"mu_z={dip_z_debye:+.4f} D ({_dipole_polarity_label(elem_a, elem_b, dip_z_debye)}), "
            f"conv={conv_rec.converged} ({conv_rec.stop_reason}), {wall_s:.1f}s",
            flush=True,
        )

    # Price localization (lvb_dzp vs oo_cas_dzp)
    if "lvb_dzp" in e_by_rung and "oo_cas_dzp" in e_by_rung:
        loc_price_mha = round((e_by_rung["lvb_dzp"] - e_by_rung["oo_cas_dzp"]) * 1000.0, 4)
        for r in rungs:
            if r.rung_id == "lvb_dzp":
                r.interpretability["localization_price_vs_oo_cas_mha"] = loc_price_mha
            elif r.rung_id == "oo_cas_dzp":
                r.interpretability["localization_price_vs_oo_cas_mha"] = 0.0

    if include_pyscf:
        pyscf_rungs = _run_pyscf_references(
            elem_a, elem_b, r_expt_bohr, ncas, nelecas, spin2s, basis="DZP", n_prim=6
        )
        for pr in pyscf_rungs:
            print(
                f"[{system}] {pr.rung_id:18s} ({pr.basis:7s}): "
                f"R_e={pr.observables['r_e_bohr']:.4f} Bohr, w_e={pr.observables['omega_e_cm']:7.1f} cm^-1, "
                f"D_e={pr.observables['d_e_ev']:6.3f} eV, {pr.wall_time_s:.1f}s",
                flush=True,
            )
        rungs.extend(pyscf_rungs)

    provenance: Dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "blas_threads": 1,
        "total_wall_time_s": round(time.perf_counter() - t_total_0, 3),
        "tolerances": dict(DEFAULT_SHOWCASE_TOLERANCES),
        "asymptote_treatment": (
            f"Separated ground-state atoms {elem_a}(2S={ATOMIC_GROUND_2S[elem_a]}) + "
            f"{elem_b}(2S={ATOMIC_GROUND_2S[elem_b]}) evaluated at the identical basis "
            f"and correlation method for every rung (fixes R=5.0 Bohr excited-state asymptote bias)."
        ),
        "notes": [
            "1-hop mask expansion (oo_mc_pdft_1hop) is omitted from diatomic ladders because no third atom exists (1-hop is identical to bond_local on diatomics).",
            "OO-MC-PDFT and OO-PT2 are mutually exclusive alternatives (Contract C1) and are never summed.",
            "All rungs use all-electron STO-6G integrals for apples-to-apples comparison across the ladder and against same-basis PySCF CASSCF/NEVPT2/CCSD(T) references.",
        ],
    }
    if asymptote_before_stage3c:
        after_oopt2 = next((r.observables["d_e_ev"] for r in rungs if r.rung_id == "oo_pt2"), None)
        provenance["asymptote_fix_comparison"] = {
            **asymptote_before_stage3c,
            "after_separated_atoms_dzp_oo_pt2_de_ev": after_oopt2,
        }

    ds = ShowcaseDataset(
        system=system,
        title=title,
        canonical_deck=canonical_deck_rel,
        deck_hash=base_deck_hash,
        code_version=_git_short_sha(),
        generator=generator_rel,
        provenance=provenance,
        experimental_reference={
            "source_file": "data/validation_baselines/experimental_benchmarks.json",
            "system_key": system,
            "values": {k: v for k, v in expt_sys.items() if k != "observables"},
            "observables": expt_sys.get("observables", {}),
        },
        rungs=rungs,
    )
    assert_valid_showcase_dataset(ds.to_dict())
    ds.write_json(REPO_ROOT / output_rel)
    print(f"[{system}] Wrote validated dataset to {output_rel} ({provenance['total_wall_time_s']:.1f}s total).")
    return ds
