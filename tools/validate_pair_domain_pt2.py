"""Stage 3b validation harness: local pair-domain PT2 (Dyall H0) across §7 matrix.

Generates ``data/diagnostics/pair_domain_pt2_validation.json`` without modifying
the frozen ``correlation_remainder.json``, ``bovb_breathing_leg.json``, or
``mc_pdft_validation.json`` datasets. Pins ``THREADS=1`` for determinism and uses
the zero-PySCF production path in ``phatpsy/pair_domain_pt2.py`` for all PT2
evaluations (PySCF ``mrpt.NEVPT`` is used strictly as the test-only oracle in
Section 1).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.correlation_remainder import (
    BLOCK_A_BASES,
    BLOCK_A_SPECS,
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_C_BASES,
    BLOCK_C_ORDER,
    BLOCK_C_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_ORDER,
    BLOCK_D_SPECS,
    BLOCK_E_BASES,
    BLOCK_E_ORDER,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    _atomic_num,
    _build_block_c_atoms,
    _build_block_e_system,
    _build_fragment_vb_block,
    _lift_fragment_orbs,
    _orthonormalize_spaces,
    _recover_vb_convergence,
    _solve_subspace_lowest,
    build_sto6g_integrals,
    pin_single_thread_env,
    solve_active_rdm12,
)
from phatpsy.localized_vb import MaskedVB, orthonormal_mo_guess, pyscf_mean_field
from phatpsy.pair_domain_pt2 import (
    compute_pt2_masked_orbital_gradient,
    evaluate_pair_domain_pt2,
)
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import _build_general_vb_setup
from tools.validate_mc_pdft import (
    _solve_block_a_states,
    _solve_block_b_states,
    _solve_block_d_embedded,
    _solve_block_e_states,
)

DEFAULT_OUTPUT = REPO_ROOT / "data/diagnostics/pair_domain_pt2_validation.json"
LOCKED_REMAINDER = REPO_ROOT / "data/diagnostics/correlation_remainder.json"


def _infer_groups_from_masks(
    ints,
    atoms: Sequence[Any],
    roles: Sequence[str],
    masks: Sequence[np.ndarray],
) -> Tuple[List[int], List[int], List[str], List[set]]:
    """Map MaskedVB orbital masks to chemical group labels, matching Nesbet conventions."""
    grp_labels: List[str] = []
    grp_atoms: List[set] = []
    pair_of_act: List[int] = []
    pair_of_inact: List[int] = []
    mask_to_grp: Dict[Tuple[int, ...], int] = {}

    for m_arr, role in zip(masks, roles):
        at_set = tuple(sorted({int(ints.atom_of[int(ao)]) for ao in m_arr}))
        if role == "active":
            if at_set not in mask_to_grp:
                g_id = len(grp_labels)
                mask_to_grp[at_set] = g_id
                lbl = "_".join(
                    str(getattr(atoms[a_i], "id", None) or f"{atoms[a_i].element}{a_i+1}")
                    for a_i in at_set
                )
                grp_labels.append(lbl)
                grp_atoms.append(set(at_set))
            pair_of_act.append(mask_to_grp[at_set])

    if not grp_labels:
        grp_labels = ["active"]
        grp_atoms = [set(range(len(atoms)))]

    for m_arr, role in zip(masks, roles):
        if role != "active":
            at_s = {int(ints.atom_of[int(ao)]) for ao in m_arr}
            best_g = 0
            best_ov = -1
            for g_i, g_at in enumerate(grp_atoms):
                ov = len(at_s & g_at)
                if ov > best_ov:
                    best_ov = ov
                    best_g = g_i
            pair_of_inact.append(best_g)

    return pair_of_inact, pair_of_act, grp_labels, grp_atoms


def _eval_vb_and_cas_pt2(
    ints,
    coords: np.ndarray,
    vb_state: Dict[str, Any],
    cas_state: Dict[str, Any],
    nelec_act: Tuple[int, int],
    *,
    pair_of_inact: Optional[Sequence[int]] = None,
    pair_of_act: Optional[Sequence[int]] = None,
    pair_labels: Optional[Sequence[str]] = None,
    group_atoms: Optional[Sequence[set]] = None,
    domain_tier: str = "tier_1",
    domain_mode: str = "fixed_path",
    integral_mode: str = "exact",
    embedded_slab: bool = False,
) -> Dict[str, Any]:
    r_vb = evaluate_pair_domain_pt2(
        ints.S, ints.h, ints.eri, float(ints.vnn),
        vb_state["Ci"], vb_state["Ca"], nelec_act,
        atom_of=ints.atom_of, coords=coords,
        pair_of_inact=pair_of_inact, pair_of_act=pair_of_act,
        pair_labels=pair_labels, group_atoms=group_atoms,
        domain_tier=domain_tier, domain_mode=domain_mode,
        integral_mode=integral_mode, embedded_slab=embedded_slab,
    )
    r_cas = evaluate_pair_domain_pt2(
        ints.S, ints.h, ints.eri, float(ints.vnn),
        cas_state["Ci"], cas_state["Ca"], nelec_act,
        atom_of=ints.atom_of, coords=coords,
        domain_tier="tier_full", domain_mode="fixed_path",
        integral_mode=integral_mode, embedded_slab=embedded_slab,
    )
    d_loc_ha = float(r_cas.e_tot_ha - r_vb.e_tot_ha)
    return {
        "vb": r_vb.to_dict(),
        "casscf": r_cas.to_dict(),
        "delta_e_pt2_loc_ha": d_loc_ha,
        "delta_e_pt2_loc_mha": float(abs(d_loc_ha) * HARTREE_TO_MHA),
        "delta_e_pt2_loc_signed_mha": float(d_loc_ha * HARTREE_TO_MHA),
    }


def run_oracle_parity() -> List[Dict[str, Any]]:
    """§7 Item 1: Exact SC-NEVPT2 oracle parity at tier_full vs PySCF mrpt.NEVPT."""
    from pyscf import gto, scf, mcscf, mrpt

    specs = [
        ("H2", "H 0 0 0; H 0 0 0.74", "6-31g", 2, (1, 1)),
        ("LiH", "Li 0 0 0; H 0 0 1.60", "6-31g", 2, (1, 1)),
        ("HF", "H 0 0 0; F 0 0 0.917", "6-31g", 2, (1, 1)),
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "6-31g", 4, (2, 2)),
        ("N2", "N 0 0 0; N 0 0 1.10", "6-31g", 6, (3, 3)),
        ("CO", "C 0 0 0; O 0 0 1.128", "6-31g", 6, (3, 3)),
    ]
    rows: List[Dict[str, Any]] = []
    for name, atom_str, basis, ncas, nelecas in specs:
        mol = gto.M(atom=atom_str, basis=basis, verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = 1.0e-12
        mc.conv_tol_grad = 1.0e-9
        mc.fcisolver.conv_tol = 1.0e-12
        mc.kernel()
        e_pyscf = float(mrpt.NEVPT(mc).kernel())

        S = mol.intor("int1e_ovlp")
        h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        eri = mol.intor("int2e")
        ncore = mc.ncore
        Ci = mc.mo_coeff[:, :ncore]
        Ca = mc.mo_coeff[:, ncore : ncore + ncas]
        atom_of = np.array([mol.ao_labels(fmt=False)[i][0] for i in range(mol.nao)], dtype=int)
        coords = mol.atom_coords()

        res = evaluate_pair_domain_pt2(
            S, h, eri, float(mol.energy_nuc()),
            Ci, Ca, nelecas,
            atom_of=atom_of, coords=coords,
            civec=mc.ci,
            domain_tier="tier_full",
            domain_mode="fixed_path",
            integral_mode="exact",
        )
        diff = abs(res.e_pt2_corr_ha - e_pyscf)
        rows.append({
            "system": name,
            "basis": basis,
            "ncas": ncas,
            "nelecas": list(nelecas),
            "e_nevpt2_pyscf_ha": e_pyscf,
            "e_pt2_ours_ha": float(res.e_pt2_corr_ha),
            "abs_diff_ha": float(diff),
            "hylleraas_residual_max": float(res.hylleraas_residual_max),
            "pass_1e8": bool(diff <= 1.0e-8),
            "wall_time_s": float(res.wall_time_s),
        })
        print(f"  [oracle] {name:4s}: diff={diff:.3e} Ha  hylleraas_res={res.hylleraas_residual_max:.2e}")
    return rows


def run_block_a() -> List[Dict[str, Any]]:
    """§7 Item 2: All 56 Block (a) entries."""
    rows: List[Dict[str, Any]] = []
    for sys_name, spec in BLOCK_A_SPECS.items():
        for basis in BLOCK_A_BASES:
            for r_idx, r_bohr in enumerate(spec["r_grid"]):
                r_label = "eq" if r_idx == 0 else f"R={r_bohr:.2f}"
                ints, atom_z, atom_xyz, vb_s, cas_s, e_vb, e_cas = _solve_block_a_states(sys_name, basis, r_bohr)
                nelec_act = (
                    int(round(float(np.trace(vb_s["dm1a_act"])))),
                    int(round(float(np.trace(vb_s["dm1b_act"])))),
                )
                coords = np.asarray(atom_xyz, dtype=float)
                res_t1 = _eval_vb_and_cas_pt2(
                    ints, coords, vb_s, cas_s, nelec_act, domain_tier="tier_1", domain_mode="fixed_path"
                )
                rows.append({
                    "system": sys_name,
                    "basis": basis,
                    "r_label": r_label,
                    "r_bohr": float(r_bohr),
                    "e_vb_ha": float(e_vb),
                    "e_casscf_ha": float(e_cas),
                    "tier_1": res_t1,
                })
                print(
                    f"  [a] {sys_name:3s} {basis:3s} {r_label:5s}: "
                    f"dE_loc={res_t1['delta_e_pt2_loc_mha']:.4f} mHa  "
                    f"PT2_vb={res_t1['vb']['e_pt2_corr_mha']:+.2f} mHa"
                )
    return rows


def run_block_b(locked_cr: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """§7 Items 3 & 6: Block (b) 10 entries + tier expansion + exact vs 2c + smooth-PES 5-point scan."""
    # Lookup locked Nesbet pair attribution for Block (b)
    locked_b = {
        (e["path_point"], e["basis"]): e["pair_attribution"]
        for e in locked_cr["entries"] if e.get("block") == "b"
    }

    rows: List[Dict[str, Any]] = []
    for basis in ("DZ", "DZP"):
        for pt in BLOCK_B_ORDER:
            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            atoms = list(deck.geometry)
            ints, atom_z, atom_xyz, vb_s, cas_s, e_vb, e_cas = _solve_block_b_states(pt, basis)
            coords = np.asarray(atom_xyz, dtype=float)
            roles, m_vb, nelec_act, _ = _build_general_vb_setup(
                atoms, ints, "bond_local", "all_electron", 0, 0,
                vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
            )
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)

            tier_data: Dict[str, Any] = {}
            tiers_to_run = ("tier_0", "tier_1", "tier_2", "tier_full") if pt in ("EO", "TS1") else ("tier_1", "tier_full")
            for tier in tiers_to_run:
                tier_data[tier] = _eval_vb_and_cas_pt2(
                    ints, coords, vb_s, cas_s, tuple(nelec_act),
                    pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                    domain_tier=tier, domain_mode="fixed_path",
                )

            # 1c/2c vs exact diagnostic on EO & TS1
            two_center_diag = None
            if pt in ("EO", "TS1"):
                r_2c = evaluate_pair_domain_pt2(
                    ints.S, ints.h, ints.eri, float(ints.vnn),
                    vb_s["Ci"], vb_s["Ca"], tuple(nelec_act),
                    atom_of=ints.atom_of, coords=coords,
                    pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                    domain_tier="tier_1", domain_mode="fixed_path", integral_mode="two_center_only",
                )
                two_center_diag = {
                    "e_pt2_exact_mha": float(tier_data["tier_1"]["vb"]["e_pt2_corr_mha"]),
                    "e_pt2_two_center_only_mha": float(r_2c.e_pt2_corr_ha * HARTREE_TO_MHA),
                    "diff_3c4c_mha": float(tier_data["tier_1"]["vb"]["e_pt2_corr_mha"] - r_2c.e_pt2_corr_ha * HARTREE_TO_MHA),
                }

            rows.append({
                "path_point": pt,
                "basis": basis,
                "e_vb_ha": float(e_vb),
                "e_casscf_ha": float(e_cas),
                "tiers": tier_data,
                "two_center_diagnostic": two_center_diag,
            })
            print(
                f"  [b] {pt:5s} {basis:3s}: tier_1 dE_loc={tier_data['tier_1']['delta_e_pt2_loc_mha']:.4f} mHa  "
                f"PT2_vb={tier_data['tier_1']['vb']['e_pt2_corr_mha']:+.2f} mHa  "
                f"singles={tier_data['tier_1']['vb']['e_singles_ha']*1e3:+.2f} mHa"
            )

    # Smooth-PES 5-point linear Cartesian interpolation across EO -> TS1 (DZ)
    deck_eo = CalculationDeck.from_yaml(REPO_ROOT / BLOCK_B_SPECS["EO"]["deck_path"])
    deck_ts1 = CalculationDeck.from_yaml(REPO_ROOT / BLOCK_B_SPECS["TS1"]["deck_path"])
    deck_eo.ensure_atom_ids()
    deck_ts1.ensure_atom_ids()
    xyz_eo = np.array([a.xyz for a in deck_eo.geometry], dtype=float)
    xyz_ts1 = np.array([a.xyz for a in deck_ts1.geometry], dtype=float)

    scan_pts: List[Dict[str, Any]] = []
    for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
        deck_l = CalculationDeck.from_yaml(deck_eo.to_yaml())
        for idx_a, a in enumerate(deck_l.geometry):
            a.xyz = ((1.0 - lam) * xyz_eo[idx_a] + lam * xyz_ts1[idx_a]).tolist()
        atoms_l = list(deck_l.geometry)
        ints_l = build_sto6g_integrals(atoms_l, "DZ")
        roles_l, m_vb_l, nelec_l, x0_l = _build_general_vb_setup(
            atoms_l, ints_l, "bond_local", "all_electron", 0, 0,
            vb_orbital_specs=deck_l.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        m_l = MaskedVB(ints_l, roles_l, m_vb_l, nelec_l)
        res_l = m_l.optimize(m_l.pack(x0_l), maxiter=400, gtol=1.0e-6)
        Xi_l, Xa_l = m_l.spaces(m_l.orbitals(res_l.x))
        Ci_l, Ca_l = _orthonormalize_spaces(Xi_l, Xa_l, ints_l.S)
        coords_l = np.array([a.xyz for a in atoms_l], dtype=float)
        p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints_l, atoms_l, roles_l, m_vb_l)

        r_fp = evaluate_pair_domain_pt2(
            ints_l.S, ints_l.h, ints_l.eri, float(ints_l.vnn),
            Ci_l, Ca_l, tuple(nelec_l), atom_of=ints_l.atom_of, coords=coords_l,
            pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
            domain_tier="tier_1", domain_mode="fixed_path",
        )
        r_tp = evaluate_pair_domain_pt2(
            ints_l.S, ints_l.h, ints_l.eri, float(ints_l.vnn),
            Ci_l, Ca_l, tuple(nelec_l), atom_of=ints_l.atom_of, coords=coords_l,
            pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
            domain_tier="tier_1", domain_mode="tapered",
        )
        scan_pts.append({
            "lambda": float(lam),
            "e_vb_ha": float(res_l.fun),
            "fixed_path_e_tot_ha": float(r_fp.e_tot_ha),
            "fixed_path_e_pt2_mha": float(r_fp.e_pt2_corr_ha * HARTREE_TO_MHA),
            "tapered_e_tot_ha": float(r_tp.e_tot_ha),
            "tapered_e_pt2_mha": float(r_tp.e_pt2_corr_ha * HARTREE_TO_MHA),
        })

    e_fp = np.array([p["fixed_path_e_pt2_mha"] for p in scan_pts])
    e_tp = np.array([p["tapered_e_pt2_mha"] for p in scan_pts])
    smooth_pes = {
        "path": "EO -> TS1 (DZ, 5-point linear interpolation)",
        "points": scan_pts,
        "fixed_path_max_d2_mha": float(np.max(np.abs(np.diff(e_fp, n=2)))),
        "tapered_max_d2_mha": float(np.max(np.abs(np.diff(e_tp, n=2)))),
    }
    print(f"  [smooth-PES] fixed_path max|d2|={smooth_pes['fixed_path_max_d2_mha']:.4f} mHa, tapered max|d2|={smooth_pes['tapered_max_d2_mha']:.4f} mHa")
    return rows, smooth_pes


def run_block_c() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """§7 Item 4: Block (c) weak pairs (short_range + long_range size consistency & dispersion)."""
    from pyscf import mcscf
    from phatpsy.vb_driver import atom_basis

    frag_refs: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    for pair_name in BLOCK_C_ORDER:
        spec = BLOCK_C_SPECS[pair_name]
        f1, f2 = spec["frag_a"], spec["frag_b"]
        for basis in BLOCK_C_BASES:
            for f_name in (f1, f2):
                fk = f"{f_name}_{basis}"
                if fk in frag_refs:
                    continue
                atoms_tmp, idx_a_t, idx_b_t = _build_block_c_atoms(pair_name, 12.0)
                f_atoms = [atoms_tmp[i] for i in (idx_a_t if f_name == f1 else idx_b_t)]
                f_xyz = np.array([[float(c) for c in a.xyz] for a in f_atoms], dtype=float)
                ints_f = build_sto6g_integrals(f_atoms, basis)
                ao_map_f = np.arange(int(ints_f.nao), dtype=int)
                m_if, x_if, m_af, x_af, nelec_f = _build_fragment_vb_block(f_atoms, basis, int(ints_f.nao), ao_map_f)
                roles_f = ["inactive"] * len(m_if) + ["active"] * len(m_af)
                m_f = list(m_if) + list(m_af)
                x0_f = list(x_if) + list(x_af)
                vm_f = MaskedVB(ints_f, roles_f, m_f, nelec_f)
                vr_f = vm_f.optimize(vm_f.pack(x0_f), maxiter=600, gtol=1.0e-6)
                Xi_f, Xa_f = vm_f.spaces(vm_f.orbitals(vr_f.x))
                Ci_f, Ca_f = _orthonormalize_spaces(Xi_f, Xa_f, ints_f.S)
                r_f = evaluate_pair_domain_pt2(
                    ints_f.S, ints_f.h, ints_f.eri, float(ints_f.vnn),
                    Ci_f, Ca_f, tuple(nelec_f), atom_of=ints_f.atom_of, coords=f_xyz,
                    domain_tier="tier_full", domain_mode="fixed_path",
                )
                frag_refs[fk] = {
                    "e_vb_ha": float(vr_f.fun),
                    "e_tot_pt2_ha": float(r_f.e_tot_ha),
                    "e_pt2_mha": float(r_f.e_pt2_corr_ha * HARTREE_TO_MHA),
                }

            ref_sum_pt2 = frag_refs[f"{f1}_{basis}"]["e_tot_pt2_ha"] + frag_refs[f"{f2}_{basis}"]["e_tot_pt2_ha"]
            for regime, r_bohr in (("short_range", float(spec["r_grid"][0])), ("long_range", float(spec["r_grid"][-1]))):
                atoms_ab, idx_a, idx_b = _build_block_c_atoms(pair_name, r_bohr)
                fa = [atoms_ab[i] for i in idx_a]
                fb = [atoms_ab[i] for i in idx_b]
                coords_c = np.array([[float(v) for v in a.xyz] for a in atoms_ab], dtype=float)
                ints_ab = build_sto6g_integrals(atoms_ab, basis)
                na_ao = sum(len(atom_basis(tuple(float(v) for v in a.xyz), a.element, basis)) for a in fa)
                nao_full = int(ints_ab.nao)
                map_a = np.arange(0, na_ao, dtype=int)
                map_b = np.arange(na_ao, nao_full, dtype=int)
                m_ia, x_ia, m_aa, x_aa, nea = _build_fragment_vb_block(fa, basis, nao_full, map_a)
                m_ib, x_ib, m_ab_a, x_ab_a, neb = _build_fragment_vb_block(fb, basis, nao_full, map_b)
                roles_ab = ["inactive"] * (len(m_ia) + len(m_ib)) + ["active"] * (len(m_aa) + len(m_ab_a))
                m_ab = list(m_ia) + list(m_ib) + list(m_aa) + list(m_ab_a)
                x0_ab = list(x_ia) + list(x_ib) + list(x_aa) + list(x_ab_a)
                nelec_ab = (nea[0] + neb[0], nea[1] + neb[1])
                n_iab = len(m_ia) + len(m_ib)
                n_aab = len(m_aa) + len(m_ab_a)
                with contextlib.redirect_stdout(io.StringIO()):
                    mf_ab = pyscf_mean_field(ints_ab, (n_iab + nelec_ab[0], n_iab + nelec_ab[1]), "RHF")
                vm_ab = MaskedVB(ints_ab, roles_ab, m_ab, nelec_ab)
                vr_ab = vm_ab.optimize(vm_ab.pack(x0_ab), maxiter=600, gtol=1.0e-6)
                if not vr_ab.success:
                    vr_ab = _recover_vb_convergence(
                        vm_ab, vr_ab, ints=ints_ab, roles=roles_ab, m_bl_lp=m_ab,
                        nelec_act=nelec_ab, x0_seed=x0_ab, mf=mf_ab, maxiter=600, gtol=1.0e-6,
                    )
                vo_ab = vm_ab.orbitals(vr_ab.x)
                Xi_v, Xa_v = vm_ab.spaces(vo_ab)
                Ci_v, Ca_v = _orthonormalize_spaces(Xi_v, Xa_v, ints_ab.S)

                if n_aab > 0:
                    with contextlib.redirect_stdout(io.StringIO()):
                        mc = mcscf.CASSCF(mf_ab, n_aab, nelec_ab)
                        mc.verbose = 0; mc.conv_tol = 1.0e-10
                        mc.kernel(mo_coeff=orthonormal_mo_guess(Ci_v, Ca_v, ints_ab.S))
                    Ci_c = np.asarray(mc.mo_coeff[:, :n_iab], dtype=float)
                    Ca_c = np.asarray(mc.mo_coeff[:, n_iab : n_iab + n_aab], dtype=float)
                else:
                    Ci_c = np.asarray(mf_ab.mo_coeff[:, :n_iab], dtype=float)
                    Ca_c = np.zeros((nao_full, 0), dtype=float)

                p_in = [0] * len(m_ia) + [1] * len(m_ib)
                p_ac = [0] * len(m_aa) + [1] * len(m_ab_a)
                g_at = [set(idx_a), set(idx_b)]
                p_lbls = [f"{f1}_A", f"{f2}_B"]

                r_vb = evaluate_pair_domain_pt2(
                    ints_ab.S, ints_ab.h, ints_ab.eri, float(ints_ab.vnn),
                    Ci_v, Ca_v, tuple(nelec_ab), atom_of=ints_ab.atom_of, coords=coords_c,
                    pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                    domain_tier="tier_full", domain_mode="tapered",
                )
                r_cas = evaluate_pair_domain_pt2(
                    ints_ab.S, ints_ab.h, ints_ab.eri, float(ints_ab.vnn),
                    Ci_c, Ca_c, tuple(nelec_ab), atom_of=ints_ab.atom_of, coords=coords_c,
                    domain_tier="tier_full", domain_mode="fixed_path",
                )
                e_int_vb_mha = float((r_vb.e_tot_ha - ref_sum_pt2) * HARTREE_TO_MHA)
                d_loc_mha = float(abs(r_cas.e_tot_ha - r_vb.e_tot_ha) * HARTREE_TO_MHA)
                inter_key = f"{p_lbls[0]}-{p_lbls[1]}"
                disp_inter_mha = float(r_vb.pair_energies_ha.get(inter_key, 0.0) * HARTREE_TO_MHA)
                rows.append({
                    "pair": pair_name,
                    "basis": basis,
                    "regime": regime,
                    "r_bohr": float(r_bohr),
                    "delta_e_pt2_loc_mha": d_loc_mha,
                    "e_int_vb_pt2_mha": e_int_vb_mha,
                    "inter_pair_dispersion_mha": disp_inter_mha,
                    "vb": r_vb.to_dict(),
                })
                print(
                    f"  [c] {pair_name:8s} {basis:3s} {regime:11s} R={r_bohr:4.1f}: "
                    f"dE_loc={d_loc_mha:.4f} mHa  e_int={e_int_vb_mha:+.4f} mHa  disp_inter={disp_inter_mha:+.4f} mHa"
                )
    return frag_refs, rows


def run_block_d(locked_cr: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """§7 Item 5: All 7 Block (d) embedded slab entries + per-pair tables + Nesbet Spearman + wall times."""
    locked_d = {
        e["slab_system"]: e["pair_attribution"]
        for e in locked_cr["entries"] if e.get("block") == "d"
    }
    rows: List[Dict[str, Any]] = []
    ctx_tilted: Optional[Dict[str, Any]] = None
    for slab_sys in BLOCK_D_ORDER:
        ctx = _solve_block_d_embedded(slab_sys)
        if slab_sys == "NO_mol_tilted_S3":
            ctx_tilted = ctx
        ints = ctx["ints"]
        vb_s = ctx["vb_state"]
        cas_s = ctx["cas_state"]
        n_act_atoms = int(np.max(ints.atom_of)) + 1
        nelec_act = (
            int(round(float(np.trace(vb_s["dm1a_act"])))),
            int(round(float(np.trace(vb_s["dm1b_act"])))),
        )
        coords = np.array(ctx["all_xyz"][:n_act_atoms], dtype=float)

        # Match exact Nesbet group labels from correlation_remainder.json
        if slab_sys in ("Ni_bulk", "Ni_slab"):
            p_lbls = ["Ni1", "Ni2"]
            p_ac = [0, 0, 0, 1, 1, 1]
            g_at = [{0}, {1}]
            p_in = [0 if int(ints.atom_of[int(np.argmax(np.abs(vb_s["Ci"][:, k])))]) == 0 else 1 for k in range(vb_s["Ci"].shape[1])]
        else:
            p_lbls = ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]
            # Assign active orbitals by dominant atom: Ni0..Ni3 -> 0..3, N/O (4,5) -> 4
            p_ac = []
            for t in range(vb_s["Ca"].shape[1]):
                a_dom = int(ints.atom_of[int(np.argmax(np.abs(vb_s["Ca"][:, t])))])
                p_ac.append(a_dom if a_dom < 4 else 4)
            p_in = []
            for k in range(vb_s["Ci"].shape[1]):
                a_dom = int(ints.atom_of[int(np.argmax(np.abs(vb_s["Ci"][:, k])))])
                p_in.append(a_dom if a_dom < 4 else 4)
            g_at = [{0, 4, 5}, {1, 4, 5}, {2, 4, 5}, {3, 4, 5}, {4, 5}]

        res_t1 = _eval_vb_and_cas_pt2(
            ints, coords, vb_s, cas_s, nelec_act,
            pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
            domain_tier="tier_1", domain_mode="fixed_path", embedded_slab=True,
        )

        # Spearman rank correlation against Nesbet pair energies (on NO/Ni systems)
        spearman_rho = None
        if slab_sys in locked_d and slab_sys not in ("Ni_bulk", "Ni_slab"):
            nesbet_eps = locked_d[slab_sys]["delta_eps_ij_ha"]
            pt2_eps = res_t1["vb"]["pair_energies_ha"]
            common_keys = [k for k in nesbet_eps if k in pt2_eps]
            if len(common_keys) >= 3:
                v_nes = [abs(nesbet_eps[k]) for k in common_keys]
                v_pt2 = [abs(pt2_eps[k]) for k in common_keys]
                rho_val = spearmanr(v_nes, v_pt2).statistic
                spearman_rho = float(rho_val) if np.isfinite(rho_val) else None

        rows.append({
            "slab_system": slab_sys,
            "basis": BLOCK_D_BASIS,
            "e_vb_ha": float(ctx["e_vb_ha"]),
            "e_casscf_ha": float(ctx["e_casscf_ha"]),
            "tier_1": res_t1,
            "nesbet_spearman_rho": spearman_rho,
        })
        print(
            f"  [d] {slab_sys:18s}: dE_loc={res_t1['delta_e_pt2_loc_mha']:.4f} mHa  "
            f"PT2_vb={res_t1['vb']['e_pt2_corr_mha']:+.2f} mHa  "
            f"wall={res_t1['vb']['wall_time_s']:.2f}s  rho={spearman_rho}"
        )
    return rows, ctx_tilted


def run_block_e() -> List[Dict[str, Any]]:
    """Block (e) conjugated pi systems: butadiene & benzene (DZ/DZP)."""
    rows: List[Dict[str, Any]] = []
    for sys_name in BLOCK_E_ORDER:
        atoms, core_atoms, sigma_bonds, pi_bonds = _build_block_e_system(sys_name)
        nelec_act = (len(pi_bonds), len(pi_bonds))
        for basis in BLOCK_E_BASES:
            ints, atom_z, atom_xyz, vb_s, cas_s, e_vb, e_cas = _solve_block_e_states(sys_name, basis)
            coords = np.asarray(atom_xyz, dtype=float)
            p_lbls = [f"pi_{i+1}" for i in range(len(pi_bonds))]
            id_to_ia = {a.id: ia for ia, a in enumerate(atoms)}
            g_at = [{id_to_ia[aid] for aid in grp} for grp in pi_bonds]
            p_ac = [i for i in range(len(pi_bonds)) for _ in range(2)]
            p_in = []
            for k in range(vb_s["Ci"].shape[1]):
                a_dom = int(ints.atom_of[int(np.argmax(np.abs(vb_s["Ci"][:, k])))])
                best_g = next((gi for gi, s in enumerate(g_at) if a_dom in s), 0)
                p_in.append(best_g)

            tiers = {}
            for tier in ("tier_0", "tier_1", "tier_full"):
                tiers[tier] = _eval_vb_and_cas_pt2(
                    ints, coords, vb_s, cas_s, nelec_act,
                    pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                    domain_tier=tier, domain_mode="fixed_path",
                )
            rows.append({
                "system": sys_name,
                "basis": basis,
                "e_vb_ha": float(e_vb),
                "e_casscf_ha": float(e_cas),
                "tiers": tiers,
            })
            print(
                f"  [e] {sys_name:10s} {basis:3s}: tier_1 dE_loc={tiers['tier_1']['delta_e_pt2_loc_mha']:.4f} mHa  "
                f"PT2_vb={tiers['tier_1']['vb']['e_pt2_corr_mha']:+.2f} mHa"
            )
    return rows


def run_orbital_gradient_diagnostic(ctx_tilted: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """§5.5 / §7 Item 7: Masked orbital-gradient diagnostic on EO, TS1 (DZ/DZP), butadiene (DZ), NO_mol_tilted_S3 (SZ)."""
    rows: List[Dict[str, Any]] = []

    # 1. EO and TS1 (DZ, DZP)
    for pt in ("EO", "TS1"):
        for basis in ("DZ", "DZP"):
            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            atoms = list(deck.geometry)
            ints = build_sto6g_integrals(atoms, basis)
            roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
                atoms, ints, "bond_local", "all_electron", 0, 0,
                vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
            )
            vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
            vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)
            diag = compute_pt2_masked_orbital_gradient(
                vb_m, vb_r.x,
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path",
            )
            rows.append({"system": pt, "basis": basis, **diag})
            print(
                f"  [grad] {pt:16s} {basis:3s}: ||g_PT2||_2={diag['grad_pt2_norm_l2']:.4e}  "
                f"ratio={diag['stationarity_ratio']:.2e}  dE_1step={diag['delta_e_1step_mha']:+.4f} mHa"
            )

    # 2. butadiene (DZ)
    atoms_b, core_b, sigma_b, pi_b = _build_block_e_system("butadiene")
    ints_b = build_sto6g_integrals(atoms_b, "DZ")
    atom_of_b = np.asarray(ints_b.atom_of, dtype=int)
    id_to_ia_b = {a.id: ia for ia, a in enumerate(atoms_b)}
    is_pi_b = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints_b.basis], dtype=bool)
    n_i_b = len(core_b) + len(sigma_b)
    n_a_b = 2 * len(pi_b)
    nelec_b = (len(pi_b), len(pi_b))
    roles_b = ["inactive"] * n_i_b + ["active"] * n_a_b
    with contextlib.redirect_stdout(io.StringIO()):
        mf_b = pyscf_mean_field(ints_b, (n_i_b + nelec_b[0], n_i_b + nelec_b[1]), "RHF")
    F_b = np.asarray(mf_b.get_fock(), dtype=float)
    m_vb_b, x0_b = [], []
    cores_map: Dict[str, np.ndarray] = {}
    for grp in core_b:
        ia = id_to_ia_b[grp[0]]
        idx_s = np.where((atom_of_b == ia) & (~is_pi_b))[0]
        v = _solve_subspace_lowest(F_b, ints_b.S, idx_s, 1)[0]
        m_vb_b.append(idx_s); x0_b.append(v); cores_map[grp[0]] = v
    for grp in sigma_b:
        ias = [id_to_ia_b[aid] for aid in grp]
        idx_s = np.where(np.isin(atom_of_b, ias) & (~is_pi_b))[0]
        cs = [cores_map[aid] for aid in grp if aid in cores_map]
        P_c = np.column_stack(cs) if cs else None
        v = _solve_subspace_lowest(F_b, ints_b.S, idx_s, 1, project_out=P_c)[0]
        m_vb_b.append(idx_s); x0_b.append(v)
    for grp in pi_b:
        ias = [id_to_ia_b[aid] for aid in grp]
        idx_p = np.where(np.isin(atom_of_b, ias) & is_pi_b)[0]
        for v in _solve_subspace_lowest(F_b, ints_b.S, idx_p, 2):
            m_vb_b.append(idx_p.copy()); x0_b.append(v)
    vb_mb = MaskedVB(ints_b, roles_b, m_vb_b, nelec_b)
    vb_rb = vb_mb.optimize(vb_mb.pack(x0_b), maxiter=600, gtol=1.0e-6)
    p_in_b, p_ac_b, p_lbls_b, g_at_b = _infer_groups_from_masks(ints_b, atoms_b, roles_b, m_vb_b)
    diag_b = compute_pt2_masked_orbital_gradient(
        vb_mb, vb_rb.x,
        pair_of_inact=p_in_b, pair_of_act=p_ac_b, pair_labels=p_lbls_b, group_atoms=g_at_b,
        domain_tier="tier_1", domain_mode="fixed_path",
    )
    rows.append({"system": "butadiene", "basis": "DZ", **diag_b})
    print(
        f"  [grad] {'butadiene':16s} {'DZ':3s}: ||g_PT2||_2={diag_b['grad_pt2_norm_l2']:.4e}  "
        f"ratio={diag_b['stationarity_ratio']:.2e}  dE_1step={diag_b['delta_e_1step_mha']:+.4f} mHa"
    )

    # 3. NO_mol_tilted_S3 (SZ) — report stationarity & 1-step probe on embedded slab
    ctx_d = ctx_tilted if ctx_tilted is not None else _solve_block_d_embedded("NO_mol_tilted_S3")
    ints_d = ctx_d["ints"]
    from phatpsy.correlation_remainder import _build_block_d_system
    active_atoms_d, _, vb_specs_d, net_spin_d, _, _, _ = _build_block_d_system("NO_mol_tilted_S3", basis=BLOCK_D_BASIS, repo_root=REPO_ROOT)
    roles_d, m_vb_d, nelec_d, _ = _build_general_vb_setup(
        active_atoms_d, ints_d, "custom", "exact_backprojected", net_spin_d, 0,
        vb_orbital_specs=vb_specs_d, sto_ng_primitives=6,
    )
    vb_s_d = ctx_d["vb_state"]
    orbs_d = [vb_s_d["Ci"][:, k] for k in range(vb_s_d["Ci"].shape[1])] + [vb_s_d["Ca"][:, k] for k in range(vb_s_d["Ca"].shape[1])]
    vb_md = MaskedVB(ints_d, roles_d, m_vb_d, nelec_d)
    x_d_opt = vb_md.pack(orbs_d)
    p_lbls_d = ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]
    g_at_d = [{0, 4, 5}, {1, 4, 5}, {2, 4, 5}, {3, 4, 5}, {4, 5}]
    p_ac_d = [int(ints_d.atom_of[int(np.argmax(np.abs(vb_s_d["Ca"][:, t])))]) if int(ints_d.atom_of[int(np.argmax(np.abs(vb_s_d["Ca"][:, t])))]) < 4 else 4 for t in range(vb_s_d["Ca"].shape[1])]
    p_in_d = [int(ints_d.atom_of[int(np.argmax(np.abs(vb_s_d["Ci"][:, k])))]) if int(ints_d.atom_of[int(np.argmax(np.abs(vb_s_d["Ci"][:, k])))]) < 4 else 4 for k in range(vb_s_d["Ci"].shape[1])]
    diag_d = compute_pt2_masked_orbital_gradient(
        vb_md, x_d_opt,
        pair_of_inact=p_in_d, pair_of_act=p_ac_d, pair_labels=p_lbls_d, group_atoms=g_at_d,
        domain_tier="tier_1", domain_mode="fixed_path", max_dirs=8, embedded_slab=True,
    )
    rows.append({"system": "NO_mol_tilted_S3", "basis": "SZ", **diag_d})
    print(
        f"  [grad] {'NO_mol_tilted_S3':16s} {'SZ':3s}: ||g_PT2||_2={diag_d['grad_pt2_norm_l2']:.4e}  "
        f"ratio={diag_d['stationarity_ratio']:.2e}  dE_1step={diag_d['delta_e_1step_mha']:+.4f} mHa"
    )
    return rows


def main() -> None:
    pin_single_thread_env()
    t_start = time.perf_counter()
    locked_cr = json.loads(LOCKED_REMAINDER.read_text(encoding="utf-8"))

    # Run Block (d) + orbital-gradient diagnostic first, checkpointing after every section
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan": "docs/development/dynamic-correlation-build-plan.md (Stage 3b)",
        "design_note": "docs/development/pair-domain-pt2-design-note.md",
        "generated_by": "tools/validate_pair_domain_pt2.py",
        "threads_pinned": 1,
        "zero_pyscf_production_path": True,
        "default_domain_tier": "tier_1",
        "default_domain_mode": "fixed_path",
        "default_level_shift": 0.0,
    }
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    def _save() -> None:
        payload["total_wall_time_s"] = float(time.perf_counter() - t_start)
        DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("=== 1/6: Block (d) (7 embedded slabs) + Orbital-Gradient Diagnostic ===")
    block_d_rows, ctx_tilted = run_block_d(locked_cr)
    payload["block_d"] = block_d_rows
    _save()
    payload["orbital_gradient_diagnostic"] = run_orbital_gradient_diagnostic(ctx_tilted=ctx_tilted)
    _save()

    print("=== 2/6: SC-NEVPT2 Oracle Parity (tier_full vs PySCF mrpt.NEVPT) ===")
    payload["oracle_parity"] = run_oracle_parity()
    _save()

    print("=== 3/6: Block (a) (56 entries) ===")
    payload["block_a"] = run_block_a()
    _save()

    print("=== 4/6: Block (b) (10 entries + tier expansion + smooth-PES scan) ===")
    block_b_rows, smooth_pes = run_block_b(locked_cr)
    payload["block_b"] = block_b_rows
    payload["smooth_pes_eo_ts1"] = smooth_pes
    _save()

    print("=== 5/6: Block (c) (weak pairs + size consistency + dispersion) ===")
    block_c_frags, block_c_rows = run_block_c()
    payload["block_c_fragment_refs"] = block_c_frags
    payload["block_c"] = block_c_rows
    _save()

    print("=== 6/6: Block (e) (conjugated pi systems) ===")
    payload["block_e"] = run_block_e()
    _save()
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s")


if __name__ == "__main__":
    main()
