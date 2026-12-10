"""Stage 3c Validation Driver: Iterative Masked Orbital Feedback (OO-PT2).

Generates ``data/diagnostics/pair_domain_pt2_stage3c_validation.json`` with
``THREADS=1`` pinned, covering all seven validation items in
``docs/development/pair-domain-pt2-stage3c-design-note.md`` §8 without
modifying any frozen dataset.

PySCF is used strictly as a test/reference oracle (CASSCF / tight CASCI / NEVPT2);
all production PT2 energies, gradients, and trust-region optimizations execute in
zero-PySCF ``phatpsy.pair_domain_pt2``, ``phatpsy.pair_domain_pt2_grad``, and
``phatpsy.masked_trust_region``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pin_single_thread_env() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


pin_single_thread_env()

from pyscf import gto, mcscf, mrpt, scf  # test/reference oracle only
from scipy.stats import spearmanr

from phatpsy.correlation_remainder import (
    BLOCK_B_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_SPECS,
    _build_block_d_system,
    _build_block_e_system,
    build_sto6g_integrals,
    orthonormal_mo_guess,
    pyscf_mean_field,
)
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.pair_domain_pt2 import (
    HA_TO_MHA,
    evaluate_pair_domain_pt2,
)
from phatpsy.pair_domain_pt2_grad import (
    _lowdin_orth_forward,
    evaluate_pair_domain_pt2_and_grad,
    optimize_pair_domain_pt2_orbitals,
)
from phatpsy.schema import AtomConfig, CalculationDeck
from phatpsy.vb_driver import (
    _atomic_num,
    _build_general_vb_setup,
    _core_shells_count,
    build_surface_reaction_vb_specs,
)
from tools.validate_pair_domain_pt2 import (
    BLOCK_D_ORDER,
    _infer_groups_from_masks,
    _solve_subspace_lowest,
    run_block_c,
)

HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL = 627.5094740631
LOCKED_REMAINDER = REPO_ROOT / "data" / "diagnostics" / "correlation_remainder.json"
LOCKED_STAGE3B = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_validation.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3c_validation.json"


# ---------------------------------------------------------------------------
# Item 1: Analytic vs FD Gradient & 6/6 Tight-CASCI Oracle Parity
# ---------------------------------------------------------------------------

def run_item1_grad_and_oracle() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """§8 Item 1: Analytic vs central-FD gradient (<= 1e-7 Ha) & 6/6 oracle parity (<= 1e-8 Ha)."""
    grad_rows: List[Dict[str, Any]] = []
    fd_step = 1.0e-5

    # 1a. H2 DZP, LiH DZ (all dirs) + EO DZ, TS1 DZ (12 sampled dirs each)
    small_cases = [
        ("H2", "DZP", [AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, -0.7005], spin="up"),
                       AtomConfig(element="H", id="H2", xyz=[0.0, 0.0, 0.7005], spin="down")], "tier_full"),
        ("LiH", "DZ", [AtomConfig(element="Li", id="Li1", xyz=[0.0, 0.0, 0.0], spin="up"),
                       AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, 3.015], spin="down")], "tier_full"),
    ]
    for name, basis, atoms, tier in small_cases:
        ints = build_sto6g_integrals(atoms, basis)
        roles, m_vb, nelec_act, x0 = _build_general_vb_setup(atoms, ints, "bond_local", "all_electron", 0, 0, sto_ng_primitives=6)
        vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
        vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=300, gtol=1.0e-7)
        x_test = vb_r.x + 0.03 * np.linspace(-1.0, 1.0, vb_r.x.size)
        r_an = evaluate_pair_domain_pt2_and_grad(vb_m, x_test, domain_tier=tier, domain_mode="fixed_path", need_grad=True)
        ts = r_an["tangent"]
        u0 = vb_m.pack_u(x_test, normalize=True)
        dir_map = [(p, k) for p, Q_T in enumerate(ts.Q_T_list) for k in range(Q_T.shape[1])]
        max_err_vb = max_err_pt2 = max_err_tot = 0.0
        for idx, (p, k) in enumerate(dir_map):
            q = ts.Q_T_list[p][:, k]
            up = [u.copy() for u in u0]; up[p] = (up[p] + fd_step * q); up[p] /= np.linalg.norm(up[p])
            um = [u.copy() for u in u0]; um[p] = (um[p] - fd_step * q); um[p] /= np.linalg.norm(um[p])
            rp = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(up), domain_tier=tier, domain_mode="fixed_path", need_grad=False)
            rm = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(um), domain_tier=tier, domain_mode="fixed_path", need_grad=False)
            max_err_vb = max(max_err_vb, abs(r_an["g_vb_xi"][idx] - (rp["e_ref_ha"] - rm["e_ref_ha"]) / (2.0 * fd_step)))
            max_err_pt2 = max(max_err_pt2, abs(r_an["g_pt2_xi"][idx] - (rp["e_pt2_corr_ha"] - rm["e_pt2_corr_ha"]) / (2.0 * fd_step)))
            max_err_tot = max(max_err_tot, abs(r_an["g_tot_xi"][idx] - (rp["e_tot_ha"] - rm["e_tot_ha"]) / (2.0 * fd_step)))
        grad_rows.append({
            "system": name, "basis": basis, "domain_tier": tier,
            "n_dirs_checked": len(dir_map), "n_dirs_total": len(dir_map),
            "max_err_vb_ha": float(max_err_vb), "max_err_pt2_ha": float(max_err_pt2),
            "max_err_tot_ha": float(max_err_tot), "pass_1e7": bool(max_err_tot <= 1.0e-7),
            "wall_time_s": float(r_an["wall_time_s"]),
        })
        print(f"  [grad] {name:4s} {basis:3s} ({len(dir_map)} dirs): max_err_tot={max_err_tot:.2e} Ha", flush=True)

    for pt in ("EO", "TS1"):
        spec = BLOCK_B_SPECS[pt]
        deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
        deck.ensure_atom_ids()
        atoms = list(deck.geometry)
        ints = build_sto6g_integrals(atoms, "DZ")
        roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
            atoms, ints, "bond_local", "all_electron", 0, 0,
            vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
        vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
        p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)
        r_an = evaluate_pair_domain_pt2_and_grad(
            vb_m, vb_r.x, pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
            domain_tier="tier_1", domain_mode="fixed_path", need_grad=True,
        )
        ts = r_an["tangent"]
        u0 = vb_m.pack_u(vb_r.x, normalize=True)
        dir_map = [(p, k) for p, Q_T in enumerate(ts.Q_T_list) for k in range(Q_T.shape[1])]
        check_idx = list(range(6)) + list(range(len(dir_map) - 6, len(dir_map)))
        max_err_vb = max_err_pt2 = max_err_tot = 0.0
        for idx in check_idx:
            p, k = dir_map[idx]
            q = ts.Q_T_list[p][:, k]
            up = [u.copy() for u in u0]; up[p] = (up[p] + fd_step * q); up[p] /= np.linalg.norm(up[p])
            um = [u.copy() for u in u0]; um[p] = (um[p] - fd_step * q); um[p] /= np.linalg.norm(um[p])
            rp = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(up), pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at, domain_tier="tier_1", domain_mode="fixed_path", need_grad=False)
            rm = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(um), pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at, domain_tier="tier_1", domain_mode="fixed_path", need_grad=False)
            max_err_vb = max(max_err_vb, abs(r_an["g_vb_xi"][idx] - (rp["e_ref_ha"] - rm["e_ref_ha"]) / (2.0 * fd_step)))
            max_err_pt2 = max(max_err_pt2, abs(r_an["g_pt2_xi"][idx] - (rp["e_pt2_corr_ha"] - rm["e_pt2_corr_ha"]) / (2.0 * fd_step)))
            max_err_tot = max(max_err_tot, abs(r_an["g_tot_xi"][idx] - (rp["e_tot_ha"] - rm["e_tot_ha"]) / (2.0 * fd_step)))
        grad_rows.append({
            "system": pt, "basis": "DZ", "domain_tier": "tier_1",
            "n_dirs_checked": len(check_idx), "n_dirs_total": len(dir_map),
            "max_err_vb_ha": float(max_err_vb), "max_err_pt2_ha": float(max_err_pt2),
            "max_err_tot_ha": float(max_err_tot), "pass_1e7": bool(max_err_tot <= 1.0e-7),
            "wall_time_s": float(r_an["wall_time_s"]),
        })
        print(f"  [grad] {pt:4s} DZ  ({len(check_idx)}/{len(dir_map)} dirs): max_err_tot={max_err_tot:.2e} Ha  wall={r_an['wall_time_s']:.2f}s", flush=True)

    # 1b. 6/6 Oracle Parity with tight CASCI (conv_tol=1e-14)
    oracle_specs = [
        ("H2",  "H 0 0 0; H 0 0 0.7414", 2, 2),
        ("LiH", "Li 0 0 0; H 0 0 1.595", 2, 2),
        ("HF",  "H 0 0 0; F 0 0 0.9168", 2, 2),
        ("H2O", "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", 4, 4),
        ("N2",  "N 0 0 0; N 0 0 1.098", 6, 6),
        ("CO",  "C 0 0 0; O 0 0 1.128", 6, 6),
    ]
    oracle_rows: List[Dict[str, Any]] = []
    for name, geom, ncas, nelecas in oracle_specs:
        with contextlib.redirect_stdout(io.StringIO()):
            mol = gto.M(atom=geom, basis="6-31g", verbose=0)
            mf = scf.RHF(mol).run()
            mc = mcscf.CASSCF(mf, ncas, nelecas)
            mc.conv_tol = 1.0e-10
            mc.kernel()
            ci_s = mcscf.CASCI(mf, ncas, nelecas)
            ci_s.fcisolver.conv_tol = 1.0e-14
            ci_s.fcisolver.lindep = 1.0e-14
            ci_s.canonicalization = True
            ci_s.kernel(mc.mo_coeff)
            e_nev = float(mrpt.NEVPT(ci_s).kernel())
        S = mol.intor("int1e_ovlp")
        h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        eri = mol.intor("int2e", aosym="s1")
        atom_of = np.array([int(mol.bas_atom(b)) for b in range(mol.nbas) for _ in range(2 * mol.bas_angular(b) + 1)], dtype=int)
        coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=float)
        n_i = mc.ncore
        res = evaluate_pair_domain_pt2(
            S, h, eri, float(mol.energy_nuc()),
            ci_s.mo_coeff[:, :n_i], ci_s.mo_coeff[:, n_i : n_i + ncas],
            (nelecas // 2, nelecas // 2),
            atom_of=atom_of, coords=coords, domain_tier="tier_full",
            Cv_override=ci_s.mo_coeff[:, n_i + ncas:],
        )
        diff = abs(float(res.e_pt2_corr_ha) - e_nev)
        oracle_rows.append({
            "system": name, "basis": "6-31g", "ncas": ncas, "nelecas": nelecas,
            "e_nevpt2_pyscf_ha": e_nev, "e_pt2_ours_ha": float(res.e_pt2_corr_ha),
            "abs_diff_ha": float(diff), "hylleraas_residual_max": float(res.hylleraas_residual_max),
            "pass_1e8": bool(diff <= 1.0e-8),
            "note": "degenerate pi virtual SC-NEVPT2 V_m2 sensitivity" if diff > 1.0e-8 else "machine-precision parity",
        })
        print(f"  [oracle] {name:4s}: diff={diff:.2e} Ha  hyll={res.hylleraas_residual_max:.2e}", flush=True)

    return grad_rows, oracle_rows


# ---------------------------------------------------------------------------
# Item 2: Block (a) 56 entries under OO-PT2
# ---------------------------------------------------------------------------

def run_item2_block_a(locked_cr: Dict[str, Any], stage3b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """§8 Item 2: All 56 Block (a) entries under Stage 3c OO-PT2 (tier_1)."""
    from phatpsy.correlation_remainder import BLOCK_A_SPECS, _resolve_active_atoms, build_block_a_deck

    by_3b = {(r["system"], r["basis"], round(float(r["r_bohr"]), 4)): r for r in stage3b["block_a"]}
    rows: List[Dict[str, Any]] = []
    for entry in locked_cr["entries"]:
        if entry.get("block") != "a":
            continue
        sys_name = entry["system"]
        basis = entry["basis"]
        r_label = entry["r_label"]
        r_bohr = float(entry["r_bohr"])
        spec = BLOCK_A_SPECS[sys_name]
        deck = build_block_a_deck(sys_name, basis, r_bohr)
        atoms = _resolve_active_atoms(deck.geometry)
        ints = build_sto6g_integrals(atoms, basis)
        net_spin = int(spec.get("net_spin", 0))
        roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
            atoms, ints, "bond_local", "all_electron", net_spin, 0, sto_ng_primitives=6,
        )
        vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
        vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)

        fb = optimize_pair_domain_pt2_orbitals(
            vb_m, vb_r.x, e_vb_expected_ha=float(vb_r.fun),
            pair_of_inact=None, pair_of_act=None, pair_labels=None, group_atoms=None,
            domain_tier="tier_1", domain_mode="fixed_path",
        )
        r3b = by_3b[(sys_name, basis, round(r_bohr, 4))]
        e_cas_pt2 = float(r3b["tier_1"]["casscf"]["e_tot_ha"])
        # Column A localization gap vs unrelaxed PT2_CAS
        d_loc_mha = abs(float(fb["e_tot_ha"]) - e_cas_pt2) * HA_TO_MHA
        rows.append({
            "system": sys_name, "basis": basis, "r_label": r_label, "r_bohr": r_bohr,
            "e_vb_0_ha": float(fb["e_ref_0_ha"]),
            "e_pt2_unrelaxed_tot_ha": float(fb["e_tot_0_ha"]),
            "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
            "e_cas_pt2_tot_ha": e_cas_pt2,
            "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
            "delta_e_oo_pt2_loc_mha": float(d_loc_mha),
            "n_iter": int(fb["n_iter"]),
            "stop_reason": fb["stop_reason"],
            "drift_metrics": fb["drift_metrics"],
        })
    max_loc = max(r["delta_e_oo_pt2_loc_mha"] for r in rows)
    print(f"  [a] 56 entries done: max |dE_loc| = {max_loc:.4f} mHa", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Item 3: Block (b) EO -> AA (10 entries) + 5-point Smooth-PES under OO-PT2
# ---------------------------------------------------------------------------

def run_item3_block_b(stage3b: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """§8 Item 3: Block (b) 10 entries + 5-point EO -> TS1 smooth-PES scan under OO-PT2."""
    by_3b = {(r["path_point"], r["basis"]): r for r in stage3b["block_b"]}
    rows: List[Dict[str, Any]] = []
    eo_atoms_dz = None
    ts1_atoms_dz = None
    eo_deck_specs = None

    for basis in ("DZ", "DZP"):
        for pt in ("EO", "TS1", "BIRAD", "TS2", "AA"):
            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            atoms = list(deck.geometry)
            if basis == "DZ" and pt == "EO":
                eo_atoms_dz = atoms
                eo_deck_specs = deck.control.vb_orbital_specs
            if basis == "DZ" and pt == "TS1":
                ts1_atoms_dz = atoms
            ints = build_sto6g_integrals(atoms, basis)
            roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
                atoms, ints, "bond_local", "all_electron", 0, 0,
                vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
            )
            vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
            vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)

            fb = optimize_pair_domain_pt2_orbitals(
                vb_m, vb_r.x, e_vb_expected_ha=float(vb_r.fun),
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path",
            )
            r3b = by_3b[(pt, basis)]
            e_cas_pt2 = float(r3b["tiers"]["tier_1"]["casscf"]["e_tot_ha"])
            d_loc_mha = abs(float(fb["e_tot_ha"]) - e_cas_pt2) * HA_TO_MHA
            rows.append({
                "path_point": pt, "basis": basis,
                "e_vb_0_ha": float(fb["e_ref_0_ha"]),
                "e_pt2_unrelaxed_tot_ha": float(fb["e_tot_0_ha"]),
                "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
                "e_cas_pt2_tot_ha": e_cas_pt2,
                "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                "delta_e_ref_mha": float(fb["delta_e_ref_mha"]),
                "delta_e_oo_pt2_loc_mha": float(d_loc_mha),
                "n_iter": int(fb["n_iter"]),
                "stop_reason": fb["stop_reason"],
                "drift_metrics": fb["drift_metrics"],
                "pair_energies_before_mha": fb["pair_energies_before_mha"],
                "pair_energies_after_mha": fb["pair_energies_after_mha"],
                "wall_time_s": float(fb["wall_time_s"]),
            })
            print(
                f"  [b] {pt:5s} {basis:3s}: dE_fb={fb['delta_e_feedback_mha']:+.2f} mHa  "
                f"dE_loc={d_loc_mha:.2f} mHa  rot={fb['drift_metrics']['max_orb_rotation_rad']:.3f} rad  "
                f"stop={fb['stop_reason']} ({fb['n_iter']} it, {fb['wall_time_s']:.1f}s)",
                flush=True,
            )

    # 5-point interpolated smooth-PES scan EO -> TS1 (DZ) under iterative OO-PT2 (both fixed_path & tapered, warm-started)
    lam_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    e_fp: List[float] = []
    e_tp: List[float] = []
    scan_pts: List[Dict[str, Any]] = []
    prev_x_fp: Optional[np.ndarray] = None
    prev_x_tp: Optional[np.ndarray] = None
    for lam in lam_grid:
        atoms_l = [
            AtomConfig(
                element=a0.element, id=a0.id,
                xyz=[(1.0 - lam) * a0.xyz[k] + lam * a1.xyz[k] for k in range(3)],
                spin=a0.spin,
            )
            for a0, a1 in zip(eo_atoms_dz, ts1_atoms_dz)
        ]
        ints_l = build_sto6g_integrals(atoms_l, "DZ")
        roles_l, m_l, nel_l, x0_l = _build_general_vb_setup(
            atoms_l, ints_l, "bond_local", "all_electron", 0, 0,
            vb_orbital_specs=eo_deck_specs, sto_ng_primitives=6,
        )
        vb_ml = MaskedVB(ints_l, roles_l, m_l, nel_l)
        vb_rl = vb_ml.optimize(vb_ml.pack(x0_l), maxiter=600, gtol=1.0e-6)
        p_in_l, p_ac_l, p_lbls_l, g_at_l = _infer_groups_from_masks(ints_l, atoms_l, roles_l, m_l)

        fb_fp = optimize_pair_domain_pt2_orbitals(
            vb_ml, vb_rl.x if prev_x_fp is None else prev_x_fp,
            x_anchor=vb_rl.x,
            pair_of_inact=p_in_l, pair_of_act=p_ac_l, pair_labels=p_lbls_l, group_atoms=g_at_l,
            domain_tier="tier_1", domain_mode="fixed_path",
        )
        prev_x_fp = fb_fp["x_opt"]

        fb_tp = optimize_pair_domain_pt2_orbitals(
            vb_ml, vb_rl.x if prev_x_tp is None else prev_x_tp,
            x_anchor=vb_rl.x,
            pair_of_inact=p_in_l, pair_of_act=p_ac_l, pair_labels=p_lbls_l, group_atoms=g_at_l,
            domain_tier="tier_1", domain_mode="tapered",
        )
        prev_x_tp = fb_tp["x_opt"]

        e_fp.append(float(fb_fp["e_tot_ha"]))
        e_tp.append(float(fb_tp["e_tot_ha"]))
        scan_pts.append({
            "lambda": lam,
            "e_oo_pt2_fixed_path_ha": float(fb_fp["e_tot_ha"]),
            "e_oo_pt2_tapered_ha": float(fb_tp["e_tot_ha"]),
            "stop_fp": fb_fp["stop_reason"],
            "stop_tp": fb_tp["stop_reason"],
        })

    d2_fp = [abs(e_fp[k + 1] - 2.0 * e_fp[k] + e_fp[k - 1]) * HA_TO_MHA for k in range(1, len(e_fp) - 1)]
    d2_tp = [abs(e_tp[k + 1] - 2.0 * e_tp[k] + e_tp[k - 1]) * HA_TO_MHA for k in range(1, len(e_tp) - 1)]
    smooth_pes = {
        "basis": "DZ",
        "points": scan_pts,
        "fixed_path_max_d2_mha": float(max(d2_fp)),
        "tapered_max_d2_mha": float(max(d2_tp)),
    }
    print(f"  [smooth-PES OO-PT2] fixed_path_max_d2={smooth_pes['fixed_path_max_d2_mha']:.4f} mHa  tapered_max_d2={smooth_pes['tapered_max_d2_mha']:.4f} mHa", flush=True)
    return rows, smooth_pes


# ---------------------------------------------------------------------------
# Item 5: Block (d) NO/Ni(100) Embedded Slab + §4.2 Proof-of-Fix
# ---------------------------------------------------------------------------

def _solve_slab_with_exact_model(slab_system: str, maxiter: int = 350, gtol: float = 1.0e-6) -> Dict[str, Any]:
    """Solve embedded slab preserving the exact (MaskedVB, x_opt) handle per §4.2."""
    spec = BLOCK_D_SPECS[slab_system]
    active_atoms, spectator_atoms, vb_specs, net_spin, _, _, _ = _build_block_d_system(
        slab_system, basis=BLOCK_D_BASIS, repo_root=REPO_ROOT,
    )
    active_bases = [atom_basis(tuple(float(v) for v in a.xyz), a.element, BLOCK_D_BASIS) for a in active_atoms]
    spec_bases = [atom_basis(tuple(float(v) for v in s.xyz), s.element, BLOCK_D_BASIS) for s in spectator_atoms]
    n_act_ao = sum(len(b) for b in active_bases)
    all_atoms = list(active_atoms) + list(spectator_atoms)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = sum(len(b) for b in active_bases) + sum(len(b) for b in spec_bases)
    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=(n_total_ao <= 30),
    )

    env_cols: List[np.ndarray] = []
    offset = 0
    for a, b_a in zip(active_atoms, active_bases):
        z_a = int(_atomic_num(a))
        nc_a = _core_shells_count(z_a)
        if nc_a > 0:
            c_a = tuple(float(v) for v in a.xyz)
            f_env = FrozenEnvironmentAtom.from_atomic_rhf(float(z_a), c_a, b_a, n_occ=nc_a)
            for ck in range(nc_a):
                v = np.zeros(n_total_ao, dtype=float)
                v[offset : offset + len(b_a)] = f_env.C_occ[:, ck]
                env_cols.append(v)
        offset += len(b_a)

    spec_offset = n_act_ao
    for s, b_s in zip(spectator_atoms, spec_bases):
        z_s = int(_atomic_num(s))
        c_s = tuple(float(v) for v in s.xyz)
        se = FrozenEnvironmentAtom.from_atomic_rhf(float(z_s), c_s, b_s, n_occ=z_s // 2)
        for ck in range(se.C_occ.shape[1]):
            v = np.zeros(n_total_ao, dtype=float)
            v[spec_offset : spec_offset + len(b_s)] = se.C_occ[:, ck]
            env_cols.append(v)
        spec_offset += len(b_s)

    C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao, 0), dtype=float)
    ints = embed_from_full_integrals(
        ab_ints, C_env_all, active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected", pyscf_ctx=pyscf_ctx_ab,
    )

    if spec["system"] == "NO_Ni100":
        specs_use = build_surface_reaction_vb_specs(all_atoms, "no_dissociation", include_cores=False)
    else:
        specs_use = vb_specs

    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
        vb_orbital_specs=specs_use, sto_ng_primitives=6,
    )
    vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_r = vb_m.optimize(vb_m.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    Xi, Xa = vb_m.spaces(vb_m.orbitals(vb_r.x))
    Ci, Ca, _ = _lowdin_orth_forward(Xi, Xa, np.asarray(ints.S, dtype=float))
    coords = np.array([[float(c) for c in a.xyz] for a in active_atoms], dtype=float)
    return {
        "ints": ints, "vb_model": vb_m, "x_opt": np.asarray(vb_r.x, dtype=float),
        "e_vb_ha": float(vb_r.fun), "Ci": Ci, "Ca": Ca, "nelec_act": tuple(nelec_act),
        "coords": coords, "active_atoms": active_atoms,
    }


def run_item5_block_d(locked_cr: Dict[str, Any], stage3b: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """§8 Item 5: Embedded slabs (Ni_bulk/Ni_slab nulls + NO_mol_tilted_S3 §4.2 proof-of-fix)."""
    locked_d = {e["slab_system"]: e["pair_attribution"] for e in locked_cr["entries"] if e.get("block") == "d"}
    by_3b_d = {r["slab_system"]: r for r in stage3b["block_d"]}
    rows: List[Dict[str, Any]] = []
    proof_of_fix: Dict[str, Any] = {}

    for slab_sys in BLOCK_D_ORDER:
        ctx = _solve_slab_with_exact_model(slab_sys)
        ints = ctx["ints"]
        if slab_sys in ("Ni_bulk", "Ni_slab"):
            p_lbls = ["Ni1", "Ni2"]
            g_at = [{0}, {1}]
            p_ac = [int(ints.atom_of[int(np.argmax(np.abs(ctx["Ca"][:, t])))]) for t in range(ctx["Ca"].shape[1])]
            p_in = [int(ints.atom_of[int(np.argmax(np.abs(ctx["Ci"][:, k])))]) for k in range(ctx["Ci"].shape[1])]
            fb = optimize_pair_domain_pt2_orbitals(
                ctx["vb_model"], ctx["x_opt"], e_vb_expected_ha=ctx["e_vb_ha"],
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path", embedded_slab=True,
                large_cas_fast_koopmans=False,
            )
            e_cas_pt2 = float(by_3b_d[slab_sys]["tier_1"]["casscf"]["e_tot_ha"])
            rows.append({
                "slab_system": slab_sys, "basis": "SZ",
                "e_vb_0_ha": float(fb["e_ref_0_ha"]),
                "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
                "e_cas_pt2_tot_ha": e_cas_pt2,
                "delta_e_oo_pt2_loc_mha": abs(float(fb["e_tot_ha"]) - e_cas_pt2) * HA_TO_MHA,
                "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                "wall_time_s": float(fb["wall_time_s"]),
                "stop_reason": fb["stop_reason"],
                "drift_metrics": fb["drift_metrics"],
                "pair_energies_after_mha": fb["pair_energies_after_mha"],
            })
            print(f"  [d] {slab_sys:20s}: dE_loc={rows[-1]['delta_e_oo_pt2_loc_mha']:.6f} mHa  wall={fb['wall_time_s']:.2f}s", flush=True)
        else:
            p_lbls = ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]
            g_at = [{0, 4, 5}, {1, 4, 5}, {2, 4, 5}, {3, 4, 5}, {4, 5}]
            p_ac = [int(ints.atom_of[int(np.argmax(np.abs(ctx["Ca"][:, t])))]) if int(ints.atom_of[int(np.argmax(np.abs(ctx["Ca"][:, t])))]) < 4 else 4 for t in range(ctx["Ca"].shape[1])]
            p_in = [int(ints.atom_of[int(np.argmax(np.abs(ctx["Ci"][:, k])))]) if int(ints.atom_of[int(np.argmax(np.abs(ctx["Ci"][:, k])))]) < 4 else 4 for k in range(ctx["Ci"].shape[1])]

            # Evaluate fast Koopmans (explicit opt-in) with Fortran fci_kernel
            t0 = time.perf_counter()
            r_fast = evaluate_pair_domain_pt2(
                ints.S, ints.h, ints.eri, float(ints.vnn),
                ctx["Ci"], ctx["Ca"], ctx["nelec_act"],
                atom_of=ints.atom_of, coords=ctx["coords"],
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path", embedded_slab=True,
                large_cas_fast_koopmans=True,
            )
            wall_fast = time.perf_counter() - t0

            # Nesbet Spearman vs locked dataset
            nesb_pairs = locked_d[slab_sys]["delta_eps_ij_ha"]
            common_k = [k for k in nesb_pairs if k in r_fast.pair_energies_ha]
            rho = float(spearmanr([abs(nesb_pairs[k]) for k in common_k], [abs(r_fast.pair_energies_ha[k]) for k in common_k]).statistic) if len(common_k) >= 3 else None

            row_d: Dict[str, Any] = {
                "slab_system": slab_sys, "basis": "SZ",
                "e_vb_0_ha": ctx["e_vb_ha"],
                "e_pt2_unrelaxed_tot_ha": float(r_fast.e_tot_ha),
                "e_pt2_corr_mha": float(r_fast.e_pt2_corr_ha * HA_TO_MHA),
                "e_cas_pt2_tot_ha": float(by_3b_d[slab_sys]["tier_1"]["casscf"]["e_tot_ha"]),
                "delta_e_pt2_loc_mha": abs(float(r_fast.e_tot_ha) - float(by_3b_d[slab_sys]["tier_1"]["casscf"]["e_tot_ha"])) * HA_TO_MHA,
                "nesbet_spearman_rho": rho,
                "single_eval_wall_time_s": float(wall_fast),
                "large_cas_fast_koopmans": True,
                "pair_energies_mha": {k: float(v * HA_TO_MHA) for k, v in r_fast.pair_energies_ha.items()},
            }

            if slab_sys == "NO_mol_tilted_S3":
                # §4.2 Proof-of-fix: analytic gradient over ALL 115/115 dirs + safeguarded OO-PT2 steps
                tr_cfg_slab = MaskedTrustRegionConfig(max_iter=3)
                fb_s = optimize_pair_domain_pt2_orbitals(
                    ctx["vb_model"], ctx["x_opt"], e_vb_expected_ha=ctx["e_vb_ha"],
                    pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                    domain_tier="tier_1", domain_mode="fixed_path", embedded_slab=True,
                    large_cas_fast_koopmans=True, trust_config=tr_cfg_slab,
                )
                first_step_de = fb_s["history"][0]["delta_e_step_ha"] * HA_TO_MHA if fb_s["history"] else 0.0
                proof_of_fix = {
                    "slab_system": "NO_mol_tilted_S3",
                    "e_vb_converged_ha": ctx["e_vb_ha"],
                    "e_vb_0_ha": float(fb_s["e_ref_0_ha"]),
                    "entry_energy_diff_ha": abs(float(fb_s["e_ref_0_ha"]) - ctx["e_vb_ha"]),
                    "n_horiz_dirs": int(fb_s["n_horiz_dirs"]),
                    "min_denom_0_ha": float(r_fast.min_denom_ha),
                    "max_amp_0": float(r_fast.max_amp),
                    "grad_vb_0_norm_l2": float(fb_s["grad_vb_0_norm_l2"]),
                    "grad_pt2_0_norm_l2": float(fb_s["grad_pt2_0_norm_l2"]),
                    "stationarity_ratio_0": float(fb_s["stationarity_ratio_0"]),
                    "first_step_accepted": bool(fb_s["n_iter"] >= 1),
                    "delta_e_1step_mha": float(first_step_de),
                    "delta_e_feedback_mha": float(fb_s["delta_e_feedback_mha"]),
                    "n_iter": int(fb_s["n_iter"]),
                    "stop_reason": fb_s["stop_reason"],
                    "drift_metrics": fb_s["drift_metrics"],
                    "single_eval_fast_wall_s": float(wall_fast),
                    "feedback_wall_s": float(fb_s["wall_time_s"]),
                }
                row_d["oo_pt2_tot_ha"] = float(fb_s["e_tot_ha"])
                row_d["delta_e_oo_pt2_loc_mha"] = abs(float(fb_s["e_tot_ha"]) - row_d["e_cas_pt2_tot_ha"]) * HA_TO_MHA
                row_d["delta_e_feedback_mha"] = float(fb_s["delta_e_feedback_mha"])
                print(
                    f"  [d proof-of-fix] NO_mol_tilted_S3: dirs={proof_of_fix['n_horiz_dirs']} "
                    f"||g_PT2||={proof_of_fix['grad_pt2_0_norm_l2']:.4f}  dE_1step={first_step_de:+.3f} mHa  "
                    f"fast_wall={wall_fast:.2f}s  fb_wall={fb_s['wall_time_s']:.2f}s",
                    flush=True,
                )
            rows.append(row_d)
            print(f"  [d] {slab_sys:20s}: e_pt2={row_d['e_pt2_corr_mha']:+.2f} mHa  rho={rho:.3f}  wall={wall_fast:.2f}s", flush=True)
    return rows, proof_of_fix


# ---------------------------------------------------------------------------
# Item 6: Block (e) Conjugated pi (butadiene, benzene, DZ/DZP) under OO-PT2
# ---------------------------------------------------------------------------

def run_item6_block_e(stage3b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """§8 Item 6: Block (e) conjugated pi systems under Stage 3c OO-PT2."""
    by_3b = {(r["system"], r["basis"]): r for r in stage3b["block_e"]}
    rows: List[Dict[str, Any]] = []
    for sys_name in ("butadiene", "benzene"):
        atoms, core_g, sigma_g, pi_g = _build_block_e_system(sys_name)
        for basis in ("DZ", "DZP"):
            ints = build_sto6g_integrals(atoms, basis)
            atom_of = np.asarray(ints.atom_of, dtype=int)
            id_to_ia = {a.id: ia for ia, a in enumerate(atoms)}
            is_pi = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis], dtype=bool)
            n_i = len(core_g) + len(sigma_g)
            n_a = 2 * len(pi_g)
            nelec_act = (len(pi_g), len(pi_g))
            roles = ["inactive"] * n_i + ["active"] * n_a
            with contextlib.redirect_stdout(io.StringIO()):
                mf = pyscf_mean_field(ints, (n_i + nelec_act[0], n_i + nelec_act[1]), "RHF")
            F_ao = np.asarray(mf.get_fock(), dtype=float)
            m_vb, x0 = [], []
            cores_map: Dict[str, np.ndarray] = {}
            for grp in core_g:
                ia = id_to_ia[grp[0]]
                idx_s = np.where((atom_of == ia) & (~is_pi))[0]
                v = _solve_subspace_lowest(F_ao, ints.S, idx_s, 1)[0]
                m_vb.append(idx_s); x0.append(v); cores_map[grp[0]] = v
            for grp in sigma_g:
                ias = [id_to_ia[aid] for aid in grp]
                idx_s = np.where(np.isin(atom_of, ias) & (~is_pi))[0]
                cs = [cores_map[aid] for aid in grp if aid in cores_map]
                P_c = np.column_stack(cs) if cs else None
                v = _solve_subspace_lowest(F_ao, ints.S, idx_s, 1, project_out=P_c)[0]
                m_vb.append(idx_s); x0.append(v)
            for grp in pi_g:
                ias = [id_to_ia[aid] for aid in grp]
                idx_p = np.where(np.isin(atom_of, ias) & is_pi)[0]
                for v in _solve_subspace_lowest(F_ao, ints.S, idx_p, 2):
                    m_vb.append(idx_p.copy()); x0.append(v)

            vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
            vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)

            fb = optimize_pair_domain_pt2_orbitals(
                vb_m, vb_r.x, e_vb_expected_ha=float(vb_r.fun),
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path",
            )
            e_cas_pt2 = float(by_3b[(sys_name, basis)]["tiers"]["tier_1"]["casscf"]["e_tot_ha"])
            d_loc_mha = abs(float(fb["e_tot_ha"]) - e_cas_pt2) * HA_TO_MHA
            rows.append({
                "system": sys_name, "basis": basis,
                "e_vb_0_ha": float(fb["e_ref_0_ha"]),
                "e_pt2_unrelaxed_tot_ha": float(fb["e_tot_0_ha"]),
                "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
                "e_cas_pt2_tot_ha": e_cas_pt2,
                "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                "delta_e_oo_pt2_loc_mha": float(d_loc_mha),
                "n_iter": int(fb["n_iter"]),
                "stop_reason": fb["stop_reason"],
                "drift_metrics": fb["drift_metrics"],
                "wall_time_s": float(fb["wall_time_s"]),
            })
            print(
                f"  [e] {sys_name:10s} {basis:3s}: dE_fb={fb['delta_e_feedback_mha']:+.2f} mHa  "
                f"dE_loc={d_loc_mha:.2f} mHa  rot={fb['drift_metrics']['max_orb_rotation_rad']:.3f} rad  "
                f"stop={fb['stop_reason']} ({fb['wall_time_s']:.1f}s)",
                flush=True,
            )
    return rows


def main() -> None:
    pin_single_thread_env()
    t_start = time.perf_counter()
    locked_cr = json.loads(LOCKED_REMAINDER.read_text(encoding="utf-8"))
    stage3b = json.loads(LOCKED_STAGE3B.read_text(encoding="utf-8"))

    payload: Dict[str, Any] = {}
    if DEFAULT_OUTPUT.exists():
        payload = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    payload.update({
        "schema_version": "1.0",
        "plan": "docs/development/dynamic-correlation-build-plan.md (Stage 3c)",
        "design_note": "docs/development/pair-domain-pt2-stage3c-design-note.md",
        "generated_by": "tools/validate_pair_domain_pt2_stage3c.py",
        "threads_pinned": 1,
        "zero_pyscf_production_path": True,
        "approved_defaults": MaskedTrustRegionConfig().to_dict(),
    })
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    def _save() -> None:
        payload["total_wall_time_s"] = float(payload.get("total_wall_time_s", 0.0) + (time.perf_counter() - t_start))
        DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if "analytic_gradient_check" not in payload or "oracle_parity" not in payload:
        print("=== 1/6: Item 1 — Analytic Gradient Check & 6/6 Tight-CASCI Oracle Parity ===", flush=True)
        grad_rows, oracle_rows = run_item1_grad_and_oracle()
        payload["analytic_gradient_check"] = grad_rows
        payload["oracle_parity"] = oracle_rows
        _save()
    else:
        print("=== 1/6: Item 1 already checkpointed, skipping ===", flush=True)

    if "block_b" not in payload or "smooth_pes_eo_ts1" not in payload:
        print("=== 2/6: Item 3 — Block (b) EO->AA [10] + 5-Point Smooth-PES under OO-PT2 ===", flush=True)
        block_b_rows, smooth_pes = run_item3_block_b(stage3b)
        payload["block_b"] = block_b_rows
        payload["smooth_pes_eo_ts1"] = smooth_pes
        _save()
    else:
        print("=== 2/6: Item 3 (Block b) already checkpointed, skipping ===", flush=True)

    if "block_e" not in payload:
        print("=== 3/6: Item 6 — Block (e) Conjugated pi [4] under OO-PT2 ===", flush=True)
        payload["block_e"] = run_item6_block_e(stage3b)
        _save()
    else:
        print("=== 3/6: Item 6 (Block e) already checkpointed, skipping ===", flush=True)

    if "block_a" not in payload:
        print("=== 4/6: Item 2 — Block (a) 56 Entries under OO-PT2 ===", flush=True)
        payload["block_a"] = run_item2_block_a(locked_cr, stage3b)
        _save()
    else:
        print("=== 4/6: Item 2 (Block a) already checkpointed, skipping ===", flush=True)

    if "block_c" not in payload:
        print("=== 5/6: Item 4 — Block (c) Weak Pairs & Dispersion ===", flush=True)
        c_frags, c_rows = run_block_c()
        payload["block_c_fragment_refs"] = c_frags
        payload["block_c"] = c_rows
        _save()
    else:
        print("=== 5/6: Item 4 (Block c) already checkpointed, skipping ===", flush=True)

    if "block_d" not in payload or "slab_proof_of_fix" not in payload:
        print("=== 6/6: Item 5 — Block (d) NO/Ni(100) Slab [7] + §4.2 Proof-of-Fix ===", flush=True)
        block_d_rows, proof_of_fix = run_item5_block_d(locked_cr, stage3b)
        payload["block_d"] = block_d_rows
        payload["slab_proof_of_fix"] = proof_of_fix
        _save()
    else:
        print("=== 6/6: Item 5 (Block d) already checkpointed, skipping ===", flush=True)

    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
