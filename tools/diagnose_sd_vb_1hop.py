"""Stage 4 (D2) Diagnostic: 1-Hop Semi-Delocalized VB (SD-VB) Price-vs-Tail-Weight Curve.

Diagnostic only — zero new solver code, zero default changes. Measures how much of
the Target 2 OO-CAS localization price is removed by expanding ``MaskedVB`` valence
masks by 1 hop (bonded neighbor atoms) under existing OO-MC-PDFT (``ftPBE`` primary)
and OO-PT2 (``pt2_max_ref_rise_ha = 0.05``), plus 2-hop on Block (b) DZ.

Generates ``data/diagnostics/sd_vb_1hop_diagnostic.json`` with ``THREADS=1`` pinned
and incremental checkpointing after every run. Frozen datasets are strictly read-only.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pin_single_thread_env() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


pin_single_thread_env()

from phatpsy.correlation_remainder import (
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_E_ORDER,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    _atomic_num,
    _build_block_e_system,
    _build_general_vb_setup,
    _recover_vb_convergence,
    _solve_subspace_lowest,
    build_sto6g_integrals,
)
from phatpsy.localized_vb import MaskedVB, pyscf_mean_field
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    build_molecular_grid,
    optimize_mc_pdft_orbitals,
)
from phatpsy.pair_domain_pt2_grad import optimize_pair_domain_pt2_orbitals
from phatpsy.schema import CalculationDeck
from tools.run_oo_mc_pdft_step_a import _build_no_tilted_s3_slab
from tools.validate_oo_mc_pdft_step_b import _mol_trust_cfg
from tools.validate_pair_domain_pt2 import _infer_groups_from_masks

LOCKED_STEP_B = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
LOCKED_STAGE3B = REPO_ROOT / "data/diagnostics/pair_domain_pt2_validation.json"
LOCKED_STAGE3C = REPO_ROOT / "data/diagnostics/pair_domain_pt2_stage3c_validation.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/diagnostics/sd_vb_1hop_diagnostic.json"

# Covalent radii in Bohr (Pyykko 2009) for supplemental connectivity
COV_RADII_BOHR: Dict[int, float] = {
    1: 0.60,
    6: 1.44,
    7: 1.34,
    8: 1.25,
    28: 2.34,
}


def build_bonded_adjacency(
    atom_z: Sequence[int],
    atom_xyz_bohr: Sequence[Sequence[float]],
    strict_masks: Sequence[np.ndarray],
    atom_of: np.ndarray,
    *,
    bond_scale: float = 1.30,
) -> Dict[int, Set[int]]:
    """Build undirected 1-hop bonded-neighbor adjacency from strict-mask co-membership + covalent radii."""
    n_at = len(atom_z)
    adj: Dict[int, Set[int]] = {i: set() for i in range(n_at)}

    # 1. Any pair of atoms sharing a strict bond-local orbital mask are neighbors
    for m in strict_masks:
        ats = sorted({int(atom_of[mu]) for mu in m})
        if 2 <= len(ats) <= 3:
            for i in ats:
                for j in ats:
                    if i != j:
                        adj[i].add(j)

    # 2. Geometric covalent bonds (catches ring closures & single bonds across active/inactive)
    coords = np.asarray(atom_xyz_bohr, dtype=float)
    for i in range(n_at):
        ri = COV_RADII_BOHR.get(int(atom_z[i]), 1.50)
        for j in range(i + 1, n_at):
            rj = COV_RADII_BOHR.get(int(atom_z[j]), 1.50)
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist <= bond_scale * (ri + rj):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def expand_masks_by_hops(
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    atom_of: np.ndarray,
    adj: Dict[int, Set[int]],
    n_hops: int,
    *,
    is_core_flags: Sequence[bool],
    ao_symmetry_filter: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Expand valence orbital masks by ``n_hops`` bonded neighbors; keep 1s cores strictly atomic."""
    if n_hops <= 0:
        return [np.asarray(m, dtype=int).copy() for m in strict_masks]

    expanded: List[np.ndarray] = []
    for p, m in enumerate(strict_masks):
        m_arr = np.asarray(m, dtype=int)
        if is_core_flags[p]:
            expanded.append(m_arr.copy())
            continue
        atoms_cur: Set[int] = {int(atom_of[mu]) for mu in m_arr}
        for _ in range(n_hops):
            nxt = set(atoms_cur)
            for a in atoms_cur:
                nxt.update(adj.get(a, set()))
            atoms_cur = nxt
        atom_mask = np.isin(atom_of, sorted(atoms_cur))
        if ao_symmetry_filter is not None:
            # Preserve sigma/pi parity of the strict orbital mask
            is_pi_orb = bool(np.all(ao_symmetry_filter[m_arr]))
            if is_pi_orb:
                idx = np.where(atom_mask & ao_symmetry_filter)[0]
            else:
                idx = np.where(atom_mask & (~ao_symmetry_filter))[0]
        else:
            idx = np.where(atom_mask)[0]
        # Always retain all strict AOs as a subset
        idx_union = np.unique(np.concatenate([m_arr, idx])).astype(int)
        expanded.append(idx_union)
    return expanded


def identify_core_orbitals(
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    atom_of: np.ndarray,
    atom_z: Sequence[int],
    n_core_override: Optional[int] = None,
) -> List[bool]:
    """Identify strictly atomic core orbitals (kept unexpanded in SD-VB)."""
    n_orb = len(strict_masks)
    if n_core_override is not None:
        return [i < n_core_override for i in range(n_orb)]
    flags = [False] * n_orb
    # Count expected 1s core shells per heavy atom (Z >= 3); first single-atom inactive on each heavy atom
    core_needed: Dict[int, int] = {ia: (1 if int(z) >= 3 and int(z) <= 10 else 0) for ia, z in enumerate(atom_z)}
    core_found: Dict[int, int] = {ia: 0 for ia in range(len(atom_z))}
    for p, (m, role) in enumerate(zip(strict_masks, roles)):
        if role != "inactive":
            continue
        ats = {int(atom_of[mu]) for mu in m}
        if len(ats) == 1:
            ia = next(iter(ats))
            if core_found[ia] < core_needed.get(ia, 0):
                flags[p] = True
                core_found[ia] += 1
    return flags


def compute_lowdin_tail_weights(
    S: np.ndarray,
    orbitals: Sequence[np.ndarray],
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    is_core_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Compute gauge-invariant Lowdin neighbor-atom tail weights outside each strict mask."""
    w, v = np.linalg.eigh(0.5 * (S + S.T))
    s_half = v @ np.diag(np.sqrt(np.maximum(w, 1.0e-14))) @ v.T

    val_tails: List[float] = []
    act_tails: List[float] = []
    per_orb: List[float] = []
    for p, (c, m_strict) in enumerate(zip(orbitals, strict_masks)):
        c_arr = np.asarray(c, dtype=float)
        nrm = math.sqrt(max(float(c_arr @ S @ c_arr), 1.0e-30))
        c_unit = c_arr / nrm
        low = s_half @ c_unit
        w_ao = low * low
        w_strict = float(np.sum(w_ao[np.asarray(m_strict, dtype=int)]))
        w_tail = max(0.0, min(1.0, 1.0 - w_strict))
        per_orb.append(w_tail)
        if not is_core_flags[p]:
            val_tails.append(w_tail)
            if roles[p] == "active":
                act_tails.append(w_tail)

    return {
        "mean_tail_weight_valence": float(np.mean(val_tails)) if val_tails else 0.0,
        "max_tail_weight_valence": float(np.max(val_tails)) if val_tails else 0.0,
        "mean_tail_weight_active": float(np.mean(act_tails)) if act_tails else 0.0,
        "max_tail_weight_active": float(np.max(act_tails)) if act_tails else 0.0,
        "passes_015_locality_budget": bool((float(np.mean(val_tails)) if val_tails else 0.0) <= 0.15),
    }


def compute_benzene_pi_symmetry_spread(
    S: np.ndarray,
    atom_of: np.ndarray,
    pi_orbs: Sequence[np.ndarray],
    n_carbons: int = 6,
) -> Dict[str, float]:
    """Measure Lowdin pi-population spread across the 6 benzene carbons (0.0 = exact D6h)."""
    w, v = np.linalg.eigh(0.5 * (S + S.T))
    s_half = v @ np.diag(np.sqrt(np.maximum(w, 1.0e-14))) @ v.T
    # Approximate equal-occupancy subspace projection density on the 6 active pi orbitals
    # Better: use exact orthonormalized subspace projector P_pi = C_pi (C_pi^T S C_pi)^{-1} C_pi^T
    C_pi = np.column_stack([np.asarray(c, dtype=float) for c in pi_orbs])
    G = C_pi.T @ S @ C_pi
    wg, vg = np.linalg.eigh(0.5 * (G + G.T))
    G_inv = vg @ np.diag(1.0 / np.maximum(wg, 1.0e-12)) @ vg.T
    D_sub = C_pi @ G_inv @ C_pi.T
    pop_ao = np.diag(s_half @ D_sub @ s_half)
    c_pops = [float(np.sum(pop_ao[atom_of == ia])) for ia in range(n_carbons)]
    return {
        "carbon_pi_subspace_pops": c_pops,
        "max_minus_min_carbon_pop": float(max(c_pops) - min(c_pops)),
    }


def _load_or_init_payload() -> Dict[str, Any]:
    if DEFAULT_OUTPUT.exists():
        payload = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload.update(
        {
            "schema_version": "1.0",
            "plan": "docs/development/dynamic-correlation-build-plan.md (Stage 4 / D2 1-hop SD-VB diagnostic)",
            "design_note": "docs/development/sd-bovb-ppp-reassessment-design-note.md",
            "generated_by": "tools/diagnose_sd_vb_1hop.py",
            "threads_pinned": 1,
            "defaults_unchanged": True,
            "primary_functional": "ftpbe",
            "pt2_guard_ha": 0.05,
            "slab_pt2_policy": (
                "OO-PT2 skipped on NO_mol_tilted_S3 SZ due to ~50 min single-run wall time; "
                "OO-MC-PDFT (ftPBE) is measured on the slab."
            ),
        }
    )
    payload.setdefault("block_b_oo_mc_pdft", [])
    payload.setdefault("block_b_oo_pt2", [])
    payload.setdefault("block_e_oo_mc_pdft", [])
    payload.setdefault("block_e_oo_pt2", [])
    payload.setdefault("block_d_slab_oo_mc_pdft", [])
    return payload


def _save_payload(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_block_b(
    payload: Dict[str, Any],
    step_b: Dict[str, Any],
    stage3b: Dict[str, Any],
    stage3c: Dict[str, Any],
) -> None:
    by_sb = {(r["path_point"], r["basis"]): r for r in step_b["block_b"]}
    by_3b = {(r["path_point"], r["basis"]): r for r in stage3b["block_b"]}
    by_3c = {(r["path_point"], r["basis"]): r for r in stage3c["block_b"]}

    done_mc = {(r["path_point"], r["basis"], r["mask_variant"]) for r in payload["block_b_oo_mc_pdft"]}
    done_pt2 = {(r["path_point"], r["basis"], r["mask_variant"]) for r in payload["block_b_oo_pt2"]}

    # 1. Reuse strict baselines verbatim
    for basis in ("DZ", "DZP"):
        for pt in BLOCK_B_ORDER:
            if (pt, basis, "strict") not in done_mc:
                rsb = by_sb[(pt, basis)]
                vb = rsb["oo_ftpbe_vb"]
                payload["block_b_oo_mc_pdft"].append(
                    {
                        "path_point": pt,
                        "basis": basis,
                        "mask_variant": "strict",
                        "n_hops": 0,
                        "reused_baseline": True,
                        "e_pdft_final_ha": float(vb["e_pdft_final_ha"]),
                        "e_unrelaxed_cas_ha": float(rsb["stage2b_ftpbe_cas_ha"]),
                        "e_oo_cas_ha": float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"]),
                        "delta_e_loc_vs_unrelaxed_cas_mha": float(rsb["delta_e_loc_vs_unrelaxed_cas_mha"]),
                        "delta_e_loc_vs_oo_cas_mha": float(rsb["delta_e_loc_vs_oo_cas_mha"]),
                        "oo_cas_price_reduction_pct": 0.0,
                        "tail_weights": {
                            "mean_tail_weight_valence": 0.0,
                            "max_tail_weight_valence": 0.0,
                            "mean_tail_weight_active": 0.0,
                            "max_tail_weight_active": 0.0,
                            "passes_015_locality_budget": True,
                        },
                        "drift_metrics": dict(vb["drift_metrics"]),
                        "stop_reason": str(vb["stop_reason"]),
                        "n_iter": int(vb["n_iter"]),
                        "grad_final_norm_l2": float(vb["grad_final_norm_l2"]),
                        "wall_time_s": float(vb["wall_time_s"]),
                    }
                )
                done_mc.add((pt, basis, "strict"))
                _save_payload(payload)

            if (pt, basis, "strict") not in done_pt2:
                r3c = by_3c[(pt, basis)]
                e_oo = float(r3c["e_oo_pt2_tot_ha"])
                e_cas = float(r3c["e_cas_pt2_tot_ha"])
                payload["block_b_oo_pt2"].append(
                    {
                        "path_point": pt,
                        "basis": basis,
                        "mask_variant": "strict",
                        "n_hops": 0,
                        "reused_baseline": True,
                        "e_oo_pt2_tot_ha": e_oo,
                        "e_cas_pt2_tot_ha": e_cas,
                        "delta_e_loc_vs_unrelaxed_cas_mha": float((e_oo - e_cas) * HARTREE_TO_MHA),
                        "delta_e_feedback_mha": float(r3c["delta_e_feedback_mha"]),
                        "delta_e_ref_mha": float(r3c["delta_e_ref_mha"]),
                        "tail_weights": {
                            "mean_tail_weight_valence": 0.0,
                            "max_tail_weight_valence": 0.0,
                            "mean_tail_weight_active": 0.0,
                            "max_tail_weight_active": 0.0,
                            "passes_015_locality_budget": True,
                        },
                        "drift_metrics": dict(r3c["drift_metrics"]),
                        "stop_reason": str(r3c["stop_reason"]),
                        "n_iter": int(r3c["n_iter"]),
                        "wall_time_s": float(r3c["wall_time_s"]),
                    }
                )
                done_pt2.add((pt, basis, "strict"))
                _save_payload(payload)

    # 2. Run 1-hop (DZ + DZP) and 2-hop (DZ OO-MC-PDFT only)
    for basis in ("DZ", "DZP"):
        variants = [("1hop", 1), ("2hop", 2)] if basis == "DZ" else [("1hop", 1)]
        for pt in BLOCK_B_ORDER:
            need_any = any((pt, basis, vn) not in done_mc for vn, _ in variants) or ((pt, basis, "1hop") not in done_pt2)
            if not need_any:
                continue

            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            atoms = list(deck.geometry)
            az = [int(_atomic_num(a)) for a in atoms]
            axyz = [[float(c) for c in a.xyz] for a in atoms]
            ints = build_sto6g_integrals(atoms, basis)
            roles, m_strict, nelec_act, x0_seed = _build_general_vb_setup(
                atoms, ints, "bond_local", "all_electron", 0, 0,
                vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
            )
            n_i = sum(1 for r in roles if r == "inactive")
            nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
            with contextlib.redirect_stdout(io.StringIO()):
                mf = pyscf_mean_field(ints, nelec_tot, "RHF")

            vb_strict = MaskedVB(ints, roles, m_strict, nelec_act)
            res_strict = vb_strict.optimize(vb_strict.pack(x0_seed), maxiter=600, gtol=1.0e-6)
            if not res_strict.success:
                res_strict = _recover_vb_convergence(
                    vb_strict, res_strict, ints=ints, roles=roles, m_bl_lp=m_strict,
                    nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=600, gtol=1.0e-6,
                )
            orbs_strict = vb_strict.orbitals(res_strict.x)
            e_vb_strict = float(res_strict.fun)

            atom_of = np.asarray(ints.atom_of, dtype=int)
            adj = build_bonded_adjacency(az, axyz, m_strict, atom_of)
            is_core = identify_core_orbitals(m_strict, roles, atom_of, az)
            grid = build_molecular_grid(az, axyz, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler")
            evaluator = STO6GAOEvaluator(ints.basis, n_prim=6)

            rsb = by_sb[(pt, basis)]
            e_unrel_cas_mc = float(rsb["stage2b_ftpbe_cas_ha"])
            e_oo_cas_mc = float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"])
            strict_oo_price = float(rsb["delta_e_loc_vs_oo_cas_mha"])
            e_cas_pt2 = float(by_3b[(pt, basis)]["tiers"]["tier_1"]["casscf"]["e_tot_ha"])

            for vn, nh in variants:
                need_mc = (pt, basis, vn) not in done_mc
                need_pt2 = (vn == "1hop") and ((pt, basis, vn) not in done_pt2)
                if not (need_mc or need_pt2):
                    continue

                m_exp = expand_masks_by_hops(m_strict, roles, atom_of, adj, nh, is_core_flags=is_core)
                vb_exp = MaskedVB(ints, roles, m_exp, nelec_act)
                res_exp = vb_exp.optimize(vb_exp.pack(orbs_strict), maxiter=600, gtol=1.0e-6)
                if not res_exp.success:
                    res_exp = _recover_vb_convergence(
                        vb_exp, res_exp, ints=ints, roles=roles, m_bl_lp=m_exp,
                        nelec_act=nelec_act, x0_seed=orbs_strict, mf=mf, maxiter=600, gtol=1.0e-6,
                    )
                tw_vb = compute_lowdin_tail_weights(ints.S, vb_exp.orbitals(res_exp.x), m_strict, roles, is_core)
                de_vb_mask = float((res_exp.fun - e_vb_strict) * HARTREE_TO_MHA)

                if need_mc:
                    oo_mc = optimize_mc_pdft_orbitals(
                        vb_exp, res_exp.x, functional="ftpbe",
                        evaluator=evaluator, grid=grid,
                        atom_z=az, atom_xyz=axyz,
                        trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                        ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                    )
                    tw_mc = compute_lowdin_tail_weights(ints.S, vb_exp.orbitals(oo_mc.x_opt), m_strict, roles, is_core)
                    loc_unrel = float((oo_mc.e_pdft_final_ha - e_unrel_cas_mc) * HARTREE_TO_MHA)
                    loc_oo = float((oo_mc.e_pdft_final_ha - e_oo_cas_mc) * HARTREE_TO_MHA)
                    red_pct = float(100.0 * (strict_oo_price - loc_oo) / strict_oo_price) if abs(strict_oo_price) > 1e-9 else 0.0
                    row_mc = {
                        "path_point": pt,
                        "basis": basis,
                        "mask_variant": vn,
                        "n_hops": nh,
                        "reused_baseline": False,
                        "e_vb_strict_ha": e_vb_strict,
                        "e_vb_expanded_ha": float(res_exp.fun),
                        "delta_e_vb_mask_relax_mha": de_vb_mask,
                        "tail_weights_vb_ref": tw_vb,
                        "e_pdft_final_ha": float(oo_mc.e_pdft_final_ha),
                        "e_unrelaxed_cas_ha": e_unrel_cas_mc,
                        "e_oo_cas_ha": e_oo_cas_mc,
                        "delta_e_loc_vs_unrelaxed_cas_mha": loc_unrel,
                        "delta_e_loc_vs_oo_cas_mha": loc_oo,
                        "oo_cas_price_reduction_pct": red_pct,
                        "tail_weights": tw_mc,
                        "drift_metrics": dict(oo_mc.drift_metrics),
                        "stop_reason": str(oo_mc.stop_reason),
                        "n_iter": int(oo_mc.n_iter),
                        "grad_final_norm_l2": float(oo_mc.grad_final_norm_l2),
                        "grad_final_norm_inf": float(oo_mc.grad_final_norm_inf),
                        "wall_time_s": float(oo_mc.wall_time_s),
                    }
                    payload["block_b_oo_mc_pdft"].append(row_mc)
                    done_mc.add((pt, basis, vn))
                    _save_payload(payload)
                    print(
                        f"  [b MC-PDFT] {pt:5s} {basis:3s} {vn:4s}: vs_unrel={loc_unrel:+6.2f}  "
                        f"vs_ooCAS={loc_oo:+6.2f} mHa ({red_pct:5.1f}% cut)  "
                        f"tail_mean={tw_mc['mean_tail_weight_valence']:.3f} max={tw_mc['max_tail_weight_valence']:.3f}  "
                        f"stop={oo_mc.stop_reason} ({oo_mc.n_iter}it, {oo_mc.wall_time_s:.1f}s)",
                        flush=True,
                    )

                if need_pt2:
                    p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_strict)
                    fb = optimize_pair_domain_pt2_orbitals(
                        vb_exp, res_exp.x, e_vb_expected_ha=float(res_exp.fun),
                        pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                        domain_tier="tier_1", domain_mode="fixed_path",
                        trust_config=MaskedTrustRegionConfig(max_ref_rise_ha=0.05),
                    )
                    tw_pt2 = compute_lowdin_tail_weights(ints.S, vb_exp.orbitals(fb["x_opt"]), m_strict, roles, is_core)
                    loc_pt2 = float((fb["e_tot_ha"] - e_cas_pt2) * HARTREE_TO_MHA)
                    row_pt2 = {
                        "path_point": pt,
                        "basis": basis,
                        "mask_variant": vn,
                        "n_hops": nh,
                        "reused_baseline": False,
                        "e_vb_expanded_ha": float(res_exp.fun),
                        "delta_e_vb_mask_relax_mha": de_vb_mask,
                        "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
                        "e_cas_pt2_tot_ha": e_cas_pt2,
                        "delta_e_loc_vs_unrelaxed_cas_mha": loc_pt2,
                        "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                        "delta_e_ref_mha": float(fb["delta_e_ref_mha"]),
                        "tail_weights": tw_pt2,
                        "drift_metrics": dict(fb["drift_metrics"]),
                        "stop_reason": str(fb["stop_reason"]),
                        "n_iter": int(fb["n_iter"]),
                        "grad_final_norm_l2": float(fb["grad_norm_l2"]),
                        "wall_time_s": float(fb["wall_time_s"]),
                    }
                    payload["block_b_oo_pt2"].append(row_pt2)
                    done_pt2.add((pt, basis, vn))
                    _save_payload(payload)
                    print(
                        f"  [b OO-PT2 ] {pt:5s} {basis:3s} {vn:4s}: vs_unrel={loc_pt2:+6.2f} mHa  "
                        f"dE_fb={fb['delta_e_feedback_mha']:+6.2f}  tail_mean={tw_pt2['mean_tail_weight_valence']:.3f}  "
                        f"stop={fb['stop_reason']} ({fb['n_iter']}it, {fb['wall_time_s']:.1f}s)",
                        flush=True,
                    )


def run_block_e(
    payload: Dict[str, Any],
    step_b: Dict[str, Any],
    stage3b: Dict[str, Any],
    stage3c: Dict[str, Any],
) -> None:
    by_sb = {(r["system"], r["basis"]): r for r in step_b["block_e"]}
    by_3b = {(r["system"], r["basis"]): r for r in stage3b["block_e"]}
    by_3c = {(r["system"], r["basis"]): r for r in stage3c["block_e"]}

    done_mc = {(r["system"], r["basis"], r["mask_variant"]) for r in payload["block_e_oo_mc_pdft"]}
    done_pt2 = {(r["system"], r["basis"], r["mask_variant"]) for r in payload["block_e_oo_pt2"]}

    for sys_name in BLOCK_E_ORDER:
        basis = "DZ"
        if (sys_name, basis, "strict") not in done_mc:
            rsb = by_sb[(sys_name, basis)]
            vb = rsb["oo_ftpbe_vb"]
            payload["block_e_oo_mc_pdft"].append(
                {
                    "system": sys_name,
                    "basis": basis,
                    "mask_variant": "strict",
                    "n_hops": 0,
                    "reused_baseline": True,
                    "e_pdft_final_ha": float(vb["e_pdft_final_ha"]),
                    "e_unrelaxed_cas_ha": float(rsb["stage2b_ftpbe_cas_ha"]),
                    "e_oo_cas_ha": float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"]),
                    "delta_e_loc_vs_unrelaxed_cas_mha": float(rsb["delta_e_loc_vs_unrelaxed_cas_mha"]),
                    "delta_e_loc_vs_oo_cas_mha": float(rsb["delta_e_loc_vs_oo_cas_mha"]),
                    "oo_cas_price_reduction_pct": 0.0,
                    "tail_weights": {
                        "mean_tail_weight_valence": 0.0,
                        "max_tail_weight_valence": 0.0,
                        "mean_tail_weight_active": 0.0,
                        "max_tail_weight_active": 0.0,
                        "passes_015_locality_budget": True,
                    },
                    "drift_metrics": dict(vb["drift_metrics"]),
                    "stop_reason": str(vb["stop_reason"]),
                    "n_iter": int(vb["n_iter"]),
                    "grad_final_norm_l2": float(vb["grad_final_norm_l2"]),
                    "wall_time_s": float(vb["wall_time_s"]),
                }
            )
            done_mc.add((sys_name, basis, "strict"))
            _save_payload(payload)

        if (sys_name, basis, "strict") not in done_pt2:
            r3c = by_3c[(sys_name, basis)]
            e_oo = float(r3c["e_oo_pt2_tot_ha"])
            e_cas = float(r3c["e_cas_pt2_tot_ha"])
            payload["block_e_oo_pt2"].append(
                {
                    "system": sys_name,
                    "basis": basis,
                    "mask_variant": "strict",
                    "n_hops": 0,
                    "reused_baseline": True,
                    "e_oo_pt2_tot_ha": e_oo,
                    "e_cas_pt2_tot_ha": e_cas,
                    "delta_e_loc_vs_unrelaxed_cas_mha": float((e_oo - e_cas) * HARTREE_TO_MHA),
                    "delta_e_feedback_mha": float(r3c["delta_e_feedback_mha"]),
                    "tail_weights": {
                        "mean_tail_weight_valence": 0.0,
                        "max_tail_weight_valence": 0.0,
                        "mean_tail_weight_active": 0.0,
                        "max_tail_weight_active": 0.0,
                        "passes_015_locality_budget": True,
                    },
                    "drift_metrics": dict(r3c["drift_metrics"]),
                    "stop_reason": str(r3c["stop_reason"]),
                    "n_iter": int(r3c["n_iter"]),
                    "wall_time_s": float(r3c["wall_time_s"]),
                }
            )
            done_pt2.add((sys_name, basis, "strict"))
            _save_payload(payload)

        need_mc = (sys_name, basis, "1hop") not in done_mc
        need_pt2 = (sys_name, basis, "1hop") not in done_pt2
        if not (need_mc or need_pt2):
            continue

        atoms, core_g, sigma_g, pi_g = _build_block_e_system(sys_name)
        az = [int(_atomic_num(a)) for a in atoms]
        axyz = [[float(c) for c in a.xyz] for a in atoms]
        ints = build_sto6g_integrals(atoms, basis)
        atom_of = np.asarray(ints.atom_of, dtype=int)
        id_to_ia = {a.id: ia for ia, a in enumerate(atoms)}
        is_pi_ao = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis], dtype=bool)
        n_i = len(core_g) + len(sigma_g)
        n_a = 2 * len(pi_g)
        nelec_act = (len(pi_g), len(pi_g))
        roles = ["inactive"] * n_i + ["active"] * n_a
        with contextlib.redirect_stdout(io.StringIO()):
            mf = pyscf_mean_field(ints, (n_i + nelec_act[0], n_i + nelec_act[1]), "RHF")
        F_hf = np.asarray(mf.get_fock(), dtype=float)

        m_strict: List[np.ndarray] = []
        x0_seed: List[np.ndarray] = []
        cores_by_id: Dict[str, np.ndarray] = {}
        for grp in core_g:
            ia = id_to_ia[grp[0]]
            idx_s = np.where((atom_of == ia) & (~is_pi_ao))[0]
            v = _solve_subspace_lowest(F_hf, ints.S, idx_s, 1)[0]
            m_strict.append(idx_s); x0_seed.append(v); cores_by_id[grp[0]] = v
        for grp in sigma_g:
            ias = [id_to_ia[aid] for aid in grp]
            idx_s = np.where(np.isin(atom_of, ias) & (~is_pi_ao))[0]
            cs = [cores_by_id[aid] for aid in grp if aid in cores_by_id]
            P_c = np.column_stack(cs) if cs else None
            v = _solve_subspace_lowest(F_hf, ints.S, idx_s, 1, project_out=P_c)[0]
            m_strict.append(idx_s); x0_seed.append(v)
        for grp in pi_g:
            ias = [id_to_ia[aid] for aid in grp]
            idx_p = np.where(np.isin(atom_of, ias) & is_pi_ao)[0]
            for v in _solve_subspace_lowest(F_hf, ints.S, idx_p, 2):
                m_strict.append(idx_p.copy()); x0_seed.append(v)

        vb_strict = MaskedVB(ints, roles, m_strict, nelec_act)
        res_strict = vb_strict.optimize(vb_strict.pack(x0_seed), maxiter=600, gtol=1.0e-6)
        orbs_strict = vb_strict.orbitals(res_strict.x)
        e_vb_strict = float(res_strict.fun)

        adj = build_bonded_adjacency(az, axyz, m_strict, atom_of)
        is_core = identify_core_orbitals(m_strict, roles, atom_of, az, n_core_override=len(core_g))
        m_1hop = expand_masks_by_hops(
            m_strict, roles, atom_of, adj, 1, is_core_flags=is_core, ao_symmetry_filter=is_pi_ao,
        )
        vb_1hop = MaskedVB(ints, roles, m_1hop, nelec_act)
        res_1hop = vb_1hop.optimize(vb_1hop.pack(orbs_strict), maxiter=600, gtol=1.0e-6)
        if not res_1hop.success:
            res_1hop = _recover_vb_convergence(
                vb_1hop, res_1hop, ints=ints, roles=roles, m_bl_lp=m_1hop,
                nelec_act=nelec_act, x0_seed=orbs_strict, mf=mf, maxiter=600, gtol=1.0e-6,
            )
        tw_vb = compute_lowdin_tail_weights(ints.S, vb_1hop.orbitals(res_1hop.x), m_strict, roles, is_core)
        de_vb_mask = float((res_1hop.fun - e_vb_strict) * HARTREE_TO_MHA)

        rsb = by_sb[(sys_name, basis)]
        e_unrel_cas_mc = float(rsb["stage2b_ftpbe_cas_ha"])
        e_oo_cas_mc = float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"])
        strict_oo_price = float(rsb["delta_e_loc_vs_oo_cas_mha"])
        e_cas_pt2 = float(by_3b[(sys_name, basis)]["tiers"]["tier_1"]["casscf"]["e_tot_ha"])

        if need_mc:
            grid = build_molecular_grid(az, axyz, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler")
            evaluator = STO6GAOEvaluator(ints.basis, n_prim=6)
            oo_mc = optimize_mc_pdft_orbitals(
                vb_1hop, res_1hop.x, functional="ftpbe",
                evaluator=evaluator, grid=grid,
                atom_z=az, atom_xyz=axyz,
                trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
            )
            orbs_mc = vb_1hop.orbitals(oo_mc.x_opt)
            tw_mc = compute_lowdin_tail_weights(ints.S, orbs_mc, m_strict, roles, is_core)
            loc_unrel = float((oo_mc.e_pdft_final_ha - e_unrel_cas_mc) * HARTREE_TO_MHA)
            loc_oo = float((oo_mc.e_pdft_final_ha - e_oo_cas_mc) * HARTREE_TO_MHA)
            red_pct = float(100.0 * (strict_oo_price - loc_oo) / strict_oo_price) if abs(strict_oo_price) > 1e-9 else 0.0
            row_mc: Dict[str, Any] = {
                "system": sys_name,
                "basis": basis,
                "mask_variant": "1hop",
                "n_hops": 1,
                "reused_baseline": False,
                "e_vb_strict_ha": e_vb_strict,
                "e_vb_expanded_ha": float(res_1hop.fun),
                "delta_e_vb_mask_relax_mha": de_vb_mask,
                "tail_weights_vb_ref": tw_vb,
                "e_pdft_final_ha": float(oo_mc.e_pdft_final_ha),
                "e_unrelaxed_cas_ha": e_unrel_cas_mc,
                "e_oo_cas_ha": e_oo_cas_mc,
                "delta_e_loc_vs_unrelaxed_cas_mha": loc_unrel,
                "delta_e_loc_vs_oo_cas_mha": loc_oo,
                "oo_cas_price_reduction_pct": red_pct,
                "tail_weights": tw_mc,
                "drift_metrics": dict(oo_mc.drift_metrics),
                "stop_reason": str(oo_mc.stop_reason),
                "n_iter": int(oo_mc.n_iter),
                "grad_final_norm_l2": float(oo_mc.grad_final_norm_l2),
                "grad_final_norm_inf": float(oo_mc.grad_final_norm_inf),
                "wall_time_s": float(oo_mc.wall_time_s),
            }
            if sys_name == "benzene":
                row_mc["pi_symmetry_check"] = compute_benzene_pi_symmetry_spread(
                    ints.S, atom_of, [orbs_mc[p] for p, r in enumerate(roles) if r == "active"], n_carbons=6,
                )
            payload["block_e_oo_mc_pdft"].append(row_mc)
            done_mc.add((sys_name, basis, "1hop"))
            _save_payload(payload)
            print(
                f"  [e MC-PDFT] {sys_name:10s} DZ 1hop: vs_unrel={loc_unrel:+6.2f}  "
                f"vs_ooCAS={loc_oo:+6.2f} mHa ({red_pct:5.1f}% cut)  "
                f"tail_val={tw_mc['mean_tail_weight_valence']:.3f} tail_act={tw_mc['mean_tail_weight_active']:.3f}  "
                f"stop={oo_mc.stop_reason} ({oo_mc.n_iter}it, {oo_mc.wall_time_s:.1f}s)",
                flush=True,
            )

        if need_pt2:
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_strict)
            fb = optimize_pair_domain_pt2_orbitals(
                vb_1hop, res_1hop.x, e_vb_expected_ha=float(res_1hop.fun),
                pair_of_inact=p_in, pair_of_act=p_ac, pair_labels=p_lbls, group_atoms=g_at,
                domain_tier="tier_1", domain_mode="fixed_path",
                trust_config=MaskedTrustRegionConfig(max_ref_rise_ha=0.05),
            )
            tw_pt2 = compute_lowdin_tail_weights(ints.S, vb_1hop.orbitals(fb["x_opt"]), m_strict, roles, is_core)
            loc_pt2 = float((fb["e_tot_ha"] - e_cas_pt2) * HARTREE_TO_MHA)
            payload["block_e_oo_pt2"].append(
                {
                    "system": sys_name,
                    "basis": basis,
                    "mask_variant": "1hop",
                    "n_hops": 1,
                    "reused_baseline": False,
                    "e_vb_expanded_ha": float(res_1hop.fun),
                    "delta_e_vb_mask_relax_mha": de_vb_mask,
                    "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
                    "e_cas_pt2_tot_ha": e_cas_pt2,
                    "delta_e_loc_vs_unrelaxed_cas_mha": loc_pt2,
                    "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                    "delta_e_ref_mha": float(fb["delta_e_ref_mha"]),
                    "tail_weights": tw_pt2,
                    "drift_metrics": dict(fb["drift_metrics"]),
                    "stop_reason": str(fb["stop_reason"]),
                    "n_iter": int(fb["n_iter"]),
                    "grad_final_norm_l2": float(fb["grad_norm_l2"]),
                    "wall_time_s": float(fb["wall_time_s"]),
                }
            )
            done_pt2.add((sys_name, basis, "1hop"))
            _save_payload(payload)
            print(
                f"  [e OO-PT2 ] {sys_name:10s} DZ 1hop: vs_unrel={loc_pt2:+6.2f} mHa  "
                f"dE_fb={fb['delta_e_feedback_mha']:+6.2f}  tail_act={tw_pt2['mean_tail_weight_active']:.3f}  "
                f"stop={fb['stop_reason']} ({fb['n_iter']}it, {fb['wall_time_s']:.1f}s)",
                flush=True,
            )


def run_slab(payload: Dict[str, Any], step_b: Dict[str, Any]) -> None:
    done = {r["mask_variant"] for r in payload["block_d_slab_oo_mc_pdft"]}
    sb_d = step_b["block_d_slab"]
    if "strict" not in done:
        vb = sb_d["oo_ftpbe_vb"]
        payload["block_d_slab_oo_mc_pdft"].append(
            {
                "slab_system": "NO_mol_tilted_S3",
                "basis": "SZ",
                "mask_variant": "strict",
                "n_hops": 0,
                "reused_baseline": True,
                "e_pdft_final_ha": float(vb["e_pdft_final_ha"]),
                "e_unrelaxed_cas_ha": float(sb_d["stage2b_ftpbe_cas_ha"]),
                "delta_e_loc_vs_unrelaxed_cas_mha": float(sb_d["delta_e_loc_vs_unrelaxed_cas_mha"]),
                "tail_weights": {
                    "mean_tail_weight_valence": 0.0,
                    "max_tail_weight_valence": 0.0,
                    "mean_tail_weight_active": 0.0,
                    "max_tail_weight_active": 0.0,
                    "passes_015_locality_budget": True,
                },
                "drift_metrics": dict(vb["drift_metrics"]),
                "stop_reason": str(vb["stop_reason"]),
                "n_iter": int(vb["n_iter"]),
                "grad_final_norm_l2": float(vb["grad_final_norm_l2"]),
                "mean_iter_wall_s": float(sb_d["mean_iter_wall_s"]),
                "wall_time_s": float(vb["wall_time_s"]),
            }
        )
        done.add("strict")
        _save_payload(payload)

    if "1hop" in done:
        return

    slab_info = _build_no_tilted_s3_slab(grid_level=4)
    vb_strict = slab_info["model"]
    x_strict = slab_info["x_opt"]
    ints = vb_strict.ints
    roles = list(vb_strict.roles)
    m_strict = [np.asarray(m, dtype=int).copy() for m in vb_strict.masks]
    orbs_strict = vb_strict.orbitals(x_strict)
    e_vb_strict = float(vb_strict.energy(x_strict))

    atom_of = np.asarray(ints.atom_of, dtype=int)
    n_at = int(np.max(atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    atom_z = [28] * 4 + [7, 8]
    for ao_i, a_i in enumerate(atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
    adj = build_bonded_adjacency(atom_z, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
    # All embedded slab active-region orbitals are valence (cores are in C_env_all)
    is_core = [False] * len(roles)
    m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)

    vb_1hop = MaskedVB(ints, roles, m_1hop, vb_strict.nelec_act)
    res_1hop = vb_1hop.optimize(vb_1hop.pack(orbs_strict), maxiter=350, gtol=1.0e-6)
    tw_vb = compute_lowdin_tail_weights(ints.S, vb_1hop.orbitals(res_1hop.x), m_strict, roles, is_core)
    de_vb_mask = float((res_1hop.fun - e_vb_strict) * HARTREE_TO_MHA)

    slab_cfg = MaskedTrustRegionConfig(
        max_iter=15,
        etol=1.0e-6,
        gtol=1.0e-4,
        ttol=1.0e-4,
        trust_radius=0.10,
        trust_radius_max=0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.50,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.70,
        use_diag_precond=True,
        diag_hess_floor=0.10,
        use_lbfgs=True,
        lbfgs_memory=8,
    )
    oo_slab = optimize_mc_pdft_orbitals(
        vb_1hop,
        res_1hop.x,
        functional="ftpbe",
        slab_ctx=slab_info["slab_ctx"],
        trust_config=slab_cfg,
        is_slab=True,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        r2_cutoff_exp=50.0,
    )
    tw_mc = compute_lowdin_tail_weights(ints.S, vb_1hop.orbitals(oo_slab.x_opt), m_strict, roles, is_core)
    cas2b_d = float(sb_d["stage2b_ftpbe_cas_ha"])
    loc_unrel = float((oo_slab.e_pdft_final_ha - cas2b_d) * HARTREE_TO_MHA)
    mean_iter_s = (
        float(sum(h.get("iter_wall_time_s", 0.0) for h in oo_slab.history) / max(len(oo_slab.history), 1))
        if oo_slab.history
        else float(oo_slab.wall_time_s)
    )
    payload["block_d_slab_oo_mc_pdft"].append(
        {
            "slab_system": "NO_mol_tilted_S3",
            "basis": "SZ",
            "mask_variant": "1hop",
            "n_hops": 1,
            "reused_baseline": False,
            "e_vb_strict_ha": e_vb_strict,
            "e_vb_expanded_ha": float(res_1hop.fun),
            "delta_e_vb_mask_relax_mha": de_vb_mask,
            "tail_weights_vb_ref": tw_vb,
            "e_pdft_final_ha": float(oo_slab.e_pdft_final_ha),
            "e_unrelaxed_cas_ha": cas2b_d,
            "delta_e_loc_vs_unrelaxed_cas_mha": loc_unrel,
            "tail_weights": tw_mc,
            "drift_metrics": dict(oo_slab.drift_metrics),
            "stop_reason": str(oo_slab.stop_reason),
            "n_iter": int(oo_slab.n_iter),
            "grad_final_norm_l2": float(oo_slab.grad_final_norm_l2),
            "grad_final_norm_inf": float(oo_slab.grad_final_norm_inf),
            "mean_iter_wall_s": mean_iter_s,
            "wall_time_s": float(oo_slab.wall_time_s),
        }
    )
    _save_payload(payload)
    print(
        f"  [d MC-PDFT] NO_mol_tilted_S3 SZ 1hop: vs_unrel={loc_unrel:+6.2f} mHa  "
        f"dE_vb_mask={de_vb_mask:+6.2f}  tail_val={tw_mc['mean_tail_weight_valence']:.3f} "
        f"max={tw_mc['max_tail_weight_valence']:.3f}  mean_iter={mean_iter_s:.1f}s  "
        f"stop={oo_slab.stop_reason} ({oo_slab.n_iter}it)",
        flush=True,
    )


def _compute_summaries(payload: Dict[str, Any]) -> Dict[str, Any]:
    by_mc = {(r["path_point"], r["basis"], r["mask_variant"]): r for r in payload["block_b_oo_mc_pdft"]}
    by_pt2 = {(r["path_point"], r["basis"], r["mask_variant"]): r for r in payload["block_b_oo_pt2"]}
    mc_barriers: Dict[str, Dict[str, Any]] = {}
    pt2_barriers: Dict[str, Dict[str, Any]] = {}

    for basis in ("DZ", "DZP"):
        mc_barriers[basis] = {}
        variants = ("strict", "1hop", "2hop") if basis == "DZ" else ("strict", "1hop")
        for vn in variants:
            eo = by_mc.get(("EO", basis, vn))
            ts1 = by_mc.get(("TS1", basis, vn))
            if eo and ts1:
                b_vb = (ts1["e_pdft_final_ha"] - eo["e_pdft_final_ha"]) * HARTREE_TO_KCAL
                b_unrel = (ts1["e_unrelaxed_cas_ha"] - eo["e_unrelaxed_cas_ha"]) * HARTREE_TO_KCAL
                b_oo_cas = (ts1["e_oo_cas_ha"] - eo["e_oo_cas_ha"]) * HARTREE_TO_KCAL
                mc_barriers[basis][vn] = {
                    "barrier_oo_vb_kcal": float(b_vb),
                    "barrier_unrelaxed_cas_kcal": float(b_unrel),
                    "barrier_oo_cas_kcal": float(b_oo_cas),
                    "gap_vs_unrelaxed_cas_kcal": float(b_vb - b_unrel),
                    "gap_vs_oo_cas_kcal": float(b_vb - b_oo_cas),
                    "passes_2kcal_vs_oo_cas": bool(abs(b_vb - b_oo_cas) < 2.0),
                }

        pt2_barriers[basis] = {}
        for vn in ("strict", "1hop"):
            eo = by_pt2.get(("EO", basis, vn))
            ts1 = by_pt2.get(("TS1", basis, vn))
            if eo and ts1:
                b_vb = (ts1["e_oo_pt2_tot_ha"] - eo["e_oo_pt2_tot_ha"]) * HARTREE_TO_KCAL
                b_cas = (ts1["e_cas_pt2_tot_ha"] - eo["e_cas_pt2_tot_ha"]) * HARTREE_TO_KCAL
                pt2_barriers[basis][vn] = {
                    "barrier_oo_pt2_kcal": float(b_vb),
                    "barrier_cas_pt2_kcal": float(b_cas),
                    "gap_vs_unrelaxed_cas_kcal": float(b_vb - b_cas),
                    "passes_2kcal_bar": bool(abs(b_vb - b_cas) < 2.0),
                }

    # Aggregate 1-hop price reduction & tail weights on Block (b)
    b1 = [r for r in payload["block_b_oo_mc_pdft"] if r["mask_variant"] == "1hop"]
    mean_red_pct = float(np.mean([r["oo_cas_price_reduction_pct"] for r in b1])) if b1 else 0.0
    mean_tail_b = float(np.mean([r["tail_weights"]["mean_tail_weight_valence"] for r in b1])) if b1 else 0.0
    max_tail_b = float(np.max([r["tail_weights"]["max_tail_weight_valence"] for r in b1])) if b1 else 0.0

    return {
        "eo_to_ts1_barriers_oo_mc_pdft": mc_barriers,
        "eo_to_ts1_barriers_oo_pt2": pt2_barriers,
        "block_b_1hop_mean_oo_cas_price_reduction_pct": mean_red_pct,
        "block_b_1hop_mean_tail_weight_valence": mean_tail_b,
        "block_b_1hop_max_tail_weight_valence": max_tail_b,
        "block_b_1hop_passes_015_locality_budget": bool(mean_tail_b <= 0.15),
    }


def main() -> None:
    pin_single_thread_env()
    t0 = time.perf_counter()
    step_b = json.loads(LOCKED_STEP_B.read_text(encoding="utf-8"))
    stage3b = json.loads(LOCKED_STAGE3B.read_text(encoding="utf-8"))
    stage3c = json.loads(LOCKED_STAGE3C.read_text(encoding="utf-8"))
    payload = _load_or_init_payload()

    print("=== 1/3: Block (b) EO->AA (DZ 1hop+2hop, DZP 1hop; OO-MC-PDFT + OO-PT2) ===", flush=True)
    run_block_b(payload, step_b, stage3b, stage3c)

    print("=== 2/3: Block (e) Butadiene & Benzene (DZ 1hop; OO-MC-PDFT + OO-PT2) ===", flush=True)
    run_block_e(payload, step_b, stage3b, stage3c)

    print("=== 3/3: Block (d) NO_mol_tilted_S3 (SZ 1hop; OO-MC-PDFT) ===", flush=True)
    run_slab(payload, step_b)

    payload["summary"] = _compute_summaries(payload)
    payload["total_wall_time_s"] = float(time.perf_counter() - t0)
    _save_payload(payload)
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
