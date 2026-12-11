"""Production Validation Runner for 1-Hop Mask Mode (``mask_hops``).

Exercises the production ``run_localized_vb(deck)`` and ``ControlConfig`` paths
with ``THREADS=1`` pinned, generating ``data/diagnostics/mask_hops_validation.json``:
  1. Block (b) ``EO -> TS1 -> BIRAD -> TS2 -> AA`` (``DZ`` + ``DZP``) under
     ``mc_pdft_functional='ftpbe'``, ``mc_pdft_optimize_orbitals=True``,
     ``mask_hops=None`` (verifying Ruling 1 automatic ``effective_mask_hops == 1``),
     comparing directly against ``sd_vb_1hop_diagnostic.json`` (PR #81) and
     ``oo_mc_pdft_step_b.json`` (PR #77).
  2. Strict-mode regression check on ``EO DZ`` (bare VB default ``mask_hops=0``
     and explicit ``mask_hops=0`` OO-MC-PDFT).
  3. Embedded slab ``NO_mol_tilted_S3`` (``SZ``, ``CAS(11,11)``) at ``mask_hops=1``
     with tail weights and wall time.

Frozen datasets are strictly read-only.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
)
from phatpsy.localized_vb import MaskedVB
from phatpsy.mask_expansion import (
    build_bonded_adjacency,
    compute_lowdin_tail_weights,
    expand_masks_by_hops,
    identify_core_orbitals,
)
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import optimize_mc_pdft_orbitals
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import run_localized_vb
from tools.run_oo_mc_pdft_step_a import _build_no_tilted_s3_slab

LOCKED_STEP_B = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
LOCKED_DIAG_1HOP = REPO_ROOT / "data/diagnostics/sd_vb_1hop_diagnostic.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/diagnostics/mask_hops_validation.json"


def _load_or_init() -> Dict[str, Any]:
    if DEFAULT_OUTPUT.exists():
        payload = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload.update(
        {
            "schema_version": "1.0",
            "generated_by": "tools/validate_mask_hops.py",
            "threads_pinned": 1,
            "primary_functional": "ftpbe",
            "grid_level": 4,
            "optimizer_defaults_note": (
                "Production run_localized_vb(deck) uses ControlConfig defaults "
                "(mc_pdft_opt_max_iter=60, trust_radius=0.10, max_ref_rise_ha=0.25, "
                "max_orb_rotation_rad=0.50, use_diag_precond=True, use_lbfgs=True) with "
                "mask_hops=None auto-resolving to 1 for mc_pdft_optimize_orbitals=True; "
                "grid_level=4 matches Step B and PR #81 for apples-to-apples OO-CAS comparison."
            ),
        }
    )
    payload.setdefault("block_b_mask_hops_1", [])
    return payload


def _save(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_block_b_production(payload: Dict[str, Any], step_b: Dict[str, Any], diag_1hop: Dict[str, Any]) -> None:
    by_sb = {(r["path_point"], r["basis"]): r for r in step_b["block_b"]}
    by_d1 = {
        (r["path_point"], r["basis"]): r
        for r in diag_1hop["block_b_oo_mc_pdft"]
        if r["mask_variant"] == "1hop"
    }
    done = {(r["path_point"], r["basis"]) for r in payload["block_b_mask_hops_1"]}

    for basis in ("DZ", "DZP"):
        for pt in BLOCK_B_ORDER:
            if (pt, basis) in done:
                continue
            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            for a in deck.geometry:
                a.basis = basis
            deck.control.default_basis = basis
            deck.control.integral_backend = "sto_ng"
            deck.control.sto_ng_primitives = 6
            deck.control.core_embedding = "all_electron"
            deck.control.mc_pdft_functional = "ftpbe"
            deck.control.mc_pdft_optimize_orbitals = True
            deck.control.mc_pdft_grid_level = 4
            deck.control.mask_hops = None  # Ruling 1: auto -> 1 for OO-MC-PDFT
            assert deck.control.effective_mask_hops == 1

            t0 = time.perf_counter()
            state = run_localized_vb(deck, quiet=True)
            wall = time.perf_counter() - t0

            mp = state["mc_pdft"]
            oo = mp["orbital_optimization"]
            tw = state["tail_weights"]
            rsb = by_sb[(pt, basis)]
            rd1 = by_d1[(pt, basis)]
            e_oo_vb = float(mp["energy_ha"])
            e_unrel_cas = float(rsb["stage2b_ftpbe_cas_ha"])
            e_oo_cas = float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"])
            strict_price = float(rsb["delta_e_loc_vs_oo_cas_mha"])
            loc_oo = (e_oo_vb - e_oo_cas) * HARTREE_TO_MHA
            cut_pct = 100.0 * (strict_price - loc_oo) / strict_price

            row = {
                "path_point": pt,
                "basis": basis,
                "mask_hops_input": None,
                "mask_hops_effective": int(state["mask_hops"]),
                "e_pdft_final_ha": e_oo_vb,
                "e_unrelaxed_cas_ha": e_unrel_cas,
                "e_oo_cas_ha": e_oo_cas,
                "delta_e_loc_vs_unrelaxed_cas_mha": float((e_oo_vb - e_unrel_cas) * HARTREE_TO_MHA),
                "delta_e_loc_vs_oo_cas_mha": float(loc_oo),
                "oo_cas_price_reduction_pct": float(cut_pct),
                "diff_vs_pr81_diag_mha": float((e_oo_vb - float(rd1["e_pdft_final_ha"])) * HARTREE_TO_MHA),
                "tail_weights": tw,
                "stop_reason": str(oo["stop_reason"]),
                "n_iter": int(oo["n_iter"]),
                "grad_final_norm_l2": float(oo["grad_final_norm_l2"]),
                "wall_time_s": float(wall),
            }
            payload["block_b_mask_hops_1"].append(row)
            done.add((pt, basis))
            _save(payload)
            print(
                f"  [b prod] {pt:5s} {basis:3s}: vs_ooCAS={loc_oo:+6.2f} mHa ({cut_pct:5.1f}% cut, "
                f"d_PR81={row['diff_vs_pr81_diag_mha']:+.3f})  "
                f"tail_val={tw['mean_tail_weight_valence']:.3f} act={tw['mean_tail_weight_active']:.3f}  "
                f"warn={tw['conjugated_pi_delocalization_warning']}  ({wall:.1f}s)",
                flush=True,
            )


def run_strict_regression(payload: Dict[str, Any], step_b: Dict[str, Any]) -> None:
    if "strict_regression_eo_dz" in payload:
        return
    spec = BLOCK_B_SPECS["EO"]
    deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
    deck.ensure_atom_ids()
    for a in deck.geometry:
        a.basis = "DZ"
    deck.control.default_basis = "DZ"
    deck.control.integral_backend = "sto_ng"
    deck.control.sto_ng_primitives = 6
    deck.control.core_embedding = "all_electron"
    deck.control.mc_pdft_functional = "ftpbe"
    deck.control.mc_pdft_optimize_orbitals = True
    deck.control.mc_pdft_grid_level = 4
    deck.control.mask_hops = 0  # Explicit strict opt-out
    assert deck.control.effective_mask_hops == 0

    state = run_localized_vb(deck, quiet=True)
    rsb = [r for r in step_b["block_b"] if r["path_point"] == "EO" and r["basis"] == "DZ"][0]
    e_strict = float(state["mc_pdft"]["energy_ha"])
    e_step_b = float(rsb["oo_ftpbe_vb"]["e_pdft_final_ha"])
    payload["strict_regression_eo_dz"] = {
        "mask_hops_effective": int(state["mask_hops"]),
        "has_tail_weights": "tail_weights" in state,
        "e_pdft_strict_ha": e_strict,
        "e_pdft_step_b_ha": e_step_b,
        "abs_diff_ha": float(abs(e_strict - e_step_b)),
    }
    _save(payload)
    print(f"  [strict reg] EO DZ mask_hops=0 vs Step B: diff={abs(e_strict - e_step_b):.2e} Ha", flush=True)


def run_slab_1hop(payload: Dict[str, Any], step_b: Dict[str, Any]) -> None:
    if "slab_no_tilted_s3_mask_hops_1" in payload:
        return
    slab_info = _build_no_tilted_s3_slab(grid_level=4)
    vb_strict = slab_info["model"]
    x_strict = slab_info["x_opt"]
    ints = vb_strict.ints
    roles = list(vb_strict.roles)
    m_strict = [np.asarray(m, dtype=int).copy() for m in vb_strict.masks]
    orbs_strict = vb_strict.orbitals(x_strict)

    atom_of = np.asarray(ints.atom_of, dtype=int)
    n_at = int(np.max(atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    atom_z = [28] * 4 + [7, 8]
    for ao_i, a_i in enumerate(atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
    adj = build_bonded_adjacency(atom_z, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
    is_core = identify_core_orbitals(m_strict, roles, atom_of, atom_z, all_valence=True)
    m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)

    vb_1hop = MaskedVB(ints, roles, m_1hop, vb_strict.nelec_act)
    res_1hop = vb_1hop.optimize(vb_1hop.pack(orbs_strict), maxiter=350, gtol=1.0e-6)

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
    tw = compute_lowdin_tail_weights(ints.S, vb_1hop.orbitals(oo_slab.x_opt), m_strict, roles, is_core, mask_hops=1)
    cas2b_d = float(step_b["block_d_slab"]["stage2b_ftpbe_cas_ha"])
    mean_iter_s = (
        float(sum(h.get("iter_wall_time_s", 0.0) for h in oo_slab.history) / max(len(oo_slab.history), 1))
        if oo_slab.history
        else float(oo_slab.wall_time_s)
    )
    payload["slab_no_tilted_s3_mask_hops_1"] = {
        "slab_system": "NO_mol_tilted_S3",
        "basis": "SZ",
        "mask_hops_effective": 1,
        "e_pdft_final_ha": float(oo_slab.e_pdft_final_ha),
        "e_unrelaxed_cas_ha": cas2b_d,
        "delta_e_loc_vs_unrelaxed_cas_mha": float((oo_slab.e_pdft_final_ha - cas2b_d) * HARTREE_TO_MHA),
        "tail_weights": tw,
        "stop_reason": str(oo_slab.stop_reason),
        "n_iter": int(oo_slab.n_iter),
        "mean_iter_wall_s": mean_iter_s,
        "wall_time_s": float(oo_slab.wall_time_s),
    }
    _save(payload)
    print(
        f"  [slab 1hop] NO_mol_tilted_S3: vs_unrel={payload['slab_no_tilted_s3_mask_hops_1']['delta_e_loc_vs_unrelaxed_cas_mha']:+.2f} mHa  "
        f"tail_val={tw['mean_tail_weight_valence']:.3f} act={tw['mean_tail_weight_active']:.4f}  "
        f"mean_iter={mean_iter_s:.1f}s  ({oo_slab.wall_time_s:.1f}s)",
        flush=True,
    )


def _compute_barriers(payload: Dict[str, Any]) -> Dict[str, Any]:
    by_b = {(r["path_point"], r["basis"]): r for r in payload["block_b_mask_hops_1"]}
    barriers: Dict[str, Any] = {}
    for basis in ("DZ", "DZP"):
        eo = by_b.get(("EO", basis))
        ts1 = by_b.get(("TS1", basis))
        if eo and ts1:
            b_vb = (ts1["e_pdft_final_ha"] - eo["e_pdft_final_ha"]) * HARTREE_TO_KCAL
            b_oo_cas = (ts1["e_oo_cas_ha"] - eo["e_oo_cas_ha"]) * HARTREE_TO_KCAL
            barriers[basis] = {
                "barrier_oo_vb_kcal": float(b_vb),
                "barrier_oo_cas_kcal": float(b_oo_cas),
                "gap_vs_oo_cas_kcal": float(b_vb - b_oo_cas),
                "passes_2kcal_vs_oo_cas": bool(abs(b_vb - b_oo_cas) < 2.0),
            }
    return barriers


def main() -> None:
    pin_single_thread_env()
    t0 = time.perf_counter()
    step_b = json.loads(LOCKED_STEP_B.read_text(encoding="utf-8"))
    diag_1hop = json.loads(LOCKED_DIAG_1HOP.read_text(encoding="utf-8"))
    payload = _load_or_init()

    print("=== 1/3: Block (b) Production run_localized_vb (mask_hops=None -> 1, DZ & DZP) ===", flush=True)
    run_block_b_production(payload, step_b, diag_1hop)

    print("=== 2/3: Strict-Mode Regression (EO DZ mask_hops=0 vs Step B) ===", flush=True)
    run_strict_regression(payload, step_b)

    print("=== 3/3: Slab NO_mol_tilted_S3 SZ (mask_hops=1) ===", flush=True)
    run_slab_1hop(payload, step_b)

    payload["eo_to_ts1_barriers"] = _compute_barriers(payload)
    payload["total_wall_time_s"] = float(time.perf_counter() - t0)
    _save(payload)
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
