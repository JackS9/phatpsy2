"""Validation Driver for Dynamic-Correlation Energy Decomposition (EDA).

Generates ``data/diagnostics/eda_dynamic_correlation.json`` with ``THREADS=1``
pinned, validating exact sum rules (<= 1e-8 Ha), localization price lines,
(A)/(B) channel attribution with explicit unattributed remainders, 1-hop tail
weights, and cross-checks against committed Stage 3c, Step B, and PR #81 datasets:
  - EO DZ and TS1 DZ: bare_vb, oo_pt2_strict (g=0.05), oo_mc_pdft_strict, oo_mc_pdft_1hop
  - Slab NO_mol_tilted_S3 SZ: oo_mc_pdft_1hop (Option S1 ftPBE, grid_level=4)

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

from phatpsy.correlation_remainder import BLOCK_B_SPECS, HARTREE_TO_MHA
from phatpsy.energy_decomposition import decompose_corrected_vb_energy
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

LOCKED_BOVB = REPO_ROOT / "data/diagnostics/bovb_breathing_leg.json"
LOCKED_STEP_B = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
LOCKED_STAGE3C = REPO_ROOT / "data/diagnostics/pair_domain_pt2_stage3c_validation.json"
LOCKED_DIAG_1HOP = REPO_ROOT / "data/diagnostics/sd_vb_1hop_diagnostic.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/diagnostics/eda_dynamic_correlation.json"


def _load_or_init() -> Dict[str, Any]:
    if DEFAULT_OUTPUT.exists():
        payload = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload.update(
        {
            "schema_version": "1.0",
            "generated_by": "tools/validate_eda_dynamic_correlation.py",
            "threads_pinned": 1,
            "sum_rule_tol_ha": 1.0e-8,
        }
    )
    payload.setdefault("molecules", [])
    return payload


def _save(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_block_b_deck(pt: str, basis: str) -> CalculationDeck:
    spec = BLOCK_B_SPECS[pt]
    deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
    deck.ensure_atom_ids()
    for a in deck.geometry:
        a.basis = basis
    deck.control.default_basis = basis
    deck.control.integral_backend = "sto_ng"
    deck.control.sto_ng_primitives = 6
    deck.control.core_embedding = "all_electron"
    return deck


def run_molecules(
    payload: Dict[str, Any],
    bovb_ch: Dict[str, Dict[str, float]],
    step_b: Dict[str, Any],
    stage3c: Dict[str, Any],
    diag_1hop: Dict[str, Any],
) -> None:
    by_sb = {(r["path_point"], r["basis"]): r for r in step_b["block_b"]}
    by_3c = {(r["path_point"], r["basis"]): r for r in stage3c["block_b"]}
    by_d1 = {
        (r["path_point"], r["basis"]): r
        for r in diag_1hop["block_b_oo_mc_pdft"]
        if r["mask_variant"] == "1hop"
    }
    done = {(r["system"], r["basis"], r["mode"]) for r in payload["molecules"]}

    for pt in ("EO", "TS1"):
        basis = "DZ"
        rsb = by_sb[(pt, basis)]
        r3c = by_3c[(pt, basis)]
        rd1 = by_d1[(pt, basis)]
        rem_ch = bovb_ch.get(f"{pt}_{basis}")

        # 1. Bare VB
        if (pt, basis, "bare_vb") not in done:
            deck = _make_block_b_deck(pt, basis)
            state = run_localized_vb(deck, quiet=True)
            assert "energy_decomposition" not in state  # bare VB state untouched
            eda = decompose_corrected_vb_energy(
                state,
                atom_ids=[str(a.id) for a in deck.geometry],
                e_unrelaxed_cas_ha=float(rem_ch["e_casscf_ha"]) if rem_ch else None,
                remainder_channels=rem_ch,
                system_name=f"{pt} ({basis})",
            )
            payload["molecules"].append(
                {
                    "system": pt,
                    "basis": basis,
                    "mode": "bare_vb",
                    "decomposition": eda,
                    "ref_comparison": {
                        "committed_dataset": "data/diagnostics/bovb_breathing_leg.json",
                        "e_ref_committed_ha": float(rem_ch["e_vb_ha"]) if rem_ch else None,
                        "abs_diff_ha": abs(eda["sum_rule"]["total_ha"] - float(rem_ch["e_vb_ha"])) if rem_ch else None,
                    },
                }
            )
            done.add((pt, basis, "bare_vb"))
            _save(payload)
            print(f"  [mol] {pt:3s} DZ bare_vb         : E={eda['sum_rule']['total_ha']:.8f} res={eda['sum_rule']['residual_ha']:.2e}", flush=True)

        # 2. OO-PT2 strict guard 0.05
        if (pt, basis, "oo_pt2_strict") not in done:
            deck = _make_block_b_deck(pt, basis)
            deck.control.pt2_method = "pair_domain_pt2"
            deck.control.pt2_orbital_feedback = True
            deck.control.pt2_max_ref_rise_ha = 0.05
            deck.control.mask_hops = 0
            state = run_localized_vb(deck, quiet=True)
            eda = decompose_corrected_vb_energy(
                state,
                atom_ids=[str(a.id) for a in deck.geometry],
                e_unrelaxed_cas_ha=float(r3c["e_cas_pt2_tot_ha"]),
                remainder_channels=rem_ch,
                system_name=f"{pt} ({basis})",
            )
            e_3c = float(r3c["e_oo_pt2_tot_ha"])
            payload["molecules"].append(
                {
                    "system": pt,
                    "basis": basis,
                    "mode": "oo_pt2_strict",
                    "decomposition": eda,
                    "ref_comparison": {
                        "committed_dataset": "data/diagnostics/pair_domain_pt2_stage3c_validation.json",
                        "e_ref_committed_ha": e_3c,
                        "abs_diff_ha": float(abs(eda["sum_rule"]["total_ha"] - e_3c)),
                    },
                }
            )
            done.add((pt, basis, "oo_pt2_strict"))
            _save(payload)
            print(
                f"  [mol] {pt:3s} DZ oo_pt2_strict   : E={eda['sum_rule']['total_ha']:.8f} "
                f"res={eda['sum_rule']['residual_ha']:.2e} d_3c={abs(eda['sum_rule']['total_ha'] - e_3c):.2e} Ha",
                flush=True,
            )

        # 3. OO-MC-PDFT strict (mask_hops=0)
        if (pt, basis, "oo_mc_pdft_strict") not in done:
            deck = _make_block_b_deck(pt, basis)
            deck.control.mc_pdft_functional = "ftpbe"
            deck.control.mc_pdft_optimize_orbitals = True
            deck.control.mc_pdft_grid_level = 4
            deck.control.mask_hops = 0
            state = run_localized_vb(deck, quiet=True)
            eda = decompose_corrected_vb_energy(
                state,
                atom_ids=[str(a.id) for a in deck.geometry],
                e_unrelaxed_cas_ha=float(rsb["stage2b_ftpbe_cas_ha"]),
                e_oo_cas_ha=float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"]),
                remainder_channels=rem_ch,
                system_name=f"{pt} ({basis})",
            )
            e_sb = float(rsb["oo_ftpbe_vb"]["e_pdft_final_ha"])
            payload["molecules"].append(
                {
                    "system": pt,
                    "basis": basis,
                    "mode": "oo_mc_pdft_strict",
                    "decomposition": eda,
                    "ref_comparison": {
                        "committed_dataset": "data/diagnostics/oo_mc_pdft_step_b.json",
                        "e_ref_committed_ha": e_sb,
                        "abs_diff_ha": float(abs(eda["sum_rule"]["total_ha"] - e_sb)),
                    },
                }
            )
            done.add((pt, basis, "oo_mc_pdft_strict"))
            _save(payload)
            print(
                f"  [mol] {pt:3s} DZ oo_mc_pdft_str  : E={eda['sum_rule']['total_ha']:.8f} "
                f"res={eda['sum_rule']['residual_ha']:.2e} d_SB={abs(eda['sum_rule']['total_ha'] - e_sb):.2e} Ha",
                flush=True,
            )

        # 4. OO-MC-PDFT 1-hop (mask_hops=None -> 1)
        if (pt, basis, "oo_mc_pdft_1hop") not in done:
            deck = _make_block_b_deck(pt, basis)
            deck.control.mc_pdft_functional = "ftpbe"
            deck.control.mc_pdft_optimize_orbitals = True
            deck.control.mc_pdft_grid_level = 4
            deck.control.mask_hops = None
            state = run_localized_vb(deck, quiet=True)
            eda = decompose_corrected_vb_energy(
                state,
                atom_ids=[str(a.id) for a in deck.geometry],
                e_unrelaxed_cas_ha=float(rsb["stage2b_ftpbe_cas_ha"]),
                e_oo_cas_ha=float(rsb["oo_ftpbe_cas"]["e_pdft_final_ha"]),
                remainder_channels=rem_ch,
                system_name=f"{pt} ({basis})",
            )
            e_d1 = float(rd1["e_pdft_final_ha"])
            payload["molecules"].append(
                {
                    "system": pt,
                    "basis": basis,
                    "mode": "oo_mc_pdft_1hop",
                    "decomposition": eda,
                    "ref_comparison": {
                        "committed_dataset": "data/diagnostics/sd_vb_1hop_diagnostic.json",
                        "e_ref_committed_ha": e_d1,
                        "abs_diff_ha": float(abs(eda["sum_rule"]["total_ha"] - e_d1)),
                    },
                }
            )
            done.add((pt, basis, "oo_mc_pdft_1hop"))
            _save(payload)
            print(
                f"  [mol] {pt:3s} DZ oo_mc_pdft_1hop : E={eda['sum_rule']['total_ha']:.8f} "
                f"res={eda['sum_rule']['residual_ha']:.2e} d_PR81={abs(eda['sum_rule']['total_ha'] - e_d1):.2e} Ha",
                flush=True,
            )


def run_slab(
    payload: Dict[str, Any],
    bovb_ch: Dict[str, Dict[str, float]],
    step_b: Dict[str, Any],
    diag_1hop: Dict[str, Any],
) -> None:
    if "slab_no_tilted_s3_oo_mc_pdft_1hop" in payload:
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
    mp_dict = oo_slab.mc_pdft_result.to_dict()
    oo_sum = oo_slab.summary_dict()
    oo_sum["tail_weights"] = tw
    mp_dict["orbital_optimization"] = oo_sum
    pseudo_state = {
        "title": "NO_mol_tilted_S3 (SZ)",
        "total_energy": float(res_1hop.fun),
        "mask_hops": 1,
        "tail_weights": tw,
        "mc_pdft": mp_dict,
    }
    n_tot_atoms = len(oo_slab.e_ot_by_atom) if oo_slab.e_ot_by_atom is not None else 15
    atom_ids = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"] + [f"Ni_spec{i}" for i in range(1, n_tot_atoms - 5)]
    cas2b_d = float(step_b["block_d_slab"]["stage2b_ftpbe_cas_ha"])
    d1_slab = [r for r in diag_1hop["block_d_slab_oo_mc_pdft"] if r["mask_variant"] == "1hop"][0]

    eda = decompose_corrected_vb_energy(
        pseudo_state,
        atom_ids=atom_ids,
        n_active_atoms=6,
        e_unrelaxed_cas_ha=cas2b_d,
        remainder_channels=bovb_ch.get("NO_mol_tilted_S3_SZ"),
        system_name="NO_mol_tilted_S3 (SZ)",
    )
    e_d1 = float(d1_slab["e_pdft_final_ha"])
    payload["slab_no_tilted_s3_oo_mc_pdft_1hop"] = {
        "slab_system": "NO_mol_tilted_S3",
        "basis": "SZ",
        "mode": "oo_mc_pdft_1hop",
        "decomposition": eda,
        "ref_comparison": {
            "committed_dataset": "data/diagnostics/sd_vb_1hop_diagnostic.json",
            "e_ref_committed_ha": e_d1,
            "abs_diff_ha": float(abs(eda["sum_rule"]["total_ha"] - e_d1)),
        },
        "wall_time_s": float(oo_slab.wall_time_s),
    }
    _save(payload)
    print(
        f"  [slab] NO_mol_tilted_S3 1hop: E={eda['sum_rule']['total_ha']:.8f} "
        f"res={eda['sum_rule']['residual_ha']:.2e} ot_res={eda['e_ot_atom_sum_residual_ha']:.2e} "
        f"d_PR81={abs(eda['sum_rule']['total_ha'] - e_d1):.2e} Ha ({oo_slab.wall_time_s:.1f}s)",
        flush=True,
    )


def main() -> None:
    pin_single_thread_env()
    t0 = time.perf_counter()
    bovb_raw = json.loads(LOCKED_BOVB.read_text(encoding="utf-8"))
    bovb_ch: Dict[str, Dict[str, float]] = {}
    for e in bovb_raw["entries"]:
        key = f"{e['label']}_{e['basis']}"
        bovb_ch[key] = {
            "delta_1rdm_ha": float(e["remainder_delta_1rdm_ha"]),
            "delta_2rdm_ha": float(e["remainder_delta_2rdm_ha"]),
            "e_vb_ha": float(e["e_vb_ha"]),
            "e_casscf_ha": float(e["e_casscf_ha"]),
        }
    step_b = json.loads(LOCKED_STEP_B.read_text(encoding="utf-8"))
    stage3c = json.loads(LOCKED_STAGE3C.read_text(encoding="utf-8"))
    diag_1hop = json.loads(LOCKED_DIAG_1HOP.read_text(encoding="utf-8"))
    payload = _load_or_init()

    print("=== 1/2: Molecules EO & TS1 DZ (bare_vb, oo_pt2_strict, oo_mc_pdft_strict, oo_mc_pdft_1hop) ===", flush=True)
    run_molecules(payload, bovb_ch, step_b, stage3c, diag_1hop)

    print("=== 2/2: Slab NO_mol_tilted_S3 SZ (oo_mc_pdft_1hop) ===", flush=True)
    run_slab(payload, bovb_ch, step_b, diag_1hop)

    payload["total_wall_time_s"] = float(time.perf_counter() - t0)
    _save(payload)
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
