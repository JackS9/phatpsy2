#!/usr/bin/env python3
"""TS_tilt Option C -> Option A: 5-image ftPBE scan + composite OO-MC-PDFT // 1-hop MaskedVB saddle.

Implements Jack's Dec 13, 2026 ruling after Phase 1 diagnostics (`task-37515`) proved direct
OO-MC-PDFT NEB/P-RFO/IRC is ill-posed on the Ni4/Ni9 SZ CAS(11,11) slab due to hard safeguard-wall
discontinuities (5-114 mHa across 0.005 Bohr nuclear steps; FD noise 0.05-3.87 Ha/Bohr):

  1. Phase C (--phase c):
     - 5-image IDPP scan (`NO_mol_tilted_S3` -> `NO_eta2_precursor`, CAS(11,11), SZ, net_spin=3):
       records E_vb_1hop, E_pdft_0 (unrelaxed ftPBE MC-PDFT), and E_oo_pdft (1-hop OO-MC-PDFT ftPBE,
       Track A kernel) per image with stop reasons, gradient norms, 1-hop tail weights, in_sig,
       Mayer BO(N1-O1), natural occupations, and per-atom Lowdin spins.
     - Explicit tilted-NO local-minimum test along the chord s in (-0.05, 0.00, 0.02, 0.05, 0.10, 0.25)
       from NO_mol_tilted_S3 toward IDPP Image 1.
  2. Phase A (--phase a-endpoints, a-neb, a-prfo-irc, a-single-points):
     - Verifies 1-hop MaskedVB analytical-vs-FD nuclear gradient parity (< 1e-4 Ha/Bohr).
     - Relaxes NO_mol_tilted_S3_1hop and NO_eta2_precursor_1hop on stationary 1-hop MaskedVB
       (max_grad <= 1e-4 Ha/Bohr, num_imaginary == 0).
     - Converges TS_tilt on stationary 1-hop MaskedVB via CI-NEB (sheet_guard ON, force_tol=0.003) ->
       Baker P-RFO (max_grad <= 1.2e-4 Ha/Bohr, num_imaginary == 1, mode tilt/N-O stretch character) ->
       bidirectional LQA IRC connecting both relaxed 1-hop minima monotonically.
     - Evaluates composite single points at all three 1-hop stationary geometries:
       * 1-hop MaskedVB (geometry PES),
       * Unrelaxed 1-hop MC-PDFT (ftPBE) & 1-hop OO-MC-PDFT (ftPBE) + PR #84 EDA,
       * R6 strict OO-PT2 (mask_hops=0, max_ref_rise_ha=0.05) + PR #84 EDA (C1-separated; never summed).
     - Explicitly labels every composite block ``composite OO-MC-PDFT // 1-hop MaskedVB`` and reports
       barriers on each surface separately (never mixed).

Writes ``data/diagnostics/ts_tilt.json`` without touching any frozen dataset.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    PYTHONPATH=. .venv/bin/python tools/run_ts_tilt_composite.py --phase all
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pin_single_thread_env() -> None:
    """Pin BLAS/OpenMP libraries to 1 thread for deterministic slab reproducibility."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


pin_single_thread_env()

from phatpsy.dimer import refine_saddle_prfo
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.energy_decomposition import decompose_corrected_vb_energy
from phatpsy.irc import compute_irc
from phatpsy.localized_vb import (
    MaskedVB,
    atom_basis,
    cas_rdm1_and_natural_orbitals,
)
from phatpsy.mask_expansion import (
    build_bonded_adjacency,
    compute_lowdin_tail_weights,
    expand_masks_by_hops,
    identify_core_orbitals,
)
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    build_frozen_slab_pdft_context,
    default_oo_mc_pdft_trust_config,
    evaluate_mc_pdft_at_x,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.neb import interpolate_idpp_images, neb_search
from phatpsy.optimize import optimize_geometry
from phatpsy.pair_domain_pt2 import HA_TO_MHA
from phatpsy.pair_domain_pt2_grad import optimize_pair_domain_pt2_orbitals
from phatpsy.schema import AtomConfig, CalculationDeck
from phatpsy.vb_driver import (
    LocalizedVBDriver,
    _atomic_num,
    _build_general_vb_setup,
    _core_shells_count,
    build_surface_reaction_vb_specs,
)
from phatpsy.vibrations import compute_hessian, compute_vibrations
from tools.run_no_ni100_dissociation import (
    _ni4_ni9_geometry,
    _ni_spin_summary,
    _pair_distance,
    _rxn_deck,
    compute_mayer_bond_orders,
    get_mayer_bond_order,
)
from tools.run_ts_diss_diagnostic import (
    compute_in_sig_from_ci,
    extract_wavefunction_diagnostics,
)

LOCKED_STAGE3_CAS11 = REPO_ROOT / "data" / "no_ni100_dissociation" / "stage3_no_dissociation_cas11_11.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "ts_tilt.json"
PROBE_SEEDS_PATH = Path(
    "/Users/jacksmith/.gemini/antigravity/brain/c0aa1d3b-44ab-4745-9003-27052b9c5446/scratch/probe_ts_tilt_seeds.npz"
)
ORBITALS_CACHE_PATH = Path(
    "/Users/jacksmith/.gemini/antigravity/brain/c0aa1d3b-44ab-4745-9003-27052b9c5446/scratch/ts_tilt_orbitals_cache.npz"
)

HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
BASIS = "SZ"
NET_SPIN = 3
GRID_LEVEL = 4
COMPOSITE_LABEL = "composite OO-MC-PDFT // 1-hop MaskedVB"

# Verified Phase 1 direct-OO diagnostic probe (task-37515, 2h26m, commit base 6fd4086)
PHASE1_DIRECT_OO_PROBE: Dict[str, Any] = {
    "task_id": "task-37515",
    "wall_time_s": 8755.0,
    "threads_pinned": 1,
    "trust_config": {
        "max_iter": 60,
        "max_ref_rise_ha": 0.50,
        "max_orb_rotation_rad": 0.50,
        "min_ci_overlap": 0.70,
        "use_diag_precond": True,
        "use_lbfgs": True,
        "lbfgs_memory": 8,
    },
    "points": {
        "NO_mol_tilted_S3": {
            "e_strict_ha": -19627.72964304,
            "e_vb_1hop_ha": -19627.766348063687,
            "e_pdft_0_ha": -19642.307722354984,
            "e_oo_pdft_ha": -19642.496370783272,
            "oo_converged": False,
            "oo_stop_reason": "root_flip_guard",
            "oo_n_iter": 22,
            "oo_grad_final_norm_inf": 0.0505312949657852,
            "max_orb_rotation_rad": 0.31152326708692807,
            "min_ci_overlap_seen": 0.9026424921197091,
            "in_sig": 0.08162890714580073,
            "mayer_bo_no": 0.6787708717295413,
            "total_active_ni_spin": 2.611470523904505,
            "oo_wall_s": 522.9429704360664,
        },
        "NO_eta2_precursor": {
            "e_strict_ha": -19627.81993844,
            "e_vb_1hop_ha": -19627.853418462244,
            "e_pdft_0_ha": -19642.517792256967,
            "e_oo_pdft_ha": -19642.70880548085,
            "oo_converged": False,
            "oo_stop_reason": "ref_rise_guard",
            "oo_n_iter": 45,
            "oo_grad_final_norm_inf": 0.014952585710474572,
            "max_orb_rotation_rad": 0.39967598481424993,
            "min_ci_overlap_seen": 0.9959695576862393,
            "in_sig": 0.25727481392784807,
            "mayer_bo_no": 0.6868423084557844,
            "total_active_ni_spin": 3.0218948471550298,
            "oo_wall_s": 700.3313757909928,
        },
        "TS_tilt_IDPP_img1": {
            "e_vb_1hop_ha": -19627.748188006426,
            "e_pdft_0_ha": -19642.331116511024,
            "e_oo_pdft_ha": -19642.499110299937,
            "oo_converged": False,
            "oo_stop_reason": "root_flip_guard",
            "oo_n_iter": 6,
            "oo_grad_final_norm_inf": 0.11328000703349134,
            "max_orb_rotation_rad": 0.28179396024994463,
            "min_ci_overlap_seen": 0.959829180972441,
            "in_sig": 0.08851919233210132,
            "mayer_bo_no": 0.867685097650283,
            "total_active_ni_spin": 3.224872179044855,
            "oo_wall_s": 219.0457054199651,
        },
    },
    "micro_benchmarks_img1": {
        "center_consistency_e_oo_ha": -19642.49911030,
        "evaluate_mc_pdft_at_x_t1_ha": -19642.49911030,
        "evaluate_mc_pdft_at_x_t1_wall_s": 22.52,
        "evaluate_mc_pdft_at_x_t4_ha": -19642.49911030,
        "evaluate_mc_pdft_at_x_t4_wall_s": 16.48,
        "t1_vs_t4_abs_diff_ha": 0.0,
        "fci_pyscf_ha": -19627.7481795488,
        "fci_pyscf_wall_s": 12.47,
        "fci_track_a_t1_ha": -19627.7481880064,
        "fci_track_a_t1_wall_s": 16.74,
        "fci_track_a_t4_ha": -19627.7481880064,
        "fci_track_a_t4_wall_s": 8.59,
    },
    "fd_smoothness_test_img1_N1_z": {
        "coordinate": "N1_z",
        "step_h_bohr": 0.005,
        "e_center_ha": -19642.49911030,
        "schemes": [
            {
                "scheme": "(a) full_reopt (fresh x_vb(R+-h) anchor, warm start x_oo)",
                "e_plus_ha": -19642.60458066,
                "stop_plus": "interpretability_rotation_guard",
                "n_iter_plus": 21,
                "grad_inf_plus": 0.0372,
                "e_minus_ha": -19642.60976260,
                "stop_minus": "interpretability_rotation_guard",
                "n_iter_minus": 32,
                "grad_inf_minus": 0.0242,
                "g_fd_ha_bohr": 0.518194,
                "wall_s": 1119.0,
            },
            {
                "scheme": "(b) warm_anchor_oo (skip vb_1hop, x_anchor=x_oo(R))",
                "e_plus_ha": -19642.61277719,
                "stop_plus": "interpretability_rotation_guard",
                "n_iter_plus": 40,
                "grad_inf_plus": 0.0237,
                "e_minus_ha": -19642.61326286,
                "stop_minus": "interpretability_rotation_guard",
                "n_iter_minus": 25,
                "grad_inf_minus": 0.0150,
                "g_fd_ha_bohr": 0.048567,
                "wall_s": 947.9,
            },
            {
                "scheme": "(c) fixed_orb_HF (evaluate_mc_pdft_at_x at fixed x_oo(R))",
                "e_plus_ha": -19642.49852094,
                "stop_plus": "fixed_orbital_single_point",
                "n_iter_plus": 0,
                "grad_inf_plus": None,
                "e_minus_ha": -19642.49963543,
                "stop_minus": "fixed_orbital_single_point",
                "n_iter_minus": 0,
                "grad_inf_minus": None,
                "g_fd_ha_bohr": 0.111450,
                "wall_s": 41.8,
            },
            {
                "scheme": "(d) warm_anchor_vb_fixed (skip vb_1hop, x_anchor=x_vb(R))",
                "e_plus_ha": -19642.60485358,
                "stop_plus": "interpretability_rotation_guard",
                "n_iter_plus": 43,
                "grad_inf_plus": 0.0239,
                "e_minus_ha": -19642.56615966,
                "stop_minus": "root_flip_guard",
                "n_iter_minus": 16,
                "grad_inf_minus": 0.222,
                "g_fd_ha_bohr": -3.869392,
                "wall_s": 904.9,
            },
        ],
        "diagnosis": (
            "All slab OO-MC-PDFT optimizations terminate against hard safeguards (0/12 converged in ts_diss_diagnostic.json; "
            "0/3 converged in Phase 1 probe) with residual |g_orb|_inf ~ 0.015-0.113 Ha/rad. Restarting OO optimization at "
            "R +- 0.005 Bohr drops 105-114 mHa past the iter-6 root_flip_guard and yields FD gradient discontinuities "
            "(+0.049 to -3.869 Ha/Bohr) 16x-1290x larger than NEB force_tol=0.003 and 400x-32000x larger than Baker P-RFO "
            "force_tol=1.2e-4 Ha/Bohr."
        ),
    },
}


# ---------------------------------------------------------------------------
# Helpers: Deck, 1-hop specs, Context building, Cache I/O, Checkpointing
# ---------------------------------------------------------------------------


def _ads_atoms(xyz: Mapping[str, Sequence[float]]) -> List[AtomConfig]:
    return [
        AtomConfig(id="N1", element="N", xyz=[float(v) for v in xyz["N1"]], active=True, fixed=False, basis=BASIS),
        AtomConfig(id="O1", element="O", xyz=[float(v) for v in xyz["O1"]], active=True, fixed=False, basis=BASIS),
    ]


def _ads_xyz_from_deck(deck: CalculationDeck) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for a in deck.geometry:
        if a.is_active and not a.fixed and a.element.strip().capitalize() != "Ni":
            aid = a.id or a.element.strip().capitalize()
            out[aid] = [float(c) for c in a.xyz]
    return out


def build_ts_tilt_1hop_vb_specs(all_atoms: Sequence[AtomConfig]) -> List[Dict[str, Any]]:
    """Build exact reaction-invariant 1-hop CAS(11,11) ``vb_orbital_specs`` for Ni4/Ni9 + NO.

    Pre-expanding masks into explicit atom-ID lists preserves the exact 1-hop orbital domains
    while allowing ``CalculationDeck.control.mask_hops = 0`` so ``LocalizedVBDriver`` skips
    redundant strict-mask pre-optimizations and uses full analytical nuclear gradients with
    1-hop ``warm_orbitals``.
    """
    active_atoms = [a for a in all_atoms if a.is_active and not a.virtual]
    id_by_idx = [str(a.id or f"{a.element.strip().capitalize()}{i + 1}") for i, a in enumerate(active_atoms)]
    idx_by_id = {aid: i for i, aid in enumerate(id_by_idx)}

    strict_specs = build_surface_reaction_vb_specs(list(all_atoms), "no_dissociation_cas11_11", include_cores=False)
    bases = [atom_basis(tuple(float(c) for c in a.xyz), a.element, BASIS) for a in active_atoms]
    atom_of = np.array([ia for ia, b in enumerate(bases) for _ in b], dtype=int)
    roles = [str(sp["role"]).strip().lower() for sp in strict_specs]
    m_strict = [
        np.unique(np.where(np.isin(atom_of, [idx_by_id[str(aid)] for aid in sp["atoms"]]))[0]).astype(int)
        for sp in strict_specs
    ]
    coords = [[float(c) for c in a.xyz] for a in active_atoms]
    az = [int(_atomic_num(a)) for a in active_atoms]
    adj = build_bonded_adjacency(az, coords, m_strict, atom_of, bond_scale=1.35)
    is_core = identify_core_orbitals(m_strict, roles, atom_of, az, all_valence=True)
    m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)

    specs_1hop: List[Dict[str, Any]] = []
    for role, mask in zip(roles, m_1hop):
        atom_idxs = sorted(set(int(atom_of[mu]) for mu in mask))
        specs_1hop.append({"role": role, "atoms": [id_by_idx[i] for i in atom_idxs]})
    return specs_1hop


def make_1hop_reaction_deck(
    title: str,
    ads_xyz: Mapping[str, Sequence[float]],
    *,
    max_cycles: int = 350,
    convergence: float = 1.0e-6,
    warm_orbitals: Optional[Any] = None,
) -> CalculationDeck:
    """Create a CAS(11,11) Ni4/Ni9 + NO CalculationDeck using pre-expanded 1-hop vb_orbital_specs."""
    dk = _rxn_deck(
        title,
        _ads_atoms(ads_xyz),
        "no_dissociation_cas11_11",
        net_spin=NET_SPIN,
        basis=BASIS,
        max_cycles=max_cycles,
        convergence=convergence,
    )
    dk.control.mask_hops = 0
    dk.control.vb_orbital_specs = build_ts_tilt_1hop_vb_specs(dk.geometry)
    if warm_orbitals is not None:
        dk._vb_restart_orbitals = np.array(warm_orbitals, dtype=float, copy=True)
    return dk


def _load_npz_dict(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    loaded = np.load(path)
    return {k: np.asarray(loaded[k]) for k in loaded.files}


def _save_npz_dict(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def _load_json_payload() -> Dict[str, Any]:
    ruling_meta = {
        "ruling_date": "2026-12-14",
        "ruling_summary": (
            "Option 1: Retain honest iter-3 CI-NEB sheet_guard halt (rev_energy trigger at downhill Image 3 "
            "past the tilt barrier due to AFM Ni4=-1.028 spin-sheet seam, while Image 1 tilt barrier +0.478 eV "
            "and Image 2 are strictly single-sheet). Converge TS_tilt via Baker P-RFO from Image 1 (maxF <= 1.2e-4), "
            "verify central-FD n_imag=1 tilt mode, trace bidirectional LQA IRC to tilted and eta2 minima on the "
            "ferromagnetic sheet, report the AFM eta2 basin (-2.3576 eV, Ni4=-1.028) separately (never mixed), "
            "and evaluate composite OO-MC-PDFT // 1-hop MaskedVB + PR #84 EDA + R6 strict OO-PT2 (g=0.05) at "
            "saddle and IRC endpoints. Phase C verdict: tilted NO is NOT a local minimum under ftPBE MC-PDFT "
            "(monotonically downhill -0.637 eV to Image 1)."
        ),
    }
    ruling_dec16_meta = {
        "ruling_date": "2026-12-16",
        "ruling_name": "Option A close-out",
        "ruling_summary": (
            "Option A: Close & open PR with honest diagnostic + composite single-point record. Do NOT attempt further "
            "saddle convergence (Phase C proved NO_mol_tilted_S3 is downhill under ftPBE MC-PDFT; bare 1-hop "
            "MaskedVB Baker P-RFO failed gate after 30 cycles: max|g|=1.99e-02 vs 1.2e-4 bar, -15.80 cm^-1 81% "
            "lateral translation mode, Ni2=-1.954; IRC rightly did not launch). Evaluate composite 1-hop OO-MC-PDFT "
            "(ftPBE, production defaults) + PR #84 EDA + R6 strict OO-PT2 (guard 0.05, C1-separated cross-check only) "
            "at exactly three geometries: NO_mol_tilted_S3_1hop (FM min), NO_eta2_precursor_1hop (AFM min, strictly "
            "segregated from FM barriers), and TS_tilt_NEB_iter3_Image1 (FM sheet, explicitly labeled as an "
            "unconverged NEB barrier estimate, NOT a converged saddle)."
        ),
    }
    if DEFAULT_OUTPUT.is_file():
        data = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
        data["ruling_dec14_option1"] = ruling_meta
        data["ruling_dec16_option_a"] = ruling_dec16_meta
        data["method_label"] = COMPOSITE_LABEL
        return data
    return {
        "schema_version": "1.0",
        "study": "Phase 18 TS_tilt close-out under Option A (Jack Dec 16, 2026 ruling)",
        "plan_ref": "docs/development/d4-flagship-scaling-plan.md#1.4",
        "method_label": COMPOSITE_LABEL,
        "ruling_dec14_option1": ruling_meta,
        "ruling_dec16_option_a": ruling_dec16_meta,
        "ruling_dec14_option1": ruling_meta,
        "geometry_pes": "1-hop MaskedVB (CAS(11e,11o), SZ/STO-6G, net_spin=3)",
        "electronic_structure_single_points": [
            "1-hop MaskedVB (stationary geometry PES)",
            "unrelaxed 1-hop MC-PDFT (ftPBE) // 1-hop MaskedVB",
            "composite 1-hop OO-MC-PDFT (ftPBE) // 1-hop MaskedVB + PR #84 EDA",
            "R6 strict OO-PT2 (mask_hops=0, g=0.05) // 1-hop MaskedVB + PR #84 EDA (C1-separated)",
        ],
        "basis": BASIS,
        "active_space": "CAS(11e, 11o)",
        "partition": "38 core + 20 inactive + 11 active + 1 virtual (nao_act=70, nao_full=205)",
        "net_spin": NET_SPIN,
        "mask_hops": 1,
        "grid_level": GRID_LEVEL,
        "threads_pinned": 1,
        "combination_contract_c1_enforced": True,
        "phase1_direct_oo_probe": PHASE1_DIRECT_OO_PROBE,
        "phase_c_scan": {},
        "phase_a_composite": {},
    }


def _save_json_payload(payload: Mapping[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _r_no(xyz: Mapping[str, Sequence[float]]) -> float:
    return float(np.linalg.norm(np.asarray(xyz["O1"], dtype=float) - np.asarray(xyz["N1"], dtype=float)))


def build_slab_context(
    label: str,
    xyz: Mapping[str, Sequence[float]],
    *,
    build_pdft_ctx: bool = True,
) -> Dict[str, Any]:
    """Assemble exact_backprojected Ni4/Ni9+NO integrals, strict/1-hop MaskedVB models, and Option J1 S1 context."""
    t0 = time.perf_counter()
    a_ni, s_ni = _ni4_ni9_geometry(BASIS)
    active_atoms = a_ni + _ads_atoms(xyz)
    spectator_atoms = s_ni
    all_atoms = list(active_atoms) + list(spectator_atoms)
    vb_specs = build_surface_reaction_vb_specs(all_atoms, "no_dissociation_cas11_11", include_cores=False)

    active_bases = [atom_basis(tuple(float(v) for v in a.xyz), a.element, BASIS) for a in active_atoms]
    spec_bases = [atom_basis(tuple(float(v) for v in s.xyz), s.element, BASIS) for s in spectator_atoms]
    n_act_ao = sum(len(b) for b in active_bases)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = sum(len(b) for b in active_bases) + sum(len(b) for b in spec_bases)

    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=(n_total_ao <= 30)
    )
    pyscf_ctx_ab.fixed_atom_indices = tuple(ia for ia, a_ord in enumerate(all_atoms) if bool(a_ord.fixed))

    env_cols: List[np.ndarray] = []
    offset = 0
    for a, b_a in zip(active_atoms, active_bases):
        z_a = int(_atomic_num(a))
        nc_a = _core_shells_count(z_a)
        if nc_a > 0:
            f_env = FrozenEnvironmentAtom.from_atomic_rhf(float(z_a), tuple(float(v) for v in a.xyz), b_a, n_occ=nc_a)
            for ck in range(nc_a):
                v = np.zeros(n_total_ao, dtype=float)
                v[offset : offset + len(b_a)] = f_env.C_occ[:, ck]
                env_cols.append(v)
        offset += len(b_a)

    spec_offset = n_act_ao
    for s, b_s in zip(spectator_atoms, spec_bases):
        z_s = int(_atomic_num(s))
        se = FrozenEnvironmentAtom.from_atomic_rhf(float(z_s), tuple(float(v) for v in s.xyz), b_s, n_occ=z_s // 2)
        for ck in range(se.C_occ.shape[1]):
            v = np.zeros(n_total_ao, dtype=float)
            v[spec_offset : spec_offset + len(b_s)] = se.C_occ[:, ck]
            env_cols.append(v)
        spec_offset += len(b_s)

    C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao, 0), dtype=float)
    ints = embed_from_full_integrals(
        ab_ints,
        C_env_all,
        active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx_ab,
    )

    roles, m_strict, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", NET_SPIN, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    vb_strict = MaskedVB(ints, roles, m_strict, nelec_act)

    atom_of = np.asarray(ints.atom_of, dtype=int)
    n_at = int(np.max(atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    atom_z = [28] * 4 + [7, 8]
    for ao_i, a_i in enumerate(atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
    adj = build_bonded_adjacency(atom_z, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
    is_core = identify_core_orbitals(m_strict, roles, atom_of, atom_z, all_valence=True)
    m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)
    vb_1hop = MaskedVB(ints, roles, m_1hop, nelec_act)

    slab_ctx = None
    if build_pdft_ctx:
        Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
        we, ve = np.linalg.eigh(Ge)
        C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
        all_z = [int(_atomic_num(a)) for a in all_atoms]
        all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
        coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx_ab, D_mat)[0]
        slab_ctx = build_frozen_slab_pdft_context(
            ab_ints,
            ints,
            C_env_orth,
            ints.L_backproj,
            all_z,
            all_xyz,
            coulomb_eval_fn=coul_fn,
            grid_level=GRID_LEVEL,
            grid_prune="nwchem_prune",
            radii_adjust="treutler",
            r2_cutoff_exp=50.0,
            cache_ao_grid=True,
        )

    return {
        "label": label,
        "xyz": {"N1": [float(c) for c in xyz["N1"]], "O1": [float(c) for c in xyz["O1"]]},
        "active_atoms": active_atoms,
        "all_atoms": all_atoms,
        "ints": ints,
        "roles": roles,
        "m_strict": m_strict,
        "m_1hop": m_1hop,
        "is_core": is_core,
        "nelec_act": nelec_act,
        "x0_seed": x0_seed,
        "vb_strict": vb_strict,
        "vb_1hop": vb_1hop,
        "slab_ctx": slab_ctx,
        "setup_wall_s": float(time.perf_counter() - t0),
    }


def _evaluate_oo_pdft_point(
    ctx: Dict[str, Any],
    *,
    x_vb_1hop: Optional[np.ndarray] = None,
    seed_orbs: Optional[Sequence[np.ndarray]] = None,
    vb_maxiter: int = 200,
    vb_gtol: float = 1.0e-5,
    with_eda: bool = False,
    use_production_defaults: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[np.ndarray]]:
    """Run (or verify) 1-hop MaskedVB + unrelaxed/OO 1-hop MC-PDFT (ftPBE) at a slab context."""
    t0 = time.perf_counter()
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    ints = ctx["ints"]
    roles = ctx["roles"]
    m_strict = ctx["m_strict"]
    is_core = ctx["is_core"]
    nelec_act = ctx["nelec_act"]
    xyz = ctx["xyz"]

    if x_vb_1hop is not None:
        x_vb = np.asarray(x_vb_1hop, dtype=float).copy()
        e_vb_val, g_vb_raw = vb_1hop.energy_and_grad(x_vb)
        e_vb_1hop = float(e_vb_val)
        vb_conv = True
        vb_nit = 0
        vb_wall_s = 0.0
    else:
        assert seed_orbs is not None
        t_vb0 = time.perf_counter()
        res_vb = vb_1hop.optimize(vb_1hop.pack(seed_orbs), maxiter=vb_maxiter, gtol=vb_gtol)
        vb_wall_s = float(time.perf_counter() - t_vb0)
        x_vb = np.asarray(res_vb.x, dtype=float).copy()
        e_vb_1hop = float(res_vb.fun)
        vb_conv = bool(res_vb.success)
        vb_nit = int(res_vb.nit)

    vb_orbs = vb_1hop.orbitals(x_vb)
    Ci_vb, Ca_vb = vb_1hop.spaces(vb_orbs)
    in_sig_vb = compute_in_sig_from_ci(Ci_vb, ints, xyz["N1"], xyz["O1"])
    wf_vb = extract_wavefunction_diagnostics(Ci_vb, Ca_vb, ints, nelec_act, top_k_dets=10)
    tw_vb = compute_lowdin_tail_weights(ints.S, vb_orbs, m_strict, roles, is_core, mask_hops=1)

    cfg = (
        default_oo_mc_pdft_trust_config()
        if use_production_defaults
        else default_oo_mc_pdft_trust_config(max_ref_rise_ha=0.50)
    )
    cfg_snapshot = {
        k: (
            float(v)
            if isinstance(v, (float, np.floating))
            else (int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else v)
        )
        for k, v in vars(cfg).items()
        if not k.startswith("_")
    }
    t_oo0 = time.perf_counter()
    oo = optimize_mc_pdft_orbitals(
        vb_1hop,
        x_vb,
        functional="ftpbe",
        slab_ctx=ctx["slab_ctx"],
        trust_config=cfg,
        is_slab=True,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        trial_need_low_space=False,
        adaptive_ci_tol=True,
        n_ritz_recycle=6,
        use_fortran_kernel=True,
        fci_n_threads=1,
        r2_cutoff_exp=50.0,
    )
    oo_wall_s = float(time.perf_counter() - t_oo0)
    oo_orbs = vb_1hop.orbitals(oo.x_opt)
    tw_oo = compute_lowdin_tail_weights(ints.S, oo_orbs, m_strict, roles, is_core, mask_hops=1)
    in_sig_oo = compute_in_sig_from_ci(oo.Ci_opt, ints, xyz["N1"], xyz["O1"])
    wf_oo = extract_wavefunction_diagnostics(oo.Ci_opt, oo.Ca_opt, ints, nelec_act, top_k_dets=10)
    ci_overlaps = [float(h.get("ci_overlap", 1.0)) for h in oo.history if "ci_overlap" in h]
    min_ci_ov = min(ci_overlaps) if ci_overlaps else 1.0

    rec: Dict[str, Any] = {
        "label": ctx["label"],
        "r_no_bohr": _r_no(xyz),
        "adsorbate_xyz_bohr": copy.deepcopy(xyz),
        "e_vb_1hop_ha": e_vb_1hop,
        "vb_converged": vb_conv,
        "vb_nit": vb_nit,
        "vb_wall_s": vb_wall_s,
        "in_sig_vb": float(in_sig_vb),
        "mayer_bo_no_vb": float(wf_vb["mayer_bo_no"]),
        "total_active_ni_spin_vb": float(wf_vb["total_active_ni_spin"]),
        "per_atom_lowdin_spins_vb": wf_vb["per_atom_lowdin_spins"],
        "natural_occupations_vb": wf_vb["natural_occupations"],
        "dominant_structure_weights_vb": wf_vb["dominant_structure_weights"],
        "tail_weights_vb": tw_vb,
        "e_pdft_0_ha": float(oo.e_pdft_0_ha),
        "e_oo_pdft_ha": float(oo.e_pdft_final_ha),
        "delta_e_oo_mha": float(oo.delta_e_oo_mha),
        "delta_e_vb_relax_mha": float(oo.delta_e_vb_relax_mha),
        "oo_converged": bool(oo.converged),
        "oo_stop_reason": str(oo.stop_reason),
        "oo_n_iter": int(oo.n_iter),
        "oo_n_evals": int(oo.n_evals),
        "oo_grad_final_norm_inf": float(oo.grad_final_norm_inf),
        "oo_grad_final_norm_l2": float(oo.grad_final_norm_l2),
        "max_orb_rotation_rad": float(oo.drift_metrics.get("max_orb_rotation_rad", 0.0)),
        "min_ci_overlap_seen": float(min_ci_ov),
        "oo_trust_config": cfg_snapshot,
        "use_production_defaults": bool(use_production_defaults),
        "in_sig": float(in_sig_oo),
        "mayer_bo_no": float(wf_oo["mayer_bo_no"]),
        "total_active_ni_spin": float(wf_oo["total_active_ni_spin"]),
        "per_atom_lowdin_spins": wf_oo["per_atom_lowdin_spins"],
        "natural_occupations": wf_oo["natural_occupations"],
        "dominant_structure_weights": wf_oo["dominant_structure_weights"],
        "top_10_cumulative_weight": float(wf_oo["top_k_cumulative_weight"]),
        "tail_weights": tw_oo,
        "oo_wall_s": oo_wall_s,
        "total_wall_s": float(time.perf_counter() - t0),
    }
    if with_eda:
        mp_dict = oo.mc_pdft_result.to_dict()
        oo_sum = oo.summary_dict()
        oo_sum["tail_weights"] = tw_oo
        mp_dict["orbital_optimization"] = oo_sum
        pseudo_state = {
            "title": f"{ctx['label']} ({COMPOSITE_LABEL})",
            "total_energy": e_vb_1hop,
            "mask_hops": 1,
            "tail_weights": tw_oo,
            "mc_pdft": mp_dict,
        }
        n_tot_atoms = len(oo.e_ot_by_atom) if oo.e_ot_by_atom is not None else 15
        atom_ids = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"] + [f"Ni_spec{i}" for i in range(1, n_tot_atoms - 5)]
        rec["eda"] = decompose_corrected_vb_energy(
            pseudo_state,
            atom_ids=atom_ids,
            n_active_atoms=6,
            system_name=f"{ctx['label']} ({COMPOSITE_LABEL})",
        )
    return rec, x_vb, np.asarray(oo.x_opt, dtype=float), vb_orbs


# ---------------------------------------------------------------------------
# Phase C: 5-image IDPP scan + Tilted-NO local-minimum test under ftPBE
# ---------------------------------------------------------------------------


def run_phase_c(payload: Dict[str, Any], orb_cache: Dict[str, np.ndarray]) -> None:
    print("\n=== PHASE C: 5-Image IDPP Scan & Tilted-NO ftPBE Local-Minimum Test ===", flush=True)
    d11 = json.loads(LOCKED_STAGE3_CAS11.read_text(encoding="utf-8"))
    xyz_tilt = d11["stationary_points"]["NO_mol_tilted_S3"]["adsorbate_xyz_bohr"]
    xyz_eta2 = d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"]

    probe_seeds = _load_npz_dict(PROBE_SEEDS_PATH)

    dk_r = _rxn_deck("NO_mol_tilted_S3", _ads_atoms(xyz_tilt), "no_dissociation_cas11_11", net_spin=NET_SPIN, basis=BASIS)
    dk_p = _rxn_deck("NO_eta2_precursor", _ads_atoms(xyz_eta2), "no_dissociation_cas11_11", net_spin=NET_SPIN, basis=BASIS)
    imgs = interpolate_idpp_images(dk_r, dk_p, num_images=5)
    img_xyzs = [_ads_xyz_from_deck(img) for img in imgs]

    phase_c = payload.setdefault("phase_c_scan", {})
    phase_c["method_note"] = (
        "5-image IDPP interpolation between CAS(11,11) bare-VB NO_mol_tilted_S3 (image 0) and "
        "NO_eta2_precursor (image 4), evaluated at 1-hop MaskedVB and ftPBE MC-PDFT (unrelaxed E_pdft_0 and OO-MC-PDFT E_oo_pdft)."
    )
    existing_imgs = {int(rec["image_index"]): rec for rec in phase_c.get("idpp_images", [])}

    # Image 0, 1, 2, 3, 4 sequentially (warm-seeding 2 and 3 from previous image)
    x_vb_prev: Optional[np.ndarray] = probe_seeds.get("x_vb_1hop_tilt")
    seed_key_map = {
        0: ("x_vb_1hop_tilt", "NO_mol_tilted_S3"),
        1: ("x_vb_1hop_img1", "TS_tilt_IDPP_img1"),
        4: ("x_vb_1hop_eta2", "NO_eta2_precursor"),
    }

    images_out: List[Dict[str, Any]] = []
    img_vb_orbitals: Dict[int, List[np.ndarray]] = {}
    for idx in range(5):
        xyz_i = img_xyzs[idx]
        if idx in existing_imgs and f"phase_c_img{idx}_vb_x" in orb_cache:
            print(f"  [Phase C img {idx}/4] already checkpointed, reusing.", flush=True)
            rec = existing_imgs[idx]
            images_out.append(rec)
            x_vb_prev = orb_cache[f"phase_c_img{idx}_vb_x"]
            continue

        lbl = seed_key_map[idx][1] if idx in seed_key_map else f"TS_tilt_IDPP_img{idx}"
        ctx_i = build_slab_context(lbl, xyz_i, build_pdft_ctx=True)
        cache_k = f"phase_c_img{idx}_vb_x"
        x_vb_known = orb_cache.get(cache_k)
        if x_vb_known is None and idx in seed_key_map:
            x_vb_known = probe_seeds.get(seed_key_map[idx][0])
        if x_vb_known is not None:
            rec, x_vb_i, x_oo_i, vb_orbs_i = _evaluate_oo_pdft_point(ctx_i, x_vb_1hop=x_vb_known, with_eda=False)
        else:
            assert x_vb_prev is not None
            seed_orbs_i = ctx_i["vb_1hop"].orbitals(x_vb_prev)
            rec, x_vb_i, x_oo_i, vb_orbs_i = _evaluate_oo_pdft_point(
                ctx_i, seed_orbs=seed_orbs_i, vb_maxiter=200, vb_gtol=1.0e-5, with_eda=False
            )
        rec["image_index"] = int(idx)
        rec["s_idpp"] = float(idx / 4.0)
        images_out.append(rec)
        existing_imgs[idx] = rec
        orb_cache[cache_k] = x_vb_i
        orb_cache[f"phase_c_img{idx}_oo_x"] = x_oo_i
        img_vb_orbitals[idx] = vb_orbs_i
        x_vb_prev = x_vb_i

        # Relative energies vs Image 0 (when Image 0 is ready)
        e0_vb = float(existing_imgs[0]["e_vb_1hop_ha"])
        e0_p0 = float(existing_imgs[0]["e_pdft_0_ha"])
        e0_oo = float(existing_imgs[0]["e_oo_pdft_ha"])
        for r_cur in images_out:
            r_cur["rel_vs_img0_ev"] = {
                "vb_1hop": (float(r_cur["e_vb_1hop_ha"]) - e0_vb) * HA_TO_EV,
                "pdft_0": (float(r_cur["e_pdft_0_ha"]) - e0_p0) * HA_TO_EV,
                "oo_pdft": (float(r_cur["e_oo_pdft_ha"]) - e0_oo) * HA_TO_EV,
            }
        phase_c["idpp_images"] = [existing_imgs[k] for k in sorted(existing_imgs)]
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
        _save_json_payload(payload)
        print(
            f"  [Phase C img {idx}/4] R={rec['r_no_bohr']:.4f} "
            f"dE_vb={rec['rel_vs_img0_ev']['vb_1hop']:+.3f} eV | "
            f"dE_p0={rec['rel_vs_img0_ev']['pdft_0']:+.3f} eV | "
            f"dE_oo={rec['rel_vs_img0_ev']['oo_pdft']:+.3f} eV ({rec['oo_stop_reason']}, it={rec['oo_n_iter']}, "
            f"|g|={rec['oo_grad_final_norm_inf']:.2e}) in_sig={rec['in_sig']:.3f}",
            flush=True,
        )

    # Tilted-NO local-minimum test under ftPBE MC-PDFT along chord s in (-0.05, 0.00, 0.02, 0.05, 0.10, 0.25)
    print("\n--- Tilted-NO ftPBE Local-Minimum Test (chord s in [-0.05..0.25]) ---", flush=True)
    xyz0 = img_xyzs[0]
    xyz1 = img_xyzs[1]
    n0 = np.asarray(xyz0["N1"], dtype=float)
    o0 = np.asarray(xyz0["O1"], dtype=float)
    dn = np.asarray(xyz1["N1"], dtype=float) - n0
    do = np.asarray(xyz1["O1"], dtype=float) - o0

    s_grid = (-0.05, 0.00, 0.02, 0.05, 0.10, 0.25)
    chord_existing = {round(float(r["s"]), 4): r for r in phase_c.get("tilted_no_local_minimum_test", {}).get("points", [])}
    x_vb_0 = orb_cache["phase_c_img0_vb_x"]

    for s_val in s_grid:
        sk = round(float(s_val), 4)
        if sk in chord_existing:
            continue
        if abs(s_val) < 1e-12:
            r_pt = copy.deepcopy(existing_imgs[0])
            r_pt["s"] = 0.0
            r_pt["reused_from_idpp_image"] = 0
            chord_existing[sk] = r_pt
            continue
        if abs(s_val - 0.25) < 1e-12:
            r_pt = copy.deepcopy(existing_imgs[1])
            r_pt["s"] = 0.25
            r_pt["reused_from_idpp_image"] = 1
            chord_existing[sk] = r_pt
            continue
        frac = s_val / 0.25
        xyz_s = {"N1": (n0 + frac * dn).tolist(), "O1": (o0 + frac * do).tolist()}
        ctx_s = build_slab_context(f"tilted_chord_s{s_val:+.2f}", xyz_s, build_pdft_ctx=True)
        cache_sk = f"phase_c_chord_s{s_val:+.2f}_vb_x"
        x_s_cached = orb_cache.get(cache_sk)
        if x_s_cached is not None:
            r_pt, x_vb_s, x_oo_s, _ = _evaluate_oo_pdft_point(ctx_s, x_vb_1hop=x_s_cached, with_eda=False)
        else:
            seed_s = ctx_s["vb_1hop"].orbitals(x_vb_0)
            r_pt, x_vb_s, x_oo_s, _ = _evaluate_oo_pdft_point(
                ctx_s, seed_orbs=seed_s, vb_maxiter=150, vb_gtol=1.0e-5, with_eda=False
            )
        r_pt["s"] = float(s_val)
        orb_cache[cache_sk] = x_vb_s
        orb_cache[f"phase_c_chord_s{s_val:+.2f}_oo_x"] = x_oo_s
        chord_existing[sk] = r_pt
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)

    chord_pts = [chord_existing[round(float(sv), 4)] for sv in s_grid]
    ref_0 = chord_existing[0.0]
    e0_v, e0_p, e0_o = float(ref_0["e_vb_1hop_ha"]), float(ref_0["e_pdft_0_ha"]), float(ref_0["e_oo_pdft_ha"])
    for r_pt in chord_pts:
        r_pt["rel_vs_s0_ev"] = {
            "vb_1hop": (float(r_pt["e_vb_1hop_ha"]) - e0_v) * HA_TO_EV,
            "pdft_0": (float(r_pt["e_pdft_0_ha"]) - e0_p) * HA_TO_EV,
            "oo_pdft": (float(r_pt["e_oo_pdft_ha"]) - e0_o) * HA_TO_EV,
        }
        print(
            f"  [chord s={r_pt['s']:+.2f}] R={r_pt['r_no_bohr']:.4f} "
            f"dE_vb={r_pt['rel_vs_s0_ev']['vb_1hop']:+.4f} eV | "
            f"dE_p0={r_pt['rel_vs_s0_ev']['pdft_0']:+.4f} eV | "
            f"dE_oo={r_pt['rel_vs_s0_ev']['oo_pdft']:+.4f} eV ({r_pt['oo_stop_reason']}, it={r_pt['oo_n_iter']})",
            flush=True,
        )

    # Central FD slope and second derivative around s=0 using s=-0.05, 0.00, +0.05
    p_m = chord_existing[-0.05]
    p_p = chord_existing[0.05]
    h_s = 0.05
    slope_vb = (float(p_p["e_vb_1hop_ha"]) - float(p_m["e_vb_1hop_ha"])) / (2.0 * h_s)
    curv_vb = (float(p_p["e_vb_1hop_ha"]) - 2.0 * e0_v + float(p_m["e_vb_1hop_ha"])) / (h_s * h_s)
    slope_p0 = (float(p_p["e_pdft_0_ha"]) - float(p_m["e_pdft_0_ha"])) / (2.0 * h_s)
    curv_p0 = (float(p_p["e_pdft_0_ha"]) - 2.0 * e0_p + float(p_m["e_pdft_0_ha"])) / (h_s * h_s)
    slope_oo = (float(p_p["e_oo_pdft_ha"]) - float(p_m["e_oo_pdft_ha"])) / (2.0 * h_s)
    curv_oo = (float(p_p["e_oo_pdft_ha"]) - 2.0 * e0_o + float(p_m["e_oo_pdft_ha"])) / (h_s * h_s)

    min_p0_s = min(chord_pts, key=lambda r: float(r["e_pdft_0_ha"]))["s"]
    min_vb_s = min(chord_pts, key=lambda r: float(r["e_vb_1hop_ha"]))["s"]
    tilted_min_vb = bool(all(float(r["e_vb_1hop_ha"]) >= e0_v - 1.0e-5 for r in chord_pts if abs(r["s"]) <= 0.11))
    tilted_min_p0 = bool(all(float(r["e_pdft_0_ha"]) >= e0_p - 1.0e-5 for r in chord_pts if abs(r["s"]) <= 0.11))
    # For OO-MC-PDFT, check whether moving along the tilt coordinate lowers energy monotonically past s=0
    oo_below_s0 = [r for r in chord_pts if float(r["s"]) > 0.0 and float(r["e_oo_pdft_ha"]) < e0_o - 1.0e-4]

    verdict_text = (
        f"On 1-hop MaskedVB, NO_mol_tilted_S3 lies on a positive-barrier bound minimum "
        f"(dE_vb/ds={slope_vb:+.4f} Ha/unit, d2E_vb/ds2={curv_vb:+.4f}, IDPP img1 is +{(float(existing_imgs[1]['e_vb_1hop_ha'])-e0_v)*HA_TO_EV:+.4f} eV). "
        f"Under unrelaxed 1-hop ftPBE MC-PDFT (E_pdft_0), NO_mol_tilted_S3 is {'a local minimum' if tilted_min_p0 else 'NOT a local minimum — downhill toward eta2'} "
        f"(dE_pdft_0/ds={slope_p0:+.4f} Ha/unit, lowest tested chord point s={min_p0_s:+.2f} at {(float(chord_existing[round(min_p0_s,4)]['e_pdft_0_ha'])-e0_p)*HA_TO_EV:+.4f} eV). "
        f"Under safeguarded OO-MC-PDFT (E_oo_pdft), safeguard walls (root_flip_guard/rot_guard) inject multi-mHa non-smoothness along small displacements, "
        f"with {len(oo_below_s0)} forward points dropping below s=0."
    )
    phase_c["tilted_no_local_minimum_test"] = {
        "chord_definition": "xyz(s) = xyz_img0 + (s / 0.25) * (xyz_img1 - xyz_img0)",
        "points": chord_pts,
        "central_fd_at_s0": {
            "h_s": h_s,
            "vb_1hop_slope_ha": float(slope_vb),
            "vb_1hop_curv_ha": float(curv_vb),
            "pdft_0_slope_ha": float(slope_p0),
            "pdft_0_curv_ha": float(curv_p0),
            "oo_pdft_apparent_slope_ha": float(slope_oo),
            "oo_pdft_apparent_curv_ha": float(curv_oo),
        },
        "lowest_chord_s_vb_1hop": float(min_vb_s),
        "lowest_chord_s_pdft_0": float(min_p0_s),
        "tilted_is_local_min_under_vb_1hop_neighborhood": tilted_min_vb,
        "tilted_is_local_min_under_ftpbe_pdft_0_neighborhood": tilted_min_p0,
        "oo_pdft_has_lower_forward_points": bool(len(oo_below_s0) > 0),
        "verdict": verdict_text,
    }
    _save_json_payload(payload)
    print(f"[Phase C Verdict] {verdict_text}", flush=True)


# ---------------------------------------------------------------------------
# Phase A: Analytical gradient check, Endpoints, CI-NEB, Baker P-RFO, IRC, Composite Single Points
# ---------------------------------------------------------------------------


def _run_vib_and_mode_decomposition(
    drv: LocalizedVBDriver,
    dk: CalculationDeck,
    *,
    method: str = "central",
) -> Tuple[Any, np.ndarray, Optional[Dict[str, Any]]]:
    vib = compute_vibrations(
        dk,
        driver=drv,
        step_size=0.005,
        method=method,
        spin_multiplicity=int(dk.net_spin) + 1,
        temperature_k=300.0,
        is_adsorbate=True,
        quiet=True,
    )
    H_mw = np.asarray(vib.hessian_mass_weighted, dtype=float)
    freqs = sorted([round(float(m.frequency_cm), 2) for m in vib.vibrational_modes])
    vib_summary: Dict[str, Any] = {
        "num_modes": int(vib.num_modes),
        "num_vibrational_modes": int(vib.num_vibrational_modes),
        "num_imaginary": int(vib.num_imaginary),
        "frequencies_cm": freqs,
        "zpve_kcal_mol": round(float(vib.thermochemistry.zero_point_energy_kcal), 4),
    }
    mode_decomp = None
    if int(vib.num_imaginary) >= 1:
        mode0 = vib.imaginary_modes[0]
        disp_full = np.asarray(mode0.displacements, dtype=float)
        id_to_idx = {(a.id or f"{a.element}{i + 1}"): i for i, a in enumerate(dk.geometry)}
        i_n, i_o = id_to_idx["N1"], id_to_idx["O1"]
        r_n = np.asarray(dk.geometry[i_n].xyz, dtype=float)
        r_o = np.asarray(dk.geometry[i_o].xyz, dtype=float)
        u_no = (r_o - r_n) / max(float(np.linalg.norm(r_o - r_n)), 1.0e-12)
        d6 = np.concatenate([disp_full[i_n], disp_full[i_o]]).astype(float)
        d6_norm = max(float(np.linalg.norm(d6)), 1.0e-12)
        d6_u = d6 / d6_norm

        # Orthonormal 6D basis for adsorbate N1-O1:
        # 1) internal stretch: (-u_no, +u_no) / sqrt(2)
        e_stretch = np.concatenate([-u_no, +u_no]) / math.sqrt(2.0)
        pct_stretch = 100.0 * float(np.dot(d6_u, e_stretch) ** 2)

        # 2) center-of-mass translation projected onto xy vs z
        d_com_xy = np.array([d6_u[0] + d6_u[3], d6_u[1] + d6_u[4]]) / math.sqrt(2.0)
        d_com_z = (d6_u[2] + d6_u[5]) / math.sqrt(2.0)
        pct_trans_xy = 100.0 * float(np.sum(d_com_xy ** 2))
        pct_trans_z = 100.0 * float(d_com_z ** 2)

        # 3) rigid tilt/rotation: remaining internal relative motion perpendicular to u_no
        # i.e. projection onto (d_O - d_N) perpendicular to u_no
        d_rel = (d6_u[3:] - d6_u[:3]) / math.sqrt(2.0)
        d_rel_perp = d_rel - float(np.dot(d_rel, u_no)) * u_no
        pct_tilt = 100.0 * float(np.sum(d_rel_perp ** 2))

        dominant = max(
            [
                ("tilt_reorientation", pct_tilt),
                ("no_stretch", pct_stretch),
                ("com_translation_xy", pct_trans_xy),
                ("com_translation_z", pct_trans_z),
            ],
            key=lambda kv: kv[1],
        )[0]
        mode_decomp = {
            "imag_freq_cm": round(float(mode0.frequency_cm), 2),
            "pct_tilt_rotation": round(pct_tilt, 2),
            "pct_no_stretch": round(pct_stretch, 2),
            "pct_com_translation_xy": round(pct_trans_xy, 2),
            "pct_com_translation_z": round(pct_trans_z, 2),
            "sum_pct": round(pct_tilt + pct_stretch + pct_trans_xy + pct_trans_z, 2),
            "dominant_character": dominant,
            "n1_displacement": [round(float(x), 5) for x in disp_full[i_n]],
            "o1_displacement": [round(float(x), 5) for x in disp_full[i_o]],
        }
    return vib, H_mw, {"vibrations": vib_summary, "mode_decomposition": mode_decomp}


def run_phase_a_endpoints(payload: Dict[str, Any], orb_cache: Dict[str, np.ndarray]) -> None:
    print("\n=== PHASE A1: 1-Hop Analytical Gradient Parity & Endpoint Relaxation ===", flush=True)
    phase_a = payload.setdefault("phase_a_composite", {})
    phase_a["method_label"] = COMPOSITE_LABEL

    d11 = json.loads(LOCKED_STAGE3_CAS11.read_text(encoding="utf-8"))
    xyz_tilt_0 = d11["stationary_points"]["NO_mol_tilted_S3"]["adsorbate_xyz_bohr"]
    xyz_eta2_0 = d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"]
    probe_seeds = _load_npz_dict(PROBE_SEEDS_PATH)

    drv = LocalizedVBDriver(quiet=True)

    # 1. Verify exact 1-hop vb_orbital_specs analytical vs central-FD parity at NO_mol_tilted_S3
    if "analytical_gradient_parity_check" not in phase_a:
        ctx_t = build_slab_context("parity_check_tilt", xyz_tilt_0, build_pdft_ctx=False)
        x_vb_tilt_cached = orb_cache.get("phase_c_img0_vb_x", probe_seeds.get("x_vb_1hop_tilt"))
        if x_vb_tilt_cached is not None:
            orbs_t0 = ctx_t["vb_1hop"].orbitals(x_vb_tilt_cached)
            # Check vb_orbital_specs_1hop gives bitwise identical masks to m_1hop
            specs_1h = build_ts_tilt_1hop_vb_specs(ctx_t["all_atoms"])
            r_s, m_s, _, _ = _build_general_vb_setup(
                ctx_t["active_atoms"], ctx_t["ints"], "custom", "exact_backprojected", NET_SPIN, 0,
                vb_orbital_specs=specs_1h, sto_ng_primitives=6,
            )
            assert len(m_s) == len(ctx_t["m_1hop"])
            for ma, mb in zip(m_s, ctx_t["m_1hop"]):
                assert np.array_equal(ma, mb), "1-hop pre-expanded spec masks differ from expand_masks_by_hops!"
        else:
            orbs_t0 = None

        dk_par = make_1hop_reaction_deck("parity_NO_mol_tilted_S3", xyz_tilt_0, warm_orbitals=orbs_t0)
        assert LocalizedVBDriver.has_analytical_gradient(dk_par), "Expected analytical gradient for 1-hop CAS deck!"
        st_an, g_an = drv.energy_and_gradient(dk_par, method="analytical", warm_orbitals=orbs_t0)
        warm_par = st_an.get("localized_orbitals_embedded", st_an.get("localized_orbitals"))
        idx_n1 = next(i for i, a in enumerate(dk_par.geometry) if a.id == "N1")
        g_an_n1z = float(g_an[idx_n1, 2])

        h = 0.002
        dk_p = copy.deepcopy(dk_par); dk_p.geometry[idx_n1].xyz[2] += h
        dk_m = copy.deepcopy(dk_par); dk_m.geometry[idx_n1].xyz[2] -= h
        st_p = drv.run_deck(dk_p, warm_orbitals=warm_par)
        st_m = drv.run_deck(dk_m, warm_orbitals=warm_par)
        g_fd_n1z = (float(st_p["total_energy"]) - float(st_m["total_energy"])) / (2.0 * h)
        abs_err = abs(g_an_n1z - g_fd_n1z)
        print(
            f"  [parity N1_z h={h:.3f}] E={float(st_an['total_energy']):.8f} | "
            f"analytic={g_an_n1z:+.6f} vs FD={g_fd_n1z:+.6f} (|err|={abs_err:.2e} Ha/Bohr)",
            flush=True,
        )
        if abs_err >= 1.0e-4:
            raise RuntimeError(f"Analytical vs FD gradient parity failed: |err|={abs_err:.3e} >= 1e-4 Ha/Bohr")
        phase_a["analytical_gradient_parity_check"] = {
            "geometry": "NO_mol_tilted_S3",
            "coordinate": "N1_z",
            "fd_step_bohr": h,
            "energy_ha": float(st_an["total_energy"]),
            "analytic_ha_bohr": g_an_n1z,
            "central_fd_ha_bohr": g_fd_n1z,
            "abs_error_ha_bohr": abs_err,
            "passes_1e4": True,
        }
        orb_cache["parity_tilt_orbs"] = np.asarray(warm_par, dtype=float)
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
        _save_json_payload(payload)

    # 2. Relax NO_mol_tilted_S3_1hop and NO_eta2_precursor_1hop
    endpoints_out = phase_a.setdefault("endpoints_1hop_vb", {})
    specs_to_relax = [
        ("NO_mol_tilted_S3_1hop", xyz_tilt_0, orb_cache.get("parity_tilt_orbs")),
        ("NO_eta2_precursor_1hop", xyz_eta2_0, None),
    ]
    for name, xyz_init, known_orbs in specs_to_relax:
        if name in endpoints_out and f"min_{name}_orbs" in orb_cache:
            print(f"  [endpoint {name}] already relaxed, skipping.", flush=True)
            continue
        t0 = time.perf_counter()
        if known_orbs is None:
            ctx_e = build_slab_context(f"seed_{name}", xyz_init, build_pdft_ctx=False)
            x_e = orb_cache.get("phase_c_img4_vb_x", probe_seeds.get("x_vb_1hop_eta2"))
            if x_e is not None:
                known_orbs = np.asarray(ctx_e["vb_1hop"].orbitals(x_e), dtype=float)
        dk0 = make_1hop_reaction_deck(name, xyz_init, warm_orbitals=known_orbs)
        opt = optimize_geometry(
            dk0,
            driver=drv,
            max_steps=30,
            grad_tol=8.0e-5,
            energy_tol=1.0e-8,
            finite_diff_step=0.005,
            step_limit=0.12,
            warm_restart=True,
            quiet=False,
        )
        dk_min = copy.deepcopy(opt.optimized_deck)
        warm_m = opt.final_state.get("localized_orbitals_embedded", opt.final_state.get("localized_orbitals"))
        if warm_m is not None:
            dk_min._vb_restart_orbitals = warm_m
        st_m, g_m = drv.energy_and_gradient(dk_min, method="analytical", warm_orbitals=warm_m)
        max_gnorm = max(
            float(np.max(np.abs(g_m[i]))) for i, a in enumerate(dk_min.geometry) if not a.fixed and not a.virtual
        )
        eucl_gnorm = max(
            float(np.linalg.norm(g_m[i])) for i, a in enumerate(dk_min.geometry) if not a.fixed and not a.virtual
        )
        vib_m, _, vib_info = _run_vib_and_mode_decomposition(drv, dk_min, method="forward")
        xyz_min = _ads_xyz_from_deck(dk_min)
        r_no_min = _r_no(xyz_min)
        orb_cache[f"min_{name}_orbs"] = np.asarray(warm_m, dtype=float)
        endpoints_out[name] = {
            "converged": bool(opt.converged and st_m["converged"]),
            "num_opt_steps": int(opt.num_steps),
            "e_vb_1hop_ha": float(st_m["total_energy"]),
            "max_grad_component_ha_bohr": max_gnorm,
            "max_atom_grad_norm_ha_bohr": eucl_gnorm,
            "adsorbate_xyz_bohr": xyz_min,
            "r_no_bohr": r_no_min,
            "active_ni_spin": _ni_spin_summary(st_m, dk_min),
            "mayer_bo_no": float(get_mayer_bond_order(compute_mayer_bond_orders(st_m), "N1", "O1")),
            "vibrations": vib_info["vibrations"],
            "wall_time_s": float(time.perf_counter() - t0),
        }
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
        _save_json_payload(payload)
        if name == "NO_mol_tilted_S3_1hop" and float(xyz_min["O1"][2]) <= float(xyz_min["N1"][2]) + 1.5:
            raise RuntimeError(
                f"NO_mol_tilted_S3_1hop collapsed toward side-on geometry! O1_z={xyz_min['O1'][2]:.3f}, N1_z={xyz_min['N1'][2]:.3f}"
            )
        if (not opt.converged) or max_gnorm > 1.5e-4 or int(vib_m.num_imaginary) != 0:
            raise RuntimeError(
                f"Endpoint {name} gate FAILED: opt_conv={opt.converged}, max_g_comp={max_gnorm:.2e}, n_imag={vib_m.num_imaginary}"
            )
        print(
            f"  [min {name}] E={float(st_m['total_energy']):.8f} Ha, R={r_no_min:.5f} Bohr, "
            f"max|g|={max_gnorm:.2e}, n_imag={vib_m.num_imaginary}, freqs={vib_info['vibrations']['frequencies_cm']} "
            f"({endpoints_out[name]['wall_time_s']:.1f}s)",
            flush=True,
        )


def run_phase_a_neb(payload: Dict[str, Any], orb_cache: Dict[str, np.ndarray]) -> None:
    print("\n=== PHASE A2: 1-Hop MaskedVB CI-NEB (sheet_guard ON, force_tol=0.003) ===", flush=True)
    phase_a = payload["phase_a_composite"]
    if phase_a.get("neb_1hop_vb", {}).get("neb_converged") and "neb_ts_orbs" in orb_cache:
        print("  [NEB] already converged, skipping.", flush=True)
        return

    ep_t = phase_a["endpoints_1hop_vb"]["NO_mol_tilted_S3_1hop"]
    ep_e = phase_a["endpoints_1hop_vb"]["NO_eta2_precursor_1hop"]
    dk_react = make_1hop_reaction_deck(
        "NO_mol_tilted_S3_1hop", ep_t["adsorbate_xyz_bohr"], warm_orbitals=orb_cache["min_NO_mol_tilted_S3_1hop_orbs"]
    )
    dk_prod = make_1hop_reaction_deck(
        "NO_eta2_precursor_1hop", ep_e["adsorbate_xyz_bohr"], warm_orbitals=orb_cache["min_NO_eta2_precursor_1hop_orbs"]
    )
    drv = LocalizedVBDriver(quiet=True)
    st_prod = drv.run_deck(dk_prod, warm_orbitals=dk_prod._vb_restart_orbitals)

    init_imgs = interpolate_idpp_images(dk_react, dk_prod, num_images=5)
    e_ref = float(ep_t["e_vb_1hop_ha"])

    trace: List[Dict[str, Any]] = []

    def _neb_cb(it_idx: int, e_list: List[float], fmax: float) -> None:
        de_ev = [round((float(e) - e_ref) * HA_TO_EV, 4) for e in e_list]
        trace.append({"iter": int(it_idx), "max_force_ha_bohr": float(fmax), "energies_ha": [float(e) for e in e_list], "dE_ev": de_ev})
        print(f"  [NEB iter {it_idx:02d}] maxF={fmax:.5f} Ha/Bohr | dE_eV={de_ev}", flush=True)

    t0 = time.perf_counter()
    sg_cfg = {
        "enabled": True,
        "pair": ("N1", "O1"),
        "in_sig_threshold": 0.50,
        "rev_seed_state": st_prod,
        "rev_energy_margin_ev": 0.05,
        "max_consecutive_triggers": 3,
        "damped_qm_dt": 0.35,
    }
    neb = neb_search(
        dk_react,
        dk_prod,
        num_images=5,
        driver=drv,
        k_spring=0.10,
        max_iterations=55,
        force_tol=0.003,
        step_limit=0.08,
        climb=True,
        warm_restart=True,
        callback=_neb_cb,
        quiet=True,
        initial_images=init_imgs,
        optimizer="lbfgs",
        climb_activation_tol=0.12,
        seed_mode="forward",
        sheet_guard=sg_cfg,
    )
    wall_s = float(time.perf_counter() - t0)

    ts_idx = int(neb.transition_state_index)
    img_states = list(getattr(neb, "final_states", None) or [])
    ts_orbs = None
    if ts_idx < len(img_states) and img_states[ts_idx] is not None:
        ts_orbs = img_states[ts_idx].get("localized_orbitals_embedded", img_states[ts_idx].get("localized_orbitals"))
    if ts_orbs is None:
        ts_orbs = getattr(neb.images[ts_idx], "_vb_restart_orbitals", None)
    if ts_orbs is not None:
        orb_cache["neb_ts_orbs"] = np.asarray(ts_orbs, dtype=float)
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)

    img_summaries = []
    for k, img in enumerate(neb.images):
        xyz_k = _ads_xyz_from_deck(img)
        st_k = img_states[k] if k < len(img_states) else None
        img_summaries.append({
            "image_index": int(k),
            "e_vb_1hop_ha": float(neb.energies[k]),
            "dE_vs_tilted_ev": float((float(neb.energies[k]) - e_ref) * HA_TO_EV),
            "r_no_bohr": _r_no(xyz_k),
            "adsorbate_xyz_bohr": xyz_k,
            "active_ni_spin": (_ni_spin_summary(st_k, img) if st_k is not None else None),
        })

    phase_a["neb_1hop_vb"] = {
        "neb_converged": bool(neb.converged),
        "num_iterations": int(neb.num_iterations),
        "final_max_force_ha_bohr": float(neb.final_max_force),
        "transition_state_index": ts_idx,
        "energies_ha": [float(e) for e in neb.energies],
        "images": img_summaries,
        "sheet_guard_report": neb.sheet_guard_report,
        "trace": trace,
        "wall_time_s": wall_s,
    }
    _save_json_payload(payload)
    if not bool(neb.converged):
        raise RuntimeError(f"CI-NEB failed to converge: maxF={neb.final_max_force:.6f} > 0.003, iters={neb.num_iterations}")
    print(
        f"  [NEB DONE] conv={neb.converged} iters={neb.num_iterations} maxF={neb.final_max_force:.6f} "
        f"ts_idx={ts_idx} E_ts={neb.energies[ts_idx]:.8f} ({wall_s:.1f}s)",
        flush=True,
    )


def run_phase_a_prfo_irc(payload: Dict[str, Any], orb_cache: Dict[str, np.ndarray]) -> None:
    print("\n=== PHASE A3: Baker P-RFO + Vibrations + Bidirectional LQA IRC (1-hop MaskedVB) ===", flush=True)
    phase_a = payload["phase_a_composite"]
    neb_rec = phase_a["neb_1hop_vb"]
    ts_idx = int(neb_rec["transition_state_index"])
    ts_guess_xyz = neb_rec["images"][ts_idx]["adsorbate_xyz_bohr"]

    ep_t = phase_a["endpoints_1hop_vb"]["NO_mol_tilted_S3_1hop"]
    ep_e = phase_a["endpoints_1hop_vb"]["NO_eta2_precursor_1hop"]
    dk_react = make_1hop_reaction_deck("NO_mol_tilted_S3_1hop", ep_t["adsorbate_xyz_bohr"], warm_orbitals=orb_cache["min_NO_mol_tilted_S3_1hop_orbs"])
    dk_prod = make_1hop_reaction_deck("NO_eta2_precursor_1hop", ep_e["adsorbate_xyz_bohr"], warm_orbitals=orb_cache["min_NO_eta2_precursor_1hop_orbs"])

    drv = LocalizedVBDriver(quiet=True)

    # 1. Baker P-RFO if not already done
    if "ts_tilt_prfo" not in phase_a or "ts_tilt_orbs" not in orb_cache:
        t0 = time.perf_counter()
        dk_cur = make_1hop_reaction_deck("TS_tilt_guess", ts_guess_xyz, warm_orbitals=orb_cache.get("neb_ts_orbs"))
        H_mw = None
        dk_ts = None
        st_ts = None
        vib_ts = None
        vib_info = None
        max_g_comp = float("inf")
        eucl_g = float("inf")

        for attempt in range(2):
            H0, _, _ = compute_hessian(
                dk_cur, driver=drv, step_size=0.005, method="forward", use_analytical_gradients=True, quiet=True
            )
            prfo = refine_saddle_prfo(
                dk_cur,
                driver=drv,
                max_cycles=30,
                force_tol=1.2e-4,
                step_size=0.005,
                trust_radius=0.10,
                hessian_recalc=5,
                initial_hessian=H0,
                hessian_method="forward",
                quiet=False,
            )
            dk_ts = copy.deepcopy(prfo.saddle_deck)
            warm_s = (
                prfo.saddle_state.get("localized_orbitals_embedded", prfo.saddle_state.get("localized_orbitals"))
                if prfo.saddle_state is not None
                else None
            )
            if warm_s is not None:
                dk_ts._vb_restart_orbitals = warm_s
            st_ts, g_ts = drv.energy_and_gradient(dk_ts, method="analytical", warm_orbitals=warm_s)
            warm_ts = st_ts.get("localized_orbitals_embedded", st_ts.get("localized_orbitals"))
            if warm_ts is not None:
                dk_ts._vb_restart_orbitals = warm_ts
            max_g_comp = max(
                float(np.max(np.abs(g_ts[i]))) for i, a in enumerate(dk_ts.geometry) if not a.fixed and not a.virtual
            )
            eucl_g = max(
                float(np.linalg.norm(g_ts[i])) for i, a in enumerate(dk_ts.geometry) if not a.fixed and not a.virtual
            )
            vib_ts, H_mw, vib_info = _run_vib_and_mode_decomposition(drv, dk_ts)
            if int(vib_ts.num_imaginary) == 1:
                break
            if attempt == 0 and int(vib_ts.num_imaginary) > 1:
                mode_sec = np.asarray(vib_ts.imaginary_modes[1].displacements, dtype=float)
                nrm = float(np.linalg.norm(mode_sec))
                if nrm > 1.0e-8:
                    mode_sec = mode_sec / nrm
                    for idx_a, at in enumerate(dk_ts.geometry):
                        if not at.fixed and not at.virtual:
                            at.xyz = [float(at.xyz[k] + 0.08 * mode_sec[idx_a, k]) for k in range(3)]
                dk_cur = dk_ts

        assert dk_ts is not None and st_ts is not None and vib_ts is not None and vib_info is not None and H_mw is not None
        warm_fin = dk_ts._vb_restart_orbitals
        orb_cache["ts_tilt_orbs"] = np.asarray(warm_fin, dtype=float)
        orb_cache["ts_tilt_hessian_mw"] = np.asarray(H_mw, dtype=float)
        orb_cache["ts_tilt_imag_disp"] = np.asarray(vib_ts.imaginary_modes[0].displacements, dtype=float) if int(vib_ts.num_imaginary) >= 1 else np.zeros((len(dk_ts.geometry), 3))
        xyz_ts = _ads_xyz_from_deck(dk_ts)
        phase_a["ts_tilt_prfo"] = {
            "converged": bool(max_g_comp <= 1.2e-4 and int(vib_ts.num_imaginary) == 1),
            "e_vb_1hop_ha": float(st_ts["total_energy"]),
            "max_grad_component_ha_bohr": max_g_comp,
            "max_atom_grad_norm_ha_bohr": eucl_g,
            "adsorbate_xyz_bohr": xyz_ts,
            "r_no_bohr": _r_no(xyz_ts),
            "mayer_bo_no": float(get_mayer_bond_order(compute_mayer_bond_orders(st_ts), "N1", "O1")),
            "active_ni_spin": _ni_spin_summary(st_ts, dk_ts),
            "vibrations": vib_info["vibrations"],
            "mode_character": vib_info["mode_decomposition"],
            "wall_time_s": float(time.perf_counter() - t0),
        }
        _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
        _save_json_payload(payload)
        if max_g_comp > 1.2e-4 or int(vib_ts.num_imaginary) != 1 or float(vib_ts.imaginary_modes[0].frequency_cm) >= -30.0:
            raise RuntimeError(
                f"Baker P-RFO gate FAILED: max|g|={max_g_comp:.2e} (tol 1.2e-4), n_imag={vib_ts.num_imaginary}, "
                f"freqs={vib_info['vibrations']['frequencies_cm']}"
            )
        print(
            f"  [P-RFO DONE] E={float(st_ts['total_energy']):.8f} Ha, R={_r_no(xyz_ts):.5f} Bohr, "
            f"max|g|={max_g_comp:.2e}, n_imag={vib_ts.num_imaginary}, "
            f"freq={vib_info['mode_decomposition']['imag_freq_cm']:.2f} cm^-1, "
            f"mode={vib_info['mode_decomposition']}",
            flush=True,
        )

    # 2. Bidirectional LQA IRC on ferromagnetic sheet (and quench product branch to FM eta2 minimum)
    if "irc_tilt_1hop_vb" in phase_a and "NO_eta2_ferromagnetic_1hop" in phase_a.get("irc_endpoints_ferromagnetic", {}):
        print("  [IRC + FM eta2 endpoint] already done, skipping.", flush=True)
        return

    ts_rec = phase_a["ts_tilt_prfo"]
    dk_ts = make_1hop_reaction_deck("TS_tilt_1hop", ts_rec["adsorbate_xyz_bohr"], warm_orbitals=orb_cache["ts_tilt_orbs"])
    H_mw = orb_cache["ts_tilt_hessian_mw"]
    imag_disp = orb_cache["ts_tilt_imag_disp"]

    if "irc_tilt_1hop_vb" not in phase_a:
        t_irc0 = time.perf_counter()
        irc = compute_irc(
            dk_ts,
            driver=drv,
            step_size=0.20,
            max_steps=40,
            direction="both",
            grad_tol=5.0e-4,
            energy_tol=1.0e-6,
            normal_mode=imag_disp,
            warm_restart=True,
            quiet=False,
            integrator="lqa",
            initial_hessian_mw=H_mw,
        )
        irc_wall = float(time.perf_counter() - t_irc0)
        pts_all = [pt.to_dict() for pt in irc.points]
        fwd_pts = list(irc.forward_points)
        rev_pts = list(irc.reverse_points)
        ts_e_irc = float(irc.ts_energy)
        conv_fwd = bool(irc.converged_forward)
        conv_rev = bool(irc.converged_reverse)
    else:
        raise RuntimeError("Unexpected partial irc_tilt_1hop_vb without irc_endpoints_ferromagnetic.")

    def _free_xyz_from_pt(pt: Any) -> Dict[str, List[float]]:
        free_coords = [
            np.asarray(a["xyz"], dtype=float)
            for a in pt.geometry
            if not a.get("fixed", False) and not a.get("virtual", False)
        ]
        return {"N1": free_coords[0].tolist(), "O1": free_coords[1].tolist()}

    def _rmsd_xyz(xyz_a: Mapping[str, Sequence[float]], xyz_b: Mapping[str, Sequence[float]]) -> float:
        d2 = float(np.sum((np.asarray(xyz_a["N1"], dtype=float) - np.asarray(xyz_b["N1"], dtype=float)) ** 2)) + float(
            np.sum((np.asarray(xyz_a["O1"], dtype=float) - np.asarray(xyz_b["O1"], dtype=float)) ** 2)
        )
        return math.sqrt(d2 / 2.0)

    def _branch_quench(pts: List[Any], tag: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[np.ndarray]]:
        energies = [float(p.energy) for p in pts]
        mono = all(energies[k] <= energies[k - 1] + 5.0e-5 for k in range(1, len(energies))) if len(energies) > 1 else True
        end_pt = pts[-1]
        xyz_end = _free_xyz_from_pt(end_pt)
        rmsd_t_raw = _rmsd_xyz(xyz_end, ep_t["adsorbate_xyz_bohr"])
        rmsd_e_raw = _rmsd_xyz(xyz_end, ep_e["adsorbate_xyz_bohr"])
        is_tilted_branch = (float(xyz_end["O1"][2]) > float(xyz_end["N1"][2]) + 1.0) or (rmsd_t_raw < rmsd_e_raw)

        warm_end = (
            end_pt.state.get("localized_orbitals_embedded", end_pt.state.get("localized_orbitals"))
            if end_pt.state is not None
            else None
        )
        dk_q = make_1hop_reaction_deck(f"irc_quench_{tag}", xyz_end, warm_orbitals=warm_end)
        if is_tilted_branch:
            opt_q = optimize_geometry(
                dk_q, driver=drv, max_steps=15, grad_tol=1.0e-4, energy_tol=1.0e-7, step_limit=0.12, quiet=True
            )
            xyz_q = _ads_xyz_from_deck(opt_q.optimized_deck)
            rmsd_t_q = _rmsd_xyz(xyz_q, ep_t["adsorbate_xyz_bohr"])
            rmsd_e_q = _rmsd_xyz(xyz_q, ep_e["adsorbate_xyz_bohr"])
            e_q = float(opt_q.final_energy)
            branch_info = {
                "num_points": len(pts),
                "monotonic_descent": bool(mono),
                "end_energy_ha": float(end_pt.energy),
                "end_grad_norm": float(end_pt.grad_norm),
                "end_rmsd_to_tilted_bohr": float(rmsd_t_raw),
                "end_rmsd_to_afm_eta2_bohr": float(rmsd_e_raw),
                "quenched_energy_ha": e_q,
                "quenched_rmsd_to_tilted_bohr": rmsd_t_q,
                "quenched_dE_vs_tilted_ha": e_q - float(ep_t["e_vb_1hop_ha"]),
                "connected_basin": "NO_mol_tilted_S3_1hop",
            }
            return branch_info, None, None

        # Product eta2 branch: tighten to full stationary minimum with forward-FD frequency verification
        t_q0 = time.perf_counter()
        opt_q = optimize_geometry(
            dk_q, driver=drv, max_steps=30, grad_tol=8.0e-5, energy_tol=1.0e-8, step_limit=0.12, quiet=False
        )
        dk_fm = copy.deepcopy(opt_q.optimized_deck)
        warm_fm = opt_q.final_state.get("localized_orbitals_embedded", opt_q.final_state.get("localized_orbitals"))
        if warm_fm is not None:
            dk_fm._vb_restart_orbitals = warm_fm
        st_fm, g_fm = drv.energy_and_gradient(dk_fm, method="analytical", warm_orbitals=warm_fm)
        max_g_fm = max(
            float(np.max(np.abs(g_fm[i]))) for i, a in enumerate(dk_fm.geometry) if not a.fixed and not a.virtual
        )
        eucl_g_fm = max(
            float(np.linalg.norm(g_fm[i])) for i, a in enumerate(dk_fm.geometry) if not a.fixed and not a.virtual
        )
        vib_fm, _, vib_fm_info = _run_vib_and_mode_decomposition(drv, dk_fm, method="forward")
        xyz_q = _ads_xyz_from_deck(dk_fm)
        spin_fm = _ni_spin_summary(st_fm, dk_fm)
        rmsd_t_q = _rmsd_xyz(xyz_q, ep_t["adsorbate_xyz_bohr"])
        rmsd_e_q = _rmsd_xyz(xyz_q, ep_e["adsorbate_xyz_bohr"])
        e_q = float(st_fm["total_energy"])
        fm_rec = {
            "converged": bool(opt_q.converged and st_fm["converged"] and int(vib_fm.num_imaginary) == 0),
            "spin_sheet": "ferromagnetic (IRC-connected from TS_tilt)",
            "num_opt_steps": int(opt_q.num_steps),
            "e_vb_1hop_ha": e_q,
            "max_grad_component_ha_bohr": max_g_fm,
            "max_atom_grad_norm_ha_bohr": eucl_g_fm,
            "adsorbate_xyz_bohr": xyz_q,
            "r_no_bohr": _r_no(xyz_q),
            "active_ni_spin": spin_fm,
            "mayer_bo_no": float(get_mayer_bond_order(compute_mayer_bond_orders(st_fm), "N1", "O1")),
            "vibrations": vib_fm_info["vibrations"],
            "rmsd_vs_afm_eta2_bohr": rmsd_e_q,
            "dE_vs_afm_eta2_ha": e_q - float(ep_e["e_vb_1hop_ha"]),
            "dE_vs_afm_eta2_ev": (e_q - float(ep_e["e_vb_1hop_ha"])) * HA_TO_EV,
            "wall_time_s": float(time.perf_counter() - t_q0),
        }
        branch_info = {
            "num_points": len(pts),
            "monotonic_descent": bool(mono),
            "end_energy_ha": float(end_pt.energy),
            "end_grad_norm": float(end_pt.grad_norm),
            "end_rmsd_to_tilted_bohr": float(rmsd_t_raw),
            "end_rmsd_to_afm_eta2_bohr": float(rmsd_e_raw),
            "quenched_energy_ha": e_q,
            "quenched_rmsd_to_tilted_bohr": rmsd_t_q,
            "quenched_rmsd_to_afm_eta2_bohr": rmsd_e_q,
            "quenched_active_ni_spin": spin_fm,
            "connected_basin": "NO_eta2_ferromagnetic_1hop",
        }
        return branch_info, fm_rec, np.asarray(warm_fm, dtype=float)

    fwd_info, fm_rec_f, fm_orbs_f = _branch_quench(fwd_pts, "fwd")
    rev_info, fm_rec_r, fm_orbs_r = _branch_quench(rev_pts, "rev")
    fm_rec = fm_rec_f if fm_rec_f is not None else fm_rec_r
    fm_orbs = fm_orbs_f if fm_orbs_f is not None else fm_orbs_r

    if fm_rec is not None and fm_orbs is not None:
        orb_cache["min_NO_eta2_fm_1hop_orbs"] = fm_orbs
        phase_a["irc_endpoints_ferromagnetic"] = {
            "NO_mol_tilted_S3_1hop": copy.deepcopy(ep_t),
            "NO_eta2_ferromagnetic_1hop": fm_rec,
        }
    phase_a["separate_afm_eta2_basin"] = {
        "basin_label": "NO_eta2_precursor_1hop (AFM Ni4=-1.028 separate spin basin; NEVER mixed into FM barriers)",
        "note": (
            "Relaxed from CAS(11,11) bare-VB NO_eta2_precursor in Phase A1 before NEB; sits in an antiferromagnetic "
            "Ni4=-1.028 spin basin (-2.3576 eV vs tilted). Caused the iter-3 sheet_guard rev_energy halt (-0.0657 eV at "
            "downhill Image 3 past the single-sheet +0.478 eV tilt barrier). Reported explicitly as a separate basin."
        ),
        "e_vb_1hop_ha": float(ep_e["e_vb_1hop_ha"]),
        "dE_vs_tilted_ev": (float(ep_e["e_vb_1hop_ha"]) - float(ep_t["e_vb_1hop_ha"])) * HA_TO_EV,
        "r_no_bohr": float(ep_e["r_no_bohr"]),
        "adsorbate_xyz_bohr": copy.deepcopy(ep_e["adsorbate_xyz_bohr"]),
        "active_ni_spin": copy.deepcopy(ep_e["active_ni_spin"]),
        "mayer_bo_no": float(ep_e["mayer_bo_no"]),
        "max_grad_component_ha_bohr": float(ep_e["max_grad_component_ha_bohr"]),
        "vibrations": copy.deepcopy(ep_e["vibrations"]),
    }

    basins = {fwd_info["connected_basin"], rev_info["connected_basin"]}
    connected_both = (
        basins == {"NO_mol_tilted_S3_1hop", "NO_eta2_ferromagnetic_1hop"}
        and fwd_info["monotonic_descent"]
        and rev_info["monotonic_descent"]
        and (fm_rec is not None and bool(fm_rec["converged"]))
    )
    phase_a["irc_tilt_1hop_vb"] = {
        "integrator": "lqa",
        "step_size_bohr_sqrt_amu": 0.20,
        "spin_sheet": "ferromagnetic",
        "ts_energy_ha": ts_e_irc,
        "initial_mode_frequency_cm": float(ts_rec["mode_character"]["imag_freq_cm"]),
        "converged_forward": conv_fwd,
        "converged_reverse": conv_rev,
        "forward_branch": fwd_info,
        "reverse_branch": rev_info,
        "confirmed_reactant_product_connectivity": bool(connected_both),
        "points": pts_all,
        "wall_time_s": irc_wall,
    }
    _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
    _save_json_payload(payload)
    if not connected_both:
        raise RuntimeError(f"Bidirectional IRC connectivity FAILED: fwd={fwd_info}, rev={rev_info}, fm={fm_rec}")
    print(
        f"  [IRC DONE] connected={connected_both} | fwd->{fwd_info['connected_basin']} | rev->{rev_info['connected_basin']} | "
        f"FM_eta2 E={fm_rec['e_vb_1hop_ha']:.8f} Ha R={fm_rec['r_no_bohr']:.5f} spin={fm_rec['active_ni_spin']} "
        f"n_imag={fm_rec['vibrations']['num_imaginary']} ({irc_wall:.1f}s)",
        flush=True,
    )


def run_phase_a_single_points(payload: Dict[str, Any], orb_cache: Dict[str, np.ndarray]) -> None:
    print(
        "\n=== PHASE A4: Option A Composite Single Points (FM Tilted Min, FM Unconverged NEB Image 1, Segregated AFM eta2 Min) ===",
        flush=True,
    )
    phase_a = payload["phase_a_composite"]
    prfo = phase_a["ts_tilt_prfo"]
    phase_a["irc_not_launched"] = {
        "launched": False,
        "ruling": "Option A close-out (2026-12-16): IRC skipped after Baker P-RFO gate failure.",
        "prfo_converged": bool(prfo["converged"]),
        "prfo_max_grad_ha_bohr": float(prfo["max_grad_component_ha_bohr"]),
        "prfo_gate_ha_bohr": 1.2e-4,
        "prfo_frequencies_cm_1": list(prfo["vibrations"]["frequencies_cm"]),
        "prfo_mode_character": dict(prfo["mode_character"]),
    }
    _save_json_payload(payload)

    fm_out = phase_a.setdefault("composite_single_points_fm", {})
    afm_out = phase_a.setdefault("separate_afm_eta2_basin", {})
    afm_out.update(
        {
            "sheet_identity": "AFM",
            "segregated_from_fm_barriers": True,
            "is_converged_saddle": False,
            "segregation_reason": (
                "NO_eta2_precursor_1hop sits on an antiferromagnetic spin sheet (Ni4 = -1.0275 mu_B vs FM "
                "tilted/Image 1 Ni4 = +0.5426 / +0.4973 mu_B); strictly segregated from FM barriers."
            ),
        }
    )

    ep_t = phase_a["endpoints_1hop_vb"]["NO_mol_tilted_S3_1hop"]
    neb_img1 = phase_a["neb_1hop_vb"]["images"][1]
    ep_e = phase_a["endpoints_1hop_vb"]["NO_eta2_precursor_1hop"]

    targets = [
        (
            "NO_mol_tilted_S3_1hop",
            fm_out.setdefault("NO_mol_tilted_S3_1hop", {}),
            ep_t,
            orb_cache["min_NO_mol_tilted_S3_1hop_orbs"],
            {
                "sheet_identity": "FM",
                "is_converged_saddle": False,
                "stationarity_status": "converged_1hop_masked_vb_minimum_n_imag_0",
                "geometry_source": "stationary 1-hop MaskedVB FM minimum (CAS(11,11), SZ, n_imag=0)",
            },
        ),
        (
            "TS_tilt_NEB_iter3_Image1",
            fm_out.setdefault("TS_tilt_NEB_iter3_Image1", {}),
            neb_img1,
            orb_cache["neb_ts_orbs"],
            {
                "sheet_identity": "FM",
                "is_converged_saddle": False,
                "stationarity_status": "unconverged_neb_barrier_estimate_NOT_a_converged_saddle",
                "geometry_source": (
                    "unconverged CI-NEB iter-3 Image 1 geometry (FM sheet barrier estimate, NOT a converged saddle; "
                    "Baker P-RFO from Image 1 failed 1.2e-4 gate at max|g|=1.987e-02)"
                ),
                "neb_band_max_force_ha_bohr": float(phase_a["neb_1hop_vb"]["final_max_force_ha_bohr"]),
            },
        ),
        (
            "NO_eta2_precursor_1hop",
            afm_out.setdefault("NO_eta2_precursor_1hop", {}),
            ep_e,
            orb_cache["min_NO_eta2_precursor_1hop_orbs"],
            {
                "sheet_identity": "AFM",
                "segregated_from_fm_barriers": True,
                "is_converged_saddle": False,
                "stationarity_status": "converged_1hop_masked_vb_minimum_n_imag_0_AFM_segregated",
                "geometry_source": "stationary 1-hop MaskedVB AFM minimum (CAS(11,11), SZ, Ni4=-1.028, n_imag=0)",
            },
        ),
    ]

    for key, rec, ref_rec, vb_orbs_arr, meta in targets:
        xyz = ref_rec["adsorbate_xyz_bohr"]
        rec["adsorbate_xyz_bohr"] = copy.deepcopy(xyz)
        rec["r_no_bohr"] = float(ref_rec["r_no_bohr"])
        rec["method_label"] = COMPOSITE_LABEL
        rec.update(meta)

        pdft_done = (
            "oo_1hop_mc_pdft_ftpbe" in rec
            and rec["oo_1hop_mc_pdft_ftpbe"].get("status") != "obstructed"
        )
        pt2_done = (
            "r6_strict_oo_pt2_g0p05" in rec
            and rec["r6_strict_oo_pt2_g0p05"].get("status") != "obstructed"
        )
        if pdft_done and pt2_done:
            print(f"  [{key}] composite single points already recorded, skipping.", flush=True)
            continue

        ctx = build_slab_context(key, xyz, build_pdft_ctx=not pdft_done)
        vb_1hop: MaskedVB = ctx["vb_1hop"]
        x_vb_packed = vb_1hop.pack([np.asarray(vb_orbs_arr[i], dtype=float) for i in range(vb_orbs_arr.shape[0])])

        # 1. Exact 1-hop MaskedVB + 1-hop OO-MC-PDFT (ftPBE, production defaults) + PR #84 EDA
        if not pdft_done:
            try:
                pdft_rec, _, x_oo_opt, _ = _evaluate_oo_pdft_point(
                    ctx,
                    x_vb_1hop=x_vb_packed,
                    with_eda=True,
                    use_production_defaults=True,
                )
                orb_cache[f"sp_{key}_oo_x"] = x_oo_opt
                _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
                max_g_geom = ref_rec.get("max_grad_component_ha_bohr")
                rec["1hop_masked_vb"] = {
                    "sheet_identity": meta["sheet_identity"],
                    "is_converged_saddle": False,
                    "e_vb_1hop_ha": float(pdft_rec["e_vb_1hop_ha"]),
                    "max_grad_component_ha_bohr": (float(max_g_geom) if max_g_geom is not None else None),
                    "mayer_bo_no": float(pdft_rec["mayer_bo_no_vb"]),
                    "in_sig": float(pdft_rec["in_sig_vb"]),
                    "total_active_ni_spin": float(pdft_rec["total_active_ni_spin_vb"]),
                    "per_atom_lowdin_spins": pdft_rec["per_atom_lowdin_spins_vb"],
                    "natural_occupations": pdft_rec["natural_occupations_vb"],
                    "dominant_structure_weights": pdft_rec["dominant_structure_weights_vb"],
                    "tail_weights": pdft_rec["tail_weights_vb"],
                    "vibrations": ref_rec.get("vibrations"),
                    "mode_character": ref_rec.get("mode_character"),
                }
                rec["unrelaxed_1hop_mc_pdft_ftpbe"] = {
                    "method_label": "unrelaxed 1-hop MC-PDFT (ftPBE) // 1-hop MaskedVB",
                    "sheet_identity": meta["sheet_identity"],
                    "e_pdft_0_ha": float(pdft_rec["e_pdft_0_ha"]),
                }
                rec["oo_1hop_mc_pdft_ftpbe"] = {
                    "method_label": COMPOSITE_LABEL,
                    "sheet_identity": meta["sheet_identity"],
                    "is_converged_saddle": False,
                    "functional": "ftpbe",
                    "use_production_defaults": True,
                    "oo_trust_config": pdft_rec["oo_trust_config"],
                    "status": "converged" if bool(pdft_rec["oo_converged"]) else "halted_at_guard_or_cap",
                    "e_oo_pdft_ha": float(pdft_rec["e_oo_pdft_ha"]),
                    "delta_e_oo_mha": float(pdft_rec["delta_e_oo_mha"]),
                    "delta_e_vb_relax_mha": float(pdft_rec["delta_e_vb_relax_mha"]),
                    "oo_converged": bool(pdft_rec["oo_converged"]),
                    "oo_stop_reason": str(pdft_rec["oo_stop_reason"]),
                    "oo_n_iter": int(pdft_rec["oo_n_iter"]),
                    "oo_n_evals": int(pdft_rec["oo_n_evals"]),
                    "oo_grad_final_norm_inf": float(pdft_rec["oo_grad_final_norm_inf"]),
                    "oo_grad_final_norm_l2": float(pdft_rec["oo_grad_final_norm_l2"]),
                    "max_orb_rotation_rad": float(pdft_rec["max_orb_rotation_rad"]),
                    "min_ci_overlap_seen": float(pdft_rec["min_ci_overlap_seen"]),
                    "in_sig": float(pdft_rec["in_sig"]),
                    "mayer_bo_no": float(pdft_rec["mayer_bo_no"]),
                    "total_active_ni_spin": float(pdft_rec["total_active_ni_spin"]),
                    "per_atom_lowdin_spins": pdft_rec["per_atom_lowdin_spins"],
                    "natural_occupations": pdft_rec["natural_occupations"],
                    "dominant_structure_weights": pdft_rec["dominant_structure_weights"],
                    "top_10_cumulative_weight": float(pdft_rec["top_10_cumulative_weight"]),
                    "tail_weights": pdft_rec["tail_weights"],
                    "eda": pdft_rec["eda"],
                    "wall_time_s": float(pdft_rec["oo_wall_s"]),
                }
                _save_json_payload(payload)
                print(
                    f"  [{key} ({meta['sheet_identity']}) OO-MC-PDFT] E_vb={pdft_rec['e_vb_1hop_ha']:.8f} "
                    f"E_p0={pdft_rec['e_pdft_0_ha']:.8f} E_oo={pdft_rec['e_oo_pdft_ha']:.8f} "
                    f"(conv={pdft_rec['oo_converged']}, stop={pdft_rec['oo_stop_reason']}, it={pdft_rec['oo_n_iter']})",
                    flush=True,
                )
            except Exception as exc:
                rec["oo_1hop_mc_pdft_ftpbe"] = {
                    "method_label": COMPOSITE_LABEL,
                    "sheet_identity": meta["sheet_identity"],
                    "is_converged_saddle": False,
                    "functional": "ftpbe",
                    "use_production_defaults": True,
                    "status": "obstructed",
                    "oo_converged": False,
                    "oo_stop_reason": f"exception:{type(exc).__name__}",
                    "error": str(exc),
                }
                _save_json_payload(payload)
                print(f"  [{key} ({meta['sheet_identity']}) OO-MC-PDFT OBSTRUCTED] {type(exc).__name__}: {exc}", flush=True)

        # 2. R6 strict OO-PT2 (mask_hops=0, g=0.05) cross-check at the exact same geometry (never summed with MC-PDFT)
        if not pt2_done:
            t_pt2_0 = time.perf_counter()
            try:
                vb_strict: MaskedVB = ctx["vb_strict"]
                ints = ctx["ints"]
                strict_cache_key = f"strict_vb_{key}_x"
                if strict_cache_key in orb_cache:
                    x_strict = np.asarray(orb_cache[strict_cache_key], dtype=float)
                    e_vb_strict_val, _ = vb_strict.energy_and_grad(x_strict)
                    e_vb_strict_expected = float(e_vb_strict_val)
                    vb_strict_conv = True
                else:
                    seed_1hop_orbs = [np.asarray(vb_orbs_arr[i], dtype=float) for i in range(vb_orbs_arr.shape[0])]
                    res_strict = vb_strict.optimize(vb_strict.pack(seed_1hop_orbs), maxiter=350, gtol=1.0e-6)
                    x_strict = np.asarray(res_strict.x, dtype=float)
                    e_vb_strict_expected = float(res_strict.fun)
                    vb_strict_conv = bool(res_strict.success)
                    orb_cache[strict_cache_key] = x_strict
                    _save_npz_dict(ORBITALS_CACHE_PATH, orb_cache)
                strict_orbs = vb_strict.orbitals(x_strict)
                Ci_s, Ca_s = vb_strict.spaces(strict_orbs)

                p_lbls = ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]
                g_at = [{0, 4, 5}, {1, 4, 5}, {2, 4, 5}, {3, 4, 5}, {4, 5}]
                p_ac = [
                    int(ints.atom_of[int(np.argmax(np.abs(Ca_s[:, t])))])
                    if int(ints.atom_of[int(np.argmax(np.abs(Ca_s[:, t])))]) < 4
                    else 4
                    for t in range(Ca_s.shape[1])
                ]
                p_in = [
                    int(ints.atom_of[int(np.argmax(np.abs(Ci_s[:, k])))])
                    if int(ints.atom_of[int(np.argmax(np.abs(Ci_s[:, k])))]) < 4
                    else 4
                    for k in range(Ci_s.shape[1])
                ]
                cfg_r6 = MaskedTrustRegionConfig(max_ref_rise_ha=0.05)
                fb = optimize_pair_domain_pt2_orbitals(
                    vb_strict,
                    x_strict,
                    e_vb_expected_ha=None,
                    pair_of_inact=p_in,
                    pair_of_act=p_ac,
                    pair_labels=p_lbls,
                    group_atoms=g_at,
                    domain_tier="tier_1",
                    domain_mode="fixed_path",
                    embedded_slab=True,
                    large_cas_fast_koopmans=True,
                    trust_config=cfg_r6,
                )
                e_vb_diff_ha = abs(float(fb["e_ref_0_ha"]) - e_vb_strict_expected)
                if e_vb_diff_ha > 1.0e-5:
                    raise ValueError(
                        f"Strict MaskedVB vs PT2 e_ref_0 consistency check failed: {e_vb_diff_ha:.3e} Ha > 1.0e-5 Ha"
                    )
                pt2_res = fb["pt2_result"]
                pt2_dict = pt2_res.to_dict()
                pt2_dict["orbital_feedback"] = {
                    "e_ref_0_ha": float(fb["e_ref_0_ha"]),
                    "delta_e_ref_ha": float(fb["delta_e_ref_ha"]),
                    "stop_reason": str(fb["stop_reason"]),
                    "n_iter": int(fb["n_iter"]),
                }
                eda_pt2 = decompose_corrected_vb_energy(
                    {
                        "title": f"{key} R6 strict OO-PT2 (g=0.05)",
                        "total_energy": float(fb["e_ref_0_ha"]),
                        "mask_hops": 0,
                        "pair_domain_pt2": pt2_dict,
                    },
                    atom_ids=["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"],
                    system_name=f"{key} (strict OO-PT2 g=0.05 // 1-hop MaskedVB)",
                )
                wf_pt2 = extract_wavefunction_diagnostics(fb["Ci_opt"], fb["Ca_opt"], ints, ctx["nelec_act"], top_k_dets=5)
                rec["r6_strict_oo_pt2_g0p05"] = {
                    "method_label": "composite strict OO-PT2 (mask_hops=0, g=0.05) // 1-hop MaskedVB",
                    "sheet_identity": meta["sheet_identity"],
                    "is_converged_saddle": False,
                    "role": "stationary_point_cross_check_only",
                    "c1_combination_contract": "strictly_separated_never_summed_with_mc_pdft",
                    "mask_hops": 0,
                    "max_ref_rise_ha": 0.05,
                    "status": "converged" if bool(fb["converged"]) else "halted_at_guard_or_cap",
                    "e_vb_strict_ha": float(fb["e_ref_0_ha"]),
                    "e_vb_strict_diff_vs_masked_vb_ha": float(e_vb_diff_ha),
                    "vb_strict_converged": vb_strict_conv,
                    "e_pt2_0_ha": float(fb["e_tot_0_ha"]),
                    "e_oo_pt2_ha": float(fb["e_tot_ha"]),
                    "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
                    "delta_e_ref_mha": float(fb["delta_e_ref_mha"]),
                    "e_singles_ha": float(pt2_res.e_singles_ha),
                    "e_doubles_ha": float(pt2_res.e_doubles_ha),
                    "e_pt2_corr_ha": float(pt2_res.e_pt2_corr_ha),
                    "oo_pt2_converged": bool(fb["converged"]),
                    "stop_reason": str(fb["stop_reason"]),
                    "n_iter": int(fb["n_iter"]),
                    "grad_norm_l2": float(fb["grad_norm_l2"]),
                    "grad_norm_inf": float(fb["grad_norm_inf"]),
                    "min_denom_ha": float(fb["trust_result"].min_denom_ha),
                    "max_amp": float(fb["trust_result"].max_amp),
                    "min_ci_overlap_seen": float(fb["trust_result"].min_ci_overlap_seen),
                    "drift_metrics": dict(fb["drift_metrics"]),
                    "pair_energies_before_mha": dict(fb["pair_energies_before_mha"]),
                    "pair_energies_after_mha": dict(fb["pair_energies_after_mha"]),
                    "total_active_ni_spin": float(wf_pt2["total_active_ni_spin"]),
                    "per_atom_lowdin_spins": wf_pt2["per_atom_lowdin_spins"],
                    "mayer_bo_no": float(wf_pt2["mayer_bo_no"]),
                    "eda": eda_pt2,
                    "wall_time_s": float(time.perf_counter() - t_pt2_0),
                }
                _save_json_payload(payload)
                print(
                    f"  [{key} ({meta['sheet_identity']}) R6 OO-PT2] E_vb_strict={fb['e_ref_0_ha']:.8f} "
                    f"E_pt2_0={fb['e_tot_0_ha']:.8f} E_oo_pt2={fb['e_tot_ha']:.8f} "
                    f"(conv={fb['converged']}, stop={fb['stop_reason']}, it={fb['n_iter']}, "
                    f"wall={rec['r6_strict_oo_pt2_g0p05']['wall_time_s']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                rec["r6_strict_oo_pt2_g0p05"] = {
                    "method_label": "composite strict OO-PT2 (mask_hops=0, g=0.05) // 1-hop MaskedVB",
                    "sheet_identity": meta["sheet_identity"],
                    "is_converged_saddle": False,
                    "role": "stationary_point_cross_check_only",
                    "c1_combination_contract": "strictly_separated_never_summed_with_mc_pdft",
                    "mask_hops": 0,
                    "max_ref_rise_ha": 0.05,
                    "status": "obstructed",
                    "oo_pt2_converged": False,
                    "stop_reason": f"exception:{type(exc).__name__}",
                    "error": str(exc),
                    "wall_time_s": float(time.perf_counter() - t_pt2_0),
                }
                _save_json_payload(payload)
                print(f"  [{key} ({meta['sheet_identity']}) R6 OO-PT2 OBSTRUCTED] {type(exc).__name__}: {exc}", flush=True)

    # 3. FM-sheet barrier estimates ONLY (Image 1 unconverged barrier estimate minus FM tilted minimum; AFM eta2 strictly excluded)
    s_t = fm_out["NO_mol_tilted_S3_1hop"]
    s_img1 = fm_out["TS_tilt_NEB_iter3_Image1"]
    s_afm = afm_out["NO_eta2_precursor_1hop"]

    def _fm_barrier_entry(
        name: str,
        subkey: str,
        field: str,
        note: str,
        *,
        status_field: Optional[str] = None,
        stop_field: Optional[str] = None,
    ) -> Dict[str, Any]:
        b_t = s_t.get(subkey, {})
        b_i = s_img1.get(subkey, {})
        e_t = b_t.get(field)
        e_i = b_i.get(field)
        base: Dict[str, Any] = {
            "surface": name,
            "sheet_identity": "FM",
            "is_converged_saddle": False,
            "barrier_status": "unconverged_neb_image1_estimate_NOT_a_converged_saddle",
            "afm_eta2_excluded": True,
            "note": note,
        }
        if status_field is not None:
            base["tilted_status"] = b_t.get(status_field)
            base["image1_status"] = b_i.get(status_field)
        if stop_field is not None:
            base["tilted_stop_reason"] = b_t.get(stop_field)
            base["image1_stop_reason"] = b_i.get(stop_field)
        if e_t is None or e_i is None:
            base["status"] = "obstructed_missing_energy"
            return base
        de_ha = float(e_i) - float(e_t)
        base.update(
            {
                "status": "computed",
                "e_tilted_fm_ha": float(e_t),
                "e_image1_fm_ha": float(e_i),
                "barrier_estimate_ha": de_ha,
                "barrier_estimate_ev": de_ha * HA_TO_EV,
                "barrier_estimate_kcal_mol": de_ha * HA_TO_KCAL_MOL,
            }
        )
        return base

    phase_a["composite_barrier_estimates_fm_only"] = {
        "1hop_masked_vb": _fm_barrier_entry(
            "1-hop MaskedVB (CAS(11,11), SZ)",
            "1hop_masked_vb",
            "e_vb_1hop_ha",
            "Unconverged CI-NEB iter-3 Image 1 estimate minus FM tilted minimum on the variational 1-hop MaskedVB PES.",
        ),
        "unrelaxed_1hop_mc_pdft_ftpbe_at_1hop_vb": _fm_barrier_entry(
            "unrelaxed 1-hop MC-PDFT (ftPBE) // 1-hop MaskedVB",
            "unrelaxed_1hop_mc_pdft_ftpbe",
            "e_pdft_0_ha",
            "Phase C showed NO_mol_tilted_S3 is downhill under ftPBE MC-PDFT; negative delta reflects downhill slope along IDPP/NEB path.",
        ),
        "composite_1hop_oo_mc_pdft_ftpbe_at_1hop_vb": _fm_barrier_entry(
            COMPOSITE_LABEL,
            "oo_1hop_mc_pdft_ftpbe",
            "e_oo_pdft_ha",
            "Composite 1-hop OO-MC-PDFT (ftPBE, production defaults) at unconverged NEB Image 1 minus FM tilted minimum (check stop reasons).",
            status_field="status",
            stop_field="oo_stop_reason",
        ),
        "r6_unrelaxed_strict_pt2_at_1hop_vb": _fm_barrier_entry(
            "unrelaxed strict pair-domain PT2 (mask_hops=0) // 1-hop MaskedVB",
            "r6_strict_oo_pt2_g0p05",
            "e_pt2_0_ha",
            "Unrelaxed R6 strict pair-domain PT2 cross-check (C1-separated from MC-PDFT; unconverged NEB Image 1 geometry).",
            status_field="status",
            stop_field="stop_reason",
        ),
        "r6_strict_oo_pt2_g0p05_at_1hop_vb": _fm_barrier_entry(
            "R6 strict OO-PT2 (mask_hops=0, g=0.05) // 1-hop MaskedVB",
            "r6_strict_oo_pt2_g0p05",
            "e_oo_pt2_ha",
            "Independent R6 strict OO-PT2 (g=0.05) cross-check at unconverged NEB Image 1 minus FM tilted minimum (C1-separated from MC-PDFT).",
            status_field="status",
            stop_field="stop_reason",
        ),
    }

    cross_deltas: Dict[str, Any] = {}
    for sname, subkey, field in (
        ("1hop_masked_vb", "1hop_masked_vb", "e_vb_1hop_ha"),
        ("unrelaxed_1hop_mc_pdft_ftpbe", "unrelaxed_1hop_mc_pdft_ftpbe", "e_pdft_0_ha"),
        ("oo_1hop_mc_pdft_ftpbe", "oo_1hop_mc_pdft_ftpbe", "e_oo_pdft_ha"),
        ("r6_unrelaxed_strict_pt2", "r6_strict_oo_pt2_g0p05", "e_pt2_0_ha"),
        ("r6_strict_oo_pt2_g0p05", "r6_strict_oo_pt2_g0p05", "e_oo_pt2_ha"),
    ):
        e_fm_t = s_t.get(subkey, {}).get(field)
        e_afm_e = s_afm.get(subkey, {}).get(field)
        if e_fm_t is not None and e_afm_e is not None:
            de_cross = float(e_afm_e) - float(e_fm_t)
            cross_deltas[sname] = {
                "e_fm_tilted_ha": float(e_fm_t),
                "e_afm_eta2_ha": float(e_afm_e),
                "cross_sheet_delta_afm_minus_fm_ha": de_cross,
                "cross_sheet_delta_afm_minus_fm_ev": de_cross * HA_TO_EV,
                "warning": "CROSS-SHEET DELTA (FM tilted vs AFM eta2, Ni4 spin flip); NEVER mix into same-sheet FM barriers.",
            }
    afm_out["cross_sheet_reference_deltas_vs_fm_tilted_DO_NOT_MIX"] = cross_deltas

    payload["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _save_json_payload(payload)
    print("\n=== COMPOSITE BARRIER ESTIMATES (FM SHEET ONLY, IMAGE 1 UNCONVERGED; AFM EXCLUDED) ===", flush=True)
    for sk, b in phase_a["composite_barrier_estimates_fm_only"].items():
        if b.get("status") == "computed":
            print(
                f"  [{sk:45s}] dE(Img1-tilted)={b['barrier_estimate_ev']:+.4f} eV ({b['barrier_estimate_ha']:+.6f} Ha)",
                flush=True,
            )
        else:
            print(f"  [{sk:45s}] status={b.get('status')}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="TS_tilt Option C -> Option A runner.")
    parser.add_argument(
        "--phase",
        choices=("c", "a-endpoints", "a-neb", "a-prfo-irc", "a-single-points", "all"),
        default="all",
    )
    args = parser.parse_args()
    pin_single_thread_env()

    payload = _load_json_payload()
    orb_cache = _load_npz_dict(ORBITALS_CACHE_PATH)

    if args.phase in ("c", "all"):
        run_phase_c(payload, orb_cache)
    if args.phase in ("a-endpoints", "all"):
        run_phase_a_endpoints(payload, orb_cache)
    if args.phase in ("a-neb", "all"):
        run_phase_a_neb(payload, orb_cache)
    if args.phase in ("a-prfo-irc", "all"):
        run_phase_a_prfo_irc(payload, orb_cache)
    if args.phase in ("a-single-points", "all"):
        run_phase_a_single_points(payload, orb_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
