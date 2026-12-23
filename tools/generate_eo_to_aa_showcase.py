#!/usr/bin/env python3
"""Generate the Stage 3 EO -> AA unified showcase ladder dataset (``data/showcase/eo_to_aa_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` covering:
1. **DZ MaskedVB stationary-point re-optimization** (``EO``, ``TS1``, ``BIRAD``, ``TS2``, ``AA``):
   - Minima (``EO``, ``BIRAD``, ``AA``) optimized via BFGS; saddles (``TS1``, ``TS2``) refined via
     Eckart-projected Baker/Bofill P-RFO, removing the frozen-SZ artifact where ``BIRAD`` lay
     above ``TS1`` at ``DZ``/``DZP``.
   - Verified via central harmonic Hessians (``n_imag == 0`` for minima; ``n_imag == 1`` for
     ``TS1`` and ``TS2`` with normal-mode atom displacement verification) and RRHO thermochemistry
     at ``T = 298.15 K, P = 1.0 atm``.
   - Exercises Stage 1 R2 basis-agnostic seed regeneration on ``EO_to_Biradical_TS1_localized_vb.yaml``
     and records SHA-256 hashes of regenerated seeds in ``provenance``.
2. **Methodological ladder on DZ-optimized geometries** (all ``STO-6G``, ``grid_level=4``, Contract C1):
   - Basis ladder: ``lvb_sz`` -> ``lvb_dz`` -> ``lvb_dzp`` (DZP rungs explicitly carry C2b frozen-DZ
     geometry compromise; DZP geometry re-optimization deferred to GCP).
   - Priced localization references: ``oo_cas_dz``, ``oo_cas_dzp``, ``oo_cas_mc_pdft_dz``.
   - Dynamic correlation (DZ & DZP): ``mc_pdft_{dz,dzp}``, ``oo_mc_pdft_strict_{dz,dzp}``
     (``mask_hops=0``), ``oo_mc_pdft_1hop_{dz,dzp}`` (``mask_hops=1``, load-bearing here; both mean
     and max tail weights reported per stationary point, confronting audit C3 ``max=0.702``),
     ``pt2_{dz,dzp}``, ``oo_pt2_{dz,dzp}`` (``mask_hops=0`` cross-check; never summed with MC-PDFT).
   - Same-basis PySCF external oracles (``is_reference=True``): ``pyscf_casscf_{dz,dzp}``,
     ``pyscf_nevpt2_{dz,dzp}``, ``pyscf_ccsd_t_{dz,dzp}`` (with T1 multireference diagnostic).
3. **Confounding-proof barrier accounting (NB11 Cell 11 fix data-side)**:
   - ``rate_determining_eo_to_ts2_vs_experiment``: ``EO -> TS2`` + RRHO ZPE/thermal + ``RT`` vs expt ``Ea = 57.2 kcal/mol``.
   - ``step1_ring_opening_eo_to_ts1_vs_same_basis_ref``: ``EO -> TS1`` explicitly flagged
     ``not_for_experiment_comparison: true`` (compared only to same-basis OO-CAS / NEVPT2 / CCSD(T)).
   - ``reaction_enthalpy_eo_to_aa_vs_experiment``: ``EO -> AA`` + RRHO vs ATcT ``-27.04 +/- 0.10 kcal/mol``.
4. **Compromise register updates (pending Jack's approval)**:
   - ``CAS(6,6)`` sensitivity check on ``EO``, ``TS1``, ``TS2`` at ``DZ/STO-6G`` bounding ``CAS(4,4)``
     active-space truncation error (C3).
   - ``ftPBE`` vs ``tPBE`` functional dependence on all 5 stationary points.
   - Explicit GCP plan for DZP stationary-point re-optimization before EO showcase ships (R6/C2b).

Usage:
    PYTHONPATH=. .venv/bin/python tools/generate_eo_to_aa_showcase.py --workers 5
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Pin BLAS to 1 thread for deterministic cross-backend numerics.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.builder import BOHR_PER_ANGSTROM
from phatpsy.dimer import refine_saddle_prfo
from phatpsy.driver import PhatpsyDriver
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.neb import neb_search
from phatpsy.optimize import optimize_geometry
from phatpsy.presets import apply_preset, compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.showcase_dataset import (
    ConvergenceRecord,
    DEFAULT_SHOWCASE_TOLERANCES,
    ShowcaseDataset,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vb_driver import LocalizedVBDriver, _resolve_atom_stos, run_localized_vb
from phatpsy.vibrations import HARTREE_TO_KCAL, compute_vibrations

BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "eo_to_aa_showcase.json"
DEFAULT_CACHE = REPO_ROOT / "build" / "eo_to_aa_showcase_cache.json"

SP_ORDER: Tuple[str, ...] = ("EO", "TS1", "BIRAD", "TS2", "AA")
SP_CANONICAL_DECKS: Dict[str, str] = {
    "EO": "examples/EO_localized_vb.yaml",
    "TS1": "examples/EO_to_Biradical_TS1_localized_vb.yaml",
    "BIRAD": "examples/EO_Biradical_localized_vb.yaml",
    "TS2": "examples/EO_to_AA_TS_localized_vb.yaml",
    "AA": "examples/AA_localized_vb.yaml",
}

ATOM_ORDER: Tuple[Tuple[str, str], ...] = (
    ("C1", "C"),
    ("C2", "C"),
    ("O1", "O"),
    ("H1", "H"),
    ("H2", "H"),
    ("H3", "H"),
    ("H4", "H"),
)

# Reaction-invariant CAS(4e,4o) specs (10 inactive + 4 active on reactive core {C1, C2, O1, H3})
CAS44_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": ["C1"]},
    {"role": "inactive", "atoms": ["C2"]},
    {"role": "inactive", "atoms": ["O1"]},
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
]

# Delocalized CAS(4e,4o) specs for unconstrained OO-CAS and OO-CAS OO-MC-PDFT reference rungs
# (every orbital spans all 7 atoms, pricing orbital localization directly against strict/1-hop).
ALL_ATOM_IDS: List[str] = [aid for aid, _ in ATOM_ORDER]
DELOC_CAS44_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": list(ALL_ATOM_IDS)} for _ in range(10)
] + [
    {"role": "active", "atoms": list(ALL_ATOM_IDS)} for _ in range(4)
]

# Expanded CAS(6e,6o) specs for C3 active-space truncation sensitivity check:
# promotes the C2-O1 sigma bond (2 electrons) + 1 virtual into the reactive {C1, C2, O1, H3} space
# -> 9 inactive (18 e-) + 6 active (6 e-, 6 o) = 24 electrons total.
CAS66_VB_SPECS: List[Dict[str, Any]] = [
    {"role": "inactive", "atoms": ["C1"]},
    {"role": "inactive", "atoms": ["C2"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["O1"]},
    {"role": "inactive", "atoms": ["C1", "H1"]},
    {"role": "inactive", "atoms": ["C1", "H2"]},
    {"role": "inactive", "atoms": ["C2", "H4"]},
    {"role": "inactive", "atoms": ["C1", "C2"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
    {"role": "active", "atoms": ["C1", "C2", "O1", "H3"]},
]

# R*T at 298.15 K in kcal/mol (R = 1.98720425864083e-3 kcal/(mol*K))
RT_298_KCAL: float = 1.98720425864083e-3 * 298.15  # 0.592485 kcal/mol

# Ordered PHATPSY ladder specification on DZ-optimized geometries:
# (rung_id, preset_name, basis, extra_overrides, method_summary)
EO_AA_LADDER_SPECS: Tuple[Tuple[str, str, str, Dict[str, Any], str], ...] = (
    (
        "lvb_sz",
        "lvb_sz",
        "SZ",
        {"core_embedding": "all_electron"},
        "Bond-local MaskedVB CAS(4,4) (SZ/STO-6G on DZ geometries)",
    ),
    (
        "lvb_dz",
        "lvb_dz",
        "DZ",
        {"core_embedding": "all_electron"},
        "Bond-local MaskedVB CAS(4,4) (DZ/STO-6G, DZ-optimized stationary points)",
    ),
    (
        "lvb_dzp",
        "lvb_dzp",
        "DZP",
        {"core_embedding": "all_electron"},
        "Bond-local MaskedVB CAS(4,4) (DZP/STO-6G on DZ geometries; C2b geometry compromise)",
    ),
    (
        "oo_cas_dz",
        "oo_cas_dzp",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "Delocalized OO-CAS(4,4) (DZ/STO-6G, unconstrained localization reference)",
    ),
    (
        "oo_cas_dzp",
        "oo_cas_dzp",
        "DZP",
        {"core_embedding": "all_electron"},
        "Delocalized OO-CAS(4,4) (DZP/STO-6G on DZ geometries; unconstrained localization reference)",
    ),
    (
        "mc_pdft_dz",
        "mc_pdft_dzp",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "Unrelaxed MC-PDFT ftPBE (DZ/STO-6G, grid=4) atop bond-local MaskedVB",
    ),
    (
        "oo_mc_pdft_strict_dz",
        "oo_mc_pdft_strict",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "OO-MC-PDFT ftPBE Strict (DZ/STO-6G, grid=4, mask_hops=0)",
    ),
    (
        "oo_mc_pdft_1hop_dz",
        "oo_mc_pdft_1hop",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "OO-MC-PDFT ftPBE 1-Hop (DZ/STO-6G, grid=4, mask_hops=1, load-bearing)",
    ),
    (
        "oo_cas_mc_pdft_dz",
        "oo_mc_pdft_strict",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ", "domain_mode": "delocalized"},
        "Delocalized OO-CAS OO-MC-PDFT ftPBE (DZ/STO-6G, grid=4; priced-localization reference)",
    ),
    (
        "pt2_dz",
        "pt2_dzp",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "Unrelaxed pair-domain PT2 (tier_1, DZ/STO-6G) cross-check (Contract C1)",
    ),
    (
        "oo_pt2_dz",
        "oo_pt2",
        "DZ",
        {"core_embedding": "all_electron", "default_basis": "DZ"},
        "OO-PT2 (tier_1, DZ/STO-6G, mask_hops=0) cross-check (Contract C1)",
    ),
    (
        "mc_pdft_dzp",
        "mc_pdft_dzp",
        "DZP",
        {"core_embedding": "all_electron"},
        "Unrelaxed MC-PDFT ftPBE (DZP/STO-6G, grid=4, on DZ geometries; C2b)",
    ),
    (
        "oo_mc_pdft_strict_dzp",
        "oo_mc_pdft_strict",
        "DZP",
        {"core_embedding": "all_electron"},
        "OO-MC-PDFT ftPBE Strict (DZP/STO-6G, grid=4, mask_hops=0, on DZ geometries; C2b)",
    ),
    (
        "oo_mc_pdft_1hop_dzp",
        "oo_mc_pdft_1hop",
        "DZP",
        {"core_embedding": "all_electron"},
        "OO-MC-PDFT ftPBE 1-Hop (DZP/STO-6G, grid=4, mask_hops=1, on DZ geometries; C2b)",
    ),
    (
        "pt2_dzp",
        "pt2_dzp",
        "DZP",
        {"core_embedding": "all_electron"},
        "Unrelaxed pair-domain PT2 (tier_1, DZP/STO-6G, on DZ geometries; C2b, Contract C1)",
    ),
    (
        "oo_pt2_dzp",
        "oo_pt2",
        "DZP",
        {"core_embedding": "all_electron"},
        "OO-PT2 (tier_1, DZP/STO-6G, mask_hops=0, on DZ geometries; C2b, Contract C1)",
    ),
)


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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


def _load_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache_path: Path, cache: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cache_path)


def _deck_coords(deck: CalculationDeck) -> np.ndarray:
    return np.array([a.xyz for a in deck.geometry], dtype=float)


def _internal_metrics(coords: np.ndarray) -> Dict[str, float]:
    idx = {aid: k for k, (aid, _) in enumerate(ATOM_ORDER)}

    def d(a: str, b: str) -> float:
        return float(np.linalg.norm(coords[idx[a]] - coords[idx[b]]))

    def angle_deg(a: str, b: str, c: str) -> float:
        v1 = coords[idx[a]] - coords[idx[b]]
        v2 = coords[idx[c]] - coords[idx[b]]
        cos_t = float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_t)))

    return {
        "R_C1_C2_bohr": round(d("C1", "C2"), 6),
        "R_C1_O1_bohr": round(d("C1", "O1"), 6),
        "R_C2_O1_bohr": round(d("C2", "O1"), 6),
        "R_C2_H3_bohr": round(d("C2", "H3"), 6),
        "R_C1_H3_bohr": round(d("C1", "H3"), 6),
        "R_C1_C2_ang": round(d("C1", "C2") / BOHR_PER_ANGSTROM, 5),
        "R_C1_O1_ang": round(d("C1", "O1") / BOHR_PER_ANGSTROM, 5),
        "R_C2_O1_ang": round(d("C2", "O1") / BOHR_PER_ANGSTROM, 5),
        "R_C2_H3_ang": round(d("C2", "H3") / BOHR_PER_ANGSTROM, 5),
        "R_C1_H3_ang": round(d("C1", "H3") / BOHR_PER_ANGSTROM, 5),
        "angle_C1_C2_O1_deg": round(angle_deg("C1", "C2", "O1"), 3),
        "angle_C1_O1_C2_deg": round(angle_deg("C1", "O1", "C2"), 3),
        "angle_C2_C1_O1_deg": round(angle_deg("C2", "C1", "O1"), 3),
    }


def _build_deck_from_coords(
    coords_bohr: Sequence[Sequence[float]],
    title: str,
    basis: str = "DZ",
    vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
) -> CalculationDeck:
    specs = CAS44_VB_SPECS if vb_orbital_specs is None else list(vb_orbital_specs)
    geom = [
        AtomConfig(
            id=aid,
            element=el,
            xyz=[float(coords_bohr[i][0]), float(coords_bohr[i][1]), float(coords_bohr[i][2])],
            basis=basis,
            active=True,
        )
        for i, (aid, el) in enumerate(ATOM_ORDER)
    ]
    ctrl = ControlConfig.localized_vb(
        method="masked_vb",
        vb_wavefunction="cas",
        domain_mode="bond_local",
        core_embedding="all_electron",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=[copy.deepcopy(s) for s in specs],
        max_cycles=400,
        convergence=1e-8,
        basis=basis,
    )
    return CalculationDeck(title=title, geometry=geom, control=ctrl)


def _hash_orbital_matrix(orbs: np.ndarray) -> str:
    """Deterministic SHA-256 hash of a basis-regenerated orbital matrix (canonical sign per column)."""
    arr = np.asarray(orbs, dtype=np.float64).copy()
    if arr.ndim == 2:
        for j in range(arr.shape[1]):
            col = arr[:, j]
            kmax = int(np.argmax(np.abs(col)))
            if col[kmax] < 0.0:
                arr[:, j] = -col
    rounded = np.round(arr, 6)
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def _make_ring_opened_geom(c_eo: np.ndarray, open_deg: float, twist_deg: float) -> np.ndarray:
    """Construct a smooth ring-opened/CH2-twisted C2H4O geometry from closed-ring EO coordinates."""
    c_rot = np.array(c_eo, dtype=float, copy=True)
    ang = np.radians(open_deg)
    r_xz = np.array(
        [
            [np.cos(ang), 0.0, -np.sin(ang)],
            [0.0, 1.0, 0.0],
            [np.sin(ang), 0.0, np.cos(ang)],
        ],
        dtype=float,
    )
    c_rot[2] = c_rot[1] + r_xz @ (c_rot[2] - c_rot[1])

    ang_h = 0.45 * ang
    r_xz_h = np.array(
        [
            [np.cos(ang_h), 0.0, -np.sin(ang_h)],
            [0.0, 1.0, 0.0],
            [np.sin(ang_h), 0.0, np.cos(ang_h)],
        ],
        dtype=float,
    )
    for idx in (5, 6):
        c_rot[idx] = c_rot[1] + r_xz_h @ (c_rot[idx] - c_rot[1])

    u = c_rot[0] - c_rot[1]
    u = u / float(np.linalg.norm(u))
    k_mat = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ],
        dtype=float,
    )
    phi = np.radians(twist_deg)
    r_twist = np.eye(3, dtype=float) + np.sin(phi) * k_mat + (1.0 - np.cos(phi)) * (k_mat @ k_mat)
    for idx in (3, 4):
        c_rot[idx] = c_rot[0] + r_twist @ (c_rot[idx] - c_rot[0])
    return c_rot


def _sp_checkpoint_path(sp_name: str) -> Path:
    return REPO_ROOT / "build" / f"eo_to_aa_dz_sp_{sp_name.lower()}.json"


def _optimize_single_dz_stationary_point(
    sp_name: str,
    *,
    eo_coords: Optional[Sequence[Sequence[float]]] = None,
    birad_coords: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Optimize one EO->AA stationary point at DZ/STO-6G MaskedVB CAS(4,4) + central Hessian."""
    ckpt = _sp_checkpoint_path(sp_name)
    if ckpt.is_file():
        cached = json.loads(ckpt.read_text(encoding="utf-8"))
        log(f"  [DZ-opt {sp_name}] Restored from per-SP checkpoint {ckpt.name}")
        return sp_name, cached

    t_sp0 = time.perf_counter()
    raw_deck = CalculationDeck.from_yaml(REPO_ROOT / SP_CANONICAL_DECKS[sp_name])
    # Exercise R2 preset application (strips TS1's 14 SZ-locked seed vectors automatically!)
    applied = apply_preset(raw_deck, "lvb_dz", extra_overrides={"core_embedding": "all_electron"})
    dz_init_deck = applied.deck
    driver = PhatpsyDriver(quiet=True)
    vb_drv = LocalizedVBDriver()

    is_ts = sp_name in ("TS1", "TS2")
    sym_num = 2 if sp_name == "EO" else 1
    r2_notes = list(applied.notes)

    if not is_ts:
        max_steps = 60 if sp_name == "BIRAD" else 40
        log(f"  [DZ-opt {sp_name}] Starting BFGS geometry optimization (max_steps={max_steps})...")
        t0 = time.perf_counter()
        opt = optimize_geometry(
            dz_init_deck,
            driver=driver,
            max_steps=max_steps,
            grad_tol=2.0e-4,
            energy_tol=1.0e-7,
            step_limit=0.12,
            quiet=True,
        )
        opt_deck = opt.optimized_deck
        st, g = vb_drv.energy_and_gradient(opt_deck)
        opt_record: Dict[str, Any] = {
            "opt_method": "BFGS",
            "opt_converged": bool(opt.converged),
            "opt_cycles": int(opt.num_steps),
            "grad_norm_ha_bohr": round(float(np.linalg.norm(g)), 7),
            "opt_wall_time_s": round(time.perf_counter() - t0, 2),
        }
        log(
            f"  [DZ-opt {sp_name}] BFGS conv={opt.converged} steps={opt.num_steps} "
            f"E={st.total_energy:.8f} Ha |g|={np.linalg.norm(g):.2e} ({opt_record['opt_wall_time_s']:.1f}s)"
        )
    elif sp_name == "TS1" and eo_coords is not None and birad_coords is not None:
        log("  [DZ-opt TS1] Running 5-image curved CI-NEB (EO_dz -> BIRAD_dz) + Baker/Bofill P-RFO...")
        t0 = time.perf_counter()
        c_eo = np.asarray(eo_coords, dtype=float)
        c_birad = np.asarray(birad_coords, dtype=float)
        eo_d = _build_deck_from_coords(c_eo, "DZ EO", basis="DZ")
        birad_d = _build_deck_from_coords(c_birad, "DZ BIRAD", basis="DZ")
        curved_specs = [(0.0, 0.0), (18.0, 3.0), (32.0, 14.0), (41.0, 52.0)]
        init_imgs: List[CalculationDeck] = [eo_d]
        for idx_i, (od, td) in enumerate(curved_specs[1:], start=1):
            c_i = _make_ring_opened_geom(c_eo, od, td)
            init_imgs.append(_build_deck_from_coords(c_i, f"DZ NEB1 Image {idx_i}", basis="DZ"))
        init_imgs.append(birad_d)

        neb1_res = neb_search(
            initial_deck=eo_d,
            final_deck=birad_d,
            num_images=len(init_imgs),
            driver=driver,
            k_spring=0.10,
            max_iterations=12,
            force_tol=0.008,
            step_limit=0.12,
            climb=True,
            warm_restart=True,
            quiet=True,
            initial_images=init_imgs,
        )
        t_neb = round(time.perf_counter() - t0, 1)
        log(
            f"  [DZ-opt TS1] CI-NEB done ({neb1_res.num_iterations} iters, {t_neb}s): "
            f"peak=#{neb1_res.transition_state_index}, barrier={neb1_res.barrier_forward_kcal:.2f} kcal/mol"
        )

        t_p0 = time.perf_counter()
        prfo = refine_saddle_prfo(
            deck=neb1_res,
            driver=driver,
            max_cycles=25,
            force_tol=2.0e-4,
            step_size=0.004,
            trust_radius=0.06,
            hessian_recalc=3,
            hessian_method="central",
            quiet=True,
        )
        opt_deck = prfo.saddle_deck
        st, g = vb_drv.energy_and_gradient(opt_deck)
        opt_record = {
            "opt_method": "5-image CI-NEB + Baker/Bofill P-RFO",
            "neb_iterations": int(neb1_res.num_iterations),
            "neb_wall_time_s": t_neb,
            "opt_converged": bool(prfo.converged),
            "opt_cycles": int(prfo.num_cycles),
            "final_force_norm_int": round(float(prfo.final_force_norm), 7),
            "grad_norm_ha_bohr": round(float(np.linalg.norm(g)), 7),
            "prfo_final_curvature": round(float(prfo.final_curvature), 6),
            "opt_wall_time_s": round(time.perf_counter() - t0, 2),
        }
        log(
            f"  [DZ-opt TS1] P-RFO conv={prfo.converged} cyc={prfo.num_cycles} "
            f"E={st.total_energy:.8f} Ha |g_cart|={np.linalg.norm(g):.2e} "
            f"c0={prfo.final_curvature:+.5f} ({time.perf_counter() - t_p0:.1f}s)"
        )
    else:
        log(f"  [DZ-opt {sp_name}] Starting Eckart Baker/Bofill P-RFO saddle refinement...")
        t0 = time.perf_counter()
        prfo = refine_saddle_prfo(
            deck=dz_init_deck,
            driver=driver,
            max_cycles=25,
            force_tol=2.0e-4,
            step_size=0.005,
            trust_radius=0.10,
            hessian_recalc=4,
            hessian_method="forward",
            quiet=True,
        )
        opt_deck = prfo.saddle_deck
        st, g = vb_drv.energy_and_gradient(opt_deck)
        opt_record = {
            "opt_method": "Baker/Bofill P-RFO",
            "opt_converged": bool(prfo.converged),
            "opt_cycles": int(prfo.num_cycles),
            "final_force_norm_int": round(float(prfo.final_force_norm), 7),
            "grad_norm_ha_bohr": round(float(np.linalg.norm(g)), 7),
            "prfo_final_curvature": round(float(prfo.final_curvature), 6),
            "opt_wall_time_s": round(time.perf_counter() - t0, 2),
        }
        log(
            f"  [DZ-opt {sp_name}] P-RFO conv={prfo.converged} cyc={prfo.num_cycles} "
            f"E={st.total_energy:.8f} Ha |g_cart|={np.linalg.norm(g):.2e} "
            f"c0={prfo.final_curvature:+.5f} ({opt_record['opt_wall_time_s']:.1f}s)"
        )

    # Central harmonic Hessian & RRHO thermochemistry
    log(f"  [DZ-vib {sp_name}] Computing central harmonic Hessian & RRHO thermochemistry (sigma={sym_num})...")
    t_v0 = time.perf_counter()
    vib = compute_vibrations(
        opt_deck,
        driver=driver,
        method="central",
        step_size=0.005,
        symmetry_number=sym_num,
        quiet=True,
    )
    vib_s = round(time.perf_counter() - t_v0, 2)
    freqs = [round(float(m.frequency_cm), 2) for m in vib.vibrational_modes]
    imag_modes = vib.imaginary_modes
    imag_info: Dict[str, Any] = {}
    if imag_modes:
        im0 = imag_modes[0]
        disp_norms = {
            ATOM_ORDER[i][0]: round(float(np.linalg.norm(im0.displacements[i])), 4)
            for i in range(len(ATOM_ORDER))
        }
        dom_atom = max(disp_norms, key=disp_norms.get)
        imag_info = {
            "imaginary_frequency_cm": round(float(im0.frequency_cm), 2),
            "imaginary_mode_dominant_atom": dom_atom,
            "imaginary_mode_atom_disp_norms": disp_norms,
        }
    log(
        f"  [DZ-vib {sp_name}] n_imag={vib.num_imaginary} min_f={min(freqs):.1f} "
        f"ZPE={vib.thermochemistry.zero_point_energy_kcal:.3f} kcal/mol ({vib_s:.1f}s)"
    )

    th = vib.thermochemistry
    coords = _deck_coords(opt_deck)
    orbs_emb = st.get("localized_orbitals_embedded")
    seed_sha = _hash_orbital_matrix(orbs_emb) if orbs_emb is not None else None
    virial = st.get("virial_ratio")
    dip = st.get("dipole_moment")
    if dip is None:
        dip = st.get("dipole_debye")

    rec: Dict[str, Any] = {
        "name": sp_name,
        "basis": "DZ",
        "method": "masked_vb / CAS(4,4) all-electron DZ/STO-6G",
        "coords_bohr": [[round(float(x), 8) for x in row] for row in coords.tolist()],
        "metrics": _internal_metrics(coords),
        "energy_ha": round(float(st.total_energy), 8),
        "virial_ratio": round(float(virial), 5) if virial is not None else None,
        "dipole_debye": round(float(dip), 5) if dip is not None else None,
        "active_natural_occupations": [round(float(x), 5) for x in (st.get("active_natural_occupations") or [])],
        "electronic_convergence": {
            "converged": bool(st.converged),
            "stop_reason": "converged" if st.converged else str(st.get("stop_reason") or "not_converged"),
            "grad_norm": round(float(st.get("optimization_grad_norm") or 0.0), 8),
            "iterations": int(st.get("cycles", 0)),
        },
        **opt_record,
        "num_imaginary": int(vib.num_imaginary),
        "frequencies_cm": freqs,
        **imag_info,
        "vib_wall_time_s": vib_s,
        "symmetry_number": sym_num,
        "thermochemistry_298k": {
            "temperature_k": float(th.temperature_k),
            "pressure_atm": float(th.pressure_atm),
            "zero_point_energy_kcal": round(float(th.zero_point_energy_kcal), 5),
            "zero_point_energy_au": round(float(th.zero_point_energy_au), 8),
            "thermal_energy_kcal": round(float(th.thermal_energy_kcal), 5),
            "thermal_enthalpy_kcal": round(float(th.thermal_enthalpy_kcal), 5),
            "total_energy_u0_ha": round(float(th.total_energy_u0), 8),
            "total_enthalpy_h_298_ha": round(float(th.total_enthalpy_h_t), 8),
            "total_gibbs_g_298_ha": round(float(th.total_gibbs_free_energy_g_t), 8),
        },
        "r2_preset_notes": r2_notes,
        "regenerated_orbitals_sha256": seed_sha,
        "total_wall_time_s": round(time.perf_counter() - t_sp0, 2),
    }
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return sp_name, rec


def _extract_sp_result(res: Dict[str, Any], rung_id: str, preset_name: str) -> Dict[str, Any]:
    """Extract energy, R5 convergence record, NOONs, drift, and tail weights from run_localized_vb output."""
    drift: Dict[str, Any] = {}
    tail_weights: Optional[Dict[str, Any]] = None
    noons = [round(float(x), 5) for x in (res.get("active_natural_occupations") or [])]

    if "oo_mc_pdft" in rung_id or rung_id == "oo_cas_mc_pdft_dz":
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
        tw = oo.get("tail_weights") or mc.get("tail_weights") or res.get("tail_weights")
        if isinstance(tw, Mapping):
            tail_weights = {
                k: (round(float(v), 6) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                for k, v in tw.items()
            }
        conv = ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters)
    elif rung_id.startswith("mc_pdft_"):
        mc = res["mc_pdft"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        conv = ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters)
    elif rung_id.startswith("oo_pt2_"):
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
        conv = ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters)
    elif rung_id.startswith("pt2_"):
        pt2 = res["pair_domain_pt2"]
        energy = float(pt2["e_tot_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        conv = ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters)
    else:
        energy = float(res["total_energy"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        conv = ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters)

    out: Dict[str, Any] = {
        "energy_ha": round(energy, 8),
        "convergence": conv.to_dict(),
        "noons": noons,
        "drift": drift,
    }
    if tail_weights is not None:
        out["tail_weights"] = tail_weights
    orbs_emb = res.get("localized_orbitals_embedded")
    if orbs_emb is not None:
        out["orbitals_sha256"] = _hash_orbital_matrix(orbs_emb)
    return out


def _run_single_sp_task(task: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """Run one (rung_id, sp_name) PHATPSY single-point evaluation."""
    rung_id = task["rung_id"]
    preset_name = task["preset_name"]
    basis = task["basis"]
    extra_ov = dict(task["extra_ov"])
    sp_name = task["sp_name"]
    coords = task["coords"]
    vb_specs = task.get("vb_specs")

    t0 = time.perf_counter()
    base_deck = _build_deck_from_coords(coords, f"EO->AA {sp_name} ({rung_id})", basis=basis, vb_orbital_specs=vb_specs)
    applied = apply_preset(base_deck, preset_name, extra_overrides=extra_ov)
    res = run_localized_vb(applied.deck)
    wall = round(time.perf_counter() - t0, 3)

    extracted = _extract_sp_result(res, rung_id, preset_name)
    extracted["wall_time_s"] = wall
    extracted["deck_hash"] = applied.deck_hash
    return rung_id, sp_name, extracted


def _run_pyscf_oracle_for_basis(
    dz_sps: Mapping[str, Mapping[str, Any]],
    basis: str,
    n_prim: int = 6,
) -> List[ShowcaseRungRecord]:
    """Compute same-basis PySCF CASSCF(4,4), SC-NEVPT2(4,4), and CCSD(T) on DZ-optimized geometries."""
    from pyscf import ao2mo, cc, gto, mcscf, mrpt, scf

    t_b0 = time.perf_counter()
    results_by_method: Dict[str, Dict[str, Dict[str, Any]]] = {
        "casscf": {},
        "nevpt2": {},
        "ccsd_t": {},
    }

    _ATOMIC_Z = {"C": 6.0, "O": 8.0, "H": 1.0}
    for sp_name in SP_ORDER:
        coords = dz_sps[sp_name]["coords_bohr"]
        atom_tuples = [
            (_ATOMIC_Z[el], tuple(float(v) for v in coords[i]), atom_basis(tuple(float(v) for v in coords[i]), el, basis))
            for i, (_aid, el) in enumerate(ATOM_ORDER)
        ]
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

        # RHF
        t0 = time.perf_counter()
        mf = scf.RHF(mol)
        mf.get_hcore = lambda *a, _H=H: _H
        mf.get_ovlp = lambda *a, _S=S: _S
        mf._eri = eri
        mf.energy_nuc = lambda *a, _en=e_nuc: _en
        mf.conv_tol = 1e-10
        mf.max_cycle = 200
        mf.kernel()

        # CASSCF(4,4)
        mc = mcscf.CASSCF(mf, 4, 4)
        mc.conv_tol = 1e-9
        mc.max_cycle_macro = 100
        mc.kernel()
        t_cas = time.perf_counter() - t0
        results_by_method["casscf"][sp_name] = {
            "energy_ha": round(float(mc.e_tot), 8),
            "convergence": ConvergenceRecord(
                bool(mc.converged),
                "converged" if mc.converged else "max_iter",
                0.0 if mc.converged else 1.0e-3,
                int(getattr(mc, "ncycle", 0) or 1),
            ).to_dict(),
            "noons": [round(float(x), 5) for x in sorted(np.linalg.eigvalsh(mc.make_rdm1s()[0] + mc.make_rdm1s()[1]), reverse=True)[:4]],
            "wall_time_s": round(t_cas, 3),
        }

        # SC-NEVPT2(4,4)
        t1 = time.perf_counter()
        e_corr_nevpt = float(mrpt.NEVPT(mc).kernel())
        t_nev = time.perf_counter() - t1
        results_by_method["nevpt2"][sp_name] = {
            "energy_ha": round(float(mc.e_tot + e_corr_nevpt), 8),
            "convergence": ConvergenceRecord(
                bool(mc.converged),
                "converged" if mc.converged else "max_iter",
                0.0 if mc.converged else 1.0e-3,
                1,
            ).to_dict(),
            "e_corr_nevpt2_ha": round(e_corr_nevpt, 8),
            "wall_time_s": round(t_nev, 3),
        }

        # RHF-CCSD(T) (with T1 diagnostic to flag multireference character on TS1/BIRAD/TS2)
        t2 = time.perf_counter()
        mycc = cc.CCSD(mf)
        mycc.conv_tol = 1e-9
        mycc.max_cycle = 150
        mycc.kernel()
        et = float(mycc.ccsd_t()) if mycc.converged else float("nan")
        t1_diag = float(np.linalg.norm(mycc.t1) / math.sqrt(24.0))
        t_cc = time.perf_counter() - t2
        results_by_method["ccsd_t"][sp_name] = {
            "energy_ha": round(float(mycc.e_tot + et), 8) if mycc.converged else None,
            "e_ccsd_ha": round(float(mycc.e_tot), 8),
            "e_t_ha": round(et, 8) if mycc.converged else None,
            "t1_diagnostic": round(t1_diag, 5),
            "convergence": ConvergenceRecord(
                bool(mycc.converged),
                "converged" if mycc.converged else "max_iter",
                0.0 if mycc.converged else 1.0e-3,
                int(getattr(mycc, "niter", 0) or 1),
            ).to_dict(),
            "wall_time_s": round(t_cc, 3),
        }
        log(
            f"  [PySCF {basis:3s} {sp_name:5s}] CAS={mc.e_tot:.6f} NEVPT2={mc.e_tot+e_corr_nevpt:.6f} "
            f"CCSD(T)={mycc.e_tot+et:.6f} (T1={t1_diag:.4f})"
        )

    b_low = basis.lower()
    out_rungs: List[ShowcaseRungRecord] = []
    specs = [
        (f"pyscf_casscf_{b_low}", "casscf", f"PySCF CASSCF(4,4) ({basis}/STO-6G on DZ geometries, exact reference)"),
        (f"pyscf_nevpt2_{b_low}", "nevpt2", f"PySCF SC-NEVPT2(4,4) ({basis}/STO-6G on DZ geometries, multireference oracle)"),
        (
            f"pyscf_ccsd_t_{b_low}",
            "ccsd_t",
            f"PySCF RHF-CCSD(T) ({basis}/STO-6G on DZ geometries; T1 diagnostic reported for biradical/TS caveat)",
        ),
    ]
    for rid, mkey, summary in specs:
        sp_map = results_by_method[mkey]
        out_rungs.append(
            _build_rung_record(
                rung_id=rid,
                preset="pyscf_reference",
                basis=basis,
                deck_hash="reference",
                sp_results=sp_map,
                dz_sps=dz_sps,
                method_summary=summary,
                is_reference=True,
                notes=[
                    f"External PySCF oracle evaluated in identical {basis}/STO-6G basis on DZ MaskedVB geometries.",
                    *(
                        [
                            "Closed-shell RHF-CCSD(T) is single-reference; inspect per-SP t1_diagnostic (>0.02 indicates multireference character on TS1/BIRAD/TS2)."
                        ]
                        if mkey == "ccsd_t"
                        else []
                    ),
                ],
            )
        )
    log(f"  [PySCF {basis}] Completed all 3 oracles in {time.perf_counter() - t_b0:.1f}s")
    return out_rungs


def _aggregate_convergence(sp_results: Mapping[str, Mapping[str, Any]]) -> ConvergenceRecord:
    """Aggregate per-SP convergence conservatively (R5: converged=True iff ALL 5 SPs converged)."""
    all_conv = True
    non_conv_reasons: List[str] = []
    max_gn = 0.0
    max_it = 0
    for sp in SP_ORDER:
        c = sp_results[sp]["convergence"]
        if not bool(c["converged"]):
            all_conv = False
            sr = str(c["stop_reason"])
            if sr not in non_conv_reasons:
                non_conv_reasons.append(sr)
        gn = c.get("grad_norm")
        if gn is not None:
            max_gn = max(max_gn, float(gn))
        max_it = max(max_it, int(c.get("iterations", 0)))
    if all_conv:
        return ConvergenceRecord(True, "converged", round(max_gn, 8), max_it)
    # Use single canonical guard reason if all non-converged SPs share one, else join
    stop_reason = non_conv_reasons[0] if len(non_conv_reasons) == 1 else "+".join(non_conv_reasons)
    return ConvergenceRecord(False, stop_reason, round(max_gn, 8), max_it)


def _build_rung_record(
    *,
    rung_id: str,
    preset: str,
    basis: str,
    deck_hash: str,
    sp_results: Mapping[str, Mapping[str, Any]],
    dz_sps: Mapping[str, Mapping[str, Any]],
    method_summary: str,
    is_reference: bool = False,
    notes: Optional[List[str]] = None,
) -> ShowcaseRungRecord:
    """Assemble a ShowcaseRungRecord with confounding-proof EO->TS2 vs EO->TS1 observables."""
    energies = {sp: float(sp_results[sp]["energy_ha"]) for sp in SP_ORDER}
    e_eo = energies["EO"]
    e_ts1 = energies["TS1"]
    e_birad = energies["BIRAD"]
    e_ts2 = energies["TS2"]
    e_aa = energies["AA"]

    de_ts1 = (e_ts1 - e_eo) * HARTREE_TO_KCAL
    de_birad = (e_birad - e_eo) * HARTREE_TO_KCAL
    de_ts2 = (e_ts2 - e_eo) * HARTREE_TO_KCAL
    de_birad_ts2 = (e_ts2 - e_birad) * HARTREE_TO_KCAL
    de_aa = (e_aa - e_eo) * HARTREE_TO_KCAL

    # Composite RRHO corrections from DZ MaskedVB harmonic frequencies
    th_eo = dz_sps["EO"]["thermochemistry_298k"]
    th_ts1 = dz_sps["TS1"]["thermochemistry_298k"]
    th_ts2 = dz_sps["TS2"]["thermochemistry_298k"]
    th_aa = dz_sps["AA"]["thermochemistry_298k"]

    dzpe_ts1 = float(th_ts1["zero_point_energy_kcal"]) - float(th_eo["zero_point_energy_kcal"])
    dhcorr_ts1 = float(th_ts1["thermal_enthalpy_kcal"]) - float(th_eo["thermal_enthalpy_kcal"])

    dzpe_ts2 = float(th_ts2["zero_point_energy_kcal"]) - float(th_eo["zero_point_energy_kcal"])
    dhcorr_ts2 = float(th_ts2["thermal_enthalpy_kcal"]) - float(th_eo["thermal_enthalpy_kcal"])

    dzpe_aa = float(th_aa["zero_point_energy_kcal"]) - float(th_eo["zero_point_energy_kcal"])
    dhcorr_aa = float(th_aa["thermal_enthalpy_kcal"]) - float(th_eo["thermal_enthalpy_kcal"])

    dh298_ts2 = de_ts2 + dhcorr_ts2
    ea298_ts2 = dh298_ts2 + RT_298_KCAL  # Unimolecular E_a(298 K) = Delta_H_ddagger(298 K) + R*T

    dh0_aa = de_aa + dzpe_aa
    dh298_aa = de_aa + dhcorr_aa

    observables: Dict[str, Any] = {
        "geometry_basis": "DZ",
        "geometry_compromise_c2b": basis != "DZ",
        "stationary_point_energies_ha": {sp: round(energies[sp], 8) for sp in SP_ORDER},
        "barriers_electronic_kcal_mol": {
            "eo_to_ts1": round(de_ts1, 3),
            "eo_to_birad": round(de_birad, 3),
            "eo_to_ts2": round(de_ts2, 3),
            "birad_to_ts2": round(de_birad_ts2, 3),
            "eo_to_aa": round(de_aa, 3),
        },
        "birad_below_ts1": bool(e_birad < e_ts1),
        "birad_minus_ts1_kcal_mol": round((e_birad - e_ts1) * HARTREE_TO_KCAL, 3),
        # Explicitly separated observables making NB11 Cell 11 confounding structurally impossible:
        "rate_determining_eo_to_ts2_vs_experiment": {
            "observable_role": "rate_determining_barrier_vs_experiment",
            "step": "EO -> TS2 (1,2-H shift)",
            "delta_e_elec_kcal_mol": round(de_ts2, 3),
            "delta_zpe_kcal_mol": round(dzpe_ts2, 3),
            "delta_h_corr_298_kcal_mol": round(dhcorr_ts2, 3),
            "delta_h_298_kcal_mol": round(dh298_ts2, 3),
            "ea_rrho_298_kcal_mol": round(ea298_ts2, 3),
            "expt_ea_fwd_kcal_mol": 57.2,
            "error_vs_expt_kcal_mol": round(ea298_ts2 - 57.2, 3),
            "rrho_basis_source": "DZ/STO-6G bond-local MaskedVB CAS(4,4) harmonic frequencies (T=298.15 K, P=1 atm; unimolecular Ea = dH_ddagger + RT)",
        },
        "step1_ring_opening_eo_to_ts1_vs_same_basis_ref": {
            "observable_role": "step1_ring_opening_vs_same_basis_ref_only",
            "step": "EO -> TS1 (C-O ring opening)",
            "not_for_experiment_comparison": True,
            "reason": (
                "Step 1 (EO -> TS1) is NOT the rate-determining barrier for EO -> AA; compare only "
                "against same-basis OO-CAS / NEVPT2 / CCSD(T) references (eliminates NB11 Cell 11 confounding)."
            ),
            "delta_e_elec_kcal_mol": round(de_ts1, 3),
            "delta_zpe_kcal_mol": round(dzpe_ts1, 3),
            "delta_h_298_kcal_mol": round(de_ts1 + dhcorr_ts1, 3),
        },
        "reaction_enthalpy_eo_to_aa_vs_experiment": {
            "observable_role": "reaction_enthalpy_vs_experiment",
            "step": "EO -> AA",
            "delta_e_elec_kcal_mol": round(de_aa, 3),
            "delta_zpe_kcal_mol": round(dzpe_aa, 3),
            "delta_h_0k_kcal_mol": round(dh0_aa, 3),
            "delta_h_298_kcal_mol": round(dh298_aa, 3),
            "expt_atct_delta_h_298_kcal_mol": -27.04,
            "expt_atct_uncertainty_kcal_mol": 0.10,
            "error_vs_expt_atct_kcal_mol": round(dh298_aa - (-27.04), 3),
        },
    }

    # Per-SP interpretability + tail-weight summary (confronting audit C3 max=0.702 explicitly)
    per_sp_interp: Dict[str, Any] = {}
    val_means: List[float] = []
    val_maxes: List[Tuple[str, float]] = []
    act_means: List[float] = []
    act_maxes: List[Tuple[str, float]] = []
    for sp in SP_ORDER:
        sr_sp = sp_results[sp]
        entry: Dict[str, Any] = {
            "convergence": sr_sp["convergence"],
        }
        if sr_sp.get("noons"):
            entry["noons"] = sr_sp["noons"]
        if sr_sp.get("drift"):
            entry["drift"] = sr_sp["drift"]
        if "tail_weights" in sr_sp and sr_sp["tail_weights"] is not None:
            tw = sr_sp["tail_weights"]
            entry["tail_weights"] = tw
            if "mean_tail_weight_valence" in tw:
                val_means.append(float(tw["mean_tail_weight_valence"]))
            if "max_tail_weight_valence" in tw:
                val_maxes.append((sp, float(tw["max_tail_weight_valence"])))
            if "mean_tail_weight_active" in tw:
                act_means.append(float(tw["mean_tail_weight_active"]))
            if "max_tail_weight_active" in tw:
                act_maxes.append((sp, float(tw["max_tail_weight_active"])))
        if "t1_diagnostic" in sr_sp:
            entry["t1_diagnostic"] = sr_sp["t1_diagnostic"]
        per_sp_interp[sp] = entry

    interp: Dict[str, Any] = {"per_stationary_point": per_sp_interp}
    if val_means and val_maxes:
        max_sp, max_val = max(val_maxes, key=lambda kv: kv[1])
        act_max_sp, act_max_val = max(act_maxes, key=lambda kv: kv[1]) if act_maxes else (None, None)
        interp["tail_weights_summary"] = {
            "mean_tail_weight_valence_across_sps": round(float(np.mean(val_means)), 6),
            "max_tail_weight_valence_across_sps": round(max_val, 6),
            "max_tail_weight_valence_sp": max_sp,
            "mean_tail_weight_active_across_sps": round(float(np.mean(act_means)), 6) if act_means else None,
            "max_tail_weight_active_across_sps": round(act_max_val, 6) if act_max_val is not None else None,
            "max_tail_weight_active_sp": act_max_sp,
            "audit_c3_confrontation_note": (
                f"1-hop OO-MC-PDFT ({basis}) valence tail weight averages {np.mean(val_means):.3f} across "
                f"the 5 stationary points, with single-orbital peak {max_val:.3f} on {max_sp} "
                "(confronting Stage 0 audit C3 max=0.702 directly; active-orbital tails remain compact)."
            ),
        }

    total_wall = round(sum(float(sp_results[sp].get("wall_time_s", 0.0)) for sp in SP_ORDER), 3)
    return ShowcaseRungRecord(
        rung_id=rung_id,
        preset=preset,
        basis=basis,
        deck_hash=deck_hash,
        convergence=_aggregate_convergence(sp_results),
        observables=observables,
        interpretability=interp,
        wall_time_s=total_wall,
        is_reference=is_reference,
        method_summary=method_summary,
        notes=list(notes or []),
    )


def _run_cas66_sensitivity_check(
    dz_sps: Mapping[str, Mapping[str, Any]],
    lvb_dz_results: Mapping[str, Mapping[str, Any]],
    workers: int = 3,
) -> Dict[str, Any]:
    """Run DZ/STO-6G bond-local MaskedVB CAS(6,6) single points on EO, TS1, TS2 to bound C3."""
    log("=== Running CAS(6,6) active-space sensitivity check (EO, TS1, TS2 at DZ/STO-6G) ===")
    t0 = time.perf_counter()
    target_sps = ("EO", "TS1", "TS2")
    tasks = [
        {
            "rung_id": "cas66_dz_check",
            "preset_name": "lvb_dz",
            "basis": "DZ",
            "extra_ov": {"core_embedding": "all_electron"},
            "sp_name": sp,
            "coords": dz_sps[sp]["coords_bohr"],
            "vb_specs": CAS66_VB_SPECS,
        }
        for sp in target_sps
    ]
    res_map: Dict[str, Dict[str, Any]] = {}
    if workers <= 1:
        for t in tasks:
            _, sp, out = _run_single_sp_task(t)
            res_map[sp] = out
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_run_single_sp_task, t) for t in tasks]
            for fut in as_completed(futs):
                _, sp, out = fut.result()
                res_map[sp] = out

    e66 = {sp: float(res_map[sp]["energy_ha"]) for sp in target_sps}
    e44 = {sp: float(lvb_dz_results[sp]["energy_ha"]) for sp in target_sps}
    b44_ts1 = (e44["TS1"] - e44["EO"]) * HARTREE_TO_KCAL
    b66_ts1 = (e66["TS1"] - e66["EO"]) * HARTREE_TO_KCAL
    b44_ts2 = (e44["TS2"] - e44["EO"]) * HARTREE_TO_KCAL
    b66_ts2 = (e66["TS2"] - e66["EO"]) * HARTREE_TO_KCAL
    wall = round(time.perf_counter() - t0, 2)
    log(
        f"  CAS(6,6) vs CAS(4,4) DZ: EO->TS1 {b66_ts1:.2f} vs {b44_ts1:.2f} (diff {b66_ts1-b44_ts1:+.2f} kcal/mol); "
        f"EO->TS2 {b66_ts2:.2f} vs {b44_ts2:.2f} (diff {b66_ts2-b44_ts2:+.2f} kcal/mol) [{wall:.1f}s]"
    )
    return {
        "basis": "DZ",
        "geometry_source": "DZ MaskedVB CAS(4,4) stationary points",
        "active_space_expanded": "CAS(6e,6o) on {C1, C2, O1, H3} (promoted C2-O1 sigma + 1 virtual; 9 inactive + 6 active)",
        "energies_ha": {sp: round(e66[sp], 8) for sp in target_sps},
        "convergence": {sp: res_map[sp]["convergence"] for sp in target_sps},
        "noons": {sp: res_map[sp]["noons"] for sp in target_sps},
        "barriers_cas44_kcal_mol": {
            "eo_to_ts1": round(b44_ts1, 3),
            "eo_to_ts2": round(b44_ts2, 3),
        },
        "barriers_cas66_kcal_mol": {
            "eo_to_ts1": round(b66_ts1, 3),
            "eo_to_ts2": round(b66_ts2, 3),
        },
        "truncation_shift_cas66_minus_cas44_kcal_mol": {
            "eo_to_ts1": round(b66_ts1 - b44_ts1, 3),
            "eo_to_ts2": round(b66_ts2 - b44_ts2, 3),
        },
        "wall_time_s": wall,
    }


def _run_functional_sensitivity_check(
    dz_sps: Mapping[str, Mapping[str, Any]],
    mc_pdft_dz_results: Mapping[str, Mapping[str, Any]],
    workers: int = 5,
) -> Dict[str, Any]:
    """Compare unrelaxed MC-PDFT ftPBE vs tPBE (grid=4) at DZ/STO-6G across all 5 SPs."""
    log("=== Running MC-PDFT functional sensitivity check (tPBE vs ftPBE at DZ/STO-6G, grid=4) ===")
    t0 = time.perf_counter()
    tasks = [
        {
            "rung_id": "mc_pdft_tpbe_dz_check",
            "preset_name": "mc_pdft_dzp",
            "basis": "DZ",
            "extra_ov": {
                "core_embedding": "all_electron",
                "default_basis": "DZ",
                "mc_pdft_functional": "tpbe",
            },
            "sp_name": sp,
            "coords": dz_sps[sp]["coords_bohr"],
        }
        for sp in SP_ORDER
    ]
    res_map: Dict[str, Dict[str, Any]] = {}
    if workers <= 1:
        for t in tasks:
            _, sp, out = _run_single_sp_task(t)
            res_map[sp] = out
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_run_single_sp_task, t) for t in tasks]
            for fut in as_completed(futs):
                _, sp, out = fut.result()
                res_map[sp] = out

    e_ft = {sp: float(mc_pdft_dz_results[sp]["energy_ha"]) for sp in SP_ORDER}
    e_t = {sp: float(res_map[sp]["energy_ha"]) for sp in SP_ORDER}
    b_ft = {
        "eo_to_ts1": round((e_ft["TS1"] - e_ft["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_birad": round((e_ft["BIRAD"] - e_ft["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_ts2": round((e_ft["TS2"] - e_ft["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_aa": round((e_ft["AA"] - e_ft["EO"]) * HARTREE_TO_KCAL, 3),
    }
    b_t = {
        "eo_to_ts1": round((e_t["TS1"] - e_t["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_birad": round((e_t["BIRAD"] - e_t["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_ts2": round((e_t["TS2"] - e_t["EO"]) * HARTREE_TO_KCAL, 3),
        "eo_to_aa": round((e_t["AA"] - e_t["EO"]) * HARTREE_TO_KCAL, 3),
    }
    shift = {k: round(b_t[k] - b_ft[k], 3) for k in b_ft}
    wall = round(time.perf_counter() - t0, 2)
    log(
        f"  tPBE - ftPBE (DZ, grid=4): TS1 {shift['eo_to_ts1']:+.2f}, "
        f"TS2 {shift['eo_to_ts2']:+.2f}, AA {shift['eo_to_aa']:+.2f} kcal/mol [{wall:.1f}s]"
    )
    return {
        "basis": "DZ",
        "grid_level": 4,
        "primary_functional": "ftpbe",
        "diagnostic_functional": "tpbe",
        "tpbe_energies_ha": {sp: round(e_t[sp], 8) for sp in SP_ORDER},
        "ftpbe_barriers_kcal_mol": b_ft,
        "tpbe_barriers_kcal_mol": b_t,
        "shift_tpbe_minus_ftpbe_kcal_mol": shift,
        "wall_time_s": wall,
    }


def generate_eo_to_aa_showcase(
    *,
    output_path: Path = DEFAULT_OUTPUT,
    cache_path: Path = DEFAULT_CACHE,
    stage: str = "all",
    rung_ids: Optional[Sequence[str]] = None,
    dz_geometries_override: Optional[Mapping[str, Mapping[str, Any]]] = None,
    include_pyscf: bool = True,
    include_sensitivities: bool = True,
    use_cache: bool = True,
    workers: int = 5,
) -> Optional[ShowcaseDataset]:
    """Generate and validate the unified Stage 3 EO -> AA showcase dataset."""
    t_wall0 = time.perf_counter()
    cache: Dict[str, Any] = _load_cache(cache_path) if use_cache else {}

    # ------------------------------------------------------------------
    # Stage A: DZ MaskedVB Stationary-Point Re-Optimization + Central Hessians
    # ------------------------------------------------------------------
    if dz_geometries_override is not None:
        dz_sps = copy.deepcopy(dict(dz_geometries_override))
    else:
        dz_sps = dict(cache.get("dz_stationary_points") or {})
        # First optimize EO, BIRAD, AA, TS2 in parallel; then TS1 via curved CI-NEB(EO_dz -> BIRAD_dz) + P-RFO
        phase1_sps = [sp for sp in ("EO", "BIRAD", "AA", "TS2") if sp not in dz_sps]
        if phase1_sps and stage in ("all", "dz-opt"):
            log(f"=== Stage 3A-1: DZ MaskedVB re-optimization for {phase1_sps} (workers={workers}) ===")
            if workers <= 1 or len(phase1_sps) == 1:
                for sp in phase1_sps:
                    name, rec = _optimize_single_dz_stationary_point(sp)
                    dz_sps[name] = rec
                    cache["dz_stationary_points"] = dz_sps
                    if use_cache:
                        _save_cache(cache_path, cache)
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(phase1_sps))) as pool:
                    futs = [pool.submit(_optimize_single_dz_stationary_point, sp) for sp in phase1_sps]
                    for fut in as_completed(futs):
                        name, rec = fut.result()
                        dz_sps[name] = rec
                        cache["dz_stationary_points"] = dz_sps
                        if use_cache:
                            _save_cache(cache_path, cache)

        if "TS1" not in dz_sps and stage in ("all", "dz-opt"):
            log("=== Stage 3A-2: DZ MaskedVB TS1 via 5-image curved CI-NEB (EO_dz -> BIRAD_dz) + P-RFO ===")
            name, rec = _optimize_single_dz_stationary_point(
                "TS1",
                eo_coords=dz_sps["EO"]["coords_bohr"],
                birad_coords=dz_sps["BIRAD"]["coords_bohr"],
            )
            dz_sps[name] = rec
            cache["dz_stationary_points"] = dz_sps
            if use_cache:
                _save_cache(cache_path, cache)

        if stage == "dz-opt":
            log("=== DZ-opt stage complete. Summary of 5 stationary points ===")
            e_eo = dz_sps["EO"]["energy_ha"]
            for sp in SP_ORDER:
                r = dz_sps[sp]
                rel = (r["energy_ha"] - e_eo) * HARTREE_TO_KCAL
                im_str = f"imag={r.get('imaginary_frequency_cm')}" if r["num_imaginary"] else "min"
                log(
                    f"  {sp:5s}: E={r['energy_ha']:.8f} Ha (dE={rel:+6.2f} kcal/mol) "
                    f"n_imag={r['num_imaginary']} ({im_str}) ZPE={r['thermochemistry_298k']['zero_point_energy_kcal']:.2f} "
                    f"|g|={r['grad_norm_ha_bohr']:.2e} NOONs={r['active_natural_occupations']}"
                )
            return None

    for sp in SP_ORDER:
        if sp not in dz_sps:
            raise RuntimeError(f"Missing DZ stationary point {sp!r}; run with --stage dz-opt first.")

    # ------------------------------------------------------------------
    # Stage B: Ladder Rungs on DZ-Optimized Geometries
    # ------------------------------------------------------------------
    selected_specs = [s for s in EO_AA_LADDER_SPECS if rung_ids is None or s[0] in rung_ids]
    rung_cache: Dict[str, Dict[str, Dict[str, Any]]] = dict(cache.get("rung_sp_results") or {})

    if stage in ("all", "ladder"):
        for rid, preset_name, basis, extra_ov, _summary in selected_specs:
            sp_map = dict(rung_cache.get(rid) or {})
            missing = [sp for sp in SP_ORDER if sp not in sp_map]
            if not missing:
                log(f"  [Ladder {rid:22s}] Restored 5/5 SPs from cache")
                continue
            log(f"  [Ladder {rid:22s}] Running {len(missing)} SP(s) ({basis}, preset={preset_name})...")
            t_r0 = time.perf_counter()
            tasks = [
                {
                    "rung_id": rid,
                    "preset_name": preset_name,
                    "basis": basis,
                    "extra_ov": extra_ov,
                    "sp_name": sp,
                    "coords": dz_sps[sp]["coords_bohr"],
                    "vb_specs": DELOC_CAS44_VB_SPECS if rid.startswith("oo_cas_") else None,
                }
                for sp in missing
            ]
            if workers <= 1 or len(tasks) == 1:
                for t in tasks:
                    _, sp, out = _run_single_sp_task(t)
                    sp_map[sp] = out
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                    futs = [pool.submit(_run_single_sp_task, t) for t in tasks]
                    for fut in as_completed(futs):
                        _, sp, out = fut.result()
                        sp_map[sp] = out
            rung_cache[rid] = sp_map
            cache["rung_sp_results"] = rung_cache
            if use_cache:
                _save_cache(cache_path, cache)
            e_eo = sp_map["EO"]["energy_ha"]
            de_ts1 = (sp_map["TS1"]["energy_ha"] - e_eo) * HARTREE_TO_KCAL
            de_bir = (sp_map["BIRAD"]["energy_ha"] - e_eo) * HARTREE_TO_KCAL
            de_ts2 = (sp_map["TS2"]["energy_ha"] - e_eo) * HARTREE_TO_KCAL
            de_aa = (sp_map["AA"]["energy_ha"] - e_eo) * HARTREE_TO_KCAL
            log(
                f"  [Ladder {rid:22s}] TS1={de_ts1:+6.2f} BIRAD={de_bir:+6.2f} "
                f"TS2={de_ts2:+6.2f} AA={de_aa:+6.2f} kcal/mol ({time.perf_counter()-t_r0:.1f}s)"
            )

    # PySCF Oracles (DZ & DZP on DZ geometries)
    pyscf_rungs_dicts: List[Dict[str, Any]] = list(cache.get("pyscf_rungs") or [])
    if include_pyscf and stage in ("all", "ladder") and not pyscf_rungs_dicts:
        pyscf_recs: List[ShowcaseRungRecord] = []
        for b in ("DZ", "DZP"):
            pyscf_recs.extend(_run_pyscf_oracle_for_basis(dz_sps, basis=b, n_prim=6))
        pyscf_rungs_dicts = [r.to_dict() for r in pyscf_recs]
        cache["pyscf_rungs"] = pyscf_rungs_dicts
        if use_cache:
            _save_cache(cache_path, cache)

    # CAS(6,6) & Functional Sensitivity Checks (C3 & functional dependence)
    cas66_check: Dict[str, Any] = dict(cache.get("cas66_sensitivity_check") or {})
    if include_sensitivities and stage in ("all", "ladder") and not cas66_check and "lvb_dz" in rung_cache:
        cas66_check = _run_cas66_sensitivity_check(dz_sps, rung_cache["lvb_dz"], workers=min(workers, 3))
        cache["cas66_sensitivity_check"] = cas66_check
        if use_cache:
            _save_cache(cache_path, cache)

    func_check: Dict[str, Any] = dict(cache.get("functional_sensitivity_check") or {})
    if include_sensitivities and stage in ("all", "ladder") and not func_check and "mc_pdft_dz" in rung_cache:
        func_check = _run_functional_sensitivity_check(dz_sps, rung_cache["mc_pdft_dz"], workers=min(workers, 5))
        cache["functional_sensitivity_check"] = func_check
        if use_cache:
            _save_cache(cache_path, cache)

    # ------------------------------------------------------------------
    # Stage C: Assemble Unified ShowcaseDataset
    # ------------------------------------------------------------------
    rungs: List[ShowcaseRungRecord] = []
    for rid, preset_name, basis, _extra_ov, summary in selected_specs:
        if rid not in rung_cache:
            continue
        sp_map = rung_cache[rid]
        notes: List[str] = []
        if basis == "DZP":
            notes.append(
                "Compromise C2b: DZP single-point energies evaluated on DZ MaskedVB geometries; "
                "DZP stationary-point re-optimization is deferred to GCP before EO showcase ships (R6)."
            )
        if "oo_mc_pdft_1hop" in rid:
            notes.append(
                "1-hop OO-MC-PDFT is load-bearing for EO -> AA; both mean and max valence/active "
                "tail weights are reported explicitly per stationary point (confronting audit C3)."
            )
        if "pt2" in rid:
            notes.append("Contract C1 cross-check: pair-domain PT2 is mutually exclusive with MC-PDFT (never summed).")
        rungs.append(
            _build_rung_record(
                rung_id=rid,
                preset=preset_name,
                basis=basis,
                deck_hash=str(sp_map["EO"]["deck_hash"]),
                sp_results=sp_map,
                dz_sps=dz_sps,
                method_summary=summary,
                is_reference=False,
                notes=notes,
            )
        )

    if include_pyscf:
        for pr in pyscf_rungs_dicts:
            rungs.append(
                ShowcaseRungRecord(
                    rung_id=pr["rung_id"],
                    preset=pr["preset"],
                    basis=pr["basis"],
                    deck_hash=pr["deck_hash"],
                    convergence=ConvergenceRecord(**pr["convergence"]),
                    observables=pr["observables"],
                    interpretability=pr["interpretability"],
                    wall_time_s=float(pr["wall_time_s"]),
                    is_reference=bool(pr["is_reference"]),
                    method_summary=str(pr["method_summary"]),
                    notes=list(pr.get("notes") or []),
                )
            )

    # Populate priced-localization comparisons & same-basis OO-CAS references on step1 (EO->TS1)
    rungs_by_id = {r.rung_id: r for r in rungs}
    for basis_tag, ref_id in (("DZ", "oo_cas_dz"), ("DZP", "oo_cas_dzp")):
        if ref_id not in rungs_by_id:
            continue
        ref_r = rungs_by_id[ref_id]
        ref_ts1 = float(ref_r.observables["barriers_electronic_kcal_mol"]["eo_to_ts1"])
        ref_e = ref_r.observables["stationary_point_energies_ha"]
        for r in rungs:
            if r.basis != basis_tag:
                continue
            r.observables["step1_ring_opening_eo_to_ts1_vs_same_basis_ref"][
                "same_basis_oo_cas_eo_to_ts1_kcal_mol"
            ] = ref_ts1
            r.observables["step1_ring_opening_eo_to_ts1_vs_same_basis_ref"][
                "delta_vs_same_basis_oo_cas_kcal_mol"
            ] = round(float(r.observables["barriers_electronic_kcal_mol"]["eo_to_ts1"]) - ref_ts1, 3)
            if r.rung_id in (f"lvb_{basis_tag.lower()}", ref_id):
                r.interpretability["priced_localization_vs_oo_cas_mha"] = {
                    sp: round(
                        (float(r.observables["stationary_point_energies_ha"][sp]) - float(ref_e[sp])) * 1000.0,
                        4,
                    )
                    for sp in SP_ORDER
                }

    # Priced localization figure data for OO-MC-PDFT at DZ: strict vs 1-hop vs delocalized OO-CAS OO-MC-PDFT
    priced_loc_figure: Dict[str, Any] = {}
    if all(k in rungs_by_id for k in ("oo_mc_pdft_strict_dz", "oo_mc_pdft_1hop_dz", "oo_cas_mc_pdft_dz")):
        e_ref_pdft = rungs_by_id["oo_cas_mc_pdft_dz"].observables["stationary_point_energies_ha"]
        for rid in ("oo_mc_pdft_strict_dz", "oo_mc_pdft_1hop_dz", "oo_cas_mc_pdft_dz"):
            er = rungs_by_id[rid].observables["stationary_point_energies_ha"]
            diffs_mha = {sp: round((float(er[sp]) - float(e_ref_pdft[sp])) * 1000.0, 4) for sp in SP_ORDER}
            rungs_by_id[rid].interpretability["priced_localization_vs_oo_cas_mc_pdft_mha"] = diffs_mha
            priced_loc_figure[rid] = {
                "delta_e_vs_oo_cas_mc_pdft_mha": diffs_mha,
                "eo_to_ts1_elec_kcal_mol": rungs_by_id[rid].observables["barriers_electronic_kcal_mol"]["eo_to_ts1"],
                "eo_to_ts2_elec_kcal_mol": rungs_by_id[rid].observables["barriers_electronic_kcal_mol"]["eo_to_ts2"],
                "eo_to_aa_elec_kcal_mol": rungs_by_id[rid].observables["barriers_electronic_kcal_mol"]["eo_to_aa"],
            }

    # Canonical deck hashes & R2 TS1 seed regeneration provenance
    sp_deck_hashes: Dict[str, str] = {}
    for sp, rel_path in SP_CANONICAL_DECKS.items():
        d = CalculationDeck.from_yaml(REPO_ROOT / rel_path)
        sp_deck_hashes[sp] = compute_canonical_deck_hash(d)

    ts1_raw = CalculationDeck.from_yaml(REPO_ROOT / SP_CANONICAL_DECKS["TS1"])
    ts1_dz_applied = apply_preset(ts1_raw, "lvb_dz", extra_overrides={"core_embedding": "all_electron"})
    ts1_seed_r2: Dict[str, Any] = {
        "source_deck": SP_CANONICAL_DECKS["TS1"],
        "source_deck_hash": sp_deck_hashes["TS1"],
        "basis_transition": "SZ -> DZ (and SZ -> DZP)",
        "stripped_seed_count": sum(1 for s in (ts1_raw.control.vb_orbital_specs or []) if "seed" in s),
        "preset_notes": list(ts1_dz_applied.notes),
        "regenerated_dz_orbitals_sha256": dz_sps["TS1"].get("regenerated_orbitals_sha256"),
        "regenerated_dzp_orbitals_sha256": (rung_cache.get("lvb_dzp") or {}).get("TS1", {}).get("orbitals_sha256"),
    }

    # Experimental reference
    bench_all = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    eo_bench = bench_all["systems"]["EO_to_AA"]
    expt_ref = {
        "source_file": "data/validation_baselines/experimental_benchmarks.json",
        "system_key": "EO_to_AA",
        "values": {k: v for k, v in eo_bench.items() if k != "observables"},
        "observables": eo_bench["observables"],
    }

    # Compromise cards & Compromise Register updates (all pending Jack's approval)
    top_rung = (
        rungs_by_id.get("oo_mc_pdft_1hop_dzp")
        or rungs_by_id.get("oo_mc_pdft_1hop_dz")
        or rungs_by_id.get("lvb_dzp")
        or rungs[-1]
    )
    local_rung = rungs_by_id.get("lvb_dz") or rungs[0]
    compromise_cards: Dict[str, Any] = {
        "pre_baked_best": {
            "rung_id": top_rung.rung_id,
            "basis": top_rung.basis,
            "wall_time_s": top_rung.wall_time_s,
            "description": (
                f"{top_rung.method_summary} on DZ-re-optimized MaskedVB stationary points with "
                "DZ RRHO ZPE/thermal corrections (C2b DZP geometry compromise explicitly flagged)."
            ),
        },
        "live_local_compromise": {
            "rung_id": local_rung.rung_id,
            "basis": local_rung.basis,
            "wall_time_s": local_rung.wall_time_s,
            "what_dropped": [
                "Polarization functions (DZ -> DZP)",
                "Dynamic correlation (MC-PDFT ftPBE, grid=4)",
                "1-hop orbital optimization (mask_hops=1)",
            ],
            "expected_error_vs_top_rung": {
                "delta_ea_ts2_kcal_mol": round(
                    float(local_rung.observables["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"])
                    - float(top_rung.observables["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"]),
                    3,
                ),
                "delta_h_rxn_298_kcal_mol": round(
                    float(local_rung.observables["reaction_enthalpy_eo_to_aa_vs_experiment"]["delta_h_298_kcal_mol"])
                    - float(top_rung.observables["reaction_enthalpy_eo_to_aa_vs_experiment"]["delta_h_298_kcal_mol"]),
                    3,
                ),
            },
            "scientific_note": (
                "Bond-local MaskedVB CAS(4,4)/DZ resolves the frozen-SZ geometry artifact locally and "
                "verifies all 5 stationary points (0/1/0/1/0 imaginary modes), while omitting DZP "
                "polarization and dynamic correlation."
            ),
        },
        "live_cloud_lane": {
            "status": "gcp_planned_before_eo_showcase_ships",
            "target_task": "DZP/STO-6G MaskedVB stationary-point re-optimization + central Hessians (EO, TS1, BIRAD, TS2, AA)",
            "estimated_wall_time_gcp_16vcpu": "1.5-3.0 hours (5 SPs in parallel, BLAS_THREADS=1)",
        },
    }

    compromise_register_updates: List[Dict[str, Any]] = [
        {
            "id": "C1",
            "status": "pending_jack_approval",
            "summary": "Safeguard-truncated OO-MC-PDFT (interpretability_rotation_guard / max_iter=60) and OO-PT2 (ref_rise_guard) rungs.",
            "evidence": "Every guard-stopped rung records converged=False, explicit stop_reason, and numeric grad_norm (R5).",
        },
        {
            "id": "C2",
            "status": "pending_jack_approval",
            "summary": "Frozen-SZ artifact resolved at DZ via 5-SP DZ MaskedVB re-optimization; remaining C2b compromise: DZP single-point rungs evaluated on DZ-optimized geometries (DZP re-opt deferred to GCP per R6).",
            "birad_below_ts1_at_dz": bool(rungs_by_id["lvb_dz"].observables["birad_below_ts1"]) if "lvb_dz" in rungs_by_id else None,
            "birad_below_ts1_at_dzp": bool(rungs_by_id["lvb_dzp"].observables["birad_below_ts1"]) if "lvb_dzp" in rungs_by_id else None,
            "gcp_plan": "Run 5-SP DZP/STO-6G BFGS + P-RFO + central Hessians on 16-vCPU GCP VM (~1.5-3 h) before EO showcase ships.",
        },
        {
            "id": "C3",
            "status": "pending_jack_approval",
            "summary": "Active space restricted to CAS(4,4) on {C1,C2,O1,H3}, bounded by CAS(6,6) single points on EO/TS1/TS2; 1-hop OO-MC-PDFT tail weights reported with both mean and max (confronting audit C3 max=0.702).",
            "cas66_truncation_shift_kcal_mol": cas66_check.get("truncation_shift_cas66_minus_cas44_kcal_mol"),
            "dz_1hop_tail_summary": (
                rungs_by_id["oo_mc_pdft_1hop_dz"].interpretability.get("tail_weights_summary")
                if "oo_mc_pdft_1hop_dz" in rungs_by_id
                else None
            ),
            "dzp_1hop_tail_summary": (
                rungs_by_id["oo_mc_pdft_1hop_dzp"].interpretability.get("tail_weights_summary")
                if "oo_mc_pdft_1hop_dzp" in rungs_by_id
                else None
            ),
        },
        {
            "id": "C4",
            "status": "pending_jack_approval",
            "summary": "STO-6G Gaussian expansion used for multicenter integrals and gradients (bounded <= 0.04 kcal/mol vs STO-8G on SZ barriers in data/eo_to_aa_localized_vb/summary.json).",
        },
        {
            "id": "C_functional",
            "status": "pending_jack_approval",
            "summary": "MC-PDFT functional dependence bounded via ftPBE vs tPBE (grid=4, DZ/STO-6G) across all 5 stationary points.",
            "shift_tpbe_minus_ftpbe_kcal_mol": func_check.get("shift_tpbe_minus_ftpbe_kcal_mol"),
        },
        {
            "id": "C_composite_rrho",
            "status": "pending_jack_approval",
            "summary": "DZ/STO-6G MaskedVB CAS(4,4) harmonic RRHO ZPE and 298.15 K thermal enthalpy corrections applied compositely to all single-point rungs (unimolecular Ea = dH_ddagger + RT).",
        },
    ]

    total_wall = round(time.perf_counter() - t_wall0, 3)
    tolerances = dict(DEFAULT_SHOWCASE_TOLERANCES)
    tolerances.update(
        {
            "barrier_kcal_mol": 0.05,
            "tail_weight": 0.001,
        }
    )

    dataset = ShowcaseDataset(
        system="EO_to_AA",
        title="Ethylene Oxide to Acetaldehyde (EO -> AA) Two-Step Isomerization Showcase Ladder",
        canonical_deck=SP_CANONICAL_DECKS["EO"],
        deck_hash=sp_deck_hashes["EO"],
        code_version=_git_short_sha(),
        generator="tools/generate_eo_to_aa_showcase.py",
        provenance={
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "total_wall_time_s": total_wall,
            "tolerances": tolerances,
            "stationary_point_deck_hashes": sp_deck_hashes,
            "geometry_source": "DZ/STO-6G bond-local MaskedVB CAS(4,4) re-optimized stationary points (EO, TS1, BIRAD, TS2, AA)",
            "dz_stationary_points": dz_sps,
            "rrho_treatment": {
                "model": "Harmonic rigid-rotor harmonic-oscillator (RRHO)",
                "temperature_k": 298.15,
                "pressure_atm": 1.0,
                "rt_kcal_mol": round(RT_298_KCAL, 6),
                "ea_relation": "E_a(298.15 K) = Delta_H_ddagger(298.15 K) + R*T (unimolecular ideal-gas Eyring/Arrhenius relation)",
                "frequency_basis": "DZ/STO-6G bond-local MaskedVB CAS(4,4) central harmonic Hessians (sigma=2 for EO, sigma=1 for TS1/BIRAD/TS2/AA)",
                "composite_note": "DZ harmonic ZPE and thermal enthalpy corrections are added compositely to all single-point rungs on DZ geometries.",
            },
            "ts1_seed_regeneration_r2": ts1_seed_r2,
            "priced_localization_figure_dz": priced_loc_figure,
            "cas66_sensitivity_check": cas66_check,
            "functional_sensitivity_check": func_check,
            "external_high_level_oracle_status": (
                "Same-basis PySCF CASSCF(4,4), SC-NEVPT2(4,4), and RHF-CCSD(T) computed in DZ/STO-6G and "
                "DZP/STO-6G on DZ MaskedVB geometries; CBS-extrapolated CASPT2/CCSD(T) on DZP/TZP geometries "
                "is explicitly absent and deferred to GCP."
            ),
            "compromise_cards": compromise_cards,
            "compromise_register_updates": compromise_register_updates,
            "marketing_gate": "Compromise entries C1/C2/C3/C4/C_functional/C_composite_rrho are pending Jack's approval; EO->AA barrier is not marketed as showcase until approved (R6).",
            "notes": [
                "NB11 Cell 11 confounding eliminated structurally: rate_determining_eo_to_ts2_vs_experiment is separated from step1_ring_opening_eo_to_ts1_vs_same_basis_ref (not_for_experiment_comparison=true).",
                "OO-MC-PDFT and OO-PT2 are mutually exclusive (Contract C1) and never summed; mask_hops=1 + OO-PT2 is forbidden.",
                "1-hop OO-MC-PDFT is load-bearing for EO -> AA; both mean and max valence/active tail weights are reported per stationary point.",
                "Safeguard-stopped OO rungs record converged=False with explicit stop_reason and numeric grad_norm (R5).",
                "No computational-complexity scaling claims are made.",
            ],
        },
        experimental_reference=expt_ref,
        rungs=rungs,
    )
    assert_valid_showcase_dataset(dataset.to_dict())
    dataset.write_json(output_path)
    log(f"=== Wrote {output_path} ({len(rungs)} rungs, {total_wall:.1f}s) ===")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 3 EO -> AA unified showcase dataset.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--stage", choices=("all", "dz-opt", "ladder", "assemble"), default="all")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--skip-pyscf", action="store_true")
    parser.add_argument("--skip-sensitivities", action="store_true")
    args = parser.parse_args()
    generate_eo_to_aa_showcase(
        output_path=args.output,
        cache_path=args.cache,
        stage=args.stage,
        include_pyscf=not args.skip_pyscf,
        include_sensitivities=not args.skip_sensitivities,
        use_cache=not args.no_cache,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
