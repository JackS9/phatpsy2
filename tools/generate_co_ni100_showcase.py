#!/usr/bin/env python3
"""Generate the TM Stage D CO/Ni(100) unified showcase dataset (``data/showcase/co_ni100_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` (schema ``1.0``)
implementing all Option A rulings, approved compromises ``TM-C1``–``TM-C7``, and the Stage D
experimental-reference corrections:
1. **Site-coexistence correction & honest multi-site ladder:** Experimentally, atop and 2-fold
   bridge CO coexist at low temperature (bridge populated at ``T <= 150-175 K`` and at
   ``theta > 0.50 ML``; atop dominates the ordered ``c(2x2)`` phase at ``theta = 0.50 ML``),
   while 4-fold hollow is NOT assumed populated on clean UHV Ni(100). All three sites
   (``top``, ``bridge``, ``hollow``) are evaluated on the **same methodological ladder** on the
   canonical ``Ni4/Ni9(100)`` plaquette with honest relative site energies ``Delta E``.
2. **Canonical decks & zero-heritage embedding (Ruling 1 Option A):**
   ``examples/CO_Ni100_{top,bridge,hollow}_localized_vb.yaml`` (``exact_backprojected``,
   ``STO-6G``, ``CAS(10e,11o)``, FM ``net_spin=8``, 605 dets; inherits ``NO/Ni(100)``
   ``Ni4/Ni9`` geometry; zero heritage ``phatpsy_scf`` JSON files).
3. **Blyholder decomposition & priced localization (``CO/Ni1/Ni8`` & ``CO/Ni4/Ni9``):**
   5-step public ``vb_orbital_specs`` Blyholder ladder (``r0_no_ct`` -> ``r1_co_to_ni_donation``
   -> ``r2_plaquette_act`` -> ``r2_full_pi`` -> ``delocalized OO-CAS``) on ``CO/Ni1/Ni8`` at
   both ``SZP_mixed`` (158 AOs) and ``DZP_mixed`` (183 AOs), plus priced localization on
   ``CO/Ni4/Ni9`` (``SZ``, atop) with 1-hop tail-weight diagnostics (``<= 0.15`` budget).
4. **Multi-site geometry optimization & harmonic ``Delta omega_CO``:**
   Symmetry-constrained upright 2D ``(z_C, r_CO)`` optimization via exact analytical gradients
   on ``CO/Ni4/Ni9`` (``top``, ``bridge``, ``hollow`` at ``SZ``) and ``CO/Ni1/Ni8``
   (``SZ``, ``SZP_mixed``, ``DZP_mixed``), reporting ``d(Ni-C)``, ``d(C-O)``, harmonic
   ``omega_CO`` and ``Delta omega_CO = omega_ads - omega_gas`` at identical levels of theory,
   ``Delta ZPE``, and transverse gradient / partial-Hessian diagnostics.
5. **Basis progression (``SZ -> SZP_mixed -> DZP_mixed``, ``DZ`` gated; Ruling 5 Option A):**
   ``SZ -> SZP_mixed`` across all three sites on ``CO/Ni4/Ni9`` (205 -> 227 AOs),
   ``SZ -> SZP_mixed -> DZP_mixed`` on ``CO/Ni1/Ni8`` (145 -> 158 -> 183 AOs), with full ``DZ``
   (410 AOs ``memmap``) and full ``DZP`` (459 AOs) on ``CO/Ni4/Ni9`` explicitly gated on GCP
   or overnight Track B ``memmap`` runs.
6. **Dynamic correlation (Contract C1 — never summed):** ``MC-PDFT`` (``ftPBE``, grid 4),
   ``OO-MC-PDFT`` (``mask_hops=0`` & ``mask_hops=1``, R5 guard-labeled), and mutually exclusive
   ``PT2`` / ``OO-PT2`` (``tier_1``, ``g=0.05``) cross-checks, each with PR #84 EDA
   (sum-rule residual ``<= 1e-8 Ha``).
7. **Thermochemical definitions:** Explicit coverage ``theta`` / temperature ``T`` and
   differential (``q_diff`` / ``q_st``) vs. integral (``q_int``) heat definitions.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python tools/generate_co_ni100_showcase.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools._tm_showcase_common import (  # noqa: E402  (pins BLAS threads on import)
    BOHR_TO_ANGSTROM,
    FCC_NI_D12_BOHR,
    FCC_NI_R_NN_BOHR,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    TM_SHOWCASE_TOLERANCES,
    approved_tm_compromise_register,
    build_where_ran_block,
    configure_tm_deck,
    extract_eda_compact,
    extract_energy_and_conv,
    extract_interpretability,
    extract_super_cycle_block,
    git_short_sha,
    load_cache,
    load_stage_b_benchmark,
    save_cache,
    utc_now_iso,
)
from phatpsy.chemisorption import (  # noqa: E402
    compute_mayer_bond_orders,
    get_mayer_bond_order,
)
from phatpsy.optimize import optimize_geometry  # noqa: E402
from phatpsy.presets import compute_canonical_deck_hash  # noqa: E402
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig  # noqa: E402
from phatpsy.showcase_dataset import (  # noqa: E402
    ConvergenceRecord,
    ShowcaseDataset,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vb_driver import (  # noqa: E402
    LocalizedVBDriver,
    build_surface_plaquette_vb_specs,
    run_localized_vb,
)
from phatpsy.vibrations import (  # noqa: E402
    ATOMIC_MASSES_AMU,
    FREQ_CONV_FACTOR,
    compute_vibrations,
)

CANONICAL_TOP_REL = "examples/CO_Ni100_top_localized_vb.yaml"
CANONICAL_BRIDGE_REL = "examples/CO_Ni100_bridge_localized_vb.yaml"
CANONICAL_HOLLOW_REL = "examples/CO_Ni100_hollow_localized_vb.yaml"
CLEAN_SLAB_DECK_REL = "examples/Ni100_slab_localized_vb.yaml"
CLEAN_SLAB_SHOWCASE_PATH = REPO_ROOT / "data" / "showcase" / "ni100_slab_showcase.json"

DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "co_ni100_showcase.json"
DEFAULT_CACHE = REPO_ROOT / "build" / "co_ni100_showcase_cache.json"
DEFAULT_WARM_DIR = REPO_ROOT / "build" / "co_ni100_warm_orbitals"

SITES: Tuple[str, ...] = ("top", "bridge", "hollow")
SITE_DECK_RELS: Dict[str, str] = {
    "top": CANONICAL_TOP_REL,
    "bridge": CANONICAL_BRIDGE_REL,
    "hollow": CANONICAL_HOLLOW_REL,
}
SITE_XY: Dict[str, Tuple[float, float]] = {
    "top": (2.355, 2.355),
    "bridge": (0.0, 2.355),
    "hollow": (0.0, 0.0),
}
ACTIVE_NI4_IDS: Tuple[str, ...] = ("Ni1", "Ni2", "Ni3", "Ni4")
HARTREE_TO_CM: float = 219474.63136320
CM_TO_KCAL_MOL: float = HARTREE_TO_KCAL / HARTREE_TO_CM

CO_NI100_TOLERANCES: Dict[str, float] = {
    **TM_SHOWCASE_TOLERANCES,
    "adsorption_energy_kcal_mol": 0.05,
    "adsorption_energy_ev": 0.002,
    "bond_length_bohr": 1.0e-3,
    "frequency_cm": 2.0,
    "blyholder_ev": 0.005,
    "mayer_bond_order": 0.005,
}


def _log(msg: str) -> None:
    print(f"[co_ni100] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Cluster / Deck Builders (100% exact_backprojected, zero heritage JSONs)
# ---------------------------------------------------------------------------

def make_gas_co_deck(r_co_bohr: float = 2.132) -> CalculationDeck:
    """Isolated gas-phase CO deck using the exact plaquette CAS(2e,3o) specification."""
    atoms = [
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, float(r_co_bohr)]),
    ]
    return CalculationDeck(
        title=f"Gas CO (CAS(2e,3o), R={r_co_bohr:.4f} Bohr)",
        net_spin=0,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=build_surface_plaquette_vb_specs(atoms),
        ),
        geometry=atoms,
    )


def make_clean_ni1_ni8_deck() -> CalculationDeck:
    """Clean C4v Ni1(active)/Ni8(frozen spectator) FCC(100) atop cluster."""
    a_nn = FCC_NI_R_NN_BOHR
    h = 0.5 * a_nn
    z_sub = -FCC_NI_D12_BOHR
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni2", element="Ni", xyz=[a_nn, 0.0, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni3", element="Ni", xyz=[-a_nn, 0.0, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni4", element="Ni", xyz=[0.0, a_nn, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni5", element="Ni", xyz=[0.0, -a_nn, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni6", element="Ni", xyz=[h, h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni7", element="Ni", xyz=[-h, h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni8", element="Ni", xyz=[-h, -h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni9", element="Ni", xyz=[h, -h, z_sub], active=False, fixed=True),
    ]
    return CalculationDeck(
        title="Clean Ni1/Ni8(100) Embedded Atop Cluster (FM, exact_backprojected)",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=build_surface_plaquette_vb_specs(atoms),
        ),
        geometry=atoms,
    )


def make_co_ni1_ni8_deck(
    z_c_bohr: float = 3.307,
    r_co_bohr: float = 2.173,
    vb_orbital_specs: Optional[List[Dict[str, Any]]] = None,
) -> CalculationDeck:
    """Embedded C4v CO/Ni1(active)/Ni8(frozen spectator) FCC(100) atop companion cluster."""
    a_nn = FCC_NI_R_NN_BOHR
    h = 0.5 * a_nn
    z_sub = -FCC_NI_D12_BOHR
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, float(z_c_bohr)]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, float(z_c_bohr + r_co_bohr)]),
        AtomConfig(id="Ni2", element="Ni", xyz=[a_nn, 0.0, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni3", element="Ni", xyz=[-a_nn, 0.0, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni4", element="Ni", xyz=[0.0, a_nn, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni5", element="Ni", xyz=[0.0, -a_nn, 0.0], active=False, fixed=True),
        AtomConfig(id="Ni6", element="Ni", xyz=[h, h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni7", element="Ni", xyz=[-h, h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni8", element="Ni", xyz=[-h, -h, z_sub], active=False, fixed=True),
        AtomConfig(id="Ni9", element="Ni", xyz=[h, -h, z_sub], active=False, fixed=True),
    ]
    specs = copy.deepcopy(vb_orbital_specs) if vb_orbital_specs is not None else build_surface_plaquette_vb_specs(atoms)
    return CalculationDeck(
        title=f"CO/Ni1/Ni8(100) Embedded Atop Companion (z_C={z_c_bohr:.3f}, r_CO={r_co_bohr:.3f} Bohr)",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=specs,
        ),
        geometry=atoms,
    )


def make_co_ni1_deck(z_c_bohr: float = 3.307, r_co_bohr: float = 2.173) -> CalculationDeck:
    """Minimal 3-atom CO/Ni1 atop model (size-series anchor & interactive compromise lane)."""
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, float(z_c_bohr)]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, float(z_c_bohr + r_co_bohr)]),
    ]
    return CalculationDeck(
        title=f"CO/Ni1 Minimal Atop Model (z_C={z_c_bohr:.3f}, r_CO={r_co_bohr:.3f} Bohr)",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=build_surface_plaquette_vb_specs(atoms),
        ),
        geometry=atoms,
    )


def make_blyholder_ni1_specs(regime: str) -> List[Dict[str, Any]]:
    """5-step public ``vb_orbital_specs`` Blyholder & priced-localization ladder on ``CO/Ni1(/Ni8)``.

    - ``r0_no_ct``: Strict fragment domains (Ni strictly on Ni1; CO strictly on C1/O1).
    - ``r1_co_to_ni_donation``: CO frontier orbitals unlocked onto Ni1 (CO -> Ni donation);
      all Ni orbitals remain strictly on Ni1 (no Ni -> CO backbonding).
    - ``r2_plaquette_act``: Canonical ``build_surface_plaquette_vb_specs`` (unlocks Ni active
      frontier orbitals onto CO).
    - ``r2_full_pi``: Also unlocks 2 Ni inactive 3d_pi + 2 CO inactive 1pi pairs across Ni1+C1+O1
      (full Blyholder 3d_pi -> 2pi* backbonding).
    - ``delocalized``: Unconstrained OO-CAS across all active atoms [Ni1, C1, O1].
    """
    if regime == "r0_no_ct":
        return (
            [{"role": "inactive", "atoms": ["Ni1"]}] * 4
            + [{"role": "active", "atoms": ["Ni1"]}] * 2
            + [
                {"role": "inactive", "atoms": ["C1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
            ]
            + [{"role": "active", "atoms": ["C1", "O1"]}] * 3
        )
    if regime == "r1_co_to_ni_donation":
        return (
            [{"role": "inactive", "atoms": ["Ni1"]}] * 4
            + [{"role": "active", "atoms": ["Ni1"]}] * 2
            + [
                {"role": "inactive", "atoms": ["C1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
            ]
            + [{"role": "active", "atoms": ["C1", "O1", "Ni1"]}] * 3
        )
    if regime == "r2_plaquette_act":
        return (
            [{"role": "inactive", "atoms": ["Ni1"]}] * 4
            + [{"role": "active", "atoms": ["Ni1", "C1", "O1"]}] * 2
            + [
                {"role": "inactive", "atoms": ["C1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
            ]
            + [{"role": "active", "atoms": ["C1", "O1", "Ni1"]}] * 3
        )
    if regime == "r2_full_pi":
        return (
            [{"role": "inactive", "atoms": ["Ni1"]}] * 2
            + [{"role": "inactive", "atoms": ["Ni1", "C1", "O1"]}] * 2
            + [{"role": "active", "atoms": ["Ni1", "C1", "O1"]}] * 2
            + [
                {"role": "inactive", "atoms": ["C1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["C1", "O1", "Ni1"]},
                {"role": "inactive", "atoms": ["C1", "O1", "Ni1"]},
            ]
            + [{"role": "active", "atoms": ["C1", "O1", "Ni1"]}] * 3
        )
    if regime == "delocalized":
        return (
            [{"role": "inactive", "atoms": ["Ni1", "C1", "O1"]}] * 8
            + [{"role": "active", "atoms": ["Ni1", "C1", "O1"]}] * 5
        )
    raise ValueError(f"Unknown Blyholder regime: {regime!r}")


def make_co_ni4_domain_specs(base_deck: CalculationDeck, variant: str) -> List[Dict[str, Any]]:
    """Domain variants on ``CO/Ni4/Ni9`` for priced localization (``strict_fragment`` -> ``plaquette_local`` -> ``delocalized``)."""
    if variant == "plaquette_local":
        return build_surface_plaquette_vb_specs(base_deck, spin_ordering="fm")
    if variant == "strict_fragment":
        specs: List[Dict[str, Any]] = []
        for nid in ACTIVE_NI4_IDS:
            specs.extend([{"role": "inactive", "atoms": [nid]}] * 4)
            specs.extend([{"role": "active", "atoms": [nid]}] * 2)
        specs.extend(
            [
                {"role": "inactive", "atoms": ["C1"]},
                {"role": "inactive", "atoms": ["O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
                {"role": "inactive", "atoms": ["C1", "O1"]},
                {"role": "active", "atoms": ["C1", "O1"]},
                {"role": "active", "atoms": ["C1", "O1"]},
                {"role": "active", "atoms": ["C1", "O1"]},
            ]
        )
        return specs
    if variant == "delocalized":
        all_act = list(ACTIVE_NI4_IDS) + ["C1", "O1"]
        base_specs = build_surface_plaquette_vb_specs(base_deck, spin_ordering="fm")
        return [{"role": s["role"], "atoms": list(all_act)} for s in base_specs]
    raise ValueError(f"Unknown CO/Ni4 domain variant: {variant!r}")


def set_upright_co_coords(deck: CalculationDeck, x: float, y: float, z_c: float, r_co: float) -> CalculationDeck:
    """Return a deep copy of ``deck`` with upright C-down CO placed at ``(x, y, z_c)`` and ``z_o = z_c + r_co``."""
    d = copy.deepcopy(deck)
    for a in d.geometry:
        if a.id == "C1":
            a.xyz = [round(float(x), 6), round(float(y), 6), round(float(z_c), 6)]
        elif a.id == "O1":
            a.xyz = [round(float(x), 6), round(float(y), 6), round(float(z_c + r_co), 6)]
    return d


def extract_co_geometry_metrics(deck: CalculationDeck) -> Dict[str, Any]:
    """Compute standardized CO adsorption geometry metrics (d_min(Ni-C), d(C-O), z_C, z_O)."""
    c_xyz = np.asarray(next(a.xyz for a in deck.geometry if a.id == "C1"), dtype=float)
    o_xyz = np.asarray(next(a.xyz for a in deck.geometry if a.id == "O1"), dtype=float)
    ni_act = [np.asarray(a.xyz, dtype=float) for a in deck.geometry if a.element == "Ni" and a.is_active]
    d_co = float(np.linalg.norm(o_xyz - c_xyz))
    d_ni_c_list = sorted(float(np.linalg.norm(c_xyz - ni)) for ni in ni_act)
    d_min_ni_c = d_ni_c_list[0]
    vec = o_xyz - c_xyz
    cos_t = float(np.clip(vec[2] / max(d_co, 1.0e-12), -1.0, 1.0))
    tilt_deg = float(math.degrees(math.acos(cos_t)))
    return {
        "z_c_bohr": round(float(c_xyz[2]), 5),
        "z_o_bohr": round(float(o_xyz[2]), 5),
        "d_min_ni_c_bohr": round(d_min_ni_c, 5),
        "d_min_ni_c_angstrom": round(d_min_ni_c * BOHR_TO_ANGSTROM, 4),
        "d_c_o_bohr": round(d_co, 5),
        "d_c_o_angstrom": round(d_co * BOHR_TO_ANGSTROM, 4),
        "tilt_deg": round(tilt_deg, 3),
        "c_xyz_bohr": [round(float(v), 5) for v in c_xyz],
        "o_xyz_bohr": [round(float(v), 5) for v in o_xyz],
    }


def extract_co_mayer_summary(res: Any, active_ni_ids: Sequence[str]) -> Dict[str, float]:
    """Extract Mayer bond orders BO(C-O), max single BO(Ni-C), and total sum BO(Ni-C)."""
    mb = compute_mayer_bond_orders(res)
    bo_co = float(get_mayer_bond_order(mb, "C1", "O1"))
    ni_c_bos = [float(get_mayer_bond_order(mb, nid, "C1")) for nid in active_ni_ids]
    return {
        "bo_c_o": round(bo_co, 4),
        "max_bo_ni_c": round(max(ni_c_bos) if ni_c_bos else 0.0, 4),
        "sum_bo_ni_c": round(sum(ni_c_bos), 4),
    }


def _extract_warm_orbitals(res: Mapping[str, Any]) -> Optional[List[np.ndarray]]:
    """Safely extract embedded localized orbitals from a driver result without NumPy truthiness traps."""
    orbs = res.get("localized_orbitals_embedded")
    if orbs is None or len(orbs) == 0:
        orbs = res.get("localized_orbitals")
    if orbs is None or len(orbs) == 0:
        return None
    return [np.asarray(v, dtype=float) for v in orbs]


def save_warm_orbitals(warm_dir: Path, key: str, res: Mapping[str, Any]) -> None:
    """Persist converged embedded orbitals to ``.npy`` for warm-starting correlated rungs."""
    orbs = _extract_warm_orbitals(res)
    if orbs is None:
        return
    warm_dir.mkdir(parents=True, exist_ok=True)
    arr = np.stack(orbs, axis=0)
    np.save(warm_dir / f"{key}.npy", arr)


def load_warm_orbitals(warm_dir: Path, key: str) -> Optional[List[np.ndarray]]:
    p = warm_dir / f"{key}.npy"
    if not p.is_file():
        return None
    arr = np.load(p)
    return [arr[i].copy() for i in range(arr.shape[0])]


# ---------------------------------------------------------------------------
# Reference Computations (Gas CO, Clean Ni4/Ni9, Clean Ni1/Ni8)
# ---------------------------------------------------------------------------

def compute_gas_co_references(
    ref_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute gas-phase CO equilibrium geometry, harmonic frequency, ZPE, and energies across bases & correlation."""
    drv = LocalizedVBDriver(quiet=True)
    gas_refs: Dict[str, Any] = ref_cache.setdefault("gas_co", {})

    for basis in ("SZ", "SZP", "DZP"):
        if basis not in gas_refs:
            _log(f"  [run] Gas CO geometry opt + harmonic frequency ({basis})...")
            t0 = time.perf_counter()
            dk0 = configure_tm_deck(make_gas_co_deck(2.132), basis_label=basis, correlation="none", convergence=1.0e-7, max_cycles=300)
            opt = optimize_geometry(dk0, driver=drv, max_steps=18, grad_tol=1.0e-4, energy_tol=1.0e-7, quiet=True)
            dk_opt = opt.optimized_deck
            r_eq = float(np.linalg.norm(np.asarray(dk_opt.geometry[1].xyz) - np.asarray(dk_opt.geometry[0].xyz)))
            vib = compute_vibrations(dk_opt, driver=drv, step_size=0.01, method="central", temperature_k=300.0, quiet=True)
            real_freqs = [float(m.frequency_cm) for m in vib.vibrational_modes if float(m.frequency_cm) > 10.0]
            omega_vb = max(real_freqs) if real_freqs else 0.0
            zpe_vb_kcal = float(vib.thermochemistry.zero_point_energy_kcal)
            mb_res = run_localized_vb(dk_opt, quiet=True)
            mb = compute_mayer_bond_orders(mb_res)
            bo_co_gas = float(get_mayer_bond_order(mb, "C1", "O1"))

            corrs: Dict[str, Any] = {}
            for corr in ("none", "mc_pdft", "oo_mc_pdft", "pt2", "oo_pt2"):
                dk_c = configure_tm_deck(make_gas_co_deck(r_eq), basis_label=basis, correlation=corr, convergence=1.0e-6, max_cycles=1000)
                tc = time.perf_counter()
                res_c = run_localized_vb(dk_c, quiet=True)
                e_c, conv_c, _ = extract_energy_and_conv(res_c, corr)
                corrs[corr] = {
                    "energy_ha": round(e_c, 8),
                    "convergence": conv_c.to_dict(),
                    "wall_time_s": round(time.perf_counter() - tc, 3),
                }

            # 3-point finite-difference harmonic frequency for MC-PDFT around r_eq (same level as surface MC-PDFT)
            h_r = 0.02
            res_0_mp = run_localized_vb(
                configure_tm_deck(make_gas_co_deck(r_eq), basis_label=basis, correlation="mc_pdft", convergence=1.0e-6, max_cycles=1000),
                quiet=True,
            )
            w_co_mp = _extract_warm_orbitals(res_0_mp)
            e_0 = extract_energy_and_conv(res_0_mp, "mc_pdft")[0]
            e_m = extract_energy_and_conv(
                run_localized_vb(
                    configure_tm_deck(make_gas_co_deck(r_eq - h_r), basis_label=basis, correlation="mc_pdft", convergence=1.0e-6, max_cycles=1000),
                    quiet=True,
                    warm_orbitals=w_co_mp,
                ),
                "mc_pdft",
            )[0]
            e_p = extract_energy_and_conv(
                run_localized_vb(
                    configure_tm_deck(make_gas_co_deck(r_eq + h_r), basis_label=basis, correlation="mc_pdft", convergence=1.0e-6, max_cycles=1000),
                    quiet=True,
                    warm_orbitals=w_co_mp,
                ),
                "mc_pdft",
            )[0]
            d2e = (e_p - 2.0 * e_0 + e_m) / (h_r * h_r)
            mu_co = (ATOMIC_MASSES_AMU["C"] * ATOMIC_MASSES_AMU["O"]) / (ATOMIC_MASSES_AMU["C"] + ATOMIC_MASSES_AMU["O"])
            omega_mp = float(FREQ_CONV_FACTOR * math.sqrt(max(d2e, 0.0) / mu_co))

            gas_refs[basis] = {
                "basis": basis,
                "r_e_bohr": round(r_eq, 5),
                "r_e_angstrom": round(r_eq * BOHR_TO_ANGSTROM, 4),
                "omega_co_vb_cm": round(omega_vb, 2),
                "omega_co_mc_pdft_cm": round(omega_mp, 2),
                "zpe_vb_kcal_mol": round(zpe_vb_kcal, 4),
                "mayer_bo_co": round(bo_co_gas, 4),
                "energies": corrs,
                "wall_time_s": round(time.perf_counter() - t0, 3),
            }
            if cache_path is not None:
                save_cache(cache_path, all_cache)
            _log(
                f"  [done] Gas CO {basis}: r_e={r_eq:.4f} Bohr, w_VB={omega_vb:.1f}, "
                f"w_MC-PDFT={omega_mp:.1f} cm^-1, BO={bo_co_gas:.3f}"
            )
    return gas_refs


def load_clean_ni4_ni9_references(
    ref_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Load verified clean Ni4/Ni9 energies from Stage C ``ni100_slab_showcase.json`` (deck_hash verified)."""
    if "clean_ni4_ni9" in ref_cache:
        return ref_cache["clean_ni4_ni9"]

    slab_deck = CalculationDeck.from_yaml(REPO_ROOT / CLEAN_SLAB_DECK_REL)
    expected_hash = compute_canonical_deck_hash(slab_deck)
    slab_data = json.loads(CLEAN_SLAB_SHOWCASE_PATH.read_text(encoding="utf-8"))
    if slab_data.get("deck_hash") != expected_hash:
        raise ValueError(
            f"Clean Ni4/Ni9 deck_hash mismatch vs {CLEAN_SLAB_SHOWCASE_PATH}: "
            f"{slab_data.get('deck_hash')} != {expected_hash}"
        )

    rungs = {r["rung_id"]: r for r in slab_data["rungs"]}
    mapping = {
        ("SZ", "none", 0): "l0_strict_1c_sz",
        ("SZ", "mc_pdft", 0): "mc_pdft_sz",
        ("SZ", "oo_mc_pdft", 0): "oo_mc_pdft_strict_sz",
        ("SZ", "oo_mc_pdft", 1): "oo_mc_pdft_1hop_sz",
        ("SZ", "pt2", 0): "pt2_sz",
        ("SZ", "oo_pt2", 0): "oo_pt2_sz",
        ("SZP_mixed", "none", 0): "lvb_szp_mixed",
        ("SZP_mixed", "mc_pdft", 0): "mc_pdft_szp_mixed",
        ("SZP_mixed", "pt2", 0): "pt2_szp_mixed",
        ("DZP_mixed", "none", 0): "lvb_dzp_mixed",
    }
    clean_map: Dict[str, Any] = {
        "source": "data/showcase/ni100_slab_showcase.json",
        "slab_deck_hash": expected_hash,
        "entries": {},
    }
    for (basis, corr, hops), rid in mapping.items():
        r = rungs[rid]
        clean_map["entries"][f"{basis}|{corr}|{hops}"] = {
            "source_rung_id": rid,
            "energy_ha": float(r["observables"]["total_energy_ha"]),
            "convergence": r["convergence"],
        }
    ref_cache["clean_ni4_ni9"] = clean_map
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return clean_map


def compute_clean_ni1_ni8_references(
    ref_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
    warm_dir: Path,
) -> Dict[str, Any]:
    """Compute clean Ni1/Ni8(100) embedded atop-cluster reference energies for SZ, SZP_mixed, DZP_mixed."""
    clean_ni1 = ref_cache.setdefault("clean_ni1_ni8", {})
    base = make_clean_ni1_ni8_deck()
    specs = (
        ("SZ", "none"),
        ("SZ", "mc_pdft"),
        ("SZ", "pt2"),
        ("SZP_mixed", "none"),
        ("SZP_mixed", "mc_pdft"),
        ("SZP_mixed", "pt2"),
        ("SZP_mixed", "oo_pt2"),
        ("DZP_mixed", "none"),
        ("DZP_mixed", "mc_pdft"),
        ("DZP_mixed", "oo_mc_pdft"),
        ("DZP_mixed", "pt2"),
        ("DZP_mixed", "oo_pt2"),
    )
    for basis, corr in specs:
        k = f"{basis}|{corr}"
        if k in clean_ni1:
            continue
        warm = load_warm_orbitals(warm_dir, f"clean_ni1_ni8_{basis}") if corr != "none" else None
        dk = configure_tm_deck(base, basis_label=basis, correlation=corr, convergence=1.0e-6, max_cycles=400)
        _log(f"  [run] Clean Ni1/Ni8 ({basis}, {corr})...")
        t0 = time.perf_counter()
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm)
        wt = round(time.perf_counter() - t0, 3)
        if corr == "none":
            save_warm_orbitals(warm_dir, f"clean_ni1_ni8_{basis}", res)
        e_ha, conv, _ = extract_energy_and_conv(res, corr)
        clean_ni1[k] = {
            "basis": basis,
            "correlation": corr,
            "energy_ha": round(e_ha, 8),
            "convergence": conv.to_dict(),
            "wall_time_s": wt,
        }
        if cache_path is not None:
            save_cache(cache_path, all_cache)
        _log(f"  [done] Clean Ni1/Ni8 ({basis}, {corr}): E={e_ha:.8f} Ha ({wt:.1f}s)")
    return clean_ni1


# ---------------------------------------------------------------------------
# 2D Upright (z_C, r_CO) Optimization + Harmonic Stretch Frequency
# ---------------------------------------------------------------------------

def _optimize_upright_2d(
    base_deck: CalculationDeck,
    *,
    site_x: float,
    site_y: float,
    basis_label: str,
    label: str,
    max_steps: int = 8,
    grad_tol: float = 8.0e-4,
    z_bounds: Tuple[float, float] = (1.30, 5.20),
    r_bounds: Tuple[float, float] = (1.90, 2.65),
    warm_dir: Optional[Path] = None,
    warm_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Symmetry-constrained upright 2D ``(z_C, r_CO)`` BFGS optimization using exact analytical gradients.

    Holds ``(x_C, y_C) = (x_O, y_O) = (site_x, site_y)`` so top/bridge/hollow preserve their
    exact site symmetry, while recording the full transverse gradient norm ``||g_xy||`` honestly.
    """
    drv = LocalizedVBDriver(quiet=True)
    c0 = np.asarray(next(a.xyz for a in base_deck.geometry if a.id == "C1"), dtype=float)
    o0 = np.asarray(next(a.xyz for a in base_deck.geometry if a.id == "O1"), dtype=float)
    z_c = float(c0[2])
    r_co = float(o0[2] - c0[2])

    idx_c = next(i for i, a in enumerate(base_deck.geometry) if a.id == "C1")
    idx_o = next(i for i, a in enumerate(base_deck.geometry) if a.id == "O1")

    t0 = time.perf_counter()
    warm = load_warm_orbitals(warm_dir, warm_key) if (warm_dir and warm_key) else None

    def eval_point(zc: float, rco: float, w_in: Optional[List[np.ndarray]]):
        dk_p = set_upright_co_coords(base_deck, site_x, site_y, zc, rco)
        dk_cfg = configure_tm_deck(dk_p, basis_label=basis_label, correlation="none", convergence=1.0e-5, max_cycles=300)
        st, g_cart = drv.energy_and_gradient(dk_cfg, method="analytical", quiet=True, warm_orbitals=w_in)
        # Chain rule: z_C = zc, z_O = zc + rco => dE/dzc = g_Cz + g_Oz, dE/drco = g_Oz
        g_2d = np.array([float(g_cart[idx_c, 2] + g_cart[idx_o, 2]), float(g_cart[idx_o, 2])], dtype=float)
        g_xy_norm = float(np.linalg.norm([g_cart[idx_c, 0], g_cart[idx_c, 1], g_cart[idx_o, 0], g_cart[idx_o, 1]]))
        w_out = _extract_warm_orbitals(st)
        return float(st["total_energy"]), g_2d, g_xy_norm, st, w_out

    e_cur, g_cur, g_xy_cur, st_cur, warm = eval_point(z_c, r_co, warm)
    x_cur = np.array([z_c, r_co], dtype=float)
    H_inv = np.diag([2.5, 0.8])  # Reasonable inverse-Hessian guess in a.u. (softer z_C, stiffer r_CO)
    history = [
        {
            "step": 0,
            "z_c_bohr": round(float(x_cur[0]), 5),
            "r_co_bohr": round(float(x_cur[1]), 5),
            "energy_ha": round(e_cur, 8),
            "grad_2d_norm": round(float(np.linalg.norm(g_cur)), 6),
        }
    ]
    _log(
        f"  [opt {label}] step 0: z_C={x_cur[0]:.4f}, r_CO={x_cur[1]:.4f}, "
        f"E={e_cur:.6f}, |g_2d|={np.linalg.norm(g_cur):.2e}, |g_xy|={g_xy_cur:.2e}"
    )

    converged = bool(np.linalg.norm(g_cur) <= grad_tol)
    at_bound = False
    for step in range(1, max_steps + 1):
        if converged:
            break
        dx = -H_inv @ g_cur
        if float(np.dot(dx, g_cur)) >= 0.0:
            dx = -np.array([2.0 * g_cur[0], 0.6 * g_cur[1]], dtype=float)
        # Trust-radius step cap
        max_step = np.array([0.25, 0.10], dtype=float)
        scale = float(max(abs(dx[0]) / max_step[0], abs(dx[1]) / max_step[1], 1.0))
        dx /= scale

        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            cand = x_cur + alpha * dx
            cand_clamped = np.array(
                [
                    float(np.clip(cand[0], z_bounds[0], z_bounds[1])),
                    float(np.clip(cand[1], r_bounds[0], r_bounds[1])),
                ],
                dtype=float,
            )
            if float(np.linalg.norm(cand_clamped - x_cur)) < 1.0e-5:
                at_bound = True
                break
            e_new, g_new, g_xy_new, st_new, warm_new = eval_point(cand_clamped[0], cand_clamped[1], warm)
            if e_new <= e_cur + 1.0e-5:
                s = cand_clamped - x_cur
                y = g_new - g_cur
                sy = float(np.dot(s, y))
                if sy > 1.0e-8:
                    rho = 1.0 / sy
                    I2 = np.eye(2)
                    H_inv = (I2 - rho * np.outer(s, y)) @ H_inv @ (I2 - rho * np.outer(y, s)) + rho * np.outer(s, s)
                x_cur, e_cur, g_cur, g_xy_cur, st_cur, warm = cand_clamped, e_new, g_new, g_xy_new, st_new, warm_new
                accepted = True
                if (
                    abs(x_cur[0] - z_bounds[0]) < 1.0e-5
                    or abs(x_cur[0] - z_bounds[1]) < 1.0e-5
                    or abs(x_cur[1] - r_bounds[0]) < 1.0e-5
                    or abs(x_cur[1] - r_bounds[1]) < 1.0e-5
                ):
                    at_bound = True
                break
        history.append(
            {
                "step": step,
                "z_c_bohr": round(float(x_cur[0]), 5),
                "r_co_bohr": round(float(x_cur[1]), 5),
                "energy_ha": round(e_cur, 8),
                "grad_2d_norm": round(float(np.linalg.norm(g_cur)), 6),
            }
        )
        _log(
            f"  [opt {label}] step {step}: z_C={x_cur[0]:.4f}, r_CO={x_cur[1]:.4f}, "
            f"E={e_cur:.6f}, |g_2d|={np.linalg.norm(g_cur):.2e}, accepted={accepted}, at_bound={at_bound}"
        )
        if float(np.linalg.norm(g_cur)) <= grad_tol:
            converged = True
            break
        if not accepted or at_bound:
            break

    if warm_dir and warm_key:
        save_warm_orbitals(warm_dir, warm_key, st_cur)

    dk_final = set_upright_co_coords(base_deck, site_x, site_y, float(x_cur[0]), float(x_cur[1]))
    geom = extract_co_geometry_metrics(dk_final)

    # 2x2 coupled harmonic (z_C, z_O) Hessian via forward finite difference of analytical gradients
    # (2 warm-started displaced calls; matches Stage 2 NO/Ni(100) partial-Hessian method)
    h_fd = 0.015
    _, g_cp, _, _, _ = eval_point(float(x_cur[0]) + h_fd, float(x_cur[1]) - h_fd, warm)
    _, g_op, _, _, _ = eval_point(float(x_cur[0]), float(x_cur[1]) + h_fd, warm)

    # Recover dE/dz_C = g_2d[0] - g_2d[1], dE/dz_O = g_2d[1]
    def cart_z_grad(g2: np.ndarray) -> np.ndarray:
        return np.array([g2[0] - g2[1], g2[1]], dtype=float)

    g0_z = cart_z_grad(g_cur)
    col_c = (cart_z_grad(g_cp) - g0_z) / h_fd
    col_o = (cart_z_grad(g_op) - g0_z) / h_fd
    H_zz = 0.5 * (np.column_stack([col_c, col_o]) + np.column_stack([col_c, col_o]).T)
    masses = np.array([ATOMIC_MASSES_AMU["C"], ATOMIC_MASSES_AMU["O"]], dtype=float)
    inv_sqrt_m = 1.0 / np.sqrt(masses)
    H_mw = (inv_sqrt_m[:, None] * H_zz) * inv_sqrt_m[None, :]
    evals = np.linalg.eigvalsh(H_mw)
    freqs_cm = [
        round(float(math.copysign(FREQ_CONV_FACTOR * math.sqrt(abs(ev)), ev)), 2)
        for ev in sorted(evals)
    ]
    omega_co = max(freqs_cm)
    omega_nic = min(freqs_cm)
    zpe_2mode_kcal = 0.5 * sum(max(f, 0.0) for f in freqs_cm) * CM_TO_KCAL_MOL

    return {
        "label": label,
        "basis": basis_label,
        "initial_z_c_bohr": round(z_c, 5),
        "initial_r_co_bohr": round(r_co, 5),
        "optimized_geometry": geom,
        "final_energy_ha": round(e_cur, 8),
        "opt_converged": converged,
        "hit_coordinate_bound": at_bound,
        "grad_2d_norm_ha_bohr": round(float(np.linalg.norm(g_cur)), 6),
        "transverse_grad_xy_norm_ha_bohr": round(g_xy_cur, 6),
        "num_steps": len(history) - 1,
        "history": history,
        "harmonic_coupled_z_modes_cm": freqs_cm,
        "omega_co_cm": round(float(omega_co), 2),
        "omega_ni_c_cm": round(float(omega_nic), 2),
        "zpe_2mode_kcal_mol": round(float(zpe_2mode_kcal), 4),
        "wall_time_s": round(time.perf_counter() - t0, 3),
    }


def _compute_mc_pdft_co_stretch_cm(
    deck: CalculationDeck,
    *,
    site_x: float,
    site_y: float,
    basis_label: str,
    e0_mp: float,
    warm: Optional[List[np.ndarray]] = None,
) -> float:
    """3-point central finite difference harmonic C-O stretch frequency on the MC-PDFT surface."""
    c_xyz = next(a.xyz for a in deck.geometry if a.id == "C1")
    o_xyz = next(a.xyz for a in deck.geometry if a.id == "O1")
    z_c = float(c_xyz[2])
    r_co = float(o_xyz[2] - c_xyz[2])
    m_c = ATOMIC_MASSES_AMU["C"]
    m_o = ATOMIC_MASSES_AMU["O"]
    mu_co = (m_c * m_o) / (m_c + m_o)
    # Displace internal C-O bond holding CO center-of-mass z fixed
    h_r = 0.025
    frac_c = m_o / (m_c + m_o)
    dk_p = set_upright_co_coords(deck, site_x, site_y, z_c - frac_c * h_r, r_co + h_r)
    dk_m = set_upright_co_coords(deck, site_x, site_y, z_c + frac_c * h_r, r_co - h_r)
    e_p = extract_energy_and_conv(
        run_localized_vb(
            configure_tm_deck(dk_p, basis_label=basis_label, correlation="mc_pdft", convergence=1.0e-5, max_cycles=400),
            quiet=True,
            warm_orbitals=warm,
        ),
        "mc_pdft",
    )[0]
    e_m = extract_energy_and_conv(
        run_localized_vb(
            configure_tm_deck(dk_m, basis_label=basis_label, correlation="mc_pdft", convergence=1.0e-5, max_cycles=400),
            quiet=True,
            warm_orbitals=warm,
        ),
        "mc_pdft",
    )[0]
    d2e = (e_p - 2.0 * e0_mp + e_m) / (h_r * h_r)
    return round(float(math.copysign(FREQ_CONV_FACTOR * math.sqrt(abs(d2e) / mu_co), d2e)), 2)


# ---------------------------------------------------------------------------
# Companion Analyses: Blyholder, Priced Localization, Size Series
# ---------------------------------------------------------------------------

def _run_blyholder_and_priced_loc_ni1_ni8(
    gas_refs: Mapping[str, Any],
    clean_ni1_refs: Mapping[str, Any],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Run 5-step public Blyholder decomposition & priced localization on CO/Ni1/Ni8 at SZP_mixed & DZP_mixed."""
    if "blyholder_co_ni1_ni8" in extra_cache:
        _log("  [cache] blyholder_co_ni1_ni8")
        return extra_cache["blyholder_co_ni1_ni8"]

    out: Dict[str, Any] = {}
    for basis_label, co_basis in (("SZP_mixed", "SZP"), ("DZP_mixed", "DZP")):
        _log(f"  [run] CO/Ni1/Ni8 Blyholder R0->R1->R2->R2+->delocalized ({basis_label})...")
        e_clean = float(clean_ni1_refs[f"{basis_label}|none"]["energy_ha"])
        e_gas = float(gas_refs[co_basis]["energies"]["none"]["energy_ha"])
        regimes: Dict[str, Any] = {}
        prev_orbs: Optional[List[np.ndarray]] = None
        for reg in ("r0_no_ct", "r1_co_to_ni_donation", "r2_plaquette_act", "r2_full_pi", "delocalized"):
            specs = make_blyholder_ni1_specs(reg)
            dk_raw = make_co_ni1_ni8_deck(z_c_bohr=3.307, r_co_bohr=2.173, vb_orbital_specs=specs)
            dk = configure_tm_deck(
                dk_raw,
                basis_label=basis_label,
                correlation="none",
                convergence=1.0e-5,
                max_cycles=1200 if reg in ("r2_full_pi", "delocalized") else 800,
            )
            t0 = time.perf_counter()
            res = run_localized_vb(dk, quiet=True, warm_orbitals=prev_orbs)
            wt = round(time.perf_counter() - t0, 3)
            # Nested subspace warm-start guarantees variational monotonicity r0 >= r1 >= r2a >= r2f >= delocalized
            prev_orbs = _extract_warm_orbitals(res)
            e_ha, conv, _ = extract_energy_and_conv(res, "none")
            interp = extract_interpretability(res, dk, spin_ordering="fm")
            mayer = extract_co_mayer_summary(res, ("Ni1",))
            q = res.get("net_charges") or {}
            regimes[reg] = {
                "deck_hash": compute_canonical_deck_hash(dk),
                "energy_ha": round(e_ha, 8),
                "e_ads_kcal_mol": round((e_ha - e_clean - e_gas) * HARTREE_TO_KCAL, 3),
                "convergence": conv.to_dict(),
                "mayer_bond_orders": mayer,
                "net_charges": {k: round(float(v), 4) for k, v in q.items()},
                "own_atom_character_mean": interp.get("own_atom_character_mean"),
                "wall_time_s": wt,
            }
            _log(
                f"    {basis_label} {reg:20s}: E={e_ha:.6f}, BO_CO={mayer['bo_c_o']:.3f}, "
                f"BO_NiC={mayer['max_bo_ni_c']:.3f}, conv={conv.converged} ({wt:.1f}s)"
            )

        e0 = regimes["r0_no_ct"]["energy_ha"]
        e1 = regimes["r1_co_to_ni_donation"]["energy_ha"]
        e2a = regimes["r2_plaquette_act"]["energy_ha"]
        e2f = regimes["r2_full_pi"]["energy_ha"]
        edel = regimes["delocalized"]["energy_ha"]

        de_co_to_ni_ev = (e1 - e0) * HARTREE_TO_EV
        de_ni_act_ev = (e2a - e1) * HARTREE_TO_EV
        de_ni_full_pi_ev = (e2f - e1) * HARTREE_TO_EV
        de_ct_full_ev = (e2f - e0) * HARTREE_TO_EV
        pi_share = abs(de_ni_full_pi_ev) / max(abs(de_co_to_ni_ev) + abs(de_ni_full_pi_ev), 1.0e-12)

        for reg, entry in regimes.items():
            entry["delta_vs_r0_ev"] = round((entry["energy_ha"] - e0) * HARTREE_TO_EV, 4)
            entry["delta_vs_r0_kcal_mol"] = round((entry["energy_ha"] - e0) * HARTREE_TO_KCAL, 3)
            entry["localization_price_vs_oo_cas_mha"] = round((entry["energy_ha"] - edel) * HARTREE_TO_MHA, 4)
            entry["localization_price_vs_oo_cas_kcal_mol"] = round((entry["energy_ha"] - edel) * HARTREE_TO_KCAL, 3)

        out[basis_label] = {
            "cluster": "CO/Ni1/Ni8 (exact_backprojected, STO-6G, zero heritage JSONs)",
            "geometry_bohr": {"z_c": 3.307, "r_co": 2.173},
            "delta_e_co_to_ni_donation_ev": round(de_co_to_ni_ev, 4),
            "delta_e_ni_active_backbonding_ev": round(de_ni_act_ev, 4),
            "delta_e_ni_to_co_full_pi_ev": round(de_ni_full_pi_ev, 4),
            "delta_e_ct_total_ev": round(de_ct_full_ev, 4),
            "pi_backbonding_share": round(pi_share, 4),
            "regimes": regimes,
        }

    extra_cache["blyholder_co_ni1_ni8"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_priced_localization_co_ni4_ni9(
    top_deck_opt: CalculationDeck,
    rungs_by_id: Mapping[str, ShowcaseRungRecord],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
    warm_dir: Path,
) -> Dict[str, Any]:
    """Price orbital localization on CO/Ni4/Ni9 (SZ, atop): strict_fragment -> plaquette_local -> 1-hop -> delocalized OO-CAS."""
    if "priced_localization_co_ni4_ni9_sz" in extra_cache:
        _log("  [cache] priced_localization_co_ni4_ni9_sz")
        return extra_cache["priced_localization_co_ni4_ni9_sz"]

    _log("  [run] Priced localization on CO/Ni4/Ni9 (SZ, atop): strict_fragment & delocalized OO-CAS...")
    warm_plaq = load_warm_orbitals(warm_dir, "ni4_sz_top")
    entries: Dict[str, Any] = {}
    for dom in ("strict_fragment", "delocalized"):
        specs = make_co_ni4_domain_specs(top_deck_opt, dom)
        dk = configure_tm_deck(
            top_deck_opt,
            basis_label="SZ",
            correlation="none",
            vb_orbital_specs=specs,
            convergence=1.0e-5,
            max_cycles=1200 if dom == "delocalized" else 800,
        )
        t0 = time.perf_counter()
        # Warm-start delocalized OO-CAS from converged plaquette_local orbitals (strictly nested subspace)
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_plaq if dom == "delocalized" else None)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(res, "none")
        interp = extract_interpretability(res, dk, spin_ordering="fm")
        mayer = extract_co_mayer_summary(res, ACTIVE_NI4_IDS)
        entries[dom] = {
            "deck_hash": compute_canonical_deck_hash(dk),
            "energy_ha": round(e_ha, 8),
            "convergence": conv.to_dict(),
            "mayer_bond_orders": mayer,
            "own_atom_character_mean": interp.get("own_atom_character_mean"),
            "wall_time_s": wt,
        }
        _log(f"    CO/Ni4/Ni9 SZ {dom:16s}: E={e_ha:.6f} Ha, BO_CO={mayer['bo_c_o']:.3f} ({wt:.1f}s)")

    plaq_rung = rungs_by_id["lvb_sz_top"]
    entries["plaquette_local"] = {
        "source_rung_id": "lvb_sz_top",
        "deck_hash": plaq_rung.deck_hash,
        "energy_ha": plaq_rung.observables["total_energy_ha"],
        "convergence": plaq_rung.convergence.to_dict(),
        "mayer_bond_orders": plaq_rung.observables["mayer_bond_orders"],
        "own_atom_character_mean": plaq_rung.interpretability.get("own_atom_character_mean"),
        "wall_time_s": plaq_rung.wall_time_s,
    }

    e_ref = entries["delocalized"]["energy_ha"]
    for dom in ("strict_fragment", "plaquette_local", "delocalized"):
        entries[dom]["localization_price_mha"] = round((entries[dom]["energy_ha"] - e_ref) * HARTREE_TO_MHA, 4)
        entries[dom]["localization_price_kcal_mol"] = round((entries[dom]["energy_ha"] - e_ref) * HARTREE_TO_KCAL, 3)

    out: Dict[str, Any] = {
        "basis": "SZ",
        "site": "top",
        "reference_variant": "delocalized",
        "entries": entries,
    }
    if "oo_mc_pdft_1hop_sz_top" in rungs_by_id and "oo_mc_pdft_strict_sz_top" in rungs_by_id:
        e_1h = rungs_by_id["oo_mc_pdft_1hop_sz_top"].observables["total_energy_ha"]
        e_st = rungs_by_id["oo_mc_pdft_strict_sz_top"].observables["total_energy_ha"]
        out["oo_mc_pdft_1hop_minus_strict_mha"] = round((e_1h - e_st) * HARTREE_TO_MHA, 4)
        out["oo_mc_pdft_1hop_tail_weights"] = rungs_by_id["oo_mc_pdft_1hop_sz_top"].interpretability.get("tail_weights")

    extra_cache["priced_localization_co_ni4_ni9_sz"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_co_size_series_sz(
    gas_refs: Mapping[str, Any],
    clean_ni1_refs: Mapping[str, Any],
    rungs_by_id: Mapping[str, ShowcaseRungRecord],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Empirical cluster size series for atop CO at fixed SZ/STO-6G: CO/Ni1 -> CO/Ni1/Ni8 -> CO/Ni4/Ni9."""
    if "size_series_sz" in extra_cache:
        _log("  [cache] size_series_sz")
        return extra_cache["size_series_sz"]

    _log("  [run] CO/Ni(100) atop size series (SZ): CO/Ni1 -> CO/Ni1/Ni8 -> CO/Ni4/Ni9...")
    # Clean Ni1 reference (SZ) via Ni1 atom in Ni2(R=25)/2 from Stage C / direct
    from tools._tm_showcase_common import compute_isolated_ni_reference

    iso_cache: Dict[str, Any] = {}
    ni1_iso_vb = compute_isolated_ni_reference("SZ", "none", iso_cache)
    ni1_iso_mp = compute_isolated_ni_reference("SZ", "mc_pdft", iso_cache)
    e_co_vb = float(gas_refs["SZ"]["energies"]["none"]["energy_ha"])
    e_co_mp = float(gas_refs["SZ"]["energies"]["mc_pdft"]["energy_ha"])

    dk_co_ni1 = configure_tm_deck(make_co_ni1_deck(3.307, 2.173), basis_label="SZ", correlation="mc_pdft", convergence=1.0e-6, max_cycles=500)
    t0 = time.perf_counter()
    res_ni1 = run_localized_vb(dk_co_ni1, quiet=True)
    wt_ni1 = round(time.perf_counter() - t0, 3)
    e_ni1_vb = float(res_ni1["total_energy"])
    e_ni1_mp, conv_ni1, _ = extract_energy_and_conv(res_ni1, "mc_pdft")
    mb_ni1 = extract_co_mayer_summary(res_ni1, ("Ni1",))

    r_ni1_ni8 = rungs_by_id["co_ni1_ni8_lvb_sz"]
    r_ni4_vb = rungs_by_id["lvb_sz_top"]
    r_ni4_mp = rungs_by_id["mc_pdft_sz_top"]

    series = [
        {
            "cluster": "CO_Ni1",
            "n_active_atoms": 3,
            "n_spectator_atoms": 0,
            "nao_full": 25,
            "e_ads_vb_kcal_mol": round((e_ni1_vb - ni1_iso_vb["energy_ha"] - e_co_vb) * HARTREE_TO_KCAL, 3),
            "e_ads_mc_pdft_kcal_mol": round((e_ni1_mp - ni1_iso_mp["energy_ha"] - e_co_mp) * HARTREE_TO_KCAL, 3),
            "mayer_bond_orders": mb_ni1,
            "converged": conv_ni1.converged,
            "wall_time_s": wt_ni1,
        },
        {
            "cluster": "CO_Ni1_Ni8",
            "n_active_atoms": 3,
            "n_spectator_atoms": 8,
            "nao_full": 145,
            "e_ads_vb_kcal_mol": r_ni1_ni8.observables["e_ads_kcal_mol"],
            "mayer_bond_orders": r_ni1_ni8.observables["mayer_bond_orders"],
            "converged": r_ni1_ni8.convergence.converged,
            "wall_time_s": r_ni1_ni8.wall_time_s,
        },
        {
            "cluster": "CO_Ni4_Ni9_top",
            "n_active_atoms": 6,
            "n_spectator_atoms": 9,
            "nao_full": 205,
            "e_ads_vb_kcal_mol": r_ni4_vb.observables["e_ads_kcal_mol"],
            "e_ads_mc_pdft_kcal_mol": r_ni4_mp.observables["e_ads_kcal_mol"],
            "mayer_bond_orders": r_ni4_vb.observables["mayer_bond_orders"],
            "converged": r_ni4_vb.convergence.converged,
            "wall_time_s": r_ni4_vb.wall_time_s,
        },
    ]
    extra_cache["size_series_sz"] = series
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return series


# ---------------------------------------------------------------------------
# Rung Runner
# ---------------------------------------------------------------------------

def _run_co_rung(
    *,
    rung_id: str,
    preset_label: str,
    basis_label: str,
    co_basis: str,
    site: str,
    cluster_label: str,
    deck: CalculationDeck,
    correlation: str,
    mask_hops: int,
    method_summary: str,
    e_clean_ha: float,
    e_gas_ha: float,
    active_ni_ids: Sequence[str],
    rung_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
    warm_dir: Path,
    warm_load_key: Optional[str] = None,
    warm_save_key: Optional[str] = None,
    opt_info: Optional[Mapping[str, Any]] = None,
    gas_omega_cm: Optional[float] = None,
    gas_zpe_kcal: Optional[float] = None,
    compute_mp_freq: bool = False,
) -> ShowcaseRungRecord:
    ckey = f"rung|{rung_id}"
    if ckey in rung_cache:
        _log(f"  [cache] {rung_id}")
        raw = rung_cache[ckey]
        return ShowcaseRungRecord(
            rung_id=raw["rung_id"],
            preset=raw["preset"],
            basis=raw["basis"],
            deck_hash=raw["deck_hash"],
            convergence=ConvergenceRecord(**raw["convergence"]),
            observables=raw["observables"],
            interpretability=raw["interpretability"],
            wall_time_s=raw["wall_time_s"],
            is_reference=raw.get("is_reference", False),
            method_summary=raw.get("method_summary", ""),
            notes=raw.get("notes", []),
        )

    dk = configure_tm_deck(
        deck,
        basis_label=basis_label,
        correlation=correlation,
        mask_hops=mask_hops,
        convergence=1.0e-5,
        max_cycles=600,
    )
    dhash = compute_canonical_deck_hash(dk)
    warm = load_warm_orbitals(warm_dir, warm_load_key) if warm_load_key else None

    _log(f"  [run] {rung_id} ({cluster_label}, site={site}, basis={basis_label}, corr={correlation}, hops={mask_hops})...")
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True, warm_orbitals=warm)
    wt = round(time.perf_counter() - t0, 3)

    if warm_save_key:
        save_warm_orbitals(warm_dir, warm_save_key, res)

    e_tot, conv, drift = extract_energy_and_conv(res, correlation)
    e_vb = float(res["total_energy"])
    eda = extract_eda_compact(res, dk, system_name=f"CO/Ni(100) {cluster_label} {site} ({rung_id})")
    interp = extract_interpretability(res, dk, drift=drift, spin_ordering="fm")
    mayer = extract_co_mayer_summary(res, active_ni_ids)
    geom = extract_co_geometry_metrics(dk)
    q_net = res.get("net_charges") or {}
    interp["net_charges"] = {str(k): round(float(v), 4) for k, v in q_net.items()}
    interp["mayer_bond_orders"] = mayer

    e_ads_ha = e_tot - e_clean_ha - e_gas_ha
    e_ads_ev = e_ads_ha * HARTREE_TO_EV
    e_ads_kcal = e_ads_ha * HARTREE_TO_KCAL

    observables: Dict[str, Any] = {
        "site": site,
        "cluster": cluster_label,
        "total_energy_ha": round(e_tot, 8),
        "vb_reference_energy_ha": round(e_vb, 8),
        "clean_slab_energy_ha": round(e_clean_ha, 8),
        "gas_co_energy_ha": round(e_gas_ha, 8),
        "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
        "e_ads_ha": round(e_ads_ha, 8),
        "e_ads_ev": round(e_ads_ev, 4),
        "e_ads_kcal_mol": round(e_ads_kcal, 3),
        "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
        "geometry": geom,
        "mayer_bond_orders": mayer,
        "correlation_family": (
            "mc_pdft"
            if correlation in ("mc_pdft", "oo_mc_pdft")
            else ("pt2" if correlation in ("pt2", "oo_pt2") else "none")
        ),
        "eda": eda,
    }

    if opt_info is not None:
        w_ads = float(opt_info["omega_co_cm"])
        observables["omega_co_cm"] = round(w_ads, 2)
        observables["omega_ni_c_cm"] = round(float(opt_info["omega_ni_c_cm"]), 2)
        if gas_omega_cm is not None:
            observables["omega_co_gas_cm"] = round(float(gas_omega_cm), 2)
            observables["delta_omega_co_cm"] = round(w_ads - float(gas_omega_cm), 2)
        if gas_zpe_kcal is not None:
            dzpe = float(opt_info["zpe_2mode_kcal_mol"]) - float(gas_zpe_kcal)
            observables["zpe_2mode_kcal_mol"] = round(float(opt_info["zpe_2mode_kcal_mol"]), 4)
            observables["delta_zpe_2mode_kcal_mol"] = round(dzpe, 4)
            observables["e_ads_zpe_kcal_mol"] = round(e_ads_kcal + dzpe, 3)

    if compute_mp_freq and correlation == "mc_pdft":
        sx, sy = SITE_XY[site] if cluster_label == "CO/Ni4/Ni9" else (0.0, 0.0)
        w_mp = _compute_mc_pdft_co_stretch_cm(
            dk,
            site_x=sx,
            site_y=sy,
            basis_label=basis_label,
            e0_mp=e_tot,
            warm=_extract_warm_orbitals(res),
        )
        observables["omega_co_cm"] = w_mp
        if gas_omega_cm is not None:
            observables["omega_co_gas_cm"] = round(float(gas_omega_cm), 2)
            observables["delta_omega_co_cm"] = round(w_mp - float(gas_omega_cm), 2)

    notes = [
        f"Finite embedded {cluster_label}(100) cluster (open BC, exact_backprojected, STO-6G; models theta -> 0 singleton limit).",
        "MC-PDFT / OO-MC-PDFT and pair-domain PT2 / OO-PT2 are mutually exclusive channels (Contract C1) and never summed.",
    ]
    if basis_label in ("SZP_mixed", "DZP_mixed"):
        notes.append(f"TM-C1 mixed basis: {co_basis} on active atoms, SZ on frozen Ni spectators.")

    rec = ShowcaseRungRecord(
        rung_id=rung_id,
        preset=preset_label,
        basis=basis_label,
        deck_hash=dhash,
        convergence=conv,
        observables=observables,
        interpretability=interp,
        wall_time_s=wt,
        is_reference=False,
        method_summary=method_summary,
        notes=notes,
    )
    _log(
        f"  [done] {rung_id}: E_ads={e_ads_kcal:+.2f} kcal/mol ({e_ads_ev:+.3f} eV), "
        f"BO_CO={mayer['bo_c_o']:.3f}, sumBO_NiC={mayer['sum_bo_ni_c']:.3f}, "
        f"conv={conv.converged} ({conv.stop_reason}), {wt:.1f}s"
    )
    rung_cache[ckey] = rec.to_dict()
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return rec


def _build_multi_site_summary(
    rungs_by_id: Mapping[str, ShowcaseRungRecord],
    site_opts: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble honest side-by-side top/bridge/hollow relative energetics across every shared ladder level."""
    levels = (
        ("lvb_sz", "SZ", "none"),
        ("mc_pdft_sz", "SZ", "mc_pdft"),
        ("oo_mc_pdft_strict_sz", "SZ", "oo_mc_pdft (mask_hops=0)"),
        ("oo_mc_pdft_1hop_sz", "SZ", "oo_mc_pdft (mask_hops=1)"),
        ("pt2_sz", "SZ", "pt2 (Contract C1)"),
        ("lvb_szp_mixed", "SZP_mixed", "none"),
        ("mc_pdft_szp_mixed", "SZP_mixed", "mc_pdft"),
        ("pt2_szp_mixed", "SZP_mixed", "pt2 (Contract C1)"),
    )
    table: List[Dict[str, Any]] = []
    for prefix, basis, corr_desc in levels:
        r_top = rungs_by_id.get(f"{prefix}_top")
        r_brg = rungs_by_id.get(f"{prefix}_bridge")
        r_hol = rungs_by_id.get(f"{prefix}_hollow")
        if not (r_top and r_brg and r_hol):
            continue
        e_t = float(r_top.observables["e_ads_kcal_mol"])
        e_b = float(r_brg.observables["e_ads_kcal_mol"])
        e_h = float(r_hol.observables["e_ads_kcal_mol"])
        site_map = {"top": e_t, "bridge": e_b, "hollow": e_h}
        lowest = min(site_map, key=lambda s: site_map[s])
        table.append(
            {
                "level": prefix,
                "basis": basis,
                "correlation": corr_desc,
                "e_ads_kcal_mol": {"top": round(e_t, 3), "bridge": round(e_b, 3), "hollow": round(e_h, 3)},
                "delta_e_vs_top_kcal_mol": {
                    "top": 0.0,
                    "bridge": round(e_b - e_t, 3),
                    "hollow": round(e_h - e_t, 3),
                },
                "delta_e_vs_top_ev": {
                    "top": 0.0,
                    "bridge": round((e_b - e_t) / (HARTREE_TO_KCAL / HARTREE_TO_EV), 4),
                    "hollow": round((e_h - e_t) / (HARTREE_TO_KCAL / HARTREE_TO_EV), 4),
                },
                "lowest_energy_site": lowest,
                "bo_c_o": {
                    "top": r_top.observables["mayer_bond_orders"]["bo_c_o"],
                    "bridge": r_brg.observables["mayer_bond_orders"]["bo_c_o"],
                    "hollow": r_hol.observables["mayer_bond_orders"]["bo_c_o"],
                },
                "sum_bo_ni_c": {
                    "top": r_top.observables["mayer_bond_orders"]["sum_bo_ni_c"],
                    "bridge": r_brg.observables["mayer_bond_orders"]["sum_bo_ni_c"],
                    "hollow": r_hol.observables["mayer_bond_orders"]["sum_bo_ni_c"],
                },
                "omega_co_cm": {
                    s: rungs_by_id[f"{prefix}_{s}"].observables.get("omega_co_cm")
                    for s in SITES
                },
                "delta_omega_co_cm": {
                    s: rungs_by_id[f"{prefix}_{s}"].observables.get("delta_omega_co_cm")
                    for s in SITES
                },
            }
        )
    return {
        "experimental_site_coexistence": (
            "Atop and 2-fold bridge coexist at low T (bridge populated at T <= 150-175 K and at "
            "theta > 0.50 ML; atop forms ordered c(2x2) at theta = 0.50 ML); 4-fold hollow is NOT "
            "assumed populated on clean UHV Ni(100)."
        ),
        "honesty_note": (
            "All three sites (top, bridge, hollow) are computed on the exact same Ni4/Ni9 plaquette "
            "and methodological ladder with zero empirical bias. Relative site energies Delta E are "
            "reported honestly, exposing minimal-SZ Ni 4p deficiency (TM-C1) and GGA/ftPBE "
            "high-coordination hollow-site overbinding (the CO/metal puzzle, TM-C4)."
        ),
        "site_geometries": {s: site_opts.get(s, {}).get("optimized_geometry") for s in SITES},
        "levels": table,
    }


def _co_ni100_compromise_register() -> List[Dict[str, Any]]:
    """Return approved TM-C1..TM-C7 compromise register tailored to CO/Ni(100)."""
    base = approved_tm_compromise_register("CO_on_Ni100")
    overrides = {
        "TM-C1": {
            "compromise": (
                "Basis truncation: CO/Ni4/Ni9 multi-site ladders run SZ -> SZP_mixed (SZP active Ni4+CO, "
                "SZ spectators Ni9, 227 AOs); CO/Ni1/Ni8 atop companion runs SZ -> SZP_mixed -> DZP_mixed "
                "(183 AOs). Full DZ (410 AOs memmap) and full DZP (459 AOs) on CO/Ni4/Ni9 are gated on "
                "GCP or overnight Track B memmap runs."
            ),
            "bound_in_dataset": (
                "SZ -> SZP_mixed multi-site ladder on CO/Ni4/Ni9 and SZ -> SZP_mixed -> DZP_mixed on CO/Ni1/Ni8."
            ),
        },
        "TM-C2": {
            "bound_in_dataset": (
                "Empirical atop size series CO/Ni1 -> CO/Ni1/Ni8 -> CO/Ni4/Ni9 (SZ), Ni4/Ni9 "
                "multi-site ordering, and clean-slab-seeded frozen-spectator rungs pricing DeltaE_super (R11)."
            ),
        },
        "TM-C4": {
            "expected_error_direction": (
                "Bare VB underbinds CO; ftPBE recovers dynamic correlation while exhibiting the known "
                "GGA CO/metal hollow-site overbinding tendency (reported honestly across top/bridge/hollow); "
                "guard-stopped OO energies carry converged=False, stop_reason, and numeric grad_norm (R5)."
            ),
            "bound_in_dataset": (
                "Same-ladder top/bridge/hollow comparison across bare VB, MC-PDFT, OO-MC-PDFT (strict & 1-hop), "
                "and mutually exclusive PT2/OO-PT2 (Contract C1)."
            ),
        },
        "TM-C5": {
            "compromise": (
                "Frozen FCC bulk Ni4/Ni9 substrate (R_NN = 4.710 Bohr); adsorbate CO coordinates (z_C, r_CO) "
                "relaxed via upright 2D optimization on top, bridge, and hollow sites."
            ),
            "bound_in_dataset": "2D upright CO geometry optimizations on Ni4/Ni9 (top/bridge/hollow) and CO/Ni1/Ni8.",
        },
    }
    for entry in base:
        if entry["id"] in overrides:
            entry.update(overrides[entry["id"]])
    return base


# ---------------------------------------------------------------------------
# Main Dataset Generator
# ---------------------------------------------------------------------------

def generate_co_ni100_showcase(
    *,
    output_path: Path = DEFAULT_OUTPUT,
    rung_ids: Optional[Sequence[str]] = None,
    include_extras: bool = True,
    use_cache: bool = True,
    cache_path: Path = DEFAULT_CACHE,
    warm_dir: Path = DEFAULT_WARM_DIR,
) -> ShowcaseDataset:
    t_wall0 = time.perf_counter()
    site_decks_raw = {s: CalculationDeck.from_yaml(REPO_ROOT / SITE_DECK_RELS[s]) for s in SITES}
    top_hash = compute_canonical_deck_hash(site_decks_raw["top"])
    expt_ref = load_stage_b_benchmark("CO_on_Ni100")

    all_cache: Dict[str, Any] = load_cache(cache_path) if use_cache else {}
    ref_cache: Dict[str, Any] = all_cache.setdefault("refs", {})
    opt_cache: Dict[str, Any] = all_cache.setdefault("opts", {})
    rung_cache: Dict[str, Any] = all_cache.setdefault("rungs", {})
    extra_cache: Dict[str, Any] = all_cache.setdefault("extras", {})
    active_cache_path = cache_path if use_cache else None

    # 1. Identical-level references: Gas CO, Clean Ni4/Ni9, Clean Ni1/Ni8
    gas_refs = compute_gas_co_references(ref_cache, active_cache_path, all_cache)
    clean_ni4 = load_clean_ni4_ni9_references(ref_cache, active_cache_path, all_cache)
    clean_ni1 = compute_clean_ni1_ni8_references(ref_cache, active_cache_path, all_cache, warm_dir)

    # 2. Multi-site 2D upright (z_C, r_CO) geometry optimizations on CO/Ni4/Ni9 (SZ) and CO/Ni1/Ni8 (SZ, SZP_mixed, DZP_mixed)
    site_opts_ni4: Dict[str, Any] = {}
    site_decks_opt: Dict[str, CalculationDeck] = {}
    for s in SITES:
        okey = f"ni4_ni9_sz_{s}"
        if okey not in opt_cache:
            sx, sy = SITE_XY[s]
            opt_cache[okey] = _optimize_upright_2d(
                site_decks_raw[s],
                site_x=sx,
                site_y=sy,
                basis_label="SZ",
                label=f"CO/Ni4/Ni9 {s} SZ",
                max_steps=6,
                grad_tol=1.0e-3,
                warm_dir=warm_dir,
                warm_key=f"ni4_sz_{s}",
            )
            if active_cache_path is not None:
                save_cache(active_cache_path, all_cache)
        else:
            _log(f"  [cache] opt {okey}")
        site_opts_ni4[s] = opt_cache[okey]
        og = opt_cache[okey]["optimized_geometry"]
        sx, sy = SITE_XY[s]
        site_decks_opt[s] = set_upright_co_coords(site_decks_raw[s], sx, sy, og["z_c_bohr"], og["d_c_o_bohr"])

    ni1_ni8_opts: Dict[str, Any] = {}
    ni1_ni8_decks_opt: Dict[str, CalculationDeck] = {}
    for bl in ("SZ", "SZP_mixed", "DZP_mixed"):
        okey = f"ni1_ni8_{bl}_top"
        if okey not in opt_cache:
            opt_cache[okey] = _optimize_upright_2d(
                make_co_ni1_ni8_deck(3.307, 2.173),
                site_x=0.0,
                site_y=0.0,
                basis_label=bl,
                label=f"CO/Ni1/Ni8 {bl}",
                max_steps=7,
                grad_tol=1.0e-3,
                warm_dir=warm_dir,
                warm_key=f"ni1_ni8_{bl}",
            )
            if active_cache_path is not None:
                save_cache(active_cache_path, all_cache)
        else:
            _log(f"  [cache] opt {okey}")
        ni1_ni8_opts[bl] = opt_cache[okey]
        og = opt_cache[okey]["optimized_geometry"]
        ni1_ni8_decks_opt[bl] = make_co_ni1_ni8_deck(og["z_c_bohr"], og["d_c_o_bohr"])

    # 3. Build complete ordered rung specifications:
    #    (a) CO/Ni4/Ni9 SZ same-ladder across top, bridge, hollow (6 correlation rungs x 3 sites = 18 rungs)
    #    (b) CO/Ni4/Ni9 SZP_mixed same-ladder across top, bridge, hollow (3 rungs x 3 sites = 9 rungs;
    #        evaluated at canonical LEED/initial site geometries for clean basis comparison without SZ 4p bias)
    #    (c) CO/Ni1/Ni8 SZ -> SZP_mixed -> DZP_mixed basis & correlation ladder (9 rungs)
    rung_specs: List[Dict[str, Any]] = []

    ni4_sz_levels = (
        ("lvb_sz", "lvb_sz", "none", 0, "Bare MaskedVB (SZ/STO-6G, CAS(10e,11o), 605 dets)"),
        ("mc_pdft_sz", "mc_pdft_sz", "mc_pdft", 0, "Unrelaxed MC-PDFT ftPBE (SZ/STO-6G, grid=4)"),
        ("oo_mc_pdft_strict_sz", "oo_mc_pdft_strict", "oo_mc_pdft", 0, "OO-MC-PDFT ftPBE Strict (SZ/STO-6G, mask_hops=0)"),
        ("oo_mc_pdft_1hop_sz", "oo_mc_pdft_1hop", "oo_mc_pdft", 1, "OO-MC-PDFT ftPBE 1-Hop (SZ/STO-6G, mask_hops=1)"),
        ("pt2_sz", "pt2_sz", "pt2", 0, "Unrelaxed pair-domain PT2 (tier_1, SZ/STO-6G, Contract C1)"),
    )
    for s in SITES:
        for prefix, preset, corr, hops, desc in ni4_sz_levels:
            rid = f"{prefix}_{s}"
            rung_specs.append(
                {
                    "rung_id": rid,
                    "preset_label": preset,
                    "basis_label": "SZ",
                    "co_basis": "SZ",
                    "site": s,
                    "cluster_label": "CO/Ni4/Ni9",
                    "deck": site_decks_opt[s],
                    "correlation": corr,
                    "mask_hops": hops,
                    "method_summary": f"CO/Ni4/Ni9(100) {s} site — {desc}",
                    "e_clean_ha": clean_ni4["entries"][f"SZ|{corr}|{hops}"]["energy_ha"],
                    "e_gas_ha": gas_refs["SZ"]["energies"][corr]["energy_ha"],
                    "active_ni_ids": ACTIVE_NI4_IDS,
                    "warm_load_key": f"ni4_sz_{s}",
                    "warm_save_key": f"ni4_sz_{s}" if corr == "none" else None,
                    "opt_info": site_opts_ni4[s] if corr == "none" else None,
                    "gas_omega_cm": gas_refs["SZ"]["omega_co_vb_cm"] if corr == "none" else (gas_refs["SZ"]["omega_co_mc_pdft_cm"] if corr == "mc_pdft" else None),
                    "gas_zpe_kcal": gas_refs["SZ"]["zpe_vb_kcal_mol"] if corr == "none" else None,
                    "compute_mp_freq": (corr == "mc_pdft"),
                }
            )

    ni4_szp_levels = (
        ("lvb_szp_mixed", "lvb_szp_mixed", "none", 0, "Bare MaskedVB (SZP active Ni4+CO / SZ spectators, 227 AOs, adds Ni 4p)"),
        ("mc_pdft_szp_mixed", "mc_pdft_szp_mixed", "mc_pdft", 0, "Unrelaxed MC-PDFT ftPBE (SZP_mixed/STO-6G, grid=4)"),
        ("pt2_szp_mixed", "pt2_szp_mixed", "pt2", 0, "Unrelaxed pair-domain PT2 (tier_1, SZP_mixed/STO-6G, Contract C1)"),
    )
    for s in SITES:
        for prefix, preset, corr, hops, desc in ni4_szp_levels:
            rid = f"{prefix}_{s}"
            rung_specs.append(
                {
                    "rung_id": rid,
                    "preset_label": preset,
                    "basis_label": "SZP_mixed",
                    "co_basis": "SZP",
                    "site": s,
                    "cluster_label": "CO/Ni4/Ni9",
                    "deck": site_decks_raw[s],  # canonical site geometry (free of SZ no-4p outward drift)
                    "correlation": corr,
                    "mask_hops": hops,
                    "method_summary": f"CO/Ni4/Ni9(100) {s} site — {desc}",
                    "e_clean_ha": clean_ni4["entries"][f"SZP_mixed|{corr}|0"]["energy_ha"],
                    "e_gas_ha": gas_refs["SZP"]["energies"][corr]["energy_ha"],
                    "active_ni_ids": ACTIVE_NI4_IDS,
                    "warm_load_key": f"ni4_szp_{s}" if corr != "none" else None,
                    "warm_save_key": f"ni4_szp_{s}" if corr == "none" else None,
                    "opt_info": None,
                    "gas_omega_cm": None,
                    "gas_zpe_kcal": None,
                    "compute_mp_freq": False,
                }
            )

    ni1_specs = (
        ("co_ni1_ni8_lvb_sz", "lvb_sz", "SZ", "SZ", "none", "Bare MaskedVB (SZ/STO-6G, 145 AOs, CAS(4e,5o), 50 dets)"),
        ("co_ni1_ni8_lvb_szp_mixed", "lvb_szp_mixed", "SZP_mixed", "SZP", "none", "Bare MaskedVB (SZP active / SZ spectators, 158 AOs)"),
        ("co_ni1_ni8_mc_pdft_szp_mixed", "mc_pdft_szp_mixed", "SZP_mixed", "SZP", "mc_pdft", "Unrelaxed MC-PDFT ftPBE (SZP_mixed/STO-6G, grid=4)"),
        ("co_ni1_ni8_pt2_szp_mixed", "pt2_szp_mixed", "SZP_mixed", "SZP", "pt2", "Unrelaxed pair-domain PT2 (tier_1, SZP_mixed/STO-6G, Contract C1)"),
        ("co_ni1_ni8_oo_pt2_szp_mixed", "oo_pt2", "SZP_mixed", "SZP", "oo_pt2", "Strict OO-PT2 (tier_1, SZP_mixed/STO-6G, mask_hops=0, g=0.05, Contract C1)"),
        ("co_ni1_ni8_lvb_dzp_mixed", "lvb_dzp_mixed", "DZP_mixed", "DZP", "none", "Bare MaskedVB (DZP active Ni1+CO / SZ spectators, 183 AOs)"),
        ("co_ni1_ni8_mc_pdft_dzp_mixed", "mc_pdft_dzp_mixed", "DZP_mixed", "DZP", "mc_pdft", "Unrelaxed MC-PDFT ftPBE (DZP_mixed/STO-6G, grid=4)"),
        ("co_ni1_ni8_oo_mc_pdft_strict_dzp_mixed", "oo_mc_pdft_strict", "DZP_mixed", "DZP", "oo_mc_pdft", "OO-MC-PDFT ftPBE Strict (DZP_mixed/STO-6G, mask_hops=0)"),
        ("co_ni1_ni8_pt2_dzp_mixed", "pt2_dzp_mixed", "DZP_mixed", "DZP", "pt2", "Unrelaxed pair-domain PT2 (tier_1, DZP_mixed/STO-6G, Contract C1)"),
        ("co_ni1_ni8_oo_pt2_dzp_mixed", "oo_pt2", "DZP_mixed", "DZP", "oo_pt2", "Strict OO-PT2 (tier_1, DZP_mixed/STO-6G, mask_hops=0, g=0.05, Contract C1)"),
    )
    for rid, preset, bl, cob, corr, desc in ni1_specs:
        rung_specs.append(
            {
                "rung_id": rid,
                "preset_label": preset,
                "basis_label": bl,
                "co_basis": cob,
                "site": "top",
                "cluster_label": "CO/Ni1/Ni8",
                "deck": ni1_ni8_decks_opt[bl],
                "correlation": corr,
                "mask_hops": 0,
                "method_summary": f"CO/Ni1/Ni8(100) atop companion — {desc}",
                "e_clean_ha": clean_ni1[f"{bl}|{corr}"]["energy_ha"],
                "e_gas_ha": gas_refs[cob]["energies"][corr]["energy_ha"],
                "active_ni_ids": ("Ni1",),
                "warm_load_key": f"ni1_ni8_{bl}",
                "warm_save_key": f"ni1_ni8_{bl}" if corr == "none" else None,
                "opt_info": ni1_ni8_opts[bl] if corr == "none" else None,
                "gas_omega_cm": gas_refs[cob]["omega_co_vb_cm"] if corr == "none" else (gas_refs[cob]["omega_co_mc_pdft_cm"] if corr == "mc_pdft" else None),
                "gas_zpe_kcal": gas_refs[cob]["zpe_vb_kcal_mol"] if corr == "none" else None,
                "compute_mp_freq": (corr == "mc_pdft" and bl == "DZP_mixed"),
            }
        )

    if rung_ids is not None:
        wanted = set(rung_ids)
        rung_specs = [sp for sp in rung_specs if sp["rung_id"] in wanted]
        if not rung_specs:
            raise ValueError(f"No matching CO/Ni(100) rungs for rung_ids={rung_ids!r}")

    rungs: List[ShowcaseRungRecord] = []
    for sp in rung_specs:
        rungs.append(
            _run_co_rung(
                rung_cache=rung_cache,
                cache_path=active_cache_path,
                all_cache=all_cache,
                warm_dir=warm_dir,
                **sp,
            )
        )

    rungs_by_id = {r.rung_id: r for r in rungs}

    # 4. Companion analyses in provenance
    blyholder_block: Dict[str, Any] = {}
    priced_loc_ni4: Dict[str, Any] = {}
    size_series: List[Dict[str, Any]] = []
    if include_extras:
        blyholder_block = _run_blyholder_and_priced_loc_ni1_ni8(
            gas_refs, clean_ni1, extra_cache, active_cache_path, all_cache
        )
        if "lvb_sz_top" in rungs_by_id:
            priced_loc_ni4 = _run_priced_localization_co_ni4_ni9(
                site_decks_opt["top"], rungs_by_id, extra_cache, active_cache_path, all_cache, warm_dir
            )
        if {"co_ni1_ni8_lvb_sz", "lvb_sz_top", "mc_pdft_sz_top"} <= set(rungs_by_id):
            size_series = _run_co_size_series_sz(
                gas_refs, clean_ni1, rungs_by_id, extra_cache, active_cache_path, all_cache
            )

    multi_site_summary = _build_multi_site_summary(rungs_by_id, site_opts_ni4)

    top_rung = (
        rungs_by_id.get("mc_pdft_szp_mixed_top")
        or rungs_by_id.get("co_ni1_ni8_mc_pdft_dzp_mixed")
        or rungs[-1]
    )
    local_rung = rungs_by_id.get("co_ni1_ni8_lvb_sz") or rungs[0]

    compromise_cards: Dict[str, Any] = {
        "pre_baked_best": {
            "rung_id": top_rung.rung_id,
            "basis": top_rung.basis,
            "wall_time_s": top_rung.wall_time_s,
            "description": (
                f"{top_rung.method_summary}; paired with CO/Ni1/Ni8 DZP_mixed MC-PDFT & PT2 "
                "(exact_backprojected, STO-6G, approved TM-C1..TM-C7)."
            ),
        },
        "live_local_compromise": {
            "rung_id": local_rung.rung_id,
            "basis": local_rung.basis,
            "wall_time_s": local_rung.wall_time_s,
            "fast_interactive_companion": "CO/Ni1 SZP (< 15 s local) or CO/Ni1/Ni8 SZ (~54 s local)",
            "what_dropped": [
                "Multi-site Ni4 plaquette (bridge/hollow coordination)",
                "Active Ni 4p / C,O 3d polarization (SZ -> SZP_mixed / DZP_mixed)",
                "Dynamic correlation (MC-PDFT ftPBE, grid=4 / PT2)",
            ],
        },
        "live_cloud_lane": {
            "status": "gated_on_gcp_or_overnight_memmap",
            "target_task": (
                "Full DZ (410 AOs, <= 4 GB RSS) and full DZP (459 AOs) Track B memmap "
                "single-point verification on CO/Ni4/Ni9(100) top/bridge/hollow"
            ),
            "estimated_wall_time_threads1": "~2.5 hr per site at DZ (410 AOs); ~4-6 hr at DZP (459 AOs)",
        },
    }

    total_wall = round(time.perf_counter() - t_wall0, 3)
    dataset = ShowcaseDataset(
        system="CO_on_Ni100",
        title="CO Chemisorption on Ni(100) (Multi-Site Ni4/Ni9 Plaquette + CO/Ni1/Ni8 Blyholder Companion) Showcase Ladder",
        canonical_deck=CANONICAL_TOP_REL,
        deck_hash=top_hash,
        code_version=git_short_sha(),
        generator="tools/generate_co_ni100_showcase.py",
        provenance={
            "generated_utc": utc_now_iso(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "total_wall_time_s": total_wall,
            "tolerances": dict(CO_NI100_TOLERANCES),
            "rulings": "Stage A Rulings 1-8 all Option A; Compromises TM-C1 through TM-C7 approved.",
            "embedding_architecture": "exact_backprojected (sto_ng STO-6G, inherits NO/Ni(100) Ni4/Ni9 plaquette; zero heritage JSONs)",
            "canonical_site_decks": {
                s: {
                    "path": SITE_DECK_RELS[s],
                    "deck_hash": compute_canonical_deck_hash(site_decks_raw[s]),
                }
                for s in SITES
            },
            "site_coexistence_correction": {
                "summary": (
                    "Atop and 2-fold bridge CO coexist experimentally on Ni(100) (bridge populated at "
                    "low T <= 150-175 K and compressed theta > 0.50 ML; atop forms the ordered c(2x2) "
                    "structure at theta = 0.50 ML). Four-fold hollow is NOT assumed populated on clean UHV Ni(100)."
                ),
                "methodology": (
                    "Top, bridge, and hollow are evaluated on the exact same Ni4/Ni9 methodological ladder "
                    "and relative site energies Delta E are reported honestly without empirical site bias."
                ),
            },
            "thermochemical_definitions": copy.deepcopy(expt_ref["values"].get("thermochemical_definitions", {})),
            "gas_co_references": gas_refs,
            "clean_ni4_ni9_references": clean_ni4,
            "clean_ni1_ni8_references": clean_ni1,
            "multi_site_geometry_optimizations": {
                "co_ni4_ni9_sz": site_opts_ni4,
                "co_ni1_ni8_atop": ni1_ni8_opts,
            },
            "multi_site_summary": multi_site_summary,
            "blyholder_decomposition": blyholder_block,
            "priced_localization_co_ni4_ni9_sz": priced_loc_ni4,
            "size_series_sz": size_series,
            "compromise_register": _co_ni100_compromise_register(),
            "compromise_cards": compromise_cards,
            "notes": [
                "Finite embedded Ni4/Ni9 and Ni1/Ni8 clusters (open boundary conditions — not periodic PBC; models theta -> 0 singleton limit).",
                "Atop and bridge coexist at low T (atop ordered c(2x2) at theta = 0.50 ML); hollow is not assumed populated; all three sites are evaluated on the same ladder with honest Delta E.",
                "MC-PDFT / OO-MC-PDFT and pair-domain PT2 / OO-PT2 are mutually exclusive (Contract C1) and are never summed.",
                "Full DZ (410 AOs) and full DZP (459 AOs) runs on CO/Ni4/Ni9 are gated on GCP / overnight Track B memmap (Ruling 5 Option A / TM-C1).",
            ],
        },
        experimental_reference=expt_ref,
        rungs=rungs,
    )
    dataset.write_json(output_path)
    _log(f"Wrote validated CO/Ni(100) showcase dataset -> {output_path} ({len(rungs)} rungs, {total_wall:.1f}s)")
    return dataset


BULK_SC_STATE_REL = "data/showcase/states/ni_bulk_super_cycle_sz.json"
SLAB_SC_SURFACE_STATE_REL = "data/showcase/states/ni100_slab_surface_super_cycle_sz.json"


def _make_clean_slab_seeded_co_deck(
    site: str,
    z_c_bohr: float,
    r_co_bohr: float,
) -> CalculationDeck:
    """Build an R11 clean-slab-seeded frozen-spectator CO/Ni4/Ni9 deck (zero polarization bleed)."""
    base = CalculationDeck.from_yaml(REPO_ROOT / SITE_DECK_RELS[site])
    sx, sy = SITE_XY[site]
    dk = set_upright_co_coords(base, sx, sy, z_c_bohr, r_co_bohr)
    dk.title = f"CO/Ni4/Ni9(100) {site} Clean-Slab-Seeded Frozen Spectators (SZ, R11)"
    dk.control.spectator_update = "frozen"
    for a in dk.geometry:
        if a.element == "Ni" and not a.is_active:
            a.active = False
            a.clamped = True
            a.fixed_state = True
            a.equivalent_to = None
            a.embedded_state = BULK_SC_STATE_REL if a.id == "Ni5" else SLAB_SC_SURFACE_STATE_REL
    return dk


def update_co_ni100_clean_seeded(
    output_path: Path = DEFAULT_OUTPUT,
    warm_dir: Path = DEFAULT_WARM_DIR,
) -> Dict[str, Any]:
    """Preserve frozen baseline rungs 0..33 and append R11 clean-slab-seeded CO/Ni4/Ni9 SZ rungs."""
    t0 = time.perf_counter()
    if not (REPO_ROOT / BULK_SC_STATE_REL).is_file() or not (REPO_ROOT / SLAB_SC_SURFACE_STATE_REL).is_file():
        raise FileNotFoundError(
            "Missing super-cycle state files; run Bulk Ni and Ni(100) slab --update-super-cycle first."
        )

    data = json.loads(output_path.read_text(encoding="utf-8"))
    slab_data = json.loads(CLEAN_SLAB_SHOWCASE_PATH.read_text(encoding="utf-8"))
    slab_by_id = {r["rung_id"]: r for r in slab_data["rungs"]}
    for need in ("sc_l0_strict_1c_sz", "sc_mc_pdft_sz"):
        if need not in slab_by_id:
            raise KeyError(f"Clean slab showcase missing required super-cycle rung {need!r}.")

    e_slab_vb_live = float(slab_by_id["sc_l0_strict_1c_sz"]["observables"]["total_energy_ha"])
    e_slab_mp_live = float(slab_by_id["sc_mc_pdft_sz"]["observables"]["total_energy_ha"])
    gas_sz = data["provenance"]["gas_co_references"]["SZ"]
    e_gas_vb = float(gas_sz["energies"]["none"]["energy_ha"])
    e_gas_mp = float(gas_sz["energies"]["mc_pdft"]["energy_ha"])
    site_opts = data["provenance"]["multi_site_geometry_optimizations"]["co_ni4_ni9_sz"]

    frozen_rungs = [r for r in data["rungs"] if not r["rung_id"].startswith("sc_clean_seeded_")]
    for r in frozen_rungs:
        r["observables"]["spectator_treatment"] = "frozen_baseline"
    frozen_by_id = {r["rung_id"]: r for r in frozen_rungs}

    cs_cache_path = REPO_ROOT / "build" / "co_ni100_clean_seeded_cache.json"
    cs_cache = load_cache(cs_cache_path)
    frozen_env_by_site: Dict[str, Optional[float]] = cs_cache.setdefault("frozen_env_by_site", {})
    cached_rungs: Dict[str, Any] = cs_cache.setdefault("rungs", {})
    cached_pricing: Dict[str, Any] = cs_cache.setdefault("pricing", {})

    # Compute/load exact JSON-matched clean-slab reference (B_json) so E_ads cancels
    # the 0.000284e Löwdin corner-tail rounding identically to 0.000000 Ha.
    if "clean_slab_json_ref" not in cs_cache:
        slab_dk = CalculationDeck.from_yaml(REPO_ROOT / CLEAN_SLAB_DECK_REL)
        slab_dk.control.spectator_update = "frozen"
        for a in slab_dk.geometry:
            if a.element == "Ni" and not a.is_active:
                a.active = False
                a.clamped = True
                a.fixed_state = True
                a.equivalent_to = None
                a.embedded_state = BULK_SC_STATE_REL if a.id == "Ni5" else SLAB_SC_SURFACE_STATE_REL
        slab_dk = configure_tm_deck(
            slab_dk,
            basis_label="SZ",
            correlation="mc_pdft",
            mask_hops=0,
            vb_orbital_specs=build_surface_plaquette_vb_specs(slab_dk, spin_ordering="fm"),
        )
        slab_dk.control.mc_pdft_slab_mode = "s1"
        _log("  [ref] clean Ni4/Ni9 fixed_state JSON parity reference...")
        s_res = run_localized_vb(slab_dk, quiet=True)
        cs_cache["clean_slab_json_ref"] = {
            "e_vb_json_ha": round(float(s_res["total_energy"]), 8),
            "e_mp_json_ha": round(float(s_res["mc_pdft"]["energy_ha"]), 8),
            "e_env_json_ha": round(float(s_res["embedding_diagnostics"]["env_core_energy_ha"]), 8),
            "env_alpha_electrons": float(s_res["embedding_diagnostics"].get("env_alpha_electrons", 0.0)),
            "env_beta_electrons": float(s_res["embedding_diagnostics"].get("env_beta_electrons", 0.0)),
            "env_total_electrons": float(s_res["embedding_diagnostics"].get("env_total_electrons", 0.0)),
            "n_elec_integrated": round(float(s_res["mc_pdft"]["n_elec_integrated"]), 6),
        }
        save_cache(cs_cache_path, cs_cache)

    cs_ref = cs_cache["clean_slab_json_ref"]
    e_slab_vb = float(cs_ref["e_vb_json_ha"])
    e_slab_mp = float(cs_ref["e_mp_json_ha"])
    e_env_slab = float(cs_ref["e_env_json_ha"])
    clean_slab_json_parity = {
        **cs_ref,
        "e_vb_live_sc_ha": round(e_slab_vb_live, 8),
        "e_mp_live_sc_ha": round(e_slab_mp_live, 8),
        "delta_vb_ha": round(e_slab_vb - e_slab_vb_live, 8),
        "delta_mp_ha": round(e_slab_mp - e_slab_mp_live, 8),
    }

    new_rungs: List[Dict[str, Any]] = []
    pricing_rows: List[Dict[str, Any]] = []

    for site in SITES:
        opt_geom = site_opts[site]["optimized_geometry"]
        z_c = float(opt_geom["z_c_bohr"])
        r_co = float(opt_geom["d_c_o_bohr"])
        base_co_dk = _make_clean_slab_seeded_co_deck(site, z_c, r_co)
        geom_metrics = extract_co_geometry_metrics(base_co_dk)
        warm_key = f"sc_clean_seeded_ni4_sz_{site}"

        # Measure matched frozen-baseline CO/Ni4/Ni9 env_core_energy_ha (same Ni4 + CO cores!)
        if site not in frozen_env_by_site:
            f_base = CalculationDeck.from_yaml(REPO_ROOT / SITE_DECK_RELS[site])
            sx, sy = SITE_XY[site]
            f_dk = set_upright_co_coords(f_base, sx, sy, z_c, r_co)
            f_dk = configure_tm_deck(
                f_dk,
                basis_label="SZ",
                correlation="none",
                mask_hops=0,
                vb_orbital_specs=build_surface_plaquette_vb_specs(f_dk, spin_ordering="fm"),
            )
            _log(f"  [ref] frozen CO/Ni4/Ni9 {site} SZ env_core_energy_ha...")
            f_res = run_localized_vb(f_dk, quiet=True)
            frozen_env_by_site[site] = (
                round(float(f_res["embedding_diagnostics"]["env_core_energy_ha"]), 8)
                if "env_core_energy_ha" in f_res.get("embedding_diagnostics", {})
                else None
            )
            save_cache(cs_cache_path, cs_cache)
        f_env_site = frozen_env_by_site[site]

        for corr, preset_label, e_clean_ref, e_gas_ref, frozen_id, rid_prefix, desc in (
            (
                "none",
                "lvb_sz",
                e_slab_vb,
                e_gas_vb,
                f"lvb_sz_{site}",
                "sc_clean_seeded_lvb_sz",
                "Clean-slab-seeded frozen-spectator MaskedVB (SZ/STO-6G, R11)",
            ),
            (
                "mc_pdft",
                "mc_pdft_sz",
                e_slab_mp,
                e_gas_mp,
                f"mc_pdft_sz_{site}",
                "sc_clean_seeded_mc_pdft_sz",
                "Clean-slab-seeded frozen-spectator MC-PDFT ftPBE (SZ/STO-6G, grid=4, R11)",
            ),
        ):
            rid = f"{rid_prefix}_{site}"
            if rid in cached_rungs and rid in cached_pricing:
                _log(f"  [cache] {rid}")
                new_rungs.append(cached_rungs[rid])
                pricing_rows.append(cached_pricing[rid])
                continue
            vb_specs = build_surface_plaquette_vb_specs(base_co_dk, spin_ordering="fm")
            dk = configure_tm_deck(base_co_dk, basis_label="SZ", correlation=corr, mask_hops=0, vb_orbital_specs=vb_specs)
            dk.control.spectator_update = "frozen"
            dhash = compute_canonical_deck_hash(dk)
            warm_orbs = load_warm_orbitals(warm_dir, warm_key) if corr != "none" else None

            _log(f"  [clean-seeded] {rid} (site={site}, z_C={z_c:.4f}, r_CO={r_co:.4f}, corr={corr})...")
            t_r = time.perf_counter()
            res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_orbs)
            wt = round(time.perf_counter() - t_r, 3)

            if corr == "none":
                save_warm_orbitals(warm_dir, warm_key, res)

            sc_block = extract_super_cycle_block(res)
            sc_block["clean_slab_seed_source"] = (
                "data/showcase/ni100_slab_showcase.json#sc_l0_strict_1c_sz"
                if corr == "none"
                else "data/showcase/ni100_slab_showcase.json#sc_mc_pdft_sz"
            )
            sc_block["surface_state_file"] = SLAB_SC_SURFACE_STATE_REL
            sc_block["subsurface_state_file"] = BULK_SC_STATE_REL

            e_tot, conv, drift = extract_energy_and_conv(res, corr)
            e_vb = float(res["total_energy"])
            e_ads_ha = e_tot - e_clean_ref - e_gas_ref
            e_ads_kcal = e_ads_ha * HARTREE_TO_KCAL
            e_ads_ev = e_ads_ha * HARTREE_TO_EV

            eda = extract_eda_compact(res, dk, system_name=f"CO/Ni4/Ni9 ({rid})")
            interp = extract_interpretability(res, dk, drift=drift, spin_ordering="fm")
            mayer = extract_co_mayer_summary(res, ACTIVE_NI4_IDS)
            env_core = (
                round(float(res["embedding_diagnostics"]["env_core_energy_ha"]), 8)
                if "env_core_energy_ha" in res.get("embedding_diagnostics", {})
                else None
            )
            de_env_vs_frozen_co = (
                round(float(env_core) - float(f_env_site), 8)
                if (env_core is not None and f_env_site is not None)
                else None
            )
            fc_vir = (
                round(float(res["full_cluster_virial_ratio"]), 6)
                if res.get("full_cluster_virial_ratio") is not None
                else None
            )

            observables: Dict[str, Any] = {
                "site": site,
                "cluster": "CO/Ni4/Ni9",
                "total_energy_ha": round(e_tot, 8),
                "vb_reference_energy_ha": round(e_vb, 8),
                "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
                "clean_slab_energy_ha": round(e_clean_ref, 8),
                "gas_co_energy_ha": round(e_gas_ref, 8),
                "e_ads_ha": round(e_ads_ha, 8),
                "e_ads_kcal_mol": round(e_ads_kcal, 3),
                "e_ads_ev": round(e_ads_ev, 5),
                "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
                "full_cluster_virial_ratio": fc_vir,
                "env_core_energy_ha": env_core,
                "e_env_frozen_co_ha": f_env_site,
                "delta_e_env_vs_frozen_co_ha": de_env_vs_frozen_co,
                "spectator_states_matched_to_clean_slab": True,
                "spectator_treatment": "clean_slab_seeded_frozen",
                "frozen_baseline_rung_id": frozen_id,
                "geometry": geom_metrics,
                "mayer_bond_orders": mayer,
                "correlation_family": "mc_pdft" if corr == "mc_pdft" else "none",
                "super_cycle": sc_block,
                "eda": eda,
            }
            notes = [
                "R11 clean-slab-seeded frozen-spectator workflow: lateral Ni6..Ni13 seeded from converged clean Ni(100) super-cycle surface state, subsurface Ni5 from Bulk Ni SZ super-cycle state, all held fixed_state=True with control.spectator_update='frozen' (zero adsorbate polarization bleed; spectator states identical to clean slab).",
                "Evaluated at identical SZ-optimized (z_C, r_CO) geometry as frozen baseline rung to isolate pure spectator-state shift DeltaE_super; delta_e_env_vs_frozen_co_ha compares matched Ni4+CO active-core configurations.",
            ]
            rec = ShowcaseRungRecord(
                rung_id=rid,
                preset=preset_label,
                basis="SZ",
                deck_hash=dhash,
                convergence=conv,
                observables=observables,
                interpretability=interp,
                wall_time_s=wt,
                is_reference=False,
                method_summary=f"CO/Ni4/Ni9(100) {site} site — {desc}",
                notes=notes,
            )
            rec_dict = rec.to_dict()
            new_rungs.append(rec_dict)

            f_rung = frozen_by_id[frozen_id]
            e_ads_frozen_kcal = float(f_rung["observables"]["e_ads_kcal_mol"])
            e_ads_frozen_ev = float(f_rung["observables"]["e_ads_ev"])
            prow = {
                "site": site,
                "correlation": corr,
                "clean_seeded_rung_id": rid,
                "frozen_baseline_rung_id": frozen_id,
                "e_ads_frozen_kcal_mol": round(e_ads_frozen_kcal, 3),
                "e_ads_clean_seeded_kcal_mol": round(e_ads_kcal, 3),
                "delta_e_ads_super_kcal_mol": round(e_ads_kcal - e_ads_frozen_kcal, 3),
                "delta_e_ads_super_ev": round(e_ads_ev - e_ads_frozen_ev, 5),
                "e_env_clean_slab_ha": e_env_slab,
                "e_env_clean_seeded_co_ha": env_core,
                "e_env_frozen_co_ha": f_env_site,
                "delta_e_env_vs_frozen_co_ha": de_env_vs_frozen_co,
                "spectator_states_matched_to_clean_slab": True,
                "full_cluster_virial_ratio": fc_vir,
                "bo_c_o": mayer["bo_c_o"],
                "sum_bo_ni_c": mayer["sum_bo_ni_c"],
                "converged": conv.converged,
                "stop_reason": conv.stop_reason,
                "wall_time_s": wt,
            }
            pricing_rows.append(prow)
            cached_rungs[rid] = rec_dict
            cached_pricing[rid] = prow
            save_cache(cs_cache_path, cs_cache)
            _log(
                f"  [done] {rid}: E_ads={e_ads_kcal:+.3f} kcal/mol "
                f"(frozen={e_ads_frozen_kcal:+.3f}, dE_super={e_ads_kcal - e_ads_frozen_kcal:+.3f} kcal/mol), "
                f"dE_env_vs_frozen_co={de_env_vs_frozen_co}, {wt:.1f}s"
            )

    # Honest site ordering summaries (zero claims beyond computed data)
    ordering: Dict[str, Any] = {}
    for corr in ("none", "mc_pdft"):
        rows_c = [r for r in pricing_rows if r["correlation"] == corr]
        frozen_ord = [r["site"] for r in sorted(rows_c, key=lambda x: x["e_ads_frozen_kcal_mol"])]
        seeded_ord = [r["site"] for r in sorted(rows_c, key=lambda x: x["e_ads_clean_seeded_kcal_mol"])]
        ordering[corr] = {
            "frozen_baseline_order": frozen_ord,
            "clean_seeded_order": seeded_ord,
        }

    data["rungs"] = frozen_rungs + new_rungs
    prov = data["provenance"]
    prov["super_cycle_pricing"] = {
        "workflow": "R11 clean-slab-seeded frozen-spectator (control.spectator_update='frozen', zero equivalent_to)",
        "clean_slab_surface_state": SLAB_SC_SURFACE_STATE_REL,
        "bulk_subsurface_state": BULK_SC_STATE_REL,
        "clean_slab_reference_rungs": {
            "none": "data/showcase/ni100_slab_showcase.json#sc_l0_strict_1c_sz",
            "mc_pdft": "data/showcase/ni100_slab_showcase.json#sc_mc_pdft_sz",
        },
        "clean_slab_json_parity": clean_slab_json_parity,
        "site_ordering_sz": ordering,
        "comparisons": pricing_rows,
    }
    prov["compromise_register"] = _co_ni100_compromise_register()
    prov["where_ran"] = build_where_ran_block(round(time.perf_counter() - t0, 3))
    data["code_version"] = git_short_sha()
    assert_valid_showcase_dataset(data)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _log(f"Updated {output_path} with {len(new_rungs)} clean-seeded rungs ({len(data['rungs'])} total).")
    return data


def refresh_gas_co_mc_pdft(output_path: Path = DEFAULT_OUTPUT) -> Dict[str, Any]:
    """Recompute core-only exact_backprojected gas CO MC-PDFT/OO-MC-PDFT refs and CO_Ni1 SZ entry.

    Only zero-spectator decks (``gas_co_references`` across SZ/SZP/DZP and ``size_series_sz[0]``
    for ``CO_Ni1``) were affected by the non-spectator ``core_embedding='exact_backprojected'``
    core-density drop bug in ``phatpsy/vb_driver.py``. All embedded slab and adsorbate-slab
    energies (``CO/Ni4/Ni9``, ``CO/Ni1/Ni8``, clean ``Ni4/Ni9``, clean ``Ni1/Ni8``) had spectators
    and remain unchanged.
    """
    from tools._tm_showcase_common import compute_isolated_ni_reference

    data = json.loads(output_path.read_text(encoding="utf-8"))
    prov = data["provenance"]
    gas_refs = prov["gas_co_references"]
    basis_map = {"SZ": "SZ", "SZP_mixed": "SZP", "DZP_mixed": "DZP"}

    _log("Refreshing gas CO MC-PDFT / OO-MC-PDFT references (core_embedding=exact_backprojected)...")
    mu_co = (ATOMIC_MASSES_AMU["C"] * ATOMIC_MASSES_AMU["O"]) / (
        ATOMIC_MASSES_AMU["C"] + ATOMIC_MASSES_AMU["O"]
    )
    h_r = 0.02

    for basis in ("SZ", "SZP", "DZP"):
        entry = gas_refs[basis]
        r_eq = float(entry["r_e_bohr"])
        for corr in ("mc_pdft", "oo_mc_pdft"):
            old_e = float(entry["energies"][corr]["energy_ha"])
            dk_c = configure_tm_deck(
                make_gas_co_deck(r_eq),
                basis_label=basis,
                correlation=corr,
                convergence=1.0e-6,
                max_cycles=1000,
            )
            tc = time.perf_counter()
            res_c = run_localized_vb(dk_c, quiet=True)
            wt_c = round(time.perf_counter() - tc, 3)
            e_c, conv_c, _ = extract_energy_and_conv(res_c, corr)
            ne_int = float(res_c["mc_pdft"]["n_elec_integrated"])
            if abs(ne_int - 14.0) >= 1.0e-3:
                raise RuntimeError(
                    f"Gas CO {basis} {corr} integrated {ne_int:.6f} electrons (expected 14.0)."
                )
            entry["energies"][corr] = {
                "energy_ha": round(e_c, 8),
                "convergence": conv_c.to_dict(),
                "wall_time_s": wt_c,
            }
            _log(
                f"  Gas CO {basis:3s} {corr:10s}: {old_e:.8f} -> {e_c:.8f} Ha "
                f"(d={(e_c - old_e) * HARTREE_TO_EV:+.4f} eV, n_elec={ne_int:.6f}, "
                f"conv={conv_c.converged}, stop={conv_c.stop_reason})"
            )

        # 3-point finite-difference harmonic frequency for MC-PDFT around unchanged VB r_eq
        old_w = float(entry["omega_co_mc_pdft_cm"])
        res_0_mp = run_localized_vb(
            configure_tm_deck(
                make_gas_co_deck(r_eq),
                basis_label=basis,
                correlation="mc_pdft",
                convergence=1.0e-6,
                max_cycles=1000,
            ),
            quiet=True,
        )
        w_co_mp = _extract_warm_orbitals(res_0_mp)
        e_0 = extract_energy_and_conv(res_0_mp, "mc_pdft")[0]
        e_m = extract_energy_and_conv(
            run_localized_vb(
                configure_tm_deck(
                    make_gas_co_deck(r_eq - h_r),
                    basis_label=basis,
                    correlation="mc_pdft",
                    convergence=1.0e-6,
                    max_cycles=1000,
                ),
                quiet=True,
                warm_orbitals=w_co_mp,
            ),
            "mc_pdft",
        )[0]
        e_p = extract_energy_and_conv(
            run_localized_vb(
                configure_tm_deck(
                    make_gas_co_deck(r_eq + h_r),
                    basis_label=basis,
                    correlation="mc_pdft",
                    convergence=1.0e-6,
                    max_cycles=1000,
                ),
                quiet=True,
                warm_orbitals=w_co_mp,
            ),
            "mc_pdft",
        )[0]
        d2e = (e_p - 2.0 * e_0 + e_m) / (h_r * h_r)
        omega_mp = float(FREQ_CONV_FACTOR * math.sqrt(max(d2e, 0.0) / mu_co))
        entry["omega_co_mc_pdft_cm"] = round(omega_mp, 2)
        _log(f"  Gas CO {basis:3s} omega_co_mc_pdft_cm: {old_w:.2f} -> {omega_mp:.2f} cm^-1")

    # Algebraically update every MC-PDFT / OO-MC-PDFT rung in data["rungs"]
    rungs_by_id: Dict[str, Dict[str, Any]] = {}
    for rung in data["rungs"]:
        rid = rung["rung_id"]
        rungs_by_id[rid] = rung
        obs = rung.get("observables", {})
        cfam = obs.get("correlation_family")
        if cfam not in ("mc_pdft", "oo_mc_pdft"):
            continue
        gas_basis = basis_map[rung["basis"]]
        corr = "oo_mc_pdft" if "oo_mc_pdft" in rid else "mc_pdft"
        e_gas = float(gas_refs[gas_basis]["energies"][corr]["energy_ha"])
        old_kcal = obs.get("e_ads_kcal_mol")
        obs["gas_co_energy_ha"] = round(e_gas, 8)
        e_ads_ha = float(obs["total_energy_ha"]) - float(obs["clean_slab_energy_ha"]) - e_gas
        obs["e_ads_ha"] = round(e_ads_ha, 8)
        obs["e_ads_ev"] = round(e_ads_ha * HARTREE_TO_EV, 4)
        obs["e_ads_kcal_mol"] = round(e_ads_ha * HARTREE_TO_KCAL, 3)
        if "omega_co_gas_cm" in obs and corr == "mc_pdft":
            obs["omega_co_gas_cm"] = gas_refs[gas_basis]["omega_co_mc_pdft_cm"]
            obs["delta_omega_co_cm"] = round(
                float(obs["omega_co_cm"]) - float(obs["omega_co_gas_cm"]), 2
            )
        _log(
            f"  Rung {rid:40s}: E_ads {old_kcal} -> {obs['e_ads_kcal_mol']:+.3f} kcal/mol "
            f"({obs['e_ads_ev']:+.4f} eV)"
        )

    # Recompute CO_Ni1 (n_spectator_atoms == 0) SZ MC-PDFT entry in size_series_sz
    iso_cache: Dict[str, Any] = {}
    ni1_iso_mp = compute_isolated_ni_reference("SZ", "mc_pdft", iso_cache)
    dk_co_ni1 = configure_tm_deck(
        make_co_ni1_deck(3.307, 2.173),
        basis_label="SZ",
        correlation="mc_pdft",
        convergence=1.0e-6,
        max_cycles=500,
    )
    t_ni1 = time.perf_counter()
    res_ni1 = run_localized_vb(dk_co_ni1, quiet=True)
    wt_ni1 = round(time.perf_counter() - t_ni1, 3)
    e_ni1_mp, conv_ni1, _ = extract_energy_and_conv(res_ni1, "mc_pdft")
    ne_ni1 = float(res_ni1["mc_pdft"]["n_elec_integrated"])
    if abs(ne_ni1 - 42.0) >= 1.0e-3:
        raise RuntimeError(f"CO/Ni1 SZ integrated {ne_ni1:.6f} electrons (expected 42.0).")
    e_co_mp_sz = float(gas_refs["SZ"]["energies"]["mc_pdft"]["energy_ha"])
    for item in prov.get("size_series_sz", []):
        if item.get("cluster") == "CO_Ni1":
            old_val = item.get("e_ads_mc_pdft_kcal_mol")
            item["e_ads_mc_pdft_kcal_mol"] = round(
                (e_ni1_mp - float(ni1_iso_mp["energy_ha"]) - e_co_mp_sz) * HARTREE_TO_KCAL, 3
            )
            item["converged"] = bool(conv_ni1.converged)
            item["wall_time_s"] = wt_ni1
            _log(
                f"  size_series_sz CO_Ni1 MC-PDFT: {old_val} -> {item['e_ads_mc_pdft_kcal_mol']:+.3f} "
                f"kcal/mol (n_elec={ne_ni1:.6f}, ni1_iso={ni1_iso_mp['energy_ha']:.8f})"
            )
        elif item.get("cluster") == "CO_Ni4_Ni9_top":
            item["e_ads_mc_pdft_kcal_mol"] = rungs_by_id["mc_pdft_sz_top"]["observables"]["e_ads_kcal_mol"]

    # Update multi_site_summary["levels"] for MC-PDFT / OO-MC-PDFT levels
    for lvl in prov.get("multi_site_summary", {}).get("levels", []):
        lname = str(lvl.get("level", ""))
        if "mc_pdft" not in lname:
            continue
        e_map: Dict[str, float] = {}
        dw_map: Dict[str, float] = {}
        for site in SITES:
            rid = f"{lname}_{site}"
            if rid in rungs_by_id:
                obs_s = rungs_by_id[rid]["observables"]
                e_map[site] = float(obs_s["e_ads_kcal_mol"])
                if "delta_omega_co_cm" in obs_s and obs_s["delta_omega_co_cm"] is not None:
                    dw_map[site] = float(obs_s["delta_omega_co_cm"])
        if e_map:
            lvl["e_ads_kcal_mol"] = e_map
            if "top" in e_map:
                e_top = e_map["top"]
                lvl["delta_e_vs_top_kcal_mol"] = {
                    s: round(v - e_top, 3) for s, v in e_map.items()
                }
                lvl["delta_e_vs_top_ev"] = {
                    s: round((v - e_top) / (HARTREE_TO_KCAL / HARTREE_TO_EV), 4)
                    for s, v in e_map.items()
                }
            lvl["lowest_energy_site"] = min(e_map, key=lambda s: e_map[s])
        if dw_map:
            lvl["delta_omega_co_cm"] = dw_map

    # Update super_cycle_pricing["comparisons"] for MC-PDFT rows
    for row in prov.get("super_cycle_pricing", {}).get("comparisons", []):
        if row.get("correlation") != "mc_pdft":
            continue
        rid_f = row["frozen_baseline_rung_id"]
        rid_c = row["clean_seeded_rung_id"]
        ef = float(rungs_by_id[rid_f]["observables"]["e_ads_kcal_mol"])
        ec = float(rungs_by_id[rid_c]["observables"]["e_ads_kcal_mol"])
        row["e_ads_frozen_kcal_mol"] = ef
        row["e_ads_clean_seeded_kcal_mol"] = ec
        diff_kcal = ec - ef
        row["delta_e_ads_super_kcal_mol"] = round(diff_kcal, 3)
        row["delta_e_ads_super_ev"] = round(diff_kcal / (HARTREE_TO_KCAL / HARTREE_TO_EV), 5)

    # Record refresh provenance note
    refresh_note = (
        "Refreshed zero-spectator gas_co_references (SZ/SZP/DZP MC-PDFT & OO-MC-PDFT, "
        "omega_co_mc_pdft_cm) and size_series_sz CO_Ni1 MC-PDFT via --refresh-gas-co-mc-pdft "
        "after fixing core-only exact_backprojected MC-PDFT core-density drop in phatpsy/vb_driver.py "
        "(embedded slab and adsorbate-slab energies were unaffected)."
    )
    notes = prov.setdefault("notes", [])
    if refresh_note not in notes:
        notes.append(refresh_note)

    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _log(f"Updated {output_path}")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TM Stage D CO/Ni(100) showcase dataset (schema 1.0).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path.")
    parser.add_argument("--rungs", nargs="+", default=None, help="Optional subset of rung_ids to run.")
    parser.add_argument("--no-extras", action="store_true", help="Skip companion provenance analyses.")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Incremental cache JSON path.")
    parser.add_argument("--warm-dir", type=Path, default=DEFAULT_WARM_DIR, help="Warm-orbital cache directory.")
    parser.add_argument(
        "--update-clean-seeded",
        action="store_true",
        help="Preserve existing frozen baseline rungs 0..33 and append R11 clean-slab-seeded SZ rungs.",
    )
    parser.add_argument(
        "--refresh-gas-co-mc-pdft",
        action="store_true",
        help="Recompute zero-spectator gas CO MC-PDFT/OO-MC-PDFT references and CO_Ni1 SZ entry and update derived E_ads.",
    )
    args = parser.parse_args(argv)

    if args.update_clean_seeded:
        update_co_ni100_clean_seeded(output_path=args.output, warm_dir=args.warm_dir)
        return 0

    if args.refresh_gas_co_mc_pdft:
        refresh_gas_co_mc_pdft(output_path=args.output)
        return 0

    generate_co_ni100_showcase(
        output_path=args.output,
        rung_ids=args.rungs,
        include_extras=not args.no_extras,
        use_cache=not args.no_cache,
        cache_path=args.cache,
        warm_dir=args.warm_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
