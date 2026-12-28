#!/usr/bin/env python3
"""Generate the TM Stage C Clean Ni(100) Slab unified showcase dataset (``data/showcase/ni100_slab_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` (schema ``1.0``)
implementing all Option A rulings and approved compromises ``TM-C1``–``TM-C7``:
1. **Canonical deck & embedding:** ``examples/Ni100_slab_localized_vb.yaml`` (``Ni4`` active /
   ``Ni9`` frozen spectators, FCC(100) plaquette inheriting NO/Ni(100) flagship geometry,
   ``exact_backprojected`` ``STO-6G``, zero heritage ``phatpsy_scf`` JSONs).
2. **Basis ladder (FM, local):** ``SZ`` -> ``SZP`` -> ``DZP_mixed`` (``DZP`` active ``Ni4`` /
   ``SZ`` spectators ``Ni9``, 267 AOs); full ``DZ`` (390 AOs ``memmap``) gated on GCP/overnight.
3. **Priced localization (``SZ``):** ``strict_1c`` -> ``bond_local`` -> ``1-hop (oo_mc_pdft_1hop)``
   -> ``delocalized (oo_cas)``, reporting signed localization price and 1-hop tail weights.
4. **Dynamic correlation (Contract C1 — never summed):** ``MC-PDFT`` (``ftPBE``, grid 4),
   ``OO-MC-PDFT`` (``mask_hops=0`` & ``mask_hops=1``, R5 guard-labeled), and mutually exclusive
   ``PT2`` / ``OO-PT2`` (``tier_1``, ``g=0.05``) cross-checks, each with PR #84 EDA
   (active ``Ni4`` vs spectator ``Ni9`` ``E_ot`` partition, sum rule ``<= 1e-8 Ha``).
5. **Companion analyses in ``provenance``:**
   - FM vs. AFM spin ordering on ``Ni4/Ni9`` (``SZ``, ``CAS(8,8)``, 4,900 dets) and ``Ni2`` (``SZP``).
   - Empirical size series (``SZ``): ``Ni1`` -> ``Ni2`` -> ``Ni5`` -> ``Ni4/Ni9``.
   - 1D top-layer ``z``-relaxation scan (``Delta d_12 / d_0``) on ``Ni4/Ni9`` (``SZ``, bare VB + MC-PDFT)
     against Stage B experimental LEED/MEIS ``-1.0 +/- 1.0 %``.
   - Vertical cluster ionization potential ``IP(Ni4/Ni9)`` explicitly distinguished from periodic
     UHV work function ``Phi_(100) = 5.22 +/- 0.04 eV`` (Ruling 3 Option A / ``TM-C2``).

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python tools/generate_ni100_slab_showcase.py
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools._tm_showcase_common import (  # noqa: E402  (pins BLAS threads on import)
    FCC_NI_D12_BOHR,
    FCC_NI_R_NN_BOHR,
    HARTREE_TO_EV,
    HARTREE_TO_MHA,
    TM_SHOWCASE_TOLERANCES,
    active_and_spectator_basis,
    approved_tm_compromise_register,
    build_where_ran_block,
    compute_cas_determinants,
    compute_isolated_ni_reference,
    configure_tm_deck,
    extract_active_atom_env_from_result,
    extract_eda_compact,
    extract_energy_and_conv,
    extract_interpretability,
    extract_super_cycle_block,
    fit_parabola_minimum,
    git_short_sha,
    load_cache,
    load_stage_b_benchmark,
    make_ni2_deck,
    make_ni5_1978_deck,
    save_cache,
    save_embedded_atom_state_json,
    utc_now_iso,
)
from phatpsy.presets import compute_canonical_deck_hash  # noqa: E402
from phatpsy.schema import CalculationDeck  # noqa: E402
from phatpsy.showcase_dataset import (  # noqa: E402
    ConvergenceRecord,
    ShowcaseDataset,
    ShowcaseRungRecord,
    assert_valid_showcase_dataset,
)
from phatpsy.vb_driver import (  # noqa: E402
    build_surface_plaquette_vb_specs,
    recommended_plaquette_net_spin,
    run_localized_vb,
)

CANONICAL_DECK_REL = "examples/Ni100_slab_localized_vb.yaml"
SUPER_CYCLE_DECK_REL = "examples/Ni100_slab_super_cycle_localized_vb.yaml"
BULK_SC_STATE_REL = "data/showcase/states/ni_bulk_super_cycle_sz.json"
SLAB_SC_SURFACE_STATE_REL = "data/showcase/states/ni100_slab_surface_super_cycle_sz.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "ni100_slab_showcase.json"
DEFAULT_CACHE = REPO_ROOT / "build" / "ni100_slab_showcase_cache.json"

# Super-cycle rungs appended after frozen baseline rungs 0..11 (R12 Option A):
# (rung_id, frozen_match_id, preset_label, basis_label, correlation, method_summary)
NI100_SUPER_CYCLE_SPECS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "sc_l0_strict_1c_sz",
        "l0_strict_1c_sz",
        "l0_strict_1c",
        "SZ",
        "none",
        "Super-cycle Ni4/Ni9(100) FM MaskedVB (SZ/STO-6G, lateral Ni6..Ni13 equivalent_to Ni1..Ni4, bulk-seeded Ni5)",
    ),
    (
        "sc_mc_pdft_sz",
        "mc_pdft_sz",
        "mc_pdft_sz",
        "SZ",
        "mc_pdft",
        "Super-cycle Ni4/Ni9(100) FM MaskedVB + unrelaxed MC-PDFT ftPBE (SZ/STO-6G, grid=4, C1/R6)",
    ),
)

ACTIVE_NI4_IDS: Tuple[str, ...] = ("Ni1", "Ni2", "Ni3", "Ni4")
# 4 nearest-neighbor surface bonds around the Ni4 square plaquette
NI4_BOND_NEIGHBORS: Dict[str, List[str]] = {
    "Ni1": ["Ni1", "Ni2", "Ni4"],
    "Ni2": ["Ni2", "Ni1", "Ni3"],
    "Ni3": ["Ni3", "Ni2", "Ni4"],
    "Ni4": ["Ni4", "Ni1", "Ni3"],
}


def _ni4_bond_local_specs(base_deck: CalculationDeck) -> List[Dict[str, Any]]:
    """Expand active frontier orbitals of each Ni1..Ni4 to its surface nearest-neighbor bonds."""
    specs = build_surface_plaquette_vb_specs(base_deck, spin_ordering="fm")
    out: List[Dict[str, Any]] = []
    for s in specs:
        atom_id = s["atoms"][0]
        if s["role"] == "active" and atom_id in NI4_BOND_NEIGHBORS:
            out.append({"role": "active", "atoms": list(NI4_BOND_NEIGHBORS[atom_id])})
        else:
            out.append(copy.deepcopy(s))
    return out


def _ni4_delocalized_specs(base_deck: CalculationDeck) -> List[Dict[str, Any]]:
    """Unconstrained delocalized CAS across all 4 active surface Ni atoms (OO-CAS reference)."""
    specs = build_surface_plaquette_vb_specs(base_deck, spin_ordering="fm")
    return [{"role": s["role"], "atoms": list(ACTIVE_NI4_IDS)} for s in specs]


# Ordered Ni(100) Ni4/Ni9 ladder specification (grouped by basis for ERI cache reuse):
# (rung_id, preset_label, basis_label, domain_variant, correlation, mask_hops, method_summary)
NI100_LADDER_SPECS: Tuple[Tuple[str, str, str, str, str, int, str], ...] = (
    (
        "l0_strict_1c_sz",
        "l0_strict_1c",
        "SZ",
        "strict_1c",
        "none",
        0,
        "Embedded Ni4/Ni9(100) FM MaskedVB (SZ/STO-6G, strict 1-center, 1 det)",
    ),
    (
        "lvb_bond_local_sz",
        "lvb_sz",
        "SZ",
        "bond_local",
        "none",
        0,
        "Embedded Ni4/Ni9(100) FM MaskedVB (SZ/STO-6G, surface bond-local active domains)",
    ),
    (
        "oo_cas_sz",
        "oo_cas_sz",
        "SZ",
        "delocalized",
        "none",
        0,
        "Embedded Ni4/Ni9(100) FM Delocalized OO-CAS (SZ/STO-6G, localization reference)",
    ),
    (
        "mc_pdft_sz",
        "mc_pdft_sz",
        "SZ",
        "strict_1c",
        "mc_pdft",
        0,
        "Unrelaxed MC-PDFT ftPBE (SZ/STO-6G, grid=4) atop embedded Ni4/Ni9(100)",
    ),
    (
        "oo_mc_pdft_strict_sz",
        "oo_mc_pdft_strict",
        "SZ",
        "strict_1c",
        "oo_mc_pdft",
        0,
        "OO-MC-PDFT ftPBE Strict (SZ/STO-6G, grid=4, mask_hops=0) on Ni4/Ni9(100)",
    ),
    (
        "oo_mc_pdft_1hop_sz",
        "oo_mc_pdft_1hop",
        "SZ",
        "strict_1c",
        "oo_mc_pdft",
        1,
        "OO-MC-PDFT ftPBE 1-Hop (SZ/STO-6G, grid=4, mask_hops=1) on Ni4/Ni9(100)",
    ),
    (
        "pt2_sz",
        "pt2_sz",
        "SZ",
        "strict_1c",
        "pt2",
        0,
        "Unrelaxed pair-domain PT2 (tier_1, SZ/STO-6G) cross-check (Contract C1)",
    ),
    (
        "oo_pt2_sz",
        "oo_pt2",
        "SZ",
        "strict_1c",
        "oo_pt2",
        0,
        "OO-PT2 (tier_1, SZ/STO-6G, mask_hops=0, g=0.05) cross-check (Contract C1)",
    ),
    (
        "lvb_szp_mixed",
        "lvb_szp_mixed",
        "SZP_mixed",
        "strict_1c",
        "none",
        0,
        "Embedded Ni4/Ni9(100) FM MaskedVB (SZP active Ni4 / SZ spectators, 207 AOs, adds Ni 4p)",
    ),
    (
        "mc_pdft_szp_mixed",
        "mc_pdft_szp_mixed",
        "SZP_mixed",
        "strict_1c",
        "mc_pdft",
        0,
        "Unrelaxed MC-PDFT ftPBE (SZP_mixed/STO-6G, grid=4) atop Ni4/Ni9(100)",
    ),
    (
        "pt2_szp_mixed",
        "pt2_szp_mixed",
        "SZP_mixed",
        "strict_1c",
        "pt2",
        0,
        "Unrelaxed pair-domain PT2 (tier_1, SZP_mixed/STO-6G) cross-check (Contract C1)",
    ),
    (
        "lvb_dzp_mixed",
        "lvb_dzp_mixed",
        "DZP_mixed",
        "strict_1c",
        "none",
        0,
        "Embedded Ni4/Ni9(100) FM MaskedVB (DZP active Ni4 / SZ spectators, 267 AOs)",
    ),
)


def _log(msg: str) -> None:
    print(f"[ni100_slab] {msg}", flush=True)


def _run_slab_rung(
    base_deck: CalculationDeck,
    spec: Tuple[str, str, str, str, str, int, str],
    iso_cache: Dict[str, Dict[str, Any]],
    rung_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> ShowcaseRungRecord:
    rung_id, preset_label, basis_label, dom_var, corr, mask_hops, summary = spec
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

    if dom_var == "bond_local":
        vb_specs = _ni4_bond_local_specs(base_deck)
    elif dom_var == "delocalized":
        vb_specs = _ni4_delocalized_specs(base_deck)
    else:
        vb_specs = build_surface_plaquette_vb_specs(base_deck, spin_ordering="fm")

    dk = configure_tm_deck(
        base_deck,
        basis_label=basis_label,
        correlation=corr,
        mask_hops=mask_hops,
        vb_orbital_specs=vb_specs,
    )
    dhash = compute_canonical_deck_hash(dk)
    act_b, spec_b = active_and_spectator_basis(basis_label)
    iso_act = compute_isolated_ni_reference(act_b, corr, iso_cache)
    iso_spec = compute_isolated_ni_reference(spec_b, corr if corr in ("mc_pdft", "oo_mc_pdft") else "none", iso_cache)

    _log(f"  [run] {rung_id} ({basis_label}, dom={dom_var}, corr={corr}, hops={mask_hops})...")
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True)
    wt = round(time.perf_counter() - t0, 3)

    e_tot, conv, drift = extract_energy_and_conv(res, corr)
    e_vb = float(res["total_energy"])
    eda = extract_eda_compact(res, dk, system_name=f"Ni4/Ni9(100) ({rung_id})")
    interp = extract_interpretability(res, dk, drift=drift, spin_ordering="fm")

    e_sep = 4.0 * float(iso_act["energy_ha"]) + 9.0 * float(iso_spec["energy_ha"])
    e_bind_ha = e_sep - e_tot
    e_bind_per_atom_ev = (e_bind_ha / 13.0) * HARTREE_TO_EV

    observables: Dict[str, Any] = {
        "total_energy_ha": round(e_tot, 8),
        "vb_reference_energy_ha": round(e_vb, 8),
        "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
        "isolated_active_ni_energy_ha": round(float(iso_act["energy_ha"]), 8),
        "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
        "domain_variant": dom_var,
        "correlation_family": (
            "mc_pdft" if corr in ("mc_pdft", "oo_mc_pdft") else ("pt2" if corr in ("pt2", "oo_pt2") else "none")
        ),
        "frozen_spectator_offset_note": (
            "Embedded Ni4/Ni9 total energies include a constant frozen-spectator atomic offset "
            "(~+2.57 Ha/spectator in exact_backprojected); relative energies (spin gaps, localization "
            "prices, z-relaxation scan, vertical IP) cancel this constant exactly."
        ),
        "eda": eda,
    }

    notes = [
        "Finite embedded Ni4/Ni9(100) plaquette (open BC, exact_backprojected, STO-6G; inherits NO/Ni(100) flagship geometry).",
        "MC-PDFT and pair-domain PT2 are mutually exclusive channels (Contract C1) and are never summed.",
    ]
    if basis_label == "DZP_mixed":
        notes.append("TM-C1 mixed basis: DZP on active Ni4, SZ on 9 frozen spectator Ni (267 AOs).")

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
        method_summary=summary,
        notes=notes,
    )
    _log(
        f"  [done] {rung_id}: E={e_tot:.6f} Ha, E_bind/atom={e_bind_per_atom_ev:+.3f} eV, "
        f"conv={conv.converged} ({conv.stop_reason}), {wt:.1f}s"
    )
    rung_cache[ckey] = rec.to_dict()
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return rec


def _run_slab_spin_ordering(
    base_deck: CalculationDeck,
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """FM vs AFM spin-coupling check on Ni4/Ni9 (SZ, CAS(8,8), 4,900 dets) and Ni2 (SZP)."""
    if "spin_ordering_fm_vs_afm" in extra_cache:
        _log("  [cache] spin_ordering_fm_vs_afm")
        return extra_cache["spin_ordering_fm_vs_afm"]

    _log("  [run] FM vs AFM spin checks on Ni4/Ni9 (SZ) and Ni2 (SZP)...")
    ni4_map: Dict[str, Any] = {}
    for corr in ("none", "mc_pdft"):
        row: Dict[str, Any] = {}
        for ordering in ("fm", "afm"):
            specs = build_surface_plaquette_vb_specs(base_deck, spin_ordering=ordering)
            ns = recommended_plaquette_net_spin(base_deck, spin_ordering=ordering)
            dk = configure_tm_deck(base_deck, basis_label="SZ", correlation=corr, vb_orbital_specs=specs, net_spin=ns)
            t0 = time.perf_counter()
            res = run_localized_vb(dk, quiet=True)
            wt = round(time.perf_counter() - t0, 3)
            e_ha, conv, _ = extract_energy_and_conv(res, corr)
            row[ordering] = {
                "net_spin": ns,
                "energy_ha": round(e_ha, 8),
                "n_determinants": int(res.get("n_determinants") or compute_cas_determinants(dk)),
                "convergence": conv.to_dict(),
                "wall_time_s": wt,
            }
        row["delta_e_afm_minus_fm_mha"] = round(
            (row["afm"]["energy_ha"] - row["fm"]["energy_ha"]) * HARTREE_TO_MHA, 4
        )
        row["delta_e_afm_minus_fm_ev"] = round(
            (row["afm"]["energy_ha"] - row["fm"]["energy_ha"]) * HARTREE_TO_EV, 5
        )
        row["preferred_ordering"] = "fm" if row["fm"]["energy_ha"] <= row["afm"]["energy_ha"] else "afm"
        ni4_map[corr] = row

    ni2_row: Dict[str, Any] = {}
    for ordering in ("fm", "afm"):
        dk = configure_tm_deck(make_ni2_deck(spin_ordering=ordering), basis_label="SZP", correlation="none")
        t0 = time.perf_counter()
        res = run_localized_vb(dk, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(res, "none")
        ni2_row[ordering] = {
            "net_spin": dk.net_spin,
            "energy_ha": round(e_ha, 8),
            "n_determinants": int(res.get("n_determinants") or compute_cas_determinants(dk)),
            "convergence": conv.to_dict(),
            "wall_time_s": wt,
        }
    ni2_row["delta_e_afm_minus_fm_mha"] = round(
        (ni2_row["afm"]["energy_ha"] - ni2_row["fm"]["energy_ha"]) * HARTREE_TO_MHA, 4
    )
    ni2_row["preferred_ordering"] = "fm" if ni2_row["fm"]["energy_ha"] <= ni2_row["afm"]["energy_ha"] else "afm"

    out = {
        "ni4_ni9_sz_cas88": ni4_map,
        "ni2_szp_cas44": ni2_row,
    }
    extra_cache["spin_ordering_fm_vs_afm"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_size_series_sz(
    ni4_deck: CalculationDeck,
    iso_cache: Dict[str, Dict[str, Any]],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Empirical clean-surface size series at fixed SZ/STO-6G: Ni1 -> Ni2 -> Ni5 -> Ni4/Ni9."""
    if "size_series_sz" in extra_cache:
        _log("  [cache] size_series_sz")
        return extra_cache["size_series_sz"]

    _log("  [run] Clean Ni(100) size series (SZ): Ni1 -> Ni2 -> Ni5 -> Ni4/Ni9...")
    iso_sz = compute_isolated_ni_reference("SZ", "none", iso_cache)
    e_iso = float(iso_sz["energy_ha"])
    series: List[Dict[str, Any]] = [
        {
            "cluster": "Ni1_isolated",
            "n_active": 1,
            "n_spectator": 0,
            "nao_full": 15,
            "energy_ha": round(e_iso, 8),
            "binding_energy_per_atom_ev": 0.0,
            "virial_ratio": iso_sz["virial_ratio"],
            "wall_time_s": iso_sz["wall_time_s"],
        }
    ]
    for label, dk_raw, n_act, n_spec, nao in (
        ("Ni2", make_ni2_deck(spin_ordering="fm"), 2, 0, 30),
        ("Ni5_1978", make_ni5_1978_deck(spin_ordering="fm"), 5, 0, 75),
        ("Ni4_Ni9_100", ni4_deck, 4, 9, 195),
    ):
        dk = configure_tm_deck(dk_raw, basis_label="SZ", correlation="none")
        t0 = time.perf_counter()
        res = run_localized_vb(dk, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(res, "none")
        n_tot = n_act + n_spec
        e_bind_atom = ((n_tot * e_iso - e_ha) / n_tot) * HARTREE_TO_EV
        series.append(
            {
                "cluster": label,
                "n_active": n_act,
                "n_spectator": n_spec,
                "nao_full": nao,
                "energy_ha": round(e_ha, 8),
                "binding_energy_per_atom_ev": round(e_bind_atom, 4),
                "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
                "converged": conv.converged,
                "wall_time_s": wt,
            }
        )

    extra_cache["size_series_sz"] = series
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return series


def _run_top_layer_z_scan(
    base_deck: CalculationDeck,
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """1D top-layer z-relaxation scan on Ni4/Ni9(100) (SZ, bare VB + MC-PDFT) vs LEED -1.0 +/- 1.0 %."""
    if "top_layer_z_relaxation_scan_sz" in extra_cache:
        _log("  [cache] top_layer_z_relaxation_scan_sz")
        return extra_cache["top_layer_z_relaxation_scan_sz"]

    _log("  [run] 1D top-layer z-relaxation scan on Ni4/Ni9(100) (SZ)...")
    pcts = (-6.0, -3.0, 0.0, 3.0, 6.0)
    points: List[Dict[str, Any]] = []
    for pct in pcts:
        dz = (pct / 100.0) * FCC_NI_D12_BOHR
        dk = copy.deepcopy(base_deck)
        for a in dk.geometry:
            if a.is_active:
                a.xyz = [float(a.xyz[0]), float(a.xyz[1]), round(float(a.xyz[2]) + dz, 6)]
        dk_cfg = configure_tm_deck(dk, basis_label="SZ", correlation="mc_pdft")
        t0 = time.perf_counter()
        res = run_localized_vb(dk_cfg, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_mp, conv, _ = extract_energy_and_conv(res, "mc_pdft")
        points.append(
            {
                "delta_d12_percent": pct,
                "dz_bohr": round(dz, 6),
                "d12_bohr": round(FCC_NI_D12_BOHR + dz, 6),
                "energy_vb_ha": round(float(res["total_energy"]), 8),
                "energy_mc_pdft_ha": round(e_mp, 8),
                "converged": conv.converged,
                "wall_time_s": wt,
            }
        )

    out = {
        "bulk_d12_bohr": round(FCC_NI_D12_BOHR, 6),
        "experimental_delta_d12_percent": -1.0,
        "experimental_uncertainty_percent": 1.0,
        "points": points,
        "parabolic_fit_vb_percent": fit_parabola_minimum(
            [p["delta_d12_percent"] for p in points], [p["energy_vb_ha"] for p in points]
        ),
        "parabolic_fit_mc_pdft_percent": fit_parabola_minimum(
            [p["delta_d12_percent"] for p in points], [p["energy_mc_pdft_ha"] for p in points]
        ),
        "caveat": (
            "Shifts only the 4 active surface Ni atoms vertically while holding the 8 lateral surface "
            "spectators and subsurface Ni5 fixed at bulk positions (TM-C2, TM-C5)."
        ),
    }
    extra_cache["top_layer_z_relaxation_scan_sz"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_vertical_cluster_ip(
    base_deck: CalculationDeck,
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute vertical cluster IP of Ni4/Ni9(100) (SZ), explicitly distinguished from periodic Phi_(100)."""
    if "vertical_cluster_ip_sz" in extra_cache:
        _log("  [cache] vertical_cluster_ip_sz")
        return extra_cache["vertical_cluster_ip_sz"]

    _log("  [run] Vertical cluster IP of Ni4/Ni9(100) (SZ, charge=+1 vs 0)...")
    dk0 = configure_tm_deck(base_deck, basis_label="SZ", correlation="mc_pdft", charge=0, net_spin=8)
    t0 = time.perf_counter()
    res0 = run_localized_vb(dk0, quiet=True)
    wt0 = round(time.perf_counter() - t0, 3)
    e0_mp, conv0, _ = extract_energy_and_conv(res0, "mc_pdft")

    dk1 = configure_tm_deck(base_deck, basis_label="SZ", correlation="mc_pdft", charge=1, net_spin=7)
    t1 = time.perf_counter()
    res1 = run_localized_vb(dk1, quiet=True)
    wt1 = round(time.perf_counter() - t1, 3)
    e1_mp, conv1, _ = extract_energy_and_conv(res1, "mc_pdft")

    ip_vb_ev = (float(res1["total_energy"]) - float(res0["total_energy"])) * HARTREE_TO_EV
    ip_mp_ev = (e1_mp - e0_mp) * HARTREE_TO_EV

    out = {
        "basis": "SZ",
        "neutral_energy_vb_ha": round(float(res0["total_energy"]), 8),
        "cation_energy_vb_ha": round(float(res1["total_energy"]), 8),
        "neutral_energy_mc_pdft_ha": round(e0_mp, 8),
        "cation_energy_mc_pdft_ha": round(e1_mp, 8),
        "vertical_cluster_ip_vb_ev": round(ip_vb_ev, 4),
        "vertical_cluster_ip_mc_pdft_ev": round(ip_mp_ev, 4),
        "experimental_periodic_work_function_ev": 5.22,
        "experimental_uncertainty_ev": 0.04,
        "converged_neutral": conv0.converged,
        "converged_cation": conv1.converged,
        "wall_time_s": round(wt0 + wt1, 3),
        "finite_cluster_caveat": (
            "Finite-cluster vertical ionization potential IP(N) is NOT equal to the periodic single-crystal "
            "work function Phi_(100) = 5.22 +/- 0.04 eV due to the classical ~e^2/(2R) image-charge offset "
            "(Ruling 3 Option A / TM-C2)."
        ),
    }
    extra_cache["vertical_cluster_ip_sz"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def generate_ni100_slab_showcase(
    *,
    output_path: Path = DEFAULT_OUTPUT,
    rung_ids: Optional[Sequence[str]] = None,
    include_extras: bool = True,
    use_cache: bool = True,
    cache_path: Path = DEFAULT_CACHE,
) -> ShowcaseDataset:
    t_wall0 = time.perf_counter()
    base_deck = CalculationDeck.from_yaml(REPO_ROOT / CANONICAL_DECK_REL)
    deck_hash = compute_canonical_deck_hash(base_deck)
    expt_ref = load_stage_b_benchmark("Ni100_Slab")

    all_cache: Dict[str, Any] = load_cache(cache_path) if use_cache else {}
    iso_cache: Dict[str, Dict[str, Any]] = all_cache.setdefault("iso", {})
    rung_cache: Dict[str, Any] = all_cache.setdefault("rungs", {})
    extra_cache: Dict[str, Any] = all_cache.setdefault("extras", {})
    active_cache_path = cache_path if use_cache else None

    selected_specs = (
        tuple(s for s in NI100_LADDER_SPECS if s[0] in set(rung_ids))
        if rung_ids is not None
        else NI100_LADDER_SPECS
    )
    if not selected_specs:
        raise ValueError(f"No matching Ni(100) rungs for rung_ids={rung_ids!r}")

    rungs: List[ShowcaseRungRecord] = []
    for spec in selected_specs:
        rungs.append(_run_slab_rung(base_deck, spec, iso_cache, rung_cache, active_cache_path, all_cache))

    rungs_by_id = {r.rung_id: r for r in rungs}

    # Priced localization summary on Ni4/Ni9 (SZ) directly from the ladder rungs
    priced_loc: Dict[str, Any] = {}
    if {"l0_strict_1c_sz", "lvb_bond_local_sz", "oo_cas_sz"} <= set(rungs_by_id):
        e_ref = rungs_by_id["oo_cas_sz"].observables["total_energy_ha"]
        priced_loc = {
            "basis": "SZ",
            "reference_rung": "oo_cas_sz",
            "strict_1c_price_mha": round(
                (rungs_by_id["l0_strict_1c_sz"].observables["total_energy_ha"] - e_ref) * HARTREE_TO_MHA, 4
            ),
            "bond_local_price_mha": round(
                (rungs_by_id["lvb_bond_local_sz"].observables["total_energy_ha"] - e_ref) * HARTREE_TO_MHA, 4
            ),
            "strict_1c_own_atom_char": rungs_by_id["l0_strict_1c_sz"].interpretability.get("own_atom_character_mean"),
            "bond_local_own_atom_char": rungs_by_id["lvb_bond_local_sz"].interpretability.get("own_atom_character_mean"),
            "oo_cas_own_atom_char": rungs_by_id["oo_cas_sz"].interpretability.get("own_atom_character_mean"),
        }
        if "oo_mc_pdft_1hop_sz" in rungs_by_id and "oo_mc_pdft_strict_sz" in rungs_by_id:
            priced_loc["oo_mc_pdft_1hop_minus_strict_mha"] = round(
                (
                    rungs_by_id["oo_mc_pdft_1hop_sz"].observables["total_energy_ha"]
                    - rungs_by_id["oo_mc_pdft_strict_sz"].observables["total_energy_ha"]
                )
                * HARTREE_TO_MHA,
                4,
            )
            priced_loc["oo_mc_pdft_1hop_tail_weights"] = rungs_by_id["oo_mc_pdft_1hop_sz"].interpretability.get(
                "tail_weights"
            )

    spin_checks: Dict[str, Any] = {}
    size_series: List[Dict[str, Any]] = []
    z_scan: Dict[str, Any] = {}
    cluster_ip: Dict[str, Any] = {}
    if include_extras:
        spin_checks = _run_slab_spin_ordering(base_deck, extra_cache, active_cache_path, all_cache)
        size_series = _run_size_series_sz(base_deck, iso_cache, extra_cache, active_cache_path, all_cache)
        z_scan = _run_top_layer_z_scan(base_deck, extra_cache, active_cache_path, all_cache)
        cluster_ip = _run_vertical_cluster_ip(base_deck, extra_cache, active_cache_path, all_cache)

    top_rung = rungs_by_id.get("mc_pdft_dzp_mixed") or rungs_by_id.get("mc_pdft_szp_mixed") or rungs[-1]
    local_rung = rungs_by_id.get("l0_strict_1c_sz") or rungs[0]

    compromise_cards: Dict[str, Any] = {
        "pre_baked_best": {
            "rung_id": top_rung.rung_id,
            "basis": top_rung.basis,
            "wall_time_s": top_rung.wall_time_s,
            "description": (
                f"{top_rung.method_summary} (exact_backprojected, STO-6G, approved TM-C1..TM-C7)."
            ),
        },
        "live_local_compromise": {
            "rung_id": local_rung.rung_id,
            "basis": local_rung.basis,
            "wall_time_s": local_rung.wall_time_s,
            "fast_interactive_companion": "Ni2 SZ FM/AFM (< 5 s local)",
            "what_dropped": [
                "Active Ni 4p/3d polarization (SZ -> DZP_mixed)",
                "Dynamic correlation (MC-PDFT ftPBE, grid=4)",
            ],
        },
        "live_cloud_lane": {
            "status": "gated_on_gcp_or_overnight_memmap",
            "target_task": "Full DZ (390 AOs) Track B memmap single point on Ni4/Ni9(100)",
            "estimated_wall_time_threads1": "1.5-2.5 hr via Track B memmap (<= 4 GB RSS)",
        },
    }

    total_wall = round(time.perf_counter() - t_wall0, 3)
    dataset = ShowcaseDataset(
        system="Ni100_Slab",
        title="Clean Ni(100) Surface Plaquette (Ni4/Ni9 Embedded Cluster) Showcase Methodological Ladder",
        canonical_deck=CANONICAL_DECK_REL,
        deck_hash=deck_hash,
        code_version=git_short_sha(),
        generator="tools/generate_ni100_slab_showcase.py",
        provenance={
            "generated_utc": utc_now_iso(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "total_wall_time_s": total_wall,
            "tolerances": dict(TM_SHOWCASE_TOLERANCES),
            "rulings": "Stage A Rulings 1-8 all Option A; Compromises TM-C1 through TM-C7 approved.",
            "embedding_architecture": "exact_backprojected (sto_ng STO-6G, inherits NO/Ni(100) flagship plaquette)",
            "isolated_ni_references": iso_cache,
            "priced_localization_ni4_ni9_sz": priced_loc,
            "spin_ordering_fm_vs_afm": spin_checks,
            "size_series_sz": size_series,
            "top_layer_z_relaxation_scan_sz": z_scan,
            "vertical_cluster_ip_sz": cluster_ip,
            "compromise_register": approved_tm_compromise_register("Ni100_Slab"),
            "compromise_cards": compromise_cards,
            "notes": [
                "Finite embedded Ni4/Ni9(100) plaquette (open boundary conditions — not periodic PBC).",
                "Surface energy gamma_(100) and periodic work function Phi_(100) are not directly equated to finite-cluster energies or cluster IP (Ruling 3 Option A / TM-C2).",
                "MC-PDFT / OO-MC-PDFT and pair-domain PT2 / OO-PT2 are mutually exclusive (Contract C1) and never summed.",
                "Full DZ (390 AOs) runs are gated on GCP/overnight Track B memmap (Ruling 5 Option A).",
            ],
        },
        experimental_reference=expt_ref,
        rungs=rungs,
    )
    dataset.write_json(output_path)
    _log(f"Wrote validated Ni(100) slab showcase dataset -> {output_path} ({len(rungs)} rungs, {total_wall:.1f}s)")
    return dataset


def _run_slab_super_cycle_rungs(
    frozen_rungs: Sequence[Mapping[str, Any]],
    iso_cache: Dict[str, Dict[str, Any]],
    *,
    export_state_path: Path = REPO_ROOT / SLAB_SC_SURFACE_STATE_REL,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Compute genuine Clean Ni4/Ni9(100) super-cycle rungs, export surface SZ state, and price DeltaE_super."""
    if not (REPO_ROOT / BULK_SC_STATE_REL).is_file():
        raise FileNotFoundError(
            f"Missing required bulk Ni super-cycle state {BULK_SC_STATE_REL}; "
            "run tools/generate_bulk_ni_showcase.py --update-super-cycle first."
        )
    sc_base = CalculationDeck.from_yaml(REPO_ROOT / SUPER_CYCLE_DECK_REL)
    frozen_base = CalculationDeck.from_yaml(REPO_ROOT / CANONICAL_DECK_REL)
    frozen_by_id = {r["rung_id"]: r for r in frozen_rungs}

    sc_cache_path = REPO_ROOT / "build" / "ni100_slab_super_cycle_cache.json"
    sc_cache = load_cache(sc_cache_path)
    cached_rungs: Dict[str, Any] = sc_cache.setdefault("rungs", {})
    cached_pricing: Dict[str, Any] = sc_cache.setdefault("pricing", {})

    # Measure frozen baseline env_core_energy_ha (SZ) once for genuine DeltaE_env pricing
    if "f_env_sz" in sc_cache:
        f_env = sc_cache["f_env_sz"]
        _log(f"  [cache] frozen SZ env_core_energy_ha={f_env}")
    else:
        f_specs = build_surface_plaquette_vb_specs(frozen_base, spin_ordering="fm")
        f_dk = configure_tm_deck(frozen_base, basis_label="SZ", correlation="none", vb_orbital_specs=f_specs)
        _log("  [ref] frozen SZ env_core_energy_ha...")
        f_res = run_localized_vb(f_dk, quiet=True)
        f_env = (
            float(f_res["embedding_diagnostics"]["env_core_energy_ha"])
            if "env_core_energy_ha" in f_res.get("embedding_diagnostics", {})
            else None
        )
        sc_cache["f_env_sz"] = f_env
        save_cache(sc_cache_path, sc_cache)

    sc_records: List[Dict[str, Any]] = []
    pricing_rows: List[Dict[str, Any]] = []
    exported_state_info: Dict[str, Any] = sc_cache.get("exported_state_info", {})

    for rung_id, frozen_id, preset_label, basis_label, corr, summary in NI100_SUPER_CYCLE_SPECS:
        if rung_id in cached_rungs and rung_id in cached_pricing:
            _log(f"  [cache] {rung_id}")
            sc_records.append(cached_rungs[rung_id])
            pricing_rows.append(cached_pricing[rung_id])
            continue
        vb_specs = build_surface_plaquette_vb_specs(sc_base, spin_ordering="fm")
        dk = configure_tm_deck(
            sc_base, basis_label=basis_label, correlation=corr, mask_hops=0, vb_orbital_specs=vb_specs
        )
        dk.control.spectator_update = "auto"
        dk.control.super_cycle_basis_mismatch = "error"
        dk.control.max_super_cycles = 20
        dhash = compute_canonical_deck_hash(dk)
        act_b, _ = active_and_spectator_basis(basis_label)
        iso_act = compute_isolated_ni_reference(act_b, corr, iso_cache)

        _log(f"  [super-cycle] {rung_id} ({basis_label}, corr={corr})...")
        t0 = time.perf_counter()
        res = run_localized_vb(dk, quiet=True)
        wt = round(time.perf_counter() - t0, 3)

        sc_block = extract_super_cycle_block(res)
        e_tot, conv, drift = extract_energy_and_conv(res, corr)
        if sc_block and not sc_block.get("converged", False):
            conv = ConvergenceRecord(
                converged=False,
                stop_reason=str(sc_block.get("stop_reason") or "max_super_cycles_reached"),
                grad_norm=conv.grad_norm if conv.grad_norm is not None else 0.0,
                iterations=int(sc_block.get("outer_cycles", conv.iterations)),
            )

        e_vb = float(res["total_energy"])
        eda = extract_eda_compact(res, dk, system_name=f"Ni4/Ni9(100) ({rung_id})")
        interp = extract_interpretability(res, dk, drift=drift, spin_ordering="fm")
        env_core = (
            round(float(res["embedding_diagnostics"]["env_core_energy_ha"]), 8)
            if "env_core_energy_ha" in res.get("embedding_diagnostics", {})
            else None
        )
        fc_vir = (
            round(float(res["full_cluster_virial_ratio"]), 6)
            if res.get("full_cluster_virial_ratio") is not None
            else None
        )

        # Build record & cache rung BEFORE state export so export tweaks never discard compute
        if rung_id == "sc_l0_strict_1c_sz":
            ni1_env = extract_active_atom_env_from_result(res, dk, "Ni1", basis_name="SZ")
            corner_nelec = {}
            for cid in ACTIVE_NI4_IDS:
                ce = extract_active_atom_env_from_result(res, dk, cid, basis_name="SZ")
                _, cwa, _, cwb = ce.spin_channels()
                corner_nelec[cid] = round(float(np.sum(cwa) + np.sum(cwb)), 6)
            exported_state_info = save_embedded_atom_state_json(
                ni1_env,
                export_state_path,
                element="Ni",
                atomic_number=28,
                basis_name="SZ",
                metadata={
                    "source_dataset": "data/showcase/ni100_slab_showcase.json",
                    "source_rung_id": rung_id,
                    "source_deck": SUPER_CYCLE_DECK_REL,
                    "active_atom_id": "Ni1",
                    "subsurface_seed": BULK_SC_STATE_REL,
                    "corner_electron_counts": corner_nelec,
                    "env_core_energy_ha": env_core,
                    "spin_ordering": "fm",
                    "outer_cycles": sc_block.get("outer_cycles"),
                    "stop_reason": sc_block.get("stop_reason"),
                    "converged": sc_block.get("converged"),
                },
            )
            _log(
                f"  [export] {SLAB_SC_SURFACE_STATE_REL}: "
                f"{exported_state_info['n_alpha']}a / {exported_state_info['n_beta']}b "
                f"= {exported_state_info['total_electrons']}e, corners={corner_nelec}"
            )

        observables: Dict[str, Any] = {
            "total_energy_ha": round(e_tot, 8),
            "vb_reference_energy_ha": round(e_vb, 8),
            "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
            "isolated_active_ni_energy_ha": round(float(iso_act["energy_ha"]), 8),
            "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
            "full_cluster_virial_ratio": fc_vir,
            "env_core_energy_ha": env_core,
            "domain_variant": "strict_1c",
            "spectator_treatment": "super_cycle",
            "frozen_baseline_rung_id": frozen_id,
            "subsurface_ni5_treatment": f"fixed_state ({BULK_SC_STATE_REL})",
            "correlation_family": (
                "mc_pdft" if corr in ("mc_pdft", "oo_mc_pdft") else ("pt2" if corr in ("pt2", "oo_pt2") else "none")
            ),
            "super_cycle": sc_block,
            "eda": eda,
        }
        notes = [
            "Non-variational outer fixed-point super-cycle: lateral surface spectators Ni6..Ni13 equivalent_to matching active surface corners Ni1..Ni4; subsurface Ni5 held fixed_state from Bulk Ni SZ super-cycle state (R1, R5, R11).",
            "Finite embedded Ni4/Ni9(100) plaquette (open BC, exact_backprojected, STO-6G; not a periodic slab).",
        ]
        if corr == "mc_pdft":
            notes.append("VB-level super-cycle converged first; MC-PDFT (ftPBE, grid 4) evaluated once on converged state (R6, Contract C1).")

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
            method_summary=summary,
            notes=notes,
        )
        sc_records.append(rec.to_dict())

        f_rung = frozen_by_id[frozen_id]
        e_frozen = float(f_rung["observables"]["total_energy_ha"])
        de_super_ha = e_tot - e_frozen
        de_env_ha = (float(env_core) - float(f_env)) if (env_core is not None and f_env is not None) else None
        de_act_resp = (de_super_ha - de_env_ha) if de_env_ha is not None else None
        pricing_rows.append(
            {
                "super_cycle_rung_id": rung_id,
                "frozen_baseline_rung_id": frozen_id,
                "basis": basis_label,
                "correlation": corr,
                "e_frozen_ha": round(e_frozen, 8),
                "e_super_ha": round(e_tot, 8),
                "delta_e_super_ha": round(de_super_ha, 8),
                "delta_e_super_mha": round(de_super_ha * HARTREE_TO_MHA, 4),
                "delta_e_super_ev": round(de_super_ha * HARTREE_TO_EV, 5),
                "e_env_frozen_ha": round(f_env, 8) if f_env is not None else None,
                "e_env_super_ha": env_core,
                "delta_e_env_ha": round(de_env_ha, 8) if de_env_ha is not None else None,
                "delta_e_active_response_ha": round(de_act_resp, 8) if de_act_resp is not None else None,
                "full_cluster_virial_ratio": fc_vir,
                "outer_cycles": sc_block.get("outer_cycles"),
                "stop_reason": sc_block.get("stop_reason"),
                "converged": sc_block.get("converged"),
                "wall_time_s": wt,
            }
        )
        cached_rungs[rung_id] = rec.to_dict()
        cached_pricing[rung_id] = pricing_rows[-1]
        if exported_state_info:
            sc_cache["exported_state_info"] = exported_state_info
        save_cache(sc_cache_path, sc_cache)
        _log(
            f"  [done] {rung_id}: E={e_tot:.6f} Ha, dE_super={de_super_ha:+.6f} Ha "
            f"({de_super_ha * HARTREE_TO_EV:+.3f} eV), cycles={sc_block.get('outer_cycles')}, "
            f"stop={sc_block.get('stop_reason')}, fc_vir={fc_vir}, {wt:.1f}s"
        )

    pricing = {
        "companion_deck": SUPER_CYCLE_DECK_REL,
        "subsurface_seed_state": BULK_SC_STATE_REL,
        "exported_surface_state": exported_state_info,
        "variational_status": "non_variational_outer_fixed_point",
        "comparisons": pricing_rows,
    }
    return sc_records, pricing, exported_state_info


def update_ni100_slab_super_cycle(output_path: Path = DEFAULT_OUTPUT) -> Dict[str, Any]:
    """Preserve frozen baseline rungs 0..11 and append computed Ni(100) super-cycle rungs."""
    import json

    t0 = time.perf_counter()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    frozen_rungs = [r for r in data["rungs"] if not r["rung_id"].startswith("sc_")]
    for r in frozen_rungs:
        r["observables"]["spectator_treatment"] = "frozen_baseline"

    iso_cache: Dict[str, Dict[str, Any]] = data.setdefault("provenance", {}).setdefault("isolated_ni_references", {})
    sc_rungs, sc_pricing, _ = _run_slab_super_cycle_rungs(frozen_rungs, iso_cache)
    data["rungs"] = frozen_rungs + sc_rungs
    prov = data["provenance"]
    prov["super_cycle_pricing"] = sc_pricing
    prov["compromise_register"] = approved_tm_compromise_register("Ni100_Slab")
    prov["where_ran"] = build_where_ran_block(round(time.perf_counter() - t0, 3))
    data["code_version"] = git_short_sha()
    assert_valid_showcase_dataset(data)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _log(f"Updated {output_path} with {len(sc_rungs)} super-cycle rungs ({len(data['rungs'])} total).")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TM Stage C Clean Ni(100) showcase dataset (schema 1.0).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path.")
    parser.add_argument("--rungs", nargs="+", default=None, help="Optional subset of rung_ids to run.")
    parser.add_argument("--no-extras", action="store_true", help="Skip companion provenance analyses.")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Incremental cache JSON path.")
    parser.add_argument(
        "--update-super-cycle",
        action="store_true",
        help="Preserve existing frozen baseline rungs 0..11 and append/refresh super-cycle rungs + ΔE_super.",
    )
    args = parser.parse_args(argv)

    if args.update_super_cycle:
        update_ni100_slab_super_cycle(output_path=args.output)
        return 0

    generate_ni100_slab_showcase(
        output_path=args.output,
        rung_ids=args.rungs,
        include_extras=not args.no_extras,
        use_cache=not args.no_cache,
        cache_path=args.cache,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
