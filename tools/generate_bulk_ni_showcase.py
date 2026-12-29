#!/usr/bin/env python3
"""Generate the TM Stage C Bulk Ni unified showcase dataset (``data/showcase/bulk_ni_showcase.json``).

Produces a schema-validated :class:`phatpsy.showcase_dataset.ShowcaseDataset` (schema ``1.0``)
implementing all Option A rulings and approved compromises ``TM-C1``–``TM-C7``:
1. **Canonical deck & embedding:** ``examples/Ni13_bulk_localized_vb.yaml`` (``Ni1`` active /
   ``Ni12`` frozen spectators, FCC cuboctahedron ``R_NN = 4.710 Bohr``, ``exact_backprojected``
   ``STO-6G``, zero heritage ``phatpsy_scf`` JSONs).
2. **Basis ladder (FM, local):** ``SZ`` -> ``SZP`` -> ``DZP_mixed`` (``DZP`` active / ``SZ``
   spectators, 213 AOs); full ``DZ`` (390 AOs ``memmap``) gated on GCP/overnight.
3. **Dynamic correlation (Contract C1 — never summed):** ``MC-PDFT`` (``ftPBE``, grid 4),
   ``OO-MC-PDFT`` (``mask_hops=0``, R5 guard-labeled), and mutually exclusive ``PT2`` /
   ``OO-PT2`` (``tier_1``, ``g=0.05``) cross-checks, each with PR #84 EDA (sum rule ``<= 1e-8 Ha``).
4. **Companion analyses in ``provenance``:**
   - FM vs. AFM spin ordering on ``Ni2`` (``SZP``, ``CAS(4,4)``, 36 dets) and ``Ni4/Ni9`` (``SZ``,
     ``CAS(8,8)``, 4,900 dets), with honest disclosure of ``2.0`` vs ``0.616 mu_B/atom`` (``TM-C6``).
   - Priced localization on ``Ni2`` (``SZP``): ``strict_1c`` -> ``bond_local`` -> ``delocalized (oo_cas)``.
   - Empirical size series (``SZ``): ``Ni1`` -> ``Ni2`` -> ``Ni5`` -> ``Ni1/Ni12``.
   - 1D isotropic lattice-constant scan ``E(a)`` on ``Ni1/Ni12`` (``SZ``) + ``Ni2`` (``SZP``)
     against Stage B experimental ``a_0 = 6.659 +/- 0.002 Bohr`` (298 K) / ``6.629 Bohr`` (0 K static).
   - ``STO-6G`` vs ``STO-8G`` sensitivity check on ``Ni2`` (``SZP``, ``TM-C7``).

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python tools/generate_bulk_ni_showcase.py
"""

from __future__ import annotations

import argparse
import copy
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
    FCC_NI_A0_BOHR,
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
    export_showcase_spectator_state,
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

CANONICAL_DECK_REL = "examples/Ni13_bulk_localized_vb.yaml"
SUPER_CYCLE_DECK_REL = "examples/Ni13_bulk_super_cycle_localized_vb.yaml"
MULTI_CONFIG_DECK_REL = "examples/Ni13_bulk_multi_config_localized_vb.yaml"
BULK_SC_STATE_REL = "data/showcase/states/ni_bulk_super_cycle_sz.json"
BULK_MC_STATE_REL = "data/showcase/states/ni_bulk_multi_config_oh_bath_sz.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "showcase" / "bulk_ni_showcase.json"
DEFAULT_CACHE = REPO_ROOT / "build" / "bulk_ni_showcase_cache.json"

# Super-cycle rungs appended after frozen baseline rungs 0..9 (R12 Option A):
# (rung_id, frozen_match_id, preset_label, basis_label, correlation, basis_mismatch, method_summary)
BULK_NI_SUPER_CYCLE_SPECS: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    (
        "sc_l0_strict_1c_sz",
        "l0_strict_1c_sz",
        "l0_strict_1c",
        "SZ",
        "none",
        "error",
        "Super-cycle Ni1/Ni12 FM MaskedVB (SZ/STO-6G, equivalent_to=Ni1, translation, exact_backprojected, 195 AOs)",
    ),
    (
        "sc_lvb_szp_mixed",
        "lvb_szp_mixed",
        "lvb_szp_mixed",
        "SZP_mixed",
        "none",
        "project",
        "Super-cycle Ni1/Ni12 FM MaskedVB (SZP active Ni1 / SZ spectators, SVD S-projection, 198 AOs)",
    ),
    (
        "sc_mc_pdft_szp_mixed",
        "mc_pdft_szp_mixed",
        "mc_pdft_szp_mixed",
        "SZP_mixed",
        "mc_pdft",
        "project",
        "Super-cycle Ni1/Ni12 FM MaskedVB + unrelaxed MC-PDFT ftPBE (SZP_mixed/STO-6G, grid=4, C1/R6)",
    ),
)

# Ordered Bulk Ni1/Ni12 ladder specification (grouped by basis for ERI cache reuse;
# spectators fixed at SZ; active Ni1: SZ -> SZP -> DZP):
# (rung_id, preset_label, basis_label, correlation, mask_hops, method_summary)
BULK_NI_LADDER_SPECS: Tuple[Tuple[str, str, str, str, int, str], ...] = (
    (
        "l0_strict_1c_sz",
        "l0_strict_1c",
        "SZ",
        "none",
        0,
        "Embedded Ni1/Ni12 FM MaskedVB (SZ/STO-6G, exact_backprojected, 195 AOs, 1 det)",
    ),
    (
        "lvb_szp_mixed",
        "lvb_szp_mixed",
        "SZP_mixed",
        "none",
        0,
        "Embedded Ni1/Ni12 FM MaskedVB (SZP active Ni1 / SZ spectators, 198 AOs, adds Ni 4p)",
    ),
    (
        "mc_pdft_szp_mixed",
        "mc_pdft_szp_mixed",
        "SZP_mixed",
        "mc_pdft",
        0,
        "Unrelaxed MC-PDFT ftPBE (SZP_mixed/STO-6G, grid=4) atop embedded Ni1/Ni12",
    ),
    (
        "oo_mc_pdft_strict_szp_mixed",
        "oo_mc_pdft_strict",
        "SZP_mixed",
        "oo_mc_pdft",
        0,
        "OO-MC-PDFT ftPBE Strict (SZP_mixed/STO-6G, grid=4, mask_hops=0) on Ni1/Ni12",
    ),
    (
        "pt2_szp_mixed",
        "pt2_szp_mixed",
        "SZP_mixed",
        "pt2",
        0,
        "Unrelaxed pair-domain PT2 (tier_1, SZP_mixed/STO-6G) cross-check (Contract C1)",
    ),
    (
        "oo_pt2_szp_mixed",
        "oo_pt2",
        "SZP_mixed",
        "oo_pt2",
        0,
        "OO-PT2 (tier_1, SZP_mixed/STO-6G, mask_hops=0, g=0.05) cross-check (Contract C1)",
    ),
    (
        "lvb_dzp_mixed",
        "lvb_dzp_mixed",
        "DZP_mixed",
        "none",
        0,
        "Embedded Ni1/Ni12 FM MaskedVB (DZP active Ni1 / SZ spectators, 213 AOs)",
    ),
    (
        "mc_pdft_dzp_mixed",
        "mc_pdft_dzp_mixed",
        "DZP_mixed",
        "mc_pdft",
        0,
        "Unrelaxed MC-PDFT ftPBE (DZP_mixed/STO-6G, grid=4) atop Ni1/Ni12",
    ),
    (
        "oo_mc_pdft_strict_dzp_mixed",
        "oo_mc_pdft_strict",
        "DZP_mixed",
        "oo_mc_pdft",
        0,
        "OO-MC-PDFT ftPBE Strict (DZP_mixed/STO-6G, grid=4, mask_hops=0) on Ni1/Ni12",
    ),
    (
        "pt2_dzp_mixed",
        "pt2_dzp_mixed",
        "DZP_mixed",
        "pt2",
        0,
        "Unrelaxed pair-domain PT2 (tier_1, DZP_mixed/STO-6G) cross-check (Contract C1)",
    ),
)


def _log(msg: str) -> None:
    print(f"[bulk_ni] {msg}", flush=True)


def _run_bulk_rung(
    base_deck: CalculationDeck,
    spec: Tuple[str, str, str, str, int, str],
    iso_cache: Dict[str, Dict[str, Any]],
    rung_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> ShowcaseRungRecord:
    rung_id, preset_label, basis_label, corr, mask_hops, summary = spec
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

    dk = configure_tm_deck(base_deck, basis_label=basis_label, correlation=corr, mask_hops=mask_hops)
    dhash = compute_canonical_deck_hash(dk)
    act_b, spec_b = active_and_spectator_basis(basis_label)
    iso_act = compute_isolated_ni_reference(act_b, corr, iso_cache)
    iso_spec = compute_isolated_ni_reference(spec_b, "none", iso_cache)

    _log(f"  [run] {rung_id} ({basis_label}, corr={corr})...")
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True)
    wt = round(time.perf_counter() - t0, 3)

    e_tot, conv, drift = extract_energy_and_conv(res, corr)
    e_vb = float(res["total_energy"])
    eda = extract_eda_compact(res, dk, system_name=f"Bulk Ni1/Ni12 ({rung_id})")
    interp = extract_interpretability(res, dk, drift=drift, spin_ordering="fm")

    # Binding energy relative to 1 active Ni (at active basis & corr) + 12 isolated Ni (at spec basis, bare ROHF)
    # Note: for MC-PDFT, spectator densities also receive on-top XC on the Becke grid, so use matching corr for spectators too.
    if corr in ("mc_pdft", "oo_mc_pdft"):
        iso_spec_match = compute_isolated_ni_reference(spec_b, corr, iso_cache)
        e_sep = float(iso_act["energy_ha"]) + 12.0 * float(iso_spec_match["energy_ha"])
        sep_note = f"1*Ni({act_b},{corr}) + 12*Ni({spec_b},{corr})"
    else:
        e_sep = float(iso_act["energy_ha"]) + 12.0 * float(iso_spec["energy_ha"])
        sep_note = f"1*Ni({act_b},{corr}) + 12*Ni({spec_b},bare)"

    e_bind_ha = e_sep - e_tot  # positive = bound
    e_bind_per_atom_ev = (e_bind_ha / 13.0) * HARTREE_TO_EV

    observables: Dict[str, Any] = {
        "total_energy_ha": round(e_tot, 8),
        "vb_reference_energy_ha": round(e_vb, 8),
        "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
        "isolated_active_ni_energy_ha": round(float(iso_act["energy_ha"]), 8),
        "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
        "lattice_constant_input_bohr": round(FCC_NI_A0_BOHR, 6),
        "r_nn_input_bohr": round(FCC_NI_R_NN_BOHR, 6),
        "correlation_family": (
            "mc_pdft" if corr in ("mc_pdft", "oo_mc_pdft") else ("pt2" if corr in ("pt2", "oo_pt2") else "none")
        ),
        "frozen_spectator_offset_note": (
            "Embedded Ni1/Ni12 total energies include a constant frozen-spectator atomic offset "
            "(~+2.57 Ha/spectator in exact_backprojected); all-active cluster binding energies are "
            "reported in provenance.size_series_sz and provenance.ni2_uniform_basis_ladder."
        ),
        "eda": eda,
    }

    notes = [
        "Finite embedded Ni1/Ni12 cuboctahedron (open BC, exact_backprojected, STO-6G; not periodic PBC).",
        "MC-PDFT and pair-domain PT2 are mutually exclusive channels (Contract C1) and are never summed.",
    ]
    if basis_label == "DZP_mixed":
        notes.append("TM-C1 mixed basis: DZP on active Ni1, SZ on 12 frozen spectator Ni (213 AOs).")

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


def _run_spin_ordering_checks(
    iso_cache: Dict[str, Dict[str, Any]],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Run explicit FM vs AFM spin-coupling checks on Ni2 (SZP) and Ni4/Ni9 (SZ)."""
    if "spin_ordering_fm_vs_afm" in extra_cache:
        _log("  [cache] spin_ordering_fm_vs_afm")
        return extra_cache["spin_ordering_fm_vs_afm"]

    _log("  [run] FM vs AFM spin checks on Ni2 (SZP) and Ni4/Ni9 (SZ)...")
    ni2_results: Dict[str, Any] = {}
    for corr in ("none", "mc_pdft", "pt2"):
        row: Dict[str, Any] = {}
        for ordering in ("fm", "afm"):
            dk = configure_tm_deck(make_ni2_deck(spin_ordering=ordering), basis_label="SZP", correlation=corr)
            t0 = time.perf_counter()
            res = run_localized_vb(dk, quiet=True)
            wt = round(time.perf_counter() - t0, 3)
            e_ha, conv, _ = extract_energy_and_conv(res, corr)
            row[ordering] = {
                "net_spin": dk.net_spin,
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
        ni2_results[corr] = row

    ni4_base = CalculationDeck.from_yaml(REPO_ROOT / NI100_DECK_REL)
    ni4_row: Dict[str, Any] = {}
    for ordering in ("fm", "afm"):
        specs = build_surface_plaquette_vb_specs(ni4_base, spin_ordering=ordering)
        ns = recommended_plaquette_net_spin(ni4_base, spin_ordering=ordering)
        dk = configure_tm_deck(ni4_base, basis_label="SZ", correlation="none", vb_orbital_specs=specs, net_spin=ns)
        t0 = time.perf_counter()
        res = run_localized_vb(dk, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(res, "none")
        ni4_row[ordering] = {
            "net_spin": ns,
            "energy_ha": round(e_ha, 8),
            "n_determinants": int(res.get("n_determinants", 1)),
            "convergence": conv.to_dict(),
            "wall_time_s": wt,
        }
    ni4_row["delta_e_afm_minus_fm_mha"] = round(
        (ni4_row["afm"]["energy_ha"] - ni4_row["fm"]["energy_ha"]) * HARTREE_TO_MHA, 4
    )
    ni4_row["delta_e_afm_minus_fm_ev"] = round(
        (ni4_row["afm"]["energy_ha"] - ni4_row["fm"]["energy_ha"]) * HARTREE_TO_EV, 5
    )
    ni4_row["preferred_ordering"] = "fm" if ni4_row["fm"]["energy_ha"] <= ni4_row["afm"]["energy_ha"] else "afm"

    out = {
        "ni2_szp_cas44": ni2_results,
        "ni4_ni9_sz_cas88": ni4_row,
        "magnetic_moment_honesty_note": (
            "Localized integer-spin 3d^8 4s^2 VB fixes 2.0 mu_B/active Ni in FM (net 0 in AFM), "
            "compared to experimental bulk FCC Ni saturation moment 0.616 +/- 0.002 mu_B/atom "
            "(Danan et al. 1968; spin ~0.56 + orbital ~0.05 mu_B, itinerant 3d^9.4 4s^0.6; TM-C6)."
        ),
    }
    extra_cache["spin_ordering_fm_vs_afm"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_priced_localization_ni2(
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Price orbital localization on Ni2 (SZP): strict_1c -> bond_local -> delocalized (OO-CAS)."""
    if "priced_localization_ni2_szp" in extra_cache:
        _log("  [cache] priced_localization_ni2_szp")
        return extra_cache["priced_localization_ni2_szp"]

    _log("  [run] Priced localization on Ni2 (SZP): strict_1c -> bond_local -> delocalized...")
    modes = ("strict_1c", "bond_local", "delocalized")
    entries: Dict[str, Any] = {}
    for mode in modes:
        d_mode = "custom" if mode == "strict_1c" else mode
        base = make_ni2_deck(spin_ordering="fm", domain_mode=d_mode)
        dk_vb = configure_tm_deck(base, basis_label="SZP", correlation="none")
        t0 = time.perf_counter()
        res_vb = run_localized_vb(dk_vb, quiet=True)
        wt_vb = round(time.perf_counter() - t0, 3)
        e_vb, conv_vb, _ = extract_energy_and_conv(res_vb, "none")

        dk_mp = configure_tm_deck(base, basis_label="SZP", correlation="mc_pdft")
        t1 = time.perf_counter()
        res_mp = run_localized_vb(dk_mp, quiet=True)
        wt_mp = round(time.perf_counter() - t1, 3)
        e_mp, conv_mp, _ = extract_energy_and_conv(res_mp, "mc_pdft")

        interp = extract_interpretability(res_vb, dk_vb, spin_ordering="fm")
        entries[mode] = {
            "e_vb_ha": round(e_vb, 8),
            "e_mc_pdft_ha": round(e_mp, 8),
            "own_atom_character_mean": interp.get("own_atom_character_mean"),
            "vb_convergence": conv_vb.to_dict(),
            "mc_pdft_convergence": conv_mp.to_dict(),
            "wall_time_vb_s": wt_vb,
            "wall_time_mc_pdft_s": wt_mp,
        }

    e_deloc_vb = entries["delocalized"]["e_vb_ha"]
    e_deloc_mp = entries["delocalized"]["e_mc_pdft_ha"]
    for mode in modes:
        entries[mode]["localization_price_vb_mha"] = round(
            (entries[mode]["e_vb_ha"] - e_deloc_vb) * HARTREE_TO_MHA, 4
        )
        entries[mode]["localization_price_mc_pdft_mha"] = round(
            (entries[mode]["e_mc_pdft_ha"] - e_deloc_mp) * HARTREE_TO_MHA, 4
        )

    out = {
        "system": "Ni2 (FM, R_NN=4.710 Bohr, SZP/STO-6G)",
        "reference_mode": "delocalized",
        "entries": entries,
    }
    extra_cache["priced_localization_ni2_szp"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_size_series_sz(
    ni13_deck: CalculationDeck,
    iso_cache: Dict[str, Dict[str, Any]],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Empirical finite-cluster size series at fixed SZ/STO-6G (no unsupported complexity claims)."""
    if "size_series_sz" in extra_cache:
        _log("  [cache] size_series_sz")
        return extra_cache["size_series_sz"]

    _log("  [run] Size series (SZ): Ni1 -> Ni2 -> Ni5 -> Ni1/Ni12...")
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
        ("Ni1_Ni12_bulk", ni13_deck, 1, 12, 195),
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


def _run_lattice_scan(
    ni13_deck: CalculationDeck,
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """1D isotropic lattice-constant scan on Ni1/Ni12 (SZ) and Ni2 (SZP) vs expt a_0 = 6.659 Bohr."""
    if "lattice_constant_scan" in extra_cache:
        _log("  [cache] lattice_constant_scan")
        return extra_cache["lattice_constant_scan"]

    _log("  [run] 1D isotropic lattice scan on Ni1/Ni12 (SZ) and Ni2 (SZP)...")
    scales = (0.92, 0.96, 1.00, 1.04, 1.08)

    ni13_pts: List[Dict[str, Any]] = []
    for s in scales:
        dk = copy.deepcopy(ni13_deck)
        for a in dk.geometry:
            a.xyz = [round(float(c) * s, 6) for c in a.xyz]
        dk_cfg = configure_tm_deck(dk, basis_label="SZ", correlation="none")
        t0 = time.perf_counter()
        res = run_localized_vb(dk_cfg, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(res, "none")
        ni13_pts.append(
            {
                "scale": s,
                "a0_bohr": round(FCC_NI_A0_BOHR * s, 5),
                "r_nn_bohr": round(FCC_NI_R_NN_BOHR * s, 5),
                "energy_ha": round(e_ha, 8),
                "converged": conv.converged,
                "wall_time_s": wt,
            }
        )

    ni2_pts: List[Dict[str, Any]] = []
    for s in scales:
        r_nn = FCC_NI_R_NN_BOHR * s
        dk_cfg = configure_tm_deck(make_ni2_deck(r_nn_bohr=r_nn, spin_ordering="fm"), basis_label="SZP", correlation="mc_pdft")
        t0 = time.perf_counter()
        res = run_localized_vb(dk_cfg, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_mp, conv, _ = extract_energy_and_conv(res, "mc_pdft")
        ni2_pts.append(
            {
                "scale": s,
                "a0_bohr": round(FCC_NI_A0_BOHR * s, 5),
                "r_nn_bohr": round(r_nn, 5),
                "energy_vb_ha": round(float(res["total_energy"]), 8),
                "energy_mc_pdft_ha": round(e_mp, 8),
                "converged": conv.converged,
                "wall_time_s": wt,
            }
        )

    out = {
        "experimental_a0_298k_bohr": 6.659,
        "experimental_a0_0k_static_bohr": 6.629,
        "ni1_ni12_sz_bare": {
            "points": ni13_pts,
            "parabolic_fit_a0_bohr": fit_parabola_minimum(
                [p["a0_bohr"] for p in ni13_pts], [p["energy_ha"] for p in ni13_pts]
            ),
        },
        "ni2_szp_mc_pdft": {
            "points": ni2_pts,
            "parabolic_fit_vb_a0_bohr": fit_parabola_minimum(
                [p["a0_bohr"] for p in ni2_pts], [p["energy_vb_ha"] for p in ni2_pts]
            ),
            "parabolic_fit_mc_pdft_a0_bohr": fit_parabola_minimum(
                [p["a0_bohr"] for p in ni2_pts], [p["energy_mc_pdft_ha"] for p in ni2_pts]
            ),
        },
        "caveat": (
            "Finite-cluster isotropic scaling differs from periodic bulk equilibrium due to surface-tension "
            "contraction and frozen-spectator repulsion (TM-C2, TM-C5)."
        ),
    }
    extra_cache["lattice_constant_scan"] = out
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return out


def _run_sto6g_vs_sto8g_check(
    iso_cache: Dict[str, Dict[str, Any]],
    extra_cache: Dict[str, Any],
    cache_path: Optional[Path],
    all_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Bound TM-C7 STO-6G Gaussian expansion error vs STO-8G on Ni2 (SZP)."""
    if "sto6g_vs_sto8g_ni2_szp" in extra_cache:
        _log("  [cache] sto6g_vs_sto8g_ni2_szp")
        return extra_cache["sto6g_vs_sto8g_ni2_szp"]

    _log("  [run] STO-6G vs STO-8G sensitivity check on Ni2 (SZP)...")
    res_map: Dict[str, Any] = {}
    for nprim in (6, 8):
        iso = compute_isolated_ni_reference("SZP", "none", iso_cache, sto_ng_primitives=nprim)
        dk = configure_tm_deck(make_ni2_deck(spin_ordering="fm"), basis_label="SZP", correlation="none", sto_ng_primitives=nprim)
        t0 = time.perf_counter()
        st = run_localized_vb(dk, quiet=True)
        wt = round(time.perf_counter() - t0, 3)
        e_ha, conv, _ = extract_energy_and_conv(st, "none")
        e_bind_ev = (2.0 * float(iso["energy_ha"]) - e_ha) * HARTREE_TO_EV
        res_map[f"sto_{nprim}g"] = {
            "ni2_energy_ha": round(e_ha, 8),
            "ni_iso_energy_ha": iso["energy_ha"],
            "binding_energy_ev": round(e_bind_ev, 5),
            "converged": conv.converged,
            "wall_time_s": wt,
        }
    res_map["binding_energy_diff_sto8g_minus_sto6g_ev"] = round(
        res_map["sto_8g"]["binding_energy_ev"] - res_map["sto_6g"]["binding_energy_ev"], 5
    )
    extra_cache["sto6g_vs_sto8g_ni2_szp"] = res_map
    if cache_path is not None:
        save_cache(cache_path, all_cache)
    return res_map


def generate_bulk_ni_showcase(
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
    expt_ref = load_stage_b_benchmark("Bulk_Ni")

    all_cache: Dict[str, Any] = load_cache(cache_path) if use_cache else {}
    iso_cache: Dict[str, Dict[str, Any]] = all_cache.setdefault("iso", {})
    rung_cache: Dict[str, Any] = all_cache.setdefault("rungs", {})
    extra_cache: Dict[str, Any] = all_cache.setdefault("extras", {})
    active_cache_path = cache_path if use_cache else None

    selected_specs = (
        tuple(s for s in BULK_NI_LADDER_SPECS if s[0] in set(rung_ids))
        if rung_ids is not None
        else BULK_NI_LADDER_SPECS
    )
    if not selected_specs:
        raise ValueError(f"No matching Bulk Ni rungs for rung_ids={rung_ids!r}")

    rungs: List[ShowcaseRungRecord] = []
    for spec in selected_specs:
        rungs.append(_run_bulk_rung(base_deck, spec, iso_cache, rung_cache, active_cache_path, all_cache))

    spin_checks: Dict[str, Any] = {}
    priced_loc: Dict[str, Any] = {}
    size_series: List[Dict[str, Any]] = []
    lattice_scan: Dict[str, Any] = {}
    sto_check: Dict[str, Any] = {}
    if include_extras:
        spin_checks = _run_spin_ordering_checks(iso_cache, extra_cache, active_cache_path, all_cache)
        priced_loc = _run_priced_localization_ni2(extra_cache, active_cache_path, all_cache)
        size_series = _run_size_series_sz(base_deck, iso_cache, extra_cache, active_cache_path, all_cache)
        lattice_scan = _run_lattice_scan(base_deck, extra_cache, active_cache_path, all_cache)
        sto_check = _run_sto6g_vs_sto8g_check(iso_cache, extra_cache, active_cache_path, all_cache)

    rungs_by_id = {r.rung_id: r for r in rungs}
    top_rung = (
        rungs_by_id.get("oo_mc_pdft_strict_dzp_mixed")
        or rungs_by_id.get("mc_pdft_dzp_mixed")
        or rungs[-1]
    )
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
            "fast_interactive_companion": "Ni2 SZP FM/AFM (< 10 s local)",
            "what_dropped": [
                "Active Ni 4p/3d polarization (SZ -> DZP_mixed)",
                "Dynamic correlation (MC-PDFT ftPBE, grid=4)",
            ],
        },
        "live_cloud_lane": {
            "status": "gated_on_gcp_or_overnight_memmap",
            "target_task": "Full DZ (390 AOs) and full DZP (429 AOs) Track B memmap single points on Ni1/Ni12",
            "estimated_wall_time_threads1": "45-180 min via Track B memmap (<= 4 GB RSS)",
        },
    }

    total_wall = round(time.perf_counter() - t_wall0, 3)
    dataset = ShowcaseDataset(
        system="Bulk_Ni",
        title="Bulk FCC Nickel (Ni1/Ni12 Embedded Cuboctahedron) Showcase Methodological Ladder",
        canonical_deck=CANONICAL_DECK_REL,
        deck_hash=deck_hash,
        code_version=git_short_sha(),
        generator="tools/generate_bulk_ni_showcase.py",
        provenance={
            "generated_utc": utc_now_iso(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "blas_threads": 1,
            "total_wall_time_s": total_wall,
            "tolerances": dict(TM_SHOWCASE_TOLERANCES),
            "rulings": "Stage A Rulings 1-8 all Option A; Compromises TM-C1 through TM-C7 approved.",
            "embedding_architecture": "exact_backprojected (sto_ng STO-6G, zero heritage phatpsy_scf JSONs)",
            "isolated_ni_references": iso_cache,
            "spin_ordering_fm_vs_afm": spin_checks,
            "priced_localization_ni2_szp": priced_loc,
            "size_series_sz": size_series,
            "lattice_constant_scan": lattice_scan,
            "sto6g_vs_sto8g_ni2_szp": sto_check,
            "compromise_register": approved_tm_compromise_register("Bulk_Ni"),
            "compromise_cards": compromise_cards,
            "notes": [
                "Finite embedded Ni1/Ni12 cuboctahedron (open boundary conditions — not periodic PBC).",
                "MC-PDFT / OO-MC-PDFT and pair-domain PT2 / OO-PT2 are mutually exclusive (Contract C1) and never summed.",
                "Full DZ (390 AOs) and DZP (429 AOs) runs are gated on GCP/overnight Track B memmap (Ruling 5 Option A).",
            ],
        },
        experimental_reference=expt_ref,
        rungs=rungs,
    )
    dataset.write_json(output_path)
    _log(f"Wrote validated Bulk Ni showcase dataset -> {output_path} ({len(rungs)} rungs, {total_wall:.1f}s)")
    return dataset


def _run_bulk_super_cycle_rungs(
    frozen_rungs: Sequence[Mapping[str, Any]],
    iso_cache: Dict[str, Dict[str, Any]],
    *,
    export_state_path: Path = REPO_ROOT / BULK_SC_STATE_REL,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Compute genuine Bulk Ni1/Ni12 super-cycle rungs, export SZ state, and price DeltaE_super."""
    sc_base = CalculationDeck.from_yaml(REPO_ROOT / SUPER_CYCLE_DECK_REL)
    frozen_base = CalculationDeck.from_yaml(REPO_ROOT / CANONICAL_DECK_REL)
    frozen_by_id = {r["rung_id"]: r for r in frozen_rungs}

    sc_cache_path = REPO_ROOT / "build" / "bulk_ni_super_cycle_cache.json"
    sc_cache = load_cache(sc_cache_path)
    frozen_env_e: Dict[str, Optional[float]] = sc_cache.setdefault("frozen_env_e", {})
    cached_rungs: Dict[str, Any] = sc_cache.setdefault("rungs", {})
    cached_pricing: Dict[str, Any] = sc_cache.setdefault("pricing", {})

    # Measure frozen baseline env_core_energy_ha per basis once (for genuine DeltaE_env pricing)
    for basis_label in ("SZ", "SZP_mixed"):
        if basis_label in frozen_env_e:
            _log(f"  [cache] frozen {basis_label} env_core_energy_ha={frozen_env_e[basis_label]}")
            continue
        f_dk = configure_tm_deck(frozen_base, basis_label=basis_label, correlation="none")
        _log(f"  [ref] frozen {basis_label} env_core_energy_ha...")
        f_res = run_localized_vb(f_dk, quiet=True)
        frozen_env_e[basis_label] = (
            float(f_res["embedding_diagnostics"]["env_core_energy_ha"])
            if "env_core_energy_ha" in f_res.get("embedding_diagnostics", {})
            else None
        )
        save_cache(sc_cache_path, sc_cache)

    sc_records: List[Dict[str, Any]] = []
    pricing_rows: List[Dict[str, Any]] = []
    exported_state_info: Dict[str, Any] = sc_cache.get("exported_state_info", {})

    for rung_id, frozen_id, preset_label, basis_label, corr, mismatch_policy, summary in BULK_NI_SUPER_CYCLE_SPECS:
        if rung_id in cached_rungs and rung_id in cached_pricing:
            _log(f"  [cache] {rung_id}")
            sc_records.append(cached_rungs[rung_id])
            pricing_rows.append(cached_pricing[rung_id])
            continue
        dk = configure_tm_deck(sc_base, basis_label=basis_label, correlation=corr, mask_hops=0)
        dk.control.spectator_update = "auto"
        dk.control.super_cycle_basis_mismatch = mismatch_policy
        dk.control.max_super_cycles = 20
        dhash = compute_canonical_deck_hash(dk)
        act_b, spec_b = active_and_spectator_basis(basis_label)
        iso_act = compute_isolated_ni_reference(act_b, corr, iso_cache)

        _log(f"  [super-cycle] {rung_id} ({basis_label}, corr={corr}, mismatch={mismatch_policy})...")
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
        eda = extract_eda_compact(res, dk, system_name=f"Bulk Ni1/Ni12 ({rung_id})")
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

        # Export converged SZ bulk Ni1 state for Ni(100) subsurface Ni5 & CO/Ni(100) seeding
        if rung_id == "sc_l0_strict_1c_sz":
            exported_state_info = export_showcase_spectator_state(
                res,
                dk,
                "Ni1",
                export_state_path,
                site_class="bulk",
                basis_name="SZ",
                crystal_structure="fcc",
                metadata={
                    "source_dataset": "data/showcase/bulk_ni_showcase.json",
                    "source_rung_id": rung_id,
                    "source_deck": SUPER_CYCLE_DECK_REL,
                    "active_atom_id": "Ni1",
                    "spin_ordering": "fm",
                    "outer_cycles": sc_block.get("outer_cycles"),
                    "stop_reason": sc_block.get("stop_reason"),
                    "converged": sc_block.get("converged"),
                },
            )
            _log(
                f"  [export] {BULK_SC_STATE_REL}: "
                f"{exported_state_info['n_alpha']}a / {exported_state_info['n_beta']}b "
                f"= {exported_state_info['total_electrons']}e"
            )

        observables: Dict[str, Any] = {
            "total_energy_ha": round(e_tot, 8),
            "vb_reference_energy_ha": round(e_vb, 8),
            "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
            "isolated_active_ni_energy_ha": round(float(iso_act["energy_ha"]), 8),
            "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
            "full_cluster_virial_ratio": fc_vir,
            "env_core_energy_ha": env_core,
            "lattice_constant_input_bohr": round(FCC_NI_A0_BOHR, 6),
            "r_nn_input_bohr": round(FCC_NI_R_NN_BOHR, 6),
            "spectator_treatment": "super_cycle",
            "frozen_baseline_rung_id": frozen_id,
            "correlation_family": (
                "mc_pdft" if corr in ("mc_pdft", "oo_mc_pdft") else ("pt2" if corr in ("pt2", "oo_pt2") else "none")
            ),
            "super_cycle": sc_block,
            "eda": eda,
        }
        notes = [
            "Non-variational outer fixed-point spectator-atom equivalence super-cycle (Ni2..Ni13 equivalent_to Ni1 via FCC translation); inner VB solve is variational at fixed spectators (R1, R5).",
            "Finite embedded Ni1/Ni12 cuboctahedron (open BC, exact_backprojected, STO-6G; not periodic PBC).",
        ]
        if sc_block.get("basis_projection_used"):
            notes.append(
                f"Opt-in SVD S-projection from active SZP to SZ spectators (R3); min_projection_overlap={sc_block.get('min_projection_overlap')}."
            )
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

        # Price DeltaE_super against matched frozen baseline
        f_rung = frozen_by_id[frozen_id]
        e_frozen = float(f_rung["observables"]["total_energy_ha"])
        de_super_ha = e_tot - e_frozen
        f_env = frozen_env_e.get(basis_label)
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
                "min_projection_overlap": sc_block.get("min_projection_overlap"),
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
        "exported_state": exported_state_info,
        "variational_status": "non_variational_outer_fixed_point",
        "comparisons": pricing_rows,
    }
    return sc_records, pricing, exported_state_info


def _extract_mc_observables(
    res: Mapping[str, Any],
    *,
    corr: str,
    cluster_label: str,
    soc_enabled: bool,
    ni_atom_id: str = "Ni1",
    include_per_atom_mean: bool = False,
) -> Dict[str, Any]:
    """Extract honest, standardized observables for a Stage 4 multi-valence-config CI rung."""
    ssm = res.get("shell_spin_moments") or {}
    if include_per_atom_mean and isinstance(ssm.get("per_atom_mean"), Mapping):
        m_blk = ssm["per_atom_mean"]
    else:
        m_blk = (ssm.get("per_atom") or {}).get(ni_atom_id) or {}
    mu_3d = float(m_blk.get("mu_3d_spin", 0.0))
    mu_cond = float(m_blk.get("mu_cond_spin", 0.0))
    mu_spin_tot = float(m_blk.get("mu_spin_total", mu_3d + mu_cond))
    mu_orb = float(m_blk.get("mu_orbital", 0.0))
    mu_tot = float(m_blk.get("mu_total", mu_spin_tot + mu_orb))

    vcw = res.get("valence_config_weights") or {}
    aw = (vcw.get("per_atom") or {}).get(ni_atom_id) or {}
    d_w = dict(aw.get("d_weights") or {})
    ds_w = dict(aw.get("ds_weights") or {})

    e_vb = float(res["total_energy"])
    e_tot = float(res["mc_pdft"]["energy_ha"]) if corr == "mc_pdft" and isinstance(res.get("mc_pdft"), Mapping) else e_vb
    fc_vir = (
        round(float(res["full_cluster_virial_ratio"]), 6)
        if res.get("full_cluster_virial_ratio") is not None
        else None
    )
    obs: Dict[str, Any] = {
        "total_energy_ha": round(e_tot, 8),
        "vb_reference_energy_ha": round(e_vb, 8),
        "correlation_shift_mha": round((e_tot - e_vb) * HARTREE_TO_MHA, 4),
        "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
        "full_cluster_virial_ratio": fc_vir,
        "cluster_label": cluster_label,
        "lattice_constant_input_bohr": round(FCC_NI_A0_BOHR, 6),
        "r_nn_input_bohr": round(FCC_NI_R_NN_BOHR, 6),
        "correlation_family": "mc_pdft" if corr == "mc_pdft" else "none",
        "spectator_treatment": "multi_config_oh_bath" if "oh_bath" in cluster_label else "all_active_multi_config",
        "orbital_moment_model": str(ssm.get("orbital_moment_model", "absent_no_soc")),
        "total_moment_gate_status": str(ssm.get("total_moment_gate_status", "blocked_on_soc")),
        "partitioning_scheme": str(ssm.get("partitioning_scheme", "core_projected_valence_lowdin")),
        "n_determinants": int(res["n_determinants"]) if res.get("n_determinants") is not None else None,
        "shell_spin_moments": {
            "mu_3d_spin": round(mu_3d, 8),
            "mu_cond_spin": round(mu_cond, 8),
            "mu_spin_total": round(mu_spin_tot, 8),
            "mu_orbital": round(mu_orb, 8),
            "mu_total": round(mu_tot, 8),
            "sum_rule_residual": float(ssm.get("max_sum_rule_residual", 0.0)),
            "n_3d_total": round(float(m_blk.get("n_3d_total", 0.0)), 6) if "n_3d_total" in m_blk else None,
            "n_cond_total": round(float(m_blk.get("n_cond_total", 0.0)), 6) if "n_cond_total" in m_blk else None,
            "n_valence_total": round(float(m_blk.get("n_valence_total", 0.0)), 6) if "n_valence_total" in m_blk else None,
        },
        "valence_config_weights": {
            "weight_definition": str(vcw.get("weight_definition", "orthonormal_lowdin_ci_weights")),
            "provenance_note": str(
                vcw.get(
                    "provenance_note",
                    "orthonormal_lowdin_ci_weights; Jo & Sawatzky d8/d9/d10 weights are model-derived diagnostics, not measured targets",
                )
            ),
            "d_weights": {k: round(float(v), 8) for k, v in sorted(d_w.items())},
            "ds_weights": {k: round(float(v), 8) for k, v in sorted(ds_w.items())},
            "w_d8": round(float(d_w.get("d8", 0.0)), 8),
            "w_d9": round(float(d_w.get("d9", 0.0)), 8),
            "w_d10": round(float(d_w.get("d10", 0.0)), 8),
            "mean_d_occ": round(float(aw.get("mean_d_occ", 0.0)), 6),
            "mean_s_occ": round(float(aw.get("mean_s_occ", 0.0)), 6),
            "weight_sum": round(float(aw.get("weight_sum", 0.0)), 12),
        },
    }
    if soc_enabled and isinstance(res.get("qdpt_soc"), Mapping):
        qs = res["qdpt_soc"]
        obs["qdpt_soc"] = {
            "mode": str(qs["mode"]),
            "n_spin_free_states": int(qs["n_spin_free_states"]),
            "sectors": list(qs["sectors"]),
            "ground_degeneracy": int(qs["ground_degeneracy"]),
            "ground_energy_ha": round(float(qs["ground_energy_ha"]), 8),
            "soc_energy_lowering_ha": round(float(qs["soc_energy_lowering_ha"]), 8),
            "hermiticity_err": float(qs["hermiticity_err"]),
            "mu_spin_so": round(float(qs["mu_spin_so"]), 8),
            "mu_orbital_total": round(float(qs["mu_orbital_total"]), 8),
            "mu_total_so": round(float(qs["mu_total_so"]), 8),
            "levels_cm": list(qs.get("levels_cm", [])[:6]),
        }
        if isinstance(ssm.get("benchmark_gate"), Mapping):
            obs["benchmark_gate"] = dict(ssm["benchmark_gate"])
    if isinstance(res.get("spin_sector_scan"), Mapping):
        scan = res["spin_sector_scan"]
        obs["spin_sector_scan"] = {
            "selection_rule": str(scan.get("selection_rule", "variational_min_energy")),
            "selected_net_spin": int(scan["selected_net_spin"]),
            "candidates": [
                {
                    "net_spin": int(c["net_spin"]),
                    "energy_ha": round(float(c["energy_ha"]), 12),
                    "converged": bool(c["converged"]),
                    "stop_reason": str(c["stop_reason"]),
                    "n_determinants": int(c["n_determinants"]) if c.get("n_determinants") is not None else None,
                }
                for c in scan.get("candidates", [])
            ],
        }
    if isinstance(res.get("entangled_bath"), Mapping):
        obs["entangled_bath"] = dict(res["entangled_bath"])
    sc_blk = extract_super_cycle_block(res)
    if sc_blk:
        obs["super_cycle"] = sc_blk
    return obs


def _run_bulk_multi_config_rungs(
    *,
    export_state_path: Path = REPO_ROOT / BULK_MC_STATE_REL,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute Stage 4 additive multi-valence-config CI, oh_6orb, MC-PDFT, and QDPT-SOC rungs."""
    import json
    from phatpsy.bovb_breathing_leg import measure_ni_bovb_breathing_leg
    from phatpsy.qdpt_soc import (
        NI_BENCHMARK_TOL_MU_B,
        NI_BENCHMARK_TOTAL_MU_B,
        evaluate_atomic_ni_3f_oracle,
    )
    from phatpsy.schema import AtomConfig, ControlConfig
    from phatpsy.spectator_library import build_library_entry_from_state, evaluate_admission_gates
    from phatpsy.valence_config_ci import (
        build_multi_config_ni_vb_specs,
        count_restricted_determinants,
    )

    mc_cache_path = REPO_ROOT / "build" / "bulk_ni_multi_config_cache.json"
    mc_cache = load_cache(mc_cache_path)
    cached_rungs: Dict[str, Any] = mc_cache.setdefault("rungs", {})
    cached_meta: Dict[str, Any] = mc_cache.setdefault("meta", {})

    def _build_ni2_mc_deck(basis: str, *, soc_mode: str, max_cycles: int) -> CalculationDeck:
        half_r = 0.5 * FCC_NI_R_NN_BOHR
        atoms = [
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, -half_r], basis=basis, active=True, spin="up"),
            AtomConfig(id="Ni2", element="Ni", xyz=[0.0, 0.0, +half_r], basis=basis, active=True, spin="up"),
        ]
        specs = build_multi_config_ni_vb_specs(atoms, domain_mode="bond_local", include_cores=False)
        return CalculationDeck(
            title=f"Ni2 CAS(20e,12o) Multi-Config ({basis})",
            geometry=atoms,
            control=ControlConfig(
                method="localized_vb",
                default_basis=basis,
                integral_backend="sto_ng",
                sto_ng_primitives=6,
                core_embedding="exact_backprojected",
                vb_orbital_specs=specs,
                spin_sector_scan=[0, 2, 4],
                optimize_orbitals=True,
                max_cycles=max_cycles,
                convergence=1.0e-5,
                soc_mode=soc_mode,
                soc_nroots=8,
                soc_somf_primitives=4,
            ),
        )

    def _build_ni13_mc_deck(
        *,
        basis_act: str = "SZ",
        basis_spec: str = "SZ",
        spin_sector_scan: Optional[List[int]] = None,
        net_spin: int = 2,
        mc_pdft: bool = False,
        soc_mode: str = "none",
        soc_nroots: int = 12,
        mismatch: str = "error",
    ) -> CalculationDeck:
        dk = CalculationDeck.from_yaml(REPO_ROOT / MULTI_CONFIG_DECK_REL)
        for atom in dk.geometry:
            atom.basis = basis_act if atom.is_active else basis_spec
        dk.control.default_basis = basis_spec
        dk.control.sto_ng_primitives = 6
        dk.control.spectator_update = "auto"
        dk.control.super_cycle_basis_mismatch = mismatch
        dk.control.max_super_cycles = 20
        dk.control.super_cycle_damping = 0.5
        dk.control.super_cycle_diis = True
        dk.control.spin_sector_scan = list(spin_sector_scan) if spin_sector_scan is not None else None
        if spin_sector_scan is None:
            dk.control.target_spin = int(net_spin)
            dk.net_spin = int(net_spin)
        if mc_pdft:
            dk.control.mc_pdft_functional = "ftpbe"
            dk.control.mc_pdft_grid_level = 4
            dk.control.mc_pdft_slab_mode = "s1"
        dk.control.soc_mode = soc_mode
        dk.control.soc_nroots = int(soc_nroots)
        dk.control.soc_somf_primitives = 4
        return dk

    mc_rungs: List[Dict[str, Any]] = []

    def _finalize_mc_rung(
        rung_id: str,
        preset: str,
        basis_lbl: str,
        dk: CalculationDeck,
        res: Mapping[str, Any],
        *,
        corr: str,
        cluster_label: str,
        soc_enabled: bool,
        wt: float,
        summary: str,
        notes: List[str],
        include_per_atom_mean: bool = False,
    ) -> Dict[str, Any]:
        e_tot, conv, drift = extract_energy_and_conv(res, corr)
        sc_blk = extract_super_cycle_block(res)
        if sc_blk and not sc_blk.get("converged", False):
            conv = ConvergenceRecord(
                converged=False,
                stop_reason=str(sc_blk.get("stop_reason") or "max_super_cycles_reached"),
                grad_norm=conv.grad_norm if conv.grad_norm is not None else 0.0,
                iterations=int(sc_blk.get("outer_cycles", conv.iterations)),
            )
        obs = _extract_mc_observables(
            res,
            corr=corr,
            cluster_label=cluster_label,
            soc_enabled=soc_enabled,
            include_per_atom_mean=include_per_atom_mean,
        )
        obs["eda"] = extract_eda_compact(res, dk, system_name=f"Bulk Ni Multi-Config ({rung_id})")
        interp = extract_interpretability(res, dk, drift=drift, spin_ordering="variational")
        rec = ShowcaseRungRecord(
            rung_id=rung_id,
            preset=preset,
            basis=basis_lbl,
            deck_hash=compute_canonical_deck_hash(dk),
            convergence=conv,
            observables=obs,
            interpretability=interp,
            wall_time_s=round(float(wt), 3),
            is_reference=False,
            method_summary=summary,
            notes=notes,
        ).to_dict()
        cached_rungs[rung_id] = rec
        save_cache(mc_cache_path, mc_cache)
        sm = obs["shell_spin_moments"]
        _log(
            f"  [done] {rung_id}: E={e_tot:.6f} Ha, mu_3d={sm['mu_3d_spin']:+.4f}, "
            f"mu_cond={sm['mu_cond_spin']:+.4f}, mu_L={sm['mu_orbital']:+.4f}, "
            f"mu_tot={sm['mu_total']:+.4f}, gate={obs['total_moment_gate_status']}, "
            f"conv={conv.converged} ({conv.stop_reason}), {wt:.1f}s"
        )
        return rec

    # Rung 1: Ni2 CAS(20e,12o) SZ exact-FCI oracle (spin-only)
    if "mc_ni2_cas20_12_sz" in cached_rungs:
        _log("  [cache] mc_ni2_cas20_12_sz")
        mc_rungs.append(cached_rungs["mc_ni2_cas20_12_sz"])
    else:
        dk1 = _build_ni2_mc_deck("SZ", soc_mode="none", max_cycles=30)
        _log("  [mc] mc_ni2_cas20_12_sz (Ni2 CAS(20e,12o), SZ/STO-6G, spin_sector_scan=[0,2,4])...")
        t0 = time.perf_counter()
        r1 = run_localized_vb(dk1, quiet=True)
        mc_rungs.append(
            _finalize_mc_rung(
                "mc_ni2_cas20_12_sz",
                "mc_ni2_cas20_12_sz",
                "SZ",
                dk1,
                r1,
                corr="none",
                cluster_label="ni2_all_active",
                soc_enabled=False,
                wt=time.perf_counter() - t0,
                summary="All-active Ni2 CAS(20e,12o) exact-FCI oracle (SZ/STO-6G, bond_local, spin_sector_scan=[0,2,4], spin-only)",
                notes=[
                    "Exact full-valence CAS(20e,12o) oracle over candidate 2*S_z in {0, 2, 4}; selects variational minimum E(2*S_z).",
                    "Spin-only run (soc_mode='none'): orbital_moment_model='absent_no_soc', total_moment_gate_status='blocked_on_soc'.",
                ],
                include_per_atom_mean=True,
            )
        )

    # Rung 2: Ni2 CAS(20e,12o) DZ exact-FCI oracle + QDPT-SOC
    if "mc_ni2_cas20_12_dz_soc" in cached_rungs:
        _log("  [cache] mc_ni2_cas20_12_dz_soc")
        mc_rungs.append(cached_rungs["mc_ni2_cas20_12_dz_soc"])
    else:
        dk2 = _build_ni2_mc_deck("DZ", soc_mode="qdpt_somf", max_cycles=30)
        _log("  [mc] mc_ni2_cas20_12_dz_soc (Ni2 CAS(20e,12o), DZ/STO-6G, QDPT-SOC)...")
        t0 = time.perf_counter()
        r2 = run_localized_vb(dk2, quiet=True)
        mc_rungs.append(
            _finalize_mc_rung(
                "mc_ni2_cas20_12_dz_soc",
                "mc_ni2_cas20_12_dz_soc",
                "DZ",
                dk2,
                r2,
                corr="none",
                cluster_label="ni2_all_active",
                soc_enabled=True,
                wt=time.perf_counter() - t0,
                summary="All-active Ni2 CAS(20e,12o) exact-FCI oracle + QDPT-SOC (DZ/STO-6G, bond_local, spin_sector_scan=[0,2,4])",
                notes=[
                    "Split 3d/4s DZ basis with first-principles AMFI/SOMF QDPT-SOC (zero empirical tuning).",
                    "Total moment gate evaluated strictly on mu_spin_total + mu_orbital vs fixed 0.61 +/- 0.01 mu_B/atom benchmark.",
                ],
                include_per_atom_mean=True,
            )
        )

    # Rung 3: Embedded FCC Ni1/Ni12 oh_6orb SZ super-cycle (variational spin_sector_scan=[0,2,4], spin-only)
    selected_ni13_spin = cached_meta.get("selected_ni13_spin")
    if "mc_ni1_ni12_oh_bath_sz" in cached_rungs and selected_ni13_spin is not None:
        _log(f"  [cache] mc_ni1_ni12_oh_bath_sz (selected_net_spin={selected_ni13_spin})")
        mc_rungs.append(cached_rungs["mc_ni1_ni12_oh_bath_sz"])
    else:
        dk3 = _build_ni13_mc_deck(spin_sector_scan=[0, 2, 4], soc_mode="none")
        _log("  [mc] mc_ni1_ni12_oh_bath_sz (Ni1/Ni12 oh_6orb SZ/STO-6G, spin_sector_scan=[0,2,4])...")
        t0 = time.perf_counter()
        r3 = run_localized_vb(dk3, quiet=True)
        selected_ni13_spin = int(r3["spin_sector_scan"]["selected_net_spin"])
        cached_meta["selected_ni13_spin"] = selected_ni13_spin
        mc_rungs.append(
            _finalize_mc_rung(
                "mc_ni1_ni12_oh_bath_sz",
                "mc_ni1_ni12_oh_bath_sz",
                "SZ",
                dk3,
                r3,
                corr="none",
                cluster_label="ni1_ni12_oh_bath",
                soc_enabled=False,
                wt=time.perf_counter() - t0,
                summary="Embedded FCC Ni1/Ni12 oh_6orb CAS(20e,12o) super-cycle (SZ/STO-6G, core_smooth_pauli, variational 2*S_z, spin-only)",
                notes=[
                    "6-orbital O_h symmetry-adapted entangled neighbor bath with smooth occupation-weighted Pauli projection, SA-CI, and DMET neutrality.",
                    "Non-variational outer super-cycle fixed point; spin-only run stays absent_no_soc / blocked_on_soc.",
                ],
            )
        )

    # Rung 4: Contract C1 post-VB unrelaxed spin-resolved MC-PDFT (ftPBE, grid 4) atop oh_6orb SZ at 2*S_z*
    if "mc_ni1_ni12_oh_bath_mc_pdft_sz" in cached_rungs:
        _log("  [cache] mc_ni1_ni12_oh_bath_mc_pdft_sz")
        mc_rungs.append(cached_rungs["mc_ni1_ni12_oh_bath_mc_pdft_sz"])
    else:
        dk4 = _build_ni13_mc_deck(net_spin=int(selected_ni13_spin), mc_pdft=True, soc_mode="none")
        _log(f"  [mc] mc_ni1_ni12_oh_bath_mc_pdft_sz (ftPBE grid 4, net_spin={selected_ni13_spin})...")
        t0 = time.perf_counter()
        r4 = run_localized_vb(dk4, quiet=True)
        mc_rungs.append(
            _finalize_mc_rung(
                "mc_ni1_ni12_oh_bath_mc_pdft_sz",
                "mc_ni1_ni12_oh_bath_mc_pdft_sz",
                "SZ",
                dk4,
                r4,
                corr="mc_pdft",
                cluster_label="ni1_ni12_oh_bath",
                soc_enabled=False,
                wt=time.perf_counter() - t0,
                summary=f"Post-VB unrelaxed spin-resolved MC-PDFT ftPBE (grid=4, s1) atop Ni1/Ni12 oh_6orb SZ super-cycle (2*S_z*={selected_ni13_spin})",
                notes=[
                    "Contract C1 (R10 Option A): unrelaxed spin-resolved MC-PDFT evaluated once atop converged VB super-cycle; never summed with PT2.",
                    "Uses the converged neutral oh_6orb active RDMs directly (including mu_bath_ha shift and SA-CI averaging).",
                ],
            )
        )

    # Rung 5: First-principles QDPT-SOC (qdpt_somf) on converged Ni1/Ni12 oh_6orb SZ super-cycle + state export
    exported_mc_state: Dict[str, Any] = cached_meta.get("exported_state", {})
    if "mc_ni1_ni12_oh_bath_soc_sz" in cached_rungs and exported_mc_state and export_state_path.is_file():
        _log("  [cache] mc_ni1_ni12_oh_bath_soc_sz")
        mc_rungs.append(cached_rungs["mc_ni1_ni12_oh_bath_soc_sz"])
    else:
        dk5 = _build_ni13_mc_deck(net_spin=int(selected_ni13_spin), soc_mode="qdpt_somf", soc_nroots=12)
        _log(f"  [mc] mc_ni1_ni12_oh_bath_soc_sz (QDPT-SOC qdpt_somf, net_spin={selected_ni13_spin})...")
        t0 = time.perf_counter()
        r5 = run_localized_vb(dk5, quiet=True)
        wt5 = time.perf_counter() - t0
        rec5 = _finalize_mc_rung(
            "mc_ni1_ni12_oh_bath_soc_sz",
            "mc_ni1_ni12_oh_bath_soc_sz",
            "SZ",
            dk5,
            r5,
            corr="none",
            cluster_label="ni1_ni12_oh_bath",
            soc_enabled=True,
            wt=wt5,
            summary=f"Embedded FCC Ni1/Ni12 oh_6orb SZ super-cycle + first-principles QDPT-SOC (qdpt_somf, 2*S_z*={selected_ni13_spin})",
            notes=[
                "Only embedded rung where total_moment_gate_status='evaluated' against fixed 0.61 +/- 0.01 mu_B/atom benchmark (zero tuning).",
                "Exports converged lossless v2 embedded Ni1 state with valence_config_weights and QDPT-SOC provenance.",
            ],
        )
        mc_rungs.append(rec5)

        adm = evaluate_admission_gates(r5, "Ni1", deck=dk5)
        entry = build_library_entry_from_state(
            r5,
            "Ni1",
            site_class="bulk",
            deck=dk5,
            crystal_structure="fcc",
            enforce_admission=False,
            metadata={
                "source_dataset": "data/showcase/bulk_ni_showcase.json",
                "source_rung_id": "mc_ni1_ni12_oh_bath_soc_sz",
                "source_deck": MULTI_CONFIG_DECK_REL,
                "active_atom_id": "Ni1",
                "selected_net_spin": int(selected_ni13_spin),
            },
        )
        export_state_path.parent.mkdir(parents=True, exist_ok=True)
        export_state_path.write_text(json.dumps(entry.to_dict(), indent=2) + "\n", encoding="utf-8")
        exported_mc_state = {
            "path": BULK_MC_STATE_REL,
            "schema_version": entry.schema_version,
            "content_hash": entry.provenance.get("content_hash"),
            "basis_hash": (entry.provenance.get("basis") or {}).get("basis_hash"),
            "net_spin": float(entry.net_spin),
            "total_electrons": float(entry.electronic_charge),
            "admission_admitted": bool(adm.admitted),
            "admission_tier": str(adm.tier),
            "admission_reasons": list(adm.reasons),
        }
        cached_meta["exported_state"] = exported_mc_state
        save_cache(mc_cache_path, mc_cache)
        _log(
            f"  [export] {BULK_MC_STATE_REL}: net_spin={entry.net_spin:+.6f}, "
            f"admitted={adm.admitted} (tier={adm.tier})"
        )

    # Diagnostics & external oracles (computed once, cached)
    if "diagnostics" in cached_meta:
        diag = cached_meta["diagnostics"]
    else:
        _log("  [diag] Computing BOVB breathing-leg (SZ, DZ), NIST Ni 3F oracle (SZ, DZ), and Ni4 guardrail counts...")
        bovb_sz = measure_ni_bovb_breathing_leg(basis="SZ", system="ni_atom", n_prim=6)
        bovb_dz = measure_ni_bovb_breathing_leg(basis="DZ", system="ni_atom", n_prim=6)
        ni3f_sz = evaluate_atomic_ni_3f_oracle(basis_name="SZ", mode="qdpt_somf", n_prim_1e=6, n_prim_2e=4)
        ni3f_dz = evaluate_atomic_ni_3f_oracle(basis_name="DZ", mode="qdpt_somf", n_prim_1e=6, n_prim_2e=4)
        # Drop nested heavy soc_result payloads for compact showcase JSON
        ni3f_sz.pop("soc_result", None)
        ni3f_dz.pop("soc_result", None)

        # Ni4 restricted-config determinant count guardrail comparison vs CAS(40e, 24o)
        orb_atom_ni4 = [ia for ia in range(4) for _ in range(6)]
        orb_shell_ni4 = ["d", "d", "d", "d", "d", "s"] * 4
        ni4_dets_h2_q1 = count_restricted_determinants(
            24, (20, 20), orb_atom_ni4, orb_shell_ni4, 4,
            nominal_active_electrons=[10, 10, 10, 10],
            max_charge_transfer=1, max_d_holes=2, is_3d_metal=[True] * 4,
        )
        ni4_dets_h1_q0 = count_restricted_determinants(
            24, (20, 20), orb_atom_ni4, orb_shell_ni4, 4,
            nominal_active_electrons=[10, 10, 10, 10],
            max_charge_transfer=0, max_d_holes=1, is_3d_metal=[True] * 4,
        )
        diag = {
            "bovb_breathing_leg": {"SZ": bovb_sz, "DZ": bovb_dz},
            "nist_ni_3f_oracle": {"SZ": ni3f_sz, "DZ": ni3f_dz},
            "restricted_config_ni4_guardrail": {
                "full_cas_40_24_dets_2sz0": 112996225,
                "guardrail_limit": 1000000,
                "restricted_h2_q1_2sz0_dets": int(ni4_dets_h2_q1),
                "restricted_h1_q0_2sz0_dets": int(ni4_dets_h1_q0),
                "exceeds_guardrail_for_h2_q1": bool(ni4_dets_h2_q1 > 1000000),
            },
        }
        cached_meta["diagnostics"] = diag
        save_cache(mc_cache_path, mc_cache)

    mc_prov: Dict[str, Any] = {
        "companion_deck": MULTI_CONFIG_DECK_REL,
        "exported_state": exported_mc_state,
        "benchmark_contract": {
            "total_mu_b": float(NI_BENCHMARK_TOTAL_MU_B),
            "tol_mu_b": float(NI_BENCHMARK_TOL_MU_B),
            "reported_components": {
                "mu_3d_spin": 0.656,
                "mu_orbital": 0.055,
                "mu_cond_spin": -0.105,
                "note": "Reported separately; acceptance gate applies strictly to total sum 0.61 +/- 0.01 mu_B/atom on QDPT-SOC rungs only.",
            },
            "jo_sawatzky_status": "model_derived_diagnostic_only_never_calibration_target",
        },
        "stretch_rung_dz_mixed": {
            "status": "deferred_to_overnight_or_gcp",
            "note": "Full DZ_mixed (DZ active Ni1 / SZ spectators) oh_6orb super-cycle with QDPT-SOC is deferred to overnight/GCP compute; SZ oh_6orb and DZ Ni2 exact-FCI oracle are included directly.",
        },
        "bovb_breathing_leg": diag["bovb_breathing_leg"],
        "nist_ni_3f_oracle": diag["nist_ni_3f_oracle"],
        "restricted_config_ni4_guardrail": diag["restricted_config_ni4_guardrail"],
        "honest_gap_disclosure": (
            "All Stage 4 multi-valence-config CI rungs are pure first-principles predictions with zero "
            "empirical tuning toward 0.61 +/- 0.01 mu_B/atom. Finite-cluster open boundary conditions "
            "(Ni1/Ni12 cuboctahedron, 12 NN spectators; Ni2 dimer), minimal SZ basis on the embedded "
            "oh_6orb super-cycle (zero 3d radial breathing vs -1.827 eV d9s1-d8s2 breathing shift at DZ), "
            "and discrete 2*S_z quantization on small finite clusters leave a measurable gap relative to "
            "the periodic itinerant FCC bulk saturation moment."
        ),
        "where_ran": build_where_ran_block(sum(float(r["wall_time_s"]) for r in mc_rungs)),
    }
    return mc_rungs, mc_prov


def update_bulk_ni_multi_config(output_path: Path = DEFAULT_OUTPUT) -> Dict[str, Any]:
    """Preserve all frozen baseline (0..9) and single-config super-cycle (10..12) rungs
    untouched and append Stage 4 multi-valence-config CI rungs (13+)."""
    import json

    t0 = time.perf_counter()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    base_rungs = [r for r in data["rungs"] if not r["rung_id"].startswith("mc_ni")]
    mc_rungs, mc_prov = _run_bulk_multi_config_rungs()
    data["rungs"] = base_rungs + mc_rungs
    mc_prov["where_ran"] = build_where_ran_block(round(time.perf_counter() - t0, 3))
    data.setdefault("provenance", {})["multi_valence_config_ci"] = mc_prov
    data["code_version"] = git_short_sha()
    assert_valid_showcase_dataset(data)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Updated {output_path} with {len(mc_rungs)} multi-config rungs "
        f"({len(base_rungs)} preserved + {len(mc_rungs)} appended = {len(data['rungs'])} total)."
    )
    return data


def update_bulk_ni_super_cycle(output_path: Path = DEFAULT_OUTPUT) -> Dict[str, Any]:
    """Preserve frozen baseline rungs 0..9 and append computed Bulk Ni super-cycle rungs."""
    import json

    t0 = time.perf_counter()
    data = json.loads(output_path.read_text(encoding="utf-8"))
    frozen_rungs = [r for r in data["rungs"] if not r["rung_id"].startswith("sc_")]
    for r in frozen_rungs:
        r["observables"]["spectator_treatment"] = "frozen_baseline"

    iso_cache: Dict[str, Dict[str, Any]] = data.setdefault("provenance", {}).setdefault("isolated_ni_references", {})
    sc_rungs, sc_pricing, _ = _run_bulk_super_cycle_rungs(frozen_rungs, iso_cache)
    data["rungs"] = frozen_rungs + sc_rungs
    prov = data["provenance"]
    prov["super_cycle_pricing"] = sc_pricing
    prov["compromise_register"] = approved_tm_compromise_register("Bulk_Ni")
    prov["where_ran"] = build_where_ran_block(round(time.perf_counter() - t0, 3))
    data["code_version"] = git_short_sha()
    assert_valid_showcase_dataset(data)
    output_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _log(f"Updated {output_path} with {len(sc_rungs)} super-cycle rungs ({len(data['rungs'])} total).")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TM Stage C Bulk Ni showcase dataset (schema 1.0).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path.")
    parser.add_argument("--rungs", nargs="+", default=None, help="Optional subset of rung_ids to run.")
    parser.add_argument("--no-extras", action="store_true", help="Skip companion provenance analyses.")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="Incremental cache JSON path.")
    parser.add_argument(
        "--update-super-cycle",
        action="store_true",
        help="Preserve existing frozen baseline rungs 0..9 and append/refresh super-cycle rungs + ΔE_super.",
    )
    parser.add_argument(
        "--update-multi-config",
        action="store_true",
        help="Preserve frozen baseline (0..9) and super-cycle (10..12) rungs and append Stage 4 multi-config CI rungs.",
    )
    args = parser.parse_args(argv)

    if args.update_multi_config:
        update_bulk_ni_multi_config(output_path=args.output)
        return 0
    if args.update_super_cycle:
        update_bulk_ni_super_cycle(output_path=args.output)
        return 0

    generate_bulk_ni_showcase(
        output_path=args.output,
        rung_ids=args.rungs,
        include_extras=not args.no_extras,
        use_cache=not args.no_cache,
        cache_path=args.cache,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
