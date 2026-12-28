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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

CANONICAL_DECK_REL = "examples/Ni13_bulk_localized_vb.yaml"
SUPER_CYCLE_DECK_REL = "examples/Ni13_bulk_super_cycle_localized_vb.yaml"
BULK_SC_STATE_REL = "data/showcase/states/ni_bulk_super_cycle_sz.json"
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
            ni1_env = extract_active_atom_env_from_result(res, dk, "Ni1", basis_name="SZ")
            exported_state_info = save_embedded_atom_state_json(
                ni1_env,
                export_state_path,
                element="Ni",
                atomic_number=28,
                basis_name="SZ",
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
    args = parser.parse_args(argv)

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
