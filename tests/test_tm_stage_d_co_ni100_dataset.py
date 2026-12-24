"""Stage D PR3 tests: CO/Ni(100) unified showcase dataset (schema 1.0)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import GUARD_STOP_REASONS, validate_showcase_dataset
from phatpsy.vb_driver import run_localized_vb
from tools._tm_showcase_common import (
    TM_SHOWCASE_TOLERANCES,
    configure_tm_deck,
    extract_energy_and_conv,
)
from tools.generate_co_ni100_showcase import (
    SITES,
    SITE_DECK_RELS,
    make_co_ni1_deck,
    make_gas_co_deck,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CO_NI100_PATH = REPO_ROOT / "data" / "showcase" / "co_ni100_showcase.json"

EXPECTED_NI4_SHARED_PREFIXES = (
    "lvb_sz",
    "mc_pdft_sz",
    "oo_mc_pdft_strict_sz",
    "oo_mc_pdft_1hop_sz",
    "pt2_sz",
    "lvb_szp_mixed",
    "mc_pdft_szp_mixed",
    "pt2_szp_mixed",
)

EXPECTED_NI1_NI8_RUNGS = (
    "co_ni1_ni8_lvb_sz",
    "co_ni1_ni8_lvb_szp_mixed",
    "co_ni1_ni8_mc_pdft_szp_mixed",
    "co_ni1_ni8_pt2_szp_mixed",
    "co_ni1_ni8_oo_pt2_szp_mixed",
    "co_ni1_ni8_lvb_dzp_mixed",
    "co_ni1_ni8_mc_pdft_dzp_mixed",
    "co_ni1_ni8_oo_mc_pdft_strict_dzp_mixed",
    "co_ni1_ni8_pt2_dzp_mixed",
    "co_ni1_ni8_oo_pt2_dzp_mixed",
)

EXPECTED_TM_COMPROMISES = ("TM-C1", "TM-C2", "TM-C3", "TM-C4", "TM-C5", "TM-C6", "TM-C7")


def test_co_ni100_showcase_dataset_schema_ladder_and_invariants() -> None:
    assert CO_NI100_PATH.is_file(), f"Missing CO/Ni(100) showcase dataset: {CO_NI100_PATH}"
    data = json.loads(CO_NI100_PATH.read_text(encoding="utf-8"))
    assert data["system"] == "CO_on_Ni100"

    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in CO_on_Ni100: {errors}"

    # Canonical top deck hash and all 3 site deck hashes match committed YAMLs
    top_deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
    assert data["deck_hash"] == compute_canonical_deck_hash(top_deck)

    prov = data["provenance"]
    for site in SITES:
        sd_entry = prov["canonical_site_decks"][site]
        dk = CalculationDeck.from_yaml(REPO_ROOT / SITE_DECK_RELS[site])
        assert sd_entry["path"] == SITE_DECK_RELS[site]
        assert sd_entry["deck_hash"] == compute_canonical_deck_hash(dk)

    # All 34 rungs present (8 shared multi-site levels x 3 sites + 10 CO/Ni1/Ni8 rungs)
    rungs = {r["rung_id"]: r for r in data["rungs"]}
    expected_rungs = [f"{p}_{s}" for s in SITES for p in EXPECTED_NI4_SHARED_PREFIXES] + list(EXPECTED_NI1_NI8_RUNGS)
    for rid in expected_rungs:
        assert rid in rungs, f"Missing rung {rid}"
        r = rungs[rid]
        assert r["is_reference"] is False
        obs = r["observables"]
        assert obs["correlation_family"] in {"none", "mc_pdft", "pt2"}
        assert "e_ads_kcal_mol" in obs and "e_ads_ev" in obs
        assert "d_min_ni_c_bohr" in obs["geometry"] and "d_c_o_bohr" in obs["geometry"]
        assert "bo_c_o" in obs["mayer_bond_orders"] and "sum_bo_ni_c" in obs["mayer_bond_orders"]

        # PR #84 EDA sum-rule invariant
        eda = obs["eda"]
        assert eda["sum_rule_passed"] is True
        assert eda["sum_rule_residual_ha"] <= 1.0e-8

        # R5 guard-label invariant
        conv = r["convergence"]
        if conv["stop_reason"].strip().lower() in GUARD_STOP_REASONS:
            assert conv["converged"] is False
            assert conv["grad_norm"] is not None

    # Contract C1: MC-PDFT and PT2 are distinct channels and never summed
    for site in SITES:
        assert (
            rungs[f"mc_pdft_sz_{site}"]["observables"]["total_energy_ha"]
            != rungs[f"pt2_sz_{site}"]["observables"]["total_energy_ha"]
        )
        assert (
            rungs[f"mc_pdft_szp_mixed_{site}"]["observables"]["total_energy_ha"]
            != rungs[f"pt2_szp_mixed_{site}"]["observables"]["total_energy_ha"]
        )
        assert rungs[f"oo_mc_pdft_1hop_sz_{site}"]["interpretability"]["mask_hops"] == 1
        assert "tail_weights" in rungs[f"oo_mc_pdft_1hop_sz_{site}"]["interpretability"]

    assert (
        rungs["co_ni1_ni8_mc_pdft_dzp_mixed"]["observables"]["total_energy_ha"]
        != rungs["co_ni1_ni8_pt2_dzp_mixed"]["observables"]["total_energy_ha"]
    )

    # Approved TM-C1..TM-C7 compromise register & DZ cloud-gated card
    comp_map = {c["id"]: c for c in prov["compromise_register"]}
    for cid in EXPECTED_TM_COMPROMISES:
        assert cid in comp_map, f"Missing compromise {cid}"
        assert comp_map[cid]["status"] == "approved"
    assert prov["compromise_cards"]["live_cloud_lane"]["status"] == "gated_on_gcp_or_overnight_memmap"


def test_co_ni100_site_coexistence_correction_honest_delta_e_and_heat_definitions() -> None:
    data = json.loads(CO_NI100_PATH.read_text(encoding="utf-8"))
    prov = data["provenance"]
    expt = data["experimental_reference"]

    # Stage D correction: atop + bridge coexist (bridge low-T, atop c(2x2) theta=0.50); hollow not assumed populated
    sites_ref = expt["values"]["sites"]
    assert sites_ref["atop"]["coexists_at_low_t"] is True
    assert sites_ref["bridge"]["coexists_at_low_t"] is True
    assert sites_ref["hollow"]["assumed_populated"] is False
    assert "coexist" in prov["site_coexistence_correction"]["summary"].lower()
    assert "c(2x2)" in prov["site_coexistence_correction"]["summary"].lower()
    assert "0.50" in prov["site_coexistence_correction"]["summary"]

    # Explicit theta/T and differential vs integral heat definitions
    tdefs = prov["thermochemical_definitions"]
    for key in (
        "coverage_theta_ml",
        "temperature_t_k",
        "differential_heat_q_diff",
        "integral_heat_q_int",
        "electronic_vs_calorimetric_relation",
    ):
        assert key in tdefs and tdefs[key]
    assert "integral" in expt["observables"]["adsorption_energy_kcal_mol"]["definition"].lower()
    assert "differential" in expt["observables"]["adsorption_energy_kcal_mol"]["definition"].lower()

    # Honest multi-site summary across all 8 shared levels
    ms = prov["multi_site_summary"]
    levels = {row["level"]: row for row in ms["levels"]}
    assert set(levels.keys()) == set(EXPECTED_NI4_SHARED_PREFIXES)
    for lvl, row in levels.items():
        ea = row["e_ads_kcal_mol"]
        de = row["delta_e_vs_top_kcal_mol"]
        assert de["top"] == 0.0
        assert de["bridge"] == pytest.approx(ea["bridge"] - ea["top"], abs=0.01)
        assert de["hollow"] == pytest.approx(ea["hollow"] - ea["top"], abs=0.01)
        expected_low = min(("top", "bridge", "hollow"), key=lambda s: ea[s])
        assert row["lowest_energy_site"] == expected_low


def test_co_ni100_blyholder_priced_localization_and_vibrational_redshift() -> None:
    data = json.loads(CO_NI100_PATH.read_text(encoding="utf-8"))
    prov = data["provenance"]

    # Blyholder decomposition (CO/Ni1/Ni8, SZP_mixed & DZP_mixed): strictly variational nested chain
    bly = prov["blyholder_decomposition"]
    order = ("r0_no_ct", "r1_co_to_ni_donation", "r2_plaquette_act", "r2_full_pi", "delocalized")
    for bl in ("SZP_mixed", "DZP_mixed"):
        assert bl in bly
        regs = bly[bl]["regimes"]
        assert set(regs.keys()) == set(order)
        for prev_k, next_k in zip(order[:-1], order[1:]):
            assert regs[prev_k]["energy_ha"] >= regs[next_k]["energy_ha"] - 1.0e-4, (
                f"Variational violation in {bl} Blyholder: {prev_k} ({regs[prev_k]['energy_ha']}) < {next_k} ({regs[next_k]['energy_ha']})"
            )
        assert regs["delocalized"]["localization_price_vs_oo_cas_mha"] == 0.0
        assert bly[bl]["delta_e_ct_total_ev"] < 0.0
        assert 0.5 < bly[bl]["pi_backbonding_share"] <= 1.0

    # Priced localization on CO/Ni4/Ni9 (SZ, atop): strictly variational
    pl = prov["priced_localization_co_ni4_ni9_sz"]["entries"]
    assert set(pl.keys()) == {"strict_fragment", "plaquette_local", "delocalized"}
    assert pl["strict_fragment"]["energy_ha"] >= pl["plaquette_local"]["energy_ha"] - 1.0e-4
    assert pl["plaquette_local"]["energy_ha"] >= pl["delocalized"]["energy_ha"] - 1.0e-4
    assert pl["delocalized"]["localization_price_mha"] == 0.0

    # Multi-site geometry optimizations & monotonic coordination C-O redshift on CO/Ni4/Ni9 (SZ)
    opts_ni4 = prov["multi_site_geometry_optimizations"]["co_ni4_ni9_sz"]
    w_top = opts_ni4["top"]["omega_co_cm"]
    w_brg = opts_ni4["bridge"]["omega_co_cm"]
    w_hol = opts_ni4["hollow"]["omega_co_cm"]
    assert w_top > w_brg > w_hol > 0.0

    rungs = {r["rung_id"]: r for r in data["rungs"]}
    for site in SITES:
        assert rungs[f"lvb_sz_{site}"]["observables"]["delta_omega_co_cm"] < 0.0
    assert rungs["co_ni1_ni8_lvb_dzp_mixed"]["observables"]["delta_omega_co_cm"] < 0.0
    assert rungs["co_ni1_ni8_mc_pdft_dzp_mixed"]["observables"]["delta_omega_co_cm"] < 0.0

    # Size series (SZ)
    clusters = [e["cluster"] for e in prov["size_series_sz"]]
    assert clusters == ["CO_Ni1", "CO_Ni1_Ni8", "CO_Ni4_Ni9_top"]


def test_tm_stage_d_contract_c1_and_gas_co_smoke_regeneration() -> None:
    """Verify Contract C1 guard on CO/Ni(100) deck and deterministic cross-BLAS Gas CO SZ reproduction."""
    top_deck = CalculationDeck.from_yaml(REPO_ROOT / SITE_DECK_RELS["top"])
    with pytest.raises(ValueError, match="mask_hops=1 with OO-PT2 is forbidden"):
        configure_tm_deck(top_deck, basis_label="SZ", correlation="oo_pt2", mask_hops=1)

    data = json.loads(CO_NI100_PATH.read_text(encoding="utf-8"))
    gas_sz = data["provenance"]["gas_co_references"]["SZ"]
    r_eq = float(gas_sz["r_e_bohr"])

    # Closed-shell Gas CO (1Sigma+) is strictly degeneracy-free and cross-BLAS invariant
    for corr in ("none", "mc_pdft", "pt2"):
        dk = configure_tm_deck(make_gas_co_deck(r_eq), basis_label="SZ", correlation=corr, convergence=1.0e-7, max_cycles=300)
        res = run_localized_vb(dk, quiet=True)
        e_ha, conv, _ = extract_energy_and_conv(res, corr)
        assert conv.converged is True
        assert abs(e_ha - gas_sz["energies"][corr]["energy_ha"]) <= TM_SHOWCASE_TOLERANCES["energy_ha"]

    # Fast CO/Ni1 SZ convergence & virial sanity check
    dk_ni1 = configure_tm_deck(make_co_ni1_deck(3.307, 2.173), basis_label="SZ", correlation="none", convergence=1.0e-5, max_cycles=400)
    res_ni1 = run_localized_vb(dk_ni1, quiet=True)
    _, conv_ni1, _ = extract_energy_and_conv(res_ni1, "none")
    assert conv_ni1.converged is True
    assert abs(float(res_ni1["virial_ratio"]) - 2.0) <= 0.05
