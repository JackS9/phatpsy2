"""Stage C PR2 tests: Bulk Ni and Clean Ni(100) unified showcase datasets (schema 1.0)."""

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
    make_ni2_deck,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BULK_NI_PATH = REPO_ROOT / "data" / "showcase" / "bulk_ni_showcase.json"
NI100_SLAB_PATH = REPO_ROOT / "data" / "showcase" / "ni100_slab_showcase.json"

EXPECTED_BULK_RUNGS = (
    "l0_strict_1c_sz",
    "lvb_szp_mixed",
    "lvb_dzp_mixed",
    "mc_pdft_szp_mixed",
    "oo_mc_pdft_strict_szp_mixed",
    "pt2_szp_mixed",
    "oo_pt2_szp_mixed",
    "mc_pdft_dzp_mixed",
    "oo_mc_pdft_strict_dzp_mixed",
    "pt2_dzp_mixed",
)

EXPECTED_NI100_RUNGS = (
    "l0_strict_1c_sz",
    "lvb_bond_local_sz",
    "oo_cas_sz",
    "lvb_szp_mixed",
    "mc_pdft_sz",
    "oo_mc_pdft_strict_sz",
    "oo_mc_pdft_1hop_sz",
    "pt2_sz",
    "oo_pt2_sz",
    "mc_pdft_szp_mixed",
    "pt2_szp_mixed",
    "lvb_dzp_mixed",
)

EXPECTED_TM_COMPROMISES = ("TM-C1", "TM-C2", "TM-C3", "TM-C4", "TM-C5", "TM-C6", "TM-C7")


def _assert_common_tm_invariants(data: dict, expected_rungs: tuple[str, ...]) -> dict[str, dict]:
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in {data.get('system')}: {errors}"

    deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
    assert data["deck_hash"] == compute_canonical_deck_hash(deck)

    rungs = {r["rung_id"]: r for r in data["rungs"]}
    for rid in expected_rungs:
        assert rid in rungs, f"Missing rung {rid} in {data['system']}"
        r = rungs[rid]
        assert r["is_reference"] is False
        obs = r["observables"]
        assert obs["correlation_family"] in {"none", "mc_pdft", "pt2"}
        eda = obs["eda"]
        assert eda["sum_rule_passed"] is True
        assert eda["sum_rule_residual_ha"] <= 1.0e-8

        # R5 guard-label invariant
        conv = r["convergence"]
        if conv["stop_reason"].strip().lower() in GUARD_STOP_REASONS:
            assert conv["converged"] is False
            assert conv["grad_norm"] is not None

    prov = data["provenance"]
    comp_map = {c["id"]: c for c in prov["compromise_register"]}
    for cid in EXPECTED_TM_COMPROMISES:
        assert cid in comp_map, f"Missing compromise {cid}"
        assert comp_map[cid]["status"] == "approved"

    cards = prov["compromise_cards"]
    assert cards["live_cloud_lane"]["status"] == "gated_on_gcp_or_overnight_memmap"
    return rungs


def test_bulk_ni_showcase_dataset_schema_ladder_and_invariants() -> None:
    assert BULK_NI_PATH.is_file(), f"Missing Bulk Ni showcase dataset: {BULK_NI_PATH}"
    data = json.loads(BULK_NI_PATH.read_text(encoding="utf-8"))
    assert data["system"] == "Bulk_Ni"
    rungs = _assert_common_tm_invariants(data, EXPECTED_BULK_RUNGS)

    # Stage B experimental reference present
    expt_obs = data["experimental_reference"]["observables"]
    assert expt_obs["lattice_constant_bohr"]["value"] == 6.659
    assert expt_obs["cohesive_energy_ev_atom"]["value"] == 4.44
    assert expt_obs["magnetic_moment_bohr_magneton"]["value"] == 0.616

    # Contract C1: MC-PDFT and PT2 are distinct channels and never summed
    assert rungs["mc_pdft_szp_mixed"]["observables"]["total_energy_ha"] != rungs["pt2_szp_mixed"]["observables"]["total_energy_ha"]
    assert rungs["mc_pdft_dzp_mixed"]["observables"]["total_energy_ha"] != rungs["pt2_dzp_mixed"]["observables"]["total_energy_ha"]

    prov = data["provenance"]

    # FM vs AFM checks (Ni2 CAS(4,4) 36 dets + Ni4/Ni9 CAS(8,8) 4,900 dets)
    spin = prov["spin_ordering_fm_vs_afm"]
    assert spin["ni2_szp_cas44"]["none"]["fm"]["n_determinants"] == 1
    assert spin["ni2_szp_cas44"]["none"]["afm"]["n_determinants"] == 36
    assert spin["ni4_ni9_sz_cas88"]["fm"]["n_determinants"] == 1
    assert spin["ni4_ni9_sz_cas88"]["afm"]["n_determinants"] == 4900
    assert "0.616" in spin["magnetic_moment_honesty_note"]

    # Priced localization on Ni2 (SZP)
    pl = prov["priced_localization_ni2_szp"]["entries"]
    assert set(pl.keys()) == {"strict_1c", "bond_local", "delocalized"}
    assert pl["delocalized"]["localization_price_vb_mha"] == 0.0
    assert pl["strict_1c"]["localization_price_vb_mha"] >= -1.0e-3

    # Size series (SZ)
    sz_clusters = [e["cluster"] for e in prov["size_series_sz"]]
    assert sz_clusters == ["Ni1_isolated", "Ni2", "Ni5_1978", "Ni1_Ni12_bulk"]

    # 1D isotropic lattice scan
    lscan = prov["lattice_constant_scan"]
    assert len(lscan["ni1_ni12_sz_bare"]["points"]) == 5
    assert len(lscan["ni2_szp_mc_pdft"]["points"]) == 5
    assert lscan["experimental_a0_298k_bohr"] == 6.659

    # STO-6G vs STO-8G bound (TM-C7)
    sto = prov["sto6g_vs_sto8g_ni2_szp"]
    assert "sto_6g" in sto and "sto_8g" in sto


def test_ni100_slab_showcase_dataset_schema_ladder_and_invariants() -> None:
    assert NI100_SLAB_PATH.is_file(), f"Missing Ni(100) showcase dataset: {NI100_SLAB_PATH}"
    data = json.loads(NI100_SLAB_PATH.read_text(encoding="utf-8"))
    assert data["system"] == "Ni100_Slab"
    rungs = _assert_common_tm_invariants(data, EXPECTED_NI100_RUNGS)

    # Stage B experimental reference present
    expt_obs = data["experimental_reference"]["observables"]
    assert expt_obs["surface_energy_100_j_m2"]["value"] == 2.45
    assert expt_obs["work_function_ev"]["value"] == 5.22
    assert expt_obs["interlayer_relaxation_d12_percent"]["value"] == -1.0

    # Contract C1: MC-PDFT and PT2 never summed
    assert rungs["mc_pdft_sz"]["observables"]["total_energy_ha"] != rungs["pt2_sz"]["observables"]["total_energy_ha"]
    assert rungs["mc_pdft_szp_mixed"]["observables"]["total_energy_ha"] != rungs["pt2_szp_mixed"]["observables"]["total_energy_ha"]

    # Priced localization + 1-hop tail weights
    prov = data["provenance"]
    pl = prov["priced_localization_ni4_ni9_sz"]
    assert pl["reference_rung"] == "oo_cas_sz"
    assert pl["strict_1c_price_mha"] >= pl["bond_local_price_mha"] - 1.0e-3
    assert rungs["oo_mc_pdft_1hop_sz"]["interpretability"]["mask_hops"] == 1
    assert "tail_weights" in rungs["oo_mc_pdft_1hop_sz"]["interpretability"]

    # FM vs AFM on Ni4/Ni9 (SZ, 4,900 dets) and Ni2 (SZP)
    spin = prov["spin_ordering_fm_vs_afm"]
    assert spin["ni4_ni9_sz_cas88"]["none"]["fm"]["n_determinants"] == 1
    assert spin["ni4_ni9_sz_cas88"]["none"]["afm"]["n_determinants"] == 4900
    assert spin["ni2_szp_cas44"]["afm"]["n_determinants"] == 36

    # Size series (SZ)
    sz_clusters = [e["cluster"] for e in prov["size_series_sz"]]
    assert sz_clusters == ["Ni1_isolated", "Ni2", "Ni5_1978", "Ni4_Ni9_100"]

    # 1D top-layer z-relaxation scan
    zscan = prov["top_layer_z_relaxation_scan_sz"]
    assert len(zscan["points"]) == 5
    assert zscan["experimental_delta_d12_percent"] == -1.0

    # Vertical cluster IP explicitly distinguished from periodic work function
    ip = prov["vertical_cluster_ip_sz"]
    assert ip["vertical_cluster_ip_vb_ev"] > 0.0
    assert ip["vertical_cluster_ip_mc_pdft_ev"] > 0.0
    assert "NOT equal" in ip["finite_cluster_caveat"]


def test_tm_stage_c_contract_c1_and_helper_guards() -> None:
    ni13 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "Ni13_bulk_localized_vb.yaml")
    mixed = configure_tm_deck(ni13, basis_label="DZP_mixed", correlation="none")
    for atom in mixed.geometry:
        assert atom.basis == ("DZP" if atom.is_active else "SZ")

    with pytest.raises(ValueError, match="mask_hops=1 with OO-PT2 is forbidden"):
        configure_tm_deck(ni13, basis_label="SZ", correlation="oo_pt2", mask_hops=1)

    # R5 guard-label enforcement: even if raw dict has converged=True with a guard stop_reason, helper sets False
    fake_res = {
        "mc_pdft": {
            "energy_ha": -100.0,
            "orbital_optimization": {
                "converged": True,
                "stop_reason": "interpretability_rotation_guard",
                "grad_final_norm_l2": 0.0123,
                "n_iter": 7,
            },
        }
    }
    _, conv, _ = extract_energy_and_conv(fake_res, "oo_mc_pdft")
    assert conv.converged is False
    assert conv.stop_reason == "interpretability_rotation_guard"
    assert conv.grad_norm == pytest.approx(0.0123, abs=1.0e-6)


def test_tm_stage_c_ni2_smoke_regeneration() -> None:
    """Fast deterministic smoke check reproducing committed Ni1_isolated (R=25 Bohr Ni2/2)
    within strict cross-BLAS tolerance (1e-5 Ha) and verifying Ni2 (R=4.710 Bohr) convergence.

    Note: At R=4.710 Bohr in minimal SZ, Ni(3d^8 4s^2 ^3F) has exact 2-fold pi/delta
    degeneracies in the 1-electron seed Hamiltonian; Accelerate vs OpenBLAS dsyev can
    select different symmetry-stationary 3d hole orientations (~0.27 mHa apart). The
    separated-atom asymptote (R=25.0 Bohr) is strictly invariant to 3d hole rotation.
    """
    bulk_data = json.loads(BULK_NI_PATH.read_text(encoding="utf-8"))
    ref_iso = next(e for e in bulk_data["provenance"]["size_series_sz"] if e["cluster"] == "Ni1_isolated")

    dk_iso = configure_tm_deck(make_ni2_deck(r_nn_bohr=25.0, spin_ordering="fm"), basis_label="SZ", correlation="none")
    res_iso = run_localized_vb(dk_iso, quiet=True)
    e_iso_pair, conv_iso, _ = extract_energy_and_conv(res_iso, "none")
    assert conv_iso.converged is True
    assert abs(0.5 * e_iso_pair - ref_iso["energy_ha"]) <= TM_SHOWCASE_TOLERANCES["energy_ha"]

    dk_eq = configure_tm_deck(make_ni2_deck(r_nn_bohr=4.710, spin_ordering="fm"), basis_label="SZ", correlation="none")
    res_eq = run_localized_vb(dk_eq, quiet=True)
    e_eq, conv_eq, _ = extract_energy_and_conv(res_eq, "none")
    assert conv_eq.converged is True
    assert abs(float(res_eq["virial_ratio"]) - 2.0) <= 0.05
    assert e_eq > e_iso_pair  # Bare SZ Ni2 is unbound relative to separated ^3F atoms
