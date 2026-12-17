"""Tests for Phase 18 TS_tilt Option A diagnostic and composite single-point record."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.schema import CalculationDeck
from tools.run_ts_tilt_composite import (
    COMPOSITE_LABEL,
    HA_TO_EV,
    HA_TO_KCAL_MOL,
    _ads_atoms,
    _rxn_deck,
    build_ts_tilt_1hop_vb_specs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TS_TILT_JSON = REPO_ROOT / "data" / "diagnostics" / "ts_tilt.json"


@pytest.fixture(scope="module")
def ts_tilt_data() -> dict:
    assert TS_TILT_JSON.is_file(), f"Missing dataset: {TS_TILT_JSON}"
    return json.loads(TS_TILT_JSON.read_text(encoding="utf-8"))


def test_ts_tilt_top_level_and_option_a_ruling(ts_tilt_data: dict) -> None:
    assert ts_tilt_data["method_label"] == COMPOSITE_LABEL
    assert ts_tilt_data["combination_contract_c1_enforced"] is True
    assert ts_tilt_data["threads_pinned"] == 1
    assert ts_tilt_data["active_space"] == "CAS(11e, 11o)"

    ruling = ts_tilt_data["ruling_dec16_option_a"]
    assert ruling["ruling_date"] == "2026-12-16"
    assert "Option A" in ruling["ruling_name"]


def test_phase1_direct_oo_ill_posed_and_fd_discontinuity(ts_tilt_data: dict) -> None:
    p1 = ts_tilt_data["phase1_direct_oo_probe"]
    pts = p1["points"]
    assert len(pts) == 3
    for rec in pts.values():
        assert rec["oo_converged"] is False
        assert rec["oo_stop_reason"]

    fd = p1["fd_smoothness_test_img1_N1_z"]
    assert fd["coordinate"] == "N1_z"
    assert len(fd["schemes"]) >= 1


def test_phase_c_ft_pbe_monotonic_descent_and_tilted_not_minimum(ts_tilt_data: dict) -> None:
    pc = ts_tilt_data["phase_c_scan"]
    imgs = pc["idpp_images"]
    assert len(imgs) == 5

    e_pdft0 = [float(im["e_pdft_0_ha"]) for im in imgs]
    assert all(e_pdft0[i + 1] < e_pdft0[i] for i in range(4)), "Expected monotonic E_pdft_0 descent along IDPP"

    tlm = pc["tilted_no_local_minimum_test"]
    assert tlm["tilted_is_local_min_under_vb_1hop_neighborhood"] is True
    assert tlm["tilted_is_local_min_under_ftpbe_pdft_0_neighborhood"] is False


def test_phase_a_parity_minima_neb_halt_and_prfo_failure(ts_tilt_data: dict) -> None:
    pa = ts_tilt_data["phase_a_composite"]

    parity = pa["analytical_gradient_parity_check"]
    assert parity["passes_1e4"] is True
    assert float(parity["abs_error_ha_bohr"]) < 1.0e-4

    eps = pa["endpoints_1hop_vb"]
    for key in ("NO_mol_tilted_S3_1hop", "NO_eta2_precursor_1hop"):
        assert eps[key]["converged"] is True
        assert eps[key]["vibrations"]["num_imaginary"] == 0
    assert float(eps["NO_eta2_precursor_1hop"]["active_ni_spin"]["per_active_ni_spin"]["Ni4"]) < -0.5

    neb = pa["neb_1hop_vb"]
    assert neb["neb_converged"] is False
    assert neb["num_iterations"] == 3
    sgr = neb["sheet_guard_report"]
    assert sgr["stopped_by_guard"] is True
    assert len(sgr["triggers"]) == 3
    assert all(t["image"] == 3 and t["reason"] == "rev_energy" for t in sgr["triggers"])

    prfo = pa["ts_tilt_prfo"]
    assert prfo["converged"] is False
    assert float(prfo["max_grad_component_ha_bohr"]) > 1.2e-4
    assert prfo["vibrations"]["num_imaginary"] == 1
    assert float(prfo["vibrations"]["frequencies_cm"][0]) < 0.0
    assert prfo["mode_character"]["dominant_character"] == "com_translation_xy"
    assert float(prfo["mode_character"]["pct_com_translation_xy"]) > 80.0
    assert float(prfo["active_ni_spin"]["per_active_ni_spin"]["Ni2"]) < -1.0

    irc_skip = pa["irc_not_launched"]
    assert irc_skip["launched"] is False
    assert irc_skip["prfo_converged"] is False


def test_phase_a4_composite_three_geometries_labels_and_eda(ts_tilt_data: dict) -> None:
    pa = ts_tilt_data["phase_a_composite"]
    assert "TS_tilt_1hop" not in pa.get("stationary_points", {})

    fm = pa["composite_single_points_fm"]
    assert set(fm.keys()) == {"NO_mol_tilted_S3_1hop", "TS_tilt_NEB_iter3_Image1"}

    img1 = fm["TS_tilt_NEB_iter3_Image1"]
    assert img1["is_converged_saddle"] is False
    assert "NOT_a_converged_saddle" in img1["stationarity_status"]
    assert img1["sheet_identity"] == "FM"

    afm_blk = pa["separate_afm_eta2_basin"]
    assert afm_blk["sheet_identity"] == "AFM"
    assert afm_blk["segregated_from_fm_barriers"] is True
    assert afm_blk["is_converged_saddle"] is False
    afm_eta2 = afm_blk["NO_eta2_precursor_1hop"]
    assert afm_eta2["sheet_identity"] == "AFM"
    assert afm_eta2["segregated_from_fm_barriers"] is True
    assert float(afm_eta2["1hop_masked_vb"]["per_atom_lowdin_spins"]["Ni4"]) < -0.5

    all_geoms = [
        ("NO_mol_tilted_S3_1hop", fm["NO_mol_tilted_S3_1hop"], "FM"),
        ("TS_tilt_NEB_iter3_Image1", fm["TS_tilt_NEB_iter3_Image1"], "FM"),
        ("NO_eta2_precursor_1hop", afm_eta2, "AFM"),
    ]
    for name, rec, expected_sheet in all_geoms:
        assert rec["sheet_identity"] == expected_sheet, name
        assert rec["is_converged_saddle"] is False, name
        assert rec["method_label"] == COMPOSITE_LABEL, name

        oo_pdf = rec["oo_1hop_mc_pdft_ftpbe"]
        assert oo_pdf["sheet_identity"] == expected_sheet
        assert oo_pdf["functional"] == "ftpbe"
        assert oo_pdf["use_production_defaults"] is True
        assert oo_pdf["oo_trust_config"]["max_ref_rise_ha"] == pytest.approx(0.25)
        assert oo_pdf["status"] in ("converged", "halted_at_guard_or_cap", "obstructed")
        assert isinstance(oo_pdf["oo_converged"], bool)
        assert oo_pdf["oo_stop_reason"]
        if oo_pdf["status"] != "obstructed":
            assert oo_pdf["eda"]["sum_rule"]["passed"] is True

        pt2 = rec["r6_strict_oo_pt2_g0p05"]
        assert pt2["sheet_identity"] == expected_sheet
        assert pt2["mask_hops"] == 0
        assert pt2["max_ref_rise_ha"] == pytest.approx(0.05)
        assert pt2["c1_combination_contract"] == "strictly_separated_never_summed_with_mc_pdft"
        assert pt2["role"] == "stationary_point_cross_check_only"
        assert pt2["status"] in ("converged", "halted_at_guard_or_cap", "obstructed")
        assert isinstance(pt2["oo_pt2_converged"], bool)
        assert pt2["stop_reason"]
        if pt2["status"] != "obstructed":
            assert float(pt2["e_vb_strict_diff_vs_masked_vb_ha"]) <= 1.0e-5
            assert pt2["eda"]["sum_rule"]["passed"] is True


def test_composite_barriers_fm_only_unmixed_arithmetic(ts_tilt_data: dict) -> None:
    pa = ts_tilt_data["phase_a_composite"]
    fm = pa["composite_single_points_fm"]
    s_t = fm["NO_mol_tilted_S3_1hop"]
    s_i = fm["TS_tilt_NEB_iter3_Image1"]
    bars = pa["composite_barrier_estimates_fm_only"]

    mapping = [
        ("1hop_masked_vb", "1hop_masked_vb", "e_vb_1hop_ha"),
        ("unrelaxed_1hop_mc_pdft_ftpbe_at_1hop_vb", "unrelaxed_1hop_mc_pdft_ftpbe", "e_pdft_0_ha"),
        ("composite_1hop_oo_mc_pdft_ftpbe_at_1hop_vb", "oo_1hop_mc_pdft_ftpbe", "e_oo_pdft_ha"),
        ("r6_unrelaxed_strict_pt2_at_1hop_vb", "r6_strict_oo_pt2_g0p05", "e_pt2_0_ha"),
        ("r6_strict_oo_pt2_g0p05_at_1hop_vb", "r6_strict_oo_pt2_g0p05", "e_oo_pt2_ha"),
    ]
    for bar_key, subkey, field in mapping:
        b = bars[bar_key]
        assert b["sheet_identity"] == "FM"
        assert b["is_converged_saddle"] is False
        assert b["afm_eta2_excluded"] is True
        assert "NOT_a_converged_saddle" in b["barrier_status"]
        assert b["status"] == "computed"

        expected_ha = float(s_i[subkey][field]) - float(s_t[subkey][field])
        assert float(b["e_tilted_fm_ha"]) == pytest.approx(float(s_t[subkey][field]), abs=1.0e-12)
        assert float(b["e_image1_fm_ha"]) == pytest.approx(float(s_i[subkey][field]), abs=1.0e-12)
        assert float(b["barrier_estimate_ha"]) == pytest.approx(expected_ha, abs=1.0e-12)
        assert float(b["barrier_estimate_ev"]) == pytest.approx(expected_ha * HA_TO_EV, abs=1.0e-10)
        assert float(b["barrier_estimate_kcal_mol"]) == pytest.approx(expected_ha * HA_TO_KCAL_MOL, abs=1.0e-8)

    cross = pa["separate_afm_eta2_basin"]["cross_sheet_reference_deltas_vs_fm_tilted_DO_NOT_MIX"]
    assert "1hop_masked_vb" in cross
    for entry in cross.values():
        assert "CROSS-SHEET DELTA" in entry["warning"]


def test_build_ts_tilt_1hop_vb_specs_reaction_invariant(ts_tilt_data: dict) -> None:
    eps = ts_tilt_data["phase_a_composite"]["endpoints_1hop_vb"]
    dk_t = _rxn_deck(
        "tilt",
        _ads_atoms(eps["NO_mol_tilted_S3_1hop"]["adsorbate_xyz_bohr"]),
        "no_dissociation_cas11_11",
        net_spin=3,
        basis="SZ",
    )
    dk_e = _rxn_deck(
        "eta2",
        _ads_atoms(eps["NO_eta2_precursor_1hop"]["adsorbate_xyz_bohr"]),
        "no_dissociation_cas11_11",
        net_spin=3,
        basis="SZ",
    )
    assert isinstance(dk_t, CalculationDeck)
    assert build_ts_tilt_1hop_vb_specs(dk_t.geometry) == build_ts_tilt_1hop_vb_specs(dk_e.geometry)
