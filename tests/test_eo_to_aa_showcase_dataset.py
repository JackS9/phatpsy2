"""Tests for Stage 3 EO -> AA unified showcase dataset, generator, confounding-proof barriers, and benchmark burn-down."""
from __future__ import annotations

import json
import re
from pathlib import Path

from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import validate_showcase_dataset
from tools.check_tutorial_sync import DEFAULT_MANIFEST, REPO_ROOT, check_tutorial_sync, format_report
from tools.generate_eo_to_aa_showcase import SP_CANONICAL_DECKS, SP_ORDER, generate_eo_to_aa_showcase

EO_AA_SHOWCASE_PATH = REPO_ROOT / "data" / "showcase" / "eo_to_aa_showcase.json"
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_PHATPSY_RUNGS = (
    "lvb_sz",
    "lvb_dz",
    "lvb_dzp",
    "oo_cas_dz",
    "oo_cas_dzp",
    "mc_pdft_dz",
    "oo_mc_pdft_strict_dz",
    "oo_mc_pdft_1hop_dz",
    "oo_cas_mc_pdft_dz",
    "pt2_dz",
    "oo_pt2_dz",
    "mc_pdft_dzp",
    "oo_mc_pdft_strict_dzp",
    "oo_mc_pdft_1hop_dzp",
    "pt2_dzp",
    "oo_pt2_dzp",
)

EXPECTED_PYSCF_RUNGS = (
    "pyscf_casscf_dz",
    "pyscf_nevpt2_dz",
    "pyscf_ccsd_t_dz",
    "pyscf_casscf_dzp",
    "pyscf_nevpt2_dzp",
    "pyscf_ccsd_t_dzp",
)


def test_eo_to_aa_showcase_dataset_schema_ladder_and_invariants() -> None:
    assert EO_AA_SHOWCASE_PATH.is_file(), f"Missing EO->AA showcase dataset: {EO_AA_SHOWCASE_PATH}"
    data = json.loads(EO_AA_SHOWCASE_PATH.read_text(encoding="utf-8"))

    # 1. Unified schema + R5 convergence validation
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in {EO_AA_SHOWCASE_PATH.name}: {errors}"

    # 2. Canonical deck SHA-256 matches live EO deck + all 5 stationary-point decks
    eo_deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
    assert data["deck_hash"] == compute_canonical_deck_hash(eo_deck)
    sp_hashes = data["provenance"]["stationary_point_deck_hashes"]
    for sp, rel in SP_CANONICAL_DECKS.items():
        d = CalculationDeck.from_yaml(REPO_ROOT / rel)
        assert sp_hashes[sp] == compute_canonical_deck_hash(d), f"Deck hash mismatch for {sp}"

    # 3. DZ stationary-point optimization & Hessian character verification (0/1/0/1/0 imaginary modes)
    dz_sps = data["provenance"]["dz_stationary_points"]
    expected_imag = {"EO": 0, "TS1": 1, "BIRAD": 0, "TS2": 1, "AA": 0}
    for sp in SP_ORDER:
        rec = dz_sps[sp]
        assert rec["opt_converged"] is True, f"DZ {sp} geometry did not converge"
        assert rec["num_imaginary"] == expected_imag[sp], f"DZ {sp} imaginary mode count mismatch"
        assert rec["grad_norm_ha_bohr"] < 3.0e-4
        if expected_imag[sp] == 1:
            assert rec["imaginary_frequency_cm"] < -50.0
            assert "P-RFO" in rec["opt_method"]
            assert rec["prfo_final_curvature"] < 0.0
    # Biradical NOONs ~ [2, 1, 1, 0]
    birad_noons = dz_sps["BIRAD"]["active_natural_occupations"]
    assert 0.9 < birad_noons[1] < 1.1 and 0.9 < birad_noons[2] < 1.1

    # 3b. Full-DZP stationary points (M-R6 Option A): EO/BIRAD/TS2/AA converged 0/0/1/0; TS1 honest ridge
    dzp_sps = data["provenance"]["dzp_stationary_points"]
    expected_dzp_imag = {"EO": 0, "BIRAD": 0, "TS2": 1, "AA": 0}
    for sp, exp_im in expected_dzp_imag.items():
        rec = dzp_sps[sp]
        assert rec["opt_converged"] is True, f"DZP {sp} geometry did not converge"
        assert rec["num_imaginary"] == exp_im, f"DZP {sp} imaginary mode count mismatch"
        assert rec["grad_norm_ha_bohr"] < 3.0e-4
        if exp_im == 1:
            assert rec["imaginary_frequency_cm"] < -50.0
            assert "P-RFO" in rec["opt_method"]
            assert rec["prfo_final_curvature"] < 0.0
    ts1_dzp = dzp_sps["TS1"]
    assert ts1_dzp["opt_converged"] is False
    assert ts1_dzp["ts1_is_converged_saddle"] is False
    assert ts1_dzp["ts1_saddle_status"] == "unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle"
    assert ts1_dzp["num_imaginary"] is None

    # 4. Full PHATPSY ladder + 6 PySCF oracles present
    rungs = {r["rung_id"]: r for r in data["rungs"]}
    for rid in EXPECTED_PHATPSY_RUNGS:
        assert rid in rungs, f"Missing EO->AA PHATPSY rung {rid}"
        assert rungs[rid]["is_reference"] is False
    for ref_id in EXPECTED_PYSCF_RUNGS:
        assert ref_id in rungs, f"Missing EO->AA PySCF oracle rung {ref_id}"
        assert rungs[ref_id]["is_reference"] is True
        assert rungs[ref_id]["preset"] == "pyscf_reference"

    # 5. Exact oracle parity: oo_cas_dzp matches pyscf_casscf_dzp on EO->TS2 and EO->AA
    oo_dzp = rungs["oo_cas_dzp"]["observables"]["barriers_electronic_kcal_mol"]
    py_dzp = rungs["pyscf_casscf_dzp"]["observables"]["barriers_electronic_kcal_mol"]
    assert abs(oo_dzp["eo_to_ts2"] - py_dzp["eo_to_ts2"]) < 0.05
    assert abs(oo_dzp["eo_to_aa"] - py_dzp["eo_to_aa"]) < 0.05

    # 6. Frozen-SZ artifact eliminated: BIRAD strictly below TS1 at DZ and across all DZP PHATPSY rungs
    for rid in (
        "lvb_dz",
        "lvb_dzp",
        "oo_cas_dzp",
        "mc_pdft_dzp",
        "oo_mc_pdft_strict_dzp",
        "oo_mc_pdft_1hop_dzp",
        "pt2_dzp",
        "oo_pt2_dzp",
    ):
        assert rungs[rid]["observables"]["birad_below_ts1"] is True, f"BIRAD >= TS1 on {rid}"

    # 7. NB11 Cell 11 confounding structurally impossible: separate labeled observables on every rung
    for rid, r in rungs.items():
        obs = r["observables"]
        rd = obs["rate_determining_eo_to_ts2_vs_experiment"]
        s1 = obs["step1_ring_opening_eo_to_ts1_vs_same_basis_ref"]
        rxn = obs["reaction_enthalpy_eo_to_aa_vs_experiment"]
        assert rd["observable_role"] == "rate_determining_barrier_vs_experiment"
        assert rd["expt_ea_fwd_kcal_mol"] == 57.2
        assert s1["observable_role"] == "step1_ring_opening_vs_same_basis_ref_only"
        assert s1["not_for_experiment_comparison"] is True
        assert rxn["observable_role"] == "reaction_enthalpy_vs_experiment"
        assert rxn["expt_atct_delta_h_298_kcal_mol"] == -27.03
        # Full-DZP geometries closed C2b for EO/BIRAD/TS2/AA; TS1 honestly flagged as ridge
        if r["basis"] == "DZP":
            assert obs["geometry_basis"] == "DZP"
            assert obs["geometry_compromise_c2b"] is False
            assert obs["ts1_is_converged_saddle"] is False
            assert obs["ts1_saddle_status"] == "unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle"

    # 8. R5 guard-stopped OO rungs honestly labeled (never converged=True)
    for rid in (
        "oo_mc_pdft_strict_dz",
        "oo_mc_pdft_1hop_dz",
        "oo_cas_mc_pdft_dz",
        "oo_pt2_dz",
        "oo_mc_pdft_strict_dzp",
        "oo_mc_pdft_1hop_dzp",
        "oo_pt2_dzp",
    ):
        conv = rungs[rid]["convergence"]
        assert conv["converged"] is False, f"{rid} should be guard-stopped, not converged"
        assert conv["stop_reason"] != "converged"
        assert conv["grad_norm"] is not None

    # 9. 1-hop tail weights explicitly reported (mean and max, confronting audit C3)
    for rid in ("oo_mc_pdft_1hop_dz", "oo_mc_pdft_1hop_dzp"):
        tw = rungs[rid]["interpretability"]["tail_weights_summary"]
        assert tw["mean_tail_weight_valence_across_sps"] > 0.0
        assert tw["max_tail_weight_valence_across_sps"] > 0.5
        assert tw["max_tail_weight_valence_sp"] in SP_ORDER

    # 10. Priced localization figure data (strict / 1-hop / OO-CAS) present
    pl = data["provenance"]["priced_localization_figure_dz"]
    for rid in ("oo_mc_pdft_strict_dz", "oo_mc_pdft_1hop_dz", "oo_cas_mc_pdft_dz"):
        assert rid in pl
        assert set(pl[rid]["delta_e_vs_oo_cas_mc_pdft_mha"].keys()) == set(SP_ORDER)

    # 11. R2 TS1 basis-agnostic seed regeneration provenance
    r2 = data["provenance"]["ts1_seed_regeneration_r2"]
    assert r2["stripped_seed_count"] == 14
    assert _HEX64_RE.match(r2["regenerated_dz_orbitals_sha256"])
    assert _HEX64_RE.match(r2["regenerated_dzp_orbitals_sha256"])

    # 12. Compromise register updates (all pending Jack's approval) + CAS(6,6) & functional bounds
    c66 = data["provenance"]["cas66_sensitivity_check"]
    assert "eo_to_ts1" in c66["truncation_shift_cas66_minus_cas44_kcal_mol"]
    assert "eo_to_ts2" in c66["truncation_shift_cas66_minus_cas44_kcal_mol"]
    fc = data["provenance"]["functional_sensitivity_check"]
    assert fc["primary_functional"] == "ftpbe" and fc["diagnostic_functional"] == "tpbe"
    assert "eo_to_ts2" in fc["shift_tpbe_minus_ftpbe_kcal_mol"]

    updates = {u["id"]: u for u in data["provenance"]["compromise_register_updates"]}
    for cid in ("C1", "C2", "C3", "C4", "C_functional", "C_composite_rrho"):
        assert cid in updates
        if cid == "C2":
            assert updates[cid]["status"] == "partially_closed_m_r6_eo_birad_ts2_aa_dzp_closed_ts1_ridge_pending"
        else:
            assert updates[cid]["status"] == "pending_jack_approval"

    cards = data["provenance"]["compromise_cards"]
    assert cards["live_cloud_lane"]["status"] == "completed_gcp_dec30_2026_eo_birad_ts2_aa_closed_ts1_ridge"


def test_eo_to_aa_benchmark_burndown_sourced_uncertainties() -> None:
    """Verify EO_to_AA experimental_benchmarks.json has zero unverified uncertainties remaining."""
    bench = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    eo_obs = bench["systems"]["EO_to_AA"]["observables"]
    for key, entry in eo_obs.items():
        assert entry["status"] in ("verified", "sourced_no_uncertainty_in_compilation"), (
            f"EO_to_AA.{key} still unverified: {entry['status']}"
        )
        assert entry.get("definition"), f"EO_to_AA.{key} missing explicit definition"
    assert eo_obs["reaction_enthalpy_298k_atct_kj_mol"]["value"] == -113.11
    assert eo_obs["reaction_enthalpy_298k_atct_kj_mol"]["uncertainty"] == 0.4
    assert eo_obs["reaction_enthalpy_298k_atct_kcal_mol"]["value"] == -27.03
    assert eo_obs["reaction_enthalpy_298k_atct_kcal_mol"]["uncertainty"] == 0.1
    assert eo_obs["activation_energy_forward_kcal_mol"]["value"] == 57.2


def test_eo_to_aa_generator_smoke_regeneration(tmp_path: Path) -> None:
    """Smoke test: regenerating lvb_sz on committed DZ geometries matches committed dataset within tolerances."""
    committed = json.loads(EO_AA_SHOWCASE_PATH.read_text(encoding="utf-8"))
    dz_sps = committed["provenance"]["dz_stationary_points"]
    ref_sz = next(r for r in committed["rungs"] if r["rung_id"] == "lvb_sz")["observables"]
    tols = committed["provenance"]["tolerances"]

    out_path = tmp_path / "eo_aa_smoke.json"
    ds = generate_eo_to_aa_showcase(
        output_path=out_path,
        stage="ladder",
        rung_ids=("lvb_sz",),
        dz_geometries_override=dz_sps,
        include_pyscf=False,
        include_sensitivities=False,
        use_cache=False,
        workers=1,
    )
    assert ds is not None
    regen = ds.to_dict()["rungs"][0]["observables"]
    for sp in SP_ORDER:
        assert (
            abs(regen["stationary_point_energies_ha"][sp] - ref_sz["stationary_point_energies_ha"][sp])
            <= tols["energy_ha"]
        )
    assert (
        abs(
            regen["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"]
            - ref_sz["rate_determining_eo_to_ts2_vs_experiment"]["ea_rrho_298_kcal_mol"]
        )
        <= tols["barrier_kcal_mol"]
    )


def test_tutorial_sync_validates_eo_to_aa_showcase() -> None:
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)
