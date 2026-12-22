"""Tests for Stage 2B H2O unified showcase dataset, generator, branch resolution, and benchmark burn-down."""
from __future__ import annotations

import json
from pathlib import Path

from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import validate_showcase_dataset
from tools.check_tutorial_sync import DEFAULT_MANIFEST, REPO_ROOT, check_tutorial_sync, format_report
from tools.generate_h2o_showcase import generate_h2o_showcase

H2O_SHOWCASE_PATH = REPO_ROOT / "data" / "showcase" / "h2o_showcase.json"
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"

EXPECTED_PHATPSY_RUNGS = (
    "lvb_sz",
    "lvb_dz",
    "l0_strict_1c_dzp",
    "lvb_dzp",
    "lvb_tzp",
    "oo_cas_dzp",
    "mc_pdft_dzp",
    "oo_mc_pdft_strict",
    "oo_mc_pdft_1hop",
    "pt2_dzp",
    "oo_pt2",
)


def test_h2o_showcase_dataset_schema_ladder_and_invariants() -> None:
    assert H2O_SHOWCASE_PATH.is_file(), f"Missing H2O showcase dataset: {H2O_SHOWCASE_PATH}"
    data = json.loads(H2O_SHOWCASE_PATH.read_text(encoding="utf-8"))

    # 1. Unified schema + R5 convergence validation
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in {H2O_SHOWCASE_PATH.name}: {errors}"

    # 2. Canonical deck SHA-256 matches live deck
    deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
    assert data["deck_hash"] == compute_canonical_deck_hash(deck)

    # 3. Full PHATPSY ladder + 3 PySCF references present
    rungs = {r["rung_id"]: r for r in data["rungs"]}
    for rid in EXPECTED_PHATPSY_RUNGS:
        assert rid in rungs, f"Missing H2O rung {rid}"
    for ref_id in ("pyscf_casscf_dzp", "pyscf_nevpt2_dzp", "pyscf_ccsd_t_dzp"):
        assert ref_id in rungs
        assert rungs[ref_id]["is_reference"] is True
        assert rungs[ref_id]["preset"] == "pyscf_reference"

    # 4. Exact oracle parity: oo_cas_dzp matches pyscf_casscf_dzp in identical DZP/STO-6G basis
    oo_cas = rungs["oo_cas_dzp"]["observables"]
    py_cas = rungs["pyscf_casscf_dzp"]["observables"]
    assert abs(oo_cas["total_energy_ha"] - py_cas["total_energy_ha"]) < 5.0e-4
    assert abs(oo_cas["r_oh_bohr"] - py_cas["r_oh_bohr"]) < 2.0e-3
    assert abs(oo_cas["angle_hoh_deg"] - py_cas["angle_hoh_deg"]) < 0.25

    # 5. Localization-pricing contrast at DZP: strict_1c >= bond_local >= delocalized OO-CAS
    e_s1c = rungs["l0_strict_1c_dzp"]["observables"]["total_energy_ha"]
    e_bl = rungs["lvb_dzp"]["observables"]["total_energy_ha"]
    e_del = rungs["oo_cas_dzp"]["observables"]["total_energy_ha"]
    assert e_s1c >= e_bl - 1.0e-5
    assert e_bl >= e_del - 1.0e-5
    assert rungs["l0_strict_1c_dzp"]["interpretability"]["localization_price_vs_oo_cas_mha"] > 0.0
    assert rungs["lvb_dzp"]["interpretability"]["localization_price_vs_oo_cas_mha"] >= 0.0
    assert rungs["oo_cas_dzp"]["interpretability"]["localization_price_vs_oo_cas_mha"] == 0.0

    # 6. 2D optimization, harmonic frequency ordering (on smooth rungs), atomization D_0 < D_e, and interpretability
    smooth_freq_rungs = {
        "lvb_sz",
        "lvb_dz",
        "l0_strict_1c_dzp",
        "lvb_dzp",
        "oo_cas_dzp",
        "mc_pdft_dzp",
        "oo_mc_pdft_1hop",
    }
    for rid in EXPECTED_PHATPSY_RUNGS:
        obs = rungs[rid]["observables"]
        interp = rungs[rid]["interpretability"]
        assert obs["geometry_optimized_2d"] is True
        assert 1.65 < obs["r_oh_bohr"] < 2.15
        assert 90.0 < obs["angle_hoh_deg"] < 115.0
        assert 1.0 < obs["dipole_eq_debye"] < 2.6
        freqs = obs["harmonic_frequencies_cm"]
        if rid in smooth_freq_rungs:
            assert freqs["omega2_bend"] < freqs["omega1_symmetric_stretch"] < freqs["omega3_asymmetric_stretch"]
        assert obs["atomization_d0_kcal_mol"] < obs["atomization_de_kcal_mol"]
        assert "structure_weights" in interp
        assert "tail_weights" in interp
        assert "lone_pair_and_bent_bond" in interp

    # Guard-stopped OO rungs honestly labeled per R5 (never converged=True)
    for rid in ("oo_mc_pdft_strict", "oo_mc_pdft_1hop", "oo_pt2"):
        conv = rungs[rid]["convergence"]
        assert conv["converged"] is False
        assert conv["stop_reason"] != "converged"
        assert conv["grad_norm"] is not None

    # 7. DZP r=3.2 84 mHa branch mismatch resolved with continuous warm-started scan
    sr = data["provenance"]["stretch_branch_resolution"]
    assert sr["monotonic_rising"] is True
    assert sr["no_inactive_pz_swap"] is True
    assert sr["r3p2_smooth_branch_energy_ha"] < -75.85
    assert "2p_z" in sr["root_cause"]
    assert len(sr["continuous_scan"]) >= 8

    # 8. Compromise cards present and populated
    cards = data["provenance"]["compromise_cards"]
    assert cards["pre_baked_best"]["rung_id"] == "oo_mc_pdft_1hop"
    local_card = cards["live_local_compromise"]
    assert local_card["rung_id"] == "lvb_dzp"
    assert local_card["wall_time_s"] > 0.0
    assert len(local_card["what_dropped"]) >= 2
    assert "delta_atomization_de_kcal_mol" in local_card["expected_error_vs_top_rung"]


def test_h2o_benchmark_burndown_sourced_uncertainties() -> None:
    """Verify H2O experimental_benchmarks.json has zero unverified uncertainties remaining."""
    bench = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    h2o_obs = bench["systems"]["H2O"]["observables"]
    for key, entry in h2o_obs.items():
        assert entry["status"] in ("verified", "sourced_no_uncertainty_in_compilation"), (
            f"H2O.{key} still unverified: {entry['status']}"
        )
        assert entry.get("definition"), f"H2O.{key} missing explicit definition"
    assert h2o_obs["permanent_dipole_debye"]["uncertainty"] == 0.0006
    assert h2o_obs["dipole_moment_v0_debye"]["value"] == 1.85498
    assert h2o_obs["dipole_moment_v0_debye"]["uncertainty"] == 0.00009
    assert h2o_obs["dipole_moment_eq_debye"]["value"] == 1.847
    assert h2o_obs["atomization_energy_d0_atct_kj_mol"]["value"] == 917.83
    assert h2o_obs["atomization_energy_d0_atct_kj_mol"]["uncertainty"] == 0.03


def test_h2o_generator_smoke_regeneration(tmp_path: Path) -> None:
    """Smoke test: regenerating H2O lvb_sz matches committed dataset within tolerances."""
    committed = json.loads(H2O_SHOWCASE_PATH.read_text(encoding="utf-8"))
    ref_sz = next(r for r in committed["rungs"] if r["rung_id"] == "lvb_sz")["observables"]
    tols = committed["provenance"]["tolerances"]

    out_path = tmp_path / "h2o_smoke.json"
    ds = generate_h2o_showcase(
        output_path=out_path,
        rung_ids=("lvb_sz",),
        include_pyscf=False,
        include_stretch_resolution=False,
    )
    regen = ds.to_dict()["rungs"][0]["observables"]
    assert abs(regen["total_energy_ha"] - ref_sz["total_energy_ha"]) <= tols["energy_ha"]
    assert abs(regen["r_oh_bohr"] - ref_sz["r_oh_bohr"]) <= tols["bond_length_bohr"]
    assert abs(regen["angle_hoh_deg"] - ref_sz["angle_hoh_deg"]) <= tols["angle_deg"]
    assert abs(regen["dipole_eq_debye"] - ref_sz["dipole_eq_debye"]) <= tols["dipole_debye"]


def test_tutorial_sync_validates_h2o_showcase() -> None:
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)
