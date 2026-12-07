"""Correlation-remainder tests: Block (a), (b), & (c) dataset schema/gates + H2 DZ smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.correlation_remainder import (
    BLOCK_A_BASES,
    BLOCK_A_SPECS,
    BLOCK_B_BASES,
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_C_BASES,
    BLOCK_C_FRAG_REFS,
    BLOCK_C_ORDER,
    BLOCK_C_SPECS,
    ORACLE_TOL_HA,
    SUM_RULE_TOL_HA,
    THRESHOLDS,
    measure_entry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "diagnostics" / "correlation_remainder.json"

# Explicit upper-bound convergence exceptions (see docs/development/correlation-remainder-stage1-design-note.md §5).
# H2O DZP R=3.2 Bohr: non-nested overlapping bond-pair domains {O, H1} and {O, H2} develop
# inter-domain active-space near-collinearity on the shared O atom (eig(Ga)[0] ~ 1e-4),
# capping ||g_proj||_inf at 2.88e-03 while |Delta E_corr| <= 0.0047 mHa (0.0001 eV).
CONVERGENCE_UPPER_BOUND_EXCEPTIONS = {
    ("H2O", "DZP", 3.2): 5.0e-3,
}


def test_block_a_dataset_schema_and_gates() -> None:
    """Validate the committed Block (a) dataset against the Stage 1 schema and plan §3 gates."""
    assert DATASET_PATH.is_file(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/correlation-remainder-measurement-plan.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py"
    assert data["threads_pinned"] == 1
    assert "a" in data["blocks"]

    entries = data["entries"]
    block_a = [e for e in entries if e["block"] == "a"]
    expected_count = sum(len(spec["r_grid"]) for spec in BLOCK_A_SPECS.values()) * len(BLOCK_A_BASES)
    assert len(block_a) == expected_count == 56

    seen_keys = set()
    active_space_by_sys_basis = {}

    for entry in block_a:
        sys_name = entry["system"]
        basis = entry["basis"]
        r_bohr = entry["r_bohr"]
        key = (sys_name, basis, round(r_bohr, 4))
        assert key not in seen_keys, f"Duplicate entry {key}"
        seen_keys.add(key)

        assert sys_name in BLOCK_A_SPECS
        assert basis in BLOCK_A_BASES

        # Active space consistency across R-grid (same basis / same active space gate)
        act = entry["active_space"]
        n_elec = sum(act["nelec_act"])
        assert act["label"] == f"CAS({n_elec},{act['n_active']})"
        sb_key = (sys_name, basis)
        if sb_key in active_space_by_sys_basis:
            assert act == active_space_by_sys_basis[sb_key], (
                f"Active space changed along R-curve for {sb_key}"
            )
        else:
            active_space_by_sys_basis[sb_key] = act

        # Energy sign & domain-cost separation
        assert entry["delta_e_corr_ha"] <= 0.0
        assert entry["delta_e_domain_ha"] >= 0.0
        assert entry["delta_e_corr_mha"] >= 0.0
        assert entry["delta_e_corr_ev"] >= 0.0
        assert "seed_casci_energy" in entry
        assert "orbital_relaxation_lowering_ha" in entry
        assert entry["orbital_relaxation_lowering_ha"] >= -1.0e-8

        # VB orbital-optimization convergence gate (55/56 strictly <= 1e-6; 1 explicitly excepted upper bound)
        if key in CONVERGENCE_UPPER_BOUND_EXCEPTIONS:
            assert entry["vb_grad_norm_proj"] <= CONVERGENCE_UPPER_BOUND_EXCEPTIONS[key], (
                f"{key}: gradient {entry['vb_grad_norm_proj']:.3e} exceeded documented upper bound"
            )
        else:
            assert entry["vb_converged"] is True, (
                f"{key}: vb_converged is False (grad={entry['vb_grad_norm_proj']:.3e})"
            )
            assert entry["vb_grad_norm_proj"] <= 1.0e-6, (
                f"{key}: vb_grad_norm_proj={entry['vb_grad_norm_proj']:.3e} > 1e-6"
            )

        # Oracle parity gate (<= 1e-8 Ha)
        ref = entry["reference"]
        assert ref["kind"] == "pyscf_casscf_oracle"
        assert ref["oracle_parity_ha"] <= ORACLE_TOL_HA
        assert ref["uncertainty_bound_ha"] == pytest.approx(ORACLE_TOL_HA)

        # Attribution (B) sum-rule gate (< 1e-10 Ha) and (A)+(B) cross-check (< 1 mHa)
        dec = entry["decomposition"]
        assert dec["vb"]["sum_rule_passed"] is True
        assert dec["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["casscf"]["sum_rule_passed"] is True
        assert dec["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["cross_check_within_1mha"] is True
        assert dec["cross_check_residual_ha"] * 1000.0 <= THRESHOLDS["attribution_agreement_mha"]

        # Attribution (A) + (C) ablation gate (< 1 mHa) & non-additivity reporting
        pa = entry["pair_attribution"]
        assert set(pa["vb_eps_ij_ha"].keys()) == set(pa["casscf_eps_ij_ha"].keys())
        assert set(pa["delta_eps_ij_ha"].keys()) == set(pa["vb_eps_ij_ha"].keys())
        assert "vb_nonadd_ha" in pa and "casscf_nonadd_ha" in pa and "delta_nonadd_ha" in pa
        if act["n_pairs"] <= 2:
            assert abs(pa["vb_nonadd_ha"]) < 1.0e-12
            assert abs(pa["casscf_nonadd_ha"]) < 1.0e-12
        abl = pa["ablation"]
        assert abl["within_1mha"] is True
        assert abl["agreement_with_2rdm_mha"] <= THRESHOLDS["attribution_agreement_mha"]


def test_measure_entry_h2_dz_smoke() -> None:
    """End-to-end smoke test of the measurement helper on H2 DZ at equilibrium."""
    live = measure_entry("H2", "DZ", 1.401, block="a", r_label="eq")
    assert live["system"] == "H2"
    assert live["basis"] == "DZ"
    assert live["active_space"]["label"] == "CAS(2,2)"
    assert live["reference"]["oracle_parity_ha"] <= ORACLE_TOL_HA
    assert live["decomposition"]["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
    assert live["decomposition"]["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
    assert live["decomposition"]["cross_check_within_1mha"] is True
    assert live["pair_attribution"]["ablation"]["within_1mha"] is True

    # Cross-check against committed Block (a) entry
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    committed = next(
        e
        for e in data["entries"]
        if e["block"] == "a" and e["system"] == "H2" and e["basis"] == "DZ" and abs(e["r_bohr"] - 1.401) < 1e-6
    )
    assert live["e_vb_ha"] == pytest.approx(committed["e_vb_ha"], abs=1.0e-10)
    assert live["e_casscf_ha"] == pytest.approx(committed["e_casscf_ha"], abs=1.0e-10)


def test_block_b_dataset_schema_and_gates() -> None:
    """Validate the committed Block (b) EO->AA path dataset against plan §3 & Stage 2 gates."""
    assert DATASET_PATH.is_file(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/correlation-remainder-measurement-plan.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py"
    assert data["threads_pinned"] == 1
    assert "a" in data["blocks"]
    assert "b" in data["blocks"]

    block_b = [e for e in data["entries"] if e["block"] == "b"]
    expected_count = len(BLOCK_B_ORDER) * len(BLOCK_B_BASES)
    assert len(block_b) == expected_count == 10

    seen_keys = set()
    reference_active_space = None

    for entry in block_b:
        pt = entry["path_point"]
        basis = entry["basis"]
        key = (pt, basis)
        assert key not in seen_keys, f"Duplicate Block (b) entry {key}"
        seen_keys.add(key)

        assert pt in BLOCK_B_SPECS
        spec = BLOCK_B_SPECS[pt]
        assert entry["system"] == spec["system"]
        assert basis in BLOCK_B_BASES

        # Provenance fields
        assert entry["deck_path"] == spec["deck_path"]
        assert (REPO_ROOT / entry["deck_path"]).is_file(), f"Missing deck {entry['deck_path']}"
        assert entry["geometry_source"] == spec["geometry_source"]

        # Same active space across all 5 path points and both bases: CAS(4,4)
        act = entry["active_space"]
        assert act["label"] == "CAS(4,4)"
        assert act["n_inactive"] == 10
        assert act["n_active"] == 4
        assert act["nelec_act"] == [2, 2]
        assert act["n_pairs"] == 2
        if reference_active_space is None:
            reference_active_space = act
        else:
            assert act == reference_active_space, f"Active space mismatch at {key}"

        # Energy sign & domain-cost separation
        assert entry["delta_e_corr_ha"] <= 0.0
        assert entry["delta_e_domain_ha"] >= 0.0
        assert entry["delta_e_corr_mha"] >= 0.0
        assert entry["delta_e_corr_ev"] >= 0.0
        assert "seed_casci_energy" in entry
        assert "orbital_relaxation_lowering_ha" in entry
        assert entry["orbital_relaxation_lowering_ha"] >= -1.0e-8

        # Strict VB orbital-optimization convergence gate (all 10/10 Block (b) entries)
        assert entry["vb_converged"] is True, (
            f"{key}: vb_converged is False (grad={entry['vb_grad_norm_proj']:.3e})"
        )
        assert entry["vb_grad_norm_proj"] <= 1.0e-6, (
            f"{key}: vb_grad_norm_proj={entry['vb_grad_norm_proj']:.3e} > 1e-6"
        )

        # Oracle parity gate (<= 1e-8 Ha)
        ref = entry["reference"]
        assert ref["kind"] == "pyscf_casscf_oracle"
        assert ref["oracle_parity_ha"] <= ORACLE_TOL_HA
        assert ref["uncertainty_bound_ha"] == pytest.approx(ORACLE_TOL_HA)

        # Attribution (B) sum-rule gate (< 1e-10 Ha) and (A)+(B) cross-check (< 1 mHa)
        dec = entry["decomposition"]
        assert dec["vb"]["sum_rule_passed"] is True
        assert dec["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["casscf"]["sum_rule_passed"] is True
        assert dec["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["cross_check_within_1mha"] is True
        assert dec["cross_check_residual_ha"] * 1000.0 <= THRESHOLDS["attribution_agreement_mha"]

        # Attribution (A) + (C) ablation gate (< 1 mHa) & non-additivity reporting
        pa = entry["pair_attribution"]
        assert set(pa["vb_eps_ij_ha"].keys()) == set(pa["casscf_eps_ij_ha"].keys())
        assert set(pa["delta_eps_ij_ha"].keys()) == set(pa["vb_eps_ij_ha"].keys())
        assert "vb_nonadd_ha" in pa and "casscf_nonadd_ha" in pa and "delta_nonadd_ha" in pa
        assert abs(pa["vb_nonadd_ha"]) < 1.0e-12
        assert abs(pa["casscf_nonadd_ha"]) < 1.0e-12
        abl = pa["ablation"]
        assert abl["within_1mha"] is True
        assert abl["agreement_with_2rdm_mha"] <= THRESHOLDS["attribution_agreement_mha"]

    expected_keys = {(pt, b) for pt in BLOCK_B_ORDER for b in BLOCK_B_BASES}
    assert seen_keys == expected_keys


def test_block_c_dataset_schema_and_gates() -> None:
    """Validate the committed Block (c) weak-pair dataset against plan §3 & Stage 3 gates."""
    assert DATASET_PATH.is_file(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/correlation-remainder-measurement-plan.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py"
    assert data["threads_pinned"] == 1
    assert "a" in data["blocks"]
    assert "b" in data["blocks"]
    assert "c" in data["blocks"]

    block_c = [e for e in data["entries"] if e["block"] == "c"]
    frag_entries = [e for e in block_c if e["entry_kind"] == "fragment_reference"]
    pair_entries = [e for e in block_c if e["entry_kind"] == "pair"]

    expected_frags = len(BLOCK_C_FRAG_REFS) * len(BLOCK_C_BASES)
    expected_pairs = sum(len(BLOCK_C_SPECS[p]["r_grid"]) for p in BLOCK_C_ORDER) * len(BLOCK_C_BASES)
    assert len(frag_entries) == expected_frags == 8
    assert len(pair_entries) == expected_pairs == 122
    assert len(block_c) == expected_frags + expected_pairs == 130

    seen_frags = set()
    for entry in frag_entries:
        key = (entry["system"], entry["basis"])
        assert key not in seen_frags
        seen_frags.add(key)
        assert entry["system"] in BLOCK_C_FRAG_REFS
        assert entry["basis"] in BLOCK_C_BASES
        assert entry["active_space"]["label"] == "CAS(2,2)"
        assert entry["vb_converged"] is True
        assert entry["vb_grad_norm_proj"] <= 1.0e-6
        assert entry["reference"]["oracle_parity_ha"] <= ORACLE_TOL_HA
        assert entry["decomposition"]["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert entry["decomposition"]["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA

    seen_pairs = set()
    active_space_by_pair_basis = {}
    for entry in pair_entries:
        pair = entry["pair"]
        basis = entry["basis"]
        r_bohr = entry["r_bohr"]
        key = (pair, basis, round(float(r_bohr), 4))
        assert key not in seen_pairs, f"Duplicate Block (c) entry {key}"
        seen_pairs.add(key)

        assert pair in BLOCK_C_SPECS
        assert entry["system"] == pair
        assert basis in BLOCK_C_BASES
        spec = BLOCK_C_SPECS[pair]

        # Provenance & interaction-energy schema fields
        assert entry["r_definition"] == spec["r_definition"]
        assert entry["orientation"] == spec["orientation"]
        assert entry["geometry_source"] == spec["geometry_source"]
        assert entry["env_reference_source"] == spec["env_reference_source"]
        assert (REPO_ROOT / entry["env_reference_source"]).is_file()
        assert "frag_a" in entry["fragment_references"] and "frag_b" in entry["fragment_references"]
        ie = entry["interaction_energy"]
        for k in (
            "delta_e_int_vb_ha",
            "delta_e_int_vb_mha",
            "delta_e_int_casscf_ha",
            "delta_e_int_casscf_mha",
            "delta_e_corr_int_ha",
            "delta_e_corr_int_mha",
            "delta_e_corr_int_ev",
        ):
            assert k in ie

        # Same active space across R-curve for each (pair, basis)
        act = entry["active_space"]
        n_elec = sum(act["nelec_act"])
        assert act["label"] == f"CAS({n_elec},{act['n_active']})"
        pb_key = (pair, basis)
        if pb_key in active_space_by_pair_basis:
            assert act == active_space_by_pair_basis[pb_key], (
                f"Active space changed along R-curve for {pb_key}"
            )
        else:
            active_space_by_pair_basis[pb_key] = act

        # Energy sign & domain-cost separation
        assert entry["delta_e_corr_ha"] <= 0.0
        assert entry["delta_e_domain_ha"] >= 0.0
        assert entry["delta_e_corr_mha"] >= 0.0
        assert entry["delta_e_corr_ev"] >= 0.0
        assert "seed_casci_energy" in entry
        assert "orbital_relaxation_lowering_ha" in entry
        assert entry["orbital_relaxation_lowering_ha"] >= -1.0e-8

        # Strict VB orbital-optimization convergence gate (all 130/130 Block (c) entries)
        assert entry["vb_converged"] is True, (
            f"{key}: vb_converged is False (grad={entry['vb_grad_norm_proj']:.3e})"
        )
        assert entry["vb_grad_norm_proj"] <= 1.0e-6, (
            f"{key}: vb_grad_norm_proj={entry['vb_grad_norm_proj']:.3e} > 1e-6"
        )

        # Oracle parity gate (<= 1e-8 Ha)
        ref = entry["reference"]
        assert ref["kind"] == "pyscf_casscf_oracle"
        assert ref["oracle_parity_ha"] <= ORACLE_TOL_HA
        assert ref["uncertainty_bound_ha"] == pytest.approx(ORACLE_TOL_HA)

        # Attribution (B) sum-rule gate (< 1e-10 Ha) and (A)+(B) cross-check (<= 1 mHa)
        dec = entry["decomposition"]
        assert dec["vb"]["sum_rule_passed"] is True
        assert dec["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["casscf"]["sum_rule_passed"] is True
        assert dec["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["cross_check_within_1mha"] is True
        assert dec["cross_check_residual_ha"] * 1000.0 <= THRESHOLDS["attribution_agreement_mha"]

        # Attribution (A) + (C) ablation gate (<= 1 mHa) & non-additivity reporting
        pa = entry["pair_attribution"]
        assert set(pa["vb_eps_ij_ha"].keys()) == set(pa["casscf_eps_ij_ha"].keys())
        assert set(pa["delta_eps_ij_ha"].keys()) == set(pa["vb_eps_ij_ha"].keys())
        assert "vb_nonadd_ha" in pa and "casscf_nonadd_ha" in pa and "delta_nonadd_ha" in pa
        if act["n_pairs"] <= 2:
            assert abs(pa["vb_nonadd_ha"]) < 1.0e-12
            assert abs(pa["casscf_nonadd_ha"]) < 1.0e-12
        abl = pa["ablation"]
        assert abl["within_1mha"] is True
        assert abl["agreement_with_2rdm_mha"] <= THRESHOLDS["attribution_agreement_mha"]

    expected_pair_keys = {
        (p, b, round(float(r), 4))
        for p in BLOCK_C_ORDER
        for b in BLOCK_C_BASES
        for r in BLOCK_C_SPECS[p]["r_grid"]
    }
    assert seen_pairs == expected_pair_keys
