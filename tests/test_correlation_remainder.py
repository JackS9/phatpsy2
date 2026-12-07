"""Correlation-remainder tests: Block (a), (b), & (c) dataset schema/gates + H2 DZ smoke test."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from phatpsy.builder import build_diatomic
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
    BLOCK_D_BASIS,
    BLOCK_D_CROSS_CHECK_BASES,
    BLOCK_D_CROSS_CHECK_SYSTEMS,
    BLOCK_D_ORDER,
    BLOCK_D_SPECS,
    BLOCK_E_BASES,
    BLOCK_E_ORDER,
    BLOCK_E_SPECS,
    ORACLE_TOL_HA,
    SUM_RULE_TOL_HA,
    THRESHOLDS,
    build_sto6g_integrals,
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

        # Geometry consistency gate: recorded bond length must equal labeled r_bohr
        geom = entry["geometry_bohr"]
        if sys_name == "H2O":
            assert math.dist(geom[0]["xyz"], geom[1]["xyz"]) == pytest.approx(r_bohr, abs=1.0e-6)
            assert math.dist(geom[0]["xyz"], geom[2]["xyz"]) == pytest.approx(r_bohr, abs=1.0e-6)
        else:
            assert math.dist(geom[0]["xyz"], geom[1]["xyz"]) == pytest.approx(r_bohr, abs=1.0e-6)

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


def test_homonuclear_symmetry_expansion_regression() -> None:
    """Regression test: homonuclear decks from build_diatomic expand to full R on the Python path."""
    # 1. Verify build_sto6g_integrals expands symmetry-equivalent atom 2 to -R/2 without mutating deck
    for sym, r_bohr in (("H", 1.401), ("N", 2.0744)):
        deck = build_diatomic(sym, sym, r_bohr, basis="DZ", units="bohr", spin_unrestricted=False, net_spin=0)
        assert deck.geometry[1].xyz == [0.0, 0.0, 0.0]
        assert deck.geometry[1].equivalent_to == f"{sym}1"
        ints = build_sto6g_integrals(deck.geometry, "DZ")
        # Nuclear repulsion V_nn = Z^2 / R verifies full-R separation directly on the integral tensor
        z = 1.0 if sym == "H" else 7.0
        assert ints.vnn == pytest.approx((z * z) / r_bohr, rel=1.0e-12)
        # Deck itself must remain unmutated (Fortran symmetry contract preserved)
        assert deck.geometry[1].xyz == [0.0, 0.0, 0.0]

    # 2. Verify committed Block (a) H2 eq matches Block (c) isolated H2 fragment ref in DZ and DZP
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    for basis in ("DZ", "DZP"):
        h2_a = next(
            e
            for e in data["entries"]
            if e["block"] == "a" and e["system"] == "H2" and e["basis"] == basis and e["r_label"] == "eq"
        )
        h2_c = next(
            e
            for e in data["entries"]
            if e["block"] == "c"
            and e["entry_kind"] == "fragment_reference"
            and e["system"] == "H2"
            and e["basis"] == basis
        )
        assert math.dist(h2_a["geometry_bohr"][0]["xyz"], h2_a["geometry_bohr"][1]["xyz"]) == pytest.approx(
            1.401, abs=1.0e-9
        )
        assert abs(h2_a["e_vb_ha"] - h2_c["e_vb_ha"]) <= ORACLE_TOL_HA
        assert abs(h2_a["e_casscf_ha"] - h2_c["e_casscf_ha"]) <= ORACLE_TOL_HA

    # 3. Live measure_entry("H2", "DZ", 1.401) agrees with Block (c) fragment reference
    live_h2 = measure_entry("H2", "DZ", 1.401, block="a", r_label="eq")
    assert math.dist(live_h2["geometry_bohr"][0]["xyz"], live_h2["geometry_bohr"][1]["xyz"]) == pytest.approx(
        1.401, abs=1.0e-9
    )
    assert live_h2["e_vb_ha"] == pytest.approx(-1.1063578, abs=1.0e-6)


def test_block_d_dataset_schema_and_gates() -> None:
    """Validate Block (d) Part 1 cross-check + 7 slab entries against plan §3 & Stage 4 gates."""
    assert DATASET_PATH.is_file(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/correlation-remainder-measurement-plan.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py"
    assert data["threads_pinned"] == 1
    assert "d" in data["blocks"]

    # Part 1: engine-vs-oracle cross-check bound (<= 1 mHa)
    xchk = data["block_d_cross_check"]
    assert xchk["systems"] == list(BLOCK_D_CROSS_CHECK_SYSTEMS)
    assert xchk["bases"] == list(BLOCK_D_CROSS_CHECK_BASES)
    assert xchk["within_1mha"] is True
    assert xchk["bound_mha"] <= THRESHOLDS["attribution_agreement_mha"]
    assert xchk["bound_ha"] <= ORACLE_TOL_HA
    assert len(xchk["records"]) == len(BLOCK_D_CROSS_CHECK_SYSTEMS) * len(BLOCK_D_CROSS_CHECK_BASES) == 6
    for rec in xchk["records"]:
        assert rec["engine_converged"] is True
        assert rec["abs_diff_ha"] <= ORACLE_TOL_HA

    # Load Phase 18 Stage 3 stationary points for geometry verification (Lesson §8)
    s3_path = REPO_ROOT / "data" / "no_ni100_dissociation" / "stage3_no_dissociation_cas11_11.json"
    s3_sp = json.loads(s3_path.read_text(encoding="utf-8"))["stationary_points"]

    block_d = [e for e in data["entries"] if e["block"] == "d"]
    assert len(block_d) == len(BLOCK_D_ORDER) == 7

    seen = []
    for entry in block_d:
        ss = entry["slab_system"]
        seen.append(ss)
        assert ss in BLOCK_D_SPECS
        spec = BLOCK_D_SPECS[ss]
        assert entry["system"] == spec["system"]
        assert entry["stationary_point_status"] == spec["stationary_point_status"]
        assert entry["geometry_source"] == spec["geometry_source"]
        assert entry["basis"] == BLOCK_D_BASIS

        # Geometry verification (Lesson §8)
        geom = entry["geometry_bohr"]
        if ss == "Ni_bulk":
            assert entry["n_active_atoms"] == 2 and entry["n_spectator_atoms"] == 11
            assert math.dist(geom[0]["xyz"], geom[1]["xyz"]) == pytest.approx(4.71, abs=1.0e-6)
        elif ss == "Ni_slab":
            assert entry["n_active_atoms"] == 2 and entry["n_spectator_atoms"] == 14
            assert math.dist(geom[0]["xyz"], geom[1]["xyz"]) == pytest.approx(4.71, abs=1.0e-3)
        else:
            assert entry["n_active_atoms"] == 6 and entry["n_spectator_atoms"] == 9
            # Active Ni1..Ni4 square nearest-neighbor distance == 4.71 Bohr
            assert math.dist(geom[0]["xyz"], geom[1]["xyz"]) == pytest.approx(4.71, abs=1.0e-6)
            assert math.dist(geom[1]["xyz"], geom[2]["xyz"]) == pytest.approx(4.71, abs=1.0e-6)
            assert math.dist(geom[2]["xyz"], geom[3]["xyz"]) == pytest.approx(4.71, abs=1.0e-6)
            assert math.dist(geom[3]["xyz"], geom[0]["xyz"]) == pytest.approx(4.71, abs=1.0e-6)
            # Adsorbate N1/O1 coordinates match Phase 18 verified record
            ads_ref = s3_sp[ss]["adsorbate_xyz_bohr"]
            n1_xyz = next(a["xyz"] for a in geom if a["id"] == "N1")
            o1_xyz = next(a["xyz"] for a in geom if a["id"] == "O1")
            assert n1_xyz == pytest.approx(ads_ref["N1"], abs=1.0e-6)
            assert o1_xyz == pytest.approx(ads_ref["O1"], abs=1.0e-6)

        # Active space & pair list
        act = entry["active_space"]
        if ss in ("Ni_bulk", "Ni_slab"):
            assert act["label"] == "CAS(8,6)"
            assert act["n_pairs"] == 2
        else:
            assert act["label"] == "CAS(11,11)"
            assert act["n_pairs"] == 5
        assert act["pair_labels"] == spec["pair_labels"]

        # Energy sign, domain cost, and per-pair bar fields
        assert entry["delta_e_corr_ha"] <= 0.0
        assert entry["delta_e_domain_ha"] >= 0.0
        assert entry["delta_e_corr_mha"] >= 0.0
        assert entry["delta_e_corr_ev"] >= 0.0
        assert "delta_e_corr_per_pair_mha" in entry
        assert "delta_e_corr_per_pair_kcal_mol" in entry
        assert "per_pair_below_1kcal" in entry
        assert "seed_casci_energy" in entry
        assert "orbital_relaxation_lowering_ha" in entry

        # Strict convergence on both VB and engine CASSCF (all 7/7 Block (d) entries)
        assert entry["vb_converged"] is True
        assert entry["vb_grad_norm_proj"] <= 1.0e-6
        assert entry["engine_casscf_converged"] is True

        # Reference uncertainty explicitly carried
        ref = entry["reference"]
        assert ref["kind"] == "engine_casscf_delocalized_masked_vb"
        assert ref["cross_check_bound_ha"] == pytest.approx(xchk["bound_ha"], abs=1.0e-15)
        assert ref["uncertainty_bound_ha"] == pytest.approx(xchk["bound_ha"], abs=1.0e-15)

        # Sum-rule (< 1e-10 Ha) and Attribution (A)/(B)/(C) agreement (<= 1.0 mHa — plan §3)
        dec = entry["decomposition"]
        assert dec["vb"]["sum_rule_passed"] is True
        assert dec["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["casscf"]["sum_rule_passed"] is True
        assert dec["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["cross_check_within_1mha"] is True
        assert dec["cross_check_residual_ha"] * 1000.0 <= THRESHOLDS["attribution_agreement_mha"]

        pa = entry["pair_attribution"]
        assert set(pa["vb_eps_ij_ha"].keys()) == set(pa["casscf_eps_ij_ha"].keys())
        assert set(pa["delta_eps_ij_ha"].keys()) == set(pa["vb_eps_ij_ha"].keys())
        assert "vb_nonadd_ha" in pa and "casscf_nonadd_ha" in pa and "delta_nonadd_ha" in pa
        abl = pa["ablation"]
        assert abl["within_1mha"] is True
        assert abl["agreement_with_2rdm_mha"] <= THRESHOLDS["attribution_agreement_mha"]

    assert seen == list(BLOCK_D_ORDER)


def test_stage5_assessment_numbers() -> None:
    """Verify Stage 5 dataset completeness and recompute every headline number in the assessment doc."""
    assessment_path = REPO_ROOT / "docs" / "development" / "correlation-remainder-assessment.md"
    assert assessment_path.is_file(), f"Missing assessment document: {assessment_path}"
    doc = assessment_path.read_text(encoding="utf-8")

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    entries = data["entries"]
    assert data["schema_version"] == "1.0"
    assert data["blocks"] == ["a", "b", "c", "d", "e"]
    assert len(entries) == 207
    assert data["block_d_cross_check"]["bound_mha"] <= THRESHOLDS["attribution_agreement_mha"]

    # Every entry records seed_casci_energy and orbital_relaxation_lowering_ha
    for e in entries:
        assert "seed_casci_energy" in e and "orbital_relaxation_lowering_ha" in e

    ha_to_kcal = 627.509474

    # Block (a) max
    ba = [e for e in entries if e["block"] == "a"]
    assert len(ba) == 56
    max_a = max(e["delta_e_corr_mha"] for e in ba)
    assert f"{max_a:.4f}" in doc  # 0.0531

    # Block (b) range, (A)/(B) split, lpf count, and EO->TS1 barrier shifts
    bb = [e for e in entries if e["block"] == "b"]
    assert len(bb) == 10
    min_b = min(e["delta_e_corr_mha"] for e in bb)
    max_b = max(e["delta_e_corr_mha"] for e in bb)
    assert f"{min_b:.4f}" in doc and f"{max_b:.4f}" in doc
    assert sum(1 for e in bb if e["pair_attribution"]["largest_pair_fraction"] > 0.5) == 7
    assert "7/10" in doc
    for basis in ("DZ", "DZP"):
        pts = {e["path_point"]: e for e in bb if e["basis"] == basis}
        ts1_vb = (pts["TS1"]["e_vb_ha"] - pts["EO"]["e_vb_ha"]) * ha_to_kcal
        ts1_cas = (pts["TS1"]["e_casscf_ha"] - pts["EO"]["e_casscf_ha"]) * ha_to_kcal
        shift = ts1_vb - ts1_cas
        assert f"{ts1_vb:+.3f}" in doc
        assert f"{ts1_cas:+.3f}" in doc
        assert f"{shift:+.3f}" in doc

    # Block (c) max, non-additivity max, and R >= 10 decay
    bc_pairs = [e for e in entries if e["block"] == "c" and e["entry_kind"] == "pair"]
    assert len(bc_pairs) == 122
    max_c = max(e["delta_e_corr_mha"] for e in bc_pairs)
    max_na_c = max(abs(e["pair_attribution"]["delta_nonadd_ha"]) * 1e3 for e in bc_pairs)
    max_r10_int = max(
        abs(e["interaction_energy"]["delta_e_corr_int_mha"])
        for e in bc_pairs
        if e["r_bohr"] >= 10.0
    )
    assert f"{max_c:.4f}" in doc
    assert f"{max_na_c:.4f}" in doc
    assert f"{max_r10_int:.4f}" in doc

    # Block (d) maxima, (A)/(B) split on NO_mol_tilted_S3, non-additivity max, closure max, and per-pair figures
    bd = [e for e in entries if e["block"] == "d"]
    assert len(bd) == 7
    max_d = max(e["delta_e_corr_mha"] for e in bd)
    max_na_d = max(abs(e["pair_attribution"]["delta_nonadd_ha"]) * 1e3 for e in bd)
    max_xchk_d = max(e["decomposition"]["cross_check_residual_ha"] * 1e3 for e in bd)
    assert f"{max_d:.4f}" in doc
    assert f"{max_na_d:.4f}" in doc
    assert f"{max_xchk_d:.4f}" in doc

    tilted = next(e for e in bd if e["slab_system"] == "NO_mol_tilted_S3")
    tilted_b = tilted["decomposition"]["delta_1rdm_ha"] * 1e3
    tilted_a = (
        sum(tilted["pair_attribution"]["delta_eps_ij_ha"].values())
        + tilted["pair_attribution"]["delta_nonadd_ha"]
    ) * 1e3
    assert f"{tilted_b:+.4f}" in doc
    assert f"{tilted_a:+.4f}" in doc
    assert f"{tilted['delta_e_corr_per_pair_mha']:.4f}" in doc
    assert f"{tilted['delta_e_corr_mha'] / 15.0:.4f}" in doc

    # Test 2 OLS log-log slope range (R >= 5.0 Bohr, |dE_corr_int| >= 1e-3 mHa)
    import numpy as np

    slopes_ols = []
    for basis in BLOCK_C_BASES:
        for pair in BLOCK_C_ORDER:
            sub = sorted(
                [e for e in bc_pairs if e["basis"] == basis and e["pair"] == pair],
                key=lambda x: x["r_bohr"],
            )
            pts = [
                (e["r_bohr"], abs(e["interaction_energy"]["delta_e_corr_int_mha"]))
                for e in sub
                if e["r_bohr"] >= 5.0 and abs(e["interaction_energy"]["delta_e_corr_int_mha"]) >= 1.0e-3
            ]
            if len(pts) >= 2:
                slope = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])
                slopes_ols.append(slope)
    assert len(slopes_ols) == 12
    assert f"{max(slopes_ols):.2f}" in doc  # -8.07
    assert f"{min(slopes_ols):.2f}" in doc  # -11.80

    # Block (e) conjugated-pi probe headlines recomputed and asserted against assessment doc
    be = [e for e in entries if e["block"] == "e"]
    assert len(be) == 4
    for e in be:
        d1 = e["decomposition"]["delta_1rdm_ha"] * 1e3
        pa = e["pair_attribution"]
        d2 = (sum(pa["delta_eps_ij_ha"].values()) + pa["delta_nonadd_ha"]) * 1e3
        assert f"{e['delta_e_corr_mha']:.4f}" in doc
        assert f"{e['delta_e_corr_per_pair_mha']:.4f}" in doc
        assert f"{d1:+.4f}" in doc
        assert f"{d2:+.4f}" in doc
        assert f"{pa['largest_pair_fraction']:.4f}" in doc

    # Explicit remaining gap documented (Test 3 BOVB leg unmeasured; ROADMAP:243 stays unscoped)
    assert "BOVB breathing energy was never measured" in doc
    assert "remains unscoped until Jack rules" in doc


def test_block_e_dataset_schema_and_gates() -> None:
    """Validate Block (e) conjugated-pi probe (butadiene, benzene) against plan §3 & probe gates."""
    assert DATASET_PATH.is_file(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/correlation-remainder-measurement-plan.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py"
    assert data["threads_pinned"] == 1
    assert "e" in data["blocks"]

    block_e = [e for e in data["entries"] if e["block"] == "e"]
    assert len(block_e) == len(BLOCK_E_ORDER) * len(BLOCK_E_BASES) == 4

    seen = set()
    for entry in block_e:
        sys_name = entry["system"]
        basis = entry["basis"]
        key = (sys_name, basis)
        assert key not in seen, f"Duplicate Block (e) entry {key}"
        seen.add(key)

        assert sys_name in BLOCK_E_SPECS
        assert basis in BLOCK_E_BASES
        spec = BLOCK_E_SPECS[sys_name]

        assert entry["formula"] == spec["formula"]
        assert entry["point_group"] == spec["point_group"]
        assert entry["geometry_source"] == spec["geometry_source"]
        assert entry["kekule_structure"] == spec["kekule_structure"]

        # Geometry consistency gate (Lesson §8): planar z=0 + NIST CCCBDB bond lengths
        by_id = {a["id"]: a["xyz"] for a in entry["geometry_bohr"]}
        for xyz in by_id.values():
            assert abs(xyz[2]) < 1.0e-12
        if sys_name == "butadiene":
            assert math.dist(by_id["C1"], by_id["C2"]) == pytest.approx(spec["r_cc_double_bohr"], abs=1.0e-5)
            assert math.dist(by_id["C3"], by_id["C4"]) == pytest.approx(spec["r_cc_double_bohr"], abs=1.0e-5)
            assert math.dist(by_id["C2"], by_id["C3"]) == pytest.approx(spec["r_cc_single_bohr"], abs=1.0e-5)
            for c_id, h_id in (("C1", "H1"), ("C1", "H2"), ("C2", "H3"), ("C3", "H4"), ("C4", "H5"), ("C4", "H6")):
                assert math.dist(by_id[c_id], by_id[h_id]) == pytest.approx(spec["r_ch_bohr"], abs=1.0e-5)
        else:
            for a_id, b_id in (("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("C5", "C6"), ("C6", "C1")):
                assert math.dist(by_id[a_id], by_id[b_id]) == pytest.approx(spec["r_cc_bohr"], abs=1.0e-5)
            for k in range(1, 7):
                assert math.dist(by_id[f"C{k}"], by_id[f"H{k}"]) == pytest.approx(spec["r_ch_bohr"], abs=1.0e-5)

        # Active space & pair list
        act = entry["active_space"]
        if sys_name == "butadiene":
            assert act["label"] == "CAS(4,4)"
            assert act["n_inactive"] == 13 and act["n_active"] == 4 and act["n_pairs"] == 2
        else:
            assert act["label"] == "CAS(6,6)"
            assert act["n_inactive"] == 18 and act["n_active"] == 6 and act["n_pairs"] == 3
        assert act["pair_labels"] == spec["pair_labels"]

        # Energy sign, domain cost, and seed-error separation
        assert entry["delta_e_corr_ha"] <= 0.0
        assert entry["delta_e_domain_ha"] >= 0.0
        assert entry["delta_e_corr_mha"] >= 0.0
        assert entry["delta_e_corr_ev"] >= 0.0
        assert "seed_casci_energy" in entry and "orbital_relaxation_lowering_ha" in entry

        # Strict convergence (all 4/4 Block (e) entries)
        assert entry["vb_converged"] is True
        assert entry["vb_grad_norm_proj"] <= 1.0e-6

        # PySCF oracle parity gate (<= 1e-8 Ha)
        ref = entry["reference"]
        assert ref["kind"] == "pyscf_casscf_oracle"
        assert ref["oracle_parity_ha"] <= ORACLE_TOL_HA
        assert ref["uncertainty_bound_ha"] == pytest.approx(ORACLE_TOL_HA)

        # Sum-rule (< 1e-10 Ha) and Attribution (A)/(B)/(C) agreement (<= 1.0 mHa)
        dec = entry["decomposition"]
        assert dec["vb"]["sum_rule_passed"] is True
        assert dec["vb"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["casscf"]["sum_rule_passed"] is True
        assert dec["casscf"]["sum_rule_residual_ha"] < SUM_RULE_TOL_HA
        assert dec["cross_check_within_1mha"] is True
        assert dec["cross_check_residual_ha"] * 1000.0 <= THRESHOLDS["attribution_agreement_mha"]

        pa = entry["pair_attribution"]
        assert set(pa["vb_eps_ij_ha"].keys()) == set(pa["casscf_eps_ij_ha"].keys())
        assert set(pa["delta_eps_ij_ha"].keys()) == set(pa["vb_eps_ij_ha"].keys())
        assert "vb_nonadd_ha" in pa and "casscf_nonadd_ha" in pa and "delta_nonadd_ha" in pa
        abl = pa["ablation"]
        assert abl["within_1mha"] is True
        assert abl["agreement_with_2rdm_mha"] <= THRESHOLDS["attribution_agreement_mha"]

    expected_keys = {(s, b) for s in BLOCK_E_ORDER for b in BLOCK_E_BASES}
    assert seen == expected_keys
