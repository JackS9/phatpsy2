"""Stage 4 verification tests for multi-valence-config CI showcase, library state & docs (R10-R12)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.showcase_dataset import validate_showcase_dataset
from phatpsy.spectator_library import check_entry_validity
from phatpsy.spectator_library_match import MatchQuery, match_spectator_library
from phatpsy.spectator_library_store import (
    InMemoryArtifactStore,
    InMemorySpectatorIndexStore,
    SpectatorLibrary,
)
from phatpsy.state import EmbeddedAtomState
from phatpsy.valence_config_ci import build_multi_config_ni_vb_specs
from phatpsy.vb_driver import run_localized_vb
from tools._tm_showcase_common import FCC_NI_R_NN_BOHR
from tools.check_tutorial_sync import check_tutorial_sync

REPO_ROOT = Path(__file__).resolve().parent.parent
BULK_NI_PATH = REPO_ROOT / "data" / "showcase" / "bulk_ni_showcase.json"
MC_DECK_PATH = REPO_ROOT / "examples" / "Ni13_bulk_multi_config_localized_vb.yaml"
MC_STATE_PATH = REPO_ROOT / "data" / "showcase" / "states" / "ni_bulk_multi_config_oh_bath_sz.json"

EXPECTED_MC_RUNGS = (
    "mc_ni2_cas20_12_sz",
    "mc_ni2_cas20_12_dz_soc",
    "mc_ni1_ni12_oh_bath_sz",
    "mc_ni1_ni12_oh_bath_mc_pdft_sz",
    "mc_ni1_ni12_oh_bath_soc_sz",
)


def test_bulk_ni_multi_config_showcase_preserves_baselines_and_validates() -> None:
    assert BULK_NI_PATH.is_file()
    data = json.loads(BULK_NI_PATH.read_text(encoding="utf-8"))
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors: {errors}"

    # Preservation invariant: exact 10 frozen baselines (0..9) + 3 single-config super-cycle rungs (10..12)
    rungs = data["rungs"]
    assert len(rungs) >= 13 + len(EXPECTED_MC_RUNGS)
    assert rungs[8]["rung_id"] == "oo_mc_pdft_strict_dzp_mixed"
    assert rungs[10]["rung_id"] == "sc_l0_strict_1c_sz"
    assert rungs[11]["rung_id"] == "sc_lvb_szp_mixed"
    assert rungs[12]["rung_id"] == "sc_mc_pdft_szp_mixed"

    by_id = {r["rung_id"]: r for r in rungs}
    for rid in EXPECTED_MC_RUNGS:
        assert rid in by_id, f"Missing Stage 4 rung {rid}"
        r = by_id[rid]
        assert r["is_reference"] is False
        obs = r["observables"]

        # Exact EDA sum rule
        eda = obs["eda"]
        assert eda["sum_rule_passed"] is True
        assert eda["sum_rule_residual_ha"] <= 1.0e-8

        # Exact shell-spin and total moment sum rules
        sm = obs["shell_spin_moments"]
        assert sm["sum_rule_residual"] <= 1.0e-12
        assert abs(sm["mu_total"] - (sm["mu_spin_total"] + sm["mu_orbital"])) <= 1.0e-7

        # Honest gate status: QDPT-SOC only unlocks total_moment_gate_status='evaluated'
        if rid.endswith("_soc") or "_soc_" in rid:
            assert obs["orbital_moment_model"] == "qdpt_soc_somf"
            assert obs["total_moment_gate_status"] == "evaluated"
            assert "qdpt_soc" in obs
            assert "benchmark_gate" in obs
            assert obs["benchmark_gate"]["benchmark_total_mu_b"] == 0.61
        else:
            assert obs["orbital_moment_model"] == "absent_no_soc"
            assert obs["total_moment_gate_status"] == "blocked_on_soc"
            assert obs["shell_spin_moments"]["mu_orbital"] == 0.0

        # Variational spin-sector scan selection honesty
        if "spin_sector_scan" in obs:
            scan = obs["spin_sector_scan"]
            assert scan["selection_rule"] == "variational_min_energy"
            cands = scan["candidates"]
            conv_cands = [c for c in cands if c["converged"]]
            pool = conv_cands if conv_cands else cands
            best = min(pool, key=lambda c: (round(c["energy_ha"], 10), c["net_spin"]))
            assert scan["selected_net_spin"] == best["net_spin"]

        # Weight sum rule & Jo & Sawatzky provenance note
        vcw = obs["valence_config_weights"]
        assert abs(vcw["weight_sum"] - 1.0) <= 1.0e-8
        assert "Jo & Sawatzky" in vcw["provenance_note"]

    # Contract C1: MC-PDFT evaluated cleanly atop oh_6orb VB reference
    r_vb = by_id["mc_ni1_ni12_oh_bath_sz"]["observables"]
    r_pdft = by_id["mc_ni1_ni12_oh_bath_mc_pdft_sz"]["observables"]
    assert r_pdft["correlation_family"] == "mc_pdft"
    assert abs(r_pdft["vb_reference_energy_ha"] - r_vb["vb_reference_energy_ha"]) <= 1.0e-4
    assert r_pdft["total_energy_ha"] < r_pdft["vb_reference_energy_ha"]

    # Stage 4 provenance completeness
    mc_prov = data["provenance"]["multi_valence_config_ci"]
    bc = mc_prov["benchmark_contract"]
    assert bc["total_mu_b"] == 0.61 and bc["tol_mu_b"] == 0.01
    assert bc["reported_components"]["mu_3d_spin"] == 0.656
    assert bc["reported_components"]["mu_orbital"] == 0.055
    assert bc["reported_components"]["mu_cond_spin"] == -0.105
    assert "model_derived" in bc["jo_sawatzky_status"]

    bl_sz = mc_prov["bovb_breathing_leg"]["SZ"]
    bl_dz = mc_prov["bovb_breathing_leg"]["DZ"]
    assert abs(bl_sz["breathing_gap_shift_ev"]) <= 1.0e-8
    assert bl_dz["breathing_gap_shift_ev"] < -1.0

    ni3f_dz = mc_prov["nist_ni_3f_oracle"]["DZ"]
    assert ni3f_dz["degeneracies"] == [9, 7, 5]
    assert ni3f_dz["e_3f3_cm"] is not None and ni3f_dz["e_3f2_cm"] is not None
    assert 0.0 < ni3f_dz["e_3f3_cm"] < ni3f_dz["e_3f2_cm"]

    gr = mc_prov["restricted_config_ni4_guardrail"]
    assert gr["full_cas_40_24_dets_2sz0"] == 112996225
    assert gr["restricted_h1_q0_2sz0_dets"] < gr["restricted_h2_q1_2sz0_dets"] < gr["full_cas_40_24_dets_2sz0"]
    assert "where_ran" in mc_prov
    assert "honest_gap_disclosure" in mc_prov


def test_exported_multi_config_oh_bath_state_valid_and_matchable() -> None:
    assert MC_STATE_PATH.is_file()
    raw = json.loads(MC_STATE_PATH.read_text(encoding="utf-8"))
    entry = EmbeddedAtomState.from_dict(raw)
    assert entry.schema_version == "2.0"

    rep = check_entry_validity(entry, role="frozen")
    assert rep.valid is True, f"Entry failed R5 checks: {rep.hard_reasons}"

    sp = entry.provenance["spin"]
    assert sp["orbital_moment_model"] == "qdpt_soc_somf"
    assert sp["total_moment_gate_status"] == "evaluated"
    assert "mu_total" in sp and math.isfinite(float(sp["mu_total"]))
    assert "valence_config_weights" in entry.provenance["electronic_structure"]

    lib = SpectatorLibrary(
        index_store=InMemorySpectatorIndexStore(),
        artifact_store=InMemoryArtifactStore(),
    )
    lib.add(entry)
    hits = match_spectator_library(
        lib,
        MatchQuery(
            element="Ni",
            site_class="bulk",
            basis_name="SZ",
            spin_mode=("emergent_polarized" if abs(float(entry.net_spin)) > 1.0e-3 else "closed_shell"),
            role="frozen",
        ),
    )
    assert len(hits) == 1


def test_multi_config_companion_deck_yaml_roundtrip() -> None:
    assert MC_DECK_PATH.is_file()
    deck = CalculationDeck.from_yaml(MC_DECK_PATH)
    rt = CalculationDeck.from_yaml(deck.to_yaml())
    assert compute_canonical_deck_hash(deck) == compute_canonical_deck_hash(rt)
    assert deck.control.entangled_bath == "oh_6orb"
    assert deck.control.spectator_projector_mode == "core_smooth_pauli"
    assert deck.control.spin_sector_scan == [0, 2, 4]
    assert len(deck.geometry) == 13


def test_ni2_cas20_12_sz_reproduction_parity() -> None:
    """Re-run Ni2 CAS(20e,12o) SZ spin-sector scan and match committed showcase rung."""
    data = json.loads(BULK_NI_PATH.read_text(encoding="utf-8"))
    ref = next(r for r in data["rungs"] if r["rung_id"] == "mc_ni2_cas20_12_sz")

    half_r = 0.5 * FCC_NI_R_NN_BOHR
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, -half_r], basis="SZ", active=True, spin="up"),
        AtomConfig(id="Ni2", element="Ni", xyz=[0.0, 0.0, +half_r], basis="SZ", active=True, spin="up"),
    ]
    specs = build_multi_config_ni_vb_specs(atoms, domain_mode="bond_local", include_cores=False)
    dk = CalculationDeck(
        title="Ni2 CAS(20e,12o) SZ parity",
        geometry=atoms,
        control=ControlConfig(
            method="localized_vb",
            default_basis="SZ",
            integral_backend="sto_ng",
            sto_ng_primitives=6,
            core_embedding="exact_backprojected",
            vb_orbital_specs=specs,
            spin_sector_scan=[0, 2, 4],
            optimize_orbitals=True,
            max_cycles=30,
            convergence=1.0e-5,
            soc_mode="none",
        ),
    )
    res = run_localized_vb(dk, quiet=True)
    obs = ref["observables"]
    assert abs(float(res["total_energy"]) - float(obs["total_energy_ha"])) <= 1.0e-5
    # Ni2 CAS(20e,12o) in SZ has an exact S=2 quintet ground multiplet (2*S_z = 0, 2, 4
    # degenerate to ~2.2e-9 Ha at OO grad_tol=1e-5); verify cross-BLAS invariants instead
    # of assuming which degenerate M_S component wins a 1e-10 Ha tie-breaker.
    ref_cands = {int(c["net_spin"]): float(c["energy_ha"]) for c in obs["spin_sector_scan"]["candidates"]}
    res_cands = {int(c["net_spin"]): float(c["energy_ha"]) for c in res["spin_sector_scan"]["candidates"]}
    assert set(res_cands.keys()) == set(ref_cands.keys())
    for ns, e_ref in ref_cands.items():
        assert abs(res_cands[ns] - e_ref) <= 1.0e-5
    min_e = min(res_cands.values())
    sel_spin = int(res["spin_sector_scan"]["selected_net_spin"])
    assert abs(res_cands[sel_spin] - min_e) <= 1.0e-7
    ssm = res["shell_spin_moments"]["per_atom_mean"]
    assert abs((float(ssm["mu_3d_spin"]) + float(ssm["mu_cond_spin"])) - 0.5 * sel_spin) <= 1.0e-6
    assert abs(float(ssm["mu_cond_spin"]) - float(obs["shell_spin_moments"]["mu_cond_spin"])) <= 1.0e-4
    vcw = res["valence_config_weights"]["per_atom"]["Ni1"]["d_weights"]
    assert abs(float(vcw.get("d8", 0.0)) - float(obs["valence_config_weights"]["w_d8"])) <= 1.0e-4


def test_tutorial_sync_remains_clean() -> None:
    report = check_tutorial_sync(REPO_ROOT)
    assert report.ok, f"Tutorial sync drift: {report.findings}"
