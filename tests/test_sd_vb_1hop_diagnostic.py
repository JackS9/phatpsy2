"""Integrity & Guardrail Tests for the 1-Hop SD-VB Diagnostic (D2).

Verifies ``data/diagnostics/sd_vb_1hop_diagnostic.json`` completeness, exact
reuse of committed Step B and Stage 3c strict-mask baselines, EO -> TS1 barrier
recomputation, Lowdin tail-weight bounds, and confirms that no production
defaults were modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.correlation_remainder import HARTREE_TO_KCAL
from phatpsy.masked_trust_region import DEFAULT_MAX_REF_RISE_HA, MaskedTrustRegionConfig
from phatpsy.schema import ControlConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
DIAG_JSON = REPO_ROOT / "data/diagnostics/sd_vb_1hop_diagnostic.json"
STEP_B_JSON = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
STAGE3C_JSON = REPO_ROOT / "data/diagnostics/pair_domain_pt2_stage3c_validation.json"


def test_sd_vb_1hop_defaults_unchanged() -> None:
    """Guardrail: diagnostic PR changes zero production defaults."""
    assert DEFAULT_MAX_REF_RISE_HA == pytest.approx(0.05)
    assert MaskedTrustRegionConfig().max_ref_rise_ha == pytest.approx(0.05)
    ctrl = ControlConfig()
    assert ctrl.pt2_max_ref_rise_ha == pytest.approx(0.05)
    assert ctrl.pt2_orbital_feedback is False
    assert ctrl.pt2_method is None


def test_sd_vb_1hop_diagnostic_dataset_integrity() -> None:
    """Verify schema, completeness, baseline reuse, barriers, and tail weights."""
    assert DIAG_JSON.exists(), f"Missing {DIAG_JSON}"
    data = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    step_b = json.loads(STEP_B_JSON.read_text(encoding="utf-8"))
    stage3c = json.loads(STAGE3C_JSON.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["threads_pinned"] == 1
    assert data["defaults_unchanged"] is True
    assert data["primary_functional"] == "ftpbe"

    # Block (b) OO-MC-PDFT: 5 DZ x 3 variants (strict/1hop/2hop) + 5 DZP x 2 variants (strict/1hop) = 25
    assert len(data["block_b_oo_mc_pdft"]) == 25
    by_mc = {(r["path_point"], r["basis"], r["mask_variant"]): r for r in data["block_b_oo_mc_pdft"]}
    assert len(by_mc) == 25

    # Block (b) OO-PT2: 10 strict + 10 1hop = 20
    assert len(data["block_b_oo_pt2"]) == 20
    by_pt2 = {(r["path_point"], r["basis"], r["mask_variant"]): r for r in data["block_b_oo_pt2"]}
    assert len(by_pt2) == 20

    # Verify exact reuse of Step B strict OO-MC-PDFT baselines
    by_sb = {(r["path_point"], r["basis"]): r for r in step_b["block_b"]}
    for (pt, basis), rsb in by_sb.items():
        r = by_mc[(pt, basis, "strict")]
        assert r["reused_baseline"] is True
        assert r["e_pdft_final_ha"] == pytest.approx(rsb["oo_ftpbe_vb"]["e_pdft_final_ha"], abs=1.0e-12)
        assert r["delta_e_loc_vs_oo_cas_mha"] == pytest.approx(rsb["delta_e_loc_vs_oo_cas_mha"], abs=1.0e-12)
        assert r["tail_weights"]["mean_tail_weight_valence"] == pytest.approx(0.0, abs=1.0e-12)

    # Verify exact reuse of Stage 3c strict OO-PT2 baselines
    by_3c = {(r["path_point"], r["basis"]): r for r in stage3c["block_b"]}
    for (pt, basis), r3c in by_3c.items():
        r = by_pt2[(pt, basis, "strict")]
        assert r["reused_baseline"] is True
        assert r["e_oo_pt2_tot_ha"] == pytest.approx(r3c["e_oo_pt2_tot_ha"], abs=1.0e-12)

    # Verify EO -> TS1 OO-MC-PDFT barrier recomputation
    for basis, variants in (("DZ", ("strict", "1hop", "2hop")), ("DZP", ("strict", "1hop"))):
        for vn in variants:
            eo = by_mc[("EO", basis, vn)]
            ts1 = by_mc[("TS1", basis, vn)]
            b_vb = (ts1["e_pdft_final_ha"] - eo["e_pdft_final_ha"]) * HARTREE_TO_KCAL
            b_oo_cas = (ts1["e_oo_cas_ha"] - eo["e_oo_cas_ha"]) * HARTREE_TO_KCAL
            rec = data["summary"]["eo_to_ts1_barriers_oo_mc_pdft"][basis][vn]
            assert rec["barrier_oo_vb_kcal"] == pytest.approx(b_vb, abs=1.0e-9)
            assert rec["gap_vs_oo_cas_kcal"] == pytest.approx(b_vb - b_oo_cas, abs=1.0e-9)
            assert rec["passes_2kcal_vs_oo_cas"] is (abs(b_vb - b_oo_cas) < 2.0)

    # Block (e): 2 systems x 2 variants = 4 for both OO-MC-PDFT and OO-PT2
    assert len(data["block_e_oo_mc_pdft"]) == 4
    assert len(data["block_e_oo_pt2"]) == 4
    benz_1hop = [r for r in data["block_e_oo_mc_pdft"] if r["system"] == "benzene" and r["mask_variant"] == "1hop"][0]
    assert "pi_symmetry_check" in benz_1hop
    assert len(benz_1hop["pi_symmetry_check"]["carbon_pi_subspace_pops"]) == 6

    # Block (d) slab: strict + 1hop
    assert len(data["block_d_slab_oo_mc_pdft"]) == 2
    assert {r["mask_variant"] for r in data["block_d_slab_oo_mc_pdft"]} == {"strict", "1hop"}

    # Tail-weight bounds across all entries
    for sec in ("block_b_oo_mc_pdft", "block_b_oo_pt2", "block_e_oo_mc_pdft", "block_e_oo_pt2", "block_d_slab_oo_mc_pdft"):
        for r in data[sec]:
            tw = r["tail_weights"]
            assert 0.0 <= tw["mean_tail_weight_valence"] <= 1.0
            assert 0.0 <= tw["max_tail_weight_valence"] <= 1.0
            assert tw["mean_tail_weight_valence"] <= tw["max_tail_weight_valence"] + 1.0e-12
            assert r["wall_time_s"] > 0.0
