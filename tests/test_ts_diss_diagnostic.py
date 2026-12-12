"""Tests for D4 P1a TS_diss 6-point forward/reverse 1-hop OO-MC-PDFT diagnostic."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from tools.run_ts_diss_diagnostic import (
    DEFAULT_OUTPUT,
    PROBE3_DISTANCES_BOHR,
    build_diagnostic_geometries,
    evaluate_decision_rule,
)


def test_ts_diss_diagnostic_geometries_and_decision_rule() -> None:
    """Verify the 6 planned geometries and the Outcome P / Outcome C decision rule."""
    eta2, prod, pts = build_diagnostic_geometries()
    assert set(eta2.keys()) == {"N1", "O1"}
    assert set(prod.keys()) == {"N1", "O1"}
    assert len(pts) == 6
    groups = [p["group"] for p in pts]
    assert groups.count("idpp_band") == 3
    assert groups.count("probe3_ridge") == 3

    probe_rs = sorted(p["r_no_bohr"] for p in pts if p["group"] == "probe3_ridge")
    for actual, target in zip(probe_rs, PROBE3_DISTANCES_BOHR):
        assert abs(actual - target) <= 1.0e-4

    # Synthetic Outcome P check
    syn_p = [
        {
            "rev_delta_ev": 0.01,
            "forward": {"in_sig": 0.12, "per_atom_lowdin_spins": {"Ni1": 0.5, "Ni2": 0.5}},
            "reverse": {"in_sig": 0.14, "per_atom_lowdin_spins": {"Ni1": 0.52, "Ni2": 0.48}},
        }
        for _ in range(6)
    ]
    dec_p = evaluate_decision_rule(syn_p)
    assert dec_p["verdict"] == "Outcome P"
    assert dec_p["neb_or_mecp_launched_in_this_pr"] is False

    # Synthetic Outcome C check (sign-changing rev_delta with discontinuity)
    syn_c = [
        {
            "rev_delta_ev": -0.25 if i < 3 else 0.20,
            "forward": {"in_sig": 0.15, "per_atom_lowdin_spins": {"Ni1": 1.0, "Ni2": -1.0}},
            "reverse": {"in_sig": 0.55 if i >= 3 else 0.15, "per_atom_lowdin_spins": {"Ni1": 0.5, "Ni2": 0.5}},
        }
        for i in range(6)
    ]
    dec_c = evaluate_decision_rule(syn_c)
    assert dec_c["verdict"] == "Outcome C"
    assert dec_c["summary_metrics"]["sign_changing_rev_delta"] is True


def test_ts_diss_diagnostic_dataset_integrity() -> None:
    """Verify data/diagnostics/ts_diss_diagnostic.json schema, sum rules, and decision consistency."""
    assert DEFAULT_OUTPUT.exists(), f"Missing {DEFAULT_OUTPUT}"
    data = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["basis"] == "SZ"
    assert data["active_space"] == "CAS(11e, 11o)"
    assert data["net_spin"] == 3
    assert data["mask_hops"] == 1
    assert data["threads_pinned"] == 1
    assert data["guardrail_logging_enabled"] is True

    pts = data["points"]
    assert len(pts) == 6
    groups = [p["group"] for p in pts]
    assert groups.count("idpp_band") == 3
    assert groups.count("probe3_ridge") == 3

    for p in pts:
        for branch_key in ("forward", "reverse"):
            b = p[branch_key]
            assert np.isfinite(b["e_oo_pdft_ha"])
            assert 0.0 <= b["in_sig"] <= 1.0 + 1e-9
            assert len(b["natural_occupations"]) == 11
            assert abs(sum(b["natural_occupations"]) - 11.0) <= 1.0e-5
            assert len(b["dominant_structure_weights"]) >= 5
            assert set(b["per_atom_lowdin_spins"].keys()) == {"Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"}
            assert b["tail_weights"]["mask_hops"] == 1
            eda = b["eda"]
            assert eda["sum_rule"]["passed"] is True
            assert eda["sum_rule"]["residual_ha"] <= 1.0e-8
            assert eda["e_ot_atom_sum_residual_ha"] <= 1.0e-8

        expected_delta = (p["reverse"]["e_oo_pdft_ha"] - p["forward"]["e_oo_pdft_ha"]) * 27.211386245988
        assert abs(p["rev_delta_ev"] - expected_delta) <= 1.0e-6

    recomputed = evaluate_decision_rule(pts)
    assert data["decision"]["verdict"] in ("Outcome P", "Outcome C")
    assert data["decision"]["verdict"] == recomputed["verdict"]
    assert data["decision"]["neb_or_mecp_launched_in_this_pr"] is False
