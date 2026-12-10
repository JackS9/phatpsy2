"""Regression & Integrity Tests for Stage 3d OO-PT2 Ref-Rise Guard Scan.

Verifies the committed ``data/diagnostics/pair_domain_pt2_stage3d_guard_scan.json``
artifact, exact recomputation of the EO -> TS1 barrier table, exact reuse of
Stage 3c 0.05 baselines, and confirms that no production defaults or schemas
were modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.masked_trust_region import DEFAULT_MAX_REF_RISE_HA, MaskedTrustRegionConfig
from phatpsy.schema import ControlConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_JSON = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3d_guard_scan.json"
STAGE3C_JSON = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3c_validation.json"
HARTREE_TO_KCAL = 627.5094740631


def test_stage3d_defaults_unchanged() -> None:
    """Guardrail: Stage 3d does not change any production defaults or schema."""
    assert DEFAULT_MAX_REF_RISE_HA == pytest.approx(0.05)
    assert MaskedTrustRegionConfig().max_ref_rise_ha == pytest.approx(0.05)
    ctrl = ControlConfig()
    assert ctrl.pt2_max_ref_rise_ha == pytest.approx(0.05)
    assert ctrl.pt2_orbital_feedback is False
    assert ctrl.pt2_method is None


def test_stage3d_guard_scan_dataset_integrity() -> None:
    """Verify schema, completeness, barrier recomputation, and Stage 3c reuse."""
    assert SCAN_JSON.exists(), f"Missing {SCAN_JSON}"
    raw = SCAN_JSON.read_text(encoding="utf-8")
    data = json.loads(raw)
    stage3c = json.loads(STAGE3C_JSON.read_text(encoding="utf-8"))

    assert data["schema_version"] == "1.0"
    assert data["threads_pinned"] == 1
    assert data["zero_pyscf_production_path"] is True
    assert data["defaults_unchanged"] is True
    assert data["guard_values_scanned"] == ["0.05", "0.10", "0.20", "inf"]

    # 1. Block (b): 5 path points x 2 bases x 4 guard values = 40 entries
    assert len(data["block_b"]) == 40
    by_b = {(r["path_point"], r["basis"], r["guard_label"]): r for r in data["block_b"]}
    assert len(by_b) == 40

    # Verify exact reuse of Stage 3c 0.05 baselines for Block (b)
    by_3c_b = {(r["path_point"], r["basis"]): r for r in stage3c["block_b"]}
    for (pt, basis), r3c in by_3c_b.items():
        r3d = by_b[(pt, basis, "0.05")]
        assert r3d["reused_from_stage3c"] is True
        assert r3d["e_oo_pt2_tot_ha"] == pytest.approx(r3c["e_oo_pt2_tot_ha"], abs=1.0e-12)
        assert r3d["delta_e_oo_pt2_loc_mha"] == pytest.approx(r3c["delta_e_oo_pt2_loc_mha"], abs=1.0e-12)

    # Verify EO -> TS1 barrier recomputation
    for basis in ("DZ", "DZP"):
        for gl in ("0.05", "0.10", "0.20", "inf"):
            eo = by_b[("EO", basis, gl)]
            ts1 = by_b[("TS1", basis, gl)]
            b_oo = (ts1["e_oo_pt2_tot_ha"] - eo["e_oo_pt2_tot_ha"]) * HARTREE_TO_KCAL
            b_cas = (ts1["e_cas_pt2_tot_ha"] - eo["e_cas_pt2_tot_ha"]) * HARTREE_TO_KCAL
            rec = data["summary"]["eo_to_ts1_barriers"][basis][gl]
            assert rec["barrier_oo_pt2_kcal"] == pytest.approx(b_oo, abs=1.0e-9)
            assert rec["barrier_cas_pt2_kcal"] == pytest.approx(b_cas, abs=1.0e-9)
            assert rec["barrier_gap_kcal"] == pytest.approx(b_oo - b_cas, abs=1.0e-9)
            assert rec["passes_2kcal_bar"] is (abs(b_oo - b_cas) < 2.0)

    # 2. Block (e): butadiene DZ (4) + benzene DZ (4) + benzene DZP 0.05 ref (1) = 9 entries
    assert len(data["block_e"]) == 9
    by_e = {(r["system"], r["basis"], r["guard_label"]): r for r in data["block_e"]}
    for sys_name in ("butadiene", "benzene"):
        for gl in ("0.05", "0.10", "0.20", "inf"):
            assert (sys_name, "DZ", gl) in by_e
    assert ("benzene", "DZP", "0.05") in by_e

    # 3. Block (d) slab: NO_mol_tilted_S3 SZ across all 4 guard values + 3c max_iter=3 baseline
    assert "stage3c_slab_max_iter_3_baseline" in data
    assert len(data["block_d_slab"]) == 4
    by_slab = {r["guard_label"]: r for r in data["block_d_slab"]}
    assert set(by_slab.keys()) == {"0.05", "0.10", "0.20", "inf"}

    # 4. Mask locality invariant across every scanned entry
    for section in ("block_b", "block_e", "block_d_slab"):
        for row in data[section]:
            dm = row["drift_metrics"]
            assert dm["mask_leakage"] == pytest.approx(0.0, abs=1.0e-12)
            assert 0.0 <= dm["top3_pair_jaccard"] <= 1.0
            assert row["wall_time_s"] > 0.0
            if row["guard_label"] == "inf":
                assert row["max_ref_rise_ha"] is None
            else:
                assert row["max_ref_rise_ha"] == pytest.approx(float(row["guard_label"]))
