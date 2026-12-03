"""Tests for the general-purpose total-energy decomposition module and committed reports.

No live Ni-cluster computation runs in pytest:
- Sum-rule tests run on a fast lightweight embedded system (H2 + He) and on the
  committed CO/Ni(100) and NO/Ni4Ni9(100) JSON reports.
- Committed-table regression tests reproduce the Stage 4 CO/Ni(100) §5 table and
  NO/Ni4Ni9(100) totals & non-monotonicity directly from committed JSON files.
- V_nn geometry tests pin pure-geometry nuclear repulsion partitions.
- Dual-format tests verify ASCII, TeX, and both renderings refer to the exact same
  terms (same row count, same values, same order) with balanced TeX $ delimiters.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    embed_model_potential_spectators,
)
from phatpsy.energy_decomposition import (
    SUM_RULE_TOL_HA,
    compute_nuclear_repulsion_partition,
    compute_offset_analysis,
    decompose_total_energy,
    has_balanced_tex_delimiters,
    render_decomposition_markdown,
    solve_embedded_uhf_densities,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE4_JSON = REPO_ROOT / "data" / "diagnostics" / "env_boundary_validation.json"
STAGE5_VIRIAL_JSON = REPO_ROOT / "data" / "diagnostics" / "env_virial_ni_systems.json"
CO_DECOMP_JSON = REPO_ROOT / "data" / "diagnostics" / "co_ni100_energy_decomposition.json"
CO_DECOMP_MD = REPO_ROOT / "data" / "diagnostics" / "co_ni100_energy_decomposition.md"
NO_DECOMP_JSON = REPO_ROOT / "data" / "diagnostics" / "no_ni100_energy_decomposition.json"
NO_DECOMP_MD = REPO_ROOT / "data" / "diagnostics" / "no_ni100_energy_decomposition.md"

SURF_COORDS = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
SUB_COORDS = [
    (2.35, 2.35, -3.32),
    (-2.35, 2.35, -3.32),
    (2.35, -2.35, -3.32),
    (-2.35, -2.35, -3.32),
]


# ---------------------------------------------------------------------------
# Gate 3: Pure-geometry V_nn unit tests (no live compute)
# ---------------------------------------------------------------------------

def test_vnn_geometry_co_ni100_z3p8() -> None:
    z = 3.8
    vnn = compute_nuclear_repulsion_partition(
        [6.0, 8.0],
        [(0.0, 0.0, z), (0.0, 0.0, z + 2.132)],
        [28.0] * 4,
        SURF_COORDS,
    )
    assert vnn["V_nn_AA"] == pytest.approx(22.5141, abs=1e-4)
    assert vnn["V_nn_AB"] == pytest.approx(229.5736, abs=1e-4)
    assert vnn["V_nn_BB"] == pytest.approx(638.6142, abs=1e-4)
    assert vnn["V_nn_total"] == pytest.approx(890.7019, abs=1e-4)


def test_vnn_geometry_no_ni4ni9_z3p2() -> None:
    z = 3.2
    vnn = compute_nuclear_repulsion_partition(
        [7.0, 8.0],
        [(0.0, 0.0, z), (0.0, 0.0, z + 2.175)],
        [28.0] * 8,
        SURF_COORDS + SUB_COORDS,
    )
    assert vnn["V_nn_AA"] == pytest.approx(25.7471, abs=1e-4)
    assert vnn["V_nn_AB"] == pytest.approx(466.7597, abs=1e-4)
    assert vnn["V_nn_BB"] == pytest.approx(3647.4893, abs=1e-4)
    assert vnn["V_nn_total"] == pytest.approx(4139.9962, abs=1e-4)


# ---------------------------------------------------------------------------
# Gate 1: Sum-rule verification on lightweight embedded system + fail-loudly check
# ---------------------------------------------------------------------------

def test_sum_rule_live_lightweight_h2_he_and_missing_virial(tmp_path: Path) -> None:
    cH1 = (0.0, 0.0, 0.0)
    cH2 = (0.0, 0.0, 1.4)
    cHe = (0.0, 0.0, 6.0)
    bH1 = atom_basis(cH1, "H", "SZ")
    bH2 = atom_basis(cH2, "H", "SZ")
    bHe = atom_basis(cHe, "He", "SZ")
    act = sto_ng_ao_integrals([(1.0, cH1, bH1), (1.0, cH2, bH2)], n_prim=6)
    he_env = FrozenEnvironmentAtom.from_atomic_rhf(2.0, cHe, bHe, n_occ=1)
    ints = embed_model_potential_spectators(act, [1.0, 1.0], [cH1, cH2], [he_env])
    Da, Db, e_tot, _ = solve_embedded_uhf_densities(ints, 1, 1)

    missing_virial = tmp_path / "does_not_exist.json"
    dec = decompose_total_energy(
        ints,
        Da,
        Db,
        "model_potential",
        system_name="H2...He",
        z_bohr=6.0,
        act_Z=[1.0, 1.0],
        act_xyz=[cH1, cH2],
        env_atoms=[he_env],
        virial_report_path=missing_virial,
    )
    assert dec["sum_rule"]["passed"] is True
    assert dec["sum_rule"]["residual_ha"] < SUM_RULE_TOL_HA
    assert dec["sum_rule"]["e_core_b_residual_ha"] < SUM_RULE_TOL_HA

    rows_by_key = {r["key"]: r for r in dec["rows"]}
    additive_sum = sum(r["value"] for r in dec["rows"] if r["included_in_sum"])
    assert abs(additive_sum - e_tot) < SUM_RULE_TOL_HA
    assert abs(additive_sum - rows_by_key["E_tot"]["value"]) < SUM_RULE_TOL_HA
    # Virial row must be omitted (never recomputed) when report is absent
    assert "virial_ratio" not in rows_by_key
    assert "omitted" in dec["virial_status"].lower()

    # Corrupt ints.vnn slightly -> E_core(B) attribution sum rule must fail loudly
    ints.vnn += 1.0e-5
    with pytest.raises(ValueError, match="sum rule violated"):
        decompose_total_energy(
            ints,
            Da,
            Db,
            "model_potential",
            system_name="H2...He",
            z_bohr=6.0,
            act_Z=[1.0, 1.0],
            act_xyz=[cH1, cH2],
            env_atoms=[he_env],
            virial_report_path=missing_virial,
        )


# ---------------------------------------------------------------------------
# Gate 2: Committed-table regression tests (no live compute)
# ---------------------------------------------------------------------------

def test_committed_stage4_co_ni100_table_regression() -> None:
    s4 = json.loads(STAGE4_JSON.read_text(encoding="utf-8"))
    rec = next(r for r in s4["records"] if r["system"] == "CO/Ni(100)")
    off = compute_offset_analysis(
        rec["r_bohr"],
        rec["E_e3_ha"],
        rec["E_mp_ha"],
        "exact_joint_pk",
        "model_potential",
        lambda_min_m1=rec["lmin_S_eff_e3"],
        lambda_min_m2=rec["lmin_S_eff_mp"],
        n_spectators=4,
    )

    # Exact §5 table values at all 7 z points
    expected_z = [3.2, 3.8, 4.5, 5.5, 6.5, 7.5, 8.5]
    expected_e3 = [-6109.520638, -6109.520753, -6109.518731, -6109.514230, -6109.509677, -6109.505937, -6109.503262]
    expected_mp = [-6113.222980, -6113.225163, -6113.223866, -6113.218638, -6113.212431, -6113.206672, -6113.201775]
    expected_de_mp = [-21.205, -23.388, -22.092, -16.863, -10.657, -4.898, 0.0]
    expected_off_mha = [-3702.342, -3704.410, -3705.135, -3704.408, -3702.754, -3700.735, -3698.513]

    assert len(off["points"]) == 7
    for pt, z, e3, mp, dmp, om in zip(
        off["points"], expected_z, expected_e3, expected_mp, expected_de_mp, expected_off_mha
    ):
        assert pt["z_bohr"] == pytest.approx(z)
        assert pt["E_exact_joint_pk_ha"] == pytest.approx(e3, abs=1e-6)
        assert pt["E_model_potential_ha"] == pytest.approx(mp, abs=1e-6)
        assert pt["dE_int_model_potential_mha"] == pytest.approx(dmp, abs=1e-3)
        assert pt["offset_mha"] == pytest.approx(om, abs=1e-3)
        assert pt["lambda_min_model_potential"] == pytest.approx(0.1880, abs=1e-4)

    assert off["mean_offset_ha"] == pytest.approx(-3.702614, abs=1e-5)
    assert off["spread_offset_mha"] == pytest.approx(6.622, abs=1e-3)


def test_committed_stage4_no_ni4ni9_totals_and_nonmonotonic_e3() -> None:
    s4 = json.loads(STAGE4_JSON.read_text(encoding="utf-8"))
    rec = next(r for r in s4["records"] if r["system"] == "NO/Ni4Ni9(100)")
    off = compute_offset_analysis(
        rec["r_bohr"],
        rec["E_e3_ha"],
        rec["E_mp_ha"],
        "exact_joint_pk",
        "model_potential",
        lambda_min_m1=rec["lmin_S_eff_e3"],
        lambda_min_m2=rec["lmin_S_eff_mp"],
        n_spectators=8,
    )
    pt0 = off["points"][0]
    assert pt0["z_bohr"] == pytest.approx(3.2)
    assert pt0["E_exact_joint_pk_ha"] == pytest.approx(-12113.303201, abs=1e-6)
    assert pt0["E_model_potential_ha"] == pytest.approx(-12127.559994, abs=1e-6)
    assert pt0["offset_mha"] == pytest.approx(-14256.79, abs=0.02)
    assert pt0["dE_int_model_potential_mha"] == pytest.approx(-54.342, abs=1e-3)
    assert pt0["lambda_min_model_potential"] == pytest.approx(0.2484, abs=1e-4)

    # Non-monotonic E3 curve explicitly verified (slightly repulsive at 5.5-7.5 Bohr)
    expected_de_e3 = [-20.569, -9.814, -6.837, +0.251, +3.607, +3.337, 0.0]
    actual_de_e3 = [p["dE_int_exact_joint_pk_mha"] for p in off["points"]]
    for a, e in zip(actual_de_e3, expected_de_e3):
        assert a == pytest.approx(e, abs=1e-3)
    assert off["exact_joint_pk_monotonic"] is False
    assert off["exact_joint_pk_has_positive_dE_int"] is True
    assert off["model_potential_has_positive_dE_int"] is False
    assert off["mean_offset_ha"] == pytest.approx(-14.244, abs=1e-2)
    assert off["spread_offset_mha"] == pytest.approx(36.0, abs=0.2)


# ---------------------------------------------------------------------------
# Gate 1 + Gate 2 + Gate 7 on the two committed decomposition reports
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("json_path", "md_path", "expected_system"),
    [
        (CO_DECOMP_JSON, CO_DECOMP_MD, "CO/Ni(100)"),
        (NO_DECOMP_JSON, NO_DECOMP_MD, "NO/Ni4Ni9(100)"),
    ],
)
def test_committed_reports_sum_rules_virial_and_dual_format(
    json_path: Path,
    md_path: Path,
    expected_system: str,
) -> None:
    assert json_path.exists(), f"Missing committed JSON report: {json_path}"
    assert md_path.exists(), f"Missing committed MD report: {md_path}"

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["system"] == expected_system
    assert len(report["decompositions"]) == 2
    assert report["offset_analysis"] is not None

    # Check Stage 5 virial z consistency
    virial_data = json.loads(STAGE5_VIRIAL_JSON.read_text(encoding="utf-8"))
    v_entry = next(r for r in virial_data["systems"] if r["system"] == expected_system)
    assert report["z_bohr"] == pytest.approx(v_entry["z_evaluated_bohr"])

    for dec in report["decompositions"]:
        assert dec["sum_rule"]["passed"] is True
        assert dec["sum_rule"]["residual_ha"] < SUM_RULE_TOL_HA
        rows = dec["rows"]
        rows_by_key = {r["key"]: r for r in rows}
        additive = sum(r["value"] for r in rows if r["included_in_sum"])
        assert abs(additive - rows_by_key["E_tot"]["value"]) < SUM_RULE_TOL_HA
        assert "virial_ratio" in rows_by_key
        assert rows_by_key["virial_ratio"]["value"] == pytest.approx(
            v_entry["measurements"][dec["method"]]["virial_ratio"], abs=1e-12
        )
        for r in rows:
            assert r["label_ascii"]
            assert r["label_tex"]
            assert has_balanced_tex_delimiters(r["label_tex"])
            assert r["routine"]

    # Gate 7: ASCII, TeX, and both renderings refer to the exact same terms
    md_ascii = render_decomposition_markdown(report, fmt="ascii")
    md_tex = render_decomposition_markdown(report, fmt="tex")
    md_both = render_decomposition_markdown(report, fmt="both")

    assert "# ASCII Rendering" in md_both
    assert "# ASCII Rendering" not in md_tex
    assert "# ASCII Rendering" not in md_ascii

    def _extract_numeric_cells(md_text: str) -> list[list[str]]:
        table_rows = []
        for line in md_text.splitlines():
            if line.startswith("| ") and not line.startswith("| :---") and not line.startswith("| ---:"):
                # Skip header rows (rows with no backtick-formatted float)
                nums = re.findall(r"`([+-]?\d+\.\d+)`", line)
                if nums:
                    table_rows.append(nums)
        return table_rows

    nums_ascii = _extract_numeric_cells(md_ascii)
    nums_tex = _extract_numeric_cells(md_tex)
    assert len(nums_ascii) == len(nums_tex) and len(nums_ascii) > 0
    assert nums_ascii == nums_tex

    # The committed .md file must be the single-file 'both' report with balanced TeX
    committed_md = md_path.read_text(encoding="utf-8")
    assert "# ASCII Rendering" in committed_md
    assert has_balanced_tex_delimiters(committed_md)
