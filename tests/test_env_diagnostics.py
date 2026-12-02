"""
Stage 1 tests for channel-resolved model-vs-exact environment diagnostics
(``phatpsy/env_diagnostics.py`` and ``data/diagnostics/env_terms_vs_exact.*``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.env_diagnostics import (
    CALIBRATION_PAIRS,
    compute_crossover_radius,
    decompose_pair_channels,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_JSON = REPO_ROOT / "data" / "diagnostics" / "env_terms_vs_exact.json"
REPORT_MD = REPO_ROOT / "data" / "diagnostics" / "env_terms_vs_exact.md"


@pytest.mark.parametrize(
    "elem_a,elem_b,r_bohr",
    [
        ("He", "He", 3.0),
        ("Ne", "Ne", 3.0),
        ("Li", "H", 3.0),
        ("H", "F", 3.0),
        ("N", "N", 3.0),
        ("C", "O", 3.0),
        ("He", "He", 6.0),
        ("C", "O", 6.0),
    ],
)
def test_exact_sum_rule_and_rr_backprojection_identity(elem_a: str, elem_b: str, r_bohr: float) -> None:
    res = decompose_pair_channels(elem_a, elem_b, r_bohr, basis_name="DZ", n_eta=24, lmax=12)

    # Exact channel sum-rule identity: sum(channels) == E_det (< 1e-7 Ha Stage 1 gate)
    assert res["sum_rule_residual"] < 1.0e-7
    pauli_sum = res["dE_orth_1e"] + res["dE_orth_J"] + res["E_K_inter_exact"] + res["dE_K_intra"]
    assert abs(pauli_sum - res["E_pauli_exact"]) < 1.0e-9

    # Exact Rayleigh-Ritz back-projection reproduces E_det identically on frozen orbitals
    assert abs(res["err_rr_backproj"]) < 1.0e-9

    # Exact L=0 + L>=1 Coulomb split identity
    assert abs((res["E_coul_L0"] + res["E_coul_Lge1"]) - res["E_coul_AB_exact"]) < 1.0e-12


def test_spherical_vs_anisotropic_coulomb_split() -> None:
    # Spherical atoms have identically zero L>=1 Coulomb potential
    for a, b in (("He", "He"), ("Ne", "Ne"), ("Li", "H")):
        res = decompose_pair_channels(a, b, 3.0, basis_name="DZ", n_eta=24, lmax=12)
        assert abs(res["E_coul_Lge1"]) < 1.0e-10

    # Anisotropic atoms (F in HF, O in CO) have non-zero L>=1 multipolar Coulomb that decays with R
    for a, b in (("H", "F"), ("C", "O")):
        r3 = decompose_pair_channels(a, b, 3.0, basis_name="DZ", n_eta=24, lmax=12)
        r6 = decompose_pair_channels(a, b, 6.0, basis_name="DZ", n_eta=24, lmax=12)
        assert abs(r3["E_coul_Lge1"]) > 1.0e-3
        assert abs(r6["E_coul_Lge1"]) < abs(r3["E_coul_Lge1"])


def test_compute_crossover_radius() -> None:
    r_vals = [2.0, 4.0, 6.0, 8.0]
    # Exact exponential decay: e(R) = exp(-R)
    import math
    errs = [math.exp(-r) for r in r_vals]
    r_cut = compute_crossover_radius(r_vals, errs, math.exp(-5.0))
    assert r_cut is not None
    assert abs(r_cut - 5.0) < 1.0e-10

    # Always below threshold -> returns r_min
    assert compute_crossover_radius(r_vals, [1e-6] * 4, 1e-3) == 2.0
    # Never below threshold -> returns None
    assert compute_crossover_radius(r_vals, [1.0] * 4, 1e-3) is None

    # Tighter threshold requires larger or equal cutoff radius
    r_1mha = compute_crossover_radius(r_vals, errs, 1.0e-3)
    r_02mha = compute_crossover_radius(r_vals, errs, 2.0e-4)
    assert r_1mha is not None and (r_02mha is None or r_02mha >= r_1mha)


def test_committed_stage1_report_integrity() -> None:
    assert REPORT_JSON.is_file(), f"Missing Stage 1 JSON report: {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing Stage 1 Markdown report: {REPORT_MD}"

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    meta = data["metadata"]
    assert meta["held_out_excluded"] is True
    assert meta["max_sum_rule_residual"] < 1.0e-7
    assert meta["max_rr_backproj_residual"] < 1.0e-7

    expected_pairs = {f"{a}-{b}" for a, b in CALIBRATION_PAIRS}
    found = {(rec["pair"], rec["basis"]) for rec in data["records"]}
    for basis in ("DZ", "DZP"):
        for pair in expected_pairs:
            assert (pair, basis) in found, f"Missing Calibration Set record ({pair}, {basis})"

    # Ensure strictly Calibration Set only (zero Held-Out systems)
    assert {rec["pair"] for rec in data["records"]} == expected_pairs

    # Verify R_cut monotonicity: R_cut(0.2 mHa) >= R_cut(1.0 mHa) (or None if > r_max)
    for rec in data["records"]:
        assert rec["max_sum_rule_residual"] < 1.0e-7
        for ch, r1 in rec["r_cut_1.0_mha"].items():
            r02 = rec["r_cut_0.2_mha"][ch]
            if r1 is None:
                assert r02 is None, f"{rec['pair']} {rec['basis']} {ch}: r1 is None but r02={r02}"
            elif r02 is not None:
                assert r02 >= r1 - 1.0e-9, f"{rec['pair']} {rec['basis']} {ch}: r02={r02} < r1={r1}"
