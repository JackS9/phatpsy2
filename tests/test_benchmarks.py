# tests/test_benchmarks.py
"""
Tests for Phase 5 Benchmark Validation & Literature Error Vector Evaluation.
"""

import json
import os
from pathlib import Path

import pytest
from phatpsy.benchmarks import (
    load_experimental_benchmarks,
    evaluate_n2_benchmark,
    evaluate_co_benchmark,
    evaluate_no_benchmark,
    evaluate_h2o_benchmark,
    evaluate_bulk_ni_benchmark,
    evaluate_ni100_slab_benchmark,
    evaluate_co_ni100_benchmark,
    format_benchmark_summary_table,
    evaluate_all_benchmarks,
)
from phatpsy.driver import PhatpsyDriver


@pytest.fixture(scope="module")
def driver():
    return PhatpsyDriver(quiet=True)


def _cached_calculated(key: str):
    """Return pre-computed live benchmark entry when PHATPSY_BENCHMARKS_JSON is set (CI A4)."""
    path_str = os.environ.get("PHATPSY_BENCHMARKS_JSON", "").strip()
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    entry = (data.get("benchmarks") or {}).get(key)
    if isinstance(entry, dict) and "calculated" in entry:
        return entry["calculated"]
    return None


def test_load_experimental_benchmarks():
    """Verify loading of Layer B external experimental benchmarks."""
    exp = load_experimental_benchmarks()
    assert "systems" in exp
    assert "N2" in exp["systems"]
    assert "CO" in exp["systems"]
    assert "NO" in exp["systems"]
    assert "H2O" in exp["systems"]
    assert "Bulk_Ni" in exp["systems"]
    assert "CO_on_Ni100" in exp["systems"]

    assert exp["systems"]["N2"]["r_e_bohr"] == 2.0744
    assert exp["systems"]["CO"]["r_e_bohr"] == 2.132
    assert exp["systems"]["CO"]["permanent_dipole_debye"] == 0.112
    assert exp["systems"]["NO"]["r_e_bohr"] == 2.1747
    assert exp["systems"]["NO"]["formal_bond_order"] == 2.5
    assert exp["systems"]["NO"]["bonding_electrons"] == 8
    assert exp["systems"]["NO"]["antibonding_electrons"] == 3
    assert exp["systems"]["NO"]["spin_multiplicity"] == 2


@pytest.mark.slow
def test_n2_benchmark(driver):
    """Verify N2 benchmark evaluation against NIST CCCBDB."""
    res = _cached_calculated("N2") or evaluate_n2_benchmark(driver)
    assert res["converged"]
    assert abs(res["r_bohr"] - 2.0744) < 1e-4
    assert abs(res["virial_ratio"] - 2.0) < 0.10
    assert res["harmonic_frequency_cm"] > 1000.0


@pytest.mark.slow
def test_co_benchmark(driver):
    """Verify CO benchmark evaluation against NIST CCCBDB."""
    res = _cached_calculated("CO") or evaluate_co_benchmark(driver)
    assert res["converged"]
    assert abs(res["r_bohr"] - 2.132) < 1e-4
    assert abs(res["virial_ratio"] - 2.0) < 0.10
    assert isinstance(res["dipole_moment_debye"], float)
    assert res["harmonic_frequency_cm"] > 1000.0


@pytest.mark.slow
def test_no_benchmark(driver):
    """Verify NO doublet radical benchmark (R_e = 2.1747 Bohr, bond order = 2.5)."""
    res = _cached_calculated("NO") or evaluate_no_benchmark(driver)
    assert res["converged"]
    assert abs(res["r_bohr"] - 2.1747) < 1e-4
    assert res["ground_state"] == "X^2Pi"
    assert res["spin_multiplicity"] == 2
    assert res["physical_net_spin"] == 1
    assert res["bonding_electrons"] == 8
    assert res["antibonding_electrons"] == 3
    assert res["formal_bond_order"] == 2.5
    assert abs(res["virial_ratio"] - 2.0) < 0.10
    assert isinstance(res["dipole_moment_debye"], float)
    assert res["harmonic_frequency_cm"] > 1000.0


def test_bulk_ni_unit_scale_benchmark(driver):
    """Verify Bulk Ni13 FCC cluster evaluates stably with theoretical PKSCAL=1.0."""
    res = _cached_calculated("Bulk_Ni13") or evaluate_bulk_ni_benchmark(driver)
    assert res["converged"]
    assert res["pk_scale"] == 1.0
    assert res["net_spin"] == 13
    assert res["physical_net_spin"] == 2
    assert res["unpaired_electrons_per_atom"] == 2
    assert abs(res["virial_ratio"] - 2.0) < 0.05
    assert res["total_energy_hartree"] < -19000.0


def test_ni100_slab_benchmark(driver):
    """Verify 3-layer Ni(100) surface slab produces reusable surface and subsurface atoms."""
    res = _cached_calculated("Ni100_Slab") or evaluate_ni100_slab_benchmark(driver)
    assert res["converged"]
    assert res["surface_atom_available"]
    assert res["subsurface_atom_available"]
    assert abs(res["virial_ratio"] - 2.0) < 0.05


def test_co_ni100_benchmark(driver):
    """Verify CO on Ni(100) chemisorption cluster converges and satisfies virial invariant."""
    res = _cached_calculated("CO_on_Ni100") or evaluate_co_ni100_benchmark(driver)
    assert res["converged"]
    assert res["system"] == "CO_on_Ni100"
    assert abs(res["virial_ratio"] - 2.0) < 0.05
    assert res["total_energy_hartree"] < -13000.0


def test_format_benchmark_summary_table():
    """Verify markdown summary table formatting."""
    mock_summary = {
        "benchmarks": {
            "N2": {
                "calculated": {"r_bohr": 2.0744, "harmonic_frequency_cm": 2358.0, "delta_frequency_cm": -0.57, "virial_ratio": 2.001},
                "experimental": {"r_e_bohr": 2.0744, "harmonic_frequency_cm": 2358.57},
            },
            "CO": {
                "calculated": {"r_bohr": 2.132, "dipole_moment_debye": 0.115, "delta_dipole_debye": 0.003, "harmonic_frequency_cm": 2165.0, "delta_frequency_cm": -4.8, "virial_ratio": 1.999},
                "experimental": {"r_e_bohr": 2.132, "permanent_dipole_debye": 0.112, "harmonic_frequency_cm": 2169.81},
            },
            "H2O": {
                "calculated": {"dipole_moment_debye": 1.850, "delta_dipole_debye": -0.0046, "virial_ratio": 2.002},
                "experimental": {"permanent_dipole_debye": 1.8546},
            },
            "Bulk_Ni13": {
                "calculated": {"pk_scale": 1.00, "virial_ratio": 2.0001},
            },
            "CO_on_Ni100": {
                "calculated": {},
                "experimental": {"adsorption_energy_kcal_mol": -30.0},
            },
        }
    }
    table = format_benchmark_summary_table(mock_summary)
    assert "| System | Property | Modern Calc | Literature Expt | Unit | Deviation |" in table
    assert "$\\text{N}_2$" in table
    assert "$\\text{CO}$" in table
    assert "Bulk $\\text{Ni}_{13}$" in table
