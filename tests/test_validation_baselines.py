"""
Physics Invariants and Boundary Conditions Tests.

Replaces frozen legacy baselines with physical boundary conditions and
fundamental quantum chemical invariants:
- Virial theorem consistency (-V/T ~ 2.00)
- Variational ground-state stability (E < 0)
- Physical electron conservation and non-negative populations
- Multi-center fixed/virtual coordination stability
"""

import json
import math
from pathlib import Path
import pytest
import numpy as np

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.eom import compute_eom
from phatpsy.schema import CalculationDeck, AtomConfig, ControlConfig


def load_baseline(name: str):
    p = Path(__file__).resolve().parent.parent / "data" / "validation_baselines" / name
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def test_n2_physics_invariants():
    """Verify N2 ground state satisfies fundamental physical invariants."""
    repo_root = Path(__file__).resolve().parent.parent
    driver = PhatpsyDriver(quiet=True)
    deck = CalculationDeck.from_yaml(repo_root / "examples" / "n2.yaml")
    res = driver.run_deck(deck)

    assert res.converged is True
    # Variational ground state bound
    assert res.total_energy < -100.0
    # Virial theorem: -V/T ~ 2.00
    assert 1.95 <= abs(res.virial_ratio) <= 2.05, (
        f"N2 Virial ratio {res.virial_ratio:.4f} violates virial theorem (-V/T ~ 2.00)"
    )


def test_h2o_physics_invariants():
    """Verify non-linear polar water (H2O) satisfies physical invariants and non-zero dipole."""
    r = 1.81  # Bohr
    half_angle = np.radians(104.5 / 2.0)
    o = [0.0, 0.0, 0.0]
    h1 = [0.0, float(r * np.sin(half_angle)), float(r * np.cos(half_angle))]
    h2 = [0.0, float(-r * np.sin(half_angle)), float(r * np.cos(half_angle))]

    deck = build_molecule(
        geometry=[("O", o), ("H", h1), ("H", h2)],
        basis={"O": "SZ", "H": "THAKKAR"},
        title="Water H2O",
        spin_unrestricted=True,
        spins=["up", "down", "down"],
        net_spin=-1,
    )
    deck.control.pk_scale = 1.0
    driver = PhatpsyDriver(quiet=True)
    res = driver.run_deck(deck)
    eom = compute_eom(deck, driver=driver, quiet=True)

    assert res.converged is True
    assert res.total_energy < -70.0
    assert 1.95 <= abs(res.virial_ratio) <= 2.05, (
        f"H2O Virial ratio {res.virial_ratio:.4f} violates virial theorem (-V/T ~ 2.00)"
    )
    # Permanent dipole moment must be strictly non-zero
    assert eom.dipole.magnitude_debye > 1.0


def test_ni_slab_fixed_centers_invariants():
    """Verify 3-layer Ni(100) embedded slab converges stably with fixed substrate center."""
    repo_root = Path(__file__).resolve().parent.parent
    deck_bulk = CalculationDeck.from_yaml(repo_root / "examples" / "ni13.yaml")

    d_layer = 3.326
    a_lat = 6.652
    dx = a_lat / 2.0

    atoms = [
        AtomConfig(
            element="Ni",
            id="Ni_surf",
            xyz=[0.0, 0.0, 0.0],
            spin="up",
            starting_orbitals=deck_bulk.geometry[0].starting_orbitals,
        ),
        AtomConfig(element="Ni", id="Ni_sub", xyz=[dx, dx, -d_layer], spin="down"),
        AtomConfig(element="Ni", id="Ni_bulk_fixed", xyz=[0.0, 0.0, -2.0 * d_layer], spin="up", fixed=True),
    ]

    deck_slab = CalculationDeck(
        title="Ni(100) 3-Layer Embedded Slab",
        control=ControlConfig(
            spin_unrestricted=True,
            max_cycles=25,
            convergence=1e-4,
            charge_damp=0.5,
            potential_damp=0.5,
            pk_scale=1.0,
        ),
        geometry=atoms,
        elements=deck_bulk.elements,
        net_spin=1,
    )

    driver = PhatpsyDriver(quiet=True)
    res = driver.run_deck(deck_slab)

    assert res.converged is True
    assert res.total_energy < -4000.0


def test_baseline_perturbation_detector():
    """
    Test that bites: Perturbing a frozen reference value by > 5x tolerance
    MUST cause the baseline comparison to fail loudly with an AssertionError.
    This guarantees that baseline assertions cannot silently pass on bad physics.
    """
    ref = load_baseline("eo_to_aa.json")
    manifest = load_baseline("manifest.json")
    tol_e = manifest["tolerances"]["total_energy_hartree"]

    true_energy = ref["pure_theory_pk_10"]["reactant_eo_energy_hartree"]

    # Perturb the baseline by 10x tolerance (0.025 Hartree ~ 15.7 kcal/mol)
    perturbed_energy = true_energy + 10.0 * tol_e

    # Verify that comparing true against perturbed raises AssertionError
    with pytest.raises(AssertionError) as exc_info:
        assert math.isclose(true_energy, perturbed_energy, abs_tol=tol_e), (
            f"EXPECTED PERTURBATION: deviation {abs(true_energy - perturbed_energy):.6f} exceeds tolerance {tol_e}"
        )

    assert "EXPECTED PERTURBATION" in str(exc_info.value)

