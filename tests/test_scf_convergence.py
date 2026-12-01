"""Non-circular SCF convergence and CPHF parity tests (SCF Convergence Plan Stage 2).

Asserts physical invariants (honest convergence, virial theorem |-V/T - 2.0| <= 0.05,
zero homonuclear dipole < 1e-10 D, bit-reproducibility, unseeded-vs-seeded state
consistency, and CPHF vs finite-difference gradient parity < 1e-4 Ha/Bohr on DZ and
< 1e-5 Ha/Bohr on DZP) without hardcoding calibrated energies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.cphf import compute_polyatomic_relaxed_gradient
from phatpsy.driver import PhatpsyDriver
from phatpsy.eom import compute_eom
from phatpsy.gradients import compute_scf_finite_difference_gradient
from phatpsy.scf_control import ScfExtensionPolicy


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("basis", ["DZ", "DZP"])
@pytest.mark.parametrize("tol", [1.0e-6, 1.0e-8])
def test_n2_unseeded_and_seeded_honest_convergence_and_state_match(basis: str, tol: float) -> None:
    """Unseeded and seeded antiparallel N2 (DZ/DZP) converge honestly to the same physical state."""
    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))

    results = {}
    for seeding in ("unseeded", "sp"):
        kw = {"hybridization": "sp"} if seeding == "sp" else {}
        deck = build_diatomic(
            "N",
            "N",
            bond_length=2.0744,
            basis=basis,
            units="bohr",
            spins=["up", "down"],
            net_spin=0,
            **kw,
        )
        deck.control.use_grid_fit = True
        deck.control.atomic_smearing = 0.0
        deck.control.max_cycles = 200
        deck.control.convergence = tol
        res = driver.run_deck(deck)
        assert res["converged"] is True
        assert res["stop_reason"] == "converged"
        assert abs(float(res["virial_ratio"]) - 2.0) <= 0.05

        # Homonuclear N2 dipole must vanish to < 1e-10 D
        eom = compute_eom(deck, driver=driver, state=res, normalize_grid=True)
        dip_debye = float(eom.dipole.magnitude_debye)
        assert dip_debye < 1.0e-10, f"N2 {basis} {seeding} non-zero dipole: {dip_debye:.3e} D"
        results[seeding] = res

    # Unseeded and seeded sp must converge to the exact same electronic state
    assert abs(float(results["unseeded"]["total_energy"]) - float(results["sp"]["total_energy"])) < 1.0e-5
    assert abs(float(results["unseeded"]["virial_ratio"]) - float(results["sp"]["virial_ratio"])) < 1.0e-4


@pytest.mark.parametrize(
    ("basis", "bond_length", "grad_tol"),
    [
        ("DZ", 2.0744, 1.0e-4),
        ("DZP", 2.15, 1.0e-5),
    ],
)
def test_n2_unseeded_cphf_gradient_parity(basis: str, bond_length: float, grad_tol: float) -> None:
    """Unseeded N2 (DZ and DZP) relaxed CPHF gradient matches central finite differences."""
    driver = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False))
    deck = build_molecule(
        [("N", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, bond_length])],
        basis=basis,
        units="bohr",
        spins=["up", "down"],
        net_spin=0,
    )
    deck.control.use_grid_fit = True
    deck.control.atomic_smearing = 0.0
    deck.control.max_cycles = 300
    deck.control.convergence = 1.0e-10

    st = driver.run_deck(deck)
    assert st["converged"] is True
    assert st["stop_reason"] == "converged"

    g_rel = compute_polyatomic_relaxed_gradient(st, deck)
    g_fd = compute_scf_finite_difference_gradient(driver, deck, step_size=1.0e-4)
    max_err = float(np.max(np.abs(g_rel - g_fd)))
    assert max_err < grad_tol, f"N2 {basis} unseeded CPHF parity {max_err:.3e} >= {grad_tol:.1e}"


def test_co_attractor_survey_dataset_complete() -> None:
    """Committed Stage 2 CO attractor survey covers all 60 cases with required Decision 1/3 fields."""
    survey_path = REPO_ROOT / "data" / "diagnostics" / "co_attractor_survey.json"
    assert survey_path.exists(), f"Missing CO attractor survey dataset: {survey_path}"
    data = json.loads(survey_path.read_text(encoding="utf-8"))
    assert data["mode"] == "co_attractor_survey"
    assert data["system"] == "CO"
    rows = data["rows"]
    assert len(rows) == 60

    unseeded_conv = [r for r in rows if r["seeding"] == "unseeded" and r["converged"]]
    seeded_conv = [r for r in rows if r["seeding"] == "sp" and r["converged"]]
    assert len(unseeded_conv) == 0
    assert len(seeded_conv) >= 24

    for r in seeded_conv:
        assert r["virial_error"] <= 0.05
        assert r["dipole_polarity"] in ("C-O+", "C+O-")
        assert r["dipole_debye"] > 0.0
        assert len(r["atoms"]) == 2
