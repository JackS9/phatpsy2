"""Scientific & schema regression tests for Rung 2a NO open-shell radical tutorial.

Matches the six-artifact tutorial rung contract (docs/development/tutorial_rung_template.md)
and pairs every regenerated-float tolerance with its numerical mechanism:

- Algebraic invariants (NOON sum = 7, Löwdin spin-population sum = 1, dipole Euclidean
  norm conversion): magnitude-scaled ULP tolerance ``max(1e-12, 128 * eps * |scale|)``
  covering 1-2 ULP rounding differences across macOS Accelerate and Linux OpenBLAS.
- Live single-point regeneration via ``run_localized_vb`` (``THREADS=1``):
  - Energy: ``1e-5 Ha`` — orbital-optimization stopping threshold
    (``control.convergence = 1e-8``, ``max_cycles = 400``, vs. ``1e-7`` / ``250`` in
    ``tools/run_no_ni100_dissociation.py``) plus 8-decimal JSON rounding (observed
    difference ``4.85e-9 Ha``).
  - Virial ratio (``-V/T``): ``1e-4`` — propagated from orbital-rotation stopping precision
    onto kinetic and potential expectation values.
  - Dipole moment (``mu``): ``1e-4 D`` — one-electron expectation values are first-order
    sensitive to orbital-rotation stopping precision.
  - Active NOONs & Löwdin spin populations: ``1e-3`` — 1-RDM eigenvalues and orthogonalized
    spin populations against 4-decimal rounded dataset entries.
  - Binding energy (``D_e``): ``1e-3 eV`` — propagated from ``1e-5 Ha`` (~2.7e-4 eV) plus
    6-8 decimal JSON rounding of ``total_energy_ha`` and ``separated_atoms_ha``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy import CalculationDeck, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
NO_VB_DECK = REPO_ROOT / "examples" / "NO_localized_vb.yaml"
NO_LEGACY_DECK = REPO_ROOT / "examples" / "NO.yaml"
STAGE1_JSON = REPO_ROOT / "data" / "no_ni100_dissociation" / "stage1_gas_benchmarks.json"
NO_NB = REPO_ROOT / "notebooks" / "13_NO_open_shell_radical.ipynb"

# Independent CODATA-2018 conversion factors
_CODATA_DEBYE_PER_AU = 2.541746473
_CODATA_EV_PER_HA = 27.211386245988

# Mechanism-backed cross-BLAS tolerances
_REGEN_ENERGY_TOL_HA = 1.0e-5
_REGEN_VIRIAL_TOL = 1.0e-4
_REGEN_DIPOLE_TOL_D = 1.0e-4
_REGEN_POP_TOL = 1.0e-3
_REGEN_DE_TOL_EV = 1.0e-3


def _ulp_tol(scale: float) -> float:
    return max(1.0e-12, 128.0 * math.ulp(1.0) * abs(scale))


def _bond_length(deck: CalculationDeck) -> float:
    a, b = deck.geometry[0].xyz, deck.geometry[1].xyz
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def test_no_reference_decks_round_trip_and_match_legacy_geometry() -> None:
    assert NO_VB_DECK.is_file()
    assert NO_LEGACY_DECK.is_file()

    deck = CalculationDeck.from_yaml(NO_VB_DECK.read_text(encoding="utf-8"))
    round_tripped = CalculationDeck.from_yaml(deck.to_yaml())
    assert deck.to_yaml() == round_tripped.to_yaml()

    assert deck.net_spin == 1
    assert deck.physical_net_spin == 1
    assert deck.control.method == "masked_vb"
    assert deck.control.vb_wavefunction == "cas"
    assert deck.control.domain_mode == "bond_local"
    assert deck.control.core_embedding == "exact_backprojected"
    assert deck.control.environment_embedding == "none"
    assert deck.control.integral_backend == "sto_ng"
    assert deck.control.sto_ng_primitives == 6
    assert deck.control.spin_unrestricted is False
    assert deck.control.default_basis == "DZP"
    assert deck.control.convergence == pytest.approx(1.0e-8, rel=0.0, abs=0.0)
    assert deck.control.max_cycles == 400

    assert len(deck.geometry) == 2
    assert tuple(a.id for a in deck.geometry) == ("N1", "O1")
    for atom in deck.geometry:
        assert deck.get_effective_basis_for_atom(atom) == "DZP"
        assert atom.is_active is True
    assert _bond_length(deck) == pytest.approx(2.1747, abs=1.0e-12)

    legacy = CalculationDeck.from_yaml(NO_LEGACY_DECK.read_text(encoding="utf-8"))
    assert legacy.net_spin == 0
    assert legacy.physical_net_spin == 1
    assert tuple(a.id for a in legacy.geometry) == ("N1", "O1")
    assert _bond_length(legacy) == pytest.approx(2.1747, abs=1.0e-12)
    for a, b in zip(deck.geometry, legacy.geometry):
        assert a.element == b.element
        for c1, c2 in zip(a.xyz, b.xyz):
            assert abs(c1 - c2) < 1.0e-12


def test_no_valence_config_is_neutral_doublet() -> None:
    deck = CalculationDeck.from_yaml(NO_VB_DECK.read_text(encoding="utf-8"))
    n_atom, o_atom = deck.geometry
    assert n_atom.element == "N"
    assert o_atom.element == "O"

    # Neutral valence electron counts: N = 5, O = 6 (11 total valence electrons)
    assert sum(o.occupation for o in n_atom.valence_config) == 5
    assert sum(o.occupation for o in o_atom.valence_config) == 6

    # Explicit orbital spins yield 2S = (+1) + (0) = 1
    assert n_atom.net_orbital_spin == pytest.approx(1.0, abs=1.0e-12)
    assert o_atom.net_orbital_spin == pytest.approx(0.0, abs=1.0e-12)
    assert sum(a.net_orbital_spin for a in deck.geometry) == pytest.approx(1.0, abs=1.0e-12)


def test_stage1_no_dataset_schema_and_invariants() -> None:
    assert STAGE1_JSON.is_file()
    data = json.loads(STAGE1_JSON.read_text(encoding="utf-8"))

    assert "metadata" in data
    assert "atoms" in data
    assert "species" in data and "NO" in data["species"]
    assert "no_pec" in data and {"SZ", "DZP"} <= set(data["no_pec"].keys())

    expt = data["metadata"]["experimental_report_only"]["NO"]
    assert expt["re_bohr"] == pytest.approx(2.1747, abs=1.0e-12)
    assert expt["de_ev"] == pytest.approx(6.61, abs=1.0e-12)

    for basis in ("SZ", "SZP", "DZP"):
        rec = data["species"]["NO"][basis]
        assert rec["converged"] is True
        noons = rec["active_natural_occupations"]
        assert len(noons) == 6
        assert sum(noons) == pytest.approx(7.0, abs=1.0e-3)
        de_ev_check = (rec["separated_atoms_ha"] - rec["total_energy_ha"]) * _CODATA_EV_PER_HA
        assert rec["de_ev"] == pytest.approx(de_ev_check, abs=_REGEN_DE_TOL_EV)
        assert abs(rec["virial_ratio"] - 2.0) <= 0.05

    pec_dzp = data["no_pec"]["DZP"]
    assert len(pec_dzp) == 12
    pt_eq = next(p for p in pec_dzp if p["r_bohr"] == 2.1747)
    pt_diss = next(p for p in pec_dzp if p["r_bohr"] == 8.0)
    assert pt_diss["mayer_bo"] < 1.0e-3
    assert pt_diss["energy_ha"] == pytest.approx(
        data["species"]["NO"]["DZP"]["separated_atoms_ha"], abs=1.0e-4
    )
    assert pt_eq["energy_ha"] < pt_diss["energy_ha"]


def test_no_live_single_point_matches_dataset_and_invariants() -> None:
    deck = CalculationDeck.from_yaml(NO_VB_DECK.read_text(encoding="utf-8"))
    state = run_localized_vb(deck, quiet=True)
    data = json.loads(STAGE1_JSON.read_text(encoding="utf-8"))
    pt_eq = next(p for p in data["no_pec"]["DZP"] if p["r_bohr"] == 2.1747)

    assert state["converged"] is True
    assert state["ispin"] == 2
    act = state["vb_active_space"]
    assert (act["n_electrons"], act["n_orbitals"]) == (7, 6)
    assert (act["n_alpha"], act["n_beta"]) == (4, 3)
    assert act["n_determinants"] == math.comb(6, 4) * math.comb(6, 3)

    # Energy matches benchmark dataset at R = 2.1747 Bohr within mechanism-backed tolerance
    assert state["total_energy"] == pytest.approx(pt_eq["energy_ha"], abs=_REGEN_ENERGY_TOL_HA)

    # Virial invariant & parity
    assert abs(state["virial_ratio"] - 2.0) <= 0.05
    assert state["virial_ratio"] == pytest.approx(1.9941, abs=_REGEN_VIRIAL_TOL)

    # Dipole CODATA norm invariant & N^{delta-} O^{delta+} sign (mu_z > 0)
    dip_vec = [float(x) for x in state["dipole_vector_au"]]
    mu_from_vec = math.sqrt(sum(c * c for c in dip_vec)) * _CODATA_DEBYE_PER_AU
    assert state["dipole_moment_debye"] == pytest.approx(mu_from_vec, abs=_ulp_tol(mu_from_vec))
    assert state["dipole_moment_debye"] == pytest.approx(0.2710, abs=_REGEN_DIPOLE_TOL_D)
    assert dip_vec[2] > 0.0

    # Active NOONs sum to 7 and match dataset entries
    noons = [float(x) for x in state["active_natural_occupations"]]
    assert sum(noons) == pytest.approx(7.0, abs=_ulp_tol(7.0))
    for got, ref in zip(noons, pt_eq["active_natural_occupations"]):
        assert got == pytest.approx(ref, abs=_REGEN_POP_TOL)

    # Löwdin spin populations sum to 1 and localize predominantly on N1
    S = np.asarray(state["ao_overlap"], dtype=float)
    Ds_ab = np.asarray(state["rdm1_ao_spin"], dtype=float)
    D_spin = Ds_ab[0] - Ds_ab[1]
    eigvals, eigvecs = np.linalg.eigh(S)
    S_half = (eigvecs * np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
    spin_diag = np.diag(S_half @ D_spin @ S_half)
    iatomx = np.asarray(state["basis_info"]["iatomx"])
    n_spin = float(spin_diag[iatomx == 1].sum())
    o_spin = float(spin_diag[iatomx == 2].sum())
    assert n_spin + o_spin == pytest.approx(1.0, abs=_ulp_tol(1.0))
    assert n_spin > o_spin > 0.0
    assert n_spin == pytest.approx(0.6596, abs=_REGEN_POP_TOL)
    assert o_spin == pytest.approx(0.3404, abs=_REGEN_POP_TOL)


def test_no_notebook_is_valid_nbformat_and_populated() -> None:
    assert NO_NB.is_file()
    nb = json.loads(NO_NB.read_text(encoding="utf-8"))
    assert nb.get("nbformat", 0) >= 4
    cells = nb.get("cells", [])
    assert len(cells) == 14

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 6

    setup_src = "".join(code_cells[0].get("source", []))
    for env_var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "PHATPSY_RERUN_LONG_CELLS",
    ):
        assert env_var in setup_src, f"Missing {env_var} in notebook setup cell"

    for idx, cell in enumerate(code_cells):
        outputs = cell.get("outputs", [])
        assert outputs, f"Code cell {idx} in {NO_NB.name} has empty outputs"
        for out in outputs:
            assert out.get("output_type") != "error", f"Error output in code cell {idx}: {out}"
