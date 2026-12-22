"""Scientific & schema regression tests for Rung 1 N2 and CO localized VB tutorials.

Matches the six-artifact tutorial rung contract (docs/development/tutorial_rung_template.md)
and pairs every regenerated-float tolerance with its numerical mechanism:

- Algebraic invariants (NOON sum, dipole Euclidean norm): magnitude-scaled ULP tolerance
  ``max(1e-12, 128 * eps * |scale|)`` covering 1-2 ULP rounding differences across
  macOS Accelerate and Linux OpenBLAS.
- Live single-point regeneration via ``run_localized_vb`` (``THREADS=1``):
  - Energy: ``1e-5 Ha`` — orbital-optimization stopping threshold (``control.convergence = 1e-6``,
    ``max_cycles = 200``); observed cross-run shifts are ``~5.7e-14 Ha`` (N2) and
    ``~2.3e-9 Ha`` (CO).
  - Virial ratio (``-V/T``): ``1e-4`` — propagated from orbital-rotation stopping precision
    onto kinetic and potential expectation values.
  - Dipole moment (``mu``): ``1e-4 D`` — one-electron expectation values are first-order
    sensitive to orbital-rotation stopping precision.
  - Binding energy (``D_e``): ``1e-3 eV`` — propagated from ``1e-5 Ha`` (~2.7e-4 eV) plus
    atomic-reference subtraction.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from phatpsy import CalculationDeck, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
N2_VB_DECK = REPO_ROOT / "examples" / "N2_localized_vb.yaml"
CO_VB_DECK = REPO_ROOT / "examples" / "CO_localized_vb.yaml"
N2_LEGACY_DECK = REPO_ROOT / "examples" / "n2.yaml"
CO_LEGACY_DECK = REPO_ROOT / "examples" / "CO.yaml"
N2_STASH = REPO_ROOT / "data" / "diagnostics" / "notebook_01_n2_prestash.json"
CO_STASH = REPO_ROOT / "data" / "diagnostics" / "notebook_02_co_prestash.json"
N2_NB = REPO_ROOT / "notebooks" / "01_N2_dinitrogen.ipynb"
CO_NB = REPO_ROOT / "notebooks" / "02_CO_carbon_monoxide.ipynb"

# Independent CODATA-2018 a.u. -> Debye factor (e * a0 in Debye)
_CODATA_DEBYE_PER_AU = 2.541746473

# Mechanism-backed cross-BLAS tolerances (matching prestash provenance.tolerances)
_REGEN_ENERGY_TOL_HA = 1.0e-5
_REGEN_VIRIAL_TOL = 1.0e-4
_REGEN_DIPOLE_TOL_D = 1.0e-4
_REGEN_DE_TOL_EV = 1.0e-3


def _ulp_tol(scale: float) -> float:
    return max(1.0e-12, 128.0 * math.ulp(1.0) * abs(scale))


def _bond_length(deck: CalculationDeck) -> float:
    a, b = deck.geometry[0].xyz, deck.geometry[1].xyz
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


@pytest.mark.parametrize(
    ("vb_path", "legacy_path", "expected_r", "expected_ids"),
    [
        (N2_VB_DECK, N2_LEGACY_DECK, 2.0744, ("N1", "N2")),
        (CO_VB_DECK, CO_LEGACY_DECK, 2.132, ("C1", "O1")),
    ],
)
def test_n2_co_reference_decks_round_trip_and_match_legacy_geometry(
    vb_path: Path,
    legacy_path: Path,
    expected_r: float,
    expected_ids: tuple[str, str],
) -> None:
    assert vb_path.is_file()
    assert legacy_path.is_file()

    deck = CalculationDeck.from_yaml(vb_path.read_text(encoding="utf-8"))
    round_tripped = CalculationDeck.from_yaml(deck.to_yaml())
    assert deck.to_yaml() == round_tripped.to_yaml()

    assert deck.net_spin == 0
    assert deck.physical_net_spin == 0
    assert deck.control.method == "localized_vb"
    assert deck.control.vb_wavefunction == "cas"
    assert deck.control.domain_mode == "bond_local"
    assert deck.control.core_embedding == "unprojected_eri"
    assert deck.control.environment_embedding == "exact_joint_pk"
    assert deck.control.integral_backend == "prolate"
    assert deck.control.spin_unrestricted is False
    assert deck.control.default_basis == "DZ"
    assert deck.control.convergence == pytest.approx(1.0e-6, rel=0.0, abs=0.0)
    assert deck.control.max_cycles == 200

    assert len(deck.geometry) == 2
    assert tuple(a.id for a in deck.geometry) == expected_ids
    for atom in deck.geometry:
        assert deck.get_effective_basis_for_atom(atom) == "DZ"
        assert atom.is_active is True

    assert _bond_length(deck) == pytest.approx(expected_r, abs=1.0e-12)

    legacy = CalculationDeck.from_yaml(legacy_path.read_text(encoding="utf-8"))
    assert tuple(a.id for a in legacy.geometry) == expected_ids
    assert _bond_length(legacy) == pytest.approx(expected_r, abs=1.0e-12)
    for a, b in zip(deck.geometry, legacy.geometry):
        assert a.element == b.element
        for c1, c2 in zip(a.xyz, b.xyz):
            assert abs(c1 - c2) < 1.0e-12


def test_co_valence_config_is_neutral_dative_pi() -> None:
    deck = CalculationDeck.from_yaml(CO_VB_DECK.read_text(encoding="utf-8"))
    c_atom, o_atom = deck.geometry
    assert c_atom.element == "C"
    assert o_atom.element == "O"

    # Neutral valence electron counts: C = 4, O = 6 (no formal charges)
    assert sum(o.occupation for o in c_atom.valence_config) == 4
    assert sum(o.occupation for o in o_atom.valence_config) == 6

    # Vacant pi acceptor on C connected to O1; doubly occupied lone_pair donor on O connected to C1
    c_vacant = [
        o for o in c_atom.valence_config
        if o.orbital_type == "pi" and o.occupation == 0 and o.connect_to == "O1"
    ]
    o_donor = [
        o for o in o_atom.valence_config
        if o.orbital_type == "lone_pair" and o.occupation == 2 and o.connect_to == "C1"
    ]
    assert len(c_vacant) == 1
    assert len(o_donor) == 1


@pytest.mark.parametrize(
    ("stash_path", "expected_deck", "expected_nb"),
    [
        (N2_STASH, "examples/N2_localized_vb.yaml", "01_N2_dinitrogen.ipynb"),
        (CO_STASH, "examples/CO_localized_vb.yaml", "02_CO_carbon_monoxide.ipynb"),
    ],
)
def test_n2_co_prestash_metadata_and_algebraic_invariants(
    stash_path: Path, expected_deck: str, expected_nb: str
) -> None:
    assert stash_path.is_file()
    data = json.loads(stash_path.read_text(encoding="utf-8"))
    assert data["artifact_role"] == "notebook_demonstration_stash"
    assert data["notebook"] == expected_nb

    tols = data["provenance"]["tolerances"]
    assert tols["energy_ha"] == pytest.approx(_REGEN_ENERGY_TOL_HA)
    assert tols["virial_ratio"] == pytest.approx(_REGEN_VIRIAL_TOL)
    assert tols["dipole_debye"] == pytest.approx(_REGEN_DIPOLE_TOL_D)

    cell3 = data["cells"]["3"]
    assert cell3["deck"] == expected_deck
    spec = cell3["demonstration_spec"]
    assert spec["method"] == "localized_vb_cas"
    assert spec["basis"] == "DZ"
    assert spec["integral_backend"] == "prolate"

    act = cell3["vb_active_space"]
    assert (act["n_electrons"], act["n_orbitals"], act["n_alpha"], act["n_beta"]) == (6, 6, 3, 3)
    assert act["n_determinants"] == math.comb(6, 3) ** 2 == 400

    noons = cell3["active_natural_occupations"]
    assert len(noons) == 6
    assert all(0.0 <= n <= 2.0 for n in noons)
    assert sum(noons) == pytest.approx(6.0, abs=_ulp_tol(6.0))

    if "dipole_vector_au" in cell3:
        vec = cell3["dipole_vector_au"]
        # C1 at z=0, O1 at z=+2.132: positive mu_z in physics convention is C^(d-) O^(d+)
        assert vec[2] > 0.0
        norm_d = math.sqrt(sum(v * v for v in vec)) * _CODATA_DEBYE_PER_AU
        assert cell3["dipole_moment_debye"] == pytest.approx(norm_d, abs=_ulp_tol(norm_d))
    else:
        assert cell3["dipole_moment_debye"] < 1.0e-6


@pytest.mark.parametrize(
    ("deck_path", "stash_path"),
    [
        (N2_VB_DECK, N2_STASH),
        (CO_VB_DECK, CO_STASH),
    ],
)
def test_n2_co_live_single_point_matches_committed_prestash(
    deck_path: Path, stash_path: Path
) -> None:
    deck = CalculationDeck.from_yaml(deck_path.read_text(encoding="utf-8"))
    ref = json.loads(stash_path.read_text(encoding="utf-8"))["cells"]["3"]
    state = run_localized_vb(deck, quiet=True)

    assert state["total_energy"] == pytest.approx(ref["total_energy_ha"], abs=_REGEN_ENERGY_TOL_HA)
    assert state["virial_ratio"] == pytest.approx(ref["virial_ratio"], abs=_REGEN_VIRIAL_TOL)
    assert state["dipole_moment_debye"] == pytest.approx(
        ref["dipole_moment_debye"], abs=_REGEN_DIPOLE_TOL_D
    )
    assert state["binding_energy_ev"] == pytest.approx(
        ref["binding_energy_ev"], abs=_REGEN_DE_TOL_EV
    )


@pytest.mark.parametrize("nb_path", [N2_NB, CO_NB])
def test_n2_co_notebooks_valid_and_populated(nb_path: Path) -> None:
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    assert "/bin/zsh" not in raw
    assert "569X" not in raw

    nb = json.loads(raw)
    assert nb.get("nbformat", 0) >= 4
    cells = nb.get("cells", [])
    assert len(cells) == 24
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            assert cell.get("outputs"), f"{nb_path.name} cell {idx} has empty outputs"

    cell1_src = "".join(cells[1].get("source", []))
    assert "OPENBLAS_NUM_THREADS" in cell1_src
    assert "PHATPSY_RERUN_LONG_CELLS" in cell1_src
