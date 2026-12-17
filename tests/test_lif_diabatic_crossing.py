"""Tests for the textbook LiF ionic-vs-covalent diabatic-crossing example."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.diabatic_series import (
    DIABATIC_SERIES_SCHEMA_VERSION,
    DiabaticSeries,
    extract_diabatic_series,
    validate_diabatic_series,
)
from phatpsy.schema import CalculationDeck
from phatpsy.visualizer import (
    generate_diabatic_crossing_data,
    visualize_diabatic_crossing,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
IONIC_DECK_PATH = REPO_ROOT / "examples" / "LiF_ionic_localized_vb.yaml"
COVALENT_DECK_PATH = REPO_ROOT / "examples" / "LiF_covalent_localized_vb.yaml"
DATASET_PATH = REPO_ROOT / "data" / "diagnostics" / "lif_diabatic_series.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "12_LiF_Diabatic_Crossing.ipynb"

# Cross-BLAS tolerance notes:
# 1. Closed-form 2x2 Lowdin orthogonalization + LAPACK eigh checks use a
#    magnitude-scaled ULP tolerance: max(1e-12, 128 * eps * |scale|), where
#    eps = np.finfo(np.float64).eps (~2.22e-16). At |E| ~ 107 Ha, this is
#    ~3e-12 Ha (covers 1-2 ULP Accelerate vs OpenBLAS rounding in eigh).
# 2. Live single-point regeneration via BFGS with central finite-difference
#    gradients (h=1e-6, gtol=1e-6) uses energy tolerance 1e-6 Ha and
#    coupling/weight tolerance 1e-5. With FD step h=1e-6 and stopping
#    criterion gtol=1e-6, 1-ULP differences from OpenBLAS SIMD kernel dispatch
#    across heterogeneous runner CPU ISAs (or macOS Accelerate vs OpenBLAS)
#    can shift the BFGS stopping point and amplify to ~1e-8 Ha (observed:
#    1.16e-8 Ha delta on adiabatic_eigenvalues[1] on master commit 3cfdc59,
#    Dec 17, 2026: -106.74862328743657 vs -106.74862329905575 Ha). Setting
#    _REGEN_ENERGY_TOL_HA = 1.0e-6 Ha matches the optimizer's stopping
#    precision and still guards that a regenerated point matches the committed
#    dataset to optimizer precision; crossing location and weights are
#    unaffected at this scale (minimum gap ~3.7e-2 Ha; R=6.75 gap ~4.6e-2 Ha).
_EPS = float(np.finfo(np.float64).eps)
_EIGH_ULP_FACTOR = 128.0
_REGEN_ENERGY_TOL_HA = 1.0e-6
_REGEN_COUPLING_TOL = 1.0e-5


def _ulp_tol(reference: float, floor: float = 1.0e-12) -> float:
    return max(floor, _EIGH_ULP_FACTOR * _EPS * max(1.0, abs(float(reference))))


def _assert_structure_and_floats_match(
    actual,
    expected,
    *,
    energy_tol: float = _REGEN_ENERGY_TOL_HA,
    weight_tol: float = _REGEN_COUPLING_TOL,
    key_hint: str = "",
) -> None:
    """Recursively check exact structure/types/non-floats and documented float tolerances."""
    assert type(actual) is type(expected), f"Type mismatch at {key_hint}: {type(actual)} vs {type(expected)}"
    if isinstance(actual, dict):
        assert set(actual.keys()) == set(expected.keys()), f"Key mismatch at {key_hint}"
        for k in actual:
            _assert_structure_and_floats_match(
                actual[k],
                expected[k],
                energy_tol=energy_tol,
                weight_tol=weight_tol,
                key_hint=f"{key_hint}.{k}" if key_hint else str(k),
            )
    elif isinstance(actual, list):
        assert len(actual) == len(expected), f"Length mismatch at {key_hint}"
        for i, (a, b) in enumerate(zip(actual, expected)):
            _assert_structure_and_floats_match(
                a,
                b,
                energy_tol=energy_tol,
                weight_tol=weight_tol,
                key_hint=f"{key_hint}[{i}]",
            )
    elif isinstance(actual, float):
        is_weight_or_coupling = any(
            tok in key_hint for tok in ("weight", "s12", "v12", "h12")
        )
        tol = weight_tol if is_weight_or_coupling else max(energy_tol, _ulp_tol(expected))
        assert actual == pytest.approx(expected, rel=0.0, abs=tol), (
            f"Float mismatch at {key_hint}: {actual!r} vs {expected!r} (tol={tol:.3e})"
        )
    else:
        assert actual == expected, f"Value mismatch at {key_hint}: {actual!r} vs {expected!r}"


def _load_dataset() -> dict:
    assert DATASET_PATH.is_file(), f"Missing LiF dataset: {DATASET_PATH}"
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_lif_reference_yaml_decks_round_trip():
    """Both LiF reference YAML decks parse and round-trip cleanly via CalculationDeck."""
    for path, expected_n_specs, expected_wfn in (
        (IONIC_DECK_PATH, 6, "cas"),
        (COVALENT_DECK_PATH, 7, "pp"),
    ):
        assert path.is_file(), f"Missing YAML deck: {path}"
        raw_text = path.read_text(encoding="utf-8")
        deck = CalculationDeck.from_yaml(raw_text)
        assert deck.net_spin == 0
        assert deck.control.domain_mode == "strict_1c"
        assert deck.control.vb_wavefunction == expected_wfn
        assert deck.control.default_basis == "ADF-DZ"
        assert deck.control.sto_ng_primitives == 6
        assert len(deck.geometry) == 2
        assert [a.element for a in deck.geometry] == ["Li", "F"]
        assert len(deck.control.vb_orbital_specs) == expected_n_specs

        # Round-trip through YAML
        reparsed = CalculationDeck.from_yaml(deck.to_yaml())
        assert [a.element for a in reparsed.geometry] == ["Li", "F"]
        assert reparsed.control.default_basis == "ADF-DZ"
        assert len(reparsed.control.vb_orbital_specs) == expected_n_specs


def test_lif_diabatic_series_schema_and_metadata():
    """Committed LiF dataset validates strictly against the diabatic_series schema."""
    raw = _load_dataset()
    assert raw["synthetic"] is False
    assert "provenance" in raw
    assert raw["provenance"]["basis"] == "ADF-DZ"
    assert raw["provenance"]["sto_ng_primitives"] == 6

    series = extract_diabatic_series(raw)
    assert isinstance(series, DiabaticSeries)
    assert series.schema_version == DIABATIC_SERIES_SCHEMA_VERSION
    assert series.coordinate_units == "bohr"
    assert series.energy_units == "hartree"

    # Explicit validate_diabatic_series call on raw block
    validated = validate_diabatic_series(raw["diabatic_series"])
    assert len(validated.points) == len(series.points)
    assert len(series.points) >= 15

    meta = series.metadata
    assert meta["synthetic"] is False
    assert meta["basis"] == "ADF-DZ"
    assert "solver_config" in meta
    assert "non_default_settings" in meta["solver_config"]
    assert "atomic_asymptotes" in meta
    # ADF-DZ must bind F- (EA > 0)
    assert meta["atomic_asymptotes"]["ea_f_ha"] > 0.0
    assert meta["atomic_asymptotes"]["ip_minus_ea_ha"] > 0.0

    point_status = meta["point_status"]
    assert len(point_status) == len(series.points)
    for pt, st in zip(series.points, point_status):
        assert st["point_index"] == pt.point_index
        assert isinstance(st["converged"], bool)
        if not st["converged"]:
            assert st["obstructed"] is True
            assert pt.label is not None and "unconverged" in pt.label.lower()


def test_lif_diabatic_crossing_avoided_gap_and_weight_swap():
    """Diabatic curves cross, adiabatic curves avoid (gap > 0), and weights swap."""
    from tools.generate_lif_diabatic_series import (
        SHEET_ID_COV,
        SHEET_ID_ION,
        STRUCT_ID_COV,
        STRUCT_ID_ION,
    )

    series = extract_diabatic_series(_load_dataset())
    assert series is not None

    coords = [pt.coordinate for pt in series.points]
    assert all(coords[i + 1] > coords[i] for i in range(len(coords) - 1))

    diffs = [
        pt.structure_energies[STRUCT_ID_ION] - pt.structure_energies[STRUCT_ID_COV]
        for pt in series.points
    ]
    # Short R is ionic (E_ion < E_cov); long R is covalent (E_ion > E_cov)
    assert diffs[0] < 0.0, f"Expected ionic ground state at short R={coords[0]}, got dE={diffs[0]}"
    assert diffs[-1] > 0.0, f"Expected covalent ground state at long R={coords[-1]}, got dE={diffs[-1]}"

    # Count sign changes — textbook single crossing
    sign_changes = [
        i for i in range(len(diffs) - 1) if diffs[i] < 0.0 and diffs[i + 1] > 0.0
    ]
    assert len(sign_changes) == 1, f"Expected single diabatic crossing, found indices {sign_changes}"

    # Adiabatic gap strictly positive at every point, including the crossing bracket
    for pt in series.points:
        gap = pt.adiabatic_gap_ha
        assert gap is not None and gap > 0.0
        # Adiabatic eigenvalues strictly bracket diabatic diagonals (up to ULP)
        e_min = min(pt.structure_energies.values())
        e_max = max(pt.structure_energies.values())
        assert pt.adiabatic_eigenvalues[0] <= e_min + _ulp_tol(e_min)
        assert pt.adiabatic_eigenvalues[1] >= e_max - _ulp_tol(e_max)
        # Character tags
        assert pt.character_tags[SHEET_ID_ION] == "ionic"
        assert pt.character_tags[STRUCT_ID_ION] == "ionic"
        assert pt.character_tags[SHEET_ID_COV] == "covalent"
        assert pt.character_tags[STRUCT_ID_COV] == "covalent"

    # Weights swap cleanly from ionic-dominated to covalent-dominated
    w_ion_start = series.points[0].structure_weights[STRUCT_ID_ION]
    w_ion_end = series.points[-1].structure_weights[STRUCT_ID_ION]
    assert w_ion_start > 0.9
    assert w_ion_end < 0.05

    # Crossing bracket has weights straddling 0.5
    ic = sign_changes[0]
    assert series.points[ic].structure_weights[STRUCT_ID_ION] > 0.5
    assert series.points[ic + 1].structure_weights[STRUCT_ID_ION] < 0.5

    # Minimum adiabatic gap is finite and positive
    min_gap = series.minimum_adiabatic_gap()
    assert min_gap is not None
    assert min_gap["gap_ha"] > 0.0


def test_lif_lowdin_orthogonalization_matches_independent_eigh():
    """Stored adiabatic eigenvalues and weights match independent S^{-1/2} H S^{-1/2} eigh."""
    from tools.generate_lif_diabatic_series import STRUCT_ID_COV, STRUCT_ID_ION

    series = extract_diabatic_series(_load_dataset())
    assert series is not None

    for pt, st in zip(series.points, series.metadata["point_status"]):
        noci = st["noci"]
        h_raw = np.array(
            [
                [noci["e_ionic_raw_ha"], noci["h12_raw_ha"]],
                [noci["h12_raw_ha"], noci["e_covalent_raw_ha"]],
            ],
            dtype=np.float64,
        )
        s_raw = np.array([[1.0, noci["s12"]], [noci["s12"], 1.0]], dtype=np.float64)
        sw, sv = np.linalg.eigh(s_raw)
        x_low = sv @ np.diag(sw ** -0.5) @ sv.T
        h_low = x_low @ h_raw @ x_low
        evals, evecs = np.linalg.eigh(h_low)

        assert pt.structure_energies[STRUCT_ID_ION] == pytest.approx(
            float(h_low[0, 0]), rel=0.0, abs=_ulp_tol(h_low[0, 0])
        )
        assert pt.structure_energies[STRUCT_ID_COV] == pytest.approx(
            float(h_low[1, 1]), rel=0.0, abs=_ulp_tol(h_low[1, 1])
        )
        assert pt.adiabatic_eigenvalues[0] == pytest.approx(
            float(evals[0]), rel=0.0, abs=_ulp_tol(evals[0])
        )
        assert pt.adiabatic_eigenvalues[1] == pytest.approx(
            float(evals[1]), rel=0.0, abs=_ulp_tol(evals[1])
        )
        assert pt.structure_weights[STRUCT_ID_ION] == pytest.approx(
            float(evecs[0, 0] ** 2), rel=0.0, abs=_ulp_tol(1.0)
        )
        assert pt.structure_weights[STRUCT_ID_COV] == pytest.approx(
            float(evecs[1, 0] ** 2), rel=0.0, abs=_ulp_tol(1.0)
        )
        assert math.isclose(
            sum(pt.structure_weights.values()), 1.0, rel_tol=0.0, abs_tol=1.0e-12
        )


def test_lif_single_point_regeneration_matches_committed():
    """Regenerating one point near the crossing matches committed JSON within documented tolerance."""
    from tools.generate_lif_diabatic_series import evaluate_lif_point

    raw = _load_dataset()
    points = raw["diabatic_series"]["points"]
    target_idx = next(
        i for i, pt in enumerate(points) if math.isclose(pt["coordinate"], 6.75, abs_tol=1.0e-9)
    )
    committed_pt = points[target_idx]
    regen = evaluate_lif_point(r_bohr=6.75, point_index=target_idx)
    assert regen["status"]["converged"] is True
    _assert_structure_and_floats_match(regen["point_dict"], committed_pt)


def test_lif_visualizer_scrubber_and_notebook_exist(tmp_path: Path):
    """Dataset renders cleanly through visualize_diabatic_crossing and notebook JSON is valid."""
    data = generate_diabatic_crossing_data(DATASET_PATH)
    assert data["mode"] == "diabatic_crossing"
    assert data["synthetic"] is False
    assert data["n_obstructed_points"] == 0
    assert data["crossing_marker"] is not None

    out_html = tmp_path / "lif_diabatic_viewer.html"
    html_str = visualize_diabatic_crossing(
        DATASET_PATH, output_path=out_html, open_browser=False
    )
    assert out_html.is_file()
    assert 'data-crossing-marker="true"' in html_str

    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat", 0) >= 4
    assert len(nb.get("cells", [])) >= 6
