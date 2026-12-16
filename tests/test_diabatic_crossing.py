"""Tests for the ``diabatic_series`` schema, synthetic crossing fixture, and scrubber."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import pytest

from phatpsy.diabatic_series import (
    ALLOWED_CHARACTER_TAGS,
    DIABATIC_SERIES_SCHEMA_VERSION,
    DiabaticSeries,
    DiabaticSeriesPoint,
    DiabaticSeriesValidationError,
    PointGeometry,
    extract_diabatic_series,
    validate_diabatic_series,
)
from phatpsy.visualizer import (
    CHARACTER_TAG_COLORS,
    generate_diabatic_crossing_data,
    generate_diabatic_crossing_html,
    visualize_diabatic_crossing,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "diabatic_crossing_synthetic.json"
LEGACY_IRC_PATH = REPO_ROOT / "data" / "eo_to_aa_localized_vb" / "irc_trajectory.json"
LEGACY_SHEET_PATH = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Synthetic fixture integrity & analytic 2x2 oracle
# ---------------------------------------------------------------------------


def _assert_payloads_match(actual, expected, *, abs_tol: float = 1.0e-12) -> None:
    """Recursively compare JSON payloads with exact non-float equality and tight float tolerance."""
    assert type(actual) is type(expected)
    if isinstance(actual, dict):
        assert set(actual.keys()) == set(expected.keys())
        for k in actual:
            _assert_payloads_match(actual[k], expected[k], abs_tol=abs_tol)
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_payloads_match(a, b, abs_tol=abs_tol)
    elif isinstance(actual, float):
        assert actual == pytest.approx(expected, abs=abs_tol)
    else:
        assert actual == expected


def test_synthetic_fixture_validates_and_matches_generator():
    """Committed fixture validates strictly and matches the generator script output."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import generate_diabatic_crossing_fixture as gen

    committed = _load_fixture()
    regenerated = gen.build_synthetic_crossing_payload()
    # Compare floats within 1e-12 to allow 1-2 ULP BLAS differences (macOS Accelerate vs OpenBLAS).
    _assert_payloads_match(committed, regenerated, abs_tol=1.0e-12)

    series = extract_diabatic_series(committed)
    assert isinstance(series, DiabaticSeries)
    assert series.schema_version == DIABATIC_SERIES_SCHEMA_VERSION
    assert series.energy_units == "hartree"
    assert len(series.points) == gen.N_POINTS


def test_synthetic_fixture_matches_analytic_2x2_and_weight_normalization():
    """Adiabatic eigenvalues match analytic 2x2 formula to 1e-10 Ha; weights sum to 1 within 1e-9."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import generate_diabatic_crossing_fixture as gen

    series = extract_diabatic_series(_load_fixture())
    assert series is not None

    for pt in series.points:
        h_ion, h_cov, v12 = gen.diabatic_hamiltonian_2x2(pt.coordinate)
        mean_e = 0.5 * (h_ion + h_cov)
        half_diff = 0.5 * (h_ion - h_cov)
        rad = math.sqrt(half_diff * half_diff + v12 * v12)
        e0_analytic = mean_e - rad
        e1_analytic = mean_e + rad

        assert abs(pt.adiabatic_eigenvalues[0] - e0_analytic) < 1.0e-10
        assert abs(pt.adiabatic_eigenvalues[1] - e1_analytic) < 1.0e-10

        w_sum = sum(pt.structure_weights.values())
        assert abs(w_sum - 1.0) < 1.0e-9
        assert all(w >= 0.0 for w in pt.structure_weights.values())


def test_synthetic_fixture_crossing_avoidance_and_weight_swap():
    """Diabatic curves cross, adiabatic curves avoid, weights swap, min gap at crossing."""
    series = extract_diabatic_series(_load_fixture())
    assert series is not None

    p0 = series.points[0]
    p_end = series.points[-1]

    # Diabatic curves cross: ionic lower at short R, covalent lower at long R
    assert p0.sheet_energies["ionic_sheet"] < p0.sheet_energies["covalent_sheet"]
    assert p_end.sheet_energies["ionic_sheet"] > p_end.sheet_energies["covalent_sheet"]

    # Structure weights swap across the crossing
    assert p0.structure_weights["ionic_vb"] > 0.9
    assert p0.structure_weights["covalent_vb"] < 0.1
    assert p_end.structure_weights["covalent_vb"] > 0.9
    assert p_end.structure_weights["ionic_vb"] < 0.1

    # Adiabatic curves avoid everywhere; minimum gap is at exact crossing R = 5.5 Bohr
    gaps = series.adiabatic_gaps_ha()
    assert all(g is not None and g > 0.02 for g in gaps)
    min_gap = series.minimum_adiabatic_gap()
    assert min_gap is not None
    assert min_gap["coordinate"] == pytest.approx(5.5, abs=1.0e-12)
    assert min_gap["gap_ha"] == pytest.approx(2.0 * 0.012, abs=1.0e-10)

    p_cross = series.points[min_gap["point_index"]]
    assert p_cross.structure_weights["ionic_vb"] == pytest.approx(0.5, abs=1.0e-10)
    assert p_cross.structure_weights["covalent_vb"] == pytest.approx(0.5, abs=1.0e-10)


# ---------------------------------------------------------------------------
# 2. Strict schema validation (fail loudly on violations)
# ---------------------------------------------------------------------------


def test_schema_supports_all_three_character_tags():
    """All three allowed character tags (covalent, ionic, spin-sheet) validate cleanly."""
    assert ALLOWED_CHARACTER_TAGS == frozenset({"covalent", "ionic", "spin-sheet"})
    pt = DiabaticSeriesPoint(
        point_index=0,
        coordinate=2.0,
        geometry=PointGeometry(elements=("N", "O"), coords_bohr=((0.0, 0.0, 0.0), (0.0, 0.0, 2.0))),
        sheet_energies={"s_cov": -129.1, "s_ion": -129.0, "s_spin": -128.9},
        structure_weights={"vb_cov": 0.5, "vb_ion": 0.3, "vb_spin": 0.2},
        structure_energies={"vb_cov": -129.1, "vb_ion": -129.0, "vb_spin": -128.9},
        adiabatic_eigenvalues=(-129.15, -128.98, -128.87),
        character_tags={
            "s_cov": "covalent",
            "s_ion": "ionic",
            "s_spin": "spin-sheet",
            "vb_cov": "covalent",
            "vb_ion": "ionic",
            "vb_spin": "spin-sheet",
        },
    )
    series = DiabaticSeries(points=(pt,))
    round_trip = validate_diabatic_series(series.to_dict())
    assert round_trip == series


def test_schema_rejects_bad_version_and_units():
    payload = copy.deepcopy(_load_fixture()["diabatic_series"])
    bad_ver = copy.deepcopy(payload)
    bad_ver["schema_version"] = "9.9"
    with pytest.raises(DiabaticSeriesValidationError, match="schema_version"):
        validate_diabatic_series(bad_ver)

    bad_eu = copy.deepcopy(payload)
    bad_eu["energy_units"] = "kcal/mol"
    with pytest.raises(DiabaticSeriesValidationError, match="energy_units"):
        validate_diabatic_series(bad_eu)

    bad_gu = copy.deepcopy(payload)
    bad_gu["points"][0]["geometry"]["units"] = "angstrom"
    with pytest.raises(DiabaticSeriesValidationError, match="geometry.units"):
        validate_diabatic_series(bad_gu)


def test_schema_rejects_unnormalized_weights_and_mismatched_keys():
    payload = copy.deepcopy(_load_fixture()["diabatic_series"])

    bad_sum = copy.deepcopy(payload)
    bad_sum["points"][0]["structure_weights"]["ionic_vb"] += 1.0e-5
    with pytest.raises(DiabaticSeriesValidationError, match="sum to 1.0"):
        validate_diabatic_series(bad_sum)

    bad_neg = copy.deepcopy(payload)
    bad_neg["points"][0]["structure_weights"] = {"ionic_vb": 1.2, "covalent_vb": -0.2}
    with pytest.raises(DiabaticSeriesValidationError, match="must be >="):
        validate_diabatic_series(bad_neg)

    bad_keys = copy.deepcopy(payload)
    bad_keys["points"][0]["structure_energies"] = {"ionic_vb": -107.0, "other_vb": -106.9}
    with pytest.raises(DiabaticSeriesValidationError, match="must match structure_weights keys"):
        validate_diabatic_series(bad_keys)


def test_schema_rejects_bad_character_tags_and_unsorted_eigenvalues():
    payload = copy.deepcopy(_load_fixture()["diabatic_series"])

    bad_tag = copy.deepcopy(payload)
    bad_tag["points"][0]["character_tags"]["ionic_vb"] = "unknown_character"
    with pytest.raises(DiabaticSeriesValidationError, match="character_tags"):
        validate_diabatic_series(bad_tag)

    missing_tag = copy.deepcopy(payload)
    del missing_tag["points"][0]["character_tags"]["covalent_sheet"]
    with pytest.raises(DiabaticSeriesValidationError, match="missing tag"):
        validate_diabatic_series(missing_tag)

    unsorted_eigs = copy.deepcopy(payload)
    e0, e1 = unsorted_eigs["points"][0]["adiabatic_eigenvalues"]
    unsorted_eigs["points"][0]["adiabatic_eigenvalues"] = [e1, e0]
    with pytest.raises(DiabaticSeriesValidationError, match="sorted ascending"):
        validate_diabatic_series(unsorted_eigs)


def test_schema_rejects_raw_tensors_and_unknown_keys():
    payload = copy.deepcopy(_load_fixture()["diabatic_series"])

    raw_tensor = copy.deepcopy(payload)
    raw_tensor["points"][0]["ci_vector"] = [0.7, 0.7]
    with pytest.raises(DiabaticSeriesValidationError, match="forbidden raw tensor"):
        validate_diabatic_series(raw_tensor)

    unknown_key = copy.deepcopy(payload)
    unknown_key["unexpected_field"] = 123
    with pytest.raises(DiabaticSeriesValidationError, match="unknown key"):
        validate_diabatic_series(unknown_key)


def test_extract_diabatic_series_none_on_legacy_and_raises_on_malformed():
    assert extract_diabatic_series({"energies_hartree": [-1.0, -0.9]}) is None
    assert extract_diabatic_series({"diabatic_series": None, "energies_hartree": [-1.0]}) is None

    with pytest.raises(DiabaticSeriesValidationError):
        extract_diabatic_series({"diabatic_series": {"schema_version": "1.0", "points": []}})


# ---------------------------------------------------------------------------
# 3. Scrubber rendering on synthetic fixture
# ---------------------------------------------------------------------------


def test_scrubber_data_and_html_for_synthetic_fixture(tmp_path: Path):
    """Scrubber payload colors by character tag, marks min gap, and renders standalone HTML."""
    data = generate_diabatic_crossing_data(FIXTURE_PATH)
    assert data["mode"] == "diabatic_crossing"
    assert data["schema_version"] == DIABATIC_SERIES_SCHEMA_VERSION

    # Colors follow character tags, not adiabatic index
    curve_by_id = {c["id"]: c for c in data["sheet_curves"]}
    assert curve_by_id["ionic_sheet"]["character_tag"] == "ionic"
    assert curve_by_id["ionic_sheet"]["color"] == CHARACTER_TAG_COLORS["ionic"]
    assert curve_by_id["covalent_sheet"]["character_tag"] == "covalent"
    assert curve_by_id["covalent_sheet"]["color"] == CHARACTER_TAG_COLORS["covalent"]

    # Crossing marker located at minimum adiabatic gap
    cm = data["crossing_marker"]
    assert cm is not None
    assert cm["coordinate"] == pytest.approx(5.5, abs=1.0e-12)
    assert cm["gap_ha"] == pytest.approx(0.024, abs=1.0e-10)

    # Weights swap between first and last frames
    w_start = {w["id"]: w["weight"] for w in data["frames"][0]["structure_weights"]}
    w_end = {w["id"]: w["weight"] for w in data["frames"][-1]["structure_weights"]}
    assert w_start["ionic_vb"] > w_start["covalent_vb"]
    assert w_end["covalent_vb"] > w_end["ionic_vb"]

    # Standalone HTML rendering & file export
    out_html = tmp_path / "crossing_viewer.html"
    html_str = visualize_diabatic_crossing(FIXTURE_PATH, output_path=out_html, open_browser=False)
    assert out_html.is_file()
    assert "<!DOCTYPE html>" in html_str
    assert 'id="scrubber-slider"' in html_str
    assert 'id="energy-svg"' in html_str
    assert 'id="geom-svg"' in html_str
    assert 'id="weights-container"' in html_str
    assert 'data-crossing-marker="true"' in html_str
    assert CHARACTER_TAG_COLORS["ionic"] in html_str
    assert CHARACTER_TAG_COLORS["covalent"] in html_str


# ---------------------------------------------------------------------------
# 4. Legacy JSON graceful sheet-level fallback
# ---------------------------------------------------------------------------


def test_legacy_committed_irc_json_renders_sheet_level_fallback():
    """Existing committed IRC JSON lacking diabatic_series renders cleanly as fallback."""
    assert LEGACY_IRC_PATH.is_file()
    data = generate_diabatic_crossing_data(LEGACY_IRC_PATH)
    assert data["mode"] == "legacy_sheet_fallback"
    assert data["crossing_marker"] is None
    assert len(data["sheet_curves"]) == 1
    assert len(data["frames"]) == 58
    assert len(data["frames"][0]["atoms"]) == 7
    assert data["frames"][0]["structure_weights"] == []

    html_str = generate_diabatic_crossing_html(LEGACY_IRC_PATH)
    assert "Legacy sheet-level view" in html_str
    assert 'id="scrubber-slider"' in html_str


def test_legacy_committed_multisheet_diagnostic_renders_sheet_level_fallback():
    """Existing committed forward/reverse diagnostic JSON renders two sheets in fallback."""
    assert LEGACY_SHEET_PATH.is_file()
    data = generate_diabatic_crossing_data(LEGACY_SHEET_PATH)
    assert data["mode"] == "legacy_sheet_fallback"
    sheet_ids = {c["id"] for c in data["sheet_curves"]}
    assert {"forward", "reverse"}.issubset(sheet_ids)
    assert len(data["frames"]) > 0

    html_str = generate_diabatic_crossing_html(LEGACY_SHEET_PATH)
    assert "Legacy sheet-level view" in html_str


def test_legacy_neb_dict_fallback_and_invalid_empty_dict():
    neb_dict = {
        "title": "Legacy NEB",
        "path_distances": [0.0, 0.5, 1.0],
        "energies_hartree": [-10.0, -9.95, -10.02],
    }
    data = generate_diabatic_crossing_data(neb_dict)
    assert data["mode"] == "legacy_sheet_fallback"
    assert len(data["frames"]) == 3
    assert data["sheet_curves"][0]["energies_ha"] == [-10.0, -9.95, -10.02]

    with pytest.raises(ValueError, match="no 'diabatic_series' block"):
        generate_diabatic_crossing_data({"unrelated": 1})
