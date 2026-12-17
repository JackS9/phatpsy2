"""Tests for the ``diabatic_series`` schema, synthetic crossing fixture, and scrubber."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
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


# ---------------------------------------------------------------------------
# 5. Slice 2: Exact biorthogonal CAS NOCI oracle & MECP/NEB emission hooks
# ---------------------------------------------------------------------------


def test_cas_biorthogonal_noci_matches_determinant_oracle():
    """Exact Schur-complement + SVD biorthogonal CAS NOCI matches determinant oracle to 1e-12."""
    from pyscf import fci, gto
    from phatpsy.diabatic_series import compute_cas_biorthogonal_noci

    mol = gto.M(atom="Be 0 0 0; H 0 0 1.6; H 0 1.2 0.8", basis="sto-3g", spin=0, verbose=0)
    S = mol.intor("int1e_ovlp")
    h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri = mol.intor("int2e")
    e_nuc = float(mol.energy_nuc())
    nao = S.shape[0]
    ev, ec = np.linalg.eigh(S)
    X = ec @ np.diag(ev ** -0.5) @ ec.T

    rng = np.random.default_rng(1234)
    ni, na = 1, 4
    nelec_act = (2, 2)
    Q1, _ = np.linalg.qr(rng.standard_normal((nao, nao)))
    Q2, _ = np.linalg.qr(rng.standard_normal((nao, nao)))
    C1 = X @ Q1[:, : ni + na]
    C2 = X @ Q2[:, : ni + na]
    Ci1, Ca1 = C1[:, :ni], C1[:, ni:]
    Ci2, Ca2 = C2[:, :ni], C2[:, ni:]

    na_str = fci.cistring.make_strings(range(na), nelec_act[0])
    nb_str = fci.cistring.make_strings(range(na), nelec_act[1])
    c1 = rng.standard_normal((len(na_str), len(nb_str)))
    c1 /= np.linalg.norm(c1)
    c2 = rng.standard_normal((len(na_str), len(nb_str)))
    c2 /= np.linalg.norm(c2)

    res = compute_cas_biorthogonal_noci(S, h, eri, e_nuc, Ci1, Ca1, c1, Ci2, Ca2, c2, nelec_act)

    # Brute-force determinant-by-determinant Lowdin oracle
    s12_ref = 0.0
    h12_ref = 0.0
    for ia1, sa1 in enumerate(na_str):
        a1 = np.hstack([Ci1, Ca1[:, [o for o in range(na) if (int(sa1) >> o) & 1]]])
        for ib1, sb1 in enumerate(nb_str):
            b1 = np.hstack([Ci1, Ca1[:, [o for o in range(na) if (int(sb1) >> o) & 1]]])
            w1 = float(c1[ia1, ib1])
            for ia2, sa2 in enumerate(na_str):
                a2 = np.hstack([Ci2, Ca2[:, [o for o in range(na) if (int(sa2) >> o) & 1]]])
                for ib2, sb2 in enumerate(nb_str):
                    b2 = np.hstack([Ci2, Ca2[:, [o for o in range(na) if (int(sb2) >> o) & 1]]])
                    Sa = a1.T @ S @ a2
                    Sb = b1.T @ S @ b2
                    ov = float(np.linalg.det(Sa) * np.linalg.det(Sb))
                    Pa = a2 @ np.linalg.inv(Sa) @ a1.T
                    Pb = b2 @ np.linalg.inv(Sb) @ b1.T
                    e1 = float(np.sum(h * (Pa + Pb).T))
                    Ja = np.einsum("mnls,sl->mn", eri, Pa)
                    Jb = np.einsum("mnls,sl->mn", eri, Pb)
                    Ka = np.einsum("msln,sl->mn", eri, Pa)
                    Kb = np.einsum("msln,sl->mn", eri, Pb)
                    e2 = 0.5 * float(np.sum((Ja + Jb - Ka) * Pa.T) + np.sum((Ja + Jb - Kb) * Pb.T))
                    w12 = w1 * float(c2[ia2, ib2])
                    s12_ref += w12 * ov
                    h12_ref += w12 * ov * (e_nuc + e1 + e2)

    assert res["s12"] == pytest.approx(s12_ref, abs=1.0e-12)
    assert res["h12_cas_ha"] == pytest.approx(h12_ref, abs=1.0e-12)

    # Diagonal self-check: S_11 == 1.0
    diag1 = compute_cas_biorthogonal_noci(S, h, eri, e_nuc, Ci1, Ca1, c1, Ci1, Ca1, c1, nelec_act)
    assert diag1["s12"] == pytest.approx(1.0, abs=1.0e-12)


def test_mecp_and_neb_result_optional_diabatic_series_emission():
    """MECPResult and NEBResult emit validated diabatic_series when attached, omit when None."""
    from phatpsy.diabatic_series import build_two_state_diabatic_point
    from phatpsy.mecp import MECPResult
    from phatpsy.neb import NEBResult
    from phatpsy.schema import AtomConfig, CalculationDeck

    geom = PointGeometry(elements=("H", "H"), coords_bohr=((0.0, 0.0, 0.0), (0.0, 0.0, 1.4)))
    pts = (
        build_two_state_diabatic_point(
            point_index=0,
            coordinate=0.0,
            geometry=geom,
            sheet_id_1="fwd",
            sheet_id_2="rev",
            structure_id_1="fwd_cov",
            structure_id_2="rev_spin",
            e1_ha=-1.10,
            e2_ha=-1.12,
            v12_ha=0.005,
            character_tag_1="covalent",
            character_tag_2="spin-sheet",
        ),
        build_two_state_diabatic_point(
            point_index=1,
            coordinate=1.0,
            geometry=geom,
            sheet_id_1="fwd",
            sheet_id_2="rev",
            structure_id_1="fwd_cov",
            structure_id_2="rev_spin",
            e1_ha=-1.13,
            e2_ha=-1.10,
            v12_ha=0.005,
            character_tag_1="covalent",
            character_tag_2="spin-sheet",
        ),
    )
    series = DiabaticSeries(points=pts)

    # 2-state adiabatic bracketing check
    for pt in series.points:
        e_min = min(pt.structure_energies.values())
        e_max = max(pt.structure_energies.values())
        assert pt.adiabatic_eigenvalues[0] <= e_min + 1.0e-12
        assert pt.adiabatic_eigenvalues[1] >= e_max - 1.0e-12
        assert sum(pt.structure_weights.values()) == pytest.approx(1.0, abs=1.0e-9)

    # MECPResult without vs with diabatic_series
    mecp_plain = MECPResult(
        converged=True,
        stop_reason="converged",
        n_iterations=2,
        x_mecp=np.zeros(2),
        e1_ha=-1.11,
        e2_ha=-1.11,
        energy_diff_ha=0.0,
        g1=np.zeros(2),
        g2=np.zeros(2),
        g_tangent=np.zeros(2),
        tangent_grad_inf=0.0,
        tangent_grad_l2=0.0,
        seam_normal=np.array([1.0, 0.0]),
    )
    assert "diabatic_series" not in mecp_plain.to_summary_dict()

    mecp_with = MECPResult(
        converged=True,
        stop_reason="converged",
        n_iterations=2,
        x_mecp=np.zeros(2),
        e1_ha=-1.11,
        e2_ha=-1.11,
        energy_diff_ha=0.0,
        g1=np.zeros(2),
        g2=np.zeros(2),
        g_tangent=np.zeros(2),
        tangent_grad_inf=0.0,
        tangent_grad_l2=0.0,
        seam_normal=np.array([1.0, 0.0]),
        diabatic_series=series,
    )
    mecp_dict = mecp_with.to_summary_dict()
    assert "diabatic_series" in mecp_dict
    assert extract_diabatic_series(mecp_dict) is not None

    # NEBResult without vs with diabatic_series
    deck = CalculationDeck(
        title="H2",
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0], spin="up"),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4], spin="down"),
        ],
    )
    neb_plain = NEBResult(
        converged=True,
        num_iterations=1,
        images=[deck, deck],
        energies=[-1.10, -1.11],
        path_distances=[0.0, 1.0],
        barrier_forward=0.0,
        barrier_reverse=0.01,
        reaction_energy=-0.01,
        transition_state_index=0,
        transition_state_deck=deck,
        transition_state_energy=-1.10,
        climbing_image_enabled=False,
    )
    assert "diabatic_series" not in neb_plain.to_dict()

    neb_with = NEBResult(
        converged=True,
        num_iterations=1,
        images=[deck, deck],
        energies=[-1.10, -1.11],
        path_distances=[0.0, 1.0],
        barrier_forward=0.0,
        barrier_reverse=0.01,
        reaction_energy=-0.01,
        transition_state_index=0,
        transition_state_deck=deck,
        transition_state_energy=-1.10,
        climbing_image_enabled=False,
        diabatic_series=series,
    )
    neb_dict = neb_with.to_dict()
    assert "diabatic_series" in neb_dict
    assert extract_diabatic_series(neb_dict) is not None


# ---------------------------------------------------------------------------
# 6. Slice 2: Real NO/Ni(100) TS_diss MECP seam-path dataset validation
# ---------------------------------------------------------------------------

REAL_TS_DISS_SERIES_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "diagnostics"
    / "ts_diss_diabatic_series.json"
)


def test_real_ts_diss_diabatic_series_schema_weights_bracketing_and_provenance(tmp_path: Path):
    """Committed real TS_diss diabatic_series validates strictly with tolerance-based checks."""
    assert REAL_TS_DISS_SERIES_PATH.is_file()
    raw = json.loads(REAL_TS_DISS_SERIES_PATH.read_text(encoding="utf-8"))
    assert raw["synthetic"] is False
    assert "provenance" in raw
    assert raw["provenance"]["source_dataset"] == "data/diagnostics/mecp_ts_diss.json"

    # Framing & solver_config provenance match generator defaults (no drift, no overclaiming)
    from tools.generate_ts_diss_diabatic_series import (
        DEFAULT_DESCRIPTION,
        DEFAULT_TITLE,
        _build_solver_config,
    )

    assert raw["title"] == DEFAULT_TITLE
    assert raw["description"] == DEFAULT_DESCRIPTION
    assert "no crossing" in raw["title"].lower()
    assert "seam-crossing" not in raw["title"].lower()
    assert "do not cross" in raw["description"].lower()

    expected_cfg = _build_solver_config(use_pr97_cfg=False)
    for key in (
        "max_orb_rotation_rad",
        "max_ref_rise_ha",
        "optimizer",
        "ci_tol",
        "z_tol",
        "adaptive_ci_tol",
    ):
        assert key in raw["provenance"]["solver_config"]
        assert key in raw["diabatic_series"]["metadata"]["solver_config"]
        got_p = raw["provenance"]["solver_config"][key]
        got_m = raw["diabatic_series"]["metadata"]["solver_config"][key]
        exp_v = expected_cfg[key]
        if isinstance(exp_v, float):
            assert got_p == pytest.approx(exp_v, rel=0.0, abs=1.0e-15)
            assert got_m == pytest.approx(exp_v, rel=0.0, abs=1.0e-15)
        else:
            assert got_p == exp_v
            assert got_m == exp_v

    series = extract_diabatic_series(raw)
    assert series is not None
    assert series.schema_version == DIABATIC_SERIES_SCHEMA_VERSION
    assert series.metadata.get("synthetic") is False
    assert len(series.points) == 7

    # Coordinates strictly monotonically increasing (6D arc length)
    coords = [pt.coordinate for pt in series.points]
    assert all(coords[i + 1] > coords[i] for i in range(len(coords) - 1))

    point_status = series.metadata["point_status"]
    assert len(point_status) == len(series.points)

    for pt, st in zip(series.points, point_status):
        assert len(pt.geometry.elements) == 15
        # Weights sum to 1 within 1e-9
        w_sum = sum(pt.structure_weights.values())
        assert w_sum == pytest.approx(1.0, abs=1.0e-9)
        for w in pt.structure_weights.values():
            assert w >= -1.0e-9

        # 2-state adiabatic eigenvalues strictly bracket diabatic diagonals
        assert len(pt.structure_energies) == 2
        assert len(pt.adiabatic_eigenvalues) == 2
        e_min = min(pt.structure_energies.values())
        e_max = max(pt.structure_energies.values())
        assert pt.adiabatic_eigenvalues[0] <= e_min + 1.0e-12
        assert pt.adiabatic_eigenvalues[1] >= e_max - 1.0e-12

        # Cross-backend float tolerance check against independent 2x2 eigh
        e1 = pt.structure_energies["forward_covalent"]
        e2 = pt.structure_energies["reverse_spin_sheet"]
        v12 = float(st["noci"]["v12_lowdin_ha"])
        evals_ref, evecs_ref = np.linalg.eigh(np.array([[e1, v12], [v12, e2]], dtype=np.float64))
        assert pt.adiabatic_eigenvalues[0] == pytest.approx(float(evals_ref[0]), abs=1.0e-11)
        assert pt.adiabatic_eigenvalues[1] == pytest.approx(float(evals_ref[1]), abs=1.0e-11)
        assert pt.structure_weights["forward_covalent"] == pytest.approx(
            float(evecs_ref[0, 0] ** 2), abs=1.0e-11
        )
        assert pt.structure_weights["reverse_spin_sheet"] == pytest.approx(
            float(evecs_ref[1, 0] ** 2), abs=1.0e-11
        )

        # Character tags present per sheet and structure
        assert pt.character_tags["forward_sheet"] == "covalent"
        assert pt.character_tags["forward_covalent"] == "covalent"
        assert pt.character_tags["reverse_sheet"] == "spin-sheet"
        assert pt.character_tags["reverse_spin_sheet"] == "spin-sheet"

        # Unconverged/obstructed points explicitly labeled
        if st["obstructed"]:
            assert pt.label is not None and "unconverged" in pt.label

    # Scrubber rendering & UI obstruction badge
    data = generate_diabatic_crossing_data(REAL_TS_DISS_SERIES_PATH)
    assert data["mode"] == "diabatic_crossing"
    assert data["synthetic"] is False
    assert data["n_obstructed_points"] == series.metadata["n_obstructed_points"]
    assert data["crossing_marker"] is not None
    assert data["crossing_marker"]["point_index"] == 5  # MECP iter 24 minimum gap

    out_html = tmp_path / "real_ts_diss_viewer.html"
    html_str = visualize_diabatic_crossing(
        REAL_TS_DISS_SERIES_PATH, output_path=out_html, open_browser=False
    )
    assert out_html.is_file()
    assert 'data-crossing-marker="true"' in html_str
    assert "Unconverged/Obstructed" in html_str
