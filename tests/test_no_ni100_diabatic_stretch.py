"""Validation tests for the NO/Ni(100) 1D N-O diabatic stretch diagnostic dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from phatpsy.diabatic_series import validate_diabatic_series
from tools.generate_no_ni100_diabatic_stretch import (
    DEFAULT_R_GRID_BOHR,
    _choose_outcome_filename,
    build_stretch_geometries,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    REPO_ROOT
    / "data"
    / "diagnostics"
    / "no_ni100_diabatic_stretch_obstructed_edge_sign_change.json"
)


def test_stretch_geometries_vary_only_r_no() -> None:
    geoms = build_stretch_geometries(DEFAULT_R_GRID_BOHR)
    assert len(geoms) == len(DEFAULT_R_GRID_BOHR)
    mids = []
    dirs = []
    for g, r_expected in zip(geoms, DEFAULT_R_GRID_BOHR):
        n1 = np.asarray(g["adsorbate_xyz_bohr"]["N1"], dtype=float)
        o1 = np.asarray(g["adsorbate_xyz_bohr"]["O1"], dtype=float)
        vec = o1 - n1
        r = float(np.linalg.norm(vec))
        assert abs(r - r_expected) < 1.0e-6
        mids.append(0.5 * (n1 + o1))
        dirs.append(vec / r)
    for m in mids[1:]:
        assert np.allclose(m, mids[0], atol=1.0e-12)
    for u in dirs[1:]:
        assert np.allclose(u, dirs[0], atol=1.0e-12)


def test_dataset_schema_provenance_and_honest_outcome() -> None:
    assert DATASET_PATH.exists(), f"Missing dataset: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert data["synthetic"] is False
    assert data["diagnostic_only"] is True
    assert "Obstructed" in data["title"]
    assert "Sign Change" in data["title"]
    assert "Crossing" not in data["title"]
    assert "Not a barrier claim" in data["description"]
    assert "diabatic_crossing_bohr" not in data
    assert data["edge_sign_change_bohr"] is not None

    series = validate_diabatic_series(data["diabatic_series"])
    assert len(series.points) == 7

    meta = data["diabatic_series"]["metadata"]
    cls = meta["crossing_classification"]
    edge_check = meta["character_check_r2p50_to_2p78"]
    assert (
        _choose_outcome_filename(cls, DATASET_PATH.parent, edge_character_check=edge_check)
        == DATASET_PATH
    )
    assert cls["crossed"] is True
    assert cls["n_obstructed"] == 7
    assert meta["n_obstructed_points"] == 7
    assert edge_check["both_sheets_molecular_like_bo_ge_0p5"] is True
    assert len(edge_check["points"]) == 2
    assert abs(edge_check["points"][0]["fwd_mayer_bo_no"] - 0.902) < 0.01
    assert abs(edge_check["points"][0]["rev_mayer_bo_no"] - 0.855) < 0.01

    # Full solver_config presence
    sc = data["provenance"]["solver_config"]
    assert sc == meta["solver_config"]
    for key in (
        "trust_config_name",
        "optimizer",
        "max_iter_init",
        "max_iter_step",
        "vb_maxiter_init",
        "vb_maxiter_step",
        "gtol",
        "etol",
        "ttol",
        "trust_radius",
        "max_orb_rotation_rad",
        "max_ref_rise_ha",
        "min_ci_overlap",
        "ci_tol",
        "z_tol",
        "adaptive_ci_tol",
        "track_ci_root",
        "n_track_roots",
        "functional",
        "grid_level",
        "mask_hops",
    ):
        assert key in sc, f"Missing solver_config key: {key}"
    assert sc["max_iter_init"] == 180
    assert sc["max_iter_step"] == 100
    assert sc["track_ci_root"] is True

    # Per-point 2x2 SI-PDFT exact eigenvalue & obstruction consistency
    point_status = meta["point_status"]
    assert len(point_status) == 7
    converged_sheet_evals = []
    for pt, ps in zip(series.points, point_status):
        e1 = ps["e1_oo_pdft_ha"]
        e2 = ps["e2_oo_pdft_ha"]
        v12 = ps["noci"]["v12_lowdin_ha"]
        expected_gap = math.hypot(e1 - e2, 2.0 * v12)
        actual_gap = pt.adiabatic_eigenvalues[1] - pt.adiabatic_eigenvalues[0]
        assert abs(actual_gap - expected_gap) < 1.0e-11
        assert ps["obstructed"] == (not (ps["oo1_converged"] and ps["oo2_converged"]))
        assert ps["oo1_ref_ci_overlap"] is not None
        assert ps["oo2_ref_ci_overlap"] is not None
        if ps["oo1_converged"]:
            converged_sheet_evals.append(("fwd", ps["point_index"]))
        if ps["oo2_converged"]:
            converged_sheet_evals.append(("rev", ps["point_index"]))
    assert converged_sheet_evals == [("fwd", 1)]
