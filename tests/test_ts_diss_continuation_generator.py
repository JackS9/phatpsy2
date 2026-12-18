"""Unit tests for root-homed continuation mode in tools/generate_ts_diss_diabatic_series.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from phatpsy.mc_pdft import default_oo_mc_pdft_trust_config
import tools.generate_ts_diss_diabatic_series as gen


def _fake_oo(
    *,
    e_pdft: float,
    e_vb: float,
    civec: np.ndarray,
    converged: bool = True,
    stop_reason: str = "converged",
    n_iter: int = 5,
    grad_inf: float = 1.0e-4,
    min_ci_ov: float = 0.98,
) -> SimpleNamespace:
    return SimpleNamespace(
        x_opt=np.array([0.1, 0.2], dtype=np.float64),
        Ci_opt=np.eye(2, dtype=np.float64),
        Ca_opt=np.eye(2, dtype=np.float64),
        civec_opt=civec.copy(),
        e_pdft_0_ha=e_pdft + 0.01,
        e_pdft_final_ha=e_pdft,
        e_vb_0_ha=e_vb + 0.01,
        e_vb_final_ha=e_vb,
        converged=converged,
        stop_reason=stop_reason,
        stop_category="converged" if converged else "guard",
        n_iter=n_iter,
        n_evals=n_iter + 1,
        grad_final_norm_inf=grad_inf,
        grad_final_norm_l2=grad_inf * 1.5,
        drift_metrics={"min_ci_overlap_seen": min_ci_ov},
        history=[],
    )


class _FakeMaskedVB:
    def __init__(self) -> None:
        self.optimize_calls = []
        self.energy_calls = 0

    def pack(self, orbs):
        return np.array([float(o[0]) for o in orbs], dtype=np.float64)

    def optimize(self, x0, *, maxiter, gtol):
        self.optimize_calls.append({"maxiter": maxiter, "gtol": gtol})
        return SimpleNamespace(x=x0 + 0.01, fun=-100.0)

    def energy(self, x):
        self.energy_calls += 1
        return -100.0

    def orbitals(self, x):
        return [np.array([float(x[0]), 1.0], dtype=np.float64)]


# ---------------------------------------------------------------------------
# 1. Wiring of track_ci_root=True into optimizer call and solver_config
# ---------------------------------------------------------------------------


def test_continuation_wires_track_ci_root_and_pr97_config():
    vb = _FakeMaskedVB()
    c_prev = np.array([0.8, 0.6], dtype=np.float64)
    c_next = np.array([0.75, 0.66], dtype=np.float64)
    c_next /= np.linalg.norm(c_next)
    fake_res = _fake_oo(e_pdft=-19642.80, e_vb=-19642.50, civec=c_next)

    captured = {}

    def _mock_opt(model, x_start, **kwargs):
        captured["model"] = model
        captured["x_start"] = x_start
        captured["kwargs"] = kwargs
        return fake_res

    with mock.patch.object(gen, "optimize_mc_pdft_orbitals", side_effect=_mock_opt):
        oo, orbs, _e_vb = gen._run_continuation_sheet_step(
            vb,  # type: ignore[arg-type]
            slab_ctx={"dummy": True},
            seed_orbs=[np.array([1.0, 0.0])],
            vb_maxiter=0,
            oo_maxiter=gen.PR97_OO_MAXITER_STEP,
            gtol=gen.PR97_OO_GTOL,
            ci_tol=gen.PR97_CI_TOL,
            z_tol=gen.PR97_Z_TOL,
            adaptive_ci_tol=gen.PR97_ADAPTIVE_CI_TOL,
            fci_n_threads=4,
            track_ci_root=True,
            n_track_roots=gen.PR97_N_TRACK_ROOTS,
            initial_track_state_ref=c_prev,
        )

    assert oo is fake_res
    assert len(orbs) == 1
    assert vb.optimize_calls == []
    assert vb.energy_calls == 1

    kw = captured["kwargs"]
    assert kw["track_ci_root"] is True
    assert kw["n_track_roots"] == 8
    assert kw["ci_tol"] == pytest.approx(1.0e-9, abs=0.0)
    assert kw["z_tol"] == pytest.approx(1.0e-9, abs=0.0)
    assert kw["adaptive_ci_tol"] is True
    assert kw["initial_track_state_ref"] is not None
    np.testing.assert_allclose(kw["initial_track_state_ref"], c_prev, rtol=0.0, atol=1.0e-15)

    cfg = kw["trust_config"]
    assert cfg.max_orb_rotation_rad == pytest.approx(2.0, abs=1.0e-15)
    assert cfg.max_ref_rise_ha == pytest.approx(1.0, abs=1.0e-15)
    assert cfg.min_ci_overlap == pytest.approx(0.70, abs=1.0e-15)
    assert cfg.use_full_bfgs is True
    assert cfg.use_lbfgs is False
    assert cfg.max_iter == 100
    assert cfg.gtol == pytest.approx(5.0e-4, abs=1.0e-15)

    sc = gen._build_solver_config(
        use_pr97_cfg=True,
        oo_maxiter=gen.PR97_OO_MAXITER_STEP,
        gtol=gen.PR97_OO_GTOL,
        ci_tol=gen.PR97_CI_TOL,
        z_tol=gen.PR97_Z_TOL,
        adaptive_ci_tol=gen.PR97_ADAPTIVE_CI_TOL,
        track_ci_root=True,
        n_track_roots=8,
        oo_maxiter_init=180,
        oo_maxiter_step=100,
        vb_maxiter_init=120,
        vb_maxiter_step=0,
        continuation=True,
    )
    assert sc["track_ci_root"] is True
    assert sc["n_track_roots"] == 8
    assert sc["optimizer"] == "BFGS"
    assert sc["continuation"] is True
    assert sc["oo_maxiter_init"] == 180
    assert sc["oo_maxiter_step"] == 100
    assert sc["vb_maxiter_init"] == 120
    assert sc["vb_maxiter_step"] == 0
    assert sc["ci_tol"] == pytest.approx(1.0e-9, abs=1.0e-15)
    assert sc["z_tol"] == pytest.approx(1.0e-9, abs=1.0e-15)


# ---------------------------------------------------------------------------
# 2. Title & description classification rule (sign change AND weight swap)
# ---------------------------------------------------------------------------


def _make_synth_points(specs):
    """Build synthetic (point_status, point_dicts) from [(iter, delta_e_ha, w_fwd, w_rev, obs)]."""
    status = []
    pts = []
    for src_iter, de, wf, wr, obs in specs:
        status.append(
            {
                "source_iter": src_iter,
                "delta_e_ha": de,
                "obstructed": obs,
            }
        )
        pts.append(
            {
                "structure_weights": {
                    gen.STRUCT_ID_FWD: wf,
                    gen.STRUCT_ID_REV: wr,
                }
            }
        )
    return status, pts


def test_title_generation_sign_change_and_weight_swap_rules():
    dirs = {gen.SHEET_ID_FWD: "19->25", gen.SHEET_ID_REV: "25->19"}
    min_gap = {"point_index": 1, "gap_ha": 0.0012}

    # Case A: genuine crossing (sign change + corresponding weight swap), clean
    st, pts = _make_synth_points(
        [
            (19, +0.010, 0.05, 0.95, False),
            (20, -0.005, 0.92, 0.08, False),
        ]
    )
    title, desc, cls = gen.build_continuation_title_and_description(
        st, pts, min_gap=min_gap, walk_directions=dirs
    )
    assert cls["crossed"] is True
    assert "crossing under pr #97 trust config" in title.lower()
    assert "no crossing" not in title.lower()
    assert "0 of 2" in desc
    assert "1.200 mha" in desc.lower()

    # Case B: sign change, but weights do NOT swap correspondingly
    st, pts = _make_synth_points(
        [
            (19, +0.010, 0.05, 0.95, False),
            (20, -0.005, 0.10, 0.90, True),
        ]
    )
    title, desc, cls = gen.build_continuation_title_and_description(
        st, pts, min_gap=min_gap, walk_directions=dirs
    )
    assert cls["delta_e_changes_sign"] is True
    assert cls["weights_swap_correspondingly"] is False
    assert cls["crossed"] is False
    assert "no crossing" in title.lower()
    assert "obstructed" in title.lower()
    assert "1 of 2" in desc

    # Case C: no sign change (all positive), even if weights artificially swap
    st, pts = _make_synth_points(
        [
            (19, +0.020, 0.90, 0.10, True),
            (20, +0.010, 0.10, 0.90, True),
        ]
    )
    title, desc, cls = gen.build_continuation_title_and_description(
        st, pts, min_gap=min_gap, walk_directions=dirs
    )
    assert cls["delta_e_changes_sign"] is False
    assert cls["weights_swap"] is True
    assert cls["crossed"] is False
    assert "no crossing" in title.lower()
    assert "2 of 2" in desc


# ---------------------------------------------------------------------------
# 3. Output path & strict-config checkpoint overwrite guards
# ---------------------------------------------------------------------------


def test_output_path_guards(tmp_path: Path):
    with pytest.raises(ValueError, match="strict-config dataset"):
        gen._validate_output_path(gen.DEFAULT_OUTPUT, allow_strict_overwrite=False)

    with pytest.raises(ValueError, match="read-only source MECP"):
        gen._validate_output_path(gen.SOURCE_MECP_JSON, allow_strict_overwrite=True)

    with pytest.raises(ValueError, match="read-only source MECP"):
        gen._validate_output_path(gen.SOURCE_MECP_JSON, allow_strict_overwrite=False)

    # Distinct path is allowed
    gen._validate_output_path(gen.DEFAULT_CONTINUATION_OUTPUT, allow_strict_overwrite=False)
    gen._validate_output_path(tmp_path / "custom.json", allow_strict_overwrite=False)
    # Strict mode allows DEFAULT_OUTPUT
    gen._validate_output_path(gen.DEFAULT_OUTPUT, allow_strict_overwrite=True)


# ---------------------------------------------------------------------------
# 4. Seed provenance, neighbor chaining, and checkpoint round-trip
# ---------------------------------------------------------------------------


def test_walk_worker_seed_provenance_and_checkpoint_resume(tmp_path: Path):
    geoms = [
        {
            "point_index": 0,
            "source_iter": 19,
            "r_no_bohr": 3.26,
            "arc_length_bohr": 0.0,
            "adsorbate_xyz_bohr": {"N1": [0.0, 0.0, 0.0], "O1": [0.0, 0.0, 3.26]},
            "source_e1_ha": -19642.80,
            "source_e2_ha": -19642.82,
            "source_delta_e_ha": 0.02,
        },
        {
            "point_index": 1,
            "source_iter": 20,
            "r_no_bohr": 3.25,
            "arc_length_bohr": 0.05,
            "adsorbate_xyz_bohr": {"N1": [0.0, 0.0, 0.0], "O1": [0.0, 0.0, 3.25]},
            "source_e1_ha": -19642.798,
            "source_e2_ha": -19642.812,
            "source_delta_e_ha": 0.014,
        },
    ]

    seen_calls = []

    def _mock_step(vb_1hop, slab_ctx, seed_orbs, **kwargs):
        idx = len(seen_calls)
        seen_calls.append({"seed_orbs": seed_orbs, "kwargs": kwargs})
        cv = np.array([1.0 - 0.1 * idx, 0.1 * idx], dtype=np.float64)
        cv /= np.linalg.norm(cv)
        oo = _fake_oo(e_pdft=-19642.80 + 0.002 * idx, e_vb=-19642.50, civec=cv)
        return oo, [np.array([2.0 + idx, 0.5], dtype=np.float64)], -19642.50

    fake_ctx = {"vb_1hop": _FakeMaskedVB(), "slab_ctx": {"dummy": True}}
    ckpt_dir = tmp_path / "ckpts"

    task = {
        "sheet": "forward",
        "ordered_geoms": geoms,
        "endpoint_seed_name": "NO_eta2_precursor",
        "endpoint_seed": [np.array([0.5, 0.5], dtype=np.float64)],
        "fci_n_threads": 2,
        "vb_maxiter_init": 120,
        "vb_maxiter_step": 0,
        "oo_maxiter_init": 180,
        "oo_maxiter_step": 100,
        "gtol": 5.0e-4,
        "ci_tol": 1.0e-9,
        "z_tol": 1.0e-9,
        "adaptive_ci_tol": True,
        "track_ci_root": True,
        "n_track_roots": 8,
        "ckpt_dir": str(ckpt_dir),
        "pilot_only": False,
    }

    with (
        mock.patch.object(gen, "build_slab_context_for_adsorbate", return_value=fake_ctx),
        mock.patch.object(gen, "_run_continuation_sheet_step", side_effect=_mock_step),
    ):
        recs = gen._run_sheet_walk_worker(task)

    assert len(seen_calls) == 2
    assert seen_calls[0]["kwargs"]["vb_maxiter"] == 120
    assert seen_calls[0]["kwargs"]["oo_maxiter"] == 180
    assert seen_calls[0]["kwargs"]["initial_track_state_ref"] is None
    assert seen_calls[1]["kwargs"]["vb_maxiter"] == 0
    assert seen_calls[1]["kwargs"]["oo_maxiter"] == 100
    assert seen_calls[1]["kwargs"]["initial_track_state_ref"] is not None
    assert seen_calls[1]["kwargs"]["track_ci_root"] is True

    assert recs[19]["seed_source"] == "endpoint:NO_eta2_precursor"
    assert recs[20]["seed_source"] == "neighbor:forward_iter_19"
    assert (ckpt_dir / "forward_iter_19.npz").is_file()
    assert (ckpt_dir / "forward_iter_20.npz").is_file()

    # Re-running resumes both checkpoints with zero new optimization calls
    seen_calls.clear()
    with (
        mock.patch.object(gen, "build_slab_context_for_adsorbate", return_value=fake_ctx),
        mock.patch.object(gen, "_run_continuation_sheet_step", side_effect=_mock_step),
    ):
        recs_resumed = gen._run_sheet_walk_worker(task)
    assert seen_calls == []
    assert recs_resumed[19]["e_pdft_final_ha"] == pytest.approx(recs[19]["e_pdft_final_ha"], abs=1.0e-12)
    assert recs_resumed[20]["seed_source"] == "neighbor:forward_iter_19"


# ---------------------------------------------------------------------------
# 5. Production defaults untouched
# ---------------------------------------------------------------------------


def test_production_defaults_unchanged():
    cfg = default_oo_mc_pdft_trust_config()
    assert cfg.max_orb_rotation_rad == pytest.approx(0.50, abs=1.0e-15)
    assert cfg.max_ref_rise_ha == pytest.approx(0.25, abs=1.0e-15)
    assert cfg.min_ci_overlap == pytest.approx(0.70, abs=1.0e-15)
    assert cfg.use_lbfgs is True
    assert cfg.use_full_bfgs is False

    sc_default = gen._build_solver_config(use_pr97_cfg=False)
    assert sc_default["track_ci_root"] is False
    assert sc_default["optimizer"] == "L-BFGS"


# ---------------------------------------------------------------------------
# 6. Committed continuation dataset integrity, framing, and provenance
# ---------------------------------------------------------------------------


def test_committed_continuation_dataset_schema_framing_and_provenance(tmp_path: Path):
    """Committed PR #97 continuation dataset validates strictly with cross-backend tolerances."""
    from phatpsy.diabatic_series import DIABATIC_SERIES_SCHEMA_VERSION, extract_diabatic_series
    from phatpsy.visualizer import generate_diabatic_crossing_data, visualize_diabatic_crossing

    ds_path = gen.DEFAULT_CONTINUATION_OUTPUT
    assert ds_path.is_file()
    raw = json.loads(ds_path.read_text(encoding="utf-8"))
    assert raw["synthetic"] is False

    prov = raw["provenance"]
    assert prov["source_dataset"] == "data/diagnostics/mecp_ts_diss.json"
    assert prov["mode"] == "root_homed_continuation"
    assert prov["continuation"] is True
    assert prov["pr97_trust_config"] is True
    assert prov["base_master_sha"] == "aff37db74da6c25592879e2106bd2ca8308f6185"
    assert prov["walk_directions"] == {"forward_sheet": "19->25", "reverse_sheet": "25->19"}
    assert "reproducibility gap" in prov["pr97_reproducibility_flag"].lower()
    assert len(prov["pr97_comparison"]) == 7

    sc = prov["solver_config"]
    assert sc["track_ci_root"] is True
    assert sc["n_track_roots"] == 8
    assert sc["optimizer"] == "BFGS"
    assert sc["max_orb_rotation_rad"] == pytest.approx(2.0, abs=1.0e-15)
    assert sc["max_ref_rise_ha"] == pytest.approx(1.0, abs=1.0e-15)
    assert sc["min_ci_overlap"] == pytest.approx(0.70, abs=1.0e-15)
    assert sc["ci_tol"] == pytest.approx(1.0e-9, abs=1.0e-15)
    assert sc["z_tol"] == pytest.approx(1.0e-9, abs=1.0e-15)
    assert sc["gtol"] == pytest.approx(5.0e-4, abs=1.0e-15)
    assert sc["oo_maxiter_init"] == 180
    assert sc["oo_maxiter_step"] == 100
    assert sc["vb_maxiter_init"] == 120
    assert sc["vb_maxiter_step"] == 0

    series = extract_diabatic_series(raw)
    assert series is not None
    assert series.schema_version == DIABATIC_SERIES_SCHEMA_VERSION
    assert series.metadata.get("synthetic") is False
    assert len(series.points) == 7

    coords = [pt.coordinate for pt in series.points]
    assert all(coords[i + 1] > coords[i] for i in range(len(coords) - 1))

    point_status = series.metadata["point_status"]
    assert len(point_status) == 7

    # Framing matches deterministic classifier on actual stored points
    point_dicts = [pt.to_dict() for pt in series.points]
    exp_title, exp_desc, exp_cls = gen.build_continuation_title_and_description(
        point_status,
        point_dicts,
        min_gap=series.minimum_adiabatic_gap(),
        walk_directions=prov["walk_directions"],
    )
    assert raw["title"] == exp_title
    assert raw["description"] == exp_desc
    assert prov["crossing_classification"]["crossed"] is exp_cls["crossed"]
    assert exp_cls["crossed"] is False
    assert "no crossing" in raw["title"].lower()

    # Seed provenance: endpoints at home sides, neighbor chaining inward
    assert point_status[0]["oo1_seed_source"] == "endpoint:NO_eta2_precursor"
    assert point_status[-1]["oo2_seed_source"] == "endpoint:N_hollow_O_bridge"
    for i in range(1, 7):
        prev_iter = point_status[i - 1]["source_iter"]
        assert point_status[i]["oo1_seed_source"] == f"neighbor:forward_iter_{prev_iter}"
    for i in range(0, 6):
        next_iter = point_status[i + 1]["source_iter"]
        assert point_status[i]["oo2_seed_source"] == f"neighbor:reverse_iter_{next_iter}"

    # Per-point tolerance checks against independent 2x2 eigh (allow 1e-11 for BLAS ULP drift)
    for pt, st in zip(series.points, point_status):
        assert len(pt.geometry.elements) == 15
        assert sum(pt.structure_weights.values()) == pytest.approx(1.0, abs=1.0e-9)
        assert all(w >= -1.0e-9 for w in pt.structure_weights.values())

        e1 = pt.structure_energies[gen.STRUCT_ID_FWD]
        e2 = pt.structure_energies[gen.STRUCT_ID_REV]
        v12 = float(st["noci"]["v12_lowdin_ha"])
        evals_ref, evecs_ref = np.linalg.eigh(np.array([[e1, v12], [v12, e2]], dtype=np.float64))
        assert pt.adiabatic_eigenvalues[0] == pytest.approx(float(evals_ref[0]), abs=1.0e-11)
        assert pt.adiabatic_eigenvalues[1] == pytest.approx(float(evals_ref[1]), abs=1.0e-11)
        assert pt.structure_weights[gen.STRUCT_ID_FWD] == pytest.approx(
            float(evecs_ref[0, 0] ** 2), abs=1.0e-11
        )
        assert pt.structure_weights[gen.STRUCT_ID_REV] == pytest.approx(
            float(evecs_ref[1, 0] ** 2), abs=1.0e-11
        )
        if st["obstructed"]:
            assert pt.label is not None and "unconverged" in pt.label

    # Scrubber rendering & obstruction badge
    data = generate_diabatic_crossing_data(ds_path)
    assert data["mode"] == "diabatic_crossing"
    assert data["synthetic"] is False
    assert data["n_obstructed_points"] == 7
    out_html = tmp_path / "ts_diss_cont_viewer.html"
    html_str = visualize_diabatic_crossing(ds_path, output_path=out_html, open_browser=False)
    assert out_html.is_file()
    assert "Unconverged/Obstructed" in html_str
