"""OO-MC-PDFT approved refinement defaults parity and regression tests (PR #80 -> live defaults)."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
import pytest

from phatpsy.correlation_remainder import BLOCK_B_ORDER, build_block_a_deck
from phatpsy.mc_pdft import (
    build_frozen_slab_pdft_context,
    default_oo_mc_pdft_trust_config,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb
from tools.validate_oo_mc_pdft_step_b import _solve_block_b_vb_and_deloc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULTS_JSON = REPO_ROOT / "data" / "diagnostics" / "oo_mc_pdft_defaults.json"


def _poll_job_result(client, job_id: str) -> dict:
    for _ in range(120):
        jr = client.get(f"/api/v1/jobs/{job_id}").json()
        if jr.get("status") in ("done", "completed"):
            return jr.get("result") or client.get(f"/api/v1/jobs/{job_id}/result").json()
        assert jr.get("status") != "failed", f"API job failed: {jr}"
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for REST job {job_id}")


def test_oo_mc_pdft_approved_defaults_api_yaml_cli_rest_parity(tmp_path: Path) -> None:
    """Verify approved Dec 10 defaults across Python API, YAML, CLI, REST API, and C1/defaults-off."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app
    from phatpsy.cli import main as cli_main

    # 1. Function signatures & ControlConfig defaults
    sig_opt = inspect.signature(optimize_mc_pdft_orbitals).parameters
    assert sig_opt["diag_hess_mode"].default == "pdft_fock"
    assert sig_opt["cache_ao_grid"].default is True
    assert sig_opt["skip_trial_grid_on_guard"].default is True
    assert sig_opt["trial_need_low_space"].default is True
    assert sig_opt["low_tol"].default is None

    sig_slab = inspect.signature(build_frozen_slab_pdft_context).parameters
    assert sig_slab["cache_ao_grid"].default is True
    assert sig_slab["ao_cache_max_mb"].default == 1024.0

    tr_def = default_oo_mc_pdft_trust_config()
    assert tr_def.use_lbfgs is True
    assert tr_def.lbfgs_memory == 8
    assert tr_def.use_diag_precond is True
    assert tr_def.diag_hess_floor == 0.10
    assert tr_def.max_iter == 60
    assert tr_def.trust_radius == 0.10
    assert tr_def.trust_radius_min == 1.0e-4
    assert tr_def.trust_radius_max == 0.25
    assert tr_def.max_ref_rise_ha == 0.25
    assert tr_def.max_orb_rotation_rad == 0.50
    assert tr_def.min_ci_overlap == 0.70

    ctrl_def = ControlConfig()
    assert ctrl_def.mc_pdft_optimize_orbitals is False
    assert ctrl_def.mc_pdft_opt_max_iter == 60
    assert ctrl_def.mc_pdft_trust_radius == 0.10
    assert ctrl_def.mc_pdft_max_ref_rise_ha == 0.25
    assert ctrl_def.mc_pdft_max_orb_rotation_rad == 0.50
    assert ctrl_def.mc_pdft_min_ci_overlap == 0.70
    assert ctrl_def.mc_pdft_cache_ao_grid is True
    assert ctrl_def.mc_pdft_skip_trial_grid_on_guard is True

    with pytest.raises(ValueError, match="mc_pdft_min_ci_overlap"):
        ControlConfig(mc_pdft_min_ci_overlap=1.2)

    # 2. Defaults-off H2O SZ identity vs Stage 2b (exact VB energy; MC-PDFT energy to numerical precision)
    def _make_h2o_sz_off_deck() -> CalculationDeck:
        d = build_block_a_deck("H2O", "SZ", 1.8088)
        d.control.method = "masked_vb"
        d.control.integral_backend = "sto_ng"
        d.control.core_embedding = "all_electron"
        d.control.mc_pdft_functional = "ftpbe"
        d.control.mc_pdft_grid_level = 3
        return d

    h2o_off = _make_h2o_sz_off_deck()
    yaml_h2o = h2o_off.to_yaml()
    assert "mc_pdft_optimize_orbitals" not in yaml_h2o
    assert "mc_pdft_cache_ao_grid" not in yaml_h2o
    assert "mc_pdft_min_ci_overlap" not in yaml_h2o

    s_2b = run_localized_vb(h2o_off, quiet=True)
    h2o_explicit_off = _make_h2o_sz_off_deck()
    h2o_explicit_off.control.mc_pdft_optimize_orbitals = False
    s_off = run_localized_vb(h2o_explicit_off, quiet=True)
    assert s_off["total_energy"] == s_2b["total_energy"]
    # Observed 1-ULP (1.42e-14 Ha at |E| ~ 76 Ha) nondeterminism (2026-12-16, PR #98;
    # reproduced pinned & unpinned): single-threaded BLAS ddot alignment peeling in upstream
    # VB L-BFGS shifts converged orbitals by ~1e-15, which is 2nd-order (0 ULP) in stationary
    # E_VB but 1st-order (1 ULP) in non-stationary post-VB E_MC-PDFT. Defaults-off identity
    # holds to numerical precision.
    assert abs(s_off["mc_pdft"]["energy_ha"] - s_2b["mc_pdft"]["energy_ha"]) <= 4 * np.spacing(
        abs(s_2b["mc_pdft"]["energy_ha"])
    )
    assert "orbital_optimization" not in s_off["mc_pdft"]

    # 3. YAML round-trip with additive fields
    h2_deck = CalculationDeck(
        title="H2 DZ approved defaults parity",
        basis="DZ",
        geometry=[
            AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, -0.7005], spin="up"),
            AtomConfig(element="H", id="H2", xyz=[0.0, 0.0, 0.7005], spin="down"),
        ],
        control=ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            core_embedding="all_electron",
            mc_pdft_functional="ftpbe",
            mc_pdft_grid_level=3,
        ),
    )
    yaml_h2 = h2_deck.to_yaml()
    h2_oo = CalculationDeck.from_yaml(yaml_h2)
    h2_oo.control.mc_pdft_optimize_orbitals = True
    h2_oo.control.mc_pdft_min_ci_overlap = 0.75
    h2_oo.control.mc_pdft_cache_ao_grid = False
    h2_oo.control.mc_pdft_skip_trial_grid_on_guard = False
    rt = CalculationDeck.from_yaml(h2_oo.to_yaml())
    assert rt.control.mc_pdft_optimize_orbitals is True
    assert abs(rt.control.mc_pdft_min_ci_overlap - 0.75) < 1e-12
    assert rt.control.mc_pdft_cache_ao_grid is False
    assert rt.control.mc_pdft_skip_trial_grid_on_guard is False

    # 4. CLI parity: default OO run vs explicit opt-out flags
    in_yaml = tmp_path / "h2_oo_def.yaml"
    out_def = tmp_path / "h2_oo_def.json"
    out_ovr = tmp_path / "h2_oo_ovr.json"
    in_yaml.write_text(yaml_h2, encoding="utf-8")

    assert cli_main([
        "vb", str(in_yaml), "--mc-pdft", "ftpbe", "--mc-pdft-optimize-orbitals", "-o", str(out_def),
    ]) == 0
    sg_def = json.loads(out_def.read_text(encoding="utf-8"))["mc_pdft"]["orbital_optimization"]["safeguards"]
    assert sg_def["use_lbfgs"] is True
    assert sg_def["lbfgs_memory"] == 8
    assert sg_def["use_diag_precond"] is True
    assert sg_def["diag_hess_mode"] == "pdft_fock"
    assert sg_def["cache_ao_grid"] is True
    assert sg_def["skip_trial_grid_on_guard"] is True
    assert sg_def["min_ci_overlap"] == 0.70
    assert sg_def["max_ref_rise_ha"] == 0.25
    assert sg_def["max_orb_rotation_rad"] == 0.50
    assert sg_def["trust_radius"] == 0.10
    assert sg_def["trust_radius_min"] == 1.0e-4
    assert sg_def["trust_radius_max"] == 0.25
    assert sg_def["max_iter"] == 60

    assert cli_main([
        "vb", str(in_yaml),
        "--mc-pdft", "ftpbe",
        "--mc-pdft-optimize-orbitals",
        "--mc-pdft-min-ci-overlap", "0.75",
        "--no-mc-pdft-cache-ao-grid",
        "--no-mc-pdft-skip-trial-grid-on-guard",
        "-o", str(out_ovr),
    ]) == 0
    sg_ovr = json.loads(out_ovr.read_text(encoding="utf-8"))["mc_pdft"]["orbital_optimization"]["safeguards"]
    assert sg_ovr["cache_ao_grid"] is False
    assert sg_ovr["skip_trial_grid_on_guard"] is False
    assert sg_ovr["min_ci_overlap"] == 0.75

    # 5. REST API parity + C1 mutual exclusion
    app = create_app(data_dir=tmp_path / "api_data")
    with TestClient(app) as client:
        bad = client.post("/api/v1/vb", json={
            "deck": yaml_h2,
            "input_format": "yaml",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_optimize_orbitals": True,
            "pt2_method": "pair_domain_pt2",
        })
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "C1_COMBINATION_CONFLICT"

        ok_def = client.post("/api/v1/vb", json={
            "deck": yaml_h2,
            "input_format": "yaml",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_optimize_orbitals": True,
        })
        assert ok_def.status_code in (200, 202)
        res_def = _poll_job_result(client, ok_def.json()["job_id"])
        mc_def = res_def.get("mc_pdft") or res_def.get("result", {}).get("mc_pdft")
        sg_api_def = mc_def["orbital_optimization"]["safeguards"]
        assert sg_api_def["cache_ao_grid"] is True
        assert sg_api_def["skip_trial_grid_on_guard"] is True
        assert sg_api_def["min_ci_overlap"] == 0.70

        ok_ovr = client.post("/api/v1/vb", json={
            "deck": yaml_h2,
            "input_format": "yaml",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_optimize_orbitals": True,
            "mc_pdft_min_ci_overlap": 0.75,
            "mc_pdft_cache_ao_grid": False,
            "mc_pdft_skip_trial_grid_on_guard": False,
        })
        assert ok_ovr.status_code in (200, 202)
        res_ovr = _poll_job_result(client, ok_ovr.json()["job_id"])
        mc_ovr = res_ovr.get("mc_pdft") or res_ovr.get("result", {}).get("mc_pdft")
        sg_api_ovr = mc_ovr["orbital_optimization"]["safeguards"]
        assert sg_api_ovr["cache_ao_grid"] is False
        assert sg_api_ovr["skip_trial_grid_on_guard"] is False
        assert sg_api_ovr["min_ci_overlap"] == 0.75


def test_eo_ts1_dz_ftpbe_regression_and_rotation_guard() -> None:
    """EO and TS1 DZ ftPBE reach ||g||_2 < 0.05 in <=15 iters under defaults; rotation guard stops at 0.50 rad."""
    ctx_eo = _solve_block_b_vb_and_deloc("EO", "DZ")
    oo_eo = optimize_mc_pdft_orbitals(
        ctx_eo["vb_model"],
        ctx_eo["x_vb"],
        functional="ftpbe",
        evaluator=ctx_eo["evaluator"],
        grid=ctx_eo["grid"],
        atom_z=ctx_eo["atom_z"],
        atom_xyz=ctx_eo["atom_xyz"],
    )
    sg = oo_eo.safeguards
    assert sg["use_lbfgs"] is True
    assert sg["lbfgs_memory"] == 8
    assert sg["use_diag_precond"] is True
    assert sg["diag_hess_mode"] == "pdft_fock"
    assert sg["cache_ao_grid"] is True
    assert sg["ao_cache_used"] is True
    assert sg["skip_trial_grid_on_guard"] is True
    assert sg["max_ref_rise_ha"] == 0.25
    assert sg["max_orb_rotation_rad"] == 0.50
    assert sg["min_ci_overlap"] == 0.70
    assert sg["trust_radius"] == 0.10
    assert sg["trust_radius_min"] == 1.0e-4
    assert sg["trust_radius_max"] == 0.25
    assert sg["max_iter"] == 60

    eo_it_005 = next((i for i, h in enumerate(oo_eo.history, start=1) if h["grad_norm_l2"] < 0.05), None)
    assert eo_it_005 is not None and eo_it_005 <= 15, f"EO took {eo_it_005} iters to ||g||<0.05"
    assert oo_eo.stop_category == "safeguard_stop"
    assert oo_eo.stop_reason == "interpretability_rotation_guard"
    assert 0.49 <= oo_eo.drift_metrics["max_orb_rotation_rad"] <= 0.50 + 1.0e-6
    assert oo_eo.drift_metrics["mask_leakage"] == 0.0

    ctx_ts1 = _solve_block_b_vb_and_deloc("TS1", "DZ")
    oo_ts1 = optimize_mc_pdft_orbitals(
        ctx_ts1["vb_model"],
        ctx_ts1["x_vb"],
        functional="ftpbe",
        evaluator=ctx_ts1["evaluator"],
        grid=ctx_ts1["grid"],
        atom_z=ctx_ts1["atom_z"],
        atom_xyz=ctx_ts1["atom_xyz"],
        trust_config=default_oo_mc_pdft_trust_config(max_iter=15),
    )
    ts1_it_005 = next((i for i, h in enumerate(oo_ts1.history, start=1) if h["grad_norm_l2"] < 0.05), None)
    assert ts1_it_005 is not None and ts1_it_005 <= 15, f"TS1 took {ts1_it_005} iters to ||g||<0.05"
    assert oo_ts1.safeguards["cache_ao_grid"] is True
    assert oo_ts1.safeguards["ao_cache_used"] is True
    assert oo_ts1.safeguards["skip_trial_grid_on_guard"] is True
    assert oo_ts1.drift_metrics["mask_leakage"] == 0.0


def test_oo_mc_pdft_defaults_dataset_gates() -> None:
    """Validate data/diagnostics/oo_mc_pdft_defaults.json and ensure frozen datasets exist."""
    if not DEFAULTS_JSON.is_file():
        pytest.skip("data/diagnostics/oo_mc_pdft_defaults.json not yet generated")
    data = json.loads(DEFAULTS_JSON.read_text(encoding="utf-8"))
    assert data["stage"] == "oo_mc_pdft_defaults"
    assert data["threads_pinned"] == 1
    assert data["invariants_check"]["defaults_off_h2o_sz_diff_ha"] == 0.0
    assert data["invariants_check"]["c1_conflict_raised"] is True

    entries = data["block_b_dz"]["entries"]
    assert [e["path_point"] for e in entries] == list(BLOCK_B_ORDER)
    for row in entries:
        vb = row["oo_ftpbe_vb"]
        cas = row["oo_ftpbe_cas"]
        assert vb["stop_category"] in ("converged", "max_iter", "safeguard_stop")
        assert cas["stop_category"] in ("converged", "max_iter", "safeguard_stop")
        assert vb["stop_reason"] and cas["stop_reason"]
        assert np.isfinite(vb["grad_final_norm_l2"])
        assert np.isfinite(row["delta_e_loc_vs_unrelaxed_cas_mha"])
        assert np.isfinite(row["delta_e_loc_vs_oo_cas_mha"])
        assert vb["drift_metrics"]["mask_leakage"] == 0.0
        if row["path_point"] in ("EO", "TS1"):
            assert vb["iters_to_g_l2_lt_0_05"] is not None and vb["iters_to_g_l2_lt_0_05"] <= 15

    for frozen_name in (
        "correlation_remainder.json",
        "bovb_breathing_leg.json",
        "mc_pdft_validation.json",
        "pair_domain_pt2_validation.json",
        "pair_domain_pt2_stage3c_validation.json",
        "oo_mc_pdft_step_a.json",
        "oo_mc_pdft_step_b.json",
        "oo_mc_pdft_refinement.json",
    ):
        assert (REPO_ROOT / "data" / "diagnostics" / frozen_name).is_file()
