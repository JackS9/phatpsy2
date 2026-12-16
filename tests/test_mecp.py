"""Unit tests for Harvey (1998) projected-gradient MECP and D4 MECP dataset integrity."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from phatpsy.mecp import (
    HarveyMECPConfig,
    find_mecp,
    harvey_projected_gradient,
    trace_steepest_descent_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MECP_JSON = REPO_ROOT / "data" / "diagnostics" / "mecp_ts_diss.json"


def test_harvey_projection_identities_and_6d_analytic_mecp() -> None:
    """Verify exact Harvey projection identities and convergence on a 6D two-sheet crossing."""
    # Two coupled 6D quadratic sheets with minima at x_min1 and x_min2
    x_min1 = np.array([-1.0, 0.2, -0.1, 0.3, -0.2, 0.1], dtype=float)
    x_min2 = np.array([1.2, -0.3, 0.2, -0.2, 0.4, -0.1], dtype=float)
    k1 = np.array([1.2, 0.9, 1.1, 0.8, 1.0, 1.3], dtype=float)
    k2 = np.array([1.0, 1.1, 0.9, 1.2, 0.8, 1.0], dtype=float)
    e0_1, e0_2 = -10.0, -10.25

    def eval_sheet1(x: np.ndarray, _it: int = 0):
        d = x - x_min1
        return float(e0_1 + 0.5 * np.sum(k1 * d * d)), k1 * d

    def eval_sheet2(x: np.ndarray, _it: int = 0):
        d = x - x_min2
        return float(e0_2 + 0.5 * np.sum(k2 * d * d)), k2 * d

    def eval_both(x: np.ndarray, it: int):
        e1, g1 = eval_sheet1(x, it)
        e2, g2 = eval_sheet2(x, it)
        return e1, g1, e2, g2

    # Check exact Harvey projection identities at an arbitrary point
    x_probe = np.array([0.3, -0.1, 0.4, 0.0, 0.2, -0.3], dtype=float)
    e1, g1, e2, g2 = eval_both(x_probe, 0)
    proj = harvey_projected_gradient(e1, g1, e2, g2)
    assert abs(float(np.dot(proj["g_tangent"], proj["x1_hat"]))) <= 1.0e-14
    g_tan_from_2 = g2 - float(np.dot(g2, proj["x1_hat"])) * proj["x1_hat"]
    assert np.max(np.abs(proj["g_tangent"] - g_tan_from_2)) <= 1.0e-14

    # Converge MECP from an off-seam starting guess
    cfg = HarveyMECPConfig(
        max_iterations=30,
        energy_diff_tol_ha=1.0e-8,
        tangent_grad_tol_ha_bohr=1.0e-6,
        max_step_bohr=0.35,
        initial_hessian_diag=1.0,
    )
    res = find_mecp(x_probe, eval_both, cfg)
    assert res.converged is True
    assert abs(res.energy_diff_ha) <= 1.0e-8
    assert res.tangent_grad_inf <= 1.0e-6
    assert res.n_iterations <= 20

    # Steepest-descent paths from MECP on each sheet must move monotonically toward each minimum
    p1 = trace_steepest_descent_path(res.x_mecp, eval_sheet1, n_steps=10, step_size_bohr=0.2, target_x=x_min1)
    p2 = trace_steepest_descent_path(res.x_mecp, eval_sheet2, n_steps=10, step_size_bohr=0.2, target_x=x_min2)
    assert p1["energy_lowered"] is True
    assert p2["energy_lowered"] is True
    assert p1["points"][-1]["dist_to_target_bohr"] < p1["points"][0]["dist_to_target_bohr"]
    assert p2["points"][-1]["dist_to_target_bohr"] < p2["points"][0]["dist_to_target_bohr"]


def test_secant_seam_damping_converges_with_underestimated_diff_grad() -> None:
    """Verify secant seam-slope adaptation converges when ||g1-g2|| underestimates true seam slope by 5x."""
    x_min1 = np.array([-1.0, 0.2, -0.1, 0.3, -0.2, 0.1], dtype=float)
    x_min2 = np.array([1.2, -0.3, 0.2, -0.2, 0.4, -0.1], dtype=float)
    k1 = np.array([1.2, 0.9, 1.1, 0.8, 1.0, 1.3], dtype=float)
    k2 = np.array([1.0, 1.1, 0.9, 1.2, 0.8, 1.0], dtype=float)
    e0_1, e0_2 = -10.0, -10.25

    def eval_underestimated(x: np.ndarray, _it: int):
        d1 = x - x_min1
        d2 = x - x_min2
        e1 = float(e0_1 + 0.5 * np.sum(k1 * d1 * d1))
        e2 = float(e0_2 + 0.5 * np.sum(k2 * d2 * d2))
        g1 = k1 * d1
        g2 = k2 * d2
        # Keep average gradient exact, compress difference gradient by 5x (simulating frozen-orbital FD)
        g_avg = 0.5 * (g1 + g2)
        g_diff = 0.2 * (g1 - g2)
        return e1, g_avg + 0.5 * g_diff, e2, g_avg - 0.5 * g_diff

    x_probe = np.array([0.3, -0.1, 0.4, 0.0, 0.2, -0.3], dtype=float)
    cfg = HarveyMECPConfig(
        max_iterations=40,
        energy_diff_tol_ha=1.0e-6,
        tangent_grad_tol_ha_bohr=1.0e-4,
        max_step_bohr=0.25,
        initial_hessian_diag=1.0,
        seam_step_damping=0.5,
        seam_priority_tol_ha=5.0e-4,
        secant_seam_damping=True,
    )
    res = find_mecp(x_probe, eval_underestimated, cfg)
    assert res.converged is True
    assert abs(res.energy_diff_ha) <= 1.0e-6
    assert res.tangent_grad_inf <= 1.0e-4


def test_mecp_ts_diss_dataset_integrity() -> None:
    """Verify data/diagnostics/mecp_ts_diss.json schema, honest gate recording, EDA sum rules, and paths."""
    assert MECP_JSON.exists(), f"Missing {MECP_JSON}"
    data = json.loads(MECP_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["basis"] == "SZ"
    assert data["active_space"] == "CAS(11e, 11o)"
    assert data["net_spin"] == 3
    assert data["mask_hops"] == 1

    mecp = data["mecp"]
    assert 2.8 <= mecp["r_no_bohr"] <= 3.5
    # Guardrail 8 honesty: converged flag must strictly match the acceptance bars
    bars_met = abs(mecp["energy_diff_ha"]) <= 1.0e-4 and mecp["tangent_grad_inf"] <= 1.0e-3
    assert mecp["converged"] is bars_met
    assert mecp["n_iterations"] == len(data["mecp_history"])
    assert mecp["pr93_initial_iterations"] == 8
    assert mecp["pr93_continuation_iterations"] == 10
    assert mecp["rerun_root_homing_iterations"] == 7
    assert mecp["continuation_iterations"] == len(data["mecp_history"]) - 8
    rerun_recs = [r for r in data["mecp_history"] if r.get("leg") == "rerun_root_homing"]
    assert len(rerun_recs) == mecp["rerun_root_homing_iterations"]
    for rec in rerun_recs:
        assert rec["oo1_stop_reason"] != "root_flip_guard"
        assert rec["oo2_stop_reason"] != "root_flip_guard"
    if not mecp["converged"]:
        assert "obstruction_report" in data
        assert data["obstruction_report"]["leg"] == "rerun_root_homing"
        assert data["obstruction_report"]["continuation_iterations_run"] == mecp["rerun_root_homing_iterations"]

    for sheet_key in ("sheet_forward", "sheet_reverse"):
        s = data[sheet_key]
        assert len(s["natural_occupations"]) == 11
        assert abs(sum(s["natural_occupations"]) - 11.0) <= 1.0e-5
        assert len(s["dominant_structure_weights"]) >= 5
        assert set(s["per_atom_lowdin_spins"].keys()) == {"Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"}
        assert s["tail_weights"]["mask_hops"] == 1
        assert s["eda"]["sum_rule"]["passed"] is True
        assert s["eda"]["sum_rule"]["residual_ha"] <= 1.0e-8
        assert s["eda"]["e_ot_atom_sum_residual_ha"] <= 1.0e-8

    barriers = data["barriers"]
    assert "vs_no_mol_tilted_s3_ev" in barriers
    assert "vs_no_eta2_precursor_ev" in barriers

    sd = data["steepest_descent_paths"]
    assert sd["sheet_forward"]["n_points"] >= 2
    assert sd["sheet_reverse"]["n_points"] >= 2
    assert sd["sheet_reverse"]["energy_lowered"] is True
