"""Test-suite configuration.

BASELINE_QUARANTINE (temporary, AGENTS.md section 6, ROADMAP "Baseline Re-establishment")
-----------------------------------------------------------------------------------------
Tests listed here assert converged results or frozen values on the *default* SCF path.
That path (a) reached "convergence" only by hitting the cycle limit or loose tolerances,
(b) is nondeterministic for several systems, and (c) before the first-atom spin fix started
spin-down first atoms as spin-up.  They are marked xfail (non-strict, they still run) so the
suite is green while the baselines are re-established.  A quarantined test that passes shows
up as XPASS, which is the cue to remove its entry.  Do not add entries without a ROADMAP note.
"""
import os
import pytest

BASELINE_QUARANTINE_REASON = (
    "Baseline re-establishment (AGENTS.md section 6): relies on default-path convergence "
    "or frozen values captured under false convergence / ignored first-atom spin."
)

BASELINE_QUARANTINE = {
    "tests/test_modelpot.py::test_dynamic_exponents_deck",
}

# Longest-Processing-Time (LPT) first ordering hints for pytest-xdist `--dist worksteal`
# (Dec 18, 2026 pytest speedup audit, A1). Ordered descending by measured CI wall duration
# across both slow and default tiers so straggler tests start immediately rather than at the
# alphabetical tail. Deterministic across all xdist workers (required by xdist).
_LPT_HEAVY_PREFIXES = (
    "tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[DZP]",
    "tests/test_no_ni100_dissociation.py::test_gate2_ni4_ni9_no_embedding_size_consistency",
    "tests/test_no_ni100_dissociation.py::test_gate1b_embedded_ni_plaquette_no_analytical_gradient",
    "tests/test_h2o_geometry.py::test_h2o_first_principles_bond_angle_and_core_embedding_dz",
    "tests/test_no_ni100_dissociation.py::test_oracle_ni_atom_sto_ng_vs_one_center[DZP]",
    "tests/test_benchmarks.py::test_co_benchmark",
    "tests/test_no_ni100_dissociation.py::test_step3_clamped_partial_hessian_and_adsorbate_thermochemistry",
    "tests/test_ni_chemisorption.py::test_ni100_slab_metric_and_blyholder_synergism",
    "tests/test_no_ni100_dissociation.py::test_gate1a_lih_exact_backprojected_analytical_gradient",
    "tests/test_benchmarks.py::test_no_benchmark",
    "tests/test_basis_polarized.py::TestPolarizedCalculations::test_dzp_pes_and_geometry_optimization_bound_minima",
    "tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[N2]",
    "tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[CO]",
    "tests/test_benchmarks.py::test_n2_benchmark",
    "tests/test_vb_driver.py::test_co_ni100_blyholder_benchmark_evaluator",
    "tests/test_oo_mc_pdft_step_a.py::test_analytic_orbital_gradient_matches_fd_all_tangent_dirs",
    "tests/test_oo_mc_pdft_defaults.py::test_eo_ts1_dz_ftpbe_regression_and_rotation_guard",
    "tests/test_no_ni100_dissociation.py::test_oracle_ni_atom_sto_ng_vs_one_center[SZ]",
    "tests/test_masked_orbital_optimization.py::test_stage5_distorted_eo_analytical_nuclear_gradient_fd_parity",
    "tests/test_cphf.py::TestCPHFRelaxedGradients::test_cphf_dzp_polarization_separation_and_gradient_parity",
    "tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[SZ]",
    "tests/test_track_b_out_of_core.py::test_molecule_dz_memory_vs_memmap_exact_parity[eo_dz]",
    "tests/test_cphf.py::TestCPHFRelaxedGradients::test_cphf_n2_heavy_atom_pk_relaxed_gradient_and_frequency",
    "tests/test_track_b_out_of_core.py::test_molecule_dz_memory_vs_memmap_exact_parity[ts1_dz]",
    "tests/test_api_stage5.py::test_vb_builder_session_export_matches_page_yaml_and_cli_api_parity",
    "tests/test_no_ni100_dissociation.py::test_step4_mayer_bond_orders_and_cvs_delta_casscf",
    "tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched",
    "tests/test_chemisorption.py::",
    "tests/test_h2o_geometry.py::test_h2o_rotational_invariance_dz",
    "tests/test_oo_mc_pdft_step_b.py::test_oo_mc_pdft_h2o_convergence_and_drift_metrics",
)


def _lpt_priority(nodeid: str) -> int:
    for idx, prefix in enumerate(_LPT_HEAVY_PREFIXES):
        if nodeid.startswith(prefix):
            return idx
    return len(_LPT_HEAVY_PREFIXES)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Run @pytest.mark.slow tests in addition to the default fast suite.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: long-running multi-center numerical quadrature or slab embedding tests",
    )


def pytest_collection_modifyitems(config, items):
    markexpr = (getattr(config.option, "markexpr", "") or "").strip()
    explicit_slow_expr = ("slow" in markexpr) and ("not slow" not in markexpr)
    run_slow = (
        bool(config.getoption("--runslow"))
        or os.environ.get("PHATPSY_RUN_SLOW", "") == "1"
        or explicit_slow_expr
    )
    skip_slow = pytest.mark.skip(
        reason="slow numerical quadrature/slab test; pass --runslow or -m slow to run"
    )
    marker = pytest.mark.xfail(reason=BASELINE_QUARANTINE_REASON, strict=False)
    for item in items:
        if item.nodeid in BASELINE_QUARANTINE:
            item.add_marker(marker)
        if not run_slow and "slow" in item.keywords:
            item.add_marker(skip_slow)
    # Deterministic LPT-first sort (stable on original order for unlisted tests).
    items.sort(key=lambda item: _lpt_priority(item.nodeid))
