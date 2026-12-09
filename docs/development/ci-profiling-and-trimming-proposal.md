# CI & Test-Suite Profiling and Trimming Proposal

**Status:** Proposal — measurement baseline & trimming options (no workflow, test, or engine changes landed; awaiting Jack's lever-by-lever sign-off)
**Date:** 2026-12-09
**Branch:** `chore/ci-profiling-trimming`
**Baseline Commit SHA:** `a799b3857d21639fd598b6db5010df569b4e601e` (`origin/master`, PR #69 merge)

!!! note "Approval Boundary"
    This document and its accompanying data file (`data/diagnostics/ci_profiling_baseline.json`) contain measurements and a structured proposal only. Per project rules and PR #48 precedent, no edits to `.github/workflows/ci.yml` (or other workflows) and no test-tier changes are included here; all implementation awaits Jack's explicit ruling on each lever below.

---

## 1. Measurement Environment & Reproducibility

All local timing measurements were executed in a clean separate worktree (`/tmp/phatpsy-ci-profiling-trimming`) at commit `a799b3857d21639fd598b6db5010df569b4e601e` with single-thread BLAS/OMP pinning.

- **Machine & OS:** `MacBookPro.lan` — `Darwin 24.6.0 x86_64 (macOS)`
- **CPU & RAM:** `Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz` (`16` logical CPUs, `32 GiB` RAM)
- **Toolchain:** `Python 3.12.2`, `pytest 9.1.1`, `GNU Fortran (Homebrew GCC 16.2.0) 16.2.0`, `cmake 4.4.4`
- **Thread Pinning:** `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_STACKSIZE=1G MPLBACKEND=Agg`

Exact reproduction commands (run in clean worktree at `a799b3857d21639fd598b6db5010df569b4e601e`):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_STACKSIZE=1G MPLBACKEND=Agg
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=.venv/bin/python3
cmake --build build -j1
PYTHONPATH=. .venv/bin/pytest tests/ -v --tb=short --durations=0
PYTHONPATH=. .venv/bin/pytest tests/ -m slow -v --tb=short --durations=0
```

- **Local native configure + build (`-j1`):** `5.97s` configure + `146.77s` build = **`152.74s`** (`2.55 min`)
- **Local default pytest suite (`make_build_test.sh` target):** `713 passed, 11 skipped, 1 xfailed` in **`1552.28s`** (`25.87 min`), sum of per-test durations = `1548.18s`
- **Local `@pytest.mark.slow` suite (`-m slow`):** `11 passed` in **`396.91s`** (`6.62 min`), sum of per-test durations = `389.61s`
- **Combined `--runslow` suite (`725` timed tests):** `1937.79s` (~`32.49 min` local wall-clock sum)

---

## 2. Local Pytest Duration Profile (`THREADS=1`)

### Cumulative Concentration

The default test runtime is heavily top-loaded across a small number of long-running numerical integration, SCF/CASSCF oracle, and masked orbital-optimization tests:

- **Top 10 tests:** **`719.66s`** (**46.48%** of default suite, cutoff `>= 37.53s`)
- **Top 25 tests:** **`1048.13s`** (**67.70%** of default suite, cutoff `>= 15.42s`)
- **Top 50 tests:** **`1307.62s`** (**84.46%** of default suite, cutoff `>= 5.79s`)
- **Remaining 664 tests (ranks 51–714):** `240.57s` (**15.54%**, mean `0.36s`/test)

Notably, **all 10 slowest tests in the default suite (`37.53s`–`133.00s`) are unmarked** and run unconditionally in `ci.yml`, `benchmarks.yml`, and `docs.yml`, whereas 9 of the 11 tests carrying `@pytest.mark.slow` run faster (`3.79s`–`29.05s`).

### Slowest 50 Tests (Default Suite)

| Rank | Time (s) | Share (%) | Cum (%) | Category | Test (`nodeid`) |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 133.00 | 8.59% | 8.59% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_gate2_ni4_ni9_no_embedding_size_consistency` |
| 2 | 114.03 | 7.37% | 15.96% | PySCF parity | `tests/test_localized_vb.py::test_stage2_delocalized_casscf_oracle` |
| 3 | 82.61 | 5.34% | 21.29% | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[DZP]` |
| 4 | 72.26 | 4.67% | 25.96% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[N2_Re-N-N-2.0744-DZ]` |
| 5 | 71.68 | 4.63% | 30.59% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_gate1b_embedded_ni_plaquette_no_analytical_gradient` |
| 6 | 70.16 | 4.53% | 35.12% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[N2]` |
| 7 | 57.95 | 3.74% | 38.86% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[CO]` |
| 8 | 42.37 | 2.74% | 41.60% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_step3_clamped_partial_hessian_and_adsorbate_thermochemistry` |
| 9 | 38.06 | 2.46% | 44.06% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[CO_Re-C-O-2.132-DZ]` |
| 10 | 37.53 | 2.42% | 46.48% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[N2_1.5Re-N-N-3.1115999999999997-DZ]` |
| 11 | 31.80 | 2.05% | 48.54% | Validation-dataset gates | `tests/test_env_diagnostics.py::test_spherical_vs_anisotropic_coulomb_split` |
| 12 | 30.40 | 1.96% | 50.50% | PySCF parity | `tests/test_h2o_geometry.py::test_h2o_rotational_invariance_dz` |
| 13 | 25.87 | 1.67% | 52.17% | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_ni_atom_sto_ng_vs_one_center[DZP]` |
| 14 | 24.84 | 1.60% | 53.78% | API / CLI smoke tests | `tests/test_api_stage5.py::test_vb_builder_session_export_matches_page_yaml_and_cli_api_parity` |
| 15 | 24.49 | 1.58% | 55.36% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[CO_1.5Re-C-O-3.1980000000000004-DZ]` |
| 16 | 22.34 | 1.44% | 56.80% | Pure unit tests | `tests/test_vb_driver.py::test_h2o_multicenter_dipole_symmetry_and_translational_invariance` |
| 17 | 22.34 | 1.44% | 58.25% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage5_distorted_eo_analytical_nuclear_gradient_fd_parity` |
| 18 | 21.66 | 1.40% | 59.64% | Slab / cluster calculations | `tests/test_chemisorption.py::test_chemisorption_vibrational_shift` |
| 19 | 21.33 | 1.38% | 61.02% | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_polyatomic_h2o_and_eo_driver_reporting` |
| 20 | 20.80 | 1.34% | 62.37% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_oracle_ni2_sz_d_d_overlap_vs_prolate` |
| 21 | 17.71 | 1.14% | 63.51% | Pure unit tests | `tests/test_cphf.py::TestCPHFRelaxedGradients::test_cphf_dzp_polarization_separation_and_gradient_parity` |
| 22 | 16.73 | 1.08% | 64.59% | Pure unit tests | `tests/test_localized_vb.py::test_stage1_horizontal_tangent_fd_parity_diatomics_and_spins` |
| 23 | 16.53 | 1.07% | 65.66% | Pure unit tests | `tests/test_stage3_model_potential.py::test_stage3_vb_driver_model_potential_vs_exact_joint_pk_end_to_end` |
| 24 | 16.20 | 1.05% | 66.70% | Validation-dataset gates | `tests/test_eo_to_aa_localized_vb.py::test_eo_to_aa_stationary_decks_live_anti_circular` |
| 25 | 15.42 | 1.00% | 67.70% | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_ni_atom_sto_ng_vs_one_center[SZ]` |
| 26 | 14.63 | 0.95% | 68.65% | Pure unit tests | `tests/test_exact_2c_potentials.py::test_analytical_l0_electrostatic_matrix_matches_prolate_grid[H-F-DZP-cE3]` |
| 27 | 14.33 | 0.93% | 69.57% | Pure unit tests | `tests/test_cphf.py::TestCPHFRelaxedGradients::test_cphf_n2_heavy_atom_pk_relaxed_gradient_and_frequency` |
| 28 | 13.95 | 0.90% | 70.47% | Validation-dataset gates | `tests/test_eo_to_aa_localized_vb.py::test_eo_to_aa_two_step_ts1_biradical_and_irc1_live` |
| 29 | 13.68 | 0.88% | 71.36% | API / CLI smoke tests | `tests/test_vb_cli_and_volumetric.py::test_show_vb_orbitals_inline_canvas_no_iframe_or_cdn` |
| 30 | 13.12 | 0.85% | 72.20% | Slab / cluster calculations | `tests/test_polyatomic_embedding.py::test_stage2_gate_multi_spectator_joint_sbb_and_tilted_co_ni2_nispec` |
| 31 | 12.33 | 0.80% | 73.00% | Pure unit tests | `tests/test_irc.py::test_compute_irc_lqa_integrator` |
| 32 | 12.09 | 0.78% | 73.78% | Slab / cluster calculations | `tests/test_chemisorption.py::test_chemisorption_adsorption_energy` |
| 33 | 12.06 | 0.78% | 74.56% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_stage2_example_yaml_decks_load_and_ferromagnetic_ni2_chemisorption` |
| 34 | 12.00 | 0.77% | 75.34% | Validation-dataset gates | `tests/test_eo_to_aa_localized_vb.py::test_localized_vb_analytical_gradient_vs_fd_h2o` |
| 35 | 11.87 | 0.77% | 76.10% | Validation-dataset gates | `tests/test_eo_to_aa_localized_vb.py::test_sto_ng_invariance_and_convergence` |
| 36 | 11.26 | 0.73% | 76.83% | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_step4_mayer_bond_orders_and_cvs_delta_casscf` |
| 37 | 11.25 | 0.73% | 77.56% | API / CLI smoke tests | `tests/test_api_stage3.py::test_chemisorption_energy_c4v_and_scls_cli_parity` |
| 38 | 10.40 | 0.67% | 78.23% | Pure unit tests | `tests/test_multicenter_integrals.py::test_three_center_integrals_match_independent_gaussian_rebuild` |
| 39 | 10.28 | 0.66% | 78.89% | Pure unit tests | `tests/test_exact_2c_potentials.py::test_analytical_l0_electrostatic_matrix_matches_prolate_grid[C-O-DZP-cE2]` |
| 40 | 10.17 | 0.66% | 79.55% | API / CLI smoke tests | `tests/test_api_stage5.py::test_chemisorption_builder_matches_cli_supercell_and_runs_chemisorption` |
| 41 | 9.77 | 0.63% | 80.18% | Pure unit tests | `tests/test_polyatomic_embedding.py::test_vb_driver_3d_exact_joint_pk_end_to_end` |
| 42 | 9.17 | 0.59% | 80.77% | Pure unit tests | `tests/test_localized_vb.py::test_cas_analytic_orbital_gradient_matches_finite_differences` |
| 43 | 8.91 | 0.58% | 81.35% | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[SZ]` |
| 44 | 8.30 | 0.54% | 81.88% | Slab / cluster calculations | `tests/test_chemisorption.py::test_lateral_pes_site_preference` |
| 45 | 8.12 | 0.52% | 82.41% | Pure unit tests | `tests/test_vb_driver.py::test_h2_pes_scan_and_geometry_optimization_via_driver` |
| 46 | 6.86 | 0.44% | 82.85% | Pure unit tests | `tests/test_exact_2c_potentials.py::test_analytical_l0_electrostatic_matrix_matches_prolate_grid[Ne-Ne-DZ-cE1]` |
| 47 | 6.53 | 0.42% | 83.27% | Validation-dataset gates | `tests/test_env_diagnostics.py::test_exact_sum_rule_and_rr_backprojection_identity[C-O-3.0]` |
| 48 | 6.35 | 0.41% | 83.68% | Validation-dataset gates | `tests/test_env_diagnostics.py::test_exact_sum_rule_and_rr_backprojection_identity[N-N-3.0]` |
| 49 | 6.28 | 0.41% | 84.09% | Pure unit tests | `tests/test_irc.py::test_compute_irc_with_explicit_normal_mode` |
| 50 | 5.79 | 0.37% | 84.46% | Validation-dataset gates | `tests/test_env_diagnostics.py::test_exact_sum_rule_and_rr_backprojection_identity[Ne-Ne-3.0]` |

### Existing `@pytest.mark.slow` Suite (`11` tests, skipped by default)

| Rank | Time (s) | Share of `--runslow` (%) | Category | Test (`nodeid`) |
| ---: | ---: | ---: | :--- | :--- |
| 1 | 94.37 | 4.87% | Pure unit tests | `tests/test_h2o_geometry.py::test_h2o_first_principles_bond_angle_and_core_embedding_dz` |
| 2 | 89.12 | 4.60% | Pure unit tests | `tests/test_basis_polarized.py::TestPolarizedCalculations::test_dzp_pes_and_geometry_optimization_bound_minima` |
| 3 | 64.81 | 3.34% | Slab / cluster calculations | `tests/test_ni_chemisorption.py::test_ni100_slab_metric_and_blyholder_synergism` |
| 4 | 29.05 | 1.50% | Slab / cluster calculations | `tests/test_vb_driver.py::test_co_ni100_blyholder_benchmark_evaluator` |
| 5 | 27.81 | 1.43% | Validation-dataset gates | `tests/test_benchmarks.py::test_co_benchmark` |
| 6 | 26.00 | 1.34% | Validation-dataset gates | `tests/test_benchmarks.py::test_no_benchmark` |
| 7 | 25.63 | 1.32% | Validation-dataset gates | `tests/test_benchmarks.py::test_n2_benchmark` |
| 8 | 15.02 | 0.78% | Pure unit tests | `tests/test_coords_pes_optimize.py::test_scan_2d_grid` |
| 9 | 8.44 | 0.44% | Pure unit tests | `tests/test_embedding.py::test_two_core_joint_pk_embedding_and_external_phatpsy_env` |
| 10 | 5.56 | 0.29% | Pure unit tests | `tests/test_md.py::test_bomd_thermostats` |
| 11 | 3.79 | 0.20% | Pure unit tests | `tests/test_md.py::test_bomd_n2_nve_trajectory` |

---

## 3. Cost Breakdown by Category

Every timed test is assigned to one mutually exclusive category (summing to `100.00%` of measured test durations). For `Pure unit tests` (`52.90%` of the default suite), the file-level breakdown below shows that over three-quarters of that bucket comes from `test_masked_orbital_optimization.py` (`23.14%`) and the prolate/1-center integral oracles in `test_no_ni100_dissociation.py` (`8.69%`).

| Category | Default Count | Default Time (s) | Default Share (%) | `--runslow` Count | `--runslow` Time (s) | `--runslow` Share (%) | Top Cost Driver |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Pure unit tests | 418 | 818.93 | 52.90% | 424 | 1035.24 | 53.42% | `tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[DZP]` (82.61s) |
| Slab / cluster calculations | 16 | 363.49 | 23.48% | 18 | 457.35 | 23.60% | `tests/test_no_ni100_dissociation.py::test_gate2_ni4_ni9_no_embedding_size_consistency` (133.00s) |
| PySCF parity | 13 | 148.20 | 9.57% | 13 | 148.20 | 7.65% | `tests/test_localized_vb.py::test_stage2_delocalized_casscf_oracle` (114.03s) |
| Validation-dataset gates | 55 | 134.40 | 8.68% | 58 | 213.84 | 11.04% | `tests/test_env_diagnostics.py::test_spherical_vs_anisotropic_coulomb_split` (31.80s) |
| API / CLI smoke tests | 208 | 83.00 | 5.36% | 208 | 83.00 | 4.28% | `tests/test_api_stage5.py::test_vb_builder_session_export_matches_page_yaml_and_cli_api_parity` (24.84s) |
| Notebook & docs execution | 4 | 0.15 | 0.01% | 4 | 0.15 | 0.01% | `tests/test_docs_examples.py::test_docs_yaml_blocks` (0.09s) |
| **Total** | **714** | **1548.18** | **100.00%** | **725** | **1937.79** | **100.00%** | — |

### Top Sub-Drivers Inside `Pure unit tests`

| File | Count | Time (s) | Share of Default Suite (%) | Primary Scope |
| :--- | ---: | ---: | ---: | :--- |
| `tests/test_masked_orbital_optimization.py` | 19 | 358.25 | 23.14% | MaskedVB seed-independence, nested-domain monotonicity, distorted EO analytic gradients |
| `tests/test_no_ni100_dissociation.py` | 5 | 134.51 | 8.69% | Ni/NiH STO-NG 1c/prolate integral oracles & LiH exact-backprojected gradient |
| `tests/test_vb_driver.py` | 9 | 42.37 | 2.74% | LocalizedVBDriver H2/LiH/H2O/He core-embedding & PES/opt tests |
| `tests/test_exact_2c_potentials.py` | 13 | 35.77 | 2.31% | Closed-form vs prolate-grid 2c electrostatic integrals |
| `tests/test_irc.py` | 10 | 32.96 | 2.13% | LQA/Euler IRC integration & Hessians |
| `tests/test_cphf.py` | 7 | 32.48 | 2.10% | CPHF relaxed gradients & vibrational frequencies |
| `tests/test_localized_vb.py` | 8 | 27.95 | 1.81% | Horizontal tangent FD parity & nonorthogonal CI tests |
| `tests/test_stage3_model_potential.py` | 9 | 20.81 | 1.34% | Screening preset & model-potential vs exact joint PK |
| `tests/test_vibrations.py` | 20 | 15.12 | 0.98% | Harmonic vibrational analysis & thermochemistry |
| `tests/test_scf_convergence.py` | 7 | 14.57 | 0.94% | SCF convergence & CPHF parity |

Notes on `Notebook & docs execution`: inside pytest, `tests/test_docs_examples.py` validates YAML decks, Python AST imports, CLI flags, and markdown lint in `0.15s` (`0.01%`); live `.ipynb` execution (`11` notebooks) is isolated in `notebooks.yml` (`workflow_dispatch` only, `0` GitHub Actions runs recorded).

---

## 4. GitHub Actions Workflow Timings (Last 5 Completed Runs per Workflow)

Timings parsed from GitHub REST API (`/actions/workflows/{wf}/runs` and `/jobs`) for the 5 most recent completed runs per workflow prior to `2026-12-09T14:29:28.830203+00:00`:

| Workflow | Runs Sampled | Mean Job Total (s) | Min–Max (s) | Mean Setup/Install (s, %) | Mean Execution (s, %) | Role |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `ci.yml` | 5 | 917.0 (15.3m) | 772–1082 | 58.4 (6.4%) | 854.4 (93.2%) | See per-run breakdown |
| `benchmarks.yml` | 5 | 1261.8 (21.0m) | 887–1449 | 48.0 (3.8%) | 1210.4 (95.9%) | See per-run breakdown |
| `docs.yml` | 5 | 920.8 (15.3m) | 677–1110 | 67.4 (7.3%) | 850.6 (92.4%) | See per-run breakdown |
| `notebooks.yml` | 0 (manual only) | — | — | — | — | — |

### Per-Run Job & Step Split (`ci.yml`, `benchmarks.yml`, `docs.yml`)

| Workflow | Run # | Event | Conclusion | Total (s) | Setup/Install (s) | Build + Run Tests (s) | Parity / Portal / Docs (s) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `ci.yml` | #357 | `pull_request` | `success` | 772 | 58 | 709 | 0 |
| `ci.yml` | #356 | `push` | `success` | 1082 | 49 | 1030 | 0 |
| `ci.yml` | #355 | `pull_request` | `success` | 1061 | 43 | 1014 | 0 |
| `ci.yml` | #354 | `push` | `success` | 799 | 76 | 717 | 0 |
| `ci.yml` | #353 | `pull_request` | `success` | 871 | 66 | 802 | 0 |
| `benchmarks.yml` | #261 | `pull_request` | `success` | 1449 | 51 | 1285 | 110 |
| `benchmarks.yml` | #260 | `push` | `success` | 1434 | 55 | 1265 | 110 |
| `benchmarks.yml` | #259 | `pull_request` | `success` | 1113 | 49 | 978 | 83 |
| `benchmarks.yml` | #258 | `push` | `success` | 1426 | 45 | 1268 | 108 |
| `benchmarks.yml` | #257 | `pull_request` | `success` | 887 | 40 | 780 | 65 |
| `docs.yml` | #248 | `push` | `failure` | 1072 | 51 | 1010 | 8 |
| `docs.yml` | #247 | `push` | `failure` | 850 | 46 | 795 | 6 |
| `docs.yml` | #246 | `push` | `success` | 677 | 73 | 596 | 6 |
| `docs.yml` | #245 | `push` | `success` | 1110 | 86 | 1012 | 9 |
| `docs.yml` | #244 | `push` | `success` | 895 | 81 | 804 | 7 |

### Key Findings from Actions Telemetry

1. **Triple execution of `make_build_test.sh`:** On every merge to `master`, **all three** workflows (`ci.yml`, `benchmarks.yml`, and `docs.yml`) independently boot `ubuntu-latest`, `apt-get install gfortran libopenblas-dev liblapack-dev`, build a `.venv` with `pip`, compile Fortran + `_phatpsy_core`, and execute the entire pytest suite. That consumes ~**`3,100s` (~52 runner-minutes)** per `master` merge!
2. **Double execution on every PR:** Every PR runs `ci.yml` (`15.3 min` mean) and `benchmarks.yml` (`21.0 min` mean, whose Step 6 runs `make_build_test.sh --runslow`, i.e., **all 714 default tests plus all 11 slow tests**). Thus `ci.yml` is 100% duplicated inside `benchmarks.yml` Step 6.
3. **Docs-only PRs burned full compute CI:**
   - **PR #67** (docs-only `dynamic-correlation-build-plan.md` + `mc-pdft-design-note.md`): `CI` (`859s`) + `Benchmarks & Parity` (`850s`) = **`1,709s` (`28.5 min`)** on the PR, plus `Deploy Docs` (`677s + 9s`), `CI`, and `Benchmarks` after merge.
   - **PR #69** (docs-only `dynamic-correlation-build-plan.md` + `pair-domain-pt2-design-note.md`): `CI` (`1,061s`) + `Benchmarks & Parity` (`1,113s`) = **`2,174s` (`36.2 min`)** on the PR!
4. **Deploy Docs bottleneck (`docs.yml`):** `docs.yml` spends `920.8s` (`15.3 min`) mean building Fortran + running all 714 tests (`843.4s` mean in Step 6) just to run `tools/generate_portal.py` (`2s`), `mkdocs build --strict` (`3–6s`), and `upload/deploy` (`10–16s`). Moreover, runs `#247` and `#248` on `master` both failed at Step 8 (`4s` / `6s`, wasting the preceding `795s` / `1010s` build-and-test step!) due to 4 pre-existing `griffe` docstring parameter warnings in `phatpsy/mc_pdft.py:168-169` (`rho_a, rho_b` and `grad_a, grad_b`).

---

## 5. Evaluation of Trimming Levers

### Lever 1 — Path Filters & Change Detection

- **Proposal:** Add path-based filtering (or `dorny/paths-filter` inside `ci.yml` so required-check job names still report `success` cleanly!) so documentation-only PRs skip Fortran build, `pytest` physics gates, and `benchmarks.yml`, while still running `tools/lint_docs.py`, `tests/test_docs_examples.py`, and `mkdocs build --strict`.
- **Important policy check (`ci.yml` comment):** `ci.yml` currently states *"No path filters, on purpose. Changes to AGENTS.md or .agents/\*\* steer the agent, so they run the full suite too."* Keeping `AGENTS.md` and `.agents/**` in the **full-CI trigger paths** while letting pure prose/doc PRs (`docs/**`, `*.md` other than `AGENTS.md`, `notebooks/**`) take a fast docs-gate path preserves that invariant.
- **Exact Path Trigger Matrix (proposed):**
  - **Full Code + Physics CI (`build-and-test`, `benchmarks`):** `phatpsy/**`, `src/**`, `legacy/**`, `tests/**`, `tools/**`, `examples/**`, `data/**`, `CMakeLists.txt`, `make_build_test.sh`, `pyproject.toml`, `.f2py_f2cmap`, `AGENTS.md`, `.agents/**`, `.github/workflows/ci.yml`, `.github/workflows/benchmarks.yml`.
  - **Docs-build (`docs.yml` + PR docs check):** `docs/**`, `mkdocs.yml`, `tools/docs_gen.py`, `tools/generate_portal.py`, `tools/lint_docs.py`, `phatpsy/schema.py`, `phatpsy/cli.py`, `phatpsy/__init__.py` (the three AST sources read by `tools/docs_gen.py`), `phatpsy/**/*.py` (docstrings scanned by `griffe`), `docs/requirements.txt`.
- **Expected Savings:**
  - Docs-only PRs (like PR #67 / #69): cuts PR check wall-clock from **`~15–21 min` (`28–36` runner-min)** down to **`~1.0–1.5 min`** (~**94% reduction**).
- **Coverage Impact:** Zero loss on code/agent-rule/build PRs; docs PRs gain explicit `mkdocs build --strict` validation prior to merge rather than discovering `griffe`/nav breaks only post-merge on `master`.

### Lever 2 — Workflow De-duplication & Data-Driven Test Tiering

Two sub-levers exist here and should be evaluated cleanly:

#### Sub-lever 2A — Eliminate Duplicate Suite Execution Across Workflows (Zero Tests Moved)
- Currently on every PR, `benchmarks.yml` runs `make_build_test.sh --runslow` (all 714 default tests + 11 slow tests) **in parallel with** `ci.yml` running `make_build_test.sh` (all 714 default tests).
- **Proposal:** Keep `ci.yml` as the PR code-and-unit gate, and restrict `benchmarks.yml` on PRs to **either** (`a`) running only `-m slow` + `tools/benchmark_pyscf_bridge.py` (`~11–13s`) + `phatpsy/benchmarks.py` (`~56–98s`) (~`8 min` total instead of `21 min`), **or** (`b`) running the full `--runslow` parity suite on `master` push + weekly schedule + `benchmark`-labeled / `workflow_dispatch` PRs.
- **Savings:** Eliminates **`~15.3 runner-minutes`** of exact test duplication on every PR immediately with **0 tests removed from PR verification**.

#### Sub-lever 2B — Move Slow Long-Tail Tests Out of the PR Gate to `master` Push + Schedule
Data-driven tiering options from the measured duration curve (`ci_profiling_baseline.json`):

1. **Global Kneedle Knee (`k = 88`, cutoff `>= 2.185s`):** Maximizes distance `(y - x)/sqrt(2)` above the uniform diagonal on the normalized cumulative-time curve. Moving 88 tests leaves **626 tests** (`108.70s` / **`1.81 min`** serial) — removes `92.98%` of runtime, but moves many mid-weight gradient, CPHF, IRC, and EO→AA tests out of PR checks.
2. **Natural-Gap Top 20 Knee (`k = 20`, cutoff `>= 20.80s`):** Precedes a sharp **`3.09s` (`1.17x`) gap** between rank #20 (`20.80s`) and rank #21 (`17.71s`). Moving those 20 tests removes **`965.54s` (`62.37%`)**, leaving **694 tests** (`582.64s` / **`9.71 min`** serial, or **`2.43 min`** on `-n 4` workers) while keeping CPHF gradients, IRC integrators, STO-NG Ni SZ oracles, EO→AA TS1/IRC, Dimer, and all 208 API/CLI smoke tests inside every PR!

**Complete list of the 20 tests (`>= 20.80s`) proposed for Tier 2 under Option 2B (all retained on `master` push, weekly/nightly schedule, and local `./make_build_test.sh`):**

| Rank | Time (s) | Category | Test (`nodeid`) | Retained Coverage |
| ---: | ---: | :--- | :--- | :--- |
| 1 | 133.00 | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_gate2_ni4_ni9_no_embedding_size_consistency` | `master` push + weekly schedule + local `make_build_test.sh` |
| 2 | 114.03 | PySCF parity | `tests/test_localized_vb.py::test_stage2_delocalized_casscf_oracle` | `master` push + weekly schedule + local `make_build_test.sh` |
| 3 | 82.61 | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_tilted_nih_l2_condon_shortley_vs_prolate[DZP]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 4 | 72.26 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[N2_Re-N-N-2.0744-DZ]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 5 | 71.68 | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_gate1b_embedded_ni_plaquette_no_analytical_gradient` | `master` push + weekly schedule + local `make_build_test.sh` |
| 6 | 70.16 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[N2]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 7 | 57.95 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage4_nested_domain_monotonicity_and_decomposition[CO]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 8 | 42.37 | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_step3_clamped_partial_hessian_and_adsorbate_thermochemistry` | `master` push + weekly schedule + local `make_build_test.sh` |
| 9 | 38.06 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[CO_Re-C-O-2.132-DZ]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 10 | 37.53 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[N2_1.5Re-N-N-3.1115999999999997-DZ]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 11 | 31.80 | Validation-dataset gates | `tests/test_env_diagnostics.py::test_spherical_vs_anisotropic_coulomb_split` | `master` push + weekly schedule + local `make_build_test.sh` |
| 12 | 30.40 | PySCF parity | `tests/test_h2o_geometry.py::test_h2o_rotational_invariance_dz` | `master` push + weekly schedule + local `make_build_test.sh` |
| 13 | 25.87 | Pure unit tests | `tests/test_no_ni100_dissociation.py::test_oracle_ni_atom_sto_ng_vs_one_center[DZP]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 14 | 24.84 | API / CLI smoke tests | `tests/test_api_stage5.py::test_vb_builder_session_export_matches_page_yaml_and_cli_api_parity` | `master` push + weekly schedule + local `make_build_test.sh` |
| 15 | 24.49 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_diatomics_re_and_stretched[CO_1.5Re-C-O-3.1980000000000004-DZ]` | `master` push + weekly schedule + local `make_build_test.sh` |
| 16 | 22.34 | Pure unit tests | `tests/test_vb_driver.py::test_h2o_multicenter_dipole_symmetry_and_translational_invariance` | `master` push + weekly schedule + local `make_build_test.sh` |
| 17 | 22.34 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage5_distorted_eo_analytical_nuclear_gradient_fd_parity` | `master` push + weekly schedule + local `make_build_test.sh` |
| 18 | 21.66 | Slab / cluster calculations | `tests/test_chemisorption.py::test_chemisorption_vibrational_shift` | `master` push + weekly schedule + local `make_build_test.sh` |
| 19 | 21.33 | Pure unit tests | `tests/test_masked_orbital_optimization.py::test_stage3_seed_independence_polyatomic_h2o_and_eo_driver_reporting` | `master` push + weekly schedule + local `make_build_test.sh` |
| 20 | 20.80 | Slab / cluster calculations | `tests/test_no_ni100_dissociation.py::test_oracle_ni2_sz_d_d_overlap_vs_prolate` | `master` push + weekly schedule + local `make_build_test.sh` |

- **Guardrail:** Local `./make_build_test.sh` continues to run the full 714-test default suite in one command (`-runslow` runs all 725).

### Lever 3 — `pytest-xdist` Parallelization

- **Current State:** `pytest-xdist` is **not installed** in `.venv` or in CI `pip install` lists.
- **Static Hazard Audit (all 78 test files):**
  - **Filesystem isolation:** Temporary file writes (`test_api_stage2..5`, `test_builder`, `test_formats`, `test_phatpsy_regression`, `test_python_driver`, `test_spin_and_visualizer`, `test_vb_cli_and_volumetric`, `test_volumetric`) use pytest's `tmp_path` fixture (unique per test and per xdist worker). Reads from `data/` and `examples/` are read-only during pytest (note: `make_build_test.sh` Step 2 writes `data/n2_python_driver.json` *before* pytest starts).
  - **Environment/CWD safety:** Zero `os.chdir` calls found across `tests/test_*.py`; subprocess env tweaks (`test_api_stage1/4/5`, `test_scf_diagnostics`, `test_scf_numerical_determinism`) mutate copies (`os.environ.copy()`). `test_live_phatpsy_serve_smoke` binds ephemeral port `0` (`127.0.0.1:0`), which is safe across workers.
  - **Determinism (`THREADS=1`):** Each xdist worker runs as an isolated OS process with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, so BLAS/LAPACK matrix reductions per test remain bit-identical to serial execution.
  - **Memory Concurrency Risk on `ubuntu-latest` (16 GiB RAM, 4 vCPU):** The largest memory consumers (`test_gate2_ni4_ni9_no_embedding_size_consistency`, `test_stage2_delocalized_casscf_oracle`, `test_oracle_tilted_nih_l2_condon_shortley_vs_prolate`, `test_gate1b_embedded_ni_plaquette_no_analytical_gradient`) rely on `n_total_ao <= 90` guards (~< 500 MiB/worker), so 4 workers should remain safely under 16 GiB on Linux, though PySCF `CASSCF` / multi-center grid memory spikes justify running with `-n 4 --dist loadscope` or `--dist worksteal` and verifying peak RSS in a follow-up CI test before hardening.
- **LPT Scheduling Simulation (exact measured durations):**

| Suite / Tier | Workers (`-n`) | Makespan (s) | Makespan (min) | Speedup | Efficiency | Amdahl Lower Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Default suite (714 timed, 1548.18s serial) | 2 | 774.09 | 12.90 | 2.00x | 100.0% | 133.00s |
| Default suite (714 timed, 1548.18s serial) | 4 | 387.05 | 6.45 | 4.00x | 100.0% | 133.00s |
| Default suite (714 timed, 1548.18s serial) | 8 | 193.52 | 3.23 | 8.00x | 100.0% | 133.00s |
| Combined `--runslow` (725 timed, 1937.79s serial) | 2 | 968.90 | 16.15 | 2.00x | 100.0% | 133.00s |
| Combined `--runslow` (725 timed, 1937.79s serial) | 4 | 484.45 | 8.07 | 4.00x | 100.0% | 133.00s |
| Combined `--runslow` (725 timed, 1937.79s serial) | 8 | 242.22 | 4.04 | 8.00x | 100.0% | 133.00s |
| Tier 1 after moving Top 20 (694 timed, 582.64s serial) | 2 | 291.32 | 4.86 | 2.00x | 100.0% | 17.71s |
| Tier 1 after moving Top 20 (694 timed, 582.64s serial) | 4 | 145.66 | 2.43 | 4.00x | 100.0% | 17.71s |
| Tier 1 after moving Top 20 (694 timed, 582.64s serial) | 8 | 72.83 | 1.21 | 8.00x | 100.0% | 17.71s |

- **Note on `-n auto` vs `-n 4` / `-n 2`:** On GitHub `ubuntu-latest` (`4` vCPUs), `-n 4` cuts pure test execution of all 714 tests from `25.87 min` (or `~14–16 min` on Linux runners) down to **`~3.5–4.5 min` Linux wall-clock** (`6.45 min` local equivalent) with **0 tests moved**, or **`~1.5–2.0 min`** (`2.43 min` local equivalent) when combined with Lever 2B Top-20 tiering! Adding `-j4` (`nproc`) on `cmake --build` also cuts CMake build time (~`2.55 min` local `-j1` -> ~`0.9 min`).

### Lever 4 — Deploy Docs (`docs.yml`) Native-Build Removal

- **Empirical Verification (no `_phatpsy_core*.so` present in `/tmp/phatpsy-ci-profiling-trimming`):**
  - Static AST load: `griffe.load("phatpsy")` loaded all **`49` modules in `0.76s`** without `_phatpsy_core`.
  - Non-strict build (`mkdocs build`): **`exit 0` in `8.76s`** (`Documentation built in 7.97 seconds`), generating all YAML, CLI, and Python API reference pages (`tools/docs_gen.py` + `mkdocstrings`) cleanly with zero compiled Fortran binaries.
  - Strict build (`mkdocs build --strict`): ran in **`9.10s` (`exit 1`)**; failed **solely** on 4 pre-existing `griffe` docstring parameter warnings at `phatpsy/mc_pdft.py:168-169` (`rho_a, rho_b` and `grad_a, grad_b`), matching live `docs.yml` runs `#247` and `#248` on `master`.
- **Proposal:** Remove `Install Fortran toolchain and BLAS/LAPACK` (`8–45s`), heavy scientific `pip install` (`numpy`/`scipy`/`pyscf`/`fastapi`), and `Build native core, Python extension, and verify (canonical loop)` (`596–1,012s`, `843.4s` mean) from `docs.yml`. Install only `docs/requirements.txt`, run `tools/lint_docs.py` + `tools/generate_portal.py --source github` + `mkdocs build --strict`, and upload/deploy Pages. (`ci.yml` + `benchmarks.yml` already verify the full suite on the same `master` push!)
- **Expected Savings (`Deploy Docs`):** Cuts `docs.yml` `build` job from **`15.3 min` mean (`11.3–18.5 min`)** down to **`~40–60 seconds`** (~**`14.5 min` saved per `master` merge, >93% reduction**).
- **Pre-requisite / Related Fix (out of scope here):** Fix the 2 grouped parameter lines in `phatpsy/mc_pdft.py:168-169` docstring (separate PR, or once approved) so `mkdocs build --strict` returns green on `master` again.

### Lever 5 — Dependency & Compiler Caching in GitHub Actions

- **Measured Baseline:**
  - `Create venv and install dependencies` takes **`23–38s`** (`31.9s` mean across all `15` sampled runs; `31.1s` mean across `ci.yml`/`benchmarks.yml`), while `apt-get install gfortran libopenblas-dev liblapack-dev` takes `8–45s` (`21.1s` mean across all `15` sampled runs).
  - CMake native build takes **`152.74s` (`2.55 min`)** locally at `-j1` (Fortran + f2py compilation inside `make_build_test.sh`).
- **Proposal:**
  1. Enable `cache: "pip"` (using a committed/hashed dependency spec or `setup-python@v5` + `actions/cache` keyed on dependency spec) to skip re-downloading `numpy`/`scipy`/`pyscf`/`fastapi`/`uvicorn` wheels (`~15–25s` saved per job).
  2. Optionally enable `ccache` / `hendrikmuhs/ccache-action` + `cmake --build build -j"$(nproc)"` (`j4` on GitHub `ubuntu-latest`) for Fortran/C compilation objects (or retain `-j1` locally and pass parallel flag in CI) — worth ~**`60–90s`** per build job.
- **Expected Savings:** Modest on pip alone (`~15–25s`/job), meaningful on build parallelism + `ccache` (`~60–110s`/job), with zero coverage impact.

---

## 6. Projected End-to-End Impact Summary (Projected from Measured Baselines & LPT Speedups)

| Pipeline | Current Mean Wall-Clock | After Levers 1 + 2A + 4 + 5 (Zero Tests Moved, No xdist) | + Lever 3 (`-n 4` xdist, All 714 Tests in PR Gate) | + Lever 2B (Top 20 -> Tier 2 on `master`/weekly) |
| :--- | ---: | ---: | ---: | ---: |
| **Docs-only PR (`#67`/`#69`-style)** | ~21.0 min wall (~32 runner-min across 2 jobs) | **~1.0–1.5 min** (`lint_docs` + `test_docs_examples` + `mkdocs --strict`) | **~1.0–1.5 min** | **~1.0–1.5 min** |
| **Code PR (`ci.yml` + `benchmarks.yml`)** | ~21.0 min wall (~36 runner-min) | **~15 min wall (~17 runner-min)** (skip duplicate default suite in `benchmarks.yml`) | **~5–6 min** (all 714 default tests via `-n 4`) | **~2.5–3.5 min** (694 tests via `-n 4`; Top 20 on `master`/weekly) |
| **Deploy Docs (`docs.yml` on `master`)** | ~15.3 min (`11.3–18.5 min`) | **~1.0 min** (`docs/requirements.txt` + `generate_portal` + `mkdocs`) | **~1.0 min** | **~1.0 min** |

---

## 7. Decisions Needed from Jack

Implementation requires your explicit ruling on each lever below (especially `.github/workflows/ci.yml`, per PR #48 precedent):

| Decision # | Lever | Options | Default Recommendation |
| :--- | :--- | :--- | :--- |
| **D1** | **PR path filters (`ci.yml` / `benchmarks.yml`)** | **(a)** Keep `AGENTS.md` + `.agents/**` in full-CI triggers, skip `pytest`/Fortran on pure `docs/**`/`*.md` PRs and run `lint_docs` + `mkdocs build --strict` instead; **(b)** Keep running full CI on every PR | **(a)** Keeps agent-instruction eval invariant while ending `~30+` runner-min burns on docs PRs |
| **D2** | **`benchmarks.yml` de-duplication** | **(a)** Run `benchmarks.yml` on PRs only for `-m slow` + `benchmark_pyscf_bridge.py` + `phatpsy/benchmarks.py` (do not re-run 714 default tests), or move `benchmarks.yml` to `master` push + weekly + label/dispatch; **(b)** Keep full `--runslow` duplication on every PR | **(a)** Zero PR coverage loss when paired with `ci.yml` |
| **D3** | **PR test tiering (Tier 2)** | **(a)** Keep all 714 default tests in PR gate (use xdist `-n 4` instead); **(b)** Move natural-gap Top 20 (`>= 20.80s`, `62.37%` of runtime) to `master` push + weekly schedule; **(c)** Move global Kneedle `k=88` (`>= 2.185s`, `92.98%`) | **(a)** first (`~5–6 min` PRs with zero tier splits), or **(b)** if `< 3 min` PRs desired |
| **D4** | **`pytest-xdist` authorization** | Approve adding `pytest-xdist` to `.venv` / CI pip install and trialing `-n 4` on `ubuntu-latest` + verifying RSS & determinism; or keep serial | Approve live trial of `pytest-xdist` (`-n 4`, `THREADS=1` per worker) |
| **D5** | **Deploy Docs (`docs.yml`) trim** | Remove Fortran toolchain, `make_build_test.sh`, and heavy runtime pip installs from `docs.yml` (verified `mkdocs` builds static AST docs in `8.8s` without `_phatpsy_core`), plus fix `phatpsy/mc_pdft.py:168-169` docstring separately | Approve stripping `make_build_test.sh` + Fortran build from `docs.yml` |
| **D6** | **Actions pip cache & CMake `-j` parallelism** | Enable `pip` wheel cache across workflows and `-j$(nproc)` / `ccache` in CI | Approve `pip` cache + CI build parallelism (local `make_build_test.sh` stays `-j1`) |
