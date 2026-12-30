# PySCF 2.15.1 Parity Rerun & Pinning Audit

**Date:** 2026-12-29
**PHATPSY Commit:** `b8b0ac41834ced19e8cb009d028f104c25cd350b` (`b8b0ac4`)
**PySCF Pin:** `pyscf==2.15.1` (previous unpinned local baseline: `2.14.0`)
**Structured Output:** `data/diagnostics/pyscf_2_15_1_parity_rerun.json`
**Harness:** `tools/rerun_pyscf_2_15_1_parity.py`
**Bridge Baseline:** `data/validation_baselines/pyscf_parity.json`, `data/validation_baselines/pyscf_parity_report.md`

---

## 1. Preflight Summary

- `git fetch origin` completed prior to any edits.
- Worktree branch `pyscf_parity_rerun_fix` matched `origin/master` exactly (`HEAD = b8b0ac4`, `origin/master = b8b0ac4`, `0` ahead / `0` behind).
- Clean working tree; not based on unmerged work; no rebase required.
- All runs executed on `macOS-15.8.1-x86_64-i386-64bit`, Python `3.12.2`, NumPy `2.6.0` (2.15.1 venv) / NumPy `2.5.4` (read-only 2.14.0 A/B venv), with single-threaded BLAS/OpenMP pinned:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1
```

---

## 2. PySCF 2.15.1 Pin Rationale & Issue #3440 Verification

PySCF `2.15.1` is pinned across `pyproject.toml`, `.github/workflows/ci.yml`, `.github/workflows/benchmarks.yml`, `.github/workflows/notebooks.yml`, and `Dockerfile` (`.github/workflows/macos-smoke.yml` intentionally excludes PySCF on arm64).

Direct diff of `pyscf/mcpdft` between `2.14.0` and `2.15.1` confirms that upstream fix **#3440** (shipped in `2.15.0`) specifically repairs `StateSpecificFCISolver` handling:

- `pyscf/mcpdft/_dms.py`: skips `ci = ci[state]` when `isinstance(fcisolver, StateSpecificFCISolver)` because the solver stores a single target CI vector even though `nroots == state + 1`.
- `pyscf/mcpdft/mcpdft.py`: evaluates the single `state=self.fcisolver.state` instead of looping over `range(nroots)` when `isinstance(self.fcisolver, StateSpecificFCISolver)`.

Direct reproduction on `H2O DZ` `CAS(4,4)` (`grids_level=4`):

- **PySCF `2.14.0`:** `mcpdft.CASCI(mf, "ftPBE", 4, 4, grids_level=4).state_specific_(1).kernel()` crashes with `AssertionError: 6 6 6`.
- **PySCF `2.15.1`:** succeeds cleanly and matches PHATPSY's zero-PySCF `evaluate_mc_pdft` to `1.14e-13 Ha` (`tPBE`) and `9.95e-14 Ha` (`ftPBE`) on identical grids, and `1.68e-6 Ha` / `7.14e-7 Ha` on independent internal grids.

!!! note "Upstream NumPy 2.6 Deprecation Warning"
    Under NumPy `2.6.0`, `pyscf/mcpdft/_dms.py:196` emits a harmless upstream `DeprecationWarning` from `np.dot(mo_cas, dm1s_cas)`. Numerical parity is unaffected (exact to `<= 1.14e-13 Ha` on identical grids).

---

## 3. Tolerance Taxonomy & Combination Contract C1

- **`cross_backend`:** Used for comparisons against PySCF oracles, finite-difference gradients, rotational invariance, and A/B runs across PySCF `2.14.0` / `2.15.1` (and NumPy `2.5.4` / `2.6.0`).
- **`same_machine_invariant`:** Used for exact local invariants (`0.0` bare-VB defaults-off energy diff, `0.0` mask leakage, zero `pyscf` imports in `phatpsy/mc_pdft.py` and `phatpsy/masked_trust_region.py`, and C1 enforcement).

!!! important "Combination Contract C1 (Strict Non-Summation)"
    `OO-MC-PDFT` and `OO-PT2` are competing dynamic-correlation channels and are **never summed**. `ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True, pt2_method="pair_domain_pt2")` raises `ValueError` in the `c1_non_summation_guard` invariant.

---

## 4. Case-by-Case Results (`34/34` Passed, `0` Failed)

Every case in `data/diagnostics/pyscf_2_15_1_parity_rerun.json` records exact `pyscf_version = "2.15.1"` and exact `phatpsy_commit = "b8b0ac41834ced19e8cb009d028f104c25cd350b"`.

| Case ID | Class | Measured Delta | Status |
| :--- | :--- | :--- | :--- |
| `bridge_N2_cc_pvdz` | `cross_backend` | HF `1.71e-13`, PBE `2.84e-14`, CCSD `1.17e-10`, PHATPSY `0.0`, `μ` `0.0` | PASS |
| `bridge_CO_cc_pvdz` | `cross_backend` | HF `2.84e-14`, PBE `5.68e-14`, CCSD `4.10e-11`, PHATPSY `0.0`, `μ` `0.0` | PASS |
| `bridge_H2O_cc_pvdz` | `cross_backend` | HF `1.14e-13`, PBE `1.42e-14`, CCSD `1.28e-13`, PHATPSY `0.0`, `μ` `0.0` | PASS |
| `bridge_NO_cc_pvdz` | `cross_backend` | HF `8.53e-14`, PBE `1.25e-08`, PHATPSY `0.0`, `μ` `0.0` | PASS |
| `spin_pbe_energy_vs_libxc` | `cross_backend` | `ex` `8.88e-16`, `ec` `5.55e-17` | PASS |
| `spin_pbe_vxc_vs_libxc` | `cross_backend` | `v_rho` `6.66e-16`, `v_grad` `1.60e-17` | PASS |
| `sto6g_ao_eval_vs_numint_h2o_dzp` | `cross_backend` | val `1.67e-16`, grad `4.44e-16` | PASS |
| `grid_mc_pdft_tpbe_vs_gen_grid_h2o_dzp` | `cross_backend` | `E_ot` `3.53e-07 Ha`, `N_e` `2.28e-05` | PASS |
| `casci_rdm12_vs_pyscf_fci` | `cross_backend` | `E` `1.33e-15`, `c` `8.88e-16`, `dm1` `1.33e-15`, `dm2` `2.22e-15` | PASS |
| `pyscf_mcpdft_casci_gs_tpbe_h2o_dz` | `cross_backend` | same grid `4.26e-14 Ha`, int grid `1.44e-06 Ha` | PASS |
| `pyscf_mcpdft_casci_ss1_tpbe_h2o_dz` | `cross_backend` | same grid `1.14e-13 Ha`, int grid `1.68e-06 Ha` | PASS |
| `pyscf_mcpdft_casci_gs_ftpbe_h2o_dz` | `cross_backend` | same grid `4.26e-14 Ha`, int grid `3.03e-07 Ha` | PASS |
| `pyscf_mcpdft_casci_ss1_ftpbe_h2o_dz` | `cross_backend` | same grid `9.95e-14 Ha`, int grid `7.14e-07 Ha` | PASS |
| `h2o_dz_ftpbe_grad_fd` | `cross_backend` | FD `6.47e-09 Ha/rad`, SP `1.42e-14 Ha` | PASS |
| `no_dz_r3_0_ftpbe_grad_fd` | `cross_backend` | FD `3.81e-08 Ha/rad`, SP `2.84e-14 Ha` | PASS |
| `n2_dz_excited_root2_state_specific_grad_fd` | `cross_backend` | FD `1.08e-08 Ha/rad` | PASS |
| `ni2_no_sz_embedded_s1_grad_fd` | `cross_backend` | S1 `2.27e-13 Ha`, FD `3.84e-08 Ha/rad` | PASS |
| `lih_dz_oo_ftpbe_converged` | `cross_backend` | `g_inf` `4.27e-05`, mask leak `0.0` | PASS |
| `block_b_dz_ftpbe_EO_vb` | `cross_backend` | `dE_f` `5.24e-11 Ha`, `dE_vb0` `1.14e-13`, `n_iter` `15=15` | PASS |
| `block_b_dz_ftpbe_EO_cas` | `cross_backend` | `dE_f` `6.22e-12 Ha`, `dE_vb0` `2.84e-14`, `n_iter` `14=14` | PASS |
| `block_b_dz_ftpbe_TS1_vb` | `cross_backend` | `dE_f` `2.64e-12 Ha`, `dE_vb0` `2.27e-13`, `n_iter` `20=20` | PASS |
| `block_b_dz_ftpbe_TS1_cas` | `cross_backend` | `dE_f` `1.15e-11 Ha`, `dE_vb0` `2.84e-14`, `n_iter` `21=21` | PASS |
| `block_b_dz_ftpbe_BIRAD_vb` | `cross_backend` | `dE_f` `6.48e-12 Ha`, `dE_vb0` `5.68e-14`, `n_iter` `17=17` | PASS |
| `block_b_dz_ftpbe_BIRAD_cas` | `cross_backend` | `dE_f` `9.68e-11 Ha`, `dE_vb0` `2.84e-14`, `n_iter` `17=17` | PASS |
| `block_b_dz_ftpbe_TS2_vb` | `cross_backend` | `dE_f` `1.49e-11 Ha`, `dE_vb0` `8.53e-14`, `n_iter` `16=16` | PASS |
| `block_b_dz_ftpbe_TS2_cas` | `cross_backend` | `dE_f` `8.05e-10 Ha`, `dE_vb0` `8.53e-14`, `n_iter` `15=15` | PASS |
| `block_b_dz_ftpbe_AA_vb` | `cross_backend` | `dE_f` `6.37e-11 Ha`, `dE_vb0` `2.84e-14`, `n_iter` `17=17` | PASS |
| `block_b_dz_ftpbe_AA_cas` | `cross_backend` | `dE_f` `1.05e-10 Ha`, `dE_vb0` `2.84e-14`, `n_iter` `17=17` | PASS |
| `block_b_dz_ftpbe_eo_ts1_barrier` | `cross_backend` | VB `3.12e-08 kcal/mol`, CAS `3.32e-09 kcal/mol` | PASS |
| `h2o_dz_rotational_invariance` | `cross_backend` | `dE` `5.40e-08 Ha`, `d||g||` `5.96e-07` | PASS |
| `defaults_off_h2o_sz_identity` | `same_machine_invariant` | bare VB `0.0`, post-VB MC-PDFT `0.0` | PASS |
| `c1_non_summation_guard` | `same_machine_invariant` | `ValueError` raised | PASS |
| `zero_pyscf_ast_guard` | `same_machine_invariant` | `0` violations | PASS |
| `mask_leakage_exact_zero` | `same_machine_invariant` | `0.0` across 11 OO runs | PASS |

All `bridge_*` and `block_b_dz_ftpbe_*` cases above are gated against a controlled PySCF `2.14.0` A/B run at the **exact same PHATPSY commit** (`b8b0ac4`).

---

## 5. Historical-Baseline Attribution (No PySCF 2.15.1 Regression)

Comparisons against earlier committed snapshots showed differences that are 100% attributable to intervening PHATPSY commits — NOT to PySCF `2.15.1`:

| Historical Snapshot | Observed Delta vs `b8b0ac4` | Same-Commit `2.14.0` vs `2.15.1` Delta | Causal Attribution |
| :--- | :--- | :--- | :--- |
| `pyscf_parity.json` (2026-10-30, `2.14.0`) | `N2`/`CO`/`NO` PySCF HF `9.59e-5`–`4.29e-4 Ha`; PHATPSY `0.50`–`13.44 Ha` (mean dev `5.96%` → `0.22%`, `||ε||₂` `0.0799` → `0.0032`); `H2O` PySCF `<= 1.28e-13 Ha` | PHATPSY `0.0`, HF `<= 1.71e-13 Ha`, PBE `<= 1.25e-8 Ha`, CCSD `<= 1.17e-10 Ha`, `μ` `0.0` | Commits `92ae245`, `7c6fb12`, `5a65348` (Nov 9, 2026) standardized `N2` (`2.068→2.0744`), `CO` (`2.13→2.132`), and `NO` (`2.18→2.1747 Bohr`) bond lengths and updated `phatpsy_scf` without regenerating `pyscf_parity.json`. Regenerated from `b8b0ac4` under `2.15.1`. |
| `oo_mc_pdft_defaults.json` (`d401b03`, Dec 10, 2026, `2.14.0`) | `dE_vb0 <= 2.27e-13 Ha`, `dE_pdft_0 <= 2.11e-9 Ha`, `stop_category`/`stop_reason` 10/10 identical, `n_iter` ~2× fewer (`EO_vb` `31→15`, `TS1_vb` `51→20`, `TS2_cas` `45→15`), `dE_pdft_final` `0.17–3.93 mHa`, barrier VB `0.076` / CAS `0.873 kcal/mol` | `dE_vb0 <= 2.27e-13 Ha`, `dE_pdft_0 <= 2.11e-9 Ha`, `dE_pdft_final <= 8.05e-10 Ha`, `n_iter`/`stop_category`/`stop_reason` 10/10 identical, barrier `<= 3.12e-8 kcal/mol` | Commits `c4ca9ac` and `84783e1` replaced the legacy diagonal preconditioner with the gauge-invariant spectral block-Fock preconditioner. `oo_mc_pdft_defaults.json` remains frozen and untouched. |

---

## 6. Frozen Datasets Preserved

No frozen dataset was modified:

- `data/validation_baselines/eo_to_aa.json`
- `data/validation_baselines/co_ni9.json`
- `data/validation_baselines/experimental_benchmarks.json`
- `data/validation_baselines/manifest.json`
- `data/diagnostics/oo_mc_pdft_defaults.json`
- `data/diagnostics/oo_mc_pdft_step_a.json`, `oo_mc_pdft_step_b.json`, `oo_mc_pdft_refinement.json`, `mc_pdft_validation.json`, `correlation_remainder.json`, `bovb_breathing_leg.json`, `pair_domain_pt2_*.json`

---

## 7. Follow-On Verification

The canonical CI verification gates (`ci.yml`, `benchmarks.yml`, `docs.yml`) must be confirmed green on the pushed branch before merge (see `AGENTS.md` §4 Rule 6 for cross-BLAS reproducibility across macOS Accelerate and Linux OpenBLAS).
