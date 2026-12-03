# Total-Energy Decomposition: CO/Ni(100)

- **Generated:** `2026-12-03T18:31:23Z`
- **Script:** `tools/decompose_total_energy.py`
- **Base commit:** `8fd4716`
- **Evaluated geometry:** `z = 3.80 Bohr`
- **Format:** `both`

## Method Comparison (`exact_joint_pk` vs `model_potential`)

| Term | `exact_joint_pk` | `model_potential` | $\Delta(\text{M2}-\text{M1})$ | Unit |
| :--- | ---: | ---: | ---: | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-204.909443` | `-204.908047` | `+0.001396` | Ha |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `75.132371` | `75.115300` | `-0.017071` | Ha |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-13.293666` | `-13.288911` | `+0.004755` | Ha |
| $E_\mathrm{core}(B)$ | `-6857.151963` | `-6860.845453` | `-3.693490` | Ha |
| $V_{nn}(A\text{--}A)$ | `22.514071` | `22.514071` | `+0.000000` | Ha |
| $V_{nn}(A\text{--}B)$ | `229.573649` | `229.573649` | `+0.000000` | Ha |
| $V_{nn}(B\text{--}B)$ | `638.614227` | `638.614227` | `+0.000000` | Ha |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-5966.450016` | `-5970.143506` | `-3.693490` | Ha |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-6109.520753` | `-6113.225163` | `-3.704410` | Ha |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.188009` | `0.188009` | `+0.000000` | dimensionless |
| $-V/T$ (virial) | `1.993727` | `1.994335` | `+0.000608` | dimensionless |

### $E_\mathrm{core}(B)$ Attribution

| Component | `exact_joint_pk` (Ha) | `model_potential` (Ha) | $\Delta(\text{M2}-\text{M1})$ (Ha) |
| :--- | ---: | ---: | ---: |
| $E_{\mathrm{int},1c}(B)$ | `-6001.671201` | `-6001.671201` | `+0.000000` |
| $E_{\mathrm{nuc},A\text{--}\mathrm{elec},B}$ | `-221.374562` | `-221.374562` | `+0.000000` |
| $E_{\mathrm{elst}}(B\text{--}B,\text{ non-nuc})$ | `-634.106177` | `-637.799690` | `-3.693513` |
| $E_{\mathrm{exch}}(B\text{--}B)$ | `-0.000019` | `0.000000` | `+0.000019` |
| $E_{\mathrm{orth}}(B\text{--}B)$ | `-0.000004` | `0.000000` | `+0.000004` |
| $E_\mathrm{core}(B)$ total | `-6857.151963` | `-6860.845453` | `-3.693490` |

## Term Table: `exact_joint_pk`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-204.909443` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | Bare active Tr(Dt*h_bare) = -196.666243 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -8.243200 Ha. |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `75.132371` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-13.293666` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| $E_\mathrm{core}(B)$ | `-6857.151963` | Ha | `embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | v_nn - V_nn_geom: 1c internal = -6001.671201 Ha, nucA-elecB = -221.374562 Ha, spec-spec elst = -634.106177 Ha, spec-spec exch = -0.000019 Ha (4 spectators, 6 pairs). |
| $V_{nn}(A\text{--}A)$ | `22.514071` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| $V_{nn}(A\text{--}B)$ | `229.573649` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| $V_{nn}(B\text{--}B)$ | `638.614227` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-5966.450016` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-6109.520753` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.188009` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| $-V/T$ (virial) | `1.993727` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=3.80 Bohr, bracketed=True). |

## Term Table: `model_potential`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-204.908047` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_model_potential_spectators (phatpsy/embedding.py:1590)` | Bare active Tr(Dt*h_bare) = -196.653717 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -8.254330 Ha. |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `75.115300` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-13.288911` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| $E_\mathrm{core}(B)$ | `-6860.845453` | Ha | `embed_model_potential_spectators (phatpsy/embedding.py:1590)` | v_nn - V_nn_geom: 1c internal = -6001.671201 Ha, nucA-elecB = -221.374562 Ha, spec-spec elst = -637.799690 Ha, spec-spec exch = 0.000000 Ha (4 spectators, 6 pairs). |
| $V_{nn}(A\text{--}A)$ | `22.514071` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| $V_{nn}(A\text{--}B)$ | `229.573649` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| $V_{nn}(B\text{--}B)$ | `638.614227` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-5970.143506` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-6113.225163` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.188009` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| $-V/T$ (virial) | `1.994335` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=3.80 Bohr, bracketed=True). |

## Offset Analysis (`model_potential - exact_joint_pk`)

- **Mean offset:** `-3.702614 Ha` (`-3702.614 mHa`), **spread:** `6.623 mHa`
- **Scaling:** `4` spectators → `-0.925654 Ha/spectator`, per spectator pair (`6` pairs): `-0.617102 Ha/pair`
- **Monotonicity:** `exact_joint_pk` monotonic = `False` (positive dE_int = `False`); `model_potential` monotonic = `False` (positive dE_int = `False`)

| z (Bohr) | `exact_joint_pk` (Ha) | `model_potential` (Ha) | $\Delta E_{\mathrm{int},\mathrm{exact\_joint\_pk}}$ (mHa) | $\Delta E_{\mathrm{int},\mathrm{model\_potential}}$ (mHa) | $E_2 - E_1$ (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.20 | `-6109.520638` | `-6113.222980` | `-17.377` | `-21.205` | `-3702.341` |
| 3.80 | `-6109.520753` | `-6113.225163` | `-17.491` | `-23.388` | `-3704.410` |
| 4.50 | `-6109.518731` | `-6113.223866` | `-15.469` | `-22.092` | `-3705.136` |
| 5.50 | `-6109.514230` | `-6113.218638` | `-10.968` | `-16.863` | `-3704.408` |
| 6.50 | `-6109.509677` | `-6113.212431` | `-6.415` | `-10.657` | `-3702.755` |
| 7.50 | `-6109.505937` | `-6113.206672` | `-2.676` | `-4.898` | `-3700.735` |
| 8.50 | `-6109.503262` | `-6113.201775` | `+0.000` | `+0.000` | `-3698.513` |

## Key Findings

- Total offset (model_potential - exact_joint_pk) at z = 3.80 Bohr is -3.704410 Ha (-3704.410 mHa), of which -3.693490 Ha lives in E_core(B) (spectator-spectator non-nuclear electrostatics -3.693513 Ha, spectator-spectator exchange +0.000019 Ha; 1c internal and active-nucleus attraction cancel identically to 0.000000 Ha) and -0.010920 Ha lives in the active electronic energy (E_1e + E_J + E_K).
- Because the E_core(B) offset originates strictly in spectator-spectator pair terms (E3 ProlateGrid quadrature on sharp Ni cores + inter-spectator exchange K_ij vs MP exact analytical compute_genvab L=0 electrostatics with K_ij = 0), it scales quadratically with spectator pair count N_B(N_B - 1)/2 rather than linearly with N_B: here 4 spectators form 6 pairs (-0.923373 Ha/spectator, -0.615582 Ha/pair).

---

# ASCII Rendering

## [ASCII] Method Comparison (`exact_joint_pk` vs `model_potential`)

| Term | `exact_joint_pk` | `model_potential` | model_potential - exact_joint_pk | Unit |
| :--- | ---: | ---: | ---: | :--- |
| E_1e = Tr(Dt * h~) | `-204.909443` | `-204.908047` | `+0.001396` | Ha |
| E_J = 1/2 Tr(Dt * J(Dt)) | `75.132371` | `75.115300` | `-0.017071` | Ha |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-13.293666` | `-13.288911` | `+0.004755` | Ha |
| E_core(B) | `-6857.151963` | `-6860.845453` | `-3.693490` | Ha |
| V_nn(A-A) | `22.514071` | `22.514071` | `+0.000000` | Ha |
| V_nn(A-B) | `229.573649` | `229.573649` | `+0.000000` | Ha |
| V_nn(B-B) | `638.614227` | `638.614227` | `+0.000000` | Ha |
| v_nn = E_core(B) + V_nn | `-5966.450016` | `-5970.143506` | `-3.693490` | Ha |
| E_tot = E_1e + E_J + E_K + v_nn | `-6109.520753` | `-6113.225163` | `-3.704410` | Ha |
| lambda_min(S_eff) | `0.188009` | `0.188009` | `+0.000000` | dimensionless |
| -V/T (virial_ratio) | `1.993727` | `1.994335` | `+0.000608` | dimensionless |

### [ASCII] E_core(B) Attribution

| Component | `exact_joint_pk` (Ha) | `model_potential` (Ha) | model_potential - exact_joint_pk (Ha) |
| :--- | ---: | ---: | ---: |
| E_int,1c(B) | `-6001.671201` | `-6001.671201` | `+0.000000` |
| E_nucA-elecB | `-221.374562` | `-221.374562` | `+0.000000` |
| E_elst(B-B, non-nuc) | `-634.106177` | `-637.799690` | `-3.693513` |
| E_exch(B-B) | `-0.000019` | `0.000000` | `+0.000019` |
| E_orth(B-B) [2 Tr((S_BB^-1 - I) F_BB)] | `-0.000004` | `0.000000` | `+0.000004` |
| E_core(B) total | `-6857.151963` | `-6860.845453` | `-3.693490` |

## [ASCII] Term Table: `exact_joint_pk`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| E_1e = Tr(Dt * h~) | `-204.909443` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | Bare active Tr(Dt*h_bare) = -196.666243 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -8.243200 Ha. |
| E_J = 1/2 Tr(Dt * J(Dt)) | `75.132371` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-13.293666` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| E_core(B) | `-6857.151963` | Ha | `embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | v_nn - V_nn_geom: 1c internal = -6001.671201 Ha, nucA-elecB = -221.374562 Ha, spec-spec elst = -634.106177 Ha, spec-spec exch = -0.000019 Ha (4 spectators, 6 pairs). |
| V_nn(A-A) | `22.514071` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| V_nn(A-B) | `229.573649` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| V_nn(B-B) | `638.614227` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| v_nn = E_core(B) + V_nn | `-5966.450016` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| E_tot = E_1e + E_J + E_K + v_nn | `-6109.520753` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| lambda_min(S_eff) | `0.188009` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| -V/T (virial_ratio) | `1.993727` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=3.80 Bohr, bracketed=True). |

## [ASCII] Term Table: `model_potential`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| E_1e = Tr(Dt * h~) | `-204.908047` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_model_potential_spectators (phatpsy/embedding.py:1590)` | Bare active Tr(Dt*h_bare) = -196.653717 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -8.254330 Ha. |
| E_J = 1/2 Tr(Dt * J(Dt)) | `75.115300` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-13.288911` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| E_core(B) | `-6860.845453` | Ha | `embed_model_potential_spectators (phatpsy/embedding.py:1590)` | v_nn - V_nn_geom: 1c internal = -6001.671201 Ha, nucA-elecB = -221.374562 Ha, spec-spec elst = -637.799690 Ha, spec-spec exch = 0.000000 Ha (4 spectators, 6 pairs). |
| V_nn(A-A) | `22.514071` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| V_nn(A-B) | `229.573649` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| V_nn(B-B) | `638.614227` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| v_nn = E_core(B) + V_nn | `-5970.143506` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| E_tot = E_1e + E_J + E_K + v_nn | `-6113.225163` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| lambda_min(S_eff) | `0.188009` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| -V/T (virial_ratio) | `1.994335` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=3.80 Bohr, bracketed=True). |

## [ASCII] Offset Analysis (`model_potential - exact_joint_pk`)

- **Mean offset:** `-3.702614 Ha` (`-3702.614 mHa`), **spread:** `6.623 mHa`
- **Scaling:** `4` spectators → `-0.925654 Ha/spectator`, per spectator pair (`6` pairs): `-0.617102 Ha/pair`
- **Monotonicity:** `exact_joint_pk` monotonic = `False` (positive dE_int = `False`); `model_potential` monotonic = `False` (positive dE_int = `False`)

| z (Bohr) | `exact_joint_pk` (Ha) | `model_potential` (Ha) | dE_int_exact_joint_pk (mHa) | dE_int_model_potential (mHa) | E_2 - E_1 (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.20 | `-6109.520638` | `-6113.222980` | `-17.377` | `-21.205` | `-3702.341` |
| 3.80 | `-6109.520753` | `-6113.225163` | `-17.491` | `-23.388` | `-3704.410` |
| 4.50 | `-6109.518731` | `-6113.223866` | `-15.469` | `-22.092` | `-3705.136` |
| 5.50 | `-6109.514230` | `-6113.218638` | `-10.968` | `-16.863` | `-3704.408` |
| 6.50 | `-6109.509677` | `-6113.212431` | `-6.415` | `-10.657` | `-3702.755` |
| 7.50 | `-6109.505937` | `-6113.206672` | `-2.676` | `-4.898` | `-3700.735` |
| 8.50 | `-6109.503262` | `-6113.201775` | `+0.000` | `+0.000` | `-3698.513` |

## [ASCII] Key Findings

- Total offset (model_potential - exact_joint_pk) at z = 3.80 Bohr is -3.704410 Ha (-3704.410 mHa), of which -3.693490 Ha lives in E_core(B) (spectator-spectator non-nuclear electrostatics -3.693513 Ha, spectator-spectator exchange +0.000019 Ha; 1c internal and active-nucleus attraction cancel identically to 0.000000 Ha) and -0.010920 Ha lives in the active electronic energy (E_1e + E_J + E_K).
- Because the E_core(B) offset originates strictly in spectator-spectator pair terms (E3 ProlateGrid quadrature on sharp Ni cores + inter-spectator exchange K_ij vs MP exact analytical compute_genvab L=0 electrostatics with K_ij = 0), it scales quadratically with spectator pair count N_B(N_B - 1)/2 rather than linearly with N_B: here 4 spectators form 6 pairs (-0.923373 Ha/spectator, -0.615582 Ha/pair).

