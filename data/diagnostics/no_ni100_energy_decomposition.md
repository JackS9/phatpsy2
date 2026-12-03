# Total-Energy Decomposition: NO/Ni4Ni9(100)

- **Generated:** `2026-12-03T18:34:27Z`
- **Script:** `tools/decompose_total_energy.py`
- **Base commit:** `8fd4716`
- **Evaluated geometry:** `z = 2.50 Bohr`
- **Format:** `both`

## Method Comparison (`exact_joint_pk` vs `model_potential`)

| Term | `exact_joint_pk` | `model_potential` | $\Delta(\text{M2}-\text{M1})$ | Unit |
| :--- | ---: | ---: | ---: | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-244.751656` | `-244.743408` | `+0.008248` | Ha |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `86.988260` | `86.974835` | `-0.013425` | Ha |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-14.816655` | `-14.815237` | `+0.001418` | Ha |
| $E_\mathrm{core}(B)$ | `-16116.864133` | `-16131.116182` | `-14.252049` | Ha |
| $V_{nn}(A\text{--}A)$ | `25.747126` | `25.747126` | `+0.000000` | Ha |
| $V_{nn}(A\text{--}B)$ | `502.895782` | `502.895782` | `+0.000000` | Ha |
| $V_{nn}(B\text{--}B)$ | `3647.489291` | `3647.489291` | `+0.000000` | Ha |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-11940.731933` | `-11954.983983` | `-14.252049` | Ha |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-12113.311984` | `-12127.567792` | `-14.255808` | Ha |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.248380` | `0.248380` | `+0.000000` | dimensionless |
| $-V/T$ (virial) | `1.992751` | `1.993922` | `+0.001171` | dimensionless |

### $E_\mathrm{core}(B)$ Attribution

| Component | `exact_joint_pk` (Ha) | `model_potential` (Ha) | $\Delta(\text{M2}-\text{M1})$ (Ha) |
| :--- | ---: | ---: | ---: |
| $E_{\mathrm{int},1c}(B)$ | `-12003.342402` | `-12003.342402` | `+0.000000` |
| $E_{\mathrm{nuc},A\text{--}\mathrm{elec},B}$ | `-484.935070` | `-484.935070` | `+0.000000` |
| $E_{\mathrm{elst}}(B\text{--}B,\text{ non-nuc})$ | `-3628.588403` | `-3642.838710` | `-14.250307` |
| $E_{\mathrm{exch}}(B\text{--}B)$ | `-0.001325` | `0.000000` | `+0.001325` |
| $E_{\mathrm{orth}}(B\text{--}B)$ | `0.003068` | `0.000000` | `-0.003068` |
| $E_\mathrm{core}(B)$ total | `-16116.864133` | `-16131.116182` | `-14.252049` |

## Term Table: `exact_joint_pk`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-244.751656` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | Bare active Tr(Dt*h_bare) = -226.651712 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -18.099944 Ha. |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `86.988260` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-14.816655` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| $E_\mathrm{core}(B)$ | `-16116.864133` | Ha | `embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | v_nn - V_nn_geom: 1c internal = -12003.342402 Ha, nucA-elecB = -484.935070 Ha, spec-spec elst = -3628.588403 Ha, spec-spec exch = -0.001325 Ha (8 spectators, 28 pairs). |
| $V_{nn}(A\text{--}A)$ | `25.747126` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| $V_{nn}(A\text{--}B)$ | `502.895782` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| $V_{nn}(B\text{--}B)$ | `3647.489291` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-11940.731933` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-12113.311984` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.248380` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| $-V/T$ (virial) | `1.992751` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=2.50 Bohr, bracketed=False). |

## Term Table: `model_potential`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| $E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$ | `-244.743408` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_model_potential_spectators (phatpsy/embedding.py:1590)` | Bare active Tr(Dt*h_bare) = -226.642230 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -18.101177 Ha. |
| $E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$ | `86.974835` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| $E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$ | `-14.815237` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| $E_\mathrm{core}(B)$ | `-16131.116182` | Ha | `embed_model_potential_spectators (phatpsy/embedding.py:1590)` | v_nn - V_nn_geom: 1c internal = -12003.342402 Ha, nucA-elecB = -484.935070 Ha, spec-spec elst = -3642.838710 Ha, spec-spec exch = 0.000000 Ha (8 spectators, 28 pairs). |
| $V_{nn}(A\text{--}A)$ | `25.747126` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| $V_{nn}(A\text{--}B)$ | `502.895782` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| $V_{nn}(B\text{--}B)$ | `3647.489291` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| $v_{nn} = E_\mathrm{core}(B) + V_{nn}$ | `-11954.983983` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| $E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$ | `-12127.567792` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| $\lambda_\min(\tilde{S}_\mathrm{eff})$ | `0.248380` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| $-V/T$ (virial) | `1.993922` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=2.50 Bohr, bracketed=False). |

## Offset Analysis (`model_potential - exact_joint_pk`)

- **Mean offset:** `-14.244067 Ha` (`-14244.067 mHa`), **spread:** `35.999 mHa`
- **Scaling:** `8` spectators → `-1.780508 Ha/spectator`, per spectator pair (`28` pairs): `-0.508717 Ha/pair`
- **Monotonicity:** `exact_joint_pk` monotonic = `False` (positive dE_int = `True`); `model_potential` monotonic = `True` (positive dE_int = `False`)

| z (Bohr) | `exact_joint_pk` (Ha) | `model_potential` (Ha) | $\Delta E_{\mathrm{int},\mathrm{exact\_joint\_pk}}$ (mHa) | $\Delta E_{\mathrm{int},\mathrm{model\_potential}}$ (mHa) | $E_2 - E_1$ (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.20 | `-12113.303201` | `-12127.559994` | `-20.569` | `-54.342` | `-14256.793` |
| 3.80 | `-12113.292447` | `-12127.551465` | `-9.814` | `-45.813` | `-14259.019` |
| 4.50 | `-12113.289469` | `-12127.539194` | `-6.837` | `-33.542` | `-14249.725` |
| 5.50 | `-12113.282381` | `-12127.529289` | `+0.251` | `-23.637` | `-14246.908` |
| 6.50 | `-12113.279026` | `-12127.519585` | `+3.607` | `-13.933` | `-14240.559` |
| 7.50 | `-12113.279295` | `-12127.511740` | `+3.337` | `-6.087` | `-14232.445` |
| 8.50 | `-12113.282632` | `-12127.505652` | `+0.000` | `+0.000` | `-14223.020` |

## Key Findings

- Total offset (model_potential - exact_joint_pk) at z = 2.50 Bohr is -14.255808 Ha (-14255.808 mHa), of which -14.252049 Ha lives in E_core(B) (spectator-spectator non-nuclear electrostatics -14.250307 Ha, spectator-spectator exchange +0.001325 Ha; 1c internal and active-nucleus attraction cancel identically to 0.000000 Ha) and -0.003759 Ha lives in the active electronic energy (E_1e + E_J + E_K).
- Because the E_core(B) offset originates strictly in spectator-spectator pair terms (E3 ProlateGrid quadrature on sharp Ni cores + inter-spectator exchange K_ij vs MP exact analytical compute_genvab L=0 electrostatics with K_ij = 0), it scales quadratically with spectator pair count N_B(N_B - 1)/2 rather than linearly with N_B: here 8 spectators form 28 pairs (-1.781506 Ha/spectator, -0.509002 Ha/pair).
- The exact_joint_pk interaction-energy curve across the Stage 4 z grid is non-monotonic (dE_int = [-20.569, -9.814, -6.837, +0.251, +3.607, +3.337, +0.000] mHa; positive/repulsive values appear at intermediate z), whereas model_potential remains attractive throughout.
- The Stage 5 virial report records minimum_bracketed = False for NO/Ni4Ni9(100): no minimum appeared by z = 2.50 Bohr in the outer-ring spectator cluster, so this decomposition is evaluated at the Stage 5 inward edge z = 2.50 Bohr.

---

# ASCII Rendering

## [ASCII] Method Comparison (`exact_joint_pk` vs `model_potential`)

| Term | `exact_joint_pk` | `model_potential` | model_potential - exact_joint_pk | Unit |
| :--- | ---: | ---: | ---: | :--- |
| E_1e = Tr(Dt * h~) | `-244.751656` | `-244.743408` | `+0.008248` | Ha |
| E_J = 1/2 Tr(Dt * J(Dt)) | `86.988260` | `86.974835` | `-0.013425` | Ha |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-14.816655` | `-14.815237` | `+0.001418` | Ha |
| E_core(B) | `-16116.864133` | `-16131.116182` | `-14.252049` | Ha |
| V_nn(A-A) | `25.747126` | `25.747126` | `+0.000000` | Ha |
| V_nn(A-B) | `502.895782` | `502.895782` | `+0.000000` | Ha |
| V_nn(B-B) | `3647.489291` | `3647.489291` | `+0.000000` | Ha |
| v_nn = E_core(B) + V_nn | `-11940.731933` | `-11954.983983` | `-14.252049` | Ha |
| E_tot = E_1e + E_J + E_K + v_nn | `-12113.311984` | `-12127.567792` | `-14.255808` | Ha |
| lambda_min(S_eff) | `0.248380` | `0.248380` | `+0.000000` | dimensionless |
| -V/T (virial_ratio) | `1.992751` | `1.993922` | `+0.001171` | dimensionless |

### [ASCII] E_core(B) Attribution

| Component | `exact_joint_pk` (Ha) | `model_potential` (Ha) | model_potential - exact_joint_pk (Ha) |
| :--- | ---: | ---: | ---: |
| E_int,1c(B) | `-12003.342402` | `-12003.342402` | `+0.000000` |
| E_nucA-elecB | `-484.935070` | `-484.935070` | `+0.000000` |
| E_elst(B-B, non-nuc) | `-3628.588403` | `-3642.838710` | `-14.250307` |
| E_exch(B-B) | `-0.001325` | `0.000000` | `+0.001325` |
| E_orth(B-B) [2 Tr((S_BB^-1 - I) F_BB)] | `0.003068` | `0.000000` | `-0.003068` |
| E_core(B) total | `-16116.864133` | `-16131.116182` | `-14.252049` |

## [ASCII] Term Table: `exact_joint_pk`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| E_1e = Tr(Dt * h~) | `-244.751656` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | Bare active Tr(Dt*h_bare) = -226.651712 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -18.099944 Ha. |
| E_J = 1/2 Tr(Dt * J(Dt)) | `86.988260` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-14.816655` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| E_core(B) | `-16116.864133` | Ha | `embed_polyatomic_in_environment (phatpsy/embedding.py:1064)` | v_nn - V_nn_geom: 1c internal = -12003.342402 Ha, nucA-elecB = -484.935070 Ha, spec-spec elst = -3628.588403 Ha, spec-spec exch = -0.001325 Ha (8 spectators, 28 pairs). |
| V_nn(A-A) | `25.747126` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| V_nn(A-B) | `502.895782` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| V_nn(B-B) | `3647.489291` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| v_nn = E_core(B) + V_nn | `-11940.731933` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| E_tot = E_1e + E_J + E_K + v_nn | `-12113.311984` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| lambda_min(S_eff) | `0.248380` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| -V/T (virial_ratio) | `1.992751` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=2.50 Bohr, bracketed=False). |

## [ASCII] Term Table: `model_potential`

| Term | Value | Unit | Routine | Notes |
| :--- | ---: | :--- | :--- | :--- |
| E_1e = Tr(Dt * h~) | `-244.743408` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) on embed_model_potential_spectators (phatpsy/embedding.py:1590)` | Bare active Tr(Dt*h_bare) = -226.642230 Ha; embedding shift Tr(Dt*(h~ - h_bare)) = -18.101177 Ha. |
| E_J = 1/2 Tr(Dt * J(Dt)) | `86.974835` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron Coulomb energy in renormalized pseudometric ERIs. |
| E_K = -1/2 sum_s Tr(D^s * K(D^s)) | `-14.815237` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)` | Active-region two-electron exchange energy in renormalized pseudometric ERIs. |
| E_core(B) | `-16131.116182` | Ha | `embed_model_potential_spectators (phatpsy/embedding.py:1590)` | v_nn - V_nn_geom: 1c internal = -12003.342402 Ha, nucA-elecB = -484.935070 Ha, spec-spec elst = -3642.838710 Ha, spec-spec exch = 0.000000 Ha (8 spectators, 28 pairs). |
| V_nn(A-A) | `25.747126` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-active nuclear repulsion. |
| V_nn(A-B) | `502.895782` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Active-spectator nuclear repulsion. |
| V_nn(B-B) | `3647.489291` | Ha | `compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)` | Spectator-spectator nuclear repulsion. |
| v_nn = E_core(B) + V_nn | `-11954.983983` | Ha | `EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)` | Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot). |
| E_tot = E_1e + E_J + E_K + v_nn | `-12127.567792` | Ha | `_solve_scf (tools/validate_env_boundary_curves.py:81)` | Verified sum rule residual = 0.00e+00 Ha (< 1.0e-10 Ha). |
| lambda_min(S_eff) | `0.248380` | dimensionless | `_solve_scf (tools/validate_env_boundary_curves.py:50)` | Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0). |
| -V/T (virial_ratio) | `1.993922` | dimensionless | `load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)` | Read from committed Stage 5 virial report (data/diagnostics/env_virial_ni_systems.json, z=2.50 Bohr, bracketed=False). |

## [ASCII] Offset Analysis (`model_potential - exact_joint_pk`)

- **Mean offset:** `-14.244067 Ha` (`-14244.067 mHa`), **spread:** `35.999 mHa`
- **Scaling:** `8` spectators → `-1.780508 Ha/spectator`, per spectator pair (`28` pairs): `-0.508717 Ha/pair`
- **Monotonicity:** `exact_joint_pk` monotonic = `False` (positive dE_int = `True`); `model_potential` monotonic = `True` (positive dE_int = `False`)

| z (Bohr) | `exact_joint_pk` (Ha) | `model_potential` (Ha) | dE_int_exact_joint_pk (mHa) | dE_int_model_potential (mHa) | E_2 - E_1 (mHa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.20 | `-12113.303201` | `-12127.559994` | `-20.569` | `-54.342` | `-14256.793` |
| 3.80 | `-12113.292447` | `-12127.551465` | `-9.814` | `-45.813` | `-14259.019` |
| 4.50 | `-12113.289469` | `-12127.539194` | `-6.837` | `-33.542` | `-14249.725` |
| 5.50 | `-12113.282381` | `-12127.529289` | `+0.251` | `-23.637` | `-14246.908` |
| 6.50 | `-12113.279026` | `-12127.519585` | `+3.607` | `-13.933` | `-14240.559` |
| 7.50 | `-12113.279295` | `-12127.511740` | `+3.337` | `-6.087` | `-14232.445` |
| 8.50 | `-12113.282632` | `-12127.505652` | `+0.000` | `+0.000` | `-14223.020` |

## [ASCII] Key Findings

- Total offset (model_potential - exact_joint_pk) at z = 2.50 Bohr is -14.255808 Ha (-14255.808 mHa), of which -14.252049 Ha lives in E_core(B) (spectator-spectator non-nuclear electrostatics -14.250307 Ha, spectator-spectator exchange +0.001325 Ha; 1c internal and active-nucleus attraction cancel identically to 0.000000 Ha) and -0.003759 Ha lives in the active electronic energy (E_1e + E_J + E_K).
- Because the E_core(B) offset originates strictly in spectator-spectator pair terms (E3 ProlateGrid quadrature on sharp Ni cores + inter-spectator exchange K_ij vs MP exact analytical compute_genvab L=0 electrostatics with K_ij = 0), it scales quadratically with spectator pair count N_B(N_B - 1)/2 rather than linearly with N_B: here 8 spectators form 28 pairs (-1.781506 Ha/spectator, -0.509002 Ha/pair).
- The exact_joint_pk interaction-energy curve across the Stage 4 z grid is non-monotonic (dE_int = [-20.569, -9.814, -6.837, +0.251, +3.607, +3.337, +0.000] mHa; positive/repulsive values appear at intermediate z), whereas model_potential remains attractive throughout.
- The Stage 5 virial report records minimum_bracketed = False for NO/Ni4Ni9(100): no minimum appeared by z = 2.50 Bohr in the outer-ring spectator cluster, so this decomposition is evaluated at the Stage 5 inward edge z = 2.50 Bohr.

