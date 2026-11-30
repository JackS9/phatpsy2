# Stage 4 Not Launched — Part 1 Precondition Check Failed

Phase 18 Stage 4 (`tools/run_no_ni100_dissociation.py --stage 4`) was **not** launched because Part 1 preconditions 1, 2, and 3 failed on verification of [stage3_no_dissociation.json](stage3_no_dissociation.json). No commits were made, nothing was pushed, and no frozen Stage 1–3 data files were modified.

## Precondition Status Summary

1. **Precondition 1 (Stage 3 exited cleanly on its own): FAILED**
   - `task-32706` (`tools/run_no_ni100_dissociation.py --stage 3`) exited with code 1: `TS Gate FAILED for Stage 3 TS_diss: CI-NEB did not converge in 55 iters (max_force=0.20020 > 0.003, energies=[-19627.80210908, -19627.77174749, -19627.69802117, -19627.79853341, -19627.77975371])`.
   - `task-32813` (re-seeded with the $y=0$ bridge-plane waypoint `N1=[-0.5025, 0.0, 0.375]`, `O1=[2.200, 0.0, 2.000]`) was cancelled at iteration 40 (`maxF=0.18458 Ha/Bohr`, `dE_eV=[-0.0, 0.435, 0.2, 1.594, 0.608]`) after four repeated two-sheet orbital hysteresis snaps (`iter 10->11: 2.608->1.224 eV`; `21->22: 1.957->1.605 eV`; `30->31: 2.527->1.208 eV`; `38->39: 1.882->1.495 eV` in $\le 0.06$ Bohr).
   - Direct Baker P-RFO diagnostic (`task-32907`) from the $y=0$ seam point confirmed all six active Cartesian Hessian eigenvalues on the cold-started dissociated sheet are strictly positive (`[0.1591, 0.3116, 0.3231, 0.3576, 0.8278, 0.9157] Ha/Bohr^2`) and 15 P-RFO cycles did not converge (`gmax = 1.07e-01 Ha/Bohr` vs `1.2e-4` target, `E = -19627.72209690 Ha`, `dE_eta2 = +2.1772 eV`, `R(N1-O1) = 3.2509 Bohr`, `BO(N1-O1) = 0.5915`), tracing to an inactive $\text{N}-\text{O}$ $\sigma/\sigma^*$ diabatic crossing in the `no_dissociation` `CAS(9e, 10o)` active space (`phatpsy/vb_driver.py`).

2. **Precondition 2 (`TS_diss` and `TS_tilt` gates + IRCs accepted in `stage3_no_dissociation.json`): FAILED**
   - `TS_diss`: **not present** in `stationary_points`; `irc`: **empty** `{}`.
   - `TS_tilt`: **not present** in `stationary_points`; `irc_tilt`: **empty** `{}`.
   - Only `superseded_attempts["TS_diss_attempt1_lateral_slide"]` is recorded.

3. **Precondition 3 (Remaining Stage 3 blocks present): FAILED**
   - `spin_quenching`: **empty** `{}`
   - `core_1s_cvs`: **empty** `{}`
   - `basis_refinements`: **empty** `{}`
   - `ni2_basis_check`: **empty** `{}`

4. **Precondition 4 (All relaxed Stage 3 minima have `num_imaginary == 0`): PASSED (for relaxed minima)**
   - `NO_mol_tilted_S3`: `E = -19627.71243059 Ha`, `dE = 0.0000 eV`, `num_imaginary = 0`, `max_grad = 0.000164 Ha/Bohr`
   - `N_hollow_O_bridge`: `E = -19627.77975371 Ha`, `dE = -1.8320 eV`, `num_imaginary = 0`, `max_grad = 0.000125 Ha/Bohr`
   - `N_bridge_O_hollow`: `E = -19627.76917519 Ha`, `dE = -1.5441 eV`, `num_imaginary = 0`, `max_grad = 0.000044 Ha/Bohr`
   - `NO_eta2_precursor`: `E = -19627.80210907 Ha`, `dE = -2.4403 eV`, `num_imaginary = 0`, `max_grad = 0.000027 Ha/Bohr`
   - (`NO_mol_C4v_S3`: `E = -19627.64943963 Ha`, `dE = +1.7141 eV` — unrelaxed single-point reference)

5. **Precondition 5 (`tests/test_neb.py` passes on current tree): PASSED**
   - Verified `13 passed in 25.40s` (`task-32700`); no edits made to `phatpsy/neb.py` since that run.

## Next Action Required
Stopped per instructions to await review and decision on handling the `no_dissociation` inactive-$\sigma/\sigma^*$ diabatic crossing in Stage 3 before any Stage 4 launch.
