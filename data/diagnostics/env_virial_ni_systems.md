# Stage 5 Virial Measurement: Held-Out Adsorbate-Surface Systems

- **Generated:** `2026-12-03T16:32:31Z`
- **Provenance script:** `tools/measure_env_virial_ni.py`
- **Base commit:** `e22dddc`
- **Virial bound:** `|-V/T - 2.0| <= 0.05` (gated on `model_potential`)
- **Embedded virial definition:** Full embedded system -V_total/T_total = -(E_total - T_total)/T_total with T_total = Tr(D_active T_active) + sum_E Tr(D_tot_E T_EE), because vb_driver.py:2496-2505 computes active-only T_active while total_energy includes frozen spectator internal energies.

| System | z (Bohr) | Minimum Bracketed? | Method | -V/T (Full Embedded) | |-V/T - 2.0| | -V/T (Active Subsys) | Bound (<= 0.05) |
| :--- | ---: | :---: | :--- | ---: | ---: | ---: | :---: |
| CO/Ni(100) | 3.80 | Yes | `model_potential` | 1.994335 | 0.005665 | 2.004758 | PASS |
| CO/Ni(100) | 3.80 | Yes | `exact_joint_pk` | 1.993727 | 0.006273 | 1.971100 | PASS |
| NO/Ni4Ni9(100) | 2.50 | No (edge z=2.5) | `model_potential` | 1.993922 | 0.006078 | 1.972961 | PASS |
| NO/Ni4Ni9(100) | 2.50 | No (edge z=2.5) | `exact_joint_pk` | 1.992751 | 0.007249 | 1.861099 | PASS |
