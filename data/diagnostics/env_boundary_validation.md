# Stage 4 Held-Out Validation: Full R-Curves & Demotion Boundary Contract

- **Generated:** `2026-12-03T05:04:04Z`
- **Held-Out systems (7):** `H2...He, H2...Ne, Ar...HF, (H2O)2, (HF)2, CO/Ni(100), NO/Ni4Ni9(100)`
- **Operative gate:** `|Delta E_env(R)| <= 1.0 mHa` on interaction energies `Delta E_int(R) = E(R) - E(R_max)` in the non-bonded regime (`0.2 mHa` recorded as conservative bound).
- **Nickel transfer note:** Nickel appeared **only** in this Held-Out Set (strictly excluded from Stage 1/3 Calibration). The Stage 3.2 Ni screening exponents (`Z = 28`, `K = 6`, fitted solely to isolated Ni atomic STO integrals) carry the full transfer burden on `CO/Ni(100)` and `NO/Ni4Ni9(100)`.

## Quantitative Demotion Boundary Table (Bohr)

| System | Family | Basis | Ref | R_demote(1.0 mHa) MP vs E3 | R_demote(0.2 mHa) MP vs E3 | R_demote(1.0 mHa) MP vs Ref | R_demote(0.2 mHa) MP vs Ref | min lambda_min(S_eff) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| H2...He | rare_gas | DZ | exact_backprojected_E1 | 5.33 | 6.33 | 5.03 | 6.01 | 0.2471 |
| H2...Ne | rare_gas | DZ | exact_backprojected_E1 | 5.38 | 6.29 | 5.18 | 6.03 | 0.2401 |
| Ar...HF | rare_gas | SZ | exact_backprojected_E1 | 7.45 | 8.23 | 7.68 | 8.51 | 0.3250 |
| (H2O)2 | h_bond | SZ | exact_backprojected_E1 | 8.67 | 8.73 | 6.72 | 8.53 | 0.2956 |
| (HF)2 | h_bond | SZ | exact_backprojected_E1 | 8.63 | 8.70 | 5.62 | 8.52 | 0.3698 |
| CO/Ni(100) | adsorbate_surface | SZ | exact_joint_pk_E3 | 7.52 | 7.57 | 7.52 | 7.57 | 0.1880 |
| NO/Ni4Ni9(100) | adsorbate_surface | SZ | exact_joint_pk_E3 | 7.56 | 7.60 | 7.56 | 7.60 | 0.2484 |

## Hydrogen-Bond Polarization & Charge-Transfer Onset vs 2-Monomer Active (Bohr)

| System | R_boundary(1.0 mHa) E3 vs 2-mon | R_boundary(0.2 mHa) E3 vs 2-mon | R_boundary(1.0 mHa) MP vs 2-mon |
| :--- | ---: | ---: | ---: |
| (H2O)2 | 8.67 | 8.73 | 7.80 |
| (HF)2 | 8.64 | 8.70 | 7.13 |

## Nickel Transfer Test: Exact L=0 vs Stage 3.2 Opt-In Ni Screening Preset (z in Bohr)

| System | z_demote(1.0 mHa) MP(L=0) vs E3 | z_demote(0.2 mHa) MP(L=0) vs E3 | z_demote(1.0 mHa) MP(Ni preset) vs E3 | z_demote(0.2 mHa) MP(Ni preset) vs E3 |
| :--- | ---: | ---: | ---: | ---: |
| CO/Ni(100) | 7.52 | 7.57 | 7.65 | 7.69 |
| NO/Ni4Ni9(100) | 7.56 | 7.60 | 7.66 | 7.70 |
