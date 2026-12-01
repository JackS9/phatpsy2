# Phase 18 Stage 3 Restart (`CAS(11e, 11o)`) — Outcome Summary

**Verdict: OUTCOME A — Stage 3 Minima Gate PASSED (`5/5`), Stage 4 `TS_diss` Halted Cleanly by NEB Sheet Guard (`3/3` Consecutive Triggers).**

On branch `feat/no-ni100-stage3-restart-cas11-11`, Stages 0–3 succeeded completely (`CAS(11e, 11o)` parity sweep, `neb_search` sheet guard + full test suite pass, and all four relaxed Stage 3 minima converged with `num_imaginary == 0`), and Stage 4 (`TS_diss`, `NO_eta2_precursor -> N_hollow_O_bridge`) terminated honestly at NEB iteration 3 when the sheet guard triggered three consecutive times on every interior image (`stopped_by_guard: true`, `stop_reason: "Stopped after 3 consecutive sheet-guard triggers at image 1."`). Per restart protocol, no Stage 4 (`N2` network) run was launched, no pull request was opened, and all frozen `(9,10)` baseline records remain untouched.

---

## 1. Stage-by-Stage Summary & Gate Verdicts

| Stage | Scope | Gate Result | Key Commit / Artifact |
| :--- | :--- | :---: | :--- |
| **Stage 0** | Plan of record (`phase18-stage3-restart-cas11-11-plan.md`) + `mkdocs build --strict` | **PASSED** | `fd453e4` |
| **Stage 1** | `no_dissociation_cas11_11` (`20` inact + `11` act + `1` virt, `nelec=[7,4]`) parity sweep vs `task-33093` | **PASSED** | `70bbac4` |
| **Stage 2** | `compute_inactive_sigma_overlap` + `seed_mode="forward"` + `sheet_guard` in `phatpsy/neb.py`; `tests/test_neb.py` (`14 passed`) & `./make_build_test.sh` (`559 passed, 11 skipped, 1 xfailed`) | **PASSED** | `70bbac4` |
| **Stage 3** | Five `CAS(11e, 11o)` stationary points (`4` relaxed minima `n_imag = 0` + `NO_mol_C4v_S3`) in `stage3_no_dissociation_cas11_11.json` | **PASSED** | `b882ec7` |
| **Stage 4** | `TS_diss` (`NO_eta2_precursor -> N_hollow_O_bridge`) with `seed_mode="forward"` and `sheet_guard` ON across $R = 3.0600\text{ Bohr}$ ridge waypoint | **HALTED BY SHEET GUARD (Gate Failed)** | `task-33372`, recorded in `stage3_no_dissociation_cas11_11.json` |
| **Stage 5** | Outcome A documentation, commit & push without PR | **DONE** | This file |

---

## 2. Stage 1 Parity Gate (`task-33144`)

`build_surface_reaction_vb_specs(deck, "no_dissociation_cas11_11")` (`phatpsy/vb_driver.py`) reproduced the Probe 3 (`task-33093`) forward sweep at `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`:

| $R(\text{N}-\text{O})$ (Bohr) | Total Energy (Ha) | Converged | Cycles | Mayer BO(`N1–O1`) | `in_sig` |
| ---: | ---: | :---: | ---: | ---: | ---: |
| `3.0600` | `-19627.74736598` | `True` | `143` | `0.730` | `0.101` |
| `3.1500` | `-19627.74506477` | `True` | `134` | `0.653` | `0.089` |
| `3.2509` | `-19627.74340297` | `True` | `168` | `0.375` | `0.178` |

---

## 3. Stage 3 Minima Consistency Gate (`task-33209`, Passed)

All four relaxed minima converged on `CAS(11e, 11o)` (`STO-6G`, `exact_backprojected`, `net_spin = 3`, `7α / 4β`) with `num_imaginary == 0` in `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json`:

| Stationary Point | `CAS(11e, 11o)` $E$ (Ha) | `(11,11)` $\Delta E$ (eV) | `(9,10)` $\Delta E$ (eV) | $R(\text{N}-\text{O})$ (Bohr) | Mayer BO(`N1–O1`) | Max Grad (Ha/Bohr) | `n_imag` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `NO_mol_tilted_S3` | `-19627.72966324` | `0.0000` | `0.0000` | `2.78475` | `0.9360` | `0.000139` | `0` |
| `NO_eta2_precursor` | `-19627.81597707` | `-2.3487` | `-2.4403` | `2.77987` | `0.8856` | `0.000128` | `0` |
| `N_hollow_O_bridge` | `-19627.79858573` | `-1.8755` | `-1.8320` | `3.54867` | `0.2448` | `0.000091` | `0` |
| `N_bridge_O_hollow` | `-19627.79771207` | `-1.8517` | `-1.5441` | `3.93864` | `0.0353` | `0.000023` | `0` |
| `NO_mol_C4v_S3` *(unrelaxed)* | `-19627.65002517` | `+2.1671` | `+1.7141` | `2.74148` | `0.9203` | — | — |

---

## 4. Stage 4 `TS_diss` & Sheet-Guard Report (`task-33372`, Clean Stop at Iter 3)

### Configuration & Unchanged Gates
- **Pathway:** `NO_eta2_precursor` $\to$ `N_hollow_O_bridge`, 5-image IDPP band through the `R = 3.0600 Bohr` ridge waypoint (`N1 = [-0.440125, -0.018817, 0.313255]`, `O1 = [2.110875, 0.080327, 2.000315]` Bohr).
- **NEB & Sheet Guard:** `seed_mode = "forward"`, `in_sig_threshold = 0.50`, `rev_energy_margin_ev = 0.05`, `max_consecutive_triggers = 3`, `damped_qm_dt = 0.35`, `max_neb_iters = 55`, `neb_force_tol = 0.003 Ha/Bohr`, P-RFO `max_grad <= 1.2e-4 Ha/Bohr`, `num_imaginary == 1`, `R(N-O) >= 3.10 Bohr`, `Mayer BO <= 0.75`.

### Iteration & Trigger Log

| Iter | `maxF` (Ha/Bohr) | Band $\Delta E$ vs `NO_eta2_precursor` (eV) | Img 1 `in_sig` / `rev_delta_ev` | Img 2 `in_sig` / `rev_delta_ev` | Img 3 `in_sig` / `rev_delta_ev` |
| ---: | ---: | :--- | :---: | :---: | :---: |
| `1` | `0.23294` | `[0.0, 0.745, 2.548, 1.875, 0.473]` | `0.0819` / `-0.1902` (`rev_energy`, #1) | `0.1438` / `-0.9205` (`rev_energy`, #1) | `0.5167` / `+0.1432` (`in_sig`, #1) |
| `2` | `0.22562` | `[0.0, 0.707, 2.458, 1.817, 0.473]` | `0.0812` / `-0.1854` (`rev_energy`, #2) | `0.1446` / `-0.8145` (`rev_energy`, #2) | `0.5243` / `+0.1398` (`in_sig`, #2) |
| `3` | `0.22386` | `[0.0, 0.698, 2.437, 1.804, 0.473]` | `0.0810` / `-0.1843` (`rev_energy`, #3) | `0.1447` / `-0.7899` (`rev_energy`, #3) | `0.5261` / `+0.1390` (`in_sig`, #3) |

Final band energies at stop: `[-19627.81597708, -19627.79032484, -19627.72641292, -19627.74969905, -19627.7985805]` Ha (`maxF = 0.223859 Ha/Bohr`, `neb_converged = false`, `stopped_by_guard = true`).

### Physical Diagnosis from the Sheet-Guard Telemetry
The sheet guard performed as designed and caught two persistent multi-sheet degeneracies in the 3D IDPP band that the 1D Probe 3 scan had not eliminated:

1. **Lower-energy reverse-seeded SCF sheet at Images 1 & 2 (`rev_energy` trigger):** On Image 1 (`NO_eta2_precursor -> waypoint`) and Image 2 (ridge, `dE = +2.437 to +2.548 eV`), the forward-seeded sweep successfully kept `NO_sig` out of the inactive manifold (`in_sig = 0.081–0.145 < 0.50`), yet the reverse-seeded single points from `N_hollow_O_bridge` landed **`0.184–0.190 eV` lower at Image 1** and **`0.790–0.921 eV` lower at Image 2** than the forward-seeded sweep. Even after promoting `inact#20` into `CAS(11e, 11o)`, an additional lower-energy electronic solution (involving another inactive↔active orbital or Ni 3d/spin-coupling manifold) lies substantially below the forward `CAS(11e, 11o)` branch across the bridge ridge along the full 3D IDPP geometries.
2. **Product-side `NO_sig` inactive leakage at Image 3 (`in_sig` trigger):** On Image 3 (`waypoint -> N_hollow_O_bridge`), `in_sig` reached `0.5167–0.5261 >= 0.50` even under sequential forward seeding, while `rev_delta_ev` stayed `+0.139–0.143 eV` (forward energy lower).

Because `CAS(11e, 12o)` (`392,040` determinants, `~37x` slower than `(9,10)`) is excluded on cost and expanding the active space ad hoc violates the restart protocol, Stage 3 restart stops here with a complete diagnostic record.

---

## 5. Preserved Read-Only Files & Repository State

Verified untouched on branch `feat/no-ni100-stage3-restart-cas11-11`:
- `data/no_ni100_dissociation/stage1_gas_benchmarks.json`
- `data/no_ni100_dissociation/stage2_adsorption_sites.json`
- `data/no_ni100_dissociation/stage2_core_level_shifts.json`
- `data/no_ni100_dissociation/stage3_no_dissociation.json`
- `data/no_ni100_dissociation/STAGE4_NOT_LAUNCHED.md`
- `examples/NO_Ni100_dissociated_N_O.yaml`, `examples/NO_Ni100_eta2_precursor.yaml`
- `phatpsy/data/*.json`, `ROADMAP.md`
- `STAGE4` (`N2` catalytic network) was **not** launched, and **no PR** was opened.
