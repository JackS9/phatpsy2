# Phase 18 Stage 3 Restart (`CAS(11e, 11o)`) — Outcome Summary

**Verdict: SHELVED — Stage 3 Minima Gate PASSED (`5/5`); `TS_diss` Halted by NEB Sheet Guard (`3/3` Consecutive Triggers, Closed as Crossing); `TS_tilt` Ran on Single Sheet with `0` Guard Triggers Across `55` CI-NEB Iterations and Halted at the `55`-Iteration Force Gate (`maxF = 0.033904 > 0.003 Ha/Bohr`).**

On branch `feat/no-ni100-stage3-restart-cas11-11`, Stages 0–3 succeeded completely (`CAS(11e, 11o)` parity sweep, `neb_search` sheet guard + full test suite pass, and all four relaxed Stage 3 minima converged with `num_imaginary == 0`), and `TS_diss` (`NO_eta2_precursor -> N_hollow_O_bridge`) terminated honestly at NEB iteration 3 when the sheet guard triggered three consecutive times on every interior image (`stopped_by_guard: true`, `stop_reason: "Stopped after 3 consecutive sheet-guard triggers at image 1."`).

Under Jack's Dec 1, 2026 rulings (lifting the `TS_diss`-pass gate for `TS_tilt` only, diagnosing the `NO_mol_tilted_S3` spin basin, then shelving), `TS_tilt` (`NO_mol_tilted_S3 -> NO_eta2_precursor`, no ridge waypoint) ran with `NO_mol_tilted_S3` seeded into the JSON `Ni2(-)/Ni3(+)` basin (`|dE| = 1.35e-10 Ha`) and `NO_eta2_precursor` direct-seeded (`|dE| = 2.57e-06 Ha`). Across all `55` CI-NEB iterations, the sheet guard recorded **`0` triggers** (`in_sig` stayed `0.0673–0.0925`, `|rev_delta_ev| <= 0.0010 eV`), confirming single-sheet character, while halting on the `55`-iteration force gate (`maxF = 0.033904 Ha/Bohr > 0.003`). Per Jack's ruling, all remaining Stage 3 blocks (`spin_quenching`, `core_1s_cvs`, `basis_refinements`, `ni2_basis_check`), MECP searches, and Phase 18 Stage 4 (`N2` catalytic network) are **shelved**, no pull request was opened, and all frozen `(9,10)` baseline records remain untouched.

---

## 1. Stage-by-Stage Summary & Gate Verdicts

| Stage | Scope | Gate Result | Key Commit / Artifact |
| :--- | :--- | :---: | :--- |
| **Stage 0** | Plan of record (`phase18-stage3-restart-cas11-11-plan.md`) + `mkdocs build --strict` | **PASSED** | `fd453e4` |
| **Stage 1** | `no_dissociation_cas11_11` (`20` inact + `11` act + `1` virt, `nelec=[7,4]`) parity sweep vs `task-33093` | **PASSED** | `70bbac4` |
| **Stage 2** | `compute_inactive_sigma_overlap` + `seed_mode="forward"` + `sheet_guard` in `phatpsy/neb.py`; `tests/test_neb.py` (`14 passed`) & `./make_build_test.sh` (`559 passed, 11 skipped, 1 xfailed`) | **PASSED** | `70bbac4` |
| **Stage 3** | Five `CAS(11e, 11o)` stationary points (`4` relaxed minima `n_imag = 0` + `NO_mol_C4v_S3`) in `stage3_no_dissociation_cas11_11.json` | **PASSED** | `b882ec7` |
| **Stage 4a (`TS_diss`)** | `NO_eta2_precursor -> N_hollow_O_bridge` (`seed_mode="forward"`, `sheet_guard` ON, $R = 3.0600\text{ Bohr}$ waypoint) | **HALTED BY SHEET GUARD (Closed as Crossing)** | `task-33372` (`81442a4`) |
| **Stage 4b (`TS_tilt`)** | `NO_mol_tilted_S3 -> NO_eta2_precursor` (Dec 1 ruling; JSON-basin `(9,10)`-geom seed for reactant, `waypoint_coords=None`, `sheet_guard` ON) | **SINGLE-SHEET (`0` Guard Triggers); HALTED @ ITER 55 (`maxF = 0.033904 > 0.003`)** | `task-33582` (`failed_attempts.TS_tilt`) |
| **Stage 4c+ & Stage 4 (`N2`)** | `spin_quenching`, `core_1s_cvs`, `basis_refinements`, `ni2_basis_check`, MECP, `N2` catalytic network | **SHELVED** | Not launched |
| **Stage 5** | Outcome documentation, test/lint verification, commit & push without PR | **DONE** | This file |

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

## 5. `TS_tilt` Execution, Endpoint Probes, & Shelve Record (Dec 1–5, 2026)

### Endpoint Convergence & Spin-Basin Probes (`NO_mol_tilted_S3`)
1. **Initial sanity check (`task-33467`):** Direct `(9,10)->(11,11)` seeding via `_seed_cas11_11_deck` at the cached `(11,11)` geometries reproduced `NO_eta2_precursor` to `2.05e-08 Ha` (`-19627.81597709` vs `-19627.81597707 Ha`), but landed `NO_mol_tilted_S3` at `-19627.72959611 Ha` (`+6.71e-05 Ha` = `+1.8266 meV` above JSON `-19627.72966324 Ha`), stopping before NEB.
2. **Convergence probe (`task-33511`, read-only):** Evaluating the same direct `(9,10)->(11,11)` seed at `convergence = 1e-6` (`173` cycles, `opt_grad = 1.245e-06`) vs `1e-8` (`239` cycles, `opt_grad = 1.635e-07`) gave the **identical** 8-decimal energy `-19627.72959611 Ha` (`BO = 0.9361`, `in_sig = 0.0782`, `occ max|Δ| = 0.0034`) in a symmetry-broken `Ni2(+)/Ni3(-)` mirror-spin basin (`Ni1 = +1.0252, Ni2 = +1.9848, Ni3 = -1.9478, Ni4 = +0.9965`, total `2.0587`), whereas the `task-33209` JSON trajectory sits in `Ni2(-)/Ni3(+)` (`Ni1 = +1.0002, Ni2 = -1.9666, Ni3 = +1.9916, Ni4 = +1.0408`, total `2.0660`). Gap did not close (`Branch A` stop applied).
3. **JSON-basin seeding probe (`task-33533`, read-only):** Seeding `NO_mol_tilted_S3` at the cached `(11,11)` geometry from `(9,10)`-promoted warm orbitals evaluated at the `(9,10)` JSON coordinates (`Ni2 = -1.8104 / Ni3 = +1.9957`) at `convergence = 1e-6` reproduced the `(11,11)` JSON `Ni2(-)/Ni3(+)` basin to **`+6.61e-09 Ha`** (`-19627.72966323 Ha`, `147` cycles, `opt_grad = 3.729e-06`, `BO = 0.9361`, `in_sig = 0.0781`, `occ max|Δ| = 0.0006`, spins `Ni1 = +0.9996, Ni2 = -1.9645, Ni3 = +1.9905, Ni4 = +1.0386`, total `2.0643`).
4. **Runner endpoint sanity checks (`task-33549`, `task-33582`):** With `(9,10)`-geometry seeding for `NO_mol_tilted_S3` and direct seeding for `NO_eta2_precursor`:
   - `task-33549`: `NO_mol_tilted_S3` `|dE| = 8.48e-10 Ha` (`total Ni spin = 2.0584`), `NO_eta2_precursor` `|dE| = 2.56e-06 Ha` (`total Ni spin = 3.0599`, tripped pre-adjusted `1.0e-6` threshold).
   - `task-33582` (accepted with `d_react < 1.0e-6`, `d_eta2 <= 5.5e-6`, `Ni2 < 0 / Ni3 > 0`): `NO_mol_tilted_S3` `E_sp = -19627.72966324 Ha` (`|dE| = 1.35e-10 Ha`, `Ni1 = +0.9848, Ni2 = -1.9188, Ni3 = +1.9635, Ni4 = +1.0299`, total `2.0594`); `NO_eta2_precursor` `E_sp = -19627.81597450 Ha` (`|dE| = 2.57e-06 Ha`, `Ni1 = +0.4435, Ni2 = +0.5629, Ni3 = +1.0162, Ni4 = +1.0375`, total `3.0601`).

### `TS_tilt` CI-NEB & Sheet-Guard Outcome (`task-33582`, 55 Iters, 0 Guard Halts)
- **Setup:** 5-image IDPP band (`waypoint_coords = None`), `k_spring = 0.10`, L-BFGS (`climb = True`, `climb_activation_tol = 0.12`, `step_limit = 0.08`, `max_iterations = 55`, `force_tol = 0.003 Ha/Bohr`), `seed_mode = "forward"`, `sheet_guard` ON (`in_sig_threshold = 0.50`, `rev_energy_margin_ev = 0.05`, `max_consecutive_triggers = 3`).
- **Sheet-guard verdict:** **`0` triggers across all `55` iterations** (`triggers = []`, `stopped_by_guard = false`, `stop_reason = null`). Across every interior image `1–3` and every iteration `1–55`, `in_sig` remained in **`0.0673–0.0925`** (`<< 0.50`) and `|rev_delta_ev|` remained **`<= 0.0010 eV`** (`<< 0.05 eV`). The tilt leg is strictly single-sheet.
- **Force-gate halt (`iter 55`):** `neb_converged = false`, `neb_final_max_force = 0.033904 Ha/Bohr` (`> 0.003` target; lowest `maxF = 0.03348 Ha/Bohr` at iter 54). Image 1 overtook Image 2 as the climbing image at iteration 44 (`+0.403` vs `+0.396 eV`), finishing with `dE_eV = [-0.0, 0.878, 0.153, -1.397, -2.349]` vs `NO_mol_tilted_S3` (`+0.878 eV` barrier vs tilted, `+3.227 eV` vs η²). P-RFO and `irc_tilt` were not launched per the 55-iteration stop rule.

| Image | Geometry / Role | `CAS(11e, 11o)` $E$ (Ha) | $\Delta E$ vs Tilted (eV) | `Ni1` | `Ni2` | `Ni3` | `Ni4` | Total Active Ni Spin |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `NO_mol_tilted_S3` (reactant) | `-19627.72966324` | `0.000` | `+0.9848` | `-1.9188` | `+1.9635` | `+1.0299` | `2.0594` |
| `1` | Climbing peak (iter 55) | `-19627.69737422` | `+0.878` | `+1.0058` | `-0.5252` | `+1.9860` | `+0.4916` | `2.9582` |
| `2` | Interior midpoint | `-19627.72680295` | `+0.153` | `+0.7001` | `+0.3178` | `+1.2170` | `+0.8660` | `3.1010` |
| `3` | Product-side slope | `-19627.77968477` | `-1.397` | `+0.5463` | `+0.5285` | `+0.9904` | `+1.0144` | `3.0795` |
| `4` | `NO_eta2_precursor` (product) | `-19627.81597708` | `-2.349` | `+0.4412` | `+0.5632` | `+1.0167` | `+1.0392` | `3.0602` |

### Shelved Downstream Work
Per Jack's Dec 1, 2026 ruling, work stops cleanly after `TS_tilt`:
- **Shelved (not launched):** `spin_quenching`, `core_1s_cvs` (`CVS-ΔCASSCF`), `basis_refinements`, `ni2_basis_check`, MECP searches, and Phase 18 Stage 4 (`N2` catalytic network).

---

## 6. Preserved Read-Only Files & Repository State

Verified untouched on branch `feat/no-ni100-stage3-restart-cas11-11`:
- `data/no_ni100_dissociation/stage1_gas_benchmarks.json`
- `data/no_ni100_dissociation/stage2_adsorption_sites.json`
- `data/no_ni100_dissociation/stage2_core_level_shifts.json`
- `data/no_ni100_dissociation/stage3_no_dissociation.json`
- `data/no_ni100_dissociation/STAGE4_NOT_LAUNCHED.md`
- `examples/NO_Ni100_dissociated_N_O.yaml`, `examples/NO_Ni100_eta2_precursor.yaml`
- `phatpsy/data/*.json`, `ROADMAP.md`
- Phase 18 Stage 4 (`N2` catalytic network) was **not** launched, and **no PR** was opened.
