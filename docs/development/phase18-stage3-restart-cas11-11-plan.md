# Phase 18 Stage 3 Restart Plan on `CAS(11e, 11o)` with NEB Sheet Guard

!!! info "Plan Status"
    - **Status:** Shelved (`TS_diss` closed as a two-sheet crossing at NEB iter 3 in Outcome A, `81442a4`; `TS_tilt` executed under Jack's Dec 1, 2026 rulings lifting the `TS_diss`-pass gate for `TS_tilt` only, with `(9,10)`-geometry warm-orbital seeding for `NO_mol_tilted_S3`, proving clean single-sheet behavior across all 55 CI-NEB iterations with zero sheet-guard triggers but halting at the 55-iteration force gate `maxF = 0.033904 > 0.003 Ha/Bohr`; remaining Stage 3 blocks and Phase 18 Stage 4 shelved)
    - **Date:** 2026-12-05 (started 2026-11-30)
    - **Executing branch:** `feat/no-ni100-stage3-restart-cas11-11` (branched from `master` `0a12c08`, incorporating PR #14 `29228d2` and PR #16 `0a12c08`)
    - **Pull requests:** None opened (shelved without PR pending Jack/Lux review)
    - **Baseline lock:** `data/no_ni100_dissociation/stage1_gas_benchmarks.json`, `stage2_adsorption_sites.json`, `stage2_core_level_shifts.json`, `stage3_no_dissociation.json`, and `STAGE4_NOT_LAUNCHED.md` remain **strictly read-only**. New `(11,11)` outputs land exclusively in `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json` and `STAGE3_RESTART_OUTCOME.md`.

---

## 1. Summary of `CAS(9e, 10o)` Gate Failure

The initial Phase 18 Stage 3 run on the ferromagnetic $\text{Ni}_4/\text{Ni}_9(100)$ embedded plaquette (`MaskedVB` `CAS(9e, 10o)` / `STO-6G` / `exact_backprojected`, `net_spin = 3`, `no_dissociation` active space) established five clean stationary points in `data/no_ni100_dissociation/stage3_no_dissociation.json` (`NO_mol_tilted_S3` `-19627.71243059 Ha` / `0.0000 eV`, `NO_eta2_precursor` `-19627.80210907 Ha` / `-2.4403 eV`, `N_hollow_O_bridge` `-19627.77975371 Ha` / `-1.8320 eV`, `N_bridge_O_hollow` `-19627.76917519 Ha` / `-1.5441 eV`, all relaxed minima `n_imag = 0`, plus unrelaxed `NO_mol_C4v_S3` `+1.7141 eV`), but **failed its `TS_diss` saddle gate**: `task-32706` CI-NEB did not converge in 55 iterations (`maxF = 0.20020 Ha/Bohr` vs `0.003` gate); `task-32813` (seeded along the $y=0$ bridge-plane ridge) was cancelled at iteration 40 after four two-sheet hysteresis snaps (`10→11`: `2.608→1.224 eV`, `21→22`: `1.957→1.605 eV`, `30→31`: `2.527→1.208 eV`, `38→39`: `1.882→1.495 eV`; best `maxF = 0.06595`); and a direct Baker P-RFO diagnostic (`task-32907`) found six strictly positive active Hessian eigenvalues (`[0.1591, 0.3116, 0.3231, 0.3576, 0.8278, 0.9157] Ha/Bohr^2`) and failed to converge (`gmax = 1.07e-1 Ha/Bohr`, `E = -19627.72209690 Ha`, `R(N-O) = 3.2509 Bohr`, `BO = 0.5915`). Stage 4 was not launched (`STAGE4_NOT_LAUNCHED.md`), and the Stage 3 checkpoint merged onto `master` as PR #14 (`29228d2`).

---

## 2. Diagnostic Verdict (**REFUTED**) and Quantitative Evidence

Probes 1–3 (`task-33050`, `task-33061`, `task-33093`, read-only single points) tested the hypothesis that the $\text{N}-\text{O}$ $\sigma/\sigma^*$ pair sits outside `CAS(9e, 10o)`. **That hypothesis was refuted:**

1. **Orbital inventory (`nao = 70`: `38` core + `21` inactive valence + `10` active + `1` virtual):**
   - At `NO_eta2_precursor` ($R = 2.7791\text{ Bohr}$, $E = -19627.80210632\text{ Ha}$, $\text{BO} = 0.8878$), **both** $\text{N}-\text{O}$ $\sigma$ (`actNO#01`, occ `1.9491`, $\langle\sigma\rangle = 0.90$) and $\text{N}-\text{O}$ $\sigma^*$ (`actNO#07`, occ `0.0505`, $\langle\sigma^*\rangle = 0.83$) are **already inside the `CAS(9e, 10o)` active space**. The single virtual orbital (`virt #00`) is ~85% `Ni 3d` ($\langle\sigma^*\rangle = 0.00$).
   - Across the forward (`FWD`, seeded from `NO_eta2_precursor`) vs reverse (`REV`, seeded from `N_hollow_O_bridge`) sweeps along the P-RFO bond vector ($R = 2.93\text{–}3.2509\text{ Bohr}$), what actually swaps is an **inactive $\leftrightarrow$ active rotation between `NO_sig` (`inact#20`) and `N_pi/Ni`**, coupled with $\text{Ni }3d \to \text{NO }\sigma^*$ charge transfer:

| $R(\text{N}-\text{O})$ (Bohr) | `CAS(9,10)` FWD $\Delta E$ (eV) | FWD BO | FWD `in_sig` | `CAS(9,10)` REV $\Delta E$ (eV) | REV BO | REV `in_sig` | Hysteresis $E_\text{FWD}-E_\text{REV}$ (eV) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.9300 | +1.945 | 0.819 | 0.12 | +1.945 | 0.819 | 0.13 | +0.000 |
| 3.0600 | +1.955 | 0.760 | 0.11 | +2.603 | 0.402 | 0.69 | -0.648 |
| 3.1500 | +2.041 | 0.705 | 0.10 | +2.290 | 0.317 | 0.72 | -0.249 |
| 3.2509 | +2.177 | 0.598 | 0.08 | +2.054 | 0.276 | 0.73 | +0.123 |

2. **Active-space enlargement (`CAS(11e, 11o)`):** Promoting the swapping `inact#20` (`dom_rxn`) orbital into the active space gives a `20` inactive + `11` active + `1` virtual partition (`7α, 4β`). In `task-33093`, this **collapsed** the $R = 3.06\text{ Bohr}$ hysteresis (`-0.648 -> +0.023 eV`) and produced a smooth, converged `FWD` curve with zero inactive/active swap (`BO = 0.730 / 0.653 / 0.373`, `in_sig = 0.10–0.18`), though `REV` still rotated `NO_sig` inactive at larger distances (`in_sig = 0.80–0.81` at $3.15\text{–}3.2509\text{ Bohr}$):

| $R(\text{N}-\text{O})$ (Bohr) | `CAS(11,11)` FWD $E$ (Ha) | FWD BO (`in_sig`) | `CAS(11,11)` REV $E$ (Ha) | REV BO (`in_sig`) | `CAS(11,11)` Hysteresis (eV) |
| ---: | ---: | :---: | ---: | :---: | ---: |
| 3.0600 | -19627.74736598 | 0.730 (`0.10`) | -19627.74821265 | 0.747 (`0.12`) | +0.023 |
| 3.1500 | -19627.74506477 | 0.653 (`0.09`) | -19627.74111429 | 0.302 (`0.80`) | -0.107 |
| 3.2509 | -19627.74340297 | 0.373 (`0.18`) | -19627.74955093 | 0.276 (`0.81`) | +0.167 |

---

## 3. Restart Architecture: `CAS(11e, 11o)` & Why `CAS(11e, 12o)` Is Ruled Out

- **Reaction-invariant `CAS(11e, 11o)` (`no_dissociation_cas11_11` in `phatpsy/vb_driver.py`):** Matches the validated `task-33093` construction (`38` core, `20` inactive with `2` `dom_rxn` inactive pairs instead of `3`, `11` active with `3` `dom_rxn` active orbitals instead of `2`, `1` virtual; `nelec_act = (7, 4)` at `net_spin = 3`).
- **Why `CAS(11e, 12o)` is excluded (`task-33082`, `task-33087`):** Direct-CI timing (`f2py` / PySCF `fci.direct_spin1`) scales as `0.63 s` for `CAS(9e, 10o)` (`25,200` dets), `4.72 s` for `CAS(11e, 11o)` (`108,900` dets), and `23.34 s` for `CAS(11e, 12o)` (`392,040` dets, ~37× slower than `(9,10)`). A 3-cycle `CAS(11e, 12o)` SCF test (`task-33082`) exceeded `300 s` without finishing and is ruled out on computational cost.

---

## 4. NEB Sheet Guard Specification (`phatpsy/neb.py`)

To prevent silent two-sheet hopping during `CI-NEB`, `neb_search` gains an explicit `seed_mode="forward"` + `sheet_guard` monitor reusing the existing damped QuickMin step machinery:

1. **Forward-sheet seeding (`seed_mode="forward"`):** All interior images are initialized sequentially along the band from the converged forward-sheet reactant orbitals.
2. **Primary sheet monitor (`in_sig >= 0.50`):** At every NEB iteration, compute `in_sig = max |C_inact^T S phi_sig|` (from the Condon–Shortley real-$p$ bonding orbital $\phi_\sigma$ of the reactive pair) on every interior image. Probe bands sit cleanly at `0.08–0.18` (`FWD`) vs `0.69–0.81` (`REV`), so `0.50` separates sheets unambiguously.
3. **Secondary reverse-sheet monitor (`E_rev < E_fwd - 0.05 eV`):** Logged at every iteration by evaluating a reverse-seeded single point at each interior geometry (threshold `0.05 eV` clears the `0.023 eV` near-degeneracy at $R = 3.06\text{ Bohr}$ without false-triggering).
4. **Rollback & stop rule:** On either trigger, log `(iteration, image, reason, in_sig, rev_delta_ev)`, roll back to the last all-images-forward snapshot, clear L-BFGS curvature history, and take a damped QuickMin step. If the guard triggers **three consecutive times at the same image**, stop cleanly, preserve the last forward snapshot and diagnostics in `sheet_guard_report`, and let the gate fail honestly rather than forcing convergence across a snap.

---

## 5. Unchanged Acceptance Gates & Sequencing Discipline

All original Stage 3 gates stand unchanged (`AGENTS.md` §1 & §4):

- **Stage 1 parity gate:** Reproduce `task-33093` `CAS(11e, 11o)` `FWD` at $R = 3.06, 3.15, 3.2509\text{ Bohr}$ (`BO = 0.730 / 0.653 / 0.373`, `in_sig` in `0.10–0.18`, `conv=True`).
- **Stage 2 code/test gate:** `tests/test_neb.py` green (including new sheet-guard test) and `./make_build_test.sh` passing (`0 failed, 0 errors`).
- **Stage 3 minima gate (`task-33209`, PASSED):** Re-optimized `NO_mol_tilted_S3` (`-19627.72966324 Ha`, `0.0000 eV`), `NO_eta2_precursor` (`-19627.81597707 Ha`, `-2.3487 eV`), `N_hollow_O_bridge` (`-19627.79858573 Ha`, `-1.8755 eV`), and `N_bridge_O_hollow` (`-19627.79771207 Ha`, `-1.8517 eV`) all converged with `n_imag = 0`, alongside unrelaxed `NO_mol_C4v_S3` (`-19627.65002517 Ha`, `+2.1671 eV`) on `CAS(11e, 11o)`.
- **Stage 4 TS & property gates:**
  - `TS_diss` (`NO_eta2_precursor -> N_hollow_O_bridge`, ridge waypoint $R_{\text{N}-\text{O}} \approx 3.06\text{ Bohr}$, `max_neb_iters = 55`): **CLOSED AS TWO-SHEET CROSSING (`task-33372`, Outcome A, `81442a4`).** Halted cleanly at NEB iteration 3 by the sheet guard (`maxF = 0.223859 Ha/Bohr`, 3 consecutive triggers at all three interior images: Image 1 `rev_delta_ev = -0.1902 to -0.1843 eV`, Image 2 `rev_delta_ev = -0.9205 to -0.7899 eV`, Image 3 `in_sig = 0.5167 to 0.5261 >= 0.50`). Recorded in `failed_attempts.TS_diss`.
  - `TS_tilt` (`NO_mol_tilted_S3 -> NO_eta2_precursor`, no ridge waypoint, executed under Jack's Dec 1 rulings lifting the `TS_diss`-pass gate for `TS_tilt` only):
    - **Endpoint probes (`task-33511`, `task-33533`):** Direct `(9,10)->(11,11)` seeding on `NO_mol_tilted_S3` landed in the `Ni2(+)/Ni3(-)` mirror-spin local minimum (`-19627.72959611 Ha`, `+6.71e-05 Ha`, invariant from `convergence=1e-6` to `1e-8`). Seeding `NO_mol_tilted_S3` from `(9,10)`-promoted warm orbitals evaluated at the `(9,10)` JSON coordinates reproduced the `(11,11)` JSON `Ni2(-)/Ni3(+)` basin (`-19627.72966323 Ha`, `+6.61e-09 Ha`, `Ni1=+0.9996, Ni2=-1.9645, Ni3=+1.9905, Ni4=+1.0386`, `147` cycles). That `(9,10)`-geometry seeding procedure was used for `dk_react`, while `dk_eta2` used direct seeding (`task-33582` pre-NEB sanity: `|dE_tilted| = 1.35e-10 Ha`, `|dE_eta2| = 2.57e-06 Ha`, `d_eta2 <= 5.5e-6 Ha`).
    - **CI-NEB outcome (`task-33582`, HALTED AT ITER 55):** Ran all `55` iterations on a smooth single sheet with **zero sheet-guard triggers** (`triggers: []`, `stopped_by_guard: false`, `in_sig` in `0.0673–0.0925`, `|rev_delta_ev| <= 0.0010 eV`) and smooth Ni-spin reorganization (`total_active_ni_spin = [2.0594, 2.9582, 3.1010, 3.0795, 3.0602]`), but did not reach `maxF <= 0.003 Ha/Bohr` within `max_neb_iters = 55` (`neb_final_max_force = 0.033904 Ha/Bohr`, minimum `0.03348` at iter 54; final `dE_eV = [-0.0, 0.878, 0.153, -1.397, -2.349]`, peak Image 1 `+0.878 eV` vs tilted / `+3.227 eV` vs η²). Recorded in `failed_attempts.TS_tilt`; P-RFO and `irc_tilt` not run.
  - **Shelved items:** `spin_quenching`, `core_1s_cvs` (`CVS-ΔCASSCF`), `basis_refinements`, `ni2_basis_check`, MECP searches, and Phase 18 Stage 4 (`N2` catalytic network) are **shelved** per Jack's Dec 1 ruling.

!!! important "Shelved Stage 4 & Follow-On Status"
    Both the retired `(9,10)` Stage 4 prompt and `CAS(11e, 11o)` Stage 4 (`N2` network) remain **unlaunched and shelved**. See `data/no_ni100_dissociation/STAGE3_RESTART_OUTCOME.md` for full diagnostics.

```text
Stage 0 (Plan) -> Stage 1 (Parity 3.06/3.15/3.2509) -> Stage 2 (Sheet Guard + tests)
  -> Stage 3 (CAS(11,11) Minima n_imag=0) -> TS_diss (Crossing @ iter 3)
  -> TS_tilt (Single-sheet, 0 guard triggers; halted @ iter 55, maxF=0.033904) -> SHELVED
```
