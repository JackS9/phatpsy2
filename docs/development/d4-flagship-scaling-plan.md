# D4 Plan of Record: Spin-Catalysis Flagships & Slab Scaling

!!! info "Plan Status"
    - **Status:** Draft — Plan of Record for Jack's Ruling (2026-12-11; design only, no code, no default or schema changes)
    - **Plan PR:** Merged as PR #87 (`c47ed46`, branched off `master` `d62ae43`, post-PR #86); roadmap citations aligned post-PR #88
    - **Governing specifications & rulings:**
      - Spin-catalysis flagship acceptance specification: `docs/development/spin-catalysis-flagship-acceptance-spec.md` (approved by Jack, Nov 22, 2026)
      - System architecture & memory model: `docs/development/architecture.md` §2
      - Dynamic-correlation build plan & reassessment: `docs/development/dynamic-correlation-build-plan.md`, `docs/development/sd-bovb-ppp-reassessment-design-note.md` (PR #79, `e23f6ba`)
      - Roadmap items: `ROADMAP:245` (Out-of-core integral and intermediate storage), plus the unnumbered `ROADMAP.md` items *Per-atom / per-pair threaded parallelism for the localized VB and embedding layers*, *Near-linear pair handling for the localized VB layer*, *Scaling benchmark harness*, and *Flagship demonstration as the adoption driver: NO dissociation on Ni(100) with experimental anchors*
    - **Baseline lock (read-only):** All committed diagnostic datasets (`data/diagnostics/correlation_remainder.json`, `bovb_breathing_leg.json`, `mc_pdft_validation.json`, `oo_mc_pdft_step_b.json`, `oo_mc_pdft_refinement.json`, `pair_domain_pt2_validation.json`, `pair_domain_pt2_stage3c_validation.json`, `pair_domain_pt2_stage3d_guard_scan.json`, `sd_vb_1hop_diagnostic.json`, `mask_hops_validation.json`, `eda_dynamic_correlation.json`) and Phase 18 records (`data/no_ni100_dissociation/*.json`) remain strictly read-only.

!!! note "Governance & Attribution Boundary"
    This document is a **plan of record only** — it builds no code and changes no defaults. Jack's Dec 10–11, 2026 rulings (below) and the Nov 22, 2026 acceptance specification are cited as inputs; the track decomposition, diagnostic decision rules, acceptance bars, and sequencing proposals in §§1–5 are this plan's recommendations for Jack to approve or amend before execution begins.

---

## §0 Settled Context (Dec 10–11, 2026 Rulings & Master State `d62ae43`)

Execution of D4 starts from the settled post-dynamic-correlation state on `master`:

1. **Primary production dynamic-correlation method:** **1-hop OO-MC-PDFT (`mask_hops=1`, `ftPBE` primary, `tPBE` companion)** is the production default for orbital-optimized MC-PDFT runs (PR #83, `d36cd5e`), following the PR #81 diagnostic (`075fd20`) showing `95.3%` of the Target 2 OO-CAS localization price removed on Block (b) at mean valence tail weight `0.115` (`EO -> TS1` barrier gap `+1.27` DZ / `+1.04 kcal/mol` DZP vs OO-CAS).
2. **Wavefunction PT2 companion:** **OO-PT2** stays strictly bond-local (`mask_hops=0`) with `pt2_max_ref_rise_ha=0.05` (PR #76, PR #78, PR #83 pairing conflict guard `ValueError` / HTTP 400). Under Combination Contract C1, MC-PDFT and pair-domain PT2 are distinct opt-in alternatives and are **never summed**.
3. **Closed / parked method tracks:** Full non-orthogonal **SD-BOVB** is falsified/deferred (PR #81); **PPP** (`ROADMAP:243`) is parked for conjugated $\pi$ systems (with its integration contract documented in `docs/development/sd-bovb-ppp-reassessment-design-note.md` §3.1); held options (VBCI, DLPNO-NEVPT2, PNO-CASPT2, DFVB, canonical CASPT2, transcorrelation, DMC, legacy PBE) remain on the table without priority.
4. **Three-target validation discipline (Jack, Dec 10, 2026):**
   - **Target 1 (method development):** Parity against unrelaxed same-basis CAS.
   - **Target 2 (headline localization price):** Signed energy gap against orbital-optimized CAS (`OO-CAS`), reported alongside 1-hop tail weights (`<= 0.15` mean active-tail locality budget).
   - **Target 3 (flagship acceptance check):** External experimental and high-level theoretical anchors (`phatpsy/benchmarks.py` and the Nov 22 acceptance specification).
5. **Analysis & guardrail surface ready:** Energy decomposition (`phatpsy/energy_decomposition.py`, PR #84, `05bab55`) now decomposes corrected total energies for bare VB, OO-PT2 (`E_tot = E_ref_0 + dE_ref + sum dE_IJ^PT2` with Nesbet pairs and singles/doubles), and OO-MC-PDFT strict/1-hop (`E_tot = E_classical + sum_A E_ot,A` with per-atom Becke `e_ot_by_atom`, localization price, tail weights, and `(A)`/`(B)` + explicit `unattributed_remainder_ha`). Auto-CAS determinant guardrails and `vb_orbital_specs` precedence landed in PR #86 (`d62ae43`).

---

## §1 Flagship 1: NO Dissociation on Ni(100) (System 8)

### 1.1 Method Selection & Role of OO-PT2

- **Primary method:** **1-hop OO-MC-PDFT (`ftPBE` primary, `mask_hops=1`, `grid_level=4`, `cache_ao_grid=True`)** on the ferromagnetic `Ni4/Ni9(100)` `exact_backprojected` embedded plaquette (`net_spin = 3`, `CAS(11e, 11o)`, `7α / 4β`, `no_dissociation_cas11_11`). `ftPBE` is variational-like, collapse-free, and directly cuts the `(B)` inter-domain delocalization penalty across the Ni–NO interface without non-variational PT2 overshoot.
- **Role of OO-PT2 (strict `mask_hops=0`, `pt2_max_ref_rise_ha=0.05`):**
  - **Stationary-point & saddle cross-check only — not the path-optimization driver and never summed with MC-PDFT (C1).**
  - Evaluated at the converged stationary points (`NO_mol_tilted_S3`, `NO_eta2_precursor`, `N_hollow_O_bridge`, `N_bridge_O_hollow`, plus the converged `TS_tilt` and `TS_diss`/MECP geometries) to provide: (i) an independent wavefunction-based `(A)`-channel cross-check against `ftPBE` energetics, and (ii) per-pair Nesbet `Ni–NO` vs `Ni–Ni` correlation breakdowns via PR #84 EDA.
  - On `NO_mol_tilted_S3` (SZ), Stage 3d (`pair_domain_pt2_stage3d_guard_scan.json`) measured OO-PT2 (`g = 0.05`) at `+8.46 mHa` vs unrelaxed CAS (`~430 s/iter`, `3038 s` for 7 iters) — practical for 5–6 stationary points, prohibitive for 100+ NEB evaluations.

### 1.2 Basis Strategy (`SZ` Now, `DZ` Gated on Track B)

- **Immediate (`SZ/STO-6G`):** `Ni` 15 STOs, `N` 5 STOs, `O` 5 STOs → `nao_act = 70`, `nao_full = 205`, `108,900` determinants. Matches the entire Phase 18 Stage 2–3 stationary-point record (`data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json`) and all committed slab diagnostics (`PR #80`, `PR #81`, `PR #83`, `PR #84`).
- **Double-zeta (`DZ/STO-6G`, `nao_act = 140`, `nao_full = 410`):** Strictly **gated on Scaling Track B (`ROADMAP:245`)** because the dense `410^4` ERI tensor requires **`226.1 GB`** RAM (`28.3 GB` even in 8-fold symmetric `s8` packing; `docs/development/correlation-remainder-stage4-design-note.md` §3). Once Track B lands, single-point `DZ` 1-hop OO-MC-PDFT (`ftPBE`) energies will be evaluated at the converged `SZ` stationary points and saddle/crossing geometry to report honest basis dependence per `ROADMAP.md` (*Flagship demonstration as the adoption driver: NO dissociation on Ni(100) with experimental anchors*) (without requiring full `DZ` geometry re-optimization unless Track A + Track B make it cheap).

### 1.3 Reaction Path Definition & Existing Stationary Points

The Phase 18 Stage 3 `CAS(11e, 11o)` bare-VB minima (`data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json`, all `n_imag = 0`) define the path backbone:

```text
NO_mol_C4v_S3 (unrelaxed, +2.167 eV)
  -> NO_mol_tilted_S3 (0.000 eV, R_NO = 2.785 Bohr, BO = 0.936)
  -> [TS_tilt: single-sheet, bare-VB peak +0.878 eV, halted @ iter 55 maxF=0.0339]
  -> NO_eta2_precursor (-2.349 eV, R_NO = 2.780 Bohr, BO = 0.886)
  -> [TS_diss: two-sheet crossing @ bare-VB NEB iter 3, R_NO ~ 3.06-3.25 Bohr]
  -> N_hollow_O_bridge (-1.876 eV, R_NO = 3.549 Bohr, BO = 0.245)
     / N_bridge_O_hollow (-1.852 eV, R_NO = 3.939 Bohr, BO = 0.035)
```

### 1.4 `TS_diss` Crossing Return Point: Diagnostic-First & MECP vs. Plain NEB Decision Rule

In the shelved bare-VB `CAS(11e, 11o)` restart (`data/no_ni100_dissociation/STAGE3_RESTART_OUTCOME.md` §4), `TS_diss` (`NO_eta2_precursor -> N_hollow_O_bridge`) triggered the NEB sheet guard three consecutive times at iteration 3: reverse-seeded single points landed `-0.184 to -0.190 eV` lower at Image 1 and `-0.790 to -0.921 eV` lower at Image 2 (`rev_energy` trigger), while Image 3 leaked `NO_sig` into the inactive manifold (`in_sig = 0.517–0.526 >= 0.50`).

**Step 1 — Wavefunction-Occupation Diagnostic (mandatory before any NEB or MECP launch):**
Evaluate forward-seeded (`NO_eta2_precursor`) and reverse-seeded (`N_hollow_O_bridge`) single points under **1-hop OO-MC-PDFT (`ftPBE`)** across 6 fixed geometries: the 3 Probe 3 ridge points (`R(N-O) = 3.0600, 3.1500, 3.2509 Bohr`) plus Images 1, 2, and 3 of `task-33372`. At every point, record:
- Forward vs. reverse energy gap `rev_delta_ev = E_rev - E_fwd`;
- Inactive $\sigma$-overlap `in_sig = max |C_inact^T S phi_sig|`;
- `CAS(11,11)` natural orbital occupations and dominant determinant/structure weights;
- Per-atom Löwdin spin populations (`Ni1..Ni4, N, O`) and active-Ni spin sum;
- 1-hop tail weights (mean/max valence and active) and PR #84 EDA breakdown.

**Step 2 — Explicit MECP vs. Plain NEB Decision Rule:**

| Diagnostic Outcome | Physical Meaning | Action |
| :--- | :--- | :--- |
| **Outcome P (Smooth Single Sheet):** `\|rev_delta_ev\| < 0.05 eV` and `in_sig < 0.50` across all 6 ridge/band points, with continuous per-atom Ni/NO spin populations and smooth `BO(N-O)` decay | 1-hop orbital relaxation + on-top dynamic correlation lifts the bare-VB two-sheet artifact | Run **plain CI-NEB (`sheet_guard` ON, `force_tol = 0.003 Ha/Bohr`) → Baker P-RFO (`<= 1.2e-4 Ha/Bohr`, `n_imag = 1`, N–O stretch mode) → bidirectional IRC** |
| **Outcome C (Genuine Electronic/Spin Crossing):** Two distinct electronic sheets persist with `rev_delta_ev <= -0.05 eV` on one side and `>= +0.05 eV` on the other (crossing seam), accompanied by discontinuous `Ni 3d` spin coupling or `in_sig` / occupation jump | Real diabatic state crossing between molecular $\eta^2$-NO and dissociated `N*+O*` spin manifolds | **Do not force plain NEB across the seam.** Locate the **Minimum Energy Crossing Point (MECP)** via Harvey projected-gradient optimization on the two seeded sheets, verify `\|E_1 - E_2\| <= 1e-4 Ha` and seam-tangent gradient `<= 1e-3 Ha/Bohr`, and report the crossing barrier honestly per Nov 22 Spec Guardrail 8 |

**`TS_tilt` disposition:** `TS_tilt` (`NO_mol_tilted_S3 -> NO_eta2_precursor`) was already proven strictly single-sheet (`0` sheet-guard triggers across 55 bare-VB NEB iterations, `in_sig = 0.067–0.093`, `|rev_delta_ev| <= 0.001 eV`, halting at `maxF = 0.0339 Ha/Bohr`). Once Track A cuts slab gradient cost, converge `TS_tilt` to `<= 0.003 Ha/Bohr` (NEB) → `<= 1.2e-4 Ha/Bohr` (P-RFO, `n_imag = 1`) → IRC.

### 1.5 Acceptance Mapping vs. Nov 22 Spec & External References

| Nov 22 Spec Check (System 8) | Current Status (`master` `d62ae43`) | D4 Completion Requirement |
| :--- | :--- | :--- |
| **1. Site ordering** (hollow N-down lowest) | **Done** (`stage2_adsorption_sites.json`, bare VB SZ/SZP/DZP_NO) | Confirm ordering preserved under 1-hop OO-MC-PDFT (`ftPBE`) on `Ni4/Ni9` SZ |
| **2. Orientation sign** (N-down below O-down, all models) | **Done** (`+1.42` to `+1.96 eV` bare VB) | Confirm sign preserved under 1-hop OO-MC-PDFT (`ftPBE`) |
| **3. Core levels** (`CVS-ΔCASSCF` N 1s within 1 eV of `399.8 eV` XPS; O-down shifts up) | **Done** (`400.771 eV` hollow N-down; `+4.04/+7.64 eV` O-down; `+4.89 eV` coadsorbed O*) | Retain Phase 18 Stage 2 `CVS-ΔCASSCF` record; note method & basis alongside Brundle Table 7 / UHV XPS |
| **4. Verified saddle** (`n_imag = 1`, N–O stretch, `maxF <= 1.2e-4`, `R_NO` elongated) | **Open** (`TS_diss` closed as crossing; `TS_tilt` halted @ iter 55) | Execute §1.4 diagnostic → converge `TS_tilt` saddle + either verified `TS_diss` saddle (Outcome P) or verified MECP crossing (Outcome C, honestly labeled) |
| **5. Connected path** (IRC connects tilted `NO*` ↔ `N*+O*`) | **Open** | Bidirectional IRC from `TS_tilt` and from `TS_diss` (or steepest-descent paths on each sheet from MECP) |
| **6. Energetics** (exothermic dissociation, Ha & eV) | **Done** at bare VB (`-1.876 eV` vs tilted) | Report 1-hop OO-MC-PDFT (`ftPBE`), strict OO-PT2 (`g = 0.05`), and bare VB side-by-side (SZ + DZ single-point post-Track B) |
| **7. Spin fate** (per-atom spins, fate of NO unpaired $e^-$, spin-quenching) | Partial (spins recorded on `TS_tilt` band) | Full per-atom spin profile (`Ni1..Ni4, N, O`), `CAS(11,11)` natural occupations, Mayer BO, and dominant VB structure weights along path |
| **8. Comparison test** (expt + independent comp.) | Partial | Report against (a) Brundle / UHV XPS `399.8 eV` anchor, (b) **Gajdos et al. periodic DFT `Ni(111)` NO dissociation reference** (explicitly noting `(100)` cluster vs `(111)` periodic facet difference), *J. Phys. Chem. C* 2023 & Mahata et al. `Ni85` context, and (c) same-basis unrelaxed-CAS Target 1 parity |

### 1.6 Tail-Weight, EDA, & Wavefunction Reporting Along the Path

Every reported stationary point and path image carries:
- **1-hop tail weights:** mean/max valence and active tail weights (`locality_budget_threshold = 0.15` flag; `NO_mol_tilted_S3` SZ measured valence mean `0.0414`, active mean `0.0076` in PR #84 — well inside budget).
- **PR #84 EDA decomposition:** classical (`V_nn + E_1e + E_J`) vs. on-top XC (`E_ot`), per-atom Becke `e_ot_by_atom` split into active (`Ni4 + NO`) vs. spectator (`Ni9`) subtotals, Target 1/2 localization price, and `(A)/(B)` + `unattributed_remainder_ha`.
- **VB interpretability outputs:** per-atom Löwdin spin populations, `CAS(11,11)` natural occupations, Mayer `BO(N-O)`, and leading VB covalent/ionic/metal-to-ligand charge-transfer weights across the N–O bond stretch.

### 1.7 Measured Slab Timings & Flagship Wall-Time Budget (`THREADS=1`)

Grounded directly in committed JSON telemetry (`NO_mol_tilted_S3`, `SZ`, `CAS(11,11)`, `108,900` dets, `332,305` grid points):

| Operation | Source Dataset | Measured Wall Time (`THREADS=1`) |
| :--- | :--- | :---: |
| Slab setup (`embed` `238.2 s` + `CAS(9,10)` warm `341.2 s` + `CAS(11,11)` MaskedVB `652.4 s` + PDFT grid `29.8 s`) | `eda_dynamic_correlation.json` (PR #84) | **`1266.5 s` (`21.1 min`)** |
| Option J1 PDFT grid + AO cache setup (`709.9 MB` RAM) | `oo_mc_pdft_refinement.json` (PR #80) | `34.7 s` + `9.5 s` |
| Cold OO-MC-PDFT gradient (cached / uncached) | `oo_mc_pdft_refinement.json` (PR #80) | **`123.2 s` / `127.3 s`** (`98.3` / `96.1 s` CI) |
| Refined strict OO-MC-PDFT optimization (15 iters) | `oo_mc_pdft_refinement.json` (PR #80) | `1208.4 s` (`71.6–73.7 s/iter`) |
| 1-hop OO-MC-PDFT optimization (8 iters / PR #84) | `mask_hops_validation.json` (PR #83) / `eda_dynamic_correlation.json` (PR #84) | **`1800.1 s` (`30.0 min`)** / **`1229.0 s` (`20.5 min`)** |
| OO-PT2 (`g = 0.05`, 7 iters) | `pair_domain_pt2_stage3d_guard_scan.json` (PR #78) | `3038 s` (`~430 s/iter`) |

**Implication for flagship execution (estimates):**
- **6-point `TS_diss` diagnostic + 5 stationary-point single points (11 geometries):** `~11 × 42 min ≈ 7.7 hr` **pre-Track-A** (feasible overnight as a single diagnostic run, especially with `state.py` orbital warm-starting).
- **Full 5-image NEB (3 interior images × 30–50 iters = 90–150 gradient evaluations):** `~60–100 hr` **pre-Track-A** (prohibitive on single-thread `THREADS=1`), dropping to **`~8–15 hr`** once Track A achieves a `>= 4–7×` CI/Davidson speedup (or `~3–5 hr` with opt-in 4-thread OpenMP in Track A3). **Therefore, Track A is a hard prerequisite for full OO-MC-PDFT NEB/MECP optimization on the slab.**

---

## §2 Flagship 2: Ag-Catalyzed Ethylene Epoxidation (System 9)

### 2.1 Sequencing Relative to NO/Ni(100)

**Strictly sequenced after NO/Ni(100) SZ closes and Track B (out-of-core ERI) lands.** Rationale:
1. The gas-phase `EO -> TS1 -> BIRAD -> TS2 -> AA` spine is already signed off at `CAS(4e, 4o)` (`ROADMAP_HISTORY.md`, Phase 17: `ΔE‡ = 55.88 kcal/mol` SZ bare VB; `57.9 kcal/mol` DZP `ftPBE` MC-PDFT; `+1.04 kcal/mol` vs OO-CAS at DZP 1-hop OO-MC-PDFT in PR #81/#83; biradical natural occupations `[1.973, 1.000, 1.000, 0.027]`).
2. The silver surface model (`Ag_n` cluster, triplet `O2` activation, surface oxametallacycle OMC, EO vs. AA branching, EO desorption race) has **not yet been built**. Silver ($Z = 47$) carries significantly more basis functions per atom than nickel ($Z = 28$): an `Ag4/Ag9` cluster will exceed `nao_full = 205` even in minimal/SZ tiers (and far exceed `410` in DZ), making Track B out-of-core ERI (and Track A fast CI) essential before launching Ag surface chemistry.

### 2.2 Acceptance Anchors (Nov 22 Spec, System 9 Checks 1–6)

1. **Gas-phase spine:** Reproduce `EO -> TS1 -> BIRAD -> TS2 -> AA` at the declared level (`CAS(4,4)`, 1-hop OO-MC-PDFT `ftPBE` + strict OO-PT2 cross-check), verified 1st-order saddles, natural occupations, compared against the `53.0 kcal/mol` CCSD(T)/CBS reference (deviations explained by level, never tuned).
2. **OMC branching:** Ring-closure (`→ EO`) and H-transfer (`→ AA`) barriers from the *same* OMC geometry with explicit `valence_config` spins; compare the AA-vs-EO barrier difference against the published `≈ 0.4 eV` (*J. Phys. Chem. C*) anchor.
3. **Hard requirement — EO desorption race:** Compute the EO–Ag desorption energy and the adsorbed `EO -> AA` isomerization barrier from the *same* Ag cluster model; selectivity conclusions (vs. `≈ 50%` unpromoted / `≈ 90%` promoted Ag; *ACS Catal.* 2024 `doi:10.1021/acscatal.4c04521`) must follow strictly from those two numbers.
4. **Spin bookkeeping:** Explicit triplet-`O2` activation pathway on diamagnetic `Ag_n`; spin state reported at every stationary point; spin-forbidden crossing(s) identified explicitly (never smoothed over).
5. **Coverage probe:** 1-O vs. 2-nearby-O cluster comparison (multi-oxygen combustion channel to `CO2`), or explicit recorded deferral with rationale.
6. **Comparison test:** Experimental anchors (selectivity, `≈ 0.4 eV` branching) and independent computational references (CCSD(T)/CBS, published DFT/MKM) reported side by side.

### 2.3 Reusable Infrastructure Carrying Over from NO/Ni(100) & Tracks A–B

- **Active/spectator cluster embedding** (`exact_backprojected` + `embed_polyatomic_in_environment`) with explicit `vb_orbital_specs` guardrail (PR #86).
- **Method & analysis stack:** 1-hop OO-MC-PDFT (`ftPBE`) primary + strict OO-PT2 (`g = 0.05`) stationary-point cross-check + PR #84 EDA + 1-hop tail-weight locality reporting.
- **Spin-crossing protocol:** The §1.4 wavefunction-occupation diagnostic + `sheet_guard` / MECP decision rule transfers directly to the triplet-`O2` → singlet-OMC spin-forbidden step.
- **Scaling stack:** Track A fast CI/Davidson solver + Track B out-of-core ERI + extended `state.py` checkpointing.

---

## §3 Scaling Track A: CI / Davidson Solver

### 3.1 Measured Bottleneck (`data/diagnostics/oo_mc_pdft_refinement.json`, PR #80)

On `NO_mol_tilted_S3` (`SZ`, `CAS(11e, 11o)`, `108,900` dets, `332,305` grid points, `THREADS=1`):

| Component | Cold Grad Uncached (`s` / `%`) | Cold Grad Cached (`s` / `%`) | Full 15-Iter Opt (`s` / `%`) |
| :--- | :---: | :---: | :---: |
| **`cas_ci_s` (Davidson CI)** | **`96.10 s` (`75.5%`)** (`329` $\sigma$) | **`98.32 s` (`79.8%`)** (`329` $\sigma$) | **`758.45 s` (`62.8%`)** (`2374` $\sigma$) |
| **`z_vector_s` (CI Z-vector CG)** | **`13.41 s` (`10.5%`)** (`52` $\sigma$) | **`13.74 s` (`11.2%`)** (`52` $\sigma$) | **`216.08 s` (`17.9%`)** (`1007` $\sigma$) |
| **`grad_ontop_total_s` + `trial_ontop`** | `16.89 s` (`13.3%`) | `10.52 s` (`8.5%`) | `212.11 s` (`17.6%`) |
| `j_build` + `cas_eri` + `rdm12` + `trdm12` + misc | `0.93 s` (`0.7%`) | `0.65 s` (`0.5%`) | `21.81 s` (`1.8%`) |
| **Total** | **`127.33 s` (`100%`)** | **`123.23 s` (`100%`)** | **`1208.45 s` (`100%`)** |

**CI + CI Z-vector account for `86.0%` (uncached) to `90.9%` (cached) of a cold gradient evaluation, and `80.6%` (`974.5 s` of `1208.4 s`) of a full optimization.**

**Code-level root causes verified in `phatpsy/mc_pdft.py` & `src/fci_kernel.f90`:**
1. **Fortran kernel currently bypassed:** `phatpsy/mc_pdft.py:1977` and `:2167` set `use_fci_kern = False` because the unsymmetric Fortran `fci_apply_h_act` (`src/fci_kernel.f90:30–103`, `0.340 s/sigma`) expands all `n2 = 121` orbital pairs and `allocate`/`deallocate`s two `105 MB` temporary arrays `D(n_a, n_b, 121)` and `T(n_a, n_b, 121)` on every call — making it `1.43×` *slower* than the Python/NumPy symmetric-packed CSR `_sigma` (`0.238–0.299 s/sigma`).
2. **Excessive sigma call count:** Cold Davidson takes `329` sigma calls (`~0.295 s/sigma`), and even warm macro-iterations average `~158` CI + `~67` Z-vector = `225` sigma calls per iteration.

### 3.2 Engineering Options & Expected Gains (Estimates)

| Option | Mechanism | Implementation Cost (Est.) | Expected Gain (Est.) | Determinism / Parity |
| :--- | :--- | :--- | :--- | :--- |
| **A1 — Symmetric Fortran `fci_apply_h_act_sym` + persistent workspace** | Pack symmetric pairs `p >= q` (`n_pair = 66` vs `121`, `1.83×` fewer FLOPs, `45%` less RAM); reuse caller-owned workspace (zero per-call `210 MB` malloc/free); cache-blocked `dgemm` + fused CSR scatter in Fortran 2018 | Small (`1 PR`, `~250` LOC Fortran + f2py) | **`3–5×` per sigma call** (`0.29 s → ~0.06–0.09 s` at `THREADS=1`) | Bit-identical to `_sigma` (`<= 1e-12 Ha`) |
| **A2 — Warm-start Ritz recycling + adaptive Davidson/CG tolerance** | Carry top-`k` (`k=4–6`) Ritz vectors across orbital iterations; dynamic CI/Z-vector tol `max(1e-8, 1e-3 * \|\|g\|\|)` during early macro-steps, tightening to `1e-12` at final convergence; active-diagonal preconditioning in Z-vector CG | Small (`1 PR`, `~150` LOC Python) | **`2–4×` fewer sigma calls** on warm OO-MC-PDFT iters (`225 → ~60–100` $\sigma$/iter) | Exact final energy/grad parity (`<= 1e-10 Ha`) |
| **A3 — Opt-in OpenMP inside `fci_apply_h_act_sym`** (`ROADMAP.md`, *Per-atom / per-pair threaded parallelism*) | OpenMP parallel loops over `pq` / `j` blocks with indexed reduction; explicit `n_threads` parameter, `THREADS=1` deterministic serial fallback; portable Homebrew `gfortran` (macOS) + Ubuntu Linux | Small (`0.5 PR`, `~80` LOC Fortran + CMake) | Additional **`2.5–3.5×` on 4 cores** for flagship runs | Thread-count invariant (`<= 1e-12 Ha`) |
| **A4 — String-driven $\alpha\beta$-factored FCI (`H_aa + H_bb + H_ab`)** | Olsen / PySCF `direct_spin1`-style factorization avoiding full `ndet × n_pair` `D`/`T` buffers (`O(n_a n_b)` streaming memory) | High (`1–2 PRs`, `~800` LOC Fortran) | **`5–10×` per sigma** + `~10×` lower peak RAM (unlocks `CAS(11,12)` if ever needed) | Exact (`<= 1e-12 Ha`) |

**Recommended Track A scope:** Implement **A1 + A2** first (`1–2 PRs`, low risk, combined **`4–7×` single-thread speedup** → cold slab grad `123 s → ~25–35 s`, warm OO-MC-PDFT iter `72 s → ~10–18 s`), plus **A3** (opt-in OpenMP) if Jack approves `n_threads > 1` for flagship production runs. Defer **A4** unless `CAS(11,12)` (`392k` dets) becomes necessary.

### 3.3 Track A Acceptance Bar

1. **Numerical parity:** `|E_new - E_old| <= 1e-12 Ha` and `max|g_new - g_old| <= 1e-10 Ha/Bohr` on `NO_mol_tilted_S3` (`CAS(11,11)`); Stage 3c 6/6 oracle-parity gate (`<= 1e-8 Ha`) and all MC-PDFT / PT2 / EDA tests remain green.
2. **Cross-platform parity:** macOS Accelerate and Linux OpenBLAS agree to `<= 1e-9 Ha` under `THREADS=1`.
3. **Zero PySCF in production:** AST guard tests on `phatpsy/mc_pdft.py` and `phatpsy/pair_domain_pt2.py` remain enforced.
4. **Wall-time target (local benchmark harness per `ROADMAP.md`, *Scaling benchmark harness*, never a CI gate):** `NO_mol_tilted_S3` (`SZ`, `CAS(11,11)`, `THREADS=1`) cold cached gradient **`<= 35 s`** (`>= 3.5×` vs. `123.2 s`) and warm OO-MC-PDFT mean iteration **`<= 18 s`** (`>= 4×` vs. `71.6–73.7 s`).

---

## §4 Scaling Track B: Out-of-Core ERI Storage (`ROADMAP:245`)

### 4.1 Tension with `docs/development/architecture.md` §2

`docs/development/architecture.md` §2 deliberately eliminated legacy FORTRAN 66 Units 1–4 scratch files in favor of in-memory allocatable arrays. That decision remains right for small-to-medium systems, but early modernization never envisioned `410`-AO multi-center CASSCF ERIs:

| Cluster / Basis | `nao_act` | `nao_full` | Dense Full ERI (`N^4 × 8 B`) | Packed `s8` Full ERI | Packed `s8` Active `eri_eff_s8` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NO/Ni4/Ni9(100)` **SZ** | `70` | `205` | `14.1 GB` (bypassed via `n_total_ao <= 90` guard) | `1.77 GB` | **`24.7 MB`** |
| `NO/Ni4/Ni9(100)` **DZ** | `140` | `410` | **`226.1 GB`** (infeasible in RAM) | **`28.3 GB`** (exceeds 16 GB RAM) | **`389.7 MB`** (fits in RAM!) |
| `NO/Ni4/Ni9(100)` **DZP** | `154` | `452` | `333.9 GB` | `41.8 GB` | `569.4 MB` |

Currently, `phatpsy/chemisorption.py:1259` (`n_total_ao <= 90`) and `phatpsy/vb_driver.py:2177` (`<= 30`) avoid allocating the dense full ERI tensor by falling back to `pyscf.ao2mo` inside `embed_from_full_integrals` (`phatpsy/embedding.py:408`) — which works for `SZ` (`205` AOs) but still breaks zero-PySCF purity and hits memory/wall limits at `DZ` (`410` AOs).

**Architectural resolution preserving `architecture.md` §2:** Out-of-core storage is **explicitly opt-in or memory-budget-triggered** (`eri_storage="memory" | "memmap" | "cholesky" | "auto"`, with recorded `eri_memory_limit_mb` default, e.g. `2048 MB`, and explicit `scratch_dir` / temp cleanup). Every calculation whose integrals fit inside `eri_memory_limit_mb` remains **100% in-memory with zero scratch files**, preserving `architecture.md` §2 for all standard workflows while transparently unlocking `DZ` Ni and Ag slabs.

### 4.2 Options Weighed Against `architecture.md` §2

| Option | Disk / RAM Footprint (`DZ` `NO/Ni13`, `410` AOs) | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **B1 — NumPy `memmap` (`s8`-packed or shell-blocked) + streaming $L^{\otimes 4}$** | `28.3 GB` disk (`s8` full) or **`~2–4 GB` disk** if quarter-transformed directly on the fly into `390 MB` `eri_eff_s8`; `< 2 GB` RAM | Zero new dependencies; deterministic; **bit-identical** (`<= 1e-12 Ha`) to in-memory; clean temp-file lifecycle | Raw `s8` full storage still $O(N^4)$ on disk (`28 GB` DZ, `42 GB` DZP); direct streaming avoids full disk write |
| **B2 — Chunked HDF5 (`h5py`)** | `~15–28 GB` disk (compressed); `< 2 GB` RAM | Self-describing metadata; portable restart archive | Adds `h5py`/`libhdf5` native dependency not in core `pyproject.toml`; slower random slicing than `memmap`; still $O(N^4)$ |
| **B3 — Pivoted Cholesky (CD-ERI) / Density Fitting (DF)** | `n_aux ≈ 2500` → **`~1.7 GB` total** (`n_aux × 410 × 411 / 2 × 8 B`) in RAM or `memmap`; $O(N^3)$! | Eliminates $O(N^4)$ memory & disk wall; makes $L^{\otimes 4}$ a fast $O(N_{\text{aux}} N_{\text{full}}^2 N_A)$ 2-index transform; **pivoted Cholesky needs zero auxiliary basis set** (anti-circularity compliant!) | Introduces recorded Cholesky threshold $\tau_{\text{CD}}$ (`1e-10` → `<= 1e-8 Ha` parity vs exact); classical DF would require auxiliary basis choice/validation |
| **B4 — Extended `phatpsy/state.py` Checkpointing** | `~400 MB` DZ / `~30 MB` SZ per geometry (`.npz` / `memmap`) | Saves embedded `(S_eff, h_eff, eri_eff_s8)` + converged orbitals + CI vector `c0`; eliminates repeating `238 s` embed + `341 s` `CAS(9,10)` + `652 s` `CAS(11,11)` warm-up on restarts/EDA/PT2 | Orthogonal to B1–B3 — accelerates restarts/workflows, does not by itself compute `410`-AO ERIs |

**Recommended Track B design (proposed default for Jack):**
1. **Stage B-1 (`memmap` + streaming $L^{\otimes 4}$ + `state.py` checkpointing, B1 + B4):** Stream STO-6G shell quartets directly through the first two $L$ contractions into a bounded `memmap` buffer (`<= 2–4 GB` disk, `<= 4 GB` RAM) to assemble the `390 MB` `eri_eff_s8` active tensor without ever materializing `410^4` (`226 GB`), and checkpoint `(S_eff, h_eff, eri_eff_s8, C_opt, c0)` via `phatpsy/state.py`. Exact `<= 1e-12 Ha` parity, zero new dependencies.
2. **Stage B-2 (Optional / Ag-cluster follow-on: Auxiliary-free Pivoted Cholesky CD-ERI, B3):** Triggered if `DZ` Ni13 shell-quartet streaming wall time is still too slow or when `Ag_n` clusters push `nao_full > 500`. Recorded `cd_eri_tol = 1e-10`, zero auxiliary basis sets, zero empirical parameters.

### 4.3 Track B Acceptance Bar

1. **DZ Slab Acceptance Case:** `NO_mol_tilted_S3` in **`DZ/STO-6G` (`nao_full = 410`, `nao_act = 140`, `CAS(11,11)`)** runs end-to-end (embedding → MaskedVB → 1-hop OO-MC-PDFT `ftPBE` → PR #84 EDA) within **`<= 8 GB` peak RSS** on both macOS and Linux.
2. **Identical-Results Gate:** Wherever both in-memory and disk-backed paths fit (`H2O`, `EO`, `TS1` DZ; `NO/Ni4/Ni9` SZ), energies and gradients match to **`<= 1e-12 Ha`** (Stage B-1 `memmap`/streaming) or **`<= 1e-8 Ha`** (Stage B-2 `CD-ERI` at `tau_cd = 1e-10`).
3. **Zero Regression:** Locked 207-entry remainder dataset, all existing unit/API/benchmark tests, and `architecture.md` §2 zero-scratch-file behavior for in-memory runs remain completely untouched.

---

## §5 Sequencing, Dependencies, Decisions for Jack, & Out of Scope

### 5.1 Dependency Graph & Phased Execution

```mermaid
flowchart LR
    D4Plan["D4 Plan Approval (Jack)"] --> Diag["NO/Ni TS_diss Diagnostic (SZ, 6 pts, ~4-6 hr)"]
    D4Plan --> TrackA["Scaling Track A: CI/Davidson (A1+A2, 1-2 PRs)"]
    D4Plan --> TrackB["Scaling Track B: Out-of-Core ERI (B1+B4, 1-2 PRs)"]
    Diag --> Decision["MECP vs Plain NEB Gate"]
    TrackA --> Decision
    Decision --> NiSZ["Flagship 1: NO/Ni(100) SZ (System 8 Checks 1-8)"]
    NiSZ --> NiDZ["NO/Ni(100) DZ Single-Point Verification"]
    TrackB --> NiDZ
    NiDZ --> AgFlag["Flagship 2: Ag Epoxidation (System 9 Checks 1-6)"]
    TrackB --> AgFlag
```

### 5.2 Phase-by-Phase Cost & Wall-Time Summary (Estimates)

| Phase | Deliverable | Est. PRs | Est. Compute (`THREADS=1`) | Prerequisite |
| :--- | :--- | :---: | :---: | :--- |
| **P1a — `TS_diss` Diagnostic** | 6-point forward/reverse 1-hop OO-MC-PDFT ridge scan + MECP vs. NEB ruling | `1` (diagnostic) | `~4–6 hr` | Plan approval |
| **P1b — Scaling Track A (A1+A2)** | Symmetric Fortran `fci_apply_h_act_sym` + persistent workspace + warm-start Ritz recycling (`4–7×` speedup) | `1–2` | `< 1 hr` (benchmarks) | Plan approval (parallel with P1a) |
| **P2a — Flagship 1: NO/Ni(100) SZ** | Converged `TS_tilt`, `TS_diss` (or MECP), IRC, 1-hop OO-MC-PDFT + strict OO-PT2 cross-checks, PR #84 EDA, spin/structure weights, System 8 report | `1–2` | `~10–20 hr` (post-Track A) | P1a + P1b |
| **P2b — Scaling Track B (B1+B4)** | Streaming `memmap` $L^{\otimes 4}$ ERI + `state.py` checkpointing + DZ `NO_mol_tilted_S3` (`410` AOs) acceptance run | `1–2` | `~2–4 hr` | Plan approval (parallel with P2a) |
| **P3a — NO/Ni(100) DZ Basis Check** | Single-point DZ 1-hop OO-MC-PDFT (`ftPBE`) on converged SZ stationary points & saddle/MECP | `1` | `~4–8 hr` (post-Track A+B) | P2a + P2b |
| **P3b — Flagship 2: Ag Epoxidation** | `Ag_n` cluster design note → `O2` activation, OMC branching, EO desorption race (System 9 Checks 1–6) | `2–3` | TBD in Ag design note | P2a + P2b |

### 5.3 Decisions for Jack (Rulings Required Before Execution)

| # | Decision | Proposed Default | Cost / Trade-off of Alternative |
| :---: | :--- | :--- | :--- |
| **R1** | **Scaling Track A scope** | **A1 (symmetric Fortran kernel + workspace) + A2 (warm-start Ritz + adaptive tol)** first; add **A3 (opt-in OpenMP)** if desired for flagship runs; defer **A4** (string-driven FCI) | Skipping A2 leaves `~3×` redundant sigma calls on warm iters; jumping straight to A4 adds `~1–2` extra PRs of Fortran complexity before NO/Ni can move |
| **R2** | **Scaling Track B backend (`ROADMAP:245`)** | **Stage B-1 (`memmap` + streaming $L^{\otimes 4}$ + `state.py` checkpointing)** first (exact `<= 1e-12 Ha`, zero new deps); **Stage B-2 (auxiliary-free pivoted Cholesky CD-ERI)** only if DZ streaming wall time or Ag cluster size demands $O(N^3)$ | Starting with HDF5 adds a native `h5py` dependency; starting with DF introduces auxiliary-basis selection risk; starting with CD-ERI adds `1` PR upfront but immediately unlocks `DZP` Ni and `Ag_n` |
| **R3** | **`TS_diss` crossing rule** | **Wavefunction-occupation diagnostic first (§1.4):** plain NEB if smooth single sheet (Outcome P); **MECP** if physical two-sheet crossing persists (Outcome C) | Skipping the diagnostic risks burning `60+` compute hours on a sheet-hopping NEB; expanding to `CAS(11,12)` (`392k` dets) is `~37×` slower without A4 |
| **R4** | **NO/Ni(100) DZ scope** | **Full path optimization in `SZ`**, followed by **`DZ` single-point basis-dependence verification** on all converged SZ stationary points & saddle/MECP once Track B lands | Waiting for full `DZ` geometry/NEB optimization delays System 8 completion until both Track A and Track B (likely B-2 CD-ERI) are complete |
| **R5** | **Ag Epoxidation sequencing** | **Strictly after NO/Ni(100) SZ + Track B** (with an `Ag_n` cluster design note as its first deliverable) | Starting `Ag_n` cluster design in parallel with P2a is low-cost (docs only), but running Ag calculations before Track B risks hitting the same `nao_full` ERI wall |
| **R6** | **OO-PT2 role on flagships** | **Strict (`mask_hops=0`, `g = 0.05`) stationary-point & saddle cross-check + PR #84 EDA only** (never summed with MC-PDFT under C1) | Driving NEB with OO-PT2 (`~430 s/iter` on slab) is `~6×` slower than refined OO-MC-PDFT and risks non-variational guard stops mid-path |

### 5.4 Explicitly Out of Scope for D4

- **No code, prototypes, or default/schema changes** in this plan PR.
- **Parked spin-catalysis systems:** `RuN4` nitrate reduction and `La`-promoted `Co` ammonia synthesis remain parked until both Systems 8 and 9 are in working order (Nov 22 spec).
- **Deferred / parked correlation methods:** Full non-orthogonal SD-BOVB (falsified, PR #81), PPP $\pi$ model (`ROADMAP:243`, parked), and held options (VBCI, DLPNO-NEVPT2, PNO-CASPT2, DFVB, canonical CASPT2, transcorrelation, DMC).
- **Phase 18 Stage 4 (`N2` catalytic formation network on `Ni(100)`):** Remains shelved until System 8 (`NO` dissociation) closes.
- **Periodic PBC slabs:** PHATPSY 2.0 is a cluster / embedded-plaquette code (Nov 22 spec); periodic boundary conditions are out of scope.
- **True-STO MC-PDFT quadrature evaluation:** Remains a separate follow-on requiring native true-STO wavefunctions (PR #68).
- **CI timing gates:** Per `ROADMAP.md` (*Scaling benchmark harness*), Track A/B wall-time bars are verified on local hardware with recorded settings and are never enforced as flaky CI gates.
