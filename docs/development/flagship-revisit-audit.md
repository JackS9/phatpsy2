# Flagship Revisit Audit — Post–Super-Cycle, Spectator Library, Entangled Bath, QDPT-SOC, and GCP Worker

!!! info "Audit & Rulings Status"
    - **Audit Mode:** Original audit (§0–§5) and follow-up Q&A (§6) were executed strictly read-only at base commit `8b9c9a6` (`Merge pull request #162 from JackS9/gcp_phatpsy_deploy_pipeline`).
    - **Date:** December 29–30, 2026
    - **Interim Rulings & Follow-On Plan:** See §7 below for Jack's Dec 30, 2026 interim rulings executed in this PR, and `docs/development/tm-flagship-methodology-plan.md` for the staged methodology plan and open rulings `M-R1`–`M-R8`.
    - **MkDocs Nav:** Intentionally excluded from `mkdocs.yml` `nav` per `docs/development/` plans-of-record convention.

---

## §0. Preflight Summary

| Check | Result |
| :--- | :--- |
| `git fetch origin` | Succeeded cleanly (`0` new remote commits). |
| Branch & `HEAD` | `flagship_revisit_audit` at `8b9c9a6` |
| `origin/master` | `8b9c9a6` (`git rev-list --left-right --count HEAD...origin/master` = `0 0`) |
| Working tree | Clean; not based on unmerged work; **no rebase required**. |

---

## §1. Closed Dec 16 `NO/Ni(100)` Obstruction Record (Standing Boundary)

All barrier and transition-state claims on `NO/Ni(100)` (`Ni4/Ni9(100)`, `CAS(11e,11o)`, `SZ/STO-6G`, `net_spin=3`) remain **closed** under the Nov 22 acceptance spec (`docs/development/spin-catalysis-flagship-acceptance-spec.md`, Guardrail 8: *failures are recorded as failures; crossing $\neq$ TS*):

1. **`TS_diss` (`NO_eta2_precursor -> N_hollow_O_bridge`) — Unconverged Electronic Cusp Obstruction:**
   - Bare VB `CAS(11,11)` NEB halted at iteration 3 on `3/3` consecutive `sheet_guard` triggers (`rev_delta_ev = -0.184` to `-0.921 eV`, `in_sig = 0.517–0.526`; `data/no_ni100_dissociation/STAGE3_RESTART_OUTCOME.md`).
   - D4 P1a 6-point 1-hop `OO-MC-PDFT` (`ftPBE`) diagnostic confirmed **Outcome C** (`max |rev_delta_ev| = 3.159 eV`, sign-changing seam, `max in_sig = 0.814`, `max fwd-vs-rev spin jump = 2.88`; `data/diagnostics/ts_diss_diagnostic.json`).
   - Harvey MECP + PR #94 Root-Homing/MINRES/Gauge-BFGS continuation stopped at iteration 25 with `converged: false`, `stop_reason: "cusp_obstruction_reverse_sheet"` (`|E_1 - E_2| = 7.36 mHa`, `tangent_grad_inf = 0.0355 Ha/Bohr` vs. `1e-3` bar; reverse sheet `oo2` hit `energy_increase` on `6/7` continuation steps with `oo2_grad_inf_median = 383.9 Ha/Bohr`; `data/diagnostics/mecp_ts_diss.json`).
   - Follow-on 1D N–O diabatic stretch scan (PR #127) found **7/7 points obstructed** with only an edge sign change at `R = 2.516 Bohr` (`min adiabatic gap = 3.55 mHa` at `2.50 Bohr`; `data/diagnostics/no_ni100_diabatic_stretch_obstructed_edge_sign_change.json`).
2. **`TS_tilt` (`NO_mol_tilted_S3 -> NO_eta2_precursor`) — Dec 16, 2026 Option A Close-Out:**
   - Phase C proved `NO_mol_tilted_S3` is **not a local minimum** under `ftPBE` `MC-PDFT` (monotonically downhill `-0.637 eV` to Image 1).
   - Bare 1-hop `MaskedVB` Baker P-RFO failed after 30 cycles (`max|g| = 1.99e-2` vs. `1.2e-4 Ha/Bohr`; single imaginary mode `-15.80 cm^-1` was `81.5%` lateral COM translation, `Ni2 = -1.954`); IRC was not launched (`data/diagnostics/ts_tilt.json`, `ruling_dec16_option_a`).
3. **What remains intact on `NO/Ni(100)` (Checks 1, 2, 3, 6 only):**
   - N-down favored over O-down on all three cluster sizes (`Ni2`, `Ni5`, `Ni4/Ni9`; `data/no_ni100_dissociation/stage2_adsorption_sites.json`).
   - 1978 Dissertation Table 7 / Brundle XPS anchor: `CVS-ΔCASSCF` N 1s = **`400.771 eV`** for hollow N-down (within `1 eV` of `399.8 eV` UHV XPS), with exact upward O-down (`+7.64 eV` N 1s, `+2.80 eV` O 1s) and coadsorbed O\* (`+4.89 eV` N 1s) shift signs (`data/no_ni100_dissociation/stage2_core_level_shifts.json`).
   - Exothermic dissociation thermodynamics (`-1.876 eV` bare VB `CAS(11,11)`, `n_imag = 0` on all 4 relaxed minima).

---

## §2. Reassessment Against the Five Newly Landed Capabilities (PRs #144–#162)

| Capability (PRs) | What It Solves | Does It Unblock `NO/Ni(100)` `TS_diss` / `TS_tilt`? | Code-Verified Limits & Open Blockers |
| :--- | :--- | :---: | :--- |
| **1. Super-Cycle** (`#147`–`#151`, `phatpsy/super_cycle.py`) | Eliminates frozen atomic-ROHF `3d^10` vs. `3d^8 4s^2` spectator mismatch (`ΔE_super = -28.238 Ha` Bulk Ni `SZ`, `-22.047 Ha` Clean `Ni(100)` `SZ`), restoring `-V/T = 1.9998–2.0004` and spin-resolved Level S1 embedding. | **No.** | `TS_diss` cusp is inside the active `Ni4+NO` manifold, not a spectator mismatch. Worse, two `Spectator Library R9` blockers remain open: `has_analytical_gradient()` returns `False` on spin-resolved or `embedded_state` spectators (`phatpsy/vb_driver.py:2150–2165`), and `OO-MC-PDFT` raises `NotImplementedError` on spin-resolved spectators (`phatpsy/vb_driver.py:5237–5241`). |
| **2. Spectator Library** (`#153`–`#156`, `phatpsy/spectator_library.py`) | Lossless v2 `spin_channels` (eliminating `-28.00 mHa` v1 reload jump), 11 admission gates, `library://` URIs, 3-tier local/GCS+Firestore storage. | **No.** | Bundled `phatpsy/data/spectator_library/catalog.json` currently has `"entries": []` (only 1 v2 state sits in `data/showcase/states/`). Same `R9` gradient and `OO-MC-PDFT` blockers apply to `library://` spectators. |
| **3. Entangled Bath (`oh_6orb`) & Multi-`valence_config` CI** (`#157`–`#160`, `phatpsy/valence_config_ci.py`) | Variational `CAS(20e,12o)` `d^8/d^9/d^10` mixing, smooth Pauli projector (`core_smooth_pauli`), SA-CI for degenerate multiplets, DMET neutrality, `spin_sector_scan`. | **No.** | `entangled_bath="oh_6orb"` explicitly requires `len(active_atoms) == 1` (`phatpsy/vb_driver.py:2536–2542`), and `valence_configs` auto-CAS is pure-Ni only (`phatpsy/vb_driver.py:2512–2516`). `SA-CI` averages only *degenerate* multiplets (`<= 1e-5 Ha`), not non-degenerate crossing sheets (`SA-CASSCF` / `MS-PDFT` is absent). |
| **4. First-Principles `QDPT-SOC`** (`#159`, `phatpsy/qdpt_soc.py`) | Exact 1e + AMFI/SOMF 2e SOC + $\langle\hat{\mathbf{L}}\rangle$ over spin-free CI roots (verified vs. NIST atomic Ni $^3F_{4,3,2}$: `0 / 1197.6 / 2029.6 cm^-1` at `DZ` vs. `0 / 1332.2 / 2216.6 cm^-1` NIST). Unlocks total $\mu_S + \mu_L$ gate and $\Delta M_S = 0, \pm 1$ ISC couplings. | **No.** | `TS_diss` is a **same-spin-sector** (`net_spin=3`) single-state `OO-MC-PDFT` orbital cusp, not an inter-system crossing lacking SOC. `QDPT-SOC` acts on spin-free CI roots of a *common* MO basis; it cannot remove a single-state orbital cusp. |
| **5. GCP Worker** (`#162`, `deploy/gcp/deploy.sh`, `phatpsy/api/worker.py`) | On-demand Cloud Run Job (`4 vCPU / 8 GiB`, `--task-timeout=14400s` = `4.0 hr` at base `8b9c9a6`, `OPENBLAS_NUM_THREADS=1`, `~$0.42/hr`, `$50/mo` hard cap + kill switch at base `8b9c9a6`, zero idle cost) supporting `/api/v1/{vb,opt,scan,freq,calculations}`. | **No** (compute cannot fix an electronic cusp; unlocks `DZ` single points at `~$1.06/pt`). | `/tmp` in Cloud Run Jobs is **RAM-backed tmpfs inside the `8 GiB` memory limit** (critical for `memmap`). Hard `4.0 hr` job cap (at base `8b9c9a6`) prevented single-job multi-sector sweeps or unseeded full-`DZ` super-cycles. No `/api/v1/neb` or `/api/v1/mecp` worker endpoint (later raised/added in §7). |

**Bottom line on `NO/Ni(100)`:** The Dec 16 obstruction stands unchanged. Truly unblocking `NO/Ni(100)` `TS_diss` requires **multi-state `SA-CASSCF` / `MS-PDFT` (`XMS-PDFT`)** (not among the 5 landed capabilities) plus resolving `R9a`/`R9b` for spin-resolved frozen spectators. Reopening `TS_diss` or `TS_tilt` right now would repeat the same cusp wall.

---

## §3. What Flagship Is Defensible Now vs. Experiment & Independent Computation?

Judged strictly against the Nov 22 acceptance criteria (experimental OR independent computational anchor, both preferred; zero circularity; `MC-PDFT`/`OO-MC-PDFT` and `PT2`/`OO-PT2` strictly mutually exclusive under Contract C1 and **never summed**):

| Candidate Flagship | Experimental Anchor(s) | Independent Comp. Oracle(s) | Current Status on `master` (`8b9c9a6`) | Remaining Gap / GCP Cost to Close | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `EO -> AA` Two-Step Diradical Isomerization** (`docs/user/eo_to_aa.md`) | ATcT TN 1.228 $\Delta_r H^\circ(298) = -27.03 \pm 0.10\text{ kcal/mol}$ (PHATPSY `mc_pdft_dzp`: **`-24.18`**, `pt2_dzp`: **`-30.36`**); kinetics `EO -> TS2` $E_a = 57.2\text{ kcal/mol}$ (`mc_pdft_dzp`: **`51.04`**, `oo_cas_dzp`: **`59.04`**, `pt2_dzp`: **`48.91`**) | Same-basis PySCF `CASSCF(4,4)/DZP` (exact `TS2`/`AA` match), `SC-NEVPT2/DZP` (`56.97` vs. `56.21` on `TS1`, `57.36` vs. `55.21` on `TS2`), and `RHF-CCSD(T)/DZP` catastrophic diradical breakdown (`+5.57` / `+117.69`) | **All 5 stationary points verified (`0/1/0/1/0` imag modes, NOONs `[2,1,1,0]`)**; only compromise `C2b` (`DZP` single points on `DZ` geoms + `DZ` Hessians) is pending | Full `DZP` re-opt + central Hessians across 5 points (`61` AOs, `36` dets) via existing GCP `/api/v1/opt` + `/api/v1/freq`: **`~2–4 worker-hr` (`~$0.85–$1.70` est. prior to §7 live run)** | **DEFENSIBLE NOW — Strongest Primary Reaction-Pathway Flagship** (executed in §7). |
| **2. `NO/Ni(100)` — Rescoped Chemisorption & 1978 Table 7 XPS Only** *(no barriers / no TS)* | Brundle / UHV XPS N 1s `399.8 eV` (PHATPSY `CVS-ΔCASSCF`: **`400.771 eV`**); Table 7 O-down (`+7.64 eV`) & O\* coads (`+4.89 eV`) shift signs | Same-basis Target 1 CAS parity; 1978 Dissertation Table 7 historical comparison; Mahata `Ni85` / Gajdos context | Checks **1, 2, 3, 6 PASS**; Checks **4, 5 CLOSED (obstructed)**. Uses frozen atomic-ROHF spectators at `SZ` | Optional: lossless v2 clean-slab-seeded `SZ` + `DZ` `memmap` stationary-point `MC-PDFT` vs. `PT2` (C1) single points on GCP (`4` minima × `~2.5 hr` = `~10 hr`, **`~$4.20`**) | **DEFENSIBLE AS SCOPED CHEMISORPTION / XPS SHOWCASE ONLY** — never as a dissociation barrier flagship until `SA-CASSCF`/`MS-PDFT` exists. |
| **3. Bulk FCC Ni Emergent Magnetism (`Ni1/Ni12` `oh_6orb` + `QDPT-SOC`)** (`docs/user/bulk_ni.md`) | Fixed total saturation moment **`0.61 ± 0.01 μ_B/atom`** (spin `+0.656`, orbital `+0.055`, cond `-0.105`); NIST atomic Ni $^3F_{4,3,2}$ (`0 / 1332.2 / 2216.6 cm^-1`) | PySCF `Ni2` `CAS(20e,12o)` exact oracle (`<= 1e-8 Ha`, `<= 1e-6 μ_B`); `DZ` L-BOVB radial breathing (`-1.827 eV`) | Atomic `QDPT-SOC` oracle **passes** (`0 / 1197.6 / 2029.6 cm^-1` at `DZ`). **Critical honest gap:** `SZ` `oh_6orb` stays `100% d^8 s^2` ($\mu_{\text{tot}} = 2.737\,\mu_B$, off by `+2.127 μ_B`) because `SZ` `d^9 s^1 - d^8 s^2` promotion is `+20.89 eV` and `MaskedVB` has `0` virtual valence AOs (`iterations: 0`)! | Run **`DZ_mixed` stretch rung** on GCP (`~$1.05–$2.30`, §4 below) or land **`R4-B`** (§6.4) for full matched `DZ`. **Do not pre-promise a `0.61` pass** (even `DZ` bare VB promotion is `+3.16 eV`, `+1.33 eV` with breathing) | **DEFENSIBLE AS METHODOLOGY / MAGNETISM BENCHMARK** (exercises all 5 new capabilities honestly), **not** as a pre-guaranteed `0.61 μ_B` hit. |
| **4. `CO/Ni(100)` Clean-Slab-Seeded Chemisorption & Blyholder** (`docs/user/co_ni100.md`) | Schema 2.0 verified: SCAC $q_{\text{diff}}(\theta\to 0) = -29.6 \pm 0.7\text{ kcal/mol}$, LEED $d(\text{Ni–C})=3.307 \pm 0.095$, $d(\text{C–O})=2.173 \pm 0.095\text{ Bohr}$, singleton $\nu_{\text{CO}} = 2020 \pm 10\text{ cm}^{-1}$ ($\Delta\nu = -123$), atop+bridge coexistence | Same-basis `OO-CAS` localization pricing; Blyholder `r0 -> r1 -> r2` variational CT (`99.6–99.98%` $\pi$-backbonding) | Clean-seeded `SZ` bare VB is unbound (`+69.5` to `+90.7 kcal/mol`), `SZ` `MC-PDFT` overbinds hollow (`-78.4` vs. `+84.0` top), all 9 `SZP_mixed` rungs hit `max_cycles_reached`, and `DZP_mixed`/`SZ` basis asymmetry skewed `CO/Ni1/Ni8` `MC-PDFT` (`+128.1 kcal/mol`) | Matched-`DZ` clean-slab-seeded single points (`top`/`bridge`/`hollow` + clean slab = `4` jobs × `~2.5 hr`, **`~$4.20`** on GCP) + fixing `R9a` (spin-resolved frozen analytical gradients) for clean-seeded geometry opt | **PROMISING SURFACE CO-FLAGSHIP AFTER MATCHED-`DZ` CHECK** — not defensible on current `SZ`/`SZP_mixed` energies alone. |
| **5. `Ag`-Catalyzed Ethylene Epoxidation (System 9)** | EO selectivity (`~50%`/`~90%`), AA-vs-EO `~0.4 eV` OMC branching, hard EO-desorption race | Gas-phase `EO -> AA` spine (done); published DFT/MKM | **Unbuilt greenfield:** zero `Ag_n` decks/builders; `Ag` ($Z=47$) has `24` AOs (`SZ`) / `48` AOs (`DZ`) $\to$ `Ag4/Ag9+C2H4+O2` is `336` AOs (`SZ`), `452` (`DZ_mixed`, `2.98 GB` active `s8`), `668` (`DZ`, `381 GB` `s4`); odd-Z `Ag` disables `has_analytical_gradient` (`phatpsy/vb_driver.py:2161`) and creates spurious `48e` $\mathrm{Ag}^-$ in `_frozen_env_from_atom` | Requires Track B-2 pivoted Cholesky `CD-ERI`, odd-Z/spin-resolved spectator gradients (`R9a`), `Ag_n` cluster design note, and `O2`/OMC/desorption campaign | **DEFERRED (Not Defensible Yet)** — highest engineering risk; keep strictly sequenced after Track B-2 + `R9a`. |

**Strategic Takeaway:** No single transition-metal reaction-barrier flagship is defensible *today*. What **is** cleanly defensible — and actually showcases PHATPSY 2.0's unique strengths without a single unverified claim — is a **two-pillar flagship portfolio**:

- **Pillar 1 (Reaction Pathway — Ready Now + GCP close-out):** **`EO -> AA`** two-step diradical isomerization with full `DZP` re-optimization & Hessians on GCP (closing `C2b`), anchored to verified ATcT thermodynamics, thermal kinetics, PySCF `CASSCF`/`SC-NEVPT2`, and `RHF-CCSD(T)` breakdown.
- **Pillar 2 (Embedded TM Surfaces & Magnetism — Bounded GCP Verification Sprint):**
  - **2a (Bulk Ni Magnetism):** Run the **`DZ_mixed` `oh_6orb` + `QDPT-SOC` stretch rung** (or full matched `DZ` via `R4-B`) on GCP (honest anti-circular test vs. `0.61 ± 0.01 μ_B` + NIST Ni $^3F$ oracle; exercises super-cycle, library, entangled bath, `QDPT-SOC`, and GCP worker).
  - **2b (Chemisorption & XPS):** Pair **rescoped `NO/Ni(100)` Chemisorption + 1978 Table 7 XPS** (explicitly keeping Dec 16 `TS_diss`/`TS_tilt` closed) with a **matched-`DZ` clean-slab-seeded `CO/Ni4/Ni9` check** (and populate bundled `phatpsy/data/spectator_library/catalog.json` with lossless v2 bulk/surface Ni states).

---

## §4. `DZ_mixed` Stretch Rung Cost & Feasibility on GCP (`phatpsy-worker`)

Grounded directly in `deploy/gcp/deploy.sh` (at base `8b9c9a6`: `4 vCPU / 8 GiB`, `--task-timeout=14400s` = `4.0 hr`, `OPENBLAS_NUM_THREADS=1`, `PHATPSY_MAX_CONCURRENT_JOBS=2`, `~$0.42/hr`, `$50/mo` hard cap), `data/showcase/bulk_ni_showcase.json`, and `data/diagnostics/track_b_out_of_core.json`:

### 4.1 Exact Dimensions & Critical Physics/Compute Differences vs. `SZ`

| Metric | `SZ` `oh_6orb` (Measured) | **`DZ_mixed` `oh_6orb`** (`DZ` `Ni1` / `SZ` `Ni12`) | Full Matched `DZ` `oh_6orb` (`DZ` all 13 Ni) |
| :--- | :---: | :---: | :---: |
| `nao_act` (bare `Ni1`) / `nao_eff` (`+6` bath) | `15` / `21` | **`30` / `36`** | `30` / `36` |
| `nao_full` (`Ni1/Ni12`) | `195` | **`210`** *(smaller than `DZP_mixed` `213`)* | `390` |
| Active `CAS(20e,12o)` dets (`2S_z = 0 / 2 / 4`) | `4,356 / 2,640 / 495` | **`4,356 / 2,640 / 495`** *(identical)* | `4,356 / 2,640 / 495` |
| Active `eri_eff_s8` | `0.21 MB` | **`1.78 MB`** (in-memory) | `1.78 MB` (in-memory) |
| Full `s4` ERI (if dense) / Peak RAM + tmpfs | `2.79 GB` / `< 1.5 GiB` | **`3.74 GB` / `~2.5–3.5 GiB`** (`<= 8 GiB` safe) | `44.35 GB` / `~5.5 GiB` (`memmap`, tight on `8 GiB` RAM+tmpfs) |
| Virtual valence AOs on `Ni1` (`nao_act - 9 core - 6 act`) | **`0`** (`MaskedVB` ran `0` OO iters!) | **`15`** (real `10–30` Riemannian OO iters/solve!) | `15` (`10–30` OO iters/solve) |
| Super-cycle basis transfer | Exact (`min_ov = 1.0`) | **`super_cycle_basis_mismatch="project"`** (`30 -> 15` SVD; same `s,p,d` shells, unlike `SZP_mixed` dropping `4p`; must log `min_projection_overlap` vs. Gate 6 `0.90` bar) | Exact (`min_ov = 1.0`; passes Gate 6 cleanly) |

### 4.2 Wall-Time, Timeout Risk, and GCP Dollar Budget

1. **Why `DZ_mixed` was recommended split by spin sector (`2S_z = 0, 2, 4`) on Cloud Run (`4 hr` cap at base `8b9c9a6`):**
   - At `SZ`, `Ni1` had `0` virtual valence AOs (`iterations: 0`), so single-sector `2S_z=4` + `QDPT-SOC` took `80.2 s` and the 3-sector `spin_sector_scan=[0, 2, 4]` took `721.3 s` (`2S_z=0, 2` hit `max_super_cycles=20`).
   - At `DZ_mixed`, unlocking `15` virtual valence AOs triggers genuine orbital optimization (`Ni2` `DZ` jumped `16.3×` over `SZ`: `7.6 s -> 124.2 s` for `19` OO iters) inside every DMET `mu_bath` bisection and outer super-cycle.
   - Running all 3 sectors in **one** sequential `/api/v1/vb` job (`~2.5–5.5 hr` on single-threaded Cloud Run vCPU) risked hitting the **`14,400 s` (`4.0 hr`) `--task-timeout`** and losing all progress.
   - Splitting into **3 independent `/api/v1/vb` jobs** (one per `2S_z ∈ {0, 2, 4}`, `2` concurrent under `PHATPSY_MAX_CONCURRENT_JOBS=2`), followed by `1` post-VB unrelaxed spin-resolved `MC-PDFT` (`ftPBE`, grid 4, `s1`, Contract C1) job and `1` `QDPT-SOC` (`qdpt_somf`) job on the winning `2S_z*` keeps every job cleanly within **`0.3–2.5 hr`** (`< 4.0 hr` timeout) and **`~2.5–3.5 GiB`** RAM+tmpfs (`< 8 GiB` limit).
2. **Pre-Run GCP Cost Estimate (`$0.42/hr` on `phatpsy-worker`, `4 vCPU / 8 GiB`, vs. `$50/mo` cap at base `8b9c9a6`):**

| GCP Compute Package | Jobs | Est. Wall / Job | Est. Total Worker-Hr | Est. GCP Cost | % of `$50/mo` Cap | Fits `4 hr` / `8 GiB`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bulk Ni `DZ_mixed` stretch rung** (`2S_z = 0, 2, 4` split + `MC-PDFT` + `QDPT-SOC`) | `5` | `0.3–2.5 hr` | `2.5–5.5 hr` | **`$1.05–$2.30`** | `2.1–4.6%` | **Yes** (when split by `2S_z`) |
| **Bulk Ni full matched `DZ`** (cold 15-cyc super-cycle; `phatpsy/vb_driver.py:4117` re-streams `390`-AO `L^{\otimes 4}` every cycle!) | `1`/sector | `~13–15 hr` | `~40 hr` | `~$16.80` | `33.6%` | **NO — exceeds `4 hr` timeout** unless library-seeded to `2–3` cyc (`~2.5–3.5 hr`, `~$1.10–$1.50`/sector) or cached via `R4-B` (§6.4) |
| **`EO -> AA` `DZP` full re-opt + central Hessians (`C2b` close-out)** | `10` | `0.2–0.6 hr` | `2.0–4.0 hr` | **`$0.85–$1.70`** | `1.7–3.4%` | **Yes** (existing `/api/v1/opt` + `/api/v1/freq`; actual live run in §7 was `15.08 hr` / `$6.30` including `TS1` retries) |
| **`CO/Ni4/Ni9` matched-`DZ` clean-slab-seeded single points** (`clean` + `top`/`bridge`/`hollow`, `MC-PDFT` & `PT2` C1-separated) | `4` | `~2.5 hr` | `~10 hr` | **`~$4.20`** | `8.4%` | **Yes** (`~5.5 GiB` RAM+tmpfs, `< 4 hr` if `ab_ints` once) |
| **`NO/Ni4/Ni9` rescoped `DZ` single points** (`4` Stage 3 minima, `MC-PDFT` & `PT2` C1-separated; no TS/barriers) | `4` | `~2.5 hr` | `~10 hr` | **`~$4.20`** | `8.4%` | **Yes** (`data/diagnostics/track_b_out_of_core.json` measured `2.53 hr`, `5.54 GiB`) |
| **Combined Recommended Sprint (`EO->AA` + Bulk Ni `DZ_mixed` + `CO/Ni` matched-`DZ`)** | `19` | `<= 2.5 hr` | `~14.5–19.5 hr` | **`~$6.10–$8.20`** | **`12–16%`** | **Yes** (comfortably inside `$50/mo` cap) |

3. **Important Cloud Run `phatpsy/api/worker.py` operational detail (at base `8b9c9a6`):** `phatpsy-worker` pinned `OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1` while billing for `4 vCPU` (`deploy/gcp/deploy.sh:190,194`). That matches CI determinism (`AGENTS.md` §4.6) and avoids BLAS oversubscription; enabling `fci_n_threads=4` (OpenMP inside `fci_apply_h_act_sym`, verified thread-invariant to `0.0 Ha` in `data/diagnostics/track_a_ci_speedup.json`) on `CAS(11,11)` jobs cuts FCI wall time `~2×` at zero extra hourly rate if `OMP_NUM_THREADS` is explicitly recorded in `where_ran`.

---

## §5. Original Rulings Proposed (`R1`–`R10`) — Accept-All vs. Walk

All recommended defaults (**Option A**) strictly uphold the Dec 16 obstruction closure, Anti-Circularity (`AGENTS.md` §1.5–§1.6), Contract C1 (`MC-PDFT`/`OO-MC-PDFT` never summed with `PT2`/`OO-PT2`), and the GCP budget cap.

| ID | Topic | Options | Recommended |
| :--- | :--- | :--- | :---: |
| **R1** | **Status of `NO/Ni(100)` `TS_diss` & `TS_tilt` (Dec 16 obstruction)** | **A:** Keep Dec 16 closure in force (no barrier/TS claims, crossing $\neq$ TS); gate any future reopening strictly on landing `SA-CASSCF` / `MS-PDFT` (`XMS-PDFT`). **B:** Attempt another single-state MECP/NEB retry with clean-slab spectators. | **Option A** |
| **R2** | **Defensible Flagship Portfolio (JOSS & Methods Paper)** | **A:** Adopt a **two-pillar flagship portfolio**: (1) **`EO -> AA`** (primary reaction-pathway flagship, closing `C2b` on GCP) + (2) **Embedded TM Surface & Magnetism** (`NO/Ni(100)` rescoped chemisorption + 1978 Table 7 XPS + Bulk Ni `oh_6orb`/`QDPT-SOC` + `CO/Ni(100)` matched-`DZ` Blyholder). **B:** Promote `EO -> AA` alone and drop TM surfaces from flagship status. **C:** Hold all flagship claims until `SA-CASSCF`/`MS-PDFT` unblocks `NO/Ni(100)` barriers. | **Option A** |
| **R3** | **`EO -> AA` `C2b` Close-Out on GCP** | **A:** Run full `DZP/STO-6G` re-optimization + central Hessians across all 5 stationary points on `phatpsy-worker`, approve the remaining non-`C2b` compromises, and elevate `EO -> AA` to finalized flagship status. **B:** Leave `C2b` pending on `DZ` geometries. | **Option A** |
| **R4** | **Bulk Ni `DZ_mixed` Stretch Rung on GCP (`~$1.05–$2.30`)** | **A:** Run `DZ_mixed` (`DZ` active `Ni1` / `SZ` spectators, `oh_6orb`, `super_cycle_basis_mismatch="project"`) split into separate `2S_z ∈ {0, 2, 4}` Cloud Run jobs (`< 4 hr` each) + C1-separated post-VB `MC-PDFT` (`ftPBE`, grid 4) + `QDPT-SOC` on `2S_z*`; report `min_projection_overlap` and emergent $\mu$ honestly against `0.61 ± 0.01 μ_B` with zero tuning. **B:** Skip `DZ_mixed` and invest first in refactoring `embed_from_full_integrals` + library seeding for full matched `DZ` (`390` AOs). **C:** Leave `DZ_mixed` deferred. | **Option A** |
| **R5** | **Full Matched `DZ` Super-Cycle (`390` AOs) Policy** | **A:** Do **not** run cold 15-cycle full-`DZ` super-cycles on `phatpsy-worker` (hits `4 hr` timeout at `~13–15 hr`); gate full matched `DZ` on either `DZ_mixed`-seeded/library-seeded `2–3` cycle runs OR caching `ab_ints` streaming intermediates across outer cycles. **B:** Raise `--task-timeout` above `4 hr`. | **Option A** |
| **R6** | **`CO/Ni(100)` Matched-`DZ` Clean-Slab Check (`~$4.20`)** | **A:** Run matched-`DZ` (`410` AOs, `memmap`) clean-slab-seeded single points (`clean`, `top`, `bridge`, `hollow`; C1-separated `MC-PDFT` vs. `PT2`) on GCP to test whether removing `SZ`/`DZP_mixed` basis asymmetry resolves site ordering and $E_{\text{ads}}$ before deciding whether to promote `CO/Ni(100)` to co-flagship. **B:** Keep `CO/Ni(100)` at `SZ`/`SZP_mixed` showcase tier only. | **Option A** |
| **R7** | **Bundled Spectator Library Population & `R9` Follow-Ons** | **A:** Populate bundled `phatpsy/data/spectator_library/catalog.json` with lossless v2 converged Bulk Ni (`SZ`) and Clean `Ni(100)` (`SZ`) states (retiring the v1 `data/showcase/states/` mismatch), and schedule `Spectator Library R9a` (analytical gradients on spin-resolved frozen spectators) ahead of any clean-slab-seeded surface geometry optimization; keep `R9b` (spin-resolved `OO-MC-PDFT`) separate. **B:** Defer `catalog.json` population and `R9a` until after GCP sprint. | **Option A** |
| **R8** | **`NO/Ni(100)` Rescoped `DZ` Single-Point Check (`~$4.20`)** | **A:** Optional second wave (after `R3`, `R4`, `R6` land and are reviewed): run `DZ` `memmap` single points on the 4 converged Stage 3 minima (`MC-PDFT` vs. `PT2`, C1-separated) to add honest basis dependence to the rescoped Chemisorption/XPS showcase (zero barrier claims). **B:** Skip `NO/Ni` `DZ` single points completely until `MS-PDFT` exists. | **Option A** |
| **R9** | **`Ag`-Catalyzed Ethylene Epoxidation (System 9) Sequencing** | **A:** Keep System 9 **strictly deferred** until Track B-2 (auxiliary-free pivoted Cholesky `CD-ERI`) and odd-Z / spin-resolved spectator gradients (`R9a`) land (`Ag4/Ag9+C2H4+O2` is `336` AOs at `SZ`, `668` at `DZ`). **B:** Start an `Ag_n` cluster design note in parallel now (docs only, zero compute). | **Option A** |
| **R10** | **Dynamic Correlation & Anti-Circularity Contract (All Flagship Runs)** | **A:** Enforce Contract C1 across every GCP flagship run (`MC-PDFT`/`OO-MC-PDFT` and `PT2`/`OO-PT2` reported side-by-side, **never summed**; `mask_hops=1` + `OO-PT2` forbidden), record `where_ran` + `stop_reason` + `grad_norm` on every rung, and prohibit any parameter tuning or stored constant offsets against experimental anchors. *(No weakens permitted.)* | **Option A** |

---

## §6. Follow-Up Questions & Code-Verified Answers (Dec 30, 2026)

Jack asked four follow-up questions before ruling:

> "A couple of questions first: What if the GCP timeout was 12-16 hours and the cap was `$100`? Is single-thread constraint necessary? What is an estimate of the effort for implementing SA-CASSCF and/or MS-PDFT? What is an estimate for implementing R4-B?"

### 6.1 What if the GCP `--task-timeout` were `12–16 hr` and the cap were `$100/mo`?

**Platform & config:** Cloud Run Jobs natively supports `--task-timeout` up to **`168h` (7 days)**, so changing `14400s` (`4 hr`) $\to$ `43200s–57600s` (`12–16 hr`) and `MONTHLY_BUDGET_USD=50` $\to$ `100` is a 2-line change in `deploy/gcp/deploy.sh:15` and `deploy/gcp/deploy.sh:192` (plus `PHATPSY_MAX_JOB_WALL_S` in `phatpsy/api/config.py:177`). At `~$0.42/hr` (`4 vCPU / 8 GiB`), `$100/mo` buys **`~238 worker-hours/month`** (or `~119 hr/mo` if bumped to `8 vCPU / 16 GiB` at `~$0.84/hr`).

- **What it unlocks:**
  1. Single-job `DZ_mixed` `spin_sector_scan=[0, 2, 4]` (`~2.5–5.5 hr`) without splitting sectors.
  2. Cold 15-cycle full matched `DZ` (`390` AOs) `Ni1/Ni12` `oh_6orb` super-cycles fit inside `16 hr` (`~13–15 hr`, `~$5.50–$6.30`/sector — though `R4-B` below cuts this by `~5–8×` anyway).
  3. Comfortable headroom for the entire flagship sprint (`EO -> AA` `DZP` `C2b` + Bulk Ni `DZ`/`DZ_mixed` + `CO/Ni` matched-`DZ` + `NO/Ni` rescoped `DZ` + reruns = `~$12–$20`, `< 20%` of `$100/mo`).
  4. Raising memory to `16 GiB` (optional, `~$0.84/hr`) removes the `8 GiB` RAM+tmpfs pinch on `410`-AO `DZ` `memmap` runs (`5.54 GiB` combined RSS+tmpfs measured in `data/diagnostics/track_b_out_of_core.json`).
- **What it STILL does NOT unlock:**
  - Does **not** unblock `NO/Ni(100)` `TS_diss` / `TS_tilt` (single-state electronic cusp, not a timeout).
  - Does **not** unlock `Ag4/Ag9` full `DZ` (`668` AOs, `381 GB` `s4`) without Track B-2 `CD-ERI`.
  - **Practical caveat:** Because `max-retries=0` and there is no mid-super-cycle GCS checkpointing yet, splitting independent `2S_z` sectors or landing `R4-B` is still safer than risking a late failure on a 15-hour uncached job.

### 6.2 Is the single-thread constraint necessary?

**Short answer: No for GCP production compute; yes only for CI regression pinning and avoiding nested oversubscription.**

Inspecting the actual code paths reveals a nuance in how `deploy/gcp/deploy.sh` used the `4` billed vCPUs:

1. **Where `OPENBLAS_NUM_THREADS=1` IS helpful:** `_pyscf_jk_and_ao2mo_direct_parallel` (`phatpsy/multicenter_integrals.py:1224–1225`) **already spawns `min(os.cpu_count(), 8|12)` Python threads** (`4` threads on Cloud Run's `4 vCPU`) with deterministic canonical reduction order — so `ao2mo`/direct `J/K` already uses all 4 vCPUs, and keeping `OPENBLAS_NUM_THREADS=1` inside that pool prevents `4 × 4 = 16` thread oversubscription.
2. **Where `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` left 3 of 4 paid vCPUs idle (`deploy/gcp/deploy.sh:194`, `phatpsy/api/worker.py:31–32`):**
   - **Fortran FCI kernel (`fci_apply_h_act_sym`, `fci_n_threads`):** Already OpenMP-parallelized (Track A3) and verified **bit-identical** (`max_abs_diff_vs_1thr = 0.0 Ha` in `data/diagnostics/track_a_ci_speedup.json`) with **`2.0–2.3×` speedup on 4 threads** (`0.070 s -> 0.035 s/sigma` on `CAS(11,11)`). Setting `OMP_NUM_THREADS=4` + `fci_n_threads=4` on Cloud Run cuts FCI wall time in half at **zero extra dollar cost** and **zero numerical drift**.
   - **BLAS `dgemm`/`eigh` (`MaskedVB`, `ao2mo.incore`, PySCF `direct_spin1`/`direct_uhf`, Becke grid):** Allowing `4` BLAS threads outside the `ThreadPoolExecutor` integral loop (e.g., via `threadpoolctl` scoping `blas=1` inside `_pyscf_jk_and_ao2mo_direct_parallel`) gives an additional `~1.5–2.5×` speedup at zero extra hourly cost, with only `~1e-13–1e-11 Ha` reduction-order noise (well below the `1e-6 Ha` cross-BLAS parity tolerance).
3. **Recommended split:** Keep `THREADS=1` in CI (`AGENTS.md` §4.6); on GCP `phatpsy-worker`, enable `OMP_NUM_THREADS=4` (`fci_n_threads=4`) immediately (bit-identical) and optionally scoped BLAS threading, with exact thread counts recorded in `provenance.where_ran` (already wired).

### 6.3 Effort estimate for implementing `SA-CASSCF` and/or `MS-PDFT`

**Starting point:** `phatpsy/localized_vb.py:1185–1280` **already** solves multi-root FCI (`_fci_multi_root`, `_fci_multi_root_spin_split`) and feeds state-averaged 1-/2-RDMs into the exact analytical orbital gradient `G_Xi, G_Xa` for degenerate multiplets (`state_average_degeneracy`), and `phatpsy/mc_pdft.py` already has the full STO-6G Becke grid, `ftPBE`/`tPBE`, Lanczos-MINRES Z-vector, and `fci_apply_h_act_sym`.

| Phase | Scope | Est. Effort (Staged PRs / LOC) | What It Unlocks |
| :--- | :--- | :---: | :--- |
| **Phase A — General Fixed-Weight `SA(N)-MaskedVB` / `SA(N)-CASSCF`** *(energies + OO, no analytic nuclear grad)* | Generalize `state_average_degeneracy` to explicit `state_weights=[w_0, w_1, ...]`, multi-root Ritz warm-start, per-root RDMs/spins/weights, PySCF `state_average_` oracle parity | **`1–2 PRs`** (`~300–500 LOC`, ~2–4 days) | Smooth, cusp-free 2-state `SA(2)-CAS(11,11)` energies and 1D/2D PES scans across `NO/Ni(100)` `TS_diss` and `LiF` |
| **Phase B — Unrelaxed `MS-PDFT` (`CMS-PDFT` or `L-PDFT`) atop `SA-CASSCF`** | **`CMS-PDFT`** (Bao et al. 2020): $N\times N$ intermediate-state rotation maximizing $\sum_I E_J[\rho_I]$ + existing `evaluate_mc_pdft`/`evaluate_mc_pdft_embedded` diagonals + exact `CAS` off-diagonals; **or `L-PDFT`** (Hennefarth et al. 2023): single-grid linearization around state-averaged $(\bar{\rho}, \bar{\Pi})$ | **`2–3 PRs`** (`~600–1,000 LOC`, ~4–7 days) | Smooth dynamic-correlated adiabatic & diabatic crossing curves across `TS_diss` (eliminates single-state `MC-PDFT` crossing artifacts); reuses all existing grid/functional code |
| **Phase C — `SA-CASSCF` Analytical Nuclear Gradients & MECP/NACME (`SA-CPMCSCF` Z-vector)** | Coupled orbital + multi-root CI Z-vector linear system (generalizing PR #94 MINRES Z-vector) wired into `cas_nuclear_gradient_intermediates` | **`2–3 PRs`** (`~800–1,200 LOC`, ~1–2 weeks) | Fast analytical-gradient NEB / Baker P-RFO / MECP / IRC on individual `SA-CASSCF` roots without `12×` FD overhead |
| **Phase D — `MS-PDFT` Analytical Nuclear Gradients** *(optional; `OO-MS-PDFT` usually unneeded once `SA-CASSCF` orbitals are smooth)* | Add `CMS-PDFT` intermediate-state Lagrange multipliers (or `L-PDFT` on-top derivative couplings) into the `SA-CPMCSCF` Z-vector | **`2–3 PRs`** (`~900–1,400 LOC`, ~1–2 weeks) | Direct `MS-PDFT` saddle & MECP optimization without composite `MS-PDFT // SA-CASSCF` |

- **Total to reopen `NO/Ni(100)` `TS_diss` honestly:**
  - *Smooth diagnostic / crossing-curve check only:* **Phases A + B = `3–5 PRs` (~1–2 weeks)**.
  - *Full verified saddle/MECP + IRC (`MS-PDFT // SA-CASSCF` composite):* **Phases A + B + C = `5–8 PRs` (~3–5 weeks)** (plus `R9a`, `1–2 PRs`, if using clean-slab-seeded spin-resolved spectators).
  - *Direct `MS-PDFT` saddle/MECP optimization:* **Phases A–D = `7–11 PRs` (~4–7 weeks)**.

### 6.4 Effort estimate for implementing `R4-B` (Full Matched `DZ` `oh_6orb` Super-Cycle)

**High-ROI discovery from reading `phatpsy/embedding.py:725–790` & `phatpsy/vb_driver.py:2905–2936`:** **`R4-B` is much smaller and higher-value than it looked.**

- **Root cause of the `13–15 hr` cold full-`DZ` wall time:** On every outer super-cycle iteration (`phatpsy/vb_driver.py:4117`), `embed_from_full_integrals` recomputes the entire `390 -> 36` 4-index `ao2mo` transformation (`L^{\otimes 4} eri_full`) from scratch via `_pyscf_jk_and_ao2mo_direct_parallel(..., mo_L_py=L_py)`.
- **Why it is completely redundant in `core_smooth_pauli` + `oh_6orb` mode:**
  - `C_env_proj` is strictly the **frozen `[Ar]` core orbitals** (invariant across outer super-cycles).
  - `C_bath` (`build_oh_entangled_bath`) depends strictly on `ab_ints.S` and `_spherical_tm_valence_orbitals` (**also invariant** across outer super-cycles).
  - Therefore **`L = [L_imp, C_bath_orth]` is bit-for-bit identical on cycles `0, 1, ..., 19`**! Only `(D_B_a, D_B_b)` changes between cycles, which requires only direct `(J, K)` (`compute_jk=True, mo_L_py=None` — **`~15–40 s` on `390` AOs** instead of `~25–45 min` for `ao2mo`).
  - *(Bonus bug spotted in `phatpsy/embedding.py:758` — initially cited as line 735 in chat: when `eff_eri_mode == "memmap"` and `n_bath > 0`, `MemmapERIStore(n_A, ...)` should use `n_eff`.)*
- **Exact implementation scope & effort:**
  1. **Cache `(L -> eri_eff / eri_eff_s8 / eri_store)` on `pyscf_ctx` inside `embed_from_full_integrals`:** Check `||L - L_cached||_inf <= 1e-13`; on hit, skip `ao2mo` and run only `compute_jk=True, mo_L_py=None`, plus fix `n_A -> n_eff` at `phatpsy/embedding.py:758` (`~60–100 LOC`).
  2. **Cycle-0 library / `SZ -> DZ` SVD seed wiring** (optional; already supported by `symmetry_ops.py` + `library://` URIs): cuts outer cycles from `~15` to `~3–6` (`~40–80 LOC`).
  3. **Parity & regression tests:** Bit-identical `<= 1e-12 Ha` test comparing cached vs. uncached `L^{\otimes 4}` on `Ni1/Ni12` `oh_6orb` super-cycle + `MemmapERIStore(n_eff)` unit test (`~100 LOC`).
  - **Total effort for `R4-B`:** **`1 small PR` (`~200–280 LOC`, ~0.5–1 day of engineering + CI)**.
- **Payoff:** Cuts a full matched `DZ` (`390` AOs, `min_projection_overlap = 1.0`, zero basis-projection loss, passes Spectator Library Gate 6 cleanly) 15-cycle `oh_6orb` super-cycle from **`~13–15 hr` $\to$ `~1.5–3.0 hr` (`~$0.65–$1.25`/sector on GCP)** — eliminating the `DZ -> SZ` basis-projection compromise altogether.

---

## §7. Interim Rulings Executed (Dec 30, 2026)

In response to §5–§6, Jack issued the following interim direction:

> "I’d prefer working on getting the methodology right first to unblock what’s keeping us from completing the TM-based flagship projects. The EO to AA isomerization sounds like it’s ready to go on GCP. So let’s do that, learn what we can about actual GCP costs and timings. Go ahead and raise the timeout to 12 hours and the monthly cap to `$100`. Relax the thread constraint as makes sense (outside CI). Then develop a plan for the work you described above."

### Actions Executed in This PR

1. **GCP Infrastructure & Worker Upgrades (Code + Live Redeploy to `phatpsy2-prod`):**
   - `deploy/gcp/deploy.sh`: Raised `MONTHLY_BUDGET_USD` default `50 -> 100` (updating existing `phatpsy-monthly-cap-*` budget in place so no stale `$50` budget lingers), raised `phatpsy-worker` `--task-timeout=43200s` (`12 hr`), set `OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=4,PHATPSY_FCI_THREADS=4` on Cloud Run worker (keeping `Dockerfile` pinned at `1` for CI/BYO-cloud determinism), and raised `phatpsy-api`/`phatpsy-console` `PHATPSY_MAX_JOB_WALL_S=43200` and `PHATPSY_MAX_CONCURRENT_JOBS=5`.
   - `phatpsy/api/config.py`, `phatpsy/api/jobs.py`, `phatpsy/api/routes_stage2.py`, `phatpsy/api/routes_stage3.py`, `phatpsy/api/worker.py`: Raised default `max_job_wall_s` to `43200`, fixed `/api/v1/freq` to call `compute_vibrations`, added `/api/v1/dimer` (`dimer` + `prfo`) and `/api/v1/neb` worker handlers, propagated `PHATPSY_FCI_THREADS`, and added unit tests in `tests/test_gcp_pr2_auth_storage_worker.py` (preserving exact 30-route OpenAPI surface).
   - Updated `docs/development/gcp-deployment-plan.md` accordingly.
2. **Live GCP `EO -> AA` `DZP/STO-6G` (`C2b` Close-Out) Calibration Campaign:**
   - Executed 36 Cloud Run worker jobs via `tools/run_eo_to_aa_gcp.py`, `tools/run_eo_to_aa_gcp_continue.py`, and `tools/run_eo_to_aa_gcp_wave3.py`; saved full telemetry and scientific results in `data/diagnostics/eo_to_aa_gcp_dzp_run.json`.
   - **`36/36` executions succeeded** (`54,283.12 s` = **`15.08 worker-hr`**, est. **`$6.30`** = `6.3%` of `$100/mo` cap; zero OOMs/timeouts/crashes; Wave 3 batch speedup **`5.3–10.7×`** vs. local serial).
   - **Honest scientific finding:** `EO`, `AA`, `BIRAD`, and `TS2` converged with verified central Hessians (`n_imag = 0 / 0 / 0 / 1`), while `TS1` hit a **two-sheet VB switching seam** (`-1.26 mHa` / `4.8×` force jump between steps 15 and 16) and is explicitly labeled `unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle`.
   - `data/showcase/eo_to_aa_showcase.json` was left untouched pending ruling **`M-R6`**.
3. **Methodology Unblocking Plan (`M1`–`M6` & Rulings `M-R1`–`M-R8`):**
   - Authored `docs/development/tm-flagship-methodology-plan.md` incorporating exact empirical GCP cost/timing calibration (§1), Stages M1 (`R4-B`), M2 (`R9a`), M3 (`SA-CASSCF` Phase A), M4 (`MS-PDFT` Phase B `CMS-PDFT`/`L-PDFT`), M5 (`SA-CPMCSCF` Phase C), and M6 (gated follow-ons), and rulings **`M-R1`–`M-R8`** awaiting external review and Jack's decision.
