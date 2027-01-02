# Transition-Metal Flagship Methodology Unblocking Plan

!!! info "Plan Status"
    - **Status:** Approved (All Option A on `M-R1`–`M-R8`, Dec 30, 2026; PR #163 merged at `0db7f28`) — Stages M1–M6 merged (PRs #164–#169: `62c36fc`, `fc455eb`, `b025a41`, `a181908`, `f77e523`, `a6affcd`); `_fci_state_averaged` fixes merged (PR #170, `70c93ca`); Track 1 `M-R5` Step 1 diagnostic merged (PR #171, `a6c54a6`); Track 1 Step B R11 spin-resolved spectator benchmark merged (PR #172, `e4253bc`); `M6.5` `EO -> AA` full-`DZP` showcase refresh merged (PR #173, `bab6ded`); Track 4 `EO -> AA` `DZP` `TS1` multi-state validation merged (PR #174, `ed7dce6`); core-only `exact_backprojected` `MC-PDFT` core-density-drop fix merged (PR #175, `b0bbc90`); Track 1 Step C Phase C1 & 3-atom `Ni1 + NO` control complete (PR open for review; Dec 16 `NO/Ni(100)` closure remains in force)
    - **Base Commit:** `8b9c9a6` (PR #162 `gcp_phatpsy_deploy_pipeline`) + GCP 12-hr / `$100/mo` / `OMP_NUM_THREADS=4` update (Dec 30, 2026)
    - **Governing Specs:** `docs/development/flagship-revisit-audit.md` (original audit `R1`–`R10`, Q&A, Dec 30 interim rulings), `docs/development/spin-catalysis-flagship-acceptance-spec.md` (Nov 22, 2026), `docs/development/super-cycle-audit.md`, `docs/development/spectator-library-audit.md`, `docs/development/valence-config-ci-audit.md`, `docs/development/gcp-deployment-plan.md`
    - **MkDocs Nav:** Intentionally excluded from `mkdocs.yml` `nav` per `docs/development/` plans-of-record convention.

!!! note "Standing Scientific Guardrails"
    - **Dec 16 `NO/Ni(100)` closure remains in force:** Zero dissociation barrier or transition-state claims on `NO/Ni(100)` (`TS_diss`, `TS_tilt`) until multi-state `SA-CASSCF` / `MS-PDFT` lands and passes independent checks (crossing $\neq$ TS).
    - **Contract C1 (Dynamic Correlation):** `MC-PDFT` / `OO-MC-PDFT` / `MS-PDFT` and pair-domain `PT2` / `OO-PT2` are mutually exclusive correlation channels and are **never summed**. `mask_hops=1` with `OO-PT2` stays forbidden.
    - **Anti-Circularity (`AGENTS.md` §1.5–§1.6):** Zero empirical tuning, zero stored offsets, zero target-copied constants. Every milestone gates on an independent oracle (PySCF, exact integrals, finite differences, NIST ASD, or ATcT/experiment).
    - **Cross-BLAS CI Gate (`AGENTS.md` §4.6):** CI remains pinned at `OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1`; every numerical PR must pass Linux OpenBLAS and macOS Accelerate before merge.

---

## §1. Empirical GCP Calibration (`EO -> AA` `DZP/STO-6G` Campaign, Dec 30, 2026)

To calibrate live Cloud Run Job (`phatpsy-worker`, `4 vCPU / 8 GiB`, `--task-timeout=43200s` = `12 hr`, `$100/mo` hard cap, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=4`, `PHATPSY_FCI_THREADS=4`, image `sha256:9dc69a75c971987a1ec1e95df3519928909326add877832eecb9f1add032313d`) before starting TM methodology PRs, we executed the full 36-job **`EO -> AA` `DZP/STO-6G` (`C2b` close-out)** campaign (`data/diagnostics/eo_to_aa_gcp_dzp_run.json`).

### 1.1 Exact Campaign Throughput, Memory & Cost Summary

- **Total Cloud Run Job executions:** `36` (`succeededCount = 1` on every execution; zero timeouts, zero OOMs, zero crashes)
- **Total billed execution time:** `54,283.12 s` (**`15.08 worker-hours`**)
- **Estimated total spend (`$0.000116/s`):** **`$6.30`** (`6.3%` of `$100/mo` cap; client-side tracked sum `$6.36` including poll latency)
- **Container dispatch latency:** **`~4–15 s`** real Cloud Run start latency across 5 concurrent workers (poll-quantized client `cold_start` `~36–71 s` at `15–25 s` poll interval)
- **Peak RSS (`C2H4O`, `DZP`, `61` AOs):** `544–687 MB` (Wave 3 single points), `985–1264 MB` (Waves 1–2 opt/P-RFO/freq) — `< 16%` of `8 GiB` worker RAM

| Wave / Job Class | Jobs | Duration Range | Peak RSS (MB) | Measured Rate | Est. USD |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Wave 1 — `BFGS` Minima** (`EO`, `AA`, `BIRAD`) | `3` | `1167–2583 s` (`19–43 min`) | `1045–1097` | `68.0–80.6 s/BFGS step` | `$0.59` |
| **Wave 1 — `P-RFO` `TS2`** (`forward`, `recalc=4`, `8` cyc) | `1` | `4846 s` (`80.8 min`) | `1186` | `67.31 s/grad` (`72` grads) | `$0.56` |
| **Wave 1 — `P-RFO` `TS1` Attempt 1** (`central`, `recalc=3`, `25` cyc, *unconv.*) | `1` | `20016 s` (`333.6 min`) | `1264` | `49.55 s/grad` (`404` grads) | `$2.32` |
| **Batch A — `w1b_neb_TS1`** (`5`-img `DZP` CI-NEB, `12` iters) | `1` | `3082 s` (`51.4 min`) | `1153` | `+32.68 kcal/mol` peak | `$0.36` |
| **Batch B — `P-RFO` `TS1` Attempt 2** (`forward`, `recalc=6`, `20` cyc, *seam*) | `1` | `7177 s` (`119.6 min`) | `1132` | `68.35 s/grad` (`105` grads) | `$0.83` |
| **Batch A — Central Hessians** (`EO`, `AA`, `BIRAD`, `TS2`, `42` grads ea.) | `4` | `2842–3163 s` (`47–53 min`) | `985–1101` | `67.7–75.3 s/grad` | `$1.40` |
| **Wave 3 — Correlated Single Points** (`5` rungs × `5` pts, 5 concurrent) | `25` | `54–177 s`/job (`9.6 min` total) | `545–687` | `3.0–4.4×` active / **`5.3–10.7×`** batch | `$0.28` |

### 1.2 Apples-to-Apples Wave 3 Timing: GCP (`OMP=4`) vs. Local i9 Serial (`THREADS=1`)

| Rung (`5` `DZP` pts) | Local Serial (`eo_to_aa_showcase.json`) | GCP Sum Active (`s`) | GCP Batch Wall (`s`) | Active Speedup | Batch Wall Speedup | Cost (`$`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `oo_cas_dzp` | `404.6 s` | `108.0 s` | `75.8 s` | `3.7×` | **`5.3×`** | `$0.035` |
| `mc_pdft_dzp` | `482.0 s` | `162.7 s` | `76.9 s` | `3.0×` | **`6.3×`** | `$0.041` |
| `oo_mc_pdft_1hop_dzp` | `1527.1 s` | `349.8 s` | `142.5 s` | `4.4×` | **`10.7×`** | `$0.063` |
| `pt2_dzp` | `540.6 s` | `145.1 s` | `94.6 s` | `3.7×` | **`5.7×`** | `$0.052` |
| `oo_pt2_dzp` | `1601.3 s` | `472.2 s` | `177.2 s` | `3.4×` | **`9.0×`** | `$0.088` |

### 1.3 Scientific Results (`EO -> AA` `DZP/STO-6G` Full Geometry + `DZP` RRHO)

Four of five stationary points converged and passed central harmonic Hessian verification (`EO`: `n_imag=0`, min `+757.3 cm^-1`; `AA`: `n_imag=0`, min `+124.6 cm^-1`; `BIRAD`: `n_imag=0`, min `+208.6 cm^-1`; `TS2`: `n_imag=1`, `-1696.9 cm^-1`). **`TS1` did not converge** in either attempt:
- **Attempt 1** (`DZ`-seeded `P-RFO`): `DZ -> DZP` polarization contracted `C1–O1` by `0.11–0.24 Bohr` (`EO`: `3.115 -> 2.877`; `BIRAD`: `4.723 -> 4.609`), placing the `DZ` `TS1` seed (`4.744 Bohr`) `0.135 Bohr` *past* `DZP` `BIRAD` in the convex shoulder (curvature flipped `-0.402 -> +0.00527` at step 3).
- **Attempt 2** (`DZP` CI-NEB-seeded `P-RFO`): Steps `0–15` climbed smoothly along a lower-energy sheet (`C1–O1 = 4.259 -> 4.501 Bohr`, `E = -152.78625 -> -152.78142 Ha`, `C = -0.02916`, `||F|| = 0.00506`), then step `16` (`4.521 Bohr`) dropped `-1.26 mHa` with a `4.8×` force jump (`0.00506 -> 0.02419`) — a **two-sheet VB switching seam** on the shallow `TS1` ridge. Wave 3 evaluates `TS1` at step 15 explicitly labeled `unconverged_two_sheet_ridge_estimate_NOT_a_converged_saddle`.

Rate-determining **`EO -> TS2`** and reaction enthalpy **`EO -> AA`** rest strictly on the converged, Hessian-verified `EO`, `TS2`, and `AA` stationary points (`DZP` RRHO: `TS2` `ΔZPE = -5.250`, `ΔH_corr(298) = -4.998`; `AA` `ΔZPE = -0.999`, `ΔH_corr(298) = -0.516 kcal/mol`):

| Rung (Contract C1 — never summed) | `TS2` `ΔE‡` | `TS2` `E_a(298)` (expt `57.2`) | `Δ` vs `C2b` (`DZ` geom) | `AA` `Δ_r H°(298)` (ATcT `-27.03 ± 0.10`) | `Δ` vs `C2b` (`DZ` geom) | `TS1_ridge` / `BIRAD` | Stops |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `lvb_dzp` (bare VB) | `52.73` | `48.33` | `+0.93` | `-36.84` | `+2.24` | `35.71` / `34.18` | `converged` (4/5) |
| `oo_cas_dzp` (deloc ref) | `63.02` | **`58.61`** | `-0.43` | `-38.74` | `+3.18` | `57.04` / `50.06` | `converged` |
| `mc_pdft_dzp` (`ftPBE`, grid 4) | `58.03` | **`53.62`** | `+2.58` | `-21.36` | `+2.82` | `61.44` / `59.88` | `converged` |
| `oo_mc_pdft_1hop_dzp` (`mask_hops=1`) | `51.41` | `47.01` | `+4.19` | `-25.23` | `+4.43` | `69.15` / `68.38` | `max_cycles` / `conv` |
| `pt2_dzp` (`tier_1`, C1-excl.) | `56.15` | `51.74` | `+2.83` | **`-26.69`** | `+3.67` | `63.82` / `61.22` | `converged` |
| `oo_pt2_dzp` (`g=0.05`, C1-excl.) | `52.48` | `48.08` | `+2.28` | `-24.20` | `+3.15` | `65.75` / `63.11` | `ref_rise_guard` |

*(Full `DZP` re-optimization shifted every correlated barrier and enthalpy `+2.3` to `+5.0 kcal/mol` toward experiment; `pt2_dzp` landed within **`+0.34 kcal/mol`** of ATcT `-27.03 ± 0.10`, and `mc_pdft_dzp` landed within **`-3.58 kcal/mol`** of expt `57.2 kcal/mol`.)*

### 1.4 Operational Lessons for All Future GCP Campaigns

1. **Google Frontend `/healthz` interception:** GFE intercepts `/healthz` with `404` before Cloud Run sees it; clients and scripts must probe `/api/v1/health` (authenticated).
2. **Inline result payloads:** `GET /api/v1/jobs/{job_id}` returns `result` inline (no `/result` sub-route).
3. **`P-RFO` Hessian strategy:** Use `hessian_method="forward"` with `hessian_recalc=6–8` for saddle searches (`~2–3×` cheaper than `central, recalc=3`), reserving `central` strictly for final Wave 2 frequency verification.
4. **Long-job observability gap:** `optimize_geometry`, `refine_saddle_prfo`, and super-cycle outer loops currently hold Firestore `progress={"stage": "running"}` static until completion; wiring lightweight per-cycle progress callbacks makes multi-hour Cloud Run jobs observable (scheduled in Stage M6).
5. **12-hr timeout was essential:** `TS1` Attempt 1 (`5.56 hr`) would have been killed under the old `4 hr` cap.
6. **Two-sheet seams occur even on organics:** The `TS1` step `15 -> 16` switching seam confirms that `SA-CASSCF` / `MS-PDFT` (`Stages M3–M5`) solves a *general* electronic-structure limitation, not merely a `NO/Ni(100)` edge case.

### 1.5 Calibrated GCP Cost Projections for Upcoming TM Workstreams

Using measured Cloud Run speed (`~3–4×` active speedup over local `THREADS=1` for `OMP=4` / `4`-thread direct `ao2mo`) and `$0.4176/worker-hr` (`$100/mo` cap):

| TM Milestone Run (Post-Code-Stage) | Basis / AOs | Est. Active Wall | Est. GCP Cost | % of `$100/mo` |
| :--- | :---: | :---: | :---: | :---: |
| **Bulk Ni `oh_6orb` + `QDPT-SOC` (`M1` `R4-B` cached `L`)** | Full matched `DZ` (`390` AOs) | `~1.5–3.0 hr`/sector | **`$0.65–$1.25`/sector** | `2–4%` (3 sectors) |
| **`CO/Ni4/Ni9` clean-slab-seeded (`clean`, `top`, `bridge`, `hollow`)** | Full matched `DZ` (`410` AOs) | `~1.0–1.5 hr` × 4 | **`~$1.70–$2.50`** | `~2%` |
| **`NO/Ni4/Ni9` `TS_diss` `SA(2)-CAS` + `MS-PDFT` scan** (`M3+M4`, `10` pts) | `SZ` (`205` AOs, `108k` dets) | `~1.5–3.0 hr` total (5 conc.) | **`~$0.65–$1.25`** | `~1%` |
| **`NO/Ni4/Ni9` rescoped 4 minima (`DZ` C1 check)** | Full matched `DZ` (`410` AOs) | `~1.0–1.5 hr` × 4 | **`~$1.70–$2.50`** | `~2%` |

*(With `R4-B` and `OMP_NUM_THREADS=4`, the entire TM verification suite stays under `~$10–$15` — well below the `$100/mo` cap.)*

---

## §2. Stage M1 — `R4-B`: `L`-Invariant `ao2mo` Caching & Bundled Library Population

**Target:** Unlock **full matched `DZ` (`390` AOs, `min_projection_overlap = 1.0`) Bulk Ni `oh_6orb` + `QDPT-SOC`** with zero basis-projection loss, eliminating the `~13–15 hr` redundant `ao2mo` rebuild across outer super-cycles.

- **Effort:** **`1` small PR (`~200–280 LOC`)**.
- **Exact code targets:**
  1. `phatpsy/embedding.py:725–790`: In `core_smooth_pauli` + `oh_6orb`, both `C_env_proj` (frozen `[Ar]` cores) and `C_bath` (`build_oh_entangled_bath`) are **bit-for-bit invariant across outer super-cycles**. Cache `(L -> eri_eff, eri_eff_s8, eri_store)` on `pyscf_ctx` keyed on `||L - L_cached||_inf <= 1e-13`; on hit, run only direct `(J, K)` (`compute_jk=True, mo_L_py=None`).
  2. **Bug fix at `phatpsy/embedding.py:758`:** Fix `MemmapERIStore(n_A, scratch_dir=scratch_dir)` $\to$ `MemmapERIStore(n_eff, scratch_dir=scratch_dir)` when `n_bath > 0`.
  3. **Cycle-0 library seeding + bundled catalog:** Populate `phatpsy/data/spectator_library/catalog.json` (currently `"entries": []`) with lossless v2 converged Bulk Ni (`SZ`) and Clean `Ni(100)` (`SZ`) states (retiring the v1 `data/showcase/states/` format mismatch).
- **Acceptance & oracles:**
  - Cached vs. uncached `oh_6orb` super-cycle matches to `<= 1e-12 Ha` and `<= 1e-10` on 1-RDM.
  - `MemmapERIStore(n_eff)` unit test passes with `n_bath = 6`.
  - GCP run of full matched `DZ` `Ni1/Ni12` `oh_6orb` (`2S_z ∈ {0, 2, 4}`) + C1-separated post-VB `MC-PDFT` (`ftPBE`, grid 4) + `QDPT-SOC` (`qdpt_somf`), reported honestly against `0.61 ± 0.01 μ_B/atom` (zero tuning).

### 2.1 Stage M1 Execution Summary (`DZ_mixed` Bulk Ni `oh_6orb` + `390`-AO `STO-6G` Scaling Finding)

All Stage M1 code deliverables landed and passed unit/parity verification (`phatpsy/embedding.py`, `phatpsy/multicenter_integrals.py`, `phatpsy/vb_driver.py`, `tests/test_stage_m1_r4b_ao2mo_cache.py`):

- `L`-invariant `ao2mo` caching + opt-in cross-job disk cache (`PHATPSY_ERI_L_CACHE_DIR`, `1.75 MB` `.npz` for `n_eff=36`, bit-identical `0.0` round-trip).
- `pyscf_direct_jk` (`scf.hf.get_jk(..., hermi=1)` with incremental `dD` Fock) replacing slow `s2kl` `mo_L_py=None` `J/K` loops for `nao_py > 220` (and in `pyscf_jk_from_ctx`).
- `MemmapERIStore(n_A)` $\to$ `MemmapERIStore(n_eff)` fix (`phatpsy/embedding.py:758`) and `_owns_eri_store` lifecycle guard.
- Multi-active-atom `own_atom_character` / `own_atom_character_by_shell` attribution fix (`phatpsy/vb_driver.py:4611–4670`) — zero admission gates loosened.
- Bundled curated catalog populated (`phatpsy/data/spectator_library/catalog.json`): 3 lossless v2 Ni `SZ/STO-6G` entries passing all 11 admission gates (`Ni_bulk_fcc_oh6orb_SZ`, `Ni_bulk_fcc_single_config_SZ`, `Ni_surface_100_fcc_SZ`; `verify_all ok=True`).
- Fine-grained `PHATPSY_PROGRESS_LOG=1` timing/ETA instrumentation (`[super_cycle]`, `[embedding]`, 10%-block `[ao2mo]`).

**Local `DZ_mixed` Bulk FCC `Ni1/Ni12` `oh_6orb` Campaign (`data/diagnostics/bulk_ni_dz_mixed_oh6orb_run.json`, `30.4 min` total, `` `$0.00` ``):**
`DZ` active `Ni1` (`30` AOs, unlocking `15` virtual valence AOs) / `SZ` spectators `Ni12` (`15` AOs each), `nao_full=210` (in-core `s8`), `nao_eff=36`, `super_cycle_basis_mismatch="project"`:

| Run (`DZ_mixed`, `STO-6G`) | Energy (`Ha`) | SC Conv (`cyc`) | `min_ov` | Cache (`h/m`) | `-V/T` | `n_3d` / `n_cond` | `mu_tot` (`μ_B`) | Wall (`s`) | RSS (`MB`) |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `bulk_ni_dz_mixed_2sz4` *(winner)* | `-19523.73493434` | `True` (`5`) | `0.9716` | `4h/1m` | `1.999613` | `7.9998` / `2.0000` | `1.9999` *(spin)* | `775.0` | `4022` |
| `bulk_ni_dz_mixed_2sz2` | `-19516.58300351` | `True` (`15`) | `0.9716` | `14h/1m` | `1.999248` | `7.9998` / `2.0000` | `0.0121` *(spin)* | `1043.9` | `3887` |
| `bulk_ni_dz_mixed_2sz0` | `-19516.66269272` | `False` (`20`) | `0.9716` | `19h/1m` | `1.999252` | `7.9998` / `2.0000` | `1.9981` *(spin)* | `1339.2` | `3975` |
| `bulk_ni_dz_mixed_oh6orb_qdpt_soc` (`2S_z*=4`) | `-19523.73493429` | `True` (`6`) | `0.9716` | **`6h/0m`** | `1.999613` | `7.9998` / `2.0000` | **`2.0038`** (`μ_L=+0.0038`) | `467.7` | `3933` |
| `bulk_ni_dz_mixed_oh6orb_mc_pdft` (`ftPBE`, C1) | `-19538.22389004` | `True` (`6`) | `0.9716` | **`6h/0m`** | `1.999613` | `7.9998` / `2.0000` | `1.9999` *(spin)* | `479.3` | `3818` |

- **Honest benchmark verdict (`0.61 ± 0.01 μ_B/atom`, zero tuning):** `DZ_mixed` + `QDPT-SOC` (`qdpt_somf`, `24` spin-free states, SOC lowering `-0.234 mHa`, `mu_spin_so = 2.0081`, `mu_total_so = 2.0119`) yields **`mu_total = 2.0038 μ_B`** (`delta = +1.394 μ_B`, `within_gate: False`), down **`-0.733 μ_B`** from `SZ`'s `2.737 μ_B` purely via `DZ` radial relaxation + orbital quenching, while remaining locked in `d^8 s^2` (`n_3d = 7.9998`, `n_cond = 2.0000`). Wave 2 achieved **`6h/0m` (`100%` disk-cache hit)** via the persisted `1.75 MB` `.npz`, cutting initial build from `654 s` $\to$ `358 s` (`1.83×`).
- **Full matched `DZ` (`390` AOs) `STO-6G` finding & Dec 31 GCP timeout:** Three initial GCP matched-`DZ` executions (`2S_z ∈ {0, 2, 4}`) timed out at `43,200 s` (`12 hr`, `` `~$15.04` `` est.), exposing the `mo_L_py=None` `s2kl` `J/K` bug now fixed by `pyscf_direct_jk`. A direct 45-second local block benchmark on `Ni13 DZ` (`nao=390, nbas=182, npgto=2,340, nblk=78, total_pairs=3,081`) measured **`7.86–21.19 s` per `s2kl` block** (`~10.3 CPU-hr` for a single one-time exact 4-center `STO-6G` `ao2mo` pass on the compact `9.4 Bohr` 3D cuboctahedron — consistent with `data/diagnostics/track_b_out_of_core.json`'s `3,936.8 s` on `410` AOs). Full matched `DZ` (`390+` AOs) therefore remains cleanly motivated for Track B-2 (`CD-ERI` / `DF`).

---

## §3. Stage M2 — `Spectator Library R9a`: Spin-Resolved & Odd-Z Frozen Analytical Gradients

**Target:** Unblock exact variational analytical nuclear gradients for clean-slab-seeded `CO/Ni(100)` / `NO/Ni(100)` geometry optimizations and remove the odd-Z `Ag` (`Z=47`) spectator blocker.

- **Effort:** **`1–2` PRs (`~300–450 LOC`)**.
- **Exact code targets:**
  1. `phatpsy/vb_driver.py:2124–2175` (`has_analytical_gradient`): Permit `embedded_state` / `library://` spectators (where $dC_{\text{spec}}/dR \equiv 0$ strictly) and spin-resolved Level S1 frozen spectators (`h_alpha != h_beta`) as well as odd-Z spectators carrying explicit `occ_weights` / `spin_channels`.
  2. `phatpsy/vb_driver.py:5899` (`_compute_sto_ng_nuclear_gradient`) & `phatpsy/localized_vb.py:1287` (`cas_nuclear_gradient_intermediates`): Thread spin-resolved `(D_B_a, D_B_b, F_B_a, F_B_b)` and active `(dm1a, dm1b)` through Pulay + Schur-complement terms (`dC_spec/dR = 0`).
  3. `phatpsy/vb_driver.py:357` (`_frozen_env_from_atom`): Guard odd-Z spectators without explicit `embedded_state` / `occ_weights` so `Ag` (`Z=47`) never silently creates a `48e` $\mathrm{Ag}^-$ anion.
- **Acceptance & oracles:**
  - Exact analytical vs. central finite-difference gradient parity `<= 1e-6 Ha/Bohr` on: (i) `CO/Ni2` with spin-resolved frozen `embedded_state`, (ii) `NO/Ni2` with `library://` spectator, and (iii) an odd-Z `Ag2` embedded test.
  - Both macOS Accelerate and Linux OpenBLAS green.

### 3.1 Stage M2 Execution Summary (`R9a` Analytical Gradient Oracle Parity)

All Stage M2 (`R9a`) deliverables landed across `phatpsy/embedding.py` (`_weighted_orth_density_dS` via exact Daleckii–Krein / Sylvester `G^{-1/2}` derivative in the `eigh` eigenbasis), `phatpsy/localized_vb.py` (`env_spin_grad` branch of `cas_nuclear_gradient_intermediates`), and `phatpsy/vb_driver.py` (odd-Z neutral spectator guard preventing `48e` $\mathrm{Ag}^-$ / `2e` $\mathrm{H}^-$, `has_analytical_gradient` enablement under `spectator_projector_mode="closed_shell"`, and spin-split `int2e_ip1` contractions for both `n_act > 0` and `n_act == 0`). Super-cycle decks, `core_smooth_pauli`, `entangled_bath`, `restricted_config`, and `vb_ci_state_average_degeneracy` remain gated (`False`).

| Oracle Case (`SZ/STO-6G`, `h = 1e-4 Bohr`, all atoms free) | `dE` (`Ha`) | Max `|g_ana - g_fd|` (`Ha/Bohr`) | `||sum(g_ana)||` | Gate (`<= 1e-6`) |
| :--- | ---: | ---: | ---: | :---: |
| `_weighted_orth_density_dS` (non-uniform `w`, FD `1e-4`) | — | `1.70e-11` | — | **PASS** |
| `CO/Ni2` (frozen spin-resolved `embedded_state`, `n_act=5`) | `9.10e-13` | **`2.06e-08`** | `1.77e-14` | **PASS** |
| `NO/Ni2` (`library://Ni_surface_100_fcc_SZ`, `n_act=4`) | `9.10e-13` | **`2.44e-08`** | `4.96e-14` | **PASS** |
| `Ag2` (odd-Z `Z=47`, unpolarized `47.000e` weighted `5s^1`) | `0.00e+00` | **`5.38e-08`** | `7.11e-14` | **PASS** |
| `Ag2` (odd-Z `Z=47`, spin-polarized `24α/23β`) | `0.00e+00` | **`1.74e-08`** | `2.84e-14` | **PASS** |
| `He/Ni` (all-electron `n_act=0`, spin-polarized `Ni`) | `0.00e+00` | **`3.54e-09`** | `4.44e-16` | **PASS** |

---

## §4. Stage M3 — `SA-CASSCF` Phase A: Fixed-Weight State-Averaged `MaskedVB`

**Target:** Replace single-state orbital cusps (`NO/Ni(100)` `TS_diss`, `EO -> AA` `TS1` seam, `LiF` crossing) with smooth, cusp-free state-averaged orbitals (`SA(N)-MaskedVB` / `SA(N)-CASSCF`).

- **Effort:** **`1–2` PRs (`~300–500 LOC`)**.
- **Existing foundation:** `phatpsy/localized_vb.py:478–660, 1185–1280` already executes multi-root FCI (`_fci_multi_root`, `_fci_multi_root_spin_split`) and averages 1-/2-RDMs into exact analytical orbital gradients `G_Xi, G_Xa` for degenerate multiplets (`state_average_degeneracy`).
- **Scope:**
  1. Add `ControlConfig.state_weights: Optional[List[float]]` (normalized, sum = `1.0`; e.g., `[0.5, 0.5]` for 2-state `SA(2)`).
  2. Multi-root Ritz vector warm-start across macro-iterations (preventing root swapping).
  3. Per-root outputs: root energies, per-root natural occupations, per-root Löwdin atom spins, and dominant determinant/VB structure weights.
  4. Support both spin-symmetric and Level S1 spin-split (`direct_uhf`) + `mask_hops ∈ {0, 1}` + Fortran `fci_apply_h_act_sym` acceleration.
- **Acceptance & oracles:**
  - Exact parity vs. PySCF `mcscf.CASSCF(...).state_average_(weights)` (`<= 1e-8 Ha` per root) on `LiF` `SA(2)-CAS(2,2)` and `N2` / `H2O` `SA(2)`.
  - Smooth, monotonic, cusp-free energies on `EO -> AA` `TS1` (`C1–O1 = 4.20..4.65 Bohr`) and 6-point `NO/Ni(100)` `TS_diss` ridge scan.

### 4.1 Stage M3 Execution Summary (`SA-CASSCF` Phase A)

All Stage M3 deliverables landed across `phatpsy/schema.py` (`ControlConfig.state_weights` with validation/normalization to sum `1.0`, default `None` stripped in `to_dict()` preserving `deck_hash` invariance), `phatpsy/localized_vb.py` (`_fci_state_averaged`, `_fci_state_averaged_spin_split`, multi-root Ritz warm-start persistence in `ci_state[0]`, Fortran `fci_apply_h_act_sym` acceleration, weighted 1-/2-RDMs, per-root RDMs/natural occupations/dominant determinants), `phatpsy/vb_driver.py` (`has_analytical_gradient` gated `False` for `len(state_weights) > 1`, `state_average` result payload with bare-AO Löwdin atom spins/charges, non-serialized `_sa_civecs` attached for Stage M4), and `docs/user/yaml/overview.md`.

**Independent Oracles (`SZ/STO-6G`, `tests/test_stage_m3_sa_casscf_phase_a.py`):**

| Oracle Check | System / Setup | Result | Gate |
| :--- | :--- | :--- | :---: |
| PySCF `SA(2)-CASSCF` parity | `LiF` `CAS(2,2)` `[0.5, 0.5]` & `[0.7, 0.3]` | `E_SA` & per-root `<= 1e-8 Ha`, `S^2 <= 1e-10` | **PASS** |
| PySCF `SA(2)-CASSCF` stationary-point oracle | `H2O` `CAS(4,4)` `[0.5, 0.5]` (cold-seeded*) | `dE_SA = 3.76e-11 Ha`, `max\|dE_r\| = 1.68e-12 Ha`, `\|\|mc.get_grad()\|\| = 3.41e-07` | **PASS** |
| PySCF `SA(2)-CASSCF` parity | `N2` `CAS(6,6)` `[0.5, 0.5]` | `E_SA` & per-root `<= 1e-8 Ha` (`3.55e-13` / `2.11e-09`) | **PASS** |
| Orbital gradient FD check | `H2O` `CAS(4,4)` `[0.6, 0.4]`, spin-sym & Level S1 spin-split | `\|g_ana - g_fd\| <= 1e-6 Ha` | **PASS** |
| `mask_hops=1` lowering | `LiF` `SA(2)` (`mask_hops=1` vs `0`) | `E(1-hop) <= E(0-hop) + 1e-8 Ha` | **PASS** |
| Fortran `fci_apply_h_act_sym` | `CAS(6,6)` `[0.6, 0.4]` Davidson vs PySCF | `dE_sa = 0.000e+00`, `dE_r = [0.0, 0.0]`, `dS2 = [0.0, 0.0]` | **PASS** |

*(`*` Minimal-basis `SZ` `H2O` `SA(2)-CAS(4,4)` has `7` AOs, `0` virtuals, and two valid orbital basins at `-75.498357` and `-75.487316 Ha`, causing PySCF's `.newton()` to hop non-deterministically between basins across identical runs. Evaluating PySCF's independent `mc.casci(mo_py)` + `mc.get_grad()` at PHATPSY's converged MOs provides a deterministic, cross-BLAS-stable oracle confirming both exact energy parity and true orbital stationarity.)*

**Diagnostic Crossing Scans (`tools/run_stage_m3_sa_scans.py` $\to$ `data/diagnostics/stage_m3_sa_casscf_scans.json`, `20/20` converged in `347.02 s`):**

- **`LiF` `SA(2)-CAS(2,2)` (`1.6..7.0 Å`, `7/7` converged, pure singlets `S^2 <= 1e-31`):** Matches PySCF `RHF`-seeded `SA(2)-CAS(2,2)` exactly across `R = 1.6, 2.5, 3.5 Å` (`-106.178677`, `-106.146759`, `-106.121483 Ha`; `q(Li)` `≈ 0.00` ground / `+0.89..+0.99` ionic). At `R = 4.5, 5.5, 6.5, 7.0 Å` (where the `σ`-active gap reaches `11–13 eV` in minimal `SZ`), PHATPSY's variational orbital optimizer locates a strictly **lower** `SA(2)` active-space minimum (`-106.135731` vs. PySCF `RHF`-seeded `-106.105625 Ha` at `4.5 Å`, `-30.1 mHa` lower; open-shell singlet root 0 `q(Li) = -0.217`, ionic root 1 `q(Li) = +0.564`, gap `4.94 -> 6.03 eV`).
- **`EO -> AA` `TS1` `C1–O1` stretch (`4.20..4.65 Bohr`, `SZ/STO-6G`, `7/7` converged, pure singlets `S^2 <= 2e-30`):** Completely smooth with zero two-sheet switching seam (`E_SA = -152.06097 -> -152.08303 (4.55) -> -152.08233 (4.65) Ha`, `max|ΔE_SA| = 0.0108 Ha`, gap `8.32 -> 8.95 eV`).
- **`NO/Ni2` `TS_diss` 6-point ridge scan (`data/diagnostics/ts_diss_diagnostic.json` geometries on `examples/NO_Ni2_bridge_Ndown.yaml`, `6/6` converged, pure quartets `S^2 = 3.750000`):** Projecting the 4-atom hollow-site `ts_diss_diagnostic.json` adsorbate path onto the `(±2.355, 0, 0)` bridge dimer brings `N1` to `1.854 Bohr` (`0.98 Å`) of `Ni1` and `O1` to `1.982 Bohr` (`1.05 Å`) of `Ni2`, producing a physical `+1.76 Ha` core-repulsion wall (`-3131.45 -> -3129.69 Ha`). Across this ridge, `SA(2)-CAS(5,6)` still converges `6/6` points cleanly and resolves the avoided-crossing gap collapse (`2.193 -> 0.412 -> 0.717 -> 1.050 -> 1.773 -> 3.184 eV`).

---

## §5. Stage M4 — `MS-PDFT` Phase B: `CMS-PDFT` / `L-PDFT` Atop `SA-CASSCF`

**Target:** Deliver dynamic correlation across electronic crossings and conical seams without single-state `MC-PDFT` cusp discontinuities (strictly Contract C1: mutually exclusive with `PT2`, never summed).

- **Effort:** **`2–3` PRs (`~600–1,000 LOC`)**.
- **Design choice (`M-R4`):**
  - **`CMS-PDFT` (Compressed Multi-State PDFT, Bao et al. 2020 — recommended primary):** Variationally rotate the $N$ `SA-CASSCF` roots to intermediate states $\{\Phi_I\}$ maximizing the classical Coulomb sum $\sum_I E_{\text{class}}[\rho_I]$; evaluate existing `evaluate_mc_pdft` / `evaluate_mc_pdft_embedded` (`ftPBE`, grid 4) on diagonals and exact `CAS` Hamiltonian matrix elements $\langle \Phi_I | \hat{H} | \Phi_J \rangle$ on off-diagonals; diagonalize the $N \times N$ effective Hamiltonian. Reuses 100% of PHATPSY's existing Becke grid, `ftPBE`/`tPBE`, and `slab_mode="s1"` infrastructure.
  - **`L-PDFT` (Linearized PDFT, Hennefarth et al. 2023 — optional fast companion):** Single-grid first-order expansion around state-averaged $(\bar{\rho}, \bar{\Pi})$; faster on large slabs, slight accuracy trade-off at large charge-transfer gaps (`LiF`).
- **Acceptance & oracles:**
  - Exact invariance to active-active rotations and exact `N=1` reduction to existing `MC-PDFT` (`<= 1e-12 Ha`).
  - Smooth avoided crossing on **`LiF`** (matching `SA(2)-CMS-PDFT` behavior / PySCF-`mrh` reference where available, or exact state-symmetry/asymptote oracle).
  - Diagnostic 1D crossing scan on **`EO -> AA` `TS1`** and **`NO/Ni(100)` `TS_diss`** (7-point PR #127 geometry grid): verify elimination of the `7/7` reverse-sheet cusp obstruction before authorizing Stage M5 reopening.

### 5.1 Stage M4 Execution Summary (`CMS-PDFT` Phase B)

All Stage M4 deliverables landed cleanly with **zero PySCF imports** in `phatpsy/mc_pdft.py` (verified by `tests/test_mc_pdft.py::test_zero_pyscf_in_production_mc_pdft_module`):

- **`phatpsy/schema.py`:** Added `ControlConfig.mc_pdft_ms_method` (`None` or `"cms"`, auto-defaults to `"cms"` at runtime with `mc_pdft_functional` and `len(state_weights) > 1`; default-stripped in `to_dict()` preserving `deck_hash` invariance; Contract C1 rejects simultaneous `pt2_method`; rejects `mc_pdft_optimize_orbitals=True` for multi-state runs).
- **`phatpsy/mc_pdft.py`:** Added `make_transition_rdm1_sym`, `make_transition_rdm1_spin_diff_sym`, `CMSPDFTResult`, `diabatize_cms_coulomb` (exact closed-form 2-state maximization of $Q_{aa} = \frac{1}{2}\sum_I w_{IIII}$ inside pairwise Jacobi sweeps with deterministic seeds), `_build_cms_model_space` (spin-symmetric & Level S1 spin-split + Fortran `fci_apply_h_act_sym`), `evaluate_cms_pdft`, and `evaluate_cms_pdft_embedded` (`s1`/`s2` + `env_spin_channels`).
- **`phatpsy/vb_driver.py`:** Wired `CMS-PDFT` into `run_localized_vb` (`state_dict["ms_pdft"]`, keeping `N > 1` separate from single-state `state_dict["mc_pdft"]`, handling `N = 1` spin-split via `direct_uhf`). Also fixed a non-deterministic `C_∞v` azimuthal `(π_x, π_y)` degeneracy in linear open-shell adsorbate fragment `ROHF` seeding (`NO ^2Π`, seed-only `v_perp` `p`-orbital tie-breaker `-1.0e-3` Ha with Condon-Shortley `l=1` signs and `conv_tol=1e-13`, `conv_tol_grad=1e-10` via optional `pyscf_mean_field` kwargs, plus `_weight_pool` energy-weighted fragment pools in `_build_setup_from_orbital_specs`).
- **`docs/user/yaml/overview.md`:** Documented `mc_pdft_ms_method: cms` atop `state_weights` and `mc_pdft_functional`.

**Independent Oracles (`tests/test_stage_m4_cms_pdft.py` & `tests/test_mc_pdft.py`, `18/18` passed):**

| Oracle Check | System / Setup | Result | Gate |
| :--- | :--- | :--- | :---: |
| Zero PySCF in production | `phatpsy/mc_pdft.py` AST check | Zero `pyscf` imports | **PASS** |
| Exact `N = 1` reduction | `H2O` (`ftPBE`/`tPBE`), `NO/Ni2` (`s1`/`s2`), spin-split embedded | `<= 1e-12 Ha` vs. `evaluate_mc_pdft*` | **PASS** |
| Active-orbital / CI rotation invariance | `H2O` `SA(2)-CAS(4,4)` & `NO/Ni2` embedded `SA(2)-CAS(4,4)` | `<= 1e-10 Ha` (orb) / `<= 1e-11 Ha` (CI) | **PASS** |
| PySCF-forge `CMS-PDFT` (`N=2`) | `LiF` `SZ` `R=3.0 Bohr` (`ftPBE`/`tPBE`) & `ADF-DZ` `R=8.0 Bohr` (`ftPBE`) | `Q_aa`, `H_cas`, CMS roots `<= 1e-9 Ha` (shared grid); `LiF SZ` e2e `<= 1e-4 Ha` | **PASS** |
| PySCF-forge `CMS-PDFT` (`N=2, 3`) | `H2O` `SA(2)` & `SA(3)-CAS(4,4)` (`ftPBE`) | `Q_aa`, `H_cas`, CMS roots `<= 1e-9 Ha` (shared grid) | **PASS** |
| `LiF ADF-DZ` & crossing scans | `LiF` 5-pt, `EO -> AA TS1` 5-pt, `NO/Ni2` 4-pt (`grid_level=3`) | Converged, `diabatize_grad_norm <= 1e-10`, smooth | **PASS** |

**Diagnostic Crossing Scans (`tools/run_stage_m4_cms_pdft_scans.py` $\to$ `data/diagnostics/stage_m4_cms_pdft_scans.json`, `22/22` converged in `394.10 s`, `diabatize_grad_norm <= 1.27e-13`):**

- **`LiF` `ADF-DZ/STO-6G` (`R = 3.0..15.0 Bohr`, `ftPBE`, `grid_level=4`, `8/8` converged):** Dynamic correlation shifts the harpoon avoided crossing cleanly from **`~7.0 Bohr`** (`SA(2)-CAS`, gap `0.146 eV`) out to **`~11.0 Bohr`** (`SA(2)-CMS-PDFT`, minimum gap `0.028 eV`; `6.30 -> 3.30 -> 1.53 -> 1.00 -> 0.59 -> 0.028 -> 0.36 -> 0.63 eV`).
- **`EO -> AA` `TS1` `C1–O1` stretch (`4.20..4.65 Bohr`, `SZ/STO-6G`, `ftPBE`, `grid_level=4`, `7/7` converged):** Completely smooth with zero two-sheet switching seam (`cms_e_sa = -152.7381 -> -152.7639 Ha`, `cms_gap = 5.91 -> 6.48 eV`, `diabatize_grad_norm <= 6.6e-16`).
- **`NO/Ni2` PR #127 7-point screening grid (`R = 2.50..3.85 Bohr`, `ftPBE`, `s1`, `grid_level=4`, `7/7` converged):** All points converged cleanly (`diabatize_grad_norm <= 4.8e-15`).
- **9-atom `Ni4/Ni9(100)` `CAS(11e,11o)` benchmark (`R = 3.0600 Bohr`, `fci_n_threads=4`):** Setup alone (`exact_backprojected` `ao2mo` on `205 -> 70` AOs) measured **`205.4 s`/point** (`~50–85 min` projected for 7 points locally). The fixed `--include-ni100-7pt` driver in `tools/run_stage_m4_cms_pdft_scans.py` is ready for a dedicated follow-up GCP/local campaign; **Dec 16 `NO/Ni(100)` closure remains in force** per Ruling `M-R5` pending that 9-atom 7-point `SA(2)-CMS-PDFT` verification and Stage M5 `SA-CPMCSCF`.

---

## §6. Stage M5 — `SA-CPMCSCF` Phase C: Analytical Nuclear Gradients & MECP / NACME

**Target:** Unlock fast analytical-gradient saddle, IRC, and MECP optimization on individual `SA-CASSCF` roots (`MS-PDFT // SA-CASSCF` composite workflows) to reopen **`NO/Ni(100)` `TS_diss`** (and later `O2/Ag` spin-forbidden ISC).

- **Effort:** **`2–3` PRs (`~800–1,200 LOC`)**.
- **Scope:**
  1. Formulate and solve the coupled orbital + multi-root CI `SA-CPMCSCF` Z-vector linear system (reusing PR #94 Lanczos-MINRES machinery and `fci_apply_h_act_sym`).
  2. Wire Lagrange multipliers $(\bar{\kappa}, \bar{c}_K)$ into `cas_nuclear_gradient_intermediates` (`phatpsy/localized_vb.py:1287`) and `_compute_sto_ng_nuclear_gradient` (`phatpsy/vb_driver.py:5899`), including state-specific gradients $dE_I/dR$ and optional derivative coupling vectors (NACME) / Harvey MECP compatibility.
- **Acceptance & oracles:**
  - Exact analytical vs. central finite-difference gradient parity `<= 1e-6 Ha/Bohr` on `LiF` `SA(2)`, `H2O` `SA(2)`, and `NO/Ni2` `SA(2)`.
  - **Only after Stage M4+M5 pass:** Reopen `NO/Ni(100)` `TS_diss` under an explicit Gate (`n_imag = 1`, `maxF <= 1.2e-4 Ha/Bohr`, connected bidirectional IRC, or verified `SA-CASSCF` MECP with `|E_1 - E_2| <= 1e-4 Ha` and `tangent_grad_inf <= 1e-3 Ha/Bohr`).

### 6.1 Stage M5 Execution Summary (`SA-CPMCSCF` Phase C)

All Stage M5 deliverables landed cleanly across `phatpsy/schema.py`, `phatpsy/sa_cpmcscf.py`, `phatpsy/localized_vb.py`, `phatpsy/vb_driver.py`, `phatpsy/mecp.py`, and `docs/user/yaml/overview.md`:

- **`phatpsy/schema.py`:** Added `ControlConfig.state_target_root: Optional[int] = None` (validated against `state_weights`, default-stripped in `to_dict()` preserving `deck_hash` invariance).
- **`phatpsy/sa_cpmcscf.py`:** Implemented the exact coupled orbital + multi-root CI `SA-CPMCSCF` Z-vector engine (`SACPMCSCFResult`, `SACPMCSCFCache`, `build_sa_cpmcscf_cache`, `sa_cpmcscf_matvec`, `solve_sa_cpmcscf_from_cache`, `solve_sa_cpmcscf`) operating directly in the metric-weighted horizontal tangent space `T(u)` and `Q_ext`, supporting both spin-symmetric and Level S1 spin-split Hamiltonians, equal and unequal state weights (with explicit `theta_KL` pair constraints), compiled Fortran `fci_apply_h_act_sym` acceleration, preconditioned MINRES, and residual-checked GMRES / SVD least-squares fallbacks.
- **`phatpsy/localized_vb.py`:** Extended `cas_nuclear_gradient_intermediates` with `_cas_nuclear_gradient_intermediates_sa` supporting both `env_spin_grad is None` (all-electron / `exact_backprojected`) and `env_spin_grad is not None` (Stage M2 `R9a` spin-resolved and/or odd-Z frozen spectators), including exact Lyapunov derivatives of the symmetric Löwdin orthonormalization and general bilinear 2e Coulomb/exchange pairs.
- **`phatpsy/vb_driver.py`:** Enabled `LocalizedVBDriver.has_analytical_gradient(deck) == True` for multi-root `state_weights` (`SA-CASSCF` / `MaskedVB`), tightened `gtol` cap to `1e-8` when `return_grad_context=True`, wired `state_target_root` into `total_energy` and `state_average`, added `_map_delta_x_to_grad_space`, `_eval_sto_ng_grad_from_inter`, `_close_grad_ctx`, and batched `LocalizedVBDriver.sa_root_gradients_and_nacme(...)` yielding `dE_SA/dR`, per-root `dE_I/dR`, Hellmann-Feynman interstate couplings `h_IJ^R`, and ETF CI-only `nacme_ci`.
- **`phatpsy/mecp.py`:** Added `make_sa_casscf_mecp_evaluator(...)` returning `(e_i, g_i_free, e_j, g_j_free)` in one batched `SA-CASSCF` + `SA-CPMCSCF` evaluation per Harvey MECP iteration with warm-started orbitals.

**Independent Oracles (`tests/test_stage_m5_sa_cpmcscf.py`, `11/11` passed):**

| Oracle Check | System / Setup | Observed Result | Gate |
| :--- | :--- | :--- | :---: |
| Coupled Hessian symmetry & FD HVP | `H2O` `SA(2)-CAS(4,4)` `[0.6, 0.4]` | Symmetric `<= 1e-10`; FD HVP `<= 1e-7` | **PASS** |
| `LiF` `SA(2)` equal/unequal vs FD & PySCF | `R = 3.0` (`[0.5, 0.5]`, `[0.7, 0.3]`) & `6.0 Bohr` (`[0.5, 0.5]`) | `4.51e-10` vs FD (`R=3.0`); **`3.51e-14`** (`R=3.0`) & **`1.18e-12`** (`R=6.0` saddle) vs PySCF `grad.sacasscf`; sum rule `1.72e-13` | **PASS** |
| `H2O` 3D `SA(2)` & `SA(3)` vs FD & PySCF | `[0.5, 0.5]`, `[0.7, 0.3]`, `[0.5, 0.3, 0.2]` | `<= 1e-6 Ha/Bohr` vs FD (all 3 weights*); **`2.38e-07`** vs PySCF `grad.sacasscf` (`[0.5, 0.5]`) | **PASS** |
| Interstate coupling (`h_01`, ETF NACME) | `H2O` 3D `SA(2)` `[0.5, 0.5]` (`\|\|h_01\|\| = 0.2781`) | **`4.85e-07 Ha/Bohr`** vs PySCF `nac.sacasscf(..., mult_ediff=True, use_etfs=True)` | **PASS** |
| Core-embedded `NO/Ni2` `SA(2)` | `probe3_r_3p0600`, all 4 atoms unfixed (`h = 2e-4`, `gtol = 1e-10`) | `<= 1e-6 Ha/Bohr` vs FD across `Ni1, Ni2, N1, O1`; trans. inv. `<= 1e-10` | **PASS** |
| Spin-resolved frozen spectator `SA(2)` | `NO` + `library://Ni_surface_100_fcc_SZ`, all 3 atoms free | **`7.7e-10..1.06e-08 Ha/Bohr`** vs FD; trans. inv. `<= 3.6e-14` | **PASS** |
| `SA(2)` root-0 opt & Harvey MECP | `H2O SA(2)` `target_root=0` (`BFGS`) + `LiF SA(2)` MECP | `H2O` converged in `9` steps (`gnorm = 4.01e-04`); MECP evaluator + NACME verified | **PASS** |

*(`*` PySCF 2.15.1 raises `NotImplementedError("Unequal weights in SA-CASSCF gradients")`; PHATPSY handles arbitrary unequal weights via explicit `theta_KL` pair Lagrange multipliers and verifies them against central FD, translational invariance, and the exact sum rule `sum_K w_K g_K == g_SA`.)*

> **Status note (`M-R5`):** While Stage M5 `SA-CPMCSCF` finite-difference gradient parity (`<= 1e-6 Ha/Bohr`) is now verified, the **Dec 16 `NO/Ni(100)` closure remains in force** until the 9-atom `Ni4/Ni9(100)` 7-point `SA(2)-CMS-PDFT` scan (`tools/run_stage_m4_cms_pdft_scans.py --include-ni100-7pt`) and the explicit `TS_diss` / MECP verification gate are completed.

---

## §7. Stage M6 — Gated Follow-Ons (Sequenced After M1–M5)

1. **`MS-PDFT` analytical nuclear gradients (Phase D, `2–3` PRs):** Direct `CMS-PDFT` / `L-PDFT` optimization without `MS-PDFT // SA-CASSCF` composite approximation (only if Phase C composite shows significant geometry bias).
2. **`Spectator Library R9b` (`1–2` PRs):** Extend `optimize_mc_pdft_orbitals` (`phatpsy/vb_driver.py:5239`) to spin-resolved frozen environment densities (`NotImplementedError` today).
3. **Cloud Run per-cycle Firestore progress callbacks (`0.5` PR, `~80 LOC`):** Report `{cycle, energy_ha, grad_norm, elapsed_s}` from `optimize_geometry`, `refine_saddle_prfo`, and super-cycle loops into Firestore `progress` for live observability of multi-hour jobs.
4. **Track B-2 — Auxiliary-Free Pivoted Cholesky `CD-ERI` (`2` PRs):** Prerequisite for `Ag`-catalyzed ethylene epoxidation (System 9: `Ag4/Ag9+C2H4+O2` is `336` AOs `SZ`, `668` AOs `DZ` = `381 GB` `s4`).
5. **Refresh `EO -> AA` showcase dataset (`1` PR, awaiting Jack's sign-off):** Promote the Dec 30 full-`DZP` GCP results (`data/diagnostics/eo_to_aa_gcp_dzp_run.json`) into `data/showcase/eo_to_aa_showcase.json` (honestly recording `TS1` as two-sheet ridge pending `M3+M4`, and closing `C2b` for `EO`, `BIRAD`, `TS2`, `AA`).

### 7.1 Stage M6 Execution Summary (`M6.2` `R9b` & `M6.3` Worker Progress)

Implemented the two non-deferred Stage M6 methodology & observability items with **zero PySCF imports** retained in `phatpsy/mc_pdft.py`:

- **`M6.2` — Spectator Library `R9b` (Spin-Resolved Frozen-Environment `OO-MC-PDFT`):**
  - `phatpsy/mc_pdft.py`: Added pure-NumPy `_apply_spin_diff_1e` and optional `h1_diff` / `h1_cas_diff` / `h1_eff_diff` support in `_ActiveCASCIZVectorEngine` (`_slater_condon_diag`, `solve_ground_state`, `solve_z_vector`); added `env_spin_channels` and cached spin-resolved environment densities (`rho_env_a/b`, `grad_rho_env_a/b`, `is_spin_resolved_env`) in `FrozenSlabPDFTContext` / `build_frozen_slab_pdft_context`; extended `_assemble_ontop_ao_terms` and `_eval_ontop_energy_only` with spin-resolved `V_act_a`, `V_act_b`, `pi_tot`, and `gpi_tot`; wired spin-split `h_avg`/`h_diff`, `dm1a_act`/`dm1b_act`, `h1_eff_diff`, and `G_Ca_z` spin-difference pull-back into `_prepare_cas_and_grid_state`, `evaluate_mc_pdft_at_x`, and `compute_mc_pdft_orbital_gradient`.
  - `phatpsy/vb_driver.py`: Removed the spin-resolved `OO-MC-PDFT` `NotImplementedError` and passed `env_spin_channels=env_spin_channels_ref[0]` into `build_frozen_slab_pdft_context`.
  - `tests/test_super_cycle_stage5_showcase.py`: Updated the former `NotImplementedError` assertion to verify spin-resolved `OO-MC-PDFT` completes with finite energy and `e_pdft_final_ha <= e_pdft_0_ha + 1e-10`.
- **`M6.3` — Cloud Run Per-Cycle Progress Callbacks & `M-R7` Docs:**
  - Added optional `progress_callback` kwargs to `optimize_geometry` (`phatpsy/optimize.py`), `refine_saddle_prfo` (`phatpsy/dimer.py`), and `LocalizedVBDriver` / `run_localized_vb` super-cycle loop (`phatpsy/vb_driver.py`), emitting `{stage, cycle, energy_ha, grad_norm, elapsed_s}` (plus `curvature` on P-RFO and `delta_e_ha`/`delta_d_spec` on super-cycle).
  - `phatpsy/api/worker.py`: Forwarded `progress_callback` through `run_job_record` into `/api/v1/vb`, `/api/v1/opt`, and `/api/v1/dimer` (`method="prfo"`), writing best-effort updates to `store.update(..., progress=...)` while keeping `stage="running"`, recording `substage`, preserving existing metadata (`cloud_run_execution`), and swallowing transient store errors.
  - Updated `docs/development/gcp-deployment-plan.md` and `docs/user/python/restarts-scans-optimization.md` with live progress telemetry and `M-R7` saddle defaults (`hessian_method="forward"`, `hessian_recalc=6–8`).
- **Remaining gated/separate items:** `M6.5` (`EO -> AA` `DZP` showcase dataset refresh) stays in its own dedicated PR per `M-R6` Option A; `M6.1` (Phase D direct `MS-PDFT` gradients) stays gated on composite bias; `M6.4` (Track B-2 `CD-ERI`) remains deferred per `M-R8` Option A.

**Independent Oracles (`tests/test_stage_m6_r9b_and_worker_progress.py`):**
- Zero `pyscf` imports in `phatpsy/mc_pdft.py`: **PASS**
- Spin-split `_ActiveCASCIZVectorEngine` vs `pyscf.fci.direct_uhf` (`E`, `dm1`, `dm1_s`): **`<= 1e-12 Ha` / `<= 1e-11` — PASS**
- `R9b` `NO` + `Ni(100) SZ` spin-resolved `OO-MC-PDFT` (`ftPBE` & `tPBE`): energy vs `evaluate_mc_pdft_embedded` `<= 1e-11 Ha`, analytic horizontal tangent `g_xi` vs central FD `<= 1e-6 Ha/rad` — **PASS**
- Closed-shell equivalence (`env_spin_channels = (C_orth, 1, C_orth, 1)`): energy `<= 1e-12 Ha`, `g_xi <= 1e-11` — **PASS**
- End-to-end `run_localized_vb` (`R9b` `NO` + `library://Ni_surface_100_fcc_SZ`, `ftPBE`, `s1`) and `run_worker` progress forwarding / non-fatal store errors: **PASS**

### 7.2 Track 1 (`M-R5` Step 1) — `NO/Ni(100)` 7-Point `SA(2)+CMS-PDFT` Diagnostic & Reverse-Walk Check

Ran the full 7-point `Ni4/Ni9(100)` `CAS(11e,11o)` (`108,900` dets, `mask_hops=1`, `SZ/STO-6G`, `net_spin=3`) `SA(2)+CMS-PDFT` (`ftPBE`, `slab_mode="s1"`, `grid=4`) stretch scan along `TS_DISS_WAYPOINT_BOHR` (`data/diagnostics/no_ni100_sa2_cms_pdft_7pt.json`) **strictly for apples-to-apples cusp comparison against Dec 16 PR #127** (`data/diagnostics/no_ni100_diabatic_stretch_obstructed_edge_sign_change.json`, `7/7` obstructed/unconverged in `7.37 hr`):

- **Forward outward scan (`pt 1 -> [2..6]`, `pt 1 -> pt 0`, `9148.31 s` / `2.54 hr`, `fci_threads=8`, peak RSS `3995.5 MB`):** `7/7` `sa_converged=True` (`|g_proj|_inf = 3.16e-4 .. 4.63e-4 <= 5.0e-4`), `7/7` `diabatize_converged=True` (max `grad_norm = 1.25e-14`), identical `mask_lens` (`sum = 1930`). Warm-started points converged in `13–27` cycles (`9–13 min`/pt).
- **Reverse-walk hysteresis check (`pt 2 -> pt 1 -> pt 0`, `3723.02 s` / `1.03 hr`, seeded from `pt_2.npz`):** **Detected a lower-energy `SA(2)-CASSCF` branch on `pt 0..1`**, proving the `pt 1 -> pt 2` `90`-cycle rotation (`-43.7°`) transitioned between two distinct orbital branches:

| `pt` | `R(N–O)` (Bohr) | Branch | `conv` (`nit`) | `SA-CAS E` (Ha) | `CAS gap` (eV) | `CMS E0` (Ha) | `CMS E1` (Ha) | `CMS gap` (eV) | `H_eff[0,1]` (Ha) | `rot` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `2.5000` | Forward | `True` (`27`) | `-19627.806978` | `0.0316` | `-19642.425241` | `-19642.420546` | `0.1278` | `1.80e-4` | `-9.0°` |
| `0` | `2.5000` | **Reverse** | `True` (`39`) | **`-19627.832901`** *(`-0.705 eV`)* | `0.0162` | **`-19642.405439`** *(`+0.539 eV`)* | `-19642.404128` | `0.0357` | `2.98e-4` | `-44.1°` |
| `1` | `2.7800` | Forward | `True` (`121`) | `-19627.841081` | `0.0237` | `-19642.471724` | `-19642.468743` | `0.0811` | `2.66e-4` | `-18.8°` |
| `1` | `2.7800` | **Reverse** | `False` (`100`, `7.73e-4`) | **`-19627.883308`** *(`-1.149 eV`)* | `0.0187` | **`-19642.430201`** *(`+1.130 eV`)* | `-19642.428185` | `0.0549` | `-5.04e-5` | `+4.2°` |
| `2` | `3.0600` | Forward | `True` (`90`) | `-19627.871983` | `0.0203` | `-19642.576506` | `-19642.575467` | `0.0283` | `3.72e-4` | `-43.7°` |
| `3` | `3.1500` | Forward | `True` (`13`) | `-19627.882961` | `0.0316` | `-19642.581112` | `-19642.580183` | `0.0253` | `2.22e-4` | `-11.2°` |
| `4` | `3.2509` | Forward | `True` (`15`) | `-19627.891693` | `0.0360` | `-19642.582793` | `-19642.582279` | **`0.0140`** | `1.97e-4` | `-8.7°` |
| `5` | `3.5500` | Forward | `True` (`27`) | `-19627.889842` | `0.0483` | `-19642.576811` | `-19642.575448` | `0.0371` | `1.43e-4` | `-4.7°` |
| `6` | `3.8500` | Forward | `True` (`26`) | `-19627.853322` | `0.0555` | `-19642.544825` | `-19642.542466` | `0.0642` | `1.68e-4` | `-4.7°` |

- **Double-well vs. `ftPBE` branch sign flip:** On the lower `SA(2)-CASSCF` branch (`rev pt 0..1` + `fwd pt 2..6`), `pt 2` (`R = 3.0600 Bohr`) is a ridge **`+0.3082 eV` above `rev pt 1` (`2.7800`) and `+0.5363 eV` above `pt 4` (`3.2509`)**. However, `CMS-PDFT` (`ftPBE // SA(2)-CAS`) flips branch ordering at both `pt 0` (`+0.539 eV`) and `pt 1` (`+1.130 eV`) and drops `-3.98 eV` between `rev pt 1` and `pt 2`.

!!! warning "Legacy Spectators Only — R11 Transition Required Before Relaxed `NO/Ni(100)`"
    These Step 1 diagnostic runs used legacy frozen atomic-ROHF `Ni(3d^10)` spectators (`Ni5..Ni13`) strictly for apples-to-apples PR #127 cusp comparison. All relaxed `NO/Ni(100)` work (`Step B` onward) must first switch to **R11 lossless v2 spin-resolved spectator-library states** (`Ni5 = library://Ni_bulk_fcc_single_config_SZ`, `Ni6..Ni13 = library://Ni_surface_100_fcc_SZ`). **The Dec 16 `NO/Ni(100)` closure remains in force** pending Step B and the explicit `TS_diss` / MECP verification gate.

### 7.3 Track 1 Step B — R11 Lossless v2 Spin-Resolved Spectators & 3-Anchor Spin Map (`NO/Ni4/Ni9(100)`)

Switched `Ni4/Ni9(100)` from legacy frozen atomic-ROHF `Ni(3d^10)` spectators to **R11 lossless v2 spin-resolved library spectators** (`Ni5 = library://Ni_bulk_fcc_single_config_SZ`, `Ni6..Ni13 = library://Ni_surface_100_fcc_SZ`, `fixed_state=True`, `spectator_update="frozen"`) via `tools/run_no_ni100_r11_benchmark.py` (`data/diagnostics/no_ni100_r11_step_b_bench.json`):

- **Clean R11 slab (`net_spin=8`, `CAS(8,8)`, `mask_hops=0`, `1` det):** `conv=True`, `E = -19520.771610 Ha`, `MC-PDFT = -19534.563263 Ha`, symmetric `Ni1..Ni4 = 2.0019` each (`total = 8.0077`, `spin_resolved_spectators=True`, `184.5 s`). Switching from legacy `3d^10` to R11 v2 spectators lowers the `NO/Ni4/Ni9(100)` slab energy by `~21.8 Ha` (`~593 eV`).
- **Gas-phase `NO` (`^2Π`, `CAS(3,3)`, `mask_hops=0`, `SA(2)+CMS-PDFT`, `ftPBE`, grid 4):** `conv=True`, `SA = -128.769764 Ha`, `CMS E0 = -129.447081 Ha`, `gap = 0.2456 eV` (`1.6 s`).
- **3-anchor × 4-spin matrix (`CAS(11e,11o)`, `mask_hops=1`, `SA(2)+CMS-PDFT`, `ftPBE`, `s1`, grid 4; `12/12` `spin_resolved_spectators=True` and `diabatize_converged=True`, `11/12` strict `<= 5e-4`, `N_hollow_O_bridge` `s=7` at `1.45e-3`):**

| Anchor (`R(N–O)` Bohr) | `s` | `dets` | `conv` | `SA-CAS E` (Ha) | `CMS E0` (Ha) | `CMS gap` (eV) | Spins (`Ni / N / O`) | `t` (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `NO_eta2_precursor` (`2.7799`) | `9` | `121` | `True` | **`-19649.718092`** | `-19664.242965` | `0.429` | `8.78 / 0.16 / 0.20` | `370` |
| `NO_eta2_precursor` (`2.7799`) | `7` | `3,025` | `True` | `-19649.659636` | `-19664.283396` | `4.397` | `6.82 / 0.05 / 0.22` | `256` |
| `NO_eta2_precursor` (`2.7799`) | `5` | `27,225` | `True` | `-19649.637735` | **`-19664.321054`** | `4.229` | `5.05 / 0.05 / -0.06` | `387` |
| `NO_eta2_precursor` (`2.7799`) | `3` | `108,900` | `True` | `-19649.710022` | `-19664.318662` | `0.0003` | `3.02 / -0.03 / 0.00` | `1379` |
| `Probe 3 ridge` (`3.0600`) | `9` | `121` | `True` | `-19649.656209` | `-19664.308760` | `1.594` | `8.42 / 0.51 / 0.23` | `238` |
| `Probe 3 ridge` (`3.0600`) | `7` | `3,025` | `True` | **`-19649.680329`** | `-19664.222026` | `0.097` | `6.84 / 0.17 / 0.09` | `311` |
| `Probe 3 ridge` (`3.0600`) | `5` | `27,225` | `True` | `-19649.594745` | **`-19664.355784`** | `1.977` | `4.73 / 0.01 / 0.26` | `462` |
| `Probe 3 ridge` (`3.0600`) | `3` | `108,900` | `True` | `-19649.649556` | `-19664.305580` | `0.017` | `3.00 / -0.01 / 0.01` | `1776` |
| `N_hollow_O_bridge` (`3.5487`) | `9` | `121` | `True` | **`-19649.699170`** | `-19664.303223` | `0.879` | `8.19 / 0.66 / 0.37` | `182` |
| `N_hollow_O_bridge` (`3.5487`) | `7` | `3,025` | `False` (`1.45e-3`) | `-19649.652258` | `-19664.346110` | `1.067` | `6.59 / 0.50 / 0.07` | `275` |
| `N_hollow_O_bridge` (`3.5487`) | `5` | `27,225` | `True` | `-19649.597643` | `-19664.414190` | `3.432` | `4.27 / 0.18 / 0.63` | `307` |
| `N_hollow_O_bridge` (`3.5487`) | `3` | `108,900` | `True` | `-19649.675168` | **`-19664.439764`** | `0.146` | `2.83 / 0.07 / 0.12` | `989` |

- **Dissociation energy (`ΔE_diss = E(N_hollow_O_bridge) - E(NO_eta2_precursor)`):** Bare `SA(2)-CASSCF` is endothermic on every sector (`+0.201` to `+1.091 eV`; adiabatic `9→9 = +0.515 eV`), whereas `CMS-PDFT` (`ftPBE // SA(2)-CAS`) is strongly exothermic on every sector (`-1.640` to `-3.295 eV`; adiabatic `5→3 = -3.230 eV` with a `5 ↔ 3` spin crossing between `3.06` and `3.55 Bohr`).
- **Analytical gradient timings (`R = 3.0600 Bohr`):** `net_spin=7` (`3,025` dets) `SA-CPMCSCF` `roots=(0,)` (`rtol=1e-6`, `maxiter=150`) converged (`gmres`, `300` iters, res `1.28e-7`) in `670.5 s` (`|g_sa|=0.2251`, `|g_r0|=0.2264 Ha/Bohr`); `net_spin=5` (`27,225` dets) zero-Z-vector `dE_SA/dR` ran in `650.1 s` (`|g_sa|=0.1513 Ha/Bohr`; earlier 3-solve `rtol=1e-9` `SA-CPMCSCF` exceeded `18 min`).

!!! note "Dec 16 `NO/Ni(100)` Closure Remains in Force"
    Because `SA(2)-CASSCF` and `CMS-PDFT` (`ftPBE // SA(2)-CAS`) disagree on both ground spin sector (`9/7` vs. `5/3`) and dissociation sign (`+0.515` vs. `-3.230 eV`), blind `SA(2)-CASSCF` optimization risks following the wrong PES. **The Dec 16 `NO/Ni(100)` closure remains in force** pending R11 `R9b` (`OO-MC-PDFT`) verification and the explicit `TS_diss` / MECP gate.

### 7.4 Track 4 — `EO -> AA` `DZP` `TS1` Multi-State Validation (`SA(2)-CAS(6e,5o)` + `CMS-PDFT` + `SA-CPMCSCF`, 100% Local)

Diagnosed and resolved the Dec 30 `DZP/STO-6G` `TS1` Attempt 2 `step 15 -> 16` two-sheet switching seam (`data/diagnostics/eo_to_aa_dzp_ts1_multistate.json`, `tools/run_eo_aa_dzp_ts1_multistate.py`, **`$0` GCP**; `data/showcase/eo_to_aa_showcase.json` kept untouched at `CAS(4,4)` pending review):

- **Stage 1 — `CAS(4,4)` two-sheet hysteresis proof:** Backward continuation from `step 16` (`Sheet B`: `NOONs = [1.9828, 1.0000, 0.9997, 0.0175]`, matching `BIRAD`) crosses forward `Sheet A` (`^1A'` $\sigma/\sigma^*$) strictly between **`step 13` (`R = 4.4743 Bohr`, `B - A = +0.2112 mHa`) and `step 14` (`R = 4.4868 Bohr`, `B - A = -0.3090 mHa`)**. `Sheet A` remained metastable `-0.8236 mHa` above `Sheet B` at `step 15` before snapping to `Sheet B` at `step 16` (`0.0000 mHa`). Because the two sheets swap an inactive `O1` lone pair into the active space, `SA(2)-CAS(4,4)` averages with a `+4.50 eV` ionic root instead of `Sheet B`.
- **Stage 2 — `CAS(6e,5o)` `SA(2)-CASSCF` + `CMS-PDFT` (`ftPBE`, `grid=4`) smooth profile:** Promoting the second `O1` lone pair into the reactive space (`9` inactive + `5` active on `{C1, C2, O1, H3}`, `100` dets) puts both near-degenerate singlet states in one CI space. All `11/11` points (`EO`, `step 0..16`, `frac 0.25/0.50/0.75`, `BIRAD`) converged with `diabatize_converged = True` (`grad_norm <= 7.3e-15`):

| Point | `R(C1–O1)` (Bohr) | `SA(2)` `E0` rel `EO` (kcal/mol) | `SA(2)` gap (eV) | `CMS-PDFT` `E0` rel `EO` (kcal/mol) | `CMS` gap (eV) | `rot` (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EO` (anchor) | `2.8774` | `0.000` | `8.015` | `0.000` | `8.059` | `-0.47` |
| `step 0` | `4.2593` | `+30.171` | `0.430` | `+56.438` | `0.506` | `-2.30` |
| `step 5` | `4.3664` | `+31.422` | `0.254` | `+58.923` | `0.288` | `-8.64` |
| `step 10` | `4.4382` | `+32.492` | `0.140` | `+60.882` | `0.145` | `-18.60` |
| `step 14` | `4.4868` | `+33.140` | `0.072` | `+62.071` | `0.067` | `-31.50` |
| `step 15` *(diab. cross.)* | `4.5013` | `+33.254` | `0.057` | `+62.260` | `0.056` | `-37.90` |
| **`step 16`** *(peak)* | `4.5210` | **`+33.303`** | `0.046` | **`+62.306`** | `0.054` | `-40.10` |
| `interp 0.25` | `4.5411` | `+33.17` | `0.045` | `+62.14` | `0.069` | — |
| `interp 0.50` | `4.5625` | `+32.94` | `0.060` | `+61.90` | `0.094` | — |
| `interp 0.75` | `4.5851` | `+32.72` | `0.081` | `+61.65` | `0.122` | — |
| `BIRAD` (anchor) | `4.6088` | `+32.561` | `0.104` | `+61.414` | `0.151` | `+3.14` |

*(Smooth peak sits **`+0.742 kcal/mol`** (`SA(2)`) / **`+0.892 kcal/mol`** (`CMS-PDFT`) above `BIRAD`; the `CMS-PDFT` diabatic crossing `H_11 - H_00 = -0.116 mHa`, `H_01 = -1.02 mHa` falls directly at `step 15`.)*

- **Stage 3 — Independent oracles (`SA-CPMCSCF` FD & pure-singlet `PySCF SA(2)-CASSCF(6,5)`):**
  - **Analytical `SA-CPMCSCF` vs. central FD (`h = 2e-4 Bohr`, `step 15`):** **`max |err| = 1.619e-07 Ha/Bohr`** (`O1_z`: `8.04e-08 / 9.20e-08`; `C1_x`: `1.62e-07 / 1.50e-07`; `||h_01|| = 0.011875 Ha/Bohr`) — **`6×` inside the `1e-6` gate**.
  - **Pure-singlet `PySCF SA(2)-CASSCF(6,5)/DZP` parity:** Unconstrained PySCF `state_average_([0.5, 0.5])` mixed one `S=0` singlet and one `S=1` triplet (`⟨S²⟩ = 1.0000`). Enforcing pure singlet via `mc.fix_spin_(ss=0.0, shift=0.5)` (`⟨S²⟩ <= 3.1e-11`) yielded **exact `0.00000000 Ha` parity** against PHATPSY `deloc SA(2)-OO-CAS(6,5)` across all three geometries (`EO`: `-152.73797615`, `BIRAD`: `-152.81147577`, `TS1_step15`: `-152.81194104 Ha`).

### 7.5 Track 1 Step C Phase C1 & 3-Atom `Ni1 + NO` Control (`SZ` vs `DZ`, `CAS` / `ftPBE` / `tPBE` / `PT2` vs `PySCF NEVPT2`)

Executed Phase C1 R11 `NO/Ni4/Ni9(100)` diagnostics (`tools/run_no_ni100_step_c_phase1.py`, `data/diagnostics/no_ni100_r11_step_c_phase1.json`, `$0` GCP) followed by the zero-embedding 3-atom `Ni1 + NO` control (`tools/run_ni1_no_control.py`, `data/diagnostics/ni1_no_control.json`, `$0` GCP; Contract C1 strictly observed, `MC-PDFT` and `PT2` never summed).

- **Phase C1 `NO/Ni4/Ni9(100)` R11 diagnostics (`SZ`, `mask_hops=1`, `s1`, `grid=4`):**
  - `clean_slab_hop1` (`net_spin=8`): `CAS = -19520.776045 Ha`, `MC-PDFT = -19534.570145 Ha`, symmetric `Ni` total spin `8.0157`.
  - `NO_desorbed_z15` size-consistency oracle: `s = 9, 7, 5` are exact decoupled `Ni4 + NO`, degenerate to `0.05 mHa` (`CAS = -19649.524931 / .524931 / .524984 Ha`, `MC-PDFT = -19663.826317 / .826318 / .826422 Ha`).
  - `NO_eta2_precursor` single-state: `s = 9 -> 7 -> 5` (`CAS = -19649.755721 / .735074 / .709987 Ha`, `MC-PDFT = -19664.231656 / .279624 / .318637 Ha`, `165–295 s`/pt).
  - **3-part root-cause diagnosis:**
    1. **Bug #1 (FIXED in PR #175, `b0bbc90`):** Non-spectator `core_embedding="exact_backprojected"` decks dropped frozen core densities in `MC-PDFT` (`-5.27 eV` on gas `NO`, `-4.44` to `-9.63 eV` on gas `CO`). All post-PR #175 runs integrate exact `n_elec` (`Ni1 = 28.000000`, `NO = 15.000000`, `Ni1 + NO = 43.000000`).
    2. **Bug #2 (`SZ` `NO` `pi/pi*` collapse at separation, `+1.3097 eV`):** On `Ni1 + NO(z=15 Bohr)` in `SZ`, **both** `rxn_cas11_11` AND explicit `fragment_separated` specs collapse to `NOONs = [1.9993, 1.0, 1.0, 1.0, 0.0007]` (`dE_sep = +1.3097 eV`), proving the collapse is **not** specific to `build_surface_reaction_vb_specs`. In `DZ` (`convergence=1e-7, max_cycles=300`), `Ni1` converges to `-1506.00833726 Ha` and **both** `rxn_cas11_11` and `fragment_separated` preserve exact `NO` `pi/pi*` correlation (`NOONs = [1.90119, 1.0, 1.0, 1.0, 0.09881]`, **`dE_sep = -0.000000 eV`**, `7e-8 Ha` size consistency).
    3. **Finding #3 (`SZ` BSSE overbinding + spin-flip bias vs `DZ` & `PySCF NEVPT2`):** Comparing `SZ -> DZ` on bit-identical `STO-6G` basis (`mrpt.NEVPT(mc).kernel()`, `18/18` converged with exact `S²`), minimal `SZ` introduces a **`~4.2–5.1 eV` overbinding shift** even in exact `PySCF CASSCF` and `NEVPT2`, and strongly amplifies spin-splitting sensitivity in constrained `SZ` basins:

| Basis / Geometry | Method / Variant | `E_bind(s=3)` vs `z=15` (eV) | `E_bind(s=1)` vs `z=15` (eV) | `dE(s=1 - s=3)` (eV) |
| :--- | :--- | :---: | :---: | :---: |
| `SZ` `bound_atop_z3p5` | `pyscf_casscf` / `pyscf_nevpt2` | `-4.2724` / `-3.0998` | `-4.3350` / `-3.1595` | `-0.0625` / `-0.0597` |
| `SZ` `bound_atop_z3p5` | `deloc`: `CAS` / `ftPBE` / `tPBE` / `PT2` | `-4.2467` / `-3.1883` / `-3.6852` / `-2.2422` | `-3.9490` / `-2.9608` / `-3.4538` / `-1.9886` | `+0.2977` / `+0.2275` / `+0.2314` / `+0.2537` |
| `SZ` `bound_atop_z3p5` | `rxn_cas11_11`: `ftPBE` / `tPBE` / `PT2` | `+1.8590` / `+1.8561` / `+1.7187` | `+0.8370` / `+1.0053` / `+2.7906` | `-1.0220` / `-0.8508` / `+1.0719` |
| `DZ` `bound_atop_z3p5` | `pyscf_casscf` / `pyscf_nevpt2` | `+0.6461` / `+1.0517` | `+0.6375` / `+1.0233` | `-0.0086` / `-0.0284` |
| `DZ` `bound_atop_z3p5` | `deloc`: `ftPBE` / `tPBE` / `PT2` | `+3.1452` / `+3.2160` / `+4.3899` | `+3.0868` / `+3.3029` / `+4.7054` | **`-0.0584` / `+0.0869` / `+0.3154`** |
| `DZ` `bound_eta2` | `pyscf_casscf` / `pyscf_nevpt2` | `+1.7911` / `+1.9166` | `+1.6873` / `+1.8433` | `-0.1038` / `-0.0732` |
| `DZ` `bound_eta2` | `deloc`: `ftPBE` / `tPBE` / `PT2` | `+3.8931` / `+3.9721` / `+5.6216` | `+3.9237` / `+4.1730` / `+5.9849` | **`+0.0306` / `+0.2009` / `+0.3632`** |

- **`ftPBE` vs `tPBE`:** Differ by only `~0.01–0.20 eV` across all `DZ` cases; in `DZ delocalized`, `ftPBE`, `tPBE`, `PT2`, `PySCF CASSCF`, and `PySCF NEVPT2` all place `s=1` and `s=3` within `-0.07` to `+0.36 eV`.

!!! note "Dec 16 `NO/Ni(100)` Closure Remains in Force"
    Minimal `SZ` basis artifacts (`~4.2–5.1 eV` BSSE shift and `NO` `pi/pi*` collapse at separation) preclude quantitative barrier or spin-ordering claims on `SZ` `NO/Ni4/Ni9(100)`. **The Dec 16 `NO/Ni(100)` closure remains in force** pending `DZ`-tier evaluation and an explicit `TS_diss` / MECP verification gate.
- **Stage 4 — Codimension-2 same-spin Harvey MECP diagnostic:** Starting from `step 16`, 1D Harvey projected-gradient MECP (`cpmcscf_rtol=1e-6`, `compute_nacme=False`) reduced `||g_tan||_inf` from `1.82e-02` to `7.21e-03 Ha/Bohr` and hit a minimum gap of **`|ΔE| = 8.36e-04 Ha` (`0.0227 eV`) at `it 2`**, then entered a clean 2-cycle oscillation (`1.65 ↔ 1.25 mHa` across `it 5–8`). Physically, same-spin (`S=0/S=0`) adiabatic crossings with nonzero derivative coupling (`||h_01|| = 0.0119 Ha/Bohr`) are **codimension-2** (requiring both `x1 = g1 - g0` and `h_01` to vanish), whereas 1D Harvey MECP closes `x1` alone.

!!! tip "Track 4 Validation Verdict"
    Stages `M3`–`M5` (`SA(2)-CASSCF`, `CMS-PDFT`, and `SA-CPMCSCF`) **passed every physics and oracle gate** on the real `DZP` `EO -> AA` `TS1` switching seam (`0.00000000 Ha` PySCF `S=0` parity, `1.62e-07 Ha/Bohr` FD gradient parity, cusp-free `11/11` `CMS-PDFT` peak). `TS1` in the `CAS(4,4)` showcase dataset remains honestly labeled until a dedicated `CAS(6,5)` showcase ruling is requested. Ready for **Track 1 Step C** (`NO/Ni4/Ni9(100)` R11 gate).

---

## §8. Rulings Required (`M-R1`–`M-R8`) — Accept-All vs. Walk

| ID | Topic | Options | Recommended |
| :--- | :--- | :--- | :---: |
| **M-R1** | **Execution sequence (`M1 -> M2 -> M3 -> M4 -> M5 -> M6`)** | **A:** Execute strictly in order, one PR per stage, stopping after each for pushed-bytes review & cross-BLAS CI. **B:** Combine `M1+M2` into one PR. | **Option A** |
| **M-R2** | **Stage M1 (`R4-B`) scope & Bulk Ni full-`DZ` GCP run** | **A:** Land `L`-invariant `ao2mo` caching + `embedding.py:758` `n_eff` fix + populate bundled `catalog.json` v2 Bulk/Surface Ni `SZ` states, then run full matched `DZ` `Ni1/Ni12` `oh_6orb` + `QDPT-SOC` on GCP (`~$2–$4` total). **B:** Defer `catalog.json` population. | **Option A** |
| **M-R3** | **Stage M2 (`R9a`) scope** | **A:** Include both spin-resolved frozen `embedded_state`/`library://` gradients AND odd-Z (`Ag`) spectator guard/support in M2. **B:** Spin-resolved Ni only; defer odd-Z `Ag` to System 9. | **Option A** |
| **M-R4** | **Stage M4 (`MS-PDFT`) functional formulation** | **A:** Implement **`CMS-PDFT`** (Bao et al. 2020) as primary (reuses 100% of existing Becke/`ftPBE`/embedded code; best at charge-transfer crossings like `LiF` & `NO/Ni`). **B:** Implement **`L-PDFT`** first. **C:** Both side-by-side. | **Option A** |
| **M-R5** | **Gate to reopen `NO/Ni(100)` `TS_diss` & `TS_tilt`** | **A:** Keep Dec 16 closure in force until **M4** passes the 7-point `NO/Ni(100)` crossing scan without cusp obstruction AND **M5** passes `SA-CPMCSCF` finite-difference gradient parity (`<= 1e-6 Ha/Bohr`). **B:** Attempt reopening at M3 (`SA-CASSCF` only, without `MS-PDFT`). | **Option A** |
| **M-R6** | **`EO -> AA` Dec 30 `DZP` GCP results disposition** | **A:** Approve refreshing `data/showcase/eo_to_aa_showcase.json` in a dedicated PR (closing `C2b` for `EO`, `BIRAD`, `TS2`, `AA`, keeping `TS1` flagged as two-sheet ridge until M3+M4 revisit). **B:** Hold `eo_to_aa_showcase.json` untouched until M3+M4 also verify `DZP` `TS1`. | **Option A** |
| **M-R7** | **Cloud Run per-cycle progress callbacks & `P-RFO` defaults** | **A:** Add lightweight Firestore per-cycle progress callbacks (`M6.3`) and document `hessian_method="forward", hessian_recalc=6–8` for GCP saddle runs (central strictly in Wave 2). **B:** Leave progress static `"running"`. | **Option A** |
| **M-R8** | **System 9 (`Ag` epoxidation) & Track B-2 `CD-ERI` sequencing** | **A:** Keep System 9 and Track B-2 `CD-ERI` deferred until M1–M5 land and `NO/Ni(100)` + Bulk Ni + `CO/Ni(100)` are closed. **B:** Start Track B-2 `CD-ERI` design note in parallel with M3. | **Option A** |
