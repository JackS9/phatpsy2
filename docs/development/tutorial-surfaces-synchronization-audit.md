# Tutorial Surfaces Synchronization Audit (Rungs 1–4)

**Status:** COMPLETE (Rungs 1–4) — Audit completed and ruled on by Jack (2026-12-17) against `origin/master` (`fb8be80`, Merge PR #107). Prompt A merged (PR #108, `1ad4e61`); landing page merged (PR #109, `adff5ec`); Prompt B merged (PR #110, `5b16f3d`); Prompt C (Rung 4 H2O OO + EO→AA page + prestash refresh 03/11) completed against `5b16f3d` (2026-12-18).

**Note:** This development record is intentionally excluded from `mkdocs.yml` navigation.

## §0. Scope & Rulings (2026-12-17)

**Scope:** Showcase ladder rungs 1–4 across four surfaces — Notebooks (`notebooks/`), Console examples (`phatpsy/api/app.py`, `phatpsy/api/console/`), GitHub Pages (`docs/`, `mkdocs.yml`), and codebase/datasets (`examples/`, `data/`):

1. **Rung 1:** N2 / CO
2. **Rung 2a / 2b:** NO (standalone) + LiF diabatic crossing primer (rung 2b)
3. **Rung 3:** EO → AA
4. **Rung 4:** H2O OO (orbital-optimized dynamic correlation)

**Jack's rulings (2026-12-17):**

- **Rung 1:** LVB-first canonical decks (`LocalizedVB`/`MaskedVB` primary; legacy `PhatpsyDriver` labeled comparison) — *Prompt B*.
- **Rung 2a:** Standalone NO (notebook, `examples/NO_localized_vb.yaml` if needed, MkDocs page, Console registration) — *Prompt B*.
- **Rung 4:** Add H2O OO (`examples/H2O_localized_vb.yaml`, H2O OO notebook section, Console example) — *Prompt C*.
- **Routine bundle:** Approved — *Prompt A*.
- **Console OO UI:** YAML-only documented for now — *Prompt C*.
- **Audit report:** Committed first in `docs/development/` (not in MkDocs nav) — *Prompt A*.

**Execution-claims invariant:** Notebooks are read-first with precomputed outputs; live execution is Console/local only. The Fortran 2018 core never runs in the browser (JupyterLite/Pyodide cannot).

---

## §1. Executive Summary

| Check | Status | Headline Finding |
| :--- | :--- | :--- |
| **Execution claims (no Fortran-in-browser)** | **PASS** | Zero mentions of JupyterLite, Pyodide, or WebAssembly/WASM across `docs/`, `README.md`, `notebooks/README.md`, `phatpsy/api/console/`, and all audited notebooks. All browser references describe Three.js/HTML viewers or the local FastAPI Console (`127.0.0.1:8000`). |
| **Notebooks precomputed outputs** | **PASS (with CI gap)** | Every audited notebook (`01`–`04`, `09`–`12`, walkthrough) has `100%` of its code cells populated with committed outputs. `notebooks/12_LiF_Diabatic_Crossing.ipynb` was missing from `.github/workflows/notebooks.yml`. |
| **Deck & surface parity** | **DRIFT (blocking)** | `01_N2`, `02_CO`, and `03_H2O` build decks inline instead of loading `examples/*.yaml` and lead with legacy `PhatpsyDriver` (`phatpsy_scf`). No standalone notebook exists for Rung 2a (NO); no notebook, deck, or Console entry exists for Rung 4 (H2O OO). |
| **MkDocs / GitHub Pages accuracy** | **DRIFT (misleading)** | `docs/index.md` still stated *"no dynamic correlation yet"*. `docs/user/yaml/examples.md` cited a stale N2 energy (`-109.8930 Ha`) and non-canonical decks. `docs/user/mc_pdft.md` and `docs/user/pair_domain_pt2.md` referenced invalid `core_embedding: exact_integral` and nonexistent `h2o_vb.yaml` / `eo_vb.yaml`. |
| **Console parity** | **DRIFT (misleading)** | Only LiF is registered in `CONSOLE_DIABATIC_EXAMPLES`; all other examples are raw top-level `examples/*.yaml` listings via `/api/v1/examples`. Console hid LiF's `diabatic_crossing_bohr` and framing caveat, and has no form controls for OO-MC-PDFT / OO-PT2 / `mask_hops`. |
| **Stale prestash commit** | **NOTE** | Prestash JSONs (`01`, `02`, `03`, `11`) were verified against commit `d36cd5e` (2026-12-10), prior to PR #107 (`fb8be80`, spectral block-Fock preconditioner in OO-PT2/OO-MC-PDFT). |

---

## §2. Worked Template Entry — Rung 2b: LiF Diabatic Crossing (`LiF`)

- **System & identity:** Lithium fluoride (`LiF`, 12 electrons, singlet), two strictly 1-center diabats: `ionic_li_plus_f_minus` (`Li+ F-`, closed-shell) and `covalent_li_f_hl` (`Li. F.`, Heitler–London singlet). Reference equilibrium geometry `Li1: [0, 0, 0]`, `F1: [0, 0, 2.955]` Bohr; scan grid `26` points across `R = 2.5–16.0` Bohr.
- **Surfaces checked:**
  - Codebase / dataset (source of truth): `examples/LiF_ionic_localized_vb.yaml`, `examples/LiF_covalent_localized_vb.yaml`, `data/diagnostics/lif_diabatic_series.json`, `tests/test_lif_diabatic_crossing.py`.
  - Notebook: `notebooks/12_LiF_Diabatic_Crossing.ipynb` (11 cells, 5/5 code cells executed).
  - Console: `phatpsy/api/app.py` (`CONSOLE_DIABATIC_EXAMPLES`), `phatpsy/api/console/console.js`, `phatpsy/visualizer.py`.
  - MkDocs: `docs/user/lif_diabatic_crossing.md`.
- **Inputs & registration:** Console points at the exact same dataset (`data/diagnostics/lif_diabatic_series.json`) and both reference decks (`LiF_ionic_localized_vb.yaml` default, `LiF_covalent_localized_vb.yaml` companion). Notebook loads the same two decks and dataset. *Minor method-config note:* `LiF_ionic_localized_vb.yaml` sets `vb_wavefunction: cas` and both decks set `max_cycles: 400`, whereas `lif_diabatic_series.json` provenance records `ionic_method: "pp"` and `maxiter: 200` (equivalent for closed-shell 0-active-orbital singlet; `maxiter` is recorded in `non_default_settings`).
- **Expected outputs & tolerance mechanism:**
  - `R_c = 6.764081 Bohr` (bracket `[6.75, 6.80]`), `|V_12(R_c)| = 0.022888 Ha` (`0.6228 eV`, `2|V_12| = 1.2456 eV`), min adiabatic gap `0.036783 Ha` (`1.0009 eV`) at `R = 8.000 Bohr`, `w_ion = 0.9950` (`2.955`), `0.5036 -> 0.4908` (`[6.75, 6.80]`), `0.0001` (`14.0`).
  - **Tolerance mechanism (`tests/test_lif_diabatic_crossing.py`):**
    1. Closed-form 2×2 Löwdin + `eigh`: `max(1e-12, 128 * eps * |scale|)` (~`3e-12 Ha` at `|E| ~ 107 Ha`, covering 1–2 ULP Accelerate vs OpenBLAS rounding).
    2. Live single-point regeneration (BFGS, central FD `h=1e-6`, `gtol=1e-6`): `_REGEN_ENERGY_TOL_HA = 1.0e-6 Ha`, `_REGEN_COUPLING_TOL = 1.0e-5` (matches optimizer stopping precision after observed `1.16e-8 Ha` OpenBLAS SIMD dispatch shift on commit `3cfdc59`).
- **Framing honesty:** Preserved in dataset `description`, Notebook 12, and `docs/user/lif_diabatic_crossing.md` (`R_c = 6.764 Bohr` vs `~13.7 Bohr` experimental, `ADF-DZ` chosen as smallest basis binding `F-`, `~2.1 eV` missing differential dynamic correlation in `F-`). Surfaced in Console UI and standalone HTML scrubber in Prompt A.
- **Execution claims:** Read-first notebook with precomputed dataset/outputs; live regeneration opt-in via `PHATPSY_RERUN_LONG_CELLS=1` (`tools/generate_lif_diabatic_series.py --workers 4`, ~25 s). Added to `.github/workflows/notebooks.yml` in Prompt A.

---

## §3. Master Drift Table (Rungs 1–4 + Cross-Cutting)

| Rung / System | Surface | Mismatch | Severity | Source of Truth | Proposed Fix | Ruling / Track |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Rung 1: N2** | Notebook (`01_N2_dinitrogen.ipynb`) | Builds `deck_n2` inline via `build_diatomic` (`DZP`) and runs legacy `PhatpsyDriver` primary; `examples/n2.yaml` never loaded. `LocalizedVB` (`DZ`) only in cell 21. | **blocking** | `examples/N2_localized_vb.yaml`, `examples/n2.yaml` | Loaded canonical decks; made `LocalizedVB` (`DZ`, `bond_local`, `prolate`) primary (Part I), labeled legacy `PhatpsyDriver` (`DZP`) comparison (Part II), updated summary table & audience-spec prose. | Fixed (**Prompt B**, `adff5ec`, 2026-12-17) |
| **Rung 1: N2** | MkDocs (`docs/user/getting-started/tour.md`) | Calls 3 methods equivalent, but `n2.xyz` used `z = ±0.5472 Å` (`2.0681 Bohr`) instead of `2.0744 Bohr` (`1.0977 Å`), and `-b DZ` while Methods 1 & 3 used `examples/n2.yaml`. | **misleading** | `examples/n2.yaml` (`R = 2.0744 Bohr`) | Update `n2.xyz` to `±0.54886 Å` (`2.0744 Bohr`) and align basis/note. | Fixed (**Prompt A**) |
| **Rung 1: N2** | MkDocs (`docs/user/yaml/examples.md`) | Stated `2.0744 Bohr ≈ 1.094 Å` (actually `1.0977 Å`). Inline YAML differed from `examples/n2.yaml`. Cited stale `-109.8930 Ha` and virial `2.0441`. | **misleading** | `examples/n2.yaml`, `notebook_01_n2_prestash.json` | Sync snippet to `examples/n2.yaml`; remove stale `-109.8930 Ha` and document current SCF/LVB reference with tolerance. | Fixed (**Prompt A**) |
| **Rung 1: N2** | MkDocs (`docs/user/yaml/examples.md`) | `symmetry_op: -2` vs `examples/n2.yaml` `-1`. Duplicate `## 5.` heading. | **cosmetic** | `examples/n2.yaml` | Align `symmetry_op: -1` and renumber to `## 6.`. | Fixed (**Prompt A**) |
| **Rung 1: N2** | Codebase (`examples/n2.yaml`) | Title says `(Exp: -109.15)` (exact non-rel N2 `~-109.542 Ha`); no `control:` block. | **cosmetic** | `phatpsy/benchmarks.py` | Updated title to `'Dinitrogen (N2), R=2.0744 Bohr, N(4S) + N(4S)'` (synced to `docs/index.md`, `tour.md`, `examples.md`); added `examples/N2_localized_vb.yaml` with explicit `control:` block while keeping `n2.yaml` shared across engines. | Fixed (**Prompt B**, `adff5ec`, 2026-12-17) |
| **Rung 1: N2** | Docs / Notebooks (`docs/science/model_potentials.md`) | `R_e ≈ 2.35 Bohr, E = -108.9287 Ha` vs `01_N2` `2.3286 Bohr` / walkthrough `2.3287 Bohr`. | **cosmetic** | `notebook_01_n2_prestash.json` | Note coarse scan vs BFGS optimum in Prompt B/routine note. | Deferred / low |
| **Rung 1: N2 / CO / H2O** | Notebooks (`01`, `02`, `03` cell 3) | Prints `Total Electronic Energy` for `state.total_energy` (includes `V_nn`); calls `DZP` the default STO basis without distinguishing `build_diatomic` (`DZP`) from `ControlConfig.localized_vb` (`ADF-TZP`). | **cosmetic** | `phatpsy/schema.py`, `phatpsy/builder.py` | Fixed in `01_N2`, `02_CO` (**Prompt B**), and `03_H2O` (`Total Energy (incl. V_nn)` + explicit `DZP` vs `DZ` convention notes, **Prompt C**). | Fixed (**Prompt B** & **Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 1: CO** | Notebook (`02_CO_carbon_monoxide.ipynb`) | Does not load `examples/CO.yaml`; builds inline and runs legacy `PhatpsyDriver` primary; `LocalizedVB` only in cell 23. | **blocking** | `examples/CO_localized_vb.yaml`, `examples/CO.yaml` | Added `examples/CO_localized_vb.yaml`; loaded canonical decks (`C1`/`O1` IDs aligned); made `LocalizedVB` (`DZ`) primary (Part I), labeled legacy `PhatpsyDriver` (`DZP`) comparison (Part II). | Fixed (**Prompt B**, `adff5ec`, 2026-12-17) |
| **Rung 1: CO** | MkDocs (`docs/user/yaml/examples.md`) | Inline CO YAML used shifted coordinates `[0,0,-1.218]` / `[0,0,0.914]` and omitted `valence_config`. | **misleading** | `examples/CO.yaml` | Sync snippet to `examples/CO.yaml`. | Fixed (**Prompt A**) |
| **Rung 2a: NO** | Notebooks, MkDocs, Console | No standalone NO tutorial notebook, MkDocs page, or Console curated example; `examples/NO.yaml` never loaded by any notebook. | **blocking** | `examples/NO_localized_vb.yaml`, `examples/NO.yaml`, `stage1_gas_benchmarks.json` | Added `examples/NO_localized_vb.yaml` (`DZP/STO-6G`, `R = 2.1747 Bohr`, explicit `net_spin: 1` / `physical_net_spin: 1`), `notebooks/13_NO_open_shell_radical.ipynb`, `docs/user/no_open_shell_radical.md`, and Console `CONSOLE_TUTORIAL_EXAMPLES` / `/console/tutorial-examples` registration (`no_open_shell_radical`) + tests. | Fixed (**Prompt B**, `adff5ec`, 2026-12-17) |
| **Rung 2b: LiF** | CI (`.github/workflows/notebooks.yml`) | `notebooks/12_LiF_Diabatic_Crossing.ipynb` missing from `NOTEBOOKS` array (still said 12 notebooks). | **blocking** | `notebooks/12_LiF_Diabatic_Crossing.ipynb` | Add notebook 12 and update count to 13. | Fixed (**Prompt A**) |
| **Rung 2b: LiF** | Console (`console.js`, `app.py`) & Visualizer (`visualizer.py`) | `console.js` ignored `diabatic_crossing_bohr`; neither Console nor scrubber showed LiF caveat (`R_c = 6.764` vs `~13.7 Bohr` expt, `ADF-DZ`, `~2.1 eV` missing correlation in `F-`). | **misleading** | `data/diagnostics/lif_diabatic_series.json` | Expose `description` in `/console/diabatic-examples`, display `diabatic_crossing_bohr` and caveat banner in Console and HTML scrubber. | Fixed (**Prompt A**, code-touching) |
| **Rung 2b: LiF** | Codebase / Dataset (`LiF_ionic_localized_vb.yaml` vs JSON) | Ionic YAML `vb_wavefunction: cas`, `max_cycles: 400` vs JSON `ionic_method: "pp"`, `maxiter: 200` (equivalent for closed-shell singlet). | **cosmetic** | `tools/generate_lif_diabatic_series.py` | Documented equivalence in `docs/user/lif_diabatic_crossing.md`. | Fixed (**Prompt A**) |
| **Rung 2b: LiF** | Console (`console.js:18`) | Note states `(only 'cas' supported on masked_vb)`, while `LiF_covalent_localized_vb.yaml` uses `masked_vb` + `pp`. | **misleading** | `phatpsy/vb_driver.py` | Updated `console.js:18` to clarify `MaskedVB` via `POST /api/v1/vb` supports `'cas'` only; `'pp'`/`'hl'` are only on the 1c diatomic `LocalizedVBModel` path (`vb_driver.py:2405`). | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 3: EO→AA** | MkDocs (`docs/user/`) | No dedicated `EO → AA` user tutorial page. | **misleading** | `data/eo_to_aa_localized_vb/summary.json`, `04_EO_to_AA_isomerization.ipynb` | Added `docs/user/eo_to_aa.md` linking all 5 localized-VB decks, `summary.json`, and Notebook 04; wired into `mkdocs.yml`, `docs/user/index.md`, and `docs/user/tutorials/index.md`. | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 3: EO→AA** | Codebase (5 `EO`/`AA` `*_localized_vb.yaml` decks) | `control.default_basis: ADF-TZP` despite `SZ/STO-6G` title and per-atom `basis: SZ`. | **misleading** | `data/eo_to_aa_localized_vb/summary.json` | Set `default_basis: SZ` on all 5 `*_localized_vb.yaml` decks. | Fixed (**Prompt A**) |
| **Rung 3: EO→AA** | Notebook (`11_Dynamic_Correlation...`, cell 3) | Prints YAML with stale title `SZ/STO-6G Minimum` after overriding basis to `DZ`. | **cosmetic** | `examples/EO_localized_vb.yaml` | Updated `deck.title` to `Ethylene Oxide (Localized VB CAS(4,4) DZ/STO-6G)` in cell 3 and re-executed Notebook 11. | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 3: EO→AA** | MkDocs (`docs/user/pair_domain_pt2.md:184`) | Lists Stage 2b MC-PDFT (`tPBE`) `EO → TS1` `DZ` gap as `-6.1 kcal/mol` vs `-5.989` (`-5.99`) in `mc_pdft_validation.json`. | **misleading** | `data/diagnostics/mc_pdft_validation.json` | Update `-6.1` → `-5.99` (and `46.2` → `46.20`). | Fixed (**Prompt A**) |
| **Rung 3: EO→AA** | Notebook (`04_EO_to_AA_isomerization.ipynb`) | 12.0 MB file size due to embedded WebGL outputs. | **cosmetic** | `notebooks/04_EO_to_AA_isomerization.ipynb` | Keep for read-first preview unless GitHub rendering fails. | Noted |
| **Rung 3 / 4: OO** | MkDocs (`docs/user/mc_pdft.md:159`) | Described `lbfgs_pdft_fock` as diagonal PDFT-Fock preconditioning; PR #107 moved to gauge-invariant spectral block-Fock (`diag_hess_blocks`). | **misleading** | `phatpsy/masked_trust_region.py`, `phatpsy/pair_domain_pt2_grad.py` | Update wording to spectral block-Fock preconditioner (`diag_hess_blocks`). | Fixed (**Prompt A**) |
| **Rung 3 / 4: OO** | MkDocs (`docs/user/mc_pdft.md:99`, `pair_domain_pt2.md:34`) | Cited invalid `core_embedding: exact_integral`. | **misleading** | `phatpsy/schema.py` | Replace with `exact_backprojected`. | Fixed (**Prompt A**) |
| **Rung 3 / 4: OO** | MkDocs (`docs/user/mc_pdft.md:220`, `pair_domain_pt2.md:173`) | Referenced nonexistent `h2o_vb.yaml` and `eo_vb.yaml`. | **misleading** | `examples/` | Point `eo_vb.yaml` → `examples/EO_localized_vb.yaml`; point `mc_pdft.md` CLI snippet to `examples/EO_localized_vb.yaml` (noting `h2o_vb.yaml` saved snippet / upcoming `H2O_localized_vb.yaml`). | Fixed (**Prompt A**; H2O deck in **Prompt C**) |
| **Rung 4: H2O OO** | Notebooks & Codebase | No H2O OO notebook, no `H2O_localized_vb.yaml`, no H2O OO prestash. Notebook 11 covers EO/TS1, not H2O. | **blocking** | `examples/H2O_localized_vb.yaml`, `phatpsy/mc_pdft.py`, `phatpsy/pair_domain_pt2_grad.py` | Added `examples/H2O_localized_vb.yaml`, Notebook 03 §9 (cells 18–19) demonstrating `OO-MC-PDFT` & `OO-PT2` with prestash cell 19, Console `h2o_orbital_optimized_correlation` registration, and `tests/test_h2o_console_registration.py`. | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 4: H2O** | MkDocs (`docs/user/yaml/examples.md`) vs `examples/H2O.yaml` | `xz`-plane `[1.430, 0, 1.107]` (`DZP`, `localized_vb`) vs `yz`-plane `[0, 1.430955, 1.108363]` (`phatpsy_scf`, `net_spin: -1`). | **misleading** | `examples/H2O_localized_vb.yaml`, `examples/H2O.yaml` | Standardized on **`yz`-plane** ($R_{\mathrm{OH}}=1.810\text{ Bohr}$, $\theta=104.48^\circ$) and **`DZ/STO-6G`** across `examples/H2O_localized_vb.yaml`, Notebook 03, `docs/user/yaml/examples.md` §6, `docs/user/mc_pdft.md`, and `docs/user/cli/index.md`. | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Rung 4: H2O OO** | Console (`console.js`, `index.html`) | No UI form controls for OO-MC-PDFT / OO-PT2 / `mask_hops`. | **misleading** | `docs/user/api/getting-started.md`, `phatpsy/api/console/console.js` | Documented in `console.js` `/api/v1/vb` note, `CONSOLE_TUTORIAL_EXAMPLES` (`oo_yaml_only: true`), and `docs/user/api/getting-started.md` that OO options are YAML-configured for now. | Fixed (**Prompt C**, `5b16f3d`, 2026-12-18) |
| **Cross-cutting** | MkDocs (`docs/index.md:7`) | Stated *"no dynamic correlation yet"*. | **misleading** | `docs/user/mc_pdft.md`, `docs/user/pair_domain_pt2.md` | Update to reflect opt-in `MC-PDFT`/`OO-MC-PDFT` and `pair_domain_pt2`/`OO-PT2`. | Fixed (**Prompt A**) |
| **Cross-cutting** | Notebooks README (`notebooks/README.md`) | Said "12 refreshed Jupyter notebooks" / "all 12 notebooks"; catalog lists 13. | **cosmetic** | `notebooks/` | Update 12 → 13. | Fixed (**Prompt A**) |
| **Cross-cutting** | Prestash datasets (`01, 02, 03, 11`) | Verified at `d36cd5e` (2026-12-10), before PR #107 (`fb8be80`). | **misleading** | `origin/master` (`5b16f3d`) | Refreshed `01` and `02` against `adff5ec` (**Prompt B**); refreshed `03` and `11` live at `THREADS=1` against `5b16f3d` post-PR #107 (**Prompt C**) with documented cross-BLAS tolerances (`<= 1e-5 Ha`, `<= 1e-4 rad`, `<= 1e-4` tail weight). | Fixed (**Prompt B** & **Prompt C**, `5b16f3d`, 2026-12-18) |
| **Cross-cutting** | MkDocs (`docs/user/index.md`) | Document Map missing links to `mc_pdft.md`, `pair_domain_pt2.md`, `api/getting-started.md`. | **cosmetic** | `mkdocs.yml` | Add rows to Document Map. | Fixed (**Prompt A**) |
| **Cross-cutting** | Root README (`README.md`) | Advertised legacy `.stdin` dual format; listed `gfortran (GCC 10+)` / `cmake 3.18+` vs `docs/index.md` (`gfortran >= 9`, `cmake >= 3.20`). | **misleading** | `AGENTS.md`, `CMakeLists.txt` (`3.18`), `docs/user/getting-started/install.md` (`gfortran >= 9`) | Align `README.md` to YAML-first and `gfortran >= 9` / `CMake >= 3.18` (and align `docs/index.md` / `install.md` CMake note). | Fixed (**Prompt A**) |

---

## §4. Coverage Statement

- **Checked:**
  - Codebase / datasets: `examples/{n2,N2_localized_vb,CO,CO_localized_vb,NO,NO_localized_vb,H2O,LiF_ionic_localized_vb,LiF_covalent_localized_vb,EO,EO_localized_vb,AA_localized_vb}.yaml`; `data/diagnostics/{lif_diabatic_series,mc_pdft_validation,notebook_01_n2_prestash,notebook_02_co_prestash,notebook_03_h2o_prestash,notebook_11_dynamic_correlation_prestash}.json`; `data/eo_to_aa_localized_vb/summary.json`; `data/no_ni100_dissociation/stage1_gas_benchmarks.json`; `data/validation_baselines/{manifest,eo_to_aa}.json`; `phatpsy/{schema,builder,mc_pdft,masked_trust_region,pair_domain_pt2_grad}.py`; `tests/{test_lif_diabatic_crossing,test_no_console_registration}.py`.
  - Notebooks: `01_N2`, `02_CO`, `03_H2O`, `04_EO_to_AA`, `09_Localized_VB`, `10_NO_dissociation`, `11_Dynamic_Correlation`, `12_LiF_Diabatic_Crossing`, `13_NO_open_shell_radical`, `phatpsy_driver_walkthrough`, `notebooks/README.md`, `.github/workflows/notebooks.yml`.
  - Console / API: `phatpsy/api/app.py`, `phatpsy/api/routes.py`, `phatpsy/api/console/{console.js,index.html}`, `phatpsy/visualizer.py`.
  - MkDocs / docs: `mkdocs.yml`, `docs/index.md`, `docs/user/{index,tutorials/index,getting-started/tour,yaml/examples,no_open_shell_radical,lif_diabatic_crossing,mc_pdft,pair_domain_pt2,api/getting-started,api/examples}.md`, `README.md`, `CMakeLists.txt`.
- **Excluded (and why):**
  - Rungs 5+ (`05_Bulk_Ni13`, `06_Ni100`, `07_NO_on_Ni100`, `08_hybrid_orbitals`, `Ag` clusters, slab sections of `10_NO_dissociation`) — outside rungs 1–4 scope.
  - `examples/backup_yaml/` — explicitly excluded from `/api/v1/examples`.
  - Live numerical re-execution during the initial audit — performed statically against committed datasets; notebook execution/prestash refreshes are tracked in Prompts B and C.
