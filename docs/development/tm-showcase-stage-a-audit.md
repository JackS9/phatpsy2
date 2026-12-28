# Stage A Audit: Transition-Metal Showcase (Bulk Ni, Ni(100) Slab, CO/Ni(100))

!!! info "Plan Status"
    - **Status:** Draft — Stage A Audit Report for Jack's Ruling (2026-12-23; read-only audit, no rewrites, no defaults changed, no production compute)
    - **Branch / Base:** `tm_showcase_stage_a` branched from `origin/master` (`3792a45`, Merge PR #137 `chore/joss-hygiene`)
    - **Plan Reference:** `tm-showcase-staged-plan.md` (goal stash; scope summarized in Stage A prompt)
    - **Scope:** Transition-metal showcase systems (**Bulk Ni**, **Clean Ni(100) Slab**, **CO-on-Ni(100)**) audited for showcase treatment matching the 6 completed small-molecule systems (`N2`, `CO`, `NO`, `LiF`, `H2O`, `EO -> AA`, landed in PRs #129–#135). Flagship **NO/Ni(100)** is audited strictly for shared infrastructure and inheritance; Ag epoxidation is out of scope.
    - **MkDocs Nav:** Intentionally excluded from `mkdocs.yml` navigation per plans-of-record convention.

!!! note "Audit Guardrails"
    This document is a **Stage A diagnostic audit only**. No notebooks, user docs, Console UI/registry code, YAML decks, defaults, benchmarks, or committed datasets were modified. Every file path, line number, AO count, timing, and numerical result is traced directly to committed bytes at `3792a45`. Unverified or absent experimental values, uncertainties, and definitions are explicitly marked **`source needed`** or **`missing`**. No unsupported computational-complexity scaling claims are made.

---

## §0. Preflight Summary

1. **`git fetch origin`**: succeeded cleanly (zero new remote commits ahead of `origin/master`).
2. **PR #137 confirmed in `origin/master`**: merge commit `3792a45` (`Merge pull request #137 from JackS9/chore/joss-hygiene`, containing `d413841`–`3d117bc`).
3. **Branch & HEAD**: `tm_showcase_stage_a` sits directly at `origin/master` (`3792a45`), clean working tree, zero rebase required.
4. **Small-molecule showcase baseline confirmed**: PRs #129–#135 established `phatpsy/presets.py`, `phatpsy/showcase_dataset.py` (schema `1.0`), `data/showcase/{n2,co,no,lif,h2o,eo_to_aa}_showcase.json`, `data/validation_baselines/experimental_benchmarks.json` (schema `2.0`), and burned down `HERITAGE_LINT_ALLOWLIST` and `CONVERGENCE_RECORD_ALLOWLIST` in `tools/check_tutorial_sync.py` to `frozenset()` for the 6 small systems.

---

## §A. Inventory of Decks, Datasets, Benchmarks & Surfaces

### A.1 Artifact Matrix (Bulk Ni, Ni(100) Slab, CO/Ni(100))

| System | Canonical Localized-VB Decks (`examples/`) | Heritage `phatpsy_scf` Decks (`examples/`) | Notebooks (`notebooks/`) | User Docs (`docs/user/`) | Console Registration (`phatpsy/api/app.py`) | Committed Datasets (`data/`) | Generator Scripts (`tools/`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bulk Ni** | **None** | `ni13.yaml` (1 active + 12 virtual, `net_spin=13`, dead `physical_net_spin=2`, no `control:` block) | `05_Bulk_Ni13_cluster.ipynb` (13 cells: Cells 1–10 heritage `phatpsy_scf`; Cell 12 prestash) | **None** (only generic `python/periodic-systems.md`) | **None** | `data/diagnostics/notebook_05_ni13_prestash.json` (1 cell); `data/ni_bulk_embedded.json` (frozen `phatpsy_scf` state) | `tools/ni_slab_and_chemisorption.py` (Stage 11 exploration script; does not write showcase JSON) |
| **Ni(100) Slab** | **None** *(clean `Ni2`, `Ni5`, `Ni4/Ni9` exist only inline in `tools/run_no_ni100_dissociation.py`)* | `ni16_100.yaml` (2 active + 10 virtual + 4 fixed bulk), `ni_100_slab.yaml` (duplicate of `ni16_100.yaml` + 10 explicit default `control:` keys), `ni9.yaml`, `ni9_100.yaml` (non-FCC `z=-2.72` AFM `max_cycles=10`) | `06_Ni100_clean_slab.ipynb` (13 cells: Cells 1–10 heritage `phatpsy_scf`; Cell 12 prestash) | **None** (only generic `python/periodic-systems.md`) | **None** | `data/diagnostics/notebook_06_ni100_prestash.json` (1 cell); `data/ni_{surf,sub}_embedded.json`; clean Ni references inside `data/no_ni100_dissociation/stage2_adsorption_sites.json` | `tools/ni_slab_and_chemisorption.py`; clean plaquette refs inside `tools/run_no_ni100_dissociation.py` |
| **CO/Ni(100)** | **None** *(built only programmatically in `phatpsy/benchmarks.py:965` and `docs/user/python/periodic-systems.md:160`)* | `CO_ni_100.yaml` (1 active `Ni1` + `C1`, `O1` + 8 fixed/virtual Ni reading `data/*_embedded.json`, `net_spin=9`, `R_NiC=3.59`, `R_CO=2.13`) | **None standalone** — buried in Cell 17 & Cell 19 of `07_NO_on_Ni100_flagship_chemisorption.ipynb` | **None standalone** — 1 code snippet in `docs/user/python/periodic-systems.md:160-194` + 1 CLI line in `docs/user/cli/index.md:362` | **None** | `data/diagnostics/notebook_07_no_ni100_prestash.json` (Cell 19); `data/diagnostics/co_ni100_energy_decomposition.{json,md}`; `data/diagnostics/env_virial_ni_systems.{json,md}`; `data/diagnostics/env_boundary_validation.{json,md}`; `data/validation_baselines/co_ni9.json` (heritage); `data/co_{c,o}_embedded.json` | `tools/ni_slab_and_chemisorption.py`, `tools/decompose_total_energy.py`, `tools/measure_env_virial_ni.py`, `tools/validate_env_boundary_curves.py` (**no** unified showcase generator) |

**Key contrast with the 6 small systems and flagship NO/Ni(100):**
- **Zero** `data/showcase/*_showcase.json` datasets exist for Bulk Ni, Ni(100), or CO/Ni(100).
- **Zero** canonical science-only localized-VB YAML decks exist in `examples/` for Bulk Ni, Ni(100), or CO/Ni(100) — in contrast to the **9** `masked_vb` decks for NO/Ni(100) (`examples/NO_Ni100_{top,bridge,hollow}_Ndown.yaml`, `NO_Ni100_hollow_Odown.yaml`, `NO_Ni100_eta2_precursor.yaml`, `NO_Ni100_dissociated_N_O.yaml`, `NO_Ni2_bridge_Ndown.yaml`, `NO_Ni5_1978_hollow_{N,O}down.yaml`).
- `examples/ni16_100.yaml` and `examples/ni_100_slab.yaml` are near-duplicates (identical 16-atom geometry; `ni_100_slab.yaml` adds a 10-key default `phatpsy_scf` `control:` block with `max_cycles: 70`).
- `examples/ni9.yaml` and `examples/ni9_100.yaml` place subsurface atoms at `(-2.72, -2.72, -2.72)` rather than FCC(100) `(-2.355, -2.355, -3.33)` and cap `max_cycles: 10`.

### A.2 Status of `Bulk_Ni` and `CO_on_Ni100` in Benchmarks

1. **`data/validation_baselines/experimental_benchmarks.json` (lines 539–586):**
   - `Bulk_Ni` and `CO_on_Ni100` were **not burned down** during small-molecule Stages 1–3.
   - All four entries in their `observables` dicts (`Bulk_Ni`: `lattice_constant_bohr`, `cohesive_energy_ev_atom`; `CO_on_Ni100`: `adsorption_energy_kcal_mol`, `co_frequency_shift_cm`) remain at `status: "uncertainty_unverified"` with `uncertainty: null`.
   - `Bulk_Ni` carries top-level keys `magnetic_moment_bohr_magneton: 0.616` and `work_function_100_ev: 5.22` with **no** `observables` metadata, citation, or uncertainty.
   - `CO_on_Ni100` carries `co_stretch_frequency_gas_cm: 2143.0` (experimental fundamental $\nu_0$, not harmonic $\omega_e = 2169.81\text{ cm}^{-1}$) and `co_stretch_frequency_adsorbed_cm: 2065.0`, with no coverage $\theta$ or temperature $T$ metadata.
   - There is **no** `Ni100_Slab` entry in `experimental_benchmarks.json`.
2. **`phatpsy/benchmarks.py`:**
   - `evaluate_bulk_ni_benchmark()` (`:233`), `evaluate_co_ni100_benchmark()` (`:265`), and `evaluate_ni100_slab_benchmark()` (`:349`) all invoke **heritage `PhatpsyDriver` (`phatpsy_scf`)** on `ni13.yaml`, `CO_ni_100.yaml`, and `ni_100_slab.yaml`.
   - `evaluate_bulk_ni_benchmark()` reports `cohesive_energy_per_atom_hartree = res.total_energy / 13.0` (which is total energy per atom, **not** cohesive energy!) and hardcodes `unpaired_electrons_per_atom: 2`.
   - `evaluate_ni100_slab_benchmark()` requests `res.get_embedded_atom("Ni1")` and `"Ni2"`, whereas `examples/ni_100_slab.yaml` names those atoms `Ni_surf_1` and `Ni_sub_1`.
   - Only `evaluate_co_ni100_blyholder_benchmark()` (`:965`) uses `run_localized_vb()` (`domain_mode="blyholder"`, `exact_joint_pk`, `DZP`, `pk_scale=1.0`), and it returns Blyholder CT decomposition (`delta_e_sigma_ev`, `delta_e_pi_ev`, `pi_share`), **not** adsorption energy $E_{\text{ads}}$, equilibrium geometry, or $\nu_{\text{CO}}$.

### A.3 Existing Results Traced to Committed Bytes

Every committed numerical result for Bulk Ni, Ni(100), and CO/Ni(100) at `3792a45` is traced below.

| Artifact (Committed Path & Commit) | Model / Method & Basis | Traced Values (Direct from Bytes) | Provenance & Defects |
| :--- | :--- | :--- | :--- |
| `data/diagnostics/notebook_05_ni13_prestash.json` (`d36cd5e`, 2026-12-10) | `exact_joint_pk_embedding_bulk_ni`, `DZP`, `mask_hops=0` | `E_rohf_ha = -1506.407900 Ha`, `lmin_bulk_exact = +0.079982`, `lmin_bulk_naive = -1.905644` | 1 cell only; **no** convergence record, **no** cohesive energy, **no** lattice constant, **no** magnetic moment |
| `notebooks/05_Bulk_Ni13_cluster.ipynb` Cells 3, 5, 7 (live outputs only; **no JSON**) | Heritage `phatpsy_scf` on `examples/ni13.yaml` (`pk_scale=1.0`) | `E_tot = -19579.380769 Ha`, `E/atom = -1506.106213 Ha`, `-V/T = 1.9977` (29 cyc), **`E_coh/atom = -17.56 eV` (`-405.0 kcal/mol`, unbound!)** vs expt `4.44 eV`, `M_s = +2.0000` on all 13 Ni | **Critical heritage defect:** Cells 1–10 are heritage `phatpsy_scf` showing unphysical `-17.56 eV/atom` repulsion next to `4.44 eV` expt |
| `data/diagnostics/notebook_06_ni100_prestash.json` (`d36cd5e`, 2026-12-10) | `exact_joint_pk_embedding_slab_ni100`, `DZP`, `mask_hops=0` | `lmin_slab_exact = +0.077940`, `lmin_slab_naive = -2.035252` | 1 cell only; **no** total energy, **no** convergence record, **no** surface energy/work function/relaxation |
| `notebooks/06_Ni100_clean_slab.ipynb` Cells 3, 5, 7 (live outputs only; **no JSON**) | Heritage `phatpsy_scf` on `examples/ni_100_slab.yaml` | `E_tot = -23839.426110 Ha`, `-V/T = 1.9988` (41 cyc), `SCLS = 5.49 eV` vs `0.20–0.60 eV` expt | **Critical defect:** Cell 7 prints `Validation Status: False (PASS)` on a `5.49 eV` vs `0.20–0.60 eV` SCLS miss |
| `data/diagnostics/notebook_07_no_ni100_prestash.json` (`d36cd5e`, 2026-12-10) | `exact_joint_pk_co_ni100_blyholder`, `DZP`, `R_NiC = 3.59`, `pk_scale = 1.0` | `lmin_exact = +0.077940` vs `naive = -2.035252`; `E_r0 = -1620.717916`, `E_r1 = -1620.729826`, `E_r2 = -1620.761386 Ha`; `dE_sigma = -0.3241 eV`, `dE_pi = -0.8588 eV` (`pi_share = 72.6%`) | Buried in Cell 19 of NO notebook; **no** convergence record, **no** $E_{\text{ads}}$, **no** geometry opt, **no** $\nu_{\text{CO}}$ |
| `data/diagnostics/co_ni100_energy_decomposition.{json,md}` (`8fd4716`, 2026-12-03) | `CO/Ni5` (`Ni1`+CO active + 4 spectators), `SZ`, `exact_joint_pk` (E3) vs `model_potential` (MP), `z = 3.20..8.50 Bohr` | At `z = 3.80 Bohr`: `E_tot(E3) = -6109.520753 Ha` (`dE_int = -17.491 mHa = -0.476 eV` vs `z=8.50`), `E_tot(MP) = -6113.225163 Ha` (`dE_int = -23.388 mHa`), `lmin(S_eff) = 0.188009`, sum-rule residual `0.00e+00 Ha` | Clean, byte-traced diagnostic (SCF on `embed_polyatomic_in_environment`); not a correlated VB/PDFT showcase rung |
| `data/diagnostics/env_virial_ni_systems.{json,md}` (`e22dddc`, 2026-12-03) | `CO/Ni(100)` (`z = 3.80 Bohr`, bracketed) | Full embedded `-V/T = 1.993727` (E3, active `1.971100`) and `1.994335` (MP, active `2.004758`), both PASS (`<= 0.05`) | Clean virial record; `SZ` basis only |
| `data/diagnostics/env_boundary_validation.{json,md}` (2026-12-03) | `CO/Ni(100)` `SZ`, E3 vs MP | `R_demote(1.0 mHa) = 7.52 Bohr`, `R_demote(0.2 mHa) = 7.57 Bohr`, `min lmin(S_eff) = 0.1880` | Clean held-out transfer test for Ni screening exponents |
| `data/validation_baselines/co_ni9.json` | Heritage `phatpsy_scf` on `CO/Ni9` (`R_CO=2.13`, `R_NiC=3.59`) | `E_tot = -13029.645118 Ha`, `-V/T = 1.9401`, `converged = True` (40 cyc) | Obsolete heritage baseline (`-V/T = 1.9401` fails `0.05` virial bound); references retired §1.2/§1.3 milestone |
| `data/no_ni100_dissociation/stage2_adsorption_sites.json` | Clean FM `MaskedVB` (`exact_backprojected`, `STO-6G`) | `Ni2_SZ = -3003.353141 Ha`, `Ni5_1978_SZ = -7508.002740 Ha`, `Ni4_Ni9_SZ = -19498.727636 Ha`, `Ni2_SZP = -3003.654987 Ha`, `Ni4_Ni9_SZP = -19501.197070 Ha`, `Ni2_DZP = -3011.670807 Ha` (all `converged=True`) | Directly reusable clean-plaquette references for Ni(100) and CO/Ni(100) |
| `notebooks/07_NO_on_Ni100_flagship_chemisorption.ipynb` Cells 3–13 (live outputs) | Heritage `phatpsy_scf` on `examples/NO_ni_100.yaml` | `SCF Converged: False` (40 cyc), `E_ads = +12050` (top) / `+10810` (bridge) / `+12240 kcal/mol` (hollow), `nu_ads = 55954.4 cm^-1` (`Delta nu = +53314.9 cm^-1`) | **Severe heritage pollution:** first 15/20 cells of NB07 display wildly unphysical `phatpsy_scf` outputs |

---

## §B. Basis Sets, Spin Models (FM/AFM), & Representation Audit

### B.1 STO Basis Sets Available for Ni, C, and O

Enumerated directly from `phatpsy/basis.py` and `phatpsy/data/{clementi,thakkar,adf}_sto.json`:

| Basis Tier | Source (`phatpsy/data/`) | Ni (`Z=28`) `nsto / msto / val_msto` | C (`Z=6`) `nsto / msto / val_msto` | O (`Z=8`) `nsto / msto / val_msto` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`SZ`** | `clementi_sto.json` (`SZ`) | `7 / 15 / 6` | `3 / 5 / 4` | `3 / 5 / 4` | Minimal STO; Ni valence = `3d(5) + 4s(1)` |
| **`SZP`** | `clementi_sto.json` + `POLARIZATION_PARAMETERS` (`basis.py:300-350`) | `8 / 18 / 9` | `4 / 10 / 9` | `4 / 10 / 9` | Adds `4p` ($\zeta=1.47$) on Ni; `3d` ($\zeta=2.20, 2.00$) on C, O |
| **`DZ`** | `clementi_sto.json` (`DZ`) | `14 / 30 / 12` | `6 / 10 / 8` | `6 / 10 / 8` | Double-zeta; Ni `4p` absent (critical for Ni–CO/Ni–Ni polarization) |
| **`DZP`** | `clementi_sto.json` + `POLARIZATION_PARAMETERS` | `15 / 33 / 15` | `7 / 15 / 13` | `7 / 15 / 13` | Project default (`schema.py:2109`); adds `4p` on Ni, `3d` on C/O |
| **`ADF-DZ`** | `adf_sto.json` (`DZ`) | `16 / 38 / 20` | `6 / 10 / 8` | `6 / 10 / 8` | ZORA-contracted; larger Ni valence manifold (`20` AOs) |
| **`ADF-TZP`** | `adf_sto.json` (`TZP`) | `18 / 42 / 21` | `9 / 19 / 17` | `9 / 19 / 17` | Polarized triple-zeta; feasible on `Ni1`–`Ni2`, heavy on `Ni4/Ni9` |
| **`ADF-TZ2P`** | `adf_sto.json` (`TZ2P`) | `19 / 49 / 28` | `10 / 26 / 24` | `10 / 26 / 24` | Prohibitive for `Ni4/Ni9` full ERI (`> 650` AOs) |
| **`ADF-QZ4P`** | `adf_sto.json` (`QZ4P`) | `30 / 84 / 56` | `15 / 43 / —` | `16 / 44 / —` | Atomic/diatomic oracle tier only |
| **`THAKKAR`** | `thakkar_sto.json` | `30 / 82 / 40` | `15 / 29 / —` | `15 / 29 / —` | Near-HF atomic reference; no polarization functions |

**Key basis observation for Ni:** In Clementi `SZ` and `DZ`, Ni has **no `4p` function** (`val_msto = 6` and `12`). Metallic $4s$–$4p$ hybridization and Ni–CO $\sigma$/$\pi$ polarization require at least `SZP` or `DZP` (`4p`, $\zeta=1.47$). Mixed basis (e.g. `DZP` on active Ni + CO, `SZ` on frozen spectator Ni — already used as `Ni4_Ni9_SZP_Ni_SZ_spec` and `DZP_NO_SZP_Ni` in `stage2_adsorption_sites.json`) is a proven lever to control `nao_full`.

### B.2 Ferromagnetic (FM) vs. Antiferromagnetic (AFM) Support

1. **Ferromagnetic (FM) localized VB (working & proven):**
   - `build_surface_plaquette_vb_specs()` (`phatpsy/vb_driver.py:1073-1190`) models each active Ni center in its atomic $3d^8 4s^2\,^3F$ valence configuration (`4` localized inactive orbitals + `2` active frontier orbitals, `2` $\alpha$ spins/Ni).
   - On clean `Ni_k`, FM (`net_spin = 2k`) collapses to a **single high-spin determinant `(2k, 0)`** (`1` determinant — zero CI bottleneck!).
   - On `CO/Ni_k` (closed-shell CO + FM `Ni_k`), `net_spin = 2k` keeps the same FM spin sector; adding CO $5\sigma/2\pi^*$ into the active space yields compact CI spaces (`CAS(2k+2, 2k+2)` or `CAS(2k+2, 2k+3)` with `M_s = k`).
   - **Physical caveat:** Localized atomic $3d^8 4s^2$ fixes the local moment at **`2.0 μ_B/atom`**, whereas experimental bulk FCC Ni is an **itinerant ferromagnet** with **`0.616 μ_B/atom`** (`~3d^{9.4} 4s^{0.6}`). A localized integer-occupation VB cluster **cannot** reproduce the `0.616 μ_B` itinerant band moment without fractional $3d$/$4s$ delocalization — this must be stated upfront as a fundamental model limitation, not hidden or tuned.
2. **Antiferromagnetic (AFM) support (limited & CI-expensive on large clusters):**
   - `phatpsy/spin.py` supports bipartite alternating (`up`/`down`) spin assignment and ferromagnetic-link frustration detection (`detect_ferromagnetic_links`, `:332`), used by heritage `ni9.yaml`/`ni9_100.yaml` (`net_spin=1`).
   - In `MaskedVB`, an AFM singlet (`net_spin = 0`, `k α / k β`) across `k` active Ni atoms with `2` active orbitals/Ni requires `CAS(2k, 2k)` (`C(2k, k)^2` determinants):
     - `Ni2`: `CAS(4, 4)` = `36` dets (trivial, seconds local — clean FM vs AFM singlet-triplet test!).
     - `Ni4` plaquette: `CAS(8, 8)` = `4,900` dets (cheap, seconds with Track A — clean FM vs AFM plaquette test!).
     - `Ni5`: `CAS(10, 10)` = `63,504` dets (feasible with Track A, minutes).
     - All-active `Ni13`: `CAS(26, 26)` $\approx 1.08 \times 10^{14}$ dets (infeasible; AFM on `Ni13` is only possible inside an embedded active core such as `Ni2`/`Ni4`).
   - **Gap:** `build_surface_plaquette_vb_specs()` currently hardcodes FM `NO`-specific rules; there is no `CO` or `AFM` builder helper yet (straightforward to add in Stage B without changing defaults).

### B.3 Cluster / Embedding Representation vs. Periodic Claims

**Hard architectural fact:** PHATPSY 2.0 is strictly a **finite-cluster and embedded-plaquette** quantum chemistry package (`docs/development/d4-flagship-scaling-plan.md:271`, `docs/development/spin-catalysis-flagship-acceptance-spec.md`). **No quantum solver** (`localized_vb`, `masked_vb`, `phatpsy_scf`) implements periodic boundary conditions (PBC), $k$-point sampling, Bloch functions, or Ewald summation.

**Audit of periodic framing defects in the repo:**
1. **`docs/user/python/periodic-systems.md`:** Titled *"Periodic Systems & Surface Slabs"* and documents `PeriodicCell.bulk()`, `build_supercell()`, `build_slab(..., vacuum=12.0, repeat=(2, 2))`, and `to_poscar()`/`to_cif()` without stating that `phatpsy/supercell.py` is a **crystallographic geometry builder only** and that `to_deck()` exports a **finite cluster** solved with open boundary conditions.
2. **`notebooks/05_Bulk_Ni13_cluster.ipynb` & `06_Ni100_clean_slab.ipynb`:** Compare finite-cluster total/orbital energies directly to periodic bulk FCC Ni cohesive energy (`4.44 eV`) and surface XPS SCLS (`0.20–0.60 eV`) without distinguishing finite-cluster vs. periodic-slab observables (e.g., cluster ionization potential $\neq$ periodic work function $\Phi_{(100)}$ due to the finite-size $1/R$ electrostatic shift; cluster edge atoms confound surface energy $\gamma_{(100)}$).
3. **Two distinct embedding architectures currently coexist in `phatpsy/embedding.py`:**
   - **`exact_joint_pk` (`embed_collinear_in_c4v_slab` / `embed_polyatomic_in_environment`):** Embeds 1 active Ni (+ CO) in `C4v` frozen `data/ni_{surf,sub,bulk}_embedded.json` spectators using 2-center ProlateGrid quadrature (`pk_scale=1.0`, $\lambda_{\min}(\tilde{S}_{\text{eff}}) > 0$). Used in NB05/NB06/NB07 prestashes and `evaluate_co_ni100_blyholder_benchmark()`. **Limitation:** Spectator states (`data/ni_*_embedded.json`) were generated by **heritage `phatpsy_scf`**, creating a hidden heritage dependency!
   - **`exact_backprojected` (`embed_from_full_integrals` via `sto_ng` multicenter integrals + Track B `memmap`):** Embeds an active plaquette (`Ni1`, `Ni2`, `Ni4`) inside frozen atomic-ROHF Ni spectators directly from first-principles STO-6G integrals — **zero heritage `phatpsy_scf` JSON files**, fully compatible with `MaskedVB`, analytical gradients, `MC-PDFT`/`OO-MC-PDFT`, `PT2`/`OO-PT2`, and PR #84 EDA. Used across the entire **NO/Ni(100)** flagship.

---

## §C. Memory / Compute per Rung (Local vs. GCP), Heritage Surfaces & Allowlists

### C.1 Measured Telemetry & AO / Memory Budget per System

Grounded directly in committed telemetry:
- **Track A (`data/diagnostics/track_a_ci_speedup.json`, `5db6011`):** On `NO_mol_tilted_S3` (`SZ`, `CAS(11,11)`, `108,900` dets, `THREADS=1`), symmetric Fortran `fci_apply_h_act_sym` + Ritz recycling cut cold cached OO-MC-PDFT gradient from `123.2 s` to **`22.18 s`** (`5.56×` speedup; `0.070 s/sigma` at `1` thread, `0.035 s/sigma` at `4` threads).
- **Track B (`data/diagnostics/track_b_out_of_core.json`, `3df44b8`):** On `NO_mol_tilted_S3` (`DZ`, `nao_full = 410`, `nao_act = 140`, `CAS(11,11)`, `THREADS=1`), streaming `eri_storage="memmap"` ran end-to-end in **`3.38 GB` peak RSS** (`743 MB` ERI disk + `1420 MB` AO cache disk, zero leftover scratch), taking **`9099.5 s` (`2.53 hr`)** total (`3937 s` embed + `4736 s` MaskedVB + `323 s` OO-MC-PDFT).

Exact AO counts and dense vs. packed `s8` / Track B `memmap` budgets for candidate TM showcase models:

| Model Cluster | Active / Spec | Basis | `nao_act` | `nao_full` | Dense Full ERI (`N^4 × 8 B`) | Active `s8` (`eri_eff_s8`) | Est. Single-Point Wall (`THREADS=1`) | Venue (Local vs. GCP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bulk Ni** `Ni1/Ni12` (embedded) | `1 / 12` | `SZ` | `15` | `195` | `11.6 GB` (streamed) | `0.06 MB` | `~1–3 min` (`1` det FM) | **Local** |
| **Bulk Ni** `Ni1/Ni12` (embedded) | `1 / 12` | `SZP` | `18` | `234` | `24.0 GB` (streamed) | `0.12 MB` | `~3–8 min` (`1` det FM) | **Local** |
| **Bulk Ni** `Ni1/Ni12` (embedded) | `1 / 12` | `DZ` | `30` | `390` | `185.1 GB` (`memmap`) | `0.86 MB` | `~45–90 min` (`memmap`) | **Local (overnight) / GCP** |
| **Bulk Ni** `Ni1/Ni12` (embedded) | `1 / 12` | `DZP` | `33` | `429` | `271.0 GB` (`memmap`) | `1.26 MB` | `~1.5–3 hr` (`memmap`) | **GCP** (or mixed `DZP/SZ`: `213` AOs, **local**) |
| **Ni(100)** `Ni4/Ni9` plaquette | `4 / 9` | `SZ` | `60` | `195` | `11.6 GB` (streamed) | `13.4 MB` | `~3–6 min` (FM `1` det) / `~10 min` (AFM `4.9k` dets) | **Local** |
| **Ni(100)** `Ni4/Ni9` plaquette | `4 / 9` | `SZP` | `72` | `234` | `24.0 GB` (streamed) | `27.7 MB` | `~10–20 min` (FM) | **Local** |
| **Ni(100)** `Ni4/Ni9` plaquette | `4 / 9` | `DZ` | `120` | `390` | `185.1 GB` (`memmap`) | `211.0 MB` | `~1.5–2.5 hr` (`memmap`) | **GCP** (or mixed `DZP/SZ`: `267` AOs, `~20 min` local) |
| **CO/Ni(100)** `CO/Ni1/Ni8` (atop) | `3 / 8` | `SZ` / `DZP` (mixed `SZ` spec) | `25` / `63` | `145` / `183` | `3.5` / `9.0 GB` | `0.4` / `16.2 MB` | **`~1–5 min`** (both `SZ` & mixed `DZP/SZ`) | **Local** |
| **CO/Ni(100)** `CO/Ni4/Ni9` (plaquette) | `6 / 9` | `SZ` | `70` | `205` | `14.1 GB` (streamed) | `24.7 MB` | `~10–25 min` (with OO-MC-PDFT) | **Local** |
| **CO/Ni(100)** `CO/Ni4/Ni9` (plaquette) | `6 / 9` | `SZP` | `92` | `254` | `33.3 GB` (`memmap`) | `73.4 MB` | `~25–45 min` | **Local / GCP** |
| **CO/Ni(100)** `CO/Ni4/Ni9` (plaquette) | `6 / 9` | `DZ` | `140` | `410` | `226.1 GB` (`memmap`) | `389.7 MB` | **`~2.5 hr`** (measured on `NO/Ni4/Ni9`) | **GCP** (`memmap`, `<= 4 GB` RAM) |
| **CO/Ni(100)** `CO/Ni4/Ni9` (plaquette) | `6 / 9` | `DZP` | `162` | `459` | `355.1 GB` (`memmap`) | `698.2 MB` | `~4–6 hr` (`memmap`) | **GCP** (note: `ROADMAP:246` GCP hosting not yet deployed) |

*Note on GCP status:* `ROADMAP.md:144` (`ROADMAP:246`, GCP deployment of PHATPSY 2.0) is **unchecked** (not yet deployed). Until GCP compute is stood up, any rung marked **GCP** must either run overnight locally via Track B `memmap` (feasible up to `DZ` `410` AOs in `3.4 GB` RSS) or use mixed active/spectator basis (`DZP` active / `SZ` spectator, `nao_full <= 297`, local-feasible).

### C.2 Heritage Surfaces & Allowlists Audit

1. **Heritage surfaces requiring retirement/quarantine:**
   - **Notebooks:** `05_Bulk_Ni13_cluster.ipynb` (Cells 1–10), `06_Ni100_clean_slab.ipynb` (Cells 1–10), `07_NO_on_Ni100_flagship_chemisorption.ipynb` (Cells 1–15). All three currently present heritage `phatpsy_scf` first and contain unphysical outputs (`-17.56 eV/atom` cohesive energy, `5.49 eV` SCLS with `False (PASS)`, `+12,050 kcal/mol` $E_{\text{ads}}$, `55,954 cm^-1` $\nu_{\text{NO}}$).
   - **Decks:** `examples/ni13.yaml`, `ni16_100.yaml`, `ni_100_slab.yaml`, `ni9.yaml`, `ni9_100.yaml`, `CO_ni_100.yaml`, `NO_ni_100.yaml`.
   - **Embedded states:** `data/ni_{bulk,surf,sub}_embedded.json` and `data/co_{c,o}_embedded.json` (generated by heritage `phatpsy_scf`; still referenced by `evaluate_co_ni100_blyholder_benchmark()` and `docs/user/python/periodic-systems.md:160`).
   - **Benchmarks:** `phatpsy/benchmarks.py` functions `evaluate_bulk_ni_benchmark`, `evaluate_ni100_slab_benchmark`, `evaluate_co_ni100_benchmark`, and `data/validation_baselines/co_ni9.json`.
2. **Allowlists (`tools/check_tutorial_sync.py`, `data/tutorial_sync_manifest.json`, `tools/lint_docs.py`):**
   - `SHOWCASE_HERITAGE_SCAN_FILES` (`check_tutorial_sync.py:1177-1189`) covers only the 6 small-molecule notebooks/docs; **zero** TM notebooks, docs, or decks are currently scanned.
   - `HERITAGE_LINT_ALLOWLIST` (`:1175`) and `CONVERGENCE_RECORD_ALLOWLIST` (`:1235`) are currently **empty (`frozenset()`)**. Adding TM showcase surfaces will require extending `SHOWCASE_HERITAGE_SCAN_FILES`, `CANONICAL_SHOWCASE_DECKS`, `YAML_LEVEL_KEY_ALLOWLIST`, `data/tutorial_sync_manifest.json`, and `_HERITAGE_DECK_RE` (to catch `ni13.yaml`, `ni16_100.yaml`, `ni_100_slab.yaml`, `CO_ni_100.yaml`, `ni9.yaml`, `ni9_100.yaml`) — with zero new permanent allowlist entries once rewritten.
   - `tools/lint_docs.py` maintains the MathJax 3 `tex-mml-chtml` allowlist (`:76`) and excludes `docs/development/**` (`:15`).
   - `phatpsy/api/app.py` (`CONSOLE_TUTORIAL_EXAMPLES`, `:39-125`): currently registers only the 5 small-molecule tutorial groups (+ LiF in `CONSOLE_DIABATIC_EXAMPLES`); **zero** TM examples are registered.

---

## §D. Experimental Benchmark Gaps & Observable Definitions

!!! warning "Missing Sources, Uncertainties & Definitions"
    Unlike the 6 small-molecule systems (burned down to ATcT / NIST / Mar 2026 sources with uncertainties in `experimental_benchmarks.json` schema `2.0`), **every** Bulk Ni, Ni(100) slab, and CO/Ni(100) observable either lacks an uncertainty/primary citation (`uncertainty_unverified`), lacks explicit thermodynamic/coverage definitions, or is **completely missing** from `experimental_benchmarks.json`.

| System | Observable | Repo Value (`experimental_benchmarks.json`) | Uncertainty & Citation Status | Required Physical Definition (Coverage, $T$, Slab vs. Cluster) | Gap Action Needed Before Stage B/C |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Bulk Ni** | Lattice constant $a_0$ (and $R_{\text{NN}} = a_0/\sqrt{2}$) | `3.524 Å` (`6.659 Bohr`, `R_NN = 4.709 Bohr`) | `uncertainty_unverified` (`CRC 97th Ed.`) | Must specify $T$ (`298 K` vs `0 K` extrapolated, $\Delta a_{\text{ZPE+therm}}$) and finite-cluster contraction vs. periodic FCC bulk | Source `0 K` + `298 K` $a_0$ with uncertainty; note finite-cluster contraction |
| **Bulk Ni** | Cohesive energy $E_{\text{coh}}$ | `4.44 eV/atom` (`102.4 kcal/mol`) | `uncertainty_unverified` (`CRC / Kittel`) | Must specify `0 K` vs `298 K`, ZPE correction, and isolated atomic reference (`3d^8 4s^2 ^3F` ground vs `3d^9 4s^1 ^3D` multiplet); cluster $E_{\text{coh}}(N)$ converges slowly as $N^{-1/3}$ | Source primary thermochemical value (`0 K` atomization enthalpy of FCC Ni) + uncertainty; define embedded binding energy vs. bulk $E_{\text{coh}}$ |
| **Bulk Ni** | Magnetic moment $\mu$ | `0.616 μ_B/atom` *(top-level only, no `observables` entry)* | **`source needed`** (missing citation & uncertainty) | Saturation magnetization ($T \to 0\text{ K}$): total `0.616 μ_B` vs. spin-only (`~0.55–0.56 μ_B`, $g \approx 2.2$); itinerant band moment vs. localized `3d^8 4s^2` (`2.0 μ_B`) | Source primary magnetization citation + spin/orbital split; frame localized `2.0 μ_B` honestly |
| **Ni(100) Slab** | Surface energy $\gamma_{(100)}$ | **`missing`** | **`missing` / `source needed`** | $\gamma = (E_{\text{slab}} - N E_{\text{bulk}})/(2A)$ (J/m² or eV/Å²); experimental values are polycrystalline/liquid-metal extrapolations (Tyson & Miller / de Boer), so periodic DFT (PBE/SCAN) oracles are needed for `(100)` facet-specific comparison. Finite clusters cannot directly yield $\gamma_{(100)}$ without edge-energy cancellation | Source experimental polycrystalline $\gamma$ + periodic DFT `(100)` reference; decide whether to report **cleavage/desorption site-formation energy** instead of $\gamma_{(100)}$ |
| **Ni(100) Slab** | Work function $\Phi_{(100)}$ | `5.22 eV` *(stored under `Bulk_Ni.work_function_100_ev`, no `observables` entry)* | **`source needed`** (missing citation & uncertainty) | UHV photoelectric/Kelvin-probe work function of clean `(100)` single crystal ($T$ stated); **cluster IP $\neq \Phi_{(100)}$** (image-charge $1/R$ finite-size offset) | Move to `Ni100_Slab`, source primary UHV measurement + uncertainty; explicitly caveat cluster IP vs. $\Phi_{(100)}$ |
| **Ni(100) Slab** | Interlayer relaxation $\Delta d_{12}/d_0$ | **`missing`** | **`missing` / `source needed`** | LEED / MEIS first-to-second layer contraction/expansion `%` at stated $T$ (clean Ni(100) is near-zero / slight contraction); requires relaxing top layer (`fixed=False`), not frozen-bulk slab | Source primary LEED/MEIS value + uncertainty; decide frozen vs. top-layer-relaxed geometry |
| **CO/Ni(100)** | Preferred adsorption site | `top (on-top)` | **`source needed`** (no primary LEED/HREELS citation) | **Coverage-dependent:** on-top is favored at low coverage $\theta \le 0.5\text{ ML}$ ($c(2\times 2)$); bridge sites populate at $\theta > 0.5\text{ ML}$ ($T$ stated). Finite cluster models the $\theta \to 0$ isolated-adsorbate limit | Source primary $c(2\times 2)$ LEED/HREELS/IRAS citation; state $\theta \to 0$ cluster correspondence |
| **CO/Ni(100)** | Adsorption energy $E_{\text{ads}}$ | `-30.0 kcal/mol` (`-1.30 eV`) | `uncertainty_unverified` (`Somorjai & Li 2nd Ed.`) | Must distinguish $\theta \to 0$ single-crystal adsorption calorimetry (SCAC) / isosteric heat $q_{\text{st}}(T)$ / TPD activation energy $E_d$ vs. `0 K` electronic $\Delta E_{\text{ads}} + \Delta\text{ZPE}$ | Source primary SCAC/TPD value at $\theta \to 0$ with uncertainty + ZPE correction |
| **CO/Ni(100)** | Adsorption geometry ($d(\text{Ni–C})$, $d(\text{C–O})$, tilt) | **`missing`** | **`missing` / `source needed`** | LEED / PhD / SEXAFS for $c(2\times 2)$-CO/Ni(100) on-top (`d(Ni-C)`, `d(C-O)`, upright vs. tilt, $T$ & uncertainty); note `CO_ni_100.yaml` uses `3.59 Bohr` (`1.90 Å`) and `2.13 Bohr` (`1.127 Å`) | Source primary LEED/SEXAFS geometry + uncertainties; compare optimized cluster $d(\text{Ni–C}), d(\text{C–O})$ |
| **CO/Ni(100)** | C–O stretch $\nu_{\text{CO}}$ & shift $\Delta\nu_{\text{CO}}$ | `2143.0 → 2065.0 cm^-1` (`-78.0 cm^-1`) | `uncertainty_unverified` (`Somorjai & Li 2nd Ed.`) | Must specify coverage ($\theta \to 0$ singleton IRAS/HREELS vs. $c(2\times 2)$ dipole-coupling blueshift of `~30–40 cm^-1`), $T$, and **harmonic $\Delta\omega$ vs. fundamental $\Delta\nu$** (anharmonicity partially cancels in $\Delta\nu$, not in absolute $\nu$) | Source $\theta \to 0$ singleton IRAS/HREELS value + uncertainty; report both $\omega_{\text{ads}}$ and $\Delta\omega = \omega_{\text{ads}} - \omega_{\text{gas}}$ from identical level |

---

## §E. Compromise Register Draft (All Pending Jack's Approval)

| ID | System(s) | Compromise | Expected Error Direction | Cheapest Quantitative Bound | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TM-C1** | All 3 TM systems | **Basis truncation:** `SZ` / `SZP` or mixed (`DZP` active / `SZ` spectator) instead of full `DZP` / `ADF-TZP` everywhere | Missing Ni `4p` in `SZ`/`DZ` underbinds Ni–Ni and Ni–CO $\sigma$-donation and distorts $d(\text{Ni–C})$; `SZ` overestimates BSSE (`+0.3–1.0 eV` overbinding if uncorrected, or underbinds $2\pi^*$ backbonding due to lack of diffuse $3d$/$2p$ tails) | Single-point `SZ → SZP → DZ → DZP(mixed)` ladder on `Ni1/Ni12` & `CO/Ni1/Ni8` (`< 15 min` local); `DZ` Track B `memmap` single point on `CO/Ni4/Ni9` (`~2.5 hr`) | pending Jack |
| **TM-C2** | All 3 TM systems | **Finite cluster + spectator embedding (`Ni1/Ni12`, `Ni4/Ni9`, `CO/Ni1/Ni8`) instead of periodic PBC slab** *(updated Stage 5: additive super-cycle rungs and clean-slab-seeded `CO/Ni(100)` frozen-spectator rungs eliminate the frozen atomic ROHF `3d^10` vs `3d^8 4s^2` spectator mismatch and price `ΔE_super` directly; open BCs remain)* | Eliminates long-range metallic screening and band dispersion; underestimates bulk cohesive energy $E_{\text{coh}}$ (cluster-size $N^{-1/3}$ deficit), shifts cluster IP relative to periodic $\Phi_{(100)}$, and can bias CO site preference (top vs. hollow) depending on active-plaquette symmetry (`Ni1` forces atop; `Ni4` allows top/bridge/hollow) | Size series `Ni2 → Ni4/Ni9 → Ni1/Ni12` (clean) and `CO/Ni1/Ni8` vs. `CO/Ni4/Ni9` (atop/bridge/hollow) at `SZ`/`SZP` (`~15–30 min` local), plus super-cycle / clean-slab-seeded rungs | approved (updated Stage 5) |
| **TM-C3** | All 3 TM systems | **Active-space truncation:** `2` active frontier orbitals/Ni (`3d^8 4s^2`) with `4` localized inactive valence orbitals/Ni + `[Ar]` core frozen (`exact_backprojected`) | Omits intra-atomic $3d$–$3d$ radial correlation (double-shell effect, requiring $4d$ virtuals) and core-valence $3s/3p$–$3d$ correlation; systematically underbinds $d$-rich covalent/backbonding interactions in bare VB (partially recovered by MC-PDFT / PT2) | Compare `CAS(2,2)` vs. `CAS(6,6)` on atomic Ni / `Ni2` and `CAS(8,10)` vs. `CAS(10,10)` on `CO/Ni4/Ni9` (`SZ`, `< 10 min` local) | pending Jack |
| **TM-C4** | All 3 TM systems | **Correlation level & safeguard-stopped OO:** Unrelaxed `MC-PDFT` (`ftPBE`, grid 4) as converged top rung + guard-stopped `OO-MC-PDFT` (`mask_hops=1`, `interpretability_rotation_guard` `0.50 rad` / `max_iter`) + mutually exclusive strict `OO-PT2` (`g=0.05`) cross-check (never summed, Contract C1) | Bare VB severely underbinds CO ($E_{\text{ads}}$ too weak, $\Delta\nu_{\text{CO}}$ too small); `ftPBE` recovers dynamic correlation (known DFT tendency to overbind hollow-site CO — the "CO/Pt(111) puzzle" — must be checked honestly on `Ni(100)`!); guard-stopped OO energies are non-stationary upper bounds to unconstrained OO-MC-PDFT | Report converged `mc_pdft` and guard-stopped `oo_mc_pdft_1hop` + strict `pt2`/`oo_pt2` side-by-side with `stop_reason` and `||g||_2` (per Stage 1 R5) | pending Jack |
| **TM-C5** | All 3 TM systems | **Frozen substrate geometry** (fixed FCC bulk lattice $a_0 = 6.659\text{ Bohr}$, $R_{\text{NN}} = 4.709\text{ Bohr}$; only adsorbate C, O coordinates relaxed for CO/Ni(100)) | Prevents computing clean Ni(100) interlayer relaxation $\Delta d_{12}/d_0$ and bulk equilibrium $a_0$ (unless 1D lattice-scaling scan is run); freezing substrate underestimates $E_{\text{ads}}$ slightly (`~0.02–0.05 eV` surface-relaxation energy) and shifts $\nu_{\text{Ni–C}}$ | 1D isotropic lattice scan on `Ni1/Ni12` / `Ni2` (`~10 min` local); 1D top-layer $z$-scan on `Ni4/Ni9` (`~15 min` local) | pending Jack |
| **TM-C6** | Bulk Ni, Ni(100), CO/Ni(100) | **Spin model:** Localized integer-spin FM `3d^8 4s^2` (`2.0 μ_B/Ni`) vs. itinerant bulk ferromagnet (`0.616 μ_B/Ni`) and AFM singlet (`net_spin=0`) | Overestimates local magnetic moment by `~3.2×` (`2.0` vs `0.616 μ_B`); favors high-spin exchange stabilization (`^3F` atomic bias) which can alter Ni–Ni binding and CO top-vs-hollow energy differences | Explicit FM vs. AFM comparison on `Ni2` (`CAS(4,4)`, `36` dets) and `Ni4/Ni9` (`CAS(8,8)`, `4,900` dets) at `SZ`/`SZP` (`< 15 min` local) | pending Jack |
| **TM-C7** | All 3 TM systems | **`STO-6G` Gaussian expansion & non-relativistic Hamiltonian** (no scalar relativistic / ZORA / spin-orbit) | `STO-6G` shifts total energies vs. exact STO (bounded `<= 0.04 kcal/mol` on light-atom barriers; untested on `3d` Ni cores, cancels largely in energy differences); omitting scalar relativity slightly expands Ni $4s$ and contracts $3d$ (`~0.02–0.05 Å` and `~0.1–0.2 eV` on $3d$–$4s$ promotion, which matters for Ni–CO backbonding) | Compare `STO-6G` vs. `STO-8G` on `Ni2` and `CO/Ni1` (`< 5 min` local); disclose non-relativistic Hamiltonian explicitly | pending Jack |

---

## §F. Ladder Design, Priced Localization, Scaling Feasibility & NO/Ni Inheritance

### F.1 One-Variable-per-Rung Ladder Design (Matching the 6 Small Systems)

Every rung changes **exactly one variable** (domain, basis, spin sector, orbital optimization, or dynamic correlation), obeys Contract C1 (MC-PDFT and PT2 never summed; `mask_hops=1` + `OO-PT2` forbidden), and records full `ShowcaseDataset` schema `1.0` provenance (`deck_hash`, `preset`, electronic `convergence` with `stop_reason`/`grad_norm`, `observables`, `interpretability`, `wall_time_s`, `tolerances`).

1. **System 1 — Bulk Ni (Embedded `Ni1/Ni12` Cuboctahedron + `Ni2` Dimer Calibration):**
   - *Rung 0 (`l0_strict_1c`, `SZ`):* Strictly 1-center active `Ni1` in `exact_backprojected` `Ni12` environment (`1` det FM) — baseline embedded-atom state + virial check.
   - *Rung 1 (`SZ → SZP → DZ → DZP_mixed`, FM):* Basis ladder holding geometry and embedding fixed; isolate Ni `4p` polarization (`SZ → SZP`, `DZ → DZP_mixed`) and 1D isotropic lattice-constant scan $E(a)$ vs. $a_0 = 6.659\text{ Bohr}$.
   - *Rung 2 (Spin check on `Ni2` & `Ni4/Ni9`, `SZP`):* FM (`2k` spins up) vs. AFM (`net_spin = 0`, `CAS(4,4)` / `CAS(8,8)`) at identical geometry and basis — quantifies spin-coupling energy without confounding basis.
   - *Rung 3 (Priced localization on `Ni2` / `Ni4/Ni9`):* `strict_1c → bond_local → delocalized (oo_cas)` at fixed `SZP` — reports signed localization price ($\Delta E_{\text{loc}}$ in mHa) and `own_atom_character`.
   - *Rung 4 (`+MC-PDFT ftPBE` grid 4, and mutually exclusive `+PT2` cross-check):* Dynamic correlation on top of Rung 1/3; reports embedded binding energy vs. isolated Ni($^3F$), virial ratio, and honest disclosure of `2.0` vs. `0.616 μ_B`.
   - *Live compromise lane:* `Ni1/Ni12` `SZ` (`~1–2 min`) or `Ni2` `SZP` (`< 10 s`).

2. **System 2 — Clean Ni(100) Embedded Surface Plaquette (`Ni4/Ni9(100)`):**
   - *Rung 0 (`l0_strict_1c`, `SZ`, FM):* `Ni4` active / `Ni9` frozen spectator plaquette (`exact_backprojected`), reusing the exact flagship geometry of `NO/Ni(100)`.
   - *Rung 1 (`SZ → SZP → DZP_mixed` [and `DZ` `memmap` on GCP], FM):* Basis ladder; track $C_{4v}$ $3d$ crystal-field splitting (`a1, e, b1, b2`), surface vs. subsurface core-level shift (CVS-$\Delta$CASSCF vs. Koopmans), and vertical cluster IP (explicitly distinguished from periodic $\Phi_{(100)}$).
   - *Rung 2 (Spin check, `SZ` / `SZP`):* FM (`net_spin=8`, `1` det) vs. AFM (`net_spin=0`, `CAS(8,8)`, `4,900` dets) on `Ni4/Ni9`.
   - *Rung 3 (Priced localization, `SZ` / `SZP`):* `strict_1c → bond_local → 1-hop → delocalized (oo_cas)` on `Ni4/Ni9` — prices Ni–Ni intra-plaquette localization and logs 1-hop tail weights (`<= 0.15` budget).
   - *Rung 4 (`+MC-PDFT ftPBE` grid 4, guard-labeled `+OO-MC-PDFT` strict & 1-hop, mutually exclusive `+PT2` cross-check):* Dynamic correlation + PR #84 EDA (active `Ni4` vs. spectator `Ni9` Becke $E_{\text{ot}}$) + optional 1D top-layer $z$-relaxation scan ($\Delta d_{12}/d_0$).
   - *Live compromise lane:* `Ni4/Ni9` `SZ` FM (`~3–5 min`) or `Ni2` `SZ` (`< 5 s`).

3. **System 3 — CO on Ni(100) (`CO/Ni4/Ni9(100)` Plaquette + `CO/Ni1/Ni8` Blyholder Companion):**
   - *CO encoding guardrail enforced:* Neutral dative-$\pi$ `valence_config` (zero formal charges, `net_spin = 0` on CO; `spin-catalysis-flagship-acceptance-spec.md`).
   - *Rung 0 (Blyholder domain ladder on `CO/Ni1/Ni8` atop, `DZP_mixed` / `SZP`):* `blyholder_r0` (no CT) → `blyholder_r1` ($+5\sigma$ donation) → `blyholder_r2` ($+2\pi^*$ backbonding) → `delocalized (oo_cas)` — directly prices each Blyholder mechanism and orbital localization!
   - *Rung 1 (Multi-site ordering on `CO/Ni4/Ni9`, `SZ` → `SZP`, FM):* Optimize CO $(z, r_{\text{CO}})$ at **top**, **bridge**, and **4-fold hollow** sites on the *same* `Ni4/Ni9` plaquette (removing the 1-fold atop geometric bias of `CO/Ni1/Ni8`) — tests whether top is preferred over bridge/hollow!
   - *Rung 2 (Basis refinement at optimized geometries):* `SZ → SZP → DZP_mixed` (+ `DZ` Track B `memmap` single points on GCP/overnight) — bounds BSSE and `4p`/`3d` polarization impact on $E_{\text{ads}}$, $d(\text{Ni–C})$, $d(\text{C–O})$, and $\Delta\omega_{\text{CO}}$.
   - *Rung 3 (Priced localization on `CO/Ni4/Ni9`, `SZ`/`SZP`):* `strict_1c → bond_local → 1-hop → delocalized (oo_cas)` — prices Ni–CO and Ni–Ni localization with 1-hop tail weights.
   - *Rung 4 (`+MC-PDFT ftPBE` grid 4, guard-labeled `+OO-MC-PDFT` strict & 1-hop, mutually exclusive `+PT2`/`OO-PT2` cross-check):* Reports $E_{\text{ads}}$ (with $\Delta\text{ZPE}$), $d(\text{Ni–C})$, $d(\text{C–O})$, $\omega_{\text{CO}}$ & $\Delta\omega_{\text{CO}}$ (vs. identical-level gas CO), Mayer BO(C–O) & BO(Ni–C), and PR #84 EDA. Checks honestly for DFT hollow-site overbinding ("CO/Ni(100) puzzle").
   - *Live compromise lane:* `CO/Ni1/Ni8` `SZ` Blyholder (`~1 min`) or `CO/Ni1` `SZP` (`~15 s`).

### F.2 Scaling Size-Series Feasibility (Honest, No Complexity Claims)

Instead of making unsupported $O(N)$ claims, a **finite empirical size series** at fixed `SZ` / `SZP` (and `DZ` `memmap` where feasible) is directly measurable:
- **Clean Ni series:** `Ni1` (isolated) → `Ni2` (`30` AOs `SZ`) → `Ni5` (`75` AOs) → `Ni4/Ni9` (`195` AOs) → `Ni1/Ni12` (`195` AOs) — all run locally in seconds to a few minutes at `SZ`/`SZP`, reporting measured wall time, peak RSS, and convergence of local $3d$ crystal-field splitting and binding energy per active atom.
- **CO/Ni series:** `CO/Ni1` (`25` AOs `SZ`) → `CO/Ni1/Ni8` (`145` AOs) → `CO/Ni4/Ni9` (`205` AOs) — directly quantifies spectator-environment convergence of $E_{\text{ads}}$, $\Delta\omega_{\text{CO}}$, and Blyholder $\pi$-share.
- **Hard ceiling:** Beyond `nao_full ~ 450` (`DZP` `Ni4/Ni9+CO` = `459` AOs) or `CAS(12,12)` (`853,776` dets), wall time exceeds interactive local budgets and requires either Track B-2 (pivoted Cholesky CD-ERI) or GCP multi-thread compute.

### F.3 Flagship NO/Ni(100) Inheritance

Building the TM showcase directly on the **NO/Ni(100)** flagship architecture eliminates duplication and removes the heritage `data/ni_*_embedded.json` dependency:
1. **Shared plaquette geometry & partition:** `Ni4` active / `Ni9` frozen spectator FCC(100) (`a_0 = 6.659`, $R_{\text{NN}} = 4.71\text{ Bohr}$) matches `examples/NO_Ni100_*.yaml` and `data/no_ni100_dissociation/stage2_adsorption_sites.json` byte-for-byte.
2. **Shared embedding & ERI stack:** `exact_backprojected` (`sto_ng`) + Track A symmetric Fortran FCI (`5.56×` speedup) + Track B `eri_storage="memmap"` (`3.38 GB` peak RSS at `410` AOs `DZ`) + `phatpsy/state.py` checkpointing.
3. **Shared active-space & analysis stack:** Generalize `build_surface_plaquette_vb_specs()` (`vb_driver.py:1073`) to support `CO` (closed-shell dative-$\pi$) and `AFM` (`net_spin=0`) alongside `NO`; reuse PR #84 `phatpsy/energy_decomposition.py`, 1-hop tail-weight locality budget (`<= 0.15`), Mayer bond orders, and `CVS-ΔCASSCF` core-level shifts.
4. **Clean separation from heritage:** Retire `data/ni_{bulk,surf,sub}_embedded.json` and `data/co_{c,o}_embedded.json` from showcase surfaces (retain only in `docs/science/heritage/` if needed for historical `exact_joint_pk` comparison).

---

## §1. Numbered Rulings Needed from Jack

1. **Ruling 1 — Embedding Architecture of Record for TM Showcase (`exact_backprojected` vs. `exact_joint_pk`):**
   - *Finding:* `exact_joint_pk` (`evaluate_co_ni100_blyholder_benchmark`, NB05/NB06/NB07 prestashes) depends on frozen `data/ni_{bulk,surf,sub}_embedded.json` files generated by **heritage `phatpsy_scf`**, whereas `exact_backprojected` (`sto_ng` + Track B `memmap`, used by NO/Ni(100)) is 100% first-principles localized VB with zero heritage JSONs.
   - *Options:*
     - **Option A (Recommended):** Standardize all 3 TM showcase systems on **`exact_backprojected` (`sto_ng`)**, inheriting the NO/Ni(100) `Ni4/Ni9(100)` plaquette and Track A/B stack; keep `exact_joint_pk` only as a documented environment-model comparison in `docs/science/model_potentials.md` / NB09.
     - **Option B:** Retain `exact_joint_pk` for `CO/Ni1/Ni8` Blyholder (regenerating spectator states from atomic ROHF instead of heritage `phatpsy_scf`) and use `exact_backprojected` for `Ni4/Ni9`.
   - *Consequence:* Option A unifies Bulk Ni, Ni(100), CO/Ni(100), and NO/Ni(100) on one zero-heritage stack; Option B preserves the existing Blyholder `lmin(S_eff)` demo at the cost of maintaining two embedding paths.

2. **Ruling 2 — Heritage Retirement & Canonical YAML Deck Structure:**
   - *Finding:* All 6 existing Ni/CO decks (`ni13.yaml`, `ni16_100.yaml`, `ni_100_slab.yaml`, `ni9.yaml`, `ni9_100.yaml`, `CO_ni_100.yaml`) and 3 benchmark functions in `phatpsy/benchmarks.py` run heritage `phatpsy_scf`; NB05/06/07 lead with broken heritage outputs (`-17.56 eV/atom`, `5.49 eV` SCLS `False (PASS)`, `+12,050 kcal/mol` $E_{\text{ads}}$).
   - *Options:*
     - **Option A (Recommended):** Create canonical science-only localized-VB decks (`Ni13_bulk_localized_vb.yaml`, `Ni100_slab_localized_vb.yaml`, `CO_Ni100_{top,bridge,hollow}_localized_vb.yaml`), rewrite NB05/NB06 and create a standalone CO/Ni(100) notebook (removing CO from NB07 Cell 19), and quarantine heritage Ni/CO decks/functions to Heritage sections & `_HERITAGE_DECK_RE` in `check_tutorial_sync.py`.
     - **Option B:** Keep heritage decks in place and append localized-VB cells at the bottom of NB05/06/07.
   - *Consequence:* Option A achieves full parity with the 6 small-molecule showcases (`HERITAGE_LINT_ALLOWLIST = frozenset()`); Option B perpetuates the NB03/NB05/NB06/NB07 heritage-first defects.

3. **Ruling 3 — Periodic Framing & `docs/user/python/periodic-systems.md` Honesty Fix:**
   - *Finding:* `docs/user/python/periodic-systems.md` and NB05/NB06 imply periodic bulk/slab quantum calculations despite PHATPSY 2.0 having zero PBC/$k$-points/Ewald summation.
   - *Options:*
     - **Option A (Recommended):** Add an explicit upfront admonition to `docs/user/python/periodic-systems.md` (and all TM showcase docs/notebooks) stating that `PeriodicCell`/`build_slab` are crystallographic geometry builders feeding **finite-cluster / embedded-plaquette** VB solvers, and never equate cluster IP with periodic $\Phi_{(100)}$ or finite-cluster energy with periodic $\gamma_{(100)}$ without finite-size caveats.
     - **Option B:** Rename `periodic-systems.md` to `crystal-and-slab-clusters.md` (with redirect/nav update).
   - *Consequence:* Option A fixes the scientific accuracy defect with zero broken links; Option B is cleaner long-term but touches `mkdocs.yml` nav and inbound links.

4. **Ruling 4 — Benchmark Burn-Down & Missing Experimental Observables (`experimental_benchmarks.json`):**
   - *Finding:* `Bulk_Ni` and `CO_on_Ni100` have `uncertainty_unverified` / missing citations; `Ni100_Slab` is absent; $\gamma_{(100)}$, $\Delta d_{12}/d_0$, and CO/Ni(100) geometry ($d(\text{Ni–C})$, $d(\text{C–O})$) are missing; coverage $\theta$ and $T$ definitions are omitted.
   - *Options:*
     - **Option A (Recommended):** Complete a dedicated literature burn-down PR (Stage B) adding primary citations, uncertainties, $\theta \to 0$ / $T$ definitions, and `Ni100_Slab` to `experimental_benchmarks.json` before running production TM ladders (marking any genuinely unavailable uncertainty as `sourced_no_uncertainty_in_compilation`, never `null` without status).
     - **Option B:** Proceed with current unverified values and fill citations later.
   - *Consequence:* Option A enforces the same Layer B benchmark rigor as the 6 small systems (`AGENTS.md` §1.3).

5. **Ruling 5 — Basis & Compute Venue Policy (Local Mixed `DZP/SZ` vs. GCP Full `DZ`/`DZP`):**
   - *Finding:* Full `DZ` (`410` AOs) on `CO/Ni4/Ni9` takes `~2.5 hr` (`3.38 GB` RSS via Track B `memmap`) locally at `THREADS=1`; full `DZP` (`459` AOs) takes `~4–6 hr`; `ROADMAP:246` GCP hosting is not yet deployed. Mixed `DZP` active / `SZ` spectator (`183–267` AOs) runs locally in `5–25 min`.
   - *Options:*
     - **Option A (Recommended):** Run full ladders (`SZ → SZP → DZP_mixed` + `MC-PDFT` / `OO-MC-PDFT` / `PT2`) **locally** in Stages C–D, and gate full-`DZ` (`410`-AO `memmap`) single-point verification on either overnight local runs or GCP once `ROADMAP:246` lands (recording `TM-C1` transparently in the Compromise Card, matching `EO -> AA` `C2b`).
     - **Option B:** Block TM showcase datasets until GCP (`ROADMAP:246`) is deployed so full `DZ`/`DZP` runs execute in the cloud.
   - *Consequence:* Option A unblocks TM showcase delivery immediately with bounded basis error; Option B couples TM showcase timing to GCP infrastructure delivery.

6. **Ruling 6 — Spin Scope: FM-Only vs. Explicit FM + AFM Check (`TM-C6`):**
   - *Finding:* Bulk Ni is an itinerant ferromagnet (`0.616 μ_B/atom`), whereas localized `3d^8 4s^2` fixes `2.0 μ_B/Ni`. FM clean `Ni_k` is `1` determinant; AFM `Ni2` (`36` dets) and `Ni4/Ni9` (`4,900` dets) are locally cheap with Track A, while all-active AFM `Ni13` is intractable.
   - *Options:*
     - **Option A (Recommended):** Use FM `3d^8 4s^2` as the primary ladder (inheriting NO/Ni(100)), add an explicit **FM vs. AFM rung** on `Ni2` and `Ni4/Ni9` (proving AFM support and quantifying magnetic coupling), and disclose the `2.0` vs. `0.616 μ_B` itinerant-moment limitation prominently.
     - **Option B:** FM only on all 3 systems; defer AFM to a separate magnetism study.
   - *Consequence:* Option A directly exercises PHATPSY's spin-assignment machinery and preempts reviewer questions on magnetic ordering for `< 15 min` extra compute.

7. **Ruling 7 — Compromise Register (`TM-C1` through `TM-C7`) Approval:**
   - *Finding:* Seven structural compromises govern any finite-cluster localized-VB TM showcase (basis `TM-C1`, cluster/embedding `TM-C2`, active space `TM-C3`, guard-stopped OO / DFT hollow-site check `TM-C4`, frozen substrate `TM-C5`, integer FM moment `TM-C6`, `STO-6G` / non-relativistic `TM-C7`).
   - *Options:* Approve `TM-C1`–`TM-C7` with their stated cheapest bounds (or amend individual items, e.g., require top-layer $z$-relaxation on Ni(100) to lift `TM-C5`).

8. **Ruling 8 — Console Registration & Live Compromise Lane for TM Systems:**
   - *Finding:* `phatpsy/api/app.py` registers zero TM examples; running `Ni4/Ni9` `DZP` live in the Web Console would time out, whereas `Ni2` `SZP` (`< 10 s`) and `CO/Ni1` / `CO/Ni1/Ni8` `SZ` (`~15–60 s`) are interactively runnable.
   - *Options:*
     - **Option A (Recommended):** Register Bulk Ni, Ni(100), and CO/Ni(100) in `CONSOLE_TUTORIAL_EXAMPLES` backed by unified `data/showcase/{bulk_ni,ni100_slab,co_ni100}_showcase.json` datasets with pre-baked top rungs and explicit fast live compromise presets (`Ni2`/`CO/Ni1` `SZ` or `Ni1/Ni12` `SZ`), matching the small-molecule Console pattern.
     - **Option B:** Keep TM systems as docs + notebooks only (no Console registration) until GCP async job execution (`ROADMAP:246`) is live.

---

## §2. Staged PR Split Estimate (Post-Ruling Execution)

Assuming Jack approves Rulings 1–8 (Option A defaults), execution splits cleanly into **5 focused PRs** across Stages B–E:

| Stage / PR | Scope & Deliverables | Est. Compute | Gate / Verification |
| :--- | :--- | :---: | :--- |
| **Stage B — PR 1: Benchmarks, Deck Hygiene & Builder Machinery** | (1) Literature burn-down for `Bulk_Ni`, `Ni100_Slab`, `CO_on_Ni100` in `experimental_benchmarks.json` (citations, uncertainties, $\theta$/$T$ defs); (2) generalize `build_surface_plaquette_vb_specs()` for `CO` & `AFM`; (3) add canonical science-only TM YAML decks (`Ni13_bulk`, `Ni100_slab`, `CO_Ni100_{top,bridge,hollow}`); (4) fix periodic-vs-cluster honesty note in `docs/user/python/periodic-systems.md`. | Trivial (unit tests only) | `./make_build_test.sh` + CI green |
| **Stage C — PR 2: Bulk Ni & Clean Ni(100) Unified Showcase Datasets** | Standalone generators `tools/generate_bulk_ni_showcase.py` & `tools/generate_ni100_slab_showcase.py` producing `data/showcase/{bulk_ni,ni100_slab}_showcase.json` (schema `1.0`): basis ladder (`SZ → SZP → DZP_mixed`), FM vs. AFM (`Ni2`, `Ni4/Ni9`), priced localization, size series, `MC-PDFT` / `OO-MC-PDFT` / `PT2`, EDA, 1D lattice & top-layer $z$ scans. | `~30–60 min` local (`THREADS=1`) | Schema validator + CI + Benchmarks & Parity |
| **Stage D — PR 3: CO/Ni(100) Unified Showcase Dataset** | Standalone generator `tools/generate_co_ni100_showcase.py` producing `data/showcase/co_ni100_showcase.json`: Blyholder R0/R1/R2 + priced localization, multi-site (`top`/`bridge`/`hollow`) optimization on `Ni4/Ni9`, basis ladder (`SZ → SZP → DZP_mixed` + optional `DZ` `memmap` single point), `MC-PDFT` / `OO-MC-PDFT` / `PT2` cross-checks, $E_{\text{ads}}$, $d(\text{Ni–C})$, $d(\text{C–O})$, $\Delta\omega_{\text{CO}}$, EDA. | `~1–2 hr` local (`+2.5 hr` if `DZ` `memmap` included) | Schema validator + CI + Benchmarks & Parity |
| **Stage E — PR 4: User Docs, Notebooks & Console Surfaces** | Rewrite `05_Bulk_Ni13_cluster.ipynb` and `06_Ni100_clean_slab.ipynb`; create standalone CO/Ni(100) notebook (removing CO from NB07 Cell 19); add `docs/user/{bulk_ni,ni100_slab,co_ni100}.md` (wired into `mkdocs.yml` & `docs/user/tutorials/index.md`); register TM entries in `phatpsy/api/app.py` (per R8). | Trivial (read-first playback) | `check_tutorial_sync.py`, `lint_docs.py`, `test_docs_examples.py`, Deploy Docs |
| **Stage E — PR 5: Sync Lint Extension & Heritage Quarantine** | Extend `tools/check_tutorial_sync.py` (`SHOWCASE_HERITAGE_SCAN_FILES`, `CANONICAL_SHOWCASE_DECKS`, `_HERITAGE_DECK_RE`) and `data/tutorial_sync_manifest.json` to cover all 3 TM systems with **empty** heritage/convergence allowlists; update/quarantine heritage Ni/CO functions in `phatpsy/benchmarks.py`. | Trivial | Full 3-workflow CI green |

---

## §3. Items Not Verified (Stated Plainly)

1. **External experimental literature values & uncertainties:** No external database or literature search was executed in Stage A; all missing/unverified experimental quantities (`Bulk_Ni` 0 K vs. 298 K $a_0$, $E_{\text{coh}}$, spin/orbital $\mu$; `Ni(100)` $\gamma_{(100)}$, $\Phi_{(100)}$, $\Delta d_{12}/d_0$; `CO/Ni(100)` $\theta \to 0$ SCAC/TPD $E_{\text{ads}}$, LEED/SEXAFS geometry, singleton $\nu_{\text{CO}}$) remain marked **`source needed`** / **`missing`** for Stage B burn-down.
2. **Live execution of TM calculations:** Per Stage A guardrails (no compute beyond trivial checks), no SCF, VB, MC-PDFT, or PT2 calculations were run; all AO counts were computed from committed basis JSON files (`phatpsy/data/*.json`), and all timings/energies were traced directly to committed JSON/markdown/notebook files at `3792a45`.
3. **Exact `DZP` (`459`-AO) wall time on `CO/Ni4/Ni9`:** Estimated from the measured `DZ` (`410`-AO) `NO/Ni4/Ni9` Track B `memmap` run (`9099.5 s`, `3.38 GB` RSS in `data/diagnostics/track_b_out_of_core.json`), not directly benchmarked.
