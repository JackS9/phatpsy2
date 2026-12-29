# Audit Report: Spectator-Atom Library

**Date:** December 28, 2026
**Status:** Approved for staged implementation — **Jack ruled `R1`–`R12` all Option A** (Dec 28, 2026; 4-stage PR sequence, starting with Stage 1).
**Scope:** Codebase and methodology audit of the proposed spectator-atom library against `origin/master` commit `dc637dca745e8d63bf4dd87f53bbc1da9fce7178` (following super-cycle PRs `#147`–`#151` and GCP auth/storage PR `#146`). Saved here as the plan-of-record document (not listed in `mkdocs.yml` `nav`).

!!! note "Approval Record (Dec 28, 2026)"
    Jack approved **`R1`–`R12` all Option A**, to be implemented in 4 staged PRs (one PR per stage, stopping after each for review of pushed bytes and CI; no auto-merge):

    1. **Stage 1 — Foundation** (`R1`, `R2`, `R3`): lossless v2 `EmbeddedAtomState` / loader, `vb_driver` state attachment, exact one-center atomic dipole, `where_ran`, and convergence admission gates.
    2. **Stage 2 — Storage & Invalidation** (`R4`, `R5`): `SpectatorLibrary` 3-tier storage (bundled curated / local SQLite / GCP Firestore + GCS) and content/basis/geometry hashing + invalidation.
    3. **Stage 3 — Lookup, YAML & CLI** (`R6`, `R7`, `R8`): exact vs. nearest matching, `library://` URI syntax in `AtomConfig.embedded_state`, R9/R10 wiring, `phatpsy library` CLI, and end-to-end `Ni2` cycle-savings tests.
    4. **Stage 4 — Surface, Docs & Showcase** (`R10`, `R11`): REST API + Console selector, user docs, and showcase migration retiring the private exporter in `tools/_tm_showcase_common.py`.

---

## 1. Current `embedded_state` Format, Spin-Resolved Support, and Library Gaps

### 1.1 Two Divergent JSON Formats Coexist on Disk

1. **Heritage `EmbeddedAtomState` format** (`phatpsy/state.py`): produced by heritage `phatpsy_scf` (`extract_calculation_state`) and committed in `data/ni_bulk_embedded.json`, `data/ni_surf_embedded.json`, `data/ni_sub_embedded.json`, `data/co_c_embedded.json`, and `data/co_o_embedded.json`. Carries `atom_id`, `element`, `atomic_number`, `xyz`, `nuclear_charge`, `electronic_charge`, `net_charge`, `alpha_spin`, `beta_spin`, `net_spin`, `basis_functions`, `orbitals` (`[isto, ml, c_alpha, c_beta]`), `density_matrix`, `model_potential`, `dipole`, `fixed`, `virtual`. Contains **zero provenance, schema version, basis name, method, or convergence metadata**.
2. **Stage 5 ad-hoc super-cycle export format** (`tools/_tm_showcase_common.py`): committed in `data/showcase/states/ni_bulk_super_cycle_sz.json` and `data/showcase/states/ni100_slab_surface_super_cycle_sz.json`. Carries `schema_version: "1.0"`, `artifact_role: "super_cycle_converged_embedded_state"`, `element`, `atomic_number`, `basis_name`, `n_alpha`, `n_beta`, `total_electrons`, `basis_functions`, Hungarian-paired 15-slot `orbitals`, and a free-form `metadata` dict.

### 1.2 Concrete Bugs & Lossiness Exposed in the Current Codebase

| Defect | Location | Observed Impact |
| :--- | :--- | :--- |
| **Silent field loss on `EmbeddedAtomState.load()`** | `phatpsy/state.py`, `phatpsy/schema.py` | `from_dict` drops `schema_version`, `artifact_role`, `basis_name`, `n_alpha`, `n_beta`, `total_electrons`, and `metadata`. Because Stage 5 JSONs write `n_alpha`/`n_beta`/`total_electrons` instead of `alpha_spin`/`beta_spin`/`electronic_charge`, `EmbeddedAtomState.load()` populates `alpha_spin = beta_spin = net_spin = 0.0`, causing `AtomConfig.net_orbital_spin` to report `0.0` on a `15α/13β` Ni state. |
| **Empty `orbitals=[]` from `LocalizedVBDriver`** | `phatpsy/vb_driver.py` | `LocalizedVBDriver._solve_deck_internal` emits `EmbeddedAtomState(..., orbitals=[])` for both active and spectator atoms (and `basis_functions=[]` for spectators), forcing Stage 5 to reconstruct one-center densities outside `phatpsy/` in `tools/`. |
| **Lossy `occ_threshold=0.5` truncation (`-28.00 mHa` reload jump)** | `phatpsy/embedding.py`, `tools/_tm_showcase_common.py` | `from_embedded_state_dict` zeroes any orbital with `occ < 0.5` and Cholesky-orthonormalizes a single spin-averaged `C_occ`. Dropping `dropped_tail_weight_beta = 0.00028381` + snapping near-unity core weights (`core_metric_snapped_to_integer`) shifts clean-slab `Ni4/Ni9` reload energy by **`-28.00 mHa` (`-17.57 kcal/mol`)** in bare VB and **`-16.34 mHa`** in `MC-PDFT` (`clean_slab_json_parity` in `data/showcase/co_ni100_showcase.json`). Genuine fractional natural occupations in `(0.01, 0.5)` raise `ValueError` in `save_embedded_atom_state_json`. |
| **Core-metric mismatch in Stage 5 extractor** | `tools/_tm_showcase_common.py` | Re-extracting from `res["rdm1_ao_spin"]` mixes exact-STO-normalized `C_core_active` with `STO-6G`-normalized valence density (~`1e-4` deficit), whereas `extract_active_atom_frozen_env` (`phatpsy/super_cycle.py`) uses `S_act[sl_a, sl_a]` consistently. |
| **Unhandled `KeyError` on basis mismatch** | `phatpsy/embedding.py` | `from_embedded_state_dict` matches `(n, l, zeta)` within `1e-4` against `atom_basis(..., basis_name)` and fails with a raw `KeyError` instead of delegating to `transform_and_transfer_frozen_env` (`phatpsy/symmetry_ops.py`). |
| **Spin-resolved $\alpha/\beta$ status** | `phatpsy/embedding.py` | **Working at Level S1** inside `FrozenEnvironmentAtom` (`C_occ_alpha/beta`, `occ_weights_alpha/beta`, `with_spin_flip`, `closed_projector_orbitals`), `embed_from_full_integrals`, `exact_joint_pk`, `model_potential`, and post-VB `evaluate_mc_pdft_embedded`. **Not lossless** across JSON serialization due to `occ_threshold=0.5` and single-`C_occ` Cholesky coupling. |

### 1.3 Missing Metadata Inventory for a First-Class Library Entry

| Dimension | Currently in Stage 5 JSON | Missing / Required for Library Entry |
| :--- | :--- | :--- |
| **Element & charge** | `element`, `atomic_number`, `total_electrons` | Formal `net_charge`, oxidation/charge neutrality residual `|n_elec - (Z - q)|` |
| **Site class** | Implicit in filename only | Explicit `site_class` (`bulk`, `surface`, `subsurface`, `step_edge`, `defect`, `molecular_fragment`), `crystal_structure`, `facet`, `layer_index`, `coordination_number`, `r_nn_bohr` |
| **Spin & flip** | `n_alpha`, `n_beta`, `metadata.spin_ordering` | `net_spin`, `spin_density_norm`, `canonical_spin_sign` (`M_S >= 0` stored canonically; `spin_flip` applied on import), `is_open_shell` |
| **Valence config(s)** | Missing | Producing atom's `valence_config`, `vb_orbital_specs` summary, `domain_mode`, `mask_hops`, `nelec_act` |
| **Basis** | `basis_name`, `basis_functions` | `basis_hash` (SHA-256 of canonical `(n, l, zeta)` + `integral_backend` + `sto_ng_primitives`), `n_ao`, `core_embedding`, `environment_embedding` |
| **Method** | Missing | `method`, `vb_wavefunction`, `mc_pdft_functional` / `pt2_method`, `variational_status` |
| **Symmetry & frame** | Missing | Local site `point_group`, `local_frame`, `angular_convention: "condon_shortley_real_sto"` |
| **Geometry hash** | Missing | Translation/rotation/permutation-invariant `local_geometry_hash` + `cluster_geometry_hash` |
| **Producing deck/run** | Ad-hoc `source_deck`, `source_dataset`, `source_rung_id`, `active_atom_id` | `source_deck_hash`, `source_job_id` / `run_id`, `source_atom_id`, `n_active_atoms`, `n_spectator_atoms`, `created_at_utc` |
| **Super-cycle history** | `outer_cycles`, `stop_reason`, `converged` | `final_delta_e_ha`, `final_delta_d_spec`, `final_delta_p_b`, `inner_grad_norm`, `basis_projection_used`, `min_projection_overlap`, `polarization_warnings`, `full_cluster_virial_ratio`, `own_atom_character`, `atom_dipole_au`, compact cycle history |
| **Code version** | `schema_version: "1.0"` | `schema_version: "2.0"`, `physics_compat_version`, `engine_version`, `build_commit` |
| **`where_ran`** | Missing (showcase top-level only) | Standard `phatpsy.provenance.build_where_ran()` block (`LocalizedVBDriver` did not yet attach `where_ran` to `CalculationState`) |

---

## 2. Convergence Admission Gates & Rejection Criteria

### 2.1 Available Diagnostics vs. Gaps

- **Fixed-point residual** (`phatpsy/vb_driver.py`): `spectator_super_cycle` records `converged`, `stop_reason`, `final_delta_e_ha`, `final_delta_d_spec`, and `final_delta_p_b`. **Gap:** `vb_driver.py` gates only `delta_e` and `delta_d`, not `delta_p_b`.
- **Orbital gradient** (`phatpsy/vb_driver.py`): `optimization_grad_norm` (`grad_norm_proj`) and `stop_reason` are returned on `CalculationState`. `casci_no_opt` sets `converged = True, stop_reason = "casci_no_opt"` even though orbitals were never optimized; guard-stopped runs (`GUARD_STOP_REASONS` in `phatpsy/showcase_dataset.py`) must also be rejected.
- **Energy & moment stability**: `atom_dip` in `phatpsy/vb_driver.py` was hardcoded to `[0.0, 0.0, 0.0]` for all multi-active clusters (`len(active_atoms) > 1`, including `Ni4/Ni9(100)`). Admission computes the one-center dipole directly from `(D_a_1c + D_b_1c)` with `_ao_dipole_matrices(basis_a, origin=center)`.
- **Own-atom character** (`phatpsy/localized_vb.py:own_atom_character`): gauge-invariant squared principal cosines between `span(orthonormal_emb)` and the atom's own STOs; `1.0` on single-active `Ni1/Ni12` and `> 0.99` on `strict_1c` clean slabs.

### 2.2 Admission Gate Table

| Gate | Default Threshold (Curated / Standard) | Hard Rejection Condition |
| :--- | :--- | :--- |
| **Super-cycle convergence** | `converged == True`, `stop_reason == "converged"` | `max_super_cycles_reached`, `inner_not_converged`, or `not_applicable` (unless explicitly admitted as isolated/molecular reference) |
| **Fixed-point density residual** | `final_delta_d_spec <= 1.0e-5` | `> 1.0e-5` or `None` |
| **Projector residual** | `final_delta_p_b <= 1.0e-5` | `> 1.0e-5` |
| **Outer energy stability** | `final_delta_e_ha <= 1.0e-6` | `> 1.0e-6` or non-finite |
| **Inner orbital gradient** | `optimization_grad_norm <= 1.0e-6` (and `inner_converged == True`) | `> 1.0e-5`, `casci_no_opt`, or any `GUARD_STOP_REASONS` |
| **Basis-projection integrity** | `basis_projection_used == False` (curated); `min_projection_overlap >= 0.95` (user opt-in) | `min_projection_overlap < 0.90` (`sc_lvb_szp_mixed` had `0.7076` — rejected from canonical library) |
| **Own-atom character (locality)** | `min(own_atom_character[:n_val_own]) >= 0.95` (warn `< 0.98`) | `< 0.85` |
| **Polarization-bleed guard (R11)** | `len(polarization_warnings) == 0` | Non-empty `polarization_warnings` (quarantined unless `allow_perturbed=True`, never canonical) |
| **Virial sanity** | `|full_cluster_virial_ratio - 2.0| <= 0.05` (when available) | Outside `[1.95, 2.05]` |
| **N-representability & particle conservation** | Eigenvalues of $S_{1c}^{1/2} D_\sigma S_{1c}^{1/2} \in [-10^{-6}, 1 + 10^{-6}]$; `|Tr(D S) - (Z - q)| <= 1e-3` | Any Pauli violation, NaN/Inf, or electron-count error `> 1e-3` |
| **Lossless reload parity** | `||S^{1/2}(D_reloaded - D_orig)S^{1/2}||_F <= 1e-8` | Round-trip density drift `> 1e-8` |

---

## 3. Storage Architecture, Versioning, Hashing & Invalidation

| Tier | Existing Codebase Precedent | Role |
| :--- | :--- | :--- |
| **Repo `data/`** | `data/ni_*_embedded.json`, `data/showcase/states/*.json` | Showcase provenance fixtures (not shipped in wheel `package-data`). |
| **Package `phatpsy/data/spectator_library/`** | Separate from protected `phatpsy/data/*_sto.json` basis files | Read-only curated bundled catalog shipped in wheel (`pyproject.toml` `package-data`). |
| **User local library** | `~/.phatpsy/spectator_library/` (`PHATPSY_SPECTATOR_LIBRARY_DIR`) | Default writable tier (SQLite index + atomic content-addressed blobs). |
| **GCP Firestore + GCS** | `FirestoreJobStore` (`phatpsy_jobs`) + `GCSArtifactStore` (`owner_subject`-scoped, PR `#146`) | Firestore `phatpsy_spectator_library` metadata index + GCS blob payloads under `spectator_library/entries/<content_hash>.json`. |

Three distinct hashes govern identity and invalidation: `content_hash` (immutable state address), `basis_hash` (canonical `(n, l, zeta)` + `integral_backend` + `sto_ng_primitives`), and `local_geometry_hash` (translation-, rotation-, and permutation-invariant neighbor shell hash). Hard invalidation fires on `basis_hash`, `schema_version` major, or `physics_compat_version` mismatch; soft staleness warnings fire on `build_commit` or cross-BLAS drift. Recording resolved `content_hash` closes the mutable-path-aliasing hole in `compute_deck_hash`.

---

## 4. Lookup, Matching, Mismatch Policy & R9/R10 Interaction

| Axis | Frozen Spectator (`fixed_state: true` or `spectator_update: frozen`) | Cycle-0 Seed (`equivalent_to` + `spectator_update: auto/super_cycle`, R10) |
| :--- | :--- | :--- |
| **Element / Z** | Exact (hard error) | Exact (hard error) |
| **Basis (`basis_hash`)** | Exact default (`error`); opt-in SVD `project` warns if `min_overlap < 0.90` | Exact default (`error`); opt-in SVD `project` safe under relaxation |
| **Site class & local geometry** | Exact (`site_class`, `facet`, `CN`, `|ΔR_NN| <= 0.02 Bohr`) | Nearest allowed (with match-distance log) |
| **Spin / `valence_config`** | Exact `(n_alpha, n_beta)` (modulo explicit `spin_flip: true`) | Exact preferred; nearby allowed with warning |
| **Method & backend** | Exact | Warn on backend difference |
| **Local orientation** | Automatic `O(3)` alignment (`phatpsy/symmetry_ops.py`) | Same `O(3)` alignment before cycle 0 |

---

## 5. Export / Import Lifecycle & Clean-Slab CO/NO Workflow

Two separate follow-on blockers were uncovered for the clean-slab `CO/Ni(100)` and `NO/Ni(100)` workflow and are tracked explicitly outside the core library PRs (`R9` Option A):

1. **Analytical nuclear gradients disabled on `embedded_state` & spin-resolved spectators:** `LocalizedVBDriver.has_analytical_gradient` returns `False` whenever any spectator carries `embedded_state` or spin (`spin in ("up", "down")` / `spin_flip`), forcing clean-slab-seeded adsorbate optimizations onto finite differences even though $dC_{\text{spec}}/dR \equiv 0$.
2. **Spin-resolved `OO-MC-PDFT` raises `NotImplementedError`:** Flagship D4 (`NO/Ni(100)` 1-hop `OO-MC-PDFT`) requires extending `optimize_mc_pdft_orbitals` to spin-resolved frozen environment densities.

---

## 6. Scaling Benefit Estimate & Staleness Risk

Anchored to measured Stage 5 trajectories (`THREADS=1`) in `data/showcase/{bulk_ni,ni100_slab,co_ni100}_showcase.json`:

| Workload | Cold Super-Cycle | With Library Seed / Frozen Import | Cycles Saved | Wall-Time Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Bulk `Ni1/Ni12` (`SZ`, `195` AOs)** | 17 cycles (`296.0 s` vs `208.2 s` 1-cycle) | Exact cycle-0: 1–2 cycles | 15–16 | `~80–88 s` (~28–30%) |
| **Bulk `Ni1/Ni12` (`SZP_mixed`, `198` AOs)** | 15 cycles (`428.5 s` vs `233.6 s` 1-cycle) | Exact cycle-0: 1–2 cycles | 13–14 | `~180 s` (~42%) |
| **Bulk `Ni1/Ni12` (`DZ` matched, `390` AOs)** | *Est. 15–17 cycles (~3.8–4.5 hr)* | Exact/nearby cycle-0: 1–3 cycles | 12–16 | ~3–4 hr (~80–90%) |
| **Clean `Ni4/Ni9(100)` (`SZ`, `195` AOs)** | 18 cycles (`344.9 s` VB + `411.8 s` MC-PDFT) | Exact: 1–2; bulk seed: ~5–8 | 10–17 | `~125 s` (`SZ`); ~6–11 hr (`DZ`) |
| **`CO/Ni4/Ni9` & `NO/Ni4/Ni9` (30–60 pt paths)** | Unusable with live `equivalent_to` (bleed) | 1 cycle frozen/point | 17 cycles/pt + 1 slab ref | ~15× fewer embedding rebuilds |

---

## 7. Showcase, Docs, Console & Test Impact

Retire the private exporter in `tools/_tm_showcase_common.py` in Stage 4 once the public `phatpsy.spectator_library` API is live. Keep existing showcase JSONs, `data/tutorial_sync_manifest.json`, and legacy `data/ni_*_embedded.json` untouched during Stages 1–3 (`R10` Option A). Add REST endpoints (`/api/v1/spectator-library`, `/match`, `/jobs/{job_id}/export-spectator`) and Console selector in Stage 4 (`R11` Option A).

---

## Rulings Summary (`R1`–`R12` — All Option A Approved Dec 28, 2026)

| ID | Topic | Options | Recommended | Ruling (Dec 28, 2026) |
| :--- | :--- | :--- | :---: | :---: |
| **R1** | Entry format & lossless spin-resolved storage | **A:** Lossless v2 `spin_channels` (`eig_threshold=1e-8`) + fractional-NO loader + `vb_driver` attachment; v1/legacy readable. **B:** Keep v1 `occ_threshold=0.5`. | Option A | **Option A (Approved)** |
| **R2** | Site-class taxonomy & provenance schema | **A:** Explicit `site_class`, crystal/facet/layer/CN/`r_nn_bohr`, `local_frame`, `valence_config`, hashes, method, super-cycle summary, `code_version`, `where_ran`, canonical `M_S >= 0`. **B:** Free-form `metadata`. | Option A | **Option A (Approved)** |
| **R3** | Convergence admission gates & quarantine tier | **A:** All 11 gates enforced; explicit `allow_perturbed=True` -> `tier="experimental"`; compute atomic dipole from `D_1c`. **B:** Warn-only. **C:** No experimental tier. | Option A | **Option A (Approved)** |
| **R4** | Multi-tier storage & wheel packaging | **A:** 3-tier: bundled `phatpsy/data/spectator_library/`, local `~/.phatpsy/spectator_library/`, GCP Firestore + GCS (`owner_subject`). **B:** Defer GCP. **C:** Inline Firestore. | Option A | **Option A (Approved)** |
| **R5** | Versioning, hashing & invalidation | **A:** `content_hash`, hard invalidation on `basis_hash`/`physics_compat_version`, soft warning on commit/BLAS drift, close `deck_hash` aliasing. **B:** Invalidate on commit. **C:** Name only. | Option A | **Option A (Approved)** |
| **R6** | Lookup/matching & mismatch policy | **A:** Frozen requires exact + `error`; cycle-0 allows opt-in nearest + `project`; always align `O(3)` & apply `spin_flip`. **B:** Silent nearest on frozen. **C:** Strict everywhere. | Option A | **Option A (Approved)** |
| **R7** | YAML syntax & R9/R10 integration | **A:** `library://` URI / dict in existing `AtomConfig.embedded_state` + `ControlConfig.spectator_library`, honoring R9/R10. **B:** Separate `library_entry` field. | Option A | **Option A (Approved)** |
| **R8** | Export/import API & CLI surface | **A:** `phatpsy/spectator_library.py` + `CalculationState.export_spectator_state` + `phatpsy library` CLI + retire `_tm_showcase_common.py` exporter. **B:** Python API only. | Option A | **Option A (Approved)** |
| **R9** | Clean-slab CO/NO blockers (gradients & `OO-MC-PDFT`) | **A:** Track both as separate scoped follow-on PRs. **B:** Bundle into library PRs. **C:** Leave unsupported. | Option A | **Option A (Approved)** |
| **R10** | Showcase datasets, legacy states & `clean_slab_json_parity` | **A:** Leave untouched in Stages 1–3; migrate in Stage 4 with before/after parity check. **B:** Replace in Stage 1. | Option A | **Option A (Approved)** |
| **R11** | REST API & Web Console surface | **A:** Library REST endpoints (`owner_subject` auth) + Console selector in Stage 4. **B:** API only. **C:** Defer both. | Option A | **Option A (Approved)** |
| **R12** | Staged PR delivery & verification plan | **A:** 4 staged PRs stopping after each for pushed-bytes + CI review. **B:** Single monolithic PR. | Option A | **Option A (Approved)** |
