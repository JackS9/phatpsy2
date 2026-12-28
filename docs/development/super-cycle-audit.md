# Audit Report: Spectator-Atom Equivalence Super-Cycle (`equivalent_to`)

**Date:** December 28, 2026
**Status:** Approved for staged implementation — **Jack ruled `R1`–`R13` all Option A** (Dec 28, 2026; 5-stage PR sequence, starting with Stage 1 in PR #147).
**Scope:** Codebase and methodology audit against the governing `ROADMAP.md` entry under `### Method Completion` (**"Self-consistent spectator-atom equivalence super-cycle (`equivalent_to`)"**). Originally performed read-only on base commit `293578b`; saved here as the plan-of-record document (not listed in `mkdocs.yml` `nav`).

!!! note "Approval Record (Dec 28, 2026)"
    Jack approved **`R1`–`R13` all Option A**, to be implemented in 5 staged PRs (one PR per stage, stopping after each for review of pushed bytes + CI; no auto-merge):

    1. **Stage 1 — Foundation** (`R9`, `R13`, `R1` validation)
    2. **Stage 2 — Spin-resolved embedding Level S1** (`R2`, `R7`)
    3. **Stage 3 — Symmetry + basis** (`R8`, `R3`)
    4. **Stage 4 — Super-cycle driver** (`R1`, `R4`, `R5`, `R6`, `R10`, `R11`)
    5. **Stage 5 — Showcase** (`R12`)

---

## 1. Inventory of `equivalent_to` Uses Across the Codebase

Every occurrence of `equivalent_to` across `phatpsy/`, `examples/`, `tests/`, and `tools/` at audit baseline (`293578b`) is classified below as **honored** (actively alters schema/geometry/solver/output behavior), **silently ignored** (parsed/carried on `AtomConfig` but never consulted by the localized VB solver), or **explicitly stripped** (`a.equivalent_to = None`).

| Module / Artifact | Exact Lines | Baseline Behavior | Classification (Localized VB Path) |
| :--- | :--- | :--- | :--- |
| `phatpsy/schema.py` | `L1104`, `L1116`, `L1467`, `L1485–1491`, `L1590` | Declares `AtomConfig.equivalent_to`, `is_equivalent`, YAML/dict round-trip (`to_dict`/`from_dict`). | **Honored** (serialization) |
| `phatpsy/schema.py` | `L1716–1735` (`resolve_atom_coordinates`) | Resolves unset `[0,0,0]` / duplicate coords sequentially from the previous same-element atom (`last_atom_by_elem`, matching legacy `SYMXYZ: LAST = IATOM - 1`), falling back to `equivalent_to`. | **Honored** (coord expansion only; see §7 chaining hazard) |
| `phatpsy/schema.py` | `L1845–1856` (`validate`) | Checks target ID exists, same element, and bipartiteness of flip edges — **only** when `spin_unrestricted=True` and (for LVB) all non-virtual atoms set `spin`. **Skipped** for `spin_unrestricted: false` LVB decks. | **Conditionally honored** / **Silently ignored** when `spin_unrestricted=False` |
| `phatpsy/schema.py` | `L2052–2064` (`get_effective_basis_for_atom`) | Inherits `ref.basis` if `atom.basis` is unset. | **Honored** (basis inheritance) |
| `phatpsy/schema.py` | `L2261–2299`, `L2507`, `L2750` (`group_atoms_by_equivalency`, `to_stdin_text`) | Groups primary + equivalent atoms and emits Fortran `&ATOM NEQAT=...` / `ISYM=...` cards for heritage `phatpsy_scf`. | **Honored** in heritage `phatpsy_scf`; **unused** by LVB |
| `phatpsy/vb_driver.py` | `L2117–2158` (`_solve_deck_internal`), `L328–355` (`_frozen_env_from_atom`) | Calls `deck.resolve_coordinates()` (`L2096`), partitions `active`/`spectator` solely on `atom.is_active`, and calls `_frozen_env_from_atom(b, stos_b, bname_b)` without ever reading `b.equivalent_to`, `b.symmetry_op`, `b.symmetry_axis`, or `b.spin_flip`. | **Silently ignored** (core gap) |
| `phatpsy/vb_driver.py` | `L3939–3942` (`energy_and_gradient`) | Unconditionally clears `a.symmetry = None; a.equivalent_to = None` on **all** atoms (including fixed spectators) before calling `_solve_deck_internal`. | **Explicitly stripped** |
| `phatpsy/state.py` | `L688–690` (`from_core_state`) | Copies `embedded_atoms[d_atom.equivalent_to].orbitals` verbatim (no symmetry rotation or spin-flip) during heritage Fortran state extraction. Never called by `LocalizedVBDriver`. | **Honored** (heritage only, unrotated copy) |
| `phatpsy/builder.py` | `L136`, `L167`, `L672`, `L832` | Carries `equivalent_to` on `AtomConfig` construction; skips `valence_config` orbital seeding on equivalent atoms (`L672`); emits `equivalent_to=f"{sym1}1"` in `build_diatomic(..., use_symmetry=True)` (`L832`). | **Honored** (construction/seeding); **silently ignored** downstream in LVB |
| `phatpsy/hybrids.py` | `L1445` (`apply_hybrid_seeds`) | Skips generating `starting_orbitals` for any atom with `equivalent_to` set (assuming heritage Fortran will copy from primary). | **Honored** (seeding skip; heritage assumption) |
| `phatpsy/chemisorption.py` | `L502`, `L672`, `L764` | Explicitly strips `at.equivalent_to = None` (and `symmetry_op`/`symmetry_axis`) on adsorbate atoms when building gas-phase / displaced / stretched decks. Does **not** strip substrate spectators. | **Explicitly stripped** (adsorbate atoms) |
| `phatpsy/gradients.py` | `L607–613` (`compute_finite_diff_gradient`) | Strips `a.symmetry/symmetry_op/symmetry_axis/equivalent_to = None` on unfrozen (`not a.fixed and not a.virtual`) atoms; spectators with `fixed=True` keep `equivalent_to` (though `vb_driver.energy_and_gradient` stripped it anyway). | **Explicitly stripped** (unfrozen atoms) |
| `phatpsy/optimize.py` | `L148–151` (`optimize_geometry`) | Excludes atoms with `a.equivalent_to is not None` from `free_indices` (clamps their coordinates). | **Honored** (coordinate freezing) |
| `phatpsy/neb.py` | `L436` (`idpp_interpolate`), `L870` (`neb_search`) | Excludes atoms with `a.equivalent_to is not None` from `free_indices`. | **Honored** (coordinate freezing) |
| `phatpsy/irc.py` | `L318–324` (`irc_search`) | Strips `equivalent_to = None` on unfrozen (`not a.fixed and not a.virtual`) atoms. | **Explicitly stripped** (unfrozen atoms) |
| `phatpsy/dimer.py` | `L494`, `L504` (`dimer_search`), `L911` (`prfo_search`) | Strips `equivalent_to = None` on unfrozen atoms; `L504` checks `a.equivalent_to is None` for `active_mask`. | **Explicitly stripped** (unfrozen atoms) |
| `phatpsy/vibrations.py` | `L440–446` (`compute_vibrations`) | Strips `equivalent_to = None` on unfrozen atoms. | **Explicitly stripped** (unfrozen atoms) |
| `phatpsy/visualizer.py` | `L121`, `L299–300`, `L334`, `L1834–1836`, `L2112`, `L2151`, `L6573`, `L6602` | Maps `generator_map`, displays `Equivalent to: ...` in UI, round-trips to exported YAML/JSON. | **Honored** (UI display & export) |
| `phatpsy/io.py` | `L254` (`parse_stdin_to_deck`) | Populates `equivalent_to=ref_id` when parsing legacy `.stdin` `&ATOM ISYM=...` cards. | **Honored** (legacy parser) |
| `examples/*.yaml` | Heritage (`ni13.yaml`, `ni16_100.yaml`, `ni_100_slab.yaml`, `ni9*.yaml`, `CO_ni_100.yaml`, `NO_ni_100.yaml`, `ag*.yaml`, `n2*.yaml`) & LVB (`N2_localized_vb.yaml:35`) | Heritage decks heavily use `equivalent_to`. **Critical catch:** `examples/N2_localized_vb.yaml:35` sets `equivalent_to: N1` on **active** atom `N2` (`active` defaults to `True`). None of `Ni13_bulk_localized_vb.yaml`, `Ni100_slab_localized_vb.yaml`, `CO_Ni100_*_localized_vb.yaml`, or `NO_Ni100_*.yaml` declare `equivalent_to`. | **Silently ignored** on `N2_localized_vb.yaml` (active-to-active) |
| `tests/` & `tools/` | `tests/test_atom_equivalency.py`, `test_spin_api.py:179`, `test_analytical_gradients.py:352`, `test_correlation_remainder.py:409`, `test_valence_config.py:854–875`, `test_chemisorption.py:183`, `tools/_diatomic_showcase_common.py:104`, `tools/benchmark_pyscf_bridge.py:377` | Tests verify schema validation, `to_stdin_text` grouping, and `build_diatomic`; `test_chemisorption.py:183` and `benchmark_pyscf_bridge.py:377` explicitly strip `equivalent_to = None`. Zero baseline tests exercised `equivalent_to` in `LocalizedVBDriver`. | **Schema/heritage only** |

**Key audit finding for Section 1:** Because `examples/N2_localized_vb.yaml:35` and `build_diatomic(..., use_symmetry=True)` set `equivalent_to` on an **active** atom (`N2.is_active == True`), the super-cycle trigger must distinguish **spectator `equivalent_to` active** (which triggers the spectator super-cycle) from **active `equivalent_to` active** (which is molecular point-group equivalence between two active atoms, not a frozen spectator). Also, `CalculationDeck.validate()` (`phatpsy/schema.py:1807–1812`) returned early when `spin_unrestricted=False`, skipping `equivalent_to` target-existence and element-match validation on standard `masked_vb` decks (fixed in Stage 1 / PR #147).

---

## 2. Spectator Freezing Paths Across All Embedding Modes

### 2.1 Spectator Construction (`_frozen_env_from_atom` & `FrozenEnvironmentAtom`)

1. **`_frozen_env_from_atom(atom, sto_basis, basis_name)`** (`phatpsy/vb_driver.py:328–355`), called from:
   - `LocalizedVBDriver._solve_deck_internal` (`phatpsy/vb_driver.py:2156`) for every spectator atom (`not atom.virtual and not atom.is_active`),
   - `compute_delta_casscf_core_1s_be` (`phatpsy/chemisorption.py:1227`) for core-hole CVS-$\Delta$CASSCF calculations.
   - *(Other direct callers of `FrozenEnvironmentAtom.from_atomic_rhf` / `from_embedded_state` bypass `_frozen_env_from_atom`: `phatpsy/correlation_remainder.py:2088,2100`, `phatpsy/api/routes_stage3.py:907`, `phatpsy/embedding.py:2353`, `tests/test_ni_chemisorption.py:116–117`.)*
   - **Temporary-file serialization step (baseline; fixed in Stage 1 / PR #147):** When `atom.embedded_state` was an in-memory `EmbeddedAtomState` or `dict` (and `_embedded_state_path` was absent), `_frozen_env_from_atom` (`phatpsy/vb_driver.py:348–352`) dumped it to a `tempfile.NamedTemporaryFile("w", suffix=".json")` and immediately re-parsed it via `FrozenEnvironmentAtom.from_embedded_state(tf.name, ...)`.
   - **Closed-shell / odd-Z fallback bug:** When `embedded_state` is absent, line 354 computes `n_occ = (int(round(z_nuc)) + 1) // 2` and calls `FrozenEnvironmentAtom.from_atomic_rhf(z_nuc, center, sto_basis, n_occ=n_occ)`. For odd-Z spectators (e.g. `Ag`, `Z=47` $\to$ `n_occ=24`), this creates 24 doubly occupied columns (48 electrons, a spurious anion) unless `occ_weights` is supplied.

2. **`FrozenEnvironmentAtom`** (`phatpsy/embedding.py:717–862`):
   - **Baseline fields:** `z_nuc: float`, `center: Tuple[float,float,float]`, `basis: List[STO]`, `C_occ: np.ndarray` of shape `(nao_B, n_occ_B)` (single spin-restricted matrix), `occ_weights: Optional[np.ndarray]` of shape `(n_occ_B,)` (`1.0` = doubly occupied, `0.5` = singly occupied, representing $w_k = \frac{1}{2}(n_\alpha + n_\beta)$). Baseline had no `C_occ_alpha` / `C_occ_beta` separation (spin-resolved fields added to `from_embedded_state_dict` in Stage 1; full Level S1 embedding follows in Stage 2).
   - **`from_atomic_rhf`** (`phatpsy/embedding.py:725–774`):
     - Special case `21 <= Z <= 30, n_occ == 9` (active TM core): spherical ROHF for neutral `[Ar] 3d^(Z-20) 4s^2`, returning 9 `[Ar]` core orbitals (`return_occs={0:3, 1:2, 2:0}`).
     - Special case `Z == 28, n_occ == 14` (spectator Ni): spherical closed-shell RHF for **`[Ar] 3d^10` (zero `4s` occupation)** returning 14 doubly occupied orbitals (`return_occs={0:3, 1:2, 2:1}`). Thus frozen Ni spectators sit in a closed-shell $3d^{10}$ configuration, whereas active Ni atoms sit in $3d^8 4s^2$ (`^3F`, triplet).
     - General case: spin-restricted RHF `F = h + 2J(D) - K(D)`, taking lowest `n_occ` orbitals, `occ_weights=None`.
   - **`from_embedded_state`** (`phatpsy/embedding.py:777–831` at baseline):
     - Read **only `coeff_alpha`** (`L819`: `ca = float(c_entry["coeff_alpha"])`), ignoring `coeff_beta` even when the JSON is spin-unrestricted (fixed in Stage 1 via `from_embedded_state_dict`).
     - Thresholds `occ_alpha >= 0.5` and `occ_beta >= 0.5` into binary `0.0/1.0`, storing `weights = 0.5*(oa + ob)`.
     - Cholesky-orthonormalizes `C_occ` under `S_EE` (`C_occ @ cholesky(inv(S_orb))`) without accounting for `weights` or distinguishing core from valence, mixing core and valence columns if they overlap slightly.
     - Fails with `KeyError` if the JSON `basis_functions` do not match `atom_basis(center, symbol, basis_name)` to `< 1e-4` in `zeta`.

### 2.2 Embedding Modes & Matrix Assembly

| Mode | Entry Point | How `C_env` / `occ_weights` Is Handled | Closed-Shell & Core/Valence Mixing Assumptions |
| :--- | :--- | :--- | :--- |
| **`exact_backprojected`** (Level E1) | `phatpsy/vb_driver.py:2416–2452` $\to$ `phatpsy/embedding.py:400–622` (`embed_from_full_integrals`) | Stacks `C_core_active` (top `n_act_ao` rows) and all spectator `se.C_occ` blocks into one `(n_total_ao, n_env)` matrix `C_env_all`. Computes `D_B = C_env @ inv(C_env^T S C_env) @ C_env^T`, `L = I_A - D_B S I_A`, `F_B = h + 2 J(D_B) - K(D_B)`. | **1. `se.occ_weights` is silently dropped:** every column of `C_env_all` is forced to `2.0` electrons (`2 J(D_B) - K(D_B)`). Loading a spin-polarized `embedded_state` with `w=0.5` singly occupied orbitals into `exact_backprojected` silently doubles those electrons. **2. Joint core + spectator mixing:** active core `C_core_active` and spectator `se.C_occ` are inverted jointly in one `S_orb = C_env^T S C_env` (good for strict orthogonality `L^T S C_env = 0`, requires linear independence). **3. Restricted only:** single spin-averaged `F_B` and single `L` for $\alpha$ and $\beta$. |
| **`exact_joint_pk`** (Level E3 general 3D) | `phatpsy/vb_driver.py:2405–2415` $\to$ `phatpsy/embedding.py:1183–1706` (`embed_polyatomic_in_environment`) | Passes `core_envs_for_diat + spec_envs`. Honors `occ_weights` via `D_half = C_orth diag(w) C_orth^T`, `D_tot = 2 D_half`, and scales `S_AB_orb`, `F_AB_orb`, `S_BB_orb`, `F_BB_orb` by `sqrt(w)`. | **Spin-averaged (restricted) only:** uses `w = 0.5*(n_a + n_b)` so $\alpha$ and $\beta$ active electrons feel the same `K_AA` and `P_B` (no spin-polarized exchange or spin-channel Pauli exclusion). Scaling `S_BB_orb` off-diagonals by `sqrt(w_i w_j)` works as a weighted projector but cannot distinguish $\alpha$ from $\beta$. |
| **`model_potential`** (Quadrature-free) | `phatpsy/vb_driver.py:2478–2490` $\to$ `phatpsy/embedding.py:1709–2068` (`embed_model_potential_spectators`) | First embeds active cores via `embed_from_full_integrals` (`L2457`), then applies spectator `embed_model_potential_spectators` sequentially on top of `ints`. Honors `occ_weights` via `D_half` / `sqrt(w)`. | **1. Spin-averaged only** (same `D_half` / `w_occ` limitation). **2. Sequential core-then-spectator projection:** active cores and spectators are not jointly inverted in `S_BB^{-1}`. **3. Optional `model_potential` dict** extracted only from `spec_atom.embedded_state.model_potential` (`phatpsy/vb_driver.py:479–492`). |
| **Collinear `Ni+CO` $C_{4v}$ pipeline** | `phatpsy/vb_driver.py:2235–2290` $\to$ `phatpsy/embedding.py:2349–2560` (`embed_collinear_in_c4v_slab`) | Triggered only when `active_atoms == [Ni, C, O]` collinear on $z$, `vb_orbital_specs` empty, `domain_mode.startswith("blyholder")`, and `env_mode == "exact_joint_pk"`. Picks **one** surface rep (`surf_cands[0]`) and **one** subsurface rep (`sub_cands[0]`), and hard-generates 8 rotated copies via `rotate_z_sto_matrix(rep.basis, k*pi/2)`. | Hardcodes $C_{4v}$ 8-neighbor geometry, assumes `surf_rep` and `sub_rep` share identical `basis` and `n_orb_per`, spin-averaged `w_occ`, and caches `S_BB_inv` on function attribute `_slab_cache` keyed by `_rep_fingerprint`. |
| **`all_electron` / `none`** | `phatpsy/vb_driver.py:2455–2477` | If `env_mode == "none"`, spectators are completely omitted (`full_ints` built over `active_atoms` only; `L2320`). If `core_mode == "all_electron"` and `spectator_atoms` present with `env_mode == "exact_backprojected"`, `C_core_active` is empty and `C_env_all` holds only spectator columns. | Consistent when `env_mode == "none"` (no spectators). |

---

## 3. Bulk Ni Central-Atom Self-Copy Gap

### 3.1 Deck Comparison: `Ni13_bulk_localized_vb.yaml` vs. Heritage `ni13.yaml`

| Aspect | `examples/Ni13_bulk_localized_vb.yaml:1–34` | `examples/ni13.yaml:1–184` (Heritage `phatpsy_scf`) |
| :--- | :--- | :--- |
| **Method / Partition** | `masked_vb`, `exact_backprojected`, `sto_ng`, `spin_unrestricted: false`. `Ni1` (`active: true`) + `Ni2..Ni13` (`active: false, fixed: true`). | Heritage `phatpsy_scf`. `Ni1` physical + `Ni2..Ni13` declared `equivalent_to: Ni1, virtual: true`. |
| **Spectator state** | Zero `equivalent_to`. `Ni2..Ni13` remain frozen in **isolated spherical closed-shell `[Ar] 3d^{10}` RHF** (`from_atomic_rhf`, `n_occ=14`, zero `4s`). | In Fortran `aloop.f90` / `scf.f90`, every SCF cycle copies `Ni1`'s updated embedded orbitals & model potential onto `Ni2..Ni13` via `SYMOP` (`Ni2, Ni6` pure translation; others chained `ISYM=4/-1, IXYZ=1`). |
| **Spin / Occupation** | Active `Ni1`: `[Ar]` frozen core (9 orbitals, screened by $3d^8 4s^2$) + 4 inactive + 2 active = $3d^8 4s^2$ (`net_spin: 2`, triplet, 1 det). **Mismatch:** active `Ni1` is $3d^8 4s^2$ triplet while spectators `Ni2..Ni13` are $3d^{10}$ closed-shell singlet. | All 13 Ni atoms carry the same $3d^8 4s^2$ (`spin: up`, `physical_net_spin: 2`) configuration self-consistently. |
| **Coordinate precision** | `R_NN = 4.710`, $z = \pm 3.330473$ Bohr. | `R_NN = 4.71`, $z = \pm 3.33$ Bohr. |

### 3.2 Mechanics of Self-Copying Active `Ni1`'s Converged OO State onto `Ni2..Ni13`

1. **Extracting the localized atomic state from active `Ni1`:**
   - In `Ni1/Ni12` (`len(active_atoms) == 1`), `Ni1`'s converged electronic state in bare AO space (`len(active_bases[0])`) consists of:
     - **Frozen core:** `C_core_active` (9 orbitals, occ `(1, 1)` each, `[Ar]`),
     - **Inactive valence:** note `L_proj` in `phatpsy/vb_driver.py:2969–2973`. When `spectator_atoms` is non-empty, `ints.L_backproj` has shape `(n_total_ao, n_act_ao)`, not `(n_act_ao, n_act_ao)`, so lines 2970–2973 fall back to projecting out `C_core_active` only on `bare_S`. The true full-space orbital is $L_{\text{ab}} \tilde{c} = [\tilde{c}; -P_{BA}\tilde{c}]$, whose local on-site A-block is the un-backprojected active coefficient vector $\tilde{c}$ orthogonally cleaned against `C_core_active` on $S_{1c}$ (or the Löwdin-orthogonalized on-site projection of $L_{\text{ab}} \tilde{c}$ onto atom `Ni1`'s AO block).
     - **Active valence:** `Ca_bare` (2 orbitals) with spin-resolved 1-RDM `(dm1_act_a, dm1_act_b)` from `cas_rdm1_and_natural_orbitals` (`phatpsy/localized_vb.py:459–518`). For FM `Ni1` (`nelec_act = (2, 0)`), `dm1_act_a = I_2`, `dm1_act_b = 0` — i.e., **15 occupied $\alpha$ orbitals (`9 core + 4 inact + 2 act`) and 13 occupied $\beta$ orbitals (`9 core + 4 inact`)**.
   - **Critical consequence:** Even for **ferromagnetic** `Ni1/Ni12` (no spin-flip), `Ni1`'s converged state is **open-shell (`15α, 13β`, $3d^8 4s^2$)**, not closed-shell (14 doubly occupied orbitals):
     - Copying 15 unweighted columns into restricted `C_occ` yields **30 electrons/spectator** ($\mathrm{Ni}^{2-}$) — catastrophic charge error.
     - Copying 14 columns arbitrarily drops one singly occupied $3d$ orbital and doubles the other — breaking $O_h$ cubic symmetry.
     - Therefore, self-copying open-shell `Ni1` onto `Ni2..Ni13` in `exact_backprojected` requires spin-resolved $(\alpha, \beta)$ spectator embedding `(C_env_a, C_env_b)` (the same upgrade needed for AFM `spin_flip` in §6).

2. **Core + valence partitioning, projector rank, and orthogonality in `exact_backprojected`:**
   - On `Ni1`, the 9 `[Ar]` core orbitals are frozen (`C_core_active`), while the 4 inactive + 2 active valence orbitals are optimized in the embedded metric $\tilde{S} = L^T S L$.
   - When copied to spectator `Ni_k`, `Ni_k`'s 15 $\alpha$ (and 13 $\beta$) columns must be re-orthonormalized on the one-center metric $S_{1c}(\mathrm{Ni}_k)$ (strictly preserving `C_core` orthogonal to valence) before assembly into `C_env_all_a` / `C_env_all_b`.
   - **Projector rank check in `SZ`:** `SZ` Ni has `1s, 2s, 2p(3), 3s, 3p(3), 3d(5), 4s` = **15 AOs total**. In `[Ar] 3d^8 4s^2` FM (`15α, 13β`), the $\alpha$ channel fills **all 15 AOs** (rank 15 = `nao_B`). Across `Ni2..Ni13` + `Ni1` core (`9 + 12×15 = 189` columns in `195` AOs), the system remains linearly independent (`189 < 195`, leaving 6 active $\alpha$ valence degrees of freedom on `Ni1`). Because `15` $\alpha$ columns fill the entire `SZ` span on `Ni_k`, $D_B^\alpha$ on `Ni_k` equals $S_{kk}^{-1}$ — any intra-atomic rotation of `Ni1`'s $\alpha$ orbitals leaves $D_B^\alpha$ invariant in `SZ`. Only the $\beta$ channel (`13/15` AOs, 2 holes) and larger bases (`SZP`/`DZ`/`DZP`: `18/30/33` AOs $> 15$) carry orbital-shape dependence on the spectator.

3. **Basis mismatch handling (`SZP_mixed` and `DZP_mixed`):**
   - In `bulk_ni_showcase.json`, `SZP_mixed` puts `SZP` (18 AOs) on active `Ni1` and `SZ` (15 AOs) on spectators `Ni2..Ni13`; `DZP_mixed` puts `DZP` (33 AOs) on `Ni1` and `SZ` (15 AOs) on `Ni2..Ni13`.
   - **Three candidate policies:**
     1. **Forbid mismatch / require matched basis** (via `equivalent_to` basis inheritance when spectator `basis` is unset). *Downside:* forces `Ni1/Ni12` from `198` (`SZP_mixed`) $\to$ `234` (`SZP`, crossing `nao_py=220`) and `213` (`DZP_mixed`) $\to$ `429` (`DZP`).
     2. **Least-squares $S$-projection** (`min ||chi_spec c_spec - chi_act c_act||_2`) onto the spectator's smaller basis via exact 1-center cross-overlap: $c_{\text{spec}} = S_{\text{spec,spec}}^{-1} S_{\text{spec,act}} c_{\text{act}}$, followed by $S_{\text{spec,spec}}$-orthonormalization and reporting projection completeness $\eta_k = \|P_{\text{spec}} \phi_k\|^2 / \|\phi_k\|^2$.
     3. **Naive index truncation:** invalid for `DZP` $\to$ `SZ` because `DZ` splits each radial shell into two exponents neither of which equals the `SZ` exponent.
   - **Adopted ruling (`R3` Option A):** Default to `"error"` (matched basis via inheritance); provide explicit opt-in `"project"` with mandatory `min_projection_overlap` diagnostic.

---

## 4. Convergence Criteria & Damping

### 4.1 Candidate Outer Fixed-Point Convergence Metrics

Let $k = 0, 1, 2, \dots$ index outer super-cycles. At cycle $k$, spectators hold $(D_{\text{spec}}^{(k)}, P_B^{(k)})$, the inner solver yields $(E^{(k)}, D_{\text{act}}^{(k)})$, and extraction + symmetry transform produces raw target spectator densities $\tilde{D}_{\text{spec}}^{(k+1)}$.

1. **Energy change:** $|\Delta E^{(k)}| = |E^{(k)} - E^{(k-1)}|$ (default `1e-6 Ha`). Necessary, but insufficient alone because a fixed-point loop can stall or oscillate in orbital space on a flat energy plateau.
2. **Gauge-invariant 1-RDM / density difference norm (primary orbital metric):** Raw MO coefficient differences suffer from arbitrary sign flips and intra-subspace rotations. The metric-weighted spin-resolved 1-RDM change (using the **pre-mixed** residual $\tilde{D}^{(k+1)} - D^{(k)}$, not post-damped, so heavy damping cannot fake convergence) is strictly gauge-invariant:

$$\delta D_{\text{spec}}^{(k)} = \max_{B \in \mathcal{E},\; \sigma \in \{\alpha,\beta\}} \left\lVert S_{BB}^{1/2} \left( \tilde{D}_{B,\sigma}^{(k+1)} - D_{B,\sigma}^{(k)} \right) S_{BB}^{1/2} \right\rVert_F$$

   Default tolerance: `1e-5`.
3. **Environment projector / subspace change (secondary embedding metric):** For $\hat{P}_{B,\sigma} = S^{1/2} D_{B,\sigma} S^{1/2}$:

$$\delta P_B^{(k)} = \max_{\sigma} \left\lVert \hat{P}_{B,\sigma}^{(k+1)} - \hat{P}_{B,\sigma}^{(k)} \right\rVert_F$$

   (equivalently $\sqrt{2 \sum_j \sin^2 \theta_j}$ over principal angles). In `exact_backprojected`, $\delta P_B \to 0$ guarantees $\tilde{S}, \tilde{h}, \tilde{V}$ have converged.

**Composite convergence criterion:** Require both $|\Delta E^{(k)}| \le \tau_E$ and $\delta D_{\text{spec}}^{(k)} \le \tau_D$, with $\delta P_B^{(k)}$ logged.

### 4.2 Oscillation, Charge-Sloshing & Limit-Cycle Risks

- **Risks:** (1) $4s \leftrightarrow 3d$ population sloshing (2-cycle oscillation); (2) crystal-field / $3d$-hole axis flipping in near-degenerate $t_{2g}/e_g$ manifolds unless warm-started and damped; (3) spin-polarization feedback overshoot in AFM loops.
- **Damping & mixing:** Mix in gauge-invariant 1-RDM space ($D_{B,\sigma}^{(k+1)} = (1 - \alpha) D_{B,\sigma}^{(k)} + \alpha \tilde{D}_{B,\sigma}^{(k+1)}$, default $\alpha = 0.5$ with adaptive back-off $\alpha \leftarrow 0.5\alpha$ when $\|R^{(k)}\| > 1.2\|R^{(k-1)}\|$), then obtain orthonormal columns via natural-orbital diagonalization of $S_{BB}^{1/2} D_{B,\sigma}^{(k+1)} S_{BB}^{1/2}$ (Grassmann projection to top $n_\sigma$ for integer-occupied channels). Activate SVD-regularized Pulay DIIS / Anderson acceleration (history window $m=5$; never normal equations) from cycle 3 onward.
- **Warm-start vs. cold-start:** Warm-start inner `MaskedVB` from cycle $k-1$'s `loc_orbs_emb` and Track A Davidson `ci0_guess` (`phatpsy/localized_vb.py:383`) to cut later-cycle OO iterations by ~3–5$\times$ and suppress degenerate-basin hopping. Retain optional cold-start flag for uniqueness tests.
- **Cycle cap & stop reasons:** Default `max_super_cycles = 20`. Explicit `super_cycle.stop_reason` enum: `"converged"`, `"max_super_cycles_reached"`, `"oscillation_detected"`, `"inner_not_converged"`, `"frozen_opt_out"`.

---

## 5. Energy Stationarity & Variational Status

### 5.1 Inner Variationality vs. Outer Fixed-Point Non-Variationality

1. **Inner solve (at fixed spectator state/projector $B^{(k)}$):**
   - `LocalizedVB` / `MaskedVB` / `OO-CAS` (`vb_wavefunction="cas"`): **strictly variational** in $(\tilde{X}_i, \tilde{X}_a, c_{\text{CI}})$ for fixed $C_{\text{env}}^{(k)}$ under `exact_backprojected` (Level E1). Under `exact_joint_pk` / `model_potential` (Levels E2/E3), variational for the effective embedded Hamiltonian $\tilde{H}(B^{(k)})$.
   - `MC-PDFT` / `OO-MC-PDFT`: non-variational DFT on-top functional; stationary only when converged without hitting `interpretability_rotation_guard`, `ref_rise_guard`, or `max_iter`.
   - `PT2` / `OO-PT2`: strictly **non-variational** (guarded by `pt2_max_ref_rise_ha = 0.05 Ha`).
2. **Outer super-cycle (updating $B^{(k)} \to B^{(k+1)}$ from active sibling $A^{(k)}$):**
   - **Strictly non-variational fixed-point iteration.** Updating $C_{\text{env}}$ changes $\tilde{H}(B^{(k)})$, $E_{\text{core}}(B^{(k)})$, and $\operatorname{im}(L(B^{(k)}))$ simultaneously. At the fixed point, $\partial E/\partial \theta_A = 0$ holds, **but** $\partial E/\partial C_{\text{spec}} \neq 0$ in general. Energies are **not** guaranteed monotonic across outer cycles.

### 5.2 Nuclear Gradients, Hellmann-Feynman & Pulay Response

$$\frac{dE^*(R)}{dR} = \left.\frac{\partial E}{\partial R}\right|_{\theta_A^*, C_{\text{spec}}^*} + \underbrace{\frac{\partial E}{\partial \theta_A}\frac{d\theta_A^*}{dR}}_{= 0 \text{ (inner variational)}} + \underbrace{\frac{\partial E}{\partial C_{\text{spec}}} \cdot \frac{dC_{\text{spec}}^*}{dR}}_{\neq 0 \text{ (omitted by current analytic gradient)}}$$

- `_compute_sto_ng_nuclear_gradient` (`phatpsy/vb_driver.py:4040–4195`) computes only the first term (exact Pulay + Schur-complement derivative of $L(R)$ at fixed $C_{\text{env}}$).
- `LocalizedVBDriver.energy_and_gradient` (`phatpsy/vb_driver.py:3941`) at baseline unconditionally stripped `a.equivalent_to = None` on all atoms.
- **Adopted policy (`R5` Option A):** Return `has_analytical_gradient(deck) = False` whenever super-cycle is active; raise `ValueError` on explicit `method="analytical"`; preserve spectator `equivalent_to` in finite-difference gradients (`method="finite_difference"`, tightening outer tolerances); recommend converging the clean substrate once with super-cycle, freezing spectators (`fixed_state` / `embedded_state`), and running analytical-gradient adsorbate opt/NEB/IRC/Hessians on that fixed, strictly variational PES.

### 5.3 Energy-Difference Consistency (`E_ads`)

Because `exact_backprojected` adds $E_{\text{core}}(B) = \sum_B E_{\text{self}}(B) + E_{\text{int}}(B,B')$ into `vnn` (`phatpsy/embedding.py:478`), if spectators in `ads+slab` converge to a different electronic state $B_{\text{ads}}^*$ than in `clean slab` $B_{\text{clean}}^*$ (e.g., 5 mHa/spectator shift), $E_{\text{ads}}$ acquires an extensive artifact of $9 \times 5 = 45\text{ mHa} \approx 28\text{ kcal/mol}$. Either hold spectators frozen at the super-cycle-converged clean-slab state $B_{\text{clean}}^*$, or map spectators only to unperturbed active border atoms and report $\Delta E_{\text{env}} = E_{\text{core}}(B_{\text{ads}}^*) - E_{\text{core}}(B_{\text{clean}}^*)$.

### 5.4 Virial Ratio `-V/T` in `exact_backprojected`

At baseline (`phatpsy/vb_driver.py:3003–3012`), `kinetic_energy` summed over **active atoms only**, while `total_energy` included `ints.vnn = e_core_B + vnn_full` (all spectators), inflating raw `-V/T` to `13.9800` on `Ni1/Ni12` (`docs/user/bulk_ni.md:121`). Computing `full_cluster_virial_ratio` from $T_{\text{full}} = \operatorname{Tr}[(D_{\text{env}} + L D_{\text{act}} L^T) T_{\text{full}}]$ using `ab_ints.T` restores a physically meaningful virial check ($\approx 2.00$) (implemented in Stage 1 / PR #147).

### 5.5 Interaction with `MC-PDFT` / `OO-MC-PDFT` / `PT2` / `OO-PT2` (Contract C1)

`mc_pdft_functional` and `pt2_method` remain mutually exclusive (`phatpsy/vb_driver.py:3387–3391`); `mask_hops=1` + `OO-PT2` remains forbidden. Per **`R6` Option A**, converge the outer super-cycle at the variational `MaskedVB` / `OO-CAS` level first, then evaluate `MC-PDFT` / `OO-MC-PDFT` / `PT2` / `OO-PT2` **once** on the converged embedded Hamiltonian.

---

## 6. Spin-Flip Resurrection for AFM Equivalent Spectators

### 6.1 Inventory of Existing `spin_flip` / `QFLIP` / Bipartiteness Machinery

- **Schema (`phatpsy/schema.py:1122–1150`):** `AtomConfig.spin_flip: bool = False`, `AtomConfig.spin: Optional[str] = None`, `SymmetrySpec.qflip: bool`. In `__post_init__`, `spin="down"` forced `spin_flip=True` and vice versa — creating a semantic trap between absolute `"down"` vs. legacy relative `QFLIP` (`s_atom.spin != p_atom.spin`, `phatpsy/schema.py:2591–2597`).
- **Deprecations & Shims:** `phatpsy/builder.py:345,428–442` (`auto_spin_flip` deprecated); `phatpsy/spin.py:472–536` (`assign_alternating_spin` deprecated; `find_odd_cycle` `L60` and `NonBipartiteSpinGraphError` `L16` remain active); `phatpsy/formats.py:569,636–650` (ASE/CIF magnetic moment mapping); `phatpsy/env_diagnostics.py:82,94,287,616` (`solve_isolated_atom_uhf(..., spin_flip=True)` already swaps $\alpha \leftrightarrow \beta$); `phatpsy/benchmarks.py:867,883`.

### 6.2 Requirements for Spin-Resolved $(\alpha, \beta)$ Spectator Embedding

1. **`FrozenEnvironmentAtom` extension (`phatpsy/embedding.py:717`):** Add optional `C_occ_alpha`, `C_occ_beta`, `occ_weights_alpha`, `occ_weights_beta` (defaulting to closed-shell `C_occ` / `occ_weights` for backward compatibility). Fix `from_embedded_state` to read both `coeff_alpha` and `coeff_beta` (done in Stage 1 via `from_embedded_state_dict`).
2. **Level S1 vs. Level S2 (`R2` Option A chooses Level S1):**
   - **Level S1:** Common closed-shell orthogonalizing projector $L_{\text{core+closed}}$ paired with spin-split spectator Fock operators $F^B_\alpha = h + J(D_{B,\alpha}+D_{B,\beta}) - K(D_{B,\alpha})$ and $F^B_\beta = h + J(D_{B,\alpha}+D_{B,\beta}) - K(D_{B,\beta})$. Preserves a single spatial AO basis, single $\tilde{V}$ (`memmap` compatible), and avoids rewriting `MaskedVB` + `MC-PDFT` for unrestricted spatial orbitals.
   - **Level S2 (deferred):** Full spin-different projectors $L_\alpha \neq L_\beta$, tripling ERI storage ($\tilde{V}_{\alpha\alpha}, \tilde{V}_{\beta\beta}, \tilde{V}_{\alpha\beta}$) and introducing $S^2$ contamination in CAS.
3. **Zero-spin active sibling edge case:** In a closed-shell or exact spin-adapted singlet ($S=0, M_S=0$) CAS state, `dm1_act_a == dm1_act_b` identically. Swapping $\alpha \leftrightarrow \beta$ is a no-op; emit an explicit warning when $\|D_{A,\alpha} - D_{A,\beta}\|_F < 10^{-8}$.
4. **Odd-cycle / FCC magnetic frustration (`Ni13`, `Ni4/Ni9`):** A star `equivalent_to` graph (`Ni2..Ni13` $\to$ `Ni1` with `spin_flip=True`) is mathematically bipartite even when the physical FCC bond graph has triangles. Warn on nearest-neighbor parallel-spin pairs on frustrated lattices rather than raising `NonBipartiteSpinGraphError`.

---

## 7. Symmetry Operations (`symmetry_op` / `symmetry_axis`) Orbital Transforms

### 7.1 Audit of Existing Code & Heritage Fortran Bugs

1. **Sequential chaining vs. parent-relative semantics:** `resolve_atom_coordinates` (`phatpsy/schema.py:1705–1734`) and `legacy/symxyz.f:47` (`LAST = IATOM - 1`) apply `symmetry_op` sequentially to the previous same-element atom, making `examples/ni13.yaml:47–83` order-dependent. Per **`R8` Option A**, the LVB super-cycle uses order-independent **parent-relative** semantics (`spec = Op(equivalent_to)`), leaving legacy `resolve_atom_coordinates` untouched for heritage `phatpsy_scf`.
2. **Heritage Fortran `SYMOP` dead-`GAMMA` bug:** In `legacy/symop.f:75–87` and `src/symmetry.f90:147–170`, `SYMOP` computes `(ALPHA, BETA, GAMMA)` (`GAMMA = -PI/2` for `IXYZ = 10` Y-axis), but `GENDC` reads only `ALPHA_ANG` and `BETA_ANG` — `GAMMA` is ignored. The LVB super-cycle must implement exact $O(3)$ transforms in Python, never wrapping legacy `SYMOP`.
3. **`evaluate_real_sto` $l \ge 3$ fallback:** `phatpsy/volumetric.py:378–380` implements Condon-Shortley real harmonics only for $l \le 2$, whereas `phatpsy/embedding.py:52–72` (`real_spherical_harmonics`) is exact for arbitrary $l$. Transform helpers must use `embedding.py:real_spherical_harmonics`.

### 7.2 Exact Real Spherical-Harmonic STO Transformation Matrices (Condon-Shortley Convention)

Each real STO has angular part $S_{l,m}(\hat{\mathbf{r}}) = (-1)^{|m|} N_{l,|m|} P_l^{|m|}(\cos\theta) \{\cos m\phi,\, 1,\, \sin|m|\phi\}$. Under active $R \in O(3)$ ($\psi'(\mathbf{r}) = \psi(R^T \mathbf{r})$), each shell's coefficients transform as $\mathbf{c}'^{(l)} = \mathbf{U}^{(l)}(R)\,\mathbf{c}^{(l)}$ with

$$U^{(l)}_{m,m'}(R) = \int_{S^2} S_{l,m}(\hat{\mathbf{r}})\,S_{l,m'}(R^T \hat{\mathbf{r}})\,d\Omega = (-1)^{|m|+|m'|}\, D^{(l,\text{plain})}_{m,m'}(R).$$

| Operation | `R` on `(x,y,z)` | Exact Action $U^{(l)}_{m,m'}(R)$ | Explicit Signs: $s\,(0)$, $p\,(0,+1,-1)$, $d\,(0,+1,-1,+2,-2)$ |
| :--- | :--- | :--- | :--- |
| **Translation (default)** | $I_3$ | $\delta_{m,m'}$ | $s:+1$; $p:(+1,+1,+1)$; $d:(+1,+1,+1,+1,+1)$ |
| **Inversion** (`op=-2`) | $-I_3$ | $(-1)^l\,\delta_{m,m'}$ | $s:+1$; $p:(-1,-1,-1)$; $d:(+1,+1,+1,+1,+1)$; $f:-I_7$ |
| **Reflection $\sigma_z$** (`op=-1, axis=1`) | $(x,y,-z)$ | $(-1)^{l-\lvert m\rvert}\,\delta_{m,m'}$ | $s:+1$; $p:(-1,+1,+1)$; $d:(+1,-1,-1,+1,+1)$ |
| **Reflection $\sigma_y$** (`op=-1, axis=10`) | $(x,-y,z)$ | $(+1 \text{ if } m \ge 0 \text{ else } -1)\,\delta_{m,m'}$ | $s:+1$; $p:(+1,+1,-1)$; $d:(+1,+1,-1,+1,-1)$ |
| **Reflection $\sigma_x$** (`op=-1, axis=100`) | $(-x,y,z)$ | $((-1)^{\lvert m\rvert} \text{ if } m \ge 0 \text{ else } (-1)^{\lvert m\rvert+1})\,\delta_{m,m'}$ | $s:+1$; $p:(+1,-1,+1)$; $d:(+1,-1,+1,+1,-1)$ |
| **Proper $C_n(z)$** (`op=n, axis=1`, $\phi=\frac{2\pi}{n}$) | $R_z(\phi)$ | $m=0:1$; $(+m,-m)$ block $\begin{pmatrix}\cos m\phi & -\sin m\phi \\ \sin m\phi & \cos m\phi\end{pmatrix}$ (`embedding.py:2074`) | Condon-Shortley cancels since $\lvert+m\rvert = \lvert-m\rvert$. |
| **Proper $C_n(x), C_n(y)$, general $R \in SO(3)$** | $R$ | Exact Gauss-Legendre $\times$ uniform-$\phi$ quadrature of $\int S_{l,m}(\hat{\mathbf{r}}) S_{l,m'}(R^T\hat{\mathbf{r}}) d\Omega$ (exact to $10^{-15}$) | Condon-Shortley flips odd-$\lvert m\rvert$ $\leftrightarrow$ even-$\lvert m\rvert$ couplings (e.g., $R_y(\pi/2): p_z \mapsto p_x = -S_{1,+1}$). |
| **Improper $S_n$** (`op=-n, n>=3`) | $\sigma_\perp R_{\text{axis}}(\frac{2\pi}{n})$ | $U^{(l)}(\sigma_\perp)\,U^{(l)}(R_{\text{axis}}(\frac{2\pi}{n}))$ | Unified $O(3)$ quadrature with $\det R = -1$. |

- **Axial-vector spin:** Spatial inversion and mirror reflections never flip collinear spin; spin reversal is strictly an explicit `spin_flip: true`.
- **Verification invariants:** $U(R)^T S_{1c} U(R) = S_{1c}$, homomorphism $U(R_1 R_2) = U(R_1) U(R_2)$, real-space point-wise identity $\sum_\mu (U(R)c)_\mu \chi_\mu(\mathbf{r}) = \sum_\mu c_\mu \chi_\mu(R^T \mathbf{r})$, and two-center overlap preservation $S_{AB}(R\mathbf{d}) = U_A(R) S_{AB}(\mathbf{d}) U_B(R)^T$.

---

## 8. Defect & Complex Surface Clusters (Broken / Relaxed Symmetry)

| Scenario | Symmetry Status | Recommended Strategy | Pitfall if Naive `equivalent_to` Used |
| :--- | :--- | :--- | :--- |
| **Bulk FCC `Ni1/Ni12`** | Full $O_h$ translation equivalence | All 12 `Ni2..Ni13` `equivalent_to: Ni1` (super-cycle ON). | Basis mismatch if `SZP_mixed`/`DZP_mixed` without $S$-projection (§3.2). |
| **Clean `Ni4/Ni9(100)`** | $C_{4v}$ within top layer; subsurface `Ni5` is Layer 2 | Surface border `Ni6..Ni13` `equivalent_to` matching active `Ni1..Ni4`; subsurface `Ni5` frozen at bulk `embedded_state`. | Mapping subsurface `Ni5` to surface `Ni1` puts surface undercoordination into subsurface hollow. |
| **Chemisorption `CO/Ni(100)`, `NO/Ni(100)`** | Adsorbate breaks local symmetry | Use clean-slab super-cycle-converged `embedded_state` on spectators (`fixed_state: true`), or map outer spectators only to unperturbed active buffer Ni. | **Image-adsorbate polarization bleed:** copying adsorbate-bound Ni onto border spectators creates a fake dipole array and corrupts `E_ads` via $\Delta E_{\text{env}}$ (§5.3). |
| **Vacancies, dopants, impurities** | Point defect breaks local symmetry | Active region holds defect + 1st shell; outer spectators stay frozen at host-bulk `embedded_state`. | Defect polarization propagates across spectators. |
| **Steps, kinks, edges, corners** | Distinct coordination numbers | Selective equivalence by coordination class; bulk spectators frozen. | Cross-class mapping smears step dipole. |
| **Relaxed / reconstructed layers** (`ni100_slab_showcase.json` $z$-scan) | $z$ displaced while borders sit at bulk $z$ | Move lateral spectators with the relaxed layer if testing uniform 1D relaxation, or keep border frozen and disclose edge shear. | Super-cycle alone without moving `Ni6..Ni13` coordinates does not remove geometric shear. |

**Validation guardrails:**
- **Hard errors (`ValueError`):** nonexistent ID, self-reference, cyclic chain, element mismatch, virtual target (exempting heritage `phatpsy_scf` virtual-to-virtual).
- **Warnings (`UserWarning`, recorded in provenance):** adsorbate/heteroatom bond mismatch (image-adsorbate polarization bleed), coordination-number or layer-height mismatch, or declared `symmetry_op` inconsistent with explicit coordinates.

---

## 9. Scaling & Computational Cost

### 9.1 Per-Outer-Cycle Breakdown by Embedding Mode

| Component | `exact_backprojected` (`sto_ng`, `nao_py <= 220`) | `exact_backprojected` (`sto_ng`, `nao_py > 220`, Track B `memmap`) | `exact_joint_pk` | `model_potential` |
| :--- | :--- | :--- | :--- | :--- |
| **Invariant across outer cycles (compute once)** | `ab_ints`, `pyscf_ctx_ab`, and cached `pyscf_ctx_ab._eri_s8` (`phatpsy/embedding.py:515–521`). | `ab_ints`, `pyscf_ctx_ab` (`_eri_s8` not cached above `220`). | `full_ints`, `S_AE`/`S_EE`, 1c matrices, `ProlateGrid` geometries/AO grids. | `full_ints`, active 1c data, `S_AE`/`S_EE`, 1c matrices, `compute_genvab` radial bases. |
| **Rebuilt every outer cycle** | `C_env_all`, `S_orb^{-1}`, `D_B`, `L`, `scf._vhf.incore(_eri_s8, D_B_py)`, `ao2mo.incore.full(_eri_s8, L_py)`, `S_eff/h_eff/eri_eff`, inner OO. | Same plus full `_pyscf_jk_and_ao2mo_direct_parallel` streaming into `MemmapERIStore`. | `D_half`, `one_center_coulomb_potential`, `V_es_AA`, `K_AA`, `F_AB`, `S_BB_orb^{-1}`, `F_BB_orb`, inner OO. | `D_half`, `analytical_l0_electrostatic_matrix`, `Q_E`, `K_AA` (2c-RI), `F_AB`, `S_BB_orb^{-1}`, inner OO. |
| **Warm-start savings** | Later cycles need ~20–35% of cold-start inner OO iterations using `loc_orbs_emb` + Davidson `ci0_guess`. | Same inner OO savings; direct AO streaming dominates. | Same inner OO savings. | Fastest rebuild ($O(N_{\text{act}} N_{\text{spec}})$ analytical 2c ops). |

### 9.2 Exact AO Dimensions & Wall-Time / RSS Estimates (`exact_backprojected`, `THREADS=1`)

Exact AO counts from `phatpsy/data/clementi_sto.json` and `phatpsy/basis.py:284–395` (`Ni`: `SZ=15, SZP=18, DZ=30, DZP=33`; `C/N/O`: `SZ=5, SZP=10, DZ=10, DZP=15`). Super-cycle timings are engineering estimates anchored to measured single-cycle times in `data/showcase/{bulk_ni,ni100_slab,co_ni100}_showcase.json`, assuming `N_super ≈ 5–8`:

| System | Basis | `nao_act / nao_full` | `nao_py > 220` Cliff? | 1-Cycle Wall (`THREADS=1`) | Est. Multiplier (`N_super=6`) | Est. Super-Cycle Wall | Est. Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ni1/Ni12`** | `SZ` | `15 / 195` | No (`_eri_s8` cached) | `182–208 s` | `~2.0–2.5×` | `~6–8 min` | `< 450 MB` |
| **`Ni1/Ni12`** | `SZP_mixed` ($S$-proj) | `18 / 198` | No (`_eri_s8` cached) | `234 s` | `~2.0–2.5×` | `~8–10 min` | `< 500 MB` |
| **`Ni1/Ni12`** | Full `SZP` (matched) | `18 / 234` | **Yes** (direct stream) | *est. `~350 s`* | `~4.5–5.5×` | `~25–32 min` | `< 800 MB` |
| **`Ni1/Ni12`** | `DZP_mixed` ($S$-proj) | `33 / 213` | No (`_eri_s8` cached) | `361 s` | `~2.2–2.8×` | `~13–17 min` | `< 900 MB` |
| **`Ni1/Ni12`** | Full `DZ` (matched) | `30 / 390` | **Yes** (direct stream) | *est. `~45 min`* | `~5.0–6.0×` | `~3.8–4.5 hr` | `~1.5–2.5 GB` |
| **`Ni4/Ni9`** | `SZ` | `60 / 195` | No (`_eri_s8` cached) | `73–212 s` | `~2.5–3.5×` | `~5–10 min` | `< 600 MB` |
| **`Ni4/Ni9`** | `SZP_mixed` ($S$-proj) | `72 / 207` | No (`_eri_s8` cached) | `365 s` | `~2.5–3.5×` | `~15–21 min` | `< 1.2 GB` |
| **`Ni4/Ni9`** | `DZP_mixed` ($S$-proj) | `132 / 267` | **Yes** (`memmap` `588 MiB`) | `2945 s` (`49 min`) | `~3.5–4.5×` | `~2.9–3.7 hr` | `~2.0–3.0 GB` |
| **`Ni4/Ni9`** | Full `DZ` (matched) | `120 / 390` | **Yes** (`memmap` `402 MiB`) | *est. `1.5–2.5 hr`* | `~4.5–5.5×` | `~7–13 hr` | `~2.5–3.5 GB` |
| **`CO/Ni4/Ni9`** | `SZ` | `70 / 205` | No (`_eri_s8` cached) | `98–140 s` | `~2.5–3.5×` (frozen `1.0×`) | `~5–8 min` (frozen `1.0×`) | `< 800 MB` |
| **`CO/Ni4/Ni9`** | `SZP_mixed` | `92 / 227` | **Yes** | `1020–1225 s` | `~4.0–5.0×` (frozen `1.0×`) | `~1.1–1.7 hr` (frozen `1.0×`) | `~1.5–2.0 GB` |
| **`NO/Ni4/Ni9`** | `SZ` (`CAS(11,11)`) | `70 / 205` | No (`_eri_s8` cached) | `~120–180 s` | `~2.5–3.5×` (frozen `1.0×`) | `~6–10 min` (frozen `1.0×`) | `< 1.0 GB` |
| **`NO/Ni4/Ni9`** | Full `DZ` (`memmap`) | `140 / 410` | **Yes** (`memmap` `746 MiB`) | *est. `~2.5 hr`* | `~4.5–5.5×` (frozen `1.0×`) | `~11–14 hr` (frozen `1.0×`) | `3.38 GB` (measured) |

---

## 10. Deck Vocabulary & Schema Reconciliation

### 10.1 Equivalence Inheritance Rule (`R9` Option A)

Four orthogonal axes per atom:
1. **Kind:** physical vs. `virtual: bool` (retire "real").
2. **Position:** free vs. `clamped: bool` (renaming `fixed`, kept as deprecated alias preserving canonical `deck_hash`).
3. **Electronic state:** variational vs. `fixed_state: bool` (prescribed/frozen electronic state; explicit per-atom opt-out).
4. **Participation:** `active: Optional[bool]` (active embedding region $\mathcal{A}$ vs. environment $\mathcal{B}$).

**Refined inheritance rule:** An equivalent atom inherits any **unspecified** axis from its `equivalent_to` reference; an **explicitly declared** axis overrides inheritance on that axis only. Thus `active: false` + `equivalent_to: Ni1` means environment region $\mathcal{B}$ with electronic state updated from active `Ni1`, while `fixed_state: true` or `control.spectator_update: frozen` opts out.

### 10.2 Target YAML & Provenance Schema

```yaml
title: Bulk FCC Ni13 Super-Cycle Example
control:
  method: masked_vb
  environment_embedding: exact_backprojected
  spectator_update: auto
  max_super_cycles: 20
  super_cycle_etol: 1.0e-6
  super_cycle_dtol: 1.0e-5
  super_cycle_damping: 0.5
  super_cycle_diis: true
  super_cycle_basis_mismatch: error
geometry:
  - id: Ni1
    element: Ni
    xyz: [0.0, 0.0, 0.0]
    active: true
    clamped: true
  - id: Ni2
    element: Ni
    xyz: [4.71, 0.0, 0.0]
    active: false
    clamped: true
    equivalent_to: Ni1
    symmetry_op: identity
    spin_flip: false
  - id: Ni5
    element: Ni
    xyz: [0.0, 0.0, -3.330473]
    active: false
    clamped: true
    fixed_state: true
    embedded_state: data/ni_bulk_embedded.json
```

```json
{
  "spectator_super_cycle": {
    "mode": "super_cycle",
    "variational_status": "non_variational_outer_fixed_point",
    "spin_resolved_spectators": true,
    "basis_projection_used": false,
    "min_projection_overlap": 1.0,
    "converged": true,
    "stop_reason": "converged",
    "outer_cycles": 6,
    "final_delta_e_ha": 3.2e-7,
    "final_delta_d_spec": 4.1e-6,
    "final_delta_p_b": 2.8e-6,
    "history": []
  }
}
```

---

## 11. Showcase Dataset, Compromise Register & Docs Claims Impact

| Artifact | Current Published State | Impact of Super-Cycle |
| :--- | :--- | :--- |
| `examples/Ni13_bulk_localized_vb.yaml`, `data/showcase/bulk_ni_showcase.json`, `docs/user/bulk_ni.md` | 10 embedded rungs (`l0_strict_1c_sz` `-19491.418567 Ha` to `oo_mc_pdft_strict_dzp_mixed` `-19510.028647 Ha`) with zero `equivalent_to` and frozen `[Ar] 3d^{10}` spectators. | Largest scientific impact: adding `equivalent_to: Ni1` updates spectators to $3d^8 4s^2$, shifting total energies by tens of Hartrees. Retain frozen rungs as baseline (`R12` Option A) and append super-cycle rungs to price $\Delta E_{\text{super}}$. |
| `examples/Ni100_slab_localized_vb.yaml`, `data/showcase/ni100_slab_showcase.json`, `docs/user/ni100_slab.md` | 12 rungs (`mc_pdft_szp_mixed` `-19513.451443 Ha`, `lvb_dzp_mixed` `-19515.789748 Ha`). | Moderate-to-large impact if lateral `Ni6..Ni13` map to `Ni1..Ni4` (subsurface `Ni5` kept frozen bulk). Retain frozen baseline rungs and append super-cycle rungs. |
| `examples/CO_Ni100_*_localized_vb.yaml`, `data/showcase/co_ni100_showcase.json`, `docs/user/co_ni100.md` | 34 rungs (`CO/Ni1/Ni8` `lvb_dzp_mixed` `-47.680 kcal/mol`, `CO/Ni4/Ni9` `mc_pdft_szp_mixed_top` `+6.770 kcal/mol`). | Do not map spectators to adsorbate-bound Ni; add clean-slab-seeded frozen-spectator rungs alongside baseline. |
| `data/no_ni100_dissociation/` & `examples/NO_Ni100_*.yaml` | Frozen `CAS(9,10)` and `CAS(11,11)` baseline records. | Left untouched as frozen baselines. |
| `TM-C1`–`TM-C7` (`docs/development/tm-showcase-stage-a-audit.md:189–195`) | `TM-C2` cites finite cluster + frozen spectator embedding. | Super-cycle partially relieves `TM-C2` (removes $3d^{10}$ electronic mismatch); finite cluster/open BCs, `TM-C5`, and `TM-C6` remain. |
| `tools/check_tutorial_sync.py`, `data/tutorial_sync_manifest.json`, `tests/test_tm_stage_{c,d}_*.py` | Assert exact `deck_hash`, rung sets, and manifest values across docs/console/notebooks. | Additive rungs preserve existing hashes/gates cleanly until Stage 5 explicitly syncs all surfaces. |

---

## Rulings Summary (`R1`–`R13` — All Option A Approved Dec 28, 2026)

| ID | Topic | Options | Recommended | Ruling (Dec 28, 2026) |
| :--- | :--- | :--- | :---: | :---: |
| **R1** | Super-cycle trigger scope & active-to-active `equivalent_to` | **A:** Trigger only on spectator $\to$ active; active-to-active stays metadata. **B:** Error on active-to-active. **C:** Require explicit flag. | Option A | **Option A (Approved)** |
| **R2** | Spectator representation for open-shell active siblings | **A:** Spin-resolved Level S1 (common closed-shell projector + spin-split $F^B_\alpha, F^B_\beta$). **B:** Full Level S2 ($L_\alpha \neq L_\beta$, UHF `MaskedVB`). **C:** Weighted spin-averaged only. | Option A | **Option A (Approved)** |
| **R3** | Basis mismatch policy (`SZP_mixed` / `DZP_mixed`) | **A:** Default `"error"`, opt-in `"project"` with `min_projection_overlap` diagnostic. **B:** Silent auto-project. **C:** Strictly forbid mixed basis. | Option A | **Option A (Approved)** |
| **R4** | Outer convergence criteria, damping & rank preservation | **A:** Gate $\lvert\Delta E\rvert \le 10^{-6}$ AND pre-mixed $\delta D_{\text{spec}} \le 10^{-5}$ (log $\delta P_B$); 1-RDM mixing $\alpha=0.5$ + adaptive back-off + SVD DIIS from cycle 3; warm-start OO/Davidson; cap 20. **B:** Energy-only linear damping. **C:** Cold-start OO. | Option A | **Option A (Approved)** |
| **R5** | Nuclear gradients & geometry optimization under super-cycle | **A:** `has_analytical_gradient = False`; `method="analytical"` raises; FD preserves `equivalent_to` with tight tolerances. **B:** Warn and ignore $dC_{\text{spec}}/dR$. **C:** Coupled Z-vector response. | Option A | **Option A (Approved)** |
| **R6** | Coupling with `MC-PDFT` / `OO-MC-PDFT` / `PT2` / `OO-PT2` (C1) | **A:** Converge VB super-cycle first, run post-VB correlation once. **B:** Run correlated OO inside every outer cycle. | Option A | **Option A (Approved)** |
| **R7** | `spin_flip` semantics & singlet/frustration edge cases | **A:** Relative $\alpha \leftrightarrow \beta$ swap on equivalent spectators; warn on near-zero spin density; allow star-graph AFM on frustrated FCC with note. **B:** Absolute `"down"` only. **C:** Hard-error on zero-spin sibling. | Option A | **Option A (Approved)** |
| **R8** | `symmetry_op` / `symmetry_axis` chaining & general $O(3)$ | **A:** Parent-relative exact $O(3)$ Condon-Shortley real-SH transforms in Python; spin unchanged under improper ops; legacy chaining untouched. **B:** Replicate legacy sequential chaining. | Option A | **Option A (Approved)** |
| **R9** | Deck vocabulary & equivalence inheritance rule | **A:** Inherit unspecified axes; explicit values override on that axis only; `fixed_state` / `control.spectator_update: frozen` opt-out; `fixed` deprecated alias for `clamped`. **B:** Separate `spectator_equivalent_to` key. | Option A | **Option A (Approved)** |
| **R10** | Conflict between `equivalent_to` and `embedded_state` | **A:** Cycle-0 guess under super-cycle; held frozen under opt-out. **B:** Hard error on both set. | Option A | **Option A (Approved)** |
| **R11** | Defect / chemisorption polarization-bleed guard & `E_ads` | **A:** `UserWarning` + provenance flag on environment mismatch; document clean-slab frozen workflow; add $\Delta E_{\text{env}}$ helper. **B:** Hard error. | Option A | **Option A (Approved)** |
| **R12** | Showcase datasets, canonical decks, `TM-C2`, & CI gates | **A:** Additive ladder rungs retaining frozen baselines intact; price $\Delta E_{\text{super}}$. **B:** In-place replacement. | Option A | **Option A (Approved)** |
| **R13** | Validation early-return bug, temp JSON, & virial ratio | **A:** Always validate `equivalent_to`; add `from_embedded_state_dict` (no temp JSON); add `full_cluster_virial_ratio`. **B:** Defer #2/#3. | Option A | **Option A (Approved)** |
