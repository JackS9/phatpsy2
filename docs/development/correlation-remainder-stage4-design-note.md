# Correlation-Remainder Measurement — Stage 4 Design Note (Block (d): Slab & Engine-CASSCF Reference)

**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; Stage 1 PR #56, `4a48dde`; Stage 2 PR #57, `1d75774`; Stage 3 PR #58, `661b076`; Block (a) erratum PR #59, `b9e2c60`).
**Stage:** Stage 4 — Block (d) dataset (Part 1: engine-vs-oracle cross-check on `N2` and `NO`; Part 2: Ni bulk, Ni slab, and the five `NO/Ni4/Ni9(100)` stationary points).
**Status:** Written prior to any Stage 4 calculation run. No correction model is built or committed here.

---

## §1 Part 1 — Engine CASSCF vs PySCF CASSCF Cross-Check (Gating Prerequisite)

In PHATPSY 2.0, the engine's own CASSCF is `MaskedVB` with `domain_mode="delocalized"` (all orbital domain masks expanded to `all_ao`, optimized with PHATPSY's Riemannian L-BFGS orbital optimizer coupled to the active-space FCI solver on the identical integral tensor). This is invoked directly through the existing `MaskedVB` / `LocalizedVBDriver` API (`phatpsy/localized_vb.py`, `phatpsy/vb_driver.py`) with no solver modifications.

Before any slab entry is measured, Part 1 cross-checks `E_engine_CASSCF` against PySCF `mcscf.CASSCF` (`conv_tol=1e-10`, `conv_tol_grad=1e-7`) on `N2` and `NO` using the exact Block (a) equilibrium geometries and active spaces:

- **`N2`** (`R = 2.0744` Bohr, `net_spin = 0`, `CAS(6,6)`: 4 inactive + 6 active, `nelec_act = [3, 3]`) in `SZ`, `DZ`, and `DZP`.
- **`NO`** (`R = 2.1750` Bohr, `net_spin = 1`, `CAS(7,6)`: 4 inactive + 6 active, `nelec_act = [4, 3]`) in `SZ`, `DZ`, and `DZP`.

**Cross-check bound definition:**

$$\varepsilon_{\text{ref}} = \max_{s \in \{\text{N}_2, \text{NO}\},\, b \in \{\text{SZ}, \text{DZ}, \text{DZP}\}} \left| E_{\text{engine CASSCF}}(s, b) - E_{\text{PySCF CASSCF}}(s, b) \right|$$

**Stop condition (plan §2):** If $\varepsilon_{\text{ref}} > 1.0\text{ mHa}$ (`1.0e-3 Ha`), execution **stops immediately** and reports the bound without measuring any slab entry. Only if $\varepsilon_{\text{ref}} \le 1.0\text{ mHa}$ does Part 2 proceed.

---

## §2 Part 2 — Block (d) Entry List (7 Slab Entries)

Block (d) measures 7 entries in `SZ` basis (STO-6G, `core_embedding="exact_backprojected"`, `environment_embedding="exact_backprojected"`, `THREADS=1` pinned):

| Entry (`slab_system`) | Geometry Source | Active / Spectator Atoms | Status | Active Space | Active Groups (`pair_labels`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Ni_bulk` | `examples/ni13.yaml` (`Ni1`, `Ni2` active; `Ni3..Ni13` spectators) | 2 active Ni + 11 spectator Ni | `cluster_model` | `CAS(8,6)` (`6α, 2β`, `net_spin=4`) | `["Ni1", "Ni2"]` (2 groups: 2 intra + 1 Ni–Ni pair) |
| `Ni_slab` | `examples/ni16_100.yaml` (`Ni_surf_1`, `Ni_sub_1` active; 14 virtual spectators) | 2 active Ni + 14 spectator Ni | `cluster_model` | `CAS(8,6)` (`6α, 2β`, `net_spin=4`) | `["Ni_surf_1", "Ni_sub_1"]` (2 groups: 2 intra + 1 Ni–Ni pair) |
| `NO_mol_tilted_S3` | `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_mol_tilted_S3` | 4 active Ni + N + O + 9 spectator Ni | `relaxed_minimum` | `CAS(11,11)` (`7α, 4β`, `net_spin=3`) | `["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]` (5 groups: 5 intra + 6 Ni–Ni + 4 Ni–NO pairs) |
| `NO_eta2_precursor` | `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_eta2_precursor` | 4 active Ni + N + O + 9 spectator Ni | `relaxed_minimum` | `CAS(11,11)` (`7α, 4β`, `net_spin=3`) | `["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]` (5 groups) |
| `N_hollow_O_bridge` | `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.N_hollow_O_bridge` | 4 active Ni + N + O + 9 spectator Ni | `relaxed_minimum` | `CAS(11,11)` (`7α, 4β`, `net_spin=3`) | `["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]` (5 groups) |
| `N_bridge_O_hollow` | `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.N_bridge_O_hollow` | 4 active Ni + N + O + 9 spectator Ni | `relaxed_minimum` | `CAS(11,11)` (`7α, 4β`, `net_spin=3`) | `["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]` (5 groups) |
| `NO_mol_C4v_S3` | `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_mol_C4v_S3` | 4 active Ni + N + O + 9 spectator Ni | `unrelaxed` | `CAS(11,11)` (`7α, 4β`, `net_spin=3`) | `["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]` (5 groups) |

**Resolution of the plan's "five verified minima + $\eta^2$ precursor" wording:** `data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json` contains exactly **five** stationary points (`NO_mol_tilted_S3`, `NO_eta2_precursor`, `N_hollow_O_bridge`, `N_bridge_O_hollow`, and `NO_mol_C4v_S3`); `NO_eta2_precursor` IS the $\eta^2$ precursor (one of the five, not a sixth entry), and `NO_mol_C4v_S3` is an unrelaxed stationary-point record carried explicitly with `stationary_point_status="unrelaxed"`. No TS, NEB, or MECP geometries are included.

Together with Block (a) (56 entries), Block (b) (10 entries), and Block (c) (130 entries), `data/diagnostics/correlation_remainder.json` holds **203 entries** (`blocks: ["a", "b", "c", "d"]`). All 196 Block (a)+(b)+(c) entries remain unchanged.

---

## §3 Basis Choice Justification (`SZ`, Why `DZ`/`DZP` Are Out of Reach)

All 7 Block (d) entries are measured in **`SZ`** (STO-6G):
- The verified Phase 18 `NO/Ni4/Ni9(100)` record (`data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json`) is in `SZ`: `Ni` has 15 STOs (`1s..4s`), `N` has 5 STOs, `O` has 5 STOs → `4*15 + 5 + 5 = 70` active AOs (`38 core + 20 inactive + 11 active + 1 virtual`) + `9*15 = 135` spectator AOs = `205` total AOs.
- In `DZ`, `Ni` has 30 STOs (`N`: 10, `O`: 10) → `140` active AOs + `270` spectator AOs = `410` total AOs (`410^4` ERI tensor = `226 GB` RAM for `exact_backprojected`), and `DZP` (`Ni`: 33 STOs → `452` total AOs) is larger still. Both `DZ` and `DZP` are infeasible in memory and runtime on the 13-to-16-atom embedded Ni clusters.
- Measuring `Ni_bulk`, `Ni_slab`, and all five `NO/Ni4/Ni9(100)` stationary points in `SZ` puts all 7 Block (d) entries on the identical `SZ`/STO-6G `exact_backprojected` footing as Phase 18.

---

## §4 Active Spaces, Pair Enumeration, and Geometry Verification

1. **Ni bulk (`Ni_bulk`, `examples/ni13.yaml`) and Ni slab (`Ni_slab`, `examples/ni16_100.yaml`):**
   - `examples/ni16_100.yaml` defines 2 active ferromagnetic Ni atoms (`Ni_surf_1=(0,0,0)` and `Ni_sub_1=(-2.355,-2.355,-3.33)`, nearest-neighbor distance `4.7097` Bohr) plus 14 virtual spectator Ni atoms (16 Ni total).
   - `examples/ni13.yaml` defines 13 cuboctahedral Ni atoms (`Ni1=(0,0,0)` + 12 nearest neighbors at `4.71` Bohr). Because a single active atom has trivial `m_vb == m_deloc`, Block (d) activates the nearest-neighbor bulk pair `Ni1=(0,0,0)` + `Ni2=(4.71,0,0)` (`R = 4.7100` Bohr) embedded in the remaining 11 bulk spectators, matching the 2-active-Ni structure of `examples/ni16_100.yaml`.
   - Active space: ferromagnetic `net_spin = 4` (2 unpaired α spins per Ni), `CAS(8,6)` (`nelec_act = [6, 2]`, 6 inactive 1c `3d` lone pairs + 6 active valence orbitals = 3 inactive + 3 active per Ni). On the VB side, all orbitals of `Ni_a` are confined to `[Ni_a]` and all orbitals of `Ni_b` to `[Ni_b]`; on the engine-CASSCF side, all 12 valence orbitals delocalize across `{Ni_a, Ni_b}`. The 2 active groups yield 2 intra-Ni terms + 1 inter-Ni (`Ni1-Ni2` / `Ni_surf_1-Ni_sub_1`) coupling pair.
2. **`NO/Ni4/Ni9(100)` (five stationary points):**
   - Uses `build_surface_reaction_vb_specs(deck, "no_dissociation_cas11_11")` verbatim: 20 inactive orbitals (`16` 1c Ni `3d` + `1` 1c N + `1` 1c O + `2` `dom_rxn`) + 11 active orbitals (`nelec_act = [7, 4]`, `net_spin = 3`): 4 Ni–NO active pairs (`Ni1_NO..Ni4_NO`, each 2 orbitals on `[Ni_k, N1, O1]`) + 1 reactive `NO_rxn` group (3 orbitals on `[N1, O1, Ni1..Ni4]`).
   - Enumerates all 15 pair terms: 5 intra-group, **6 Ni–Ni inter-group pairs** (`Ni1_NO-Ni2_NO`, ..., `Ni3_NO-Ni4_NO`), and **4 Ni–NO pairs** (`Ni_k_NO-NO_rxn`), plus 3-/4-/5-group non-additivity (`nonadd_ha`).
3. **Geometry verification (Lesson §8):**
   - `Ni_bulk`: `dist(Ni1, Ni2) == 4.71` Bohr (`<= 1e-6`), all 12 neighbors within `1e-3` Bohr of `4.71` Bohr matching `examples/ni13.yaml`.
   - `Ni_slab`: `dist(Ni_surf_1, Ni_sub_1) == 4.709665` Bohr (`|d - 4.71| < 1e-3`), exact coordinates from `examples/ni16_100.yaml`.
   - `NO/Ni4/Ni9(100)`: active `Ni1..Ni4` nearest-neighbor square side `== 4.710000` Bohr (`<= 1e-6`), `N1`/`O1` coordinates match `stage3_no_dissociation_cas11_11.json::stationary_points.<name>.adsorbate_xyz_bohr` to `<= 1e-6` Bohr, and `R(N1-O1)` matches `inter_adsorbate_distances_bohr.N1-O1` to `<= 1e-4` Bohr.

---

## §5 Reference Uncertainty, Per-Pair Bar, Schema Extension, and Gate Checklist

- **Sign convention:** Preserves the existing `delta_e_corr_ha <= 0.0` / `delta_e_corr_mha >= 0.0` / `delta_e_corr_ev >= 0.0` convention of Blocks (a)–(c).
- **Per-pair bar (plan §4):** Every Block (d) entry records `delta_e_corr_per_pair_mha = delta_e_corr_mha / n_pairs`, `delta_e_corr_per_pair_kcal_mol`, and `per_pair_below_1kcal` against `1.0 kcal/mol = 1.593601 mHa`.
- **Reference uncertainty:** Top-level `block_d_cross_check` stores the 6 Part 1 (`N2`, `NO` × `SZ`, `DZ`, `DZP`) records and `bound_ha` (`<= 1.0e-3 Ha`); every Block (d) entry carries `reference: {"kind": "engine_casscf_delocalized_masked_vb", "cross_check_bound_ha": bound_ha, "uncertainty_bound_ha": bound_ha, ...}`.
- **Schema extensions:** `slab_system`, `stationary_point_status`, `geometry_source`, `n_active_atoms`, `n_spectator_atoms`, `delta_e_corr_per_pair_mha`, `delta_e_corr_per_pair_kcal_mol`, `per_pair_below_1kcal`; `blocks: ["a", "b", "c", "d"]`.
- **Gates:** `vb_converged=True` and `|g_proj| <= 1e-6` (using `_recover_vb_convergence`; any non-converging entry disclosed below as an upper bound and explicitly named in `tests/test_correlation_remainder.py`); sum-rule `< 1e-10 Ha`; `(A)+(B)` and `(C)` attribution agreement `<= 1.0 mHa`; cross-check bound `<= 1.0 mHa`; Blocks (a)+(b)+(c) 196 entries unchanged.

*(Any convergence upper-bound disclosures from the Stage 4 run will be recorded below before PR submission.)*
