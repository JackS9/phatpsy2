# Correlation-Remainder Measurement — Block (a) Erratum Design Note (H2/N2 Half-R Geometry Correction)

**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; Stage 1 PR #56, `4a48dde`; Stage 2 PR #57, `1d75774`; Stage 3 PR #58, `661b076`).
**Scope:** Block (a) erratum — correct the 16 homonuclear diatomic entries (`H2` and `N2` × `DZ`/`DZP` × 4 $R$-points) in `data/diagnostics/correlation_remainder.json` and fix the Python measurement/integral symmetry-expansion gap that caused them.
**Status:** Written prior to any erratum re-measurement run. No correction model is built or committed here.

---

## §1 Verified Diagnosis

1. **Deck builder contract (`phatpsy/builder.py:823-840`):**
   In `build_diatomic(...)`, when `is_homo and use_symmetry and hybridization is None`, atom 1 is placed at `[0.0, 0.0, r_bohr / 2.0]` and atom 2 is emitted as a symmetry-equivalent placeholder at `[0.0, 0.0, 0.0]` with `equivalent_to=f"{sym1}1"`, `symmetry_op=-1`, `symmetry_axis=1`, `symmetry=SymmetrySpec(ixyz=1, isym=-1, qflip=do_flip)`. This is the Fortran engine's symmetry contract; the Fortran engine (and `phatpsy.schema.resolve_atom_coordinates`) expands atom 2 to `[0.0, 0.0, -r_bohr / 2.0]`. **`build_diatomic`'s deck emission is NOT modified.**
2. **Python integral/measurement gap (`phatpsy/correlation_remainder.py:155-165`, `770-785`):**
   `measure_entry` passed raw `list(deck.geometry)` directly to `build_sto6g_integrals(active_atoms, basis)` and recorded raw `a.xyz` into `geometry_bohr` without calling `phatpsy.schema.resolve_atom_coordinates(...)`. Consequently, for homonuclear diatomics (`H2` and `N2`), atom 2 remained at `[0.0, 0.0, 0.0]` and both the MaskedVB and PySCF CASSCF energies were computed at separation **$R/2$** instead of **$R$**.
3. **Dataset bytes at master `661b076` (`data/diagnostics/correlation_remainder.json`):**
   - `H2 DZ eq`: labeled `r_bohr = 1.4010`, recorded `geometry_bohr` separation `0.7005` Bohr, `e_vb_ha = -0.711715` (vs Stage 3 isolated `H2` fragment reference at true `r_HH = 1.4010` Bohr: `e_vb_ha = -1.106358` DZ, `-1.116003` DZP).
   - `N2 DZ eq`: labeled `r_bohr = 2.0744`, recorded `geometry_bohr` separation `1.0372` Bohr, `e_vb_ha = -104.947199`, `delta_e_corr_mha = 0.7846`.
   - `N2 DZP eq`: labeled `r_bohr = 2.0744`, recorded `geometry_bohr` separation `1.0372` Bohr, `e_vb_ha = -105.073898`, `delta_e_corr_mha = 0.9591`.
   - All 40 other Block (a) entries (`LiH`, `HF`, `H2O`, `CO`, `NO`) were verified to have `dist(atom0, atom1) == r_bohr` (exact to `< 1e-6` Bohr) and are unaffected.

---

## §2 Affected Entry List (16 Entries)

Only the 16 homonuclear Block (a) entries (`H2` and `N2` × `DZ`/`DZP` × `eq`, `stretch_1`, `stretch_2`, `stretch_3`) are replaced. The remaining **180 entries** (40 unaffected Block (a) + 10 Block (b) + 130 Block (c)) must remain **byte-identical** to master `661b076`.

| System | Basis | `r_label` | Labeled `r_bohr` | Prior actual separation (Bohr) | Prior `e_vb_ha` | Prior `delta_e_corr_mha` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `H2` | `DZ` | `eq` | `1.4010` | `0.7005` | `-0.711715` | `0.0000` |
| `H2` | `DZ` | `stretch_1` | `2.0000` | `1.0000` | `-0.996101` | `0.0000` |
| `H2` | `DZ` | `stretch_2` | `3.0000` | `1.5000` | `-1.114079` | `0.0000` |
| `H2` | `DZ` | `stretch_3` | `5.0000` | `2.5000` | `-1.076487` | `0.0000` |
| `N2` | `DZ` | `eq` | `2.0744` | `1.0372` | `-104.947199` | `0.7846` |
| `N2` | `DZ` | `stretch_1` | `2.6000` | `1.3000` | `-107.497893` | `0.3660` |
| `N2` | `DZ` | `stretch_2` | `3.4000` | `1.7000` | `-108.753790` | `0.1514` |
| `N2` | `DZ` | `stretch_3` | `5.0000` | `2.5000` | `-108.949459` | `0.0131` |
| `H2` | `DZP` | `eq` | `1.4010` | `0.7005` | `-0.750103` | `0.0000` |
| `H2` | `DZP` | `stretch_1` | `2.0000` | `1.0000` | `-1.017194` | `0.0000` |
| `H2` | `DZP` | `stretch_2` | `3.0000` | `1.5000` | `-1.122129` | `0.0000` |
| `H2` | `DZP` | `stretch_3` | `5.0000` | `2.5000` | `-1.078319` | `0.0000` |
| `N2` | `DZP` | `eq` | `2.0744` | `1.0372` | `-105.073898` | `0.9591` |
| `N2` | `DZP` | `stretch_1` | `2.6000` | `1.3000` | `-107.636942` | `0.2859` |
| `N2` | `DZP` | `stretch_2` | `3.4000` | `1.7000` | `-108.879305` | `0.0763` |
| `N2` | `DZP` | `stretch_3` | `5.0000` | `2.5000` | `-109.006255` | `0.0161` |

---

## §3 Fix Design

- **Placement:** Confined strictly to `phatpsy/correlation_remainder.py` (the Python measurement/integral helper):
  1. Add a helper `_resolve_active_atoms(atoms)` that calls `phatpsy.schema.resolve_atom_coordinates(copy.deepcopy(list(atoms)))`, expanding symmetry-equivalent atoms without mutating the caller's `CalculationDeck`.
  2. Invoke `_resolve_active_atoms` inside `build_sto6g_integrals(active_atoms, basis)` so any deck with symmetry partners yields full-$R$ STO-6G integrals automatically.
  3. Invoke `_resolve_active_atoms` inside `measure_entry` (for both `deck` and `eq_deck`) so `act_xyz` and `geometry_bohr` record the resolved full-$R$ coordinates (`[0, 0, +R/2]` and `[0, 0, -R/2]`).
- **Why engine behavior cannot change:** `phatpsy/builder.py`, the Fortran engine, and all SCF/VB solver modules are untouched. `resolve_atom_coordinates` is already the standard coordinate-resolution function in `phatpsy/schema.py:1388` matching Fortran `SYMXYZ`.
- **Sign convention unchanged:** The existing `delta_e_corr_ha <= 0.0` vs `delta_e_corr_mha >= 0.0` / `delta_e_corr_ev >= 0.0` convention is NOT altered so the 180 unaffected entries remain byte-identical.

---

## §4 Regression Test Design (`tests/test_correlation_remainder.py`)

1. **`test_homonuclear_symmetry_expansion_regression`:** Builds `H2` (`r_bohr=1.401`) and `N2` (`r_bohr=2.0744`) via `build_diatomic` (`use_symmetry=True`, the default), verifies `build_sto6g_integrals` resolves full-$R$ coordinates (`dist == r_bohr`), and verifies `measure_entry("H2", "DZ", 1.401)` matches the Stage 3 isolated `H2` fragment reference (`e_vb_ha == -1.106358` Ha) within `ORACLE_TOL_HA` (`1e-8` Ha).
2. **Dataset validation extensions in `test_block_a_dataset_schema_and_gates`:**
   - Assert for every Block (a) diatomic entry (`H2`, `LiH`, `HF`, `N2`, `CO`, `NO`) that the Euclidean separation of the two atoms in `geometry_bohr` equals `r_bohr` to `<= 1e-6` Bohr (and for `H2O` that both O–H distances equal `r_bohr`).
   - Cross-check that Block (a) `H2 eq` (`DZ` and `DZP`) matches the Block (c) isolated `H2` fragment reference (`e_vb_ha` and `e_casscf_ha`) to `<= ORACLE_TOL_HA`.
   - Retain the `("H2O", "DZP", 3.2)` upper-bound exception unchanged.

---

## §5 Re-Measurement Plan and Cross-Checks

Extend `tools/measure_correlation_remainder.py` with `--block a-erratum` (re-measuring only Block (a) `H2` and `N2` in `DZ` and `DZP`, preserving the other 180 entries in place and keeping `blocks: ["a", "b", "c"]` and `schema_version: "1.0"`).

Cross-checks enforced after the run:
1. All 180 unaffected entries are **exact-equal** to `git show 661b076:data/diagnostics/correlation_remainder.json`.
2. Corrected Block (a) `H2 eq` equals Block (c) isolated `H2` fragment reference to `<= 1e-8` Ha (`DZ`: `-1.106358` Ha; `DZP`: `-1.116003` Ha).
3. Corrected Block (a) `N2 eq` energies are strictly lower (more negative) than the prior compressed-geometry values (`-104.947199` DZ, `-105.073898` DZP).
4. All 16 re-measured entries pass `vb_converged is True` (`|g_proj| <= 1e-6`), oracle parity `<= 1e-8` Ha, sum-rule `< 1e-10` Ha, and `(A)+(B)/(C)` attribution agreement `<= 1.0` mHa.

*(Any convergence upper-bound disclosures from the re-measurement run will be recorded below before PR submission.)*
