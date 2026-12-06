# Correlation-Remainder Stage 2 — Design Note (Block (b): Molecular Baselines & EO→AA Path)

**Status:** Stage 2 specification (written before any Stage 2 calculation run).
**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55 `5b605dc`; Stage 1 PR #56 `4a48dde`).
**Scope:** Block (b) dataset — ethylene oxide (`EO`) → acetaldehyde (`AA`) verified two-step isomerization pathway (`EO -> TS1 -> BIRAD -> TS2 -> AA`) in `DZ` and `DZP`, reusing the Stage 1 attribution machinery (`(A)` 2-RDM Nesbet $\varepsilon_{IJ}$, `(B)` `decompose_total_energy` 1-RDM cross-check, `(C)` largest-pair ablation) and staged convergence-recovery path.

---

## 1. Block (b) Entry List & Exclusion of N2 / CO / NO Re-Measurement

Block (b) comprises **10 entries** (5 verified stationary points × 2 STO-6G bases `DZ` and `DZP`):

| Path Point | System | Deck Path | Verified Record Source | Role |
| :--- | :--- | :--- | :--- | :--- |
| `EO` | `EO` | `examples/EO_localized_vb.yaml` | `data/eo_to_aa_localized_vb/summary.json::stationary_points.EO` | Closed-ring minimum (`0` imag) |
| `TS1` | `EO_to_AA` | `examples/EO_to_Biradical_TS1_localized_vb.yaml` | `data/eo_to_aa_localized_vb/summary.json::stationary_points.TS1` | Ring-opening TS1 (`-318.24 cm^-1`) |
| `BIRAD` | `EO_to_AA` | `examples/EO_Biradical_localized_vb.yaml` | `data/eo_to_aa_localized_vb/summary.json::stationary_points.BIRAD` | Singlet oxy-biradical intermediate (`0` imag) |
| `TS2` | `EO_to_AA` | `examples/EO_to_AA_TS_localized_vb.yaml` | `data/eo_to_aa_localized_vb/summary.json::stationary_points.TS` | 1,2-hydride-shift TS2 (`-2261.53 cm^-1`) |
| `AA` | `AA` | `examples/AA_localized_vb.yaml` | `data/eo_to_aa_localized_vb/summary.json::stationary_points.AA` | Acetaldehyde product minimum (`0` imag) |

**Why `N2`, `CO`, and `NO` are NOT re-measured:** Systems 1–3 of the baseline spec (`N2` at `2.0744 Bohr`, `CO` at `2.132 Bohr`, `NO` at `2.175 Bohr`) are already present in `data/diagnostics/correlation_remainder.json` as Block (a) equilibrium entries in both `DZ` and `DZP` with the identical PySCF `mcscf.CASSCF` oracle and attribution machinery. Re-measuring them in Block (b) would double-count them.

**TS2 geometry source:** The verified 1,2-hydride-shift transition state (`TS2`, `-2261.53 cm^-1`, `summary.json::stationary_points.TS`, `notebooks/04_EO_to_AA_isomerization.ipynb`) is already committed as `examples/EO_to_AA_TS_localized_vb.yaml` (title `"EO -> AA Hydride-Transfer TS (Localized VB CAS(4,4) SZ/STO-6G Saddle)"`), so no new deck file is created. The retired legacy file `examples/backup_yaml/EOtoAA.yaml` and the legacy model-potential file `data/validation_baselines/eo_to_aa.json` are not used.

---

## 2. Active Space and Domain Specification

All five stationary points (`EO`, `TS1`, `BIRAD`, `TS2`, `AA`) share the **exact same `CAS(4,4)` reactive active space** and the **exact same 14-orbital localized domain partition** (`vb_orbital_specs` carried identically in all five `examples/*_localized_vb.yaml` decks and in `data/eo_to_aa_localized_vb/summary.json`):

- **Inactive orbitals ($n_{\text{inact}} = 10$, 20 electrons):**
  - 3 one-center cores: `["C1"]`, `["C2"]`, `["O1"]`
  - 2 one-center oxygen lone pairs: `["O1"]`, `["O1"]`
  - 5 two-center spectator bonds: `["C1", "H1"]`, `["C1", "H2"]`, `["C2", "H4"]`, `["C1", "C2"]`, `["C2", "O1"]`
- **Active orbitals ($n_{\text{act}} = 4$, `nelec_act = (2, 2)`, 2 active pairs `["reactive_0", "reactive_1"]`):**
  - 4 reactive orbitals spanning `["C1", "C2", "O1", "H3"]` (the breaking `C1-O1` bond, migrating `H3`, and forming `C2=O1` $\pi$ / `C1-H3` bond).
- **Rationale for uniform `CAS(4,4)` across endpoints and path points:** Using the identical `CAS(4,4)` reactive active space and identical 14-orbital domain partition on `EO`, `TS1`, `BIRAD`, `TS2`, and `AA` guarantees that both the total energies and the correlation remainders $\Delta E_{\text{corr}} = E_{\text{CASSCF}} - E_{\text{VB}}$ are strictly comparable along the entire `EO -> TS1 -> BIRAD -> TS2 -> AA` reaction profile in both `DZ` (34 AOs) and `DZP` (61 AOs).
- **Same basis / same active space oracle:** For every entry, `MaskedVB` (`optimize_orbitals=True`) and the independent PySCF `mcscf.CASSCF(mf, 4, (2, 2))` oracle (seeded via `orthonormal_mo_guess`) run on the exact same all-electron STO-6G integral tensor (`n_prim=6`), asserting oracle parity $|E_{\text{deloc}} - E_{\text{CASSCF}}| \le 10^{-8}\text{ Ha}$.

---

## 3. Attribution Machinery & Convergence Policy

Block (b) reuses Stage 1's attribution machinery (`phatpsy/correlation_remainder.py`) unchanged in method:

- **Attribution (A):** Procrustes active-orbital alignment of CASSCF onto VB + exact active-space 2-RDM cumulant Nesbet $\varepsilon_{IJ}$ contraction across the 2 active pairs (`reactive_0-reactive_0`, `reactive_0-reactive_1`, `reactive_1-reactive_1`; `nonadd_ha == 0` identically for 2-pair systems).
- **Attribution (B):** `decompose_total_energy` on both VB and CASSCF total AO 1-RDMs (sum-rule residual $< 10^{-10}\text{ Ha}$), verifying $r_{\text{AB}} = |\Delta E_{\text{corr}} - (\Delta E_{\text{1-RDM}} + \sum_{I \le J}\Delta\varepsilon_{IJ} + \Delta E_{\text{nonadd}})| \ll 1\text{ mHa}$.
- **Attribution (C):** 2-RDM cumulant ablation and variational domain ablation on the largest pair (verifying agreement within the ruled `1 mHa` threshold).
- **Convergence:** Uses `_recover_vb_convergence` when initial `MaskedVB.optimize` does not converge. Any entry that still cannot reach `vb_grad_norm_proj <= 1e-6` is explicitly disclosed in §5 of this note as a conservative upper bound and excepted by name in `tests/test_correlation_remainder.py`.
- **Domain cost vs. remainder:** Both `delta_e_corr_*` ($\le 0$, reported as magnitude in mHa and eV) and `delta_e_domain_*` ($\ge 0$), along with `seed_casci_energy` and `orbital_relaxation_lowering_ha`, are recorded side by side per entry.

---

## 4. Dataset Schema Extension (`data/diagnostics/correlation_remainder.json`)

The Stage 2 runner appends Block (b) entries to the existing `data/diagnostics/correlation_remainder.json` without modifying any of the 56 Block (a) entries, updating:

- Top-level `blocks`: `["a", "b"]`
- Additional per-entry provenance fields on Block (b) entries:
  - `path_point`: `"EO" | "TS1" | "BIRAD" | "TS2" | "AA"`
  - `deck_path`: repo-relative path to the source YAML deck
  - `geometry_source`: verified record source (`data/eo_to_aa_localized_vb/summary.json::stationary_points.<KEY>`)
  - `r_bohr`: `null` (polyatomic stationary point, not a 1D bond scan)
  - `r_label`: same as `path_point`
