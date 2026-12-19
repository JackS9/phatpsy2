# Correlation-Remainder Measurement — Stage 3 Design Note (Block (c): Weak Pairs & Remainder vs R)

**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; Stage 1 PR #56, `4a48dde`; Stage 2 PR #57, `1d75774`).
**Stage:** Stage 3 — Block (c) dataset (weak pairs; remainder vs $R$, the dispersion tail).
**Status:** Written prior to any Stage 3 calculation run. No correction model is built or committed here.

---

## §1 Block (c) Entry List and $R$-Grids

Block (c) measures the 7 weak pairs from plan §1 in both `DZ` and `DZP` bases (`THREADS=1` pinned throughout), reusing the $R$-grids from the env plan's committed diagnostic records:

- **Atom pairs (`He2`, `Ne2`):** 11-point grid `[1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0]` Bohr, matching `data/diagnostics/env_terms_vs_exact.json` (`metadata.r_grid_bohr`).
- **Rare-gas–molecule pairs (`H2...He`, `H2...Ne`):** 9-point grid `[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0]` Bohr, matching `data/diagnostics/env_boundary_validation.json`.
- **Heavy rare-gas / H-bonded pairs (`Ar...HF`, `(H2O)2`, `(HF)2`):** 7-point grids matching `data/diagnostics/env_boundary_validation.json`:
  - `Ar...HF`: `[4.5, 5.0, 5.5, 6.0, 7.0, 8.5, 10.0]` Bohr
  - `(H2O)2`: `[4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]` Bohr
  - `(HF)2`: `[4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]` Bohr

| Pair | Env Record Source | $R$-grid (Bohr) | $N_R$ | Bases | Pair Entries |
| :--- | :--- | :--- | ---: | :--- | ---: |
| `He2` | `data/diagnostics/env_terms_vs_exact.json` | `[1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0]` | 11 | `DZ`, `DZP` | 22 |
| `Ne2` | `data/diagnostics/env_terms_vs_exact.json` | `[1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0]` | 11 | `DZ`, `DZP` | 22 |
| `H2...He` | `data/diagnostics/env_boundary_validation.json` | `[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0]` | 9 | `DZ`, `DZP` | 18 |
| `H2...Ne` | `data/diagnostics/env_boundary_validation.json` | `[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0]` | 9 | `DZ`, `DZP` | 18 |
| `Ar...HF` | `data/diagnostics/env_boundary_validation.json` | `[4.5, 5.0, 5.5, 6.0, 7.0, 8.5, 10.0]` | 7 | `DZ`, `DZP` | 14 |
| `(H2O)2` | `data/diagnostics/env_boundary_validation.json` | `[4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]` | 7 | `DZ`, `DZP` | 14 |
| `(HF)2` | `data/diagnostics/env_boundary_validation.json` | `[4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]` | 7 | `DZ`, `DZP` | 14 |
| **Fragment refs** (`He`, `Ne`, `Ar`, `H2`) | Isolated fragments (`entry_kind="fragment_reference"`) | `null` | — | `DZ`, `DZP` | 8 |
| **Total Block (c)** | | | | | **130** |

Together with Block (a) (56 entries) and Block (b) (10 entries), `data/diagnostics/correlation_remainder.json` holds **196 entries** (`blocks: ["a", "b", "c"]`). All 66 Block (a)+(b) entries remain unchanged.

---

## §2 Active Spaces and What the Oracle Captures

Every entry uses the identical all-electron STO-6G integral tensor, same basis (`DZ` or `DZP`), and same active space on both the localized-VB (`MaskedVB`, fragment-local `bond_local_lp` domains, `optimize_orbitals=True`) and `CASSCF` (PySCF oracle) sides.

Because closed-shell rare-gas atoms (`He`, `Ne`, `Ar`) have no valence-only virtual orbitals, a minimal active space with **one occupied + one virtual orbital (`(2e, 2o)`) per rare-gas atom** is used so that inter-fragment dispersion excitations (`occ_A -> virt_A` coupled with `occ_B -> virt_B`) are explicitly present in the active space on both sides, while molecular fragments retain their exact Block (a) bond-pair active spaces:

| System / Pair | Active Space | Inactive Orbitals (VB Domain) | Active Pairs (VB Domain) | AO Count (`DZ` / `DZP`) | Dispersion in CASSCF Active Space? |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `He` (ref) | `CAS(2,2)` | 0 | `["He"]` (`{He}`) | 2 / 5 | Isolated atom reference |
| `Ne` (ref) | `CAS(2,2)` | 4 (`1s, 2s, 2p_x, 2p_y` on `{Ne}`) | `["Ne"]` (`{Ne}`) | 10 / 15 | Isolated atom reference |
| `Ar` (ref) | `CAS(2,2)` | 8 (`1s..3s, 3p_x, 3p_y` on `{Ar}`) | `["Ar"]` (`{Ar}`) | 18 / 23 | Isolated atom reference |
| `He2` | `CAS(4,4)` | 0 | `["He1", "He2"]` (`{He1}`, `{He2}`) | 4 / 10 | **Yes** (`DZ`: Full CI; `DZP`: axial `1s -> 2p_z` dispersion + inter-atom orbital relaxation) |
| `Ne2` | `CAS(4,4)` | 8 (4 per Ne, 1c domains) | `["Ne1", "Ne2"]` (`{Ne1}`, `{Ne2}`) | 20 / 30 | **Yes (axial `2p_z -> v_z`)** + 8-orbital inter-atom spectator relaxation |
| `H2...He` | `CAS(4,4)` | 0 | `["H2", "He"]` (`{H1,H2}`, `{He}`) | 4 / 13 | **Yes** (`DZ`: Full CI; `DZP`: `H2` `σ -> σ*` × `He` `1s -> 2p_z` dispersion + orbital relaxation) |
| `H2...Ne` | `CAS(4,4)` | 4 (on `{Ne}`) | `["H2", "Ne"]` (`{H1,H2}`, `{Ne}`) | 12 / 23 | **Yes** (`H2` `σ -> σ*` × `Ne` `2p_z -> v_z` dispersion + spectator relaxation) |
| `Ar...HF` | `CAS(4,4)` | 12 (8 on `{Ar}`; 4 on `HF`: `F 1s` 1c + 3 LP on `{F,H}`) | `["HF", "Ar"]` (`{F,H}`, `{Ar}`) | 29 / 42 | **Yes** (`HF` `σ -> σ*` × `Ar` `3p_z -> v_z` dispersion + 12-orbital spectator relaxation) |
| `(H2O)2` | `CAS(8,8)` | 6 (3 per H2O: `O 1s` 1c + 2 LP on monomer) | `["O1-H1", "O1-H2", "O2-H3", "O2-H4"]` (2c bond domains) | 24 / 46 | **Yes** (inter-monomer O–H `σ -> σ*` bond-bond dispersion + H-bond charge-transfer & spectator relaxation; 4 pairs → tests non-additivity) |
| `(HF)2` | `CAS(4,4)` | 8 (4 per HF: `F 1s` 1c + 3 LP on monomer) | `["HF1", "HF2"]` (`{F1,H1}`, `{F2,H2}`) | 22 / 38 | **Yes** (inter-monomer H–F `σ -> σ*` dispersion + H-bond charge-transfer & spectator relaxation) |

**Scope note on dispersion vs orbital-domain relaxation:** Even where the active space admits dispersion excitations, `MaskedVB` and `CASSCF` share the exact same active-space FCI (`CAS(4,4)` or `CAS(8,8)`). Therefore $\Delta E_{\text{corr}}(R) = E_{\text{CASSCF}}(R) - E_{\text{VB}}(R)$ measures the combined effect of (1) inter-fragment orbital delocalization / charge-transfer relaxation forbidden by fragment-local VB domains (both active and inactive spectators), and (2) the resulting shift in active-space 2-RDM dispersion/correlation energy (`delta_eps_ij_ha`). Dynamic correlation outside the chosen active space (e.g. transverse `p_x/p_y` dispersion in `Ne2`, `H2...Ne`, `Ar...HF`) is outside both the VB and CASSCF active spaces and is not part of this same-active-space remainder.

In `He2 DZ` (4 AOs, `CAS(4,4)`) and `H2...He DZ` (4 AOs, `CAS(4,4)`), the 4 active orbitals span the entire AO space on both sides, so `E_VB == E_CASSCF` identically (`Delta E_corr == 0.0`) — this serves as an exact zero-remainder Full-CI sanity check in `DZ`, while `DZP` (10 and 13 AOs) opens the polarization/delocalization channel.

---

## §3 Pair Geometry Conventions and Provenance

Internal fragment geometries use the ruled `BLOCK_A_SPECS` bond lengths from `phatpsy/correlation_remainder.py` (`H2`: `1.401` Bohr; `HF`: `1.7328` Bohr; `H2O`: `r_OH = 1.8088` Bohr, `angle(H-O-H) = 104.52°` per `phatpsy/correlation_remainder.py:114`). Relative orientations and definitions of $R$ follow `tools/validate_env_boundary_curves.py` verbatim (note: `validate_env_boundary_curves.py` rounded `r_HH = 1.40`, `r_HF = 1.733`, and `H2O` coordinates to 2 decimals; Block (c) uses the exact ruled `BLOCK_A_SPECS` internal geometries so that monomer energies match Block (a) identically):

1. **`He2`** (`collinear_z`, `data/diagnostics/env_terms_vs_exact.json`): `He1=(0, 0, 0)`, `He2=(0, 0, R)`; $R = R(\text{He}_1\text{---He}_2)$.
2. **`Ne2`** (`collinear_z`, `data/diagnostics/env_terms_vs_exact.json`): `Ne1=(0, 0, 0)`, `Ne2=(0, 0, R)`; $R = R(\text{Ne}_1\text{---Ne}_2)$.
3. **`H2...He`** (`T_shaped_3D`, `tools/validate_env_boundary_curves.py:181-190`): `H1=(-0.7005, 0, 0)`, `H2=(+0.7005, 0, 0)`, `He=(0, 0, R)`; $R = R(\text{H}_2\text{ midpoint---He})$.
4. **`H2...Ne`** (`T_shaped_3D`, `tools/validate_env_boundary_curves.py:181-190`): `H1=(-0.7005, 0, 0)`, `H2=(+0.7005, 0, 0)`, `Ne=(0, 0, R)`; $R = R(\text{H}_2\text{ midpoint---Ne})$.
5. **`Ar...HF`** (`linear_F-H...Ar`, `tools/validate_env_boundary_curves.py:221-228`): `F=(0, 0, 0)`, `H=(0, 0, 1.7328)`, `Ar=(0, 0, R)`; $R = R(\text{F---Ar})$.
6. **`(H2O)2`** (`linear_Hbond_O1-H1...O2`, `tools/validate_env_boundary_curves.py:265-276`):
   - Donor `H2O_1`: `O1=(0, 0, 0)`, `H1=(0, 0, 1.8088)`, `H2=(1.8088 * sin(104.52°), 0, 1.8088 * cos(104.52°))`.
   - Acceptor `H2O_2`: `O2=(0, 0, R)`, `H3=(+1.8088 * sin(52.26°), 0, R + 1.8088 * cos(52.26°))`, `H4=(-1.8088 * sin(52.26°), 0, R + 1.8088 * cos(52.26°))`.
   - $R = R(\text{O}_1\text{---O}_2)$.
7. **`(HF)2`** (`linear_F1-H1...F2-H2`, `tools/validate_env_boundary_curves.py:337-344`): `F1=(0, 0, 0)`, `H1=(0, 0, 1.7328)`, `F2=(0, 0, R)`, `H2=(0, 0, R + 1.7328)`; $R = R(\text{F}_1\text{---F}_2)$.

---

## §4 Interaction-Energy Treatment and Dataset Schema Extension

Because the dispersion tail is an **interaction-energy** property, every Block (c) pair entry records both the total remainder $\Delta E_{\text{corr}}(R) = E_{\text{CASSCF}}(R) - E_{\text{VB}}(R)$ and the interaction-energy remainder:

$$\Delta E_{\text{int,VB}}(R) = E_{\text{VB}}(R) - E_{\text{VB}}(A) - E_{\text{VB}}(B)$$

$$\Delta E_{\text{int,CASSCF}}(R) = E_{\text{CASSCF}}(R) - E_{\text{CASSCF}}(A) - E_{\text{CASSCF}}(B)$$

$$\Delta E_{\text{corr,int}}(R) = \Delta E_{\text{int,CASSCF}}(R) - \Delta E_{\text{int,VB}}(R) = \Delta E_{\text{corr}}(R) - \Delta E_{\text{corr}}(A) - \Delta E_{\text{corr}}(B)$$

Fragment reference sources:
- `HF`, `H2O`: read directly from the committed Block (a) equilibrium entries (`block="a"`, `r_label="eq"`, same basis; verified exact geometries `r_HF = 1.7328` Bohr and `r_OH = 1.8088` Bohr, `104.52°`).
- `He`, `Ne`, `Ar`, `H2`: measured in Stage 3 with the exact same `CAS(2,2)` oracle and stored in `data/diagnostics/correlation_remainder.json` as Block (c) entries with `entry_kind: "fragment_reference"`. (Disclosure: during Stage 3 asymptotic verification of `H2...He` and `H2...Ne`, we discovered that the committed Block (a) `H2` equilibrium entry generated via `build_diatomic("H", "H", 1.401)` placed the two H atoms at `z = 0.0` and `z = 0.7005` Bohr (`r_HH = 0.7005` Bohr, `E_DZ = -0.711715 Ha`) rather than `r_HH = 1.401` Bohr (`E_DZ = -1.106357 Ha`). Per Stage 3 hard limits, Block (a) and `phatpsy/builder.py` are left untouched; Block (c) measures its own isolated `H2` reference at true `r_HH = 1.401` Bohr so that `ΔE_int(R -> inf) -> 0`.)

Schema extensions for Block (c) entries (preserving `schema_version: "1.0"`, updating `blocks: ["a", "b", "c"]`):
- `entry_kind`: `"pair"` or `"fragment_reference"`
- `pair`: pair label (e.g. `"He2"`, `"H2...He"`, `"(H2O)2"`) or atom symbol for fragment references
- `r_definition`: string describing what `r_bohr` measures (`null` for fragment references)
- `orientation`: geometry orientation tag (`"isolated_atom"` for fragment references)
- `geometry_source`: repo file and function/spec provenance
- `env_reference_source`: committed env-plan JSON path (`null` for fragment references)
- `fragment_references`: `{frag_a: {...}, frag_b: {...}}` (`null` for fragment references)
- `interaction_energy`: `{delta_e_int_vb_ha, delta_e_int_vb_mha, delta_e_int_casscf_ha, delta_e_int_casscf_mha, delta_e_corr_int_ha, delta_e_corr_int_mha, delta_e_corr_int_ev}` (`null` for fragment references)

---

## §5 Gate Checklist and Convergence Disclosures

Gates enforced on every Block (c) entry (plan §3):
1. `vb_converged is True` and `vb_grad_norm_proj <= 1e-6` (using Stage 1's `_recover_vb_convergence` with R-curve continuation `prev_vb_orbs` where needed; any entry that cannot converge after recovery will be disclosed here as an upper bound and explicitly named in `tests/test_correlation_remainder.py`, never silently relaxed).
2. `reference.oracle_parity_ha <= 1e-8` Ha.
3. `decomposition.{vb,casscf}.sum_rule_residual_ha < 1e-10` Ha.
4. `(A)+(B)` cross-check residual and `(C)` ablation agreement `<= 1.0` mHa.
5. `seed_casci_energy`, `orbital_relaxation_lowering_ha`, and `delta_e_domain_ha` recorded alongside `delta_e_corr_ha`.
6. All 56 Block (a) and 10 Block (b) entries preserved unchanged.

*(Any convergence upper-bound disclosures from the run will be recorded below before PR submission.)*
