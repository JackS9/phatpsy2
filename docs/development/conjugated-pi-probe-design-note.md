# Correlation-Remainder Measurement — Conjugated-$\pi$ Probe Design Note (Test 5, Block (e))

**Plan of record:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`; Stage 1 PR #56 `4a48dde`; Stage 2 PR #57 `1d75774`; Stage 3 PR #58 `661b076`; Block (a) erratum PR #59 `b9e2c60`; Stage 4 PR #60 `07deacc`; Stage 5 PR #61 `f4e80bc`).
**Scope:** Follow-on Test 5 measurement (Block (e)) — equilibrium **trans-1,3-butadiene** (`C4H6`) and **benzene** (`C6H6`) in `DZ` and `DZP` against the PySCF CASSCF oracle.
**Status:** Written prior to any Block (e) calculation run. No correction model is built or committed here; `ROADMAP:243` remains unscoped until Jack rules from the probe result.

---

## §1 Entry List (4 Entries, Block (e))

Equilibrium geometries only (no bond-length-alternation scan, no s-cis butadiene, no larger polyenes), `THREADS=1` pinned throughout:

| Entry (`system`) | Formula | Point Group | Basis | Active Space | AO Count | Reference |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `butadiene` | `C4H6` (s-trans) | $C_{2h}$ (planar, $z=0$) | `DZ` | `CAS(4,4)` $\pi$ | 46 | PySCF `mcscf.CASSCF` |
| `butadiene` | `C4H6` (s-trans) | $C_{2h}$ (planar, $z=0$) | `DZP` | `CAS(4,4)` $\pi$ | 84 | PySCF `mcscf.CASSCF` |
| `benzene` | `C6H6` | $D_{6h}$ (planar, $z=0$) | `DZ` | `CAS(6,6)` $\pi$ | 66 | PySCF `mcscf.CASSCF` |
| `benzene` | `C6H6` | $D_{6h}$ (planar, $z=0$) | `DZP` | `CAS(6,6)` $\pi$ | 114 | PySCF `mcscf.CASSCF` |

Together with Blocks (a)–(d) (203 entries, preserved exact-equal), `data/diagnostics/correlation_remainder.json` holds **207 entries** (`blocks: ["a", "b", "c", "d", "e"]`).

---

## §2 Equilibrium Geometries and Provenance

Both molecules lie strictly in the $z = 0$ plane so $\sigma$ (even under $\sigma_h: z \to -z$) and $\pi$ (odd under $\sigma_h$) subspaces separate exactly. Conversion factor: `1 Å = 1.8897261246257702 Bohr`.

1. **s-trans-1,3-Butadiene (`C4H6`, $C_{2h}$):**
   - **Source:** NIST CCCBDB experimental geometry (Herzberg 1966):
     - $r(\text{C}_1=\text{C}_2) = r(\text{C}_3=\text{C}_4) = 1.337\text{ \AA} = 2.526564\text{ Bohr}$
     - $r(\text{C}_2-\text{C}_3) = 1.476\text{ \AA} = 2.789236\text{ Bohr}$
     - $\angle(\text{C}_1\text{C}_2\text{C}_3) = \angle(\text{C}_2\text{C}_3\text{C}_4) = 122.9^\circ$
     - $r(\text{C}-\text{H}) = 1.090\text{ \AA} = 2.059801\text{ Bohr}$ ($\angle(\text{C}=\text{C}-\text{H}) = 120.0^\circ$ on terminal `C1`/`C4`; interior `H` on `C2`/`C3` bisecting the exterior angle $118.55^\circ$ from both C–C bonds).
   - **Placement ($z = 0$, inversion center at origin):**
     - `C2` at `(-r_CC/2, 0, 0) = (-1.394618, 0.0, 0.0)`, `C3` at `(+1.394618, 0.0, 0.0)`.
     - `C1` at `C2 + r_C=C * (cos(122.9°), sin(122.9°), 0)` = `(-2.766957, +2.121417, 0.0)`, `C4 = -C1` = `(+2.766957, -2.121417, 0.0)`.
     - `H1`, `H2` bonded to `C1` at $\pm 120^\circ$ from the `C1->C2` vector; `H3` bonded to `C2` bisecting the exterior angle; `H4 = -H3`, `H5 = -H1`, `H6 = -H2`.
   - **Geometry check (Lesson §8):** Test asserts $z = 0$ planarity (`|z| < 1e-12`), `dist(C1, C2) == dist(C3, C4) == 2.526564` Bohr (`<= 1e-5`), `dist(C2, C3) == 2.789236` Bohr (`<= 1e-5`), and all 6 `C–H` distances `== 2.059801` Bohr (`<= 1e-5`).

2. **Benzene (`C6H6`, $D_{6h}$):**
   - **Source:** NIST CCCBDB experimental equilibrium geometry ($D_{6h}$, planar):
     - $r(\text{C}-\text{C}) = 1.397\text{ \AA} = 2.639947\text{ Bohr}$
     - $r(\text{C}-\text{H}) = 1.084\text{ \AA} = 2.048463\text{ Bohr}$
   - **Placement ($z = 0$, $D_{6h}$ center at origin):**
     - `C_k` ($k = 1\dots 6$) at `(R_C * cos((k-1)*60°), R_C * sin((k-1)*60°), 0.0)` with `R_C = 2.639947` Bohr.
     - `H_k` ($k = 1\dots 6$) at `((R_C + R_H) * cos((k-1)*60°), (R_C + R_H) * sin((k-1)*60°), 0.0)` with `R_H = 2.048463` Bohr.
   - **Geometry check (Lesson §8):** Test asserts $z = 0$ planarity (`|z| < 1e-12`), all 6 ring `C–C` distances `== 2.639947` Bohr (`<= 1e-5`), and all 6 `C–H` distances `== 2.048463` Bohr (`<= 1e-5`).

---

## §3 Active Spaces and Bond-Local $\pi$ VB Domains

Both `MaskedVB` and the PySCF `mcscf.CASSCF` oracle use the **identical all-electron STO-6G integral tensor, same basis (`DZ` or `DZP`), and same $\pi$ active space**:

- **s-trans-1,3-Butadiene (`CAS(4,4)` $\pi$, 30 electrons):**
  - **13 localized inactive $\sigma$ orbitals** (Block (b) pattern): 4 1c carbon `1s` cores (`[C1]`..`[C4]`), 3 2c C–C $\sigma$ bonds (`[C1, C2]`, `[C2, C3]`, `[C3, C4]`), and 6 2c C–H $\sigma$ bonds (`[C1, H1]`, `[C1, H2]`, `[C2, H3]`, `[C3, H4]`, `[C4, H5]`, `[C4, H6]`).
  - **4 active $\pi$ orbitals (`nelec_act = [2, 2]`, 2 active pairs `["C1C2_pi", "C3C4_pi"]`):**
    - `C1C2_pi` (2 orbitals): bond-local domain `[C1, C2]` ($\pi$ + $\pi^*$, seeded in the odd-$z$ $\pi$ subspace).
    - `C3C4_pi` (2 orbitals): bond-local domain `[C3, C4]` ($\pi$ + $\pi^*$, seeded in the odd-$z$ $\pi$ subspace).
- **Benzene (`CAS(6,6)` $\pi$, 42 electrons):**
  - **Kekulé structure recorded:** **Kekulé-1 (`C1=C2, C3=C4, C5=C6`)** (the two Kekulé structures are $D_{6h}$ symmetry-equivalent, so one is measured and explicitly recorded as `kekule_structure: "C1=C2, C3=C4, C5=C6"`).
  - **18 localized inactive $\sigma$ orbitals:** 6 1c carbon `1s` cores (`[C1]`..`[C6]`), 6 2c C–C $\sigma$ bonds (`[C1, C2]`..`[C6, C1]`), and 6 2c C–H $\sigma$ bonds (`[C1, H1]`..`[C6, H6]`).
  - **6 active $\pi$ orbitals (`nelec_act = [3, 3]`, 3 active pairs `["C1C2_pi", "C3C4_pi", "C5C6_pi"]`):**
    - `C1C2_pi` (2 orbitals): bond-local domain `[C1, C2]` ($\pi$ + $\pi^*$).
    - `C3C4_pi` (2 orbitals): bond-local domain `[C3, C4]` ($\pi$ + $\pi^*$).
    - `C5C6_pi` (2 orbitals): bond-local domain `[C5, C6]` ($\pi$ + $\pi^*$).
    - 3 active pairs → 6 pair terms (3 intra-bond + 3 inter-bond) + **3-pair non-additivity (`delta_nonadd_ha`)**.

---

## §4 Reference, Schema Extension, and Conditional Row-7 Reading

- **Reference:** Independent PySCF `mcscf.CASSCF` oracle (`conv_tol=1e-10`, `conv_tol_grad=1e-7`, seeded via `orthonormal_mo_guess` from the delocalized `MaskedVB` solution, parity gate `<= 1e-8 Ha`).
- **Schema extensions for Block (e)** (`schema_version: "1.0"`, `blocks: ["a", "b", "c", "d", "e"]`):
  - `block: "e"`
  - `system`: `"butadiene"` or `"benzene"`
  - `geometry_source`: cited NIST CCCBDB experimental source string
  - `kekule_structure`: `"C1=C2, C3=C4"` for butadiene; `"C1=C2, C3=C4, C5=C6"` for benzene
  - All standard fields (`e_vb_ha`, `e_casscf_ha`, `delta_e_corr_ha/mha/ev`, `delta_e_domain_ha/ev`, `seed_casci_energy`, `orbital_relaxation_lowering_ha`, `vb_converged`, `vb_grad_norm_proj`, `reference`, `pair_attribution`, `decomposition`). Sign convention (`delta_e_corr_ha <= 0`, `delta_e_corr_mha >= 0`) matches Blocks (a)–(d) unchanged.
- **What the probe decides (Decision-Table Row 7, conditional only):**
  - If $|\Delta E_{\text{corr}}|$ jumps well above the ruled `1 kcal/mol` (`1.5936 mHa`) bar on the conjugated $\pi$ systems (with non-trivial inter-bond $\pi$ delocalization / resonance in `(A)` and `(B)`), then the table's row-7 condition is met — motivating scoping `ROADMAP:243` (PPP-type nonlocal $\pi$ model) if Jack so rules.
  - If $|\Delta E_{\text{corr}}|$ remains small (`< 1 kcal/mol`), then bond-local VB already holds at equilibrium on these $\pi$ systems and `ROADMAP:243` is not motivated by equilibrium conjugated-$\pi$ data alone.

---

## §5 Gate Checklist and Convergence Disclosures

Gates enforced on all 4 Block (e) entries (plan §3):
1. `vb_converged is True` and `vb_grad_norm_proj <= 1e-6` (using `_recover_vb_convergence` if needed; any non-converging entry disclosed below as an upper bound and explicitly named in `tests/test_correlation_remainder.py`).
2. `reference.oracle_parity_ha <= 1e-8` Ha.
3. `decomposition.{vb,casscf}.sum_rule_residual_ha < 1e-10` Ha.
4. `(A)+(B)` cross-check residual and `(C)` ablation agreement `<= 1.0` mHa.
5. All 203 Block (a)–(d) entries preserved exact-equal.

*(Any convergence upper-bound disclosures from the Block (e) run will be recorded below before PR submission.)*
