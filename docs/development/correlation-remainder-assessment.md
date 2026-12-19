# Correlation-Remainder Functional-Form Assessment (ROADMAP:242)

**Status: Assessment (2026-12-07; updated with Test 5 conjugated-$\pi$ probe). Plan:** `docs/development/correlation-remainder-measurement-plan.md` (PR #55, `5b605dc`).
**Dataset:** `data/diagnostics/correlation_remainder.json` (**207 entries**, `blocks: ["a", "b", "c", "d", "e"]`, `schema_version: "1.0"`, `threads_pinned: 1`).
**Executing PRs (merged):** Stage 1 (PR #56, `4a48dde`); Stage 2 (PR #57, `1d75774`); Stage 3 (PR #58, `661b076`); Block (a) erratum (PR #59, `b9e2c60`); Stage 4 (PR #60, `07deacc`); Stage 5 (PR #61, `f4e80bc`); Test 5 conjugated-$\pi$ probe (Block (e), follow-on addendum).
**Governance:** This assessment reports what the completed dataset shows against the ruled thresholds in plan §4 and the conditional consequences of the decision table. It does **not** select a correction method, does **not** scope `ROADMAP:243`, and does **not** recommend a build order; Jack rules the build order and PPP scope from this assessment (plan §5).

---

## §1 Ruled Thresholds and Reporting Conventions

The three thresholds from plan §4 (Jack, Dec 4, 2026, 21:31 CST) are inputs, not findings:

- **Small (null bar):** $|\Delta E_{\text{corr}}| < 1.0\text{ kcal/mol} \approx 1.5936\text{ mHa}$ per system for molecular blocks (a)–(c), and **per pair** for slab block (d).
- **Concentrated:** largest pair carries $> 50\%$ (`0.50`) of the remainder.
- **Attribution agreement:** $\le 1.0\text{ mHa}$ between the `(A)` 2-RDM Nesbet extraction, `(B)` 1-RDM `decompose_total_energy` rows, and `(C)` largest-pair ablation.

!!! note "Operational Conventions (Read Before Interpreting Tables)"
    1. **Sign convention (known wart, unchanged across all 203 entries):** `delta_e_corr_ha` is defined as $E_{\text{CASSCF}} - E_{\text{VB}} \le 0.0$, whereas `delta_e_corr_mha` and `delta_e_corr_ev` store the non-negative magnitude $|E_{\text{CASSCF}} - E_{\text{VB}}| = E_{\text{VB}} - E_{\text{CASSCF}} \ge 0.0$. Interaction-energy fields (`delta_e_corr_int_ha/mha/ev` in Block (c)) are signed consistently ($\le 0$).
    2. **`(A)/(B)` split:** Every entry decomposes $\Delta E_{\text{corr}} = \Delta E_{(B)} + \Delta E_{(A)}$, where `(B)` is `delta_1rdm_ha` (1-RDM energy difference from `decompose_total_energy`) and `(A)` is $\sum_{I \le J} \Delta \varepsilon_{IJ} + \Delta E_{\text{nonadd}}$ (2-RDM cumulant difference after Procrustes active-orbital alignment).
    3. **"Concentrated" operational reading:** `largest_pair_fraction` in the dataset is $|\Delta \varepsilon_{\text{largest}}| / (\sum |\Delta \varepsilon_{IJ}| + |\Delta E_{\text{nonadd}}|)$ — the largest pair's share of the **`(A)` magnitude**, not a ratio to $\Delta E_{\text{corr}}$. Because `(A)` and `(B)` have opposite signs and nearly cancel on the slab (e.g. `NO_mol_tilted_S3`: `(A) = -968.5 mHa`, `(B) = +932.0 mHa`, total `-36.7 mHa`), the ratio $\Delta \varepsilon_{\text{largest}} / \Delta E_{\text{corr}}$ exceeds $100\%$ and is not meaningful. All concentration checks below use the recorded `(A)`-magnitude fraction.
    4. **"Per-pair" denominator on Block (d):** `delta_e_corr_per_pair_mha` divides total $|\Delta E_{\text{corr}}|$ by the number of active **groups** (`n_pairs = 5` for `NO/Ni4/Ni9(100)`, `2` for `Ni_bulk`/`Ni_slab`). For `NO/Ni4/Ni9(100)`, §2 reports total/5 (groups), total/15 (pair terms), and the largest `(A)` pair term side by side; the per-pair bar conclusion (`> 1.5936 mHa`) is identical under all three.

---

## §2 Per-Block Summary and `(A)/(B)` Structure

All numbers below are recomputed directly from `data/diagnostics/correlation_remainder.json` and verified by `tests/test_correlation_remainder.py::test_stage5_assessment_numbers`.

### Table 1 — Cross-Block Overview (207 Entries)

| Block | Entries | Systems / Basis | `\|ΔE_corr\|` Range (mHa) | Max `\|ΔE_corr\|` Entry | `(B)` `Δ1RDM` Range (mHa) | `(A)` `Δ2RDM` Range (mHa) | Max `\|Δnonadd\|` (mHa) | Max `(A)+(B)` Closure (mHa) | `lpf > 0.50` | `>= 1.5936 mHa` |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **(a)** | 56 | 7 small mols (`DZ`, `DZP`, 4 $R$) | `0.0000 – 0.0531` | `N2 DZ eq` (`0.0531`) | `-0.0870` to `+0.0315` | `-0.0384` to `+0.0451` | `0.0231` | `2.70e-08` | `30/56` | `0/56` |
| **(b)** | 10 | `EO -> AA` path (`DZ`, `DZP`, 5 pts) | `14.2863 – 30.9500` | `EO DZP` (`30.9500`) | `-39.4261` to `-16.2038` | `-0.1856` to `+11.3775` | `0.0000` | `4.91e-10` | `7/10` | `10/10` |
| **(c)** | 130 (122 pairs + 8 refs) | 7 weak pairs (`DZ`, `DZP`, $R$-curves) | `0.0000 – 46.1867` | `Ne2 DZP R=1.8` (`46.1867`) | `-15.4584` to `+7.2221` | `-30.7283` to `+0.1946` | `0.6688` | `2.69e-08` | `43/122` | `42/122` |
| **(d)** | 7 | `Ni_bulk`, `Ni_slab`, 5 `NO/Ni` (`SZ`) | `0.0000 – 82.4822` | `NO_mol_C4v_S3` (`82.4822`) | `-91.5358` to `+931.9620` | `-968.4975` to `+58.0693` | `1.8093` | `0.3334` | `1/7` | `5/7` |
| **(e)** | 4 | `butadiene`, `benzene` (`DZ`, `DZP`, eq) | `35.4303 – 64.7754` | `benzene DZP` (`64.7754`) | `-65.7704` to `-36.7971` | `+0.9950` to `+3.2315` | `0.1068` | `2.36e-10` | `0/4` | `4/4` |

**Central `(A)/(B)` structural finding:** The physical origin of $\Delta E_{\text{corr}}$ is not uniform across blocks:
- **Block (a)** (small molecules with `bond_local_lp` domains): Both `(A)` and `(B)` are tiny ($\le 0.09\text{ mHa}$), and the total remainder is $\le 0.0531\text{ mHa}$ (`0.0014 eV`) on all 56 entries.
- **Block (b)** (`EO -> AA`, 10 inactive spectator orbitals + `CAS(4,4)` reactive core): `(B)` carries the dominant negative orbital-domain relaxation penalty (`-16.2` to `-39.4 mHa`), partially offset along the ring-opening/H-transfer path by positive `(A)` (`-0.19` to `+11.38 mHa`, peaking at `TS2`).
- **Block (c)** (weak pairs): Both `(B)` (`-15.5` to `+7.2 mHa`) and `(A)` (`-30.7` to `+0.2 mHa`) contribute in the short-range overlap regime, decaying together to $\le 0.0254\text{ mHa}$ total ($\le 0.0193\text{ mHa}$ interaction) by $R = 10\text{ Bohr}$.
- **Block (d)** (`NO/Ni4/Ni9(100)`, `CAS(11,11)`): On `NO_mol_tilted_S3` and `N_bridge_O_hollow`, `(A)` (`-968.5`, `-178.3 mHa`) and `(B)` (`+932.0`, `+139.1 mHa`) are individually an order of magnitude larger than the net remainder (`-36.7`, `-39.5 mHa`) and largely cancel; on `NO_eta2_precursor` the signs invert (`(B) = -91.5 mHa`, `(A) = +58.1 mHa`, net `-33.5 mHa`).
- **Block (e)** (conjugated $\pi$ systems: `butadiene` `CAS(4,4)` $\pi$ and `benzene` `CAS(6,6)` $\pi$): Overwhelmingly `(B)` 1-RDM orbital-delocalization dominated (`-36.8` to `-65.8 mHa`), with a small positive `(A)` offset (`+1.0` to `+3.2 mHa`) and tiny 3-pair non-additivity (`<= 0.1068 mHa` on benzene).

### Table 2 — Block (b) `EO -> AA` Path Profile (kcal/mol Relative to `EO`)

| Point | `DZ`: `\|ΔE_corr\|` (mHa) | `DZ`: `ΔE_VB` | `DZ`: `ΔE_CAS` | `DZ`: `VB − CAS` | `DZP`: `\|ΔE_corr\|` (mHa) | `DZP`: `ΔE_VB` | `DZP`: `ΔE_CAS` | `DZP`: `VB − CAS` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EO` | `24.9128` | `+0.000` | `+0.000` | `+0.000` | `30.9500` | `+0.000` | `+0.000` | `+0.000` |
| `TS1` | `14.2863` | `+17.258` | `+23.926` | `-6.668` | `19.5882` | `+33.160` | `+40.290` | `-7.130` |
| `BIRAD` | `14.6310` | `+17.318` | `+23.770` | `-6.452` | `19.8202` | `+33.586` | `+40.570` | `-6.984` |
| `TS2` | `21.3356` | `+45.161` | `+47.405` | `-2.245` | `28.0486` | `+56.562` | `+58.383` | `-1.821` |
| `AA` | `25.3920` | `-39.919` | `-40.220` | `+0.301` | `28.7291` | `-34.181` | `-32.788` | `-1.394` |

Because $|\Delta E_{\text{corr}}|$ is larger at the closed-shell ring/carbonyl minima (`EO`, `AA`) than at the ring-opened diradicaloid points (`TS1`, `BIRAD`), localized VB understates the `EO -> TS1` ring-opening barrier relative to `CASSCF(4,4)` by **`-6.67 kcal/mol` (`DZ`)** and **`-7.13 kcal/mol` (`DZP`)**.

### Table 3 — Block (d) Slab Per-Pair Breakdown & Flagship Remainder Status (`SZ`)

| Slab System | Active Space | Total `\|ΔE_corr\|` (mHa) | Per-Group (`/5` or `/2`, mHa) | Per-Pair-Term (`/15`, mHa) | Max `(A)` Pair (mHa) | Max `\|Ni–Ni\|` (mHa) | `(B)` `Δ1RDM` (mHa) | `(A)` `Δ2RDM` (mHa) | `Δnonadd` (mHa) | `lpf` | `BO(N–O)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ni_bulk` | `CAS(8,6)` | `0.0000` | `0.0000` | — | `0.000` | `0.000` | `+0.0000` | `+0.0000` | `+0.0000` | `0.0000` | — |
| `Ni_slab` | `CAS(8,6)` | `0.0000` | `0.0000` | — | `0.000` | `0.000` | `-0.0000` | `+0.0000` | `+0.0000` | `0.0000` | — |
| `NO_mol_tilted_S3` | `CAS(11,11)` | `36.7056` | `7.3411` | `2.4470` | `554.326` | `2.093` | `+931.9620` | `-968.4975` | `+0.3354` | `0.5676` | `0.9360` |
| `NO_eta2_precursor` | `CAS(11,11)` | `33.4804` | `6.6961` | `2.2320` | `65.402` | `1.299` | `-91.5358` | `+58.0693` | `-1.3598` | `0.3190` | `0.8856` |
| `N_hollow_O_bridge` | `CAS(11,11)` | `40.1885` | `8.0377` | `2.6792` | `20.950` | `3.577` | `+3.1497` | `-43.3383` | `-1.8093` | `0.2451` | `0.2448` |
| `N_bridge_O_hollow` | `CAS(11,11)` | `39.4863` | `7.8973` | `2.6324` | `85.576` | `0.731` | `+139.1069` | `-178.2598` | `+0.0554` | `0.3470` | `0.0353` |
| `NO_mol_C4v_S3` | `CAS(11,11)` | `82.4822` | `16.4964` | `5.4988` | `91.591` | `3.142` | `+5.3580` | `-87.9766` | `-0.0899` | `0.2922` | `0.9203` |

**Flagship remainder status (`NO/Ni(100)`):** The remainder on the flagship `NO/Ni4/Ni9(100)` pathway is **large (`33.5–40.2 mHa` = `0.91–1.09 eV` on the four relaxed minima; `82.5 mHa` = `2.24 eV` on unrelaxed `NO_mol_C4v_S3`)**, exceeds the ruled `1 kcal/mol/pair` (`1.5936 mHa`) bar under every denominator (`6.70–16.50 mHa/group`, `2.23–5.50 mHa/pair-term`, `20.95–554.33 mHa` largest `(A)` pair), and resides predominantly on the **`Ni_k_NO` intra-group pairs** rather than the six `Ni–Ni` inter-group pairs (`<= 3.58 mHa`). Across the four relaxed minima, the near-constant magnitude (`0.91–1.09 eV`) produces modest relative-energy shifts of `-0.095` to `+0.088 eV` (`~2 kcal/mol`) between localized VB and Engine CASSCF.

---

## §3 The Five Functional-Form Tests (Design Note §4)

### Test 1 — Extensivity (Remainder vs System Size / Pair Count)
- **Data:**
  - Block (a) (2–3 atoms, 1–3 pairs, 0–4 inactive spectator orbitals): `<= 0.0531 mHa`.
  - Block (b) (7 atoms, 2 active pairs + 10 localized inactive spectator orbitals): `14.29–30.95 mHa`.
  - Block (c) (2–6 atoms, 2–4 active pairs, 0–12 localized inactive orbitals, short range): `2.59–46.19 mHa` (`(H2O)2` 4-pair `CAS(8,8)` reaches `22.17 mHa` DZ / `15.92 mHa` DZP at `R=4.2`; `Ne2` 2-pair `CAS(4,4)` reaches `46.19 mHa` DZP at `R=1.8`).
  - Block (d) (`Ni_bulk`/`Ni_slab` 2 active Ni `CAS(8,6)`: `0.0000 mHa`; `NO/Ni4/Ni9(100)` 6 active atoms, 5 active groups + 20 inactive orbitals: `33.48–40.19 mHa` relaxed, `82.48 mHa` unrelaxed).
- **Verdict:** **Not a simple linear function of active-pair count.** The remainder is governed primarily by the number of **domain-constrained inter-fragment / spectator orbital interfaces** (zero when `bond_local_lp` spans the full molecule in Block (a) or when two ferromagnetic Ni atoms are uncoupled in `CAS(8,6)`; `14–46 mHa` when 8–12 spectator orbitals sit across a constrained boundary in Blocks (b)–(c); `33–82 mHa` across 20 inactive + 11 active orbitals in `NO/Ni(100)`). No scaling law is fitted beyond what the data shows.

### Test 2 — Distance Dependence (Block (c) Weak-Pair $R$-Curves)
- **Data:** Across all 122 Block (c) pair entries (`He2`, `Ne2`, `H2...He`, `H2...Ne`, `Ar...HF`, `(H2O)2`, `(HF)2` in `DZ` and `DZP`), $|\Delta E_{\text{corr,int}}(R)|$ spans `2.59–46.19 mHa` at $R_{\min}$ (`1.8–4.5` Bohr) and decays to **`<= 0.0193 mHa` interaction (`<= 0.0254 mHa` total)** at $R \ge 10.0\text{ Bohr}$ across every pair. Under ordinary least-squares (OLS) linear regression of $\ln|\Delta E_{\text{corr,int}}(R)|$ vs $\ln R$ over all points with $R \ge 5.0\text{ Bohr}$ and $|\Delta E_{\text{corr,int}}(R)| \ge 10^{-3}\text{ mHa}$ (12/14 curves; the two exact-zero Full-CI `DZ` curves `He2 DZ` and `H2...He DZ` are excluded), the effective power-law slopes span **`-8.07` to `-11.80`**, characteristic of exponential orbital-overlap decay rather than a power-law $-6$ tail.
- **Verdict:** **Exponential short-range overlap decay; no $R^{-6}$ dispersion tail is present in the same-active-space remainder.** (Excitations inside the shared active space cancel between VB and CASSCF at long range, while dynamic $R^{-6}$ dispersion outside the active space is absent from both sides of the same-active-space comparison.)

### Test 3 — Bond-Order / Charge Dependence (**MEASURED — Stage 1 BOVB Breathing-Leg Addendum**)
- **Bond-order / path context (closed `ROADMAP:242` dataset):**
  - On `NO/Ni4/Ni9(100)`, Mayer `BO(N–O)` drops from `0.9360` (`NO_mol_tilted_S3`) and `0.8856` (`NO_eta2_precursor`) to `0.2448` (`N_hollow_O_bridge`) and `0.0353` (`N_bridge_O_hollow`), while total $|\Delta E_{\text{corr}}|$ remains nearly flat across the four relaxed minima (`36.71`, `33.48`, `40.19`, `39.49 mHa`). The unrelaxed `NO_mol_C4v_S3` (`BO = 0.9203`) has `82.48 mHa`, indicating sensitivity to orbital-domain mismatch / geometry rather than a monotone function of `BO(N–O)`.
  - On Block (b) (`EO -> AA`), $|\Delta E_{\text{corr}}|$ is larger at the closed-shell covalent minima (`EO`: `30.95 mHa`, `AA`: `28.73 mHa` DZP) than at the bond-cleaving diradicaloid points (`TS1`: `19.59 mHa`, `BIRAD`: `19.82 mHa` DZP), tracking spectator-domain delocalization in the strained ring/carbonyl vs localized radical character.
- **Stage 1 BOVB breathing-leg measurement (`data/diagnostics/bovb_breathing_leg.json`, design note `docs/development/bovb-breathing-leg-design-note.md`):** In the closed `ROADMAP:242` dataset, BOVB breathing energy was never measured and ionic-structure weights were not recorded; Stage 1 now measures both across all **18 `(B)`-dominated entries** (10 Block (b) `EO -> AA`, 4 Block (d) relaxed `NO/Ni(100)` minima, 4 Block (e) conjugated $\pi$) using orthonormal Löwdin weights on within-mask Pipek–Mezey localized orbitals and the strictly variational 1D non-orthogonal CI breathing scan $\Delta E_{\text{BOVB}}^{\text{var}} = E_{\text{sub}}(\alpha^*) - E_{\text{sub}}(0) \le 0$ within the declared bond-local masks (`vb_converged=True` and `|g_proj| <= 9.98e-07` on `18/18`; per-configuration `(B)+(A)` closure `<= 6.90e-12 Ha` on `18/18`):

| Block | Point / System | Basis | `\|ΔE_corr\|` (mHa) | `(B)` `Δ1RDM` (mHa) | `\|ΔE_breath\|` (mHa) | `α*` | Coverage (`%`) | `W_cov` | `W_ion` | `W_samp` (`n_det`) | `E_sub(α*) − E_VB` (mHa) |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **(b)** | `EO` | `DZ` | `24.9128` | `-24.7271` | `2.3708` | `0.082` | `9.5%` | `0.4059` | `0.5941` | `0.9622` (`14`) | `+48.7246` |
| **(b)** | `TS1` | `DZ` | `14.2863` | `-16.6572` | `0.1117` | `0.020` | `0.8%` | `0.5980` | `0.4020` | `0.9731` (`8`) | `+11.6254` |
| **(b)** | `BIRAD` | `DZ` | `14.6310` | `-16.2038` | `0.0176` | `0.010` | `0.1%` | `0.5905` | `0.4095` | `0.9575` (`8`) | `+23.7850` |
| **(b)** | `TS2` | `DZ` | `21.3356` | `-29.6696` | `7.1543` | `0.332` | `33.5%` | `0.4970` | `0.5030` | `0.9209` (`20`) | `+37.7514` |
| **(b)** | `AA` | `DZ` | `25.3920` | `-30.8286` | `2.5001` | `0.108` | `9.8%` | `0.4656` | `0.5344` | `0.9529` (`13`) | `+54.9856` |
| **(b)** | `EO` | `DZP` | `30.9500` | `-31.0756` | `5.2482` | `0.137` | `17.0%` | `0.3789` | `0.6211` | `0.9612` (`14`) | `+53.9435` |
| **(b)** | `TS1` | `DZP` | `19.5882` | `-23.9776` | `0.2638` | `0.032` | `1.3%` | `0.5697` | `0.4303` | `0.9704` (`8`) | `+13.1337` |
| **(b)** | `BIRAD` | `DZP` | `19.8202` | `-23.6899` | `0.1592` | `0.024` | `0.8%` | `0.5660` | `0.4340` | `0.9593` (`8`) | `+24.3381` |
| **(b)** | `TS2` | `DZP` | `28.0486` | `-39.4261` | `15.3688` | `0.662` | `54.8%` | `0.4547` | `0.5453` | `0.9049` (`20`) | `+44.1314` |
| **(b)** | `AA` | `DZP` | `28.7291` | `-35.5115` | `4.3893` | `0.131` | `15.3%` | `0.4317` | `0.5683` | `0.9549` (`13`) | `+46.8727` |
| **(d)** | `NO_mol_tilted_S3` | `SZ` | `36.7056` | `+931.9620` | `3.0598` | `0.102` | `8.3%` | `0.0102` | `0.9898` | `0.9472` (`20`) | `+31.1036` |
| **(d)** | `NO_eta2_precursor` | `SZ` | `33.4804` | `-91.5358` | `150.0780` | `0.956` | `448.3%` | `0.0019` | `0.9981` | `0.7089` (`20`) | `+67.9541` |
| **(d)** | `N_hollow_O_bridge` | `SZ` | `40.1885` | `+3.1497` | `316.9422` | `0.980` | `788.6%` | `0.0178` | `0.9822` | `0.3852` (`20`) | `+44.9089` |
| **(d)** | `N_bridge_O_hollow` | `SZ` | `39.4863` | `+139.1069` | `261.6743` | `0.919` | `662.7%` | `0.0362` | `0.9638` | `0.5646` (`20`) | `+43.6075` |
| **(e)** | `butadiene` | `DZ` | `35.4303` | `-36.7971` | `43.3087` | `0.828` | `122.2%` | `0.4795` | `0.5205` | `0.9510` (`20`) | `-16.4827` |
| **(e)** | `benzene` | `DZ` | `58.5895` | `-61.8210` | `24.0272` | `0.755` | `41.0%` | `0.2563` | `0.7437` | `0.3287` (`20`) | `+371.7124` |
| **(e)** | `butadiene` | `DZP` | `39.8523` | `-41.9602` | `51.4270` | `0.837` | `129.0%` | `0.4624` | `0.5376` | `0.9472` (`20`) | `-22.0357` |
| **(e)** | `benzene` | `DZP` | `64.7754` | `-65.7704` | `41.1184` | `0.752` | `63.5%` | `0.2413` | `0.7587` | `0.3248` (`20`) | `+374.9734` |

- **Verdict and consequence for the Stage 2 gate (conditional — Jack decides Stage 2):**
  - **Ionic weights track closed-shell vs radical/charge-transfer character:** On `EO -> AA`, $W_{\text{ion}}$ drops from `0.5941` / `0.6211` (`EO` DZ/DZP) to `0.4020` / `0.4303` (`TS1`) and `0.4095` / `0.4340` (`BIRAD`), then recovers at `AA` (`0.5344` / `0.5683`). On `NO/Ni(100)` `CAS(11,11)`, $W_{\text{ion}} = 0.9638\text{--}0.9981$ reflects pervasive metal–adsorbate charge transfer; on Block (e), $W_{\text{ion}} = 0.5205\text{--}0.5376$ (`butadiene`) and `0.7437–0.7587` (`benzene`).
  - **Strict L-BOVB coverage is low on the spectator-delocalization `(B)` remainder (`EO -> AA` and `NO_mol_tilted_S3`):** On all 10 well-sampled Block (b) entries (`W_samp = 0.905–0.973`), intra-domain breathing recovers `0.1%–17.0%` of $|\Delta E_{\text{corr}}|$ on `EO`, `TS1`, `BIRAD`, and `AA` (reaching `33.5%` DZ / `54.8%` DZP only on the polar H-shift `TS2`). On the `EO -> TS1` barrier, breathing shifts the `-6.668` (`DZ`) / `-7.130 kcal/mol` (`DZP`) understatement by `+1.418` (`DZ`) / `+3.128 kcal/mol` (`DZP`), leaving **`-5.251 kcal/mol` (`DZ`)** and **`-4.002 kcal/mol` (`DZP`)** — short of Stage 2's proposed `< 2.0 kcal/mol` bar. On well-sampled `NO_mol_tilted_S3` (`W_samp = 0.9472`), breathing recovers only `3.0598 mHa` (`8.3%`).
  - **Dynamic breathing & truncation caveats stated plainly:** On well-sampled `butadiene` (`W_samp >= 0.947`), L-BOVB lowers the energy by `43.31` (`DZ`) / `51.43 mHa` (`DZP`) — `16.48` / `22.04 mHa` *below* full $E_{\text{VB}}$ — reflecting dynamic $\sigma$–$\pi$ polarization and radial breathing outside the common `CAS(4,4)` active space rather than recovery of inter-bond `C2–C3` $\pi$ delocalization. On the three multiconfigurational `NO/Ni` geometries (`W_samp = 0.385–0.709`) and `benzene` (`W_samp = 0.325–0.329`), 20 determinants capture only a fraction of the wavefunction weight (`E_sub(α*)` remains `+43.6` to `+375.0 mHa` above full $E_{\text{VB}}$), so their large breathing lowerings (`150.1–316.9 mHa` on `NO/Ni`; `24.0–41.1 mHa` on `benzene`) measure dynamic relaxation of a truncated determinant subspace rather than full-space `(B)` closure.
  - **Stage 2 gate reading:** Strict intra-domain L-BOVB breathing is **not sufficient by itself** to close the spectator-delocalization `(B)` remainder on `EO -> AA` (`-5.25` / `-4.00 kcal/mol` residual barrier gap) or on well-sampled `NO_mol_tilted_S3` (`8.3%`), while demonstrating strong dynamic breathing on polar H-transfer (`TS2`) and $\sigma$–$\pi$ relaxation (`butadiene`). Whether Stage 2 proceeds as scoped, adjusts its domain treatment (e.g. relaxed spectator domains / SD-BOVB), or defers to subsequent tracks is Jack's decision at Stage 1 sign-off.

### Test 4 — Additivity (Pair-Sum Ansatz)
- **Data:**
  - **Within-`(A)` non-additivity (`delta_nonadd_ha`):** Identically `0.0000 mHa` on all 1- and 2-pair systems (Block (a) `H2`/`LiH`/`HF`/`H2O`, all of Block (b), 6 of 7 Block (c) pairs, `Ni_bulk`/`Ni_slab`). On multi-pair systems ($n_{\text{pairs}} \ge 3$): `<= 0.0231 mHa` in Block (a) (`N2`, `CO`, `NO`), `0.5584 mHa` (`DZ`) / `0.6688 mHa` (`DZP`) on 4-pair `(H2O)2` in Block (c), and `0.0554–1.8093 mHa` on 5-group `NO/Ni4/Ni9(100)` in Block (d).
  - **`(A)+(B)` closure:** `<= 2.70e-08 mHa` across Blocks (a)–(c) and `<= 0.3334 mHa` across Block (d) (within the ruled `1.0 mHa` gate on all 203 entries).
- **Verdict:** **Additive within `(A)`, but NOT purely pair-additive in total $\Delta E_{\text{corr}}$.** The 2-RDM pair-sum ansatz ($\sum \Delta \varepsilon_{IJ}$) holds to $\le 0.67\text{ mHa}$ on molecules and $\le 1.81\text{ mHa}$ on the slab, but the total remainder includes a large `(B)` 1-RDM orbital-domain relaxation term (`-39.4 mHa` on `EO -> AA`, `+932.0 mHa` on `NO_mol_tilted_S3`) that is not pair-decomposed. Consequently, any pair-sum correlation method (such as pair-domain PT2) targets the `(A)` 2-RDM channel and does not by itself address the `(B)` 1-RDM orbital-delocalization channel.

### Test 5 — Conjugated-Systems Probe (**MEASURED — Block (e)**)

| System | Basis | Active Space | Kekulé Structure | `\|ΔE_corr\|` (mHa) | `\|ΔE_corr\|` (eV) | Per $\pi$-Pair (mHa) | Per $\pi$-Pair (kcal/mol) | `(B)` `Δ1RDM` (mHa) | `(A)` `Δ2RDM` (mHa) | `Δnonadd` (mHa) | `lpf` (`(A)`-mag) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `butadiene` | `DZ` | `CAS(4,4)` $\pi$ | `C1=C2, C3=C4` | `35.4303` | `0.9641` | `17.7151` | `11.116` | `-36.7971` | `+1.3668` | `+0.0000` | `0.4649` |
| `butadiene` | `DZP` | `CAS(4,4)` $\pi$ | `C1=C2, C3=C4` | `39.8523` | `1.0844` | `19.9262` | `12.504` | `-41.9602` | `+2.1079` | `+0.0000` | `0.4955` |
| `benzene` | `DZ` | `CAS(6,6)` $\pi$ | `C1=C2, C3=C4, C5=C6` | `58.5895` | `1.5943` | `19.5298` | `12.255` | `-61.8210` | `+3.2315` | `-0.0023` | `0.2323` |
| `benzene` | `DZP` | `CAS(6,6)` $\pi$ | `C1=C2, C3=C4, C5=C6` | `64.7754` | `1.7626` | `21.5918` | `13.549` | `-65.7704` | `+0.9950` | `-0.1068` | `0.1842` |

- **Verdict:** **Large, roughly pair-extensive jump driven by `(B)` 1-RDM $\pi$ delocalization.** Moving from localized small molecules (Block (a), `<= 0.0531 mHa`) to conjugated $\pi$ systems with bond-local $\pi$ domains increases $|\Delta E_{\text{corr}}|$ to **`35.43–39.85 mHa`** (`0.96–1.08 eV`, `17.7–19.9 mHa/pair`) on s-trans-1,3-butadiene and **`58.59–64.78 mHa`** (`1.59–1.76 eV`, `19.5–21.6 mHa/pair`) on Kekulé-1 benzene — exceeding the ruled `1 kcal/mol` (`1.5936 mHa`) bar by more than an order of magnitude per $\pi$ pair. Over `95%` of the net remainder sits in the **`(B)` 1-RDM orbital-delocalization (resonance/hopping) channel** (`-36.80` to `-65.77 mHa`), while `(A)` 2-RDM shifts are small and positive (`+1.00` to `+3.23 mHa`), 3-pair non-additivity on benzene is tiny (`<= 0.1068 mHa`), and no single pair dominates (`lpf <= 0.4955` by symmetry).
- **Contingent item (`ROADMAP:243`):** The data shows that bond-local $\pi$ domains lose `11.1–13.5 kcal/mol` per $\pi$ pair at equilibrium on conjugated systems, which **motivates scoping `ROADMAP:243`** (the PPP-type nonlocal $\pi$ model) under decision-table row 7; **`ROADMAP:243` remains unscoped until Jack rules from this assessment.**

---

## §4 Decision-Table Reading (Design Note §5 — Conditional Only)

Each row below states whether the dataset shows that outcome and what the table's conditional consequence would be for the build order. Multiple rows apply simultaneously across different chemical regimes; no correction is selected here.

| # | Decision-Table Outcome | Shown by Dataset? | Supporting Numbers | Conditional Build-Order Consequence (If Ruled) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Null / Small** ($\lvert\Delta E_{\text{corr}}\rvert < 1\text{ kcal/mol}$) | **Yes on Block (a) & pure Ni; No on Blocks (b), (c) overlap, and `NO/Ni`** | Block (a) max `0.0531 mHa`; `Ni_bulk`/`Ni_slab` `0.0000 mHa`; Block (b) `14.3–31.0 mHa`; Block (c) overlap `2.6–46.2 mHa`; `NO/Ni` `33.5–82.5 mHa` | No universal null: bond-local VB is already within `1 kcal/mol` on small molecules with `bond_local_lp`, so no correction is needed there; a correction would target multi-domain polyatomics, short-range non-bonded overlap, and chemisorbed metal–adsorbate interfaces. |
| 2 | **Concentrated on 1–2 reactive pairs** (`lpf > 50%`, BOVB signal) | **Partially triggered (concentration); Measured BOVB leg — low L-BOVB coverage on spectator-delocalization / `NO_mol_tilted_S3`** | Block (b) `lpf > 0.50` on `7/10` entries (up to `0.78`); Stage 1 L-BOVB breathing recovers `0.1%–17.0%` on `EO`/`TS1`/`BIRAD`/`AA` (`33.5%`/`54.8%` on `TS2`), leaving `-5.25` (`DZ`) / `-4.00 kcal/mol` (`DZP`) `EO -> TS1` barrier gap; `NO_mol_tilted_S3` `8.3%` (`W_samp=0.947`); `butadiene` `43.3–51.4 mHa` dynamic $\sigma$–$\pi$ breathing | Consequence for Stage 2 gate: strict intra-domain L-BOVB alone does not close the spectator-delocalization `(B)` remainder on `EO -> AA` or `NO_mol_tilted_S3` (while showing strong dynamic breathing on `TS2` and `butadiene`). Stage 2 scope and sign-off remain Jack's decision. |
| 3 | **Pair-additive, short-range** (Pair-domain PT2 signal) | **Triggered with `(A)/(B)` qualification** | Within-`(A)` non-additivity `<= 0.67 mHa` (`(H2O)2`) and `<= 1.81 mHa` (`NO/Ni`); intermolecular tail `<= 0.0193 mHa` at `R = 10` Bohr; however `(B)` 1-RDM is large and non-pair-decomposed | Pair-domain PT2 would address the `(A)` 2-RDM pair-correlation remainder cleanly and scalably, but would need to be paired with orbital-domain relaxation (or relaxed spectator domains) wherever `(B)` dominates (Blocks (b) and (d)). |
| 4 | **Long-range $R^{-6}$ dispersion tail** (D3 / dispersion fork) | **Not triggered in same-active-space remainder** | Block (c) `R >= 10` Bohr `<= 0.0193 mHa` interaction; OLS log-log slopes (`R >= 5.0`, floor `1e-3 mHa`) `-8.07` to `-11.80` (exponential overlap, no $-6$ tail) | The same-active-space remainder does **not** motivate a D3-type $R^{-6}$ correction; any D3 / dispersion addition would be motivated separately by out-of-active-space dynamic correlation, not by this remainder. |
| 5 | **Slab / metal-adsorbate large per pair** (`NO/Ni(100)`) | **Triggered** | All 5 `NO/Ni(100)` entries break `1 kcal/mol/pair`: `6.70–16.50 mHa/group`, `2.23–5.50 mHa/pair-term`, `20.95–554.33 mHa` largest `(A)` pair; localized on `Ni_k_NO` pairs (`Ni–Ni` `<= 3.58 mHa`) | Flagship chemisorption accuracy requires addressing the `Ni_k_NO` metal–adsorbate interface remainder (note: relative energies among the 4 relaxed minima shift by only `-0.095` to `+0.088 eV`, while absolute binding and `C4v` vertical-to-tilted energetics shift by `0.9–2.2 eV`). |
| 6 | **Strongly non-additive / delocalized multi-pair** (MC-PDFT / VBCI signal) | **Not triggered by `(A)` non-additivity; `(A)/(B)` cancellation noted** | Max `\|Δnonadd\| = 1.81 mHa` on `NO/Ni`, `0.67 mHa` on `(H2O)2`, and `0.11 mHa` on `benzene`; however `(A)` and `(B)` reach `~950 mHa` with opposite signs on `NO_mol_tilted_S3` | Pure 3-/4-pair non-additivity does not force a global delocalized functional, but the strong `(A)/(B)` coupling on `NO/Ni` would favor a method that treats orbital relaxation and active-space correlation consistently rather than as an uncoupled post-hoc patch. |
| 7 | **Conjugated $\pi$ delocalization** (PPP-type model, `ROADMAP:243`) | **Triggered (Block (e) equilibrium probe)** | `butadiene`: `35.43 / 39.85 mHa` (`17.72 / 19.93 mHa/pair`, `DZ/DZP`); `benzene`: `58.59 / 64.78 mHa` (`19.53 / 21.59 mHa/pair`, `DZ/DZP`); `> 95%` in `(B)` 1-RDM delocalization (`-36.8` to `-65.8 mHa`), `\|Δnonadd\| <= 0.11 mHa` | Conditional consequence: the equilibrium jump on conjugated $\pi$ systems motivates scoping `ROADMAP:243` (nonlocal $\pi$-space PPP/hopping model targeting the `(B)` delocalization channel). **`ROADMAP:243` stays unscoped until Jack rules from this assessment.** |

---

## §5 Caveats and What Remains Unmeasured

1. **Block (d) vs Phase 18 VB orbital-minimum caveat:** On `NO/Ni4/Ni9(100)`, three stationary points reproduce `stage3_no_dissociation_cas11_11.json` (`phase18_reference_e_vb_ha`) to `<= 0.021 mHa` (`NO_mol_C4v_S3`: `0.0000 mHa`, `N_hollow_O_bridge`: `+0.0052 mHa`, `NO_mol_tilted_S3`: `+0.0201 mHa`), while `NO_eta2_precursor` sits **`3.96 mHa` below** the Phase 18 record and `N_bridge_O_hollow` sits **`11.90 mHa` above** it at identical geometries. Up to `~12 mHa` of the `N_bridge_O_hollow` remainder (`39.49 mHa`) may therefore reflect an orbital local-minimum excess rather than pure domain-restriction cost; even subtracting `11.90 mHa` leaves `~27.6 mHa` (`5.5 mHa/group`), so the `> 1 kcal/mol/pair` classification is unchanged.
2. **Block (d) `SZ` basis limitation:** All 7 Block (d) entries were measured in `SZ`/STO-6G (matching Phase 18's `nao=70` / `205` total AO partition); `DZ` (`410` total AOs, `226 GB` ERI) and `DZP` (`452` total AOs) are infeasible in memory on the 13–16-atom embedded clusters. Molecular Blocks (a)–(c) are in `DZ`/`DZP`.
3. **Block (a) single convergence exception:** `H2O DZP R=3.2` (`vb_converged=False`, `|g_proj| = 2.88e-03`, `|ΔE_corr| <= 0.0047 mHa`) is carried over unchanged as a documented upper bound (`docs/development/correlation-remainder-stage1-design-note.md` §5, `CONVERGENCE_UPPER_BOUND_EXCEPTIONS` in `tests/test_correlation_remainder.py`). All other `206/207` entries are strictly converged (`vb_converged=True`, `|g_proj| <= 1.00e-06`).
4. **Known sign wart:** Total `delta_e_corr_mha` / `delta_e_corr_ev` are non-negative magnitudes opposite in sign to `delta_e_corr_ha <= 0.0` across all 207 entries; left unchanged to preserve dataset immutability.
5. **Unmeasured gaps:**
   - **Test 3 BOVB leg (now measured in Stage 1):** Measured in `data/diagnostics/bovb_breathing_leg.json` (18 entries; see Test 3 above). Remaining truncation caveat: on multiconfigurational `CAS(11,11)` (`NO/Ni` dissociated/$\eta^2$) and `CAS(6,6)` (`benzene`), 20 determinants capture `32%–71%` of total weight.
   - **Conjugated-$\pi$ coordinate scans:** Block (e) measures equilibrium s-trans-1,3-butadiene and $D_{6h}$ benzene only; bond-length-alternation (BLA) or Kekulé distortion scans remain follow-on work if Jack rules to scope `ROADMAP:243`.
   - **Out-of-active-space dynamic correlation:** All measurements compare VB and CASSCF in the **same active space**; dynamic correlation outside the active space (including long-range $R^{-6}$ dispersion) is outside the scope of `ROADMAP:242`.
