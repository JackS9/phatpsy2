# Stage 4/5 Reassessment Design Note: SD-BOVB and PPP Against Post-Stage-3d / OO-MC-PDFT State

**Status:** Draft — Design Note for Jack's Build-Order Ruling (2026-12-10; no code, no default changes)  
**Plan of record:** `docs/development/dynamic-correlation-build-plan.md` (Stages 4 and 5)  
**Roadmap items:** `ROADMAP:243` (PPP $\pi$ track), `ROADMAP:244` (Dynamic-correlation build path)  
**Committed datasets cited (read-only):**
- `data/diagnostics/correlation_remainder.json` (`207` entries, locked baseline, PR #62 `2c1f959`)
- `data/diagnostics/bovb_breathing_leg.json` (`18` entries, Stage 1 L-BOVB, PR #65 `2ef1d62`)
- `data/diagnostics/mc_pdft_validation.json` (Stage 2b unrelaxed MC-PDFT, PR #68 `ffc4f21`)
- `data/diagnostics/pair_domain_pt2_validation.json` (Stage 3b unrelaxed PT2, PR #70 `f8853f8`)
- `data/diagnostics/pair_domain_pt2_stage3c_validation.json` (Stage 3c OO-PT2, PR #76 `56935d9`)
- `data/diagnostics/pair_domain_pt2_stage3d_guard_scan.json` (Stage 3d ref-rise guard scan, PR #78 `cfaa020`)
- `data/diagnostics/oo_mc_pdft_step_b.json` (OO-MC-PDFT Step B, PR #77 `150c42d`)

!!! note "Governance & Attribution Boundary"
    This note is **design and reassessment only** — no solver code, no prototypes, and no default or schema changes. All measured values are recomputed from the committed JSON datasets above; all projected gains and implementation costs are explicitly labeled as **estimates**. Jack's Dec 10 target ruling and Dec 4/7/8 build-order rulings are cited as inputs; the recommendations in §6 are proposals for Jack to approve or amend.

---

## §1 Measured State After Stages 1–3d and OO-MC-PDFT Step B

### Target Framework (Jack, Dec 10, 2026 Ruling)

1. **Target 1 (governing method development):** Parity against **unrelaxed same-basis CAS** (`PT2_CAS` for pair-domain PT2; unrelaxed `MC-PDFT@CAS` for MC-PDFT).
2. **Target 2 (headline localization price):** Residual energy gap against **orbital-optimized CAS** (`OO-CAS` — e.g., `OO-MC-PDFT@CAS`), measuring the exact energetic price paid for enforcing bond-local domain masks.
3. **Target 3 (flagship acceptance check):** External experimental and high-level theoretical benchmarks (`phatpsy/benchmarks.py`).

### Consolidated Measured Baseline (Verified Against Committed JSONs)

| Method / Stage | Block (b) `EO -> AA` `\|ΔE_loc\|` vs Unrelaxed CAS (`mHa`) | Block (b) vs `OO-CAS` (`mHa`) | `EO -> TS1` Barrier Gap (`DZ` / `DZP`, `kcal/mol`, bar `< 2.0`) | Block (e) `butadiene` / `benzene` (`DZ`, `mHa`) | Slab `NO_mol_tilted_S3` (`SZ`, `mHa`) | Slab Wall Time (`THREADS=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bare MaskedVB** (`correlation_remainder.json`) | `14.29–30.95` (`78–99.6%` `(B)`) | — | `−6.67` / `−7.13` | `+35.43` / `+58.59` (`95–96%` `(B)`) | `+36.71` (`(A)/(B)` ~`±950`) | baseline |
| **Stage 1 L-BOVB** (`bovb_breathing_leg.json`) | `0.1–17.0%` cov (non-`TS2`); `33.5/54.8%` (`TS2`) | — | `−5.25` / `−4.00` | `122%` (dyn. rad.) / `41%` (trunc.) | `8.3%` cov (`3.06 mHa`) | diagnostic |
| **Stage 2b MC-PDFT (`ftPBE`)** (`oo_mc_pdft_step_b.json`) | `+16.93` to `+36.94` | — | `−5.96` / `−7.20` | `+31.29` / `+50.65` | `+71.69` | `~5–10 s` |
| **OO-MC-PDFT Step B (`ftPBE`)** (`oo_mc_pdft_step_b.json`) | **`+2.90` to `+17.04`** | **`+22.55` to `+45.72`** | `−4.23` / `−4.17` (vs unrel. CAS); `−6.18` / `−6.58` (vs OO-CAS) | `+14.81` / `+31.67` (vs unrel.); **`+33.56` / `+68.01`** (vs OO-CAS) | **`+37.10`** (`stop = root_flip_guard`, `it = 8`) | **`271.8 s/iter`** (`317.1 s` cold) |
| **Stage 3c OO-PT2 (`g = 0.05`)** (`pair_domain_pt2_stage3c_validation.json`) | `−15.04` to `−3.78` (signed overshoot) | — | **`−1.17` / `−1.64`** (**Pass both**) | `−18.64` / `−48.20` (`−81.32` `benzene DZP`) | `+16.08` (`max_iter = 3`) | `53.8–66.6 s/eval` (`CAS(11,11)` fast Koopmans) |
| **Stage 3d Guard Scan (`g = 0.05` → `∞`)** (`pair_domain_pt2_stage3d_guard_scan.json`) | Monotonic overshoot: `−3.8` → `−407.1` (`∞` hits `amp_guard` / `root_flip_guard`) | — | `−0.14/−0.46` (`0.10`, Pass); `+2.92/+2.56` (`0.20`, Fail) | `benzene DZ`: `−48.20` → `−548.88` (`∞`, `amp_guard`) | **`+8.46`** (`0.05`, `it=7`) → `−7.89` (`0.10`) → `−22.70` (`0.20`, `amp_guard`) | `~430 s/iter` (`3038 s` for 7 iters) |

### Key Structural Diagnosis

1. **Target 1 is already met (or overshot) by OO-PT2 at `g = 0.05`** on Block (b) (`−1.17` / `−1.64 kcal/mol` barrier gap) and reduced to `+8.46 mHa` on `NO_mol_tilted_S3` (`max_iter = 25`). Stage 3d proved the `0.05 Ha` guard is **load-bearing** against non-variational PT2 collapse: relaxing the guard does not converge to a benign minimum.
2. **OO-MC-PDFT Step B is strictly variational-like and collapse-free** (`benzene DZ` converges in 23 iterations with `max_rot = 0.033 rad`, `max_pop = 0.005 e`), cutting the Target 1 gap to `+2.90–17.04 mHa` on Block (b) (`−4.23` / `−4.17 kcal/mol` barrier gap) and `+37.10 mHa` on the slab — **but leaving a large Target 2 OO-CAS localization price**: `+22.55–45.72 mHa` on Block (b), `+33.56 mHa` on `butadiene DZ`, and `+68.01 mHa` on `benzene DZ`.
3. **Physical origin of the Target 2 OO-CAS price:** Both OO-PT2 and OO-MC-PDFT optimize orbitals strictly *inside* fixed bond-local masks $M_p$ (`mask_leakage = 0.0`). Neither can mix orbital tails across bond or spectator boundaries. Any candidate justified after Stages 1–3d and OO-MC-PDFT Step B must therefore be judged on whether it **reduces this Target 2 OO-CAS localization price** (or fixes `benzene`'s `−81 mHa` OO-PT2 overshoot / `+68 mHa` OO-MC-PDFT OO-CAS price) at acceptable implementation and scaling cost.

---

## §2 Reassessment of Candidate 1: SD-BOVB (Stage 4)

### 2.1 What SD-BOVB Adds Beyond Stage 1 (and Why Stage 1 Bounds Part of It)

Stage 1 (`bovb_breathing_leg.json`) measured strict intra-domain **L-BOVB** (separate breathing orbitals per covalent/ionic structure, confined to the same bond-local masks) and obtained only `0.1%–17.0%` coverage on Block (b) `EO`/`TS1`/`BIRAD`/`AA` (`−5.25` DZ / `−4.00` DZP kcal/mol barrier gap) and `8.3%` on `NO_mol_tilted_S3` (`W_samp = 0.947`).

**SD-BOVB** (Semi-Delocalized Breathing-Orbital VB, Hiberty & Shaik) adds **two physically separable channels** beyond Stage 1:

1. **Inter-domain 1-hop orbital delocalization tails (relaxed masks):** Each active/spectator orbital mask $M_p$ is expanded to $M_p^{(1)} = M_p \cup \mathcal{N}_1(p)$ (bonded 1-hop neighbor atoms, or active-bond + spectator bridge atoms), allowing the one-body kinetic-energy operator $\hat{T}$ to delocalize across adjacent bond boundaries. This directly attacks the `(B)` inter-domain delocalization channel that Stage 1's strict masks forbade.
2. **Structure-specific non-orthogonal orbital breathing:** Each VB structure $\Phi_K$ (covalent, ionic, charge-transfer) carries its own set of non-orthogonal semi-delocalized orbitals optimized variationally via Löwdin cofactors, capturing radial/polarization breathing (`TS2` `33.5%`/`54.8%` in Stage 1) plus covalent/ionic `(A)` coupling.

!!! warning "Critical Separation: Mask Relaxation vs. Non-Orthogonal Breathing"
    Stage 1 already bounded channel (2) on well-sampled structures: intra-domain breathing recovered only `0.1–17.0%` on Block (b) non-`TS2` points and `8.3%` on `NO_mol_tilted_S3`. Consequently, **most of the `(B)` reduction of SD-BOVB comes from channel (1) (1-hop mask relaxation), not from non-orthogonal structure-specific breathing.** Channel (1) alone (common-orbital **SD-VB** / 1-hop tail-relaxed `MaskedVB`) already runs inside the existing orthogonal `MaskedVB` + `OO-MC-PDFT` / `OO-PT2` stack with **zero new solver code**.

### 2.2 Concrete Impact, Cost, and Target Mapping (SD-BOVB)

- **Which measured numbers it moves (estimates):**
  - **Block (b) Target 2 OO-CAS price (`+22.55–45.72 mHa`):** *Estimate:* 1-hop tail relaxation removes the inter-domain kinetic wall and is estimated to cut the Target 2 OO-CAS localization price by **`~50–80%`** (down to `~5–18 mHa`) and narrow the OO-MC-PDFT `EO -> TS1` barrier gap from `−6.18 / −6.58` toward **`< 2.0 kcal/mol`** — grounded in the Stage 8 nested-domain locality-cost ladder (`docs/science/methodology_overview.md` §1.3, where expanding from `bond_local` to 1-hop/delocalized masks collapses the pure domain cost). Full non-orthogonal breathing adds an estimated further `~2–8 mHa` on polar points (`TS2`, `AA`, `EO`), bounded by Stage 1's `0.1–17%` on `TS1`/`BIRAD`.
  - **Block (d) `NO_mol_tilted_S3` (`+37.10 mHa` OO-MC-PDFT / `+36.71 mHa` bare VB):** *Estimate:* 1-hop Ni–NO mask relaxation reduces the `(B)` wall by `~40–70%`, but full non-orthogonal SD-BOVB is **intractable** on full `CAS(11,11)` (`213,444` determinants) without severe structure truncation — and Stage 1 already demonstrated that 20-determinant truncation produces `+43.6` to `+68.0 mHa` variational-truncation artifacts on `NO/Ni`.
  - **Block (e) `butadiene` / `benzene`:** *Estimate:* 1-hop $\pi$ tails on `butadiene` (4 centers) nearly recover full delocalization; on `benzene` (6 centers), 1-hop tails couple each $\pi$ bond to its two neighbors, cutting the `+68.01 mHa` OO-CAS price by an estimated `~50–75%`, though without guaranteeing exact $D_{6h}$ symmetry unless Kekulé structures are explicitly superposed.
- **Does it reduce the Target 2 OO-CAS price or only Target 1?**
  - **Yes, it directly reduces the Target 2 OO-CAS price** — *because* it relaxes the bond-local domain masks. However, that reduction is a direct trade-off against Jack's governing **localization/interpretability** goal: orbitals acquire `O(0.1–0.3)` neighbor-atom tail weights (`mask_leakage > 0` relative to strict bond-local masks).
- **Implementation cost (estimate):**
  - **Full non-orthogonal SD-BOVB:** **Very high (`~3–4 PRs`, ~2,500–4,000 LOC + Fortran cofactor kernels).** Requires non-orthogonal Slater–Condon matrix elements via Löwdin cofactors, non-orthogonal 1-/2-RDM assembly, multi-structure orbital gradient + generalized eigenvalue solver, and new YAML structure-specification schema.
  - **Common-orbital 1-hop SD-VB diagnostic (alternative):** **Near-zero (`< 1 PR`, ~150 LOC diagnostic script).** Uses existing `MaskedVB` with 1-hop expanded masks + existing `OO-MC-PDFT` / `OO-PT2`.
- **Scaling:**
  - Full non-orthogonal SD-BOVB scales as $O(N_{\text{struct}}^2 N_{\text{orb}}^3)$ for overlaps/cofactors plus $O(N_{\text{struct}}^2 N_{\text{AO}}^4)$ for non-orthogonal two-electron contractions — **strictly worse** than both OO-MC-PDFT (`271.8 s/iter` on slab) and OO-PT2 (`53.8–66.6 s/eval` on slab). It violates the extended-systems scalability goal on large active spaces.

---

## §3 Reassessment of Candidate 2: PPP $\pi$-Space Model (`ROADMAP:243`, Stage 5)

### 3.1 Concrete Integration Architecture (Answering Jack's Dec 8 Open Coupling Question)

Per `ROADMAP:243` and Jack's Dec 8 Ruling #6, PPP cannot proceed without a concrete, double-counting-free coupling contract with the localized VB $\sigma$-core and with PT2/MC-PDFT under **C1 (never summed)**.

1. **Orbital Space Partition ($\sigma$-Core vs. $\pi$-Active Subspace):**
   - For planar or locally conjugated $\pi$ fragments (already detected by `is_pi` symmetry masks in `tools/validate_pair_domain_pt2_stage3c.py`), the $\sigma$-core + $\sigma$-bond orbitals stay in `MaskedVB` with strict bond-local domains (`D_sigma`).
   - The conjugated $\pi$ centers $\{\mu = 1, \dots, N_\pi\}$ carry symmetrically orthogonalized (Löwdin $S_\pi^{-1/2}$) atomic $p_\pi$ site orbitals $\{\chi_\mu^\pi\}$, **removed** from the bond-local VB active space so every electron belongs to either the $\sigma$-core or the $\pi$-PPP space — never both.

2. **Integral-Derived $\pi$-Space PPP Hamiltonian (Zero Empirical Fitting):**

    $$\hat{H}_{\text{PPP}}[\mathbf{D}_\sigma] = \sum_{\mu=1}^{N_\pi} \varepsilon_\mu^{\text{eff}}[\mathbf{D}_\sigma]\,\hat{n}_\mu + \sum_{\mu < \nu, \sigma} t_{\mu\nu}[\mathbf{D}_\sigma]\left(c_{\mu\sigma}^\dagger c_{\nu\sigma} + c_{\nu\sigma}^\dagger c_{\mu\sigma}\right) + \sum_{\mu=1}^{N_\pi} U_\mu \hat{n}_{\mu\uparrow}\hat{n}_{\mu\downarrow} + \sum_{\mu < \nu} V_{\mu\nu}(\hat{n}_\mu - Z_\mu^\pi)(\hat{n}_\nu - Z_\nu^\pi) - \frac{1}{2}\sum_{\mu < \nu} K_{\mu\nu}^{\text{scr}}(R_{\mu\nu})\,\hat{n}_\mu \hat{n}_\nu$$

   - **Parameterization source (Anti-Circularity compliant, per `ROADMAP:243`):**
     - $\varepsilon_\mu^{\text{eff}} = \langle \chi_\mu^\pi | \hat{h} + \hat{J}[\mathbf{D}_\sigma] - \frac{1}{2}\hat{K}[\mathbf{D}_\sigma] | \chi_\mu^\pi \rangle$: exact $\sigma$-embedded on-site energy.
     - $t_{\mu\nu} = \langle \chi_\mu^\pi | \hat{F}_\sigma[\mathbf{D}_\sigma] | \chi_\nu^\pi \rangle$: exact 1c/2c $\sigma$-embedded hopping integral (no empirical $\beta_0$).
     - $U_\mu = (\chi_\mu^\pi \chi_\mu^\pi | \chi_\mu^\pi \chi_\mu^\pi)$ and $V_{\mu\nu} = (\chi_\mu^\pi \chi_\mu^\pi | \chi_\nu^\pi \chi_\nu^\pi)$: extracted directly from exact 1c/2c STO integrals (`phatpsy/two_center_integrals.py`), never empirical Ohno or Mataga–Nishimoto formulas.
     - $K_{\mu\nu}^{\text{scr}}(R_{\mu\nu})$: screened long-range exchange calibrated strictly against exact 2c exchange vs. $R$ (internal integral targets only).
   - **Coupling to the $\sigma$-core (no double counting):**

    $$E_{\text{total}} = E_\sigma[\mathbf{D}_\sigma] + E_{\text{PPP}}[\Psi_\pi; \mathbf{D}_\sigma]$$

     Optionally macro-iterated to $\sigma$–$\pi$ self-consistency by feeding the $\pi$ 1-RDM $\mathbf{D}_\pi$ back into the $\sigma$-core Fock operator (standard $\sigma$–$\pi$ separation with zero double counting because $\hat{H}_{\text{PPP}}$ acts strictly in the orthogonal $\pi$ complement).

3. **Composition with PT2 and MC-PDFT under C1 (Never Summed):**
   - **C1 is preserved strictly:** PPP is a **reference-wavefunction upgrade for the conjugated $\pi$ active space**, not an additive correlation energy summed onto PT2 or MC-PDFT.
   - **With MC-PDFT:** The converged $\sigma$-core 1-RDM $\mathbf{D}_\sigma$ and $\pi$-PPP 1-/2-RDMs $(\mathbf{D}_\pi, \mathbf{d}_\pi)$ form a single unified $(\rho(\mathbf{r}), \Pi(\mathbf{r}))$ on the internal quadrature grid, and $E_{\text{ot}}[\rho, \Pi]$ replaces the two-electron expectation exactly as in Stage 2a §1.1.
   - **With Pair-Domain PT2:** Pair-domain PT2 runs on top of the $(\Psi_\sigma \otimes \Psi_\pi^{\text{PPP}})$ reference for dynamic $\sigma\text{–}\sigma$ and $\sigma\text{–}\pi$ excitations, with zero intra-$\pi$ double counting and without forcing bond-local $\pi$ masks that caused `benzene`'s `−81.32 mHa` OO-PT2 overshoot.

### 3.2 Concrete Impact, Cost, and Target Mapping (PPP)

- **Which measured numbers it moves (estimates):**
  - **Block (e) `butadiene` / `benzene` (`35.43–64.78 mHa` bare VB, `95.0–98.5%` `(B)`):** *Estimate:* Because the PPP site basis spans the full conjugated $\pi$ space with exact $t_{\mu\nu}$, $U_\mu$, $V_{\mu\nu}$ and zero inter-bond mask walls, it is estimated to recover **`~70–90%`** of the Block (e) `(B)` remainder — cutting `butadiene DZ` (`+33.56 mHa` OO-CAS price) and `benzene DZ` (`+68.01 mHa` OO-CAS price) toward **`~3–15 mHa`** (residual arising solely from the ZDO/3c-4c integral neglect and minimal-vs-DZ radial $\pi$ polarization), restoring exact $D_{6h}$ Kekulé equivalence on `benzene`, and eliminating the `−48.20 / −81.32 mHa` OO-PT2 `benzene` overshoot.
  - **Block (b) `EO -> AA` and Block (d) `NO/Ni(100)`:** **`0.0 mHa` impact.** Neither system is a planar conjugated $\pi$ network; PPP does not touch Block (b) (`+22.6–45.7 mHa` OO-CAS price) or Block (d) (`+37.1 mHa` OO-MC-PDFT / `+8.46 mHa` OO-PT2).
- **Does it reduce the Target 2 OO-CAS price or only Target 1?**
  - **Yes — on Block (e) conjugated $\pi$ systems only**, it directly eliminates the inter-bond $\pi$ mask wall and closes the Target 2 OO-CAS price (`+33.56` / `+68.01 mHa`), while leaving non-conjugated systems untouched.
- **Implementation cost (estimate):**
  - **Moderate (`~2 PRs`, ~800–1,200 LOC).** Needs a $\pi$-subspace detector/validator, 1c/2c STO integral extraction for $(t_{\mu\nu}, U_\mu, V_{\mu\nu}, K_{\mu\nu}^{\text{scr}})$, a compact $\pi$-FCI solver (reusing existing `src/fci_kernel.f90`), $\sigma$–$\pi$ Fock embedding, and YAML/CLI exposure.
- **Scaling:**
  - **Excellent for conjugated $\pi$ networks:** Integral extraction is strictly 1c/2c ($O(N_\pi^2)$). For `benzene` (`CAS(6,6)` = 400 dets), the $\pi$-PPP solve takes **`< 0.1 s`** (estimate) vs. `274.3 s` for OO-MC-PDFT Step B and `641.3 s` (DZ) / `6480.6 s` (DZP) for Stage 3c OO-PT2. Does not improve non-$\pi$ slab scaling (`NO/Ni(100)`).

---

## §4 Side-by-Side Comparison Matrix

| Criterion | Full Non-Orthogonal SD-BOVB (Stage 4) | 1-Hop Common-Orbital SD-VB Diagnostic (Lightweight Subset) | PPP $\pi$-Space Model (`ROADMAP:243`, Stage 5) |
| :--- | :--- | :--- | :--- |
| **Targets Block (b) OO-CAS price (`22.6–45.7 mHa`)?** | Yes (*est.* `50–80%` cut) | Yes (*est.* `50–75%` cut, zero new solver) | No (`0 mHa`) |
| **Targets Block (d) slab (`37.1` / `8.5 mHa`)?** | Intractable on full `CAS(11,11)` without truncation | Yes (*est.* `40–70%` cut, keeps orthogonal `CAS`) | No (`0 mHa`) |
| **Targets Block (e) `benzene` (`68.0` OO-CAS / `−81` OO-PT2)?** | Partial (*est.* `50–75%`, symmetry-breaking risk) | Partial (*est.* `50–70%`, weakens $\pi$ locality) | **Yes (*est.* `70–90%`, exact $D_{6h}$ symmetry)** |
| **Preserves strict bond-local masks?** | No (1-hop tails required) | No (1-hop tails required) | Yes on $\sigma$-core; site-local $p_\pi$ on $\pi$ space |
| **Scaling vs slab (`272 s/iter` MC-PDFT, `54–67 s/eval` PT2)** | **Worse** ($O(N_{\text{struct}}^2 N_{\text{AO}}^4)$) | **Same** (reuses existing `MaskedVB` + `fci_kernel`) | **Much faster on $\pi$** ($O(N_\pi^2)$, `< 0.1 s` benzene); N/A on slab |
| **Estimated Implementation Cost** | Very high (`3–4 PRs`, `~2.5k–4k` LOC) | Near-zero (`< 1 PR`, `~150` LOC script) | Moderate (`2 PRs`, `~0.8k–1.2k` LOC) |

---

## §5 Validation Design and Falsification Criteria

### If SD-BOVB (or 1-Hop SD-VB Diagnostic) Were Built

- **Blocks:** Block (a) (56 entries, no-regression), Block (b) (10 entries + `EO -> TS1` barrier), Block (d) (`NO_mol_tilted_S3` + `Ni_bulk`/`Ni_slab` nulls), Block (e) (`butadiene`/`benzene` DZ).
- **Gates:**
  1. Block (a) max $|\Delta E_{\text{corr}}| \le 0.10\text{ mHa}$; `Ni_bulk`/`Ni_slab` nulls `0.0000 mHa`.
  2. Target 2 OO-CAS price on Block (b) cut by $\ge 50\%$ (`< 20 mHa` max) **and** OO-MC-PDFT `EO -> TS1` barrier gap brought `< 2.0 kcal/mol` on both DZ and DZP.
  3. Locality budget: mean neighbor-atom tail weight $\le 0.15$ (so orbitals remain recognizably bond-local, not disguised delocalized CASSCF).
- **Falsification:** Fails if (a) 1-hop mask relaxation alone achieves $\ge 85\%$ of full SD-BOVB's gain (proving non-orthogonal breathing is not worth its $O(N_{\text{struct}}^2)$ cost), or (b) closing the OO-CAS price requires tail weights $> 0.25$ (collapsing the localization invariant).

### If PPP (`ROADMAP:243`) Were Built

- **Blocks:** Block (a) (56 entries, unaffected null), Block (e) (`butadiene` + `benzene` DZ/DZP equilibrium + a bond-length-alternation / Kekulé distortion scan against same-basis PySCF CASSCF).
- **Gates:**
  1. Block (a) bit-identical (`0.0000 mHa` change; PPP inactive on non-conjugated systems).
  2. Block (e) per-$\pi$-pair remainder reduced from `17.7–21.6 mHa/pair` toward `< 1.5936 mHa/pair` (or residual explicitly decomposed into ZDO vs. radial-polarization parts).
  3. Exact $D_{6h}$ equivalence on `benzene` (`|E(K1) - E(K2)| <= 1e-12 Ha`) and smooth BLA curve matching PySCF CASSCF sign/curvature.
  4. Zero empirical fitting (all $t, U, V, K^{\text{scr}}$ derived from exact 1c/2c integrals).
- **Falsification:** Fails if (a) integral-derived ZDO $(t, U, V)$ leaves $> 10\text{ mHa/pair}$ residual on `benzene` DZ due to neglected 3c/4c $\pi$ integrals or $\sigma$–$\pi$ radial polarization, or (b) BLA distortion errors exceed `3 kcal/mol` vs. same-basis CASSCF.

---

## §6 Recommendation and Decisions for Jack

### Proposed Build-Order Recommendation (For Jack to Approve or Amend)

1. **Defer full non-orthogonal SD-BOVB (Stage 4) — move to §3 Held Options.**
   - *Rationale:* Target 1 is already met by OO-PT2 (`g = 0.05`) on Block (b) (`1.17 / 1.64 kcal/mol`) and `+8.46 mHa` on the slab. Stage 1 proved intra-domain breathing itself recovers only `0.1–17%` on Block (b) and `8.3%` on `NO_mol_tilted_S3`; full non-orthogonal SD-BOVB carries high implementation cost (`3–4 PRs`) and unscalable $O(N_{\text{struct}}^2 N_{\text{AO}}^4)$ slab cost.
   - *Alternative if Jack wants to probe Target 2 OO-CAS price reduction:* Run a **1-PR, zero-new-solver 1-hop SD-VB diagnostic** (expanding `MaskedVB` masks by 1 hop under existing OO-MC-PDFT) to measure the exact Target 2 price vs. tail-weight curve before ever writing non-orthogonal cofactor code.
2. **Keep PPP (`ROADMAP:243`, Stage 5) scoped and ready, but parked below flagship/scaling work unless conjugated aromatics are a near-term priority.**
   - *Rationale:* PPP has a clean, double-counting-free integration path (§3.1), $O(N_\pi^2)$ scaling, and directly fixes `benzene`'s `+68.0 mHa` OO-CAS price and `−81.3 mHa` OO-PT2 overshoot — but it moves zero numbers on `EO -> AA` or the flagship `NO/Ni(100)` surface dissociation study.
3. **Prioritize flagship + scaling engineering next** (`NO/Ni(100)` flagship demonstration with OO-PT2 `g = 0.05` and OO-MC-PDFT Step B side-by-side, plus out-of-core ERI `ROADMAP:245` / near-linear pair handling `ROADMAP:247` / slab wall-time reduction below `30 s`).

### Decision Table for Jack

| # | Decision | Proposed Default | Cost of Alternative |
| :---: | :--- | :--- | :--- |
| **D1** | Stage 4 full non-orthogonal SD-BOVB | **Defer to Held (§3)** | `3–4 PRs`, non-orthogonal cofactor engine, poor `CAS(11,11)` scaling for modest gain over 1-hop common-orbital masks |
| **D2** | Optional 1-hop common-orbital SD-VB diagnostic | **Skip unless Target 2 OO-CAS price on Block (b) is blocking** | `~1 PR` (`~150` LOC) diagnostic quantifying OO-CAS price vs. tail-weight trade-off with zero new solver code |
| **D3** | Stage 5 PPP $\pi$ track (`ROADMAP:243`) | **Keep parked (integration contract settled in §3.1); build only when conjugated $\pi$ is prioritized** | `~2 PRs` (`~1k` LOC); fixes `benzene` (`+68 mHa` OO-CAS / `−81 mHa` OO-PT2) but zero impact on `EO -> AA` or `NO/Ni(100)` |
| **D4** | Next engineering priority | **Flagship `NO/Ni(100)` + slab scaling / out-of-core ERI (`ROADMAP:245`/`247`/`249`)** | Delays flagship demonstration and DZ slab capability while tuning already-working molecular correlation methods |
