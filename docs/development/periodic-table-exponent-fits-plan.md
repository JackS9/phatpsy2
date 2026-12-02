# Periodic Table Model-Potential Exponent Fits Plan (Li–Xe)

- **Status:** Draft
- **Date:** 2026-12-01
- **Scope:** Legacy single-center model-potential engine (`control.method: phatpsy_scf`) and far-field spectator environments (`control.environment_embedding: model_potential`) only. Zero impact on exact-integral localized VB (`control.method: localized_vb` / `masked_vb`).
- **Predecessor:** [SCF Convergence Robustness Plan](scf-convergence-plan.md) (Stages 0–5, Decision 2 Option 2C amended by D3 and D4).

!!! note "Plan Only — No Execution in D4"
    This document defines the scope, procedure, validation battery, and acceptance rules for extending element-specific screening-exponent fits across the periodic table up to Xenon ($Z = 54$). No new elements beyond the D4 set (`Li`, `Ni`, `Ag`) are executed under this plan until explicitly authorized.

---

## 1. Scope & Starting State After D4

Following Decision 2 Option 2C (amended by D3 and D4, 2026-12-01), the default model-potential screening exponents in `phatpsy/schema.py` are:

- **Adopted element-specific `free_2exp` (`NVTERM=3`, `RSCALE=1.0`):** `C`, `N`, `O`, `F` (from `data/diagnostics/exponent_study.json`).
- **Hydrogen (`H`, $Z = 1$):** Retained on built-in `TFEXP` (`QTFPOT=T`, `NVTERM=5`) per D3.
- **Universal fallback for all other elements (`NVTERM=6`, `QTFPOT=F`, `RSCALE=1.0`):** Z-scaled even-tempered `et_beta_2.0` ($\zeta_k = 0.45\,\text{rscale}\cdot 2^k$, $K = 5$, $\text{rscale} = 1.12956\,Z^{1/3}$).

This plan covers every element in **$Z = 3\text{--}54$ (`Li`–`Xe`)** that lacks an adopted element-specific fitted entry after D4 (47 elements: `Li`, `Be`, `B`, `Ne`, `Na`–`Ar`, `K`–`Kr`, `Rb`–`Xe`, with `Li`, `Ni`, and `Ag` already benchmarked in D4 and retained on `et_beta_2.0` pending the open questions below).

---

## 2. Procedure (Per-Element Stage 4 Extension)

For each target element $X$ (in groups by periodic-table block: $2s/2p$ remaining, $3s/3p$, $3d$, $4s/4p$, $4d$, $5s/5p$):

1. **Isolated-atom HF density (`DZ` basis):** Run isolated-atom `PhatpsyDriver` (`use_grid_fit=True`, `convergence=1e-8`, `max_cycles=200`, `ScfExtensionPolicy(enabled=False)`, `THREADS=1`) via `tools/run_exponent_study.py` and verify honest convergence (`converged=True`, `|-V/T - 2.0| <= 0.05`).
2. **Internal free-exponent optimization:** Fit candidate $K$-exponential simplex models (`free_2exp`, and `free_3exp` where 2-exp does not beat `et_beta_2.0`) strictly to the isolated atom's own exact Poisson screening function $S_{\text{exact}}(r)$ on the 400-point logarithmic radial grid (zero experimental calibration).
3. **Artifact parity check:** Regenerate `data/diagnostics/exponent_study.json` and verify bit-identical preservation (`max_diff == 0.0`) of all previously committed elements (`H, C, N, O, F`, etc.).

---

## 3. Per-Element Validation Battery

Every candidate element fit must be evaluated against the `et_beta_2.0` fallback on:

1. **Atomic screening accuracy:** Grid-weighted $S(r)$ RMS, $\max |S_{\text{fit}}(r) - S_{\text{exact}}(r)|$, and $|\Delta V(R)|$ at bonded and spectator radii ($R = 4, 6, 8\text{ Bohr}$).
2. **Exact two-center Coulomb accuracy (`phatpsy/two_center_integrals.py`):** $|J_{\text{model}}(R) - J_{\text{exact}}(R)|$ on `ProlateGrid` at $R_e$ and at non-bonded spectator distances $R \in \{4.0, 6.0, 8.0\}\text{ Bohr}$ for representative homonuclear ($X_2$) and hydride ($X\text{H}$) pairs (or rare-gas pairs $X\cdots X$ / $X\cdots\text{O}$ for noble gases).
3. **Molecular SCF convergence & invariants:** Honest convergence (`converged=True`, `stop_reason="converged"`), cycle count, `|-V/T - 2.0| <= 0.05`, and relaxed CPHF gradient parity (`max|g_cphf - g_fd| < 1e-4 Ha/Bohr`) on $X\text{H}$ (primary) and $X_2$ (secondary) in `DZ` and `DZP`, comparing `et_beta_2.0` vs the fitted candidate.

---

## 4. Open Questions Informed by D4 Lessons (`Li`, `Ni`, `Ag`)

The D4 benchmark of `Li` ($Z=3$), `Ni` ($Z=28$), and `Ag` ($Z=47$) surfaced five concrete methodology questions that must be settled before batch execution:

1. **2- vs. 3-exponential (or $K$-exponential) models for multi-shell atoms:**
   - First-row $2p$ atoms (`C, N, O, F`) have two dominant radial scales ($1s$ core + $2sp$ valence), so `free_2exp` beats 5-term `et_beta_2.0` cleanly and `free_3exp` collapses onto `free_2exp`.
   - In D4, 4-shell `Ni` ($1s/2sp/3spd/4s$) and 5-shell `Ag` ($1s/2sp/3spd/4spd/5s$) could **not** beat 5-term `et_beta_2.0` with 2 exponentials (`Ni`: `0.004474` vs `0.003236`; `Ag`: `0.001425` vs `0.001387`). On `Ag`, `free_3exp` beat `et_beta_2.0` on $S(r)$ RMS (`0.001104` vs `0.001387`) but lost on far-field Coulomb at $R = 6, 8\text{ Bohr}$.
   - *Open question:* Should $n \ge 3$ shell elements be evaluated with $K = 3$ or $K = 4$ free exponentials, or should `et_beta_2.0` ($K = 5$) remain the permanent default once an atom exceeds 2–3 shells?
2. **Grid-weight bias on diffuse alkali/alkaline-earth tails (`Li` lesson):**
   - In D4, `Li` `free_2exp` beat `et_beta_2.0` on $S(r)$ weighted RMS (`0.005394` vs `0.009134`) yet **lost on exact non-bonded Coulomb error at every $R \in \{4, 6, 8\}\text{ Bohr}$** on both `LiH` and `Li2` (up to $18.7\times$ worse at $R = 6\text{ Bohr}$ on `Li2`). The grid weight $w(r) = h r e^{-r/10}$ prioritizes inner radii over the diffuse $2s$ tail; a broader tail weight or direct far-field Coulomb objective may be needed if alkali elements are ever fitted.
3. **Noble gases (`He`, `Ne`, `Ar`, `Kr`, `Xe`):**
   - No stable covalent diatomics exist; validation must be atomic-only plus non-bonded $R = 4\text{--}8\text{ Bohr}$ exact two-center Coulomb error (e.g., $\text{Ne}\cdots\text{Ne}$, $\text{Ar}\cdots\text{O}$).
4. **The $4d$/$5p$ series and `Xe`:**
   - Verify Clementi–Roetti / Thakkar / ADF `DZ` basis coverage, isolated-atom convergence stability, and relativistic-vs-nonrelativistic STO core steepness (high $Z$ inner cores require large maximum exponents beyond $7.2\,\text{rscale}$).
5. **Diminishing returns as $Z$ grows:**
   - Because `et_beta_2.0` already reaches $S(r)$ RMS `0.0032` on `Ni` and `0.0014` on `Ag` with zero per-element table maintenance, each block must demonstrate a meaningful non-bonded Coulomb gain over `et_beta_2.0` before expanding the hard-maintained fitted table.

---

## 5. Acceptance Rule & Sequencing

- **Strict Adoption Rule:** A fitted entry for element $X$ is adopted into the default loader **only** if it beats the `et_beta_2.0` fallback on **both** $S(r)$ weighted RMS **and** non-bonded ($R \in \{4, 6, 8\}\text{ Bohr}$) exact two-center Coulomb error, with **zero** SCF convergence or CPHF parity regression. Any element failing either criterion stays on `et_beta_2.0`.
- **Sequencing:**
  1. Complete and merge D4 (`feat/scf-d4-et-fallback-li-ni-ag`).
  2. Obtain author ruling on Open Questions 1–2 (whether to authorize $K = 3$ fits for $3p/3d/4d$ elements and/or adjusted tail weighting for diffuse $s$-block atoms).
  3. Execute in block-scoped PRs: (a) remaining 2nd-row (`Be, B, Ne`), (b) 3rd-row (`Na`–`Ar`), (c) $3d$ + $4sp$ (`K`–`Kr`), (d) $4d$ + $5sp$ (`Rb`–`Xe`).
