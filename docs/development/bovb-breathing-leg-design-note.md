# Stage 1 Design Note: BOVB Breathing-Leg Measurement (Test 3 Leg)

**Status:** Written prior to any Stage 1 calculation run (2026-12-07).
**Plan of record:** `docs/development/dynamic-correlation-build-plan.md` (§2 Stage 1, §1 `(A)/(B)` channel discipline, §4 common gates).
**Base:** `origin/master` `7d52574` (`Merge pull request #63`).
**Governance:** This stage measures only. **No BOVB solver code or production VB changes are written in Stage 1.** Stage 2 cannot start until Stage 1 merges and Jack signs off on the measured result.

---

## §1 Purpose and Scope (18 Measurement Points)

In the closed correlation-remainder assessment (`docs/development/correlation-remainder-assessment.md`), **Test 3 (bond-order / charge dependence)** is `PARTIAL` and **decision-table row 2** is `Undecided on BOVB leg` because breathing-orbital energies and ionic-structure weights were never measured. Stage 1 measures that exact leg on the **18 large, `(B)`-dominated entries** from the locked 207-entry dataset (`data/diagnostics/correlation_remainder.json`, `schema_version: "1.0"`, frozen and unmodified by this stage):

| Source Block | System / Point | Basis | Active Space | Points | Remainder Entry Source |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Block (b)** | `EO`, `TS1`, `BIRAD`, `TS2`, `AA` | `DZ`, `DZP` | `CAS(4,4)` (10 inactive) | 10 | `BLOCK_B_SPECS` / `measure_block_b_entry` |
| **Block (d)** | `NO_mol_tilted_S3`, `NO_eta2_precursor`, `N_hollow_O_bridge`, `N_bridge_O_hollow` | `SZ` | `CAS(11,11)` (20 inactive) | 4 | `BLOCK_D_SPECS` / `measure_block_d_entry` |
| **Block (e)** | `butadiene`, `benzene` | `DZ`, `DZP` | `CAS(4,4)` $\pi$, `CAS(6,6)` $\pi$ | 4 | `BLOCK_E_SPECS` / `measure_block_e_entry` |
| **Total** | | | | **18** | |

No other systems are measured in Stage 1. Every entry reuses the **exact geometry, basis, active space, and bond-local domain masks** already recorded in `data/diagnostics/correlation_remainder.json`; coordinates are verified against the locked dataset entry to `< 1e-12 Bohr` before any calculation runs.

---

## §2 Estimator Definitions (Locked Prior to Execution)

Both quantities in Test 3 are definition-dependent. The definitions below are applied uniformly across all 18 entries.

### 2.1 Within-Mask Localized Active Basis and Ionic-Structure Weights

1. **Within-mask Pipek–Mezey orthogonal localization:** Starting from the converged `MaskedVB` common orbital set $(\mathbf{C}_i^{\text{VB}}, \mathbf{C}_a^{\text{VB}})$ (identical to the remainder entry), partition the $n_a$ active orbitals into equivalence classes $g$ that share the exact same AO domain mask $M_g$. Within each class $g$, apply an exact orthogonal rotation $\mathbf{U}_g \in O(|g|)$ maximizing the Pipek–Mezey Löwdin atomic-population locality functional

    $$L_{\text{PM}}(\mathbf{U}_g) = \sum_{p \in g} \sum_{A \in \text{atoms}} \left( Q_A^{(pp)} \right)^2, \qquad Q_A^{(pq)} = \sum_{\mu \in A} \left(\mathbf{S}^{1/2} \tilde{\mathbf{C}}_a\right)_{\mu p} \left(\mathbf{S}^{1/2} \tilde{\mathbf{C}}_a\right)_{\mu q}.$$

   Because $\mathbf{U} = \bigoplus_g \mathbf{U}_g$ mixes orbitals only within identical domain masks, $\tilde{\mathbf{C}}_a^{\text{VB}} = \mathbf{C}_a^{\text{VB}} \mathbf{U}$ satisfies every declared domain mask $M$, spans the exact same active space, and leaves $E_{\text{VB}}$ invariant ($< 10^{-10}\text{ Ha}$ on exact/small-FCI molecular Blocks (b) and (e), and $< 10^{-5}\text{ Ha}$ on the $108{,}900$-determinant `CAS(11,11)` Davidson solver in Block (d), asserted per entry).
2. **Orthonormal Löwdin structure weights:** Re-solve the active-space FCI vector $|\Psi_{\text{VB}}\rangle = \sum_{I_\alpha, I_\beta} C_{I_\alpha I_\beta} |\Phi_{I_\alpha I_\beta}\rangle$ in the orthonormal localized basis $\tilde{\mathbf{C}}_a^{\text{VB}}$. Because the determinant basis is strictly orthonormal ($\mathbf{S}_{\text{det}} = \mathbf{I}$), the **Löwdin weight** of each determinant is $W_I = |C_I|^2$ (which identically coincides with the Chirgwin–Coulson and inverse-overlap weights in an orthonormal basis). Grouping determinants by their spatial orbital occupation vector $\mathbf{n} = (n_1, \dots, n_{n_a})$ ($n_p \in \{0, 1, 2\}$, $\sum_p n_p = N_{\text{act}}$) yields the spin-summed VB configuration weight:

    $$W(\mathbf{n}) = \sum_{I \in \mathbf{n}} |C_I|^2, \qquad \sum_{\mathbf{n}} W(\mathbf{n}) = 1.$$

3. **Ionicity classification:** Because $N_{\text{act}} = n_a$ on every one of the 18 entries (`CAS(4,4)`, `CAS(6,6)`, `CAS(11,11)`), every spatial configuration has a well-defined integer **ionicity order**:

    $$q(\mathbf{n}) = \sum_{p=1}^{n_a} \max(0, n_p - 1) \in \{0, 1, 2, \dots\}.$$

   - $q(\mathbf{n}) = 0$ (all $n_p = 1$): **covalent** (neutral, singly-occupied) configurations, total weight $W_{\text{cov}} = \sum_{q(\mathbf{n})=0} W(\mathbf{n})$.
   - $q(\mathbf{n}) \ge 1$ (at least one doubly-occupied localized active orbital): **ionic** (charge-transfer / zwitterionic) configurations, total weight $W_{\text{ion}} = \sum_{q(\mathbf{n}) \ge 1} W(\mathbf{n}) = 1 - W_{\text{cov}}$, further resolved by ionicity order $W_{q=1}, W_{q=2}, \dots$.
4. **Justification for Löwdin weights on orthonormalized localized orbitals:** Guaranteed strictly non-negative ($W(\mathbf{n}) \ge 0$), exact unit sum ($\sum W(\mathbf{n}) = 1$), free of the negative-weight artifacts of non-orthogonal Chirgwin–Coulson weights at large overlaps, directly native to `MaskedVB`'s orthonormalized active space, and deterministic under `THREADS=1`. (Note: non-orthogonal Chirgwin–Coulson weights on raw non-orthogonal atomic orbitals typically yield a somewhat smaller ionic fraction than orthogonal Löwdin weights because the overlap term $2 c_{\text{cov}} c_{\text{ion}} S$ is absorbed into the orthogonalized basis; this distinction is recorded explicitly alongside every entry.)

### 2.2 Breathing-Orbital Energy Estimator (Revised Prior to Final Run)

!!! note "Revision Note (Lesson §9)"
    An initial draft of this note proposed a weight-averaged diagonal-energy sum $\sum_k W(\mathbf{n}_k) (E^{\text{breath}}(\mathbf{n}_k) - E^{\text{common}}(\mathbf{n}_k))$. Pre-run validation on `EO DZ/DZP` revealed two well-known non-orthogonal VB pathologies in uncoupled diagonal estimates: (i) independent per-configuration minimization allows ionic configurations to collapse toward the lowest-energy closed-shell determinant (yielding an unphysical `-680 mHa` naive diagonal sum, `22x` larger than the total `30.95 mHa` remainder), and (ii) evaluating those independently relaxed endpoints directly at $\alpha = 1$ in a non-orthogonal CI damps off-diagonal resonance integrals via $\det(\mathbf{C}_i^{(K)T}\mathbf{S}\mathbf{C}_i^{(L)}) < 1$ (raising `EO DZ` by `+68.5 mHa`). The estimator below replaces the naive diagonal sum with a **strictly variational, overlap-collapse-free 1D non-orthogonal CI breathing scan** using the pre-existing `generalized_ci_energy` in `phatpsy/localized_vb.py`, locked before the 18-point measurement run.

To measure how much energy **L-BOVB** (structure-specific orbital breathing **within the same declared domain masks $M$**, preserving localization) recovers in the **identical basis and active space**:

1. **Top-$M$ determinant subspace and common-orbital secular energy $E_{\text{sub}}(0)$:** Select the top-$M$ determinants of $|\Psi_{\text{VB}}\rangle$ (in the within-mask Pipek–Mezey localized active basis $\tilde{\mathbf{C}}_a^{\text{VB}}$) ordered by descending $|C_I|^2$ until cumulative weight reaches $\ge 95\%$ (capped at $M_{\max} = 20$ determinants; exact $W_{\text{sampled}}$ recorded per entry). Evaluate their exact common-orbital secular energy $E_{\text{sub}}(0) = \text{generalized\_ci\_energy}(\text{dets}(0), \text{ints})$ using the pre-existing non-orthogonal Löwdin-cofactor solver in `phatpsy/localized_vb.py`.
2. **Per-configuration breathing endpoints within declared masks $M$:** For each unique spatial configuration $\mathbf{n}$ appearing in the top-$M$ determinants, hold its spin-coupled active RDMs $(\mathbf{D}_1^{(\mathbf{n})}, \mathbf{\Gamma}^{(\mathbf{n})})$ fixed and compute a structure-specific relaxed orbital endpoint $(\mathbf{X}_i^{(\mathbf{n})}, \mathbf{X}_a^{(\mathbf{n})})$ by minimizing $\langle \Psi_{\mathbf{n}}[\mathbf{X}] | \hat{H} | \Psi_{\mathbf{n}}[\mathbf{X}] \rangle$ within the **exact same declared domain masks $M$** (inactive orbitals free in $\mathcal{S}(M_k)$; active orbital $p$ free in $\mathcal{S}(M_{n_i+p}) \ominus_S \mathrm{span}\{\mathbf{X}_{a,q}^{(0)} : q \ne p,\; M_q = M_p\}$; L-BFGS-B, `maxiter=60`, `gtol=1e-5`, sign-aligned with $(\mathbf{X}_i^{(0)}, \mathbf{X}_a^{(0)})$).
3. **Variational non-orthogonal 1D breathing scan $E_{\text{sub}}(\alpha)$:** Interpolate every configuration's orbitals smoothly from common ($\alpha = 0$) to breathed ($\alpha = 1$) while preserving all declared masks:

    $$\mathbf{X}_i^{(\mathbf{n})}(\alpha) = (1 - \alpha)\mathbf{X}_i^{(0)} + \alpha \mathbf{X}_i^{(\mathbf{n})}, \qquad \mathbf{X}_a^{(\mathbf{n})}(\alpha) = (1 - \alpha)\mathbf{X}_a^{(0)} + \alpha \mathbf{X}_a^{(\mathbf{n})},$$

   orthonormalize via `_orthonormalize_spaces`, and evaluate the exact non-orthogonal secular energy $E_{\text{sub}}(\alpha) = \text{generalized\_ci\_energy}(\text{dets}(\alpha), \text{ints})$ on the coarse grid $\alpha \in \{0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0\}$ followed by bounded Brent refinement around the grid minimum (`xatol = 1e-3`). The **variational BOVB breathing energy** is

    $$\Delta E_{\text{BOVB}}^{\text{var}} = E_{\text{sub}}(\alpha^*) - E_{\text{sub}}(0) \le 0.$$

   Because `generalized_ci_energy` solves $\mathbf{H}(\alpha)\mathbf{c} = E\mathbf{S}(\alpha)\mathbf{c}$ exactly with the true non-orthogonal overlap matrix, $\Delta E_{\text{BOVB}}^{\text{var}}$ is strictly variational ($\le 0$), free of overlap-collapse double counting, and balances diagonal orbital relaxation against off-diagonal resonance damping automatically. (Note: because structure-specific breathing mixes virtual AOs inside the declared masks $M$, $\Delta E_{\text{BOVB}}^{\text{var}}$ includes both intra-domain `(B)` relaxation and dynamic radial/$\sigma$–$\pi$ breathing correlation outside the common active space; coverage fractions $f_{\text{breath}} = |\Delta E_{\text{BOVB}}^{\text{var}}| / |\Delta E_{\text{corr}}|$ are therefore interpreted alongside the `(B)` channel structure, not as a pure same-active-space subtraction.)
4. **Per-configuration `(B)` 1-RDM / `(A)` 2-RDM attribution closure:** At the variational optimum $\alpha^*$, `run_1rdm_decomposition` decomposes each configuration's common vs breathed ($\alpha^*$) energy into 1-RDM `(B)` and 2-RDM cumulant `(A)` parts, asserting exact closure $|\Delta E(\mathbf{n}; \alpha^*) - (\Delta E_{(B)} + \Delta E_{(A)})| < 10^{-10}\text{ Ha}$.
5. **Sign convention (matching the locked 207-entry dataset):** Signed `_ha` fields follow `E_final - E_initial <= 0.0` (`delta_e_breath_var_ha <= 0`, `delta_e_corr_ha <= 0`), while `_mha` and `_ev` magnitude fields store non-negative magnitudes (`|delta_e_breath_var_ha| * 1000 >= 0`), matching the locked remainder dataset's convention without re-signing it.

---

## §3 Active-Space Parity, Convergence, and Tooling

- **Tool entry point:** Extend `tools/measure_correlation_remainder.py` `--block` choices from `["a", "a-erratum", "b", "c", "d", "e"]` to `["a", "a-erratum", "b", "c", "d", "e", "bovb-leg"]`, backed by diagnostic helpers in `phatpsy/bovb_breathing_leg.py` reusing `phatpsy/correlation_remainder.py` (no solver or production VB changes).
- **Diagnostics output file:** `data/diagnostics/bovb_breathing_leg.json` (separate from the frozen 207-entry `data/diagnostics/correlation_remainder.json`, generated exclusively by `tools/measure_correlation_remainder.py --block bovb-leg` with `THREADS=1` pinned).
- **Per-entry JSON schema:**
  - Identity & provenance: `block` (`"bovb-leg"`), `source_block` (`"b"`, `"d"`, or `"e"`), `system`, `label` (`path_point` / `slab_system` / `system`), `basis`, `active_space`, `geometry_bohr` (verified exact match to locked entry, `geometry_max_diff_bohr <= 1e-12`).
  - Baseline parity & convergence: `e_vb_ha`, `e_casscf_ha`, `seed_casci_energy`, `orbital_relaxation_lowering_ha`, `vb_converged`, `vb_grad_norm_proj`, `reference_type`, `oracle_parity_ha` (or `engine_crosscheck_bound_ha`), `locked_e_vb_diff_ha`, `pm_invariance_diff_ha`.
  - Locked remainder reference: `delta_e_corr_ha`, `delta_e_corr_mha`, `delta_e_corr_ev`, `remainder_delta_1rdm_ha`, `remainder_delta_2rdm_ha`, `remainder_attribution_residual_mha`.
  - Ionic-structure weights: `weight_definition` (`"lowdin_within_mask_pm_orthonormal"`), `n_configs_total`, `weight_sum`, `w_covalent`, `w_ionic`, `weights_by_ionicity`, `top_structures` (per-structure occupation vector, ionicity $q$, weight $W$, common energy, breathed energy, $\Delta E^{\text{breath}}$, `(B)`/`(A)` split, closure residual, gradient norm, converged flag).
  - Breathing summary: `n_dets_sampled`, `n_configs_sampled`, `weight_sampled`, `e_sub_common_ha`, `e_sub_breath_ha`, `alpha_opt`, `delta_e_breath_var_ha`, `delta_e_breath_var_mha`, `delta_e_breath_var_ev`, `delta_e_breath_var_kcal_mol`, `breathing_curve_mha` (coarse $\alpha$ scan), `max_config_closure_residual_ha`, `coverage_fraction_var`, `coverage_fraction_1rdm_var`, `w_covalent_cc_breathed`, `w_ionic_cc_breathed`.
- **Convergence policy:** Baseline `MaskedVB` uses the existing `_recover_vb_convergence` path (`vb_converged=True`, `vb_grad_norm_proj <= 1e-6`). Any baseline entry that cannot reach `1e-6` is disclosed explicitly here and in the PR body as an upper bound with a named exception in `tests/test_bovb_breathing_leg.py`. Per-configuration endpoint searches use L-BFGS-B (`maxiter=60`, `gtol=1e-5`) to generate the breathing direction; the variational breathing energy $\Delta E_{\text{BOVB}}^{\text{var}}$ is obtained by exact non-orthogonal `generalized_ci_energy` diagonalization along $\alpha \in [0, 1]$ (`xatol=1e-3`).
- **Dedicated test module:** `tests/test_bovb_breathing_leg.py` validates the schema, geometry parity, oracle/engine parity, convergence, sum rules (`< 1e-10 Ha`), attribution agreement (`<= 1.0 mHa`), frozen-207 invariance, and exact recomputation of every headline number quoted in the assessment addendum.

---

## §4 What the Measurement Decides (Conditional Only)

This measurement tests whether **L-BOVB orbital breathing within the declared bond-local domains** recovers a decisive fraction of the `(B)`-dominated remainder across Blocks (b), (d), and (e), and whether ionic-structure weights track the remainder:

- **High coverage (e.g. $f_{\text{breath}} \gtrsim 50\%$ of $|\Delta E_{\text{corr}}|$ and narrowing the `EO -> TS1` barrier understatement toward the `< 2.0 kcal/mol` Stage 2 target):** Indicates that structure-specific orbital breathing within the declared domains captures the dominant part of the `(B)` remainder, supporting Stage 2 BOVB as scoped in `docs/development/dynamic-correlation-build-plan.md`.
- **Low coverage (e.g. $f_{\text{breath}} \ll 50\%$, or large unrecovered `(B)` remainder on spectator/inter-bond delocalization):** Indicates that the `(B)` remainder arises primarily from **inter-domain orbital delocalization** (spectator delocalization in Block (b), metal–adsorbate delocalization in Block (d), inter-bond $\pi$ hopping in Block (e)) rather than intra-domain breathing of ionic/covalent structures — meaning L-BOVB alone would not close the gap to Stage 2's proposed bars without relaxing domains or using the complementary tracks (Stage 3 pair-domain PT2 with relaxed domains, Stage 4 MC-PDFT, Stage 5 PPP).

**Governance:** The assessment addendum reports the measured numbers and states the conditional reading plainly. **Jack signs off on Stage 1 and decides whether and how Stage 2 proceeds.**
