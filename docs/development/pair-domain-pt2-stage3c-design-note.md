# Stage 3c Design Note: Iterative Masked Orbital Feedback (Level (iii)) for Pair-Domain PT2

**Status: Draft — Design Note for Jack's Approval (Stage 3c, contingent iterative orbital feedback). Base: master `60a369b` (Stage 3b PR #70 merged `f8853f8`, PR #71 merged `261cfdd`, PR #72 merged `60a369b`). Executes under `docs/development/dynamic-correlation-build-plan.md` (Stage 3) and extends `docs/development/pair-domain-pt2-design-note.md` (Stage 3a, PR #69, `a799b38`). Design only — zero implementation code, zero dataset regeneration.**

**Companion Records:**
- Dynamic-correlation build plan: `docs/development/dynamic-correlation-build-plan.md`
- Stage 3a pair-domain PT2 design note: `docs/development/pair-domain-pt2-design-note.md` (PR #69, `a799b38`)
- Stage 3b validation dataset: `data/diagnostics/pair_domain_pt2_validation.json` (PR #70, `f8853f8`, `THREADS=1`, read-only)
- Locked correlation-remainder datasets (read-only): `data/diagnostics/correlation_remainder.json` (`207` entries), `data/diagnostics/bovb_breathing_leg.json` (`18` entries), `data/diagnostics/mc_pdft_validation.json`

!!! note "Attribution Boundary"
    Jack's Dec 8, 2026 rulings (build order, C1 combination contract, Dyall $\hat{H}_0$ with zero silent shifts, `tier_1` default, frozen-spectator slab embedding, and Stage 3c gated on Stage 3b evidence) are cited as standing inputs. Every design proposal in §§1–9 below — iteration scheme, analytic gradient/Z-vector strategy, trust-region refinements, slab diagnostic remedy, oracle-parity fix, interpretability guardrails, and the §9 proposed defaults — is **this design note's proposal** for Jack's review and decision before any Stage 3c implementation PR opens.

---

## §0 Empirical Motivation from Stage 3b

All Stage 3b figures below are recomputed directly from `data/diagnostics/pair_domain_pt2_validation.json` (`THREADS=1`, PR #70, `f8853f8`):

1. **Unrelaxed PT2 narrows Block (b) `(B)` error via non-Brillouin singles, but does not close it:**
   - Block (b) $|\Delta E_{\text{PT2}}^{\text{loc}}|$ (`tier_1`): `EO` `8.12`/`12.50`, `TS1` `5.00`/`7.71`, `BIRAD` `5.85`/`8.30`, `TS2` `11.27`/`14.99`, `AA` `12.21`/`14.92 mHa` (`DZ`/`DZP`) — reduced `50%–67%` vs bare VB (`14.3–31.0 mHa`) via non-Brillouin singles (`-10.75` to `-25.27 mHa`).
   - `EO -> TS1` barrier gap (PT2_VB vs PT2_CAS): **`-1.958 kcal/mol` (`DZ`)** (crosses `< 2.0 kcal/mol`) and **`-3.006 kcal/mol` (`DZP`)** (down from `-7.130 kcal/mol` bare VB and `-7.065 kcal/mol` MC-PDFT, but still above `< 2.0 kcal/mol`).
2. **Masked orbital-gradient diagnostic shows large, well-behaved 1-step relaxation on molecular systems:**
   - `EO` (`DZ`/`DZP`): $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 0.2724 / 0.3000\text{ Ha}$, ratio $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|/\|\mathbf{g}_{\text{VB}}^{\mathcal{M}}\| = 1.35\times 10^5 / 1.00\times 10^5$, 1-step trust-region shift $\Delta E_{\text{1-step}} = -28.0242 / -27.0925\text{ mHa}$ (`safeguard=False`).
   - `TS1` (`DZ`/`DZP`): $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 0.2472 / 0.2740\text{ Ha}$, ratio $1.19\times 10^5 / 1.16\times 10^5$, $\Delta E_{\text{1-step}} = -24.0411 / -23.8366\text{ mHa}$ (`safeguard=False`).
   - `butadiene` (`DZ`): $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 0.2128\text{ Ha}$, ratio $1.05\times 10^5$, $\Delta E_{\text{1-step}} = -25.4917\text{ mHa}$ (`safeguard=False`).
   - Single-step barrier shift on `EO -> TS1`: **`+3.983 mHa` (`+2.500 kcal/mol`, `DZ`)** and **`+3.256 mHa` (`+2.043 kcal/mol`, `DZP`)** — moving in the right direction and right magnitude to close the residual `-3.006 kcal/mol` `DZP` gap.
3. **Three Stage 3b gaps that Stage 3c must resolve before feedback is trustworthy:**
   - **Slab safeguard failure:** `NO_mol_tilted_S3` (`SZ`) reported `8/115` directions, $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 611.10\text{ Ha}$, `min_denom = 0.001023 Ha`, `max_amp = 0.8589`, `safeguard_triggered = True`, $\Delta E_{\text{1-step}} = 0.0\text{ mHa}$ (root cause diagnosed in §4).
   - **Oracle-parity miss:** `H2O` (`1.60e-8`), `N2` (`1.55e-8`), and `CO` (`1.38e-7 Ha`) exceeded the `<= 1.0e-8 Ha` gate (root cause diagnosed in §5).
   - **Slab wall time & Nesbet rank ordering:** Single-threaded pure-NumPy `CAS(11,11)` wall time is `89.4–104.3 s` (vs `<= 30 s` target), and relaxed-slab Nesbet Spearman $\rho = 0.786–0.868$ (vs `>= 0.90` target).

---

## §1 Concrete Three-Level Iteration Scheme

Stage 3c promotes the Stage 3a §5.1 three-level nesting from a 1-step probe to a deterministic, opt-in iterative macro-micro optimization of the total energy functional:

$$E_{\text{OO-PT2}}(\mathbf{x}, \mathbf{c}, \mathbf{t}) = E_{\text{CAS}}(\mathbf{x}, \mathbf{c}) + \Delta E^{\text{PT2}}(\mathbf{x}, \mathbf{c}, \mathbf{t})$$

subject to the **exact same orbital domain masks** $\mathcal{M} = \{M_p\}$ as `MaskedVB`, where $\mathbf{x}$ packs the non-zero AO coefficients on each mask $M_p$.

### 1.1 Update Order (Per Macro-Iteration $k = 0, 1, \dots, K_{\max} - 1$)

1. **Initialization ($k = 0$):** Start from the converged `MaskedVB` solution $\mathbf{x}^{(0)} = \mathbf{x}_{\text{VB}}^*$ (or `prev_oo_pt2_x` when warm-starting along a reaction path scan). Record $\mathbf{x}_{\text{VB}}^*$ as the permanent reference anchor for all §6 drift metrics.
2. **Level (i) — Reference CI & Fock Update:** At fixed orbitals $\mathbf{x}^{(k)}$, build $(\mathbf{C}_i^{(k)}, \mathbf{C}_a^{(k)})$ via `MaskedVB.spaces()` + Löwdin orthonormalization, solve the active-space CI ground state $\mathbf{c}^{(k)}$ (using state-overlap root tracking against $\mathbf{c}^{(k-1)}$, §3.4), and construct the generalized Fock matrix $\mathbf{F}_{\text{gen}}^{(k)}$ and chemical PAO virtual domains $\mathcal{D}_{IJ}^{(k)}$.
3. **Level (ii) — Hylleraas Pair Amplitudes:** Solve the uncoupled strongly-contracted (SC) Hylleraas pair equations across all 8 FOIS classes at fixed $(\mathbf{x}^{(k)}, \mathbf{c}^{(k)})$ to obtain $\mathbf{t}^{(k)}$ and $\Delta E^{\text{PT2}}(\mathbf{x}^{(k)}, \mathbf{c}^{(k)}, \mathbf{t}^{(k)})$. Because SC-NEVPT2 is diagonal in each contracted perturber norm, Level (ii) is exact in one pass (Hylleraas residual $\le 10^{-15}$).
4. **Level (iii) — Masked Orbital-Feedback Step:** Compute the projected horizontal tangent gradient $\mathbf{g}_{\text{tot}}^{\mathcal{M},(k)} = \mathcal{P}_{\mathcal{M}}(\nabla_{\mathbf{x}} E_{\text{CAS}} + \nabla_{\mathbf{x}} \Delta E^{\text{PT2}})$ (via §2), apply diagonal preconditioning + Riemannian trust-region step $\Delta \boldsymbol{\xi}^{(k)}$ (§3.2), retract onto the masked unit-sphere manifold $\mathbf{u}_p^{(k+1)} = (\mathbf{u}_p^{(k)} + \Delta \mathbf{u}_p^{(k)}) / \|\mathbf{u}_p^{(k)} + \Delta \mathbf{u}_p^{(k)}\|_S$, and evaluate the trial point through all §3 safeguards (energy decrease, denominator floor, amplitude ceiling, CI overlap, and §6 drift guard). Reject and shrink the trust radius if any safeguard fails.

### 1.2 Frozen vs Relaxed Degrees of Freedom

| Degree of Freedom | Status in Stage 3c | Rationale |
| :--- | :--- | :--- |
| **Domain masks $\mathcal{M} = \{M_p\}$** | **Strictly frozen** | Hard guardrail preserving atom/bond localization and zero mask leakage (§6). |
| **Embedded spectators (`exact_backprojected`)** | **Strictly frozen** | Preserves frozen-environment embedding and exact `0.0000 mHa` nulls on `Ni_bulk`/`Ni_slab`. |
| **Core orbitals (frozen-core decks)** | **Frozen** (or relaxed only within atomic core mask when all-electron) | Prevents unphysical core-valence mixing. |
| **Active & inactive orbitals within $\mathcal{M}$** | **Relaxed** (projected onto horizontal tangent space $T_{\mathbf{x}}\mathcal{M}$) | Captures intra-mask `(B)` polarization and active/inactive response to dynamic correlation. |
| **Active CI coefficients $\mathbf{c}$** | **Re-solved at each macro-step** | Keeps the reference state consistent with relaxed orbitals; avoids first-order CI-response drift. |
| **PAO domain membership (`fixed_path` mode)** | **Frozen across macro-iterations and path points** | Guarantees $C^\infty$ smoothness of $\Delta E^{\text{PT2}}(\mathbf{x})$ during orbital optimization. |

### 1.3 Convergence Criteria & Explicit Recorded Parameters

All iteration controls are explicit `ControlConfig` fields (defaults off; recorded in provenance JSON):

- `pt2_orbital_feedback: bool = False` (strictly opt-in; Stage 3b unrelaxed path bit-identical when `False`).
- `pt2_opt_max_iter: int = 25` (hard macro-iteration ceiling).
- `pt2_opt_etol: float = 1.0e-6` Ha (`|E_tot^{(k)} - E_tot^{(k-1)}| <= pt2_opt_etol`).
- `pt2_opt_gtol: float = 1.0e-4` Ha (`||g_tot^M||_inf <= pt2_opt_gtol`; note that PT2 orbital optimization typically converges cleanly to `1e-4` in gradient when `|ΔE| < 1e-6 Ha`).
- `pt2_opt_ttol: float = 1.0e-4` (`max |t^{(k)} - t^{(k-1)}| <= pt2_opt_ttol`).
- **Warm-start along paths:** `run_localized_vb` accepts an optional `prev_oo_pt2_x` seed vector (matching `prev_vb_orbs` from Stage 1) so adjacent geometries along `EO -> TS1 -> BIRAD -> TS2 -> AA` stay in the same orbital basin.

---

## §2 Gradient Machinery, Cost Model, and Zero-PySCF Discipline

### 2.1 Why Stage 3b's Finite-Difference Gradient Cannot Scale to Stage 3c

In Stage 3b (`phatpsy/pair_domain_pt2.py:1787–1802`), the diagnostic gradient evaluated $2 N_{\text{dir}}$ full PT2 calls by central finite difference:
- `EO DZP` ($N_{\text{dir}} = 319$): `638` PT2 evaluations per gradient step.
- `NO_mol_tilted_S3` (`SZ`, $N_{\text{dir}} = 115$, `~95 s` per eval): `230` evals $\approx 6.1$ hours for **one** macro-step!

Iterative Level (iii) feedback therefore requires an **analytic (or explicitly bounded semi-analytic) gradient** plus acceleration of the `CAS(11,11)` PT2 kernel.

### 2.2 Exact Analytic OO-PT2 Gradient Structure (Lagrangian Formulation)

Define the unconstrained PT2 Lagrangian $\mathcal{L}(\mathbf{x}, \mathbf{c}, \mathbf{t}, \mathbf{z}_c)$:

$$\mathcal{L} = E_{\text{CAS}}(\mathbf{x}, \mathbf{c}) + \Delta E^{\text{PT2}}(\mathbf{x}, \mathbf{c}, \mathbf{t}) + \mathbf{z}_c^\top \frac{\partial E_{\text{CAS}}}{\partial \mathbf{c}}$$

Because $\Delta E^{\text{PT2}}$ is stationary with respect to the Hylleraas amplitudes $\mathbf{t}$ ($\partial \Delta E^{\text{PT2}} / \partial \mathbf{t} = 0$, verified to $\le 2.78\times 10^{-17}$ in Stage 3b), **no amplitude-response equations are needed**. The total orbital gradient splits into two exact pieces:

1. **Direct orbital derivative** $\partial \Delta E^{\text{PT2}} / \partial \mathbf{x}$ at fixed $\mathbf{c}$:
   - Requires the **unrelaxed PT2 1-RDM** $\mathbf{D}^{(2)}$ (inactive-inactive, active-active, virtual-virtual blocks) and **effective PT2 2-RDM** $\boldsymbol{\Gamma}^{(2)}$ contracted with AO ERIs (built on-the-fly per pair $(I, J)$ without storing full 4-index virtual tensors).
   - For the active-space Koopmans denominators ($V^{(-1)}, V^{(+1)}, V^{(-1')}, V^{(+1')}, V^{(0')}$), differentiating $K_l = \langle \Psi_0 | \hat{V}_l^\dagger (\hat{H}_{\text{act}} - E_{\text{act}}) \hat{V}_l | \Psi_0 \rangle$ with respect to $h_{\text{act}}$ and $g_{\text{act}}$ requires the **active 3-RDM** $\gamma^{(3)}$ and **4-RDM contracted with $g_{\text{act}}$** — which are already formed implicitly by applying `eng.apply_h_act` to the intermediate states $\phi = \hat{V}_l |\Psi_0\rangle$ (zero explicit $O(N_a^8)$ 4-RDM tensor allocation!).
2. **CI-response (Z-vector) term** $\mathbf{z}_c^\top (\partial^2 E_{\text{CAS}} / \partial \mathbf{c}\,\partial \mathbf{x})$:
   - Solves one linear system $(\mathbf{H}_{\text{act}} - E_{\text{act}}\mathbf{I})\mathbf{z}_c = -\mathcal{Q}_0 (\partial \Delta E^{\text{PT2}} / \partial \mathbf{c})$ in the active CI space via conjugate gradient / Davidson using `eng.apply_h_act`, then contracts the transition 1-/2-RDM $\langle \mathbf{z}_c | \hat{E}_{tu} | \mathbf{c} \rangle$ with the same AO integral gradient machinery as `cas_energy_and_gradient`.

### 2.3 Cost Model & Memory Bounds at `CAS(11,11)` (`NO_mol_tilted_S3`)

| Component | Scaling | `CAS(11,11)` Size (`n_a=11`, `n_i=30`, `n_v=14`, `ndet=213,444`) | Memory Bound |
| :--- | :---: | :---: | :---: |
| Active CI vector $\mathbf{c}, \mathbf{z}_c$ | $O(N_{\text{det}})$ | `213,444` floats | `1.7 MB` per vector |
| Active 1-RDM / 2-RDM | $O(N_a^2), O(N_a^4)$ | `121`, `14,641` floats | `< 0.2 MB` |
| Active 3-RDM (exact) | $O(N_a^6)$ | `1.77e6` floats | `14.2 MB` |
| Explicit 4-RDM (**NEVER allocated**) | $O(N_a^8)$ | `2.14e8` floats | **Eliminated** via $\hat{H}_{\text{act}}\phi$ contraction |
| On-the-fly pair $\mathbf{D}^{(2)}, \boldsymbol{\Gamma}^{(2)}$ | $O(N_{\text{pair}} N_{\text{dom}}^2 N_a^2)$ | `5` pairs, `N_dom <= 14` | `< 5 MB` |
| **Wall time bottleneck (Stage 3b)** | Pure-NumPy Python loops in `_ActiveSpaceEngine.apply_h_act` | `89.4–104.3 s` single-threaded | — |

**Closing the `89–104 s` vs `<= 30 s` slab wall-time gap:** In Stage 3b, `92%` of the `95 s` wall time on `NO_mol_tilted_S3` is spent inside pure-Python/NumPy string-excitation loops in `_ActiveSpaceEngine.apply_h_act` and `apply_e_tu` (`phatpsy/pair_domain_pt2.py:210–390`). Moving the inner determinant-coupling kernel (`apply_h_act` and `apply_e_tu`) to a vectorized Fortran 2018 helper in `src/` (exposed via the existing Cython/f2py extension, with pure-NumPy fallback) delivers an estimated `10–20×` speedup (`~5–10 s` per `CAS(11,11)` PT2 evaluation, bringing `NO_mol_tilted_S3` well below the `<= 30 s` target while preserving **zero PySCF imports** in the production path).

### 2.4 Explicit Approximation Policy (No Silent Approximations)

- **Proposed default (`pt2_grad_mode: "analytic_full"`):** Exact analytic orbital gradient of $E_{\text{CAS}} + \Delta E^{\text{PT2}}$ including the active CI Z-vector $\mathbf{z}_c$ and exact SC Koopmans derivative for `ndet <= 10,000` (all molecular blocks (a), (b), (c), (e) and `CAS(8,6)` slabs).
- **Large-CAS option (`CAS(11,11)`, `ndet = 213,444`):** In Stage 3b, `large_cas_fast_koopmans=True` (`phatpsy/pair_domain_pt2.py:1688`) set $K_l / N_l \to 0$ on `V_m1p`, `V_p1p`, and `V_0p` to keep `CAS(11,11)` tractable in pure NumPy. In Stage 3c, once `apply_h_act` is Fortran-accelerated, we test **exact Koopmans** on `NO_mol_tilted_S3` and measure the exact error of `large_cas_fast_koopmans` (in mHa and in Nesbet Spearman $\rho$). If `large_cas_fast_koopmans` is retained as an opt-in fast mode, its name and measured error on `NO_mol_tilted_S3` are recorded explicitly in provenance — never applied silently.
- **Zero-PySCF production path:** Both `phatpsy/pair_domain_pt2.py` and the new analytic gradient / Z-vector / Fortran helper remain 100% PySCF-free (AST-guarded). Any finite-difference gradient check lives strictly in `tests/`.

---

## §3 Stability Safeguards Against OO-PT2 Failure Modes

Second-order perturbation theory is **not variationally bounded below** with respect to orbital rotations: rotating orbitals to shrink a Dyall denominator $\Delta_l \to 0^+$ can drive $\Delta E^{\text{PT2}} \to -\infty$ (variational collapse / pseudo-intruder). Stage 3c enforces five explicit, recorded safeguards:

### 3.1 Dyall $\hat{H}_0$ and Zero-Shift Default + Explicit Denominator Floor Policy

- **Zero silent shifts:** `pt2_level_shift: float = 0.0` remains the default (Jack's Dec 8 ruling). No IPEA shift, no hidden imaginary shift.
- **Explicit denominator floor guard (`pt2_denom_min: float = 0.05` Ha):** Rather than silently adding a shift to denominators, any trial orbital step $\mathbf{x}^{(k+1)}$ whose minimum Dyall denominator across all 8 classes falls below `pt2_denom_min` (`0.05 Ha`) is **rejected by the trust-region step filter** (and the trust radius is halved). Only if the user explicitly sets `pt2_level_shift > 0.0` is a real shift applied, and it is recorded in provenance.

### 3.2 Mask Tangent Projector & Riemannian Trust Region

- **Exact horizontal tangent projector $\mathcal{P}_{\mathcal{M}}$:** Every gradient and step lives strictly in `MaskedVB.horizontal_tangent_space(x)` (`phatpsy/localized_vb.py:1650`), eliminating gauge directions (intra-inactive, intra-active, and normalization redundancies) and guaranteeing **zero amplitude outside $\mathcal{M}$** by construction.
- **Confirmed & refined Riemannian trust-region parameters (from Stage 3a §5.2):**
  - Initial trust radius `pt2_trust_radius: float = 0.10` rad (confirmed — accepted on 5/5 molecular diagnostics in Stage 3b with smooth `ΔE_1step = -24` to `-28 mHa`), adaptive on `[1.0e-4, 0.20]` via the standard Fletcher ratio $\rho_k = (E^{(k+1)} - E^{(k)}) / q_k(\Delta \boldsymbol{\xi}^{(k)})$: shrink $\times 0.5$ if $\rho_k < 0.25$ or safeguard fails; expand $\times 1.5$ (capped at `0.20`) if $\rho_k > 0.75$ and step hits the boundary.
  - Minimum denominator guard `pt2_denom_min: float = 0.05` Ha (confirmed).
  - Maximum single amplitude ceiling `pt2_t_max: float = 0.25` (confirmed — all Stage 3b converged points have `max_amp <= 0.074`).
  - **Diagonal Hessian preconditioning:** Scale the tangent step by the positive-definite diagonal of the CAS orbital Hessian (floored at `0.10 Ha`) so stiff core/metal-d directions and soft valence directions advance on commensurate scales without manual tuning.

### 3.3 Anti-Collapse (Unboundedness) Guard

Because OO-PT2 can lower $E_{\text{CAS}} + \Delta E^{\text{PT2}}$ while destabilizing the reference $E_{\text{CAS}}$ excessively, Stage 3c enforces a **reference-energy penalty ceiling** (`pt2_max_ref_rise_ha: float = 0.05` Ha = `50 mHa`, explicit recorded parameter):
- If a trial step increases $E_{\text{CAS}}(\mathbf{x}^{(k+1)}) - E_{\text{CAS}}(\mathbf{x}_{\text{VB}}^*)$ above `pt2_max_ref_rise_ha` while $|\Delta E^{\text{PT2}}|$ grows disproportionately, the step is rejected and feedback halts with `stop_reason = "ref_rise_guard"`.
- In addition, if `max_amp > pt2_t_max` or `min_denom < pt2_denom_min` persists down to `r_trust < 1.0e-4`, feedback terminates cleanly at the last accepted safe iterate (never returning a collapsed energy).

### 3.4 Root-Flipping & Basin-Jump Safeguards

- **CI state-overlap tracking:** At each macro-step $k$, verify $|\langle \mathbf{c}^{(k)} | \mathbf{c}^{(k-1)} \rangle| \ge 0.70$ (after orbital-overlap phase alignment). If overlap drops below `0.70`, halve the trust radius and retry; if it persists, halt with `stop_reason = "root_flip_guard"`.
- **Stationarity ratio logging:** Log $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 / \max(\|\mathbf{g}_{\text{VB}}^{\mathcal{M}}\|_2, 10^{-12})$ and $\|\mathbf{g}_{\text{tot}}^{\mathcal{M}}\|_\infty$ at every macro-iteration.

---

## §4 Root Cause & Fix Design for the Stage 3b Slab Safeguard Failure

### 4.1 Verified Root Cause (from Stage 3b Code & `pair_domain_pt2_validation.json`)

The `NO_mol_tilted_S3` (`SZ`) safeguard failure in Stage 3b (`||g_PT2^M||_2 = 611.10 Ha`, `stationarity_ratio = 6.11e+14`, `min_denom = 0.001023 Ha`, `max_amp = 0.8589`, `8/115` dirs, `ΔE_1step = 0.0 mHa`, `safeguard_triggered = True`) was **NOT** an intrinsic instability of Dyall PT2 on the embedded Ni(100) slab. Inspecting `data/diagnostics/pair_domain_pt2_validation.json`, `tools/validate_pair_domain_pt2.py:684–704`, and `tools/validate_mc_pdft.py:328–340` proves three concrete bugs in the Stage 3b slab diagnostic harness:

1. **Mask-truncation corruption of post-orthogonalized orbitals (`+4.350 Ha` energy jump):**
   - In `block_d`, `_solve_block_d_embedded` (`tools/validate_mc_pdft.py:280`) converged `NO_mol_tilted_S3` to `e_vb_ha = -19627.7297 Ha`, where `evaluate_pair_domain_pt2` gave a completely healthy `e_pt2_corr_ha = -46.71 mHa`, **`min_denom = 0.4236 Ha`** (8.5× above `0.05`), and **`max_amp = 0.0563`** (4.4× below `0.25`).
   - However, `tools/validate_pair_domain_pt2.py:692–695` did **not** pass the converged raw masked parameter vector `x_opt` from `MaskedVB.optimize`. Instead, it extracted the **Löwdin-orthonormalized** matrices `vb_s_d["Ci"]` and `vb_s_d["Ca"]` (which carry non-zero inter-atom orthogonalization tails outside their masks) and passed them into `vb_md.pack(orbs_d)`. `MaskedVB.pack()` truncated every orbital to its mask `m_vb_d[p]`, discarding those orthogonalization tails. Re-orthogonalizing the truncated columns inside `_orth_spaces` (`phatpsy/pair_domain_pt2.py:1728–1743`) corrupted the reference energy by **`+4.350 Ha`** (`-19623.3797` vs `-19627.7297 Ha`) and inflated `e_pt2_0_ha` 8.15× (`-380.83` vs `-46.71 mHa`).
2. **Near-degenerate denominator collapse at the corrupted reference:**
   - At that `+4.350 Ha` corrupted state, active/virtual Fock eigenvalues collapsed to `min_denom = 0.001023 Ha` (414× smaller than `0.4236 Ha`) and `max_amp = 0.8589` (3.4× above `0.25`). Central finite differences (`fd_step = 1e-4`) across a `1e-3 Ha` denominator produced $O(\Delta^{-2}) \sim 10^2\text{–}10^3\text{ Ha}$ derivatives (`||g_PT2^M||_2 = 611.10 Ha`, `||g_PT2^M||_inf = 519.59 Ha`). All four backtracking steps failed `denom_ok` and `amp_ok`, so the safeguard rightly rejected every step.
3. **Mismatched mask layout + `max_dirs = 8` cap (`8/115` directions):**
   - `_solve_block_d_embedded` (`tools/validate_mc_pdft.py:337–340`) used the active-only `specs_910` (`include_cores=False`) mask layout, whereas `tools/validate_pair_domain_pt2.py:688` rebuilt `vb_md` from `vb_specs_d` and packed `[Ci..., Ca...]` sequentially — producing `grad_vb_norm_l2 = 0.0` (which yielded `stationarity_ratio = 611.10 / max(0.0, 1e-12) = 6.11e+14`).
   - Finally, `tools/validate_pair_domain_pt2.py:703` explicitly passed `max_dirs=8` to bound finite-difference wall time (`20` evals already took `3082.6 s`!).

### 4.2 Remedy Design & Proof-of-Fix Validation Test

1. **Preserve the exact `(vb_model, x_opt)` handle:** `_solve_block_d_embedded` (and `run_localized_vb`) must return the exact `MaskedVB` instance and converged raw masked vector `x_opt` — never reconstruct `x_opt` by re-packing post-orthogonalized `Ci`/`Ca`. Add an entry assertion `abs(e_vb_0_ha - e_vb_converged_ha) <= 1.0e-10` in the orbital-feedback driver so mask-truncation corruption is impossible.
2. **Analytic gradient + Fortran `apply_h_act` eliminates `max_dirs = 8`:** All `115/115` horizontal tangent directions on `NO_mol_tilted_S3` are evaluated simultaneously in one analytic pass (zero direction truncation).
3. **Diagonal CAS-Hessian preconditioning + adaptive trust radius (§3.2):** Handles any genuine stiffness disparity between Ni `3d` and NO $\pi^*$ tangent directions cleanly.
4. **Proof-of-fix test (Stage 3c gate):** Assert on `NO_mol_tilted_S3` (`SZ`) that at $k = 0$: (a) `abs(e_vb_0_ha - (-19627.72966325)) <= 1.0e-6`, (b) `n_horiz_dirs == n_horiz_dirs_total` (`115/115`), (c) `min_denom_0_ha >= 0.30` and `max_amp_0 <= 0.15`, (d) `||g_PT2^M||_2` is finite and $O(10^{-1}\text{–}10^{0}\text{ Ha})$ (not $10^2$), and (e) at least one trust-region feedback step is accepted (`safeguard_triggered == False`, $\Delta E_{\text{1-step}} < 0$).

---

## §5 Root Cause & Resolution of the Stage 3b Oracle-Parity Miss

In Stage 3b, `tier_full` vs test-only PySCF `mrpt.NEVPT` (`6-31G`) achieved `1.42e-10` (`H2`), `7.61e-11` (`LiH`), and `2.24e-14 Ha` (`HF`), but missed the `<= 1.0e-8 Ha` gate on `H2O` (`1.60e-8`), `N2` (`1.55e-8`), and `CO` (`1.38e-7 Ha`). Direct subspace-by-subspace diagnostics on the Stage 3b code prove **zero method difference** — the miss comes from two numerical CI-convergence causes:

1. **PySCF `CASSCF` CI-vector residual (all three molecules):** `tools/validate_pair_domain_pt2.py` passed PySCF `mcscf.CASSCF` (`conv_tol = 1e-10`) directly to `mrpt.NEVPT(mc)`. Because $E_{\text{CAS}}$ is variational, $E_{\text{CAS}}$ converges to $O(\|\delta \mathbf{c}\|^2) \approx 1.8\times 10^{-13}\text{ Ha}$ while `mc.ci` retains a vector residual $\|\mathbf{c}_{\text{PySCF}} - \mathbf{c}_{\text{exact}}\|_\infty \approx 1.54\times 10^{-7}$ (verified directly on `H2O`). Because SC-NEVPT2 is **not variational in $\mathbf{c}_0$**, that $O(10^{-7})$ CI error shifts $\mathbf{D}_{\text{act}}$, $\mathbf{F}_{\text{gen}}$, and all 8 SC-NEVPT2 subspaces linearly by $O(10^{-8}\text{–}10^{-7})\text{ Ha}$. Re-solving the fixed-orbital `CASCI` in PySCF at `fcisolver.conv_tol = 1e-14` immediately drops `H2O` from `1.60e-8` to **`1.28e-14 Ha`** and `CO` from `1.38e-7` to **`1.98e-09 Ha`**.
2. **Davidson 2-vector restart on `ndet = 400` (`N2`):** `_ActiveSpaceEngine.solve_ground_state` (`phatpsy/pair_domain_pt2.py:437, 485–490`) uses exact `eigh` only for `ndet <= 256` and collapses the Davidson subspace to 2 vectors whenever `m >= 35` (`max_iter = 80`). On `N2` (`CAS(6,6)`, `ndet = 400`), that aggressive restart stalls before `rnorm < 1e-11`, leaving a `5.54e-08 Ha` residual even against `1e-14` `CASCI`.

**Resolution for Stage 3c:** **Keep the `<= 1.0e-8 Ha` oracle-parity gate unchanged (do not loosen it).** In Stage 3c:
1. Raise the exact-`eigh` threshold in `_ActiveSpaceEngine.solve_ground_state` from `256` to `1024` (covering `CAS(6,6)` `ndet = 400` exactly in `< 5 ms`) and retain the top-6 Ritz vectors on Davidson restart with `tol = 1.0e-12`, `max_iter = 150` for larger spaces.
2. Tighten the test/validation oracle harness to run `CASCI` (`fcisolver.conv_tol = 1e-14`) on the converged CASSCF orbitals before invoking test-only `mrpt.NEVPT`.

---

## §6 Interpretability Guardrails

Under Jack's governing criteria (localization, interpretability, scalability, extended-system applicability — Dec 4 ruling), orbital relaxation must **never** silently destroy the localized valence-bond picture:

1. **Zero mask leakage (hard invariant):** Because every update is projected onto `MaskedVB.horizontal_tangent_space(x)` and retracted within $\mathcal{M}$, orbital amplitude outside each domain mask $M_p$ is **identically `0.0`** at every macro-iteration.
2. **Recorded per-run drift metrics (anchored to converged bare `MaskedVB` $\mathbf{x}_{\text{VB}}^*$):**
   - **Maximum orbital rotation angle** $\theta_{\max} = \max_p \arccos(|\langle \phi_p^{(k)} | \phi_p^{(0)} \rangle_S|)$ (radians) and **RMS rotation angle** $\theta_{\text{rms}}$ across active and inactive orbitals.
   - **Löwdin/Mulliken gross atomic population drift** $\Delta q_{\max} = \max_A |q_A^{(k)} - q_A^{(0)}|$ (electrons).
   - **Dominant pair-label stability:** Jaccard overlap of the top-3 pairs by $|\Delta\varepsilon_{IJ}^{\text{PT2}}|$ before vs after orbital feedback, plus per-pair $\Delta\varepsilon_{IJ}^{\text{PT2}}$ tables reported side by side at $k = 0$ (unrelaxed) and $k = k^*$ (relaxed).
3. **Stop-feedback guardrail:** If $\theta_{\max} > \theta_{\text{guard}}$ (proposed explicit parameter `pt2_max_orb_rotation_rad: float = 0.50` rad $\approx 28.6^\circ$, or user-overridable), feedback stops and logs `stop_reason = "interpretability_rotation_guard"` so the user is explicitly notified if PT2 attempts to qualitatively re-hybridize a localized bond into a delocalized MO.

---

## §7 Combination Contract & Parallel OO-MC-PDFT Interaction

- **C1 contract unchanged:** Pair-domain PT2 (with or without `pt2_orbital_feedback`) and MC-PDFT remain **distinct opt-in alternatives, never summed**. Enabling both continues to raise `ValueError` / HTTP `400` `C1_COMBINATION_CONFLICT`.
- **Interaction with parallel OO-MC-PDFT (named by Jack Dec 8 evening):**
  - **Shared infrastructure (reusable, decoupled):** Both Stage 3c OO-PT2 and any future OO-MC-PDFT optimize an energy functional on the **same masked Riemannian manifold** (`MaskedVB.horizontal_tangent_space`, unit-sphere retraction, Fletcher trust-region loop, CI root-overlap tracking, and §6 drift metrics). Factoring the generic masked Riemannian trust-region optimizer into a small internal helper (e.g., `phatpsy/masked_trust_region.py`) avoids duplicating optimization boilerplate without coupling the PT2 and MC-PDFT energy/gradient evaluators.
  - **Shared validation matrix:** Both methods are evaluated on the exact same frozen geometries and compared on the exact same reassessment table (Block (a) null, `EO -> TS1` barrier gap vs `< 2.0 kcal/mol`, Block (d) slab nulls & per-pair/spatial diagnostics, Block (e) $\pi$ delocalization) so Jack can compare them apples-to-apples.

---

## §8 Stage 3c Validation Matrix & Reassessment Deliverable

Stage 3c writes a new machine-readable dataset (`data/diagnostics/pair_domain_pt2_stage3c_validation.json`, `THREADS=1`) leaving all four frozen datasets (`correlation_remainder.json`, `bovb_breathing_leg.json`, `mc_pdft_validation.json`, `pair_domain_pt2_validation.json`) strictly untouched. **Column A** and **Column B** are always reported separately:

| Validation Item | Scope | Quantitative Gate |
| :--- | :--- | :--- |
| **1. Analytic Gradient & Oracle Parity** | `H2`, `LiH`, `HF`, `H2O`, `N2`, `CO` (`6-31G`) + `EO`/`TS1` (`DZ`) | Analytic vs central-FD gradient agreement `<= 1.0e-7 Ha` on all horizontal tangent directions; `tier_full` vs tight-`CASCI` PySCF `NEVPT2` `<= 1.0e-8 Ha` on **6/6** molecules (including `H2O`, `N2`, `CO`). |
| **2. Block (a) Null & Dissociation** | All 56 Block (a) entries (`DZ`/`DZP`) | Column A $\lvert\Delta E_{\text{OO-PT2}}^{\text{loc}}\rvert < 1.5936\text{ mHa}$ (no regression from `0.1861 mHa`); Column B $D_e$ reported vs `phatpsy/benchmarks.py`; zero intruder spikes. |
| **3. Block (b) `EO -> AA` & Smooth-PES** | 10 path points (`DZ`/`DZP`) + 5-point `EO -> TS1` scan (`DZ`) | Column A `EO -> TS1` barrier gap reported vs `< 2.0 kcal/mol` on **both `DZ` and `DZP`**; Column B barrier vs expt/CCSD(T) (`~55–57 kcal/mol`); smooth-PES continuity under iterative feedback (both `fixed_path` and `tapered`, warm-started, zero basin jumps). |
| **4. Block (c) Weak Pairs** | 7 weak pairs (`short_range` + `long_range` `R = 10 Bohr`) | Nonpolar long-range size consistency `<= 0.05 mHa`; inter-pair dispersion `<= 0.05 mHa` on all 7 dimers. |
| **5. Block (d) `NO/Ni(100)` Slab** | All 7 slab entries (`SZ`, `CAS(11,11)`/`CAS(8,6)`) | Exact `0.0000 mHa` nulls on `Ni_bulk`/`Ni_slab`; §4.2 proof-of-fix on `NO_mol_tilted_S3` (`115/115` dirs, `safeguard_triggered=False`, $\Delta E_{\text{1-step}} < 0$); full per-pair tables; Nesbet Spearman $\rho$ (including exact vs `large_cas_fast_koopmans` comparison); single-threaded wall time vs `<= 30 s` target. |
| **6. Block (e) Conjugated $\pi$** | `butadiene`, `benzene` (`DZ`/`DZP`) | Column A $\lvert\Delta E_{\text{OO-PT2}}^{\text{loc}}\rvert$ reported honestly alongside unrelaxed Stage 3b (`46.95/79.03` and `33.87/52.14 mHa`) and §6 drift metrics ($\theta_{\max}$, $\Delta q_{\max}$). |
| **7. Defaults-Off & Determinism** | Full suite (`THREADS=1`, macOS Accelerate + Linux OpenBLAS) | `pt2_orbital_feedback=False` bit-identical to Stage 3b; `pt2_method=None` bit-identical to baseline `MaskedVB`; macOS/Linux parity `<= 1.0e-9 Ha`. |

**Reassessment Deliverable:** Stage 3c delivers a single comparison table placing **bare VB**, **Stage 2b MC-PDFT**, **Stage 3b unrelaxed PT2**, and **Stage 3c OO-PT2** side by side across items (i)–(vi) (Block (a) null + $D_e$, Block (b) Column A/B `EO -> TS1` barrier + smooth-PES, Block (d) slab nulls/per-pair/Spearman/wall time, Block (e) $\pi$ remainder, and §6 interpretability drift) so Jack can decide whether Stage 3c closes the gap, whether OO-MC-PDFT should proceed in parallel, or whether Stage 4 (SD-BOVB) / Stage 5 (PPP) is needed.

---

## §9 Decisions Required from Jack Before Stage 3c Implementation

| # | Decision | Proposed Default | Cost / Trade-Off of Alternative |
| :---: | :--- | :--- | :--- |
| **1** | **Gradient machinery (§2.2, §2.4)** | **Exact analytic OO-PT2 gradient + active CI Z-vector** (zero-PySCF, `pt2_grad_mode: "analytic_full"`), with Fortran 2018 acceleration of `apply_h_act`/`apply_e_tu` to meet the `<= 30 s` slab wall-time target. | Staying pure-NumPy without Fortran acceleration keeps `CAS(11,11)` at `~95 s/eval` (too slow for iterative slab feedback); omitting the CI Z-vector introduces an unquantified gradient error on strongly multiconfigurational points (`TS1`, `BIRAD`, `NO/Ni`). |
| **2** | **Slab Koopmans treatment (§2.4)** | **Test exact Koopmans** on `NO_mol_tilted_S3` once `apply_h_act` is Fortran-accelerated; make exact Koopmans the default if wall time $\le 30\text{ s}$, retaining `large_cas_fast_koopmans` only as an explicit opt-in with recorded error. | Keeping `large_cas_fast_koopmans` as default is faster on `CAS(11,11)` but may contribute to the `0.786–0.868` vs `0.90` Nesbet Spearman gap on the relaxed slabs. |
| **3** | **Stability & interpretability guards (§3.2–3.3, §6)** | Confirm `pt2_trust_radius = 0.10`, `pt2_denom_min = 0.05 Ha`, `pt2_t_max = 0.25`, `pt2_level_shift = 0.0`, plus new explicit guards `pt2_max_ref_rise_ha = 0.05` and `pt2_max_orb_rotation_rad = 0.50` rad (`~28.6°`), with diagonal CAS-Hessian preconditioning. | Tighter rotation/rise guards preserve tighter locality at the cost of stopping early on strongly delocalized `TS1`/$\pi$ systems; looser guards risk MO-like re-hybridization or OO-PT2 variational collapse. |
| **4** | **Oracle-parity gate (§5)** | **Keep the `<= 1.0e-8 Ha` gate unchanged**; raise exact-`eigh` cutoff to `ndet <= 1024` (with top-6 Ritz Davidson restart for larger spaces) and tighten the test oracle to `CASCI` `1e-14`. | Loosening the gate to `1e-6 Ha` would hide real numerical defects in future PT2 changes. |
| **5** | **Shared Riemannian trust-region helper (§7)** | Factor the masked Riemannian trust-region loop into a small internal helper (`phatpsy/masked_trust_region.py`) so parallel **OO-MC-PDFT** can reuse it cleanly without coupling PT2 and MC-PDFT. | Keeping the optimizer inline inside `phatpsy/pair_domain_pt2.py` avoids a new internal module now but forces duplication if OO-MC-PDFT proceeds. |
