# Design Note: Orbital-Optimized MC-PDFT on Localized VB Wavefunctions (OO-MC-PDFT)

**Status:** Approved (all seven §8.1 defaults approved by Jack, 2026-12-09) — **Step A merged (`58c9791`, PR #75); Step B implemented** on branch `feat/oo-mc-pdft-step-b-optimizer` (iterative optimizer, slab acceleration, CLI/REST parity, and Step B validation matrix in `data/diagnostics/oo_mc_pdft_step_b.json`).
**Plan of record:** `docs/development/dynamic-correlation-build-plan.md` (§0 Post-MC-PDFT Reassessment Gate, §1 `(A)/(B)` channel discipline, §4 common gates) and `docs/development/mc-pdft-design-note.md` (PR #67).
**Base:** `origin/master` `58c9791` (PR #75 OO-MC-PDFT Step A merged; PR #76 Stage 3c OO-PT2 merged).
**Governance:** Step A delivered analytic orbital gradients, Variant O1 Z-vector response, Option J1 frozen-environment slab context, FD verification (`<= 4.54e-8`), and 1-step diagnostics (`data/diagnostics/oo_mc_pdft_step_a.json`). Step B reuses shared `phatpsy/masked_trust_region.py` (with opt-in sphere-transported Riemannian L-BFGS), exposes defaults-off CLI/REST parity, and records the Block (b)/(e)/(d) validation matrix in `data/diagnostics/oo_mc_pdft_step_b.json`.

---

## §0 Context, Recomputed Stage 2b / 3b Evidence, and Attribution Boundary

Following Jack's Dec 8 evening post-MC-PDFT reassessment (`docs/development/dynamic-correlation-build-plan.md`), orbital-optimized MC-PDFT (OO-MC-PDFT) runs in parallel as a design study alongside Stage 3c (PT2 orbital feedback design) so both notes inform the same reassessment against Stage 4 (SD-BOVB) and Stage 5 (PPP, `ROADMAP:243`).

!!! note "Attribution Boundary"
    Jack's Dec 8, 2026 rulings establish the reassessment gate, the `ROADMAP:244` build order, the non-exclusion of held options, and the Stage 2b technical contract (Option S1 slab baseline, zero PySCF in production, published `tPBE`/`ftPBE` without refitting, Option C1 combination separation). Every technical choice in §1–§8 below — analytic on-top gradient strategy (`ftPBE` vs `tPBE`), Z-vector CI response (`Variant O1`), fixed-mask Riemannian trust-region solver, frozen-environment slab caching, validation tolerances, and recommended defaults in §8.1 — is **this design note's proposal** for Jack's ruling before any code is written.

### 0.1 Recomputed Stage 2b + Stage 3b Evidence (Why Reference Relaxation Is Now Center Stage)

Every figure below is recomputed directly from the locked `data/diagnostics/mc_pdft_validation.json` and `data/diagnostics/pair_domain_pt2_validation.json` datasets:

| System / Subset | Observable | Stage 2b Unrelaxed `tPBE` (`ftPBE`) | Stage 3b Unrelaxed `tier_1` PT2 | Physical Meaning for OO-MC-PDFT |
| :--- | :--- | ---: | ---: | :--- |
| **Block (a) (`56` diatomics)** | $\max \lvert\Delta E^{\text{loc}}\rvert$ | `0.1526 mHa` (`0.1675 mHa`) | `0.1861 mHa` | Null gate holds; minimal domain localization error on small diatomics. |
| **Block (a) $D_e$ (`DZP`)** | $\text{N}_2$ ($2.074 \to 5.0$), $\text{CO}$ ($2.132 \to 5.0$), $\text{NO}$ ($2.175 \to 5.0\text{ Bohr}$) | `218.7` (`223.3`), `248.8` (`247.9`), `151.7` (`151.6`) kcal/mol | — | Unrelaxed MC-PDFT strongly improves Column B $D_e$ over bare VB (`193.4`, `235.2`, `115.7 kcal/mol`). |
| **Block (b) (`EO -> AA`, `DZ`)** | $\lvert\Delta E^{\text{loc}}\rvert$ range | `17.00–32.54 mHa` (`16.93–32.32 mHa`) | `5.00–8.12 mHa` (`EO/TS1`) | `(B)` orbital-relaxation penalty persists unrelaxed in MC-PDFT (~`25 mHa` baseline matches bare VB). |
| **Block (b) (`EO -> AA`, `DZP`)** | $\lvert\Delta E^{\text{loc}}\rvert$ range | `23.83–37.21 mHa` (`23.56–36.94 mHa`) | `7.71–12.50 mHa` (`EO/TS1`) | `EO` (`35.09 mHa`) > `TS1` (`23.83 mHa`) creates differential barrier bias. |
| **Block (b) `EO -> TS1` barrier (`DZ`)** | Column B (VB ref) / Column A gap vs CAS | `46.20` (`44.57`) / **`-5.99`** (`-5.96`) kcal/mol | `42.71` / **`-1.96`** kcal/mol | MC-PDFT retains nearly the full `-6 kcal/mol` Column A gap even though its absolute `DZP` barrier lands near expt. |
| **Block (b) `EO -> TS1` barrier (`DZP`)** | Column B (VB ref) / Column A gap vs CAS | **`59.40` (`57.85`)** / **`-7.07`** (`-7.20`) kcal/mol | **`60.73`** / **`-3.01`** kcal/mol | Stage 2b Column B is strong (`~58–59` vs expt/CCSD(T) `~55–57 kcal/mol`), whereas unrelaxed `tier_1` PT2 overshoots (`60.73`). |
| **Block (e) (`butadiene` / `benzene`, `DZP`)** | $\lvert\Delta E^{\text{loc}}\rvert$ | `39.18 / 61.22 mHa` (`39.21 / 61.32`) | `79.03 / 52.14 mHa` | Conjugated $\pi$ delocalization error survives unrelaxed in both channels. |
| **Block (d) (`NO/Ni(100)`, `SZ` S1)** | Non-null $\lvert\Delta E^{\text{loc}}\rvert$ range | `55.86–72.55 mHa` (`53.99–71.69 mHa`) | `16.39–38.25 mHa` | Both `Ni_bulk`/`Ni_slab` nulls equal `0.0000 mHa`; active NO+Ni4 states carry `54–73 mHa` Column A gap. |

**Exact mechanism established by Stage 2b energy decomposition (`mc_pdft_validation.json` Block (b)):** Splitting $E_{\text{MC-PDFT}}^{\text{VB}} - E_{\text{MC-PDFT}}^{\text{CAS}}$ into one-electron (`e_1e_ha`), classical Coulomb (`e_coulomb_ha`), and quadrature on-top (`e_ot_ha`) pieces across Block (b) proves why the localization penalty persists:
- In `EO` (`DZ`), $\Delta(T + V_{ne}) = +6.72\text{ mHa}$ and $\Delta J = +23.07\text{ mHa}$ total **`+29.79 mHa`**, while $\Delta E_{\text{ot}} = -3.25\text{ mHa}$, leaving $\Delta E_{\text{tot}} = +26.54\text{ mHa}$.
- Across all 10 Block (b) entries (`DZ` + `DZP`), the entire `+17.00` to `+37.21 mHa` Column A gap sits in the analytic functional $\Delta(T[\mathbf{D}] + V_{ne}[\mathbf{D}] + J[\mathbf{D}])$ (`+19.5` to `+49.3 mHa`), while $\Delta E_{\text{ot}}$ partially cancels it by only `-2.5` to `-13.2 mHa`. Because bare `MaskedVB` orbitals minimize $E_{\text{VB}}$ (which balances $T + V_{ne} + J$ against exact HF exchange $+ \Delta E_{\text{CAS}}$) rather than $E_{\text{MC-PDFT}}$, $T[\mathbf{D}_{\text{VB}}] + V_{ne}[\mathbf{D}_{\text{VB}}] + J[\mathbf{D}_{\text{VB}}]$ sits off-stationary for MC-PDFT.

**Stage 3b orbital non-stationarity evidence (`pair_domain_pt2_validation.json` `orbital_gradient_diagnostic`):**
Stage 3b proved directly that bare `MaskedVB` orbitals (`\|\mathbf{g}_{\text{VB}}^{\mathcal{M}}\|_2 \approx 2.0\text{--}3.0 \times 10^{-6}\text{ Ha/rad}`) are severely non-stationary against a correlated functional:
- Molecular systems (`EO` `DZ`/`DZP`, `TS1` `DZ`/`DZP`, `butadiene` `DZ`): $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 0.213\text{--}0.300\text{ Ha/rad}$, stationarity ratio $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|/\|\mathbf{g}_{\text{VB}}^{\mathcal{M}}\| = 1.00 \times 10^5\text{--}1.35 \times 10^5$, and one `0.10` rad trust step lowers $E_{\text{tot}}$ by **`-23.84` to `-28.02 mHa`** (`\Delta E_VB = +110.1 to +131.5 mHa` traded for `\Delta E_PT2 = -136.6 to -155.6 mHa`).
- **Crucial slab warning from Stage 3b (`NO_mol_tilted_S3`, `SZ`):** The PT2 orbital-gradient diagnostic hit `min_denom = 0.00102 Ha`, `max_amp = 0.8589`, $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|_2 = 611.10\text{ Ha/rad}$, and triggered the safeguard (`trust_step_norm = 0.0`). **MC-PDFT has no perturbation denominators** ($E_{\text{ot}}[\rho, \Pi]$ depends smoothly on density and pair density), so OO-MC-PDFT avoids near-degenerate PT2 intruder divergences — but its magnitude on `EO`, `TS1`, and `NO/Ni(100)` is unmeasured until the analytic gradient proposed here runs.

**Slab mode S1 vs S2 timing & parity (`mc_pdft_validation.json` Block (d)):** Across the four `NO/Ni(100)` adsorption points + `NO_mol_C4v_S3`, `s1` and `s2` produce bit-for-bit identical $|\Delta E_{\text{PDFT}}^{\text{loc}}|$ (`0.0000 mHa` spread) and agree to **`<= 0.0014 eV`** (`0.0003–0.0014 eV`) on relative energies vs `NO_mol_tilted_S3`, while `s1` is ~`1.8–2.1x` faster (`24.21–31.63 s` vs `46.90–56.64 s` for `tPBE` at `level=4`; single anomaly `Ni_slab` in the dataset took `328.3 s` vs `60.0 s` only due to host load/JIT ordering). **S1 is therefore the primary slab mode for OO-MC-PDFT.**

---

## §1 Energy Functional and Analytic Orbital Gradient

### 1.1 Exact Energy Functional Revisited

For all-electron systems (or full-cluster AO representation in embedded Option S1, see §4), let orthonormal MOs be partitioned into frozen core/spectator orbitals $\mathbf{C}_f$ ($n_f$ orbitals, fixed during relaxation), variational inactive orbitals $\mathbf{C}_i$ ($n_i$ orbitals, doubly occupied), active orbitals $\mathbf{C}_a$ ($n_a$ orbitals), and masked virtuals. With total spatial spin-summed density matrices:

$$\mathbf{D}^{\text{inact}} = 2\,\mathbf{C}_f \mathbf{C}_f^T + 2\,\mathbf{C}_i \mathbf{C}_i^T, \qquad \mathbf{D}^{\text{act}} = \mathbf{C}_a \mathbf{D}_1^{\text{act}} \mathbf{C}_a^T, \qquad \mathbf{D} = \mathbf{D}^{\text{inact}} + \mathbf{D}^{\text{act}},$$

the spin-summed electron density, on-top pair density, and Cartesian gradients at quadrature point $\mathbf{r}_g$ (with weight $w_g$, AO values $\chi_\mu(\mathbf{r}_g)$, and AO gradients $\nabla\chi_\mu(\mathbf{r}_g)$) are:

$$\rho(\mathbf{r}_g) = \sum_{\mu\nu} D_{\mu\nu}\,\chi_\mu(\mathbf{r}_g)\chi_\nu(\mathbf{r}_g), \qquad \nabla\rho(\mathbf{r}_g) = 2\sum_{\mu\nu} D_{\mu\nu}\,\chi_\mu(\mathbf{r}_g)\nabla\chi_\nu(\mathbf{r}_g),$$

$$\Pi(\mathbf{r}_g) = \Pi^{\text{ff}}(\mathbf{r}_g) + \Pi^{\text{act-act}}(\mathbf{r}_g) \qquad \text{(exact formula implemented in }\texttt{phatpsy/mc\_pdft.py:726}\text{)},$$

where expressing $\Pi(\mathbf{r}_g)$ in inactive MOs $\psi_k(\mathbf{r}_g) = (\mathbf{C}_{\text{occ},f/i}^T\boldsymbol{\chi}(\mathbf{r}_g))_k$ and active MOs $\psi_t(\mathbf{r}_g) = (\mathbf{C}_a^T\boldsymbol{\chi}(\mathbf{r}_g))_t$ gives:

$$\Pi(\mathbf{r}_g) = \frac{1}{4}\rho_{\text{inact}}(\mathbf{r}_g)^2 + \frac{1}{2}\rho_{\text{inact}}(\mathbf{r}_g)\rho_{\text{act}}(\mathbf{r}_g) + \frac{1}{2}\sum_{tuvw} \Gamma^{\text{act}}_{tuvw}\,\psi_t(\mathbf{r}_g)\psi_u(\mathbf{r}_g)\psi_v(\mathbf{r}_g)\psi_w(\mathbf{r}_g).$$

The total OO-MC-PDFT functional evaluated with $(\mathbf{C}_i, \mathbf{C}_a, \mathbf{c})$ is:

$$E_{\text{MC-PDFT}}(\mathbf{C}, \mathbf{c}) = V_{nn} + \mathrm{Tr}(\mathbf{h}\,\mathbf{D}) + \frac{1}{2}\mathrm{Tr}(\mathbf{D}\,\mathbf{J}(\mathbf{D})) + \sum_g w_g\,\rho(\mathbf{r}_g)\,\varepsilon_{\text{ot}}\!\left(\rho_g, \nabla\rho_g, \Pi_g, \nabla\Pi_g\right).$$

### 1.2 Exact Explicit Orbital Derivative ($\partial E_{\text{MC-PDFT}}/\partial \mathbf{C}$ at Fixed CI Vector $\mathbf{c}$)

Unlike Stage 3b PT2 (which required finite differences across up to `319` horizontal tangent directions because there was no analytic 3-RDM/amplitude derivative), **OO-MC-PDFT admits an exact, closed-form analytic orbital gradient at the cost of a single quadrature pass**.

#### (a) Classical Derivative Contribution
Because HF exchange is absent, the classical derivative with respect to MO coefficients $\mathbf{C}_p$ ($p \in \{i, a\}$) uses only $\mathbf{F}^{\text{cl}} = \mathbf{h} + \mathbf{J}(\mathbf{D})$:

$$\left.\frac{\partial \big[E_{1e} + E_J\big]}{\partial \mathbf{C}_i}\right|_{\text{explicit}} = 4\,\mathbf{F}^{\text{cl}}\,\mathbf{C}_i, \qquad \left.\frac{\partial \big[E_{1e} + E_J\big]}{\partial \mathbf{C}_a}\right|_{\text{explicit}} = 2\,\mathbf{F}^{\text{cl}}\,\mathbf{C}_a\,\mathbf{D}_1^{\text{act}}.$$

#### (b) On-Top Functional Derivative & Grid-Batch Contraction (Zero 4-Index AO Grid Tensor)
Define the quadrature-weighted functional partial derivatives at each grid point $g$:

$$v_{\rho,g} = w_g\,\frac{\partial (\rho \varepsilon_{\text{ot}})}{\partial \rho_g}, \quad \mathbf{v}_{\nabla\rho,g} = w_g\,\frac{\partial (\rho \varepsilon_{\text{ot}})}{\partial (\nabla\rho_g)}, \quad v_{\Pi,g} = w_g\,\frac{\partial (\rho \varepsilon_{\text{ot}})}{\partial \Pi_g}, \quad \mathbf{v}_{\nabla\Pi,g} = w_g\,\frac{\partial (\rho \varepsilon_{\text{ot}})}{\partial (\nabla\Pi_g)}.$$

Note carefully that $\rho(\mathbf{r}_g)$ and $\Pi(\mathbf{r}_g)$ depend on **both** $\mathbf{C}_i$ (via $\rho_{\text{inact}} = 2\sum_k \psi_k^2$) **and** $\mathbf{C}_a$ (via $\rho_{\text{act}} = \sum_{tu} D_{1,tu}^{\text{act}}\psi_t\psi_u$ and $\Pi^{\text{act-act}}$):

1. **Effective 1-body grid potential $V_{\text{eff}}^{\rho}(\mathbf{r}_g)$:**
   - Inactive density enters via $\frac{\partial \Pi}{\partial \rho_{\text{inact}}} = \frac{1}{2}\rho$:

    $$w_{\text{inact},g} = v_{\rho,g} + \frac{1}{2}\rho_g\,v_{\Pi,g} + \frac{1}{2}\nabla\rho_g \cdot \mathbf{v}_{\nabla\Pi,g}, \qquad \mathbf{w}^{\nabla}_{\text{inact},g} = \mathbf{v}_{\nabla\rho,g} + \frac{1}{2}\rho_g\,\mathbf{v}_{\nabla\Pi,g}.$$

   - Active 1-RDM enters via $\frac{\partial \Pi}{\partial \rho_{\text{act}}} = \frac{1}{2}\rho_{\text{inact}}$:

    $$w_{\text{act},g} = v_{\rho,g} + \frac{1}{2}\rho_{\text{inact},g}\,v_{\Pi,g} + \frac{1}{2}\nabla\rho_{\text{inact},g} \cdot \mathbf{v}_{\nabla\Pi,g}, \qquad \mathbf{w}^{\nabla}_{\text{act},g} = \mathbf{v}_{\nabla\rho,g} + \frac{1}{2}\rho_{\text{inact},g}\,\mathbf{v}_{\nabla\Pi,g}.$$

   - Contracting these scalar/3-vector potentials against grid AOs $(\chi_{\mu,g}, \nabla\chi_{\mu,g})$ produces two symmetric $N_{\text{ao}}\times N_{\text{ao}}$ matrices $\mathbf{V}^{\text{ot}}_{\text{inact}}$ and $\mathbf{V}^{\text{ot}}_{\text{act}}$ via standard `einsum`/GEMM:

    $$V^{\text{ot}}_{(\text{inact/act}),\mu\nu} = \sum_g w_g^{(\text{inact/act})}\,\chi_{\mu,g}\chi_{\nu,g} + \sum_g \big(\chi_{\mu,g}\,\mathbf{w}^{\nabla}_g\cdot\nabla\chi_{\nu,g} + \chi_{\nu,g}\,\mathbf{w}^{\nabla}_g\cdot\nabla\chi_{\mu,g}\big).$$

2. **Active 2-RDM on-top pair-potential contraction (exact, linear in batch size $B$):**
   Using the permutation-symmetrized 2-RDM $\bar{\Gamma}_{tuvw} = \frac{1}{8}(\text{8-fold index symmetrization of }\Gamma^{\text{act}})$ ($\Pi^{\text{act-act}} = 0.5 \sum_{tuvw}\bar{\Gamma}_{tuvw}\psi_t\psi_u\psi_v\psi_w$), differentiating with respect to the active orbital value $\psi_{t,g} = \sum_\mu C_{\mu t}\chi_{\mu,g}$ gives:

    $$\Theta_{t,g} = 2\sum_{uvw} \bar{\Gamma}_{tuvw}\,\psi_{u,g}\psi_{v,g}\psi_{w,g}, \qquad \nabla\Theta_{t,g} = 6\sum_{uvw}\bar{\Gamma}_{tuvw}\,(\nabla\psi_{u,g})\psi_{v,g}\psi_{w,g},$$

   because $\nabla(\psi_t\psi_u\psi_v\psi_w)$ is symmetric across the 4 indices! (Factor: $\partial\Pi^{\text{act}}/\partial\psi_t = \Theta_t$, and $\partial(\nabla\Pi^{\text{act}})/\partial\psi_t = \frac{1}{3}\nabla\Theta_t + \dots$ — derived directly by differentiating $2\sum_{tuvw}\bar{\Gamma}_{tuvw}(\nabla\psi_t)\psi_u\psi_v\psi_w$ cleanly using product rule):

    $$\delta(\nabla\Pi^{\text{act}}) = 2\sum_{tuvw}\bar{\Gamma}_{tuvw}\big[(\nabla\delta\psi_t)\psi_u\psi_v\psi_w + 3\,(\delta\psi_t)(\nabla\psi_u)\psi_v\psi_w\big].$$

   Thus the entire 2-RDM orbital derivative collapses in each grid batch of $B = 2048$ points to a tiny `(B, n_a)` intermediate without ever forming an $O(N_{\text{ao}}^4)$ or $O(N_g N_{\text{ao}}^2)$ 4-index array:

    $$\left.\frac{\partial E_{\text{ot}}^{\text{act2}}}{\partial C_{\mu t}}\right|_{\text{batch}} = \sum_{g\in\text{batch}} \Big[\chi_{\mu,g}\big(v_{\Pi,g}\,\Theta_{t,g} + \mathbf{v}_{\nabla\Pi,g}\cdot\nabla\Theta^{(3)}_{t,g}\big) + \nabla\chi_{\mu,g}\cdot\mathbf{v}_{\nabla\Pi,g}\,\Theta_{t,g}\Big],$$

   where $\nabla\Theta^{(3)}_{t,g} = 6\sum_{uvw}\bar{\Gamma}_{tuvw}(\nabla\psi_{u,g})\psi_{v,g}\psi_{w,g}$. Total active-2-RDM gradient cost is **`O(N_g * N_a^3)`** + **`O(N_g * N_ao * N_a)`** — strictly **< 2×** the cost of evaluating `integrate_ontop_energy` alone!

#### (c) Explicit `ftPBE` Smoothness vs `tPBE` Derivative Singularity at $R = 1$ (Critical Mathematical Fact)
In `phatpsy/mc_pdft.py:249–282`:
- **`tPBE`:** $\tilde{\zeta}(R) = \sqrt{\max(1 - R, 0)}$ for $R < 1$, and $0$ for $R \ge 1$, with $\nabla\tilde{\zeta}$ **omitted** in `ga, gb` (Li Manni et al. 2014). Differentiating $\tilde{\zeta}$ w.r.t. $R$ produces $\mathrm{d}\tilde{\zeta}/\mathrm{d}R = -\frac{1}{2}(1-R)^{-1/2} \to -\infty$ as $R \to 1^-$. Although the Taylor expansion of $\varepsilon_{\text{xc}}(\rho, \tilde{\zeta})$ is quadratic in $\tilde{\zeta}$ near $\tilde{\zeta}=0$, leaving a *finite* left-hand limit $\lim_{R\to 1^-}\partial\varepsilon_{\text{ot}}/\partial R = \partial\varepsilon_{\text{xc}}/\partial(\tilde{\zeta}^2) \cdot (-1)$, naive direct evaluation via $(-\frac{1}{2}/\tilde{\zeta}) \times (\tilde{\zeta} \cdot A)$ exhibits **$0/0$ numerical cancellation as $R \to 1^-$** AND retains a **finite jump discontinuity** in $\partial\varepsilon_{\text{ot}}/\partial R$ across $R = 1$ (since $\partial\varepsilon_{\text{ot}}/\partial R = 0$ for $R > 1$), which can stall tight L-BFGS line searches on closed-shell / ionic-heavy molecules (Li Manni / Sand et al. 2018)!
- **`ftPBE`:** Carlson, Truhlar, Gagliardi (2015) replaces $\sqrt{1-R}$ with a $C^2$ quintic spline on $[R_0 = 0.90, R_1 = 1.15]$ (`FTPBE_A, FTPBE_B, FTPBE_C` in `phatpsy/mc_pdft.py:72–76`) and includes $\nabla\tilde{\zeta} = (\mathrm{d}\tilde{\zeta}/\mathrm{d}R)\nabla R$ consistently in $\mathbf{g}_a, \mathbf{g}_b$. Because $\tilde{\zeta}_{\text{ft}}$ and $\tilde{\zeta}_{\text{ft}}'$ are bounded and $C^2$ continuous across $R=1$ (with zero jump discontinuity at $R=1.15$ because $(R - R_1)^3$ has zero 0th, 1st, and 2nd derivatives at $R_1$), **the analytic orbital gradient of `ftPBE` is continuous and $O(\tilde{\zeta})$-singularity-free everywhere** (requires only smooth handling of $\rho \le \rho_{\text{floor}}$ and the non-zero $\Pi_{\text{clamped}}$ boundary).
- **Consequence for this design:** **`ftPBE` is proposed as the primary OO-MC-PDFT functional**, with analytical chain-rule support for $(\rho_a, \rho_b, \nabla\rho_a, \nabla\rho_b)$ mapped through `eval_pbe_xc_spin` -> $\mathrm{d}\tilde{\zeta}/\mathrm{d}R$ and $\mathrm{d}^2\tilde{\zeta}/\mathrm{d}R^2$ (for `grad_zeta` dependence on $R$). For `tPBE`, if enabled as a secondary comparison mode, we must explicitly clamp $1 - R \ge \epsilon_{\text{zeta}}^2$ (or evaluate $\partial\varepsilon_{\text{xc}}/\partial(\tilde{\zeta}^2)$ analytically when $\tilde{\zeta} < 10^{-6}$) and document the $R = 1$ piecewise-gradient kink honestly.

#### (d) Reverse-Mode Chain Rule Through Löwdin / Sequential Orthogonalization (`MaskedVB`)
In `MaskedVB` (`phatpsy/localized_vb.py:1515`), raw unnormalized masked vectors $\mathbf{x} \mapsto (\mathbf{X}_i(\mathbf{x}), \mathbf{X}_a(\mathbf{x}))$ pass through:
1. Symmetric orthogonalization of inactive space $\mathbf{C}_i = \mathbf{X}_i\,\mathbf{G}_i^{-1/2}$ (with $\mathbf{G}_i = \mathbf{X}_i^T \mathbf{S} \mathbf{X}_i$),
2. Inactive projection $\mathbf{X}_{a,\perp} = \mathbf{X}_a - \mathbf{C}_i(\mathbf{C}_i^T \mathbf{S} \mathbf{X}_a)$,
3. Symmetric orthogonalization $\mathbf{C}_a = \mathbf{X}_{a,\perp}\,\mathbf{G}_a^{-1/2}$.

Exactly as `cas_energy_and_gradient` (`phatpsy/localized_vb.py:451`) already back-propagates $\partial E/\partial (\mathbf{C}_i, \mathbf{C}_a)$ to $\partial E/\partial \mathbf{x}$ and projects onto the horizontal mask tangent space `HorizontalTangentSpace` (`phatpsy/localized_vb.py:1020`), **OO-MC-PDFT can reuse that exact reverse-mode orthogonalization pull-back** simply by replacing the CAS effective Fock contractions $(\mathbf{G}^{\text{CAS}}_i, \mathbf{G}^{\text{CAS}}_a)$ with $(\mathbf{G}^{\text{PDFT}}_i, \mathbf{G}^{\text{PDFT}}_a)$!

---

### 1.3 CI Response and RDM Relaxation ($\mathbf{D}_1^{\text{act}}, \mathbf{\Gamma}^{\text{act}}$)

A subtle, first-order design choice in OO-MC-PDFT is **how the active CI coefficients $\mathbf{c}$ depend on the orbitals $\mathbf{C}$**:

| Option | Definition | CI Response Needed? | Physical / Variational Properties | Risks & Error Scale |
| :--- | :--- | :--- | :--- | :--- |
| **Variant O1 *(proposed default)*** | **Bare-$\hat{H}_{\text{CAS}}$ CI state $\mathbf{c}^*(\mathbf{C})$ + exact Handy–Schaefer Z-vector:** $\mathbf{c}^*(\mathbf{C})$ remains the ground eigenstate of the active bare CAS Hamiltonian $\hat{H}_{\text{CAS}}(\mathbf{C})$ in the relaxed orbitals; exact total gradient adds Z-vector coupling $\mathbf{z}_{\text{CI}}$. | **Yes — 1 linear solve per step** (`dim = N_det`), zero extra grid passes. | Preserves exact spin-pure VB covalent/ionic eigenstate structure; exact analytic $\mathrm{d}E_{\text{MC-PDFT}}/\mathrm{d}\mathbf{x}$ matches FD to `< 1e-8 Ha`; cleanest interpretation relative to `MaskedVB`. | Requires solving $(\mathbf{H}_{\text{CAS}} - E_0\mathbf{I})\mathbf{z} = -\mathbf{P}_\perp\mathbf{g}_{\text{CI}}^{\text{PDFT}}$ (`dim <= 20` on `EO`/`butadiene`, `~20k–30k` on `CAS(11,11)` `NO/Ni(100)` via 5–15 Davidson/CG matvecs). |
| **Variant O2** | **Joint variational $(\mathbf{C}, \mathbf{c})$ minimization of $E_{\text{MC-PDFT}}$:** Direct Riemannian/L-BFGS optimization over both orbitals $\mathbf{C}$ and unit sphere $\mathbf{c}$. | **None** ($\partial E_{\text{PDFT}}/\partial \mathbf{c}$ used directly). | Strictly variational lower bound wrt $E_{\text{MC-PDFT}}(\mathbf{C}, \mathbf{c})$; simplest gradient. | High risk of unphysical **CI weight collapse** (e.g. collapsing to a single Slater determinant $R=1$ or unphysical zwitterionic weight to game $E_{\text{ot}}$; Scott et al. 2020 warns against unguarded density-functional CI collapse). |
| **Named Approximation: Unrelaxed-$\mathbf{c}$ alternation** | Alternate updating $\mathbf{C}$ with $\partial E/\partial\mathbf{C}\rvert_{\mathbf{c}}$, then re-solving $\hat{H}_{\text{CAS}}(\mathbf{C})\mathbf{c} = E_0\mathbf{c}$ without Z-vector. | Omitted. | Saves one Davidson/CG linear solve per step (~`0.1–0.5 s` on `CAS(11,11)`). | **Non-conservative gradient error** $O(\|\mathbf{g}_{\text{CI}}^{\text{PDFT}}\| / \Delta E_{S_1 - S_0})$; line searches can stall or diverge on `TS1`/`BIRAD` ($\Delta E_{S_1 - S_0}$ small) and `NO/Ni(100)`. |

**Derivation of the exact Variant O1 CI response ($\mathbf{g}_{\text{CI}}^{\text{PDFT}}$ and Z-vector):**
At each point, the on-top functional generates effective active 1- and 2-electron PDFT Hamiltonian matrix elements in the orthonormal active MO basis $(\psi_t)$:

$$h^{\text{eff}}_{tu} = \langle \psi_t | \mathbf{F}^{\text{cl}} + \mathbf{V}^{\text{ot}}_{\text{act}} | \psi_u \rangle, \qquad g^{\text{eff}}_{tuvw} = \frac{1}{2}\sum_g \Big[v_{\Pi,g}\,\psi_{t,g}\psi_{u,g}\psi_{v,g}\psi_{w,g} + 2\,\mathbf{v}_{\nabla\Pi,g}\cdot(\nabla\psi_{t,g})\psi_{u,g}\psi_{v,g}\psi_{w,g}\Big]_{\text{sym}}.$$

Then $\partial E_{\text{MC-PDFT}}/\partial D_{1,tu}^{\text{act}} = h^{\text{eff}}_{tu}$ and $\partial E_{\text{MC-PDFT}}/\partial \Gamma^{\text{act}}_{tuvw} = g^{\text{eff}}_{tuvw}$. Contracting $(h^{\text{eff}}, g^{\text{eff}})$ through a single standard 1-/2-electron CI sigma build (`\sigma_I = <I|\hat{H}^{\text{eff}}|\Psi_0>`, reusing `phatpsy/localized_vb.py` CAS CI bitstring engine — zero PySCF) gives the exact CI gradient $g_{\text{CI},I}^{\text{PDFT}} = 2\,\sigma_I$.
Solving $(\mathbf{H}_{\text{CAS}} - E_{\text{CAS}}\mathbf{I})\mathbf{z} = -\mathbf{P}_\perp \mathbf{g}_{\text{CI}}^{\text{PDFT}}$ (where $\mathbf{P}_\perp = \mathbf{I} - \mathbf{c}\mathbf{c}^T$) yields the Lagrangian multipliers $\mathbf{z}$, whose response density matrices $\mathbf{D}_1^z = \langle \mathbf{z} | \hat{E}_{tu} | \mathbf{c} \rangle + \text{h.c.}$ and $\mathbf{\Gamma}^z = \langle \mathbf{z} | \hat{e}_{tuvw} | \mathbf{c} \rangle + \text{h.c.}$ add cleanly to the bare-CAS MO gradient $\mathbf{G}^{\text{CAS}}[\mathbf{D}_1^z, \mathbf{\Gamma}^z]$ before the reverse-mode orthogonalization pull-back! Thus:

$$\frac{\mathrm{d} E_{\text{MC-PDFT}}}{\mathrm{d}\mathbf{C}} = \left.\frac{\partial E_{\text{MC-PDFT}}}{\partial\mathbf{C}}\right|_{\mathbf{c}} + \left.\frac{\partial E_{\text{CAS}}}{\partial\mathbf{C}}\right|_{\mathbf{D}_1^z, \mathbf{\Gamma}^z} \quad \text{(exact total analytic derivative under Variant O1)}.$$

### 1.4 Exact vs Approximated Accounting & Finite-Difference Verification Plan

| Component | Exact vs Approximated | Error Scale / Justification |
| :--- | :--- | :--- |
| $T[\mathbf{D}] + V_{ne}[\mathbf{D}] + J[\mathbf{D}]$ energy & explicit gradient | **Exact (analytic)** | Machine precision (`< 1e-14 Ha`); zero quadrature noise. |
| On-top explicit orbital derivative (`ftPBE`) on fixed grid | **Exact (analytic discrete sum)** | Machine precision against discrete grid sum (`eval_pbe_xc_spin_vxc` analytic). |
| On-top explicit orbital derivative (`tPBE`) near $R = 1$ | **Approx. near $R=1$** ($\tilde{\zeta}$-floor `1e-8` / piecewise kink) | $O(10^{-4}\text{ Ha})$ finite gradient jump across $R=1$ (mathematical property of `tPBE`, absent in `ftPBE`). |
| CI response (Variant O1 Z-vector) | **Exact** | $< 10^{-8}\text{ Ha}$ residual on CG/Davidson solve (`tol = 1e-10`). |
| Quadrature grid derivative $\partial w_g / \partial \mathbf{C}$ | **Identically zero** | Becke–Lebedev grid weights depend only on nuclear coordinates $\mathbf{R}$, not orbitals $\mathbf{C}$. |
| Spectator / frozen core relaxation (S1 Slab) | **Zero (constrained)** | Spectators $\mathbf{C}_f$ are frozen by `valence_config` embedding definition (§4). |

**Finite-difference validation gate (must pass before running the 207-entry matrix):**
Verify analytic $\nabla_{\mathbf{x}} E_{\text{MC-PDFT}}$ against 4-point central finite differences along 10+ horizontal tangent vectors $\mathbf{q}_k \in \mathbf{Q}_T$ (`step = 1e-5 rad`) on:
1. Closed-shell $\text{H}_2\text{O}$ (`DZ`, `bond_local_lp`),
2. Open-shell $\text{NO}$ (`DZP`, stretched $R = 3.0\text{ Bohr}$),
3. Diradical `TS1` (`DZ`, `CAS(4,4)`),
4. Conjugated `butadiene` (`DZ`, `CAS(4,4)`),
5. Embedded `Ni2 + NO` (`SZ`, Option S1).

Acceptance bar: `max |g_analytic - g_fd| < 1e-7 Ha/rad` on **`ftPBE`** across all 5 systems (confirming Z-vector + chain rule + grid batch contractions simultaneously), plus explicit $R=1$ continuity diagnostic logging on `tPBE`.

---

## §2 Masked Riemannian Optimization Scheme

### 2.1 Manifold & Optimizer Design (Reusing `MaskedVB` Infrastructure)

OO-MC-PDFT operates directly on the masked orbital Grassmann/product-sphere manifold already implemented in `phatpsy/localized_vb.py`:
- **Parameterization & tangent projection:** Reuse `MaskedVB.orbitals(x)`, `MaskedVB.spaces(...)`, `HorizontalTangentSpace` (`phatpsy/localized_vb.py:1020`), `_riemannian_proj_T`, and `_riemannian_retract_and_transport` (`phatpsy/localized_vb.py:1040–1085`).
- **Two-stage optimization flow:**
  1. Converge bare `MaskedVB` (`gtol = 1e-6`, `maxiter = 200`) to obtain the Stage 2b unrelaxed reference state $(\mathbf{x}_{\text{VB}}^*, E_{\text{VB}}^*, E_{\text{PDFT}}^{(0)})$ and baseline `own_atom_character` (§5).
  2. Launch **trust-region safeguarded Riemannian L-BFGS** from $\mathbf{x}_0 = \mathbf{x}_{\text{VB}}^*$ (or from `prev_vb_orbs` along a scan/NEB image) minimizing $E_{\text{MC-PDFT}}(\mathbf{x})$ inside the **exact same `MaskedVB` mask constraints**.
- **Trust-region safeguard (motivated by non-variational DFT/PDFT curvature):**
  - Initial trust radius $r_{\text{trust}} = 0.10\text{ rad}$ in Riemannian horizontal norm $\|\mathbf{p}\|_T$, hard cap $t_{\max} = 0.25\text{ rad}$ per step (matching Stage 3a §5 / Stage 3b gradient diagnostic norms).
  - Step acceptance ratio $\rho_{\text{tr}} = (E_{\text{new}} - E_{\text{cur}}) / m_k(\mathbf{p}_k)$: reject and halve $r_{\text{trust}}$ if $\rho_{\text{tr}} < 0.10$ or if Armijo decrease fails; expand $r_{\text{trust}} \leftarrow \min(1.5\,r_{\text{trust}}, 0.25)$ if $\rho_{\text{tr}} > 0.75$ on boundary step.
  - History length $m_{\text{lbfgs}} = 8$, automatically cleared whenever the trust boundary binds, curvature $\mathbf{s}_k^T \mathbf{y}_k \le 10^{-10}\|\mathbf{s}_k\|\|\mathbf{y}_k\|$, or root overlap drops.
- **Convergence tolerances (matched to `level=4` grid precision):**
  - Gradient stop: $\|\mathbf{g}_{\text{PDFT}}^{\mathcal{M}}\|_\infty < 1.0 \times 10^{-5}\text{ Ha/rad}$ (tighter than `level=4` quadrature noise floor of `~1e-6` to `5e-5 Ha` across diatomics–slab, see §3.2) and $|\Delta E| < 1.0 \times 10^{-6}\text{ Ha}$ (`maxiter = 60`).
  - Compare against `cas_energy` convergence: on `level=4`, stopping at `1e-5` gradient ensures `< 0.01 mHa` energy stationarity without chasing grid-discretization noise.

### 2.2 Path Warm-Starting, State Tracking, and Strict Mask Invariance

- **Warm-start & state tracking along reaction coordinates:** Along `EO -> TS1 -> BIRAD -> TS2 -> AA` and `smooth_pes_eo_ts1`, seed image $k$ from image $k-1$'s relaxed orbitals (`prev_oo_orbs` projected onto image $k$'s basis via `maxovl`), and monitor active CI root overlap $|\langle \Psi_0^{(k)} | \Psi_0^{(k-1)} \rangle| > 0.70$. On root flip (`overlap < 0.70`), retain the maximum-overlap CAS eigenstate or log `state_flip_detected = True` cleanly.
- **Frozen cores and spectators:** Core orbitals and spectator atoms remain completely untouched (`masks` for frozen/spectator atoms are excluded from optimization; only active-system `inactive` + `active` orbitals defined by `MaskedVB` / `valence_config` vary).
- **Fixed masks during OO relaxation (stated & justified):** Orbital masks (e.g. `bond_local_lp`) stay **strictly fixed** throughout OO-MC-PDFT optimization.
  - *Justification:* Loosening or removing masks turns OO-MC-PDFT into delocalized `CASSCF-PDFT`, erasing the VB domain identity (`bond_local_lp` vs `strict_1c`), conflating intra-domain functional relaxation with Stage 4 `SD-BOVB` domain relaxation, and masking the exact Column A ($\Delta E_{\text{PDFT}}^{\text{loc}}$) effect we need to measure. Any relaxation of orbital domains belongs explicitly to Stage 4 (`SD-BOVB`), not OO-MC-PDFT.

---

## §3 Grid, AO Evaluator, and Kernel Consistency

### 3.1 Production Dependency Discipline & Kernel Derivatives

Following Stage 2a/2b (`test_zero_pyscf_in_production_mc_pdft_module` in `tests/test_mc_pdft.py`):
- **Zero PySCF in production `phatpsy/mc_pdft.py`:** Add pure-NumPy analytical partial derivatives `eval_pw92_correlation_spin_vxc`, `eval_pbe_exchange_unpol_vxc`, `eval_pbe_xc_spin_vxc`, and `eval_ontop_xc_derivs` (`v_rho, v_grad_rho, v_pi, v_grad_pi`) alongside the existing Stage 2b forward evaluators.
- **Libxc as test-only oracle:** Cross-check `eval_pbe_xc_spin_vxc` against finite differences of `eval_pbe_xc_spin` **and** `pyscf.dft.libxc.eval_xc("PBE,PBE", ..., spin=1)` first derivatives across random $(\rho_a, \rho_b, \nabla\rho_a, \nabla\rho_b)$ regimes ($\tilde{\zeta} \in [0, 1]$) in `tests/test_mc_pdft.py` to **`< 1.0e-11 Ha`** before running optimization.
- **AO evaluator invariance:** Keep the `AOBasisEvaluator` Protocol (`phatpsy/mc_pdft.py:525`) and `STO6GAOEvaluator` (`phatpsy/mc_pdft.py:605`). Notice the gradient contraction requires ONLY `ao_vals` and `ao_grads` (already returned by `STO6GAOEvaluator.eval_ao_batch`), so **no second derivatives ($\nabla^2\chi$) of AO basis functions are needed**! True-STO quadrature evaluation (`TrueSTOAOEvaluator`) remains an orthogonal, out-of-scope follow-on.

### 3.2 Quadrature Grid Consistency Under Orbital Optimization

Because `MolecularGrid` (`points`, `weights`) depends exclusively on nuclear coordinates $(Z_A, \mathbf{R}_A)$, reusing the **exact same `MolecularGrid` instance** throughout the electronic optimization guarantees that:
1. $E_{\text{MC-PDFT}}(\mathbf{C})$ is a well-defined, smooth deterministic function of $\mathbf{C}$ with $\nabla_{\mathbf{C}} E = \nabla_{\mathbf{C}}^{\text{analytic}} E$ (no missing Pulay/grid-weight orbital terms).
2. `grid_level = 4`, `grid_prune = "nwchem_prune"`, `radii_adjust = "treutler"`, `rho_floor = 1e-12` (the Stage 2b locked specification) stays the default. Note from `mc_pdft_validation.json` `grid_convergence`:
   - On `benzene` (`DZP`), `level_4` (`203,734` pts, `3.57–3.85 s`) agrees with `level_5` (`360,528` pts) to `0.0015 mHa` (`tPBE`) / `0.0024 mHa` (`ftPBE`).
   - On `EO -> TS1` (`DZP`), `level_4` barrier error vs `level_5` is `0.0022 mHa` (`tPBE`) / `0.0013 mHa` (`ftPBE`) = `~0.001 kcal/mol`.
   - On `NO_mol_tilted_S3` (`SZ` S1), `level_4` (`332,305` pts, `23.9–24.0 s`) agrees with `level_5` (`583,366` pts) to `0.057 mHa` (`tPBE`) / `0.103 mHa` (`ftPBE`), whereas `level_3` (`188,091` pts, `13.5 s`) has a `0.33–0.42 mHa` (`~0.25 kcal/mol`) error vs `level_5`.
- **Optional two-stage grid preconditioning:** Pre-relaxing on `level=3` (`gtol = 2e-4`, `~1.8x` faster) followed by final tightening on `level=4` (`gtol = 1e-5`) can cut total optimization time by `~35–45%`, with the final stationary point evaluated strictly on `level=4` for bit-clean consistency.
- **Egg-box & 3D rotational invariance tests:** Rotate `H2O` (`DZ`) and `TS1` (`DZ`) by an arbitrary 3D matrix ($\theta = 37^\circ, 61^\circ$), run full OO-MC-PDFT (`ftPBE`, `level=4` pruned and `level=4` unpruned), and assert $|\Delta E_{\text{OO}}(\mathbf{R}) - \Delta E_{\text{OO}}(\mathbf{Q}\mathbf{R})| < 1.0 \times 10^{-5}\text{ Ha}$ (and `< 1e-4 Ha` on `NO_mol_tilted_S3` slab).

---

## §4 Embedded Slab Treatment (`NO/Ni(100)`, Block (d)) & `pyscf_jk_from_ctx`

### 4.1 Frozen-Environment S1 Decomposition (Eliminating Repeated Full-Cluster Work)

In Stage 2b (`phatpsy/mc_pdft.py:945`), a single-point `evaluate_mc_pdft_embedded(..., slab_mode="s1")` computes over the **entire** active+spectator cluster (`15` atoms, `332,305` grid points, `ab_ints.nao > 90` on `NO/Ni(100)`):
1. All environment + active MOs $\mathbf{C}_{\text{tot}} = [\mathbf{C}_{\text{env}}, \mathbf{L}\,\mathbf{C}_i, \mathbf{L}\,\mathbf{C}_a]$ on every grid point (`~24–32 s/call`),
2. Full-cluster Coulomb contraction $\mathbf{J}_{\text{full}}(\mathbf{D}_{\text{env}} + \mathbf{L}\mathbf{D}_{\text{act}}\mathbf{L}^T)$ via `pyscf_jk_from_ctx` (`phatpsy/vb_driver.py:2897`, `tools/validate_mc_pdft.py:388`).

During **OO-MC-PDFT**, spectator environment orbitals $\mathbf{C}_{\text{env}}$ (`204` or `135` cluster orbitals depending on site) are **strictly frozen**. Splitting the full-cluster terms algebraically into frozen-environment constants plus active-subspace variables yields **zero approximation** (bit-identical S1 energy and gradient) while speeding each iteration dramatically:

1. **Classical one-electron + Coulomb decomposition (`\mathbf{L}` back-projection):**
   With $\mathbf{D}_{\text{tot}} = \mathbf{D}_{\text{env}} + \mathbf{L}\mathbf{D}_{\text{act}}\mathbf{L}^T$:

    $$E_{\text{cl}}^{\text{S1}} = \underbrace{\Big(V_{nn,\text{full}} + \mathrm{Tr}(\mathbf{h}_{\text{full}}\mathbf{D}_{\text{env}}) + \frac{1}{2}\mathrm{Tr}(\mathbf{D}_{\text{env}}\mathbf{J}_{\text{full}}(\mathbf{D}_{\text{env}}))\Big)}_{E_{\text{env}}^{\text{cl}}\text{ (constant, computed ONCE)}} + \mathrm{Tr}\!\left(\mathbf{h}_{\text{act}}^{\text{cl}}\,\mathbf{D}_{\text{act}}\right) + \frac{1}{2}\mathrm{Tr}\!\left(\mathbf{D}_{\text{act}}\,\mathbf{J}_{\text{act}}(\mathbf{D}_{\text{act}})\right),$$

   where:
   - $\mathbf{h}_{\text{act}}^{\text{cl}} = \mathbf{L}^T \big(\mathbf{h}_{\text{full}} + \mathbf{J}_{\text{full}}(\mathbf{D}_{\text{env}})\big) \mathbf{L} = \tilde{\mathbf{h}}_{\text{embedded}} + \frac{1}{2}\mathbf{L}^T \mathbf{K}_{\text{full}}(\mathbf{D}_{\text{env}})\mathbf{L}$ (`k_env_act` is *already* computed at setup in `vb_driver.py:2901` and `validate_mc_pdft.py:390`!),
   - $\mathbf{J}_{\text{act}}(\mathbf{D}_{\text{act}}) = \mathbf{L}^T \mathbf{J}_{\text{full}}(\mathbf{L}\mathbf{D}_{\text{act}}\mathbf{L}^T)\mathbf{L}$ matches the **in-memory** active-subspace ERI tensor `embedded_ints.jk_matrices()` (modulo the tiny back-projection already built into `embed_from_full_integrals` — exact for `D_act` inside the active subspace when built in the embedded basis `nao_act <= 90`!).

2. **Grid precomputation for $\mathbf{C}_{\text{env}}$:**
   Compute and cache ONCE per geometry before iteration `0`:

    $$\rho_{\text{env}}(\mathbf{r}_g) = 2\sum_{b\in\text{env}}\psi_b(\mathbf{r}_g)^2, \qquad \nabla\rho_{\text{env}}(\mathbf{r}_g) = 4\sum_{b\in\text{env}}\psi_b(\mathbf{r}_g)\nabla\psi_b(\mathbf{r}_g)$$

   (`2 x 332,305` floats + `(3, 332,305)` = only `~10.6 MB` RAM!).
   On every subsequent OO iteration, only the **active-region** MOs (`\mathbf{L}\mathbf{C}_i, \mathbf{L}\mathbf{C}_a`, e.g., `20 + 11 = 31` orbitals on `NO/Ni4` instead of all `150+` cluster orbitals, and if AOs with negligible active-MO weight $|\max_p (\mathbf{L}\mathbf{C}_p)_\mu| < 10^{-10}$ on distant spectators are skipped per batch, only the ~`70` active+near AOs) are evaluated on the grid! Also cache the `STO6GAOEvaluator` AO values `chi_active_batch` in memory if RAM permits (`332k x 70 x 8 B = 186 MB`, `x 4` with `grad` = `744 MB`, or stream batch-by-batch cleanly in `2048`-point chunks as Stage 2b already does!).

### 4.2 Explicit Status of `pyscf_jk_from_ctx`

In Stage 2b (`phatpsy/vb_driver.py:2897–2898`, `tools/validate_mc_pdft.py:388–389`), when `ab_ints.nao > 90` (above the `phatpsy/chemisorption.py` `n_total_ao <= 90` ERI guard, such as the `15`-atom `NO/Ni(100)` cluster in `SZ`), the full-cluster Coulomb operator `coul_fn` and frozen exchange matrix `K_env_full` invoke `pyscf_jk_from_ctx(pyscf_ctx_ab, ...)`:
- **Inside the OO loop:** With the frozen-env S1 decomposition (§4.1), **`pyscf_jk_from_ctx` is NEVER called inside the OO iteration loop**: active Coulomb $\mathbf{J}_{\text{act}}(\mathbf{D}_{\text{act}})$ uses `embedded_ints.jk_matrices()` (or small active ERI `nao_act = 70 <= 90`), and `v_H_env` is folded once into $\mathbf{h}_{\text{act}}^{\text{cl}}$ at setup!
- **Setup call (`nao_full > 90`) — replacement plan vs retaining fallback:**
  The single setup call $\mathbf{J}_{\text{full}}(\mathbf{D}_{\text{env}})$ (`< 1 s`, executed once per geometry, zero PySCF inside `phatpsy/mc_pdft.py` itself) comes from the embedding/driver layer (`vb_driver.py`). There are two paths:
  - *Option J1 (proposed for initial OO-MC-PDFT validation):* Retain the single pre-loop `pyscf_jk_from_ctx(pyscf_ctx_ab, D_env)` setup call in `vb_driver.py` / `validate_oo_mc_pdft.py` (exactly as Stage 2b did, keeping `phatpsy/mc_pdft.py` 100% PySCF-free), while replacing the per-iteration `coul_fn` calls with in-memory `embedded_ints.jk_matrices()`.
  - *Option J2 (full zero-PySCF removal via `phatpsy/embedding.py` + `ROADMAP:245`):* Compute $\mathbf{h}_{\text{act}}^{\text{cl}}$ cleanly without `pyscf_jk_from_ctx` using `embed_polyatomic_in_environment` / exact two-center Coulomb `phatpsy/exact_2c_potentials.py` + multi-center nuclear/environment Coulomb (`ROADMAP:245` out-of-core / density-fitted J-builder for `ab_ints.nao > 90`). Scoping `ROADMAP:245` is tracked separately and already approved as its own design item.

### 4.3 Slab Wall-Time Model (Grounded in Stage 2b `mc_pdft_validation.json`)

Measured Stage 2b `block_d` single-point S1 wall times at `level=4` (`332k` points, `THREADS=1`): **`24.21–31.96 s`** per energy evaluation across the 4 `NO/Ni(100)` states (`NO_mol_tilted_S3`: `29.49 s` `tPBE`, `28.16 s` `ftPBE`; `NO_eta2_precursor`: `24.21 s`; `N_hollow_O_bridge`: `31.63 s`; `N_bridge_O_hollow`: `28.78 s`).

| Scheme (on `NO/Ni(100)`, `332k` pts, `THREADS=1`) | Setup (Once) | Per OO Iteration (Energy + Grad + Z-vec) | `12–15` Iters Est. Wall Time | Feasibility Note |
| :--- | ---: | ---: | ---: | :--- |
| **Naive S1 (no env caching, FD gradient over `~115` tangent dirs)** | `0 s` | `~3,000 s` (`> 50 min`) | `~10 hours/geom` | **Completely infeasible.** |
| **Analytic grad without frozen-env grid caching** | `~1 s` | `~38–48 s` (~`1.5x` S1 SP) | `~8–12 min/geom` | Slow for a 7-system slab validation pass. |
| **Analytic grad + frozen-env $\rho_{\text{env}}$ grid cache + pre-batched active AO eval** | `~20 s` | **`~6–9 s`** (eval only `~31` active/core MOs on grid + Z-vector `~0.5 s` + `embedded_ints` J `0.05 s`) | **`~1.5–2.5 min/geom`** (`~10–15 min` total for 5–7 slab systems) | Completely practical on local MacBook Pro (`THREADS=1`) and CI. |

*(RAM footprint for in-memory `chi_act` caching is `~744 MB`, vs streaming `2048`-pt batches at `< 5 MB` RAM with `~2x` AO eval overhead — streaming batch mode keeps peak RSS safe under `ubuntu-latest` `-n 4` workers and respects `ROADMAP:245` memory discipline.)*

---

## §5 Stability, Interpretability, and Spin-State Integrity

### 5.1 Collapse Risks & Non-Variational Behavior

Optimizing reference orbitals against an approximate density functional $E_{\text{ot}}$ (which is *not* bounded from below by the exact variational principle of a true Hamiltonian, especially when evaluating GGA densities constructed from a localized multiconfigurational $\Pi(\mathbf{r})$) introduces three concrete failure modes that must be monitored and bounded:

1. **Delocalization / Self-Interaction Over-Relaxation:** Under pure PBE-based on-top functionals (`tPBE`/`ftPBE`), kinetic-energy + exchange competition can tempt localized lone-pair or bonding orbitals to spill excessively onto neighbor atoms (even inside fixed masks if masks allow bond-neighbor AOs, e.g. `bond_local_lp` allows partner AOs across a bond or ligand shell), inflating $E_{\text{VB}}(\mathbf{C}_{\text{OO}})$ while pushing $E_{\text{MC-PDFT}}$ spuriously downward.
2. **`n_pi_clamped` / $R(\mathbf{r}) > 1$ Distortion (in `tPBE` vs `ftPBE`):** Wherever orbital relaxation alters $\mathbf{D}_1^{\text{act}}$/$R(\mathbf{r})$ significantly, regions with $R > 1$ (`zeta = 0` in `tPBE`, $C^2$ tail in `ftPBE`) or $\Pi_{\text{raw}} < 0$ can grow.
3. **CI Eigenstate Flip Along Soft Active Manifolds:** On `NO/Ni(100)` or `TS1`/`BIRAD`, large orbital changes could swap $S_0/S_1$ or $D_0/D_1$ root identity if the step size is unguarded.

### 5.2 Quantitative Drift Metrics & Hard Guardrails (Logged Per Calculation)

Every OO-MC-PDFT run must compute and record:
- **VB penalty incurred:** $\Delta E_{\text{VB}}^{\text{relax}} = E_{\text{VB}}(\mathbf{C}_{\text{OO}}) - E_{\text{VB}}(\mathbf{C}_{\text{VB}}^*)$ (for comparison with Stage 3b's `+110 to +132 mHa` 1-step `EO`/`TS1` VB rise!). Flag if $\Delta E_{\text{VB}}^{\text{relax}} > 0.25\text{ Ha}$ (`250 mHa`) on a molecular bond-local domain or `> 0.50 Ha` on an embedded cluster.
- **Mask-locality drift:** Per-orbital `own_atom_character` (`phatpsy/localized_vb.py:2033`) at $\mathbf{C}_{\text{OO}}$ minus $\mathbf{C}_{\text{VB}}^*$: log `max_own_atom_drift` and `rms_own_atom_drift`.
- **Natural-orbital occupation drift:** $\max_p |\eta_p(\mathbf{C}_{\text{OO}}) - \eta_p(\mathbf{C}_{\text{VB}}^*)|$ and entanglement change $\Delta S_{\text{vN}}$.
- **Quadrature diagnostics:** `min_pi_raw`, `n_pi_clamped`, fraction of density in $R > 1.15$, and `n_elec_integrated` drift (`|N_int - N_elec| < 1e-3`).
- **Spin integrity (Variant O1 guarantee):** Because $\mathbf{c}^*(\mathbf{C})$ remains a strict eigenstate of the spin-free $\hat{H}_{\text{CAS}}(\mathbf{C})$ inside the configured spin sector ($S=0$ for `EO -> AA` / `butadiene` / `benzene`; $S=3/2$ ferromagnetic `Ni4 + NO` for Block (d)), total $\langle \hat{S}^2 \rangle$ is **exact** by construction (no spin contamination in the wavefunction!), and per-atom Löwdin active Ni spin populations must be logged on `NO/Ni(100)` to ensure the $S=3/2$ `Ni2(-)/Ni3(+)` spin arrangement does not collapse into an unphysical Ni-to-NO charge-transfer basin during relaxation.

### 5.3 `tPBE` vs `ftPBE` Behavior Under Relaxation

Unrelaxed Stage 2b findings (`mc_pdft_validation.json`):
- **Absolute energy offset:** $E_{\text{tPBE}} - E_{\text{ftPBE}}$ is `+58.8 to +62.9 mHa` (`EO->AA`) and `+2825 to +2831 mHa` (`NO/Ni(100)`) because `ftPBE`'s spline shifts spin-polarization across $R \in [0.90, 1.15]$.
- **Unrelaxed Column A $|\Delta E_{\text{loc}}|$ spread:** Across Block (b), `|loc(tPBE) - loc(ftPBE)| <= 0.39 mHa`; across Block (d) `NO/Ni(100)`, `<= 1.87 mHa` (`72.55 vs 71.69`, `55.86 vs 53.99` -> prompt's `<= 1.9 mHa` figure confirmed!).
- **Unrelaxed Column B relative spread:** On `EO -> TS1` (`DZP`), `59.40` vs `57.85 kcal/mol` (`1.55 kcal/mol`); on Block (d) `N_bridge_O_hollow` vs `NO_mol_tilted_S3`, **`+5.20 mHa` (`0.141 eV`)** (`-7.9034` vs `-8.0448 eV`).
- **OO-MC-PDFT expectation:** Under orbital optimization, `ftPBE` provides a strictly smooth potential-energy surface and analytical gradient across $R=1$, whereas `tPBE`'s gradient kink at $R=1$ could introduce optimization hysteresis or widen the `tPBE`–`ftPBE` relative spread. The validation matrix must run `ftPBE` cleanly across all blocks and also measure `OO-tPBE` vs `OO-ftPBE` on Block (b) and Block (d) to verify whether optimization narrows or widens the functional spread!

### 5.4 Enhanced Spatial Interpretability

Reusing `VolumetricGrid.to_cube(...)` (`phatpsy/volumetric.py`), OO-MC-PDFT provides **differential real-space diagnostics** comparing $\mathbf{C}_{\text{OO}}$ directly against $\mathbf{C}_{\text{VB}}^*$:
- $\Delta\rho_{\text{OO}}(\mathbf{r}) = \rho(\mathbf{r}; \mathbf{C}_{\text{OO}}) - \rho(\mathbf{r}; \mathbf{C}_{\text{VB}}^*)$: directly images where orbital delocalization moves electron density out of bond-local pockets into bonding/antibonding tails (explaining the Column A relaxation mechanism in 3D).
- $\Delta R_{\text{OO}}(\mathbf{r}) = R(\mathbf{r}; \mathbf{C}_{\text{OO}}) - R(\mathbf{r}; \mathbf{C}_{\text{VB}}^*)$ and standard $R(\mathbf{r}),\,\rho\varepsilon_{\text{ot}}(\mathbf{r})$ maps.

---

## §6 Combination Contract and Shared Infrastructure with Stage 3c

### 6.1 Option C1 Stands Unchanged (Strict Non-Summation)

Consistent with `docs/development/pair-domain-pt2-design-note.md` §6 and Jack's Stage 2b/3a rulings:
- **Option C1:** **OO-MC-PDFT** and **pair-domain PT2** (both unrelaxed Stage 3b and any future Stage 3c PT2 orbital-feedback method) are **strictly distinct, competing dynamic-correlation alternatives**, **never summed**. Adding $E_{\text{OO-MC-PDFT}} + \Delta E^{\text{PT2}}$ would double-count dynamic electron correlation.
- Notice also **Option C3** (using OO-MC-PDFT orbitals as the input reference to pair-domain PT2) is **not** proposed here; if ever reconsidered after reassessment, it would require its own separate design note and baseline test.

### 6.2 Shared Infrastructure Opportunities with Stage 3c (Zero Implementation Coupling)

| Shared Component | Location / Pattern | Used by OO-MC-PDFT | Used by Stage 3c PT2 Feedback | Coupling Discipline |
| :--- | :--- | :--- | :--- | :--- |
| **Masked manifold & tangent pull-back** | `MaskedVB`, `HorizontalTangentSpace`, `_riemannian_proj_T` (`phatpsy/localized_vb.py`) | Yes (exact reverse-mode) | Yes (horizontal tangent basis) | Reuse existing `localized_vb.py` primitives; neither method imports the other. |
| **Generic trust-region Riemannian optimizer** | New shared helper or `riemannian_trust_optimize(...)` in `phatpsy/localized_vb.py` | Minimizes $(E_{\text{PDFT}}, \mathbf{g}_{\text{PDFT}}^{\mathcal{M}})$ via objective callback | Minimizes $(E_{\text{PT2}}, \mathbf{g}_{\text{PT2}}^{\mathcal{M}})$ via objective callback | Callback interface `fn(x) -> (E, g_M, meta)` — zero cross-imports between `mc_pdft.py` and `pair_domain_pt2.py`. |
| **Drift & state-tracking diagnostics** | `own_atom_character`, $\Delta E_{\text{VB}}^{\text{relax}}$, $\lvert\langle \Psi_0^{(k)}\mid\Psi_0^{(k-1)}\rangle\rvert$ | Logged every step / summary | Logged every step / summary | Identical schema keys allow apples-to-apples reassessment. |
| **Column A / Column B 207-entry validation harness** | Separate validation scripts (`tools/validate_oo_mc_pdft.py` vs Stage 3c) | Outputs matching Block (a)–(e) schema | Outputs matching Block (a)–(e) schema | Independent `.json` datasets (`mc_pdft_validation.json` remains frozen!). |

---

## §7 Validation Matrix and Post-Reassessment Rubric

### 7.1 Required Validation Checks (All Run at `THREADS=1`, Frozen Datasets Untouched)

All OO-MC-PDFT validation outputs go to a **new** dataset file (e.g. `data/diagnostics/oo_mc_pdft_validation.json`) leaving `correlation_remainder.json`, `bovb_breathing_leg.json`, `mc_pdft_validation.json`, and `pair_domain_pt2_validation.json` read-only and untouched.

1. **Defaults-off bit-identity gate:** When `mc_pdft_functional=None` or `mc_pdft_optimize_orbitals=False`, every SCF/VB/MC-PDFT energy, gradient, and test result must be bit-identical (`0.0` diff) to `origin/master`.
2. **Column A (same-basis $\Delta E_{\text{OO-PDFT}}^{\text{loc}} = |E_{\text{OO-MC-PDFT}}^{\text{VB}} - E_{\text{OO-MC-PDFT}}^{\text{CAS}}|$ across Blocks (a)–(e) vs Stage 2b unrelaxed values):**
   - **Block (a) null (`56` diatomics):** All entries must remain `< 1.0 kcal/mol` (`1.5936 mHa`), preserving smooth, size-consistent dissociation curves (`H2`, `LiH`, `HF`, `N2`, `CO`, `NO`).
   - **Block (b) (`EO -> AA`, `10` entries):** Compare OO $|\Delta E_{\text{PDFT}}^{\text{loc}}|$ vs unrelaxed Stage 2b (`17.0–37.2 mHa`) and test whether the `EO -> TS1` Column A barrier gap closes below the ruled **`< 2.0 kcal/mol` bar** (from `-5.96 / -7.20 kcal/mol`).
   - **`smooth_pes_eo_ts1` (`5`-pt linear path, `DZ`):** Measure `max |d2 E / ds2|` (`max_d2_mha`) to verify $C^2$ continuity without root-flip jumps or grid noise spikes (compare against Stage 3b's `5.36 mHa` at unrelaxed `tier_1`).
   - **Block (c) (`28` weak pairs):** Verify zero unphysical attraction artifact and size-consistent asymptotic decay at `R = 10–12 Bohr` (`<= 0.05 mHa` residual localization gap matching or improving Stage 2b's `0.0000–0.0432 mHa`).
   - **Block (d) (`NO/Ni(100)`, `7` slab entries, S1 `level=4`):** Confirm `Ni_bulk`/`Ni_slab` remain `0.0000 mHa`, measure $|\Delta E_{\text{PDFT}}^{\text{loc}}|$ reduction vs Stage 2b (`54.0–72.6 mHa`), and record `NO` relative energetics.
   - **Block (e) (`butadiene`/`benzene`, `DZ`/`DZP`):** Measure $|\Delta E_{\text{PDFT}}^{\text{loc}}|$ reduction vs Stage 2b (`31.3–61.3 mHa`).
3. **Column B (External Benchmarks — Reported Strictly Separately from Column A):**
   - **`EO -> TS1` barrier (`DZ`, `DZP`):** Does OO-`ftPBE`/`tPBE` stay near experiment / CCSD(T) (`~55–57 kcal/mol`, preserving Stage 2b's `57.85 / 59.40 kcal/mol`) OR overshoot upward (like PT2's `60.73 kcal/mol`) once orbitals relax?
   - **Block (a) $D_e$ (`N2`, `CO`, `NO`, `H2`, `HF`, `LiH`, `H2O`):** Check whether OO relaxation preserves Stage 2b's improved bond dissociation energies.
   - **Block (d) `NO/Ni(100)` surface energetics:** Explicitly diagnose whether orbital relaxation tames the large unrelaxed Stage 2b shift (`NO_mol_C4v_S3` at `-7.11/-7.13 eV` and `N_hollow_O_bridge` at `-9.95/-10.00 eV` vs `NO_mol_tilted_S3` under unrelaxed `tPBE`/`ftPBE`, compared to bare VB `+2.17` / `-1.88 eV`) or confirms a GGA spin/chemisorption functional artifact on `Ni4`.

### 7.2 Post-Reassessment Decision Matrix (Informing Jack's Build-Order Ruling)

| Criterion for Reassessment | Stage 2b Unrelaxed MC-PDFT | Stage 3b Unrelaxed PT2 | **OO-MC-PDFT *(if validated)*** | **Stage 3c PT2 Feedback** | **Stage 4 SD-BOVB / Stage 5 PPP** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Channel Targeted** | `(A)` + real-space `E_ot` (unrelaxed `(B)`) | `(A)` pair-additive 2-RDM (`tier_1`) | **`(B)` via $T+V+J+E_{\text{ot}}$ + real-space `(A)`** | **`(B)` via PT2 gradient + `(A)`** | Relaxed domains (`SD-BOVB`) / $\pi$-PPP (Block (e)) |
| **Known Column A Status (`EO->TS1` `DZP` gap)** | `-7.07` (`tPBE`) / `-7.20 kcal/mol` (fails `<2.0` bar) | `-3.01 kcal/mol` (fails `<2.0` bar) | **Target: `< 2.0 kcal/mol`** | **Target: `< 2.0 kcal/mol`** | Strict BOVB failed (`-4.00 kcal/mol`); SD-BOVB untested |
| **Known Column B `EO->TS1` (`DZP`, target `~55–57`)** | `59.40` / `57.85 kcal/mol` | `60.73 kcal/mol` (overshoots) | **To measure cleanly** | Risk of overshooting `> 60` (VB rises, PT2 lowers) | Unknown |
| **Block (d) `NO/Ni(100)` Slab Behavior** | `24–32 s`/geom S1; smooth; `|\Delta E_loc| = 54–73 mHa` | `90–104 s`/geom; **1-step gradient safeguarded (`min_denom=1e-3 Ha`)** | **Denominator-free; `~1.5–2.5 min`/geom** | Blocked by intruder denominators unless shifted | Untested on `Ni4` |
| **Implementation Complexity** | Landed (`1,175` lines) | Landed (`1,870` lines) | Moderate (`~400–600` lines: `v_xc` + Z-vector + TR-LBFGS reuse) | High (3-RDM/4-RDM + Z-vector + shift/intruder tuning) | New domain/PPP coupling architecture |

If **OO-MC-PDFT** closes the Column A `< 2.0 kcal/mol` barrier gap while preserving Column B accuracy (`~55–57 kcal/mol`) and clean `NO/Ni(100)` slab stability, it resolves `(B)` across Blocks (b), (d), and (e) without PT2 intruder fragility. Conversely, if GGA self-interaction or Ni spin-state bias degrades Column B on Block (d) or Block (b), **Stage 3c** (with intruder-protected PT2 feedback) or **Stage 4 SD-BOVB** remains cleanly positioned to lead.

---

## §8 Decisions for Jack & Failure-Mode Register

### 8.1 Decisions Required from Jack Before OO-MC-PDFT Implementation

1. **CI coefficient response during orbital optimization (§1.3):**
   Approve **Variant O1** (keep $\mathbf{c}$ as the exact eigenstate of $\hat{H}_{\text{CAS}}(\mathbf{C})$ + solve the Handy–Schaefer Z-vector equation for exact analytic $\mathrm{d}E_{\text{MC-PDFT}}/\mathrm{d}\mathbf{x}$ — proposed default), OR request **Variant O2** (joint optimization of $(\mathbf{C}, \mathbf{c})$ against $E_{\text{MC-PDFT}}$, saving the Z-vector solve at the cost of documented CI-weight/determinant collapse risk), OR allow unrelaxed-CI alternation (not recommended due to gradient non-conservation on multireference `TS1`/`NO`).
2. **Primary OO-MC-PDFT functional (§1.2(c), §5.3):**
   Approve **`ftPBE`** as the primary OO functional (C² smooth across $R=1$, singularity-free analytic orbital derivative) with `OO-tPBE` measured only diagnostically on Block (b)/(d) using explicit $\tilde{\zeta}$-floor clamping — OR require full parity support for both `ftPBE` and `tPBE` in the optimizer (cost: extra line-search robustness work for `tPBE`'s $R=1$ gradient discontinuity).
3. **Implementation phasing — diagnostic gate first vs full optimizer in one PR:**
   Approve a **two-step implementation** (matching Stage 3b/3c discipline: **Step A** adds analytic $\nabla_{\mathbf{x}} E_{\text{MC-PDFT}}$ + FD `< 1e-7` verification + 1-step trust diagnostic on `EO`, `TS1`, `butadiene`, `NO_mol_tilted_S3` to measure $\|\mathbf{g}_{\text{PDFT}}^{\mathcal{M}}\|$ and initial $\Delta E_{\text{1-step}}$ immediately; **Step B** builds the full iterative OO-MC-PDFT loop & 207-entry validation if Step A confirms healthy relaxation direction) — OR implement full iterative OO-MC-PDFT in a single implementation PR (`~400–600` lines + full validation run).
4. **Orbital masks during OO relaxation (§2.2):**
   Approve keeping `MaskedVB` masks (`bond_local_lp`, etc.) **strictly fixed** during OO-MC-PDFT (proposed default — isolates orbital relaxation within VB domains cleanly from Stage 4 `SD-BOVB` domain expansion), OR authorize testing relaxed/1-hop masks inside OO-MC-PDFT now.
5. **Slab `pyscf_jk_from_ctx` setup fallback (§4.2):**
   Approve **Option J1** for initial OO validation (eliminate `pyscf_jk_from_ctx` inside every OO iteration via the frozen-environment S1 decomposition, while keeping the 1-time pre-loop `pyscf_jk_from_ctx` call for `ab_ints.nao > 90` in `vb_driver.py` / validation script so `phatpsy/mc_pdft.py` stays 100% PySCF-free), OR block OO slab validation until `ROADMAP:245` / a zero-PySCF Level E3 full-cluster J-builder lands first (**Option J2**).
6. **Combination contract with Stage 3c PT2 (§6.1):**
   Confirm **Option C1 unchanged** (OO-MC-PDFT and pair-domain PT2 remain strictly separate, competing opt-in methods — never summed), or scope Option C3 (handing OO-MC-PDFT orbitals to PT2) for a later study.
7. **YAML / CLI / API exposure (`mc_pdft_optimize_orbitals`):**
   Approve additive defaults-off flag `mc_pdft_optimize_orbitals: bool = False` on `ControlConfig` (`mc_pdft_functional=None` and `mc_pdft_optimize_orbitals=False` bit-identical to `origin/master`), exposing `--mc-pdft-optimize-orbitals` on CLI + REST `/vb` parity only after Step B validation passes.

### 8.2 Technical Failure Modes & Verification Controls

| Failure Mode | Mechanism | Detection / Mitigation Built Into Design |
| :--- | :--- | :--- |
| **`tPBE` gradient discontinuity at $R = 1$** | $\mathrm{d}\tilde{\zeta}/\mathrm{d}R \to -\infty$ as $R \to 1^-$ and zero slope for $R > 1$. | Use $C^2$-smooth `ftPBE` as primary OO functional (§1.2(c)); clamp $\tilde{\zeta} \ge 10^{-8}$ and verify against central FD before optimization. |
| **Non-variational over-relaxation / delocalization** | GGA exchange prefers diffuse densities over localized lone-pair/bond orbitals. | Fixed `MaskedVB` masks (§2.2), trust-region radius $r_{\text{trust}} \le 0.25\text{ rad}$ (§2.1), logged $\Delta E_{\text{VB}}^{\text{relax}}$ and `own_atom_character` drift (§5.2). |
| **Unrelaxed slab `-7.1` / `-10.0 eV` Block (d) bias** | Stage 2b unrelaxed `NO_mol_C4v_S3` and `N_hollow_O_bridge` drop steeply vs `NO_mol_tilted_S3` in S1/S2. | Measure full Block (d) energetics and $S=3/2$ Ni spin populations after OO relaxation to distinguish non-stationarity from GGA spin/chemisorption bias. |
| **Grid-noise stalling in L-BFGS line search** | Becke–Lebedev quadrature error (`~10^{-5} Ha` on `Ni4` at `level=4`) limits gradient precision. | Fixed `MolecularGrid` object throughout optimization + conservative convergence target `gtol_inf = 1e-5 Ha/rad`, `etol = 1e-6 Ha`, and optional `level=4` unpruned check. |
| **Memory exhaustion on `NO/Ni(100)` (`332k` pts)** | Caching full AO value+gradient grids for 15 atoms exceeds `700 MB` per worker. | Stream `STO6GAOEvaluator` in `2048`-point batches (`< 10 MB` scratch RAM), caching only tiny `rho_env` / `grad_rho_env` (`~10.6 MB` total). |

---

## §9 References

1. G. Li Manni, R. K. Carlson, S. Luo, D. Ma, J. Olsen, D. G. Truhlar, and L. Gagliardi, "Multiconfiguration Pair-Density Functional Theory," *J. Chem. Theory Comput.* **10**, 3669–3680 (2014).
2. R. K. Carlson, D. G. Truhlar, and L. Gagliardi, "Multiconfiguration Pair-Density Functional Theory: A Fully Translated Gradient Approximation and Its Performance for Transition Metal Dimers and the Spectroscopy of $\text{Re}_2\text{Cl}_8^{2-}$," *J. Chem. Theory Comput.* **11**, 4077–4085 (2015).
3. A. M. Sand, C. E. Hoyer, D. G. Truhlar, and L. Gagliardi, "State-interaction pair-density functional theory," *J. Chem. Phys.* **149**, 024106 (2018); and A. M. Sand, D. G. Truhlar, and L. Gagliardi, "Efficient algorithm for multiconfiguration pair-density functional theory with application to the heterolytic dissociation energy of ferrocene," *J. Chem. Phys.* **146**, 034101 (2017).
4. T. R. Scott, M. R. Hermes, A. M. Sand, M. S. Oakley, D. G. Truhlar, and L. Gagliardi, "Analytic Gradients for State-Averaged Multiconfiguration Pair-Density Functional Theory," *J. Chem. Theory Comput.* **16**, 1538–1547 (2020).
5. N. C. Handy and H. F. Schaefer III, "On the evaluation of analytic energy derivatives for correlated wave functions," *J. Chem. Phys.* **81**, 5031–5033 (1984).
6. O. Treutler and R. Ahlrichs, "Efficient molecular numerical integration schemes," *J. Chem. Phys.* **102**, 346–354 (1995).
7. A. D. Becke, "A multicenter numerical integration scheme for polyatomic molecules," *J. Chem. Phys.* **88**, 2547–2553 (1988).
8. V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere of the 131st algebraic order of accuracy," *Dokl. Math.* **59**, 477–481 (1999).
