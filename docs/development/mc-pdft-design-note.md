# Stage 2a Design Note: MC-PDFT on Localized VB Wavefunctions (Head Track)

**Status:** Design proposal — written prior to any MC-PDFT code (2026-12-08).
**Plan of record:** `docs/development/dynamic-correlation-build-plan.md` (§2 Stage 2, §1 `(A)/(B)` channel discipline, §4 common gates).
**Base:** `origin/master` `9cc6917` (`Merge pull request #66`).
**Governance:** Design only — **zero implementation code, prototypes, or fitted parameters**. Stage 2b implementation does not start until Jack approves this design note.

---

## §0 Context, Ruling, and Attribution Boundary

Following the completed Stage 1 BOVB breathing-leg measurement (`PR #65`, `2ef1d62`, `data/diagnostics/bovb_breathing_leg.json`), Jack ruled on Dec 8, 2026 (`docs/development/dynamic-correlation-build-plan.md` §0) that **MC-PDFT moves to the top of the build order (Stage 2, head track)**, with pair-domain PT2 (Stage 3) running in parallel, SD-BOVB (Stage 4) moved down, PPP (`ROADMAP:243`, Stage 5) parked with its integration question open, all held options remaining in play, and an explicit **post-MC-PDFT reassessment gate** before Stages 4–5 proceed.

**Why MC-PDFT leads after Stage 1:** Stage 1 established that strict intra-domain L-BOVB breathing recovers only `0.1%–17.0%` of $|\Delta E_{\text{corr}}|$ on Block (b) `EO`/`TS1`/`BIRAD`/`AA` (leaving the `EO -> TS1` barrier gap at `-5.251 kcal/mol` `DZ` / `-4.002 kcal/mol` `DZP` vs the `< 2.0 kcal/mol` bar) and `8.3%` on well-sampled `NO_mol_tilted_S3` (`W_samp = 0.9472`). The dominant `(B)` remainder (`-16.2` to `-39.4 mHa` on Block (b), `-36.8` to `-65.8 mHa` on Block (e)) is inter-domain orbital delocalization, which an on-top pair-density functional evaluates continuously in real space without respecting orbital-domain boundaries as walls.

!!! note "Attribution Boundary"
    Jack's Dec 8, 2026 ruling establishes the track order, parallel PT2 scheduling, post-MC-PDFT reassessment gate, and non-exclusion of all held options. All technical choices below — functional selection (`tPBE` and `ftPBE`), spin-polarized kernel backend, Becke–Lebedev quadrature grid, embedded-slab treatment, validation matrix, and open-question framing — are **this design note's proposal** for Jack's review and approval before Stage 2b begins.

---

## §1 Energy Expression and No-Double-Counting Contract

MC-PDFT (Li Manni et al., *J. Chem. Theory Comput.* **2014**, *10*, 3669–3680) is a **non-self-consistent post-MCSCF / post-VB energy functional** evaluated from the converged `MaskedVB` reference wavefunction's 1-RDM and on-top pair density $\Pi(\mathbf{r})$.

### 1.1 All-Electron Molecular Systems (Blocks (a), (b), (c), (e))

Given the converged `MaskedVB` orthonormal orbitals $(\mathbf{C}_i, \mathbf{C}_a)$ and active-space 1-RDM $\mathbf{D}_1^{\text{act}}$ and 2-RDM $\mathbf{\Gamma}^{\text{act}}$ (`solve_active_rdm12` in `phatpsy/correlation_remainder.py`), form the total spin-summed AO 1-RDM:

$$\mathbf{D} = \mathbf{D}^{\text{inact}} + \mathbf{D}^{\text{act}} = 2\,\mathbf{C}_i \mathbf{C}_i^T + \mathbf{C}_a \mathbf{D}_1^{\text{act}} \mathbf{C}_a^T.$$

The exact MC-PDFT total energy is:

$$E_{\text{MC-PDFT}} = V_{nn} + \underbrace{\mathrm{Tr}(\mathbf{h}\,\mathbf{D})}_{T[\mathbf{D}] + V_{ne}[\mathbf{D}]} + \underbrace{\frac{1}{2}\,\mathrm{Tr}\!\left(\mathbf{D}\,\mathbf{J}(\mathbf{D})\right)}_{J[\rho]} + E_{\text{ot}}\!\left[\rho, \Pi, \nabla\rho, \nabla\Pi\right].$$

**No-double-counting rule (stated plainly):**
- The kinetic energy $T[\mathbf{D}]$, nuclear-electron attraction $V_{ne}[\mathbf{D}]$, nuclear repulsion $V_{nn}$, and classical Coulomb energy $J[\rho]$ are computed **analytically** from the existing AO matrices (`ints.h`, `ints.vnn`, `ints.jk_matrices()[0]`) — zero quadrature error enters $T$, $V_{ne}$, or $J$.
- The **entire wavefunction two-electron exchange and correlation energy** (both inactive-inactive, inactive-active, and active-active HF exchange plus active-space 2-RDM cumulant correlation) is **replaced** by $E_{\text{ot}}[\rho, \Pi, \nabla\rho, \nabla\Pi]$ — **never added to** $E_{\text{VB}}$.
- Inactive (frozen-core and localized spectator) orbitals enter **all three electronic terms**: $\mathbf{D}^{\text{inact}} = 2\,\mathbf{C}_i\mathbf{C}_i^T$ enters $\mathrm{Tr}(\mathbf{h}\mathbf{D})$ and $J[\rho]$, and contributes to $\rho(\mathbf{r})$ and $\Pi(\mathbf{r})$ as specified in §2.

### 1.2 Embedded Ni Slab Systems (Block (d), `exact_backprojected`)

In `phatpsy/correlation_remainder.py` (`_build_embedded_slab_integrals`, lines 2050–2115), `embed_from_full_integrals(..., mode="exact_backprojected")` folds the frozen environment orbitals $\mathbf{C}_{\text{env}}$ (active-atom frozen cores + spectator-atom occupied RHF orbitals) into `ints.h` (adding $2\mathbf{J}_{\text{env}} - \mathbf{K}_{\text{env}}$) and `ints.vnn` (adding $E_{\text{env}}$, which includes exact HF exchange on the environment). Evaluating $E_{\text{ot}}[\rho_{\text{act}}, \Pi_{\text{act}}]$ directly on top of `ints.h` and `ints.vnn` would therefore **mix** exact HF exchange on the environment/env-active interaction with on-top DFT exchange on the active subsystem.

Two clean embedded formulations are available; **Option S1 is proposed as primary**, with **Option S2** noted as an open alternative for Jack (§7):

- **Option S1 — Full-cluster bare-nucleus MC-PDFT (Primary proposal):** Reconstruct the full cluster 1-RDM $\mathbf{D}_{\text{tot}} = 2\,\mathbf{C}_{\text{env}}\mathbf{C}_{\text{env}}^T + \mathbf{D}_{\text{act}}^{\text{full}}$ on the full `ab_ints` bare-nucleus Hamiltonian (using the already-available `pyscf_ctx_ab` and back-projected active orbitals $\mathbf{L}\mathbf{C}_i, \mathbf{L}\mathbf{C}_a$), compute $T + V_{ne} + J[\mathbf{D}_{\text{tot}}]$ analytically via PySCF's J-build (`get_j`, avoiding any $O(N_{\text{total}}^4)$ ERI tensor), and evaluate $E_{\text{ot}}[\rho_{\text{tot}}, \Pi_{\text{tot}}]$ on the full cluster grid. This eliminates all HF/DFT exchange mixing and treats `Ni_bulk`, `Ni_slab`, and `NO/Ni4/Ni9(100)` uniformly.
- **Option S2 — Frozen-density subsystem embedding ($\Delta E_{\text{ot}}$):** Keep the frozen environment energy $E_{\text{env}}^{\text{HF}}$ fixed, subtract the env-active HF exchange $-\mathrm{Tr}(\mathbf{D}_{\text{act}}\mathbf{K}_{\text{env}})$ from the embedded core, and add $\Delta E_{\text{ot}} = E_{\text{ot}}[\rho_{\text{tot}}, \Pi_{\text{tot}}] - E_{\text{ot}}[\rho_{\text{env}}, \Pi_{\text{env}}]$.

---

## §2 Reference Wavefunction, $\rho(\mathbf{r})$, and $\Pi(\mathbf{r})$

### 2.1 Reuse and Extension of `solve_active_rdm12`

`solve_active_rdm12` (`phatpsy/correlation_remainder.py:459–512`) already computes and returns `Ci`, `Ca`, `dm1a_act`, `dm1b_act`, `dm1_act`, `dm2_act`, `Da`, and `Db` from any converged `MaskedVB` state. Stage 2b reuses `solve_active_rdm12` directly without modifying `MaskedVB` or any SCF/VB solver.

At each quadrature point $\mathbf{r}_g$ ($g = 1, \dots, N_g$), let $\chi_\mu(\mathbf{r}_g)$ and $\nabla\chi_\mu(\mathbf{r}_g)$ be the STO-6G AO values and Cartesian gradients (evaluated deterministically via `pyscf.dft.numint.eval_ao(mol, coords, deriv=1)` on the same STO-6G `pyscf_ctx` already constructed by `sto_ng_ao_integrals`), and transform to the occupied MO values:

$$\phi_k^{\text{inact}}(\mathbf{r}_g) = \sum_\mu \chi_\mu(\mathbf{r}_g) C_{\mu k}^{\text{inact}}, \qquad \phi_p^{\text{act}}(\mathbf{r}_g) = \sum_\mu \chi_\mu(\mathbf{r}_g) C_{\mu p}^{\text{act}},$$

with identical transforms for $\nabla\phi_k^{\text{inact}}(\mathbf{r}_g)$ and $\nabla\phi_p^{\text{act}}(\mathbf{r}_g)$.

### 2.2 Total Density $\rho(\mathbf{r})$ and Gradient $\nabla\rho(\mathbf{r})$

$$\rho_{\text{inact}}(\mathbf{r}) = 2 \sum_{k=1}^{n_i} \left[\phi_k^{\text{inact}}(\mathbf{r})\right]^2, \qquad \rho_{\text{act}}(\mathbf{r}) = \sum_{p,q=1}^{n_a} D_{pq}^{\text{act}}\,\phi_p^{\text{act}}(\mathbf{r})\,\phi_q^{\text{act}}(\mathbf{r}), \qquad \rho(\mathbf{r}) = \rho_{\text{inact}}(\mathbf{r}) + \rho_{\text{act}}(\mathbf{r}),$$

with analytic gradient:

$$\nabla\rho(\mathbf{r}) = 4 \sum_{k=1}^{n_i} \phi_k^{\text{inact}}(\mathbf{r})\,\nabla\phi_k^{\text{inact}}(\mathbf{r}) + 2 \sum_{p,q=1}^{n_a} D_{pq}^{\text{act}}\,\phi_p^{\text{act}}(\mathbf{r})\,\nabla\phi_q^{\text{act}}(\mathbf{r}).$$

(On embedded slabs under Option S1, the frozen environment orbitals $\mathbf{C}_{\text{env}}$ are included identically in the doubly-occupied inactive sum.)

### 2.3 Exact On-Top Pair Density $\Pi(\mathbf{r})$ and Gradient $\nabla\Pi(\mathbf{r})$

Following Li Manni et al. (*J. Chem. Theory Comput.* **2014**, *10*, 3669) and Carlson et al. (*J. Chem. Theory Comput.* **2015**, *11*, 4077), for a wavefunction with doubly-occupied inactive orbitals and a correlated active space with spin-summed 2-RDM $\Gamma_{pqrs}^{\text{act}} = \langle \hat{e}_{pqrs} \rangle$ (PySCF's `make_rdm12` convention, where $\frac{1}{2}\sum_{pqrs}\Gamma_{pqrs}(pq|rs)$ is the active two-electron energy):

$$\Pi(\mathbf{r}) = \underbrace{\frac{1}{4}\rho_{\text{inact}}(\mathbf{r})^2}_{\text{inact–inact}} + \underbrace{\frac{1}{2}\rho_{\text{inact}}(\mathbf{r})\,\rho_{\text{act}}(\mathbf{r})}_{\text{inact–act}} + \underbrace{\frac{1}{2}\sum_{p,q,r,s=1}^{n_a} \Gamma_{pqrs}^{\text{act}}\,\phi_p^{\text{act}}(\mathbf{r})\,\phi_q^{\text{act}}(\mathbf{r})\,\phi_r^{\text{act}}(\mathbf{r})\,\phi_s^{\text{act}}(\mathbf{r})}_{\Pi_{\text{act}}(\mathbf{r})}.$$

Its analytic gradient (required for `ftPBE`) is obtained by applying the product rule term-by-term:

$$\nabla\Pi(\mathbf{r}) = \frac{1}{2}\rho_{\text{inact}}\nabla\rho_{\text{inact}} + \frac{1}{2}\left(\rho_{\text{inact}}\nabla\rho_{\text{act}} + \rho_{\text{act}}\nabla\rho_{\text{inact}}\right) + 2 \sum_{p,q,r,s=1}^{n_a} \Gamma_{pqrs}^{\text{act}}\,\left(\nabla\phi_p^{\text{act}}\right)\phi_q^{\text{act}}\phi_r^{\text{act}}\phi_s^{\text{act}},$$

using the symmetry $\Gamma_{pqrs}^{\text{act}} = \Gamma_{qprs}^{\text{act}} = \Gamma_{rspq}^{\text{act}}$ for real orbitals.

**Verification check (exact closed-shell identity):** For any single closed-shell determinant ($\mathbf{D}_1^{\text{act}} = 2\mathbf{I}$ or $n_a = 0$), $\Pi(\mathbf{r}) = \frac{1}{4}\rho(\mathbf{r})^2$ identically ($R(\mathbf{r}) \equiv 1$ everywhere). For a single high-spin open-shell determinant with $n_\alpha > n_\beta$ ($\mathbf{D}_1^{\text{act},\alpha} = \mathbf{I}, \mathbf{D}_1^{\text{act},\beta} = \mathbf{0}$), $\Pi(\mathbf{r}) = \rho_\alpha(\mathbf{r})\rho_\beta(\mathbf{r})$ identically ($R(\mathbf{r}) = 4\rho_\alpha\rho_\beta / \rho^2 \in [0, 1]$). Both identities will be unit-tested to $< 10^{-13}$ in Stage 2b.

**Cost of $\Pi_{\text{act}}(\mathbf{r})$ on `CAS(11,11)` (Ni slab):**
For $n_a = 11$, $n_a^2 = 121$ and $n_a^4 = 14{,}641$. Forming the active pair-product matrix $P_{g,(pq)} = \phi_p^{\text{act}}(\mathbf{r}_g)\phi_q^{\text{act}}(\mathbf{r}_g)$ in grid batches of $B = 2{,}048$ points and contracting via a single BLAS DGEMM `Q = P @ Gamma.reshape(121, 121)` followed by `Pi_act = 0.5 * sum(P * Q, axis=1)` costs only $2 \times 2{,}048 \times 121^2 \approx 6.0 \times 10^7$ FLOPs per batch — under **0.05 s per 10,000 grid points** single-threaded (`THREADS=1`) and ~2 MB peak memory. For a 16-atom Ni cluster with $N_g \approx 1.5 \times 10^5$ grid points, total $\Pi(\mathbf{r})$ + $\nabla\Pi(\mathbf{r})$ evaluation takes **< 3 seconds** single-threaded.

### 2.4 On-Top Ratio $R(\mathbf{r})$ and Numerical Handling

Define the dimensionless on-top ratio:

$$R(\mathbf{r}) = \frac{4\,\Pi(\mathbf{r})}{\rho(\mathbf{r})^2}.$$

- **Low-density cutoff:** Where $\rho(\mathbf{r}) \le \rho_{\min} = 10^{-12}\text{ Bohr}^{-3}$, set $\varepsilon_{\text{ot}}(\mathbf{r}) = 0$ and $R(\mathbf{r}) = 1$ (explicit recorded parameter, matching PySCF/OpenMolcas conventions).
- **Negative $\Pi(\mathbf{r})$ from tiny numerical noise:** Clamp $\Pi(\mathbf{r}) \ge 0$ (any $\Pi < -10^{-10}$ triggers a diagnostic warning).
- **Regime $R(\mathbf{r}) > 1$:** Exact correlated wavefunctions can locally exhibit $R(\mathbf{r}) > 1$ (typically in low-density nodal/tail regions or near bond midpoints with strong ionic character). Under `tPBE`, $R > 1$ is clamped to $R = 1$ ($\tilde{\zeta} = 0$, closed-shell limit). Under `ftPBE`, the $C^2$-smooth fifth-order polynomial transition in $R \in [R_0, R_1] = [0.90, 1.15]$ (Carlson et al., *J. Chem. Theory Comput.* **2015**, *11*, 4077) maps $R \ge 1.15$ smoothly to $\tilde{\zeta} = 0$ and $\nabla\tilde{\zeta} = 0$.

---

## §3 Functional Choice and Kernel Backend

### 3.1 Proposed Functionals: Both `tPBE` and `ftPBE` (Published Definitions, Zero Refitting)

This design proposes implementing **both** standard published Gagliardi/Truhlar-school on-top functionals side by side in Stage 2b, with **`tPBE` as the primary reference** and **`ftPBE` as the smooth-translation companion**:

1. **`tPBE` (Translated PBE — Li Manni et al., *J. Chem. Theory Comput.* **2014**, *10*, 3669–3680):**

    $$\tilde{\zeta}(\mathbf{r}) = \begin{cases} \sqrt{1 - R(\mathbf{r})}, & R(\mathbf{r}) \le 1, \\ 0, & R(\mathbf{r}) > 1, \end{cases}$$

    $$\tilde{\rho}_\alpha = \frac{\rho}{2}(1 + \tilde{\zeta}), \qquad \tilde{\rho}_\beta = \frac{\rho}{2}(1 - \tilde{\zeta}), \qquad \nabla\tilde{\rho}_\alpha = \frac{\nabla\rho}{2}(1 + \tilde{\zeta}), \qquad \nabla\tilde{\rho}_\beta = \frac{\nabla\rho}{2}(1 - \tilde{\zeta}).$$

   *(Note: `tPBE` translates $\rho$ and scales $\nabla\rho$ by $(1 \pm \tilde{\zeta})/2$, omitting $\nabla\tilde{\zeta}$ / $\nabla\Pi$ terms.)*
2. **`ftPBE` (Fully-Translated PBE — Carlson, Truhlar, Gagliardi, *J. Chem. Theory Comput.* **2015**, *11*, 4077–4085):**
   Includes the $\nabla\Pi(\mathbf{r})$ contribution via $\nabla\tilde{\rho}_{\alpha/\beta} = \frac{1}{2}(1 \pm \tilde{\zeta})\nabla\rho \pm \frac{1}{2}\rho\nabla\tilde{\zeta}$, using the published piecewise $C^2$-continuous quintic polynomial switching on $R \in [R_0, R_1] = [0.90, 1.15]$ ($A = -475.60656009$, $B = -379.47331922$, $C = -85.38149682$ for $P(\Delta R) = A\Delta R^5 + B\Delta R^4 + C\Delta R^3$ with $\Delta R = R - R_1$):

    $$\tilde{\zeta}_{\text{ft}}(R) = \begin{cases} \sqrt{1 - R}, & R < R_0, \\ P(R - R_1), & R_0 \le R \le R_1, \\ 0, & R > R_1, \end{cases}$$

   eliminating the derivative singularity of $\sqrt{1 - R}$ at $R = 1$ (important for numerical stability and any future analytical gradients).

**Comparison protocol:** Stage 2b evaluates both `tPBE` and `ftPBE` on the full validation matrix (§5) with **zero fitted or tuned parameters** (strictly the published Perdew–Burke–Ernzerhof 1996 + Perdew–Wang 1992 spin-polarized PBE constants and the published Carlson 2015 switching constants). Reporting both exposes functional sensitivity honestly without silent choice.

### 3.2 Relationship to `phatpsy/exchange_dft.py`

Inspection of `phatpsy/exchange_dft.py` confirms that `eval_pbe_exchange` (line 111), `eval_pw92_correlation` (line 181), and `eval_pbe_correlation` (line 228) implement **spin-unpolarized ($\zeta \equiv 0$) kernels only** (`rho`, `grad_rho`). Because MC-PDFT maps $(\rho, \Pi)$ onto **spin-polarized effective densities** $(\tilde{\rho}_\alpha, \tilde{\rho}_\beta)$ spanning $\tilde{\zeta} \in [0, 1]$ (reaching $\tilde{\zeta} \to 1$ at stretched bonds, diradicals, and open-shell Ni clusters), the spin-unpolarized kernels in `phatpsy/exchange_dft.py` **cannot be reused directly** for `tPBE`/`ftPBE`.

- **Primary backend proposal:** Evaluate spin-polarized PBE via `pyscf.dft.libxc.eval_xc("PBE,PBE", rho_ab, spin=1)` (already installed in `.venv` via PySCF; uses standard published Libxc PBE exchange and PW92+PBE spin-polarized correlation).
- **Internal cross-check:** At $\tilde{\zeta} = 0$ ($R = 1$), verify `pyscf.dft.libxc.eval_xc("PBE,PBE", ...)` agrees with `phatpsy/exchange_dft.py::eval_pbe_exchange` + `eval_pbe_correlation` to $< 10^{-10}\text{ Ha}$ pointwise.
- **Alternative (flagged in §7):** Implement a self-contained pure-NumPy spin-polarized PBE module in `phatpsy/` (removing any runtime Libxc call while still cross-checking against `pyscf.dft.libxc` as oracle).

---

## §4 Real-Space Quadrature Grid

Inspection of `phatpsy/` confirms that **no atom-centered molecular XC quadrature grid currently exists**: `ProlateGrid` (`phatpsy/two_center_integrals.py:185`) is a two-center prolate-spheroidal grid for pair-density Poisson integration, and `VolumetricGrid` (`phatpsy/volumetric.py:28`) is a uniform Cartesian grid for 3D visualization (unable to resolve nuclear cusps accurately).

### 4.1 Proposed Grid Specification

- **Grid type:** Atom-centered **Becke-partitioned radial (Treutler–Ahlrichs) × Lebedev angular quadrature** via `pyscf.dft.gen_grid.Grids` (already available in `.venv`), evaluated on the exact STO-6G `pyscf_ctx` molecule object built by `sto_ng_ao_integrals`.
- **Recorded run parameters (no silent defaults):** `grid_level` (PySCF standard integer level, default proposal `level = 3` for routine runs, `level = 4` for benchmark/validation runs), `grid_prune` (`"nwchem_prune"` or `None`), `radii_adjust` (`"treutler"`), and `rho_floor` (`1.0e-12`). Every calculation record stores these fields verbatim.
- **Determinism (`THREADS=1`) and cross-platform reproducibility:** Grid coordinates and weights in `pyscf.dft.gen_grid.Grids` depend purely on nuclear coordinates, atomic numbers, and deterministic quadrature tables; under `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`, batch-ordered reductions reproduce identically across macOS Accelerate and Linux OpenBLAS (verified in Stage 2b CI across both platforms per `AGENTS.md` §4 Rule 6).

### 4.2 Grid-Convergence Protocol (Executed in Stage 2b)

Before locking the default grid level, Stage 2b runs a refinement sequence **`level = 2 -> 3 -> 4 -> 5`** (with `prune = None` check at `level = 4`) on four representative systems spanning light molecules, polar reactions, conjugated $\pi$, and transition-metal slabs:
1. `N2` (`DZP`, equilibrium & stretched $R = 4.5\text{ Bohr}$)
2. `EO` and `TS1` (`DZP`, testing barrier sensitivity)
3. `benzene` (`DZP`)
4. `NO_mol_tilted_S3` (`SZ`, 15-atom embedded Ni cluster)

**Grid convergence bar:** $|E_{\text{MC-PDFT}}(\text{level } L) - E_{\text{MC-PDFT}}(\text{level } 5)| \le 0.05\text{ mHa}$ (`0.03 kcal/mol`) for total energies and $\le 0.02\text{ mHa}$ for relative energies (`EO -> TS1`).

### 4.3 Cost Scaling on 13–16-Atom Ni Clusters

At `level = 3`, a 15-atom Ni cluster (`NO/Ni4/Ni9(100)`) generates $N_g \approx 1.2 \times 10^5\text{--}1.8 \times 10^5$ grid points (`~10k` points/atom before pruning). With `nao_total = 205` (`SZ`), evaluating `eval_ao(mol, coords, deriv=1)` (`4 x 1.5e5 x 205` floats, batched at `B = 2048`) takes ~1–2 s, MO transforms take < 1 s, $\Pi(\mathbf{r})$ + $\nabla\Pi(\mathbf{r})$ on `CAS(11,11)` takes < 3 s, and `libxc.eval_xc` takes < 0.5 s — total MC-PDFT post-VB evaluation cost is **~5–10 seconds single-threaded** (negligible compared to the `MaskedVB` solve itself). Exact wall-times will be measured and recorded in Stage 2b.

---

## §5 Validation Plan for Stage 2b (and Reassessment Decision Inputs)

Stage 2b executes the following validation matrix without modifying the frozen 207-entry `data/diagnostics/correlation_remainder.json` dataset:

1. **Same-active-space vs out-of-active-space separation (strict reporting rule):** Because MC-PDFT captures **out-of-active-space dynamic correlation** in addition to replacing active-space exchange-correlation, MC-PDFT total energies are **never conflated** with same-active-space `CASSCF - VB` remainders. Every validation table reports two distinct columns side by side:
   - **Column A (Localized-VB vs Delocalized-CASSCF PDFT gap):** $\Delta E_{\text{PDFT}}^{\text{loc}} = E_{\text{MC-PDFT}}[\Psi_{\text{CASSCF}}] - E_{\text{MC-PDFT}}[\Psi_{\text{VB}}]$ (directly testing whether the `(B)` domain-localization penalty collapses when evaluated with the on-top functional in the identical basis and active space).
   - **Column B (Total-correlation benchmark accuracy):** $E_{\text{MC-PDFT}}[\Psi_{\text{VB}}]$ relative energetics (dissociation energies, barriers, adsorption energetics) against external experimental / high-level theoretical benchmarks in `phatpsy/benchmarks.py`.
2. **Block (a) null & dissociation curves (56 entries):** Verify smooth, size-consistent dissociation curves on `H2`, `LiH`, `HF`, `H2O`, `N2`, `CO`, `NO` (`DZ`/`DZP`), zero spin-symmetry breaking artifacts, and $|\Delta E_{\text{PDFT}}^{\text{loc}}| < 1.0\text{ kcal/mol}$ (`1.5936 mHa`) across all 56 Block (a) entries (no regression of the Block (a) null `0.0531 mHa` baseline).
3. **Block (b) `EO -> AA` pathway (10 entries, `DZ`/`DZP`):** Report full `EO -> TS1 -> BIRAD -> TS2 -> AA` profile for both `tPBE` and `ftPBE` against both `CASSCF`-PDFT (Column A) and `CASSCF(4,4)` / benchmark barriers (Column B), explicitly compared against the standing `EO -> TS1` barrier gap (`-6.668` / `-7.130 kcal/mol` baseline VB; `-5.251` / `-4.002 kcal/mol` after Stage 1 strict L-BOVB).
4. **Block (c) weak pairs (122 pair entries, `DZ`/`DZP`):** Report interaction curves at short range ($R_{\min}$) and long range ($R \ge 10\text{ Bohr}$), checking size consistency ($E_{\text{MC-PDFT}}(A \cdots B, R = 12) - E_{\text{MC-PDFT}}(A) - E_{\text{MC-PDFT}}(B) \to 0$) and documenting any PBE/tPBE long-range behavior honestly.
5. **Block (d) `NO/Ni(100)` slab (7 entries, `SZ`):** Report `Ni_bulk`/`Ni_slab` null preservation (`|\Delta E_{\text{PDFT}}^{\text{loc}}| \approx 0.0\text{ mHa}`), relative energetics across the four relaxed `NO/Ni4/Ni9(100)` minima, and `NO_mol_C4v_S3` vertical-to-tilted shift under the chosen embedded treatment (§1.2).
6. **Block (e) conjugated $\pi$ (4 entries, `DZ`/`DZP`):** Report `butadiene` and `benzene` `|\Delta E_{\text{PDFT}}^{\text{loc}}|` alongside the `35.43–64.78 mHa` `(B)` remainder (informing whether Stage 5 PPP remains needed after MC-PDFT).
7. **Determinism & cross-platform CI gate:** Unit tests verify closed-shell/high-spin $\Pi(\mathbf{r})$ identities (`< 1e-13`), $\tilde{\zeta} = 0$ parity with `phatpsy/exchange_dft.py` (`< 1e-10`), grid-refinement convergence (`<= 0.05 mHa`), and all three GitHub Actions workflows green across macOS Accelerate and Linux OpenBLAS.

**What Stage 2b delivers for the post-MC-PDFT reassessment gate (Dec 8 Ruling #5):**
To make Jack's reassessment decidable without guesswork, Stage 2b delivers a single reassessment summary table reporting: (i) `|\Delta E_{\text{PDFT}}^{\text{loc}}|` across Blocks (a)–(e), (ii) the `EO -> TS1` barrier error in `DZ`/`DZP`, (iii) `NO/Ni(100)` relative-energy shifts and `Ni_bulk`/`Ni_slab` nulls, (iv) `butadiene`/`benzene` residual localization gap, (v) `tPBE` vs `ftPBE` spread, and (vi) single-threaded wall-time on the 15-atom Ni slab.

---

## §6 Spatial Interpretability (Not Structural Per-Pair Attribution)

**Stated plainly:** MC-PDFT's interpretability is **spatial**, not structural per-pair Nesbet decomposition. Unlike Stage 3 pair-domain PT2 (which returns per-pair $\Delta\varepsilon_{IJ}^{\text{PT2}}$ mapped onto VB bonds), an on-top density functional integrates nonlinearly over $\rho(\mathbf{r})$ and $\Pi(\mathbf{r})$ in 3D space and does **not** admit a unique per-pair energy decomposition.

Stage 2b exposes MC-PDFT's native spatial diagnostics by reusing `VolumetricGrid` and `VolumetricGrid.to_cube(...)` (`phatpsy/volumetric.py:28, 116`):
- **On-top ratio map $R(\mathbf{r}) = 4\Pi(\mathbf{r}) / \rho(\mathbf{r})^2$:** Visualizes closed-shell pairing ($R \approx 1$), unpaired radical / diradicaloid density ($R \to 0$, e.g. `TS1`/`BIRAD` and dissociating `NO` on `Ni(100)`), and strong ionic/correlation regions ($R > 1$).
- **Local on-top energy density $\rho(\mathbf{r})\,\varepsilon_{\text{ot}}(\mathbf{r})$:** Visualizes where dynamic correlation concentrates in real space.
- Both fields export as standard Gaussian `.cube` files via `VolumetricGrid.to_cube(...)`, directly viewable in PHATPSY's existing 3D visualizer (`phatpsy/visualizer.py`).

---

## §7 Open Questions and Failure Modes (For Jack's Decision Before Stage 2b)

The following items are **not** decided silently here; each is named with its failure mode and the decision or Stage 2b measurement that settles it:

1. **Embedded-slab exchange treatment (§1.2 — Option S1 vs Option S2):**
   - *Failure mode:* Mixing frozen-environment HF exchange with active-space on-top DFT exchange creates an inconsistent baseline on `NO/Ni(100)`.
   - *Decision needed:* Approve **Option S1** (full-cluster bare-nucleus MC-PDFT using `pyscf_ctx_ab`, zero HF/DFT mixing) as primary, or require **Option S2** (frozen-density $\Delta E_{\text{ot}}$ embedding) alongside it for comparison.
2. **Spin-polarized PBE kernel backend (§3.2 — Libxc via PySCF vs pure-NumPy):**
   - *Failure mode:* Calling `pyscf.dft.libxc` adds a runtime dependency on PySCF's Libxc wrapper inside the production MC-PDFT path (whereas pure-NumPy keeps `phatpsy/` self-contained, at the cost of ~150 lines of spin-polarized PW92+PBE code to maintain and cross-check).
   - *Decision needed:* Approve `pyscf.dft.libxc.eval_xc` (cross-checked at $\tilde{\zeta}=0$ against `phatpsy/exchange_dft.py`), or prefer a pure-NumPy spin-polarized PBE implementation cross-checked against `libxc`.
3. **Functional sensitivity (`tPBE` vs `ftPBE`) on `EO -> TS1` and `NO/Ni(100)`:**
   - *Failure mode:* `tPBE` and `ftPBE` can differ by `1–3 kcal/mol` on transition-metal and diradical barriers, and `tPBE`'s $\sqrt{1-R}$ cusp at $R = 1$ can show larger grid sensitivity than `ftPBE`.
   - *Settlement:* Stage 2b runs **both** `tPBE` and `ftPBE` on the full validation matrix and reports their spread; neither is silently preferred if they diverge qualitatively.
4. **Spin-state balance on `NO/Ni(100)` (`S = 3/2` vs closed-shell references):**
   - *Failure mode:* GGA-based on-top functionals (`tPBE`/`ftPBE`) can exhibit systematic bias between different spin multiplicities on 3d transition metals (known in MC-PDFT literature for Fe/Ni complexes, often addressed by hybrid `tPBE0` — which is *not* proposed here without a separate ruling).
   - *Settlement:* Stage 2b reports `NO/Ni(100)` relative energies across the four `S = 3/2` minima alongside `Ni_bulk`/`Ni_slab` and flags any spin-state anomaly explicitly for the post-MC-PDFT reassessment.
5. **Grid cost and pruning sensitivity on 13–16-atom Ni clusters:**
   - *Failure mode:* Aggressive grid pruning (`nwchem_prune`) can introduce `0.1–0.5 mHa` noise on transition-metal $3d$ shells or break rotational invariance on slab geometries.
   - *Settlement:* Settled directly by the Stage 2b grid-convergence protocol (`level = 2..5` + unpruned check at `level = 4`, §4.2) before locking the default grid level.
6. **Weak-pair long-range behavior (Block (c)):**
   - *Failure mode:* Pure PBE-based on-top functionals (`tPBE`/`ftPBE`) do not recover asymptotic $-C_6/R^6$ London dispersion in the non-overlapping tail.
   - *Settlement:* Reported honestly on Block (c) $R$-curves without silently adding empirical D3 damping (consistent with the Anti-Circularity and no-silent-approximations rules).
7. **YAML / API exposure scope for Stage 2b:**
   - *Decision needed:* Should Stage 2b expose MC-PDFT as a post-VB option on `ControlConfig` (e.g. `mc_pdft_functional: "tpbe" | "ftpbe" | None`, `mc_pdft_grid_level: int`) with full YAML/Python/CLI parity in one PR, or land the core evaluation module + 207-entry validation first and wire CLI/YAML in a follow-on?
