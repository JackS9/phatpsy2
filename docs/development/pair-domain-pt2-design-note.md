# Stage 3a: Pair-Domain PT2 Design Note (Parallel Track)

**Status: Proposed Design Note (2026-12-08) — Gated on Jack's Approval Before Stage 3b Implementation.**
**Plan of Record:** `docs/development/dynamic-correlation-build-plan.md` (Stage 3 — Parallel Track, `ROADMAP:244`).
**Branch:** `feat/pair-domain-pt2-design-note` (base: `master` `ffc4f21`, Merge PR #68).
**Scope Boundary:** Design specification only. **Zero implementation code, zero prototypes, zero fitted parameters, and zero dataset modifications.**

---

## §0 Governance, Rulings, and Attribution Boundary

This design note implements the following **cited rulings by Jack** (not re-posed here):

1. **Dec 8, 2026 Build Order:** MC-PDFT head (Stage 2, completed in PR #68, `ffc4f21`), pair-domain PT2 parallel (Stage 3), SD-BOVB moved down (Stage 4), PPP parked (Stage 5), all other held options remain on the table (`docs/development/dynamic-correlation-build-plan.md` §0, §3).
2. **Dec 8 Evening Post-MC-PDFT Reassessment:** Stage 3 (pair-domain PT2 design note) is next. Stage 4 (SD-BOVB) and Stage 5 (PPP) remain gated where the Dec 8 ruling put them. **Orbital-optimized MC-PDFT** (relaxing reference orbitals against $E_{\text{MC-PDFT}}$ within domain masks) is named as a reassessment candidate (recorded in the plan header touch-up; not designed in this note).
3. **Channel Discipline (`dynamic-correlation-build-plan.md` §1):** Pair-domain PT2 targets the **`(A)` 2-RDM pair correlation channel** ($\sum \Delta\varepsilon_{IJ}$) and out-of-active-space dynamic correlation. It **does not** by itself eliminate `(B)` 1-RDM orbital-delocalization errors and must be paired with orbital-domain relaxation or MC-PDFT wherever `(B)` dominates (Blocks (b), (d), and (e)).

!!! note "Attribution Boundary"
    All technical proposals in §§1–8 below (zeroth-order Hamiltonian choice, excitation classes, pair screening thresholds, chemical virtual domain tiers, smooth-PES tapering, orbital-feedback staging, and combination contract) are **this design note's proposals for Jack's approval**, not prior rulings. Decisions requiring Jack's ruling before Stage 3b starts are consolidated in §8.1.

### Empirical Context Driving This Design

All numerical values below are verified directly against the committed datasets (`data/diagnostics/correlation_remainder.json`, `207` entries; `data/diagnostics/bovb_breathing_leg.json`, `18` entries; `data/diagnostics/mc_pdft_validation.json`, Stage 2b):

- **Stage 2b MC-PDFT result (PR #68, `ffc4f21`):** Non-self-consistent MC-PDFT (`tPBE`/`ftPBE`) delivered strong Column B out-of-active-space dynamic correlation (`DZP` `EO -> TS1` barrier `59.402` `tPBE` / `57.845 kcal/mol` `ftPBE` vs experimental/CCSD(T) `~55–57 kcal/mol`; Block (a) `DZP` $D_e$ recovery across `H2`, `LiH`, `HF`, `N2`, `CO`, `NO`; exact `0.0000 mHa` nulls on `Ni_bulk`/`Ni_slab`), yet **Column A localization penalties persist** (Block (b) $|\Delta E_{\text{PDFT}}^{\text{loc}}| = 17.00\text{–}37.21\text{ mHa}$ `tPBE` / `16.93–36.94 mHa` `ftPBE`; `EO -> TS1` VB-vs-CAS PDFT barrier gap unchanged at `-5.99` `DZ` / `-7.07 kcal/mol` `DZP`). Because MC-PDFT replaces only exchange-correlation while evaluating $T[\mathbf{D}_{\text{VB}}]$ analytically, the `(B)` kinetic-energy penalty of non-stationary masked reference orbitals survives. **Reference-orbital non-stationarity (§5) is therefore the central technical question of this design.**
- **`(A)` vs `(B)` channel structure in the locked 207-entry dataset:**
  - Block (b) `EO -> AA`: on `EO` `DZ`, `(A) = -0.1856 mHa` vs `(B) = -24.7271 mHa` (`|ΔE| = 24.9128 mHa`); on `TS2` `DZP`, `(A) = +11.3775 mHa` vs `(B) = -39.4261 mHa`.
  - Block (c) weak pairs: `(H2O)2` maximum three-body/inter-pair non-additivity is `0.5584 mHa` (`DZ`) / `0.6688 mHa` (`DZP`) at `R = 4.2 Bohr`, validating pair-additive decomposition.
  - Block (d) `NO/Ni(100)`: `(A)` and `(B)` are individually large and nearly cancel (`NO_mol_tilted_S3`: `(A) = -968.4975 mHa`, `(B) = +931.9620 mHa`, net `36.7056 mHa`). Across the 15 Nesbet pair terms on `NO_mol_tilted_S3`, the six `Ni–Ni` inter-group pairs (`Ni1_NO-Ni2_NO` through `Ni3_NO-Ni4_NO`) are each `<= 2.0929 mHa` (and `<= 3.58 mHa` across all five slab geometries), while the remainder concentrates on intra-group `Ni–NO` pairs (`Ni2_NO-Ni2_NO = -554.3259 mHa`, `NO_rxn-NO_rxn = -188.5066 mHa`, `Ni3_NO-Ni3_NO = -147.9137 mHa`).

### Audit of Existing Machinery (`phatpsy/`)

Before specifying new components, we verified the exact capabilities of existing modules:

| Module / Entry Point | Verified Role | What It Does **Not** Provide |
| :--- | :--- | :--- |
| `phatpsy/localized_vb.py` (`MaskedVB` `:1515`, `optimize` `:1954`) | Converged domain-masked orthonormalized VB-CAS reference $(\mathbf{C}_i, \mathbf{C}_a, \mathbf{c}_0)$, active 1-/2-RDMs, and masked tangent-space orbital optimization. | No external virtual space construction, no PT2 amplitudes, no PT2 orbital gradient. |
| `phatpsy/correlation_remainder.py` (`solve_active_rdm12` `:459`, `extract_nesbet_pair_energies` `:555`) | Nesbet 2-RDM cumulant pair decomposition $\Delta\varepsilon_{IJ}$ (`eps_ij_ha`, `nonadd_ha`) — the exact diagnostic target PT2 pair energies map onto. | `solve_active_rdm12` calls `pyscf.fci` / `pyscf.ao2mo`; production Stage 3b must **not** depend on PySCF (§4.3). |
| `phatpsy/vb_correction.py` (`two_orbital_energies` `:53`, `pair_energies_from_orbitals` `:87`, `determinant_energy` `:158`) | Exploratory 2-orbital / single-determinant bare-nucleus Heitler–London, Weinbaum, and Coulson–Fischer pair energies on `ProlateGrid` for diatomics. | **No multireference PT2:** no inactive/active/virtual partitioning, no Dyall $\hat{H}_0$, no Hylleraas functional, no virtual pair domains, and no embedded slab coupling. |
| `phatpsy/two_center_integrals.py` & `phatpsy/multicenter_integrals.py` | Exact 1c/2c prolate-spheroidal STO integrals and exact multi-center pair-density STO integrals (`MolecularAOIntegrals`). | No pair-domain AO-to-PAO integral transformation or Schwarz pair prescreening table. |
| `phatpsy/embedding.py` | Phillips–Kleinman back-projection $\mathbf{L} = [\mathbf{I}_A; -\mathbf{P}_{BA}]$ producing effective active-region $(\tilde{\mathbf{S}}, \tilde{\mathbf{h}}, \tilde{\mathbf{V}})$ (Levels E1–E3). | No PT2 active-in-environment hook yet; reuses $(\tilde{\mathbf{S}}, \tilde{\mathbf{h}}, \tilde{\mathbf{V}})$ directly (§4.2). |
| `phatpsy/mc_pdft.py` | Zero-PySCF pure-NumPy/SciPy MC-PDFT (`tPBE`/`ftPBE`, S1+S2 slab modes) — precedent for dependency discipline. | Spatial functional; no per-pair structural decomposition. |

---

## §1 Mathematical Formulation

### 1.1 Reference Wavefunction and Orbital Spaces

The reference wavefunction $|\Psi_0\rangle$ is the converged `MaskedVB` CAS state from `phatpsy/localized_vb.py`:
- **Inactive (doubly occupied) space** $\{i, j, k, l\}$ of dimension $N_i$: frozen-core and spectator lone-pair/$\sigma$-framework orbitals localized within their `MaskedVB` masks, mutually orthonormalized ($\mathbf{C}_i^\top \mathbf{S} \mathbf{C}_i = \mathbf{I}_{N_i}$).
- **Active space** $\{t, u, v, w\}$ of dimension $N_a$: domain-masked orbitals carrying the active-space CASCI wavefunction $|\Psi_0\rangle = \sum_\mu c_\mu |\Phi_\mu\rangle$, partitioned into chemically labeled VB pair groups $I \in \{1, \dots, N_{\text{grp}}\}$ matching `pair_labels` in `extract_nesbet_pair_energies` (`phatpsy/correlation_remainder.py:555`).
- **External (virtual) space** $\{a, b, c, d\}$ of dimension $N_v = N_{\text{AO}} - N_i - N_a$: orthogonal complement to $\text{span}(\mathbf{C}_i, \mathbf{C}_a)$, spanned locally by pair-specific Projected Atomic Orbitals (PAOs, §3).

### 1.2 Zeroth-Order Hamiltonian $\hat{H}_0$ and Intruder-State Analysis

**Proposal:** Adopt a **Dyall-type block-diagonal zeroth-order Hamiltonian** (Dyall 1995; Angeli et al. 2001, 2002):

$$\hat{H}_0^{\text{Dyall}} = \sum_{i,j \in \text{inact}} F_{ij} \hat{E}_{ij} + \sum_{a,b \in \text{virt}} F_{ab} \hat{E}_{ab} + \hat{H}_{\text{act}} + C_0$$

where:
- $F_{pq} = h_{pq}^{\text{eff}} + \sum_{r,s} D_{rs}^{\text{tot}} \left[(pq|rs) - \tfrac{1}{2}(pr|qs)\right]$ is the generalized Fock matrix built from the converged `MaskedVB` total 1-RDM $\mathbf{D}^{\text{tot}} = 2\mathbf{D}_i + \mathbf{D}_a$ (using $\tilde{\mathbf{h}}$ and $\tilde{\mathbf{V}}$ on embedded slabs),
- $\hat{H}_{\text{act}} = \sum_{tu} h_{tu}^{\text{core}} \hat{E}_{tu} + \tfrac{1}{2}\sum_{tuvw} (tu|vw) \hat{e}_{tuvw}$ is the **full two-electron active Hamiltonian** with $h_{tu}^{\text{core}} = h_{tu}^{\text{eff}} + \sum_i \left[2(tu|ii) - (ti|iu)\right]$,
- $C_0 = E_{\text{VB}} - \langle \Psi_0 | \hat{H}_0^{\text{Dyall}} - C_0 | \Psi_0 \rangle$ shifts the reference eigenvalue to $E_0 = E_{\text{VB}}$.

**Intruder-state analysis:**
- A Fock-only $\hat{H}_0$ (as in canonical CASPT2 and Fock-based VBPT2) omits active two-electron repulsion in the denominator; near stretched bonds (`Block (a)` $R = 3.2\text{ Bohr}$), diradicaloid transition states (`Block (b)` `TS1`/`BIRAD`), or open-$d$-shell transition metals (`Block (d)` `NO/Ni(100)`), active-to-virtual or inactive-to-active excitation denominators can cross zero, forcing empirical real/imaginary level shifts or IPEA shifts.
- Retaining $\hat{H}_{\text{act}}$ in $\hat{H}_0^{\text{Dyall}}$ keeps the exact active-space electron-electron repulsion in every excitation denominator (the Koopmans/extended-Koopmans matrices $\mathbf{K}^{(+1)}, \mathbf{K}^{(-1)}, \mathbf{K}^{(+2)}, \mathbf{K}^{(-2)}$ of Angeli et al. 2001). As a result, $\hat{H}_0^{\text{Dyall}}$ is **strictly size-consistent** and **intruder-state-free** without empirical level shifts.
- **No silent shifts:** Zero level shift ($\sigma = 0$) and zero IPEA shift ($\epsilon_{\text{IPEA}} = 0$) are applied by default. If a diagnostic denominator guard is ever needed during testing, it must be an explicit, recorded parameter (`pt2_level_shift: 0.0`) and is flagged for Jack's decision in §8.1.

### 1.3 Excitation Classes and Hylleraas Pair Functional

First-order interacting space (FOIS) excitations are partitioned into the standard eight multireference PT2 subspaces (Angeli et al. 2001), grouped by occupied source space and mapped onto VB pair labels $(I, J)$:

| Subspace | Excitation | Occupied Source | Channel / Physical Role | Pair Assignment $(I, J)$ |
| :--- | :--- | :--- | :--- | :--- |
| $S_{ij}^{ab}$ ($V^{(0)}_{ijab}$) | $i,j \to a,b$ | Inactive–Inactive | External dynamic pair correlation of spectator/core bonds | $(I(i), J(j))$ |
| $S_{it}^{ab}$ ($V^{(-1)}_{itab}$) | $i,t \to a,b$ | Inactive–Active | Dynamic correlation between spectator and active bond | $(I(i), J(t))$ |
| $S_{tu}^{ab}$ ($V^{(-2)}_{tuab}$) | $t,u \to a,b$ | Active–Active | Active-space external dynamic pair correlation | $(I(t), J(u))$ |
| $S_{ij}^{ta}$ ($V^{(+1)}_{ijta}$) | $i,j \to t,a$ | Inactive–Inactive | Core-valence / spectator-to-active correlation | $(I(i), J(j))$ |
| $S_{ij}^{tu}$ ($V^{(+2)}_{ijtu}$) | $i,j \to t,u$ | Inactive–Inactive | Double excitation from spectators into active space | $(I(i), J(j))$ |
| $S_{it}^{uv}$ ($V^{(+1')}_{ituv}$) | $i,t \to u,v$ | Inactive–Active | Semi-internal spectator–active correlation | $(I(i), J(t))$ |
| $S_{tu}^{va}$ ($V^{(-1')}_{tuva}$) | $t,u \to v,a$ | Active–Active | Semi-internal active dynamic polarization | $(I(t), J(u))$ |
| $S_i^a, S_t^a, S_i^t$ ($V^{(0')}$) | Singles | Inactive / Active | **Non-Brillouin singles** — directly probe `(B)` reference non-stationarity (§5) | Diagonal $(I, I)$ |

For each active pair $(I, J)$ with local virtual domain $\mathcal{D}_{IJ}$ (§3), the first-order wavefunction component $|\Psi_{IJ}^{(1)}\rangle$ is determined by minimizing the **Hylleraas functional** (Hylleraas 1930; Sinanoğlu 1962):

$$\mathcal{L}_{IJ}[\mathbf{t}_{IJ}] = \langle \Psi_{IJ}^{(1)} | \hat{H}_0^{\text{Dyall}} - E_0 | \Psi_{IJ}^{(1)} \rangle + 2 \langle \Psi_{IJ}^{(1)} | \hat{V}_{IJ} | \Psi_0 \rangle$$

Because $\hat{H}_0^{\text{Dyall}} - E_0$ is positive-definite on the FOIS, $\mathcal{L}_{IJ}$ has a unique minimum $\mathbf{t}_{IJ}^*$ giving the pair energy $\Delta\varepsilon_{IJ}^{\text{PT2}} = \mathcal{L}_{IJ}[\mathbf{t}_{IJ}^*]$ and total correlation energy:

$$\Delta E^{\text{PT2}} = \sum_{I \le J} \Delta\varepsilon_{IJ}^{\text{PT2}}$$

Every $\Delta\varepsilon_{IJ}^{\text{PT2}}$ carries the exact same pair-label key (`"Ni2_NO-Ni2_NO"`, `"NO_rxn-NO_rxn"`, etc.) as `extract_nesbet_pair_energies` (`phatpsy/correlation_remainder.py:555`), enabling direct pair-by-pair comparison.

### 1.4 Relationship to Published VBPT2 and Local NEVPT2/CASPT2

- **Borrowed from published theory:**
  - *NEVPT2 (Angeli et al. 2001, 2002; Dyall 1995):* Intruder-free Dyall $\hat{H}_0$, Koopmans energy denominators, strongly contracted (SC) / pair-local partially contracted (PC) Hylleraas equations, strict size consistency.
  - *VBPT2 (Chen, Song, Shaik & Wu 2010; Wu et al. 2011):* Chemical mapping of perturbative correlation onto localized VB bond/lone-pair structures rather than delocalized canonical MOs.
  - *Local MRPT2 (Pulay 1983; Boughton & Pulay 1993; Guo et al. 2016 DLPNO-NEVPT2; Menezes et al. 2016 PNO-CASPT2):* Local PAO virtual spaces and near-linear pair lists.
- **PHATPSY-native differences (and why):**
  1. *Orthonormalized masked VB-CAS reference:* Unlike nonorthogonal VBPT2 (which requires expensive Löwdin-cofactor 3- and 4-RDMs over nonorthogonal determinants), PHATPSY's `MaskedVB` reference is orthonormalized within domain masks, allowing exact spin-traced RDM contraction with zero determinant-overlap bottlenecks while preserving VB locality.
  2. *Explicit chemical domains instead of black-box PNOs:* Rather than opaque SVD truncation thresholds ($T_{\text{CutPNO}}$) that mix atoms non-chemically, virtual domains are explicit atom-graph shells (`tier 0/1/2/full`, §3.1) recorded directly in the calculation deck and output provenance.
  3. *Direct Nesbet parity:* Pair labels and decomposition align 1-to-1 with PHATPSY's diagnostic remainder machinery (`phatpsy/correlation_remainder.py:555`).

---

## §2 Pair List, Screening, and Scaling

### 2.1 Pair-List Generation from Localized VB Structure

Every occupied orbital (inactive or active) belongs to a unique chemical group $I$ defined by its `MaskedVB` domain mask and `valence_config`:
1. **Intra-group / bonded pairs $(I, I)$:** Each covalent bond (`C–O`, `C–C`, `C–H`, `N–O`), lone pair (`O_lp`), or active metal–adsorbate group (`Ni_k_NO`, `NO_rxn`). Always retained unscreened.
2. **Inter-group interfaces $(I, J)$ ($I < J$):** All distinct pairs of groups sharing an atom (geminal), separated by one bond (vicinal), or coupled through space (metal–adsorbate `Ni_k_NO`–`NO_rxn`, weak dimers in Block (c), and `Ni–Ni` inter-group pairs in Block (d)).

### 2.2 Explicit Screening Criteria (Zero Silent Cutoffs)

Pairs $(I, J)$ are screened strictly by two explicit, recorded run parameters:
- **Exchange/overlap strong-pair threshold** $\tau_{\text{pair}}$ (proposed default `1.0e-6 Ha`): compute the exact upper bound on inter-group exchange coupling

$$K_{IJ}^{\max} = \max_{p \in I,\, q \in J} (pq|pq)$$

  Pairs with $K_{IJ}^{\max} \ge \tau_{\text{pair}}$ are treated in the full **strong-pair** Hylleraas equations with their pair virtual domain $\mathcal{D}_{IJ}$.
- **Weak-pair dispersion threshold** $\tau_{\text{weak}}$ (proposed default `1.0e-8 Ha`): pairs with $K_{IJ}^{\max} < \tau_{\text{pair}}$ whose multipole/Coulomb dispersion estimate $|\Delta\varepsilon_{IJ}^{\text{disp}}| \ge \tau_{\text{weak}}$ are evaluated via the inexpensive 2-center dipole–dipole / uncoupled pair formula and reported in a **separate dispersion subtotal** (never conflated with same-active-space `(A)` recovery, matching Stage 3 acceptance criterion 3). Pairs below both thresholds are skipped and logged in output provenance (`n_pairs_strong`, `n_pairs_weak`, `n_pairs_screened`).

### 2.3 Scaling Argument and Slab `Ni–Ni` Treatment

- **Near-linear scaling:** Because localized STO orbitals decay exponentially ($\sim e^{-\zeta r}$), $K_{IJ}^{\max}$ decays as $e^{-2\zeta R_{IJ}}$. Each group $I$ has $O(1)$ strong neighbors within $\tau_{\text{pair}}$, yielding $O(N_{\text{grp}})$ strong pairs in extended systems (instead of $O(N_{\text{grp}}^2)$).
- **`NO/Ni(100)` slab (`Block (d)`):** The `CAS(11,11)` active site has `5` groups (`Ni1_NO`, `Ni2_NO`, `Ni3_NO`, `Ni4_NO`, `NO_rxn`), giving `5` intra-group + `10` inter-group = `15` active pairs. The locked dataset confirms that all `6` `Ni–Ni` inter-group pairs are small (`<= 3.58 mHa` each across all 5 geometries; `<= 2.09 mHa` on `NO_mol_tilted_S3`), while the dominant correlation resides on the `5` intra-group pairs (`-554.33 mHa` on `Ni2_NO-Ni2_NO`, `-188.51 mHa` on `NO_rxn-NO_rxn`) and `4` `Ni–NO` couplings. All 15 active-site pairs fit easily in the strong-pair list without sacrificing $O(N)$ scaling as spectator `Ni` layers grow (frozen spectators enter only via `phatpsy/embedding.py`, §4.2).

---

## §3 Chemically-Defined Pair Domains & Smooth-PES Requirement

### 3.1 Local Virtual Domain Construction (PAO Tiers)

For each pair $(I, J)$, the local virtual space $\mathcal{D}_{IJ}$ is constructed from **Projected Atomic Orbitals (PAOs)** (Pulay 1983; Boughton & Pulay 1993) rather than canonical virtual MOs or opaque SVD PNOs:

1. Project occupied components out of the AO basis: $\mathbf{P}_{\text{virt}} = \mathbf{I} - \mathbf{C}_{\text{occ}}\mathbf{C}_{\text{occ}}^\top \mathbf{S}$, where $\mathbf{C}_{\text{occ}} = [\mathbf{C}_i, \mathbf{C}_a]$.
2. Restrict columns of $\mathbf{P}_{\text{virt}}$ to the **atom set** $\mathcal{A}(I, J)$ defined by the explicit, recorded parameter `pt2_domain_tier`:
   - **`tier 0` (mask-only):** $\mathcal{A}_0(I, J) = \text{atoms}(I) \cup \text{atoms}(J)$ — strictly the atoms carrying the `MaskedVB` orbital masks of $I$ and $J$.
   - **`tier 1` (1-hop chemical neighborhood, proposed default):** $\mathcal{A}_1(I, J) = \mathcal{A}_0(I, J) \cup \{\text{atoms within 1 bond/coordination hop of } \mathcal{A}_0\}$.
   - **`tier 2` (2-hop neighborhood):** $\mathcal{A}_2(I, J)$ extending to 2 hops (used for monotonic convergence testing).
   - **`tier full` (full active-region virtual space):** all atoms in the active region (exact reference ceiling for oracle validation vs PySCF `NEVPT2`).
3. Canonical-orthogonalize the restricted PAOs $\tilde{\mathbf{C}}_{\text{virt}}^{(IJ)} = \mathbf{P}_{\text{virt}}[:, \mathcal{A}(I, J)]$ using $\tilde{\mathbf{S}}_{IJ} = (\tilde{\mathbf{C}}_{\text{virt}}^{(IJ)})^\top \mathbf{S} \tilde{\mathbf{C}}_{\text{virt}}^{(IJ)}$, dropping linear dependencies with eigenvalue $< \tau_{\text{orth}}$ (recorded default `1.0e-6`), and semi-canonicalize $\mathbf{F}$ inside $\mathcal{D}_{IJ}$.

### 3.2 Smooth-PES Requirement (Continuity Across Reaction Coordinates)

A well-known failure mode of local correlation methods is **PES discontinuity** when discrete bond-graph hops or pair-screening cutoffs flip along a reaction path (e.g. `C–O` bond scission across `EO -> TS1 -> BIRAD -> TS2 -> AA`, or `N–O` dissociation on `Ni(100)`). Stage 3b must guarantee smooth energies and barriers via a **two-mode contract**:

1. **Reaction-path / scan mode (`pt2_domain_mode: "fixed_path"`, proposed default for path/NEB/IRC calculations):** The atom membership $\mathcal{A}(I, J)$ and strong-pair list are frozen to the union of the endpoint domains (e.g. `EO ∪ AA` across Block (b), or fixed `Ni4 + NO` active cluster across Block (d)). Because $\mathcal{A}(I, J)$ never changes along the coordinate, $\Delta E^{\text{PT2}}(\mathbf{R})$ is **$C^\infty$ smooth** (analytic in nuclear coordinates wherever $\tilde{\mathbf{S}}_{IJ}$ eigenvalues stay above $\tau_{\text{orth}}$).
2. **General geometry-optimization / MD mode (`pt2_domain_mode: "tapered"`):** When no path endpoints are known in advance, each screened pair $(I, J)$ is multiplied by a **$C^2$ quintic switching weight** $w(x) \in [0, 1]$ (reusing the identical $C^2$ quintic polynomial used in `ftPBE`, `phatpsy/mc_pdft.py`) over the logarithmic coupling window $x = (\log_{10} K_{IJ}^{\max} - \log_{10}\tau_{\text{cut}}) / (\log_{10}\tau_{\text{on}} - \log_{10}\tau_{\text{cut}})$ with $\tau_{\text{on}} = 10\,\tau_{\text{pair}}$ and $\tau_{\text{cut}} = 0.1\,\tau_{\text{pair}}$:

$$w(x) = \begin{cases} 0, & x \le 0 \\ 10x^3 - 15x^4 + 6x^5, & 0 < x < 1 \\ 1, & x \ge 1 \end{cases}$$

   Pairs enter and leave the energy with zero value, zero first derivative, and zero second derivative at both boundaries. Domain-atom membership uses the same smooth distance taper on PAO column weights before orthogonalization if a neighbor enters `tier 1`.

---

## §4 Integrals, Embedding, and Dependency Discipline

### 4.1 1c/2c Integral Restriction — Honest Per-Excitation-Class Accounting

A central PHATPSY architectural goal is minimizing or eliminating expensive multicenter ERIs (`phatpsy/two_center_integrals.py` vs `phatpsy/multicenter_integrals.py`). We state honestly which PT2 terms are **strictly 1c/2c** and which involve **3c/4c ERIs**:

| Excitation / Pair Regime | Centers Spanned | Integral Requirement | Exactness / Bound |
| :--- | :---: | :--- | :--- |
| **Intra-bond / lone-pair `tier 0`** ($I = J$, atoms $\{A, B\}$) | $\le 2$ | **Strictly 1c/2c ERIs only** (`phatpsy/two_center_integrals.py`) | **Exact** — zero 3c/4c ERIs exist. |
| **Disjoint inter-pair Coulomb / dispersion** ($p, a \in I$ on $\{A, B\}$; $q, b \in J$ on $\{C, D\}$) | $2 + 2$ | **Pair-density Coulomb** $(pa\mid qb)$ | Separable 2-center / multipole-expanded Coulomb; decays as $R^{-3}$ (energy $R^{-6}$). |
| **Inter-group exchange / `tier 1` overlap** ($p \in A, q \in B, a \in C, b \in D$) | $3\text{ or }4$ | **3c/4c ERIs** within local domain $\mathcal{A}(I, J)$ | Bounded by Schwarz/overlap inequality $\lvert(pq\mid ab)\rvert \le \sqrt{(pq\mid pq)(ab\mid ab)} \propto e^{-\zeta R_{AB} - \zeta R_{CD}}$. |

**Engineering plan for Stage 3b:**
- On the current `sto_ng` (`STO-6G`) and `MolecularAOIntegrals` (`phatpsy/multicenter_integrals.py`) backends, active-region ERIs are already available in-memory (`ints.eri` / `ao2mo` contraction in pure NumPy `einsum`), so Stage 3b evaluates **exact** local-domain ERIs across all tiers (`tier 0` through `tier full`) with zero approximation error in the integral layer.
- In parallel, Stage 3b will **measure and report** the exact magnitude of the 3c/4c inter-pair exchange contribution vs the strict 1c/2c + multipole subset across Blocks (a)–(e) (`pt2_integral_mode: "exact"` vs `"two_center_only"` diagnostic), giving an empirical bound rather than an unverified assumption before future true-STO scaling.

### 4.2 Environment Spectators and Embedded Slab Treatment

On embedded active-site calculations (`core_embedding: exact_integral`, such as `NO/Ni(100)` in Block (d)):
- `phatpsy/embedding.py` provides the Phillips–Kleinman back-projection $\mathbf{L} = [\mathbf{I}_A; -\mathbf{P}_{BA}]$ and effective active-region integrals $(\tilde{\mathbf{S}}, \tilde{\mathbf{h}}, \tilde{\mathbf{V}})$ (Level E1 `exact_backprojected` for the active region; Level E3 analytic one-center multipole Coulomb + PK for distant spectators).
- Pair-domain PT2 operates **strictly inside the back-projected active-region space** $(\tilde{\mathbf{S}}, \tilde{\mathbf{h}}, \tilde{\mathbf{V}})$, freezing the spectator environment orbitals $\mathbf{C}_B$ (zero excitations out of or into frozen Ni spectators).
- **Consistency with MC-PDFT Option S1:** Stage 2b demonstrated that Option S1 (full-cluster bare-nucleus) and Option S2 (frozen-density $\Delta E_{\text{ot}}$) give identical Column A $|\Delta E_{\text{PDFT}}^{\text{loc}}|$ (`0.0000 mHa` difference) and agree to `<= 0.002 eV` on all `NO/Ni(100)` relative energies, with S1 ~2× faster. Because frozen spectators are unexcited in PT2, the PT2 energy is an **active-region correlation correction on top of the exact embedded active Hamiltonian**, consistent with both S1 and S2's frozen-environment partition and preserving exact `0.0000 mHa` nulls on `Ni_bulk` and `Ni_slab` in same-active-space validation.

### 4.3 Dependency Discipline (Zero-PySCF Production Precedent)

Following Jack's Stage 2b Rulings 3 & 5 and the AST-enforced precedent in `phatpsy/mc_pdft.py`:
- **Zero PySCF in production:** The Stage 3b production module (`phatpsy/pair_domain_pt2.py`) must use **only NumPy, SciPy, and PHATPSY's internal modules** (`phatpsy/localized_vb.py`, `phatpsy/embedding.py`, `phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`). It must **not** import `pyscf` anywhere (enforced by an AST guard test matching `test_zero_pyscf_in_production_mc_pdft_module`).
- **Active-space RDMs without PySCF:** Rather than calling `solve_active_rdm12` (`phatpsy/correlation_remainder.py:459`, which calls `pyscf.fci`), Stage 3b consumes the active 1-, 2-, and 3-RDMs (or contracted Koopmans intermediates) directly from PHATPSY's internal `MaskedVB` CAS solver in `phatpsy/localized_vb.py`.
- **PySCF as test-only oracle:** `pyscf.mrpt.NEVPT2` (on `tier full` with canonical active orbitals) is used **exclusively in `tests/`** as an independent numerical oracle.

---

## §5 Orbital Feedback (Reference Non-Stationarity) — Center of Gravity

Stage 2b revealed the decisive physical fact for PHATPSY 2.0's dynamic-correlation program: **even when a post-VB method accurately recovers out-of-active-space dynamic correlation (Column B), the `(B)` 1-RDM localization penalty in $T[\mathbf{D}_{\text{VB}}]$ remains untouched if the reference orbitals stay frozen at the bare `MaskedVB` optimum.** Furthermore, in pair-domain PT2, non-zero singles ($S_i^a, S_t^a, S_i^t$) explicitly signal non-stationarity of the masked reference orbitals with respect to the correlated Hamiltonian.

### 5.1 Three-Level Nesting Architecture

Coupling pair-domain PT2 back into the localized VB reference defines a three-level nested problem:

1. **Level (i) — Masked Reference Optimization (existing):** Minimize $E_{\text{VB}}(\mathbf{C}, \mathbf{c}_0)$ over domain-masked orbitals $\mathbf{C} \in \mathcal{M}$ and active CI vector $\mathbf{c}_0$ via `MaskedVB.optimize` (`phatpsy/localized_vb.py:1954`).
2. **Level (ii) — Hylleraas Pair Amplitudes (Stage 3b core):** At fixed $(\mathbf{C}, \mathbf{c}_0)$, minimize $\mathcal{L}_{IJ}[\mathbf{t}_{IJ}]$ for each pair $(I, J)$ to obtain $\mathbf{t}_{IJ}^*(\mathbf{C}, \mathbf{c}_0)$ and $\Delta E^{\text{PT2}}(\mathbf{C}, \mathbf{c}_0)$.
3. **Level (iii) — Masked Orbital Feedback:** Relax $\mathbf{C}$ within the **masked orbital manifold** $\mathcal{M}$ (using `MaskedVB`'s tangent-space projector $\mathcal{P}_{\mathcal{M}}$ as the guardrail against interpretability drift) to stationarize the total correlated energy:

$$\mathbf{g}_{\text{tot}}^{\mathcal{M}}(\mathbf{C}) = \mathcal{P}_{\mathcal{M}}\!\left(\frac{\partial E_{\text{VB}}}{\partial \boldsymbol{\kappa}} + \frac{\partial E_{\text{PT2}}}{\partial \boldsymbol{\kappa}}\right) = \mathbf{0}$$

Because $\mathcal{P}_{\mathcal{M}}$ restricts rotations to allowed intra-mask (and explicitly controlled spectator-mask) directions, orbitals polarize and breathe in response to dynamic pair correlation **without** collapsing into delocalized canonical MOs.

### 5.2 Stability Analysis (Unboundedness Below Under Orbital Rotation)

Unlike variational `MaskedVB`, a second-order perturbation energy $E_{\text{VB}} + E_{\text{PT2}}$ is **not bounded below** under arbitrary orbital rotations: if a rotation drives an occupied–virtual denominator $\Delta_k \to 0$, $E_{\text{PT2}} \to -\infty$ (the classic OO-MP2 / OO-NEVPT2 divergence). Four structural safeguards are required:

1. **Dyall $\hat{H}_0$ protection:** Active-active denominators retain full two-electron repulsion, eliminating internal active-space gap collapse.
2. **Masked tangent-space guardrail ($\mathcal{P}_{\mathcal{M}}$):** Prohibiting cross-domain occupied–virtual rotations removes the bulk of near-degenerate intruder rotations by construction.
3. **Riemannian trust-region step control:** Enforce $\|\Delta\boldsymbol{\kappa}\|_2 \le r_{\text{trust}}$ (default $r_{\text{trust}} = 0.10\text{ rad}$) with step rejection if any Hylleraas denominator drops below $\Delta_{\min} = 0.05\text{ Ha}$ or if the maximum pair amplitude exceeds $t_{\max} = 0.25$.
4. **Frozen-core safeguard:** Core orbitals ($1s$ on C/N/O; $1s\text{–}3p$ on Ni) remain frozen during Level (iii) orbital feedback so core-virtual rotations cannot destabilize the valence manifold.

### 5.3 Gradient Cost and Required RDMs

Because $\mathcal{L}_{IJ}[\mathbf{t}_{IJ}]$ is **variational (stationary)** with respect to $\mathbf{t}_{IJ}$ at $\mathbf{t}_{IJ}^*$, the orbital derivative $\partial E_{\text{PT2}} / \partial \boldsymbol{\kappa}$ satisfies the Hellmann–Feynman theorem for amplitudes (no amplitude-response $\partial \mathbf{t}/\partial \boldsymbol{\kappa}$ equations are needed!). However, computing $\partial E_{\text{PT2}} / \partial \boldsymbol{\kappa}$ analytically requires:
- The **unrelaxed PT2 1-RDM** $\mathbf{D}^{(2)}$ and **2-RDM** $\mathbf{d}^{(2)}$ contracted from $\mathbf{t}_{IJ}^*$,
- **Active-space 3-RDM** (and 4-RDM contracted with $\mathbf{F}$ for Koopmans denominators in active-containing classes $S_{tu}^{va}, S_{it}^{uv}$): $O(N_a^6)$ storage/cost — negligible for `CAS(4,4)` (`EO -> AA`, `butadiene`) and `CAS(6,6)` (`benzene`), but substantial for `CAS(11,11)` on `NO/Ni(100)` unless strongly contracted (SC-NEVPT2) intermediates are used,
- **CI response (Z-vector)** $\partial \mathbf{c}_0 / \partial \boldsymbol{\kappa}$ if $\mathbf{c}_0$ is re-optimized at each orbital step, or alternating $(\mathbf{C}, \mathbf{c}_0)$ macro-iterations with damped step sizes.

In the 1c/2c + local-domain integral framework, the orbital-gradient Fock-like contractions scale linearly $O(N_{\text{grp}})$ with the number of strong pairs, costing roughly `2–3×` a single-point PT2 evaluation per macro-iteration.

### 5.4 Multiple Stationary Points and Root-Flipping Along Reaction Coordinates

Along bond-breaking / diradicaloid paths (`EO -> TS1 -> BIRAD -> TS2 -> AA` and `NO` dissociation on `Ni(100)`), the correlated PES can exhibit multiple masked orbital stationary points or root-flipping between covalent and ionic states. Safeguards:
- **Warm-start continuation** along scans (`prev_vb_orbs` precedent from Stage 1),
- **State-overlap root tracking** ($|\langle \Psi_0(R_k) | \Psi_0(R_{k-1}) \rangle| > 0.7$) during CI re-diagonalization,
- **Diagnostic stationarity ratio** $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\| / \|\mathbf{g}_{\text{VB}}^{\mathcal{M}}\|$ logged per step so any basin jump is immediately visible.

### 5.5 Scoping Recommendation: Stage 3b vs Stage 3c (Decision for Jack)

**Proposal:** Split orbital feedback cleanly across **Stage 3b** and a contingent **Stage 3c**:
- **Stage 3b (in scope):** Implement **unrelaxed (Levels (i) + (ii)) pair-domain PT2** across all 8 excitation classes with full YAML/Python/CLI/API parity **plus** a lightweight **masked PT2 orbital-gradient diagnostic** (computing $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|$ and a single trust-region step $\Delta E_{\text{1-step}}$ via finite difference / 1-RDM+2-RDM response on `EO`, `TS1`, `butadiene`, and `NO_mol_tilted_S3`).
- **Stage 3c (contingent on Stage 3b measurement + Jack's reassessment):** Implement full iterative Level (iii) orbital feedback (analytic 3-RDM/SC gradient + Z-vector + trust-region solver) **only if** the Stage 3b diagnostic shows that masked PT2 orbital relaxation moves the `(B)` barrier/delocalization error meaningfully (e.g., narrowing `EO -> TS1` toward `< 2.0 kcal/mol`) — weighed directly against **orbital-optimized MC-PDFT** (named by Jack on Dec 8 evening as a reassessment candidate) and Stage 4 SD-BOVB.

This avoids investing heavy coupled-perturbed 3-RDM machinery before measuring whether masked PT2 orbital relaxation actually closes `(B)`.

---

## §6 Combination Contract with MC-PDFT (and BOVB+PT2 Variant)

### 6.1 Double-Counting Analysis

Both MC-PDFT ($E_{\text{ot}}[\rho, \Pi]$) and pair-domain PT2 ($\Delta E^{\text{PT2}}$) capture dynamic electron correlation (including out-of-active-space virtual correlation). **Summing $E_{\text{PDFT}} + \Delta E^{\text{PT2}}$ naively double-counts dynamic correlation and is strictly prohibited.**

### 6.2 Three Architectural Options (Decision for Jack)

| Option | Definition | Double Counting | Trade-Offs |
| :--- | :--- | :--- | :--- |
| **C1 — Distinct Alternatives *(proposed default for Stage 3b)*** | MC-PDFT and pair-domain PT2 are separate opt-in post-VB methods (`mc_pdft_functional` vs `pt2_method`), never summed. | **Zero** | Cleanest separation: MC-PDFT gives fast dynamic correlation + spatial $R(\mathbf{r})$ maps; PT2 gives wavefunction rigor + per-pair $\Delta\varepsilon_{IJ}^{\text{PT2}}$ tables. |
| **C2 — Range-Separated Hybrid *(future research)*** | Short-range on-top functional (`sr-tPBE`) + long-range inter-pair PT2 dispersion (`lr-PT2`). | **Avoided via $\mu$** | Requires range-separation parameter $\mu$ and erf-attenuated 2c ERIs; out of Stage 3b scope. |
| **C3 — Reference-Orbital Handoff** | Relaxed reference orbitals (e.g. from OO-MC-PDFT or Stage 4 SD-BOVB) handed to pair-domain PT2. | **Zero** (orbitals only; PT2 uses bare Hamiltonian) | Separates `(B)` orbital relaxation cleanly from `(A)` pair correlation; evaluates PT2 on a better-relaxed localized reference. |

### 6.3 Named Variant: BOVB + Pair-Domain PT2

If Stage 4 (SD-BOVB) proceeds after reassessment, **BOVB + pair-domain PT2** is a natural non-double-counting hybrid:
- **BOVB** optimizes structure-specific breathing orbitals inside the active space, capturing `(B)` orbital relaxation and static/breathing intra-pair correlation.
- **Pair-domain PT2** acts exclusively on the **external virtual complement** (excitations involving at least one external virtual orbital $a \in \mathcal{D}_{IJ}$, plus inter-pair `(A)` coupling outside the BOVB active space).
- **No-double-counting condition:** All purely internal active-space excitations are excluded from the PT2 FOIS (already exact within the BOVB CI/breathing space), matching the standard multireference VBPT2 / NEVPT2 separation.

---

## §7 Validation Plan for Stage 3b

Stage 3b validation maps 1-to-1 onto all five Stage 3 acceptance criteria in `docs/development/dynamic-correlation-build-plan.md`, writing a separate machine-readable dataset (`data/diagnostics/pair_domain_pt2_validation.json`, `THREADS=1`) without modifying any frozen dataset. **Column A** (same-active-space `(A)` recovery vs Nesbet `extract_nesbet_pair_energies` and PySCF `CASSCF`) and **Column B** (out-of-active-space total dynamic correlation vs PySCF `NEVPT2` oracle and `phatpsy/benchmarks.py`) are always reported in separate columns, never conflated.

| Validation Item | Systems & Scope | Quantitative Gate / Oracle |
| :--- | :--- | :--- |
| **1. Oracle Parity (`tier full`)** | `H2`, `LiH`, `HF`, `H2O`, `N2`, `CO`, `NO` (`DZ`/`DZP`) | Internal zero-PySCF `pair_domain_pt2` at `tier full` matches test-only PySCF `NEVPT2` oracle to `<= 1.0e-8 Ha` on canonical CAS references, and exact Hylleraas stationarity residual `<= 1.0e-10 Ha`. |
| **2. Block (a) Null & Dissociation** | All 56 Block (a) entries | Same-active-space localization gap stays `< 1.5936 mHa` (no regression from `0.0531 mHa`); smooth, size-consistent dissociation curves in Column B with zero intruder-state spikes. |
| **3. `(A)` Recovery & Nesbet Ordering** | Blocks (b) `[10]`, (c) overlap, (d) `[7]` | Monotonic convergence of `(A)` recovery across `tier 0 -> tier 1 -> tier 2 -> tier full`; pair ordering of $\lvert\Delta\varepsilon_{IJ}^{\text{PT2}}\rvert$ agrees with `extract_nesbet_pair_energies` on dominant pairs (`Spearman rho >= 0.90` on Block (b)/(d)). |
| **4. Block (c) Weak Pairs & Dispersion** | 7 weak pairs (`short_range` + `long_range` `R = 10–12 Bohr`) | Long-range size consistency `<= 0.05 mHa` on nonpolar dimers; out-of-active-space dispersion subtotal reported separately in Column B; zero unphysical long-range artifacts. |
| **5. Block (d) `NO/Ni(100)` Slab** | All 7 Block (d) entries (`SZ`, `CAS(11,11)`) | `Ni_bulk` and `Ni_slab` nulls exact (`0.0000 mHa`); `Ni–Ni` inter-group terms remain small and scalable; per-pair `1.5936 mHa` bar evaluated paired with `(B)` relaxation; full per-pair $\Delta\varepsilon_{IJ}^{\text{PT2}}$ tables reported. |
| **6. Smooth-PES Continuity Test** | `EO -> TS1 -> BIRAD -> TS2 -> AA` + 5-point interpolated scan across `EO -> TS1` | Both `fixed_path` and `tapered` modes verified continuous with zero domain-switching kinks (finite-difference second derivative bounded across the scan; `fixed_path` barrier reproducible to `<= 0.01 kcal/mol`). |
| **7. Orbital-Gradient Diagnostic (§5.5)** | `EO`, `TS1` (`DZ`/`DZP`), `butadiene` (`DZ`), `NO_mol_tilted_S3` (`SZ`) | Measure $\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|$ and 1-step trust-region energy shift $\Delta E_{\text{1-step}}$ to decide Stage 3c vs OO-MC-PDFT. |
| **8. Determinism & Cost Target** | Full suite (`THREADS=1`) + 15-atom `NO_mol_tilted_S3` | Bit-reproducible under `THREADS=1`; macOS Accelerate vs Linux OpenBLAS agreement `<= 1.0e-10 Ha`; target wall time `<= 30 s` single-threaded for unrelaxed `tier 1` PT2 on `NO_mol_tilted_S3` (`SZ`). |

**Reassessment Deliverable:** Stage 3b delivers a reassessment summary table reporting: (i) Block (a) null + Column B $D_e$, (ii) `(A)` recovery & Nesbet pair-ordering agreement on Blocks (b)/(c)/(d), (iii) `EO -> TS1` barrier (Column A & Column B) and smooth-PES continuity check, (iv) Block (d) per-pair $\Delta\varepsilon_{IJ}^{\text{PT2}}$ tables and slab wall times, (v) 1c/2c vs 3c/4c ERI diagnostic bound, and (vi) the masked orbital-gradient diagnostic ($\|\mathbf{g}_{\text{PT2}}^{\mathcal{M}}\|$, $\Delta E_{\text{1-step}}$) so Jack can decide whether Stage 3c (iterative PT2 orbital feedback), OO-MC-PDFT, or Stage 4 (SD-BOVB) proceeds next.

---

## §8 Open Questions, Failure Modes, and Decisions for Jack

### 8.1 Decisions Required from Jack Before Stage 3b

1. **Zeroth-order Hamiltonian $\hat{H}_0$ (§1.2):** Approve **Dyall-type intruder-free $\hat{H}_0$** with zero silent level shifts (proposed default), or request a Fock-based VBPT2 $\hat{H}_0$ with an explicit recorded shift parameter?
2. **Orbital-feedback scope (§5.5):** Approve **Stage 3b = unrelaxed pair-domain PT2 + masked orbital-gradient diagnostic**, deferring iterative Level (iii) orbital feedback to a contingent **Stage 3c** (proposed), or require iterative orbital feedback inside Stage 3b?
3. **Combination contract with MC-PDFT (§6.2):** Approve **Option C1 (distinct opt-in alternatives, never summed)** for Stage 3b (proposed), or scope a range-separated hybrid (Option C2) / reference handoff (Option C3) now?
4. **Default domain tier and smooth-PES mode (§3):** Approve **`tier 1` (1-hop chemical PAO domain)** as default with `fixed_path` for path scans and $C^2$-quintic `tapered` for general geometries, or prefer `tier 0` (strictly 1c/2c mask-only) as default?
5. **Embedded slab treatment (§4.2):** Approve **active-region PT2 over `phatpsy/embedding.py` (`exact_backprojected`) with frozen spectators** (consistent with MC-PDFT S1/S2's frozen-environment partition)?

### 8.2 Technical Failure Modes and Stage 3b Measurements That Settle Them

| Failure Mode | Mechanism | Stage 3b Measurement / Mitigation That Settles It |
| :--- | :--- | :--- |
| **Active 3-RDM / 4-RDM cost on `CAS(11,11)`** | Full PC-NEVPT2 requires 3-/4-RDMs scaling as $O(N_a^6)$–$O(N_a^8)$ on the 15-atom Ni slab. | Strongly contracted (SC) Koopmans intermediates avoid explicit 4-RDM storage; Stage 3b benchmarks exact wall time on `NO_mol_tilted_S3` against the `30 s` target. |
| **Non-Brillouin singles contamination** | Masked reference orbitals are non-stationary, so singles $S_i^a, S_t^a, S_i^t$ can be large on `(B)`-dominated systems. | Report singles vs doubles subtotals separately in every validation entry; the §5.5 gradient diagnostic quantifies whether singles signal a large orbital-relaxation gain. |
| **`tier 0` vs `tier 1` domain truncation error** | `tier 0` omits 1-hop polarization/charge-transfer virtuals; `tier 1` introduces 3c/4c ERIs. | Monotonic convergence table (`tier 0 -> tier 1 -> tier 2 -> tier full`) plus exact vs `two_center_only` ERI diagnostic quantifies both effects on Blocks (a)–(e). |
| **PAO linear dependence at short $R$** | Overlapping PAOs on close atoms (`Block (c)` short range, `R = 1.8 Bohr`) produce tiny $\tilde{\mathbf{S}}_{IJ}$ eigenvalues. | Canonical orthogonalization with explicit recorded $\tau_{\text{orth}} = 10^{-6}$ plus minimum-eigenvalue logging per entry; smooth taper prevents step jumps. |
| **Orbital-feedback divergence (Stage 3c)** | Non-variational PT2 energy can plunge under orbital rotation if denominators collapse. | Dyall $\hat{H}_0$ + masked tangent projection $\mathcal{P}_{\mathcal{M}}$ + Riemannian trust region ($r_{\text{trust}} = 0.10$, $\Delta_{\min} = 0.05\text{ Ha}$, $t_{\max} = 0.25$). |

---

## §9 References

1. K. G. Dyall, "The choice of a zeroth-order Hamiltonian for second-order perturbation theory with a complete active space self-consistent-field reference function," *J. Chem. Phys.* **102**, 4909–4918 (1995).
2. C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, and J.-P. Malrieu, "Introduction of $n$-electron valence states for multireference perturbation theory," *J. Chem. Phys.* **114**, 10252–10264 (2001).
3. C. Angeli, R. Cimiraglia, and J.-P. Malrieu, "$n$-electron valence state perturbation theory: A spinless formulation and an efficient implementation of the strongly contracted and of the partially contracted variants," *J. Chem. Phys.* **117**, 9138–9153 (2002).
4. Z. Chen, J. Song, S. Shaik, P. C. Hiberty, and W. Wu, "Valence Bond Perturbation Theory. A Valence Bond Method That Incorporates Perturbation Theory," *J. Phys. Chem. A* **113**, 11560–11569 (2009); Z. Chen, X. Chen, and W. Wu, "Nonorthogonal orbital based $n$-body reduced density matrices and their applications to valence bond theory. III. Second-order perturbation theory using valence bond self-consistent field function as reference," *J. Chem. Phys.* **138**, 164120 (2013).
5. W. Wu, P. Su, S. Shaik, and P. C. Hiberty, "Classical Valence Bond Approach by Modern Methods," *Chem. Rev.* **111**, 7557–7593 (2011).
6. E. A. Hylleraas, "Über den Grundterm der Zweielektronenprobleme von $\text{H}^-$, He, $\text{Li}^+$, $\text{Be}^{++}$ usw.," *Z. Phys.* **65**, 209–225 (1930); O. Sinanoğlu, "Many-Electron Theory of Atoms and Molecules. I. Shells, Electron Pairs vs Many-Electron Correlations," *J. Chem. Phys.* **36**, 706–717 (1962).
7. R. K. Nesbet, "Electronic Correlation in Atoms and Molecules," *Adv. Chem. Phys.* **9**, 321–363 (1965).
8. P. Pulay, "Localizability of dynamic electron correlation," *Chem. Phys. Lett.* **100**, 151–154 (1983); J. W. Boughton and P. Pulay, "Comparison of the Boys and Pipek–Mezey localizations in the local correlation approach and automatic virtual basis selection," *J. Comput. Chem.* **14**, 736–740 (1993).
9. Y. Guo, K. Sivalingam, E. F. Valeev, and F. Neese, "SparseMaps—A systematic infrastructure for reduced-scaling electronic structure methods. III. Linear-scaling multireference domain-based pair natural orbital $N$-electron valence perturbation theory," *J. Chem. Phys.* **144**, 094111 (2016).
10. F. Menezes, D. Kats, and H.-J. Werner, "Local complete active space second-order perturbation theory using pair natural orbitals (PNO-CASPT2)," *J. Chem. Phys.* **145**, 124115 (2016).
11. G. Li Manni, R. K. Carlson, S. Luo, D. Ma, J. Olsen, D. G. Truhlar, and L. Gagliardi, "Multiconfiguration Pair-Density Functional Theory," *J. Chem. Theory Comput.* **10**, 3669–3680 (2014).
12. R. K. Carlson, D. G. Truhlar, and L. Gagliardi, "Multiconfiguration Pair-Density Functional Theory: A Fully Translated Gradient Approximation and Its Performance for Transition Metal Dimers and the Spectroscopy of $\text{Re}_2\text{Cl}_8^{2-}$," *J. Chem. Theory Comput.* **11**, 4077–4085 (2015).
