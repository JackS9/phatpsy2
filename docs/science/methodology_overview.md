# Localized Valence-Bond Methodology Overview

**PHATPSY 2.0** is a **localized valence-bond (LVB)** quantum chemistry package built on exact one- and two-center Slater-Type Orbital (STO) integrals, explicit per-orbital spin and occupation declarations (`valence_config`), and exact-integral active-site embedding via the joint environment projector.

In one line: **LASSCF's structure with VBSCF's wavefunction, embedded.**

* **Literature positioning:** Nearest relatives are **VBSCF/BOVB** (XMVB); the comparison triangle is **BLW** (block-localized wavefunctions), **LASSCF** (localized active-space SCF), and **projection-based embedding**.
* **Dynamic correlation & honest limits:** PHATPSY 2.0 provides **opt-in post-VB dynamic correlation** ([MC-PDFT / OO-MC-PDFT](../user/mc_pdft.md) and [local pair-domain PT2 / OO-PT2](../user/pair_domain_pt2.md), defaults-off and mutually exclusive), and has **no full BOVB orbital breathing yet** (a breathing-orbital-style two-state NOCI workflow is demonstrated in the [LiF diabatic crossing primer](../user/lif_diabatic_crossing.md)).
* **Heritage:** For the 1978 PHATPSY dissertation origins, the three concepts retained by PHATPSY 2.0, the non-variational finding on bonded molecules that motivated the turn to exact-integral LVB, and the legacy `method: phatpsy_scf` engine, see [Heritage (1978 PHATPSY)](heritage/index.md).

---

## 1. Exact-Integral Localized Valence Bond (`LocalizedVB` / `MaskedVB`) & Active-Site Embedding

Exact determinant diagnostics (`phatpsy/vb_correction.py`) demonstrated that the legacy single-center model-potential/PK functional is non-variational on covalently bonded molecules, underestimating exact expectation values by $-0.68\text{ eV}$ ($\text{H}_2$ `DZP`) to $-75\text{ eV}$ ($\text{N}_2$ `DZP`). To restore variational behavior across shared covalent bonds, PHATPSY 2.0 separates every chemical system into two regions:

1. **Active Bonded Region ($\mathcal{A}$):** Evaluated with exact two-center prolate-spheroidal Neumann quadrature (`phatpsy/two_center_integrals.py`) and multi-center pair-density Poisson integration (`phatpsy/multicenter_integrals.py`), with zero empirical pair fitting. Orbitals are optimized in orbital-restricted AO domains (`LocalizedVBModel` and `MaskedVB` in `phatpsy/localized_vb.py`) using `strict_1c`, `bond_local` (Option 1), Blyholder chemisorption (`blyholder_r0`/`r1`/`r2`), or full `delocalized` domains, and quantified via the gauge-invariant principal-angle overlap diagnostic `own_atom_character`.
2. **Frozen Core & Non-Bonded Spectator Environment ($\mathcal{B}$):** Inner atomic shells ($1s^2$, $[\text{Ne}]$, $[\text{Ar}]$) and fixed-state spectators (`active: false` or clamped/fixed-state substrate atoms) are projected out via analytical Phillips-Kleinman / Huzinaga operators (`phatpsy/embedding.py`) across Levels **E1** (`exact_backprojected`), **E2** (`unprojected_eri` with charge-conserving metric renormalization $W$), and **E3** (`eri_free_2c`). Multi-atom slab/cluster environments use the **exact joint environment overlap inverse** $(S_{\mathcal{B}\mathcal{B}})^{-1}$ with unit projector scaling (`pk_scale = 1.0` identically), ensuring a strictly positive-definite valence pseudometric $\tilde{S}_{\text{eff}}$ on condensed-matter surfaces such as $\text{CO}/\text{Ni}(100)$ and $\text{NO}/\text{Ni}(100)$. Fitted single-center model potentials remain available strictly as an optional fast approximation for distant non-bonded spectators (`environment_embedding="model_potential"`) or via the heritage `method="phatpsy_scf"` option.

### 1.0b Spin-Resolved Spectator Embedding (Level S1)

For open-shell / magnetic spectator atoms (e.g., neutral Ni $[Ar]\,3d^8\,4s^2$, $15\alpha/13\beta$), `FrozenEnvironmentAtom` (`phatpsy/embedding.py`) carries spin-resolved orbital channels `(C_occ_alpha, C_occ_beta)` and occupation weights `(occ_weights_alpha, occ_weights_beta)` solved via symmetry-preserving one-center $(l,m)$-block ROHF (`FrozenEnvironmentAtom.from_atomic_rohf`) or loaded from `EmbeddedAtomState` dicts. In `embed_from_full_integrals` (`mode="exact_backprojected"`), Level S1 forms metric-orthonormal spin densities $D^{\mathcal{B}}_\alpha, D^{\mathcal{B}}_\beta$ via symmetric Löwdin `eigh` orthonormalization—preserving exact electron counts (e.g., `28.000` electrons per Ni even across overlapping neighbors)—and constructs spin-split effective Fock operators

$$F^{\mathcal{B}}_\alpha = h + J(D^{\mathcal{B}}_\alpha + D^{\mathcal{B}}_\beta) - K(D^{\mathcal{B}}_\alpha), \qquad F^{\mathcal{B}}_\beta = h + J(D^{\mathcal{B}}_\alpha + D^{\mathcal{B}}_\beta) - K(D^{\mathcal{B}}_\beta)$$

projected through a common closed-shell projector $L$ built from the natural orbitals of $\frac{1}{2}(D^{\mathcal{B}}_\alpha + D^{\mathcal{B}}_\beta)$ with occupation $\ge 0.95$ (rank 13 per Ni $15\alpha/13\beta$). When `h_alpha` and `h_beta` differ by more than $10^{-14}\text{ Ha}$, `LocalizedVB`/`MaskedVB` (`phatpsy/localized_vb.py`) and `solve_active_rdm12` (`phatpsy/correlation_remainder.py`) evaluate the active space with PySCF `fci.direct_uhf`. A weighted spin-averaged fallback (`occ_weights` without spin channels) preserves exact electron counts when spin-resolved orbitals are omitted, while purely closed-shell decks take the untouched spin-restricted path. Relative `spin_flip: true` on an `equivalent_to` spectator swaps $(\alpha \leftrightarrow \beta)$ (emitting a `UserWarning` when the gauge-invariant spin-density norm $\|S^{1/2}(D_\alpha - D_\beta)S^{1/2}\|_F$ is near zero). Analytical nuclear gradients return `False` for decks containing spin-polarized spectators. See `ROADMAP.md` (Method Completion: *Self-consistent spectator-atom equivalence super-cycle*).

### 1.0c Parent-Relative $O(3)$ Symmetry Transforms & Basis-Mismatch Projection

In the localized-VB spectator equivalence super-cycle (`phatpsy/symmetry_ops.py`), each equivalent spectator transforms its parent's localized orbitals under an order-independent, **parent-relative** orthogonal matrix $R \in O(3)$ (defaulting to the identity for pure translation; legacy sequential `LAST = IATOM - 1` coordinate chaining in `resolve_atom_coordinates` remains untouched for heritage `phatpsy_scf`). Each radial shell transforms as $\mathbf{c}'^{(l)} = U^{(l)}(R)\,\mathbf{c}^{(l)}$ with exact Condon-Shortley real spherical harmonics (`phatpsy/embedding.py:real_spherical_harmonics`):

$$U^{(l)}_{m, m'}(R) = \int_{S^2} S_{l, m}(\hat{\mathbf{r}})\,S_{l, m'}(R^T \hat{\mathbf{r}})\,d\Omega$$

evaluated via exact Gauss-Legendre $\times$ uniform-$\phi$ product quadrature for arbitrary angular momentum $l = 0, 1, 2, 3, \dots$ (avoiding the legacy Fortran `SYMOP` ignored-`GAMMA` limitation). Improper operations ($\det R = -1$, i.e., reflection, inversion, $S_n$) leave collinear spin channels unchanged (axial-vector spin); spin reversal is always an explicit `spin_flip: true`.

When a super-cycle spectator carries a different STO basis from its parent (e.g., `SZP_mixed` / `DZP_mixed`), `control.super_cycle_basis_mismatch` defaults to `"error"` (`R3`). Opting into `"project"` transfers occupied orbitals through the exact one-center cross-overlap $S_{ds}$ and thin SVD polar Löwdin orthonormalization $C_{\text{dst}} = S_{\text{dst}}^{-1/2} U V^T$ (with $M = S_{\text{dst}}^{-1/2} S_{ds} C_{\text{src,orth}} = U \Sigma V^T$), preserving exact electron counts and logging `min_projection_overlap = min(Sigma)` (emitting a `UserWarning` below `0.90`). See `ROADMAP.md` (Method Completion: *Self-consistent spectator-atom equivalence super-cycle*).

### 1.0d Spectator-Atom Equivalence Super-Cycle (Outer Fixed-Point Iteration)

When a spectator atom (`active: false`) declares `equivalent_to` pointing to an active atom (`active: true`) without opting out (`fixed_state: true` or `control.spectator_update: frozen`), PHATPSY 2.0 executes an outer self-consistency loop (`phatpsy/super_cycle.py`, `phatpsy/vb_driver.py`):

1. **Trigger & initial guess (`R1`, `R10`):** Only spectator $\to$ active references trigger the loop; active-to-active `equivalent_to` stays metadata. Any `embedded_state` on a super-cycle spectator acts as the cycle-0 initial guess (and remains frozen under opt-out).
2. **Gauge-invariant extraction, mixing & convergence (`R4`):** At each outer cycle, each active parent's spin-resolved 1-RDM is extracted in its one-center Löwdin metric (exact core + valence density for single-active clusters; Löwdin-partitioned diagonal block re-orthogonalized against the atom's frozen core for multi-active clusters), transformed by the parent-relative $O(3)$ operator (`phatpsy/symmetry_ops.py`) and optional relative `spin_flip`, and transferred under the basis-mismatch policy. The outer loop gates convergence on **both** $\lvert\Delta E\rvert \le \tau_E$ (default `1e-6 Ha`) and the **pre-mixed** gauge-invariant 1-RDM residual $\delta D_{\text{spec}} \le \tau_D$ (default `1e-5`), logging the closed-shell projector change $\delta P_B$. Mixing operates in Löwdin 1-RDM space with adaptive linear damping ($\alpha = 0.5$ default, halving on residual spikes) and SVD-regularized Pulay DIIS / Anderson acceleration from cycle 3 onward (N-representability guarded to $[0, 1]$), while warm-starting the inner `MaskedVB` orbitals and Track A Davidson CI vector.
3. **Variational status, post-VB correlation & gradients (`R5`, `R6`):** Each inner solve is variational in the active orbitals and CI coefficients at fixed spectator orbitals/projector, while the **outer super-cycle is a non-variational fixed-point iteration** (`variational_status: "non_variational_outer_fixed_point"`). Optional post-VB `MC-PDFT`/`OO-MC-PDFT`/`PT2`/`OO-PT2` (mutually exclusive, Contract C1) runs **once** after the variational VB super-cycle converges. Analytical nuclear gradients return `False` under active super-cycle and raise `ValueError` on `method="analytical"`; finite-difference gradients preserve `equivalent_to` with tightened tolerances.
4. **Defect/chemisorption guard & $\Delta E_{\text{env}}$ (`R11`):** Mapping a spectator onto an active parent with different heteroatom neighbors or strictly lower coordination ($\Delta\mathrm{CN} \ge 2$) emits a `UserWarning` recorded in `spectator_super_cycle["polarization_warnings"]`. For adsorption energies $E_{\text{ads}}$, prefer converging the clean slab via super-cycle, saving its `embedded_state`, and holding spectators frozen (`fixed_state: true`) in the adsorbate+slab run; `compute_environment_energy_shift(state_a, state_b)` reports $\Delta E_{\text{env}} = E_{\text{env}}(a) - E_{\text{env}}(b)$ from `embedding_diagnostics["env_core_energy_ha"]`.

### 1.0e Multi-`valence_config` CI Mixing, Entangled $O_h$ Bath & First-Principles QDPT-SOC

To enable emergent fractional atomic spin moments and variational mixing among competing local transition-metal configurations (for example, $3d^8 4s^2$, $3d^9 4s^1$, and $3d^{10} 4s^0$ in FCC Ni) without empirical parameter fitting, PHATPSY 2.0 implements the 4-stage architecture audited in `docs/development/valence-config-ci-audit.md` (rulings `R1`–`R12`, all Option A):

1. **Shell-resolved spin partitioning & restricted-config CI (`phatpsy/valence_config_ci.py`):** Spin densities are projected onto the orthogonal complement of the frozen noble-gas core ($\mathbf{P}_{\text{val}} = \mathbf{I} - \mathbf{D}_{\text{core}}\mathbf{S}$) before Löwdin partitioning into $3d$ ($l = 2$) and conduction (valence $l \in \{0, 1\}$) moments, conserving the exact per-atom sum rule ($\le 10^{-12}\,\mu_B$). Two-pass deterministic spatial-configuration pruning enforces per-atom `ValenceConfigSpec` manifolds, `max_d_holes`, `max_charge_transfer`, exact spin completeness, and the `1,000,000`-determinant pre-allocation guardrail. Orthonormal Löwdin configuration weights $(w_{d^8}, w_{d^9}, w_{d^{10}})$ are reported strictly as diagnostics (Jo & Sawatzky weights are model-derived references, never calibration targets).
2. **Smooth Pauli projection, SA-CI & entangled $O_h$ neighbor bath (`phatpsy/embedding.py`, `phatpsy/valence_config_ci.py`, `phatpsy/super_cycle.py`):** For fractional-occupation metallic spectators straddling the legacy `occ_tol = 0.95` rank boundary, `spectator_projector_mode="core_smooth_pauli"` pairs the frozen $[\text{Ar}]$ core projector with smooth occupation-weighted valence Pauli/Huzinaga operators, eliminating discontinuous $\delta P_B$ jumps. Degenerate cubic ground-state multiplets are equal-weight state-averaged (`vb_ci_state_average_degeneracy`), extracted under a spin-preserving Pauli-box neutrality guard (`super_cycle_neutrality_guard`), and coupled to a 6-orbital $O_h$ symmetry-adapted entangled neighbor bath (`entangled_bath="oh_6orb"`, `CAS(20e,12o)`) with DMET-style chemical potential neutrality (`solve_bath_chemical_potential`).
3. **First-principles QDPT-SOC & orbital magnetic moment (`phatpsy/qdpt_soc.py`):** Non-relativistic real CI states have strictly zero orbital moment ($\langle \hat{L}_z \rangle \equiv 0$), so spin-only runs report `orbital_moment_model="absent_no_soc"` and `total_moment_gate_status="blocked_on_soc"`. When `soc_mode="qdpt_somf"` (or `"qdpt_1e"`) is enabled, exact Condon–Shortley real-STO angular momentum integrals (built with the exact `S_ao` radial metric) and block-sliced one-center Breit–Pauli 1e + spherically averaged atomic mean-field SOMF (AMFI: 1e + 2e SSO/SOO; Heß et al. 1996, Neese 2005) spin-orbit operators are diagonalized in a complex Hermitian state-interaction basis over spin-free CI roots across $\Delta M_S \in \{0, \pm 1\}$ sectors, unlocking `total_moment_gate_status="evaluated"` for the total moment sum $\mu_{\text{tot}} = \mu_S + \mu_L$.
4. **Diagnostic `DZ` L-BOVB breathing-leg (`phatpsy/bovb_breathing_leg.py`):** `measure_ni_atomic_config_breathing` and `measure_ni_bovb_breathing_leg` quantify radial $3d/4s$ breathing across $d^8/d^9/d^{10}$ (`SZ` exact zero-breathing control: `0.000 eV` shift; `DZ` split radial basis: `-1.827 eV` $d^9 s^1 - d^8 s^2$ gap shift) without rewriting the production orthogonal CI engine.

### 1.1 Metric Horizontal Tangent-Space Projection for Domain-Constrained `MaskedVB`

In `MaskedVB` (`phatpsy/localized_vb.py`), each orbital $p$ is strictly confined to its declared AO domain $M_p \subseteq \{0, \dots, N_{\text{AO}}-1\}$ spanning $\mathcal{S}(M_p) = \{v \in \mathbb{R}^{N_{\text{AO}}} : v_\mu = 0\;\forall\mu \notin M_p\}$, equipped with the $S$-orthonormal domain basis $F_p \in \mathbb{R}^{N_{\text{AO}} \times d_p}$ ($F_p^T S F_p = I_{d_p}$, $\operatorname{supp}(F_p) \subseteq M_p$, with any frozen-core or linear-dependence nullspace modes below $10^{-10}\max(w_{\max}, 1)$ removed once).

For `vb_wavefunction == "cas"` (the sole supported wavefunction mode on `MaskedVB`; unsupported modes raise `NotImplementedError`), $E_{\text{CAS}}(X_i, X_a)$ depends solely on the partial flag $(\mathcal{V}_i, \mathcal{V}_i \oplus \mathcal{V}_a)$. The local redundant gauge subspace inside $\mathcal{S}(M_p)$ is

$$\mathcal{R}_k = \mathcal{V}_i \cap \mathcal{S}(M_k) \quad (k \in I), \qquad \mathcal{R}_a = (\mathcal{V}_i \oplus \mathcal{V}_a) \cap \mathcal{S}(M_a) \quad (a \in A),$$

identified exactly via the unit singular values ($\sigma_j = 1$) of $A_p = W_p^T S F_p$, where $W_k = C_i$ and $W_a = [C_i, C_a]$ are $S$-orthonormal bases of $\mathcal{V}_i$ and $\mathcal{V}_i \oplus \mathcal{V}_a$. The metric-orthogonal horizontal tangent space $\mathcal{T}_p = \mathcal{S}(M_p) \ominus_S \mathcal{R}_p$ removes per-orbital norm scaling, subset-mask rotations, and arbitrary partial-overlap subspace intersections without quadratic penalty weights or Gram-eigenvalue barriers, recovers the exact CASSCF non-redundant dimension $n_i n_a + n_i n_{\text{virt}} + n_a n_{\text{virt}}$ in the `delocalized` limit, and defines the intrinsic domain-constrained stationarity condition

$$\mathbf{g}_{\text{orb}, p}^{\text{proj}} = \Pi_{\mathcal{T}_p} F_p^T \frac{\partial E_{\text{CAS}}}{\partial v_p} = \mathbf{0},$$

paired with the exact spherical geodesic retraction $\tilde{u}_p(t) = \cos(t\|\Delta u_p\|_2) u_p + \sin(t\|\Delta u_p\|_2)\Delta u_p / \|\Delta u_p\|_2$ that preserves $\|v_p(t)\|_S = 1$ and $[v_p(t)]_\mu = 0\;\forall\mu\notin M_p$ identically.

### 1.2 Seed Independence & Per-System Variational Lowering Benchmark

Every `MaskedVB` / `LocalizedVB` calculation reports both `seed_casci_energy` ($E_{\text{CASCI}}(\text{seed})$) and `orbital_relaxation_lowering_ha` ($\Delta E_{\text{relax}} = E_{\text{opt}} - E_{\text{CASCI}}(\text{seed}) \le 0$) in `CalculationState` (`phatpsy/vb_driver.py`). The table below summarizes the committed seed-independence and variational-lowering benchmark (`tests/test_masked_orbital_optimization.py`, all-electron `STO-6G`, $\|\mathbf{g}_{\text{orb}}^{\text{proj}}\|_\infty \le 10^{-6}\text{ Ha}$) comparing default MO-projected / bond-vector seeds (**Seed A**) against isolated bare-atom one-center hybrids (**Seed B**, zero molecular RHF input) inside identical AO masks $M_p$:

| System (Basis) | Domain Mode | $E_{\text{CASCI}}(\text{Seed A})$ (Ha) | $E_{\text{CASCI}}(\text{Seed B})$ (Ha) | $E_{\text{opt}}$ (Ha) | $\Delta E_{\text{relax}}(\text{A})$ (Ha) | $\lvert E_{\text{opt}}(\text{A}) - E_{\text{opt}}(\text{B})\rvert$ (Ha) | $\|\mathbf{D}_1(\text{A}) - \mathbf{D}_1(\text{B})\|_F$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{H}_2$ $R_e$ (`DZP`) | `strict_1c` | $-0.7117151$ | $-0.6947111$ | $-0.7455227$ | $-0.033808$ | $2.66 \times 10^{-15}$ | $3.73 \times 10^{-7}$ |
| $\text{H}_2$ $R_e$ (`DZP`) | `bond_local` | $-0.7117151$ | $-0.6947111$ | $-0.7501033$ | $-0.038388$ | $1.03 \times 10^{-11}$ | $4.29 \times 10^{-6}$ |
| $\text{H}_2$ $1.5\,R_e$ (`DZP`) | `strict_1c` | $-1.0208428$ | $-0.9890698$ | $-1.0373793$ | $-0.016537$ | $2.80 \times 10^{-14}$ | $7.38 \times 10^{-7}$ |
| $\text{H}_2$ $1.5\,R_e$ (`DZP`) | `bond_local` | $-1.0208428$ | $-0.9890698$ | $-1.0398925$ | $-0.019050$ | $1.93 \times 10^{-14}$ | $2.81 \times 10^{-7}$ |
| $\text{LiH}$ $R_e$ (`DZ`) | `strict_1c` | $-7.9007098$ | $-7.8990114$ | $-7.9781138$ | $-0.077404$ | $3.38 \times 10^{-14}$ | $2.87 \times 10^{-7}$ |
| $\text{LiH}$ $R_e$ (`DZ`) | `bond_local` | $-7.9007098$ | $-7.8990114$ | $-7.9783573$ | $-0.077648$ | $8.88 \times 10^{-16}$ | $5.19 \times 10^{-9}$ |
| $\text{LiH}$ $1.5\,R_e$ (`DZ`) | `strict_1c` | $-7.8294713$ | $-7.8279604$ | $-7.9615909$ | $-0.132120$ | $8.88 \times 10^{-16}$ | $8.48 \times 10^{-8}$ |
| $\text{LiH}$ $1.5\,R_e$ (`DZ`) | `bond_local` | $-7.8294713$ | $-7.8279604$ | $-7.9616043$ | $-0.132133$ | $1.15 \times 10^{-14}$ | $5.42 \times 10^{-7}$ |
| $\text{HF}$ $R_e$ (`DZ`) | `strict_1c` | $-99.0050488$ | $-99.0008852$ | $-99.9683580$ | $-0.963309$ | $2.84 \times 10^{-14}$ | $1.64 \times 10^{-7}$ |
| $\text{HF}$ $R_e$ (`DZ`) | `bond_local` | $-99.0050488$ | $-99.0334862$ | $-99.9734822$ | $-0.968433$ | $2.84 \times 10^{-14}$ | $8.97 \times 10^{-8}$ |
| $\text{HF}$ $1.5\,R_e$ (`DZ`) | `strict_1c` | $-98.8682762$ | $-98.8636949$ | $-99.9500774$ | $-1.081801$ | $0.00 \times 10^{0}$ | $3.07 \times 10^{-7}$ |
| $\text{HF}$ $1.5\,R_e$ (`DZ`) | `bond_local` | $-98.8682762$ | $-98.8636949$ | $-99.9538643$ | $-1.085588$ | $0.00 \times 10^{0}$ | $3.18 \times 10^{-7}$ |
| $\text{N}_2$ $R_e$ (`DZ`) | `strict_1c` | $-104.4579289$ | $-103.5508384$ | $-104.9261081$ | $-0.468179$ | $4.26 \times 10^{-14}$ | $5.51 \times 10^{-7}$ |
| $\text{N}_2$ $R_e$ (`DZ`) | `bond_local` | $-104.4579289$ | $-103.5508384$ | $-104.9339208$ | $-0.475992$ | $2.64 \times 10^{-12}$ | $6.72 \times 10^{-6}$ |
| $\text{N}_2$ $1.5\,R_e$ (`DZ`) | `strict_1c` | $-107.9128344$ | $-107.8128923$ | $-108.4916158$ | $-0.578781$ | $5.68 \times 10^{-14}$ | $1.06 \times 10^{-6}$ |
| $\text{N}_2$ $1.5\,R_e$ (`DZ`) | `bond_local` | $-107.9128344$ | $-107.8128923$ | $-108.4934338$ | $-0.580599$ | $5.97 \times 10^{-13}$ | $4.87 \times 10^{-6}$ |
| $\text{CO}$ $R_e$ (`DZ`) | `strict_1c` | $-111.9718463$ | $-112.0559506$ | $-112.7488470$ | $-0.777001$ | $1.42 \times 10^{-13}$ | $2.65 \times 10^{-6}$ |
| $\text{CO}$ $R_e$ (`DZ`) | `bond_local` | $-111.9718463$ | $-112.0559506$ | $-112.7658663$ | $-0.794020$ | $7.25 \times 10^{-13}$ | $1.48 \times 10^{-6}$ |
| $\text{CO}$ $1.5\,R_e$ (`DZ`) | `strict_1c` | $-111.4331122$ | $-111.6989493$ | $-112.6034525$ | $-1.170340$ | $5.68 \times 10^{-14}$ | $3.91 \times 10^{-7}$ |
| $\text{CO}$ $1.5\,R_e$ (`DZ`) | `bond_local` | $-111.4331122$ | $-111.6989493$ | $-112.6146015$ | $-1.181489$ | $1.99 \times 10^{-13}$ | $8.99 \times 10^{-7}$ |
| $\text{H}_2\text{O}$ (`DZ`) | `strict_1c` | $-75.3794024$ | $-75.3878107$ | $-75.9491618$ | $-0.569759$ | $1.42 \times 10^{-14}$ | $2.67 \times 10^{-7}$ |
| $\text{H}_2\text{O}$ (`DZ`) | `bond_local` | $-75.3794024$ | $-75.3878107$ | $-75.9577785$ | $-0.578376$ | $1.42 \times 10^{-13}$ | $3.64 \times 10^{-7}$ |
| $\text{C}_2\text{H}_4\text{O}$ (`EO_localized_vb.yaml`) | `bond_local` | $-152.1185652$ | $-151.7902386$ | $-152.2951928$ | $-0.176628$ | $2.84 \times 10^{-14}$ | $3.52 \times 10^{-8}$ |

A third deterministic intra-domain orthogonal rotation check ($\exp(\kappa_{\text{dom}})$, $\|\kappa_{\text{dom}}\|_\infty = 0.30\text{ rad}$, preserving point-group/spin sector) likewise converges to the same $E_{\text{opt}}$ ($< 10^{-6}\text{ Ha}$) and $\mathbf{D}_1$ ($< 10^{-4}$) across all 23 rows (`tests/test_masked_orbital_optimization.py`).

### 1.3 Locality-Cost Benchmark at Variationally Optimized Orbitals

Measuring the energetic cost of orbital locality across the strictly nested 5-rung domain ladder $M^{(1)} \subseteq M^{(2)} \subseteq M^{(3)} \subseteq M^{(4)} \subseteq M^{(5)}$ (`tools/locality_analysis.py`, `tests/test_masked_orbital_optimization.py`) cleanly decomposes the unoptimized apparent cost into **pure domain-restriction cost** ($\Delta E_{\text{domain}} = E_{\text{opt}}(M) - E_{\text{CASSCF}} \ge 0$) and **constructed-seed error removed by orbital optimization** ($\Delta E_{\text{seed}} = E_{\text{CASCI}}(\text{seed}, M) - E_{\text{opt}}(M) \ge 0$):

| System (Basis) | `strict_1c` $\Delta E_{\text{domain}}$ (eV) | `bond_local_active` $\Delta E_{\text{domain}}$ (eV) | `bond_local_lp` $\Delta E_{\text{domain}}$ (eV) | `bond_local_h` $\Delta E_{\text{domain}}$ (eV) | `delocalized` $\Delta E_{\text{domain}}$ (eV) | Seed Error Removed $\Delta E_{\text{seed}}$ (eV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{H}_2\text{O}$ (`DZ`) | $+0.2453$ | $+0.0109$ | $+0.0000$ | $+0.0000$ | $+0.0000$ | $+15.53\text{--}15.78$ |
| $\text{N}_2$ (`DZ`) | $+0.5953$ | $+0.3827$ | $+0.0213$ | $+0.0213$ | $+0.0000$ | $+12.74\text{--}13.34$ |
| $\text{CO}$ (`DZ`) | $+0.5340$ | $+0.0709$ | $+0.0013$ | $+0.0013$ | $+0.0000$ | $+21.14\text{--}21.68$ |
| $\text{HF}$ (`DZ`) | $+0.1464$ | $+0.0070$ | $+0.0000$ | $+0.0000$ | $+0.0000$ | $+26.21\text{--}26.36$ |
| $\text{LiH}$ (`DZ`) | $+0.0066$ | $+0.0000$ | $+0.0000$ | $+0.0000$ | $+0.0000$ | $+2.11$ |
| $\text{H}_2\text{O}$ (`ADF-TZP`) | $+0.4846$ | $+0.2107$ | $+0.0206$ | $+0.0114$ | $+0.0000$ | $+127.29\text{--}127.77$ |
| $\text{N}_2$ (`ADF-TZP`) | $+0.5692$ | $+0.1460$ | $+0.0376$ | $+0.0376$ | $+0.0000$ | $+290.44\text{--}291.01$ |
| $\text{CO}$ (`ADF-TZP`) | $+0.5237$ | $+0.0553$ | $+0.0088$ | $+0.0088$ | $+0.0000$ | $+174.01\text{--}174.54$ |
| $\text{HF}$ (`ADF-TZP`) | $+0.2276$ | $+0.1120$ | $+0.0023$ | $+0.0023$ | $+0.0000$ | $+22.52\text{--}22.75$ |
| $\text{LiH}$ (`ADF-TZP`) | $+0.0408$ | $+0.0012$ | $+0.0012$ | $+0.0012$ | $+0.0000$ | $+1.42\text{--}1.46$ |

Across all 10 system/basis combinations (all-electron `STO-6G`), $E_{\text{opt}}(M)$ decreases strictly monotonically along the nested ladder down to the independent PySCF `mcscf.CASSCF` reference ($|E_{\text{opt}}(\text{delocalized}) - E_{\text{CASSCF}}| < 10^{-8}\text{ Ha}$), while the pure domain-restriction cost at bond-local valence lone pairs (`bond_local_lp`) is only $0.000\text{--}0.038\text{ eV}$ — three to four orders of magnitude smaller than the $1.4\text{--}291\text{ eV}$ constructed-seed error removed by intra-domain variational optimization. Gauge-invariant principal-angle `own_atom_character` (`phatpsy/localized_vb.py`) is verified invariant to $< 10^{-12}$ under arbitrary nonsingular intra-subspace transformations.

### 1.4 Exact-Integral Environment Embedding (`exact_joint_pk` & Quadrature-Free `model_potential`)

For non-bonded spectator environments (`AtomConfig.active=False`), PHATPSY 2.0 provides two parameter-free, closed-form embedding tiers in `phatpsy/embedding.py` and `phatpsy/exact_2c_potentials.py` (detailed with full calibration and held-out $R$-curve tables in [Model Potentials Reference](model_potentials.md)):

1. **General 3D ERI-Free Joint-PK (`environment_embedding="exact_joint_pk"`, `embed_polyatomic_in_environment`):** Combines exact analytical all-multipole `one_center_coulomb_potential`, exact analytical two-center overlaps (`compute_gensab`/`compute_rotsab`), true joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}$ across all overlapping environment pairs $(E_i, E_j)$ at unit scaling (`pk_scale = 1.0`), unified `occ_weights` ($w_k \in [0, 1]$), and charge-conserving active ERI renormalization (`_renormalize_active_eri`), reproducing full-integral Level E2 (`unprojected_eri`) to $< 0.1\text{ mHa}$ on 3D non-collinear complexes without $O(N^4)$ environment ERIs.
2. **Quadrature-Free Analytical `model_potential` (`environment_embedding="model_potential"`, `embed_model_potential_spectators`):** Evaluates exact analytical $L = 0$ Poisson electrostatics via Fortran `compute_genvab` (`exact_l0_poisson_expansion`) plus $L = 1, 2$ multipole asymptotics, exact joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}$ back-projection, and zero-parameter symmetric Mulliken 2c-RI short-range exchange. Verified on the locked 7-system Held-Out Validation Set (`tools/validate_env_boundary_curves.py`, `data/diagnostics/env_boundary_validation.json`) to satisfy $|\Delta E_{\text{env}}(R)| \le 1.0\text{ mHa}$ on interaction energies beyond the documented demotion radii ($R_{\text{demote}} = 5.33\text{--}8.67\text{ Bohr}$) with strictly positive $\lambda_{\min}(\tilde{\mathbf{S}}_{\text{eff}}) > 0$ everywhere.

---

## 2. Embedded Analytical Gradients, Surface Thermochemistry, and Core-Hole Spectroscopy

To support unconstrained 3D catalytic surface optimization and vibrational/XPS analysis on embedded metal plaquettes, PHATPSY 2.0 layers three exact capabilities atop the localized VB engine:

1. **Exact-Backprojected `STO-KG` Analytical Nuclear Gradients Without CPHF (`phatpsy/vb_driver.py`):**
   Under Level E1 (`exact_backprojected` core and spectator embedding), the embedded valence energy $E_{\text{emb}}(\tilde{X}_i, \tilde{X}_a; \mathbf{R})$ equals the full-system `CASCI` expectation value $E_{\text{full}}([C_{\text{env}}, L\tilde{X}_i], L\tilde{X}_a; \mathbf{R})$, where $L(\mathbf{R}) = I_A - D_{\mathcal{B}}(\mathbf{R}) S(\mathbf{R}) I_A$ and $D_{\mathcal{B}} = C_{\text{env}} (C_{\text{env}}^T S C_{\text{env}})^{-1} C_{\text{env}}^T$ projects against all frozen core and closed-shell spectator orbitals $C_{\text{env}}$. After removing the 1-center active-core nullspace from $(\tilde{X}_i, \tilde{X}_a)$, lifting directly into $(X_i^{\text{full}} = [C_{\text{env}}, \tilde{X}_i], X_a^{\text{full}} = \tilde{X}_a)$ turns every Pulay derivative of $L(\mathbf{R})$ into the closed-form Schur-complement metric response $\Delta(\partial E/\partial S)$ contracted against `int1e_ipovlp`—requiring zero CPHF iterations when orbital parameters $(\tilde{X}_i, \tilde{X}_a)$ are variationally stationary.
2. **Clamped-Substrate Partial Hessians & Harmonic Adsorbate Thermochemistry (`phatpsy/vibrations.py`):**
   When surface substrate atoms are clamped (`fixed: true` in the current schema), mass-weighted Hessians are restricted to the $3 N_{\text{free}} \times 3 N_{\text{free}}$ un-clamped sub-block without ideal-gas Eckart T/R projection, preserving all frustrated translations and rotations as genuine surface vibrational modes while eliminating spurious zero-frequency modes on clamped metal atoms. Adsorbate free energies $G_{\text{ads}}(T)$ (`is_adsorbate=True`) omit 3D gas translation/rotation partitions and the ideal-gas $+RT$ PV enthalpy term, retain unfloored ZPVE, and apply a $50\text{ cm}^{-1}$ quasi-RRHO frequency floor strictly to thermal $E_{\text{vib}}, S_{\text{vib}}, C_v$.
3. **Spin-Resolved Mayer Bond Orders & Bagus/Siegbahn CVS-$\Delta\text{CASSCF}$ Core-1s Spectroscopy (`phatpsy/chemisorption.py`):**
   Alongside Koopmans orbital-energy core shifts (`method_label="koopmans_orbital_energy"`, which overestimate experimental XPS absolute binding energies by $\sim 15\text{ eV}$ due to unrelaxed core holes), `compute_delta_casscf_core_1s_be` explicitly opens a single $1s$ core orbital $c_{1s}$ on a target atom, projects valence orbitals orthogonal via $P_{\perp 1s}$, enforces $n_{1s} = 1$ via the Hermitian core-valence-separation (CVS) penalty $\Lambda(\hat{n}_0 - 1)^2$, and relaxes all valence shells via BFGS across spin-adapted high- and low-spin core-hole multiplets (`compute_mayer_bond_orders` simultaneously tracks spin-resolved $B_{AB}$ bond weakening).
4. **Ferromagnetic $\text{Ni}(100)$ Plaquette Active Space (`build_surface_plaquette_vb_specs`, `phatpsy/vb_driver.py`):**
   Following the ferromagnetic $\text{CO}/\text{Ni}(100)$ formulation, each active metal center in an embedded $\text{Ni}_k$ plaquette is modeled in its $3d^8 4s^2\,^3F$ state with two unpaired high-spin active electrons per $\text{Ni}$ ($4$ localized inactive + $2$ active orbitals per active $\text{Ni}$, yielding a `(2k, 0)` high-spin single determinant with `net_spin = 2k` on clean $\text{Ni}_k$). Adsorbing paramagnetic $\text{NO}(X\,^2\Pi)$ (`5` inactive including Blyholder $5\sigma$ donation + `2` degenerate $2\pi^*$ active orbitals) couples antiferromagnetically between $\text{Ni}$ $3d$ and $\text{NO}$ $2\pi^*$ (`net_spin = 2k - 1`), forming $\text{CAS}(2k+1, 2k+2)$ across $\text{Ni}_2$, $\text{Ni}_4/\text{Ni}_9$, and the 1978 $\text{Ni}_5$ cluster.

---

## 3. Localized Valence-Bond (LVB) Orbitals & Directed Hybridization

### A. Explicit Per-Orbital Spin & Alternating Spin on Bipartite Graphs

In PHATPSY 2.0, spin is declared explicitly per atom and per orbital (`AtomConfig.spin` and `valence_config`):

* Alternating-spin ($\alpha$/$\beta$) assignments on bonded atoms form the standard closed-shell valence-bond pairing construction, while ferromagnetic and spin-frustrated configurations (e.g., ferromagnetic $\text{Ni}(100)$ plaquettes) are first-class inputs.
* Bipartite graph alternating-spin assignment is available via [`phatpsy/spin.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/spin.py) for closed-shell organic and main-group topologies.

### B. Directed Hybrid Starting Orbital Seeding ($sp^n, dsp^2, d^2sp^3, \delta$)

To construct chemically faithful localized valence-bond starting orbitals ([`phatpsy/hybrids.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/hybrids.py)):

* **Hybrid Registry:** Predefined standard hybridizations for both main-group ($sp, sp^2, sp^3$, bent, pyramidal, pure $p$) and transition-metal systems ($dsp^2$ square planar, $d^2sp^3 / sp^3d^2$ octahedral, $dsp^3$ trigonal bipyramidal, $sd^3$ tetrahedral, $sd, \delta$).
* **$SO(3)$ Kabsch Alignment:** Canonical hybrid geometry templates (e.g. ideal tetrahedral angles $\arccos(-1/3) \approx 109.47^\circ$, trigonal planar $120^\circ$) are dynamically rotated into molecular alignment by solving the Kabsch problem (SVD of the cross-covariance matrix $\mathbf{H} = \sum_k \mathbf{p}_k \mathbf{q}_k^T = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$) targeting actual neighbor bond vectors:

    $$\mathbf{R} = \mathbf{V} \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & \det(\mathbf{V}\mathbf{U}^T) \end{pmatrix} \mathbf{U}^T$$

* **Quadrupolar $d$-Orbital Rotation:** Cartesian $d$-orbital basis functions ($d_{z^2}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{xy}$) transform under 3D spatial rotation $\mathbf{R}$ according to rank-2 spherical tensor contraction:

    $$D^{(2)}_{ba}(\mathbf{R}) = 2\,\operatorname{Tr}\left(\mathbf{Q}_b\, \mathbf{R} \mathbf{Q}_a \mathbf{R}^T\right)$$

  where $\mathbf{Q}_a$ are the symmetric traceless representation matrices of the $d$-orbitals.
* **$\delta$-Bonding Channels:** In addition to $\sigma$ and $\pi$ channels, unhybridized face-to-face or side-by-side transition metal orbitals ($d_{x^2-y^2}, d_{xy}$) form $\delta$-bonding pairs with four nodal planes intersecting along the internuclear axis.
* **Skeletal & Named Assignment:** Hybrid configurations can be inferred automatically from bonded neighbors or specified directly in YAML decks (`hybridization: "sp3"` or `"dsp2"`) and Python decks (`AtomConfig(..., hybridization="dsp2")`).

---

## 4. Slater-Type Orbital (STO) Basis Sets & Phase Conventions

PHATPSY 2.0 expands orbitals in **Slater-Type Orbitals (STOs)**, which satisfy the exact nuclear cusp condition and exponential asymptotic decay.

### Polarized Slater-Type Orbital (`DZP` / `SZP`) & ADF STO Tiers

To describe molecular polarization, quadrupole moments, chemical bond anisotropy, and directional back-bonding (e.g. $d_\pi$--$\pi^*$ interactions in metal carbonyls), PHATPSY 2.0 provides minimal (`SZ`), double-zeta (`DZ`), polarized (`SZP` / `DZP`, `POLARIZATION_PARAMETERS` in `phatpsy/basis.py`, covering $Z=1$--$54$ with ADF literature exponents for $Z=1$--$18$), `THAKKAR` ($Z=1$--$103$), and **ADF ZORA STO tiers** (`ADF-DZ`, `ADF-TZP`, `ADF-TZ2P`, `ADF-QZ4P`, covering $Z=1$--$118$):

* **Hydrogen and Helium ($Z=1$--$2$):** Augmented with a $2p$ polarization shell ($l=1$, $m=0, \pm 1$; e.g. $\zeta_{2p} = 1.25\ \text{a.u.}^{-1}$ for H).
* **First-Row Elements ($\text{Li}$--$\text{Ne}$):** Augmented with a full $3d$ polarization shell ($l=2$, $m=0, \pm 1, \pm 2$; 5 real components; e.g. $\zeta_{3d} = 2.00\ \text{a.u.}^{-1}$ for O).
* **Second-Row Elements ($\text{Na}$--$\text{Ar}$):** Augmented with a $3d$ polarization shell.
* Heavier elements (including transition metals) also have full all-electron coverage in the **ADF STO tiers** (`ADF-DZ` through `ADF-QZ4P`, $Z=1$--$118$).

### High Angular Momentum Slater Normalization

Real Slater-Type Orbitals are evaluated on 3D coordinate grids with exact analytical normalization:

$$\chi_{nlm}(\mathbf{r}) = N_n(\zeta) r^{n-1} e^{-\zeta r} S_{lm}(\theta, \phi)$$

$$N_n(\zeta) = \frac{(2\zeta)^{n + 1/2}}{\sqrt{(2n)!}}$$

where $S_{lm}$ are real spherical harmonics with exact orthonormalization $\int S_{lm} S_{l'm'} d\Omega = \delta_{ll'} \delta_{mm'}$.

!!! note "Phase convention"
    The real harmonics carry the Condon-Shortley phase $(-1)^{|m|}$, matching the Fortran two-center kernels (`gensab`/`rotsab` in `src/twocenter.f90`) and hence the orbital coefficients. With $m = +1 \to x$ and $m = -1 \to y$, $p_x$, $p_y$, $d_{xz}$ and $d_{yz}$ are the negatives of their plain Cartesian forms, while $s$, $p_z$, $d_{z^2}$, $d_{x^2-y^2}$ and $d_{xy}$ are not. Grid evaluation (`phatpsy/volumetric.py`) and directed-hybrid seeding (`phatpsy/hybrids.py`) both use this convention; it is checked against the Fortran overlap kernel in `tests/test_sto_phase_convention.py`.

---

## 5. Special Atomic Centers, Deck Vocabulary & Spatial Symmetry

PHATPSY 2.0 distinguishes atomic roles along four orthogonal axes (settled deck vocabulary):

1. **Kind — Physical vs. Virtual (`virtual: true`):** Every atom is either physical (carries a nucleus and electrons) or **virtual** (provides local coordination neighborhood / external potentials without contributing nuclear charges or electrons to the molecular system; never used for BSSE counterpoise). The legacy word "real" is retired.
2. **Electronic state — Variational vs. Fixed State (`fixed_state`):** A **fixed-state** atom has its orbitals and occupations prescribed rather than variationally relaxed (the electronic-state axis). Inner atomic shells held invariant during valence relaxation are **frozen cores**.
3. **Position — Free vs. Clamped (`clamped`; deprecated alias `fixed`):** A **clamped** atom has its nuclear position held during geometry optimization, MD, and vibrational Hessians.
4. **Participation — Active Region vs. Environment:** The term **active** is reserved strictly for orbitals/the active space (CAS sense) and the active embedding region ($\mathcal{A}$ vs. environment $\mathcal{B}$).
5. **Equivalence Rule & Spatial Symmetry:** An equivalent atom (`equivalent_to`) inherits any unspecified axis from its reference atom's treatment (kind, state, position, participation); explicitly declared axes override inheritance on that axis only. Symmetry operations (`symmetry_op`: `-1` reflection, `-2` inversion, `N >= 2` $C_N$ rotation; `symmetry_axis`: `1`/`"z"`, `10`/`"y"`, `100`/`"x"`) transform orbitals via Clebsch-Gordan coefficients and Wigner rotation matrices (`SYMOP`, `SYMXYZ`).

---

## 6. Surface Chemisorption Hierarchy ($\text{CO}$ & $\text{NO}$ on $\text{Ni}(100)$)

Chemisorption on transition-metal surfaces is structured as a 4-stage embedded progression (originating in Chapter IX of the 1978 dissertation and carried forward into the embedded-plaquette LVB architecture):

1. **Isolated Molecule ($\text{NO}$ / $\text{CO}$):** Gas-phase reference geometry, vibrational frequency ($\omega_e$), dipole moment ($\mu$), and core $1s$ binding energies.
2. **Embedded Bulk Metal Atom ($\text{Ni}_{\text{bulk}}$):** 12-coordinated ferromagnetic FCC cluster (`examples/ni13.yaml`, `cutoff: 5.0` Bohr) yielding the bulk reference embedded-atom state (`data/ni_bulk_embedded.json`).
3. **Clean Embedded Surface Slab ($\text{Ni}(100)$):** 3-layer ferromagnetic embedded slab (`examples/ni_100_slab.yaml`) yielding transferable surface (`data/ni_surf_embedded.json`) and subsurface (`data/ni_sub_embedded.json`) embedded-atom states, with Layer 3 boundary atoms held as fixed-state virtual bulk centers.
4. **Chemisorbed Complex ($\text{CO}/\text{Ni}(100)$ or $\text{NO}/\text{Ni}(100)$):** Adsorbate + active surface metal center(s) (e.g., $\text{Ni}_2$ or $\text{Ni}_4/\text{Ni}_9$ plaquette) embedded in clamped, fixed-state surface and subsurface neighbors.

---

## 7. Minimum Energy Reaction Pathways: CI-NEB, Dimer Method & IRC

PHATPSY 2.0 provides a unified suite for mapping chemical reaction mechanisms, finding first-order saddle points, and tracing reaction coordinates:

### A. Climbing-Image Nudged Elastic Band (CI-NEB)

The CI-NEB method ([`phatpsy/neb.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/neb.py)) discretizes the transition path between a reactant and product into an elastic band of $N$ images $\{\mathbf{R}_0, \mathbf{R}_1, \dots, \mathbf{R}_{N-1}\}$ (seeded via IDPP interpolation):

1. **Henkelman-Jónsson Improved Tangents:** Tangents $\hat{\boldsymbol{\tau}}_i$ are evaluated using the energy ordering of neighboring images to prevent kinking and corner-cutting:

    $$\boldsymbol{\tau}_i = \begin{cases} 
    \boldsymbol{\tau}_i^+ & \text{if } V_{i+1} > V_i > V_{i-1} \\
    \boldsymbol{\tau}_i^- & \text{if } V_{i+1} < V_i < V_{i-1} \\
    \Delta V_{\max} \boldsymbol{\tau}_i^+ + \Delta V_{\min} \boldsymbol{\tau}_i^- & \text{otherwise}
    \end{cases}$$

2. **Force Decomposition:** True potential forces and spring forces are decoupled:

    $$\mathbf{F}_i = (\mathbf{F}_i^{\text{spring}} \cdot \hat{\boldsymbol{\tau}}_i) \hat{\boldsymbol{\tau}}_i + [\mathbf{F}_i^{\text{true}} - (\mathbf{F}_i^{\text{true}} \cdot \hat{\boldsymbol{\tau}}_i) \hat{\boldsymbol{\tau}}_i]$$

3. **Climbing-Image Saddle Point Location:** The highest-energy image inverts the parallel component of the true gradient:

    $$\mathbf{F}_{i_{\max}} = \mathbf{F}_{i_{\max}}^{\text{true}} - 2 (\mathbf{F}_{i_{\max}}^{\text{true}} \cdot \hat{\boldsymbol{\tau}}_{i_{\max}}) \hat{\boldsymbol{\tau}}_{i_{\max}}$$

   driving the climbing image precisely to the saddle point without extra spring forces.
4. **Optimizers:** Supports L-BFGS and QuickMin band relaxation with delayed climbing-image activation.

### B. Dimer Method & P-RFO Saddle Point Refinement

The Heyden/Bell/Henkelman Dimer method ([`phatpsy/dimer.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/dimer.py)) refines saddle points using only first derivatives (gradients):

1. Two images separated by $2\Delta R$ define a dimer with orientation vector $\hat{\mathbf{N}}$:

    $$\mathbf{R}_1 = \mathbf{R}_0 + \Delta R \hat{\mathbf{N}}, \quad \mathbf{R}_2 = \mathbf{R}_0 - \Delta R \hat{\mathbf{N}}$$

2. **Rotational Search:** The dimer rotates to align $\hat{\mathbf{N}}$ with the lowest curvature eigenmode:

    $$C = \frac{(\mathbf{F}_1 - \mathbf{F}_2) \cdot \hat{\mathbf{N}}}{2 \Delta R}$$

3. **Translational Step:** The midpoint moves under an effective inverted force:

    $$\mathbf{F}^\dagger = \begin{cases}
    -\mathbf{F}_0 + 2(\mathbf{F}_0 \cdot \hat{\mathbf{N}}) \hat{\mathbf{N}} & \text{if } C < 0 \\
    -(\mathbf{F}_0 \cdot \hat{\mathbf{N}}) \hat{\mathbf{N}} & \text{if } C > 0
    \end{cases}$$

### C. Intrinsic Reaction Coordinate (IRC)

The IRC path ([`phatpsy/irc.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/irc.py)) traces the steepest-descent path in mass-weighted coordinates from a verified first-order transition state to reactants and products (Euler, Gonzalez-Schlegel, and Page-McIver LQA integrators):

$$\frac{d\mathbf{x}}{ds} = -\frac{\mathbf{g}_x}{\|\mathbf{g}_x\|}, \quad \mathbf{x}_A = \sqrt{M_A} \mathbf{R}_A$$

---

## 8. Harmonic Vibrational Frequencies & Statistical Thermochemistry

Second derivatives of the electronic energy define the Cartesian Hessian matrix ([`phatpsy/vibrations.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/vibrations.py)):

$$H_{Ai, Bj} = \frac{\partial^2 E}{\partial R_{Ai} \partial R_{Bj}} \approx \frac{g_{Ai}(R_{Bj} + h) - g_{Ai}(R_{Bj} - h)}{2h}$$

### Eckart-Sayvetz Translation/Rotation Projection

For unconstrained gas-phase molecules, the mass-weighted Hessian $\mathbf{H}_M = \mathbf{M}^{-1/2} \mathbf{H} \mathbf{M}^{-1/2}$ is projected using the Eckart projector $\mathbf{P}$ to remove the 6 (5 for linear) rigid-body modes:

$$\mathbf{P} = \mathbf{I} - \mathbf{D} (\mathbf{D}^T \mathbf{D})^{-1} \mathbf{D}^T, \quad \mathbf{H}_M^{\text{proj}} = \mathbf{P} \mathbf{H}_M \mathbf{P}$$

Diagonalization yields eigenvalues $\lambda_k = \omega_k^2$, converted to harmonic vibrational wavenumbers $\tilde{\nu}_k = \sqrt{\lambda_k} / (2 \pi c)\ [\text{cm}^{-1}]$. For adsorbates on clamped substrates, see §2.2 above.

### Statistical Thermochemistry (Ideal Gas / RRHO)

From the normal mode spectrum $\{\nu_k\}$ and moments of inertia:

$$E_{\text{ZPVE}} = \frac{1}{2} \sum_k h \nu_k$$

$$H(T) = E_{\text{electronic}} + E_{\text{ZPVE}} + E_{\text{trans}}(T) + E_{\text{rot}}(T) + E_{\text{vib}}(T) + k_B T$$

$$G(T) = H(T) - T [S_{\text{trans}}(T) + S_{\text{rot}}(T) + S_{\text{vib}}(T) + S_{\text{elec}}(T)]$$

---

## 9. Born-Oppenheimer Molecular Dynamics (BOMD)

Time-dependent nuclear dynamics on the Born-Oppenheimer ground-state potential energy surface are integrated via the **Velocity Verlet algorithm** ([`phatpsy/md.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/md.py)):

$$\mathbf{R}(t + \Delta t) = \mathbf{R}(t) + \mathbf{v}(t) \Delta t + \frac{1}{2} \mathbf{a}(t) \Delta t^2, \quad \mathbf{v}(t + \Delta t) = \mathbf{v}(t) + \frac{1}{2} [\mathbf{a}(t) + \mathbf{a}(t + \Delta t)] \Delta t$$

where $\mathbf{a}_A = -\mathbf{g}_A / M_A$.

* **Ensembles & Thermostats:** NVE microcanonical, Berendsen weak-coupling ($\lambda = \sqrt{1 + (\Delta t/\tau)(T_0/T(t) - 1)}$), and Andersen stochastic collision thermostat.
* **Clamped Substrate Constraints:** Atoms clamped in the deck (`fixed: true` in the current schema) maintain $\mathbf{v}_A = \mathbf{0}$ and $\mathbf{a}_A = \mathbf{0}$.

---

## 10. Analytical Cartesian Gradients & Physical Invariants

For the exact-backprojected LVB nuclear gradients without CPHF, see §2.1 above. For the closed-form two-center STO radial derivative recurrences ($dA_n/d\alpha = -A_{n+1}$, $dB_m/d\beta = -B_{m+1}$), diatomic Cartesian Jacobians, Wigner rotation matrix derivatives, and CPHF / Z-vector response on the heritage SCF surface, consult [Analytical Cartesian Gradients](analytical_gradients.md).

All unconstrained molecular gradients satisfy:

1. **Translational Invariance:** $\sum_{A=1}^{N_{\text{atom}}} \mathbf{F}_A = \mathbf{0}$.
2. **Rotational Invariance:** $\sum_{A=1}^{N_{\text{atom}}} \mathbf{R}_A \times \mathbf{F}_A = \mathbf{0}$.
3. **Point-Group Symmetry:** Orthogonal force components vanish identically along symmetry constraints.

---

## 11. Electronic, Optical & Magnetic (EOM) Polarizability & Spectroscopic Properties

The response property engine in [`phatpsy/eom.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/eom.py) computes:

* **Origin-Invariant Dipole & Traceless Quadrupole Tensors** referenced to the center of nuclear charge $\mathbf{R}_0 = \sum_A Z_A \mathbf{R}_A / \sum_A Z_A$:

    $$\boldsymbol{\mu} = \sum_A Z_A (\mathbf{R}_A - \mathbf{R}_0) - \int (\mathbf{r} - \mathbf{R}_0) \rho(\mathbf{r}) d^3r, \quad \mathbf{\Theta}_{\alpha\beta} = \frac{1}{2} \left[ 3 Q_{\alpha\beta} - \operatorname{Tr}(\mathbf{Q}) \delta_{\alpha\beta} \right]$$

* **Sum-Over-States (SOS) Static & Dynamic Polarizability:**

    $$\boldsymbol{\alpha}(0) = 2 \sum_{i \in \text{occ}} \sum_{a \in \text{vir}} \frac{\boldsymbol{\mu}_{ia} \otimes \boldsymbol{\mu}_{ia}}{\Delta \varepsilon_{ia}}, \quad \boldsymbol{\alpha}(\omega) = 2 \sum_{i \in \text{occ}} \sum_{a \in \text{vir}} \frac{\Delta \varepsilon_{ia}}{\Delta \varepsilon_{ia}^2 - \omega^2} \boldsymbol{\mu}_{ia} \otimes \boldsymbol{\mu}_{ia}$$

* **Magnetic Susceptibility Tensors:**

    $$\boldsymbol{\chi}_{\text{dia}} = -\frac{e^2}{4 m_e c^2} \langle \mathbf{r}^2 \mathbf{I} - \mathbf{r} \otimes \mathbf{r} \rangle, \quad \boldsymbol{\chi}_{\text{para}} = \frac{e^2}{2 m_e^2 c^2} \sum_{i \in \text{occ}} \sum_{a \in \text{vir}} \frac{\langle \psi_i | \hat{\mathbf{L}} | \psi_a \rangle \otimes \langle \psi_a | \hat{\mathbf{L}} | \psi_i \rangle}{\Delta \varepsilon_{ia}}$$

---

## 12. Semi-Classical Dispersion Corrections: DFT-D3(BJ)

Long-range London dispersion forces can be added via Grimme's **DFT-D3(BJ)** energy and analytical gradient ([`phatpsy/dispersion.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/dispersion.py)):

$$E_{\text{disp}} = -\frac{1}{2} \sum_{A \neq B} \left[ s_6 \frac{C_6^{AB}}{R_{AB}^6 + [R_0^{AB}(a_1, a_2)]^6} + s_8 \frac{C_8^{AB}}{R_{AB}^8 + [R_0^{AB}(a_1, a_2)]^8} \right]$$

with $R_0^{AB}(a_1, a_2) = a_1 \sqrt{3 R_{0,A} R_{0,B}} + a_2$, $C_6^{AB} = \sqrt{C_6^A C_6^B}$, and $C_8^{AB} = 3 C_6^{AB} (R_{0,A} R_{0,B})$.

---

## 13. Heritage Reference

For the 1978 Projected Hamiltonian SCF formulation, EWMO charge equilibration, Phillips-Kleinman / spherical model-potential fitting, and dissertation equation mappings, see:

* [Heritage Overview (1978 PHATPSY)](heritage/index.md)
* [1978 Projected Hamiltonian SCF](heritage/projected_hamiltonian_1978.md)
* [Dissertation Equation Mapping](equation_mapping.md)
* [Model Potentials & Screening Fits](model_potentials.md)

*For design notes and archived implementation plans, see [Developer Notes & Provenance](../development/provenance.md).*
