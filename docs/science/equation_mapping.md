# Equation & Routine Mapping: Dissertation to Code (Heritage)

!!! note "Heritage Documentation (1978 PHATPSY)"
    This page maps equations from Jack A. Smith's 1978 Ph.D. dissertation to the original FORTRAN routines and the heritage `method: phatpsy_scf` engine (`src/*.f90`). For PHATPSY 2.0's primary Localized Valence-Bond (LVB) methodology, see [Localized Valence-Bond Methodology](methodology_overview.md) and [Heritage Overview](heritage/index.md).

> **Source:** Jack A. Smith, *A Projected Hamiltonian Approach to Polyatomic Systems* (1978).  
> **Primary LaTeX Reference:** [`PhD_Thesis/PHATPSY.tex`](https://github.com/JackS9/phatpsy2/blob/master/PhD_Thesis/PHATPSY.tex)

This document provides a line-of-sight mapping connecting key mathematical derivations in the PhD dissertation to original legacy FORTRAN routines and their modernized Fortran 2018 / Python equivalents.

---

## 1. Chapter 2: One-Electron Operator & Atom-in-Molecule Subspace Partitioning

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (2.5)** | $F \phi = \varepsilon \phi$ | `src/oneint.f` | `src/state.f90`, `src/scf.f90` | Localized atomic spin-orbital secular equation |
| **Eq. (2.12)** | $\langle \phi_i^A \mid \phi_j^B \rangle = 0$ | `src/scf.f` | `src/scf.f90` | Interatomic orbital orthogonality condition |
| **Eq. (2.25)** | $P = \sum_{j \in B} \vert\phi_j^B\rangle \langle \phi_j^B\vert$ | `src/oneint.f` | `src/scf.f90` | Projection operator onto neighboring atom ($B$) subspace |
| **Eq. (2.34)** | $T_{\mu\nu} = -\frac{1}{2} \langle \chi_\mu \mid \nabla^2 \mid \chi_\nu \rangle$ | `src/oneint.f` | `src/twocenter.f90`, `src/scf.f90` | Kinetic energy matrix in STO basis |

---

## 2. Chapter 3: Energy-Dependent Pseudopotential for Atom-Atom Partitioning

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (3.12)** | $V_{\text{PK}} = \sum_{j \in B} (\varepsilon - \varepsilon_j^B) \vert\phi_j^B\rangle \langle \phi_j^B\vert$ | `src/scf.f`, `fokmat.f` | `src/scf.f90` | Interatomic Phillips-Kleinman Pauli exclusion pseudopotential |
| **Eq. (3.30)** | $M = 1 - \sum_k (1 - \lambda_k) \vert\phi_k^B\rangle \langle \phi_k^B\vert$ | `src/scf.f` | `src/scf.f90` | Approximate pseudometric operator for energy dependence |
| **Eq. (3.45)** | $F C = \varepsilon M C$ | `src/scf.f`, `eispak.f` | `src/scf.f90`, `src/linalg.f90` | Generalized secular equation (solved via LAPACK `DSPEVD`/`DSPEV`) |
| **Modern §1.2** | $V_{\text{PK}}(E) = \sum_{j} (E_{\text{ref}} - \varepsilon_j) \vert\phi_j\rangle\langle\phi_j\vert$ | — | `src/scf.f90` | Energy-dependent PK operator with unit scale `PKSCAL=1.0` |
| **Modern §1.2b** | $V_{\text{PK}} = 0,\ M = \mathbf{S}$ for $Z = 1$ | — | `src/scf.f90` | Hydrogen core-exemption invariant: H $1s$ is valence-like, so the energy-weighted projector (thesis Eq. III-24) is negligible while the unweighted pseudometric would over-project the bonding orbital; enables universal `PKSCAL=1.0` |

---

## 3. Chapter 4: Model Interatomic Coulomb Potential

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (4.15)** | $V^B(r) = -Z_B^*/r + \sum_k c_k^B e^{-\zeta_k r}$ | `src/analys.f` | `src/analys.f90` | Spherical exponential model potential expansion |
| **Eq. (4.28)** | $\sum_k c_k^B = -Z_B + Z_B^*$ | `src/analys.f` | `src/analys.f90` | Nuclear cusp constraint at $r=0$ (`WGT0`) |
| **Eq. (4.35)** | $\int \nabla^2 V^B d^3r = 4\pi Q_B$ | `src/analys.f` | `src/analys.f90` | Poisson total electronic charge constraint (`WGT1`) |
| **Eq. (4.48)** | $\min \sum_i w_i (V_{\text{exact}}(r_i) - V_{\text{model}}(r_i))^2$ | `src/analys.f` | `src/analys.f90` (LAPACK `DGELSD`) | Constrained SVD least-squares model potential fitting |

---

## 4. Chapter 5: Nonlocal Model Exchange & Modern DFT Kernels

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (5.10)** | $K_{\mu\nu} = \langle \chi_\mu \mid V_X \mid \chi_\nu \rangle$ | `src/twoint.f`, `fokmat.f` | `src/scf.f90` | Interatomic exchange potential integrals |
| **Eq. (5.24)** | $P_{X} = \sum_{k} \alpha_k \vert\phi_k\rangle \langle \phi_k\vert$ | `src/fokmat.f` | `src/scf.f90` | Projected local density exchange approximation |
| **Modern §1.3** | $V_X^{\text{LDA}}(\rho) = -\frac{3\alpha}{2} (3\rho/\pi)^{1/3}$ | — | `src/exchange_dft.f90`, `phatpsy/exchange_dft.py` | Local Slater exchange kernel ($N=64$ radial quadrature) |
| **Modern §1.3** | $F_x^{\text{B88}}(s), F_x^{\text{PBE}}(s)$ | — | `src/exchange_dft.f90`, `phatpsy/exchange_dft.py` | Becke88 and PBE GGA gradient-corrected exchange |

---

## 5. Chapter 6: Energy-Weighted Maximum Overlap, Propagator & Populations

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (6.14)** | $G(E) = (E \cdot S - H)^{-1}$ | `src/ewmo.f` | `src/ewmo.f90`, `phatpsy/ewmo.py` | One-electron Green's function / Propagator |
| **Eq. (6.28)** | $\rho(E) = -\frac{1}{\pi} \text{Im} \operatorname{Tr} [G(E^+)]$ | `src/ewmo.f` | `src/ewmo.f90` | Spectral density of states decomposition |
| **Eq. (6.42)** | $S^{-1/2} H S^{-1/2} = U \Lambda U^\dagger$ | `src/lowdin.f`, `ewmo.f` | `src/ewmo.f90`, `src/linalg.f90` | Lowdin symmetric orthogonalization (LAPACK `DSPEVD`) |
| **Modern §1.4** | $\mathbf{P}_{\text{Lowdin}} = \mathbf{S}^{1/2} \mathbf{D} \mathbf{S}^{1/2}$ | — | `src/density.f90` (`lowdin_pop`) | Symmetrically orthogonalized Lowdin population analysis |

---

## 6. Chapters 7 & 8: Grand-Canonical Hartree-Fock, Equilibration & Subsystem Energies

| Dissertation Eq. | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Eq. (7.18)** | $n_i = [1 + \exp((\varepsilon_i - \mu)/\Theta)]^{-1}$ | `src/contrl.f`, `scf.f` | `src/contrl.f90`, `src/ewmo.f90` | Fermi-Dirac thermal occupation numbers (`solve_fermi_level`) |
| **Modern §1.4** | $\min \|\sum_k c_k \mathbf{e}^{(k)}\|^2$ | — | `phatpsy/diis.py`, `phatpsy/driver.py` | Pulay DIIS charge acceleration with total charge conservation |
| **Eq. (8.22)** | $\langle V \rangle / \langle T \rangle \to -2.0$ | `src/ewmo.f` | `src/contrl.f90`, `phatpsy/driver.py` | Virial theorem evaluation check |
| **Modern §1.1** | $E_{\text{total}} = E_{\text{cluster}} + E_{\text{env}}^{\text{bulk}} + E_{\text{embed}}$ | — | `phatpsy/subsystem.py` | Physical subsystem energy formulation & embedding |

---

## 7. Spatial Symmetry, Equivalent Atoms & Special Centers

| Operational Concept | Mathematical Operation | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Equivalent Atom Spatial Mapping** | $\mathbf{R}_{\text{eq}} = \mathcal{R}_{\text{sym}} \mathbf{R}_{\text{gen}}$ | `src/symxyz.f` | `src/symmetry.f90`, `phatpsy/schema.py` | Generates XYZ coordinates for `NEQAT` atoms using `ISYM`/`IXYZ` |
| **Orbital Symmetry Transformation** | $C_{\mu i}^{(\text{eq})} = D(R) C_{\mu i}^{(\text{gen})}$ | `src/symop.f` | `src/symmetry.f90`, `phatpsy/schema.py` | Transforms STO coefficients and model potential via Wigner $D$-matrices |
| **Spin-Flipping on Symmetry** | $\alpha \leftrightarrow \beta$ | `src/flip.f` | `src/linalg.f90`, `phatpsy/schema.py` | Exchanges spin manifolds when `QFLIP=T` (LVB singlet generation) |
| **Fixed (Frozen) Environment Atoms** | $\delta V_{\text{fixed}} = 0, \delta C_{\text{fixed}} = 0$ | `src/atomic.f`, `scf.f`, `analys.f` | `src/scf.f90`, `src/analys.f90` | Freezes orbitals and potential (`QFIXED=T`); bypasses SCF iterations |
| **Virtual Atoms (Coordination Completion)** | $V_{\text{ext}} \neq 0, \text{excluded at EWMO}$ | `src/atomic.f`, `bloop.f` | `src/atomic.f90`, `phatpsy/schema.py` | Completes local coordination environment during atomic stage; excluded from molecular EWMO calculation (`QVIRTL=T`) |

---

## 8. Dispersion & Polarized Basis Sets

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **DFT-D3(BJ) Dispersion Energy** | $E_{\text{disp}} = -\frac{1}{2}\sum [s_6 \frac{C_6}{R^6 + R_0^6} + s_8 \frac{C_8}{R^8 + R_0^8}]$ | — | `phatpsy/dispersion.py` | Grimme D3 with Becke-Johnson rational damping |
| **Analytical Dispersion Gradient** | $\mathbf{g}_{\text{disp}} = -\nabla E_{\text{disp}}$ | — | `phatpsy/dispersion.py` | Analytical Cartesian dispersion force vector |
| **DZP Polarized STOs** | $2p$ on $\text{H}$/$\text{He}$, $3d$ on $\text{Li}$--$\text{Ar}$ | — | `phatpsy/basis.py` (`POLARIZATION_PARAMETERS`) | Polarization basis functions for directional bonding |
| **Slater Spherical Normalization** | $N_n(\zeta) = (2\zeta)^{n+1/2}/\sqrt{(2n)!}$ | `src/genfac.f`, `src/gennrm.f` | `src/modelpot.f90`, `phatpsy/basis.py` | Normalization of high-$l$ spherical harmonics |

---

## 9. EOM Polarizability & Spectroscopic Properties

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Invariant Permanent Dipole** | $\boldsymbol{\mu} = \sum Z_A (\mathbf{R}_A - \mathbf{R}_0) - \int (\mathbf{r}-\mathbf{R}_0)\rho d^3r$ | `src/prop.f` | `phatpsy/eom.py` | Center-of-charge referenced permanent dipole |
| **Traceless Quadrupole Tensor** | $\mathbf{\Theta} = \frac{1}{2}(3\mathbf{Q} - \operatorname{Tr}(\mathbf{Q})\mathbf{I})$ | — | `phatpsy/eom.py` | Real-space 3D grid second-moment tensor |
| **SOS Dynamic Polarizability** | $\boldsymbol{\alpha}(\omega) = 2 \sum \frac{\Delta \varepsilon}{\Delta \varepsilon^2 - \omega^2} \boldsymbol{\mu}_{ia} \otimes \boldsymbol{\mu}_{ia}$ | — | `phatpsy/eom.py` | Frequency-dependent optical response tensor |
| **Oscillator Strengths** | $f_{ia} = \frac{2}{3} \Delta \varepsilon_{ia} \|\boldsymbol{\mu}_{ia}\|^2$ | — | `phatpsy/eom.py` | Transition dipoles and UV-Vis absorption intensities |
| **Magnetic Susceptibility** | $\boldsymbol{\chi} = \boldsymbol{\chi}_{\text{dia}} + \boldsymbol{\chi}_{\text{para}}$ | — | `phatpsy/eom.py` | Van Vleck paramagnetic & diamagnetic tensors |

---

## 10. Nuclear Gradients, Vibrations & BOMD

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Analytical Nuclear Gradient** | $\mathbf{g}_A = -\mathbf{F}_A = \mathbf{g}_A^{\text{elec}} + \mathbf{g}_A^{\text{nuc}} + \mathbf{g}_A^{\text{disp}}$ | — | `phatpsy/driver.py` (`gradient`) | Conservative Cartesian forces ($\sum \mathbf{F} = \mathbf{0}$) |
| **Cartesian Hessian Matrix** | $H_{ij} = \partial^2 E / \partial x_i \partial x_j$ | — | `phatpsy/vibrations.py` | Central finite-difference energy curvature |
| **Eckart-Sayvetz Projector** | $\mathbf{P} = \mathbf{I} - \mathbf{D}(\mathbf{D}^T \mathbf{D})^{-1}\mathbf{D}^T$ | — | `phatpsy/vibrations.py` | Projects out 6 rigid translations and rotations |
| **Harmonic Vibrational Frequencies** | $\tilde{\nu} = \sqrt{\lambda} / (2\pi c)$ | — | `phatpsy/vibrations.py` | Mass-weighted normal modes and frequencies ($\text{cm}^{-1}$) |
| **Statistical Thermochemistry** | $H(T), S(T), G(T), E_{\text{ZPVE}}$ | — | `phatpsy/vibrations.py` | RRHO enthalpy, entropy, and Gibbs free energy |
| **Velocity Verlet BOMD** | $\mathbf{R}(t+\Delta t) = \mathbf{R} + \mathbf{v}\Delta t + \frac{1}{2}\mathbf{a}\Delta t^2$ | — | `phatpsy/md.py` | Microcanonical NVE dynamics with energy conservation |
| **Canonical Thermostats** | Berendsen ($\tau$), Andersen ($\nu_{\text{coll}}$) | — | `phatpsy/md.py` | NVT constant-temperature molecular dynamics |

---

## 11. Reaction Pathways, Saddle Points & IRC

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Henkelman-Jónsson Tangents** | $\hat{\boldsymbol{\tau}}_i(V_{i+1}, V_i, V_{i-1})$ | — | `phatpsy/neb.py` | Energy-ordered tangents to prevent path kinking |
| **Climbing-Image NEB** | $\mathbf{F}_{i_{\max}} = \mathbf{F}^{\text{true}} - 2(\mathbf{F}^{\text{true}}\cdot\hat{\boldsymbol{\tau}})\hat{\boldsymbol{\tau}}$ | — | `phatpsy/neb.py` | Rigorous saddle point location without spring force |
| **QuickMin Optimizer** | $\mathbf{v} \to (\mathbf{v}\cdot\hat{\mathbf{F}})\hat{\mathbf{F}}$ | — | `phatpsy/neb.py`, `phatpsy/dimer.py` | Projected velocity damping path optimizer |
| **Dimer Method Saddle Refinement** | $\mathbf{F}^\dagger = -\mathbf{F} + 2(\mathbf{F}\cdot\hat{\mathbf{N}})\hat{\mathbf{N}}$ | — | `phatpsy/dimer.py` | Gradient-only saddle search along lowest eigenmode |
| **Intrinsic Reaction Coordinate** | $d\mathbf{x}/ds = -\mathbf{g}_x / \|\mathbf{g}_x\|$ | — | `phatpsy/irc.py` | Mass-weighted steepest descent from transition state |
| **Activation Barriers** | $\Delta E_f^\ddagger, \Delta E_r^\ddagger, \Delta E_{\text{rxn}}$ | — | `phatpsy/neb.py`, `phatpsy/irc.py` | Forward/reverse barriers and reaction thermodynamics |

---

## 12. Analytical Cartesian Gradients

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Coulomb Nuclear Repulsion Gradient** | $\mathbf{g}_A^{\text{nuc}} = -Z_A \sum_{B \neq A} Z_B \frac{\mathbf{R}_{AB}}{R_{AB}^3}$ | — | `phatpsy/gradients.py` (`_eval_grad_nuc`) | Pairwise Coulomb internuclear point-charge force |
| **Elliptical Auxiliary Recurrences** | $\frac{dA_n}{d\alpha} = -A_{n+1},\; \frac{dB_m}{d\beta} = -B_{m+1}$ | `src/auxil.f` | `src/twocenter.f90` (`calc_two_center_sto_derivs`) | Closed-form derivatives of prolate spheroidal integrals |
| **Internuclear Frame Cartesian Jacobian** | $\nabla_A = -\hat{\mathbf{R}} \frac{\partial}{\partial R} - \frac{1}{R}\left(\hat{\boldsymbol{\theta}} \frac{\partial}{\partial \theta} + \frac{\hat{\boldsymbol{\phi}}}{\sin\theta} \frac{\partial}{\partial \phi}\right)$ | — | `src/twocenter.f90`, `phatpsy/gradients.py` | Mapping internuclear derivatives $(R, \theta, \phi)$ to Cartesian $\mathbb{R}^3$ |
| **Wigner $D$-Matrix Angular Derivatives** | $\frac{\partial \mathbf{D}(\Omega)}{\partial \theta}, \frac{\partial \mathbf{D}(\Omega)}{\partial \phi}$ | `src/rotmat.f` | `src/twocenter.f90` (`calc_two_center_sto_derivs`) | Closed-form spherical harmonic frame rotation derivatives |
| **Pulay Overlap Gradient** | $\mathbf{g}_A^{\text{pulay}} = -\sum_{\mu\nu} W_{\mu\nu} \nabla_A S_{\mu\nu}$ | — | `phatpsy/gradients.py` (`_eval_grad_overlap`) | Energy-weighted density matrix $\mathbf{W}$ contraction |
| **Model Potential Gradient** | $\mathbf{g}_A^{\text{mod}} = \sum_{\mu\nu} P_{\mu\nu} \nabla_A V_{\mu\nu}^{\text{mod}}$ | — | `src/twocenter.f90`, `phatpsy/gradients.py` (`_eval_grad_modpot`) | Closed-form one-electron attraction/exchange derivatives |
| **Phillips-Kleinman Projector Gradient** | $\operatorname{Tr}(\mathbf{P}_A \nabla_A \mathbf{S}_{AB} \mathbf{K}_B \mathbf{S}_{AB}^T + \mathbf{P}_B \mathbf{S}_{BA} \mathbf{K}_A \nabla_A \mathbf{S}_{BA}^T)$ | — | `src/state.f90`, `phatpsy/gradients.py` (`_eval_grad_pk`) | Atom-partitioned PK core projector gradient |
| **Hydrogen Core Projection Exemption** | $\mathbf{K}_H = \mathbf{0}$ for $Z_A \le 1$ | — | `src/atomic.f90`, `src/state.f90`, `phatpsy/gradients.py` | Core projector rigorously zero for 1-electron atoms |
| **Analytical Dispersion Gradient** | $\mathbf{g}_A^{\text{disp}} = -\nabla_A E_{\text{disp}}$ | — | `phatpsy/dispersion.py` (`dispersion_gradient`) | Grimme DFT-D3(BJ) analytical dispersion force |

---

## 13. Masked Orbital Optimization (Metric Horizontal Tangent Space)

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Orthonormal Domain Basis** | $F_p^T S F_p = I_{d_p}$, $\operatorname{supp}(F_p) \subseteq M_p$ | — | `phatpsy/localized_vb.py` (`MaskedVB.domain_bases`) | Metric-orthonormal AO domain basis with nullspace modes ($w \le 10^{-10} w_{\max}$) removed |
| **Redundant Gauge Subspace** | $\mathcal{R}_k = \mathcal{V}_i \cap \mathcal{S}(M_k)$, $\mathcal{R}_a = (\mathcal{V}_i \oplus \mathcal{V}_a) \cap \mathcal{S}(M_a)$ | — | `phatpsy/localized_vb.py` (`MaskedVB.horizontal_tangent_space`) | Unit singular vectors ($\sigma_j = 1$) of $A_p = W_p^T S F_p$ |
| **Horizontal Projected Orbital Gradient** | $\mathbf{g}_{\text{orb}, p}^{\text{proj}} = \Pi_{\mathcal{T}_p} F_p^T \frac{\partial E_{\text{CAS}}}{\partial v_p}$, $\mathcal{T}_p = \mathcal{S}(M_p) \ominus_S \mathcal{R}_p$ | — | `phatpsy/localized_vb.py` (`MaskedVB.projected_energy_and_grad`) | Intrinsic domain-constrained stationarity gradient with zero gauge drift |
| **Domain-Preserving Spherical Retraction** | $\tilde{u}_p(t) = \cos(t\|\Delta u_p\|)u_p + \sin(t\|\Delta u_p\|)\frac{\Delta u_p}{\|\Delta u_p\|}$, $v_p = F_p \tilde{u}_p$ | — | `phatpsy/localized_vb.py` (`MaskedVB.retract`) | Exact $S$-norm and mask-confinement preserving retraction ($[v_p]_\mu = 0\;\forall\mu\notin M_p$) |

---

## 14. Exact-Integral Non-Bonded Environment Embedding & Analytical Two-Center Kernels

| Operational Concept | Mathematical Expression | Legacy Routine | Modernized Code | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Exact Channel Sum-Rule Decomposition** | $E_{\text{det}} = E_{\text{intra}, A} + E_{\text{intra}, B} + E_{\text{elst}}^{\text{exact}} + \Delta E_{\text{orth}, 1e} + \Delta E_{\text{orth}, J} + E_{K,\text{inter}}^{\text{exact}} + \Delta E_{K,\text{intra}}$ | — | `phatpsy/env_diagnostics.py` (`decompose_pair_channels`) | Machine-precision ($< 10^{-12}\text{ Ha}$) exact reference channel decomposition on frozen orbitals |
| **Analytical Two-Center Overlap** | $S_{\mu\nu}^{AB} = \langle \chi_\mu^A \mid \chi_\nu^B \rangle$ | `GENSAB`, `ROTSAB` | `phatpsy/exact_2c_potentials.py` (`analytical_two_center_overlap`) | Closed-form 3D STO overlap via Fortran `compute_gensab` + `compute_rotsab` ($< 10^{-12}$ vs `ProlateGrid`) |
| **Exact $L = 0$ Poisson Expansion in `genvab` Basis** | $V_{\text{es}, L=0}^E(r) = -\frac{Z_E - N_{\text{el}}^E}{r} - \sum_k c_k r^{p_k - 1} e^{-\zeta_k r}$ | `GENVAB` | `phatpsy/exact_2c_potentials.py` (`exact_l0_poisson_expansion`, `analytical_l0_electrostatic_matrix`) | Zero-quadrature, zero-fit analytical two-center electrostatic penetration via `compute_genvab` (`lv >= 0`) |
| **3D ERI-Free Joint-PK Embedding** | $\tilde{\mathbf{S}}_{\text{eff}} = \mathbf{S}_{\mathcal{A}\mathcal{A}} - \mathbf{S}_{\mathcal{A}\mathcal{B}}(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}\mathbf{S}_{\mathcal{B}\mathcal{A}}$, $\tilde{\mathbf{h}} = \mathbf{L}^T \mathbf{F}^{\mathcal{B}} \mathbf{L}$, $\tilde{\mathbf{V}}_{\mathcal{A}} = \mathbf{W}^{\otimes 4}\mathbf{V}_{\mathcal{A}\mathcal{A}\mathcal{A}\mathcal{A}}$ | — | `phatpsy/embedding.py` (`embed_polyatomic_in_environment`) | General 3D Level E3 embedding with full $(E_i, E_j)$ joint $(\mathbf{S}_{\mathcal{B}\mathcal{B}}^{\text{orb}})^{-1}$ and `pk_scale = 1.0` |
| **Symmetric Mulliken 2c-RI Short-Range Exchange** | $\mathbf{K}_{AA}^{(E,\text{2c-RI})} = \frac{1}{4}\mathbf{M}_{AE}\mathbf{K}_{EE}\mathbf{M}_{AE}^T + \frac{1}{4}\mathbf{K}_{AA}(\mathbf{M}_{EA}^T \mathbf{D}_{\text{half},E}\mathbf{M}_{EA}) + \frac{1}{2 R_{AE}}\mathbf{S}_{AE}\mathbf{D}_{\text{half},E}\mathbf{S}_{EA}$ | `XPOT2` (retired on spectator path) | `phatpsy/embedding.py` (`embed_model_potential_spectators`) | Zero-parameter, quadrature-free short-range spectator exchange ($< 0.53\text{ mHa}$ across non-bonded Calibration Set) |
| **Internal-Reference Screening Fit ($Z = 1\dots 36$)** | $\min_{\{\zeta_k^Z\}} \sum_R w(R)\left\lvert(\rho_{\text{probe}}\mid V_{\text{fit}}^Z)(R) - (\rho_{\text{probe}}\mid V_{\text{exact}, L=0}^Z)(R)\right\rvert^2$, $w_k \ge 0, \sum_k w_k = 1$ | `ANALYS` (`TFEXP`) | `phatpsy/screening_fit.py` (`fit_element_screening_exponents`, `get_internal_screening_exponents`) | Opt-in compact $K = 5\text{--}6$ element screening exponents fitted strictly to exact two-center STO integrals |


