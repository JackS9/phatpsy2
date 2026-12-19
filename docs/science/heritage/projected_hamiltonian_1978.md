# 1978 Projected Hamiltonian SCF (Heritage)

!!! note "Heritage Documentation"
    This page preserves the 1978 Projected Hamiltonian SCF formulation (Sections 1–5 of the original methodology overview) for historical reference and for the heritage `method: phatpsy_scf` engine. For PHATPSY 2.0's primary **Localized Valence-Bond (LVB)** method, see [Localized Valence-Bond Methodology](../methodology_overview.md). For why PHATPSY 2.0 turned from this single-center functional to exact-integral LVB, see [Heritage Overview](index.md#3-why-phatpsy-20-turned-to-exact-integral-localized-vb-stage-3-finding).

> **Source:** Jack A. Smith, *A Projected Hamiltonian Approach to Polyatomic Systems*, Ph.D. Dissertation, Department of Chemistry & Quantum Theory Project, University of Florida (1978).  
> **Reference Text:** [`PhD_Thesis/PHATPSY.tex`](https://github.com/JackS9/phatpsy2/blob/master/PhD_Thesis/PHATPSY.tex) | Archival Scanned: [`PhD_Thesis/projectedhamilto00smit.pdf`](https://github.com/JackS9/phatpsy2/blob/master/PhD_Thesis/projectedhamilto00smit.pdf)

---

## 1. Scientific Motivation and Scope (1978 Formulation)

Non-empirical electronic structure calculations on large polyatomic molecules, chemisorption systems, and transition-metal clusters (e.g., $\text{CO}$ on $\text{Ni}(100)$, $\text{Ag}_{13}$, $\text{Ni}_{16}$) were historically hindered by:

1. The computational cost of four-center two-electron integrals $\langle \mu \nu | \lambda \sigma \rangle$.
2. The presence of tightly bound, chemically inert atomic core electrons that dominate total electronic energy but contribute little to chemical bonding.

The 1978 **PHATPSY** (*Projected Hamiltonian Approach to Polyatomic Systems*) SCF methodology addressed these bottlenecks through:

* **Atom-in-Molecule Subspace Partitioning:** Partitioning the molecular Hilbert space into local atomic subspaces centered on individual nuclei ($\mathcal{H} = \mathcal{H}_A \oplus \mathcal{H}_B \oplus \dots$).
* **Interatomic Phillips-Kleinman Pseudopotentials:** Enforcing Pauli exclusion between an atomic center and the occupied orbital space of neighboring atoms — via a generalized **Phillips-Kleinman pseudopotential** whose projection manifold is atom-partitioned (summed over neighboring centers) and core-selective through energy weighting — with **pseudometrics** handling the energy dependence.
* **Model Interatomic Potentials:** Replacing multi-center electron-electron integrals with self-consistently fitted local spherical model potentials.
* **Slater-Type Orbital (STO) Basis Functions:** Employing analytical exponential basis functions rather than contracted Gaussians for accurate cusp behavior and long-range asymptotic decay.

---

## 2. Atom-in-Molecule Subspace Partitioning (Chapter 2)

Rather than forcing molecular orbitals to be symmetry-adapted canonical functions delocalized over the entire molecule, the 1978 formulation uses **localized atomic orbitals** centered on individual atomic sites:

$$\mathcal{H} = \mathcal{H}_A \oplus \mathcal{H}_B \oplus \mathcal{H}_{B'} \dots$$

When solving for the electronic structure on a chosen atomic center $A$, all remaining atoms in the system ($B, B', \dots$) are treated as its chemical environment.

To ensure that spin-orbitals on center $A$ and center $B$ are simultaneous eigenfunctions of the total effective one-electron operator $F$, they must be mutually non-interacting through $F$:

$$\langle \phi_i^A | F | \phi_j^B \rangle = 0$$

A sufficient condition for this non-interaction is that the orbitals on different atomic centers be kept **strictly orthogonal**:

$$\langle \phi_i^A | \phi_j^B \rangle = 0$$

Let $P$ represent the projector onto the orbital subspace of all other atoms in the environment ($B, B', \dots$):

$$P = \sum_{j \in \{B, B', \dots\}} |\phi_j^B\rangle \langle \phi_j^B|$$

with the complementary projector onto atom $A$'s localized subspace:

$$Q = 1 - P$$

The true localized orbital $|\psi_i^A\rangle$ is related to a smooth pseudowavefunction $|\tilde{\psi}_i^A\rangle$ via:

$$|\psi_i^A\rangle = Q |\tilde{\psi}_i^A\rangle = (1 - P) |\tilde{\psi}_i^A\rangle$$

---

## 3. The Atom-Partitioned Phillips-Kleinman Pseudopotential (Chapter 3)

The central operator of 1978 PHATPSY is a **generalized Phillips-Kleinman pseudopotential with an atom-partitioned projection manifold**: the projector sums the occupied orbital spaces of neighboring atomic centers, atom by atom, while the $(\varepsilon - \varepsilon_i^B)$ energy dependence dynamically suppresses valence-like contributions — so core-valence separation emerges as the *effective* behavior without requiring explicit core/valence labeling (thesis Eq. III-24).

Substituting the projected atomic orbital $(1 - P)|\tilde{\psi}_i^A\rangle$ into the secular equation yields:

$$(1 - P) (F - \varepsilon_i) (1 - P) |\tilde{\psi}_i^A\rangle = 0$$

which can be expressed as a modified secular equation containing an interatomic repulsive pseudopotential:

$$(F + V_{\text{PK}} - \varepsilon_i) |\tilde{\psi}_i^A\rangle = 0$$

where the Phillips-Kleinman operator projects out the states of neighboring atoms:

$$V_{\text{PK}} = \sum_{j \in \{B\}} (\varepsilon_i - \varepsilon_j^B) |\phi_j^B\rangle \langle \phi_j^B|$$

Physically, $V_{\text{PK}}$ acts as an effective interatomic repulsive potential that enforces the **Pauli Exclusion Principle** between interacting atoms, preventing electrons on center $A$ from collapsing into the occupied orbital space of center $B$.

### Energy-Dependent $V_{\text{PK}}(E)$ & Theoretical Unit Scaling (`PKSCAL = 1.0`)

Unlike static local potentials, $V_{\text{PK}}(\varepsilon_i)$ depends explicitly on the eigenvalue $\varepsilon_i$ of the state being sought. In the original 1978 code, static approximations caused severe core over-repulsion in high-coordination systems, necessitating empirical dampening ($0.40$ or $0.80$).

In the heritage `phatpsy_scf` engine:

1. **Theoretical Lock `PKSCAL = 1.0`:** The arbitrary empirical scaling parameter has been eliminated.
2. **Generalized Pseudometric & Dynamic Projection:** Energy dependence is handled via the regularized pseudometric ($M = I - P$) and standard LAPACK eigensolvers (`DSPEVD`).
3. **Symmetrized Operator:** Evaluated as a symmetric matrix in [`src/modelpot.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/modelpot.f90) (`pkepot`/`epkpot_core`), preserving Hermiticity.
4. **Hydrogen Core-Exemption Invariant ($Z=1$):** Because Hydrogen's sole occupied orbital ($1s$) is valence-like in energy, its projector contribution is negligible in the energy-weighted Fock term while in the unweighted pseudometric ($M = \mathbf{S} - P$) it would unphysically remove H's bonding $1s$ from the overlap metric. Hydrogen centers are therefore exempt from projection in the heritage SCF engine (`nucz > 1.5` gates in [`src/scf.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/scf.f90)).

---

## 4. Local Model Potentials & DFT Exchange Kernels (Chapters 4 & 5)

To avoid multi-center two-electron integrals in the heritage SCF engine, the Coulomb potential generated by a neighboring atomic charge distribution on center $B$ is represented as a fitted spherical model potential:

$$V_{\text{Coulomb}}^B(r_B) = -\frac{Z_B^*}{r_B} + \sum_{k} c_k^B e^{-\zeta_k^B r_B}$$

In the heritage engine ([`src/analys.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/analys.f90)):

1. **Radial-Grid Convex Screening Fit (`use_grid_fit: true`, default):** Fits the Poisson potential of the atomic density on a radial grid as a convex mixture of screening exponentials (`fit_screening_simplex`).
2. **LAPACK SVD Constrained Fitting (`DGELSD`, `use_grid_fit: false`):** Legacy orbital-expectation fit enforcing nuclear cusp and slope constraints.
3. **Spherically Symmetric DFT Exchange Kernels:** Local Slater ($\rho^{1/3}$), Becke88, and PBE GGA exchange in [`src/exchange_dft.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/exchange_dft.f90) and [`phatpsy/exchange_dft.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/exchange_dft.py), alongside PW92/PBE correlation and Grimme DFT-D3(BJ) dispersion (`phatpsy/dispersion.py`).

For full mathematical details and the non-variational diagnostic finding on bonded molecules, see [Model Potentials & Screening Fits](../model_potentials.md).

---

## 5. Molecular EWMO, Charge Equilibration & Subsystem Energies (Chapters 6–8)

In the heritage `phatpsy_scf` engine:

1. **Symmetrically Orthogonalized Löwdin Population Analysis:**

    $$\mathbf{P}_{\text{Lowdin}} = \mathbf{S}^{1/2} \mathbf{D} \mathbf{S}^{1/2}$$

   Implemented in [`src/density.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/density.f90), guaranteeing non-negative gross orbital populations and $\operatorname{Tr}(\mathbf{P}_{\text{Lowdin}}) = N_{\text{elec}}$.
2. **Pulay DIIS Charge Acceleration:** Integrated into [`phatpsy/driver.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/driver.py) via `DIISAccelerator`.
3. **Global Fermi Level ($\mu$) Equilibration:** Implemented in [`src/ewmo.f90`](https://github.com/JackS9/phatpsy2/blob/master/src/ewmo.f90) (`solve_fermi_level`) under Fermi-Dirac occupations $n_i = [1 + \exp((\varepsilon_i - \mu)/\Theta)]^{-1}$.
4. **Subsystem Energy Partitioning:** Implemented in [`phatpsy/subsystem.py`](https://github.com/JackS9/phatpsy2/blob/master/phatpsy/subsystem.py):

    $$E_{\text{total}} = E_{\text{cluster}} + E_{\text{env}}^{\text{bulk}} + E_{\text{embed}}$$

5. **Parameter Retirement:** Legacy empirical knobs (`CDAMP`, `VDAMP`, `CACCEL`, `TIMEND`) are retired from modern YAML decks.
