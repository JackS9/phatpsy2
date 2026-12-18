# Heritage: 1978 PHATPSY and the Turn to Localized VB

!!! note "Heritage Section"
    This section documents the 1978 PHATPSY formulation — its dissertation equations, model potentials, EWMO charge equilibration, and the heritage `method: phatpsy_scf` engine. **PHATPSY 2.0's primary method is the exact-integral Localized Valence-Bond (LVB) architecture** documented in [Localized Valence-Bond Methodology](../methodology_overview.md).

---

## 1. Historical Origin

**PHATPSY** (*Projected Hamiltonian Approach to Polyatomic Systems*) originated in Jack A. Smith's Ph.D. dissertation (*A Projected Hamiltonian Approach to Polyatomic Systems*, Department of Chemistry & Quantum Theory Project, University of Florida, **1978**; archival LaTeX [`PhD_Thesis/PHATPSY.tex`](https://github.com/JackS9/phatpsy2/blob/master/PhD_Thesis/PHATPSY.tex) and scan [`PhD_Thesis/projectedhamilto00smit.pdf`](https://github.com/JackS9/phatpsy2/blob/master/PhD_Thesis/projectedhamilto00smit.pdf)).

The original 1978 program aimed to make all-electron STO calculations on transition-metal clusters and chemisorption systems tractable without evaluating four-center two-electron integrals, by combining atom-in-molecule subspace partitioning, an atom-partitioned Phillips-Kleinman (PK) pseudopotential, spherical model Coulomb/exchange potentials, and Energy-Weighted Maximum Overlap (EWMO) molecular charge equilibration.

---

## 2. Concepts Retained in PHATPSY 2.0

PHATPSY 2.0 is a new localized valence-bond method rather than an incremental modernization of the 1978 SCF functional. It retains three enduring conceptual ideas from 1978 PHATPSY:

1. **Atom-partitioned structure:** Organizing the molecular wavefunction around atomic centers and local subspaces rather than purely delocalized canonical molecular orbitals.
2. **Embedded atoms retaining chemical identity:** Representing bulk, surface, subsurface, and adsorbate centers as explicit embedded-atom states that preserve their physical identity inside extended clusters and slabs.
3. **Localized spin assignments:** Assigning explicit per-atom and per-orbital spin polarizations (the conceptual ancestor of `valence_config`), enabling alternating-spin covalent pairing as well as ferromagnetic and spin-frustrated active sites.

---

## 3. Why PHATPSY 2.0 Turned to Exact-Integral Localized VB {#3-why-phatpsy-20-turned-to-exact-integral-localized-vb-stage-3-finding}

Exact determinant diagnostics (`phatpsy/vb_correction.py::interatomic_decomposition`) evaluated the exact multi-center expectation value $E_{\text{exact}}[\Psi_{\text{PHATPSY}}]$ of the converged 1978-style single-center determinant across covalent molecules. The result was decisive:

* The single-center spherical model-potential / regularized-PK functional is **non-variational** at covalent bond lengths, systematically over-binding relative to the exact expectation value by $-0.68\text{ eV}$ on $\text{H}_2$ (`DZP`), $-1.1\text{ eV}$ on $\text{LiH}$, $-14\text{ eV}$ on $\text{HF}$, $-38\text{ eV}$ on $\text{CO}$, $-44\text{ eV}$ on $\text{N}_2$ (`DZ`), and $-75\text{ eV}$ on $\text{N}_2$ (`DZP`, where energies drop below the Hartree-Fock limit), with the discrepancy vanishing in the $R \to \infty$ dissociation limit (see [Model Potentials §10](../model_potentials.md)).

Because the single-center model potential cannot be variational across shared covalent bonds, PHATPSY 2.0 moved bonded interactions to exact one-, two-, and multi-center STO integrals inside declared localized-orbital domains (`LocalizedVB` / `MaskedVB`), while keeping exact joint-projector embedding for frozen cores and non-bonded spectators.

---

## 4. Current Role of the Legacy Engine

The heritage single-center SCF engine (`src/scf.f90`, `src/analys.f90`, `src/ewmo.f90`, `PhatpsyDriver`) survives in two strictly scoped roles:

1. **Non-bonded / far-field environment treatment:** Optional fast model-potential representation for distant non-bonded spectator atoms (`control.environment_embedding: model_potential`), alongside exact-integral environment terms (`exact_joint_pk`).
2. **Heritage `method: phatpsy_scf` option:** Retained as an explicit opt-in/historical engine mode for cross-checks and dissertation provenance, not as the center of PHATPSY 2.0.

Legacy `.stdin` namelist input decks and punch-card scratch units were deliberately retired (YAML-only inputs at v1.1.0; legacy `.stdin` examples removed November 11, 2026).

---

## Heritage Pages

* [1978 Projected Hamiltonian SCF](projected_hamiltonian_1978.md) — Atom-in-molecule subspace partitioning, atom-partitioned PK pseudopotentials, EWMO, and charge equilibration.
* [Dissertation Equation Mapping](../equation_mapping.md) — Line-of-sight table from 1978 dissertation equations to legacy FORTRAN and modern Fortran 2018 / Python modules.
* [Model Potentials & Screening Fits](../model_potentials.md) — Spherical model Coulomb/exchange fitting, radial-grid convex simplex fit, and the non-variational determinant diagnostic record.

*For migration history and archived plans, see [Developer Notes & Provenance](https://jacks9.github.io/phatpsy2/development/provenance/).*
