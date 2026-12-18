# Core Concepts

This chapter introduces the core scientific concepts and settled deck vocabulary of PHATPSY 2.0. For mathematical derivations, see [Localized Valence-Bond Methodology](https://jacks9.github.io/phatpsy2/science/methodology_overview/).

---

## 1. Localized Valence-Bond (LVB) Wavefunctions & Declared Domains

In one line, PHATPSY 2.0 is **LASSCF's structure with VBSCF's wavefunction, embedded.**

Rather than forcing orbitals to delocalize over an entire molecule or slab, PHATPSY 2.0 partitions every chemical system into two regions:

* **Active Bonded Region ($\mathcal{A}$):** Evaluated with exact one-, two-, and multi-center Slater-Type Orbital (STO) integrals (`phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`). Each orbital is variationally optimized inside a declared atomic-orbital domain (`strict_1c`, `bond_local`, `blyholder`, or `delocalized`) via `LocalizedVBDriver` (`method: localized_vb` / `masked_vb`, `phatpsy/vb_driver.py`).
* **Frozen Core & Non-Bonded Environment ($\mathcal{B}$):** Inner atomic shells and fixed-state spectator atoms are projected out through the exact joint environment projector built from $(\mathbf{S}_{\mathcal{BB}})^{-1}$ (`phatpsy/embedding.py`), with `pk_scale = 1.0` identically and a strictly positive-definite valence pseudometric $\tilde{\mathbf{S}}_{\text{eff}}$.

Its nearest literature relatives are **VBSCF/BOVB** (XMVB), sitting inside the comparison triangle of **BLW**, **LASSCF**, and **projection-based embedding**. Current limits: PHATPSY 2.0 has **no dynamic correlation yet** and **no BOVB orbital breathing**.

---

## 2. Explicit Spin & `valence_config`

Every atom in a PHATPSY 2.0 YAML deck declares its spin orientation (`spin: up` or `down`) and, for bonded systems, its explicit orbital-level electronic structure via `valence_config`:

* Each `valence_config` entry specifies `orbital_type` (`sigma`, `pi`, `delta`, or `lone_pair`), `occupation` (`0`, `1`, or `2`), `spin` (`up`, `down`, or `none`), and optional `connect_to` target atom IDs.
* **Alternating-spin pairing** (opposite spins on bonded partners) constructs closed-shell covalent bonds (e.g., $\text{N}_2$ triple bond, $\text{CO}$ zero-formal-charge dative-$\pi$ bond).
* **Ferromagnetic and spin-frustrated configurations** (such as ferromagnetic $\text{Ni}(100)$ plaquettes coupled to paramagnetic $\text{NO}$) are first-class inputs — the engine treats the configuration you declare without silently reassigning spins.

---

## 3. Slater-Type Orbitals (STOs)

PHATPSY 2.0 expands orbitals in **Slater-Type Orbitals (STOs)**:

$$\chi_{nlm}(\mathbf{r}) = N_n r^{n-1} e^{-\zeta r} Y_{lm}(\theta, \phi)$$

STOs satisfy both the exact **nuclear cusp condition** at $r \to 0$ and **exponential asymptotic decay** ($e^{-\zeta r}$) at long range.

### Built-in Basis Libraries

* **SZ / DZ (Clementi & Roetti):** Minimal and double-zeta STO sets ($Z=2$--$54$).
* **SZP / DZP:** Polarized STO sets ($Z=1$--$54$; literature ADF polarization exponents on $Z=1$--$18$).
* **THAKKAR:** Extended even-tempered STO sets ($Z=1$--$103$).
* **ADF-DZ / ADF-TZP / ADF-TZ2P / ADF-QZ4P:** Systematic all-electron ZORA STO hierarchy ($Z=1$--$118$).

Inspect all available elements and exponents with `python -m phatpsy elements -b DZ`.

---

## 4. Embedded Atoms & Active-Site Surfaces

For extended clusters and metal surfaces (such as $\text{CO}$ or $\text{NO}$ on $\text{Ni}(100)$), atoms retain explicit chemical identities — bulk, surface, subsurface, or adsorbate — as transferable `EmbeddedAtomState` records. Only the adsorbate and immediate active metal plaquette undergo variational relaxation, while surrounding substrate atoms provide the exact joint-projector embedding environment.

---

## 5. Settled Deck Vocabulary

PHATPSY 2.0 separates atomic roles along four independent axes:

| Axis | Settled Terms | Meaning |
| :--- | :--- | :--- |
| **Kind** | **physical** / **virtual** (`virtual: true`) | Every atom is physical (nucleus + electrons) or **virtual** (coordination-completion / external potential site without nuclear charge or electrons; never BSSE counterpoise). The legacy term *"real"* is retired. |
| **Electronic state** | **variational** / **fixed state** (`fixed_state`) / **frozen core** | **Fixed-state** atoms have prescribed orbitals and occupations (not variationally updated). **Frozen core** refers to inner atomic shells held invariant during valence relaxation. |
| **Position** | **free** / **clamped** (`clamped`) | **Clamped** atoms have their nuclear positions held during geometry optimization, MD, and vibrational Hessians. *(Schema note: in the current code, clamping is still written `fixed: true` pending a separate schema-rename PR; avoid the unqualified word "fixed" in prose.)* |
| **Participation** | **active** region ($\mathcal{A}$) / **environment** ($\mathcal{B}$) | **Active** is reserved strictly for orbitals/the active space (CAS sense) and the active embedding region. |

**Equivalence rule:** An equivalent atom (`equivalent_to`) inherits its reference atom's treatment on every axis (kind, state, position, participation).

---

## 6. Symmetry Reduction

Point symmetry eliminates redundant calculations by declaring equivalent centers referencing a generator atom:

```yaml
geometry:
  - element: N
    id: N1
    xyz: [0.0, 0.0, 1.0372]
    spin: up
  - element: N
    id: N2
    xyz: [0.0, 0.0, -1.0372]
    equivalent_to: N1
    symmetry_op: -2
    symmetry_axis: 1
    spin: down
```

Here `N2` is generated from `N1` by inversion through the origin (`symmetry_op: -2`; `symmetry_axis: 1` selects the $z$ axis, unused by inversion).

---

## 7. Heritage `phatpsy_scf` Engine

PHATPSY 2.0 also retains the heritage single-center Projected Hamiltonian SCF engine (`method: phatpsy_scf`, `PhatpsyDriver`) in two scoped roles: optional fast far-field non-bonded spectator environments (`environment_embedding: model_potential`) and historical/dissertation cross-checks. For the 1978 formulation and the non-variational finding on bonded molecules that motivated the turn to exact-integral LVB, see [Heritage (1978 PHATPSY)](https://jacks9.github.io/phatpsy2/science/heritage/).
