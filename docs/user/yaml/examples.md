# Annotated YAML Examples

This chapter presents production-ready calculation decks from the `examples/` directory with detailed scientific annotations.

---

## 1. Diatomic Nitrogen ($\mathrm{N}_2$) — Canonical LVB Deck (`examples/N2_localized_vb.yaml`)

This self-contained deck computes closed-shell $\mathrm{N}_2$ at its experimental equilibrium bond distance ($R_e = 2.0744\text{ Bohr} \approx 1.0977\text{ \AA}$) using exact-integral localized valence bond (`method: localized_vb`, `vb_wavefunction: cas`, `domain_mode: bond_local`, `integral_backend: prolate`, explicit `DZ` basis) and explicit `valence_config`. See [$\mathrm{N}_2$ & $\mathrm{CO}$ Localized VB](../n2_co_diatomics.md) for the full pedagogical walkthrough.

```yaml
title: 'Dinitrogen (N2) Localized VB (DZ, bond_local, R=2.0744 Bohr)'
net_spin: 0
physical_net_spin: 0
control:
  method: localized_vb
  vb_wavefunction: cas
  domain_mode: bond_local
  core_embedding: unprojected_eri
  environment_embedding: exact_joint_pk
  integral_backend: prolate
  spin_unrestricted: false
  default_basis: DZ
geometry:
- element: N
  xyz: [0.0, 0.0, 1.0372]
  id: N1
  active: true
  basis: DZ
  spin: up
  hybridization: sp
  valence_config:
  - orbital_type: sigma
    occupation: 1
    spin: up
    connect_to: N2
  - orbital_type: pi
    occupation: 1
    spin: up
    connect_to: N2
  - orbital_type: pi
    occupation: 1
    spin: up
    connect_to: N2
  - orbital_type: lone_pair
    occupation: 2
- element: N
  xyz: [0.0, 0.0, -1.0372]
  id: N2
  active: true
  basis: DZ
  equivalent_to: N1
  symmetry_op: -1
  symmetry_axis: 1
  spin: down
  hybridization: sp
  valence_config:
  - orbital_type: sigma
    occupation: 1
    spin: down
    connect_to: N1
  - orbital_type: pi
    occupation: 1
    spin: down
    connect_to: N1
  - orbital_type: pi
    occupation: 1
    spin: down
    connect_to: N1
  - orbital_type: lone_pair
    occupation: 2
elements:
  N:
    symbol: N
    atomic_number: 7
```

### Key Features:
* `spin: up` and `spin: down` with explicit `valence_config`: Declares the alternating-spin $sp$-hybridized triple bond and outward lone pairs (`CAS(6e, 6o)`, $400$ determinants).
* `equivalent_to: N1`: Declares the symmetry-equivalent partner atom.
* `default_basis: DZ` and per-atom `basis: DZ`: Pins `DZ` explicitly (whereas `ControlConfig.localized_vb()` defaults to `ADF-TZP` when omitted).
* Reference energies at $R = 2.0744\text{ Bohr}$ (from `data/diagnostics/notebook_01_n2_prestash.json`, `THREADS=1`, tolerance $\le 10^{-5}\text{ Ha}$ for cross-BLAS optimizer rounding): `LocalizedVB` (`DZ`) gives $E = -109.003840\text{ Ha}$, $-V/T = 1.9923$, $\mu = 1.92 \times 10^{-7}\text{ D}$, and $D_e = 5.658\text{ eV}$ *(bare `CAS` omits dynamic correlation; expt $D_e = 9.91\text{ eV}$, exact non-relativistic $E \approx -109.542\text{ Ha}$)*.
* **Heritage comparison (`examples/n2.yaml`):** Omits `control:` and shares the same geometry and `valence_config`; under the legacy `phatpsy_scf` engine (`DZP` default, D3 `free_2exp` exponents), it gives $E = -108.858649\text{ Ha}$ ($-V/T = 1.9701$).

---

## 2. Carbon Monoxide ($\mathrm{CO}$) — Canonical LVB Deck (`examples/CO_localized_vb.yaml`)

A polar heteronuclear diatomic ($R_e = 2.132\text{ Bohr} \approx 1.1282\text{ \AA}$) demonstrating a neutral **dative-$\pi$ triple bond** with **zero formal charges** (an `O1` `lone_pair` with `occupation: 2` donates into a vacant `C1` `pi` orbital with `occupation: 0`), synced to `examples/CO_localized_vb.yaml`:

```yaml
title: 'Carbon Monoxide (CO) Localized VB (DZ, bond_local, R=2.132 Bohr)'
net_spin: 0
physical_net_spin: 0
control:
  method: localized_vb
  vb_wavefunction: cas
  domain_mode: bond_local
  core_embedding: unprojected_eri
  environment_embedding: exact_joint_pk
  integral_backend: prolate
  spin_unrestricted: false
  default_basis: DZ
geometry:
- element: C
  xyz: [0.0, 0.0, 0.0]
  id: C1
  active: true
  basis: DZ
  spin: up
  hybridization: sp
  valence_config:
  - spin: up
    occupation: 1
    orbital_type: sigma
    connect_to: O1
  - spin: up
    occupation: 1
    orbital_type: pi
    connect_to: O1
  - spin: none
    occupation: 0
    orbital_type: pi
    connect_to: O1
  - spin: none
    occupation: 2
    orbital_type: lone_pair
- element: O
  xyz: [0.0, 0.0, 2.132]
  id: O1
  active: true
  basis: DZ
  spin: down
  hybridization: sp
  valence_config:
  - spin: down
    occupation: 1
    orbital_type: sigma
    connect_to: C1
  - spin: down
    occupation: 1
    orbital_type: pi
    connect_to: C1
  - spin: none
    occupation: 2
    orbital_type: lone_pair
    connect_to: C1
  - spin: none
    occupation: 2
    orbital_type: lone_pair
elements:
  C:
    symbol: C
    atomic_number: 6
  O:
    symbol: O
    atomic_number: 8
```

### Key Features:
* Neutral dative-$\pi$ `valence_config` (no formal charges): `C1` ($4$ valence $e^-$) holds two covalent electrons (`sigma`, `pi`, `spin: up`), one vacant `pi` acceptor (`occupation: 0, connect_to: O1`), and one outward lone pair (`occupation: 2`); `O1` ($6$ valence $e^-$) supplies the matching `sigma`/`pi` (`spin: down`), the dative donor `lone_pair` (`occupation: 2, connect_to: C1`), and one outward lone pair (`occupation: 2`).
* Reference quantities at $R = 2.132\text{ Bohr}$ (from `data/diagnostics/notebook_02_co_prestash.json`, `THREADS=1`, tolerance $\le 10^{-5}\text{ Ha}$, $\le 10^{-4}\text{ D}$): $E = -112.793971\text{ Ha}$, $-V/T = 1.9928$, $\mu = 0.1271\text{ D}$ ($\mu_z = +0.05000\text{ a.u.}$, $\mathrm{C}^{\delta-}\mathrm{O}^{\delta+}$ matching expt $0.112\text{ D}$), and $D_e = 8.231\text{ eV}$ *(bare `CAS` omits dynamic correlation; expt $D_e = 11.23\text{ eV}$)*.
* **Heritage comparison (`examples/CO.yaml`):** Omits `control:` and shares the same geometry and `valence_config`; under the legacy `phatpsy_scf` engine (`DZP` default, D3 `free_2exp` exponents), it gives $E = -112.054746\text{ Ha}$, $-V/T = 1.9772$, and an inverted dipole $\mu_z = -0.380\text{ D}$.

!!! tip "Open-Shell & Heritage Comparison Decks"
    - For the standalone open-shell doublet radical $\mathrm{NO}$ ($X\,{}^2\Pi$, $R = 2.1747\text{ Bohr}$), use `examples/NO_localized_vb.yaml` (`masked_vb`, `DZP/STO-6G`, `net_spin: 1` / `physical_net_spin: 1`; see [NO Open-Shell Radical](../no_open_shell_radical.md)).
    - `examples/n2.yaml`, `examples/CO.yaml`, and `examples/NO.yaml` omit a `control:` block and are retained as heritage `phatpsy_scf` comparison decks (and shared geometry baselines).

---

## 3. Transition Metal Cluster: $\text{Ag}_{13}$

A 13-atom silver nanocluster consisting of a central silver atom surrounded by 12 shell atoms in cuboctahedral coordination.

```yaml
title: "Ag13 Nanocluster (Cuboctahedral)"
net_spin: 1
control:
  spin_unrestricted: true
  max_cycles: 80
  convergence: 1.0e-3
  use_global_fermi: true  # Fermi smearing stabilizes metallic d-band oscillations
  fermi_temperature: 300.0
  separate_atoms_first_cycle: true

geometry:
  - element: Ag
    id: Ag_center
    xyz: [0.0, 0.0, 0.0]
    spin: up
  - element: Ag
    id: Ag_1
    xyz: [3.86, 3.86, 0.0]
    spin: down
  - element: Ag
    id: Ag_2
    xyz: [-3.86, 3.86, 0.0]
    spin: up
  # Additional coordination shell atoms...

elements:
  Ag:
    symbol: Ag
    basis: DZ
```

### Scientific Note:
In transition metal clusters, high density of states near the Fermi level can cause cycle-to-cycle charge sloshing. Setting `use_global_fermi: true` with finite temperature smoothly guides convergence.

---

## 4. Chemisorption: $\text{CO}$ Adsorbed on $\text{Ni}(100)$

This deck models carbon monoxide adsorbed in an on-top site over a 3-layer nickel slab with a virtual perimeter.

```yaml
title: "CO Adsorption on Ni(100) (2x2 Slab, 3 Layers)"
net_spin: 0
control:
  spin_unrestricted: true
  max_cycles: 120
  convergence: 1.0e-4
  separate_atoms_first_cycle: true

geometry:
  # Adsorbate: Carbon Monoxide
  - element: C
    id: C_ads
    xyz: [0.0, 0.0, 3.50]
    spin: up
  - element: O
    id: O_ads
    xyz: [0.0, 0.0, 5.67]
    spin: down

  # Surface Layer 1 (Active)
  - element: Ni
    id: Ni_top_1
    xyz: [0.0, 0.0, 0.0]
    spin: up
  - element: Ni
    id: Ni_top_2
    xyz: [4.71, 0.0, 0.0]
    spin: down

  # Bottom Layer 3 (Fixed substrate anchor)
  - element: Ni
    id: Ni_bot_1
    xyz: [0.0, 0.0, -6.66]
    fixed: true
    spin: up

  # Virtual boundary perimeter atoms
  - element: Ni
    id: Ni_virt_1
    xyz: [9.42, 0.0, 0.0]
    virtual: true
    spin: down

elements:
  C:
    symbol: C
    basis: DZ
  O:
    symbol: O
    basis: DZ
  Ni:
    symbol: Ni
    basis: DZ
```

### Key Features:
* `fixed: true` on bottom-layer nickel atoms ensures structural stability during surface relaxations.
* `virtual: true` boundary atoms carry projector operators to prevent unphysical edge dipole build-ups.

---

## 5. Symmetry-Reduced $N_2$

Demonstrates point-symmetry reduction along the molecular $z$-axis:

```yaml
title: "Nitrogen Molecule with Inversion Symmetry"
control:
  spin_unrestricted: true
  max_cycles: 200
  convergence: 1.0e-6

geometry:
  - element: N
    id: N1
    xyz: [0.0, 0.0, 1.0372]
    spin: up
  - element: N
    id: N2
    xyz: [0.0, 0.0, -1.0372]
    equivalent_to: N1
    symmetry_op: -1
    symmetry_axis: 1
    spin: down

elements:
  N:
    symbol: N
    basis: DZ
```

The Fortran computational core uses the `equivalent_to` relationship to evaluate only non-redundant matrix blocks, saving CPU time and memory.

---

## 6. Exact-Integral Localized VB ($\mathrm{H}_2\mathrm{O}$ — `examples/H2O_localized_vb.yaml`)

Uses `method: masked_vb` and `domain_mode: bond_local` on the canonical bent water deck (`examples/H2O_localized_vb.yaml`). To eliminate earlier plane and basis drift across docs and notebooks, all canonical $\mathrm{H}_2\mathrm{O}$ localized-VB and orbital-optimized dynamic-correlation tutorials standardize on:

- **Geometry (`yz`-plane, Mulliken $C_{2v}$ convention):** $R_{\mathrm{OH}} = 1.810\text{ Bohr}$ ($0.9578\text{ \AA}$), $\theta_{\mathrm{HOH}} = 104.48^\circ$ — matching `examples/H2O.yaml` and Notebook 03's SCF section (`O1` at origin, `H1`/`H2` at $[0, \pm 1.430955, 1.108363]\text{ Bohr}$, replacing the earlier rounded `xz`-plane $[ \pm 1.430, 0, 1.107]$ snippet).
- **Basis (`DZ`, `STO-6G`):** `DZ` matches `examples/N2_localized_vb.yaml`, `examples/CO_localized_vb.yaml`, and the `EO` dynamic-correlation tutorial (Notebook 11). Note that `ControlConfig.localized_vb()` defaults to `ADF-TZP` when omitted, while the heritage `phatpsy_scf` comparison in Notebook 03 uses `DZP`.

```yaml
title: 'Water (H2O) Localized VB Bond-Local MaskedVB (DZ/STO-6G, yz-plane, R=1.810 Bohr, theta=104.48 deg)'
net_spin: 0
physical_net_spin: 0
control:
  method: masked_vb
  vb_wavefunction: cas
  domain_mode: bond_local
  core_embedding: all_electron
  environment_embedding: none
  integral_backend: sto_ng
  sto_ng_primitives: 6
  spin_unrestricted: false
  max_cycles: 400
  convergence: 1.0e-08
  default_basis: DZ
geometry:
- element: O
  id: O1
  xyz: [0.0, 0.0, 0.0]
  active: true
  basis: DZ
  spin: up
  hybridization: sp3_bent
  valence_config:
  - spin: up
    occupation: 1
    orbital_type: sigma
    connect_to: H1
  - spin: up
    occupation: 1
    orbital_type: sigma
    connect_to: H2
  - spin: none
    occupation: 2
    orbital_type: lone_pair
  - spin: none
    occupation: 2
    orbital_type: lone_pair
- element: H
  id: H1
  xyz: [0.0, 1.430955, 1.108363]
  active: true
  basis: DZ
  spin: down
  valence_config:
  - spin: down
    occupation: 1
    orbital_type: sigma
    connect_to: O1
- element: H
  id: H2
  xyz: [0.0, -1.430955, 1.108363]
  active: true
  basis: DZ
  spin: down
  valence_config:
  - spin: down
    occupation: 1
    orbital_type: sigma
    connect_to: O1
elements:
  O:
    symbol: O
    atomic_number: 8
  H:
    symbol: H
    atomic_number: 1
```

### Key Features:
* `method: masked_vb`, `integral_backend: sto_ng`, `core_embedding: all_electron`: Supports exact variational multi-center `MaskedVB` and opt-in post-VB dynamic correlation (`OO-MC-PDFT` and `OO-PT2`) without modifying the deck backend.
* `domain_mode: bond_local`: Restricts each $\mathrm{O}\text{--}\mathrm{H}$ bond pair to `{"O", "H_i"}` while keeping oxygen core/lone pairs on `{"O"}`.
* `net_spin: 0` and `physical_net_spin: 0`: Explicit closed-shell singlet spin framing (compare heritage `examples/H2O.yaml`, which records atom-label `net_spin: -1`).
* Reference energies (`data/diagnostics/notebook_03_h2o_prestash.json`, `THREADS=1`, tolerance $\le 10^{-5}\text{ Ha}$): bare `MaskedVB` gives $E = -75.959079\text{ Ha}$ ($-V/T = 1.9984$, $\mu = 2.166\text{ D}$, `+0.402 mHa` vs. delocalized `CAS(4e, 4o)`); `OO-MC-PDFT` (`ftPBE`, `grid_level=4`) gives $-76.253350\text{ Ha}$ (strict) / $-76.253345\text{ Ha}$ (1-hop); `OO-PT2` (`tier_1`) gives $-76.084186\text{ Ha}$.
* Run directly from the CLI via `phatpsy vb examples/H2O_localized_vb.yaml` (or add `--mc-pdft ftpbe --mc-pdft-optimize-orbitals` for `OO-MC-PDFT`, **or** `--pt2 pair_domain_pt2 --pt2-orbital-feedback` for `OO-PT2` — mutually exclusive C1 alternatives, never summed; see [$\mathrm{H}_2\mathrm{O}$ Orbital-Optimized Correlation](../h2o_orbital_optimized_correlation.md) and Notebook 03 §8–§11).

