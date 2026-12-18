# Five-Minute Tour: $\text{N}_2$ Three Ways

This quick-start tutorial runs a localized valence-bond calculation on the nitrogen molecule ($\text{N}_2$) using three equivalent workflows:

1. **Direct YAML Deck Execution via CLI (`phatpsy vb`)**
2. **Building a Deck from an XYZ Coordinate File**
3. **Interactive Python API (`LocalizedVBDriver`)**

---

## Method 1: Direct YAML Execution

Every PHATPSY 2.0 calculation is defined by a YAML deck.

### 1. Inspect the Canonical LVB Deck (`examples/N2_localized_vb.yaml`)

This self-contained deck pins `method: localized_vb`, `vb_wavefunction: cas`, `domain_mode: bond_local`, exact two-center `prolate` STO integrals, and an explicit Clementi–Roetti `DZ` basis at $R = 2.0744\text{ Bohr}$ (for the heritage `phatpsy_scf` comparison deck, see `examples/n2.yaml`; for the full Rung 1 $\text{N}_2$/$\text{CO}$ walkthrough including `valence_config`, spin-coupling, and caveats, see [$\text{N}_2$ & $\text{CO}$ Localized VB](../n2_co_diatomics.md)):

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

### 2. Run the Localized VB Calculation

```bash
python -m phatpsy vb examples/N2_localized_vb.yaml -o n2_vb_results.json
```

Expected headline output (`DZ`, `THREADS=1`, $\sim 7\text{ s}$, tolerance $\le 10^{-5}\text{ Ha}$): $E = -109.003840\text{ Ha}$, $-V/T = 1.9923$, `CAS(6e, 6o)` ($400$ determinants), $D_e = 5.658\text{ eV}$ *(bare CAS without dynamic correlation; expt $9.91\text{ eV}$)*.

---

## Method 2: Build from XYZ

If you start from Cartesian coordinates in an XYZ file, generate a YAML deck with `phatpsy build`:

### 1. Create an XYZ File (`n2.xyz`)

```text
2
Nitrogen molecule in Angstroms (R = 1.09772 A = 2.0744 Bohr)
N  0.0  0.0   0.54886
N  0.0  0.0  -0.54886
```

### 2. Build and Run

```bash
# Generate a localized-VB YAML deck with DZ basis and explicit spins
# (matches examples/N2_localized_vb.yaml; pass -b DZP or ADF-TZP to change basis)
python -m phatpsy build n2.xyz -b DZ --spins up,down --localized-vb -o n2_built.yaml

# Execute the localized VB calculation
python -m phatpsy vb n2_built.yaml -o n2_built_res.json
```

---

## Method 3: Interactive Python API

The Python API runs the exact same YAML deck directly inside scripts or Jupyter notebooks:

```python
from phatpsy import CalculationDeck, LocalizedVBDriver

# 1. Load the canonical N2 localized-VB YAML deck (with explicit valence_config)
deck = CalculationDeck.from_yaml("examples/N2_localized_vb.yaml")

# 2. Preview 3D molecular structure (in Jupyter or browser)
deck.show()

# 3. Run the exact-integral localized valence-bond calculation
driver = LocalizedVBDriver()
res = driver.run_deck(deck)

# 4. Inspect results
print(f"Total Energy : {res['total_energy']:.6f} Hartrees")
print(f"Converged    : {res['converged']}")
```

---

## Exporting Volumetric Grids

Extract 3D electron density or localized orbital fields to Gaussian Cube format or launch the interactive Three.js browser viewer:

```bash
# Export total electron density to Gaussian Cube format
python -m phatpsy cube examples/n2.yaml --density -o n2_density.cube

# Launch interactive 3D browser isosurface viewer
python -m phatpsy cube examples/n2.yaml --density --view --isovalue 0.05
```
