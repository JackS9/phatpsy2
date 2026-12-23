# Periodic Systems & Surface Slabs

PHATPSY 2.0 includes a crystallographic geometry and surface-cleavage toolkit designed for building finite metal clusters, embedded surface plaquettes, and adsorbate–substrate complexes.

!!! warning "Finite-Cluster & Embedded-Plaquette Solvers Only (No Periodic Boundary Conditions)"
    `PeriodicCell`, `build_supercell()`, and `build_slab()` in `phatpsy.supercell` are **crystallographic geometry builders only**. Exporting with `to_deck()` produces a **finite cluster** (or an active plaquette embedded in frozen spectator atoms via `exact_backprojected` or `exact_joint_pk`) that is solved under **open boundary conditions**.

    No quantum solver in PHATPSY 2.0 (`masked_vb`, `localized_vb`, or heritage `phatpsy_scf`) implements periodic boundary conditions (PBC), $k$-point sampling, Bloch functions, or Ewald summation. When comparing finite-cluster results against periodic solid-state or single-crystal benchmarks:

    * **Work function ($\Phi$) vs. cluster IP:** A finite cluster's vertical ionization potential differs from the periodic single-crystal work function by the classical $\sim e^2/(2R)$ finite-size electrostatic offset.
    * **Surface energy ($\gamma$):** Finite clusters include uncompensated edge/corner atoms and cannot directly yield periodic facet surface energies without edge-energy cancellation.
    * **Bulk cohesive energy ($E_{\text{coh}}$) & magnetism:** Cluster cohesive energies converge slowly as $N^{-1/3}$, and localized integer-spin active spaces (e.g., $\text{Ni}\,3d^8 4s^2$, $2.0\,\mu_B/\text{Ni}$) do not capture itinerant metallic band moments (bulk FCC Ni: $0.616\,\mu_B/\text{atom}$).
    * **Adsorbate coverage ($\theta$):** A single adsorbate on a finite surface plaquette models the isolated-adsorbate ($\theta \to 0$) limit rather than a laterally coupled high-coverage overlayer.

---

## 1. Bulk Crystals (`PeriodicCell.bulk`)

Generate standard crystallographic unit cells for pure elements:

```python
from phatpsy import PeriodicCell

# Generate an FCC Nickel unit cell (a = 3.52 Angstroms)
ni_bulk = PeriodicCell.bulk("Ni", crystal_structure="fcc", a=3.52, units="angstrom")

print(f"Lattice Vectors:\n{ni_bulk.lattice.matrix}")
print(f"Number of atoms in cell: {len(ni_bulk.atoms)}")
```

### Supported Crystal Structures

* `fcc`: Face-Centered Cubic
* `bcc`: Body-Centered Cubic
* `diamond`: Diamond cubic
* `sc`: Simple Cubic

(`PeriodicCell.bulk` supports these four; for hexagonal lattices use `Lattice.hexagonal(a, c)` directly.)

---

## 2. Supercells (`build_supercell`)

Expand a unit cell into a periodic supercell:

```python
# Create a 3x3x3 supercell with automatic alternating LVB spin
supercell = ni_bulk.build_supercell(repeat=(3, 3, 3), auto_spin=True, center=True)
print(f"Total atoms in supercell: {len(supercell.atoms)}")
```

---

## 3. Surface Slabs (`build_slab`)

The `build_slab()` function automates crystallographic surface cleavage, layer stacking, and vacuum slab construction:

```python
from phatpsy import build_slab

# Build a 3-layer (2x2) Ni(100) slab with 12 Angstrom vacuum
slab = build_slab(
    element="Ni",
    crystal_structure="fcc",
    a=3.52,
    miller_index=(1, 0, 0),
    layers=3,
    vacuum=12.0,
    repeat=(2, 2),
    fixed_layers=1,       # Freeze bottom layer
)
```

### Key Parameters

* `miller_index`: Surface plane indices (e.g., `(1, 0, 0)`, `(1, 1, 0)`, `(1, 1, 1)`).
* `layers`: Number of atomic planes along the surface normal.
* `vacuum`: Vacuum spacing in Ångströms to isolate slabs.
* `repeat`: Lateral supercell repetition $(n_x, n_y)$.
* `fixed_layers`: Number of subsurface layers frozen with `fixed: true`.

---

## 4. Attaching Adsorbates (`attach_adsorbate`)

Attach molecules to high-symmetry surface binding sites:

```python
from phatpsy import attach_adsorbate

# Attach carbon monoxide (CO) to an on-top site at 2.0 Angstrom height
complex = attach_adsorbate(
    slab=slab,
    adsorbate="CO",
    site_type="top",      # "top", "bridge", or "hollow"
    site_index=0,
    height=2.0,
    tilt_deg=0.0,
)
```

### Adsorption Sites

* **`top`:** Directly above a surface metal atom.
* **`bridge`:** Centered between two adjacent surface metal atoms.
* **`hollow`:** Centered in the 3-fold or 4-fold hollow coordination site between surface atoms.

---

## 5. Exporting to Chemistry & Crystallography Formats

Slabs and periodic cells can be exported to multiple formats:

```python
# Convert directly to a PHATPSY CalculationDeck
deck = complex.to_deck(title="CO on Ni(100)", basis="DZ")

# Export to standard crystallographic and visualization formats
complex.to_xyz("system.xyz")
complex.to_poscar("POSCAR")
complex.to_cif("system.cif")
```

---

## 6. Chemisorption Analysis

The `phatpsy.chemisorption` module provides transition-metal chemisorption energetics and spectroscopy for CO/NO on Ni(100)-type surfaces:

| Function | Purpose |
| :--- | :--- |
| `evaluate_chemisorption_energy` | Adsorption energy $E_{ads} = E(\text{slab+ads}) - E(\text{slab}) - E(\text{ads})$ |
| `project_c4v_dband` | C4v crystal-field d-band projection (irreps $a_1$:$d_{z^2}$, $e$:{$d_{xz}$,$d_{yz}$}, $b_1$:$d_{x^2-y^2}$, $b_2$:$d_{xy}$), spin-resolved |
| `scan_lateral_chemisorption_pes` | 2D lateral PES scan across top/bridge/hollow sites |
| `compute_chemisorption_vibrational_shift` | Adsorbate vibrational frequency red-shift on adsorption |
| `compute_surface_core_level_shifts` | Koopmans (`koopmans_orbital_energy`) orbital-energy shifts (expect $\sim 15\text{ eV}$ offset vs. XPS) |
| `compute_delta_casscf_core_1s_be` | Relaxed Bagus/Siegbahn CVS-$\Delta\text{CASSCF}$ $1s$ core-hole binding energies |
| `compute_mayer_bond_orders` / `get_mayer_bond_order` | Spin-resolved Mayer bond orders $B_{AB}$ and atomic valences |
| `build_surface_plaquette_vb_specs` | Localized $3d^8 4s^2\,^3F$ active-space specs for $\text{Ni}_k$ clusters/plaquettes (clean, $\text{NO}$, or $\text{CO}$; `spin_ordering="fm"` or `"afm"`) |
| `recommended_plaquette_net_spin` | Recommended active spin excess `net_spin` matching `build_surface_plaquette_vb_specs` for FM or AFM $\text{Ni}_k$ plaquettes |

See the [Python API Reference](reference.md) for complete signatures, return schemas, and default options.

```python
from phatpsy.chemisorption import evaluate_chemisorption_energy

result = evaluate_chemisorption_energy(
    slab_with_ads="ni100_co.yaml",   # slab + adsorbate deck
    clean_slab="ni100_clean.yaml",   # bare slab deck
    isolated_ads="co.yaml",          # isolated molecule deck
    site_name="top",
)
print(f"E_ads = {result.energy_kcal_mol:.1f} kcal/mol")
```

**CLI:** `phatpsy chemisorption` runs the same analyses from the command line:

```bash
phatpsy chemisorption ni100_co.yaml --site top --c4v --atom Ni1 -o chemi.json
phatpsy chemisorption ni100_co.yaml --sites --lattice 4.71    # lateral PES scan
phatpsy chemisorption ni100_co.yaml --vib --scls              # red-shift + SCLS
phatpsy chemisorption ni100_co.yaml --all -o chemi_full.json  # everything
```

---

## Exact Joint $(S_{\mathcal{B}\mathcal{B}})^{-1}$ Active-Site Slab Embedding

For transition-metal surface chemisorption where naive pairwise Phillips-Kleinman projection breaks positive-definiteness ($\lambda_{\min}(\tilde{S}_{\text{naive}}) < -1.5$), mark the adsorbate + primary surface site with `active=True` and the surrounding $C_{4v}$ slab neighbors with `fixed=True, active=False` carrying pre-converged `embedded_state` JSON files (`data/ni_surf_embedded.json`, `data/ni_sub_embedded.json`). Setting `environment_embedding="exact_joint_pk"` applies the parameter-free (`pk_scale=1.0`) exact joint $(S_{\mathcal{B}\mathcal{B}})^{-1}$ Huzinaga/PK metric:

```python
from phatpsy import AtomConfig, CalculationDeck, ControlConfig, run_localized_vb

ctrl = ControlConfig.localized_vb(
    basis="DZP",
    domain_mode="blyholder",
    core_embedding="unprojected_eri",
    environment_embedding="exact_joint_pk",
)
deck = CalculationDeck(
    title="CO / Ni(100) Exact-Metric Active-Site Embedding",
    control=ctrl,
    net_spin=0,
    geometry=[
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], basis="DZP", active=True),
        AtomConfig(id="C2", element="C", xyz=[0.0, 0.0, 3.59], basis="DZP", active=True),
        AtomConfig(id="O3", element="O", xyz=[0.0, 0.0, 5.722], basis="DZP", active=True),
        AtomConfig(
            id="Ni_surf", element="Ni", xyz=[4.709, 0.0, 0.0], basis="DZP",
            fixed=True, active=False, embedded_state="data/ni_surf_embedded.json",
        ),
        AtomConfig(
            id="Ni_sub", element="Ni", xyz=[2.3545, 2.3545, -3.330], basis="DZP",
            fixed=True, active=False, embedded_state="data/ni_sub_embedded.json",
        ),
    ],
)

state = run_localized_vb(deck, quiet=True, compare_regimes=True)
diag = state["embedding_diagnostics"]
bly = state["blyholder_decomposition"]
print(f"lmin(S_eff) exact={diag['lmin_S_eff_exact']:+.4f} vs naive={diag['lmin_S_eff_naive']:+.4f}")
print(f"Blyholder dE_sigma={bly['delta_e_sigma_ev']:+.4f} eV, dE_pi={bly['delta_e_pi_ev']:+.4f} eV (pi share {100*bly['pi_share']:.1f}%)")
```

