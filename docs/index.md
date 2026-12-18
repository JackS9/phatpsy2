# PHATPSY 2.0

**PHATPSY 2.0** is a **localized valence-bond (LVB)** quantum chemistry package built on exact one- and two-center Slater-Type Orbital (STO) integrals, explicit per-orbital spin and occupation declarations (`valence_config`), and exact-integral active-site embedding via the joint environment projector.

In one line: **LASSCF's structure with VBSCF's wavefunction, embedded.**

Its nearest relatives in the literature are **VBSCF/BOVB** (XMVB), positioned within the comparison triangle of **BLW** (block-localized wavefunctions), **LASSCF** (localized active-space SCF), and **projection-based embedding**. Current scope and honest limits: PHATPSY 2.0 targets localized multi-reference / spin-coupled electronic structure and surface-catalysis active sites, with **opt-in post-VB dynamic correlation** ([MC-PDFT / OO-MC-PDFT](user/mc_pdft.md) and [local pair-domain PT2 / OO-PT2](user/pair_domain_pt2.md), defaults-off and mutually exclusive) and **no full BOVB orbital breathing yet** (a breathing-orbital-style two-state NOCI workflow is demonstrated in the [LiF diabatic crossing primer](user/lif_diabatic_crossing.md)).

**Project Dashboard:** view the [PHATPSY 2.0 project dashboard](dashboard/) for architecture, project status, and recent development activity.

## What PHATPSY 2.0 Provides

* **Localized Valence-Bond Wavefunctions & Declared Domains:** Variational localized orbitals optimized in declared atomic-orbital domains (`strict_1c`, `bond_local`, `blyholder`, `delocalized`), seeded by explicit `valence_config` spin and bonding assignments.
* **Exact-Integral Active-Site Embedding:** Exact two-center and multi-center STO integrals in the active bonded region, embedded in frozen cores and fixed-state spectators through the exact joint projector built from $(\mathbf{S}_{\mathcal{BB}})^{-1}$ (`pk_scale = 1.0` identically).
* **YAML-First Calculation Decks & Typed Python API:** Every calculation is defined as a schema-validated YAML `CalculationDeck`, accessible equivalently from the `phatpsy` CLI and Python API for Jupyter workflows, geometry optimization, CI-NEB/P-RFO/IRC reaction paths, vibrational thermochemistry, and Three.js 3D visualization.
* **Fortran 2018 / LAPACK Computational Core:** High-performance two-center STO integral kernels and in-memory state management exposed to Python via an `f2py` extension.
* **Worked Model & Flagship Systems:** Validated against external experimental and independent computational oracles across the baseline canon ($\text{N}_2$, $\text{CO}$, $\text{NO}$, $\text{EO} \to \text{AA}$, bulk $\text{Ni}$, $\text{Ni}(100)$ slab) and spin-catalysis flagships such as $\text{NO}/\text{Ni}(100)$.

*(For the 1978 PHATPSY dissertation origins, the borrowed concepts retained by PHATPSY 2.0, and the heritage `method: phatpsy_scf` engine, see [Heritage (1978 PHATPSY)](science/heritage/index.md).)*

---

## Quick Navigation

Choose an entry point by workflow — whether you are learning PHATPSY 2.0, exploring molecules in the local browser console, scripting via REST or Python, or extending the codebase.

<div class="grid cards" markdown>

-   :material-school:{ .lg .middle } **[Tutorial & Examples](user/tutorials/index.md)**

    ---

    Staged tutorial ladder (Rungs 1–4 + **LiF** diabatic crossing) written for chemists and materials scientists familiar with HF, DFT, CI, PT, or CC — no VB background assumed.

-   :material-notebook-outline:{ .lg .middle } **[Read-First Notebooks (JupyterLite)](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb)**

    ---

    Browse Rungs 1–4 + **LiF** notebooks directly in your browser with precomputed outputs (**read-first** — Pyodide cannot run the Fortran 2018 core; run live locally via the Web Console or Python install).

-   :material-web:{ .lg .middle } **[Web Console](user/api/getting-started.md#web-console)**

    ---

    Launch the local browser console (`phatpsy serve`), load built-in tutorial examples including **LiF**, and run live calculations locally with the Three.js viewer and interactive diabatic scrubber.

-   :material-api:{ .lg .middle } **[REST API](user/api/getting-started.md)**

    ---

    Local-first FastAPI server with 25 `/api/v1` endpoints, async SQLite job tracking, JSON/YAML/HTML output, and [auto-generated endpoint reference](user/api/reference.md).

-   :material-book-open-page-variant:{ .lg .middle } **[User Manual](user/index.md)**

    ---

    Conventions, settled deck vocabulary, Getting Started tour, and task-oriented recipes.

-   :material-code-json:{ .lg .middle } **[YAML Input Format](user/yaml/overview.md)**

    ---

    Declarative calculation decks: `geometry:`, `valence_config`, `elements:`, basis tiers, and annotated examples.

-   :material-console:{ .lg .middle } **[Command Line](user/cli/index.md)**

    ---

    CLI workflows: localized VB runs (`phatpsy vb`), slab building, volumetric cubes, optimization, and reaction paths.

-   :material-language-python:{ .lg .middle } **[Python API](user/python/setup-and-run.md)**

    ---

    `LocalizedVBDriver`, `CalculationDeck`, molecular assembler, PES scans, CI-NEB/IRC, and interactive 3D grids.

-   :material-atom:{ .lg .middle } **[Localized VB Methodology](science/methodology_overview.md)**

    ---

    Localized orbitals and declared domains, exact-integral embedding, analytical gradients, and core-hole spectroscopy.

-   :material-history:{ .lg .middle } **[Heritage (1978 PHATPSY)](science/heritage/index.md)**

    ---

    1978 dissertation origins, borrowed concepts, why the legacy functional is non-variational on bonded molecules, and the `phatpsy_scf` engine.

-   :material-code-braces:{ .lg .middle } **[Developer Guide](development/index.md)**

    ---

    Codebase map (Fortran 2018 / Python `f2py` boundary), extension points, contribution workflow, and testing conventions.

</div>

---

## Quick Example: Diatomic Nitrogen ($\text{N}_2$)

The canonical `examples/n2.yaml` deck declares the alternating-spin $sp$-hybridized triple bond explicitly via `valence_config`:

=== "Command Line"

    ```bash
    # Run the localized valence-bond calculation from the canonical YAML deck
    python -m phatpsy vb examples/n2.yaml -o n2_vb_results.json

    # Generate a 3D total electron density grid and export to Gaussian Cube
    python -m phatpsy cube examples/n2.yaml --density -o n2_density.cube

    # Launch interactive Three.js isosurface visualizer
    python -m phatpsy cube examples/n2.yaml --density --view --isovalue 0.05
    ```

=== "Python API"

    ```python
    from phatpsy import CalculationDeck, LocalizedVBDriver

    # Load the canonical N2 YAML deck (with explicit valence_config)
    deck = CalculationDeck.from_yaml("examples/n2.yaml")

    # Run the exact-integral localized valence-bond calculation
    driver = LocalizedVBDriver()
    res = driver.run_deck(deck)

    print(f"Total Energy: {res['total_energy']:.6f} Hartrees")
    print(f"Converged   : {res['converged']}")
    ```

=== "YAML Deck (`examples/n2.yaml`)"

    ```yaml
    title: 'Dinitrogen (N2), R=2.0744 Bohr, N(4S) + N(4S)'
    net_spin: 0
    geometry:
    - element: N
      xyz:
      - 0.0
      - 0.0
      - 1.0372
      id: N1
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
      xyz:
      - 0.0
      - 0.0
      - -1.0372
      id: N2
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

---

## Installation Summary

PHATPSY 2.0 requires a Fortran compiler (`gfortran` $\ge 9$), a C compiler, CMake ($\ge 3.18$), OpenBLAS/LAPACK, and Python $\ge 3.10$.

```bash
# Clone the repository
git clone https://github.com/JackS9/phatpsy2.git
cd phatpsy2

# Run the canonical build and verification suite
./make_build_test.sh
```

For complete details, see [Installation & Setup](user/getting-started/install.md).
