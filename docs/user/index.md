# User Manual

Welcome to the PHATPSY 2.0 User Manual. PHATPSY 2.0 is a **localized valence-bond (LVB)** quantum chemistry package (**LASSCF's structure with VBSCF's wavefunction, embedded**). Every calculation is specified as a schema-validated **YAML calculation deck**, runnable equivalently from the `phatpsy` command-line suite or the typed Python API.

---

## Conventions & Units

To ensure physical consistency across all calculations, PHATPSY 2.0 strictly adheres to the following conventions:

### Units of Measurement

* **Energy:** All energies (total energy, kinetic energy, potential energy, orbital eigenvalues) are reported in **atomic units** (Hartrees, $E_h$). $1\text{ Hartree} \approx 27.211386\text{ eV} \approx 627.509\text{ kcal/mol}$.
* **Lengths & Coordinates:**
  * The internal computational core and Cartesian matrices operate strictly in **Bohrs** ($a_0$). $1\text{ Bohr} = 0.529177210903\text{ Å}$.
  * In YAML calculation decks, coordinates are in **Bohrs**.
  * When using Python builders such as `build_molecule()`, `build_diatomic()`, or `build_slab()`, you can specify `units="angstrom"` or `units="bohr"`.
* **Virial Ratio:** For stable, bound molecular systems at equilibrium, the virial ratio satisfies:

    $$\eta = -\frac{V}{T} \approx 2.0$$

  PHATPSY 2.0 reports this invariant in calculation summaries.

### Indexing Conventions

* **Command-Line Interface (CLI):**
  * `--mo <index>`, `--ao <index>`, `--vb-orbital <index>`: **1-based index**.
* **Python API:**
  * NumPy arrays (`res["mo_coefficients"]`, `res["eigenvalues"]`) use standard Python **0-based indexing**.
  * Potential energy scan atom indices (e.g., `coord=("bond", 0, 1)`) are **0-based** indices into the atom list.

### Spin & Orbital Conventions

* Spin is declared explicitly per atom (`spin: up` or `down`) and per orbital (`valence_config`).
* Alternating-spin ($\alpha$/$\beta$) pairing is the standard closed-shell valence-bond construction; ferromagnetic and spin-frustrated configurations (e.g., ferromagnetic $\text{Ni}(100)$ plaquettes) are first-class inputs.
* The deck `net_spin` defaults to the atom-label balance $(n_\uparrow - n_\downarrow)$; where physical $2S$ differs from the atom-label balance, both are reported.

---

## Document Map: "I Want To..."

| Task | Recommended Starting Point | Key Tools |
| :--- | :--- | :--- |
| **Install and test PHATPSY 2.0** | [Installation & Setup](getting-started/install.md) | `./make_build_test.sh`, `pytest` |
| **Run a first localized VB calculation** | [Five-Minute Tour](getting-started/tour.md) | `phatpsy vb`, `LocalizedVBDriver` |
| **Understand LVB, domains & deck vocabulary** | [Core Concepts](getting-started/concepts.md) | `valence_config`, domains, embedding |
| **Write a YAML calculation deck** | [YAML Input Overview](yaml/overview.md) | `geometry:`, `valence_config`, `elements:` |
| **Inspect all YAML keys & defaults** | [YAML Reference](yaml/reference.md) | Generated `schema.py` reference |
| **Build a YAML deck from XYZ coordinates** | [Command Line Overview](cli/index.md) | `phatpsy build`, `phatpsy assemble` |
| **Assemble localized hybrid molecules** | [Molecular Assembler](python/assembler.md) | `MolecularAssembler`, `phatpsy assemble` |
| **Run batch jobs via the CLI** | [Command Line Overview](cli/index.md) | `phatpsy vb input.yaml -o results.json` |
| **Construct a crystal slab or surface** | [Periodic Systems](python/periodic-systems.md) | `phatpsy supercell`, `build_slab()` |
| **Calculate & visualize 3D orbitals or density** | [3D Volumetric Fields](python/volumetric.md) | `phatpsy cube`, `compute_grid()`, `show_grid()` |
| **Optimize molecular geometry** | [Geometry Optimization](python/restarts-scans-optimization.md#geometry-optimization-optimize_geometry) | `phatpsy opt`, `optimize_geometry()` |
| **Search transition states via CI-NEB** | [Reaction Pathways & NEB](python/restarts-scans-optimization.md#transition-state-searching-climbing-image-neb) | `phatpsy neb`, `neb_search()` |
| **Refine saddle points via Dimer method** | [Dimer Saddle Refinement](python/restarts-scans-optimization.md#transition-state-refinement-dimer-method-dimer-over-rfo) | `phatpsy dimer`, `dimer_search()`, `refine_neb_saddle()` |
| **Trace Intrinsic Reaction Coordinates (IRC)** | [Reaction Pathways & IRC](python/restarts-scans-optimization.md#intrinsic-reaction-coordinate-irc-pathway-tracing) | `phatpsy irc`, `compute_irc()` |
| **Calculate vibrational frequencies & thermochemistry** | [Vibrations & Thermochemistry](python/restarts-scans-optimization.md#harmonic-vibrational-frequency-analysis-thermochemistry) | `phatpsy freq`, `compute_vibrations()` |
| **Calculate EOM properties (dipole, polarizability, UV-Vis, susceptibility)** | [EOM Properties](python/restarts-scans-optimization.md#electronic-optical-magnetic-eom-properties) | `phatpsy eom`, `compute_eom()` |
| **Run Born-Oppenheimer Molecular Dynamics (BOMD)** | [Molecular Dynamics](python/restarts-scans-optimization.md#born-oppenheimer-molecular-dynamics-bomd) | `phatpsy md`, `run_md()` |
| **Interactive work in Jupyter Notebooks** | [Python Notebook Setup](python/setup-and-run.md) | `LocalizedVBDriver`, `CalculationDeck` |
| **Add dynamic correlation (MC-PDFT / OO-MC-PDFT)** | [MC-PDFT & OO-MC-PDFT](mc_pdft.md) | `mc_pdft_functional`, `mc_pdft_optimize_orbitals`, `mask_hops` |
| **Add dynamic correlation (pair-domain PT2 / OO-PT2)** | [Local Pair-Domain PT2](pair_domain_pt2.md) | `pt2_method`, `pt2_orbital_feedback` |
| **Launch the local REST API & browser Console** | [REST API Getting Started](api/getting-started.md) | `phatpsy serve`, `/api/v1`, Test Console |
| **Run closed-shell $\mathrm{N}_2$ / $\mathrm{CO}$ triple bonds** | [$\mathrm{N}_2$ & $\mathrm{CO}$ Localized VB](n2_co_diatomics.md) | `MaskedVB`, `valence_config`, dative-$\pi$, `mc_pdft_dzp` / `pt2_dzp` |
| **Run an open-shell doublet radical (NO)** | [NO Open-Shell Radical](no_open_shell_radical.md) | `MaskedVB`, `net_spin=1`, `CAS(7e,6o)`, `mc_pdft_dzp` |
| **Explore a textbook diabatic crossing (LiF)** | [LiF Diabatic Crossing](lif_diabatic_crossing.md) | `strict_1c` NOCI, `lif_showcase.json`, `visualize_diabatic_crossing()` |
| **Trace a polyatomic diradical pathway (EO → AA)** | [EO → AA Isomerization](eo_to_aa.md) | `MaskedVB`, `CAS(4e,4o)`, `eo_to_aa_showcase.json`, 1-hop `OO-MC-PDFT` |
| **Compare orbital-optimized dynamic correlation ($\mathrm{H}_2\mathrm{O}$)** | [$\mathrm{H}_2\mathrm{O}$ Orbital-Optimized Correlation](h2o_orbital_optimized_correlation.md) | `MaskedVB`, `h2o_showcase.json`, `OO-MC-PDFT` / `OO-PT2` (never summed), `mask_hops=1` |
| **Model embedded Bulk FCC Ni ($\mathrm{Ni}_1/\mathrm{Ni}_{12}$)** | [Bulk FCC Ni Embedded Cluster](bulk_ni.md) | `exact_backprojected`, `bulk_ni_showcase.json`, FM vs. AFM (`TM-C1`–`TM-C7`) |
| **Model clean $\mathrm{Ni}(100)$ surface plaquette ($\mathrm{Ni}_4/\mathrm{Ni}_9$)** | [Clean $\mathrm{Ni}(100)$ Surface Plaquette](ni100_slab.md) | `exact_backprojected`, `ni100_slab_showcase.json`, 1-hop `OO-MC-PDFT` & cluster IP |
| **Model $\mathrm{CO}/\mathrm{Ni}(100)$ multi-site chemisorption ($\theta \to 0$)** | [$\mathrm{CO}$ on $\mathrm{Ni}(100)$ Chemisorption](co_ni100.md) | `co_ni100_showcase.json`, top/bridge/hollow, variational Blyholder CT |
| **Diagnose convergence issues** | [Troubleshooting Guide](guide/troubleshooting.md) | Diagnostics, basis & domain checks |
