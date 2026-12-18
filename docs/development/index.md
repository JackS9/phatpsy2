# Developer Guide

This section is for contributors extending **PHATPSY 2.0** — whether working in the Fortran 2018 computational core, the typed Python API, the local FastAPI server and Web Console, or tutorial/documentation surfaces.

<div class="grid cards" markdown>

-   :material-layers-outline:{ .lg .middle } **[System Architecture](architecture.md)**

    ---

    Two-tier Fortran 2018 / Python architecture, in-memory `MolecularWorkspace`, `f2py` bridge, and package overview.

-   :material-puzzle-outline:{ .lg .middle } **[Extending PHATPSY](extending.md)**

    ---

    Adding a method or post-VB option, authoring a tutorial/example rung (see the [Tutorial Rung Template](tutorial_rung_template.md)), registering Console built-ins, and dataset provenance rules.

-   :material-source-pull:{ .lg .middle } **[Contributing & Workflow](contributing.md)**

    ---

    Branch and PR discipline, plans of record in `docs/development/`, testing and numerical tolerance conventions, and strict docs builds.

-   :material-check-decagram-outline:{ .lg .middle } **[Validation Standards](validation_standards.md)**

    ---

    Physical invariants, external literature benchmarks, PySCF parity bridge, and anti-circularity gates.

</div>

---

## Codebase Map

| Path | Role | Key Contents / Notes |
| :--- | :--- | :--- |
| `src/` | Modern Fortran 2018 core | 21 free-form `.f90` modules (`MODERN_F90_MODULES` in `CMakeLists.txt`), `cli.f90`, and the `f2py` signature file `_phatpsy_core.pyf`. |
| `legacy/` | Heritage FORTRAN 66/77 sources | Fixed-form `.f` files kept for historical reference and the `phatpsy_legacy` baseline executable. |
| `CMakeLists.txt` | Build definition (CMake $\ge 3.18$) | Fortran + C project; requires BLAS/LAPACK, with optional Fortran OpenMP for `src/fci_kernel.f90`. |
| `_phatpsy_core.pyi` | Type stubs for the Fortran extension | Static typing for `_phatpsy_core*.so` (built into `build/` and copied to the repo root). |
| `phatpsy/` | Typed Python API, drivers & CLI | YAML schema, LVB/SCF drivers, post-VB correlation, embedding, geometry/reaction-path workflows, visualization, and `cli.py`. |
| `phatpsy/api/` | Local-first REST API & Web Console | FastAPI app (`app.py`), 25 `/api/v1` endpoints (`routes.py`, `routes_stage2.py`, `routes_stage3.py`), SQLite job store (`storage.py`, `jobs.py`), auth seam (`auth.py`), and static Web Console (`console/index.html`, `console/console.js`). |
| `phatpsy/data/` | Protected generated basis tables | `clementi_sto.json`, `thakkar_sto.json`, `adf_sto.json` — regenerate only via `phatpsy/ingest_*.py`. |
| `examples/` | Canonical YAML calculation decks | Top-level `*.yaml` files are exposed by `GET /api/v1/examples`; `examples/backup_yaml/` is excluded. |
| `data/` | Reference & diagnostic datasets | `validation_baselines/`, `diagnostics/` (including notebook prestashes and `lif_diabatic_series.json`), `eo_to_aa_localized_vb/`, `no_ni100_dissociation/`. |
| `notebooks/` | Interactive Jupyter notebooks | 13 read-first notebooks with committed outputs and prestashed long cells; catalog in `notebooks/README.md`. |
| `tools/` | Generators, diagnostics & docs scripts | `docs_gen.py`, `lint_docs.py`, `generate_portal.py`, `benchmark_pyscf_bridge.py`, `generate_validation_baselines.py`, `generate_lif_diabatic_series.py`, etc. |
| `tests/` | Automated pytest suite | Includes `test_docs_examples.py`, `test_validation_baselines.py`, `test_benchmarks.py`, `test_lif_diabatic_crossing.py`, and `test_lif_console_registration.py`. |
| `docs/` | MkDocs Material manual | User manual (`user/`), science (`science/`), static/animated logo assets (`assets/`), portal (`dashboard/`), and `development/` (plans of record excluded from nav). |

### CMake Build Targets & Fortran/Python Boundary

`CMakeLists.txt` builds three targets:

1. **`phatpsy_legacy`** (`build/bin/phatpsy_legacy`) — baseline executable from `legacy/*.f` (plus any retained `src/*.f`).
2. **`phatpsy_core_lib` & `phatpsy`** (`build/bin/phatpsy`) — shared library of the 21 `MODERN_F90_MODULES` and the standalone CLI executable (`src/cli.f90`).
3. **`python_extension`** — runs `python -m numpy.f2py` against `src/_phatpsy_core.pyf` (using `.f2py_f2cmap`), links LAPACK/BLAS (and optional OpenMP), and copies `_phatpsy_core*.so` to the repository root.

Python calls into Fortran directly through `_phatpsy_core` (with in-memory `MolecularWorkspace` state in `src/state.f90`). Large active-space ERIs can optionally spill to `np.memmap` via `phatpsy/eri_storage.py`.

---

## Where Methods Live

| Method / Capability | YAML Key / Entry Point | Primary Module(s) |
| :--- | :--- | :--- |
| **Deck schema & defaults** | `CalculationDeck`, `ControlConfig` | `phatpsy/schema.py`, `phatpsy/io.py`, `phatpsy/builder.py`, `phatpsy/assembler.py` |
| **Localized VB & MaskedVB** | `method: localized_vb` / `masked_vb`, `LocalizedVBDriver` | `phatpsy/vb_driver.py`, `phatpsy/localized_vb.py`, `phatpsy/masked_trust_region.py`, `phatpsy/mask_expansion.py` |
| **Active-site embedding** | `core_embedding`, `environment_embedding` | `phatpsy/embedding.py`, `phatpsy/exact_2c_potentials.py`, `phatpsy/subsystem.py` |
| **Integrals & FCI kernel** | `integral_backend`, `fci_n_threads` | `phatpsy/two_center_integrals.py`, `phatpsy/multicenter_integrals.py`, `phatpsy/eri_storage.py`, `src/integrals.f90`, `src/twocenter.f90`, `src/fci_kernel.f90` |
| **MC-PDFT / OO-MC-PDFT** | `mc_pdft_functional`, `mc_pdft_optimize_orbitals` (opt-in) | `phatpsy/mc_pdft.py`, `phatpsy/masked_trust_region.py` |
| **Pair-domain PT2 / OO-PT2** | `pt2_method`, `pt2_orbital_feedback` (opt-in) | `phatpsy/pair_domain_pt2.py`, `phatpsy/pair_domain_pt2_grad.py` |
| **Diabatic series & 2-state NOCI** | `extract_diabatic_series`, `visualize_diabatic_crossing` | `phatpsy/diabatic_series.py`, `phatpsy/localized_vb.py`, `phatpsy/visualizer.py` |
| **Gradients, opt, paths & dynamics** | `phatpsy opt` / `scan` / `neb` / `dimer` / `irc` / `freq` / `md` | `phatpsy/gradients.py`, `phatpsy/cphf.py`, `phatpsy/optimize.py`, `phatpsy/pes.py`, `phatpsy/neb.py`, `phatpsy/dimer.py`, `phatpsy/irc.py`, `phatpsy/mecp.py`, `phatpsy/vibrations.py`, `phatpsy/md.py` |
| **Properties & chemisorption** | `phatpsy eom` / `chemisorption` / `decompose` | `phatpsy/eom.py`, `phatpsy/chemisorption.py`, `phatpsy/energy_decomposition.py` |
| **Heritage 1978 SCF engine** | `method: phatpsy_scf`, `PhatpsyDriver` | `phatpsy/driver.py`, `src/scf.f90`, `src/contrl.f90`, `src/modelpot.f90` |
| **REST API & Web Console** | `phatpsy serve`, `create_app()` | `phatpsy/api/app.py`, `phatpsy/api/routes*.py`, `phatpsy/api/console/` |

---

## Planned / Unbuilt Items (Not Current Features)

Do not document or promise the following as shipped functionality — they are planned or long-term ambitions:

- **Agentic AI assistant & MCP server / Gemini Notebook integration:** Tracked as a long-term goal in [`ROADMAP.md`](https://github.com/JackS9/phatpsy2/blob/master/ROADMAP.md); not implemented.
- **Interactive browser Python shell / REPL:** Not built in the Web Console. Likewise, the Fortran 2018 core never runs in the browser (no JupyterLite/Pyodide/WASM execution).
- **Console form controls for OO dynamic correlation:** `mc_pdft_*`, `pt2_*`, and `mask_hops` options are currently set in the YAML Deck Editor only.
- **Full general BOVB orbital breathing:** Currently a breathing-orbital-style two-state NOCI workflow is demonstrated for LiF (`docs/user/lif_diabatic_crossing.md`), not general multi-structure BOVB.
- **OAuth2 / multi-user REST API authentication:** Phase 1 routes all requests through `phatpsy.api.auth.require_principal` backed by `LocalAllowAllAuthProvider`.
