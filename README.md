<p>
  <img src="docs/assets/phatpsy-logo-128.png" alt="PHATPSY 2.0 logo" width="80" height="80" />
</p>

# PHATPSY 2.0: Exact-Integral Localized Valence-Bond Quantum Chemistry

**PHATPSY 2.0** (*Projected Hamiltonian Approach to Polyatomic Systems*) is an open-source **localized valence-bond (LVB)** quantum chemistry package built on exact one- and two-center Slater-Type Orbital (STO) integrals, explicit per-orbital spin and occupation declarations (`valence_config`), and exact-integral active-site embedding via the joint environment projector.

In one line: **LASSCF's structure with VBSCF's wavefunction, embedded.**

Originally conceived by **Jack A. Smith** at the Quantum Theory Project (University of Florida, 1978), **PHATPSY 2.0** combines a high-performance **Fortran 2018 / LAPACK** computational core with a typed **Python API** (`pyproject.toml`), **YAML-first** `CalculationDeck` definitions, a local **FastAPI REST API & Web Console**, **Three.js 3D WebGL visualization**, and interactive **Jupyter** workflows.

---

## Statement of Need

Multireference bond breaking, open-shell radicals, ionic–covalent diabatic crossings, and localized surface-catalysis active sites are naturally expressed in valence-bond structures. Mainstream VB codes are largely closed-source or lack modern Python/YAML ecosystems, whereas delocalized CASSCF/DFT packages require post-hoc localization and diabatization to recover chemical structure weights. PHATPSY 2.0 provides a transparent, MIT-licensed localized VB engine with exact-integral active-site embedding, opt-in post-VB dynamic correlation (`MC-PDFT`/`OO-MC-PDFT` and mutually exclusive pair-domain `PT2`/`OO-PT2`), and oracle-verified benchmarks for computational chemists, materials scientists, and educators.

---

## Key Features

- **Exact-Integral Localized Valence Bond (`LocalizedVB` / `MaskedVB`):** Variational orbital optimization in declared atomic-orbital domains (`strict_1c`, `bond_local`, `blyholder`, `delocalized`) via Riemannian horizontal tangent-space projection, with analytical `STO-KG` nuclear gradients and explicit `valence_config` spin/bonding declarations.
- **Exact-Integral Active-Site Embedding:** Frozen cores and fixed-state spectator environments embedded through the exact joint projector built from $(\mathbf{S}_{\mathcal{BB}})^{-1}$ (`pk_scale = 1.0`), with quadrature-free analytical `model_potential` spectators and `CVS-ΔCASSCF` core-hole spectroscopy.
- **Opt-In Post-VB Dynamic Correlation:** Mutually exclusive `MC-PDFT` / `OO-MC-PDFT` (default `mask_hops=1` with Löwdin tail-weight diagnostics) and strict bond-local pair-domain `PT2` / `OO-PT2`, plus energy decomposition analysis (EDA).
- **Modern Fortran 2018 Core + Typed Python API:** ISO Fortran 2018 modules (`src/*.f90`) with LAPACK/BLAS acceleration and an in-memory `f2py` bridge (`_phatpsy_core`), paired with schema-validated YAML decks (`CalculationDeck`), named calculation presets (`phatpsy/presets.py`), and structured JSON export.
- **Interactive Tooling:** Local FastAPI REST server & Web Console (`phatpsy serve`), Three.js 3D molecular/orbital/diabatic-crossing visualizers, and read-first JupyterLite tutorial notebooks (precomputed outputs; local install required for live Fortran execution).

---

## Installation & Setup

### Prerequisites
- **Fortran & C Compilers:** `gfortran` (GCC 9+) and `gcc`/`clang`
- **Build Tools:** `cmake` (3.18+)
- **Linear Algebra:** BLAS and LAPACK (OpenBLAS on Linux; Apple Accelerate or Homebrew OpenBLAS on macOS)
- **Python:** Python 3.10+ (package metadata and dependencies defined in `pyproject.toml`)

### Quick Build & Verification
```bash
# Clone the repository
git clone https://github.com/JackS9/phatpsy2.git
cd phatpsy2

# Set up Python virtual environment and install Python dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

# Compile Fortran 2018 core, CLI, and _phatpsy_core Python extension via CMake
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python3"
cmake --build build -j4
```

Run the **fast smoke test (`< 2 min`)** to verify installation and core localized-VB / diabatic-crossing functionality:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/pytest \
  tests/test_modelpot.py tests/test_lif_diabatic_crossing.py tests/test_n2_co_diatomics.py -v
```

Or run the full canonical build-and-test loop (builds native targets, runs the smoke deck, and executes the default pytest suite):
```bash
./make_build_test.sh
```

### Docker

Build and run the multi-stage container image from the repository root:

```bash
docker build -t phatpsy:2.0 .

# Print CLI help
docker run --rm phatpsy:2.0

# Run a localized VB calculation on N2 with mounted output directory
mkdir -p out
docker run --rm -v "$PWD/out:/work" phatpsy:2.0 vb examples/N2_localized_vb.yaml -o /work/n2_lvb.json
```

---

## Quickstart Usage

### Command-Line Interface (CLI)
```bash
# Run an exact-integral localized valence-bond calculation
python -m phatpsy vb examples/N2_localized_vb.yaml -o n2_lvb.json

# Launch the local Web Console & REST API (includes LiF diabatic crossing & tutorial presets)
python -m phatpsy serve --host 127.0.0.1 --port 8000

# View interactive 3D structure in your browser
python -m phatpsy view examples/N2_localized_vb.yaml

# Inspect available STO basis sets for an element
python -m phatpsy elements C
```

### Python API
```python
from phatpsy import CalculationDeck, LocalizedVBDriver

# Load a canonical localized-VB YAML deck
deck = CalculationDeck.from_yaml("examples/N2_localized_vb.yaml")

# Run exact-integral localized VB calculation
driver = LocalizedVBDriver()
results = driver.run_deck(deck)

print(f"Total Energy: {results['total_energy']:.6f} Hartree")
print(f"Converged   : {results['converged']}")
```

### Tutorials & Documentation
- **Online User Manual & Tutorials:** [https://jacks9.github.io/phatpsy2/](https://jacks9.github.io/phatpsy2/)
- **Read-First Tutorial Notebooks (JupyterLite):** [Open in browser](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb) *(precomputed outputs — no in-browser Fortran execution; run live locally via Python or `phatpsy serve`)*
- **Build Docs Locally:**
  ```bash
  pip install -e ".[docs]"
  mkdocs serve
  ```

---

## Repository Structure

```text
phatpsy2/
├── CMakeLists.txt              # CMake Fortran 2018 / f2py build configuration
├── pyproject.toml              # PEP 621 Python package metadata & dependencies
├── src/                        # ISO Fortran 2018 modules & f2py bridge
├── phatpsy/                    # Typed Python package (LocalizedVB, embedding, MC-PDFT, PT2, API, CLI)
├── examples/                   # Canonical YAML calculation decks
├── data/                       # Unified showcase datasets, diagnostics, and sourced benchmarks
├── notebooks/                  # Worked Jupyter tutorials (01–13 + walkthrough)
├── docs/                       # MkDocs Material user manual, science docs, and plans of record
├── tests/                      # Automated pytest suite (unit, oracle parity, gradients, API, docs)
└── PhD_Thesis/                 # 1978 theoretical foundation and dissertation archive
```

---

## Community, Support & Contributing

- **Questions & Scientific Discussions:** [GitHub Discussions](https://github.com/JackS9/phatpsy2/discussions) *(enabled by the repository maintainer in GitHub Settings; if unavailable, open an Issue)*
- **Bug Reports & Feature Requests:** [GitHub Issues](https://github.com/JackS9/phatpsy2/issues)
- **Contributing Guidelines:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development/contributing.md](docs/development/contributing.md)
- **Code of Conduct:** Participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md)
- **Development Roadmap:** Tracked in [ROADMAP.md](ROADMAP.md)

---

## License & Citation

PHATPSY 2.0 is released under the [MIT License](LICENSE).

Developed by **Jack A. Smith** ([ORCID: 0000-0003-0488-7326](https://orcid.org/0000-0003-0488-7326)). Citation metadata is provided in [CITATION.cff](CITATION.cff) (or use GitHub's **Cite this repository** button). Theoretical foundations are documented in the [User Manual](https://jacks9.github.io/phatpsy2/) and the 1978 [PhD Thesis](PhD_Thesis/PHATPSY.pdf).
