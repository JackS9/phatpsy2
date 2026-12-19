# Contributing & Workflow

This page summarizes the repository workflow, developer-record conventions, testing/tolerance rules, and documentation checks for **PHATPSY 2.0**.

---

## 1. Branch & Pull Request Workflow

- **Branch + PR discipline:** All planned work lands on a focused topic branch and is merged via pull request (the repository maintainer merges). Direct commits to `master` are made only when explicitly directed for a specific change.
- **Keep docs in sync:** Any commit adding or modifying a CLI subcommand, public API, YAML key, or basis set must update the corresponding hand-written documentation page in the same commit (or state why not in the commit message).
- **Evidence rule:** Do not report work complete until the relevant verification commands have been run on the final state of the change, and include the verification summary output in your PR or report.
- **No silent approximations:** Never change mathematical approximations, convergence criteria, or fitting formulas without documenting the scientific rationale and citing the relevant dissertation section or design note.

---

## 2. Plans of Record in `docs/development/`

Design notes, multi-stage implementation plans, and audit reports live in `docs/development/` (for example, `dynamic-correlation-build-plan.md`, `rest-api-implementation-plan.md`, `tutorial-surfaces-synchronization-audit.md`).

- **Status header required:** Every plan of record begins with a `**Status:**` line (such as `IN PROGRESS`, `Active`, or `COMPLETED`) noting the date, base commit, and relevant PR/commit SHAs.
- **Excluded from MkDocs navigation:** Plans of record are developer history, not user manual pages. Keep them **out of `mkdocs.yml` `nav:`** (`mkdocs.yml` sets `validation.nav.omitted_files: info`).
- **Keep them updated:** When a staged plan completes or a ruling changes scope, update its status header and record the merge SHA.

---

## 3. Testing & Numerical Tolerance Conventions

### Local Verification Loops

- **Canonical full loop** (required when touching Fortran, build files, or cross-cutting code):
  ```bash
  ./make_build_test.sh
  ```
  `make_build_test.sh` pins `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, configures and builds CMake targets (including `_phatpsy_core`), runs a `n2.yaml` smoke test, and executes the default (fast) `pytest tests/` tier.
- **Python-only quick loop:**
  ```bash
  PYTHONPATH=. .venv/bin/pytest tests/ -v
  ```
- **Pin `THREADS=1`** (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`) for deterministic local reproduction.
- **Do not edit the bug-demonstrating test mid-fix:** When fixing a bug, keep the failing regression test intact. (The sole temporary exception is quarantined entries listed in `BASELINE_QUARANTINE` in `tests/conftest.py` while baseline re-establishment is open; see `AGENTS.md` §6.)

### Exact `==` vs. Mechanism-Backed Tolerances

- **Exact `==` is same-machine / same-byte only:** Never assert exact floating-point equality (`==`) across BLAS/LAPACK backends (macOS Accelerate vs. Linux OpenBLAS) or heterogeneous CPU ISAs.
- **Pair every regenerated-float tolerance with its numerical mechanism:** For example, `tests/test_lif_diabatic_crossing.py` uses:
  - **Closed-form $2 \times 2$ Löwdin + LAPACK `eigh`:** `max(1e-12, 128 * eps * |scale|)` ($\sim 3 \times 10^{-12}\text{ Ha}$ at $|E| \sim 107\text{ Ha}$), covering 1–2 ULP rounding between Accelerate and OpenBLAS.
  - **Live BFGS single-point regeneration** (central finite-difference gradients `h=1e-6`, `gtol=1e-6`): `1.0e-6 Ha` for energy and `1.0e-5` for coupling/weight, matching optimizer stopping precision after an observed `1.16e-8 Ha` shift from OpenBLAS SIMD kernel dispatch across runner CPU ISAs.
- **Never loosen a tolerance to hide a platform defect:** Formulate numerical solves in well-conditioned form (QR/SVD-based least squares; never normal equations), and investigate unexpected cross-platform drift.

### CI Workflows (`master`-Push Is the Real Gate)

| Workflow | File | On Pull Requests | On `master` Push |
| :--- | :--- | :--- | :--- |
| **CI** | `.github/workflows/ci.yml` | Path-filtered (`dorny/paths-filter@v3`): docs-only PRs run `lint_docs.py` + `check_tutorial_sync.py` + `test_docs_examples.py` + `test_jupyterlite_tutorial.py` + `test_tutorial_sync.py` + `mkdocs build --strict` + JupyterLite verify and skip Fortran/full pytest; code PRs run the full default test suite (`pytest-xdist` `-n 4`, `THREADS=1` per worker, including `test_tutorial_sync.py`). | Always runs the full default test suite + docs/tutorial-sync/JupyterLite gates on `ubuntu-latest` (OpenBLAS). |
| **Benchmarks & Parity** | `.github/workflows/benchmarks.yml` | Docs-only PRs skip with success; code PRs run `-m slow`, the PySCF parity bridge, and Layer B benchmarks. | Runs the full `--runslow` suite (also runs weekly on Monday at 06:00 UTC). |
| **Deploy Docs** | `.github/workflows/docs.yml` | Not triggered on PRs. | Runs `lint_docs.py`, `check_tutorial_sync.py`, `generate_portal.py --source github`, `mkdocs build --strict`, JupyterLite build/verify, and deploys to GitHub Pages. |
| **Notebooks** | `.github/workflows/notebooks.yml` | Not triggered on PRs (optional). | Manual dispatch (`workflow_dispatch`) only; stash-loaded by default (`rerun_long_cells=false`). |

For any change touching integrals, SCF/VB drivers, or numerical kernels, work is not done until **CI**, **Benchmarks & Parity**, and **Deploy Docs** are all green on the pushed commit.

---

## 4. Documentation Build & Lint Checks

Run these checks locally before pushing documentation or tutorial changes (using the repo virtualenv):

```bash
.venv/bin/python tools/lint_docs.py
.venv/bin/python tools/check_tutorial_sync.py --verbose
PYTHONPATH=. .venv/bin/pytest tests/test_docs_examples.py tests/test_jupyterlite_tutorial.py tests/test_tutorial_sync.py -v
.venv/bin/mkdocs build --strict
```

Key documentation rules enforced by `tools/lint_docs.py`, `tests/test_docs_examples.py`, and `mkdocs.yml`:

- **Admonitions:** Use standard MkDocs `!!!` admonitions — never GitHub-style `> [!NOTE]` alerts.
- **Fenced code blocks:** Always specify a language tag (e.g. `bash`, `yaml`, `python`, `text`).
- **Links:** Never use local machine `file` URLs or relative `../../` links escaping `docs/`. Use relative links inside `docs/`, GitHub permalinks (`https://github.com/JackS9/phatpsy2/blob/master/...`), or inline code spans.
- **No duplication of generated reference:** Hand-written prose must link to reference pages generated by `tools/docs_gen.py` and `phatpsy/api/openapi_docs.py` rather than copying parameter/flag tables.
- **No internal provenance in user-facing prose:** `docs/index.md`, `docs/user/**`, `docs/science/**`, and markdown cells of `notebooks/**/*.ipynb` must not contain `PR #<n>`, `ROADMAP`, `Stage <n>`, or `Phase <n>` tokens outside fenced code blocks and inline code. Describe the current method/behavior instead, and link discreetly to [Developer Notes & Provenance](provenance.md) where contributors need history. For a rare legitimate historical mention, add `<!-- lint-docs: allow-provenance -->` on the same line or the immediately preceding line. Auto-generated reference pages (marked `<!-- Auto-generated from ... -->`), notebook code cells/outputs, `docs/development/**`, and the root `README.md` are exempt.
- **Clean Google-style docstrings:** `mkdocstrings` parses Python docstrings statically with `docstring_style: google`. Keep one parameter per line (no combined parameter lines) and resolve any `griffe`/`mkdocstrings` warnings cleanly so `mkdocs build --strict` passes.

---

## 5. Tutorial Surface Synchronization (`tools/check_tutorial_sync.py`)

Tutorial rungs 1–4 + $\mathrm{LiF}$ (plus companion Notebook 11) are synchronized across three user-facing surfaces — **Notebooks** (read-first with committed outputs, previewed via JupyterLite), **Web Console** (live local execution), and **MkDocs / GitHub Pages** — backed by canonical YAML decks (`examples/`) and committed datasets (`data/`).

`tools/check_tutorial_sync.py` validates this synchronization against the read-only manifest `data/tutorial_sync_manifest.json` in under 1 second using only the Python standard library and PyYAML (no Fortran `_phatpsy_core` build or FastAPI runtime required). Because its CI cost is negligible, it runs on **every pull request** (both full CI and the docs-only fast path) and **every `master` push** in `.github/workflows/ci.yml` and `.github/workflows/docs.yml`, rather than on a delayed schedule.

### What Is Checked

- **Canonical deck presence, SHA-256 hashes, and YAML self-consistency:** Verifies every primary LVB deck and heritage comparison deck exists, matches its audited SHA-256 in `data/tutorial_sync_manifest.json`, parses cleanly, has the expected `method`/`net_spin`/`physical_net_spin`, matches per-atom `basis` to `control.default_basis`, and never uses invalid `core_embedding: exact_integral`.
- **Committed dataset values within stated tolerances & cross-surface number parity:** Verifies each rung's dataset JSON exists, has `synthetic: false` (where applicable) and non-empty `provenance`, stays within the mechanism-backed tolerances recorded in `data/tutorial_sync_manifest.json`, and matches the displayed precision tokens across the MkDocs page, Console registry/description, notebook markdown/outputs, `docs/user/tutorials/index.md`, and `notebooks/README.md`.
- **Web Console registration presence & contract:** Statically parses `CONSOLE_TUTORIAL_EXAMPLES` and `CONSOLE_DIABATIC_EXAMPLES` in `phatpsy/api/app.py` to verify each rung's `id`, `default_deck`, `reference_deck(s)`, `legacy_deck`, `dataset`, `basis`, `docs_path`, `oo_yaml_only`, and framing caveats.
- **Notebook, docs, and JupyterLite links & registrations:** Verifies valid `nbformat >= 4`, 100% populated code-cell outputs, canonical YAML deck loading in code cells, registration in `tools/build_jupyterlite.py`, `.github/workflows/notebooks.yml`, `notebooks/README.md` (including exact total notebook count), `mkdocs.yml`, `docs/user/tutorials/index.md`, and `docs/user/index.md`, plus resolution of internal relative markdown links, `examples/*.yaml` references, and `?path=` JupyterLite links.
- **Execution-claims guard (no in-browser Fortran execution):** Scans user-facing docs, `README.md`, `notebooks/README.md`, Console assets, and rung notebook markdown cells to reject un-negated claims that Fortran / `_phatpsy_core` runs in the browser, Pyodide, or WebAssembly; verifies `docs/requirements.txt` does not bundle Pyodide; and checks honest read-first framing on landing/hub pages.

### What Is Not Checked (and Where It Lives Instead)

- **Live Fortran recomputation of full notebooks or multi-minute scans:** Intentionally excluded to keep PR CI fast; live single-point physics regressions run in `pytest` (`tests/test_lif_diabatic_crossing.py`, `tests/test_n2_co_diatomics.py`, `tests/test_no_open_shell_radical.py`, `tests/test_eo_to_aa_localized_vb.py`, `tests/test_h2o_oo_tutorial.py`), and full end-to-end notebook execution runs on demand via `.github/workflows/notebooks.yml`.
- **Rungs 5+ surface-catalysis notebooks (`05`–`10`) and capstone walkthrough:** Outside the Rungs 1–4 + $\mathrm{LiF}$ tutorial ladder scope.
- **External HTTP reachability & prose pedagogy:** External URLs are not fetched during CI (to avoid flaky network failures), and pedagogical clarity remains a human review responsibility.

### Running Locally & Handling Drift

```bash
# Human-readable drift report (exit 0 on pass, 1 on drift)
.venv/bin/python tools/check_tutorial_sync.py --verbose

# Machine-readable JSON report
.venv/bin/python tools/check_tutorial_sync.py --json

# Unit tests covering drift-detection behavior
PYTHONPATH=. .venv/bin/pytest tests/test_tutorial_sync.py -v
```

!!! note "Read-Only by Design"
    `tools/check_tutorial_sync.py` never rewrites decks, datasets, notebooks, docs, or `data/tutorial_sync_manifest.json`. Every failure prints the rung, surface, location, expected value, and actual value so a contributor can verify all affected surfaces and update `data/tutorial_sync_manifest.json` deliberately in the same PR.
