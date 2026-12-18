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
| **CI** | `.github/workflows/ci.yml` | Path-filtered (`dorny/paths-filter@v3`): docs-only PRs run `lint_docs.py` + `test_docs_examples.py` + `mkdocs build --strict` and skip Fortran/full pytest; code PRs run the full default test suite (`pytest-xdist` `-n 4`, `THREADS=1` per worker). | Always runs the full default test suite on `ubuntu-latest` (OpenBLAS). |
| **Benchmarks & Parity** | `.github/workflows/benchmarks.yml` | Docs-only PRs skip with success; code PRs run `-m slow`, the PySCF parity bridge, and Layer B benchmarks. | Runs the full `--runslow` suite (also runs weekly on Monday at 06:00 UTC). |
| **Deploy Docs** | `.github/workflows/docs.yml` | Not triggered on PRs. | Runs `lint_docs.py`, `generate_portal.py --source github`, `mkdocs build --strict`, and deploys to GitHub Pages. |
| **Notebooks** | `.github/workflows/notebooks.yml` | Not triggered on PRs (optional). | Manual dispatch (`workflow_dispatch`) only; stash-loaded by default (`rerun_long_cells=false`). |

For any change touching integrals, SCF/VB drivers, or numerical kernels, work is not done until **CI**, **Benchmarks & Parity**, and **Deploy Docs** are all green on the pushed commit.

---

## 4. Documentation Build & Lint Checks

Run these three checks locally before pushing documentation changes (using the repo virtualenv):

```bash
.venv/bin/python tools/lint_docs.py
PYTHONPATH=. .venv/bin/pytest tests/test_docs_examples.py -v
.venv/bin/mkdocs build --strict
```

Key documentation rules enforced by `tools/lint_docs.py`, `tests/test_docs_examples.py`, and `mkdocs.yml`:

- **Admonitions:** Use standard MkDocs `!!!` admonitions — never GitHub-style `> [!NOTE]` alerts.
- **Fenced code blocks:** Always specify a language tag (e.g. `bash`, `yaml`, `python`, `text`).
- **Links:** Never use local machine `file` URLs or relative `../../` links escaping `docs/`. Use relative links inside `docs/`, GitHub permalinks (`https://github.com/JackS9/phatpsy2/blob/master/...`), or inline code spans.
- **No duplication of generated reference:** Hand-written prose must link to reference pages generated by `tools/docs_gen.py` and `phatpsy/api/openapi_docs.py` rather than copying parameter/flag tables.
- **No internal provenance in user-facing prose:** `docs/index.md`, `docs/user/**`, `docs/science/**`, and markdown cells of `notebooks/**/*.ipynb` must not contain `PR #<n>`, `ROADMAP`, `Stage <n>`, or `Phase <n>` tokens outside fenced code blocks and inline code. Describe the current method/behavior instead, and link discreetly to [Developer Notes & Provenance](provenance.md) where contributors need history. For a rare legitimate historical mention, add `<!-- lint-docs: allow-provenance -->` on the same line or the immediately preceding line. Auto-generated reference pages (marked `<!-- Auto-generated from ... -->`), notebook code cells/outputs, `docs/development/**`, and the root `README.md` are exempt.
- **Clean Google-style docstrings:** `mkdocstrings` parses Python docstrings statically with `docstring_style: google`. Keep one parameter per line (no combined parameter lines) and resolve any `griffe`/`mkdocstrings` warnings cleanly so `mkdocs build --strict` passes.
