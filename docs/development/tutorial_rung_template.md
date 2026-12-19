# Tutorial Rung Template (LiF Reference Pattern)

This guide extracts the hardened **LiF diabatic-crossing rung** ([LiF Diabatic vs. Adiabatic Crossing](../user/lif_diabatic_crossing.md)) into a repeatable, six-artifact template for authoring and hardening tutorial rungs across **Stages 2–5** of the tutorial ladder.

Every tutorial rung is written for **chemists and materials scientists familiar with HF, DFT, CI, PT, or CC** who are new to valence-bond (VB) theory.

---

## 1. The Six-Artifact Rung Contract (+ Console Registration)

Keep every surface synchronized to a single dataset/deck source of truth. Never duplicate numeric tables by hand without checking displayed precision against the committed JSON.

| # | Artifact | Canonical Path Pattern | LiF Reference |
| :-: | :--- | :--- | :--- |
| 1 | **Reference YAML deck(s)** | `examples/<System>_localized_vb.yaml` | `examples/LiF_ionic_localized_vb.yaml`, `examples/LiF_covalent_localized_vb.yaml` |
| 2 | **Generator script** | `tools/generate_<slug>.py` | `tools/generate_lif_diabatic_series.py` |
| 3 | **Validated dataset JSON** | `data/diagnostics/<slug>.json` | `data/diagnostics/lif_diabatic_series.json` |
| 4 | **Read-first Jupyter notebook** | `notebooks/<NN>_<Title>.ipynb` | `notebooks/12_LiF_Diabatic_Crossing.ipynb` |
| 5 | **MkDocs user page** | `docs/user/<slug>.md` | `docs/user/lif_diabatic_crossing.md` |
| 6 | **Automated tests** | `tests/test_<slug>.py` & `tests/test_<slug>_console_registration.py` | `tests/test_lif_diabatic_crossing.py`, `tests/test_lif_console_registration.py` |
| + | **Web Console registration** | `phatpsy/api/app.py` (`CONSOLE_DIABATIC_EXAMPLES` or `CONSOLE_TUTORIAL_EXAMPLES`) | `lif_diabatic_crossing` |

---

## 2. Artifact-by-Artifact Pattern

### 2.1 Reference YAML Deck(s) (`examples/`)

- **YAML-first & round-trip clean:** Every deck must parse and round-trip cleanly via `CalculationDeck.from_yaml()` / `CalculationDeck.to_yaml()`.
- **LVB-first:** Lead with `method: localized_vb` or `masked_vb`. If a heritage `phatpsy_scf` deck (`examples/n2.yaml`, `examples/NO.yaml`, etc.) also exists, keep it clearly labeled as a comparison deck.
- **Explicit, self-consistent inputs:**
  - Set `control.default_basis` equal to the per-atom `basis` used in `geometry:`.
  - Document `net_spin` (and `physical_net_spin` for open-shell systems like NO).
  - Standardize atom IDs, bond lengths (Bohr), and molecular plane across deck, notebook, docs, and Console.
  - Keep `examples/` decks top-level so `GET /api/v1/examples` exposes them automatically (`examples/backup_yaml/` is excluded).
- **Document harmless equivalences:** If a generator passes a slightly different key than the reference deck (e.g., LiF's ionic deck sets `vb_wavefunction: cas` and `max_cycles: 400`, while the generator sets `ionic_method: "pp"` and `maxiter: 200`), verify mathematical equivalence (here: 0-active-orbital closed-shell singlet), record it in `provenance.solver_config.non_default_settings`, and state it explicitly in the docs and notebook.

### 2.2 Generator Script & Dataset JSON (`tools/` & `data/diagnostics/`)

- **Computed, never stored:** Generate every reported number from an active calculation path; never hand-edit dataset JSONs or copy target constants.
- **Pin single-threaded BLAS/OpenMP:** Set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `OMP_NUM_THREADS` to `"1"` at the top of the script (before importing NumPy/SciPy) for deterministic cross-backend numerics.
- **Required top-level metadata:**
  - `title` and `description` — put the **full framing caveat** (method limits, basis choice, expected systematic offset vs. experiment/FCI) inside `description` so the Web Console and HTML scrubber display it automatically.
  - `synthetic: false` (for real calculations).
  - `provenance` containing `reference_decks`, `method`, `basis`, `solver_config`, and `non_default_settings`.
  - For notebook prestash caches (not `diabatic_series`), label `artifact_role: "notebook_demonstration_stash"` with an explicit `demonstration_spec` (`method`, `mask_hops`, `guard`, `basis`).
- **Crossing / scan datasets:** Validate against `phatpsy.diabatic_series.validate_diabatic_series()` and store `diabatic_crossing_bohr`, `minimum_adiabatic_gap`, and per-point `point_status[*]` (including `converged` and `obstructed` flags).

### 2.3 Read-First Jupyter Notebook (`notebooks/`)

- **Standard header (Cell 0 markdown):**
  1. Title and concise `*Audience:*` / `*Execution:*` line (read-first, committed outputs, `PHATPSY_RERUN_LONG_CELLS=1` gating, no Fortran-in-browser).
  2. Physical motivation and **first-use definitions** of VB-specific terms in MO/CI language (e.g., diabatic vs. adiabatic, ionic vs. covalent structures, spin-coupling / `pp` vs. RHF/UHF, NOCI weights, `domain_mode`, `vb_orbital_specs` `inactive` vs. `active`).
  3. Blockquote showing how to open the rung in the local **PHATPSY Console** (`phatpsy serve --host 127.0.0.1 --port 8000`).
- **Standard setup cell (Cell 1 code):**
  - Pin BLAS/OMP threads to `1`.
  - Use the upward-walk `REPO_ROOT` anchor so notebooks copied into `notebooks/personal/` still locate `examples/` and `data/`:
    ```python
    from pathlib import Path
    import sys

    _here = Path.cwd().resolve()
    REPO_ROOT = next(p for p in (_here, *_here.parents) if (p / "phatpsy").is_dir())
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    ```
  - Read `RERUN_LONG_CELLS = os.environ.get("PHATPSY_RERUN_LONG_CELLS", "0") == "1"` and gate cells taking > 60 s behind it (defaulting to the committed JSON).
- **Load canonical decks:** Parse `examples/<System>_localized_vb.yaml` with `CalculationDeck.from_yaml()` instead of constructing inline decks.
- **Required closing sections:**
  - **Numerical Reproducibility & Tolerances** (matching the regression test's tolerance table).
  - **Check Your Understanding (Exercises):** 3–4 short conceptual/quantitative questions with collapsible `<details><summary>Answer</summary>...</details>` blocks and an optional Python invariant self-check.
- **Commit outputs & register:** Commit populated outputs for 100% of code cells. Update `notebooks/README.md` (exact cell count, headline numbers, caveat) and append the notebook path to `.github/workflows/notebooks.yml`.

### 2.4 MkDocs User Page (`docs/user/`)

Structure every rung page with these sections in order:

```text
# <System>: <Short Descriptive Title>
1-2 sentence physical hook (with equilibrium/reference geometry in Bohr).
!!! tip "Open in the PHATPSY Console"  (exact phatpsy serve + dropdown steps)

## Included Files                      (table mapping Role -> repo-relative path)
## Why <VB Concept> Works Here         (MO/CI-to-VB translation table; define terms at first use)
## Basis Set & Method Framing          (table + !!! info caveat admonition with full offset)
### Headline Computed Quantities       (bullet list matching dataset to displayed precision)
## Numerical Reproducibility & Tolerances  (table of checks, tolerances, and mechanisms)
## Quick Usage                         (bash regeneration command + python load/inspect snippet)
## Check Your Understanding            (2-4 questions with ??? note "Answer" collapsibles)
```

Wire the new page into:

1. `mkdocs.yml` (`nav:` under `User Manual:`).
2. `docs/user/tutorials/index.md` (Available Now table, plus caveat if featured).
3. `docs/user/index.md` (Document Map).

Remember the documentation rules enforced by `tools/lint_docs.py` and `tests/test_docs_examples.py`:

- Use MkDocs `!!!` / `???` admonitions (never GitHub-style `> [!NOTE]`).
- Put language tags on every fenced code block.
- Never use local machine `file` URLs or `../../` links escaping `docs/` (use inline code spans or GitHub permalinks).
- Keep user-facing prose **provenance-clean** — no `PR #<n>`, `ROADMAP`, `Stage <n>`, `Phase <n>`, or stale "follow-up PR" notes.

### 2.5 Web Console Registration (`phatpsy/api/app.py`)

Choose the registry that matches the rung:

- **`CONSOLE_DIABATIC_EXAMPLES`** (for two-state crossing scans backed by a `diabatic_series` JSON):
  - Keys: `id`, `title`, `dataset`, `default_deck`, `reference_decks` (mapping state labels to `examples/*.yaml`).
  - `/console/diabatic-examples?id=<id>` returns `diabatic_crossing_bohr`, `minimum_adiabatic_gap`, `provenance`, and `description`; `/console/diabatic-viewer?id=<id>` renders the scrubber with the `caveat-banner` automatically populated from `description`.
- **`CONSOLE_TUTORIAL_EXAMPLES`** (for single-point, open-shell, reaction-path, or OO correlation rungs):
  - Keys: `id`, `rung`, `title`, `default_deck`, `reference_deck`, optional `legacy_deck`, `recommended_endpoint`, `basis`, geometry metadata, `spin_note` (include caveat / OO guidance here), optional `oo_yaml_only: true`, and `docs_path`.
- **Security & OpenAPI invariant:** All `/console/*` routes must keep `Depends(require_principal)` and `include_in_schema=False` so the 25 `/api/v1` OpenAPI operations stay unchanged.

### 2.6 Automated Tests (`tests/`)

Split tests into two focused files:

1. **`tests/test_<slug>.py` (scientific & schema regression):**
   - Reference YAML deck(s) exist, match expected settings, and round-trip through `CalculationDeck`.
   - Dataset JSON validates strictly (`synthetic is False`, `provenance`, `non_default_settings`, schema check).
   - Independent physical-invariant / oracle check (e.g., exact $2 \times 2$ Löwdin + `eigh` with magnitude-scaled ULP tolerance `max(1e-12, 128 * eps * |scale|)`).
   - Fast live single-point regeneration against the committed JSON using **mechanism-backed** cross-BLAS tolerances (see [Contributing & Workflow](contributing.md#exact-vs-mechanism-backed-tolerances)). Never assert exact `==` across Accelerate and OpenBLAS.
   - Visualizer payload/HTML renders cleanly and the notebook file is valid `nbformat >= 4` JSON.
2. **`tests/test_<slug>_console_registration.py` (Console & surface-parity wiring):**
   - Registry entry lists and validates via `TestClient(create_app(...))`; reference decks resolve through `/api/v1/examples`; unknown/traversal IDs return `404`.
   - Viewer HTML (if applicable) renders expected markers, `caveat-banner`, and headline value.
   - Auth seam (`require_principal` returns `401` on rejecting provider) and OpenAPI operation count (`25`) remain unchanged.
   - Surface-parity assertions verifying `console.js`, `docs/user/<slug>.md`, and `notebooks/<NN>_*.ipynb` contain key caveat tokens, tolerance values, and `phatpsy serve` (and no stale `"follow-up"` text).

---

## 3. Hardening & Synchronization Checklist (Stages 2–5)

Copy this checklist into each stage PR description and verify every box before requesting review:

```text
- [ ] Preflight: branch rebased onto latest origin/master; no unmerged base dependency.
- [ ] Inputs identical across YAML deck(s), generator, dataset provenance, notebook, docs, and Console (any equivalent override documented in non_default_settings, docs, and notebook).
- [ ] Numbers match the committed dataset to every displayed decimal place across docs, notebook, README, and Console.
- [ ] No numeric drift: live single-point regeneration passes without loosening tolerances; any tolerance is paired with its numerical mechanism.
- [ ] Tolerance mechanism documented in both the regression test and the user-facing docs page & notebook.
- [ ] Framing caveat (basis choice, method limit, systematic offset vs. experiment/reference) is visible on every surface: dataset description, Console, HTML viewer, notebook, docs page, tutorials index, and notebooks/README.md.
- [ ] Pedagogy pass: written for HF/DFT/CI/PT/CC readers new to VB; VB terms defined at first use; exercises/checks included with answers.
- [ ] Execution claims honest: read-first notebooks with 100% populated outputs; no Fortran-in-browser claims.
- [ ] Provenance-clean: tools/lint_docs.py passes (no PR #, ROADMAP, Stage, Phase, or stale follow-up notes in user-facing prose/notebook markdown).
- [ ] Local verification green:
      - .venv/bin/python tools/lint_docs.py
      - .venv/bin/python tools/check_tutorial_sync.py --verbose
      - PYTHONPATH=. .venv/bin/pytest tests/test_<slug>*.py tests/test_docs_examples.py tests/test_tutorial_sync.py -v
      - .venv/bin/mkdocs build --strict
```
