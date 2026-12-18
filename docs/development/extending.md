# Extending PHATPSY 2.0

This guide covers the standard extension points in PHATPSY 2.0, grounded in existing repository conventions.

---

## 1. Adding a Calculation Method or Post-VB Option

Every calculation must remain **YAML-first**: any new option must round-trip cleanly through `CalculationDeck.from_yaml()` and `CalculationDeck.to_yaml()`.

1. **Schema (`phatpsy/schema.py`):** Add typed fields and conservative defaults to `ControlConfig` (new post-VB correlation options should be **opt-in / defaults-off**; note that `mc_pdft_functional` and `pt2_method` are mutually exclusive).
2. **Implementation & Driver Dispatch:**
   - Implement the core logic in a focused module under `phatpsy/` (for example, `phatpsy/mc_pdft.py` or `phatpsy/pair_domain_pt2.py`).
   - Wire dispatch in `phatpsy/vb_driver.py` (`LocalizedVBDriver`, for `localized_vb` / `masked_vb`) or `phatpsy/driver.py` (`PhatpsyDriver`, for heritage `phatpsy_scf`).
   - If you add or change a Fortran kernel: place the `.f90` module in `src/`, append it in dependency order to `MODERN_F90_MODULES` in `CMakeLists.txt`, update `src/_phatpsy_core.pyf` and the type stub `_phatpsy_core.pyi`, and rebuild via `./make_build_test.sh`.
3. **CLI & REST API:**
   - Expose flags in `phatpsy/cli.py` where appropriate.
   - Expose request fields in `phatpsy/api/routes.py`, `routes_stage2.py`, or `routes_stage3.py` and regenerate `docs/user/api/reference.md` via `phatpsy/api/openapi_docs.py`.
4. **Documentation & Tests:**
   - Document the option in `docs/user/` in the same PR (linking to generated references rather than duplicating field tables from `tools/docs_gen.py`).
   - Add an independent oracle or physical-invariant test in `tests/` (never compare against constants copied from your own implementation).

---

## 2. Adding a Tutorial / Example Rung (LiF Template)

Use the [LiF Diabatic vs. Adiabatic Crossing](../user/lif_diabatic_crossing.md) example as the template for adding a new worked example or tutorial rung. For the full six-artifact contract, Console/test patterns, and copy-paste hardening checklist (for Stages 2–5), see the dedicated **[Tutorial Rung Template](tutorial_rung_template.md)**. Keep all six artifacts synchronized:

1. **Reference YAML deck(s) in `examples/`** — e.g. `examples/LiF_ionic_localized_vb.yaml` and `examples/LiF_covalent_localized_vb.yaml`.
2. **Generator script in `tools/`** — e.g. `tools/generate_lif_diabatic_series.py` so the dataset can be reproduced from scratch.
3. **Validated dataset JSON in `data/diagnostics/`** — e.g. `data/diagnostics/lif_diabatic_series.json`.
4. **Read-first Jupyter notebook in `notebooks/`** — e.g. `notebooks/12_LiF_Diabatic_Crossing.ipynb` with committed cell outputs (and `PHATPSY_RERUN_LONG_CELLS=1` gating for cells > 60 s). Register it in `notebooks/README.md` and in the `NOTEBOOKS` list inside `.github/workflows/notebooks.yml`.
5. **MkDocs user page in `docs/user/`** — e.g. `docs/user/lif_diabatic_crossing.md`, added to `mkdocs.yml` navigation and linked from [Tutorial & Examples](../user/tutorials/index.md) and the [User Manual](../user/index.md) Document Map.
6. **Automated regression test in `tests/`** — e.g. `tests/test_lif_diabatic_crossing.py`, validating schema integrity, closed-form/invariant checks, and live regeneration within documented tolerances.

!!! tip "Tutorial Audience"
    Write tutorial prose for **chemists and materials scientists familiar with HF, DFT, CI, PT, or CC**, not valence-bond specialists. Introduce VB-specific concepts (`valence_config`, domain modes, diabatic structures, NOCI weights) in plain, comparative terms.

---

## 3. Registering a Web Console Built-In Example

The local Web Console (`phatpsy serve`, `http://127.0.0.1:8000/`) exposes examples in two ways:

- **Standard YAML decks (automatic):** Any top-level `*.yaml` file placed in `examples/` is returned by `GET /api/v1/examples` and appears in the **1. Deck Editor** dropdown. Files inside `examples/backup_yaml/` are intentionally excluded.
- **Curated diabatic-crossing examples (explicit registration):** Add an entry to `CONSOLE_DIABATIC_EXAMPLES` in `phatpsy/api/app.py` specifying:
  - `id` — unique string identifier (e.g. `"lif_diabatic_crossing"`).
  - `title` — display label in the **Diabatic Crossing Examples** group.
  - `dataset` — repo-relative path to the validated `diabatic_series` JSON.
  - `default_deck` — filename under `examples/` loaded into the Structure Viewer.
  - `reference_decks` — mapping of state labels to repo-relative YAML deck paths.

  Verify the entry through `GET /console/diabatic-examples`, `GET /console/diabatic-examples?id=<id>`, and `GET /console/diabatic-viewer?id=<id>`, and add a registration test following `tests/test_lif_console_registration.py`.

### Logo & Brand Asset Convention

`docs/assets/` holds both static PNG/SVG/ICO logos and animated busy assets:

- **Static logo by default:** Use `phatpsy-logo-64.png` (or its sized variants) for navigation bars, headers, and documentation pages (`mkdocs.yml` sets `theme.logo: assets/phatpsy-logo-64.png`).
- **Animated assets for busy/transition states only:** `phatpsy-logo-animated-256.webm` and `phatpsy-logo-animated-160.gif` are reserved strictly for active busy/transition indicators (as in `phatpsy/api/console/index.html`). Never use animated logos as landing-page decoration.

---

## 4. Datasets, Generators, Provenance & Honest Framing

- **Computed, never stored (anti-circularity):** Every committed dataset and reported physical quantity must be produced by an active calculation path (`tools/generate_*.py`), never hand-edited or calibrated against a test target.
- **Protected basis-set files:** Never hand-edit `phatpsy/data/*.json` (`clementi_sto.json`, `thakkar_sto.json`, `adf_sto.json`). Update them only by rerunning `phatpsy/ingest_clementi.py`, `phatpsy/ingest_thakkar.py`, or `phatpsy/ingest_adf.py` and committing the regenerated JSON alongside the ingest change.
- **Provenance metadata:** Include a `provenance` object recording `solver_config`, any `non_default_settings`, and the generating script/commit. For notebook demonstration prestashes under `data/diagnostics/`, label them `artifact_role: "notebook_demonstration_stash"` with an explicit `demonstration_spec` (`method`, `mask_hops`, `guard`, `basis`) so they remain distinct from frozen validation baselines.
- **Honest framing:** State method limits and systematic deviations openly alongside headline numbers. For example, `data/diagnostics/lif_diabatic_series.json` records a `description` explaining that uncorrelated `ADF-DZ` LVB places the LiF crossing at $R_c = 6.764\text{ Bohr}$ rather than the experimental $\sim 13.7\text{ Bohr}$ because it omits $\sim 2.1\text{ eV}$ of differential dynamic correlation in $\text{F}^-$. Including that `description` ensures the Console and standalone HTML scrubber surface the caveat automatically.
