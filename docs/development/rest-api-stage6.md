# REST API Stage 6 — Output Visualization, Job History, User Docs, and Closeout

Stage 6 is the final stage of `docs/development/rest-api-implementation-plan.md`.
It completes Phase 2 of the browser console, adds user-facing REST API
documentation under `docs/user/api/`, and closes the plan and `ROADMAP.md`
while keeping the OpenAPI schema at the exact 25 `/api/v1` routes and leaving
all engine files untouched.

## 1. Output Visualization

- **`GET /console/job-viz?job_id=...&kind=...`** (`include_in_schema=False`,
  `Depends(require_principal)`): loads a completed job's stored result and
  renders it through the four existing standalone HTML generators in
  `phatpsy/visualizer.py`:
  - `kind=grid` → `visualize_grid` (reconstructed via `VolumetricGrid.from_cube`
    from `/api/v1/cube`'s stored `.cube` file, with fallback to stored
    `viewer_html`).
  - `kind=pathway` → `visualize_pathway` (reconstructed from `/api/v1/neb`'s
    stored `images` and `energies_hartree`).
  - `kind=trajectory` → `visualize_trajectory` (reconstructed from `/api/v1/md`'s
    stored `trajectory` frames and `deck_yaml`).
  - `kind=vibrations` → `visualize_vibrations` (consumes `/api/v1/freq`'s
    stored result JSON directly).
- **PES Curve Gap (Client-Side Plot):** `phatpsy/visualizer.py` has no
  `visualize_scan` / `visualize_pes` generator, and engine files are untouched.
  Instead, `phatpsy/api/console/console.js` renders 1D (`values`, `energies`,
  `coordinate_name`, `min_value`, `min_energy`) and 2D (`values1`, `values2`,
  `energies`, `coord1_name`, `coord2_name`) `/api/v1/scan` results directly as
  an inline SVG plot in `#pes-plot-container`.

## 2. Job History & One-Click Re-Run

- `JobRecord` (`phatpsy/api/storage.py`) adds an optional, backwards-compatible
  `request_json` field (`None` default).
- `SQLiteJobStore._init_schema()` migrates existing SQLite databases in-place
  via `PRAGMA table_info(jobs)` + `ALTER TABLE jobs ADD COLUMN request_json TEXT`
  without dropping or recreating the table.
- All 13 compute endpoints populate `request_json` at job creation, and
  `GET /api/v1/jobs` / `GET /api/v1/jobs/{job_id}` expose `deck_yaml` and
  `request_json`.
- The console's **Job History** table provides **Inspect** (loads stored deck,
  results, and viewer/PES plot) and **Re-run** (POSTs stored `request_json` to
  the stored endpoint and polls the new job; falls back to `deck_yaml` for
  predating single-deck jobs and disables with a tooltip for predating `/neb`,
  `/dimer`, and `/cube` jobs).

## 3. User Documentation & Schema Drift Guard

- `phatpsy/api/openapi_docs.py` generates `docs/user/api/reference.md` from the
  live FastAPI OpenAPI schema at dev time (keeping `tools/docs_gen.py`
  AST-static so the MkDocs build never imports `phatpsy`).
- Added `docs/user/api/getting-started.md`, `docs/user/api/examples.md`, and
  `docs/user/api/reference.md`, wired into `mkdocs.yml` under
  `User Manual -> REST API`.
- `tests/test_api_stage6.py` enforces that every path, method, and required
  request field in `/openapi.json` appears in `docs/user/api/reference.md`.
- `tests/test_docs_examples.py` executes every YAML, Python, and CLI snippet
  across `docs/user/api/`.

## 4. Plan & ROADMAP Closeout

- `docs/development/rest-api-implementation-plan.md` updated with PR #53 SHA
  (`22dbd15`) on Stage 5 and marked **COMPLETED** (Stage 6 merge SHA lands in a
  one-line post-merge touch-up).
- Checked REST API + WebMO-like front end item added to `ROADMAP.md` with stage
  SHAs, 25-route summary, test suite count, and provenance (`PR #47`, `bd764be`).
