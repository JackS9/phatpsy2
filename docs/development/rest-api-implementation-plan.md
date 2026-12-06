# REST API + WebMO-like Front End — Implementation Plan

**Status: COMPLETED (2026-12-05 — Stages 1–6: `ac6af33`, `34c5984`, `dfd20b8`, `056ef0d`, `22dbd15`, Stage 6 SHA recorded on merge)**
**Implements:** the approved API design note
(`~/workspace/goals/rest-api-and-webmo-like-front-end-for-phatpsy-2-0/files/api-design-note.md`,
approved Dec 3, 2026 with rulings on all seven open questions — see §6).
**Scope:** Phase 1 — REST API mirroring the CLI over the Python API, job
model, and test console. Phase 2 — WebMO-like front end: hybridized VB
builder, chemisorption model builder, output visualization, job history.
**Parent goal:** PHATPSY 2.0 (goal_a27397a77c18).
**Subgoal:** REST API and WebMO-like front end (goal_cb661da38887).

## §0 Preconditions and working rules

- **Plan of record first.** This plan lands before any API code. Each stage
  runs on its own branch off then-current master, one PR per stage; Jack
  merges each after Lux verifies from the pushed bytes. The next stage starts
  only after the previous merges.
- **Separate worktree; Mac execution.** API development runs on the feature
  branch in the Mac main checkout while no science run is in flight; when a
  science run occupies the main checkout, API work moves to a separate
  worktree. The server must run where the Fortran core is built
  (`_phatpsy_core`, CMake); local-first: Jack's machine or a container.
- **THREADS=1 pinned** for every calculation the API runs, mirroring the
  CLI's determinism rule.
- **Wrapper only, never a rewrite.** The API calls the Python functions the
  CLI handlers already call (`PhatpsyDriver.run_deck`, `run_localized_vb`,
  `optimize_geometry`, `neb_search`, …). No engine behavior is
  re-implemented in the API layer, and no engine file is modified by any
  stage of this plan. If an endpoint needs something the Python API does not
  expose, that is a gap to report — not to fill by copying engine code into
  the API.
- **YAML is the reference input.** An API YAML payload is the same
  `CalculationDeck` the CLI accepts (`phatpsy/schema.py:1417`), not a second
  dialect. JSON is the same deck serialized. URL parameters are the CLI
  flags, nothing more.
- **Two engines, labeled honestly.** The bare CLI run is the legacy
  `phatpsy_scf` driver; `phatpsy vb` is localized VB. The API exposes both
  and labels the legacy one as such. Retired modes stay retired: only `cas`
  on MaskedVB (B1), with the same loud `NotImplementedError` for
  `covalent`/`pp`/`hl`.
- **Docs-first for new surfaces.** The API is a documented surface under the
  manual's verify-against-the-code rule: the OpenAPI schema is generated
  from the routes, and the user docs (Stage 6) carry examples that run as
  written (`tests/test_docs_examples.py` covers them).
- **No PySCF proxy in this plan.** Ruled OUT Dec 3 until a concrete need
  appears. No proxy code, no proxy routes, no proxy docs in any stage.
- **Auth is a seam, not a feature, in this plan.** Single-user local first.
  The API carries a FastAPI auth dependency that currently allows all local
  requests and is shaped to accept OAuth2 later (Client Credentials for the
  web frontend, Authorization Code + PKCE for console users via Google SSO).
  No OAuth2 implementation in any stage.
  Jack has implemented OAuth2 (all grant types) in Django REST Framework
  and is fluent in OpenAPI/Swagger UI — shape this seam so Client Credentials
  and Authorization Code + PKCE plug in cleanly later, not as a throwaway stub.
- **Storage behind an interface.** Job retention has no policy yet, but one
  is assumed ("bring your own storage" — a cloud service — and possibly
  "bring your own compute" via DockerHub later). The phase-1 job store
  (SQLite) therefore sits behind a storage interface a cloud backend can
  replace, and the server stays container-ready (a `Dockerfile` already
  exists; FastAPI + uvicorn join its pip install list in Stage 1).
- **No new CI workflow in this plan.** API tests run in the existing suite
  (`make_build_test.sh`, `PYTHONPATH=. pytest tests/`). The manual-dispatch
  notebook workflow (notebook-refresh plan, Stage 6) is a different job.
- **Never touch the Phase 18 branch or its data.** This plan is
  master-track work only.

## §1 What the plan covers (from the approved design note)

The endpoint map — one route per CLI command, same defaults (design note §3):

| CLI command | Python function | REST route |
|---|---|---|
| `phatpsy <deck>` (bare run) | `PhatpsyDriver.run_deck` | `POST /api/v1/calculations` |
| `phatpsy vb` | `run_localized_vb` | `POST /api/v1/vb` |
| `phatpsy scan` / `pes` | `scan_1d` / `scan_2d` | `POST /api/v1/scan` |
| `phatpsy opt` | `optimize_geometry` | `POST /api/v1/opt` |
| `phatpsy neb` | `neb_search` | `POST /api/v1/neb` |
| `phatpsy md` | `run_md` | `POST /api/v1/md` |
| `phatpsy freq` | `compute_vibrations` | `POST /api/v1/freq` |
| `phatpsy irc` | `compute_irc` | `POST /api/v1/irc` |
| `phatpsy dimer` | `dimer_search` | `POST /api/v1/dimer` |
| `phatpsy eom` | `compute_eom` | `POST /api/v1/eom` |
| `phatpsy chemisorption` | `evaluate_chemisorption_energy`, `scan_lateral_chemisorption_pes`, `compute_chemisorption_vibrational_shift`, `compute_surface_core_level_shifts` | `POST /api/v1/chemisorption` |
| `phatpsy cube` | `compute_grid` | `POST /api/v1/cube` |
| `phatpsy supercell` | `PeriodicCell.build_supercell`, `build_slab`, `attach_adsorbate` | `POST /api/v1/supercell` |
| `phatpsy assemble` | `HybridAssembler` | `POST /api/v1/assemble` |
| `phatpsy build` | deck from XYZ | `POST /api/v1/build` |
| `phatpsy convert` | deck format conversion | `POST /api/v1/convert` |
| `phatpsy elements` | basis library inspection | `GET /api/v1/elements`, `GET /api/v1/elements/{symbol}` |
| (new) `decompose_total_energy` | `energy_decomposition.py:418` | `POST /api/v1/decompose` |
| (new) | — | `GET /api/v1/examples`, `GET /api/v1/jobs`, `GET /api/v1/jobs/{id}`, `DELETE /api/v1/jobs/{id}`, `GET /api/v1/health`, `GET /api/v1/version` |

Response contract (design note §2): JSON by default (the same shape the CLI
writes with `-o` / `--json-stdout`); YAML on `Accept: application/yaml` or
`?format=yaml`; HTML on `Accept: text/html` or `?format=html` (a rendered
report — a view of the JSON, never a second result — built on the existing
standalone Three.js viewers in `visualizer.py`). Errors carry a stable `code`,
a plain-language `message`, and the offending deck field on validation errors
(422 names the field). Every response carries provenance: method, basis, deck
hash, engine version, build commit. Compute endpoints are jobs (`202` +
`job_id` + `status_url`, poll `GET /jobs/{id}`); the instant operations
(`convert`, `elements`, `build`, `supercell`, `assemble`) answer
synchronously.

## §2 Stages

### Stage 1 — Skeleton, response contract, sync endpoints *(PR #48, merged as `ac6af33`)*
- New package `phatpsy/api/` (routes, response negotiation, error contract)
  plus the server entry point as a CLI subcommand: `phatpsy serve
  [--host] [--port]` launching uvicorn on the FastAPI app (one entry point,
  mirroring the CLI — no second binary).
- Response contract from §1 (JSON/YAML/HTML + error shape + provenance) and
  the OpenAPI schema generated from the routes.
- Sync endpoints: `GET /elements[/{symbol}]`, `GET /examples` (bundled
  decks from `examples/`), `POST /convert`, `POST /build`,
  `POST /supercell`, `POST /assemble`, `GET /health`, `GET /version`.
- Storage interface (behind which the Stage 2 SQLite store sits) and the
  auth seam (a FastAPI dependency, currently allow-all local).
- Dependencies: FastAPI + uvicorn (+ httpx for tests) added to the
  `Dockerfile` pip install list; document the local install for the Mac dev
  environment. (There is no runtime `requirements.txt` — the `Dockerfile` is
  the dependency list.)
- Gate: `phatpsy serve` starts locally; every Stage 1 endpoint answers with
  the contracted shape; OpenAPI schema lists exactly the Stage 1 routes;
  `make_build_test.sh` green; `lint_docs.py` 0 issues; diff confined to
  `phatpsy/api/` + `Dockerfile` + `phatpsy/cli.py` (the `serve` subcommand
  only) + tests + docs. No engine changes.

### Stage 2 — Job model + core compute endpoints *(PR #49, merged as `34c5984`)*
- Job model: `POST` returns `202` with `{job_id, status_url, created_at}`;
  `GET /jobs`, `GET /jobs/{id}` (`queued|running|done|failed`, progress,
  `result_url`, `error`), `DELETE /jobs/{id}` (cancel + remove).
  SQLite job store behind the Stage 1 storage interface, holding the input
  deck as received, status, progress, and result path. A worker runs
  calculations with `THREADS=1`.
- Core compute endpoints: `POST /calculations` (legacy driver, labeled),
  `POST /vb` (localized VB, incl. the `--cube` density export),
  `POST /scan` (1D + 2D), `POST /opt`.
- Gate: a job runs end-to-end (submit → poll → result); the result JSON is
  the same shape the CLI writes for the same deck; **CLI parity**: the same
  deck run through the CLI and through the API gives the same `total_energy`
  (asserted in tests); cancellation works; `make_build_test.sh` green;
  `lint_docs.py` 0 issues; diff confined to `phatpsy/api/` + tests + docs.

### Stage 3 — Remaining compute endpoints *(PR #51, merged as `dfd20b8`)*
- `POST /neb` (two decks: `initial`, `final`), `POST /md`,
  `POST /freq`, `POST /irc`, `POST /dimer`, `POST /eom`,
  `POST /chemisorption`, `POST /cube` (`.cube` download or HTML viewer),
  `POST /decompose` (term table with ASCII + TeX labels, per the
  energy-decomposition tool's dual-format contract).
- Gate: every endpoint from the §1 table exists and answers; CLI parity
  asserted per endpoint (same deck → same result as the CLI, within the
  endpoint's natural tolerance — exact for single points, trajectory-shape
  for MD/NEB); `make_build_test.sh` green; `lint_docs.py` 0 issues; diff
  confined to `phatpsy/api/` + tests + docs.

### Stage 4 — Console, phase 1 (test console) *(PR #52, merged as `056ef0d`)*
- Single page, served by the API app from inside the repo: deck editor (YAML
  text area + examples dropdown from `GET /examples` + validate button that
  parses and schema-checks without calculating); run panel (endpoint picker
  + the CLI flags as form fields); live job-status line polling
  `GET /jobs/{id}`; results table; download buttons for the result JSON and
  YAML; the existing Three.js viewer embedded for the structure
  (`visualize_deck` HTML) and for grids (`visualize_grid`).
- The console shows the exact request it sent, so a console run is
  reproducible from the CLI. Every console field maps to a CLI flag or a deck
  field — nothing invented.
- Gate: the console exercises every §1 endpoint against a local server; a
  console run reproduces from the CLI using the shown request;
  `make_build_test.sh` green; `lint_docs.py` 0 issues; diff confined to
  `phatpsy/api/` (console static files) + tests + docs.

### Stage 5 — Phase 2 builders *(PR #53, merged as `22dbd15`)*
- **Hybridized VB builder**: the web-facing incarnation of the graphical
  builder subgoal (goal_bee84a65390d) — click-to-build from hybridized atoms,
  embedding the interaction the CLI's `assemble --interactive` already
  launches, exporting the resulting deck through `POST /assemble`. Keep
  aligned with the graphical-builder goal; do not build a second builder.
  This stage starts only when the graphical builder's atom representation is
  available to reuse — the stage execution prompt states whether that
  condition is met or the stage proceeds on the assembler's existing
  interactive mode.
- **Chemisorption model builder**: slab picker (element, Miller index,
  layers, repeat) + adsorbate picker (molecule, site, height, tilt) driving
  `POST /supercell`, then `POST /chemisorption` on the built deck.
- Gate: a builder session produces a deck the CLI accepts and the API runs;
  the chemisorption builder's deck matches a `phatpsy supercell` deck for
  the same inputs; `make_build_test.sh` green; `lint_docs.py` 0 issues; diff
  confined to `phatpsy/api/` + tests + docs.

### Stage 6 — Phase 2 output visualization + job history + docs + closeout *(this PR — SHA recorded on merge)*
- Output visualization: cube isosurfaces, PES curves, NEB profiles, MD
  trajectories, normal modes — embedding the five standalone HTML
  generators already in `visualizer.py` against job results. Feeds from the
  output-visualization goal's grid evaluator + cube-file interchange.
- Job history: past jobs with their stored decks and results, re-runnable
  with one click.
- User docs: `docs/user/api/` — endpoint reference generated from the
  OpenAPI schema plus worked examples that run as written (covered by
  `tests/test_docs_examples.py`). The manual's verify-against-the-code rule
  applies.
- Closeout: this plan marked COMPLETED with the six stage SHAs; ROADMAP
  item checked with metrics + provenance.
- Gate: every documented example runs as written; job history re-runs a past
  job to the same result; `make_build_test.sh` green; `lint_docs.py` 0
  issues; diff confined to `phatpsy/api/` + tests + `docs/user/api/` + plan
  + ROADMAP.

## §3 Common gates (every stage)

- `make_build_test.sh` green (THREADS=1); `tools/lint_docs.py` 0 issues.
- One branch + one PR per stage; Jack merges after Lux verifies from pushed
  bytes; the next stage starts only after the previous merges.
- New tests in `tests/test_api_*.py` (FastAPI `TestClient`); no existing test
  relaxed, no engine file touched, no CLI behavior changed except the `serve`
  subcommand added in Stage 1.
- Any numerical shift to a shipped result is a tabulated deviation needing
  Jack's sign-off, never absorbed. (The API wraps the same functions, so no
  shift is expected — the CLI-parity gate exists to prove it.)
- The plan doc is NOT added to the `mkdocs.yml` nav.

## §4 Decisions (ruled by Jack, Dec 3, 2026 — do not re-pose)

1. Framework: FastAPI (as recommended in the design note).
2. Hosting: local-only (his machine / a container) for phase 1.
3. Auth: single-user local first; OAuth2 later (Client Credentials for the
   web frontend, Authorization Code + PKCE for console users via Google
   SSO). This plan builds the seam only.
4. Sync/async split: as in the design note §3 (instant operations sync,
   compute endpoints as jobs).
5. PySCF proxy: OUT until a concrete need appears.
6. Console location: in the repo, served by the API app.
7. Job retention: no policy yet, but assume one — "bring your own storage"
   (cloud service), possibly "bring your own compute" (backend via
   DockerHub) later. Storage stays behind an interface from Stage 1.

## §5 Exclusions

- No PySCF proxy (see §4.5). No OAuth2 implementation (seam only, §0).
- No hosted deployment, no multi-user support, no billing.
- No engine changes, no CLI behavior changes (except `serve`), no changes to
  the Phase 18 branch or data.
- No re-running science. No notebook work (separate plan).
- The graphical builder's atom representation is a dependency of Stage 5,
  not a deliverable of this plan.
