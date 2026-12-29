# REST API Getting Started

PHATPSY 2.0 ships a local-first REST API and browser console built on FastAPI
over the Python API. The server runs calculations with `THREADS=1` pinned and
persists asynchronous job history to SQLite under `~/.phatpsy/jobs.db`.

## Starting the Server

Launch the server and browser console through the single `phatpsy` CLI entry
point:

```bash
phatpsy serve --host 127.0.0.1 --port 8000
```

Pass `--data-dir` to store the SQLite database and job result files in a custom
directory:

```bash
phatpsy serve --host 127.0.0.1 --port 8000 --data-dir ~/.phatpsy
```

In container and cloud deployments, `phatpsy serve` also honors `PORT` (binding
`0.0.0.0:$PORT` automatically when `PORT` is set), `PHATPSY_HOST`,
`PHATPSY_PORT`, and `PHATPSY_DATA_DIR`, and exposes an unauthenticated
liveness probe at `GET /healthz` alongside the authenticated `/api/v1/health`
endpoint.

Once running:

- **Interactive Test Console & Phase-2 Builders:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Live OpenAPI JSON Schema:** `http://127.0.0.1:8000/openapi.json`

For the complete list of all 30 `/api/v1` endpoints, request schemas, and
defaults, see the [REST API Reference](reference.md).

## Web Console

Opening `http://127.0.0.1:8000/` after running `phatpsy serve` launches the
bundled **PHATPSY 2.0 Test Console** (`phatpsy/api/console/index.html`). All
calculations run locally against the same Python API and Fortran 2018 core —
the Fortran engine never executes inside the browser.

Current Console capabilities include:

- **Deck Editor & Built-In Examples:** Load top-level YAML decks from `examples/`
  (via `GET /api/v1/examples`; `examples/backup_yaml/` is excluded), curated
  tutorial entries under **Tutorial Examples** (via `/console/tutorial-examples`,
  including **N2 Dinitrogen Triple Bond (Localized VB)**, **CO Carbon Monoxide
  Dative-π Bond (Localized VB)**, **NO Open-Shell Doublet Radical (X²Π)**, and
  **H2O Orbital-Optimized Dynamic Correlation (OO-MC-PDFT / OO-PT2)**), or
  curated diabatic examples
  under **Diabatic Crossing Examples**, including **LiF Diabatic vs Adiabatic
  Crossing** (loads `examples/LiF_ionic_localized_vb.yaml` alongside its
  interactive diabatic scrubber and framing caveat banner).
- **Run Panel:** Submit async compute jobs to `/api/v1` endpoints, inspect
  status and key results, view the exact JSON request sent, and copy the
  equivalent CLI command.
- **3D Structure Viewer & Job Output Viewer:** Inspect the active deck in an
  embedded Three.js `visualize_deck` viewer, plot 1D PES curves from
  `/api/v1/scan`, view completed volumetric grids, pathways, trajectories, and
  vibrations, and scrub registered diabatic-crossing datasets.
- **Interactive Builders:** **Hybridized VB Builder** (interactive assembler)
  and **Chemisorption Model Builder** (slab + adsorbate setup).
- **Spectator-Atom Library Selector:** Browse owner-scoped and bundled curated
  spectator entries, insert a `library://` reference into the YAML Deck Editor
  (frozen or cycle-0 super-cycle seed), or export a converged atom from a
  completed job. See the [Spectator-Atom Library guide](../spectator_library.md).

!!! note "YAML-Only Options & Unbuilt Console Items"
    Opt-in orbital-optimized dynamic correlation options (`mc_pdft_functional`,
    `mc_pdft_optimize_orbitals`, `pt2_method`, `pt2_orbital_feedback`,
    `mask_hops`) do not yet have dedicated Console form controls; set them
    directly in the YAML Deck Editor. An embedded AI assistant and interactive
    browser Python shell are long-term ambitions, not current Console features.

## First Calls Against a Local Server

Verify server readiness, inspect the element library, and list bundled example
decks using `curl` or any HTTP client:

```bash
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/api/v1/version
curl http://127.0.0.1:8000/api/v1/elements/H
curl http://127.0.0.1:8000/api/v1/examples
```

## Content Negotiation and Provenance

Every `/api/v1` response carries a `provenance` block (`engine_version`,
`build_commit`, and calculation metadata when applicable) and supports JSON
(default), YAML, and HTML output via `?format=yaml` / `?format=html` or the
HTTP `Accept` header:

```bash
curl "http://127.0.0.1:8000/api/v1/version?format=yaml"
```

## Local Execution, Authentication, Storage & Worker Mode

Under the default local execution mode (`PHATPSY_AUTH_MODE=local`,
`PHATPSY_STORAGE_BACKEND=sqlite`, `PHATPSY_ARTIFACT_BACKEND=local`), every
`/api/v1` route and console endpoint routes through
`phatpsy.api.auth.require_principal` backed by `LocalAllowAllAuthProvider`, so
local requests require no credentials.

For cloud deployments (Cloud Run Services + Cloud Run Jobs, Firestore + GCS),
the same server and worker honor environment configuration via `APIConfig.from_env()`:

- **Authentication (`PHATPSY_AUTH_MODE`):** `local` (default), `iap`
  (`IAPAuthProvider` validating `X-Goog-IAP-JWT-Assertion` against
  `PHATPSY_IAP_AUDIENCE` and optional `PHATPSY_ALLOWED_EMAILS`), `api_key`
  (`APIKeyAuthProvider` via `X-API-Key` or `Authorization: Bearer`), or
  `iap_or_api_key` (`CompositeAuthProvider`). Every job is scoped to its
  authenticated `owner_subject`.
- **Job & Artifact Storage:** `JobStore` (`InMemoryJobStore`, `SQLiteJobStore`,
  `FirestoreJobStore`) and `ArtifactStore` (`InMemoryArtifactStore`,
  `LocalArtifactStore`, `GCSArtifactStore`).
- **Quotas & Real Cancellation:** `PHATPSY_MAX_CONCURRENT_JOBS`,
  `PHATPSY_DAILY_JOB_LIMIT`, `PHATPSY_MAX_DECK_BYTES`, and
  `PHATPSY_MAX_JOB_WALL_S` enforce active concurrency, per-owner daily limits,
  deck size ceilings, and worker wall-time bounds; `DELETE /api/v1/jobs/{id}`
  cancels active worker subprocesses (`SIGTERM`/`SIGKILL`) or Cloud Run Job
  executions.
- **Headless Worker Subcommand:** Execute a single persisted job by ID via:

```bash
phatpsy worker --job-id <job_id> --data-dir ~/.phatpsy
```

When `--job-id` is omitted, `phatpsy worker` reads `PHATPSY_JOB_ID` from the
environment.
