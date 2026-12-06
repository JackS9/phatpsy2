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

Once running:

- **Interactive Test Console & Phase-2 Builders:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Live OpenAPI JSON Schema:** `http://127.0.0.1:8000/openapi.json`

For the complete list of all 25 `/api/v1` endpoints, request schemas, and
defaults, see the [REST API Reference](reference.md).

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

## Authentication in Phase 1

!!! note "Local Allow-All Seam"
    In Phase 1 (local execution), every `/api/v1` route and console server
    endpoint routes through `phatpsy.api.auth.require_principal` backed by
    `LocalAllowAllAuthProvider`, so local requests require no credentials while
    keeping a single auth seam for future OAuth2 providers.
