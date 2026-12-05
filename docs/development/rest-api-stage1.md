# REST API Stage 1 — Local Dev Setup & Surface Note

This short note documents the local macOS development install and the Stage 1
surface implemented by `phatpsy/api/` (plan of record:
`docs/development/rest-api-implementation-plan.md`). Full user documentation
(`docs/user/api/`) lands in Stage 6.

## Local macOS Development Install

`Dockerfile` is the runtime dependency list (`fastapi`, `uvicorn`, `httpx` are
installed there alongside the core scientific stack). To enable the REST API
and `TestClient` tests in your local project virtual environment:

```bash
.venv/bin/pip install fastapi uvicorn httpx
```

Launch the server locally (pins `THREADS=1` by default):

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy serve --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is served at `http://127.0.0.1:8000/docs`
and the raw schema at `http://127.0.0.1:8000/openapi.json`.

## Stage 1 Surface (9 Synchronous Routes)

| Method & Path | Wraps | Purpose |
| :--- | :--- | :--- |
| `GET /api/v1/health` | `_phatpsy_core` import check | Server status, Fortran core readiness, pinned thread env |
| `GET /api/v1/version` | `phatpsy.api` metadata | API version, engine version, build commit |
| `GET /api/v1/elements` | `phatpsy.basis.list_available_elements` | Available elements and basis sets |
| `GET /api/v1/elements/{symbol}` | `phatpsy.basis.get_element_basis` | STO basis functions for an element |
| `GET /api/v1/examples` | top-level `examples/*.yaml` only | Bundled decks (excludes `examples/backup_yaml/`) |
| `POST /api/v1/convert` | `CalculationDeck` + `phatpsy.formats` | Format conversion (YAML, JSON, stdin, MOL2, CML, ASE) |
| `POST /api/v1/build` | `phatpsy.builder.build_molecule` | Build a `CalculationDeck` from XYZ text or inline geometry |
| `POST /api/v1/supercell` | `PeriodicCell` / `build_slab` / `attach_adsorbate` | Bulk supercells and surface slabs with optional adsorbate |
| `POST /api/v1/assemble` | `phatpsy.assembler.HybridAssembler` | Hybridized VB structure assembly |

## Response Contract

- **Content negotiation:** JSON by default; YAML via `?format=yaml` or
  `Accept: application/yaml`; HTML report view via `?format=html` or
  `Accept: text/html`.
- **Provenance:** Every response includes `provenance.engine_version` and
  `provenance.build_commit`, plus `method`, `basis`, and `deck_hash` whenever
  applicable (omitted when an endpoint has no deck or basis, such as `/health`).
- **Errors:** Structured `{"error": {"code", "message", "field"?}, "provenance": ...}`
  envelope; HTTP 422 validation errors name the offending input or deck field.
- **Auth & storage seams:** `phatpsy/api/auth.py` (`Principal`, `AuthProvider`,
  `require_principal`) defaults to single-user local allow-all; `phatpsy/api/storage.py`
  (`JobStore`, `InMemoryJobStore`) prepares the interface for Stage 2's SQLite store.
