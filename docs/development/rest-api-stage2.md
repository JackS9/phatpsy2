# REST API Stage 2 — Job Model & Core Compute Endpoints

This short note documents the Stage 2 surface implemented in `phatpsy/api/`
(plan of record: `docs/development/rest-api-implementation-plan.md`). Full user
documentation (`docs/user/api/`) lands in Stage 6.

## Running with Persistent SQLite Storage

`phatpsy serve` stores job metadata in `<data-dir>/jobs.db` (`SQLiteJobStore`,
implementing `phatpsy/api/storage.py::JobStore`) and result JSON/Cube files
under `<data-dir>/results/`. The default data directory is `~/.phatpsy` and can
be overridden with `--data-dir`:

```bash
PYTHONPATH=. .venv/bin/python -m phatpsy serve --host 127.0.0.1 --port 8000 --data-dir ~/.phatpsy
```

No database or result file is ever written inside the repository worktree.

## Stage 2 Surface (7 New Routes; 16 Total)

| Method & Path | Wraps | Response |
| :--- | :--- | :--- |
| `POST /api/v1/calculations` | `PhatpsyDriver.run_deck` (legacy `phatpsy_scf`) | `202` `{job_id, status_url, created_at}` |
| `POST /api/v1/vb` | `run_localized_vb` (with optional `cube: true` density export) | `202` `{job_id, status_url, created_at}` |
| `POST /api/v1/scan` | `scan_1d` / `scan_2d` | `202` `{job_id, status_url, created_at}` |
| `POST /api/v1/opt` | `optimize_geometry` | `202` `{job_id, status_url, created_at}` |
| `GET /api/v1/jobs` | `JobStore.list` | `200` paginated job list + provenance |
| `GET /api/v1/jobs/{job_id}` | `JobStore.get` + result loader | `200` status, progress, `result_url`, inline `result`, `error`, provenance |
| `DELETE /api/v1/jobs/{job_id}` | `JobManager.cancel_or_delete` | `200` cancellation/deletion confirmation |

## Execution & Cancellation Semantics

- **Worker:** FastAPI `BackgroundTasks` running in-process with `THREADS=1`
  pinned (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
  `VECLIB_MAXIMUM_THREADS=1`).
- **Queued cancellation:** `DELETE /api/v1/jobs/{job_id}` on a `queued` job
  removes it from the store before execution begins.
- **Running cancellation:** `DELETE /api/v1/jobs/{job_id}` on a `running` job
  marks it `cancelled` and discards the result when the background task
  finishes (no result file or payload is stored).
- **Terminal deletion:** `DELETE /api/v1/jobs/{job_id}` on a `done`, `failed`,
  or `cancelled` job removes both the SQLite record and its on-disk result file.
