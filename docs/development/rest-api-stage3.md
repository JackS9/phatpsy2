# REST API Stage 3 — Remaining Compute Endpoints

This short note documents the Stage 3 surface implemented in
`phatpsy/api/routes_stage3.py` (plan of record:
`docs/development/rest-api-implementation-plan.md`). Full user documentation
(`docs/user/api/`) lands in Stage 6.

## Stage 3 Surface (9 New Routes; 25 Total)

| Method & Path | Wraps | CLI-Mirrored Defaults / Notes |
| :--- | :--- | :--- |
| `POST /api/v1/neb` | `phatpsy.neb.neb_search` | Two decks (`initial`, `final`); `images=7`, `spring=0.1`, `max_iter=40`, `force_tol=0.003`, `climb=True`, `warm_restart=True`; provenance carries `initial_deck_hash` and `final_deck_hash` |
| `POST /api/v1/md` | `phatpsy.md.run_md` | `steps=50`, `dt=0.5`, `temp=300`, `thermostat="nve"`, `tau=50` |
| `POST /api/v1/freq` | `phatpsy.vibrations.compute_vibrations` | `step=0.005`, `method="central"`, `temp=298.15`, `pressure=1.0`, `no_project=False` |
| `POST /api/v1/irc` | `phatpsy.irc.compute_irc` | `step=0.1`, `max_steps=40`, `direction="both"`, `grad_tol=1e-3`, `diff_step=0.005` |
| `POST /api/v1/dimer` | `phatpsy.dimer.dimer_search` | Accepts `deck` or completed `neb_job_id`; `dimer_dist=0.005`, `max_cycles=40`, `force_tol=1e-3`, `rot_tol=1e-3` |
| `POST /api/v1/eom` | `phatpsy.eom.compute_eom` | `spacing=0.25` (CLI default), `temp=298.15`, `probe_wavelengths="589.3,632.8"` |
| `POST /api/v1/chemisorption` | `phatpsy.chemisorption.*` | `mode` in `energy\|sites\|vib\|scls\|all` (default `energy`), `site="top"`, `lattice=4.71`, `atom="Ni1"`, `c4v=False` |
| `POST /api/v1/cube` | `phatpsy.volumetric.compute_grid` + `visualize_grid` | `spacing=0.2`, `padding=3.0` (CLI defaults); async job with `deck`, sync `200` download/viewer with `job_id` |
| `POST /api/v1/decompose` | `phatpsy.energy_decomposition.decompose_total_energy` | `deck` or `system_name` (`CO/Ni(100)`, `NO/Ni4Ni9(100)`) + explicit `z_bohr`; `method` in `exact_joint_pk\|model_potential`; ASCII + TeX tables + sum-rule residual |

## `/cube` Dual Forms

- **Fresh evaluation (`deck`):** Submits an async `202` job that runs the deck,
  computes the requested volumetric grid, writes `<data-dir>/results/<job_id>.cube`,
  and stores `cube_file` and `viewer_html` in the job result.
- **Stored download/viewer (`job_id`):** Answers synchronously (`200`) for a
  completed `/vb` (with `cube: true`) or `/cube` job:
  - `?format=cube` or `Accept: text/plain` returns raw `.cube` bytes.
  - `?format=html` or `Accept: text/html` returns the Three.js HTML viewer.
  - Missing or unfinished jobs return structured `404` / `409` errors.

## `/decompose` Input & Report Isolation

`/decompose` accepts either a YAML/JSON `deck` or a named validation system
(`system_name` + required `z_bohr`). It never reads committed Stage 4/5
diagnostic reports at runtime.

## Cancellation on Long Jobs

All Stage 3 async endpoints use the Stage 2 `JobManager` cancellation contract:
`DELETE /api/v1/jobs/{job_id}` removes `queued` jobs before they start, marks
`running` jobs `cancelled` and discards their result on completion, and deletes
records and on-disk result files for terminal jobs.
