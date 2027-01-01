# PHATPSY 2.0 GCP Deployment Plan & Operations Runbook

This document records the production Google Cloud Platform (GCP) deployment of
**PHATPSY 2.0** implementing the Dec 24, 2026 architectural rulings (and Dec 30,
2026 budget/timeout/threading update) under a strict **\$100/month hard cap**
with **\$0 idle compute cost**.

!!! note "Zero-Secret Policy"
    No API keys, tokens, or OAuth credentials are stored in git. All runtime
    secrets live exclusively in Google Cloud Secret Manager
    (`phatpsy-api-keys`).

## 1. Ruling Mapping (Dec 24, 2026)

| Ruling | Implementation |
| :--- | :--- |
| **Compute shape** | Cloud Run Services (`phatpsy-console`, `phatpsy-api`, `min-instances=0`, `PHATPSY_MAX_CONCURRENT_JOBS=5`, `PHATPSY_MAX_JOB_WALL_S=43200`) + Cloud Run Job (`phatpsy-worker`, 4 vCPU / 8 GiB, `--task-timeout=43200s` = 12 hr, `max-retries=0`). Zero external Load Balancer (avoids ~\$18/mo fixed cost). |
| **Worker threading (outside CI)** | CI remains pinned at `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` (`AGENTS.md` §4.6). On `phatpsy-worker`, `OPENBLAS_NUM_THREADS=1` avoids oversubscription inside the 4-thread integral pool while `OMP_NUM_THREADS=4` and `PHATPSY_FCI_THREADS=4` unlock bit-identical OpenMP scaling in `fci_apply_h_act_sym` (recorded in `provenance.where_ran`). |
| **Auth (IAP allowlist + API key)** | `phatpsy-console`: direct Cloud Run IAP (`--iap`) allowing only `jack.a.smith@gmail.com` (`PHATPSY_AUTH_MODE=iap`). `phatpsy-api`: API-key auth (`PHATPSY_AUTH_MODE=api_key`) backed by Secret Manager `phatpsy-api-keys`. |
| **Storage** | Firestore Native `(default)` in `us-central1` (`phatpsy_jobs`, `phatpsy_spectator_library`) + GCS bucket `<PROJECT_ID>-artifacts` (uniform access, public access prevention enforced). |
| **Hard \$100/mo cap & kill switch** | Project-scoped Cloud Billing Budget (\$100 USD/mo; alerts at 50/80/90/100%) → Pub/Sub topic `phatpsy-billing-alerts` → private Cloud Run Service `phatpsy-killswitch`. Stops compute only; storage remains readable. |
| **Storage alerts & lifecycle** | GCS lifecycle (`deploy/gcp/gcs-lifecycle.json`): delete `phatpsy/results/` after 90 days; abort incomplete multipart uploads after 7 days. Cloud Monitoring alert emails when bucket size exceeds 10 GiB. |
| **Container registries** | GitHub Actions (`.github/workflows/container.yml`) continues publishing `ghcr.io/jacks9/phatpsy2` for BYO-cloud users. GCP Artifact Registry (`us-central1-docker.pkg.dev/<PROJECT_ID>/phatpsy`) holds pinned `@sha256:...` digests with a keep-5/14d-untagged cleanup policy. |
| **Provenance (`where_ran`)** | Every API response and worker result includes `provenance.where_ran` (`venue`, `blas_backend`, `threads_env`, `build_commit`, `container_digest`, `machine_profile`, optional `peak_rss_mb`). |

## 2. Service Accounts (Least Privilege)

| Service Account | Roles |
| :--- | :--- |
| `phatpsy-api-sa` | `roles/datastore.user`, bucket-scoped `roles/storage.objectAdmin`, job-scoped `roles/run.developer` (`phatpsy-worker`), secret-scoped `roles/secretmanager.secretAccessor` (`phatpsy-api-keys`). |
| `phatpsy-worker-sa` | `roles/datastore.user`, bucket-scoped `roles/storage.objectAdmin`. |
| `phatpsy-killswitch-sa` | `roles/run.admin`, `roles/datastore.user`, `roles/logging.logWriter`. |
| `phatpsy-pubsub-invoker-sa` | Service-scoped `roles/run.invoker` on `phatpsy-killswitch`. |

## 3. Compute Kill Switch Runbook

When the billing budget emits `costAmount >= budgetAmount` or
`alertThresholdExceeded >= 1.0`:

1. Cancels all active executions of `phatpsy-worker`.
2. Strips `phatpsy-api-sa` from `phatpsy-worker`'s IAM policy (`roles/run.developer`, `roles/run.invoker`).
3. Sets `phatpsy-api` and `phatpsy-console` ingress to `INGRESS_TRAFFIC_INTERNAL_ONLY` and removes `allUsers` / `allAuthenticatedUsers` invoker bindings.
4. Writes an audit record to Firestore `phatpsy_ops/killswitch_state` with `storage_preserved: true` and `billing_unlinked: false`.

!!! warning "No Billing Unlink"
    The kill switch intentionally does **not** unlink the billing account so
    existing Firestore records and GCS artifacts remain readable for inspection
    and download.

### Operator Commands

```bash
# Inspect service ingress, worker IAM, and active executions
./deploy/gcp/killswitch_control.sh status

# Safe non-destructive verification (simulates $110/$100 alert with dryRun=true)
./deploy/gcp/killswitch_control.sh dry-run

# Manually trigger hard compute stop
./deploy/gcp/killswitch_control.sh trip

# Restore compute after reviewing spend / resetting monthly window
./deploy/gcp/killswitch_control.sh restore
```

## 4. API Key Retrieval (Programmatic Access)

```bash
gcloud secrets versions access latest \
  --secret=phatpsy-api-keys \
  --project=phatpsy2-prod
```

Supply only the secret portion (after `jack-cli:`) via `X-API-Key: <secret>` or
`Authorization: Bearer <secret>`.

## 5. Expected Cost Profile

- **Idle (0 requests, 0 jobs):** **~\$0.00–\$0.10/mo** (Artifact Registry images above 0.5 GB free tier at \$0.10/GB-mo; GCS/Firestore/Secret Manager within free tiers for personal research volume).
- **Cloud Build:** 2,500 free build-minutes/mo on default pool.
- **Cloud Run Services:** 2M requests and 180k vCPU-s free/mo; scale to zero when idle.
- **Cloud Run Job (`phatpsy-worker`, 4 vCPU / 8 GiB):** billed only while a job runs (roughly \$0.000116/s ≈ \$0.42/hour active compute).
- **Hard cap:** **\$100.00/mo** enforced by `phatpsy-monthly-cap-100usd` + `phatpsy-killswitch`.

## 6. Live Progress Telemetry & `P-RFO` Worker Defaults

Multi-hour Cloud Run jobs emit best-effort per-cycle progress updates into
Firestore `progress` (preserving existing keys such as `cloud_run_execution`)
without aborting compute on transient store errors:

- `optimize_geometry`: `{"stage": "running", "cycle", "energy_ha", "grad_norm", "elapsed_s"}`
- `refine_saddle_prfo`: `{"stage": "running", "cycle", "energy_ha", "grad_norm", "curvature", "elapsed_s"}`
- Super-cycle (`run_localized_vb`): `{"stage": "running", "cycle", "energy_ha", "grad_norm", "delta_e_ha", "delta_d_spec", "elapsed_s"}`

For GCP transition-state refinement (`M-R7`), use `hessian_method="forward"`
with `hessian_recalc=6`–`8` during `refine_saddle_prfo` searches (`~2–3×` fewer
gradient evaluations than central differences), reserving `central` Hessians
strictly for final Wave 2 frequency verification.

## 7. BYO-Cloud Notes

External users can run the exact same image published on GHCR without touching
this GCP project:

```bash
docker pull ghcr.io/jacks9/phatpsy2:latest
docker run --rm -p 8080:8080 -e PORT=8080 ghcr.io/jacks9/phatpsy2:latest serve
```
