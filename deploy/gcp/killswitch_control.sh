#!/usr/bin/env bash
# Operator control script for the PHATPSY 2.0 GCP compute kill switch.
# Usage:
#   ./deploy/gcp/killswitch_control.sh status
#   ./deploy/gcp/killswitch_control.sh dry-run
#   ./deploy/gcp/killswitch_control.sh trip
#   ./deploy/gcp/killswitch_control.sh restore

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-phatpsy2-prod}"
REGION="${REGION:-us-central1}"
API_SERVICE="${API_SERVICE:-phatpsy-api}"
CONSOLE_SERVICE="${CONSOLE_SERVICE:-phatpsy-console}"
WORKER_JOB="${WORKER_JOB:-phatpsy-worker}"
KILLSWITCH_SERVICE="${KILLSWITCH_SERVICE:-phatpsy-killswitch}"
API_SA="phatpsy-api-sa@${PROJECT_ID}.iam.gserviceaccount.com"

ACTION="${1:-status}"

case "${ACTION}" in
  status)
    echo "==> Service ingress:"
    for svc in "${API_SERVICE}" "${CONSOLE_SERVICE}"; do
      gcloud run services describe "${svc}" --region="${REGION}" --project="${PROJECT_ID}" \
        --format="table(metadata.name,status.url,metadata.annotations['run.googleapis.com/ingress'])" --quiet
    done
    echo "==> Worker job IAM:"
    gcloud run jobs get-iam-policy "${WORKER_JOB}" --region="${REGION}" --project="${PROJECT_ID}" --quiet
    echo "==> Active worker executions:"
    gcloud run jobs executions list --job="${WORKER_JOB}" --region="${REGION}" --project="${PROJECT_ID}" --limit=10 --quiet
    ;;
  dry-run)
    echo "==> Publishing dry-run budget alert (55/50 USD, dryRun=true) to phatpsy-billing-alerts..."
    gcloud pubsub topics publish phatpsy-billing-alerts --project="${PROJECT_ID}" \
      --message='{"costAmount":55.0,"budgetAmount":50.0,"alertThresholdExceeded":1.0,"dryRun":true}' --quiet
    echo "==> Recent kill-switch logs:"
    sleep 4
    gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="'"${KILLSWITCH_SERVICE}"'"' \
      --project="${PROJECT_ID}" --limit=5 --format='value(timestamp,textPayload)' --quiet
    ;;
  trip)
    echo "==> Publishing live kill-switch alert (50/50 USD, dryRun=false) to phatpsy-billing-alerts..."
    gcloud pubsub topics publish phatpsy-billing-alerts --project="${PROJECT_ID}" \
      --message='{"costAmount":50.0,"budgetAmount":50.0,"alertThresholdExceeded":1.0,"dryRun":false}' --quiet
    echo "==> Check state via: ./deploy/gcp/killswitch_control.sh status"
    ;;
  restore)
    echo "==> Restoring compute access (storage was never touched)..."
    gcloud run jobs add-iam-policy-binding "${WORKER_JOB}" \
      --region="${REGION}" --project="${PROJECT_ID}" \
      --member="serviceAccount:${API_SA}" --role="roles/run.developer" --quiet
    gcloud run services update "${API_SERVICE}" \
      --region="${REGION}" --project="${PROJECT_ID}" --ingress=all --quiet
    gcloud run services add-iam-policy-binding "${API_SERVICE}" \
      --region="${REGION}" --project="${PROJECT_ID}" \
      --member="allUsers" --role="roles/run.invoker" --quiet
    gcloud run services update "${CONSOLE_SERVICE}" \
      --region="${REGION}" --project="${PROJECT_ID}" --ingress=all --quiet
    echo "==> Restored. Verify via: ./deploy/gcp/killswitch_control.sh status"
    ;;
  *)
    echo "Usage: $0 {status|dry-run|trip|restore}" >&2
    exit 2
    ;;
esac
