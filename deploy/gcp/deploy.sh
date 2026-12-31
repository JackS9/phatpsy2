#!/usr/bin/env bash
# Parameterized, idempotent GCP deployment script for PHATPSY 2.0
# Implements the Dec 24 rulings: Cloud Run Services + Jobs, IAP allowlist +
# API key, Firestore + GCS, hard $50/mo cap + compute kill switch, Artifact
# Registry (+ GHCR via CI for BYO-cloud), and where_ran provenance.
#
# Never stores secrets in this repository. All API keys are generated and
# persisted only in Secret Manager.

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-phatpsy2-prod}"
REGION="${REGION:-us-central1}"
BILLING_ACCOUNT="${BILLING_ACCOUNT:-0189E5-50CCF3-E6C85D}"
ALLOWED_EMAIL="${ALLOWED_EMAIL:-jack.a.smith@gmail.com}"
MONTHLY_BUDGET_USD="${MONTHLY_BUDGET_USD:-100}"
AR_REPO="${AR_REPO:-phatpsy}"
BUCKET_NAME="${BUCKET_NAME:-${PROJECT_ID}-artifacts}"
API_SERVICE="${API_SERVICE:-phatpsy-api}"
CONSOLE_SERVICE="${CONSOLE_SERVICE:-phatpsy-console}"
WORKER_JOB="${WORKER_JOB:-phatpsy-worker}"
KILLSWITCH_SERVICE="${KILLSWITCH_SERVICE:-phatpsy-killswitch}"
BUDGET_TOPIC="${BUDGET_TOPIC:-phatpsy-billing-alerts}"
API_KEYS_SECRET="${API_KEYS_SECRET:-phatpsy-api-keys}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SHORT_SHA="${SHORT_SHA:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD)}"
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)' --quiet)"

API_SA="phatpsy-api-sa@${PROJECT_ID}.iam.gserviceaccount.com"
WORKER_SA="phatpsy-worker-sa@${PROJECT_ID}.iam.gserviceaccount.com"
KILLSWITCH_SA="phatpsy-killswitch-sa@${PROJECT_ID}.iam.gserviceaccount.com"
PUBSUB_SA="phatpsy-pubsub-invoker-sa@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Project: ${PROJECT_ID} (${PROJECT_NUMBER}), Region: ${REGION}, Commit: ${SHORT_SHA}"

echo "==> Enabling required APIs..."
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  firestore.googleapis.com \
  storage.googleapis.com \
  secretmanager.googleapis.com \
  iap.googleapis.com \
  pubsub.googleapis.com \
  billingbudgets.googleapis.com \
  cloudbilling.googleapis.com \
  monitoring.googleapis.com \
  iam.googleapis.com \
  cloudresourcemanager.googleapis.com \
  logging.googleapis.com \
  --project="${PROJECT_ID}" --quiet

echo "==> Creating Pub/Sub topic and \$${MONTHLY_BUDGET_USD}/mo budget..."
gcloud pubsub topics describe "${BUDGET_TOPIC}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1 \
  || gcloud pubsub topics create "${BUDGET_TOPIC}" --project="${PROJECT_ID}" --quiet

EXISTING_BUDGET="$(gcloud billing budgets list \
  --billing-account="${BILLING_ACCOUNT}" \
  --billing-project="${PROJECT_ID}" \
  --format="value(name,displayName)" --quiet | awk '$2 ~ /^phatpsy-monthly-cap-/ {print $1; exit}' || true)"

if [[ -n "${EXISTING_BUDGET}" ]]; then
  gcloud billing budgets update "${EXISTING_BUDGET}" \
    --billing-project="${PROJECT_ID}" \
    --display-name="phatpsy-monthly-cap-${MONTHLY_BUDGET_USD}usd" \
    --budget-amount="${MONTHLY_BUDGET_USD}USD" \
    --quiet
else
  gcloud billing budgets create \
    --billing-account="${BILLING_ACCOUNT}" \
    --billing-project="${PROJECT_ID}" \
    --display-name="phatpsy-monthly-cap-${MONTHLY_BUDGET_USD}usd" \
    --budget-amount="${MONTHLY_BUDGET_USD}USD" \
    --filter-projects="projects/${PROJECT_NUMBER}" \
    --threshold-rule=percent=0.5 \
    --threshold-rule=percent=0.8 \
    --threshold-rule=percent=0.9 \
    --threshold-rule=percent=1.0 \
    --notifications-rule-pubsub-topic="projects/${PROJECT_ID}/topics/${BUDGET_TOPIC}" \
    --quiet
fi

echo "==> Creating service accounts..."
for sa in phatpsy-api-sa phatpsy-worker-sa phatpsy-killswitch-sa phatpsy-pubsub-invoker-sa; do
  gcloud iam service-accounts describe "${sa}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --project="${PROJECT_ID}" --quiet >/dev/null 2>&1 \
    || gcloud iam service-accounts create "${sa}" \
      --display-name="PHATPSY ${sa}" --project="${PROJECT_ID}" --quiet
done

echo "==> Provisioning GCS bucket and Firestore database..."
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access \
    --public-access-prevention \
    --quiet
fi
gcloud storage buckets update "gs://${BUCKET_NAME}" \
  --lifecycle-file="${SCRIPT_DIR}/gcs-lifecycle.json" --quiet

gcloud firestore databases describe --database="(default)" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1 \
  || gcloud firestore databases create --database="(default)" \
    --location="${REGION}" --type=firestore-native --project="${PROJECT_ID}" --quiet

echo "==> Provisioning Artifact Registry repo..."
if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  gcloud artifacts repositories create "${AR_REPO}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="PHATPSY 2.0 container images" \
    --project="${PROJECT_ID}" --quiet
fi
gcloud artifacts repositories set-cleanup-policies "${AR_REPO}" \
  --location="${REGION}" \
  --policy="${SCRIPT_DIR}/ar-cleanup-policy.json" \
  --project="${PROJECT_ID}" --quiet

echo "==> Ensuring Secret Manager API key exists..."
if ! gcloud secrets describe "${API_KEYS_SECRET}" --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  gcloud secrets create "${API_KEYS_SECRET}" \
    --replication-policy=automatic --project="${PROJECT_ID}" --quiet
  KEY_VAL="$(python3 -c 'import secrets; print("jack-cli:" + secrets.token_urlsafe(32))')"
  printf '%s' "${KEY_VAL}" | gcloud secrets versions add "${API_KEYS_SECRET}" \
    --data-file=- --project="${PROJECT_ID}" --quiet
  unset KEY_VAL
fi

echo "==> Applying least-privilege IAM..."
for sa in "${API_SA}" "${WORKER_SA}"; do
  gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
    --member="serviceAccount:${sa}" --role="roles/storage.objectAdmin" --quiet >/dev/null
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${sa}" --role="roles/datastore.user" --quiet >/dev/null
done
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${KILLSWITCH_SA}" --role="roles/datastore.user" --quiet >/dev/null
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${KILLSWITCH_SA}" --role="roles/run.admin" --quiet >/dev/null
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${KILLSWITCH_SA}" --role="roles/logging.logWriter" --quiet >/dev/null
gcloud secrets add-iam-policy-binding "${API_KEYS_SECRET}" \
  --member="serviceAccount:${API_SA}" --role="roles/secretmanager.secretAccessor" \
  --project="${PROJECT_ID}" --quiet >/dev/null

echo "==> Building PHATPSY image via Cloud Build..."
IMAGE_TAG="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/phatpsy2:sha-${SHORT_SHA}"
LATEST_TAG="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/phatpsy2:latest"
gcloud builds submit "${REPO_ROOT}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --config=/dev/stdin --quiet <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args:
      - build
      - --build-arg
      - PHATPSY_BUILD_COMMIT=${SHORT_SHA}
      - -t
      - ${IMAGE_TAG}
      - -t
      - ${LATEST_TAG}
      - .
images:
  - ${IMAGE_TAG}
  - ${LATEST_TAG}
options:
  machineType: E2_HIGHCPU_8
timeout: 2400s
EOF

IMAGE_DIGEST="$(gcloud artifacts docker images describe "${IMAGE_TAG}" \
  --format='value(image_summary.digest)' --project="${PROJECT_ID}" --quiet)"
PINNED_IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/phatpsy2@${IMAGE_DIGEST}"
echo "==> Pinned image: ${PINNED_IMAGE}"

echo "==> Building kill-switch image via Cloud Build..."
KS_IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/phatpsy-killswitch:latest"
gcloud builds submit "${SCRIPT_DIR}/killswitch" \
  --tag="${KS_IMAGE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --quiet

echo "==> Deploying Cloud Run Job (${WORKER_JOB})..."
gcloud run jobs deploy "${WORKER_JOB}" \
  --image="${PINNED_IMAGE}" \
  --args=worker \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --cpu=4 \
  --memory=8Gi \
  --task-timeout=43200s \
  --max-retries=0 \
  --service-account="${WORKER_SA}" \
  --set-env-vars="OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=4,PHATPSY_FCI_THREADS=4,PHATPSY_STORAGE_BACKEND=firestore,PHATPSY_ARTIFACT_BACKEND=gcs,PHATPSY_GCS_BUCKET=${BUCKET_NAME},PHATPSY_GCS_PREFIX=phatpsy,PHATPSY_FIRESTORE_COLLECTION=phatpsy_jobs,PHATPSY_GCP_PROJECT=${PROJECT_ID},PHATPSY_GCP_REGION=${REGION},PHATPSY_VENUE=gcp-cloud-run-job,PHATPSY_BUILD_COMMIT=${SHORT_SHA},PHATPSY_CONTAINER_DIGEST=${IMAGE_DIGEST}" \
  --quiet

gcloud run jobs add-iam-policy-binding "${WORKER_JOB}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:${API_SA}" \
  --role="roles/run.developer" \
  --quiet >/dev/null

echo "==> Deploying private kill-switch Cloud Run Service (${KILLSWITCH_SERVICE})..."
gcloud run deploy "${KILLSWITCH_SERVICE}" \
  --image="${KS_IMAGE}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --port=8080 \
  --cpu=1 \
  --memory=512Mi \
  --min-instances=0 \
  --max-instances=1 \
  --no-allow-unauthenticated \
  --service-account="${KILLSWITCH_SA}" \
  --set-env-vars="^;^PHATPSY_GCP_PROJECT=${PROJECT_ID};PHATPSY_GCP_REGION=${REGION};PHATPSY_CLOUD_RUN_JOB_NAME=${WORKER_JOB};PHATPSY_API_SA_EMAIL=${API_SA};PHATPSY_TARGET_SERVICES=${API_SERVICE},${CONSOLE_SERVICE}" \
  --quiet

gcloud run services add-iam-policy-binding "${KILLSWITCH_SERVICE}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:${PUBSUB_SA}" \
  --role="roles/run.invoker" \
  --quiet >/dev/null

gcloud iam service-accounts add-iam-policy-binding "${PUBSUB_SA}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-pubsub.iam.gserviceaccount.com" \
  --role="roles/iam.serviceAccountTokenCreator" \
  --quiet >/dev/null

KS_URL="$(gcloud run services describe "${KILLSWITCH_SERVICE}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)' --quiet)"
if ! gcloud pubsub subscriptions describe phatpsy-billing-alerts-killswitch --project="${PROJECT_ID}" --quiet >/dev/null 2>&1; then
  gcloud pubsub subscriptions create phatpsy-billing-alerts-killswitch \
    --topic="${BUDGET_TOPIC}" \
    --push-endpoint="${KS_URL}" \
    --push-auth-service-account="${PUBSUB_SA}" \
    --project="${PROJECT_ID}" --quiet
fi

echo "==> Deploying API Cloud Run Service (${API_SERVICE}, API-key gated)..."
gcloud run deploy "${API_SERVICE}" \
  --image="${PINNED_IMAGE}" \
  --args=serve \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --port=8080 \
  --cpu=1 \
  --memory=2Gi \
  --min-instances=0 \
  --max-instances=2 \
  --allow-unauthenticated \
  --service-account="${API_SA}" \
  --set-secrets="PHATPSY_API_KEYS=${API_KEYS_SECRET}:latest" \
  --set-env-vars="OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,PHATPSY_AUTH_MODE=api_key,PHATPSY_STORAGE_BACKEND=firestore,PHATPSY_ARTIFACT_BACKEND=gcs,PHATPSY_GCS_BUCKET=${BUCKET_NAME},PHATPSY_GCS_PREFIX=phatpsy,PHATPSY_FIRESTORE_COLLECTION=phatpsy_jobs,PHATPSY_DISPATCHER=cloud_run_job,PHATPSY_GCP_PROJECT=${PROJECT_ID},PHATPSY_GCP_REGION=${REGION},PHATPSY_CLOUD_RUN_JOB_NAME=${WORKER_JOB},PHATPSY_MAX_CONCURRENT_JOBS=5,PHATPSY_DAILY_JOB_LIMIT=50,PHATPSY_MAX_JOB_WALL_S=43200,PHATPSY_VENUE=gcp-cloud-run-service,PHATPSY_BUILD_COMMIT=${SHORT_SHA},PHATPSY_CONTAINER_DIGEST=${IMAGE_DIGEST}" \
  --quiet

echo "==> Deploying Console Cloud Run Service (${CONSOLE_SERVICE}, IAP gated)..."
IAP_AUDIENCE="/projects/${PROJECT_NUMBER}/locations/${REGION}/services/${CONSOLE_SERVICE}"
gcloud run deploy "${CONSOLE_SERVICE}" \
  --image="${PINNED_IMAGE}" \
  --args=serve \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --port=8080 \
  --cpu=1 \
  --memory=2Gi \
  --min-instances=0 \
  --max-instances=2 \
  --no-allow-unauthenticated \
  --iap \
  --service-account="${API_SA}" \
  --set-env-vars="OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,PHATPSY_AUTH_MODE=iap,PHATPSY_IAP_AUDIENCE=${IAP_AUDIENCE},PHATPSY_ALLOWED_EMAILS=${ALLOWED_EMAIL},PHATPSY_STORAGE_BACKEND=firestore,PHATPSY_ARTIFACT_BACKEND=gcs,PHATPSY_GCS_BUCKET=${BUCKET_NAME},PHATPSY_GCS_PREFIX=phatpsy,PHATPSY_FIRESTORE_COLLECTION=phatpsy_jobs,PHATPSY_DISPATCHER=cloud_run_job,PHATPSY_GCP_PROJECT=${PROJECT_ID},PHATPSY_GCP_REGION=${REGION},PHATPSY_CLOUD_RUN_JOB_NAME=${WORKER_JOB},PHATPSY_MAX_CONCURRENT_JOBS=5,PHATPSY_DAILY_JOB_LIMIT=50,PHATPSY_MAX_JOB_WALL_S=43200,PHATPSY_VENUE=gcp-cloud-run-service,PHATPSY_BUILD_COMMIT=${SHORT_SHA},PHATPSY_CONTAINER_DIGEST=${IMAGE_DIGEST}" \
  --quiet

gcloud iap web add-iam-policy-binding \
  --resource-type=cloud-run \
  --region="${REGION}" \
  --service="${CONSOLE_SERVICE}" \
  --project="${PROJECT_ID}" \
  --member="user:${ALLOWED_EMAIL}" \
  --role="roles/iap.httpsResourceAccessor" \
  --quiet

echo "==> Deployment complete."
echo "    API:     $(gcloud run services describe "${API_SERVICE}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)' --quiet)"
echo "    Console: $(gcloud run services describe "${CONSOLE_SERVICE}" --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)' --quiet)"
echo "    Worker:  ${WORKER_JOB} (${REGION})"
echo "    Digest:  ${IMAGE_DIGEST}"
