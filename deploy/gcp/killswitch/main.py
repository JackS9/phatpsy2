"""Budget-triggered compute kill switch for PHATPSY 2.0 on GCP.

Listens on ``$PORT`` (default 8080) for Cloud Billing Budget Pub/Sub push
notifications. When ``costAmount >= budgetAmount`` or
``alertThresholdExceeded >= 1.0`` (and ``dryRun`` is false), performs an
idempotent compute hard stop while leaving Firestore and GCS intact:

1. Cancels all active executions of the Cloud Run worker Job.
2. Removes the API service account's ``roles/run.developer`` / ``roles/run.invoker``
   binding on the worker Job so no new jobs can launch.
3. Restricts target Cloud Run Services (``phatpsy-api``, ``phatpsy-console``)
   to ``INGRESS_TRAFFIC_INTERNAL_ONLY`` and removes ``allUsers`` /
   ``allAuthenticatedUsers`` invoker bindings.
4. Writes an audit document to Firestore ``phatpsy_ops/killswitch_state``.

Never unlinks billing and never deletes stored data.
"""

from __future__ import annotations

import base64
import datetime
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("phatpsy-killswitch")

PUBLIC_MEMBERS = frozenset({"allUsers", "allAuthenticatedUsers"})
JOB_LAUNCH_ROLES = frozenset({"roles/run.developer", "roles/run.invoker"})


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_pubsub_budget_payload(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Decode a Cloud Billing Budget Pub/Sub push envelope (or direct JSON)."""
    message = body.get("message")
    if isinstance(message, Mapping) and "data" in message:
        raw_b64 = message["data"]
        if not isinstance(raw_b64, str):
            raise ValueError("Pub/Sub message.data must be a base64 string.")
        decoded = base64.b64decode(raw_b64).decode("utf-8")
        payload = json.loads(decoded)
        if not isinstance(payload, dict):
            raise ValueError("Decoded Pub/Sub budget payload must be a JSON object.")
        return payload
    return dict(body)


def should_trip_killswitch(payload: Mapping[str, Any]) -> Tuple[bool, str]:
    """Evaluate whether a budget payload breaches the 100% hard cap."""
    cost = _to_float(payload.get("costAmount"), 0.0)
    budget = _to_float(payload.get("budgetAmount"), 0.0)
    threshold = _to_float(payload.get("alertThresholdExceeded"), 0.0)

    if budget > 0.0 and cost >= budget:
        return True, f"costAmount ({cost:.2f}) >= budgetAmount ({budget:.2f})"
    if threshold >= 1.0:
        return True, f"alertThresholdExceeded ({threshold:.2f}) >= 1.0"
    return (
        False,
        f"below cap (costAmount={cost:.2f}, budgetAmount={budget:.2f}, "
        f"alertThresholdExceeded={threshold:.2f})",
    )


def _strip_members_from_policy(
    policy: Any,
    *,
    roles: frozenset[str],
    members: frozenset[str],
) -> Tuple[bool, List[str]]:
    """Mutate an IAM Policy proto/dict in place, removing matching bindings."""
    removed: List[str] = []
    bindings = getattr(policy, "bindings", None)
    if bindings is None and isinstance(policy, dict):
        bindings = policy.get("bindings", [])
    if not bindings:
        return False, removed

    changed = False
    for binding in bindings:
        role = getattr(binding, "role", None) if not isinstance(binding, dict) else binding.get("role")
        if role not in roles:
            continue
        b_members = (
            getattr(binding, "members", None)
            if not isinstance(binding, dict)
            else binding.get("members")
        )
        if b_members is None:
            continue
        to_remove = [m for m in list(b_members) if m in members]
        for m in to_remove:
            b_members.remove(m)
            removed.append(f"{role}:{m}")
            changed = True
    return changed, removed


def trip_compute_killswitch(
    *,
    project: str,
    region: str,
    worker_job_name: str,
    target_services: Sequence[str],
    api_service_account: str,
    dry_run: bool = False,
    reason: str = "budget_cap_reached",
    payload: Optional[Mapping[str, Any]] = None,
    services_client: Any = None,
    jobs_client: Any = None,
    executions_client: Any = None,
    firestore_client: Any = None,
    internal_ingress_value: Any = None,
) -> Dict[str, Any]:
    """Execute (or simulate when ``dry_run=True``) the compute hard stop."""
    job_resource = f"projects/{project}/locations/{region}/jobs/{worker_job_name}"
    service_resources = [
        f"projects/{project}/locations/{region}/services/{svc}"
        for svc in target_services
        if svc.strip()
    ]
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    planned_actions: List[str] = [
        f"cancel_active_executions:{job_resource}",
        f"revoke_job_iam:{job_resource}:serviceAccount:{api_service_account}",
    ]
    for svc_res in service_resources:
        planned_actions.append(f"set_ingress_internal_and_revoke_public:{svc_res}")
    planned_actions.append("record_audit:firestore/phatpsy_ops/killswitch_state")

    if dry_run:
        return {
            "status": "dry_run",
            "tripped": False,
            "reason": reason,
            "timestamp": now_iso,
            "storage_preserved": True,
            "planned_actions": planned_actions,
        }

    if services_client is None or jobs_client is None or executions_client is None:
        from google.cloud import run_v2

        services_client = services_client or run_v2.ServicesClient()
        jobs_client = jobs_client or run_v2.JobsClient()
        executions_client = executions_client or run_v2.ExecutionsClient()
        if internal_ingress_value is None:
            internal_ingress_value = run_v2.IngressTraffic.INGRESS_TRAFFIC_INTERNAL_ONLY
    elif internal_ingress_value is None:
        internal_ingress_value = "INGRESS_TRAFFIC_INTERNAL_ONLY"

    if firestore_client is None:
        from google.cloud import firestore

        firestore_client = firestore.Client(project=project)

    actions_taken: List[Dict[str, Any]] = []

    # 1. Cancel all active executions of the worker Cloud Run Job
    for execution in executions_client.list_executions(request={"parent": job_resource}):
        completion_time = getattr(execution, "completion_time", None)
        if completion_time:
            continue
        exec_name = getattr(execution, "name", "")
        if not exec_name:
            continue
        executions_client.cancel_execution(request={"name": exec_name})
        actions_taken.append({"action": "cancelled_execution", "target": exec_name})

    # 2. Remove API SA invoker/developer binding from worker Job IAM policy
    sa_member = f"serviceAccount:{api_service_account}"
    job_policy = jobs_client.get_iam_policy(request={"resource": job_resource})
    job_changed, job_removed = _strip_members_from_policy(
        job_policy,
        roles=JOB_LAUNCH_ROLES,
        members=frozenset({sa_member}),
    )
    if job_changed:
        jobs_client.set_iam_policy(request={"resource": job_resource, "policy": job_policy})
        actions_taken.append(
            {"action": "revoked_job_iam", "target": job_resource, "removed": job_removed}
        )

    # 3. Restrict Cloud Run Services to internal-only ingress and strip public invokers
    for svc_res in service_resources:
        svc = services_client.get_service(request={"name": svc_res})
        if getattr(svc, "ingress", None) != internal_ingress_value:
            svc.ingress = internal_ingress_value
            op = services_client.update_service(
                request={"service": svc, "update_mask": {"paths": ["ingress"]}}
            )
            if hasattr(op, "result"):
                op.result(timeout=120)
            actions_taken.append({"action": "set_ingress_internal", "target": svc_res})

        svc_policy = services_client.get_iam_policy(request={"resource": svc_res})
        svc_changed, svc_removed = _strip_members_from_policy(
            svc_policy,
            roles=frozenset({"roles/run.invoker"}),
            members=PUBLIC_MEMBERS,
        )
        if svc_changed:
            services_client.set_iam_policy(request={"resource": svc_res, "policy": svc_policy})
            actions_taken.append(
                {
                    "action": "revoked_public_invoker",
                    "target": svc_res,
                    "removed": svc_removed,
                }
            )

    # 4. Write audit record to Firestore (leaves Firestore + GCS intact)
    audit_doc = {
        "tripped": True,
        "reason": reason,
        "timestamp": now_iso,
        "storage_preserved": True,
        "billing_unlinked": False,
        "cost_amount": _to_float((payload or {}).get("costAmount"), 0.0),
        "budget_amount": _to_float((payload or {}).get("budgetAmount"), 0.0),
        "alert_threshold_exceeded": _to_float(
            (payload or {}).get("alertThresholdExceeded"), 0.0
        ),
        "actions_taken": actions_taken,
    }
    firestore_client.collection("phatpsy_ops").document("killswitch_state").set(audit_doc)
    logger.warning("KILL SWITCH TRIPPED: %s", json.dumps(audit_doc, default=str))

    return {"status": "tripped", **audit_doc}


def handle_budget_event(
    envelope: Mapping[str, Any],
    *,
    env: Optional[Mapping[str, str]] = None,
    services_client: Any = None,
    jobs_client: Any = None,
    executions_client: Any = None,
    firestore_client: Any = None,
    internal_ingress_value: Any = None,
) -> Dict[str, Any]:
    """Handle one HTTP POST Pub/Sub budget alert envelope."""
    cfg = os.environ if env is None else env
    payload = parse_pubsub_budget_payload(envelope)
    tripped, reason = should_trip_killswitch(payload)
    dry_run = bool(payload.get("dryRun", False))

    if not tripped:
        return {
            "status": "noop",
            "tripped": False,
            "reason": reason,
            "storage_preserved": True,
        }

    project = cfg.get("PHATPSY_GCP_PROJECT", "").strip()
    region = cfg.get("PHATPSY_GCP_REGION", "us-central1").strip() or "us-central1"
    worker_job = cfg.get("PHATPSY_CLOUD_RUN_JOB_NAME", "phatpsy-worker").strip()
    api_sa = cfg.get("PHATPSY_API_SA_EMAIL", "").strip()
    raw_services = cfg.get("PHATPSY_TARGET_SERVICES", "phatpsy-api,phatpsy-console")
    target_services = [s.strip() for s in raw_services.split(",") if s.strip()]

    if not project or not api_sa:
        raise ValueError("PHATPSY_GCP_PROJECT and PHATPSY_API_SA_EMAIL are required.")

    return trip_compute_killswitch(
        project=project,
        region=region,
        worker_job_name=worker_job,
        target_services=target_services,
        api_service_account=api_sa,
        dry_run=dry_run,
        reason=reason,
        payload=payload,
        services_client=services_client,
        jobs_client=jobs_client,
        executions_client=executions_client,
        firestore_client=firestore_client,
        internal_ingress_value=internal_ingress_value,
    )


class KillSwitchHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/healthz":
            self._send_json(200, {"status": "ok", "service": "phatpsy-killswitch"})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            envelope = json.loads(raw_body.decode("utf-8"))
            if not isinstance(envelope, dict):
                raise ValueError("Request body must be a JSON object.")
            result = handle_budget_event(envelope)
            self._send_json(200, result)
        except Exception as exc:
            logger.exception("Error processing billing alert")
            self._send_json(400, {"status": "error", "message": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), KillSwitchHandler)
    logger.info("phatpsy-killswitch listening on 0.0.0.0:%d", port)
    server.serve_forever()


if __name__ == "__main__":
    main()
