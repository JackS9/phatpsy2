"""Background job manager, quotas, dispatchers, and real cancellation.

Coordinates job submission, quota/concurrency enforcement, artifact persistence
via ``ArtifactStore``, pluggable dispatch (in-process, local worker subprocess,
or Cloud Run Job), and real cancellation:

- ``DELETE /api/v1/jobs/{id}`` on a **queued** job removes it from the store
  and cancels any pending dispatch before execution begins.
- ``DELETE /api/v1/jobs/{id}`` on a **running** job marks it ``cancelled``,
  signals its ``CancellationToken``, terminates any active worker subprocess
  (``SIGTERM`` with ``SIGKILL`` fallback) or Cloud Run Job execution, and
  discards any partial result.
- ``DELETE /api/v1/jobs/{id}`` on a finished/failed/cancelled job removes the
  record and its stored result artifact.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple, Union

from fastapi import BackgroundTasks

from phatpsy.api.artifacts import ArtifactStore, InMemoryArtifactStore, LocalArtifactStore
from phatpsy.api.config import APIConfig
from phatpsy.api.responses import APIError
from phatpsy.api.storage import DEFAULT_OWNER_SUBJECT, JobRecord, JobStore

DEFAULT_DATA_DIR = Path.home() / ".phatpsy"


class JobCancelledError(Exception):
    """Raised when a running job observes its cancellation token."""


class CancellationToken:
    """Thread-safe cooperative + process-terminating cancellation token."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen[Any]] = None

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelledError(f"Job '{self.job_id}' was cancelled.")

    def register_process(self, proc: subprocess.Popen[Any]) -> None:
        terminate_now = False
        with self._lock:
            self._process = proc
            if self._event.is_set():
                terminate_now = True
        if terminate_now:
            self._terminate_proc(proc)

    def cancel(self, *, grace_s: float = 1.0) -> bool:
        self._event.set()
        with self._lock:
            proc = self._process
        if proc is not None:
            return self._terminate_proc(proc, grace_s=grace_s)
        return True

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[Any], *, grace_s: float = 1.0) -> bool:
        if proc.poll() is not None:
            return False
        try:
            proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=grace_s)
            return True
        except OSError:
            return False


class JobDispatcher(Protocol):
    """Pluggable execution backend for submitted jobs."""

    def dispatch(
        self,
        job_id: str,
        runner: Callable[[str], Dict[str, Any]],
        background_tasks: Optional[BackgroundTasks],
    ) -> None:
        """Schedule ``job_id`` for execution."""
        ...

    def cancel(self, job_id: str) -> bool:
        """Request real cancellation of ``job_id`` if currently executing."""
        ...


class SubprocessJobDispatcher:
    """Dispatches jobs as isolated ``phatpsy worker --job-id <id>`` subprocesses.

    Enforces ``max_job_wall_s`` and supports real OS-level cancellation via
    ``SIGTERM`` / ``SIGKILL``.
    """

    def __init__(
        self,
        store: JobStore,
        *,
        data_dir: Optional[Union[str, Path]] = None,
        max_job_wall_s: int = 14400,
        env_overrides: Optional[Mapping[str, str]] = None,
        command_builder: Optional[Callable[[str], list[str]]] = None,
    ) -> None:
        self.store = store
        self.data_dir = Path(data_dir).expanduser() if data_dir is not None else None
        self.max_job_wall_s = max_job_wall_s
        self.env_overrides = dict(env_overrides or {})
        self._command_builder = command_builder
        self._lock = threading.Lock()
        self._procs: Dict[str, subprocess.Popen[Any]] = {}
        self._cancelled: set[str] = set()

    def _build_cmd(self, job_id: str) -> list[str]:
        if self._command_builder is not None:
            return self._command_builder(job_id)
        cmd = [sys.executable, "-m", "phatpsy", "worker", "--job-id", job_id]
        if self.data_dir is not None:
            cmd.extend(["--data-dir", str(self.data_dir)])
        return cmd

    def dispatch(
        self,
        job_id: str,
        runner: Callable[[str], Dict[str, Any]],
        background_tasks: Optional[BackgroundTasks],
    ) -> None:
        env = os.environ.copy()
        env.update(self.env_overrides)
        env["PHATPSY_JOB_ID"] = job_id
        if self.data_dir is not None:
            env.setdefault("PHATPSY_DATA_DIR", str(self.data_dir))
        proc = subprocess.Popen(
            self._build_cmd(job_id),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            self._procs[job_id] = proc

        watcher = threading.Thread(
            target=self._watch_process,
            args=(job_id, proc),
            daemon=True,
            name=f"phatpsy-worker-watch-{job_id}",
        )
        watcher.start()

    def _watch_process(self, job_id: str, proc: subprocess.Popen[Any]) -> None:
        timed_out = False
        try:
            proc.wait(timeout=self.max_job_wall_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            CancellationToken._terminate_proc(proc, grace_s=1.0)
        finally:
            with self._lock:
                self._procs.pop(job_id, None)
                was_cancelled = job_id in self._cancelled
                self._cancelled.discard(job_id)

        if timed_out and not was_cancelled:
            cur = self.store.get(job_id)
            if cur is not None and cur.status not in ("done", "failed", "cancelled"):
                self.store.update(
                    job_id,
                    status="failed",
                    progress={"stage": "failed"},
                    error={
                        "code": "JOB_TIMEOUT",
                        "message": f"Job '{job_id}' exceeded max_job_wall_s={self.max_job_wall_s}s.",
                    },
                )

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            self._cancelled.add(job_id)
            proc = self._procs.get(job_id)
        if proc is None:
            return False
        return CancellationToken._terminate_proc(proc, grace_s=1.0)

    def wait_for(self, job_id: str, timeout: Optional[float] = None) -> Optional[int]:
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is None:
            return None
        return proc.wait(timeout=timeout)


class CloudRunJobDispatcher:
    """Dispatches jobs to Google Cloud Run Jobs (with injectable client for local tests)."""

    def __init__(
        self,
        *,
        project: str,
        region: str,
        job_name: str,
        store: Optional[JobStore] = None,
        client: Any = None,
        executions_client: Any = None,
    ) -> None:
        if not project or not region or not job_name:
            raise ValueError(
                "CloudRunJobDispatcher requires project, region, and job_name."
            )
        self.project = project
        self.region = region
        self.job_name = job_name
        self._store = store
        if client is None:
            try:
                from google.cloud import run_v2
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-run is required for CloudRunJobDispatcher. "
                    "Install optional GCP dependencies or inject a client."
                ) from exc
            client = run_v2.JobsClient()
            if executions_client is None:
                executions_client = run_v2.ExecutionsClient()
        self._client = client
        self._executions_client = executions_client
        self._lock = threading.Lock()
        self._executions: Dict[str, str] = {}

    @property
    def resource_name(self) -> str:
        return f"projects/{self.project}/locations/{self.region}/jobs/{self.job_name}"

    def dispatch(
        self,
        job_id: str,
        runner: Callable[[str], Dict[str, Any]],
        background_tasks: Optional[BackgroundTasks],
    ) -> None:
        request_payload = {
            "name": self.resource_name,
            "overrides": {
                "container_overrides": [
                    {
                        "env": [
                            {"name": "PHATPSY_JOB_ID", "value": job_id},
                        ]
                    }
                ]
            },
        }
        operation = self._client.run_job(request=request_payload)
        exec_name = getattr(getattr(operation, "metadata", None), "name", None)
        if isinstance(exec_name, str) and exec_name:
            with self._lock:
                self._executions[job_id] = exec_name
            if self._store is not None:
                cur = self._store.get(job_id)
                progress = dict(cur.progress) if cur is not None and isinstance(cur.progress, dict) else {"stage": "queued"}
                progress["cloud_run_execution"] = exec_name
                self._store.update(job_id, progress=progress)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            exec_name = self._executions.pop(job_id, None)
        if not exec_name and self._store is not None:
            rec = self._store.get(job_id)
            if rec is not None and isinstance(rec.progress, dict):
                persisted = rec.progress.get("cloud_run_execution")
                if isinstance(persisted, str) and persisted:
                    exec_name = persisted
        if not exec_name or self._executions_client is None:
            return False
        self._executions_client.cancel_execution(request={"name": exec_name})
        return True


def build_job_dispatcher(
    config: APIConfig,
    *,
    store: Optional[JobStore] = None,
    client: Any = None,
    executions_client: Any = None,
) -> Optional[JobDispatcher]:
    """Construct the configured ``JobDispatcher`` from ``APIConfig``."""
    mode = config.dispatcher
    if mode == "in_process":
        return None
    if mode == "cloud_run_job":
        missing = [
            key
            for key, val in (
                ("PHATPSY_GCP_PROJECT", config.gcp_project),
                ("PHATPSY_GCP_REGION", config.gcp_region),
                ("PHATPSY_CLOUD_RUN_JOB_NAME", config.cloud_run_job_name),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                f"{', '.join(missing)} required when PHATPSY_DISPATCHER=cloud_run_job."
            )
        return CloudRunJobDispatcher(
            project=str(config.gcp_project),
            region=str(config.gcp_region),
            job_name=str(config.cloud_run_job_name),
            store=store,
            client=client,
            executions_client=executions_client,
        )
    raise ValueError(f"Unsupported dispatcher: {mode!r}")


class JobManager:
    """Coordinates job submission, quotas, execution, artifact storage, and cancellation."""

    def __init__(
        self,
        store: JobStore,
        *,
        data_dir: Optional[Union[str, Path]] = None,
        artifact_store: Optional[ArtifactStore] = None,
        config: Optional[APIConfig] = None,
        dispatcher: Optional[JobDispatcher] = None,
        max_concurrent_jobs: Optional[int] = None,
        daily_job_limit: Optional[int] = None,
        max_deck_bytes: Optional[int] = None,
        max_job_wall_s: Optional[int] = None,
    ) -> None:
        self.store = store
        self.data_dir: Optional[Path] = (
            Path(data_dir).expanduser() if data_dir is not None else None
        )
        if artifact_store is not None:
            self.artifact_store: ArtifactStore = artifact_store
        elif self.data_dir is not None:
            self.artifact_store = LocalArtifactStore(self.data_dir)
        else:
            self.artifact_store = InMemoryArtifactStore()

        cfg = config if config is not None else APIConfig()
        self.max_concurrent_jobs: int = (
            max_concurrent_jobs if max_concurrent_jobs is not None else cfg.max_concurrent_jobs
        )
        self.daily_job_limit: int = (
            daily_job_limit if daily_job_limit is not None else cfg.daily_job_limit
        )
        self.max_deck_bytes: int = (
            max_deck_bytes if max_deck_bytes is not None else cfg.max_deck_bytes
        )
        self.max_job_wall_s: int = (
            max_job_wall_s if max_job_wall_s is not None else cfg.max_job_wall_s
        )
        self.dispatcher = dispatcher

        self._submit_lock = threading.Lock()
        self._tokens_lock = threading.Lock()
        self._tokens: Dict[str, CancellationToken] = {}

    @property
    def results_dir(self) -> Optional[Path]:
        if self.data_dir is None:
            return None
        d = self.data_dir / "results"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_cancellation_token(self, job_id: str) -> Optional[CancellationToken]:
        with self._tokens_lock:
            return self._tokens.get(job_id)

    def _result_key(self, job_id: str) -> str:
        return f"results/{job_id}.json"

    def submit(
        self,
        *,
        endpoint: str,
        deck_yaml: str,
        deck_hash: str,
        runner: Callable[[str], Dict[str, Any]],
        background_tasks: Optional[BackgroundTasks],
        request_json: Optional[Dict[str, Any]] = None,
        owner_subject: str = DEFAULT_OWNER_SUBJECT,
    ) -> JobRecord:
        deck_bytes = len(deck_yaml.encode("utf-8"))
        if deck_bytes > self.max_deck_bytes:
            raise APIError(
                status_code=413,
                code="DECK_TOO_LARGE",
                message=(
                    f"Deck payload ({deck_bytes} bytes) exceeds max_deck_bytes "
                    f"limit ({self.max_deck_bytes} bytes)."
                ),
                field="deck",
            )

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        created_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        day_start = now_utc.strftime("%Y-%m-%dT00:00:00Z")
        owner = owner_subject or DEFAULT_OWNER_SUBJECT

        with self._submit_lock:
            active_count = self.store.count_active()
            if active_count >= self.max_concurrent_jobs:
                raise APIError(
                    status_code=429,
                    code="CONCURRENCY_LIMIT_EXCEEDED",
                    message=(
                        f"Active job limit reached ({active_count}/{self.max_concurrent_jobs}). "
                        "Wait for a running job to finish or cancel an existing job."
                    ),
                )

            daily_count = self.store.count_created_since(day_start, owner_subject=owner)
            if daily_count >= self.daily_job_limit:
                raise APIError(
                    status_code=429,
                    code="DAILY_QUOTA_EXCEEDED",
                    message=(
                        f"Daily job quota reached ({daily_count}/{self.daily_job_limit}) "
                        f"for principal '{owner}'."
                    ),
                )

            job_id = uuid.uuid4().hex[:16]
            rec = JobRecord(
                job_id=job_id,
                endpoint=endpoint,
                status="queued",
                created_at=created_at,
                deck_yaml=deck_yaml,
                deck_hash=deck_hash,
                progress={"stage": "queued"},
                request_json=request_json,
                owner_subject=owner,
            )
            self.store.create(rec)

        if self.dispatcher is not None:
            self.dispatcher.dispatch(job_id, runner, background_tasks)
        elif background_tasks is not None:
            background_tasks.add_task(self.execute, job_id, runner)
        return rec

    def execute(self, job_id: str, runner: Callable[[str], Dict[str, Any]]) -> None:
        rec = self.store.get(job_id)
        if rec is None or rec.status == "cancelled":
            return

        token = CancellationToken(job_id)
        with self._tokens_lock:
            self._tokens[job_id] = token

        self.store.update(job_id, status="running", progress={"stage": "running"})

        try:
            token.check()
            result_payload = runner(job_id)
        except JobCancelledError:
            return
        except Exception as exc:
            cur = self.store.get(job_id)
            if token.is_cancelled or cur is None or cur.status == "cancelled":
                return
            self.store.update(
                job_id,
                status="failed",
                progress={"stage": "failed"},
                error={"code": type(exc).__name__.upper(), "message": str(exc)},
            )
            return
        finally:
            with self._tokens_lock:
                self._tokens.pop(job_id, None)

        # Re-check cancellation before persisting any result
        cur = self.store.get(job_id)
        if token.is_cancelled or cur is None or cur.status == "cancelled":
            return

        result_path_str = self.artifact_store.put_json(
            self._result_key(job_id), result_payload
        )
        self.store.update(
            job_id,
            status="done",
            progress={"stage": "done"},
            result_path=result_path_str,
        )

    def load_result(self, rec: JobRecord) -> Optional[Dict[str, Any]]:
        if rec.status != "done" or not rec.result_path:
            return None
        try:
            loaded = self.artifact_store.get_json(rec.result_path)
            if loaded is not None:
                return loaded
        except ValueError:
            pass
        if not rec.result_path.startswith(("memory://", "gs://")):
            p = Path(rec.result_path)
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
        return None

    def cancel_or_delete(
        self,
        job_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        rec = self.store.get(job_id)
        if rec is None:
            return False, None
        if owner_subject is not None and rec.owner_subject != owner_subject:
            return False, None

        if rec.status == "queued":
            if self.dispatcher is not None:
                self.dispatcher.cancel(job_id)
            with self._tokens_lock:
                tok = self._tokens.pop(job_id, None)
            if tok is not None:
                tok.cancel()
            self.store.delete(job_id)
            self._safe_delete_artifact(self._result_key(job_id))
            return True, "deleted"

        if rec.status == "running":
            self.store.update(
                job_id,
                status="cancelled",
                progress={"stage": "cancelled"},
                result_path=None,
            )
            with self._tokens_lock:
                tok = self._tokens.get(job_id)
            if tok is not None:
                tok.cancel()
            if self.dispatcher is not None:
                self.dispatcher.cancel(job_id)
            self._safe_delete_artifact(self._result_key(job_id))
            return True, "cancelled"

        # Terminal states (done, failed, cancelled): remove record + result artifact
        if rec.result_path:
            self._safe_delete_artifact(rec.result_path)
            if not rec.result_path.startswith(("memory://", "gs://")):
                p = Path(rec.result_path)
                if p.is_file():
                    p.unlink(missing_ok=True)
        self.store.delete(job_id)
        return True, "deleted"

    def _safe_delete_artifact(self, key: str) -> None:
        try:
            self.artifact_store.delete(key)
        except ValueError:
            pass
