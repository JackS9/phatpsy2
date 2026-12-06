"""Background job manager for Stage 2 asynchronous compute endpoints.

Uses FastAPI ``BackgroundTasks`` (in-process worker inheriting ``THREADS=1``).
Cancellation semantics:
- ``DELETE /api/v1/jobs/{id}`` on a **queued** job removes it from the store
  before execution begins (real cancellation).
- ``DELETE /api/v1/jobs/{id}`` on a **running** job marks it ``cancelled`` and
  discards its result upon completion (no result file or payload is stored).
- ``DELETE /api/v1/jobs/{id}`` on a finished/failed/cancelled job removes the
  record and any on-disk result file.
"""

from __future__ import annotations

import datetime
import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

from fastapi import BackgroundTasks

from phatpsy.api.storage import JobRecord, JobStore

DEFAULT_DATA_DIR = Path.home() / ".phatpsy"


class JobManager:
    """Coordinates job submission, background execution, result persistence, and cancellation."""

    def __init__(
        self,
        store: JobStore,
        *,
        data_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.store = store
        self.data_dir: Optional[Path] = (
            Path(data_dir).expanduser() if data_dir is not None else None
        )
        self._mem_lock = threading.Lock()
        self._mem_results: Dict[str, Dict[str, Any]] = {}

    @property
    def results_dir(self) -> Optional[Path]:
        if self.data_dir is None:
            return None
        d = self.data_dir / "results"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def submit(
        self,
        *,
        endpoint: str,
        deck_yaml: str,
        deck_hash: str,
        runner: Callable[[str], Dict[str, Any]],
        background_tasks: BackgroundTasks,
        request_json: Optional[Dict[str, Any]] = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:16]
        created_at = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        rec = JobRecord(
            job_id=job_id,
            endpoint=endpoint,
            status="queued",
            created_at=created_at,
            deck_yaml=deck_yaml,
            deck_hash=deck_hash,
            progress={"stage": "queued"},
            request_json=request_json,
        )
        self.store.create(rec)
        background_tasks.add_task(self.execute, job_id, runner)
        return rec

    def execute(self, job_id: str, runner: Callable[[str], Dict[str, Any]]) -> None:
        rec = self.store.get(job_id)
        if rec is None or rec.status == "cancelled":
            return

        self.store.update(job_id, status="running", progress={"stage": "running"})

        try:
            result_payload = runner(job_id)
        except Exception as exc:
            cur = self.store.get(job_id)
            if cur is None or cur.status == "cancelled":
                return
            self.store.update(
                job_id,
                status="failed",
                progress={"stage": "failed"},
                error={"code": type(exc).__name__.upper(), "message": str(exc)},
            )
            return

        # Re-check cancellation before persisting any result
        cur = self.store.get(job_id)
        if cur is None or cur.status == "cancelled":
            return

        result_path_str: Optional[str] = None
        if self.results_dir is not None:
            out_file = self.results_dir / f"{job_id}.json"
            out_file.write_text(
                json.dumps(result_payload, indent=2, default=str),
                encoding="utf-8",
            )
            result_path_str = str(out_file)
        else:
            with self._mem_lock:
                self._mem_results[job_id] = result_payload
            result_path_str = f"memory://{job_id}.json"

        self.store.update(
            job_id,
            status="done",
            progress={"stage": "done"},
            result_path=result_path_str,
        )

    def load_result(self, rec: JobRecord) -> Optional[Dict[str, Any]]:
        if rec.status != "done" or not rec.result_path:
            return None
        if rec.result_path.startswith("memory://"):
            with self._mem_lock:
                return self._mem_results.get(rec.job_id)
        p = Path(rec.result_path)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def cancel_or_delete(self, job_id: str) -> Tuple[bool, Optional[str]]:
        rec = self.store.get(job_id)
        if rec is None:
            return False, None

        if rec.status == "queued":
            self.store.delete(job_id)
            with self._mem_lock:
                self._mem_results.pop(job_id, None)
            return True, "deleted"

        if rec.status == "running":
            self.store.update(
                job_id,
                status="cancelled",
                progress={"stage": "cancelled"},
                result_path=None,
            )
            with self._mem_lock:
                self._mem_results.pop(job_id, None)
            return True, "cancelled"

        # Terminal states (done, failed, cancelled): remove record + result file
        if rec.result_path and not rec.result_path.startswith("memory://"):
            p = Path(rec.result_path)
            if p.is_file():
                p.unlink(missing_ok=True)
        with self._mem_lock:
            self._mem_results.pop(job_id, None)
        self.store.delete(job_id)
        return True, "deleted"
