"""Job storage interface and backends (in-memory, SQLite, Firestore).

``InMemoryJobStore``, ``SQLiteJobStore``, and ``FirestoreJobStore`` implement
the same ``JobStore`` ABC (``create``, ``get``, ``list``, ``update``,
``delete``, plus quota query helpers ``count_active`` and
``count_created_since``) over ``JobRecord``, including ``owner_subject``
isolation so local and Cloud Run + Firestore deployments share one contract.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from phatpsy.api.config import APIConfig

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
DEFAULT_OWNER_SUBJECT = "local-user"


@dataclass(frozen=True)
class JobRecord:
    """Metadata record for an asynchronous calculation job."""

    job_id: str
    endpoint: str
    status: JobStatus
    created_at: str
    deck_yaml: str
    deck_hash: str
    progress: Optional[Dict[str, Any]] = None
    result_path: Optional[str] = None
    error: Optional[Dict[str, Any]] = None
    request_json: Optional[Dict[str, Any]] = None
    owner_subject: str = DEFAULT_OWNER_SUBJECT

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "endpoint": self.endpoint,
            "status": self.status,
            "created_at": self.created_at,
            "deck_yaml": self.deck_yaml,
            "deck_hash": self.deck_hash,
            "progress": self.progress,
            "result_path": self.result_path,
            "error": self.error,
            "request_json": self.request_json,
            "owner_subject": self.owner_subject,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobRecord":
        return cls(
            job_id=str(data["job_id"]),
            endpoint=str(data["endpoint"]),
            status=data["status"],
            created_at=str(data["created_at"]),
            deck_yaml=str(data["deck_yaml"]),
            deck_hash=str(data["deck_hash"]),
            progress=data.get("progress"),
            result_path=data.get("result_path"),
            error=data.get("error"),
            request_json=data.get("request_json"),
            owner_subject=str(data.get("owner_subject") or DEFAULT_OWNER_SUBJECT),
        )


class JobStore(ABC):
    """Abstract job-storage interface (in-memory, SQLite, or Firestore)."""

    @abstractmethod
    def create(self, record: JobRecord) -> JobRecord:
        """Persist a new job record."""

    @abstractmethod
    def get(self, job_id: str) -> Optional[JobRecord]:
        """Retrieve a job record by ID, or ``None`` if absent."""

    @abstractmethod
    def list(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        owner_subject: Optional[str] = None,
    ) -> List[JobRecord]:
        """List stored job records in insertion/creation order, optionally filtered by owner."""

    @abstractmethod
    def update(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        """Update fields on an existing job record and return the updated record."""

    @abstractmethod
    def delete(self, job_id: str) -> bool:
        """Delete a job record; returns ``True`` if it existed."""

    def count_active(self, *, owner_subject: Optional[str] = None) -> int:
        """Count jobs currently in ``queued`` or ``running`` state."""
        records = self.list(limit=100_000, offset=0, owner_subject=owner_subject)
        return sum(1 for r in records if r.status in ACTIVE_JOB_STATUSES)

    def count_created_since(
        self,
        since_iso: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> int:
        """Count jobs with ``created_at >= since_iso`` (UTC ISO-8601 string comparison)."""
        records = self.list(limit=100_000, offset=0, owner_subject=owner_subject)
        return sum(1 for r in records if r.created_at >= since_iso)

    def close(self) -> None:
        """Optional resource cleanup hook."""


class InMemoryJobStore(JobStore):
    """Minimal thread-safe in-memory ``JobStore`` (default for ``TestClient``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: Dict[str, JobRecord] = {}

    def create(self, record: JobRecord) -> JobRecord:
        with self._lock:
            if record.job_id in self._records:
                raise ValueError(f"Job '{record.job_id}' already exists.")
            self._records[record.job_id] = record
            return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._records.get(job_id)

    def list(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        owner_subject: Optional[str] = None,
    ) -> List[JobRecord]:
        with self._lock:
            values = list(self._records.values())
        if owner_subject is not None:
            values = [r for r in values if r.owner_subject == owner_subject]
        return values[offset : offset + limit]

    def update(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None:
                return None
            updated = replace(rec, **fields)
            self._records[job_id] = updated
            return updated

    def delete(self, job_id: str) -> bool:
        with self._lock:
            return self._records.pop(job_id, None) is not None


class SQLiteJobStore(JobStore):
    """SQLite-backed ``JobStore`` persisting jobs to ``<data-dir>/jobs.db``."""

    def __init__(self, db_path: Union[str, Path]) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT UNIQUE NOT NULL,
                    endpoint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    deck_yaml TEXT NOT NULL,
                    deck_hash TEXT NOT NULL,
                    progress TEXT,
                    result_path TEXT,
                    error TEXT,
                    request_json TEXT,
                    owner_subject TEXT NOT NULL DEFAULT 'local-user'
                )
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "request_json" not in cols:
                self._conn.execute("ALTER TABLE jobs ADD COLUMN request_json TEXT")
            if "owner_subject" not in cols:
                self._conn.execute(
                    "ALTER TABLE jobs ADD COLUMN owner_subject TEXT NOT NULL DEFAULT 'local-user'"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        keys = row.keys()
        req_raw = row["request_json"] if "request_json" in keys else None
        owner_raw = row["owner_subject"] if "owner_subject" in keys else None
        return JobRecord(
            job_id=row["job_id"],
            endpoint=row["endpoint"],
            status=row["status"],
            created_at=row["created_at"],
            deck_yaml=row["deck_yaml"],
            deck_hash=row["deck_hash"],
            progress=json.loads(row["progress"]) if row["progress"] is not None else None,
            result_path=row["result_path"],
            error=json.loads(row["error"]) if row["error"] is not None else None,
            request_json=json.loads(req_raw) if req_raw is not None else None,
            owner_subject=str(owner_raw) if owner_raw else DEFAULT_OWNER_SUBJECT,
        )

    def create(self, record: JobRecord) -> JobRecord:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, endpoint, status, created_at,
                        deck_yaml, deck_hash, progress, result_path, error,
                        request_json, owner_subject
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.job_id,
                        record.endpoint,
                        record.status,
                        record.created_at,
                        record.deck_yaml,
                        record.deck_hash,
                        json.dumps(record.progress) if record.progress is not None else None,
                        record.result_path,
                        json.dumps(record.error) if record.error is not None else None,
                        json.dumps(record.request_json, default=str)
                        if record.request_json is not None
                        else None,
                        record.owner_subject or DEFAULT_OWNER_SUBJECT,
                    ),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Job '{record.job_id}' already exists.") from exc
            return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        owner_subject: Optional[str] = None,
    ) -> List[JobRecord]:
        with self._lock:
            if owner_subject is not None:
                rows = self._conn.execute(
                    "SELECT * FROM jobs WHERE owner_subject = ? ORDER BY seq ASC LIMIT ? OFFSET ?",
                    (owner_subject, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY seq ASC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def update(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            rec = self._row_to_record(row)
            updated = replace(rec, **fields)
            self._conn.execute(
                """
                UPDATE jobs
                SET endpoint = ?, status = ?, created_at = ?, deck_yaml = ?,
                    deck_hash = ?, progress = ?, result_path = ?, error = ?,
                    request_json = ?, owner_subject = ?
                WHERE job_id = ?
                """,
                (
                    updated.endpoint,
                    updated.status,
                    updated.created_at,
                    updated.deck_yaml,
                    updated.deck_hash,
                    json.dumps(updated.progress) if updated.progress is not None else None,
                    updated.result_path,
                    json.dumps(updated.error) if updated.error is not None else None,
                    json.dumps(updated.request_json, default=str)
                    if updated.request_json is not None
                    else None,
                    updated.owner_subject or DEFAULT_OWNER_SUBJECT,
                    job_id,
                ),
            )
            self._conn.commit()
            return updated

    def delete(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def count_active(self, *, owner_subject: Optional[str] = None) -> int:
        with self._lock:
            if owner_subject is not None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('queued', 'running') AND owner_subject = ?",
                    (owner_subject,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('queued', 'running')"
                ).fetchone()
        return int(row["c"]) if row is not None else 0

    def count_created_since(
        self,
        since_iso: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> int:
        with self._lock:
            if owner_subject is not None:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE created_at >= ? AND owner_subject = ?",
                    (since_iso, owner_subject),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE created_at >= ?",
                    (since_iso,),
                ).fetchone()
        return int(row["c"]) if row is not None else 0


class FirestoreJobStore(JobStore):
    """Google Cloud Firestore ``JobStore`` with lazy ``google-cloud-firestore`` import."""

    def __init__(
        self,
        collection_name: str = "phatpsy_jobs",
        *,
        project: Optional[str] = None,
        client: Any = None,
    ) -> None:
        cname = collection_name.strip()
        if not cname:
            raise ValueError("FirestoreJobStore requires a non-empty collection_name.")
        self.collection_name = cname
        self.project = project
        if client is None:
            try:
                from google.cloud import firestore
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-firestore is required for FirestoreJobStore. "
                    "Install optional GCP dependencies or inject a client."
                ) from exc
            client = firestore.Client(project=project)
        self._client = client
        self._collection = client.collection(self.collection_name)

    def create(self, record: JobRecord) -> JobRecord:
        doc_ref = self._collection.document(record.job_id)
        payload = record.to_dict()
        if hasattr(doc_ref, "create"):
            try:
                doc_ref.create(payload)
            except Exception as exc:
                if "already exists" in str(exc).lower() or type(exc).__name__ in (
                    "AlreadyExists",
                    "Conflict",
                ):
                    raise ValueError(f"Job '{record.job_id}' already exists.") from exc
                raise
        else:
            snap = doc_ref.get()
            if getattr(snap, "exists", False):
                raise ValueError(f"Job '{record.job_id}' already exists.")
            doc_ref.set(payload)
        return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        snap = self._collection.document(job_id).get()
        if not getattr(snap, "exists", False):
            return None
        data = snap.to_dict()
        if not isinstance(data, dict):
            return None
        return JobRecord.from_dict(data)

    def list(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        owner_subject: Optional[str] = None,
    ) -> List[JobRecord]:
        records: List[JobRecord] = []
        for snap in self._collection.stream():
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if not isinstance(data, dict):
                continue
            rec = JobRecord.from_dict(data)
            if owner_subject is not None and rec.owner_subject != owner_subject:
                continue
            records.append(rec)
        records.sort(key=lambda r: (r.created_at, r.job_id))
        return records[offset : offset + limit]

    def update(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        doc_ref = self._collection.document(job_id)
        snap = doc_ref.get()
        if not getattr(snap, "exists", False):
            return None
        data = snap.to_dict()
        if not isinstance(data, dict):
            return None
        rec = JobRecord.from_dict(data)
        updated = replace(rec, **fields)
        doc_ref.set(updated.to_dict())
        return updated

    def delete(self, job_id: str) -> bool:
        doc_ref = self._collection.document(job_id)
        snap = doc_ref.get()
        if not getattr(snap, "exists", False):
            return False
        doc_ref.delete()
        return True


def build_job_store(
    config: APIConfig,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    firestore_client: Any = None,
) -> JobStore:
    """Construct the configured ``JobStore`` from ``APIConfig``."""
    backend = config.storage_backend
    if backend == "memory":
        return InMemoryJobStore()
    if backend == "sqlite":
        base = (
            Path(data_dir).expanduser()
            if data_dir is not None
            else (
                config.data_dir
                if config.data_dir is not None
                else Path.home() / ".phatpsy"
            )
        )
        return SQLiteJobStore(base / "jobs.db")
    if backend == "firestore":
        return FirestoreJobStore(
            collection_name=config.firestore_collection,
            project=config.gcp_project,
            client=firestore_client,
        )
    raise ValueError(f"Unsupported storage_backend: {backend!r}")
