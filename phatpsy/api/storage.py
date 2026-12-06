"""Job storage interface, Stage 1 in-memory store, and Stage 2 SQLite store.

Both ``InMemoryJobStore`` and ``SQLiteJobStore`` implement the exact same
five-method ``JobStore`` ABC (``create``, ``get``, ``list``, ``update``,
``delete``) over ``JobRecord``, so future cloud backends can swap in behind
this interface without changing any route or worker code.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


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


class JobStore(ABC):
    """Abstract job-storage interface (in-memory for tests, SQLite for local server)."""

    @abstractmethod
    def create(self, record: JobRecord) -> JobRecord:
        """Persist a new job record."""

    @abstractmethod
    def get(self, job_id: str) -> Optional[JobRecord]:
        """Retrieve a job record by ID, or ``None`` if absent."""

    @abstractmethod
    def list(self, *, limit: int = 100, offset: int = 0) -> List[JobRecord]:
        """List stored job records in insertion order."""

    @abstractmethod
    def update(self, job_id: str, **fields: Any) -> Optional[JobRecord]:
        """Update fields on an existing job record and return the updated record."""

    @abstractmethod
    def delete(self, job_id: str) -> bool:
        """Delete a job record; returns ``True`` if it existed."""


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

    def list(self, *, limit: int = 100, offset: int = 0) -> List[JobRecord]:
        with self._lock:
            values = list(self._records.values())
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
                    request_json TEXT
                )
                """
            )
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "request_json" not in cols:
                self._conn.execute("ALTER TABLE jobs ADD COLUMN request_json TEXT")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        req_raw = row["request_json"] if "request_json" in row.keys() else None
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
        )

    def create(self, record: JobRecord) -> JobRecord:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, endpoint, status, created_at,
                        deck_yaml, deck_hash, progress, result_path, error, request_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def list(self, *, limit: int = 100, offset: int = 0) -> List[JobRecord]:
        with self._lock:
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
                    request_json = ?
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
