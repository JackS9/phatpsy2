"""Job storage interface and Stage 1 minimal in-memory implementation.

Stage 2 replaces ``InMemoryJobStore`` with a SQLite-backed implementation of
``JobStore``, and future deployments can swap in a cloud storage backend behind
the same interface. No SQLite and no files are written in Stage 1.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


@dataclass(frozen=True)
class JobRecord:
    """Metadata record for an asynchronous calculation job (used from Stage 2)."""

    job_id: str
    endpoint: str
    status: JobStatus
    created_at: str
    deck_yaml: str
    deck_hash: str
    progress: Optional[Dict[str, Any]] = None
    result_path: Optional[str] = None
    error: Optional[Dict[str, Any]] = None


class JobStore(ABC):
    """Abstract job-storage interface (in-memory in Stage 1, SQLite in Stage 2)."""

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
    """Minimal thread-safe in-memory ``JobStore`` for Stage 1 boot and testing."""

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
