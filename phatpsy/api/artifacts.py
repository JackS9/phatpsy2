"""Artifact storage interface and backends (in-memory, local filesystem, GCS).

Provides a single ``ArtifactStore`` ABC for job results (JSON), volumetric cube
files, and auxiliary calculation artifacts so local runs and Cloud Run + GCS
deployments share the exact same persistence contract (ROADMAP:246).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union

from phatpsy.api.config import APIConfig


def _normalize_key(key: str) -> str:
    cleaned = key.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Artifact key must be non-empty.")
    parts = Path(cleaned).parts
    if any(part == ".." for part in parts):
        raise ValueError(f"Artifact key must not contain '..': {key!r}")
    return "/".join(parts)


class ArtifactStore(ABC):
    """Abstract binary/JSON artifact store."""

    @abstractmethod
    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Persist bytes under ``key`` and return a backend-specific URI/path."""

    @abstractmethod
    def get_bytes(self, key: str) -> Optional[bytes]:
        """Retrieve bytes for ``key`` (or URI returned by ``put_bytes``), or ``None``."""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete artifact ``key``; returns ``True`` if it existed."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return ``True`` if artifact ``key`` exists."""

    def put_text(
        self,
        key: str,
        text: str,
        *,
        content_type: str = "text/plain; charset=utf-8",
    ) -> str:
        return self.put_bytes(key, text.encode("utf-8"), content_type=content_type)

    def get_text(self, key: str) -> Optional[str]:
        raw = self.get_bytes(key)
        return raw.decode("utf-8") if raw is not None else None

    def put_json(self, key: str, payload: Dict[str, Any]) -> str:
        serialized = json.dumps(payload, indent=2, default=str).encode("utf-8")
        return self.put_bytes(key, serialized, content_type="application/json")

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        raw = self.get_bytes(key)
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))


class InMemoryArtifactStore(ArtifactStore):
    """Thread-safe in-memory ``ArtifactStore`` (default for ``TestClient``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blobs: Dict[str, bytes] = {}

    @staticmethod
    def _strip_uri(key: str) -> str:
        if key.startswith("memory://"):
            key = key[len("memory://") :]
        return _normalize_key(key)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        norm = self._strip_uri(key)
        with self._lock:
            self._blobs[norm] = bytes(data)
        return f"memory://{norm}"

    def get_bytes(self, key: str) -> Optional[bytes]:
        norm = self._strip_uri(key)
        with self._lock:
            return self._blobs.get(norm)

    def delete(self, key: str) -> bool:
        norm = self._strip_uri(key)
        with self._lock:
            return self._blobs.pop(norm, None) is not None

    def exists(self, key: str) -> bool:
        norm = self._strip_uri(key)
        with self._lock:
            return norm in self._blobs


class LocalArtifactStore(ArtifactStore):
    """Local filesystem ``ArtifactStore`` rooted at ``base_dir`` with atomic writes."""

    def __init__(self, base_dir: Union[str, Path]) -> None:
        self.base_dir = Path(base_dir).expanduser().resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, key: str) -> Path:
        raw_path = Path(key)
        if raw_path.is_absolute():
            candidate = raw_path.resolve()
        else:
            norm = _normalize_key(key)
            candidate = (self.base_dir / norm).resolve()
        try:
            candidate.relative_to(self.base_dir)
        except ValueError as exc:
            raise ValueError(
                f"Artifact path {key!r} escapes base_dir {str(self.base_dir)!r}."
            ) from exc
        return candidate

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        target = self._resolve_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".phatpsy_tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return str(target)

    def get_bytes(self, key: str) -> Optional[bytes]:
        target = self._resolve_path(key)
        if not target.is_file():
            return None
        return target.read_bytes()

    def delete(self, key: str) -> bool:
        target = self._resolve_path(key)
        if not target.is_file():
            return False
        target.unlink(missing_ok=True)
        return True

    def exists(self, key: str) -> bool:
        target = self._resolve_path(key)
        return target.is_file()


class GCSArtifactStore(ArtifactStore):
    """Google Cloud Storage ``ArtifactStore`` with lazy ``google-cloud-storage`` import."""

    def __init__(
        self,
        bucket_name: str,
        *,
        prefix: str = "phatpsy",
        project: Optional[str] = None,
        client: Any = None,
    ) -> None:
        bname = bucket_name.strip()
        if not bname:
            raise ValueError("GCSArtifactStore requires a non-empty bucket_name.")
        self.bucket_name = bname
        self.prefix = prefix.strip().strip("/")
        self.project = project
        if client is None:
            try:
                from google.cloud import storage as gcs_storage
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-storage is required for GCSArtifactStore. "
                    "Install optional GCP dependencies or inject a client."
                ) from exc
            client = gcs_storage.Client(project=project)
        self._client = client
        self._bucket = client.bucket(self.bucket_name)

    def _blob_name(self, key: str) -> str:
        gs_prefix = f"gs://{self.bucket_name}/"
        if key.startswith(gs_prefix):
            return _normalize_key(key[len(gs_prefix) :])
        if key.startswith("gs://"):
            raise ValueError(
                f"GCS URI {key!r} does not belong to bucket {self.bucket_name!r}."
            )
        norm = _normalize_key(key)
        if self.prefix:
            if norm == self.prefix or norm.startswith(f"{self.prefix}/"):
                return norm
            return f"{self.prefix}/{norm}"
        return norm

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        blob_name = self._blob_name(key)
        blob = self._bucket.blob(blob_name)
        blob.upload_from_string(data, content_type=content_type)
        return f"gs://{self.bucket_name}/{blob_name}"

    def get_bytes(self, key: str) -> Optional[bytes]:
        blob_name = self._blob_name(key)
        blob = self._bucket.blob(blob_name)
        if not blob.exists():
            return None
        return bytes(blob.download_as_bytes())

    def delete(self, key: str) -> bool:
        blob_name = self._blob_name(key)
        blob = self._bucket.blob(blob_name)
        if not blob.exists():
            return False
        blob.delete()
        return True

    def exists(self, key: str) -> bool:
        blob_name = self._blob_name(key)
        blob = self._bucket.blob(blob_name)
        return bool(blob.exists())


def build_artifact_store(
    config: APIConfig,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    gcs_client: Any = None,
) -> ArtifactStore:
    """Construct the configured ``ArtifactStore`` from ``APIConfig``."""
    backend = config.artifact_backend
    if backend == "memory":
        return InMemoryArtifactStore()
    if backend == "local":
        base = (
            Path(data_dir).expanduser()
            if data_dir is not None
            else (
                config.data_dir
                if config.data_dir is not None
                else Path.home() / ".phatpsy"
            )
        )
        return LocalArtifactStore(base)
    if backend == "gcs":
        if not config.gcs_bucket:
            raise ValueError(
                "PHATPSY_GCS_BUCKET is required when PHATPSY_ARTIFACT_BACKEND=gcs."
            )
        return GCSArtifactStore(
            bucket_name=config.gcs_bucket,
            prefix=config.gcs_prefix,
            project=config.gcp_project,
            client=gcs_client,
        )
    raise ValueError(f"Unsupported artifact_backend: {backend!r}")
