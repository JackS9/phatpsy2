"""Three-tier pluggable storage for the PHATPSY 2.0 spectator-atom library (Stage 2: R4, R5).

Implements the approved three-tier storage contract mirroring
``phatpsy/api/storage.py`` and ``phatpsy/api/artifacts.py``:

1. **Bundled curated tier (read-only):** ``phatpsy/data/spectator_library/`` shipped
   in wheel ``package-data`` (separate from protected ``phatpsy/data/*_sto.json``
   basis files).
2. **User local tier (writable default):** ``~/.phatpsy/spectator_library/``
   (overridable via ``PHATPSY_SPECTATOR_LIBRARY_DIR``), backed by
   ``SQLiteSpectatorIndexStore`` (``index.db``) + ``LocalArtifactStore``.
3. **GCP cloud tier (writable, ``owner_subject``-scoped):**
   ``FirestoreSpectatorIndexStore`` (lazy ``google-cloud-firestore`` import,
   default collection ``phatpsy_spectator_library``) + ``GCSArtifactStore``
   (blobs under ``spectator_library/entries/<content_hash>.json``).

Resolution precedence: explicit path > user/cloud tier > bundled curated tier.
Entries are immutable and content-addressed by ``content_hash``; ``load_entry`` and
``verify_all`` enforce R5 invalidation and integrity checks on every read.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from phatpsy.api.artifacts import (
    ArtifactStore,
    GCSArtifactStore,
    InMemoryArtifactStore,
    LocalArtifactStore,
)
from phatpsy.api.config import APIConfig
from phatpsy.api.storage import DEFAULT_OWNER_SUBJECT
from phatpsy.spectator_library import (
    PHYSICS_COMPAT_VERSION,
    SPECTATOR_LIBRARY_SCHEMA_VERSION,
    VALID_SITE_CLASSES,
    InvalidationReport,
    SpectatorAdmissionError,
    SpectatorInvalidationError,
    check_entry_validity,
    compute_embedded_state_content_hash,
)
from phatpsy.state import EmbeddedAtomState

CURATED_OWNER_SUBJECT: str = "curated"
DEFAULT_BUNDLED_LIBRARY_DIR: Path = Path(__file__).resolve().parent / "data" / "spectator_library"
DEFAULT_SPECTATOR_BLOB_PREFIX: str = "spectator_library"
DEFAULT_SPECTATOR_FIRESTORE_COLLECTION: str = "phatpsy_spectator_library"

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _sanitize_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw).strip())
    if not cleaned:
        raise ValueError(f"Invalid empty spectator library identifier: {raw!r}")
    return cleaned


def _content_hash_hex(content_hash: str) -> str:
    s = str(content_hash).strip()
    if s.startswith("sha256:"):
        s = s[len("sha256:") :]
    return _sanitize_id(s)


def default_entry_id(
    element: str,
    site_class: str,
    basis_name: str,
    content_hash: str,
) -> str:
    """Build deterministic immutable default ID ``<Elem>_<site_class>_<basis>_<hash12>``."""
    el = str(element).strip().capitalize() or "X"
    sc = str(site_class).strip().lower() or "unknown"
    bn = str(basis_name).strip() or "unknown"
    hx = _content_hash_hex(content_hash)[:12]
    return _sanitize_id(f"{el}_{sc}_{bn}_{hx}")


@dataclass(frozen=True)
class SpectatorLibraryRecord:
    """Immutable metadata index record for a stored spectator-atom library entry."""

    entry_id: str
    content_hash: str
    element: str
    atomic_number: int
    site_class: str
    crystal_structure: Optional[str] = None
    facet: Optional[str] = None
    layer_index: Optional[int] = None
    coordination_number: Optional[int] = None
    r_nn_bohr: Optional[float] = None
    basis_name: str = ""
    basis_hash: str = ""
    n_ao: int = 0
    integral_backend: str = "sto_ng"
    sto_ng_primitives: Optional[int] = 6
    method: Optional[str] = None
    core_embedding: Optional[str] = None
    environment_embedding: Optional[str] = None
    n_alpha: float = 0.0
    n_beta: float = 0.0
    net_spin: float = 0.0
    net_charge: float = 0.0
    spin_ordering: str = "closed_shell"
    local_geometry_hash: Optional[str] = None
    source_deck_hash: Optional[str] = None
    tier: str = "standard"
    storage_tier: str = "local"
    owner_subject: str = DEFAULT_OWNER_SUBJECT
    blob_uri: str = ""
    schema_version: str = SPECTATOR_LIBRARY_SCHEMA_VERSION
    physics_compat_version: int = PHYSICS_COMPAT_VERSION
    engine_version: str = ""
    build_commit: str = "unknown"
    blas_backend: Optional[str] = None
    created_at_utc: str = ""
    tags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SpectatorLibraryRecord":
        raw_tags = data.get("tags") or ()
        return cls(
            entry_id=str(data["entry_id"]),
            content_hash=str(data["content_hash"]),
            element=str(data["element"]).strip().capitalize(),
            atomic_number=int(data.get("atomic_number", 0)),
            site_class=str(data["site_class"]),
            crystal_structure=data.get("crystal_structure"),
            facet=data.get("facet"),
            layer_index=(int(data["layer_index"]) if data.get("layer_index") is not None else None),
            coordination_number=(
                int(data["coordination_number"])
                if data.get("coordination_number") is not None
                else None
            ),
            r_nn_bohr=(float(data["r_nn_bohr"]) if data.get("r_nn_bohr") is not None else None),
            basis_name=str(data.get("basis_name", "")),
            basis_hash=str(data.get("basis_hash", "")),
            n_ao=int(data.get("n_ao", 0)),
            integral_backend=str(data.get("integral_backend", "sto_ng")),
            sto_ng_primitives=(
                int(data["sto_ng_primitives"])
                if data.get("sto_ng_primitives") is not None
                else None
            ),
            method=data.get("method"),
            core_embedding=data.get("core_embedding"),
            environment_embedding=data.get("environment_embedding"),
            n_alpha=float(data.get("n_alpha", 0.0)),
            n_beta=float(data.get("n_beta", 0.0)),
            net_spin=float(data.get("net_spin", 0.0)),
            net_charge=float(data.get("net_charge", 0.0)),
            spin_ordering=str(data.get("spin_ordering", "closed_shell")),
            local_geometry_hash=data.get("local_geometry_hash"),
            source_deck_hash=data.get("source_deck_hash"),
            tier=str(data.get("tier", "standard")),
            storage_tier=str(data.get("storage_tier", "local")),
            owner_subject=str(data.get("owner_subject") or DEFAULT_OWNER_SUBJECT),
            blob_uri=str(data.get("blob_uri", "")),
            schema_version=str(data.get("schema_version", SPECTATOR_LIBRARY_SCHEMA_VERSION)),
            physics_compat_version=int(data.get("physics_compat_version", PHYSICS_COMPAT_VERSION)),
            engine_version=str(data.get("engine_version", "")),
            build_commit=str(data.get("build_commit", "unknown")),
            blas_backend=data.get("blas_backend"),
            created_at_utc=str(data.get("created_at_utc", "")),
            tags=tuple(str(t) for t in raw_tags),
        )

    @classmethod
    def from_embedded_state(
        cls,
        entry: EmbeddedAtomState,
        *,
        blob_uri: str,
        storage_tier: str,
        owner_subject: str,
        entry_id: Optional[str] = None,
        tier: Optional[str] = None,
        tags: Sequence[str] = (),
    ) -> "SpectatorLibraryRecord":
        prov = entry.provenance if isinstance(entry.provenance, Mapping) else {}
        site = prov.get("site") if isinstance(prov.get("site"), Mapping) else {}
        spin = prov.get("spin") if isinstance(prov.get("spin"), Mapping) else {}
        basis = prov.get("basis") if isinstance(prov.get("basis"), Mapping) else {}
        method = prov.get("method") if isinstance(prov.get("method"), Mapping) else {}
        prod = prov.get("producing_run") if isinstance(prov.get("producing_run"), Mapping) else {}
        code_v = prov.get("code_version") if isinstance(prov.get("code_version"), Mapping) else {}
        where = prov.get("where_ran") if isinstance(prov.get("where_ran"), Mapping) else {}
        adm = prov.get("admission") if isinstance(prov.get("admission"), Mapping) else {}

        c_hash = str(prov.get("content_hash") or compute_embedded_state_content_hash(entry))
        sc = str(entry.site_class or site.get("site_class") or "")
        b_name = str(entry.basis_name or basis.get("basis_name") or "")
        eid = (
            _sanitize_id(entry_id)
            if entry_id
            else default_entry_id(entry.element, sc, b_name, c_hash)
        )
        eff_tier = str(tier or adm.get("tier") or "standard")
        if eff_tier == "rejected":
            eff_tier = "experimental"
        n_ao_val = int(
            basis.get("n_ao")
            or sum(2 * int(bf.get("l", 0)) + 1 for bf in (entry.basis_functions or []))
        )
        return cls(
            entry_id=eid,
            content_hash=c_hash,
            element=str(entry.element).strip().capitalize(),
            atomic_number=int(entry.atomic_number),
            site_class=sc,
            crystal_structure=site.get("crystal_structure"),
            facet=site.get("facet"),
            layer_index=(int(site["layer_index"]) if site.get("layer_index") is not None else None),
            coordination_number=(
                int(site["coordination_number"])
                if site.get("coordination_number") is not None
                else None
            ),
            r_nn_bohr=(float(site["r_nn_bohr"]) if site.get("r_nn_bohr") is not None else None),
            basis_name=b_name,
            basis_hash=str(basis.get("basis_hash") or ""),
            n_ao=n_ao_val,
            integral_backend=str(basis.get("integral_backend") or "sto_ng"),
            sto_ng_primitives=(
                int(basis["sto_ng_primitives"])
                if basis.get("sto_ng_primitives") is not None
                else None
            ),
            method=method.get("method"),
            core_embedding=basis.get("core_embedding"),
            environment_embedding=basis.get("environment_embedding"),
            n_alpha=float(entry.alpha_spin),
            n_beta=float(entry.beta_spin),
            net_spin=float(entry.net_spin),
            net_charge=float(entry.net_charge),
            spin_ordering=str(
                spin.get("spin_ordering")
                or ("closed_shell" if abs(entry.net_spin) <= 1.0e-6 else "polarized")
            ),
            local_geometry_hash=site.get("local_geometry_hash"),
            source_deck_hash=prod.get("source_deck_hash"),
            tier=eff_tier,
            storage_tier=str(storage_tier),
            owner_subject=str(owner_subject or DEFAULT_OWNER_SUBJECT),
            blob_uri=str(blob_uri),
            schema_version=str(
                entry.schema_version or code_v.get("schema_version") or SPECTATOR_LIBRARY_SCHEMA_VERSION
            ),
            physics_compat_version=int(
                code_v.get("physics_compat_version", PHYSICS_COMPAT_VERSION)
            ),
            engine_version=str(code_v.get("engine_version", "")),
            build_commit=str(code_v.get("build_commit") or "unknown"),
            blas_backend=where.get("blas_backend"),
            created_at_utc=str(prod.get("created_at_utc", "")),
            tags=tuple(sorted({str(t).strip() for t in tags if str(t).strip()})),
        )


def _matches_filters(
    rec: SpectatorLibraryRecord,
    *,
    element: Optional[str] = None,
    site_class: Optional[str] = None,
    basis_name: Optional[str] = None,
    basis_hash: Optional[str] = None,
    tier: Optional[str] = None,
    owner_subject: Optional[str] = None,
) -> bool:
    if owner_subject is not None and rec.owner_subject != owner_subject:
        return False
    if element is not None and rec.element.lower() != str(element).strip().lower():
        return False
    if site_class is not None and rec.site_class.lower() != str(site_class).strip().lower():
        return False
    if basis_name is not None and rec.basis_name.lower() != str(basis_name).strip().lower():
        return False
    if basis_hash is not None and rec.basis_hash != str(basis_hash).strip():
        return False
    if tier is not None and rec.tier.lower() != str(tier).strip().lower():
        return False
    return True


class SpectatorIndexStore(ABC):
    """Abstract metadata index store for spectator-atom library entries."""

    @abstractmethod
    def put(self, record: SpectatorLibraryRecord) -> SpectatorLibraryRecord:
        """Persist ``record``. Idempotent if ``content_hash`` matches; raises ``ValueError`` otherwise."""

    @abstractmethod
    def get(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        """Fetch a record by ``entry_id`` (optionally scoped by ``owner_subject``)."""

    @abstractmethod
    def get_by_content_hash(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        """Fetch a record by immutable ``content_hash``."""

    @abstractmethod
    def list(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        """List matching records in deterministic order."""

    @abstractmethod
    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> bool:
        """Delete a record; returns ``True`` if it existed."""

    @abstractmethod
    def count_by_content_hash(self, content_hash: str) -> int:
        """Count index records referencing ``content_hash`` across all owners."""

    def close(self) -> None:
        """Optional resource cleanup hook."""


class BundledSpectatorIndexStore(SpectatorIndexStore):
    """Read-only index store backed by ``catalog.json`` shipped inside package data."""

    def __init__(self, bundled_dir: Union[str, Path] = DEFAULT_BUNDLED_LIBRARY_DIR) -> None:
        self.bundled_dir = Path(bundled_dir).resolve()
        self.catalog_path = self.bundled_dir / "catalog.json"
        self._records: Dict[str, SpectatorLibraryRecord] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.catalog_path.is_file():
            self._records = {}
            return
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        loaded: Dict[str, SpectatorLibraryRecord] = {}
        for item in data.get("entries") or []:
            norm = dict(item)
            norm["storage_tier"] = "bundled"
            norm["owner_subject"] = CURATED_OWNER_SUBJECT
            norm["tier"] = "curated"
            rec = SpectatorLibraryRecord.from_dict(norm)
            loaded[rec.entry_id] = rec
        self._records = loaded

    def put(self, record: SpectatorLibraryRecord) -> SpectatorLibraryRecord:
        raise PermissionError("Bundled curated spectator library is read-only.")

    def get(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        if owner_subject is not None and owner_subject != CURATED_OWNER_SUBJECT:
            return None
        return self._records.get(entry_id)

    def get_by_content_hash(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        if owner_subject is not None and owner_subject != CURATED_OWNER_SUBJECT:
            return None
        for rec in self._records.values():
            if rec.content_hash == content_hash:
                return rec
        return None

    def list(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        rows = [
            rec
            for rec in self._records.values()
            if _matches_filters(
                rec,
                element=element,
                site_class=site_class,
                basis_name=basis_name,
                basis_hash=basis_hash,
                tier=tier,
                owner_subject=owner_subject,
            )
        ]
        rows.sort(key=lambda r: (r.element, r.site_class, r.basis_name, r.entry_id))
        return rows[offset : offset + limit]

    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> bool:
        raise PermissionError("Bundled curated spectator library is read-only.")

    def count_by_content_hash(self, content_hash: str) -> int:
        return sum(1 for r in self._records.values() if r.content_hash == content_hash)


class InMemorySpectatorIndexStore(SpectatorIndexStore):
    """Thread-safe in-memory ``SpectatorIndexStore`` keyed by ``(owner_subject, entry_id)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: Dict[Tuple[str, str], SpectatorLibraryRecord] = {}

    def put(self, record: SpectatorLibraryRecord) -> SpectatorLibraryRecord:
        key = (record.owner_subject, record.entry_id)
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                if existing.content_hash == record.content_hash:
                    return existing
                raise ValueError(
                    f"Immutable spectator entry conflict for '{record.entry_id}' "
                    f"(owner={record.owner_subject!r}): existing content_hash "
                    f"{existing.content_hash!r} != new {record.content_hash!r}."
                )
            self._records[key] = record
            return record

    def get(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        with self._lock:
            if owner_subject is not None:
                return self._records.get((owner_subject, entry_id))
            for (_, eid), rec in self._records.items():
                if eid == entry_id:
                    return rec
            return None

    def get_by_content_hash(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        with self._lock:
            for rec in self._records.values():
                if rec.content_hash == content_hash and (
                    owner_subject is None or rec.owner_subject == owner_subject
                ):
                    return rec
            return None

    def list(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        with self._lock:
            values = list(self._records.values())
        rows = [
            rec
            for rec in values
            if _matches_filters(
                rec,
                element=element,
                site_class=site_class,
                basis_name=basis_name,
                basis_hash=basis_hash,
                tier=tier,
                owner_subject=owner_subject,
            )
        ]
        rows.sort(key=lambda r: (r.element, r.site_class, r.basis_name, r.entry_id))
        return rows[offset : offset + limit]

    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> bool:
        with self._lock:
            if owner_subject is not None:
                return self._records.pop((owner_subject, entry_id), None) is not None
            keys = [k for k in self._records if k[1] == entry_id]
            for k in keys:
                self._records.pop(k, None)
            return bool(keys)

    def count_by_content_hash(self, content_hash: str) -> int:
        with self._lock:
            return sum(1 for r in self._records.values() if r.content_hash == content_hash)


class SQLiteSpectatorIndexStore(SpectatorIndexStore):
    """SQLite-backed ``SpectatorIndexStore`` persisting to ``<library_dir>/index.db``."""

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
                CREATE TABLE IF NOT EXISTS spectator_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_subject TEXT NOT NULL,
                    entry_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    element TEXT NOT NULL,
                    site_class TEXT NOT NULL,
                    basis_name TEXT NOT NULL,
                    basis_hash TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    UNIQUE(owner_subject, entry_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spec_lookup "
                "ON spectator_entries (element, site_class, basis_hash)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spec_content_hash "
                "ON spectator_entries (content_hash)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spec_owner "
                "ON spectator_entries (owner_subject)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SpectatorLibraryRecord:
        return SpectatorLibraryRecord.from_dict(json.loads(row["record_json"]))

    def put(self, record: SpectatorLibraryRecord) -> SpectatorLibraryRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash, record_json FROM spectator_entries "
                "WHERE owner_subject = ? AND entry_id = ?",
                (record.owner_subject, record.entry_id),
            ).fetchone()
            if row is not None:
                if row["content_hash"] == record.content_hash:
                    return SpectatorLibraryRecord.from_dict(json.loads(row["record_json"]))
                raise ValueError(
                    f"Immutable spectator entry conflict for '{record.entry_id}' "
                    f"(owner={record.owner_subject!r}): existing content_hash "
                    f"{row['content_hash']!r} != new {record.content_hash!r}."
                )
            self._conn.execute(
                """
                INSERT INTO spectator_entries (
                    owner_subject, entry_id, content_hash, element,
                    site_class, basis_name, basis_hash, tier, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.owner_subject,
                    record.entry_id,
                    record.content_hash,
                    record.element,
                    record.site_class,
                    record.basis_name,
                    record.basis_hash,
                    record.tier,
                    json.dumps(record.to_dict(), sort_keys=True),
                ),
            )
            self._conn.commit()
            return record

    def get(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        with self._lock:
            if owner_subject is not None:
                row = self._conn.execute(
                    "SELECT record_json FROM spectator_entries "
                    "WHERE owner_subject = ? AND entry_id = ?",
                    (owner_subject, entry_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT record_json FROM spectator_entries "
                    "WHERE entry_id = ? ORDER BY seq ASC LIMIT 1",
                    (entry_id,),
                ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_content_hash(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        with self._lock:
            if owner_subject is not None:
                row = self._conn.execute(
                    "SELECT record_json FROM spectator_entries "
                    "WHERE owner_subject = ? AND content_hash = ? ORDER BY seq ASC LIMIT 1",
                    (owner_subject, content_hash),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT record_json FROM spectator_entries "
                    "WHERE content_hash = ? ORDER BY seq ASC LIMIT 1",
                    (content_hash,),
                ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if owner_subject is not None:
            clauses.append("owner_subject = ?")
            params.append(owner_subject)
        if element is not None:
            clauses.append("LOWER(element) = LOWER(?)")
            params.append(str(element).strip())
        if site_class is not None:
            clauses.append("LOWER(site_class) = LOWER(?)")
            params.append(str(site_class).strip())
        if basis_name is not None:
            clauses.append("LOWER(basis_name) = LOWER(?)")
            params.append(str(basis_name).strip())
        if basis_hash is not None:
            clauses.append("basis_hash = ?")
            params.append(str(basis_hash).strip())
        if tier is not None:
            clauses.append("LOWER(tier) = LOWER(?)")
            params.append(str(tier).strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT record_json FROM spectator_entries {where_sql} "
            "ORDER BY element ASC, site_class ASC, basis_name ASC, entry_id ASC "
            "LIMIT ? OFFSET ?"
        )
        params.extend([int(limit), int(offset)])
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> bool:
        with self._lock:
            if owner_subject is not None:
                cur = self._conn.execute(
                    "DELETE FROM spectator_entries WHERE owner_subject = ? AND entry_id = ?",
                    (owner_subject, entry_id),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM spectator_entries WHERE entry_id = ?",
                    (entry_id,),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def count_by_content_hash(self, content_hash: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM spectator_entries WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        return int(row["c"]) if row is not None else 0


class FirestoreSpectatorIndexStore(SpectatorIndexStore):
    """Google Cloud Firestore ``SpectatorIndexStore`` with lazy ``google-cloud-firestore`` import."""

    def __init__(
        self,
        collection_name: str = DEFAULT_SPECTATOR_FIRESTORE_COLLECTION,
        *,
        project: Optional[str] = None,
        client: Any = None,
    ) -> None:
        cname = str(collection_name).strip()
        if not cname:
            raise ValueError("FirestoreSpectatorIndexStore requires a non-empty collection_name.")
        self.collection_name = cname
        self.project = project
        if client is None:
            try:
                from google.cloud import firestore
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-firestore is required for FirestoreSpectatorIndexStore. "
                    "Install optional GCP dependencies or inject a client."
                ) from exc
            client = firestore.Client(project=project)
        self._client = client
        self._collection = client.collection(self.collection_name)

    @staticmethod
    def _doc_id(owner_subject: str, entry_id: str) -> str:
        safe_owner = _sanitize_id(str(owner_subject or DEFAULT_OWNER_SUBJECT).replace("/", "_"))
        safe_entry = _sanitize_id(str(entry_id).replace("/", "_"))
        return f"{safe_owner}__{safe_entry}"

    def put(self, record: SpectatorLibraryRecord) -> SpectatorLibraryRecord:
        doc_ref = self._collection.document(self._doc_id(record.owner_subject, record.entry_id))
        snap = doc_ref.get()
        if getattr(snap, "exists", False):
            existing_data = snap.to_dict()
            if isinstance(existing_data, dict):
                existing = SpectatorLibraryRecord.from_dict(existing_data)
                if existing.content_hash == record.content_hash:
                    return existing
                raise ValueError(
                    f"Immutable spectator entry conflict for '{record.entry_id}' "
                    f"(owner={record.owner_subject!r}): existing content_hash "
                    f"{existing.content_hash!r} != new {record.content_hash!r}."
                )
        payload = record.to_dict()
        if hasattr(doc_ref, "create"):
            try:
                doc_ref.create(payload)
            except Exception as exc:
                if "already exists" in str(exc).lower() or type(exc).__name__ in (
                    "AlreadyExists",
                    "Conflict",
                ):
                    snap2 = doc_ref.get()
                    data2 = snap2.to_dict() if getattr(snap2, "exists", False) else None
                    if isinstance(data2, dict) and data2.get("content_hash") == record.content_hash:
                        return SpectatorLibraryRecord.from_dict(data2)
                    raise ValueError(
                        f"Immutable spectator entry conflict for '{record.entry_id}'."
                    ) from exc
                raise
        else:
            doc_ref.set(payload)
        return record

    def get(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        if owner_subject is not None:
            snap = self._collection.document(self._doc_id(owner_subject, entry_id)).get()
            if not getattr(snap, "exists", False):
                return None
            data = snap.to_dict()
            return SpectatorLibraryRecord.from_dict(data) if isinstance(data, dict) else None
        for snap in self._collection.stream():
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if isinstance(data, dict) and data.get("entry_id") == entry_id:
                return SpectatorLibraryRecord.from_dict(data)
        return None

    def get_by_content_hash(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> Optional[SpectatorLibraryRecord]:
        for snap in self._collection.stream():
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if not isinstance(data, dict):
                continue
            rec = SpectatorLibraryRecord.from_dict(data)
            if rec.content_hash == content_hash and (
                owner_subject is None or rec.owner_subject == owner_subject
            ):
                return rec
        return None

    def list(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        rows: List[SpectatorLibraryRecord] = []
        for snap in self._collection.stream():
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if not isinstance(data, dict):
                continue
            rec = SpectatorLibraryRecord.from_dict(data)
            if _matches_filters(
                rec,
                element=element,
                site_class=site_class,
                basis_name=basis_name,
                basis_hash=basis_hash,
                tier=tier,
                owner_subject=owner_subject,
            ):
                rows.append(rec)
        rows.sort(key=lambda r: (r.element, r.site_class, r.basis_name, r.entry_id))
        return rows[offset : offset + limit]

    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = None,
    ) -> bool:
        if owner_subject is not None:
            doc_ref = self._collection.document(self._doc_id(owner_subject, entry_id))
            snap = doc_ref.get()
            if not getattr(snap, "exists", False):
                return False
            doc_ref.delete()
            return True
        deleted = False
        for snap in list(self._collection.stream()):
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if isinstance(data, dict) and data.get("entry_id") == entry_id:
                self._collection.document(self._doc_id(data["owner_subject"], entry_id)).delete()
                deleted = True
        return deleted

    def count_by_content_hash(self, content_hash: str) -> int:
        count = 0
        for snap in self._collection.stream():
            if not getattr(snap, "exists", True):
                continue
            data = snap.to_dict()
            if isinstance(data, dict) and data.get("content_hash") == content_hash:
                count += 1
        return count


class SpectatorLibrary:
    """Unified 3-tier facade over index + content-addressed blob storage (R4, R5)."""

    def __init__(
        self,
        index_store: SpectatorIndexStore,
        artifact_store: ArtifactStore,
        *,
        storage_tier: str = "local",
        blob_prefix: str = DEFAULT_SPECTATOR_BLOB_PREFIX,
        bundled_store: Optional[BundledSpectatorIndexStore] = None,
        bundled_artifact_store: Optional[LocalArtifactStore] = None,
    ) -> None:
        self.index_store = index_store
        self.artifact_store = artifact_store
        self.storage_tier = str(storage_tier)
        self.blob_prefix = str(blob_prefix).strip().strip("/") or DEFAULT_SPECTATOR_BLOB_PREFIX
        self.bundled_store = bundled_store
        self.bundled_artifact_store = bundled_artifact_store

    def _blob_key(
        self,
        content_hash: str,
        *,
        owner_subject: Optional[str] = None,
        entry_id: Optional[str] = None,
    ) -> str:
        hx = _content_hash_hex(content_hash)
        if owner_subject and entry_id:
            safe_owner = _sanitize_id(str(owner_subject).replace("/", "_"))
            safe_entry = _sanitize_id(str(entry_id).replace("/", "_"))
            return f"{self.blob_prefix}/entries/{safe_owner}/{safe_entry}_{hx[:12]}.json"
        return f"{self.blob_prefix}/entries/{hx}.json"

    def close(self) -> None:
        self.index_store.close()

    def add(
        self,
        entry: EmbeddedAtomState,
        *,
        owner_subject: str = DEFAULT_OWNER_SUBJECT,
        tags: Sequence[str] = (),
        entry_id: Optional[str] = None,
        tier: Optional[str] = None,
        enforce_admitted: bool = True,
    ) -> SpectatorLibraryRecord:
        """Persist an immutable v2 ``EmbeddedAtomState`` into the writable tier."""
        if entry.schema_version != SPECTATOR_LIBRARY_SCHEMA_VERSION:
            raise ValueError(
                f"SpectatorLibrary requires schema_version={SPECTATOR_LIBRARY_SCHEMA_VERSION!r}, "
                f"got {entry.schema_version!r}."
            )
        if entry.site_class not in VALID_SITE_CLASSES:
            raise ValueError(
                f"SpectatorLibrary entry has invalid site_class={entry.site_class!r}; "
                f"expected one of {VALID_SITE_CLASSES}."
            )
        if not isinstance(entry.spin_channels, Mapping) or (
            "alpha" not in entry.spin_channels and "beta" not in entry.spin_channels
        ):
            raise ValueError("SpectatorLibrary entry is missing lossless v2 spin_channels.")

        prov = entry.provenance if isinstance(entry.provenance, Mapping) else {}
        if enforce_admitted:
            adm = prov.get("admission") if isinstance(prov.get("admission"), Mapping) else None
            if not adm or adm.get("admitted") is not True:
                from phatpsy.spectator_library import AdmissionResult

                res = AdmissionResult(
                    admitted=False,
                    tier="rejected",
                    checks=dict(adm.get("checks", {})) if isinstance(adm, Mapping) else {},
                    reasons=list(adm.get("reasons", ["missing admission record"]))
                    if isinstance(adm, Mapping)
                    else ["missing admission record"],
                    warnings=list(adm.get("warnings", [])) if isinstance(adm, Mapping) else [],
                )
                raise SpectatorAdmissionError(
                    f"Cannot add unadmitted spectator entry '{entry.atom_id or entry.element}' "
                    f"to library: {'; '.join(res.reasons)}",
                    res,
                )

        c_hash = compute_embedded_state_content_hash(entry)
        stored_hash = prov.get("content_hash")
        if stored_hash and str(stored_hash) != c_hash:
            raise ValueError(
                f"Entry provenance content_hash {stored_hash!r} does not match recomputed {c_hash!r}."
            )

        payload_dict = entry.to_dict()
        payload_prov = dict(payload_dict.get("provenance") or {})
        payload_prov["content_hash"] = c_hash
        payload_dict["provenance"] = payload_prov
        raw_bytes = (json.dumps(payload_dict, indent=2, sort_keys=True) + "\n").encode("utf-8")

        site_blk = payload_prov.get("site") if isinstance(payload_prov.get("site"), Mapping) else {}
        basis_blk = payload_prov.get("basis") if isinstance(payload_prov.get("basis"), Mapping) else {}
        resolved_eid = (
            _sanitize_id(entry_id)
            if entry_id
            else default_entry_id(
                entry.element,
                str(entry.site_class or site_blk.get("site_class") or ""),
                str(entry.basis_name or basis_blk.get("basis_name") or ""),
                c_hash,
            )
        )

        # Reject mutating an existing immutable (owner_subject, entry_id) BEFORE touching blob store
        existing_rec = self.index_store.get(resolved_eid, owner_subject=owner_subject)
        if existing_rec is not None:
            if existing_rec.content_hash == c_hash:
                return existing_rec
            raise ValueError(
                f"Immutable spectator entry conflict for '{resolved_eid}' "
                f"(owner={owner_subject!r}): existing content_hash "
                f"{existing_rec.content_hash!r} != new {c_hash!r}."
            )

        blob_key = self._blob_key(
            c_hash, owner_subject=owner_subject, entry_id=resolved_eid
        )
        if self.artifact_store.exists(blob_key):
            existing_bytes = self.artifact_store.get_bytes(blob_key)
            if existing_bytes != raw_bytes:
                raise ValueError(
                    f"Content-addressed blob collision/tampering detected at {blob_key!r}."
                )
            blob_uri = self._resolve_existing_uri(blob_key)
        else:
            blob_uri = self.artifact_store.put_bytes(
                blob_key, raw_bytes, content_type="application/json"
            )

        rec = SpectatorLibraryRecord.from_embedded_state(
            EmbeddedAtomState.from_dict(payload_dict),
            blob_uri=blob_uri,
            storage_tier=self.storage_tier,
            owner_subject=owner_subject,
            entry_id=resolved_eid,
            tier=tier,
            tags=tags,
        )
        return self.index_store.put(rec)

    def _resolve_existing_uri(self, blob_key: str) -> str:
        if isinstance(self.artifact_store, LocalArtifactStore):
            return str((self.artifact_store.base_dir / blob_key).resolve())
        if isinstance(self.artifact_store, GCSArtifactStore):
            return f"gs://{self.artifact_store.bucket_name}/{self.artifact_store._blob_name(blob_key)}"
        if isinstance(self.artifact_store, InMemoryArtifactStore):
            return f"memory://{blob_key}"
        return blob_key

    def get_record(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
        include_bundled: bool = True,
    ) -> Optional[SpectatorLibraryRecord]:
        """Resolve a record: writable user/cloud tier first, then bundled curated tier (R4)."""
        rec = self.index_store.get(entry_id, owner_subject=owner_subject)
        if rec is not None:
            return rec
        if include_bundled and self.bundled_store is not None:
            return self.bundled_store.get(entry_id, owner_subject=CURATED_OWNER_SUBJECT)
        return None

    def _read_blob_bytes(self, rec: SpectatorLibraryRecord) -> Optional[bytes]:
        if rec.storage_tier == "bundled":
            if self.bundled_artifact_store is None:
                return None
            if rec.blob_uri:
                raw = self.bundled_artifact_store.get_bytes(rec.blob_uri)
                if raw is not None:
                    return raw
            return self.bundled_artifact_store.get_bytes(
                f"entries/{_content_hash_hex(rec.content_hash)}.json"
            )
        if rec.blob_uri:
            raw = self.artifact_store.get_bytes(rec.blob_uri)
            if raw is not None:
                return raw
        return self.artifact_store.get_bytes(self._blob_key(rec.content_hash))

    def load_entry(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
        include_bundled: bool = True,
        expected_basis_functions: Optional[Sequence[Any]] = None,
        expected_basis_hash: Optional[str] = None,
        integral_backend: str = "sto_ng",
        sto_ng_primitives: int = 6,
        current_physics_compat: int = PHYSICS_COMPAT_VERSION,
        current_build_commit: Optional[str] = None,
        current_blas_backend: Optional[str] = None,
        role: str = "frozen",
        raise_on_invalid: bool = True,
    ) -> Tuple[EmbeddedAtomState, InvalidationReport]:
        """Load an entry by ID and validate R5 invalidation & content-hash integrity."""
        rec = self.get_record(
            entry_id, owner_subject=owner_subject, include_bundled=include_bundled
        )
        if rec is None:
            raise KeyError(f"Spectator library entry '{entry_id}' not found.")

        raw_bytes = self._read_blob_bytes(rec)
        if raw_bytes is None:
            rep = InvalidationReport(
                valid=False,
                hard_invalid=True,
                hard_reasons=[f"blob_missing: Stored payload missing for '{entry_id}' ({rec.blob_uri})."],
                checks={"blob_exists": {"status": "fail_hard", "value": False, "expected": True, "detail": "Missing blob."}},
            )
            if raise_on_invalid:
                raise SpectatorInvalidationError(rep.hard_reasons[0], rep)
            raise FileNotFoundError(rep.hard_reasons[0])

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            rep = InvalidationReport(
                valid=False,
                hard_invalid=True,
                hard_reasons=[f"blob_corrupt: Invalid JSON for '{entry_id}': {exc}"],
                checks={"json_parse": {"status": "fail_hard", "value": False, "expected": True, "detail": str(exc)}},
            )
            if raise_on_invalid:
                raise SpectatorInvalidationError(rep.hard_reasons[0], rep) from exc
            raise

        entry = EmbeddedAtomState.from_dict(payload)
        rep = check_entry_validity(
            entry,
            expected_basis_functions=expected_basis_functions,
            expected_basis_hash=expected_basis_hash,
            integral_backend=integral_backend,
            sto_ng_primitives=sto_ng_primitives,
            current_physics_compat=current_physics_compat,
            current_build_commit=current_build_commit,
            current_blas_backend=current_blas_backend,
            role=role,
            verify_content_hash=True,
        )
        # Also verify blob content matches the index record's immutable content_hash
        recomputed = compute_embedded_state_content_hash(entry)
        if recomputed != rec.content_hash:
            msg = (
                f"index_content_hash: Blob content hash {recomputed!r} does not match "
                f"index record content_hash {rec.content_hash!r}."
            )
            rep = InvalidationReport(
                valid=False,
                hard_invalid=True,
                hard_reasons=[msg] + rep.hard_reasons,
                stale_warnings=list(rep.stale_warnings),
                checks={
                    **rep.checks,
                    "index_content_hash": {
                        "status": "fail_hard",
                        "value": recomputed,
                        "expected": rec.content_hash,
                        "detail": msg,
                    },
                },
            )
        if raise_on_invalid and rep.hard_invalid:
            raise SpectatorInvalidationError(
                f"Spectator library entry '{entry_id}' failed validity checks: "
                f"{'; '.join(rep.hard_reasons)}",
                rep,
            )
        return entry, rep

    def list_records(
        self,
        *,
        element: Optional[str] = None,
        site_class: Optional[str] = None,
        basis_name: Optional[str] = None,
        basis_hash: Optional[str] = None,
        tier: Optional[str] = None,
        owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
        include_bundled: bool = True,
        limit: int = 500,
        offset: int = 0,
    ) -> List[SpectatorLibraryRecord]:
        """List records merging writable tier (shadowing bundled IDs) and bundled curated tier."""
        primary = self.index_store.list(
            element=element,
            site_class=site_class,
            basis_name=basis_name,
            basis_hash=basis_hash,
            tier=tier,
            owner_subject=owner_subject,
            limit=100_000,
            offset=0,
        )
        merged: Dict[str, SpectatorLibraryRecord] = {r.entry_id: r for r in primary}
        if include_bundled and self.bundled_store is not None:
            bundled_rows = self.bundled_store.list(
                element=element,
                site_class=site_class,
                basis_name=basis_name,
                basis_hash=basis_hash,
                tier=tier,
                owner_subject=None,
                limit=100_000,
                offset=0,
            )
            for b_rec in bundled_rows:
                merged.setdefault(b_rec.entry_id, b_rec)
        ordered = sorted(
            merged.values(),
            key=lambda r: (r.element, r.site_class, r.basis_name, r.entry_id),
        )
        return ordered[offset : offset + limit]

    def delete(
        self,
        entry_id: str,
        *,
        owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
    ) -> bool:
        """Delete an entry from the writable tier; deletes its blob when unreferenced."""
        rec = self.index_store.get(entry_id, owner_subject=owner_subject)
        if rec is None:
            if self.bundled_store is not None and self.bundled_store.get(entry_id) is not None:
                raise PermissionError(
                    f"Bundled curated spectator library entry '{entry_id}' is read-only and cannot be deleted."
                )
            return False
        deleted = self.index_store.delete(entry_id, owner_subject=owner_subject)
        if deleted:
            if rec.blob_uri:
                self.artifact_store.delete(rec.blob_uri)
            else:
                self.artifact_store.delete(
                    self._blob_key(
                        rec.content_hash,
                        owner_subject=rec.owner_subject,
                        entry_id=rec.entry_id,
                    )
                )
        return deleted

    def verify_all(
        self,
        *,
        owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
        include_bundled: bool = True,
        current_physics_compat: int = PHYSICS_COMPAT_VERSION,
    ) -> Dict[str, Any]:
        """Verify blob existence, JSON integrity, content hashes, and R5 validity across all entries."""
        records = self.list_records(
            owner_subject=owner_subject,
            include_bundled=include_bundled,
            limit=100_000,
            offset=0,
        )
        valid_count = 0
        invalid_count = 0
        stale_count = 0
        details: List[Dict[str, Any]] = []
        for rec in records:
            try:
                _, rep = self.load_entry(
                    rec.entry_id,
                    owner_subject=rec.owner_subject if rec.storage_tier != "bundled" else owner_subject,
                    include_bundled=include_bundled,
                    current_physics_compat=current_physics_compat,
                    raise_on_invalid=False,
                )
                if rep.valid:
                    valid_count += 1
                    if rep.stale_warnings:
                        stale_count += 1
                else:
                    invalid_count += 1
                details.append(
                    {
                        "entry_id": rec.entry_id,
                        "storage_tier": rec.storage_tier,
                        "content_hash": rec.content_hash,
                        "valid": rep.valid,
                        "hard_reasons": rep.hard_reasons,
                        "stale_warnings": rep.stale_warnings,
                    }
                )
            except Exception as exc:
                invalid_count += 1
                details.append(
                    {
                        "entry_id": rec.entry_id,
                        "storage_tier": rec.storage_tier,
                        "content_hash": rec.content_hash,
                        "valid": False,
                        "hard_reasons": [str(exc)],
                        "stale_warnings": [],
                    }
                )
        return {
            "ok": invalid_count == 0,
            "total": len(records),
            "valid": valid_count,
            "invalid": invalid_count,
            "stale": stale_count,
            "entries": details,
        }

    # --- Factory constructors ---

    @staticmethod
    def _build_bundled_tier(
        include_bundled: bool,
        bundled_dir: Optional[Union[str, Path]],
    ) -> Tuple[Optional[BundledSpectatorIndexStore], Optional[LocalArtifactStore]]:
        if not include_bundled:
            return None, None
        bdir = Path(bundled_dir).resolve() if bundled_dir is not None else DEFAULT_BUNDLED_LIBRARY_DIR
        return BundledSpectatorIndexStore(bdir), (
            LocalArtifactStore(bdir) if bdir.is_dir() else None
        )

    @classmethod
    def local(
        cls,
        base_dir: Optional[Union[str, Path]] = None,
        *,
        include_bundled: bool = True,
        bundled_dir: Optional[Union[str, Path]] = None,
    ) -> "SpectatorLibrary":
        """Construct a local writable library backed by SQLite + ``LocalArtifactStore``."""
        root = (
            Path(base_dir).expanduser()
            if base_dir is not None
            else Path.home() / ".phatpsy" / "spectator_library"
        )
        root.mkdir(parents=True, exist_ok=True)
        b_store, b_art = cls._build_bundled_tier(include_bundled, bundled_dir)
        return cls(
            SQLiteSpectatorIndexStore(root / "index.db"),
            LocalArtifactStore(root),
            storage_tier="local",
            blob_prefix=".",
            bundled_store=b_store,
            bundled_artifact_store=b_art,
        )

    @classmethod
    def in_memory(
        cls,
        *,
        include_bundled: bool = True,
        bundled_dir: Optional[Union[str, Path]] = None,
    ) -> "SpectatorLibrary":
        """Construct an ephemeral in-memory library (useful for tests)."""
        b_store, b_art = cls._build_bundled_tier(include_bundled, bundled_dir)
        return cls(
            InMemorySpectatorIndexStore(),
            InMemoryArtifactStore(),
            storage_tier="memory",
            blob_prefix=DEFAULT_SPECTATOR_BLOB_PREFIX,
            bundled_store=b_store,
            bundled_artifact_store=b_art,
        )

    @classmethod
    def from_api_config(
        cls,
        config: APIConfig,
        *,
        firestore_client: Any = None,
        gcs_client: Any = None,
        include_bundled: bool = True,
        bundled_dir: Optional[Union[str, Path]] = None,
    ) -> "SpectatorLibrary":
        """Construct a ``SpectatorLibrary`` matching ``APIConfig`` storage backends."""
        b_store, b_art = cls._build_bundled_tier(include_bundled, bundled_dir)
        if config.storage_backend == "memory":
            return cls(
                InMemorySpectatorIndexStore(),
                InMemoryArtifactStore(),
                storage_tier="memory",
                blob_prefix=config.spectator_gcs_prefix,
                bundled_store=b_store,
                bundled_artifact_store=b_art,
            )
        if config.storage_backend == "firestore":
            if config.artifact_backend == "gcs":
                if not config.gcs_bucket:
                    raise ValueError(
                        "PHATPSY_GCS_BUCKET is required when using firestore + gcs spectator library."
                    )
                art: ArtifactStore = GCSArtifactStore(
                    bucket_name=config.gcs_bucket,
                    prefix=config.gcs_prefix,
                    project=config.gcp_project,
                    client=gcs_client,
                )
            elif config.artifact_backend == "memory":
                art = InMemoryArtifactStore()
            else:
                local_root = (
                    config.spectator_library_dir
                    if config.spectator_library_dir is not None
                    else (config.data_dir or Path.home() / ".phatpsy") / "spectator_library"
                )
                art = LocalArtifactStore(local_root)
            return cls(
                FirestoreSpectatorIndexStore(
                    collection_name=config.spectator_firestore_collection,
                    project=config.gcp_project,
                    client=firestore_client,
                ),
                art,
                storage_tier="cloud",
                blob_prefix=config.spectator_gcs_prefix,
                bundled_store=b_store,
                bundled_artifact_store=b_art,
            )
        # Default: sqlite + local filesystem
        root = (
            config.spectator_library_dir
            if config.spectator_library_dir is not None
            else (config.data_dir or Path.home() / ".phatpsy") / "spectator_library"
        )
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            SQLiteSpectatorIndexStore(root / "index.db"),
            LocalArtifactStore(root),
            storage_tier="local",
            blob_prefix=".",
            bundled_store=b_store,
            bundled_artifact_store=b_art,
        )

    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        include_bundled: bool = True,
        bundled_dir: Optional[Union[str, Path]] = None,
    ) -> "SpectatorLibrary":
        """Construct a ``SpectatorLibrary`` from environment variables via :class:`APIConfig`."""
        cfg = APIConfig.from_env(environ if environ is not None else os.environ)
        return cls.from_api_config(cfg, include_bundled=include_bundled, bundled_dir=bundled_dir)
