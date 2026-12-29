"""Stage 2 tests: Spectator-atom library 3-tier storage & R5 invalidation.

All tests run strictly locally with zero GCP resources, network calls, or spend.

Covers:
1. Multi-tier backend parity (``InMemory``, ``Local+SQLite``, mocked ``Firestore+GCS``)
   and ``owner_subject`` isolation (``alice`` vs ``bob`` + shared bundled curated tier).
2. Bundled read-only tier (``PermissionError`` on ``put``/``delete``), shadowing
   precedence, strict immutability, blob tamper detection, and default package catalog.
3. R5 invalidation policy: hard invalidation on ``basis_hash``, ``physics_compat_version``,
   major ``schema_version``, and ``content_hash`` mismatch; soft staleness warnings on
   ``build_commit`` and cross-BLAS drift with role-specific messaging.
4. ``deck_hash`` path-aliasing closure for both ``compute_deck_hash`` and
   ``compute_canonical_deck_hash``, preserving hash invariance on decks without
   ``embedded_state``.
5. ``APIConfig.from_env`` parsing of ``PHATPSY_SPECTATOR_*`` variables and
   ``SpectatorLibrary.from_api_config`` wiring across all backends.
6. End-to-end ``Ni2 SZ`` super-cycle -> store -> reload -> frozen parity (``< 1e-6 Ha``)
   and ``resolved_embedded_state_hashes`` provenance recording.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from phatpsy.api.artifacts import GCSArtifactStore, InMemoryArtifactStore
from phatpsy.api.config import APIConfig
from phatpsy.api.responses import compute_deck_hash
from phatpsy.embedding import FrozenEnvironmentAtom
from phatpsy.localized_vb import atom_basis
from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.spectator_library import (
    PHYSICS_COMPAT_VERSION,
    SpectatorAdmissionError,
    SpectatorInvalidationError,
    build_library_entry_from_state,
    check_entry_validity,
    compute_basis_hash,
    compute_embedded_state_content_hash,
    frozen_env_to_embedded_state,
)
from phatpsy.spectator_library_store import (
    BundledSpectatorIndexStore,
    CURATED_OWNER_SUBJECT,
    FirestoreSpectatorIndexStore,
    InMemorySpectatorIndexStore,
    SpectatorLibrary,
    SpectatorLibraryRecord,
    SQLiteSpectatorIndexStore,
)
from phatpsy.state import EmbeddedAtomState
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Minimal in-memory fakes for GCS & Firestore (mirrors test_gcp_pr2_*)
# ---------------------------------------------------------------------------


class _FakeGCSBlob:
    def __init__(self, store: Dict[str, bytes], name: str) -> None:
        self._store = store
        self.name = name

    def upload_from_string(self, data: bytes, content_type: str = "application/octet-stream") -> None:
        self._store[self.name] = bytes(data)

    def exists(self) -> bool:
        return self.name in self._store

    def download_as_bytes(self) -> bytes:
        return self._store[self.name]

    def delete(self) -> None:
        self._store.pop(self.name, None)


class _FakeGCSBucket:
    def __init__(self, name: str) -> None:
        self.name = name
        self.blobs: Dict[str, bytes] = {}

    def blob(self, blob_name: str) -> _FakeGCSBlob:
        return _FakeGCSBlob(self.blobs, blob_name)


class _FakeGCSClient:
    def __init__(self) -> None:
        self.buckets: Dict[str, _FakeGCSBucket] = {}

    def bucket(self, name: str) -> _FakeGCSBucket:
        return self.buckets.setdefault(name, _FakeGCSBucket(name))


class _FakeFirestoreSnapshot:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self.exists = data is not None
        self._data = copy.deepcopy(data) if data is not None else None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class _FakeFirestoreDocRef:
    def __init__(self, docs: Dict[str, Dict[str, Any]], doc_id: str) -> None:
        self._docs = docs
        self._doc_id = doc_id

    def get(self) -> _FakeFirestoreSnapshot:
        return _FakeFirestoreSnapshot(self._doc_id, self._docs.get(self._doc_id))

    def create(self, payload: Dict[str, Any]) -> None:
        if self._doc_id in self._docs:
            raise RuntimeError("409 AlreadyExists")
        self._docs[self._doc_id] = copy.deepcopy(payload)

    def set(self, payload: Dict[str, Any]) -> None:
        self._docs[self._doc_id] = copy.deepcopy(payload)

    def delete(self) -> None:
        self._docs.pop(self._doc_id, None)


class _FakeFirestoreCollection:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}

    def document(self, doc_id: str) -> _FakeFirestoreDocRef:
        return _FakeFirestoreDocRef(self.docs, doc_id)

    def stream(self) -> List[_FakeFirestoreSnapshot]:
        return [_FakeFirestoreSnapshot(k, v) for k, v in list(self.docs.items())]


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: Dict[str, _FakeFirestoreCollection] = {}

    def collection(self, name: str) -> _FakeFirestoreCollection:
        return self.collections.setdefault(name, _FakeFirestoreCollection())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_admitted_entry(
    *,
    element: str = "Ni",
    basis_name: str = "SZ",
    site_class: str = "bulk",
    spin_flip: bool = False,
    build_commit: str = "abc1234",
    blas_backend: str = "openblas",
    physics_compat: int = PHYSICS_COMPAT_VERSION,
) -> EmbeddedAtomState:
    center = (0.0, 0.0, 0.0)
    z = 28.0 if element == "Ni" else 6.0
    basis = atom_basis(center, element, basis_name)
    env = FrozenEnvironmentAtom.from_atomic_rohf(z, center, basis, spin_flip=spin_flip)
    b_hash = compute_basis_hash(basis, integral_backend="sto_ng", sto_ng_primitives=6)
    prov = {
        "site": {
            "site_class": site_class,
            "crystal_structure": "fcc" if element == "Ni" else None,
            "facet": ("100" if site_class == "surface" else None),
            "coordination_number": 12 if site_class == "bulk" else 8,
            "r_nn_bohr": 4.71,
            "local_geometry_hash": f"sha256:{'a' * 16}",
        },
        "spin": {
            "n_alpha": float(env.electron_counts()[0]),
            "n_beta": float(env.electron_counts()[1]),
            "net_spin": float(env.electron_counts()[0] - env.electron_counts()[1]),
            "spin_ordering": "polarized",
        },
        "basis": {
            "basis_name": basis_name,
            "basis_hash": b_hash,
            "n_ao": len(basis),
            "integral_backend": "sto_ng",
            "sto_ng_primitives": 6,
            "core_embedding": "exact_backprojected",
            "environment_embedding": "exact_backprojected",
        },
        "method": {"method": "masked_vb"},
        "producing_run": {
            "source_deck_hash": "sha256:0000000000000000",
            "created_at_utc": "2026-12-28T00:00:00+00:00",
        },
        "code_version": {
            "schema_version": "2.0",
            "physics_compat_version": physics_compat,
            "engine_version": "2.0.0",
            "build_commit": build_commit,
        },
        "where_ran": {
            "venue": "local",
            "platform": "test",
            "arch": "x86_64",
            "blas_backend": blas_backend,
            "build_commit": build_commit,
        },
        "admission": {
            "admitted": True,
            "tier": "standard",
            "checks": {},
            "reasons": [],
            "warnings": [],
        },
    }
    return frozen_env_to_embedded_state(
        env,
        element=element,
        basis_name=basis_name,
        atom_id=f"{element}1",
        site_class=site_class,
        provenance=prov,
    )


def _seed_bundled_dir(base: Path, entry: EmbeddedAtomState, *, entry_id: str) -> Path:
    entries_dir = base / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)
    c_hash = compute_embedded_state_content_hash(entry)
    hex_part = c_hash.split(":", 1)[1]
    blob_rel = f"entries/{hex_part}.json"
    payload = entry.to_dict()
    payload["provenance"]["content_hash"] = c_hash
    (base / blob_rel).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rec = SpectatorLibraryRecord.from_embedded_state(
        EmbeddedAtomState.from_dict(payload),
        blob_uri=blob_rel,
        storage_tier="bundled",
        owner_subject=CURATED_OWNER_SUBJECT,
        entry_id=entry_id,
        tier="curated",
    )
    catalog = {
        "schema_version": "2.0",
        "physics_compat_version": PHYSICS_COMPAT_VERSION,
        "entries": [rec.to_dict()],
    }
    (base / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return base


def _make_library_backend(kind: str, tmp_path: Path, bundled_dir: Optional[Path] = None) -> SpectatorLibrary:
    if kind == "memory":
        return SpectatorLibrary.in_memory(
            include_bundled=(bundled_dir is not None), bundled_dir=bundled_dir
        )
    if kind == "local":
        return SpectatorLibrary.local(
            tmp_path / "local_lib",
            include_bundled=(bundled_dir is not None),
            bundled_dir=bundled_dir,
        )
    if kind == "cloud":
        cfg = APIConfig(
            storage_backend="firestore",
            artifact_backend="gcs",
            gcs_bucket="phatpsy-test-bucket",
            gcs_prefix="prefix",
            spectator_firestore_collection="phatpsy_spectator_library",
            spectator_gcs_prefix="spectator_library",
        )
        return SpectatorLibrary.from_api_config(
            cfg,
            firestore_client=_FakeFirestoreClient(),
            gcs_client=_FakeGCSClient(),
            include_bundled=(bundled_dir is not None),
            bundled_dir=bundled_dir,
        )
    raise AssertionError(kind)


# ---------------------------------------------------------------------------
# 1. Multi-tier backend parity & owner_subject isolation (R4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "local", "cloud"])
def test_three_backend_crud_parity_and_owner_isolation(backend: str, tmp_path: Path) -> None:
    curated_entry = _make_admitted_entry(element="Ni", site_class="bulk", basis_name="SZ")
    bundled_dir = _seed_bundled_dir(tmp_path / f"bundled_{backend}", curated_entry, entry_id="Ni_bulk_SZ_curated")
    lib = _make_library_backend(backend, tmp_path, bundled_dir=bundled_dir)
    try:
        alice_entry = _make_admitted_entry(element="Ni", site_class="surface", basis_name="SZ")
        bob_entry = _make_admitted_entry(element="Ni", site_class="subsurface", basis_name="SZ")

        rec_a = lib.add(alice_entry, owner_subject="alice", tags=("clean",))
        rec_b = lib.add(bob_entry, owner_subject="bob")

        # Owner isolation
        assert lib.get_record(rec_a.entry_id, owner_subject="alice") is not None
        assert lib.get_record(rec_a.entry_id, owner_subject="bob") is None
        assert lib.get_record(rec_b.entry_id, owner_subject="alice") is None
        assert lib.get_record("Ni_bulk_SZ_curated", owner_subject="alice") is not None
        assert lib.get_record("Ni_bulk_SZ_curated", owner_subject="bob") is not None

        alice_ids = {r.entry_id for r in lib.list_records(owner_subject="alice")}
        assert rec_a.entry_id in alice_ids
        assert "Ni_bulk_SZ_curated" in alice_ids
        assert rec_b.entry_id not in alice_ids

        # Filtering
        surf_only = lib.list_records(site_class="surface", owner_subject="alice")
        assert [r.entry_id for r in surf_only] == [rec_a.entry_id]

        # Round-trip load + verify
        loaded_a, rep_a = lib.load_entry(
            rec_a.entry_id,
            owner_subject="alice",
            expected_basis_functions=alice_entry.basis_functions,
            current_build_commit="abc1234",
            current_blas_backend="openblas",
        )
        assert rep_a.valid is True and rep_a.stale_warnings == []
        assert loaded_a.alpha_spin == pytest.approx(15.0, abs=1e-8)
        assert loaded_a.beta_spin == pytest.approx(13.0, abs=1e-8)

        ver = lib.verify_all(owner_subject="alice")
        assert ver["ok"] is True and ver["total"] == 2 and ver["invalid"] == 0

        # Cannot delete another owner's entry; can delete own
        assert lib.delete(rec_a.entry_id, owner_subject="bob") is False
        assert lib.delete(rec_a.entry_id, owner_subject="alice") is True
        assert lib.get_record(rec_a.entry_id, owner_subject="alice") is None
    finally:
        lib.close()


# ---------------------------------------------------------------------------
# 2. Bundled read-only tier, shadowing, immutability, tamper detection
# ---------------------------------------------------------------------------


def test_bundled_readonly_shadowing_immutability_and_tamper(tmp_path: Path) -> None:
    curated = _make_admitted_entry(element="Ni", site_class="bulk", basis_name="SZ")
    bundled_dir = _seed_bundled_dir(tmp_path / "bundled", curated, entry_id="Ni_bulk_shared")

    b_store = BundledSpectatorIndexStore(bundled_dir)
    dummy_rec = b_store.get("Ni_bulk_shared")
    assert dummy_rec is not None and dummy_rec.storage_tier == "bundled" and dummy_rec.tier == "curated"
    with pytest.raises(PermissionError):
        b_store.put(dummy_rec)
    with pytest.raises(PermissionError):
        b_store.delete("Ni_bulk_shared")

    lib = SpectatorLibrary.local(tmp_path / "user_lib", bundled_dir=bundled_dir)
    try:
        # Cannot delete bundled-only entry
        with pytest.raises(PermissionError):
            lib.delete("Ni_bulk_shared")

        # User entry with same entry_id shadows bundled; delete restores bundled
        override = _make_admitted_entry(element="Ni", site_class="surface", basis_name="SZ")
        rec_ov = lib.add(override, entry_id="Ni_bulk_shared")
        assert rec_ov.storage_tier == "local"
        assert lib.get_record("Ni_bulk_shared").storage_tier == "local"
        assert len(lib.list_records()) == 1

        # Immutability: same content_hash is idempotent; different content_hash raises ValueError
        rec_same = lib.add(override, entry_id="Ni_bulk_shared")
        assert rec_same.content_hash == rec_ov.content_hash
        other = _make_admitted_entry(element="Ni", site_class="bulk", basis_name="SZ", spin_flip=True)
        with pytest.raises(ValueError, match="Immutable spectator entry conflict"):
            lib.add(other, entry_id="Ni_bulk_shared")

        # Delete user override -> bundled re-emerges
        assert lib.delete("Ni_bulk_shared") is True
        assert lib.get_record("Ni_bulk_shared").storage_tier == "bundled"

        # Tamper detection on local blob
        rec_t = lib.add(override, entry_id="Ni_tamper_test")
        blob_path = Path(rec_t.blob_uri)
        tampered = json.loads(blob_path.read_text(encoding="utf-8"))
        tampered["spin_channels"]["alpha"][0]["occ"] = 0.999123
        blob_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(SpectatorInvalidationError):
            lib.load_entry("Ni_tamper_test")
        ver = lib.verify_all()
        assert ver["ok"] is False and ver["invalid"] == 1
    finally:
        lib.close()

    # Unadmitted entry refused by default
    unadm = _make_admitted_entry()
    unadm.provenance["admission"]["admitted"] = False
    lib2 = SpectatorLibrary.in_memory(include_bundled=False)
    with pytest.raises(SpectatorAdmissionError):
        lib2.add(unadm)

    # Default package bundled catalog loads cleanly and verifies OK
    default_lib = SpectatorLibrary.in_memory(include_bundled=True)
    assert default_lib.verify_all()["ok"] is True


# ---------------------------------------------------------------------------
# 3. R5 invalidation & soft staleness policy
# ---------------------------------------------------------------------------


def test_r5_hard_invalidation_and_soft_staleness() -> None:
    entry = _make_admitted_entry(
        element="Ni", basis_name="SZ", site_class="bulk", build_commit="old1234", blas_backend="accelerate"
    )
    basis_sz = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")

    # Exact match with commit & BLAS drift -> valid=True, 2 soft warnings
    rep_frz = check_entry_validity(
        entry,
        expected_basis_functions=basis_sz,
        current_build_commit="new5678",
        current_blas_backend="openblas",
        role="frozen",
    )
    assert rep_frz.valid is True and rep_frz.hard_invalid is False
    assert len(rep_frz.stale_warnings) == 2
    assert any("frozen" in w for w in rep_frz.stale_warnings)

    rep_c0 = check_entry_validity(
        entry,
        expected_basis_functions=basis_sz,
        current_build_commit="new5678",
        current_blas_backend="openblas",
        role="cycle0",
    )
    assert rep_c0.valid is True
    assert any("cycle-0" in w for w in rep_c0.stale_warnings)

    # Hard invalidation: basis_hash (zeta change, sto_ng_primitives change, backend change)
    bad_basis = copy.deepcopy(basis_sz)
    bad_basis[0] = type(bad_basis[0])(
        bad_basis[0].center, bad_basis[0].n, bad_basis[0].l, bad_basis[0].m, bad_basis[0].zeta + 0.05
    )
    assert check_entry_validity(entry, expected_basis_functions=bad_basis).hard_invalid is True
    assert check_entry_validity(entry, expected_basis_functions=basis_sz, sto_ng_primitives=3).hard_invalid is True
    assert check_entry_validity(entry, expected_basis_functions=basis_sz, integral_backend="prolate").hard_invalid is True

    # Hard invalidation: physics_compat_version mismatch
    assert check_entry_validity(entry, current_physics_compat=PHYSICS_COMPAT_VERSION + 1).hard_invalid is True

    # Hard invalidation: major schema_version bump
    e_v3 = copy.deepcopy(entry)
    e_v3.schema_version = "3.0"
    assert check_entry_validity(e_v3).hard_invalid is True

    # Hard invalidation: content_hash tampering
    e_tamp = copy.deepcopy(entry)
    e_tamp.spin_channels["alpha"][0]["occ"] = 0.5
    assert check_entry_validity(e_tamp).hard_invalid is True


# ---------------------------------------------------------------------------
# 4. deck_hash path-aliasing closure (R5)
# ---------------------------------------------------------------------------


def test_deck_hash_closes_embedded_state_path_aliasing(tmp_path: Path) -> None:
    e1 = _make_admitted_entry(element="Ni", basis_name="SZ", site_class="bulk")
    state_file = tmp_path / "spec_ni.json"
    e1.save(state_file)

    dk1 = CalculationDeck(
        title="Path alias test",
        control=ControlConfig(method="masked_vb", spectator_update="frozen", default_basis="SZ"),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                fixed_state=True,
                embedded_state=state_file,
            ),
        ],
    )
    h1_api = compute_deck_hash(dk1)
    h1_canon = compute_canonical_deck_hash(dk1)

    # Overwrite SAME path with modified state
    e2 = _make_admitted_entry(element="Ni", basis_name="SZ", site_class="bulk", spin_flip=True)
    e2.save(state_file)
    dk2 = CalculationDeck(
        title="Path alias test",
        control=ControlConfig(method="masked_vb", spectator_update="frozen", default_basis="SZ"),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                fixed_state=True,
                embedded_state=state_file,
            ),
        ],
    )
    assert compute_deck_hash(dk2) != h1_api
    assert compute_canonical_deck_hash(dk2) != h1_canon

    # Canonical showcase decks without embedded_state stay strictly unchanged
    for sname in ("bulk_ni_showcase.json", "ni100_slab_showcase.json", "co_ni100_showcase.json"):
        data = json.loads((REPO_ROOT / "data" / "showcase" / sname).read_text(encoding="utf-8"))
        deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
        assert compute_canonical_deck_hash(deck) == data["deck_hash"]


# ---------------------------------------------------------------------------
# 5. APIConfig & factory wiring (R4)
# ---------------------------------------------------------------------------


def test_api_config_and_factory_wiring(tmp_path: Path) -> None:
    cfg = APIConfig.from_env(
        {
            "PHATPSY_SPECTATOR_LIBRARY_DIR": str(tmp_path / "custom_lib"),
            "PHATPSY_SPECTATOR_FIRESTORE_COLLECTION": "custom_spec_col",
            "PHATPSY_SPECTATOR_GCS_PREFIX": "/custom/spec/",
        }
    )
    assert cfg.spectator_library_dir == tmp_path / "custom_lib"
    assert cfg.spectator_firestore_collection == "custom_spec_col"
    assert cfg.spectator_gcs_prefix == "custom/spec"

    lib_local = SpectatorLibrary.from_api_config(cfg, include_bundled=False)
    try:
        assert isinstance(lib_local.index_store, SQLiteSpectatorIndexStore)
        assert lib_local.storage_tier == "local"
    finally:
        lib_local.close()

    cfg_mem = APIConfig(storage_backend="memory", artifact_backend="memory")
    lib_mem = SpectatorLibrary.from_api_config(cfg_mem, include_bundled=False)
    assert isinstance(lib_mem.index_store, InMemorySpectatorIndexStore)
    assert isinstance(lib_mem.artifact_store, InMemoryArtifactStore)

    cfg_cloud = APIConfig(
        storage_backend="firestore",
        artifact_backend="gcs",
        gcs_bucket="my-bucket",
        spectator_firestore_collection="custom_spec_col",
        spectator_gcs_prefix="custom/spec",
    )
    lib_cloud = SpectatorLibrary.from_api_config(
        cfg_cloud,
        firestore_client=_FakeFirestoreClient(),
        gcs_client=_FakeGCSClient(),
        include_bundled=False,
    )
    assert isinstance(lib_cloud.index_store, FirestoreSpectatorIndexStore)
    assert isinstance(lib_cloud.artifact_store, GCSArtifactStore)
    assert lib_cloud.index_store.collection_name == "custom_spec_col"


# ---------------------------------------------------------------------------
# 6. End-to-end Ni2 SZ super-cycle -> store -> reload -> frozen parity
# ---------------------------------------------------------------------------


def test_ni2_sz_store_reload_and_resolved_hash_provenance(tmp_path: Path) -> None:
    dk = CalculationDeck(
        title="Ni2 SZ super-cycle Stage 2 store test",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis="SZ",
            max_super_cycles=20,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
            ],
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                equivalent_to="Ni1",
            ),
        ],
    )
    res_sc = run_localized_vb(dk, quiet=True)
    entry = build_library_entry_from_state(res_sc, "Ni1", site_class="bulk", deck=dk)

    lib = SpectatorLibrary.local(tmp_path / "ni_lib", include_bundled=False)
    try:
        rec = lib.add(entry)
        ni_basis = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
        entry_rt, rep = lib.load_entry(
            rec.entry_id,
            expected_basis_functions=ni_basis,
            integral_backend="sto_ng",
            sto_ng_primitives=6,
        )
        assert rep.valid is True
        assert lib.verify_all()["ok"] is True

        dk_frz = copy.deepcopy(dk)
        dk_frz.control.spectator_update = "frozen"
        dk_frz.geometry[1].equivalent_to = None
        dk_frz.geometry[1].fixed_state = True
        dk_frz.geometry[1].embedded_state = entry_rt

        res_frz = run_localized_vb(dk_frz, quiet=True)
        assert abs(float(res_frz["total_energy"]) - float(res_sc["total_energy"])) < 1.0e-6
        assert res_frz["resolved_embedded_state_hashes"]["Ni2"] == rec.content_hash
    finally:
        lib.close()
