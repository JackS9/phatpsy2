#!/usr/bin/env python3
"""Populate bundled curated spectator-atom library (``phatpsy/data/spectator_library/``).

Writes lossless v2 converged Ni ``SZ/STO-6G`` spectator states that pass all 11
admission gates (``enforce_admission=True``) into:

  * ``phatpsy/data/spectator_library/entries/<content_hash_hex>.json``
  * ``phatpsy/data/spectator_library/catalog.json``

Existing files under ``data/showcase/states/`` and protected basis files under
``phatpsy/data/*_sto.json`` are left completely untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.schema import CalculationDeck
from phatpsy.spectator_library import (
    PHYSICS_COMPAT_VERSION,
    SPECTATOR_LIBRARY_SCHEMA_VERSION,
    build_library_entry_from_state,
    check_entry_validity,
    compute_embedded_state_content_hash,
    evaluate_admission_gates,
)
from phatpsy.spectator_library_store import (
    CURATED_OWNER_SUBJECT,
    DEFAULT_BUNDLED_LIBRARY_DIR,
    SpectatorLibrary,
    SpectatorLibraryRecord,
)
from phatpsy.state import EmbeddedAtomState
from phatpsy.vb_driver import run_localized_vb

BULK_OH_STATE_PATH = REPO_ROOT / "data" / "showcase" / "states" / "ni_bulk_multi_config_oh_bath_sz.json"
BULK_SC_DECK_PATH = REPO_ROOT / "examples" / "Ni13_bulk_super_cycle_localized_vb.yaml"
SLAB_SC_DECK_PATH = REPO_ROOT / "examples" / "Ni100_slab_super_cycle_localized_vb.yaml"


def _write_curated_entry(
    bundled_dir: Path,
    entry: EmbeddedAtomState,
    *,
    entry_id: str,
    tags: Sequence[str],
) -> SpectatorLibraryRecord:
    entries_dir = bundled_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)

    c_hash = compute_embedded_state_content_hash(entry)
    hex_part = c_hash.split(":", 1)[1]
    blob_rel = f"entries/{hex_part}.json"

    payload = entry.to_dict()
    payload.setdefault("provenance", {})["content_hash"] = c_hash
    reloaded = EmbeddedAtomState.from_dict(payload)
    validity = check_entry_validity(reloaded)
    if not validity.valid:
        raise RuntimeError(
            f"Entry {entry_id!r} failed validity checks: {validity.hard_reasons}"
        )
    admission = (reloaded.provenance or {}).get("admission") or {}
    if not admission.get("admitted", False):
        raise RuntimeError(
            f"Entry {entry_id!r} is not admitted: {admission.get('reasons')}"
        )

    (bundled_dir / blob_rel).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return SpectatorLibraryRecord.from_embedded_state(
        reloaded,
        blob_uri=blob_rel,
        storage_tier="bundled",
        owner_subject=CURATED_OWNER_SUBJECT,
        entry_id=entry_id,
        tier="curated",
        tags=tuple(tags),
    )


def _configure_sz_sc_deck(deck_path: Path) -> CalculationDeck:
    dk = CalculationDeck.from_yaml(deck_path)
    for atom in dk.geometry:
        atom.basis = "SZ"
    dk.control.default_basis = "SZ"
    dk.control.sto_ng_primitives = 6
    dk.control.spectator_update = "auto"
    dk.control.super_cycle_basis_mismatch = "error"
    dk.control.max_super_cycles = 20
    dk.control.super_cycle_damping = 0.5
    dk.control.super_cycle_diis = True
    return dk


def main() -> int:
    bundled_dir = DEFAULT_BUNDLED_LIBRARY_DIR
    entries_dir = bundled_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale entry blobs before writing canonical curated set
    for old_blob in entries_dir.glob("*.json"):
        old_blob.unlink()

    records: List[SpectatorLibraryRecord] = []

    # 1. Bulk FCC Ni SZ (oh_6orb multi-config super-cycle, existing lossless v2 state)
    print(f"[1/3] Validating existing lossless v2 state: {BULK_OH_STATE_PATH.name}")
    bulk_oh_raw = json.loads(BULK_OH_STATE_PATH.read_text(encoding="utf-8"))
    bulk_oh_entry = EmbeddedAtomState.from_dict(bulk_oh_raw)
    rec_oh = _write_curated_entry(
        bundled_dir,
        bulk_oh_entry,
        entry_id="Ni_bulk_fcc_oh6orb_SZ",
        tags=("bulk", "fcc", "oh_6orb", "sz"),
    )
    records.append(rec_oh)
    print(
        f"  -> {rec_oh.entry_id} ({rec_oh.content_hash}, "
        f"n_a={rec_oh.n_alpha:.6f}, n_b={rec_oh.n_beta:.6f})"
    )

    # 2. Bulk FCC Ni SZ (single-config super-cycle, freshly computed lossless v2)
    print(f"[2/3] Running Bulk FCC Ni SZ single-config super-cycle: {BULK_SC_DECK_PATH.name}")
    dk_bulk = _configure_sz_sc_deck(BULK_SC_DECK_PATH)
    res_bulk = run_localized_vb(dk_bulk, quiet=True)
    sc_bulk = res_bulk.get("spectator_super_cycle") or {}
    adm_bulk = evaluate_admission_gates(res_bulk, "Ni1", deck=dk_bulk)
    print(
        f"  conv={sc_bulk.get('converged')} ({sc_bulk.get('stop_reason')}), "
        f"cycles={sc_bulk.get('outer_cycles')}, admitted={adm_bulk.admitted}, "
        f"reasons={adm_bulk.reasons}"
    )
    bulk_sc_entry = build_library_entry_from_state(
        res_bulk,
        "Ni1",
        site_class="bulk",
        deck=dk_bulk,
        crystal_structure="fcc",
        enforce_admission=True,
        metadata={
            "source_deck": "examples/Ni13_bulk_super_cycle_localized_vb.yaml",
            "active_atom_id": "Ni1",
            "generator": "tools/populate_bundled_spectator_library.py",
        },
    )
    rec_bulk = _write_curated_entry(
        bundled_dir,
        bulk_sc_entry,
        entry_id="Ni_bulk_fcc_single_config_SZ",
        tags=("bulk", "fcc", "single_config", "sz"),
    )
    records.append(rec_bulk)
    print(
        f"  -> {rec_bulk.entry_id} ({rec_bulk.content_hash}, "
        f"n_a={rec_bulk.n_alpha:.6f}, n_b={rec_bulk.n_beta:.6f})"
    )

    # 3. Clean Ni(100) surface SZ (super-cycle, seeded with lossless v2 bulk Ni5)
    print(f"[3/3] Running Clean Ni(100) surface SZ super-cycle: {SLAB_SC_DECK_PATH.name}")
    dk_slab = _configure_sz_sc_deck(SLAB_SC_DECK_PATH)
    bulk_blob_path = bundled_dir / rec_bulk.blob_uri
    for atom in dk_slab.geometry:
        if atom.id == "Ni5":
            atom.embedded_state = str(bulk_blob_path)
    res_slab = run_localized_vb(dk_slab, quiet=True)
    sc_slab = res_slab.get("spectator_super_cycle") or {}
    adm_slab = evaluate_admission_gates(res_slab, "Ni1", deck=dk_slab)
    print(
        f"  conv={sc_slab.get('converged')} ({sc_slab.get('stop_reason')}), "
        f"cycles={sc_slab.get('outer_cycles')}, admitted={adm_slab.admitted}, "
        f"reasons={adm_slab.reasons}"
    )
    slab_sc_entry = build_library_entry_from_state(
        res_slab,
        "Ni1",
        site_class="surface",
        deck=dk_slab,
        crystal_structure="fcc",
        facet="100",
        enforce_admission=True,
        metadata={
            "source_deck": "examples/Ni100_slab_super_cycle_localized_vb.yaml",
            "active_atom_id": "Ni1",
            "ni5_seed_entry_id": rec_bulk.entry_id,
            "generator": "tools/populate_bundled_spectator_library.py",
        },
    )
    rec_slab = _write_curated_entry(
        bundled_dir,
        slab_sc_entry,
        entry_id="Ni_surface_100_fcc_SZ",
        tags=("surface", "fcc", "100", "clean_slab", "sz"),
    )
    records.append(rec_slab)
    print(
        f"  -> {rec_slab.entry_id} ({rec_slab.content_hash}, "
        f"n_a={rec_slab.n_alpha:.6f}, n_b={rec_slab.n_beta:.6f})"
    )

    records.sort(key=lambda r: (r.element, r.site_class, r.basis_name, r.entry_id))
    catalog: Dict[str, Any] = {
        "schema_version": SPECTATOR_LIBRARY_SCHEMA_VERSION,
        "physics_compat_version": PHYSICS_COMPAT_VERSION,
        "description": (
            "PHATPSY 2.0 curated bundled spectator-atom library (lossless v2 Ni SZ/STO-6G "
            "bulk and Ni(100) surface states admitted under all 11 Stage 1 gates)."
        ),
        "entries": [r.to_dict() for r in records],
    }
    catalog_path = bundled_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")

    # Independent verification through SpectatorLibrary API
    lib = SpectatorLibrary.in_memory(include_bundled=True)
    rep = lib.verify_all(include_bundled=True)
    if not rep["ok"]:
        raise RuntimeError(f"Bundled spectator library verify_all FAILED: {rep}")
    print(f"OK: Wrote {len(records)} curated entries to {catalog_path}; verify_all ok={rep['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
