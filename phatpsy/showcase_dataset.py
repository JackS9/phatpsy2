"""Unified showcase dataset schema and validator for PHATPSY 2.0 (Stage 1 R5/R7).

Provides typed dataclasses and a strict validator for pre-baked showcase ladder
datasets consumed by notebooks, docs, Console, and ``tools/check_tutorial_sync.py``.

Key invariants enforced:
- Every dataset records ``deck_hash``, ``code_version``, ``provenance``
  (including cross-BLAS ``tolerances``), and ``rungs``.
- Every rung records ``preset``, ``deck_hash``, electronic ``convergence``
  (``converged``, ``stop_reason``, ``grad_norm``, ``iterations``), ``observables``,
  ``interpretability``, and ``wall_time_s``.
- Ruling R5: guard-stopped or max-iteration-stopped runs must have
  ``converged=False`` and a non-``"converged"`` ``stop_reason`` with ``grad_norm``
  recorded; labeling a guard-stopped run as ``"converged"`` is rejected.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

SHOWCASE_DATASET_SCHEMA_VERSION: str = "1.0"

DEFAULT_SHOWCASE_TOLERANCES: Dict[str, float] = {
    "energy_ha": 1.0e-5,
    "dipole_debye": 1.0e-4,
    "virial_ratio": 1.0e-4,
    "frequency_cm": 1.0,
    "bond_length_bohr": 1.0e-4,
    "dissociation_ev": 1.0e-3,
}

GUARD_STOP_REASONS = frozenset(
    {
        "max_iter",
        "max_cycles",
        "interpretability_rotation_guard",
        "ref_rise_guard",
        "root_flip_guard",
        "energy_increase",
        "obstructed",
        "not_converged",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class ConvergenceRecord:
    """Electronic convergence record for a single ladder rung."""

    converged: bool
    stop_reason: str
    grad_norm: Optional[float]
    iterations: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ShowcaseRungRecord:
    """Single rung in a showcase methodological ladder."""

    rung_id: str
    preset: str
    basis: str
    deck_hash: str
    convergence: ConvergenceRecord
    observables: Dict[str, Any]
    interpretability: Dict[str, Any]
    wall_time_s: float
    is_reference: bool = False
    method_summary: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["convergence"] = self.convergence.to_dict()
        return d


@dataclass
class ShowcaseDataset:
    """Top-level unified showcase dataset."""

    system: str
    title: str
    canonical_deck: str
    deck_hash: str
    code_version: str
    generator: str
    provenance: Dict[str, Any]
    experimental_reference: Dict[str, Any]
    rungs: List[ShowcaseRungRecord]
    schema_version: str = SHOWCASE_DATASET_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "system": self.system,
            "title": self.title,
            "canonical_deck": self.canonical_deck,
            "deck_hash": self.deck_hash,
            "code_version": self.code_version,
            "generator": self.generator,
            "provenance": dict(self.provenance),
            "experimental_reference": dict(self.experimental_reference),
            "rungs": [r.to_dict() for r in self.rungs],
        }

    def write_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        assert_valid_showcase_dataset(payload)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _validate_where_ran_block(where_ran: Any, *, prefix: str = "provenance.where_ran") -> List[str]:
    """Validate optional ``where_ran`` provenance block (self-contained for standalone import)."""
    errors: List[str] = []
    if not isinstance(where_ran, Mapping):
        return [f"{prefix}: must be an object/dict, got {type(where_ran).__name__}"]
    for req_str in ("venue", "platform", "arch", "blas_backend", "build_commit"):
        val = where_ran.get(req_str)
        if not _is_nonempty_str(val):
            errors.append(f"{prefix}.{req_str}: must be a non-empty string, got {val!r}")
    threads = where_ran.get("threads_env")
    if threads is not None and not isinstance(threads, Mapping):
        errors.append(f"{prefix}.threads_env: must be an object/dict")
    for num_key in ("peak_rss_mb", "wall_time_s"):
        nv = where_ran.get(num_key)
        if nv is not None and (isinstance(nv, bool) or not isinstance(nv, (int, float)) or nv < 0):
            errors.append(f"{prefix}.{num_key}: must be a non-negative number, got {nv!r}")
    return errors


def validate_convergence_record(conv: Any, *, prefix: str = "convergence") -> List[str]:
    """Validate an electronic convergence record dict against R5 rules."""
    errors: List[str] = []
    if not isinstance(conv, Mapping):
        return [f"{prefix}: expected object/dict, got {type(conv).__name__}"]

    converged = conv.get("converged")
    if not isinstance(converged, bool):
        errors.append(f"{prefix}.converged: must be a boolean, got {converged!r}")

    stop_reason = conv.get("stop_reason")
    if not _is_nonempty_str(stop_reason):
        errors.append(f"{prefix}.stop_reason: must be a non-empty string, got {stop_reason!r}")
    else:
        sr_norm = stop_reason.strip().lower()
        if sr_norm in GUARD_STOP_REASONS and converged is True:
            errors.append(
                f"{prefix}: R5 violation — guard/truncation stop_reason={stop_reason!r} "
                f"cannot have converged=True."
            )
        if converged is False and sr_norm == "converged":
            errors.append(
                f"{prefix}: R5 violation — converged=False cannot use stop_reason='converged'."
            )

    if "grad_norm" not in conv:
        errors.append(f"{prefix}.grad_norm: required key missing (use float or null)")
    else:
        gn = conv["grad_norm"]
        if gn is not None and (isinstance(gn, bool) or not isinstance(gn, (int, float))):
            errors.append(f"{prefix}.grad_norm: must be float or null, got {gn!r}")
        if converged is False and gn is None and _is_nonempty_str(stop_reason) and stop_reason.strip().lower() in GUARD_STOP_REASONS:
            errors.append(
                f"{prefix}.grad_norm: R5 requires numeric gradient norm on guard-stopped runs."
            )

    iters = conv.get("iterations")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 0:
        errors.append(f"{prefix}.iterations: must be a non-negative integer, got {iters!r}")

    return errors


def validate_showcase_dataset(data: Mapping[str, Any]) -> List[str]:
    """Validate a unified showcase dataset dict. Returns list of error messages (empty = valid)."""
    errors: List[str] = []
    if not isinstance(data, Mapping):
        return [f"dataset root must be a dict, got {type(data).__name__}"]

    if data.get("schema_version") != SHOWCASE_DATASET_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SHOWCASE_DATASET_SCHEMA_VERSION!r}, got {data.get('schema_version')!r}"
        )

    for key in ("system", "title", "canonical_deck", "code_version", "generator"):
        if not _is_nonempty_str(data.get(key)):
            errors.append(f"{key}: must be a non-empty string")

    dh = data.get("deck_hash")
    if not (isinstance(dh, str) and _HEX64_RE.match(dh)):
        errors.append(f"deck_hash: must be a 64-character lowercase hex SHA-256 digest, got {dh!r}")

    prov = data.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("provenance: must be an object/dict")
    else:
        tols = prov.get("tolerances")
        if not isinstance(tols, Mapping) or not tols:
            errors.append("provenance.tolerances: must be a non-empty dict of numeric tolerances")
        else:
            for tk, tv in tols.items():
                if isinstance(tv, bool) or not isinstance(tv, (int, float)) or tv < 0:
                    errors.append(f"provenance.tolerances.{tk}: must be a non-negative number, got {tv!r}")
        if "where_ran" in prov and prov["where_ran"] is not None:
            errors.extend(_validate_where_ran_block(prov["where_ran"], prefix="provenance.where_ran"))

    expt = data.get("experimental_reference")
    if not isinstance(expt, Mapping):
        errors.append("experimental_reference: must be an object/dict")

    rungs = data.get("rungs")
    if not isinstance(rungs, Sequence) or isinstance(rungs, (str, bytes)) or len(rungs) == 0:
        errors.append("rungs: must be a non-empty list of rung records")
        return errors

    seen_ids = set()
    for idx, rung in enumerate(rungs):
        rp = f"rungs[{idx}]"
        if not isinstance(rung, Mapping):
            errors.append(f"{rp}: must be an object/dict")
            continue

        rid = rung.get("rung_id")
        if not _is_nonempty_str(rid):
            errors.append(f"{rp}.rung_id: must be a non-empty string")
        elif rid in seen_ids:
            errors.append(f"{rp}.rung_id: duplicate rung_id {rid!r}")
        else:
            seen_ids.add(rid)

        for key in ("preset", "basis"):
            if not _is_nonempty_str(rung.get(key)):
                errors.append(f"{rp}.{key}: must be a non-empty string")

        is_ref = bool(rung.get("is_reference", False))
        rdh = rung.get("deck_hash")
        if is_ref:
            if not _is_nonempty_str(rdh):
                errors.append(f"{rp}.deck_hash: must be a non-empty string (e.g. 'reference' or SHA-256)")
        else:
            if not (isinstance(rdh, str) and _HEX64_RE.match(rdh)):
                errors.append(
                    f"{rp}.deck_hash: must be a 64-char SHA-256 hex digest for non-reference rungs, got {rdh!r}"
                )

        errors.extend(validate_convergence_record(rung.get("convergence"), prefix=f"{rp}.convergence"))

        if not isinstance(rung.get("observables"), Mapping):
            errors.append(f"{rp}.observables: must be an object/dict")
        if not isinstance(rung.get("interpretability"), Mapping):
            errors.append(f"{rp}.interpretability: must be an object/dict")

        wt = rung.get("wall_time_s")
        if isinstance(wt, bool) or not isinstance(wt, (int, float)) or wt < 0.0:
            errors.append(f"{rp}.wall_time_s: must be a non-negative float, got {wt!r}")

    return errors


def assert_valid_showcase_dataset(data: Mapping[str, Any]) -> None:
    """Validate ``data`` and raise ``ValueError`` with all errors if invalid."""
    errors = validate_showcase_dataset(data)
    if errors:
        raise ValueError("Invalid showcase dataset:\n  - " + "\n  - ".join(errors))
