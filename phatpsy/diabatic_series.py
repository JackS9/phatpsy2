"""Versioned ``diabatic_series`` output schema and strict validator.

Defines the optional ``diabatic_series`` block for path, NEB, IRC, and MECP
result JSONs.  Each path point is self-contained (computed per point with no
cross-point serialization bottleneck, parallelizable across path images) and
stores compact per-point summaries rather than raw integral or CI tensors.

Legacy result JSONs lacking a ``diabatic_series`` block degrade gracefully
when inspected through :func:`extract_diabatic_series`, which returns ``None``
when the key is absent and raises :class:`DiabaticSeriesValidationError` if
the block is present but malformed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DIABATIC_SERIES_SCHEMA_VERSION: str = "1.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({DIABATIC_SERIES_SCHEMA_VERSION})
ALLOWED_CHARACTER_TAGS = frozenset({"covalent", "ionic", "spin-sheet"})
ALLOWED_GEOMETRY_UNITS = frozenset({"bohr"})
ALLOWED_ENERGY_UNITS = frozenset({"hartree"})

WEIGHT_SUM_TOL: float = 1.0e-9
WEIGHT_MIN_TOL: float = -1.0e-9
EIGENVALUE_ORDER_TOL: float = 1.0e-12

FORBIDDEN_RAW_TENSOR_KEYS = frozenset(
    {
        "eri",
        "eris",
        "eri_tensor",
        "two_electron_integrals",
        "ci_vector",
        "ci_vectors",
        "ci_matrix",
        "fci_matrix",
        "hamiltonian_matrix",
        "density_matrix",
        "mo_coeffs",
    }
)

_ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "coordinate_label",
        "coordinate_units",
        "energy_units",
        "points",
        "metadata",
    }
)
_ALLOWED_POINT_KEYS = frozenset(
    {
        "point_index",
        "coordinate",
        "geometry",
        "sheet_energies",
        "structure_weights",
        "structure_energies",
        "adiabatic_eigenvalues",
        "character_tags",
        "label",
    }
)
_ALLOWED_GEOMETRY_KEYS = frozenset({"elements", "coords_bohr", "units", "atom_labels"})


class DiabaticSeriesValidationError(ValueError):
    """Raised when a ``diabatic_series`` payload violates the schema."""


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _require_finite_float(val: Any, context: str) -> float:
    if not _is_real_number(val):
        raise DiabaticSeriesValidationError(
            f"{context} must be a finite real number, got {type(val).__name__}"
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise DiabaticSeriesValidationError(f"{context} must be finite, got {val!r}")
    return fval


def _require_non_empty_str(val: Any, context: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise DiabaticSeriesValidationError(f"{context} must be a non-empty string")
    return val


def _check_no_forbidden_keys(mapping: Mapping[str, Any], context: str) -> None:
    bad = [k for k in mapping.keys() if str(k).lower() in FORBIDDEN_RAW_TENSOR_KEYS]
    if bad:
        raise DiabaticSeriesValidationError(
            f"{context} contains forbidden raw tensor key(s): {sorted(bad)}; "
            "diabatic_series must store compact per-point summaries only"
        )


def _require_float_mapping(
    raw: Any, context: str
) -> Dict[str, float]:
    if not isinstance(raw, Mapping) or len(raw) == 0:
        raise DiabaticSeriesValidationError(
            f"{context} must be a non-empty mapping of name -> float"
        )
    out: Dict[str, float] = {}
    for k, v in raw.items():
        key = _require_non_empty_str(k, f"{context} key")
        out[key] = _require_finite_float(v, f"{context}[{key!r}]")
    return out


@dataclass(frozen=True)
class PointGeometry:
    """Compact nuclear geometry in atomic units (Bohr) for a single path point."""

    elements: Tuple[str, ...]
    coords_bohr: Tuple[Tuple[float, float, float], ...]
    units: str = "bohr"
    atom_labels: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.units not in ALLOWED_GEOMETRY_UNITS:
            raise DiabaticSeriesValidationError(
                f"geometry.units must be one of {sorted(ALLOWED_GEOMETRY_UNITS)}, "
                f"got {self.units!r}"
            )
        if not self.elements:
            raise DiabaticSeriesValidationError("geometry.elements must be non-empty")
        for idx, elem in enumerate(self.elements):
            _require_non_empty_str(elem, f"geometry.elements[{idx}]")
        if len(self.coords_bohr) != len(self.elements):
            raise DiabaticSeriesValidationError(
                f"geometry.coords_bohr length ({len(self.coords_bohr)}) must match "
                f"geometry.elements length ({len(self.elements)})"
            )
        for idx, xyz in enumerate(self.coords_bohr):
            if len(xyz) != 3:
                raise DiabaticSeriesValidationError(
                    f"geometry.coords_bohr[{idx}] must have 3 coordinates, got {len(xyz)}"
                )
            for axis, c in enumerate(xyz):
                _require_finite_float(c, f"geometry.coords_bohr[{idx}][{axis}]")
        if self.atom_labels is not None:
            if len(self.atom_labels) != len(self.elements):
                raise DiabaticSeriesValidationError(
                    f"geometry.atom_labels length ({len(self.atom_labels)}) must match "
                    f"geometry.elements length ({len(self.elements)})"
                )
            for idx, lbl in enumerate(self.atom_labels):
                _require_non_empty_str(lbl, f"geometry.atom_labels[{idx}]")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "elements": list(self.elements),
            "coords_bohr": [[float(x), float(y), float(z)] for x, y, z in self.coords_bohr],
            "units": self.units,
        }
        if self.atom_labels is not None:
            out["atom_labels"] = list(self.atom_labels)
        return out

    @classmethod
    def from_dict(cls, data: Any, *, context: str = "geometry") -> "PointGeometry":
        if not isinstance(data, Mapping):
            raise DiabaticSeriesValidationError(f"{context} must be a mapping")
        _check_no_forbidden_keys(data, context)
        unknown = set(data.keys()) - _ALLOWED_GEOMETRY_KEYS
        if unknown:
            raise DiabaticSeriesValidationError(
                f"{context} has unknown key(s): {sorted(unknown)}"
            )
        raw_elements = data.get("elements")
        if not isinstance(raw_elements, Sequence) or isinstance(raw_elements, (str, bytes)):
            raise DiabaticSeriesValidationError(f"{context}.elements must be a list of strings")
        elements = tuple(
            _require_non_empty_str(e, f"{context}.elements[{i}]")
            for i, e in enumerate(raw_elements)
        )
        raw_coords = data.get("coords_bohr")
        if not isinstance(raw_coords, Sequence) or isinstance(raw_coords, (str, bytes)):
            raise DiabaticSeriesValidationError(
                f"{context}.coords_bohr must be a list of [x, y, z] triples"
            )
        coords: List[Tuple[float, float, float]] = []
        for i, row in enumerate(raw_coords):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 3:
                raise DiabaticSeriesValidationError(
                    f"{context}.coords_bohr[{i}] must be a 3-element sequence"
                )
            coords.append(
                (
                    _require_finite_float(row[0], f"{context}.coords_bohr[{i}][0]"),
                    _require_finite_float(row[1], f"{context}.coords_bohr[{i}][1]"),
                    _require_finite_float(row[2], f"{context}.coords_bohr[{i}][2]"),
                )
            )
        units = str(data.get("units", "bohr"))
        raw_labels = data.get("atom_labels")
        atom_labels: Optional[Tuple[str, ...]] = None
        if raw_labels is not None:
            if not isinstance(raw_labels, Sequence) or isinstance(raw_labels, (str, bytes)):
                raise DiabaticSeriesValidationError(
                    f"{context}.atom_labels must be a list of strings"
                )
            atom_labels = tuple(
                _require_non_empty_str(lbl, f"{context}.atom_labels[{i}]")
                for i, lbl in enumerate(raw_labels)
            )
        return cls(
            elements=elements,
            coords_bohr=tuple(coords),
            units=units,
            atom_labels=atom_labels,
        )


@dataclass(frozen=True)
class DiabaticSeriesPoint:
    """Self-contained per-point diabatic and adiabatic summary along a path."""

    point_index: int
    coordinate: float
    geometry: PointGeometry
    sheet_energies: Dict[str, float]
    structure_weights: Dict[str, float]
    structure_energies: Dict[str, float]
    adiabatic_eigenvalues: Tuple[float, ...]
    character_tags: Dict[str, str]
    label: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.point_index, int) or isinstance(self.point_index, bool) or self.point_index < 0:
            raise DiabaticSeriesValidationError(
                f"point_index must be a non-negative integer, got {self.point_index!r}"
            )
        _require_finite_float(self.coordinate, f"point[{self.point_index}].coordinate")
        if not isinstance(self.geometry, PointGeometry):
            raise DiabaticSeriesValidationError(
                f"point[{self.point_index}].geometry must be a PointGeometry instance"
            )
        ctx = f"point[{self.point_index}]"

        if not self.sheet_energies:
            raise DiabaticSeriesValidationError(f"{ctx}.sheet_energies must be non-empty")
        for k, v in self.sheet_energies.items():
            _require_non_empty_str(k, f"{ctx}.sheet_energies key")
            _require_finite_float(v, f"{ctx}.sheet_energies[{k!r}]")

        if not self.structure_weights:
            raise DiabaticSeriesValidationError(f"{ctx}.structure_weights must be non-empty")
        w_sum = 0.0
        for k, w in self.structure_weights.items():
            _require_non_empty_str(k, f"{ctx}.structure_weights key")
            wf = _require_finite_float(w, f"{ctx}.structure_weights[{k!r}]")
            if wf < WEIGHT_MIN_TOL:
                raise DiabaticSeriesValidationError(
                    f"{ctx}.structure_weights[{k!r}] must be >= {WEIGHT_MIN_TOL}, got {wf}"
                )
            w_sum += wf
        if abs(w_sum - 1.0) > WEIGHT_SUM_TOL:
            raise DiabaticSeriesValidationError(
                f"{ctx}.structure_weights must sum to 1.0 within {WEIGHT_SUM_TOL:g}, "
                f"got {w_sum:.12f}"
            )

        if not self.structure_energies:
            raise DiabaticSeriesValidationError(f"{ctx}.structure_energies must be non-empty")
        for k, v in self.structure_energies.items():
            _require_non_empty_str(k, f"{ctx}.structure_energies key")
            _require_finite_float(v, f"{ctx}.structure_energies[{k!r}]")
        if set(self.structure_energies.keys()) != set(self.structure_weights.keys()):
            raise DiabaticSeriesValidationError(
                f"{ctx}.structure_energies keys {sorted(self.structure_energies.keys())} "
                f"must match structure_weights keys {sorted(self.structure_weights.keys())}"
            )

        if not self.adiabatic_eigenvalues:
            raise DiabaticSeriesValidationError(
                f"{ctx}.adiabatic_eigenvalues must be non-empty"
            )
        prev_e: Optional[float] = None
        for k, e in enumerate(self.adiabatic_eigenvalues):
            ef = _require_finite_float(e, f"{ctx}.adiabatic_eigenvalues[{k}]")
            if prev_e is not None and ef < prev_e - EIGENVALUE_ORDER_TOL:
                raise DiabaticSeriesValidationError(
                    f"{ctx}.adiabatic_eigenvalues must be sorted ascending "
                    f"(index {k - 1}={prev_e} > index {k}={ef})"
                )
            prev_e = ef

        if not self.character_tags:
            raise DiabaticSeriesValidationError(f"{ctx}.character_tags must be non-empty")
        for k, tag in self.character_tags.items():
            _require_non_empty_str(k, f"{ctx}.character_tags key")
            if tag not in ALLOWED_CHARACTER_TAGS:
                raise DiabaticSeriesValidationError(
                    f"{ctx}.character_tags[{k!r}] must be one of "
                    f"{sorted(ALLOWED_CHARACTER_TAGS)}, got {tag!r}"
                )
        required_tag_keys = set(self.sheet_energies.keys()) | set(self.structure_weights.keys())
        missing_tags = required_tag_keys - set(self.character_tags.keys())
        if missing_tags:
            raise DiabaticSeriesValidationError(
                f"{ctx}.character_tags missing tag(s) for: {sorted(missing_tags)}"
            )

        if self.label is not None:
            _require_non_empty_str(self.label, f"{ctx}.label")

    @property
    def adiabatic_gap_ha(self) -> Optional[float]:
        """Gap ``E_1 - E_0`` in Hartrees, or ``None`` if fewer than 2 adiabatic states."""
        if len(self.adiabatic_eigenvalues) < 2:
            return None
        return float(self.adiabatic_eigenvalues[1] - self.adiabatic_eigenvalues[0])

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "point_index": int(self.point_index),
            "coordinate": float(self.coordinate),
            "geometry": self.geometry.to_dict(),
            "sheet_energies": {k: float(v) for k, v in self.sheet_energies.items()},
            "structure_weights": {k: float(v) for k, v in self.structure_weights.items()},
            "structure_energies": {k: float(v) for k, v in self.structure_energies.items()},
            "adiabatic_eigenvalues": [float(e) for e in self.adiabatic_eigenvalues],
            "character_tags": dict(self.character_tags),
        }
        if self.label is not None:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(cls, data: Any, *, fallback_index: Optional[int] = None) -> "DiabaticSeriesPoint":
        if not isinstance(data, Mapping):
            raise DiabaticSeriesValidationError("Each diabatic_series point must be a mapping")
        _check_no_forbidden_keys(data, "diabatic_series.point")
        unknown = set(data.keys()) - _ALLOWED_POINT_KEYS
        if unknown:
            raise DiabaticSeriesValidationError(
                f"diabatic_series.point has unknown key(s): {sorted(unknown)}"
            )
        raw_idx = data.get("point_index", fallback_index)
        if not isinstance(raw_idx, int) or isinstance(raw_idx, bool) or raw_idx < 0:
            raise DiabaticSeriesValidationError(
                f"diabatic_series.point.point_index must be a non-negative integer, got {raw_idx!r}"
            )
        ctx = f"diabatic_series.points[{raw_idx}]"
        if "coordinate" not in data:
            raise DiabaticSeriesValidationError(f"{ctx} missing required field 'coordinate'")
        coord = _require_finite_float(data["coordinate"], f"{ctx}.coordinate")

        if "geometry" not in data:
            raise DiabaticSeriesValidationError(f"{ctx} missing required field 'geometry'")
        geom = PointGeometry.from_dict(data["geometry"], context=f"{ctx}.geometry")

        sheet_energies = _require_float_mapping(
            data.get("sheet_energies"), f"{ctx}.sheet_energies"
        )
        structure_weights = _require_float_mapping(
            data.get("structure_weights"), f"{ctx}.structure_weights"
        )
        structure_energies = _require_float_mapping(
            data.get("structure_energies"), f"{ctx}.structure_energies"
        )

        raw_eigs = data.get("adiabatic_eigenvalues")
        if not isinstance(raw_eigs, Sequence) or isinstance(raw_eigs, (str, bytes)) or len(raw_eigs) == 0:
            raise DiabaticSeriesValidationError(
                f"{ctx}.adiabatic_eigenvalues must be a non-empty list of floats"
            )
        adiabatic_eigenvalues = tuple(
            _require_finite_float(e, f"{ctx}.adiabatic_eigenvalues[{k}]")
            for k, e in enumerate(raw_eigs)
        )

        raw_tags = data.get("character_tags")
        if not isinstance(raw_tags, Mapping) or len(raw_tags) == 0:
            raise DiabaticSeriesValidationError(
                f"{ctx}.character_tags must be a non-empty mapping"
            )
        character_tags: Dict[str, str] = {}
        for k, v in raw_tags.items():
            key = _require_non_empty_str(k, f"{ctx}.character_tags key")
            val = _require_non_empty_str(v, f"{ctx}.character_tags[{key!r}]")
            character_tags[key] = val

        raw_label = data.get("label")
        label = _require_non_empty_str(raw_label, f"{ctx}.label") if raw_label is not None else None

        return cls(
            point_index=raw_idx,
            coordinate=coord,
            geometry=geom,
            sheet_energies=sheet_energies,
            structure_weights=structure_weights,
            structure_energies=structure_energies,
            adiabatic_eigenvalues=adiabatic_eigenvalues,
            character_tags=character_tags,
            label=label,
        )


@dataclass(frozen=True)
class DiabaticSeries:
    """Versioned ``diabatic_series`` block attached to path / NEB / MECP JSONs."""

    points: Tuple[DiabaticSeriesPoint, ...]
    schema_version: str = DIABATIC_SERIES_SCHEMA_VERSION
    coordinate_label: str = "Reaction coordinate"
    coordinate_units: str = "bohr"
    energy_units: str = "hartree"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise DiabaticSeriesValidationError(
                f"Unsupported diabatic_series schema_version {self.schema_version!r}; "
                f"supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        _require_non_empty_str(self.coordinate_label, "diabatic_series.coordinate_label")
        _require_non_empty_str(self.coordinate_units, "diabatic_series.coordinate_units")
        if self.energy_units not in ALLOWED_ENERGY_UNITS:
            raise DiabaticSeriesValidationError(
                f"diabatic_series.energy_units must be one of {sorted(ALLOWED_ENERGY_UNITS)}, "
                f"got {self.energy_units!r}"
            )
        if not self.points:
            raise DiabaticSeriesValidationError("diabatic_series.points must be non-empty")
        _check_no_forbidden_keys(self.metadata, "diabatic_series.metadata")

        ref_elements = self.points[0].geometry.elements
        for expected_idx, pt in enumerate(self.points):
            if not isinstance(pt, DiabaticSeriesPoint):
                raise DiabaticSeriesValidationError(
                    f"diabatic_series.points[{expected_idx}] must be a DiabaticSeriesPoint"
                )
            if pt.point_index != expected_idx:
                raise DiabaticSeriesValidationError(
                    f"diabatic_series.points[{expected_idx}].point_index must be "
                    f"{expected_idx}, got {pt.point_index}"
                )
            if pt.geometry.elements != ref_elements:
                raise DiabaticSeriesValidationError(
                    f"diabatic_series.points[{expected_idx}].geometry.elements "
                    f"{pt.geometry.elements} does not match point 0 elements {ref_elements}"
                )

    def adiabatic_gaps_ha(self) -> List[Optional[float]]:
        """Computed ``E_1(q) - E_0(q)`` in Hartrees for each path point."""
        return [pt.adiabatic_gap_ha for pt in self.points]

    def minimum_adiabatic_gap(self) -> Optional[Dict[str, Any]]:
        """Locate the path point with the minimum adiabatic gap ``E_1 - E_0``.

        Computed directly from ``adiabatic_eigenvalues`` without stored constants.
        Returns ``None`` if no point has at least two adiabatic eigenvalues.
        """
        best: Optional[Dict[str, Any]] = None
        for pt in self.points:
            gap = pt.adiabatic_gap_ha
            if gap is None:
                continue
            if best is None or gap < best["gap_ha"]:
                best = {
                    "point_index": pt.point_index,
                    "coordinate": pt.coordinate,
                    "gap_ha": gap,
                    "e0_ha": float(pt.adiabatic_eigenvalues[0]),
                    "e1_ha": float(pt.adiabatic_eigenvalues[1]),
                }
        return best

    def sheet_ids(self) -> Tuple[str, ...]:
        """Ordered union of sheet IDs across all path points."""
        seen: Dict[str, None] = {}
        for pt in self.points:
            for k in pt.sheet_energies.keys():
                seen.setdefault(k, None)
        return tuple(seen.keys())

    def structure_ids(self) -> Tuple[str, ...]:
        """Ordered union of VB structure IDs across all path points."""
        seen: Dict[str, None] = {}
        for pt in self.points:
            for k in pt.structure_weights.keys():
                seen.setdefault(k, None)
        return tuple(seen.keys())

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "coordinate_label": self.coordinate_label,
            "coordinate_units": self.coordinate_units,
            "energy_units": self.energy_units,
            "points": [pt.to_dict() for pt in self.points],
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "DiabaticSeries":
        if not isinstance(data, Mapping):
            raise DiabaticSeriesValidationError("diabatic_series must be a mapping")
        _check_no_forbidden_keys(data, "diabatic_series")
        unknown = set(data.keys()) - _ALLOWED_TOP_KEYS
        if unknown:
            raise DiabaticSeriesValidationError(
                f"diabatic_series has unknown key(s): {sorted(unknown)}"
            )
        if "schema_version" not in data:
            raise DiabaticSeriesValidationError(
                "diabatic_series missing required field 'schema_version'"
            )
        schema_version = _require_non_empty_str(
            data["schema_version"], "diabatic_series.schema_version"
        )
        coordinate_label = _require_non_empty_str(
            data.get("coordinate_label", "Reaction coordinate"),
            "diabatic_series.coordinate_label",
        )
        coordinate_units = _require_non_empty_str(
            data.get("coordinate_units", "bohr"),
            "diabatic_series.coordinate_units",
        )
        energy_units = _require_non_empty_str(
            data.get("energy_units", "hartree"),
            "diabatic_series.energy_units",
        )
        raw_points = data.get("points")
        if not isinstance(raw_points, Sequence) or isinstance(raw_points, (str, bytes)) or len(raw_points) == 0:
            raise DiabaticSeriesValidationError(
                "diabatic_series.points must be a non-empty list of points"
            )
        points = tuple(
            DiabaticSeriesPoint.from_dict(raw_pt, fallback_index=i)
            for i, raw_pt in enumerate(raw_points)
        )
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise DiabaticSeriesValidationError("diabatic_series.metadata must be a mapping")
        metadata = dict(raw_meta)
        return cls(
            points=points,
            schema_version=schema_version,
            coordinate_label=coordinate_label,
            coordinate_units=coordinate_units,
            energy_units=energy_units,
            metadata=metadata,
        )


def validate_diabatic_series(data: Mapping[str, Any]) -> DiabaticSeries:
    """Validate a raw ``diabatic_series`` dict and return a typed :class:`DiabaticSeries`."""
    return DiabaticSeries.from_dict(data)


def extract_diabatic_series(payload: Mapping[str, Any]) -> Optional[DiabaticSeries]:
    """Extract and validate an optional ``diabatic_series`` block from a result JSON.

    Returns ``None`` when the ``diabatic_series`` key is absent or ``None``
    (allowing legacy path/NEB/MECP JSONs to degrade gracefully to a sheet-level
    view).  If the key is present and non-null, validates strictly and raises
    :class:`DiabaticSeriesValidationError` on any violation.
    """
    if not isinstance(payload, Mapping):
        raise DiabaticSeriesValidationError("Result payload must be a mapping")
    if "diabatic_series" not in payload or payload["diabatic_series"] is None:
        return None
    return validate_diabatic_series(payload["diabatic_series"])
