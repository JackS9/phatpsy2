"""Spectator-atom library lookup, matching, ``library://`` URI parsing, and resolution (Stage 3: R6, R7).

Implements rulings R6 (lookup/matching & frame alignment) and R7 (YAML ``library://``
references & R9/R10 policy interaction):

* :func:`is_library_ref` and :func:`parse_library_ref` parse ``library://<entry_id>``,
  ``library:<entry_id>``, ``library://auto``, ``library:auto``,
  ``library://match?...``, and ``{"library": ...}`` dict references.
* :func:`compute_frame_alignment_matrix` computes exact ``O(3)`` alignment rotations
  between source and destination local frames (``"axes"`` or ``"normal"``).
* :func:`match_spectator_library` implements exact-by-default matching for frozen
  opt-out spectators and nearest-neighbor fallback for cycle-0 super-cycle seeds,
  with hard physics/schema/tier/charge filters and configurable basis mismatch.
* :func:`resolve_spectator_entry` resolves a URI, dict, or :class:`MatchQuery` against
  a :class:`~phatpsy.spectator_library_store.SpectatorLibrary`, validates R5 integrity
  and invalidation rules, composes ``R_total = R_sym @ R_frame``, handles spin-flip
  parity, and transfers orbitals via :meth:`FrozenEnvironmentAtom.transfer_to_basis`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qsl, unquote

import numpy as np

from phatpsy.api.storage import DEFAULT_OWNER_SUBJECT
from phatpsy.embedding import FrozenEnvironmentAtom
from phatpsy.spectator_library import (
    PHYSICS_COMPAT_VERSION,
    SPECTATOR_LIBRARY_SCHEMA_VERSION,
    VALID_SITE_CLASSES,
    InvalidationReport,
    compute_basis_hash,
)
from phatpsy.spectator_library_store import SpectatorLibrary, SpectatorLibraryRecord
from phatpsy.state import EmbeddedAtomState
from phatpsy.symmetry_ops import _rodrigues_rotation, validate_o3_matrix

VALID_LIBRARY_MATCH_POLICIES: Tuple[str, ...] = ("exact", "nearest")
VALID_LIBRARY_BASIS_MISMATCH: Tuple[str, ...] = ("error", "project")
VALID_LIBRARY_ROLES: Tuple[str, ...] = ("frozen", "cycle0")

_SITE_CLASS_DISTANCE_GROUPS: Tuple[Tuple[str, str, float], ...] = (
    ("bulk", "subsurface", 0.5),
    ("bulk", "surface", 1.0),
    ("surface", "subsurface", 1.0),
)

_ALLOWED_QUERY_KEYS = frozenset(
    {
        "entry_id",
        "element",
        "site_class",
        "crystal_structure",
        "facet",
        "layer_index",
        "coordination_number",
        "r_nn_bohr",
        "r_nn_tol_bohr",
        "basis_name",
        "basis_hash",
        "integral_backend",
        "sto_ng_primitives",
        "method",
        "net_spin",
        "spin_tol",
        "spin_mode",
        "net_charge",
        "local_geometry_hash",
        "role",
        "match_policy",
        "basis_mismatch",
        "allow_experimental",
        "allow_spin_flip",
        "local_frame",
        "tags",
    }
)


def _parse_bool(val: Any, field_name: str) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value {val!r} for library ref parameter '{field_name}'.")


def _parse_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Invalid integer value {val!r} for library ref parameter '{field_name}'.")
    try:
        return int(val)
    except Exception as exc:
        raise ValueError(
            f"Invalid integer value {val!r} for library ref parameter '{field_name}'."
        ) from exc


def _parse_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"Invalid float value {val!r} for library ref parameter '{field_name}'.")
    try:
        fv = float(val)
    except Exception as exc:
        raise ValueError(
            f"Invalid float value {val!r} for library ref parameter '{field_name}'."
        ) from exc
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float value {val!r} for library ref parameter '{field_name}'.")
    return fv


def _normalize_enum(val: Any, allowed: Tuple[str, ...], field_name: str) -> str:
    s = str(val).strip().lower()
    if s not in allowed:
        raise ValueError(
            f"Invalid {field_name}={val!r}; expected one of {allowed}."
        )
    return s


VALID_LIBRARY_SPIN_MODES: Tuple[str, ...] = ("exact", "emergent_polarized", "closed_shell", "any")


def _normalize_query_params(raw: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k_raw, v in raw.items():
        k = str(k_raw).strip()
        if k == "library":
            continue
        if k not in _ALLOWED_QUERY_KEYS:
            raise ValueError(
                f"Unknown spectator library reference parameter {k!r}; "
                f"allowed: {sorted(_ALLOWED_QUERY_KEYS)}."
            )
        if v is None:
            continue
        if k == "site_class":
            out[k] = _normalize_enum(v, VALID_SITE_CLASSES, "site_class")
        elif k == "match_policy":
            out[k] = _normalize_enum(v, VALID_LIBRARY_MATCH_POLICIES, "match_policy")
        elif k == "basis_mismatch":
            out[k] = _normalize_enum(v, VALID_LIBRARY_BASIS_MISMATCH, "basis_mismatch")
        elif k == "role":
            out[k] = _normalize_enum(v, VALID_LIBRARY_ROLES, "role")
        elif k == "spin_mode":
            out[k] = _normalize_enum(v, VALID_LIBRARY_SPIN_MODES, "spin_mode")
        elif k in ("allow_experimental", "allow_spin_flip"):
            out[k] = _parse_bool(v, k)
        elif k in ("layer_index", "coordination_number", "sto_ng_primitives"):
            out[k] = _parse_int(v, k)
        elif k in ("r_nn_bohr", "r_nn_tol_bohr", "net_spin", "spin_tol", "net_charge"):
            out[k] = _parse_float(v, k)
            if k == "spin_tol" and out[k] < 0.0:
                raise ValueError(f"spin_tol must be >= 0, got {out[k]!r}.")
        elif k == "element":
            s = str(v).strip().capitalize()
            if not s:
                raise ValueError("Empty element in library reference.")
            out[k] = s
        elif k == "tags":
            if isinstance(v, str):
                out[k] = tuple(t.strip() for t in v.split(",") if t.strip())
            elif isinstance(v, (list, tuple, set)):
                out[k] = tuple(str(t).strip() for t in v if str(t).strip())
            else:
                raise ValueError(f"Invalid tags value {v!r} in library reference.")
        elif k == "local_frame":
            if not isinstance(v, Mapping):
                raise ValueError("local_frame in library reference must be a mapping.")
            out[k] = dict(v)
        else:
            s = str(v).strip()
            if s:
                out[k] = s
    return out


def is_library_ref(val: Any) -> bool:
    """Return ``True`` if ``val`` is a ``library:`` / ``library://`` URI or ``{"library": ...}`` dict."""
    if isinstance(val, str):
        s = val.strip()
        return s.startswith("library:")
    if isinstance(val, Mapping):
        return "library" in val
    return False


def parse_library_ref(val: Any) -> Dict[str, Any]:
    """Parse a spectator library URI or dict reference into a normalized descriptor dict.

    Accepted forms:
      - ``"library://<entry_id>"`` or ``"library:<entry_id>"`` -> ``{"mode": "id", "entry_id": ..., "params": {...}}``
      - ``"library://auto"`` or ``"library:auto"`` -> ``{"mode": "match", "entry_id": None, "params": {...}}``
      - ``"library://match?site_class=surface&facet=100"`` -> ``{"mode": "match", "entry_id": None, "params": {...}}``
      - ``{"library": "auto", "site_class": "surface", ...}`` or ``{"library": "<entry_id>", ...}``
        or ``{"library": {"mode": "match", ...}}``
    """
    if isinstance(val, str):
        raw_s = val.strip()
        if not raw_s.startswith("library:"):
            raise ValueError(f"Expected library: URI, got {val!r}.")
        rest = raw_s[len("library:") :]
        if rest.startswith("//"):
            rest = rest[2:]
        if "?" in rest:
            target, query_str = rest.split("?", 1)
        else:
            target, query_str = rest, ""
        target = unquote(target).strip().strip("/")
        if not target:
            raise ValueError(
                f"Malformed spectator library URI {val!r}: missing entry_id, 'auto', or 'match'."
            )
        if "/" in target:
            raise ValueError(
                f"Malformed spectator library URI {val!r}: unexpected path separator in {target!r}."
            )
        raw_params: Dict[str, Any] = {}
        if query_str:
            for k, v in parse_qsl(query_str, keep_blank_values=False, strict_parsing=True):
                raw_params[k] = v
        params = _normalize_query_params(raw_params)
        target_low = target.lower()
        if target_low in ("auto", "match"):
            return {"mode": "match", "entry_id": None, "params": params}
        return {"mode": "id", "entry_id": target, "params": params}

    if isinstance(val, Mapping):
        if "library" not in val:
            raise ValueError(f"Expected mapping containing 'library' key, got {list(val.keys())}.")
        lib_val = val["library"]
        extra_raw = {k: v for k, v in val.items() if k != "library"}
        if isinstance(lib_val, Mapping):
            combined = dict(lib_val)
            combined.update(extra_raw)
            mode_raw = str(combined.pop("mode", "match")).strip().lower()
            eid = combined.pop("entry_id", None)
            params = _normalize_query_params(combined)
            if eid is not None or mode_raw == "id":
                eid_s = str(eid or "").strip()
                if not eid_s:
                    raise ValueError(f"Library ref dict with mode='id' requires non-empty entry_id: {val!r}.")
                return {"mode": "id", "entry_id": eid_s, "params": params}
            if mode_raw in ("auto", "match"):
                return {"mode": "match", "entry_id": None, "params": params}
            raise ValueError(f"Invalid library ref dict mode {mode_raw!r}.")
        if isinstance(lib_val, str):
            s = lib_val.strip()
            if not s:
                raise ValueError(f"Empty 'library' value in reference dict: {val!r}.")
            if s.startswith("library:"):
                parsed = parse_library_ref(s)
                merged = dict(parsed["params"])
                merged.update(_normalize_query_params(extra_raw))
                return {"mode": parsed["mode"], "entry_id": parsed["entry_id"], "params": merged}
            params = _normalize_query_params(extra_raw)
            if s.lower() in ("auto", "match"):
                return {"mode": "match", "entry_id": None, "params": params}
            if "/" in s or "?" in s:
                raise ValueError(f"Malformed entry_id {s!r} in library reference dict.")
            return {"mode": "id", "entry_id": s, "params": params}
        raise ValueError(f"Unsupported 'library' value type {type(lib_val).__name__} in {val!r}.")

    raise ValueError(f"Unsupported spectator library reference type: {type(val).__name__}.")


def _extract_unit_axes(axes_raw: Any, label: str) -> np.ndarray:
    arr = np.asarray(axes_raw, dtype=float)
    if arr.shape != (3, 3):
        raise ValueError(f"{label} 'axes' must have shape (3, 3), got {arr.shape}.")
    return validate_o3_matrix(arr)


def _extract_unit_normal(normal_raw: Any, label: str) -> np.ndarray:
    vec = np.asarray(normal_raw, dtype=float)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} 'normal' must be a 3-element finite vector, got {normal_raw!r}.")
    nrm = float(np.linalg.norm(vec))
    if nrm <= 1.0e-12:
        raise ValueError(f"{label} 'normal' vector must be non-zero.")
    return vec / nrm


def compute_frame_alignment_matrix(
    src_frame: Optional[Mapping[str, Any]],
    dst_frame: Optional[Mapping[str, Any]],
) -> np.ndarray:
    """Compute exact ``3x3`` ``O(3)`` rotation matrix mapping ``src_frame`` to ``dst_frame``.

    Supports:
      - ``{"axes": [[...], [...], [...]]}`` where rows (or orthonormal basis matrix) define
        the local Cartesian frame: returns ``R`` such that ``R @ src_axes == dst_axes``
        (interpreting columns as unit vectors; row-basis input is automatically transposed
        if passed as standard row vectors ``e_1, e_2, e_3``? Wait: to remain unambiguous,
        we treat ``axes`` as columns ``[u_x, u_y, u_z]`` matching ``validate_o3_matrix`` so
        ``R = dst_axes @ src_axes.T`` satisfies ``R @ src_axes[:, i] == dst_axes[:, i]``).
      - ``{"normal": [nx, ny, nz]}`` minimal-angle Rodrigues rotation mapping ``u_src -> u_dst``,
        including the 180-degree antiparallel case.

    Returns identity ``I_3`` when either frame is ``None`` or empty.
    """
    if not src_frame or not dst_frame:
        return np.eye(3, dtype=float)

    if "axes" in src_frame and "axes" in dst_frame and src_frame["axes"] is not None and dst_frame["axes"] is not None:
        A_src = _extract_unit_axes(src_frame["axes"], "src_frame")
        A_dst = _extract_unit_axes(dst_frame["axes"], "dst_frame")
        R = A_dst @ A_src.T
        return validate_o3_matrix(R)

    if "normal" in src_frame and "normal" in dst_frame and src_frame["normal"] is not None and dst_frame["normal"] is not None:
        u_src = _extract_unit_normal(src_frame["normal"], "src_frame")
        u_dst = _extract_unit_normal(dst_frame["normal"], "dst_frame")
        dot = float(np.clip(np.dot(u_src, u_dst), -1.0, 1.0))
        if dot > 1.0 - 1.0e-12:
            return np.eye(3, dtype=float)
        if dot < -1.0 + 1.0e-12:
            # Deterministic perpendicular axis for 180-degree rotation
            ref = np.array([1.0, 0.0, 0.0], dtype=float)
            if abs(float(np.dot(u_src, ref))) > 0.9:
                ref = np.array([0.0, 1.0, 0.0], dtype=float)
            axis = np.cross(u_src, ref)
            axis /= float(np.linalg.norm(axis))
            R = _rodrigues_rotation(axis, math.pi)
            return validate_o3_matrix(R)
        axis = np.cross(u_src, u_dst)
        axis_norm = float(np.linalg.norm(axis))
        angle = math.atan2(axis_norm, dot)
        R = _rodrigues_rotation(axis / axis_norm, angle)
        return validate_o3_matrix(R)

    raise ValueError(
        "Incompatible local frames for alignment: both src_frame and dst_frame must "
        "provide either 'axes' (3x3 orthonormal matrix) or 'normal' (3-vector)."
    )


@dataclass
class MatchQuery:
    """Query specification for matching spectator-atom library entries (R6)."""

    element: str
    site_class: Optional[str] = None
    crystal_structure: Optional[str] = None
    facet: Optional[str] = None
    coordination_number: Optional[int] = None
    r_nn_bohr: Optional[float] = None
    r_nn_tol_bohr: float = 0.02
    basis_name: Optional[str] = None
    basis_hash: Optional[str] = None
    integral_backend: Optional[str] = "sto_ng"
    sto_ng_primitives: Optional[int] = 6
    method: Optional[str] = None
    net_spin: Optional[float] = None
    spin_tol: float = 1.0e-3
    spin_mode: Optional[str] = None
    net_charge: Optional[float] = 0.0
    local_geometry_hash: Optional[str] = None
    role: str = "frozen"
    match_policy: Optional[str] = None
    basis_mismatch: str = "error"
    allow_experimental: bool = False
    allow_spin_flip: bool = True
    physics_compat_version: int = PHYSICS_COMPAT_VERSION
    owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT
    include_bundled: bool = True

    def __post_init__(self) -> None:
        el = str(self.element).strip().capitalize()
        if not el:
            raise ValueError("MatchQuery.element must be non-empty.")
        self.element = el
        if self.site_class is not None:
            self.site_class = _normalize_enum(self.site_class, VALID_SITE_CLASSES, "site_class")
        self.role = _normalize_enum(self.role, VALID_LIBRARY_ROLES, "role")
        if self.match_policy is not None:
            self.match_policy = _normalize_enum(
                self.match_policy, VALID_LIBRARY_MATCH_POLICIES, "match_policy"
            )
        self.basis_mismatch = _normalize_enum(
            self.basis_mismatch, VALID_LIBRARY_BASIS_MISMATCH, "basis_mismatch"
        )
        if not math.isfinite(float(self.r_nn_tol_bohr)) or float(self.r_nn_tol_bohr) < 0.0:
            raise ValueError(f"MatchQuery.r_nn_tol_bohr must be >= 0, got {self.r_nn_tol_bohr!r}.")
        self.r_nn_tol_bohr = float(self.r_nn_tol_bohr)
        if not math.isfinite(float(self.spin_tol)) or float(self.spin_tol) < 0.0:
            raise ValueError(f"MatchQuery.spin_tol must be >= 0, got {self.spin_tol!r}.")
        self.spin_tol = float(self.spin_tol)
        if self.spin_mode is not None:
            self.spin_mode = _normalize_enum(self.spin_mode, VALID_LIBRARY_SPIN_MODES, "spin_mode")

    @property
    def effective_match_policy(self) -> str:
        """Exact by default for ``role='frozen'``; nearest fallback for ``role='cycle0'``."""
        if self.match_policy is not None:
            return self.match_policy
        return "exact" if self.role == "frozen" else "nearest"


@dataclass
class MatchResult:
    """Ranked match candidate returned by :func:`match_spectator_library` / :func:`resolve_spectator_entry`."""

    record: SpectatorLibraryRecord
    score: float
    exact: bool
    spin_flip_needed: bool = False
    basis_projection_needed: bool = False
    frame_rotation_matrix: Optional[List[List[float]]] = None
    warnings: List[str] = field(default_factory=list)
    axis_notes: Dict[str, str] = field(default_factory=dict)
    invalidation: Optional[InvalidationReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.record.entry_id,
            "content_hash": self.record.content_hash,
            "element": self.record.element,
            "site_class": self.record.site_class,
            "basis_name": self.record.basis_name,
            "basis_hash": self.record.basis_hash,
            "tier": self.record.tier,
            "storage_tier": self.record.storage_tier,
            "score": float(self.score),
            "exact": bool(self.exact),
            "spin_flip_needed": bool(self.spin_flip_needed),
            "basis_projection_needed": bool(self.basis_projection_needed),
            "frame_rotation_matrix": self.frame_rotation_matrix,
            "warnings": list(self.warnings),
            "axis_notes": dict(self.axis_notes),
            "invalidation": (self.invalidation.to_dict() if self.invalidation is not None else None),
        }


class SpectatorLibraryMatchError(LookupError):
    """Raised when no spectator library entry satisfies the requested query / policy."""

    def __init__(self, message: str, *, query: Optional[MatchQuery] = None, rejections: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.query = query
        self.rejections = list(rejections or [])


def _site_class_penalty(src_sc: str, dst_sc: str) -> float:
    a = str(src_sc).strip().lower()
    b = str(dst_sc).strip().lower()
    if a == b:
        return 0.0
    pair = {a, b}
    for x, y, pen in _SITE_CLASS_DISTANCE_GROUPS:
        if pair == {x, y}:
            return pen
    return 2.0


def _major_ver(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s.split(".", 1)[0] if s else None


def match_spectator_library(
    library: SpectatorLibrary,
    query: MatchQuery,
    *,
    top_k: int = 5,
) -> List[MatchResult]:
    """Search and rank spectator library entries matching ``query`` under R6 rules."""
    policy = query.effective_match_policy
    target_major = _major_ver(SPECTATOR_LIBRARY_SCHEMA_VERSION)
    records = library.list_records(
        element=query.element,
        owner_subject=query.owner_subject,
        include_bundled=query.include_bundled,
        limit=100_000,
        offset=0,
    )

    candidates: List[MatchResult] = []
    for rec in records:
        # Hard filters (never bypassed by nearest policy)
        if rec.element.lower() != query.element.lower():
            continue
        if int(rec.physics_compat_version) != int(query.physics_compat_version):
            continue
        if _major_ver(rec.schema_version) != target_major:
            continue
        if rec.tier.lower() == "experimental" and not query.allow_experimental:
            continue
        if query.net_charge is not None and abs(float(rec.net_charge) - float(query.net_charge)) > 1.0e-2:
            continue

        score = 0.0
        exact = True
        spin_flip_needed = False
        basis_projection_needed = False
        warns: List[str] = []
        notes: Dict[str, str] = {}

        if rec.tier.lower() == "experimental":
            warns.append(f"Using quarantined experimental entry '{rec.entry_id}'.")

        # Basis axis
        basis_ok = True
        if query.basis_hash:
            if rec.basis_hash != query.basis_hash:
                basis_ok = False
                notes["basis"] = f"basis_hash mismatch ({rec.basis_hash} != {query.basis_hash})"
            else:
                notes["basis"] = "exact_hash"
        elif query.basis_name:
            if rec.basis_name.lower() != query.basis_name.lower():
                basis_ok = False
                notes["basis"] = f"basis_name mismatch ({rec.basis_name} != {query.basis_name})"
            else:
                notes["basis"] = "exact_name"
        if not basis_ok:
            if query.basis_mismatch == "error":
                continue
            basis_projection_needed = True
            exact = False
            score += 5.0
            warns.append(
                f"Basis mismatch for '{rec.entry_id}' ({rec.basis_name!r} -> {query.basis_name or query.basis_hash!r}); "
                "SVD S-projection will be applied (basis_mismatch='project')."
            )

        # site_class axis
        if query.site_class is not None:
            sc_pen = _site_class_penalty(rec.site_class, query.site_class)
            if sc_pen > 0.0:
                if policy == "exact":
                    continue
                exact = False
                score += sc_pen
                warns.append(
                    f"Nearest site_class match: '{rec.site_class}' used for requested '{query.site_class}'."
                )
            notes["site_class"] = "exact" if sc_pen == 0.0 else f"{rec.site_class}->{query.site_class}"

        # facet axis
        if query.facet is not None:
            q_fac = str(query.facet).strip().lower()
            r_fac = str(rec.facet or "").strip().lower()
            if r_fac != q_fac:
                if policy == "exact":
                    continue
                exact = False
                score += 0.5
                warns.append(f"Facet mismatch: entry {rec.facet!r} vs requested {query.facet!r}.")
                notes["facet"] = f"{rec.facet}->{query.facet}"
            else:
                notes["facet"] = "exact"

        # crystal_structure axis
        if query.crystal_structure is not None:
            q_cs = str(query.crystal_structure).strip().lower()
            r_cs = str(rec.crystal_structure or "").strip().lower()
            if r_cs != q_cs:
                if policy == "exact":
                    continue
                exact = False
                score += 0.5
                warns.append(
                    f"Crystal structure mismatch: entry {rec.crystal_structure!r} vs requested {query.crystal_structure!r}."
                )
                notes["crystal_structure"] = f"{rec.crystal_structure}->{query.crystal_structure}"
            else:
                notes["crystal_structure"] = "exact"

        # r_nn_bohr axis
        if query.r_nn_bohr is not None and rec.r_nn_bohr is not None:
            dr = abs(float(rec.r_nn_bohr) - float(query.r_nn_bohr))
            if dr > query.r_nn_tol_bohr:
                if policy == "exact":
                    continue
                exact = False
                score += dr / 0.1
                warns.append(
                    f"r_nn mismatch: entry {rec.r_nn_bohr:.4f} Bohr vs requested {query.r_nn_bohr:.4f} Bohr (dr={dr:.4f})."
                )
                notes["r_nn_bohr"] = f"dr={dr:.4f}"
            else:
                notes["r_nn_bohr"] = "exact"

        # coordination_number axis
        if query.coordination_number is not None and rec.coordination_number is not None:
            dcn = abs(int(rec.coordination_number) - int(query.coordination_number))
            if dcn != 0:
                if policy == "exact":
                    continue
                exact = False
                score += 0.25 * dcn
                warns.append(
                    f"Coordination mismatch: entry CN={rec.coordination_number} vs requested CN={query.coordination_number}."
                )
                notes["coordination_number"] = f"{rec.coordination_number}->{query.coordination_number}"
            else:
                notes["coordination_number"] = "exact"

        # Spin axis (Stage 2 R5: spin_tol & emergent_polarized mode)
        eff_spin_mode = query.spin_mode or ("exact" if query.net_spin is not None else "any")
        r_s = float(rec.net_spin)
        if eff_spin_mode == "closed_shell":
            cs_tol = max(float(query.spin_tol), 1.0e-3)
            if abs(r_s) <= cs_tol:
                notes["spin"] = "closed_shell"
            else:
                if policy == "exact":
                    continue
                exact = False
                score += 2.0 + abs(r_s)
                warns.append(f"Spin mismatch: entry net_spin={r_s:+.3f} is polarized (requested closed_shell).")
                notes["spin"] = f"{r_s:+.2f}->closed_shell"
        elif eff_spin_mode == "emergent_polarized":
            if abs(r_s) <= 1.0e-3:
                if policy == "exact":
                    continue
                exact = False
                score += 2.0
                warns.append(f"Spin mismatch: entry net_spin={r_s:+.3f} is closed-shell (requested emergent_polarized).")
                notes["spin"] = "closed_shell->emergent_polarized"
            else:
                if query.net_spin is not None:
                    q_s = float(query.net_spin)
                    if r_s * q_s < -1.0e-6 and query.allow_spin_flip:
                        spin_flip_needed = True
                        notes["spin"] = "emergent_polarized_spin_flip"
                        score += 1.0e-4
                    else:
                        notes["spin"] = "emergent_polarized"
                    score += 1.0e-3 * abs(abs(r_s) - abs(q_s))
                else:
                    notes["spin"] = "emergent_polarized"
        elif eff_spin_mode == "exact" and query.net_spin is not None:
            q_s = float(query.net_spin)
            s_tol = max(float(query.spin_tol), 1.0e-12)
            if abs(r_s - q_s) <= s_tol:
                if abs(r_s - q_s) <= 1.0e-3:
                    notes["spin"] = "exact"
                else:
                    notes["spin"] = f"within_tol(ds={abs(r_s - q_s):.3f})"
                    score += 1.0e-3 * abs(r_s - q_s)
            elif query.allow_spin_flip and abs(r_s + q_s) <= s_tol and abs(r_s) > 1.0e-3:
                spin_flip_needed = True
                notes["spin"] = "spin_flip"
                score += 1.0e-4 + (1.0e-3 * abs(r_s + q_s) if abs(r_s + q_s) > 1.0e-3 else 0.0)
            else:
                if policy == "exact":
                    continue
                exact = False
                score += 2.0 + abs(abs(r_s) - abs(q_s))
                warns.append(f"Spin mismatch: entry net_spin={r_s:+.3f} vs requested {q_s:+.3f}.")
                notes["spin"] = f"{r_s:+.2f}->{q_s:+.2f}"
        elif query.net_spin is not None and query.allow_spin_flip:
            q_s = float(query.net_spin)
            if r_s * q_s < -1.0e-6:
                spin_flip_needed = True
                notes["spin"] = "spin_flip_any"

        # Backend / method soft penalty (or exact when requested)
        if query.integral_backend is not None and rec.integral_backend:
            if rec.integral_backend.lower() != query.integral_backend.lower():
                if policy == "exact" and not basis_projection_needed:
                    continue
                exact = False
                score += 1.0
                warns.append(
                    f"Integral backend mismatch: entry {rec.integral_backend!r} vs requested {query.integral_backend!r}."
                )
                notes["integral_backend"] = f"{rec.integral_backend}->{query.integral_backend}"
            else:
                notes["integral_backend"] = "exact"
        if query.method is not None and rec.method:
            if rec.method.lower() != query.method.lower():
                exact = False
                score += 1.0
                warns.append(f"Method mismatch: entry {rec.method!r} vs requested {query.method!r}.")
                notes["method"] = f"{rec.method}->{query.method}"
            else:
                notes["method"] = "exact"

        # Deterministic tie-break bonuses
        tie_bonus = 0.0
        if query.local_geometry_hash and rec.local_geometry_hash == query.local_geometry_hash:
            tie_bonus -= 0.05
            notes["local_geometry_hash"] = "exact"
        if rec.storage_tier in ("local", "cloud", "memory"):
            tie_bonus -= 0.01
        elif rec.tier.lower() == "curated":
            tie_bonus -= 0.005

        final_score = score + tie_bonus
        candidates.append(
            MatchResult(
                record=rec,
                score=float(final_score),
                exact=bool(exact),
                spin_flip_needed=bool(spin_flip_needed),
                basis_projection_needed=bool(basis_projection_needed),
                warnings=warns,
                axis_notes=notes,
            )
        )

    candidates.sort(key=lambda mr: (mr.score, mr.record.entry_id))
    return candidates[: max(0, int(top_k))]


def _identity_if_close(R: np.ndarray, tol: float = 1.0e-10) -> bool:
    return float(np.linalg.norm(R - np.eye(3, dtype=float), ord="fro")) <= tol


def resolve_spectator_entry(
    library: SpectatorLibrary,
    ref_or_query: Union[str, Mapping[str, Any], MatchQuery],
    *,
    target_basis: Sequence[Any],
    target_center: Sequence[float],
    element: Optional[str] = None,
    basis_name: Optional[str] = None,
    spin_flip: bool = False,
    symmetry_matrix: Optional[Any] = None,
    role: str = "frozen",
    match_policy: Optional[str] = None,
    basis_mismatch: str = "error",
    local_frame: Optional[Mapping[str, Any]] = None,
    site_class: Optional[str] = None,
    crystal_structure: Optional[str] = None,
    facet: Optional[str] = None,
    coordination_number: Optional[int] = None,
    r_nn_bohr: Optional[float] = None,
    r_nn_tol_bohr: float = 0.02,
    net_spin: Optional[float] = None,
    spin_tol: float = 1.0e-3,
    spin_mode: Optional[str] = None,
    net_charge: Optional[float] = 0.0,
    local_geometry_hash: Optional[str] = None,
    integral_backend: Optional[str] = "sto_ng",
    sto_ng_primitives: Optional[int] = 6,
    method: Optional[str] = None,
    allow_experimental: bool = False,
    allow_spin_flip: bool = True,
    owner_subject: Optional[str] = DEFAULT_OWNER_SUBJECT,
    include_bundled: bool = True,
) -> Tuple[FrozenEnvironmentAtom, MatchResult, EmbeddedAtomState]:
    """Resolve a library URI, dict, or :class:`MatchQuery` into a ready-to-embed ``FrozenEnvironmentAtom``."""
    role_norm = _normalize_enum(role, VALID_LIBRARY_ROLES, "role")
    eff_basis_mismatch = _normalize_enum(
        basis_mismatch, VALID_LIBRARY_BASIS_MISMATCH, "basis_mismatch"
    )
    eff_match_policy = (
        _normalize_enum(match_policy, VALID_LIBRARY_MATCH_POLICIES, "match_policy")
        if match_policy is not None
        else None
    )

    tgt_b_hash: Optional[str] = None
    if target_basis:
        tgt_b_hash = compute_basis_hash(
            target_basis,
            integral_backend=str(integral_backend or "sto_ng"),
            sto_ng_primitives=int(sto_ng_primitives or 6),
        )

    if isinstance(ref_or_query, MatchQuery):
        mode = "match"
        entry_id: Optional[str] = None
        query = ref_or_query
        if query.basis_hash is None and tgt_b_hash is not None:
            query.basis_hash = tgt_b_hash
        eff_basis_mismatch = query.basis_mismatch
    else:
        parsed = parse_library_ref(ref_or_query)
        mode = parsed["mode"]
        entry_id = parsed["entry_id"]
        params = dict(parsed["params"])
        role_norm = params.get("role", role_norm)
        eff_basis_mismatch = params.get("basis_mismatch", eff_basis_mismatch)
        eff_match_policy = params.get("match_policy", eff_match_policy)
        dst_frame_use = params.get("local_frame", local_frame)
        local_frame = dst_frame_use
        q_elem = params.get("element", element)
        if mode == "match":
            if not q_elem:
                raise ValueError(
                    "Matching a spectator library query requires an element symbol."
                )
            query = MatchQuery(
                element=str(q_elem),
                site_class=params.get("site_class", site_class),
                crystal_structure=params.get("crystal_structure", crystal_structure),
                facet=params.get("facet", facet),
                coordination_number=params.get("coordination_number", coordination_number),
                r_nn_bohr=params.get("r_nn_bohr", r_nn_bohr),
                r_nn_tol_bohr=float(params.get("r_nn_tol_bohr", r_nn_tol_bohr)),
                basis_name=params.get("basis_name", basis_name),
                basis_hash=(params.get("basis_hash") or tgt_b_hash),
                integral_backend=params.get("integral_backend", integral_backend),
                sto_ng_primitives=params.get("sto_ng_primitives", sto_ng_primitives),
                method=params.get("method", method),
                net_spin=params.get("net_spin", net_spin),
                spin_tol=float(params.get("spin_tol", spin_tol)),
                spin_mode=params.get("spin_mode", spin_mode),
                net_charge=params.get("net_charge", net_charge),
                local_geometry_hash=params.get("local_geometry_hash", local_geometry_hash),
                role=role_norm,
                match_policy=eff_match_policy,
                basis_mismatch=eff_basis_mismatch,
                allow_experimental=bool(params.get("allow_experimental", allow_experimental)),
                allow_spin_flip=bool(params.get("allow_spin_flip", allow_spin_flip)),
                owner_subject=owner_subject,
                include_bundled=include_bundled,
            )
        else:
            query = None  # type: ignore[assignment]

    if mode == "id":
        assert entry_id is not None
        rec = library.get_record(
            entry_id, owner_subject=owner_subject, include_bundled=include_bundled
        )
        if rec is None:
            raise SpectatorLibraryMatchError(
                f"Spectator library entry '{entry_id}' not found."
            )
        if element is not None and rec.element.lower() != str(element).strip().lower():
            raise SpectatorLibraryMatchError(
                f"Spectator library entry '{entry_id}' is element '{rec.element}', "
                f"expected '{str(element).strip().capitalize()}'."
            )
        basis_differs = bool(tgt_b_hash and rec.basis_hash and rec.basis_hash != tgt_b_hash)
        if basis_differs and eff_basis_mismatch == "error":
            # Let load_entry produce the canonical R5 SpectatorInvalidationError
            entry_state, inv_rep = library.load_entry(
                entry_id,
                owner_subject=owner_subject,
                include_bundled=include_bundled,
                expected_basis_hash=tgt_b_hash,
                integral_backend=str(integral_backend or "sto_ng"),
                sto_ng_primitives=int(sto_ng_primitives or 6),
                role=role_norm,
                raise_on_invalid=True,
            )
        else:
            entry_state, inv_rep = library.load_entry(
                entry_id,
                owner_subject=owner_subject,
                include_bundled=include_bundled,
                expected_basis_hash=(None if basis_differs else tgt_b_hash),
                integral_backend=str(integral_backend or "sto_ng"),
                sto_ng_primitives=int(sto_ng_primitives or 6),
                role=role_norm,
                raise_on_invalid=True,
            )
        warns = list(inv_rep.stale_warnings)
        if basis_differs:
            warns.append(
                f"Basis mismatch for '{entry_id}' ({rec.basis_name!r} -> {basis_name or tgt_b_hash!r}); "
                "SVD S-projection will be applied (basis_mismatch='project')."
            )
        match_res = MatchResult(
            record=rec,
            score=0.0 if not basis_differs else 5.0,
            exact=not basis_differs,
            spin_flip_needed=False,
            basis_projection_needed=basis_differs,
            warnings=warns,
            axis_notes={"mode": "id"},
            invalidation=inv_rep,
        )
    else:
        assert query is not None
        hits = match_spectator_library(library, query, top_k=5)
        if not hits:
            raise SpectatorLibraryMatchError(
                f"No spectator library entry matched query element={query.element!r}, "
                f"site_class={query.site_class!r}, basis={query.basis_name or query.basis_hash!r}, "
                f"role={query.role!r}, policy={query.effective_match_policy!r}, "
                f"basis_mismatch={query.basis_mismatch!r}.",
                query=query,
            )
        match_res = hits[0]
        rec = match_res.record
        check_bh = None if match_res.basis_projection_needed else query.basis_hash
        entry_state, inv_rep = library.load_entry(
            rec.entry_id,
            owner_subject=(rec.owner_subject if rec.storage_tier != "bundled" else owner_subject),
            include_bundled=include_bundled,
            expected_basis_hash=check_bh,
            integral_backend=str(query.integral_backend or "sto_ng"),
            sto_ng_primitives=int(query.sto_ng_primitives or 6),
            role=query.role,
            raise_on_invalid=True,
        )
        match_res.invalidation = inv_rep
        match_res.warnings = list(match_res.warnings) + list(inv_rep.stale_warnings)

    # Load lossless source FrozenEnvironmentAtom in its stored basis
    src_dict = entry_state.to_dict()
    env_src = FrozenEnvironmentAtom.from_embedded_state_dict(
        src_dict,
        target_center,
        basis_name=entry_state.basis_name or rec.basis_name or None,
        basis_mismatch="error",
    )

    # Frame alignment + symmetry composition: R_total = R_sym @ R_frame
    prov = entry_state.provenance if isinstance(entry_state.provenance, Mapping) else {}
    site_blk = prov.get("site") if isinstance(prov.get("site"), Mapping) else {}
    src_frame = site_blk.get("local_frame") if isinstance(site_blk.get("local_frame"), Mapping) else None
    R_frame = compute_frame_alignment_matrix(src_frame, local_frame)
    R_sym = (
        validate_o3_matrix(symmetry_matrix)
        if symmetry_matrix is not None
        else np.eye(3, dtype=float)
    )
    R_total = validate_o3_matrix(R_sym @ R_frame)
    if not _identity_if_close(R_frame):
        match_res.frame_rotation_matrix = [[float(v) for v in row] for row in R_frame]

    eff_flip = bool(spin_flip) ^ bool(match_res.spin_flip_needed)
    tr_basis_policy = "project" if (match_res.basis_projection_needed or eff_basis_mismatch == "project") else "error"
    env_out, tr_diag = env_src.transfer_to_basis(
        target_basis,
        target_center,
        symmetry_matrix=R_total,
        spin_flip=eff_flip,
        basis_mismatch=tr_basis_policy,
        warn_zero_spin=False,
    )
    if tr_diag.get("basis_projection_used", False):
        match_res.basis_projection_needed = True
        min_ov = tr_diag.get("min_projection_overlap")
        if min_ov is not None:
            match_res.axis_notes["min_projection_overlap"] = f"{float(min_ov):.6f}"
    return env_out, match_res, entry_state
