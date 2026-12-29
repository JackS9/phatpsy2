"""Spectator-atom library foundation: lossless v2 state format, provenance, and admission gates.

Implements Stage 1 of the approved spectator-atom library plan
(``docs/development/spectator-library-audit.md``, rulings R1, R2, and R3 Option A):

* **R1 (Lossless v2 entry format):** :func:`frozen_env_to_embedded_state` serializes
  spin-resolved ``(C_alpha, w_alpha, C_beta, w_beta)`` natural orbitals down to
  ``eig_threshold=1e-8`` in full float64 precision without ``occ_threshold=0.5``
  truncation or Cholesky coupling, alongside a Hungarian-paired ``orbitals`` list for
  backward compatibility with :meth:`phatpsy.state.EmbeddedAtomState.to_initial_orbitals`.
* **R2 (Site-class taxonomy & provenance schema):** Structured provenance carrying
  explicit ``site_class``, geometry/neighbor fingerprint (``local_geometry_hash``),
  canonical ``M_S >= 0`` spin metadata, ``basis_hash``, ``content_hash``, method and
  embedding settings, super-cycle convergence summary, ``code_version``, and
  :func:`phatpsy.provenance.build_where_ran`.
* **R3 (Convergence admission gates):** :func:`evaluate_admission_gates` enforces all
  11 physical and numerical admission checks (fixed-point residuals, inner orbital
  gradient, guard-stop rejection, basis-projection overlap, own-atom character,
  polarization-bleed guard, virial ratio, N-representability, electron conservation,
  and lossless round-trip density parity), with an explicit opt-in ``experimental``
  quarantine tier via ``allow_perturbed=True`` that never bypasses hard floors.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from phatpsy.embedding import FrozenEnvironmentAtom, one_center_ao_matrices
from phatpsy.provenance import build_where_ran, detect_blas_backend, get_build_commit
from phatpsy.showcase_dataset import GUARD_STOP_REASONS
from phatpsy.state import EmbeddedAtomState
from phatpsy.super_cycle import _COVALENT_RADII_BOHR, _metric_sqrt_inv_sqrt

SPECTATOR_LIBRARY_SCHEMA_VERSION: str = "2.0"
PHYSICS_COMPAT_VERSION: int = 1
ANGULAR_CONVENTION: str = "condon_shortley_real_sto"
VALID_SITE_CLASSES: Tuple[str, ...] = (
    "bulk",
    "surface",
    "subsurface",
    "step_edge",
    "defect",
    "molecular_fragment",
)
VALID_ADMISSION_TIERS: Tuple[str, ...] = (
    "curated",
    "standard",
    "experimental",
)

_DEFAULT_ENGINE_VERSION = "2.0.0"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _get_engine_version() -> str:
    try:
        from phatpsy import __version__

        return str(__version__)
    except Exception:
        return _DEFAULT_ENGINE_VERSION


def _canon_basis_functions(basis_functions: Sequence[Any]) -> List[Dict[str, Any]]:
    """Build a canonical 1-based list of unique ``(n, l, zeta)`` dicts."""
    bfs: List[Dict[str, Any]] = []
    for f in basis_functions:
        if isinstance(f, Mapping):
            nq, lq, zq = int(f["n"]), int(f["l"]), float(f["zeta"])
        else:
            nq, lq, zq = int(f.n), int(f.l), float(f.zeta)
        if not any(
            bf["n"] == nq and bf["l"] == lq and abs(float(bf["zeta"]) - zq) < 1.0e-8
            for bf in bfs
        ):
            bfs.append({"n": nq, "l": lq, "zeta": zq})
    return bfs


def compute_basis_hash(
    basis_functions: Sequence[Any],
    *,
    integral_backend: str = "sto_ng",
    sto_ng_primitives: int = 6,
) -> str:
    """Compute a deterministic SHA-256 hash identifying a one-center basis & integral backend."""
    canonical_bfs = sorted(
        (
            int(f["n"]) if isinstance(f, Mapping) else int(f.n),
            int(f["l"]) if isinstance(f, Mapping) else int(f.l),
            round(float(f["zeta"]) if isinstance(f, Mapping) else float(f.zeta), 8),
        )
        for f in _canon_basis_functions(basis_functions)
    )
    payload = {
        "basis_functions": canonical_bfs,
        "integral_backend": str(integral_backend).strip().lower(),
        "sto_ng_primitives": (
            int(sto_ng_primitives)
            if str(integral_backend).strip().lower() == "sto_ng"
            else None
        ),
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def compute_content_hash(
    element: str,
    atomic_number: int,
    basis_functions: Sequence[Mapping[str, Any]],
    spin_channels: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    """Compute an immutable content address for a lossless v2 spectator electronic state."""
    payload = {
        "element": str(element).strip().capitalize(),
        "atomic_number": int(atomic_number),
        "basis_functions": [
            {"n": int(bf["n"]), "l": int(bf["l"]), "zeta": round(float(bf["zeta"]), 12)}
            for bf in basis_functions
        ],
        "spin_channels": {
            ch: [
                {
                    "index": int(orb["index"]),
                    "occ": round(float(orb["occ"]), 12),
                    "coefficients": [
                        [int(c[0]), int(c[1]), round(float(c[2]), 12)]
                        for c in orb.get("coefficients", [])
                    ],
                }
                for orb in (spin_channels.get(ch) or [])
            ]
            for ch in ("alpha", "beta")
        },
    }
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]
    return f"sha256:{digest}"


def compute_local_geometry_hash(
    deck: Any,
    atom_id: str,
    *,
    site_class: str,
    facet: Optional[str] = None,
    shell_cutoff_bohr: float = 10.0,
) -> Tuple[str, Dict[str, Any]]:
    """Compute a translation-, rotation-, and permutation-invariant local geometry hash.

    Returns ``(hash_str, summary_dict)`` containing ``coordination_number``,
    ``r_nn_bohr``, and the sorted neighbor shell list ``(Z_j, round(R_ij, 3))``.
    """
    if site_class not in VALID_SITE_CLASSES:
        raise ValueError(
            f"Invalid site_class {site_class!r}; expected one of {VALID_SITE_CLASSES}."
        )
    from phatpsy.schema import ATOMIC_NUMBERS

    if hasattr(deck, "ensure_atom_ids"):
        deck.ensure_atom_ids()
    atoms = [a for a in deck.geometry if not getattr(a, "virtual", False)]
    target = next((a for a in atoms if getattr(a, "id", None) == atom_id), None)
    if target is None:
        raise ValueError(f"Atom '{atom_id}' not found in deck geometry.")

    el_t = str(target.element).strip().capitalize()
    r_t = float(_COVALENT_RADII_BOHR.get(el_t, 2.0))
    xt = np.asarray(target.xyz, dtype=float)

    shell_entries: List[Tuple[int, float]] = []
    coord_num = 0
    r_nn: Optional[float] = None
    for other in atoms:
        if other is target:
            continue
        el_o = str(other.element).strip().capitalize()
        z_o = int(ATOMIC_NUMBERS[el_o])
        r_o = float(_COVALENT_RADII_BOHR.get(el_o, 2.0))
        xo = np.asarray(other.xyz, dtype=float)
        dist = float(np.linalg.norm(xo - xt))
        if dist <= 1.0e-6:
            continue
        if dist <= 1.30 * (r_t + r_o):
            coord_num += 1
        if r_nn is None or dist < r_nn:
            r_nn = dist
        if dist <= float(shell_cutoff_bohr):
            shell_entries.append((z_o, round(dist, 3)))

    shell_entries.sort(key=lambda pair: (pair[1], pair[0]))
    facet_norm = str(facet).strip() if facet is not None and str(facet).strip() else None
    descriptor = {
        "element": el_t,
        "z_nuc": int(ATOMIC_NUMBERS[el_t]),
        "site_class": str(site_class),
        "facet": facet_norm,
        "coordination_number": int(coord_num),
        "shell_cutoff_bohr": round(float(shell_cutoff_bohr), 3),
        "neighbors": shell_entries,
    }
    digest = hashlib.sha256(_canonical_json(descriptor).encode("utf-8")).hexdigest()[:16]
    summary: Dict[str, Any] = {
        "site_class": str(site_class),
        "facet": facet_norm,
        "coordination_number": int(coord_num),
        "r_nn_bohr": (round(float(r_nn), 6) if r_nn is not None else None),
        "shell_cutoff_bohr": float(shell_cutoff_bohr),
        "n_neighbors_in_shell": len(shell_entries),
    }
    return f"sha256:{digest}", summary


def compute_atom_one_center_dipole(
    env: FrozenEnvironmentAtom,
    *,
    S_1c: Optional[np.ndarray] = None,
) -> List[float]:
    """Compute the exact one-center atomic electronic dipole ``-Tr[(D_a + D_b) r_local]`` (a.u.).

    Evaluated with origin at ``env.center`` (so nuclear contribution vanishes identically)
    using :func:`phatpsy.vb_driver._ao_dipole_matrices`. Works identically for single-active
    and multi-active clusters (fixing the zero-dipole placeholder for ``len(active_atoms) > 1``).
    """
    from phatpsy.embedding import _weighted_orth_density
    from phatpsy.vb_driver import _ao_dipole_matrices

    if not env.basis:
        return [0.0, 0.0, 0.0]

    if S_1c is not None:
        S_sym = 0.5 * (np.asarray(S_1c, dtype=float) + np.asarray(S_1c, dtype=float).T)
        C_a, w_a, C_b, w_b = env.spin_channels()
        D_a, _ = _weighted_orth_density(S_sym, C_a, w_a)
        D_b, _ = _weighted_orth_density(S_sym, C_b, w_b)
    else:
        D_a, D_b = env.spin_densities()
    D_tot = D_a + D_b
    origin = (float(env.center[0]), float(env.center[1]), float(env.center[2]))
    Dx, Dy, Dz = _ao_dipole_matrices(env.basis, origin=origin)
    return [
        float(-np.sum(D_tot * Dx)),
        float(-np.sum(D_tot * Dy)),
        float(-np.sum(D_tot * Dz)),
    ]


def _build_ao_to_radial_map(
    basis: Sequence[Any],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]]]:
    bfs: List[Dict[str, Any]] = []
    ao_to_isto_ml: List[Tuple[int, int]] = []
    for f in basis:
        nq, lq, mq, zq = int(f.n), int(f.l), int(f.m), float(f.zeta)
        found: Optional[int] = None
        for idx, bf in enumerate(bfs, start=1):
            if bf["n"] == nq and bf["l"] == lq and abs(float(bf["zeta"]) - zq) < 1.0e-8:
                found = idx
                break
        if found is None:
            bfs.append({"n": nq, "l": lq, "zeta": zq})
            found = len(bfs)
        ao_to_isto_ml.append((found, mq))
    return bfs, ao_to_isto_ml


def _spin_densities_for_metric(
    env: FrozenEnvironmentAtom,
    S_1c: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from phatpsy.embedding import _weighted_orth_density

    if S_1c is not None:
        S_sym = 0.5 * (np.asarray(S_1c, dtype=float) + np.asarray(S_1c, dtype=float).T)
        C_a, w_a, C_b, w_b = env.spin_channels()
        D_a, _ = _weighted_orth_density(S_sym, C_a, w_a)
        D_b, _ = _weighted_orth_density(S_sym, C_b, w_b)
        return S_sym, D_a, D_b
    S_EE, _, _, _ = one_center_ao_matrices(env.basis, env.z_nuc)
    S_sym = 0.5 * (S_EE + S_EE.T)
    D_a, D_b = env.spin_densities()
    return S_sym, D_a, D_b


def frozen_env_to_embedded_state(
    env: FrozenEnvironmentAtom,
    *,
    element: str,
    basis_name: str,
    atom_id: Optional[str] = None,
    site_class: Optional[str] = None,
    canonicalize_spin: bool = False,
    eig_threshold: float = 1.0e-8,
    provenance: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    S_1c: Optional[np.ndarray] = None,
    fixed: bool = False,
    virtual: bool = False,
    coeff_zero_tol: float = 1.0e-14,
) -> EmbeddedAtomState:
    """Serialize a :class:`FrozenEnvironmentAtom` into a lossless v2 :class:`EmbeddedAtomState`.

    Preserves full float64 spin-resolved natural orbitals and fractional occupations
    down to ``eig_threshold`` inside ``spin_channels = {"alpha": [...], "beta": [...]}``
    and also emits a Hungarian-paired 4-element ``orbitals`` list for compatibility with
    :meth:`EmbeddedAtomState.to_initial_orbitals` and heritage/visualizer consumers.
    """
    from scipy.optimize import linear_sum_assignment

    if site_class is not None and site_class not in VALID_SITE_CLASSES:
        raise ValueError(
            f"Invalid site_class {site_class!r}; expected one of {VALID_SITE_CLASSES}."
        )

    elem_norm = str(element).strip().capitalize()
    z_int = int(round(float(env.z_nuc)))

    work_env = env
    canonicalized_flip = False
    C_a_pre, w_a_pre, C_b_pre, w_b_pre = work_env.spin_channels()
    if canonicalize_spin and float(np.sum(w_a_pre)) < float(np.sum(w_b_pre)) - 1.0e-8:
        work_env = work_env.with_spin_flip(warn_zero_spin=False)
        canonicalized_flip = True

    C_a, w_a, C_b, w_b = work_env.spin_channels()
    keep_a = [k for k in range(int(C_a.shape[1])) if float(w_a[k]) > eig_threshold]
    keep_b = [k for k in range(int(C_b.shape[1])) if float(w_b[k]) > eig_threshold]
    C_a = C_a[:, keep_a] if keep_a else np.zeros((len(work_env.basis), 0), dtype=float)
    w_a = w_a[keep_a] if keep_a else np.zeros(0, dtype=float)
    C_b = C_b[:, keep_b] if keep_b else np.zeros((len(work_env.basis), 0), dtype=float)
    w_b = w_b[keep_b] if keep_b else np.zeros(0, dtype=float)

    bfs, ao_to_isto_ml = _build_ao_to_radial_map(work_env.basis)

    def _pack_channel(C_ch: np.ndarray, w_ch: np.ndarray) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for k in range(int(C_ch.shape[1])):
            coeffs = [
                [int(isto), int(ml), float(C_ch[i, k])]
                for i, (isto, ml) in enumerate(ao_to_isto_ml)
                if abs(float(C_ch[i, k])) > coeff_zero_tol
            ]
            out.append(
                {
                    "index": k + 1,
                    "occ": float(w_ch[k]),
                    "coefficients": coeffs,
                }
            )
        return out

    spin_channels_payload: Dict[str, List[Dict[str, Any]]] = {
        "alpha": _pack_channel(C_a, w_a),
        "beta": _pack_channel(C_b, w_b),
    }

    # Compatibility paired orbitals list (keeps only major occ >= 0.5 for full-rank Cholesky in legacy readers)
    if S_1c is not None:
        S_sym = 0.5 * (np.asarray(S_1c, dtype=float) + np.asarray(S_1c, dtype=float).T)
    else:
        S_EE, _, _, _ = one_center_ao_matrices(work_env.basis, work_env.z_nuc)
        S_sym = 0.5 * (S_EE + S_EE.T)

    maj_a = [k for k in range(int(C_a.shape[1])) if float(w_a[k]) >= 0.5]
    maj_b = [k for k in range(int(C_b.shape[1])) if float(w_b[k]) >= 0.5]
    paired_slots: List[Tuple[Optional[int], Optional[int]]] = []
    if maj_a and maj_b:
        C_ma = C_a[:, maj_a]
        C_mb = C_b[:, maj_b]
        ov_abs = np.abs(C_ma.T @ S_sym @ C_mb)
        row_ind, col_ind = linear_sum_assignment(-ov_abs)
        used_a: set[int] = set()
        used_b: set[int] = set()
        for ra, cb in zip(row_ind, col_ind):
            ia_idx = maj_a[int(ra)]
            ib_idx = maj_b[int(cb)]
            paired_slots.append((ia_idx, ib_idx))
            used_a.add(ia_idx)
            used_b.add(ib_idx)
        for ia_idx in maj_a:
            if ia_idx not in used_a:
                paired_slots.append((ia_idx, None))
        for ib_idx in maj_b:
            if ib_idx not in used_b:
                paired_slots.append((None, ib_idx))
    else:
        for ia_idx in maj_a:
            paired_slots.append((ia_idx, None))
        for ib_idx in maj_b:
            paired_slots.append((None, ib_idx))

    paired_orbitals: List[Dict[str, Any]] = []
    for orb_idx, (ia_idx, ib_idx) in enumerate(paired_slots, start=1):
        oa = float(w_a[ia_idx]) if ia_idx is not None else 0.0
        ob = float(w_b[ib_idx]) if ib_idx is not None else 0.0
        coeffs_4 = [
            [
                int(isto),
                int(ml),
                float(C_a[i, ia_idx]) if ia_idx is not None else 0.0,
                float(C_b[i, ib_idx]) if ib_idx is not None else 0.0,
            ]
            for i, (isto, ml) in enumerate(ao_to_isto_ml)
            if (ia_idx is not None and abs(float(C_a[i, ia_idx])) > coeff_zero_tol)
            or (ib_idx is not None and abs(float(C_b[i, ib_idx])) > coeff_zero_tol)
        ]
        paired_orbitals.append(
            {
                "orbital_index": orb_idx,
                "occ_alpha": oa,
                "occ_beta": ob,
                "coefficients": coeffs_4,
            }
        )

    n_alpha = float(np.sum(w_a))
    n_beta = float(np.sum(w_b))
    n_elec = n_alpha + n_beta
    net_charge = float(work_env.z_nuc) - n_elec
    net_spin = n_alpha - n_beta
    dipole = compute_atom_one_center_dipole(work_env, S_1c=S_sym)
    c_hash = compute_content_hash(elem_norm, z_int, bfs, spin_channels_payload)

    prov_out: Dict[str, Any] = dict(provenance) if provenance is not None else {}
    prov_out.setdefault("content_hash", c_hash)
    if canonicalize_spin:
        spin_blk = dict(prov_out.get("spin", {}))
        spin_blk["canonical_spin_sign"] = (
            "positive" if net_spin > 1.0e-8 else ("zero" if abs(net_spin) <= 1.0e-8 else "negative")
        )
        spin_blk["canonicalized_spin_flip"] = bool(canonicalized_flip)
        prov_out["spin"] = spin_blk

    return EmbeddedAtomState(
        atom_id=atom_id,
        element=elem_norm,
        atomic_number=z_int,
        xyz=[float(c) for c in work_env.center],
        nuclear_charge=float(work_env.z_nuc),
        electronic_charge=n_elec,
        net_charge=net_charge,
        alpha_spin=n_alpha,
        beta_spin=n_beta,
        net_spin=net_spin,
        basis_functions=bfs,
        orbitals=paired_orbitals,
        model_potential=None,
        dipole=dipole,
        fixed=bool(fixed),
        virtual=bool(virtual),
        schema_version=SPECTATOR_LIBRARY_SCHEMA_VERSION,
        artifact_role="spectator_library_entry",
        basis_name=str(basis_name),
        spin_channels=spin_channels_payload,
        site_class=site_class,
        provenance=prov_out,
        metadata=(dict(metadata) if metadata is not None else None),
    )


# ---------------------------------------------------------------------------
# Convergence Admission Gates (R3 Option A)
# ---------------------------------------------------------------------------


@dataclass
class AdmissionConfig:
    """Thresholds governing spectator-atom library admission (ruling R3 Option A)."""

    require_super_cycle: bool = True
    max_delta_e_ha: float = 1.0e-6
    max_delta_d_spec: float = 1.0e-5
    max_delta_p_b: float = 1.0e-5
    max_grad_norm: float = 1.0e-6
    hard_max_grad_norm: float = 1.0e-5
    allow_basis_projection: bool = False
    min_projection_overlap: float = 0.95
    hard_min_projection_overlap: float = 0.90
    min_own_atom_character: float = 0.95
    warn_own_atom_character: float = 0.98
    hard_min_own_atom_character: float = 0.85
    separate_diffuse_sp_locality: bool = True
    min_diffuse_sp_own_atom_character: float = 0.50
    hard_min_diffuse_sp_own_atom_character: float = 0.25
    max_virial_deviation: float = 0.05
    max_electron_error: float = 1.0e-3
    n_rep_tol: float = 1.0e-6
    max_reload_density_error: float = 1.0e-8
    allow_perturbed: bool = False


@dataclass
class AdmissionResult:
    """Structured outcome of evaluating all 11 spectator-library admission gates."""

    admitted: bool
    tier: str
    checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SpectatorAdmissionError(ValueError):
    """Raised when a candidate spectator state fails library admission gates."""

    def __init__(self, message: str, result: AdmissionResult) -> None:
        super().__init__(message)
        self.result = result


def _extract_env_from_state_or_arg(
    state: Mapping[str, Any],
    atom_id: str,
    *,
    env: Optional[FrozenEnvironmentAtom] = None,
    basis_name: Optional[str] = None,
) -> Tuple[FrozenEnvironmentAtom, str, str]:
    """Return ``(env, element, resolved_basis_name)`` for ``atom_id``."""
    embedded = state.get("embedded_atoms", {}) if hasattr(state, "get") else {}
    ea = embedded.get(atom_id) if isinstance(embedded, Mapping) else None

    if env is not None:
        elem = (
            str(ea.element).strip().capitalize()
            if ea is not None and getattr(ea, "element", "")
            else ""
        )
        if not elem:
            from phatpsy.schema import ATOMIC_NUMBERS

            inv = {v: k for k, v in ATOMIC_NUMBERS.items()}
            elem = inv.get(int(round(float(env.z_nuc))), "X")
        bname = basis_name or (getattr(ea, "basis_name", None) if ea is not None else None) or "SZ"
        return env, elem, str(bname)

    if ea is None:
        raise ValueError(
            f"Atom '{atom_id}' not found in state['embedded_atoms']; pass env= explicitly."
        )
    ea_dict = ea.to_dict() if hasattr(ea, "to_dict") else dict(ea)
    elem = str(ea_dict.get("element", "")).strip().capitalize()
    bname = basis_name or ea_dict.get("basis_name") or "SZ"
    if not ea_dict.get("spin_channels") and not ea_dict.get("orbitals"):
        raise ValueError(
            f"state['embedded_atoms']['{atom_id}'] has no orbital payload; "
            "pass env= explicitly or run a calculation that exports v2 EmbeddedAtomState."
        )
    center = tuple(float(v) for v in ea_dict.get("xyz", [0.0, 0.0, 0.0]))
    env_loaded = FrozenEnvironmentAtom.from_embedded_state_dict(
        ea_dict, center, basis_name=str(bname), basis_mismatch="error"
    )
    return env_loaded, elem, str(bname)


def evaluate_admission_gates(
    state: Mapping[str, Any],
    atom_id: str,
    *,
    deck: Optional[Any] = None,
    env: Optional[FrozenEnvironmentAtom] = None,
    basis_name: Optional[str] = None,
    config: Optional[AdmissionConfig] = None,
    expected_net_charge: float = 0.0,
) -> AdmissionResult:
    """Evaluate all 11 spectator-atom library admission gates on ``(state, atom_id)``.

    Hard rejections cannot be bypassed by ``allow_perturbed=True``. Soft perturbations
    (non-empty ``polarization_warnings``, ``own_atom_character`` in ``[0.85, 0.95)``,
    or opt-in basis projection with ``min_projection_overlap`` in ``[0.90, 0.95)``)
    quarantine the entry as ``tier="experimental"`` when ``allow_perturbed=True`` and
    reject it otherwise.
    """
    cfg = config if config is not None else AdmissionConfig()
    checks: Dict[str, Dict[str, Any]] = {}
    hard_reasons: List[str] = []
    soft_reasons: List[str] = []
    warnings_out: List[str] = []

    def _record(
        name: str,
        status: str,
        value: Any,
        threshold: Any,
        detail: str,
    ) -> None:
        checks[name] = {
            "status": status,
            "value": value,
            "threshold": threshold,
            "detail": detail,
        }
        if status == "fail_hard":
            hard_reasons.append(f"{name}: {detail}")
        elif status == "fail_soft":
            soft_reasons.append(f"{name}: {detail}")
        elif status == "warn":
            warnings_out.append(f"{name}: {detail}")

    sc = state.get("spectator_super_cycle") if hasattr(state, "get") else None
    sc_map: Mapping[str, Any] = sc if isinstance(sc, Mapping) else {}
    sc_mode = str(sc_map.get("mode", "not_applicable")) if sc_map else "not_applicable"
    sc_stop = str(sc_map.get("stop_reason", "not_applicable")) if sc_map else "not_applicable"
    sc_conv = bool(sc_map.get("converged", False)) if sc_map else False

    # 1. Super-cycle convergence
    if cfg.require_super_cycle:
        if sc_mode == "super_cycle" and sc_conv and sc_stop == "converged":
            _record("super_cycle_convergence", "pass", sc_stop, "converged", "Super-cycle converged cleanly.")
        else:
            _record(
                "super_cycle_convergence",
                "fail_hard",
                {"mode": sc_mode, "converged": sc_conv, "stop_reason": sc_stop},
                "mode='super_cycle', converged=True, stop_reason='converged'",
                f"Expected converged super-cycle, got mode={sc_mode!r}, converged={sc_conv}, stop_reason={sc_stop!r}.",
            )
    else:
        if sc_mode == "super_cycle" and (not sc_conv or sc_stop != "converged"):
            _record(
                "super_cycle_convergence",
                "fail_hard",
                sc_stop,
                "converged",
                f"Super-cycle ran but did not converge (stop_reason={sc_stop!r}).",
            )
        else:
            _record(
                "super_cycle_convergence",
                "pass",
                sc_stop,
                "optional (require_super_cycle=False)",
                f"Non-super-cycle admission allowed (mode={sc_mode!r}).",
            )

    # 2. Fixed-point density residual delta_d_spec
    if cfg.require_super_cycle or sc_mode == "super_cycle":
        dd = sc_map.get("final_delta_d_spec")
        if dd is None or not math.isfinite(float(dd)):
            _record(
                "delta_d_spec",
                "fail_hard",
                dd,
                cfg.max_delta_d_spec,
                f"Missing or non-finite final_delta_d_spec ({dd!r}).",
            )
        elif float(dd) <= cfg.max_delta_d_spec:
            _record("delta_d_spec", "pass", float(dd), cfg.max_delta_d_spec, "1-RDM fixed-point residual converged.")
        else:
            _record(
                "delta_d_spec",
                "fail_hard",
                float(dd),
                cfg.max_delta_d_spec,
                f"final_delta_d_spec={float(dd):.3e} > {cfg.max_delta_d_spec:.1e}.",
            )
    else:
        _record("delta_d_spec", "skip", None, cfg.max_delta_d_spec, "Not applicable (no super-cycle).")

    # 3. Projector residual delta_p_b
    if cfg.require_super_cycle or sc_mode == "super_cycle":
        dp = sc_map.get("final_delta_p_b")
        if dp is None or not math.isfinite(float(dp)):
            _record(
                "delta_p_b",
                "fail_hard",
                dp,
                cfg.max_delta_p_b,
                f"Missing or non-finite final_delta_p_b ({dp!r}).",
            )
        elif float(dp) <= cfg.max_delta_p_b:
            _record("delta_p_b", "pass", float(dp), cfg.max_delta_p_b, "Projector residual converged.")
        else:
            _record(
                "delta_p_b",
                "fail_hard",
                float(dp),
                cfg.max_delta_p_b,
                f"final_delta_p_b={float(dp):.3e} > {cfg.max_delta_p_b:.1e}.",
            )
    else:
        _record("delta_p_b", "skip", None, cfg.max_delta_p_b, "Not applicable (no super-cycle).")

    # 4. Outer energy stability delta_e_ha
    if cfg.require_super_cycle or sc_mode == "super_cycle":
        de = sc_map.get("final_delta_e_ha")
        if de is None or not math.isfinite(float(de)):
            _record(
                "delta_e_ha",
                "fail_hard",
                de,
                cfg.max_delta_e_ha,
                f"Missing or non-finite final_delta_e_ha ({de!r}).",
            )
        elif float(de) <= cfg.max_delta_e_ha:
            _record("delta_e_ha", "pass", float(de), cfg.max_delta_e_ha, "Outer energy change converged.")
        else:
            _record(
                "delta_e_ha",
                "fail_hard",
                float(de),
                cfg.max_delta_e_ha,
                f"final_delta_e_ha={float(de):.3e} > {cfg.max_delta_e_ha:.1e} Ha.",
            )
    else:
        _record("delta_e_ha", "skip", None, cfg.max_delta_e_ha, "Not applicable (no super-cycle).")

    # 5. Inner orbital gradient & stop reason
    stop_reason_inner = str(state.get("stop_reason", ""))
    grad_norm_raw = state.get("optimization_grad_norm")
    sc_hist = sc_map.get("history") if isinstance(sc_map.get("history"), Sequence) else []
    last_inner_ok = True
    if sc_hist and isinstance(sc_hist[-1], Mapping) and "inner_converged" in sc_hist[-1]:
        last_inner_ok = bool(sc_hist[-1]["inner_converged"])

    if stop_reason_inner == "casci_no_opt":
        _record(
            "inner_orbital_gradient",
            "fail_hard",
            stop_reason_inner,
            f"grad_norm <= {cfg.max_grad_norm:.1e}",
            "Unoptimized CASCI run (stop_reason='casci_no_opt') cannot be admitted.",
        )
    elif stop_reason_inner in GUARD_STOP_REASONS:
        _record(
            "inner_orbital_gradient",
            "fail_hard",
            stop_reason_inner,
            "no guard stop",
            f"Guard-stopped run (stop_reason={stop_reason_inner!r}) cannot be admitted.",
        )
    elif not last_inner_ok:
        _record(
            "inner_orbital_gradient",
            "fail_hard",
            False,
            "inner_converged=True",
            "Final super-cycle inner solve did not converge.",
        )
    elif grad_norm_raw is None or not math.isfinite(float(grad_norm_raw)):
        _record(
            "inner_orbital_gradient",
            "fail_hard",
            grad_norm_raw,
            cfg.max_grad_norm,
            f"Missing or non-finite optimization_grad_norm ({grad_norm_raw!r}).",
        )
    else:
        gn = float(grad_norm_raw)
        if gn <= cfg.max_grad_norm:
            _record("inner_orbital_gradient", "pass", gn, cfg.max_grad_norm, "Inner orbital gradient converged.")
        elif gn <= cfg.hard_max_grad_norm:
            _record(
                "inner_orbital_gradient",
                "fail_soft",
                gn,
                cfg.max_grad_norm,
                f"optimization_grad_norm={gn:.3e} exceeds target {cfg.max_grad_norm:.1e} (<= hard {cfg.hard_max_grad_norm:.1e}).",
            )
        else:
            _record(
                "inner_orbital_gradient",
                "fail_hard",
                gn,
                cfg.hard_max_grad_norm,
                f"optimization_grad_norm={gn:.3e} > hard limit {cfg.hard_max_grad_norm:.1e}.",
            )

    # 6. Basis-projection integrity
    bp_used = bool(sc_map.get("basis_projection_used", False))
    min_ov = float(sc_map.get("min_projection_overlap", 1.0)) if sc_map else 1.0
    if not bp_used and min_ov >= cfg.min_projection_overlap:
        _record("basis_projection", "pass", min_ov, cfg.min_projection_overlap, "Matched basis (no projection).")
    elif min_ov < cfg.hard_min_projection_overlap:
        _record(
            "basis_projection",
            "fail_hard",
            min_ov,
            cfg.hard_min_projection_overlap,
            f"min_projection_overlap={min_ov:.4f} < hard floor {cfg.hard_min_projection_overlap:.2f}.",
        )
    elif not cfg.allow_basis_projection:
        _record(
            "basis_projection",
            "fail_hard",
            {"basis_projection_used": bp_used, "min_projection_overlap": min_ov},
            "basis_projection_used=False",
            f"Basis projection was used (min_projection_overlap={min_ov:.4f}) with allow_basis_projection=False.",
        )
    elif min_ov < cfg.min_projection_overlap:
        _record(
            "basis_projection",
            "fail_soft",
            min_ov,
            cfg.min_projection_overlap,
            f"min_projection_overlap={min_ov:.4f} in [{cfg.hard_min_projection_overlap:.2f}, {cfg.min_projection_overlap:.2f}).",
        )
    else:
        _record(
            "basis_projection",
            "warn",
            min_ov,
            cfg.min_projection_overlap,
            f"Basis projection used with acceptable overlap {min_ov:.4f}.",
        )

    # 7. Own-atom character (locality; shell-separated for 3d metals when available, R5)
    oac_map = state.get("own_atom_character")
    oac_vals = oac_map.get(atom_id) if isinstance(oac_map, Mapping) else None
    oac_shell_map = state.get("own_atom_character_by_shell")
    oac_shell = oac_shell_map.get(atom_id) if isinstance(oac_shell_map, Mapping) else None
    flat_min = (
        float(min(float(v) for v in oac_vals))
        if isinstance(oac_vals, Sequence) and len(oac_vals) > 0
        else None
    )
    use_shell_oac = False
    if (
        cfg.separate_diffuse_sp_locality
        and isinstance(oac_shell, Mapping)
        and isinstance(oac_shell.get("core_3d"), Sequence)
        and len(oac_shell.get("core_3d", ())) > 0
    ):
        if flat_min is None:
            use_shell_oac = True
        else:
            ref_min = oac_shell.get("all_min")
            if ref_min is None or abs(flat_min - float(ref_min)) <= 1.0e-4:
                use_shell_oac = True

    if use_shell_oac:
        assert isinstance(oac_shell, Mapping)
        core_3d_vals = [float(v) for v in oac_shell.get("core_3d", ())]
        diff_sp_vals = [float(v) for v in oac_shell.get("diffuse_sp", ())]
        min_3d = float(min(core_3d_vals))
        min_sp = float(min(diff_sp_vals)) if diff_sp_vals else None

        _rank = {"pass": 0, "warn": 1, "fail_soft": 2, "fail_hard": 3}
        parts: List[str] = []
        status = "pass"

        def _bump(new_st: str, msg: str) -> None:
            nonlocal status
            if _rank[new_st] > _rank[status]:
                status = new_st
            parts.append(msg)

        if min_3d < cfg.hard_min_own_atom_character:
            _bump("fail_hard", f"core_3d min={min_3d:.4f} < hard floor {cfg.hard_min_own_atom_character:.2f}")
        elif min_3d < cfg.min_own_atom_character:
            _bump("fail_soft", f"core_3d min={min_3d:.4f} < {cfg.min_own_atom_character:.2f}")
        elif min_3d < cfg.warn_own_atom_character:
            _bump("warn", f"core_3d min={min_3d:.4f} < ideal {cfg.warn_own_atom_character:.2f}")
        else:
            parts.append(f"core_3d min={min_3d:.4f} localized")

        if min_sp is not None:
            if min_sp < cfg.hard_min_diffuse_sp_own_atom_character:
                _bump(
                    "fail_hard",
                    f"diffuse_sp min={min_sp:.4f} < hard floor {cfg.hard_min_diffuse_sp_own_atom_character:.2f}",
                )
            elif min_sp < cfg.min_diffuse_sp_own_atom_character:
                _bump(
                    "fail_soft",
                    f"diffuse_sp min={min_sp:.4f} < {cfg.min_diffuse_sp_own_atom_character:.2f}",
                )
            elif min_sp < cfg.min_own_atom_character:
                _bump(
                    "warn",
                    f"diffuse_sp min={min_sp:.4f} hybridized (within metallic range [{cfg.min_diffuse_sp_own_atom_character:.2f}, {cfg.min_own_atom_character:.2f}))",
                )
            else:
                parts.append(f"diffuse_sp min={min_sp:.4f} localized")

        _record(
            "own_atom_character",
            status,
            {"core_3d_min": min_3d, "diffuse_sp_min": min_sp, "scheme": "shell_separated"},
            {"core_3d": cfg.min_own_atom_character, "diffuse_sp": cfg.min_diffuse_sp_own_atom_character},
            "; ".join(parts) + ".",
        )
    elif flat_min is not None:
        min_oac = flat_min
        if min_oac < cfg.hard_min_own_atom_character:
            _record(
                "own_atom_character",
                "fail_hard",
                min_oac,
                cfg.hard_min_own_atom_character,
                f"min(own_atom_character)={min_oac:.4f} < hard floor {cfg.hard_min_own_atom_character:.2f} (delocalized/bonded).",
            )
        elif min_oac < cfg.min_own_atom_character:
            _record(
                "own_atom_character",
                "fail_soft",
                min_oac,
                cfg.min_own_atom_character,
                f"min(own_atom_character)={min_oac:.4f} < {cfg.min_own_atom_character:.2f}.",
            )
        elif min_oac < cfg.warn_own_atom_character:
            _record(
                "own_atom_character",
                "warn",
                min_oac,
                cfg.warn_own_atom_character,
                f"min(own_atom_character)={min_oac:.4f} below ideal {cfg.warn_own_atom_character:.2f}.",
            )
        else:
            _record("own_atom_character", "pass", min_oac, cfg.min_own_atom_character, "Strictly localized one-center orbitals.")
    else:
        _record("own_atom_character", "skip", None, cfg.min_own_atom_character, "Not reported on state.")

    # 8. Polarization-bleed guard (R11)
    pol_warnings = list(sc_map.get("polarization_warnings", []) or [])
    if not pol_warnings:
        _record("polarization_bleed", "pass", 0, 0, "No polarization-bleed warnings.")
    else:
        _record(
            "polarization_bleed",
            "fail_soft",
            len(pol_warnings),
            0,
            f"{len(pol_warnings)} polarization-bleed warning(s): {pol_warnings[0]}",
        )

    # 9. Virial sanity (AGENTS.md §1.2)
    fc_vir = state.get("full_cluster_virial_ratio")
    if fc_vir is None:
        _record("virial_ratio", "skip", None, f"2.0 +/- {cfg.max_virial_deviation}", "full_cluster_virial_ratio not present.")
    else:
        fv = float(fc_vir)
        dev = abs(fv - 2.0)
        if not math.isfinite(fv) or dev > cfg.max_virial_deviation:
            _record(
                "virial_ratio",
                "fail_hard",
                fv,
                f"2.0 +/- {cfg.max_virial_deviation}",
                f"full_cluster_virial_ratio={fv:.6f} deviates by {dev:.4f} > {cfg.max_virial_deviation:.2f}.",
            )
        else:
            _record("virial_ratio", "pass", fv, f"2.0 +/- {cfg.max_virial_deviation}", "Within virial theorem tolerance.")

    # 10 & 11. N-representability, electron conservation, and lossless reload parity
    try:
        env_obj, elem_sym, bname = _extract_env_from_state_or_arg(
            state, atom_id, env=env, basis_name=basis_name
        )
    except Exception as exc:
        _record("n_representability", "fail_hard", None, cfg.n_rep_tol, f"Cannot inspect atom state: {exc}")
        _record("electron_conservation", "fail_hard", None, cfg.max_electron_error, f"Cannot inspect atom state: {exc}")
        _record("reload_parity", "fail_hard", None, cfg.max_reload_density_error, f"Cannot inspect atom state: {exc}")
        env_obj = None
        elem_sym = ""
        bname = ""

    if env_obj is not None:
        S_EE, _, _, _ = one_center_ao_matrices(env_obj.basis, env_obj.z_nuc)
        S_EE = 0.5 * (S_EE + S_EE.T)
        S_half, _ = _metric_sqrt_inv_sqrt(S_EE)
        D_a, D_b = env_obj.spin_densities()

        finite_ok = bool(np.all(np.isfinite(D_a)) and np.all(np.isfinite(D_b)))
        min_ev = 0.0
        max_ev = 0.0
        if finite_ok:
            evs: List[np.ndarray] = []
            for D_s in (D_a, D_b):
                if D_s.size > 0:
                    X_s = 0.5 * (S_half @ D_s @ S_half + (S_half @ D_s @ S_half).T)
                    evs.append(np.linalg.eigvalsh(X_s))
            if evs:
                all_ev = np.concatenate(evs)
                min_ev = float(np.min(all_ev))
                max_ev = float(np.max(all_ev))
        if not finite_ok or min_ev < -cfg.n_rep_tol or max_ev > 1.0 + cfg.n_rep_tol:
            _record(
                "n_representability",
                "fail_hard",
                {"min_eig": min_ev, "max_eig": max_ev, "finite": finite_ok},
                f"[-{cfg.n_rep_tol:.1e}, 1+{cfg.n_rep_tol:.1e}]",
                f"Pauli / N-representability violation: eigs in [{min_ev:.3e}, {max_ev:.6f}], finite={finite_ok}.",
            )
        else:
            _record(
                "n_representability",
                "pass",
                {"min_eig": min_ev, "max_eig": max_ev},
                f"[-{cfg.n_rep_tol:.1e}, 1+{cfg.n_rep_tol:.1e}]",
                "Spin densities satisfy Pauli bounds.",
            )

        n_a = float(np.sum(D_a * S_EE))
        n_b = float(np.sum(D_b * S_EE))
        n_tot = n_a + n_b
        target_e = float(env_obj.z_nuc) - float(expected_net_charge)
        e_err = abs(n_tot - target_e)
        if not math.isfinite(e_err) or e_err > cfg.max_electron_error:
            _record(
                "electron_conservation",
                "fail_hard",
                n_tot,
                f"{target_e:.4f} +/- {cfg.max_electron_error:.1e}",
                f"Electron count {n_tot:.6f} deviates from expected {target_e:.6f} by {e_err:.3e}.",
            )
        else:
            _record(
                "electron_conservation",
                "pass",
                n_tot,
                f"{target_e:.4f} +/- {cfg.max_electron_error:.1e}",
                f"Exact count (n_alpha={n_a:.6f}, n_beta={n_b:.6f}).",
            )

        # 11. Lossless round-trip reload parity (v2 JSON -> from_embedded_state_dict)
        try:
            eas_rt = frozen_env_to_embedded_state(
                env_obj,
                element=elem_sym,
                basis_name=bname,
                atom_id=atom_id,
            )
            payload_rt = json.loads(json.dumps(eas_rt.to_dict()))
            env_rt = FrozenEnvironmentAtom.from_embedded_state_dict(
                payload_rt, env_obj.center, basis_name=bname, basis_mismatch="error"
            )
            D_a_rt, D_b_rt = env_rt.spin_densities()
            err_a = float(np.linalg.norm(S_half @ (D_a_rt - D_a) @ S_half, ord="fro"))
            err_b = float(np.linalg.norm(S_half @ (D_b_rt - D_b) @ S_half, ord="fro"))
            max_err = max(err_a, err_b)
            if not math.isfinite(max_err) or max_err > cfg.max_reload_density_error:
                _record(
                    "reload_parity",
                    "fail_hard",
                    max_err,
                    cfg.max_reload_density_error,
                    f"Lossless v2 reload density drift {max_err:.3e} > {cfg.max_reload_density_error:.1e}.",
                )
            else:
                _record(
                    "reload_parity",
                    "pass",
                    max_err,
                    cfg.max_reload_density_error,
                    "Lossless v2 round-trip verified.",
                )
        except Exception as exc:
            _record(
                "reload_parity",
                "fail_hard",
                None,
                cfg.max_reload_density_error,
                f"Lossless v2 round-trip failed: {exc}",
            )

    if hard_reasons:
        return AdmissionResult(
            admitted=False,
            tier="rejected",
            checks=checks,
            reasons=hard_reasons + soft_reasons,
            warnings=warnings_out,
        )
    if soft_reasons:
        if cfg.allow_perturbed:
            return AdmissionResult(
                admitted=True,
                tier="experimental",
                checks=checks,
                reasons=[],
                warnings=warnings_out + [f"quarantined(experimental): {r}" for r in soft_reasons],
            )
        return AdmissionResult(
            admitted=False,
            tier="rejected",
            checks=checks,
            reasons=soft_reasons,
            warnings=warnings_out,
        )
    return AdmissionResult(
        admitted=True,
        tier="standard",
        checks=checks,
        reasons=[],
        warnings=warnings_out,
    )


def _summarize_vb_specs_for_atom(deck: Optional[Any], atom_id: str) -> Optional[Dict[str, int]]:
    if deck is None or not getattr(deck, "control", None):
        return None
    specs = getattr(deck.control, "vb_orbital_specs", None)
    if not specs:
        return None
    inact = 0
    act = 0
    for sp in specs:
        atoms = sp.get("atoms", []) if isinstance(sp, Mapping) else getattr(sp, "atoms", [])
        if atom_id in (atoms or []):
            role = str(sp.get("role", "") if isinstance(sp, Mapping) else getattr(sp, "role", "")).lower()
            if role == "inactive":
                inact += 1
            elif role == "active":
                act += 1
    return {"inactive_specs": inact, "active_specs": act}


def build_library_entry_from_state(
    state: Mapping[str, Any],
    atom_id: str,
    *,
    site_class: str,
    deck: Optional[Any] = None,
    env: Optional[FrozenEnvironmentAtom] = None,
    basis_name: Optional[str] = None,
    crystal_structure: Optional[str] = None,
    facet: Optional[str] = None,
    layer_index: Optional[int] = None,
    point_group: Optional[str] = None,
    local_frame: Optional[Dict[str, Any]] = None,
    source_job_id: Optional[str] = None,
    canonicalize_spin: bool = True,
    expected_net_charge: float = 0.0,
    admission_config: Optional[AdmissionConfig] = None,
    enforce_admission: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> EmbeddedAtomState:
    """Build a provenance-complete, admission-gated v2 :class:`EmbeddedAtomState` entry."""
    if site_class not in VALID_SITE_CLASSES:
        raise ValueError(
            f"Invalid site_class {site_class!r}; expected one of {VALID_SITE_CLASSES}."
        )

    eff_deck = deck if deck is not None else getattr(state, "deck", None)
    env_obj, elem_sym, resolved_basis = _extract_env_from_state_or_arg(
        state, atom_id, env=env, basis_name=basis_name
    )

    adm_result = evaluate_admission_gates(
        state,
        atom_id,
        deck=eff_deck,
        env=env_obj,
        basis_name=resolved_basis,
        config=admission_config,
        expected_net_charge=expected_net_charge,
    )
    if enforce_admission and not adm_result.admitted:
        joined = "; ".join(adm_result.reasons)
        raise SpectatorAdmissionError(
            f"Spectator library admission rejected for '{atom_id}' ({elem_sym}/{site_class}): {joined}",
            adm_result,
        )

    # Local geometry hash & coordination descriptors
    local_geom_hash: Optional[str] = None
    geom_summary: Dict[str, Any] = {
        "site_class": site_class,
        "facet": facet,
        "coordination_number": None,
        "r_nn_bohr": None,
    }
    if eff_deck is not None:
        try:
            local_geom_hash, geom_summary = compute_local_geometry_hash(
                eff_deck, atom_id, site_class=site_class, facet=facet
            )
        except Exception:
            local_geom_hash = None

    integral_backend = str(state.get("integral_backend", "sto_ng"))
    sto_ng_prim = int(state.get("sto_ng_primitives", 6)) if integral_backend == "sto_ng" else 0
    bfs_canon = _canon_basis_functions(env_obj.basis)
    b_hash = compute_basis_hash(
        bfs_canon,
        integral_backend=integral_backend,
        sto_ng_primitives=sto_ng_prim,
    )

    # Producing deck hash & atom-level metadata
    source_deck_hash: Optional[str] = None
    val_cfg: Optional[Any] = None
    val_cfgs: Optional[List[Any]] = None
    n_act_atoms: Optional[int] = None
    n_spec_atoms: Optional[int] = None
    if eff_deck is not None:
        try:
            from phatpsy.api.responses import compute_deck_hash

            source_deck_hash = compute_deck_hash(eff_deck)
        except Exception:
            source_deck_hash = None
        non_virt = [a for a in eff_deck.geometry if not getattr(a, "virtual", False)]
        n_act_atoms = sum(1 for a in non_virt if getattr(a, "is_active", True))
        n_spec_atoms = len(non_virt) - n_act_atoms
        src_atom = next((a for a in non_virt if getattr(a, "id", None) == atom_id), None)
        if src_atom is not None and getattr(src_atom, "valence_config", None):
            val_cfg = [
                v.to_dict() if hasattr(v, "to_dict") else v
                for v in src_atom.valence_config
            ]
        if src_atom is not None and getattr(src_atom, "valence_configs", None):
            val_cfgs = [
                v.to_dict() if hasattr(v, "to_dict") else v
                for v in src_atom.valence_configs
            ]

    sc_info = state.get("spectator_super_cycle")
    sc_map = dict(sc_info) if isinstance(sc_info, Mapping) else {}
    sc_summary = {
        "mode": sc_map.get("mode", "not_applicable"),
        "converged": bool(sc_map.get("converged", False)),
        "stop_reason": sc_map.get("stop_reason", "not_applicable"),
        "outer_cycles": int(sc_map.get("outer_cycles", 0)),
        "final_delta_e_ha": sc_map.get("final_delta_e_ha"),
        "final_delta_d_spec": sc_map.get("final_delta_d_spec"),
        "final_delta_p_b": sc_map.get("final_delta_p_b"),
        "basis_projection_used": bool(sc_map.get("basis_projection_used", False)),
        "min_projection_overlap": sc_map.get("min_projection_overlap", 1.0),
        "polarization_warnings": list(sc_map.get("polarization_warnings", []) or []),
        "neutrality_warnings": list(sc_map.get("neutrality_warnings", []) or []),
        "spectator_projector_mode": sc_map.get("spectator_projector_mode"),
        "inner_grad_norm": state.get("optimization_grad_norm"),
        "full_cluster_virial_ratio": state.get("full_cluster_virial_ratio"),
        "own_atom_character": (
            list(state["own_atom_character"][atom_id])
            if isinstance(state.get("own_atom_character"), Mapping)
            and atom_id in state["own_atom_character"]
            else None
        ),
        "own_atom_character_by_shell": (
            dict(state["own_atom_character_by_shell"][atom_id])
            if isinstance(state.get("own_atom_character_by_shell"), Mapping)
            and atom_id in state["own_atom_character_by_shell"]
            else None
        ),
        "atom_dipole_au": compute_atom_one_center_dipole(env_obj),
        "history": list(sc_map.get("history", []) or []),
    }

    n_a_raw, n_b_raw, _ = env_obj.electron_counts()
    net_s_raw = n_a_raw - n_b_raw
    spin_ordering = "closed_shell" if abs(net_s_raw) <= 1.0e-6 else "polarized"
    spin_prov: Dict[str, Any] = {
        "n_alpha": float(n_a_raw),
        "n_beta": float(n_b_raw),
        "net_spin": float(net_s_raw),
        "spin_ordering": spin_ordering,
        "spin_density_norm": float(env_obj.spin_density_norm()),
        "is_fractional_spin": bool(abs(net_s_raw - round(net_s_raw)) > 1.0e-3),
    }
    ssm = state.get("shell_spin_moments")
    if isinstance(ssm, Mapping):
        pa_ssm = ssm.get("per_atom")
        if isinstance(pa_ssm, Mapping) and atom_id in pa_ssm and isinstance(pa_ssm[atom_id], Mapping):
            am = pa_ssm[atom_id]
            spin_prov["mu_3d_spin"] = float(am.get("mu_3d_spin", 0.0))
            spin_prov["mu_cond_spin"] = float(am.get("mu_cond_spin", 0.0))
            spin_prov["mu_orbital"] = float(am.get("mu_orbital", 0.0))
            if "mu_total" in am:
                spin_prov["mu_total"] = float(am["mu_total"])
            spin_prov["orbital_moment_model"] = ssm.get("orbital_moment_model", "absent_no_soc")
            spin_prov["partitioning_scheme"] = ssm.get("partitioning_scheme", "core_projected_valence_lowdin")
            spin_prov["total_moment_gate_status"] = ssm.get("total_moment_gate_status", "blocked_on_soc")
            if isinstance(ssm.get("benchmark_gate"), Mapping):
                spin_prov["benchmark_gate"] = dict(ssm["benchmark_gate"])

    vcw_prov: Optional[Dict[str, Any]] = None
    vcw = state.get("valence_config_weights")
    if isinstance(vcw, Mapping):
        pa_vcw = vcw.get("per_atom")
        if isinstance(pa_vcw, Mapping) and atom_id in pa_vcw and isinstance(pa_vcw[atom_id], Mapping):
            aw = pa_vcw[atom_id]
            dw = dict(aw.get("d_weights") or {})
            vcw_prov = {
                "weight_definition": vcw.get("weight_definition", "orthonormal_lowdin_ci_weights"),
                "provenance_note": vcw.get(
                    "provenance_note",
                    "orthonormal_lowdin_ci_weights; Jo & Sawatzky d8/d9/d10 weights are model-derived diagnostics, not measured targets",
                ),
                "d_weights": dw,
                "ds_weights": dict(aw.get("ds_weights") or {}),
                "w_d8": float(dw.get("d8", 0.0)),
                "w_d9": float(dw.get("d9", 0.0)),
                "w_d10": float(dw.get("d10", 0.0)),
                "mean_d_occ": float(aw.get("mean_d_occ", 0.0)),
                "mean_s_occ": float(aw.get("mean_s_occ", 0.0)),
            }

    ctrl = getattr(eff_deck, "control", None) if eff_deck is not None else None
    where_ran = (
        dict(state["where_ran"])
        if isinstance(state.get("where_ran"), Mapping)
        else build_where_ran()
    )

    elec_prov: Dict[str, Any] = {
        "valence_config": val_cfg,
        "vb_orbital_specs_summary": _summarize_vb_specs_for_atom(eff_deck, atom_id),
        "domain_mode": state.get("domain_mode"),
        "mask_hops": state.get("mask_hops", 0),
        "vb_nelec_act": state.get("vb_nelec_act"),
        "active_natural_occupations": state.get("active_natural_occupations"),
    }
    if val_cfgs is not None:
        elec_prov["valence_configs"] = val_cfgs
    if state.get("vb_ci_mode") is not None:
        elec_prov["vb_ci_mode"] = str(state.get("vb_ci_mode"))
    if isinstance(state.get("entangled_bath"), Mapping):
        elec_prov["entangled_bath"] = dict(state["entangled_bath"])
    if vcw_prov is not None:
        elec_prov["valence_config_weights"] = vcw_prov

    method_prov: Dict[str, Any] = {
        "method": state.get("method"),
        "vb_wavefunction": state.get("vb_wavefunction"),
        "mc_pdft_functional": (getattr(ctrl, "mc_pdft_functional", None) if ctrl else None),
        "pt2_method": (getattr(ctrl, "pt2_method", None) if ctrl else None),
        "variational_status": sc_map.get("variational_status"),
    }
    soc_mode_prov = str(getattr(ctrl, "soc_mode", "none") or "none").strip().lower() if ctrl else "none"
    if soc_mode_prov != "none":
        method_prov["soc_mode"] = soc_mode_prov

    provenance: Dict[str, Any] = {
        "site": {
            "site_class": site_class,
            "crystal_structure": crystal_structure,
            "facet": facet,
            "layer_index": layer_index,
            "coordination_number": geom_summary.get("coordination_number"),
            "r_nn_bohr": geom_summary.get("r_nn_bohr"),
            "local_frame": local_frame,
            "local_geometry_hash": local_geom_hash,
        },
        "spin": spin_prov,
        "electronic_structure": elec_prov,
        "basis": {
            "basis_name": resolved_basis,
            "basis_hash": b_hash,
            "n_ao": len(env_obj.basis),
            "integral_backend": integral_backend,
            "sto_ng_primitives": (sto_ng_prim if integral_backend == "sto_ng" else None),
            "core_embedding": state.get("core_embedding"),
            "environment_embedding": state.get("environment_embedding"),
        },
        "method": method_prov,
        "symmetry": {
            "point_group": point_group,
            "local_frame": local_frame,
            "angular_convention": ANGULAR_CONVENTION,
        },
        "producing_run": {
            "source_deck_hash": source_deck_hash,
            "source_atom_id": atom_id,
            "source_job_id": source_job_id,
            "n_active_atoms": n_act_atoms,
            "n_spectator_atoms": n_spec_atoms,
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "super_cycle": sc_summary,
        "code_version": {
            "schema_version": SPECTATOR_LIBRARY_SCHEMA_VERSION,
            "physics_compat_version": PHYSICS_COMPAT_VERSION,
            "engine_version": _get_engine_version(),
            "build_commit": get_build_commit(),
        },
        "where_ran": where_ran,
        "admission": adm_result.to_dict(),
    }

    entry = frozen_env_to_embedded_state(
        env_obj,
        element=elem_sym,
        basis_name=resolved_basis,
        atom_id=atom_id,
        site_class=site_class,
        canonicalize_spin=canonicalize_spin,
        provenance=provenance,
        metadata=metadata,
    )
    # Sync provenance.spin electron counts (and shell moments) if spin canonicalization flipped alpha <-> beta
    if entry.provenance and isinstance(entry.provenance.get("spin"), dict):
        sp_blk = entry.provenance["spin"]
        sp_blk["n_alpha"] = float(entry.alpha_spin)
        sp_blk["n_beta"] = float(entry.beta_spin)
        sp_blk["net_spin"] = float(entry.net_spin)
        if net_s_raw < -1.0e-8 and entry.net_spin > 1.0e-8:
            if "mu_3d_spin" in sp_blk:
                sp_blk["mu_3d_spin"] = -float(sp_blk["mu_3d_spin"])
            if "mu_cond_spin" in sp_blk:
                sp_blk["mu_cond_spin"] = -float(sp_blk["mu_cond_spin"])
    return entry


# ---------------------------------------------------------------------------
# Stage 2 (R5): Content Hashing, Versioning, Invalidation & deck_hash Closure
# ---------------------------------------------------------------------------


def compute_embedded_state_content_hash(state_or_dict: Any) -> str:
    """Compute a deterministic immutable content hash for v2, Stage 5 v1, or legacy states.

    * For lossless v2 payloads carrying ``spin_channels``, delegates to
      :func:`compute_content_hash` so the digest matches ``provenance["content_hash"]``
      identically.
    * For Stage 5 v1 or legacy heritage payloads carrying ``orbitals`` only, hashes
      canonical ``(element, atomic_number, basis_functions, orbitals)``.
    Never mutates the input object.
    """
    payload: Mapping[str, Any] = (
        state_or_dict.to_dict() if hasattr(state_or_dict, "to_dict") else state_or_dict
    )
    element = str(payload.get("element", "")).strip().capitalize()
    atomic_number = int(payload.get("atomic_number", 0))
    basis_functions = payload.get("basis_functions") or []
    spin_channels = payload.get("spin_channels")
    if isinstance(spin_channels, Mapping) and (
        "alpha" in spin_channels or "beta" in spin_channels
    ):
        return compute_content_hash(element, atomic_number, basis_functions, spin_channels)

    canon_orbs: List[Dict[str, Any]] = []
    for orb in payload.get("orbitals") or []:
        raw_coeffs = orb.get("coefficients") or []
        norm_coeffs: List[List[Any]] = []
        for c in raw_coeffs:
            if isinstance(c, Mapping):
                isto = int(c["isto"])
                ml = int(c["ml"])
                ca = round(float(c.get("coeff_alpha", 0.0)), 12)
                cb = round(float(c.get("coeff_beta", ca)), 12)
                norm_coeffs.append([isto, ml, ca, cb])
            elif len(c) == 3:
                ca = round(float(c[2]), 12)
                norm_coeffs.append([int(c[0]), int(c[1]), ca, ca])
            elif len(c) >= 4:
                norm_coeffs.append(
                    [int(c[0]), int(c[1]), round(float(c[2]), 12), round(float(c[3]), 12)]
                )
        canon_orbs.append(
            {
                "occ_alpha": round(float(orb.get("occ_alpha", 0.0)), 12),
                "occ_beta": round(float(orb.get("occ_beta", orb.get("occ_alpha", 0.0))), 12),
                "coefficients": norm_coeffs,
            }
        )
    digest_payload = {
        "element": element,
        "atomic_number": atomic_number,
        "basis_functions": [
            {"n": int(bf["n"]), "l": int(bf["l"]), "zeta": round(float(bf["zeta"]), 12)}
            for bf in basis_functions
        ],
        "orbitals": canon_orbs,
    }
    digest = hashlib.sha256(_canonical_json(digest_payload).encode("utf-8")).hexdigest()[:24]
    return f"sha256:{digest}"


@dataclass
class InvalidationReport:
    """Result of versioning, basis, integrity, and staleness checks on a library entry (R5)."""

    valid: bool
    hard_invalid: bool
    hard_reasons: List[str] = field(default_factory=list)
    stale_warnings: List[str] = field(default_factory=list)
    checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SpectatorInvalidationError(ValueError):
    """Raised when a spectator library entry fails hard invalidation checks (R5)."""

    def __init__(self, message: str, report: InvalidationReport) -> None:
        super().__init__(message)
        self.report = report


def _extract_validation_fields(entry_or_record: Any) -> Dict[str, Any]:
    """Normalize an ``EmbeddedAtomState``, raw dict, or ``SpectatorLibraryRecord`` for R5 checks."""
    # SpectatorLibraryRecord path (has storage_tier + content_hash attributes)
    if hasattr(entry_or_record, "storage_tier") and hasattr(entry_or_record, "content_hash"):
        return {
            "is_record": True,
            "raw": None,
            "schema_version": getattr(entry_or_record, "schema_version", None),
            "physics_compat_version": getattr(entry_or_record, "physics_compat_version", None),
            "basis_hash": getattr(entry_or_record, "basis_hash", None),
            "content_hash": getattr(entry_or_record, "content_hash", None),
            "build_commit": getattr(entry_or_record, "build_commit", None),
            "blas_backend": getattr(entry_or_record, "blas_backend", None),
            "has_orbitals": False,
        }

    raw: Mapping[str, Any] = (
        entry_or_record.to_dict() if hasattr(entry_or_record, "to_dict") else entry_or_record
    )
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
    code_ver = prov.get("code_version") if isinstance(prov.get("code_version"), Mapping) else {}
    basis_blk = prov.get("basis") if isinstance(prov.get("basis"), Mapping) else {}
    where_ran = prov.get("where_ran") if isinstance(prov.get("where_ran"), Mapping) else {}
    schema_v = raw.get("schema_version") or code_ver.get("schema_version")
    phys_v = code_ver.get("physics_compat_version", raw.get("physics_compat_version"))
    b_hash = basis_blk.get("basis_hash") or raw.get("basis_hash")
    c_hash = prov.get("content_hash") or raw.get("content_hash")
    build_commit = code_ver.get("build_commit") or raw.get("build_commit")
    blas_backend = where_ran.get("blas_backend") or raw.get("blas_backend")
    has_orbs = bool(raw.get("spin_channels") or raw.get("orbitals"))
    return {
        "is_record": False,
        "raw": raw,
        "schema_version": schema_v,
        "physics_compat_version": phys_v,
        "basis_hash": b_hash,
        "content_hash": c_hash,
        "build_commit": build_commit,
        "blas_backend": blas_backend,
        "has_orbitals": has_orbs,
    }


def _major_version(ver: Any) -> Optional[str]:
    if ver is None:
        return None
    s = str(ver).strip()
    if not s:
        return None
    return s.split(".", 1)[0]


def check_entry_validity(
    entry_or_record: Any,
    *,
    expected_basis_functions: Optional[Sequence[Any]] = None,
    expected_basis_hash: Optional[str] = None,
    integral_backend: str = "sto_ng",
    sto_ng_primitives: int = 6,
    current_physics_compat: int = PHYSICS_COMPAT_VERSION,
    current_build_commit: Optional[str] = None,
    current_blas_backend: Optional[str] = None,
    role: str = "frozen",
    verify_content_hash: bool = True,
    allow_legacy_schema: bool = False,
) -> InvalidationReport:
    """Validate a spectator library entry or index record against R5 invalidation rules.

    Hard invalidation (``valid=False, hard_invalid=True``):
      - ``schema_version`` major mismatch (must be ``"2"`` unless ``allow_legacy_schema=True``).
      - ``physics_compat_version`` mismatch against ``current_physics_compat``.
      - ``basis_hash`` mismatch against ``expected_basis_hash`` or ``expected_basis_functions``.
      - ``content_hash`` integrity mismatch (tampered/corrupted payload).

    Soft staleness warnings (``valid=True, stale_warnings=[...]``):
      - ``build_commit`` drift with identical ``physics_compat_version`` and ``basis_hash``.
      - Cross-BLAS provenance drift (e.g. ``accelerate`` vs ``openblas``).
    """
    info = _extract_validation_fields(entry_or_record)
    checks: Dict[str, Dict[str, Any]] = {}
    hard_reasons: List[str] = []
    stale_warnings: List[str] = []

    def _rec(name: str, status: str, value: Any, expected: Any, detail: str) -> None:
        checks[name] = {
            "status": status,
            "value": value,
            "expected": expected,
            "detail": detail,
        }
        if status == "fail_hard":
            hard_reasons.append(f"{name}: {detail}")
        elif status == "warn":
            stale_warnings.append(f"{name}: {detail}")

    # 1. schema_version major check
    sv = info["schema_version"]
    sv_major = _major_version(sv)
    target_major = _major_version(SPECTATOR_LIBRARY_SCHEMA_VERSION)
    if sv_major == target_major:
        _rec("schema_version", "pass", sv, f"{target_major}.x", "Compatible schema major version.")
    elif allow_legacy_schema and sv_major in (None, "1"):
        _rec(
            "schema_version",
            "warn",
            sv,
            f"{target_major}.x",
            f"Legacy schema_version={sv!r} accepted via allow_legacy_schema=True.",
        )
    else:
        _rec(
            "schema_version",
            "fail_hard",
            sv,
            f"{target_major}.x",
            f"Incompatible schema_version={sv!r}; expected major version {target_major!r}.",
        )

    # 2. physics_compat_version check
    pv = info["physics_compat_version"]
    if pv is None and allow_legacy_schema:
        _rec(
            "physics_compat_version",
            "warn",
            pv,
            int(current_physics_compat),
            "Missing physics_compat_version on legacy entry.",
        )
    elif pv is not None and not isinstance(pv, bool) and int(pv) == int(current_physics_compat):
        _rec(
            "physics_compat_version",
            "pass",
            int(pv),
            int(current_physics_compat),
            "Physics compatibility version matches.",
        )
    else:
        _rec(
            "physics_compat_version",
            "fail_hard",
            pv,
            int(current_physics_compat),
            f"physics_compat_version={pv!r} does not match current {int(current_physics_compat)}.",
        )

    # 3. basis_hash check
    exp_bh = expected_basis_hash
    if exp_bh is None and expected_basis_functions is not None:
        exp_bh = compute_basis_hash(
            expected_basis_functions,
            integral_backend=integral_backend,
            sto_ng_primitives=sto_ng_primitives,
        )
    if exp_bh is None:
        _rec("basis_hash", "skip", info["basis_hash"], None, "No expected basis specified.")
    else:
        actual_bh = info["basis_hash"]
        if actual_bh == exp_bh:
            _rec("basis_hash", "pass", actual_bh, exp_bh, "basis_hash matches exactly.")
        else:
            _rec(
                "basis_hash",
                "fail_hard",
                actual_bh,
                exp_bh,
                f"basis_hash mismatch: entry has {actual_bh!r}, expected {exp_bh!r}.",
            )

    # 4. content_hash integrity check
    if verify_content_hash and info["has_orbitals"] and info["content_hash"]:
        recomputed = compute_embedded_state_content_hash(info["raw"])
        stored = str(info["content_hash"])
        if recomputed == stored:
            _rec("content_hash", "pass", recomputed, stored, "Content hash verified.")
        else:
            _rec(
                "content_hash",
                "fail_hard",
                recomputed,
                stored,
                f"Content hash mismatch (possible tampering/corruption): recomputed {recomputed!r} != stored {stored!r}.",
            )
    else:
        _rec(
            "content_hash",
            "skip",
            info["content_hash"],
            None,
            "Content hash integrity check skipped.",
        )

    # 5. Soft staleness: build_commit drift
    entry_commit = str(info["build_commit"] or "").strip()
    cur_commit = str(
        current_build_commit if current_build_commit is not None else get_build_commit()
    ).strip()
    if (
        entry_commit
        and cur_commit
        and entry_commit.lower() != "unknown"
        and cur_commit.lower() != "unknown"
        and entry_commit != cur_commit
    ):
        if role == "cycle0":
            msg = (
                f"Entry produced at build_commit={entry_commit!r} (current {cur_commit!r}); "
                "allowed as cycle-0 seed because super-cycle relaxation will absorb drift."
            )
        else:
            msg = (
                f"Entry produced at build_commit={entry_commit!r} (current {cur_commit!r}); "
                "physics_compat_version and basis_hash match, but note provenance drift on frozen run."
            )
        _rec("build_commit", "warn", entry_commit, cur_commit, msg)
    else:
        _rec("build_commit", "pass", entry_commit or None, cur_commit or None, "Build commit matches or unknown.")

    # 6. Soft staleness: cross-BLAS provenance drift
    entry_blas = str(info["blas_backend"] or "").strip()
    cur_blas = str(
        current_blas_backend if current_blas_backend is not None else detect_blas_backend()
    ).strip()
    if (
        entry_blas
        and cur_blas
        and entry_blas.lower() != "unknown"
        and cur_blas.lower() != "unknown"
        and entry_blas.lower() != cur_blas.lower()
    ):
        _rec(
            "blas_backend",
            "warn",
            entry_blas,
            cur_blas,
            (
                f"Cross-BLAS provenance drift: entry produced on {entry_blas!r}, "
                f"current runtime is {cur_blas!r} (AGENTS.md §4.6)."
            ),
        )
    else:
        _rec("blas_backend", "pass", entry_blas or None, cur_blas or None, "BLAS backend matches or unknown.")

    hard_invalid = len(hard_reasons) > 0
    return InvalidationReport(
        valid=not hard_invalid,
        hard_invalid=hard_invalid,
        hard_reasons=hard_reasons,
        stale_warnings=stale_warnings,
        checks=checks,
    )


def canonical_deck_dict_for_hash(deck: Any) -> Dict[str, Any]:
    """Return canonical deck dict for hashing, closing the mutable ``embedded_state`` path alias hole (R5).

    When NO atom carries an ``embedded_state``, returns ``deck.to_dict()`` completely
    unmodified (preserving 100% ``deck_hash`` invariance for all existing canonical decks).
    When one or more atoms carry ``embedded_state``, attaches
    ``_resolved_embedded_state_hashes = {atom_id: content_hash}`` (sorted by atom ID)
    without mutating ``deck`` or ``AtomConfig.to_dict()``.
    """
    from phatpsy.spectator_library_match import is_library_ref

    d = deck.to_dict()
    resolved_hashes: Dict[str, str] = {}
    for idx, atom in enumerate(getattr(deck, "geometry", ()) or ()):
        emb = getattr(atom, "embedded_state", None)
        if emb is None or is_library_ref(emb):
            continue
        aid = getattr(atom, "id", None) or f"{getattr(atom, 'element', 'X')}{idx + 1}"
        resolved_hashes[str(aid)] = compute_embedded_state_content_hash(emb)
    if resolved_hashes:
        d["_resolved_embedded_state_hashes"] = dict(sorted(resolved_hashes.items()))
    return d
