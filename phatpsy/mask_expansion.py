"""Semi-Delocalized 1-Hop Orbital Domain Mask Expansion & Tail-Weight Diagnostics.

Implements Jack's Dec 10, 2026 rulings following the 1-hop SD-VB diagnostic (PR #81):
  1. ``mask_hops`` ∈ {0 (strict), 1 (1-hop bonded neighbors)}; defaults to ``1``
     for OO-MC-PDFT production runs (``mc_pdft_optimize_orbitals=True``) and ``0``
     (strict, bit-identical) everywhere else (bare VB, unrelaxed MC-PDFT/PT2, OO-PT2).
  2. Pairing restriction: ``mask_hops=1`` with OO-PT2 (``pt2_orbital_feedback=True``)
     is prohibited (raises ``ValueError`` / HTTP 400) because 1-hop expansion deepens
     non-variational PT2 overshoot.
  3. Tail reporting: gauge-invariant Lowdin neighbor-atom tail weights (mean/max
     valence and active) are computed and returned on every 1-hop run.
  4. Conjugated-pi delocalization flag: warns and flags output whenever
     ``mean_tail_weight_active > 0.15`` (locality budget threshold).

Zero PySCF imports.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

LOCALITY_BUDGET_ACTIVE_TAIL_WARN = 0.15

# Covalent radii in Bohr (Pyykko 2009) for bonded-neighbor adjacency
COV_RADII_BOHR: Dict[int, float] = {
    1: 0.60,
    3: 2.42,
    4: 1.81,
    5: 1.59,
    6: 1.44,
    7: 1.34,
    8: 1.25,
    9: 1.21,
    11: 2.93,
    12: 2.46,
    13: 2.29,
    14: 2.10,
    15: 2.02,
    16: 1.95,
    17: 1.87,
    26: 2.36,
    27: 2.32,
    28: 2.34,
    29: 2.49,
    46: 2.63,
    47: 2.74,
    78: 2.57,
    79: 2.57,
}


def resolve_effective_mask_hops(
    mask_hops: Optional[int],
    *,
    mc_pdft_optimize_orbitals: bool = False,
    pt2_orbital_feedback: bool = False,
) -> int:
    """Resolve effective ``mask_hops`` (0=strict, 1=1-hop) and enforce pairing rules.

    Parameters:
        mask_hops: Explicit user value (``0``, ``1``, or ``None`` for mode-based default).
        mc_pdft_optimize_orbitals: Whether OO-MC-PDFT orbital relaxation is enabled.
        pt2_orbital_feedback: Whether OO-PT2 iterative orbital feedback is enabled.

    Returns:
        Effective integer hop count (``0`` or ``1``).

    Raises:
        ValueError: If ``mask_hops`` is invalid or if ``mask_hops=1`` is paired with
            ``pt2_orbital_feedback=True``.
    """
    if mask_hops is None:
        eff = 1 if mc_pdft_optimize_orbitals else 0
    else:
        if isinstance(mask_hops, bool) or int(mask_hops) not in (0, 1):
            raise ValueError(
                f"ControlConfig.mask_hops must be 0 (strict), 1 (1-hop), or None (auto), got {mask_hops!r}"
            )
        eff = int(mask_hops)

    if eff == 1 and pt2_orbital_feedback:
        raise ValueError(
            "Mask-hops pairing conflict: mask_hops=1 cannot be combined with OO-PT2 "
            "(pt2_orbital_feedback=True) because 1-hop mask expansion deepens non-variational "
            "PT2 overshoot (see 1-hop SD-VB diagnostic PR #81). Use mask_hops=0 (strict) "
            "with pt2_max_ref_rise_ha=0.05 for OO-PT2."
        )
    return eff


def build_bonded_adjacency(
    atom_z: Sequence[int],
    atom_xyz_bohr: Sequence[Sequence[float]],
    strict_masks: Sequence[np.ndarray],
    atom_of: np.ndarray,
    *,
    bond_scale: float = 1.30,
) -> Dict[int, Set[int]]:
    """Build undirected 1-hop bonded-neighbor adjacency from strict masks and covalent radii."""
    n_at = len(atom_z)
    adj: Dict[int, Set[int]] = {i: set() for i in range(n_at)}

    for m in strict_masks:
        ats = sorted({int(atom_of[mu]) for mu in m})
        if 2 <= len(ats) <= 3:
            for i in ats:
                for j in ats:
                    if i != j:
                        adj[i].add(j)

    coords = np.asarray(atom_xyz_bohr, dtype=float)
    for i in range(n_at):
        ri = COV_RADII_BOHR.get(int(atom_z[i]), 1.50)
        for j in range(i + 1, n_at):
            rj = COV_RADII_BOHR.get(int(atom_z[j]), 1.50)
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist <= bond_scale * (ri + rj):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def identify_core_orbitals(
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    atom_of: np.ndarray,
    atom_z: Sequence[int],
    *,
    all_valence: bool = False,
    n_core_override: Optional[int] = None,
) -> List[bool]:
    """Identify strictly atomic 1s core orbitals (kept unexpanded in 1-hop mode)."""
    n_orb = len(strict_masks)
    if all_valence:
        return [False] * n_orb
    if n_core_override is not None:
        return [i < n_core_override for i in range(n_orb)]
    flags = [False] * n_orb
    core_needed: Dict[int, int] = {
        ia: (1 if 3 <= int(z) <= 10 else 0) for ia, z in enumerate(atom_z)
    }
    core_found: Dict[int, int] = {ia: 0 for ia in range(len(atom_z))}
    for p, (m, role) in enumerate(zip(strict_masks, roles)):
        if role != "inactive":
            continue
        ats = {int(atom_of[mu]) for mu in m}
        if len(ats) == 1:
            ia = next(iter(ats))
            if core_found[ia] < core_needed.get(ia, 0):
                flags[p] = True
                core_found[ia] += 1
    return flags


def expand_masks_by_hops(
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    atom_of: np.ndarray,
    adj: Dict[int, Set[int]],
    n_hops: int,
    *,
    is_core_flags: Sequence[bool],
    ao_symmetry_filter: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Expand valence orbital masks by ``n_hops`` bonded neighbors; keep cores atomic."""
    if n_hops <= 0:
        return [np.asarray(m, dtype=int).copy() for m in strict_masks]

    expanded: List[np.ndarray] = []
    for p, m in enumerate(strict_masks):
        m_arr = np.asarray(m, dtype=int)
        if is_core_flags[p]:
            expanded.append(m_arr.copy())
            continue
        atoms_cur: Set[int] = {int(atom_of[mu]) for mu in m_arr}
        for _ in range(n_hops):
            nxt = set(atoms_cur)
            for a in atoms_cur:
                nxt.update(adj.get(a, set()))
            atoms_cur = nxt
        atom_mask = np.isin(atom_of, sorted(atoms_cur))
        if ao_symmetry_filter is not None:
            is_pi_orb = bool(np.all(ao_symmetry_filter[m_arr]))
            if is_pi_orb:
                idx = np.where(atom_mask & ao_symmetry_filter)[0]
            else:
                idx = np.where(atom_mask & (~ao_symmetry_filter))[0]
        else:
            idx = np.where(atom_mask)[0]
        idx_union = np.unique(np.concatenate([m_arr, idx])).astype(int)
        expanded.append(idx_union)
    return expanded


def compute_lowdin_tail_weights(
    S: np.ndarray,
    orbitals: Sequence[np.ndarray],
    strict_masks: Sequence[np.ndarray],
    roles: Sequence[str],
    is_core_flags: Sequence[bool],
    *,
    mask_hops: int = 1,
    active_warn_threshold: float = LOCALITY_BUDGET_ACTIVE_TAIL_WARN,
) -> Dict[str, Any]:
    """Compute gauge-invariant Lowdin neighbor-atom tail weights outside strict masks.

    Flags ``conjugated_pi_delocalization_warning=True`` whenever
    ``mean_tail_weight_active > active_warn_threshold`` (default ``0.15``).
    """
    w, v = np.linalg.eigh(0.5 * (S + S.T))
    s_half = v @ np.diag(np.sqrt(np.maximum(w, 1.0e-14))) @ v.T

    val_tails: List[float] = []
    act_tails: List[float] = []
    for p, (c, m_strict) in enumerate(zip(orbitals, strict_masks)):
        c_arr = np.asarray(c, dtype=float)
        nrm = math.sqrt(max(float(c_arr @ S @ c_arr), 1.0e-30))
        c_unit = c_arr / nrm
        low = s_half @ c_unit
        w_ao = low * low
        w_strict = float(np.sum(w_ao[np.asarray(m_strict, dtype=int)]))
        w_tail = max(0.0, min(1.0, 1.0 - w_strict))
        if not is_core_flags[p]:
            val_tails.append(w_tail)
            if roles[p] == "active":
                act_tails.append(w_tail)

    mean_val = float(np.mean(val_tails)) if val_tails else 0.0
    max_val = float(np.max(val_tails)) if val_tails else 0.0
    mean_act = float(np.mean(act_tails)) if act_tails else 0.0
    max_act = float(np.max(act_tails)) if act_tails else 0.0
    warn_flag = bool(mean_act > float(active_warn_threshold))
    warn_msg: Optional[str] = (
        f"Active-orbital mean neighbor-atom tail weight ({mean_act:.3f}) exceeds the "
        f"{float(active_warn_threshold):.2f} locality budget (typical of conjugated pi "
        "delocalization; see docs/development/sd-vb-1hop-diagnostic.md)."
        if warn_flag
        else None
    )

    return {
        "mask_hops": int(mask_hops),
        "mean_tail_weight_valence": mean_val,
        "max_tail_weight_valence": max_val,
        "mean_tail_weight_active": mean_act,
        "max_tail_weight_active": max_act,
        "locality_budget_threshold": float(active_warn_threshold),
        "conjugated_pi_delocalization_warning": warn_flag,
        "warning_message": warn_msg,
    }
