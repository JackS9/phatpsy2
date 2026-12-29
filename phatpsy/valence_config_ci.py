"""Multi-``valence_config`` CI mixing, shell-resolved spin partitioning, and weight extraction.

Stage 1 foundation implementing rulings R1, R2, R3, R7, R9, and R12 of
``docs/development/valence-config-ci-audit.md``:

- :func:`compute_shell_resolved_spin_moments`: Core-projected valence Löwdin spin
  partitioning separating ``3d`` (``l = 2``) and conduction (valence ``l in {0, 1}``)
  spin moments with exact per-atom and cluster sum rules (``<= 1e-12 mu_B``).
  Explicitly reports ``orbital_moment_model="absent_no_soc"`` and
  ``total_moment_gate_status="blocked_on_soc"`` until Stage 3 QDPT-SOC.
- :func:`enumerate_restricted_determinants` / :func:`count_restricted_determinants`:
  Two-pass deterministic, spin-complete spatial-configuration generator enforcing
  per-atom ``ValenceConfigSpec`` manifolds, ``max_d_holes``, and
  ``max_charge_transfer``, checking the ``1,000,000``-determinant guardrail before
  any determinant array allocation.
- :func:`solve_restricted_ci` / :class:`RestrictedConfigCISolver`: Exact Slater-Condon
  Hamiltonian and spin-resolved 1-/2-RDM solver in an arbitrary restricted determinant
  subspace (supports both spin-symmetric ``h1`` and Level S1 spin-split ``(h1a, h1b)``),
  returning RDMs in PySCF ``fci.direct_uhf.make_rdm12s`` chemist's notation.
- :func:`extract_atomic_config_weights`: Orthonormal Löwdin local ``d^n`` and
  ``d^n s^m`` configuration weight decomposition with exact unit sum rule.
- :func:`build_multi_config_ni_vb_specs`: Full-valence ``Ni`` ``3d^5 + 4s^1`` active-space
  specification builder enabling ``d8 <-> d9 <-> d10`` mixing and active ``4s``
  hybridization.
"""

from __future__ import annotations

from collections import defaultdict
import itertools
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from phatpsy.schema import (
    ATOMIC_NUMBERS,
    AtomConfig,
    CalculationDeck,
    ValenceConfigSpec,
)

DEFAULT_MAX_RESTRICTED_DETERMINANTS: int = 1_000_000
_L_TO_SHELL: Dict[int, str] = {0: "s", 1: "p", 2: "d", 3: "f"}
_SHELL_ORDER: Tuple[str, ...] = ("s", "p", "d", "f")
_SHELL_CAPACITY: Dict[str, int] = {"s": 2, "p": 6, "d": 10, "f": 14}
_WEIGHT_PROVENANCE_NOTE = (
    "orthonormal_lowdin_ci_weights; Jo & Sawatzky d8/d9/d10 weights are "
    "model-derived diagnostics, not measured targets"
)


# ---------------------------------------------------------------------------
# Internal metric & bitwise helpers
# ---------------------------------------------------------------------------


def _sym_sqrt_and_core_projector(
    S_bare: np.ndarray,
    C_core_active: Optional[np.ndarray],
    eig_tol: float = 1.0e-12,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return ``(S^{1/2}, P_val)`` using symmetric ``eigh`` (no normal equations)."""
    S_sym = 0.5 * (np.asarray(S_bare, dtype=float) + np.asarray(S_bare, dtype=float).T)
    w, v = np.linalg.eigh(S_sym)
    keep = w > eig_tol
    if not np.any(keep):
        n = int(S_sym.shape[0])
        return np.zeros((n, n), dtype=float), None
    S_half = (v[:, keep] * np.sqrt(w[keep])[None, :]) @ v[:, keep].T
    S_half = 0.5 * (S_half + S_half.T)

    if C_core_active is None or C_core_active.size == 0 or C_core_active.shape[1] == 0:
        return S_half, None

    C_c = np.asarray(C_core_active, dtype=float)
    G = 0.5 * (C_c.T @ S_sym @ C_c + (C_c.T @ S_sym @ C_c).T)
    wc, vc = np.linalg.eigh(G)
    keep_c = wc > eig_tol
    if not np.any(keep_c):
        return S_half, None
    C_orth = C_c @ ((vc[:, keep_c] * (wc[keep_c] ** -0.5)[None, :]) @ vc[:, keep_c].T)
    D_core = C_orth @ C_orth.T
    P_val = np.eye(S_sym.shape[0], dtype=float) - D_core @ S_sym
    return S_half, P_val


def _single_exc_sign(state: int, p_ann: int, q_cre: int) -> float:
    """Return fermion sign of ``c^+_{q_cre} c_{p_ann} |state>`` (``p_ann != q_cre``)."""
    lo = p_ann if p_ann < q_cre else q_cre
    hi = q_cre if q_cre > p_ann else p_ann
    mask_between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    return -1.0 if ((state & mask_between).bit_count() & 1) else 1.0


def _double_exc_sign(state: int, q_ann: int, s_ann: int, p_cre: int, r_cre: int) -> float:
    """Return exact fermion sign of ``c^+_{p_cre} c^+_{r_cre} c_{s_ann} c_{q_ann} |state>``."""
    par = 0
    st = state
    par ^= (st & ((1 << q_ann) - 1)).bit_count()
    st ^= 1 << q_ann
    par ^= (st & ((1 << s_ann) - 1)).bit_count()
    st ^= 1 << s_ann
    par ^= (st & ((1 << r_cre) - 1)).bit_count()
    st ^= 1 << r_cre
    par ^= (st & ((1 << p_cre) - 1)).bit_count()
    return -1.0 if (par & 1) else 1.0


def _bit_positions(mask: int) -> Tuple[int, ...]:
    out: List[int] = []
    m = int(mask)
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return tuple(out)


def _canon_ci_sign(vec: np.ndarray) -> np.ndarray:
    """Deterministic sign canonicalization: largest-magnitude coefficient positive."""
    if vec.size == 0:
        return vec
    idx = int(np.argmax(np.abs(vec)))
    if vec[idx] < 0.0:
        return -vec
    return vec


# ---------------------------------------------------------------------------
# 1. Core-Projected Valence Löwdin Spin Partitioning (R7, R6)
# ---------------------------------------------------------------------------


def compute_shell_resolved_spin_moments(
    dm1_a: np.ndarray,
    dm1_b: np.ndarray,
    S_bare: np.ndarray,
    basis: Sequence[Any],
    atom_of: Sequence[int],
    atom_ids: Sequence[str],
    *,
    C_core_active: Optional[np.ndarray] = None,
    dm1_includes_core: bool = True,
    eig_tol: float = 1.0e-12,
) -> Dict[str, Any]:
    """Partition spin density into ``3d`` and conduction (valence ``s, p``) Löwdin moments.

    Projects onto the orthogonal complement of the frozen core subspace
    ``P_val = I - D_core S`` so ``4s`` orthogonalization tails cannot leak into
    ``1s/2s/3s`` core AO indices, while conserving the exact per-atom spin sum rule:

        mu_3d_spin + mu_cond_spin + mu_f_spin + mu_core_spin == mu_spin_total

    Orbital moment is strictly reported as ``0.0`` with
    ``orbital_moment_model = "absent_no_soc"`` and
    ``total_moment_gate_status = "blocked_on_soc"`` (AGENTS.md §1.6, ruling R6).
    """
    S = 0.5 * (np.asarray(S_bare, dtype=float) + np.asarray(S_bare, dtype=float).T)
    Da = 0.5 * (np.asarray(dm1_a, dtype=float) + np.asarray(dm1_a, dtype=float).T)
    Db = 0.5 * (np.asarray(dm1_b, dtype=float) + np.asarray(dm1_b, dtype=float).T)
    S_half, P_val = _sym_sqrt_and_core_projector(
        S, C_core_active if dm1_includes_core else None, eig_tol=eig_tol
    )

    if P_val is not None:
        Da_val = 0.5 * (P_val @ Da @ P_val.T + (P_val @ Da @ P_val.T).T)
        Db_val = 0.5 * (P_val @ Db @ P_val.T + (P_val @ Db @ P_val.T).T)
        Ds_core = (Da - Db) - (Da_val - Db_val)
    else:
        Da_val = Da
        Db_val = Db
        Ds_core = np.zeros_like(Da)

    Pa_val = S_half @ Da_val @ S_half
    Pb_val = S_half @ Db_val @ S_half
    Ps_val = Pa_val - Pb_val
    Ps_tot = S_half @ (Da - Db) @ S_half
    Ps_core = S_half @ Ds_core @ S_half

    diag_pa_val = np.diag(Pa_val)
    diag_pb_val = np.diag(Pb_val)
    diag_ps_val = np.diag(Ps_val)
    diag_ps_tot = np.diag(Ps_tot)
    diag_ps_core = np.diag(Ps_core)

    atom_arr = np.asarray(atom_of, dtype=int)
    l_arr = np.array([int(f.l) for f in basis], dtype=int)

    per_atom: Dict[str, Dict[str, float]] = {}
    max_res = 0.0
    tot_3d = 0.0
    tot_cond = 0.0
    tot_f = 0.0
    tot_core = 0.0
    tot_spin = 0.0

    for ia, aid in enumerate(atom_ids):
        mask_a = atom_arr == ia
        mask_d = mask_a & (l_arr == 2)
        mask_sp = mask_a & ((l_arr == 0) | (l_arr == 1))
        mask_f = mask_a & (l_arr >= 3)

        mu_3d = float(np.sum(diag_ps_val[mask_d])) if np.any(mask_d) else 0.0
        mu_cond = float(np.sum(diag_ps_val[mask_sp])) if np.any(mask_sp) else 0.0
        mu_f = float(np.sum(diag_ps_val[mask_f])) if np.any(mask_f) else 0.0
        mu_core = float(np.sum(diag_ps_core[mask_a])) if np.any(mask_a) else 0.0
        mu_spin_raw = float(np.sum(diag_ps_tot[mask_a])) if np.any(mask_a) else 0.0
        mu_spin_sum = mu_3d + mu_cond + mu_f + mu_core
        res = abs(mu_spin_sum - mu_spin_raw)
        max_res = max(max_res, res)

        n_3d_a = float(np.sum(diag_pa_val[mask_d])) if np.any(mask_d) else 0.0
        n_3d_b = float(np.sum(diag_pb_val[mask_d])) if np.any(mask_d) else 0.0
        n_sp_a = float(np.sum(diag_pa_val[mask_sp])) if np.any(mask_sp) else 0.0
        n_sp_b = float(np.sum(diag_pb_val[mask_sp])) if np.any(mask_sp) else 0.0
        n_f_tot = float(np.sum(diag_pa_val[mask_f] + diag_pb_val[mask_f])) if np.any(mask_f) else 0.0

        per_atom[str(aid)] = {
            "mu_3d_spin": mu_3d,
            "mu_cond_spin": mu_cond,
            "mu_f_spin": mu_f,
            "mu_core_spin": mu_core,
            "mu_spin_total": mu_spin_sum,
            "mu_orbital": 0.0,
            "mu_total": mu_spin_sum,
            "sum_rule_residual": res,
            "n_3d_alpha": n_3d_a,
            "n_3d_beta": n_3d_b,
            "n_3d_total": n_3d_a + n_3d_b,
            "n_cond_alpha": n_sp_a,
            "n_cond_beta": n_sp_b,
            "n_cond_total": n_sp_a + n_sp_b,
            "n_valence_total": n_3d_a + n_3d_b + n_sp_a + n_sp_b + n_f_tot,
        }
        tot_3d += mu_3d
        tot_cond += mu_cond
        tot_f += mu_f
        tot_core += mu_core
        tot_spin += mu_spin_sum

    n_atoms = max(len(atom_ids), 1)
    return {
        "partitioning_scheme": "core_projected_valence_lowdin",
        "orbital_moment_model": "absent_no_soc",
        "total_moment_gate_status": "blocked_on_soc",
        "per_atom": per_atom,
        "cluster_totals": {
            "mu_3d_spin": tot_3d,
            "mu_cond_spin": tot_cond,
            "mu_f_spin": tot_f,
            "mu_core_spin": tot_core,
            "mu_spin_total": tot_spin,
            "mu_orbital": 0.0,
            "mu_total": tot_spin,
        },
        "per_atom_mean": {
            "mu_3d_spin": tot_3d / n_atoms,
            "mu_cond_spin": tot_cond / n_atoms,
            "mu_f_spin": tot_f / n_atoms,
            "mu_core_spin": tot_core / n_atoms,
            "mu_spin_total": tot_spin / n_atoms,
            "mu_orbital": 0.0,
            "mu_total": tot_spin / n_atoms,
        },
        "max_sum_rule_residual": max_res,
    }


# ---------------------------------------------------------------------------
# 2. Orbital-to-Atom/Shell Tagging & Restricted Multi-Config Determinant Space
# ---------------------------------------------------------------------------


def infer_active_orbital_atom_shells(
    Ca: np.ndarray,
    S: np.ndarray,
    basis: Sequence[Any],
    atom_of: Sequence[int],
    n_atoms: int,
    *,
    Ci: Optional[np.ndarray] = None,
    eig_tol: float = 1.0e-12,
) -> Tuple[List[int], List[str], List[Dict[str, int]]]:
    """Tag each active orbital with its dominant ``(atom_idx, shell_letter)`` via Löwdin pops.

    Returns ``(orb_atom, orb_shell, inactive_shell_counts)`` where
    ``inactive_shell_counts[ia]`` counts doubly-occupied inactive electrons per shell
    on atom ``ia`` so local shell totals include both inactive and active electrons.
    """
    S_sym = 0.5 * (np.asarray(S, dtype=float) + np.asarray(S, dtype=float).T)
    w, v = np.linalg.eigh(S_sym)
    keep = w > eig_tol
    S_half = (v[:, keep] * np.sqrt(w[keep])[None, :]) @ v[:, keep].T
    atom_arr = np.asarray(atom_of, dtype=int)
    l_arr = np.array([int(f.l) for f in basis], dtype=int)

    def _tag_cols(C_mat: np.ndarray) -> Tuple[List[int], List[str]]:
        if C_mat is None or C_mat.size == 0 or C_mat.shape[1] == 0:
            return [], []
        Q = (S_half @ np.asarray(C_mat, dtype=float)) ** 2
        atoms_out: List[int] = []
        shells_out: List[str] = []
        for p in range(Q.shape[1]):
            col_q = Q[:, p]
            best_pair = (0, "s")
            best_val = -1.0
            for ia in range(n_atoms):
                m_a = atom_arr == ia
                if not np.any(m_a):
                    continue
                for l_val, s_lbl in _L_TO_SHELL.items():
                    m_al = m_a & (l_arr == l_val)
                    if not np.any(m_al):
                        continue
                    val = float(np.sum(col_q[m_al]))
                    if val > best_val:
                        best_val = val
                        best_pair = (ia, s_lbl)
            atoms_out.append(best_pair[0])
            shells_out.append(best_pair[1])
        return atoms_out, shells_out

    orb_atom, orb_shell = _tag_cols(Ca)
    inactive_shell_counts: List[Dict[str, int]] = [
        {s: 0 for s in _SHELL_ORDER} for _ in range(n_atoms)
    ]
    if Ci is not None and Ci.size > 0 and Ci.shape[1] > 0:
        in_atoms, in_shells = _tag_cols(Ci)
        for ia, sh in zip(in_atoms, in_shells):
            inactive_shell_counts[ia][sh] += 2
    return orb_atom, orb_shell, inactive_shell_counts


def _normalize_allowed_configs(
    configs: Optional[Sequence[Union[ValenceConfigSpec, Mapping[str, Any], str]]]
) -> Optional[List[Dict[str, int]]]:
    if not configs:
        return None
    out: List[Dict[str, int]] = []
    for item in configs:
        spec = ValenceConfigSpec.from_dict(item)
        if spec.shell_occupations:
            out.append(dict(spec.shell_occupations))
    return out if out else None


def _valid_atom_active_shell_tuples(
    atom_shell_orbs: Dict[str, List[int]],
    inact_counts: Dict[str, int],
    *,
    nominal_act_e: Optional[int],
    max_charge_transfer: Optional[int],
    max_d_holes: Optional[int],
    allowed_configs: Optional[List[Dict[str, int]]],
    is_3d_metal: bool,
) -> List[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    """Enumerate valid active shell-occupation tuples on one atom."""
    shells = [s for s in _SHELL_ORDER if atom_shell_orbs.get(s)]
    if not shells:
        return [((), ())]
    ranges = [range(0, 2 * len(atom_shell_orbs[s]) + 1) for s in shells]
    # Note: if allowed_configs specify a total electron count differing from nominal,
    # apply charge-transfer bound relative to nominal_act_e when provided.
    valid: List[Tuple[Tuple[str, ...], Tuple[int, ...]]] = []
    for combo in itertools.product(*ranges):
        n_act_tot = sum(combo)
        if nominal_act_e is not None and max_charge_transfer is not None:
            if abs(n_act_tot - nominal_act_e) > max_charge_transfer:
                continue
        sh_tot: Dict[str, int] = dict(inact_counts)
        for s_lbl, n_s in zip(shells, combo):
            sh_tot[s_lbl] = sh_tot.get(s_lbl, 0) + n_s
        if max_d_holes is not None and is_3d_metal:
            d_occ = sh_tot.get("d", 0)
            if (10 - d_occ) > max_d_holes:
                continue
        if allowed_configs is not None:
            # Allow any config in allowed_configs (or charge-transferred neighbor within max_charge_transfer
            # on total valence electrons if shells match the local hole range).
            if max_charge_transfer is None or max_charge_transfer == 0:
                matched = any(
                    all(sh_tot.get(sk, 0) == sv for sk, sv in cfg.items())
                    for cfg in allowed_configs
                )
            else:
                # Match on allowed local d-electron values (and s/p bounds if charge-conserving)
                allowed_d = {cfg["d"] for cfg in allowed_configs if "d" in cfg}
                matched = True
                if allowed_d:
                    # In neutral configs d^8/d^9/d^10, permit +/- max_charge_transfer on total
                    # while keeping d inside [min(allowed_d) - max_ct, max(allowed_d) + max_ct]
                    # unless max_d_holes further tightens the lower bound.
                    d_occ = sh_tot.get("d", 0)
                    d_lo = min(allowed_d)
                    d_hi = max(allowed_d)
                    if not (d_lo <= d_occ <= d_hi):
                        matched = False
                if matched and nominal_act_e is not None and abs(n_act_tot - nominal_act_e) == 0:
                    matched = any(
                        all(sh_tot.get(sk, 0) == sv for sk, sv in cfg.items())
                        for cfg in allowed_configs
                    )
            if not matched:
                continue
        valid.append((tuple(shells), combo))
    return valid


def _count_and_build_spatial_shell_combos(
    n_orbs: int, n_elec: int
) -> List[Tuple[Tuple[int, ...], int]]:
    """Return all ``(occ_tuple, n_singly)`` in ``{0,1,2}^n_orbs`` summing to ``n_elec``."""
    out: List[Tuple[Tuple[int, ...], int]] = []
    if n_elec < 0 or n_elec > 2 * n_orbs:
        return out
    for occ in itertools.product((0, 1, 2), repeat=n_orbs):
        if sum(occ) == n_elec:
            out.append((occ, sum(1 for v in occ if v == 1)))
    return out


def _enumerate_spatial_configs_two_pass(
    nact: int,
    nelec_act: Tuple[int, int],
    orb_atom: Sequence[int],
    orb_shell: Sequence[str],
    n_atoms: int,
    *,
    inactive_shell_counts: Optional[Sequence[Dict[str, int]]] = None,
    nominal_active_electrons: Optional[Sequence[int]] = None,
    max_charge_transfer: Optional[int] = 1,
    max_d_holes: Optional[int] = None,
    per_atom_allowed_configs: Optional[Sequence[Optional[Sequence[Any]]]] = None,
    is_3d_metal: Optional[Sequence[bool]] = None,
    enforce_spin_complete: bool = True,
    max_determinants: int = DEFAULT_MAX_RESTRICTED_DETERMINANTS,
    allow_large: bool = False,
    build_dets: bool = True,
) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
    """Two-pass spatial-configuration enumerator checking the determinant guardrail pre-allocation."""
    na, nb = int(nelec_act[0]), int(nelec_act[1])
    n_tot = na + nb
    s_diff = na - nb
    abs_diff = abs(s_diff)

    if len(orb_atom) != nact or len(orb_shell) != nact:
        raise ValueError(
            f"orb_atom/orb_shell length ({len(orb_atom)}, {len(orb_shell)}) must equal nact={nact}."
        )
    if not enforce_spin_complete:
        raise NotImplementedError(
            "Non-spin-complete determinant pruning is disabled by ruling R9 (Option A); "
            "keep enforce_spin_complete=True."
        )

    # Group active orbital indices by (atom, shell)
    atom_shell_orbs: List[Dict[str, List[int]]] = [
        {s: [] for s in _SHELL_ORDER} for _ in range(n_atoms)
    ]
    for p in range(nact):
        ia = int(orb_atom[p])
        sh = str(orb_shell[p]).strip().lower()
        atom_shell_orbs[ia].setdefault(sh, []).append(p)

    # Cache spatial combos per (n_orbs, n_e)
    combo_cache: Dict[Tuple[int, int], List[Tuple[Tuple[int, ...], int]]] = {}

    def _get_combos(no: int, ne: int) -> List[Tuple[Tuple[int, ...], int]]:
        key = (no, ne)
        if key not in combo_cache:
            combo_cache[key] = _count_and_build_spatial_shell_combos(no, ne)
        return combo_cache[key]

    # Build valid (shells, counts) per active atom
    per_atom_options: List[List[Tuple[Tuple[str, ...], Tuple[int, ...]]]] = []
    active_atom_list: List[int] = []
    for ia in range(n_atoms):
        has_any = any(atom_shell_orbs[ia].get(s) for s in _SHELL_ORDER)
        if not has_any:
            continue
        active_atom_list.append(ia)
        inact_c = (
            inactive_shell_counts[ia]
            if inactive_shell_counts is not None and ia < len(inactive_shell_counts)
            else {}
        )
        nom_e = (
            nominal_active_electrons[ia]
            if nominal_active_electrons is not None and ia < len(nominal_active_electrons)
            else None
        )
        allowed_raw = (
            per_atom_allowed_configs[ia]
            if per_atom_allowed_configs is not None and ia < len(per_atom_allowed_configs)
            else None
        )
        allowed_norm = _normalize_allowed_configs(allowed_raw)
        is_tm = (
            bool(is_3d_metal[ia])
            if is_3d_metal is not None and ia < len(is_3d_metal)
            else bool(atom_shell_orbs[ia].get("d"))
        )
        opts = _valid_atom_active_shell_tuples(
            atom_shell_orbs[ia],
            inact_c,
            nominal_act_e=nom_e,
            max_charge_transfer=max_charge_transfer,
            max_d_holes=max_d_holes,
            allowed_configs=allowed_norm,
            is_3d_metal=is_tm,
        )
        if not opts:
            raise ValueError(
                f"Restricted CI manifold on active atom index {ia} has zero feasible "
                "local shell occupations matching the requested valence_configs / bounds."
            )
        per_atom_options.append(opts)

    # Suffix min/max active electron bounds for exact pruning
    m_act_atoms = len(active_atom_list)
    min_rem = [0] * (m_act_atoms + 1)
    max_rem = [0] * (m_act_atoms + 1)
    for k in range(m_act_atoms - 1, -1, -1):
        es = [sum(cnts) for _, cnts in per_atom_options[k]]
        min_rem[k] = min_rem[k + 1] + min(es)
        max_rem[k] = max_rem[k + 1] + max(es)

    # Precompute for each atom option: map n_singly -> count of spatial configs
    atom_opt_singly_counts: List[List[Tuple[Tuple[str, ...], Tuple[int, ...], Dict[int, int]]]] = []
    for k, ia in enumerate(active_atom_list):
        enriched: List[Tuple[Tuple[str, ...], Tuple[int, ...], Dict[int, int]]] = []
        for shells, cnts in per_atom_options[k]:
            dist: Dict[int, int] = {0: 1}
            for s_lbl, n_s in zip(shells, cnts):
                no = len(atom_shell_orbs[ia][s_lbl])
                # Number of ways to place n_s electrons into no orbitals with k_1 singly occupied:
                # k_2 doubly, k_1 singly, k_0 empty -> k_1 + 2 k_2 = n_s, k_0 + k_1 + k_2 = no
                s_dist: Dict[int, int] = {}
                for k_1 in range(n_s % 2, min(n_s, no) + 1, 2):
                    k_2 = (n_s - k_1) // 2
                    k_0 = no - k_1 - k_2
                    if k_0 < 0:
                        continue
                    ways = math.comb(no, k_1) * math.comb(no - k_1, k_2)
                    s_dist[k_1] = s_dist.get(k_1, 0) + ways
                new_dist: Dict[int, int] = {}
                for a_s, a_w in dist.items():
                    for b_s, b_w in s_dist.items():
                        new_dist[a_s + b_s] = new_dist.get(a_s + b_s, 0) + a_w * b_w
                dist = new_dist
            enriched.append((shells, cnts, dist))
        atom_opt_singly_counts.append(enriched)

    # Pass 1: exact determinant count without allocating determinant arrays
    valid_global_opts: List[Tuple[int, ...]] = []
    total_dets = 0

    def _pass1(k: int, e_so_far: int, chosen: List[int], s_dist: Dict[int, int]) -> None:
        nonlocal total_dets
        if e_so_far + min_rem[k] > n_tot or e_so_far + max_rem[k] < n_tot:
            return
        if k == m_act_atoms:
            added = 0
            for n_singly, n_sp_cfgs in s_dist.items():
                if n_singly < abs_diff or ((n_singly - abs_diff) & 1):
                    continue
                n_a_singly = (n_singly + s_diff) // 2
                added += n_sp_cfgs * math.comb(n_singly, n_a_singly)
            if added > 0:
                total_dets += added
                valid_global_opts.append(tuple(chosen))
            return
        for opt_idx, (_, cnts, opt_dist) in enumerate(atom_opt_singly_counts[k]):
            e_next = e_so_far + sum(cnts)
            if e_next + min_rem[k + 1] > n_tot or e_next + max_rem[k + 1] < n_tot:
                continue
            new_dist: Dict[int, int] = {}
            for a_s, a_w in s_dist.items():
                for b_s, b_w in opt_dist.items():
                    new_dist[a_s + b_s] = new_dist.get(a_s + b_s, 0) + a_w * b_w
            chosen.append(opt_idx)
            _pass1(k + 1, e_next, chosen, new_dist)
            chosen.pop()

    _pass1(0, 0, [], {0: 1})

    if total_dets == 0:
        raise ValueError(
            f"Restricted CI manifold for nelec_act=({na}, {nb}) across {nact} active orbitals "
            "contains 0 feasible determinants."
        )
    if (not allow_large) and total_dets > int(max_determinants):
        raise ValueError(
            f"Restricted CI manifold for nelec_act=({na}, {nb}) in {nact} active orbitals "
            f"requires {total_dets:,} determinants, exceeding the safety guardrail of "
            f"{int(max_determinants):,} determinants. Tighten vb_ci_max_charge_transfer / "
            "vb_ci_max_d_holes / valence_configs or set allow_large_auto_cas=True."
        )
    if not build_dets:
        return int(total_dets), None, None

    # Pass 2: expand every retained spatial config into ALL valid spin determinants
    det_pairs: List[Tuple[int, int]] = []
    for g_opt in valid_global_opts:
        shell_groups: List[Tuple[List[int], List[Tuple[Tuple[int, ...], int]]]] = []
        for k, opt_idx in enumerate(g_opt):
            ia = active_atom_list[k]
            shells, cnts = per_atom_options[k][opt_idx]
            for s_lbl, n_s in zip(shells, cnts):
                orbs_s = atom_shell_orbs[ia][s_lbl]
                shell_groups.append((orbs_s, _get_combos(len(orbs_s), n_s)))

        n_groups = len(shell_groups)

        def _expand_group(
            g_idx: int, base_a: int, base_b: int, singly_orbs: List[int]
        ) -> None:
            if g_idx == n_groups:
                n_s = len(singly_orbs)
                if n_s < abs_diff or ((n_s - abs_diff) & 1):
                    return
                n_a_s = (n_s + s_diff) // 2
                singly_mask = 0
                for p in singly_orbs:
                    singly_mask |= 1 << p
                for a_picks in itertools.combinations(singly_orbs, n_a_s):
                    a_s_mask = 0
                    for p in a_picks:
                        a_s_mask |= 1 << p
                    b_s_mask = singly_mask ^ a_s_mask
                    det_pairs.append((base_a | a_s_mask, base_b | b_s_mask))
                return
            orbs_s, combos_s = shell_groups[g_idx]
            for occ_tup, _ in combos_s:
                da = base_a
                db = base_b
                added_s: List[int] = []
                for p, o_val in zip(orbs_s, occ_tup):
                    if o_val == 2:
                        bit = 1 << p
                        da |= bit
                        db |= bit
                    elif o_val == 1:
                        added_s.append(p)
                singly_orbs.extend(added_s)
                _expand_group(g_idx + 1, da, db, singly_orbs)
                if added_s:
                    del singly_orbs[-len(added_s):]

        _expand_group(0, 0, 0, [])

    det_pairs = sorted(set(det_pairs))
    if len(det_pairs) != total_dets:
        raise RuntimeError(
            f"Internal error in restricted determinant enumeration: pass-1 counted {total_dets}, "
            f"pass-2 built {len(det_pairs)}."
        )
    dets_a = np.fromiter((p[0] for p in det_pairs), dtype=np.int64, count=total_dets)
    dets_b = np.fromiter((p[1] for p in det_pairs), dtype=np.int64, count=total_dets)
    return int(total_dets), dets_a, dets_b


def count_restricted_determinants(
    nact: int,
    nelec_act: Tuple[int, int],
    orb_atom: Sequence[int],
    orb_shell: Sequence[str],
    n_atoms: int,
    *,
    inactive_shell_counts: Optional[Sequence[Dict[str, int]]] = None,
    nominal_active_electrons: Optional[Sequence[int]] = None,
    max_charge_transfer: Optional[int] = 1,
    max_d_holes: Optional[int] = None,
    per_atom_allowed_configs: Optional[Sequence[Optional[Sequence[Any]]]] = None,
    is_3d_metal: Optional[Sequence[bool]] = None,
    enforce_spin_complete: bool = True,
) -> int:
    """Count exact determinants in a restricted multi-config CI manifold without allocating."""
    n_dets, _, _ = _enumerate_spatial_configs_two_pass(
        nact,
        nelec_act,
        orb_atom,
        orb_shell,
        n_atoms,
        inactive_shell_counts=inactive_shell_counts,
        nominal_active_electrons=nominal_active_electrons,
        max_charge_transfer=max_charge_transfer,
        max_d_holes=max_d_holes,
        per_atom_allowed_configs=per_atom_allowed_configs,
        is_3d_metal=is_3d_metal,
        enforce_spin_complete=enforce_spin_complete,
        allow_large=True,
        build_dets=False,
    )
    return n_dets


def enumerate_restricted_determinants(
    nact: int,
    nelec_act: Tuple[int, int],
    orb_atom: Sequence[int],
    orb_shell: Sequence[str],
    n_atoms: int,
    *,
    inactive_shell_counts: Optional[Sequence[Dict[str, int]]] = None,
    nominal_active_electrons: Optional[Sequence[int]] = None,
    max_charge_transfer: Optional[int] = 1,
    max_d_holes: Optional[int] = None,
    per_atom_allowed_configs: Optional[Sequence[Optional[Sequence[Any]]]] = None,
    is_3d_metal: Optional[Sequence[bool]] = None,
    enforce_spin_complete: bool = True,
    max_determinants: int = DEFAULT_MAX_RESTRICTED_DETERMINANTS,
    allow_large: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted ``(dets_a, dets_b)`` bitmask arrays for a restricted multi-config CI."""
    _, dets_a, dets_b = _enumerate_spatial_configs_two_pass(
        nact,
        nelec_act,
        orb_atom,
        orb_shell,
        n_atoms,
        inactive_shell_counts=inactive_shell_counts,
        nominal_active_electrons=nominal_active_electrons,
        max_charge_transfer=max_charge_transfer,
        max_d_holes=max_d_holes,
        per_atom_allowed_configs=per_atom_allowed_configs,
        is_3d_metal=is_3d_metal,
        enforce_spin_complete=enforce_spin_complete,
        max_determinants=max_determinants,
        allow_large=allow_large,
        build_dets=True,
    )
    assert dets_a is not None and dets_b is not None
    return dets_a, dets_b


# ---------------------------------------------------------------------------
# 3. Exact Slater-Condon Restricted CI Solver & Spin Expectation Value (R3, R9)
# ---------------------------------------------------------------------------


def compute_s_squared(
    civec: np.ndarray,
    dets_a: np.ndarray,
    dets_b: np.ndarray,
    nact: int,
) -> float:
    """Compute exact ``<S^2> = ||S_+ |Psi>||^2 + S_z (S_z + 1)`` for a determinant vector."""
    c = np.asarray(civec, dtype=float).ravel()
    if c.size == 0:
        return 0.0
    na = int(dets_a[0]).bit_count()
    nb = int(dets_b[0]).bit_count()
    sz = 0.5 * (na - nb)
    na_sign = -1.0 if (na & 1) else 1.0
    s_plus: Dict[Tuple[int, int], float] = {}
    for ci, sa_np, sb_np in zip(c, dets_a, dets_b):
        if abs(ci) < 1.0e-18:
            continue
        sa = int(sa_np)
        sb = int(sb_np)
        # S_+ = sum_q a^+_q b_q; b_q moves past all na alpha creation operators
        m_act = sb & (~sa)
        while m_act:
            lsb = m_act & -m_act
            q = lsb.bit_length() - 1
            m_act ^= lsb
            par_a = (sa & ((1 << q) - 1)).bit_count()
            par_b = (sb & ((1 << q) - 1)).bit_count()
            sgn = na_sign * (-1.0 if ((par_a + par_b) & 1) else 1.0)
            key = (sa | lsb, sb ^ lsb)
            s_plus[key] = s_plus.get(key, 0.0) + ci * sgn
    norm2_sp = sum(v * v for v in s_plus.values())
    return float(norm2_sp + sz * (sz + 1.0))


def _build_spin_string_maps(
    uniq_strs: Sequence[int], nact: int
) -> Tuple[
    Dict[int, List[Tuple[int, int, int, float]]],
    Dict[int, List[Tuple[int, int, int, int, int, float]]],
]:
    """Precompute single and double excitations staying inside ``uniq_strs``.

    Returns ``(singles, doubles)`` indexed by source bitmask ``s``:
    - ``singles[s]``: list of ``(s_dst, p_ann, q_cre, sgn)`` for ``c^+_q c_p |s> = sgn |s_dst>``.
    - ``doubles[s]``: list of ``(s_dst, q_ann, s_ann, p_cre, r_cre, sgn)`` with
      ``q_ann < s_ann``, ``p_cre < r_cre``, ``c^+_p c^+_r c_s c_q |s> = sgn |s_dst>``.
    """
    str_set = set(uniq_strs)
    full_mask = (1 << nact) - 1
    singles: Dict[int, List[Tuple[int, int, int, float]]] = {}
    doubles: Dict[int, List[Tuple[int, int, int, int, int, float]]] = {}

    for s in uniq_strs:
        occ = _bit_positions(s)
        virt = _bit_positions(full_mask ^ s)
        s_list: List[Tuple[int, int, int, float]] = []
        for p in occ:
            s_rm = s ^ (1 << p)
            for q in virt:
                s_dst = s_rm | (1 << q)
                if s_dst in str_set:
                    s_list.append((s_dst, p, q, _single_exc_sign(s, p, q)))
        singles[s] = s_list

        d_list: List[Tuple[int, int, int, int, int, float]] = []
        n_occ = len(occ)
        n_virt = len(virt)
        for i1 in range(n_occ):
            q = occ[i1]
            for i2 in range(i1 + 1, n_occ):
                s_ann = occ[i2]
                s_rm = s ^ (1 << q) ^ (1 << s_ann)
                for j1 in range(n_virt):
                    p = virt[j1]
                    for j2 in range(j1 + 1, n_virt):
                        r = virt[j2]
                        s_dst = s_rm | (1 << p) | (1 << r)
                        if s_dst in str_set:
                            d_list.append(
                                (s_dst, q, s_ann, p, r, _double_exc_sign(s, q, s_ann, p, r))
                            )
        doubles[s] = d_list
    return singles, doubles


def solve_restricted_ci(
    h1a: np.ndarray,
    h1b: np.ndarray,
    eri4: np.ndarray,
    dets_a: np.ndarray,
    dets_b: np.ndarray,
    nact: int,
    ecore: float = 0.0,
    *,
    ci0_guess: Optional[np.ndarray] = None,
    dense_threshold: int = 1500,
    return_rdm2: bool = True,
    tol: float = 1.0e-12,
    verify_energy: bool = False,
) -> Dict[str, Any]:
    """Solve exact variational CI and spin-resolved 1-/2-RDMs in ``(dets_a, dets_b)``.

    RDMs follow PySCF ``fci.direct_uhf.make_rdm12s`` chemist's notation:
    ``dm1s[p, q] = <Psi| c^+_p c_q |Psi>``,
    ``dm2aa[p, q, r, s] = <Psi| a^+_p a^+_r a_s a_q |Psi>``,
    ``dm2ab[p, q, r, s] = <Psi| a^+_p a_q b^+_r b_s |Psi>``.
    """
    h1a_s = 0.5 * (np.asarray(h1a, dtype=float) + np.asarray(h1a, dtype=float).T)
    h1b_s = 0.5 * (np.asarray(h1b, dtype=float) + np.asarray(h1b, dtype=float).T)
    eri = np.asarray(eri4, dtype=float)
    n_dets = int(dets_a.shape[0])
    if n_dets == 0:
        raise ValueError("solve_restricted_ci requires at least 1 determinant.")

    da_list = [int(x) for x in dets_a]
    db_list = [int(x) for x in dets_b]
    det_to_idx: Dict[Tuple[int, int], int] = {
        (da_list[i], db_list[i]): i for i in range(n_dets)
    }

    uniq_a = sorted(set(da_list))
    uniq_b = sorted(set(db_list))
    sing_a, doub_a = _build_spin_string_maps(uniq_a, nact)
    sing_b, doub_b = _build_spin_string_maps(uniq_b, nact)

    # Precompute occupied orbital lists & diagonal Coulomb/exchange matrices
    occ_map_a = {s: _bit_positions(s) for s in uniq_a}
    occ_map_b = {s: _bit_positions(s) for s in uniq_b}
    J_mat = np.einsum("pprr->pr", eri)
    K_mat = np.einsum("prrp->pr", eri)
    JK_mat = J_mat - K_mat
    h1a_diag = np.diag(h1a_s)
    h1b_diag = np.diag(h1b_s)

    # Group determinants by alpha/beta string for fast excitation matching
    use_dense = n_dets <= int(dense_threshold)
    if use_dense:
        H = np.zeros((n_dets, n_dets), dtype=float)
    else:
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []

    # Diagonal & off-diagonal Slater-Condon assembly
    for i in range(n_dets):
        sa = da_list[i]
        sb = db_list[i]
        oa = occ_map_a[sa]
        ob = occ_map_b[sb]

        e_diag = float(ecore)
        for p in oa:
            e_diag += float(h1a_diag[p])
        for p in ob:
            e_diag += float(h1b_diag[p])
        na_o = len(oa)
        nb_o = len(ob)
        for x in range(na_o):
            p = oa[x]
            for y in range(x + 1, na_o):
                e_diag += float(JK_mat[p, oa[y]])
        for x in range(nb_o):
            p = ob[x]
            for y in range(x + 1, nb_o):
                e_diag += float(JK_mat[p, ob[y]])
        for p in oa:
            for r in ob:
                e_diag += float(J_mat[p, r])

        if use_dense:
            H[i, i] = e_diag
        else:
            rows.append(i)
            cols.append(i)
            vals.append(e_diag)

        # Single excitations in alpha (fixed sb)
        sa_singles = sing_a[sa]
        for sa_dst, p_ann, q_cre, sgn in sa_singles:
            j = det_to_idx.get((sa_dst, sb))
            if j is None or j <= i:
                continue
            mat_el = float(h1a_s[q_cre, p_ann])
            for r in oa:
                if r != p_ann:
                    mat_el += float(eri[q_cre, p_ann, r, r] - eri[q_cre, r, r, p_ann])
            for r in ob:
                mat_el += float(eri[q_cre, p_ann, r, r])
            v_ij = sgn * mat_el
            if use_dense:
                H[j, i] = v_ij
                H[i, j] = v_ij
            else:
                rows.extend((j, i))
                cols.extend((i, j))
                vals.extend((v_ij, v_ij))

        # Single excitations in beta (fixed sa)
        sb_singles = sing_b[sb]
        for sb_dst, p_ann, q_cre, sgn in sb_singles:
            j = det_to_idx.get((sa, sb_dst))
            if j is None or j <= i:
                continue
            mat_el = float(h1b_s[q_cre, p_ann])
            for r in ob:
                if r != p_ann:
                    mat_el += float(eri[q_cre, p_ann, r, r] - eri[q_cre, r, r, p_ann])
            for r in oa:
                mat_el += float(eri[q_cre, p_ann, r, r])
            v_ij = sgn * mat_el
            if use_dense:
                H[j, i] = v_ij
                H[i, j] = v_ij
            else:
                rows.extend((j, i))
                cols.extend((i, j))
                vals.extend((v_ij, v_ij))

        # Double excitations: alpha-alpha
        for sa_dst, q_a, s_a, p_a, r_a, sgn in doub_a[sa]:
            j = det_to_idx.get((sa_dst, sb))
            if j is None or j <= i:
                continue
            v_ij = sgn * float(eri[p_a, q_a, r_a, s_a] - eri[p_a, s_a, r_a, q_a])
            if use_dense:
                H[j, i] = v_ij
                H[i, j] = v_ij
            else:
                rows.extend((j, i))
                cols.extend((i, j))
                vals.extend((v_ij, v_ij))

        # Double excitations: beta-beta
        for sb_dst, q_b, s_b, p_b, r_b, sgn in doub_b[sb]:
            j = det_to_idx.get((sa, sb_dst))
            if j is None or j <= i:
                continue
            v_ij = sgn * float(eri[p_b, q_b, r_b, s_b] - eri[p_b, s_b, r_b, q_b])
            if use_dense:
                H[j, i] = v_ij
                H[i, j] = v_ij
            else:
                rows.extend((j, i))
                cols.extend((i, j))
                vals.extend((v_ij, v_ij))

        # Double excitations: alpha-beta
        for sa_dst, p_a, q_a, sgn_a in sa_singles:
            for sb_dst, p_b, q_b, sgn_b in sb_singles:
                j = det_to_idx.get((sa_dst, sb_dst))
                if j is None or j <= i:
                    continue
                v_ij = (sgn_a * sgn_b) * float(eri[q_a, p_a, q_b, p_b])
                if use_dense:
                    H[j, i] = v_ij
                    H[i, j] = v_ij
                else:
                    rows.extend((j, i))
                    cols.extend((i, j))
                    vals.extend((v_ij, v_ij))

    # Solve lowest eigenpair deterministically
    if use_dense:
        evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
        energy = float(evals[0])
        civec = _canon_ci_sign(evecs[:, 0].copy())
    else:
        H_sp = sparse.csr_matrix((vals, (rows, cols)), shape=(n_dets, n_dets), dtype=float)
        if ci0_guess is not None and ci0_guess.shape == (n_dets,):
            v0 = np.asarray(ci0_guess, dtype=float)
        else:
            diag_h = H_sp.diagonal()
            v0 = np.zeros(n_dets, dtype=float)
            v0[int(np.argmin(diag_h))] = 1.0
        evals, evecs = eigsh(H_sp, k=1, which="SA", v0=v0, tol=tol, maxiter=max(500, 10 * n_dets))
        energy = float(evals[0])
        civec = _canon_ci_sign(evecs[:, 0].copy())

    # Exact spin-resolved 1-RDMs and 2-RDMs in restricted determinant subspace
    dm1a = np.zeros((nact, nact), dtype=float)
    dm1b = np.zeros((nact, nact), dtype=float)
    dm2aa = np.zeros((nact, nact, nact, nact), dtype=float) if return_rdm2 else None
    dm2ab = np.zeros((nact, nact, nact, nact), dtype=float) if return_rdm2 else None
    dm2bb = np.zeros((nact, nact, nact, nact), dtype=float) if return_rdm2 else None

    for i in range(n_dets):
        ci = float(civec[i])
        if abs(ci) < 1.0e-18:
            continue
        sa = da_list[i]
        sb = db_list[i]
        oa = occ_map_a[sa]
        ob = occ_map_b[sb]
        wi = ci * ci

        # Diagonal (I == J)
        for p in oa:
            dm1a[p, p] += wi
        for p in ob:
            dm1b[p, p] += wi
        if return_rdm2:
            assert dm2aa is not None and dm2ab is not None and dm2bb is not None
            for p in oa:
                for r in oa:
                    if p != r:
                        dm2aa[p, p, r, r] += wi
                        dm2aa[p, r, r, p] -= wi
            for p in ob:
                for r in ob:
                    if p != r:
                        dm2bb[p, p, r, r] += wi
                        dm2bb[p, r, r, p] -= wi
            for p in oa:
                for r in ob:
                    dm2ab[p, p, r, r] += wi

        # 1-diff alpha: |a_j> = sgn * a^+_q a_p |a_i>
        sa_singles = sing_a[sa]
        for sa_dst, p_ann, q_cre, sgn in sa_singles:
            j = det_to_idx.get((sa_dst, sb))
            if j is None:
                continue
            val = float(civec[j]) * ci * sgn
            if abs(val) < 1.0e-18:
                continue
            dm1a[q_cre, p_ann] += val
            if return_rdm2:
                assert dm2aa is not None and dm2ab is not None
                for r in oa:
                    if r != p_ann:
                        dm2aa[q_cre, p_ann, r, r] += val
                        dm2aa[r, r, q_cre, p_ann] += val
                        dm2aa[q_cre, r, r, p_ann] -= val
                        dm2aa[r, p_ann, q_cre, r] -= val
                for r in ob:
                    dm2ab[q_cre, p_ann, r, r] += val

        # 1-diff beta: |b_j> = sgn * b^+_q b_p |b_i>
        sb_singles = sing_b[sb]
        for sb_dst, p_ann, q_cre, sgn in sb_singles:
            j = det_to_idx.get((sa, sb_dst))
            if j is None:
                continue
            val = float(civec[j]) * ci * sgn
            if abs(val) < 1.0e-18:
                continue
            dm1b[q_cre, p_ann] += val
            if return_rdm2:
                assert dm2bb is not None and dm2ab is not None
                for r in ob:
                    if r != p_ann:
                        dm2bb[q_cre, p_ann, r, r] += val
                        dm2bb[r, r, q_cre, p_ann] += val
                        dm2bb[q_cre, r, r, p_ann] -= val
                        dm2bb[r, p_ann, q_cre, r] -= val
                for r in oa:
                    dm2ab[r, r, q_cre, p_ann] += val

        if return_rdm2:
            assert dm2aa is not None and dm2ab is not None and dm2bb is not None
            # 2-diff alpha-alpha
            for sa_dst, q_a, s_a, p_a, r_a, sgn in doub_a[sa]:
                j = det_to_idx.get((sa_dst, sb))
                if j is None:
                    continue
                val = float(civec[j]) * ci * sgn
                if abs(val) < 1.0e-18:
                    continue
                dm2aa[p_a, q_a, r_a, s_a] += val
                dm2aa[r_a, s_a, p_a, q_a] += val
                dm2aa[p_a, s_a, r_a, q_a] -= val
                dm2aa[r_a, q_a, p_a, s_a] -= val

            # 2-diff beta-beta
            for sb_dst, q_b, s_b, p_b, r_b, sgn in doub_b[sb]:
                j = det_to_idx.get((sa, sb_dst))
                if j is None:
                    continue
                val = float(civec[j]) * ci * sgn
                if abs(val) < 1.0e-18:
                    continue
                dm2bb[p_b, q_b, r_b, s_b] += val
                dm2bb[r_b, s_b, p_b, q_b] += val
                dm2bb[p_b, s_b, r_b, q_b] -= val
                dm2bb[r_b, q_b, p_b, s_b] -= val

            # 2-diff alpha-beta
            for sa_dst, p_a, q_a, sgn_a in sa_singles:
                for sb_dst, p_b, q_b, sgn_b in sb_singles:
                    j = det_to_idx.get((sa_dst, sb_dst))
                    if j is None:
                        continue
                    val = float(civec[j]) * ci * (sgn_a * sgn_b)
                    if abs(val) < 1.0e-18:
                        continue
                    dm2ab[q_a, p_a, q_b, p_b] += val

    dm1a = 0.5 * (dm1a + dm1a.T)
    dm1b = 0.5 * (dm1b + dm1b.T)
    out: Dict[str, Any] = {
        "energy": energy,
        "civec": civec,
        "dets_a": dets_a,
        "dets_b": dets_b,
        "n_determinants": n_dets,
        "dm1a": dm1a,
        "dm1b": dm1b,
        "s_squared": compute_s_squared(civec, dets_a, dets_b, nact),
    }
    if return_rdm2:
        assert dm2aa is not None and dm2ab is not None and dm2bb is not None
        out["dm2aa"] = dm2aa
        out["dm2ab"] = dm2ab
        out["dm2bb"] = dm2bb
        if verify_energy:
            dm2_tot = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb
            e_rdm = float(
                ecore
                + np.sum(h1a_s * dm1a)
                + np.sum(h1b_s * dm1b)
                + 0.5 * np.sum(eri * dm2_tot)
            )
            if abs(e_rdm - energy) > 1.0e-8:
                raise RuntimeError(
                    f"Restricted CI RDM energy mismatch: e_eig={energy:.12f}, "
                    f"e_rdm={e_rdm:.12f}, diff={e_rdm - energy:.3e}"
                )
    return out


class RestrictedConfigCISolver:
    """Reusable spin-complete restricted multi-``valence_config`` CI subspace solver."""

    def __init__(
        self,
        nact: int,
        nelec_act: Tuple[int, int],
        orb_atom: Sequence[int],
        orb_shell: Sequence[str],
        n_atoms: int,
        *,
        inactive_shell_counts: Optional[Sequence[Dict[str, int]]] = None,
        nominal_active_electrons: Optional[Sequence[int]] = None,
        max_charge_transfer: Optional[int] = 1,
        max_d_holes: Optional[int] = None,
        per_atom_allowed_configs: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        is_3d_metal: Optional[Sequence[bool]] = None,
        enforce_spin_complete: bool = True,
        max_determinants: int = DEFAULT_MAX_RESTRICTED_DETERMINANTS,
        allow_large: bool = False,
    ) -> None:
        self.nact = int(nact)
        self.nelec_act = (int(nelec_act[0]), int(nelec_act[1]))
        self.orb_atom = [int(a) for a in orb_atom]
        self.orb_shell = [str(s).strip().lower() for s in orb_shell]
        self.n_atoms = int(n_atoms)
        self.dets_a, self.dets_b = enumerate_restricted_determinants(
            self.nact,
            self.nelec_act,
            self.orb_atom,
            self.orb_shell,
            self.n_atoms,
            inactive_shell_counts=inactive_shell_counts,
            nominal_active_electrons=nominal_active_electrons,
            max_charge_transfer=max_charge_transfer,
            max_d_holes=max_d_holes,
            per_atom_allowed_configs=per_atom_allowed_configs,
            is_3d_metal=is_3d_metal,
            enforce_spin_complete=enforce_spin_complete,
            max_determinants=max_determinants,
            allow_large=allow_large,
        )
        self.n_determinants = int(self.dets_a.shape[0])

    def solve(
        self,
        h1a: np.ndarray,
        h1b: np.ndarray,
        eri4: np.ndarray,
        ecore: float = 0.0,
        *,
        ci0_guess: Optional[np.ndarray] = None,
        return_rdm2: bool = True,
        verify_energy: bool = False,
    ) -> Dict[str, Any]:
        return solve_restricted_ci(
            h1a,
            h1b,
            eri4,
            self.dets_a,
            self.dets_b,
            self.nact,
            ecore=ecore,
            ci0_guess=ci0_guess,
            return_rdm2=return_rdm2,
            verify_energy=verify_energy,
        )


# ---------------------------------------------------------------------------
# 4. Local Atomic Configuration Weight Extractor (R2, R11)
# ---------------------------------------------------------------------------


def extract_atomic_config_weights(
    civec: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    orb_atom: Sequence[int],
    orb_shell: Sequence[str],
    atom_ids: Sequence[str],
    *,
    inactive_shell_counts: Optional[Sequence[Dict[str, int]]] = None,
    dets_a: Optional[np.ndarray] = None,
    dets_b: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Extract exact orthonormal Löwdin per-atom ``d^n`` and ``d^n s^m`` weights.

    Supports both full-CAS 2D PySCF ``civec`` arrays ``(na_str, nb_str)`` and 1D
    restricted-CI vectors accompanied by ``(dets_a, dets_b)`` bitmask arrays.
    """
    n_atoms = len(atom_ids)
    inact = (
        list(inactive_shell_counts)
        if inactive_shell_counts is not None
        else [{s: 0 for s in _SHELL_ORDER} for _ in range(n_atoms)]
    )

    if dets_a is not None and dets_b is not None:
        c_arr = np.asarray(civec, dtype=float).ravel()
        w_arr = c_arr * c_arr
        da_arr = np.asarray(dets_a, dtype=np.int64)
        db_arr = np.asarray(dets_b, dtype=np.int64)
    else:
        from pyscf.fci import cistring

        na_strs = np.asarray(cistring.make_strings(range(nact), int(nelec_act[0])), dtype=np.int64)
        nb_strs = np.asarray(cistring.make_strings(range(nact), int(nelec_act[1])), dtype=np.int64)
        c2 = np.asarray(civec, dtype=float) ** 2
        nz_ia, nz_ib = np.where(c2 > 1.0e-18)
        da_arr = na_strs[nz_ia]
        db_arr = nb_strs[nz_ib]
        w_arr = c2[nz_ia, nz_ib]

    shifts = np.arange(nact, dtype=np.int64)[None, :]
    occ_mat = (
        ((da_arr[:, None] >> shifts) & 1) + ((db_arr[:, None] >> shifts) & 1)
    ).astype(np.int64)

    atom_arr = np.asarray(orb_atom, dtype=int)
    shell_arr = np.asarray([str(s).strip().lower() for s in orb_shell])

    per_atom: Dict[str, Dict[str, Any]] = {}
    for ia, aid in enumerate(atom_ids):
        d_idx = np.where((atom_arr == ia) & (shell_arr == "d"))[0]
        s_idx = np.where((atom_arr == ia) & (shell_arr == "s"))[0]
        p_idx = np.where((atom_arr == ia) & (shell_arr == "p"))[0]
        d_in = int(inact[ia].get("d", 0)) if ia < len(inact) else 0
        s_in = int(inact[ia].get("s", 0)) if ia < len(inact) else 0
        p_in = int(inact[ia].get("p", 0)) if ia < len(inact) else 0

        d_occ_v = (occ_mat[:, d_idx].sum(axis=1) + d_in) if d_idx.size else np.full(w_arr.size, d_in, dtype=np.int64)
        s_occ_v = (occ_mat[:, s_idx].sum(axis=1) + s_in) if s_idx.size else np.full(w_arr.size, s_in, dtype=np.int64)
        p_occ_v = (occ_mat[:, p_idx].sum(axis=1) + p_in) if p_idx.size else np.full(w_arr.size, p_in, dtype=np.int64)

        d_weights: Dict[str, float] = {}
        ds_weights: Dict[str, float] = {}
        for nd, ns, wv in zip(d_occ_v.tolist(), s_occ_v.tolist(), w_arr.tolist()):
            kd = f"d{nd}"
            kds = f"d{nd}s{ns}"
            d_weights[kd] = d_weights.get(kd, 0.0) + float(wv)
            ds_weights[kds] = ds_weights.get(kds, 0.0) + float(wv)

        w_sum = float(np.sum(w_arr))
        per_atom[str(aid)] = {
            "d_weights": {k: float(v) for k, v in sorted(d_weights.items())},
            "ds_weights": {k: float(v) for k, v in sorted(ds_weights.items())},
            "mean_d_occ": float(np.sum(w_arr * d_occ_v)) if w_arr.size else float(d_in),
            "mean_s_occ": float(np.sum(w_arr * s_occ_v)) if w_arr.size else float(s_in),
            "mean_p_occ": float(np.sum(w_arr * p_occ_v)) if w_arr.size else float(p_in),
            "weight_sum": w_sum,
        }

    return {
        "weight_definition": "orthonormal_lowdin_ci_weights",
        "provenance_note": _WEIGHT_PROVENANCE_NOTE,
        "per_atom": per_atom,
    }


# ---------------------------------------------------------------------------
# 5. Full-Valence Multi-Config Ni Active-Space Spec Builder (R1, R7)
# ---------------------------------------------------------------------------


def build_multi_config_ni_vb_specs(
    deck_or_atoms: Union[CalculationDeck, Sequence[AtomConfig]],
    *,
    domain_mode: str = "bond_local",
    include_4p: bool = False,
    include_cores: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Build full-valence ``3d^5 + 4s^1`` (optionally ``+ 4p^3``) active specs for Ni clusters.

    Places all valence orbitals of every active Ni atom into the ``active`` space (zero
    valence ``inactive`` orbitals) so ``d8 <-> d9 <-> d10`` mixing and ``4s``
    hybridization can occur variationally.

    - ``domain_mode="strict_1c"``: all ``3d`` and ``4s`` (and ``4p``) orbitals stay strictly
      one-center on their parent Ni atom.
    - ``domain_mode="bond_local"`` / ``"delocalized"``: ``3d`` orbitals keep one-center
      domains (for sharp local configuration identity) while ``4s`` (and ``4p``) orbitals
      span all active Ni atoms in the cluster to enable inter-atomic Anderson ``s-d``
      hybridization and negative conduction polarization (ruling R7).
    """
    if isinstance(deck_or_atoms, CalculationDeck):
        atoms_all = list(deck_or_atoms.geometry)
        core_emb = str(deck_or_atoms.control.core_embedding).strip().lower()
    else:
        atoms_all = list(deck_or_atoms)
        core_emb = "exact_backprojected"

    active_atoms = [
        a for a in atoms_all if not getattr(a, "virtual", False) and getattr(a, "is_active", True)
    ]
    if not active_atoms:
        raise ValueError("build_multi_config_ni_vb_specs requires at least one active atom.")

    dm = str(domain_mode or "bond_local").strip().lower()
    use_cores = (core_emb == "all_electron") if include_cores is None else bool(include_cores)
    ni_ids = [
        (a.id or f"{a.element.strip().capitalize()}{i + 1}")
        for i, a in enumerate(active_atoms)
        if a.element.strip().capitalize() == "Ni"
    ]
    if not ni_ids:
        raise ValueError("build_multi_config_ni_vb_specs requires at least one active Ni atom.")

    specs: List[Dict[str, Any]] = []
    if use_cores:
        for i, a in enumerate(active_atoms):
            aid = a.id or f"{a.element.strip().capitalize()}{i + 1}"
            z = int(ATOMIC_NUMBERS[a.element.strip().capitalize()])
            n_core = 9 if z == 28 else (1 if 3 <= z <= 10 else (5 if 11 <= z <= 18 else 0))
            for _ in range(n_core):
                specs.append({"role": "inactive", "atoms": [aid]})

    for i, a in enumerate(active_atoms):
        elem = a.element.strip().capitalize()
        aid = a.id or f"{elem}{i + 1}"
        if elem == "Ni":
            # 5 localized 3d orbitals + 1 4s orbital (optionally + 3 4p)
            for _ in range(5):
                specs.append(
                    {
                        "role": "active",
                        "atoms": (list(ni_ids) if dm == "delocalized" else [aid]),
                        "shell": "d",
                    }
                )
            specs.append(
                {
                    "role": "active",
                    "atoms": ([aid] if dm == "strict_1c" else list(ni_ids)),
                    "shell": "s",
                }
            )
            if include_4p:
                for _ in range(3):
                    specs.append(
                        {
                            "role": "active",
                            "atoms": ([aid] if dm == "strict_1c" else list(ni_ids)),
                            "shell": "p",
                        }
                    )
        else:
            raise NotImplementedError(
                f"build_multi_config_ni_vb_specs handles pure Ni clusters only; got element {elem!r}."
            )
    return specs
