"""Spectator-atom equivalence super-cycle primitives (Stage 4: R1, R4, R5, R6, R10, R11).

Implements:
- :func:`extract_active_atom_frozen_env`: gauge-invariant, spin-resolved Löwdin
  one-center atomic density extraction from a converged inner ``MaskedVB`` /
  ``LocalizedVB`` state (single-active and multi-active clusters).
- :func:`frozen_env_from_spin_densities`: natural-orbital ``FrozenEnvironmentAtom``
  reconstruction from one-center spin densities ``(D_alpha, D_beta)``.
- :class:`SuperCycleMixer`: pre-mixed gauge-invariant 1-RDM residual ``delta_D_spec``,
  closed-shell projector residual ``delta_P_B``, adaptive linear damping back-off,
  and SVD-regularized Pulay DIIS / Anderson acceleration from cycle 3 (no normal
  equations; N-representability guarded to ``[0, 1]``).
- :func:`detect_polarization_bleed_warnings`: defect/chemisorption environment
  mismatch detector (R11).
- :func:`compute_environment_energy_shift`: ``DeltaE_env`` helper comparing
  ``embedding_diagnostics["env_core_energy_ha"]`` between two calculations (R11).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from phatpsy.embedding import FrozenEnvironmentAtom, _weighted_orth_density
from phatpsy.symmetry_ops import one_center_cross_overlap
from phatpsy.two_center_integrals import STO


SUPER_CYCLE_STOP_REASONS: Tuple[str, ...] = (
    "converged",
    "max_super_cycles_reached",
    "inner_not_converged",
    "frozen_opt_out",
    "not_applicable",
)

KCAL_PER_HARTREE = 627.5094740631
EV_PER_HARTREE = 27.211386245988

_COVALENT_RADII_BOHR: Dict[str, float] = {
    "H": 0.70,
    "He": 0.60,
    "Li": 2.45,
    "Be": 1.85,
    "B": 1.60,
    "C": 1.45,
    "N": 1.40,
    "O": 1.35,
    "F": 1.30,
    "S": 1.95,
    "Cl": 1.90,
    "Fe": 2.55,
    "Co": 2.55,
    "Ni": 2.55,
    "Cu": 2.55,
    "Zn": 2.30,
    "Ag": 2.85,
}


def _metric_sqrt_inv_sqrt(
    S: np.ndarray, eig_tol: float = 1.0e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(S^{1/2}, S^{-1/2})`` via symmetric ``eigh`` (no normal equations)."""
    S_sym = 0.5 * (S + S.T)
    w, v = np.linalg.eigh(S_sym)
    keep = w > eig_tol
    if not np.any(keep):
        n = int(S.shape[0])
        return np.zeros((n, n), dtype=float), np.zeros((n, n), dtype=float)
    sw = np.sqrt(w[keep])
    S_half = (v[:, keep] * sw[None, :]) @ v[:, keep].T
    S_mhalf = (v[:, keep] / sw[None, :]) @ v[:, keep].T
    return 0.5 * (S_half + S_half.T), 0.5 * (S_mhalf + S_mhalf.T)


def _canon_col_signs(C: np.ndarray) -> np.ndarray:
    if C.shape[1] == 0:
        return C
    out = C.copy()
    for k in range(out.shape[1]):
        idx = int(np.argmax(np.abs(out[:, k])))
        if out[idx, k] < 0.0:
            out[:, k] = -out[:, k]
    return out


def _no_from_orth_density(
    X_orth: np.ndarray,
    S_1c_mhalf: np.ndarray,
    eig_threshold: float = 1.0e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diagonalize a Löwdin-basis density ``X_orth`` into ``(C_nat, occ_weights)``."""
    n_ao = int(X_orth.shape[0])
    X_sym = 0.5 * (X_orth + X_orth.T)
    evals, evecs = np.linalg.eigh(X_sym)
    keep = evals > eig_threshold
    if not np.any(keep):
        return np.zeros((n_ao, 0), dtype=float), np.zeros(0, dtype=float)
    order = np.argsort(evals[keep])[::-1]
    w_kept = np.clip(evals[keep][order], 0.0, 1.0)
    C_nat = _canon_col_signs(S_1c_mhalf @ evecs[:, keep][:, order])
    return C_nat, w_kept


def frozen_env_from_spin_densities(
    z_nuc: float,
    center: Sequence[float],
    basis: Sequence[STO],
    D_alpha: np.ndarray,
    D_beta: np.ndarray,
    *,
    S_1c: Optional[np.ndarray] = None,
    eig_threshold: float = 1.0e-8,
) -> FrozenEnvironmentAtom:
    """Build a spin-resolved :class:`FrozenEnvironmentAtom` from one-center ``(D_a, D_b)``."""
    c_tup = tuple(float(x) for x in center)
    basis_list = [STO(c_tup, f.n, f.l, f.m, f.zeta, anorm=f.anorm) for f in basis]
    if S_1c is None:
        S_1c = one_center_cross_overlap(basis_list, basis_list)
    S_half, S_mhalf = _metric_sqrt_inv_sqrt(S_1c)
    X_a = S_half @ (0.5 * (D_alpha + D_alpha.T)) @ S_half
    X_b = S_half @ (0.5 * (D_beta + D_beta.T)) @ S_half
    C_a, w_a = _no_from_orth_density(X_a, S_mhalf, eig_threshold=eig_threshold)
    C_b, w_b = _no_from_orth_density(X_b, S_mhalf, eig_threshold=eig_threshold)
    C_avg, w_avg = _no_from_orth_density(0.5 * (X_a + X_b), S_mhalf, eig_threshold=eig_threshold)
    return FrozenEnvironmentAtom(
        z_nuc=float(z_nuc),
        center=c_tup,
        basis=basis_list,
        C_occ=C_avg,
        occ_weights=w_avg,
        C_occ_alpha=C_a,
        C_occ_beta=C_b,
        occ_weights_alpha=w_a,
        occ_weights_beta=w_b,
    )


def extract_active_atom_frozen_env(
    atom_idx: int,
    active_atoms: Sequence[Any],
    active_bases: Sequence[Sequence[STO]],
    rdm_info: Mapping[str, Any],
    bare_S: np.ndarray,
    C_core_active: np.ndarray,
    active_core_env_by_ia: Mapping[int, FrozenEnvironmentAtom],
    L_proj: Optional[np.ndarray] = None,
    *,
    n_bath_orbitals: int = 0,
    n_imp_orbitals: Optional[int] = None,
    enforce_neutrality: bool = False,
    target_electrons: Optional[float] = None,
    neutrality_tol: float = 1.0e-3,
    neutrality_info: Optional[Dict[str, Any]] = None,
) -> FrozenEnvironmentAtom:
    """Extract a spin-resolved :class:`FrozenEnvironmentAtom` for active atom ``atom_idx``.

    For single-active clusters this reproduces the active atom's exact core + inactive +
    active natural-orbital spin densities in its one-center metric ``S_1c``. For
    multi-active clusters it extracts the atom's exact Löwdin-partitioned diagonal block
    ``(S_act^{1/2} D_val_sigma S_act^{1/2})[sl_a, sl_a]`` mapped back through ``S_1c^{-1/2}``
    and re-orthogonalized against the atom's frozen core ``C_c``.
    """
    from phatpsy.schema import ATOMIC_NUMBERS

    atom = active_atoms[atom_idx]
    elem = str(atom.element).strip().capitalize()
    z_nuc = float(ATOMIC_NUMBERS[elem])
    center = tuple(float(v) for v in atom.xyz)
    basis_a = list(active_bases[atom_idx])
    off_a = sum(len(active_bases[j]) for j in range(atom_idx))
    n_ao_a = len(basis_a)
    sl_a = slice(off_a, off_a + n_ao_a)

    S_act = 0.5 * (bare_S + bare_S.T)
    n_act_ao = int(S_act.shape[0])
    # Use the actual active-calculation one-center metric (e.g., STO-6G under sto_ng,
    # exact STO under prolate) so core projection and orbital traces match embed_from_full_integrals.
    S_1c = 0.5 * (S_act[sl_a, sl_a] + S_act[sl_a, sl_a].T)
    S_1c_half, S_1c_mhalf = _metric_sqrt_inv_sqrt(S_1c)

    Ci_emb = np.asarray(rdm_info["Ci"], dtype=float)
    Ca_emb = np.asarray(rdm_info["Ca"], dtype=float)
    dm_act_a_raw = np.asarray(rdm_info["dm1_act_a"], dtype=float)
    dm_act_b_raw = np.asarray(rdm_info["dm1_act_b"], dtype=float)
    if int(n_bath_orbitals) > 0:
        n_imp_a = (
            int(n_imp_orbitals)
            if n_imp_orbitals is not None
            else max(0, int(Ca_emb.shape[1]) - int(n_bath_orbitals))
        )
        Ci_emb = Ci_emb[:n_act_ao, :]
        Ca_emb = Ca_emb[:n_act_ao, :n_imp_a]
        dm_act_a_use = dm_act_a_raw[:n_imp_a, :n_imp_a]
        dm_act_b_use = dm_act_b_raw[:n_imp_a, :n_imp_a]
    else:
        dm_act_a_use = dm_act_a_raw
        dm_act_b_use = dm_act_b_raw
    n_i = int(Ci_emb.shape[1])
    n_a = int(Ca_emb.shape[1])

    V_emb = (
        np.hstack([Ci_emb, Ca_emb])
        if (n_i + n_a) > 0
        else np.zeros((n_act_ao, 0), dtype=float)
    )
    if V_emb.shape[1] > 0:
        if L_proj is not None and L_proj.shape[0] == n_act_ao and L_proj.shape[1] == V_emb.shape[0]:
            V_bare = L_proj @ V_emb
        else:
            V_bare = V_emb.copy()
        # Project out frozen active cores BEFORE Löwdin orthonormalization so
        # valence orbitals remain strictly S_act-orthogonal to C_core_active with
        # exact electron count (no post-orthonormalization trace loss).
        if C_core_active is not None and C_core_active.shape[1] > 0 and C_core_active.shape[0] == n_act_ao:
            _, C_core_orth_act = _weighted_orth_density(S_act, C_core_active, None)
            if C_core_orth_act.shape[1] > 0:
                V_bare = V_bare - C_core_orth_act @ (C_core_orth_act.T @ (S_act @ V_bare))
        G_v = 0.5 * (V_bare.T @ S_act @ V_bare + (V_bare.T @ S_act @ V_bare).T)
        wv, vv = np.linalg.eigh(G_v)
        keep_v = wv > 1.0e-12
        G_v_mhalf = (vv[:, keep_v] * (wv[keep_v] ** -0.5)[None, :]) @ vv[:, keep_v].T
        V_orth = V_bare @ G_v_mhalf

        dm_act_a = dm_act_a_use
        dm_act_b = dm_act_b_use
        dm_val_a = np.zeros((n_i + n_a, n_i + n_a), dtype=float)
        dm_val_b = np.zeros((n_i + n_a, n_i + n_a), dtype=float)
        if n_i > 0:
            dm_val_a[:n_i, :n_i] = np.eye(n_i)
            dm_val_b[:n_i, :n_i] = np.eye(n_i)
        if n_a > 0:
            dm_val_a[n_i:, n_i:] = 0.5 * (dm_act_a + dm_act_a.T)
            dm_val_b[n_i:, n_i:] = 0.5 * (dm_act_b + dm_act_b.T)
        D_val_a_act = V_orth @ dm_val_a @ V_orth.T
        D_val_b_act = V_orth @ dm_val_b @ V_orth.T
    else:
        D_val_a_act = np.zeros((n_act_ao, n_act_ao), dtype=float)
        D_val_b_act = np.zeros((n_act_ao, n_act_ao), dtype=float)

    if len(active_atoms) == 1:
        D_val_a_1c = 0.5 * (D_val_a_act + D_val_a_act.T)
        D_val_b_1c = 0.5 * (D_val_b_act + D_val_b_act.T)
    else:
        S_act_half, _ = _metric_sqrt_inv_sqrt(S_act)
        M_a = (S_act_half @ D_val_a_act @ S_act_half)[sl_a, sl_a]
        M_b = (S_act_half @ D_val_b_act @ S_act_half)[sl_a, sl_a]
        D_val_a_1c = S_1c_mhalf @ (0.5 * (M_a + M_a.T)) @ S_1c_mhalf
        D_val_b_1c = S_1c_mhalf @ (0.5 * (M_b + M_b.T)) @ S_1c_mhalf

    if atom_idx in active_core_env_by_ia:
        C_c_raw = active_core_env_by_ia[atom_idx].C_occ
        D_core_1c, C_c_orth = _weighted_orth_density(S_1c, C_c_raw, None)
        if len(active_atoms) > 1:
            # Remove tiny cross-atom Löwdin leakage into the core subspace while
            # conserving exact per-channel valence trace strictly inside [0, 1]
            # (Pauli-box water-filling; never scales already-unit occupations > 1).
            P_v = np.eye(n_ao_a, dtype=float) - C_c_orth @ (C_c_orth.T @ S_1c)
            D_val_list: List[np.ndarray] = []
            for D_v in (D_val_a_1c, D_val_b_1c):
                tr_target = float(np.sum(D_v * S_1c))
                D_proj = P_v @ D_v @ P_v.T
                X_v = 0.5 * (S_1c_half @ D_proj @ S_1c_half + (S_1c_half @ D_proj @ S_1c_half).T)
                ev, ec = np.linalg.eigh(X_v)
                mask = ev > 1.0e-8
                if np.any(mask):
                    w_v = np.clip(ev[mask], 0.0, 1.0)
                    # Only shift active valence modes inside the C_c-orthogonal complement
                    rem = tr_target - float(np.sum(w_v))
                    if abs(rem) > 1.0e-12:
                        lo, hi = -1.0, 1.0
                        for _ in range(60):
                            mid = 0.5 * (lo + hi)
                            if float(np.sum(np.clip(w_v + mid, 0.0, 1.0))) < tr_target:
                                lo = mid
                            else:
                                hi = mid
                        w_v = np.clip(w_v + 0.5 * (lo + hi), 0.0, 1.0)
                    C_v = S_1c_mhalf @ ec[:, mask]
                    D_v_new = (C_v * w_v[None, :]) @ C_v.T
                    D_val_list.append(0.5 * (D_v_new + D_v_new.T))
                else:
                    D_val_list.append(np.zeros_like(D_v))
            D_val_a_1c, D_val_b_1c = D_val_list[0], D_val_list[1]
        D_atom_a = D_core_1c + D_val_a_1c
        D_atom_b = D_core_1c + D_val_b_1c
    else:
        D_core_1c = np.zeros_like(D_val_a_1c)
        C_c_orth = np.zeros((n_ao_a, 0), dtype=float)
        D_atom_a = D_val_a_1c
        D_atom_b = D_val_b_1c

    # Neutrality guard (Stage 2 R4c): spin-preserving Pauli-box valence water-filling
    target_e = (
        float(target_electrons)
        if target_electrons is not None
        else float(z_nuc) - float(getattr(atom, "charge", 0.0))
    )
    n_a_raw = float(np.sum(D_atom_a * S_1c))
    n_b_raw = float(np.sum(D_atom_b * S_1c))
    n_tot_raw = n_a_raw + n_b_raw
    drift_raw = n_tot_raw - target_e
    spin_raw = n_a_raw - n_b_raw
    atom_id_str = str(getattr(atom, "id", None) or f"{elem}{atom_idx + 1}")
    neut_applied = False
    n_tot_final = n_tot_raw
    spin_final = spin_raw

    if enforce_neutrality and abs(drift_raw) > float(neutrality_tol):
        n_core_e = 2.0 * float(C_c_orth.shape[1])
        target_val_e = target_e - n_core_e
        if C_c_orth.shape[1] > 0:
            P_v = np.eye(n_ao_a, dtype=float) - C_c_orth @ (C_c_orth.T @ S_1c)
            # Build orthonormal basis of core-orthogonal valence complement
            M_pv = 0.5 * (S_1c_half @ P_v @ S_1c_mhalf + (S_1c_half @ P_v @ S_1c_mhalf).T)
            ev_pv, ec_pv = np.linalg.eigh(M_pv)
            U_v = ec_pv[:, ev_pv > 0.5]
        else:
            U_v = np.eye(n_ao_a, dtype=float)
        if U_v.shape[1] > 0:
            X_a_sub = U_v.T @ (S_1c_half @ D_val_a_1c @ S_1c_half) @ U_v
            X_b_sub = U_v.T @ (S_1c_half @ D_val_b_1c @ S_1c_half) @ U_v
            wa_sub, va_sub = np.linalg.eigh(0.5 * (X_a_sub + X_a_sub.T))
            wb_sub, vb_sub = np.linalg.eigh(0.5 * (X_b_sub + X_b_sub.T))
            wa_c = np.clip(wa_sub, 0.0, 1.0)
            wb_c = np.clip(wb_sub, 0.0, 1.0)
            lo, hi = -2.0, 2.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                tot_mid = float(
                    np.sum(np.clip(wa_c + mid, 0.0, 1.0))
                    + np.sum(np.clip(wb_c + mid, 0.0, 1.0))
                )
                if tot_mid < target_val_e:
                    lo = mid
                else:
                    hi = mid
            dmu = 0.5 * (lo + hi)
            wa_new = np.clip(wa_c + dmu, 0.0, 1.0)
            wb_new = np.clip(wb_c + dmu, 0.0, 1.0)
            Ca_new = S_1c_mhalf @ (U_v @ va_sub)
            Cb_new = S_1c_mhalf @ (U_v @ vb_sub)
            D_val_a_new = (Ca_new * wa_new[None, :]) @ Ca_new.T
            D_val_b_new = (Cb_new * wb_new[None, :]) @ Cb_new.T
            D_atom_a = D_core_1c + 0.5 * (D_val_a_new + D_val_a_new.T)
            D_atom_b = D_core_1c + 0.5 * (D_val_b_new + D_val_b_new.T)
            n_a_fin = float(np.sum(D_atom_a * S_1c))
            n_b_fin = float(np.sum(D_atom_b * S_1c))
            n_tot_final = n_a_fin + n_b_fin
            spin_final = n_a_fin - n_b_fin
            neut_applied = True

    if neutrality_info is not None:
        neutrality_info.update({
            "atom_id": atom_id_str,
            "raw_total_electrons": float(n_tot_raw),
            "target_electrons": float(target_e),
            "charge_drift_raw": float(drift_raw),
            "neutrality_applied": bool(neut_applied),
            "final_total_electrons": float(n_tot_final),
            "spin_raw": float(spin_raw),
            "spin_final": float(spin_final),
            "spin_shift_from_neutrality": float(spin_final - spin_raw),
        })

    return frozen_env_from_spin_densities(
        z_nuc, center, basis_a, D_atom_a, D_atom_b, S_1c=S_1c
    )


class SuperCycleMixer:
    """Gauge-invariant 1-RDM mixer with adaptive damping back-off & SVD-regularized DIIS."""

    def __init__(
        self,
        spec_bases: Sequence[Sequence[STO]],
        *,
        damping: float = 0.5,
        use_diis: bool = True,
        diis_window: int = 5,
        diis_start_cycle: int = 3,
        min_damping: float = 0.1,
        spec_metrics: Optional[Sequence[np.ndarray]] = None,
        projector_mode: str = "closed_shell",
    ) -> None:
        self.base_alpha = float(damping)
        self.alpha = float(damping)
        self.min_damping = float(min(min_damping, damping))
        self.use_diis = bool(use_diis)
        self.diis_window = max(2, int(diis_window))
        self.diis_start_cycle = max(2, int(diis_start_cycle))
        self.projector_mode = str(projector_mode or "closed_shell").strip().lower()
        self.history: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.prev_delta_d: Optional[float] = None

        self._metrics: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._sizes: List[int] = []
        for i, b in enumerate(spec_bases):
            if spec_metrics is not None:
                S_1c = 0.5 * (np.asarray(spec_metrics[i], dtype=float) + np.asarray(spec_metrics[i], dtype=float).T)
            else:
                S_1c = one_center_cross_overlap(b, b)
                S_1c = 0.5 * (S_1c + S_1c.T)
            S_half, S_mhalf = _metric_sqrt_inv_sqrt(S_1c)
            self._metrics.append((S_1c, S_half, S_mhalf))
            self._sizes.append(len(b))

    def _orth_spin_densities(
        self, env: FrozenEnvironmentAtom, idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        S_1c, S_half, _ = self._metrics[idx]
        C_a, w_a, C_b, w_b = env.spin_channels()
        D_a, _ = _weighted_orth_density(S_1c, C_a, w_a)
        D_b, _ = _weighted_orth_density(S_1c, C_b, w_b)
        X_a = 0.5 * (S_half @ D_a @ S_half + (S_half @ D_a @ S_half).T)
        X_b = 0.5 * (S_half @ D_b @ S_half + (S_half @ D_b @ S_half).T)
        return X_a, X_b

    def _proj_orth_density(self, env: FrozenEnvironmentAtom, idx: int) -> np.ndarray:
        if self.projector_mode == "core_smooth_pauli":
            X_a, X_b = self._orth_spin_densities(env, idx)
            return 0.5 * (X_a + X_b)
        S_1c, S_half, _ = self._metrics[idx]
        C_p = env.closed_projector_orbitals()
        D_p, _ = _weighted_orth_density(S_1c, C_p, None)
        return 0.5 * (S_half @ D_p @ S_half + (S_half @ D_p @ S_half).T)

    def _pack(self, envs: Sequence[FrozenEnvironmentAtom]) -> np.ndarray:
        parts: List[np.ndarray] = []
        for i, env in enumerate(envs):
            X_a, X_b = self._orth_spin_densities(env, i)
            parts.append(X_a.ravel())
            parts.append(X_b.ravel())
        return np.concatenate(parts) if parts else np.zeros(0, dtype=float)

    def _unpack_blocks(self, vec: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        blocks: List[Tuple[np.ndarray, np.ndarray]] = []
        off = 0
        for n in self._sizes:
            sz = n * n
            X_a = vec[off:off + sz].reshape(n, n)
            off += sz
            X_b = vec[off:off + sz].reshape(n, n)
            off += sz
            blocks.append((0.5 * (X_a + X_a.T), 0.5 * (X_b + X_b.T)))
        return blocks

    def _is_n_representable(
        self, blocks: Sequence[Tuple[np.ndarray, np.ndarray]], tol: float = 5.0e-3
    ) -> bool:
        for X_a, X_b in blocks:
            for X in (X_a, X_b):
                if X.size == 0:
                    continue
                evals = np.linalg.eigvalsh(X)
                if float(evals[0]) < -tol or float(evals[-1]) > 1.0 + tol:
                    return False
        return True

    def _preserves_spin_sign(
        self,
        prev_blocks: Sequence[Tuple[np.ndarray, np.ndarray]],
        tgt_blocks: Sequence[Tuple[np.ndarray, np.ndarray]],
        cand_blocks: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> bool:
        """Reject linear DIIS extrapolations that overshoot across S_z = 0."""
        for (pa, pb), (ta, tb), (ca, cb) in zip(prev_blocks, tgt_blocks, cand_blocks):
            sp = float(np.trace(pa - pb))
            st = float(np.trace(ta - tb))
            sc = float(np.trace(ca - cb))
            if sp > 1.0e-8 and st >= -1.0e-12 and sc <= 1.0e-10:
                return False
            if sp < -1.0e-8 and st <= 1.0e-12 and sc >= -1.0e-10:
                return False
        return True

    def compute_residuals(
        self,
        prev_envs: Sequence[FrozenEnvironmentAtom],
        target_envs: Sequence[FrozenEnvironmentAtom],
    ) -> Tuple[float, float]:
        """Return pre-mixed ``(delta_d_spec, delta_p_b)`` Frobenius norms."""
        delta_d = 0.0
        delta_p = 0.0
        for i, (e_prev, e_tgt) in enumerate(zip(prev_envs, target_envs)):
            Xa0, Xb0 = self._orth_spin_densities(e_prev, i)
            Xa1, Xb1 = self._orth_spin_densities(e_tgt, i)
            da = float(np.linalg.norm(Xa1 - Xa0, ord="fro"))
            db = float(np.linalg.norm(Xb1 - Xb0, ord="fro"))
            delta_d = max(delta_d, da, db)

            P0 = self._proj_orth_density(e_prev, i)
            P1 = self._proj_orth_density(e_tgt, i)
            dp = float(np.linalg.norm(P1 - P0, ord="fro"))
            delta_p = max(delta_p, dp)
        return delta_d, delta_p

    def mix(
        self,
        prev_envs: Sequence[FrozenEnvironmentAtom],
        target_envs: Sequence[FrozenEnvironmentAtom],
        cycle_1based: int,
        delta_d_spec: float,
    ) -> Tuple[List[FrozenEnvironmentAtom], float, bool]:
        """Return ``(mixed_envs, alpha_used, diis_used)`` for the next outer cycle."""
        if self.prev_delta_d is not None:
            if delta_d_spec > 1.2 * self.prev_delta_d:
                self.alpha = max(self.min_damping, 0.5 * self.alpha)
                self.history.clear()
            elif delta_d_spec < 0.8 * self.prev_delta_d:
                self.alpha = min(self.base_alpha, 1.25 * self.alpha)
        self.prev_delta_d = float(delta_d_spec)

        x_k = self._pack(prev_envs)
        f_k = self._pack(target_envs)
        r_k = f_k - x_k
        self.history.append((x_k, f_k, r_k))
        if len(self.history) > self.diis_window:
            self.history = self.history[-self.diis_window:]

        alpha_used = self.alpha
        x_next = (1.0 - alpha_used) * x_k + alpha_used * f_k
        picard_step = float(np.linalg.norm(x_next - x_k))
        diis_used = False

        if self.use_diis and cycle_1based >= self.diis_start_cycle and len(self.history) >= 3:
            m = len(self.history)
            R = np.column_stack([h[2] for h in self.history])
            Z = np.zeros((m, m - 1), dtype=float)
            for j in range(m - 1):
                Z[j, j] = 1.0
                Z[m - 1, j] = -1.0
            A = R @ Z
            b = -R[:, -1]
            y, _, _, _ = np.linalg.lstsq(A, b, rcond=1.0e-10)
            c = np.zeros(m, dtype=float)
            c[-1] = 1.0
            c += Z @ y
            if np.all(np.isfinite(c)) and float(np.sum(np.abs(c))) <= 5.0:
                x_cand = np.zeros_like(x_k)
                for j, (xj, fj, _) in enumerate(self.history):
                    x_cand += float(c[j]) * ((1.0 - alpha_used) * xj + alpha_used * fj)
                cand_step = float(np.linalg.norm(x_cand - x_k))
                cand_blocks = self._unpack_blocks(x_cand)
                prev_blocks = self._unpack_blocks(x_k)
                tgt_blocks = self._unpack_blocks(f_k)
                if (
                    cand_step <= 2.5 * max(picard_step, 1.0e-12)
                    and self._is_n_representable(cand_blocks)
                    and self._preserves_spin_sign(prev_blocks, tgt_blocks, cand_blocks)
                ):
                    x_next = x_cand
                    diis_used = True

        blocks = self._unpack_blocks(x_next)
        mixed_envs: List[FrozenEnvironmentAtom] = []
        for i, (e_tgt, (X_a, X_b)) in enumerate(zip(target_envs, blocks)):
            _, _, S_mhalf = self._metrics[i]
            C_a, w_a = _no_from_orth_density(X_a, S_mhalf)
            C_b, w_b = _no_from_orth_density(X_b, S_mhalf)
            C_avg, w_avg = _no_from_orth_density(0.5 * (X_a + X_b), S_mhalf)
            mixed_envs.append(
                FrozenEnvironmentAtom(
                    z_nuc=float(e_tgt.z_nuc),
                    center=tuple(float(v) for v in e_tgt.center),
                    basis=list(e_tgt.basis),
                    C_occ=C_avg,
                    occ_weights=w_avg,
                    C_occ_alpha=C_a,
                    C_occ_beta=C_b,
                    occ_weights_alpha=w_a,
                    occ_weights_beta=w_b,
                )
            )
        return mixed_envs, float(alpha_used), bool(diis_used)


def detect_polarization_bleed_warnings(deck: Any) -> List[str]:
    """Warn when a super-cycle spectator's local coordination differs from its active parent (R11)."""
    deck.ensure_atom_ids()
    atoms = [a for a in deck.geometry if not a.virtual]
    id_map = {a.id: a for a in atoms if a.id}

    def _neighbors(target: Any) -> Dict[str, int]:
        el_t = str(target.element).strip().capitalize()
        rt = _COVALENT_RADII_BOHR.get(el_t, 2.0)
        xt = target.xyz
        counts: Dict[str, int] = {}
        for other in atoms:
            if other is target:
                continue
            el_o = str(other.element).strip().capitalize()
            ro = _COVALENT_RADII_BOHR.get(el_o, 2.0)
            xo = other.xyz
            d = math.sqrt(sum((float(xt[k]) - float(xo[k])) ** 2 for k in range(3)))
            if 1.0e-6 < d <= 1.30 * (rt + ro):
                counts[el_o] = counts.get(el_o, 0) + 1
        return counts

    warnings_out: List[str] = []
    for spec in atoms:
        if deck.spectator_update_mode_for(spec) != "super_cycle":
            continue
        parent = id_map.get(spec.equivalent_to) if spec.equivalent_to else None
        if parent is None:
            continue
        el_p = str(parent.element).strip().capitalize()
        nbr_p = _neighbors(parent)
        nbr_s = _neighbors(spec)

        hetero_diff = {
            el: cnt
            for el, cnt in nbr_p.items()
            if el != el_p and cnt > nbr_s.get(el, 0)
        }
        if hetero_diff:
            desc = ", ".join(f"{cnt}x {el}" for el, cnt in sorted(hetero_diff.items()))
            warnings_out.append(
                f"Polarization-bleed risk: super-cycle spectator '{spec.id}' copies active parent "
                f"'{parent.id}' which is bonded to heteroatom(s) [{desc}] absent around '{spec.id}'. "
                "For chemisorption/defect clusters, prefer clean-slab frozen embedded_state with "
                "fixed_state=True or control.spectator_update='frozen' (R11)."
            )

        same_p = nbr_p.get(el_p, 0)
        same_s = nbr_s.get(el_p, 0)
        if same_s >= same_p + 2:
            warnings_out.append(
                f"Coordination mismatch risk: super-cycle spectator '{spec.id}' has {same_s} "
                f"{el_p} neighbor(s) vs {same_p} on active parent '{parent.id}'. "
                "Mapping higher-coordinated spectators to undercoordinated parents can bias "
                "the embedded state (R11)."
            )
    return warnings_out


def compute_environment_energy_shift(state_a: Any, state_b: Any) -> Dict[str, float]:
    """Compute ``DeltaE_env = E_env(state_a) - E_env(state_b)`` from calculation diagnostics (R11)."""

    def _get_e_env(st: Any, label: str) -> float:
        diag = st.get("embedding_diagnostics", {}) if hasattr(st, "get") else {}
        if not isinstance(diag, Mapping) or "env_core_energy_ha" not in diag:
            raise ValueError(
                f"{label} is missing embedding_diagnostics['env_core_energy_ha']; "
                "cannot compute environment energy shift DeltaE_env."
            )
        return float(diag["env_core_energy_ha"])

    ea = _get_e_env(state_a, "state_a")
    eb = _get_e_env(state_b, "state_b")
    de = ea - eb
    return {
        "e_env_a_ha": ea,
        "e_env_b_ha": eb,
        "delta_e_env_ha": de,
        "delta_e_env_kcal_mol": de * KCAL_PER_HARTREE,
        "delta_e_env_ev": de * EV_PER_HARTREE,
    }
