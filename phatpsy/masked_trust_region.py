"""Shared Masked Riemannian Trust-Region Optimizer (Zero-PySCF).

Reusable manifold optimization engine over the ``MaskedVB`` horizontal tangent
space ``T_x M`` (unit-sphere retraction per orbital domain mask). Designed for
both Stage 3c orbital-optimized pair-domain PT2 (``phatpsy.pair_domain_pt2``)
and parallel orbital-optimized MC-PDFT (``phatpsy.mc_pdft``) without coupling
their energy or gradient implementations.

Zero PySCF imports (AST-enforced).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_TRUST_RADIUS = 0.10
DEFAULT_TRUST_RADIUS_MIN = 1.0e-4
DEFAULT_TRUST_RADIUS_MAX = 0.20
DEFAULT_DENOM_MIN = 0.05
DEFAULT_T_MAX = 0.25
DEFAULT_MAX_REF_RISE_HA = 0.05
DEFAULT_MAX_ORB_ROTATION_RAD = 0.50
DEFAULT_MIN_CI_OVERLAP = 0.70
DEFAULT_OPT_MAX_ITER = 25
DEFAULT_OPT_ETOL = 1.0e-6
DEFAULT_OPT_GTOL = 1.0e-4
DEFAULT_OPT_TTOL = 1.0e-4
DEFAULT_DIAG_HESS_FLOOR = 0.10


@dataclass
class MaskedTrustRegionConfig:
    """Explicit recorded configuration for masked Riemannian trust-region optimization."""

    max_iter: int = DEFAULT_OPT_MAX_ITER
    etol: float = DEFAULT_OPT_ETOL
    gtol: float = DEFAULT_OPT_GTOL
    ttol: float = DEFAULT_OPT_TTOL
    trust_radius: float = DEFAULT_TRUST_RADIUS
    trust_radius_min: float = DEFAULT_TRUST_RADIUS_MIN
    trust_radius_max: float = DEFAULT_TRUST_RADIUS_MAX
    denom_min: float = DEFAULT_DENOM_MIN
    t_max: float = DEFAULT_T_MAX
    max_ref_rise_ha: float = DEFAULT_MAX_REF_RISE_HA
    max_orb_rotation_rad: float = DEFAULT_MAX_ORB_ROTATION_RAD
    min_ci_overlap: float = DEFAULT_MIN_CI_OVERLAP
    use_diag_precond: bool = True
    diag_hess_floor: float = DEFAULT_DIAG_HESS_FLOOR
    use_lbfgs: bool = False
    lbfgs_memory: int = 8
    use_full_bfgs: bool = False
    tr_grow_rho: float = 0.75
    tr_grow_factor: float = 1.5
    tr_shrink_rho: float = 0.25
    tr_shrink_factor: float = 0.5
    tr_grow_require_boundary: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_iter": int(self.max_iter),
            "etol": float(self.etol),
            "gtol": float(self.gtol),
            "ttol": float(self.ttol),
            "trust_radius": float(self.trust_radius),
            "trust_radius_min": float(self.trust_radius_min),
            "trust_radius_max": float(self.trust_radius_max),
            "denom_min": float(self.denom_min),
            "t_max": float(self.t_max),
            "max_ref_rise_ha": float(self.max_ref_rise_ha),
            "max_orb_rotation_rad": float(self.max_orb_rotation_rad),
            "min_ci_overlap": float(self.min_ci_overlap),
            "use_diag_precond": bool(self.use_diag_precond),
            "diag_hess_floor": float(self.diag_hess_floor),
            "use_lbfgs": bool(self.use_lbfgs),
            "lbfgs_memory": int(self.lbfgs_memory),
            "use_full_bfgs": bool(self.use_full_bfgs),
            "tr_grow_rho": float(self.tr_grow_rho),
            "tr_grow_factor": float(self.tr_grow_factor),
            "tr_shrink_rho": float(self.tr_shrink_rho),
            "tr_shrink_factor": float(self.tr_shrink_factor),
            "tr_grow_require_boundary": bool(self.tr_grow_require_boundary),
        }


@dataclass
class MaskedTrustRegionResult:
    """Structured output from masked Riemannian trust-region optimization."""

    x_opt: np.ndarray
    e_tot_0_ha: float
    e_tot_ha: float
    e_ref_0_ha: float
    e_ref_ha: float
    delta_e_tot_ha: float
    delta_e_ref_ha: float
    converged: bool
    stop_reason: str
    n_iter: int
    n_evals: int
    grad_norm_l2: float
    grad_norm_inf: float
    grad_0_norm_l2: float
    max_orb_rotation_rad: float
    rms_orb_rotation_rad: float
    max_pop_drift_e: float
    mask_leakage: float
    min_denom_ha: float
    max_amp: float
    min_ci_overlap_seen: float
    wall_time_s: float
    stop_category: str = ""
    iter0_wall_time_s: float = 0.0
    final_rejected_iter_wall_time_s: float = 0.0
    final_state: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "e_tot_0_ha": float(self.e_tot_0_ha),
            "e_tot_ha": float(self.e_tot_ha),
            "e_ref_0_ha": float(self.e_ref_0_ha),
            "e_ref_ha": float(self.e_ref_ha),
            "delta_e_tot_ha": float(self.delta_e_tot_ha),
            "delta_e_tot_mha": float(self.delta_e_tot_ha * 1.0e3),
            "delta_e_ref_ha": float(self.delta_e_ref_ha),
            "delta_e_ref_mha": float(self.delta_e_ref_ha * 1.0e3),
            "converged": bool(self.converged),
            "stop_category": str(self.stop_category),
            "stop_reason": str(self.stop_reason),
            "n_iter": int(self.n_iter),
            "n_evals": int(self.n_evals),
            "grad_norm_l2": float(self.grad_norm_l2),
            "grad_norm_inf": float(self.grad_norm_inf),
            "grad_0_norm_l2": float(self.grad_0_norm_l2),
            "max_orb_rotation_rad": float(self.max_orb_rotation_rad),
            "rms_orb_rotation_rad": float(self.rms_orb_rotation_rad),
            "max_pop_drift_e": float(self.max_pop_drift_e),
            "mask_leakage": float(self.mask_leakage),
            "min_denom_ha": float(self.min_denom_ha),
            "max_amp": float(self.max_amp),
            "min_ci_overlap_seen": float(self.min_ci_overlap_seen),
            "wall_time_s": float(self.wall_time_s),
            "iter0_wall_time_s": float(self.iter0_wall_time_s),
            "final_rejected_iter_wall_time_s": float(self.final_rejected_iter_wall_time_s),
            "history": list(self.history),
        }


def compute_orbital_rotation_drift(
    model: Any,
    x_ref: np.ndarray,
    x_cur: np.ndarray,
) -> Tuple[float, float, float]:
    """Compute (max_angle_rad, rms_angle_rad, mask_leakage) between two masked orbital vectors.

    By construction of ``MaskedVB.orbitals(x)``, amplitude outside each mask is identically 0.0.
    """
    S = np.asarray(model.ints.S, dtype=float)
    orbs_0 = model.orbitals(x_ref)
    orbs_c = model.orbitals(x_cur)
    angles: List[float] = []
    max_leak = 0.0
    for p, (v0, vc) in enumerate(zip(orbs_0, orbs_c)):
        n0 = math.sqrt(max(float(v0 @ S @ v0), 1.0e-30))
        nc = math.sqrt(max(float(vc @ S @ vc), 1.0e-30))
        ov = abs(float(v0 @ S @ vc)) / (n0 * nc)
        ov = min(1.0, max(0.0, ov))
        angles.append(math.acos(ov))
        # Verify zero amplitude outside mask M_p
        mask_p = np.zeros(S.shape[0], dtype=bool)
        mask_p[model.masks[p]] = True
        if np.any(~mask_p):
            leak = float(np.max(np.abs(vc[~mask_p])))
            if leak > max_leak:
                max_leak = leak
    if not angles:
        return 0.0, 0.0, max_leak
    arr = np.asarray(angles, dtype=float)
    return float(np.max(arr)), float(math.sqrt(float(np.mean(arr * arr)))), float(max_leak)


def compute_lowdin_population_drift(
    S: np.ndarray,
    atom_of: np.ndarray,
    D_ref: np.ndarray,
    D_cur: np.ndarray,
) -> float:
    """Compute max atomic Lowdin gross population drift |q_A(cur) - q_A(ref)|."""
    w, v = np.linalg.eigh(0.5 * (S + S.T))
    s_half = v @ np.diag(np.sqrt(np.maximum(w, 1.0e-14))) @ v.T
    pop_0 = np.diag(s_half @ D_ref @ s_half)
    pop_c = np.diag(s_half @ D_cur @ s_half)
    n_at = int(np.max(atom_of)) + 1
    max_drift = 0.0
    for a in range(n_at):
        idx = (atom_of == a)
        drift = abs(float(np.sum(pop_c[idx]) - np.sum(pop_0[idx])))
        if drift > max_drift:
            max_drift = drift
    return float(max_drift)


def retract_masked_step(
    model: Any,
    x_cur: np.ndarray,
    ts: Any,
    step_xi: np.ndarray,
) -> np.ndarray:
    """Retract a horizontal tangent step ``step_xi`` onto the masked unit-sphere manifold."""
    u_parts = [u.copy() for u in model.pack_u(x_cur, normalize=True)]
    offset = 0
    for p, Q_T in enumerate(ts.Q_T_list):
        d_p = Q_T.shape[1]
        if d_p > 0:
            du = Q_T @ step_xi[offset : offset + d_p]
            u_new = u_parts[p] + du
            nrm = float(np.linalg.norm(u_new))
            u_parts[p] = u_new / max(nrm, 1.0e-15)
            offset += d_p
    return model.unpack_u(u_parts)


def _xi_to_amb(ts: Any, vec_xi: np.ndarray) -> np.ndarray:
    """Lift flat horizontal tangent vector ``xi`` to ambient ``F_p``-basis flat vector."""
    parts: List[np.ndarray] = []
    for p, Q_T in enumerate(ts.Q_T_list):
        dim_fp = int(ts.u_parts[p].shape[0])
        if Q_T.shape[1] > 0:
            x0, x1 = int(ts.xi_off[p]), int(ts.xi_off[p + 1])
            parts.append(Q_T @ vec_xi[x0:x1])
        else:
            parts.append(np.zeros(dim_fp, dtype=float))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def _amb_to_xi(ts: Any, vec_amb: np.ndarray) -> np.ndarray:
    """Project ambient ``F_p``-basis flat vector onto current horizontal tangent coordinates ``xi``."""
    parts: List[np.ndarray] = []
    pos = 0
    for p, Q_T in enumerate(ts.Q_T_list):
        dim_fp = int(ts.u_parts[p].shape[0])
        vp = vec_amb[pos : pos + dim_fp]
        pos += dim_fp
        if Q_T.shape[1] > 0:
            parts.append(Q_T.T @ vp)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def _transport_amb_along_step(
    u_old_parts: Sequence[np.ndarray],
    step_amb: np.ndarray,
    vec_amb: np.ndarray,
) -> np.ndarray:
    """Parallel-transport ambient tangent vector ``vec_amb`` along spherical step ``step_amb``."""
    out = vec_amb.copy()
    pos = 0
    for up in u_old_parts:
        dim_fp = int(up.shape[0])
        dp = step_amb[pos : pos + dim_fp]
        vp = vec_amb[pos : pos + dim_fp]
        # Orthogonalize dp to u_old
        dp = dp - float(np.dot(up, dp)) * up
        theta = float(np.linalg.norm(dp))
        if theta > 1.0e-15:
            d_hat = dp / theta
            coef = float(np.dot(d_hat, vp))
            out[pos : pos + dim_fp] = vp - coef * (
                math.sin(theta) * up + (1.0 - math.cos(theta)) * d_hat
            )
        pos += dim_fp
    return out


def _solve_exact_tr_subproblem(
    g: np.ndarray,
    B: np.ndarray,
    r_trust: float,
) -> Tuple[np.ndarray, float]:
    """Solve ``min_{||p|| <= r} g^T p + 0.5 p^T B p`` via symmetric eigendecomposition."""
    B_sym = 0.5 * (B + B.T)
    w, Q = np.linalg.eigh(B_sym)
    gq = Q.T @ g
    w_min = float(w[0])
    if w_min > 1.0e-8:
        p_newt = -Q @ (gq / w)
        if float(np.linalg.norm(p_newt)) <= r_trust:
            pred = -float(np.dot(g, p_newt) + 0.5 * np.dot(p_newt, B_sym @ p_newt))
            return p_newt, max(pred, 1.0e-14)
    # Secular root: find lam > max(0, -w_min) such that ||Q @ (gq / (w + lam))|| == r_trust
    g_norm = float(np.linalg.norm(gq))
    if g_norm < 1.0e-15 or r_trust <= 0.0:
        return np.zeros_like(g), 1.0e-14
    lo = max(0.0, -w_min) + 1.0e-10
    hi = max(lo * 2.0, g_norm / r_trust - w_min + 1.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        nrm = float(np.linalg.norm(gq / (w + mid)))
        if nrm > r_trust:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12 * max(1.0, hi):
            break
    lam = 0.5 * (lo + hi)
    p = -Q @ (gq / (w + lam))
    p_nrm = float(np.linalg.norm(p))
    if p_nrm > r_trust and p_nrm > 1.0e-15:
        p = p * (r_trust / p_nrm)
    pred = -float(np.dot(g, p) + 0.5 * np.dot(p, B_sym @ p))
    return p, max(pred, 1.0e-14)


def run_masked_trust_region(
    model: Any,
    x0: np.ndarray,
    eval_fn: Callable[[np.ndarray, Optional[Dict[str, Any]], bool], Dict[str, Any]],
    *,
    config: Optional[MaskedTrustRegionConfig] = None,
    x_anchor: Optional[np.ndarray] = None,
) -> MaskedTrustRegionResult:
    """Run safeguarded Riemannian trust-region optimization on ``MaskedVB`` horizontal tangent space.

    ``eval_fn(x, prev_state, need_grad)`` must return a dict containing:
      - ``e_tot_ha`` (float): total objective energy (e.g. ``E_CAS + E_PT2`` or ``E_MC_PDFT``)
      - ``e_ref_ha`` (float): reference VB-CAS energy ``E_CAS``
      - ``g_xi`` (np.ndarray, required when ``need_grad=True``): horizontal tangent gradient
      - ``tangent`` (HorizontalTangentSpace, required when ``need_grad=True``)
      - Optional: ``diag_hess_blocks`` (preferred: list of ``(evals, evecs)`` spectral
        block-Fock preconditioner tuples per orbital tangent block, gauge-invariant under
        ``Q_T -> Q_T R``), ``diag_hess`` (legacy 1D diagonal fallback of length ``len(g_xi)``),
        ``min_denom_ha`` (float),
        ``max_amp`` (float), ``ci_vec`` (np.ndarray), ``D_tot_ao`` (np.ndarray),
        ``amp_diff`` (float, max amplitude change vs previous step).
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else MaskedTrustRegionConfig()
    x_ref_anchor = np.asarray(x0 if x_anchor is None else x_anchor, dtype=float).copy()
    x_cur = np.asarray(x0, dtype=float).copy()

    n_evals = 0
    t_ev0 = time.perf_counter()
    state_0 = eval_fn(x_cur, None, True)
    iter0_wall_s = float(time.perf_counter() - t_ev0)
    final_rejected_wall_s = 0.0
    n_evals += 1

    e_tot_0 = float(state_0["e_tot_ha"])
    e_ref_0 = float(state_0["e_ref_ha"])
    D_ao_0 = state_0.get("D_tot_ao", None)
    state_cur = state_0

    g_xi = np.asarray(state_cur["g_xi"], dtype=float)
    grad_0_l2 = float(np.linalg.norm(g_xi)) if g_xi.size else 0.0
    grad_l2 = grad_0_l2
    grad_inf = float(np.max(np.abs(g_xi))) if g_xi.size else 0.0

    r_trust = float(cfg.trust_radius)
    converged = False
    stop_reason = "max_iter"
    min_ci_ov = 1.0
    history: List[Dict[str, Any]] = []
    lbfgs_hist: List[Tuple[np.ndarray, np.ndarray]] = []
    B_bfgs: Optional[np.ndarray] = None

    if grad_inf <= cfg.gtol:
        converged = True
        stop_reason = "converged"

    n_iter_done = 0
    for it in range(int(cfg.max_iter)):
        if converged:
            break
        t_iter0 = time.perf_counter()
        g_xi = np.asarray(state_cur["g_xi"], dtype=float)
        ts = state_cur["tangent"]
        grad_l2 = float(np.linalg.norm(g_xi)) if g_xi.size else 0.0
        grad_inf = float(np.max(np.abs(g_xi))) if g_xi.size else 0.0
        if grad_inf <= cfg.gtol or grad_l2 < 1.0e-13:
            converged = True
            stop_reason = "converged"
            break

        # Base Hessian preconditioning (positive-definite floor).
        # Prefer gauge-invariant spectral block-Fock preconditioner (diag_hess_blocks) when
        # available: H_p = V_p diag(max(|evals_p|, floor)) V_p^T is invariant to orthogonal
        # rotations of the horizontal tangent basis Q_T (including degenerate SVD nullspaces).
        dh_blocks_raw = state_cur.get("diag_hess_blocks") if cfg.use_diag_precond else None
        h0_blocks: Optional[List[Tuple[int, int, np.ndarray, np.ndarray]]] = None
        if dh_blocks_raw is not None:
            _blocks: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
            _off = 0
            _ok = True
            for _ev, _vc in dh_blocks_raw:
                _ev_a = np.asarray(_ev, dtype=float)
                _vc_a = np.asarray(_vc, dtype=float)
                _dp = int(_ev_a.size)
                if _vc_a.shape != (_dp, _dp):
                    _ok = False
                    break
                _blocks.append((_off, _off + _dp, np.maximum(np.abs(_ev_a), float(cfg.diag_hess_floor)), _vc_a))
                _off += _dp
            if _ok and _off == g_xi.size and _off > 0:
                h0_blocks = _blocks

        def _apply_h0(vec: np.ndarray) -> np.ndarray:
            if h0_blocks is not None:
                out_v = np.empty_like(vec)
                for _i0, _i1, _ev_eff, _vc_a in h0_blocks:
                    out_v[_i0:_i1] = _vc_a @ (_ev_eff * (_vc_a.T @ vec[_i0:_i1]))
                return out_v
            return vec * dh_eff

        def _apply_h0_inv(vec: np.ndarray) -> np.ndarray:
            if h0_blocks is not None:
                out_v = np.empty_like(vec)
                for _i0, _i1, _ev_eff, _vc_a in h0_blocks:
                    out_v[_i0:_i1] = _vc_a @ ((_vc_a.T @ vec[_i0:_i1]) / _ev_eff)
                return out_v
            return vec * h0_diag

        def _build_h0_dense() -> np.ndarray:
            if h0_blocks is not None:
                H_d = np.zeros((g_xi.size, g_xi.size), dtype=float)
                for _i0, _i1, _ev_eff, _vc_a in h0_blocks:
                    H_d[_i0:_i1, _i0:_i1] = (_vc_a * _ev_eff[None, :]) @ _vc_a.T
                return 0.5 * (H_d + H_d.T)
            return np.diag(dh_eff)

        has_diag = cfg.use_diag_precond and (h0_blocks is not None or state_cur.get("diag_hess") is not None)
        if h0_blocks is not None:
            dh_eff = np.ones_like(g_xi)
            h0_diag = np.ones_like(g_xi)
            p_diag = -_apply_h0_inv(g_xi)
            base_step_type = "diag_precond"
        elif has_diag:
            dh = np.asarray(state_cur["diag_hess"], dtype=float)
            if dh.shape == g_xi.shape:
                dh_eff = np.maximum(np.abs(dh), float(cfg.diag_hess_floor))
                h0_diag = 1.0 / dh_eff
                p_diag = -g_xi * h0_diag
                base_step_type = "diag_precond"
            else:
                has_diag = False
                dh_eff = np.ones_like(g_xi)
                h0_diag = np.ones_like(g_xi)
                p_diag = -g_xi
                base_step_type = "steepest"
        else:
            dh_eff = np.ones_like(g_xi)
            h0_diag = np.ones_like(g_xi)
            p_diag = -g_xi
            base_step_type = "steepest"

        step_type = base_step_type
        p_dir = p_diag
        if cfg.use_full_bfgs and g_xi.size <= 1000:
            if B_bfgs is None or B_bfgs.shape != (g_xi.size, g_xi.size):
                B_bfgs = _build_h0_dense()
            step_type = "full_bfgs"
        elif cfg.use_lbfgs and lbfgs_hist:
            proj_pairs: List[Tuple[np.ndarray, np.ndarray, float]] = []
            for s_amb, y_amb in lbfgs_hist:
                s_k = _amb_to_xi(ts, s_amb)
                y_k = _amb_to_xi(ts, y_amb)
                sy = float(np.dot(s_k, y_k))
                sn = float(np.linalg.norm(s_k))
                yn = float(np.linalg.norm(y_k))
                if sy > 1.0e-10 * sn * yn:
                    proj_pairs.append((s_k, y_k, 1.0 / sy))
            if proj_pairs:
                q = g_xi.copy()
                m_pairs = len(proj_pairs)
                alpha_buf = [0.0] * m_pairs
                for idx_p in range(m_pairs - 1, -1, -1):
                    s_k, y_k, rho_k = proj_pairs[idx_p]
                    a_k = rho_k * float(np.dot(s_k, q))
                    alpha_buf[idx_p] = a_k
                    q = q - a_k * y_k
                s_last, y_last, _ = proj_pairs[-1]
                y_h0_y = float(np.dot(y_last, _apply_h0_inv(y_last)))
                gamma = float(np.dot(s_last, y_last)) / max(y_h0_y, 1.0e-30)
                gamma = min(max(gamma, 1.0e-4), 1.0e4)
                r_vec = gamma * _apply_h0_inv(q)
                for idx_p in range(m_pairs):
                    s_k, y_k, rho_k = proj_pairs[idx_p]
                    b_k = rho_k * float(np.dot(y_k, r_vec))
                    r_vec = r_vec + (alpha_buf[idx_p] - b_k) * s_k
                p_cand = -r_vec
                cand_norm = float(np.linalg.norm(p_cand))
                g_dot_p = float(np.dot(g_xi, p_cand))
                if math.isfinite(g_dot_p) and cand_norm > 1.0e-15 and g_dot_p < -1.0e-14 * grad_l2 * cand_norm:
                    p_dir = p_cand
                    step_type = "lbfgs"
                else:
                    lbfgs_hist.clear()
                    p_dir = p_diag
                    step_type = base_step_type
            else:
                lbfgs_hist.clear()

        p_norm = float(np.linalg.norm(p_dir))
        if p_norm < 1.0e-15:
            converged = True
            stop_reason = "converged"
            break

        accepted = False
        last_reject_reason = "trust_radius_collapsed"
        iter_reject_reasons: List[str] = []
        r_trust_iter_start = r_trust
        while True:
            while r_trust >= cfg.trust_radius_min:
                if step_type == "full_bfgs" and B_bfgs is not None:
                    step_xi, pred_red = _solve_exact_tr_subproblem(g_xi, B_bfgs, r_trust)
                    step_norm = float(np.linalg.norm(step_xi))
                else:
                    scale = min(1.0, r_trust / p_norm)
                    step_xi = scale * p_dir
                    step_norm = float(np.linalg.norm(step_xi))
                    # Predicted linear/quadratic decrease q_k(step)
                    if step_type == "lbfgs":
                        pred_red = max(
                            -(scale - 0.5 * scale * scale) * float(np.dot(g_xi, p_dir)),
                            1.0e-14,
                        )
                    elif has_diag:
                        pred_red = -float(np.dot(g_xi, step_xi) + 0.5 * np.dot(_apply_h0(step_xi), step_xi))
                    else:
                        pred_red = -float(np.dot(g_xi, step_xi))
                    pred_red = max(pred_red, 1.0e-14)

                x_try = retract_masked_step(model, x_cur, ts, step_xi)

                # Interpretability rotation guard (check before expensive eval)
                max_rot_try, _, _ = compute_orbital_rotation_drift(model, x_ref_anchor, x_try)
                if max_rot_try > cfg.max_orb_rotation_rad:
                    last_reject_reason = "interpretability_rotation_guard"
                    iter_reject_reasons.append(last_reject_reason)
                    r_trust *= 0.5
                    continue

                trial = eval_fn(x_try, state_cur, False)
                n_evals += 1

                e_try = float(trial["e_tot_ha"])
                e_ref_try = float(trial["e_ref_ha"])
                min_d_try = float(trial.get("min_denom_ha", 1.0))
                max_a_try = float(trial.get("max_amp", 0.0))

                # Check safeguards
                if min_d_try > 0.0 and min_d_try < cfg.denom_min:
                    last_reject_reason = "denom_guard"
                    iter_reject_reasons.append(last_reject_reason)
                    r_trust *= 0.5
                    continue
                if max_a_try > cfg.t_max:
                    last_reject_reason = "amp_guard"
                    iter_reject_reasons.append(last_reject_reason)
                    r_trust *= 0.5
                    continue
                if (e_ref_try - e_ref_0) > cfg.max_ref_rise_ha:
                    last_reject_reason = "ref_rise_guard"
                    iter_reject_reasons.append(last_reject_reason)
                    r_trust *= 0.5
                    continue

                # CI state-overlap root-flipping guard
                ci_prev = state_cur.get("ci_vec")
                ci_try = trial.get("ci_vec")
                ci_ov = 1.0
                if ci_prev is not None and ci_try is not None and ci_prev.shape == ci_try.shape:
                    ci_ov = abs(float(np.sum(ci_prev * ci_try)))
                    if ci_ov < cfg.min_ci_overlap:
                        last_reject_reason = "root_flip_guard"
                        iter_reject_reasons.append(last_reject_reason)
                        r_trust *= 0.5
                        continue

                actual_red = float(state_cur["e_tot_ha"] - e_try)
                rho = actual_red / pred_red

                if actual_red < -1.0e-10:
                    last_reject_reason = "energy_increase"
                    iter_reject_reasons.append(last_reject_reason)
                    r_trust *= 0.5
                    continue

                # Accept step and compute gradient at new point
                need_transport = bool(cfg.use_lbfgs or cfg.use_full_bfgs)
                g_old_amb = _xi_to_amb(ts, g_xi) if need_transport else None
                step_amb = _xi_to_amb(ts, step_xi) if need_transport else None
                u_old_parts = [u.copy() for u in ts.u_parts] if need_transport else None

                x_cur = x_try
                state_cur = eval_fn(x_cur, state_cur, True)
                n_evals += 1
                if ci_ov < min_ci_ov:
                    min_ci_ov = ci_ov
                n_iter_done += 1
                accepted = True

                # Update trust radius via Fletcher ratio
                if rho < cfg.tr_shrink_rho:
                    r_trust = max(cfg.trust_radius_min, cfg.tr_shrink_factor * r_trust)
                elif rho > cfg.tr_grow_rho and (
                    (not cfg.tr_grow_require_boundary) or abs(step_norm - r_trust) <= 1.0e-8
                ):
                    r_trust = min(cfg.trust_radius_max, cfg.tr_grow_factor * r_trust)

                g_new = np.asarray(state_cur["g_xi"], dtype=float)
                grad_l2 = float(np.linalg.norm(g_new)) if g_new.size else 0.0
                grad_inf = float(np.max(np.abs(g_new))) if g_new.size else 0.0
                amp_diff = float(state_cur.get("amp_diff", 0.0))

                if cfg.use_full_bfgs and B_bfgs is not None and g_old_amb is not None and step_amb is not None and u_old_parts is not None:
                    ts_new = state_cur["tangent"]
                    s_trans_amb = _transport_amb_along_step(u_old_parts, step_amb, step_amb)
                    g_old_trans_amb = _transport_amb_along_step(u_old_parts, step_amb, g_old_amb)
                    g_new_amb = _xi_to_amb(ts_new, g_new)
                    y_new_amb = g_new_amb - g_old_trans_amb
                    s_k = _amb_to_xi(ts_new, s_trans_amb)
                    y_k = _amb_to_xi(ts_new, y_new_amb)
                    if B_bfgs.shape == (s_k.size, s_k.size):
                        # Gauge-transport B_bfgs from old tangent basis Q_T_old to new Q_T_new
                        n_xi = s_k.size
                        U_tr = np.zeros((n_xi, n_xi), dtype=float)
                        ok_tr = True
                        for p_i, (q_old, q_new) in enumerate(zip(ts.Q_T_list, ts_new.Q_T_list)):
                            d_o = q_old.shape[1]
                            d_n = q_new.shape[1]
                            if d_o != d_n:
                                ok_tr = False
                                break
                            if d_o > 0:
                                o0, o1 = int(ts.xi_off[p_i]), int(ts.xi_off[p_i + 1])
                                n0, n1 = int(ts_new.xi_off[p_i]), int(ts_new.xi_off[p_i + 1])
                                # Polar orthogonalization of Q_new^T Q_old gives exact isometric transport
                                M_p = q_new.T @ q_old
                                u_s, _, vt_s = np.linalg.svd(M_p, full_matrices=False)
                                U_tr[n0:n1, o0:o1] = u_s @ vt_s
                        if ok_tr:
                            B_bfgs = U_tr @ B_bfgs @ U_tr.T
                            B_bfgs = 0.5 * (B_bfgs + B_bfgs.T)
                        else:
                            B_bfgs = _build_h0_dense()
                        Bs = B_bfgs @ s_k
                        sBs = float(np.dot(s_k, Bs))
                        sy = float(np.dot(s_k, y_k))
                        if sBs > 1.0e-14:
                            # Powell damping preserves SPD curvature on non-convex / stiff regions
                            theta = 1.0 if sy >= 0.2 * sBs else (0.8 * sBs) / max(sBs - sy, 1.0e-14)
                            y_bar = theta * y_k + (1.0 - theta) * Bs
                            sy_bar = float(np.dot(s_k, y_bar))
                            if sy_bar > 1.0e-14:
                                B_bfgs = B_bfgs - np.outer(Bs, Bs) / sBs + np.outer(y_bar, y_bar) / sy_bar
                                B_bfgs = 0.5 * (B_bfgs + B_bfgs.T)
                elif cfg.use_lbfgs and g_old_amb is not None and step_amb is not None and u_old_parts is not None:
                    ts_new = state_cur["tangent"]
                    # Transport prior L-BFGS pairs and update secant pair
                    new_hist: List[Tuple[np.ndarray, np.ndarray]] = []
                    for s_h, y_h in lbfgs_hist:
                        new_hist.append((
                            _transport_amb_along_step(u_old_parts, step_amb, s_h),
                            _transport_amb_along_step(u_old_parts, step_amb, y_h),
                        ))
                    s_trans_amb = _transport_amb_along_step(u_old_parts, step_amb, step_amb)
                    g_old_trans_amb = _transport_amb_along_step(u_old_parts, step_amb, g_old_amb)
                    g_new_amb = _xi_to_amb(ts_new, g_new)
                    y_new_amb = g_new_amb - g_old_trans_amb
                    s_check = _amb_to_xi(ts_new, s_trans_amb)
                    y_check = _amb_to_xi(ts_new, y_new_amb)
                    sy_new = float(np.dot(s_check, y_check))
                    if sy_new > 1.0e-10 * float(np.linalg.norm(s_check)) * float(np.linalg.norm(y_check)):
                        new_hist.append((s_trans_amb, y_new_amb))
                    max_m = max(1, int(cfg.lbfgs_memory))
                    lbfgs_hist = new_hist[-max_m:]

                history.append({
                    "iter": n_iter_done,
                    "e_tot_ha": float(state_cur["e_tot_ha"]),
                    "e_ref_ha": float(state_cur["e_ref_ha"]),
                    "delta_e_step_ha": float(-actual_red),
                    "grad_norm_l2": grad_l2,
                    "grad_norm_inf": grad_inf,
                    "step_norm": step_norm,
                    "trust_radius": r_trust,
                    "rho": float(rho),
                    "min_denom_ha": float(state_cur.get("min_denom_ha", 0.0)),
                    "max_amp": float(state_cur.get("max_amp", 0.0)),
                    "ci_overlap": float(ci_ov),
                    "max_orb_rotation_rad": float(max_rot_try),
                    "n_rejects": len(iter_reject_reasons),
                    "reject_reasons": list(iter_reject_reasons),
                    "step_type": step_type,
                    "iter_wall_time_s": float(time.perf_counter() - t_iter0),
                })

                if abs(actual_red) <= cfg.etol and (grad_inf <= cfg.gtol or amp_diff <= cfg.ttol):
                    converged = True
                    stop_reason = "converged"
                break

            if not accepted and step_type in ("lbfgs", "full_bfgs"):
                # Reset quasi-Newton curvature memory and retry this iteration along safe diagonal/steepest direction
                lbfgs_hist.clear()
                B_bfgs = None
                p_dir = p_diag
                p_norm = float(np.linalg.norm(p_dir))
                step_type = base_step_type
                r_trust = r_trust_iter_start
                if p_norm < 1.0e-15:
                    break
                continue
            break

        if not accepted:
            stop_reason = last_reject_reason
            final_rejected_wall_s = float(time.perf_counter() - t_iter0)
            break

    if converged:
        stop_category = "converged"
    elif stop_reason == "max_iter":
        stop_category = "max_iter"
    else:
        stop_category = "safeguard_stop"

    max_rot, rms_rot, mask_leak = compute_orbital_rotation_drift(model, x_ref_anchor, x_cur)
    D_ao_cur = state_cur.get("D_tot_ao", None)
    if D_ao_0 is not None and D_ao_cur is not None:
        max_pop_drift = compute_lowdin_population_drift(
            np.asarray(model.ints.S, dtype=float),
            np.asarray(model.ints.atom_of, dtype=int),
            D_ao_0,
            D_ao_cur,
        )
    else:
        max_pop_drift = 0.0

    return MaskedTrustRegionResult(
        x_opt=x_cur,
        e_tot_0_ha=e_tot_0,
        e_tot_ha=float(state_cur["e_tot_ha"]),
        e_ref_0_ha=e_ref_0,
        e_ref_ha=float(state_cur["e_ref_ha"]),
        delta_e_tot_ha=float(state_cur["e_tot_ha"] - e_tot_0),
        delta_e_ref_ha=float(state_cur["e_ref_ha"] - e_ref_0),
        converged=bool(converged),
        stop_reason=str(stop_reason),
        n_iter=int(n_iter_done),
        n_evals=int(n_evals),
        grad_norm_l2=float(grad_l2),
        grad_norm_inf=float(grad_inf),
        grad_0_norm_l2=float(grad_0_l2),
        max_orb_rotation_rad=float(max_rot),
        rms_orb_rotation_rad=float(rms_rot),
        max_pop_drift_e=float(max_pop_drift),
        mask_leakage=float(mask_leak),
        min_denom_ha=float(state_cur.get("min_denom_ha", 0.0)),
        max_amp=float(state_cur.get("max_amp", 0.0)),
        min_ci_overlap_seen=float(min_ci_ov),
        wall_time_s=float(time.perf_counter() - t0),
        stop_category=stop_category,
        iter0_wall_time_s=float(iter0_wall_s),
        final_rejected_iter_wall_time_s=float(final_rejected_wall_s),
        final_state=state_cur,
        history=history,
    )
