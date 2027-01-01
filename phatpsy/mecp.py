"""Harvey (1998) projected-gradient Minimum Energy Crossing Point (MECP) optimizer.

Locates the lowest-energy point on the crossing seam ``E_1(R) = E_2(R)`` between
two electronic sheets (e.g. diabatic or forward/reverse-seeded localized VB /
OO-MC-PDFT sheets) without forcing a single-sheet NEB band across a seam.

Reference:
    J. N. Harvey, M. Aschi, H. Schwarz, and W. Koch,
    *Theor. Chem. Acc.* **99**, 95–99 (1998).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class HarveyMECPConfig:
    """Configuration for Harvey projected-gradient MECP optimization."""

    max_iterations: int = 25
    energy_diff_tol_ha: float = 1.0e-4
    tangent_grad_tol_ha_bohr: float = 1.0e-3
    max_step_bohr: float = 0.08
    initial_hessian_diag: float = 0.25
    seam_step_damping: float = 1.0
    min_diff_grad_norm: float = 1.0e-8
    seam_priority_tol_ha: float = 0.0
    secant_seam_damping: bool = False


@dataclass
class MECPResult:
    """Result of a Harvey projected-gradient MECP search."""

    converged: bool
    stop_reason: str
    n_iterations: int
    x_mecp: np.ndarray
    e1_ha: float
    e2_ha: float
    energy_diff_ha: float
    g1: np.ndarray
    g2: np.ndarray
    g_tangent: np.ndarray
    tangent_grad_inf: float
    tangent_grad_l2: float
    seam_normal: np.ndarray
    history: List[Dict[str, Any]] = field(default_factory=list)
    diabatic_series: Optional[Any] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "converged": bool(self.converged),
            "stop_reason": str(self.stop_reason),
            "n_iterations": int(self.n_iterations),
            "x_mecp": [float(v) for v in self.x_mecp],
            "e1_ha": float(self.e1_ha),
            "e2_ha": float(self.e2_ha),
            "energy_diff_ha": float(self.energy_diff_ha),
            "abs_energy_diff_ha": float(abs(self.energy_diff_ha)),
            "tangent_grad_inf": float(self.tangent_grad_inf),
            "tangent_grad_l2": float(self.tangent_grad_l2),
            "g1": [float(v) for v in self.g1],
            "g2": [float(v) for v in self.g2],
            "g_tangent": [float(v) for v in self.g_tangent],
            "seam_normal": [float(v) for v in self.seam_normal],
            "history": list(self.history),
        }
        if self.diabatic_series is not None:
            from phatpsy.diabatic_series import attach_diabatic_series

            attach_diabatic_series(out, self.diabatic_series)
        return out


def harvey_projected_gradient(
    e1: float,
    g1: np.ndarray,
    e2: float,
    g2: np.ndarray,
    *,
    min_diff_grad_norm: float = 1.0e-8,
) -> Dict[str, Any]:
    """Compute Harvey (1998) seam-normal, seam-tangent, and difference-closing vectors.

    Returns a dict with:
      - ``delta_e``: ``e1 - e2`` (Ha)
      - ``x1``: difference gradient ``g1 - g2`` (Ha/Bohr)
      - ``x1_norm``: ``||g1 - g2||_2``
      - ``x1_hat``: unit seam-normal vector ``x1 / ||x1||``
      - ``g_tangent``: seam-tangent gradient ``(I - x1_hat x1_hat^T) g1``
      - ``f_seam``: Harvey difference-closing gradient ``2 * (e1 - e2) * x1_hat``
      - ``g_eff``: composite Harvey gradient ``f_seam + g_tangent``
      - ``newton_seam_step``: exact linearized seam-closing step ``-(e1 - e2) / ||x1|| * x1_hat``
    """
    g1_a = np.asarray(g1, dtype=float).ravel()
    g2_a = np.asarray(g2, dtype=float).ravel()
    delta_e = float(e1 - e2)
    x1 = g1_a - g2_a
    x1_norm = float(np.linalg.norm(x1))
    if x1_norm < min_diff_grad_norm:
        x1_hat = np.zeros_like(x1)
        g_tangent = 0.5 * (g1_a + g2_a)
        f_seam = np.zeros_like(x1)
        newton_seam_step = np.zeros_like(x1)
    else:
        x1_hat = x1 / x1_norm
        # Exact projection: (I - x1_hat x1_hat^T) g1 == (I - x1_hat x1_hat^T) g2
        g_tangent = g1_a - float(np.dot(g1_a, x1_hat)) * x1_hat
        f_seam = 2.0 * delta_e * x1_hat
        newton_seam_step = -(delta_e / x1_norm) * x1_hat

    return {
        "delta_e": delta_e,
        "x1": x1,
        "x1_norm": x1_norm,
        "x1_hat": x1_hat,
        "g_tangent": g_tangent,
        "f_seam": f_seam,
        "g_eff": f_seam + g_tangent,
        "newton_seam_step": newton_seam_step,
    }


def find_mecp(
    x0: np.ndarray,
    eval_two_sheets: Callable[[np.ndarray, int], Tuple[float, np.ndarray, float, np.ndarray]],
    config: Optional[HarveyMECPConfig] = None,
    *,
    callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> MECPResult:
    """Locate the Minimum Energy Crossing Point (MECP) via Harvey projected-gradient BFGS.

    Parameters
    ----------
    x0 : np.ndarray
        Initial free-coordinate vector (Bohr), shape ``(n_dof,)``.
    eval_two_sheets : callable
        ``eval_two_sheets(x, iteration) -> (e1, g1, e2, g2)`` in atomic units.
    config : HarveyMECPConfig, optional
        Convergence thresholds and step parameters.
    callback : callable, optional
        Optional per-iteration hook receiving the history entry dict.
    """
    cfg = config or HarveyMECPConfig()
    x = np.asarray(x0, dtype=float).ravel().copy()
    n = x.size

    # Inverse Hessian approximation for the tangent subspace (initialized to I / h0)
    H_inv = np.eye(n, dtype=float) / max(float(cfg.initial_hessian_diag), 1.0e-6)
    prev_x: Optional[np.ndarray] = None
    prev_g_tan: Optional[np.ndarray] = None
    prev_abs_de: Optional[float] = None
    prev_delta_e: Optional[float] = None
    prev_x1_hat: Optional[np.ndarray] = None
    prev_dx: Optional[np.ndarray] = None
    eff_seam_slope: Optional[float] = None
    backtracks = 0
    history: List[Dict[str, Any]] = []

    converged = False
    stop_reason = "max_iterations"
    e1 = e2 = 0.0
    g1 = np.zeros(n, dtype=float)
    g2 = np.zeros(n, dtype=float)
    proj: Dict[str, Any] = {}

    for it in range(1, cfg.max_iterations + 1):
        e1, g1, e2, g2 = eval_two_sheets(x, it)
        g1 = np.asarray(g1, dtype=float).ravel()
        g2 = np.asarray(g2, dtype=float).ravel()
        proj = harvey_projected_gradient(e1, g1, e2, g2, min_diff_grad_norm=cfg.min_diff_grad_norm)

        g_tan = proj["g_tangent"]
        x1_hat = proj["x1_hat"]
        abs_de = abs(float(proj["delta_e"]))
        tan_inf = float(np.max(np.abs(g_tan))) if n > 0 else 0.0
        tan_l2 = float(np.linalg.norm(g_tan))

        # Seam-blowup backtrack guard: if a step jumped far off a near-seam point, halve the step
        if (
            prev_x is not None
            and prev_dx is not None
            and prev_abs_de is not None
            and abs_de > max(4.0 * prev_abs_de, 1.0e-2)
            and backtracks < 2
            and it < cfg.max_iterations
        ):
            backtracks += 1
            prev_dx = 0.5 * prev_dx
            history.append(
                {
                    "iter": it,
                    "x": [float(v) for v in x],
                    "e1_ha": float(e1),
                    "e2_ha": float(e2),
                    "delta_e_ha": float(proj["delta_e"]),
                    "abs_delta_e_ha": float(abs_de),
                    "diff_grad_norm": float(proj["x1_norm"]),
                    "tangent_grad_inf": float(tan_inf),
                    "tangent_grad_l2": float(tan_l2),
                    "backtracked": True,
                }
            )
            if callback is not None:
                callback(history[-1])
            H_inv = np.eye(n, dtype=float) / max(float(cfg.initial_hessian_diag), 1.0e-6)
            x = prev_x + prev_dx
            continue

        backtracks = 0
        rec = {
            "iter": it,
            "x": [float(v) for v in x],
            "e1_ha": float(e1),
            "e2_ha": float(e2),
            "delta_e_ha": float(proj["delta_e"]),
            "abs_delta_e_ha": float(abs_de),
            "diff_grad_norm": float(proj["x1_norm"]),
            "tangent_grad_inf": float(tan_inf),
            "tangent_grad_l2": float(tan_l2),
            "backtracked": False,
        }
        history.append(rec)
        if callback is not None:
            callback(rec)

        if abs_de <= cfg.energy_diff_tol_ha and tan_inf <= cfg.tangent_grad_tol_ha_bohr:
            converged = True
            stop_reason = "converged"
            break

        if it == cfg.max_iterations:
            break

        # Damped BFGS update on the seam-tangent gradient
        if prev_x is not None and prev_g_tan is not None:
            s = x - prev_x
            y = g_tan - prev_g_tan
            sy = float(np.dot(s, y))
            if sy > 1.0e-12:
                rho_inv = 1.0 / sy
                I_mat = np.eye(n, dtype=float)
                V = I_mat - rho_inv * np.outer(s, y)
                H_inv = V @ H_inv @ V.T + rho_inv * np.outer(s, s)
            else:
                # Reset if tangent curvature is non-positive
                H_inv = np.eye(n, dtype=float) / max(float(cfg.initial_hessian_diag), 1.0e-6)

        # Adaptive secant seam-slope update when relaxed seam is stiffer than frozen-orbital ||g1 - g2||
        cur_delta_e = float(proj["delta_e"])
        if (
            cfg.secant_seam_damping
            and prev_x is not None
            and prev_delta_e is not None
            and prev_x1_hat is not None
            and proj["x1_norm"] >= cfg.min_diff_grad_norm
        ):
            s_vec = x - prev_x
            seam_disp = float(np.dot(s_vec, prev_x1_hat))
            if abs(seam_disp) >= 1.0e-4:
                # Positive directional derivative of delta_e along x1_hat
                d_de = cur_delta_e - prev_delta_e
                sec_slope = d_de / seam_disp
                if sec_slope > proj["x1_norm"]:
                    if eff_seam_slope is None:
                        eff_seam_slope = float(sec_slope)
                    else:
                        eff_seam_slope = 0.5 * eff_seam_slope + 0.5 * float(sec_slope)
                elif prev_delta_e * cur_delta_e < 0.0:
                    # Sign flip across seam: guard against oscillation by halving effective step
                    base_slope = eff_seam_slope if eff_seam_slope is not None else proj["x1_norm"]
                    eff_seam_slope = max(base_slope, abs(d_de) / abs(seam_disp))

        # Split step: exact linearized (or secant-adapted) seam-closing + BFGS seam-tangent step
        if (
            cfg.secant_seam_damping
            and eff_seam_slope is not None
            and eff_seam_slope > proj["x1_norm"]
            and proj["x1_norm"] >= cfg.min_diff_grad_norm
        ):
            dx_seam = -(cur_delta_e / eff_seam_slope) * x1_hat
            # Respect explicit seam_step_damping cap
            damped_newton = float(cfg.seam_step_damping) * proj["newton_seam_step"]
            if float(np.linalg.norm(dx_seam)) > float(np.linalg.norm(damped_newton)):
                dx_seam = damped_newton
        else:
            dx_seam = float(cfg.seam_step_damping) * proj["newton_seam_step"]

        raw_tan = -(H_inv @ g_tan)
        if float(np.dot(raw_tan, g_tan)) >= 0.0:
            raw_tan = -g_tan / max(float(cfg.initial_hessian_diag), 1.0e-6)
        # Keep tangent step strictly orthogonal to seam normal x1_hat
        if proj["x1_norm"] >= cfg.min_diff_grad_norm:
            dx_tan = raw_tan - float(np.dot(raw_tan, x1_hat)) * x1_hat
        else:
            dx_tan = raw_tan

        # Optionally damp tangent motion while off-seam so the optimizer locks onto the seam first
        if cfg.seam_priority_tol_ha > 0.0 and abs_de > cfg.seam_priority_tol_ha:
            dx_tan = 0.25 * dx_tan

        # Trust-radius clamping preserving seam-closing priority when off-seam
        seam_norm = float(np.linalg.norm(dx_seam))
        if seam_norm > cfg.max_step_bohr:
            dx = dx_seam * (cfg.max_step_bohr / seam_norm)
        else:
            dx = dx_seam + dx_tan
            dx_norm = float(np.linalg.norm(dx))
            if dx_norm > cfg.max_step_bohr:
                # Scale tangent component so ||dx_seam + alpha * dx_tan|| == max_step_bohr
                rem = float(np.sqrt(max(cfg.max_step_bohr ** 2 - seam_norm ** 2, 0.0)))
                tan_norm = float(np.linalg.norm(dx_tan))
                dx = dx_seam + (dx_tan * (rem / tan_norm) if tan_norm > 1.0e-14 else 0.0)

        rec["step_norm_bohr"] = float(np.linalg.norm(dx))
        if eff_seam_slope is not None:
            rec["eff_seam_slope"] = float(eff_seam_slope)
        prev_x = x.copy()
        prev_g_tan = g_tan.copy()
        prev_abs_de = abs_de
        prev_delta_e = cur_delta_e
        prev_x1_hat = x1_hat.copy()
        prev_dx = dx.copy()
        x = x + dx

    return MECPResult(
        converged=converged,
        stop_reason=stop_reason,
        n_iterations=len(history),
        x_mecp=x,
        e1_ha=float(e1),
        e2_ha=float(e2),
        energy_diff_ha=float(proj.get("delta_e", e1 - e2)),
        g1=g1,
        g2=g2,
        g_tangent=proj.get("g_tangent", np.zeros(n, dtype=float)),
        tangent_grad_inf=float(np.max(np.abs(proj.get("g_tangent", np.zeros(n))))) if n > 0 else 0.0,
        tangent_grad_l2=float(np.linalg.norm(proj.get("g_tangent", np.zeros(n)))),
        seam_normal=proj.get("x1_hat", np.zeros(n, dtype=float)),
        history=history,
    )


def trace_steepest_descent_path(
    x_start: np.ndarray,
    eval_sheet: Callable[[np.ndarray, int], Tuple[float, np.ndarray]],
    *,
    n_steps: int = 8,
    step_size_bohr: float = 0.06,
    grad_tol_ha_bohr: float = 1.0e-3,
    target_x: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Trace a damped steepest-descent path from the MECP on a single sheet (IRC substitute)."""
    x = np.asarray(x_start, dtype=float).ravel().copy()
    path: List[Dict[str, Any]] = []
    cur_step = float(step_size_bohr)
    prev_e: Optional[float] = None

    for step_idx in range(n_steps + 1):
        e_val, g_val = eval_sheet(x, step_idx)
        g_arr = np.asarray(g_val, dtype=float).ravel()
        g_norm = float(np.linalg.norm(g_arr))
        g_inf = float(np.max(np.abs(g_arr))) if g_arr.size else 0.0
        dist_target = float(np.linalg.norm(x - target_x)) if target_x is not None else None
        path.append(
            {
                "step": step_idx,
                "x": [float(v) for v in x],
                "energy_ha": float(e_val),
                "grad_norm_l2": g_norm,
                "grad_norm_inf": g_inf,
                "dist_to_target_bohr": dist_target,
            }
        )
        if g_inf <= grad_tol_ha_bohr or g_norm < 1.0e-12 or step_idx == n_steps:
            break
        if prev_e is not None and e_val > prev_e + 1.0e-6:
            cur_step *= 0.5
        prev_e = float(e_val)
        dx = -g_arr * min(cur_step / g_norm, 1.0)
        x = x + dx

    monotonic_drop = bool(len(path) >= 2 and path[-1]["energy_ha"] < path[0]["energy_ha"])
    return {
        "n_points": len(path),
        "e_start_ha": float(path[0]["energy_ha"]),
        "e_end_ha": float(path[-1]["energy_ha"]),
        "delta_e_ha": float(path[-1]["energy_ha"] - path[0]["energy_ha"]),
        "energy_lowered": monotonic_drop,
        "points": path,
    }


def make_sa_casscf_mecp_evaluator(
    deck: Any,
    root_i: int = 0,
    root_j: int = 1,
    *,
    quiet: bool = True,
    driver: Optional[Any] = None,
    warm_start: bool = True,
    compute_nacme: bool = False,
) -> Callable[[np.ndarray, int], Tuple[float, np.ndarray, float, np.ndarray]]:
    """Build a Harvey MECP two-sheet evaluator powered by one SA-CASSCF + SA-CPMCSCF solve per step.

    Maps a flattened free-atom Cartesian coordinate vector ``x`` (Bohr) to
    ``(e_i, g_i_free, e_j, g_j_free)`` using exact analytical SA-CPMCSCF root gradients.
    """
    import copy
    from phatpsy.vb_driver import LocalizedVBDriver

    base_deck = copy.deepcopy(deck)
    base_deck.ensure_atom_ids()
    base_deck.resolve_coordinates()
    free_atom_indices = [
        idx for idx, atom in enumerate(base_deck.geometry)
        if not atom.virtual and not atom.fixed
    ]
    if not free_atom_indices:
        raise ValueError("make_sa_casscf_mecp_evaluator requires at least one free (non-virtual) atom.")
    drv = driver if driver is not None else LocalizedVBDriver(quiet=quiet)
    warm_box: List[Optional[Any]] = [None]
    last_result: List[Optional[Dict[str, Any]]] = [None]

    def _eval(x: np.ndarray, _iteration: int) -> Tuple[float, np.ndarray, float, np.ndarray]:
        x_arr = np.asarray(x, dtype=float).ravel()
        expected = 3 * len(free_atom_indices)
        if x_arr.size != expected:
            raise ValueError(f"Expected coordinate vector of length {expected}, got {x_arr.size}.")
        step_deck = copy.deepcopy(base_deck)
        for k, a_idx in enumerate(free_atom_indices):
            step_deck.geometry[a_idx].xyz = x_arr[3 * k : 3 * k + 3].tolist()
        out = drv.sa_root_gradients_and_nacme(
            step_deck,
            roots=(int(root_i), int(root_j)),
            compute_nacme=bool(compute_nacme),
            nacme_pairs=([(int(root_i), int(root_j))] if compute_nacme else None),
            quiet=quiet,
            warm_orbitals=(warm_box[0] if warm_start else None),
        )
        if warm_start:
            st = out["state"]
            warm_box[0] = st.get("localized_orbitals_embedded", st.get("localized_orbitals"))
        last_result[0] = out
        e_roots = out["root_energies_ha"]
        ei = float(e_roots[int(root_i)])
        ej = float(e_roots[int(root_j)])
        gi_full = np.asarray(out["root_gradients"][int(root_i)], dtype=float)
        gj_full = np.asarray(out["root_gradients"][int(root_j)], dtype=float)
        gi_free = np.concatenate([gi_full[idx] for idx in free_atom_indices])
        gj_free = np.concatenate([gj_full[idx] for idx in free_atom_indices])
        return ei, gi_free, ej, gj_free

    _eval.free_atom_indices = free_atom_indices  # type: ignore[attr-defined]
    _eval.last_result = last_result  # type: ignore[attr-defined]
    return _eval
