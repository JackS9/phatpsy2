# phatpsy/neb.py
"""
Nudged Elastic Band (NEB) and Climbing-Image NEB (CI-NEB) for transition state
searching and minimum energy reaction pathway (MEP) optimization in PHATPSY 2.0.

Implements:
- Linear and internal coordinate pathway interpolation between reactant and product.
- Henkelman-Jónsson improved upwind tangent estimate.
- Decoupled parallel spring forces and perpendicular potential forces.
- Climbing-Image NEB (CI-NEB) for rigorous saddle-point / transition state convergence.
- QuickMin damped dynamics velocity-projection optimizer.
- Pathway energy barrier plotting and multi-frame XYZ / JSON export.
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Union, Callable, Sequence
import copy
import json
import math
import numpy as np

from phatpsy.schema import CalculationDeck, AtomConfig
from phatpsy.driver import PhatpsyDriver
from phatpsy.state import CalculationState


@dataclass
class NEBImage:
    """An intermediate geometry image along the elastic band."""
    index: int
    deck: CalculationDeck
    energy: float
    coordinates: List[List[float]]
    forces: Optional[np.ndarray] = None
    true_force: Optional[np.ndarray] = None
    spring_force: Optional[np.ndarray] = None
    tangent: Optional[np.ndarray] = None
    state: Optional[CalculationState] = None
    is_climbing: bool = False


@dataclass
class NEBResult:
    """Result of a Nudged Elastic Band reaction pathway calculation."""
    converged: bool
    num_iterations: int
    images: List[CalculationDeck]
    energies: List[float]
    path_distances: List[float]
    barrier_forward: float
    barrier_reverse: float
    reaction_energy: float
    transition_state_index: int
    transition_state_deck: CalculationDeck
    transition_state_energy: float
    climbing_image_enabled: bool
    trajectory_energies: List[List[float]] = field(default_factory=list)
    final_states: List[Optional[CalculationState]] = field(default_factory=list, repr=False)
    final_max_force: Optional[float] = None
    sheet_guard_report: Optional[Dict[str, Any]] = None
    diabatic_series: Optional[Any] = None

    @property
    def barrier_forward_kcal(self) -> float:
        """Forward activation barrier in kcal/mol (1 Hartree = 627.509474 kcal/mol)."""
        return self.barrier_forward * 627.509474

    @property
    def barrier_reverse_kcal(self) -> float:
        """Reverse activation barrier in kcal/mol."""
        return self.barrier_reverse * 627.509474

    @property
    def reaction_energy_kcal(self) -> float:
        """Reaction energy in kcal/mol."""
        return self.reaction_energy * 627.509474

    def to_dict(self) -> Dict[str, Any]:
        """Converts NEB result to a JSON-serializable dictionary."""
        out: Dict[str, Any] = {
            "converged": bool(self.converged),
            "num_iterations": int(self.num_iterations),
            "climbing_image_enabled": bool(self.climbing_image_enabled),
            "transition_state_index": int(self.transition_state_index),
            "transition_state_energy": round(float(self.transition_state_energy), 8),
            "barrier_forward_hartree": round(float(self.barrier_forward), 8),
            "barrier_forward_kcal": round(float(self.barrier_forward_kcal), 4),
            "barrier_reverse_hartree": round(float(self.barrier_reverse), 8),
            "barrier_reverse_kcal": round(float(self.barrier_reverse_kcal), 4),
            "reaction_energy_hartree": round(float(self.reaction_energy), 8),
            "reaction_energy_kcal": round(float(self.reaction_energy_kcal), 4),
            "path_distances_bohr": [round(float(d), 6) for d in self.path_distances],
            "energies_hartree": [round(float(e), 8) for e in self.energies],
            "relative_energies_kcal": [
                round(float((e - self.energies[0]) * 627.509474), 4) for e in self.energies
            ],
            "images": [
                {
                    "index": i,
                    "energy": round(float(self.energies[i]), 8),
                    "is_transition_state": (i == self.transition_state_index),
                    "atoms": [
                        {
                            "element": a.element,
                            "xyz": [round(float(c), 6) for c in a.xyz],
                            "fixed": bool(a.fixed),
                            "virtual": bool(a.virtual),
                        }
                        for a in deck.atoms
                    ],
                }
                for i, deck in enumerate(self.images)
            ],
        }
        if self.sheet_guard_report is not None:
            out["sheet_guard_report"] = self.sheet_guard_report
        if self.diabatic_series is not None:
            from phatpsy.diabatic_series import attach_diabatic_series

            attach_diabatic_series(out, self.diabatic_series)
        return out

    def save_json(self, filepath: Union[str, Path]) -> None:
        """Saves NEB results and pathway data to a JSON file."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_xyz(self, filepath: Union[str, Path]) -> None:
        """
        Saves the entire reaction pathway as a multi-frame standard XYZ file.
        Each frame includes the image index and energy in the comment line.
        """
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        BOHR_TO_ANG = 0.529177210903
        lines = []
        for i, deck in enumerate(self.images):
            atoms = deck.atoms
            lines.append(str(len(atoms)))
            e_rel_kcal = (self.energies[i] - self.energies[0]) * 627.509474
            tag = " [Transition State]" if i == self.transition_state_index else ""
            lines.append(
                f"Image {i:2d} | Energy = {self.energies[i]:.8f} Hartree | DeltaE = {e_rel_kcal:+.2f} kcal/mol{tag}"
            )
            for a in atoms:
                # Convert Bohrs to Angstroms for standard XYZ format
                x_ang = a.xyz[0] * BOHR_TO_ANG
                y_ang = a.xyz[1] * BOHR_TO_ANG
                z_ang = a.xyz[2] * BOHR_TO_ANG
                lines.append(f"{a.element:<4} {x_ang:14.6f} {y_ang:14.6f} {z_ang:14.6f}")

        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def plot_pathway(
        self,
        output_path: Optional[Union[str, Path]] = None,
        units: str = "kcal",
        show: bool = False,
    ) -> Any:
        """
        Generates a publication-quality potential energy reaction profile plot.

        Args:
            output_path: Path to save the image (.png, .pdf, .svg).
            units: Energy unit for y-axis ('kcal' for kcal/mol or 'hartree').
            show: If True, calls plt.show().
        """
        import matplotlib.pyplot as plt

        distances = self.path_distances
        e0 = self.energies[0]
        if units.lower() == "hartree":
            rel_energies = [e - e0 for e in self.energies]
            ylabel = "Relative Energy (Hartree)"
            barrier_str = f"Ea = {self.barrier_forward:.4f} Eh"
        else:
            rel_energies = [(e - e0) * 627.509474 for e in self.energies]
            ylabel = "Relative Energy (kcal/mol)"
            barrier_str = f"Ea = {self.barrier_forward_kcal:.2f} kcal/mol"

        fig, ax = plt.subplots(figsize=(8, 4.8))

        # Smooth cubic spline interpolation for reaction curve if >= 4 images
        if len(distances) >= 4:
            try:
                from scipy.interpolate import CubicSpline
                cs = CubicSpline(distances, rel_energies, bc_type="natural")
                xs = np.linspace(distances[0], distances[-1], 200)
                ys = cs(xs)
                ax.plot(xs, ys, "-", color="#3b82f6", lw=2.2, label="Reaction Path (MEP)", zorder=2)
            except Exception:
                ax.plot(distances, rel_energies, "-", color="#3b82f6", lw=2, zorder=2)
        else:
            ax.plot(distances, rel_energies, "-", color="#3b82f6", lw=2, zorder=2)

        # Plot intermediate images
        for i, (d, e) in enumerate(zip(distances, rel_energies)):
            if i == 0:
                ax.scatter(d, e, color="#10b981", s=90, zorder=3, label="Reactant (R)")
            elif i == len(distances) - 1:
                ax.scatter(d, e, color="#6366f1", s=90, zorder=3, label="Product (P)")
            elif i == self.transition_state_index:
                ax.scatter(d, e, color="#ef4444", s=130, marker="*", zorder=4, label=f"TS ({barrier_str})")
            else:
                ax.scatter(d, e, color="#3b82f6", s=50, zorder=3)

        # Label TS peak
        ts_d = distances[self.transition_state_index]
        ts_e = rel_energies[self.transition_state_index]
        ax.annotate(
            barrier_str,
            xy=(ts_d, ts_e),
            xytext=(ts_d, ts_e + (max(rel_energies) - min(rel_energies)) * 0.08),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#ef4444",
            arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2),
        )

        ax.set_title("Minimum Energy Pathway (Nudged Elastic Band)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Reaction Coordinate / Cumulative Distance (Bohr)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", framealpha=0.9)
        plt.tight_layout()

        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_p, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    def show(self, height: int = 550) -> Any:
        """Displays interactive 3D reaction pathway slider inside Jupyter notebooks."""
        from phatpsy.visualizer import show_pathway
        return show_pathway(self, height=height)

    def visualize(self, output_path: Optional[Union[str, Path]] = None, open_browser: bool = True) -> str:
        """Generates standalone interactive 3D WebGL pathway viewer in browser."""
        from phatpsy.visualizer import visualize_pathway
        return visualize_pathway(self, output_path=output_path, open_browser=open_browser)


def interpolate_images(
    initial_deck: CalculationDeck,
    final_deck: CalculationDeck,
    num_images: int = 7,
) -> List[CalculationDeck]:
    """
    Interpolates molecular geometries linearly between initial (reactant) and final (product) states.

    Args:
        initial_deck: Reactant CalculationDeck.
        final_deck: Product CalculationDeck.
        num_images: Total number of images including endpoints (minimum 3).

    Returns:
        List of CalculationDeck instances from initial to final state.
    """
    if num_images < 3:
        raise ValueError(f"num_images must be at least 3, got {num_images}")

    init_atoms = initial_deck.atoms
    final_atoms = final_deck.atoms

    if len(init_atoms) != len(final_atoms):
        raise ValueError(
            f"Atom count mismatch: initial deck has {len(init_atoms)} atoms, "
            f"final deck has {len(final_atoms)} atoms"
        )

    for i, (a1, a2) in enumerate(zip(init_atoms, final_atoms)):
        if a1.element.upper() != a2.element.upper():
            raise ValueError(
                f"Element mismatch at atom index {i}: '{a1.element}' vs '{a2.element}'"
            )

    images: List[CalculationDeck] = []
    alphas = np.linspace(0.0, 1.0, num_images)

    for step_idx, alpha in enumerate(alphas):
        deck_i = copy.deepcopy(initial_deck)
        new_atoms: List[AtomConfig] = []
        for a1, a2 in zip(init_atoms, final_atoms):
            atom_copy = copy.deepcopy(a1)
            # Linear interpolation of Cartesian coordinates
            atom_copy.xyz = [
                float((1.0 - alpha) * a1.xyz[0] + alpha * a2.xyz[0]),
                float((1.0 - alpha) * a1.xyz[1] + alpha * a2.xyz[1]),
                float((1.0 - alpha) * a1.xyz[2] + alpha * a2.xyz[2]),
            ]
            new_atoms.append(atom_copy)
        deck_i.atoms = new_atoms
        deck_i.title = f"{initial_deck.title or 'NEB Image'} [Image {step_idx}/{num_images - 1}]"
        images.append(deck_i)

    return images


def _equal_chord_polyline_resample(path_work: np.ndarray, num_images: int) -> np.ndarray:
    """Resample an ``(M, n_free, 3)`` polyline at ``num_images`` equal Euclidean chords.

    Falls back to equal cumulative arc-length interpolation if chord bisection cannot
    bracket a strictly monotonic equal-chord solution. Endpoints ``0`` and ``-1`` are exact.
    """
    n_work, n_free, _ = path_work.shape
    flat = path_work.reshape(n_work, -1)
    segs = np.diff(flat, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_s = float(cum_s[-1])
    if total_s <= 1e-12 or num_images <= 2:
        return np.repeat(path_work[:1], num_images, axis=0)

    def _march(target_chord: float) -> Tuple[Optional[np.ndarray], float]:
        pts = [flat[0].copy()]
        seg_idx = 0
        u_cur = 0.0
        cur_pt = flat[0].copy()
        for _ in range(num_images - 2):
            found = False
            while seg_idx < n_work - 1:
                a = flat[seg_idx]
                b = flat[seg_idx + 1]
                dvec = b - a
                dd = float(np.dot(dvec, dvec))
                end_dist = float(np.linalg.norm(b - cur_pt))
                if end_dist + 1e-13 >= target_chord and dd > 1e-24:
                    ap = a - cur_pt
                    B = float(np.dot(dvec, ap))
                    C = float(np.dot(ap, ap)) - target_chord * target_chord
                    disc = max(0.0, B * B - dd * C)
                    sq = math.sqrt(disc)
                    roots = [(-B + sq) / dd, (-B - sq) / dd]
                    valid = [u for u in roots if (u >= u_cur - 1e-12) and (u <= 1.0 + 1e-12)]
                    if valid:
                        u_next = float(np.clip(min(valid), max(u_cur, 0.0), 1.0))
                        cur_pt = a + u_next * dvec
                        pts.append(cur_pt.copy())
                        u_cur = u_next
                        found = True
                        break
                seg_idx += 1
                u_cur = 0.0
            if not found:
                return None, -target_chord
        last_chord = float(np.linalg.norm(flat[-1] - pts[-1]))
        return np.asarray(pts + [flat[-1].copy()], dtype=np.float64), last_chord - target_chord

    # Bracket [lo, hi]: at lo all chords fit easily (>0 residual), at hi march exhausts chain (<0)
    direct = float(np.linalg.norm(flat[-1] - flat[0]))
    lo = max(1e-8, 0.25 * direct / float(num_images - 1))
    res_lo_pts, r_lo = _march(lo)
    while (res_lo_pts is None or r_lo < 0.0) and lo > 1e-9:
        lo *= 0.5
        res_lo_pts, r_lo = _march(lo)
    hi = total_s / float(num_images - 1) + 1e-6

    best_pts = None
    if res_lo_pts is not None and r_lo >= 0.0:
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            pts_m, r_m = _march(mid)
            if pts_m is None or r_m < 0.0:
                hi = mid
            else:
                lo = mid
                best_pts = pts_m
                if abs(r_m) < 1e-12:
                    break
        if best_pts is not None:
            chords = np.linalg.norm(np.diff(best_pts, axis=0), axis=1)
            if float(np.max(chords) - np.min(chords)) < 1e-7:
                return best_pts.reshape(num_images, n_free, 3)

    # Equal cumulative arc-length fallback
    s_targets = np.linspace(0.0, total_s, num_images)
    out_flat = np.column_stack([np.interp(s_targets, cum_s, flat[:, d]) for d in range(flat.shape[1])])
    out_flat[0] = flat[0]
    out_flat[-1] = flat[-1]
    return out_flat.reshape(num_images, n_free, 3)


def interpolate_idpp_images(
    initial_deck: CalculationDeck,
    final_deck: CalculationDeck,
    num_images: int = 7,
    waypoint_coords: Optional[Dict[str, Sequence[float]]] = None,
    k_spring: float = 0.001,
) -> List[CalculationDeck]:
    """
    Generate NEB pathway images via Image Dependent Pair Potential (IDPP) optimization
    (Smidstrup, Pedersen, Stokbro & Jónsson, J. Chem. Phys. 2014, 140, 214106).

    Minimizes deviations between intermediate interatomic distances and target
    interpolated pair distances (weighted by ``d_target**-4``) plus an elastic band
    spring term over free atoms, optionally passing through an explicit
    bond-stretching / bond-forming ``waypoint_coords`` dictionary at the midpoint
    image to force bond scission or formation rather than rigid sliding.
    """
    from scipy.optimize import minimize

    if num_images < 3:
        raise ValueError(f"num_images must be at least 3, got {num_images}")

    init_d = copy.deepcopy(initial_deck)
    fin_d = copy.deepcopy(final_deck)
    init_d.ensure_atom_ids()
    fin_d.ensure_atom_ids()
    init_d.resolve_coordinates()
    fin_d.resolve_coordinates()

    init_atoms = init_d.geometry if hasattr(init_d, "geometry") else init_d.atoms
    fin_atoms = fin_d.geometry if hasattr(fin_d, "geometry") else fin_d.atoms
    if len(init_atoms) != len(fin_atoms):
        raise ValueError(
            f"Atom count mismatch: initial deck has {len(init_atoms)} atoms, "
            f"final deck has {len(fin_atoms)} atoms"
        )
    for i, (a1, a2) in enumerate(zip(init_atoms, fin_atoms)):
        if a1.element.upper() != a2.element.upper():
            raise ValueError(f"Element mismatch at atom index {i}: '{a1.element}' vs '{a2.element}'")

    n_atoms = len(init_atoms)
    free_indices = [
        i for i, a in enumerate(init_atoms)
        if not a.fixed and not a.virtual and a.symmetry is None and a.equivalent_to is None
    ]
    if not free_indices:
        return interpolate_images(init_d, fin_d, num_images=num_images)

    free_set = set(free_indices)
    non_virt = [i for i, a in enumerate(init_atoms) if not a.virtual]
    r0 = np.array([a.xyz for a in init_atoms], dtype=np.float64)
    r1 = np.array([a.xyz for a in fin_atoms], dtype=np.float64)

    # Optional intermediate waypoint geometry forcing explicit bond stretch/formation
    r_mid: Optional[np.ndarray] = None
    if waypoint_coords is not None:
        r_mid = 0.5 * (r0 + r1)
        id_to_idx = {
            (a.id or f"{a.element}{idx + 1}"): idx for idx, a in enumerate(init_atoms)
        }
        for key, xyz in waypoint_coords.items():
            if key in id_to_idx:
                r_mid[id_to_idx[key]] = np.asarray(xyz, dtype=np.float64)
            elif str(key).isdigit() and 0 <= int(key) < n_atoms:
                r_mid[int(key)] = np.asarray(xyz, dtype=np.float64)

    # Pairs involving at least one free atom among all non-virtual centers
    pair_i: List[int] = []
    pair_j: List[int] = []
    for idx_a in range(len(non_virt)):
        ia = non_virt[idx_a]
        for idx_b in range(idx_a + 1, len(non_virt)):
            ib = non_virt[idx_b]
            if (ia in free_set) or (ib in free_set):
                pair_i.append(ia)
                pair_j.append(ib)
    p_i = np.asarray(pair_i, dtype=int)
    p_j = np.asarray(pair_j, dtype=int)

    def _pair_dists(r_mat: np.ndarray) -> np.ndarray:
        diff = r_mat[p_i] - r_mat[p_j]
        return np.maximum(np.linalg.norm(diff, axis=1), 1.0e-3)

    d_start = _pair_dists(r0)
    d_end = _pair_dists(r1)
    d_mid = _pair_dists(r_mid) if r_mid is not None else None

    n_free = len(free_indices)
    free_arr = np.asarray(free_indices, dtype=int)
    n_work = max(int(num_images), 9) if r_mid is not None else int(num_images)
    if r_mid is not None:
        d_r_wp = float(np.linalg.norm(r_mid[free_arr] - r0[free_arr]))
        d_wp_p = float(np.linalg.norm(r1[free_arr] - r_mid[free_arr]))
        mid_idx = int(np.clip(round((n_work - 1) * d_r_wp / max(d_r_wp + d_wp_p, 1.0e-12)), 1, n_work - 2))
    else:
        mid_idx = n_work // 2
    alphas = np.linspace(0.0, 1.0, n_work)

    # Seed initial Cartesian band without collapsing rotating multi-center bonds
    seed_free: List[np.ndarray] = []
    for k in range(1, n_work - 1):
        if r_mid is not None:
            if k <= mid_idx:
                t = float(k) / float(max(mid_idx, 1))
                rk = (1.0 - t) * r0[free_arr] + t * r_mid[free_arr]
            else:
                t = float(k - mid_idx) / float(max(n_work - 1 - mid_idx, 1))
                rk = (1.0 - t) * r_mid[free_arr] + t * r1[free_arr]
        elif n_free == 2:
            # Rodrigues rotation + linear bond-length seed prevents midpoint compression
            ia, ib = free_indices[0], free_indices[1]
            t = float(alphas[k])
            ra_t = (1.0 - t) * r0[ia] + t * r1[ia]
            v0 = r0[ib] - r0[ia]
            v1 = r1[ib] - r1[ia]
            l0 = float(np.linalg.norm(v0))
            l1 = float(np.linalg.norm(v1))
            if l0 > 1e-8 and l1 > 1e-8:
                u0 = v0 / l0
                u1 = v1 / l1
                dot_u = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
                lt = (1.0 - t) * l0 + t * l1
                if dot_u > 0.999999:
                    ut = u0
                elif dot_u < -0.999999:
                    perp = np.cross(u0, np.array([1.0, 0.0, 0.0]))
                    if np.linalg.norm(perp) < 1e-6:
                        perp = np.cross(u0, np.array([0.0, 1.0, 0.0]))
                    perp /= max(float(np.linalg.norm(perp)), 1e-12)
                    ang = math.pi * t
                    ut = math.cos(ang) * u0 + math.sin(ang) * perp
                else:
                    omega = math.acos(dot_u)
                    s_om = math.sin(omega)
                    ut = (math.sin((1.0 - t) * omega) / s_om) * u0 + (math.sin(t * omega) / s_om) * u1
                rb_t = ra_t + lt * ut
                rk = np.vstack([ra_t, rb_t])
            else:
                rk = (1.0 - t) * r0[free_arr] + t * r1[free_arr]
        else:
            t = float(alphas[k])
            rk = (1.0 - t) * r0[free_arr] + t * r1[free_arr]
        seed_free.append(rk.ravel())

    x_init = np.concatenate(seed_free) if seed_free else np.zeros(0, dtype=np.float64)
    n_inter_work = n_work - 2

    # Precompute target distances & inverse-4th weights per working intermediate image
    d_targets: List[np.ndarray] = []
    w_targets: List[np.ndarray] = []
    for k in range(1, n_work - 1):
        if d_mid is not None:
            if k <= mid_idx:
                t = float(k) / float(max(mid_idx, 1))
                dt_k = (1.0 - t) * d_start + t * d_mid
            else:
                t = float(k - mid_idx) / float(max(n_work - 1 - mid_idx, 1))
                dt_k = (1.0 - t) * d_mid + t * d_end
        else:
            t = float(alphas[k])
            dt_k = (1.0 - t) * d_start + t * d_end
        d_targets.append(dt_k)
        w_targets.append(np.power(np.maximum(dt_k, 0.35), -4.0))

    r_template = r0.copy()
    local_free_map = {ga: li for li, ga in enumerate(free_indices)}
    mask_i_free = np.array([ia in local_free_map for ia in p_i], dtype=bool)
    mask_j_free = np.array([ib in local_free_map for ib in p_j], dtype=bool)
    li_i = np.array([local_free_map.get(int(ia), -1) for ia in p_i], dtype=int)
    li_j = np.array([local_free_map.get(int(ib), -1) for ib in p_j], dtype=int)

    def _idpp_obj_grad(x_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        x_mats = x_vec.reshape(n_inter_work, n_free, 3)
        grad_mats = np.zeros_like(x_mats)
        obj = 0.0
        for idx_k in range(n_inter_work):
            rk_full = r_template.copy()
            rk_full[free_arr] = x_mats[idx_k]
            diff = rk_full[p_i] - rk_full[p_j]
            rij = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 1.0e-12))
            dt_k = d_targets[idx_k]
            wk = w_targets[idx_k]
            dr = rij - dt_k
            obj += float(np.sum(wk * dr * dr))
            coeff = (2.0 * wk * dr / rij)[:, None] * diff
            g_k = np.zeros((n_free, 3), dtype=np.float64)
            if np.any(mask_i_free):
                np.add.at(g_k, li_i[mask_i_free], coeff[mask_i_free])
            if np.any(mask_j_free):
                np.add.at(g_k, li_j[mask_j_free], -coeff[mask_j_free])
            grad_mats[idx_k] += g_k

        if k_spring > 0.0:
            x_prev_0 = r0[free_arr]
            x_next_end = r1[free_arr]
            for idx_k in range(n_inter_work):
                xk = x_mats[idx_k]
                xm = x_prev_0 if idx_k == 0 else x_mats[idx_k - 1]
                xp = x_next_end if idx_k == n_inter_work - 1 else x_mats[idx_k + 1]
                d_prev = xk - xm
                obj += 0.5 * k_spring * float(np.sum(d_prev * d_prev))
                grad_mats[idx_k] += k_spring * ((xk - xm) - (xp - xk))
                if idx_k == n_inter_work - 1:
                    d_last = x_next_end - xk
                    obj += 0.5 * k_spring * float(np.sum(d_last * d_last))

        return obj, grad_mats.ravel()

    n_inter = num_images - 2
    if x_init.size > 0:
        opt = minimize(_idpp_obj_grad, x_init, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-11, "gtol": 1e-7})
        x_opt_work = opt.x.reshape(n_inter_work, n_free, 3)
        path_work = np.vstack([r0[free_arr][None, :, :], x_opt_work, r1[free_arr][None, :, :]])
        path_resamp = _equal_chord_polyline_resample(path_work, num_images)
        x_opt_mats = path_resamp[1:-1]
    else:
        x_opt_mats = np.zeros((n_inter, 0, 3), dtype=np.float64)

    from phatpsy.schema import resolve_atom_coordinates

    images: List[CalculationDeck] = [copy.deepcopy(init_d)]
    images[0].title = f"{init_d.title or 'IDPP Image'} [Image 0/{num_images - 1}]"
    for idx_k in range(n_inter):
        deck_i = copy.deepcopy(init_d)
        new_atoms = copy.deepcopy(init_atoms)
        for li, ga in enumerate(free_indices):
            new_atoms[ga].xyz = [float(v) for v in x_opt_mats[idx_k, li]]
        resolve_atom_coordinates(new_atoms, force_symmetry=True)
        if hasattr(deck_i, "geometry"):
            deck_i.geometry = new_atoms
        else:
            deck_i.atoms = new_atoms
        deck_i.title = f"{init_d.title or 'IDPP Image'} [Image {idx_k + 1}/{num_images - 1}]"
        images.append(deck_i)
    last_d = copy.deepcopy(fin_d)
    last_d.title = f"{init_d.title or 'IDPP Image'} [Image {num_images - 1}/{num_images - 1}]"
    images.append(last_d)
    return images


def calculate_tangents(
    coords: List[np.ndarray],
    energies: List[float],
) -> List[np.ndarray]:
    """
    Computes normalized upwind tangents along the elastic band using the Henkelman-Jónsson method.

    Args:
        coords: List of Cartesian coordinate vectors (1D arrays) for all images.
        energies: List of total energies for all images.

    Returns:
        List of unit tangent vectors for intermediate images.
    """
    n_images = len(coords)
    tangents: List[np.ndarray] = [np.zeros_like(coords[0]) for _ in range(n_images)]

    for i in range(1, n_images - 1):
        tau_plus = coords[i + 1] - coords[i]
        tau_minus = coords[i] - coords[i - 1]

        e_plus = energies[i + 1]
        e_i = energies[i]
        e_minus = energies[i - 1]

        if e_plus > e_i > e_minus:
            tau = tau_plus
        elif e_plus < e_i < e_minus:
            tau = tau_minus
        else:
            # Image is an energy extremum: weighted combination based on energy slope
            d_e_max = max(abs(e_plus - e_i), abs(e_minus - e_i))
            d_e_min = min(abs(e_plus - e_i), abs(e_minus - e_i))

            if e_plus > e_minus:
                tau = tau_plus * d_e_max + tau_minus * d_e_min
            else:
                tau = tau_plus * d_e_min + tau_minus * d_e_max

        norm = float(np.linalg.norm(tau))
        if norm > 1e-12:
            tangents[i] = tau / norm
        else:
            tangents[i] = np.zeros_like(tau)

    return tangents


def calculate_neb_forces(
    coords: List[np.ndarray],
    energies: List[float],
    gradients: List[np.ndarray],
    tangents: List[np.ndarray],
    k_spring: float = 0.1,
    climbing_index: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Computes total NEB forces on intermediate images:
    - Perpendicular true force: F_perp = -g + (g . tau) * tau
    - Parallel spring force: F_parallel^s = k * (|X_{i+1} - X_i| - |X_i - X_{i-1}|) * tau
    - Climbing Image force: F_ci = -g + 2 * (g . tau) * tau

    Returns:
        (total_forces, true_forces, spring_forces)
    """
    n_images = len(coords)
    total_forces: List[np.ndarray] = [np.zeros_like(coords[0]) for _ in range(n_images)]
    true_forces: List[np.ndarray] = [np.zeros_like(coords[0]) for _ in range(n_images)]
    spring_forces: List[np.ndarray] = [np.zeros_like(coords[0]) for _ in range(n_images)]

    for i in range(1, n_images - 1):
        g = gradients[i]
        f_true = -g
        true_forces[i] = f_true
        tau = tangents[i]

        f_parallel_comp = float(np.dot(f_true, tau))
        f_perp = f_true - f_parallel_comp * tau

        if climbing_index is not None and i == climbing_index:
            # Climbing image: invert force along reaction path tangent, spring force removed
            f_ci = f_true - 2.0 * f_parallel_comp * tau
            total_forces[i] = f_ci
            spring_forces[i] = np.zeros_like(f_true)
        else:
            # Standard NEB image with spring force
            d_plus = float(np.linalg.norm(coords[i + 1] - coords[i]))
            d_minus = float(np.linalg.norm(coords[i] - coords[i - 1]))
            f_spring = k_spring * (d_plus - d_minus) * tau
            spring_forces[i] = f_spring
            total_forces[i] = f_perp + f_spring

    return total_forces, true_forces, spring_forces


def compute_inactive_sigma_overlap(
    state: Any,
    deck: CalculationDeck,
    pair: Tuple[str, str] = ("N1", "O1"),
) -> Optional[float]:
    """Return max ``|C_inact^T S phi_sig|`` measuring reactive sigma content in the inactive space."""
    if state is None:
        return None
    mo_coeff = state.get("mo_coefficients") if hasattr(state, "get") else getattr(state, "mo_coefficients", None)
    ao_ovlp = state.get("ao_overlap") if hasattr(state, "get") else getattr(state, "ao_overlap", None)
    binfo = state.get("basis_info") if hasattr(state, "get") else getattr(state, "basis_info", None)
    roles = state.get("vb_roles") if hasattr(state, "get") else getattr(state, "vb_roles", None)
    if mo_coeff is None or ao_ovlp is None or binfo is None or not roles:
        return None

    C_all = np.asarray(mo_coeff[:, :, 0] if np.asarray(mo_coeff).ndim == 3 else mo_coeff, dtype=float)
    S = np.asarray(ao_ovlp, dtype=float)
    iatomx = np.asarray(binfo.get("iatomx", []), dtype=int)
    lx = np.asarray(binfo.get("lx", []), dtype=int)
    mlx = np.asarray(binfo.get("mlx", []), dtype=int)
    nao, norb = C_all.shape
    if iatomx.size != nao or lx.size != nao or mlx.size != nao:
        return None

    n_act = sum(1 for r in roles if r == "active")
    n_inact = sum(1 for r in roles if r == "inactive")
    n_core = norb - n_act - n_inact
    if n_inact <= 0 or n_core < 0:
        return None

    geom = deck.geometry if hasattr(deck, "geometry") else deck.atoms
    id_to_1 = {(a.id or f"{a.element}{i + 1}"): (i + 1) for i, a in enumerate(geom)}
    if pair[0] not in id_to_1 or pair[1] not in id_to_1:
        return None
    i1_a, i1_b = id_to_1[pair[0]], id_to_1[pair[1]]
    ra = np.asarray(geom[i1_a - 1].xyz, dtype=float)
    rb = np.asarray(geom[i1_b - 1].xyz, dtype=float)
    u = rb - ra
    norm_u = float(np.linalg.norm(u))
    if norm_u < 1e-12:
        return None
    uh = u / norm_u

    # Condon-Shortley real p phases in AO convention: m=+1 -> -px, m=-1 -> -py, m=0 -> +pz
    va = np.zeros(nao, dtype=float)
    vb = np.zeros(nao, dtype=float)
    for idx in range(nao):
        if int(lx[idx]) != 1:
            continue
        m = int(mlx[idx])
        val = -float(uh[0]) if m == 1 else (-float(uh[1]) if m == -1 else float(uh[2]))
        ia = int(iatomx[idx])
        if ia == i1_a:
            va[idx] = val
        elif ia == i1_b:
            vb[idx] = val

    na_norm = float(va @ S @ va)
    nb_norm = float(vb @ S @ vb)
    if na_norm < 1e-12 or nb_norm < 1e-12:
        return None
    sgn = 1.0 if float(va @ S @ vb) >= 0.0 else -1.0
    phi_sig = va + sgn * vb
    sig_norm = float(np.sqrt(max(float(phi_sig @ S @ phi_sig), 1e-18)))
    phi_sig /= sig_norm

    s_phi = S @ phi_sig
    return max(abs(float(C_all[:, k] @ s_phi)) for k in range(n_core, n_core + n_inact))


def neb_search(
    initial_deck: CalculationDeck,
    final_deck: CalculationDeck,
    num_images: int = 7,
    driver: Optional[PhatpsyDriver] = None,
    k_spring: float = 0.1,
    max_iterations: int = 40,
    force_tol: float = 0.003,
    finite_diff_step: float = 0.005,
    step_limit: float = 0.15,
    climb: bool = True,
    warm_restart: bool = True,
    callback: Optional[Callable[[int, List[float], float], None]] = None,
    quiet: bool = True,
    initial_images: Optional[Sequence[CalculationDeck]] = None,
    optimizer: str = "quickmin",
    climb_activation_tol: float = 0.035,
    seed_mode: str = "auto",
    sheet_guard: Optional[Dict[str, Any]] = None,
) -> NEBResult:
    """
    Performs Nudged Elastic Band (NEB) or Climbing-Image NEB (CI-NEB) transition state search.

    Args:
        initial_deck: Reactant state CalculationDeck.
        final_deck: Product state CalculationDeck.
        num_images: Total number of pathway images including endpoints (default: 7).
        driver: PhatpsyDriver instance (created if None).
        k_spring: Inter-image elastic spring constant in Hartree/Bohr^2 (default: 0.1).
        max_iterations: Maximum optimization cycles (default: 40).
        force_tol: Convergence threshold on maximum force norm across intermediate images (default: 0.003 Hartree/Bohr).
        finite_diff_step: Coordinate displacement step for numerical gradients (Bohr, default: 0.005).
        step_limit: Maximum Cartesian coordinate displacement per step (default: 0.15 Bohr).
        climb: If True, enables Climbing-Image NEB to drive highest-energy image to saddle point.
        warm_restart: Whether to seed successive SCF evaluations with previous wavefunctions.
        callback: Optional callback func(iteration, energies, max_force).
        quiet: Whether to suppress verbose Fortran output (default: True).
        initial_images: Optional explicit sequence of images overriding linear interpolation.
        optimizer: Band optimizer: ``"quickmin"`` (default), ``"fire"`` (Bitzek et al. 2006),
            or ``"lbfgs"`` (global L-BFGS, Sheppard et al. 2008).
        climb_activation_tol: Regular spring-coupled NEB force threshold below which
            the climbing image activates (Henkelman, Uberuaga & Jónsson 2000).

    Returns:
        NEBResult with full pathway, transition state, and barrier metrics.
    """
    opt_mode = str(optimizer or "quickmin").strip().lower()
    if opt_mode not in ("quickmin", "fire", "lbfgs"):
        raise ValueError(f"Unsupported NEB optimizer {optimizer!r}; expected 'quickmin', 'fire', or 'lbfgs'.")
    s_mode = str(seed_mode or "auto").strip().lower()
    if s_mode not in ("auto", "forward"):
        raise ValueError(f"Unsupported NEB seed_mode {seed_mode!r}; expected 'auto' or 'forward'.")

    if driver is None:
        driver = PhatpsyDriver(quiet=quiet)

    # 1. Generate or adopt initial pathway images
    if initial_images is not None:
        if len(initial_images) < 3:
            raise ValueError(f"initial_images requires at least 3 images, got {len(initial_images)}.")
        images = [copy.deepcopy(img) for img in initial_images]
        for img in images:
            img.ensure_atom_ids()
            img.resolve_coordinates()
    else:
        images = interpolate_images(initial_deck, final_deck, num_images=num_images)
    n_images = len(images)
    ref_atoms = images[0].geometry if hasattr(images[0], "geometry") else images[0].atoms

    # Identify unfrozen degrees of freedom (non-fixed, non-virtual)
    free_indices = [
        i for i, a in enumerate(ref_atoms)
        if not a.fixed and not a.virtual and a.symmetry is None and a.equivalent_to is None
    ]
    if not free_indices:
        raise ValueError("Cannot perform NEB: all atoms are marked fixed or virtual.")

    def pack_coords(atom_list: List[AtomConfig]) -> np.ndarray:
        coords = []
        for i in free_indices:
            coords.extend(atom_list[i].xyz)
        return np.array(coords, dtype=np.float64)

    def unpack_coords(x: np.ndarray, base_atoms: List[AtomConfig]) -> List[AtomConfig]:
        from phatpsy.schema import resolve_atom_coordinates
        new_atoms = copy.deepcopy(base_atoms)
        idx = 0
        for i in free_indices:
            new_atoms[i].xyz = [float(x[idx]), float(x[idx + 1]), float(x[idx + 2])]
            idx += 3
        resolve_atom_coordinates(new_atoms, force_symmetry=True)
        return new_atoms

    from phatpsy.vb_driver import LocalizedVBDriver

    use_vb_analytic = LocalizedVBDriver.has_analytical_gradient(images[0])
    vb_direct = (
        use_vb_analytic
        and (not getattr(getattr(images[0], "control", None), "use_dispersion", False))
        and type(driver).__name__ in ("PhatpsyDriver", "LocalizedVBDriver")
    )
    vb_drv = LocalizedVBDriver(quiet=quiet) if vb_direct else None

    # Track wavefunctions (and cached analytical gradients when available) for warm restarts
    image_states: List[Optional[CalculationState]] = [None] * n_images
    image_grad_cache: List[Optional[Tuple[bytes, np.ndarray]]] = [None] * n_images

    def _build_image_deck(img_idx: int, x: np.ndarray, seed_state: Optional[CalculationState] = None) -> CalculationDeck:
        img_atoms = images[img_idx].geometry if hasattr(images[img_idx], "geometry") else images[img_idx].atoms
        current_atoms = unpack_coords(x, img_atoms)
        deck_eval = copy.deepcopy(images[img_idx])
        if hasattr(deck_eval, "geometry"):
            deck_eval.geometry = current_atoms
        else:
            deck_eval.atoms = current_atoms

        prev_state = seed_state if (seed_state is not None and seed_state.converged) else image_states[img_idx]
        if warm_restart and prev_state is not None and prev_state.converged:
            new_geom = [(a.element, a.xyz[0], a.xyz[1], a.xyz[2]) for a in current_atoms]
            deck_eval = prev_state.create_restart_deck(new_geometry=new_geom)
        return deck_eval

    def evaluate_image(
        img_idx: int,
        x: np.ndarray,
        update_restart: bool = True,
        seed_state: Optional[CalculationState] = None,
    ) -> Tuple[float, CalculationState]:
        deck_eval = _build_image_deck(img_idx, x, seed_state=seed_state)
        if update_restart and vb_drv is not None and 0 < img_idx < n_images - 1:
            state, g_full = vb_drv.energy_and_gradient(deck_eval, quiet=quiet)
            raw_free = np.concatenate([np.asarray(g_full[i], dtype=np.float64) for i in free_indices])
            image_grad_cache[img_idx] = (x.tobytes(), np.clip(raw_free, -20.0, 20.0))
        else:
            state = driver.run_deck(deck_eval, quiet=quiet)
        if update_restart and state.converged:
            image_states[img_idx] = state
        return float(state.total_energy), state

    def evaluate_gradient(img_idx: int, x: np.ndarray) -> np.ndarray:
        cached = image_grad_cache[img_idx]
        x_key = x.tobytes()
        if cached is not None and cached[0] == x_key:
            return cached[1].copy()

        if use_vb_analytic:
            deck_eval = _build_image_deck(img_idx, x)
            g_full = driver.gradient(deck_eval, method="analytical", quiet=quiet)
            raw_free = np.concatenate([np.asarray(g_full[i], dtype=np.float64) for i in free_indices])
            clipped = np.clip(raw_free, -20.0, 20.0)
            image_grad_cache[img_idx] = (x_key, clipped)
            return clipped.copy()

        grad = np.zeros_like(x)
        h = finite_diff_step
        for dim in range(len(x)):
            xp = x.copy()
            xp[dim] += h
            ep, _ = evaluate_image(img_idx, xp, update_restart=False)

            xm = x.copy()
            xm[dim] -= h
            em, _ = evaluate_image(img_idx, xm, update_restart=False)

            raw_g = (ep - em) / (2.0 * h)
            grad[dim] = float(np.clip(raw_g, -20.0, 20.0))
        return grad

    # 2. Evaluate initial energies of all images (inward warm-starting from both endpoints)
    x_coords: List[np.ndarray] = [pack_coords(img.atoms) for img in images]
    energies: List[float] = [0.0] * n_images

    # Endpoints are fixed
    e_start, s_start = evaluate_image(0, x_coords[0])
    energies[0] = e_start
    image_states[0] = s_start

    e_end, s_end = evaluate_image(n_images - 1, x_coords[-1])
    energies[-1] = e_end
    image_states[-1] = s_end

    if s_mode == "forward" and warm_restart and n_images > 2:
        seed_fwd: Optional[CalculationState] = s_start
        for idx in range(1, n_images - 1):
            ef, sf = evaluate_image(idx, x_coords[idx], update_restart=True, seed_state=seed_fwd)
            energies[idx] = ef
            image_states[idx] = sf
            if sf.converged:
                seed_fwd = sf
    elif warm_restart and vb_drv is not None and n_images > 2:
        fwd_states: List[Optional[CalculationState]] = [None] * n_images
        fwd_energies: List[float] = [0.0] * n_images
        seed_fwd: Optional[CalculationState] = s_start
        for idx in range(1, n_images - 1):
            ef, sf = evaluate_image(idx, x_coords[idx], update_restart=False, seed_state=seed_fwd)
            fwd_energies[idx] = ef
            fwd_states[idx] = sf
            if sf.converged:
                seed_fwd = sf

        rev_states: List[Optional[CalculationState]] = [None] * n_images
        rev_energies: List[float] = [0.0] * n_images
        seed_rev: Optional[CalculationState] = s_end
        for idx in range(n_images - 2, 0, -1):
            er, sr = evaluate_image(idx, x_coords[idx], update_restart=False, seed_state=seed_rev)
            rev_energies[idx] = er
            rev_states[idx] = sr
            if sr.converged:
                seed_rev = sr

        for idx in range(1, n_images - 1):
            sf = fwd_states[idx]
            sr = rev_states[idx]
            f_conv = bool(sf is not None and sf.converged)
            r_conv = bool(sr is not None and sr.converged)
            pick_fwd = (f_conv and not r_conv) or ((f_conv == r_conv) and fwd_energies[idx] <= rev_energies[idx])
            if pick_fwd and sf is not None:
                energies[idx] = fwd_energies[idx]
                image_states[idx] = sf
            elif sr is not None:
                energies[idx] = rev_energies[idx]
                image_states[idx] = sr
    else:
        left = 1
        right = n_images - 2
        while left <= right:
            if left < n_images - 1:
                seed_l = image_states[left - 1] if warm_restart else None
                el, sl = evaluate_image(left, x_coords[left], seed_state=seed_l)
                energies[left] = el
                image_states[left] = sl
                left += 1
            if right >= left:
                seed_r = image_states[right + 1] if warm_restart else None
                er, sr = evaluate_image(right, x_coords[right], seed_state=seed_r)
                energies[right] = er
                image_states[right] = sr
                right -= 1

    # Velocities / optimizer state for QuickMin, FIRE, or global L-BFGS
    velocities: List[np.ndarray] = [np.zeros_like(x_coords[0]) for _ in range(n_images)]
    dt = 0.8  # QuickMin integration time step
    fire_dt = 1.5
    fire_dt_max = 3.5
    fire_dt_min = 0.35
    fire_alpha0 = 0.1
    fire_alpha = fire_alpha0
    fire_f_inc = 1.1
    fire_f_dec = 0.5
    fire_f_alpha = 0.99
    fire_n_min = 5
    fire_n_pos = 0

    lbfgs_mem = 8
    lbfgs_s_hist: deque = deque(maxlen=lbfgs_mem)
    lbfgs_y_hist: deque = deque(maxlen=lbfgs_mem)
    lbfgs_prev_x: Optional[np.ndarray] = None
    lbfgs_prev_g: Optional[np.ndarray] = None
    lbfgs_prev_climb: Optional[int] = None
    prev_step_max_force: float = float("inf")
    climb_unlocked = bool(climb) and int(max_iterations) <= 5
    locked_climbing_idx: Optional[int] = None
    climb_ref_energy: Optional[float] = None
    climb_cooldown = 0

    guard_cfg = dict(sheet_guard) if sheet_guard else {}
    guard_enabled = bool(guard_cfg.get("enabled", False)) and (n_images > 2)
    guard_pair = tuple(guard_cfg.get("pair", ("N1", "O1")))
    guard_in_sig_thresh = float(guard_cfg.get("in_sig_threshold", 0.50))
    guard_rev_margin_ev = float(guard_cfg.get("rev_energy_margin_ev", 0.05))
    guard_max_consec = max(1, int(guard_cfg.get("max_consecutive_triggers", 3)))
    guard_qm_dt_init = float(guard_cfg.get("damped_qm_dt", 0.35))
    guard_qm_dt = guard_qm_dt_init
    guard_rev_seed = guard_cfg.get("rev_seed_state", s_end if (s_end is not None and getattr(s_end, "converged", False)) else None)
    guard_in_sig_fn = guard_cfg.get("in_sig_fn")
    guard_rev_eval_fn = guard_cfg.get("rev_eval_fn")
    guard_log_fn = guard_cfg.get("log_fn")
    guard_consec_counts: Dict[int, int] = {i: 0 for i in range(1, n_images - 1)}
    last_fwd_snapshot: Optional[Dict[str, Any]] = None
    guard_report: Optional[Dict[str, Any]] = (
        {
            "enabled": True,
            "seed_mode": s_mode,
            "pair": list(guard_pair),
            "in_sig_threshold": guard_in_sig_thresh,
            "rev_energy_margin_ev": guard_rev_margin_ev,
            "max_consecutive_triggers": guard_max_consec,
            "iterations": [],
            "triggers": [],
            "stopped_by_guard": False,
            "stop_reason": None,
        }
        if guard_enabled
        else None
    )

    converged = False
    max_force = 0.0
    trajectory_energies: List[List[float]] = [list(energies)]
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        # 3. Compute gradients for all intermediate images
        gradients: List[np.ndarray] = [np.zeros_like(x_coords[0]) for _ in range(n_images)]
        for i in range(1, n_images - 1):
            gradients[i] = evaluate_gradient(i, x_coords[i])

        # 4. Compute Henkelman-Jónsson tangents
        tangents = calculate_tangents(x_coords, energies)

        # 5. Evaluate regular spring-coupled NEB forces first (delayed CI activation)
        reg_forces, true_f, spring_f = calculate_neb_forces(
            x_coords,
            energies,
            gradients,
            tangents,
            k_spring=k_spring,
            climbing_index=None,
        )
        reg_max_force = max((float(np.linalg.norm(reg_forces[i])) for i in range(1, n_images - 1)), default=0.0)
        peaks = [
            (energies[i], i)
            for i in range(1, n_images - 1)
            if energies[i] > energies[i - 1] and energies[i] > energies[i + 1]
        ]

        # 6. Identify climbing image with delayed activation, peak check, hysteresis & runaway guard
        climbing_idx: Optional[int] = None
        if climb and n_images > 2:
            if climb_cooldown > 0:
                climb_cooldown -= 1
            elif not peaks:
                climb_unlocked = False
                locked_climbing_idx = None
                climb_ref_energy = None
            else:
                unlock_thresh = max(float(climb_activation_tol), 5.0 * float(force_tol))
                if not climb_unlocked and (
                    reg_max_force < unlock_thresh
                    or reg_max_force < force_tol
                    or (iteration >= max(10, int(0.75 * max_iterations)) and reg_max_force < 0.08)
                ):
                    cand_e, cand_idx = max(peaks, key=lambda pair: pair[0])
                    climb_unlocked = True
                    locked_climbing_idx = cand_idx
                    climb_ref_energy = float(cand_e)

                if climb_unlocked:
                    if locked_climbing_idx is None or not (
                        energies[locked_climbing_idx] > energies[locked_climbing_idx - 1]
                        and energies[locked_climbing_idx] > energies[locked_climbing_idx + 1]
                    ):
                        cand_e, cand_idx = max(peaks, key=lambda pair: pair[0])
                        locked_climbing_idx = cand_idx
                        climb_ref_energy = float(cand_e)
                    else:
                        cand_e, cand_idx = max(peaks, key=lambda pair: pair[0])
                        if cand_idx != locked_climbing_idx and cand_e > energies[locked_climbing_idx] + 2.5e-3:
                            locked_climbing_idx = cand_idx
                            climb_ref_energy = float(cand_e)
                    climbing_idx = locked_climbing_idx

        if climbing_idx is not None:
            forces, true_f, spring_f = calculate_neb_forces(
                x_coords,
                energies,
                gradients,
                tangents,
                k_spring=k_spring,
                climbing_index=climbing_idx,
            )
            f_perp_ci = true_f[climbing_idx] - float(np.dot(true_f[climbing_idx], tangents[climbing_idx])) * tangents[climbing_idx]
            if (
                climb_ref_energy is not None
                and (energies[climbing_idx] - climb_ref_energy) > 0.20
                and float(np.linalg.norm(f_perp_ci)) > 0.15
            ):
                climbing_idx = None
                climb_unlocked = False
                locked_climbing_idx = None
                climb_ref_energy = None
                climb_cooldown = 4
                forces = reg_forces
        else:
            forces = reg_forces

        # Compute maximum force norm across intermediate images
        force_norms = [float(np.linalg.norm(forces[i])) for i in range(1, n_images - 1)]
        max_force = max(force_norms) if force_norms else 0.0

        guard_triggered = False
        if guard_enabled and guard_report is not None:
            in_sig_vals: Dict[int, Optional[float]] = {}
            rev_delta_evs: Dict[int, Optional[float]] = {}
            triggered_reasons: Dict[int, List[str]] = {}
            cur_rev_seed = guard_rev_seed
            if cur_rev_seed is not None or guard_rev_eval_fn is not None:
                for i in range(n_images - 2, 0, -1):
                    if guard_rev_eval_fn is not None:
                        e_rev = float(guard_rev_eval_fn(i, x_coords[i], images[i]))
                    else:
                        er_i, sr_i = evaluate_image(i, x_coords[i], update_restart=False, seed_state=cur_rev_seed)
                        e_rev = float(er_i)
                        if getattr(sr_i, "converged", False):
                            cur_rev_seed = sr_i
                    rev_delta_evs[i] = float((e_rev - float(energies[i])) * 27.211386245988)
            else:
                for i in range(1, n_images - 1):
                    rev_delta_evs[i] = None

            for i in range(1, n_images - 1):
                if guard_in_sig_fn is not None:
                    in_sig_i: Optional[float] = float(guard_in_sig_fn(image_states[i], images[i]))
                else:
                    in_sig_i = compute_inactive_sigma_overlap(image_states[i], images[i], pair=guard_pair)
                in_sig_vals[i] = in_sig_i
                reasons: List[str] = []
                if in_sig_i is not None and in_sig_i >= guard_in_sig_thresh:
                    reasons.append("in_sig")
                rev_d = rev_delta_evs.get(i)
                if rev_d is not None and rev_d < -guard_rev_margin_ev:
                    reasons.append("rev_energy")
                if reasons:
                    triggered_reasons[i] = reasons

            guard_report["iterations"].append({
                "iteration": int(iteration),
                "in_sig": {int(k): (round(float(v), 4) if v is not None else None) for k, v in in_sig_vals.items()},
                "rev_delta_ev": {int(k): (round(float(v), 4) if v is not None else None) for k, v in rev_delta_evs.items()},
                "triggered": sorted(triggered_reasons.keys()),
            })

            if triggered_reasons:
                guard_triggered = True
                stop_img: Optional[int] = None
                for i in range(1, n_images - 1):
                    if i in triggered_reasons:
                        guard_consec_counts[i] = guard_consec_counts.get(i, 0) + 1
                        trig_entry = {
                            "iteration": int(iteration),
                            "image": int(i),
                            "reason": "+".join(triggered_reasons[i]),
                            "in_sig": round(float(in_sig_vals[i]), 4) if in_sig_vals[i] is not None else None,
                            "rev_delta_ev": round(float(rev_delta_evs[i]), 4) if rev_delta_evs[i] is not None else None,
                            "consecutive_count": int(guard_consec_counts[i]),
                        }
                        guard_report["triggers"].append(trig_entry)
                        msg = (
                            f"[SheetGuard] iter={iteration:02d} img={i} trigger={trig_entry['reason']} "
                            f"in_sig={trig_entry['in_sig']} rev_dE={trig_entry['rev_delta_ev']} eV "
                            f"(consec={guard_consec_counts[i]}/{guard_max_consec})"
                        )
                        if guard_log_fn is not None:
                            guard_log_fn(msg)
                        elif not quiet:
                            print(msg, flush=True)
                        if guard_consec_counts[i] >= guard_max_consec and stop_img is None:
                            stop_img = i
                    else:
                        guard_consec_counts[i] = 0

                if last_fwd_snapshot is not None:
                    for i in range(n_images):
                        x_coords[i] = last_fwd_snapshot["x_coords"][i].copy()
                        if 0 < i < n_images - 1:
                            images[i].atoms = unpack_coords(x_coords[i], images[i].atoms)
                            cached_g = last_fwd_snapshot["grad_cache"][i]
                            image_grad_cache[i] = (cached_g[0], cached_g[1].copy()) if cached_g is not None else None
                    energies = list(last_fwd_snapshot["energies"])
                    gradients = [g.copy() for g in last_fwd_snapshot["gradients"]]
                    tangents = [t.copy() for t in last_fwd_snapshot["tangents"]]
                    forces = [f.copy() for f in last_fwd_snapshot["forces"]]
                    true_f = [f.copy() for f in last_fwd_snapshot["true_f"]]
                    image_states = list(last_fwd_snapshot["image_states"])
                    climbing_idx = last_fwd_snapshot["climbing_idx"]
                    max_force = float(last_fwd_snapshot["max_force"])

                if callback:
                    callback(iteration, list(energies), max_force)

                if stop_img is not None:
                    guard_report["stopped_by_guard"] = True
                    guard_report["stop_reason"] = (
                        f"Stopped after {guard_max_consec} consecutive sheet-guard triggers at image {stop_img}."
                    )
                    converged = False
                    break

                lbfgs_s_hist.clear()
                lbfgs_y_hist.clear()
                lbfgs_prev_x = None
                lbfgs_prev_g = None
                velocities = [np.zeros_like(x_coords[0]) for _ in range(n_images)]
            else:
                for i in range(1, n_images - 1):
                    guard_consec_counts[i] = 0
                guard_qm_dt = guard_qm_dt_init
                last_fwd_snapshot = {
                    "x_coords": [x.copy() for x in x_coords],
                    "energies": list(energies),
                    "gradients": [g.copy() for g in gradients],
                    "tangents": [t.copy() for t in tangents],
                    "forces": [f.copy() for f in forces],
                    "true_f": [f.copy() for f in true_f],
                    "image_states": list(image_states),
                    "grad_cache": [(c[0], c[1].copy()) if c is not None else None for c in image_grad_cache],
                    "climbing_idx": climbing_idx,
                    "max_force": float(max_force),
                }

        if not guard_triggered:
            if callback:
                callback(iteration, list(energies), max_force)

            can_converge = (not climb) or (climbing_idx is not None) or (not peaks)
            if can_converge and max_force < force_tol:
                converged = True
                break

        # 7. Coordinate update for intermediate images:
        #    Global L-BFGS with Sheppard cosine-alignment check and history-only resets
        #    (or damped QuickMin fallback after a sheet-guard rollback).
        step_opt = "quickmin" if guard_triggered else opt_mode
        if step_opt == "lbfgs" and n_images > 2:
            X_k = np.concatenate([x_coords[i] for i in range(1, n_images - 1)])
            F_k = np.concatenate([forces[i] for i in range(1, n_images - 1)])
            G_k = -F_k
            if climbing_idx != lbfgs_prev_climb:
                lbfgs_s_hist.clear()
                lbfgs_y_hist.clear()
                lbfgs_prev_x = None
                lbfgs_prev_g = None
            elif len(lbfgs_s_hist) >= 1 and max_force > max(2.5 * prev_step_max_force, prev_step_max_force + 0.12):
                # Sharp single-step force jump (e.g. non-conservative NEB tangent rotation):
                # drop stale curvature pairs but keep the new coordinates.
                lbfgs_s_hist.clear()
                lbfgs_y_hist.clear()
            elif lbfgs_prev_x is not None and lbfgs_prev_g is not None:
                s_k = X_k - lbfgs_prev_x
                y_k = G_k - lbfgs_prev_g
                sy_k = float(np.dot(s_k, y_k))
                sn_k = float(np.linalg.norm(s_k))
                yn_k = float(np.linalg.norm(y_k))
                if sy_k > 1e-10 * sn_k * yn_k:
                    lbfgs_s_hist.append(s_k)
                    lbfgs_y_hist.append(y_k)
                else:
                    lbfgs_s_hist.clear()
                    lbfgs_y_hist.clear()

            base_alpha = 0.35 if climbing_idx is not None else 0.50
            if not lbfgs_s_hist:
                d_k = base_alpha * F_k
            else:
                q = G_k.copy()
                k_len = len(lbfgs_s_hist)
                alphas = [0.0] * k_len
                rhos = [0.0] * k_len
                for j in range(k_len - 1, -1, -1):
                    sy_j = float(np.dot(lbfgs_s_hist[j], lbfgs_y_hist[j]))
                    rhos[j] = 1.0 / sy_j
                    alphas[j] = rhos[j] * float(np.dot(lbfgs_s_hist[j], q))
                    q = q - alphas[j] * lbfgs_y_hist[j]
                sy_last = float(np.dot(lbfgs_s_hist[-1], lbfgs_y_hist[-1]))
                yy_last = max(float(np.dot(lbfgs_y_hist[-1], lbfgs_y_hist[-1])), 1e-18)
                gamma = float(np.clip(sy_last / yy_last, 0.02, 1.0))
                r = gamma * q
                for j in range(k_len):
                    beta = rhos[j] * float(np.dot(lbfgs_y_hist[j], r))
                    r = r + lbfgs_s_hist[j] * (alphas[j] - beta)
                d_k = -r
                d_norm = float(np.linalg.norm(d_k))
                f_norm = float(np.linalg.norm(F_k))
                cos_a = float(np.dot(d_k, F_k)) / max(d_norm * f_norm, 1e-18)
                if cos_a < 0.20:
                    lbfgs_s_hist.clear()
                    lbfgs_y_hist.clear()
                    d_k = base_alpha * F_k

            dof_img = x_coords[0].size
            d_imgs = [d_k[idx_off * dof_img : (idx_off + 1) * dof_img] for idx_off in range(n_images - 2)]
            max_img_disp = max((float(np.linalg.norm(di)) for di in d_imgs), default=0.0)
            scale = 1.0
            if max_img_disp > step_limit:
                scale = min(scale, step_limit / max_img_disp)
            if climbing_idx is not None:
                climb_disp = float(np.linalg.norm(d_imgs[climbing_idx - 1]))
                climb_step_lim = min(float(step_limit), 0.06)
                if climb_disp > climb_step_lim:
                    scale = min(scale, climb_step_lim / climb_disp)
            if scale < 1.0:
                d_imgs = [di * scale for di in d_imgs]

            lbfgs_prev_x = X_k.copy()
            lbfgs_prev_g = G_k.copy()
            lbfgs_prev_climb = climbing_idx
            prev_step_max_force = float(max_force)

            for idx_off, i in enumerate(range(1, n_images - 1)):
                x_coords[i] += d_imgs[idx_off]
                images[i].atoms = unpack_coords(x_coords[i], images[i].atoms)
                ei, si = evaluate_image(i, x_coords[i])
                energies[i] = ei
                image_states[i] = si
        elif step_opt == "fire" and n_images > 2:
            f_dt_max_eff = fire_dt_max
            f_dt_min_eff = fire_dt_min

            f_vec = np.concatenate([forces[i] for i in range(1, n_images - 1)])
            v_vec = np.concatenate([velocities[i] for i in range(1, n_images - 1)])
            v_vec = v_vec + fire_dt * f_vec
            power = float(np.dot(f_vec, v_vec))
            f_norm_all = float(np.linalg.norm(f_vec))
            v_norm_all = float(np.linalg.norm(v_vec))
            if f_norm_all > 1e-12:
                v_vec = (1.0 - fire_alpha) * v_vec + fire_alpha * (v_norm_all / f_norm_all) * f_vec
            damped_reset = False
            if power > 0.0:
                fire_n_pos += 1
                if fire_n_pos > fire_n_min:
                    fire_dt = min(fire_dt * fire_f_inc, f_dt_max_eff)
                    fire_alpha *= fire_f_alpha
            else:
                fire_n_pos = 0
                fire_dt = max(fire_dt * fire_f_dec, f_dt_min_eff)
                fire_alpha = fire_alpha0
                v_vec = np.zeros_like(v_vec)
                damped_reset = True

            dof_img = x_coords[0].size
            d_imgs_f: List[np.ndarray] = []
            v_imgs_f: List[np.ndarray] = []
            reset_scale = 0.50
            for idx_off, i in enumerate(range(1, n_images - 1)):
                if damped_reset:
                    dx_i = reset_scale * fire_dt * forces[i]
                    v_i_new = np.zeros_like(forces[i])
                else:
                    v_i_new = v_vec[idx_off * dof_img : (idx_off + 1) * dof_img]
                    dx_i = fire_dt * v_i_new
                d_imgs_f.append(dx_i)
                v_imgs_f.append(v_i_new)

            max_img_disp = max((float(np.linalg.norm(di)) for di in d_imgs_f), default=0.0)
            scale = 1.0
            if max_img_disp > step_limit:
                scale = min(scale, step_limit / max_img_disp)
            if climbing_idx is not None:
                climb_disp = float(np.linalg.norm(d_imgs_f[climbing_idx - 1]))
                climb_step_lim = min(float(step_limit), 0.05)
                if climb_disp > climb_step_lim:
                    scale = min(scale, climb_step_lim / climb_disp)
            if scale < 1.0:
                d_imgs_f = [di * scale for di in d_imgs_f]
                if not damped_reset:
                    v_imgs_f = [vi * scale for vi in v_imgs_f]

            for idx_off, i in enumerate(range(1, n_images - 1)):
                velocities[i] = v_imgs_f[idx_off]
                x_coords[i] += d_imgs_f[idx_off]
                images[i].atoms = unpack_coords(x_coords[i], images[i].atoms)
                ei, si = evaluate_image(i, x_coords[i])
                energies[i] = ei
                image_states[i] = si
        else:
            dt_qm_eff = guard_qm_dt if guard_triggered else dt
            if guard_triggered:
                guard_qm_dt = max(0.08, 0.5 * guard_qm_dt)
            for i in range(1, n_images - 1):
                f_i = forces[i]
                v_i = velocities[i]

                f_norm = float(np.linalg.norm(f_i))
                if f_norm > 1e-12:
                    f_unit = f_i / f_norm
                    v_proj = float(np.dot(v_i, f_unit))
                    if v_proj > 0.0:
                        velocities[i] = v_proj * f_unit
                    else:
                        velocities[i] = np.zeros_like(v_i)
                else:
                    velocities[i] = np.zeros_like(v_i)

                # Coordinate displacement: dx = v * dt_qm_eff + 0.5 * f * dt_qm_eff^2
                dx = velocities[i] * dt_qm_eff + 0.5 * f_i * (dt_qm_eff ** 2)
                img_cap = float(step_limit)
                dx_norm = float(np.linalg.norm(dx))
                if dx_norm > img_cap:
                    dx = dx * (img_cap / dx_norm)

                x_coords[i] += dx
                velocities[i] += f_i * dt_qm_eff

                # Update atom positions in image deck
                images[i].atoms = unpack_coords(x_coords[i], images[i].atoms)

                # Re-evaluate energy at updated position
                ei, si = evaluate_image(i, x_coords[i])
                energies[i] = ei
                image_states[i] = si

        trajectory_energies.append(list(energies))

    for i in range(n_images):
        st_i = image_states[i]
        if st_i is not None and st_i.converged:
            vb_orbs = st_i.get("localized_orbitals_embedded", st_i.get("localized_orbitals"))
            if vb_orbs is not None:
                images[i]._vb_restart_orbitals = np.array(vb_orbs, copy=True)

    # 8. Compute final cumulative path distances
    path_distances = [0.0]
    for i in range(1, n_images):
        diff = np.linalg.norm(x_coords[i] - x_coords[i - 1])
        path_distances.append(float(path_distances[-1] + diff))

    # Identify Transition State (highest energy along pathway, prioritizing intermediate images)
    if n_images > 2:
        intermediate_energies = energies[1:-1]
        valid_indices = [idx for idx, e in enumerate(intermediate_energies, start=1) if not math.isnan(e)]
        if valid_indices:
            ts_idx = max(valid_indices, key=lambda idx: energies[idx])
        else:
            ts_idx = n_images // 2
    else:
        ts_idx = int(np.nanargmax(energies)) if not all(math.isnan(e) for e in energies) else 0

    ts_deck = images[ts_idx]
    ts_energy = energies[ts_idx]

    e_reactant = energies[0]
    e_product = energies[-1]

    barrier_fwd = max(0.0, ts_energy - e_reactant) if (not math.isnan(ts_energy) and not math.isnan(e_reactant)) else 0.0
    barrier_rev = max(0.0, ts_energy - e_product) if (not math.isnan(ts_energy) and not math.isnan(e_product)) else 0.0
    rxn_e = (e_product - e_reactant) if (not math.isnan(e_product) and not math.isnan(e_reactant)) else 0.0

    return NEBResult(
        converged=converged,
        num_iterations=iteration,
        images=images,
        energies=energies,
        path_distances=path_distances,
        barrier_forward=barrier_fwd,
        barrier_reverse=barrier_rev,
        reaction_energy=rxn_e,
        transition_state_index=ts_idx,
        transition_state_deck=ts_deck,
        transition_state_energy=ts_energy,
        climbing_image_enabled=bool(climb),
        trajectory_energies=trajectory_energies,
        final_states=image_states,
        final_max_force=float(max_force),
        sheet_guard_report=guard_report,
    )
