# tests/test_neb.py
"""
Unit and integration tests for Nudged Elastic Band (NEB) and Climbing-Image NEB (CI-NEB)
transition state searching and reaction pathway optimization (Roadmap Section 4).
"""
import pytest
from pathlib import Path
import json
import math
import numpy as np

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.neb import (
    interpolate_images,
    calculate_tangents,
    calculate_neb_forces,
    neb_search,
    NEBResult,
    NEBImage,
)
from phatpsy.visualizer import generate_pathway_visualization_data, generate_pathway_html
from phatpsy.cli import main as cli_main

EXAMPLE_DIR = Path(__file__).parent.parent / "examples"


def test_interpolate_images_linear():
    """Verify linear coordinate interpolation across intermediate images."""
    deck_start = build_diatomic("N", "N", bond_length=2.0, units="bohr", basis="DZ", use_symmetry=False)
    deck_end = build_diatomic("N", "N", bond_length=3.0, units="bohr", basis="DZ", use_symmetry=False)

    images = interpolate_images(deck_start, deck_end, num_images=5)
    assert len(images) == 5

    # Check endpoints
    assert images[0].atoms[0].xyz[2] == pytest.approx(0.0, abs=1e-8)
    assert images[0].atoms[1].xyz[2] == pytest.approx(2.0, abs=1e-8)

    assert images[-1].atoms[0].xyz[2] == pytest.approx(0.0, abs=1e-8)
    assert images[-1].atoms[1].xyz[2] == pytest.approx(3.0, abs=1e-8)

    # Check midpoint (image 2: alpha=0.5 -> bond_length=2.5)
    assert images[2].atoms[0].xyz[2] == pytest.approx(0.0, abs=1e-8)
    assert images[2].atoms[1].xyz[2] == pytest.approx(2.5, abs=1e-8)

    # Basis and atom identity preserved
    for img in images:
        assert img.atoms[0].element == "N"
        assert img.atoms[1].element == "N"
        assert "N" in img.elements
        assert img.elements["N"].basis == "DZ"


def test_interpolate_images_validation_errors():
    """Verify error checking for mismatched atom counts or elements."""
    deck1 = build_diatomic("N", "N", bond_length=2.0)
    deck2 = build_diatomic("C", "O", bond_length=2.0)

    # Element mismatch
    with pytest.raises(ValueError, match="Element mismatch"):
        interpolate_images(deck1, deck2, num_images=5)

    # Atom count mismatch
    deck3 = CalculationDeck(
        title="Triatomic",
        control=ControlConfig(),
        geometry=[
            AtomConfig("N", [0.0, 0.0, 0.0], spin="up"),
            AtomConfig("N", [0.0, 0.0, 1.0], spin="down"),
            AtomConfig("N", [0.0, 0.0, 2.0], spin="up"),
        ],
        net_spin=1,
    )
    with pytest.raises(ValueError, match="Atom count mismatch"):
        interpolate_images(deck1, deck3, num_images=5)

    # Minimum images
    with pytest.raises(ValueError, match="num_images must be at least 3"):
        interpolate_images(deck1, deck1, num_images=2)


def test_calculate_tangents_improved():
    """Verify Henkelman-Jónsson upwind tangent evaluation."""
    # 3 collinear images along z-axis
    c0 = np.array([0.0, 0.0, 0.0])
    c1 = np.array([0.0, 0.0, 1.0])
    c2 = np.array([0.0, 0.0, 2.0])
    coords = [c0, c1, c2]

    # Case 1: Monotonically increasing energy (uphill: E0 < E1 < E2)
    energies_uphill = [0.0, 1.0, 2.0]
    tangents = calculate_tangents(coords, energies_uphill)
    np.testing.assert_allclose(tangents[1], [0.0, 0.0, 1.0])

    # Case 2: Monotonically decreasing energy (downhill: E0 > E1 > E2)
    energies_downhill = [2.0, 1.0, 0.0]
    tangents = calculate_tangents(coords, energies_downhill)
    np.testing.assert_allclose(tangents[1], [0.0, 0.0, 1.0])

    # Case 3: Energy peak at middle image (E1 > E0 and E1 > E2)
    energies_peak = [0.0, 2.0, 1.0]
    tangents = calculate_tangents(coords, energies_peak)
    # Unit vector along z
    assert np.linalg.norm(tangents[1]) == pytest.approx(1.0, abs=1e-8)
    assert tangents[1][2] > 0.0


def test_calculate_neb_forces_spring_and_climbing():
    """Verify perpendicular force projection, spring forces, and climbing-image force inversion."""
    c0 = np.array([0.0, 0.0, 0.0])
    c1 = np.array([0.0, 0.0, 1.0])
    c2 = np.array([0.0, 0.0, 2.5])  # Unequal spacing to induce non-zero spring force
    coords = [c0, c1, c2]
    energies = [0.0, 1.0, 0.5]

    tangents = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0])]

    # Potential gradient: has both parallel (z) and perpendicular (x) components
    grad1 = np.array([2.0, 0.0, 3.0])  # True force = -grad1 = [-2, 0, -3]
    gradients = [np.zeros(3), grad1, np.zeros(3)]

    k_spring = 0.5
    # For standard image 1:
    # d_plus = 1.5, d_minus = 1.0 -> d_plus - d_minus = 0.5
    # F_spring = 0.5 * 0.5 * [0, 0, 1] = [0, 0, 0.25]
    # F_true = [-2, 0, -3]
    # F_perp = F_true - (F_true . tau) * tau = [-2, 0, -3] - (-3)*[0,0,1] = [-2, 0, 0]
    # Total standard force = F_perp + F_spring = [-2, 0, 0.25]
    tot_f, true_f, spring_f = calculate_neb_forces(
        coords, energies, gradients, tangents, k_spring=k_spring, climbing_index=None
    )
    np.testing.assert_allclose(true_f[1], [-2.0, 0.0, -3.0])
    np.testing.assert_allclose(spring_f[1], [0.0, 0.0, 0.25])
    np.testing.assert_allclose(tot_f[1], [-2.0, 0.0, 0.25])

    # Now treat image 1 as climbing image:
    # Spring force is 0.
    # F_ci = F_true - 2 * (F_true . tau) * tau = [-2, 0, -3] - 2*(-3)*[0,0,1] = [-2, 0, +3]
    tot_ci, true_ci, spring_ci = calculate_neb_forces(
        coords, energies, gradients, tangents, k_spring=k_spring, climbing_index=1
    )
    np.testing.assert_allclose(spring_ci[1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(tot_ci[1], [-2.0, 0.0, 3.0])


def test_neb_result_export_and_visualization(tmp_path):
    """Verify NEBResult dictionary serialization, multi-frame XYZ export, and 3D HTML visualization."""
    deck_start = build_diatomic("N", "N", bond_length=2.0)
    deck_mid = build_diatomic("N", "N", bond_length=2.5)
    deck_end = build_diatomic("N", "N", bond_length=3.0)

    res = NEBResult(
        converged=True,
        num_iterations=12,
        images=[deck_start, deck_mid, deck_end],
        energies=[-109.89, -109.80, -109.85],
        path_distances=[0.0, 0.5, 1.0],
        barrier_forward=0.09,
        barrier_reverse=0.05,
        reaction_energy=0.04,
        transition_state_index=1,
        transition_state_deck=deck_mid,
        transition_state_energy=-109.80,
        climbing_image_enabled=True,
    )

    # Conversion to kcal/mol properties
    assert res.barrier_forward_kcal == pytest.approx(0.09 * 627.509474, abs=1e-2)
    assert res.barrier_reverse_kcal == pytest.approx(0.05 * 627.509474, abs=1e-2)

    # JSON export
    json_path = tmp_path / "neb_path.json"
    res.save_json(json_path)
    assert json_path.exists()
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["converged"] is True
    assert data["transition_state_index"] == 1
    assert len(data["images"]) == 3

    # Multi-frame XYZ export
    xyz_path = tmp_path / "neb_path.xyz"
    res.save_xyz(xyz_path)
    assert xyz_path.exists()
    content = xyz_path.read_text(encoding="utf-8")
    assert "Transition State" in content
    assert content.count("2\n") >= 3  # 2 atoms per frame, 3 frames

    # Plot pathway
    plot_path = tmp_path / "neb_curve.png"
    res.plot_pathway(output_path=plot_path)
    assert plot_path.exists()
    assert plot_path.stat().st_size > 5000

    # 3D Pathway HTML generation
    html_path = tmp_path / "neb_view.html"
    res.visualize(output_path=html_path, open_browser=False)
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "Three.js" in html_text or "three.min.js" in html_text
    assert "timeline-controls" in html_text
    assert "NEB Reaction Pathway" in html_text


def test_neb_search_n2_stretch():
    """
    Integration test: run CI-NEB on diatomic nitrogen bond extension (2.0 to 2.4 Bohrs) with 3 images.
    """
    deck_r = build_diatomic("N", "N", bond_length=2.0744, basis="DZ")
    deck_p = build_diatomic("N", "N", bond_length=2.300, basis="DZ")

    # Fast run with 3 images and 2 iterations to exercise the optimizer loop
    res = neb_search(
        initial_deck=deck_r,
        final_deck=deck_p,
        num_images=3,
        k_spring=0.1,
        max_iterations=2,
        force_tol=0.005,
        climb=True,
    )

    assert len(res.images) == 3
    assert len(res.energies) == 3
    assert res.transition_state_index in (0, 1, 2)
    assert res.barrier_forward >= 0.0
    assert len(res.path_distances) == 3
    assert res.path_distances[0] == 0.0
    assert res.path_distances[-1] > 0.0


def test_cli_neb(tmp_path):
    """Verify 'phatpsy neb' CLI command execution."""
    yaml_r = tmp_path / "reactant.yaml"
    yaml_p = tmp_path / "product.yaml"
    out_json = tmp_path / "neb_out.json"
    out_xyz = tmp_path / "neb_out.xyz"
    out_plot = tmp_path / "neb_out.png"

    deck_r = build_diatomic("N", "N", bond_length=2.0744, basis="DZ")
    deck_p = build_diatomic("N", "N", bond_length=2.200, basis="DZ")
    deck_r.to_yaml(yaml_r)
    deck_p.to_yaml(yaml_p)

    argv = [
        "neb",
        str(yaml_r),
        str(yaml_p),
        "-n", "3",
        "--max-iter", "2",
        "-o", str(out_json),
        "--xyz", str(out_xyz),
        "-p", str(out_plot),
    ]

    exit_code = cli_main(argv)
    assert exit_code == 0
    assert out_json.exists()
    assert out_xyz.exists()
    assert out_plot.exists()


def test_neb_molecular_eo_to_aa_isomerization():
    """
    Verify CI-NEB on a polyatomic molecular reaction pathway:
    Umbrella inversion of ammonia (NH3) through a planar D3h transition state.
    """
    from phatpsy.driver import PhatpsyDriver

    r_nh = 1.928
    z_n = 0.72
    r_h = float(np.sqrt(r_nh**2 - z_n**2))

    angles = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    h_coords = [[float(r_h * np.cos(a)), float(r_h * np.sin(a)), 0.0] for a in angles]

    geom_r = [("N", [0.0, 0.0, z_n])] + [("H", h) for h in h_coords]
    geom_p = [("N", [0.0, 0.0, -z_n])] + [("H", h) for h in h_coords]

    deck_r = build_molecule(geom_r, basis="SZ", title="NH3 Pyramidal Up", spins="up", net_spin=4)
    deck_p = build_molecule(geom_p, basis="SZ", title="NH3 Pyramidal Down", spins="up", net_spin=4)

    driver = PhatpsyDriver(quiet=True)
    res = neb_search(
        initial_deck=deck_r,
        final_deck=deck_p,
        driver=driver,
        num_images=3,
        max_iterations=1,
        climb=True,
        quiet=True,
    )

    # 3 images along 4-atom reaction coordinate
    assert len(res.images) == 3
    assert res.num_iterations >= 1
    assert res.climbing_image_enabled is True
    assert res.transition_state_index == 1
    assert res.barrier_forward_kcal is not None

    # Verify trajectory structures export
    d = res.to_dict()
    assert len(d["images"]) == 3
    assert d["climbing_image_enabled"] is True


def test_neb_lbfgs_optimizer_converges():
    """Verify global L-BFGS CI-NEB converges cleanly to the saddle on a 2D Muller-like potential."""
    from dataclasses import dataclass as _dc

    @_dc
    class _State:
        total_energy: float
        converged: bool = True

        def get(self, *_args, **_kwargs):
            return None

    class _DoubleWellDriver:
        @staticmethod
        def _eval(x: float, y: float):
            # V(x,y) = (x^2 - 1)^2 + 5 * (y - 0.35 * (1 - x^2))^2; saddle at (0, 0.35), V = 1.0 Ha
            u = 1.0 - x * x
            dy = y - 0.35 * u
            e = u * u + 5.0 * dy * dy
            gx = -4.0 * x * u + 10.0 * dy * (0.7 * x)
            gy = 10.0 * dy
            return float(e), np.array([gx, gy, 0.0], dtype=float)

        def run_deck(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            e, _ = self._eval(x, y)
            return _State(total_energy=e)

        def gradient(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            _, g = self._eval(x, y)
            return g.reshape(1, 3)

    dk_r = build_molecule([("H", [-1.0, 0.0, 0.0])], basis="SZ", title="Reactant", spins="up", net_spin=1)
    dk_p = build_molecule([("H", [1.0, 0.0, 0.0])], basis="SZ", title="Product", spins="up", net_spin=1)
    # Curved initial path with y = 0.0 (below saddle ridge y = 0.35) so L-BFGS must relax y & x
    res = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_DoubleWellDriver(),
        num_images=5,
        k_spring=0.5,
        max_iterations=35,
        force_tol=1e-3,
        step_limit=0.25,
        climb=True,
        warm_restart=False,
        quiet=True,
        optimizer="lbfgs",
    )
    assert res.converged is True
    assert res.final_max_force is not None and res.final_max_force < 1e-3
    assert res.transition_state_index == 2
    x_ts, y_ts, _ = res.transition_state_deck.geometry[0].xyz
    assert abs(x_ts) < 0.05 and abs(y_ts - 0.35) < 0.05
    assert abs(res.transition_state_energy - 1.0) < 1e-3


def test_neb_lbfgs_delayed_climbing_avoids_convex_wall_runaway():
    """Verify delayed CI activation + convex runaway guard relax an off-axis seed onto the exact saddle."""
    from dataclasses import dataclass as _dc

    @_dc
    class _State:
        total_energy: float
        converged: bool = True

        def get(self, *_args, **_kwargs):
            return None

    class _ExothermicWallDriver:
        @staticmethod
        def _eval(x: float, y: float):
            # Exothermic PES: R=(-1,0) E=0.0, TS=(0,0) E=+0.03, P=(+1,0) E=-0.07; convex wall in y
            a, b, c = 0.06, 0.2625, 0.60
            e = (
                0.03
                + a * (0.25 * (x ** 4) - 0.5 * (x ** 2))
                + b * ((x ** 5) / 5.0 - (x ** 3) / 3.0)
                + c * ((x ** 6) / 6.0 - 0.25 * (x ** 4))
                + 0.140625 * (y ** 2)
            )
            gx = x * (x * x - 1.0) * (a + b * x + c * (x * x))
            gy = 0.28125 * y
            return float(e), np.array([gx, gy, 0.0], dtype=float)

        def run_deck(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            e, _ = self._eval(x, y)
            return _State(total_energy=e)

        def gradient(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            _, g = self._eval(x, y)
            return g.reshape(1, 3)

    dk_r = build_molecule([("H", [-1.0, 0.0, 0.0])], basis="SZ", title="R", spins="up", net_spin=1)
    dk_p = build_molecule([("H", [1.0, 0.0, 0.0])], basis="SZ", title="P", spins="up", net_spin=1)
    # Seed interior images high on the y=0.8 convex wall (~+0.12 Ha > saddle energy +0.03 Ha)
    init_imgs = interpolate_images(dk_r, dk_p, num_images=5)
    for k in range(1, 4):
        init_imgs[k].geometry[0].xyz[1] = 0.8

    res = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_ExothermicWallDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=45,
        force_tol=1e-3,
        step_limit=0.12,
        climb=True,
        warm_restart=False,
        quiet=True,
        initial_images=init_imgs,
        optimizer="lbfgs",
    )
    assert res.converged is True
    assert res.final_max_force is not None and res.final_max_force < 1e-3
    x_ts, y_ts, _ = res.transition_state_deck.geometry[0].xyz
    assert abs(x_ts) < 0.03 and abs(y_ts) < 0.03
    assert abs(res.transition_state_energy - 0.03) < 5e-4


def test_interpolate_idpp_equal_chord_asymmetric_waypoint():
    """Verify IDPP with an asymmetric waypoint resamples at equal Euclidean chord lengths."""
    from phatpsy.neb import interpolate_idpp_images

    dk_r = build_molecule(
        [("N", [0.8, 0.0, 0.9]), ("O", [0.5, 0.0, 3.7])],
        basis="SZ",
        title="R_asym",
        spins="up",
        net_spin=2,
    )
    dk_p = build_molecule(
        [("N", [-0.6, 0.0, 0.4]), ("O", [2.7, 0.0, 1.6])],
        basis="SZ",
        title="P_asym",
        spins="up",
        net_spin=2,
    )
    wp = {"N1": [-0.40, 0.0, 0.50], "O1": [2.68, 0.0, 2.15]}
    imgs = interpolate_idpp_images(dk_r, dk_p, num_images=5, waypoint_coords=wp)
    assert len(imgs) == 5

    pts = np.array([
        np.concatenate([np.asarray(a.xyz, dtype=float) for a in im.geometry])
        for im in imgs
    ])
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert float(np.max(seg_lens) - np.min(seg_lens)) < 1e-6

    # Verify the resampled path still passes near the requested waypoint
    wp_vec = np.concatenate([np.asarray(wp["N1"], dtype=float), np.asarray(wp["O1"], dtype=float)])
    dists_to_wp = [float(np.linalg.norm(p - wp_vec)) for p in pts[1:-1]]
    assert min(dists_to_wp) < 0.6


def test_neb_lbfgs_rollback_handles_nonconservative_overshoot():
    """Verify monotonic force-rollback + QuickMin fallback converges on curved non-conservative tangent switches."""
    from dataclasses import dataclass as _dc

    @_dc
    class _State:
        total_energy: float
        converged: bool = True

        def get(self, *_args, **_kwargs):
            return None

    class _CurvedSaddleDriver:
        @staticmethod
        def _eval(x: float, y: float):
            yc = 0.55 * (1.0 - x * x)
            dy = y - yc
            dy_dx = 1.10 * x
            e = 0.04 * ((x * x - 1.0) ** 2) + 0.05 * ((x ** 3) / 3.0 - x) + 1.5 * (dy ** 2)
            gx = (x * x - 1.0) * (0.16 * x + 0.05) + 3.0 * dy * dy_dx
            gy = 3.0 * dy
            return float(e), np.array([gx, gy, 0.0], dtype=float)

        def run_deck(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            e, _ = self._eval(x, y)
            return _State(total_energy=e)

        def gradient(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            _, g = self._eval(x, y)
            return g.reshape(1, 3)

    dk_r = build_molecule([("H", [-1.0, 0.0, 0.0])], basis="SZ", title="R_curv", spins="up", net_spin=1)
    dk_p = build_molecule([("H", [1.0, 0.0, 0.0])], basis="SZ", title="P_curv", spins="up", net_spin=1)
    res = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_CurvedSaddleDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=55,
        force_tol=1e-3,
        step_limit=0.10,
        climb=True,
        warm_restart=False,
        quiet=True,
        optimizer="lbfgs",
        climb_activation_tol=0.05,
    )
    assert res.converged is True
    assert res.final_max_force is not None and res.final_max_force < 1e-3
    x_ts, y_ts, _ = res.transition_state_deck.geometry[0].xyz
    assert abs(x_ts - (-0.3125)) < 0.04
    assert abs(y_ts - 0.55 * (1.0 - (-0.3125) ** 2)) < 0.04


def test_neb_lbfgs_climbs_steep_inflection_barrier():
    """Verify CI-L-BFGS climbs a steep +3.4 eV barrier across an inflection point when starting below."""
    from dataclasses import dataclass as _dc

    @_dc
    class _State:
        total_energy: float
        converged: bool = True

        def get(self, *_args, **_kwargs):
            return None

    class _SharpBarrierDriver:
        @staticmethod
        def _eval(x: float, y: float):
            yc = 0.30 * (1.0 - x * x)
            dy = y - yc
            dy_dx = 0.60 * x
            bump = 0.125 * np.exp(-((x - 0.20) / 0.28) ** 2)
            dbump = bump * (-2.0 * (x - 0.20) / (0.28 ** 2))
            slope = 0.011 * (x + 1.0)
            e = bump + slope + 1.5 * (dy ** 2)
            gx = dbump + 0.011 + 3.0 * dy * dy_dx
            gy = 3.0 * dy
            return float(e), np.array([gx, gy, 0.0], dtype=float)

        def run_deck(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            e, _ = self._eval(x, y)
            return _State(total_energy=e)

        def gradient(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            _, g = self._eval(x, y)
            return g.reshape(1, 3)

    coords = [[-1.0, 0.0, 0.0], [-0.60, 0.20, 0.0], [-0.15, 0.29, 0.0], [0.65, 0.17, 0.0], [1.0, 0.0, 0.0]]
    init_imgs = [build_molecule([("H", c)], basis="SZ", title=f"I{k}", spins="up", net_spin=1) for k, c in enumerate(coords)]

    res = neb_search(
        initial_deck=init_imgs[0],
        final_deck=init_imgs[-1],
        driver=_SharpBarrierDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=40,
        force_tol=0.003,
        step_limit=0.10,
        climb=True,
        warm_restart=False,
        quiet=True,
        initial_images=init_imgs,
        optimizer="lbfgs",
        climb_activation_tol=0.045,
    )
    assert res.converged is True
    assert res.final_max_force is not None and res.final_max_force < 0.003
    x_ts, y_ts, _ = res.transition_state_deck.geometry[0].xyz
    assert abs(x_ts - 0.20) < 0.03
    assert abs(y_ts - 0.30 * (1.0 - 0.20 ** 2)) < 0.03


def test_neb_sheet_guard_triggers_rollback_and_stops_on_repeated_snap():
    """Verify NEB sheet guard detects inactive-sigma & reverse-sheet snaps, rolls back to QuickMin, and stops at 3 hits."""
    from dataclasses import dataclass as _dc

    @_dc
    class _State:
        total_energy: float
        converged: bool = True

        def get(self, *_args, **_kwargs):
            return None

    class _BarrierDriver:
        @staticmethod
        def _eval(x: float, y: float):
            e = 0.05 * ((x * x - 1.0) ** 2) + 1.5 * (y ** 2)
            gx = 0.20 * x * (x * x - 1.0)
            gy = 3.0 * y
            return float(e), np.array([gx, gy, 0.0], dtype=float)

        def run_deck(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            e, _ = self._eval(x, y)
            return _State(total_energy=e)

        def gradient(self, deck, **_kwargs):
            x, y, _ = deck.geometry[0].xyz
            _, g = self._eval(x, y)
            return g.reshape(1, 3)

    dk_r = build_molecule([("H", [-1.0, 0.0, 0.0])], basis="SZ", title="R_sg", spins="up", net_spin=1)
    dk_p = build_molecule([("H", [1.0, 0.0, 0.0])], basis="SZ", title="P_sg", spins="up", net_spin=1)

    # 1) Secondary near-degeneracy (0.023 eV below forward) must NOT false-trigger (< 0.05 eV margin)
    res_near = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_BarrierDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=25,
        force_tol=1e-3,
        step_limit=0.20,
        climb=True,
        warm_restart=False,
        quiet=True,
        optimizer="lbfgs",
        seed_mode="forward",
        sheet_guard={
            "enabled": True,
            "in_sig_threshold": 0.50,
            "rev_energy_margin_ev": 0.05,
            "in_sig_fn": lambda _st, _dk: 0.14,
            "rev_eval_fn": lambda _idx, x, _dk: _BarrierDriver._eval(float(x[0]), float(x[1]))[0] - (0.023 / 27.211386245988),
        },
    )
    assert res_near.converged is True
    assert res_near.sheet_guard_report is not None
    assert res_near.sheet_guard_report["triggers"] == []
    assert res_near.sheet_guard_report["stopped_by_guard"] is False

    # 2) Primary in_sig >= 0.50 on reverse-seeded middle image triggers rollback + damped QuickMin, then stops at 3 hits
    init_rev = interpolate_images(dk_r, dk_p, num_images=5)
    # Place image 2 slightly off-center with y=0.25 so it moves on iter 1, while in_sig stays >= 0.50 on image 2
    init_rev[2].geometry[0].xyz = [0.05, 0.25, 0.0]
    seen_coords_on_iter: List[Tuple[int, float]] = []

    def _in_sig_snap(_st, dk):
        x0 = float(dk.geometry[0].xyz[0])
        return 0.78 if abs(x0) < 0.30 else 0.12

    res_stop = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_BarrierDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=20,
        force_tol=1e-3,
        step_limit=0.15,
        climb=True,
        warm_restart=False,
        quiet=True,
        initial_images=init_rev,
        optimizer="lbfgs",
        callback=lambda it, _es, _mf: seen_coords_on_iter.append((it, len(_es))),
        sheet_guard={
            "enabled": True,
            "in_sig_threshold": 0.50,
            "rev_energy_margin_ev": 0.05,
            "max_consecutive_triggers": 3,
            "damped_qm_dt": 0.35,
            "in_sig_fn": _in_sig_snap,
            "rev_eval_fn": lambda _idx, x, _dk: _BarrierDriver._eval(float(x[0]), float(x[1]))[0],
        },
    )
    assert res_stop.converged is False
    assert res_stop.sheet_guard_report is not None
    assert res_stop.sheet_guard_report["stopped_by_guard"] is True
    assert res_stop.num_iterations == 3
    trigs = res_stop.sheet_guard_report["triggers"]
    assert len(trigs) == 3
    assert [t["consecutive_count"] for t in trigs] == [1, 2, 3]
    assert all(t["image"] == 2 and t["reason"] == "in_sig" for t in trigs)

    # 3) Single secondary rev_energy > 0.05 eV snap after clean iter 1 rolls back and recovers
    snap_state = {"tripped_once": False}

    def _rev_eval_transient(idx, x, _dk):
        e_fwd = _BarrierDriver._eval(float(x[0]), float(x[1]))[0]
        if idx == 2 and not snap_state["tripped_once"] and float(x[1]) < -1e-6 or (idx == 2 and not snap_state["tripped_once"] and abs(float(x[0])) > 0.02 and len(trigs_seen) >= 1):
            return e_fwd - (0.12 / 27.211386245988)
        return e_fwd + 0.01

    trigs_seen: List[int] = []
    # Simpler deterministic rollback check: iter 1 clean (y=0.2 -> L-BFGS moves y toward 0),
    # reverse sheet drops below by 0.12 eV ONLY while x_2 is at the L-BFGS trial coordinate, then rollback + QM settles
    init_rb = interpolate_images(dk_r, dk_p, num_images=5)
    init_rb[2].geometry[0].xyz = [0.25, 0.0, 0.0]

    def _rev_one_shot(idx, x, _dk):
        e_fwd = _BarrierDriver._eval(float(x[0]), float(x[1]))[0]
        # Clean at initial x=0.25; on first step when x[0] < 0.24 trigger once, then mark tripped_once
        if idx == 2 and not snap_state["tripped_once"] and float(x[0]) < 0.245:
            snap_state["tripped_once"] = True
            return e_fwd - (0.12 / 27.211386245988)
        return e_fwd + 0.005

    res_rb = neb_search(
        initial_deck=dk_r,
        final_deck=dk_p,
        driver=_BarrierDriver(),
        num_images=5,
        k_spring=0.20,
        max_iterations=30,
        force_tol=1e-3,
        step_limit=0.15,
        climb=True,
        warm_restart=False,
        quiet=True,
        initial_images=init_rb,
        optimizer="lbfgs",
        sheet_guard={
            "enabled": True,
            "in_sig_threshold": 0.50,
            "rev_energy_margin_ev": 0.05,
            "max_consecutive_triggers": 3,
            "damped_qm_dt": 0.35,
            "in_sig_fn": lambda _st, _dk: 0.10,
            "rev_eval_fn": _rev_one_shot,
        },
    )
    assert res_rb.converged is True
    assert res_rb.sheet_guard_report is not None
    assert len(res_rb.sheet_guard_report["triggers"]) == 1
    assert res_rb.sheet_guard_report["triggers"][0]["reason"] == "rev_energy"
    assert res_rb.sheet_guard_report["triggers"][0]["image"] == 2
    assert res_rb.sheet_guard_report["stopped_by_guard"] is False








