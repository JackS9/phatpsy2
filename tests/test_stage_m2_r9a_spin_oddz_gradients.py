"""Stage M2 (Spectator Library R9a) tests: spin-resolved & odd-Z frozen analytical gradients."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    _weighted_orth_density,
    _weighted_orth_density_dS,
    one_center_ao_matrices,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import (
    LocalizedVBDriver,
    _frozen_env_from_atom,
    build_surface_plaquette_vb_specs,
    run_localized_vb,
)


def _central_fd_subset(drv, deck, ref_state, checked_coords, h: float = 1.0e-4):
    """Evaluate central finite-difference gradient on ``checked_coords`` using ``warm_orbitals``."""
    warm = ref_state.get("localized_orbitals_embedded", ref_state.get("localized_orbitals"))
    n_atoms = len(deck.geometry)
    fd_vals = {}
    for ia, axis in checked_coords:
        dp = copy.deepcopy(deck)
        dm = copy.deepcopy(deck)
        for ja in range(n_atoms):
            if ja != ia:
                dp.geometry[ja].fixed = True
                dm.geometry[ja].fixed = True
        dp.geometry[ia].xyz[axis] += h
        dm.geometry[ia].xyz[axis] -= h
        rp, _ = drv._solve_deck_internal(
            dp,
            quiet=True,
            warm_orbitals=warm,
            return_grad_context=False,
            skip_koopmans=True,
        )
        rm, _ = drv._solve_deck_internal(
            dm,
            quiet=True,
            warm_orbitals=warm,
            return_grad_context=False,
            skip_koopmans=True,
        )
        fd_vals[(ia, axis)] = (float(rp["total_energy"]) - float(rm["total_energy"])) / (2.0 * h)
    return fd_vals


def test_weighted_orth_density_dS_finite_difference_oracle() -> None:
    rng = np.random.default_rng(42)
    n, m = 6, 4
    X = rng.standard_normal((n, n))
    S = X.T @ X + 2.0 * np.eye(n)
    S = 0.5 * (S + S.T)
    C = rng.standard_normal((n, m))
    w = np.array([1.0, 0.73, 0.41, 0.12], dtype=float)
    B = rng.standard_normal((n, n))
    A = 0.5 * (B + B.T)

    dS_ana = _weighted_orth_density_dS(S, C, w, A)
    eps = 1.0e-4
    dS_fd = np.zeros_like(S)
    for i in range(n):
        for j in range(i, n):
            E_ij = np.zeros_like(S)
            if i == j:
                E_ij[i, i] = eps
            else:
                E_ij[i, j] = 0.5 * eps
                E_ij[j, i] = 0.5 * eps
            Dp, _ = _weighted_orth_density(S + E_ij, C, w)
            Dm, _ = _weighted_orth_density(S - E_ij, C, w)
            fp = float(np.sum(A * Dp))
            fm = float(np.sum(A * Dm))
            val = (fp - fm) / (2.0 * eps)
            dS_fd[i, j] = val
            dS_fd[j, i] = val

    max_err = float(np.max(np.abs(dS_ana - dS_fd)))
    assert max_err <= 1.0e-10, f"dS analytic vs FD mismatch: {max_err:.3e}"

    # Unit-weight limit reduces identically to -D @ A @ D
    w_ones = np.ones(m, dtype=float)
    D1, _ = _weighted_orth_density(S, C, w_ones)
    dS_ones = _weighted_orth_density_dS(S, C, w_ones, A)
    assert np.allclose(dS_ones, -(D1 @ A @ D1), atol=1.0e-12, rtol=0.0)


def test_oddz_spectator_guard_prevents_anion_ag_and_h() -> None:
    for sym, z in (("Ag", 47), ("H", 1)):
        basis = atom_basis((0.0, 0.0, 0.0), sym, "SZ")
        S, _, _, _ = one_center_ao_matrices(basis, float(z))

        # Unpolarized neutral odd-Z spectator (must NOT become 48e Ag^- or 2e H^-)
        atom_neu = AtomConfig(id=f"{sym}1", element=sym, xyz=[0.0, 0.0, 0.0], active=False, basis="SZ")
        env_neu = _frozen_env_from_atom(atom_neu, basis, "SZ", use_atomic_rohf=False)
        assert not env_neu.has_spin_channels
        D_avg = (env_neu.C_occ * env_neu.occ_weights[None, :]) @ env_neu.C_occ.T
        assert 2.0 * float(np.sum(D_avg * S)) == pytest.approx(float(z), abs=1.0e-10)
        Da_n, Db_n = env_neu.spin_densities()
        assert float(np.sum(Da_n * S)) == pytest.approx(0.5 * z, abs=1.0e-10)
        assert float(np.sum(Db_n * S)) == pytest.approx(0.5 * z, abs=1.0e-10)

        # Spin-polarized odd-Z spectator
        for spin_lbl, flip_flag, expect_a, expect_b in (
            ("up", False, (z + 1) // 2, z // 2),
            ("down", True, z // 2, (z + 1) // 2),
        ):
            atom_sp = AtomConfig(
                id=f"{sym}_{spin_lbl}",
                element=sym,
                xyz=[0.0, 0.0, 0.0],
                active=False,
                basis="SZ",
                spin=spin_lbl,
            )
            env_sp = _frozen_env_from_atom(
                atom_sp, basis, "SZ", spin_flip=flip_flag, use_atomic_rohf=True
            )
            Da, Db = env_sp.spin_densities()
            assert float(np.sum(Da * S)) == pytest.approx(float(expect_a), abs=1.0e-10)
            assert float(np.sum(Db * S)) == pytest.approx(float(expect_b), abs=1.0e-10)
            assert float(np.sum((Da + Db) * S)) == pytest.approx(float(z), abs=1.0e-10)


def test_has_analytical_gradient_r9a_matrix() -> None:
    def _base_ctrl(**overrides) -> ControlConfig:
        kw = dict(
            basis="SZ",
            method="masked_vb",
            domain_mode="bond_local",
            vb_wavefunction="cas",
            integral_backend="sto_ng",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
        )
        kw.update(overrides)
        return ControlConfig.localized_vb(**kw)

    ni_emb_state = FrozenEnvironmentAtom.from_atomic_rohf(
        28.0, (4.71, 0.0, 0.0), atom_basis((4.71, 0.0, 0.0), "Ni", "SZ")
    )
    from phatpsy.spectator_library import frozen_env_to_embedded_state

    state_dict = frozen_env_to_embedded_state(
        ni_emb_state, element="Ni", basis_name="SZ"
    ).to_dict()

    # Enabled cases under Stage M2 (R9a)
    d_emb = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, embedded_state=state_dict),
        ],
        net_spin=2,
        control=_base_ctrl(),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_emb) is True

    d_lib = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                fixed_state=True,
                embedded_state="library://Ni_surface_100_fcc_SZ",
            ),
        ],
        net_spin=2,
        control=_base_ctrl(),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_lib) is True

    d_spin = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, spin="up"),
        ],
        net_spin=2,
        control=_base_ctrl(),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_spin) is True

    d_ag = CalculationDeck(
        geometry=[
            AtomConfig(id="Ag1", element="Ag", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ag2", element="Ag", xyz=[5.45, 0.0, 0.0], active=False),
        ],
        net_spin=1,
        control=_base_ctrl(),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_ag) is True

    # Gated cases (must remain False)
    d_sc = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, equivalent_to="Ni1"),
        ],
        net_spin=2,
        control=_base_ctrl(),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_sc) is False

    d_smooth = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, spin="up"),
        ],
        net_spin=2,
        control=_base_ctrl(spectator_projector_mode="core_smooth_pauli"),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_smooth) is False

    d_bath = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, spin="up"),
        ],
        net_spin=2,
        control=_base_ctrl(entangled_bath="oh_6orb"),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_bath) is False

    d_rc = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, spin="up"),
        ],
        net_spin=2,
        control=_base_ctrl(vb_ci_mode="restricted_config"),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_rc) is False

    d_sa = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, spin="up"),
        ],
        net_spin=2,
        control=_base_ctrl(vb_ci_state_average_degeneracy=True),
    )
    assert LocalizedVBDriver.has_analytical_gradient(d_sa) is False


def test_co_ni2_spin_resolved_embedded_state_analytical_vs_fd_gradient() -> None:
    from phatpsy.spectator_library import frozen_env_to_embedded_state

    ni2_env = FrozenEnvironmentAtom.from_atomic_rohf(
        28.0, (4.71, 0.0, 0.0), atom_basis((4.71, 0.0, 0.0), "Ni", "SZ")
    )
    ni2_dict = frozen_env_to_embedded_state(
        ni2_env, element="Ni", basis_name="SZ"
    ).to_dict()

    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="custom",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_cycles=300,
        convergence=1.0e-8,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=False),
            AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 3.45], active=True, fixed=False),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.65], active=True, fixed=False),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.15, -0.10],
                active=False,
                fixed=False,
                embedded_state=ni2_dict,
            ),
        ],
        net_spin=2,
        control=ctrl,
    )
    deck.control.vb_orbital_specs = build_surface_plaquette_vb_specs(deck)
    drv = LocalizedVBDriver(quiet=True)
    assert drv.has_analytical_gradient(deck) is True
    st_ana, g_ana = drv.energy_and_gradient(deck, method="auto")
    assert st_ana["embedding_diagnostics"]["spin_resolved_spectators"] is True
    trans_err = float(np.linalg.norm(np.sum(g_ana, axis=0)))
    assert trans_err <= 1.0e-10, f"CO/Ni2 translational sum={trans_err:.3e}"
    checked = [(0, 2), (1, 2), (2, 0), (3, 0)]
    fd_vals = _central_fd_subset(drv, deck, st_ana, checked, h=1.0e-4)
    max_err = max(abs(float(g_ana[ia, ax]) - fd_vals[(ia, ax)]) for ia, ax in checked)
    assert max_err <= 1.0e-6, f"CO/Ni2 analytic vs FD max err={max_err:.3e}\nana={g_ana}\nfd={fd_vals}"


def test_no_ni2_library_uri_analytical_vs_fd_gradient() -> None:
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="custom",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_cycles=300,
        convergence=1.0e-8,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=False),
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.35], active=True, fixed=False),
            AtomConfig(id="O1", element="O", xyz=[0.20, 0.0, 5.55], active=True, fixed=False),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, -0.10, 0.05],
                active=False,
                fixed=False,
                fixed_state=True,
                embedded_state="library://Ni_surface_100_fcc_SZ",
            ),
        ],
        net_spin=1,
        control=ctrl,
    )
    deck.control.vb_orbital_specs = build_surface_plaquette_vb_specs(deck)
    drv = LocalizedVBDriver(quiet=True)
    assert drv.has_analytical_gradient(deck) is True
    st_ana, g_ana = drv.energy_and_gradient(deck, method="auto")
    assert "Ni2" in st_ana["resolved_embedded_state_hashes"]
    assert st_ana["embedding_diagnostics"]["spin_resolved_spectators"] is True
    trans_err = float(np.linalg.norm(np.sum(g_ana, axis=0)))
    assert trans_err <= 1.0e-10, f"NO/Ni2 translational sum={trans_err:.3e}"
    checked = [(0, 2), (1, 0), (2, 2), (3, 0)]
    fd_vals = _central_fd_subset(drv, deck, st_ana, checked, h=1.0e-4)
    max_err = max(abs(float(g_ana[ia, ax]) - fd_vals[(ia, ax)]) for ia, ax in checked)
    assert max_err <= 1.0e-6, f"NO/Ni2 library:// analytic vs FD max err={max_err:.3e}\nana={g_ana}\nfd={fd_vals}"


@pytest.mark.parametrize("spec_spin", [None, "up"])
def test_ag2_oddz_unpolarized_and_spin_polarized_analytical_vs_fd_gradient(spec_spin) -> None:
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_cycles=200,
        vb_orbital_grad_tol=1.0e-8,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="Ag1", element="Ag", xyz=[0.0, 0.0, 0.0], active=True, fixed=False),
            AtomConfig(
                id="Ag2",
                element="Ag",
                xyz=[5.45, 0.10, -0.05],
                active=False,
                fixed=False,
                spin=spec_spin,
            ),
        ],
        net_spin=1,
        control=ctrl,
    )
    drv = LocalizedVBDriver(quiet=True)
    assert drv.has_analytical_gradient(deck) is True
    st_ana, g_ana = drv.energy_and_gradient(deck, method="auto")

    # 23 active [Kr]4d^10 core orbitals * 2 (46e, _core_shells_count(47)=23) + 1 neutral Ag spectator (47e) = 93.000e
    if spec_spin is not None:
        assert st_ana["embedding_diagnostics"]["spin_resolved_spectators"] is True
        assert st_ana["embedding_diagnostics"]["env_total_electrons"] == pytest.approx(93.0, abs=1.0e-10)
    else:
        assert st_ana["embedded_atoms"]["Ag2"].alpha_spin == pytest.approx(23.5, abs=1.0e-10)
        assert st_ana["embedded_atoms"]["Ag2"].beta_spin == pytest.approx(23.5, abs=1.0e-10)

    trans_err = float(np.linalg.norm(np.sum(g_ana, axis=0)))
    assert trans_err <= 1.0e-10, f"Ag2 translational sum={trans_err:.3e}"
    checked = [(0, 0), (1, 1)]
    fd_vals = _central_fd_subset(drv, deck, st_ana, checked, h=1.0e-4)
    max_err = max(abs(float(g_ana[ia, ax]) - fd_vals[(ia, ax)]) for ia, ax in checked)
    assert max_err <= 1.0e-6, (
        f"Ag2 (spin={spec_spin!r}) analytic vs FD max err={max_err:.3e}\nana={g_ana}\nfd={fd_vals}"
    )


def test_he_ni_closed_shell_active_nact0_spin_polarized_gradient() -> None:
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
        max_cycles=200,
        vb_orbital_grad_tol=1.0e-8,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True, fixed=False),
            AtomConfig(id="Ni1", element="Ni", xyz=[4.20, 0.10, -0.05], active=False, fixed=False, spin="up"),
        ],
        net_spin=0,
        control=ctrl,
    )
    drv = LocalizedVBDriver(quiet=True)
    assert drv.has_analytical_gradient(deck) is True
    st_ana, g_ana = drv.energy_and_gradient(deck, method="auto")
    _, g_fd = drv.energy_and_gradient(deck, method="finite_difference", finite_diff_step=1.0e-4)

    assert st_ana["embedding_diagnostics"]["spin_resolved_spectators"] is True
    max_err = float(np.max(np.abs(g_ana - g_fd)))
    trans_err = float(np.linalg.norm(np.sum(g_ana, axis=0)))
    assert max_err <= 1.0e-6, f"He/Ni (nact=0) analytic vs FD max err={max_err:.3e}\nana={g_ana}\nfd={g_fd}"
    assert trans_err <= 1.0e-10, f"He/Ni translational sum={trans_err:.3e}"
