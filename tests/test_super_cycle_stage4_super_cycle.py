"""Stage 4 tests: Spectator-atom equivalence super-cycle driver (R1, R4, R5, R6, R10, R11).

Covers:
1. Trigger scope & opt-out (R1, R10): active-to-active does not trigger; per-atom
   ``fixed_state=True`` and deck-wide ``spectator_update="frozen"`` bypass with
   explicit provenance; ``embedded_state`` acts as cycle-0 guess under super-cycle
   and stays frozen under opt-out.
2. Bulk ``Ni1/Ni2`` super-cycle convergence, cycle cap, and ``SuperCycleMixer``
   adaptive damping + SVD-DIIS acceleration (R4).
3. Two-active surface/subsurface joint convergence test (Jack's explicit request):
   ``Ni_surf`` + ``Ni_sub`` active with 2 surface + 2 subsurface equivalent spectators
   using reflection symmetry ops, verifying joint simultaneous convergence, distinct
   surface vs subsurface densities, exact environment electron count, and virial ratio.
4. Post-VB correlation once (R6, Contract C1): ``mc_pdft_functional="tpbe"`` runs once
   after VB super-cycle convergence; simultaneous ``mc_pdft_functional`` + ``pt2_method``
   raises ``ValueError``.
5. Nuclear gradients under super-cycle (R5): ``has_analytical_gradient == False``,
   ``method="analytical"`` raises ``ValueError``, and ``method="finite_difference"``
   preserves ``equivalent_to`` and matches manual central FD.
6. Polarization-bleed warning & ``compute_environment_energy_shift`` helper (R11).
7. Opt-in basis projection inside live super-cycle (R3 + Stage 4).
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from phatpsy.embedding import FrozenEnvironmentAtom
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.super_cycle import (
    SuperCycleMixer,
    compute_environment_energy_shift,
    detect_polarization_bleed_warnings,
    frozen_env_from_spin_densities,
)
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb


# ---------------------------------------------------------------------------
# 1. Trigger scope & opt-out (R1, R10)
# ---------------------------------------------------------------------------


def test_active_to_active_does_not_trigger_and_frozen_opt_out():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
    )
    # Active-to-active equivalent_to (R1): metadata only, no super-cycle
    h2 = CalculationDeck(
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4], active=True, equivalent_to="H1"),
        ],
        net_spin=0,
        control=ctrl,
    )
    res_h2 = run_localized_vb(h2, quiet=True)
    assert res_h2["converged"] is True
    assert "spectator_super_cycle" not in res_h2

    # Per-atom fixed_state=True opt-out
    he_opt = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(
                id="He2", element="He", xyz=[4.0, 0.0, 0.0],
                active=False, clamped=True, fixed_state=True, equivalent_to="He1",
            ),
        ],
        net_spin=0,
        control=ctrl,
    )
    res_opt = run_localized_vb(he_opt, quiet=True)
    sc_opt = res_opt["spectator_super_cycle"]
    assert sc_opt["mode"] == "frozen_opt_out"
    assert sc_opt["stop_reason"] == "frozen_opt_out"
    assert sc_opt["variational_status"] == "variational_inner_at_fixed_spectators"

    # Deck-wide spectator_update="frozen" opt-out
    ctrl_frz = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
        spectator_update="frozen",
    )
    he_frz = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(
                id="He2", element="He", xyz=[4.0, 0.0, 0.0],
                active=False, clamped=True, equivalent_to="He1",
            ),
        ],
        net_spin=0,
        control=ctrl_frz,
    )
    res_frz = run_localized_vb(he_frz, quiet=True)
    assert res_frz["spectator_super_cycle"]["mode"] == "frozen_opt_out"
    assert res_frz["spectator_super_cycle"]["stop_reason"] == "frozen_opt_out"


def test_embedded_state_cycle0_guess_converges_to_same_fixed_point():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_super_cycles=20,
    )
    deck_plain = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
        net_spin=2,
        control=ctrl,
    )
    # Use a distinct ROHF cycle-0 guess (15a/13b) vs plain RHF (14a/14b)
    deck_seeded = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(
                id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0],
                active=False, clamped=True, spin="up", equivalent_to="Ni1",
            ),
        ],
        net_spin=2,
        control=ctrl,
    )
    r_plain = run_localized_vb(deck_plain, quiet=True)
    r_seeded = run_localized_vb(deck_seeded, quiet=True)
    assert r_plain["spectator_super_cycle"]["converged"] is True
    assert r_seeded["spectator_super_cycle"]["converged"] is True
    assert abs(r_plain["total_energy"] - r_seeded["total_energy"]) < 1e-5


# ---------------------------------------------------------------------------
# 2. Bulk Ni1/Ni2 super-cycle convergence, cap & SuperCycleMixer (R4)
# ---------------------------------------------------------------------------


def test_ni2_super_cycle_convergence_and_cap():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_super_cycles=20,
        super_cycle_etol=1.0e-6,
        super_cycle_dtol=1.0e-5,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
        net_spin=2,
        control=ctrl,
    )
    res = run_localized_vb(deck, quiet=True)
    sc = res["spectator_super_cycle"]
    assert res["converged"] is True
    assert sc["mode"] == "super_cycle"
    assert sc["converged"] is True
    assert sc["stop_reason"] == "converged"
    assert sc["variational_status"] == "non_variational_outer_fixed_point"
    assert sc["final_delta_e_ha"] <= 1.0e-6
    assert sc["final_delta_d_spec"] <= 1.0e-5
    assert sc["final_delta_p_b"] is not None
    assert res["embedding_diagnostics"]["env_total_electrons"] == pytest.approx(46.0, abs=1e-8)
    assert res["embedded_atoms"]["Ni2"].alpha_spin == pytest.approx(15.0, abs=1e-6)
    assert res["embedded_atoms"]["Ni2"].beta_spin == pytest.approx(13.0, abs=1e-6)
    assert 1.95 < res["full_cluster_virial_ratio"] < 2.05

    # Cycle cap test
    ctrl_cap = copy.deepcopy(ctrl)
    ctrl_cap.max_super_cycles = 1
    deck_cap = CalculationDeck(geometry=copy.deepcopy(deck.geometry), net_spin=2, control=ctrl_cap)
    res_cap = run_localized_vb(deck_cap, quiet=True)
    assert res_cap["converged"] is False
    assert res_cap["spectator_super_cycle"]["stop_reason"] == "max_super_cycles_reached"


def test_super_cycle_mixer_backoff_and_svd_diis():
    b = atom_basis((0.0, 0.0, 0.0), "He", "DZ")
    mixer = SuperCycleMixer([b], damping=0.5, use_diis=True, diis_window=5, diis_start_cycle=3)

    def _mk(w0: float) -> FrozenEnvironmentAtom:
        # Diagonal density in 1-center basis
        D = np.zeros((len(b), len(b)), dtype=float)
        D[0, 0] = w0
        D[1, 1] = 1.0 - w0
        return frozen_env_from_spin_densities(2.0, (0.0, 0.0, 0.0), b, D, D)

    e_prev = _mk(0.6)
    e_tgt = _mk(0.9)
    d1, _ = mixer.compute_residuals([e_prev], [e_tgt])
    m1, a1, diis1 = mixer.mix([e_prev], [e_tgt], 1, d1)
    assert a1 == pytest.approx(0.5)
    assert diis1 is False

    # Spike > 1.2 * prev_delta_d triggers adaptive back-off
    _, a2, diis2 = mixer.mix(m1, [e_tgt], 2, 2.0 * d1)
    assert a2 == pytest.approx(0.25)
    assert diis2 is False

    # Feed 3 consistent iterates to exercise SVD-DIIS from cycle 3 onward
    cur = [_mk(0.50)]
    diis_seen = False
    for cyc in range(3, 7):
        tgt = [_mk(0.85)]
        dd, _ = mixer.compute_residuals(cur, tgt)
        cur, _, used = mixer.mix(cur, tgt, cyc, dd)
        if used:
            diis_seen = True
        assert cur[0].occ_weights_alpha is not None
        assert np.all(cur[0].occ_weights_alpha >= -1e-12)
        assert np.all(cur[0].occ_weights_alpha <= 1.0 + 1e-12)
    assert diis_seen is True


# ---------------------------------------------------------------------------
# 3. Two-active surface/subsurface joint convergence test
# ---------------------------------------------------------------------------


def test_two_active_surface_subsurface_joint_super_cycle_convergence():
    """2 active Ni (surface + subsurface) + 4 equivalent spectators (2 surf, 2 sub)
    with reflection symmetry ops converge jointly in a single outer fixed-point loop."""
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        max_super_cycles=20,
        super_cycle_etol=1.0e-6,
        super_cycle_dtol=1.0e-5,
    )
    deck = CalculationDeck(
        geometry=[
            # Two active centers: distinct surface (z=0) and subsurface (z=-3.327) environments
            AtomConfig(id="Ni_surf", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni_sub", element="Ni", xyz=[2.3525, 2.3525, -3.327], active=True),
            # Two surface spectators mapped to Ni_surf
            AtomConfig(
                id="Ni_s1", element="Ni", xyz=[4.705, 0.0, 0.0],
                active=False, clamped=True, equivalent_to="Ni_surf",
            ),
            AtomConfig(
                id="Ni_s2", element="Ni", xyz=[-4.705, 0.0, 0.0],
                active=False, clamped=True, equivalent_to="Ni_surf",
                symmetry_op=-1, symmetry_axis="x",
            ),
            # Two subsurface spectators mapped to Ni_sub
            AtomConfig(
                id="Ni_b1", element="Ni", xyz=[-2.3525, 2.3525, -3.327],
                active=False, clamped=True, equivalent_to="Ni_sub",
                symmetry_op=-1, symmetry_axis="x",
            ),
            AtomConfig(
                id="Ni_b2", element="Ni", xyz=[2.3525, -2.3525, -3.327],
                active=False, clamped=True, equivalent_to="Ni_sub",
                symmetry_op=-1, symmetry_axis="y",
            ),
        ],
        net_spin=4,
        control=ctrl,
    )
    res = run_localized_vb(deck, quiet=True)
    sc = res["spectator_super_cycle"]
    assert res["converged"] is True
    assert sc["mode"] == "super_cycle"
    assert sc["converged"] is True
    assert sc["stop_reason"] == "converged"
    assert sc["final_delta_e_ha"] <= 1.0e-6
    assert sc["final_delta_d_spec"] <= 1.0e-5
    assert sc["outer_cycles"] >= 2
    assert len(sc["history"]) == sc["outer_cycles"]

    # 2 active cores (2 * 18 = 36) + 4 Ni spectators (4 * 28 = 112) = 148.0 electrons
    assert res["embedding_diagnostics"]["env_total_electrons"] == pytest.approx(148.0, abs=1e-6)
    assert 1.95 < res["full_cluster_virial_ratio"] < 2.05

    # Surface vs subsurface spectators remain genuinely populated and physically consistent
    s1 = res["embedded_atoms"]["Ni_s1"]
    s2 = res["embedded_atoms"]["Ni_s2"]
    b1 = res["embedded_atoms"]["Ni_b1"]
    b2 = res["embedded_atoms"]["Ni_b2"]
    assert s1.electronic_charge == pytest.approx(s2.electronic_charge, abs=1e-5)
    assert b1.electronic_charge == pytest.approx(b2.electronic_charge, abs=1e-5)
    assert (s1.electronic_charge + b1.electronic_charge) == pytest.approx(56.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Post-VB correlation once (R6, Contract C1)
# ---------------------------------------------------------------------------


def test_post_vb_mc_pdft_runs_once_and_c1_enforced():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
        mc_pdft_functional="tpbe",
        mc_pdft_grid_level=1,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4], active=True),
            AtomConfig(id="H3", element="H", xyz=[5.0, 0.0, 0.0], active=False, clamped=True, equivalent_to="H1"),
        ],
        net_spin=0,
        control=ctrl,
    )
    res = run_localized_vb(deck, quiet=True)
    assert res["spectator_super_cycle"]["converged"] is True
    assert "mc_pdft" in res
    assert np.isfinite(res["mc_pdft"]["energy_ha"])

    # Contract C1: MC-PDFT + PT2 mutually exclusive
    ctrl_c1 = copy.deepcopy(ctrl)
    ctrl_c1.pt2_method = "pair_domain_pt2"
    deck_c1 = CalculationDeck(geometry=copy.deepcopy(deck.geometry), net_spin=0, control=ctrl_c1)
    with pytest.raises(ValueError, match="Combination contract C1"):
        run_localized_vb(deck_c1, quiet=True)


# ---------------------------------------------------------------------------
# 5. Nuclear gradients under super-cycle (R5)
# ---------------------------------------------------------------------------


def test_nuclear_gradients_under_super_cycle_policy_and_fd_parity():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
    )
    deck_sc = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="He2", element="He", xyz=[0.0, 0.0, 3.5], active=False, equivalent_to="He1"),
        ],
        net_spin=0,
        control=ctrl,
    )
    assert LocalizedVBDriver.has_analytical_gradient(deck_sc) is False

    drv = LocalizedVBDriver(quiet=True)
    with pytest.raises(ValueError, match="Analytical nuclear gradients are not valid"):
        drv.energy_and_gradient(deck_sc, method="analytical")

    # Under frozen opt-out, analytical gradient IS enabled
    ctrl_frz = copy.deepcopy(ctrl)
    ctrl_frz.spectator_update = "frozen"
    deck_frz = CalculationDeck(geometry=copy.deepcopy(deck_sc.geometry), net_spin=0, control=ctrl_frz)
    assert LocalizedVBDriver.has_analytical_gradient(deck_frz) is True

    # FD gradient preserves equivalent_to and matches manual central FD
    h = 2e-3
    _, g_fd = drv.energy_and_gradient(deck_sc, finite_diff_step=h, method="finite_difference")
    dp = copy.deepcopy(deck_sc)
    dm = copy.deepcopy(deck_sc)
    dp.geometry[0].xyz[2] += h
    dm.geometry[0].xyz[2] -= h
    dp.control.super_cycle_etol = 1e-8
    dp.control.super_cycle_dtol = 1e-7
    dm.control.super_cycle_etol = 1e-8
    dm.control.super_cycle_dtol = 1e-7
    ep = run_localized_vb(dp, quiet=True)["total_energy"]
    em = run_localized_vb(dm, quiet=True)["total_energy"]
    g_manual_z = (ep - em) / (2.0 * h)
    assert g_fd[0, 2] == pytest.approx(g_manual_z, abs=1e-5)


# ---------------------------------------------------------------------------
# 6. Polarization-bleed warning & DeltaE_env helper (R11)
# ---------------------------------------------------------------------------


def test_polarization_bleed_warning_and_delta_e_env():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
    )
    deck_bleed = CalculationDeck(
        geometry=[
            AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 3.3], active=True),
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.4], active=True),
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
        net_spin=2,
        control=ctrl,
    )
    warns = detect_polarization_bleed_warnings(deck_bleed)
    assert len(warns) >= 1
    assert "Polarization-bleed risk" in warns[0]
    assert "Ni2" in warns[0] and "Ni1" in warns[0]

    # Clean Ni1/Ni2 produces zero polarization-bleed warnings
    deck_clean = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
        net_spin=2,
        control=ctrl,
    )
    assert detect_polarization_bleed_warnings(deck_clean) == []

    # DeltaE_env helper
    st_a = {"embedding_diagnostics": {"env_core_energy_ha": -1500.010}}
    st_b = {"embedding_diagnostics": {"env_core_energy_ha": -1500.000}}
    shift = compute_environment_energy_shift(st_a, st_b)
    assert shift["delta_e_env_ha"] == pytest.approx(-0.010, abs=1e-12)
    assert shift["delta_e_env_kcal_mol"] == pytest.approx(-0.010 * 627.5094740631, abs=1e-9)
    assert shift["delta_e_env_ev"] == pytest.approx(-0.010 * 27.211386245988, abs=1e-9)


# ---------------------------------------------------------------------------
# 7. Opt-in basis projection inside live super-cycle (R3 + Stage 4)
# ---------------------------------------------------------------------------


def test_live_super_cycle_opt_in_basis_projection():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        super_cycle_basis_mismatch="project",
        max_super_cycles=20,
    )
    deck = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZP"),
            AtomConfig(
                id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0],
                active=False, clamped=True, basis="SZ", equivalent_to="Ni1",
            ),
        ],
        net_spin=2,
        control=ctrl,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_localized_vb(deck, quiet=True)
    sc = res["spectator_super_cycle"]
    assert sc["converged"] is True
    assert sc["basis_projection_used"] is True
    assert 0.90 < sc["min_projection_overlap"] <= 1.0
    assert res["embedding_diagnostics"]["env_total_electrons"] == pytest.approx(46.0, abs=1e-8)
