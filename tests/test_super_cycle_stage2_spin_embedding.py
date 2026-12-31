"""Stage 2 tests: Spin-resolved spectator embedding Level S1 (R2, R7).

Covers:
1. ``FrozenEnvironmentAtom.from_atomic_rohf`` for neutral Ni (``SZ``, ``DZ``, ``DZP``):
   exact ``15.0`` alpha, ``13.0`` beta, ``28.000`` total electrons, rank-13 closed
   projector, gauge-invariant spin-density norm, and ``with_spin_flip`` swap.
2. Near-zero spin density warning when calling ``with_spin_flip`` on closed-shell
   atoms (He and closed-shell Ni 14a/14b).
3. Relative ``spin_flip`` semantics, YAML round-trip, and FCC ``Ni13`` star-AFM
   validation (no ``NonBipartiteSpinGraphError`` + frustration note).
4. ``embed_from_full_integrals`` Level S1: exact electron counts across overlapping
   Ni atoms, weighted spin-averaged fallback, closed-shell regression parity, and
   ``pyscf_ctx`` incore parity with dense ERI.
5. Finite-difference gradient check for ``cas_energy_and_gradient`` with spin-split
   ``(h_alpha, h_beta)`` for both high-spin 1-det ``(nact, 0)`` and multi-det ``(2, 1)``.
6. End-to-end ``run_localized_vb`` FM (``15a/13b``) vs AFM (``13a/15b``) Ni spectator
   exchange splitting, exact environment electron count, physical full-cluster virial
   ratio, ``has_analytical_gradient`` (``True`` for frozen spin-resolved spectators
   under Stage M2 ``R9a``, ``False`` for super-cycle spectators), and closed-shell active spin invariance.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from phatpsy.embedding import (
    EmbeddedAOIntegrals,
    FrozenEnvironmentAtom,
    _weighted_orth_density,
    embed_from_full_integrals,
    one_center_ao_matrices,
)
from phatpsy.localized_vb import (
    atom_basis,
    cas_energy_and_gradient,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb


def _atomic_rohf_energy(env: FrozenEnvironmentAtom) -> float:
    S, T, V, eri = one_center_ao_matrices(env.basis, env.z_nuc)
    h = 0.5 * ((T + V) + (T + V).T)
    n = len(env.basis)
    Jm = eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
    D_a, D_b = env.spin_densities()
    D_tot = D_a + D_b
    J_tot = (Jm @ D_tot.ravel()).reshape(n, n)
    K_a = (Km @ D_a.ravel()).reshape(n, n)
    K_b = (Km @ D_b.ravel()).reshape(n, n)
    F_a = h + J_tot - K_a
    F_b = h + J_tot - K_b
    return 0.5 * (float(np.sum(D_a * (h + F_a))) + float(np.sum(D_b * (h + F_b))))


# ---------------------------------------------------------------------------
# 1. FrozenEnvironmentAtom.from_atomic_rohf (Ni SZ, DZ, DZP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis_name", ["SZ", "DZ", "DZP"])
def test_ni_atomic_rohf_exact_counts_projector_and_spin_flip(basis_name: str):
    center = (0.0, 0.0, 0.0)
    basis = atom_basis(center, "Ni", basis_name)
    env = FrozenEnvironmentAtom.from_atomic_rohf(28.0, center, basis)

    assert env.has_spin_channels is True
    n_a, n_b, n_tot = env.electron_counts()
    assert n_a == pytest.approx(15.0, abs=1e-12)
    assert n_b == pytest.approx(13.0, abs=1e-12)
    assert n_tot == pytest.approx(28.0, abs=1e-12)

    S_EE, _, _, _ = one_center_ao_matrices(basis, 28.0)
    C_proj = env.closed_projector_orbitals()
    assert C_proj.shape[1] == 13
    np.testing.assert_allclose(C_proj.T @ S_EE @ C_proj, np.eye(13), atol=1e-12)

    # Gauge invariance of spin_density_norm under random orthogonal rotations
    sn_orig = env.spin_density_norm()
    assert sn_orig > 1.0
    rng = np.random.default_rng(42)
    Qa, _ = np.linalg.qr(rng.standard_normal((15, 15)))
    Qb, _ = np.linalg.qr(rng.standard_normal((13, 13)))
    env_rot = FrozenEnvironmentAtom(
        z_nuc=env.z_nuc,
        center=env.center,
        basis=env.basis,
        C_occ=env.C_occ,
        occ_weights=env.occ_weights,
        C_occ_alpha=env.C_occ_alpha @ Qa,
        C_occ_beta=env.C_occ_beta @ Qb,
        occ_weights_alpha=env.occ_weights_alpha,
        occ_weights_beta=env.occ_weights_beta,
    )
    assert env_rot.spin_density_norm() == pytest.approx(sn_orig, abs=1e-12)

    # with_spin_flip swaps 15a/13b -> 13a/15b, preserves projector & isolated energy
    env_flip = env.with_spin_flip(warn_zero_spin=True)
    nf_a, nf_b, nf_tot = env_flip.electron_counts()
    assert nf_a == pytest.approx(13.0, abs=1e-12)
    assert nf_b == pytest.approx(15.0, abs=1e-12)
    assert nf_tot == pytest.approx(28.0, abs=1e-12)

    C_proj_f = env_flip.closed_projector_orbitals()
    assert C_proj_f.shape[1] == 13
    P_orig = C_proj @ C_proj.T @ S_EE
    P_flip = C_proj_f @ C_proj_f.T @ S_EE
    np.testing.assert_allclose(P_orig, P_flip, atol=1e-12)

    e_orig = _atomic_rohf_energy(env)
    e_flip = _atomic_rohf_energy(env_flip)
    assert e_flip == pytest.approx(e_orig, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Near-zero spin density warning
# ---------------------------------------------------------------------------


def test_spin_flip_closed_shell_emits_warning():
    basis_he = atom_basis((0.0, 0.0, 0.0), "He", "SZ")
    env_he = FrozenEnvironmentAtom.from_atomic_rhf(2.0, (0.0, 0.0, 0.0), basis_he, n_occ=1)
    with pytest.warns(UserWarning, match="near-zero spin density"):
        env_he.with_spin_flip(warn_zero_spin=True)

    basis_ni = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    env_ni_closed = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 0.0), basis_ni, n_occ=14)
    with pytest.warns(UserWarning, match="near-zero spin density"):
        env_ni_closed.with_spin_flip(warn_zero_spin=True)


# ---------------------------------------------------------------------------
# 3. Relative spin_flip, round-trip, and FCC Ni13 star-AFM frustration (R7)
# ---------------------------------------------------------------------------


def test_relative_spin_flip_roundtrip_and_parent_spin():
    ctrl = ControlConfig.localized_vb(basis="SZ", method="localized_vb")
    a1 = AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True)
    a2 = AtomConfig(
        id="Ni2",
        element="Ni",
        xyz=[4.705, 0.0, 0.0],
        clamped=True,
        equivalent_to="Ni1",
        spin_flip=True,
    )
    deck = CalculationDeck(geometry=[a1, a2], net_spin=2, control=ctrl)
    assert deck.effective_spin_flip(a2) is True
    assert a2.spin is None

    # Round-trip preserves relative spin_flip: true
    d_dict = deck.to_dict()
    assert d_dict["geometry"][1]["spin_flip"] is True
    assert "spin" not in d_dict["geometry"][1]
    deck_rt = CalculationDeck.from_dict(d_dict)
    assert deck_rt.effective_spin_flip(deck_rt.geometry[1]) is True

    # Explicit opposite/same spin labels when spin_flip is not explicitly forced
    b1 = AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, spin="down")
    b2_opp = AtomConfig(
        id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], clamped=True, equivalent_to="Ni1", spin="up"
    )
    b3_same = AtomConfig(
        id="Ni3", element="Ni", xyz=[-4.705, 0.0, 0.0], clamped=True, equivalent_to="Ni1", spin="down"
    )
    deck_lbl = CalculationDeck(geometry=[b1, b2_opp, b3_same], net_spin=2, control=ctrl)
    assert deck_lbl.effective_spin_flip(b2_opp) is True
    assert deck_lbl.effective_spin_flip(b3_same) is False


def test_fcc_ni13_star_afm_validates_with_frustration_note():
    # FCC lattice constant a ~ 6.654 Bohr -> NN distance a / sqrt(2) = 4.705 Bohr
    c = 4.705 / np.sqrt(2.0)
    nn_coords = [
        [c, c, 0.0], [c, -c, 0.0], [-c, c, 0.0], [-c, -c, 0.0],
        [c, 0.0, c], [c, 0.0, -c], [-c, 0.0, c], [-c, 0.0, -c],
        [0.0, c, c], [0.0, c, -c], [0.0, -c, c], [0.0, -c, -c],
    ]
    atoms = [AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True)]
    for idx, xyz in enumerate(nn_coords, start=2):
        atoms.append(
            AtomConfig(
                id=f"Ni{idx}",
                element="Ni",
                xyz=xyz,
                clamped=True,
                equivalent_to="Ni1",
                spin_flip=True,
            )
        )
    ctrl = ControlConfig.localized_vb(basis="SZ", method="localized_vb")
    deck = CalculationDeck(geometry=atoms, net_spin=2, control=ctrl)
    # Must NOT raise NonBipartiteSpinGraphError
    deck.validate()

    notes = deck.detect_spin_frustration_notes()
    assert len(notes) == 1
    assert "Ni1" in notes[0]
    assert "12 spin-flipped" in notes[0]
    assert "24 parallel-spin nearest-neighbor pair" in notes[0]


# ---------------------------------------------------------------------------
# 4. embed_from_full_integrals Level S1 & closed-shell regression
# ---------------------------------------------------------------------------


def test_embed_from_full_integrals_level_s1_and_regression():
    cA = (0.0, 0.0, 0.0)
    cB = (4.705, 0.0, 0.0)
    bA = atom_basis(cA, "Ni", "SZ")
    bB = atom_basis(cB, "Ni", "SZ")
    nA, nB = len(bA), len(bB)
    n_tot = nA + nB
    act_idx = np.arange(nA, dtype=int)

    full_ints, pyscf_ctx = sto_ng_ao_integrals(
        [(28.0, cA, bA), (28.0, cB, bB)],
        n_prim=6,
        build_eri=True,
        return_pyscf_context=True,
    )

    env_rohf = FrozenEnvironmentAtom.from_atomic_rohf(28.0, cB, bB)
    Ca_s, wa_s, Cb_s, wb_s = env_rohf.spin_channels()
    C_a_full = np.zeros((n_tot, Ca_s.shape[1]), dtype=float)
    C_a_full[nA:, :] = Ca_s
    C_b_full = np.zeros((n_tot, Cb_s.shape[1]), dtype=float)
    C_b_full[nA:, :] = Cb_s
    Cp_s = env_rohf.closed_projector_orbitals()
    C_p_full = np.zeros((n_tot, Cp_s.shape[1]), dtype=float)
    C_p_full[nA:, :] = Cp_s

    # Exact electron count across overlapping Ni basis
    Da_full, _ = _weighted_orth_density(full_ints.S, C_a_full, wa_s)
    Db_full, _ = _weighted_orth_density(full_ints.S, C_b_full, wb_s)
    assert float(np.sum(Da_full * full_ints.S)) == pytest.approx(15.0, abs=1e-12)
    assert float(np.sum(Db_full * full_ints.S)) == pytest.approx(13.0, abs=1e-12)
    assert float(np.sum((Da_full + Db_full) * full_ints.S)) == pytest.approx(28.0, abs=1e-12)

    # Dense ERI Level S1
    emb_s1 = embed_from_full_integrals(
        full_ints,
        C_p_full,
        active_ao_idx=act_idx,
        mode="exact_backprojected",
        C_env_alpha=C_a_full,
        C_env_beta=C_b_full,
        occ_weights_alpha=wa_s,
        occ_weights_beta=wb_s,
        C_env_proj=C_p_full,
    )
    assert emb_s1.h_alpha is not None and emb_s1.h_beta is not None
    assert float(np.max(np.abs(emb_s1.h_alpha - emb_s1.h_beta))) > 1e-4

    # PySCF incore path parity with dense ERI for Level S1
    class _NoDense:
        def __init__(self, src):
            self.basis = src.basis
            self.atom_of = src.atom_of
            self.S = src.S
            self.h = src.h
            self.vnn = src.vnn
            self.nao = src.nao
            self.eri = None
            self.eri_store = None

    emb_py = embed_from_full_integrals(
        _NoDense(full_ints),
        C_p_full,
        active_ao_idx=act_idx,
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        C_env_alpha=C_a_full,
        C_env_beta=C_b_full,
        occ_weights_alpha=wa_s,
        occ_weights_beta=wb_s,
        C_env_proj=C_p_full,
    )
    np.testing.assert_allclose(emb_py.S, emb_s1.S, atol=1e-11)
    np.testing.assert_allclose(emb_py.h, emb_s1.h, atol=1e-11)
    np.testing.assert_allclose(emb_py.h_alpha, emb_s1.h_alpha, atol=1e-11)
    np.testing.assert_allclose(emb_py.h_beta, emb_s1.h_beta, atol=1e-11)
    np.testing.assert_allclose(emb_py.vnn, emb_s1.vnn, atol=1e-11)
    np.testing.assert_allclose(emb_py.eri, emb_s1.eri, atol=1e-11)

    # Weighted spin-averaged fallback
    C_w_full = np.zeros((n_tot, env_rohf.C_occ.shape[1]), dtype=float)
    C_w_full[nA:, :] = env_rohf.C_occ
    Dw_full, _ = _weighted_orth_density(full_ints.S, C_w_full, env_rohf.occ_weights)
    assert float(np.sum(2.0 * Dw_full * full_ints.S)) == pytest.approx(28.0, abs=1e-12)
    emb_w = embed_from_full_integrals(
        full_ints,
        C_w_full,
        active_ao_idx=act_idx,
        mode="exact_backprojected",
        occ_weights=env_rohf.occ_weights,
        C_env_proj=C_p_full,
    )
    assert emb_w.h_alpha is None and emb_w.h_beta is None

    # Closed-shell regression parity: Regime 0 vs Regime 2 with identical alpha/beta
    env_cs = FrozenEnvironmentAtom.from_atomic_rhf(28.0, cB, bB, n_occ=14)
    C_cs = np.zeros((n_tot, 14), dtype=float)
    C_cs[nA:, :] = env_cs.C_occ
    emb_r0 = embed_from_full_integrals(full_ints, C_cs, active_ao_idx=act_idx, mode="exact_backprojected")
    emb_r2 = embed_from_full_integrals(
        full_ints,
        C_cs,
        active_ao_idx=act_idx,
        mode="exact_backprojected",
        C_env_alpha=C_cs,
        C_env_beta=C_cs,
        C_env_proj=C_cs,
    )
    assert emb_r0.h_alpha is None and emb_r2.h_alpha is None
    np.testing.assert_allclose(emb_r2.S, emb_r0.S, atol=1e-12)
    np.testing.assert_allclose(emb_r2.h, emb_r0.h, atol=1e-12)
    np.testing.assert_allclose(emb_r2.eri, emb_r0.eri, atol=1e-12)
    assert emb_r2.vnn == pytest.approx(emb_r0.vnn, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Finite-difference gradient check with spin-split (h_alpha, h_beta)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nelec_act", [(2, 0), (0, 2), (2, 1), (1, 1)])
def test_cas_energy_and_gradient_spin_split_fd(nelec_act):
    # Compact synthetic molecular system with spin-split (h_alpha, h_beta)
    specs = [(1.0, (0.0, 0.0, 0.0), atom_basis((0.0, 0.0, 0.0), "H", "DZ")),
             (3.0, (0.0, 0.0, 1.8), atom_basis((0.0, 0.0, 1.8), "Li", "SZ"))]
    full_ints = sto_ng_ao_integrals(specs, n_prim=6, build_eri=True)
    n = full_ints.nao
    rng = np.random.default_rng(7)
    delta_raw = rng.standard_normal((n, n))
    delta = 0.05 * 0.5 * (delta_raw + delta_raw.T)
    h_a = full_ints.h + delta
    h_b = full_ints.h - delta
    ints = EmbeddedAOIntegrals(
        basis=full_ints.basis,
        atom_of=full_ints.atom_of,
        S=full_ints.S,
        h=0.5 * (h_a + h_b),
        eri=full_ints.eri,
        vnn=float(full_ints.vnn),
        h_alpha=h_a,
        h_beta=h_b,
    )

    n_inact = 1
    n_act = 2 if nelec_act != (2, 1) else 3
    M0 = rng.standard_normal((n, n_inact + n_act))
    Q, _ = np.linalg.qr(M0)
    Xi = Q[:, :n_inact].copy()
    Xa = Q[:, n_inact:].copy()

    _, G_Xi, G_Xa = cas_energy_and_gradient(Xi, Xa, ints, nelec_act=nelec_act)

    eps = 1e-6
    fd_Xi = np.zeros_like(Xi)
    for i in range(Xi.shape[0]):
        for j in range(Xi.shape[1]):
            Xp = Xi.copy()
            Xm = Xi.copy()
            Xp[i, j] += eps
            Xm[i, j] -= eps
            ep, _, _ = cas_energy_and_gradient(Xp, Xa, ints, nelec_act=nelec_act)
            em, _, _ = cas_energy_and_gradient(Xm, Xa, ints, nelec_act=nelec_act)
            fd_Xi[i, j] = (ep - em) / (2.0 * eps)

    fd_Xa = np.zeros_like(Xa)
    for i in range(Xa.shape[0]):
        for j in range(Xa.shape[1]):
            Xp = Xa.copy()
            Xm = Xa.copy()
            Xp[i, j] += eps
            Xm[i, j] -= eps
            ep, _, _ = cas_energy_and_gradient(Xi, Xp, ints, nelec_act=nelec_act)
            em, _, _ = cas_energy_and_gradient(Xi, Xm, ints, nelec_act=nelec_act)
            fd_Xa[i, j] = (ep - em) / (2.0 * eps)

    np.testing.assert_allclose(G_Xi, fd_Xi, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(G_Xa, fd_Xa, atol=1e-7, rtol=1e-6)


# ---------------------------------------------------------------------------
# 6. End-to-end run_localized_vb FM vs AFM Ni spectator
# ---------------------------------------------------------------------------


def test_end_to_end_ni2_fm_vs_afm_spectator_and_closed_shell_invariance():
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
    )

    deck_fm = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], clamped=True, spin="up"),
        ],
        net_spin=2,
        control=ctrl,
    )
    deck_afm = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.705, 0.0, 0.0],
                clamped=True,
                equivalent_to="Ni1",
                spin_flip=True,
            ),
        ],
        net_spin=2,
        control=ctrl,
    )

    # Stage M2 (R9a): analytical nuclear gradients enabled for frozen spin-polarized
    # spectators. Here deck_afm leaves active=None (inherited as 'active' rather than
    # explicit active=False), so has_super_cycle_spectators() is False and Ni2 runs as
    # a frozen spin-flipped ROHF spectator; explicit super-cycle decks remain False.
    assert LocalizedVBDriver.has_analytical_gradient(deck_fm) is True
    assert LocalizedVBDriver.has_analytical_gradient(deck_afm) is True

    res_fm = run_localized_vb(deck_fm, quiet=True)
    res_afm = run_localized_vb(deck_afm, quiet=True)

    assert res_fm["converged"] is True
    assert res_afm["converged"] is True

    diag_fm = res_fm["embedding_diagnostics"]
    diag_afm = res_afm["embedding_diagnostics"]
    assert diag_fm["spin_resolved_spectators"] is True
    assert diag_afm["spin_resolved_spectators"] is True
    # 9 active core * 2 (18e) + 1 Ni spectator (28e) = 46.000 electrons
    assert diag_fm["env_total_electrons"] == pytest.approx(46.0, abs=1e-10)
    assert diag_afm["env_total_electrons"] == pytest.approx(46.0, abs=1e-10)
    assert diag_fm["env_alpha_electrons"] == pytest.approx(9.0 + 15.0, abs=1e-10)
    assert diag_fm["env_beta_electrons"] == pytest.approx(9.0 + 13.0, abs=1e-10)
    assert diag_afm["env_alpha_electrons"] == pytest.approx(9.0 + 13.0, abs=1e-10)
    assert diag_afm["env_beta_electrons"] == pytest.approx(9.0 + 15.0, abs=1e-10)

    # Physical FM vs AFM spin-exchange splitting (compact SZ 3d tails at 4.705 Bohr)
    assert diag_fm["h_spin_split_norm"] > 1e-4
    assert diag_afm["h_spin_split_norm"] > 1e-4
    assert abs(res_fm["total_energy"] - res_afm["total_energy"]) > 1e-8
    assert res_fm["total_energy"] < res_afm["total_energy"]  # FM favored over AFM for parallel 3d exchange

    # Full-cluster virial ratio physical
    assert 1.90 < res_fm["full_cluster_virial_ratio"] < 2.10
    assert 1.90 < res_afm["full_cluster_virial_ratio"] < 2.10

    # Spectator EmbeddedAtomState records exact spin counts
    assert res_fm["embedded_atoms"]["Ni2"].alpha_spin == pytest.approx(15.0, abs=1e-12)
    assert res_fm["embedded_atoms"]["Ni2"].beta_spin == pytest.approx(13.0, abs=1e-12)
    assert res_afm["embedded_atoms"]["Ni2"].alpha_spin == pytest.approx(13.0, abs=1e-12)
    assert res_afm["embedded_atoms"]["Ni2"].beta_spin == pytest.approx(15.0, abs=1e-12)

    # Spin-inversion symmetry invariance for a closed-shell active atom (He) next to Ni
    ctrl_he = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        domain_mode="bond_local",
        vb_wavefunction="cas",
        integral_backend="sto_ng",
        core_embedding="all_electron",
        environment_embedding="exact_backprojected",
    )
    he_fm = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni1", element="Ni", xyz=[4.705, 0.0, 0.0], clamped=True, spin="up"),
        ],
        net_spin=0,
        control=ctrl_he,
    )
    he_afm = CalculationDeck(
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="Ni1", element="Ni", xyz=[4.705, 0.0, 0.0], clamped=True, spin="down"),
        ],
        net_spin=0,
        control=ctrl_he,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_he_fm = run_localized_vb(he_fm, quiet=True)
        r_he_afm = run_localized_vb(he_afm, quiet=True)
    assert abs(r_he_fm["total_energy"] - r_he_afm["total_energy"]) < 1e-10
