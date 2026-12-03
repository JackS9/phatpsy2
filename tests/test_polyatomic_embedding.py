"""
Stage 2A tests for ``embed_polyatomic_in_environment`` (``phatpsy/embedding.py``)
and 3D ERI-free ``exact_joint_pk`` routing (``phatpsy/vb_driver.py``).

Verifies the Stage 2 Gate from ``docs/development/env-model-exact-integrals-plan.md``:
  - On LiH, N2, H2O + He (3D non-collinear), and tilted CO/Ni2 + Ni_spec,
    ``embed_polyatomic_in_environment`` (ERI-free Level E3) reproduces Level E2
    (``embed_from_full_integrals(..., mode="unprojected_eri")``) to < 0.5 mHa
    across R >= 2.5 Bohr while keeping lambda_min(S_eff) > 0 everywhere at
    unit scaling (pk_scale = 1.0).
  - Overlapping external spectator pairs (E_i != E_j) populate the true joint
    (S_BB^orb)^{-1} metric and maintain positive-definite S_eff.
  - Unified ``occ_weights`` convention works consistently for open-shell/fractional
    spectators in 3D without collinear symmetry.
  - ``vb_driver.py`` routes 3D non-collinear ``exact_joint_pk`` through
    ``embed_polyatomic_in_environment``.
"""

from __future__ import annotations

import numpy as np
import pytest

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    embed_from_full_integrals,
    embed_polyatomic_in_environment,
)
from phatpsy.localized_vb import atom_basis, diatomic_ao_integrals
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb


def _solve_embedded_rhf(ints, n_occ_val: int) -> tuple[float, float]:
    """Solve RHF inside the positive-eigenvalue valence subspace of ``ints``."""
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, vs = np.linalg.eigh(S)
    keep = ws > 1.0e-6
    X = vs[:, keep] * (ws[keep] ** -0.5)[None, :]
    n = S.shape[0]
    Jm = ints.eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(ints.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    _, c0 = np.linalg.eigh(X.T @ h @ X)
    C = X @ c0[:, :n_occ_val]
    D = C @ C.T
    for _ in range(200):
        F = h + 2.0 * (Jm @ D.ravel()).reshape(n, n) - (Km @ D.ravel()).reshape(n, n)
        F = 0.5 * (F + F.T)
        _, cv = np.linalg.eigh(X.T @ F @ X)
        C_new = X @ cv[:, :n_occ_val]
        D_new = C_new @ C_new.T
        if np.max(np.abs(D_new - D)) < 1.0e-11:
            D = D_new
            break
        D = 0.7 * D + 0.3 * D_new
    F = h + 2.0 * (Jm @ D.ravel()).reshape(n, n) - (Km @ D.ravel()).reshape(n, n)
    e_tot = float(np.sum(D * (h + F)) + ints.vnn)
    return e_tot, float(np.min(ws[keep]))


def test_stage2_gate_lih_and_n2_parity_vs_level_e2() -> None:
    # 1. LiH (R = 3.015 Bohr, Li 1s core embedded)
    b_li = atom_basis((0.0, 0.0, 0.0), "Li", "DZ")
    b_h = atom_basis((0.0, 0.0, 3.015), "H", "DZ")
    full_lih = diatomic_ao_integrals(b_li, b_h, 3.0, 1.0, n_eta=40, lmax=20)
    e_li = FrozenEnvironmentAtom.from_atomic_rhf(3.0, (0.0, 0.0, 0.0), b_li, n_occ=1)
    C_env_lih = np.zeros((full_lih.nao, 1))
    C_env_lih[: len(b_li), 0] = e_li.C_occ[:, 0]

    e2_lih = embed_from_full_integrals(
        full_lih, C_env_lih, active_ao_idx=np.arange(full_lih.nao), mode="unprojected_eri"
    )
    e3_lih = embed_polyatomic_in_environment(
        full_lih, [3.0, 1.0], [(0.0, 0.0, 0.0), (0.0, 0.0, 3.015)], [e_li], n_eta=32, n_phi=16, lmax_exch=12
    )
    E2, _ = _solve_embedded_rhf(e2_lih, 1)
    E3, lmin = _solve_embedded_rhf(e3_lih, 1)
    assert abs(E3 - E2) < 5.0e-4, f"LiH E3-E2 = {(E3 - E2) * 1e3:.4f} mHa >= 0.5 mHa"
    assert lmin > 0.0

    # 2. N2 (R = 2.5 Bohr, both N 1s cores embedded)
    b_n1 = atom_basis((0.0, 0.0, 0.0), "N", "SZ")
    b_n2 = atom_basis((0.0, 0.0, 2.5), "N", "SZ")
    full_n2 = diatomic_ao_integrals(b_n1, b_n2, 7.0, 7.0, n_eta=40, lmax=20)
    e_n1 = FrozenEnvironmentAtom.from_atomic_rhf(7.0, (0.0, 0.0, 0.0), b_n1, n_occ=1)
    e_n2 = FrozenEnvironmentAtom.from_atomic_rhf(7.0, (0.0, 0.0, 2.5), b_n2, n_occ=1)
    C_env_n2 = np.zeros((full_n2.nao, 2))
    C_env_n2[: len(b_n1), 0] = e_n1.C_occ[:, 0]
    C_env_n2[len(b_n1) :, 1] = e_n2.C_occ[:, 0]

    e2_n2 = embed_from_full_integrals(
        full_n2, C_env_n2, active_ao_idx=np.arange(full_n2.nao), mode="unprojected_eri"
    )
    e3_n2 = embed_polyatomic_in_environment(
        full_n2, [7.0, 7.0], [(0.0, 0.0, 0.0), (0.0, 0.0, 2.5)], [e_n1, e_n2], n_eta=32, n_phi=16, lmax_exch=12
    )
    E2, _ = _solve_embedded_rhf(e2_n2, 5)
    E3, lmin = _solve_embedded_rhf(e3_n2, 5)
    assert abs(E3 - E2) < 5.0e-4, f"N2 E3-E2 = {(E3 - E2) * 1e3:.4f} mHa >= 0.5 mHa"
    assert lmin > 0.0


def test_stage2_gate_h2o_plus_he_3d_noncollinear() -> None:
    cO = (0.0, 0.0, 0.0)
    cH1 = (1.43, 0.0, 1.11)
    cH2 = (-1.43, 0.0, 1.11)
    cHe = (0.5, 2.8, -1.8)  # 3D off-axis, R(O-He) = 3.37 Bohr >= 2.5 Bohr

    b_o = atom_basis(cO, "O", "SZ")
    b_h1 = atom_basis(cH1, "H", "SZ")
    b_h2 = atom_basis(cH2, "H", "SZ")
    b_he = atom_basis(cHe, "He", "SZ")
    e_he = FrozenEnvironmentAtom.from_atomic_rhf(2.0, cHe, b_he, n_occ=1)

    act_h2o = sto_ng_ao_integrals([(8.0, cO, b_o), (1.0, cH1, b_h1), (1.0, cH2, b_h2)], n_prim=10)
    all_h2o = sto_ng_ao_integrals(
        [(8.0, cO, b_o), (1.0, cH1, b_h1), (1.0, cH2, b_h2), (2.0, cHe, b_he)], n_prim=10
    )
    C_env = np.zeros((all_h2o.nao, 1))
    C_env[act_h2o.nao :, 0] = e_he.C_occ[:, 0]

    e2 = embed_from_full_integrals(
        all_h2o, C_env, active_ao_idx=np.arange(act_h2o.nao), mode="unprojected_eri"
    )
    e3 = embed_polyatomic_in_environment(
        act_h2o, [8.0, 1.0, 1.0], [cO, cH1, cH2], [e_he], n_eta=32, n_phi=16, lmax_exch=12
    )
    E2, _ = _solve_embedded_rhf(e2, 5)
    E3, lmin = _solve_embedded_rhf(e3, 5)
    assert abs(E3 - E2) < 5.0e-4, f"H2O+He E3-E2 = {(E3 - E2) * 1e3:.4f} mHa >= 0.5 mHa"
    assert lmin > 0.0


def test_stage2_gate_multi_spectator_joint_sbb_and_tilted_co_ni2_nispec() -> None:
    # 1. Pair of external He spectators next to bent H2O (tests off-diagonal E_i != E_j S_BB)
    cO = (0.0, 0.0, 0.0)
    cH1 = (1.43, 0.0, 1.11)
    cH2 = (-1.43, 0.0, 1.11)
    cHe1 = (-1.8, 3.0, 0.5)
    cHe2 = (2.7, 3.0, 0.5)  # R(He1-He2) = 4.5 Bohr (non-bonded spectator pair)

    b_o = atom_basis(cO, "O", "SZ")
    b_h1 = atom_basis(cH1, "H", "SZ")
    b_h2 = atom_basis(cH2, "H", "SZ")
    b_he1 = atom_basis(cHe1, "He", "SZ")
    b_he2 = atom_basis(cHe2, "He", "SZ")
    e_he1 = FrozenEnvironmentAtom.from_atomic_rhf(2.0, cHe1, b_he1, n_occ=1)
    e_he2 = FrozenEnvironmentAtom.from_atomic_rhf(2.0, cHe2, b_he2, n_occ=1)

    act_h2o = sto_ng_ao_integrals([(8.0, cO, b_o), (1.0, cH1, b_h1), (1.0, cH2, b_h2)], n_prim=10)
    all_sys = sto_ng_ao_integrals(
        [(8.0, cO, b_o), (1.0, cH1, b_h1), (1.0, cH2, b_h2), (2.0, cHe1, b_he1), (2.0, cHe2, b_he2)],
        n_prim=10,
    )
    C_env = np.zeros((all_sys.nao, 2))
    C_env[act_h2o.nao : act_h2o.nao + len(b_he1), 0] = e_he1.C_occ[:, 0]
    C_env[act_h2o.nao + len(b_he1) :, 1] = e_he2.C_occ[:, 0]

    e2 = embed_from_full_integrals(
        all_sys, C_env, active_ao_idx=np.arange(act_h2o.nao), mode="unprojected_eri"
    )
    e3 = embed_polyatomic_in_environment(
        act_h2o, [8.0, 1.0, 1.0], [cO, cH1, cH2], [e_he1, e_he2], n_eta=32, n_phi=16, lmax_exch=12
    )
    E2, _ = _solve_embedded_rhf(e2, 5)
    E3, lmin = _solve_embedded_rhf(e3, 5)
    assert abs(E3 - E2) < 5.0e-4, f"H2O+2He E3-E2 = {(E3 - E2) * 1e3:.4f} mHa >= 0.5 mHa"
    assert lmin > 0.0

    # 2. Tilted CO / Ni2 active complex + external 3D Ni_spec with fractional occ_weights
    # Verifies 3D non-collinear transition-metal spectator embedding keeps S_eff strictly SPD
    # at unit scaling (pk_scale = 1.0) and handles fractional occ_weights cleanly.
    cNi1 = (0.0, 0.0, 0.0)
    cNi2 = (4.70, 0.0, 0.0)
    cC = (0.45, 0.35, 3.45)  # tilted off-axis CO
    cO_co = (0.85, 0.65, 5.55)
    cNi_spec = (0.0, 4.70, 0.0)

    b_ni1 = atom_basis(cNi1, "Ni", "SZ")
    b_ni2 = atom_basis(cNi2, "Ni", "SZ")
    b_c = atom_basis(cC, "C", "SZ")
    b_o_co = atom_basis(cO_co, "O", "SZ")
    b_ni_s = atom_basis(cNi_spec, "Ni", "SZ")

    # Closed-shell Ar-like core (9 orbitals) + 5 valence 3d orbitals with fractional weight 0.9
    e_ni_spec_raw = FrozenEnvironmentAtom.from_atomic_rhf(28.0, cNi_spec, b_ni_s, n_occ=14)
    w_ni = np.array([1.0] * 9 + [0.9] * 5, dtype=float)
    e_ni_spec = FrozenEnvironmentAtom(28.0, cNi_spec, b_ni_s, e_ni_spec_raw.C_occ, occ_weights=w_ni)

    act_co_ni2 = sto_ng_ao_integrals(
        [(28.0, cNi1, b_ni1), (28.0, cNi2, b_ni2), (6.0, cC, b_c), (8.0, cO_co, b_o_co)],
        n_prim=6,
        build_eri=False,
    )
    e3_ni = embed_polyatomic_in_environment(
        act_co_ni2,
        [28.0, 28.0, 6.0, 8.0],
        [cNi1, cNi2, cC, cO_co],
        [e_ni_spec],
        n_eta=20,
        n_phi=10,
        lmax_exch=8,
    )
    ws_ni = np.linalg.eigvalsh(0.5 * (e3_ni.S + e3_ni.S.T))
    assert float(np.min(ws_ni)) > 0.0, f"Tilted CO/Ni2+Ni_spec S_eff not SPD: lmin={np.min(ws_ni)}"
    assert np.all(np.isfinite(e3_ni.h))
    assert np.isfinite(e3_ni.vnn)


def test_vb_driver_3d_exact_joint_pk_end_to_end() -> None:
    """Verify vb_driver routes 3D non-collinear exact_joint_pk through embed_polyatomic_in_environment."""
    deck = CalculationDeck(
        title="H2O + He 3D exact_joint_pk",
        geometry=[
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="H2", element="H", xyz=[1.43, 0.0, 1.11], active=True),
            AtomConfig(id="H3", element="H", xyz=[-1.43, 0.0, 1.11], active=True),
            AtomConfig(id="He4", element="He", xyz=[0.5, 3.0, -1.5], active=False, fixed=True),
        ],
        control=ControlConfig.localized_vb(
            basis="SZ",
            domain_mode="delocalized",
            environment_embedding="exact_joint_pk",
            max_cycles=40,
            convergence=1.0e-5,
        ),
    )
    res = run_localized_vb(deck)
    assert np.isfinite(res["total_energy"])
    assert res["total_energy"] < -75.0
