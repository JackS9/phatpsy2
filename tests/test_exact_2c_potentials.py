"""
Stage 2B tests for ``phatpsy/exact_2c_potentials.py``:
verifies exact closed-form two-center analytical overlaps (``compute_gensab`` /
``compute_rotsab``) and exact analytical L=0 Poisson & lv<0 screened multipole
electrostatic matrices (``compute_genvab``) to < 1e-12 against ``ProlateGrid``
across arbitrary 3D off-axis geometries and s/p/d STO bases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from phatpsy.embedding import one_center_coulomb_potential, real_spherical_harmonics
from phatpsy.env_diagnostics import _spherical_l0_coulomb_potential, solve_isolated_atom_uhf
from phatpsy.exact_2c_potentials import (
    analytical_l0_electrostatic_matrix,
    analytical_model_potential_matrix,
    analytical_multipole_moments,
    analytical_screened_multipole_matrix,
    analytical_two_center_overlap,
    exact_l0_poisson_expansion,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.two_center_integrals import ProlateGrid


@pytest.mark.parametrize(
    "elem_a,elem_b,basis_name,cB",
    [
        ("He", "He", "DZ", (0.0, 0.0, 3.2)),
        ("Ne", "Ne", "DZ", (1.4, -0.9, 2.1)),
        ("C", "O", "DZP", (1.1, -1.7, 2.3)),
        ("Li", "H", "DZP", (-2.2, 1.5, -1.3)),
    ],
)
def test_analytical_two_center_overlap_matches_prolate_grid(
    elem_a: str, elem_b: str, basis_name: str, cB: tuple[float, float, float]
) -> None:
    cA = (0.0, 0.0, 0.0)
    bas_a = atom_basis(cA, elem_a, basis_name)
    bas_b = atom_basis(cB, elem_b, basis_name)

    S_ana = analytical_two_center_overlap(bas_a, bas_b)
    pg = ProlateGrid(cA, cB, zeta_min=min(f.zeta for f in bas_a + bas_b), n_eta=36)
    chi_a = np.array([pg.evaluate(f) for f in bas_a])
    chi_b = np.array([pg.evaluate(f) for f in bas_b])
    S_pg = np.einsum("miqr,niqr,iqr->mn", chi_a, chi_b, pg.weights, optimize=True)

    assert np.max(np.abs(S_ana - S_pg)) < 1.0e-12

    # Verify permuted / subset basis ordering maps identically
    perm_a = list(reversed(range(len(bas_a))))[::2]
    perm_b = list(reversed(range(len(bas_b))))[::2]
    S_sub = analytical_two_center_overlap([bas_a[i] for i in perm_a], [bas_b[j] for j in perm_b])
    assert np.max(np.abs(S_sub - S_ana[np.ix_(perm_a, perm_b)])) < 1.0e-14


def test_analytical_overlap_same_center_matches_one_center() -> None:
    st = solve_isolated_atom_uhf("O", "DZP", (1.2, -0.5, 0.8))
    S_same = analytical_two_center_overlap(st["basis"], st["basis"])
    assert np.max(np.abs(S_same - st["S"])) < 1.0e-14


@pytest.mark.parametrize(
    "elem_a,elem_e,basis_name,cE",
    [
        ("He", "He", "DZ", (0.0, 0.0, 3.0)),
        ("Ne", "Ne", "DZ", (1.2, -1.5, 2.4)),
        ("C", "O", "DZP", (1.1, -1.7, 2.3)),
        ("H", "F", "DZP", (-0.8, 2.1, -1.4)),
    ],
)
def test_analytical_l0_electrostatic_matrix_matches_prolate_grid(
    elem_a: str, elem_e: str, basis_name: str, cE: tuple[float, float, float]
) -> None:
    cA = (0.0, 0.0, 0.0)
    bas_a = atom_basis(cA, elem_a, basis_name)
    st_e = solve_isolated_atom_uhf(elem_e, basis_name, cE)

    V_ana = analytical_l0_electrostatic_matrix(bas_a, st_e["basis"], st_e["D_tot"], st_e["z_nuc"])
    assert np.max(np.abs(V_ana - V_ana.T)) < 1.0e-14

    pg = ProlateGrid(cA, cE, zeta_min=min(f.zeta for f in bas_a), n_eta=36)
    chi_a = np.array([pg.evaluate(f) for f in bas_a])
    v_l0_g = -st_e["z_nuc"] / pg.r_b + _spherical_l0_coulomb_potential(
        st_e["basis"], st_e["D_tot"], pg.r_b
    )
    V_pg = np.einsum("miqr,niqr,iqr->mn", chi_a, chi_a, pg.weights * v_l0_g, optimize=True)

    assert np.max(np.abs(V_ana - V_pg)) < 1.0e-12

    # For spherical closed-shell atoms, L=0 equals full all-multipole potential identically
    if elem_e in ("He", "Ne"):
        pts = np.stack([pg.X, pg.Y, pg.Z], axis=-1).reshape(-1, 3)
        v_all = (
            -st_e["z_nuc"] / pg.r_b
            + one_center_coulomb_potential(st_e["basis"], st_e["D_tot"], pts).reshape(pg.r_b.shape)
        )
        V_all = np.einsum("miqr,niqr,iqr->mn", chi_a, chi_a, pg.weights * v_all, optimize=True)
        assert np.max(np.abs(V_ana - V_all)) < 1.0e-12


def test_exact_l0_poisson_neutral_charge_conservation() -> None:
    st_o = solve_isolated_atom_uhf("O", "DZP", (0.0, 0.0, 0.0))
    lv, mv, vexp, coefs = exact_l0_poisson_expansion(st_o["basis"], st_o["D_tot"], st_o["z_nuc"])
    # Neutral atom must have zero net 1/r asymptotic term (vexp == 0.0 omitted)
    assert np.all(vexp > 0.0)
    assert np.all(mv == 0)
    # Nuclear cusp: sum of lv==0 coefficients equals -N_el == -Z_nuc
    assert abs(float(np.sum(coefs[lv == 0])) + st_o["z_nuc"]) < 1.0e-12


def test_analytical_screened_multipole_lv_neg_matches_prolate_grid() -> None:
    cA = (0.0, 0.0, 0.0)
    cE = (1.1, -1.7, 2.3)
    bas_a = atom_basis(cA, "C", "DZP")
    zeta = 2.5

    pg = ProlateGrid(cA, cE, zeta_min=min(f.zeta for f in bas_a), n_eta=36)
    chi_a = np.array([pg.evaluate(f) for f in bas_a])
    pts_rel_e = np.stack([pg.X - cE[0], pg.Y - cE[1], pg.Z - cE[2]], axis=-1).reshape(-1, 3)
    Y_e = real_spherical_harmonics(pts_rel_e, 2)

    for L in (1, 2):
        for M in range(-L, L + 1):
            M_ana = analytical_screened_multipole_matrix(bas_a, cE, L, M, zeta)
            pot = (pg.r_b ** L) * np.exp(-zeta * pg.r_b) * Y_e[(L, M)].reshape(pg.r_b.shape)
            M_pg = np.einsum("miqr,niqr,iqr->mn", chi_a, chi_a, pg.weights * pot, optimize=True)
            assert np.max(np.abs(M_ana - M_pg)) < 1.0e-12


def test_analytical_model_potential_and_multipole_moments() -> None:
    cA = (0.0, 0.0, 0.0)
    cE = (1.5, 0.7, -2.0)
    bas_a = atom_basis(cA, "N", "DZ")
    vexp = np.array([0.0, 1.2, 3.8])
    vcoef = np.array([0.25, 3.1, 3.65])

    V_ana = analytical_model_potential_matrix(bas_a, cE, vexp, vcoef)
    pg = ProlateGrid(cA, cE, zeta_min=min(f.zeta for f in bas_a), n_eta=36)
    chi_a = np.array([pg.evaluate(f) for f in bas_a])
    pot = np.zeros_like(pg.r_b)
    for zk, ck in zip(vexp, vcoef):
        pot -= ck * np.exp(-zk * pg.r_b) / pg.r_b
    V_pg = np.einsum("miqr,niqr,iqr->mn", chi_a, chi_a, pg.weights * pot, optimize=True)
    assert np.max(np.abs(V_ana - V_pg)) < 1.0e-12

    # Multipole moments on anisotropic O atom (2p^4) match far-field exact Coulomb potential
    st_o = solve_isolated_atom_uhf("O", "DZ", (0.0, 0.0, 0.0))
    Q = analytical_multipole_moments(st_o["basis"], st_o["D_tot"], lmax=2)
    assert abs(math.sqrt(4.0 * math.pi) * Q[(0, 0)] - 8.0) < 1.0e-12

    pts_far = np.array([[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0], [8.0, -9.0, 10.0]])
    v_exact = one_center_coulomb_potential(st_o["basis"], st_o["D_tot"], pts_far)
    Y_far = real_spherical_harmonics(pts_far, 2)
    r_far = np.linalg.norm(pts_far, axis=1)
    v_mult = np.zeros_like(r_far)
    for L in range(3):
        for M in range(-L, L + 1):
            v_mult += (4.0 * math.pi / (2 * L + 1)) * Q[(L, M)] * Y_far[(L, M)] / (r_far ** (L + 1))
    assert np.max(np.abs(v_exact - v_mult)) < 1.0e-10


def test_translation_and_rotation_invariance() -> None:
    cA = np.array([0.0, 0.0, 0.0])
    cE = np.array([1.1, -1.7, 2.3])
    shift = np.array([4.3, -2.9, 7.1])

    bas_a1 = atom_basis(tuple(cA), "C", "DZP")
    st_e1 = solve_isolated_atom_uhf("O", "DZP", tuple(cE))
    bas_a2 = atom_basis(tuple(cA + shift), "C", "DZP")
    st_e2 = solve_isolated_atom_uhf("O", "DZP", tuple(cE + shift))

    S1 = analytical_two_center_overlap(bas_a1, st_e1["basis"])
    S2 = analytical_two_center_overlap(bas_a2, st_e2["basis"])
    assert np.max(np.abs(S1 - S2)) < 1.0e-14

    V1 = analytical_l0_electrostatic_matrix(bas_a1, st_e1["basis"], st_e1["D_tot"], st_e1["z_nuc"])
    V2 = analytical_l0_electrostatic_matrix(bas_a2, st_e2["basis"], st_e2["D_tot"], st_e2["z_nuc"])
    assert np.max(np.abs(V1 - V2)) < 1.0e-14

    # Global rotation preserves singular values of S and eigenvalues of V
    R_rot = np.array(
        [
            [0.36, -0.48, 0.80],
            [0.80, 0.60, 0.00],
            [-0.48, 0.64, 0.60],
        ],
        dtype=float,
    )
    bas_a3 = atom_basis(tuple(R_rot @ cA), "C", "DZP")
    st_e3 = solve_isolated_atom_uhf("O", "DZP", tuple(R_rot @ cE))
    S3 = analytical_two_center_overlap(bas_a3, st_e3["basis"])
    V3 = analytical_l0_electrostatic_matrix(bas_a3, st_e3["basis"], st_e3["D_tot"], st_e3["z_nuc"])
    assert np.max(np.abs(np.linalg.svd(S1, compute_uv=False) - np.linalg.svd(S3, compute_uv=False))) < 1.0e-12
    assert np.max(np.abs(np.linalg.eigvalsh(V1) - np.linalg.eigvalsh(V3))) < 1.0e-12
