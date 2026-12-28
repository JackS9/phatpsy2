"""Stage 3 tests: Exact O(3) Condon-Shortley symmetry transforms & SVD basis projection (R8, R3).

Covers:
1. Exact O(3) real-SH transformation matrices for s, p, d, f matching audit Table 7.2:
   identity, inversion, reflections (sigma_x, sigma_y, sigma_z), C_n (x, y, z, diagonal),
   S_n, and general random O(3) matrices; orthogonality, round-trip inverse, homomorphism,
   metric preservation, C_n(z) parity with ``rotate_z_sto_matrix``, and coordinate parity
   with ``apply_symmetry_operation``.
2. Real-space point-wise equivariance psi'(u) = psi(R^T u) for s, p, d, f (and
   ``evaluate_real_sto`` for s, p, d) and two-center overlap equivariance
   ``S_AB(R d) = U_A(R) S_AB(d) U_B(R)^T`` on Ni-Ni (DZP) and F-O (DZP).
3. Axial-vector spin invariance under improper operations (inversion, reflection, S_4),
   parent-relative order independence vs untouched legacy sequential coordinate chaining,
   and YAML round-trip of ``symmetry_matrix``, 3D vector ``symmetry_axis``, ``symmetry_op=0``,
   and ``control.super_cycle_basis_mismatch``.
4. Basis mismatch default ``"error"`` and opt-in SVD S-projection (R3):
   DZP->SZ, SZP->SZ, upward SZ->DZP exact energy preservation, low-overlap warning,
   rank-error guard, matched/permuted basis no-projection, and live driver enforcement.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    one_center_ao_matrices,
    real_spherical_harmonics,
    rotate_z_sto_matrix,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import (
    AtomConfig,
    CalculationDeck,
    ControlConfig,
    apply_symmetry_operation,
    resolve_atom_coordinates,
)
from phatpsy.symmetry_ops import (
    match_sto_bases,
    one_center_cross_overlap,
    project_orbitals_s_svd,
    real_sh_o3_matrix,
    sto_basis_o3_matrix,
    symmetry_op_to_matrix,
    transform_and_transfer_frozen_env,
    validate_o3_matrix,
)
from phatpsy.two_center_integrals import STO
from phatpsy.vb_driver import run_localized_vb
from phatpsy.volumetric import evaluate_real_sto


def _atomic_rohf_energy(env: FrozenEnvironmentAtom) -> float:
    _, T, V, eri = one_center_ao_matrices(env.basis, env.z_nuc)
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


def _random_o3(seed: int, det_sign: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) * det_sign < 0.0:
        Q[:, 0] = -Q[:, 0]
    return Q


# ---------------------------------------------------------------------------
# 1. Exact O(3) Condon-Shortley tables & algebraic invariants (s, p, d, f)
# ---------------------------------------------------------------------------


def test_o3_table_signs_inversion_and_reflections():
    # Ordered m = [0, +1, -1, +2, -2, ...] matching audit Table 7.2
    m_orders = {
        0: [0],
        1: [0, 1, -1],
        2: [0, 1, -1, 2, -2],
        3: [0, 1, -1, 2, -2, 3, -3],
    }

    R_id = symmetry_op_to_matrix(op=1)
    R_id0 = symmetry_op_to_matrix(op=0)
    R_inv = symmetry_op_to_matrix(op=-2)
    R_sz = symmetry_op_to_matrix(op=-1, axis="z")
    R_sy = symmetry_op_to_matrix(op=-1, axis="y")
    R_sx = symmetry_op_to_matrix(op=-1, axis="x")

    np.testing.assert_allclose(R_id, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(R_id0, np.eye(3), atol=1e-14)

    expected = {
        1: {
            "inv": [-1, -1, -1],
            "sz": [-1, 1, 1],
            "sy": [1, 1, -1],
            "sx": [1, -1, 1],
        },
        2: {
            "inv": [1, 1, 1, 1, 1],
            "sz": [1, -1, -1, 1, 1],
            "sy": [1, 1, -1, 1, -1],
            "sx": [1, -1, 1, 1, -1],
        },
    }

    for l_q, ms in m_orders.items():
        np.testing.assert_allclose(real_sh_o3_matrix(l_q, R_id, ms), np.eye(2 * l_q + 1), atol=1e-13)
        np.testing.assert_allclose(
            real_sh_o3_matrix(l_q, R_inv, ms), ((-1) ** l_q) * np.eye(2 * l_q + 1), atol=1e-13
        )
        sz_diag = [(-1) ** (l_q - abs(m)) for m in ms]
        sy_diag = [1 if m >= 0 else -1 for m in ms]
        sx_diag = [((-1) ** abs(m)) if m >= 0 else ((-1) ** (abs(m) + 1)) for m in ms]
        np.testing.assert_allclose(real_sh_o3_matrix(l_q, R_sz, ms), np.diag(sz_diag), atol=1e-13)
        np.testing.assert_allclose(real_sh_o3_matrix(l_q, R_sy, ms), np.diag(sy_diag), atol=1e-13)
        np.testing.assert_allclose(real_sh_o3_matrix(l_q, R_sx, ms), np.diag(sx_diag), atol=1e-13)
        if l_q in expected:
            np.testing.assert_allclose(np.diag(real_sh_o3_matrix(l_q, R_inv, ms)), expected[l_q]["inv"], atol=1e-13)
            np.testing.assert_allclose(np.diag(real_sh_o3_matrix(l_q, R_sz, ms)), expected[l_q]["sz"], atol=1e-13)
            np.testing.assert_allclose(np.diag(real_sh_o3_matrix(l_q, R_sy, ms)), expected[l_q]["sy"], atol=1e-13)
            np.testing.assert_allclose(np.diag(real_sh_o3_matrix(l_q, R_sx, ms)), expected[l_q]["sx"], atol=1e-13)


def test_o3_group_algebra_and_coordinate_parity():
    xyz = [1.2, -0.7, 2.3]
    for op in (0, 1, -1, -2, 2, 3, 4, 6, -3, -4, -6):
        for axis in (1, 10, 100):
            R = symmetry_op_to_matrix(op=op, axis=axis)
            ref = apply_symmetry_operation(xyz, isym=op, ixyz=axis)
            np.testing.assert_allclose(R @ np.asarray(xyz), np.asarray(ref), atol=1e-13)

    ops = [
        symmetry_op_to_matrix(op=4, axis="x"),
        symmetry_op_to_matrix(op=3, axis="y"),
        symmetry_op_to_matrix(op=6, axis="z"),
        symmetry_op_to_matrix(op=3, axis=[1.0, 1.0, 1.0]),
        symmetry_op_to_matrix(op=2, axis=[1.0, 1.0, 0.0]),
        symmetry_op_to_matrix(op=-4, axis="z"),
        symmetry_op_to_matrix(op=-3, axis=[1.0, -1.0, 0.5]),
        _random_o3(101, det_sign=1),
        _random_o3(202, det_sign=-1),
    ]
    R1 = _random_o3(11, det_sign=1)
    R2 = _random_o3(22, det_sign=-1)
    for l_q in range(4):
        for R in ops:
            U = real_sh_o3_matrix(l_q, R)
            U_inv = real_sh_o3_matrix(l_q, R.T)
            dim = 2 * l_q + 1
            np.testing.assert_allclose(U.T @ U, np.eye(dim), atol=1e-13)
            np.testing.assert_allclose(U_inv @ U, np.eye(dim), atol=1e-13)
        U1 = real_sh_o3_matrix(l_q, R1)
        U2 = real_sh_o3_matrix(l_q, R2)
        U12 = real_sh_o3_matrix(l_q, R1 @ R2)
        np.testing.assert_allclose(U12, U1 @ U2, atol=1e-13)

    # C_n(z) parity with rotate_z_sto_matrix
    ni_basis = atom_basis((0.0, 0.0, 0.0), "Ni", "DZP")
    S_1c, _, _, _ = one_center_ao_matrices(ni_basis, 28.0)
    for nfold in (2, 3, 4, 6):
        phi = 2.0 * math.pi / nfold
        R_z = symmetry_op_to_matrix(op=nfold, axis="z")
        U_new = sto_basis_o3_matrix(ni_basis, R_z)
        U_ref = rotate_z_sto_matrix(ni_basis, phi)
        np.testing.assert_allclose(U_new, U_ref, atol=1e-13)
        np.testing.assert_allclose(U_new.T @ S_1c @ U_new, S_1c, atol=1e-13)

    # Invalid O(3) matrix rejected
    with pytest.raises(ValueError, match="not orthogonal"):
        validate_o3_matrix(np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))


# ---------------------------------------------------------------------------
# 2. Real-space point-wise & two-center overlap equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "R_desc",
    [
        ("op", -1, "x"),
        ("op", -1, "y"),
        ("op", -2, "z"),
        ("op", 4, "x"),
        ("op", 4, "y"),
        ("op", -4, "z"),
        ("mat", 303, -1),
        ("mat", 404, 1),
    ],
)
def test_real_space_equivariance_spdf_and_evaluate_real_sto(R_desc):
    if R_desc[0] == "op":
        R = symmetry_op_to_matrix(op=R_desc[1], axis=R_desc[2])
    else:
        R = _random_o3(R_desc[1], det_sign=R_desc[2])

    rng = np.random.default_rng(55)
    pts = rng.standard_normal((25, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    pts_rt = pts @ R  # R^T r_hat

    # Arbitrary real spherical harmonics l = 0, 1, 2, 3 (including f)
    Y_pts = real_spherical_harmonics(pts, 3)
    Y_rt = real_spherical_harmonics(pts_rt, 3)
    for l_q in range(4):
        ms = list(range(-l_q, l_q + 1))
        c = rng.standard_normal(len(ms))
        U = real_sh_o3_matrix(l_q, R, m_order=ms)
        c_rot = U @ c
        lhs = sum(c_rot[i] * Y_pts[(l_q, m)] for i, m in enumerate(ms))
        rhs = sum(c[i] * Y_rt[(l_q, m)] for i, m in enumerate(ms))
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)

    # Also verify against volumetric.evaluate_real_sto on s, p, d
    pts3d = rng.standard_normal((15, 3)) * 0.8
    pts3d_rt = pts3d @ R
    for l_q, n_q in ((0, 1), (1, 2), (2, 3)):
        ms = list(range(-l_q, l_q + 1))
        c = rng.standard_normal(len(ms))
        U = real_sh_o3_matrix(l_q, R, m_order=ms)
        c_rot = U @ c
        lhs = sum(
            c_rot[i]
            * evaluate_real_sto(pts3d[:, 0], pts3d[:, 1], pts3d[:, 2], (0.0, 0.0, 0.0), n_q, l_q, m, 1.5)
            for i, m in enumerate(ms)
        )
        rhs = sum(
            c[i]
            * evaluate_real_sto(
                pts3d_rt[:, 0], pts3d_rt[:, 1], pts3d_rt[:, 2], (0.0, 0.0, 0.0), n_q, l_q, m, 1.5
            )
            for i, m in enumerate(ms)
        )
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)


@pytest.mark.parametrize("pair", [("Ni", "Ni", 28.0, 28.0), ("F", "O", 9.0, 8.0)])
def test_two_center_overlap_equivariance_dzp(pair):
    elem_a, elem_b, za, zb = pair
    d_vec = np.array([1.1, -0.8, 2.7], dtype=float)
    origin = (0.0, 0.0, 0.0)
    bA_0 = atom_basis(origin, elem_a, "DZP")
    bB_0 = atom_basis(tuple(d_vec), elem_b, "DZP")
    nA = len(bA_0)
    ints_0 = sto_ng_ao_integrals([(za, origin, bA_0), (zb, tuple(d_vec), bB_0)], n_prim=6, build_eri=False)
    S_AB_0 = ints_0.S[:nA, nA:]

    for R in (
        symmetry_op_to_matrix(op=-1, axis="x"),
        symmetry_op_to_matrix(op=-2),
        symmetry_op_to_matrix(op=4, axis="y"),
        symmetry_op_to_matrix(op=-4, axis="z"),
        _random_o3(707, det_sign=1),
        _random_o3(808, det_sign=-1),
    ):
        d_rot = R @ d_vec
        bB_r = atom_basis(tuple(d_rot), elem_b, "DZP")
        ints_r = sto_ng_ao_integrals([(za, origin, bA_0), (zb, tuple(d_rot), bB_r)], n_prim=6, build_eri=False)
        S_AB_r = ints_r.S[:nA, nA:]
        U_A = sto_basis_o3_matrix(bA_0, R)
        U_B = sto_basis_o3_matrix(bB_0, R)
        np.testing.assert_allclose(S_AB_r, U_A @ S_AB_0 @ U_B.T, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Axial-vector spin invariance, parent-relative semantics & YAML round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op,axis",
    [(-2, "z"), (-1, "x"), (-1, "y"), (-1, "z"), (-4, "z"), (4, "y")],
)
def test_axial_vector_spin_invariance_ni_rohf(op, axis):
    c0 = (0.0, 0.0, 0.0)
    b0 = atom_basis(c0, "Ni", "SZ")
    env0 = FrozenEnvironmentAtom.from_atomic_rohf(28.0, c0, b0)
    e0 = _atomic_rohf_energy(env0)

    env_t = env0.transformed((4.705, 0.0, 0.0), symmetry_op=op, symmetry_axis=axis, spin_flip=False)
    na, nb, ntot = env_t.electron_counts()
    assert na == pytest.approx(15.0, abs=1e-12)
    assert nb == pytest.approx(13.0, abs=1e-12)
    assert ntot == pytest.approx(28.0, abs=1e-12)
    assert _atomic_rohf_energy(env_t) == pytest.approx(e0, abs=1e-12)

    env_tf = env0.transformed((4.705, 0.0, 0.0), symmetry_op=op, symmetry_axis=axis, spin_flip=True)
    naf, nbf, ntotf = env_tf.electron_counts()
    assert naf == pytest.approx(13.0, abs=1e-12)
    assert nbf == pytest.approx(15.0, abs=1e-12)
    assert ntotf == pytest.approx(28.0, abs=1e-12)
    assert _atomic_rohf_energy(env_tf) == pytest.approx(e0, abs=1e-12)


def test_parent_relative_vs_legacy_chaining_and_yaml_roundtrip():
    R_custom = _random_o3(909, det_sign=-1)
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        super_cycle_basis_mismatch="project",
    )
    a1 = AtomConfig(id="Ni1", element="Ni", xyz=[1.0, 2.0, 3.0], active=True)
    a2 = AtomConfig(
        id="Ni2", element="Ni", xyz=[4.0, 0.0, 0.0], clamped=True, equivalent_to="Ni1",
        symmetry_op=4, symmetry_axis=[1.0, 1.0, 0.0],
    )
    a3 = AtomConfig(
        id="Ni3", element="Ni", xyz=[-4.0, 0.0, 0.0], clamped=True, equivalent_to="Ni1",
        symmetry_matrix=R_custom.tolist(),
    )
    a4 = AtomConfig(
        id="Ni4", element="Ni", xyz=[0.0, 4.0, 0.0], clamped=True, equivalent_to="Ni1",
        symmetry_op=0,
    )
    deck = CalculationDeck(geometry=[a1, a2, a3, a4], net_spin=2, control=ctrl)
    # symmetry_op=0 must stay identity (0), NOT turn into -1
    assert a4.symmetry_op == 0
    np.testing.assert_allclose(deck.resolve_symmetry_matrix(a4), np.eye(3), atol=1e-14)
    np.testing.assert_allclose(deck.resolve_symmetry_matrix(a3), R_custom, atol=1e-14)

    # Order independence of resolve_symmetry_matrix
    deck_rev = CalculationDeck(geometry=[a1, a4, a3, a2], net_spin=2, control=ctrl)
    np.testing.assert_allclose(
        deck_rev.resolve_symmetry_matrix(a2), deck.resolve_symmetry_matrix(a2), atol=1e-14
    )
    np.testing.assert_allclose(
        deck_rev.resolve_symmetry_matrix(a3), deck.resolve_symmetry_matrix(a3), atol=1e-14
    )

    # YAML/dict round-trip preserves matrix, 3D vector axis, symmetry_op=0, and mismatch policy
    d_dict = deck.to_dict()
    assert d_dict["control"]["super_cycle_basis_mismatch"] == "project"
    rt = CalculationDeck.from_dict(d_dict)
    assert rt.control.super_cycle_basis_mismatch == "project"
    assert rt.geometry[3].symmetry_op == 0
    np.testing.assert_allclose(rt.geometry[2].symmetry_matrix, R_custom, atol=1e-14)
    np.testing.assert_allclose(rt.geometry[1].symmetry_axis, [1.0, 1.0, 0.0], atol=1e-14)

    # Legacy sequential chaining in resolve_atom_coordinates remains untouched
    leg_atoms = [
        AtomConfig(id="N1", element="N", xyz=[1.0, 0.0, 2.0]),
        AtomConfig(id="N2", element="N", xyz=[0.0, 0.0, 0.0], equivalent_to="N1", symmetry_op=-1, symmetry_axis="x"),
        AtomConfig(id="N3", element="N", xyz=[0.0, 0.0, 0.0], equivalent_to="N1", symmetry_op=-1, symmetry_axis="z"),
    ]
    resolve_atom_coordinates(leg_atoms)
    np.testing.assert_allclose(leg_atoms[1].xyz, [-1.0, 0.0, 2.0], atol=1e-14)
    # Sequential: N3 reflects N2 (not N1!) across XY plane -> [-1, 0, -2]
    np.testing.assert_allclose(leg_atoms[2].xyz, [-1.0, 0.0, -2.0], atol=1e-14)


# ---------------------------------------------------------------------------
# 4. Basis mismatch default "error" & opt-in SVD S-projection (R3)
# ---------------------------------------------------------------------------


def test_basis_mismatch_error_and_svd_s_projection():
    c0 = (0.0, 0.0, 0.0)
    c1 = (4.705, 0.0, 0.0)
    b_sz = atom_basis(c0, "Ni", "SZ")
    b_szp = atom_basis(c0, "Ni", "SZP")
    b_dzp = atom_basis(c0, "Ni", "DZP")

    env_dzp = FrozenEnvironmentAtom.from_atomic_rohf(28.0, c0, b_dzp)
    env_szp = FrozenEnvironmentAtom.from_atomic_rohf(28.0, c0, b_szp)
    env_sz = FrozenEnvironmentAtom.from_atomic_rohf(28.0, c0, b_sz)

    # Default error policy
    with pytest.raises(ValueError, match="super_cycle_basis_mismatch='error'"):
        env_dzp.transfer_to_basis(b_sz, c1)
    with pytest.raises(ValueError, match="super_cycle_basis_mismatch='error'"):
        env_szp.transfer_to_basis(b_sz, c1)

    # Permuted matched basis uses NO projection
    perm = np.arange(len(b_sz))[::-1]
    b_sz_perm = [b_sz[i] for i in perm]
    assert match_sto_bases(b_sz, b_sz_perm) is not None
    env_perm, diag_perm = env_sz.transfer_to_basis(b_sz_perm, c1)
    assert diag_perm["basis_projection_used"] is False
    assert diag_perm["min_projection_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert env_perm.electron_counts() == pytest.approx((15.0, 13.0, 28.0), abs=1e-12)

    # Opt-in downward projection DZP -> SZ and SZP -> SZ
    for src_env in (env_dzp, env_szp):
        proj_env, diag = src_env.transfer_to_basis(b_sz, c1, basis_mismatch="project")
        assert diag["basis_projection_used"] is True
        assert 0.90 < diag["min_projection_overlap"] <= 1.0
        na, nb, ntot = proj_env.electron_counts()
        assert na == pytest.approx(15.0, abs=1e-12)
        assert nb == pytest.approx(13.0, abs=1e-12)
        assert ntot == pytest.approx(28.0, abs=1e-12)
        assert proj_env.closed_projector_orbitals().shape[1] == 13
        S_sz = one_center_cross_overlap(proj_env.basis, proj_env.basis)
        np.testing.assert_allclose(
            proj_env.C_occ_alpha.T @ S_sz @ proj_env.C_occ_alpha, np.eye(15), atol=1e-12
        )
        np.testing.assert_allclose(
            proj_env.C_occ_beta.T @ S_sz @ proj_env.C_occ_beta, np.eye(13), atol=1e-12
        )

    # Upward projection SZ -> SZP is exact subspace inclusion (SZP = SZ + 4p)
    e_sz = _atomic_rohf_energy(env_sz)
    up_env, diag_up = env_sz.transfer_to_basis(b_szp, c1, basis_mismatch="project")
    assert diag_up["basis_projection_used"] is True
    assert diag_up["min_projection_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert _atomic_rohf_energy(up_env) == pytest.approx(e_sz, abs=1e-12)

    # Upward projection SZ -> DZP (independently optimized Clementi exponents)
    dzp_up, diag_dzp_up = env_sz.transfer_to_basis(b_dzp, c1, basis_mismatch="project")
    assert diag_dzp_up["basis_projection_used"] is True
    assert 0.95 < diag_dzp_up["min_projection_overlap"] < 1.0
    assert dzp_up.electron_counts() == pytest.approx((15.0, 13.0, 28.0), abs=1e-12)

    # Low-overlap warning when exponents are artificially mismatched
    b_src = [STO(c0, 1, 0, 0, 1.0)]
    b_bad = [STO(c0, 1, 0, 0, 5.0)]
    env_bad_src = FrozenEnvironmentAtom(1.0, c0, b_src, np.array([[1.0]]))
    with pytest.warns(UserWarning, match="Low SVD basis-projection overlap"):
        _, diag_low = env_bad_src.transfer_to_basis(b_bad, c1, basis_mismatch="project")
    assert diag_low["min_projection_overlap"] < 0.90

    # Rank guard when target basis is smaller than occupied orbital count
    with pytest.raises(ValueError, match="target basis rank too small"):
        project_orbitals_s_svd(env_sz.C_occ_alpha, b_sz, b_sz[:5])


def test_driver_and_schema_enforce_basis_mismatch_policy():
    ctrl_err = ControlConfig.localized_vb(
        basis="SZ",
        method="localized_vb",
        integral_backend="sto_ng",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
    )
    assert ctrl_err.super_cycle_basis_mismatch == "error"
    assert "super_cycle_basis_mismatch" not in ControlConfig().to_dict()

    deck_mismatch = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZP"),
            AtomConfig(
                id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True,
                basis="SZ", equivalent_to="Ni1",
            ),
        ],
        net_spin=2,
        control=ctrl_err,
    )
    with pytest.raises(ValueError, match="super_cycle_basis_mismatch='error'"):
        deck_mismatch.validate_super_cycle_basis_compatibility()
    with pytest.raises(ValueError, match="super_cycle_basis_mismatch='error'"):
        run_localized_vb(deck_mismatch, quiet=True)

    # fixed_state=True opt-out bypasses mismatch error
    deck_opt_out = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZP"),
            AtomConfig(
                id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True,
                fixed_state=True, basis="SZ", equivalent_to="Ni1",
            ),
        ],
        net_spin=2,
        control=ctrl_err,
    )
    deck_opt_out.validate_super_cycle_basis_compatibility()

    # control.spectator_update="frozen" opt-out also bypasses mismatch error
    ctrl_frz = ControlConfig.localized_vb(basis="SZ", method="localized_vb", spectator_update="frozen")
    deck_frz = CalculationDeck(
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZP"),
            AtomConfig(
                id="Ni2", element="Ni", xyz=[4.705, 0.0, 0.0], active=False, clamped=True,
                basis="SZ", equivalent_to="Ni1",
            ),
        ],
        net_spin=2,
        control=ctrl_frz,
    )
    deck_frz.validate_super_cycle_basis_compatibility()
