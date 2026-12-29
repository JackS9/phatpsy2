"""Stage 3 tests for multi-valence-config CI mixing: QDPT-SOC (R6) & DZ L-BOVB leg (R8)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pyscf.scf import jk as scf_jk

from phatpsy.api.responses import compute_deck_hash
from phatpsy.bovb_breathing_leg import measure_ni_bovb_breathing_leg
from phatpsy.embedding import FrozenEnvironmentAtom, real_spherical_harmonics
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.qdpt_soc import (
    ALPHA_FS,
    HA_TO_CM,
    NIST_NI_3F_ORACLE_CM,
    build_atomic_breit_pauli_so_ao,
    build_one_center_angular_momentum_ao,
    evaluate_atomic_ni_3f_oracle,
    real_spherical_angular_momentum,
    solve_qdpt_soc,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig, VALID_SOC_MODES
from phatpsy.spectator_library import build_library_entry_from_state
from phatpsy.vb_driver import run_localized_vb


def _rodrigues_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    K = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=float,
    )
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _make_ni7_oh_deck(
    *,
    basis: str = "SZ",
    soc_mode: str = "none",
    vb_ci_mode: str = "cas",
    soc_nroots: int = 8,
    max_cycles: int = 0,
    optimize_orbitals: bool = False,
    r_nn: float = 4.71,
    quantization_axis=None,
) -> CalculationDeck:
    """Build a compact Ni7 O_h cluster (1 active Ni + 6 equivalent NN spectators)."""
    atoms = [
        AtomConfig(
            id="Ni1",
            element="Ni",
            xyz=[0.0, 0.0, 0.0],
            basis=basis,
            active=True,
            spin="up",
        )
    ]
    offsets = [
        ("Ni2", [r_nn, 0.0, 0.0]),
        ("Ni3", [-r_nn, 0.0, 0.0]),
        ("Ni4", [0.0, r_nn, 0.0]),
        ("Ni5", [0.0, -r_nn, 0.0]),
        ("Ni6", [0.0, 0.0, r_nn]),
        ("Ni7", [0.0, 0.0, -r_nn]),
    ]
    for aid, xyz in offsets:
        atoms.append(
            AtomConfig(
                id=aid,
                element="Ni",
                xyz=xyz,
                basis=basis,
                active=False,
                equivalent_to="Ni1",
                spin="up",
            )
        )
    ctrl_kw = dict(
        method="localized_vb",
        default_basis=basis,
        integral_backend="sto_ng",
        sto_ng_primitives=4,
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_projector_mode="core_smooth_pauli",
        spectator_update="frozen",
        entangled_bath="oh_6orb",
        entangled_bath_neutrality=True,
        vb_ci_mode=vb_ci_mode,
        vb_ci_state_average_degeneracy=True,
        optimize_orbitals=optimize_orbitals,
        max_cycles=max_cycles,
        target_spin=2,
        soc_mode=soc_mode,
        soc_nroots=soc_nroots,
        soc_somf_primitives=4,
    )
    if quantization_axis is not None:
        ctrl_kw["soc_quantization_axis"] = list(quantization_axis)
    return CalculationDeck(title="Ni7 Oh Stage 3 SOC", geometry=atoms, control=ControlConfig(**ctrl_kw))


# ---------------------------------------------------------------------------
# 1. Schema validation & default-stripping round-trip
# ---------------------------------------------------------------------------


def test_soc_schema_defaults_stripped_and_validated():
    assert VALID_SOC_MODES == ("none", "qdpt_somf", "qdpt_1e")
    c_def = ControlConfig(method="localized_vb", default_basis="SZ")
    d_def = c_def.to_dict()
    for k in (
        "soc_mode",
        "soc_nroots",
        "soc_include_delta_ms",
        "soc_quantization_axis",
        "soc_somf_primitives",
    ):
        assert k not in d_def

    # Deck hash invariance with soc_mode='none'
    deck_a = CalculationDeck(
        title="H2",
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4]),
        ],
        control=ControlConfig(method="localized_vb", default_basis="SZ"),
    )
    deck_b = CalculationDeck(
        title="H2",
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4]),
        ],
        control=ControlConfig(method="localized_vb", default_basis="SZ", soc_mode="none", soc_nroots=32),
    )
    assert compute_deck_hash(deck_a) == compute_deck_hash(deck_b)

    # Round-trip active SOC config
    c_soc = ControlConfig(
        method="localized_vb",
        default_basis="SZ",
        soc_mode="qdpt_somf",
        soc_nroots=24,
        soc_include_delta_ms=True,
        soc_quantization_axis=[1.0, 1.0, 0.0],
        soc_somf_primitives=6,
    )
    d_soc = c_soc.to_dict()
    assert d_soc["soc_mode"] == "qdpt_somf"
    assert d_soc["soc_nroots"] == 24
    assert d_soc["soc_somf_primitives"] == 6
    c_rt = ControlConfig.from_dict(d_soc)
    assert c_rt.soc_mode == "qdpt_somf"
    assert c_rt.soc_nroots == 24
    assert c_rt.soc_quantization_axis == [1.0, 1.0, 0.0]
    assert c_rt.soc_somf_primitives == 6

    # Invalid values rejected
    with pytest.raises(ValueError, match="soc_mode"):
        ControlConfig(soc_mode="invalid_soc")
    with pytest.raises(ValueError, match="soc_nroots"):
        ControlConfig(soc_nroots=0)
    with pytest.raises(ValueError, match="soc_nroots"):
        ControlConfig(soc_nroots=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="soc_somf_primitives"):
        ControlConfig(soc_somf_primitives=5)
    with pytest.raises(ValueError, match="soc_quantization_axis"):
        ControlConfig(soc_quantization_axis=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="soc_quantization_axis"):
        ControlConfig(soc_quantization_axis=[1.0, 0.0])


# ---------------------------------------------------------------------------
# 2. Exact angular momentum algebra & SO(3) covariance
# ---------------------------------------------------------------------------


def test_real_spherical_angular_momentum_algebra_and_fd_action():
    rng = np.random.default_rng(12345)
    pts = rng.normal(size=(40, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    eps = 1.0e-6
    Y0 = real_spherical_harmonics(pts, 3)

    for l in (0, 1, 2, 3):
        Lx, Ly, Lz = real_spherical_angular_momentum(l)
        I_l = np.eye(2 * l + 1, dtype=complex)
        assert np.max(np.abs((Lx @ Ly - Ly @ Lx) - 1j * Lz)) < 1.0e-14
        assert np.max(np.abs((Ly @ Lz - Lz @ Ly) - 1j * Lx)) < 1.0e-14
        assert np.max(np.abs((Lz @ Lx - Lx @ Lz) - 1j * Ly)) < 1.0e-14
        assert np.max(np.abs((Lx @ Lx + Ly @ Ly + Lz @ Lz) - l * (l + 1) * I_l)) < 1.0e-13
        for M in (Lx, Ly, Lz):
            assert np.max(np.abs(M.real)) == 0.0
            assert np.max(np.abs(M - M.conj().T)) < 1.0e-14

        ms = list(range(-l, l + 1))
        S0 = np.column_stack([Y0[(l, m)] for m in ms])
        for axis, Lmat in enumerate((Lx, Ly, Lz)):
            e_ax = np.zeros(3)
            e_ax[axis] = 1.0
            dp = np.cross(e_ax, pts)
            pp = pts + eps * dp
            pp /= np.linalg.norm(pp, axis=1, keepdims=True)
            pm = pts - eps * dp
            pm /= np.linalg.norm(pm, axis=1, keepdims=True)
            Yp = real_spherical_harmonics(pp, l)
            Ym = real_spherical_harmonics(pm, l)
            Sp = np.column_stack([Yp[(l, m)] for m in ms])
            Sm = np.column_stack([Ym[(l, m)] for m in ms])
            L_num = -1j * (Sp - Sm) / (2.0 * eps)
            assert np.max(np.abs(L_num - S0 @ Lmat)) < 1.0e-8


# ---------------------------------------------------------------------------
# 3. Breit-Pauli SOMF screening & shell-slice parity
# ---------------------------------------------------------------------------


def test_breit_pauli_somf_slice_parity_and_screening():
    b = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    _, ctx = sto_ng_ao_integrals([(28.0, (0.0, 0.0, 0.0), b)], n_prim=4, build_eri=False, return_pyscf_context=True)
    # Build simple spherical Ni 3d8 4s2 AO density
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    C_core = spherical_atomic_rhf_orbitals(28.0, b, shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [1.6]}, return_occs={0: 3, 1: 2, 2: 0})
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    C_d = C_val[:, :5]
    C_s = C_val[:, 5:6]
    D_tot = 2.0 * (C_core @ C_core.T) + 1.6 * (C_d @ C_d.T) + 2.0 * (C_s @ C_s.T)

    # Full un-sliced reference via get_jk
    mol = ctx.mol
    ao_map = ctx.ao_map
    D_py = ao_map @ D_tot @ ao_map.T
    h1_py = mol.intor("int1e_pnucxp")
    vj, vk1 = scf_jk.get_jk(mol, (D_py, D_py), scripts=("a2ij,lk->ij", "a2ij,jk->il"), intor="int2e_p1vxp1_sph", comp=3)
    vk2 = -vk1.transpose(0, 2, 1)
    hs_full_py = h1_py + vj - 1.5 * (vk1 + vk2)
    hs_ref = np.array([(1j * 0.5 * ALPHA_FS ** 2) * (ao_map.T @ hs_full_py[c] @ ao_map) for c in range(3)])

    h_1e = build_atomic_breit_pauli_so_ao(b, 28.0, D_tot, mode="qdpt_1e", n_prim_1e=4)
    h_somf = build_atomic_breit_pauli_so_ao(b, 28.0, D_tot, mode="qdpt_somf", n_prim_1e=4, n_prim_2e=4)
    assert np.max(np.abs(h_somf - h_somf.conj().transpose(0, 2, 1))) < 1.0e-13
    # Shell-sliced d-block agrees with full reference on the 3d subspace to machine precision
    assert np.max(np.abs(C_d.T @ (h_somf[2] - hs_ref[2]) @ C_d)) < 1.0e-13
    assert np.max(np.abs(C_d.T @ (h_somf[0] - hs_ref[0]) @ C_d)) < 1.0e-13

    # 2e SSO+SOO screening strictly reduces bare 1e coupling constant xi_3d
    xi_1e = float(np.max(np.abs(np.linalg.eigvalsh(C_d.T @ h_1e[2] @ C_d))) / 2.0) * HA_TO_CM
    xi_somf = float(np.max(np.abs(np.linalg.eigvalsh(C_d.T @ h_somf[2] @ C_d))) / 2.0) * HA_TO_CM
    assert 0.0 < xi_somf < xi_1e


# ---------------------------------------------------------------------------
# 4. NIST ASD Ni 3F4 / 3F3 / 3F2 fine-structure oracle (SZ & DZ)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis_name,check_nist_pct", [("SZ", False), ("DZ", True)])
def test_nist_ni_3f_fine_structure_oracle(basis_name: str, check_nist_pct: bool):
    res = evaluate_atomic_ni_3f_oracle(basis_name=basis_name, mode="qdpt_somf", n_prim_1e=6, n_prim_2e=4)
    assert res["hermiticity_err"] < 1.0e-13
    assert res["degeneracies"] == [9, 7, 5]
    assert res["e_3f4_cm"] == 0.0
    assert res["e_3f3_cm"] is not None and res["e_3f2_cm"] is not None
    assert 0.0 < res["e_3f3_cm"] < res["e_3f2_cm"]
    ratio = res["lande_ratio_3f2_3f3"]
    assert ratio is not None and 1.60 <= ratio <= 1.76

    # M_J = +4 moments: exact 3F4 -> mu_L = +3, mu_S = +2, mu_tot = +5
    assert abs(res["mu_orbital_mj4"] - 3.0) < 0.02
    assert abs(res["mu_spin_mj4"] - 2.0) < 0.02
    assert abs(res["mu_total_mj4"] - 5.0) < 0.02
    assert abs((res["mu_orbital_mj4"] + 0.5 * res["mu_spin_mj4"]) - 4.0) < 1.0e-8

    if check_nist_pct:
        # Pure first-principles DZ SOMF (zero tuning) within 15% of NIST ASD
        assert abs(res["e_3f3_cm"] - NIST_NI_3F_ORACLE_CM["3F3"]) / NIST_NI_3F_ORACLE_CM["3F3"] < 0.15
        assert abs(res["e_3f2_cm"] - NIST_NI_3F_ORACLE_CM["3F2"]) / NIST_NI_3F_ORACLE_CM["3F2"] < 0.15


# ---------------------------------------------------------------------------
# 5. Exact SO(3) rotational invariance under arbitrary 3D frame rotation
# ---------------------------------------------------------------------------


def test_qdpt_soc_so3_rotational_invariance():
    """Rotate an axially split Ni d8 Hamiltonian + SO + L + quantization axis by 37°."""
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    b = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    ints, _ = sto_ng_ao_integrals([(28.0, (0.0, 0.0, 0.0), b)], n_prim=4, build_eri=True, return_pyscf_context=True)
    C_core = spherical_atomic_rhf_orbitals(28.0, b, shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [1.6]}, return_occs={0: 3, 1: 2, 2: 0})
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    C_d = C_val[:, :5]
    C_s = C_val[:, 5:6]
    C_inact = np.hstack([C_core, C_s])
    D_inact = 2.0 * (C_inact @ C_inact.T)
    D_tot = D_inact + 1.6 * (C_d @ C_d.T)

    J_i = np.einsum("pqrs,rs->pq", ints.eri, D_inact)
    K_i = np.einsum("prqs,rs->pq", ints.eri, D_inact)
    # Add a weak axial crystal-field splitting along z to break spherical symmetry cleanly
    h1_eff = C_d.T @ (ints.h + J_i - 0.5 * K_i) @ C_d
    # Apply axial field proportional to L_z^2 (rotationally covariant!)
    L_ao = build_one_center_angular_momentum_ao(b, ints.S)
    L_mo = np.array([C_d.T @ L_ao[c] @ C_d for c in range(3)])
    h1_ax_0 = h1_eff + 0.005 * np.real(L_mo[2] @ L_mo[2])
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, C_d, C_d, C_d, C_d, optimize=True)
    h_so_ao = build_atomic_breit_pauli_so_ao(b, 28.0, D_tot, mode="qdpt_somf", n_prim_1e=4, n_prim_2e=4, l_filter=(2,))

    axis_0 = np.array([0.0, 0.0, 1.0])
    soc_0 = solve_qdpt_soc(
        h1_ax_0, h1_ax_0, eri_mo, C_d, (5, 3), h_so_ao, {"Ni1": L_ao},
        mode="qdpt_somf", nroots=10, include_delta_ms=True, quantization_axis=axis_0,
    )

    R = _rodrigues_rotation(np.array([1.0, 2.0, 3.0]), math.radians(37.0))
    axis_r = R @ axis_0
    # Rotate vector operators (L_ao and h_so_ao) AND crystal-field axis into rotated frame
    L_ao_r = np.einsum("ij,jkl->ikl", R, L_ao)
    h_so_ao_r = np.einsum("ij,jkl->ikl", R, h_so_ao)
    L_mo_r = np.array([C_d.T @ L_ao_r[c] @ C_d for c in range(3)])
    # In rotated coordinates, the original z-axis is now R @ e_z!
    L_z_in_r = axis_r[0] * L_mo_r[0] + axis_r[1] * L_mo_r[1] + axis_r[2] * L_mo_r[2]
    h1_ax_r = h1_eff + 0.005 * np.real(L_z_in_r @ L_z_in_r)
    soc_r = solve_qdpt_soc(
        h1_ax_r, h1_ax_r, eri_mo, C_d, (5, 3), h_so_ao_r, {"Ni1": L_ao_r},
        mode="qdpt_somf", nroots=10, include_delta_ms=True, quantization_axis=axis_r,
    )

    assert abs(soc_0["ground_energy_ha"] - soc_r["ground_energy_ha"]) < 1.0e-7
    assert abs(soc_0["mu_orbital_total"] - soc_r["mu_orbital_total"]) < 1.0e-5
    assert abs(soc_0["mu_total_so"] - soc_r["mu_total_so"]) < 1.0e-5


# ---------------------------------------------------------------------------
# 6. End-to-end run_localized_vb QDPT-SOC & spectator library provenance
# ---------------------------------------------------------------------------


def test_end_to_end_spin_only_stays_blocked_and_h2_soc_zero():
    # Closed-shell H2 with SOC enabled -> zero orbital moment, status='evaluated'
    h2 = CalculationDeck(
        title="H2 SOC check",
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, -0.7], basis="SZ"),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 0.7], basis="SZ"),
        ],
        control=ControlConfig(
            method="localized_vb",
            default_basis="SZ",
            integral_backend="sto_ng",
            sto_ng_primitives=4,
            soc_mode="qdpt_somf",
            soc_nroots=4,
        ),
    )
    st_h2 = run_localized_vb(h2, quiet=True)
    assert st_h2["orbital_moment_model"] == "qdpt_soc_somf"
    ssm_h2 = st_h2["shell_spin_moments"]
    assert ssm_h2["total_moment_gate_status"] == "evaluated"
    assert abs(ssm_h2["cluster_totals"]["mu_orbital"]) < 1.0e-10

    # Default soc_mode='none' on Ni7 Oh strictly preserves absent_no_soc / blocked_on_soc
    ni7_off = _make_ni7_oh_deck(basis="SZ", soc_mode="none")
    st_off = run_localized_vb(ni7_off, quiet=True)
    assert st_off["orbital_moment_model"] == "absent_no_soc"
    assert st_off["shell_spin_moments"]["total_moment_gate_status"] == "blocked_on_soc"
    assert st_off["shell_spin_moments"]["per_atom"]["Ni1"]["mu_orbital"] == 0.0
    assert "qdpt_soc" not in st_off


def test_oh_crystal_field_van_vleck_positive_mu_l_oracle():
    """Textbook Van Vleck check: Ni 3d^8 ^3A_2g in O_h field gives positive mu_L ~ 4*xi/10Dq."""
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    b = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    ints, _ = sto_ng_ao_integrals([(28.0, (0.0, 0.0, 0.0), b)], n_prim=4, build_eri=True, return_pyscf_context=True)
    C_core = spherical_atomic_rhf_orbitals(
        28.0, b, shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [1.6]}, return_occs={0: 3, 1: 2, 2: 0}
    )
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    C_d = C_val[:, :5]
    C_s = C_val[:, 5:6]
    C_inact = np.hstack([C_core, C_s])
    D_inact = 2.0 * (C_inact @ C_inact.T)
    D_tot = D_inact + 1.6 * (C_d @ C_d.T)
    J_i = np.einsum("pqrs,rs->pq", ints.eri, D_inact)
    K_i = np.einsum("prqs,rs->pq", ints.eri, D_inact)
    h1_eff = C_d.T @ (ints.h + J_i - 0.5 * K_i) @ C_d
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, C_d, C_d, C_d, C_d, optimize=True)
    h_so_ao = build_atomic_breit_pauli_so_ao(b, 28.0, D_tot, mode="qdpt_somf", n_prim_1e=4, n_prim_2e=4, l_filter=(2,))
    L_ao = build_one_center_angular_momentum_ao(b, ints.S)

    ten_dq_ha = 0.04
    d_ms = [int(b[int(np.argmax(np.abs(C_d[:, k])))].m) for k in range(5)]
    h1_oh = h1_eff.copy()
    for k, m in enumerate(d_ms):
        if m in (0, 2):  # e_g (z^2, x^2-y^2) raised by +10Dq -> ^3A_2g ground state
            h1_oh[k, k] += ten_dq_ha

    soc_oh = solve_qdpt_soc(
        h1_oh, h1_oh, eri_mo, C_d, (5, 3), h_so_ao, {"Ni1": L_ao},
        mode="qdpt_somf", nroots=25, include_delta_ms=True,
    )
    xi_ha = float(np.max(np.abs(np.linalg.eigvalsh(C_d.T @ h_so_ao[2] @ C_d))) / 2.0)
    mu_l_van_vleck = 4.0 * xi_ha / ten_dq_ha  # 8 * |lambda| / 10Dq with lambda = -xi/2

    # Exact O_h spin-orbit multiplet structure: ^3A_2g (3) + ^3T_2g -> (2, 3, 3, 1)
    assert [int(lv["degeneracy"]) for lv in soc_oh["levels_cm"][:5]] == [3, 2, 3, 3, 1]
    assert soc_oh["mu_spin_so"] > 1.98
    assert soc_oh["mu_orbital_total"] > 0.15
    assert abs(soc_oh["mu_orbital_total"] - mu_l_van_vleck) / mu_l_van_vleck < 0.05


def test_ni7_oh_entangled_bath_qdpt_soc_and_library_provenance():
    deck_cas = _make_ni7_oh_deck(basis="SZ", soc_mode="qdpt_somf", vb_ci_mode="cas", soc_nroots=8)
    st_cas = run_localized_vb(deck_cas, quiet=True)
    assert st_cas["orbital_moment_model"] == "qdpt_soc_somf"
    assert "qdpt_soc" in st_cas
    ssm = st_cas["shell_spin_moments"]
    assert ssm["total_moment_gate_status"] == "evaluated"
    ni1_m = ssm["per_atom"]["Ni1"]
    mu_s = float(ni1_m["mu_spin_total"])
    mu_l = float(ni1_m["mu_orbital"])
    mu_t = float(ni1_m["mu_total"])
    # Exact sum rule
    assert abs(mu_t - (mu_s + mu_l)) < 1.0e-12
    # Quenched well below isolated Ni atom (mu_L = 3.0 in 3F4)
    assert math.isfinite(mu_l)
    assert abs(mu_l) < 1.5
    # Verify SOC lowers total energy relative to spin-free ground root
    assert st_cas["qdpt_soc"]["soc_energy_lowering_ha"] <= 1.0e-12
    assert "benchmark_gate" in ssm
    assert ssm["benchmark_gate"]["benchmark_total_mu_b"] == 0.61

    # Parity between full CAS and restricted_config CI through solve_qdpt_soc on isolated Ni CAS(10e, 6o)
    from phatpsy.valence_config_ci import build_multi_config_ni_vb_specs

    ni_atom = AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], basis="SZ", active=True, spin="up")
    ni_specs = build_multi_config_ni_vb_specs([ni_atom], include_cores=False)
    ni_cas = CalculationDeck(
        title="Ni CAS SOC parity",
        geometry=[ni_atom],
        control=ControlConfig(
            method="localized_vb",
            default_basis="SZ",
            integral_backend="sto_ng",
            sto_ng_primitives=4,
            core_embedding="exact_backprojected",
            vb_orbital_specs=ni_specs,
            vb_ci_mode="cas",
            optimize_orbitals=False,
            max_cycles=0,
            target_spin=2,
            soc_mode="qdpt_somf",
            soc_nroots=12,
            soc_somf_primitives=4,
        ),
    )
    ni_rc = CalculationDeck(
        title="Ni restricted_config SOC parity",
        geometry=[AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], basis="SZ", active=True, spin="up")],
        control=ControlConfig(
            method="localized_vb",
            default_basis="SZ",
            integral_backend="sto_ng",
            sto_ng_primitives=4,
            core_embedding="exact_backprojected",
            vb_orbital_specs=ni_specs,
            vb_ci_mode="restricted_config",
            vb_ci_max_charge_transfer=2,
            optimize_orbitals=False,
            max_cycles=0,
            target_spin=2,
            soc_mode="qdpt_somf",
            soc_nroots=12,
            soc_somf_primitives=4,
        ),
    )
    st_ni_cas = run_localized_vb(ni_cas, quiet=True)
    st_ni_rc = run_localized_vb(ni_rc, quiet=True)
    assert abs(st_ni_rc["qdpt_soc"]["ground_energy_ha"] - st_ni_cas["qdpt_soc"]["ground_energy_ha"]) < 1.0e-7
    assert abs(
        st_ni_rc["shell_spin_moments"]["per_atom"]["Ni1"]["mu_orbital"]
        - st_ni_cas["shell_spin_moments"]["per_atom"]["Ni1"]["mu_orbital"]
    ) < 1.0e-5

    # Propagate SOC provenance into lossless v2 spectator library entry (without loosening gates)
    entry = build_library_entry_from_state(
        st_cas,
        "Ni1",
        site_class="bulk",
        deck=deck_cas,
        enforce_admission=False,
    )
    sp = entry.provenance["spin"]
    assert sp["orbital_moment_model"] == "qdpt_soc_somf"
    assert sp["total_moment_gate_status"] == "evaluated"
    assert abs(sp["mu_orbital"] - mu_l) < 1.0e-12
    assert abs(sp["mu_total"] - mu_t) < 1.0e-12
    assert entry.provenance["method"]["soc_mode"] == "qdpt_somf"


# ---------------------------------------------------------------------------
# 7. Diagnostic DZ L-BOVB breathing-leg measurements (R8)
# ---------------------------------------------------------------------------


def test_bovb_breathing_leg_ni_sz_control_and_dz_radial_breathing():
    # SZ exact zero-breathing control (1 3d radial function, 1 core-orthogonal 4s function)
    sz = measure_ni_bovb_breathing_leg(basis="SZ", system="ni_atom", n_prim=4)
    assert sz["n_3d_free_dof"] == 0
    assert sz["n_4s_free_dof"] == 0
    for cname in ("d8s2", "d9s1", "d10s0"):
        assert abs(sz["configs"][cname]["delta_breath_ha"]) <= 1.0e-10
    assert abs(sz["breathing_gap_shift_ev"]) <= 1.0e-8

    # DZ non-zero radial 3d breathing across d8 -> d9 -> d10
    dz = measure_ni_bovb_breathing_leg(basis="DZ", system="ni_atom", n_prim=4)
    assert dz["n_3d_free_dof"] >= 1
    assert dz["configs"]["d9s1"]["delta_breath_ha"] < -1.0e-4
    assert dz["configs"]["d10s0"]["delta_breath_ha"] < -1.0e-4
    # Physical trend: adding 3d electrons screens nucleus -> 3d orbital expands radially!
    r8 = dz["configs"]["d8s2"]["mean_r_3d_relaxed_bohr"]
    r9 = dz["configs"]["d9s1"]["mean_r_3d_relaxed_bohr"]
    r10 = dz["configs"]["d10s0"]["mean_r_3d_relaxed_bohr"]
    assert r8 < r9 < r10
    # Breathing stabilizes d9s1 relative to d8s2 -> negative gap shift!
    assert dz["breathing_gap_shift_ev"] < 0.0
    assert dz["gap_d9_d8_relaxed_ev"] < dz["gap_d9_d8_shared_ev"]


def test_bovb_breathing_leg_ni2_variational_scan_closure():
    res = measure_ni_bovb_breathing_leg(
        basis="SZ",
        system="ni2",
        r_bohr=4.71,
        n_prim=4,
        endpoint_maxiter=20,
    )
    assert res["delta_breath_var_ha"] <= 0.0
    assert res["e_sub_breath_ha"] <= res["e_sub_common_ha"] + 1.0e-12
    assert res["max_config_closure_residual_ha"] <= 1.0e-9
    assert 0.0 <= res["alpha_opt"] <= 1.0
