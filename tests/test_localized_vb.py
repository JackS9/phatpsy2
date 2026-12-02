"""
Tests for the exact-integral localized-orbital VB layer (phatpsy/localized_vb.py).

References are independent of the code path under test:
  - Heitler-London and Weinbaum H2 energies from Sugiura closed-form integrals.
  - Full nonorthogonal-determinant CI (generalized Loewdin rules, including
    symmetry-singular overlap blocks) versus PySCF FCI in an orthonormalized basis.
  - RHF with custom exact-STO integrals versus the closed-shell determinant energy.
"""
from itertools import combinations

import numpy as np
import pytest

from phatpsy.localized_vb import (cas_energy, covalent_determinants, determinant_pair,
                                  diatomic_ao_integrals, generalized_ci_energy, pp_energy,
                                  pyscf_mean_field)
from phatpsy.two_center_integrals import STO
from tests.test_two_center_integrals import _sugiura


@pytest.fixture(scope="module")
def h2_ints():
    return diatomic_ao_integrals([STO((0, 0, 0), 1, 0, 0, 1.0)], [STO((0, 0, 1.4), 1, 0, 0, 1.0)], 1.0, 1.0)


def test_h2_pp_covalent_cas_match_closed_forms(h2_ints):
    R = 1.4
    ref = _sugiura(R)
    S = ref["S"]
    haa, hab = 0.5 + ref["Vaa"], ref["Tab"] + ref["Vab"]
    e_hl = (2 * haa + 2 * S * hab + ref["J"] + ref["K"]) / (1 + S * S) + 1 / R
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    none = np.zeros((2, 0))
    assert pp_energy(none, [(a, b)], h2_ints) == pytest.approx(e_hl, abs=1e-12)
    assert generalized_ci_energy(covalent_determinants(none, [a, b]), h2_ints)[0] == pytest.approx(e_hl, abs=1e-12)
    # Weinbaum (covalent + ionic) = sigma_g^2/sigma_u^2 CI (see test_vb_correction)
    assert cas_energy(none, [a, b], h2_ints) == pytest.approx(-1.106556606, abs=1e-8)


def test_full_nonorthogonal_ci_with_singular_blocks_equals_orthonormal_fci():
    """Two centers with 1s and 2p_x each, four electrons: s_A/p_x,B overlaps vanish by
    symmetry, so many determinant pairs have singular orbital-overlap blocks."""
    R = 1.6
    A, B = (0.0, 0.0, 0.0), (0.0, 0.0, R)
    ints = diatomic_ao_integrals(
        [STO(A, 1, 0, 0, 1.2), STO(A, 2, 1, 1, 1.0)], [STO(B, 1, 0, 0, 1.2), STO(B, 2, 1, 1, 1.0)], 2.0, 2.0
    )
    act = [np.eye(4)[:, k] for k in range(4)]
    dets = []
    for al in combinations(range(4), 2):
        for be in combinations(range(4), 2):
            dets.append((np.array([act[k] for k in al]).T, np.array([act[k] for k in be]).T, 1.0))
    e_noci = generalized_ci_energy(dets, ints)[0]
    e_fci = cas_energy(np.zeros((4, 0)), act, ints, nelec_act=(2, 2))
    assert e_noci == pytest.approx(e_fci, abs=1e-9)


def test_closed_shell_determinant_matches_pyscf_rhf():
    R = 2.0
    A, B = (0.0, 0.0, 0.0), (0.0, 0.0, R)
    ints = diatomic_ao_integrals(
        [STO(A, 1, 0, 0, 2.7), STO(A, 2, 0, 0, 0.65)], [STO(B, 1, 0, 0, 2.7), STO(B, 2, 0, 0, 0.65)], 3.0, 3.0
    )
    mf = pyscf_mean_field(ints, (3, 3), "RHF")
    C = mf.mo_coeff[:, :3]
    s, h = determinant_pair(C, C, C, C, ints)
    assert h / s == pytest.approx(mf.e_tot, abs=1e-10)



def test_cas_analytic_orbital_gradient_matches_finite_differences():
    """Analytic gradient of the one-center CAS energy (mirror-symmetric N2 and general
    CO parametrizations) against central finite differences."""
    import sys
    sys.path.insert(0, "tools")
    from localized_vb_scan import NELEC, build_model, initial_orbitals
    from phatpsy.localized_vb import atom_basis

    for a, b, R in (("N", "N", 2.0744), ("C", "O", 2.132)):
        ints = diatomic_ao_integrals(
            atom_basis((0, 0, 0), a, "DZ"),
            atom_basis((0, 0, R), b, "DZ"),
            float(NELEC[a]),
            float(NELEC[b]),
            n_eta=24,
            lmax=14,
        )
        m = build_model(ints, a, b, a == b)
        m.method = "cas"
        x = m.pack(initial_orbitals(m)) + 0.05 * np.random.default_rng(1).standard_normal(m.nparam)
        e, g = m.energy_and_grad(x)
        assert e == pytest.approx(m.energy(x), abs=1e-10)
        for i in range(0, x.size, max(1, x.size // 6)):
            xp, xm = x.copy(), x.copy()
            xp[i] += 1e-5
            xm[i] -= 1e-5
            assert g[i] == pytest.approx((m.energy(xp) - m.energy(xm)) / 2e-5, abs=1e-7)


def test_own_atom_character_closed_form_and_gauge_invariance(h2_ints):
    """sigma_g = (a + b)/sqrt(2(1+S)) has own-atom character (1+S)/2 on either atom;
    a one-center orbital has 1; the measure is invariant to rotations within a subspace."""
    from phatpsy.localized_vb import own_atom_character

    S = h2_ints.S[0, 1]
    sg = np.array([[1.0], [1.0]])
    assert own_atom_character(h2_ints, sg, 0, 1)[0] == pytest.approx((1 + S) / 2, abs=1e-12)
    assert own_atom_character(h2_ints, np.array([[1.0], [0.0]]), 0, 1)[0] == pytest.approx(1.0, abs=1e-12)
    W = np.eye(2)
    U = np.array([[0.6, -0.8], [0.8, 0.6]])
    assert np.allclose(own_atom_character(h2_ints, W, 0, 1), own_atom_character(h2_ints, W @ U, 0, 1))


def test_masked_vb_unrestricted_domains_reproduce_casscf():
    """With every orbital allowed on all atoms, the masked model is CASSCF; with
    one-center domains it is variationally above it."""
    from pyscf import mcscf
    from phatpsy.localized_vb import MaskedVB, orthonormal_mo_guess

    R = 2.0
    A, B = (0.0, 0.0, 0.0), (0.0, 0.0, R)
    ints = diatomic_ao_integrals(
        [STO(A, 1, 0, 0, 2.7), STO(A, 2, 0, 0, 0.65), STO(A, 2, 1, 0, 0.65)],
        [STO(B, 1, 0, 0, 2.7), STO(B, 2, 0, 0, 0.65), STO(B, 2, 1, 0, 0.65)], 3.0, 3.0)
    roles = ["inactive", "inactive", "active", "active"]
    onA, onB, every = np.arange(3), np.arange(3, 6), np.arange(6)
    x_core = [np.eye(6)[0], np.eye(6)[3]]
    act = [np.eye(6)[1] + 0.3 * np.eye(6)[2], np.eye(6)[4] - 0.3 * np.eye(6)[5]]
    strict = MaskedVB(ints, roles, [onA, onB, onA, onB], (1, 1))
    free = MaskedVB(ints, roles, [every] * 4, (1, 1))
    rs = strict.optimize(strict.pack(x_core + act))
    mf = pyscf_mean_field(ints, (3, 3), "RHF")
    Xi, Xa = strict.spaces(strict.orbitals(rs.x))
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.verbose = 0
    mc.conv_tol = 1e-11
    mc.conv_tol_grad = 1e-7
    mc.kernel(mo_coeff=orthonormal_mo_guess(Xi, Xa, ints.S))
    # At the CASSCF orbitals the unrestricted masked model reproduces E_CASSCF and is stationary
    C = mc.mo_coeff
    orbs = [C[:, 0], C[:, 1], C[:, 2], C[:, 3]]
    e, g = free.energy_and_grad(free.pack(orbs))
    assert e == pytest.approx(mc.e_tot, abs=1e-9)
    assert np.max(np.abs(g)) < 1e-5
    # Strict one-center domains are variationally above CASSCF
    assert rs.fun >= mc.e_tot - 1e-9


# ---------------------------------------------------------------------------
# Masked Orbital Optimization Stage 1 Acceptance Gate Tests
# ---------------------------------------------------------------------------


def _assert_stage1_tangent_invariants(
    model,
    x0: np.ndarray,
    *,
    h: float = 1.0e-6,
    fd_tol: float = 1.0e-7,
    gauge_tol: float = 1.0e-13,
    check_delocalized_dim: bool = False,
):
    """Verify all Stage 1 metric horizontal tangent-space invariants on ``model`` at ``x0``."""
    e0, g_xi, g_u_proj, ts, gauge_inf = model.projected_energy_and_grad(x0)
    assert np.isfinite(e0)
    assert gauge_inf < gauge_tol, f"Gauge gradient norm {gauge_inf:.3e} >= {gauge_tol:.1e}"

    # 1. Exact delocalized dimension count: n_i*n_a + n_i*n_virt + n_a*n_virt
    if check_delocalized_dim:
        _, _, F_list, _ = model.domain_bases()
        d_full = F_list[0].shape[1]
        n_i = sum(1 for r in model.roles if r == "inactive")
        n_a = sum(1 for r in model.roles if r == "active")
        n_virt = d_full - (n_i + n_a)
        expected_dim = n_i * n_a + n_i * n_virt + n_a * n_virt
        assert ts.total_dim == expected_dim, (
            f"Delocalized horizontal dim {ts.total_dim} != expected {expected_dim}"
        )

    # 2. Central finite differences along every orthonormal horizontal basis direction xi_j
    g_fd = np.zeros_like(g_xi)
    for j in range(ts.total_dim):
        step = np.zeros(ts.total_dim, dtype=float)
        step[j] = h
        xp = model.retract_xi(x0, step, tangent=ts)
        xm = model.retract_xi(x0, -step, tangent=ts)
        ep = model.energy(xp)
        em = model.energy(xm)
        g_fd[j] = (ep - em) / (2.0 * h)
    max_err = float(np.max(np.abs(g_xi - g_fd))) if ts.total_dim > 0 else 0.0
    assert max_err < fd_tol, f"Analytic vs FD horizontal grad max_err={max_err:.3e} >= {fd_tol:.1e}"

    # 3. Exact gauge invariance along every redundant direction in R_p
    #    (scaled by 2e-15 * |E0| so heavy molecules like NO at |E0| ~ 129 Ha
    #    respect the ~4-ULP IEEE-754 float64 roundoff floor).
    h_gauge = 1.0e-4
    e_gauge_tol = max(gauge_tol, 2.0e-15 * abs(e0))
    for p, Q_R in enumerate(ts.Q_R_list):
        for col in range(Q_R.shape[1]):
            du_parts = [np.zeros_like(u) for u in ts.u_parts]
            du_parts[p] = h_gauge * Q_R[:, col]
            x_g = model.retract(x0, du_parts)
            e_g = model.energy(x_g)
            assert abs(e_g - e0) < e_gauge_tol, (
                f"Gauge perturbation orbital {p} mode {col} changed E by {abs(e_g - e0):.3e} Ha "
                f"(tol {e_gauge_tol:.3e})"
            )

    # 4. Strict domain confinement (zero leakage outside M_p) and unit S-norm after retraction
    S = model._metric()
    rng = np.random.default_rng(42)
    xi_rand = rng.uniform(-0.05, 0.05, size=ts.total_dim)
    x_ret = model.retract_xi(x0, xi_rand, tangent=ts)
    orbs_ret = model.orbitals(x_ret)
    for p, (orb, mask) in enumerate(zip(orbs_ret, model.masks)):
        outside = np.ones(model.ints.nao, dtype=bool)
        outside[mask] = False
        if np.any(outside):
            assert float(np.max(np.abs(orb[outside]))) == 0.0
        s_norm = float(orb @ S @ orb)
        assert s_norm == pytest.approx(1.0, abs=1.0e-13)


def _build_sto6g_integrals(active_atoms, basis_name: str):
    """Build STO-6G MolecularAOIntegrals for ``active_atoms`` without invoking SCF."""
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.vb_driver import _atomic_num

    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, basis_name),
        )
        for a in active_atoms
    ]
    return sto_ng_ao_integrals(specs, n_prim=6)


def test_stage1_horizontal_tangent_fd_parity_diatomics_and_spins():
    """Stage 1 gate: analytic projected orbital gradient vs central FD (< 1e-7 Ha),
    gauge annihilation (< 1e-13 Ha), zero leakage, and delocalized dimension count
    across H2 (closed-shell & high-spin), LiH, HF, and open-shell NO."""
    from phatpsy.builder import build_diatomic
    from phatpsy.localized_vb import MaskedVB
    from phatpsy.vb_driver import _build_general_vb_setup

    cases = [
        ("H", "H", 1.401, "DZ", 0, None),       # closed-shell H2 CAS(2,2)
        ("H", "H", 1.401, "DZ", 2, (2, 0)),     # single-determinant high-spin H2 (2,0)
        ("Li", "H", 3.015, "SZ", 0, None),      # LiH with inactive 1s core
        ("H", "F", 1.7328, "SZ", 0, None),      # HF with inactive core + lone pairs
        ("N", "O", 2.175, "SZ", 1, None),       # open-shell doublet NO
    ]
    for e1, e2, r_bohr, basis, tspin, nelec_override in cases:
        deck = build_diatomic(e1, e2, r_bohr, basis=basis, spins=["up", "down"], net_spin=0, units="bohr")
        active_atoms = list(deck.geometry)
        ints = _build_sto6g_integrals(active_atoms, basis)
        for dom_mode in ("strict_1c", "bond_local", "delocalized"):
            roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
                active_atoms, ints, dom_mode, "all_electron", tspin, 0, sto_ng_primitives=6
            )
            if nelec_override is not None:
                nelec_act = nelec_override
            model = MaskedVB(ints, roles, masks, nelec_act)
            x0 = model.pack(x0_orbs)
            # Perturb slightly off seed so gradient is non-trivial
            rng = np.random.default_rng(101 + len(x0))
            ts0 = model.horizontal_tangent_space(x0)
            if ts0.total_dim > 0:
                x0 = model.retract_xi(x0, rng.uniform(-0.08, 0.08, size=ts0.total_dim), tangent=ts0)
            _assert_stage1_tangent_invariants(
                model,
                x0,
                check_delocalized_dim=(dom_mode == "delocalized"),
            )


def test_stage1_horizontal_tangent_polyatomic_nested_and_partial_overlap():
    """Stage 1 gate: bent H2O with strict_1c, bond_local, delocalized, nested
    vb_orbital_specs, and partially overlapping polyatomic domains ([O, H1] / [O, H2])."""
    from phatpsy.builder import build_molecule
    from phatpsy.localized_vb import MaskedVB
    from phatpsy.vb_driver import _build_general_vb_setup

    geom = [
        ("O", [0.0, 0.0, 0.0], "up"),
        ("H", [0.0, 1.43, 1.10], "down"),
        ("H", [0.0, -1.43, 1.10], "down"),
    ]
    deck = build_molecule(geom, basis="SZ", net_spin=-1, units="bohr")
    active_atoms = list(deck.geometry)
    ints = _build_sto6g_integrals(active_atoms, "SZ")

    # 1. Standard domain modes (strict_1c, bond_local, delocalized)
    for dom_mode in ("strict_1c", "bond_local", "delocalized"):
        roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
            active_atoms, ints, dom_mode, "all_electron", 0, 0, sto_ng_primitives=6
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x0 = model.pack(x0_orbs)
        rng = np.random.default_rng(202 + len(x0))
        ts0 = model.horizontal_tangent_space(x0)
        x0 = model.retract_xi(x0, rng.uniform(-0.06, 0.06, size=ts0.total_dim), tangent=ts0)
        _assert_stage1_tangent_invariants(
            model,
            x0,
            check_delocalized_dim=(dom_mode == "delocalized"),
        )

    # 2. Nested vb_orbital_specs + partially overlapping domains ([O], [O,H1,H2], [O,H1], [O,H2])
    ao_o = np.where(ints.atom_of == 0)[0]
    ao_h1 = np.where(ints.atom_of == 1)[0]
    ao_h2 = np.where(ints.atom_of == 2)[0]
    ao_oh1 = np.sort(np.concatenate([ao_o, ao_h1]))
    ao_oh2 = np.sort(np.concatenate([ao_o, ao_h2]))
    ao_all = np.arange(ints.nao)

    roles_bl, _, nelec_bl, x0_bl = _build_general_vb_setup(
        active_atoms, ints, "bond_local", "all_electron", 0, 0, sto_ng_primitives=6
    )
    # Nested masks: O 1s on [O], two O lone pairs on [O,H1,H2] (nested superset of [O] and [O,H1]/[O,H2]),
    # four active orbitals with partially overlapping domains [O,H1], [O,H1], [O,H2], [O,H2]
    nested_masks = [ao_o, ao_all, ao_all, ao_oh1, ao_oh1, ao_oh2, ao_oh2]
    assert len(nested_masks) == len(roles_bl)
    model_nested = MaskedVB(ints, roles_bl, nested_masks, nelec_bl)
    x0_nested = model_nested.pack(x0_bl)
    ts_n = model_nested.horizontal_tangent_space(x0_nested)
    rng = np.random.default_rng(303)
    x0_nested = model_nested.retract_xi(
        x0_nested, rng.uniform(-0.05, 0.05, size=ts_n.total_dim), tangent=ts_n
    )
    _assert_stage1_tangent_invariants(model_nested, x0_nested)


def test_stage1_horizontal_tangent_embedded_integrals():
    """Stage 1 gate: horizontal tangent-space FD parity (< 1e-7 Ha), gauge
    annihilation (< 1e-13 Ha), and embedded-vs-full frozen-core active orbital
    gradient parity on EmbeddedAOIntegrals (exact_backprojected & huzinaga_pk)."""
    from phatpsy.builder import build_diatomic
    from phatpsy.embedding import embed_from_full_integrals
    from phatpsy.localized_vb import MaskedVB
    from phatpsy.vb_driver import _build_general_vb_setup

    for e1, e2, r_bohr in (("Li", "H", 3.015), ("H", "F", 1.7328)):
        deck = build_diatomic(e1, e2, r_bohr, basis="SZ", spins=["up", "down"], net_spin=0, units="bohr")
        active_atoms = list(deck.geometry)
        ints_full = _build_sto6g_integrals(active_atoms, "SZ")
        # Extract 1s core orbital on heavy atom (Li or F) as frozen core environment
        heavy_idx = 0 if e1 != "H" else 1
        ao_heavy = np.where(ints_full.atom_of == heavy_idx)[0]
        c_core = np.zeros((ints_full.nao, 1), dtype=float)
        c_core[ao_heavy[0], 0] = 1.0
        c_core /= np.sqrt(float(c_core[:, 0] @ ints_full.S @ c_core[:, 0]))

        for mode in ("exact_backprojected", "huzinaga_pk"):
            emb_ints = embed_from_full_integrals(ints_full, c_core, mode=mode)
            roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
                active_atoms, emb_ints, "bond_local", mode, 0, 0, sto_ng_primitives=6
            )
            model = MaskedVB(emb_ints, roles, masks, nelec_act)
            x0 = model.pack(x0_orbs)
            ts0 = model.horizontal_tangent_space(x0)
            rng = np.random.default_rng(404 + len(x0))
            if ts0.total_dim > 0:
                x0 = model.retract_xi(x0, rng.uniform(-0.06, 0.06, size=ts0.total_dim), tangent=ts0)
            _assert_stage1_tangent_invariants(model, x0)

            # For exact_backprojected (Level E1), verify energy and projected horizontal
            # orbital gradient match the full-system frozen-core CAS energy identically.
            if mode == "exact_backprojected":
                e_emb, g_xi_emb, _, ts_emb, _ = model.projected_energy_and_grad(x0)
                L_proj = emb_ints.L_backproj
                h_fd = 1.0e-6

                def _full_frozen_core_energy(x_emb: np.ndarray) -> float:
                    orbs_e = model.orbitals(x_emb)
                    orbs_full = [L_proj @ c for c in orbs_e]
                    inact_full = [c_core[:, 0]] + [c for r, c in zip(roles, orbs_full) if r == "inactive"]
                    act_full = [c for r, c in zip(roles, orbs_full) if r == "active"]
                    Xi_f = np.column_stack(inact_full)
                    return float(cas_energy(Xi_f, act_full, ints_full, nelec_act=nelec_act))

                e_full = _full_frozen_core_energy(x0)
                assert e_emb == pytest.approx(e_full, abs=1.0e-10)
                g_full_fd = np.zeros_like(g_xi_emb)
                for j in range(ts_emb.total_dim):
                    step = np.zeros(ts_emb.total_dim, dtype=float)
                    step[j] = h_fd
                    ep = _full_frozen_core_energy(model.retract_xi(x0, step, tangent=ts_emb))
                    em = _full_frozen_core_energy(model.retract_xi(x0, -step, tangent=ts_emb))
                    g_full_fd[j] = (ep - em) / (2.0 * h_fd)
                max_parity_err = float(np.max(np.abs(g_xi_emb - g_full_fd))) if ts_emb.total_dim > 0 else 0.0
                assert max_parity_err < 1.0e-7, (
                    f"Embedded vs full frozen-core grad parity err={max_parity_err:.3e} >= 1e-7"
                )


def test_stage1_b1_wavefunction_not_implemented_guard(h2_ints):
    """Stage 1 gate (Decision B1): unsupported vb_wavefunction on MaskedVB / LocalizedVBDriver
    raises NotImplementedError rather than silently running cas; 1c diatomic LocalizedVBModel
    retains pp/covalent/hl support."""
    from phatpsy.builder import build_diatomic, build_molecule
    from phatpsy.localized_vb import MaskedVB
    from phatpsy.vb_driver import LocalizedVBDriver

    # 1. Direct MaskedVB constructor guard
    for wf in ("pp", "covalent", "hl"):
        with pytest.raises(NotImplementedError, match="cas"):
            MaskedVB(h2_ints, ["active", "active"], [np.array([0]), np.array([1])], (1, 1), wavefunction=wf)

    drv = LocalizedVBDriver(quiet=True)

    # 2. Polyatomic H2O (MaskedVB path) must raise NotImplementedError for pp/covalent/hl
    h2o = build_molecule(
        [("O", [0.0, 0.0, 0.0], "up"), ("H", [0.0, 1.43, 1.10], "down"), ("H", [0.0, -1.43, 1.10], "down")],
        basis="SZ",
        net_spin=-1,
        units="bohr",
    )
    h2o.control.method = "localized_vb"
    h2o.control.domain_mode = "bond_local"
    h2o.control.integral_backend = "sto_ng"
    h2o.control.sto_ng_primitives = 6
    for wf in ("pp", "covalent", "hl"):
        h2o.control.vb_wavefunction = wf
        with pytest.raises(NotImplementedError, match="MaskedVB"):
            drv.run_deck(h2o)

    # 3. method="masked_vb" on H2 must also raise NotImplementedError for pp/covalent/hl
    h2 = build_diatomic("H", "H", 1.401, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr")
    h2.control.method = "masked_vb"
    h2.control.vb_wavefunction = "pp"
    with pytest.raises(NotImplementedError, match="MaskedVB"):
        drv.run_deck(h2)


# ---------------------------------------------------------------------------
# Masked Orbital Optimization Stage 2 Acceptance Gate Tests
# ---------------------------------------------------------------------------


def test_stage2_delocalized_casscf_oracle():
    """Stage 2 gate: in the delocalized all-electron limit, MaskedVB reproduces
    independent PySCF mcscf.CASSCF to |E_MaskedVB - E_PySCF| < 1e-8 Ha and
    ||g_orb^proj||_inf <= 1e-6 Ha across H2, LiH, HF, N2 (SZ/DZ), CO (SZ/DZ),
    and bent H2O (SZ/DZ)."""
    from pyscf import mcscf
    from phatpsy.builder import build_diatomic, build_molecule
    from phatpsy.localized_vb import MaskedVB, orthonormal_mo_guess, pyscf_mean_field
    from phatpsy.vb_driver import _build_general_vb_setup

    cases = [
        ("H2_DZ", build_diatomic("H", "H", 1.401, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr"), "DZ"),
        ("H2_DZP", build_diatomic("H", "H", 1.401, basis="DZP", spins=["up", "down"], net_spin=0, units="bohr"), "DZP"),
        ("LiH_DZ", build_diatomic("Li", "H", 3.015, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr"), "DZ"),
        ("HF_DZ", build_diatomic("H", "F", 1.7328, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr"), "DZ"),
        ("N2_SZ", build_diatomic("N", "N", 2.0744, basis="SZ", spins=["up", "down"], net_spin=0, units="bohr"), "SZ"),
        ("N2_DZ", build_diatomic("N", "N", 2.0744, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr"), "DZ"),
        ("CO_SZ", build_diatomic("C", "O", 2.132, basis="SZ", spins=["up", "down"], net_spin=0, units="bohr"), "SZ"),
        ("CO_DZ", build_diatomic("C", "O", 2.132, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr"), "DZ"),
        (
            "H2O_SZ",
            build_molecule(
                [("O", [0.0, 0.0, 0.0], "up"), ("H", [0.0, 1.43, 1.10], "down"), ("H", [0.0, -1.43, 1.10], "down")],
                basis="SZ",
                net_spin=-1,
                units="bohr",
            ),
            "SZ",
        ),
        (
            "H2O_DZ",
            build_molecule(
                [("O", [0.0, 0.0, 0.0], "up"), ("H", [0.0, 1.43, 1.10], "down"), ("H", [0.0, -1.43, 1.10], "down")],
                basis="DZ",
                net_spin=-1,
                units="bohr",
            ),
            "DZ",
        ),
    ]

    for name, deck, basis in cases:
        atoms = list(deck.geometry)
        ints = _build_sto6g_integrals(atoms, basis)
        roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
            atoms, ints, "delocalized", "all_electron", 0, 0, sto_ng_primitives=6
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x0 = model.pack(x0_orbs)
        res = model.optimize(x0, maxiter=200, gtol=1.0e-6)

        assert res.success is True, f"{name}: did not converge ({res.message})"
        assert res.stop_reason == "converged"
        assert res.grad_norm_proj <= 1.0e-6, f"{name}: ||g_proj||_inf={res.grad_norm_proj:.3e} > 1e-6"

        # Independent PySCF mcscf.CASSCF oracle on the exact same AOIntegrals tensor
        n_i = sum(1 for r in roles if r == "inactive")
        n_a = sum(1 for r in roles if r == "active")
        nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")

        def _run_pyscf_casscf(x_vec: np.ndarray) -> float:
            Xi_c, Xa_c = model.spaces(model.orbitals(x_vec))
            mc = mcscf.CASSCF(mf, n_a, nelec_act)
            mc.verbose = 0
            mc.conv_tol = 1.0e-10
            mc.conv_tol_grad = 1.0e-7
            mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_c, Xa_c, ints.S))
            return float(mc.e_tot)

        e_pyscf_x0 = _run_pyscf_casscf(x0)
        if abs(res.fun - e_pyscf_x0) >= 1.0e-8:
            # If MaskedVB escaped to a strictly lower CASSCF basin than PySCF from x0
            # (e.g. LiH DZ), confirm PySCF from the same basin reproduces res.fun < 1e-8 Ha.
            assert res.fun < e_pyscf_x0, (
                f"{name}: MaskedVB ({res.fun:.10f}) higher than PySCF ({e_pyscf_x0:.10f})"
            )
            e_pyscf_opt = _run_pyscf_casscf(res.x)
            assert abs(res.fun - e_pyscf_opt) < 1.0e-8, (
                f"{name}: |E_MaskedVB - E_PySCF(same basin)| = {abs(res.fun - e_pyscf_opt):.3e} >= 1e-8"
            )
        else:
            assert abs(res.fun - e_pyscf_x0) < 1.0e-8


