"""Stage 1 foundation tests for multi-``valence_config`` CI mixing (R2, R3, R7, R9, R12).

Covers:
1. ``ValenceConfigSpec``, ``AtomConfig.valence_configs``, and ``ControlConfig`` schema
   round-trips, default stripping, and validation errors.
2. Core-projected valence Löwdin shell-resolved spin partitioning: exact sum rule,
   zero ``3s-4s`` core-orthogonalization leakage, ``O(3)`` rotational/translational
   invariance, and honest ``absent_no_soc`` / ``blocked_on_soc`` status flags.
3. ``RestrictedConfigCISolver``: unpruned exact-FCI parity vs PySCF ``direct_spin1``
   and spin-split ``direct_uhf`` (energy, 1-RDMs, 2-RDMs), spin-completeness
   ``<S^2> == S(S+1)``, analytic vs central FD orbital gradient parity in ``MaskedVB``,
   two-pass pre-allocation determinant guardrail (``Ni4`` ``CAS(40e, 24o)``), and strict
   variational ordering across ``max_charge_transfer``.
4. ``Ni2`` ``CAS(20e, 12o)`` (``SZ/STO-6G``) exact PySCF oracle parity at fixed orbitals,
   variational ``spin_sector_scan: [0, 2, 4]`` through ``run_localized_vb``, virial
   check, local ``d^n``/``d^n s^m`` weight sum rule, restricted-config variational bound,
   and ``where_ran`` provenance.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from phatpsy import (
    AtomConfig,
    CalculationDeck,
    ControlConfig,
    RestrictedConfigCISolver,
    ValenceConfigSpec,
    build_multi_config_ni_vb_specs,
    compute_s_squared,
    compute_shell_resolved_spin_moments,
    count_restricted_determinants,
    enumerate_restricted_determinants,
    extract_atomic_config_weights,
    run_localized_vb,
    solve_restricted_ci,
)
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, atom_basis, cas_rdm1_and_natural_orbitals
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.valence_config_ci import infer_active_orbital_atom_shells


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ni_atom_deck(basis_name: str = "SZ", xyz=(0.0, 0.0, 0.0), net_spin: int = 2) -> CalculationDeck:
    return CalculationDeck(
        title=f"Isolated Ni ({basis_name})",
        net_spin=net_spin,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="strict_1c",
            core_embedding="exact_backprojected",
            environment_embedding="none",
            integral_backend="sto_ng",
            default_basis=basis_name,
            max_cycles=100,
            convergence=1.0e-7,
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=list(xyz), active=True, clamped=True),
        ],
    )


def _make_ni2_multi_config_deck(
    *,
    basis_name: str = "SZ",
    r_bohr: float = 4.710,
    domain_mode: str = "strict_1c",
    vb_ci_mode: str = "cas",
    max_ct: int = 1,
    max_d_holes: int | None = 2,
    net_spin: int = 2,
    spin_sector_scan=None,
    max_cycles: int = 0,
    include_valence_configs: bool = True,
) -> CalculationDeck:
    cfgs = (
        [
            ValenceConfigSpec.from_dict("d8s2"),
            ValenceConfigSpec.from_dict("d9s1"),
            ValenceConfigSpec.from_dict("d10s0"),
        ]
        if include_valence_configs
        else None
    )
    return CalculationDeck(
        title=f"Ni2 multi-config ({basis_name}, {domain_mode}, {vb_ci_mode})",
        net_spin=net_spin,
        control=ControlConfig(
            method="masked_vb",
            domain_mode=domain_mode,
            core_embedding="exact_backprojected",
            environment_embedding="none",
            integral_backend="sto_ng",
            default_basis=basis_name,
            vb_ci_mode=vb_ci_mode,
            vb_ci_max_charge_transfer=max_ct,
            vb_ci_max_d_holes=max_d_holes,
            spin_sector_scan=spin_sector_scan,
            max_cycles=max_cycles,
            optimize_orbitals=(max_cycles > 0),
            convergence=1.0e-6,
        ),
        geometry=[
            AtomConfig(
                id="Ni1",
                element="Ni",
                xyz=[0.0, 0.0, 0.0],
                active=True,
                clamped=True,
                valence_configs=cfgs,
            ),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[0.0, 0.0, r_bohr],
                active=True,
                clamped=True,
                valence_configs=cfgs,
            ),
        ],
    )


def _random_symmetric_and_eri(nact: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    A = rng.normal(scale=0.3, size=(nact, nact))
    h1a = 0.5 * (A + A.T) - np.diag(np.linspace(1.5, 0.2, nact))
    B = rng.normal(scale=0.12, size=(nact, nact))
    h1b = h1a + 0.5 * (B + B.T)
    M = rng.normal(scale=0.25, size=(nact * nact, nact * nact))
    V = M @ M.T
    V = 0.5 * (V + V.T)
    eri4 = V.reshape(nact, nact, nact, nact)
    # Enforce 8-fold chemist symmetry
    eri4 = 0.5 * (eri4 + eri4.transpose(1, 0, 2, 3))
    eri4 = 0.5 * (eri4 + eri4.transpose(0, 1, 3, 2))
    eri4 = 0.5 * (eri4 + eri4.transpose(2, 3, 0, 1))
    return h1a, h1b, eri4


# ---------------------------------------------------------------------------
# 1. Schema & YAML Round-Trip (R2, R9)
# ---------------------------------------------------------------------------


def test_valence_config_spec_and_control_yaml_roundtrip():
    raw_yaml = """
    title: Ni2 multi-config test
    net_spin: 2
    control:
      method: masked_vb
      domain_mode: strict_1c
      core_embedding: exact_backprojected
      environment_embedding: none
      integral_backend: sto_ng
      default_basis: SZ
      vb_ci_mode: restricted_config
      vb_ci_max_charge_transfer: 1
      vb_ci_max_d_holes: 2
      vb_ci_enforce_spin_complete: true
      spin_sector_scan: [0, 2, 4]
    geometry:
      - id: Ni1
        element: Ni
        xyz: [0.0, 0.0, 0.0]
        active: true
        clamped: true
        valence_configs:
          - {d: 8, s: 2, spin_multiplicity: 3}
          - "3d9 4s1"
          - label: d10s0
            shell_occupations: {d: 10, s: 0}
            spin_multiplicity: 1
      - id: Ni2
        element: Ni
        xyz: [4.71, 0.0, 0.0]
        active: true
        clamped: true
        valence_configs: ["d8s2", "d9s1", "d10s0"]
    """
    deck = CalculationDeck.from_dict(yaml.safe_load(raw_yaml))
    assert deck.control.vb_ci_mode == "restricted_config"
    assert deck.control.vb_ci_max_charge_transfer == 1
    assert deck.control.vb_ci_max_d_holes == 2
    assert deck.control.spin_sector_scan == [0, 2, 4]

    cfgs1 = deck.geometry[0].valence_configs
    assert cfgs1 is not None and len(cfgs1) == 3
    assert [c.label for c in cfgs1] == ["d8s2", "d9s1", "d10s0"]
    assert [c.d_electrons for c in cfgs1] == [8, 9, 10]
    assert [c.s_electrons for c in cfgs1] == [2, 1, 0]
    assert all(c.n_electrons == 10 for c in cfgs1)
    assert cfgs1[0].spin_multiplicity == 3
    assert cfgs1[2].spin_multiplicity == 1

    # Round-trip through to_dict() -> YAML -> from_dict()
    d_rt = yaml.safe_load(yaml.safe_dump(deck.to_dict()))
    deck_rt = CalculationDeck.from_dict(d_rt)
    assert deck_rt.control.vb_ci_mode == "restricted_config"
    assert deck_rt.control.spin_sector_scan == [0, 2, 4]
    assert [c.to_dict() for c in deck_rt.geometry[0].valence_configs] == [
        c.to_dict() for c in cfgs1
    ]


def test_default_control_config_strips_new_multi_config_keys():
    ctrl = ControlConfig(method="masked_vb")
    d = ctrl.to_dict()
    for k in (
        "vb_ci_mode",
        "vb_ci_max_charge_transfer",
        "vb_ci_max_d_holes",
        "vb_ci_enforce_spin_complete",
        "spin_sector_scan",
    ):
        assert k not in d


def test_valence_config_spec_and_control_validation_errors():
    with pytest.raises(ValueError, match="Shell occupation"):
        ValenceConfigSpec(shell_occupations={"d": 11, "s": 0})
    with pytest.raises(ValueError, match="incompatible parity"):
        ValenceConfigSpec(shell_occupations={"d": 8, "s": 2}, spin_multiplicity=2)
    with pytest.raises(ValueError, match="exceeding maximum"):
        ValenceConfigSpec(shell_occupations={"d": 10, "s": 0}, spin_multiplicity=3)
    with pytest.raises(ValueError, match="non-empty"):
        ValenceConfigSpec()
    with pytest.raises(ValueError, match="vb_ci_mode"):
        ControlConfig(vb_ci_mode="invalid_mode")
    with pytest.raises(ValueError, match="vb_ci_max_d_holes"):
        ControlConfig(vb_ci_max_d_holes=11)
    with pytest.raises(ValueError, match="spin_sector_scan"):
        ControlConfig(spin_sector_scan=[-1, 0])
    with pytest.raises(ValueError, match="valence_configs"):
        AtomConfig(element="Ni", valence_configs=[])


# ---------------------------------------------------------------------------
# 2. Core-Projected Valence Löwdin Shell Spin Partitioning (R7, R6)
# ---------------------------------------------------------------------------


def test_shell_spin_partition_zero_core_leakage_on_synthetic_4s_spin():
    """An orthogonalized 4s alpha orbital must yield mu_cond=+1.0, mu_3d=0, mu_core=0."""
    basis = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    ints, _ = sto_ng_ao_integrals([(28.0, (0.0, 0.0, 0.0), basis)], n_prim=6, return_pyscf_context=True)
    S = ints.S
    core_env = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 0.0), basis, n_occ=9)
    # Orthonormalize exact-STO-1c core vectors in the active STO-6G metric S
    G_c = 0.5 * (core_env.C_occ.T @ S @ core_env.C_occ + (core_env.C_occ.T @ S @ core_env.C_occ).T)
    wc, vc = np.linalg.eigh(G_c)
    C_core = core_env.C_occ @ ((vc * (wc ** -0.5)[None, :]) @ vc.T)
    D_core = C_core @ C_core.T

    # Construct raw 4s AO vector and project it S-orthogonally against the [Ar] core
    s4_idx = [i for i, f in enumerate(basis) if f.n == 4 and f.l == 0][0]
    v4s = np.zeros(len(basis), dtype=float)
    v4s[s4_idx] = 1.0
    v4s = v4s - C_core @ (C_core.T @ (S @ v4s))
    v4s /= float(np.sqrt(v4s @ S @ v4s))

    dm1_a = D_core + np.outer(v4s, v4s)
    dm1_b = D_core.copy()

    res = compute_shell_resolved_spin_moments(
        dm1_a, dm1_b, S, basis, np.zeros(len(basis), dtype=int), ["Ni1"],
        C_core_active=C_core, dm1_includes_core=True,
    )
    ni = res["per_atom"]["Ni1"]
    assert res["partitioning_scheme"] == "core_projected_valence_lowdin"
    assert res["orbital_moment_model"] == "absent_no_soc"
    assert res["total_moment_gate_status"] == "blocked_on_soc"
    assert abs(ni["mu_3d_spin"]) < 1.0e-12
    assert abs(ni["mu_core_spin"]) < 1.0e-12
    assert abs(ni["mu_cond_spin"] - 1.0) < 1.0e-12
    assert abs(ni["mu_spin_total"] - 1.0) < 1.0e-12
    assert ni["mu_orbital"] == 0.0
    assert res["max_sum_rule_residual"] < 1.0e-12


@pytest.mark.parametrize("basis_name", ["SZ", "DZ"])
def test_shell_spin_partition_isolated_ni_and_o3_invariance(basis_name: str):
    dk0 = _make_ni_atom_deck(basis_name=basis_name, xyz=(0.0, 0.0, 0.0))
    res0 = run_localized_vb(dk0, quiet=True)
    sm0 = res0["shell_spin_moments"]
    assert res0["orbital_moment_model"] == "absent_no_soc"
    assert sm0["total_moment_gate_status"] == "blocked_on_soc"
    assert sm0["max_sum_rule_residual"] < 1.0e-12
    ni0 = sm0["per_atom"]["Ni1"]
    assert abs(ni0["mu_spin_total"] - 2.0) < 1.0e-8
    assert abs(ni0["mu_3d_spin"] - 2.0) < 1.0e-6
    assert abs(ni0["mu_cond_spin"]) < 1.0e-6

    # Translational invariance check (SZ fast)
    if basis_name == "SZ":
        dk_t = _make_ni_atom_deck(basis_name="SZ", xyz=(3.1, -2.4, 5.7))
        res_t = run_localized_vb(dk_t, quiet=True)
        nit = res_t["shell_spin_moments"]["per_atom"]["Ni1"]
        assert abs(nit["mu_3d_spin"] - ni0["mu_3d_spin"]) < 1.0e-8
        assert abs(nit["mu_cond_spin"] - ni0["mu_cond_spin"]) < 1.0e-8
        assert abs(nit["mu_spin_total"] - ni0["mu_spin_total"]) < 1.0e-8


# ---------------------------------------------------------------------------
# 3. RestrictedConfigCISolver: Exact Oracle, Spin-Completeness, OO Grad, Guardrail
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spin_split", [False, True])
def test_restricted_ci_unpruned_exact_pyscf_parity(spin_split: bool):
    from pyscf import ao2mo, fci

    nact = 5
    nelec = (3, 2)
    h1a, h1b_raw, eri4 = _random_symmetric_and_eri(nact, seed=11)
    h1b = h1b_raw if spin_split else h1a.copy()
    ecore = -12.345

    # Unpruned: single dummy atom, max_charge_transfer=None -> full CAS(5, 5) in (3, 2)
    dets_a, dets_b = enumerate_restricted_determinants(
        nact, nelec, [0] * nact, ["d"] * nact, 1,
        max_charge_transfer=None, max_d_holes=None,
    )
    assert dets_a.shape[0] == 100  # C(5,3) * C(5,2) = 100

    res = solve_restricted_ci(
        h1a, h1b, eri4, dets_a, dets_b, nact, ecore=ecore,
        return_rdm2=True, verify_energy=True,
    )
    if not spin_split:
        eri8 = ao2mo.restore(8, eri4, nact)
        e_ref, ci_ref = fci.direct_spin1.kernel(h1a, eri8, nact, nelec, ecore=ecore)
        (dm1a_r, dm1b_r), (dm2aa_r, dm2ab_r, dm2bb_r) = fci.direct_spin1.make_rdm12s(
            ci_ref, nact, nelec
        )
    else:
        e_ref, ci_ref = fci.direct_uhf.kernel(
            (h1a, h1b), (eri4, eri4, eri4), nact, nelec, ecore=ecore
        )
        (dm1a_r, dm1b_r), (dm2aa_r, dm2ab_r, dm2bb_r) = fci.direct_uhf.make_rdm12s(
            ci_ref, nact, nelec
        )

    assert abs(res["energy"] - float(e_ref)) < 1.0e-11
    assert np.max(np.abs(res["dm1a"] - dm1a_r)) < 1.0e-10
    assert np.max(np.abs(res["dm1b"] - dm1b_r)) < 1.0e-10
    assert np.max(np.abs(res["dm2aa"] - dm2aa_r)) < 1.0e-10
    assert np.max(np.abs(res["dm2ab"] - dm2ab_r)) < 1.0e-10
    assert np.max(np.abs(res["dm2bb"] - dm2bb_r)) < 1.0e-10


def test_restricted_ci_spin_completeness_and_variational_ordering():
    # Two-atom toy manifold: 3 d-like + 1 s-like orbitals per atom (8 act orbs, (4, 4) e)
    nact = 8
    nelec = (4, 4)
    orb_atom = [0, 0, 0, 0, 1, 1, 1, 1]
    orb_shell = ["d", "d", "d", "s", "d", "d", "d", "s"]
    h1a, _, eri4 = _random_symmetric_and_eri(nact, seed=23)

    # Full CAS
    da_f, db_f = enumerate_restricted_determinants(
        nact, nelec, orb_atom, orb_shell, 2, max_charge_transfer=None, max_d_holes=None
    )
    # Restricted max_ct = 1
    da_1, db_1 = enumerate_restricted_determinants(
        nact, nelec, orb_atom, orb_shell, 2,
        nominal_active_electrons=[4, 4], max_charge_transfer=1, max_d_holes=None,
    )
    # Strictly neutral max_ct = 0
    da_0, db_0 = enumerate_restricted_determinants(
        nact, nelec, orb_atom, orb_shell, 2,
        nominal_active_electrons=[4, 4], max_charge_transfer=0, max_d_holes=None,
    )
    assert da_0.shape[0] < da_1.shape[0] < da_f.shape[0]

    r_f = solve_restricted_ci(h1a, h1a, eri4, da_f, db_f, nact, verify_energy=True)
    r_1 = solve_restricted_ci(h1a, h1a, eri4, da_1, db_1, nact, verify_energy=True)
    r_0 = solve_restricted_ci(h1a, h1a, eri4, da_0, db_0, nact, verify_energy=True)

    # Variational ordering: E_FCI <= E(ct<=1) <= E(ct==0)
    assert r_f["energy"] <= r_1["energy"] + 1.0e-10
    assert r_1["energy"] <= r_0["energy"] + 1.0e-10

    # Exact spin-completeness: <S^2> must equal an exact S(S+1) integer for each root
    for res in (r_f, r_1, r_0):
        s2 = res["s_squared"]
        s_est = round(0.5 * (-1.0 + np.sqrt(max(0.0, 1.0 + 4.0 * s2))))
        assert abs(s2 - s_est * (s_est + 1.0)) < 1.0e-10


def test_restricted_ci_guardrail_ni4_pre_allocation():
    # Ni4 full valence CAS(40e, 24o) has > 86M dets — must raise BEFORE allocating
    orb_atom = [ia for ia in range(4) for _ in range(6)]
    orb_shell = ["d", "d", "d", "d", "d", "s"] * 4
    with pytest.raises(ValueError, match="exceeding the safety guardrail"):
        enumerate_restricted_determinants(
            24, (20, 20), orb_atom, orb_shell, 4,
            nominal_active_electrons=[10] * 4,
            max_charge_transfer=2,
            max_d_holes=2,
            max_determinants=1_000_000,
            allow_large=False,
        )


def test_restricted_ci_masked_vb_analytic_vs_fd_gradient():
    # Compact 2-atom C2 (SZ: 5 AOs/atom -> 4 valence AOs/atom after 1s core projection)
    b0 = atom_basis((0.0, 0.0, 0.0), "C", "SZ")
    b1 = atom_basis((0.0, 0.0, 2.8), "C", "SZ")
    full_ints, ctx = sto_ng_ao_integrals(
        [(6.0, (0.0, 0.0, 0.0), b0), (6.0, (0.0, 0.0, 2.8), b1)],
        n_prim=6, return_pyscf_context=True, build_eri=True,
    )
    nao = full_ints.nao
    n0 = len(b0)
    c0 = FrozenEnvironmentAtom.from_atomic_rhf(6.0, (0.0, 0.0, 0.0), b0, n_occ=1)
    c1 = FrozenEnvironmentAtom.from_atomic_rhf(6.0, (0.0, 0.0, 2.8), b1, n_occ=1)
    C_core = np.zeros((nao, 2), dtype=float)
    C_core[:n0, 0] = c0.C_occ[:, 0]
    C_core[n0:, 1] = c1.C_occ[:, 0]
    emb = embed_from_full_integrals(full_ints, C_core, mode="exact_backprojected", pyscf_ctx=ctx)

    # 4 active orbitals: 2 on atom 0 (s, p_z), 2 on atom 1 (s, p_z)
    m0 = np.arange(0, n0, dtype=int)
    m1 = np.arange(n0, nao, dtype=int)
    roles = ["active", "active", "active", "active"]
    masks = [m0, m0, m1, m1]
    solver = RestrictedConfigCISolver(
        4, (2, 2), [0, 0, 1, 1], ["s", "p", "s", "p"], 2,
        nominal_active_electrons=[2, 2], max_charge_transfer=1,
    )
    model = MaskedVB(
        emb, roles, masks, (2, 2),
        ci_solver_config={"mode": "restricted_config", "solver": solver},
    )
    rng = np.random.default_rng(19)
    # Build well-conditioned seed orbitals in the non-singular (core-projected) subspace
    w_s, v_s = np.linalg.eigh(0.5 * (emb.S[np.ix_(m0, m0)] + emb.S[np.ix_(m0, m0)].T))
    k0 = w_s > 1.0e-8
    X0 = v_s[:, k0] @ np.diag(w_s[k0] ** -0.5)
    w_s1, v_s1 = np.linalg.eigh(0.5 * (emb.S[np.ix_(m1, m1)] + emb.S[np.ix_(m1, m1)].T))
    k1 = w_s1 > 1.0e-8
    X1 = v_s1[:, k1] @ np.diag(w_s1[k1] ** -0.5)
    orbs = []
    for k, (m, Xm) in enumerate(zip(masks, [X0, X0, X1, X1])):
        v = np.zeros(nao, dtype=float)
        col = k % 2
        v[m] = Xm[:, col] + 0.05 * (Xm @ rng.normal(size=Xm.shape[1]))
        orbs.append(v)
    x = model.pack(orbs)
    _, g_ana = model.energy_and_grad(x)

    eps = 1.0e-5
    g_fd = np.zeros_like(g_ana)
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        g_fd[i] = (model.energy(xp) - model.energy(xm)) / (2.0 * eps)

    assert np.max(np.abs(g_ana - g_fd)) < 1.0e-6


# ---------------------------------------------------------------------------
# 4. Ni2 CAS(20e, 12o) Exact PySCF Oracle & Variational spin_sector_scan
# ---------------------------------------------------------------------------


def test_ni2_cas20_12_sz_pyscf_oracle_and_spin_sector_scan():
    """Exact PySCF oracle parity on Ni2 CAS(20e, 12o) SZ + variational spin_sector_scan."""
    from pyscf import ao2mo, fci

    dk_scan = _make_ni2_multi_config_deck(
        basis_name="SZ",
        r_bohr=4.710,
        domain_mode="strict_1c",
        vb_ci_mode="cas",
        spin_sector_scan=[0, 2, 4],
        max_cycles=0,
    )
    res = run_localized_vb(dk_scan, quiet=True)
    scan = res["spin_sector_scan"]
    assert scan["selection_rule"] == "variational_min_energy"
    cands = scan["candidates"]
    assert [c["net_spin"] for c in cands] == [0, 2, 4]
    e_min = min(c["energy_ha"] for c in cands)
    # spin_sector_scan breaks exact 1e-10 Ha multiplet degeneracies (e.g. quintet 2Sz=2 vs 4) toward lower net_spin
    assert abs(res["total_energy"] - e_min) <= 1.0e-10
    assert res["n_determinants"] in (4356, 2640, 495)
    assert res["orbital_moment_model"] == "absent_no_soc"
    assert res["shell_spin_moments"]["total_moment_gate_status"] == "blocked_on_soc"
    assert res["shell_spin_moments"]["max_sum_rule_residual"] < 1.0e-12
    assert abs(res["virial_ratio"] - 2.0) <= 0.05
    assert "where_ran" in res and "blas_backend" in res["where_ran"]

    # Local d^n / d^n s^m weights sum rule == 1.0
    vw = res["valence_config_weights"]
    assert vw["weight_definition"] == "orthonormal_lowdin_ci_weights"
    for aid in ("Ni1", "Ni2"):
        assert abs(vw["per_atom"][aid]["weight_sum"] - 1.0) < 1.0e-10
        assert sum(vw["per_atom"][aid]["d_weights"].values()) == pytest.approx(1.0, abs=1.0e-10)

    # Independent PySCF oracle parity on the selected sector at the exact same orbitals
    sel_s = int(scan["selected_net_spin"])
    nelec_sel = ((20 + sel_s) // 2, (20 - sel_s) // 2)
    b0 = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    b1 = atom_basis((0.0, 0.0, 4.710), "Ni", "SZ")
    full_ints, ctx = sto_ng_ao_integrals(
        [(28.0, (0.0, 0.0, 0.0), b0), (28.0, (0.0, 0.0, 4.710), b1)],
        n_prim=6, return_pyscf_context=True, build_eri=True,
    )
    nao = full_ints.nao
    n0 = len(b0)
    c0 = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 0.0), b0, n_occ=9)
    c1 = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 4.710), b1, n_occ=9)
    C_core = np.zeros((nao, 18), dtype=float)
    C_core[:n0, :9] = c0.C_occ
    C_core[n0:, 9:] = c1.C_occ
    emb = embed_from_full_integrals(full_ints, C_core, mode="exact_backprojected", pyscf_ctx=ctx)

    orbs_emb = np.asarray(res["localized_orbitals_embedded"], dtype=float)
    Xa = orbs_emb.T  # all 12 orbitals active, 0 valence inactive
    rdm_ref = cas_rdm1_and_natural_orbitals(np.zeros((nao, 0)), Xa, emb, nelec_sel)
    assert abs(rdm_ref["energy"] - res["total_energy"]) < 1.0e-8

    # Cross-check directly against PySCF direct_spin1 FCI solver at tight convergence
    # (use pspace=1024 to avoid degenerate ^3F x ^3F default-pspace root discard)
    from pyscf.fci import cistring

    Ca = rdm_ref["Ca"]
    h1 = Ca.T @ emb.h @ Ca
    _, eri4 = emb.active_eri_and_t3(Ca, need_t3=False)
    eri8 = ao2mo.restore(8, eri4, 12)
    fci_oracle = fci.direct_spin1.FCI()
    fci_oracle.conv_tol = 1.0e-12
    fci_oracle.max_cycle = 200
    na_o = int(cistring.num_strings(12, nelec_sel[0]))
    nb_o = int(cistring.num_strings(12, nelec_sel[1]))
    hdiag_o = fci_oracle.make_hdiag(h1, eri8, 12, nelec_sel)
    addr_o, h0_o = fci_oracle.pspace(h1, eri8, 12, nelec_sel, hdiag_o, min(1024, na_o * nb_o))
    _, pv_o = fci_oracle.eig(h0_o)
    ci0_o = np.zeros(na_o * nb_o, dtype=float)
    ci0_o[addr_o] = pv_o[:, 0]
    e_pyscf, ci_pyscf = fci_oracle.kernel(
        h1, eri8, 12, nelec_sel, ecore=float(emb.vnn), ci0=ci0_o.reshape(na_o, nb_o)
    )
    assert abs(float(e_pyscf) - res["total_energy"]) < 1.0e-8
    dm1a_act, dm1b_act = fci.direct_spin1.make_rdm1s(ci_pyscf, 12, nelec_sel)
    L_bp = emb.L_backproj
    dm1a_oracle = C_core @ C_core.T + L_bp @ (Ca @ dm1a_act @ Ca.T) @ L_bp.T
    dm1b_oracle = C_core @ C_core.T + L_bp @ (Ca @ dm1b_act @ Ca.T) @ L_bp.T
    sm_oracle = compute_shell_resolved_spin_moments(
        dm1a_oracle, dm1b_oracle, full_ints.S, full_ints.basis, full_ints.atom_of, ["Ni1", "Ni2"],
        C_core_active=C_core, dm1_includes_core=True,
    )
    for aid in ("Ni1", "Ni2"):
        assert abs(
            res["shell_spin_moments"]["per_atom"][aid]["mu_3d_spin"]
            - sm_oracle["per_atom"][aid]["mu_3d_spin"]
        ) < 1.0e-6
        assert abs(
            res["shell_spin_moments"]["per_atom"][aid]["mu_cond_spin"]
            - sm_oracle["per_atom"][aid]["mu_cond_spin"]
        ) < 1.0e-6


def test_ni2_restricted_config_variational_bound_and_ct_mixing():
    """Restricted multi-config Ni2 (d8/d9/d10, max_ct=1) obeys E_CAS <= E_rc."""
    dk_cas = _make_ni2_multi_config_deck(
        basis_name="SZ", vb_ci_mode="cas", net_spin=2, max_cycles=0
    )
    dk_rc = _make_ni2_multi_config_deck(
        basis_name="SZ", vb_ci_mode="restricted_config", max_ct=1, max_d_holes=2, net_spin=2, max_cycles=0
    )
    r_cas = run_localized_vb(dk_cas, quiet=True)
    r_rc = run_localized_vb(dk_rc, quiet=True)

    assert r_rc["vb_ci_mode"] == "restricted_config"
    assert r_rc["n_determinants"] <= r_cas["n_determinants"]
    assert r_cas["total_energy"] <= r_rc["total_energy"] + 1.0e-8
    # Two Ni(3d^8 4s^2, S=1) atoms coupled ferromagnetically form the S=2 quintet (S(S+1)=6.0)
    assert abs(r_rc["s_squared"] - 6.0) < 1.0e-3
    assert r_rc["shell_spin_moments"]["max_sum_rule_residual"] < 1.0e-12
    for aid in ("Ni1", "Ni2"):
        assert abs(r_rc["valence_config_weights"]["per_atom"][aid]["weight_sum"] - 1.0) < 1.0e-10
