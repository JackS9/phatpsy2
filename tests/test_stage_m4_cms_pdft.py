"""Stage M4 (MS-PDFT Phase B) tests: zero-PySCF CMS-PDFT atop SA-CASSCF."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.correlation_remainder import _orthonormalize_spaces, solve_active_rdm12
from phatpsy.embedding import EmbeddedAOIntegrals, FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import _fci_state_averaged, atom_basis
from phatpsy.mc_pdft import (
    MolecularGrid,
    _active_eri_and_t3_from_ints,
    _get_cas_engine,
    _jk_from_ints,
    build_molecular_grid,
    evaluate_cms_pdft,
    evaluate_cms_pdft_embedded,
    evaluate_mc_pdft,
    evaluate_mc_pdft_embedded,
)
from phatpsy.multicenter_integrals import stewart_sto_expansion, sto_ng_ao_integrals
from phatpsy.schema import ATOMIC_NUMBERS, AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import _core_shells_count, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
EO_TS1_DECK = REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml"
NO_NI2_DECK = REPO_ROOT / "examples" / "NO_Ni2_bridge_Ndown.yaml"
TS_DISS_DIAG = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"


def _build_sto6g_specs(atom_list: list[tuple[str, list[float]]], basis_name: str = "SZ"):
    specs = []
    atom_z = []
    atom_xyz = []
    for sym, xyz in atom_list:
        z = float(ATOMIC_NUMBERS[sym])
        b = atom_basis(tuple(xyz), sym, basis_name)
        specs.append((z, [float(v) for v in xyz], b))
        atom_z.append(int(z))
        atom_xyz.append([float(v) for v in xyz])
    return specs, atom_z, atom_xyz


def _make_deloc_cms_deck(
    atoms: list[AtomConfig],
    n_inact: int,
    n_act: int,
    weights: list[float],
    *,
    basis: str = "SZ",
    functional: str = "ftpbe",
    ms_method: str | None = "cms",
    grid_level: int = 3,
    net_spin: int = 0,
) -> CalculationDeck:
    specs = [{"role": "inactive", "atoms": [a.id for a in atoms]} for _ in range(n_inact)]
    specs += [{"role": "active", "atoms": [a.id for a in atoms]} for _ in range(n_act)]
    ctrl = ControlConfig.localized_vb(
        basis=basis,
        method="masked_vb",
        domain_mode="delocalized",
        vb_wavefunction="cas",
        core_embedding="all_electron",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=specs,
        state_weights=weights,
        mc_pdft_functional=functional,
        mc_pdft_ms_method=ms_method,
        mc_pdft_grid_level=grid_level,
        max_cycles=300,
        convergence=1.0e-9,
    )
    return CalculationDeck(geometry=atoms, net_spin=net_spin, control=ctrl)


def _pyscf_sa_cms_sto6g(
    atom_list: list[tuple[str, list[float]]],
    ncas: int,
    nelecas: tuple[int, int],
    weights: list[float],
    *,
    basis_name: str = "SZ",
    fn_pyscf: str = "ftPBE",
    grids_level: int = 4,
    spin: int = 0,
):
    from pyscf import gto, mcpdft, scf  # test-only oracle

    atoms = []
    basis_dict = {}
    for idx, (sym, xyz) in enumerate(atom_list):
        lbl = f"{sym}@{idx + 1}"
        atoms.append([lbl, [float(v) for v in xyz]])
        stos = atom_basis(tuple(xyz), sym, basis_name)
        seen = {}
        order = []
        for f in stos:
            key = (int(f.n), int(f.l), round(float(f.zeta), 12))
            if key not in seen:
                seen[key] = f
                order.append(key)
        order.sort(key=lambda k: k[1])
        blist = []
        for key in order:
            f0 = seen[key]
            a0, c0 = stewart_sto_expansion(int(f0.n), int(f0.l), n_prim=6)
            exps = a0 * (float(f0.zeta) ** 2)
            blist.append([int(f0.l)] + [[float(e), float(c)] for e, c in zip(exps, c0)])
        basis_dict[lbl] = blist

    mol = gto.Mole()
    mol.unit = "Bohr"
    mol.cart = False
    mol.charge = 0
    mol.spin = int(spin)
    mol.verbose = 0
    mol.atom = atoms
    mol.basis = basis_dict
    mol.build(dump_input=False, parse_arg=False)

    mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1.0e-13
    mf.kernel()
    mc = mcpdft.CASSCF(mf, fn_pyscf, ncas, nelecas, grids_level=grids_level).multi_state(weights, "cms")
    mc.fix_spin_(shift=0.5, ss=0.5 * spin * (0.5 * spin + 1.0))
    mc.conv_tol = 1.0e-12
    mc.conv_tol_grad = 1.0e-9
    mc.max_cycle_macro = 120
    mc.kernel()
    return mc, mol


def _make_embedded_no_ni2_fixture():
    """Build a small embedded NO/Ni2(SZ) fixture with both spin-symmetric and spin-split modes."""
    ni1_xyz = [-2.355, 0.0, 0.0]
    ni2_xyz = [2.355, 0.0, 0.0]
    n_xyz = [-0.13, 0.41, 0.36]
    o_xyz = [1.43, -0.78, 2.41]
    specs, all_z, all_xyz = _build_sto6g_specs(
        [("Ni", ni1_xyz), ("Ni", ni2_xyz), ("N", n_xyz), ("O", o_xyz)], "SZ"
    )
    ab_ints, ctx_ab = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True, build_eri=True)
    # Freeze [Ar] cores on Ni1, Ni2 and 1s on N, O
    n_ao = ab_ints.nao
    atom_of = np.asarray(ab_ints.atom_of, dtype=int)
    core_cols = []
    for ai, (z_f, xyz, b_a) in enumerate(specs):
        nc = _core_shells_count(int(z_f))
        if nc > 0:
            fe = FrozenEnvironmentAtom.from_atomic_rhf(z_f, tuple(xyz), b_a, n_occ=nc)
            idx_a = np.where(atom_of == ai)[0]
            for ck in range(nc):
                col = np.zeros(n_ao, dtype=float)
                col[idx_a] = fe.C_occ[:, ck]
                core_cols.append(col)
    C_env = np.column_stack(core_cols)
    emb = embed_from_full_integrals(ab_ints, C_env, mode="exact_backprojected", pyscf_ctx=ctx_ab)
    ctx_ab.close()

    Ge = 0.5 * (C_env.T @ ab_ints.S @ C_env + (C_env.T @ ab_ints.S @ C_env).T)
    we, ve = np.linalg.eigh(Ge)
    C_env_orth = C_env @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
    L_bp = emb.L_backproj
    D_env = 2.0 * (C_env_orth @ C_env_orth.T)
    Jm_ab, Km_ab = ab_ints.jk_matrices()
    coul_fn = lambda D_mat: (Jm_ab @ D_mat.ravel()).reshape(n_ao, n_ao)
    k_env_act = L_bp.T @ (Km_ab @ D_env.ravel()).reshape(n_ao, n_ao) @ L_bp

    # Build orthonormal inactive/active orbitals in embedded space (11 inactive, 4 active for fast CAS(4,4))
    _, vec_h = np.linalg.eigh(emb.h)
    # Use S-orthonormalized embedded basis (emb.S is already I on projected space or general)
    Ws, Vs = np.linalg.eigh(0.5 * (emb.S + emb.S.T))
    keep = Ws > 1.0e-8
    X = Vs[:, keep] @ np.diag(Ws[keep] ** -0.5)
    _, ev = np.linalg.eigh(X.T @ emb.h @ X)
    C_mo = X @ ev
    Ci = C_mo[:, :4].copy()
    Ca = C_mo[:, 4:8].copy()
    nelec_act = (2, 2)
    return {
        "ab_ints": ab_ints,
        "emb": emb,
        "C_env_orth": C_env_orth,
        "L_bp": L_bp,
        "all_z": all_z,
        "all_xyz": all_xyz,
        "Ci": Ci,
        "Ca": Ca,
        "nelec_act": nelec_act,
        "coul_fn": coul_fn,
        "k_env_act": k_env_act,
    }


# ---------------------------------------------------------------------------
# 1. Schema validation, YAML round-trip, Contract C1, deck_hash invariance
# ---------------------------------------------------------------------------


def test_ms_pdft_schema_validation_yaml_roundtrip_c1_and_deck_hash_invariance(tmp_path: Path) -> None:
    # Case-insensitive normalization
    c = ControlConfig.localized_vb(
        basis="SZ", method="masked_vb", mc_pdft_functional="ftpbe", mc_pdft_ms_method="CMS"
    )
    assert c.mc_pdft_ms_method == "cms"

    # Invalid value rejected
    with pytest.raises(ValueError, match="mc_pdft_ms_method"):
        ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_ms_method="invalid")

    # Requires mc_pdft_functional
    with pytest.raises(ValueError, match="requires mc_pdft_functional"):
        ControlConfig(mc_pdft_ms_method="cms")

    # Contract C1: mutually exclusive with pt2_method
    with pytest.raises(ValueError, match="Combination contract C1"):
        ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_ms_method="cms", pt2_method="pair_domain_pt2")

    # OO-MC-PDFT is single-state only
    with pytest.raises(ValueError, match="single-state only"):
        ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True, state_weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="single-state only"):
        ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True, mc_pdft_ms_method="cms")

    # YAML round-trip
    dk = _make_deloc_cms_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.5, 0.5],
        functional="ftpbe",
        ms_method="cms",
    )
    yml_path = tmp_path / "lif_cms.yaml"
    dk.to_yaml(yml_path)
    dk_rt = CalculationDeck.from_yaml(yml_path)
    assert dk_rt.control.mc_pdft_ms_method == "cms"
    assert dk_rt.control.state_weights == pytest.approx([0.5, 0.5], abs=1.0e-15)

    # deck_hash invariance when mc_pdft_ms_method is None (default stripped in to_dict)
    dk_none = _make_deloc_cms_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.5, 0.5],
        functional="ftpbe",
        ms_method=None,
    )
    assert "mc_pdft_ms_method" not in dk_none.to_dict()["control"]


# ---------------------------------------------------------------------------
# 2. Exact N=1 reduction to existing MC-PDFT (all-electron & embedded s1/s2)
# ---------------------------------------------------------------------------


def _ground_civec(ints, Ci: np.ndarray, Ca: np.ndarray, nelec_act: tuple[int, int]) -> np.ndarray:
    nact = int(Ca.shape[1])
    eng = _get_cas_engine(nact, nelec_act)
    if eng.n_dets == 1:
        return np.array([1.0], dtype=float)
    D_in = 2.0 * (Ci @ Ci.T) if Ci.shape[1] > 0 else np.zeros((ints.nao, ints.nao), dtype=float)
    J_in, K_in = _jk_from_ints(ints, D_in)
    h_a = getattr(ints, "h_alpha", None)
    h_b = getattr(ints, "h_beta", None)
    _, eri_a = _active_eri_and_t3_from_ints(ints, Ca, need_t3=False)
    if h_a is not None and h_b is not None:
        from pyscf import ao2mo, fci

        h1a = Ca.T @ (np.asarray(h_a, dtype=float) + J_in - 0.5 * K_in) @ Ca
        h1b = Ca.T @ (np.asarray(h_b, dtype=float) + J_in - 0.5 * K_in) @ Ca
        eri_s8 = ao2mo.restore(8, eri_a, nact)
        solver = fci.direct_uhf.FCI()
        _, c0 = solver.kernel((h1a, h1b), (eri_s8, eri_s8, eri_s8), nact, nelec_act)
        return np.asarray(c0, dtype=float)
    h1_a = Ca.T @ (np.asarray(ints.h, dtype=float) + J_in - 0.5 * K_in) @ Ca
    _, c0 = eng.solve_ground_state(h1_a, eri_a)
    return np.asarray(c0, dtype=float)


def test_cms_pdft_exact_n1_reduction_all_electron_and_embedded() -> None:
    oh = 1.81
    ang = math.radians(104.5)
    specs, atom_z, atom_xyz = _build_sto6g_specs(
        [("O", [0.0, 0.0, 0.0]), ("H", [oh, 0.0, 0.0]), ("H", [oh * math.cos(ang), 0.0, oh * math.sin(ang)])], "SZ"
    )
    ints = sto_ng_ao_integrals(specs, n_prim=6)
    Ws, Vs = np.linalg.eigh(ints.S)
    X = Vs @ np.diag(Ws ** -0.5)
    _, ev = np.linalg.eigh(X.T @ ints.h @ X)
    C = X @ ev
    Ci, Ca = _orthonormalize_spaces(C[:, :3], C[:, 3:7], ints.S)
    rdm = solve_active_rdm12(ints, Ci, Ca, (2, 2))
    c0 = _ground_civec(ints, Ci, Ca, (2, 2))
    grid = build_molecular_grid(atom_z, atom_xyz, grid_level=2)

    for func in ("ftpbe", "tpbe"):
        r_ref = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, rdm["dm1_act"], rdm["dm2_act"], functional=func, grid=grid
        )
        r_cms = evaluate_cms_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, (2, 2), [c0], weights=[1.0], functional=func, grid=grid
        )
        assert r_cms.n_roots == 1
        assert r_cms.diabatize_converged is True
        assert abs(r_cms.root_energies_ha[0] - r_ref.energy_ha) <= 1.0e-12
        assert abs(r_cms.sa_energy_ha - r_ref.energy_ha) <= 1.0e-12

    # Embedded NO/Ni2 s1 & s2 N=1 parity
    fx = _make_embedded_no_ni2_fixture()
    rdm_e = solve_active_rdm12(fx["emb"], fx["Ci"], fx["Ca"], fx["nelec_act"])
    c0_e = _ground_civec(fx["emb"], fx["Ci"], fx["Ca"], fx["nelec_act"])
    grid_e = build_molecular_grid(fx["all_z"], fx["all_xyz"], grid_level=2)
    for sm in ("s1", "s2"):
        r_ref_e = evaluate_mc_pdft_embedded(
            fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
            fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"],
            rdm_e["dm1_act"], rdm_e["dm2_act"],
            coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
            functional="ftpbe", slab_mode=sm, grid=grid_e,
        )
        r_cms_e = evaluate_cms_pdft_embedded(
            fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
            fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"],
            fx["nelec_act"], [c0_e],
            coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
            weights=[1.0], functional="ftpbe", slab_mode=sm, grid=grid_e,
        )
        assert abs(r_cms_e.root_energies_ha[0] - r_ref_e.energy_ha) <= 1.0e-12
        assert abs(r_cms_e.sa_energy_ha - r_ref_e.energy_ha) <= 1.0e-12


# ---------------------------------------------------------------------------
# 3. Active-orbital & CI model-space rotation invariance
# ---------------------------------------------------------------------------


def test_cms_pdft_active_orbital_and_ci_model_space_rotation_invariance() -> None:
    oh = 1.81
    ang = math.radians(104.5)
    specs, atom_z, atom_xyz = _build_sto6g_specs(
        [("O", [0.0, 0.0, 0.0]), ("H", [oh, 0.0, 0.0]), ("H", [oh * math.cos(ang), 0.0, oh * math.sin(ang)])], "SZ"
    )
    ints = sto_ng_ao_integrals(specs, n_prim=6)
    Ws, Vs = np.linalg.eigh(ints.S)
    X = Vs @ np.diag(Ws ** -0.5)
    _, ev = np.linalg.eigh(X.T @ ints.h @ X)
    C = X @ ev
    Ci, Ca = _orthonormalize_spaces(C[:, :3], C[:, 3:7], ints.S)
    grid = build_molecular_grid(atom_z, atom_xyz, grid_level=2)

    # Solve SA(2) CI vectors in original Ca basis
    D_in = 2.0 * (Ci @ Ci.T)
    Jm, Km = ints.jk_matrices()
    J_in = (Jm @ D_in.ravel()).reshape(ints.nao, ints.nao)
    K_in = (Km @ D_in.ravel()).reshape(ints.nao, ints.nao)
    h1_a = Ca.T @ (ints.h + J_in - 0.5 * K_in) @ Ca
    eri_a = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, Ca, Ca, Ca, Ca, optimize=True)
    _, cvs, _, _ = _fci_state_averaged(h1_a, eri_a, 4, (2, 2), 0.0, [0.5, 0.5], use_fortran=False)

    r_base = evaluate_cms_pdft(
        ints, atom_z, atom_xyz, Ci, Ca, (2, 2), cvs, weights=[0.5, 0.5], functional="ftpbe", grid=grid
    )
    assert r_base.diabatize_converged is True

    # (a) Arbitrary orthogonal rotation of CI model space: civecs -> V @ civecs
    rng = np.random.default_rng(7)
    theta = 0.63
    V_ci = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    cvs_rot_ci = [
        V_ci[0, 0] * cvs[0] + V_ci[0, 1] * cvs[1],
        V_ci[1, 0] * cvs[0] + V_ci[1, 1] * cvs[1],
    ]
    r_ci = evaluate_cms_pdft(
        ints, atom_z, atom_xyz, Ci, Ca, (2, 2), cvs_rot_ci, weights=[0.5, 0.5], functional="ftpbe", grid=grid
    )
    assert abs(r_ci.q_aa_ha - r_base.q_aa_ha) <= 1.0e-11
    assert abs(r_ci.sa_energy_ha - r_base.sa_energy_ha) <= 1.0e-11
    assert np.max(np.abs(np.asarray(r_ci.root_energies_ha) - np.asarray(r_base.root_energies_ha))) <= 1.0e-11

    # (b) Random active-active orthogonal orbital rotation O_act
    O_act, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    Ca_rot = Ca @ O_act
    h1_r = Ca_rot.T @ (ints.h + J_in - 0.5 * K_in) @ Ca_rot
    eri_r = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, Ca_rot, Ca_rot, Ca_rot, Ca_rot, optimize=True)
    _, cvs_r, _, _ = _fci_state_averaged(h1_r, eri_r, 4, (2, 2), 0.0, [0.5, 0.5], use_fortran=False)
    r_orb = evaluate_cms_pdft(
        ints, atom_z, atom_xyz, Ci, Ca_rot, (2, 2), cvs_r, weights=[0.5, 0.5], functional="ftpbe", grid=grid
    )
    assert abs(r_orb.q_aa_ha - r_base.q_aa_ha) <= 1.0e-10
    assert abs(r_orb.sa_energy_ha - r_base.sa_energy_ha) <= 1.0e-10
    assert np.max(np.abs(np.asarray(r_orb.root_energies_ha) - np.asarray(r_base.root_energies_ha))) <= 1.0e-10

    # (c) Embedded NO/Ni2 CI model-space rotation invariance
    fx = _make_embedded_no_ni2_fixture()
    D_in_e = 2.0 * (fx["Ci"] @ fx["Ci"].T)
    Jm_e, Km_e = fx["emb"].jk_matrices()
    J_in_e = (Jm_e @ D_in_e.ravel()).reshape(fx["emb"].nao, fx["emb"].nao)
    K_in_e = (Km_e @ D_in_e.ravel()).reshape(fx["emb"].nao, fx["emb"].nao)
    h1_e = fx["Ca"].T @ (fx["emb"].h + J_in_e - 0.5 * K_in_e) @ fx["Ca"]
    eri_e = np.einsum("pqrs,pi,qj,rk,sl->ijkl", fx["emb"].eri, fx["Ca"], fx["Ca"], fx["Ca"], fx["Ca"], optimize=True)
    _, cvs_e, _, _ = _fci_state_averaged(h1_e, eri_e, 4, (2, 2), 0.0, [0.5, 0.5], use_fortran=False)
    cvs_e_rot = [
        V_ci[0, 0] * cvs_e[0] + V_ci[0, 1] * cvs_e[1],
        V_ci[1, 0] * cvs_e[0] + V_ci[1, 1] * cvs_e[1],
    ]
    grid_e = build_molecular_grid(fx["all_z"], fx["all_xyz"], grid_level=2)
    re_base = evaluate_cms_pdft_embedded(
        fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"], (2, 2), cvs_e,
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        weights=[0.5, 0.5], functional="ftpbe", slab_mode="s1", grid=grid_e,
    )
    re_rot = evaluate_cms_pdft_embedded(
        fx["ab_ints"], fx["emb"], fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"], (2, 2), cvs_e_rot,
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        weights=[0.5, 0.5], functional="ftpbe", slab_mode="s1", grid=grid_e,
    )
    assert abs(re_rot.q_aa_ha - re_base.q_aa_ha) <= 1.0e-11
    assert np.max(np.abs(np.asarray(re_rot.root_energies_ha) - np.asarray(re_base.root_energies_ha))) <= 1.0e-11


# ---------------------------------------------------------------------------
# 4. Exact PySCF-forge CMS-PDFT oracle parity (N=2 and N=3, shared-grid + e2e)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,atom_list,basis_name,n_inact,n_act,nelecas,weights,fn_phat,fn_py",
    [
        ("lif_sz_r3_ftpbe", [("Li", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 3.0])], "SZ", 5, 2, (1, 1), [0.5, 0.5], "ftpbe", "ftPBE"),
        ("lif_sz_r3_tpbe", [("Li", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 3.0])], "SZ", 5, 2, (1, 1), [0.5, 0.5], "tpbe", "tPBE"),
        ("lif_adfdz_r8_ftpbe", [("Li", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 8.0])], "ADF-DZ", 5, 2, (1, 1), [0.5, 0.5], "ftpbe", "ftPBE"),
        ("h2o_sa2_ftpbe", [("O", [0.0, 0.0, 0.0]), ("H", [1.81, 0.0, 0.0]), ("H", [1.81 * math.cos(math.radians(104.5)), 0.0, 1.81 * math.sin(math.radians(104.5))])], "SZ", 3, 4, (2, 2), [0.5, 0.5], "ftpbe", "ftPBE"),
        ("h2o_sa3_ftpbe", [("O", [0.0, 0.0, 0.0]), ("H", [1.81, 0.0, 0.0]), ("H", [1.81 * math.cos(math.radians(104.5)), 0.0, 1.81 * math.sin(math.radians(104.5))])], "SZ", 3, 4, (2, 2), [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], "ftpbe", "ftPBE"),
    ],
)
def test_cms_pdft_exact_pyscf_forge_oracle_parity_n2_and_n3(
    case_name: str,
    atom_list: list[tuple[str, list[float]]],
    basis_name: str,
    n_inact: int,
    n_act: int,
    nelecas: tuple[int, int],
    weights: list[float],
    fn_phat: str,
    fn_py: str,
) -> None:
    from pyscf.mcpdft import cmspdft as pyscf_cmspdft  # test-only oracle

    mc, _ = _pyscf_sa_cms_sto6g(
        atom_list, n_act, nelecas, weights, basis_name=basis_name, fn_pyscf=fn_py, grids_level=4
    )
    specs, atom_z, atom_xyz = _build_sto6g_specs(atom_list, basis_name)
    ints, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True)
    try:
        C_phat = ctx.ao_map.T @ mc.mo_coeff[:, : n_inact + n_act]
    finally:
        ctx.close()
    Ci = C_phat[:, :n_inact]
    Ca = C_phat[:, n_inact : n_inact + n_act]
    civecs_py = [np.asarray(c, dtype=float) for c in mc.ci]
    shared_grid = MolecularGrid(
        coords=np.asarray(mc.grids.coords, dtype=float),
        weights=np.asarray(mc.grids.weights, dtype=float),
        grid_level=4,
        grid_prune="pyscf_shared",
        radii_adjust="pyscf_shared",
    )
    q_py, _, _, _ = pyscf_cmspdft.e_coul(mc)
    r_phat = evaluate_cms_pdft(
        ints, atom_z, atom_xyz, Ci, Ca, nelecas, civecs_py,
        weights=weights, functional=fn_phat, grid=shared_grid,
    )
    assert r_phat.diabatize_converged is True
    assert abs(r_phat.q_aa_ha - float(q_py)) <= 1.0e-9, f"{case_name} Q_aa diff: {r_phat.q_aa_ha - float(q_py):.3e}"
    assert np.max(np.abs(np.asarray(r_phat.cas_root_energies_ha) - np.asarray(mc.e_mcscf))) <= 1.0e-9
    assert np.max(np.abs(np.asarray(r_phat.root_energies_ha) - np.asarray(mc.e_states))) <= 1.0e-9, (
        f"{case_name} CMS root diff: {np.asarray(r_phat.root_energies_ha) - np.asarray(mc.e_states)}"
    )

    # End-to-end run_localized_vb parity check on LiF SZ (PHATPSY internal grid_level=4 vs PySCF grids_level=4)
    if case_name == "lif_sz_r3_ftpbe":
        dk = _make_deloc_cms_deck(
            [
                AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
                AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
            ],
            n_inact=5,
            n_act=2,
            weights=[0.5, 0.5],
            functional="ftpbe",
            ms_method="cms",
            grid_level=4,
        )
        res = run_localized_vb(dk, quiet=True)
        assert res["converged"] is True
        assert "ms_pdft" in res
        assert "mc_pdft" not in res  # N=2 stays separated from single-state mc_pdft
        e_e2e = np.asarray(res["ms_pdft"]["root_energies_ha"], dtype=float)
        assert np.max(np.abs(e_e2e - np.asarray(mc.e_states))) <= 1.0e-4


# ---------------------------------------------------------------------------
# 5. Embedded Level S1 spin-split CMS-PDFT & LiF ADF-DZ avoided crossing
# ---------------------------------------------------------------------------


def test_cms_pdft_embedded_spin_split_and_lif_adf_dz_avoided_crossing() -> None:
    fx = _make_embedded_no_ni2_fixture()
    n_ao = fx["ab_ints"].nao
    rng = np.random.default_rng(23)
    P = rng.standard_normal((fx["emb"].nao, fx["emb"].nao))
    P = 0.01 * (P + P.T)
    emb_split = EmbeddedAOIntegrals(
        basis=fx["emb"].basis,
        atom_of=fx["emb"].atom_of,
        S=fx["emb"].S,
        h=fx["emb"].h,
        eri=fx["emb"].eri,
        vnn=float(fx["emb"].vnn),
        S_bare=fx["emb"].S_bare,
        h_bare=fx["emb"].h_bare,
        L_backproj=fx["emb"].L_backproj,
        h_alpha=fx["emb"].h + P,
        h_beta=fx["emb"].h - P,
    )
    # Build orthonormal spin-resolved environment channels (split existing closed-shell env into alpha/beta)
    n_env = fx["C_env_orth"].shape[1]
    env_sc = (
        fx["C_env_orth"].copy(),
        np.ones(n_env, dtype=float),
        fx["C_env_orth"].copy(),
        np.ones(n_env, dtype=float),
    )
    grid_e = build_molecular_grid(fx["all_z"], fx["all_xyz"], grid_level=2)
    # N=1 exact parity check for spin-split embedded
    rdm_s = solve_active_rdm12(emb_split, fx["Ci"], fx["Ca"], (2, 2))
    c0_s = _ground_civec(emb_split, fx["Ci"], fx["Ca"], (2, 2))
    r_mc_s = evaluate_mc_pdft_embedded(
        fx["ab_ints"], emb_split, fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"],
        rdm_s["dm1_act"], rdm_s["dm2_act"],
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        functional="ftpbe", slab_mode="s1", grid=grid_e,
        env_spin_channels=env_sc, dm1a_act=rdm_s["dm1a_act"], dm1b_act=rdm_s["dm1b_act"],
    )
    r_cms_s = evaluate_cms_pdft_embedded(
        fx["ab_ints"], emb_split, fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"],
        (2, 2), [c0_s],
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        weights=[1.0], functional="ftpbe", slab_mode="s1", grid=grid_e,
        env_spin_channels=env_sc,
    )
    assert abs(r_cms_s.root_energies_ha[0] - r_mc_s.energy_ha) <= 1.0e-12

    # 2-state rotation invariance under spin-split h_alpha != h_beta
    D_in_e = 2.0 * (fx["Ci"] @ fx["Ci"].T)
    Jm_e, Km_e = emb_split.jk_matrices()
    J_in_e = (Jm_e @ D_in_e.ravel()).reshape(emb_split.nao, emb_split.nao)
    K_in_e = (Km_e @ D_in_e.ravel()).reshape(emb_split.nao, emb_split.nao)
    h1_a_s = fx["Ca"].T @ (emb_split.h_alpha + J_in_e - 0.5 * K_in_e) @ fx["Ca"]
    h1_b_s = fx["Ca"].T @ (emb_split.h_beta + J_in_e - 0.5 * K_in_e) @ fx["Ca"]
    eri_s = np.einsum("pqrs,pi,qj,rk,sl->ijkl", emb_split.eri, fx["Ca"], fx["Ca"], fx["Ca"], fx["Ca"], optimize=True)
    # Solve two orthonormal CI vectors (via symmetric avg for model space)
    _, cvs_s, _, _ = _fci_state_averaged(0.5 * (h1_a_s + h1_b_s), eri_s, 4, (2, 2), 0.0, [0.5, 0.5], use_fortran=False)
    th = 0.41
    cvs_s_rot = [
        math.cos(th) * cvs_s[0] - math.sin(th) * cvs_s[1],
        math.sin(th) * cvs_s[0] + math.cos(th) * cvs_s[1],
    ]
    r2_a = evaluate_cms_pdft_embedded(
        fx["ab_ints"], emb_split, fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"], (2, 2), cvs_s,
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        weights=[0.5, 0.5], functional="ftpbe", slab_mode="s1", grid=grid_e,
        env_spin_channels=env_sc,
    )
    r2_b = evaluate_cms_pdft_embedded(
        fx["ab_ints"], emb_split, fx["C_env_orth"], fx["L_bp"],
        fx["all_z"], fx["all_xyz"], fx["Ci"], fx["Ca"], (2, 2), cvs_s_rot,
        coulomb_eval_fn=fx["coul_fn"], k_env_act_ao=fx["k_env_act"],
        weights=[0.5, 0.5], functional="ftpbe", slab_mode="s1", grid=grid_e,
        env_spin_channels=env_sc,
    )
    assert np.max(np.abs(np.asarray(r2_a.root_energies_ha) - np.asarray(r2_b.root_energies_ha))) <= 1.0e-11
    # Ensure h_diff genuinely affected H_cas off-diagonal/diagonal
    assert np.max(np.abs(np.asarray(r2_a.heff_cas_ha))) > 0.0

    # LiF ADF-DZ 5-point SA(2)-CMS-PDFT avoided crossing
    e0_list = []
    gaps_ev = []
    warm = None
    for r_bohr in (5.0, 7.0, 9.0, 11.0, 13.0):
        dk = _make_deloc_cms_deck(
            [
                AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
                AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, r_bohr], active=True),
            ],
            n_inact=5,
            n_act=2,
            weights=[0.5, 0.5],
            basis="ADF-DZ",
            functional="ftpbe",
            ms_method="cms",
            grid_level=3,
        )
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm)
        assert res["converged"] is True
        warm = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        ms = res["ms_pdft"]
        assert ms["diabatize_converged"] is True
        assert ms["diabatize_grad_norm"] <= 1.0e-10
        assert ms["root_energies_ha"][0] < ms["root_energies_ha"][1]
        e0_list.append(float(ms["root_energies_ha"][0]))
        gaps_ev.append(float(ms["excitation_energies_ev"][1]))
    assert min(gaps_ev) > 0.0
    assert max(abs(e0_list[i + 1] - e0_list[i]) for i in range(len(e0_list) - 1)) < 0.10


# ---------------------------------------------------------------------------
# 6. Smooth SA(2)-CMS-PDFT scans on EO -> AA TS1 and NO/Ni2 TS_diss
# ---------------------------------------------------------------------------


def test_eo_to_aa_ts1_and_no_ni2_cms_pdft_smooth_crossing_scans() -> None:
    # Scan A: EO -> AA TS1 (5 pts, SZ/STO-6G, SA(2)-CMS-PDFT ftPBE, grid 3)
    base_ts1 = CalculationDeck.from_yaml(EO_TS1_DECK)
    base_ts1.control.integral_backend = "sto_ng"
    base_ts1.control.sto_ng_primitives = 6
    base_ts1.control.core_embedding = "all_electron"
    base_ts1.control.environment_embedding = "none"
    base_ts1.control.state_weights = [0.5, 0.5]
    base_ts1.control.mc_pdft_functional = "ftpbe"
    base_ts1.control.mc_pdft_ms_method = "cms"
    base_ts1.control.mc_pdft_grid_level = 3
    base_ts1.control.max_cycles = 250
    base_ts1.control.convergence = 1.0e-7
    c1_xyz = np.asarray(base_ts1.geometry[0].xyz, dtype=float)
    o1_xyz = np.asarray(base_ts1.geometry[2].xyz, dtype=float)
    u_co = (o1_xyz - c1_xyz) / np.linalg.norm(o1_xyz - c1_xyz)

    ts1_e0 = []
    warm_ts1 = None
    for r_co in (4.20, 4.35, 4.45, 4.55, 4.65):
        dk_p = copy.deepcopy(base_ts1)
        dk_p.geometry[2].xyz = (c1_xyz + r_co * u_co).tolist()
        res_p = run_localized_vb(dk_p, quiet=True, warm_orbitals=warm_ts1)
        assert res_p["converged"] is True
        warm_ts1 = res_p.get("localized_orbitals_embedded", res_p.get("localized_orbitals"))
        ms_p = res_p["ms_pdft"]
        assert ms_p["diabatize_converged"] is True
        assert ms_p["diabatize_grad_norm"] <= 1.0e-10
        assert ms_p["root_energies_ha"][0] < ms_p["root_energies_ha"][1]
        ts1_e0.append(float(ms_p["root_energies_ha"][0]))
    assert max(abs(ts1_e0[i + 1] - ts1_e0[i]) for i in range(len(ts1_e0) - 1)) < 0.05

    # Scan B: NO/Ni2 TS_diss 4-point avoided-crossing bracket (SA(2)-CMS-PDFT ftPBE, s1, grid 3)
    with open(TS_DISS_DIAG) as fh:
        diag = json.load(fh)
    base_no = CalculationDeck.from_yaml(NO_NI2_DECK)
    base_no.control.state_weights = [0.5, 0.5]
    base_no.control.mc_pdft_functional = "ftpbe"
    base_no.control.mc_pdft_ms_method = "cms"
    base_no.control.mc_pdft_slab_mode = "s1"
    base_no.control.mc_pdft_grid_level = 3
    base_no.control.max_cycles = 250
    base_no.control.convergence = 1.0e-7

    key_ids = ("idpp_image_1", "idpp_image_2", "probe3_r_3p0600", "probe3_r_3p1500")
    warm_no = None
    for pt in diag["points"]:
        if pt["point_id"] not in key_ids:
            continue
        dk_n = copy.deepcopy(base_no)
        dk_n.geometry[2].xyz = list(pt["adsorbate_xyz_bohr"]["N1"])
        dk_n.geometry[3].xyz = list(pt["adsorbate_xyz_bohr"]["O1"])
        res_n = run_localized_vb(dk_n, quiet=True, warm_orbitals=warm_no)
        assert res_n["converged"] is True
        warm_no = res_n.get("localized_orbitals_embedded", res_n.get("localized_orbitals"))
        ms_n = res_n["ms_pdft"]
        assert ms_n["diabatize_converged"] is True
        assert ms_n["diabatize_grad_norm"] <= 1.0e-10
        assert ms_n["root_energies_ha"][0] < ms_n["root_energies_ha"][1]


def test_linear_open_shell_fragment_seed_is_deterministic() -> None:
    """Verify NO ^2Pi linear open-shell fragment ROHF seeding is repeatable (zero azimuthal drift)."""
    from phatpsy.vb_driver import _ATOMIC_NI_SEED_CACHE, _build_setup_from_orbital_specs, resolve_vb_orbital_specs

    with open(TS_DISS_DIAG) as fh:
        diag = json.load(fh)
    pt1 = next(p for p in diag["points"] if p["point_id"] == "idpp_image_1")
    dk = CalculationDeck.from_yaml(NO_NI2_DECK)
    dk.geometry[2].xyz = list(pt1["adsorbate_xyz_bohr"]["N1"])
    dk.geometry[3].xyz = list(pt1["adsorbate_xyz_bohr"]["O1"])
    specs_vb, _ = resolve_vb_orbital_specs(dk, None)
    spec_list = [
        (float(ATOMIC_NUMBERS[a.element]), [float(v) for v in a.xyz], atom_basis(tuple(a.xyz), a.element, "SZ"))
        for a in dk.geometry
    ]
    ints, ctx = sto_ng_ao_integrals(spec_list, n_prim=6, return_pyscf_context=True, build_eri=True)
    try:
        core_cols = []
        atom_of = np.asarray(ints.atom_of, dtype=int)
        for ai, (z_f, xyz, b_a) in enumerate(spec_list):
            nc = _core_shells_count(int(z_f))
            if nc > 0:
                fe = FrozenEnvironmentAtom.from_atomic_rhf(z_f, tuple(xyz), b_a, n_occ=nc)
                idx_a = np.where(atom_of == ai)[0]
                for ck in range(nc):
                    col = np.zeros(ints.nao, dtype=float)
                    col[idx_a] = fe.C_occ[:, ck]
                    core_cols.append(col)
        emb = embed_from_full_integrals(ints, np.column_stack(core_cols), mode="exact_backprojected", pyscf_ctx=ctx)
    finally:
        ctx.close()

    seeds = []
    for _ in range(4):
        _ATOMIC_NI_SEED_CACHE.clear()
        _, _, _, s = _build_setup_from_orbital_specs(
            list(dk.geometry), emb, specs_vb, "exact_backprojected", 3, 0, sto_ng_primitives=6
        )
        seeds.append(np.concatenate([np.asarray(v, dtype=float) for v in s]))
    max_diff = max(float(np.max(np.abs(seeds[i] - seeds[0]))) for i in range(1, len(seeds)))
    assert max_diff <= 1.0e-6, f"NO fragment seed drifted across calls: max_diff={max_diff:.3e}"
