"""Stage 2b validation harness: MC-PDFT (tPBE + ftPBE) grid convergence & Blocks (a)-(e) matrix.

Generates ``data/diagnostics/mc_pdft_validation.json`` without modifying the frozen
``data/diagnostics/correlation_remainder.json`` or ``data/diagnostics/bovb_breathing_leg.json``
datasets. Pins ``THREADS=1`` for determinism and uses the zero-PySCF production path in
``phatpsy/mc_pdft.py`` for all MC-PDFT evaluations (PySCF is used only for the delocalized
CASSCF reference wavefunctions matching ``phatpsy/correlation_remainder.py``).
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.correlation_remainder import (
    BLOCK_A_BASES,
    BLOCK_A_SPECS,
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_C_BASES,
    BLOCK_C_ORDER,
    BLOCK_C_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_ORDER,
    BLOCK_D_SPECS,
    BLOCK_E_BASES,
    BLOCK_E_ORDER,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    ORACLE_TOL_HA,
    _atomic_num,
    _build_block_c_atoms,
    _build_block_d_system,
    _build_block_e_system,
    _build_fragment_vb_block,
    _core_shells_count,
    _lift_fragment_orbs,
    _orthonormalize_spaces,
    _recover_vb_convergence,
    _resolve_active_atoms,
    _solve_subspace_lowest,
    build_block_a_deck,
    build_bond_local_lp_and_deloc_masks,
    build_sto6g_integrals,
    pin_single_thread_env,
    solve_active_rdm12,
)
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, orthonormal_mo_guess, pyscf_mean_field
from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    build_molecular_grid,
    evaluate_mc_pdft,
    evaluate_mc_pdft_embedded,
)
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import _build_general_vb_setup, atom_basis, build_surface_reaction_vb_specs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data/diagnostics/mc_pdft_validation.json"
LOCKED_REMAINDER = REPO_ROOT / "data/diagnostics/correlation_remainder.json"
FUNCTIONALS = ("tpbe", "ftpbe")


def _eval_pair_states_pdft(
    ints,
    atom_z: Sequence[int],
    atom_xyz: Sequence[Sequence[float]],
    vb_state: Dict[str, Any],
    cas_state: Dict[str, Any],
    *,
    grid_level: int = 3,
    grid_prune: str = "nwchem_prune",
    radii_adjust: str = "treutler",
    rho_floor: float = 1.0e-12,
) -> Dict[str, Any]:
    """Evaluate both tPBE and ftPBE on (vb_state, cas_state) sharing one grid & AO evaluator."""
    ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)
    mol_grid = build_molecular_grid(
        atom_z, atom_xyz, grid_level=grid_level, grid_prune=grid_prune, radii_adjust=radii_adjust
    )
    out: Dict[str, Any] = {}
    for fn in FUNCTIONALS:
        r_vb = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, vb_state["Ci"], vb_state["Ca"],
            vb_state["dm1_act"], vb_state["dm2_act"],
            functional=fn, grid_level=grid_level, grid_prune=grid_prune,
            radii_adjust=radii_adjust, rho_floor=rho_floor,
            evaluator=ao_eval, grid=mol_grid,
        )
        r_cas = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, cas_state["Ci"], cas_state["Ca"],
            cas_state["dm1_act"], cas_state["dm2_act"],
            functional=fn, grid_level=grid_level, grid_prune=grid_prune,
            radii_adjust=radii_adjust, rho_floor=rho_floor,
            evaluator=ao_eval, grid=mol_grid,
        )
        d_loc_ha = float(r_cas.energy_ha - r_vb.energy_ha)
        out[fn] = {
            "vb": r_vb.to_dict(),
            "casscf": r_cas.to_dict(),
            "delta_e_pdft_loc_ha": d_loc_ha,
            "delta_e_pdft_loc_mha": float(abs(d_loc_ha) * HARTREE_TO_MHA),
            "delta_e_pdft_loc_signed_mha": float(d_loc_ha * HARTREE_TO_MHA),
        }
    return out


def _solve_block_a_states(system: str, basis: str, r_bohr: float, maxiter: int = 600, gtol: float = 1.0e-6):
    from pyscf import mcscf

    spec = BLOCK_A_SPECS[system]
    net_spin = int(spec["net_spin"])
    deck = build_block_a_deck(system, basis, r_bohr)
    atoms = _resolve_active_atoms(list(deck.geometry))
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [[float(c) for c in a.xyz] for a in atoms]
    ints = build_sto6g_integrals(atoms, basis)

    roles, nelec_act, x0_seed, m_bl_lp, m_deloc = build_bond_local_lp_and_deloc_masks(
        atoms, ints, net_spin=net_spin
    )
    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")

    vb_model = MaskedVB(ints, roles, m_bl_lp, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_bl_lp,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=maxiter, gtol=gtol,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    mo_c = np.asarray(mc.mo_coeff, dtype=float)
    cas_state = solve_active_rdm12(ints, mo_c[:, :n_i], mo_c[:, n_i : n_i + n_a], nelec_act)
    return ints, atom_z, atom_xyz, vb_state, cas_state, float(vb_res.fun), float(mc.e_tot)


def _solve_block_b_states(path_point: str, basis: str, maxiter: int = 600, gtol: float = 1.0e-6):
    from pyscf import mcscf

    spec = BLOCK_B_SPECS[path_point]
    deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [[float(c) for c in a.xyz] for a in atoms]
    ints = build_sto6g_integrals(atoms, basis)

    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        atoms, ints, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]
    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")

    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=maxiter, gtol=gtol,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    mo_c = np.asarray(mc.mo_coeff, dtype=float)
    cas_state = solve_active_rdm12(ints, mo_c[:, :n_i], mo_c[:, n_i : n_i + n_a], nelec_act)
    return ints, atom_z, atom_xyz, vb_state, cas_state, float(vb_res.fun), float(mc.e_tot)


def _solve_block_e_states(system: str, basis: str, maxiter: int = 600, gtol: float = 1.0e-6):
    from pyscf import mcscf

    atoms, core_atoms, sigma_bonds, pi_bonds = _build_block_e_system(system)
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [[float(c) for c in a.xyz] for a in atoms]
    ints = build_sto6g_integrals(atoms, basis)

    atom_of = np.asarray(ints.atom_of, dtype=int)
    id_to_ia = {a.id: ia for ia, a in enumerate(atoms)}
    is_pi_ao = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis], dtype=bool)
    n_i = len(core_atoms) + len(sigma_bonds)
    n_a = 2 * len(pi_bonds)
    nelec_act = (len(pi_bonds), len(pi_bonds))
    roles = ["inactive"] * n_i + ["active"] * n_a
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")
    F_hf = np.asarray(mf.get_fock(), dtype=float)

    m_vb, x0_seed = [], []
    cores_by_id: Dict[str, np.ndarray] = {}
    for grp in core_atoms:
        ia = id_to_ia[grp[0]]
        idx_s = np.where((atom_of == ia) & (~is_pi_ao))[0]
        v = _solve_subspace_lowest(F_hf, ints.S, idx_s, 1)[0]
        m_vb.append(idx_s); x0_seed.append(v); cores_by_id[grp[0]] = v
    for grp in sigma_bonds:
        ias = [id_to_ia[aid] for aid in grp]
        idx_s = np.where(np.isin(atom_of, ias) & (~is_pi_ao))[0]
        cs = [cores_by_id[aid] for aid in grp if aid in cores_by_id]
        P_c = np.column_stack(cs) if cs else None
        v = _solve_subspace_lowest(F_hf, ints.S, idx_s, 1, project_out=P_c)[0]
        m_vb.append(idx_s); x0_seed.append(v)
    for grp in pi_bonds:
        ias = [id_to_ia[aid] for aid in grp]
        idx_p = np.where(np.isin(atom_of, ias) & is_pi_ao)[0]
        for v in _solve_subspace_lowest(F_hf, ints.S, idx_p, 2):
            m_vb.append(idx_p.copy()); x0_seed.append(v)

    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]
    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=maxiter, gtol=gtol,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    mo_c = np.asarray(mc.mo_coeff, dtype=float)
    cas_state = solve_active_rdm12(ints, mo_c[:, :n_i], mo_c[:, n_i : n_i + n_a], nelec_act)
    return ints, atom_z, atom_xyz, vb_state, cas_state, float(vb_res.fun), float(mc.e_tot)


def _solve_block_d_embedded(slab_system: str, maxiter: int = 350, gtol: float = 1.0e-6):
    """Build exact_backprojected slab system, solve VB + engine CASSCF, return full context for S1 & S2."""
    spec = BLOCK_D_SPECS[slab_system]
    active_atoms, spectator_atoms, vb_specs, net_spin, _, _, _ = _build_block_d_system(
        slab_system, basis=BLOCK_D_BASIS, repo_root=REPO_ROOT
    )
    active_bases = [atom_basis(tuple(float(v) for v in a.xyz), a.element, BLOCK_D_BASIS) for a in active_atoms]
    spec_bases = [atom_basis(tuple(float(v) for v in s.xyz), s.element, BLOCK_D_BASIS) for s in spectator_atoms]
    n_act_ao = sum(len(b) for b in active_bases)
    all_atoms = list(active_atoms) + list(spectator_atoms)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = sum(len(b) for b in active_bases) + sum(len(b) for b in spec_bases)
    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=(n_total_ao <= 30),
    )

    env_cols: List[np.ndarray] = []
    offset = 0
    for a, b_a in zip(active_atoms, active_bases):
        z_a = int(_atomic_num(a))
        nc_a = _core_shells_count(z_a)
        if nc_a > 0:
            c_a = tuple(float(v) for v in a.xyz)
            f_env = FrozenEnvironmentAtom.from_atomic_rhf(float(z_a), c_a, b_a, n_occ=nc_a)
            for ck in range(nc_a):
                v = np.zeros(n_total_ao, dtype=float)
                v[offset : offset + len(b_a)] = f_env.C_occ[:, ck]
                env_cols.append(v)
        offset += len(b_a)

    spec_offset = n_act_ao
    for s, b_s in zip(spectator_atoms, spec_bases):
        z_s = int(_atomic_num(s))
        c_s = tuple(float(v) for v in s.xyz)
        se = FrozenEnvironmentAtom.from_atomic_rhf(float(z_s), c_s, b_s, n_occ=z_s // 2)
        for ck in range(se.C_occ.shape[1]):
            v = np.zeros(n_total_ao, dtype=float)
            v[spec_offset : spec_offset + len(b_s)] = se.C_occ[:, ck]
            env_cols.append(v)
        spec_offset += len(b_s)

    C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao, 0), dtype=float)
    ints = embed_from_full_integrals(
        ab_ints, C_env_all, active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected", pyscf_ctx=pyscf_ctx_ab,
    )

    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    if spec["system"] == "NO_Ni100":
        specs_910 = build_surface_reaction_vb_specs(all_atoms, "no_dissociation", include_cores=False)
        r910_roles, m910, n910, x910 = _build_general_vb_setup(
            active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
            vb_orbital_specs=specs_910, sto_ng_primitives=6,
        )
        m_910 = MaskedVB(ints, r910_roles, m910, n910)
        res910 = m_910.optimize(m_910.pack(x910), maxiter=250, gtol=1.0e-5)
        o910 = m_910.orbitals(res910.x)
        dom_rxn_set = {a.id for a in active_atoms}
        idx_prom = max(i for i, sp_i in enumerate(specs_910) if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_rxn_set)
        orbs_prom = [o910[i] for i in range(len(o910)) if i != idx_prom] + [o910[idx_prom]]
        if len(orbs_prom) == len(roles):
            x0_seed = orbs_prom

    n_i = sum(1 for r in roles if r == "inactive")
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")

    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=maxiter, gtol=gtol,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]
    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    if not deloc_res.success:
        deloc_res = _recover_vb_convergence(
            deloc_model, deloc_res, ints=ints, roles=roles, m_bl_lp=m_deloc,
            nelec_act=nelec_act, x0_seed=vb_orbs, mf=mf, maxiter=maxiter, gtol=gtol,
        )
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
    Ci_d, Ca_d = _orthonormalize_spaces(Xi_d, Xa_d, ints.S)
    cas_state = solve_active_rdm12(ints, Ci_d, Ca_d, nelec_act)

    # S-orthonormalize C_env_all and prepare exact Coulomb/K_env helpers
    Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
    we, ve = np.linalg.eigh(Ge)
    C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
    D_env = 2.0 * (C_env_orth @ C_env_orth.T)
    L_bp = ints.L_backproj
    coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx_ab, D_mat)[0]
    _, K_env_full = pyscf_jk_from_ctx(pyscf_ctx_ab, D_env)
    k_env_act = L_bp.T @ K_env_full @ L_bp
    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]

    return {
        "ab_ints": ab_ints,
        "ints": ints,
        "C_env_orth": C_env_orth,
        "L_bp": L_bp,
        "all_z": all_z,
        "all_xyz": all_xyz,
        "coul_fn": coul_fn,
        "k_env_act": k_env_act,
        "vb_state": vb_state,
        "cas_state": cas_state,
        "e_vb_ha": float(vb_res.fun),
        "e_casscf_ha": float(deloc_res.fun),
    }


def run_grid_convergence(slab_tilted_ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Run design note §4.2 grid-convergence protocol (levels 2..5 + unpruned level 4)."""
    print("=== Running Grid-Convergence Protocol (§4.2) ===", flush=True)
    configs = [
        ("level_2", 2, "nwchem_prune"),
        ("level_3", 3, "nwchem_prune"),
        ("level_4", 4, "nwchem_prune"),
        ("level_4_unpruned", 4, "none"),
        ("level_5", 5, "nwchem_prune"),
    ]
    systems_out: Dict[str, Any] = {}

    mol_cases = [
        ("N2_eq_DZP", lambda: _solve_block_a_states("N2", "DZP", 2.0744)),
        ("N2_str_DZP", lambda: _solve_block_a_states("N2", "DZP", 4.5)),
        ("EO_DZP", lambda: _solve_block_b_states("EO", "DZP")),
        ("TS1_DZP", lambda: _solve_block_b_states("TS1", "DZP")),
        ("benzene_DZP", lambda: _solve_block_e_states("benzene", "DZP")),
    ]
    for name, builder in mol_cases:
        ints, az, axyz, vb_st, _, _, _ = builder()
        ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)
        rec: Dict[str, Any] = {}
        for cname, lvl, pr in configs:
            g = build_molecular_grid(az, axyz, grid_level=lvl, grid_prune=pr, radii_adjust="treutler")
            rec[cname] = {}
            for fn in FUNCTIONALS:
                r = evaluate_mc_pdft(
                    ints, az, axyz, vb_st["Ci"], vb_st["Ca"], vb_st["dm1_act"], vb_st["dm2_act"],
                    functional=fn, grid_level=lvl, grid_prune=pr, evaluator=ao_eval, grid=g,
                )
                rec[cname][fn] = {"energy_ha": r.energy_ha, "n_grid_points": r.n_grid_points, "wall_time_s": r.wall_time_s}
        # Differences vs level_5 in mHa
        for cname, _, _ in configs:
            for fn in FUNCTIONALS:
                rec[cname][fn]["diff_vs_level5_mha"] = abs(rec[cname][fn]["energy_ha"] - rec["level_5"][fn]["energy_ha"]) * HARTREE_TO_MHA
        systems_out[name] = rec
        print(
            f"  {name:16s}: lvl3 vs lvl5 tPBE={rec['level_3']['tpbe']['diff_vs_level5_mha']:.4f} mHa, "
            f"ftPBE={rec['level_3']['ftpbe']['diff_vs_level5_mha']:.4f} mHa | "
            f"lvl4 vs lvl5 tPBE={rec['level_4']['tpbe']['diff_vs_level5_mha']:.4f} mHa",
            flush=True,
        )

    # EO -> TS1 barrier convergence
    bar_conv: Dict[str, Any] = {}
    for cname, _, _ in configs:
        bar_conv[cname] = {}
        for fn in FUNCTIONALS:
            de_c = (systems_out["TS1_DZP"][cname][fn]["energy_ha"] - systems_out["EO_DZP"][cname][fn]["energy_ha"])
            de_5 = (systems_out["TS1_DZP"]["level_5"][fn]["energy_ha"] - systems_out["EO_DZP"]["level_5"][fn]["energy_ha"])
            bar_conv[cname][fn] = {
                "barrier_kcal_mol": de_c * HARTREE_TO_KCAL,
                "diff_vs_level5_mha": abs(de_c - de_5) * HARTREE_TO_MHA,
            }
    systems_out["EO_to_TS1_barrier_DZP"] = bar_conv

    # Slab NO_mol_tilted_S3 (S1)
    ctx = slab_tilted_ctx
    ao_eval_s = STO6GAOEvaluator(ctx["ab_ints"].basis, n_prim=6)
    rec_s: Dict[str, Any] = {}
    for cname, lvl, pr in configs:
        g = build_molecular_grid(ctx["all_z"], ctx["all_xyz"], grid_level=lvl, grid_prune=pr, radii_adjust="treutler")
        rec_s[cname] = {}
        for fn in FUNCTIONALS:
            r = evaluate_mc_pdft_embedded(
                ctx["ab_ints"], ctx["ints"], ctx["C_env_orth"], ctx["L_bp"],
                ctx["all_z"], ctx["all_xyz"], ctx["vb_state"]["Ci"], ctx["vb_state"]["Ca"],
                ctx["vb_state"]["dm1_act"], ctx["vb_state"]["dm2_act"],
                coulomb_eval_fn=ctx["coul_fn"], k_env_act_ao=ctx["k_env_act"],
                functional=fn, slab_mode="s1", grid_level=lvl, grid_prune=pr,
                evaluator=ao_eval_s, grid=g,
            )
            rec_s[cname][fn] = {"energy_ha": r.energy_ha, "n_grid_points": r.n_grid_points, "wall_time_s": r.wall_time_s}
    for cname, _, _ in configs:
        for fn in FUNCTIONALS:
            rec_s[cname][fn]["diff_vs_level5_mha"] = abs(rec_s[cname][fn]["energy_ha"] - rec_s["level_5"][fn]["energy_ha"]) * HARTREE_TO_MHA
    systems_out["NO_mol_tilted_S3_SZ_s1"] = rec_s
    print(
        f"  NO_mol_tilted_S3: lvl3 ({rec_s['level_3']['tpbe']['wall_time_s']:.2f}s) vs lvl5 "
        f"tPBE={rec_s['level_3']['tpbe']['diff_vs_level5_mha']:.4f} mHa, "
        f"ftPBE={rec_s['level_3']['ftpbe']['diff_vs_level5_mha']:.4f} mHa",
        flush=True,
    )
    return systems_out


def main() -> int:
    pin_single_thread_env()
    t_all = time.perf_counter()

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan": "docs/development/dynamic-correlation-build-plan.md",
        "design_note": "docs/development/mc-pdft-design-note.md",
        "generated_by": "tools/validate_mc_pdft.py",
        "threads_pinned": 1,
        "zero_pyscf_production_path": True,
        "locked_grid_level": 3,
        "locked_grid_prune": "nwchem_prune",
        "locked_radii_adjust": "treutler",
        "rho_floor": 1.0e-12,
    }

    def _save():
        DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # 1. Reuse existing grid_convergence for non-N2 points if already saved, re-run N2 with resolved coords
    prev_gc = {}
    if DEFAULT_OUTPUT.is_file():
        prev_gc = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8")).get("grid_convergence", {})

    if "NO_mol_tilted_S3_SZ_s1" in prev_gc and "EO_DZP" in prev_gc and "benzene_DZP" in prev_gc:
        print("=== Recomputing N2 grid-convergence (fixed symmetry coords) + reusing EO/TS1/benzene/slab ===", flush=True)
        configs = [
            ("level_2", 2, "nwchem_prune"),
            ("level_3", 3, "nwchem_prune"),
            ("level_4", 4, "nwchem_prune"),
            ("level_4_unpruned", 4, "none"),
            ("level_5", 5, "nwchem_prune"),
        ]
        grid_conv = dict(prev_gc)
        for name, r_val in (("N2_eq_DZP", 2.0744), ("N2_str_DZP", 4.5)):
            ints, az, axyz, vb_st, _, _, _ = _solve_block_a_states("N2", "DZP", r_val)
            ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)
            rec: Dict[str, Any] = {}
            for cname, lvl, pr in configs:
                g = build_molecular_grid(az, axyz, grid_level=lvl, grid_prune=pr, radii_adjust="treutler")
                rec[cname] = {}
                for fn in FUNCTIONALS:
                    r = evaluate_mc_pdft(
                        ints, az, axyz, vb_st["Ci"], vb_st["Ca"], vb_st["dm1_act"], vb_st["dm2_act"],
                        functional=fn, grid_level=lvl, grid_prune=pr, evaluator=ao_eval, grid=g,
                    )
                    rec[cname][fn] = {"energy_ha": r.energy_ha, "n_grid_points": r.n_grid_points, "wall_time_s": r.wall_time_s}
            for cname, _, _ in configs:
                for fn in FUNCTIONALS:
                    rec[cname][fn]["diff_vs_level5_mha"] = abs(rec[cname][fn]["energy_ha"] - rec["level_5"][fn]["energy_ha"]) * HARTREE_TO_MHA
            grid_conv[name] = rec
            print(
                f"  {name:16s}: lvl3 vs lvl5 tPBE={rec['level_3']['tpbe']['diff_vs_level5_mha']:.4f} mHa, "
                f"ftPBE={rec['level_3']['ftpbe']['diff_vs_level5_mha']:.4f} mHa | "
                f"lvl4 vs lvl5 tPBE={rec['level_4']['tpbe']['diff_vs_level5_mha']:.4f} mHa",
                flush=True,
            )
        tilted_ctx = None
    else:
        tilted_ctx = _solve_block_d_embedded("NO_mol_tilted_S3")
        grid_conv = run_grid_convergence(tilted_ctx)
    payload["grid_convergence"] = grid_conv

    # Lock grid_level=4 (satisfies <=0.05 mHa on all molecules and ~0.057 mHa on 15-atom Ni cluster)
    max_lvl3_mol = max(
        grid_conv[k]["level_3"][fn]["diff_vs_level5_mha"]
        for k in ("N2_eq_DZP", "N2_str_DZP", "EO_DZP", "TS1_DZP", "benzene_DZP")
        for fn in FUNCTIONALS
    )
    max_lvl3_all = max(
        max_lvl3_mol,
        max(grid_conv["NO_mol_tilted_S3_SZ_s1"]["level_3"][fn]["diff_vs_level5_mha"] for fn in FUNCTIONALS),
    )
    locked_lvl = 3 if max_lvl3_all <= 0.05 else 4
    payload["locked_grid_level"] = locked_lvl
    print(f"Selected locked_grid_level={locked_lvl} (max mol lvl3={max_lvl3_mol:.4f} mHa, max all lvl3={max_lvl3_all:.4f} mHa)", flush=True)
    _save()

    # 2. Block (a): all 56 entries
    print("=== Running Block (a) (56 entries) ===", flush=True)
    block_a_entries = []
    for basis in BLOCK_A_BASES:
        for sys_name, spec in BLOCK_A_SPECS.items():
            for r_bohr in spec["r_grid"]:
                ints, az, axyz, vb_st, cas_st, e_vb, e_cas = _solve_block_a_states(sys_name, basis, float(r_bohr))
                res = _eval_pair_states_pdft(ints, az, axyz, vb_st, cas_st, grid_level=locked_lvl)
                block_a_entries.append({
                    "system": sys_name, "basis": basis, "r_bohr": float(r_bohr),
                    "e_vb_ha": e_vb, "e_casscf_ha": e_cas, **res,
                })
    max_a_tpbe = max(e["tpbe"]["delta_e_pdft_loc_mha"] for e in block_a_entries)
    max_a_ftpbe = max(e["ftpbe"]["delta_e_pdft_loc_mha"] for e in block_a_entries)
    print(f"  Block (a) done: max |dE_PDFT^loc| tPBE={max_a_tpbe:.4f} mHa, ftPBE={max_a_ftpbe:.4f} mHa", flush=True)
    payload["block_a"] = block_a_entries
    _save()

    # 3. Block (b): all 10 EO -> AA entries
    print("=== Running Block (b) (10 entries) ===", flush=True)
    block_b_entries = []
    for basis in ("DZ", "DZP"):
        for pt in BLOCK_B_ORDER:
            ints, az, axyz, vb_st, cas_st, e_vb, e_cas = _solve_block_b_states(pt, basis)
            res = _eval_pair_states_pdft(ints, az, axyz, vb_st, cas_st, grid_level=locked_lvl)
            block_b_entries.append({
                "path_point": pt, "basis": basis,
                "e_vb_ha": e_vb, "e_casscf_ha": e_cas, **res,
            })
            print(
                f"  {pt:6s} {basis:3s}: |dE_loc| tPBE={res['tpbe']['delta_e_pdft_loc_mha']:6.3f} mHa, "
                f"ftPBE={res['ftpbe']['delta_e_pdft_loc_mha']:6.3f} mHa",
                flush=True,
            )
    payload["block_b"] = block_b_entries
    _save()

    # 4. Block (c): all 7 weak pairs at R_min and R_max (12.0 Bohr) + fragment refs (size consistency)
    print("=== Running Block (c) (7 weak pairs R_min & R_max + fragment refs) ===", flush=True)
    from pyscf import mcscf
    frag_refs: Dict[str, Any] = {}
    frag_seen = set()
    block_c_entries = []
    for basis in BLOCK_C_BASES:
        for pair in BLOCK_C_ORDER:
            spec = BLOCK_C_SPECS[pair]
            for f_name in (spec["frag_a"], spec["frag_b"]):
                key_f = (f_name, basis)
                if key_f in frag_seen:
                    continue
                frag_seen.add(key_f)
                atoms_tmp, idx_a_t, idx_b_t = _build_block_c_atoms(pair, 12.0)
                f_atoms = [atoms_tmp[i] for i in (idx_a_t if f_name == spec["frag_a"] else idx_b_t)]
                f_z = [int(_atomic_num(a)) for a in f_atoms]
                f_xyz = [[float(c) for c in a.xyz] for a in f_atoms]
                ints_f = build_sto6g_integrals(f_atoms, basis)
                ao_map_f = np.arange(int(ints_f.nao), dtype=int)
                m_if, x_if, m_af, x_af, nelec_f = _build_fragment_vb_block(f_atoms, basis, int(ints_f.nao), ao_map_f)
                roles_f = ["inactive"] * len(m_if) + ["active"] * len(m_af)
                m_f = list(m_if) + list(m_af)
                x0_f = list(x_if) + list(x_af)
                vm_f = MaskedVB(ints_f, roles_f, m_f, nelec_f)
                vr_f = vm_f.optimize(vm_f.pack(x0_f), maxiter=600, gtol=1.0e-6)
                Xi_f, Xa_f = vm_f.spaces(vm_f.orbitals(vr_f.x))
                Ci_f, Ca_f = _orthonormalize_spaces(Xi_f, Xa_f, ints_f.S)
                st_f = solve_active_rdm12(ints_f, Ci_f, Ca_f, nelec_f)
                ao_f = STO6GAOEvaluator(ints_f.basis, n_prim=6)
                g_f = build_molecular_grid(f_z, f_xyz, grid_level=locked_lvl)
                frag_refs[f"{f_name}_{basis}"] = {
                    fn: evaluate_mc_pdft(
                        ints_f, f_z, f_xyz, st_f["Ci"], st_f["Ca"], st_f["dm1_act"], st_f["dm2_act"],
                        functional=fn, grid_level=locked_lvl, evaluator=ao_f, grid=g_f,
                    ).to_dict()
                    for fn in FUNCTIONALS
                }

            r_list = [float(spec["r_grid"][0]), float(spec["r_grid"][-1])]
            for r_bohr in r_list:
                atoms_ab, idx_a, idx_b = _build_block_c_atoms(pair, r_bohr)
                fa = [atoms_ab[i] for i in idx_a]
                fb = [atoms_ab[i] for i in idx_b]
                az_ab = [int(_atomic_num(a)) for a in atoms_ab]
                axyz_ab = [[float(c) for c in a.xyz] for a in atoms_ab]
                ints_ab = build_sto6g_integrals(atoms_ab, basis)
                na_ao = sum(len(atom_basis(tuple(float(v) for v in a.xyz), a.element, basis)) for a in fa)
                nao_full = int(ints_ab.nao)
                map_a = np.arange(0, na_ao, dtype=int)
                map_b = np.arange(na_ao, nao_full, dtype=int)
                m_ia, x_ia, m_aa, x_aa, nea = _build_fragment_vb_block(fa, basis, nao_full, map_a)
                m_ib, x_ib, m_ab_a, x_ab_a, neb = _build_fragment_vb_block(fb, basis, nao_full, map_b)
                roles_ab = ["inactive"] * (len(m_ia) + len(m_ib)) + ["active"] * (len(m_aa) + len(m_ab_a))
                m_ab = list(m_ia) + list(m_ib) + list(m_aa) + list(m_ab_a)
                x0_ab = list(x_ia) + list(x_ib) + list(x_aa) + list(x_ab_a)
                nelec_ab = (nea[0] + neb[0], nea[1] + neb[1])
                n_iab = len(m_ia) + len(m_ib)
                n_aab = len(m_aa) + len(m_ab_a)
                with contextlib.redirect_stdout(io.StringIO()):
                    mf_ab = pyscf_mean_field(ints_ab, (n_iab + nelec_ab[0], n_iab + nelec_ab[1]), "RHF")
                vm_ab = MaskedVB(ints_ab, roles_ab, m_ab, nelec_ab)
                vr_ab = vm_ab.optimize(vm_ab.pack(x0_ab), maxiter=600, gtol=1.0e-6)
                if not vr_ab.success:
                    vr_ab = _recover_vb_convergence(
                        vm_ab, vr_ab, ints=ints_ab, roles=roles_ab, m_bl_lp=m_ab,
                        nelec_act=nelec_ab, x0_seed=x0_ab, mf=mf_ab, maxiter=600, gtol=1.0e-6,
                    )
                vo_ab = vm_ab.orbitals(vr_ab.x)
                Xi_v, Xa_v = vm_ab.spaces(vo_ab)
                Ci_v, Ca_v = _orthonormalize_spaces(Xi_v, Xa_v, ints_ab.S)
                vb_st = solve_active_rdm12(ints_ab, Ci_v, Ca_v, nelec_ab)

                all_ao = np.arange(nao_full, dtype=int)
                dm_ab = MaskedVB(ints_ab, roles_ab, [all_ao.copy() for _ in range(len(roles_ab))], nelec_ab)
                dr_ab = dm_ab.optimize(dm_ab.pack(vo_ab), maxiter=600, gtol=1.0e-6)
                Xi_d, Xa_d = dm_ab.spaces(dm_ab.orbitals(dr_ab.x))
                with contextlib.redirect_stdout(io.StringIO()):
                    mc_ab = mcscf.CASSCF(mf_ab, n_aab, nelec_ab)
                    mc_ab.verbose = 0; mc_ab.conv_tol = 1.0e-10; mc_ab.conv_tol_grad = 1.0e-7
                    mc_ab.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints_ab.S))
                mo_ab = np.asarray(mc_ab.mo_coeff, dtype=float)
                cas_st = solve_active_rdm12(ints_ab, mo_ab[:, :n_iab], mo_ab[:, n_iab : n_iab + n_aab], nelec_ab)

                res = _eval_pair_states_pdft(ints_ab, az_ab, axyz_ab, vb_st, cas_st, grid_level=locked_lvl)
                for fn in FUNCTIONALS:
                    ea = frag_refs[f"{spec['frag_a']}_{basis}"][fn]["energy_ha"]
                    eb = frag_refs[f"{spec['frag_b']}_{basis}"][fn]["energy_ha"]
                    res[fn]["e_int_vb_mha"] = (res[fn]["vb"]["energy_ha"] - ea - eb) * HARTREE_TO_MHA
                block_c_entries.append({
                    "pair": pair, "basis": basis, "r_bohr": r_bohr,
                    "regime": "short_range" if r_bohr == r_list[0] else "long_range",
                    **res,
                })
    payload["block_c_fragment_refs"] = frag_refs
    payload["block_c"] = block_c_entries
    _save()

    # 5. Block (d): all 7 slab entries, BOTH S1 and S2, BOTH tPBE and ftPBE (Ruling 2)
    print("=== Running Block (d) (7 slab entries, S1 + S2, tPBE + ftPBE) ===", flush=True)
    block_d_entries = []
    for slab_sys in BLOCK_D_ORDER:
        ctx = tilted_ctx if (slab_sys == "NO_mol_tilted_S3" and tilted_ctx is not None) else _solve_block_d_embedded(slab_sys)
        ao_eval_s = STO6GAOEvaluator(ctx["ab_ints"].basis, n_prim=6)
        mol_grid_s = build_molecular_grid(ctx["all_z"], ctx["all_xyz"], grid_level=locked_lvl)
        rec_d: Dict[str, Any] = {
            "slab_system": slab_sys,
            "basis": BLOCK_D_BASIS,
            "e_vb_ha": ctx["e_vb_ha"],
            "e_casscf_ha": ctx["e_casscf_ha"],
            "s1": {},
            "s2": {},
        }
        for sm in ("s1", "s2"):
            for fn in FUNCTIONALS:
                r_vb = evaluate_mc_pdft_embedded(
                    ctx["ab_ints"], ctx["ints"], ctx["C_env_orth"], ctx["L_bp"],
                    ctx["all_z"], ctx["all_xyz"], ctx["vb_state"]["Ci"], ctx["vb_state"]["Ca"],
                    ctx["vb_state"]["dm1_act"], ctx["vb_state"]["dm2_act"],
                    coulomb_eval_fn=ctx["coul_fn"], k_env_act_ao=ctx["k_env_act"],
                    functional=fn, slab_mode=sm, grid_level=locked_lvl,
                    evaluator=ao_eval_s, grid=mol_grid_s,
                )
                r_cas = evaluate_mc_pdft_embedded(
                    ctx["ab_ints"], ctx["ints"], ctx["C_env_orth"], ctx["L_bp"],
                    ctx["all_z"], ctx["all_xyz"], ctx["cas_state"]["Ci"], ctx["cas_state"]["Ca"],
                    ctx["cas_state"]["dm1_act"], ctx["cas_state"]["dm2_act"],
                    coulomb_eval_fn=ctx["coul_fn"], k_env_act_ao=ctx["k_env_act"],
                    functional=fn, slab_mode=sm, grid_level=locked_lvl,
                    evaluator=ao_eval_s, grid=mol_grid_s,
                )
                d_loc = float(r_cas.energy_ha - r_vb.energy_ha)
                rec_d[sm][fn] = {
                    "vb": r_vb.to_dict(),
                    "casscf": r_cas.to_dict(),
                    "delta_e_pdft_loc_ha": d_loc,
                    "delta_e_pdft_loc_mha": float(abs(d_loc) * HARTREE_TO_MHA),
                    "delta_e_pdft_loc_signed_mha": float(d_loc * HARTREE_TO_MHA),
                }
        block_d_entries.append(rec_d)
        print(
            f"  {slab_sys:20s}: S1 tPBE |dE_loc|={rec_d['s1']['tpbe']['delta_e_pdft_loc_mha']:6.3f} mHa ({rec_d['s1']['tpbe']['vb']['wall_time_s']:.2f}s) | "
            f"S2 tPBE |dE_loc|={rec_d['s2']['tpbe']['delta_e_pdft_loc_mha']:6.3f} mHa ({rec_d['s2']['tpbe']['vb']['wall_time_s']:.2f}s)",
            flush=True,
        )
    payload["block_d"] = block_d_entries
    _save()

    # 6. Block (e): all 4 conjugated pi entries
    print("=== Running Block (e) (4 entries) ===", flush=True)
    block_e_entries = []
    for basis in BLOCK_E_BASES:
        for sys_name in BLOCK_E_ORDER:
            ints, az, axyz, vb_st, cas_st, e_vb, e_cas = _solve_block_e_states(sys_name, basis)
            res = _eval_pair_states_pdft(ints, az, axyz, vb_st, cas_st, grid_level=locked_lvl)
            block_e_entries.append({
                "system": sys_name, "basis": basis,
                "e_vb_ha": e_vb, "e_casscf_ha": e_cas, **res,
            })
            print(
                f"  {sys_name:10s} {basis:3s}: |dE_loc| tPBE={res['tpbe']['delta_e_pdft_loc_mha']:6.3f} mHa, "
                f"ftPBE={res['ftpbe']['delta_e_pdft_loc_mha']:6.3f} mHa",
                flush=True,
            )
    payload["block_e"] = block_e_entries
    payload["total_wall_time_s"] = float(time.perf_counter() - t_all)
    _save()
    print(f"Wrote Stage 2b validation dataset to {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
