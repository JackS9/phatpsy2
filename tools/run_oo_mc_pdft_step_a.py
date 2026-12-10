"""Step A OO-MC-PDFT diagnostic runner (``data/diagnostics/oo_mc_pdft_step_a.json``).

Executes Design Note §1.4 finite-difference gradient verification (< 1e-7 Ha/rad),
§3.2 quadrature grid rotational invariance checks, and the 1-step trust-region
diagnostic across all 6 Stage 3b ``orbital_gradient_diagnostic`` benchmark systems
(``EO DZ/DZP``, ``TS1 DZ/DZP``, ``butadiene DZ``, ``NO_mol_tilted_S3 SZ`` S1).

Pins ``THREADS=1`` for determinism, leaves all frozen datasets strictly read-only,
and performs no iterative Step B orbital optimization.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.correlation_remainder import (
    BLOCK_B_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_SPECS,
    _atomic_num,
    _build_block_d_system,
    _build_block_e_system,
    _build_general_vb_setup,
    _core_shells_count,
    _orthonormalize_spaces,
    _recover_vb_convergence,
    _solve_subspace_lowest,
    build_block_a_deck,
    build_sto6g_integrals,
    pin_single_thread_env,
)
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, pyscf_mean_field
from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    build_frozen_slab_pdft_context,
    build_molecular_grid,
    compute_mc_pdft_1step_diagnostic,
    compute_mc_pdft_orbital_gradient,
    evaluate_mc_pdft_at_x,
)
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck
from phatpsy.vb_driver import atom_basis, build_surface_reaction_vb_specs

PT2_VALIDATION_PATH = REPO_ROOT / "data/diagnostics/pair_domain_pt2_validation.json"
OUT_PATH = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_a.json"


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _build_molecule_masked_vb(
    system: str,
    basis: str,
    *,
    rot_matrix: Optional[np.ndarray] = None,
) -> Tuple[MaskedVB, np.ndarray, List[int], List[List[float]]]:
    """Build converged ``MaskedVB`` reference identically to ``validate_pair_domain_pt2.py``."""
    if system == "H2O":
        deck = build_block_a_deck("H2O", basis, 1.8088)
    elif system in BLOCK_B_SPECS:
        deck = CalculationDeck.from_yaml(REPO_ROOT / BLOCK_B_SPECS[system]["deck_path"])
    else:
        raise ValueError(f"Unsupported molecular system {system!r}")

    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    if rot_matrix is not None:
        atoms = [
            AtomConfig(
                id=a.id,
                element=a.element,
                xyz=(rot_matrix @ np.asarray(a.xyz, dtype=float)).tolist(),
                active=a.active,
                fixed=a.fixed,
                basis=a.basis,
            )
            for a in atoms
        ]
    ints = build_sto6g_integrals(atoms, basis)
    roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
        atoms,
        ints,
        "bond_local",
        "all_electron",
        0,
        0,
        vb_orbital_specs=deck.control.vb_orbital_specs,
        sto_ng_primitives=6,
    )
    model = MaskedVB(ints, roles, m_vb, nelec_act)
    res = model.optimize(model.pack(x0), maxiter=600, gtol=1.0e-6)
    az = [int(_atomic_num(a)) for a in atoms]
    axyz = [[float(c) for c in a.xyz] for a in atoms]
    return model, res.x, az, axyz


def _build_butadiene_masked_vb(
    basis: str = "DZ",
) -> Tuple[MaskedVB, np.ndarray, List[int], List[List[float]]]:
    """Build converged ``butadiene`` ``MaskedVB`` identically to ``validate_pair_domain_pt2.py``."""
    atoms_b, core_b, sigma_b, pi_b = _build_block_e_system("butadiene")
    ints_b = build_sto6g_integrals(atoms_b, basis)
    atom_of_b = np.asarray(ints_b.atom_of, dtype=int)
    id_to_ia_b = {a.id: ia for ia, a in enumerate(atoms_b)}
    is_pi_b = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints_b.basis], dtype=bool)
    n_i_b = len(core_b) + len(sigma_b)
    n_a_b = 2 * len(pi_b)
    nelec_b = (len(pi_b), len(pi_b))
    roles_b = ["inactive"] * n_i_b + ["active"] * n_a_b
    with contextlib.redirect_stdout(io.StringIO()):
        mf_b = pyscf_mean_field(ints_b, (n_i_b + nelec_b[0], n_i_b + nelec_b[1]), "RHF")
    F_b = np.asarray(mf_b.get_fock(), dtype=float)
    m_vb_b: List[np.ndarray] = []
    x0_b: List[np.ndarray] = []
    cores_map: Dict[str, np.ndarray] = {}
    for grp in core_b:
        ia = id_to_ia_b[grp[0]]
        idx_s = np.where((atom_of_b == ia) & (~is_pi_b))[0]
        v = _solve_subspace_lowest(F_b, ints_b.S, idx_s, 1)[0]
        m_vb_b.append(idx_s)
        x0_b.append(v)
        cores_map[grp[0]] = v
    for grp in sigma_b:
        ias = [id_to_ia_b[aid] for aid in grp]
        idx_s = np.where(np.isin(atom_of_b, ias) & (~is_pi_b))[0]
        cs = [cores_map[aid] for aid in grp if aid in cores_map]
        P_c = np.column_stack(cs) if cs else None
        v = _solve_subspace_lowest(F_b, ints_b.S, idx_s, 1, project_out=P_c)[0]
        m_vb_b.append(idx_s)
        x0_b.append(v)
    for grp in pi_b:
        ias = [id_to_ia_b[aid] for aid in grp]
        idx_p = np.where(np.isin(atom_of_b, ias) & is_pi_b)[0]
        for v in _solve_subspace_lowest(F_b, ints_b.S, idx_p, 2):
            m_vb_b.append(idx_p.copy())
            x0_b.append(v)
    vb_mb = MaskedVB(ints_b, roles_b, m_vb_b, nelec_b)
    vb_rb = vb_mb.optimize(vb_mb.pack(x0_b), maxiter=600, gtol=1.0e-6)
    az = [int(_atomic_num(a)) for a in atoms_b]
    axyz = [[float(c) for c in a.xyz] for a in atoms_b]
    return vb_mb, vb_rb.x, az, axyz


def _build_no_tilted_s3_slab(
    grid_level: int = 4,
    xopt_cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build ``NO_mol_tilted_S3`` (SZ, CAS(11,11)) MaskedVB model + Option J1 S1 slab context."""
    t_s0 = time.perf_counter()
    print("\n--- Building NO_mol_tilted_S3 (SZ, CAS(11,11)) S1 Slab Context ---", flush=True)
    slab_system = "NO_mol_tilted_S3"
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
    t_step = time.perf_counter()
    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=(n_total_ao <= 30),
    )
    print(f"  [slab setup] sto_ng_ao_integrals (nao_full={n_total_ao}): {time.perf_counter() - t_step:.1f}s", flush=True)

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
    t_step = time.perf_counter()
    ints = embed_from_full_integrals(
        ab_ints, C_env_all, active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected", pyscf_ctx=pyscf_ctx_ab,
    )
    print(f"  [slab setup] embed_from_full_integrals (nao_act={ints.nao}): {time.perf_counter() - t_step:.1f}s", flush=True)

    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)

    x_opt: Optional[np.ndarray] = None
    if xopt_cache_path is not None and xopt_cache_path.is_file():
        loaded = np.load(xopt_cache_path)
        x_cand = np.asarray(loaded["x_opt"], dtype=np.float64)
        if x_cand.shape == vb_model.pack(x0_seed).shape:
            x_opt = x_cand
            print(f"  [slab setup] loaded cached x_opt from {xopt_cache_path}", flush=True)

    if x_opt is None:
        if spec["system"] == "NO_Ni100":
            t_step = time.perf_counter()
            specs_910 = build_surface_reaction_vb_specs(all_atoms, "no_dissociation", include_cores=False)
            r910_roles, m910, n910, x910 = _build_general_vb_setup(
                active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
                vb_orbital_specs=specs_910, sto_ng_primitives=6,
            )
            m_910 = MaskedVB(ints, r910_roles, m910, n910)
            res910 = m_910.optimize(m_910.pack(x910), maxiter=250, gtol=1.0e-5)
            o910 = m_910.orbitals(res910.x)
            dom_rxn_set = {a.id for a in active_atoms}
            idx_prom = max(
                i for i, sp_i in enumerate(specs_910)
                if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_rxn_set
            )
            orbs_prom = [o910[i] for i in range(len(o910)) if i != idx_prom] + [o910[idx_prom]]
            if len(orbs_prom) == len(roles):
                x0_seed = orbs_prom
            print(f"  [slab setup] CAS(9,10) warm pre-opt: {time.perf_counter() - t_step:.1f}s (success={res910.success})", flush=True)

        n_i = sum(1 for r in roles if r == "inactive")
        nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
        with contextlib.redirect_stdout(io.StringIO()):
            mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")

        t_step = time.perf_counter()
        vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=350, gtol=1.0e-6)
        if not vb_res.success:
            vb_res = _recover_vb_convergence(
                vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
                nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=350, gtol=1.0e-6,
            )
        x_opt = vb_res.x
        print(
            f"  [slab setup] CAS(11,11) vb_model.optimize: {time.perf_counter() - t_step:.1f}s "
            f"(success={vb_res.success}, E={float(vb_res.fun):.6f} Ha)",
            flush=True,
        )
        if xopt_cache_path is not None:
            xopt_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(xopt_cache_path, x_opt=x_opt)
            print(f"  [slab setup] saved x_opt cache to {xopt_cache_path}", flush=True)

    Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
    we, ve = np.linalg.eigh(Ge)
    C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
    coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx_ab, D_mat)[0]
    t_step = time.perf_counter()
    slab_ctx = build_frozen_slab_pdft_context(
        ab_ints,
        ints,
        C_env_orth,
        ints.L_backproj,
        all_z,
        all_xyz,
        coulomb_eval_fn=coul_fn,
        grid_level=grid_level,
        grid_prune="nwchem_prune",
        radii_adjust="treutler",
    )
    print(
        f"  [slab setup] build_frozen_slab_pdft_context (n_g={slab_ctx.grid.n_points}): "
        f"{time.perf_counter() - t_step:.1f}s (total slab setup {time.perf_counter() - t_s0:.1f}s)",
        flush=True,
    )
    return {
        "model": vb_model,
        "x_opt": x_opt,
        "slab_ctx": slab_ctx,
        "n_elec_expected": int(sum(all_z)),
    }


def _select_sample_dirs(model: MaskedVB, ts: Any, max_dirs: int) -> List[int]:
    """Select balanced active + inactive horizontal tangent indices."""
    act_dirs: List[int] = []
    inact_dirs: List[int] = []
    for p in range(len(model.roles)):
        s0, s1 = int(ts.xi_off[p]), int(ts.xi_off[p + 1])
        target = act_dirs if model.roles[p] == "active" else inact_dirs
        target.extend(range(s0, s1))
    if len(act_dirs) + len(inact_dirs) <= max_dirs:
        return list(range(ts.total_dim))
    n_act_pick = min(len(act_dirs), max_dirs // 2)
    n_in_pick = min(len(inact_dirs), max_dirs - n_act_pick)
    idx_a = np.linspace(0, len(act_dirs) - 1, n_act_pick, dtype=int) if n_act_pick > 0 else []
    idx_i = np.linspace(0, len(inact_dirs) - 1, n_in_pick, dtype=int) if n_in_pick > 0 else []
    picked = sorted([act_dirs[i] for i in idx_a] + [inact_dirs[i] for i in idx_i])
    return picked


def _run_fd_check(
    name: str,
    basis: str,
    model: MaskedVB,
    x_ref: np.ndarray,
    *,
    atom_z: Optional[Sequence[int]] = None,
    atom_xyz: Optional[Sequence[List[float]]] = None,
    slab_ctx: Any = None,
    functional: str = "ftpbe",
    max_dirs: int = 12,
    fd_order: int = 4,
    h: float = 1.0e-5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Displace slightly off exact VB minimum if needed so all channels (CI, Z-vec, ot) are non-trivial
    ts_0 = model.horizontal_tangent_space(x_ref)
    rng = np.random.default_rng(77)
    x_probe = model.retract_xi(x_ref, rng.normal(0.0, 0.02, ts_0.total_dim), tangent=ts_0)

    grid = None if slab_ctx is not None else build_molecular_grid(atom_z, atom_xyz, grid_level=4)
    ao_eval = None if slab_ctx is not None else STO6GAOEvaluator(model.ints.basis, n_prim=6)

    grad_res = compute_mc_pdft_orbital_gradient(
        model,
        x_probe,
        functional=functional,
        grid_level=4,
        evaluator=ao_eval,
        grid=grid,
        atom_z=atom_z,
        atom_xyz=atom_xyz,
        slab_ctx=slab_ctx,
    )
    ts = grad_res.tangent
    dirs = _select_sample_dirs(model, ts, max_dirs)
    ci_cache = [grad_res.civec]

    def _eval_e(x_v: np.ndarray) -> float:
        return evaluate_mc_pdft_at_x(
            model,
            x_v,
            functional=functional,
            grid_level=4,
            evaluator=ao_eval,
            grid=grid,
            atom_z=atom_z,
            atom_xyz=atom_xyz,
            slab_ctx=slab_ctx,
            ci_state=ci_cache,
            include_vnn=False,
        )

    errs: List[float] = []
    rel_errs: List[float] = []
    for idx_d in dirs:
        q = np.zeros(ts.total_dim, dtype=float)
        q[idx_d] = 1.0
        ep = _eval_e(model.retract_xi(x_probe, h * q, tangent=ts))
        em = _eval_e(model.retract_xi(x_probe, -h * q, tangent=ts))
        if fd_order == 4:
            ep2 = _eval_e(model.retract_xi(x_probe, 2.0 * h * q, tangent=ts))
            em2 = _eval_e(model.retract_xi(x_probe, -2.0 * h * q, tangent=ts))
            g_fd = (-ep2 + 8.0 * ep - 8.0 * em + em2) / (12.0 * h)
        else:
            g_fd = (ep - em) / (2.0 * h)
        g_an = float(grad_res.g_xi[idx_d])
        err = abs(g_an - g_fd)
        errs.append(err)
        rel_errs.append(err / max(abs(g_an), 1.0e-12))

    max_err = max(errs) if errs else 0.0
    rms_err = float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0
    row = {
        "system": name,
        "basis": basis,
        "functional": functional,
        "grid_level": 4,
        "n_horiz_total": int(ts.total_dim),
        "n_dirs_tested": len(dirs),
        "fd_order": fd_order,
        "fd_step_rad": h,
        "fd_excludes_constant_vnn": True,
        "max_abs_err_ha_per_rad": float(max_err),
        "rms_abs_err_ha_per_rad": rms_err,
        "max_rel_err": float(max(rel_errs)) if rel_errs else 0.0,
        "z_vector_norm": grad_res.z_vector_norm,
        "z_vector_residual": grad_res.z_vector_residual,
        "gauge_grad_inf_norm": grad_res.gauge_grad_inf_norm,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    print(
        f"  [FD {functional:5s}] {name:16s} {basis:3s}: dirs={len(dirs):2d}/{ts.total_dim:<3d} "
        f"max_err={max_err:.3e} z_res={grad_res.z_vector_residual:.2e} ({row['wall_time_s']:.1f}s)",
        flush=True,
    )
    return row


def _rot_matrix(deg_z: float = 37.0, deg_x: float = 61.0) -> np.ndarray:
    th, ph = math.radians(deg_z), math.radians(deg_x)
    Rz = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ph), -math.sin(ph)], [0.0, math.sin(ph), math.cos(ph)]])
    return Rz @ Rx


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run OO-MC-PDFT Step A diagnostic gate.")
    parser.add_argument(
        "--slab-xopt-cache",
        type=Path,
        default=None,
        help="Optional .npz cache path for converged CAS(11,11) NO_mol_tilted_S3 x_opt.",
    )
    args = parser.parse_args(argv)

    pin_single_thread_env()
    t_start = time.perf_counter()
    print("=== OO-MC-PDFT Step A Diagnostic Gate (THREADS=1) ===", flush=True)

    # Load frozen Stage 3b PT2 diagnostics cleanly read-only
    pt2_data = json.loads(PT2_VALIDATION_PATH.read_text(encoding="utf-8"))
    pt2_by_key = {(r["system"], r["basis"]): r for r in pt2_data["orbital_gradient_diagnostic"]}

    # Prebuild molecular benchmark systems (~70s total)
    print("\n--- Building Molecular MaskedVB References ---", flush=True)
    mol_cache: Dict[Tuple[str, str], Tuple[MaskedVB, np.ndarray, List[int], List[List[float]]]] = {}
    for sys_name, basis in (("H2O", "DZ"), ("EO", "DZ"), ("EO", "DZP"), ("TS1", "DZ"), ("TS1", "DZP")):
        t_m = time.perf_counter()
        mol_cache[(sys_name, basis)] = _build_molecule_masked_vb(sys_name, basis)
        print(f"  [mol setup] {sys_name:10s} {basis:3s}: {time.perf_counter() - t_m:.1f}s", flush=True)
    t_m = time.perf_counter()
    mol_cache[("butadiene", "DZ")] = _build_butadiene_masked_vb("DZ")
    print(f"  [mol setup] {'butadiene':10s} {'DZ':3s}: {time.perf_counter() - t_m:.1f}s", flush=True)

    # 1. Molecular FD Verification Gate (< 1e-7 Ha/rad on ftPBE)
    print("\n--- 1. Finite-Difference Verification (molecules, grid_level=4, ftPBE) ---", flush=True)
    fd_rows = [
        _run_fd_check("H2O", "DZ", *mol_cache[("H2O", "DZ")][:2], atom_z=mol_cache[("H2O", "DZ")][2], atom_xyz=mol_cache[("H2O", "DZ")][3], max_dirs=99),
        _run_fd_check("EO", "DZ", *mol_cache[("EO", "DZ")][:2], atom_z=mol_cache[("EO", "DZ")][2], atom_xyz=mol_cache[("EO", "DZ")][3], max_dirs=12),
        _run_fd_check("TS1", "DZ", *mol_cache[("TS1", "DZ")][:2], atom_z=mol_cache[("TS1", "DZ")][2], atom_xyz=mol_cache[("TS1", "DZ")][3], max_dirs=12),
        _run_fd_check("butadiene", "DZ", *mol_cache[("butadiene", "DZ")][:2], atom_z=mol_cache[("butadiene", "DZ")][2], atom_xyz=mol_cache[("butadiene", "DZ")][3], max_dirs=12),
    ]
    tpbe_kink_check = _run_fd_check(
        "EO", "DZ", *mol_cache[("EO", "DZ")][:2],
        atom_z=mol_cache[("EO", "DZ")][2], atom_xyz=mol_cache[("EO", "DZ")][3],
        functional="tpbe", max_dirs=12,
    )

    # 2. Grid Rotational Invariance (§3.2)
    print("\n--- 2. Quadrature Grid Rotational Invariance (37 deg, 61 deg) ---", flush=True)
    rot_m = _rot_matrix(37.0, 61.0)
    grid_rows: List[Dict[str, Any]] = []
    for sys_name, basis, prune in (("H2O", "DZ", "nwchem_prune"), ("H2O", "DZ", "none"), ("TS1", "DZ", "nwchem_prune")):
        m0, x0, z0, xyz0 = mol_cache[(sys_name, basis)]
        m_r, x_r, z_r, xyz_r = _build_molecule_masked_vb(sys_name, basis, rot_matrix=rot_m)
        g0 = compute_mc_pdft_orbital_gradient(m0, x0, functional="ftpbe", grid_level=4, grid_prune=prune, atom_z=z0, atom_xyz=xyz0)
        gr = compute_mc_pdft_orbital_gradient(m_r, x_r, functional="ftpbe", grid_level=4, grid_prune=prune, atom_z=z_r, atom_xyz=xyz_r)
        row_g = {
            "system": sys_name,
            "basis": basis,
            "grid_level": 4,
            "grid_prune": prune,
            "e_orig_ha": g0.energy_ha,
            "e_rot_ha": gr.energy_ha,
            "delta_energy_rot_ha": float(gr.energy_ha - g0.energy_ha),
            "grad_norm_orig": g0.grad_pdft_norm_l2,
            "grad_norm_rot": gr.grad_pdft_norm_l2,
            "delta_grad_norm_rot": float(gr.grad_pdft_norm_l2 - g0.grad_pdft_norm_l2),
        }
        grid_rows.append(row_g)
        print(
            f"  [rot] {sys_name:4s} {basis:3s} prune={prune:12s}: |dE|={abs(row_g['delta_energy_rot_ha']):.2e} Ha  "
            f"|d||g|||={abs(row_g['delta_grad_norm_rot']):.2e}",
            flush=True,
        )

    # 3. 1-Step Trust-Region Diagnostic on molecular Stage 3b rows (ftPBE + tPBE)
    print("\n--- 3. 1-Step Trust Diagnostics vs Stage 3b PT2 (molecules, grid_level=4, r_trust=0.10) ---", flush=True)
    diag_rows: List[Dict[str, Any]] = []
    for sys_name, basis in (("EO", "DZ"), ("EO", "DZP"), ("TS1", "DZ"), ("TS1", "DZP"), ("butadiene", "DZ")):
        m, x_opt, az, axyz = mol_cache[(sys_name, basis)]
        mol_grid = build_molecular_grid(az, axyz, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler")
        ao_eval = STO6GAOEvaluator(m.ints.basis, n_prim=6)
        ft = compute_mc_pdft_1step_diagnostic(
            m, x_opt, functional="ftpbe", grid_level=4, evaluator=ao_eval, grid=mol_grid, atom_z=az, atom_xyz=axyz, r_trust=0.10
        )
        tp = compute_mc_pdft_1step_diagnostic(
            m, x_opt, functional="tpbe", grid_level=4, evaluator=ao_eval, grid=mol_grid, atom_z=az, atom_xyz=axyz, r_trust=0.10
        )
        diag_rows.append({
            "system": sys_name,
            "basis": basis,
            "n_elec_expected": int(sum(az)),
            "ftpbe": ft,
            "tpbe": tp,
            "pt2_stage3b_reference": pt2_by_key[(sys_name, basis)],
        })
        print(
            f"  [1step] {sys_name:16s} {basis:3s}: ftPBE ||g||={ft['grad_pdft_norm_l2']:.4f} ratio={ft['stationarity_ratio']:.2e} "
            f"dE={ft['delta_e_1step_mha']:+.2f} mHa (dE_VB={ft['delta_e_vb_1step_mha']:+.2f}) | "
            f"tPBE dE={tp['delta_e_1step_mha']:+.2f} mHa | PT2 dE={pt2_by_key[(sys_name, basis)]['delta_e_1step_mha']:+.2f}",
            flush=True,
        )

    # 4. NO_mol_tilted_S3 (SZ, CAS(11,11)) Option J1 S1 Slab FD + 1-step Diagnostics
    slab_info = _build_no_tilted_s3_slab(grid_level=4, xopt_cache_path=args.slab_xopt_cache)
    print("\n--- 4. NO_mol_tilted_S3 S1 Slab FD + 1-Step Diagnostics ---", flush=True)
    fd_rows.append(
        _run_fd_check("NO_mol_tilted_S3", "SZ", slab_info["model"], slab_info["x_opt"], slab_ctx=slab_info["slab_ctx"], max_dirs=6, fd_order=2)
    )
    slab_ci_state: List[Optional[np.ndarray]] = [None]
    ft_slab = compute_mc_pdft_1step_diagnostic(
        slab_info["model"], slab_info["x_opt"], functional="ftpbe", slab_ctx=slab_info["slab_ctx"],
        r_trust=0.10, is_slab=True, ci_state=slab_ci_state,
    )
    print(
        f"  [1step] {'NO_mol_tilted_S3':16s} {'SZ':3s} ftPBE: ||g||={ft_slab['grad_pdft_norm_l2']:.4f} "
        f"ratio={ft_slab['stationarity_ratio']:.2e} dE={ft_slab['delta_e_1step_mha']:+.2f} mHa "
        f"(dE_VB={ft_slab['delta_e_vb_1step_mha']:+.2f}, z_res={ft_slab['z_vector_residual']:.2e}, {ft_slab['wall_time_s']:.1f}s)",
        flush=True,
    )
    tp_slab = compute_mc_pdft_1step_diagnostic(
        slab_info["model"], slab_info["x_opt"], functional="tpbe", slab_ctx=slab_info["slab_ctx"],
        r_trust=0.10, is_slab=True, ci_state=slab_ci_state,
    )
    diag_rows.append({
        "system": "NO_mol_tilted_S3",
        "basis": "SZ",
        "n_elec_expected": int(slab_info["n_elec_expected"]),
        "slab_setup_wall_time_s": float(slab_info["slab_ctx"].setup_wall_time_s),
        "ftpbe": ft_slab,
        "tpbe": tp_slab,
        "pt2_stage3b_reference": pt2_by_key[("NO_mol_tilted_S3", "SZ")],
    })
    print(
        f"  [1step] {'NO_mol_tilted_S3':16s} {'SZ':3s} tPBE : ||g||={tp_slab['grad_pdft_norm_l2']:.4f} "
        f"dE={tp_slab['delta_e_1step_mha']:+.2f} mHa ({tp_slab['wall_time_s']:.1f}s) | "
        f"PT2 dE={pt2_by_key[('NO_mol_tilted_S3', 'SZ')]['delta_e_1step_mha']:+.2f} (safeguard)",
        flush=True,
    )

    payload = {
        "stage": "oo_mc_pdft_step_a",
        "design_note": "docs/development/oo-mc-pdft-design-note.md",
        "primary_functional": "ftpbe",
        "diagnostic_functional": "tpbe",
        "variant": "O1 (exact CASCI eigenvector + Handy-Schaefer Z-vector)",
        "slab_fallback": "J1 (FrozenSlabPDFTContext S1, 1x pre-loop pyscf_jk_from_ctx)",
        "metadata": {
            "git_head": _git_head(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "threads_env": {
                k: os.environ.get(k, "unset")
                for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
            },
            "grid_params": {
                "grid_level": 4,
                "grid_prune": "nwchem_prune",
                "radii_adjust": "treutler",
                "rho_floor": 1.0e-12,
                "zeta_floor_tpbe": 1.0e-8,
            },
            "r_trust_rad": 0.10,
            "total_wall_time_s": float(time.perf_counter() - t_start),
        },
        "fd_verification": fd_rows,
        "tpbe_kink_check": tpbe_kink_check,
        "grid_consistency": grid_rows,
        "one_step_diagnostics": diag_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH} in {payload['metadata']['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
