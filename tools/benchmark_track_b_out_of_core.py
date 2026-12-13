"""D4 P2b Track B (Stage B-1: B1 + B4) benchmark & DZ slab acceptance harness.

Measures:
1. In-memory vs memmap exact parity (<= 1e-12 Ha) on H2O DZ, EO DZ, TS1 DZ, and
   embedded NO_mol_tilted_S3 SZ (nao_full=205, nao_act=70, CAS(11,11)) plus
   extended state.py checkpoint round-trip parity (<= 1e-12 Ha).
2. Dedicated fresh-subprocess DZ NO_mol_tilted_S3 (nao_full=410, nao_act=140, CAS(11,11))
   end-to-end acceptance run:
     embedding (streaming L^4 into memmap) -> CAS(9,10) warm seed -> CAS(11,11)
     MaskedVB + 1-hop -> state.py checkpoint round-trip -> S1 OO-MC-PDFT (ftPBE,
     grid_level=4) -> PR #84 EDA, verifying peak RSS <= 8.0 GiB and zero leftover
     scratch files.

Never modifies frozen diagnostic datasets; writes results only to
``data/diagnostics/track_b_out_of_core.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

# Pin single-thread BLAS before importing numpy/scipy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.correlation_remainder import (
    BLOCK_D_SPECS,
    _atomic_num,
    _build_block_d_system,
    _build_general_vb_setup,
    _core_shells_count,
    _recover_vb_convergence,
    build_block_a_deck,
)
from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.energy_decomposition import decompose_corrected_vb_energy
from phatpsy.eri_storage import get_peak_rss_mb
from phatpsy.localized_vb import MaskedVB, atom_basis, pyscf_mean_field
from phatpsy.mask_expansion import (
    build_bonded_adjacency,
    compute_lowdin_tail_weights,
    expand_masks_by_hops,
    identify_core_orbitals,
)
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    build_frozen_slab_pdft_context,
    build_molecular_grid,
    compute_mc_pdft_orbital_gradient,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.schema import CalculationDeck
from phatpsy.state import load_embedded_vb_checkpoint, save_embedded_vb_checkpoint
from phatpsy.vb_driver import build_surface_reaction_vb_specs

DEFAULT_OUT = REPO_ROOT / "data" / "diagnostics" / "track_b_out_of_core.json"


def _git_head() -> str:
    for git_bin in ("git", "/Library/Developer/CommandLineTools/usr/bin/git"):
        try:
            return subprocess.check_output(
                [git_bin, "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            continue
    return "unknown"


def _proj_amb_grad(model: MaskedVB, gres: Any) -> np.ndarray:
    B_list, _, _, _ = model.domain_bases()
    parts: List[np.ndarray] = []
    off = 0
    for Bp, Q_T in zip(B_list, gres.tangent.Q_T_list):
        dp = int(Q_T.shape[1])
        parts.append(Bp @ (Q_T @ gres.g_xi[off : off + dp]))
        off += dp
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _measure_molecule_parity(name: str, deck: CalculationDeck, tmp_dir: Path) -> Dict[str, Any]:
    atoms = [a for a in deck.geometry if not a.virtual]
    default_b = deck.control.default_basis or "DZ"
    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, a.basis or default_b),
        )
        for a in atoms
    ]
    az = [int(_atomic_num(a)) for a in atoms]
    axyz = [[float(c) for c in a.xyz] for a in atoms]
    grid = build_molecular_grid(az, axyz, grid_level=3, grid_prune="nwchem_prune", radii_adjust="treutler")

    t0 = time.perf_counter()
    ints_mem = sto_ng_ao_integrals(specs, n_prim=6, build_eri=True, eri_storage="memory")
    roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
        atoms,
        ints_mem,
        str(deck.control.domain_mode or "bond_local"),
        "all_electron",
        int(deck.net_spin or 0),
        0,
        vb_orbital_specs=deck.control.vb_orbital_specs,
        sto_ng_primitives=6,
    )
    m_mem = MaskedVB(ints_mem, roles, masks, nelec_act)
    opt_mem = m_mem.optimize(m_mem.pack(x0_orbs), maxiter=300, gtol=1.0e-8)
    e_vb_mem, gx_vb_mem = m_mem.energy_and_grad(opt_mem.x)
    g_mem = compute_mc_pdft_orbital_gradient(
        m_mem, opt_mem.x, functional="ftpbe", grid=grid, atom_z=az, atom_xyz=axyz,
        ci_tol=1.0e-12, z_tol=1.0e-12, fci_n_threads=1,
    )
    amb_mem = _proj_amb_grad(m_mem, g_mem)
    wall_mem = time.perf_counter() - t0

    t1 = time.perf_counter()
    ints_mm = sto_ng_ao_integrals(
        specs, n_prim=6, build_eri=True, eri_storage="memmap", scratch_dir=tmp_dir
    )
    try:
        m_mm = MaskedVB(ints_mm, roles, masks, nelec_act)
        opt_mm = m_mm.optimize(m_mm.pack(x0_orbs), maxiter=300, gtol=1.0e-8)
        e_vb_mm, gx_vb_mm = m_mm.energy_and_grad(opt_mem.x)
        g_mm = compute_mc_pdft_orbital_gradient(
            m_mm, opt_mem.x, functional="ftpbe", grid=grid, atom_z=az, atom_xyz=axyz,
            ci_tol=1.0e-12, z_tol=1.0e-12, fci_n_threads=1,
        )
        amb_mm = _proj_amb_grad(m_mm, g_mm)
        disk_mb = float(ints_mm.eri_store.disk_mb)
    finally:
        ints_mm.close()
    wall_mm = time.perf_counter() - t1

    return {
        "system": name,
        "nao": int(ints_mem.nao),
        "e_opt_mem_ha": float(opt_mem.fun),
        "e_opt_mm_ha": float(opt_mm.fun),
        "abs_diff_e_opt_ha": float(abs(float(opt_mem.fun) - float(opt_mm.fun))),
        "abs_diff_e_vb_ha": float(abs(float(e_vb_mem) - float(e_vb_mm))),
        "max_diff_gx_vb": float(np.max(np.abs(gx_vb_mem - gx_vb_mm))),
        "abs_diff_e_pdft_ha": float(abs(float(g_mem.energy_ha) - float(g_mm.energy_ha))),
        "max_diff_g_pdft_proj_amb": float(np.max(np.abs(amb_mem - amb_mm))),
        "disk_mb": disk_mb,
        "wall_mem_s": float(wall_mem),
        "wall_mm_s": float(wall_mm),
    }


def _build_slab_ingredients(basis: str, eri_storage: str, eri_limit_mb: float, scratch_dir: Path | None):
    slab_system = "NO_mol_tilted_S3"
    active_atoms, spectator_atoms, vb_specs, net_spin, _, _, _ = _build_block_d_system(
        slab_system, basis=basis, repo_root=REPO_ROOT
    )
    active_bases = [atom_basis(tuple(float(v) for v in a.xyz), a.element, basis) for a in active_atoms]
    spec_bases = [atom_basis(tuple(float(v) for v in s.xyz), s.element, basis) for s in spectator_atoms]
    n_act_ao = sum(len(b) for b in active_bases)
    all_atoms = list(active_atoms) + list(spectator_atoms)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = n_act_ao + sum(len(b) for b in spec_bases)

    t0 = time.perf_counter()
    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=False
    )
    pyscf_ctx_ab.fixed_atom_indices = tuple(
        ia for ia, a_ord in enumerate(all_atoms) if bool(a_ord.fixed)
    )
    ao_wall = time.perf_counter() - t0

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
    t1 = time.perf_counter()
    ints = embed_from_full_integrals(
        ab_ints,
        C_env_all,
        active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx_ab,
        eri_storage=eri_storage,
        eri_memory_limit_mb=eri_limit_mb,
        scratch_dir=scratch_dir,
    )
    emb_wall = time.perf_counter() - t1
    return {
        "active_atoms": active_atoms,
        "spectator_atoms": spectator_atoms,
        "all_atoms": all_atoms,
        "vb_specs": vb_specs,
        "net_spin": net_spin,
        "n_total_ao": n_total_ao,
        "n_act_ao": n_act_ao,
        "ab_ints": ab_ints,
        "pyscf_ctx_ab": pyscf_ctx_ab,
        "C_env_all": C_env_all,
        "ints": ints,
        "ao_wall_s": float(ao_wall),
        "embed_wall_s": float(emb_wall),
    }


def _run_sz_slab_parity(tmp_dir: Path) -> Dict[str, Any]:
    s_mem = _build_slab_ingredients("SZ", "memory", 2048.0, None)
    s_mm = _build_slab_ingredients("SZ", "memmap", 2048.0, tmp_dir / "sz_mm")
    try:
        ints_mem = s_mem["ints"]
        ints_mm = s_mm["ints"]
        roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
            s_mem["active_atoms"], ints_mem, "custom", "exact_backprojected", s_mem["net_spin"], 0,
            vb_orbital_specs=s_mem["vb_specs"], sto_ng_primitives=6,
        )
        # Warm-seed CAS(9,10) -> CAS(11,11)
        specs_910 = build_surface_reaction_vb_specs(s_mem["all_atoms"], "no_dissociation", include_cores=False)
        r910, m910, n910, x910 = _build_general_vb_setup(
            s_mem["active_atoms"], ints_mem, "custom", "exact_backprojected", s_mem["net_spin"], 0,
            vb_orbital_specs=specs_910, sto_ng_primitives=6,
        )
        mod_910 = MaskedVB(ints_mem, r910, m910, n910)
        res_910 = mod_910.optimize(mod_910.pack(x910), maxiter=250, gtol=1.0e-5)
        o910 = mod_910.orbitals(res_910.x)
        dom_set = {a.id for a in s_mem["active_atoms"]}
        idx_prom = max(
            i for i, sp_i in enumerate(specs_910)
            if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_set
        )
        orbs_prom = [o910[i] for i in range(len(o910)) if i != idx_prom] + [o910[idx_prom]]

        m_mem = MaskedVB(ints_mem, roles, m_vb, nelec_act)
        res_vb = m_mem.optimize(m_mem.pack(orbs_prom), maxiter=350, gtol=1.0e-6)
        e_vb_mem, gx_vb_mem = m_mem.energy_and_grad(res_vb.x)

        m_mm = MaskedVB(ints_mm, roles, m_vb, nelec_act)
        e_vb_mm, gx_vb_mm = m_mm.energy_and_grad(res_vb.x)

        # Option S1 slab ftPBE gradient parity
        all_z = [int(_atomic_num(a)) for a in s_mem["all_atoms"]]
        all_xyz = [[float(c) for c in a.xyz] for a in s_mem["all_atoms"]]
        C_env_all = s_mem["C_env_all"]
        ab_ints = s_mem["ab_ints"]
        Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
        we, ve = np.linalg.eigh(Ge)
        C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
        grid = build_molecular_grid(all_z, all_xyz, grid_level=3, grid_prune="nwchem_prune", radii_adjust="treutler")

        coul_fn_mem = lambda D_mat: pyscf_jk_from_ctx(s_mem["pyscf_ctx_ab"], D_mat)[0]
        ctx_mem = build_frozen_slab_pdft_context(
            ab_ints, ints_mem, C_env_orth, ints_mem.L_backproj, all_z, all_xyz,
            coulomb_eval_fn=coul_fn_mem, grid=grid, cache_ao_grid=False,
        )
        ctx_mm = build_frozen_slab_pdft_context(
            ab_ints, ints_mm, C_env_orth, ints_mm.L_backproj, all_z, all_xyz,
            coulomb_eval_fn=coul_fn_mem, grid=grid, cache_ao_grid=False,
        )
        g_mem = compute_mc_pdft_orbital_gradient(
            m_mem, res_vb.x, functional="ftpbe", slab_ctx=ctx_mem, ci_tol=1.0e-12, z_tol=1.0e-10, fci_n_threads=1
        )
        g_mm = compute_mc_pdft_orbital_gradient(
            m_mm, res_vb.x, functional="ftpbe", slab_ctx=ctx_mm, ci_tol=1.0e-12, z_tol=1.0e-10, fci_n_threads=1
        )
        amb_mem = _proj_amb_grad(m_mem, g_mem)
        amb_mm = _proj_amb_grad(m_mm, g_mm)

        # B4 state.py checkpoint round-trip parity
        ckpt_file = save_embedded_vb_checkpoint(
            tmp_dir / "sz_ckpt" / "no_s3_sz.npz",
            ints=ints_mm,
            roles=roles,
            masks=m_vb,
            nelec_act=nelec_act,
            x_opt=res_vb.x,
            energy_vb=e_vb_mm,
            C_env_orth=C_env_orth,
            metadata={"system": "NO_mol_tilted_S3", "basis": "SZ"},
        )
        ckpt = load_embedded_vb_checkpoint(ckpt_file)
        ints_re = ckpt.to_embedded_integrals(eri_storage="memmap", scratch_dir=tmp_dir / "sz_ckpt_reload")
        try:
            m_re = ckpt.to_masked_vb(ints=ints_re)
            e_re, gx_re = m_re.energy_and_grad(ckpt.x_opt)
        finally:
            ints_re.close()

        return {
            "system": "NO_mol_tilted_S3_SZ",
            "nao_full": int(s_mem["n_total_ao"]),
            "nao_act": int(s_mem["n_act_ao"]),
            "active_space": "CAS(11,11)",
            "e_vb_mem_ha": float(e_vb_mem),
            "e_vb_mm_ha": float(e_vb_mm),
            "abs_diff_e_vb_ha": float(abs(float(e_vb_mem) - float(e_vb_mm))),
            "max_diff_gx_vb": float(np.max(np.abs(gx_vb_mem - gx_vb_mm))),
            "e_pdft_mem_ha": float(g_mem.energy_ha),
            "e_pdft_mm_ha": float(g_mm.energy_ha),
            "abs_diff_e_pdft_ha": float(abs(float(g_mem.energy_ha) - float(g_mm.energy_ha))),
            "max_diff_g_pdft_proj_amb": float(np.max(np.abs(amb_mem - amb_mm))),
            "checkpoint_abs_diff_e_vb_ha": float(abs(float(e_re) - float(e_vb_mem))),
            "checkpoint_max_diff_gx_vb": float(np.max(np.abs(gx_re - gx_vb_mem))),
            "disk_mb": float(ints_mm.eri_store.disk_mb),
        }
    finally:
        s_mm["ints"].close()


def run_dz_slab_acceptance() -> Dict[str, Any]:
    """Run full DZ NO_mol_tilted_S3 acceptance in this process so peak RSS is exact."""
    t_total0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="phatpsy_dz_accept_") as td:
        td_path = Path(td)
        emb_scratch = td_path / "emb_scratch"
        grid_scratch = td_path / "grid_scratch"
        ckpt_dir = td_path / "dz_ckpt"

        print("  [DZ 1/5] Building STO-6G integrals & streaming L^4 into memmap...", flush=True)
        s_dz = _build_slab_ingredients("DZ", "auto", 2048.0, emb_scratch)
        ints = s_dz["ints"]
        if ints.eri_storage_mode != "memmap" or ints.eri is not None or ints.eri_store is None:
            raise RuntimeError(
                f"Expected DZ slab to auto-trigger memmap, got mode={ints.eri_storage_mode!r}"
            )
        disk_eri_mb = float(ints.eri_store.disk_mb)
        rss_after_embed = get_peak_rss_mb()
        print(
            f"  [DZ 1/5] embed done: nao_full={s_dz['n_total_ao']} nao_act={s_dz['n_act_ao']} "
            f"eri_disk={disk_eri_mb:.1f} MiB ao={s_dz['ao_wall_s']:.1f}s emb={s_dz['embed_wall_s']:.1f}s "
            f"peak_rss={rss_after_embed:.1f} MiB",
            flush=True,
        )

        ao_cache_mb = 0.0
        ao_cache_mode = "none"
        try:
            active_atoms = s_dz["active_atoms"]
            all_atoms = s_dz["all_atoms"]
            vb_specs = s_dz["vb_specs"]
            net_spin = s_dz["net_spin"]
            ab_ints = s_dz["ab_ints"]
            C_env_all = s_dz["C_env_all"]

            t_vb0 = time.perf_counter()
            specs_910 = build_surface_reaction_vb_specs(all_atoms, "no_dissociation", include_cores=False)
            r910, m910, n910, x910 = _build_general_vb_setup(
                active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
                vb_orbital_specs=specs_910, sto_ng_primitives=6,
            )
            mod_910 = MaskedVB(ints, r910, m910, n910)
            res_910 = mod_910.optimize(mod_910.pack(x910), maxiter=120, gtol=1.0e-4)
            o910 = mod_910.orbitals(res_910.x)
            dom_set = {a.id for a in active_atoms}
            idx_prom = max(
                i for i, sp_i in enumerate(specs_910)
                if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_set
            )
            orbs_prom = [o910[i] for i in range(len(o910)) if i != idx_prom] + [o910[idx_prom]]

            roles, m_strict, nelec_act, x0_11 = _build_general_vb_setup(
                active_atoms, ints, "custom", "exact_backprojected", net_spin, 0,
                vb_orbital_specs=vb_specs, sto_ng_primitives=6,
            )
            x0_arr = orbs_prom if len(orbs_prom) == len(roles) else x0_11
            vb_strict = MaskedVB(ints, roles, m_strict, nelec_act)
            res_strict = vb_strict.optimize(vb_strict.pack(x0_arr), maxiter=150, gtol=1.0e-5)

            atom_of = np.asarray(ints.atom_of, dtype=int)
            coords = np.zeros((len(active_atoms), 3), dtype=float)
            atom_z = [28] * 4 + [7, 8]
            for ao_i, a_i in enumerate(atom_of):
                coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
            adj = build_bonded_adjacency(atom_z, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
            is_core = identify_core_orbitals(m_strict, roles, atom_of, atom_z, all_valence=True)
            m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)

            vb_1hop = MaskedVB(ints, roles, m_1hop, nelec_act)
            x0_1hop = vb_1hop.pack(vb_strict.orbitals(res_strict.x))
            res_1hop = vb_1hop.optimize(x0_1hop, maxiter=200, gtol=1.0e-5)
            if not res_1hop.success and float(res_1hop.grad_norm_proj) > 1.0e-3:
                n_i = sum(1 for r in roles if r == "inactive")
                with contextlib.redirect_stdout(io.StringIO()):
                    mf = pyscf_mean_field(ints, (n_i + nelec_act[0], n_i + nelec_act[1]), "ROHF")
                res_1hop = _recover_vb_convergence(
                    vb_1hop, res_1hop, ints=ints, roles=roles, m_bl_lp=m_1hop,
                    nelec_act=nelec_act, x0_seed=vb_strict.orbitals(res_strict.x),
                    mf=mf, maxiter=200, gtol=1.0e-5,
                )
            vb_wall = time.perf_counter() - t_vb0
            rss_after_vb = get_peak_rss_mb()
            print(
                f"  [DZ 2/5] MaskedVB (9,10)->(11,11)->1hop done: E_1hop={float(res_1hop.fun):.8f} Ha "
                f"conv={bool(res_1hop.success)} wall={vb_wall:.1f}s peak_rss={rss_after_vb:.1f} MiB",
                flush=True,
            )

            # B4 state.py checkpoint round-trip verification on DZ slab
            print("  [DZ 3/5] Verifying state.py checkpoint save/load on DZ slab...", flush=True)
            Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
            we, ve = np.linalg.eigh(Ge)
            C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
            t_ck0 = time.perf_counter()
            ckpt_file = save_embedded_vb_checkpoint(
                ckpt_dir / "no_s3_dz.npz",
                ints=ints,
                roles=roles,
                masks=m_1hop,
                nelec_act=nelec_act,
                x_opt=res_1hop.x,
                energy_vb=float(res_1hop.fun),
                C_env_orth=C_env_orth,
                metadata={"system": "NO_mol_tilted_S3", "basis": "DZ", "mask_hops": 1},
            )
            ckpt = load_embedded_vb_checkpoint(ckpt_file)
            ints_re = ckpt.to_embedded_integrals(eri_storage="memmap", scratch_dir=ckpt_dir / "reload")
            try:
                mod_re = ckpt.to_masked_vb(ints=ints_re)
                e_re, _ = mod_re.energy_and_grad(ckpt.x_opt)
            finally:
                ints_re.close()
            ckpt_diff = abs(float(e_re) - float(res_1hop.fun))
            if ckpt_diff > 1.0e-12:
                raise RuntimeError(f"DZ checkpoint round-trip mismatch: {ckpt_diff}")
            ckpt_wall = time.perf_counter() - t_ck0
            # Remove DZ checkpoint artifacts before proceeding to peak RSS check cleanly
            for f in ckpt_dir.glob("*"):
                if f.is_file():
                    f.unlink()

            print("  [DZ 4/5] Building S1 slab PDFT context (grid_level=4)...", flush=True)
            all_z = [int(_atomic_num(a)) for a in all_atoms]
            all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
            coul_fn = lambda D_mat: pyscf_jk_from_ctx(s_dz["pyscf_ctx_ab"], D_mat)[0]
            t_ctx0 = time.perf_counter()
            slab_ctx = build_frozen_slab_pdft_context(
                ab_ints,
                ints,
                C_env_orth,
                ints.L_backproj,
                all_z,
                all_xyz,
                coulomb_eval_fn=coul_fn,
                grid_level=4,
                grid_prune="nwchem_prune",
                radii_adjust="treutler",
                cache_ao_grid=True,
                ao_cache_max_mb=1024.0,
                allow_ao_cache_memmap=True,
                scratch_dir=grid_scratch,
            )
            ctx_wall = time.perf_counter() - t_ctx0
            if slab_ctx.ao_cache is not None:
                ao_cache_mb = float(slab_ctx.ao_cache.memory_mb)
                ao_cache_mode = str(slab_ctx.ao_cache.storage_mode)
            rss_after_ctx = get_peak_rss_mb()
            print(
                f"  [DZ 4/5] slab_ctx done: n_g={slab_ctx.grid.n_points} ao_cache={ao_cache_mode} "
                f"({ao_cache_mb:.1f} MiB) wall={ctx_wall:.1f}s peak_rss={rss_after_ctx:.1f} MiB",
                flush=True,
            )

            slab_cfg = MaskedTrustRegionConfig(
                max_iter=15,
                etol=1.0e-6,
                gtol=1.0e-4,
                ttol=1.0e-4,
                trust_radius=0.10,
                trust_radius_max=0.25,
                denom_min=0.0,
                t_max=1.0e9,
                max_ref_rise_ha=0.50,
                max_orb_rotation_rad=0.50,
                min_ci_overlap=0.70,
                use_diag_precond=True,
                diag_hess_floor=0.10,
                use_lbfgs=True,
                lbfgs_memory=8,
            )
            print("  [DZ 5/5] Running 1-hop OO-MC-PDFT (ftPBE) + PR #84 EDA...", flush=True)
            try:
                oo_res = optimize_mc_pdft_orbitals(
                    vb_1hop,
                    res_1hop.x,
                    functional="ftpbe",
                    slab_ctx=slab_ctx,
                    trust_config=slab_cfg,
                    is_slab=True,
                    ci_tol=1.0e-6,
                    z_tol=1.0e-4,
                    r2_cutoff_exp=50.0,
                    record_timing_breakdown=True,
                    fci_n_threads=1,
                    adaptive_ci_tol=True,
                    n_ritz_recycle=6,
                    use_fortran_kernel=True,
                )
            finally:
                slab_ctx.close()

            tw = compute_lowdin_tail_weights(
                ints.S, vb_1hop.orbitals(oo_res.x_opt), m_strict, roles, is_core, mask_hops=1
            )
            mp_dict = oo_res.mc_pdft_result.to_dict()
            oo_sum = oo_res.summary_dict()
            oo_sum["tail_weights"] = tw
            mp_dict["orbital_optimization"] = oo_sum
            pseudo_state = {
                "title": "NO_mol_tilted_S3 (DZ)",
                "total_energy": float(res_1hop.fun),
                "mask_hops": 1,
                "tail_weights": tw,
                "mc_pdft": mp_dict,
            }
            atom_ids = [a.id for a in all_atoms]
            eda = decompose_corrected_vb_energy(
                pseudo_state,
                atom_ids=atom_ids,
                n_active_atoms=6,
                system_name="NO_mol_tilted_S3 (DZ)",
            )
        finally:
            ints.close()

        leftover_emb = list(emb_scratch.iterdir()) if emb_scratch.exists() else []
        leftover_grid = list(grid_scratch.iterdir()) if grid_scratch.exists() else []
        if leftover_emb or leftover_grid:
            raise RuntimeError(f"Scratch files not cleaned up: emb={leftover_emb}, grid={leftover_grid}")

        peak_rss_mb = get_peak_rss_mb()
        peak_rss_gb = peak_rss_mb / 1024.0
        total_wall = time.perf_counter() - t_total0
        print(
            f"  [DZ DONE] E_OO={eda['sum_rule']['total_ha']:.8f} Ha iters={oo_res.n_iter} "
            f"stop={oo_res.stop_reason} peak_rss={peak_rss_mb:.1f} MiB ({peak_rss_gb:.3f} GiB) "
            f"wall={total_wall:.1f}s",
            flush=True,
        )
        return {
            "system": "NO_mol_tilted_S3",
            "basis": "DZ",
            "nao_full": int(s_dz["n_total_ao"]),
            "nao_act": int(s_dz["n_act_ao"]),
            "active_space": "CAS(11,11)",
            "eri_storage": "memmap",
            "eri_disk_mb": disk_eri_mb,
            "ao_cache_storage": ao_cache_mode,
            "ao_cache_disk_mb": ao_cache_mb,
            "zero_leftover_scratch": True,
            "checkpoint_roundtrip_abs_diff_ha": float(ckpt_diff),
            "checkpoint_wall_s": float(ckpt_wall),
            "e_vb_strict_ha": float(res_strict.fun),
            "vb_strict_grad_norm_proj": float(res_strict.grad_norm_proj),
            "e_vb_1hop_ha": float(res_1hop.fun),
            "vb_1hop_grad_norm_proj": float(res_1hop.grad_norm_proj),
            "vb_converged": bool(res_1hop.success),
            "e_pdft_0_ha": float(oo_res.e_pdft_0_ha),
            "e_pdft_final_ha": float(oo_res.e_pdft_final_ha),
            "delta_e_oo_mha": float(oo_res.delta_e_oo_mha),
            "oo_n_iter": int(oo_res.n_iter),
            "oo_converged": bool(oo_res.converged),
            "oo_stop_reason": str(oo_res.stop_reason),
            "grad_final_norm_l2": float(oo_res.grad_final_norm_l2),
            "tail_weights": tw,
            "eda_sum_rule": eda["sum_rule"],
            "eda_e_ot_atom_sum_residual_ha": float(eda["e_ot_atom_sum_residual_ha"]),
            "timings_s": {
                "sto_ng_ao_integrals": float(s_dz["ao_wall_s"]),
                "embed_streaming_memmap": float(s_dz["embed_wall_s"]),
                "masked_vb_total": float(vb_wall),
                "checkpoint_roundtrip": float(ckpt_wall),
                "slab_pdft_context": float(ctx_wall),
                "oo_mc_pdft": float(oo_res.wall_time_s),
                "end_to_end_total": float(total_wall),
            },
            "rss_mib": {
                "after_embed": float(rss_after_embed),
                "after_masked_vb": float(rss_after_vb),
                "after_slab_ctx": float(rss_after_ctx),
                "peak_total": float(peak_rss_mb),
            },
            "peak_rss_gb": float(peak_rss_gb),
            "within_8gb_rss_gate": bool(peak_rss_gb <= 8.0),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Track B (Stage B-1: B1+B4) out-of-core ERI & DZ slab acceptance.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dz-only", action="store_true", help="Run only DZ slab acceptance and print JSON result to stdout.")
    args = parser.parse_args()

    if args.dz_only:
        res = run_dz_slab_acceptance()
        print("__DZ_JSON_BEGIN__")
        print(json.dumps(res))
        print("__DZ_JSON_END__")
        return 0 if res["within_8gb_rss_gate"] else 2

    print("=== Track B (Stage B-1) Benchmark & Acceptance Suite ===", flush=True)
    parity_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="phatpsy_trackb_par_") as td:
        td_path = Path(td)
        h2o = build_block_a_deck("H2O", "DZ", 1.809)
        parity_rows.append(_measure_molecule_parity("H2O_DZ", h2o, td_path / "h2o"))

        eo = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_localized_vb.yaml")
        eo.control.default_basis = "DZ"
        for a in eo.geometry:
            a.basis = "DZ"
        parity_rows.append(_measure_molecule_parity("EO_DZ", eo, td_path / "eo"))

        ts1 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml")
        ts1.control.default_basis = "DZ"
        for a in ts1.geometry:
            a.basis = "DZ"
        parity_rows.append(_measure_molecule_parity("TS1_DZ", ts1, td_path / "ts1"))

        sz_row = _run_sz_slab_parity(td_path / "sz")

    for r in parity_rows:
        print(
            f"  [parity {r['system']}] dE_vb={r['abs_diff_e_vb_ha']:.2e} "
            f"dE_pdft={r['abs_diff_e_pdft_ha']:.2e} dg_pdft={r['max_diff_g_pdft_proj_amb']:.2e}",
            flush=True,
        )
    print(
        f"  [parity {sz_row['system']}] dE_vb={sz_row['abs_diff_e_vb_ha']:.2e} "
        f"dE_pdft={sz_row['abs_diff_e_pdft_ha']:.2e} ckpt_dE={sz_row['checkpoint_abs_diff_e_vb_ha']:.2e}",
        flush=True,
    )

    print("\n=== Spawning Dedicated Subprocess for DZ NO_mol_tilted_S3 (nao_full=410, nao_act=140) ===", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), "--dz-only"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dz_lines: List[str] = []
    json_lines: List[str] = []
    in_json = False
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        if line == "__DZ_JSON_BEGIN__":
            in_json = True
            continue
        if line == "__DZ_JSON_END__":
            in_json = False
            continue
        if in_json:
            json_lines.append(line)
        else:
            dz_lines.append(line)
            print(line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"DZ acceptance subprocess failed with rc={rc}")
    dz_res = json.loads("\n".join(json_lines).strip())

    payload = {
        "metadata": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "git_head": _git_head(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "threads_env": {
                k: os.environ.get(k)
                for k in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "parity_tolerance_ha": 1.0e-12,
        "molecular_dz_parity": parity_rows,
        "sz_slab_parity_and_checkpoint": sz_row,
        "dz_slab_acceptance": dz_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote Track B dataset to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
