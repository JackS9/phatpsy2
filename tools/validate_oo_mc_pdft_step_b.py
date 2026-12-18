"""Step B OO-MC-PDFT validation matrix runner (``data/diagnostics/oo_mc_pdft_step_b.json``).

Executes iterative masked OO-MC-PDFT optimization across:
  - Step-size economics ablation on ``EO DZ`` (``ftPBE``: steepest descent vs diag-Fock vs diag-Fock + Riemannian L-BFGS),
  - Block (b) ``EO -> TS1 -> BIRAD -> TS2 -> AA`` (``DZ`` + ``DZP``, 10 entries, primary ``ftPBE``, both VB and delocalized CAS OO references, plus diagnostic ``OO-tPBE`` on ``EO/TS1``),
  - Block (e) conjugated ``butadiene`` and ``benzene`` (``DZ``, ``ftPBE``),
  - Block (d) embedded slab ``NO_mol_tilted_S3`` (``SZ``, Option J1 S1, ``ftPBE``, ``grid_level=4``).

Pins ``THREADS=1`` for determinism and leaves all frozen datasets strictly read-only.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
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
    BLOCK_B_ORDER,
    BLOCK_B_SPECS,
    BLOCK_E_ORDER,
    HARTREE_TO_KCAL,
    HARTREE_TO_MHA,
    _atomic_num,
    _build_block_e_system,
    _build_general_vb_setup,
    _recover_vb_convergence,
    _solve_subspace_lowest,
    build_sto6g_integrals,
    pin_single_thread_env,
)
from phatpsy.localized_vb import MaskedVB, orthonormal_mo_guess, pyscf_mean_field
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    STO6GAOEvaluator,
    build_molecular_grid,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import CalculationDeck
from tools.run_oo_mc_pdft_step_a import _build_no_tilted_s3_slab

STAGE2B_JSON = REPO_ROOT / "data/diagnostics/mc_pdft_validation.json"
OUT_PATH = REPO_ROOT / "data/diagnostics/oo_mc_pdft_step_b.json"
DEFAULT_SLAB_CACHE = Path(
    "/Users/jacksmith/.gemini/antigravity/brain/c0aa1d3b-44ab-4745-9003-27052b9c5446/scratch/no_tilted_s3_xopt.npz"
)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _solve_block_b_vb_and_deloc(
    path_point: str, basis: str, *, include_deloc: bool = True
) -> Dict[str, Any]:
    """Build converged ``MaskedVB`` and optionally delocalized ``CASSCF``-seeded models for Block (b)."""
    from pyscf import mcscf

    spec = BLOCK_B_SPECS[path_point]
    deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    az = [int(_atomic_num(a)) for a in atoms]
    axyz = [[float(c) for c in a.xyz] for a in atoms]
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
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=600, gtol=1.0e-6)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=600, gtol=1.0e-6,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)

    deloc_model = None
    x_cas = None
    if include_deloc:
        deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
        deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=600, gtol=1.0e-6)
        Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
        with contextlib.redirect_stdout(io.StringIO()):
            mc = mcscf.CASSCF(mf, n_a, nelec_act)
            mc.verbose = 0
            mc.conv_tol = 1.0e-10
            mc.conv_tol_grad = 1.0e-7
            mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        x_cas = deloc_model.pack([mo_c[:, p] for p in range(n_i + n_a)])

    return {
        "vb_model": vb_model,
        "x_vb": vb_res.x,
        "deloc_model": deloc_model,
        "x_cas": x_cas,
        "atom_z": az,
        "atom_xyz": axyz,
        "grid": build_molecular_grid(az, axyz, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler"),
        "evaluator": STO6GAOEvaluator(ints.basis, n_prim=6),
    }


def _solve_block_e_vb_and_deloc(
    system: str, basis: str, *, include_deloc: bool = True
) -> Dict[str, Any]:
    """Build converged ``MaskedVB`` and delocalized ``CASSCF``-seeded ``MaskedVB`` models for Block (e)."""
    from pyscf import mcscf

    atoms, core_atoms, sigma_bonds, pi_bonds = _build_block_e_system(system)
    az = [int(_atomic_num(a)) for a in atoms]
    axyz = [[float(c) for c in a.xyz] for a in atoms]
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

    m_vb: List[np.ndarray] = []
    x0_seed: List[np.ndarray] = []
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
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=600, gtol=1.0e-6)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model, vb_res, ints=ints, roles=roles, m_bl_lp=m_vb,
            nelec_act=nelec_act, x0_seed=x0_seed, mf=mf, maxiter=600, gtol=1.0e-6,
        )
    vb_orbs = vb_model.orbitals(vb_res.x)

    deloc_model = None
    x_cas = None
    if include_deloc:
        deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
        deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=600, gtol=1.0e-6)
        Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))
        with contextlib.redirect_stdout(io.StringIO()):
            mc = mcscf.CASSCF(mf, n_a, nelec_act)
            mc.verbose = 0
            mc.conv_tol = 1.0e-10
            mc.conv_tol_grad = 1.0e-7
            mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        x_cas = deloc_model.pack([mo_c[:, p] for p in range(n_i + n_a)])

    return {
        "vb_model": vb_model,
        "x_vb": vb_res.x,
        "deloc_model": deloc_model,
        "x_cas": x_cas,
        "atom_z": az,
        "atom_xyz": axyz,
        "grid": build_molecular_grid(az, axyz, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler"),
        "evaluator": STO6GAOEvaluator(ints.basis, n_prim=6),
    }


def _mol_trust_cfg(max_iter: int = 60, *, use_diag: bool = True, use_lbfgs: bool = True) -> MaskedTrustRegionConfig:
    return MaskedTrustRegionConfig(
        max_iter=max_iter,
        etol=1.0e-6,
        gtol=1.0e-4,
        ttol=1.0e-4,
        trust_radius=0.10,
        trust_radius_max=0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.25,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.70,
        use_diag_precond=use_diag,
        diag_hess_floor=0.10,
        use_lbfgs=use_lbfgs,
        lbfgs_memory=8,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OO-MC-PDFT Step B validation matrix (THREADS=1).")
    parser.add_argument("--slab-cache", type=Path, default=DEFAULT_SLAB_CACHE)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    pin_single_thread_env()
    t_start = time.perf_counter()

    s2b_data = json.loads(STAGE2B_JSON.read_text(encoding="utf-8"))
    s2b_b = {(r["path_point"], r["basis"]): r for r in s2b_data["block_b"]}
    s2b_e = {(r["system"], r["basis"]): r for r in s2b_data["block_e"]}
    s2b_d = {r["slab_system"]: r for r in s2b_data["block_d"]}

    out: Dict[str, Any] = {
        "stage": "oo_mc_pdft_step_b",
        "primary_functional": "ftpbe",
        "diagnostic_functional": "tpbe",
        "threads_pinned": 1,
        "git_head": _git_head(),
        "machine": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "grid_level": 4,
        "grid_prune": "nwchem_prune",
        "radii_adjust": "treutler",
        "ci_tol": 1.0e-7,
        "z_tol": 1.0e-6,
        "r2_cutoff_exp": 50.0,
        "safeguards_default": _mol_trust_cfg(max_iter=60).to_dict(),
    }

    # ------------------------------------------------------------------
    # 1. Step-size economics ablation + Block (b) (10 entries + EO/TS1 tPBE)
    # ------------------------------------------------------------------
    block_b_rows: List[Dict[str, Any]] = []
    step_econ: Dict[str, Any] = {}
    print("=== Step B Block (b) (EO -> TS1 -> BIRAD -> TS2 -> AA, DZ & DZP) ===", flush=True)

    for basis in ("DZ", "DZP"):
        for pt in BLOCK_B_ORDER:
            ctx = _solve_block_b_vb_and_deloc(pt, basis)
            ref2b = s2b_b[(pt, basis)]
            cas2b_ftpbe = float(ref2b["ftpbe"]["casscf"]["energy_ha"])
            vb2b_ftpbe = float(ref2b["ftpbe"]["vb"]["energy_ha"])

            if pt == "EO" and basis == "DZ":
                print("  [econ] Running EO DZ step-size economics comparison...", flush=True)
                oo_sd = optimize_mc_pdft_orbitals(
                    ctx["vb_model"], ctx["x_vb"], functional="ftpbe",
                    evaluator=ctx["evaluator"], grid=ctx["grid"],
                    atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                    trust_config=_mol_trust_cfg(max_iter=5, use_diag=False, use_lbfgs=False),
                    ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                )
                oo_diag = optimize_mc_pdft_orbitals(
                    ctx["vb_model"], ctx["x_vb"], functional="ftpbe",
                    evaluator=ctx["evaluator"], grid=ctx["grid"],
                    atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                    trust_config=_mol_trust_cfg(max_iter=10, use_diag=True, use_lbfgs=False),
                    ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                )
                step_econ["steepest"] = oo_sd.summary_dict()
                step_econ["diag_only"] = oo_diag.summary_dict()
                print(
                    f"    steepest(5it): dE={oo_sd.delta_e_oo_mha:+.2f}mHa steps={[round(h['step_norm'],4) for h in oo_sd.history]} "
                    f"rejs={[h['reject_reasons'] for h in oo_sd.history]}",
                    flush=True,
                )
                print(
                    f"    diag_only(10it): dE={oo_diag.delta_e_oo_mha:+.2f}mHa steps={[round(h['step_norm'],4) for h in oo_diag.history]}",
                    flush=True,
                )

            oo_vb = optimize_mc_pdft_orbitals(
                ctx["vb_model"], ctx["x_vb"], functional="ftpbe",
                evaluator=ctx["evaluator"], grid=ctx["grid"],
                atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
            )
            oo_cas = optimize_mc_pdft_orbitals(
                ctx["deloc_model"], ctx["x_cas"], functional="ftpbe",
                evaluator=ctx["evaluator"], grid=ctx["grid"],
                atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
            )

            if pt == "EO" and basis == "DZ":
                step_econ["diag_lbfgs"] = oo_vb.summary_dict()

            loc_vs_unrel = float((oo_vb.e_pdft_final_ha - cas2b_ftpbe) * HARTREE_TO_MHA)
            loc_vs_oo_cas = float((oo_vb.e_pdft_final_ha - oo_cas.e_pdft_final_ha) * HARTREE_TO_MHA)
            row: Dict[str, Any] = {
                "path_point": pt,
                "basis": basis,
                "stage2b_ftpbe_vb_ha": vb2b_ftpbe,
                "stage2b_ftpbe_cas_ha": cas2b_ftpbe,
                "stage2b_ftpbe_loc_mha": float((vb2b_ftpbe - cas2b_ftpbe) * HARTREE_TO_MHA),
                "oo_ftpbe_vb": oo_vb.summary_dict(),
                "oo_ftpbe_cas": oo_cas.summary_dict(),
                "delta_e_loc_vs_unrelaxed_cas_mha": loc_vs_unrel,
                "delta_e_loc_vs_oo_cas_mha": loc_vs_oo_cas,
            }

            if pt in ("EO", "TS1"):
                cas2b_tpbe = float(ref2b["tpbe"]["casscf"]["energy_ha"])
                vb2b_tpbe = float(ref2b["tpbe"]["vb"]["energy_ha"])
                oo_tvb = optimize_mc_pdft_orbitals(
                    ctx["vb_model"], ctx["x_vb"], functional="tpbe",
                    evaluator=ctx["evaluator"], grid=ctx["grid"],
                    atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                    trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                    ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                )
                oo_tcas = optimize_mc_pdft_orbitals(
                    ctx["deloc_model"], ctx["x_cas"], functional="tpbe",
                    evaluator=ctx["evaluator"], grid=ctx["grid"],
                    atom_z=ctx["atom_z"], atom_xyz=ctx["atom_xyz"],
                    trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
                    ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
                )
                row["stage2b_tpbe_vb_ha"] = vb2b_tpbe
                row["stage2b_tpbe_cas_ha"] = cas2b_tpbe
                row["stage2b_tpbe_loc_mha"] = float((vb2b_tpbe - cas2b_tpbe) * HARTREE_TO_MHA)
                row["oo_tpbe_vb"] = oo_tvb.summary_dict()
                row["oo_tpbe_cas"] = oo_tcas.summary_dict()
                row["tpbe_loc_vs_unrelaxed_cas_mha"] = float((oo_tvb.e_pdft_final_ha - cas2b_tpbe) * HARTREE_TO_MHA)
                row["tpbe_loc_vs_oo_cas_mha"] = float((oo_tvb.e_pdft_final_ha - oo_tcas.e_pdft_final_ha) * HARTREE_TO_MHA)

            block_b_rows.append(row)
            print(
                f"  [b] {pt:5s} {basis:3s}: "
                f"dE_OO(VB)={oo_vb.delta_e_oo_mha:+.2f}mHa  "
                f"dE_OO(CAS)={oo_cas.delta_e_oo_mha:+.2f}mHa  "
                f"loc_2b={row['stage2b_ftpbe_loc_mha']:.2f} -> vs_unrel={loc_vs_unrel:+.2f} / vs_ooCAS={loc_vs_oo_cas:+.2f} mHa  "
                f"rot={oo_vb.drift_metrics['max_orb_rotation_rad']:.3f}  stop={oo_vb.stop_reason} ({oo_vb.n_iter}it, {oo_vb.wall_time_s:.1f}s)",
                flush=True,
            )

    # Barrier summary (EO -> TS1, DZ and DZP)
    by_b = {(r["path_point"], r["basis"]): r for r in block_b_rows}
    barriers: Dict[str, Any] = {}
    for basis in ("DZ", "DZP"):
        eo = by_b[("EO", basis)]
        ts1 = by_b[("TS1", basis)]
        b_2b_vb_f = (ts1["stage2b_ftpbe_vb_ha"] - eo["stage2b_ftpbe_vb_ha"]) * HARTREE_TO_KCAL
        b_2b_cas_f = (ts1["stage2b_ftpbe_cas_ha"] - eo["stage2b_ftpbe_cas_ha"]) * HARTREE_TO_KCAL
        b_oo_vb_f = (ts1["oo_ftpbe_vb"]["e_pdft_final_ha"] - eo["oo_ftpbe_vb"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL
        b_oo_cas_f = (ts1["oo_ftpbe_cas"]["e_pdft_final_ha"] - eo["oo_ftpbe_cas"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL

        b_2b_vb_t = (ts1["stage2b_tpbe_vb_ha"] - eo["stage2b_tpbe_vb_ha"]) * HARTREE_TO_KCAL
        b_2b_cas_t = (ts1["stage2b_tpbe_cas_ha"] - eo["stage2b_tpbe_cas_ha"]) * HARTREE_TO_KCAL
        b_oo_vb_t = (ts1["oo_tpbe_vb"]["e_pdft_final_ha"] - eo["oo_tpbe_vb"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL
        b_oo_cas_t = (ts1["oo_tpbe_cas"]["e_pdft_final_ha"] - eo["oo_tpbe_cas"]["e_pdft_final_ha"]) * HARTREE_TO_KCAL

        barriers[basis] = {
            "ftpbe": {
                "stage2b_vb_kcal": b_2b_vb_f,
                "stage2b_cas_kcal": b_2b_cas_f,
                "stage2b_col_a_gap_kcal": b_2b_vb_f - b_2b_cas_f,
                "oo_vb_kcal": b_oo_vb_f,
                "oo_cas_kcal": b_oo_cas_f,
                "col_a_gap_vs_unrelaxed_cas_kcal": b_oo_vb_f - b_2b_cas_f,
                "col_a_gap_vs_oo_cas_kcal": b_oo_vb_f - b_oo_cas_f,
            },
            "tpbe_diag": {
                "stage2b_vb_kcal": b_2b_vb_t,
                "stage2b_cas_kcal": b_2b_cas_t,
                "stage2b_col_a_gap_kcal": b_2b_vb_t - b_2b_cas_t,
                "oo_vb_kcal": b_oo_vb_t,
                "oo_cas_kcal": b_oo_cas_t,
                "col_a_gap_vs_unrelaxed_cas_kcal": b_oo_vb_t - b_2b_cas_t,
                "col_a_gap_vs_oo_cas_kcal": b_oo_vb_t - b_oo_cas_t,
            },
        }
        print(
            f"  [barrier {basis}] ftPBE ColB: 2b={b_2b_vb_f:.2f} -> OO={b_oo_vb_f:.2f} (OO-CAS={b_oo_cas_f:.2f}) kcal/mol | "
            f"ColA gap: 2b={b_2b_vb_f-b_2b_cas_f:+.2f} -> vs_ooCAS={b_oo_vb_f-b_oo_cas_f:+.2f}",
            flush=True,
        )

    out["step_size_economics"] = step_econ
    out["block_b"] = block_b_rows
    out["block_b_barriers"] = barriers
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [checkpoint] saved Block (b) to {args.output}", flush=True)

    # ------------------------------------------------------------------
    # 2. Block (e): butadiene & benzene DZ (ftPBE)
    # ------------------------------------------------------------------
    block_e_rows: List[Dict[str, Any]] = []
    print("\n=== Step B Block (e) (butadiene, benzene DZ, ftPBE) ===", flush=True)
    for sys_name in BLOCK_E_ORDER:
        ctx_e = _solve_block_e_vb_and_deloc(sys_name, "DZ")
        ref2b_e = s2b_e[(sys_name, "DZ")]
        cas2b_e = float(ref2b_e["ftpbe"]["casscf"]["energy_ha"])
        vb2b_e = float(ref2b_e["ftpbe"]["vb"]["energy_ha"])

        oo_evb = optimize_mc_pdft_orbitals(
            ctx_e["vb_model"], ctx_e["x_vb"], functional="ftpbe",
            evaluator=ctx_e["evaluator"], grid=ctx_e["grid"],
            atom_z=ctx_e["atom_z"], atom_xyz=ctx_e["atom_xyz"],
            trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
            ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
        )
        oo_ecas = optimize_mc_pdft_orbitals(
            ctx_e["deloc_model"], ctx_e["x_cas"], functional="ftpbe",
            evaluator=ctx_e["evaluator"], grid=ctx_e["grid"],
            atom_z=ctx_e["atom_z"], atom_xyz=ctx_e["atom_xyz"],
            trust_config=_mol_trust_cfg(max_iter=60, use_diag=True, use_lbfgs=True),
            ci_tol=1.0e-7, z_tol=1.0e-6, r2_cutoff_exp=50.0,
        )
        loc_e_unrel = float((oo_evb.e_pdft_final_ha - cas2b_e) * HARTREE_TO_MHA)
        loc_e_oo = float((oo_evb.e_pdft_final_ha - oo_ecas.e_pdft_final_ha) * HARTREE_TO_MHA)
        block_e_rows.append({
            "system": sys_name,
            "basis": "DZ",
            "stage2b_ftpbe_vb_ha": vb2b_e,
            "stage2b_ftpbe_cas_ha": cas2b_e,
            "stage2b_ftpbe_loc_mha": float((vb2b_e - cas2b_e) * HARTREE_TO_MHA),
            "oo_ftpbe_vb": oo_evb.summary_dict(),
            "oo_ftpbe_cas": oo_ecas.summary_dict(),
            "delta_e_loc_vs_unrelaxed_cas_mha": loc_e_unrel,
            "delta_e_loc_vs_oo_cas_mha": loc_e_oo,
        })
        print(
            f"  [e] {sys_name:10s} DZ: dE_OO(VB)={oo_evb.delta_e_oo_mha:+.2f}mHa  "
            f"loc_2b={((vb2b_e-cas2b_e)*HARTREE_TO_MHA):.2f} -> vs_unrel={loc_e_unrel:+.2f} / vs_ooCAS={loc_e_oo:+.2f} mHa  "
            f"rot={oo_evb.drift_metrics['max_orb_rotation_rad']:.3f}  stop={oo_evb.stop_reason} ({oo_evb.n_iter}it, {oo_evb.wall_time_s:.1f}s)",
            flush=True,
        )
    out["block_e"] = block_e_rows
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [checkpoint] saved Block (e) to {args.output}", flush=True)

    # ------------------------------------------------------------------
    # 3. Block (d) Slab: NO_mol_tilted_S3 (SZ, Option J1 S1, ftPBE)
    # ------------------------------------------------------------------
    print("\n=== Step B Block (d) Slab (NO_mol_tilted_S3 SZ, Option J1 S1, ftPBE) ===", flush=True)
    cache_path = args.slab_cache if (args.slab_cache and args.slab_cache.is_file()) else None
    slab_info = _build_no_tilted_s3_slab(grid_level=4, xopt_cache_path=cache_path)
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
    oo_slab = optimize_mc_pdft_orbitals(
        slab_info["model"],
        slab_info["x_opt"],
        functional="ftpbe",
        slab_ctx=slab_info["slab_ctx"],
        trust_config=slab_cfg,
        is_slab=True,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        r2_cutoff_exp=50.0,
    )
    ref2b_d = s2b_d["NO_mol_tilted_S3"]["s1"]["ftpbe"]
    cas2b_d = float(ref2b_d["casscf"]["energy_ha"])
    vb2b_d = float(ref2b_d["vb"]["energy_ha"])
    cold_grad_s = float(oo_slab.wall_time_s - sum(h.get("iter_wall_time_s", 0.0) for h in oo_slab.history))
    mean_iter_s = (
        float(sum(h.get("iter_wall_time_s", 0.0) for h in oo_slab.history) / max(len(oo_slab.history), 1))
        if oo_slab.history
        else cold_grad_s
    )
    out["block_d_slab"] = {
        "slab_system": "NO_mol_tilted_S3",
        "basis": "SZ",
        "slab_mode": "s1",
        "option_j1_setup_wall_s": float(slab_info["slab_ctx"].setup_wall_time_s),
        "cold_iter0_grad_wall_s": cold_grad_s,
        "mean_iter_wall_s": mean_iter_s,
        "stage2b_ftpbe_vb_ha": vb2b_d,
        "stage2b_ftpbe_cas_ha": cas2b_d,
        "stage2b_ftpbe_loc_mha": float((vb2b_d - cas2b_d) * HARTREE_TO_MHA),
        "delta_e_loc_vs_unrelaxed_cas_mha": float((oo_slab.e_pdft_final_ha - cas2b_d) * HARTREE_TO_MHA),
        "oo_ftpbe_vb": oo_slab.summary_dict(),
    }
    print(
        f"  [d] NO_mol_tilted_S3: setup={slab_info['slab_ctx'].setup_wall_time_s:.1f}s  "
        f"cold0={cold_grad_s:.1f}s  mean_iter={mean_iter_s:.1f}s  "
        f"dE_OO={oo_slab.delta_e_oo_mha:+.2f}mHa  loc_vs_2bCAS={out['block_d_slab']['delta_e_loc_vs_unrelaxed_cas_mha']:+.2f}mHa  "
        f"rot={oo_slab.drift_metrics['max_orb_rotation_rad']:.3f}  stop={oo_slab.stop_reason} ({oo_slab.n_iter}it)",
        flush=True,
    )

    out["total_wall_time_s"] = float(time.perf_counter() - t_start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {args.output} ({out['total_wall_time_s']:.1f}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
