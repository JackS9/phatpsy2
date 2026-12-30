"""Dedicated PySCF 2.15.1 parity rerun harness.

Executes PySCF parity bridge, MC-PDFT component oracles, OO-MC-PDFT end-to-end
and state-specific oracle cases, and same-machine invariants, writing a
structured report to ``data/diagnostics/pyscf_2_15_1_parity_rerun.json``.

Every individual case records:
  - exact ``pyscf_version``
  - exact 40-char ``phatpsy_commit``
  - ``category`` and ``tolerance_class`` (``cross_backend`` vs ``same_machine_invariant``)
  - ``tolerance``, ``measured_delta``, ``passed``, and numerical payloads.

Combination contract C1 is strictly enforced: OO-MC-PDFT and OO-PT2 are never summed.
"""
from __future__ import annotations

import argparse
import ast
import datetime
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
    BLOCK_B_ORDER,
    HARTREE_TO_KCAL,
    _atomic_num,
    _build_general_vb_setup,
    _resolve_active_atoms,
    build_block_a_deck,
    build_sto6g_integrals,
    pin_single_thread_env,
)
from phatpsy.embedding import embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import retract_masked_step
from phatpsy.mc_pdft import (
    MolecularGrid,
    STO6GAOEvaluator,
    _ActiveCASCIZVectorEngine,
    _prepare_cas_and_grid_state,
    build_frozen_slab_pdft_context,
    build_molecular_grid,
    compute_mc_pdft_orbital_gradient,
    eval_pbe_xc_spin,
    eval_pbe_xc_spin_vxc,
    evaluate_mc_pdft,
    evaluate_mc_pdft_at_x,
    evaluate_mc_pdft_embedded,
    integrate_ontop_energy,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, ControlConfig
from phatpsy.vb_driver import atom_basis, run_localized_vb
from tools.benchmark_pyscf_bridge import run_pyscf_parity_suite
from tools.validate_oo_mc_pdft_step_b import _solve_block_b_vb_and_deloc

DEFAULT_OUT = REPO_ROOT / "data/diagnostics/pyscf_2_15_1_parity_rerun.json"
BRIDGE_BASELINE = REPO_ROOT / "data/validation_baselines/pyscf_parity.json"
DEFAULTS_BASELINE = REPO_ROOT / "data/diagnostics/oo_mc_pdft_defaults.json"


def _resolve_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return exact 40-char HEAD commit SHA, never 'unknown'."""
    for git_bin in ("git", "/Library/Developer/CommandLineTools/usr/bin/git"):
        try:
            out = subprocess.check_output(
                [git_bin, "rev-parse", "HEAD"],
                cwd=repo_root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if len(out) == 40 and all(c in "0123456789abcdef" for c in out):
                return out
        except Exception:
            continue

    # Pure-Python fallback supporting standard .git dir and linked worktree files
    dot_git = repo_root / ".git"
    if dot_git.is_file():
        content = dot_git.read_text(encoding="utf-8").strip()
        if content.startswith("gitdir:"):
            gitdir = Path(content.split("gitdir:", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
        else:
            raise RuntimeError(f"Unrecognized .git file format: {content!r}")
    else:
        gitdir = dot_git

    head_text = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    if len(head_text) == 40 and all(c in "0123456789abcdef" for c in head_text):
        return head_text
    if head_text.startswith("ref:"):
        ref_name = head_text.split("ref:", 1)[1].strip()
        for base in (gitdir,):
            ref_file = base / ref_name
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8").strip()
        commondir_file = gitdir / "commondir"
        if commondir_file.is_file():
            commondir = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
            ref_file = commondir / ref_name
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8").strip()
            packed = commondir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref_name:
                        return parts[0]
    raise RuntimeError(f"Could not resolve HEAD SHA from {repo_root}")


def _central_fd_4pt(fn, x0: np.ndarray, q_dir: np.ndarray, model: MaskedVB, ts, h: float = 1.0e-5) -> float:
    e_p1 = fn(model.retract_xi(x0, h * q_dir, tangent=ts))
    e_m1 = fn(model.retract_xi(x0, -h * q_dir, tangent=ts))
    e_p2 = fn(model.retract_xi(x0, 2.0 * h * q_dir, tangent=ts))
    e_m2 = fn(model.retract_xi(x0, -2.0 * h * q_dir, tangent=ts))
    return float((-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * h))


def _make_case(
    case_id: str,
    category: str,
    tolerance_class: str,
    pyscf_version: str,
    phatpsy_commit: str,
    tolerance: Dict[str, Any],
    measured_delta: Dict[str, Any],
    passed: bool,
    values: Dict[str, Any],
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "case_id": case_id,
        "category": category,
        "tolerance_class": tolerance_class,
        "pyscf_version": pyscf_version,
        "phatpsy_commit": phatpsy_commit,
        "tolerance": tolerance,
        "measured_delta": measured_delta,
        "passed": bool(passed),
        "values": values,
    }
    if notes is not None:
        rec["notes"] = notes
    return rec


def run_bridge_cases(
    pyscf_version: str,
    phatpsy_commit: str,
    ab_214_bridge_path: Optional[Path] = None,
    hist_bridge_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    hist_all = json.loads((hist_bridge_path or BRIDGE_BASELINE).read_text(encoding="utf-8"))
    ref_all = json.loads(ab_214_bridge_path.read_text(encoding="utf-8")) if ab_214_bridge_path else hist_all
    ref_label = "ab_2_14_0_same_commit" if ab_214_bridge_path else "historical_oct30_baseline"
    suite = run_pyscf_parity_suite(repo_root=REPO_ROOT, basis_pyscf="cc-pvdz")
    live_all = suite.to_dict()

    tol = {
        "pyscf_rhf_uhf_e_ha": 1.0e-8,
        "pyscf_ccsd_e_ha": 1.0e-8,
        "pyscf_pbe_e_ha": 1.0e-6,
        "pyscf_dipole_debye": 1.0e-4,
        "phatpsy_e_ha": 1.0e-6,
        "phatpsy_dipole_debye": 1.0e-4,
    }
    cases: List[Dict[str, Any]] = []
    for sys_k in ("N2", "CO", "H2O", "NO"):
        ref_s = ref_all["systems"][sys_k]
        hist_s = hist_all["systems"][sys_k]
        live_s = live_all["systems"][sys_k]
        deltas: Dict[str, Any] = {
            "pyscf_rhf_uhf_e_ha": float(abs(live_s["pyscf_rhf"]["total_energy"] - ref_s["pyscf_rhf"]["total_energy"])),
            "pyscf_pbe_e_ha": float(abs(live_s["pyscf_pbe"]["total_energy"] - ref_s["pyscf_pbe"]["total_energy"])),
            "pyscf_dipole_debye": float(abs(live_s["pyscf_rhf"]["dipole_magnitude_debye"] - ref_s["pyscf_rhf"]["dipole_magnitude_debye"])),
            "phatpsy_e_ha": float(abs(live_s["phatpsy"]["total_energy"] - ref_s["phatpsy"]["total_energy"])),
            "phatpsy_dipole_debye": float(abs(live_s["phatpsy"]["dipole_magnitude_debye"] - ref_s["phatpsy"]["dipole_magnitude_debye"])),
        }
        if "pyscf_ccsd" in ref_s and "pyscf_ccsd" in live_s:
            deltas["pyscf_ccsd_e_ha"] = float(abs(live_s["pyscf_ccsd"]["total_energy"] - ref_s["pyscf_ccsd"]["total_energy"]))

        hist_deltas: Dict[str, Any] = {
            "baseline_pyscf_version": hist_all.get("pyscf_version"),
            "baseline_timestamp": hist_all.get("timestamp"),
            "pyscf_rhf_uhf_e_ha": float(abs(live_s["pyscf_rhf"]["total_energy"] - hist_s["pyscf_rhf"]["total_energy"])),
            "pyscf_pbe_e_ha": float(abs(live_s["pyscf_pbe"]["total_energy"] - hist_s["pyscf_pbe"]["total_energy"])),
            "pyscf_dipole_debye": float(abs(live_s["pyscf_rhf"]["dipole_magnitude_debye"] - hist_s["pyscf_rhf"]["dipole_magnitude_debye"])),
            "phatpsy_e_ha": float(abs(live_s["phatpsy"]["total_energy"] - hist_s["phatpsy"]["total_energy"])),
            "phatpsy_dipole_debye": float(abs(live_s["phatpsy"]["dipole_magnitude_debye"] - hist_s["phatpsy"]["dipole_magnitude_debye"])),
            "attribution": (
                "Identical geometry (H2O)."
                if sys_k == "H2O"
                else "Predates Nov 9 bond-length standardization (92ae245, 7c6fb12, 5a65348) and phatpsy_scf updates."
            ),
        }
        if "pyscf_ccsd" in hist_s and "pyscf_ccsd" in live_s:
            hist_deltas["pyscf_ccsd_e_ha"] = float(abs(live_s["pyscf_ccsd"]["total_energy"] - hist_s["pyscf_ccsd"]["total_energy"]))

        passed = (
            deltas["pyscf_rhf_uhf_e_ha"] <= tol["pyscf_rhf_uhf_e_ha"]
            and deltas["pyscf_pbe_e_ha"] <= tol["pyscf_pbe_e_ha"]
            and deltas["pyscf_dipole_debye"] <= tol["pyscf_dipole_debye"]
            and deltas["phatpsy_e_ha"] <= tol["phatpsy_e_ha"]
            and deltas["phatpsy_dipole_debye"] <= tol["phatpsy_dipole_debye"]
            and deltas.get("pyscf_ccsd_e_ha", 0.0) <= tol["pyscf_ccsd_e_ha"]
        )
        cases.append(_make_case(
            case_id=f"bridge_{sys_k}_cc_pvdz",
            category="bridge",
            tolerance_class="cross_backend",
            pyscf_version=pyscf_version,
            phatpsy_commit=phatpsy_commit,
            tolerance=tol,
            measured_delta=deltas,
            passed=passed,
            values={
                "comparison_reference": ref_label,
                "reference_pyscf_version": ref_all.get("pyscf_version"),
                "reference_timestamp": ref_all.get("timestamp"),
                "live": live_s,
                "reference": ref_s,
                "historical_comparison": hist_deltas,
            },
        ))
    return cases


def run_mc_pdft_component_oracles(pyscf_version: str, phatpsy_commit: str) -> List[Dict[str, Any]]:
    from pyscf import ao2mo, fci
    from pyscf.dft import gen_grid, libxc, numint

    cases: List[Dict[str, Any]] = []

    # 1. spin_pbe_energy_vs_libxc
    rng = np.random.default_rng(7)
    n_pts = 200
    rho = 10.0 ** rng.uniform(-5.0, 1.5, n_pts)
    zeta = rng.uniform(-1.0, 1.0, n_pts)
    ra = 0.5 * rho * (1.0 + zeta)
    rb = 0.5 * rho * (1.0 - zeta)
    ga = rng.standard_normal((3, n_pts)) * rho[None, :]
    gb = rng.standard_normal((3, n_pts)) * rho[None, :]
    ex_np, ec_np = eval_pbe_xc_spin(ra, rb, ga, gb)
    rho_a_in = np.vstack([ra, ga])
    rho_b_in = np.vstack([rb, gb])
    ex_lib, *_ = libxc.eval_xc("PBE,", (rho_a_in, rho_b_in), spin=1)
    ec_lib, *_ = libxc.eval_xc(",PBE", (rho_a_in, rho_b_in), spin=1)
    dx = float(np.max(np.abs(ex_np - ex_lib)))
    dc = float(np.max(np.abs(ec_np - ec_lib)))
    cases.append(_make_case(
        case_id="spin_pbe_energy_vs_libxc",
        category="mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"max_abs_err_ha": 1.0e-13},
        measured_delta={"max_abs_err_ex": dx, "max_abs_err_ec": dc},
        passed=(dx < 1.0e-13 and dc < 1.0e-13),
        values={"n_points": n_pts},
    ))

    # 2. spin_pbe_vxc_vs_libxc
    rng2 = np.random.default_rng(7)
    ra2 = rng2.uniform(0.01, 2.5, 48)
    rb2 = rng2.uniform(0.01, 2.5, 48)
    rb2[:8] = ra2[:8]
    ga2 = rng2.uniform(-1.5, 1.5, (3, 48))
    gb2 = rng2.uniform(-1.5, 1.5, (3, 48))
    ga2[:, :4] = 0.0
    gb2[:, :4] = 0.0
    vxc = eval_pbe_xc_spin_vxc(ra2, rb2, ga2, gb2, rho_floor=1.0e-15)
    ra2_in = np.vstack([ra2, ga2])
    rb2_in = np.vstack([rb2, gb2])
    _, vx, _, _ = libxc.eval_xc("PBE,", (ra2_in, rb2_in), spin=1, deriv=1)
    _, vc, _, _ = libxc.eval_xc(",PBE", (ra2_in, rb2_in), spin=1, deriv=1)
    vrho_ref_a = vx[0][:, 0] + vc[0][:, 0]
    vrho_ref_b = vx[0][:, 1] + vc[0][:, 1]
    vsig = vx[1] + vc[1]
    vg_ref_a = 2.0 * vsig[:, 0][None, :] * ga2 + vsig[:, 1][None, :] * gb2
    vg_ref_b = 2.0 * vsig[:, 2][None, :] * gb2 + vsig[:, 1][None, :] * ga2
    d_vr_a = float(np.max(np.abs(vxc["v_rho_a"] - vrho_ref_a)))
    d_vr_b = float(np.max(np.abs(vxc["v_rho_b"] - vrho_ref_b)))
    d_vg_a = float(np.max(np.abs(vxc["v_grad_a"] - vg_ref_a)))
    d_vg_b = float(np.max(np.abs(vxc["v_grad_b"] - vg_ref_b)))
    cases.append(_make_case(
        case_id="spin_pbe_vxc_vs_libxc",
        category="mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"max_abs_err": 1.0e-11},
        measured_delta={
            "max_abs_err_v_rho_a": d_vr_a,
            "max_abs_err_v_rho_b": d_vr_b,
            "max_abs_err_v_grad_a": d_vg_a,
            "max_abs_err_v_grad_b": d_vg_b,
        },
        passed=max(d_vr_a, d_vr_b, d_vg_a, d_vg_b) < 1.0e-11,
        values={"n_points": 48},
    ))

    # 3. sto6g_ao_eval_vs_numint_h2o_dzp
    deck = build_block_a_deck("H2O", "DZP", 1.8088)
    atoms = _resolve_active_atoms(list(deck.geometry))
    specs = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "DZP"))
        for a in atoms
    ]
    ints, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True)
    ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)
    rng3 = np.random.default_rng(42)
    pts = rng3.uniform(-2.5, 2.5, (100, 3))
    v_int, g_int = ao_eval.eval_ao_and_grad(pts)
    ao_py = numint.eval_ao(ctx.mol, pts, deriv=1)
    v_py = ao_py[0] @ ctx.ao_map
    g_py = np.einsum("dgn,nm->dgm", ao_py[1:4], ctx.ao_map)
    d_val = float(np.max(np.abs(v_int - v_py)))
    d_grd = float(np.max(np.abs(g_int - g_py)))
    cases.append(_make_case(
        case_id="sto6g_ao_eval_vs_numint_h2o_dzp",
        category="mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"max_abs_err": 1.0e-13},
        measured_delta={"max_abs_err_val": d_val, "max_abs_err_grad": d_grd},
        passed=(d_val < 1.0e-13 and d_grd < 1.0e-13),
        values={"system": "H2O", "basis": "DZP", "n_points": 100},
    ))

    # 4. grid_mc_pdft_tpbe_vs_gen_grid_h2o_dzp
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [list(a.xyz) for a in atoms]
    w_s, v_s = np.linalg.eigh(ints.S)
    X = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    _, C_e = np.linalg.eigh(X.T @ ints.h @ X)
    Ci = (X @ C_e)[:, :5]
    r_int = evaluate_mc_pdft(
        ints, atom_z, atom_xyz, Ci, np.zeros((ints.nao, 0)), np.zeros((0, 0)), np.zeros((0, 0, 0, 0)),
        functional="tpbe", grid_level=4,
    )
    g_py = gen_grid.Grids(ctx.mol)
    g_py.level = 4
    g_py.build()
    mg_py = MolecularGrid(coords=g_py.coords, weights=g_py.weights, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler")
    ot_py = integrate_ontop_energy(ao_eval, mg_py, Ci, np.zeros((ints.nao, 0)), np.zeros((0, 0)), np.zeros((0, 0, 0, 0)), functional="tpbe")
    d_ot = float(abs(r_int.e_ot_ha - ot_py["e_ot_ha"]))
    d_nelec = float(abs(r_int.n_elec_integrated - 10.0))
    cases.append(_make_case(
        case_id="grid_mc_pdft_tpbe_vs_gen_grid_h2o_dzp",
        category="mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"abs_diff_e_ot_ha": 1.0e-5, "abs_diff_n_elec": 1.0e-4},
        measured_delta={"abs_diff_e_ot_ha": d_ot, "abs_diff_n_elec": d_nelec},
        passed=(d_ot < 1.0e-5 and d_nelec < 1.0e-4),
        values={
            "e_ot_internal_ha": float(r_int.e_ot_ha),
            "e_ot_pyscf_grid_ha": float(ot_py["e_ot_ha"]),
            "n_elec_integrated": float(r_int.n_elec_integrated),
            "n_grid_internal": int(r_int.n_grid_points),
            "n_grid_pyscf": int(len(g_py.weights)),
        },
    ))

    # 5. casci_rdm12_vs_pyscf_fci
    rng4 = np.random.default_rng(42)
    fci_results = {}
    max_de = 0.0
    max_dc = 0.0
    max_d1 = 0.0
    max_d2 = 0.0
    for norb, nelec in ((4, (2, 2)), (5, (3, 2))):
        M = rng4.normal(0.0, 0.3, (norb, norb))
        h1 = 0.5 * (M + M.T)
        V = rng4.normal(0.0, 0.1, (norb, norb, norb, norb))
        eri = 0.25 * (V + V.transpose(1, 0, 2, 3) + V.transpose(0, 1, 3, 2) + V.transpose(1, 0, 3, 2))
        eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))
        e_ref, c_ref = fci.direct_spin1.kernel(h1, ao2mo.restore(8, eri, norb), norb, nelec)
        dm1_ref, dm2_ref = fci.direct_spin1.make_rdm12(c_ref, norb, nelec)
        dm2_ref_sym = 0.25 * (
            dm2_ref + dm2_ref.transpose(1, 0, 2, 3) + dm2_ref.transpose(0, 1, 3, 2) + dm2_ref.transpose(1, 0, 3, 2)
        )
        dm2_ref_sym = 0.5 * (dm2_ref_sym + dm2_ref_sym.transpose(2, 3, 0, 1))
        eng = _ActiveCASCIZVectorEngine(norb, nelec)
        e_our, c_our = eng.solve_ground_state(h1, eri)
        dm1_our, dm2_our = eng.make_rdm12(c_our)
        de = float(abs(e_our - float(e_ref)))
        dc_v = float(abs(abs(float(np.dot(c_our, c_ref.ravel()))) - 1.0))
        d1 = float(np.max(np.abs(dm1_our - dm1_ref)))
        d2 = float(np.max(np.abs(dm2_our - dm2_ref_sym)))
        max_de = max(max_de, de)
        max_dc = max(max_dc, dc_v)
        max_d1 = max(max_d1, d1)
        max_d2 = max(max_d2, d2)
        fci_results[f"CAS({sum(nelec)},{norb})"] = {
            "e_internal_ha": float(e_our),
            "e_pyscf_ha": float(e_ref),
            "abs_de_ha": de,
            "c_overlap_err": dc_v,
            "max_dm1_err": d1,
            "max_dm2_err": d2,
        }
    cases.append(_make_case(
        case_id="casci_rdm12_vs_pyscf_fci",
        category="mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"abs_de_ha": 1.0e-11, "c_overlap_err": 1.0e-10, "max_dm1_err": 1.0e-11, "max_dm2_err": 1.0e-11},
        measured_delta={"max_de_ha": max_de, "max_c_overlap_err": max_dc, "max_dm1_err": max_d1, "max_dm2_err": max_d2},
        passed=(max_de < 1.0e-11 and max_dc < 1.0e-10 and max_d1 < 1.0e-11 and max_d2 < 1.0e-11),
        values=fci_results,
    ))

    # 6-9. Direct pyscf.mcpdft.CASCI ground-state & state-specific (state=1, #3440) oracles on H2O DZ CAS(4,4)
    from pyscf import mcpdft, scf

    deck_mc = build_block_a_deck("H2O", "DZ", 1.8088)
    atoms_mc = _resolve_active_atoms(list(deck_mc.geometry))
    specs_mc = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "DZ"))
        for a in atoms_mc
    ]
    ints_mc, ctx_mc = sto_ng_ao_integrals(specs_mc, n_prim=6, return_pyscf_context=True)
    mf_mc = scf.RHF(ctx_mc.mol).run(verbose=0)
    C_phat_mc = np.linalg.solve(ctx_mc.ao_map, mf_mc.mo_coeff)
    Ci_mc = C_phat_mc[:, :3]
    Ca_mc = C_phat_mc[:, 3:7]
    az_mc = [int(_atomic_num(a)) for a in atoms_mc]
    axyz_mc = [list(a.xyz) for a in atoms_mc]
    ao_eval_mc = STO6GAOEvaluator(ints_mc.basis, n_prim=6)
    for fn_py, fn_ph in (("tPBE", "tpbe"), ("ftPBE", "ftpbe")):
        mc0 = mcpdft.CASCI(mf_mc, fn_py, 4, 4, grids_level=4)
        mc0.verbose = 0
        mc0.kernel()
        mg_mc = MolecularGrid(
            coords=mc0.grids.coords,
            weights=mc0.grids.weights,
            grid_level=4,
            grid_prune="nwchem_prune",
            radii_adjust="treutler",
        )
        dm1_0, dm2_0 = mc0.fcisolver.make_rdm12(mc0.ci, 4, 4)
        r0_same = evaluate_mc_pdft(
            ints_mc, az_mc, axyz_mc, Ci_mc, Ca_mc, dm1_0, dm2_0,
            functional=fn_ph, grid_level=4, evaluator=ao_eval_mc, grid=mg_mc,
        )
        r0_int = evaluate_mc_pdft(
            ints_mc, az_mc, axyz_mc, Ci_mc, Ca_mc, dm1_0, dm2_0,
            functional=fn_ph, grid_level=4, evaluator=ao_eval_mc,
        )
        d0_same = float(abs(r0_same.energy_ha - float(mc0.e_tot)))
        d0_int = float(abs(r0_int.energy_ha - float(mc0.e_tot)))
        cases.append(_make_case(
            case_id=f"pyscf_mcpdft_casci_gs_{fn_ph}_h2o_dz",
            category="mc_pdft_oracle",
            tolerance_class="cross_backend",
            pyscf_version=pyscf_version,
            phatpsy_commit=phatpsy_commit,
            tolerance={"same_grid_ha": 1.0e-11, "internal_grid_ha": 1.0e-5},
            measured_delta={"same_grid_ha": d0_same, "internal_grid_ha": d0_int},
            passed=(d0_same <= 1.0e-11 and d0_int <= 1.0e-5),
            values={
                "system": "H2O",
                "basis": "DZ",
                "active_space": "CAS(4,4)",
                "functional": fn_py,
                "state": 0,
                "pyscf_mcpdft_e_tot_ha": float(mc0.e_tot),
                "phatpsy_same_grid_e_ha": float(r0_same.energy_ha),
                "phatpsy_internal_grid_e_ha": float(r0_int.energy_ha),
            },
        ))

        mc1 = mcpdft.CASCI(mf_mc, fn_py, 4, 4, grids_level=4).state_specific_(1)
        mc1.verbose = 0
        mc1.kernel()
        dm1_1, dm2_1 = mc1.fcisolver.make_rdm12(mc1.ci, 4, 4)
        r1_same = evaluate_mc_pdft(
            ints_mc, az_mc, axyz_mc, Ci_mc, Ca_mc, dm1_1, dm2_1,
            functional=fn_ph, grid_level=4, evaluator=ao_eval_mc, grid=mg_mc,
        )
        r1_int = evaluate_mc_pdft(
            ints_mc, az_mc, axyz_mc, Ci_mc, Ca_mc, dm1_1, dm2_1,
            functional=fn_ph, grid_level=4, evaluator=ao_eval_mc,
        )
        d1_same = float(abs(r1_same.energy_ha - float(mc1.e_tot)))
        d1_int = float(abs(r1_int.energy_ha - float(mc1.e_tot)))
        cases.append(_make_case(
            case_id=f"pyscf_mcpdft_casci_ss1_{fn_ph}_h2o_dz",
            category="mc_pdft_oracle",
            tolerance_class="cross_backend",
            pyscf_version=pyscf_version,
            phatpsy_commit=phatpsy_commit,
            tolerance={"same_grid_ha": 1.0e-11, "internal_grid_ha": 1.0e-5},
            measured_delta={"same_grid_ha": d1_same, "internal_grid_ha": d1_int},
            passed=(d1_same <= 1.0e-11 and d1_int <= 1.0e-5),
            values={
                "system": "H2O",
                "basis": "DZ",
                "active_space": "CAS(4,4)",
                "functional": fn_py,
                "state": 1,
                "pyscf_mcpdft_e_tot_ha": float(mc1.e_tot),
                "phatpsy_same_grid_e_ha": float(r1_same.energy_ha),
                "phatpsy_internal_grid_e_ha": float(r1_int.energy_ha),
            },
            notes="Directly exercises PySCF 2.15.0 #3440 StateSpecificFCISolver fix (crashed in 2.14.0 with AssertionError: 6 6 6).",
        ))
    return cases


def run_oo_mc_pdft_cases(
    pyscf_version: str,
    phatpsy_commit: str,
    ab_214_oo_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    cases: List[Dict[str, Any]] = []
    mask_leakages: List[float] = []

    # 1 & 2. H2O DZ and NO DZ (R=3.0) analytic gradient vs 4-pt FD
    for case_id, mol_name, basis, r_bohr, spin_ex in (
        ("h2o_dz_ftpbe_grad_fd", "H2O", "DZ", 1.8088, 0),
        ("no_dz_r3_0_ftpbe_grad_fd", "NO", "DZ", 3.0, 1),
    ):
        deck = build_block_a_deck(mol_name, basis, r_bohr)
        deck.ensure_atom_ids()
        atoms = list(deck.geometry)
        ints = build_sto6g_integrals(atoms, basis)
        roles, masks, nelec_act, x0 = _build_general_vb_setup(
            atoms, ints, "bond_local", "all_electron", spin_ex, 0,
            vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x_use = model.optimize(model.pack(x0), maxiter=200, gtol=1.0e-6).x
        ts_0 = model.horizontal_tangent_space(x_use)
        if ts_0.total_dim > 0:
            rng = np.random.default_rng(123)
            x_use = model.retract_xi(x_use, rng.normal(0.0, 0.03, ts_0.total_dim), tangent=ts_0)
        az = [int(_atomic_num(a)) for a in atoms]
        axyz = [[float(c) for c in a.xyz] for a in atoms]
        grid = build_molecular_grid(az, axyz, grid_level=2, grid_prune="nwchem_prune", radii_adjust="treutler")
        ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)
        grad_res = compute_mc_pdft_orbital_gradient(model, x_use, functional="ftpbe", evaluator=ao_eval, grid=grid)

        orbs = model.orbitals(model.unpack_u(grad_res.tangent.u_parts))
        Xi, Xa = model.spaces(orbs)
        Gi = 0.5 * (Xi.T @ ints.S @ Xi + (Xi.T @ ints.S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ci = Xi @ ((vi * (np.maximum(wi, 1.0e-14) ** -0.5)[None, :]) @ vi.T)
        if Xa.shape[1] > 0:
            Y = Xa - Ci @ (Ci.T @ ints.S @ Xa)
            wy, vy = np.linalg.eigh(0.5 * (Y.T @ ints.S @ Y + (Y.T @ ints.S @ Y).T))
            Ca = Y @ ((vy * (np.maximum(wy, 1.0e-14) ** -0.5)[None, :]) @ vy.T)
        else:
            Ca = np.zeros((ints.nao, 0), dtype=float)
        sp_ref = evaluate_mc_pdft(
            ints, az, axyz, Ci, Ca, grad_res.dm1_act, grad_res.dm2_act,
            functional="ftpbe", evaluator=ao_eval, grid=grid,
        )
        sp_diff = float(abs(grad_res.energy_ha - sp_ref.energy_ha))

        def _eval_e(x_vec: np.ndarray, _c0=grad_res.civec, _m=model, _ev=ao_eval, _g=grid) -> float:
            return evaluate_mc_pdft_at_x(_m, x_vec, functional="ftpbe", evaluator=_ev, grid=_g, ci_state=[_c0])

        ts = grad_res.tangent
        max_err = 0.0
        for idx_dir in range(ts.total_dim):
            q = np.zeros(ts.total_dim, dtype=float)
            q[idx_dir] = 1.0
            fd_val = _central_fd_4pt(_eval_e, x_use, q, model, ts, h=1.0e-5)
            max_err = max(max_err, float(abs(float(grad_res.g_xi[idx_dir]) - fd_val)))

        cases.append(_make_case(
            case_id=case_id,
            category="oo_mc_pdft_oracle",
            tolerance_class="cross_backend",
            pyscf_version=pyscf_version,
            phatpsy_commit=phatpsy_commit,
            tolerance={"max_fd_err_ha_per_rad": 1.0e-7, "sp_parity_ha": 1.0e-12},
            measured_delta={"max_fd_err_ha_per_rad": max_err, "sp_parity_ha": sp_diff},
            passed=(max_err < 1.0e-7 and sp_diff < 1.0e-12),
            values={
                "energy_ha": float(grad_res.energy_ha),
                "sp_ref_energy_ha": float(sp_ref.energy_ha),
                "n_dirs": int(ts.total_dim),
                "grad_norm_l2": float(grad_res.grad_pdft_norm_l2),
                "z_vector_residual": float(grad_res.z_vector_residual),
            },
        ))

    # 3. State-specific excited root k_sel=2 on N2 DZ CAS(6,6) (n_dets=400, #3440 relevance)
    deck_n2 = build_block_a_deck("N2", "DZ", 2.074)
    deck_n2.ensure_atom_ids()
    atoms_n2 = list(deck_n2.geometry)
    ints_n2 = build_sto6g_integrals(atoms_n2, "DZ")
    r_n2, m_n2, ne_n2, x0_n2 = _build_general_vb_setup(
        atoms_n2, ints_n2, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck_n2.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    vb_n2 = MaskedVB(ints_n2, r_n2, m_n2, ne_n2)
    x_n2 = vb_n2.optimize(vb_n2.pack(x0_n2), maxiter=150, gtol=1.0e-7).x
    st_n2 = _prepare_cas_and_grid_state(
        vb_n2, x_n2, grid_level=2, ci_tol=1.0e-12, need_low_space=True, n_ritz_recycle=8
    )
    c_exc2 = st_n2["ritz_evecs"][:, 2].copy()
    gres_exc = compute_mc_pdft_orbital_gradient(
        vb_n2, x_n2, functional="ftpbe", grid_level=2, ci_tol=1.0e-12, z_tol=1.0e-12,
        track_state_ref=c_exc2, n_track_roots=8,
    )
    an_norm = float(np.linalg.norm(gres_exc.g_xi))
    u_dir = gres_exc.g_xi / an_norm
    h_ss = 1.0e-6
    ep_ss = evaluate_mc_pdft_at_x(
        vb_n2, retract_masked_step(vb_n2, x_n2, gres_exc.tangent, h_ss * u_dir),
        functional="ftpbe", grid_level=2, ci_tol=1.0e-12, track_state_ref=c_exc2, n_track_roots=8,
    )
    em_ss = evaluate_mc_pdft_at_x(
        vb_n2, retract_masked_step(vb_n2, x_n2, gres_exc.tangent, -h_ss * u_dir),
        functional="ftpbe", grid_level=2, ci_tol=1.0e-12, track_state_ref=c_exc2, n_track_roots=8,
    )
    fd_ss = float((ep_ss - em_ss) / (2.0 * h_ss))
    err_ss = float(abs(an_norm - fd_ss))
    cases.append(_make_case(
        case_id="n2_dz_excited_root2_state_specific_grad_fd",
        category="oo_mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"abs_grad_fd_err_ha_per_rad": 1.0e-7},
        measured_delta={"abs_grad_fd_err_ha_per_rad": err_ss},
        passed=(err_ss <= 1.0e-7),
        values={
            "n_dets": int(st_n2["cas_engine"].n_dets),
            "k_sel": 2,
            "energy_ha": float(gres_exc.energy_ha),
            "analytic_dir_deriv": an_norm,
            "fd_dir_deriv": fd_ss,
            "z_vector_residual": float(gres_exc.z_vector_residual),
        },
        notes="State-specific excited root (relevant to PySCF 2.15.0 #3440 state-specific MC-PDFT).",
    ))

    # 4. Embedded Ni2+NO SZ Option J1 FrozenSlabPDFTContext vs full-cluster S1 + FD
    all_atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, basis="SZ"),
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.20], active=True, basis="SZ"),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.45], active=True, basis="SZ"),
        AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, basis="SZ"),
    ]
    specs_cl = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "SZ"))
        for a in all_atoms
    ]
    ab_ints, pyscf_ctx = sto_ng_ao_integrals(specs_cl, n_prim=6, return_pyscf_context=True)
    active_ids = {"Ni1", "N1", "O1"}
    act_atoms = [a for a in all_atoms if a.id in active_ids]
    spec_idx = [i for i, a in enumerate(all_atoms) if a.id not in active_ids]
    act_ao_idx = [mu for mu, ia in enumerate(ab_ints.atom_of) if all_atoms[int(ia)].id in active_ids]
    spec_aos = np.array([mu for mu, ia in enumerate(ab_ints.atom_of) if int(ia) in spec_idx], dtype=int)
    F_sub = ab_ints.h[np.ix_(spec_aos, spec_aos)]
    S_sub = ab_ints.S[np.ix_(spec_aos, spec_aos)]
    w_s, v_s = np.linalg.eigh(0.5 * (S_sub + S_sub.T))
    X_s = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    _, c_s = np.linalg.eigh(X_s.T @ F_sub @ X_s)
    C_env_raw = np.zeros((ab_ints.nao, min(12, len(spec_aos))), dtype=float)
    C_env_raw[spec_aos, :] = X_s @ c_s[:, : C_env_raw.shape[1]]
    Ge = 0.5 * (C_env_raw.T @ ab_ints.S @ C_env_raw + (C_env_raw.T @ ab_ints.S @ C_env_raw).T)
    we, ve = np.linalg.eigh(Ge)
    C_env_orth = C_env_raw @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
    emb_ints = embed_from_full_integrals(
        ab_ints, C_env_orth, active_ao_idx=act_ao_idx, mode="exact_backprojected", pyscf_ctx=pyscf_ctx
    )
    vb_specs = (
        [{"role": "inactive", "atoms": ["Ni1"]} for _ in range(4)]
        + [{"role": "inactive", "atoms": ["N1", "O1"]} for _ in range(5)]
        + [{"role": "active", "atoms": ["Ni1", "N1", "O1"]} for _ in range(4)]
    )
    r_cl, m_cl, n_cl, x0_cl = _build_general_vb_setup(
        act_atoms, emb_ints, "custom", "exact_backprojected", 1, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    model_cl = MaskedVB(emb_ints, r_cl, m_cl, n_cl)
    x_cl = model_cl.pack(x0_cl)
    all_z = [int(_atomic_num(a)) for a in all_atoms]
    all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
    coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx, D_mat)[0]
    slab_ctx = build_frozen_slab_pdft_context(
        ab_ints, emb_ints, C_env_orth, emb_ints.L_backproj, all_z, all_xyz,
        coulomb_eval_fn=coul_fn, grid_level=2,
    )
    gres_cl = compute_mc_pdft_orbital_gradient(model_cl, x_cl, functional="ftpbe", slab_ctx=slab_ctx)
    orbs_cl = model_cl.orbitals(model_cl.unpack_u(gres_cl.tangent.u_parts))
    Xi_cl, Xa_cl = model_cl.spaces(orbs_cl)
    Gi_cl = 0.5 * (Xi_cl.T @ emb_ints.S @ Xi_cl + (Xi_cl.T @ emb_ints.S @ Xi_cl).T)
    wi_cl, vi_cl = np.linalg.eigh(Gi_cl)
    Ci_cl = Xi_cl @ ((vi_cl * (np.maximum(wi_cl, 1.0e-14) ** -0.5)[None, :]) @ vi_cl.T)
    Y_cl = Xa_cl - Ci_cl @ (Ci_cl.T @ emb_ints.S @ Xa_cl)
    wy_cl, vy_cl = np.linalg.eigh(0.5 * (Y_cl.T @ emb_ints.S @ Y_cl + (Y_cl.T @ emb_ints.S @ Y_cl).T))
    Ca_cl = Y_cl @ ((vy_cl * (np.maximum(wy_cl, 1.0e-14) ** -0.5)[None, :]) @ vy_cl.T)
    sp_emb = evaluate_mc_pdft_embedded(
        ab_ints, emb_ints, C_env_orth, emb_ints.L_backproj, all_z, all_xyz,
        Ci_cl, Ca_cl, gres_cl.dm1_act, gres_cl.dm2_act,
        coulomb_eval_fn=coul_fn, functional="ftpbe", slab_mode="s1",
        evaluator=slab_ctx.ao_eval, grid=slab_ctx.grid,
    )
    ulp_tol = float(8 * np.spacing(abs(sp_emb.energy_ha)))
    emb_diff = float(abs(gres_cl.energy_ha - sp_emb.energy_ha))

    ts_cl = gres_cl.tangent
    def _eval_cl(x_vec: np.ndarray, _c0=gres_cl.civec) -> float:
        return evaluate_mc_pdft_at_x(model_cl, x_vec, functional="ftpbe", slab_ctx=slab_ctx, ci_state=[_c0])

    test_indices = list(range(0, ts_cl.total_dim, max(1, ts_cl.total_dim // 8)))[:10]
    if ts_cl.total_dim - 1 not in test_indices:
        test_indices.append(ts_cl.total_dim - 1)
    max_cl_err = 0.0
    for idx_dir in test_indices:
        q = np.zeros(ts_cl.total_dim, dtype=float)
        q[idx_dir] = 1.0
        fd_val = _central_fd_4pt(_eval_cl, x_cl, q, model_cl, ts_cl, h=1.0e-5)
        max_cl_err = max(max_cl_err, float(abs(float(gres_cl.g_xi[idx_dir]) - fd_val)))

    cases.append(_make_case(
        case_id="ni2_no_sz_embedded_s1_grad_fd",
        category="oo_mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"s1_energy_parity_ha": ulp_tol, "max_fd_err_ha_per_rad": 1.0e-7},
        measured_delta={"s1_energy_parity_ha": emb_diff, "max_fd_err_ha_per_rad": max_cl_err},
        passed=(emb_diff <= ulp_tol and max_cl_err < 1.0e-7),
        values={
            "energy_frozen_ctx_ha": float(gres_cl.energy_ha),
            "energy_full_emb_ha": float(sp_emb.energy_ha),
            "n_dirs_sampled": len(test_indices),
            "n_dirs_total": int(ts_cl.total_dim),
        },
    ))

    # 5. LiH DZ strict OO-MC-PDFT convergence
    deck_lih = build_block_a_deck("LiH", "DZ", 3.015)
    deck_lih.ensure_atom_ids()
    atoms_lih = list(deck_lih.geometry)
    ints_lih = build_sto6g_integrals(atoms_lih, "DZ")
    r_lih, m_lih, n_lih, x0_lih = _build_general_vb_setup(
        atoms_lih, ints_lih, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck_lih.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    mod_lih = MaskedVB(ints_lih, r_lih, m_lih, n_lih)
    vb_lih = mod_lih.optimize(mod_lih.pack(x0_lih), maxiter=250, gtol=1.0e-7)
    oo_lih = optimize_mc_pdft_orbitals(mod_lih, vb_lih.x, functional="ftpbe", grid_level=4)
    mask_leakages.append(float(oo_lih.drift_metrics["mask_leakage"]))
    cases.append(_make_case(
        case_id="lih_dz_oo_ftpbe_converged",
        category="oo_mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"grad_final_norm_inf": 1.0e-4, "mask_leakage": 0.0},
        measured_delta={
            "grad_final_norm_inf": float(oo_lih.grad_final_norm_inf),
            "mask_leakage": float(oo_lih.drift_metrics["mask_leakage"]),
        },
        passed=(oo_lih.converged and oo_lih.grad_final_norm_inf <= 1.0e-4 and oo_lih.drift_metrics["mask_leakage"] == 0.0),
        values={
            "stop_category": oo_lih.stop_category,
            "stop_reason": oo_lih.stop_reason,
            "n_iter": int(oo_lih.n_iter),
            "e_pdft_0_ha": float(oo_lih.e_pdft_0_ha),
            "e_pdft_final_ha": float(oo_lih.e_pdft_final_ha),
            "delta_e_oo_ha": float(oo_lih.delta_e_oo_ha),
            "max_orb_rotation_rad": float(oo_lih.drift_metrics["max_orb_rotation_rad"]),
        },
    ))

    # 6. Block (b) DZ ftPBE vs same-commit PySCF 2.14.0 A/B (when provided) and historical oo_mc_pdft_defaults.json (d401b03)
    ref_def = json.loads(DEFAULTS_BASELINE.read_text(encoding="utf-8"))
    ref_by_pt = {r["path_point"]: r for r in ref_def["block_b_dz"]["entries"]}
    ab_oo_by_id: Dict[str, Dict[str, Any]] = {}
    if ab_214_oo_path is not None:
        ab_oo_data = json.loads(ab_214_oo_path.read_text(encoding="utf-8"))
        ab_oo_by_id = {c["case_id"]: c for c in ab_oo_data["cases"]}
    live_by_pt: Dict[str, Dict[str, Any]] = {}
    tol_bb = (
        {
            "abs_d_e_pdft_final_ha": 1.0e-6,
            "abs_d_e_vb_0_ha": 1.0e-6,
            "match_n_iter": True,
            "match_stop_category": True,
            "match_stop_reason": True,
        }
        if ab_oo_by_id
        else {
            "abs_d_e_pdft_final_ha": 1.0e-5,
            "abs_d_e_vb_0_ha": 1.0e-6,
            "match_stop_category": True,
            "match_stop_reason": True,
        }
    )
    for pt in BLOCK_B_ORDER:
        ctx_b = _solve_block_b_vb_and_deloc(pt, "DZ")
        oo_vb = optimize_mc_pdft_orbitals(
            ctx_b["vb_model"], ctx_b["x_vb"], functional="ftpbe",
            evaluator=ctx_b["evaluator"], grid=ctx_b["grid"],
            atom_z=ctx_b["atom_z"], atom_xyz=ctx_b["atom_xyz"],
        )
        oo_cas = optimize_mc_pdft_orbitals(
            ctx_b["deloc_model"], ctx_b["x_cas"], functional="ftpbe",
            evaluator=ctx_b["evaluator"], grid=ctx_b["grid"],
            atom_z=ctx_b["atom_z"], atom_xyz=ctx_b["atom_xyz"],
        )
        mask_leakages.append(float(oo_vb.drift_metrics["mask_leakage"]))
        mask_leakages.append(float(oo_cas.drift_metrics["mask_leakage"]))
        ref_r = ref_by_pt[pt]
        live_by_pt[pt] = {"vb": oo_vb, "cas": oo_cas}

        for role, oo_obj, ref_key in (("vb", oo_vb, "oo_ftpbe_vb"), ("cas", oo_cas, "oo_ftpbe_cas")):
            cid = f"block_b_dz_ftpbe_{pt}_{role}"
            hist_o = ref_r[ref_key]
            hist_cmp = {
                "baseline_git_head": ref_def.get("git_head"),
                "abs_d_e_pdft_final_ha": float(abs(oo_obj.e_pdft_final_ha - hist_o["e_pdft_final_ha"])),
                "abs_d_e_vb_0_ha": float(abs(oo_obj.e_vb_0_ha - hist_o["e_vb_0_ha"])),
                "abs_d_e_pdft_0_ha": float(abs(oo_obj.e_pdft_0_ha - hist_o["e_pdft_0_ha"])),
                "live_n_iter": int(oo_obj.n_iter),
                "baseline_n_iter": int(hist_o["n_iter"]),
                "same_stop_category": (oo_obj.stop_category == hist_o["stop_category"]),
                "same_stop_reason": (oo_obj.stop_reason == hist_o["stop_reason"]),
                "attribution": (
                    "Predates PR #100 (c4ca9ac) and PR #107 (84783e1) gauge-invariant spectral "
                    "block-Fock preconditioner (~2x fewer iterations to same guard stop)."
                ),
            }
            if ab_oo_by_id and cid in ab_oo_by_id:
                ref_o = ab_oo_by_id[cid]["values"]["live"]
                ref_label = "ab_2_14_0_same_commit"
                ref_pyscf = ab_oo_by_id[cid].get("pyscf_version")
                ref_sha = ab_oo_by_id[cid].get("phatpsy_commit")
                d_ef = float(abs(oo_obj.e_pdft_final_ha - ref_o["e_pdft_final_ha"]))
                d_ev0 = float(abs(oo_obj.e_vb_0_ha - ref_o["e_vb_0_ha"]))
                d_ep0 = float(abs(oo_obj.e_pdft_0_ha - ref_o["e_pdft_0_ha"]))
                same_it = (int(oo_obj.n_iter) == int(ref_o["n_iter"]))
                same_cat = (oo_obj.stop_category == ref_o["stop_category"])
                same_rsn = (oo_obj.stop_reason == ref_o["stop_reason"])
                passed_b = (
                    d_ef <= tol_bb["abs_d_e_pdft_final_ha"]
                    and d_ev0 <= tol_bb["abs_d_e_vb_0_ha"]
                    and same_it
                    and same_cat
                    and same_rsn
                )
                delta_b = {
                    "abs_d_e_pdft_final_ha": d_ef,
                    "abs_d_e_vb_0_ha": d_ev0,
                    "abs_d_e_pdft_0_ha": d_ep0,
                    "same_n_iter": same_it,
                    "same_stop_category": same_cat,
                    "same_stop_reason": same_rsn,
                }
            else:
                ref_o = hist_o
                ref_label = "historical_d401b03_baseline"
                ref_pyscf = "2.14.0"
                ref_sha = ref_def.get("git_head")
                d_ef = float(hist_cmp["abs_d_e_pdft_final_ha"])
                d_ev0 = float(hist_cmp["abs_d_e_vb_0_ha"])
                d_ep0 = float(hist_cmp["abs_d_e_pdft_0_ha"])
                same_cat = bool(hist_cmp["same_stop_category"])
                same_rsn = bool(hist_cmp["same_stop_reason"])
                passed_b = (
                    d_ef <= tol_bb["abs_d_e_pdft_final_ha"]
                    and d_ev0 <= tol_bb["abs_d_e_vb_0_ha"]
                    and same_cat
                    and same_rsn
                )
                delta_b = {
                    "abs_d_e_pdft_final_ha": d_ef,
                    "abs_d_e_vb_0_ha": d_ev0,
                    "abs_d_e_pdft_0_ha": d_ep0,
                    "same_stop_category": same_cat,
                    "same_stop_reason": same_rsn,
                }
            cases.append(_make_case(
                case_id=cid,
                category="oo_mc_pdft_oracle",
                tolerance_class="cross_backend",
                pyscf_version=pyscf_version,
                phatpsy_commit=phatpsy_commit,
                tolerance=tol_bb,
                measured_delta=delta_b,
                passed=passed_b,
                values={
                    "comparison_reference": ref_label,
                    "reference_pyscf_version": ref_pyscf,
                    "reference_phatpsy_commit": ref_sha,
                    "live": {
                        "e_vb_0_ha": float(oo_obj.e_vb_0_ha),
                        "e_pdft_0_ha": float(oo_obj.e_pdft_0_ha),
                        "e_pdft_final_ha": float(oo_obj.e_pdft_final_ha),
                        "n_iter": int(oo_obj.n_iter),
                        "stop_category": oo_obj.stop_category,
                        "stop_reason": oo_obj.stop_reason,
                        "grad_final_norm_l2": float(oo_obj.grad_final_norm_l2),
                        "max_orb_rotation_rad": float(oo_obj.drift_metrics["max_orb_rotation_rad"]),
                        "mask_leakage": float(oo_obj.drift_metrics["mask_leakage"]),
                    },
                    "reference": {
                        "e_vb_0_ha": float(ref_o["e_vb_0_ha"]),
                        "e_pdft_0_ha": float(ref_o["e_pdft_0_ha"]),
                        "e_pdft_final_ha": float(ref_o["e_pdft_final_ha"]),
                        "n_iter": int(ref_o["n_iter"]),
                        "stop_category": ref_o["stop_category"],
                        "stop_reason": ref_o["stop_reason"],
                        "grad_final_norm_l2": float(ref_o["grad_final_norm_l2"]),
                        "max_orb_rotation_rad": float(
                            ref_o["max_orb_rotation_rad"]
                            if "max_orb_rotation_rad" in ref_o
                            else ref_o["drift_metrics"]["max_orb_rotation_rad"]
                        ),
                    },
                    "historical_comparison": hist_cmp,
                },
            ))

    # EO -> TS1 barrier comparison
    b_live_vb = float((live_by_pt["TS1"]["vb"].e_pdft_final_ha - live_by_pt["EO"]["vb"].e_pdft_final_ha) * HARTREE_TO_KCAL)
    b_live_cas = float((live_by_pt["TS1"]["cas"].e_pdft_final_ha - live_by_pt["EO"]["cas"].e_pdft_final_ha) * HARTREE_TO_KCAL)
    b_hist = ref_def["block_b_dz"]["eo_to_ts1_barrier"]
    bar_cid = "block_b_dz_ftpbe_eo_ts1_barrier"
    if ab_oo_by_id and bar_cid in ab_oo_by_id:
        b_ab = ab_oo_by_id[bar_cid]["values"]
        tol_bar = {"abs_d_barrier_kcal": 1.0e-3}
        d_b_vb = float(abs(b_live_vb - b_ab["live_oo_vb_kcal"]))
        d_b_cas = float(abs(b_live_cas - b_ab["live_oo_cas_kcal"]))
        bar_ref_label = "ab_2_14_0_same_commit"
        bar_ref_vb = float(b_ab["live_oo_vb_kcal"])
        bar_ref_cas = float(b_ab["live_oo_cas_kcal"])
    else:
        tol_bar = {"abs_d_barrier_kcal": 0.01}
        d_b_vb = float(abs(b_live_vb - b_hist["oo_vb_kcal"]))
        d_b_cas = float(abs(b_live_cas - b_hist["oo_cas_kcal"]))
        bar_ref_label = "historical_d401b03_baseline"
        bar_ref_vb = float(b_hist["oo_vb_kcal"])
        bar_ref_cas = float(b_hist["oo_cas_kcal"])
    cases.append(_make_case(
        case_id=bar_cid,
        category="oo_mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance=tol_bar,
        measured_delta={"abs_d_barrier_vb_kcal": d_b_vb, "abs_d_barrier_cas_kcal": d_b_cas},
        passed=(d_b_vb <= tol_bar["abs_d_barrier_kcal"] and d_b_cas <= tol_bar["abs_d_barrier_kcal"]),
        values={
            "comparison_reference": bar_ref_label,
            "live_oo_vb_kcal": b_live_vb,
            "reference_oo_vb_kcal": bar_ref_vb,
            "live_oo_cas_kcal": b_live_cas,
            "reference_oo_cas_kcal": bar_ref_cas,
            "historical_comparison": {
                "baseline_git_head": ref_def.get("git_head"),
                "baseline_oo_vb_kcal": float(b_hist["oo_vb_kcal"]),
                "baseline_oo_cas_kcal": float(b_hist["oo_cas_kcal"]),
                "abs_d_barrier_vb_kcal": float(abs(b_live_vb - b_hist["oo_vb_kcal"])),
                "abs_d_barrier_cas_kcal": float(abs(b_live_cas - b_hist["oo_cas_kcal"])),
                "attribution": (
                    "Predates PR #100 (c4ca9ac) and PR #107 (84783e1) gauge-invariant spectral "
                    "block-Fock preconditioner."
                ),
            },
        },
    ))

    # 7. H2O DZ 3D rotational invariance (37 deg, 61 deg)
    th, ph = math.radians(37.0), math.radians(61.0)
    Rz = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ph), -math.sin(ph)], [0.0, math.sin(ph), math.cos(ph)]])
    R_mat = Rz @ Rx
    deck0 = build_block_a_deck("H2O", "DZ", 1.8088)
    deck0.ensure_atom_ids()
    rot_vals = []
    for rot in (np.eye(3), R_mat):
        atoms_r = [
            deck0.geometry[i].__class__(
                id=deck0.geometry[i].id,
                element=deck0.geometry[i].element,
                xyz=(rot @ np.asarray(deck0.geometry[i].xyz, dtype=float)).tolist(),
                active=deck0.geometry[i].active,
                fixed=deck0.geometry[i].fixed,
                basis=deck0.geometry[i].basis,
            )
            for i in range(len(deck0.geometry))
        ]
        ints_r = build_sto6g_integrals(atoms_r, "DZ")
        rr, mr, ner, x0r = _build_general_vb_setup(
            atoms_r, ints_r, "bond_local", "all_electron", 0, 0,
            vb_orbital_specs=deck0.control.vb_orbital_specs, sto_ng_primitives=6,
        )
        mod_r = MaskedVB(ints_r, rr, mr, ner)
        x_r = mod_r.optimize(mod_r.pack(x0r), maxiter=200, gtol=1.0e-6).x
        gr_r = compute_mc_pdft_orbital_gradient(
            mod_r, x_r, functional="ftpbe", grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler"
        )
        rot_vals.append((float(gr_r.energy_ha), float(gr_r.grad_pdft_norm_l2)))
    d_rot_e = float(abs(rot_vals[0][0] - rot_vals[1][0]))
    d_rot_g = float(abs(rot_vals[0][1] - rot_vals[1][1]))
    cases.append(_make_case(
        case_id="h2o_dz_rotational_invariance",
        category="oo_mc_pdft_oracle",
        tolerance_class="cross_backend",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"abs_d_energy_ha": 1.0e-5, "abs_d_grad_norm": 1.0e-5},
        measured_delta={"abs_d_energy_ha": d_rot_e, "abs_d_grad_norm": d_rot_g},
        passed=(d_rot_e < 1.0e-5 and d_rot_g < 1.0e-5),
        values={"orig": {"e_ha": rot_vals[0][0], "grad_norm": rot_vals[0][1]}, "rot": {"e_ha": rot_vals[1][0], "grad_norm": rot_vals[1][1]}},
    ))

    return cases, mask_leakages


def run_same_machine_invariants(
    pyscf_version: str, phatpsy_commit: str, mask_leakages: Sequence[float]
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    # 1. defaults_off_h2o_sz_identity
    def _h2o_sz_off():
        d = build_block_a_deck("H2O", "SZ", 1.8088)
        d.control.method = "masked_vb"
        d.control.integral_backend = "sto_ng"
        d.control.core_embedding = "all_electron"
        d.control.mc_pdft_functional = "ftpbe"
        d.control.mc_pdft_grid_level = 3
        return d

    s_def = run_localized_vb(_h2o_sz_off(), quiet=True)
    d_exp = _h2o_sz_off()
    d_exp.control.mc_pdft_optimize_orbitals = False
    s_exp = run_localized_vb(d_exp, quiet=True)
    d_vb = float(abs(s_exp["total_energy"] - s_def["total_energy"]))
    d_mc = float(abs(s_exp["mc_pdft"]["energy_ha"] - s_def["mc_pdft"]["energy_ha"]))
    tol_mc = float(4 * np.spacing(abs(s_def["mc_pdft"]["energy_ha"])))
    cases.append(_make_case(
        case_id="defaults_off_h2o_sz_identity",
        category="same_machine_invariant",
        tolerance_class="same_machine_invariant",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"bare_vb_diff_ha": 0.0, "post_vb_mc_pdft_diff_ha": tol_mc},
        measured_delta={"bare_vb_diff_ha": d_vb, "post_vb_mc_pdft_diff_ha": d_mc},
        passed=(d_vb == 0.0 and d_mc <= tol_mc),
        values={"e_vb_ha": float(s_def["total_energy"]), "e_mc_pdft_ha": float(s_def["mc_pdft"]["energy_ha"])},
    ))

    # 2. c1_non_summation_guard
    c1_raised = False
    err_msg = None
    try:
        ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            pt2_method="pair_domain_pt2",
        )
    except ValueError as exc:
        c1_raised = True
        err_msg = str(exc)
    cases.append(_make_case(
        case_id="c1_non_summation_guard",
        category="same_machine_invariant",
        tolerance_class="same_machine_invariant",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"raises_value_error": True},
        measured_delta={"raises_value_error": c1_raised},
        passed=c1_raised,
        values={"error_message": err_msg},
    ))

    # 3. zero_pyscf_ast_guard
    violations = []
    for rel in ("phatpsy/mc_pdft.py", "phatpsy/masked_trust_region.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("pyscf"):
                        violations.append(f"{rel}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").startswith("pyscf"):
                    violations.append(f"{rel}: from {node.module}")
    cases.append(_make_case(
        case_id="zero_pyscf_ast_guard",
        category="same_machine_invariant",
        tolerance_class="same_machine_invariant",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"n_violations": 0},
        measured_delta={"n_violations": len(violations)},
        passed=(len(violations) == 0),
        values={"violations": violations},
    ))

    # 4. mask_leakage_exact_zero
    max_leak = max(mask_leakages) if mask_leakages else 0.0
    cases.append(_make_case(
        case_id="mask_leakage_exact_zero",
        category="same_machine_invariant",
        tolerance_class="same_machine_invariant",
        pyscf_version=pyscf_version,
        phatpsy_commit=phatpsy_commit,
        tolerance={"max_mask_leakage": 0.0},
        measured_delta={"max_mask_leakage": max_leak},
        passed=(max_leak == 0.0 and len(mask_leakages) > 0),
        values={"n_runs_checked": len(mask_leakages)},
    ))
    return cases


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run PySCF 2.15.1 parity rerun and save structured report.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--groups",
        default="bridge,mc_pdft,oo_mc_pdft,invariants",
        help="Comma-separated groups to execute (bridge,mc_pdft,oo_mc_pdft,invariants).",
    )
    parser.add_argument(
        "--ab-214-bridge",
        type=Path,
        default=None,
        help="Optional same-commit PySCF 2.14.0 bridge JSON to gate against (historical Oct 30 baseline still recorded).",
    )
    parser.add_argument(
        "--ab-214-oo",
        type=Path,
        default=None,
        help="Optional same-commit PySCF 2.14.0 OO-MC-PDFT rerun JSON to gate against (historical d401b03 baseline still recorded).",
    )
    parser.add_argument(
        "--hist-bridge",
        type=Path,
        default=None,
        help="Optional historical Oct 30 bridge baseline JSON for historical_comparison when pyscf_parity.json has been regenerated.",
    )
    args = parser.parse_args(argv)

    pin_single_thread_env()
    import pyscf

    pyscf_version = str(pyscf.__version__)
    phatpsy_commit = _resolve_git_commit(REPO_ROOT)
    groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    t0 = time.perf_counter()

    all_cases: List[Dict[str, Any]] = []
    mask_leakages: List[float] = []

    if "bridge" in groups:
        print("[1/4] Running PySCF parity bridge cases...", flush=True)
        all_cases.extend(run_bridge_cases(
            pyscf_version, phatpsy_commit,
            ab_214_bridge_path=args.ab_214_bridge,
            hist_bridge_path=args.hist_bridge,
        ))
    if "mc_pdft" in groups:
        print("[2/4] Running MC-PDFT component oracle cases...", flush=True)
        all_cases.extend(run_mc_pdft_component_oracles(pyscf_version, phatpsy_commit))
    if "oo_mc_pdft" in groups:
        print("[3/4] Running OO-MC-PDFT end-to-end & state-specific oracle cases...", flush=True)
        oo_cases, mask_leakages = run_oo_mc_pdft_cases(pyscf_version, phatpsy_commit, ab_214_oo_path=args.ab_214_oo)
        all_cases.extend(oo_cases)
    if "invariants" in groups:
        print("[4/4] Running same-machine invariants...", flush=True)
        if not mask_leakages:
            # Ensure mask_leakage_exact_zero always checks at least one live run
            deck_lih = build_block_a_deck("LiH", "DZ", 3.015)
            deck_lih.ensure_atom_ids()
            atoms_lih = list(deck_lih.geometry)
            ints_lih = build_sto6g_integrals(atoms_lih, "DZ")
            r_lih, m_lih, n_lih, x0_lih = _build_general_vb_setup(
                atoms_lih, ints_lih, "bond_local", "all_electron", 0, 0,
                vb_orbital_specs=deck_lih.control.vb_orbital_specs, sto_ng_primitives=6,
            )
            mod_lih = MaskedVB(ints_lih, r_lih, m_lih, n_lih)
            vb_lih = mod_lih.optimize(mod_lih.pack(x0_lih), maxiter=250, gtol=1.0e-7)
            oo_lih = optimize_mc_pdft_orbitals(mod_lih, vb_lih.x, functional="ftpbe", grid_level=4)
            mask_leakages.append(float(oo_lih.drift_metrics["mask_leakage"]))
        all_cases.extend(run_same_machine_invariants(pyscf_version, phatpsy_commit, mask_leakages))

    n_pass = sum(1 for c in all_cases if c["passed"])
    n_fail = len(all_cases) - n_pass
    payload = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pyscf_version": pyscf_version,
        "phatpsy_commit": phatpsy_commit,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "threads_env": {
            k: os.environ.get(k, "unset")
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
        },
        "c1_non_summation_enforced": True,
        "total_wall_time_s": float(time.perf_counter() - t0),
        "n_cases": len(all_cases),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "all_passed": (n_fail == 0),
        "cases": all_cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {args.output}: {n_pass}/{len(all_cases)} passed ({n_fail} failed) in {payload['total_wall_time_s']:.1f}s", flush=True)
    for c in all_cases:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['case_id']} ({c['tolerance_class']}) pyscf={c['pyscf_version']} sha={c['phatpsy_commit'][:7]} delta={c['measured_delta']}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
