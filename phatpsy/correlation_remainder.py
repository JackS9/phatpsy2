"""Correlation-remainder measurement and per-pair attribution machinery (ROADMAP:242).

Measures ``Delta E_corr = E_CASSCF - E_VB <= 0`` on the identical all-electron
STO-6G integral tensor, same basis, and same active space, with the VB side at
``bond_local_lp`` domains and variationally optimized orbitals
(``optimize_orbitals=True``), recording:

- Attribution (A): Nesbet ``eps_IJ`` extraction from the active-space 2-RDM
  cumulant ``lambda^(2)`` after Procrustes active-orbital alignment.
- Attribution (B): ``decompose_total_energy`` 1-RDM decomposition on both
  references' total AO density matrices (sum-rule residual < 1e-10 Ha).
- Attribution (C): largest-pair ablation (both 2-RDM cumulant ablation and
  variational domain ablation).

No correlation correction or model is built here — this module measures only.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.energy_decomposition import decompose_total_energy
from phatpsy.localized_vb import (
    MaskedVB,
    atom_basis,
    orthonormal_mo_guess,
    pyscf_mean_field,
    riemannian_lbfgs_optimize,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import ControlConfig
from phatpsy.vb_driver import _atomic_num, _build_general_vb_setup, _core_shells_count

HARTREE_TO_EV = 27.211386245988
HARTREE_TO_MHA = 1000.0
HARTREE_TO_KCAL = 627.509474

# Ruled thresholds from plan §4 (Jack, Dec 4, 2026, 21:31 CST)
THRESHOLDS: Dict[str, float] = {
    "small_kcal_mol": 1.0,
    "small_mha": 1000.0 / HARTREE_TO_KCAL,  # ~1.593601 mHa
    "concentrated_fraction": 0.5,
    "attribution_agreement_mha": 1.0,
}

ORACLE_TOL_HA = 1.0e-8
SUM_RULE_TOL_HA = 1.0e-10
_DISABLED_VIRIAL_REPORT = Path("/nonexistent/virial_disabled.json")

# Block (a) specification (Stage 1 design note §3)
BLOCK_A_SPECS: Dict[str, Dict[str, Any]] = {
    "H2": {"net_spin": 0, "r_grid": [1.401, 2.0, 3.0, 5.0]},
    "LiH": {"net_spin": 0, "r_grid": [3.015, 4.0, 5.5, 8.0]},
    "HF": {"net_spin": 0, "r_grid": [1.7328, 2.3, 3.2, 5.0]},
    "H2O": {"net_spin": 0, "r_grid": [1.8088, 2.4, 3.2, 4.8]},
    "N2": {"net_spin": 0, "r_grid": [2.0744, 2.6, 3.4, 5.0]},
    "CO": {"net_spin": 0, "r_grid": [2.132, 2.7, 3.5, 5.0]},
    "NO": {"net_spin": 1, "r_grid": [2.175, 2.7, 3.5, 5.0]},
}

BLOCK_A_BASES: Tuple[str, ...] = ("DZ", "DZP")

# Block (b) specification (Stage 2 design note §1 — EO -> TS1 -> BIRAD -> TS2 -> AA)
BLOCK_B_ORDER: Tuple[str, ...] = ("EO", "TS1", "BIRAD", "TS2", "AA")
BLOCK_B_SPECS: Dict[str, Dict[str, str]] = {
    "EO": {
        "system": "EO",
        "deck_path": "examples/EO_localized_vb.yaml",
        "geometry_source": "data/eo_to_aa_localized_vb/summary.json::stationary_points.EO",
    },
    "TS1": {
        "system": "EO_to_AA",
        "deck_path": "examples/EO_to_Biradical_TS1_localized_vb.yaml",
        "geometry_source": "data/eo_to_aa_localized_vb/summary.json::stationary_points.TS1",
    },
    "BIRAD": {
        "system": "EO_to_AA",
        "deck_path": "examples/EO_Biradical_localized_vb.yaml",
        "geometry_source": "data/eo_to_aa_localized_vb/summary.json::stationary_points.BIRAD",
    },
    "TS2": {
        "system": "EO_to_AA",
        "deck_path": "examples/EO_to_AA_TS_localized_vb.yaml",
        "geometry_source": "data/eo_to_aa_localized_vb/summary.json::stationary_points.TS",
    },
    "AA": {
        "system": "AA",
        "deck_path": "examples/AA_localized_vb.yaml",
        "geometry_source": "data/eo_to_aa_localized_vb/summary.json::stationary_points.AA",
    },
}
BLOCK_B_BASES: Tuple[str, ...] = ("DZ", "DZP")


def pin_single_thread_env() -> None:
    """Pin BLAS/OMP threads to 1 for deterministic measurements."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def build_block_a_deck(system: str, basis: str, r_bohr: float):
    """Build a Block (a) CalculationDeck at bond length ``r_bohr`` (Bohr)."""
    sys_u = system.strip().upper()
    ctrl = ControlConfig.localized_vb(basis=basis)
    if sys_u == "H2O":
        half_ang = np.deg2rad(104.52 * 0.5)
        y_h = float(r_bohr * np.sin(half_ang))
        z_h = float(r_bohr * np.cos(half_ang))
        return build_molecule(
            [
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, y_h, z_h]),
                ("H", [0.0, -y_h, z_h]),
            ],
            basis=basis,
            control=ctrl,
            spin_unrestricted=False,
            net_spin=0,
            units="bohr",
            title=f"H2O {basis} R={r_bohr}",
        )

    diatomics = {
        "H2": ("H", "H", 0),
        "LIH": ("Li", "H", 0),
        "HF": ("H", "F", 0),
        "N2": ("N", "N", 0),
        "CO": ("C", "O", 0),
        "NO": ("N", "O", 1),
    }
    if sys_u not in diatomics:
        raise ValueError(f"Unknown Block (a) system {system!r}.")
    e1, e2, net_spin = diatomics[sys_u]
    return build_diatomic(
        e1,
        e2,
        r_bohr,
        basis=basis,
        control=ctrl,
        spin_unrestricted=False,
        net_spin=net_spin,
        units="bohr",
        title=f"{system} {basis} R={r_bohr}",
    )


def build_sto6g_integrals(active_atoms, basis: str):
    """Build exact all-electron STO-6G AO integrals for ``active_atoms``."""
    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, basis),
        )
        for a in active_atoms
    ]
    return sto_ng_ao_integrals(specs, n_prim=6)


def build_bond_local_lp_and_deloc_masks(
    active_atoms,
    ints,
    net_spin: int = 0,
) -> Tuple[List[str], Tuple[int, int], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Build ``bond_local_lp`` and ``delocalized`` domain masks matching ``locality_analysis.py``."""
    roles_1c, masks_1c, nelec_act, _ = _build_general_vb_setup(
        active_atoms, ints, "strict_1c", "all_electron", net_spin, 0, sto_ng_primitives=6
    )
    roles_bl, masks_bl, nelec_bl, x0_bl = _build_general_vb_setup(
        active_atoms, ints, "bond_local", "all_electron", net_spin, 0, sto_ng_primitives=6
    )
    assert roles_1c == roles_bl and nelec_act == nelec_bl

    nao = int(ints.nao)
    all_ao = np.arange(nao, dtype=int)
    n_atoms = len(active_atoms)
    atom_of = np.asarray(ints.atom_of, dtype=int)
    idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_atoms)]
    n_core_by_atom = [_core_shells_count(_atomic_num(a)) for a in active_atoms]

    core_count_seen = [0] * n_atoms
    is_core_orb: List[bool] = []
    owner_atom: List[int] = []
    for r, m_1c in zip(roles_1c, masks_1c):
        ia = int(atom_of[int(m_1c[0])])
        owner_atom.append(ia)
        if r == "inactive" and core_count_seen[ia] < n_core_by_atom[ia]:
            is_core_orb.append(True)
            core_count_seen[ia] += 1
        else:
            is_core_orb.append(False)

    # Bonded-neighbor union for valence lone pairs (for diatomics: both atoms;
    # for H2O: O bonded to both H, each H bonded to O — geometry-independent for stretches)
    neigh_ao_by_atom: List[np.ndarray] = []
    for ia in range(n_atoms):
        if n_atoms == 2:
            bonded = [0, 1]
        elif _atomic_num(active_atoms[ia]) == 1:
            bonded = [ia] + [ja for ja in range(n_atoms) if _atomic_num(active_atoms[ja]) > 1]
        else:
            bonded = list(range(n_atoms))
        neigh_ao_by_atom.append(
            np.sort(np.concatenate([idx_by_atom[j] for j in sorted(set(bonded))]))
        )

    m_r1 = [np.asarray(m, dtype=int) for m in masks_1c]
    m_r2 = [
        np.asarray(np.union1d(m_r1[p], masks_bl[p]), dtype=int)
        for p in range(len(roles_1c))
    ]
    m_bond_local_lp: List[np.ndarray] = []
    for p, r in enumerate(roles_1c):
        if r == "inactive" and not is_core_orb[p]:
            m_bond_local_lp.append(
                np.asarray(np.union1d(m_r2[p], neigh_ao_by_atom[owner_atom[p]]), dtype=int)
            )
        else:
            m_bond_local_lp.append(m_r2[p].copy())

    m_deloc = [all_ao.copy() for _ in range(len(roles_1c))]
    return roles_1c, nelec_act, x0_bl, m_bond_local_lp, m_deloc


def _orthonormalize_spaces(
    Xi: np.ndarray,
    Xa: np.ndarray,
    S: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return S-orthonormal ``(Ci, Ca)`` with ``Ca`` S-orthogonal to ``Ci``."""
    n = S.shape[0]
    if Xi.shape[1] > 0:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        Ci = Xi @ (vi * (wi ** -0.5)[None, :]) @ vi.T
        Dc = Ci @ Ci.T
    else:
        Ci = np.zeros((n, 0), dtype=float)
        Dc = np.zeros((n, n), dtype=float)

    if Xa.shape[1] > 0:
        Y = (np.eye(n) - Dc @ S) @ Xa
        Ga = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
        wa, va = np.linalg.eigh(Ga)
        Ca = Y @ (va * (wa ** -0.5)[None, :]) @ va.T
    else:
        Ca = np.zeros((n, 0), dtype=float)
    return Ci, Ca


def solve_active_rdm12(
    ints,
    Ci: np.ndarray,
    Ca: np.ndarray,
    nelec_act: Tuple[int, int],
) -> Dict[str, Any]:
    """Solve active-space FCI on ``(Ci, Ca)`` and return RDMs, cumulant, and AO densities."""
    from pyscf import ao2mo, fci

    n = ints.nao
    n_a = Ca.shape[1]
    Jm, Km = ints.jk_matrices()
    Dc = Ci @ Ci.T if Ci.shape[1] > 0 else np.zeros((n, n), dtype=float)
    Jc = (Jm @ Dc.ravel()).reshape(n, n)
    Kc = (Km @ Dc.ravel()).reshape(n, n)
    Fc = ints.h + 2.0 * Jc - Kc
    e_core = float(np.sum(Dc * (ints.h + Fc)) + ints.vnn)

    h1_act = Ca.T @ Fc @ Ca
    eri_act = ao2mo.incore.full(ints.eri, Ca).reshape(n_a, n_a, n_a, n_a)
    e_act, civec = fci.direct_spin1.kernel(h1_act, eri_act, n_a, nelec_act)
    e_tot = float(e_core + e_act)

    dm1a_act, dm1b_act = fci.direct_spin1.make_rdm1s(civec, n_a, nelec_act)
    dm1_act, dm2_act = fci.direct_spin1.make_rdm12(civec, n_a, nelec_act)

    # 2-body cumulant lambda^(2)_{pqrs} = Gamma_{pqrs} - (d_pq d_rs - da_ps da_rq - db_ps db_rq)
    dm2_mf = (
        np.einsum("pq,rs->pqrs", dm1_act, dm1_act)
        - np.einsum("ps,rq->pqrs", dm1a_act, dm1a_act)
        - np.einsum("ps,rq->pqrs", dm1b_act, dm1b_act)
    )
    lambda2 = dm2_act - dm2_mf

    Da = Dc + Ca @ dm1a_act @ Ca.T
    Db = Dc + Ca @ dm1b_act @ Ca.T
    e_cumulant = float(0.5 * np.einsum("pqrs,pqrs->", lambda2, eri_act))

    return {
        "e_tot": e_tot,
        "e_core": e_core,
        "e_act": float(e_act),
        "e_cumulant": e_cumulant,
        "Ci": Ci,
        "Ca": Ca,
        "eri_act": eri_act,
        "dm1a_act": dm1a_act,
        "dm1b_act": dm1b_act,
        "dm1_act": dm1_act,
        "dm2_act": dm2_act,
        "lambda2": lambda2,
        "Da": Da,
        "Db": Db,
    }


def align_active_space_procrustes(
    Ca_ref: np.ndarray,
    state: Dict[str, Any],
    S: np.ndarray,
) -> Dict[str, Any]:
    """Rotate ``state``'s active orbitals by an orthogonal Procrustes matrix onto ``Ca_ref``."""
    M = Ca_ref.T @ S @ state["Ca"]
    U, _, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T  # Orthogonal rotation: Ca_new = Ca @ R

    Ca_rot = state["Ca"] @ R
    dm1a_rot = R.T @ state["dm1a_act"] @ R
    dm1b_rot = R.T @ state["dm1b_act"] @ R
    dm1_rot = dm1a_rot + dm1b_rot
    dm2_rot = np.einsum("ai,bj,ck,dl,abcd->ijkl", R, R, R, R, state["dm2_act"], optimize=True)
    eri_rot = np.einsum("ai,bj,ck,dl,abcd->ijkl", R, R, R, R, state["eri_act"], optimize=True)
    dm2_mf = (
        np.einsum("pq,rs->pqrs", dm1_rot, dm1_rot)
        - np.einsum("ps,rq->pqrs", dm1a_rot, dm1a_rot)
        - np.einsum("ps,rq->pqrs", dm1b_rot, dm1b_rot)
    )
    lambda2_rot = dm2_rot - dm2_mf
    e_cum_rot = float(0.5 * np.einsum("pqrs,pqrs->", lambda2_rot, eri_rot))

    out = dict(state)
    out.update(
        {
            "Ca": Ca_rot,
            "dm1a_act": dm1a_rot,
            "dm1b_act": dm1b_rot,
            "dm1_act": dm1_rot,
            "dm2_act": dm2_rot,
            "eri_act": eri_rot,
            "lambda2": lambda2_rot,
            "e_cumulant": e_cum_rot,
        }
    )
    return out


def extract_nesbet_pair_energies(
    lambda2: np.ndarray,
    eri_act: np.ndarray,
    pair_of_orb: Sequence[int],
    pair_labels: Sequence[str],
) -> Dict[str, Any]:
    """Attribution (A): partition ``0.5 * sum lambda^(2)_{pqrs} (pq|rs)`` by orbital pair."""
    n_act = len(pair_of_orb)
    n_pairs = len(pair_labels)
    eps_ij: Dict[str, float] = {}
    for i in range(n_pairs):
        for j in range(i, n_pairs):
            key = f"{pair_labels[i]}-{pair_labels[j]}"
            eps_ij[key] = 0.0

    nonadd = 0.0
    contrib = 0.5 * lambda2 * eri_act
    for p in range(n_act):
        gp = pair_of_orb[p]
        for q in range(n_act):
            gq = pair_of_orb[q]
            for r in range(n_act):
                gr = pair_of_orb[r]
                for s in range(n_act):
                    gs = pair_of_orb[s]
                    val = float(contrib[p, q, r, s])
                    if val == 0.0:
                        continue
                    groups = sorted({gp, gq, gr, gs})
                    if len(groups) == 1:
                        k = f"{pair_labels[groups[0]]}-{pair_labels[groups[0]]}"
                        eps_ij[k] += val
                    elif len(groups) == 2:
                        k = f"{pair_labels[groups[0]]}-{pair_labels[groups[1]]}"
                        eps_ij[k] += val
                    else:
                        nonadd += val

    total_cum = float(np.sum(contrib))
    return {
        "eps_ij_ha": eps_ij,
        "nonadd_ha": float(nonadd),
        "total_cumulant_ha": total_cum,
    }


def _ablate_pair_cumulant(
    lambda2: np.ndarray,
    eri_act: np.ndarray,
    pair_of_orb: Sequence[int],
    target_groups: Tuple[int, ...],
) -> float:
    """Return cumulant energy after zeroing all 2-RDM elements belonging to ``target_groups``."""
    n_act = len(pair_of_orb)
    target_set = set(target_groups)
    masked = lambda2.copy()
    for p in range(n_act):
        for q in range(n_act):
            for r in range(n_act):
                for s in range(n_act):
                    if {pair_of_orb[p], pair_of_orb[q], pair_of_orb[r], pair_of_orb[s]} == target_set:
                        masked[p, q, r, s] = 0.0
    return float(0.5 * np.einsum("pqrs,pqrs->", masked, eri_act))


def run_1rdm_decomposition(
    ints,
    Da: np.ndarray,
    Db: np.ndarray,
    method: str,
    act_Z: Sequence[float],
    act_xyz: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Attribution (B): sum-rule-verified 1-RDM decomposition via ``decompose_total_energy``."""
    from types import SimpleNamespace

    emb_ints = SimpleNamespace(
        S=ints.S,
        h=ints.h,
        eri=ints.eri,
        vnn=ints.vnn,
        nao=ints.nao,
        S_bare=ints.S,
        h_bare=ints.h,
        jk_matrices=ints.jk_matrices,
    )
    decomp = decompose_total_energy(
        emb_ints,
        Da,
        Db,
        method=method,
        act_Z=act_Z,
        act_xyz=act_xyz,
        virial_report_path=_DISABLED_VIRIAL_REPORT,
        sum_rule_tol=SUM_RULE_TOL_HA,
    )
    sr = decomp["sum_rule"]
    assert sr["passed"] and float(sr["residual_ha"]) < SUM_RULE_TOL_HA, (
        f"decompose_total_energy sum-rule failed for {method}: residual={sr['residual_ha']}"
    )
    e_1rdm = float(next(r["value"] for r in decomp["rows"] if r["key"] == "E_tot"))
    rows_compact = [
        {
            "key": r["key"],
            "label": r.get("label_ascii", r["key"]),
            "value_ha": float(r["value"]),
        }
        for r in decomp["rows"]
    ]
    return {
        "e_1rdm_ha": e_1rdm,
        "sum_rule_residual_ha": float(sr["residual_ha"]),
        "sum_rule_passed": bool(sr["passed"]),
        "rows": rows_compact,
    }


def _localize_active_to_masks(
    Ca_cas: np.ndarray,
    S: np.ndarray,
    act_masks: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """Rotate orthonormal active orbitals ``Ca_cas`` to align with two overlapping bond masks."""
    n = S.shape[0]
    n_a = Ca_cas.shape[1]
    uniq: List[Tuple[int, ...]] = []
    for m in act_masks:
        t = tuple(int(i) for i in m)
        if t not in uniq:
            uniq.append(t)
    if len(uniq) != 2:
        return [Ca_cas[:, i] for i in range(n_a)]

    ws, vs = np.linalg.eigh(0.5 * (S + S.T))
    S_half = (vs * np.sqrt(np.maximum(ws, 0.0))[None, :]) @ vs.T
    only0 = sorted(set(uniq[0]) - set(uniq[1]))
    only1 = sorted(set(uniq[1]) - set(uniq[0]))
    D = np.zeros(n, dtype=float)
    D[only0] = 1.0
    D[only1] = -1.0
    C_low = S_half @ Ca_cas
    A = C_low.T @ (D[:, None] * C_low)
    evals, evecs = np.linalg.eigh(0.5 * (A + A.T))
    order = np.argsort(evals)[::-1]
    Ca_loc = Ca_cas @ evecs[:, order]
    cols: Dict[Tuple[int, ...], List[np.ndarray]] = {uniq[0]: [], uniq[1]: []}
    n0 = sum(1 for m in act_masks if tuple(int(i) for i in m) == uniq[0])
    for i in range(n0):
        cols[uniq[0]].append(Ca_loc[:, i])
    for i in range(n0, n_a):
        cols[uniq[1]].append(Ca_loc[:, i])
    return [cols[tuple(int(i) for i in m)].pop(0) for m in act_masks]


def _optimize_without_post_retract(
    model: MaskedVB,
    x0: np.ndarray,
    *,
    maxiter: int = 2000,
    gtol: float = 1.0e-6,
    m_history: int = 80,
    theta_max: float = 0.25,
):
    """Run ``riemannian_lbfgs_optimize`` without ``post_retract_fn`` to avoid line-search
    stalls on non-nested overlapping bond-pair domains."""
    B_list, _, F_list, _ = model.domain_bases()
    u0_parts = model.pack_u(x0, normalize=True)
    ci_state: List[Optional[np.ndarray]] = [None]
    precond_apply = model._build_fock_preconditioner(u0_parts, F_list)

    def _eval_u(u_parts: List[np.ndarray]):
        x_cur = model.unpack_u(u_parts)
        ts = model.horizontal_tangent_space(x_cur)
        e, gx = model.energy_and_grad(x_cur, ci_state=ci_state)
        if e >= 1.0e7 or not np.isfinite(e):
            return float(e), [np.zeros_like(u) for u in u_parts], ts.Q_T_list
        g_u_proj_parts: List[np.ndarray] = []
        for p, Bp in enumerate(B_list):
            s0, s1 = int(model.off[p]), int(model.off[p + 1])
            gu_p = Bp.T @ gx[s0:s1]
            Q_T = ts.Q_T_list[p]
            if Q_T.shape[1] > 0:
                g_u_proj_parts.append(Q_T @ (Q_T.T @ gu_p))
            else:
                g_u_proj_parts.append(np.zeros_like(gu_p))
        return float(e), g_u_proj_parts, ts.Q_T_list

    res, u_opt = riemannian_lbfgs_optimize(
        u0_parts,
        _eval_u,
        maxiter=int(maxiter),
        gtol=float(gtol),
        m_history=int(m_history),
        theta_max=float(theta_max),
        enable_lanczos=False,
        precond_apply=precond_apply,
        post_retract_fn=None,
    )
    res.x = model.unpack_u(u_opt)
    return res


def _recover_vb_convergence(
    vb_model: MaskedVB,
    vb_res,
    *,
    ints,
    roles: Sequence[str],
    m_bl_lp: Sequence[np.ndarray],
    nelec_act: Tuple[int, int],
    x0_seed: Sequence[np.ndarray],
    mf,
    maxiter: int,
    gtol: float,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
):
    """Recovery path invoked ONLY when initial ``vb_model.optimize`` does not converge.

    Tries in order: (1) L-BFGS warm-restart, (2) R-curve continuation + un-post-retracted
    Riemannian L-BFGS polish, (3) Löwdin mask-projector localization of the CASSCF active
    space + Riemannian L-BFGS + un-post-retracted polish. Picks the strictly best converged
    (or lowest-energy) stationary point while preserving the original ``seed_energy``.
    """
    from pyscf import mcscf

    seed_e = float(vb_res.seed_energy)
    best = vb_res

    def _consider(cand) -> None:
        nonlocal best
        cand.seed_energy = seed_e
        if cand.success and not best.success:
            best = cand
        elif cand.success == best.success:
            if cand.fun < best.fun - 1.0e-9 or (
                abs(cand.fun - best.fun) <= 1.0e-9 and cand.grad_norm_proj < best.grad_norm_proj
            ):
                best = cand

    # 1. Warm-restart L-BFGS from current point (clears stalled curvature history)
    r1 = vb_model.optimize(best.x, maxiter=max(1000, maxiter), gtol=gtol)
    _consider(r1)
    if best.success:
        return best

    # 2. R-curve continuation (stays on adiabatic covalent dissociation sheet at stretched R)
    if prev_vb_orbs is not None:
        r_cont = vb_model.optimize(vb_model.pack(prev_vb_orbs), maxiter=1000, gtol=gtol)
        _consider(r_cont)
        if not best.success:
            r_cont_p = _optimize_without_post_retract(
                vb_model, r_cont.x, maxiter=2000, gtol=gtol
            )
            _consider(r_cont_p)
        if best.success:
            return best

    # 3. Löwdin mask-projector localization of the CASSCF active space
    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    Xi_s = (
        np.column_stack([x0_seed[p] for p, r in enumerate(roles) if r == "inactive"])
        if n_i > 0
        else np.zeros((ints.nao, 0), dtype=float)
    )
    Xa_s = np.column_stack([x0_seed[p] for p, r in enumerate(roles) if r == "active"])
    with contextlib.redirect_stdout(io.StringIO()):
        mc_tmp = mcscf.CASSCF(mf, n_a, nelec_act)
        mc_tmp.verbose = 0
        mc_tmp.conv_tol = 1.0e-10
        mc_tmp.conv_tol_grad = 1.0e-7
        mc_tmp.kernel(mo_coeff=orthonormal_mo_guess(Xi_s, Xa_s, ints.S))
    mo_c = np.asarray(mc_tmp.mo_coeff, dtype=float)
    if n_i > 0:
        Ci_ref, _ = _orthonormalize_spaces(Xi_s, np.zeros((ints.nao, 0)), ints.S)
        Ci_c = mo_c[:, :n_i]
        U, _, Vt = np.linalg.svd(Ci_ref.T @ ints.S @ Ci_c)
        Ci_al = Ci_c @ (Vt.T @ U.T)
        inact_list = [Ci_al[:, k] for k in range(n_i)]
    else:
        inact_list = []
    act_masks = [m_bl_lp[p] for p, r in enumerate(roles) if r == "active"]
    act_list = _localize_active_to_masks(mo_c[:, n_i : n_i + n_a], ints.S, act_masks)
    seed_loc = inact_list + act_list

    r_loc = vb_model.optimize(vb_model.pack(seed_loc), maxiter=1000, gtol=gtol)
    _consider(r_loc)
    if not best.success:
        r_loc_p = _optimize_without_post_retract(
            vb_model, vb_model.pack(seed_loc), maxiter=2000, gtol=gtol
        )
        _consider(r_loc_p)
        if not best.success:
            r_loc_p2 = _optimize_without_post_retract(
                vb_model, r_loc_p.x, maxiter=2000, gtol=gtol
            )
            _consider(r_loc_p2)

    return best


def measure_entry(
    system: str,
    basis: str,
    r_bohr: float,
    *,
    block: str = "a",
    r_label: str = "eq",
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    topology_override: Optional[
        Tuple[List[str], Tuple[int, int], List[np.ndarray], List[np.ndarray], List[np.ndarray]]
    ] = None,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
    return_vb_orbs: bool = False,
) -> Any:
    """Measure one ``(system, basis, r_bohr)`` entry with full (A)/(B)/(C) attribution."""
    from pyscf import mcscf

    pin_single_thread_env()
    spec = BLOCK_A_SPECS[system]
    net_spin = int(spec["net_spin"])

    deck = build_block_a_deck(system, basis, r_bohr)
    deck.ensure_atom_ids()
    active_atoms = list(deck.geometry)
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
    ints = build_sto6g_integrals(active_atoms, basis)

    if topology_override is not None:
        roles, nelec_act, x0_seed, m_bl_lp, m_deloc = topology_override
    else:
        r_eq = float(spec["r_grid"][0])
        if abs(r_bohr - r_eq) > 1.0e-9:
            eq_deck = build_block_a_deck(system, basis, r_eq)
            eq_deck.ensure_atom_ids()
            eq_atoms = list(eq_deck.geometry)
            eq_ints = build_sto6g_integrals(eq_atoms, basis)
            roles, nelec_act, x0_seed, m_bl_lp, m_deloc = build_bond_local_lp_and_deloc_masks(
                eq_atoms, eq_ints, net_spin=net_spin
            )
        else:
            roles, nelec_act, x0_seed, m_bl_lp, m_deloc = build_bond_local_lp_and_deloc_masks(
                active_atoms, ints, net_spin=net_spin
            )
    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    n_pairs = (n_a + 1) // 2
    pair_of_orb = [i // 2 for i in range(n_a)]
    pair_labels = [f"bond_{i}" for i in range(n_pairs)]

    # 1. Single-determinant mean-field baseline (RHF for closed-shell, ROHF for open-shell)
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    mf_kind = "RHF" if nelec_tot[0] == nelec_tot[1] else "ROHF"
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, mf_kind)
    e_hf = float(mf.e_tot)

    # 2. VB side: MaskedVB at bond_local_lp with variationally optimized orbitals
    vb_model = MaskedVB(ints, roles, m_bl_lp, nelec_act)
    x0_vb = vb_model.pack(x0_seed)
    vb_res = vb_model.optimize(x0_vb, maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model,
            vb_res,
            ints=ints,
            roles=roles,
            m_bl_lp=m_bl_lp,
            nelec_act=nelec_act,
            x0_seed=x0_seed,
            mf=mf,
            maxiter=maxiter,
            gtol=gtol,
            prev_vb_orbs=prev_vb_orbs,
        )
    e_seed_casci = float(vb_res.seed_energy)
    e_vb = float(vb_res.fun)
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    # 3. Delocalized MaskedVB + independent PySCF mcscf.CASSCF oracle on identical integrals
    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    x0_deloc = deloc_model.pack(vb_orbs)
    deloc_res = deloc_model.optimize(x0_deloc, maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))

    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    e_casscf = float(mc.e_tot)

    # If PySCF found a strictly lower basin than warm-started deloc, re-seed deloc from PySCF
    if deloc_res.fun - e_casscf > ORACLE_TOL_HA:
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        orbs_from_mc = [mo_c[:, i] for i in range(n_i + n_a)]
        deloc_res2 = deloc_model.optimize(deloc_model.pack(orbs_from_mc), maxiter=maxiter, gtol=gtol)
        if deloc_res2.fun < deloc_res.fun:
            deloc_res = deloc_res2

    oracle_parity_ha = abs(float(deloc_res.fun) - e_casscf)
    assert oracle_parity_ha <= ORACLE_TOL_HA, (
        f"Oracle parity violated for {system} {basis} R={r_bohr}: "
        f"|E_deloc - E_CASSCF| = {oracle_parity_ha:.3e} Ha > {ORACLE_TOL_HA:.1e} Ha"
    )

    # Extract CASSCF 1-/2-RDMs from converged mc.mo_coeff and Procrustes-align onto Ca_vb
    mo_casscf = np.asarray(mc.mo_coeff, dtype=float)
    Ci_cas = mo_casscf[:, :n_i]
    Ca_cas = mo_casscf[:, n_i : n_i + n_a]
    cas_state_raw = solve_active_rdm12(ints, Ci_cas, Ca_cas, nelec_act)
    cas_state = align_active_space_procrustes(Ca_vb, cas_state_raw, ints.S)

    # 4. Remainder & domain-cost quantities (recorded side by side, never conflated)
    delta_e_corr_ha = float(e_casscf - e_vb)
    # Clamp numerical noise above 0 (e.g. +1e-13 Ha when bond_local_lp == delocalized)
    if 0.0 < delta_e_corr_ha < 1.0e-9:
        delta_e_corr_ha = 0.0
    delta_e_domain_ha = float(e_vb - e_casscf)
    if -1.0e-9 < delta_e_domain_ha < 0.0:
        delta_e_domain_ha = 0.0

    # 5. Attribution (A): Nesbet eps_IJ from active 2-RDM cumulants
    attr_vb = extract_nesbet_pair_energies(
        vb_state["lambda2"], vb_state["eri_act"], pair_of_orb, pair_labels
    )
    attr_cas = extract_nesbet_pair_energies(
        cas_state["lambda2"], cas_state["eri_act"], pair_of_orb, pair_labels
    )
    delta_eps_ij = {
        k: float(attr_cas["eps_ij_ha"][k] - attr_vb["eps_ij_ha"][k])
        for k in attr_vb["eps_ij_ha"]
    }
    delta_nonadd_ha = float(attr_cas["nonadd_ha"] - attr_vb["nonadd_ha"])

    # Largest pair by |delta_eps_ij| (or largest |vb_eps_ij| if all deltas are zero)
    largest_pair = max(
        delta_eps_ij.keys(),
        key=lambda k: (abs(delta_eps_ij[k]), abs(attr_vb["eps_ij_ha"][k])),
    )
    sum_abs_delta_eps = sum(abs(v) for v in delta_eps_ij.values()) + abs(delta_nonadd_ha)
    largest_pair_fraction = (
        abs(delta_eps_ij[largest_pair]) / sum_abs_delta_eps
        if sum_abs_delta_eps > 1.0e-12
        else (1.0 if n_pairs == 1 else 0.0)
    )

    # 6. Attribution (B): decompose_total_energy on both references' 1-RDMs
    decomp_vb = run_1rdm_decomposition(
        ints, vb_state["Da"], vb_state["Db"], "localized_vb", act_Z, act_xyz
    )
    decomp_cas = run_1rdm_decomposition(
        ints, cas_state["Da"], cas_state["Db"], "casscf_oracle", act_Z, act_xyz
    )
    delta_1rdm_ha = float(decomp_cas["e_1rdm_ha"] - decomp_vb["e_1rdm_ha"])
    reconstructed_delta_e = (
        delta_1rdm_ha + sum(delta_eps_ij.values()) + delta_nonadd_ha
    )
    cross_check_residual_ha = abs(delta_e_corr_ha - reconstructed_delta_e)
    cross_check_within_1mha = (cross_check_residual_ha * HARTREE_TO_MHA) <= THRESHOLDS[
        "attribution_agreement_mha"
    ]

    # 7. Attribution (C): largest-pair ablation (cumulant + variational domain ablation)
    p1_lbl, p2_lbl = largest_pair.split("-")
    p1_idx = pair_labels.index(p1_lbl)
    p2_idx = pair_labels.index(p2_lbl)
    target_groups = (p1_idx,) if p1_idx == p2_idx else (p1_idx, p2_idx)

    vb_cum_abl = _ablate_pair_cumulant(
        vb_state["lambda2"], vb_state["eri_act"], pair_of_orb, target_groups
    )
    cas_cum_abl = _ablate_pair_cumulant(
        cas_state["lambda2"], cas_state["eri_act"], pair_of_orb, target_groups
    )
    # Removing target_groups changes (E_cas - E_vb) by -(delta_eps_ij[largest_pair])
    delta_e_ablated = delta_1rdm_ha + (cas_cum_abl - vb_cum_abl)
    cumulant_ablation_ha = float(delta_e_corr_ha - delta_e_ablated)
    ablation_agreement_mha = abs(cumulant_ablation_ha - delta_eps_ij[largest_pair]) * HARTREE_TO_MHA

    # Variational domain ablation: lift domain mask on target pair's active orbitals to delocalized
    m_abl = [m.copy() for m in m_bl_lp]
    all_ao = np.arange(int(ints.nao), dtype=int)
    act_counter = 0
    for p, role in enumerate(roles):
        if role == "active":
            if pair_of_orb[act_counter] in target_groups:
                m_abl[p] = all_ao.copy()
            act_counter += 1
    abl_model = MaskedVB(ints, roles, m_abl, nelec_act)
    abl_res = abl_model.optimize(abl_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    domain_ablation_ha = float(abl_res.fun - e_vb)

    entry = {
        "block": block,
        "system": system,
        "basis": basis,
        "r_bohr": float(r_bohr),
        "r_label": r_label,
        "geometry_bohr": [
            {"element": a.element, "xyz": [float(c) for c in a.xyz]} for a in active_atoms
        ],
        "active_space": {
            "label": f"CAS({sum(nelec_act)},{n_a})",
            "n_inactive": int(n_i),
            "n_active": int(n_a),
            "nelec_act": [int(nelec_act[0]), int(nelec_act[1])],
            "n_pairs": int(n_pairs),
            "pair_labels": pair_labels,
        },
        "e_vb_ha": e_vb,
        "e_casscf_ha": e_casscf,
        "e_deloc_masked_vb_ha": float(deloc_res.fun),
        "e_hf_ha": e_hf,
        "delta_e_corr_ha": delta_e_corr_ha,
        "delta_e_corr_mha": float(abs(delta_e_corr_ha) * HARTREE_TO_MHA),
        "delta_e_corr_ev": float(abs(delta_e_corr_ha) * HARTREE_TO_EV),
        "delta_e_domain_ha": delta_e_domain_ha,
        "delta_e_domain_ev": float(delta_e_domain_ha * HARTREE_TO_EV),
        "seed_casci_energy": e_seed_casci,
        "orbital_relaxation_lowering_ha": float(e_seed_casci - e_vb),
        "vb_converged": bool(vb_res.success),
        "vb_grad_norm_proj": float(vb_res.grad_norm_proj),
        "reference": {
            "kind": "pyscf_casscf_oracle",
            "oracle_parity_ha": float(oracle_parity_ha),
            "uncertainty_bound_ha": ORACLE_TOL_HA,
        },
        "pair_attribution": {
            "vb_eps_ij_ha": attr_vb["eps_ij_ha"],
            "casscf_eps_ij_ha": attr_cas["eps_ij_ha"],
            "delta_eps_ij_ha": delta_eps_ij,
            "vb_nonadd_ha": float(attr_vb["nonadd_ha"]),
            "casscf_nonadd_ha": float(attr_cas["nonadd_ha"]),
            "delta_nonadd_ha": delta_nonadd_ha,
            "largest_pair": largest_pair,
            "largest_pair_fraction": float(largest_pair_fraction),
            "ablation": {
                "pair": largest_pair,
                "cumulant_ablation_ha": cumulant_ablation_ha,
                "domain_ablation_ha": domain_ablation_ha,
                "agreement_with_2rdm_mha": float(ablation_agreement_mha),
                "within_1mha": bool(ablation_agreement_mha <= THRESHOLDS["attribution_agreement_mha"]),
            },
        },
        "decomposition": {
            "vb": decomp_vb,
            "casscf": decomp_cas,
            "delta_1rdm_ha": delta_1rdm_ha,
            "cross_check_residual_ha": float(cross_check_residual_ha),
            "cross_check_within_1mha": bool(cross_check_within_1mha),
        },
    }
    if return_vb_orbs:
        return entry, vb_orbs
    return entry


def measure_block_b_entry(
    path_point: str,
    basis: str,
    *,
    repo_root: Optional[Path] = None,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
    return_vb_orbs: bool = False,
) -> Any:
    """Measure one Block (b) EO->AA stationary-point entry with full (A)/(B)/(C) attribution."""
    from pyscf import mcscf
    from phatpsy.schema import CalculationDeck

    pin_single_thread_env()
    spec = BLOCK_B_SPECS[path_point]
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    deck_file = root / spec["deck_path"]
    deck = CalculationDeck.from_yaml(deck_file)
    deck.ensure_atom_ids()
    active_atoms = list(deck.geometry)
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
    ints = build_sto6g_integrals(active_atoms, basis)

    vb_specs = deck.control.vb_orbital_specs
    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms,
        ints,
        "bond_local",
        "all_electron",
        0,
        0,
        vb_orbital_specs=vb_specs,
        sto_ng_primitives=6,
    )
    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]

    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    n_pairs = (n_a + 1) // 2
    pair_of_orb = [i // 2 for i in range(n_a)]
    pair_labels = [f"reactive_{i}" for i in range(n_pairs)]

    # 1. Single-determinant RHF baseline
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")
    e_hf = float(mf.e_tot)

    # 2. VB side: MaskedVB with deck's localized domains and optimized orbitals
    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    x0_vb = vb_model.pack(x0_seed)
    vb_res = vb_model.optimize(x0_vb, maxiter=maxiter, gtol=gtol)
    if not vb_res.success:
        vb_res = _recover_vb_convergence(
            vb_model,
            vb_res,
            ints=ints,
            roles=roles,
            m_bl_lp=m_vb,
            nelec_act=nelec_act,
            x0_seed=x0_seed,
            mf=mf,
            maxiter=maxiter,
            gtol=gtol,
            prev_vb_orbs=prev_vb_orbs,
        )
    e_seed_casci = float(vb_res.seed_energy)
    e_vb = float(vb_res.fun)
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    # 3. Delocalized MaskedVB + independent PySCF mcscf.CASSCF oracle on identical integrals
    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))

    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    e_casscf = float(mc.e_tot)

    if deloc_res.fun - e_casscf > ORACLE_TOL_HA:
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        orbs_from_mc = [mo_c[:, i] for i in range(n_i + n_a)]
        deloc_res2 = deloc_model.optimize(deloc_model.pack(orbs_from_mc), maxiter=maxiter, gtol=gtol)
        if deloc_res2.fun < deloc_res.fun:
            deloc_res = deloc_res2

    oracle_parity_ha = abs(float(deloc_res.fun) - e_casscf)
    assert oracle_parity_ha <= ORACLE_TOL_HA, (
        f"Oracle parity violated for {path_point} {basis}: "
        f"|E_deloc - E_CASSCF| = {oracle_parity_ha:.3e} Ha > {ORACLE_TOL_HA:.1e} Ha"
    )

    mo_casscf = np.asarray(mc.mo_coeff, dtype=float)
    Ci_cas = mo_casscf[:, :n_i]
    Ca_cas = mo_casscf[:, n_i : n_i + n_a]
    cas_state_raw = solve_active_rdm12(ints, Ci_cas, Ca_cas, nelec_act)
    cas_state = align_active_space_procrustes(Ca_vb, cas_state_raw, ints.S)

    # 4. Remainder & domain cost (recorded side by side)
    delta_e_corr_ha = float(e_casscf - e_vb)
    if 0.0 < delta_e_corr_ha < 1.0e-9:
        delta_e_corr_ha = 0.0
    delta_e_domain_ha = float(e_vb - e_casscf)
    if -1.0e-9 < delta_e_domain_ha < 0.0:
        delta_e_domain_ha = 0.0

    # 5. Attribution (A): Nesbet eps_IJ
    attr_vb = extract_nesbet_pair_energies(
        vb_state["lambda2"], vb_state["eri_act"], pair_of_orb, pair_labels
    )
    attr_cas = extract_nesbet_pair_energies(
        cas_state["lambda2"], cas_state["eri_act"], pair_of_orb, pair_labels
    )
    delta_eps_ij = {
        k: float(attr_cas["eps_ij_ha"][k] - attr_vb["eps_ij_ha"][k])
        for k in attr_vb["eps_ij_ha"]
    }
    delta_nonadd_ha = float(attr_cas["nonadd_ha"] - attr_vb["nonadd_ha"])
    largest_pair = max(
        delta_eps_ij.keys(),
        key=lambda k: (abs(delta_eps_ij[k]), abs(attr_vb["eps_ij_ha"][k])),
    )
    sum_abs_delta_eps = sum(abs(v) for v in delta_eps_ij.values()) + abs(delta_nonadd_ha)
    largest_pair_fraction = (
        abs(delta_eps_ij[largest_pair]) / sum_abs_delta_eps
        if sum_abs_delta_eps > 1.0e-12
        else (1.0 if n_pairs == 1 else 0.0)
    )

    # 6. Attribution (B): decompose_total_energy on 1-RDMs
    decomp_vb = run_1rdm_decomposition(
        ints, vb_state["Da"], vb_state["Db"], "localized_vb", act_Z, act_xyz
    )
    decomp_cas = run_1rdm_decomposition(
        ints, cas_state["Da"], cas_state["Db"], "casscf_oracle", act_Z, act_xyz
    )
    delta_1rdm_ha = float(decomp_cas["e_1rdm_ha"] - decomp_vb["e_1rdm_ha"])
    reconstructed_delta_e = delta_1rdm_ha + sum(delta_eps_ij.values()) + delta_nonadd_ha
    cross_check_residual_ha = abs(delta_e_corr_ha - reconstructed_delta_e)
    cross_check_within_1mha = (cross_check_residual_ha * HARTREE_TO_MHA) <= THRESHOLDS[
        "attribution_agreement_mha"
    ]

    # 7. Attribution (C): largest-pair ablation
    p1_lbl, p2_lbl = largest_pair.split("-")
    p1_idx = pair_labels.index(p1_lbl)
    p2_idx = pair_labels.index(p2_lbl)
    target_groups = (p1_idx,) if p1_idx == p2_idx else (p1_idx, p2_idx)

    vb_cum_abl = _ablate_pair_cumulant(
        vb_state["lambda2"], vb_state["eri_act"], pair_of_orb, target_groups
    )
    cas_cum_abl = _ablate_pair_cumulant(
        cas_state["lambda2"], cas_state["eri_act"], pair_of_orb, target_groups
    )
    delta_e_ablated = delta_1rdm_ha + (cas_cum_abl - vb_cum_abl)
    cumulant_ablation_ha = float(delta_e_corr_ha - delta_e_ablated)
    ablation_agreement_mha = abs(cumulant_ablation_ha - delta_eps_ij[largest_pair]) * HARTREE_TO_MHA

    m_abl = [m.copy() for m in m_vb]
    act_counter = 0
    for p, role in enumerate(roles):
        if role == "active":
            if pair_of_orb[act_counter] in target_groups:
                m_abl[p] = all_ao.copy()
            act_counter += 1
    abl_model = MaskedVB(ints, roles, m_abl, nelec_act)
    abl_res = abl_model.optimize(abl_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    domain_ablation_ha = float(abl_res.fun - e_vb)

    entry = {
        "block": "b",
        "system": spec["system"],
        "path_point": path_point,
        "deck_path": spec["deck_path"],
        "geometry_source": spec["geometry_source"],
        "basis": basis,
        "r_bohr": None,
        "r_label": path_point,
        "geometry_bohr": [
            {"element": a.element, "xyz": [float(c) for c in a.xyz]} for a in active_atoms
        ],
        "active_space": {
            "label": f"CAS({sum(nelec_act)},{n_a})",
            "n_inactive": int(n_i),
            "n_active": int(n_a),
            "nelec_act": [int(nelec_act[0]), int(nelec_act[1])],
            "n_pairs": int(n_pairs),
            "pair_labels": pair_labels,
        },
        "e_vb_ha": e_vb,
        "e_casscf_ha": e_casscf,
        "e_deloc_masked_vb_ha": float(deloc_res.fun),
        "e_hf_ha": e_hf,
        "delta_e_corr_ha": delta_e_corr_ha,
        "delta_e_corr_mha": float(abs(delta_e_corr_ha) * HARTREE_TO_MHA),
        "delta_e_corr_ev": float(abs(delta_e_corr_ha) * HARTREE_TO_EV),
        "delta_e_domain_ha": delta_e_domain_ha,
        "delta_e_domain_ev": float(delta_e_domain_ha * HARTREE_TO_EV),
        "seed_casci_energy": e_seed_casci,
        "orbital_relaxation_lowering_ha": float(e_seed_casci - e_vb),
        "vb_converged": bool(vb_res.success),
        "vb_grad_norm_proj": float(vb_res.grad_norm_proj),
        "reference": {
            "kind": "pyscf_casscf_oracle",
            "oracle_parity_ha": float(oracle_parity_ha),
            "uncertainty_bound_ha": ORACLE_TOL_HA,
        },
        "pair_attribution": {
            "vb_eps_ij_ha": attr_vb["eps_ij_ha"],
            "casscf_eps_ij_ha": attr_cas["eps_ij_ha"],
            "delta_eps_ij_ha": delta_eps_ij,
            "vb_nonadd_ha": float(attr_vb["nonadd_ha"]),
            "casscf_nonadd_ha": float(attr_cas["nonadd_ha"]),
            "delta_nonadd_ha": delta_nonadd_ha,
            "largest_pair": largest_pair,
            "largest_pair_fraction": float(largest_pair_fraction),
            "ablation": {
                "pair": largest_pair,
                "cumulant_ablation_ha": cumulant_ablation_ha,
                "domain_ablation_ha": domain_ablation_ha,
                "agreement_with_2rdm_mha": float(ablation_agreement_mha),
                "within_1mha": bool(ablation_agreement_mha <= THRESHOLDS["attribution_agreement_mha"]),
            },
        },
        "decomposition": {
            "vb": decomp_vb,
            "casscf": decomp_cas,
            "delta_1rdm_ha": delta_1rdm_ha,
            "cross_check_residual_ha": float(cross_check_residual_ha),
            "cross_check_within_1mha": bool(cross_check_within_1mha),
        },
    }
    if return_vb_orbs:
        return entry, vb_orbs
    return entry
