#!/usr/bin/env python3
"""
Stage 5 virial measurement script for the two Held-Out adsorbate-surface systems
(CO/Ni(100) and NO/Ni4Ni9(100)), reusing the exact Stage 4 geometries, bases, and
clusters from ``tools/validate_env_boundary_curves.py``.

Computes:
  1. Equilibrium z bracketing under ``model_potential``:
     - CO/Ni(100): scan z in [3.6, 3.8, 4.0] Bohr around the Stage 4 minimum (3.8 Bohr).
     - NO/Ni4Ni9(100): extend inward z in [2.5, 2.6, 2.8, 3.0, 3.2] Bohr. If no genuine
       minimum is bracketed by z = 2.5 Bohr, stop at z = 2.5 and record ``minimum_bracketed = False``.
  2. Physically consistent virial ratios -V/T for BOTH ``model_potential`` (under test)
     and ``exact_joint_pk`` (reference):
     - Full embedded system: -V_total / T_total = -(E_total - T_total) / T_total,
       where T_total = Tr(D_active T_active) + sum_E Tr(D_tot_E T_EE).
     - Active subsystem (with frozen spectator self-energies subtracted):
       -V_active / T_active = -((E_total - E_spec_internal) - T_active) / T_active.

Note on ``vb_driver.py``'s ``virial_ratio``:
  On the embedded path (``phatpsy/vb_driver.py:2496-2505``), ``kinetic_energy`` covers
  only active-region AOs (``Tr(dm1_ao_bare * bare_T)``) while ``total_energy`` includes
  frozen spectator internal energies (``include_internal_env_energy=True``). Computing
  T_total = T_active + T_spec restores exact consistency between E and T across the
  full embedded system.

Writes committed JSON (``data/diagnostics/env_virial_ni_systems.json``) and Markdown
(``data/diagnostics/env_virial_ni_systems.md``) reports.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
    one_center_ao_matrices,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from tools.validate_env_boundary_curves import _ni_spectator_env

VIRIAL_BOUND = 0.05


def _solve_scf_with_density(
    ints: Any, n_alpha: int, n_beta: int, *, max_iter: int = 160
) -> Tuple[float, np.ndarray, float]:
    """Solve RHF/UHF in the positive-eigenvalue subspace of ``ints.S``, returning
    ``(total_energy_ha, D_tot_ao, lambda_min_S_eff)``."""
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, vs = np.linalg.eigh(S)
    keep = ws > 1.0e-6
    lmin = float(np.min(ws[keep]))
    X = vs[:, keep] * (ws[keep] ** -0.5)[None, :]
    n = S.shape[0]
    Jm = ints.eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(ints.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    _, c0 = np.linalg.eigh(X.T @ h @ X)
    Ca = X @ c0[:, :n_alpha]
    Cb = X @ c0[:, :n_beta]
    Da = Ca @ Ca.T
    Db = Cb @ Cb.T
    for _ in range(max_iter):
        Dt = Da + Db
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Fa = 0.5 * ((h + J - (Km @ Da.ravel()).reshape(n, n)) + (h + J - (Km @ Da.ravel()).reshape(n, n)).T)
        Fb = 0.5 * ((h + J - (Km @ Db.ravel()).reshape(n, n)) + (h + J - (Km @ Db.ravel()).reshape(n, n)).T)
        _, va = np.linalg.eigh(X.T @ Fa @ X)
        _, vb = np.linalg.eigh(X.T @ Fb @ X)
        Da_n = (X @ va[:, :n_alpha]) @ (X @ va[:, :n_alpha]).T
        Db_n = (X @ vb[:, :n_beta]) @ (X @ vb[:, :n_beta]).T
        if max(float(np.max(np.abs(Da_n - Da))), float(np.max(np.abs(Db_n - Db)))) < 1.0e-10:
            Da, Db = Da_n, Db_n
            break
        Da = 0.6 * Da + 0.4 * Da_n
        Db = 0.6 * Db + 0.4 * Db_n
    Dt = Da + Db
    J = (Jm @ Dt.ravel()).reshape(n, n)
    Fa = h + J - (Km @ Da.ravel()).reshape(n, n)
    Fb = h + J - (Km @ Db.ravel()).reshape(n, n)
    e_tot = float(0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + ints.vnn)
    return e_tot, Dt, lmin


def _spectator_kinetic_and_internal_energy(
    envs: Sequence[FrozenEnvironmentAtom],
) -> Tuple[float, float]:
    """Return ``(T_spec_total, E_spec_internal_total)`` across all frozen spectator atoms."""
    t_sum = 0.0
    e_sum = 0.0
    for E in envs:
        S_EE, T_EE, V_EE, eri_EE = one_center_ao_matrices(E.basis, E.z_nuc)
        n_E = len(E.basis)
        Jm_E = eri_EE.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_EE.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)
        S_orb = 0.5 * (E.C_occ.T @ S_EE @ E.C_occ + (E.C_occ.T @ S_EE @ E.C_occ).T)
        w, v = np.linalg.eigh(S_orb)
        C_orth = E.C_occ @ ((v * (np.maximum(w, 1.0e-12) ** -0.5)[None, :]) @ v.T)
        w_occ = np.asarray(E.occ_weights, dtype=float).ravel() if E.occ_weights is not None else np.ones(C_orth.shape[1])
        D_half = (C_orth * w_occ[None, :]) @ C_orth.T
        D_tot = 2.0 * D_half
        J_EE = (Jm_E @ D_half.ravel()).reshape(n_E, n_E)
        K_EE = (Km_E @ D_half.ravel()).reshape(n_E, n_E)
        F_EE = T_EE + V_EE + 2.0 * J_EE - K_EE
        t_sum += float(np.sum(D_tot * T_EE))
        e_sum += float(np.sum(D_half * (T_EE + V_EE + F_EE)))
    return t_sum, e_sum


def _measure_point(
    act_ints: Any,
    act_charges: Sequence[float],
    act_coords: Sequence[Tuple[float, float, float]],
    envs: Sequence[FrozenEnvironmentAtom],
    n_alpha: int,
    n_beta: int,
    t_spec: float,
    e_spec_int: float,
    *,
    method: str,
    n_eta: int = 20,
    n_phi: int = 10,
    lmax_exch: int = 8,
) -> Dict[str, Any]:
    if method == "model_potential":
        ints = embed_model_potential_spectators(act_ints, act_charges, act_coords, envs)
    elif method == "exact_joint_pk":
        ints = embed_polyatomic_in_environment(
            act_ints, act_charges, act_coords, envs, n_eta=n_eta, n_phi=n_phi, lmax_exch=lmax_exch
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    e_tot, D_act, lmin = _solve_scf_with_density(ints, n_alpha, n_beta)
    t_act = float(np.sum(D_act * act_ints.T))
    t_tot = t_act + t_spec
    v_tot = e_tot - t_tot
    virial_full = float(-v_tot / t_tot)

    e_act_sub = e_tot - e_spec_int
    v_act_sub = e_act_sub - t_act
    virial_act_sub = float(-v_act_sub / t_act)

    return {
        "method": method,
        "E_total_ha": float(e_tot),
        "T_active_ha": float(t_act),
        "T_spectators_ha": float(t_spec),
        "T_total_ha": float(t_tot),
        "V_total_ha": float(v_tot),
        "virial_ratio": virial_full,
        "virial_deviation": float(abs(virial_full - 2.0)),
        "passes_bound": bool(abs(virial_full - 2.0) <= VIRIAL_BOUND),
        "active_subsystem_virial_ratio": virial_act_sub,
        "active_subsystem_virial_deviation": float(abs(virial_act_sub - 2.0)),
        "lambda_min_S_eff": float(lmin),
    }


def render_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    lines: List[str] = [
        "# Stage 5 Virial Measurement: Held-Out Adsorbate-Surface Systems",
        "",
        f"- **Generated:** `{meta['generated_utc']}`",
        f"- **Provenance script:** `{meta['script']}`",
        f"- **Base commit:** `{meta['base_commit']}`",
        f"- **Virial bound:** `|-V/T - 2.0| <= {meta['virial_bound']:.2f}` (gated on `model_potential`)",
        f"- **Embedded virial definition:** {meta['virial_definition']}",
        "",
        "| System | z (Bohr) | Minimum Bracketed? | Method | -V/T (Full Embedded) | |-V/T - 2.0| | -V/T (Active Subsys) | Bound (<= 0.05) |",
        "| :--- | ---: | :---: | :--- | ---: | ---: | ---: | :---: |",
    ]
    for sys_rec in payload["systems"]:
        br = "Yes" if sys_rec["minimum_bracketed"] else "No (edge z=2.5)"
        for m_key in ("model_potential", "exact_joint_pk"):
            m = sys_rec["measurements"][m_key]
            status = "PASS" if m["passes_bound"] else "FAIL"
            lines.append(
                f"| {sys_rec['system']} | {sys_rec['z_evaluated_bohr']:.2f} | {br} | `{m_key}` | "
                f"{m['virial_ratio']:.6f} | {m['virial_deviation']:.6f} | "
                f"{m['active_subsystem_virial_ratio']:.6f} | {status} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    surf_coords = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
    sub_coords = [
        (2.35, 2.35, -3.32), (-2.35, 2.35, -3.32), (2.35, -2.35, -3.32), (-2.35, -2.35, -3.32)
    ]
    surf_envs = [_ni_spectator_env(c, "SZ") for c in surf_coords]
    ring8_envs = surf_envs + [_ni_spectator_env(c, "SZ") for c in sub_coords]

    t_spec_4, e_spec_4 = _spectator_kinetic_and_internal_energy(surf_envs)
    t_spec_8, e_spec_8 = _spectator_kinetic_and_internal_energy(ring8_envs)

    # 1. CO/Ni(100): refine scan around z = 3.8 Bohr (z = 3.6, 3.8, 4.0)
    co_scan: List[Dict[str, float]] = []
    for z in (3.6, 3.8, 4.0):
        cC, cO = (0.0, 0.0, z), (0.0, 0.0, z + 2.132)
        act_co = sto_ng_ao_integrals([(6.0, cC, atom_basis(cC, "C", "SZ")), (8.0, cO, atom_basis(cO, "O", "SZ"))], n_prim=8)
        imp = embed_model_potential_spectators(act_co, [6.0, 8.0], [cC, cO], surf_envs)
        e_mp, _, _ = _solve_scf_with_density(imp, 7, 7)
        co_scan.append({"z_bohr": z, "E_mp_ha": e_mp})
    co_min_idx = int(np.argmin([p["E_mp_ha"] for p in co_scan]))
    co_bracketed = 0 < co_min_idx < len(co_scan) - 1
    z_co = co_scan[co_min_idx]["z_bohr"]

    cC, cO = (0.0, 0.0, z_co), (0.0, 0.0, z_co + 2.132)
    act_co = sto_ng_ao_integrals([(6.0, cC, atom_basis(cC, "C", "SZ")), (8.0, cO, atom_basis(cO, "O", "SZ"))], n_prim=8)
    co_mp = _measure_point(act_co, [6.0, 8.0], [cC, cO], surf_envs, 7, 7, t_spec_4, e_spec_4, method="model_potential")
    co_pk = _measure_point(
        act_co, [6.0, 8.0], [cC, cO], surf_envs, 7, 7, t_spec_4, e_spec_4, method="exact_joint_pk", n_eta=20, n_phi=10, lmax_exch=8
    )

    # 2. NO/Ni4Ni9(100): extend inward z = 2.5, 2.6, 2.8, 3.0, 3.2 Bohr
    no_scan: List[Dict[str, float]] = []
    for z in (2.5, 2.6, 2.8, 3.0, 3.2):
        cN, cO = (0.0, 0.0, z), (0.0, 0.0, z + 2.175)
        act_no = sto_ng_ao_integrals([(7.0, cN, atom_basis(cN, "N", "SZ")), (8.0, cO, atom_basis(cO, "O", "SZ"))], n_prim=8)
        imp = embed_model_potential_spectators(act_no, [7.0, 8.0], [cN, cO], ring8_envs)
        e_mp, _, _ = _solve_scf_with_density(imp, 8, 7)
        no_scan.append({"z_bohr": z, "E_mp_ha": e_mp})
    no_min_idx = int(np.argmin([p["E_mp_ha"] for p in no_scan]))
    no_bracketed = 0 < no_min_idx < len(no_scan) - 1
    z_no = no_scan[no_min_idx]["z_bohr"]

    cN, cO = (0.0, 0.0, z_no), (0.0, 0.0, z_no + 2.175)
    act_no = sto_ng_ao_integrals([(7.0, cN, atom_basis(cN, "N", "SZ")), (8.0, cO, atom_basis(cO, "O", "SZ"))], n_prim=8)
    no_mp = _measure_point(act_no, [7.0, 8.0], [cN, cO], ring8_envs, 8, 7, t_spec_8, e_spec_8, method="model_potential")
    no_pk = _measure_point(
        act_no, [7.0, 8.0], [cN, cO], ring8_envs, 8, 7, t_spec_8, e_spec_8, method="exact_joint_pk", n_eta=18, n_phi=8, lmax_exch=8
    )

    payload: Dict[str, Any] = {
        "metadata": {
            "stage": "Stage 5 — Virial Ratio Audit (Held-Out Adsorbate-Surface Systems)",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script": "tools/measure_env_virial_ni.py",
            "base_commit": "e22dddc",
            "virial_bound": VIRIAL_BOUND,
            "virial_definition": (
                "Full embedded system -V_total/T_total = -(E_total - T_total)/T_total with "
                "T_total = Tr(D_active T_active) + sum_E Tr(D_tot_E T_EE), because vb_driver.py:2496-2505 "
                "computes active-only T_active while total_energy includes frozen spectator internal energies."
            ),
        },
        "systems": [
            {
                "system": "CO/Ni(100)",
                "basis": "SZ",
                "cluster": "4-Ni surface ring",
                "z_evaluated_bohr": float(z_co),
                "minimum_bracketed": bool(co_bracketed),
                "scan_points": co_scan,
                "measurements": {
                    "model_potential": co_mp,
                    "exact_joint_pk": co_pk,
                },
            },
            {
                "system": "NO/Ni4Ni9(100)",
                "basis": "SZ",
                "cluster": "8-Ni (4 surface + 4 subsurface) cluster, open-shell doublet",
                "z_evaluated_bohr": float(z_no),
                "minimum_bracketed": bool(no_bracketed),
                "note": (
                    "No minimum appeared by z = 2.5 Bohr in the Stage 4 outer-ring spectator setup "
                    "(no central top-site Ni1 at origin); virial evaluated at the inward scan edge z = 2.5 Bohr."
                    if not no_bracketed else "Genuine minimum bracketed."
                ),
                "scan_points": no_scan,
                "measurements": {
                    "model_potential": no_mp,
                    "exact_joint_pk": no_pk,
                },
            },
        ],
    }

    json_out = Path("data/diagnostics/env_virial_ni_systems.json")
    md_out = Path("data/diagnostics/env_virial_ni_systems.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")

    for s in payload["systems"]:
        mp = s["measurements"]["model_potential"]
        pk = s["measurements"]["exact_joint_pk"]
        print(
            f"{s['system']:15s} z={s['z_evaluated_bohr']:.2f} (bracketed={s['minimum_bracketed']}): "
            f"MP -V/T={mp['virial_ratio']:.6f} (act={mp['active_subsystem_virial_ratio']:.6f}, pass={mp['passes_bound']}) | "
            f"E3 -V/T={pk['virial_ratio']:.6f} (act={pk['active_subsystem_virial_ratio']:.6f})"
        )
    print(f"Wrote {json_out} and {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
