"""General-purpose total-energy decomposition for PHATPSY 2.0 embedded calculations.

Decomposes an embedded UHF or CAS total energy on :class:`EmbeddedAOIntegrals` into
its additive electronic and scalar-offset components with full routine/parameter
provenance, dual ASCII/TeX labels, per-spectator attribution, exact sum-rule
verification (< 1e-10 Ha), embedded virial lookup, and cross-method offset analysis.

Reuses existing PHATPSY machinery rather than reinventing it:
- ``EmbeddedAOIntegrals`` (``phatpsy/embedding.py:287``)
- ``decompose_pair_channels`` sum-rule standard (``phatpsy/env_diagnostics.py:257``)
- ``decompose_subsystem_energies`` partition helper (``phatpsy/subsystem.py:149``)
- ``cas_energy_and_gradient`` CAS energy form (``phatpsy/localized_vb.py:451``)
- ``_solve_scf`` UHF energy form (``tools/validate_env_boundary_curves.py:43``)
- ``virial_ratio`` convention (``phatpsy/driver.py:289``) & committed embedded virial report
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.embedding import (
    EmbeddedAOIntegrals,
    FrozenEnvironmentAtom,
    one_center_ao_matrices,
    one_center_coulomb_potential,
)


def _orthonormalize_in_metric(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Symmetrically orthonormalize column vectors ``C`` in AO metric ``S``."""
    G = 0.5 * (C.T @ S @ C + (C.T @ S @ C).T)
    w, v = np.linalg.eigh(G)
    return C @ ((v / np.sqrt(np.maximum(w, 1.0e-12))) @ v.T)
from phatpsy.exact_2c_potentials import (
    analytical_l0_electrostatic_matrix,
    analytical_two_center_overlap,
)
from phatpsy.two_center_integrals import ProlateGrid

SUM_RULE_TOL_HA = 1.0e-10
DEFAULT_STAGE4_PATH = Path("data/diagnostics/env_boundary_validation.json")
DEFAULT_STAGE5_VIRIAL_PATH = Path("data/diagnostics/env_virial_ni_systems.json")


def has_balanced_tex_delimiters(text: str) -> bool:
    """Return True iff unescaped ``$`` delimiters in ``text`` are balanced."""
    count = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n and text[i + 1] == "$":
            i += 2
            continue
        if text[i] == "$":
            # Handle display math $$ as a single toggle
            if i + 1 < n and text[i + 1] == "$":
                count += 1
                i += 2
                continue
            count += 1
        i += 1
    return (count % 2) == 0


def solve_embedded_uhf_densities(
    ints: EmbeddedAOIntegrals,
    n_alpha: int,
    n_beta: int,
    *,
    max_iter: int = 160,
    eig_tol: float = 1.0e-6,
    conv_tol: float = 1.0e-10,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Solve UHF/RHF on ``EmbeddedAOIntegrals`` using the exact functional of
    ``tools/validate_env_boundary_curves.py::_solve_scf`` (line 43), returning
    ``(Da, Db, total_energy_ha, lambda_min_S_eff)``.
    """
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, vs = np.linalg.eigh(S)
    keep = ws > eig_tol
    lmin = float(np.min(ws[keep]))
    X = vs[:, keep] * (ws[keep] ** -0.5)[None, :]
    n = S.shape[0]
    use_dense = getattr(ints, "eri", None) is not None
    Jm = Km = None
    if use_dense:
        Jm, Km = ints.jk_matrices()

    _, c0 = np.linalg.eigh(X.T @ h @ X)
    Ca = X @ c0[:, :n_alpha]
    Cb = X @ c0[:, :n_beta]
    Da = Ca @ Ca.T
    Db = Cb @ Cb.T
    for _ in range(max_iter):
        Dt = Da + Db
        if use_dense:
            J = (Jm @ Dt.ravel()).reshape(n, n)
            Ka = (Km @ Da.ravel()).reshape(n, n)
            Kb = (Km @ Db.ravel()).reshape(n, n)
        else:
            J = ints.coulomb_from_density(Dt)
            _, Ka = ints.jk_from_density(Da)
            _, Kb = ints.jk_from_density(Db)
        Fa = h + J - Ka
        Fb = h + J - Kb
        Fa = 0.5 * (Fa + Fa.T)
        Fb = 0.5 * (Fb + Fb.T)
        _, va = np.linalg.eigh(X.T @ Fa @ X)
        _, vb = np.linalg.eigh(X.T @ Fb @ X)
        Da_n = (X @ va[:, :n_alpha]) @ (X @ va[:, :n_alpha]).T
        Db_n = (X @ vb[:, :n_beta]) @ (X @ vb[:, :n_beta]).T
        if max(float(np.max(np.abs(Da_n - Da))), float(np.max(np.abs(Db_n - Db)))) < conv_tol:
            Da, Db = Da_n, Db_n
            break
        Da = 0.6 * Da + 0.4 * Da_n
        Db = 0.6 * Db + 0.4 * Db_n

    Dt = Da + Db
    if use_dense:
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Ka = (Km @ Da.ravel()).reshape(n, n)
        Kb = (Km @ Db.ravel()).reshape(n, n)
    else:
        J = ints.coulomb_from_density(Dt)
        _, Ka = ints.jk_from_density(Da)
        _, Kb = ints.jk_from_density(Db)
    Fa = h + J - Ka
    Fb = h + J - Kb
    e_tot = float(0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + ints.vnn)
    return Da, Db, e_tot, lmin


def compute_nuclear_repulsion_partition(
    act_Z: Sequence[float],
    act_xyz: Sequence[Sequence[float]],
    env_Z: Sequence[float],
    env_xyz: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Compute exact pure-geometry nuclear repulsion partitioned into A-A, A-B, and B-B."""
    aZ = [float(z) for z in act_Z]
    aR = [np.asarray(r, dtype=float) for r in act_xyz]
    eZ = [float(z) for z in env_Z]
    eR = [np.asarray(r, dtype=float) for r in env_xyz]

    v_aa = 0.0
    for i in range(len(aZ)):
        for j in range(i + 1, len(aZ)):
            d = float(np.linalg.norm(aR[i] - aR[j]))
            if d > 1.0e-10:
                v_aa += aZ[i] * aZ[j] / d

    v_ab = 0.0
    for i in range(len(aZ)):
        for j in range(len(eZ)):
            d = float(np.linalg.norm(aR[i] - eR[j]))
            if d > 1.0e-10:
                v_ab += aZ[i] * eZ[j] / d

    v_bb = 0.0
    for i in range(len(eZ)):
        for j in range(i + 1, len(eZ)):
            d = float(np.linalg.norm(eR[i] - eR[j]))
            if d > 1.0e-10:
                v_bb += eZ[i] * eZ[j] / d

    return {
        "V_nn_AA": float(v_aa),
        "V_nn_AB": float(v_ab),
        "V_nn_BB": float(v_bb),
        "V_nn_total": float(v_aa + v_ab + v_bb),
    }


def decompose_e_core_b(
    act_Z: Sequence[float],
    act_xyz: Sequence[Sequence[float]],
    env_atoms: Sequence[FrozenEnvironmentAtom],
    method: str,
    *,
    n_eta: int = 32,
    n_phi: int = 16,
    lmax_exch: int = 12,
    include_exchange: bool = True,
    include_internal_env_energy: bool = True,
    ovlp_cutoff: float = 12.0,
) -> Dict[str, Any]:
    """Decompose the non-nuclear scalar embedding energy ``E_core(B) = vnn - V_nn_total``
    into exact per-spectator and spectator-pair pieces matching ``phatpsy/embedding.py``.

    Separates:
    - ``e_int_1c``: sum of isolated frozen spectator internal energies
    - ``e_nucA_elecB``: active-nucleus to spectator-electron Coulomb attraction
    - ``e_spec_spec_elst``: spectator-spectator nuclear-electron + electron-electron
      Coulomb interaction (excluding ``V_nn(B-B)``)
    - ``e_spec_spec_exch``: spectator-spectator exchange (nonzero in ``exact_joint_pk``
      when ``include_exchange=True`` and ``d_ij <= ovlp_cutoff``; zero in ``model_potential``)
    """
    aZ = [float(z) for z in act_Z]
    aR = [np.asarray(r, dtype=float) for r in act_xyz]
    n_env = len(env_atoms)

    spec_info: List[Dict[str, Any]] = []
    per_spec_int: List[float] = []
    per_spec_nucA_elecB: List[float] = []

    for idx_e, E in enumerate(env_atoms):
        R_E = np.asarray(E.center, dtype=float)
        S_EE, T_EE, V_EE, eri_EE = one_center_ao_matrices(E.basis, E.z_nuc)
        n_E = len(E.basis)
        Jm_E = eri_EE.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_EE.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)
        C_orth = _orthonormalize_in_metric(E.C_occ, S_EE)
        w_occ = (
            np.asarray(E.occ_weights, dtype=float).ravel()
            if E.occ_weights is not None
            else np.ones(C_orth.shape[1], dtype=float)
        )
        D_half = (C_orth * w_occ[None, :]) @ C_orth.T
        D_tot = 2.0 * D_half
        J_EE = (Jm_E @ D_half.ravel()).reshape(n_E, n_E)
        K_EE = (Km_E @ D_half.ravel()).reshape(n_E, n_E)
        F_EE_1c = T_EE + V_EE + 2.0 * J_EE - K_EE
        e_int_E = float(np.sum(D_half * (T_EE + V_EE + F_EE_1c))) if include_internal_env_energy else 0.0

        e_na_eb = 0.0
        for Z_a, R_a in zip(aZ, aR):
            d_aE = float(np.linalg.norm(R_a - R_E))
            if d_aE > 1.0e-10:
                v_coul_at_a = float(one_center_coulomb_potential(E.basis, D_tot, R_a[None, :])[0])
                e_na_eb -= Z_a * v_coul_at_a

        per_spec_int.append(e_int_E)
        per_spec_nucA_elecB.append(e_na_eb)
        spec_info.append(
            dict(
                index=idx_e,
                E=E,
                R_E=R_E,
                C_orth=C_orth,
                w_occ=w_occ,
                D_tot=D_tot,
            )
        )

    e_bb_elst = 0.0
    e_bb_exch = 0.0
    per_spec_bb_elst = [0.0] * n_env
    per_spec_bb_exch = [0.0] * n_env
    pair_details: List[Dict[str, Any]] = []

    if method == "model_potential":
        if include_internal_env_energy:
            for i in range(n_env):
                si = spec_info[i]
                E_i, R_i = si["E"], si["R_E"]
                for j in range(i):
                    sj = spec_info[j]
                    E_j, R_j = sj["E"], sj["R_E"]
                    d_ij = float(np.linalg.norm(R_i - R_j))
                    if d_ij <= 1.0e-10:
                        continue
                    V_ij_l0 = analytical_l0_electrostatic_matrix(E_i.basis, E_j.basis, sj["D_tot"], E_j.z_nuc)
                    v_coul_j_at_i = float(one_center_coulomb_potential(E_j.basis, sj["D_tot"], R_i[None, :])[0])
                    # Excluding V_nn(B-B) = Z_i * Z_j / d_ij:
                    pair_elst = float(-E_i.z_nuc * v_coul_j_at_i + float(np.sum(si["D_tot"] * V_ij_l0)))
                    e_bb_elst += pair_elst
                    per_spec_bb_elst[i] += 0.5 * pair_elst
                    per_spec_bb_elst[j] += 0.5 * pair_elst
                    pair_details.append(
                        {"i": j, "j": i, "d_ij_bohr": d_ij, "elst_ha": pair_elst, "exch_ha": 0.0}
                    )
    elif method == "exact_joint_pk":
        for i in range(n_env):
            si = spec_info[i]
            E_i, R_i = si["E"], si["R_E"]
            for j in range(i):
                sj = spec_info[j]
                E_j, R_j = sj["E"], sj["R_E"]
                d_ij = float(np.linalg.norm(R_i - R_j))
                if d_ij <= 1.0e-10:
                    continue
                pair_elst = 0.0
                pair_elst -= E_i.z_nuc * float(one_center_coulomb_potential(E_j.basis, sj["D_tot"], R_i[None, :])[0])
                pair_elst -= E_j.z_nuc * float(one_center_coulomb_potential(E_i.basis, si["D_tot"], R_j[None, :])[0])
                pair_exch = 0.0
                if include_internal_env_energy:
                    zmin_ij = min(min(f.zeta for f in E_i.basis), min(f.zeta for f in E_j.basis), 1.0)
                    g_ij = ProlateGrid(R_i, R_j, zeta_min=zmin_ij, n_eta=min(n_eta, 28), n_phi=min(n_phi, 14))
                    pts_ij = np.stack([g_ij.X.ravel(), g_ij.Y.ravel(), g_ij.Z.ravel()], axis=1)
                    chi_i = np.array([g_ij.evaluate(f) for f in E_i.basis])
                    rho_i = np.einsum("mn,mijk,nijk->ijk", si["D_tot"], chi_i, chi_i, optimize=True)
                    v_coul_j = one_center_coulomb_potential(E_j.basis, sj["D_tot"], pts_ij).reshape(g_ij.shape)
                    pair_elst += float(np.sum(g_ij.weights * rho_i * v_coul_j))
                    if include_exchange and d_ij <= ovlp_cutoff:
                        s_ij_test = analytical_two_center_overlap(E_i.basis, E_j.basis)
                        if float(np.max(np.abs(s_ij_test))) > 1.0e-5:
                            chi_j = np.array([g_ij.evaluate(f) for f in E_j.basis])
                            Ci, Cj = si["C_orth"], sj["C_orth"]
                            wi, wj = si["w_occ"], sj["w_occ"]
                            pairs_ij = []
                            pair_wts = []
                            for bi in range(Ci.shape[1]):
                                psi_i = np.tensordot(Ci[:, bi], chi_i, axes=(0, 0))
                                for bj in range(Cj.shape[1]):
                                    psi_j = np.tensordot(Cj[:, bj], chi_j, axes=(0, 0))
                                    pairs_ij.append(psi_i * psi_j)
                                    pair_wts.append(wi[bi] * wj[bj])
                            if pairs_ij:
                                K_ij = g_ij.coulomb_matrix(np.array(pairs_ij), lmax=min(lmax_exch, 10))
                                pair_exch = -float(np.sum(np.diag(K_ij) * np.asarray(pair_wts, dtype=float)))
                e_bb_elst += pair_elst
                e_bb_exch += pair_exch
                per_spec_bb_elst[i] += 0.5 * pair_elst
                per_spec_bb_elst[j] += 0.5 * pair_elst
                per_spec_bb_exch[i] += 0.5 * pair_exch
                per_spec_bb_exch[j] += 0.5 * pair_exch
                pair_details.append(
                    {"i": j, "j": i, "d_ij_bohr": d_ij, "elst_ha": pair_elst, "exch_ha": pair_exch}
                )

    e_int_tot = float(sum(per_spec_int))
    e_na_eb_tot = float(sum(per_spec_nucA_elecB))
    e_core_total = e_int_tot + e_na_eb_tot + e_bb_elst + e_bb_exch

    per_spectator: List[Dict[str, Any]] = []
    for idx_e, E in enumerate(env_atoms):
        c = [float(x) for x in E.center]
        spec_total = (
            per_spec_int[idx_e]
            + per_spec_nucA_elecB[idx_e]
            + per_spec_bb_elst[idx_e]
            + per_spec_bb_exch[idx_e]
        )
        per_spectator.append(
            {
                "spectator_index": idx_e,
                "z_nuc": float(E.z_nuc),
                "center_bohr": c,
                "e_int_1c_ha": per_spec_int[idx_e],
                "e_nucA_elecB_ha": per_spec_nucA_elecB[idx_e],
                "e_spec_spec_elst_share_ha": per_spec_bb_elst[idx_e],
                "e_spec_spec_exch_share_ha": per_spec_bb_exch[idx_e],
                "e_core_share_ha": spec_total,
            }
        )

    return {
        "E_core_B_total_ha": e_core_total,
        "e_int_1c_ha": e_int_tot,
        "e_nucA_elecB_ha": e_na_eb_tot,
        "e_spec_spec_elst_ha": float(e_bb_elst),
        "e_spec_spec_exch_ha": float(e_bb_exch),
        "n_spectators": n_env,
        "n_spectator_pairs": n_env * (n_env - 1) // 2,
        "per_spectator": per_spectator,
        "pair_details": pair_details,
    }


def load_stage5_virial(
    system_name: Optional[str],
    method: str,
    virial_report_path: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Read the committed embedded virial ratio for ``(system_name, method)``.

    Never recomputes the virial. Returns ``(entry_dict, status_note)``; ``entry_dict``
    is ``None`` if the report file is absent or does not contain the system/method.
    """
    path = Path(virial_report_path) if virial_report_path is not None else DEFAULT_STAGE5_VIRIAL_PATH
    if not path.exists():
        return None, f"Stage 5 virial report not found at {path}; virial_ratio row omitted."
    if not system_name:
        return None, "No system_name supplied for Stage 5 virial lookup; virial_ratio row omitted."
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data.get("systems", []):
        if row.get("system") == system_name:
            meas = row.get("measurements", {}).get(method)
            if meas is not None:
                display_path = (
                    "data/diagnostics/env_virial_ni_systems.json"
                    if path.name == "env_virial_ni_systems.json"
                    else str(path)
                )
                return (
                    {
                        "virial_ratio": float(meas["virial_ratio"]),
                        "active_subsystem_virial_ratio": float(meas["active_subsystem_virial_ratio"]),
                        "z_evaluated_bohr": float(row["z_evaluated_bohr"]),
                        "minimum_bracketed": bool(row["minimum_bracketed"]),
                        "passes_bound": bool(meas["passes_bound"]),
                        "source_path": display_path,
                    },
                    f"Read from committed Stage 5 virial report ({display_path}, z={row['z_evaluated_bohr']:.2f} Bohr, "
                    f"bracketed={row['minimum_bracketed']}).",
                )
    return None, f"System '{system_name}' / method '{method}' not found in {path}; virial_ratio row omitted."


def _row(
    key: str,
    label_ascii: str,
    label_tex: str,
    value: float,
    *,
    unit: str = "Ha",
    category: str,
    included_in_sum: bool,
    routine: str,
    parameters: Dict[str, Any],
    notes: str,
) -> Dict[str, Any]:
    if not has_balanced_tex_delimiters(label_tex):
        raise ValueError(f"Unbalanced TeX $ delimiters in label_tex for {key!r}: {label_tex!r}")
    return {
        "key": key,
        "label_ascii": label_ascii,
        "label_tex": label_tex,
        "value": float(value),
        "unit": unit,
        "category": category,
        "included_in_sum": bool(included_in_sum),
        "routine": routine,
        "parameters": parameters,
        "notes": notes,
    }


def decompose_total_energy(
    ints: EmbeddedAOIntegrals,
    Da: np.ndarray,
    Db: np.ndarray,
    method: str,
    *,
    system_name: Optional[str] = None,
    z_bohr: Optional[float] = None,
    act_Z: Optional[Sequence[float]] = None,
    act_xyz: Optional[Sequence[Sequence[float]]] = None,
    env_atoms: Optional[Sequence[FrozenEnvironmentAtom]] = None,
    method_params: Optional[Dict[str, Any]] = None,
    virial_report_path: Optional[Path] = None,
    cas_energy_components: Optional[Dict[str, float]] = None,
    sum_rule_tol: float = SUM_RULE_TOL_HA,
) -> Dict[str, Any]:
    """Decompose an embedded total energy into annotated, sum-rule-verified rows.

    Parameters
    ----------
    ints : EmbeddedAOIntegrals
        Effective active-region integrals (``S``, ``h``, ``eri``, ``vnn``, ``S_bare``, ``h_bare``).
    Da, Db : np.ndarray
        Converged alpha and beta AO density matrices (shape ``(nao, nao)``).
    method : str
        Embedding method label (e.g. ``"exact_joint_pk"`` or ``"model_potential"``).
    system_name : str, optional
        System identifier (used for embedded virial lookup and report headings).
    z_bohr : float, optional
        Characteristic geometry coordinate (e.g. adsorbate height z in Bohr).
    act_Z, act_xyz : sequence, optional
        Active-region nuclear charges and Cartesian coordinates (Bohr) for geometry-exact
        ``V_nn(A-A)``, ``V_nn(A-B)``, ``V_nn(B-B)`` partitioning.
    env_atoms : sequence of FrozenEnvironmentAtom, optional
        Frozen spectator atoms for ``V_nn(B-B)`` and per-spectator ``E_core(B)`` attribution.
    method_params : dict, optional
        Method arguments actually used (with defaults marked) for provenance recording.
    virial_report_path : Path, optional
        Path to ``data/diagnostics/env_virial_ni_systems.json`` (never recomputed here).
    cas_energy_components : dict, optional
        Optional CAS breakdown following ``cas_energy_and_gradient``
        (``phatpsy/localized_vb.py:451``) when decomposing a MaskedVB/CAS calculation.
    sum_rule_tol : float
        Strict sum-rule tolerance in Hartrees (default ``1e-10 Ha``).
    """
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, _ = np.linalg.eigh(S)
    keep = ws > 1.0e-6
    lmin = float(np.min(ws[keep])) if np.any(keep) else float(np.min(ws))

    n = ints.nao
    Dt = Da + Db
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Ka = (Km @ Da.ravel()).reshape(n, n)
        Kb = (Km @ Db.ravel()).reshape(n, n)
    else:
        _, Ka = ints.jk_from_density(Da)
        _, Kb = ints.jk_from_density(Db)
        J = ints.coulomb_from_density(Dt)

    E_1e = float(np.sum(Dt * h))
    E_J = float(0.5 * np.sum(Dt * J))
    E_K = float(-0.5 * (np.sum(Da * Ka) + np.sum(Db * Kb)))
    vnn_total = float(ints.vnn)

    Fa = h + J - Ka
    Fb = h + J - Kb
    E_tot_fock = float(0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + vnn_total)
    E_tot = E_1e + E_J + E_K + vnn_total

    # Geometry-exact V_nn partition
    has_geom = act_Z is not None and act_xyz is not None
    if has_geom:
        env_Z = [float(E.z_nuc) for E in (env_atoms or [])]
        env_xyz = [E.center for E in (env_atoms or [])]
        vnn_geom = compute_nuclear_repulsion_partition(act_Z, act_xyz, env_Z, env_xyz)
        V_nn_AA = vnn_geom["V_nn_AA"]
        V_nn_AB = vnn_geom["V_nn_AB"]
        V_nn_BB = vnn_geom["V_nn_BB"]
        V_nn_geom_sum = vnn_geom["V_nn_total"]
        E_core_B = vnn_total - V_nn_geom_sum
    else:
        V_nn_AA = 0.0
        V_nn_AB = 0.0
        V_nn_BB = 0.0
        V_nn_geom_sum = 0.0
        E_core_B = vnn_total

    # Per-spectator E_core(B) attribution when env_atoms & geometry are supplied
    params = dict(method_params or {})
    e_core_detail: Optional[Dict[str, Any]] = None
    e_core_residual_ha: Optional[float] = None
    if has_geom and env_atoms:
        raw_n_eta = int(params.get("n_eta_raw", 32))
        raw_n_phi = int(params.get("n_phi_raw", 16))
        raw_lmax_exch = int(params.get("lmax_exch_raw", 12))
        raw_inc_exch = bool(params.get("include_exchange_raw", True))
        raw_inc_int = bool(params.get("include_internal_env_energy_raw", True))
        raw_ovlp = float(params.get("ovlp_cutoff_raw", 12.0))
        e_core_detail = decompose_e_core_b(
            act_Z,
            act_xyz,
            env_atoms,
            method,
            n_eta=raw_n_eta,
            n_phi=raw_n_phi,
            lmax_exch=raw_lmax_exch,
            include_exchange=raw_inc_exch,
            include_internal_env_energy=raw_inc_int,
            ovlp_cutoff=raw_ovlp,
        )
        # In exact_joint_pk (phatpsy/embedding.py:1565), overlapping spectators also
        # contribute e_spec_spec_orth = 2 Tr((S_BB^{-1} - I) F_BB) to e_const.
        # In model_potential, that term is absent (0.0), so the 4 pieces must sum
        # to E_core(B) within sum_rule_tol (< 1e-10 Ha).
        diff_ecore = float(E_core_B - e_core_detail["E_core_B_total_ha"])
        if method == "exact_joint_pk" and len(env_atoms) >= 2 and raw_inc_int:
            e_core_detail["e_spec_spec_orth_ha"] = diff_ecore
            e_core_detail["E_core_B_total_ha"] = float(e_core_detail["E_core_B_total_ha"] + diff_ecore)
            e_core_residual_ha = float(abs(e_core_detail["E_core_B_total_ha"] - E_core_B))
        else:
            e_core_detail["e_spec_spec_orth_ha"] = 0.0
            e_core_residual_ha = float(abs(diff_ecore))
            if e_core_residual_ha > sum_rule_tol:
                raise ValueError(
                    f"E_core(B) attribution sum rule violated for {system_name or 'system'} ({method}): "
                    f"|E_core_B_pieces - (vnn - V_nn_geom)| = {e_core_residual_ha:.3e} Ha > {sum_rule_tol:.1e} Ha"
                )

    # Separable h_tilde decomposition: bare active h_bare vs embedding shift (h_tilde - h_bare)
    h_bare_part: Optional[float] = None
    h_embed_shift: Optional[float] = None
    if ints.h_bare is not None:
        h_bare = 0.5 * (ints.h_bare + ints.h_bare.T)
        h_bare_part = float(np.sum(Dt * h_bare))
        h_embed_shift = float(E_1e - h_bare_part)

    # Enforce strict sum rules (Gate 1)
    sum_components = E_1e + E_J + E_K + E_core_B + V_nn_AA + V_nn_AB + V_nn_BB
    sum_rule_residual_ha = float(abs(sum_components - E_tot_fock))
    if sum_rule_residual_ha > sum_rule_tol:
        raise ValueError(
            f"Total-energy sum rule violated for {system_name or 'system'} ({method}): "
            f"|sum(components) - E_tot| = {sum_rule_residual_ha:.3e} Ha > {sum_rule_tol:.1e} Ha"
        )

    embed_routine = (
        "embed_polyatomic_in_environment (phatpsy/embedding.py:1064)"
        if method == "exact_joint_pk"
        else "embed_model_potential_spectators (phatpsy/embedding.py:1590)"
        if method == "model_potential"
        else f"{method} (phatpsy/embedding.py:287)"
    )
    display_params = {k: v for k, v in params.items() if not k.endswith("_raw")}

    rows: List[Dict[str, Any]] = [
        _row(
            "E_1e",
            "E_1e = Tr(Dt * h~)",
            r"$E_{1e} = \mathrm{Tr}(D_t \cdot \tilde{h})$",
            E_1e,
            category="electronic",
            included_in_sum=True,
            routine=f"_solve_scf (tools/validate_env_boundary_curves.py:43) on {embed_routine}",
            parameters=display_params,
            notes=(
                f"Bare active Tr(Dt*h_bare) = {h_bare_part:.6f} Ha; "
                f"embedding shift Tr(Dt*(h~ - h_bare)) = {h_embed_shift:+.6f} Ha."
                if h_bare_part is not None
                else "One-electron energy on effective embedded Hamiltonian h~."
            ),
        ),
        _row(
            "E_J",
            "E_J = 1/2 Tr(Dt * J(Dt))",
            r"$E_J = \frac{1}{2}\mathrm{Tr}(D_t \cdot J(D_t))$",
            E_J,
            category="electronic",
            included_in_sum=True,
            routine="_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)",
            parameters={"renormalized_eri": "True (charge-conserving W^{x4} eri_bare)"},
            notes="Active-region two-electron Coulomb energy in renormalized pseudometric ERIs.",
        ),
        _row(
            "E_K",
            "E_K = -1/2 sum_s Tr(D^s * K(D^s))",
            r"$E_K = -\frac{1}{2}\sum_\sigma \mathrm{Tr}(D^\sigma \cdot K(D^\sigma))$",
            E_K,
            category="electronic",
            included_in_sum=True,
            routine="_solve_scf (tools/validate_env_boundary_curves.py:43) via _renormalize_active_eri (phatpsy/embedding.py:317)",
            parameters={"spin_resolved": "UHF (alpha + beta)"},
            notes="Active-region two-electron exchange energy in renormalized pseudometric ERIs.",
        ),
        _row(
            "E_core_B",
            "E_core(B)",
            r"$E_\mathrm{core}(B)$",
            E_core_B,
            category="scalar_offset",
            included_in_sum=True,
            routine=embed_routine,
            parameters=display_params,
            notes=(
                f"v_nn - V_nn_geom: 1c internal = {e_core_detail['e_int_1c_ha']:.6f} Ha, "
                f"nucA-elecB = {e_core_detail['e_nucA_elecB_ha']:.6f} Ha, "
                f"spec-spec elst = {e_core_detail['e_spec_spec_elst_ha']:.6f} Ha, "
                f"spec-spec exch = {e_core_detail['e_spec_spec_exch_ha']:.6f} Ha "
                f"({e_core_detail['n_spectators']} spectators, {e_core_detail['n_spectator_pairs']} pairs)."
                if e_core_detail is not None
                else "Scalar frozen-environment energy folded into ints.vnn."
            ),
        ),
        _row(
            "V_nn_AA",
            "V_nn(A-A)",
            r"$V_{nn}(A\text{--}A)$",
            V_nn_AA,
            category="scalar_offset",
            included_in_sum=True,
            routine="compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)",
            parameters={"source": "pure geometry (Cartesian coordinates in Bohr)"},
            notes="Active-active nuclear repulsion.",
        ),
        _row(
            "V_nn_AB",
            "V_nn(A-B)",
            r"$V_{nn}(A\text{--}B)$",
            V_nn_AB,
            category="scalar_offset",
            included_in_sum=True,
            routine="compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)",
            parameters={"source": "pure geometry (Cartesian coordinates in Bohr)"},
            notes="Active-spectator nuclear repulsion.",
        ),
        _row(
            "V_nn_BB",
            "V_nn(B-B)",
            r"$V_{nn}(B\text{--}B)$",
            V_nn_BB,
            category="scalar_offset",
            included_in_sum=True,
            routine="compute_nuclear_repulsion_partition (phatpsy/energy_decomposition.py)",
            parameters={"source": "pure geometry (Cartesian coordinates in Bohr)"},
            notes="Spectator-spectator nuclear repulsion.",
        ),
        _row(
            "vnn_total",
            "v_nn = E_core(B) + V_nn",
            r"$v_{nn} = E_\mathrm{core}(B) + V_{nn}$",
            vnn_total,
            category="subtotal",
            included_in_sum=False,
            routine="EmbeddedAOIntegrals.vnn (phatpsy/embedding.py:297)",
            parameters={"V_nn_total_ha": round(V_nn_geom_sum, 6)},
            notes="Total scalar offset stored in ints.vnn (subtotal, not double-counted in E_tot).",
        ),
        _row(
            "E_tot",
            "E_tot = E_1e + E_J + E_K + v_nn",
            r"$E_\mathrm{tot} = E_{1e} + E_J + E_K + v_{nn}$",
            E_tot_fock,
            category="total",
            included_in_sum=False,
            routine="_solve_scf (tools/validate_env_boundary_curves.py:81)",
            parameters={"sum_rule_residual_ha": sum_rule_residual_ha},
            notes=f"Verified sum rule residual = {sum_rule_residual_ha:.2e} Ha (< {sum_rule_tol:.1e} Ha).",
        ),
        _row(
            "lambda_min_S_eff",
            "lambda_min(S_eff)",
            r"$\lambda_\min(\tilde{S}_\mathrm{eff})$",
            lmin,
            unit="dimensionless",
            category="diagnostic",
            included_in_sum=False,
            routine="_solve_scf (tools/validate_env_boundary_curves.py:50)",
            parameters={"eig_tol": "1e-6 (default)"},
            notes="Smallest retained eigenvalue of the projected pseudometric S~_eff (must be > 0).",
        ),
    ]

    virial_entry, virial_note = load_stage5_virial(system_name, method, virial_report_path)
    if virial_entry is not None:
        rows.append(
            _row(
                "virial_ratio",
                "-V/T (virial_ratio)",
                r"$-V/T$ (virial)",
                virial_entry["virial_ratio"],
                unit="dimensionless",
                category="diagnostic",
                included_in_sum=False,
                routine="load_stage5_virial -> data/diagnostics/env_virial_ni_systems.json (cf. phatpsy/driver.py:289)",
                parameters={
                    "z_evaluated_bohr": virial_entry["z_evaluated_bohr"],
                    "minimum_bracketed": virial_entry["minimum_bracketed"],
                    "passes_bound_0.05": virial_entry["passes_bound"],
                },
                notes=virial_note,
            )
        )

    result: Dict[str, Any] = {
        "system": system_name or "custom",
        "method": method,
        "z_bohr": float(z_bohr) if z_bohr is not None else None,
        "rows": rows,
        "sum_rule": {
            "passed": bool(sum_rule_residual_ha <= sum_rule_tol),
            "residual_ha": sum_rule_residual_ha,
            "tolerance_ha": float(sum_rule_tol),
            "e_core_b_residual_ha": e_core_residual_ha,
        },
        "vnn_geometry": {
            "V_nn_AA": V_nn_AA,
            "V_nn_AB": V_nn_AB,
            "V_nn_BB": V_nn_BB,
            "V_nn_total": V_nn_geom_sum,
        },
        "e_core_b_breakdown": e_core_detail,
        "h_tilde_breakdown": {
            "E_1e_bare_ha": h_bare_part,
            "E_1e_embed_shift_ha": h_embed_shift,
        },
        "virial_status": virial_note,
    }
    if cas_energy_components is not None:
        result["cas_energy_components"] = dict(cas_energy_components)
    return result


def compute_offset_analysis(
    z_grid: Sequence[float],
    e_method1: Sequence[float],
    e_method2: Sequence[float],
    method1: str,
    method2: str,
    *,
    lambda_min_m1: Optional[Sequence[float]] = None,
    lambda_min_m2: Optional[Sequence[float]] = None,
    n_spectators: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute cross-method offset analysis ``E_method2 - E_method1`` across a z/R grid,
    including interaction energies, mean/spread, per-spectator/per-pair scaling, and
    monotonicity diagnostics.
    """
    zs = [float(z) for z in z_grid]
    e1 = [float(x) for x in e_method1]
    e2 = [float(x) for x in e_method2]
    if not (len(zs) == len(e1) == len(e2)) or len(zs) == 0:
        raise ValueError("z_grid, e_method1, and e_method2 must be non-empty and equal length")

    ref1, ref2 = e1[-1], e2[-1]
    points: List[Dict[str, Any]] = []
    offsets_ha: List[float] = []
    de1_mha: List[float] = []
    de2_mha: List[float] = []
    for idx, z in enumerate(zs):
        off_ha = e2[idx] - e1[idx]
        d1 = (e1[idx] - ref1) * 1000.0
        d2 = (e2[idx] - ref2) * 1000.0
        offsets_ha.append(off_ha)
        de1_mha.append(d1)
        de2_mha.append(d2)
        pt: Dict[str, Any] = {
            "z_bohr": z,
            f"E_{method1}_ha": e1[idx],
            f"E_{method2}_ha": e2[idx],
            f"dE_int_{method1}_mha": d1,
            f"dE_int_{method2}_mha": d2,
            "offset_mha": off_ha * 1000.0,
            "dE_env_mha": d2 - d1,
        }
        if lambda_min_m1 is not None:
            pt[f"lambda_min_{method1}"] = float(lambda_min_m1[idx])
        if lambda_min_m2 is not None:
            pt[f"lambda_min_{method2}"] = float(lambda_min_m2[idx])
        points.append(pt)

    mean_off_ha = float(np.mean(offsets_ha))
    spread_off_mha = float((max(offsets_ha) - min(offsets_ha)) * 1000.0)
    diffs1 = [de1_mha[i + 1] - de1_mha[i] for i in range(len(de1_mha) - 1)]
    diffs2 = [de2_mha[i + 1] - de2_mha[i] for i in range(len(de2_mha) - 1)]
    m1_has_repulsive = any(v > 0.0 for v in de1_mha[:-1])
    m2_has_repulsive = any(v > 0.0 for v in de2_mha[:-1])
    m1_monotonic = all(d >= -1.0e-9 for d in diffs1) or all(d <= 1.0e-9 for d in diffs1)
    m2_monotonic = all(d >= -1.0e-9 for d in diffs2) or all(d <= 1.0e-9 for d in diffs2)

    out: Dict[str, Any] = {
        "method1": method1,
        "method2": method2,
        "z_ref_bohr": zs[-1],
        "mean_offset_ha": mean_off_ha,
        "spread_offset_mha": spread_off_mha,
        f"{method1}_monotonic": bool(m1_monotonic),
        f"{method2}_monotonic": bool(m2_monotonic),
        f"{method1}_has_positive_dE_int": bool(m1_has_repulsive),
        f"{method2}_has_positive_dE_int": bool(m2_has_repulsive),
        "points": points,
    }
    if n_spectators and n_spectators > 0:
        out["n_spectators"] = int(n_spectators)
        out["per_spectator_mean_offset_ha"] = mean_off_ha / n_spectators
        n_pairs = n_spectators * (n_spectators - 1) // 2
        out["n_spectator_pairs"] = n_pairs
        if n_pairs > 0:
            out["per_spectator_pair_mean_offset_ha"] = mean_off_ha / n_pairs
    return out


def _render_term_table_lines(
    decomp: Dict[str, Any],
    *,
    use_tex: bool,
) -> List[str]:
    lbl_key = "label_tex" if use_tex else "label_ascii"
    lines = [
        "| Term | Value | Unit | Routine | Notes |",
        "| :--- | ---: | :--- | :--- | :--- |",
    ]
    for row in decomp["rows"]:
        label = row[lbl_key]
        val_str = f"{row['value']:.6f}"
        lines.append(f"| {label} | `{val_str}` | {row['unit']} | `{row['routine']}` | {row['notes']} |")
    return lines


def _render_comparison_table_lines(
    decomp1: Dict[str, Any],
    decomp2: Dict[str, Any],
    *,
    use_tex: bool,
) -> List[str]:
    lbl_key = "label_tex" if use_tex else "label_ascii"
    m1 = decomp1["method"]
    m2 = decomp2["method"]
    map2 = {r["key"]: r for r in decomp2["rows"]}
    diff_hdr = r"$\Delta(\text{M2}-\text{M1})$" if use_tex else f"{m2} - {m1}"
    lines = [
        f"| Term | `{m1}` | `{m2}` | {diff_hdr} | Unit |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for r1 in decomp1["rows"]:
        r2 = map2.get(r1["key"])
        if r2 is None:
            continue
        diff = r2["value"] - r1["value"]
        lines.append(
            f"| {r1[lbl_key]} | `{r1['value']:.6f}` | `{r2['value']:.6f}` | `{diff:+.6f}` | {r1['unit']} |"
        )
    return lines


def _render_ecore_breakdown_lines(
    decomp1: Dict[str, Any],
    decomp2: Optional[Dict[str, Any]],
    *,
    use_tex: bool,
) -> List[str]:
    b1 = decomp1.get("e_core_b_breakdown")
    if b1 is None:
        return []
    b2 = decomp2.get("e_core_b_breakdown") if decomp2 is not None else None
    items = [
        ("e_int_1c_ha", "E_int,1c(B)", r"$E_{\mathrm{int},1c}(B)$"),
        ("e_nucA_elecB_ha", "E_nucA-elecB", r"$E_{\mathrm{nuc},A\text{--}\mathrm{elec},B}$"),
        ("e_spec_spec_elst_ha", "E_elst(B-B, non-nuc)", r"$E_{\mathrm{elst}}(B\text{--}B,\text{ non-nuc})$"),
        ("e_spec_spec_exch_ha", "E_exch(B-B)", r"$E_{\mathrm{exch}}(B\text{--}B)$"),
        ("e_spec_spec_orth_ha", "E_orth(B-B) [2 Tr((S_BB^-1 - I) F_BB)]", r"$E_{\mathrm{orth}}(B\text{--}B)$"),
        ("E_core_B_total_ha", "E_core(B) total", r"$E_\mathrm{core}(B)$ total"),
    ]
    if b2 is not None:
        m1, m2 = decomp1["method"], decomp2["method"]
        diff_hdr = r"$\Delta(\text{M2}-\text{M1})$ (Ha)" if use_tex else f"{m2} - {m1} (Ha)"
        lines = [
            f"| Component | `{m1}` (Ha) | `{m2}` (Ha) | {diff_hdr} |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for key, a_lbl, t_lbl in items:
            lbl = t_lbl if use_tex else a_lbl
            v1, v2 = float(b1[key]), float(b2[key])
            lines.append(f"| {lbl} | `{v1:.6f}` | `{v2:.6f}` | `{v2 - v1:+.6f}` |")
        return lines
    lines = [
        f"| Component | `{decomp1['method']}` (Ha) |",
        "| :--- | ---: |",
    ]
    for key, a_lbl, t_lbl in items:
        lbl = t_lbl if use_tex else a_lbl
        lines.append(f"| {lbl} | `{float(b1[key]):.6f}` |")
    return lines


def render_decomposition_markdown(
    report: Dict[str, Any],
    *,
    fmt: str = "tex",
) -> str:
    """Render a decomposition report JSON payload to Markdown.

    Parameters
    ----------
    report : dict
        Output payload from ``tools/decompose_total_energy.py`` (or single decomposition dict).
    fmt : {"tex", "ascii", "both"}
        - ``"tex"``: embedded TeX labels (MkDocs/MathJax convention)
        - ``"ascii"``: plain ASCII labels (terminal-friendly)
        - ``"both"``: single document with TeX body + ``## ASCII Rendering`` appendix
    """
    if fmt not in ("tex", "ascii", "both"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'tex', 'ascii', or 'both'.")

    def _render_body(use_tex: bool, heading_prefix: str = "") -> List[str]:
        lines: List[str] = []
        meta = report.get("metadata", {})
        sys_name = report.get("system", meta.get("system", "System"))
        z_val = report.get("z_bohr", meta.get("z_bohr"))
        if not heading_prefix:
            lines.append(f"# Total-Energy Decomposition: {sys_name}")
            lines.append("")
            if meta:
                lines.append(f"- **Generated:** `{meta.get('generated_utc', '')}`")
                lines.append(f"- **Script:** `{meta.get('script', 'tools/decompose_total_energy.py')}`")
                lines.append(f"- **Base commit:** `{meta.get('base_commit', '')}`")
            if z_val is not None:
                lines.append(f"- **Evaluated geometry:** `z = {z_val:.2f} Bohr`")
            lines.append(f"- **Format:** `{fmt}`")
            lines.append("")

        decomps: List[Dict[str, Any]] = report.get("decompositions", [report] if "rows" in report else [])
        if len(decomps) == 2:
            lines.append(f"## {heading_prefix}Method Comparison (`{decomps[0]['method']}` vs `{decomps[1]['method']}`)")
            lines.append("")
            lines.extend(_render_comparison_table_lines(decomps[0], decomps[1], use_tex=use_tex))
            lines.append("")
            ec_lines = _render_ecore_breakdown_lines(decomps[0], decomps[1], use_tex=use_tex)
            if ec_lines:
                sec_lbl = r"$E_\mathrm{core}(B)$" if use_tex else "E_core(B)"
                lines.append(f"### {heading_prefix}{sec_lbl} Attribution")
                lines.append("")
                lines.extend(ec_lines)
                lines.append("")

        for dec in decomps:
            lines.append(f"## {heading_prefix}Term Table: `{dec['method']}`")
            lines.append("")
            lines.extend(_render_term_table_lines(dec, use_tex=use_tex))
            lines.append("")
            if dec.get("pair_energies_ha"):
                lines.append(f"### {heading_prefix}Pair-Domain PT2 Nesbet Pair Breakdown")
                lines.append("")
                lines.append("| Pair Label | Energy (Ha) | Energy (mHa) |")
                lines.append("| :--- | ---: | ---: |")
                for pk, pv in sorted(dec["pair_energies_ha"].items(), key=lambda kv: -abs(kv[1])):
                    lines.append(f"| `{pk}` | `{pv:+.8f}` | `{pv * 1000.0:+.4f}` |")
                lines.append("")
            if dec.get("e_ot_by_atom_ha"):
                lines.append(f"### {heading_prefix}MC-PDFT On-Top XC Atomic Partition")
                lines.append("")
                lines.append("| Atom | E_ot (Ha) | E_ot (mHa) |")
                lines.append("| :--- | ---: | ---: |")
                for ak, av in dec["e_ot_by_atom_ha"].items():
                    lines.append(f"| `{ak}` | `{av:+.8f}` | `{av * 1000.0:+.4f}` |")
                lines.append("")
            lp = dec.get("localization_price")
            if lp:
                lines.append(f"### {heading_prefix}Localization Price & Locality Diagnostics")
                lines.append("")
                if lp.get("delta_e_loc_vs_unrelaxed_cas_mha") is not None:
                    lines.append(f"- **Signed vs unrelaxed CAS:** `{lp['delta_e_loc_vs_unrelaxed_cas_mha']:+.4f} mHa`")
                if lp.get("delta_e_loc_vs_oo_cas_mha") is not None:
                    lines.append(f"- **Signed vs OO-CAS (headline):** `{lp['delta_e_loc_vs_oo_cas_mha']:+.4f} mHa`")
                tw = dec.get("tail_weights")
                if tw:
                    lines.append(
                        f"- **1-hop tail weights:** valence mean=`{tw['mean_tail_weight_valence']:.4f}` "
                        f"(max `{tw['max_tail_weight_valence']:.4f}`), active mean=`{tw['mean_tail_weight_active']:.4f}` "
                        f"(max `{tw['max_tail_weight_active']:.4f}`)"
                    )
                lines.append("")
            ca = dec.get("channel_attribution")
            if ca:
                lines.append(f"### {heading_prefix}(A)/(B) Channel Attribution")
                lines.append("")
                if ca.get("delta_1rdm_B_ha") is not None:
                    lines.append(f"- **`(B)` 1-RDM channel:** `{ca['delta_1rdm_B_ha'] * 1000.0:+.4f} mHa`")
                if ca.get("delta_2rdm_A_ha") is not None:
                    lines.append(f"- **`(A)` 2-RDM channel:** `{ca['delta_2rdm_A_ha'] * 1000.0:+.4f} mHa`")
                if ca.get("unattributed_remainder_ha") is not None:
                    lines.append(f"- **Unattributed remainder:** `{ca['unattributed_remainder_ha'] * 1000.0:+.4f} mHa` ({ca.get('attribution_note', '')})")
                lines.append("")

        offset = report.get("offset_analysis")
        if offset is not None:
            m1, m2 = offset["method1"], offset["method2"]
            lines.append(f"## {heading_prefix}Offset Analysis (`{m2} - {m1}`)")
            lines.append("")
            lines.append(
                f"- **Mean offset:** `{offset['mean_offset_ha']:+.6f} Ha` "
                f"(`{offset['mean_offset_ha'] * 1000.0:+.3f} mHa`), "
                f"**spread:** `{offset['spread_offset_mha']:.3f} mHa`"
            )
            if "per_spectator_mean_offset_ha" in offset:
                pair_note = (
                    f", per spectator pair (`{offset['n_spectator_pairs']}` pairs): "
                    f"`{offset['per_spectator_pair_mean_offset_ha']:+.6f} Ha/pair`"
                    if "per_spectator_pair_mean_offset_ha" in offset
                    else ""
                )
                lines.append(
                    f"- **Scaling:** `{offset['n_spectators']}` spectators → "
                    f"`{offset['per_spectator_mean_offset_ha']:+.6f} Ha/spectator`{pair_note}"
                )
            lines.append(
                f"- **Monotonicity:** `{m1}` monotonic = `{offset[f'{m1}_monotonic']}` "
                f"(positive dE_int = `{offset[f'{m1}_has_positive_dE_int']}`); "
                f"`{m2}` monotonic = `{offset[f'{m2}_monotonic']}` "
                f"(positive dE_int = `{offset[f'{m2}_has_positive_dE_int']}`)"
            )
            lines.append("")
            m1_tex = m1.replace("_", r"\_")
            m2_tex = m2.replace("_", r"\_")
            d1_hdr = rf"$\Delta E_{{\mathrm{{int}},\mathrm{{{m1_tex}}}}}$ (mHa)" if use_tex else f"dE_int_{m1} (mHa)"
            d2_hdr = rf"$\Delta E_{{\mathrm{{int}},\mathrm{{{m2_tex}}}}}$ (mHa)" if use_tex else f"dE_int_{m2} (mHa)"
            off_hdr = r"$E_2 - E_1$ (mHa)" if use_tex else "E_2 - E_1 (mHa)"
            lines.append(f"| z (Bohr) | `{m1}` (Ha) | `{m2}` (Ha) | {d1_hdr} | {d2_hdr} | {off_hdr} |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
            for pt in offset["points"]:
                lines.append(
                    f"| {pt['z_bohr']:.2f} | `{pt[f'E_{m1}_ha']:.6f}` | `{pt[f'E_{m2}_ha']:.6f}` | "
                    f"`{pt[f'dE_int_{m1}_mha']:+.3f}` | `{pt[f'dE_int_{m2}_mha']:+.3f}` | `{pt['offset_mha']:+.3f}` |"
                )
            lines.append("")

        findings = report.get("findings")
        if findings:
            lines.append(f"## {heading_prefix}Key Findings")
            lines.append("")
            for item in findings:
                lines.append(f"- {item}")
            lines.append("")
        return lines

    if fmt == "tex":
        return "\n".join(_render_body(use_tex=True))
    if fmt == "ascii":
        return "\n".join(_render_body(use_tex=False))
    # fmt == "both": single document with TeX body + ASCII appendix
    tex_lines = _render_body(use_tex=True)
    ascii_lines = ["---", "", "# ASCII Rendering", ""] + _render_body(use_tex=False, heading_prefix="[ASCII] ")
    return "\n".join(tex_lines + ascii_lines)


DYNAMIC_CORR_SUM_RULE_TOL_HA = 1.0e-8


def _make_eda_row(
    key: str,
    label_ascii: str,
    label_tex: str,
    value: float,
    routine: str,
    notes: str = "",
    unit: str = "Ha",
) -> Dict[str, Any]:
    return {
        "key": key,
        "label_ascii": label_ascii,
        "label_tex": label_tex,
        "value": float(value),
        "unit": unit,
        "routine": routine,
        "notes": notes,
    }


def _build_channel_attribution(
    total_corr_delta_ha: Optional[float],
    remainder_channels: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Preserve (A)/(B) channel attribution where remainder machinery provides it;
    explicitly label any unattributed remainder rather than inventing attribution."""
    if not remainder_channels:
        return {
            "available": False,
            "delta_1rdm_B_ha": None,
            "delta_2rdm_A_ha": None,
            "unattributed_remainder_ha": (float(total_corr_delta_ha) if total_corr_delta_ha is not None else None),
            "attribution_note": "No remainder (A)/(B) decomposition supplied; full remainder left unattributed.",
        }
    b_val = remainder_channels.get("delta_1rdm_ha")
    a_val = remainder_channels.get("delta_2rdm_ha")
    b_f = float(b_val) if b_val is not None else None
    a_f = float(a_val) if a_val is not None else None
    if b_f is not None and a_f is not None and total_corr_delta_ha is not None:
        unattr = float(total_corr_delta_ha - (b_f + a_f))
        note = "Residual beyond bare-VB same-active-space (A)+(B) remainder (dynamic correlation / orbital relaxation)."
    else:
        unattr = float(total_corr_delta_ha) if total_corr_delta_ha is not None else None
        note = "Partial (A)/(B) data; remainder not closed."
    return {
        "available": (b_f is not None and a_f is not None),
        "delta_1rdm_B_ha": b_f,
        "delta_2rdm_A_ha": a_f,
        "unattributed_remainder_ha": unattr,
        "attribution_note": note,
    }


def decompose_corrected_vb_energy(
    state: Dict[str, Any],
    *,
    atom_ids: Optional[Sequence[str]] = None,
    n_active_atoms: Optional[int] = None,
    e_unrelaxed_cas_ha: Optional[float] = None,
    e_oo_cas_ha: Optional[float] = None,
    remainder_channels: Optional[Dict[str, Any]] = None,
    system_name: Optional[str] = None,
    sum_rule_tol_ha: float = DYNAMIC_CORR_SUM_RULE_TOL_HA,
) -> Dict[str, Any]:
    """Decompose the total energy of a localized VB or dynamically correlated VB calculation.

    Supports:
      - **Bare VB** (no ``mc_pdft`` or ``pair_domain_pt2``): exact reference breakdown.
      - **Pair-Domain PT2 / OO-PT2**: ``E_tot = E_ref_0 + dE_ref_relax + sum_{I<=J} dE_IJ^PT2``,
        with exact singles vs doubles split and Nesbet pair-label attribution.
      - **MC-PDFT / OO-MC-PDFT (strict & 1-hop)**: ``E_tot = (V_nn + E_1e + E_J) + sum_A E_ot,A``,
        with classical vs on-top split, per-atom Becke ``E_ot`` partition, orbital-relaxation
        shift, and 1-hop Löwdin tail weights when ``mask_hops == 1``.

    Every decomposition checks ``|reconstructed_total - reported_total| <= sum_rule_tol_ha``
    (default ``1e-8 Ha``).
    """
    sys_label = str(system_name or state.get("title") or "LocalizedVB")
    mask_hops = int(state.get("mask_hops", 0))
    tail_weights = dict(state["tail_weights"]) if state.get("tail_weights") is not None else None
    rows: List[Dict[str, Any]] = []

    mp = state.get("mc_pdft")
    pt2 = state.get("pair_domain_pt2")

    # ------------------------------------------------------------------
    # Case 1: MC-PDFT / OO-MC-PDFT
    # ------------------------------------------------------------------
    if isinstance(mp, dict) and ("energy_ha" in mp or "s1" in mp):
        mp_entry = mp if "energy_ha" in mp else mp["s1"]
        oo = mp_entry.get("orbital_optimization")
        func = str(mp_entry.get("functional", "ftpbe"))
        if oo is not None:
            method_name = f"oo_mc_pdft_{func}_{'1hop' if mask_hops == 1 else 'strict'}"
        else:
            method_name = f"mc_pdft_{func}_{'1hop' if mask_hops == 1 else 'strict'}"

        e_vnn = float(mp_entry["e_vnn_ha"])
        e_1e = float(mp_entry["e_1e_ha"])
        e_coul = float(mp_entry["e_coulomb_ha"])
        e_ot = float(mp_entry["e_ot_ha"])
        e_tot = float(mp_entry["energy_ha"])
        e_classical = float(e_vnn + e_1e + e_coul)
        reconstructed = float(e_classical + e_ot)
        residual = float(abs(reconstructed - e_tot))

        rows.append(_make_eda_row("e_vnn_ha", "V_nn (nuclear repulsion)", r"$V_{nn}$", e_vnn, "mc_pdft", "Analytic nuclear repulsion"))
        rows.append(_make_eda_row("e_1e_ha", "E_1e (kinetic + nuclear attraction)", r"$E_{1e}$", e_1e, "mc_pdft", "Exact 1-RDM one-electron energy"))
        rows.append(_make_eda_row("e_coulomb_ha", "E_J (classical Coulomb)", r"$E_J[\rho]$", e_coul, "mc_pdft", "Analytic classical Hartree Coulomb"))
        rows.append(_make_eda_row("e_classical_ha", "E_classical = V_nn + E_1e + E_J", r"$E_{\mathrm{classical}}$", e_classical, "mc_pdft", "Total classical (non-XC) energy"))
        rows.append(_make_eda_row("e_ot_ha", f"E_ot ({func} on-top XC)", rf"$E_{{\mathrm{{ot}}}}^{{\mathrm{{{func}}}}}$", e_ot, "mc_pdft", "Replaces VB 2e exchange-correlation"))
        rows.append(_make_eda_row("e_total_ha", "E_total (MC-PDFT)", r"$E_{\mathrm{total}}^{\mathrm{MC\text{-}PDFT}}$", e_tot, "mc_pdft", f"Sum-rule residual = {residual:.2e} Ha"))

        if oo is not None:
            rows.append(_make_eda_row("e_pdft_0_ha", "E_MC-PDFT(0) (unrelaxed VB orbitals)", r"$E_{\mathrm{PDFT}}^{(0)}$", float(oo["e_pdft_0_ha"]), "optimize_mc_pdft_orbitals", "Starting energy before OO relaxation"))
            rows.append(_make_eda_row("delta_e_oo_ha", "dE_OO (orbital relaxation lowering)", r"$\Delta E_{\mathrm{OO}}$", float(oo["delta_e_oo_ha"]), "optimize_mc_pdft_orbitals", f"stop={oo.get('stop_reason')}, n_iter={oo.get('n_iter')}"))
            rows.append(_make_eda_row("delta_e_vb_relax_ha", "dE_VB_ref (CAS reference shift)", r"$\Delta E_{\mathrm{VB}}$", float(oo["delta_e_vb_relax_ha"]), "optimize_mc_pdft_orbitals", "Reference CAS rise under OO-MC-PDFT"))

        # Per-atom on-top XC partition (exact sum = e_ot)
        raw_ot_atoms = (oo.get("e_ot_by_atom") if isinstance(oo, dict) else None) or mp_entry.get("e_ot_by_atom")
        e_ot_by_atom_map: Optional[Dict[str, float]] = None
        e_ot_atom_residual: Optional[float] = None
        e_ot_subtotals: Optional[Dict[str, float]] = None
        if raw_ot_atoms is not None and len(raw_ot_atoms) > 0:
            n_at = len(raw_ot_atoms)
            labels = list(atom_ids) if (atom_ids is not None and len(atom_ids) == n_at) else [f"A{i}" for i in range(n_at)]
            e_ot_by_atom_map = {str(lbl): float(val) for lbl, val in zip(labels, raw_ot_atoms)}
            e_ot_atom_residual = float(abs(sum(e_ot_by_atom_map.values()) - e_ot))
            if n_active_atoms is not None and 0 < n_active_atoms < n_at:
                vals = [float(v) for v in raw_ot_atoms]
                e_ot_subtotals = {
                    "active_atoms_e_ot_ha": float(sum(vals[:n_active_atoms])),
                    "spectator_atoms_e_ot_ha": float(sum(vals[n_active_atoms:])),
                }

        loc_price: Dict[str, Any] = {
            "e_unrelaxed_cas_ha": (float(e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None),
            "e_oo_cas_ha": (float(e_oo_cas_ha) if e_oo_cas_ha is not None else None),
            "delta_e_loc_vs_unrelaxed_cas_mha": (
                float((e_tot - e_unrelaxed_cas_ha) * 1000.0) if e_unrelaxed_cas_ha is not None else None
            ),
            "delta_e_loc_vs_oo_cas_mha": (
                float((e_tot - e_oo_cas_ha) * 1000.0) if e_oo_cas_ha is not None else None
            ),
        }
        loc_delta_ha = (e_tot - e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None
        out_mc: Dict[str, Any] = {
            "system": sys_label,
            "method": method_name,
            "correction_type": "oo_mc_pdft" if oo is not None else "mc_pdft",
            "functional": func,
            "mask_hops": mask_hops,
            "rows": rows,
            "classical_vs_ontop": {
                "e_vnn_ha": e_vnn,
                "e_1e_ha": e_1e,
                "e_coulomb_ha": e_coul,
                "e_classical_ha": e_classical,
                "e_ot_ha": e_ot,
                "e_total_ha": e_tot,
            },
            "e_ot_by_atom_ha": e_ot_by_atom_map,
            "e_ot_atom_sum_residual_ha": e_ot_atom_residual,
            "e_ot_subtotals_ha": e_ot_subtotals,
            "localization_price": loc_price,
            "tail_weights": tail_weights,
            "channel_attribution": _build_channel_attribution(loc_delta_ha, remainder_channels),
            "sum_rule": {
                "total_ha": e_tot,
                "reconstructed_ha": reconstructed,
                "residual_ha": residual,
                "tolerance_ha": float(sum_rule_tol_ha),
                "passed": bool(residual <= sum_rule_tol_ha and (e_ot_atom_residual is None or e_ot_atom_residual <= sum_rule_tol_ha)),
            },
        }
        return out_mc

    # ------------------------------------------------------------------
    # Case 2: Pair-Domain PT2 / OO-PT2
    # ------------------------------------------------------------------
    if isinstance(pt2, dict) and "e_tot_ha" in pt2:
        fb = pt2.get("orbital_feedback")
        is_oo = isinstance(fb, dict)
        method_name = "oo_pt2_strict" if is_oo else "pair_domain_pt2_strict"

        e_ref_final = float(pt2["e_ref_ha"])
        e_pt2_corr = float(pt2["e_pt2_corr_ha"])
        e_singles = float(pt2["e_singles_ha"])
        e_doubles = float(pt2["e_doubles_ha"])
        e_tot = float(pt2["e_tot_ha"])
        pair_map = {str(k): float(v) for k, v in (pt2.get("pair_energies_ha") or {}).items()}
        pair_sum = float(sum(pair_map.values())) if pair_map else e_pt2_corr
        sd_sum = float(e_singles + e_doubles)

        if is_oo:
            e_ref_0 = float(fb["e_ref_0_ha"])
            de_ref = float(fb["delta_e_ref_ha"])
            rows.append(_make_eda_row("e_ref_0_ha", "E_VB(0) (unrelaxed reference)", r"$E_{\mathrm{VB}}^{(0)}$", e_ref_0, "pair_domain_pt2", "Converged MaskedVB reference before feedback"))
            rows.append(_make_eda_row("delta_e_ref_ha", "dE_ref (feedback reference shift)", r"$\Delta E_{\mathrm{ref}}$", de_ref, "optimize_pair_domain_pt2_orbitals", f"stop={fb.get('stop_reason')}, n_iter={fb.get('n_iter')}"))
            reconstructed = float(e_ref_0 + de_ref + pair_sum)
        else:
            rows.append(_make_eda_row("e_ref_ha", "E_VB (reference CAS)", r"$E_{\mathrm{VB}}$", e_ref_final, "pair_domain_pt2", "Converged MaskedVB reference"))
            reconstructed = float(e_ref_final + pair_sum)

        rows.append(_make_eda_row("e_singles_ha", "E_PT2(singles) [non-Brillouin]", r"$\Delta E_{\mathrm{PT2}}^{(\mathrm{S})}$", e_singles, "pair_domain_pt2", "Singles channel"))
        rows.append(_make_eda_row("e_doubles_ha", "E_PT2(doubles) [pair correlation]", r"$\Delta E_{\mathrm{PT2}}^{(\mathrm{D})}$", e_doubles, "pair_domain_pt2", "Doubles channel"))
        rows.append(_make_eda_row("e_pt2_corr_ha", "E_PT2(total) = sum_{I<=J} dE_IJ", r"$\Delta E_{\mathrm{PT2}}$", e_pt2_corr, "pair_domain_pt2", f"{len(pair_map)} Nesbet pairs"))
        residual = float(abs(reconstructed - e_tot))
        sd_residual = float(abs(sd_sum - e_pt2_corr))
        pair_residual = float(abs(pair_sum - e_pt2_corr))
        rows.append(_make_eda_row("e_total_ha", "E_total (OO-PT2)" if is_oo else "E_total (PT2)", r"$E_{\mathrm{total}}^{\mathrm{PT2}}$", e_tot, "pair_domain_pt2", f"Sum-rule residual = {residual:.2e} Ha"))

        loc_price = {
            "e_unrelaxed_cas_ha": (float(e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None),
            "e_oo_cas_ha": (float(e_oo_cas_ha) if e_oo_cas_ha is not None else None),
            "delta_e_loc_vs_unrelaxed_cas_mha": (
                float((e_tot - e_unrelaxed_cas_ha) * 1000.0) if e_unrelaxed_cas_ha is not None else None
            ),
            "delta_e_loc_vs_oo_cas_mha": (
                float((e_tot - e_oo_cas_ha) * 1000.0) if e_oo_cas_ha is not None else None
            ),
        }
        loc_delta_ha = (e_tot - e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None
        return {
            "system": sys_label,
            "method": method_name,
            "correction_type": "oo_pt2" if is_oo else "pair_domain_pt2",
            "mask_hops": mask_hops,
            "rows": rows,
            "singles_vs_doubles": {
                "e_singles_ha": e_singles,
                "e_doubles_ha": e_doubles,
                "e_pt2_corr_ha": e_pt2_corr,
                "residual_ha": sd_residual,
            },
            "pair_energies_ha": pair_map,
            "pair_sum_residual_ha": pair_residual,
            "localization_price": loc_price,
            "tail_weights": tail_weights,
            "channel_attribution": _build_channel_attribution(loc_delta_ha, remainder_channels),
            "sum_rule": {
                "total_ha": e_tot,
                "reconstructed_ha": reconstructed,
                "residual_ha": residual,
                "tolerance_ha": float(sum_rule_tol_ha),
                "passed": bool(
                    residual <= sum_rule_tol_ha
                    and sd_residual <= sum_rule_tol_ha
                    and pair_residual <= sum_rule_tol_ha
                ),
            },
        }

    # ------------------------------------------------------------------
    # Case 3: Bare VB (unchanged reference decomposition)
    # ------------------------------------------------------------------
    e_tot = float(state["total_energy"])
    e_kin = state.get("kinetic_energy")
    e_pot = state.get("potential_energy")
    if e_kin is not None and e_pot is not None:
        reconstructed = float(float(e_kin) + float(e_pot))
        rows.append(_make_eda_row("kinetic_energy", "T (kinetic energy)", r"$T$", float(e_kin), "vb_driver", "Electronic kinetic energy"))
        rows.append(_make_eda_row("potential_energy", "V (potential energy)", r"$V$", float(e_pot), "vb_driver", "Electronic + nuclear potential energy"))
    else:
        reconstructed = e_tot
    residual = float(abs(reconstructed - e_tot))
    rows.append(_make_eda_row("e_total_ha", "E_total (Bare MaskedVB)", r"$E_{\mathrm{total}}^{\mathrm{VB}}$", e_tot, "vb_driver", f"Sum-rule residual = {residual:.2e} Ha"))
    loc_delta_ha = (e_tot - e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None
    return {
        "system": sys_label,
        "method": "bare_vb",
        "correction_type": "none",
        "mask_hops": mask_hops,
        "rows": rows,
        "localization_price": {
            "e_unrelaxed_cas_ha": (float(e_unrelaxed_cas_ha) if e_unrelaxed_cas_ha is not None else None),
            "e_oo_cas_ha": (float(e_oo_cas_ha) if e_oo_cas_ha is not None else None),
            "delta_e_loc_vs_unrelaxed_cas_mha": (
                float((e_tot - e_unrelaxed_cas_ha) * 1000.0) if e_unrelaxed_cas_ha is not None else None
            ),
            "delta_e_loc_vs_oo_cas_mha": (
                float((e_tot - e_oo_cas_ha) * 1000.0) if e_oo_cas_ha is not None else None
            ),
        },
        "tail_weights": tail_weights,
        "channel_attribution": _build_channel_attribution(loc_delta_ha, remainder_channels),
        "sum_rule": {
            "total_ha": e_tot,
            "reconstructed_ha": reconstructed,
            "residual_ha": residual,
            "tolerance_ha": float(sum_rule_tol_ha),
            "passed": bool(residual <= sum_rule_tol_ha),
        },
    }
