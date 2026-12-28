"""Correlation-remainder measurement and per-pair attribution machinery.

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
import copy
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
from phatpsy.schema import ControlConfig, resolve_atom_coordinates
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

# Block (c) specification (Stage 3 design note §§1-3 — weak pairs & dispersion tail)
BLOCK_C_FRAG_REFS: Tuple[str, ...] = ("He", "Ne", "Ar", "H2")
BLOCK_C_RARE_GAS_REFS: Tuple[str, ...] = ("He", "Ne", "Ar")
BLOCK_C_ORDER: Tuple[str, ...] = (
    "He2",
    "Ne2",
    "H2...He",
    "H2...Ne",
    "Ar...HF",
    "(H2O)2",
    "(HF)2",
)
BLOCK_C_BASES: Tuple[str, ...] = ("DZ", "DZP")

# Block (d) specification (Stage 4 design note §§1-4 — slab & engine-CASSCF reference)
BLOCK_D_CROSS_CHECK_SYSTEMS: Tuple[str, ...] = ("N2", "NO")
BLOCK_D_CROSS_CHECK_BASES: Tuple[str, ...] = ("SZ", "DZ", "DZP")
BLOCK_D_ORDER: Tuple[str, ...] = (
    "Ni_bulk",
    "Ni_slab",
    "NO_mol_tilted_S3",
    "NO_eta2_precursor",
    "N_hollow_O_bridge",
    "N_bridge_O_hollow",
    "NO_mol_C4v_S3",
)
BLOCK_D_BASIS: str = "SZ"
BLOCK_D_SPECS: Dict[str, Dict[str, Any]] = {
    "Ni_bulk": {
        "system": "Ni_bulk",
        "slab_system": "Ni_bulk",
        "stationary_point_status": "cluster_model",
        "geometry_source": "examples/ni13.yaml (Ni1, Ni2 active; Ni3..Ni13 spectators)",
        "net_spin": 4,
        "pair_labels": ["Ni1", "Ni2"],
    },
    "Ni_slab": {
        "system": "Ni_slab",
        "slab_system": "Ni_slab",
        "stationary_point_status": "cluster_model",
        "geometry_source": "examples/ni16_100.yaml (Ni_surf_1, Ni_sub_1 active; 14 virtual spectators)",
        "net_spin": 4,
        "pair_labels": ["Ni_surf_1", "Ni_sub_1"],
    },
    "NO_mol_tilted_S3": {
        "system": "NO_Ni100",
        "slab_system": "NO_mol_tilted_S3",
        "stationary_point_status": "relaxed_minimum",
        "geometry_source": "data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_mol_tilted_S3",
        "net_spin": 3,
        "pair_labels": ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"],
    },
    "NO_eta2_precursor": {
        "system": "NO_Ni100",
        "slab_system": "NO_eta2_precursor",
        "stationary_point_status": "relaxed_minimum",
        "geometry_source": "data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_eta2_precursor",
        "net_spin": 3,
        "pair_labels": ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"],
    },
    "N_hollow_O_bridge": {
        "system": "NO_Ni100",
        "slab_system": "N_hollow_O_bridge",
        "stationary_point_status": "relaxed_minimum",
        "geometry_source": "data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.N_hollow_O_bridge",
        "net_spin": 3,
        "pair_labels": ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"],
    },
    "N_bridge_O_hollow": {
        "system": "NO_Ni100",
        "slab_system": "N_bridge_O_hollow",
        "stationary_point_status": "relaxed_minimum",
        "geometry_source": "data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.N_bridge_O_hollow",
        "net_spin": 3,
        "pair_labels": ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"],
    },
    "NO_mol_C4v_S3": {
        "system": "NO_Ni100",
        "slab_system": "NO_mol_C4v_S3",
        "stationary_point_status": "unrelaxed",
        "geometry_source": "data/no_ni100_dissociation/stage3_no_dissociation_cas11_11.json::stationary_points.NO_mol_C4v_S3",
        "net_spin": 3,
        "pair_labels": ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"],
    },
}

# Block (e) specification (Conjugated-pi probe design note §§1-3 — Test 5)
BLOCK_E_ORDER: Tuple[str, ...] = ("butadiene", "benzene")
BLOCK_E_BASES: Tuple[str, ...] = ("DZ", "DZP")
_ANG_TO_BOHR: float = 1.8897261246257702
BLOCK_E_SPECS: Dict[str, Dict[str, Any]] = {
    "butadiene": {
        "system": "butadiene",
        "formula": "C4H6",
        "point_group": "C2h",
        "geometry_source": "NIST CCCBDB experimental s-trans-1,3-butadiene (Herzberg 1966: C=C=1.337 A, C-C=1.476 A, <CCC=122.9 deg, C-H=1.090 A)",
        "kekule_structure": "C1=C2, C3=C4",
        "pair_labels": ["C1C2_pi", "C3C4_pi"],
        "r_cc_double_bohr": 1.337 * _ANG_TO_BOHR,
        "r_cc_single_bohr": 1.476 * _ANG_TO_BOHR,
        "r_ch_bohr": 1.090 * _ANG_TO_BOHR,
        "angle_ccc_deg": 122.9,
    },
    "benzene": {
        "system": "benzene",
        "formula": "C6H6",
        "point_group": "D6h",
        "geometry_source": "NIST CCCBDB experimental benzene D6h (C-C=1.397 A, C-H=1.084 A)",
        "kekule_structure": "C1=C2, C3=C4, C5=C6",
        "pair_labels": ["C1C2_pi", "C3C4_pi", "C5C6_pi"],
        "r_cc_bohr": 1.397 * _ANG_TO_BOHR,
        "r_ch_bohr": 1.084 * _ANG_TO_BOHR,
    },
}

_ENV_TERMS_R_GRID: List[float] = [1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0]
_ENV_H2_RG_R_GRID: List[float] = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 10.0]
_ENV_AR_HF_R_GRID: List[float] = [4.5, 5.0, 5.5, 6.0, 7.0, 8.5, 10.0]
_ENV_HB_R_GRID: List[float] = [4.2, 4.8, 5.4, 6.0, 7.0, 8.5, 10.0]

BLOCK_C_SPECS: Dict[str, Dict[str, Any]] = {
    "He2": {
        "r_grid": _ENV_TERMS_R_GRID,
        "r_definition": "R(He1...He2)",
        "orientation": "collinear_z",
        "geometry_source": "data/diagnostics/env_terms_vs_exact.json",
        "env_reference_source": "data/diagnostics/env_terms_vs_exact.json",
        "frag_a": "He",
        "frag_b": "He",
        "pair_labels": ["He1", "He2"],
    },
    "Ne2": {
        "r_grid": _ENV_TERMS_R_GRID,
        "r_definition": "R(Ne1...Ne2)",
        "orientation": "collinear_z",
        "geometry_source": "data/diagnostics/env_terms_vs_exact.json",
        "env_reference_source": "data/diagnostics/env_terms_vs_exact.json",
        "frag_a": "Ne",
        "frag_b": "Ne",
        "pair_labels": ["Ne1", "Ne2"],
    },
    "H2...He": {
        "r_grid": _ENV_H2_RG_R_GRID,
        "r_definition": "R(H2_midpoint...He)",
        "orientation": "T_shaped_3D",
        "geometry_source": "tools/validate_env_boundary_curves.py::run_rare_gas_complexes + BLOCK_A_SPECS[H2]",
        "env_reference_source": "data/diagnostics/env_boundary_validation.json",
        "frag_a": "H2",
        "frag_b": "He",
        "pair_labels": ["H2", "He"],
    },
    "H2...Ne": {
        "r_grid": _ENV_H2_RG_R_GRID,
        "r_definition": "R(H2_midpoint...Ne)",
        "orientation": "T_shaped_3D",
        "geometry_source": "tools/validate_env_boundary_curves.py::run_rare_gas_complexes + BLOCK_A_SPECS[H2]",
        "env_reference_source": "data/diagnostics/env_boundary_validation.json",
        "frag_a": "H2",
        "frag_b": "Ne",
        "pair_labels": ["H2", "Ne"],
    },
    "Ar...HF": {
        "r_grid": _ENV_AR_HF_R_GRID,
        "r_definition": "R(F...Ar)",
        "orientation": "linear_F-H...Ar",
        "geometry_source": "tools/validate_env_boundary_curves.py::run_rare_gas_complexes + BLOCK_A_SPECS[HF]",
        "env_reference_source": "data/diagnostics/env_boundary_validation.json",
        "frag_a": "HF",
        "frag_b": "Ar",
        "pair_labels": ["HF", "Ar"],
    },
    "(H2O)2": {
        "r_grid": _ENV_HB_R_GRID,
        "r_definition": "R(O1...O2)",
        "orientation": "linear_Hbond_O1-H1...O2",
        "geometry_source": "tools/validate_env_boundary_curves.py::run_hydrogen_bonded_dimers + BLOCK_A_SPECS[H2O]",
        "env_reference_source": "data/diagnostics/env_boundary_validation.json",
        "frag_a": "H2O",
        "frag_b": "H2O",
        "pair_labels": ["O1H1", "O1H2", "O2H3", "O2H4"],
    },
    "(HF)2": {
        "r_grid": _ENV_HB_R_GRID,
        "r_definition": "R(F1...F2)",
        "orientation": "linear_F1-H1...F2-H2",
        "geometry_source": "tools/validate_env_boundary_curves.py::run_hydrogen_bonded_dimers + BLOCK_A_SPECS[HF]",
        "env_reference_source": "data/diagnostics/env_boundary_validation.json",
        "frag_a": "HF",
        "frag_b": "HF",
        "pair_labels": ["HF1", "HF2"],
    },
}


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


def _resolve_active_atoms(active_atoms):
    """Return a deep copy of ``active_atoms`` with symmetry-equivalent coordinates expanded."""
    return resolve_atom_coordinates(copy.deepcopy(list(active_atoms)))


def build_sto6g_integrals(active_atoms, basis: str):
    """Build exact all-electron STO-6G AO integrals for ``active_atoms`` (expanding symmetry partners)."""
    resolved = _resolve_active_atoms(active_atoms)
    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, basis),
        )
        for a in resolved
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
    h_a = getattr(ints, "h_alpha", None)
    h_b = getattr(ints, "h_beta", None)
    eri_act = ao2mo.incore.full(ints.eri, Ca).reshape(n_a, n_a, n_a, n_a)
    if h_a is not None and h_b is not None:
        h_avg = 0.5 * (h_a + h_b)
        Fc_a = h_a + 2.0 * Jc - Kc
        Fc_b = h_b + 2.0 * Jc - Kc
        Fc = 0.5 * (Fc_a + Fc_b)
        e_core = float(np.sum(Dc * (h_avg + Fc)) + ints.vnn)
        h1a = Ca.T @ Fc_a @ Ca
        h1b = Ca.T @ Fc_b @ Ca
        e_act, civec = fci.direct_uhf.kernel(
            (h1a, h1b), (eri_act, eri_act, eri_act), n_a, nelec_act
        )
        e_tot = float(e_core + e_act)
        (dm1a_act, dm1b_act), (dm2aa, dm2ab, dm2bb) = fci.direct_uhf.make_rdm12s(
            civec, n_a, nelec_act
        )
        dm1_act = dm1a_act + dm1b_act
        dm2_act = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb
    else:
        Fc = ints.h + 2.0 * Jc - Kc
        e_core = float(np.sum(Dc * (ints.h + Fc)) + ints.vnn)
        h1_act = Ca.T @ Fc @ Ca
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
    active_atoms = _resolve_active_atoms(deck.geometry)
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
            eq_atoms = _resolve_active_atoms(eq_deck.geometry)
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



def _build_block_c_atoms(pair: str, r_bohr: float):
    """Build Block (c) pair atoms (in Bohr) and ``(frag_a_idx, frag_b_idx)`` per pair-domain design note §3."""
    from phatpsy.schema import AtomConfig

    R = float(r_bohr)
    if pair == "He2":
        atoms = [AtomConfig(element="He", xyz=[0.0, 0.0, 0.0]), AtomConfig(element="He", xyz=[0.0, 0.0, R])]
        return atoms, [0], [1]
    if pair == "Ne2":
        atoms = [AtomConfig(element="Ne", xyz=[0.0, 0.0, 0.0]), AtomConfig(element="Ne", xyz=[0.0, 0.0, R])]
        return atoms, [0], [1]
    if pair in ("H2...He", "H2...Ne"):
        rg = "He" if pair == "H2...He" else "Ne"
        half_hh = 1.401 * 0.5
        atoms = [
            AtomConfig(element="H", xyz=[-half_hh, 0.0, 0.0]),
            AtomConfig(element="H", xyz=[+half_hh, 0.0, 0.0]),
            AtomConfig(element=rg, xyz=[0.0, 0.0, R]),
        ]
        return atoms, [0, 1], [2]
    if pair == "Ar...HF":
        r_hf = 1.7328
        atoms = [
            AtomConfig(element="F", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(element="H", xyz=[0.0, 0.0, r_hf]),
            AtomConfig(element="Ar", xyz=[0.0, 0.0, R]),
        ]
        return atoms, [0, 1], [2]
    if pair == "(H2O)2":
        r_oh = 1.8088
        ang = np.deg2rad(104.52)
        half_ang = 0.5 * ang
        atoms = [
            # Donor H2O_1: O1 at origin, H1 along +z, H2 at 104.52 deg
            AtomConfig(element="O", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(element="H", xyz=[0.0, 0.0, r_oh]),
            AtomConfig(element="H", xyz=[float(r_oh * np.sin(ang)), 0.0, float(r_oh * np.cos(ang))]),
            # Acceptor H2O_2: O2 at (0, 0, R), symmetric H3/H4 pointing away (+z)
            AtomConfig(element="O", xyz=[0.0, 0.0, R]),
            AtomConfig(element="H", xyz=[float(r_oh * np.sin(half_ang)), 0.0, float(R + r_oh * np.cos(half_ang))]),
            AtomConfig(element="H", xyz=[float(-r_oh * np.sin(half_ang)), 0.0, float(R + r_oh * np.cos(half_ang))]),
        ]
        return atoms, [0, 1, 2], [3, 4, 5]
    if pair == "(HF)2":
        r_hf = 1.7328
        atoms = [
            AtomConfig(element="F", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(element="H", xyz=[0.0, 0.0, r_hf]),
            AtomConfig(element="F", xyz=[0.0, 0.0, R]),
            AtomConfig(element="H", xyz=[0.0, 0.0, R + r_hf]),
        ]
        return atoms, [0, 1], [2, 3]
    raise ValueError(f"Unknown Block (c) pair {pair!r}.")


def _lift_fragment_orbs(
    nao_full: int,
    frag_ao_map: np.ndarray,
    masks_local: Sequence[np.ndarray],
    x_local: Sequence[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Lift fragment-local AO masks and orbital vectors into the full pair AO space."""
    m_out: List[np.ndarray] = []
    x_out: List[np.ndarray] = []
    for m_loc, v_loc in zip(masks_local, x_local):
        m_out.append(np.asarray(frag_ao_map[np.asarray(m_loc, dtype=int)], dtype=int))
        v_full = np.zeros(nao_full, dtype=float)
        v_full[frag_ao_map] = np.asarray(v_loc, dtype=float)
        x_out.append(v_full)
    return m_out, x_out


def _build_fragment_vb_block(
    frag_atoms,
    basis: str,
    nao_full: int,
    frag_ao_map: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], Tuple[int, int]]:
    """Build fragment-local inactive/active masks and orbital seeds lifted to ``nao_full``."""
    frag_ints = build_sto6g_integrals(frag_atoms, basis)
    n_f = int(frag_ints.nao)
    all_local = np.arange(n_f, dtype=int)

    if len(frag_atoms) == 1:
        # Rare-gas atom: (n_occ - 1) inactive + 1 active occupied + 1 active virtual -> CAS(2,2)
        z = int(_atomic_num(frag_atoms[0]))
        n_occ = z // 2
        with contextlib.redirect_stdout(io.StringIO()):
            mf_rg = pyscf_mean_field(frag_ints, (n_occ, n_occ), "RHF")
        mo = np.asarray(mf_rg.mo_coeff, dtype=float)

        # For Ne/Ar, pick the axial p_z occupied orbital from the degenerate valence p shell
        occ_idx = list(range(n_occ))
        if n_occ >= 5:
            bfs = atom_basis(tuple(float(v) for v in frag_atoms[0].xyz), frag_atoms[0].element, basis)
            pz_ao = [i for i, bf in enumerate(bfs) if getattr(bf, "l", 0) == 1 and getattr(bf, "m", 0) == 0]
            if pz_ao:
                # Among the top 3 occupied (valence p shell), pick the one with largest p_z weight
                p_shell = occ_idx[-3:]
                S_f = np.asarray(frag_ints.S, dtype=float)
                best_p = max(
                    p_shell,
                    key=lambda k: float(np.sum((S_f[pz_ao, :] @ mo[:, k]) ** 2)),
                )
                inact_idx = [k for k in occ_idx if k != best_p]
                act_occ_idx = best_p
            else:
                inact_idx = occ_idx[:-1]
                act_occ_idx = occ_idx[-1]
        else:
            inact_idx = occ_idx[:-1]
            act_occ_idx = occ_idx[-1]

        # Active virtual: pick the virtual orbital maximizing MP2 pair-correlation score
        # K_{iv}^2 / (e_v - e_i), guaranteeing the global CAS(2,2) minimum and E(DZP) <= E(DZ)
        act_virt_idx = n_occ
        if n_f > n_occ:
            mo_e = np.asarray(mf_rg.mo_energy, dtype=float)
            c_occ = mo[:, act_occ_idx]
            eri_f = np.asarray(frag_ints.eri, dtype=float)
            best_score = -1.0
            for v in range(n_occ, n_f):
                c_v = mo[:, v]
                k_iv = float(np.einsum("p,q,r,s,pqrs->", c_occ, c_v, c_occ, c_v, eri_f))
                denom = max(float(mo_e[v] - mo_e[act_occ_idx]), 0.1)
                score = (k_iv * k_iv) / denom
                if score > best_score:
                    best_score = score
                    act_virt_idx = v

        m_i_loc = [all_local.copy() for _ in inact_idx]
        x_i_loc = [mo[:, k].copy() for k in inact_idx]
        m_a_loc = [all_local.copy(), all_local.copy()]
        x_a_loc = [mo[:, act_occ_idx].copy(), mo[:, act_virt_idx].copy()]
        nelec_frag = (1, 1)
    else:
        roles_f, nelec_frag, x0_f, m_bl_lp_f, _ = build_bond_local_lp_and_deloc_masks(
            frag_atoms, frag_ints, net_spin=0
        )
        m_i_loc = [m for r, m in zip(roles_f, m_bl_lp_f) if r == "inactive"]
        x_i_loc = [x for r, x in zip(roles_f, x0_f) if r == "inactive"]
        m_a_loc = [m for r, m in zip(roles_f, m_bl_lp_f) if r == "active"]
        x_a_loc = [x for r, x in zip(roles_f, x0_f) if r == "active"]

    m_i, x_i = _lift_fragment_orbs(nao_full, frag_ao_map, m_i_loc, x_i_loc)
    m_a, x_a = _lift_fragment_orbs(nao_full, frag_ao_map, m_a_loc, x_a_loc)
    return m_i, x_i, m_a, x_a, nelec_frag


def _measure_block_c_core(
    *,
    active_atoms,
    basis: str,
    roles: List[str],
    m_vb: List[np.ndarray],
    x0_seed: List[np.ndarray],
    nelec_act: Tuple[int, int],
    pair_labels: List[str],
    entry_meta: Dict[str, Any],
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
    return_vb_orbs: bool = False,
) -> Any:
    """Core measurement routine for Block (c) fragment references and weak-pair entries."""
    from pyscf import mcscf

    pin_single_thread_env()
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
    ints = build_sto6g_integrals(active_atoms, basis)

    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]

    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    n_pairs = len(pair_labels)
    pair_of_orb = [i // 2 for i in range(n_a)]

    # 1. Single-determinant RHF baseline
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")
    e_hf = float(mf.e_tot)

    # 2. VB side: MaskedVB with fragment-local bond_local_lp domains
    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    x0_vb = vb_model.pack(x0_seed)
    vb_res = vb_model.optimize(x0_vb, maxiter=maxiter, gtol=gtol)
    if prev_vb_orbs is not None:
        try:
            x0_prev = vb_model.pack(prev_vb_orbs)
            vb_res_prev = vb_model.optimize(x0_prev, maxiter=maxiter, gtol=gtol)
            if vb_res_prev.success and (not vb_res.success or vb_res_prev.fun < vb_res.fun - 1.0e-7):
                vb_res = vb_res_prev
        except Exception:
            pass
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

    # 3. Delocalized MaskedVB + independent PySCF mcscf.CASSCF oracle
    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))

    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.max_cycle_macro = 200
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    e_casscf = float(mc.e_tot)

    # Bidirectional oracle parity check
    if deloc_res.fun - e_casscf > ORACLE_TOL_HA:
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        orbs_from_mc = [mo_c[:, i] for i in range(n_i + n_a)]
        deloc_res2 = deloc_model.optimize(deloc_model.pack(orbs_from_mc), maxiter=maxiter, gtol=gtol)
        if deloc_res2.fun < deloc_res.fun:
            deloc_res = deloc_res2
    elif e_casscf - deloc_res.fun > ORACLE_TOL_HA:
        # Re-run CASSCF tightly from the lower deloc_res solution
        with contextlib.redirect_stdout(io.StringIO()):
            mc2 = mcscf.CASSCF(mf, n_a, nelec_act)
            mc2.verbose = 0
            mc2.conv_tol = 1.0e-11
            mc2.conv_tol_grad = 1.0e-8
            mc2.max_cycle_macro = 250
            mc2.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
        if float(mc2.e_tot) < e_casscf:
            mc = mc2
            e_casscf = float(mc.e_tot)

    oracle_parity_ha = abs(float(deloc_res.fun) - e_casscf)
    assert oracle_parity_ha <= ORACLE_TOL_HA, (
        f"Oracle parity violated for {entry_meta.get('pair')} {basis} R={entry_meta.get('r_bohr')}: "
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
        "block": "c",
        "entry_kind": entry_meta["entry_kind"],
        "system": entry_meta["system"],
        "pair": entry_meta["pair"],
        "basis": basis,
        "r_bohr": entry_meta["r_bohr"],
        "r_label": entry_meta["r_label"],
        "r_definition": entry_meta["r_definition"],
        "orientation": entry_meta["orientation"],
        "geometry_source": entry_meta["geometry_source"],
        "env_reference_source": entry_meta["env_reference_source"],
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
        "fragment_references": entry_meta.get("fragment_references"),
        "interaction_energy": entry_meta.get("interaction_energy"),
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



def measure_block_c_fragment_ref(
    element: str,
    basis: str,
    *,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Measure an isolated fragment CAS(2,2) reference (He, Ne, Ar, or H2 at 1.401 Bohr) for Block (c)."""
    from phatpsy.schema import AtomConfig

    if element == "H2":
        half_hh = 1.401 * 0.5
        active_atoms = [
            AtomConfig(element="H", xyz=[-half_hh, 0.0, 0.0]),
            AtomConfig(element="H", xyz=[+half_hh, 0.0, 0.0]),
        ]
        r_bohr = 1.401
        r_label = "eq_1.401"
        r_def = "R(H1-H2)"
        orient = "isolated_diatomic"
        geom_src = "BLOCK_A_SPECS[H2] (true r_HH=1.401 Bohr)"
    else:
        active_atoms = [AtomConfig(element=element, xyz=[0.0, 0.0, 0.0])]
        r_bohr = None
        r_label = "isolated_atom"
        r_def = None
        orient = "isolated_atom"
        geom_src = "isolated_atom_origin"

    ints = build_sto6g_integrals(active_atoms, basis)
    nao = int(ints.nao)
    m_i, x_i, m_a, x_a, nelec_act = _build_fragment_vb_block(
        active_atoms, basis, nao, np.arange(nao, dtype=int)
    )
    roles = ["inactive"] * len(m_i) + ["active"] * len(m_a)
    m_vb = m_i + m_a
    x0_seed = x_i + x_a
    meta = {
        "entry_kind": "fragment_reference",
        "system": element,
        "pair": element,
        "r_bohr": r_bohr,
        "r_label": r_label,
        "r_definition": r_def,
        "orientation": orient,
        "geometry_source": geom_src,
        "env_reference_source": None,
        "fragment_references": None,
        "interaction_energy": None,
    }
    return _measure_block_c_core(
        active_atoms=active_atoms,
        basis=basis,
        roles=roles,
        m_vb=m_vb,
        x0_seed=x0_seed,
        nelec_act=nelec_act,
        pair_labels=[element],
        entry_meta=meta,
        maxiter=maxiter,
        gtol=gtol,
        return_vb_orbs=False,
    )


def measure_block_c_entry(
    pair: str,
    basis: str,
    r_bohr: float,
    *,
    frag_refs: Dict[str, Dict[str, Any]],
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
    return_vb_orbs: bool = False,
) -> Any:
    """Measure one Block (c) weak-pair entry at distance ``r_bohr`` (Bohr)."""
    spec = BLOCK_C_SPECS[pair]
    active_atoms, idx_a, idx_b = _build_block_c_atoms(pair, r_bohr)
    ints = build_sto6g_integrals(active_atoms, basis)
    nao_full = int(ints.nao)
    atom_of = np.asarray(ints.atom_of, dtype=int)

    ao_a = np.where(np.isin(atom_of, idx_a))[0]
    ao_b = np.where(np.isin(atom_of, idx_b))[0]
    frag_a_atoms = [active_atoms[i] for i in idx_a]
    frag_b_atoms = [active_atoms[i] for i in idx_b]

    m_i_a, x_i_a, m_a_a, x_a_a, nelec_a = _build_fragment_vb_block(
        frag_a_atoms, basis, nao_full, ao_a
    )
    m_i_b, x_i_b, m_a_b, x_a_b, nelec_b = _build_fragment_vb_block(
        frag_b_atoms, basis, nao_full, ao_b
    )

    roles = ["inactive"] * (len(m_i_a) + len(m_i_b)) + ["active"] * (len(m_a_a) + len(m_a_b))
    m_vb = m_i_a + m_i_b + m_a_a + m_a_b
    x0_seed = x_i_a + x_i_b + x_a_a + x_a_b
    nelec_act = (nelec_a[0] + nelec_b[0], nelec_a[1] + nelec_b[1])

    fa_name = spec["frag_a"]
    fb_name = spec["frag_b"]
    ref_a = frag_refs[fa_name]
    ref_b = frag_refs[fb_name]

    meta = {
        "entry_kind": "pair",
        "system": pair,
        "pair": pair,
        "r_bohr": float(r_bohr),
        "r_label": f"R={float(r_bohr):.1f}",
        "r_definition": spec["r_definition"],
        "orientation": spec["orientation"],
        "geometry_source": spec["geometry_source"],
        "env_reference_source": spec["env_reference_source"],
        "fragment_references": {
            "frag_a": {
                "system": fa_name,
                "source": ref_a["source"],
                "e_vb_ha": float(ref_a["e_vb_ha"]),
                "e_casscf_ha": float(ref_a["e_casscf_ha"]),
            },
            "frag_b": {
                "system": fb_name,
                "source": ref_b["source"],
                "e_vb_ha": float(ref_b["e_vb_ha"]),
                "e_casscf_ha": float(ref_b["e_casscf_ha"]),
            },
        },
        "interaction_energy": None,
    }
    res = _measure_block_c_core(
        active_atoms=active_atoms,
        basis=basis,
        roles=roles,
        m_vb=m_vb,
        x0_seed=x0_seed,
        nelec_act=nelec_act,
        pair_labels=list(spec["pair_labels"]),
        entry_meta=meta,
        maxiter=maxiter,
        gtol=gtol,
        prev_vb_orbs=prev_vb_orbs,
        return_vb_orbs=return_vb_orbs,
    )
    entry, vb_orbs = res if return_vb_orbs else (res, None)

    # Populate interaction energies relative to isolated fragments
    e_vb_inf = float(ref_a["e_vb_ha"]) + float(ref_b["e_vb_ha"])
    e_cas_inf = float(ref_a["e_casscf_ha"]) + float(ref_b["e_casscf_ha"])
    de_int_vb = float(entry["e_vb_ha"] - e_vb_inf)
    de_int_cas = float(entry["e_casscf_ha"] - e_cas_inf)
    de_corr_int = float(de_int_cas - de_int_vb)
    entry["interaction_energy"] = {
        "delta_e_int_vb_ha": de_int_vb,
        "delta_e_int_vb_mha": float(de_int_vb * HARTREE_TO_MHA),
        "delta_e_int_casscf_ha": de_int_cas,
        "delta_e_int_casscf_mha": float(de_int_cas * HARTREE_TO_MHA),
        "delta_e_corr_int_ha": de_corr_int,
        "delta_e_corr_int_mha": float(de_corr_int * HARTREE_TO_MHA),
        "delta_e_corr_int_ev": float(de_corr_int * HARTREE_TO_EV),
    }
    if return_vb_orbs:
        return entry, vb_orbs
    return entry


def measure_block_d_cross_check(
    *,
    systems: Sequence[str] = BLOCK_D_CROSS_CHECK_SYSTEMS,
    bases: Sequence[str] = BLOCK_D_CROSS_CHECK_BASES,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Bound |E_engine_CASSCF - E_PySCF_CASSCF| on N2 and NO (CASSCF parity check)."""
    from pyscf import mcscf

    pin_single_thread_env()
    records: List[Dict[str, Any]] = []
    max_diff_ha = 0.0

    for basis in bases:
        for system in systems:
            spec = BLOCK_A_SPECS[system]
            r_eq = float(spec["r_grid"][0])
            net_spin = int(spec["net_spin"])
            deck = build_block_a_deck(system, basis, r_eq)
            deck.ensure_atom_ids()
            active_atoms = _resolve_active_atoms(deck.geometry)
            ints = build_sto6g_integrals(active_atoms, basis)
            roles, nelec_act, x0_seed, _, m_deloc = build_bond_local_lp_and_deloc_masks(
                active_atoms, ints, net_spin=net_spin
            )
            n_i = sum(1 for r in roles if r == "inactive")
            n_a = sum(1 for r in roles if r == "active")
            nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])

            with contextlib.redirect_stdout(io.StringIO()):
                mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")

            # Engine CASSCF = delocalized MaskedVB (PHATPSY Riemannian L-BFGS + active FCI)
            eng_model = MaskedVB(ints, roles, m_deloc, nelec_act)
            eng_res = eng_model.optimize(eng_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
            if not eng_res.success:
                eng_res = _recover_vb_convergence(
                    eng_model,
                    eng_res,
                    ints=ints,
                    roles=roles,
                    m_bl_lp=m_deloc,
                    nelec_act=nelec_act,
                    x0_seed=x0_seed,
                    mf=mf,
                    maxiter=maxiter,
                    gtol=gtol,
                )
            Xi_e, Xa_e = eng_model.spaces(eng_model.orbitals(eng_res.x))

            # Independent PySCF CASSCF oracle on the identical integral tensor
            with contextlib.redirect_stdout(io.StringIO()):
                mc = mcscf.CASSCF(mf, n_a, nelec_act)
                mc.verbose = 0
                mc.conv_tol = 1.0e-10
                mc.conv_tol_grad = 1.0e-7
                mc.max_cycle_macro = 200
                mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_e, Xa_e, ints.S))
            e_pyscf = float(mc.e_tot)

            # If engine landed slightly above PySCF, re-optimize from PySCF orbitals to verify parity
            if float(eng_res.fun) - e_pyscf > ORACLE_TOL_HA:
                mo_c = np.asarray(mc.mo_coeff, dtype=float)
                orbs_mc = [mo_c[:, i] for i in range(n_i + n_a)]
                eng_res2 = eng_model.optimize(eng_model.pack(orbs_mc), maxiter=maxiter, gtol=gtol)
                if float(eng_res2.fun) < float(eng_res.fun):
                    eng_res = eng_res2

            e_engine = float(eng_res.fun)
            abs_diff_ha = abs(e_engine - e_pyscf)
            max_diff_ha = max(max_diff_ha, abs_diff_ha)

            rec = {
                "system": system,
                "basis": basis,
                "r_bohr": r_eq,
                "net_spin": net_spin,
                "active_space": f"CAS({sum(nelec_act)},{n_a})",
                "n_inactive": int(n_i),
                "n_active": int(n_a),
                "nelec_act": [int(nelec_act[0]), int(nelec_act[1])],
                "e_engine_casscf_ha": e_engine,
                "e_pyscf_casscf_ha": e_pyscf,
                "abs_diff_ha": float(abs_diff_ha),
                "abs_diff_mha": float(abs_diff_ha * HARTREE_TO_MHA),
                "engine_converged": bool(eng_res.success),
                "engine_grad_norm_proj": float(eng_res.grad_norm_proj),
            }
            records.append(rec)

    bound_mha = float(max_diff_ha * HARTREE_TO_MHA)
    return {
        "systems": list(systems),
        "bases": list(bases),
        "bound_ha": float(max_diff_ha),
        "bound_mha": bound_mha,
        "within_1mha": bool(bound_mha <= THRESHOLDS["attribution_agreement_mha"]),
        "within_oracle_tol": bool(max_diff_ha <= ORACLE_TOL_HA),
        "records": records,
    }


def _build_embedded_slab_integrals(
    active_atoms,
    spectator_atoms,
    basis: str = "SZ",
):
    """Build exact_backprojected STO-6G embedded AO integrals matching LocalizedVBDriver."""
    from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals

    active_bases = [
        atom_basis(tuple(float(v) for v in a.xyz), a.element, basis) for a in active_atoms
    ]
    spec_bases = [
        atom_basis(tuple(float(v) for v in s.xyz), s.element, basis) for s in spectator_atoms
    ]
    n_act_ao = sum(len(b) for b in active_bases)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = sum(len(b) for b in active_bases) + sum(len(b) for b in spec_bases)
    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs,
        n_prim=6,
        return_pyscf_context=True,
        build_eri=(n_total_ao <= 30),
    )

    env_cols: List[np.ndarray] = []
    # Active-atom frozen cores
    offset = 0
    for a, b_a in zip(active_atoms, active_bases):
        z_a = int(_atomic_num(a))
        nc_a = _core_shells_count(z_a)
        if nc_a > 0:
            c_a = (float(a.xyz[0]), float(a.xyz[1]), float(a.xyz[2]))
            f_env = FrozenEnvironmentAtom.from_atomic_rhf(float(z_a), c_a, b_a, n_occ=nc_a)
            for ck in range(nc_a):
                v = np.zeros(n_total_ao, dtype=float)
                v[offset : offset + len(b_a)] = f_env.C_occ[:, ck]
                env_cols.append(v)
        offset += len(b_a)

    # Spectator-atom frozen occupied orbitals (atomic RHF, matching LocalizedVBDriver)
    spec_offset = n_act_ao
    for s, b_s in zip(spectator_atoms, spec_bases):
        z_s = int(_atomic_num(s))
        c_s = (float(s.xyz[0]), float(s.xyz[1]), float(s.xyz[2]))
        se = FrozenEnvironmentAtom.from_atomic_rhf(float(z_s), c_s, b_s, n_occ=z_s // 2)
        for ck in range(se.C_occ.shape[1]):
            v = np.zeros(n_total_ao, dtype=float)
            v[spec_offset : spec_offset + len(b_s)] = se.C_occ[:, ck]
            env_cols.append(v)
        spec_offset += len(b_s)

    C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao, 0), dtype=float)
    ints = embed_from_full_integrals(
        ab_ints,
        C_env_all,
        active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx_ab,
    )
    return ints


def _build_block_d_system(
    slab_system: str,
    *,
    basis: str = BLOCK_D_BASIS,
    repo_root: Optional[Path] = None,
):
    """Load Block (d) active/spectator atoms, vb_orbital_specs, net_spin, and pair mapping."""
    import json
    import math
    from phatpsy.schema import AtomConfig, CalculationDeck
    from phatpsy.vb_driver import build_surface_reaction_vb_specs

    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    spec = BLOCK_D_SPECS[slab_system]

    if slab_system == "Ni_bulk":
        deck = CalculationDeck.from_yaml(root / "examples" / "ni13.yaml")
        deck.ensure_atom_ids()
        atoms_all = _resolve_active_atoms(deck.geometry)
        active_atoms = [
            AtomConfig(id=a.id, element="Ni", xyz=list(a.xyz), active=True, fixed=True, basis=basis)
            for a in atoms_all[:2]
        ]
        spectator_atoms = [
            AtomConfig(id=a.id, element="Ni", xyz=list(a.xyz), active=False, fixed=True, basis=basis)
            for a in atoms_all[2:]
        ]
        vb_specs = (
            [{"role": "inactive", "atoms": ["Ni1"]} for _ in range(3)]
            + [{"role": "inactive", "atoms": ["Ni2"]} for _ in range(3)]
            + [{"role": "active", "atoms": ["Ni1"]} for _ in range(3)]
            + [{"role": "active", "atoms": ["Ni2"]} for _ in range(3)]
        )
        pair_of_orb = [0, 0, 0, 1, 1, 1]
        pair_labels = list(spec["pair_labels"])
        return active_atoms, spectator_atoms, vb_specs, int(spec["net_spin"]), pair_of_orb, pair_labels, None

    if slab_system == "Ni_slab":
        deck = CalculationDeck.from_yaml(root / "examples" / "ni16_100.yaml")
        deck.ensure_atom_ids()
        atoms_all = _resolve_active_atoms(deck.geometry)
        active_raw = [a for a in atoms_all if not getattr(a, "virtual", False)]
        spec_raw = [a for a in atoms_all if getattr(a, "virtual", False)]
        active_atoms = [
            AtomConfig(id=a.id, element="Ni", xyz=list(a.xyz), active=True, fixed=True, basis=basis)
            for a in active_raw
        ]
        spectator_atoms = [
            AtomConfig(id=a.id, element="Ni", xyz=list(a.xyz), active=False, fixed=True, basis=basis)
            for a in spec_raw
        ]
        a0, a1 = active_atoms[0].id, active_atoms[1].id
        vb_specs = (
            [{"role": "inactive", "atoms": [a0]} for _ in range(3)]
            + [{"role": "inactive", "atoms": [a1]} for _ in range(3)]
            + [{"role": "active", "atoms": [a0]} for _ in range(3)]
            + [{"role": "active", "atoms": [a1]} for _ in range(3)]
        )
        pair_of_orb = [0, 0, 0, 1, 1, 1]
        pair_labels = list(spec["pair_labels"])
        return active_atoms, spectator_atoms, vb_specs, int(spec["net_spin"]), pair_of_orb, pair_labels, None

    # NO/Ni4/Ni9(100) stationary points from Phase 18 Stage 3 record
    s3_path = root / "data" / "no_ni100_dissociation" / "stage3_no_dissociation_cas11_11.json"
    s3_data = json.loads(s3_path.read_text(encoding="utf-8"))
    sp = s3_data["stationary_points"][slab_system]
    ads_xyz = sp["adsorbate_xyz_bohr"]

    a_nn = 4.71
    h = 0.5 * a_nn
    z2 = -a_nn / math.sqrt(2.0)
    active_ni = [
        AtomConfig(id="Ni1", element="Ni", xyz=[h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni2", element="Ni", xyz=[-h, h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni3", element="Ni", xyz=[-h, -h, 0.0], active=True, fixed=True, basis=basis),
        AtomConfig(id="Ni4", element="Ni", xyz=[h, -h, 0.0], active=True, fixed=True, basis=basis),
    ]
    ads_atoms = [
        AtomConfig(id="N1", element="N", xyz=[float(c) for c in ads_xyz["N1"]], active=True, fixed=False, basis=basis),
        AtomConfig(id="O1", element="O", xyz=[float(c) for c in ads_xyz["O1"]], active=True, fixed=False, basis=basis),
    ]
    spec_coords = [
        ("Ni5", [0.0, 0.0, z2]),
        ("Ni6", [3.0 * h, h, 0.0]),
        ("Ni7", [3.0 * h, -h, 0.0]),
        ("Ni8", [-3.0 * h, h, 0.0]),
        ("Ni9", [-3.0 * h, -h, 0.0]),
        ("Ni10", [h, 3.0 * h, 0.0]),
        ("Ni11", [-h, 3.0 * h, 0.0]),
        ("Ni12", [h, -3.0 * h, 0.0]),
        ("Ni13", [-h, -3.0 * h, 0.0]),
    ]
    spectator_atoms = [
        AtomConfig(id=sid, element="Ni", xyz=c, active=False, fixed=True, basis=basis)
        for sid, c in spec_coords
    ]
    active_atoms = active_ni + ads_atoms
    vb_specs = build_surface_reaction_vb_specs(
        active_atoms + spectator_atoms,
        "no_dissociation_cas11_11",
        include_cores=False,
    )
    # Active orbitals: 2 on Ni1+NO, 2 on Ni2+NO, 2 on Ni3+NO, 2 on Ni4+NO, 3 on NO_rxn
    pair_of_orb = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    pair_labels = list(spec["pair_labels"])
    sp_ref_energy = float(sp["total_energy_ha"])
    return active_atoms, spectator_atoms, vb_specs, int(spec["net_spin"]), pair_of_orb, pair_labels, sp_ref_energy


def measure_block_d_entry(
    slab_system: str,
    *,
    cross_check: Dict[str, Any],
    basis: str = BLOCK_D_BASIS,
    repo_root: Optional[Path] = None,
    maxiter: int = 350,
    gtol: float = 1.0e-6,
    prev_vb_orbs: Optional[Sequence[np.ndarray]] = None,
    return_vb_orbs: bool = False,
) -> Any:
    """Measure one Block (d) slab entry against the engine CASSCF (delocalized MaskedVB) reference."""
    from phatpsy.vb_driver import build_surface_reaction_vb_specs

    pin_single_thread_env()
    spec = BLOCK_D_SPECS[slab_system]
    active_atoms, spectator_atoms, vb_specs, net_spin, pair_of_orb, pair_labels, sp_ref_energy = (
        _build_block_d_system(slab_system, basis=basis, repo_root=repo_root)
    )
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
    ints = _build_embedded_slab_integrals(active_atoms, spectator_atoms, basis=basis)

    roles, m_vb, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms,
        ints,
        "custom",
        "exact_backprojected",
        net_spin,
        0,
        vb_orbital_specs=vb_specs,
        sto_ng_primitives=6,
    )
    all_ao = np.arange(int(ints.nao), dtype=int)
    m_deloc = [all_ao.copy() for _ in range(len(roles))]

    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    n_pairs = len(pair_labels)

    # For NO/Ni4/Ni9(100) CAS(11,11), warm-seed from CAS(9,10) (matching tools/run_no_ni100_dissociation.py)
    if spec["system"] == "NO_Ni100":
        specs_910 = build_surface_reaction_vb_specs(
            active_atoms + spectator_atoms, "no_dissociation", include_cores=False
        )
        roles_910, m_910, nelec_910, x0_910 = _build_general_vb_setup(
            active_atoms,
            ints,
            "custom",
            "exact_backprojected",
            net_spin,
            0,
            vb_orbital_specs=specs_910,
            sto_ng_primitives=6,
        )
        m910 = MaskedVB(ints, roles_910, m_910, nelec_910)
        r910 = m910.optimize(m910.pack(x0_910), maxiter=250, gtol=1.0e-5)
        orbs_910 = m910.orbitals(r910.x)
        # Promote the last dom_rxn inactive orbital from CAS(9,10) to active in CAS(11,11)
        dom_rxn_set = {a.id for a in active_atoms}
        idx_prom = max(
            i
            for i, sp_i in enumerate(specs_910)
            if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_rxn_set
        )
        orbs_prom = [orbs_910[i] for i in range(len(orbs_910)) if i != idx_prom] + [orbs_910[idx_prom]]
        if len(orbs_prom) == len(roles):
            x0_seed = orbs_prom

    # 1. Single-determinant mean-field baseline
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF" if net_spin == 0 else "ROHF")
    e_hf = float(mf.e_tot)

    # 2. VB side: MaskedVB with localized slab domains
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

    # 3. Engine CASSCF reference: delocalized MaskedVB on identical embedded integrals & active space
    eng_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    eng_res = eng_model.optimize(eng_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    if not eng_res.success:
        eng_res = _recover_vb_convergence(
            eng_model,
            eng_res,
            ints=ints,
            roles=roles,
            m_bl_lp=m_deloc,
            nelec_act=nelec_act,
            x0_seed=vb_orbs,
            mf=mf,
            maxiter=maxiter,
            gtol=gtol,
        )
    e_casscf = float(eng_res.fun)
    eng_orbs = eng_model.orbitals(eng_res.x)
    Xi_cas, Xa_cas = eng_model.spaces(eng_orbs)
    Ci_cas, Ca_cas = _orthonormalize_spaces(Xi_cas, Xa_cas, ints.S)
    cas_state_raw = solve_active_rdm12(ints, Ci_cas, Ca_cas, nelec_act)
    cas_state = align_active_space_procrustes(Ca_vb, cas_state_raw, ints.S)

    # 4. Remainder & domain cost (recorded side by side)
    delta_e_corr_ha = float(e_casscf - e_vb)
    if 0.0 < delta_e_corr_ha < 1.0e-9:
        delta_e_corr_ha = 0.0
    delta_e_domain_ha = float(e_vb - e_casscf)
    if -1.0e-9 < delta_e_domain_ha < 0.0:
        delta_e_domain_ha = 0.0

    delta_e_corr_mha = float(abs(delta_e_corr_ha) * HARTREE_TO_MHA)
    delta_e_corr_per_pair_mha = float(delta_e_corr_mha / n_pairs)
    delta_e_corr_per_pair_kcal = float(abs(delta_e_corr_ha) * HARTREE_TO_KCAL / n_pairs)

    # 5. Attribution (A): Nesbet eps_IJ + non-additivity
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
        ints, cas_state["Da"], cas_state["Db"], "engine_casscf", act_Z, act_xyz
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

    bound_ha = float(cross_check["bound_ha"])
    entry = {
        "block": "d",
        "system": spec["system"],
        "slab_system": slab_system,
        "stationary_point_status": spec["stationary_point_status"],
        "geometry_source": spec["geometry_source"],
        "basis": basis,
        "r_bohr": None,
        "r_label": slab_system,
        "n_active_atoms": len(active_atoms),
        "n_spectator_atoms": len(spectator_atoms),
        "geometry_bohr": [
            {"id": a.id, "element": a.element, "xyz": [float(c) for c in a.xyz], "active": True}
            for a in active_atoms
        ],
        "spectator_geometry_bohr": [
            {"id": s.id, "element": s.element, "xyz": [float(c) for c in s.xyz], "active": False}
            for s in spectator_atoms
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
        "e_deloc_masked_vb_ha": e_casscf,
        "e_hf_ha": e_hf,
        "phase18_reference_e_vb_ha": sp_ref_energy,
        "delta_e_corr_ha": delta_e_corr_ha,
        "delta_e_corr_mha": delta_e_corr_mha,
        "delta_e_corr_ev": float(abs(delta_e_corr_ha) * HARTREE_TO_EV),
        "delta_e_corr_per_pair_mha": delta_e_corr_per_pair_mha,
        "delta_e_corr_per_pair_kcal_mol": delta_e_corr_per_pair_kcal,
        "per_pair_below_1kcal": bool(delta_e_corr_per_pair_kcal < THRESHOLDS["small_kcal_mol"]),
        "delta_e_domain_ha": delta_e_domain_ha,
        "delta_e_domain_ev": float(delta_e_domain_ha * HARTREE_TO_EV),
        "seed_casci_energy": e_seed_casci,
        "orbital_relaxation_lowering_ha": float(e_seed_casci - e_vb),
        "vb_converged": bool(vb_res.success),
        "vb_grad_norm_proj": float(vb_res.grad_norm_proj),
        "engine_casscf_converged": bool(eng_res.success),
        "engine_casscf_grad_norm_proj": float(eng_res.grad_norm_proj),
        "reference": {
            "kind": "engine_casscf_delocalized_masked_vb",
            "cross_check_bound_ha": bound_ha,
            "uncertainty_bound_ha": bound_ha,
            "cross_check_systems": list(cross_check["systems"]),
            "cross_check_bases": list(cross_check["bases"]),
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


def _build_block_e_system(system: str):
    """Build planar (z=0) NIST CCCBDB equilibrium geometry & sigma/pi domain specs for Block (e)."""
    import math
    from phatpsy.schema import AtomConfig

    spec = BLOCK_E_SPECS[system]
    if system == "butadiene":
        r_d = float(spec["r_cc_double_bohr"])
        r_s = float(spec["r_cc_single_bohr"])
        r_ch = float(spec["r_ch_bohr"])
        ang_ccc = math.radians(float(spec["angle_ccc_deg"]))

        # C2 and C3 on x-axis symmetric about origin; C1 in upper-left, C4 = -C1
        c2 = np.array([-0.5 * r_s, 0.0, 0.0])
        c3 = np.array([+0.5 * r_s, 0.0, 0.0])
        u23 = np.array([1.0, 0.0, 0.0])
        u21 = np.array([math.cos(ang_ccc), math.sin(ang_ccc), 0.0])
        c1 = c2 + r_d * u21
        c4 = -c1

        # Terminal H1, H2 on C1 at +-120 deg from u12 = -u21
        u12 = -u21
        ang120 = math.radians(120.0)
        rot_p = np.array([[math.cos(ang120), -math.sin(ang120), 0.0],
                          [math.sin(ang120),  math.cos(ang120), 0.0],
                          [0.0, 0.0, 1.0]])
        rot_m = rot_p.T
        h1 = c1 + r_ch * (rot_p @ u12)
        h2 = c1 + r_ch * (rot_m @ u12)
        # Interior H3 on C2 bisecting exterior angle between u23 and u21
        bis = -(u23 + u21)
        bis = bis / np.linalg.norm(bis)
        h3 = c2 + r_ch * bis
        h4 = -h3
        h5 = -h1
        h6 = -h2

        atoms = [
            AtomConfig(id="C1", element="C", xyz=c1.tolist()),
            AtomConfig(id="C2", element="C", xyz=c2.tolist()),
            AtomConfig(id="C3", element="C", xyz=c3.tolist()),
            AtomConfig(id="C4", element="C", xyz=c4.tolist()),
            AtomConfig(id="H1", element="H", xyz=h1.tolist()),
            AtomConfig(id="H2", element="H", xyz=h2.tolist()),
            AtomConfig(id="H3", element="H", xyz=h3.tolist()),
            AtomConfig(id="H4", element="H", xyz=h4.tolist()),
            AtomConfig(id="H5", element="H", xyz=h5.tolist()),
            AtomConfig(id="H6", element="H", xyz=h6.tolist()),
        ]
        core_atoms = [["C1"], ["C2"], ["C3"], ["C4"]]
        sigma_bonds = [
            ["C1", "C2"], ["C2", "C3"], ["C3", "C4"],
            ["C1", "H1"], ["C1", "H2"], ["C2", "H3"],
            ["C3", "H4"], ["C4", "H5"], ["C4", "H6"],
        ]
        pi_bonds = [["C1", "C2"], ["C3", "C4"]]
        return atoms, core_atoms, sigma_bonds, pi_bonds

    if system == "benzene":
        r_cc = float(spec["r_cc_bohr"])
        r_ch = float(spec["r_ch_bohr"])
        atoms = []
        for k in range(6):
            th = math.radians(60.0 * k)
            atoms.append(AtomConfig(id=f"C{k + 1}", element="C", xyz=[r_cc * math.cos(th), r_cc * math.sin(th), 0.0]))
        for k in range(6):
            th = math.radians(60.0 * k)
            r_h = r_cc + r_ch
            atoms.append(AtomConfig(id=f"H{k + 1}", element="H", xyz=[r_h * math.cos(th), r_h * math.sin(th), 0.0]))
        core_atoms = [[f"C{k + 1}"] for k in range(6)]
        sigma_bonds = [
            ["C1", "C2"], ["C2", "C3"], ["C3", "C4"],
            ["C4", "C5"], ["C5", "C6"], ["C6", "C1"],
            ["C1", "H1"], ["C2", "H2"], ["C3", "H3"],
            ["C4", "H4"], ["C5", "H5"], ["C6", "H6"],
        ]
        # Kekule-1: C1=C2, C3=C4, C5=C6
        pi_bonds = [["C1", "C2"], ["C3", "C4"], ["C5", "C6"]]
        return atoms, core_atoms, sigma_bonds, pi_bonds

    raise ValueError(f"Unknown Block (e) system {system!r}.")


def _solve_subspace_lowest(F: np.ndarray, S: np.ndarray, idx: np.ndarray, n_take: int, project_out: Optional[np.ndarray] = None) -> List[np.ndarray]:
    """Return ``n_take`` lowest-energy generalized eigenvectors of (F, S) in AO subset ``idx``."""
    n = S.shape[0]
    S_sub = 0.5 * (S[np.ix_(idx, idx)] + S[np.ix_(idx, idx)].T)
    F_sub = 0.5 * (F[np.ix_(idx, idx)] + F[np.ix_(idx, idx)].T)
    w, v = np.linalg.eigh(S_sub)
    keep = w > 1.0e-10
    X = v[:, keep] * (w[keep] ** -0.5)[None, :]

    if project_out is not None and project_out.shape[1] > 0:
        # Project out previously selected vectors (e.g. 1s cores) in S-metric within subspace
        P_sub = S[np.ix_(idx, np.arange(n))] @ project_out
        M = X.T @ P_sub
        U, sv, _ = np.linalg.svd(M, full_matrices=True)
        n_proj = int(np.sum(sv > 1.0e-6))
        X = X @ U[:, n_proj:]

    _, c = np.linalg.eigh(X.T @ F_sub @ X)
    vecs = X @ c[:, :n_take]
    out: List[np.ndarray] = []
    for k in range(n_take):
        full = np.zeros(n, dtype=float)
        full[idx] = vecs[:, k]
        out.append(full)
    return out


def measure_block_e_entry(
    system: str,
    basis: str,
    *,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
    return_vb_orbs: bool = False,
) -> Any:
    """Measure one Block (e) conjugated-pi entry (butadiene or benzene) vs PySCF CASSCF oracle."""
    from pyscf import mcscf

    pin_single_thread_env()
    spec = BLOCK_E_SPECS[system]
    active_atoms, core_atoms, sigma_bonds, pi_bonds = _build_block_e_system(system)
    act_Z = [float(_atomic_num(a)) for a in active_atoms]
    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
    ints = build_sto6g_integrals(active_atoms, basis)

    nao = int(ints.nao)
    all_ao = np.arange(nao, dtype=int)
    atom_of = np.asarray(ints.atom_of, dtype=int)
    id_to_ia = {a.id: ia for ia, a in enumerate(active_atoms)}
    is_pi_ao = np.array(
        [((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis],
        dtype=bool,
    )

    n_i = len(core_atoms) + len(sigma_bonds)
    n_a = 2 * len(pi_bonds)
    n_pairs = len(pi_bonds)
    nelec_act = (n_pairs, n_pairs)
    pair_of_orb = [i // 2 for i in range(n_a)]
    pair_labels = list(spec["pair_labels"])
    roles = ["inactive"] * n_i + ["active"] * n_a

    # 1. RHF baseline & Fock matrix for symmetry-pure sigma/pi seeding
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")
    e_hf = float(mf.e_tot)
    F_hf = np.asarray(mf.get_fock(), dtype=float)

    m_vb: List[np.ndarray] = []
    x0_seed: List[np.ndarray] = []
    core_vecs_by_id: Dict[str, np.ndarray] = {}

    # 1c carbon cores (sigma subspace)
    for grp in core_atoms:
        aid = grp[0]
        ia = id_to_ia[aid]
        idx_sig = np.where((atom_of == ia) & (~is_pi_ao))[0]
        v = _solve_subspace_lowest(F_hf, ints.S, idx_sig, 1)[0]
        m_vb.append(idx_sig)
        x0_seed.append(v)
        core_vecs_by_id[aid] = v

    # 2c sigma bonds (sigma subspace, orthogonalized to 1s cores on bonded atoms)
    for grp in sigma_bonds:
        ias = [id_to_ia[aid] for aid in grp]
        idx_sig = np.where(np.isin(atom_of, ias) & (~is_pi_ao))[0]
        cores = [core_vecs_by_id[aid] for aid in grp if aid in core_vecs_by_id]
        P_core = np.column_stack(cores) if cores else None
        v = _solve_subspace_lowest(F_hf, ints.S, idx_sig, 1, project_out=P_core)[0]
        m_vb.append(idx_sig)
        x0_seed.append(v)

    # 2c pi active pairs (pi subspace: pi bonding + pi* antibonding on each Kekule double bond)
    for grp in pi_bonds:
        ias = [id_to_ia[aid] for aid in grp]
        idx_pi = np.where(np.isin(atom_of, ias) & is_pi_ao)[0]
        vecs_pi = _solve_subspace_lowest(F_hf, ints.S, idx_pi, 2)
        for v in vecs_pi:
            m_vb.append(idx_pi.copy())
            x0_seed.append(v)

    m_deloc = [all_ao.copy() for _ in range(len(roles))]

    # 2. VB side: MaskedVB with bond-local pi + localized sigma domains
    vb_model = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_res = vb_model.optimize(vb_model.pack(x0_seed), maxiter=maxiter, gtol=gtol)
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
        )
    e_seed_casci = float(vb_res.seed_energy)
    e_vb = float(vb_res.fun)
    vb_orbs = vb_model.orbitals(vb_res.x)
    Xi_vb, Xa_vb = vb_model.spaces(vb_orbs)
    Ci_vb, Ca_vb = _orthonormalize_spaces(Xi_vb, Xa_vb, ints.S)
    vb_state = solve_active_rdm12(ints, Ci_vb, Ca_vb, nelec_act)

    # 3. Delocalized MaskedVB + independent PySCF mcscf.CASSCF oracle (pi active space)
    deloc_model = MaskedVB(ints, roles, m_deloc, nelec_act)
    deloc_res = deloc_model.optimize(deloc_model.pack(vb_orbs), maxiter=maxiter, gtol=gtol)
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_res.x))

    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.max_cycle_macro = 200
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    e_casscf = float(mc.e_tot)

    if deloc_res.fun - e_casscf > ORACLE_TOL_HA:
        mo_c = np.asarray(mc.mo_coeff, dtype=float)
        orbs_from_mc = [mo_c[:, i] for i in range(n_i + n_a)]
        deloc_res2 = deloc_model.optimize(deloc_model.pack(orbs_from_mc), maxiter=maxiter, gtol=gtol)
        if deloc_res2.fun < deloc_res.fun:
            deloc_res = deloc_res2
    elif e_casscf - deloc_res.fun > ORACLE_TOL_HA:
        with contextlib.redirect_stdout(io.StringIO()):
            mc2 = mcscf.CASSCF(mf, n_a, nelec_act)
            mc2.verbose = 0
            mc2.conv_tol = 1.0e-11
            mc2.conv_tol_grad = 1.0e-8
            mc2.max_cycle_macro = 250
            mc2.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
        if float(mc2.e_tot) < e_casscf:
            mc = mc2
            e_casscf = float(mc.e_tot)

    oracle_parity_ha = abs(float(deloc_res.fun) - e_casscf)
    assert oracle_parity_ha <= ORACLE_TOL_HA, (
        f"Oracle parity violated for {system} {basis}: "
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
    delta_e_corr_mha = float(abs(delta_e_corr_ha) * HARTREE_TO_MHA)

    # 5. Attribution (A): Nesbet eps_IJ + non-additivity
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
        "block": "e",
        "system": spec["system"],
        "formula": spec["formula"],
        "point_group": spec["point_group"],
        "geometry_source": spec["geometry_source"],
        "kekule_structure": spec["kekule_structure"],
        "basis": basis,
        "r_bohr": None,
        "r_label": "eq",
        "geometry_bohr": [
            {"id": a.id, "element": a.element, "xyz": [float(c) for c in a.xyz]}
            for a in active_atoms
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
        "delta_e_corr_mha": delta_e_corr_mha,
        "delta_e_corr_ev": float(abs(delta_e_corr_ha) * HARTREE_TO_EV),
        "delta_e_corr_per_pair_mha": float(delta_e_corr_mha / n_pairs),
        "delta_e_corr_per_pair_kcal_mol": float(abs(delta_e_corr_ha) * HARTREE_TO_KCAL / n_pairs),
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
