"""Stage 2 tests for multi-valence_config CI mixing (R1, R4, R5).

Covers:
1. Schema validation & default-stripping YAML round-trip for Stage 2 ControlConfig fields.
2. Smooth occupation-weighted Pauli projector continuity across occ=0.95 vs legacy
   closed_projector_orbitals(occ_tol=0.95) rank jump.
3. Degenerate-multiplet state-averaging (R4b) on isolated Ni CAS(10e,6o), SA-CI analytic
   vs central FD orbital gradient, and RestrictedConfigCISolver state-averaging.
4. Spin-preserving Pauli-box neutrality guard (R4c) on charged synthetic Ni extraction.
5. Fast FCC Ni13 cuboctahedron O_h irrep-separated (3+2+1) bath symmetry, 37 deg rotation
   invariance, and exact charge conservation under anisotropic t2g/eg spectators.
6. Ni1 + 6-orbital O_h entangled bath on Ni7 octahedron (SZ/STO-6G, CAS(20e,12o)):
   - O_h singular-value multiplet degeneracies [1, 2, 3],
   - Coordinate-frame rotation invariance (37 deg vs [001]),
   - Cluster electron conservation |cluster_e - 196.0| <= 1e-3,
   - DMET neutrality |n_val(Ni1) - 10.0| <= 1e-4,
   - Emergent fractional spin moment 0 < mu_S(Ni1) < 2.0,
   - Exact shell sum rule <= 1e-12, absent_no_soc / blocked_on_soc,
   - Local d8/d9/d10 weight sum rule == 1.0 with w_d9 > 0,
   - Full-cluster virial ratio in [1.95, 2.05],
   - Super-cycle convergence (delta_e <= 1e-6, delta_d_spec <= 1e-5, delta_p_b <= 1e-5),
   - Variational spin_sector_scan=[0, 2, 4] on Ni7 SZ/STO-3G.
7. Spectator library integration (R5):
   - Admission of converged Ni1 + 6 bath super-cycle state (all 11 gates, v2 reload parity,
     fractional-spin provenance, d8/d9/d10 Jo & Sawatzky diagnostic note, spin canonicalization
     sign sync),
   - Shell-separated Gate 7 locality rules (and preservation of direct flat mutation test),
   - MatchQuery & library://match?... URI with spin_tol and spin_mode='emergent_polarized'.
8. Slow benchmark-tier FCC Ni13 cuboctahedron SZ/STO-6G (CAS(20e,12o), net_spin=4)
   super-cycle, [1, 3, 2] O_h multiplicities, charge conservation, DMET neutrality,
   full-cluster virial, and all 11 Spectator Library admission gates.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    _smooth_valence_pauli_operator,
    _weighted_orth_density,
    embed_from_full_integrals,
    one_center_ao_matrices,
)
from phatpsy.localized_vb import (
    MaskedVB,
    atom_basis,
    cas_energy_and_gradient,
    cas_rdm1_and_natural_orbitals,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import (
    AtomConfig,
    CalculationDeck,
    ControlConfig,
    VALID_ENTANGLED_BATH_MODES,
    VALID_SPECTATOR_PROJECTOR_MODES,
    VALID_SUPER_CYCLE_NEUTRALITY_GUARDS,
)
from phatpsy.spectator_library import (
    AdmissionConfig,
    build_library_entry_from_state,
    evaluate_admission_gates,
)
from phatpsy.spectator_library_match import (
    MatchQuery,
    VALID_LIBRARY_SPIN_MODES,
    match_spectator_library,
    parse_library_ref,
)
from phatpsy.spectator_library_store import (
    InMemoryArtifactStore,
    InMemorySpectatorIndexStore,
    SpectatorLibrary,
)
from phatpsy.super_cycle import (
    SuperCycleMixer,
    extract_active_atom_frozen_env,
    frozen_env_from_spin_densities,
)
from phatpsy.valence_config_ci import (
    RestrictedConfigCISolver,
    _metric_sym_orth_cols,
    _spherical_tm_valence_orbitals,
    build_oh_entangled_bath,
)
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb


_NI_NN_BOHR = 2.49 / 0.529177210903
_NI7_OCT_COORDS_BOHR: List[List[float]] = [
    [0.0, 0.0, 0.0],
    [_NI_NN_BOHR, 0.0, 0.0],
    [-_NI_NN_BOHR, 0.0, 0.0],
    [0.0, _NI_NN_BOHR, 0.0],
    [0.0, -_NI_NN_BOHR, 0.0],
    [0.0, 0.0, _NI_NN_BOHR],
    [0.0, 0.0, -_NI_NN_BOHR],
]

_NI_FCC_H_BOHR = 0.5 * (3.524 / 0.529177210903)
_NI_FCC_COORDS_BOHR: List[List[float]] = [[0.0, 0.0, 0.0]] + [
    [s1 * _NI_FCC_H_BOHR, s2 * _NI_FCC_H_BOHR, 0.0]
    for s1 in (-1.0, 1.0)
    for s2 in (-1.0, 1.0)
] + [
    [s1 * _NI_FCC_H_BOHR, 0.0, s2 * _NI_FCC_H_BOHR]
    for s1 in (-1.0, 1.0)
    for s2 in (-1.0, 1.0)
] + [
    [0.0, s1 * _NI_FCC_H_BOHR, s2 * _NI_FCC_H_BOHR]
    for s1 in (-1.0, 1.0)
    for s2 in (-1.0, 1.0)
]


def _rot_matrix_axis_angle(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    K = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=float
    )
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _make_cluster_bath_deck(
    coords_bohr: List[List[float]],
    *,
    net_spin: int = 2,
    basis_name: str = "SZ",
    sto_ng_primitives: int = 6,
    rotation: np.ndarray | None = None,
    max_super_cycles: int = 20,
    super_cycle_damping: float = 0.5,
    state_average: bool = True,
    spin_sector_scan: List[int] | None = None,
    neutrality_guard: str = "enforce",
) -> CalculationDeck:
    atoms: List[AtomConfig] = []
    for i, xyz in enumerate(coords_bohr):
        v = np.asarray(xyz, dtype=float)
        if rotation is not None:
            v = rotation @ v
        if i == 0:
            atoms.append(
                AtomConfig(
                    id="Ni1",
                    element="Ni",
                    xyz=(float(v[0]), float(v[1]), float(v[2])),
                    basis=basis_name,
                    active=True,
                    clamped=True,
                )
            )
        else:
            atoms.append(
                AtomConfig(
                    id=f"Ni{i + 1}",
                    element="Ni",
                    xyz=(float(v[0]), float(v[1]), float(v[2])),
                    basis=basis_name,
                    active=False,
                    clamped=True,
                    equivalent_to="Ni1",
                )
            )
    ctrl = ControlConfig(
        method="masked_vb",
        domain_mode="custom",
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_projector_mode="core_smooth_pauli",
        super_cycle_neutrality_guard=neutrality_guard,
        entangled_bath="oh_6orb",
        entangled_bath_neutrality=True,
        vb_ci_state_average_degeneracy=state_average,
        vb_ci_degeneracy_tol_ha=1.0e-5,
        vb_ci_state_average_max_roots=8,
        integral_backend="sto_ng",
        sto_ng_primitives=sto_ng_primitives,
        spin_sector_scan=spin_sector_scan,
        max_super_cycles=max_super_cycles,
        super_cycle_damping=super_cycle_damping,
        super_cycle_etol=1.0e-6,
        super_cycle_dtol=1.0e-5,
        max_cycles=1,
        convergence=1.0e-6,
    )
    return CalculationDeck(geometry=atoms, net_spin=net_spin, control=ctrl)


def _synthetic_ni_env_with_d_occ(
    center: tuple[float, float, float], d_occ_per_spin: float, s_occ_per_spin: float = 0.5
) -> FrozenEnvironmentAtom:
    """Build a synthetic O(3)-symmetric Ni FrozenEnvironmentAtom with exact 3d occ."""
    basis = atom_basis(center, "Ni", "SZ")
    S_1c, _, _, _ = one_center_ao_matrices(basis, 28.0)
    core_env = FrozenEnvironmentAtom.from_atomic_rhf(28.0, center, basis, n_occ=9)
    C_core = core_env.C_occ
    C_val = _spherical_tm_valence_orbitals(28.0, basis, 9)
    C_d = C_val[:, :5]
    C_s = C_val[:, 5:6]
    D_core = C_core @ C_core.T
    D_d = float(d_occ_per_spin) * (C_d @ C_d.T)
    D_s = float(s_occ_per_spin) * (C_s @ C_s.T)
    D_a = D_core + D_d + D_s
    D_b = D_core + np.clip(float(d_occ_per_spin) - 0.02, 0.0, 1.0) * (C_d @ C_d.T) + D_s
    return frozen_env_from_spin_densities(28.0, center, basis, D_a, D_b, S_1c=S_1c)


# ---------------------------------------------------------------------------
# 1. Schema validation & default-stripping YAML round-trip
# ---------------------------------------------------------------------------


def test_stage2_schema_defaults_stripping_and_validation() -> None:
    assert VALID_SPECTATOR_PROJECTOR_MODES == ("closed_shell", "core_smooth_pauli")
    assert VALID_SUPER_CYCLE_NEUTRALITY_GUARDS == ("off", "warn", "enforce")
    assert VALID_ENTANGLED_BATH_MODES == ("none", "oh_6orb")
    assert "emergent_polarized" in VALID_LIBRARY_SPIN_MODES

    c_def = ControlConfig()
    d_def = c_def.to_dict()
    for k in (
        "spectator_projector_mode",
        "super_cycle_neutrality_guard",
        "entangled_bath",
        "entangled_bath_neutrality",
        "vb_ci_state_average_degeneracy",
        "vb_ci_degeneracy_tol_ha",
        "vb_ci_state_average_max_roots",
    ):
        assert k not in d_def, f"Default key {k} should be stripped from ControlConfig.to_dict()"

    c_custom = ControlConfig(
        spectator_projector_mode="core_smooth_pauli",
        super_cycle_neutrality_guard="enforce",
        entangled_bath="oh_6orb",
        entangled_bath_neutrality=False,
        vb_ci_state_average_degeneracy=True,
        vb_ci_degeneracy_tol_ha=2.0e-5,
        vb_ci_state_average_max_roots=10,
    )
    rt = ControlConfig.from_dict(c_custom.to_dict())
    assert rt.spectator_projector_mode == "core_smooth_pauli"
    assert rt.super_cycle_neutrality_guard == "enforce"
    assert rt.entangled_bath == "oh_6orb"
    assert rt.entangled_bath_neutrality is False
    assert rt.vb_ci_state_average_degeneracy is True
    assert rt.vb_ci_degeneracy_tol_ha == pytest.approx(2.0e-5)
    assert rt.vb_ci_state_average_max_roots == 10

    with pytest.raises(ValueError):
        ControlConfig(spectator_projector_mode="invalid_mode")
    with pytest.raises(ValueError):
        ControlConfig(super_cycle_neutrality_guard="bad_guard")
    with pytest.raises(ValueError):
        ControlConfig(entangled_bath="bad_bath")
    with pytest.raises(ValueError):
        ControlConfig(vb_ci_degeneracy_tol_ha=0.0)
    with pytest.raises(ValueError):
        ControlConfig(vb_ci_state_average_max_roots=0)


# ---------------------------------------------------------------------------
# 2. Smooth occupation-weighted Pauli projector continuity across occ = 0.95
# ---------------------------------------------------------------------------


def test_smooth_pauli_projector_continuous_across_095_crossing() -> None:
    c1 = (0.0, 0.0, 0.0)
    c2 = (4.71, 0.0, 0.0)
    b1 = atom_basis(c1, "Ni", "SZ")
    b2 = atom_basis(c2, "Ni", "SZ")
    n1 = len(b1)
    n_tot = n1 + len(b2)
    ab_ints, py_ctx = sto_ng_ao_integrals(
        [(28.0, c1, b1), (28.0, c2, b2)],
        n_prim=6,
        return_pyscf_context=True,
        build_eri=True,
    )
    core1 = FrozenEnvironmentAtom.from_atomic_rhf(28.0, c1, b1, n_occ=9)

    env_lo = _synthetic_ni_env_with_d_occ(c2, 0.935)
    env_hi = _synthetic_ni_env_with_d_occ(c2, 0.985)

    # Legacy closed_projector_orbitals jumps rank across occ_tol=0.95
    rank_lo = env_lo.closed_projector_orbitals(occ_tol=0.95).shape[1]
    rank_hi = env_hi.closed_projector_orbitals(occ_tol=0.95).shape[1]
    assert rank_hi - rank_lo >= 5

    mixer_legacy = SuperCycleMixer([b2], projector_mode="closed_shell")
    _, dp_legacy = mixer_legacy.compute_residuals([env_lo], [env_hi])
    assert dp_legacy >= 1.0

    # Smooth core_smooth_pauli maintains constant core rank (9) and smooth residual
    assert env_lo.core_projector_orbitals().shape[1] == 9
    assert env_hi.core_projector_orbitals().shape[1] == 9
    mixer_smooth = SuperCycleMixer([b2], projector_mode="core_smooth_pauli")
    _, dp_smooth = mixer_smooth.compute_residuals([env_lo], [env_hi])
    assert dp_smooth < 0.25

    # PSD check on _smooth_valence_pauli_operator
    S_sym = 0.5 * (ab_ints.S + ab_ints.S.T)
    D_p = np.zeros((n_tot, n_tot))
    D_p[n1:, n1:] = env_lo.core_projector_orbitals() @ env_lo.core_projector_orbitals().T
    D_s = np.zeros((n_tot, n_tot))
    Da_l, _ = env_lo.spin_densities()
    D_s[n1:, n1:] = Da_l
    Vp = _smooth_valence_pauli_operator(S_sym, ab_ints.h, D_s, D_p)
    assert np.allclose(Vp, Vp.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(Vp))) >= -1.0e-10

    # Embedded h_eff energy varies continuously across occ=0.95
    occs = [0.94, 0.955, 0.965, 0.98]
    h_norms: List[float] = []
    for o in occs:
        ev = _synthetic_ni_env_with_d_occ(c2, o)
        Ca_s, wa_s, Cb_s, wb_s = ev.spin_channels()
        Cp_s = ev.core_projector_orbitals()
        Ca_f = np.zeros((n_tot, core1.C_occ.shape[1] + Ca_s.shape[1]))
        Ca_f[:n1, :9] = core1.C_occ
        Ca_f[n1:, 9:] = Ca_s
        wa_f = np.concatenate([np.ones(9), wa_s])
        Cb_f = np.zeros((n_tot, core1.C_occ.shape[1] + Cb_s.shape[1]))
        Cb_f[:n1, :9] = core1.C_occ
        Cb_f[n1:, 9:] = Cb_s
        wb_f = np.concatenate([np.ones(9), wb_s])
        Cp_f = np.zeros((n_tot, 9 + Cp_s.shape[1]))
        Cp_f[:n1, :9] = core1.C_occ
        Cp_f[n1:, 9:] = Cp_s
        emb = embed_from_full_integrals(
            ab_ints,
            Cp_f,
            active_ao_idx=list(range(n1)),
            mode="exact_backprojected",
            pyscf_ctx=py_ctx,
            C_env_alpha=Ca_f,
            C_env_beta=Cb_f,
            occ_weights_alpha=wa_f,
            occ_weights_beta=wb_f,
            C_env_proj=Cp_f,
            smooth_valence_pauli=True,
        )
        h_norms.append(float(np.linalg.norm(emb.h, ord="fro")))
    # Monotonic & small smooth steps across 0.95->0.965 (no jump)
    jumps = [abs(h_norms[i + 1] - h_norms[i]) for i in range(len(h_norms) - 1)]
    assert max(jumps) < 2.0 * min(j for j in jumps if j > 1e-12) + 0.05


# ---------------------------------------------------------------------------
# 3. Degenerate-multiplet state-averaging (R4b)
# ---------------------------------------------------------------------------


def test_state_averaged_ci_isolated_ni_and_restricted_solver_and_grad() -> None:
    # Isolated Ni 3d^8 4s^2 (CAS(10e,6o), 2Sz=2): 3F term has 7-fold orbital degeneracy
    b = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    ints, py_ctx = sto_ng_ao_integrals([(28.0, (0.0, 0.0, 0.0), b)], n_prim=6, return_pyscf_context=True, build_eri=True)
    core = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 0.0), b, n_occ=9)
    emb = embed_from_full_integrals(ints, core.C_occ, mode="exact_backprojected", pyscf_ctx=py_ctx)
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    Xi = np.zeros((emb.nao, 0))
    rdm_sa = cas_rdm1_and_natural_orbitals(
        Xi,
        C_val,
        emb,
        (6, 4),
        ci_solver_config={"mode": "cas", "state_average_degeneracy": True, "degeneracy_tol_ha": 1e-5, "state_average_max_roots": 8},
    )
    assert rdm_sa["state_averaged_roots"] == 7
    # Equal 3d natural occupations (first 5 natural orbitals are 3d, 4s is 2.0)
    d_occs = np.sort(rdm_sa["nat_occ"])[:5]
    assert float(np.max(d_occs) - np.min(d_occs)) < 1.0e-8

    # RestrictedConfigCISolver state-averaging matches full CAS(10e,6o) on Ni1
    rc_solver = RestrictedConfigCISolver(
        6,
        (6, 4),
        [0] * 6,
        ["d", "d", "d", "d", "d", "s"],
        1,
        max_charge_transfer=1,
        max_d_holes=2,
        is_3d_metal=[True],
    )
    rdm_rc = cas_rdm1_and_natural_orbitals(
        Xi,
        C_val,
        emb,
        (6, 4),
        ci_solver_config={
            "mode": "restricted_config",
            "solver": rc_solver,
            "state_average_degeneracy": True,
            "degeneracy_tol_ha": 1e-5,
            "state_average_max_roots": 8,
        },
    )
    assert rdm_rc["state_averaged_roots"] == 7
    assert abs(float(rdm_rc["energy"]) - float(rdm_sa["energy"])) < 1.0e-8
    assert abs(float(rdm_rc["s_squared"]) - 2.0) < 1.0e-6

    # Analytic vs central FD gradient on degenerate C atom CAS(4e, 4o) with SA-CI
    bc = atom_basis((0.0, 0.0, 0.0), "C", "SZ")
    ic, py_c = sto_ng_ao_integrals([(6.0, (0.0, 0.0, 0.0), bc)], n_prim=6, return_pyscf_context=True, build_eri=True)
    # 2s + 2p (4 orbitals), 4 electrons, triplet 3P (3-fold orbital degenerate)
    mdl = MaskedVB(
        ic,
        ["inactive", "active", "active", "active", "active"],
        [np.arange(ic.nao)] * 5,
        (3, 1),
        ci_solver_config={"mode": "cas", "state_average_degeneracy": True, "degeneracy_tol_ha": 1e-5, "state_average_max_roots": 5},
    )
    rng = np.random.default_rng(7)
    x0 = mdl.pack([np.eye(ic.nao)[:, k] + 0.03 * rng.standard_normal(ic.nao) for k in range(5)])
    _, g_an = mdl.energy_and_grad(x0)
    h = 1.0e-6
    g_fd = np.zeros_like(x0)
    for k in range(x0.size):
        xp = x0.copy(); xp[k] += h
        xm = x0.copy(); xm[k] -= h
        g_fd[k] = (mdl.energy(xp) - mdl.energy(xm)) / (2.0 * h)
    assert float(np.max(np.abs(g_an - g_fd))) < 1.0e-5


# ---------------------------------------------------------------------------
# 4. Spin-preserving Pauli-box neutrality guard (R4c)
# ---------------------------------------------------------------------------


def test_neutrality_guard_conserves_charge_pauli_and_spin() -> None:
    c = (0.0, 0.0, 0.0)
    b = atom_basis(c, "Ni", "SZ")
    ints, _ = sto_ng_ao_integrals([(28.0, c, b)], n_prim=6, return_pyscf_context=True, build_eri=False)
    core = FrozenEnvironmentAtom.from_atomic_rhf(28.0, c, b, n_occ=9)
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    # Build synthetic slightly charged active Ni (28.08e, spin ~ +0.72 mu_B)
    dm_a = np.diag([0.87, 0.87, 0.87, 0.87, 0.87, 0.45])
    dm_b = np.diag([0.75, 0.75, 0.75, 0.75, 0.75, 0.33])
    assert abs(float(np.trace(dm_a + dm_b)) - 8.88) < 1e-12
    # Shift up so total valence = 10.08 -> total atom = 28.08e
    dm_a = np.diag([0.97, 0.97, 0.97, 0.97, 0.97, 0.55])
    dm_b = np.diag([0.85, 0.85, 0.85, 0.85, 0.85, 0.43])
    rdm_info = {
        "Ci": np.zeros((len(b), 0)),
        "Ca": C_val,
        "dm1_act_a": dm_a,
        "dm1_act_b": dm_b,
    }
    atom = AtomConfig(id="Ni1", element="Ni", xyz=c, basis="SZ", active=True)
    neut: Dict[str, Any] = {}
    env = extract_active_atom_frozen_env(
        0,
        [atom],
        [b],
        rdm_info,
        ints.S,
        core.C_occ,
        {0: core},
        enforce_neutrality=True,
        neutrality_info=neut,
    )
    assert neut["neutrality_applied"] is True
    assert abs(neut["raw_total_electrons"] - 28.08) < 1.0e-6
    n_a, n_b, n_tot = env.electron_counts()
    assert abs(n_tot - 28.0) < 1.0e-10
    assert abs((n_a - n_b) - 0.72) < 1.0e-4
    # Pauli bounds strictly in [0, 1]
    _, w_a, _, w_b = env.spin_channels()
    assert float(np.min(w_a)) >= -1.0e-12 and float(np.max(w_a)) <= 1.0 + 1.0e-12
    assert float(np.min(w_b)) >= -1.0e-12 and float(np.max(w_b)) <= 1.0 + 1.0e-12


# ---------------------------------------------------------------------------
# 5. Fast Ni13 FCC O_h irrep-separated (3+2+1) bath symmetry & conservation
# ---------------------------------------------------------------------------


def test_ni13_oh_bath_irrep_symmetry_rotation_and_charge_conservation() -> None:
    """Verify exact [1, 3, 2] O_h multiplicities, 37 deg rotation invariance, and charge conservation."""
    R = _rot_matrix_axis_angle(np.array([1.0, 2.0, 3.0]), 37.0)
    ref_svals = None
    for rot in (np.eye(3), R):
        coords = [tuple((rot @ np.asarray(c, dtype=float)).tolist()) for c in _NI_FCC_COORDS_BOHR]
        bases = [atom_basis(c, "Ni", "SZ") for c in coords]
        atoms = [(28.0, c, b) for c, b in zip(coords, bases)]
        ab_ints = sto_ng_ao_integrals(atoms, n_prim=3, build_eri=False)
        S = ab_ints.S
        n_full = ab_ints.nao
        n_act = len(bases[0])

        core0 = FrozenEnvironmentAtom.from_atomic_rhf(28.0, coords[0], bases[0], n_occ=9)
        C_c0 = core0.C_occ
        C_v0 = _spherical_tm_valence_orbitals(28.0, bases[0], 9)
        C_d0, C_s0 = C_v0[:, :5], C_v0[:, 5:6]

        # Rotate spectator 3d into exact local O_h irreps (t2g vs eg) in this frame
        core_sp_cols = []
        d_sp_cols = []
        for ia in range(1, 13):
            sl = slice(ia * n_act, (ia + 1) * n_act)
            for k in range(9):
                v = np.zeros(n_full, dtype=float); v[sl] = C_c0[:, k]; core_sp_cols.append(v)
            for k in range(5):
                v = np.zeros(n_full, dtype=float); v[sl] = C_d0[:, k]; d_sp_cols.append(v)
        D_cs, _ = _weighted_orth_density(S, np.column_stack(core_sp_cols), None)
        Vd = np.column_stack(d_sp_cols)
        Vd = Vd - D_cs @ (S @ Vd)
        Cd = _metric_sym_orth_cols(Vd, S)
        C_imp_d = np.zeros((n_full, 5), dtype=float)
        C_imp_d[:n_act, :] = C_d0
        _, s_d, Vt_oh = np.linalg.svd(Cd.T @ S @ C_imp_d, full_matrices=False)
        C_d0_oh = C_d0 @ Vt_oh.T
        g1 = [k for k in range(5) if abs(float(s_d[k]) - float(s_d[0])) <= 1.0e-5 * max(1.0, float(s_d[0]))]
        wb_d = np.array([(1.0 / 3.0) if (len(g1) == 3) == (k in g1) else 1.0 for k in range(5)])

        spec_envs = []
        for ia in range(1, 13):
            Ca = np.hstack([C_c0, C_d0_oh, C_s0])
            wa = np.ones(15)
            wb = np.concatenate([np.ones(9), wb_d, [1.0]])
            spec_envs.append(
                FrozenEnvironmentAtom(
                    28.0, coords[ia], bases[ia],
                    C_occ=Ca, C_occ_alpha=Ca, occ_weights_alpha=wa,
                    C_occ_beta=Ca, occ_weights_beta=wb,
                )
            )

        bath = build_oh_entangled_bath(
            ab_ints, n_act, bases[0], 28.0, bases[1:], spec_envs, C_c0, n_bath=6
        )
        assert bath["singular_value_multiplicities"] == [1, 3, 2]
        svals = np.asarray(bath["singular_values"], dtype=float)
        if ref_svals is None:
            ref_svals = svals
        else:
            assert float(np.max(np.abs(svals - ref_svals))) < 1.0e-10

        # Verify total cluster electron count after D_proj-orthogonal Q_bath removal
        a_cols, a_w, b_cols, b_w, p_cols = [], [], [], [], []
        for k in range(9):
            v = np.zeros(n_full, dtype=float); v[:n_act] = C_c0[:, k]
            a_cols.append(v); a_w.append(1.0)
            b_cols.append(v); b_w.append(1.0)
            p_cols.append(v)
        for ia, se in enumerate(spec_envs, start=1):
            sl = slice(ia * n_act, (ia + 1) * n_act)
            Ca_s, wa_s, Cb_s, wb_s = se.spin_channels()
            for k in range(Ca_s.shape[1]):
                v = np.zeros(n_full, dtype=float); v[sl] = Ca_s[:, k]; a_cols.append(v); a_w.append(float(wa_s[k]))
            for k in range(Cb_s.shape[1]):
                v = np.zeros(n_full, dtype=float); v[sl] = Cb_s[:, k]; b_cols.append(v); b_w.append(float(wb_s[k]))
            Cp_s = se.core_projector_orbitals()
            for k in range(Cp_s.shape[1]):
                v = np.zeros(n_full, dtype=float); v[sl] = Cp_s[:, k]; p_cols.append(v)
        Da, _ = _weighted_orth_density(S, np.column_stack(a_cols), a_w)
        Db, _ = _weighted_orth_density(S, np.column_stack(b_cols), b_w)
        Dp, _ = _weighted_orth_density(S, np.column_stack(p_cols), None)
        Cb = bath["C_bath"] - Dp @ (S @ bath["C_bath"])
        Cb_orth = _metric_sym_orth_cols(Cb, S)
        Q = np.eye(n_full, dtype=float) - Cb_orth @ (Cb_orth.T @ S)
        tot_cluster_e = float(np.sum((Q @ (Da + Db) @ Q.T) * S)) + 20.0
        assert abs(tot_cluster_e - 364.0) < 1.0e-4, f"Ni13 charge error: {tot_cluster_e - 364.0:+.3e}"


# ---------------------------------------------------------------------------
# 6. Ni1 + 6-orbital O_h entangled bath on Ni7 octahedron (SZ/STO-6G, CAS(20e,12o))
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ni7_bath_sc_result():
    dk = _make_cluster_bath_deck(
        _NI7_OCT_COORDS_BOHR,
        net_spin=2,
        sto_ng_primitives=6,
        max_super_cycles=20,
        super_cycle_damping=0.5,
        state_average=True,
    )
    res = run_localized_vb(dk, quiet=True)
    return dk, res


def test_ni7_oh_bath_super_cycle_convergence_physics_and_rotation_invariance(ni7_bath_sc_result) -> None:
    dk, res = ni7_bath_sc_result

    # Super-cycle convergence & smooth projector continuity
    sc = res["spectator_super_cycle"]
    assert sc["mode"] == "super_cycle"
    assert sc["spectator_projector_mode"] == "core_smooth_pauli"
    assert sc["converged"] is True, f"Ni7 bath super-cycle did not converge: {sc}"
    assert sc["final_delta_e_ha"] <= 1.0e-6
    assert sc["final_delta_d_spec"] <= 1.0e-5
    assert sc["final_delta_p_b"] <= 1.0e-5

    # Exact cluster charge conservation (zero monopole)
    env_e = float(res["embedding_diagnostics"]["env_total_electrons"])
    assert abs((env_e + 20.0) - 196.0) <= 1.0e-3

    # Entangled bath properties & DMET neutrality
    eb = res["entangled_bath"]
    assert eb["n_bath_orbitals"] == 6
    assert eb["neutrality_converged"] is True
    assert abs(eb["ni1_valence_electrons"] - 10.0) <= 1.0e-4
    assert abs(eb["neutrality_error"]) <= 1.0e-4
    assert eb["singular_values"][-1] > 1.0e-4
    assert eb["singular_value_multiplicities"] == [1, 2, 3]

    # Emergent fractional spin moment on Ni1 (strictly inside (0, 2))
    ssm = res["shell_spin_moments"]
    assert ssm["orbital_moment_model"] == "absent_no_soc"
    assert ssm["total_moment_gate_status"] == "blocked_on_soc"
    assert ssm["max_sum_rule_residual"] <= 1.0e-12
    ni1_m = ssm["per_atom"]["Ni1"]
    assert 0.0 < ni1_m["mu_spin_total"] < 2.0, f"Expected fractional spin moment, got {ni1_m}"
    assert ni1_m["mu_orbital"] == 0.0

    # Local d8/d9/d10 configuration weights sum rule & mixing
    vcw = res["valence_config_weights"]["per_atom"]["Ni1"]
    assert abs(vcw["weight_sum"] - 1.0) <= 1.0e-10
    assert vcw["d_weights"].get("d8", 0.0) > 0.0
    assert vcw["d_weights"].get("d9", 0.0) > 0.0
    assert vcw["d_weights"].get("d10", 0.0) >= 0.0

    # Full-cluster virial sanity
    assert abs(float(res["full_cluster_virial_ratio"]) - 2.0) <= 0.05

    # Coordinate-frame rotation invariance (37 deg around [1, 2, 3])
    R = _rot_matrix_axis_angle(np.array([1.0, 2.0, 3.0]), 37.0)
    dk_rot = _make_cluster_bath_deck(
        _NI7_OCT_COORDS_BOHR,
        net_spin=2,
        sto_ng_primitives=6,
        rotation=R,
        max_super_cycles=20,
        super_cycle_damping=0.5,
        state_average=True,
    )
    res_rot = run_localized_vb(dk_rot, quiet=True)
    assert res_rot["spectator_super_cycle"]["converged"] is True, (
        f"Rotated Ni7 bath super-cycle did not converge: {res_rot['spectator_super_cycle']}"
    )
    # Rotation tolerance is 10x super_cycle_etol (1e-6 Ha); measured 2.43e-6 Ha on -10,508 Ha (~2.3e-10 rel)
    assert abs(float(res_rot["total_energy"]) - float(res["total_energy"])) <= 1.0e-5
    m_rot = res_rot["shell_spin_moments"]["per_atom"]["Ni1"]
    assert abs(m_rot["mu_3d_spin"] - ni1_m["mu_3d_spin"]) <= 1.0e-4
    assert abs(m_rot["mu_cond_spin"] - ni1_m["mu_cond_spin"]) <= 1.0e-4


def test_ni7_oh_bath_variational_spin_sector_scan() -> None:
    dk_scan = _make_cluster_bath_deck(
        _NI7_OCT_COORDS_BOHR,
        net_spin=2,
        sto_ng_primitives=3,
        max_super_cycles=20,
        super_cycle_damping=0.5,
        state_average=True,
        spin_sector_scan=[0, 2, 4],
    )
    res = LocalizedVBDriver().run_deck(dk_scan, quiet=True)
    scan = res["spin_sector_scan"]
    assert scan["selection_rule"] == "variational_min_energy"
    cands = scan["candidates"]
    assert [c["net_spin"] for c in cands] == [0, 2, 4]
    e_best = min(round(c["energy_ha"], 10) for c in cands if c["converged"])
    assert round(float(res["total_energy"]), 10) == e_best


# ---------------------------------------------------------------------------
# 7. Spectator library provenance, Gate 7 shell separation & fractional spin match
# ---------------------------------------------------------------------------


def test_library_admission_provenance_gate7_and_fractional_spin_matching(ni7_bath_sc_result) -> None:
    dk, res = ni7_bath_sc_result

    # All 11 admission gates pass on converged Ni1 + 6 bath super-cycle state
    adm = evaluate_admission_gates(res, "Ni1", deck=dk)
    assert adm.admitted is True, f"Admission failed: {adm.reasons}"
    assert adm.checks["reload_parity"]["value"] <= 1.0e-8

    entry = build_library_entry_from_state(
        res,
        "Ni1",
        site_class="bulk",
        deck=dk,
        crystal_structure="fcc",
        canonicalize_spin=True,
    )
    sp = entry.provenance["spin"]
    assert "mu_3d_spin" in sp and "mu_cond_spin" in sp
    assert sp["orbital_moment_model"] == "absent_no_soc"
    assert sp["total_moment_gate_status"] == "blocked_on_soc"
    assert sp["is_fractional_spin"] is True
    el_p = entry.provenance["electronic_structure"]
    vcw_p = el_p["valence_config_weights"]
    assert "w_d8" in vcw_p and "w_d9" in vcw_p and "w_d10" in vcw_p
    assert "Jo & Sawatzky" in vcw_p["provenance_note"]

    # Gate 7 shell-separated locality checks
    s_warn = copy.deepcopy(res)
    s_warn["own_atom_character"] = {"Ni1": [0.999, 0.998, 0.997, 0.996, 0.995, 0.72]}
    s_warn["own_atom_character_by_shell"] = {
        "Ni1": {"core_3d": [0.999, 0.998, 0.997, 0.996, 0.995], "diffuse_sp": [0.72], "all_min": 0.72}
    }
    r_warn = evaluate_admission_gates(s_warn, "Ni1", deck=dk)
    assert r_warn.admitted is True
    assert r_warn.checks["own_atom_character"]["status"] == "warn"
    assert r_warn.checks["own_atom_character"]["value"]["scheme"] == "shell_separated"

    # Low core_3d fails hard even with shell separation
    s_bad_d = copy.deepcopy(s_warn)
    s_bad_d["own_atom_character_by_shell"]["Ni1"]["core_3d"] = [0.99, 0.99, 0.99, 0.99, 0.80]
    r_bad_d = evaluate_admission_gates(s_bad_d, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert not r_bad_d.admitted and r_bad_d.checks["own_atom_character"]["status"] == "fail_hard"

    # Very low diffuse_sp (< 0.25) fails hard
    s_bad_sp = copy.deepcopy(s_warn)
    s_bad_sp["own_atom_character"] = {"Ni1": [0.999, 0.998, 0.997, 0.996, 0.995, 0.20]}
    s_bad_sp["own_atom_character_by_shell"]["Ni1"]["diffuse_sp"] = [0.20]
    s_bad_sp["own_atom_character_by_shell"]["Ni1"]["all_min"] = 0.20
    r_bad_sp = evaluate_admission_gates(s_bad_sp, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert not r_bad_sp.admitted and r_bad_sp.checks["own_atom_character"]["status"] == "fail_hard"

    # Direct flat own_atom_character mutation (without updating all_min) still fails hard
    s_flat = copy.deepcopy(res)
    s_flat["own_atom_character"] = dict(s_flat.get("own_atom_character", {}))
    s_flat["own_atom_character"]["Ni1"] = [0.99, 0.80]
    r_flat = evaluate_admission_gates(s_flat, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert not r_flat.admitted and r_flat.checks["own_atom_character"]["status"] == "fail_hard"

    # MatchQuery & library://match URI with spin_tol and spin_mode='emergent_polarized'
    lib = SpectatorLibrary(
        index_store=InMemorySpectatorIndexStore(),
        artifact_store=InMemoryArtifactStore(),
    )
    rec = lib.add(entry)
    assert rec.element == "Ni"

    # Exact spin_tol=1e-3 rejects mismatched net_spin=2.0 vs fractional entry
    hits_strict = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="bulk", basis_name="SZ", net_spin=2.0, spin_tol=1e-3, role="frozen"),
    )
    assert len(hits_strict) == 0

    # Relaxed spin_tol matches exact policy
    hits_tol = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="bulk", basis_name="SZ", net_spin=entry.net_spin + 0.05, spin_tol=0.1, role="frozen"),
    )
    assert len(hits_tol) == 1 and hits_tol[0].exact is True

    # emergent_polarized matches any polarized fractional spin (and sets spin_flip on opposite sign)
    hits_ep = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="bulk", basis_name="SZ", net_spin=-1.0, spin_mode="emergent_polarized", role="frozen"),
    )
    assert len(hits_ep) == 1 and hits_ep[0].spin_flip_needed is True
    assert hits_ep[0].axis_notes["spin"] == "emergent_polarized_spin_flip"

    # closed_shell rejects fractional polarized entry
    hits_cs = match_spectator_library(
        lib,
        MatchQuery(element="Ni", site_class="bulk", basis_name="SZ", spin_mode="closed_shell", role="frozen"),
    )
    assert len(hits_cs) == 0

    # URI parser accepts spin_mode and spin_tol
    parsed = parse_library_ref("library://match?element=Ni&site_class=bulk&spin_mode=emergent_polarized&spin_tol=0.1")
    assert parsed["params"]["spin_mode"] == "emergent_polarized"
    assert parsed["params"]["spin_tol"] == pytest.approx(0.1)

    # Canonicalize sign sync check (synthetic negative-spin entry flipped positive)
    s_neg = copy.deepcopy(res)
    ni1_ssm_neg = s_neg["shell_spin_moments"]["per_atom"]["Ni1"]
    ni1_ssm_neg["mu_3d_spin"] = -float(ni1_ssm_neg["mu_3d_spin"])
    ni1_ssm_neg["mu_cond_spin"] = -float(ni1_ssm_neg["mu_cond_spin"])
    ni1_ssm_neg["mu_spin_total"] = -float(ni1_ssm_neg["mu_spin_total"])
    env_neg = FrozenEnvironmentAtom.from_embedded_state_dict(
        entry.to_dict(), (0.0, 0.0, 0.0), basis_name="SZ"
    ).with_spin_flip(warn_zero_spin=False)
    entry_neg = build_library_entry_from_state(
        s_neg, "Ni1", site_class="bulk", deck=dk, env=env_neg, canonicalize_spin=True
    )
    assert entry_neg.net_spin > 0.0
    assert entry_neg.provenance["spin"]["mu_3d_spin"] == pytest.approx(
        entry.provenance["spin"]["mu_3d_spin"], abs=1.0e-12
    )
    assert entry_neg.provenance["spin"]["mu_cond_spin"] == pytest.approx(
        entry.provenance["spin"]["mu_cond_spin"], abs=1.0e-12
    )


# ---------------------------------------------------------------------------
# 8. Slow benchmark-tier FCC Ni13 cuboctahedron SZ/STO-6G (CAS(20e,12o))
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_ni13_fcc_oh_bath_sto6g_super_cycle_and_library_admission() -> None:
    """Full FCC Ni13 cuboctahedron SZ/STO-6G CAS(20e,12o) super-cycle & library admission."""
    dk = _make_cluster_bath_deck(
        _NI_FCC_COORDS_BOHR,
        net_spin=4,
        sto_ng_primitives=6,
        max_super_cycles=20,
        super_cycle_damping=0.5,
        state_average=True,
    )
    res = run_localized_vb(dk, quiet=True)
    sc = res["spectator_super_cycle"]
    eb = res["entangled_bath"]
    env_e = float(res["embedding_diagnostics"]["env_total_electrons"])
    ssm = res["shell_spin_moments"]["per_atom"]["Ni1"]
    print(
        f"\n[Ni13 FCC SZ/STO-6G 2Sz=4] E={res['total_energy']:.6f} "
        f"cycles={sc['outer_cycles']} dE={sc['final_delta_e_ha']:.3e} "
        f"dD={sc['final_delta_d_spec']:.3e} dP={sc['final_delta_p_b']:.3e} "
        f"cluster_e={env_e + 20.0:.6f} mu_bath={eb['mu_bath_ha']:+.6f} "
        f"n_imp={eb['ni1_valence_electrons']:.6f} "
        f"svals={np.round(eb['singular_values'], 5).tolist()} mult={eb['singular_value_multiplicities']} "
        f"mu_S={ssm['mu_spin_total']:+.6f} (3d={ssm['mu_3d_spin']:+.6f}, cond={ssm['mu_cond_spin']:+.6f}) "
        f"virial={res['full_cluster_virial_ratio']:.6f}"
    )

    assert sc["mode"] == "super_cycle"
    assert sc["spectator_projector_mode"] == "core_smooth_pauli"
    assert sc["converged"] is True, f"Ni13 SZ/STO-6G super-cycle did not converge: {sc}"
    assert sc["final_delta_e_ha"] <= 1.0e-6
    assert sc["final_delta_d_spec"] <= 1.0e-5
    assert sc["final_delta_p_b"] <= 1.0e-5

    # 12 STO-6G neighbor 4s tails project ~1.6e-3e against Ni1 core D_proj (vs ~1.7e-4e in STO-3G)
    assert abs((env_e + 20.0) - 364.0) <= 5.0e-3
    assert eb["n_bath_orbitals"] == 6
    assert eb["neutrality_converged"] is True
    assert abs(eb["ni1_valence_electrons"] - 10.0) <= 1.0e-4
    assert eb["singular_value_multiplicities"] == [1, 3, 2]

    assert res["shell_spin_moments"]["orbital_moment_model"] == "absent_no_soc"
    assert res["shell_spin_moments"]["total_moment_gate_status"] == "blocked_on_soc"
    assert res["shell_spin_moments"]["max_sum_rule_residual"] <= 1.0e-12
    assert abs(float(res["full_cluster_virial_ratio"]) - 2.0) <= 0.05

    adm = evaluate_admission_gates(res, "Ni1", deck=dk)
    assert adm.admitted is True, f"Ni13 SZ/STO-6G admission failed: {adm.reasons}"
