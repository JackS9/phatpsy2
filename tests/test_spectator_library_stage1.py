"""Stage 1 tests: Spectator-atom library foundation (rulings R1, R2, R3 Option A).

Covers:
1. Lossless v2 ``EmbeddedAtomState`` / ``spin_channels`` round-trip including genuine
   fractional natural occupations in ``(0.01, 0.5)`` and small ``~1e-4`` tails.
2. Descriptive ``ValueError`` (not ``KeyError``) on basis mismatch and opt-in SVD
   ``basis_mismatch="project"`` loading.
3. Backward compatibility with Stage 5 v1 JSONs (fixing silent field loss so
   ``alpha_spin``/``beta_spin``/``net_spin``/``net_orbital_spin`` are exact) and
   legacy ``data/ni_surf_embedded.json``.
4. ``vb_driver`` v2 state attachment, ``where_ran`` provenance, exact one-center atomic
   dipole for multi-active clusters, and live-vs-reimported ``Ni2 SZ`` energy parity.
5. All 11 convergence admission gates (passing case + explicit rejection/quarantine tests).
6. Hash/geometry invariance (translation, rotation, permutation, strain, basis/backend)
   and canonical ``M_S >= 0`` spin canonicalization.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.embedding import FrozenEnvironmentAtom, one_center_ao_matrices
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.spectator_library import (
    PHYSICS_COMPAT_VERSION,
    SPECTATOR_LIBRARY_SCHEMA_VERSION,
    AdmissionConfig,
    SpectatorAdmissionError,
    build_library_entry_from_state,
    compute_basis_hash,
    compute_local_geometry_hash,
    evaluate_admission_gates,
    frozen_env_to_embedded_state,
)
from phatpsy.state import EmbeddedAtomState
from phatpsy.super_cycle import _metric_sqrt_inv_sqrt, frozen_env_from_spin_densities
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
STATES_DIR = REPO_ROOT / "data" / "showcase" / "states"


def _make_ni2_sc_deck(basis: str = "SZ") -> CalculationDeck:
    return CalculationDeck(
        title="Ni2 SZ super-cycle Stage 1 library fixture",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis=basis,
            max_super_cycles=20,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
            ],
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                active=False,
                clamped=True,
                equivalent_to="Ni1",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 1. Lossless v2 round-trip, fractional NOs, and basis mismatch policy (R1)
# ---------------------------------------------------------------------------


def test_lossless_v2_round_trip_with_fractional_nos_and_tails(tmp_path: Path) -> None:
    center = (0.0, 0.0, 0.0)
    basis = atom_basis(center, "C", "DZ")
    S_EE, _, _, _ = one_center_ao_matrices(basis, 6.0)
    S_EE = 0.5 * (S_EE + S_EE.T)
    S_half, S_mhalf = _metric_sqrt_inv_sqrt(S_EE)

    # Construct orthonormal columns with genuine fractional occupations in (0.01, 0.5)
    # and a tiny ~2.8e-4 tail matching the Ni4/Ni9 corner tail that broke Stage 5 v1.
    rng = np.random.default_rng(7)
    n_ao = len(basis)
    q_mat, _ = np.linalg.qr(rng.normal(size=(n_ao, n_ao)))
    C_orth = S_mhalf @ q_mat
    w_a = np.array([1.0, 1.0, 1.0, 0.65, 0.35, 0.000284])
    w_b = np.array([1.0, 1.0, 0.72, 0.28])
    D_a = (C_orth[:, : len(w_a)] * w_a[None, :]) @ C_orth[:, : len(w_a)].T
    D_b = (C_orth[:, : len(w_b)] * w_b[None, :]) @ C_orth[:, : len(w_b)].T

    env_orig = frozen_env_from_spin_densities(6.0, center, basis, D_a, D_b, S_1c=S_EE)
    eas = frozen_env_to_embedded_state(
        env_orig, element="C", basis_name="DZ", atom_id="C1", site_class="molecular_fragment"
    )
    assert eas.schema_version == SPECTATOR_LIBRARY_SCHEMA_VERSION
    assert eas.artifact_role == "spectator_library_entry"
    assert eas.basis_name == "DZ"
    assert eas.site_class == "molecular_fragment"
    assert eas.spin_channels is not None
    assert eas.provenance is not None and str(eas.provenance["content_hash"]).startswith("sha256:")
    # Ensure to_initial_orbitals() remains compatible for heritage consumers
    assert len(eas.to_initial_orbitals()) >= 3

    out_path = tmp_path / "c_frac_v2.json"
    eas.save(out_path)
    eas_rt = EmbeddedAtomState.load(out_path)
    assert eas_rt.schema_version == "2.0"
    assert eas_rt.alpha_spin == pytest.approx(float(np.sum(w_a)), abs=1e-8)
    assert eas_rt.beta_spin == pytest.approx(float(np.sum(w_b)), abs=1e-8)
    assert eas_rt.net_spin == pytest.approx(float(np.sum(w_a) - np.sum(w_b)), abs=1e-8)

    env_rt = FrozenEnvironmentAtom.from_embedded_state(
        str(out_path), center, basis_name="DZ", basis_mismatch="error"
    )
    D_a_rt, D_b_rt = env_rt.spin_densities()
    err_a = float(np.linalg.norm(S_half @ (D_a_rt - D_a) @ S_half, ord="fro"))
    err_b = float(np.linalg.norm(S_half @ (D_b_rt - D_b) @ S_half, ord="fro"))
    assert max(err_a, err_b) < 1.0e-12
    assert any(0.01 < float(w) < 0.5 for w in env_rt.occ_weights_alpha)
    assert any(1.0e-4 < float(w) < 1.0e-3 for w in env_rt.occ_weights_alpha)


def test_from_embedded_state_basis_mismatch_error_and_project() -> None:
    center = (0.0, 0.0, 0.0)
    env_sz = FrozenEnvironmentAtom.from_atomic_rohf(28.0, center, atom_basis(center, "Ni", "SZ"))
    eas_sz = frozen_env_to_embedded_state(env_sz, element="Ni", basis_name="SZ", atom_id="Ni1")

    with pytest.raises(ValueError, match="Basis mismatch loading embedded state"):
        FrozenEnvironmentAtom.from_embedded_state_dict(
            eas_sz, center, basis_name="DZ", basis_mismatch="error"
        )

    env_proj = FrozenEnvironmentAtom.from_embedded_state_dict(
        eas_sz, center, basis_name="DZ", basis_mismatch="project"
    )
    na, nb, nt = env_proj.electron_counts()
    assert na == pytest.approx(15.0, abs=1e-6)
    assert nb == pytest.approx(13.0, abs=1e-6)
    assert nt == pytest.approx(28.0, abs=1e-6)
    assert len(env_proj.basis) == len(atom_basis(center, "Ni", "DZ"))


# ---------------------------------------------------------------------------
# 2. Backward compatibility with Stage 5 v1 & legacy JSONs (R1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fname",
    ("ni_bulk_super_cycle_sz.json", "ni100_slab_surface_super_cycle_sz.json"),
)
def test_stage5_v1_json_preserves_spin_and_metadata(fname: str) -> None:
    path = STATES_DIR / fname
    eas = EmbeddedAtomState.load(path)
    assert eas.schema_version == "1.0"
    assert eas.artifact_role == "super_cycle_converged_embedded_state"
    assert eas.basis_name == "SZ"
    assert eas.alpha_spin == pytest.approx(15.0, abs=1e-6)
    assert eas.beta_spin == pytest.approx(13.0, abs=1e-6)
    assert eas.electronic_charge == pytest.approx(28.0, abs=1e-6)
    assert eas.net_spin == pytest.approx(2.0, abs=1e-6)
    assert eas.metadata is not None and eas.metadata.get("converged") is True

    atom = AtomConfig(id="Ni1", element="Ni", embedded_state=path)
    assert atom.net_orbital_spin == pytest.approx(2.0, abs=1e-6)


def test_legacy_ni_surf_embedded_backward_compat() -> None:
    path = REPO_ROOT / "data" / "ni_surf_embedded.json"
    eas = EmbeddedAtomState.load(path)
    assert eas.schema_version is None
    assert "schema_version" not in eas.to_dict()
    env = FrozenEnvironmentAtom.from_embedded_state(str(path), (0.0, 0.0, 0.0), basis_name="DZP")
    assert env.C_occ_alpha is not None and env.C_occ_alpha.shape[1] == 15
    assert env.C_occ_beta is not None and env.C_occ_beta.shape[1] == 13


# ---------------------------------------------------------------------------
# 3. vb_driver v2 export, atomic dipole, where_ran, & Ni2 live-vs-reload parity
# ---------------------------------------------------------------------------


def test_ni2_super_cycle_v2_export_admission_and_live_vs_reloaded_parity(tmp_path: Path) -> None:
    dk = _make_ni2_sc_deck("SZ")
    res_sc = run_localized_vb(dk, quiet=True)
    assert res_sc["spectator_super_cycle"]["converged"] is True
    assert "where_ran" in res_sc and isinstance(res_sc["where_ran"], dict)
    assert res_sc["where_ran"]["venue"]

    ni1_emb = res_sc["embedded_atoms"]["Ni1"]
    assert ni1_emb.schema_version == "2.0"
    assert ni1_emb.spin_channels is not None
    assert ni1_emb.alpha_spin == pytest.approx(15.0, abs=1e-5)
    assert ni1_emb.beta_spin == pytest.approx(13.0, abs=1e-5)
    assert res_sc["embedded_atoms"]["Ni2"].schema_version == "2.0"

    adm = evaluate_admission_gates(res_sc, "Ni1", deck=dk)
    assert adm.admitted is True, adm.reasons
    assert adm.tier == "standard"

    entry = build_library_entry_from_state(
        res_sc,
        "Ni1",
        site_class="bulk",
        deck=dk,
        crystal_structure="fcc",
        point_group="Oh",
    )
    assert entry.site_class == "bulk"
    assert entry.provenance is not None
    assert entry.provenance["code_version"]["physics_compat_version"] == PHYSICS_COMPAT_VERSION
    assert entry.provenance["site"]["local_geometry_hash"].startswith("sha256:")
    assert entry.provenance["basis"]["basis_hash"].startswith("sha256:")
    assert entry.provenance["where_ran"]["venue"]

    saved_path = tmp_path / "ni1_bulk_v2.json"
    entry.save(saved_path)

    # Reload as frozen embedded_state on Ni2 (R10 opt-out) and verify lossless energy parity
    dk_frozen = _make_ni2_sc_deck("SZ")
    dk_frozen.control.spectator_update = "frozen"
    dk_frozen.geometry[1].equivalent_to = None
    dk_frozen.geometry[1].fixed_state = True
    dk_frozen.geometry[1].embedded_state = saved_path

    res_frz = run_localized_vb(dk_frozen, quiet=True)
    assert res_frz["spectator_super_cycle"]["mode"] == "frozen_opt_out"
    assert abs(float(res_frz["total_energy"]) - float(res_sc["total_energy"])) < 1.0e-6


def test_multi_active_asymmetric_cluster_has_nonzero_atomic_dipole() -> None:
    dk = CalculationDeck(
        title="H2O multi-active atomic dipole check",
        control=ControlConfig(
            method="masked_vb",
            domain_mode="bond_local",
            core_embedding="all_electron",
            environment_embedding="none",
            integral_backend="sto_ng",
            default_basis="SZ",
        ),
        geometry=[
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="H1", element="H", xyz=[0.0, 1.43, 1.11], active=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, -1.43, 1.11], active=True),
        ],
    )
    res = run_localized_vb(dk, quiet=True)
    dip_o = np.asarray(res["embedded_atoms"]["O1"].dipole, dtype=float)
    assert np.linalg.norm(dip_o) > 1.0e-3
    assert abs(dip_o[2]) > 1.0e-3  # Symmetry axis dipole on O1 is non-zero
    assert np.allclose(res["atom_dipoles"][:, 0], dip_o, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Admission gate rejection & quarantine tests (R3)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ni2_sc_result():
    dk = _make_ni2_sc_deck("SZ")
    res = run_localized_vb(dk, quiet=True)
    return dk, res


def _clone_state(res) -> dict:
    d = dict(res)
    d["spectator_super_cycle"] = copy.deepcopy(res["spectator_super_cycle"])
    d["own_atom_character"] = copy.deepcopy(res.get("own_atom_character", {}))
    return d


def test_admission_rejects_unconverged_and_residual_failures(ni2_sc_result) -> None:
    dk, res = ni2_sc_result

    # Unconverged super-cycle
    s = _clone_state(res)
    s["spectator_super_cycle"]["converged"] = False
    s["spectator_super_cycle"]["stop_reason"] = "max_super_cycles_reached"
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and "super_cycle_convergence" in r.checks
    assert r.checks["super_cycle_convergence"]["status"] == "fail_hard"

    # High delta_d_spec
    s = _clone_state(res)
    s["spectator_super_cycle"]["final_delta_d_spec"] = 5.0e-5
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and r.checks["delta_d_spec"]["status"] == "fail_hard"

    # High delta_p_b
    s = _clone_state(res)
    s["spectator_super_cycle"]["final_delta_p_b"] = 5.0e-5
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and r.checks["delta_p_b"]["status"] == "fail_hard"

    # High delta_e_ha
    s = _clone_state(res)
    s["spectator_super_cycle"]["final_delta_e_ha"] = 2.0e-5
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and r.checks["delta_e_ha"]["status"] == "fail_hard"


def test_admission_rejects_bad_gradient_casci_no_opt_and_guards(ni2_sc_result) -> None:
    dk, res = ni2_sc_result

    for stop in ("casci_no_opt", "interpretability_rotation_guard", "ref_rise_guard"):
        s = _clone_state(res)
        s["stop_reason"] = stop
        r = evaluate_admission_gates(s, "Ni1", deck=dk)
        assert not r.admitted and r.checks["inner_orbital_gradient"]["status"] == "fail_hard"

    s = _clone_state(res)
    s["optimization_grad_norm"] = 5.0e-5
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and r.checks["inner_orbital_gradient"]["status"] == "fail_hard"


def test_admission_rejects_low_projection_overlap_szp_mixed(ni2_sc_result) -> None:
    dk, res = ni2_sc_result
    s = _clone_state(res)
    s["spectator_super_cycle"]["basis_projection_used"] = True
    s["spectator_super_cycle"]["min_projection_overlap"] = 0.7076
    r = evaluate_admission_gates(s, "Ni1", deck=dk, config=AdmissionConfig(allow_basis_projection=True, allow_perturbed=True))
    # Hard floor (< 0.90) cannot be bypassed by allow_perturbed=True
    assert not r.admitted and r.checks["basis_projection"]["status"] == "fail_hard"

    with pytest.raises(SpectatorAdmissionError):
        build_library_entry_from_state(s, "Ni1", site_class="bulk", deck=dk)


def test_admission_own_atom_character_and_polarization_quarantine(ni2_sc_result) -> None:
    dk, res = ni2_sc_result

    # Hard delocalization (< 0.85)
    s = _clone_state(res)
    s["own_atom_character"]["Ni1"] = [0.99, 0.80]
    r = evaluate_admission_gates(s, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert not r.admitted and r.checks["own_atom_character"]["status"] == "fail_hard"

    # Soft delocalization (0.90 in [0.85, 0.95)): reject default, quarantine with allow_perturbed=True
    s = _clone_state(res)
    s["own_atom_character"]["Ni1"] = [0.99, 0.90]
    assert not evaluate_admission_gates(s, "Ni1", deck=dk).admitted
    r_exp = evaluate_admission_gates(s, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert r_exp.admitted and r_exp.tier == "experimental"

    # Polarization warning: reject default, quarantine with allow_perturbed=True
    s = _clone_state(res)
    s["spectator_super_cycle"]["polarization_warnings"] = ["heteroatom bleed"]
    assert not evaluate_admission_gates(s, "Ni1", deck=dk).admitted
    r_exp2 = evaluate_admission_gates(s, "Ni1", deck=dk, config=AdmissionConfig(allow_perturbed=True))
    assert r_exp2.admitted and r_exp2.tier == "experimental"


def test_admission_rejects_virial_pauli_and_electron_count(ni2_sc_result) -> None:
    dk, res = ni2_sc_result

    # Virial outside [1.95, 2.05]
    s = _clone_state(res)
    s["full_cluster_virial_ratio"] = 2.12
    r = evaluate_admission_gates(s, "Ni1", deck=dk)
    assert not r.admitted and r.checks["virial_ratio"]["status"] == "fail_hard"

    # Electron-count mismatch (charge=0 expected, but +1 requested)
    r_ec = evaluate_admission_gates(res, "Ni1", deck=dk, expected_net_charge=1.0)
    assert not r_ec.admitted and r_ec.checks["electron_conservation"]["status"] == "fail_hard"

    # Pauli / N-representability violation
    env_bad = FrozenEnvironmentAtom.from_atomic_rohf(28.0, (0.0, 0.0, 0.0), atom_basis((0.0, 0.0, 0.0), "Ni", "SZ"))
    env_bad.occ_weights_alpha = env_bad.occ_weights_alpha.copy()
    env_bad.occ_weights_alpha[0] = 1.05
    r_p = evaluate_admission_gates(res, "Ni1", deck=dk, env=env_bad)
    assert not r_p.admitted and r_p.checks["n_representability"]["status"] == "fail_hard"


# ---------------------------------------------------------------------------
# 5. Hash invariance & spin canonicalization (R2)
# ---------------------------------------------------------------------------


def test_local_geometry_and_basis_hash_invariance() -> None:
    dk = _make_ni2_sc_deck("SZ")
    h0, sum0 = compute_local_geometry_hash(dk, "Ni1", site_class="bulk")
    assert sum0["coordination_number"] == 1
    assert sum0["r_nn_bohr"] == pytest.approx(4.71, abs=1e-6)

    # Translation invariance
    dk_tr = copy.deepcopy(dk)
    for a in dk_tr.geometry:
        a.xyz = [a.xyz[0] + 10.0, a.xyz[1] - 3.5, a.xyz[2] + 7.2]
    h_tr, _ = compute_local_geometry_hash(dk_tr, "Ni1", site_class="bulk")
    assert h_tr == h0

    # Rotation invariance (90 deg around z)
    dk_rot = copy.deepcopy(dk)
    for a in dk_rot.geometry:
        x, y, z = a.xyz
        a.xyz = [-y, x, z]
    h_rot, _ = compute_local_geometry_hash(dk_rot, "Ni1", site_class="bulk")
    assert h_rot == h0

    # Permutation invariance
    dk_perm = copy.deepcopy(dk)
    dk_perm.geometry = list(reversed(dk_perm.geometry))
    h_perm, _ = compute_local_geometry_hash(dk_perm, "Ni1", site_class="bulk")
    assert h_perm == h0

    # Sensitive to site_class and strain
    h_surf, _ = compute_local_geometry_hash(dk, "Ni1", site_class="surface")
    assert h_surf != h0
    dk_str = copy.deepcopy(dk)
    dk_str.geometry[1].xyz = [4.90, 0.0, 0.0]
    h_str, _ = compute_local_geometry_hash(dk_str, "Ni1", site_class="bulk")
    assert h_str != h0

    # Basis hash sensitive to backend, primitive count, and zeta
    b_sz = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    bh_6 = compute_basis_hash(b_sz, integral_backend="sto_ng", sto_ng_primitives=6)
    bh_3 = compute_basis_hash(b_sz, integral_backend="sto_ng", sto_ng_primitives=3)
    bh_pr = compute_basis_hash(b_sz, integral_backend="prolate")
    assert bh_6 != bh_3 and bh_6 != bh_pr


def test_canonicalize_spin_flips_negative_ms_to_positive() -> None:
    center = (0.0, 0.0, 0.0)
    env_neg = FrozenEnvironmentAtom.from_atomic_rohf(
        28.0, center, atom_basis(center, "Ni", "SZ"), spin_flip=True
    )
    assert env_neg.electron_counts()[0] == pytest.approx(13.0, abs=1e-6)
    eas = frozen_env_to_embedded_state(
        env_neg, element="Ni", basis_name="SZ", atom_id="Ni1", canonicalize_spin=True
    )
    assert eas.alpha_spin == pytest.approx(15.0, abs=1e-6)
    assert eas.beta_spin == pytest.approx(13.0, abs=1e-6)
    assert eas.provenance is not None
    assert eas.provenance["spin"]["canonicalized_spin_flip"] is True
    assert eas.provenance["spin"]["canonical_spin_sign"] == "positive"
