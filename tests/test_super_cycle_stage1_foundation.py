"""Stage 1 foundation tests for the spectator-atom equivalence super-cycle.

Covers Rulings R9, R13, and R1 validation:
1. Unconditional ``equivalent_to`` validation regardless of ``spin_unrestricted``.
2. ``FrozenEnvironmentAtom.from_embedded_state_dict`` (zero temp JSON I/O; reads both
   ``coeff_alpha`` and ``coeff_beta`` into spin-resolved ``C_occ_alpha`` / ``C_occ_beta``).
3. ``full_cluster_virial_ratio`` reported alongside active-only ``virial_ratio``.
4. Deck vocabulary (``clamped``, deprecated ``fixed`` alias, ``fixed_state``,
   ``control.spectator_update``), showcase ``deck_hash`` invariance, and
   axis-inheritance resolution helpers.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from phatpsy.embedding import FrozenEnvironmentAtom, one_center_ao_matrices
from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.state import EmbeddedAtomState
from phatpsy.vb_driver import _frozen_env_from_atom, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Unconditional equivalent_to validation (R1 / R13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spin_unrestricted,method", [(False, "masked_vb"), (True, "phatpsy_scf")])
def test_equivalent_to_validation_runs_regardless_of_spin_mode(spin_unrestricted: bool, method: str):
    ctrl = ControlConfig(method=method, spin_unrestricted=spin_unrestricted)

    # Missing target
    with pytest.raises(ValueError, match="no reference atom with that ID was found"):
        CalculationDeck(
            control=ctrl,
            geometry=[AtomConfig(id="Ni2", element="Ni", equivalent_to="Ni_missing", spin="up")],
            net_spin=1 if spin_unrestricted else 0,
        )

    # Self-reference
    with pytest.raises(ValueError, match="cannot declare equivalent_to itself"):
        CalculationDeck(
            control=ctrl,
            geometry=[AtomConfig(id="Ni1", element="Ni", equivalent_to="Ni1", spin="up")],
            net_spin=1 if spin_unrestricted else 0,
        )

    # 2-cycle
    with pytest.raises(ValueError, match="Cyclic equivalent_to chain"):
        CalculationDeck(
            control=ctrl,
            geometry=[
                AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], equivalent_to="Ni2", spin="up"),
                AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], equivalent_to="Ni1", spin="up"),
            ],
            net_spin=2 if spin_unrestricted else 0,
        )

    # 3-cycle
    with pytest.raises(ValueError, match="Cyclic equivalent_to chain"):
        CalculationDeck(
            control=ctrl,
            geometry=[
                AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], equivalent_to="Ni2", spin="up"),
                AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], equivalent_to="Ni3", spin="up"),
                AtomConfig(id="Ni3", element="Ni", xyz=[0.0, 4.71, 0.0], equivalent_to="Ni1", spin="up"),
            ],
            net_spin=3 if spin_unrestricted else 0,
        )

    # Element mismatch
    with pytest.raises(ValueError, match="different elements"):
        CalculationDeck(
            control=ctrl,
            geometry=[
                AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], spin="up"),
                AtomConfig(id="Fe1", element="Fe", xyz=[4.71, 0.0, 0.0], equivalent_to="Ni1", spin="up"),
            ],
            net_spin=2 if spin_unrestricted else 0,
        )

    # Physical atom referencing a virtual target
    with pytest.raises(ValueError, match="is virtual"):
        CalculationDeck(
            control=ctrl,
            geometry=[
                AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], virtual=True, spin="up"),
                AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], virtual=False, equivalent_to="Ni1", spin="up"),
            ],
            net_spin=2 if spin_unrestricted else 0,
        )


def test_lvb_rejects_virtual_to_virtual_equivalent_to():
    with pytest.raises(ValueError, match="is virtual"):
        CalculationDeck(
            control=ControlConfig(method="masked_vb", spin_unrestricted=False),
            geometry=[
                AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], virtual=True),
                AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], virtual=True, equivalent_to="Ni1"),
            ],
        )


def test_heritage_virtual_to_virtual_and_active_n2_load_cleanly():
    for rel in ("examples/ni_100_slab.yaml", "examples/CO_ni_100.yaml", "examples/ag13.yaml"):
        deck = CalculationDeck.from_yaml(REPO_ROOT / rel)
        assert len(deck.geometry) > 0

    n2 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")
    assert n2.spectator_update_mode_for(n2.geometry[0]) == "active"
    assert n2.spectator_update_mode_for(n2.geometry[1]) == "active"


# ---------------------------------------------------------------------------
# 2. FrozenEnvironmentAtom.from_embedded_state_dict (R13)
# ---------------------------------------------------------------------------


def test_from_embedded_state_dict_parity_and_spin_channels():
    state_path = REPO_ROOT / "data" / "ni_surf_embedded.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    emb_obj = EmbeddedAtomState.from_dict(raw)
    center = (4.71, 0.0, 0.0)

    fe_path = FrozenEnvironmentAtom.from_embedded_state(str(state_path), center, basis_name="DZP")
    fe_dict = FrozenEnvironmentAtom.from_embedded_state_dict(raw, center, basis_name="DZP")
    fe_obj = FrozenEnvironmentAtom.from_embedded_state_dict(emb_obj, center, basis_name="DZP")

    assert np.allclose(fe_dict.C_occ, fe_path.C_occ, atol=1e-12, rtol=1e-12)
    assert np.allclose(fe_obj.C_occ, fe_path.C_occ, atol=1e-12, rtol=1e-12)
    assert np.allclose(fe_dict.occ_weights, fe_path.occ_weights, atol=1e-12)

    assert fe_dict.C_occ_alpha is not None and fe_dict.C_occ_beta is not None
    assert fe_dict.C_occ_alpha.shape == (len(fe_dict.basis), 15)
    assert fe_dict.C_occ_beta.shape == (len(fe_dict.basis), 13)

    S_EE, _, _, _ = one_center_ao_matrices(fe_dict.basis, fe_dict.z_nuc)
    ga = fe_dict.C_occ_alpha.T @ S_EE @ fe_dict.C_occ_alpha
    gb = fe_dict.C_occ_beta.T @ S_EE @ fe_dict.C_occ_beta
    assert np.allclose(ga, np.eye(15), atol=1e-11)
    assert np.allclose(gb, np.eye(13), atol=1e-11)

    # First 13 alpha and beta orbitals in ni_surf_embedded.json carry distinct spin coefficients
    assert np.linalg.norm(fe_dict.C_occ_alpha[:, :13] - fe_dict.C_occ_beta) > 1e-5


def test_from_embedded_state_dict_reads_coeff_beta_tuple_and_dict():
    # Minimal He SZ basis: 1s (isto=1, l=0, ml=0, zeta from Clementi-Roetti SZ)
    from phatpsy.localized_vb import atom_basis

    he_basis = atom_basis((0.0, 0.0, 0.0), "He", "DZ")
    s_funcs = [f for f in he_basis if f.l == 0]
    assert len(s_funcs) >= 2
    payload = {
        "element": "He",
        "atomic_number": 2,
        "basis_functions": [{"n": f.n, "l": f.l, "zeta": f.zeta} for f in s_funcs],
        "orbitals": [
            # Doubly occupied with distinct alpha/beta coefficients (tuple-4 form)
            {
                "occ_alpha": 1.0,
                "occ_beta": 1.0,
                "coefficients": [(1, 0, 1.0, 0.2), (2, 0, 0.0, 0.98)],
            },
            # Beta-only occupied orbital (dict form)
            {
                "occ_alpha": 0.0,
                "occ_beta": 1.0,
                "coefficients": [{"isto": 2, "ml": 0, "coeff_alpha": 0.0, "coeff_beta": 1.0}],
            },
        ],
    }
    fe = FrozenEnvironmentAtom.from_embedded_state_dict(payload, (0.0, 0.0, 0.0), basis_name="DZ")
    assert fe.C_occ_alpha is not None and fe.C_occ_beta is not None
    assert fe.C_occ_alpha.shape == (len(he_basis), 1)
    assert fe.C_occ_beta.shape == (len(he_basis), 2)
    # Alpha sits strictly on basis[0], while beta also populates basis[1]
    assert abs(fe.C_occ_alpha[0, 0]) > 0.99
    assert abs(fe.C_occ_alpha[1, 0]) < 1e-12
    assert np.linalg.norm(fe.C_occ_beta[1, :]) > 0.5


def test_frozen_env_from_atom_uses_no_tempfile(monkeypatch):
    def _forbid_tempfile(*args, **kwargs):
        raise AssertionError("tempfile.NamedTemporaryFile must not be called by _frozen_env_from_atom")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _forbid_tempfile)
    state_path = REPO_ROOT / "data" / "ni_surf_embedded.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    emb_obj = EmbeddedAtomState.from_dict(raw)

    atom = AtomConfig(id="Ni_s", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, embedded_state=emb_obj)
    from phatpsy.localized_vb import atom_basis

    fe = _frozen_env_from_atom(atom, atom_basis((4.71, 0.0, 0.0), "Ni", "DZP"), "DZP")
    assert fe.C_occ_alpha is not None and fe.C_occ_alpha.shape[1] == 15
    assert fe.C_occ_beta is not None and fe.C_occ_beta.shape[1] == 13


# ---------------------------------------------------------------------------
# 3. full_cluster_virial_ratio diagnostic (R13)
# ---------------------------------------------------------------------------


def test_full_cluster_virial_ratio_all_active_and_embedded():
    # All-active H2 (ADF-TZP): full_cluster_virial_ratio equals virial_ratio
    h2_deck = CalculationDeck(
        title="H2 virial check",
        control=ControlConfig(
            method="masked_vb",
            domain_mode="bond_local",
            core_embedding="all_electron",
            environment_embedding="none",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            default_basis="ADF-TZP",
        ),
        geometry=[
            AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, -0.7], active=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 0.7], active=True),
        ],
    )
    res_h2 = run_localized_vb(h2_deck, quiet=True)
    assert res_h2["full_cluster_virial_ratio"] is not None
    assert np.isclose(res_h2["full_cluster_virial_ratio"], res_h2["virial_ratio"], atol=1e-12)
    assert abs(res_h2["full_cluster_virial_ratio"] - 2.0) <= 0.10

    # Embedded He (active) + He (spectator): active-only virial_ratio is inflated (>2.5),
    # while full_cluster_virial_ratio satisfies the virial theorem (~2.0)
    he2_deck = CalculationDeck(
        title="He1/He1 embedded virial check",
        control=ControlConfig(
            method="masked_vb",
            domain_mode="strict_1c",
            core_embedding="all_electron",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            default_basis="SZ",
        ),
        geometry=[
            AtomConfig(id="He1", element="He", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(id="He2", element="He", xyz=[0.0, 0.0, 6.0], active=False, clamped=True),
        ],
    )
    res_he2 = run_localized_vb(he2_deck, quiet=True)
    assert res_he2["virial_ratio"] > 2.5
    assert res_he2["full_cluster_virial_ratio"] is not None
    assert abs(res_he2["full_cluster_virial_ratio"] - 2.0) <= 0.10


# ---------------------------------------------------------------------------
# 4. Deck vocabulary, showcase deck_hash invariance, and inheritance (R9)
# ---------------------------------------------------------------------------


def test_clamped_fixed_alias_and_fixed_state_semantics(tmp_path: Path):
    # Canonical clamped emits "clamped", not "fixed"
    a_clamped = AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], clamped=True)
    assert a_clamped.is_clamped is True
    assert a_clamped.is_fixed is True
    assert a_clamped.fixed is True
    d_clamped = a_clamped.to_dict()
    assert d_clamped.get("clamped") is True
    assert "fixed" not in d_clamped

    # YAML round-trip preserves clamped
    deck = CalculationDeck(
        title="Clamped roundtrip",
        control=ControlConfig(method="masked_vb", spin_unrestricted=False, spectator_update="frozen"),
        geometry=[
            a_clamped,
            AtomConfig(
                id="Ni2",
                element="Ni",
                xyz=[4.71, 0.0, 0.0],
                equivalent_to="Ni1",
                active=False,
                fixed_state=True,
            ),
        ],
    )
    yp = tmp_path / "clamped.yaml"
    deck.to_yaml(yp)
    loaded = CalculationDeck.from_yaml(yp)
    assert loaded.geometry[0].clamped is True
    assert loaded.geometry[0].to_dict().get("clamped") is True
    assert loaded.geometry[1].fixed_state is True
    assert loaded.geometry[1].is_fixed_state is True
    assert loaded.geometry[1].is_active is False
    assert loaded.control.spectator_update == "frozen"
    assert loaded.to_dict()["control"].get("spectator_update") == "frozen"

    # Deprecated fixed alias still emits "fixed" for hash compatibility
    a_fixed = AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], fixed=True)
    assert a_fixed.clamped is True
    assert a_fixed.to_dict().get("fixed") is True
    assert "clamped" not in a_fixed.to_dict()

    # Conflict between clamped and fixed raises ValueError
    with pytest.raises(ValueError, match="conflicting clamped="):
        AtomConfig(id="Ni1", element="Ni", clamped=True, fixed=False)

    # Post-init mutation keeps fixed <-> clamped synchronized
    a_mut = AtomConfig(id="Ni1", element="Ni")
    a_mut.fixed = True
    assert a_mut.clamped is True and a_mut.is_clamped is True
    a_mut.clamped = False
    assert a_mut.fixed is False and a_mut.is_fixed is False

    # ControlConfig.spectator_update default omitted and invalid rejected
    assert "spectator_update" not in ControlConfig().to_dict()
    with pytest.raises(ValueError, match="spectator_update must be one of"):
        ControlConfig(spectator_update="invalid_mode")


def test_showcase_deck_hashes_unchanged():
    for showcase_name in ("bulk_ni_showcase.json", "ni100_slab_showcase.json", "co_ni100_showcase.json"):
        data = json.loads((REPO_ROOT / "data" / "showcase" / showcase_name).read_text(encoding="utf-8"))
        deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
        assert data["deck_hash"] == compute_canonical_deck_hash(deck), showcase_name


def test_axis_inheritance_and_spectator_update_mode():
    deck = CalculationDeck(
        title="Inheritance test",
        control=ControlConfig(method="masked_vb", spin_unrestricted=False),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True, basis="DZP", cutoff=5.5),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], equivalent_to="Ni1", active=False),
            AtomConfig(id="Ni3", element="Ni", xyz=[-4.71, 0.0, 0.0], equivalent_to="Ni1", active=False, fixed_state=True, basis="SZ"),
            AtomConfig(id="Ni4", element="Ni", xyz=[0.0, 4.71, 0.0], equivalent_to="Ni2"),
            AtomConfig(id="Ni5", element="Ni", xyz=[0.0, -4.71, 0.0], active=False, clamped=True),
        ],
    )
    ax1 = deck.resolve_atom_axes(deck.geometry[0])
    ax2 = deck.resolve_atom_axes(deck.geometry[1])
    ax3 = deck.resolve_atom_axes(deck.geometry[2])
    ax4 = deck.resolve_atom_axes(deck.geometry[3])

    assert ax1 == {"virtual": False, "clamped": True, "fixed_state": False, "active": True, "basis": "DZP", "cutoff": 5.5}
    # Ni2 overrides active=False, inherits clamped=True, basis="DZP", cutoff=5.5
    assert ax2 == {"virtual": False, "clamped": True, "fixed_state": False, "active": False, "basis": "DZP", "cutoff": 5.5}
    # Ni3 overrides active=False, fixed_state=True, basis="SZ", inherits clamped=True, cutoff=5.5
    assert ax3 == {"virtual": False, "clamped": True, "fixed_state": True, "active": False, "basis": "SZ", "cutoff": 5.5}
    # Ni4 inherits through Ni2 -> Ni1 (2-hop)
    assert ax4 == {"virtual": False, "clamped": True, "fixed_state": False, "active": False, "basis": "DZP", "cutoff": 5.5}

    assert deck.spectator_update_mode_for(deck.geometry[0]) == "active"
    assert deck.spectator_update_mode_for(deck.geometry[1]) == "super_cycle"
    assert deck.spectator_update_mode_for(deck.geometry[2]) == "frozen_opt_out"
    assert deck.spectator_update_mode_for(deck.geometry[3]) == "frozen_non_active_ref"
    assert deck.spectator_update_mode_for(deck.geometry[4]) == "frozen_no_equivalents"

    # Deck-wide frozen opt-out overrides Ni2
    deck.control.spectator_update = "frozen"
    assert deck.spectator_update_mode_for(deck.geometry[1]) == "frozen_opt_out"
