# tests/test_tm_stage_b_benchmarks_decks.py
"""Stage B PR1 unit tests: TM literature benchmarks, CO+AFM plaquette builder,
canonical science-only localized-VB TM decks, and periodic-vs-cluster honesty admonition.
"""

from pathlib import Path
import json
import numpy as np
import pytest
import yaml

from phatpsy.schema import AtomConfig, CalculationDeck
from phatpsy.vb_driver import (
    build_surface_plaquette_vb_specs,
    recommended_plaquette_net_spin,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"
EXAMPLES_DIR = REPO_ROOT / "examples"
PERIODIC_DOC_PATH = REPO_ROOT / "docs" / "user" / "python" / "periodic-systems.md"

TM_CANONICAL_DECKS = (
    "Ni13_bulk_localized_vb.yaml",
    "Ni100_slab_localized_vb.yaml",
    "CO_Ni100_top_localized_vb.yaml",
    "CO_Ni100_bridge_localized_vb.yaml",
    "CO_Ni100_hollow_localized_vb.yaml",
)


def test_tm_experimental_benchmarks_burned_down():
    """Bulk_Ni, Ni100_Slab, and CO_on_Ni100 have primary citations, uncertainties/status, and theta/T definitions."""
    data = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    systems = data["systems"]

    for name in ("Bulk_Ni", "Ni100_Slab", "CO_on_Ni100"):
        assert name in systems, f"Missing {name} in experimental_benchmarks.json"
        obs = systems[name].get("observables", {})
        assert obs, f"{name} has empty observables"
        for obs_name, entry in obs.items():
            assert entry.get("status") in {"verified", "sourced_no_uncertainty_in_compilation"}, (
                f"{name}.{obs_name} still unverified: {entry.get('status')!r}"
            )
            assert entry.get("source"), f"{name}.{obs_name} missing source"
            assert entry.get("definition"), f"{name}.{obs_name} missing definition"
            assert "temperature_k" in entry, f"{name}.{obs_name} missing temperature_k"
            if entry["status"] == "verified":
                assert entry.get("uncertainty") is not None, (
                    f"{name}.{obs_name} marked verified with null uncertainty"
                )

    # Bulk_Ni required observables
    bulk_obs = systems["Bulk_Ni"]["observables"]
    for key in (
        "lattice_constant_bohr",
        "lattice_constant_0k_zpe_corrected_bohr",
        "cohesive_energy_ev_atom",
        "magnetic_moment_bohr_magneton",
    ):
        assert key in bulk_obs

    # Ni100_Slab required observables
    slab_obs = systems["Ni100_Slab"]["observables"]
    for key in (
        "surface_energy_100_j_m2",
        "work_function_ev",
        "interlayer_relaxation_d12_percent",
    ):
        assert key in slab_obs

    # CO_on_Ni100 required observables + atop/bridge/hollow sites + coverage/T
    co_sys = systems["CO_on_Ni100"]
    assert set(co_sys["sites"].keys()) >= {"atop", "bridge", "hollow"}
    assert co_sys["sites"]["atop"]["preferred_experimentally"] is True
    assert co_sys["sites"]["bridge"]["preferred_experimentally"] is False
    assert co_sys["sites"]["hollow"]["preferred_experimentally"] is False

    co_obs = co_sys["observables"]
    for key in (
        "adsorption_energy_kcal_mol",
        "d_ni_c_atop_angstrom",
        "d_c_o_atop_angstrom",
        "co_stretch_frequency_atop_singleton_cm",
        "co_frequency_shift_cm",
        "co_stretch_frequency_bridge_cm",
        "co_stretch_frequency_hollow_cm",
    ):
        assert key in co_obs
        assert "coverage_ml" in co_obs[key]
        assert "site" in co_obs[key]


def test_plaquette_builder_co_and_afm_generalization():
    """build_surface_plaquette_vb_specs and recommended_plaquette_net_spin support CO and AFM while preserving NO."""
    # 1. Isolated gas CO (CAS(2e,3o) with 5sigma active, net_spin=0)
    co_gas = [
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 2.132]),
    ]
    specs_co_gas = build_surface_plaquette_vb_specs(co_gas)
    assert sum(1 for s in specs_co_gas if s["role"] == "inactive") == 4
    assert sum(1 for s in specs_co_gas if s["role"] == "active") == 3
    assert recommended_plaquette_net_spin(co_gas, spin_ordering="fm") == 0

    # 2. CO on Ni1 (CAS(4e,5o) FM net_spin=2; AFM invalid for k=1)
    co_ni1 = [
        AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 3.307]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.480]),
    ]
    specs_co_ni1 = build_surface_plaquette_vb_specs(co_ni1)
    assert sum(1 for s in specs_co_ni1 if s["role"] == "inactive") == 8
    assert sum(1 for s in specs_co_ni1 if s["role"] == "active") == 5
    assert recommended_plaquette_net_spin(co_ni1, spin_ordering="fm") == 2
    with pytest.raises(ValueError, match="at least 2 active Ni"):
        build_surface_plaquette_vb_specs(co_ni1, spin_ordering="afm")
    with pytest.raises(ValueError, match="at least 2 active Ni"):
        recommended_plaquette_net_spin(co_ni1, spin_ordering="afm")

    # 3. Clean Ni2: FM vs AFM share identical spatial domains (CAS(4e,4o)); net_spin 4 vs 0
    ni2 = [
        AtomConfig(id="Ni1", element="Ni", xyz=[2.355, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni2", element="Ni", xyz=[-2.355, 0.0, 0.0], active=True, fixed=True),
    ]
    specs_ni2_fm = build_surface_plaquette_vb_specs(ni2, spin_ordering="fm")
    specs_ni2_afm = build_surface_plaquette_vb_specs(ni2, spin_ordering="afm")
    assert specs_ni2_fm == specs_ni2_afm
    assert sum(1 for s in specs_ni2_fm if s["role"] == "inactive") == 8
    assert sum(1 for s in specs_ni2_fm if s["role"] == "active") == 4
    assert recommended_plaquette_net_spin(ni2, spin_ordering="fm") == 4
    assert recommended_plaquette_net_spin(ni2, spin_ordering="afm") == 0

    # 4. CO on Ni4/Ni9: default co_5sigma_active=True -> CAS(10e,11o); False -> CAS(8e,10o)
    deck_co_top = CalculationDeck.from_yaml(EXAMPLES_DIR / "CO_Ni100_top_localized_vb.yaml")
    specs_fm = build_surface_plaquette_vb_specs(deck_co_top, spin_ordering="fm")
    specs_afm = build_surface_plaquette_vb_specs(deck_co_top, spin_ordering="afm")
    assert specs_fm == specs_afm
    assert sum(1 for s in specs_fm if s["role"] == "inactive") == 20
    assert sum(1 for s in specs_fm if s["role"] == "active") == 11
    assert recommended_plaquette_net_spin(deck_co_top, spin_ordering="fm") == 8
    assert recommended_plaquette_net_spin(deck_co_top, spin_ordering="afm") == 0

    specs_5s_inact = build_surface_plaquette_vb_specs(deck_co_top, co_5sigma_active=False)
    assert sum(1 for s in specs_5s_inact if s["role"] == "inactive") == 21
    assert sum(1 for s in specs_5s_inact if s["role"] == "active") == 10

    # 5. Backward compatibility: NO on Ni4/Ni9 unchanged (CAS(9e,10o), FM net_spin=7, AFM net_spin=1)
    deck_no_hollow = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_hollow_Ndown.yaml")
    specs_no = build_surface_plaquette_vb_specs(deck_no_hollow)
    assert specs_no == deck_no_hollow.control.vb_orbital_specs
    assert recommended_plaquette_net_spin(deck_no_hollow, spin_ordering="fm") == 7
    assert recommended_plaquette_net_spin(deck_no_hollow, spin_ordering="afm") == 1

    # 6. Invalid spin_ordering rejected
    with pytest.raises(ValueError, match="Unsupported spin_ordering"):
        build_surface_plaquette_vb_specs(ni2, spin_ordering="ferrimagnetic")


@pytest.mark.parametrize("filename", TM_CANONICAL_DECKS)
def test_canonical_tm_decks_science_only_and_roundtrip(filename, tmp_path):
    """Canonical TM decks are science-only, use exact_backprojected, and match the plaquette builder."""
    path = EXAMPLES_DIR / filename
    assert path.is_file(), f"Missing canonical deck {filename}"

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "physical_net_spin" not in raw
    assert "elements" not in raw
    ctrl_raw = raw["control"]
    for forbidden in ("default_basis", "max_cycles", "convergence", "vb_wavefunction", "sto_ng_primitives"):
        assert forbidden not in ctrl_raw, f"{filename} should omit default/tuning key control.{forbidden}"
    for atom in raw["geometry"]:
        # active: true is load-bearing when fixed: true (schema.py is_active), redundant when unfixed
        if not atom.get("fixed"):
            assert atom.get("active") is not True, f"{filename} has redundant active: true on unfixed {atom.get('id')}"
        assert "basis" not in atom, f"{filename} has redundant per-atom basis on {atom.get('id')}"

    deck = CalculationDeck.from_yaml(path)
    assert deck.control.method == "masked_vb"
    assert deck.control.domain_mode == "custom"
    assert deck.control.core_embedding == "exact_backprojected"
    assert deck.control.environment_embedding == "exact_backprojected"
    assert deck.control.integral_backend == "sto_ng"
    assert deck.control.spin_unrestricted is False

    # Matches builder exactly
    assert deck.control.vb_orbital_specs == build_surface_plaquette_vb_specs(deck)
    assert deck.net_spin == recommended_plaquette_net_spin(deck, spin_ordering="fm")

    # YAML round-trip preserves geometry, net_spin, and specs
    rt_path = tmp_path / filename
    deck.to_yaml(rt_path)
    rt = CalculationDeck.from_yaml(rt_path)
    assert rt.net_spin == deck.net_spin
    assert len(rt.geometry) == len(deck.geometry)
    assert rt.control.vb_orbital_specs == deck.control.vb_orbital_specs


def test_canonical_tm_deck_geometries_match_fcc_and_flagship():
    """Ni13 is an exact FCC cuboctahedron; Ni100/CO decks inherit the exact NO/Ni4/Ni9 plaquette."""
    # Bulk Ni13 cuboctahedron: 1 active Ni1 + 12 spectators all at R_NN = 4.710 Bohr
    ni13 = CalculationDeck.from_yaml(EXAMPLES_DIR / "Ni13_bulk_localized_vb.yaml")
    active_ni13 = [a for a in ni13.geometry if a.is_active]
    spec_ni13 = [a for a in ni13.geometry if not a.is_active]
    assert len(active_ni13) == 1
    assert len(spec_ni13) == 12
    origin = np.array(active_ni13[0].xyz, dtype=float)
    for spec in spec_ni13:
        dist = float(np.linalg.norm(np.array(spec.xyz, dtype=float) - origin))
        assert abs(dist - 4.710) < 1.0e-3

    # Ni4/Ni9 plaquette coordinates match flagship NO_Ni100_hollow_Ndown.yaml byte-for-byte
    no_ref = CalculationDeck.from_yaml(EXAMPLES_DIR / "NO_Ni100_hollow_Ndown.yaml")
    ref_ni = {a.id: (tuple(a.xyz), a.is_active) for a in no_ref.geometry if a.element == "Ni"}
    assert len(ref_ni) == 13

    for fname in (
        "Ni100_slab_localized_vb.yaml",
        "CO_Ni100_top_localized_vb.yaml",
        "CO_Ni100_bridge_localized_vb.yaml",
        "CO_Ni100_hollow_localized_vb.yaml",
    ):
        dk = CalculationDeck.from_yaml(EXAMPLES_DIR / fname)
        dk_ni = {a.id: (tuple(a.xyz), a.is_active) for a in dk.geometry if a.element == "Ni"}
        assert dk_ni == ref_ni, f"Ni4/Ni9 geometry mismatch in {fname}"

    # Verify CO site lateral placement and free adsorbate coordinates
    expected_xy = {
        "CO_Ni100_top_localized_vb.yaml": (2.355, 2.355),
        "CO_Ni100_bridge_localized_vb.yaml": (0.0, 2.355),
        "CO_Ni100_hollow_localized_vb.yaml": (0.0, 0.0),
    }
    for fname, (ex, ey) in expected_xy.items():
        dk = CalculationDeck.from_yaml(EXAMPLES_DIR / fname)
        c_atom = next(a for a in dk.geometry if a.element == "C")
        o_atom = next(a for a in dk.geometry if a.element == "O")
        assert c_atom.fixed is False and o_atom.fixed is False
        assert np.allclose(c_atom.xyz[:2], [ex, ey], atol=1e-6)
        assert np.allclose(o_atom.xyz[:2], [ex, ey], atol=1e-6)
        r_co = float(o_atom.xyz[2] - c_atom.xyz[2])
        assert 2.10 <= r_co <= 2.25


def test_periodic_systems_doc_has_cluster_honesty_admonition():
    """docs/user/python/periodic-systems.md explicitly discloses open-BC finite-cluster solvers."""
    text = PERIODIC_DOC_PATH.read_text(encoding="utf-8")
    assert '!!! warning "Finite-Cluster & Embedded-Plaquette Solvers Only' in text
    assert "open boundary conditions" in text
    assert "periodic boundary conditions (PBC)" in text
    assert "Ewald summation" in text
