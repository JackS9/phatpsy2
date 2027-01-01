"""Stage 5 tests: Spectator-atom equivalence super-cycle showcase (R12 Option A).

Covers:
1. Spin-resolved embedded MC-PDFT algebraic closed-shell parity (< 1e-12) and
   exact electron integration on Ni2 SZ super-cycle (56.0e, E_pdft < E_vb).
2. Schema validation, provenance.where_ran, frozen_baseline preservation,
   super_cycle history, full_cluster_virial_ratio, and DeltaE_super consistency
   across bulk_ni_showcase.json, ni100_slab_showcase.json, and co_ni100_showcase.json.
3. Exported exact-28.000000e Ni SZ EmbeddedAtomState round-trip checks
   (both EmbeddedAtomState.to_initial_orbitals and FrozenEnvironmentAtom.from_embedded_state).
4. Companion science-only super-cycle YAML decks parse cleanly.
5. Updated TM-C2 compromise wording across all three showcase datasets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phatpsy.embedding import FrozenEnvironmentAtom
from phatpsy.localized_vb import atom_basis
from phatpsy.mc_pdft import STO6GAOEvaluator, eval_density_and_ontop_on_points
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.showcase_dataset import validate_showcase_dataset
from phatpsy.state import EmbeddedAtomState
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_DIR = REPO_ROOT / "data" / "showcase"
STATES_DIR = SHOWCASE_DIR / "states"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_spin_resolved_mc_pdft_closed_shell_parity() -> None:
    basis = atom_basis((0.0, 0.0, 0.0), "He", "SZ") + atom_basis((0.0, 0.0, 2.5), "He", "SZ")
    ao_eval = STO6GAOEvaluator(basis, n_prim=6)
    rng = np.random.default_rng(42)
    coords = rng.normal(size=(24, 3))
    C_env = np.zeros((len(basis), 1))
    C_env[0, 0] = 0.9
    Ci = np.zeros((len(basis), 1))
    Ci[1, 0] = 0.8
    Ca = np.zeros((len(basis), 0))
    dm1 = np.zeros((0, 0))
    dm2 = np.zeros((0, 0, 0, 0))

    ref = eval_density_and_ontop_on_points(
        ao_eval, coords, np.hstack([C_env, Ci]), Ca, dm1, dm2, need_grad_pi=True
    )
    sp = eval_density_and_ontop_on_points(
        ao_eval,
        coords,
        Ci,
        Ca,
        dm1,
        dm2,
        need_grad_pi=True,
        env_spin_channels=(C_env, np.array([1.0]), C_env, np.array([1.0])),
    )
    for key in ("rho", "grad_rho", "pi", "grad_pi"):
        assert np.max(np.abs(ref[key] - sp[key])) < 1.0e-12


def test_ni2_super_cycle_mc_pdft_exact_electron_count() -> None:
    dk = CalculationDeck(
        title="Ni2 SZ super-cycle MC-PDFT regression",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis="SZ",
            mc_pdft_functional="ftpbe",
            mc_pdft_grid_level=4,
            mc_pdft_slab_mode="s1",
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
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
    )
    res = run_localized_vb(dk, quiet=True)
    mp = res["mc_pdft"]
    assert abs(float(mp["n_elec_integrated"]) - 56.0) < 0.05
    assert float(mp["energy_ha"]) < float(res["total_energy"])
    assert res["spectator_super_cycle"]["spin_resolved_spectators"] is True
    assert res["spectator_super_cycle"]["converged"] is True
    assert abs(float(res["full_cluster_virial_ratio"]) - 2.0) < 0.01


def test_spin_resolved_oo_mc_pdft_rejected() -> None:
    dk = CalculationDeck(
        title="Ni2 SZ super-cycle OO-MC-PDFT guard",
        net_spin=2,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis="SZ",
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            mc_pdft_slab_mode="s1",
            max_super_cycles=2,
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
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=False, clamped=True, equivalent_to="Ni1"),
        ],
    )
    # Stage M6 (R9b): spin-resolved OO-MC-PDFT is now supported (no NotImplementedError).
    res = run_localized_vb(dk, quiet=True)
    assert "mc_pdft" in res
    assert "orbital_optimization" in res["mc_pdft"]
    oo_meta = res["mc_pdft"]["orbital_optimization"]
    assert np.isfinite(float(res["mc_pdft"]["energy_ha"]))
    assert float(oo_meta["e_pdft_final_ha"]) <= float(oo_meta["e_pdft_0_ha"]) + 1.0e-10


@pytest.mark.parametrize(
    "state_name",
    ("ni_bulk_super_cycle_sz.json", "ni100_slab_surface_super_cycle_sz.json"),
)
def test_exported_ni_sz_states_round_trip_exact_28e(state_name: str) -> None:
    path = STATES_DIR / state_name
    assert path.is_file()
    raw = _load_json(path)
    assert len(raw["orbitals"]) == 15
    assert isinstance(raw["orbitals"][0]["coefficients"][0], list)
    assert len(raw["orbitals"][0]["coefficients"][0]) == 4

    eas = EmbeddedAtomState.from_dict(raw)
    inits = eas.to_initial_orbitals()
    assert len(inits) == 15

    env = FrozenEnvironmentAtom.from_embedded_state(str(path), (0.0, 0.0, 0.0), basis_name="SZ")
    _, wa, _, wb = env.spin_channels()
    assert abs(float(np.sum(wa)) - 15.0) <= 1.0e-5
    assert abs(float(np.sum(wb)) - 13.0) <= 1.0e-5
    assert abs(float(np.sum(wa) + np.sum(wb)) - 28.0) <= 1.0e-5


@pytest.mark.parametrize(
    "yaml_name,expected_n_eq",
    (
        ("Ni13_bulk_super_cycle_localized_vb.yaml", 12),
        ("Ni100_slab_super_cycle_localized_vb.yaml", 8),
    ),
)
def test_companion_super_cycle_yaml_decks_parse(yaml_name: str, expected_n_eq: int) -> None:
    dk = CalculationDeck.from_yaml(REPO_ROOT / "examples" / yaml_name)
    assert dk.has_super_cycle_spectators() is True
    eq_atoms = [a for a in dk.geometry if a.equivalent_to is not None]
    assert len(eq_atoms) == expected_n_eq
    for a in eq_atoms:
        assert a.is_active is False


def test_bulk_ni_super_cycle_showcase_dataset() -> None:
    data = _load_json(SHOWCASE_DIR / "bulk_ni_showcase.json")
    assert validate_showcase_dataset(data) == []
    prov = data["provenance"]
    assert "where_ran" in prov
    rungs = {r["rung_id"]: r for r in data["rungs"]}

    # Existing frozen baseline rungs labeled cleanly (exclude additive super-cycle and multi-config rungs)
    frozen = [r for r in data["rungs"] if not r["rung_id"].startswith(("sc_", "mc_ni"))]
    assert len(frozen) == 10
    for r in frozen:
        assert r["observables"]["spectator_treatment"] == "frozen_baseline"

    # Super-cycle rungs present, converged, physically sound
    for rid in ("sc_l0_strict_1c_sz", "sc_lvb_szp_mixed", "sc_mc_pdft_szp_mixed"):
        obs = rungs[rid]["observables"]
        assert obs["spectator_treatment"] == "super_cycle"
        assert obs["eda"]["sum_rule_passed"] is True
        assert abs(obs["full_cluster_virial_ratio"] - 2.0) < 0.01
        sc = obs["super_cycle"]
        assert sc["variational_status"] == "non_variational_outer_fixed_point"
        assert sc["outer_cycles"] == len(sc["history"])
        assert sc["spin_resolved_spectators"] is True
    assert rungs["sc_l0_strict_1c_sz"]["observables"]["super_cycle"]["min_projection_overlap"] == 1.0
    assert (
        rungs["sc_mc_pdft_szp_mixed"]["observables"]["total_energy_ha"]
        < rungs["sc_lvb_szp_mixed"]["observables"]["total_energy_ha"]
    )

    # DeltaE_super pricing consistency
    for row in prov["super_cycle_pricing"]["comparisons"]:
        e_f = rungs[row["frozen_baseline_rung_id"]]["observables"]["total_energy_ha"]
        e_s = rungs[row["super_cycle_rung_id"]]["observables"]["total_energy_ha"]
        assert abs((e_s - e_f) - row["delta_e_super_ha"]) <= 1.0e-5
    tm_c2 = next(c for c in prov["compromise_register"] if c["id"] == "TM-C2")
    assert "super-cycle" in tm_c2["compromise"].lower()


def test_ni100_slab_super_cycle_showcase_dataset() -> None:
    data = _load_json(SHOWCASE_DIR / "ni100_slab_showcase.json")
    assert validate_showcase_dataset(data) == []
    prov = data["provenance"]
    assert "where_ran" in prov
    rungs = {r["rung_id"]: r for r in data["rungs"]}

    frozen = [r for r in data["rungs"] if not r["rung_id"].startswith("sc_")]
    assert len(frozen) == 12
    for r in frozen:
        assert r["observables"]["spectator_treatment"] == "frozen_baseline"

    for rid in ("sc_l0_strict_1c_sz", "sc_mc_pdft_sz"):
        obs = rungs[rid]["observables"]
        assert obs["spectator_treatment"] == "super_cycle"
        assert obs["eda"]["sum_rule_passed"] is True
        assert abs(obs["full_cluster_virial_ratio"] - 2.0) < 0.01
        sc = obs["super_cycle"]
        assert sc["variational_status"] == "non_variational_outer_fixed_point"
        assert sc["outer_cycles"] == len(sc["history"])
    assert (
        rungs["sc_mc_pdft_sz"]["observables"]["total_energy_ha"]
        < rungs["sc_l0_strict_1c_sz"]["observables"]["total_energy_ha"]
    )
    assert prov["super_cycle_pricing"]["exported_surface_state"]["total_electrons"] == 28.0
    for row in prov["super_cycle_pricing"]["comparisons"]:
        e_f = rungs[row["frozen_baseline_rung_id"]]["observables"]["total_energy_ha"]
        e_s = rungs[row["super_cycle_rung_id"]]["observables"]["total_energy_ha"]
        assert abs((e_s - e_f) - row["delta_e_super_ha"]) <= 1.0e-5
    tm_c2 = next(c for c in prov["compromise_register"] if c["id"] == "TM-C2")
    assert "super-cycle" in tm_c2["compromise"].lower()


def test_co_ni100_clean_seeded_showcase_dataset() -> None:
    data = _load_json(SHOWCASE_DIR / "co_ni100_showcase.json")
    assert validate_showcase_dataset(data) == []
    prov = data["provenance"]
    assert "where_ran" in prov
    rungs = {r["rung_id"]: r for r in data["rungs"]}

    frozen = [r for r in data["rungs"] if not r["rung_id"].startswith("sc_clean_seeded_")]
    assert len(frozen) == 34
    for r in frozen:
        assert r["observables"]["spectator_treatment"] == "frozen_baseline"

    for site in ("top", "bridge", "hollow"):
        for prefix in ("sc_clean_seeded_lvb_sz", "sc_clean_seeded_mc_pdft_sz"):
            rid = f"{prefix}_{site}"
            obs = rungs[rid]["observables"]
            assert obs["spectator_treatment"] == "clean_slab_seeded_frozen"
            assert obs["spectator_states_matched_to_clean_slab"] is True
            assert obs["super_cycle"]["mode"] == "frozen_opt_out"
            assert obs["eda"]["sum_rule_passed"] is True
            assert abs(obs["full_cluster_virial_ratio"] - 2.0) < 0.01
        assert (
            rungs[f"sc_clean_seeded_mc_pdft_sz_{site}"]["observables"]["total_energy_ha"]
            < rungs[f"sc_clean_seeded_lvb_sz_{site}"]["observables"]["total_energy_ha"]
        )

    pricing = prov["super_cycle_pricing"]
    assert "clean_slab_json_parity" in pricing
    assert abs(pricing["clean_slab_json_parity"]["env_total_electrons"] - 324.0) <= 1.0e-5
    for row in pricing["comparisons"]:
        assert abs((row["e_ads_clean_seeded_kcal_mol"] - row["e_ads_frozen_kcal_mol"]) - row["delta_e_ads_super_kcal_mol"]) <= 0.01
    tm_c2 = next(c for c in prov["compromise_register"] if c["id"] == "TM-C2")
    assert "super-cycle" in tm_c2["compromise"].lower()
