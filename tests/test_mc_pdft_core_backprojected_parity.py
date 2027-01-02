"""Oracle regression tests for core-only exact_backprojected MC-PDFT / CMS-PDFT / OO-MC-PDFT.

Guards against the non-spectator core-density drop bug where decks with
``spectator_atoms == []`` and ``core_embedding="exact_backprojected"`` fell through
to non-embedded ``evaluate_mc_pdft`` / ``evaluate_cms_pdft`` / ``optimize_mc_pdft_orbitals``
and dropped frozen noble-gas core densities (e.g. integrating 10.21e for 14e CO,
11.21e for 15e NO, 10.03e for 28e Ni1, shifting energies by -4.4 to -9.5 eV).

All tests compare ``core_embedding="exact_backprojected"`` directly against the
independent ``core_embedding="all_electron"`` oracle on the same geometry, basis,
and active space.
"""

from __future__ import annotations

import pytest

from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import LocalizedVBDriver, build_surface_plaquette_vb_specs


def _co_atoms(r_co: float = 2.132) -> list[AtomConfig]:
    return [
        AtomConfig(id="C1", element="C", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, r_co]),
    ]


def _no_atoms(r_no: float = 2.1747) -> list[AtomConfig]:
    return [
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, r_no]),
    ]


def _ni_atoms() -> list[AtomConfig]:
    return [AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0])]


def _no_specs(include_cores: bool) -> list[dict]:
    specs: list[dict] = []
    if include_cores:
        specs.append({"role": "inactive", "atoms": ["N1"]})
        specs.append({"role": "inactive", "atoms": ["O1"]})
    specs.extend([
        {"role": "inactive", "atoms": ["N1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
    ])
    return specs


def _make_deck(
    atoms: list[AtomConfig],
    specs: list[dict],
    *,
    net_spin: int,
    core_embedding: str,
    basis: str = "SZ",
    functional: str = "ftpbe",
    slab_mode: str | None = None,
    grid_level: int = 3,
    integral_backend: str = "sto_ng",
    ms_method: str | None = None,
    state_weights: list[float] | None = None,
    optimize_orbitals: bool = False,
    opt_max_iter: int = 60,
    opt_gtol: float = 1.0e-5,
) -> CalculationDeck:
    ctrl_kwargs = dict(
        method="masked_vb",
        vb_wavefunction="cas",
        basis=basis,
        domain_mode="custom",
        core_embedding=core_embedding,
        environment_embedding="none",
        integral_backend=integral_backend,
        sto_ng_primitives=6,
        mask_hops=0,
        vb_orbital_specs=specs,
        mc_pdft_functional=functional,
        mc_pdft_slab_mode=slab_mode,
        mc_pdft_grid_level=grid_level,
        max_cycles=200,
        convergence=1.0e-7,
        vb_orbital_grad_tol=1.0e-7,
    )
    if ms_method is not None:
        ctrl_kwargs["mc_pdft_ms_method"] = ms_method
    if state_weights is not None:
        ctrl_kwargs["state_weights"] = state_weights
    if optimize_orbitals:
        ctrl_kwargs["mc_pdft_optimize_orbitals"] = True
        ctrl_kwargs["mc_pdft_opt_max_iter"] = opt_max_iter
        ctrl_kwargs["mc_pdft_opt_gtol"] = opt_gtol
    return CalculationDeck(
        title=f"{''.join(a.element for a in atoms)} {basis} {core_embedding} {functional}",
        net_spin=net_spin,
        control=ControlConfig.localized_vb(**ctrl_kwargs),
        geometry=atoms,
    )


@pytest.mark.parametrize(
    "label,atoms_fn,specs_fn,net_spin,n_total,basis,functional,slab_mode",
    [
        ("CO_SZ_ftpbe_none", _co_atoms, lambda inc: build_surface_plaquette_vb_specs(_co_atoms(), include_cores=inc), 0, 14.0, "SZ", "ftpbe", None),
        ("CO_SZ_ftpbe_s1", _co_atoms, lambda inc: build_surface_plaquette_vb_specs(_co_atoms(), include_cores=inc), 0, 14.0, "SZ", "ftpbe", "s1"),
        ("CO_SZ_tpbe_none", _co_atoms, lambda inc: build_surface_plaquette_vb_specs(_co_atoms(), include_cores=inc), 0, 14.0, "SZ", "tpbe", None),
        ("CO_DZP_ftpbe_none", _co_atoms, lambda inc: build_surface_plaquette_vb_specs(_co_atoms(), include_cores=inc), 0, 14.0, "DZP", "ftpbe", None),
        ("NO_SZ_ftpbe_none", _no_atoms, _no_specs, 1, 15.0, "SZ", "ftpbe", None),
        ("Ni1_SZ_ftpbe_none", _ni_atoms, lambda inc: build_surface_plaquette_vb_specs(_ni_atoms(), include_cores=inc), 2, 28.0, "SZ", "ftpbe", None),
    ],
)
def test_single_point_mc_pdft_core_backprojected_matches_all_electron(
    label: str,
    atoms_fn,
    specs_fn,
    net_spin: int,
    n_total: float,
    basis: str,
    functional: str,
    slab_mode: str | None,
) -> None:
    drv = LocalizedVBDriver()
    res_bp = drv.run_deck(
        _make_deck(
            atoms_fn(),
            specs_fn(False),
            net_spin=net_spin,
            core_embedding="exact_backprojected",
            basis=basis,
            functional=functional,
            slab_mode=slab_mode,
        ),
        quiet=True,
    )
    res_ae = drv.run_deck(
        _make_deck(
            atoms_fn(),
            specs_fn(True),
            net_spin=net_spin,
            core_embedding="all_electron",
            basis=basis,
            functional=functional,
            slab_mode=None,
        ),
        quiet=True,
    )

    mp_bp = res_bp["mc_pdft"]
    mp_ae = res_ae["mc_pdft"]
    assert "energy_ha" in mp_bp, f"{label}: expected flat mc_pdft dict, got keys {list(mp_bp.keys())}"
    assert abs(mp_bp["n_elec_integrated"] - n_total) < 1.0e-3, (
        f"{label}: expected {n_total} integrated electrons, got {mp_bp['n_elec_integrated']}"
    )
    assert abs(mp_bp["energy_ha"] - mp_ae["energy_ha"]) < 5.0e-3, (
        f"{label}: MC-PDFT mismatch BP={mp_bp['energy_ha']:.6f} vs AE={mp_ae['energy_ha']:.6f}"
    )
    assert abs(mp_bp["e_ot_ha"] - mp_ae["e_ot_ha"]) < 5.0e-2, (
        f"{label}: E_ot mismatch BP={mp_bp['e_ot_ha']:.6f} vs AE={mp_ae['e_ot_ha']:.6f}"
    )


def test_cms_pdft_core_backprojected_matches_all_electron() -> None:
    drv = LocalizedVBDriver()
    res_bp = drv.run_deck(
        _make_deck(
            _no_atoms(),
            _no_specs(False),
            net_spin=1,
            core_embedding="exact_backprojected",
            basis="SZ",
            functional="ftpbe",
            slab_mode=None,
            ms_method="cms",
            state_weights=[0.5, 0.5],
        ),
        quiet=True,
    )
    res_ae = drv.run_deck(
        _make_deck(
            _no_atoms(),
            _no_specs(True),
            net_spin=1,
            core_embedding="all_electron",
            basis="SZ",
            functional="ftpbe",
            slab_mode=None,
            ms_method="cms",
            state_weights=[0.5, 0.5],
        ),
        quiet=True,
    )

    cms_bp = res_bp["ms_pdft"]
    cms_ae = res_ae["ms_pdft"]
    assert "root_energies_ha" in cms_bp, f"Expected flat ms_pdft dict, got keys {list(cms_bp.keys())}"
    assert len(cms_bp["root_energies_ha"]) == 2
    assert len(cms_bp["intermediate_states"]) == 2
    for idx, st_bp in enumerate(cms_bp["intermediate_states"]):
        assert abs(st_bp["n_elec_integrated"] - 15.0) < 1.0e-3, (
            f"CMS state {idx}: expected 15.0 electrons, got {st_bp['n_elec_integrated']}"
        )
    for idx, (e_bp, e_ae) in enumerate(zip(cms_bp["root_energies_ha"], cms_ae["root_energies_ha"])):
        assert abs(e_bp - e_ae) < 5.0e-3, (
            f"CMS eigenvalue {idx} mismatch BP={e_bp:.6f} vs AE={e_ae:.6f}"
        )


def test_oo_mc_pdft_core_backprojected_matches_all_electron() -> None:
    drv = LocalizedVBDriver()
    res_unrel = drv.run_deck(
        _make_deck(
            _co_atoms(),
            build_surface_plaquette_vb_specs(_co_atoms(), include_cores=False),
            net_spin=0,
            core_embedding="exact_backprojected",
            basis="SZ",
            functional="ftpbe",
            grid_level=3,
        ),
        quiet=True,
    )
    res_bp = drv.run_deck(
        _make_deck(
            _co_atoms(),
            build_surface_plaquette_vb_specs(_co_atoms(), include_cores=False),
            net_spin=0,
            core_embedding="exact_backprojected",
            basis="SZ",
            functional="ftpbe",
            grid_level=3,
            optimize_orbitals=True,
            opt_max_iter=60,
            opt_gtol=1.0e-5,
        ),
        quiet=True,
    )
    res_ae = drv.run_deck(
        _make_deck(
            _co_atoms(),
            build_surface_plaquette_vb_specs(_co_atoms(), include_cores=True),
            net_spin=0,
            core_embedding="all_electron",
            basis="SZ",
            functional="ftpbe",
            grid_level=3,
            optimize_orbitals=True,
            opt_max_iter=60,
            opt_gtol=1.0e-5,
        ),
        quiet=True,
    )

    mp_bp = res_bp["mc_pdft"]
    oo_bp = mp_bp["orbital_optimization"]
    oo_ae = res_ae["mc_pdft"]["orbital_optimization"]
    assert oo_bp["converged"] is True
    assert abs(mp_bp["n_elec_integrated"] - 14.0) < 1.0e-3
    assert abs(oo_bp["e_pdft_0_ha"] - res_unrel["mc_pdft"]["energy_ha"]) < 1.0e-7
    assert abs(oo_bp["e_pdft_final_ha"] - oo_ae["e_pdft_final_ha"]) < 5.0e-3


def test_single_point_mc_pdft_core_backprojected_non_sto_ng_one_center() -> None:
    drv = LocalizedVBDriver()
    res_bp = drv.run_deck(
        _make_deck(
            _ni_atoms(),
            build_surface_plaquette_vb_specs(_ni_atoms(), include_cores=False),
            net_spin=2,
            core_embedding="exact_backprojected",
            basis="SZ",
            functional="ftpbe",
            integral_backend="prolate",
        ),
        quiet=True,
    )
    res_ae = drv.run_deck(
        _make_deck(
            _ni_atoms(),
            build_surface_plaquette_vb_specs(_ni_atoms(), include_cores=True),
            net_spin=2,
            core_embedding="all_electron",
            basis="SZ",
            functional="ftpbe",
            integral_backend="prolate",
        ),
        quiet=True,
    )

    mp_bp = res_bp["mc_pdft"]
    mp_ae = res_ae["mc_pdft"]
    assert "energy_ha" in mp_bp
    assert abs(mp_bp["n_elec_integrated"] - 28.0) < 1.0e-3
    assert abs(mp_bp["energy_ha"] - mp_ae["energy_ha"]) < 5.0e-3
