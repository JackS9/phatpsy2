"""Tests for ``vb_orbital_specs`` precedence, auto-CAS determinant guardrails, and setup logging."""
from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from phatpsy.api.routes_stage2 import VBRequest
from phatpsy.cli import main as cli_main
from phatpsy.presets import apply_preset
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import (
    DEFAULT_MAX_AUTO_CAS_DETERMINANTS,
    LocalizedVBDriver,
    cas_determinant_count,
    resolve_vb_orbital_specs,
    run_localized_vb,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EO_YAML = REPO_ROOT / "examples" / "EO_localized_vb.yaml"


def _h2o_sz_deck(
    *,
    vb_orbital_specs=None,
    allow_large_auto_cas: bool = False,
    max_auto_cas_determinants: int = DEFAULT_MAX_AUTO_CAS_DETERMINANTS,
) -> CalculationDeck:
    ctrl = ControlConfig.localized_vb(
        method="masked_vb",
        basis="SZ",
        domain_mode="bond_local",
        core_embedding="all_electron",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=vb_orbital_specs,
        allow_large_auto_cas=allow_large_auto_cas,
        max_auto_cas_determinants=max_auto_cas_determinants,
        max_cycles=80,
        convergence=1.0e-6,
    )
    geom = [
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.2216], basis="SZ"),
        AtomConfig(id="H1", element="H", xyz=[0.0, 1.4309, -0.8863], basis="SZ"),
        AtomConfig(id="H2", element="H", xyz=[0.0, -1.4309, -0.8863], basis="SZ"),
    ]
    return CalculationDeck(title="H2O SZ guardrail test", geometry=geom, control=ctrl)


def test_eo_none_arg_uses_deck_cas44() -> None:
    """Passing vb_orbital_specs=None must keep EO's deck CAS(4e,4o) specs and be bit-identical."""
    deck = apply_preset(
        CalculationDeck.from_yaml(EO_YAML),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    resolved_specs, source = resolve_vb_orbital_specs(deck, None)
    assert source == "deck"
    assert resolved_specs is not None
    assert len(resolved_specs) == 14

    s_default = run_localized_vb(deck, quiet=True)
    s_none = run_localized_vb(deck, quiet=True, vb_orbital_specs=None)
    s_drv = LocalizedVBDriver(quiet=True).run_deck(deck, vb_orbital_specs=None)

    expected_info = {
        "n_electrons": 4,
        "n_orbitals": 4,
        "n_alpha": 2,
        "n_beta": 2,
        "n_inactive": 10,
        "n_determinants": 36,
        "source": "deck",
    }
    assert s_default["vb_active_space"] == expected_info
    assert s_none["vb_active_space"] == expected_info
    assert s_drv["vb_active_space"] == expected_info
    assert s_default["vb_roles"] == s_none["vb_roles"] == s_drv["vb_roles"]
    assert s_default["vb_domain_masks"] == s_none["vb_domain_masks"] == s_drv["vb_domain_masks"]
    assert s_default["vb_nelec_act"] == s_none["vb_nelec_act"] == s_drv["vb_nelec_act"]
    assert s_default["converged"] is True
    assert s_none["converged"] is True
    assert s_drv["converged"] is True
    assert abs(float(s_none["total_energy"]) - float(s_default["total_energy"])) <= 1e-12
    assert abs(float(s_drv["total_energy"]) - float(s_default["total_energy"])) <= 1e-12


def test_eo_no_deck_specs_raises_guardrail_before_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset EO vb_orbital_specs infers CAS(14e,14o) (~11.78M dets) and stops before CI allocation."""
    deck = apply_preset(
        CalculationDeck.from_yaml(EO_YAML),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    deck.control.vb_orbital_specs = None

    def _forbid_ci(*args, **kwargs):
        raise AssertionError("MaskedVB / CI allocation must not execute when guardrail trips")

    monkeypatch.setattr("phatpsy.vb_driver.MaskedVB", _forbid_ci)

    with pytest.raises(ValueError) as excinfo:
        run_localized_vb(deck, quiet=True)

    msg = str(excinfo.value)
    assert "CAS(14e,14o)" in msg
    assert "11,778,624" in msg
    assert "1,000,000" in msg
    assert "examples/EO_localized_vb.yaml" in msg
    assert "allow_large_auto_cas" in msg


def test_precedence_explicit_overrides_deck_and_empty_rejected() -> None:
    """Explicit vb_orbital_specs overrides deck specs; empty specs always raise ValueError."""
    # All-electron H2O has 10 electrons total:
    # - deck_specs: 4 inactive + 2 active => CAS(2e,2o) (4 determinants)
    # - explicit_specs: 3 inactive + 4 active => CAS(4e,4o) (36 determinants)
    deck_specs = [
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["O1", "H1"]},
        {"role": "active", "atoms": ["O1", "H2"]},
        {"role": "active", "atoms": ["O1", "H2"]},
    ]
    explicit_specs = [
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "active", "atoms": ["O1", "H1"]},
        {"role": "active", "atoms": ["O1", "H2"]},
        {"role": "active", "atoms": ["O1", "H1"]},
        {"role": "active", "atoms": ["O1", "H2"]},
    ]
    deck = _h2o_sz_deck(vb_orbital_specs=deck_specs)

    _, src_deck = resolve_vb_orbital_specs(deck, None)
    _, src_exp = resolve_vb_orbital_specs(deck, explicit_specs)
    assert src_deck == "deck"
    assert src_exp == "explicit"

    s_deck = run_localized_vb(deck, quiet=True, vb_orbital_specs=None)
    s_exp = run_localized_vb(deck, quiet=True, vb_orbital_specs=explicit_specs)
    assert s_deck["vb_active_space"]["source"] == "deck"
    assert s_deck["vb_active_space"]["n_orbitals"] == 2
    assert s_deck["vb_active_space"]["n_electrons"] == 2
    assert s_deck["vb_active_space"]["n_determinants"] == 4

    assert s_exp["vb_active_space"]["source"] == "explicit"
    assert s_exp["vb_active_space"]["n_orbitals"] == 4
    assert s_exp["vb_active_space"]["n_electrons"] == 4
    assert s_exp["vb_active_space"]["n_determinants"] == cas_determinant_count(4, 2, 2)

    with pytest.raises(ValueError, match="non-empty"):
        resolve_vb_orbital_specs(deck, [])
    with pytest.raises(ValueError, match="non-empty"):
        ControlConfig(vb_orbital_specs=[])
    deck.control.vb_orbital_specs = []
    with pytest.raises(ValueError, match="non-empty"):
        run_localized_vb(deck, quiet=True)


def test_override_flag_proceeds_on_small_case_and_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit override bypasses a low determinant guardrail cleanly and stays bit-identical."""
    baseline = run_localized_vb(_h2o_sz_deck(), quiet=True)
    assert baseline["vb_active_space"]["source"] == "auto"
    assert baseline["vb_active_space"]["n_electrons"] == 4
    assert baseline["vb_active_space"]["n_orbitals"] == 4
    assert baseline["vb_active_space"]["n_determinants"] == 36

    # Without override, ceiling=10 blocks H2O CAS(4e,4o) (36 dets) before CI allocation.
    blocked_deck = _h2o_sz_deck(max_auto_cas_determinants=10, allow_large_auto_cas=False)
    with patch("phatpsy.vb_driver.MaskedVB", side_effect=AssertionError("CI must not allocate")):
        with pytest.raises(ValueError) as excinfo:
            run_localized_vb(blocked_deck, quiet=True)
    assert "CAS(4e,4o)" in str(excinfo.value)
    assert "36" in str(excinfo.value)

    # Passing allow_large_auto_cas=False explicitly also remains blocked.
    with pytest.raises(ValueError, match="CAS\\(4e,4o\\)"):
        run_localized_vb(blocked_deck, quiet=True, allow_large_auto_cas=False)

    # With allow_large_auto_cas=True (either in deck.control or via kwarg), it proceeds cleanly.
    allowed_deck = _h2o_sz_deck(max_auto_cas_determinants=10, allow_large_auto_cas=True)
    s_ctrl = run_localized_vb(allowed_deck, quiet=True)
    s_kw = run_localized_vb(blocked_deck, quiet=True, allow_large_auto_cas=True)

    assert abs(float(s_ctrl["total_energy"]) - float(baseline["total_energy"])) == 0.0
    assert abs(float(s_kw["total_energy"]) - float(baseline["total_energy"])) == 0.0


def test_active_space_logged_and_printed_at_setup(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Active space (n_e, n_o, dets, source) is logged at setup and printed when quiet=False."""
    with caplog.at_level(logging.INFO, logger="phatpsy.vb_driver"):
        run_localized_vb(_h2o_sz_deck(), quiet=True)
    out_q = capsys.readouterr().out
    assert out_q == ""
    assert any(
        "LocalizedVB active space: CAS(4e,4o)" in rec.message
        and "determinants=36" in rec.message
        and "source=auto" in rec.message
        for rec in caplog.records
    )

    caplog.clear()
    eo_deck = apply_preset(
        CalculationDeck.from_yaml(EO_YAML),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    with caplog.at_level(logging.INFO, logger="phatpsy.vb_driver"):
        run_localized_vb(eo_deck, quiet=False)
    out_loud = capsys.readouterr().out
    assert "LocalizedVB active space: CAS(4e,4o)" in out_loud
    assert "determinants=36" in out_loud
    assert "source=deck" in out_loud


def test_schema_cli_rest_parity_and_yaml_bit_identity(tmp_path: Path) -> None:
    """Schema omits default guardrail fields, round-trips custom values, and CLI/REST expose parity."""
    c_def = ControlConfig.localized_vb(basis="SZ")
    d_def = c_def.to_dict()
    assert "allow_large_auto_cas" not in d_def
    assert "max_auto_cas_determinants" not in d_def

    deck_custom = _h2o_sz_deck(allow_large_auto_cas=True, max_auto_cas_determinants=500)
    yaml_text = deck_custom.to_yaml()
    assert "allow_large_auto_cas: true" in yaml_text
    assert "max_auto_cas_determinants: 500" in yaml_text
    deck_rt = CalculationDeck.from_yaml(yaml_text)
    assert deck_rt.control.allow_large_auto_cas is True
    assert deck_rt.control.max_auto_cas_determinants == 500

    for bad in (0, -5, True):
        with pytest.raises(ValueError, match="max_auto_cas_determinants"):
            ControlConfig(max_auto_cas_determinants=bad)

    # CLI flags propagate into localized VB run and human output displays Active Space.
    yaml_path = tmp_path / "h2o.yaml"
    deck_blocked = _h2o_sz_deck(allow_large_auto_cas=False, max_auto_cas_determinants=10)
    deck_blocked.to_yaml(yaml_path)

    with pytest.raises(ValueError, match="CAS\\(4e,4o\\)"):
        cli_main(["vb", str(yaml_path)])

    rc = cli_main(["vb", str(yaml_path), "--allow-large-auto-cas", "--max-auto-cas-determinants", "20"])
    assert rc == 0

    # REST request model carries parity fields and validates positive ceiling.
    req = VBRequest(
        deck=deck_rt.to_dict(),
        allow_large_auto_cas=True,
        max_auto_cas_determinants=250,
    )
    assert req.allow_large_auto_cas is True
    assert req.max_auto_cas_determinants == 250
    with pytest.raises(Exception):
        VBRequest(deck=deck_rt.to_dict(), max_auto_cas_determinants=0)
