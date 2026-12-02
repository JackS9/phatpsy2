"""Selecting the model-potential exponent set per element (`elements: <sym>: potential_exponents`).

These are plumbing and validation tests: they check that a requested exponent set is validated,
written to the deck, applied only to the requested element, never mutates the shared basis
library, and reaches the Fortran core with the documented scaling. They make no claim about which
exponent set is physically best (see ROADMAP.md).
"""

import numpy as np
import pytest

from phatpsy.basis import get_element_basis
from phatpsy.builder import build_diatomic
from phatpsy.driver import PhatpsyDriver
from phatpsy.schema import CalculationDeck, ElementConfig

ZSCALE = 1.12956  # engine default model-potential length scale: ZSCALE * Z**(1/3) (src/atomic.f90)
EXPONENTS = [0.45, 0.9, 1.8, 3.6, 7.2]


def _co_deck(**elements):
    deck = build_diatomic("C", "O", 2.132, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr")
    deck.control.pk_scale = 1.0
    deck.control.max_cycles = 6
    for sym, cfg in elements.items():
        deck.elements[sym] = cfg
    return deck


def _element_block(text, symbol):
    """Lines of the &BASDIM/&ELEM header and basis block belonging to one element."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if f"LATOM='{symbol}'" in l)
    # BASDIM precedes ELEM by two lines; the block runs until the first &ATOM namelist
    first = start - 4
    stop = next(i for i in range(start, len(lines)) if lines[i].strip().startswith("&ATOM"))
    return lines[first:stop]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(potential_exponents=[1.0]), "between 2 and 19"),
        (dict(potential_exponents=list(np.linspace(0.1, 5.0, 20))), "between 2 and 19"),
        (dict(potential_exponents=[0.5, -1.0]), "finite and > 0"),
        (dict(potential_exponents=[0.5, 0.0]), "finite and > 0"),
        (dict(potential_exponents=[0.5, float("nan")]), "finite and > 0"),
        (dict(potential_exponents=[0.5, 0.5]), "distinct"),
        (dict(potential_exponents=[0.5, 1.0], potential_exponent_scale=0.0), "scale"),
        (dict(potential_exponent_scale=1.0), "only applies together"),
    ],
)
def test_invalid_exponent_requests_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ElementConfig(symbol="C", **kwargs)


def test_element_config_round_trips_through_dict():
    cfg = ElementConfig(symbol="C", potential_exponents=EXPONENTS, potential_exponent_scale=1.0)
    again = ElementConfig.from_dict(cfg.to_dict())
    assert again.potential_exponents == EXPONENTS
    assert again.potential_exponent_scale == 1.0
    assert "potential_exponents" not in ElementConfig(symbol="C").to_dict()


def test_exponents_round_trip_through_yaml():
    deck = _co_deck(C=ElementConfig(symbol="C", potential_exponents=EXPONENTS))
    reloaded = CalculationDeck.from_yaml(deck.to_yaml())
    assert reloaded.elements["C"].potential_exponents == EXPONENTS


def test_default_decks_are_unchanged():
    # D4 (2026-12-01, Decision 2C amended by D3 & D4):
    # - Adopted heavy atoms {C, N, O, F} default to free_2exp (QTFPOT=F, NVTERM=3, RSCALE=1.000000).
    # - Hydrogen stays on built-in TFEXP (QTFPOT=T, NVTERM=5, 0.150) per D3.
    # - All other elements without an adopted fitted entry (e.g. Li, Na, Ni, Ag) default to
    #   et_beta_2.0 (QTFPOT=F, NVTERM=6, RSCALE=1.000000, zeta_k = 0.45 * rscale(Z) * 2^k).
    co_text = _co_deck().to_stdin_text()
    assert co_text.count("QTFPOT=F") == 2
    assert co_text.count("RSCALE=1.000000") == 2
    assert co_text.count("NVTERM=3") == 2

    lih_text = build_diatomic("Li", "H", 3.015, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr").to_stdin_text()
    li_block = "\n".join(_element_block(lih_text, "Li"))
    h_block = "\n".join(_element_block(lih_text, "H"))
    assert "NVTERM=6" in li_block
    assert "QTFPOT=F" in li_block
    assert "RSCALE=1.000000" in li_block
    li_rscale = ZSCALE * (3.0 ** (1.0 / 3.0))
    for k in range(5):
        assert f"{round(0.45 * li_rscale * (2.0 ** k), 6):10.6f}" in li_block
    assert "NVTERM=5" in h_block
    assert "QTFPOT=T" in h_block
    assert "  0  0   0.150" in h_block

    # Non-fitted element (Na, Z=11) also receives the et_beta_2.0 fallback
    from phatpsy.builder import build_molecule
    na_text = build_molecule([("Na", [0.0, 0.0, 0.0], "up")], basis="DZ", net_spin=1, units="bohr").to_stdin_text()
    na_block = "\n".join(_element_block(na_text, "Na"))
    assert "NVTERM=6" in na_block
    assert "QTFPOT=F" in na_block
    assert "RSCALE=1.000000" in na_block
    na_rscale = ZSCALE * (11.0 ** (1.0 / 3.0))
    for k in range(5):
        assert f"{round(0.45 * na_rscale * (2.0 ** k), 6):10.6f}" in na_block


def test_selected_exponents_apply_to_the_requested_element_only():
    # Stage 5 (2026-12-01, Decision 2C / D3): C gets the user override (NVTERM=6, Z-scaled);
    # untouched O keeps its heavy-atom free_2exp default (NVTERM=3, RSCALE=1.000000).
    text = _co_deck(C=ElementConfig(symbol="C", potential_exponents=EXPONENTS)).to_stdin_text()
    carbon = "\n".join(_element_block(text, "C"))
    oxygen = "\n".join(_element_block(text, "O"))
    assert f"NVTERM={len(EXPONENTS) + 1}" in carbon
    assert "QTFPOT=F" in carbon
    assert "RSCALE" not in carbon  # default Z-based scale is kept
    assert "0.150" not in carbon
    for e in EXPONENTS:
        assert f"{e:10.6f}" in carbon
    # Oxygen keeps its Decision 2C free_2exp default (2 exponentials + 1/r => NVTERM=3)
    assert "NVTERM=3" in oxygen
    assert "QTFPOT=F" in oxygen
    assert "RSCALE=1.000000" in oxygen


def test_absolute_scale_is_written_as_rscale():
    text = _co_deck(
        C=ElementConfig(symbol="C", potential_exponents=EXPONENTS, potential_exponent_scale=1.0)
    ).to_stdin_text()
    assert "RSCALE=1.000000" in "\n".join(_element_block(text, "C"))


def test_shared_basis_library_is_not_mutated():
    # Stage 5 (2026-12-01, Decision 2C / D3): overriding C exponents must never mutate the
    # shared library ElementData; a fresh CO deck still emits C's default NVTERM=3 free_2exp.
    before = get_element_basis("C", "DZ")
    nvterm, terms = before.nvterm, list(before.model_potential_terms)
    _co_deck(C=ElementConfig(symbol="C", potential_exponents=EXPONENTS)).to_stdin_text()
    after = get_element_basis("C", "DZ")
    assert after.nvterm == nvterm
    assert list(after.model_potential_terms) == terms
    assert _co_deck().to_stdin_text().count("NVTERM=3") == 2


def _vexp(result, atom_id):
    return np.array(result["embedded_atoms"][atom_id].model_potential["vexp"])


def test_selected_exponents_reach_the_core_with_the_default_z_scale():
    # Stage 5 (2026-12-01, Decision 2C / D3): C receives the user Z-scaled set (len 6),
    # while untouched O retains its 2-exponential free_2exp default (len 3).
    deck = _co_deck(C=ElementConfig(symbol="C", potential_exponents=EXPONENTS))
    res = PhatpsyDriver(quiet=True).run_deck(deck)
    vexp_c = _vexp(res, "C1")
    assert len(vexp_c) == len(EXPONENTS) + 1
    assert vexp_c[0] == 0.0  # the 1/r point-charge term
    assert vexp_c[1:] == pytest.approx(np.array(EXPONENTS) * ZSCALE * 6 ** (1.0 / 3.0), rel=1e-5)
    # Oxygen is untouched: it keeps its 3-term free_2exp default [0.0, 1.920199, 22.860796]
    assert len(_vexp(res, "O2")) == 3


def test_absolute_scale_reaches_the_core_unscaled():
    deck = _co_deck(C=ElementConfig(symbol="C", potential_exponents=[1.5, 6.0, 12.0], potential_exponent_scale=1.0))
    res = PhatpsyDriver(quiet=True).run_deck(deck)
    assert _vexp(res, "C1") == pytest.approx([0.0, 1.5, 6.0, 12.0], rel=1e-5)


def test_screening_residual_calculator_analytic_hydrogen_and_monotonicity():
    """Non-circular invariant test for the Stage 4 screening residual calculator.

    For an exact hydrogen 1s(zeta=1.0) density, Poisson's equation gives the
    analytic screening function S_exact(r) = (1 + r) * exp(-2*r). Verify that:
      1. The radial-grid Poisson integrator reproduces the analytic S_exact(r)
         and unit integrated charge Q(R_max) = 1.0.
      2. Convex simplex weights satisfy w_k in [0, 1] and sum(w_k) = 1.
      3. Free 2-exponential fitting is strictly deterministic and strictly
         lowers weighted S(r) RMS relative to the built-in Thomas-Fermi default.
    """
    from tools.diagnose_screening_fit import compute_exact_screening_and_fit
    from tools.run_exponent_study import (
        _exact_atomic_density_on_log_grid,
        fit_free_exponents,
        rscale_for_z,
    )

    na = np.array([1], dtype=np.int32)
    la = np.array([0], dtype=np.int32)
    etaa = np.array([1.0], dtype=np.float64)
    P_tot = np.array([[1.0]], dtype=np.float64)
    sumocc = 1.0

    rg, _h, s_exact, wt = _exact_atomic_density_on_log_grid(na, la, etaa, P_tot, sumocc)
    s_analytic = (1.0 + rg) * np.exp(-2.0 * rg)
    # 400-point logarithmic trapezoidal rule (h ~ 0.0323) has O(h^2) error ~ 6e-5
    assert np.max(np.abs(s_exact - s_analytic)) < 1.0e-4

    # Default TF exponents for H (TFEXP * rscale(1) + 0.150 * rscale(1))
    rscale_h = rscale_for_z(1)
    vexp_tf = np.array([0.0, 0.4835, 1.2423, 3.5200, 0.1500], dtype=np.float64) * rscale_h
    fit_tf = compute_exact_screening_and_fit(na, la, etaa, P_tot, sumocc, vexp_tf)
    assert fit_tf["charge_norm_error"] < 1.0e-6
    w_tf = np.asarray(fit_tf["weights_python"])
    assert np.all(w_tf >= -1.0e-12) and np.sum(w_tf) == pytest.approx(1.0, abs=1.0e-10)

    # Free 2-exponential fit must be deterministic, valid, and strictly lower RMS
    z1 = fit_free_exponents(rg, s_exact, wt, 2, z=1)
    z2 = fit_free_exponents(rg, s_exact, wt, 2, z=1)
    assert z1 == z2
    assert len(z1) == 2 and 0.0 < z1[0] < z1[1]
    fit_free = compute_exact_screening_and_fit(
        na, la, etaa, P_tot, sumocc, np.array([0.0] + z1, dtype=np.float64)
    )
    assert fit_free["weighted_rms"] < fit_tf["weighted_rms"]


def test_committed_stage4_exponent_study_artifact_schema():
    """Verify the committed Stage 4 exponent study artifact covers all required systems."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "data" / "diagnostics" / "exponent_study.json"
    assert path.exists(), "Stage 4 exponent_study.json artifact missing"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["elements"] == ["H", "Li", "C", "N", "O", "F", "Ni", "Ag"]
    assert data["adopted_free_2exp_elements"] == ["C", "N", "O", "F"]
    expected_cands = {"default_tf", "et_beta_1.8", "et_beta_2.0", "et_beta_2.2", "free_2exp", "free_3exp"}
    assert set(data["candidates"].keys()) == expected_cands
    assert set(data["coulomb_summary"].keys()) == expected_cands
    mols = {row["molecule"] for row in data["molecular_scf"]}
    assert mols == {"H2", "HF", "H2O", "N2", "CO", "NO"}
    # Every candidate's non-bonded Coulomb error must be finite and non-negative
    for cs in data["coulomb_summary"].values():
        assert cs["max_nonbonded_abs_err_ha"] >= 0.0
        assert cs["max_atomic_s_rms"] >= 0.0


