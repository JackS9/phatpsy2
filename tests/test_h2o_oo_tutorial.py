"""Scientific, C1-guardrail, and live-regeneration tests for the Rung 4 H2O OO tutorial.

Mechanism-backed tolerances (Accelerate vs. OpenBLAS at THREADS=1):
  - Energy (bare MaskedVB, unrelaxed MC-PDFT, OO-PT2): 1e-5 Ha
    (iterative orbital-optimization stopping precision + cross-BLAS rounding).
  - Virial ratio (-V/T), dipole (D), per-NOON, orbital rotation (rad): 1e-4
    (propagated orbital-coefficient sensitivity from 1e-8 energy convergence).
  - Live active NOON trace conservation (sum == 4.0): max(1e-12, 128 * eps * 4.0)
    (magnitude-scaled ULP floor for exact 1-RDM trace conservation).
  - Mask integrity (mask_leakage): exact 0.0 (structural AO-mask projection).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from phatpsy.presets import apply_preset
from phatpsy.schema import CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
DECK_PATH = REPO_ROOT / "examples" / "H2O_localized_vb.yaml"
PRESTASH_PATH = REPO_ROOT / "data" / "diagnostics" / "notebook_03_h2o_prestash.json"

ENERGY_TOL_HA = 1.0e-5
PROP_TOL = 1.0e-4
NOON_TRACE_ULP_TOL = max(1.0e-12, 128.0 * sys.float_info.epsilon * 4.0)


def test_h2o_prestash_schema_and_physical_invariants() -> None:
    assert PRESTASH_PATH.is_file()
    data = json.loads(PRESTASH_PATH.read_text(encoding="utf-8"))

    assert data["artifact_role"] == "notebook_demonstration_stash"
    assert data["notebook"] == "03_H2O_water.ipynb"
    tols = data["provenance"]["tolerances"]
    assert tols["energy_ha"] == pytest.approx(ENERGY_TOL_HA)
    assert tols["virial_ratio"] == pytest.approx(PROP_TOL)
    assert tols["dipole_debye"] == pytest.approx(PROP_TOL)
    assert tols["orbital_rotation_rad"] == pytest.approx(PROP_TOL)

    c17 = data["cells"]["17"]
    reg = c17["regime_comparison_ha"]
    assert reg["strict_1c"] > reg["bond_local"] > reg["delocalized"]

    c19 = data["cells"]["19"]
    assert c19["deck"] == "examples/H2O_localized_vb.yaml"
    assert c19["active_space"] == "CAS(4e,4o)"

    b = c19["bare_masked_vb"]
    noons = b["active_noons"]
    assert len(noons) == 4
    assert all(0.0 <= n <= 2.0 for n in noons)
    assert abs(sum(noons) - 4.0) < 1.0e-5
    assert abs(b["virial_ratio"] - 2.0) <= 0.05

    # Interpretability and safety invariants across all OO rows
    assert c19["oo_mc_pdft_strict"]["mask_leakage"] == 0.0
    assert c19["oo_mc_pdft_strict"]["mask_hops"] == 0
    assert c19["oo_mc_pdft_one_hop"]["mask_leakage"] == 0.0
    assert c19["oo_mc_pdft_one_hop"]["mask_hops"] == 1
    tw = c19["oo_mc_pdft_one_hop"]["tail_weights"]
    assert tw["mean_tail_weight_active"] <= tw["locality_budget_threshold"]
    assert tw["conjugated_pi_delocalization_warning"] is False

    pt2 = c19["oo_pt2_tier1"]
    assert pt2["mask_leakage"] == 0.0
    assert pt2["mask_hops"] == 0
    assert pt2["stop_reason"] == "ref_rise_guard"
    assert pt2["delta_e_ref_mha"] <= 50.0


def test_h2o_c1_mutual_exclusion_and_oo_pt2_one_hop_guardrail() -> None:
    # C1 contract: MC-PDFT and PT2 are mutually exclusive alternatives, never summed
    with pytest.raises(ValueError, match="C1"):
        ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            mc_pdft_functional="ftpbe",
            pt2_method="pair_domain_pt2",
        )

    # OO-PT2 cannot be paired with mask_hops=1
    with pytest.raises(ValueError):
        ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            pt2_method="pair_domain_pt2",
            pt2_orbital_feedback=True,
            mask_hops=1,
        )


def test_h2o_live_bare_and_unrelaxed_mcpdft_reproduce_prestash() -> None:
    stash = json.loads(PRESTASH_PATH.read_text(encoding="utf-8"))["cells"]["19"]
    base_deck = CalculationDeck.from_yaml(DECK_PATH)
    deck = apply_preset(base_deck, "lvb_dz", extra_overrides={"core_embedding": "all_electron"}).deck

    # 1. Bare MaskedVB (bond_local, DZ/STO-6G)
    st_bare = run_localized_vb(deck, quiet=True)
    b = stash["bare_masked_vb"]
    assert abs(float(st_bare["total_energy"]) - b["energy_ha"]) < ENERGY_TOL_HA
    assert abs(float(st_bare["virial_ratio"]) - b["virial_ratio"]) < PROP_TOL
    assert abs(float(st_bare["dipole_moment_debye"]) - b["dipole_debye"]) < PROP_TOL

    live_noons = [float(x) for x in st_bare["active_natural_occupations"]]
    assert abs(sum(live_noons) - 4.0) < NOON_TRACE_ULP_TOL
    for live_n, ref_n in zip(live_noons, b["active_noons"]):
        assert abs(live_n - ref_n) < PROP_TOL

    # 2. Unrelaxed MC-PDFT (ftPBE, grid_level=4, mask_hops=0)
    d_pdft = copy.deepcopy(deck)
    d_pdft.control.mc_pdft_functional = "ftpbe"
    d_pdft.control.mc_pdft_grid_level = 4
    d_pdft.control.mask_hops = 0
    st_pdft = run_localized_vb(d_pdft, quiet=True)
    pu = stash["unrelaxed_mc_pdft_ftpbe"]
    assert abs(float(st_pdft["mc_pdft"]["energy_ha"]) - pu["energy_ha"]) < ENERGY_TOL_HA
    assert abs(float(st_pdft["mc_pdft"]["e_ot_ha"]) - pu["e_ot_ha"]) < ENERGY_TOL_HA


def test_h2o_live_oo_pt2_reproduces_prestash() -> None:
    stash = json.loads(PRESTASH_PATH.read_text(encoding="utf-8"))["cells"]["19"]
    q1 = stash["oo_pt2_tier1"]

    base_deck = CalculationDeck.from_yaml(DECK_PATH)
    deck = apply_preset(base_deck, "lvb_dz", extra_overrides={"core_embedding": "all_electron"}).deck
    deck.control.pt2_method = "pair_domain_pt2"
    deck.control.pt2_orbital_feedback = True
    deck.control.pt2_max_ref_rise_ha = 0.05
    deck.control.mask_hops = None

    st_pt2 = run_localized_vb(deck, quiet=True)
    p_oo = st_pt2["pair_domain_pt2"]
    fb = p_oo["orbital_feedback"]

    assert st_pt2["mask_hops"] == 0
    assert abs(float(p_oo["e_tot_ha"]) - q1["e_tot_ha"]) < ENERGY_TOL_HA
    assert fb["stop_reason"] == "ref_rise_guard"
    assert float(fb["delta_e_ref_mha"]) <= 50.0 + 1.0e-3
    assert float(fb["drift_metrics"]["mask_leakage"]) == 0.0
    assert abs(float(fb["drift_metrics"]["max_orb_rotation_rad"]) - q1["max_orb_rotation_rad"]) < PROP_TOL
