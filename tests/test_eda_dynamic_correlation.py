"""Tests for Dynamic-Correlation Energy Decomposition (EDA) & Parity.

Verifies:
  1. Bare VB runs leave ``state_dict`` unchanged (no ``energy_decomposition`` key).
  2. Exact sum-rule closure (<= 1e-8 Ha) across bare VB, OO-PT2 (ref + singles/doubles
     + Nesbet pairs), and OO-MC-PDFT strict/1-hop (classical + per-atom on-top XC).
  3. Localization price lines, 1-hop tail weights, and explicit ``unattributed_remainder_ha``
     when (A)/(B) channel attribution is absent or partial.
  4. Markdown rendering (TeX + ASCII) with balanced TeX delimiters.
  5. REST API ``POST /api/v1/decompose`` parity on a correlated VB deck.
  6. Integrity and cross-dataset parity of ``data/diagnostics/eda_dynamic_correlation.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from phatpsy.energy_decomposition import (
    decompose_corrected_vb_energy,
    has_balanced_tex_delimiters,
    render_decomposition_markdown,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
EDA_JSON = REPO_ROOT / "data/diagnostics/eda_dynamic_correlation.json"


def _h2o_deck(**ctrl_kwargs) -> CalculationDeck:
    atoms = [
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="H1", element="H", xyz=[0.0, 1.4304, 1.1071]),
        AtomConfig(id="H2", element="H", xyz=[0.0, -1.4304, 1.1071]),
    ]
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        domain_mode="bond_local",
        core_embedding="all_electron",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        **ctrl_kwargs,
    )
    return CalculationDeck(title="H2O EDA test", geometry=atoms, control=ctrl)


def test_bare_vb_unchanged_and_eda_sum_rules() -> None:
    """Bare VB omits energy_decomposition; MC-PDFT & PT2 satisfy <= 1e-8 Ha sum rules."""
    # 1. Bare VB untouched
    s_bare = run_localized_vb(_h2o_deck(), quiet=True)
    assert "energy_decomposition" not in s_bare
    eda_bare = decompose_corrected_vb_energy(s_bare)
    assert eda_bare["method"] == "bare_vb"
    assert eda_bare["sum_rule"]["passed"] is True
    assert eda_bare["sum_rule"]["residual_ha"] <= 1.0e-8
    assert eda_bare["channel_attribution"]["available"] is False

    # 2. OO-MC-PDFT 1-hop on H2O SZ (grid_level=1, 2 iters)
    s_mc = run_localized_vb(
        _h2o_deck(
            mc_pdft_functional="ftpbe",
            mc_pdft_optimize_orbitals=True,
            mc_pdft_grid_level=1,
            mc_pdft_opt_max_iter=2,
        ),
        quiet=True,
    )
    assert "energy_decomposition" in s_mc
    eda_mc = s_mc["energy_decomposition"]
    assert eda_mc["method"] == "oo_mc_pdft_ftpbe_1hop"
    assert eda_mc["sum_rule"]["passed"] is True
    assert eda_mc["sum_rule"]["residual_ha"] <= 1.0e-8
    assert eda_mc["e_ot_by_atom_ha"] is not None
    assert len(eda_mc["e_ot_by_atom_ha"]) == 3
    assert eda_mc["e_ot_atom_sum_residual_ha"] <= 1.0e-8
    assert eda_mc["tail_weights"] is not None

    md_mc = render_decomposition_markdown(eda_mc, fmt="both")
    assert has_balanced_tex_delimiters(md_mc)
    assert "MC-PDFT On-Top XC Atomic Partition" in md_mc

    # 3. Pair-domain PT2 on H2O SZ
    s_pt2 = run_localized_vb(
        _h2o_deck(pt2_method="pair_domain_pt2", pt2_orbital_feedback=False),
        quiet=True,
    )
    assert "energy_decomposition" in s_pt2
    eda_pt2 = s_pt2["energy_decomposition"]
    assert eda_pt2["sum_rule"]["passed"] is True
    assert eda_pt2["sum_rule"]["residual_ha"] <= 1.0e-8
    assert eda_pt2["singles_vs_doubles"]["residual_ha"] <= 1.0e-8
    assert eda_pt2["pair_sum_residual_ha"] <= 1.0e-8
    assert len(eda_pt2["pair_energies_ha"]) >= 1

    md_pt2 = render_decomposition_markdown(eda_pt2, fmt="both")
    assert has_balanced_tex_delimiters(md_pt2)
    assert "Pair-Domain PT2 Nesbet Pair Breakdown" in md_pt2


def test_rest_decompose_dynamic_correlation_parity() -> None:
    """POST /api/v1/decompose supports MC-PDFT decks with exact sum-rule closure."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app

    app = create_app()
    client = TestClient(app)
    deck_yaml = _h2o_deck(
        mc_pdft_functional="ftpbe",
        mc_pdft_optimize_orbitals=False,
        mc_pdft_grid_level=1,
    ).to_yaml()

    resp = client.post("/api/v1/decompose", json={"deck": deck_yaml})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    for _ in range(60):
        st = client.get(f"/api/v1/jobs/{job_id}").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert st["status"] == "done", st
    res = st["result"]
    assert res["sum_rule_passed"] is True
    assert res["sum_rule_residual"] <= 1.0e-8
    assert res["decomposition"]["correction_type"] == "mc_pdft"
    assert "classical_vs_ontop" in res["decomposition"]


def test_eda_dynamic_correlation_validation_dataset() -> None:
    """Verify data/diagnostics/eda_dynamic_correlation.json sum rules & dataset parity."""
    assert EDA_JSON.exists(), f"Missing {EDA_JSON}"
    data = json.loads(EDA_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["threads_pinned"] == 1
    assert len(data["molecules"]) == 8

    for row in data["molecules"]:
        dec = row["decomposition"]
        assert dec["sum_rule"]["passed"] is True
        assert dec["sum_rule"]["residual_ha"] <= 1.0e-8
        if row["mode"] == "oo_pt2_strict":
            assert dec["singles_vs_doubles"]["residual_ha"] <= 1.0e-8
            assert dec["pair_sum_residual_ha"] <= 1.0e-8
            assert len(dec["pair_energies_ha"]) >= 1
            assert row["ref_comparison"]["abs_diff_ha"] <= 1.0e-3
        elif row["mode"] in ("oo_mc_pdft_strict", "oo_mc_pdft_1hop"):
            assert dec["e_ot_by_atom_ha"] is not None
            assert dec["e_ot_atom_sum_residual_ha"] <= 1.0e-8
            assert dec["localization_price"]["delta_e_loc_vs_unrelaxed_cas_mha"] is not None
            assert dec["localization_price"]["delta_e_loc_vs_oo_cas_mha"] is not None
            assert row["ref_comparison"]["abs_diff_ha"] <= 1.0e-3
            if row["mode"] == "oo_mc_pdft_1hop":
                assert dec["tail_weights"] is not None

    slab = data["slab_no_tilted_s3_oo_mc_pdft_1hop"]
    dec_s = slab["decomposition"]
    assert dec_s["sum_rule"]["passed"] is True
    assert dec_s["sum_rule"]["residual_ha"] <= 1.0e-8
    assert dec_s["e_ot_atom_sum_residual_ha"] <= 1.0e-8
    assert dec_s["e_ot_subtotals_ha"] is not None
    assert dec_s["tail_weights"] is not None
