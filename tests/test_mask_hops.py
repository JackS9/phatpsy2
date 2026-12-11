"""Tests for 1-Hop Mask Mode (``mask_hops``), Pairing Restriction, Tail Reporting, and Validation.

Covers Jack's Dec 10, 2026 rulings:
  1. ``mask_hops`` config (0=strict, 1=1-hop, None=auto: 1 for OO-MC-PDFT, 0 elsewhere)
     across YAML, Python API, CLI, and REST API; strict results bit-identical.
  2. Pairing restriction: ``mask_hops=1`` with ``pt2_orbital_feedback=True`` raises
     ``ValueError`` (Python/YAML/CLI) and HTTP ``400`` ``MASK_HOPS_PT2_CONFLICT`` (REST).
  3. Tail-weight reporting (mean/max valence and active) on every 1-hop run.
  4. Conjugated-pi delocalization flag & warning when ``mean_tail_weight_active > 0.15``.
  5. Integrity of ``data/diagnostics/mask_hops_validation.json``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from phatpsy.correlation_remainder import HARTREE_TO_KCAL
from phatpsy.mask_expansion import (
    LOCALITY_BUDGET_ACTIVE_TAIL_WARN,
    compute_lowdin_tail_weights,
    resolve_effective_mask_hops,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_JSON = REPO_ROOT / "data/diagnostics/mask_hops_validation.json"
DIAG_1HOP_JSON = REPO_ROOT / "data/diagnostics/sd_vb_1hop_diagnostic.json"


def _h2o_deck(*, mask_hops=None, mc_pdft_functional=None, mc_pdft_oo=False) -> CalculationDeck:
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
        mask_hops=mask_hops,
        mc_pdft_functional=mc_pdft_functional,
        mc_pdft_optimize_orbitals=mc_pdft_oo,
        mc_pdft_grid_level=1,
        mc_pdft_opt_max_iter=3,
    )
    return CalculationDeck(title="H2O mask_hops test", geometry=atoms, control=ctrl)


def test_ruling1_mask_hops_defaults_and_yaml_roundtrip() -> None:
    """Ruling 1: default 1 for OO-MC-PDFT, 0 elsewhere; YAML round-trip exact."""
    assert resolve_effective_mask_hops(None, mc_pdft_optimize_orbitals=False, pt2_orbital_feedback=False) == 0
    assert resolve_effective_mask_hops(None, mc_pdft_optimize_orbitals=True, pt2_orbital_feedback=False) == 1
    assert resolve_effective_mask_hops(0, mc_pdft_optimize_orbitals=True, pt2_orbital_feedback=False) == 0
    assert resolve_effective_mask_hops(1, mc_pdft_optimize_orbitals=False, pt2_orbital_feedback=False) == 1

    # ControlConfig defaults
    c_bare = ControlConfig()
    assert c_bare.mask_hops is None
    assert c_bare.effective_mask_hops == 0
    assert "mask_hops" not in c_bare.to_dict()

    c_oo = ControlConfig(mc_pdft_functional="ftpbe", mc_pdft_optimize_orbitals=True)
    assert c_oo.mask_hops is None
    assert c_oo.effective_mask_hops == 1

    c_pt2 = ControlConfig(pt2_method="pair_domain_pt2", pt2_orbital_feedback=True)
    assert c_pt2.mask_hops is None
    assert c_pt2.effective_mask_hops == 0

    # YAML round-trip with explicit mask_hops=0 and mask_hops=1
    import yaml
    for mh in (0, 1):
        d = _h2o_deck(mask_hops=mh)
        d_rt = CalculationDeck.from_dict(yaml.safe_load(d.to_yaml()))
        assert d_rt.control.mask_hops == mh
        assert d_rt.control.effective_mask_hops == mh

    with pytest.raises(ValueError, match="mask_hops"):
        ControlConfig(mask_hops=2)


def test_ruling2_pairing_restriction_python_and_rest() -> None:
    """Ruling 2: mask_hops=1 + pt2_orbital_feedback=True raises ValueError / HTTP 400."""
    with pytest.raises(ValueError, match="Mask-hops pairing conflict"):
        resolve_effective_mask_hops(1, pt2_orbital_feedback=True)

    with pytest.raises(ValueError, match="Mask-hops pairing conflict"):
        ControlConfig(pt2_method="pair_domain_pt2", pt2_orbital_feedback=True, mask_hops=1)

    # REST API check (both C1 and MASK_HOPS_PT2_CONFLICT)
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app

    app = create_app()
    client = TestClient(app)
    yaml_str = _h2o_deck().to_yaml()

    resp_mh = client.post(
        "/api/v1/vb",
        json={
            "deck": yaml_str,
            "pt2_method": "pair_domain_pt2",
            "pt2_orbital_feedback": True,
            "mask_hops": 1,
        },
    )
    assert resp_mh.status_code == 400
    body_mh = resp_mh.json()
    assert body_mh["error"]["code"] == "MASK_HOPS_PT2_CONFLICT"

    resp_c1 = client.post(
        "/api/v1/vb",
        json={
            "deck": yaml_str,
            "mc_pdft_functional": "ftpbe",
            "pt2_method": "pair_domain_pt2",
        },
    )
    assert resp_c1.status_code == 400
    assert resp_c1.json()["error"]["code"] == "C1_COMBINATION_CONFLICT"


def test_ruling3_and_4_tail_reporting_strict_bit_identity_and_pi_warning() -> None:
    """Rulings 3 & 4: strict bit-identity, 1-hop tail reporting, and >0.15 active warning."""
    # Strict default vs explicit mask_hops=0 bit-identical
    s_default = run_localized_vb(_h2o_deck(mask_hops=None), quiet=True)
    s_strict = run_localized_vb(_h2o_deck(mask_hops=0), quiet=True)
    assert s_default["mask_hops"] == 0
    assert s_strict["mask_hops"] == 0
    assert "tail_weights" not in s_default
    assert "tail_weights" not in s_strict
    assert s_default["total_energy"] == pytest.approx(s_strict["total_energy"], abs=1.0e-12)

    # 1-hop bare VB reports tail_weights
    s_1hop = run_localized_vb(_h2o_deck(mask_hops=1), quiet=True)
    assert s_1hop["mask_hops"] == 1
    assert "tail_weights" in s_1hop
    tw = s_1hop["tail_weights"]
    for k in (
        "mean_tail_weight_valence",
        "max_tail_weight_valence",
        "mean_tail_weight_active",
        "max_tail_weight_active",
        "conjugated_pi_delocalization_warning",
    ):
        assert k in tw
    assert tw["locality_budget_threshold"] == pytest.approx(LOCALITY_BUDGET_ACTIVE_TAIL_WARN)

    # Ruling 4: synthetic active orbital with 0.25 tail triggers conjugated_pi_delocalization_warning
    S = np.eye(4)
    c_inact = np.array([1.0, 0.0, 0.0, 0.0])
    c_act = np.array([0.0, np.sqrt(0.75), np.sqrt(0.25), 0.0])
    tw_warn = compute_lowdin_tail_weights(
        S,
        [c_inact, c_act],
        [np.array([0]), np.array([1])],
        ["inactive", "active"],
        [True, False],
        mask_hops=1,
    )
    assert tw_warn["mean_tail_weight_active"] == pytest.approx(0.25, abs=1.0e-12)
    assert tw_warn["conjugated_pi_delocalization_warning"] is True
    assert tw_warn["warning_message"] is not None

    # Synthetic active orbital with 0.05 tail does NOT trigger warning
    c_act_ok = np.array([0.0, np.sqrt(0.95), np.sqrt(0.05), 0.0])
    tw_ok = compute_lowdin_tail_weights(
        S,
        [c_inact, c_act_ok],
        [np.array([0]), np.array([1])],
        ["inactive", "active"],
        [True, False],
        mask_hops=1,
    )
    assert tw_ok["conjugated_pi_delocalization_warning"] is False
    assert tw_ok["warning_message"] is None


def test_mask_hops_validation_dataset_integrity() -> None:
    """Verify data/diagnostics/mask_hops_validation.json completeness and barrier gates."""
    assert VAL_JSON.exists(), f"Missing {VAL_JSON}"
    data = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["threads_pinned"] == 1
    assert len(data["block_b_mask_hops_1"]) == 10

    for row in data["block_b_mask_hops_1"]:
        assert row["mask_hops_effective"] == 1
        assert "tail_weights" in row
        assert row["oo_cas_price_reduction_pct"] >= 85.0

    # Barrier gaps vs OO-CAS pass < 2.0 kcal/mol on both DZ and DZP
    for basis in ("DZ", "DZP"):
        b = data["eo_to_ts1_barriers"][basis]
        assert b["passes_2kcal_vs_oo_cas"] is True
        assert abs(b["gap_vs_oo_cas_kcal"]) < 2.0

    # Strict regression check matches Step B within ci_tol/z_tol optimizer-default differences
    sr = data["strict_regression_eo_dz"]
    assert sr["mask_hops_effective"] == 0
    assert sr["has_tail_weights"] is False
    assert sr["abs_diff_ha"] <= 1.0e-4

    # Slab 1-hop entry present with tail weights
    slab = data["slab_no_tilted_s3_mask_hops_1"]
    assert slab["mask_hops_effective"] == 1
    assert "tail_weights" in slab
    assert slab["wall_time_s"] > 0.0
