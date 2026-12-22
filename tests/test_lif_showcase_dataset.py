"""Tests for Stage 2A LiF unified showcase dataset, generator, and extended R3 CLI/API/preset execution."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from phatpsy.presets import apply_preset, compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import validate_showcase_dataset
from phatpsy.vb_driver import run_localized_vb
from tools.check_tutorial_sync import DEFAULT_MANIFEST, REPO_ROOT, check_tutorial_sync, format_report
from tools.generate_lif_showcase import compute_atomic_ip_ea_ladder

LIF_SHOWCASE_PATH = REPO_ROOT / "data" / "showcase" / "lif_showcase.json"


def test_lif_showcase_dataset_schema_reconciliation_and_invariants() -> None:
    assert LIF_SHOWCASE_PATH.is_file(), f"Missing LiF showcase dataset: {LIF_SHOWCASE_PATH}"
    data = json.loads(LIF_SHOWCASE_PATH.read_text(encoding="utf-8"))

    # 1. Unified schema + R5 convergence validation
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in {LIF_SHOWCASE_PATH.name}: {errors}"

    # 2. Canonical ionic and covalent deck hashes match live YAML decks
    ionic_deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "LiF_ionic_localized_vb.yaml")
    covalent_deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "LiF_covalent_localized_vb.yaml")
    assert data["deck_hash"] == compute_canonical_deck_hash(ionic_deck)
    ref_decks = data["provenance"]["reference_decks"]
    assert ref_decks["ionic"]["deck_hash"] == compute_canonical_deck_hash(ionic_deck)
    assert ref_decks["covalent"]["deck_hash"] == compute_canonical_deck_hash(covalent_deck)

    # 3. Traceable atomic IP(Li)/EA(F) basis ladder replaces hand-copied table
    ip_ea = data["provenance"]["atomic_ip_ea_ladder"]
    assert ip_ea["bases_evaluated"] == ["SZ", "DZ", "ADF-DZ", "ADF-TZP"]
    assert ip_ea["smallest_basis_binding_f_minus_hf"] == "ADF-DZ"
    rows = {r["basis"]: r for r in ip_ea["rows"]}
    assert rows["SZ"]["hf_rohf"]["ea_f_ev"] < -5.0
    assert rows["DZ"]["hf_rohf"]["ea_f_ev"] < 0.0
    assert rows["ADF-DZ"]["hf_rohf"]["ea_f_ev"] > 1.0
    assert rows["ADF-TZP"]["mc_pdft_ftpbe_grid4"]["ea_f_ev"] > 3.0
    assert rows["ADF-TZP"]["mc_pdft_ftpbe_grid4"]["harpoon_rc_bohr"] > 12.0

    # 4. Legacy lif_diabatic_series.json reconciliation
    rec = data["provenance"]["legacy_series_reconciliation"]
    assert rec["reconciled"] is True
    assert rec["max_abs_e0_diff_ha"] < 1.0e-6
    assert rec["r_c_diff_bohr"] < 1.0e-4

    # 5. Crossing ladder progression & PySCF references
    rungs = {r["rung_id"]: r for r in data["rungs"]}
    for rid in (
        "lif_strict_1c_adf_dz",
        "lif_mc_pdft_adf_dz",
        "lif_strict_1c_adf_tzp",
        "lif_mc_pdft_adf_tzp",
        "pyscf_sa_casscf_adf_dz",
        "pyscf_sa_nevpt2_adf_dz",
        "pyscf_sa_casscf_adf_tzp",
        "pyscf_sa_nevpt2_adf_tzp",
    ):
        assert rid in rungs, f"Missing LiF rung {rid}"

    dz_bare = rungs["lif_strict_1c_adf_dz"]["observables"]
    dz_pdft = rungs["lif_mc_pdft_adf_dz"]["observables"]
    tzp_bare = rungs["lif_strict_1c_adf_tzp"]["observables"]
    tzp_pdft = rungs["lif_mc_pdft_adf_tzp"]["observables"]

    assert 6.70 < dz_bare["r_c_bohr"] < 6.85
    assert 6.50 < tzp_bare["r_c_bohr"] < 7.00
    # Dynamic correlation moves R_c outward toward derived 13.67 Bohr
    assert dz_pdft["r_c_bohr"] > dz_bare["r_c_bohr"] + 2.0
    assert tzp_pdft["r_c_bohr"] > 12.0
    assert tzp_pdft["r_c_bohr"] < 14.5

    # Character swap framing & LiF D_0 null invariant
    for rid in ("lif_strict_1c_adf_dz", "lif_mc_pdft_adf_dz", "lif_strict_1c_adf_tzp", "lif_mc_pdft_adf_tzp"):
        r = rungs[rid]
        obs = r["observables"]
        interp = r["interpretability"]
        assert "character_swap" in obs["r_c_framing"]
        assert obs["dissociation_energy_d0_ev"] is None
        assert obs["dipole_polarity"] == "Li(+) F(-)"
        assert 5.5 < obs["dipole_eq_debye"] < 8.5
        assert 2.7 < obs["r_e_bohr"] < 3.2
        assert 700.0 < obs["omega_e_cm"] < 1200.0
        assert interp["character_swap_complete"] is True
        assert interp["w_ionic_at_2p955"] > 0.90
        assert interp["w_covalent_at_16p0"] > 0.99

    # PySCF references labeled is_reference=True
    for ref_id in ("pyscf_sa_casscf_adf_dz", "pyscf_sa_nevpt2_adf_dz", "pyscf_sa_casscf_adf_tzp", "pyscf_sa_nevpt2_adf_tzp"):
        assert rungs[ref_id]["is_reference"] is True
        assert rungs[ref_id]["preset"] == "pyscf_reference"

    # Compromise card metadata present and populated
    cards = data["provenance"]["compromise_cards"]
    assert cards["pre_baked_best"]["rung_id"] == "lif_mc_pdft_adf_tzp"
    local_card = cards["live_local_compromise"]
    assert local_card["rung_id"] == "lif_strict_1c_adf_dz"
    assert local_card["wall_time_s"] > 0.0
    assert len(local_card["what_dropped"]) >= 2
    assert local_card["expected_error_vs_top_rung"]["delta_r_c_bohr"] < -4.0

    # Sheet method validity and C1 guardrails explicitly documented
    smv = data["provenance"]["sheet_method_validity"]
    assert "ionic_sheet" in smv and "covalent_sheet" in smv
    assert any("C1" in s for s in smv["invalid_combinations_rejected"])


def test_lif_canonical_decks_execute_via_api_cli_and_presets(tmp_path: Path) -> None:
    """Extend R3: both canonical LiF decks run via API, CLI, and valid ladder presets; invalid combos rejected."""
    for rel, expected_e in (
        ("examples/LiF_ionic_localized_vb.yaml", -106.902257),
        ("examples/LiF_covalent_localized_vb.yaml", -106.714761),
    ):
        deck = CalculationDeck.from_yaml(REPO_ROOT / rel)
        # 1. API execution
        res = run_localized_vb(deck, quiet=True)
        assert res["converged"] is True
        assert abs(float(res["total_energy"]) - expected_e) < 1.0e-4

        # 2. Ladder preset application (l0_strict_1c + ADF-DZ; gtol=1e-6 for finite-diff BFGS on pp)
        applied = apply_preset(
            deck,
            "l0_strict_1c",
            basis="ADF-DZ",
            extra_overrides={"core_embedding": "all_electron", "convergence": 1.0e-6},
        )
        res_p = run_localized_vb(applied.deck, quiet=True)
        assert res_p["converged"] is True
        assert abs(float(res_p["total_energy"]) - expected_e) < 1.0e-4

        # 3. Invalid combinations rejected (C1 and mask_hops=1 + OO-PT2)
        with pytest.raises(ValueError, match="Combination contract C1"):
            apply_preset(deck, "mc_pdft_dzp", extra_overrides={"pt2_method": "pair_domain_pt2"})
        with pytest.raises(ValueError, match="mask_hops=1"):
            apply_preset(deck, "oo_pt2", extra_overrides={"mask_hops": 1})

    # 4. CLI execution on both canonical decks
    for name in ("LiF_ionic_localized_vb.yaml", "LiF_covalent_localized_vb.yaml"):
        out_json = tmp_path / f"{name}.json"
        proc = subprocess.run(
            [sys.executable, "-m", "phatpsy", str(REPO_ROOT / "examples" / name), "-o", str(out_json)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed on {name}:\n{proc.stderr}\n{proc.stdout}"
        assert out_json.is_file()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload.get("converged") is True


def test_lif_atomic_ip_ea_smoke_regeneration() -> None:
    """Smoke test: regenerating SZ/DZ/ADF-DZ atomic IP/EA matches committed lif_showcase.json within tolerance."""
    committed = json.loads(LIF_SHOWCASE_PATH.read_text(encoding="utf-8"))
    tol = float(committed["provenance"]["tolerances"]["ip_ea_ev"])
    ref_rows = {r["basis"]: r for r in committed["provenance"]["atomic_ip_ea_ladder"]["rows"]}
    regen = compute_atomic_ip_ea_ladder(("SZ", "DZ", "ADF-DZ"), n_prim=6)
    assert regen["smallest_basis_binding_f_minus_hf"] == "ADF-DZ"
    for row in regen["rows"]:
        ref = ref_rows[row["basis"]]
        for family in ("hf_rohf", "mc_pdft_ftpbe_grid4"):
            assert abs(row[family]["ip_li_ev"] - ref[family]["ip_li_ev"]) <= tol
            assert abs(row[family]["ea_f_ev"] - ref[family]["ea_f_ev"]) <= tol


def test_tutorial_sync_validates_lif_showcase() -> None:
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)
