"""Tests for built-in H2O OO tutorial registration and canonical deck parity."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.app import CONSOLE_TUTORIAL_EXAMPLES
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.schema import CalculationDeck

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"
DECK_PATH = REPO_ROOT / "examples" / "H2O_localized_vb.yaml"
LEGACY_DECK_PATH = REPO_ROOT / "examples" / "H2O.yaml"
EO_AA_DOCS_PATH = REPO_ROOT / "docs" / "user" / "eo_to_aa.md"
EO_AA_SUMMARY_PATH = REPO_ROOT / "data" / "eo_to_aa_localized_vb" / "summary.json"
EO_AA_DECKS = (
    "examples/EO_localized_vb.yaml",
    "examples/EO_to_Biradical_TS1_localized_vb.yaml",
    "examples/EO_Biradical_localized_vb.yaml",
    "examples/EO_to_AA_TS_localized_vb.yaml",
    "examples/AA_localized_vb.yaml",
)


def test_h2o_canonical_deck_geometry_and_basis() -> None:
    assert DECK_PATH.is_file()
    deck = CalculationDeck.from_yaml(DECK_PATH.read_text(encoding="utf-8"))
    legacy = CalculationDeck.from_yaml(LEGACY_DECK_PATH.read_text(encoding="utf-8"))

    assert deck.net_spin == 0
    assert deck.physical_net_spin == 0
    assert deck.control.method == "masked_vb"
    assert deck.control.vb_wavefunction == "cas"
    assert deck.control.domain_mode == "bond_local"
    assert deck.control.core_embedding == "all_electron"
    assert deck.control.integral_backend == "sto_ng"
    assert deck.control.default_basis == "DZ"
    assert deck.control.spin_unrestricted is False

    # Standardized yz-plane geometry matches examples/H2O.yaml (R=1.810 Bohr, theta=104.48 deg)
    assert len(deck.geometry) == 3
    for a, b in zip(deck.geometry, legacy.geometry):
        assert a.element == b.element
        assert a.id == b.id
        assert a.basis == "DZ"
        assert a.xyz[0] == 0.0  # yz-plane
        for c1, c2 in zip(a.xyz, b.xyz):
            assert abs(c1 - c2) < 1e-6


def test_h2o_console_registration_lists_and_resolves_deck(tmp_path: Path) -> None:
    assert any(
        item["id"] == "h2o_orbital_optimized_correlation"
        for item in CONSOLE_TUTORIAL_EXAMPLES
    )

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/tutorial-examples")
        assert resp.status_code == 200
        payload = resp.json()
        entry = next(
            (
                item
                for item in payload["examples"]
                if item["id"] == "h2o_orbital_optimized_correlation"
            ),
            None,
        )
        assert entry is not None
        assert entry["rung"] == "4"
        assert entry["default_deck"] == "H2O_localized_vb.yaml"
        assert entry["reference_deck"] == "examples/H2O_localized_vb.yaml"
        assert entry["legacy_deck"] == "examples/H2O.yaml"
        assert entry["recommended_endpoint"] == "/api/v1/vb"
        assert entry["basis"] == "DZ"
        assert entry["molecular_plane"] == "yz"
        assert entry["oo_yaml_only"] is True
        assert "YAML" in entry["spin_note"]

        detail = client.get(
            "/console/tutorial-examples",
            params={"id": "h2o_orbital_optimized_correlation"},
        )
        assert detail.status_code == 200
        assert detail.json()["id"] == "h2o_orbital_optimized_correlation"

        deck_resp = client.get(
            "/api/v1/examples", params={"name": "H2O_localized_vb.yaml"}
        )
        assert deck_resp.status_code == 200
        assert deck_resp.json()["num_atoms"] == 3


def test_console_js_documents_yaml_only_oo_and_masked_vb_contract() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    assert "OO-MC-PDFT" in js
    assert "OO-PT2" in js
    assert "mask_hops" in js
    assert "YAML" in js
    assert "LocalizedVBModel" in js


def test_eo_to_aa_docs_page_links_all_artifacts() -> None:
    assert EO_AA_DOCS_PATH.is_file()
    assert EO_AA_SUMMARY_PATH.is_file()
    text = EO_AA_DOCS_PATH.read_text(encoding="utf-8")
    for rel in EO_AA_DECKS:
        assert (REPO_ROOT / rel).is_file(), f"Missing {rel}"
        assert rel in text, f"Missing link to {rel} in docs/user/eo_to_aa.md"
    assert "data/eo_to_aa_localized_vb/summary.json" in text
    assert "notebooks/04_EO_to_AA_isomerization.ipynb" in text
