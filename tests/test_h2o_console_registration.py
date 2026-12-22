"""Tests for built-in H2O OO tutorial registration, canonical deck parity, and surface sync."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.app import CONSOLE_TUTORIAL_EXAMPLES
from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.responses import APIError
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.schema import CalculationDeck

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"
DECK_PATH = REPO_ROOT / "examples" / "H2O_localized_vb.yaml"
LEGACY_DECK_PATH = REPO_ROOT / "examples" / "H2O.yaml"
PRESTASH_PATH = REPO_ROOT / "data" / "diagnostics" / "notebook_03_h2o_prestash.json"
DOCS_PATH = REPO_ROOT / "docs" / "user" / "h2o_orbital_optimized_correlation.md"
TUTORIALS_INDEX = REPO_ROOT / "docs" / "user" / "tutorials" / "index.md"
USER_INDEX = REPO_ROOT / "docs" / "user" / "index.md"
NB_README = REPO_ROOT / "notebooks" / "README.md"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "03_H2O_water.ipynb"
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
    rt = CalculationDeck.from_yaml(deck.to_yaml())
    legacy = CalculationDeck.from_yaml(LEGACY_DECK_PATH.read_text(encoding="utf-8"))

    assert rt.net_spin == 0
    assert rt.physical_net_spin == 0
    assert rt.control.method == "masked_vb"
    assert rt.control.vb_wavefunction == "cas"
    assert rt.control.domain_mode == "bond_local"
    assert rt.control.core_embedding == "all_electron"
    assert rt.control.integral_backend == "sto_ng"
    assert rt.control.sto_ng_primitives == 6
    assert rt.control.default_basis == "DZ"
    assert rt.control.spin_unrestricted is False

    # Standardized yz-plane geometry matches examples/H2O.yaml (R=1.810 Bohr, theta=104.48 deg)
    assert len(rt.geometry) == 3
    for a, b in zip(rt.geometry, legacy.geometry):
        assert a.element == b.element
        assert a.id == b.id
        assert rt.get_effective_basis_for_atom(a) == "DZ"
        assert a.xyz[0] == 0.0  # yz-plane
        for c1, c2 in zip(a.xyz, b.xyz):
            assert abs(c1 - c2) < 1e-6


def test_h2o_console_registration_lists_and_resolves_deck(tmp_path: Path) -> None:
    assert PRESTASH_PATH.is_file()
    assert DOCS_PATH.is_file()
    assert NOTEBOOK_PATH.is_file()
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
        assert entry["dataset"] == "data/diagnostics/notebook_03_h2o_prestash.json"
        assert entry["recommended_endpoint"] == "/api/v1/vb"
        assert entry["basis"] == "DZ"
        assert entry["bond_length_bohr"] == 1.810
        assert entry["bond_angle_deg"] == 104.48
        assert entry["molecular_plane"] == "yz"
        assert entry["oo_yaml_only"] is True
        assert entry["docs_path"] == "docs/user/h2o_orbital_optimized_correlation.md"
        for tok in (
            "YAML",
            "DZ/STO-6G",
            "ADF-TZP",
            "-75.959079",
            "-76.253350",
            "-76.253345",
            "-76.084186",
            "-76.438",
            "never summed",
            "OO-MC-PDFT",
            "OO-PT2",
        ):
            assert tok in entry["spin_note"], f"Missing {tok!r} in H2O OO spin_note"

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

        # Unknown / traversal IDs return 404
        for bad_id in ("does_not_exist", "../H2O_localized_vb.yaml"):
            bad_resp = client.get("/console/tutorial-examples", params={"id": bad_id})
            assert bad_resp.status_code == 404
            assert bad_resp.json()["error"]["code"] == "TUTORIAL_EXAMPLE_NOT_FOUND"


def test_console_tutorial_route_auth_and_openapi_unchanged_for_h2o(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        assert "/console/tutorial-examples" not in paths
        total_ops = sum(len(methods) for methods in paths.values())
        assert total_ops == 25

    route = next(
        (r for r in app.routes if getattr(r, "path", None) == "/console/tutorial-examples"),
        None,
    )
    assert route is not None
    dep_calls = [d.call for d in route.dependant.dependencies]
    assert require_principal in dep_calls

    class RejectingAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            raise APIError(status_code=401, code="UNAUTHORIZED", message="Auth required.")

    locked_app = create_app(
        job_store=SQLiteJobStore(tmp_path / "locked.db"),
        auth_provider=RejectingAuthProvider(),
    )
    with TestClient(locked_app) as locked_client:
        assert locked_client.get("/console/tutorial-examples").status_code == 401


def test_console_js_documents_yaml_only_oo_and_masked_vb_contract() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    assert "OO-MC-PDFT" in js
    assert "OO-PT2" in js
    assert "mask_hops" in js
    assert "YAML" in js
    assert "LocalizedVBModel" in js


def test_h2o_oo_docs_and_notebook_surface_parity() -> None:
    docs = DOCS_PATH.read_text(encoding="utf-8")
    assert "follow-up" not in docs.lower()
    for tok in (
        "phatpsy serve",
        "H2O Orbital-Optimized Dynamic Correlation",
        "examples/H2O_localized_vb.yaml",
        "DZ/STO-6G",
        "ADF-TZP",
        "CAS(4e, 4o)",
        "yz",
        "1.810",
        "104.48",
        "-75.959079",
        "-75.959480",
        "-76.240363",
        "-76.253350",
        "-76.253345",
        "-76.051717",
        "-76.084186",
        "-76.438",
        "0.0071",
        "ref_rise_guard",
        "never summed",
        "on-top pair density",
        "natural orbital",
        "mask_leakage = 0.0",
        "1e-5 Ha",
        "Check Your Understanding",
        '??? note "Answer"',
    ):
        assert tok in docs, f"Missing {tok!r} in {DOCS_PATH}"

    t_idx = TUTORIALS_INDEX.read_text(encoding="utf-8")
    for tok in (
        "h2o_orbital_optimized_correlation.md",
        "-75.959079",
        "-76.253350",
        "-76.084186",
        "never summed",
        "YAML-configured",
    ):
        assert tok in t_idx, f"Missing {tok!r} in {TUTORIALS_INDEX}"

    u_idx = USER_INDEX.read_text(encoding="utf-8")
    assert "h2o_orbital_optimized_correlation.md" in u_idx

    nb_readme = NB_README.read_text(encoding="utf-8")
    for tok in (
        "03_H2O_water.ipynb",
        "-75.959079",
        "-76.253350",
        "-76.253345",
        "-76.084186",
        "never summed",
        "ADF-TZP",
    ):
        assert tok in nb_readme, f"Missing {tok!r} in {NB_README}"

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert int(nb.get("nbformat", 0)) >= 4
    assert len(nb.get("cells", [])) == 23
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert all(len(c.get("outputs", [])) > 0 for c in code_cells)

    nb_md = "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    )
    assert "follow-up" not in nb_md.lower()
    for tok in (
        "phatpsy serve",
        "DZ/STO-6G",
        "ADF-TZP",
        "on-top pair density",
        "natural orbital",
        "never summed",
        "YAML-configured",
        "-76.253350",
        "-76.253345",
        "-76.084186",
        "-76.438",
        "1e-5 Ha",
        "Check Your Understanding",
        "<details>",
    ):
        assert tok in nb_md, f"Missing {tok!r} in {NOTEBOOK_PATH.name}"


def test_eo_to_aa_docs_page_links_all_artifacts() -> None:
    assert EO_AA_DOCS_PATH.is_file()
    assert EO_AA_SUMMARY_PATH.is_file()
    text = EO_AA_DOCS_PATH.read_text(encoding="utf-8")
    for rel in EO_AA_DECKS:
        assert (REPO_ROOT / rel).is_file(), f"Missing {rel}"
        assert rel in text, f"Missing link to {rel} in docs/user/eo_to_aa.md"
    assert "data/eo_to_aa_localized_vb/summary.json" in text
    assert "notebooks/04_EO_to_AA_isomerization.ipynb" in text
