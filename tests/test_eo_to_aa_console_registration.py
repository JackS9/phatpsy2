"""Tests for built-in EO -> AA stepwise isomerization registration, decks, and surface parity."""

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
SUMMARY_PATH = REPO_ROOT / "data" / "eo_to_aa_localized_vb" / "summary.json"
DOCS_PATH = REPO_ROOT / "docs" / "user" / "eo_to_aa.md"
TUTORIALS_INDEX = REPO_ROOT / "docs" / "user" / "tutorials" / "index.md"
NB_README = REPO_ROOT / "notebooks" / "README.md"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "04_EO_to_AA_isomerization.ipynb"

FIVE_DECKS: tuple[tuple[str, str, str], ...] = (
    ("EO", "EO", "EO_localized_vb.yaml"),
    ("TS1", "TS1", "EO_to_Biradical_TS1_localized_vb.yaml"),
    ("BIRAD", "BIRAD", "EO_Biradical_localized_vb.yaml"),
    ("TS2", "TS", "EO_to_AA_TS_localized_vb.yaml"),
    ("AA", "AA", "AA_localized_vb.yaml"),
)


def test_eo_to_aa_console_registration_lists_and_resolves_all_five_decks(tmp_path: Path) -> None:
    assert SUMMARY_PATH.is_file()
    assert DOCS_PATH.is_file()
    assert NOTEBOOK_PATH.is_file()
    assert any(item["id"] == "eo_to_aa_isomerization" for item in CONSOLE_TUTORIAL_EXAMPLES)

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/tutorial-examples")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["count"] == len(payload["examples"])
        entry = next(
            (item for item in payload["examples"] if item["id"] == "eo_to_aa_isomerization"),
            None,
        )
        assert entry is not None
        assert entry["rung"] == "3"
        assert entry["default_deck"] == "EO_localized_vb.yaml"
        assert entry["reference_deck"] == "examples/EO_localized_vb.yaml"
        assert entry["legacy_deck"] == "examples/EO.yaml"
        assert entry["dataset"] == "data/eo_to_aa_localized_vb/summary.json"
        assert entry["recommended_endpoint"] == "/api/v1/vb"
        assert entry["basis"] == "SZ"
        assert set(entry["reference_decks"].keys()) == {"EO", "TS1", "BIRAD", "TS2", "AA"}
        for tok in (
            "CAS(4e,4o)",
            "SZ/STO-6G",
            "ADF-TZP",
            "-152.295193",
            "+25.64",
            "+22.43",
            "+55.88",
            "49.50",
            "-26.89",
            "53.0",
            "dynamic correlation",
            "error cancellation",
        ):
            assert tok in entry["spin_note"], f"Missing {tok!r} in EO->AA spin_note"

        # Detail endpoint
        detail = client.get(
            "/console/tutorial-examples", params={"id": "eo_to_aa_isomerization"}
        )
        assert detail.status_code == 200
        assert detail.json()["id"] == "eo_to_aa_isomerization"

        # All 5 reference decks resolve cleanly through /api/v1/examples
        for _label, _json_key, fname in FIVE_DECKS:
            deck_resp = client.get("/api/v1/examples", params={"name": fname})
            assert deck_resp.status_code == 200, f"Failed to resolve {fname}"
            assert deck_resp.json()["num_atoms"] == 7

        # Unknown / traversal IDs return 404
        for bad_id in ("does_not_exist", "../EO_localized_vb.yaml"):
            bad_resp = client.get("/console/tutorial-examples", params={"id": bad_id})
            assert bad_resp.status_code == 404
            assert bad_resp.json()["error"]["code"] == "TUTORIAL_EXAMPLE_NOT_FOUND"


def test_eo_to_aa_five_decks_round_trip_and_match_summary() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    expected_atoms = summary["atom_order"]
    assert expected_atoms == ["C1", "C2", "O1", "H1", "H2", "H3", "H4"]

    for label, json_key, fname in FIVE_DECKS:
        deck_path = REPO_ROOT / "examples" / fname
        assert deck_path.is_file(), f"Missing deck {deck_path}"
        deck = CalculationDeck.from_yaml(deck_path)
        rt = CalculationDeck.from_yaml(deck.to_yaml())

        assert rt.control.method == "masked_vb"
        assert rt.control.vb_wavefunction == "cas"
        assert rt.control.domain_mode == "bond_local"
        assert rt.control.core_embedding == "all_electron"
        assert rt.control.integral_backend == "sto_ng"
        assert rt.control.sto_ng_primitives == 6
        assert rt.control.default_basis == "SZ"
        assert rt.control.spin_unrestricted is False
        assert rt.net_spin == 0
        assert [a.id for a in rt.geometry] == expected_atoms
        assert all(rt.get_effective_basis_for_atom(a) == "SZ" for a in rt.geometry)
        assert len(rt.control.vb_orbital_specs or []) == 14

        has_seed = any("seed" in s for s in (rt.control.vb_orbital_specs or []))
        if label == "TS1":
            assert has_seed is True
        else:
            assert has_seed is False

        # Coordinates match summary.json within 6-decimal YAML serialization rounding (< 1e-6 Bohr)
        json_coords = summary["stationary_points"][json_key]["coordinates_bohr"]
        max_diff = max(
            abs(float(a.xyz[j]) - float(json_coords[i][j]))
            for i, a in enumerate(rt.geometry)
            for j in range(3)
        )
        assert max_diff < 1.0e-6, f"{label} coordinate drift {max_diff:.2e} Bohr >= 1e-6"


def test_console_tutorial_route_auth_and_openapi_unchanged_for_eo_to_aa(tmp_path: Path) -> None:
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


def test_console_js_docs_and_notebook_surface_parity_for_eo_to_aa() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    for marker in ("/console/tutorial-examples", "Tutorial Examples", "loadTutorialExample"):
        assert marker in js, f"Missing {marker!r} in console.js"

    docs = DOCS_PATH.read_text(encoding="utf-8")
    assert "follow-up" not in docs.lower()
    for tok in (
        "phatpsy serve",
        "EO → AA Stepwise Isomerization",
        "CAS(4e, 4o)",
        "SZ/STO-6G",
        "ADF-TZP",
        "-152.295193",
        "+25.64",
        "+22.43",
        "+55.88",
        "+49.50",
        "-26.89",
        "-318.24",
        "-2261.53",
        "53.0",
        "error cancellation",
        "dynamic correlation",
        "1e-5 Ha",
        "5e-4 Ha/Bohr",
        "1e-6 Bohr",
        "Check Your Understanding",
        '??? note "Answer"',
    ):
        assert tok in docs, f"Missing {tok!r} in {DOCS_PATH}"

    t_idx = TUTORIALS_INDEX.read_text(encoding="utf-8")
    for tok in ("eo_to_aa.md", "+25.64", "+22.43", "+55.88", "-26.89", "Web Console"):
        assert tok in t_idx, f"Missing {tok!r} in {TUTORIALS_INDEX}"

    nb_readme = NB_README.read_text(encoding="utf-8")
    for tok in (
        "04_EO_to_AA_isomerization.ipynb",
        "25.64",
        "22.43",
        "55.88",
        "-26.89",
        "ADF-TZP",
        "error cancellation",
    ):
        assert tok in nb_readme, f"Missing {tok!r} in {NB_README}"

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert int(nb.get("nbformat", 0)) >= 4
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) == 9
    assert all(len(c.get("outputs", [])) > 0 for c in code_cells)

    nb_md = "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    )
    assert "follow-up" not in nb_md.lower()
    assert "d36cd5e" not in nb_md and "6bc8d010" not in nb_md
    for tok in (
        "phatpsy serve",
        "CAS(4e, 4o)",
        "SZ/STO-6G",
        "ADF-TZP",
        "+25.64",
        "+22.43",
        "+55.88",
        "+49.50",
        "-26.89",
        "-318.24",
        "-2261.53",
        "68.91",
        "53.0",
        "error cancellation",
        "dynamic correlation",
        "1e-5 Ha",
        "5e-4 Ha/Bohr",
        "Check Your Understanding",
        "<details>",
    ):
        assert tok in nb_md, f"Missing {tok!r} in {NOTEBOOK_PATH.name}"
