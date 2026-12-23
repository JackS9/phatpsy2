"""Tests for built-in LiF diabatic crossing registration in the PHATPSY Console."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.app import CONSOLE_DIABATIC_EXAMPLES
from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.responses import APIError
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.diabatic_series import extract_diabatic_series

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"
DATASET_PATH = REPO_ROOT / "data" / "diagnostics" / "lif_diabatic_series.json"
DOCS_PATH = REPO_ROOT / "docs" / "user" / "lif_diabatic_crossing.md"


def test_lif_console_registration_lists_and_validates_dataset(tmp_path: Path) -> None:
    assert any(item["id"] == "lif_diabatic_crossing" for item in CONSOLE_DIABATIC_EXAMPLES)

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/diabatic-examples")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["count"] == len(payload["examples"])
        entry = next(
            (item for item in payload["examples"] if item["id"] == "lif_diabatic_crossing"),
            None,
        )
        assert entry is not None
        assert entry["title"] == "LiF Diabatic vs Adiabatic Crossing"
        assert entry["dataset"] == "data/diagnostics/lif_diabatic_series.json"
        assert entry["default_deck"] == "LiF_ionic_localized_vb.yaml"
        assert entry["reference_decks"] == {
            "ionic": "examples/LiF_ionic_localized_vb.yaml",
            "covalent": "examples/LiF_covalent_localized_vb.yaml",
        }
        assert entry["viewer_url"] == "/console/diabatic-viewer?id=lif_diabatic_crossing"

        # Reference decks are also resolvable through /api/v1/examples
        for deck_name in ("LiF_ionic_localized_vb.yaml", "LiF_covalent_localized_vb.yaml"):
            deck_resp = client.get("/api/v1/examples", params={"name": deck_name})
            assert deck_resp.status_code == 200
            assert deck_resp.json()["num_atoms"] == 2

        # Detail endpoint validates via extract_diabatic_series
        detail_resp = client.get(
            "/console/diabatic-examples", params={"id": "lif_diabatic_crossing"}
        )
        assert detail_resp.status_code == 200
        detail = detail_resp.json()

        raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        expected_series = extract_diabatic_series(raw)
        assert expected_series is not None
        expected_gap = expected_series.minimum_adiabatic_gap()
        assert expected_gap is not None

        assert detail["num_points"] == len(expected_series.points)
        assert detail["schema_version"] == expected_series.schema_version
        assert detail["minimum_adiabatic_gap"]["point_index"] == expected_gap["point_index"]
        for key in ("coordinate", "gap_ha", "e0_ha", "e1_ha"):
            assert detail["minimum_adiabatic_gap"][key] == pytest.approx(
                expected_gap[key], rel=1.0e-12, abs=1.0e-12
            )

        assert detail["diabatic_crossing_bohr"]["r_cross_bohr"] == pytest.approx(
            raw["diabatic_crossing_bohr"]["r_cross_bohr"], rel=1.0e-12, abs=1.0e-12
        )
        assert detail["description"] == raw["description"]
        for bad_id in ("does_not_exist", "../lif_diabatic_series.json", "ts_diss"):
            bad_resp = client.get("/console/diabatic-examples", params={"id": bad_id})
            assert bad_resp.status_code == 404
            assert bad_resp.json()["error"]["code"] == "DIABATIC_EXAMPLE_NOT_FOUND"


def test_lif_console_diabatic_viewer_renders_scrubber(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/diabatic-viewer", params={"id": "lif_diabatic_crossing"})
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        html = resp.text
        assert "LiF Diabatic vs Adiabatic Crossing" in html
        assert 'data-crossing-marker="true"' in html
        assert "ionic_li_plus_f_minus" in html
        assert "covalent_li_f_hl" in html
        assert "diabatic_crossing" in html
        assert "caveat-banner" in html
        assert "diabatic_crossing_bohr" in html
        assert "6.764" in html

        bad_resp = client.get("/console/diabatic-viewer", params={"id": "../secret"})
        assert bad_resp.status_code == 404
        assert bad_resp.json()["error"]["code"] == "DIABATIC_EXAMPLE_NOT_FOUND"


def test_console_diabatic_routes_auth_and_openapi_unchanged(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        assert "/console/diabatic-examples" not in paths
        assert "/console/diabatic-viewer" not in paths
        total_ops = sum(len(methods) for methods in paths.values())
        assert total_ops == 25

    diabatic_routes = {
        getattr(r, "path", None): r
        for r in app.routes
        if getattr(r, "path", None) in ("/console/diabatic-examples", "/console/diabatic-viewer")
    }
    assert set(diabatic_routes.keys()) == {
        "/console/diabatic-examples",
        "/console/diabatic-viewer",
    }
    for path, route in diabatic_routes.items():
        dep_calls = [d.call for d in route.dependant.dependencies]
        assert require_principal in dep_calls, f"{path} missing require_principal dependency"

    class RejectingAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            raise APIError(status_code=401, code="UNAUTHORIZED", message="Auth required.")

    locked_app = create_app(
        job_store=SQLiteJobStore(tmp_path / "locked.db"),
        auth_provider=RejectingAuthProvider(),
    )
    with TestClient(locked_app) as locked_client:
        assert locked_client.get("/console/diabatic-examples").status_code == 401
        assert (
            locked_client.get(
                "/console/diabatic-viewer", params={"id": "lif_diabatic_crossing"}
            ).status_code
            == 401
        )


def test_console_js_and_docs_wiring_for_lif() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    for marker in (
        "/console/diabatic-examples",
        "/console/diabatic-viewer",
        "Diabatic Crossing Examples",
        "loadDiabaticExample",
        "diabatic_crossing_bohr",
        "onDeckLoadedInEditor",
        "syncPaneContextBadges",
    ):
        assert marker in js, f"Missing {marker!r} in console.js"

    docs = DOCS_PATH.read_text(encoding="utf-8")
    assert "Console integration is a follow-up" not in docs
    assert "LiF Diabatic vs Adiabatic Crossing" in docs
    assert "phatpsy serve" in docs
    for caveat_tok in ("6.7641", "12.8923", "13.67", "ADF-DZ", "ADF-TZP", "2.15", "1.0e-6", "1.0e-5", "null", "character-swap"):
        assert caveat_tok in docs, f"Missing {caveat_tok!r} in {DOCS_PATH}"

    nb_path = REPO_ROOT / "notebooks" / "12_LiF_Diabatic_Crossing.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_md = "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    )
    assert "follow-up" not in nb_md.lower()
    assert "phatpsy serve" in nb_md
    for caveat_tok in ("6.7641", "12.8923", "13.67", "ADF-DZ", "ADF-TZP", "2.15", "1.0e-6", "1.0e-5", "Compromise Card"):
        assert caveat_tok in nb_md, f"Missing {caveat_tok!r} in {nb_path}"
