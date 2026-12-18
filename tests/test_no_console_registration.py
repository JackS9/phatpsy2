"""Tests for built-in NO open-shell radical registration in the PHATPSY Console."""

from __future__ import annotations

from pathlib import Path

from fastapi import Request
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.app import CONSOLE_TUTORIAL_EXAMPLES
from phatpsy.api.auth import Principal, require_principal
from phatpsy.api.responses import APIError
from phatpsy.api.storage import SQLiteJobStore

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"
DECK_PATH = REPO_ROOT / "examples" / "NO_localized_vb.yaml"
DOCS_PATH = REPO_ROOT / "docs" / "user" / "no_open_shell_radical.md"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "13_NO_open_shell_radical.ipynb"


def test_no_console_registration_lists_and_resolves_deck(tmp_path: Path) -> None:
    assert DECK_PATH.is_file()
    assert DOCS_PATH.is_file()
    assert NOTEBOOK_PATH.is_file()
    assert any(item["id"] == "no_open_shell_radical" for item in CONSOLE_TUTORIAL_EXAMPLES)

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/tutorial-examples")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["count"] == len(payload["examples"])
        entry = next(
            (item for item in payload["examples"] if item["id"] == "no_open_shell_radical"),
            None,
        )
        assert entry is not None
        assert entry["rung"] == "2a"
        assert entry["default_deck"] == "NO_localized_vb.yaml"
        assert entry["reference_deck"] == "examples/NO_localized_vb.yaml"
        assert entry["legacy_deck"] == "examples/NO.yaml"
        assert entry["recommended_endpoint"] == "/api/v1/vb"
        assert entry["basis"] == "DZP"
        assert entry["bond_length_bohr"] == 2.1747
        assert "net_spin=1" in entry["spin_note"]

        # Detail endpoint
        detail = client.get(
            "/console/tutorial-examples", params={"id": "no_open_shell_radical"}
        )
        assert detail.status_code == 200
        assert detail.json()["id"] == "no_open_shell_radical"

        # Reference deck is resolvable through /api/v1/examples
        deck_resp = client.get("/api/v1/examples", params={"name": "NO_localized_vb.yaml"})
        assert deck_resp.status_code == 200
        assert deck_resp.json()["num_atoms"] == 2

        # Unknown / traversal IDs return 404
        for bad_id in ("does_not_exist", "../NO_localized_vb.yaml"):
            bad_resp = client.get("/console/tutorial-examples", params={"id": bad_id})
            assert bad_resp.status_code == 404
            assert bad_resp.json()["error"]["code"] == "TUTORIAL_EXAMPLE_NOT_FOUND"


def test_console_tutorial_route_auth_and_openapi_unchanged(tmp_path: Path) -> None:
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


def test_console_js_and_docs_wiring_for_no() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    for marker in (
        "/console/tutorial-examples",
        "Tutorial Examples",
        "loadTutorialExample",
    ):
        assert marker in js, f"Missing {marker!r} in console.js"

    docs = DOCS_PATH.read_text(encoding="utf-8")
    assert "NO Open-Shell Doublet Radical" in docs
    assert "2.1747" in docs
    assert "net_spin" in docs
    assert "physical_net_spin" in docs
    assert "phatpsy serve" in docs
