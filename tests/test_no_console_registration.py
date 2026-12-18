"""Tests for built-in NO open-shell radical registration in the PHATPSY Console."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"
DECK_PATH = REPO_ROOT / "examples" / "NO_localized_vb.yaml"
DOCS_PATH = REPO_ROOT / "docs" / "user" / "no_open_shell_radical.md"
TUTORIALS_INDEX = REPO_ROOT / "docs" / "user" / "tutorials" / "index.md"
NB_README = REPO_ROOT / "notebooks" / "README.md"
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
        for tok in (
            "net_spin=1",
            "physical_net_spin=1",
            "-129.343884",
            "1.9941",
            "0.2710",
            "0.159",
            "4.872",
            "6.61",
            "ADF-TZP",
            "dynamic correlation",
        ):
            assert tok in entry["spin_note"], f"Missing {tok!r} in NO spin_note"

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
    assert "follow-up" not in docs.lower()
    for tok in (
        "NO Open-Shell Doublet Radical",
        "2.1747",
        "net_spin",
        "physical_net_spin",
        "phatpsy serve",
        "-129.343884",
        "1.9941",
        "0.2710",
        "0.159",
        "4.872",
        "6.61",
        "ADF-TZP",
        "dynamic correlation",
        "diabatic",
        "1e-5",
        "1e-4",
        "1e-3",
        "Check Your Understanding",
        '??? note "Answer"',
    ):
        assert tok in docs, f"Missing {tok!r} in {DOCS_PATH}"

    t_idx = TUTORIALS_INDEX.read_text(encoding="utf-8")
    assert "no_open_shell_radical.md" in t_idx
    assert "2.1747" in t_idx and "4.872" in t_idx and "6.61" in t_idx

    nb_readme = NB_README.read_text(encoding="utf-8")
    for tok in ("13_NO_open_shell_radical.ipynb", "4.872", "6.61", "ADF-TZP", "0.6596", "0.3404"):
        assert tok in nb_readme, f"Missing {tok!r} in notebooks/README.md"

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    nb_md = "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    )
    assert "follow-up" not in nb_md.lower()
    for tok in (
        "phatpsy serve",
        "2.1747",
        "net_spin",
        "physical_net_spin",
        "-129.34388382",
        "4.872",
        "6.61",
        "ADF-TZP",
        "dynamic correlation",
        "diabatic",
        "1e-5",
        "1e-4",
        "Check Your Understanding",
        "<details>",
    ):
        assert tok in nb_md, f"Missing {tok!r} in {NOTEBOOK_PATH.name}"
