"""Tests for built-in Rung 1 N2/CO registration in the PHATPSY Console and surface parity."""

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
DOCS_PATH = REPO_ROOT / "docs" / "user" / "n2_co_diatomics.md"
TUTORIALS_INDEX = REPO_ROOT / "docs" / "user" / "tutorials" / "index.md"
TOUR_PATH = REPO_ROOT / "docs" / "user" / "getting-started" / "tour.md"
YAML_EXAMPLES_PATH = REPO_ROOT / "docs" / "user" / "yaml" / "examples.md"
NB_README = REPO_ROOT / "notebooks" / "README.md"
N2_NB = REPO_ROOT / "notebooks" / "01_N2_dinitrogen.ipynb"
CO_NB = REPO_ROOT / "notebooks" / "02_CO_carbon_monoxide.ipynb"


def test_n2_co_console_registration_lists_and_resolves_decks(tmp_path: Path) -> None:
    ids = {item["id"] for item in CONSOLE_TUTORIAL_EXAMPLES}
    assert {"n2_dinitrogen_lvb", "co_carbon_monoxide_lvb"} <= ids

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/tutorial-examples")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["count"] == len(payload["examples"])
        by_id = {item["id"]: item for item in payload["examples"]}

        n2 = by_id["n2_dinitrogen_lvb"]
        assert n2["rung"] == "1a"
        assert n2["default_deck"] == "N2_localized_vb.yaml"
        assert n2["reference_deck"] == "examples/N2_localized_vb.yaml"
        assert n2["dataset"] == "data/showcase/n2_showcase.json"
        assert n2["recommended_endpoint"] == "/api/v1/vb"
        assert n2["basis"] == "DZP"
        assert n2["bond_length_bohr"] == 2.0744
        assert n2["docs_path"] == "docs/user/n2_co_diatomics.md"
        for tok in ("2.0920", "2316.14", "9.6306", "9.75429", "grid 4", "never summed"):
            assert tok in n2["spin_note"], f"Missing {tok!r} in N2 spin_note"

        co = by_id["co_carbon_monoxide_lvb"]
        assert co["rung"] == "1b"
        assert co["default_deck"] == "CO_localized_vb.yaml"
        assert co["reference_deck"] == "examples/CO_localized_vb.yaml"
        assert co["dataset"] == "data/showcase/co_showcase.json"
        assert co["recommended_endpoint"] == "/api/v1/vb"
        assert co["basis"] == "DZP"
        assert co["bond_length_bohr"] == 2.132
        assert co["docs_path"] == "docs/user/n2_co_diatomics.md"
        for tok in ("2.1500", "10.8273", "11.11092", "0.4398", "0.10980", "zero formal charges", "grid 4", "never summed"):
            assert tok in co["spin_note"], f"Missing {tok!r} in CO spin_note"

        # Detail endpoints and /api/v1/examples resolution
        for ex_id, deck_name in (
            ("n2_dinitrogen_lvb", "N2_localized_vb.yaml"),
            ("co_carbon_monoxide_lvb", "CO_localized_vb.yaml"),
        ):
            detail = client.get("/console/tutorial-examples", params={"id": ex_id})
            assert detail.status_code == 200
            assert detail.json()["id"] == ex_id

            deck_resp = client.get("/api/v1/examples", params={"name": deck_name})
            assert deck_resp.status_code == 200
            assert deck_resp.json()["num_atoms"] == 2

        # Unknown / traversal IDs return 404
        for bad_id in ("does_not_exist", "../N2_localized_vb.yaml"):
            bad = client.get("/console/tutorial-examples", params={"id": bad_id})
            assert bad.status_code == 404
            assert bad.json()["error"]["code"] == "TUTORIAL_EXAMPLE_NOT_FOUND"


def test_n2_co_console_auth_and_openapi_unchanged(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        assert "/console/tutorial-examples" not in paths
        assert sum(len(methods) for methods in paths.values()) == 25

    route = next(
        (r for r in app.routes if getattr(r, "path", None) == "/console/tutorial-examples"),
        None,
    )
    assert route is not None
    assert require_principal in [d.call for d in route.dependant.dependencies]

    class RejectingAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            raise APIError(status_code=401, code="UNAUTHORIZED", message="Auth required.")

    locked = create_app(
        job_store=SQLiteJobStore(tmp_path / "locked.db"),
        auth_provider=RejectingAuthProvider(),
    )
    with TestClient(locked) as client:
        assert client.get("/console/tutorial-examples").status_code == 401


def _nb_markdown(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    )


def test_n2_co_surface_parity_and_caveats() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    for marker in ("/console/tutorial-examples", "Tutorial Examples", "loadTutorialExample"):
        assert marker in js

    docs = DOCS_PATH.read_text(encoding="utf-8")
    assert "follow-up" not in docs.lower()
    for tok in (
        "phatpsy serve",
        "N2 Dinitrogen Triple Bond (Localized VB)",
        "CO Carbon Monoxide Dative-π Bond (Localized VB)",
        "2.0744",
        "2.132",
        "2.0920",
        "2316.14",
        "9.6306",
        "9.75429",
        "2.1500",
        "10.8273",
        "11.11092",
        "0.4398",
        "0.10980",
        "grid level 4",
        "never summed",
        "zero formal charges",
        "Compromise Card",
        "1e-5",
        "1e-4",
        "1.0",
        "Check Your Understanding",
    ):
        assert tok in docs, f"Missing {tok!r} in {DOCS_PATH}"

    # Getting-started tour & YAML examples lead with LVB
    tour = TOUR_PATH.read_text(encoding="utf-8")
    assert "examples/N2_localized_vb.yaml" in tour
    yaml_ex = YAML_EXAMPLES_PATH.read_text(encoding="utf-8")
    assert yaml_ex.index("examples/N2_localized_vb.yaml") < yaml_ex.index("examples/n2.yaml")
    assert yaml_ex.index("examples/CO_localized_vb.yaml") < yaml_ex.index("examples/CO.yaml")

    # Tutorials index & notebooks README carry headline unified showcase metrics
    t_idx = TUTORIALS_INDEX.read_text(encoding="utf-8")
    assert "n2_co_diatomics.md" in t_idx
    assert "9.6306" in t_idx and "10.8273" in t_idx
    nb_readme = NB_README.read_text(encoding="utf-8")
    for tok in ("9.6306", "10.8273", "9.75429", "11.11092", "0.4398", "0.10980"):
        assert tok in nb_readme, f"Missing {tok!r} in notebooks/README.md"

    # Both notebooks carry Console CTA, showcase framing, compromise card, and grid-4/C1 disclosures
    n2_md = _nb_markdown(N2_NB)
    assert "follow-up" not in n2_md.lower()
    for tok in ("phatpsy serve", "2.0744", "9.6306", "n2_showcase.json", "grid level 4", "never summed", "Compromise Card"):
        assert tok in n2_md, f"Missing {tok!r} in {N2_NB.name}"

    co_md = _nb_markdown(CO_NB)
    assert "follow-up" not in co_md.lower()
    for tok in ("phatpsy serve", "2.132", "10.8273", "0.4398", "0.10980", "co_showcase.json", "grid level 4", "never summed", "Compromise Card"):
        assert tok in co_md, f"Missing {tok!r} in {CO_NB.name}"
