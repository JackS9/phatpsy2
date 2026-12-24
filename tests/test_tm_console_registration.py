"""Tests for built-in TM showcase (Bulk Ni, Ni(100) slab, CO/Ni(100)) Console registration."""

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

TM_CONSOLE_SPECS = (
    (
        "bulk_ni_lvb",
        "5a",
        "Ni13_bulk_localized_vb.yaml",
        "examples/Ni13_bulk_localized_vb.yaml",
        "data/showcase/bulk_ni_showcase.json",
        "docs/user/bulk_ni.md",
        "notebooks/05_Bulk_Ni13_cluster.ipynb",
        ("-19510.028647", "grid 4", "never summed", "0.616", "TM-C1..TM-C7", "l0_strict_1c"),
    ),
    (
        "ni100_slab_lvb",
        "5b",
        "Ni100_slab_localized_vb.yaml",
        "examples/Ni100_slab_localized_vb.yaml",
        "data/showcase/ni100_slab_showcase.json",
        "docs/user/ni100_slab.md",
        "notebooks/06_Ni100_clean_slab.ipynb",
        ("-19513.451443", "grid 4", "never summed", "5.22", "TM-C1..TM-C7", "l0_strict_1c"),
    ),
    (
        "co_ni100_chemisorption",
        "5c",
        "CO_Ni100_top_localized_vb.yaml",
        "examples/CO_Ni100_top_localized_vb.yaml",
        "data/showcase/co_ni100_showcase.json",
        "docs/user/co_ni100.md",
        "notebooks/14_CO_on_Ni100_chemisorption.ipynb",
        ("theta -> 0", "grid 4", "never summed", "-29.6", "-47.680", "TM-C1..TM-C7", "lvb_sz"),
    ),
)


def test_tm_console_registration_lists_and_resolves_all_decks(tmp_path: Path) -> None:
    reg_ids = {item["id"] for item in CONSOLE_TUTORIAL_EXAMPLES}
    for cid, _rung, _def_deck, ref_deck, dataset, docs, nb, _toks in TM_CONSOLE_SPECS:
        assert cid in reg_ids
        assert (REPO_ROOT / ref_deck).is_file()
        assert (REPO_ROOT / dataset).is_file()
        assert (REPO_ROOT / docs).is_file()
        assert (REPO_ROOT / nb).is_file()

    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        resp = client.get("/console/tutorial-examples")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["count"] == len(payload["examples"])
        by_id = {item["id"]: item for item in payload["examples"]}

        for cid, rung, def_deck, ref_deck, dataset, docs, _nb, toks in TM_CONSOLE_SPECS:
            entry = by_id[cid]
            assert entry["rung"] == rung
            assert entry["default_deck"] == def_deck
            assert entry["reference_deck"] == ref_deck
            assert entry["dataset"] == dataset
            assert entry["docs_path"] == docs
            assert entry["recommended_endpoint"] == "/api/v1/vb"
            for tok in toks:
                assert tok in entry["spin_note"], f"Missing {tok!r} in {cid} spin_note"

            detail = client.get("/console/tutorial-examples", params={"id": cid})
            assert detail.status_code == 200
            assert detail.json()["id"] == cid

            deck_resp = client.get("/api/v1/examples", params={"name": def_deck})
            assert deck_resp.status_code == 200, f"Failed to resolve {def_deck}"

        co_entry = by_id["co_ni100_chemisorption"]
        assert set(co_entry["reference_decks"].keys()) == {"top", "bridge", "hollow"}
        for fname in (
            "CO_Ni100_top_localized_vb.yaml",
            "CO_Ni100_bridge_localized_vb.yaml",
            "CO_Ni100_hollow_localized_vb.yaml",
        ):
            r = client.get("/api/v1/examples", params={"name": fname})
            assert r.status_code == 200
            assert r.json()["num_atoms"] == 15


def test_tm_console_preserves_openapi_and_auth(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        assert "/console/tutorial-examples" not in schema["paths"]
        total_ops = sum(len(methods) for methods in schema["paths"].values())
        assert total_ops == 25

    route = next(
        (r for r in app.routes if getattr(r, "path", None) == "/console/tutorial-examples"),
        None,
    )
    assert route is not None
    assert require_principal in [d.call for d in route.dependant.dependencies]

    class RejectingAuthProvider:
        def authenticate(self, request: Request) -> Principal:
            raise APIError(status_code=401, code="UNAUTHORIZED", message="Auth required.")

    locked_app = create_app(
        job_store=SQLiteJobStore(tmp_path / "locked.db"),
        auth_provider=RejectingAuthProvider(),
    )
    with TestClient(locked_app) as locked_client:
        assert locked_client.get("/console/tutorial-examples").status_code == 401
