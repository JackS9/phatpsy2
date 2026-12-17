"""Tests for logo asset wiring, visualizer wireframe/opacity defaults, and Console UX sync."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.api.storage import SQLiteJobStore
from phatpsy.visualizer import (
    _generate_vb_orbitals_inline_html,
    generate_grid_visualization_data,
    generate_html,
)
from phatpsy.volumetric import VolumetricGrid

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
CONSOLE_DIR = REPO_ROOT / "phatpsy" / "api" / "console"

EXPECTED_LOGO_ASSETS = (
    "favicon.ico",
    "phatpsy-logo-16.png",
    "phatpsy-logo-32.png",
    "phatpsy-logo-64.png",
    "phatpsy-logo-128.png",
    "phatpsy-logo-256.png",
    "phatpsy-logo-static-360.png",
    "phatpsy-logo-animated-160.gif",
    "phatpsy-logo-animated-256.webm",
)


def _make_sphere_grid(signed: bool = False) -> VolumetricGrid:
    coords = np.linspace(-2.0, 2.0, 13)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    r2 = x * x + y * y + z * z
    data = np.exp(-r2)
    if signed:
        data = data * x
    return VolumetricGrid(
        data=data,
        origin=np.array([-2.0, -2.0, -2.0]),
        voxel_steps=np.eye(3) * (coords[1] - coords[0]),
        atoms=[{"element": "H", "xyz": [0.0, 0.0, 0.0]}],
    )


def test_logo_assets_present_and_mkdocs_readme_static() -> None:
    for name in EXPECTED_LOGO_ASSETS:
        assert (ASSETS_DIR / name).is_file(), f"Missing logo asset: {name}"

    mkdocs_text = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s+logo:\s*assets/phatpsy-logo-64\.png\s*$", mkdocs_text)
    assert re.search(r"(?m)^\s+favicon:\s*assets/favicon\.ico\s*$", mkdocs_text)
    assert (REPO_ROOT / "docs" / "assets" / "phatpsy-logo-64.png").is_file()
    assert (REPO_ROOT / "docs" / "assets" / "favicon.ico").is_file()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/assets/phatpsy-logo-128.png" in readme
    assert "phatpsy-logo-animated" not in readme
    assert ".gif" not in readme.lower()
    assert ".webm" not in readme.lower()


def test_console_serves_logo_assets_and_preserves_openapi(tmp_path: Path) -> None:
    app = create_app(job_store=SQLiteJobStore(tmp_path / "jobs.db"))
    with TestClient(app) as client:
        for url in (
            "/favicon.ico",
            "/assets/favicon.ico",
            "/assets/phatpsy-logo-32.png",
            "/assets/phatpsy-logo-64.png",
            "/assets/phatpsy-logo-animated-256.webm",
            "/assets/phatpsy-logo-animated-160.gif",
        ):
            resp = client.get(url)
            assert resp.status_code == 200, f"GET {url} returned {resp.status_code}"
            assert len(resp.content) > 0

        schema = client.get("/openapi.json").json()
        assert "/favicon.ico" not in schema["paths"]
        assert "/assets" not in schema["paths"]
        total_ops = sum(len(methods) for methods in schema["paths"].values())
        assert total_ops == 25


def test_console_html_logo_busy_indicator_and_pane_context() -> None:
    html = (CONSOLE_DIR / "index.html").read_text(encoding="utf-8")
    assert '<link rel="icon" href="/assets/favicon.ico"' in html
    assert 'class="brand-logo" src="/assets/phatpsy-logo-64.png"' in html

    # Busy indicator hidden by default with WebM preferred, GIF fallback, and reduced-motion static fallback
    assert 'id="job-busy-indicator"' in html
    assert 'data-busy="false"' in html
    assert 'id="job-busy-video"' in html
    assert '/assets/phatpsy-logo-animated-256.webm' in html
    assert 'id="job-busy-gif"' in html
    assert '/assets/phatpsy-logo-animated-160.gif' in html
    assert 'id="job-busy-static"' in html
    assert '/assets/phatpsy-logo-32.png' in html
    assert "@media (prefers-reduced-motion: reduce)" in html

    # Synchronized viewer pane context badges
    assert 'id="structure-viewer-context"' in html
    assert 'id="job-viewer-context"' in html


def test_console_js_ux_sync_and_busy_wiring() -> None:
    js = (CONSOLE_DIR / "console.js").read_text(encoding="utf-8")
    assert 'data-action="inspect"' in js
    assert 'data-action="show-results"' in js
    assert "selectJobForViewing" in js
    assert "onDeckLoadedInEditor" in js
    assert "syncBusyIndicator" in js
    assert "clearJobOutput" in js
    assert "syncPaneContextBadges" in js
    assert "startPollingJob" in js
    # Ensure Show results does not overwrite the deck editor
    assert "loadIntoEditor: false" in js
    assert "loadIntoEditor: true" in js
    # Ensure reduced-motion and video stop-at-end handling are wired
    assert "prefers-reduced-motion: reduce" in js
    assert "video.pause()" in js
    assert "video.currentTime = 0" in js
    # Pre-existing undefined pollJob() call in chemisorption runner must be gone
    assert re.search(r"\bpollJob\s*\(", js) is None


def test_visualizer_grid_wireframe_and_opacity_defaults() -> None:
    # 1. Single envelope
    g_single = _make_sphere_grid(signed=False)
    d_single = generate_grid_visualization_data(g_single, isovalue=0.2)
    assert len(d_single["surfaces"]) == 1
    assert d_single["surfaces"][0]["opacity"] == 0.35

    # 2. Dual-phase (+/-)
    g_dual = _make_sphere_grid(signed=True)
    d_dual = generate_grid_visualization_data(g_dual, isovalue=0.1)
    assert len(d_dual["surfaces"]) == 2
    assert all(s["opacity"] == 0.35 for s in d_dual["surfaces"])

    # 3. Property-mapped
    d_prop = generate_grid_visualization_data(g_single, isovalue=0.2, property_grid=g_dual)
    assert len(d_prop["surfaces"]) == 1
    assert d_prop["surfaces"][0]["opacity"] == 0.35

    # 4. Rendered HTML controls and initial material state
    html = generate_html(d_single)
    assert 'id="toggle-wireframe" checked' in html
    assert 'id="surface-opacity"' in html
    assert 'value="0.35"' in html
    assert "wireframe: true," in html
    assert "opacity: s.opacity ?? 0.35," in html


def test_visualizer_vb_inline_wireframe_and_opacity_defaults() -> None:
    data = {
        "title": "Test VB",
        "atoms": [],
        "bonds": [],
        "surfaces": [],
        "vb_orbital_items": [],
        "stats": {"total_atoms": 0},
    }
    html = _generate_vb_orbitals_inline_html(data)
    assert "_toggle_wire\" checked" in html
    assert 'value="0.35"' in html
    assert "var surfaceOpacity = opacitySlider ? parseFloat(opacitySlider.value) : 0.35;" in html
    assert "var wireframe = toggleWire ? !!toggleWire.checked : true;" in html
