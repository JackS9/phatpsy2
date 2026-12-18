"""Tests for the read-first JupyterLite tutorial build, staging, and docs links."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tools.build_jupyterlite import (
    DOCS_DIR,
    MAX_STAGED_NOTEBOOK_BYTES,
    NOTEBOOKS_DIR,
    REPO_ROOT,
    START_HERE_NOTEBOOK,
    TUTORIAL_NOTEBOOKS,
    _extract_lite_links_from_text,
    build_start_here_notebook,
    prepare_notebook_for_lite,
)

REQUIRED_RUNG_NOTEBOOKS = {
    "01_N2_dinitrogen.ipynb",
    "02_CO_carbon_monoxide.ipynb",
    "13_NO_open_shell_radical.ipynb",
    "12_LiF_Diabatic_Crossing.ipynb",
    "04_EO_to_AA_isomerization.ipynb",
    "03_H2O_water.ipynb",
    "11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb",
}


def test_manifest_covers_rungs_1_to_4_and_lif():
    """All Rungs 1-4 + LiF tutorial notebooks are registered and 100% populated."""
    manifest_names = {spec.filename for spec in TUTORIAL_NOTEBOOKS}
    assert REQUIRED_RUNG_NOTEBOOKS.issubset(manifest_names)

    for spec in TUTORIAL_NOTEBOOKS:
        nb_path = NOTEBOOKS_DIR / spec.filename
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        assert code_cells, f"{spec.filename} must contain code cells"
        missing = sum(1 for c in code_cells if not c.get("outputs"))
        assert missing == 0, f"{spec.filename} has {missing} code cells without outputs"


def test_heavy_notebook_04_trimmed_for_browser_preview(tmp_path: Path):
    """Heavy >5 MB WebGL HTML blobs in Notebook 04 are replaced in staged preview."""
    src = NOTEBOOKS_DIR / "04_EO_to_AA_isomerization.ipynb"
    dst = tmp_path / src.name
    stats = prepare_notebook_for_lite(src, dst)

    assert stats["src_bytes"] > 5_000_000
    assert stats["dst_bytes"] <= MAX_STAGED_NOTEBOOK_BYTES
    assert stats["trimmed_outputs"] >= 2
    assert stats["populated_code_cells"] == stats["code_cells"]

    staged_nb = json.loads(dst.read_text(encoding="utf-8"))
    html_blobs = []
    for cell in staged_nb["cells"]:
        for out in cell.get("outputs", []):
            html = out.get("data", {}).get("text/html")
            if isinstance(html, str):
                html_blobs.append(html)
    assert any("Omitted in Browser Preview" in blob for blob in html_blobs)


def test_start_here_notebook_honest_read_first(tmp_path: Path):
    """Generated start-here notebook is markdown-only with honest read-first framing."""
    dst = tmp_path / START_HERE_NOTEBOOK
    build_start_here_notebook(dst)

    nb = json.loads(dst.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells == []

    full_text = "".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Read-First" in full_text
    assert "Pyodide" in full_text
    assert "Fortran 2018" in full_text
    assert "phatpsy serve" in full_text
    for spec in TUTORIAL_NOTEBOOKS:
        assert spec.filename in full_text


def test_docs_landing_and_tutorial_cards_link_and_honest_wording():
    """Landing page and tutorial hub link cleanly to JupyterLite with read-first wording."""
    index_text = (DOCS_DIR / "index.md").read_text(encoding="utf-8")
    tutorials_text = (DOCS_DIR / "user" / "tutorials" / "index.md").read_text(encoding="utf-8")

    # Landing card links to the read-first start notebook and is honest about Pyodide/Fortran
    assert (
        "https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=00_Start_Here_Read_First.ipynb"
        in index_text
    )
    assert "read-first" in index_text.lower()
    assert "pyodide cannot run" in index_text.lower()

    # Tutorial hub links every rung notebook
    for fname in REQUIRED_RUNG_NOTEBOOKS:
        expected_url = f"https://jacks9.github.io/phatpsy2/lite/lab/index.html?path={fname}"
        assert expected_url in tutorials_text, f"Missing link in tutorials/index.md: {expected_url}"

    # Every lite link across docs/ references a valid staged notebook when ?path= is set
    valid_names = {START_HERE_NOTEBOOK} | {spec.filename for spec in TUTORIAL_NOTEBOOKS}
    all_links = []
    for md_file in sorted(DOCS_DIR.rglob("*.md")):
        for url in _extract_lite_links_from_text(md_file.read_text(encoding="utf-8")):
            all_links.append((md_file, url))
            qs = parse_qs(urlparse(url).query)
            for nb_param in qs.get("path", []):
                assert nb_param in valid_names, (
                    f"{md_file.relative_to(REPO_ROOT)} links to unknown JupyterLite notebook "
                    f"{nb_param!r}"
                )
    assert len(all_links) >= len(REQUIRED_RUNG_NOTEBOOKS) + 2

    # Ensure docs/requirements.txt does not bundle a Pyodide kernel
    reqs = (DOCS_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "jupyterlite-core" in reqs
    assert "pyodide" not in reqs
