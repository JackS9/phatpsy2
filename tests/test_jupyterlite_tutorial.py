"""Tests for the read-first JupyterLite tutorial build, staging, and docs links."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tools.build_jupyterlite import (
    DOCS_DIR,
    INTERACTIVE_HTML_PATTERN,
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
    """Rewritten Notebook 04 is lightweight; oversized >5 MB HTML blobs are replaced in staged preview."""
    src = NOTEBOOKS_DIR / "04_EO_to_AA_isomerization.ipynb"
    dst = tmp_path / src.name
    stats = prepare_notebook_for_lite(src, dst)
    assert stats["dst_bytes"] <= MAX_STAGED_NOTEBOOK_BYTES
    assert stats["populated_code_cells"] == stats["code_cells"]

    # Synthetic >5 MB WebGL blob confirms trimming mechanism
    huge_html = "<div>" + ("x" * 2_000_000) + "</div>"
    synth_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["show_3d()"],
                "outputs": [{"output_type": "display_data", "metadata": {}, "data": {"text/html": huge_html}}],
            }
        ],
    }
    synth_src = tmp_path / "heavy_in.ipynb"
    synth_dst = tmp_path / "heavy_out.ipynb"
    synth_src.write_text(json.dumps(synth_nb), encoding="utf-8")
    s_stats = prepare_notebook_for_lite(synth_src, synth_dst)
    assert s_stats["trimmed_outputs"] == 1
    staged_nb = json.loads(synth_dst.read_text(encoding="utf-8"))
    html_blobs = [out.get("data", {}).get("text/html") for c in staged_nb["cells"] for out in c.get("outputs", []) if isinstance(out.get("data", {}).get("text/html"), str)]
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


def test_staged_notebooks_strip_kernelspec_and_replace_interactive_html(tmp_path: Path):
    """Staged notebooks drop kernelspec, replace script/iframe HTML, and leave repo files untouched."""
    for spec in TUTORIAL_NOTEBOOKS:
        src = NOTEBOOKS_DIR / spec.filename
        before_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        src_nb = json.loads(src.read_text(encoding="utf-8"))
        assert src_nb.get("metadata", {}).get("kernelspec", {}).get("name") == "python3"

        dst = tmp_path / spec.filename
        stats = prepare_notebook_for_lite(src, dst)

        # Committed repo notebook on disk must be untouched
        after_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        assert after_sha == before_sha, f"Staging mutated repo notebook {src}"

        staged_nb = json.loads(dst.read_text(encoding="utf-8"))
        staged_meta = staged_nb.get("metadata", {})
        assert "kernelspec" not in staged_meta, f"{spec.filename} still has kernelspec"
        assert staged_meta.get("language_info", {}).get("name") == "python"
        assert stats["populated_code_cells"] == stats["code_cells"]
        assert stats["dst_bytes"] <= MAX_STAGED_NOTEBOOK_BYTES

        for cell in staged_nb.get("cells", []):
            for out in cell.get("outputs", []):
                html_val = out.get("data", {}).get("text/html")
                if html_val is None:
                    continue
                html_str = html_val if isinstance(html_val, str) else "".join(html_val)
                assert not INTERACTIVE_HTML_PATTERN.search(html_str), (
                    f"Staged {spec.filename} still contains raw <script>/<iframe> HTML"
                )


def test_vibrational_viewer_replaced_with_honest_notice_while_plain_html_preserved(
    tmp_path: Path,
):
    """Script-bearing HTML outputs become honest notices; plain HTML outputs pass through unchanged."""
    # Rewritten N2 showcase notebook uses static figures (no raw <script> viewer blobs)
    n2_src = NOTEBOOKS_DIR / "01_N2_dinitrogen.ipynb"
    n2_dst = tmp_path / n2_src.name
    n2_stats = prepare_notebook_for_lite(n2_src, n2_dst)
    assert n2_stats["replaced_interactive_outputs"] == 0
    assert n2_stats["populated_code_cells"] == n2_stats["code_cells"]

    # Synthetic notebook with both a plain HTML table and an inline-script vibrational viewer output
    plain_table = "<table><tr><th>Mode</th><th>cm^-1</th></tr><tr><td>1</td><td>2359</td></tr></table>"
    synth_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["display(table)"],
                "outputs": [
                    {
                        "output_type": "display_data",
                        "metadata": {},
                        "data": {"text/html": plain_table},
                    }
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "source": ["show_vibrations()"],
                "outputs": [
                    {
                        "output_type": "display_data",
                        "metadata": {},
                        "data": {
                            "text/html": "<div id='phatpsy_vib_1'></div><script>console.log(1)</script>"
                        },
                    }
                ],
            },
        ],
    }
    synth_src = tmp_path / "synthetic_in.ipynb"
    synth_dst = tmp_path / "synthetic_out.ipynb"
    synth_src.write_text(json.dumps(synth_nb), encoding="utf-8")
    stats = prepare_notebook_for_lite(synth_src, synth_dst)

    assert stats["replaced_interactive_outputs"] == 1
    assert stats["trimmed_outputs"] == 0
    out_nb = json.loads(synth_dst.read_text(encoding="utf-8"))
    assert "kernelspec" not in out_nb["metadata"]
    assert out_nb["cells"][0]["outputs"][0]["data"]["text/html"] == plain_table
    replaced = out_nb["cells"][1]["outputs"][0]["data"]["text/html"]
    assert "Interactive 3D Viewer Unavailable in Sandboxed Browser Preview" in replaced
    assert "vibrational-mode viewer" in replaced
    assert "phatpsy serve" in replaced
    assert "<script" not in replaced.lower()
