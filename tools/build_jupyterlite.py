#!/usr/bin/env python3
"""Build and verify the read-first JupyterLite tutorial site for PHATPSY 2.0.

Ruling:
- Notebooks are viewable in the browser with precomputed outputs only (read-first).
- Pyodide / browser WebAssembly cannot run PHATPSY 2.0's Fortran 2018 core
  (`_phatpsy_core`), so no Python/Pyodide kernel is bundled and no in-browser
  execution is claimed.
- Live calculations run locally via the PHATPSY CLI, Python API, or local Web
  Console (`phatpsy serve`).

Usage:
    # Build into site/lite and run full build + link verification
    python tools/build_jupyterlite.py --output-dir site/lite --verify

    # Run verification only against an existing site/ build
    python tools/build_jupyterlite.py --output-dir site/lite --verify-only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "site" / "lite"
SITE_BASE_URL = "https://jacks9.github.io/phatpsy2"
LITE_URL_PREFIX = f"{SITE_BASE_URL}/lite"

# Size guards for fast browser loading in JupyterLite.
# Notebook 04 has two ~5.5 MB embedded WebGL 3D volumetric orbital HTML outputs
# that are replaced with a lightweight read-first notice in the browser preview.
MAX_HTML_OUTPUT_BYTES = 1_000_000  # 1.0 MB per single HTML output block
MAX_STAGED_NOTEBOOK_BYTES = 2_500_000  # 2.5 MB per staged .ipynb file

START_HERE_NOTEBOOK = "00_Start_Here_Read_First.ipynb"


@dataclass(frozen=True)
class TutorialNotebookSpec:
    filename: str
    rung: str
    title: str
    summary: str


TUTORIAL_NOTEBOOKS: tuple[TutorialNotebookSpec, ...] = (
    TutorialNotebookSpec(
        filename="01_N2_dinitrogen.ipynb",
        rung="Rung 1a",
        title="N2 Dinitrogen Triple Bond (Localized VB)",
        summary="Homonuclear N2 triple bond (CAS(6e,6o), DZ/bond_local) + heritage comparison.",
    ),
    TutorialNotebookSpec(
        filename="02_CO_carbon_monoxide.ipynb",
        rung="Rung 1b",
        title="CO Carbon Monoxide Dative-pi Triple Bond",
        summary="Polar neutral dative-pi CO triple bond (zero formal charges, C^delta- O^delta+ dipole).",
    ),
    TutorialNotebookSpec(
        filename="13_NO_open_shell_radical.ipynb",
        rung="Rung 2a",
        title="NO Open-Shell Doublet Radical (X 2Pi)",
        summary="Explicit open-shell spin framing (net_spin=1, 2c-3e pi bond, MaskedVB CAS(7e,6o)).",
    ),
    TutorialNotebookSpec(
        filename="12_LiF_Diabatic_Crossing.ipynb",
        rung="Rung 2b",
        title="LiF Diabatic vs. Adiabatic Crossing",
        summary="Strictly 1-center ionic/covalent diabats, 2-state NOCI, and avoided crossing.",
    ),
    TutorialNotebookSpec(
        filename="04_EO_to_AA_isomerization.ipynb",
        rung="Rung 3",
        title="EO -> AA Stepwise Diradical Isomerization",
        summary="Two-step polyatomic pathway (EO -> TS1 -> BIRAD -> TS2 -> AA, MaskedVB CAS(4e,4o)).",
    ),
    TutorialNotebookSpec(
        filename="03_H2O_water.ipynb",
        rung="Rung 4",
        title="H2O Orbital-Optimized Dynamic Correlation",
        summary="Bent water MaskedVB CAS(4e,4o) + mutually exclusive OO-MC-PDFT and OO-PT2.",
    ),
    TutorialNotebookSpec(
        filename="11_Dynamic_Correlation_OO_PT2_and_OO_MCPDFT.ipynb",
        rung="Rung 3/4 companion",
        title="Post-VB Dynamic Correlation (OO-PT2 & OO-MC-PDFT on EO)",
        summary="Strict vs. 1-hop OO-MC-PDFT and OO-PT2 localization-price comparison on EO/TS1.",
    ),
    TutorialNotebookSpec(
        filename="05_Bulk_Ni13_cluster.ipynb",
        rung="Rung 5a",
        title="Bulk FCC Nickel (Ni1/Ni12 Embedded Cuboctahedron)",
        summary="Finite embedded Ni1/Ni12 cluster (exact_backprojected, FM vs. AFM, priced localization, TM-C1..TM-C7).",
    ),
    TutorialNotebookSpec(
        filename="06_Ni100_clean_slab.ipynb",
        rung="Rung 5b",
        title="Clean Ni(100) Surface Plaquette (Ni4/Ni9)",
        summary="Finite embedded Ni4/Ni9(100) plaquette (1-hop OO-MC-PDFT, FM vs. AFM, cluster IP vs. Phi_(100)).",
    ),
    TutorialNotebookSpec(
        filename="14_CO_on_Ni100_chemisorption.ipynb",
        rung="Rung 5c",
        title="CO Chemisorption on Ni(100) (Multi-Site & Blyholder)",
        summary="Multi-site top/bridge/hollow CO/Ni4/Ni9 + variational Blyholder decomposition (theta -> 0 singleton limit).",
    ),
)

LITE_LINK_PATTERN = re.compile(
    r"(?:https://jacks9\.github\.io/phatpsy2|/phatpsy2)/lite(?:/[^\s)\"'>]*)?"
)
INTERACTIVE_HTML_PATTERN = re.compile(r"<(?:script|iframe)\b", re.IGNORECASE)


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _make_trimmed_html_notice(filename: str, cell_index: int, original_bytes: int) -> str:
    size_str = _format_mb(original_bytes)
    return (
        "<div style=\"border:1px solid #5c6bc0;border-left:4px solid #3949ab;"
        "border-radius:6px;padding:12px 16px;margin:8px 0;"
        "background:#f5f7ff;color:#1a237e;font-family:system-ui,-apple-system,sans-serif;"
        "font-size:14px;line-height:1.5;\">"
        "<strong>Large Interactive 3D Viewer Omitted in Browser Preview</strong><br>"
        f"Cell {cell_index} of <code>{filename}</code> contains an embedded "
        f"<code>{size_str}</code> WebGL 3D volumetric orbital viewer. "
        "It is omitted from this read-first JupyterLite preview so the notebook loads "
        "quickly in the browser (all plots, tables, frequencies, and IRC figures remain "
        "intact).<br>"
        "To inspect the full 3D orbital viewer or run live calculations, clone the "
        "repository and open <code>notebooks/"
        f"{filename}</code> in local Jupyter or launch the local Web Console "
        "(<code>phatpsy serve</code>)."
        "</div>"
    )


def _classify_interactive_viewer(html_str: str) -> str:
    """Return a concise user-facing label for an interactive HTML viewer output."""
    lower = html_str[:2000].lower()
    if "phatpsy_vib_" in lower:
        return "interactive 3D vibrational-mode viewer"
    if "phatpsy_eom_" in lower:
        return "interactive 3D transition / excited-state viewer"
    if "<iframe" in lower and any(tok in lower for tok in ("pathway", "irc", "trajectory")):
        return "interactive 3D reaction-pathway viewer"
    return "interactive HTML/JavaScript viewer"


def _make_interactive_viewer_notice(filename: str, cell_index: int, viewer_label: str) -> str:
    """Build a static fallback notice for interactive HTML viewers blocked by JupyterLab's sanitizer."""
    return (
        "<div style=\"border:1px solid #5c6bc0;border-left:4px solid #3949ab;"
        "border-radius:6px;padding:12px 16px;margin:8px 0;"
        "background:#f5f7ff;color:#1a237e;font-family:system-ui,-apple-system,sans-serif;"
        "font-size:14px;line-height:1.5;\">"
        "<strong>Interactive 3D Viewer Unavailable in Sandboxed Browser Preview</strong><br>"
        f"Cell {cell_index} of <code>{filename}</code> contains an embedded {viewer_label}. "
        "JupyterLite's read-first HTML sanitizer strips embedded <code>&lt;script&gt;</code> "
        "and <code>&lt;iframe&gt;</code> viewers in untrusted browser previews (all numerical "
        "tables, frequencies, energies, and static plots in this notebook remain intact).<br>"
        "To interact with the 3D viewer or run live calculations, clone the repository and open "
        f"<code>notebooks/{filename}</code> in local Jupyter or launch the local Web Console "
        "(<code>phatpsy serve</code>)."
        "</div>"
    )


def prepare_notebook_for_lite(
    src_path: Path,
    dst_path: Path,
    max_html_bytes: int = MAX_HTML_OUTPUT_BYTES,
) -> dict[str, int]:
    """Copy a tutorial notebook to staging for read-first JupyterLite preview.

    Staging transforms (committed repo notebooks are never modified):
    - Strip ``metadata.kernelspec`` so staged notebooks do not request a
      missing Python kernel (``language_info`` is preserved for syntax
      highlighting).
    - Replace oversized embedded HTML blobs (> ``max_html_bytes``) with a
      lightweight read-first notice.
    - Replace script-bearing and iframe-bearing ``text/html`` outputs with an
      honest static notice, because JupyterLab's untrusted-output sanitizer
      strips both ``<script>`` and ``<iframe>`` tags in JupyterLite.

    Returns summary statistics: code_cells, populated_code_cells, trimmed_outputs,
    replaced_interactive_outputs, src_bytes, dst_bytes.
    """
    raw_text = src_path.read_text(encoding="utf-8")
    nb = json.loads(raw_text)

    # Strip kernelspec so read-first JupyterLite does not request a missing Python kernel.
    metadata = nb.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("kernelspec", None)

    code_cells = 0
    populated_code_cells = 0
    trimmed_outputs = 0
    replaced_interactive_outputs = 0

    for cell_idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        code_cells += 1
        outputs = cell.get("outputs", [])
        if outputs:
            populated_code_cells += 1
        for out in outputs:
            data = out.get("data")
            if not isinstance(data, dict) or "text/html" not in data:
                continue
            html_payload = data["text/html"]
            serialized = json.dumps(html_payload)
            if len(serialized) > max_html_bytes:
                data["text/html"] = _make_trimmed_html_notice(
                    src_path.name, cell_idx, len(serialized)
                )
                trimmed_outputs += 1
                continue
            html_str = (
                html_payload
                if isinstance(html_payload, str)
                else "".join(html_payload)
            )
            if INTERACTIVE_HTML_PATTERN.search(html_str):
                viewer_label = _classify_interactive_viewer(html_str)
                data["text/html"] = _make_interactive_viewer_notice(
                    src_path.name, cell_idx, viewer_label
                )
                replaced_interactive_outputs += 1

    if populated_code_cells != code_cells:
        raise ValueError(
            f"{src_path.name}: only {populated_code_cells}/{code_cells} code cells "
            "have precomputed outputs. Read-first JupyterLite requires 100% populated outputs."
        )

    dst_path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    src_bytes = src_path.stat().st_size
    dst_bytes = dst_path.stat().st_size
    if dst_bytes > MAX_STAGED_NOTEBOOK_BYTES:
        raise ValueError(
            f"{src_path.name}: staged size {_format_mb(dst_bytes)} exceeds "
            f"browser budget {_format_mb(MAX_STAGED_NOTEBOOK_BYTES)}."
        )

    return {
        "code_cells": code_cells,
        "populated_code_cells": populated_code_cells,
        "trimmed_outputs": trimmed_outputs,
        "replaced_interactive_outputs": replaced_interactive_outputs,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
    }


def build_start_here_notebook(dst_path: Path) -> None:
    """Create a lightweight read-first orientation notebook for JupyterLite."""
    rows = "\n".join(
        f"| **{spec.rung}** | [`{spec.filename}`](./{spec.filename}) | {spec.summary} |"
        for spec in TUTORIAL_NOTEBOOKS
    )
    markdown_text = f"""# PHATPSY 2.0 Tutorial Notebooks (Read-First Browser Preview)

Welcome to the browser preview of the **PHATPSY 2.0** tutorial ladder (Rungs 1–4 + LiF).

> **Read-First Notice — No In-Browser Execution:**
> All notebooks in this workspace are shipped with **100% precomputed outputs** (energies, tables, plots, and diagnostics) for immediate inspection in your browser.
>
> **Pyodide / browser WebAssembly cannot compile or run PHATPSY 2.0's Fortran 2018 + LAPACK computational core (`_phatpsy_core`).** No Python kernel is bundled here, and cells are not executed in the browser.
>
> To run calculations live, modify geometries, or explore interactive 3D volumetric orbitals, install PHATPSY 2.0 locally (`./make_build_test.sh`) and use the **local Web Console (`phatpsy serve`)**, the CLI (`phatpsy vb`), or a local Jupyter server.

## Included Tutorial Notebooks

Open any notebook from the file browser on the left (or click a link below):

| Rung | Notebook | What It Covers |
| :--- | :--- | :--- |
{rows}

## Note on Interactive 3D Viewers

JupyterLite runs notebooks in a sandboxed read-first preview where embedded `<script>` and `<iframe>` viewers (vibrational modes, reaction pathways, and >5 MB volumetric orbitals in `04_EO_to_AA_isomerization.ipynb`) are replaced with lightweight notices while preserving all numerical tables, harmonic spectra, energies, and static plots. To interact with the 3D viewers, open the notebooks in local Jupyter or launch the local Web Console (`phatpsy serve`).

## Links

- [PHATPSY 2.0 Online Manual & Tutorial Hub]({SITE_BASE_URL}/user/tutorials/)
- [Installation & Local Setup]({SITE_BASE_URL}/user/getting-started/install/)
- [Local Web Console (`phatpsy serve`)]({SITE_BASE_URL}/user/api/getting-started/#web-console)
- [GitHub Repository](https://github.com/JackS9/phatpsy2)
"""

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "phatpsy-read-first-intro",
                "metadata": {},
                "source": markdown_text.splitlines(keepends=True),
            }
        ],
        "metadata": {
            "language_info": {"name": "markdown"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    dst_path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def _resolve_jupyter_exe() -> list[str]:
    """Locate the `jupyter` executable in the active Python environment."""
    # Do not call .resolve() on sys.executable: in a venv, .venv/bin/python is a
    # symlink to the base interpreter whose bin/ does not contain venv scripts.
    bin_dir = Path(sys.executable).parent
    candidate = bin_dir / "jupyter"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return [str(candidate), "lite"]
    return [sys.executable, "-m", "jupyterlite_core"]


def build_site(output_dir: Path, notebooks_dir: Path = NOTEBOOKS_DIR) -> dict[str, dict[str, int]]:
    """Stage tutorial notebooks and build the static read-first JupyterLite site."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    stats: dict[str, dict[str, int]] = {}
    with tempfile.TemporaryDirectory(prefix="phatpsy_jupyterlite_") as tmp_str:
        tmp_dir = Path(tmp_str)
        content_dir = tmp_dir / "content"
        content_dir.mkdir(parents=True, exist_ok=True)

        # Configure JupyterLite branding; disable automatic kernel startup so opening
        # read-first notebooks never triggers a dead-end "Select Kernel" dialog.
        lite_config = {
            "jupyter-lite-schema-version": 0,
            "jupyter-config-data": {
                "appName": "PHATPSY 2.0 Tutorials (Read-First)",
                "exposeAppInBrowser": False,
                "notebookStartsKernel": "false",
            },
        }
        (tmp_dir / "jupyter-lite.json").write_text(
            json.dumps(lite_config, indent=2) + "\n",
            encoding="utf-8",
        )

        build_start_here_notebook(content_dir / START_HERE_NOTEBOOK)

        for spec in TUTORIAL_NOTEBOOKS:
            src = notebooks_dir / spec.filename
            if not src.is_file():
                raise FileNotFoundError(f"Missing tutorial notebook: {src}")
            dst = content_dir / spec.filename
            stats[spec.filename] = prepare_notebook_for_lite(src, dst)

        cmd = [
            *_resolve_jupyter_exe(),
            "build",
            "--lite-dir",
            str(tmp_dir),
            "--contents",
            str(content_dir),
            "--output-dir",
            str(output_dir),
            "--no-sourcemaps",
            "--ignore-sys-prefix",
        ]
        result = subprocess.run(
            cmd,
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            raise RuntimeError(f"jupyter lite build failed with exit code {result.returncode}")

    return stats


def _extract_lite_links_from_text(text: str) -> list[str]:
    return [m.group(0).rstrip(".,;:") for m in LITE_LINK_PATTERN.finditer(text)]


def verify_site(
    output_dir: Path,
    docs_dir: Path = DOCS_DIR,
    site_dir: Path | None = None,
) -> list[str]:
    """Verify the built JupyterLite site, staged notebooks, and all docs links.

    Returns a list of error strings (empty list means all checks passed).
    """
    errors: list[str] = []
    output_dir = output_dir.resolve()

    # 1. Core JupyterLite files exist
    required_files = [
        output_dir / "index.html",
        output_dir / "lab" / "index.html",
        output_dir / "notebooks" / "index.html",
        output_dir / "api" / "contents" / "all.json",
    ]
    for req in required_files:
        if not req.is_file():
            errors.append(f"Missing required JupyterLite artifact: {req}")

    if errors:
        return errors

    # 2. Enforce read-first ruling: no Pyodide / WASM kernel artifacts bundled
    for path in output_dir.rglob("*"):
        name_lower = path.name.lower()
        if "pyodide" in name_lower or name_lower.endswith(".wasm"):
            errors.append(
                f"Forbidden in-browser execution artifact found in read-first build: {path}"
            )

    # 2b. Verify notebookStartsKernel is disabled in built jupyter-lite.json
    lite_json_path = output_dir / "jupyter-lite.json"
    if not lite_json_path.is_file():
        errors.append(f"Missing built JupyterLite config: {lite_json_path}")
    else:
        lite_cfg = json.loads(lite_json_path.read_text(encoding="utf-8"))
        cfg_data = lite_cfg.get("jupyter-config-data", {})
        if str(cfg_data.get("notebookStartsKernel", "")).lower() != "false":
            errors.append(
                "Built jupyter-lite.json must set jupyter-config-data.notebookStartsKernel='false' "
                "to prevent dead-end kernel selection dialogs in read-first mode."
            )

    # 3. Verify contents API index and staged notebooks
    contents_index = json.loads(
        (output_dir / "api" / "contents" / "all.json").read_text(encoding="utf-8")
    )
    indexed_names = {
        item.get("name")
        for item in contents_index.get("content", [])
        if isinstance(item, dict)
    }

    expected_files = [START_HERE_NOTEBOOK] + [s.filename for s in TUTORIAL_NOTEBOOKS]
    files_dir = output_dir / "files"
    for fname in expected_files:
        fpath = files_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing staged notebook in {files_dir}: {fname}")
            continue
        if fname not in indexed_names:
            errors.append(f"Staged notebook not indexed in api/contents/all.json: {fname}")
        size_bytes = fpath.stat().st_size
        if size_bytes > MAX_STAGED_NOTEBOOK_BYTES:
            errors.append(
                f"Staged notebook {fname} is {_format_mb(size_bytes)} "
                f"(exceeds {_format_mb(MAX_STAGED_NOTEBOOK_BYTES)} budget)"
            )
        nb = json.loads(fpath.read_text(encoding="utf-8"))
        if isinstance(nb.get("metadata"), dict) and "kernelspec" in nb["metadata"]:
            errors.append(
                f"Staged notebook {fname} still carries metadata.kernelspec "
                "(read-first JupyterLite must strip kernelspec to avoid kernel dialogs)"
            )
        if fname != START_HERE_NOTEBOOK:
            code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
            if not code_cells:
                errors.append(f"Tutorial notebook {fname} has no code cells")
            missing = sum(1 for c in code_cells if not c.get("outputs"))
            if missing:
                errors.append(
                    f"Tutorial notebook {fname} has {missing}/{len(code_cells)} "
                    "code cells without precomputed outputs"
                )
            for cell_idx, cell in enumerate(nb.get("cells", [])):
                for out in cell.get("outputs", []):
                    data = out.get("data")
                    if not isinstance(data, dict) or "text/html" not in data:
                        continue
                    hval = data["text/html"]
                    hstr = hval if isinstance(hval, str) else "".join(hval)
                    if INTERACTIVE_HTML_PATTERN.search(hstr):
                        errors.append(
                            f"Staged notebook {fname} cell {cell_idx} still contains "
                            "raw <script>/<iframe> HTML that JupyterLite's sanitizer strips"
                        )

    # 4. Link check across docs/*.md (and built site/*.html if present)
    checked_links: list[tuple[str, str]] = []
    for md_file in sorted(docs_dir.rglob("*.md")):
        rel = str(md_file.relative_to(REPO_ROOT))
        for url in _extract_lite_links_from_text(md_file.read_text(encoding="utf-8")):
            checked_links.append((rel, url))

    if site_dir is not None and site_dir.is_dir():
        for html_file in sorted(site_dir.rglob("*.html")):
            # Skip inside site/lite itself
            if output_dir in html_file.resolve().parents:
                continue
            rel = str(html_file.relative_to(site_dir))
            for url in _extract_lite_links_from_text(
                html_file.read_text(encoding="utf-8", errors="ignore")
            ):
                checked_links.append((f"site/{rel}", url))

    if not checked_links:
        errors.append("No JupyterLite links found in docs/ — landing/tutorial cards must link to lite/.")

    for source_label, url in checked_links:
        parsed = urlparse(url)
        # Strip /phatpsy2/lite prefix
        path_part = parsed.path
        if path_part.startswith("/phatpsy2/lite"):
            subpath = path_part[len("/phatpsy2/lite"):].lstrip("/")
        else:
            errors.append(f"{source_label}: unexpected JupyterLite URL path {url!r}")
            continue

        if not subpath:
            target = output_dir / "index.html"
        elif subpath.endswith("/"):
            target = output_dir / subpath / "index.html"
        else:
            target = output_dir / subpath
            if target.is_dir():
                target = target / "index.html"

        if not target.is_file():
            errors.append(
                f"{source_label}: broken JupyterLite link {url!r} "
                f"(resolved target {target} does not exist)"
            )

        qs = parse_qs(parsed.query)
        for nb_param in qs.get("path", []):
            nb_target = files_dir / nb_param
            if not nb_target.is_file():
                errors.append(
                    f"{source_label}: JupyterLite ?path={nb_param!r} in {url!r} "
                    f"does not exist in {files_dir}"
                )
            elif nb_param not in indexed_names:
                errors.append(
                    f"{source_label}: JupyterLite ?path={nb_param!r} in {url!r} "
                    "is not indexed in api/contents/all.json"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify the PHATPSY 2.0 read-first JupyterLite tutorial site."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Target output directory for JupyterLite build (default: site/lite).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="Optional built MkDocs site directory for HTML link checking (default: output_dir.parent).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run build verification and link checking after building.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip building and run verification/link checks against --output-dir only.",
    )
    args = parser.parse_args(argv)

    site_dir = args.site_dir if args.site_dir is not None else args.output_dir.parent

    if not args.verify_only:
        stats = build_site(args.output_dir)
        print(f"Built read-first JupyterLite site at {args.output_dir}:")
        for fname, info in stats.items():
            notes: list[str] = []
            if info["trimmed_outputs"]:
                notes.append(f"trimmed {info['trimmed_outputs']} oversized HTML output(s)")
            if info.get("replaced_interactive_outputs"):
                notes.append(
                    f"replaced {info['replaced_interactive_outputs']} interactive HTML viewer(s) with notice"
                )
            note = f" ({'; '.join(notes)})" if notes else ""
            print(
                f"  - {fname}: {info['populated_code_cells']}/{info['code_cells']} cells, "
                f"{info['src_bytes'] / 1024:.1f} KB -> {info['dst_bytes'] / 1024:.1f} KB{note}"
            )

    if args.verify or args.verify_only:
        errors = verify_site(args.output_dir, site_dir=site_dir)
        if errors:
            sys.stderr.write(
                f"JupyterLite verification failed with {len(errors)} issue(s):\n"
            )
            for err in errors:
                sys.stderr.write(f"  - {err}\n")
            return 1
        print(
            f"JupyterLite verification passed: {len(TUTORIAL_NOTEBOOKS)} tutorial notebooks + "
            f"{START_HERE_NOTEBOOK} indexed, read-first guards and all docs links verified."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
