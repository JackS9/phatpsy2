#!/usr/bin/env python3
"""
tools/check_tutorial_sync.py

Automated synchronization checker for PHATPSY 2.0 tutorial rungs 1-4 + LiF across
canonical YAML decks, committed datasets, read-first Jupyter notebooks, Web Console
registrations, MkDocs / GitHub Pages documentation, and JupyterLite staging.

Design invariants:
- Strictly read-only: never rewrites decks, datasets, manifests, notebooks, or docs.
- Lightweight & fast (< 1 s): pure Python stdlib + PyYAML; requires no Fortran
  `_phatpsy_core` extension or FastAPI runtime so it runs on both full CI and the
  docs-only fast path.
- Actionable drift reports: every failure names the rung, surface, check name,
  expected value, and actual value so a human can rule on it directly.

Usage:
    python tools/check_tutorial_sync.py
    python tools/check_tutorial_sync.py --verbose
    python tools/check_tutorial_sync.py --json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data" / "tutorial_sync_manifest.json"
START_HERE_NOTEBOOK = "00_Start_Here_Read_First.ipynb"

LITE_LINK_PATTERN = re.compile(
    r"(?:https://jacks9\.github\.io/phatpsy2|/phatpsy2)/lite(?:/[^\s)\"'>]*)?"
)
MD_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
EXAMPLE_YAML_REF_PATTERN = re.compile(r"\bexamples/([A-Za-z0-9_.-]+\.yaml)\b")

# Execution-claims guard patterns: detect positive claims that Fortran / PHATPSY
# runs or executes in the browser, Pyodide, JupyterLite, or WebAssembly.
BROWSER_EXEC_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:fortran|_phatpsy_core|phatpsy(?:\s+2\.0)?\s+calculations?)\b[^.!?\n]*"
        r"\b(?:runs?|executes?|compiles?)\b[^.!?\n]*"
        r"\b(?:in[- ]the[- ]browser|in[- ]your[- ]browser|in[- ]browser|pyodide|webassembly|wasm|jupyterlite)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pyodide|webassembly|wasm|jupyterlite)\b[^.!?\n]*"
        r"\b(?:runs?|executes?|compiles?)\b[^.!?\n]*"
        r"\b(?:fortran|_phatpsy_core|phatpsy|live\s+calculations?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bin[- ]browser\s+(?:fortran|phatpsy|live)\s+execution\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:run|execute)\s+(?:live\s+)?(?:fortran|phatpsy)\s+(?:calculations?\s+)?in\s+(?:the\s+|your\s+)?browser\b",
        re.IGNORECASE,
    ),
)
NEGATION_PATTERN = re.compile(
    r"\b(?:cannot|can't|never|no|not|without|does\s+not|doesn't|unable\s+to|forbid\w*|prohibit\w*)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DriftFinding:
    rung: str
    surface: str
    check: str
    expected: str
    actual: str
    location: str
    detail: str = ""


@dataclass
class SyncReport:
    findings: list[DriftFinding]
    checks_run: int
    duration_s: float

    @property
    def ok(self) -> bool:
        return len(self.findings) == 0


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_json_path(data: Any, path: list[str | int]) -> tuple[bool, Any]:
    cur = data
    for key in path:
        if isinstance(key, int):
            if not isinstance(cur, list) or not (0 <= key < len(cur)):
                return False, None
            cur = cur[key]
        else:
            if not isinstance(cur, dict) or key not in cur:
                return False, None
            cur = cur[key]
    return True, cur


def _extract_ast_constant(py_path: Path, const_name: str) -> Any:
    """Extract a top-level literal constant (tuple/list/dict) from a Python file via AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == const_name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == const_name and node.value is not None:
                return ast.literal_eval(node.value)
    return None


def _extract_jupyterlite_manifest_filenames(build_script: Path) -> set[str]:
    """Extract filename strings from TUTORIAL_NOTEBOOKS in tools/build_jupyterlite.py via AST."""
    tree = ast.parse(build_script.read_text(encoding="utf-8"), filename=str(build_script))
    filenames: set[str] = set()
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "TUTORIAL_NOTEBOOKS" for t in node.targets):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "TUTORIAL_NOTEBOOKS":
                value = node.value
        if isinstance(value, (ast.Tuple, ast.List)):
            for elt in value.elts:
                if isinstance(elt, ast.Call):
                    for kw in elt.keywords:
                        if kw.arg == "filename" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            filenames.add(kw.value.value)
                    if elt.args and isinstance(elt.args[0], ast.Constant) and isinstance(elt.args[0].value, str):
                        filenames.add(elt.args[0].value)
    return filenames


def _extract_notebooks_workflow_entries(workflow_path: Path) -> set[str]:
    """Extract notebook paths from NOTEBOOKS=(...) in .github/workflows/notebooks.yml."""
    text = workflow_path.read_text(encoding="utf-8")
    return set(re.findall(r"notebooks/[A-Za-z0-9_.-]+\.ipynb", text))


def _notebook_all_text(nb_data: dict[str, Any]) -> tuple[str, str, str]:
    """Return (markdown_text, code_source_text, outputs_text) for a parsed .ipynb."""
    md_parts: list[str] = []
    code_parts: list[str] = []
    out_parts: list[str] = []
    for cell in nb_data.get("cells", []):
        ctype = cell.get("cell_type")
        raw_src = cell.get("source", [])
        src = raw_src if isinstance(raw_src, str) else "".join(raw_src)
        if ctype == "markdown":
            md_parts.append(src)
        elif ctype == "code":
            code_parts.append(src)
            for out in cell.get("outputs", []):
                if "text" in out:
                    t = out["text"]
                    out_parts.append(t if isinstance(t, str) else "".join(t))
                data = out.get("data", {})
                if isinstance(data, dict):
                    for mime in ("text/plain", "text/markdown"):
                        val = data.get(mime)
                        if isinstance(val, str):
                            out_parts.append(val)
                        elif isinstance(val, list):
                            out_parts.append("".join(val))
    return "\n".join(md_parts), "\n".join(code_parts), "\n".join(out_parts)


def _find_forbidden_browser_exec_claims(text: str) -> list[tuple[int, str]]:
    """Return list of (line_number, excerpt) for un-negated in-browser Fortran claims."""
    hits: list[tuple[int, str]] = []
    in_code_block = False
    for line_num, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        # Check sentence-by-sentence so a negation in an adjacent sentence doesn't mask a claim
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            for pat in BROWSER_EXEC_CLAIM_PATTERNS:
                if pat.search(sentence) and not NEGATION_PATTERN.search(sentence):
                    hits.append((line_num, sentence.strip()[:140]))
                    break
    return hits


def check_tutorial_sync(
    repo_root: Path | None = None,
    manifest_path: Path | None = None,
) -> SyncReport:
    """Run all tutorial synchronization checks and return a structured SyncReport."""
    t0 = time.monotonic()
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    mpath = Path(manifest_path).resolve() if manifest_path is not None else (root / "data" / "tutorial_sync_manifest.json")

    findings: list[DriftFinding] = []
    checks_run = 0

    def add_finding(
        rung: str,
        surface: str,
        check: str,
        expected: str,
        actual: str,
        location: str,
        detail: str = "",
    ) -> None:
        findings.append(
            DriftFinding(
                rung=rung,
                surface=surface,
                check=check,
                expected=expected,
                actual=actual,
                location=location,
                detail=detail,
            )
        )

    def tick() -> None:
        nonlocal checks_run
        checks_run += 1

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    rungs = manifest.get("rungs", [])

    # Preload shared surface files
    app_py = root / "phatpsy" / "api" / "app.py"
    console_tutorial_examples = _extract_ast_constant(app_py, "CONSOLE_TUTORIAL_EXAMPLES") if app_py.is_file() else None
    console_diabatic_examples = _extract_ast_constant(app_py, "CONSOLE_DIABATIC_EXAMPLES") if app_py.is_file() else None
    tutorial_by_id = {
        e["id"]: e for e in (console_tutorial_examples or ()) if isinstance(e, dict) and "id" in e
    }
    diabatic_by_id = {
        e["id"]: e for e in (console_diabatic_examples or ()) if isinstance(e, dict) and "id" in e
    }

    build_lite_py = root / "tools" / "build_jupyterlite.py"
    lite_manifest_names = (
        _extract_jupyterlite_manifest_filenames(build_lite_py) if build_lite_py.is_file() else set()
    )

    nb_workflow_path = root / ".github" / "workflows" / "notebooks.yml"
    nb_workflow_entries = (
        _extract_notebooks_workflow_entries(nb_workflow_path) if nb_workflow_path.is_file() else set()
    )

    nb_readme_path = root / "notebooks" / "README.md"
    nb_readme_text = nb_readme_path.read_text(encoding="utf-8") if nb_readme_path.is_file() else ""

    mkdocs_yml_path = root / "mkdocs.yml"
    mkdocs_yml_text = mkdocs_yml_path.read_text(encoding="utf-8") if mkdocs_yml_path.is_file() else ""

    tutorials_index_path = root / "docs" / "user" / "tutorials" / "index.md"
    tutorials_index_text = tutorials_index_path.read_text(encoding="utf-8") if tutorials_index_path.is_file() else ""

    user_index_path = root / "docs" / "user" / "index.md"
    user_index_text = user_index_path.read_text(encoding="utf-8") if user_index_path.is_file() else ""

    docs_index_path = root / "docs" / "index.md"
    docs_index_text = docs_index_path.read_text(encoding="utf-8") if docs_index_path.is_file() else ""

    checked_docs_pages: set[Path] = set()
    checked_notebooks: set[Path] = set()

    # ------------------------------------------------------------------
    # Per-rung checks
    # ------------------------------------------------------------------
    for rung_cfg in rungs:
        rung_label = rung_cfg["label"]

        # 1. Canonical deck presence, SHA-256 hash, and YAML self-consistency
        for deck_cfg in rung_cfg.get("decks", []):
            rel_deck = deck_cfg["path"]
            deck_path = root / rel_deck
            tick()
            if not deck_path.is_file():
                add_finding(
                    rung_label,
                    f"Deck ({rel_deck})",
                    "canonical_deck_presence",
                    f"file exists at {rel_deck}",
                    "missing",
                    rel_deck,
                )
                continue

            # SHA-256 check
            tick()
            actual_sha = _sha256_file(deck_path)
            expected_sha = deck_cfg["sha256"]
            if actual_sha != expected_sha:
                add_finding(
                    rung_label,
                    f"Deck ({rel_deck})",
                    "canonical_deck_sha256",
                    expected_sha,
                    actual_sha,
                    rel_deck,
                    "Canonical YAML deck bytes changed. Verify all downstream surfaces (dataset, notebook, Console, docs) and update data/tutorial_sync_manifest.json deliberately if the change is intended.",
                )

            # YAML parse & structural self-consistency
            tick()
            try:
                parsed = yaml.safe_load(deck_path.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                add_finding(
                    rung_label,
                    f"Deck ({rel_deck})",
                    "canonical_deck_yaml_parse",
                    "valid YAML",
                    f"YAMLError: {exc}",
                    rel_deck,
                )
                continue

            if not isinstance(parsed, dict):
                add_finding(
                    rung_label,
                    f"Deck ({rel_deck})",
                    "canonical_deck_yaml_structure",
                    "YAML mapping",
                    type(parsed).__name__,
                    rel_deck,
                )
                continue

            control = parsed.get("control") or {}
            if not isinstance(control, dict):
                control = {}

            exp_method = deck_cfg.get("expected_method")
            actual_method = control.get("method", "phatpsy_scf")
            if exp_method is not None:
                tick()
                if actual_method != exp_method:
                    add_finding(
                        rung_label,
                        f"Deck ({rel_deck})",
                        "deck_method",
                        exp_method,
                        str(actual_method),
                        rel_deck,
                    )

            exp_basis = deck_cfg.get("expected_basis")
            actual_default_basis = control.get("default_basis")
            if exp_basis is not None:
                tick()
                if actual_default_basis != exp_basis:
                    add_finding(
                        rung_label,
                        f"Deck ({rel_deck})",
                        "deck_default_basis",
                        exp_basis,
                        str(actual_default_basis),
                        rel_deck,
                    )

            if deck_cfg.get("check_atom_basis_matches_default") and actual_default_basis:
                tick()
                geometry = parsed.get("geometry") or []
                mismatched = [
                    f"{atom.get('id', '?')}={atom.get('basis')}"
                    for atom in geometry
                    if isinstance(atom, dict) and atom.get("basis") and atom.get("basis") != actual_default_basis
                ]
                if mismatched:
                    add_finding(
                        rung_label,
                        f"Deck ({rel_deck})",
                        "deck_atom_basis_consistency",
                        f"all atoms match default_basis={actual_default_basis}",
                        ", ".join(mismatched),
                        rel_deck,
                    )

            exp_net_spin = deck_cfg.get("expected_net_spin")
            if exp_net_spin is not None:
                tick()
                actual_net_spin = parsed.get("net_spin", 0)
                if actual_net_spin != exp_net_spin:
                    add_finding(
                        rung_label,
                        f"Deck ({rel_deck})",
                        "deck_net_spin",
                        str(exp_net_spin),
                        str(actual_net_spin),
                        rel_deck,
                    )

            exp_phys_spin = deck_cfg.get("expected_physical_net_spin")
            if exp_phys_spin is not None:
                tick()
                # Compute physical_net_spin purely from geometry valence_config (YAML key physical_net_spin is dead per R2)
                actual_phys_spin = _compute_physical_net_spin(parsed)
                if actual_phys_spin != exp_phys_spin:
                    add_finding(
                        rung_label,
                        f"Deck ({rel_deck})",
                        "deck_physical_net_spin",
                        str(exp_phys_spin),
                        str(actual_phys_spin),
                        rel_deck,
                    )

            tick()
            if control.get("core_embedding") == "exact_integral":
                add_finding(
                    rung_label,
                    f"Deck ({rel_deck})",
                    "deck_valid_core_embedding",
                    "valid core_embedding (e.g. exact_backprojected or all_electron)",
                    "exact_integral (invalid)",
                    rel_deck,
                )

        # Preload rung's docs, notebook, console entry for cross-surface checks
        docs_cfg = rung_cfg.get("docs")
        docs_text = ""
        docs_rel = docs_cfg["path"] if docs_cfg else ""
        if docs_cfg:
            docs_path = root / docs_rel
            tick()
            if docs_path.is_file():
                docs_text = docs_path.read_text(encoding="utf-8")
                checked_docs_pages.add(docs_path)
            else:
                add_finding(
                    rung_label,
                    f"Docs ({docs_rel})",
                    "docs_page_presence",
                    f"file exists at {docs_rel}",
                    "missing",
                    docs_rel,
                )

        nb_cfg = rung_cfg.get("notebook")
        nb_rel = nb_cfg["path"] if nb_cfg else ""
        nb_md_text = ""
        nb_code_text = ""
        nb_out_text = ""
        nb_data: dict[str, Any] | None = None
        if nb_cfg:
            nb_path = root / nb_rel
            tick()
            if nb_path.is_file():
                checked_notebooks.add(nb_path)
                try:
                    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
                    nb_md_text, nb_code_text, nb_out_text = _notebook_all_text(nb_data)
                except (OSError, json.JSONDecodeError) as exc:
                    add_finding(
                        rung_label,
                        f"Notebook ({nb_rel})",
                        "notebook_json_valid",
                        "valid nbformat JSON",
                        f"error: {exc}",
                        nb_rel,
                    )
            else:
                add_finding(
                    rung_label,
                    f"Notebook ({nb_rel})",
                    "notebook_presence",
                    f"file exists at {nb_rel}",
                    "missing",
                    nb_rel,
                )

        console_cfg = rung_cfg.get("console")
        console_entry: dict[str, Any] | None = None
        console_text = ""
        if console_cfg:
            reg_name = console_cfg["registry"]
            cid = console_cfg["id"]
            reg_map = tutorial_by_id if reg_name == "CONSOLE_TUTORIAL_EXAMPLES" else diabatic_by_id
            tick()
            console_entry = reg_map.get(cid)
            if console_entry is None:
                add_finding(
                    rung_label,
                    f"Console ({reg_name})",
                    "console_registration_presence",
                    f"id={cid!r} registered in {reg_name}",
                    "missing",
                    "phatpsy/api/app.py",
                )
            else:
                console_text = json.dumps(console_entry, ensure_ascii=False)

        # 2. Committed dataset values within stated tolerances + cross-surface parity
        ds_cfg = rung_cfg.get("dataset")
        ds_data: dict[str, Any] | None = None
        if ds_cfg:
            ds_rel = ds_cfg["path"]
            ds_path = root / ds_rel
            tick()
            if not ds_path.is_file():
                add_finding(
                    rung_label,
                    f"Dataset ({ds_rel})",
                    "dataset_presence",
                    f"file exists at {ds_rel}",
                    "missing",
                    ds_rel,
                )
            else:
                try:
                    ds_data = json.loads(ds_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    add_finding(
                        rung_label,
                        f"Dataset ({ds_rel})",
                        "dataset_json_valid",
                        "valid JSON",
                        f"error: {exc}",
                        ds_rel,
                    )

            if isinstance(ds_data, dict):
                if ds_cfg.get("synthetic_must_be_false"):
                    tick()
                    if ds_data.get("synthetic") is not False:
                        add_finding(
                            rung_label,
                            f"Dataset ({ds_rel})",
                            "dataset_not_synthetic",
                            "synthetic: false",
                            f"synthetic: {ds_data.get('synthetic')!r}",
                            ds_rel,
                        )
                if ds_cfg.get("require_provenance"):
                    tick()
                    if not isinstance(ds_data.get("provenance"), dict) or not ds_data["provenance"]:
                        add_finding(
                            rung_label,
                            f"Dataset ({ds_rel})",
                            "dataset_provenance_present",
                            "non-empty provenance dict",
                            repr(ds_data.get("provenance")),
                            ds_rel,
                        )

                # If this is a diabatic console example, Console displays dataset["description"]
                if console_cfg and console_cfg["registry"] == "CONSOLE_DIABATIC_EXAMPLES":
                    console_text = console_text + "\n" + str(ds_data.get("description", ""))

                for metric in ds_cfg.get("metrics", []):
                    mname = metric["name"]
                    jpath = metric["json_path"]
                    expected_val = float(metric["expected"])
                    tol = float(metric["tol"])
                    unit = metric.get("unit", "")

                    tick()
                    found, raw_val = _resolve_json_path(ds_data, jpath)
                    if not found or not isinstance(raw_val, (int, float)):
                        add_finding(
                            rung_label,
                            f"Dataset ({ds_rel})",
                            f"dataset_metric_present[{mname}]",
                            f"numeric value at {jpath}",
                            "missing" if not found else f"non-numeric ({type(raw_val).__name__})",
                            ds_rel,
                        )
                        continue

                    actual_val = float(raw_val)
                    diff = abs(actual_val - expected_val)
                    if diff > tol:
                        add_finding(
                            rung_label,
                            f"Dataset ({ds_rel})",
                            f"dataset_metric_tolerance[{mname}]",
                            f"{expected_val} +/- {tol} {unit}".strip(),
                            f"{actual_val} (|delta|={diff:.3e} > {tol:.3e})",
                            ds_rel,
                        )

                    # Cross-surface display token parity
                    surface_texts = {
                        "docs": (f"Docs ({docs_rel})", docs_rel, docs_text),
                        "console": ("Console (phatpsy/api/app.py)", "phatpsy/api/app.py", console_text),
                        "notebook": (f"Notebook ({nb_rel})", nb_rel, nb_md_text + "\n" + nb_out_text),
                        "tutorials_index": (
                            "Docs Hub (docs/user/tutorials/index.md)",
                            "docs/user/tutorials/index.md",
                            tutorials_index_text,
                        ),
                        "notebooks_readme": (
                            "Notebooks README (notebooks/README.md)",
                            "notebooks/README.md",
                            nb_readme_text,
                        ),
                    }
                    display_tokens = metric.get("display_tokens", [])
                    if display_tokens:
                        for surf_key in metric.get("surfaces", []):
                            surf_label, surf_loc, surf_text = surface_texts[surf_key]
                            if not surf_text:
                                continue
                            tick()
                            if not any(tok in surf_text for tok in display_tokens):
                                expected_toks = " or ".join(repr(t) for t in display_tokens)
                                add_finding(
                                    rung_label,
                                    surf_label,
                                    f"surface_number_parity[{mname}]",
                                    f"contains {expected_toks} (from {ds_rel})",
                                    f"none of {display_tokens!r} found",
                                    surf_loc,
                                    f"Dataset value is {actual_val} {unit}; surface may be stale.",
                                )

        # 3. Console registration contract
        if console_cfg and console_entry is not None:
            reg_name = console_cfg["registry"]
            cid = console_cfg["id"]
            surf = f"Console ({reg_name}:{cid})"

            exp_def = console_cfg.get("expected_default_deck")
            if exp_def is not None:
                tick()
                if console_entry.get("default_deck") != exp_def:
                    add_finding(
                        rung_label,
                        surf,
                        "console_default_deck",
                        exp_def,
                        str(console_entry.get("default_deck")),
                        "phatpsy/api/app.py",
                    )

            # Check reference_deck / reference_decks
            exp_refs = console_cfg.get("expected_reference_decks") or []
            if exp_refs:
                tick()
                actual_refs: set[str] = set()
                if isinstance(console_entry.get("reference_deck"), str):
                    actual_refs.add(console_entry["reference_deck"])
                if isinstance(console_entry.get("reference_decks"), dict):
                    actual_refs.update(
                        v for v in console_entry["reference_decks"].values() if isinstance(v, str)
                    )
                missing_refs = [r for r in exp_refs if r not in actual_refs]
                if missing_refs:
                    add_finding(
                        rung_label,
                        surf,
                        "console_reference_decks",
                        ", ".join(exp_refs),
                        f"missing: {', '.join(missing_refs)} (actual: {', '.join(sorted(actual_refs))})",
                        "phatpsy/api/app.py",
                    )

            exp_legacy = console_cfg.get("expected_legacy_deck")
            if exp_legacy is not None:
                tick()
                if console_entry.get("legacy_deck") != exp_legacy:
                    add_finding(
                        rung_label,
                        surf,
                        "console_legacy_deck",
                        exp_legacy,
                        str(console_entry.get("legacy_deck")),
                        "phatpsy/api/app.py",
                    )

            exp_ds = console_cfg.get("expected_dataset")
            if exp_ds is not None:
                tick()
                if console_entry.get("dataset") != exp_ds:
                    add_finding(
                        rung_label,
                        surf,
                        "console_dataset",
                        exp_ds,
                        str(console_entry.get("dataset")),
                        "phatpsy/api/app.py",
                    )

            exp_basis = console_cfg.get("expected_basis")
            if exp_basis is not None:
                tick()
                if console_entry.get("basis") != exp_basis:
                    add_finding(
                        rung_label,
                        surf,
                        "console_basis",
                        exp_basis,
                        str(console_entry.get("basis")),
                        "phatpsy/api/app.py",
                    )

            exp_docs = console_cfg.get("expected_docs_path")
            if exp_docs is not None:
                tick()
                if console_entry.get("docs_path") != exp_docs:
                    add_finding(
                        rung_label,
                        surf,
                        "console_docs_path",
                        exp_docs,
                        str(console_entry.get("docs_path")),
                        "phatpsy/api/app.py",
                    )

            exp_oo = console_cfg.get("oo_yaml_only")
            if exp_oo is not None:
                tick()
                if console_entry.get("oo_yaml_only") is not exp_oo:
                    add_finding(
                        rung_label,
                        surf,
                        "console_oo_yaml_only",
                        str(exp_oo),
                        str(console_entry.get("oo_yaml_only")),
                        "phatpsy/api/app.py",
                    )

            for tok in console_cfg.get("required_caveat_tokens", []):
                tick()
                if tok not in console_text:
                    add_finding(
                        rung_label,
                        surf,
                        "console_caveat_parity",
                        f"contains {tok!r}",
                        f"token {tok!r} missing from Console metadata/description",
                        "phatpsy/api/app.py",
                    )

        # 4. Notebook read-first outputs, canonical deck loading, and registrations
        if nb_cfg and nb_data is not None:
            nb_name = Path(nb_rel).name
            surf = f"Notebook ({nb_rel})"

            tick()
            nbformat_ver = nb_data.get("nbformat", 0)
            if not isinstance(nbformat_ver, int) or nbformat_ver < 4:
                add_finding(
                    rung_label,
                    surf,
                    "notebook_nbformat",
                    "nbformat >= 4",
                    str(nbformat_ver),
                    nb_rel,
                )

            # 100% code cells populated (read-first invariant)
            tick()
            code_cells = [
                (i, c) for i, c in enumerate(nb_data.get("cells", [])) if c.get("cell_type") == "code"
            ]
            empty_cells = [i for i, c in code_cells if not c.get("outputs")]
            if not code_cells:
                add_finding(
                    rung_label,
                    surf,
                    "notebook_code_cells_present",
                    ">= 1 code cell",
                    "0 code cells",
                    nb_rel,
                )
            elif empty_cells:
                add_finding(
                    rung_label,
                    surf,
                    "notebook_precomputed_outputs",
                    f"100% populated ({len(code_cells)}/{len(code_cells)} code cells)",
                    f"missing outputs in code cell(s) {empty_cells}",
                    nb_rel,
                    "Read-first notebooks must commit populated outputs for every code cell.",
                )

            # Canonical decks loaded in notebook code cells (prevents Stage 0 inline-deck drift)
            for req_deck in nb_cfg.get("required_loaded_decks", []):
                tick()
                if req_deck not in nb_code_text:
                    add_finding(
                        rung_label,
                        surf,
                        "notebook_loads_canonical_deck",
                        f"code cells load {req_deck!r}",
                        f"{req_deck!r} not referenced in any code cell",
                        nb_rel,
                    )

            # Registered in JupyterLite manifest
            if nb_cfg.get("required_in_jupyterlite"):
                tick()
                if nb_name not in lite_manifest_names:
                    add_finding(
                        rung_label,
                        "JupyterLite (tools/build_jupyterlite.py)",
                        "jupyterlite_manifest_registration",
                        f"{nb_name!r} in TUTORIAL_NOTEBOOKS",
                        "missing",
                        "tools/build_jupyterlite.py",
                    )

            # Linked from tutorials/index.md JupyterLite URL
            if nb_cfg.get("required_in_jupyterlite"):
                tick()
                expected_lite_url = f"https://jacks9.github.io/phatpsy2/lite/lab/index.html?path={nb_name}"
                if expected_lite_url not in tutorials_index_text:
                    add_finding(
                        rung_label,
                        "Docs Hub (docs/user/tutorials/index.md)",
                        "tutorials_index_jupyterlite_link",
                        expected_lite_url,
                        "link missing",
                        "docs/user/tutorials/index.md",
                    )

            # Registered in .github/workflows/notebooks.yml
            if nb_cfg.get("required_in_notebooks_workflow"):
                tick()
                if nb_rel not in nb_workflow_entries:
                    add_finding(
                        rung_label,
                        "CI (.github/workflows/notebooks.yml)",
                        "notebooks_workflow_registration",
                        f"{nb_rel} in NOTEBOOKS array",
                        "missing",
                        ".github/workflows/notebooks.yml",
                    )

            # Registered in notebooks/README.md
            if nb_cfg.get("required_in_notebooks_readme"):
                tick()
                if nb_name not in nb_readme_text:
                    add_finding(
                        rung_label,
                        "Notebooks README (notebooks/README.md)",
                        "notebooks_readme_registration",
                        f"{nb_name} listed in catalog",
                        "missing",
                        "notebooks/README.md",
                    )

        # 5. Docs wiring (mkdocs.yml, tutorials/index.md, user/index.md, caveats, example refs)
        if docs_cfg and docs_text:
            surf = f"Docs ({docs_rel})"
            rel_to_docs = str(Path(docs_rel).relative_to("docs"))
            basename = Path(docs_rel).name

            if docs_cfg.get("required_in_mkdocs_nav"):
                tick()
                if rel_to_docs not in mkdocs_yml_text:
                    add_finding(
                        rung_label,
                        "MkDocs Nav (mkdocs.yml)",
                        "mkdocs_nav_registration",
                        f"{rel_to_docs} in mkdocs.yml nav",
                        "missing",
                        "mkdocs.yml",
                    )

            if docs_cfg.get("required_in_tutorials_index"):
                tick()
                if basename not in tutorials_index_text:
                    add_finding(
                        rung_label,
                        "Docs Hub (docs/user/tutorials/index.md)",
                        "tutorials_index_docs_link",
                        f"link to {basename}",
                        "missing",
                        "docs/user/tutorials/index.md",
                    )

            if docs_cfg.get("required_in_user_index"):
                tick()
                if basename not in user_index_text:
                    add_finding(
                        rung_label,
                        "User Manual Index (docs/user/index.md)",
                        "user_index_docs_link",
                        f"link to {basename}",
                        "missing",
                        "docs/user/index.md",
                    )

            for tok in docs_cfg.get("required_caveat_tokens", []):
                tick()
                if tok not in docs_text:
                    add_finding(
                        rung_label,
                        surf,
                        "docs_caveat_parity",
                        f"contains {tok!r}",
                        f"token {tok!r} missing",
                        docs_rel,
                    )

            # Every examples/*.yaml referenced in this docs page must exist on disk
            for yaml_name in sorted(set(EXAMPLE_YAML_REF_PATTERN.findall(docs_text))):
                tick()
                ref_path = root / "examples" / yaml_name
                if not ref_path.is_file():
                    add_finding(
                        rung_label,
                        surf,
                        "docs_example_yaml_resolves",
                        f"examples/{yaml_name} exists",
                        "missing file",
                        docs_rel,
                    )

    # ------------------------------------------------------------------
    # Cross-cutting checks
    # ------------------------------------------------------------------
    cross = "Cross-cutting"

    # C1. notebooks/README.md count matches actual notebooks/*.ipynb count
    nb_dir = root / "notebooks"
    if nb_dir.is_dir() and nb_readme_text:
        actual_nb_count = len([p for p in nb_dir.glob("*.ipynb") if not p.name.startswith(".")])
        tick()
        count_matches = re.findall(r"\b(\d+)\s+(?:refreshed\s+Jupyter\s+)?notebooks\b", nb_readme_text)
        bad_counts = [int(c) for c in count_matches if int(c) != actual_nb_count]
        if not count_matches or bad_counts:
            add_finding(
                cross,
                "Notebooks README (notebooks/README.md)",
                "notebooks_readme_count",
                f"{actual_nb_count} notebooks",
                f"found count(s) {count_matches or 'none'}",
                "notebooks/README.md",
            )

    # C2. All JupyterLite links across docs/ resolve to valid staged notebooks
    docs_dir = root / "docs"
    valid_lite_targets = {START_HERE_NOTEBOOK} | lite_manifest_names
    if docs_dir.is_dir():
        for md_file in sorted(docs_dir.rglob("*.md")):
            md_text = md_file.read_text(encoding="utf-8")
            rel_md = str(md_file.relative_to(root))
            for url in LITE_LINK_PATTERN.findall(md_text):
                qs = parse_qs(urlparse(url).query)
                for nb_param in qs.get("path", []):
                    tick()
                    if nb_param not in valid_lite_targets:
                        add_finding(
                            cross,
                            f"Docs ({rel_md})",
                            "jupyterlite_link_resolves",
                            f"?path= in {sorted(valid_lite_targets)}",
                            f"?path={nb_param!r} (in {url})",
                            rel_md,
                        )

    # C3. Internal relative markdown links in key tutorial/hub docs resolve to files
    link_check_pages = sorted(
        checked_docs_pages
        | {
            p
            for p in (docs_index_path, user_index_path, tutorials_index_path)
            if p.is_file()
        }
    )
    for md_file in link_check_pages:
        rel_md = str(md_file.relative_to(root))
        in_code = False
        for line_num, line in enumerate(md_file.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for raw_target in MD_LINK_PATTERN.findall(line):
                target = raw_target.strip().split()[0]
                if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0]
                if not path_part:
                    continue
                tick()
                resolved = (md_file.parent / path_part).resolve()
                # Also allow MkDocs directory-style links (foo/ -> foo/index.md) or generated reference pages
                if not resolved.exists() and not (resolved / "index.md").is_file():
                    # Generated reference pages created by tools/docs_gen.py during mkdocs build
                    if path_part.endswith("reference.md"):
                        continue
                    add_finding(
                        cross,
                        f"Docs ({rel_md})",
                        "docs_relative_link_resolves",
                        f"target exists for {target!r}",
                        f"missing ({resolved})",
                        f"{rel_md}:{line_num}",
                    )

    # C4. Execution-claims guard: no in-browser Fortran execution claims anywhere on user surfaces
    scan_md_files: list[Path] = []
    if docs_dir.is_dir():
        for md_file in sorted(docs_dir.rglob("*.md")):
            rel_to_docs = md_file.relative_to(docs_dir)
            if rel_to_docs.parts and rel_to_docs.parts[0] == "development":
                continue
            scan_md_files.append(md_file)
    for extra in (root / "README.md", nb_readme_path):
        if extra.is_file():
            scan_md_files.append(extra)
    console_dir = root / "phatpsy" / "api" / "console"
    if console_dir.is_dir():
        for cfile in sorted(console_dir.iterdir()):
            if cfile.is_file() and cfile.suffix in {".html", ".js"}:
                scan_md_files.append(cfile)

    for sfile in scan_md_files:
        tick()
        rel_s = str(sfile.relative_to(root))
        for line_num, excerpt in _find_forbidden_browser_exec_claims(sfile.read_text(encoding="utf-8")):
            add_finding(
                cross,
                f"Execution Claims ({rel_s})",
                "no_in_browser_fortran_claim",
                "no claim that Fortran/_phatpsy_core runs in browser/Pyodide/WASM",
                excerpt,
                f"{rel_s}:{line_num}",
            )

    for nb_path in sorted(checked_notebooks):
        tick()
        rel_nb = str(nb_path.relative_to(root))
        try:
            nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for cell_idx, cell in enumerate(nb_obj.get("cells", [])):
            if cell.get("cell_type") != "markdown":
                continue
            raw = cell.get("source", [])
            src = raw if isinstance(raw, str) else "".join(raw)
            for line_num, excerpt in _find_forbidden_browser_exec_claims(src):
                add_finding(
                    cross,
                    f"Execution Claims ({rel_nb})",
                    "no_in_browser_fortran_claim",
                    "no claim that Fortran/_phatpsy_core runs in browser/Pyodide/WASM",
                    excerpt,
                    f"{rel_nb}:cell[{cell_idx}]:{line_num}",
                )

    # C5. docs/requirements.txt must not bundle Pyodide
    reqs_path = root / "docs" / "requirements.txt"
    if reqs_path.is_file():
        tick()
        reqs_text = reqs_path.read_text(encoding="utf-8").lower()
        if "pyodide" in reqs_text:
            add_finding(
                cross,
                "Docs Build (docs/requirements.txt)",
                "no_pyodide_kernel_bundled",
                "no pyodide package in docs/requirements.txt",
                "found 'pyodide'",
                "docs/requirements.txt",
            )

    # C6. Honest read-first framing on entry surfaces + Stage 0 regression guards
    if docs_index_text:
        tick()
        if "read-first" not in docs_index_text.lower() or "pyodide cannot run" not in docs_index_text.lower():
            add_finding(
                cross,
                "Docs Landing (docs/index.md)",
                "landing_read_first_framing",
                "mentions 'read-first' and 'Pyodide cannot run'",
                "missing read-first / Pyodide boundary wording",
                "docs/index.md",
            )
        tick()
        if "no dynamic correlation yet" in docs_index_text.lower():
            add_finding(
                cross,
                "Docs Landing (docs/index.md)",
                "no_stale_dynamic_correlation_claim",
                "does not claim 'no dynamic correlation yet'",
                "found 'no dynamic correlation yet'",
                "docs/index.md",
            )

    if tutorials_index_text:
        tick()
        if "read-first" not in tutorials_index_text.lower() or "no in-browser execution" not in tutorials_index_text.lower():
            add_finding(
                cross,
                "Docs Hub (docs/user/tutorials/index.md)",
                "tutorials_hub_read_first_framing",
                "mentions 'read-first' and 'No in-browser execution'",
                "missing read-first / no-in-browser-execution wording",
                "docs/user/tutorials/index.md",
            )

    # C7. No invalid `core_embedding: exact_integral` in user docs
    user_docs_dir = root / "docs" / "user"
    if user_docs_dir.is_dir():
        for md_file in sorted(user_docs_dir.rglob("*.md")):
            tick()
            text = md_file.read_text(encoding="utf-8")
            if re.search(r"core_embedding\s*:\s*['\"]?exact_integral['\"]?", text):
                rel_md = str(md_file.relative_to(root))
                add_finding(
                    cross,
                    f"Docs ({rel_md})",
                    "no_invalid_core_embedding_exact_integral",
                    "core_embedding: exact_backprojected (or all_electron)",
                    "found invalid 'core_embedding: exact_integral'",
                    rel_md,
                )

    # C8. Heritage-framing lint (R4 — explicit burn-down allowlist for pre-rewrite surfaces)
    c8_findings, c8_checks = lint_heritage_framing(root)
    checks_run += c8_checks
    findings.extend(c8_findings)

    # C9. Canonical YAML non-default-hardcoding & dead-key lint (R2 Option A)
    c9_findings, c9_checks = lint_yaml_hygiene(root)
    checks_run += c9_checks
    findings.extend(c9_findings)

    # C10. Electronic convergence-record presence & R5 guard-label lint
    c10_findings, c10_checks = lint_convergence_records(root, manifest)
    checks_run += c10_checks
    findings.extend(c10_findings)

    # C11. Experimental benchmark & unified dataset number-source traceability lint (R7)
    c11_findings, c11_checks = lint_benchmark_traceability(root)
    checks_run += c11_checks
    findings.extend(c11_findings)

    # C12. Unified showcase page & notebook sync lint (rewritten surfaces vs data/showcase/*.json)
    c12_findings, c12_checks = lint_showcase_page_sync(root)
    checks_run += c12_checks
    findings.extend(c12_findings)

    return SyncReport(
        findings=findings,
        checks_run=checks_run,
        duration_s=time.monotonic() - t0,
    )


# ---------------------------------------------------------------------------
# Stage 1 Lints (C8-C11) with Explicit Burn-Down Allowlists
# ---------------------------------------------------------------------------

# R4: Pre-rewrite showcase notebooks & user docs that still reference heritage
# phatpsy_scf outside a dedicated Heritage section. Later stages burn this down to empty.
HERITAGE_LINT_ALLOWLIST: frozenset[str] = frozenset()

SHOWCASE_HERITAGE_SCAN_FILES: tuple[str, ...] = (
    "notebooks/01_N2_dinitrogen.ipynb",
    "notebooks/02_CO_carbon_monoxide.ipynb",
    "notebooks/03_H2O_water.ipynb",
    "notebooks/04_EO_to_AA_isomerization.ipynb",
    "notebooks/05_Bulk_Ni13_cluster.ipynb",
    "notebooks/06_Ni100_clean_slab.ipynb",
    "notebooks/12_LiF_Diabatic_Crossing.ipynb",
    "notebooks/13_NO_open_shell_radical.ipynb",
    "notebooks/14_CO_on_Ni100_chemisorption.ipynb",
    "docs/user/n2_co_diatomics.md",
    "docs/user/no_open_shell_radical.md",
    "docs/user/lif_diabatic_crossing.md",
    "docs/user/h2o_orbital_optimized_correlation.md",
    "docs/user/eo_to_aa.md",
    "docs/user/bulk_ni.md",
    "docs/user/ni100_slab.md",
    "docs/user/co_ni100.md",
)

_HERITAGE_DECK_RE = re.compile(
    r"\b(phatpsy_scf|n2\.yaml|CO\.yaml|NO\.yaml|H2O\.yaml|EO\.yaml|AA\.yaml|"
    r"ni13\.yaml|ni16_100\.yaml|ni_100_slab\.yaml|ni9\.yaml|ni9_100\.yaml|CO_ni_100\.yaml)\b"
)

# R2 Option A: Category (iii) non-default level/method keys explicitly allowlisted
# on canonical decks until each system's showcase rewrite migrates them to named presets.
CANONICAL_SHOWCASE_DECKS: tuple[str, ...] = (
    "examples/N2_localized_vb.yaml",
    "examples/CO_localized_vb.yaml",
    "examples/NO_localized_vb.yaml",
    "examples/LiF_covalent_localized_vb.yaml",
    "examples/LiF_ionic_localized_vb.yaml",
    "examples/H2O_localized_vb.yaml",
    "examples/EO_localized_vb.yaml",
    "examples/EO_to_Biradical_TS1_localized_vb.yaml",
    "examples/EO_Biradical_localized_vb.yaml",
    "examples/EO_to_AA_TS_localized_vb.yaml",
    "examples/AA_localized_vb.yaml",
    "examples/Ni13_bulk_localized_vb.yaml",
    "examples/Ni100_slab_localized_vb.yaml",
    "examples/CO_Ni100_top_localized_vb.yaml",
    "examples/CO_Ni100_bridge_localized_vb.yaml",
    "examples/CO_Ni100_hollow_localized_vb.yaml",
)

YAML_LEVEL_KEY_ALLOWLIST: dict[str, frozenset[str]] = {
    "examples/N2_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/CO_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/NO_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/LiF_covalent_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "integral_backend", "spin_unrestricted", "default_basis"}
    ),
    "examples/LiF_ionic_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "integral_backend", "spin_unrestricted", "default_basis"}
    ),
    "examples/H2O_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/EO_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/EO_to_Biradical_TS1_localized_vb.yaml": frozenset(
        {"method", "spin_unrestricted", "default_basis"}
    ),
    "examples/EO_Biradical_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/EO_to_AA_TS_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/AA_localized_vb.yaml": frozenset({"method", "spin_unrestricted"}),
    "examples/Ni13_bulk_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "environment_embedding", "integral_backend", "spin_unrestricted"}
    ),
    "examples/Ni100_slab_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "environment_embedding", "integral_backend", "spin_unrestricted"}
    ),
    "examples/CO_Ni100_top_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "environment_embedding", "integral_backend", "spin_unrestricted"}
    ),
    "examples/CO_Ni100_bridge_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "environment_embedding", "integral_backend", "spin_unrestricted"}
    ),
    "examples/CO_Ni100_hollow_localized_vb.yaml": frozenset(
        {"method", "core_embedding", "environment_embedding", "integral_backend", "spin_unrestricted"}
    ),
}

# System-defining Category (ii) control keys permitted on canonical decks
YAML_SYSTEM_DEFINING_CONTROL_KEYS: frozenset[str] = frozenset(
    {"vb_orbital_specs", "domain_mode", "vb_wavefunction", "target_spin"}
)

# R5/R7: Pre-Stage-1 legacy datasets lacking primary electronic convergence records.
CONVERGENCE_RECORD_ALLOWLIST: frozenset[str] = frozenset()


def _strip_heritage_sections_markdown(text: str) -> str:
    """Remove any markdown section whose heading contains 'Heritage'."""
    out_lines: list[str] = []
    in_heritage = False
    heritage_level = 0
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            title = m.group(2)
            if "heritage" in title.lower():
                in_heritage = True
                heritage_level = level
                continue
            elif in_heritage and level <= heritage_level:
                in_heritage = False
        if not in_heritage:
            out_lines.append(line)
    return "\n".join(out_lines)


def _compute_physical_net_spin(parsed: dict[str, Any]) -> int | None:
    """Pure-Python equivalent of CalculationDeck.physical_net_spin without importing _phatpsy_core."""
    geom = parsed.get("geometry") or []
    has_vc = False
    n_alpha = 0
    n_beta = 0
    for atom in geom:
        if not isinstance(atom, dict):
            continue
        vc = atom.get("valence_config")
        if not isinstance(vc, list) or not vc:
            continue
        has_vc = True
        for orb in vc:
            if not isinstance(orb, dict):
                continue
            occ = int(orb.get("occupation", 0))
            sp = str(orb.get("spin", "none") or "none").strip().lower()
            if occ == 2 and sp in ("none", "paired", "both", ""):
                n_alpha += 1
                n_beta += 1
            elif occ == 1 and sp == "up":
                n_alpha += 1
            elif occ == 1 and sp == "down":
                n_beta += 1
    if has_vc:
        return n_alpha - n_beta
    return parsed.get("physical_net_spin")


def _load_control_defaults_pure(root: Path) -> dict[str, Any]:
    """Extract ControlConfig scalar field defaults via AST (no _phatpsy_core import)."""
    schema_py = root / "phatpsy" / "schema.py"
    if not schema_py.is_file():
        schema_py = REPO_ROOT / "phatpsy" / "schema.py"
    defaults: dict[str, Any] = {}
    if not schema_py.is_file():
        return defaults
    tree = ast.parse(schema_py.read_text(encoding="utf-8"), filename=str(schema_py))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ControlConfig":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    try:
                        defaults[stmt.target.id] = ast.literal_eval(stmt.value)
                    except (ValueError, SyntaxError):
                        # Handle simple binary op like 2.0 / 3.0
                        if (
                            isinstance(stmt.value, ast.BinOp)
                            and isinstance(stmt.value.op, ast.Div)
                            and isinstance(stmt.value.left, ast.Constant)
                            and isinstance(stmt.value.right, ast.Constant)
                        ):
                            defaults[stmt.target.id] = float(stmt.value.left.value) / float(stmt.value.right.value)
            break
    return defaults


def _load_showcase_validator():
    """Load validate_showcase_dataset directly from file without triggering phatpsy/__init__.py."""
    import importlib.util

    mod_path = REPO_ROOT / "phatpsy" / "showcase_dataset.py"
    spec = importlib.util.spec_from_file_location("_phatpsy_showcase_dataset_standalone", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.validate_showcase_dataset


def lint_heritage_framing(root: Path) -> tuple[list[DriftFinding], int]:
    """C8: Reject un-allowlisted heritage phatpsy_scf usage on showcase surfaces & Console default."""
    findings: list[DriftFinding] = []
    checks = 0
    cross = "Cross-surface"

    # Console default must never pre-select heritage n2.yaml
    console_js = root / "phatpsy" / "api" / "console" / "console.js"
    if console_js.is_file():
        checks += 1
        js_text = console_js.read_text(encoding="utf-8")
        if re.search(r'item\.name\s*===\s*["\']n2\.yaml["\']', js_text):
            findings.append(
                DriftFinding(
                    rung=cross,
                    surface="Console UI (phatpsy/api/console/console.js)",
                    check="heritage_console_default_forbidden",
                    expected="default example is N2_localized_vb.yaml (not heritage n2.yaml)",
                    actual="console.js pre-selects heritage n2.yaml",
                    location="phatpsy/api/console/console.js",
                )
            )

    for rel in SHOWCASE_HERITAGE_SCAN_FILES:
        p = root / rel
        if not p.is_file():
            continue
        checks += 1
        if rel in HERITAGE_LINT_ALLOWLIST:
            continue
        if rel.endswith(".ipynb"):
            nb = json.loads(p.read_text(encoding="utf-8"))
            md_t, code_t, _ = _notebook_all_text(nb)
            text = _strip_heritage_sections_markdown(md_t) + "\n" + code_t
        else:
            text = _strip_heritage_sections_markdown(p.read_text(encoding="utf-8"))
        m = _HERITAGE_DECK_RE.search(text)
        if m:
            findings.append(
                DriftFinding(
                    rung=cross,
                    surface=f"Showcase ({rel})",
                    check="heritage_framing_lint",
                    expected="no heritage phatpsy_scf references outside a labeled Heritage section",
                    actual=f"found {m.group(1)!r} outside Heritage section",
                    location=rel,
                )
            )

    return findings, checks


def lint_yaml_hygiene(root: Path) -> tuple[list[DriftFinding], int]:
    """C9: Enforce R2 Option A canonical YAML hygiene (no dead/default keys; Category (iii) allowlisted)."""
    findings: list[DriftFinding] = []
    checks = 0
    cross = "Cross-surface"
    ctrl_defaults = _load_control_defaults_pure(root)

    for rel in CANONICAL_SHOWCASE_DECKS:
        p = root / rel
        if not p.is_file():
            continue
        checks += 1
        parsed = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        # Dead key physical_net_spin forbidden everywhere
        if "physical_net_spin" in parsed:
            findings.append(
                DriftFinding(
                    rung=cross,
                    surface=f"Deck ({rel})",
                    check="yaml_no_dead_physical_net_spin",
                    expected="dead key 'physical_net_spin' omitted",
                    actual=f"physical_net_spin={parsed['physical_net_spin']!r}",
                    location=rel,
                )
            )

        # Default net_spin: 0 forbidden
        if "net_spin" in parsed and parsed["net_spin"] == 0:
            findings.append(
                DriftFinding(
                    rung=cross,
                    surface=f"Deck ({rel})",
                    check="yaml_no_default_net_spin",
                    expected="default net_spin: 0 omitted",
                    actual="net_spin: 0",
                    location=rel,
                )
            )

        # Redundant elements block forbidden
        elems = parsed.get("elements")
        if isinstance(elems, dict):
            redundant = [
                sym for sym, cfg in elems.items()
                if isinstance(cfg, dict) and not (set(cfg.keys()) - {"symbol", "atomic_number"})
            ]
            if redundant:
                findings.append(
                    DriftFinding(
                        rung=cross,
                        surface=f"Deck ({rel})",
                        check="yaml_no_redundant_elements",
                        expected="redundant elements block omitted",
                        actual=f"redundant elements: {redundant}",
                        location=rel,
                    )
                )

        # Control keys: reject defaults and un-allowlisted non-default level keys
        ctrl = parsed.get("control") or {}
        eff_basis = ctrl.get("default_basis") or parsed.get("basis") or "DZP"
        allowed_level_keys = YAML_LEVEL_KEY_ALLOWLIST.get(rel, frozenset())
        for k, v in ctrl.items():
            if k in ctrl_defaults:
                dv = ctrl_defaults[k]
                if isinstance(v, bool) == isinstance(dv, bool) and v == dv:
                    findings.append(
                        DriftFinding(
                            rung=cross,
                            surface=f"Deck ({rel})",
                            check="yaml_no_default_control_key",
                            expected=f"default control.{k}={dv!r} omitted",
                            actual=f"control.{k}={v!r}",
                            location=rel,
                        )
                    )
                    continue
            if k not in YAML_SYSTEM_DEFINING_CONTROL_KEYS and k not in allowed_level_keys:
                findings.append(
                    DriftFinding(
                        rung=cross,
                        surface=f"Deck ({rel})",
                        check="yaml_unallowlisted_level_key",
                        expected=f"system-defining or allowlisted key in {rel}",
                        actual=f"unallowlisted control.{k}={v!r}",
                        location=rel,
                    )
                )

        # Per-atom redundant active: true (exempt embedded clusters that also have active: false spectators)
        # and redundant basis == eff_basis
        geom_atoms = [a for a in (parsed.get("geometry") or []) if isinstance(a, dict)]
        has_spectators = any(a.get("active") is False for a in geom_atoms)
        for atom in geom_atoms:
            aid = atom.get("id", atom.get("element", "?"))
            if atom.get("active") is True and not has_spectators:
                findings.append(
                    DriftFinding(
                        rung=cross,
                        surface=f"Deck ({rel})",
                        check="yaml_no_redundant_atom_active",
                        expected="redundant per-atom active: true omitted",
                        actual=f"atom {aid} has active: true",
                        location=rel,
                    )
                )
            if atom.get("basis") == eff_basis:
                findings.append(
                    DriftFinding(
                        rung=cross,
                        surface=f"Deck ({rel})",
                        check="yaml_no_redundant_atom_basis",
                        expected=f"redundant per-atom basis: {eff_basis} omitted",
                        actual=f"atom {aid} has basis: {eff_basis}",
                        location=rel,
                    )
                )

    return findings, checks


def lint_convergence_records(root: Path, manifest: dict[str, Any]) -> tuple[list[DriftFinding], int]:
    """C10: Validate electronic convergence records in showcase datasets and manifest datasets."""
    validate_showcase_dataset = _load_showcase_validator()

    findings: list[DriftFinding] = []
    checks = 0
    cross = "Cross-surface"

    # 1. Validate every unified showcase dataset in data/showcase/*.json
    showcase_dir = root / "data" / "showcase"
    if showcase_dir.is_dir():
        for ds_path in sorted(showcase_dir.glob("*.json")):
            checks += 1
            rel = str(ds_path.relative_to(root))
            try:
                ds_data = json.loads(ds_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                findings.append(
                    DriftFinding(cross, f"Dataset ({rel})", "showcase_dataset_json", "valid JSON", str(exc), rel)
                )
                continue
            errs = validate_showcase_dataset(ds_data)
            for err in errs:
                findings.append(
                    DriftFinding(cross, f"Dataset ({rel})", "showcase_dataset_schema", "valid schema + R5 convergence", err, rel)
                )

    # 2. Check manifest-referenced datasets for convergence records (allowlisting legacy prestashes)
    for rung_cfg in manifest.get("rungs", []):
        ds_cfg = rung_cfg.get("dataset")
        if not ds_cfg:
            continue
        ds_rel = ds_cfg["path"]
        ds_path = root / ds_rel
        if not ds_path.is_file():
            continue
        checks += 1
        if ds_rel in CONVERGENCE_RECORD_ALLOWLIST:
            continue
        ds_data = json.loads(ds_path.read_text(encoding="utf-8"))
        if isinstance(ds_data, dict) and "rungs" in ds_data:
            for err in validate_showcase_dataset(ds_data):
                findings.append(
                    DriftFinding(rung_cfg.get("label", cross), f"Dataset ({ds_rel})", "dataset_convergence_record", "valid convergence record", err, ds_rel)
                )
        elif isinstance(ds_data, dict) and "point_statuses" in ds_data:
            # LiF diabatic series format: verify every point status has converged bool
            statuses = ds_data.get("point_statuses") or []
            if not statuses or not all(isinstance(s.get("converged"), bool) for s in statuses):
                findings.append(
                    DriftFinding(rung_cfg.get("label", cross), f"Dataset ({ds_rel})", "dataset_convergence_record", "per-point converged booleans", "missing/invalid point_statuses", ds_rel)
                )
        elif isinstance(ds_data, dict) and "diabatic_series" in ds_data:
            # LiF diabatic series format stores convergence inside point_status / provenance
            pts = (ds_data.get("diabatic_series") or {}).get("points") or []
            if not pts:
                findings.append(
                    DriftFinding(rung_cfg.get("label", cross), f"Dataset ({ds_rel})", "dataset_convergence_record", "non-empty diabatic_series points", "empty", ds_rel)
                )
        else:
            findings.append(
                DriftFinding(
                    rung_cfg.get("label", cross),
                    f"Dataset ({ds_rel})",
                    "dataset_convergence_record",
                    "unified showcase schema with electronic convergence record",
                    "un-allowlisted legacy dataset without convergence schema",
                    ds_rel,
                )
            )

    return findings, checks


def lint_benchmark_traceability(root: Path) -> tuple[list[DriftFinding], int]:
    """C11: Validate experimental_benchmarks.json sourcing/status & showcase dataset traceability."""
    findings: list[DriftFinding] = []
    checks = 0
    cross = "Cross-surface"
    bench_rel = "data/validation_baselines/experimental_benchmarks.json"
    bench_path = root / bench_rel
    if not bench_path.is_file():
        return findings, checks

    checks += 1
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    valid_statuses = {
        "verified",
        "sourced_no_uncertainty_in_compilation",
        "derived_model",
        "uncertainty_unverified",
        "reference_unverified",
    }
    systems = bench.get("systems", {})
    for sys_name, sys_data in systems.items():
        obs = sys_data.get("observables")
        if not isinstance(obs, dict) or not obs:
            findings.append(
                DriftFinding(
                    cross,
                    f"Benchmarks ({bench_rel})",
                    "benchmark_observables_metadata",
                    f"systems.{sys_name}.observables non-empty dict",
                    "missing observables metadata",
                    bench_rel,
                )
            )
            continue
        for obs_name, entry in obs.items():
            checks += 1
            status = entry.get("status")
            source = entry.get("source")
            if status not in valid_statuses:
                findings.append(
                    DriftFinding(
                        cross,
                        f"Benchmarks ({bench_rel})",
                        "benchmark_status_valid",
                        f"status in {sorted(valid_statuses)}",
                        f"{sys_name}.{obs_name}: status={status!r}",
                        bench_rel,
                    )
                )
            if not isinstance(source, str) or not source.strip():
                findings.append(
                    DriftFinding(
                        cross,
                        f"Benchmarks ({bench_rel})",
                        "benchmark_source_present",
                        "non-empty source citation",
                        f"{sys_name}.{obs_name}: missing source",
                        bench_rel,
                    )
                )
            if status == "verified" and (entry.get("uncertainty") is None or isinstance(entry.get("uncertainty"), bool)):
                findings.append(
                    DriftFinding(
                        cross,
                        f"Benchmarks ({bench_rel})",
                        "benchmark_verified_has_uncertainty",
                        "numeric uncertainty when status=='verified'",
                        f"{sys_name}.{obs_name}: uncertainty={entry.get('uncertainty')!r}",
                        bench_rel,
                    )
                )

    # Traceability: verify any unified showcase dataset's experimental_reference matches benchmarks
    showcase_dir = root / "data" / "showcase"
    if showcase_dir.is_dir():
        for ds_path in sorted(showcase_dir.glob("*.json")):
            checks += 1
            rel = str(ds_path.relative_to(root))
            ds_data = json.loads(ds_path.read_text(encoding="utf-8"))
            expt_ref = ds_data.get("experimental_reference") or {}
            sys_key = expt_ref.get("system_key")
            if sys_key not in systems:
                findings.append(
                    DriftFinding(
                        cross,
                        f"Dataset ({rel})",
                        "showcase_benchmark_traceability",
                        f"experimental_reference.system_key in {sorted(systems)}",
                        f"system_key={sys_key!r}",
                        rel,
                    )
                )

    return findings, checks


# C12: Unified showcase page & notebook sync registry (extended per system group rewrite)
SHOWCASE_PAGE_SYNC_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "system": "N2",
        "dataset": "data/showcase/n2_showcase.json",
        "docs": "docs/user/n2_co_diatomics.md",
        "notebook": "notebooks/01_N2_dinitrogen.ipynb",
        "top_rung": "mc_pdft_dzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card"),
    },
    {
        "system": "CO",
        "dataset": "data/showcase/co_showcase.json",
        "docs": "docs/user/n2_co_diatomics.md",
        "notebook": "notebooks/02_CO_carbon_monoxide.ipynb",
        "top_rung": "mc_pdft_dzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card"),
    },
    {
        "system": "NO",
        "dataset": "data/showcase/no_showcase.json",
        "docs": "docs/user/no_open_shell_radical.md",
        "notebook": "notebooks/13_NO_open_shell_radical.ipynb",
        "top_rung": "mc_pdft_dzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card"),
    },
    {
        "system": "LiF",
        "dataset": "data/showcase/lif_showcase.json",
        "docs": "docs/user/lif_diabatic_crossing.md",
        "notebook": "notebooks/12_LiF_Diabatic_Crossing.ipynb",
        "top_rung": "lif_mc_pdft_adf_tzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "character-swap", "null"),
    },
    {
        "system": "H2O",
        "dataset": "data/showcase/h2o_showcase.json",
        "docs": "docs/user/h2o_orbital_optimized_correlation.md",
        "notebook": "notebooks/03_H2O_water.ipynb",
        "top_rung": "mc_pdft_dzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "mask_hops=1"),
    },
    {
        "system": "EO_to_AA",
        "dataset": "data/showcase/eo_to_aa_showcase.json",
        "docs": "docs/user/eo_to_aa.md",
        "notebook": "notebooks/04_EO_to_AA_isomerization.ipynb",
        "top_rung": "mc_pdft_dzp",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "pending", "-27.03", "-113.11"),
    },
    {
        "system": "Bulk_Ni",
        "dataset": "data/showcase/bulk_ni_showcase.json",
        "docs": "docs/user/bulk_ni.md",
        "notebook": "notebooks/05_Bulk_Ni13_cluster.ipynb",
        "top_rung": "oo_mc_pdft_strict_dzp_mixed",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "TM-C1", "exact_backprojected", "0.616"),
    },
    {
        "system": "Ni100_Slab",
        "dataset": "data/showcase/ni100_slab_showcase.json",
        "docs": "docs/user/ni100_slab.md",
        "notebook": "notebooks/06_Ni100_clean_slab.ipynb",
        "top_rung": "mc_pdft_szp_mixed",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "TM-C1", "exact_backprojected", "5.22"),
    },
    {
        "system": "CO_on_Ni100",
        "dataset": "data/showcase/co_ni100_showcase.json",
        "docs": "docs/user/co_ni100.md",
        "notebook": "notebooks/14_CO_on_Ni100_chemisorption.ipynb",
        "top_rung": "mc_pdft_szp_mixed_top",
        "required_docs_tokens": ("grid level 4", "never summed", "Compromise Card", "TM-C1", "exact_backprojected", "singleton", "-29.6"),
    },
)

_PROVENANCE_LEAK_RE = re.compile(r"\b(ROADMAP\.md|PR\s*#\d+)\b")


def lint_showcase_page_sync(root: Path) -> tuple[list[DriftFinding], int]:
    """C12: Verify rewritten showcase docs & notebooks trace directly to data/showcase/*.json."""
    findings: list[DriftFinding] = []
    checks = 0
    cross = "Showcase Page Sync"

    for entry in SHOWCASE_PAGE_SYNC_REGISTRY:
        sys_name = entry["system"]
        ds_rel = entry["dataset"]
        docs_rel = entry["docs"]
        nb_rel = entry["notebook"]
        top_id = entry["top_rung"]

        ds_path = root / ds_rel
        docs_path = root / docs_rel
        nb_path = root / nb_rel
        if not (ds_path.is_file() and docs_path.is_file() and nb_path.is_file()):
            continue

        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        docs_text = docs_path.read_text(encoding="utf-8")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_md, nb_code, nb_out = _notebook_all_text(nb)
        nb_text = nb_md + "\n" + nb_code + "\n" + nb_out

        rungs_by_id = {r["rung_id"]: r for r in ds.get("rungs", [])}
        top = rungs_by_id.get(top_id)
        if not top:
            continue

        # 1. Verify top-rung headline observables from dataset appear in docs & notebook
        obs = top.get("observables", {})
        checks_to_tokens: list[tuple[str, str]] = []
        if obs.get("r_e_bohr") is not None:
            checks_to_tokens.append(("r_e_bohr", f"{float(obs['r_e_bohr']):.4f}"))
        if obs.get("omega_e_cm") is not None:
            checks_to_tokens.append(("omega_e_cm", f"{float(obs['omega_e_cm']):.2f}"))
        if obs.get("d_0_ev") is not None:
            checks_to_tokens.append(("d_0_ev", f"{float(obs['d_0_ev']):.4f}"))
        if obs.get("d_e_ev") is not None:
            checks_to_tokens.append(("d_e_ev", f"{float(obs['d_e_ev']):.4f}"))
        if not checks_to_tokens and obs.get("total_energy_ha") is not None:
            if obs.get("e_ads_kcal_mol") is not None:
                checks_to_tokens.append(("e_ads_kcal_mol", f"{float(obs['e_ads_kcal_mol']):.3f}"))
            else:
                checks_to_tokens.append(("total_energy_ha", f"{float(obs['total_energy_ha']):.6f}"))

        for metric_name, tok in checks_to_tokens:
            checks += 2
            if tok not in docs_text:
                findings.append(
                    DriftFinding(
                        cross,
                        f"Docs ({docs_rel})",
                        f"showcase_page_{sys_name}_{metric_name}",
                        f"contains dataset {top_id}.{metric_name} token {tok!r}",
                        f"{tok!r} not found in {docs_rel}",
                        docs_rel,
                    )
                )
            if tok not in nb_text:
                findings.append(
                    DriftFinding(
                        cross,
                        f"Notebook ({nb_rel})",
                        f"showcase_nb_{sys_name}_{metric_name}",
                        f"contains dataset {top_id}.{metric_name} token {tok!r}",
                        f"{tok!r} not found in {nb_rel}",
                        nb_rel,
                    )
                )

        # 2. Verify required policy tokens (grid 4, C1 never summed, compromise card)
        for req_tok in entry.get("required_docs_tokens", ()):
            checks += 1
            if req_tok.lower() not in docs_text.lower():
                findings.append(
                    DriftFinding(
                        cross,
                        f"Docs ({docs_rel})",
                        "showcase_required_policy_token",
                        f"contains {req_tok!r}",
                        f"missing {req_tok!r}",
                        docs_rel,
                    )
                )

        # 3. Verify guard-stopped OO rungs have their stop_reason disclosed in docs
        for r in ds.get("rungs", []):
            conv = r.get("convergence") or {}
            if conv.get("converged") is False and conv.get("stop_reason"):
                sr = str(conv["stop_reason"])
                checks += 1
                if sr not in docs_text:
                    findings.append(
                        DriftFinding(
                            cross,
                            f"Docs ({docs_rel})",
                            "showcase_guard_stop_disclosed",
                            f"discloses guard stop_reason {sr!r} for {r['rung_id']}",
                            f"{sr!r} not found in {docs_rel}",
                            docs_rel,
                        )
                    )

        # 4. No ROADMAP.md or PR # provenance leakage in user-facing showcase docs
        checks += 1
        leak = _PROVENANCE_LEAK_RE.search(docs_text)
        if leak:
            findings.append(
                DriftFinding(
                    cross,
                    f"Docs ({docs_rel})",
                    "showcase_no_provenance_leak",
                    "no ROADMAP.md or PR # references in user-facing showcase docs",
                    f"found {leak.group(1)!r}",
                    docs_rel,
                )
            )

    return findings, checks


def format_report(report: SyncReport, *, verbose: bool = False) -> str:
    """Format a SyncReport as a human-readable drift report."""
    lines: list[str] = []
    if report.ok:
        lines.append(
            f"Tutorial sync check PASSED: {report.checks_run} checks across Rungs 1-4 + LiF "
            f"(0 drift findings, {report.duration_s:.2f}s)."
        )
        if verbose:
            lines.append("All canonical deck hashes, dataset tolerances, Console registrations,")
            lines.append("notebook/docs/JupyterLite links, and execution-claim guards are in sync.")
        return "\n".join(lines)

    lines.append(
        f"Tutorial sync check FAILED: {len(report.findings)} drift finding(s) "
        f"({report.checks_run} checks run, {report.duration_s:.2f}s)."
    )
    lines.append(
        "Read-only check: no files were modified. Review each finding below and rule on the source of truth."
    )
    lines.append("")
    for idx, f in enumerate(report.findings, start=1):
        lines.append(f"[{idx}] {f.rung} | Surface: {f.surface}")
        lines.append(f"    Check:    {f.check}")
        lines.append(f"    Location: {f.location}")
        lines.append(f"    Expected: {f.expected}")
        lines.append(f"    Actual:   {f.actual}")
        if f.detail:
            lines.append(f"    Detail:   {f.detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only tutorial surface synchronization checker for PHATPSY 2.0 (Rungs 1-4 + LiF)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the repository root (default: auto-detected).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to tutorial_sync_manifest.json (default: <repo-root>/data/tutorial_sync_manifest.json).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON drift report to stdout.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional summary lines on pass.",
    )
    args = parser.parse_args(argv)

    manifest_path = args.manifest if args.manifest is not None else (args.repo_root / "data" / "tutorial_sync_manifest.json")
    if not manifest_path.is_file():
        sys.stderr.write(f"Error: tutorial sync manifest not found at {manifest_path}\n")
        return 2

    report = check_tutorial_sync(repo_root=args.repo_root, manifest_path=manifest_path)

    if args.json:
        payload = {
            "ok": report.ok,
            "checks_run": report.checks_run,
            "duration_s": round(report.duration_s, 4),
            "findings": [asdict(f) for f in report.findings],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        stream = sys.stdout if report.ok else sys.stderr
        stream.write(format_report(report, verbose=args.verbose) + "\n")

    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
