"""Tests for automated tutorial surface synchronization (tools/check_tutorial_sync.py)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from tools.check_tutorial_sync import (
    DEFAULT_MANIFEST,
    REPO_ROOT,
    _find_forbidden_browser_exec_claims,
    check_tutorial_sync,
    format_report,
    main,
)


def _stage_minimal_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Copy a single-rung (Rung 1a N2) subset of the repo into tmp_path for fast mutation tests."""
    rel_files = [
        "examples/N2_localized_vb.yaml",
        "examples/n2.yaml",
        "data/showcase/n2_showcase.json",
        "data/validation_baselines/experimental_benchmarks.json",
        "phatpsy/api/app.py",
        "tools/build_jupyterlite.py",
        ".github/workflows/notebooks.yml",
        "notebooks/01_N2_dinitrogen.ipynb",
        "notebooks/README.md",
        "mkdocs.yml",
        "docs/index.md",
        "docs/requirements.txt",
        "docs/user/index.md",
        "docs/user/tutorials/index.md",
        "docs/user/n2_co_diatomics.md",
        "README.md",
    ]
    for rel in rel_files:
        src = REPO_ROOT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Copy all markdown files referenced by relative links from hub pages so link checks pass
    for md in (REPO_ROOT / "docs").rglob("*.md"):
        rel = md.relative_to(REPO_ROOT)
        dst = tmp_path / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, dst)

    # Copy all notebooks so notebooks/README.md count check matches
    for nb in (REPO_ROOT / "notebooks").glob("*.ipynb"):
        dst = tmp_path / "notebooks" / nb.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text('{"nbformat": 4, "cells": []}', encoding="utf-8")

    # Copy all example YAMLs so docs_example_yaml_resolves passes
    for yml in (REPO_ROOT / "examples").glob("*.yaml"):
        dst = tmp_path / "examples" / yml.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(yml, dst)

    full_manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    single_manifest = {
        "schema_version": full_manifest["schema_version"],
        "description": "Single-rung test manifest",
        "rungs": [r for r in full_manifest["rungs"] if r["id"] == "rung_1a_n2"],
    }
    mpath = tmp_path / "data" / "tutorial_sync_manifest.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(single_manifest, indent=2), encoding="utf-8")
    return tmp_path, mpath


def test_live_repository_passes_tutorial_sync() -> None:
    """The committed repository passes all Rungs 1-4 + LiF sync checks cleanly."""
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)
    assert report.checks_run >= 500
    assert report.duration_s < 10.0


def test_catches_deck_hash_and_basis_drift_without_rewriting(tmp_path: Path) -> None:
    """Deck edits fail with rung/surface/expected/actual and leave files unmodified."""
    root, mpath = _stage_minimal_repo(tmp_path)
    deck_path = root / "examples" / "N2_localized_vb.yaml"
    original_text = deck_path.read_text(encoding="utf-8")
    mutated_text = original_text.replace(
        "  spin_unrestricted: false\n",
        "  spin_unrestricted: false\n  default_basis: ADF-TZP\n",
        1,
    )
    deck_path.write_text(mutated_text, encoding="utf-8")
    manifest_before = mpath.read_text(encoding="utf-8")

    report = check_tutorial_sync(repo_root=root, manifest_path=mpath)
    assert not report.ok
    checks = {f.check for f in report.findings}
    assert "canonical_deck_sha256" in checks
    assert "yaml_unallowlisted_level_key" in checks

    sha_finding = next(f for f in report.findings if f.check == "canonical_deck_sha256")
    assert sha_finding.rung == "Rung 1a (N2)"
    assert "N2_localized_vb.yaml" in sha_finding.surface
    assert sha_finding.expected != sha_finding.actual

    # Strictly read-only: neither deck nor manifest was rewritten
    assert deck_path.read_text(encoding="utf-8") == mutated_text
    assert mpath.read_text(encoding="utf-8") == manifest_before


def test_catches_dataset_tolerance_and_surface_number_drift(tmp_path: Path) -> None:
    """Dataset value drift outside tolerance and stale docs numbers are reported."""
    root, mpath = _stage_minimal_repo(tmp_path)

    # Drift dataset D_0 by 0.05 eV (>> 1e-3 eV tolerance)
    ds_path = root / "data" / "showcase" / "n2_showcase.json"
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    ds["rungs"][6]["observables"]["d_0_ev"] = 9.5806
    ds_path.write_text(json.dumps(ds), encoding="utf-8")

    # Introduce stale D_0 and a ROADMAP provenance leak in docs page
    docs_path = root / "docs" / "user" / "n2_co_diatomics.md"
    docs_path.write_text(
        docs_path.read_text(encoding="utf-8").replace("9.6306", "9.1234") + "\nSee ROADMAP.md.\n",
        encoding="utf-8",
    )

    report = check_tutorial_sync(repo_root=root, manifest_path=mpath)
    assert not report.ok
    tol_findings = [f for f in report.findings if f.check.startswith("dataset_metric_tolerance")]
    assert len(tol_findings) == 1
    assert tol_findings[0].rung == "Rung 1a (N2)"
    assert "0.001" in tol_findings[0].expected

    parity_findings = [
        f
        for f in report.findings
        if f.check.startswith("surface_number_parity") and "n2_co_diatomics.md" in f.surface
    ]
    assert len(parity_findings) == 1
    assert "9.6306" in parity_findings[0].expected

    checks = {f.check for f in report.findings}
    assert "showcase_no_provenance_leak" in checks


def test_catches_missing_console_registration_and_notebook_outputs(tmp_path: Path) -> None:
    """Missing Console entry, empty notebook code cell, and missing workflow entry are caught."""
    root, mpath = _stage_minimal_repo(tmp_path)

    # Remove n2_dinitrogen_lvb from app.py
    app_py = root / "phatpsy" / "api" / "app.py"
    app_py.write_text(
        app_py.read_text(encoding="utf-8").replace("n2_dinitrogen_lvb", "removed_entry"),
        encoding="utf-8",
    )

    # Clear outputs from first code cell in Notebook 01
    nb_path = root / "notebooks" / "01_N2_dinitrogen.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            break
    nb_path.write_text(json.dumps(nb), encoding="utf-8")

    # Remove Notebook 01 from notebooks.yml
    wf = root / ".github" / "workflows" / "notebooks.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8").replace("notebooks/01_N2_dinitrogen.ipynb", ""),
        encoding="utf-8",
    )

    report = check_tutorial_sync(repo_root=root, manifest_path=mpath)
    checks = {f.check for f in report.findings}
    assert "console_registration_presence" in checks
    assert "notebook_precomputed_outputs" in checks
    assert "notebooks_workflow_registration" in checks


def test_catches_broken_links_nonexistent_yaml_and_invalid_core_embedding(tmp_path: Path) -> None:
    """Broken JupyterLite link, nonexistent example YAML, and invalid core_embedding are caught."""
    root, mpath = _stage_minimal_repo(tmp_path)
    docs_path = root / "docs" / "user" / "n2_co_diatomics.md"
    docs_path.write_text(
        docs_path.read_text(encoding="utf-8")
        + "\nSee [broken](https://jacks9.github.io/phatpsy2/lite/lab/index.html?path=99_missing.ipynb).\n"
        + "Run `examples/h2o_vb.yaml` with `core_embedding: exact_integral`.\n",
        encoding="utf-8",
    )

    report = check_tutorial_sync(repo_root=root, manifest_path=mpath)
    checks = {f.check for f in report.findings}
    assert "jupyterlite_link_resolves" in checks
    assert "docs_example_yaml_resolves" in checks
    assert "no_invalid_core_embedding_exact_integral" in checks


def test_execution_claims_guard_allows_negations_and_blocks_false_claims(tmp_path: Path) -> None:
    """Honest negations pass; positive claims of Fortran-in-browser or bundled Pyodide fail."""
    honest = (
        "Pyodide cannot run PHATPSY 2.0's Fortran 2018 core.\n"
        "No in-browser Fortran execution is supported; run locally with `phatpsy serve`.\n"
    )
    assert _find_forbidden_browser_exec_claims(honest) == []

    dishonest = "PHATPSY 2.0 Fortran runs in the browser via Pyodide for live calculations.\n"
    hits = _find_forbidden_browser_exec_claims(dishonest)
    assert len(hits) == 1

    root, mpath = _stage_minimal_repo(tmp_path)
    docs_path = root / "docs" / "user" / "n2_co_diatomics.md"
    docs_path.write_text(docs_path.read_text(encoding="utf-8") + "\n" + dishonest, encoding="utf-8")
    reqs = root / "docs" / "requirements.txt"
    reqs.write_text(reqs.read_text(encoding="utf-8") + "\njupyterlite-pyodide-kernel\n", encoding="utf-8")

    report = check_tutorial_sync(repo_root=root, manifest_path=mpath)
    checks = {f.check for f in report.findings}
    assert "no_in_browser_fortran_claim" in checks
    assert "no_pyodide_kernel_bundled" in checks


def test_cli_json_output_and_exit_codes(tmp_path: Path, capsys) -> None:
    """CLI exits 0 on pass, 1 on drift with valid JSON, and 2 on missing manifest."""
    rc_ok = main(["--repo-root", str(REPO_ROOT), "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["findings"] == []

    rc_missing = main(["--repo-root", str(tmp_path), "--manifest", str(tmp_path / "nope.json")])
    assert rc_missing == 2
    capsys.readouterr()


def test_tm_sync_lint_extension_heritage_quarantine_and_empty_allowlists() -> None:
    """PR5 invariants: TM systems covered in sync lint, heritage Ni/CO quarantined, allowlists empty."""
    from tools.check_tutorial_sync import (
        CANONICAL_SHOWCASE_DECKS,
        CONVERGENCE_RECORD_ALLOWLIST,
        HERITAGE_LINT_ALLOWLIST,
        SHOWCASE_HERITAGE_SCAN_FILES,
        SHOWCASE_PAGE_SYNC_REGISTRY,
        _HERITAGE_DECK_RE,
    )
    from phatpsy import benchmarks

    assert HERITAGE_LINT_ALLOWLIST == frozenset()
    assert CONVERGENCE_RECORD_ALLOWLIST == frozenset()

    for surface in (
        "notebooks/05_Bulk_Ni13_cluster.ipynb",
        "notebooks/06_Ni100_clean_slab.ipynb",
        "notebooks/14_CO_on_Ni100_chemisorption.ipynb",
        "docs/user/bulk_ni.md",
        "docs/user/ni100_slab.md",
        "docs/user/co_ni100.md",
    ):
        assert surface in SHOWCASE_HERITAGE_SCAN_FILES

    for deck in (
        "examples/Ni13_bulk_localized_vb.yaml",
        "examples/Ni100_slab_localized_vb.yaml",
        "examples/CO_Ni100_top_localized_vb.yaml",
        "examples/CO_Ni100_bridge_localized_vb.yaml",
        "examples/CO_Ni100_hollow_localized_vb.yaml",
    ):
        assert deck in CANONICAL_SHOWCASE_DECKS

    reg_systems = {entry["system"] for entry in SHOWCASE_PAGE_SYNC_REGISTRY}
    assert {"Bulk_Ni", "Ni100_Slab", "CO_on_Ni100"}.issubset(reg_systems)

    for heritage_name in ("ni13.yaml", "ni16_100.yaml", "ni_100_slab.yaml", "ni9.yaml", "ni9_100.yaml", "CO_ni_100.yaml"):
        assert _HERITAGE_DECK_RE.search(f"Load examples/{heritage_name}") is not None

    for fn in (
        benchmarks.evaluate_bulk_ni_benchmark,
        benchmarks.evaluate_ni100_slab_benchmark,
        benchmarks.evaluate_co_ni100_benchmark,
    ):
        assert "QUARANTINED" in (fn.__doc__ or "")

