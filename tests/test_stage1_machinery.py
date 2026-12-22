"""Tests for Stage 1 PR 1A machinery: presets, R1/R2/R3 fixes, dataset schema, sync lints, Console presets."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phatpsy.api.app import CONSOLE_TUTORIAL_EXAMPLES, create_app
from phatpsy.presets import (
    PRESETS_VERSION,
    apply_preset,
    compute_canonical_deck_hash,
    get_preset,
    is_1hop_meaningful,
    list_presets,
    validate_control_combination,
)
from phatpsy.schema import CalculationDeck, ControlConfig
from phatpsy.showcase_dataset import (
    ConvergenceRecord,
    DEFAULT_SHOWCASE_TOLERANCES,
    ShowcaseDataset,
    ShowcaseRungRecord,
    validate_showcase_dataset,
)
from phatpsy.vb_driver import run_localized_vb
from tools.check_tutorial_sync import (
    CANONICAL_SHOWCASE_DECKS,
    DEFAULT_MANIFEST,
    REPO_ROOT,
    check_tutorial_sync,
    format_report,
    lint_benchmark_traceability,
    lint_convergence_records,
    lint_heritage_framing,
    lint_yaml_hygiene,
)


# ---------------------------------------------------------------------------
# 1. R1 default_basis alignment & R2 ControlConfig.to_dict() / hybrid seeds
# ---------------------------------------------------------------------------


def test_r1_default_basis_is_dzp_everywhere() -> None:
    ctrl = ControlConfig.localized_vb()
    assert ctrl.default_basis == "DZP"
    assert ctrl.to_dict() == {
        "method": "localized_vb",
        "spin_unrestricted": False,
        "default_basis": "DZP",
    }
    assert ControlConfig().to_dict() == {}

    deck = CalculationDeck.from_dict(
        {
            "title": "Minimal H2",
            "geometry": [
                {"element": "H", "id": "H1", "xyz": [0.0, 0.0, 0.0], "spin": "up"},
                {"element": "H", "id": "H2", "xyz": [0.0, 0.0, 1.4], "spin": "down"},
            ],
        }
    )
    assert deck.get_effective_basis_for_atom(deck.geometry[0]) == "DZP"
    assert "Basis: DZP" in deck.summary()


def test_r2_apply_hybrid_seeds_decoupled_from_elements() -> None:
    deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")
    assert not deck.elements
    assert deck.geometry[0].starting_orbitals


def test_r2_all_canonical_decks_load_cleanly_and_pass_hygiene() -> None:
    findings, checks = lint_yaml_hygiene(REPO_ROOT)
    assert checks == len(CANONICAL_SHOWCASE_DECKS)
    assert findings == [], f"YAML hygiene findings: {findings}"
    for rel in CANONICAL_SHOWCASE_DECKS:
        deck = CalculationDeck.from_yaml(REPO_ROOT / rel)
        deck.validate()


# ---------------------------------------------------------------------------
# 2. Presets (valid/invalid combinations, R5 grid_level=4, applied diff, R2 seeds)
# ---------------------------------------------------------------------------


def test_presets_registry_and_r5_grid_level() -> None:
    presets = list_presets()
    assert len(presets) >= 10
    assert PRESETS_VERSION == "1.0.0"
    for p in presets:
        ctrl = validate_control_combination(p.control_overrides)
        if ctrl.mc_pdft_functional is not None:
            assert ctrl.mc_pdft_grid_level == 4, f"R5 violation on preset {p.name}"
        if ctrl.pt2_orbital_feedback:
            assert ctrl.mask_hops == 0


def test_presets_reject_c1_and_1hop_oopt2() -> None:
    n2 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")

    with pytest.raises(ValueError, match="Combination contract C1"):
        validate_control_combination(
            {
                "method": "masked_vb",
                "mc_pdft_functional": "ftpbe",
                "pt2_method": "pair_domain_pt2",
            }
        )

    with pytest.raises(ValueError, match="Combination contract C1"):
        apply_preset(n2, "oo_mc_pdft_strict", extra_overrides={"pt2_method": "pair_domain_pt2"})

    with pytest.raises(ValueError, match="mask_hops=1"):
        apply_preset(n2, "oo_pt2", extra_overrides={"mask_hops": 1})

    with pytest.raises(KeyError, match="Unknown calculation preset"):
        get_preset("nonexistent_preset")


def test_preset_application_diff_switching_and_ts1_seed_stripping() -> None:
    n2 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")
    h2o = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "H2O_localized_vb.yaml")
    assert not is_1hop_meaningful(n2)
    assert is_1hop_meaningful(h2o)

    res_pdft = apply_preset(n2, "oo_mc_pdft_strict")
    assert res_pdft.deck.control.mc_pdft_functional == "ftpbe"
    assert res_pdft.deck.control.mc_pdft_grid_level == 4
    assert res_pdft.deck.control.mc_pdft_optimize_orbitals is True
    assert res_pdft.deck.control.default_basis == "DZP"
    assert "mc_pdft_functional" in res_pdft.applied_diff
    assert "+  mc_pdft_grid_level: 4" in res_pdft.yaml_diff
    assert len(res_pdft.deck_hash) == 64

    # Switching from OO-MC-PDFT to OO-PT2 cleanly clears MC-PDFT keys
    res_pt2 = apply_preset(res_pdft.deck, "oo_pt2")
    assert res_pt2.deck.control.mc_pdft_functional is None
    assert res_pt2.deck.control.pt2_method == "pair_domain_pt2"
    assert res_pt2.deck.control.pt2_orbital_feedback is True

    # Diatomic 1-hop note present on N2
    res_1hop = apply_preset(n2, "oo_mc_pdft_1hop")
    assert any("1-hop" in note for note in res_1hop.notes)

    # Basis change on EO TS1 strips basis-locked SZ seed vectors
    ts1 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml")
    assert any("seed" in s for s in (ts1.control.vb_orbital_specs or []))
    res_ts1_dz = apply_preset(ts1, "lvb_dz")
    assert all("seed" not in s for s in (res_ts1_dz.deck.control.vb_orbital_specs or []))
    assert any("basis-locked" in note for note in res_ts1_dz.notes)


# ---------------------------------------------------------------------------
# 3. R3 LiF covalent deck execution under run_localized_vb()
# ---------------------------------------------------------------------------


def test_r3_lif_covalent_deck_executes_under_run_localized_vb() -> None:
    deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "LiF_covalent_localized_vb.yaml")
    res = run_localized_vb(deck, quiet=True)
    assert res.converged is True
    # Oracle: tools/generate_lif_diabatic_series.py at R=2.955 Bohr gives -106.71476114 Ha
    assert abs(res.total_energy - (-106.7147611374014)) < 1.0e-5


# ---------------------------------------------------------------------------
# 4. Unified showcase dataset schema + R5 convergence validator
# ---------------------------------------------------------------------------


def test_showcase_dataset_schema_valid_and_r5_rejections() -> None:
    n2 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")
    dh = compute_canonical_deck_hash(n2)
    ds = ShowcaseDataset(
        system="N2",
        title="N2 Test Ladder",
        canonical_deck="examples/N2_localized_vb.yaml",
        deck_hash=dh,
        code_version="test-sha",
        generator="tools/generate_n2_showcase.py",
        provenance={"tolerances": dict(DEFAULT_SHOWCASE_TOLERANCES), "blas_threads": 1},
        experimental_reference={"system_key": "N2", "values": {"r_e_bohr": 2.0744}},
        rungs=[
            ShowcaseRungRecord(
                rung_id="lvb_dzp",
                preset="lvb_dzp",
                basis="DZP",
                deck_hash=dh,
                convergence=ConvergenceRecord(
                    converged=True, stop_reason="converged", grad_norm=1.2e-9, iterations=18
                ),
                observables={"total_energy_ha": -109.1},
                interpretability={"own_atom_character": 0.92},
                wall_time_s=0.5,
            )
        ],
    )
    payload = ds.to_dict()
    assert validate_showcase_dataset(payload) == []

    # R5 violation: guard-stopped run marked converged=True
    bad_guard = json.loads(json.dumps(payload))
    bad_guard["rungs"][0]["convergence"] = {
        "converged": True,
        "stop_reason": "ref_rise_guard",
        "grad_norm": 0.08,
        "iterations": 6,
    }
    errs = validate_showcase_dataset(bad_guard)
    assert any("R5 violation" in e for e in errs)

    # R5 violation: guard-stopped run missing grad_norm
    bad_gn = json.loads(json.dumps(payload))
    bad_gn["rungs"][0]["convergence"] = {
        "converged": False,
        "stop_reason": "interpretability_rotation_guard",
        "grad_norm": None,
        "iterations": 20,
    }
    errs_gn = validate_showcase_dataset(bad_gn)
    assert any("grad_norm" in e for e in errs_gn)


# ---------------------------------------------------------------------------
# 5. Sync lints (positive & negative cases)
# ---------------------------------------------------------------------------


def test_sync_lints_positive_on_live_repo() -> None:
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)


def test_sync_lints_negative_cases(tmp_path: Path) -> None:
    # Heritage lint: console.js selecting n2.yaml fails; un-allowlisted doc fails; Heritage section passes
    js_path = tmp_path / "phatpsy" / "api" / "console" / "console.js"
    js_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.write_text('if (item.name === "n2.yaml") o.selected = true;\n', encoding="utf-8")
    lif_doc = tmp_path / "docs" / "user" / "lif_diabatic_crossing.md"
    lif_doc.parent.mkdir(parents=True, exist_ok=True)
    lif_doc.write_text("# LiF\nCompare with phatpsy_scf here.\n", encoding="utf-8")

    h_findings, _ = lint_heritage_framing(tmp_path)
    h_checks = {f.check for f in h_findings}
    assert "heritage_console_default_forbidden" in h_checks
    assert "heritage_framing_lint" in h_checks

    # Moving reference under a labeled Heritage heading passes
    js_path.write_text('if (item.name === "N2_localized_vb.yaml") o.selected = true;\n', encoding="utf-8")
    lif_doc.write_text("# LiF\nClean VB content.\n\n## Heritage Notes\nHistorically phatpsy_scf.\n", encoding="utf-8")
    h_findings_clean, _ = lint_heritage_framing(tmp_path)
    assert h_findings_clean == []

    # YAML hygiene lint catches dead physical_net_spin, default control key, and un-allowlisted key
    n2_dst = tmp_path / "examples" / "N2_localized_vb.yaml"
    n2_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "examples" / "N2_localized_vb.yaml", n2_dst)
    n2_dst.write_text(
        n2_dst.read_text(encoding="utf-8")
        + "physical_net_spin: 0\n",
        encoding="utf-8",
    )
    y_findings, _ = lint_yaml_hygiene(tmp_path)
    assert any(f.check == "yaml_no_dead_physical_net_spin" for f in y_findings)

    # Benchmark traceability lint catches verified entry with null uncertainty
    b_dst = tmp_path / "data" / "validation_baselines" / "experimental_benchmarks.json"
    b_dst.parent.mkdir(parents=True, exist_ok=True)
    b_dst.write_text(
        json.dumps(
            {
                "systems": {
                    "N2": {
                        "observables": {
                            "r_e_bohr": {
                                "value": 2.0744,
                                "unit": "Bohr",
                                "uncertainty": None,
                                "source": "NIST",
                                "status": "verified",
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    b_findings, _ = lint_benchmark_traceability(tmp_path)
    assert any(f.check == "benchmark_verified_has_uncertainty" for f in b_findings)

    # Convergence lint catches invalid showcase dataset in data/showcase/
    s_dst = tmp_path / "data" / "showcase" / "bad_showcase.json"
    s_dst.parent.mkdir(parents=True, exist_ok=True)
    s_dst.write_text(json.dumps({"schema_version": "1.0", "rungs": []}), encoding="utf-8")
    c_findings, _ = lint_convergence_records(tmp_path, {"rungs": []})
    assert any(f.check == "showcase_dataset_schema" for f in c_findings)


# ---------------------------------------------------------------------------
# 6. Console preset endpoints, default fix, and oo_yaml_only guardrail
# ---------------------------------------------------------------------------


def test_console_presets_endpoints_and_guardrails() -> None:
    # oo_yaml_only guardrail remains intact on H2O
    h2o_entry = next(e for e in CONSOLE_TUTORIAL_EXAMPLES if e["id"] == "h2o_orbital_optimized_correlation")
    assert h2o_entry.get("oo_yaml_only") is True

    # Console default is N2_localized_vb.yaml (not heritage n2.yaml)
    js_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "console.js").read_text(encoding="utf-8")
    assert 'item.name === "N2_localized_vb.yaml"' in js_text
    assert 'item.name === "n2.yaml"' not in js_text

    html_text = (REPO_ROOT / "phatpsy" / "api" / "console" / "index.html").read_text(encoding="utf-8")
    assert 'id="level-preset-select"' in html_text
    assert 'id="preset-diff-view"' in html_text

    app = create_app()
    client = TestClient(app)

    r_list = client.get("/console/presets")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["version"] == PRESETS_VERSION
    assert body["count"] >= 10

    n2_yaml = (REPO_ROOT / "examples" / "N2_localized_vb.yaml").read_text(encoding="utf-8")
    r_apply = client.post(
        "/console/apply-preset",
        json={"yaml": n2_yaml, "preset": "oo_mc_pdft_strict"},
    )
    assert r_apply.status_code == 200
    applied = r_apply.json()
    assert applied["preset"]["name"] == "oo_mc_pdft_strict"
    assert "mc_pdft_grid_level: 4" in applied["yaml"]
    assert applied["yaml_diff"]
    assert len(applied["deck_hash"]) == 64

    # Invalid C1 combination rejected with HTTP 400
    r_bad = client.post(
        "/console/apply-preset",
        json={
            "yaml": n2_yaml,
            "preset": "oo_pt2",
            "extra_overrides": {"mask_hops": 1},
        },
    )
    assert r_bad.status_code == 400
    assert r_bad.json()["error"]["code"] == "INVALID_PRESET_COMBINATION"
