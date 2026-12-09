"""Tests for Stage 3b local pair-domain PT2 (phatpsy/pair_domain_pt2.py).

Covers:
1. Zero-PySCF AST guard on production ``phatpsy/pair_domain_pt2.py``.
2. Exact SC-NEVPT2 oracle parity at ``tier_full`` vs test-only ``pyscf.mrpt.NEVPT``
   and Hylleraas stationarity residual (<= 1e-10 Ha).
3. Defaults-off bit-identity, YAML round-trip, Combination Contract C1 enforcement
   (MC-PDFT + PT2 mutually exclusive), and Python/CLI/REST API parity smoke tests.
4. Stage 3b validation dataset gates (``data/diagnostics/pair_domain_pt2_validation.json``):
   Block (a) null, Block (b) & smooth-PES continuity, Block (c) size consistency &
   dispersion separation, Block (d) exact slab nulls & per-pair tables, Block (e),
   and masked orbital-gradient diagnostic.
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PT2_MODULE_PATH = REPO_ROOT / "phatpsy/pair_domain_pt2.py"
VALIDATION_JSON = REPO_ROOT / "data/diagnostics/pair_domain_pt2_validation.json"
LOCKED_REMAINDER_JSON = REPO_ROOT / "data/diagnostics/correlation_remainder.json"
LOCKED_BOVB_JSON = REPO_ROOT / "data/diagnostics/bovb_breathing_leg.json"


def test_zero_pyscf_in_production_pt2_module() -> None:
    """Dependency discipline: production phatpsy/pair_domain_pt2.py has zero PySCF imports."""
    tree = ast.parse(PT2_MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pyscf"), f"Forbidden PySCF import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pyscf"), f"Forbidden PySCF import from: {mod}"


def test_nevpt2_oracle_parity_and_hylleraas_stationarity() -> None:
    """Test-only PySCF mrpt.NEVPT oracle parity (<= 1e-8 Ha) and Hylleraas residual (<= 1e-10 Ha)."""
    from pyscf import gto, scf, mcscf, mrpt
    from phatpsy.pair_domain_pt2 import evaluate_pair_domain_pt2

    for atom_str, ncas, nelecas in [
        ("H 0 0 0; H 0 0 0.74", 2, (1, 1)),
        ("Li 0 0 0; H 0 0 1.60", 2, (1, 1)),
        ("H 0 0 0; F 0 0 0.917", 2, (1, 1)),
    ]:
        mol = gto.M(atom=atom_str, basis="6-31g", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = 1.0e-12
        mc.conv_tol_grad = 1.0e-9
        mc.fcisolver.conv_tol = 1.0e-12
        mc.kernel()
        e_pyscf = float(mrpt.NEVPT(mc).kernel())

        S = mol.intor("int1e_ovlp")
        h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        eri = mol.intor("int2e")
        ncore = mc.ncore
        Ci = mc.mo_coeff[:, :ncore]
        Ca = mc.mo_coeff[:, ncore : ncore + ncas]
        atom_of = np.array([mol.ao_labels(fmt=False)[i][0] for i in range(mol.nao)], dtype=int)
        coords = mol.atom_coords()

        res = evaluate_pair_domain_pt2(
            S, h, eri, float(mol.energy_nuc()),
            Ci, Ca, nelecas,
            atom_of=atom_of, coords=coords,
            civec=mc.ci,
            domain_tier="tier_full",
            domain_mode="fixed_path",
            integral_mode="exact",
        )
        assert abs(res.e_pt2_corr_ha - e_pyscf) <= 1.0e-8
        assert res.hylleraas_residual_max <= 1.0e-10
        assert abs(sum(res.pair_energies_ha.values()) - res.e_pt2_corr_ha) <= 1.0e-12
        assert abs((res.e_singles_ha + res.e_doubles_ha) - res.e_pt2_corr_ha) <= 1.0e-12


def test_pt2_yaml_roundtrip_defaults_off_c1_enforcement_and_parity(tmp_path: Path) -> None:
    """Defaults-off bit-identity, YAML round-trip, C1 enforcement, and Python/CLI/REST parity."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app
    from phatpsy.cli import main as cli_main
    from phatpsy.correlation_remainder import build_block_a_deck
    from phatpsy.schema import CalculationDeck, ControlConfig
    from phatpsy.vb_driver import run_localized_vb

    # 1. Defaults-off bit-identity on H2 DZ
    deck_off = build_block_a_deck("H2", "DZ", 1.401)
    deck_off.control.method = "masked_vb"
    deck_off.control.integral_backend = "sto_ng"
    deck_off.control.core_embedding = "all_electron"
    assert deck_off.control.pt2_method is None
    assert "pt2_method" not in deck_off.control.to_dict()

    st_off_1 = run_localized_vb(deck_off, quiet=True)
    st_off_2 = run_localized_vb(CalculationDeck.from_yaml(deck_off.to_yaml()), quiet=True)
    assert "pair_domain_pt2" not in st_off_1
    assert st_off_1["total_energy"] == st_off_2["total_energy"]

    # 2. C1 enforcement: MC-PDFT and PT2 cannot be enabled simultaneously
    with pytest.raises(ValueError, match="C1"):
        ControlConfig(mc_pdft_functional="tpbe", pt2_method="pair_domain_pt2")

    # 3. YAML round-trip with PT2 enabled
    deck_on = CalculationDeck.from_yaml(deck_off.to_yaml())
    deck_on.control.pt2_method = "pair_domain_pt2"
    deck_on.control.pt2_domain_tier = "tier_1"
    deck_on.control.pt2_domain_mode = "tapered"
    deck_on.control.pt2_integral_mode = "exact"
    deck_on.control.pt2_level_shift = 0.0
    rt = CalculationDeck.from_yaml(deck_on.to_yaml())
    assert rt.control.pt2_method == "pair_domain_pt2"
    assert rt.control.pt2_domain_tier == "tier_1"
    assert rt.control.pt2_domain_mode == "tapered"
    assert rt.control.pt2_integral_mode == "exact"
    assert rt.control.pt2_level_shift == 0.0

    # 4. Python API run + baseline VB energy bit-identical
    st_on = run_localized_vb(rt, quiet=True)
    assert st_on["total_energy"] == st_off_1["total_energy"]
    assert "pair_domain_pt2" in st_on
    assert st_on["pair_domain_pt2"]["domain_tier"] == "tier_1"
    assert st_on["pair_domain_pt2"]["e_pt2_corr_ha"] <= 0.0

    # 5. CLI parity
    yaml_file = tmp_path / "h2_vb.yaml"
    yaml_file.write_text(deck_off.to_yaml(), encoding="utf-8")
    out_json = tmp_path / "h2_pt2.json"
    rc = cli_main([
        "vb", str(yaml_file),
        "--pt2", "pair_domain_pt2",
        "--pt2-domain-tier", "tier_1",
        "--pt2-domain-mode", "tapered",
        "-o", str(out_json),
    ])
    assert rc == 0
    cli_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_data["pair_domain_pt2"]["e_tot_ha"] == pytest.approx(
        st_on["pair_domain_pt2"]["e_tot_ha"], abs=1.0e-12
    )

    # 6. REST API parity + C1 conflict rejection
    app = create_app(data_dir=tmp_path / "results")
    with TestClient(app) as client:
        # C1 conflict returns 400
        bad = client.post(
            "/api/v1/vb",
            json={
                "deck": deck_off.to_yaml(),
                "input_format": "yaml",
                "mc_pdft_functional": "tpbe",
                "pt2_method": "pair_domain_pt2",
            },
        )
        assert bad.status_code == 400

        # Valid PT2 job
        resp = client.post(
            "/api/v1/vb",
            json={
                "deck": deck_off.to_yaml(),
                "input_format": "yaml",
                "pt2_method": "pair_domain_pt2",
                "pt2_domain_tier": "tier_1",
                "pt2_domain_mode": "tapered",
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        job_res = {}
        for _ in range(100):
            job_res = client.get(f"/api/v1/jobs/{job_id}").json()
            if job_res.get("status") in ("done", "failed"):
                break
            time.sleep(0.05)
        assert job_res["status"] == "done", job_res
        pt2_out = job_res.get("result", {}).get("pair_domain_pt2")
        if pt2_out is None:
            res_resp = client.get(f"/api/v1/jobs/{job_id}/result").json()
            pt2_out = res_resp.get("pair_domain_pt2") or res_resp.get("result", {}).get("pair_domain_pt2")
        assert pt2_out is not None
        assert pt2_out["e_tot_ha"] == pytest.approx(st_on["pair_domain_pt2"]["e_tot_ha"], abs=1.0e-12)


def test_pt2_validation_dataset_gates() -> None:
    """Validate Stage 3b dataset gates and confirm frozen datasets are intact."""
    assert VALIDATION_JSON.is_file(), f"Missing {VALIDATION_JSON}"
    data = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    assert data["zero_pyscf_production_path"] is True
    assert data["threads_pinned"] == 1
    assert data["default_level_shift"] == 0.0

    # Oracle parity rows
    assert len(data["oracle_parity"]) >= 6
    for row in data["oracle_parity"]:
        assert row["hylleraas_residual_max"] <= 1.0e-10
        assert row["abs_diff_ha"] <= 1.0e-6

    # Block (a) 56 entries: null holds (< 1.5936 mHa)
    assert len(data["block_a"]) == 56
    max_a = max(r["tier_1"]["delta_e_pt2_loc_mha"] for r in data["block_a"])
    assert max_a < 1.5936, f"Block (a) null regressed: {max_a:.4f} mHa"

    # Block (b) 10 entries + smooth-PES 5-point scan
    assert len(data["block_b"]) == 10
    sp = data["smooth_pes_eo_ts1"]
    assert len(sp["points"]) == 5
    assert np.isfinite(sp["fixed_path_max_d2_mha"])
    assert np.isfinite(sp["tapered_max_d2_mha"])

    # Block (c) weak pairs: long-range nonpolar size consistency <= 0.05 mHa,
    # and inter-pair dispersion <= 0.05 mHa on all 7 long-range dimers
    assert len(data["block_c"]) == 28
    for r in data["block_c"]:
        if r["regime"] == "long_range":
            assert abs(r["inter_pair_dispersion_mha"]) <= 0.05, (
                f"Long-range dispersion fail: {r['pair']} {r['basis']} {r['inter_pair_dispersion_mha']}"
            )
            if r["pair"] in ("He2", "Ne2", "H2...He", "H2...Ne"):
                assert abs(r["e_int_vb_pt2_mha"]) <= 0.05, (
                    f"Size consistency fail: {r['pair']} {r['basis']} {r['e_int_vb_pt2_mha']}"
                )

    # Block (d) 7 slab entries: Ni_bulk / Ni_slab exact nulls
    assert len(data["block_d"]) == 7
    for r in data["block_d"]:
        if r["slab_system"] in ("Ni_bulk", "Ni_slab"):
            assert r["tier_1"]["delta_e_pt2_loc_mha"] <= 1.0e-6
        assert len(r["tier_1"]["vb"]["pair_energies_ha"]) >= 3

    # Block (e) 4 entries
    assert len(data["block_e"]) == 4

    # Orbital-gradient diagnostic (6 systems)
    assert len(data["orbital_gradient_diagnostic"]) == 6
    for g in data["orbital_gradient_diagnostic"]:
        assert np.isfinite(g["grad_pt2_norm_l2"])
        assert np.isfinite(g["delta_e_1step_mha"])

    # Frozen datasets untouched
    cr = json.loads(LOCKED_REMAINDER_JSON.read_text(encoding="utf-8"))
    assert len(cr["entries"]) == 207
    bovb = json.loads(LOCKED_BOVB_JSON.read_text(encoding="utf-8"))
    assert len(bovb["entries"]) == 18
