"""Tests for Stage 1 PR 1B N2/CO/NO diatomic showcase datasets, generators, and PT2 orthonormalization fix."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from phatpsy.presets import apply_preset, compute_canonical_deck_hash
from phatpsy.schema import CalculationDeck
from phatpsy.showcase_dataset import validate_showcase_dataset
from phatpsy.vb_driver import run_localized_vb
from tools._diatomic_showcase_common import DIATOMIC_LADDER_PRESETS, generate_diatomic_showcase
from tools.check_tutorial_sync import DEFAULT_MANIFEST, REPO_ROOT, check_tutorial_sync, format_report

SHOWCASE_FILES = {
    "N2": REPO_ROOT / "data" / "showcase" / "n2_showcase.json",
    "CO": REPO_ROOT / "data" / "showcase" / "co_showcase.json",
    "NO": REPO_ROOT / "data" / "showcase" / "no_showcase.json",
}


@pytest.mark.parametrize("system", ["N2", "CO", "NO"])
def test_diatomic_showcase_dataset_schema_oracle_parity_and_invariants(system: str) -> None:
    path = SHOWCASE_FILES[system]
    assert path.is_file(), f"Missing showcase dataset: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1. Unified schema + R5 convergence validation
    errors = validate_showcase_dataset(data)
    assert errors == [], f"Schema errors in {path.name}: {errors}"

    # 2. Canonical deck SHA-256 matches live deck
    deck = CalculationDeck.from_yaml(REPO_ROOT / data["canonical_deck"])
    assert data["deck_hash"] == compute_canonical_deck_hash(deck)

    # 3. Expected ladder rungs + PySCF references, and 1-hop explicitly omitted with note
    rungs_by_id = {r["rung_id"]: r for r in data["rungs"]}
    for pid in DIATOMIC_LADDER_PRESETS:
        assert pid in rungs_by_id, f"Missing rung {pid} in {system}"
    assert "oo_mc_pdft_1hop" not in rungs_by_id
    notes_text = " ".join(data["provenance"].get("notes", [])).lower()
    assert "1-hop" in notes_text

    for ref_id in ("pyscf_casscf_dzp", "pyscf_nevpt2_dzp", "pyscf_ccsd_t_dzp"):
        assert ref_id in rungs_by_id
        assert rungs_by_id[ref_id]["is_reference"] is True
        assert rungs_by_id[ref_id]["preset"] == "pyscf_reference"

    # 4. Exact oracle parity: oo_cas_dzp == pyscf_casscf_dzp in identical STO-6G DZP basis
    oo_cas = rungs_by_id["oo_cas_dzp"]["observables"]
    py_cas = rungs_by_id["pyscf_casscf_dzp"]["observables"]
    assert abs(oo_cas["r_e_bohr"] - py_cas["r_e_bohr"]) < 1.0e-3
    assert abs(oo_cas["omega_e_cm"] - py_cas["omega_e_cm"]) < 2.0
    assert abs(oo_cas["d_e_ev"] - py_cas["d_e_ev"]) < 5.0e-3

    # 5. Unrelaxed pt2_dzp matches pyscf_nevpt2_dzp closely (regression guard for orthonormalization fix)
    pt2 = rungs_by_id["pt2_dzp"]["observables"]
    py_nev = rungs_by_id["pyscf_nevpt2_dzp"]["observables"]
    assert abs(pt2["r_e_bohr"] - py_nev["r_e_bohr"]) < 2.0e-3
    assert abs(pt2["omega_e_cm"] - py_nev["omega_e_cm"]) < 5.0
    assert abs(pt2["d_e_ev"] - py_nev["d_e_ev"]) < 0.15

    # 6. Localization price recorded on lvb_dzp and oo_cas_dzp
    assert isinstance(rungs_by_id["lvb_dzp"]["interpretability"].get("localization_price_vs_oo_cas_mha"), float)
    assert rungs_by_id["oo_cas_dzp"]["interpretability"].get("localization_price_vs_oo_cas_mha") == 0.0

    # 7. System-specific physical observables
    if system == "CO":
        for pid in DIATOMIC_LADDER_PRESETS:
            obs = rungs_by_id[pid]["observables"]
            assert obs["dipole_z_debye"] > 0.0, f"CO rung {pid} flipped dipole sign: {obs['dipole_z_debye']}"
            assert obs["dipole_polarity"] == "C(-) O(+)"
        comp = data["provenance"]["asymptote_fix_comparison"]
        assert comp["before_r5_biased_dzp_oo_pt2_de_ev"] > 12.5
        assert 9.0 < comp["after_separated_atoms_dzp_oo_pt2_de_ev"] < 11.0

    if system == "NO":
        for pid in ("lvb_dzp", "mc_pdft_dzp", "pt2_dzp", "oo_pt2"):
            r = rungs_by_id[pid]
            assert r["observables"]["dipole_z_debye"] > 0.0
            assert r["observables"]["dipole_polarity"] == "N(-) O(+)"
            spins = r["interpretability"]["lowdin_spins"]
            assert abs(sum(spins.values()) - 1.0) < 1.0e-3
            assert 1.8 < r["interpretability"]["mayer_bond_order"] < 2.8
        comp = data["provenance"]["asymptote_fix_comparison"]
        assert comp["before_r5_biased_dzp_oo_pt2_de_ev"] > 8.5
        assert 4.5 < comp["after_separated_atoms_dzp_oo_pt2_de_ev"] < 6.5


def test_unrelaxed_pair_domain_pt2_orthonormalizes_vb_orbitals() -> None:
    """Regression test: unrelaxed pair_domain_pt2 in run_localized_vb must match E_vb exactly."""
    n2 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "N2_localized_vb.yaml")
    deck = apply_preset(n2, "pt2_dzp", basis="SZ", extra_overrides={"core_embedding": "all_electron"}).deck
    res = run_localized_vb(deck, quiet=True)
    pt2 = res["pair_domain_pt2"]
    assert abs(pt2["e_ref_ha"] - res["total_energy"]) < 1.0e-9
    assert -0.2 < pt2["e_pt2_corr_ha"] < 0.0


def test_generator_smoke_regeneration_within_tolerances(tmp_path: Path) -> None:
    """Smoke test: regenerating N2 lvb_sz matches committed dataset within stated tolerances."""
    committed = json.loads(SHOWCASE_FILES["N2"].read_text(encoding="utf-8"))
    committed_sz = next(r for r in committed["rungs"] if r["rung_id"] == "lvb_sz")
    tols = committed["provenance"]["tolerances"]

    out_path = tmp_path / "n2_smoke.json"
    ds = generate_diatomic_showcase(
        system="N2",
        title="N2 Smoke",
        canonical_deck_rel="examples/N2_localized_vb.yaml",
        generator_rel="tools/generate_n2_showcase.py",
        output_rel=str(out_path),
        elem_a="N",
        elem_b="N",
        r_expt_bohr=2.0744,
        ncas=6,
        nelecas=(3, 3),
        spin2s=0,
        presets=("lvb_sz",),
        include_pyscf=False,
    )
    regen = ds.to_dict()["rungs"][0]["observables"]
    ref = committed_sz["observables"]
    assert abs(regen["total_energy_ha"] - ref["total_energy_ha"]) <= tols["energy_ha"]
    assert abs(regen["r_e_bohr"] - ref["r_e_bohr"]) <= tols["bond_length_bohr"]
    assert abs(regen["omega_e_cm"] - ref["omega_e_cm"]) <= tols["frequency_cm"]
    assert abs(regen["d_e_ev"] - ref["d_e_ev"]) <= tols["dissociation_ev"]


def test_tutorial_sync_validates_all_showcase_datasets() -> None:
    """Live repo including data/showcase/{n2,co,no}_showcase.json passes C10/C11 sync lints."""
    report = check_tutorial_sync(repo_root=REPO_ROOT, manifest_path=DEFAULT_MANIFEST)
    assert report.ok, format_report(report)
