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


def test_benchmark_burndown_atct_d0_and_lif_conflict() -> None:
    """Verify ATcT/Mar 2026 D0 burn-down, D0!=De definitions, non-overwrite, and LiF D0 conflict."""
    bench = json.loads(
        (REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json").read_text(encoding="utf-8")
    )
    sys_map = bench["systems"]

    # N2: ATcT verified alongside preserved legacy 9.759 eV
    n2_obs = sys_map["N2"]["observables"]
    assert n2_obs["dissociation_energy_d0_atct_kj_mol"]["value"] == 941.146
    assert n2_obs["dissociation_energy_d0_atct_kj_mol"]["uncertainty"] == 0.047
    assert n2_obs["dissociation_energy_d0_atct_kj_mol"]["status"] == "verified"
    assert sys_map["N2"]["dissociation_energy_d0_ev"] == 9.759

    # CO: ATcT verified alongside preserved legacy 11.087 eV
    co_obs = sys_map["CO"]["observables"]
    assert co_obs["dissociation_energy_d0_atct_kj_mol"]["value"] == 1072.041
    assert co_obs["dissociation_energy_d0_atct_kj_mol"]["uncertainty"] == 0.055
    assert co_obs["dissociation_energy_d0_atct_kj_mol"]["status"] == "verified"
    assert sys_map["CO"]["dissociation_energy_d0_ev"] == 11.087

    # NO: Mar 2026 preferred + ATcT both cited and verified
    no_obs = sys_map["NO"]["observables"]
    assert no_obs["dissociation_energy_d0_kj_mol"]["value"] == 626.8064
    assert no_obs["dissociation_energy_d0_kj_mol"]["uncertainty"] == 0.0024
    assert no_obs["dissociation_energy_d0_kj_mol"]["status"] == "verified"
    assert "ATcT" in no_obs["dissociation_energy_d0_kj_mol"]["source"]
    assert no_obs["dissociation_energy_d0_atct_kj_mol"]["value"] == 626.83
    assert no_obs["dissociation_energy_d0_atct_kj_mol"]["uncertainty"] == 0.06
    assert sys_map["NO"]["dissociation_energy_d0_ev"] == 6.496

    # D0 != De definition explicitly stated on every D0/De slot
    for sname in ("N2", "CO", "NO"):
        obs = sys_map[sname]["observables"]
        for k, v in obs.items():
            if "dissociation_energy" in k:
                assert "definition" in v and v["definition"]

    # LiF: D0 stays null with 570 vs 537+/-21 conflict documented; r_e, dipoles, IP, EA verified; R_c derived_model
    lif_obs = sys_map["LiF"]["observables"]
    assert sys_map["LiF"]["dissociation_energy_d0_ev"] is None
    assert lif_obs["dissociation_energy_d0_ev"]["value"] is None
    assert lif_obs["dissociation_energy_d0_ev"]["status"] == "reference_unverified"
    assert "570" in lif_obs["dissociation_energy_d0_ev"]["source"]
    assert "537" in lif_obs["dissociation_energy_d0_ev"]["source"]
    assert lif_obs["r_e_bohr"]["status"] == "verified"
    assert lif_obs["r_e_bohr"]["uncertainty"] == 0.00006
    assert lif_obs["dipole_moment_eq_debye"]["value"] == 6.2839
    assert lif_obs["dipole_moment_eq_debye"]["uncertainty"] == 0.001
    assert lif_obs["dipole_moment_v0_debye"]["value"] == 6.3248
    assert lif_obs["li_ionization_potential_ev"]["status"] == "verified"
    assert lif_obs["f_electron_affinity_ev"]["uncertainty"] == 0.0000025
    assert lif_obs["ionic_covalent_crossing_r_c_bohr"]["status"] == "derived_model"

    # Part 2 dipole & spin-orbit definitions: CO mu(v=0) vs mu_e, NO X 2Pi_1/2 vs 3/2
    assert co_obs["dipole_moment_v0_debye"]["value"] == 0.1098
    assert co_obs["dipole_moment_v0_debye"]["uncertainty"] == 0.00003
    assert co_obs["dipole_moment_v0_debye"]["status"] == "verified"
    assert co_obs["dipole_moment_eq_debye"]["value"] == 0.123
    assert no_obs["harmonic_frequency_pi12_cm"]["value"] == 1904.204
    assert no_obs["harmonic_frequency_pi32_cm"]["value"] == 1904.04
    assert no_obs["permanent_dipole_debye"]["status"] == "sourced_no_uncertainty_in_compilation"
