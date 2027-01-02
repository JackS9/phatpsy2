"""Regression tests for Track 4 EO -> AA DZP TS1 multi-state validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb
from tools.generate_eo_to_aa_showcase import _internal_metrics
from tools.run_eo_aa_dzp_ts1_multistate import _make_cas65_sa2_deck

REPO_ROOT = Path(__file__).resolve().parents[1]
DIAG_PATH = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_dzp_ts1_multistate.json"
GCP_DIAG_PATH = REPO_ROOT / "data" / "diagnostics" / "eo_to_aa_gcp_dzp_run.json"


def test_track4_eo_aa_ts1_multistate_diagnostic_invariants() -> None:
    assert DIAG_PATH.is_file(), f"Missing Track 4 diagnostic JSON: {DIAG_PATH}"
    d = json.loads(DIAG_PATH.read_text(encoding="utf-8"))

    # Stage 1: CAS(4,4) two-sheet hysteresis crossing bracket (step 13 -> 14)
    s1 = d["stage1_cas44_hysteresis"]
    br = s1["crossing_bracket"]
    assert br["lower_step"] == 13 and br["upper_step"] == 14
    assert br["de_b_minus_a_mha_range"][0] > 0.0
    assert br["de_b_minus_a_mha_range"][1] < 0.0
    rows_by_step = {r["step"]: r for r in s1["rows_ascending"]}
    # Sheet A stayed metastable past the crossing at step 15 before snapping to Sheet B at step 16
    assert rows_by_step[15]["de_b_minus_a_mha"] < -0.5
    assert abs(rows_by_step[16]["de_b_minus_a_mha"]) < 1.0e-3

    # Stage 2: CAS(6e,5o) SA(2) + CMS-PDFT smooth profile from step 0 -> 16 -> interp -> BIRAD
    s2 = d["stage2_cas65_sa2_cms_profile"]
    all_pts = list(s2["anchors"].values()) + list(s2["ridge_ascending"]) + list(s2["step16_to_birad_interp"])
    assert len(all_pts) == 11
    for pt in all_pts:
        assert pt["converged"] is True
        assert pt["cms_diabatize_converged"] is True
        assert len(pt["sa_root_energies_ha"]) == 2
        assert len(pt["cms_root_energies_ha"]) == 2
    # Monotonic gap narrowing from step 0 to step 16
    ridge = s2["ridge_ascending"]
    gaps = [r["sa_gap_ev"] for r in ridge]
    assert gaps == sorted(gaps, reverse=True)
    # CMS diabatic crossing sits right at step 15 (|H_11 - H_00| < 0.2 mHa)
    s15 = next(r for r in ridge if r["step"] == 15)
    h15 = s15["cms_heff_pdft_ha"]
    assert abs(h15[1][1] - h15[0][0]) < 2.0e-4
    # Peak strictly above BIRAD in both SA(2)-CAS and CMS-PDFT
    pk = s2["peak_summary"]
    assert pk["sa_peak_above_birad_kcal_mol"] > 0.0
    assert pk["cms_peak_above_birad_kcal_mol"] > 0.0

    # Stage 3a: Analytical SA-CPMCSCF vs central FD <= 1e-6 Ha/Bohr
    fd = d["stage3_oracles"]["sa_cpmcscf_fd"]
    assert fd["passes_1e6_gate"] is True
    assert fd["max_abs_err_ha_bohr"] <= 1.0e-6

    # Stage 3b: Pure-singlet (S=0) PySCF SA(2)-CASSCF(6,5) parity <= 1e-5 Ha
    py = d["stage3_oracles"]["pyscf_sa2_cas65_parity"]
    assert py["passes_1e4_ha_gate"] is True
    assert py["max_abs_deloc_minus_pyscf_ha"] <= 1.0e-5
    for label in ("EO", "BIRAD", "TS1_step15"):
        row = py["rows"][label]
        assert abs(row["deloc_minus_pyscf_ha"]) <= 1.0e-5
        assert row["pyscf_sa2_cas65"]["spin_square_avg"] <= 1.0e-9
        assert row["pyscf_sa2_cas65_raw_spin_mixed"]["spin_square_avg"] > 0.9

    # Stage 4: Honest codimension-2 avoided-crossing oscillation record
    s4 = d["stage4_harvey_mecp_diagnostic"]
    assert s4["converged"] is False
    assert s4["stop_reason"] == "avoided_crossing_2cycle_oscillation_codim2_same_spin"
    assert len(s4["history"]) == 8
    assert s4["min_abs_delta_e_ha"] < 1.0e-3


def test_cas65_sa2_cms_pdft_and_grad_smoke_sz() -> None:
    """Fast SZ/STO-6G smoke check for CAS(6e,5o) SA(2)+CMS-PDFT and SA-CPMCSCF gradient at TS1_step15."""
    gcp = json.loads(GCP_DIAG_PATH.read_text(encoding="utf-8"))
    coords_15 = gcp["dzp_stationary_points"]["TS1"]["trajectory"][15]["coordinates"]
    assert _internal_metrics(np.asarray(coords_15, dtype=float))["R_C1_O1_bohr"] > 4.4

    dk = _make_cas65_sa2_deck(coords_15, "smoke_sz_cas65_ts1", basis="SZ", with_cms_pdft=True, grid_level=3)
    res = run_localized_vb(dk, quiet=True)
    assert res["converged"] is True
    ms = res["ms_pdft"]
    assert ms["diabatize_converged"] is True
    sa_es = res["state_average"]["root_energies_ha"]
    assert len(sa_es) == 2
    assert (sa_es[1] - sa_es[0]) * 27.211386245988 < 1.0

    dk_g = _make_cas65_sa2_deck(coords_15, "smoke_sz_cas65_grad", basis="SZ", with_cms_pdft=False)
    drv = LocalizedVBDriver(quiet=True)
    out = drv.sa_root_gradients_and_nacme(
        dk_g,
        roots=(0,),
        compute_nacme=False,
        cpmcscf_rtol=1.0e-5,
        quiet=True,
        warm_orbitals=res.get("localized_orbitals_embedded"),
    )
    g0 = np.asarray(out["root_gradients"][0], dtype=float)
    assert g0.shape == (7, 3)
    assert np.all(np.isfinite(g0))
