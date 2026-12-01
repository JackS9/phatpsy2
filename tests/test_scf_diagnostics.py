"""Tests for Stage 0 SCF diagnostic tools (SCF Convergence Robustness Plan).

Verifies non-circular properties and bit-reproducibility of:
  - ``tools/diagnose_screening_fit.py``: exact 400-pt log-grid Poisson integral
    charge conservation (``|Q(R_max) - N| < 1e-6``), ``< 1e-10`` parity with
    Fortran ``fit_screening_simplex`` on C, N, O, F, and byte-identical JSON
    across independent invocations.
  - ``tools/diagnose_scf_diatomics.py``: schema completeness (cycle history,
    per-atom charges/spins/eigenvalues/occupations, projector metrics, and
    last-window oscillation diagnostics) and byte-identical JSON across
    independent invocations (``max|Delta| == 0.0``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def _pinned_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def test_diagnose_screening_fit_parity_and_reproducibility(tmp_path: Path) -> None:
    """Screening-fit diagnostic reproduces Fortran vcoef to < 1e-10 and is byte-reproducible."""
    script = REPO_ROOT / "tools" / "diagnose_screening_fit.py"
    out1 = tmp_path / "screening_1.json"
    out2 = tmp_path / "screening_2.json"
    env = _pinned_env()

    subprocess.run(
        [sys.executable, str(script), "--output", str(out1)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    subprocess.run(
        [sys.executable, str(script), "--output", str(out2)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )

    text1 = out1.read_text(encoding="utf-8")
    text2 = out2.read_text(encoding="utf-8")
    assert text1 == text2, "diagnose_screening_fit.py JSON is not byte-reproducible"

    report = json.loads(text1)
    atoms = report["atoms"]
    assert set(atoms.keys()) == {"C", "N", "O", "F"}
    for elem in ("C", "N", "O", "F"):
        entry = atoms[elem]
        assert entry["charge_norm_error"] < 1.0e-6, (
            f"{elem}: Poisson Q(R_max) charge error {entry['charge_norm_error']:.3e}"
        )
        assert entry["max_vcoef_diff"] < 1.0e-10, (
            f"{elem}: Fortran vs Python vcoef diff {entry['max_vcoef_diff']:.3e}"
        )
        assert entry["weighted_rms"] > 0.0
        assert "2.0744" in entry["delta_v_at_radii_ha"]
        assert "2.1320" in entry["delta_v_at_radii_ha"]


def test_diagnose_scf_diatomics_quick_schema_and_reproducibility(tmp_path: Path) -> None:
    """Diatomic SCF diagnostic (--quick) emits complete metrics and is byte-reproducible."""
    script = REPO_ROOT / "tools" / "diagnose_scf_diatomics.py"
    out1 = tmp_path / "diatomics_1.json"
    out2 = tmp_path / "diatomics_2.json"
    env = _pinned_env()

    subprocess.run(
        [sys.executable, str(script), "--quick", "--output", str(out1)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    subprocess.run(
        [sys.executable, str(script), "--quick", "--output", str(out2)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )

    text1 = out1.read_text(encoding="utf-8")
    text2 = out2.read_text(encoding="utf-8")
    assert text1 == text2, "diagnose_scf_diatomics.py --quick JSON is not byte-reproducible"

    report = json.loads(text1)
    cases = report["cases"]
    assert len(cases) == 2
    case_ids = [c["case_id"] for c in cases]
    assert case_ids == ["N2_DZ_sp_auto", "CO_DZ_sp_smear_1e-3"]

    for case in cases:
        assert case["cycles"] >= 1
        assert len(case["cycle_history"]) == case["cycles"]
        assert len(case["atoms"]) == 2
        assert len(case["projector_metrics"]) == 2
        osc = case["oscillation"]
        assert "last_window_spread_ha" in osc
        assert "dominant_period_cycles" in osc
        assert "empirical_contraction_mu" in osc
        for pm in case["projector_metrics"]:
            assert pm["lambda_max_p1"] >= 0.0
            assert pm["p2_frobenius_max"] >= 0.0


def test_stage1_ablation_toggles_default_off_and_dataset_valid() -> None:
    """Stage 1 opt-in Fortran toggles default to off and committed ablation table is complete."""
    import _phatpsy_core

    assert not bool(_phatpsy_core.state.diag_pk5_occ_weight)
    assert int(_phatpsy_core.state.diag_freeze_pk2_cycle) == 0
    assert float(_phatpsy_core.state.diag_vdamp_pk2) < 0.0
    assert float(_phatpsy_core.state.diag_reg_delta) < 0.0
    assert not bool(_phatpsy_core.state.diag_use_partitioned_ortho)
    assert not bool(_phatpsy_core.state.diag_record_trace)

    dataset_path = REPO_ROOT / "data" / "diagnostics" / "n2_oscillation_ablation.json"
    assert dataset_path.exists(), f"Missing Stage 1 ablation dataset: {dataset_path}"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert data["mode"] == "ablation_n2"
    assert data["system"] == "N2"

    rows = data["rows"]
    assert len(rows) >= 50
    ids_by_basis = {b: {r["ablation_id"] for r in rows if r["basis"] == b} for b in ("DZ", "DZP")}
    for basis in ("DZ", "DZP"):
        for required_id in (
            "baseline_unseeded",
            "ref_seeded_sp",
            "A1_pk5_occ_eval",
            "A2_freeze_pk2_k20",
            "A3_vdamp_pk2_0.9",
            "A3_uniform_vdamp_0.9",
            "A3_adaptive_damping",
            "B_reg_delta_0.42",
            "C_cdamp_1",
            "D_partitioned_ortho",
        ):
            assert required_id in ids_by_basis[basis], f"Missing {required_id} for {basis}"

    # Verify Ablation E spectrum is recorded for both DZ and DZP baselines
    spectra = [r for r in rows if "late_cycle_spectrum_100_300" in r]
    assert {r["basis"] for r in spectra} == {"DZ", "DZP"}

    # Verify symmetry and C_cdamp_1 honest convergence + virial compliance on both DZ and DZP
    for r in rows:
        assert r["dipole_debye"] < 1.0e-10
    cdamp1_rows = [r for r in rows if r["ablation_id"] == "C_cdamp_1"]
    assert len(cdamp1_rows) == 4  # DZ/DZP x 1e-6/1e-8
    for r in cdamp1_rows:
        assert r["converged"] is True
        assert r["stop_reason"] == "converged"
        assert r["virial_error"] <= 0.05

