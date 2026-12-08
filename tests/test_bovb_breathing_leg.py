"""Stage 1 verification suite: BOVB breathing-leg measurement (Test 3 leg).

Validates ``data/diagnostics/bovb_breathing_leg.json`` against the locked design note
(``docs/development/bovb-breathing-leg-design-note.md``) and Stage 1 gates in
``docs/development/dynamic-correlation-build-plan.md``:
- 18-point schema and entry-list completeness (10 Block (b), 4 Block (d), 4 Block (e)).
- Frozen 207-entry ``data/diagnostics/correlation_remainder.json`` invariance and
  exact geometry / basis / active-space / E_VB parity.
- Strict MaskedVB convergence (``vb_converged is True`` and ``vb_grad_norm_proj <= 1e-6``)
  across all 18 entries.
- PySCF oracle parity (<= 1e-8 Ha) on all 14 molecular entries and engine cross-check
  bound on all 4 Block (d) entries.
- Exact sum rules (weight sum == 1, PM invariance, per-configuration (B)+(A) closure
  < 1e-10 Ha, attribution agreement <= 1.0 mHa, variational delta_e_breath <= 0).
- Exact recomputation of all Stage 1 Test 3 headline numbers asserted verbatim against
  ``docs/development/correlation-remainder-assessment.md``.
- Fast mathematical unit check of ``fixed_config_energy_and_grad`` (J/K vs 4-index
  parity and exact Fréchet Löwdin gradient vs central finite differences).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phatpsy.bovb_breathing_leg import (
    BOVB_LEG_ENTRY_LIST,
    DEFAULT_BOVB_LEG_OUTPUT,
    DEFAULT_LOCKED_DATASET,
    fixed_config_energy_and_grad,
)
from phatpsy.correlation_remainder import HARTREE_TO_KCAL, ORACLE_TOL_HA, THRESHOLDS

REPO_ROOT = Path(__file__).resolve().parents[1]
BOVB_PATH = REPO_ROOT / DEFAULT_BOVB_LEG_OUTPUT
LOCKED_PATH = REPO_ROOT / DEFAULT_LOCKED_DATASET
ASSESSMENT_PATH = REPO_ROOT / "docs/development/correlation-remainder-assessment.md"
DESIGN_NOTE_PATH = REPO_ROOT / "docs/development/bovb-breathing-leg-design-note.md"


def _find_locked(entries, source_block: str, label: str, basis: str):
    for e in entries:
        if e["block"] != source_block or e["basis"] != basis:
            continue
        if source_block == "b" and e.get("path_point") == label:
            return e
        if source_block == "d" and e.get("slab_system") == label:
            return e
        if source_block == "e" and e.get("system") == label:
            return e
    raise AssertionError(f"Locked entry missing for ({source_block}, {label}, {basis})")


def test_bovb_breathing_leg_schema_parity_and_gates() -> None:
    """Validate all 18 Stage 1 entries against schema, convergence, parity, and sum-rule gates."""
    assert DESIGN_NOTE_PATH.is_file(), f"Missing design note: {DESIGN_NOTE_PATH}"
    assert BOVB_PATH.is_file(), f"Missing Stage 1 dataset: {BOVB_PATH}"
    assert LOCKED_PATH.is_file(), f"Missing locked dataset: {LOCKED_PATH}"

    data = json.loads(BOVB_PATH.read_text(encoding="utf-8"))
    locked = json.loads(LOCKED_PATH.read_text(encoding="utf-8"))

    # Frozen 207-entry dataset integrity
    assert locked["schema_version"] == "1.0"
    assert locked["blocks"] == ["a", "b", "c", "d", "e"]
    assert len(locked["entries"]) == 207

    # Stage 1 dataset header metadata
    assert data["schema_version"] == "1.0"
    assert data["plan"] == "docs/development/dynamic-correlation-build-plan.md"
    assert data["design_note"] == "docs/development/bovb-breathing-leg-design-note.md"
    assert data["generated_by"] == "tools/measure_correlation_remainder.py --block bovb-leg"
    assert data["locked_remainder_source"] == "data/diagnostics/correlation_remainder.json"
    assert data["threads_pinned"] == 1
    assert data["weight_definition"] == "lowdin_within_mask_pm_orthonormal"

    entries = data["entries"]
    assert len(entries) == len(BOVB_LEG_ENTRY_LIST) == 18

    got_keys = [(e["source_block"], e["label"], e["basis"]) for e in entries]
    assert got_keys == list(BOVB_LEG_ENTRY_LIST)

    for e in entries:
        sb = e["source_block"]
        lbl = e["label"]
        bas = e["basis"]
        lk = _find_locked(locked["entries"], sb, lbl, bas)

        # Same basis, same active space, exact reused geometry
        assert e["basis"] == lk["basis"]
        assert e["active_space"] == lk["active_space"]
        assert e["geometry_max_diff_bohr"] <= 1.0e-12
        assert len(e["geometry_bohr"]) == len(lk["geometry_bohr"])

        # Strict convergence on all 18 entries
        assert e["vb_converged"] is True, f"Unconverged entry: {(sb, lbl, bas)}"
        assert e["vb_grad_norm_proj"] <= 1.0e-6, f"Grad norm > 1e-6 on {(sb, lbl, bas)}: {e['vb_grad_norm_proj']}"
        assert isinstance(e["seed_casci_energy"], float)
        assert isinstance(e["orbital_relaxation_lowering_ha"], float)
        assert e["orbital_relaxation_lowering_ha"] >= -1.0e-10

        # Exact reproduction of locked E_VB
        assert e["locked_e_vb_diff_ha"] <= 1.0e-8, f"Locked E_VB drift on {(sb, lbl, bas)}: {e['locked_e_vb_diff_ha']}"

        # Oracle / engine parity
        ref = e["reference"]
        if sb in ("b", "e"):
            assert ref["kind"] == "pyscf_casscf_oracle"
            assert ref["oracle_parity_ha"] <= ORACLE_TOL_HA
        else:
            assert ref["kind"] == "engine_casscf"
            assert ref["engine_crosscheck_bound_ha"] <= 1.0e-10

        # Pipek-Mezey unitary invariance within identical masks
        pm_tol = 1.0e-10 if sb in ("b", "e") else 1.0e-5
        assert e["pm_invariance_diff_ha"] < pm_tol

        # Weight sum rules (strictly non-negative, exact unit sum)
        assert abs(e["weight_sum"] - 1.0) < 1.0e-12
        assert 0.0 <= e["w_covalent"] <= 1.0
        assert 0.0 <= e["w_ionic"] <= 1.0
        assert abs((e["w_covalent"] + e["w_ionic"]) - 1.0) < 1.0e-12
        assert 0.0 < e["weight_sampled"] <= 1.0 + 1.0e-12

        # Variational breathing lowering & sign convention
        assert 0.0 <= e["alpha_opt"] <= 1.0
        assert e["delta_e_breath_var_ha"] <= 0.0
        assert e["delta_e_breath_var_mha"] == pytest.approx(abs(e["delta_e_breath_var_ha"]) * 1000.0, abs=1.0e-12)

        # Sum-rule closure (< 1e-10 Ha) and attribution agreement (<= 1.0 mHa)
        assert e["max_config_closure_residual_ha"] < 1.0e-10
        assert e["remainder_attribution_residual_mha"] <= THRESHOLDS["attribution_agreement_mha"]
        assert len(e["top_structures"]) == e["n_configs_sampled"] >= 1
        for st in e["top_structures"]:
            assert st["closure_residual_ha"] < 1.0e-10


def test_stage1_assessment_addendum_numbers() -> None:
    """Recompute all Stage 1 Test 3 headline numbers from JSON and assert against assessment doc."""
    data = json.loads(BOVB_PATH.read_text(encoding="utf-8"))
    doc = ASSESSMENT_PATH.read_text(encoding="utf-8")

    entries = data["entries"]
    assert len(entries) == 18

    for e in entries:
        de_vs_vb = (e["e_sub_breath_ha"] - e["e_vb_ha"]) * 1.0e3
        assert f"{e['delta_e_breath_var_mha']:.4f}" in doc
        assert f"{e['alpha_opt']:.3f}" in doc
        assert f"{e['coverage_fraction_var'] * 100.0:.1f}%" in doc
        assert f"{e['w_covalent']:.4f}" in doc
        assert f"{e['w_ionic']:.4f}" in doc
        assert f"{e['weight_sampled']:.4f}" in doc
        assert f"{de_vs_vb:+.4f}" in doc

    # Recompute EO -> TS1 barrier shift in DZ and DZP
    by_key = {(e["source_block"], e["label"], e["basis"]): e for e in entries}
    for bas in ("DZ", "DZP"):
        eo = by_key[("b", "EO", bas)]
        ts1 = by_key[("b", "TS1", bas)]
        vb_cas_bar = ((ts1["e_vb_ha"] - eo["e_vb_ha"]) - (ts1["e_casscf_ha"] - eo["e_casscf_ha"])) * HARTREE_TO_KCAL
        br_shift = (ts1["delta_e_breath_var_ha"] - eo["delta_e_breath_var_ha"]) * HARTREE_TO_KCAL
        net_bar = vb_cas_bar + br_shift
        assert f"{br_shift:+.3f}" in doc
        assert f"{net_bar:+.3f}" in doc

    # Governance check: no Stage 2 decision claimed by the addendum
    assert "Jack's decision" in doc


def test_fixed_config_energy_and_frechet_gradient_fd() -> None:
    """Verify exact J/K vs 4-index parity and Fréchet Löwdin analytic gradient vs central FD."""
    from pyscf import ao2mo
    from phatpsy.correlation_remainder import build_block_a_deck, build_sto6g_integrals

    deck = build_block_a_deck("H2O", "DZ", 1.8088)
    ints = build_sto6g_integrals(list(deck.geometry), "DZ")
    n = ints.nao
    n_i, n_a = 3, 4

    rng = np.random.default_rng(12345)
    # Build random non-orthogonal Xi, Xa with well-conditioned overlap
    w_s, v_s = np.linalg.eigh(0.5 * (ints.S + ints.S.T))
    S_inv_half = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    Q_rand, _ = np.linalg.qr(rng.standard_normal((n, n_i + n_a)))
    X_all = S_inv_half @ Q_rand
    Xi = X_all[:, :n_i] + 0.04 * rng.standard_normal((n, n_i))
    Xa = X_all[:, n_i:] + 0.04 * rng.standard_normal((n, n_a))

    # Singly-ionic 4-orbital spatial configuration (2, 0, 1, 1) singlet
    occ_vec = np.array([2.0, 0.0, 1.0, 1.0])
    dm1 = np.diag(occ_vec)
    dm2 = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    # Closed-shell p=0: Gamma_{0000} = 2; open-shell singlet (2,3): Gamma_{2233}=1, Gamma_{2332}=+1
    dm2[0, 0, 0, 0] = 2.0
    for r in (2, 3):
        dm2[0, 0, r, r] = dm2[r, r, 0, 0] = 2.0
        dm2[0, r, r, 0] = dm2[r, 0, 0, r] = -1.0
    dm2[2, 2, 3, 3] = dm2[3, 3, 2, 2] = 1.0
    dm2[2, 3, 3, 2] = dm2[3, 2, 2, 3] = 1.0

    J_c = np.array([[dm2[p, p, r, r] for r in range(n_a)] for p in range(n_a)], dtype=float)
    K_c = np.array([[dm2[p, r, r, p] if p != r else 0.0 for r in range(n_a)] for p in range(n_a)], dtype=float)

    e_jk, G_Xi, G_Xa, Ci, Ca = fixed_config_energy_and_grad(ints, Xi, Xa, occ_vec, J_c, K_c)

    # Full 4-index reference energy
    Jm, Km = ints.jk_matrices()
    Dc = Ci @ Ci.T
    Fc = ints.h + 2.0 * (Jm @ Dc.ravel()).reshape(n, n) - (Km @ Dc.ravel()).reshape(n, n)
    e_core = float(np.sum(Dc * (ints.h + Fc)) + ints.vnn)
    eri4 = ao2mo.incore.full(ints.eri, Ca).reshape(n_a, n_a, n_a, n_a)
    e_full = e_core + float(np.sum((Ca.T @ Fc @ Ca) * dm1)) + 0.5 * float(np.sum(eri4 * dm2))
    assert abs(e_jk - e_full) < 1.0e-12

    # Central finite difference directional gradient
    dXi = rng.standard_normal(Xi.shape)
    dXa = rng.standard_normal(Xa.shape)
    eps = 1.0e-6
    ep, *_ = fixed_config_energy_and_grad(ints, Xi + eps * dXi, Xa + eps * dXa, occ_vec, J_c, K_c)
    em, *_ = fixed_config_energy_and_grad(ints, Xi - eps * dXi, Xa - eps * dXa, occ_vec, J_c, K_c)
    fd = (ep - em) / (2.0 * eps)
    an = float(np.sum(G_Xi * dXi) + np.sum(G_Xa * dXa))
    assert abs(an - fd) < 1.0e-6
