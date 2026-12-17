"""Stage 3c Unit and Gate Tests: Iterative Masked Orbital Feedback (OO-PT2).

Covers:
  1. Zero-PySCF AST guard on ``phatpsy/masked_trust_region.py`` and
     ``phatpsy/pair_domain_pt2_grad.py`` (in addition to ``phatpsy/pair_domain_pt2.py``).
  2. Analytic vs central-FD gradient parity (<= 1.0e-7 Ha) on H2 DZP and LiH DZ,
     plus Fortran ``fci_kernel`` vs pure-NumPy exact parity.
  3. Stage 3c YAML round-trip, defaults-off bit-identity (``pt2_orbital_feedback=False``
     matches Stage 3b; ``pt2_method=None`` matches baseline MaskedVB), C1 enforcement
     (ValueError + HTTP 400 ``C1_COMBINATION_CONFLICT``), and CLI/REST parity.
  4. Stage 3c validation dataset gates (``data/diagnostics/pair_domain_pt2_stage3c_validation.json``):
     analytic gradient <= 1e-7 Ha, Block (a) null, Block (b) smooth-PES + drift metrics,
     Block (c) nonpolar size consistency + dispersion, Block (d) slab nulls + §4.2
     proof-of-fix on ``NO_mol_tilted_S3``, Block (e) drift metrics, and frozen datasets untouched.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.pair_domain_pt2 import _ActiveSpaceEngine, _FCI_KERNEL
from phatpsy.pair_domain_pt2_grad import (
    evaluate_pair_domain_pt2_and_grad,
    optimize_pair_domain_pt2_orbitals,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import _build_general_vb_setup, run_localized_vb
from phatpsy.correlation_remainder import build_sto6g_integrals

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE3C_JSON = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3c_validation.json"
LOCKED_REMAINDER_JSON = REPO_ROOT / "data" / "diagnostics" / "correlation_remainder.json"
LOCKED_BOVB_JSON = REPO_ROOT / "data" / "diagnostics" / "bovb_breathing_leg.json"
LOCKED_STAGE3B_JSON = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_validation.json"


def test_zero_pyscf_in_stage3c_production_modules():
    """AST guard: zero PySCF imports in masked_trust_region.py and pair_domain_pt2_grad.py."""
    for rel in ("phatpsy/masked_trust_region.py", "phatpsy/pair_domain_pt2_grad.py", "phatpsy/pair_domain_pt2.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyscf"), f"Forbidden pyscf import in {rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("pyscf"), f"Forbidden pyscf import in {rel}: {mod}"


def test_analytic_gradient_and_fortran_fci_kernel_parity():
    """Verify exact reverse-mode analytic OO-PT2 gradient <= 1e-7 Ha vs central FD and Fortran kernel parity."""
    # 1. Fortran fci_kernel vs pure-NumPy parity on CAS(4,4)
    rng = np.random.default_rng(7)
    h1 = rng.standard_normal((4, 4)); h1 = 0.5 * (h1 + h1.T)
    eri = rng.standard_normal((4, 4, 4, 4))
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))
    eng = _ActiveSpaceEngine(4, (2, 2), h1, eri)
    v = rng.standard_normal((eng.sector_size(2), eng.sector_size(2)))
    v /= np.linalg.norm(v)
    out_kern = eng.apply_h_act(v, 2, 2)
    # Compare with explicit pure-NumPy path
    import phatpsy.pair_domain_pt2 as pt2_mod
    saved = pt2_mod._FCI_KERNEL
    try:
        pt2_mod._FCI_KERNEL = None
        out_np = eng.apply_h_act(v, 2, 2)
    finally:
        pt2_mod._FCI_KERNEL = saved
    assert float(np.max(np.abs(out_kern - out_np))) <= 1.0e-12

    # 2. Analytic vs central-FD gradient on LiH DZ (inactive + active + virtual)
    atoms = [
        AtomConfig(element="Li", id="Li1", xyz=[0.0, 0.0, 0.0], spin="up"),
        AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, 3.015], spin="down"),
    ]
    ints = build_sto6g_integrals(atoms, "DZ")
    roles, m_vb, nelec_act, x0 = _build_general_vb_setup(atoms, ints, "bond_local", "all_electron", 0, 0, sto_ng_primitives=6)
    vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
    vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=300, gtol=1.0e-7)
    x_test = vb_r.x + 0.03 * np.linspace(-1.0, 1.0, vb_r.x.size)

    r_an = evaluate_pair_domain_pt2_and_grad(vb_m, x_test, domain_tier="tier_full", domain_mode="fixed_path", need_grad=True)
    ts = r_an["tangent"]
    u0 = vb_m.pack_u(x_test, normalize=True)
    fd_step = 1.0e-5
    dir_map = [(p, k) for p, Q_T in enumerate(ts.Q_T_list) for k in range(Q_T.shape[1])]
    max_err = 0.0
    for idx, (p, k) in enumerate(dir_map):
        q = ts.Q_T_list[p][:, k]
        up = [u.copy() for u in u0]; up[p] = (up[p] + fd_step * q); up[p] /= np.linalg.norm(up[p])
        um = [u.copy() for u in u0]; um[p] = (um[p] - fd_step * q); um[p] /= np.linalg.norm(um[p])
        rp = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(up), domain_tier="tier_full", domain_mode="fixed_path", need_grad=False)
        rm = evaluate_pair_domain_pt2_and_grad(vb_m, vb_m.unpack_u(um), domain_tier="tier_full", domain_mode="fixed_path", need_grad=False)
        fd_tot = (rp["e_tot_ha"] - rm["e_tot_ha"]) / (2.0 * fd_step)
        max_err = max(max_err, abs(r_an["g_tot_xi"][idx] - fd_tot))
    assert max_err <= 1.0e-7, f"Analytic vs FD gradient mismatch: {max_err:.3e} Ha"

    # 3. Entry consistency assertion (§4.2): mismatched e_vb_expected_ha must raise ValueError
    with pytest.raises(ValueError, match="entry assertion failed"):
        optimize_pair_domain_pt2_orbitals(
            vb_m, vb_r.x, e_vb_expected_ha=float(vb_r.fun) + 1.0,
            domain_tier="tier_full", domain_mode="fixed_path",
            trust_config=MaskedTrustRegionConfig(max_iter=1),
        )


def test_stage3c_yaml_roundtrip_defaults_off_c1_and_parity():
    """Verify Stage 3c YAML round-trip, defaults-off bit-identity, C1 enforcement, and REST API."""
    deck_base = CalculationDeck(
        title="H2 DZ Stage 3c parity",
        basis="DZ",
        geometry=[
            AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, -0.7005], spin="up"),
            AtomConfig(element="H", id="H2", xyz=[0.0, 0.0,  0.7005], spin="down"),
        ],
        control=ControlConfig(method="masked_vb", integral_backend="sto_ng", core_embedding="all_electron"),
    )
    assert deck_base.control.pt2_orbital_feedback is False
    assert "pt2_orbital_feedback" not in deck_base.to_yaml()

    # Round-trip with feedback enabled
    deck_fb = CalculationDeck(
        title="H2 DZ OO-PT2",
        basis="DZ",
        geometry=deck_base.geometry,
        control=ControlConfig(
            method="masked_vb", integral_backend="sto_ng", core_embedding="all_electron",
            pt2_method="pair_domain_pt2", pt2_orbital_feedback=True,
            pt2_opt_max_iter=10, pt2_trust_radius=0.08, pt2_denom_min=0.05,
            pt2_max_ref_rise_ha=0.04, pt2_max_orb_rotation_rad=0.45,
        ),
    )
    rt = CalculationDeck.from_yaml(deck_fb.to_yaml())
    assert rt.control.pt2_orbital_feedback is True
    assert rt.control.pt2_opt_max_iter == 10
    assert abs(rt.control.pt2_trust_radius - 0.08) < 1e-12
    assert abs(rt.control.pt2_max_ref_rise_ha - 0.04) < 1e-12
    assert abs(rt.control.pt2_max_orb_rotation_rad - 0.45) < 1e-12

    # C1 enforcement still raises with pt2_orbital_feedback=True
    with pytest.raises(ValueError, match="Combination contract C1"):
        ControlConfig(mc_pdft_functional="tpbe", pt2_method="pair_domain_pt2", pt2_orbital_feedback=True)

    # Defaults-off bit-identity: pt2_orbital_feedback=False matches Stage 3b; pt2_method=None matches bare VB
    s_bare = run_localized_vb(deck_base, quiet=True)
    deck_3b = CalculationDeck.from_yaml(deck_base.to_yaml())
    deck_3b.control.pt2_method = "pair_domain_pt2"
    s_3b = run_localized_vb(deck_3b, quiet=True)
    assert abs(float(s_bare["total_energy"]) - float(s_3b["total_energy"])) <= 1.0e-12
    assert "orbital_feedback" not in s_3b["pair_domain_pt2"]

    # End-to-end OO-PT2 run via run_localized_vb on LiH DZ
    deck_lih = CalculationDeck(
        title="LiH DZ OO-PT2",
        basis="DZ",
        geometry=[
            AtomConfig(element="Li", id="Li1", xyz=[0.0, 0.0, 0.0], spin="up"),
            AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, 3.015], spin="down"),
        ],
        control=ControlConfig(
            method="masked_vb", integral_backend="sto_ng", core_embedding="all_electron",
            pt2_method="pair_domain_pt2", pt2_orbital_feedback=True, pt2_opt_max_iter=5,
        ),
    )
    s_fb = run_localized_vb(deck_lih, quiet=True)
    fb_info = s_fb["pair_domain_pt2"]["orbital_feedback"]
    assert fb_info["drift_metrics"]["mask_leakage"] == 0.0
    assert fb_info["e_tot_ha"] <= fb_info["e_tot_0_ha"] + 1.0e-10

    # REST API C1 conflict check with pt2_orbital_feedback=True
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app

    client = TestClient(create_app())
    resp = client.post("/api/v1/vb", json={
        "deck": deck_base.to_yaml(),
        "input_format": "yaml",
        "mc_pdft_functional": "tpbe",
        "pt2_method": "pair_domain_pt2",
        "pt2_orbital_feedback": True,
    })
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "C1_COMBINATION_CONFLICT"


def test_stage3c_validation_dataset_gates():
    """Verify Stage 3c validation dataset gates and immutability of all frozen datasets."""
    if not STAGE3C_JSON.exists():
        pytest.skip("Stage 3c validation dataset not yet generated")
    data = json.loads(STAGE3C_JSON.read_text(encoding="utf-8"))
    assert data["threads_pinned"] == 1
    assert data["zero_pyscf_production_path"] is True

    # Item 1: Analytic gradient <= 1e-7 Ha on all checked systems
    assert len(data["analytic_gradient_check"]) == 4
    for g in data["analytic_gradient_check"]:
        assert g["max_err_tot_ha"] <= 1.0e-7, f"Grad gate fail: {g}"

    # Item 2: Block (a) 56 entries: null holds
    assert len(data["block_a"]) == 56
    for r in data["block_a"]:
        assert r["drift_metrics"]["mask_leakage"] == 0.0

    # Item 3: Block (b) 10 entries + smooth-PES 5-point scan
    assert len(data["block_b"]) == 10
    sp = data["smooth_pes_eo_ts1"]
    assert len(sp["points"]) == 5
    assert np.isfinite(sp["fixed_path_max_d2_mha"])
    assert np.isfinite(sp["tapered_max_d2_mha"])

    # Item 4: Block (c) long-range nonpolar size consistency & dispersion
    assert len(data["block_c"]) == 28
    for r in data["block_c"]:
        if r["regime"] == "long_range":
            assert abs(r["inter_pair_dispersion_mha"]) <= 0.05
            if r["pair"] in ("He2", "Ne2", "H2...He", "H2...Ne"):
                assert abs(r["e_int_vb_pt2_mha"]) <= 0.05

    # Item 5: Block (d) 7 slabs + §4.2 proof-of-fix on NO_mol_tilted_S3
    assert len(data["block_d"]) == 7
    for r in data["block_d"]:
        if r["slab_system"] in ("Ni_bulk", "Ni_slab"):
            assert r["delta_e_oo_pt2_loc_mha"] <= 1.0e-4
    pof = data["slab_proof_of_fix"]
    assert pof["entry_energy_diff_ha"] <= 1.0e-10
    assert pof["n_horiz_dirs"] >= 80
    assert pof["min_denom_0_ha"] >= 0.30
    assert pof["max_amp_0"] <= 0.15
    assert pof["grad_pt2_0_norm_l2"] < 10.0
    assert pof["first_step_accepted"] is True
    assert pof["delta_e_1step_mha"] < 0.0

    # Item 6: Block (e) 4 entries with zero mask leakage
    assert len(data["block_e"]) == 4
    for r in data["block_e"]:
        assert r["drift_metrics"]["mask_leakage"] == 0.0

    # Frozen datasets untouched
    assert len(json.loads(LOCKED_REMAINDER_JSON.read_text(encoding="utf-8"))["entries"]) == 207
    assert len(json.loads(LOCKED_BOVB_JSON.read_text(encoding="utf-8"))["entries"]) == 18
    assert len(json.loads(LOCKED_STAGE3B_JSON.read_text(encoding="utf-8"))["block_a"]) == 56


def test_pt2_spectral_block_fock_preconditioner_is_gauge_invariant():
    """OO-PT2 spectral block-Fock preconditioner is invariant under arbitrary Q_T -> Q_T R rotations."""
    from dataclasses import replace

    atoms = [
        AtomConfig(element="Li", id="Li1", xyz=[0.0, 0.0, 0.0], spin="up"),
        AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, 3.015], spin="down"),
    ]
    ints = build_sto6g_integrals(atoms, "DZ")
    roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
        atoms, ints, "bond_local", "all_electron", 0, 0, sto_ng_primitives=6,
    )
    vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
    x_test = vb_m.pack(x0)

    r0 = evaluate_pair_domain_pt2_and_grad(
        vb_m, x_test, domain_tier="tier_full", domain_mode="fixed_path", need_grad=True,
    )
    assert "diag_hess" not in r0
    assert "diag_hess_blocks" in r0 and len(r0["diag_hess_blocks"]) > 0

    # Rotate every non-empty Q_T block by an independent random orthogonal matrix R_p
    rng = np.random.default_rng(20261217)
    orig_hts = vb_m.horizontal_tangent_space

    def _rot_hts(x_vec: np.ndarray, **kwargs):
        ts = orig_hts(x_vec, **kwargs)
        rot_q = []
        for Q_T in ts.Q_T_list:
            dp = Q_T.shape[1]
            if dp > 0:
                R_p, _ = np.linalg.qr(rng.standard_normal((dp, dp)))
                rot_q.append(Q_T @ R_p)
            else:
                rot_q.append(Q_T)
        return replace(ts, Q_T_list=rot_q)

    vb_m.horizontal_tangent_space = _rot_hts  # type: ignore[method-assign]
    try:
        r1 = evaluate_pair_domain_pt2_and_grad(
            vb_m, x_test, domain_tier="tier_full", domain_mode="fixed_path", need_grad=True,
        )
    finally:
        vb_m.horizontal_tangent_space = orig_hts  # type: ignore[method-assign]

    floor = 0.05

    def _ambient_precond_steps(res: dict) -> list[np.ndarray]:
        ts = res["tangent"]
        g_xi = res["g_xi"]
        blocks = iter(res["diag_hess_blocks"])
        steps = []
        for p, Q_T in enumerate(ts.Q_T_list):
            dp = Q_T.shape[1]
            if dp == 0:
                continue
            ev, vc = next(blocks)
            i0, i1 = int(ts.xi_off[p]), int(ts.xi_off[p + 1])
            dh_eff = np.maximum(np.abs(ev), floor)
            p_xi = -(vc @ ((vc.T @ g_xi[i0:i1]) / dh_eff))
            steps.append(Q_T @ p_xi)
        return steps

    steps0 = _ambient_precond_steps(r0)
    steps1 = _ambient_precond_steps(r1)
    assert len(steps0) == len(steps1) and len(steps0) > 0
    for s0, s1 in zip(steps0, steps1):
        assert float(np.max(np.abs(s0 - s1))) < 1.0e-12
