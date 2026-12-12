"""Track A (A1 + A2 + A3) CI/Davidson acceleration, OpenMP invariance, and parity tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import phatpsy.mc_pdft as mc_mod
from phatpsy.correlation_remainder import build_block_a_deck, build_sto6g_integrals
from phatpsy.localized_vb import MaskedVB
from phatpsy.mc_pdft import (
    _ActiveCASCIZVectorEngine,
    optimize_mc_pdft_orbitals,
)
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sym_random_h1_eri(norb: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((norb, norb))
    h1 = 0.5 * (a + a.T)
    b = rng.standard_normal((norb, norb, norb, norb))
    eri = 0.25 * (
        b
        + b.transpose(1, 0, 2, 3)
        + b.transpose(0, 1, 3, 2)
        + b.transpose(1, 0, 3, 2)
    )
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))
    return h1, eri


def test_fci_openmp_info_and_thread_invariance() -> None:
    """A3: Compiled Fortran FCI kernel has OpenMP enabled and is thread-count invariant (<= 1e-12)."""
    if mc_mod._FCI_KERNEL is None or not hasattr(mc_mod._FCI_KERNEL, "fci_apply_h_act_sym"):
        pytest.skip("_phatpsy_core.fci_kernel Track A symbols not built")

    omp_enabled, max_threads = mc_mod._FCI_KERNEL.fci_openmp_info()
    assert int(omp_enabled) == 1
    assert int(max_threads) >= 1

    for norb, (na, nb), seed in ((6, (3, 3), 11), (6, (4, 2), 13), (8, (4, 4), 19)):
        eng = _ActiveCASCIZVectorEngine(norb, (na, nb))
        h1, eri = _sym_random_h1_eri(norb, seed)
        h_eff_sym, eri_packed, _ = eng._pack_h_and_eri(h1, eri)
        h_ge, g_ge = eng._last_h_eff_sym_ge, eng._last_eri_sym_ge
        rng = np.random.default_rng(seed + 100)
        vec = rng.standard_normal(eng.n_dets)
        vec /= np.linalg.norm(vec)

        sig_py = eng._sigma(vec, h_eff_sym, eri_packed)
        sig_1 = eng._sigma_fortran_sym(vec, h_ge, g_ge, n_threads=1)
        sig_2 = eng._sigma_fortran_sym(vec, h_ge, g_ge, n_threads=2)
        sig_4 = eng._sigma_fortran_sym(vec, h_ge, g_ge, n_threads=4)
        assert float(np.max(np.abs(sig_1 - sig_py))) <= 1.0e-12
        assert float(np.max(np.abs(sig_2 - sig_1))) <= 1.0e-12
        assert float(np.max(np.abs(sig_4 - sig_1))) <= 1.0e-12

        d_1 = eng._apply_esym_all(vec, n_threads=1)
        d_4 = eng._apply_esym_all(vec, n_threads=4)
        assert float(np.max(np.abs(d_4 - d_1))) <= 1.0e-12


def test_a1_sym_kernel_persistent_workspace_and_edge_sectors() -> None:
    """A1: p >= q symmetric kernel matches _sigma (<= 1e-12), tolerates dirty workspace, and matches RDMs."""
    if mc_mod._FCI_KERNEL is None or not hasattr(mc_mod._FCI_KERNEL, "fci_apply_h_act_sym"):
        pytest.skip("_phatpsy_core.fci_kernel Track A symbols not built")

    for norb, (na, nb), seed in ((4, (2, 2), 3), (4, (4, 0), 5), (4, (3, 1), 7), (6, (3, 3), 9)):
        eng = _ActiveCASCIZVectorEngine(norb, (na, nb))
        if eng.n_dets <= 1:
            continue
        h1, eri = _sym_random_h1_eri(norb, seed)
        h_eff_sym, eri_packed, _ = eng._pack_h_and_eri(h1, eri)
        h_ge, g_ge = eng._last_h_eff_sym_ge, eng._last_eri_sym_ge
        rng = np.random.default_rng(seed + 50)
        vec = rng.standard_normal(eng.n_dets)
        vec /= np.linalg.norm(vec)

        sig_py = eng._sigma(vec, h_eff_sym, eri_packed)
        sig_f1 = eng._sigma_fortran_sym(vec, h_ge, g_ge, n_threads=1)
        wd, wt = eng._ensure_sym_workspaces()
        wd[:] = 1.0e99
        wt[:] = -1.0e99
        sig_f2 = eng._sigma_fortran_sym(vec, h_ge, g_ge, n_threads=1)
        assert float(np.max(np.abs(sig_f1 - sig_py))) <= 1.0e-12
        assert float(np.max(np.abs(sig_f2 - sig_f1))) == 0.0

    # RDM + transition RDM parity against pure-Python CSR
    eng = _ActiveCASCIZVectorEngine(6, (3, 3))
    rng = np.random.default_rng(29)
    c = rng.standard_normal(eng.n_dets); c /= np.linalg.norm(c)
    z = rng.standard_normal(eng.n_dets); z -= np.dot(c, z) * c
    dm1_f, dm2_f = eng.make_rdm12(c)
    tdm1_f, tdm2_f = eng.make_transition_rdm12_sym(c, z)
    saved_fk = mc_mod._FCI_KERNEL
    try:
        mc_mod._FCI_KERNEL = None
        dm1_p, dm2_p = eng.make_rdm12(c)
        tdm1_p, tdm2_p = eng.make_transition_rdm12_sym(c, z)
    finally:
        mc_mod._FCI_KERNEL = saved_fk
    assert float(np.max(np.abs(dm1_f - dm1_p))) <= 1.0e-12
    assert float(np.max(np.abs(dm2_f - dm2_p))) <= 1.0e-12
    assert float(np.max(np.abs(tdm1_f - tdm1_p))) <= 1.0e-12
    assert float(np.max(np.abs(tdm2_f - tdm2_p))) <= 1.0e-12


def test_a2_ritz_recycling_and_z_vector_acceleration() -> None:
    """A2: k=6 Ritz recycling and Rayleigh z_init + low_H_evecs cut sigma calls with <=1e-10 parity."""
    eng = _ActiveCASCIZVectorEngine(6, (3, 3))
    h1, eri = _sym_random_h1_eri(6, 37)
    ritz_box: dict[str, np.ndarray] = {}
    s_cold: list[int] = []
    e0, c0, le0, lv0, lr0 = eng.solve_ground_state(
        h1, eri, tol=1.0e-11, return_low_space=True, n_ritz_recycle=6, ritz_out=ritz_box, n_sigma_out=s_cold
    )
    assert ritz_box["ritz_evecs"].shape == (eng.n_dets, 6)
    assert ritz_box["ritz_H_evecs"].shape == (eng.n_dets, 6)

    dh1, deri = _sym_random_h1_eri(6, 38)
    h1_next = h1 + 2.0e-3 * dh1
    eri_next = eri + 2.0e-3 * deri
    s_ref: list[int] = []
    e_ref, c_ref, le_ref, lv_ref, lr_ref = eng.solve_ground_state(
        h1_next, eri_next, tol=1.0e-12, return_low_space=True, n_sigma_out=s_ref
    )
    ritz_next: dict[str, np.ndarray] = {}
    s_warm: list[int] = []
    e_warm, c_warm, le_warm, lv_warm, lr_warm = eng.solve_ground_state(
        h1_next,
        eri_next,
        c0_guess=ritz_box["ritz_evecs"],
        tol=1.0e-12,
        return_low_space=True,
        n_ritz_recycle=6,
        ritz_out=ritz_next,
        n_sigma_out=s_warm,
    )
    assert abs(e_warm - e_ref) <= 1.0e-12
    assert abs(1.0 - abs(float(np.dot(c_warm, c_ref)))) <= 1.0e-12
    assert s_warm[0] < s_ref[0]

    h1p, erip = _sym_random_h1_eri(6, 41)
    sz_cold: list[int] = []
    z_cold, r_cold = eng.solve_z_vector(
        h1, eri, e0, c0, h1p, erip, tol=1.0e-12, low_evals=le0, low_evecs=lv0, low_res=lr0,
        low_H_evecs=ritz_box["ritz_H_evecs"][:, :lv0.shape[1]], n_sigma_out=sz_cold,
    )
    sz_warm_ref: list[int] = []
    z_next_cold, r_nc = eng.solve_z_vector(
        h1_next, eri_next, e_warm, c_warm, h1p, erip, tol=1.0e-12,
        low_evals=le_warm, low_evecs=lv_warm, low_res=lr_warm, n_sigma_out=sz_warm_ref,
    )
    sz_warm_opt: list[int] = []
    z_next_warm, r_nw = eng.solve_z_vector(
        h1_next, eri_next, e_warm, c_warm, h1p, erip, tol=1.0e-12,
        low_evals=le_warm, low_evecs=lv_warm, low_res=lr_warm,
        low_H_evecs=ritz_next["ritz_H_evecs"][:, :lv_warm.shape[1]],
        z_init=z_cold, n_sigma_out=sz_warm_opt,
    )
    assert r_cold <= 5.0e-11 and r_nc <= 5.0e-11 and r_nw <= 5.0e-11
    assert float(np.linalg.norm(z_next_warm - z_next_cold)) <= 1.0e-9
    assert sz_warm_opt[0] < sz_warm_ref[0]


def test_a2_adaptive_ci_tol_converged_parity() -> None:
    """A2: adaptive_ci_tol=True matches fixed tight ci_tol=1e-12, z_tol=1e-12 on converged LiH DZ."""
    from phatpsy.correlation_remainder import _build_general_vb_setup

    deck = build_block_a_deck("LiH", "DZ", 3.015)
    deck.ensure_atom_ids()
    atoms = list(deck.geometry)
    ints = build_sto6g_integrals(atoms, "DZ")
    roles, masks, nelec_act, x0 = _build_general_vb_setup(
        atoms, ints, "bond_local", "all_electron", 0, 0,
        vb_orbital_specs=deck.control.vb_orbital_specs, sto_ng_primitives=6,
    )
    model = MaskedVB(ints, roles, masks, nelec_act)
    vb_res = model.optimize(model.pack(x0), maxiter=250, gtol=1.0e-7)

    oo_tight = optimize_mc_pdft_orbitals(
        model, vb_res.x, functional="ftpbe", grid_level=4,
        ci_tol=1.0e-12, z_tol=1.0e-12, adaptive_ci_tol=False, n_ritz_recycle=6,
    )
    oo_adapt = optimize_mc_pdft_orbitals(
        model, vb_res.x, functional="ftpbe", grid_level=4,
        adaptive_ci_tol=True, n_ritz_recycle=6,
    )
    assert oo_tight.converged and oo_adapt.converged
    assert abs(oo_adapt.e_pdft_final_ha - oo_tight.e_pdft_final_ha) <= 1.0e-10
    assert abs(oo_adapt.e_vb_final_ha - oo_tight.e_vb_final_ha) <= 1.0e-10
    assert float(np.max(np.abs(oo_adapt.x_opt - oo_tight.x_opt))) <= 1.0e-6


def test_pyscf_casci_oracle_parity_and_zero_pyscf_ast_guard() -> None:
    """PySCF FCI oracle parity (<= 1e-11 Ha) for symmetric Fortran kernel + zero-PySCF AST guard."""
    from pyscf import fci

    for rel in ("phatpsy/mc_pdft.py", "phatpsy/masked_trust_region.py", "phatpsy/pair_domain_pt2.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pyscf")
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("pyscf")

    eng = _ActiveCASCIZVectorEngine(6, (3, 3))
    h1, eri = _sym_random_h1_eri(6, 53)
    e_phat, _ = eng.solve_ground_state(h1, eri, tol=1.0e-12, use_fortran_kernel=True, n_threads=1)
    e_pyscf, _ = fci.direct_spin1.kernel(h1, eri, 6, (3, 3), tol=1.0e-13)
    assert abs(e_phat - float(e_pyscf)) <= 1.0e-11


def test_fci_n_threads_schema_yaml_cli_rest_parity(tmp_path: Path) -> None:
    """A3: ControlConfig, YAML round-trip, CLI, and REST API parity for fci_n_threads."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app
    from phatpsy.cli import main as cli_main

    ctrl_def = ControlConfig()
    assert ctrl_def.fci_n_threads == 1
    assert "fci_n_threads" not in ctrl_def.to_dict()

    with pytest.raises(ValueError, match="fci_n_threads"):
        ControlConfig(fci_n_threads=0)
    with pytest.raises(ValueError, match="fci_n_threads"):
        ControlConfig(fci_n_threads=True)

    h2 = CalculationDeck(
        title="H2 fci_n_threads parity",
        basis="DZ",
        geometry=[
            AtomConfig(element="H", id="H1", xyz=[0.0, 0.0, -0.7005], spin="up"),
            AtomConfig(element="H", id="H2", xyz=[0.0, 0.0, 0.7005], spin="down"),
        ],
        control=ControlConfig(
            method="masked_vb",
            integral_backend="sto_ng",
            core_embedding="all_electron",
            mc_pdft_functional="ftpbe",
            mc_pdft_grid_level=3,
            mc_pdft_optimize_orbitals=True,
            fci_n_threads=2,
        ),
    )
    yaml_str = h2.to_yaml()
    assert "fci_n_threads: 2" in yaml_str
    rt = CalculationDeck.from_yaml(yaml_str)
    assert rt.control.fci_n_threads == 2

    in_yaml = tmp_path / "h2_thr.yaml"
    out_cli = tmp_path / "h2_thr.json"
    h2.control.fci_n_threads = 1
    in_yaml.write_text(h2.to_yaml(), encoding="utf-8")
    h2.control.fci_n_threads = 2
    assert cli_main([
        "vb", str(in_yaml), "--mc-pdft", "ftpbe", "--mc-pdft-optimize-orbitals", "--fci-n-threads", "2", "-o", str(out_cli)
    ]) == 0
    sg_cli = json.loads(out_cli.read_text(encoding="utf-8"))["mc_pdft"]["orbital_optimization"]["safeguards"]
    assert sg_cli["fci_n_threads"] == 2

    app = create_app(data_dir=tmp_path / "api_data")
    with TestClient(app) as client:
        resp = client.post("/api/v1/vb", json={
            "deck": h2.to_yaml(),
            "input_format": "yaml",
            "fci_n_threads": 2,
        })
        assert resp.status_code in (200, 202)
        job_id = resp.json()["job_id"]
        res = None
        for _ in range(120):
            jr = client.get(f"/api/v1/jobs/{job_id}").json()
            if jr.get("status") in ("done", "completed"):
                res = jr.get("result") or client.get(f"/api/v1/jobs/{job_id}/result").json()
                break
        assert res is not None
        mc = res.get("mc_pdft") or res.get("result", {}).get("mc_pdft")
        assert mc["orbital_optimization"]["safeguards"]["fci_n_threads"] == 2


def test_two_level_ritz_pcg_with_unconverged_excited_ritz() -> None:
    """2-level Ritz-preconditioned Z-vector PCG reaches exact z_dense even with unconverged Ritz vectors."""
    eng = _ActiveCASCIZVectorEngine(6, (3, 3))
    assert eng.n_dets == 400
    rng = np.random.default_rng(79)
    M = rng.normal(0.0, 0.015, (6, 6))
    h1 = 0.5 * (M + M.T) + np.diag([-2.0, -2.0, -0.5, -0.5 + 1.2e-4, 0.6, 1.2])
    V = rng.normal(0.0, 0.0008, (6, 6, 6, 6))
    eri = 0.25 * (V + V.transpose(1, 0, 2, 3) + V.transpose(0, 1, 3, 2) + V.transpose(1, 0, 3, 2))
    eri = 0.5 * (eri + eri.transpose(2, 3, 0, 1))

    ritz_box: dict[str, np.ndarray] = {}
    e0, c0 = eng.solve_ground_state(
        h1, eri, tol=1.0e-11, return_low_space=False, n_ritz_recycle=6, ritz_out=ritz_box
    )
    assert float(np.max(ritz_box["ritz_res"][1:])) > 1.0e-2

    # Exact dense H_400 reference
    h_eff_c, eri_c, _ = eng._pack_h_and_eri(h1, eri)
    H_dense = np.empty((eng.n_dets, eng.n_dets), dtype=np.float64)
    eye = np.eye(eng.n_dets, dtype=np.float64)
    for col in range(eng.n_dets):
        H_dense[:, col] = eng._sigma(eye[col], h_eff_c, eri_c)
    H_dense = 0.5 * (H_dense + H_dense.T)
    ev_ref, ec_ref = np.linalg.eigh(H_dense)
    if float(np.dot(c0, ec_ref[:, 0])) < 0.0:
        c0 = -c0
        ritz_box["ritz_evecs"][:, 0] = -ritz_box["ritz_evecs"][:, 0]
        ritz_box["ritz_H_evecs"][:, 0] = -ritz_box["ritz_H_evecs"][:, 0]

    h1_p, eri_p = _sym_random_h1_eri(6, 80)
    z_2lvl, z_res = eng.solve_z_vector(
        h1,
        eri,
        e0,
        c0,
        h1_p,
        eri_p,
        tol=1.0e-11,
        low_evals=ritz_box["ritz_evals"],
        low_evecs=ritz_box["ritz_evecs"],
        low_res=ritz_box["ritz_res"],
        low_H_evecs=ritz_box["ritz_H_evecs"],
    )
    assert z_res < 1.0e-10

    h_eff_p, eri_p_pk, _ = eng._pack_h_and_eri(h1_p, eri_p)
    g_ci = 2.0 * eng._sigma(c0, h_eff_p, eri_p_pk)
    rhs = -(g_ci - float(np.dot(c0, g_ci)) * c0)
    z_dense = np.zeros_like(c0)
    for k in range(1, eng.n_dets):
        vk = ec_ref[:, k]
        z_dense += (float(np.dot(vk, rhs)) / float(ev_ref[k] - ev_ref[0])) * vk
    assert float(np.linalg.norm(z_2lvl - z_dense)) < 1.0e-9
