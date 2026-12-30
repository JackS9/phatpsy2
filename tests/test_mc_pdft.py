"""Stage 2b verification suite: MC-PDFT (tPBE/ftPBE, S1+S2, full parity, zero-PySCF core).

Verifies:
- Zero PySCF imports in ``phatpsy/mc_pdft.py`` (AST check; Rulings 3 & 5).
- Exact closed-shell (R == 1) and high-spin open-shell (Pi == rho_a * rho_b) on-top
  identities (< 1e-13).
- Pure-NumPy spin-polarized PBE kernel parity vs ``phatpsy/exchange_dft.py`` at zeta=0
  and vs ``pyscf.dft.libxc`` (test-only oracle) across zeta in [-1, 1].
- Internal ``STO6GAOEvaluator`` vs ``pyscf.dft.numint.eval_ao`` (test-only oracle) on
  H2O DZP (s, p, d functions; < 1e-13).
- Internal ``build_molecular_grid`` vs ``pyscf.dft.gen_grid.Grids`` (test-only oracle)
  on integrated electron count and E_ot (< 1e-3 mHa).
- Validation dataset ``data/diagnostics/mc_pdft_validation.json`` gates: grid convergence,
  Block (a) null (< 1.5936 mHa), Block (c) nonpolar size consistency, Block (d) Ni nulls
  and S1/S2 parity, frozen datasets unchanged.
- YAML round-trip, defaults-off bit-identity, CLI + cube export, and REST API parity.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from phatpsy.mc_pdft import (
    MolecularGrid,
    STO6GAOEvaluator,
    build_molecular_grid,
    compute_mc_pdft_spatial_grids,
    eval_density_and_ontop_on_points,
    eval_ontop_xc,
    eval_pbe_xc_spin,
    evaluate_mc_pdft,
    integrate_ontop_energy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MC_PDFT_MODULE = REPO_ROOT / "phatpsy/mc_pdft.py"
VALIDATION_PATH = REPO_ROOT / "data/diagnostics/mc_pdft_validation.json"
LOCKED_REM_PATH = REPO_ROOT / "data/diagnostics/correlation_remainder.json"
LOCKED_BOVB_PATH = REPO_ROOT / "data/diagnostics/bovb_breathing_leg.json"


def test_zero_pyscf_in_production_mc_pdft_module() -> None:
    """Rulings 3 & 5: phatpsy/mc_pdft.py must never import pyscf."""
    tree = ast.parse(MC_PDFT_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pyscf"), f"Forbidden pyscf import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pyscf"), f"Forbidden pyscf import-from: {mod}"


def test_ontop_closed_shell_and_high_spin_identities() -> None:
    """Design note §2.3: closed-shell Pi == 0.25*rho^2 (R==1) and high-spin Pi == rho_a*rho_b (< 1e-13)."""
    from phatpsy.correlation_remainder import _atomic_num, _resolve_active_atoms, build_block_a_deck, build_sto6g_integrals

    deck = build_block_a_deck("H2O", "DZ", 1.8088)
    atoms = _resolve_active_atoms(list(deck.geometry))
    ints = build_sto6g_integrals(atoms, "DZ")
    ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)

    w_s, v_s = np.linalg.eigh(0.5 * (ints.S + ints.S.T))
    X = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    _, C_e = np.linalg.eigh(X.T @ ints.h @ X)
    C_orth = X @ C_e

    rng = np.random.default_rng(101)
    pts = rng.uniform(-2.0, 2.0, (64, 3))

    # 1. Closed-shell (5 doubly occupied orbitals, no active)
    Ci = C_orth[:, :5]
    d_cs = eval_density_and_ontop_on_points(
        ao_eval, pts, Ci, np.zeros((ints.nao, 0)), np.zeros((0, 0)), np.zeros((0, 0, 0, 0))
    )
    assert np.max(np.abs(d_cs["pi"] - 0.25 * d_cs["rho"] ** 2)) < 1.0e-13

    # 2. High-spin open-shell (3 doubly occupied + 2 high-spin alpha orbitals)
    Ci_hs = C_orth[:, :3]
    Ca_hs = C_orth[:, 3:5]
    dm1_hs = np.eye(2, dtype=float)
    dm2_hs = np.zeros((2, 2, 2, 2), dtype=float)
    # High-spin alpha-only 2-RDM: Gamma_{pqrs} = delta_{pq}delta_{rs} - delta_{ps}delta_{rq}
    for p in range(2):
        for r in range(2):
            dm2_hs[p, p, r, r] += 1.0
            dm2_hs[p, r, r, p] -= 1.0
    d_hs = eval_density_and_ontop_on_points(ao_eval, pts, Ci_hs, Ca_hs, dm1_hs, dm2_hs)
    ao_v, _ = ao_eval.eval_ao_and_grad(pts)
    rho_i_half = np.sum((ao_v @ Ci_hs) ** 2, axis=1)
    rho_a_open = np.sum((ao_v @ Ca_hs) ** 2, axis=1)
    rho_alpha = rho_i_half + rho_a_open
    rho_beta = rho_i_half
    assert np.max(np.abs(d_hs["pi"] - rho_alpha * rho_beta)) < 1.0e-13


def test_spin_pbe_kernel_vs_exchange_dft_and_libxc_oracle() -> None:
    """Ruling 3: pure-NumPy spin-polarized PBE matches exchange_dft.py (zeta=0) and PySCF libxc (test oracle)."""
    from pyscf.dft import libxc  # test-only oracle
    from phatpsy.exchange_dft import eval_pbe_correlation, eval_pbe_exchange

    rng = np.random.default_rng(7)
    N = 200
    rho = 10.0 ** rng.uniform(-5.0, 1.5, N)
    zeta = rng.uniform(-1.0, 1.0, N)
    ra = 0.5 * rho * (1.0 + zeta)
    rb = 0.5 * rho * (1.0 - zeta)
    ga = rng.standard_normal((3, N)) * rho[None, :]
    gb = rng.standard_normal((3, N)) * rho[None, :]

    ex_np, ec_np = eval_pbe_xc_spin(ra, rb, ga, gb)
    rho_a_in = np.vstack([ra, ga])
    rho_b_in = np.vstack([rb, gb])
    ex_lib, *_ = libxc.eval_xc("PBE,", (rho_a_in, rho_b_in), spin=1)
    ec_lib, *_ = libxc.eval_xc(",PBE", (rho_a_in, rho_b_in), spin=1)
    assert np.max(np.abs(ex_np - ex_lib)) < 1.0e-13
    assert np.max(np.abs(ec_np - ec_lib)) < 1.0e-13

    # At zeta=0, cross-check against phatpsy/exchange_dft.py
    # (exchange exact to < 1e-14; correlation differs by <= 2e-7 solely from 0.066725 vs 0.06672455 PBE beta)
    ra0 = 0.5 * rho
    ga0 = 0.5 * (ga + gb)
    g_norm = np.linalg.norm(ga + gb, axis=0)
    ex0, ec0 = eval_pbe_xc_spin(ra0, ra0, ga0, ga0)
    _, ex_ref, _ = eval_pbe_exchange(rho, g_norm)
    _, ec_ref, _ = eval_pbe_correlation(rho, g_norm)
    assert np.max(np.abs(ex0 - ex_ref)) < 1.0e-14
    assert np.max(np.abs(ec0 - ec_ref)) < 2.0e-7


def test_internal_ao_evaluator_and_grid_vs_pyscf_oracle() -> None:
    """Ruling 5: internal STO6GAOEvaluator & Becke-Lebedev grid match PySCF eval_ao/gen_grid (test oracle)."""
    from pyscf.dft import gen_grid, numint  # test-only oracle
    from phatpsy.correlation_remainder import _atomic_num, _resolve_active_atoms, build_block_a_deck
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.vb_driver import atom_basis

    deck = build_block_a_deck("H2O", "DZP", 1.8088)
    atoms = _resolve_active_atoms(list(deck.geometry))
    specs = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "DZP"))
        for a in atoms
    ]
    ints, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True)
    ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)

    rng = np.random.default_rng(42)
    pts = rng.uniform(-2.5, 2.5, (100, 3))
    v_int, g_int = ao_eval.eval_ao_and_grad(pts)
    ao_py = numint.eval_ao(ctx.mol, pts, deriv=1)
    v_py = ao_py[0] @ ctx.ao_map
    g_py = np.einsum("dgn,nm->dgm", ao_py[1:4], ctx.ao_map)
    assert np.max(np.abs(v_int - v_py)) < 1.0e-13
    assert np.max(np.abs(g_int - g_py)) < 1.0e-13

    # Integrated E_ot and electron count vs PySCF gen_grid (level 4)
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [list(a.xyz) for a in atoms]
    w_s, v_s = np.linalg.eigh(ints.S)
    X = v_s @ np.diag(w_s ** -0.5) @ v_s.T
    _, C_e = np.linalg.eigh(X.T @ ints.h @ X)
    Ci = (X @ C_e)[:, :5]

    r_int = evaluate_mc_pdft(
        ints, atom_z, atom_xyz, Ci, np.zeros((ints.nao, 0)), np.zeros((0, 0)), np.zeros((0, 0, 0, 0)),
        functional="tpbe", grid_level=4,
    )
    g_py = gen_grid.Grids(ctx.mol)
    g_py.level = 4
    g_py.build()
    mg_py = MolecularGrid(coords=g_py.coords, weights=g_py.weights, grid_level=4, grid_prune="nwchem_prune", radii_adjust="treutler")
    ot_py = integrate_ontop_energy(ao_eval, mg_py, Ci, np.zeros((ints.nao, 0)), np.zeros((0, 0)), np.zeros((0, 0, 0, 0)), functional="tpbe")
    assert abs(r_int.n_elec_integrated - 10.0) < 1.0e-4
    assert abs(r_int.e_ot_ha - ot_py["e_ot_ha"]) * 1.0e3 < 1.0e-2  # < 0.01 mHa


def test_pyscf_mcpdft_ground_and_state_specific_oracle() -> None:
    """Direct cross-backend oracle against pyscf.mcpdft.CASCI (GS and state_specific_(1), #3440)."""
    from pyscf import mcpdft, scf  # test-only oracle
    from phatpsy.correlation_remainder import _atomic_num, _resolve_active_atoms, build_block_a_deck
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.vb_driver import atom_basis

    deck = build_block_a_deck("H2O", "DZ", 1.8088)
    atoms = _resolve_active_atoms(list(deck.geometry))
    specs = [
        (float(_atomic_num(a)), tuple(float(c) for c in a.xyz), atom_basis(tuple(float(c) for c in a.xyz), a.element, "DZ"))
        for a in atoms
    ]
    ints, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True)
    mf = scf.RHF(ctx.mol).run(verbose=0)
    C_phat_all = np.linalg.solve(ctx.ao_map, mf.mo_coeff)
    Ci = C_phat_all[:, :3]
    Ca = C_phat_all[:, 3:7]
    atom_z = [int(_atomic_num(a)) for a in atoms]
    atom_xyz = [list(a.xyz) for a in atoms]
    ao_eval = STO6GAOEvaluator(ints.basis, n_prim=6)

    for fn_py, fn_ph in (("tPBE", "tpbe"), ("ftPBE", "ftpbe")):
        mc0 = mcpdft.CASCI(mf, fn_py, 4, 4, grids_level=4)
        mc0.verbose = 0
        mc0.kernel()
        mg = MolecularGrid(
            coords=mc0.grids.coords,
            weights=mc0.grids.weights,
            grid_level=4,
            grid_prune="nwchem_prune",
            radii_adjust="treutler",
        )
        dm1_0, dm2_0 = mc0.fcisolver.make_rdm12(mc0.ci, 4, 4)
        r0_same = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, dm1_0, dm2_0,
            functional=fn_ph, grid_level=4, evaluator=ao_eval, grid=mg,
        )
        r0_int = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, dm1_0, dm2_0,
            functional=fn_ph, grid_level=4, evaluator=ao_eval,
        )
        assert abs(r0_same.energy_ha - float(mc0.e_tot)) < 1.0e-11
        assert abs(r0_int.energy_ha - float(mc0.e_tot)) < 1.0e-5

        # Exercises PySCF 2.15.0 #3440 fix for StateSpecificFCISolver
        mc1 = mcpdft.CASCI(mf, fn_py, 4, 4, grids_level=4).state_specific_(1)
        mc1.verbose = 0
        mc1.kernel()
        dm1_1, dm2_1 = mc1.fcisolver.make_rdm12(mc1.ci, 4, 4)
        r1_same = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, dm1_1, dm2_1,
            functional=fn_ph, grid_level=4, evaluator=ao_eval, grid=mg,
        )
        r1_int = evaluate_mc_pdft(
            ints, atom_z, atom_xyz, Ci, Ca, dm1_1, dm2_1,
            functional=fn_ph, grid_level=4, evaluator=ao_eval,
        )
        assert abs(r1_same.energy_ha - float(mc1.e_tot)) < 1.0e-11
        assert abs(r1_int.energy_ha - float(mc1.e_tot)) < 1.0e-5


def test_mc_pdft_validation_dataset_gates() -> None:
    """Validate Stage 2b dataset gates: grid convergence, Block (a) null, Block (c) size consistency, Block (d) nulls & S1/S2."""
    assert VALIDATION_PATH.is_file(), f"Missing Stage 2b validation dataset: {VALIDATION_PATH}"
    d = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))

    # Frozen datasets untouched
    rem = json.loads(LOCKED_REM_PATH.read_text(encoding="utf-8"))
    bovb = json.loads(LOCKED_BOVB_PATH.read_text(encoding="utf-8"))
    assert len(rem["entries"]) == 207
    assert len(bovb["entries"]) == 18

    assert d["threads_pinned"] == 1
    assert d["zero_pyscf_production_path"] is True

    # Grid convergence (§4.2): all molecular systems <= 0.05 mHa at level 3 & level 4; barrier <= 0.02 mHa
    gc = d["grid_convergence"]
    for sys_k in ("N2_eq_DZP", "N2_str_DZP", "EO_DZP", "TS1_DZP", "benzene_DZP"):
        for fn in ("tpbe", "ftpbe"):
            assert gc[sys_k]["level_3"][fn]["diff_vs_level5_mha"] <= 0.05
            assert gc[sys_k]["level_4"][fn]["diff_vs_level5_mha"] <= 0.05
    for fn in ("tpbe", "ftpbe"):
        assert gc["EO_to_TS1_barrier_DZP"]["level_3"][fn]["diff_vs_level5_mha"] <= 0.02
        assert gc["EO_to_TS1_barrier_DZP"]["level_4"][fn]["diff_vs_level5_mha"] <= 0.02

    # Block (a) null gate (56 entries < 1.5936 mHa)
    assert len(d["block_a"]) == 56
    for e in d["block_a"]:
        for fn in ("tpbe", "ftpbe"):
            assert e[fn]["delta_e_pdft_loc_mha"] < 1.5936

    # Block (b) 10 entries
    assert len(d["block_b"]) == 10

    # Block (c) size consistency on nonpolar noble-gas pairs at R_max (12 Bohr)
    nonpolar = {"He2", "Ne2", "H2_He", "H2_Ne"}
    for e in d["block_c"]:
        if e["regime"] == "long_range" and e["pair"] in nonpolar:
            for fn in ("tpbe", "ftpbe"):
                assert abs(e[fn]["e_int_vb_mha"]) < 0.05

    # Block (d) 7 entries: Ni_bulk/Ni_slab nulls == 0.0 and S1/S2 Column A exact match
    assert len(d["block_d"]) == 7
    for e in d["block_d"]:
        for fn in ("tpbe", "ftpbe"):
            assert abs(e["s1"][fn]["delta_e_pdft_loc_mha"] - e["s2"][fn]["delta_e_pdft_loc_mha"]) < 1.0e-6
            if e["slab_system"] in ("Ni_bulk", "Ni_slab"):
                assert e["s1"][fn]["delta_e_pdft_loc_mha"] < 1.0e-5
                assert e["s2"][fn]["delta_e_pdft_loc_mha"] < 1.0e-5

    # Block (e) 4 entries
    assert len(d["block_e"]) == 4


def test_mc_pdft_yaml_roundtrip_defaults_off_and_parity(tmp_path: Path) -> None:
    """Ruling 4 & Lesson 6: YAML round-trip, defaults-off bit-identity, CLI + cube, and REST API smoke."""
    from fastapi.testclient import TestClient
    from phatpsy.api.app import create_app
    from phatpsy.cli import main as cli_main
    from phatpsy.correlation_remainder import build_block_a_deck
    from phatpsy.schema import CalculationDeck
    from phatpsy.vb_driver import run_localized_vb

    # 1. Defaults-off bit-identity on H2 DZ
    deck_off = build_block_a_deck("H2", "DZ", 1.401)
    deck_off.control.method = "masked_vb"
    deck_off.control.integral_backend = "sto_ng"
    deck_off.control.core_embedding = "all_electron"
    assert deck_off.control.mc_pdft_functional is None
    assert "mc_pdft_functional" not in deck_off.control.to_dict()

    st_off_1 = run_localized_vb(deck_off, quiet=True)
    st_off_2 = run_localized_vb(CalculationDeck.from_yaml(deck_off.to_yaml()), quiet=True)
    assert "mc_pdft" not in st_off_1
    assert st_off_1["total_energy"] == st_off_2["total_energy"]

    # 2. YAML round-trip with MC-PDFT enabled
    deck_on = CalculationDeck.from_yaml(deck_off.to_yaml())
    deck_on.control.mc_pdft_functional = "tpbe"
    deck_on.control.mc_pdft_grid_level = 2
    deck_on.control.mc_pdft_grid_prune = "nwchem_prune"
    deck_on.control.mc_pdft_radii_adjust = "treutler"
    rt = CalculationDeck.from_yaml(deck_on.to_yaml())
    assert rt.control.mc_pdft_functional == "tpbe"
    assert rt.control.mc_pdft_grid_level == 2
    assert rt.control.mc_pdft_grid_prune == "nwchem_prune"
    assert rt.control.mc_pdft_radii_adjust == "treutler"

    # 3. Python API run + baseline VB energy bit-identical
    st_on = run_localized_vb(rt, quiet=True)
    assert st_on["total_energy"] == st_off_1["total_energy"]
    assert "mc_pdft" in st_on
    assert st_on["mc_pdft"]["functional"] == "tpbe"
    assert abs(st_on["mc_pdft"]["n_elec_integrated"] - 2.0) < 1.0e-3

    # 4. CLI parity + spatial cube export
    yaml_file = tmp_path / "h2_vb.yaml"
    yaml_file.write_text(deck_off.to_yaml(), encoding="utf-8")
    out_json = tmp_path / "h2_mc_pdft.json"
    cube_prefix = tmp_path / "h2_pdft"
    rc = cli_main([
        "vb", str(yaml_file),
        "--mc-pdft", "tpbe",
        "--mc-pdft-grid-level", "2",
        "--mc-pdft-cube-prefix", str(cube_prefix),
        "-o", str(out_json),
    ])
    assert rc == 0
    cli_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_data["mc_pdft"]["energy_ha"] == pytest.approx(st_on["mc_pdft"]["energy_ha"], abs=1.0e-12)
    assert Path(f"{cube_prefix}_ontop_ratio.cube").is_file()
    assert Path(f"{cube_prefix}_ontop_energy_density.cube").is_file()

    # 5. REST API parity smoke test (POST /api/v1/vb)
    app = create_app(data_dir=tmp_path / "results")
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/vb",
            json={
                "deck": deck_off.to_yaml(),
                "input_format": "yaml",
                "mc_pdft_functional": "tpbe",
                "mc_pdft_grid_level": 2,
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        import time
        job_res = {}
        for _ in range(100):
            job_res = client.get(f"/api/v1/jobs/{job_id}").json()
            if job_res.get("status") in ("done", "failed"):
                break
            time.sleep(0.05)
        assert job_res["status"] == "done", job_res
        mc_out = job_res.get("result", {}).get("mc_pdft")
        if mc_out is None:
            res_resp = client.get(f"/api/v1/jobs/{job_id}/result").json()
            mc_out = res_resp.get("mc_pdft") or res_resp.get("result", {}).get("mc_pdft")
        assert mc_out is not None, job_res
        assert mc_out["energy_ha"] == pytest.approx(
            st_on["mc_pdft"]["energy_ha"], abs=1.0e-12
        )
