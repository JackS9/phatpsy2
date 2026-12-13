"""Stage B-1 tests for Track B out-of-core memmap ERI storage and state.py checkpointing."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from phatpsy.api import create_app
from phatpsy.builder import build_diatomic
from phatpsy.correlation_remainder import _build_general_vb_setup, build_block_a_deck
from phatpsy.embedding import EmbeddedAOIntegrals, embed_from_full_integrals
from phatpsy.eri_storage import (
    DEFAULT_ERI_MEMORY_LIMIT_MB,
    MemmapERIStore,
    VALID_ERI_STORAGE,
    estimate_dense_eri_mb,
    estimate_s4_eri_mb,
    resolve_eri_storage,
)
from phatpsy.localized_vb import MaskedVB, atom_basis
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import (
    build_molecular_grid,
    compute_mc_pdft_orbital_gradient,
    optimize_mc_pdft_orbitals,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import CalculationDeck, ControlConfig
from phatpsy.state import (
    EmbeddedVBCheckpoint,
    load_embedded_vb_checkpoint,
    save_embedded_vb_checkpoint,
)
from phatpsy.vb_driver import _atomic_num, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]


def _specs_for_deck(deck: CalculationDeck):
    atoms = [a for a in deck.geometry if not a.virtual]
    default_b = deck.control.default_basis or "DZ"
    return [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, a.basis or default_b),
        )
        for a in atoms
    ]


def _run_vb_and_pdft_grad_for_deck(
    deck: CalculationDeck,
    *,
    eri_storage: str,
    eri_memory_limit_mb: float = 2048.0,
    scratch_dir: Path | None = None,
    with_oo: bool = False,
    x_fixed: np.ndarray | None = None,
):
    """Helper running MaskedVB + ftPBE grad (+ optional 2-step OO) on memory vs memmap."""
    specs = _specs_for_deck(deck)
    ints, ctx = sto_ng_ao_integrals(
        specs,
        n_prim=6,
        return_pyscf_context=True,
        build_eri=True,
        eri_storage=eri_storage,
        eri_memory_limit_mb=eri_memory_limit_mb,
        scratch_dir=scratch_dir,
    )
    try:
        atoms = [a for a in deck.geometry if not a.virtual]
        roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
            atoms,
            ints,
            str(deck.control.domain_mode or "bond_local"),
            "all_electron",
            int(deck.net_spin or 0),
            0,
            vb_orbital_specs=deck.control.vb_orbital_specs,
            sto_ng_primitives=6,
        )
        model = MaskedVB(ints, roles, masks, nelec_act)
        x0 = model.pack(x0_orbs)
        opt = model.optimize(x0, maxiter=250, gtol=1.0e-8)
        x_eval = np.asarray(x_fixed, dtype=np.float64) if x_fixed is not None else opt.x
        e_vb, gx_vb = model.energy_and_grad(x_eval)

        az = [int(_atomic_num(a)) for a in atoms]
        axyz = [[float(c) for c in a.xyz] for a in atoms]
        grid = build_molecular_grid(az, axyz, grid_level=3, grid_prune="nwchem_prune", radii_adjust="treutler")

        gres = compute_mc_pdft_orbital_gradient(
            model,
            x_eval,
            functional="ftpbe",
            grid=grid,
            atom_z=az,
            atom_xyz=axyz,
            ci_tol=1.0e-12,
            z_tol=1.0e-12,
            fci_n_threads=1,
        )
        e_oo = None
        g_oo = None
        if with_oo:
            cfg = MaskedTrustRegionConfig(
                max_iter=3,
                etol=1.0e-8,
                gtol=1.0e-6,
                ttol=1.0e-6,
                trust_radius=0.10,
                trust_radius_max=0.25,
                max_ref_rise_ha=0.25,
                max_orb_rotation_rad=0.50,
                min_ci_overlap=0.70,
                use_diag_precond=False,
                use_lbfgs=True,
                lbfgs_memory=8,
            )
            oo = optimize_mc_pdft_orbitals(
                model,
                x_eval,
                functional="ftpbe",
                grid=grid,
                atom_z=az,
                atom_xyz=axyz,
                trust_config=cfg,
                diag_hess_mode="pdft_fock",
                adaptive_ci_tol=True,
                ci_tol=1.0e-12,
                z_tol=1.0e-10,
                scratch_dir=scratch_dir,
            )
            e_oo = float(oo.e_pdft_final_ha)
            g_oo = float(oo.grad_final_norm_l2)

        B_list, _, _, _ = model.domain_bases()
        g_proj_parts = []
        g_off = 0
        for Bp, Q_T in zip(B_list, gres.tangent.Q_T_list):
            d_p = Q_T.shape[1]
            g_xi_p = gres.g_xi[g_off : g_off + d_p]
            g_off += d_p
            g_proj_parts.append(Bp @ (Q_T @ g_xi_p))
        g_pdft_proj_amb = np.concatenate(g_proj_parts) if g_proj_parts else np.zeros(0, dtype=np.float64)

        return {
            "x_opt": np.asarray(opt.x, dtype=np.float64),
            "e_opt": float(opt.fun),
            "e_vb": float(e_vb),
            "gx_vb": np.asarray(gx_vb, dtype=np.float64),
            "e_pdft": float(gres.energy_ha),
            "g_pdft_norm": float(gres.grad_pdft_norm_l2),
            "g_pdft_proj_amb": g_pdft_proj_amb,
            "e_oo": e_oo,
            "g_oo": g_oo,
            "storage_mode": str(ints.eri_storage_mode),
        }
    finally:
        ints.close()
        del ctx


def test_eri_storage_policy_resolution():
    assert VALID_ERI_STORAGE == ("memory", "memmap", "auto")
    assert DEFAULT_ERI_MEMORY_LIMIT_MB == 2048.0

    # SZ NO/Ni(100) active block (nao=70): ~366 MiB <= 2048 MiB -> stays in memory
    assert estimate_dense_eri_mb(70, include_jk_cache=True) < 400.0
    assert resolve_eri_storage(70, "auto", 2048.0) == "memory"

    # DZ NO/Ni(100) active block (nao=140): ~5862 MiB > 2048 MiB -> auto triggers memmap
    assert estimate_dense_eri_mb(140, include_jk_cache=True) > 5800.0
    assert 740.0 < estimate_s4_eri_mb(140) < 750.0
    assert resolve_eri_storage(140, "auto", 2048.0) == "memmap"
    assert resolve_eri_storage(140, "memory", 2048.0) == "memory"
    assert resolve_eri_storage(19, "memmap", 2048.0) == "memmap"

    with pytest.raises(ValueError):
        resolve_eri_storage(10, "disk_magic", 2048.0)
    with pytest.raises(ValueError):
        resolve_eri_storage(10, "auto", 0.0)


def test_zero_scratch_files_in_memory_and_auto_below_limit(tmp_path):
    """architecture.md §2: memory mode and auto-within-budget create zero scratch files."""
    for mode in ("memory", "auto"):
        deck = build_diatomic("H", "H", 1.401, basis="DZ", spins=["up", "down"], net_spin=0, units="bohr")
        deck.control = ControlConfig.localized_vb(basis="DZ")
        deck.control.integral_backend = "sto_ng"
        deck.control.core_embedding = "all_electron"
        deck.control.eri_storage = mode
        deck.control.eri_memory_limit_mb = 2048.0
        deck.control.scratch_dir = str(tmp_path)

        state = run_localized_vb(deck, quiet=True)
        assert state["embedding_diagnostics"]["eri_storage"] == "memory"
        assert list(tmp_path.iterdir()) == []


def test_memmap_eri_store_contractions_and_cleanup(tmp_path):
    rng = np.random.default_rng(42)
    nao = 14
    nact = 5

    # Build a synthetic 8-fold symmetric positive ERI tensor
    A = rng.normal(size=(nao, nao, 12))
    eri_dense = np.einsum("mnp,lsp->mnls", A, A)
    eri_dense = 0.5 * (eri_dense + eri_dense.transpose(1, 0, 2, 3))
    eri_dense = 0.5 * (eri_dense + eri_dense.transpose(0, 1, 3, 2))
    eri_dense = 0.5 * (eri_dense + eri_dense.transpose(2, 3, 0, 1))

    X_raw = rng.normal(size=(nao, nao))
    D = X_raw @ X_raw.T
    Ca = rng.normal(size=(nao, nact))

    # Exact dense references
    Jm = eri_dense.reshape(nao * nao, nao * nao)
    Km = np.ascontiguousarray(eri_dense.transpose(0, 3, 2, 1)).reshape(nao * nao, nao * nao)
    J_ref = (Jm @ D.ravel()).reshape(nao, nao)
    K_ref = (Km @ D.ravel()).reshape(nao, nao)
    Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(nao * nao, nact * nact)
    V4_ref = (Jm @ Ca2).reshape(nao, nao, nact * nact)
    t3_ref = np.einsum("mnk,nq->mqk", V4_ref, Ca, optimize=True).reshape(nao, nact, nact, nact)
    eri_cas_ref = np.tensordot(Ca.T, t3_ref, axes=(1, 0))

    store = MemmapERIStore(nao, scratch_dir=tmp_path, block_rows=17, delete_on_close=True)
    backing_path = store.path
    assert backing_path.is_file()
    store.load_from_dense(eri_dense)
    store.symmetrize_inplace(tile=31)

    J_c = store.coulomb_from_density(D)
    J_mm, K_mm = store.jk_from_density(D)
    t3_mm, eri_cas_mm = store.active_eri_and_t3(Ca, need_t3=True)
    t3_empty, eri_cas_mm_no_t3 = store.active_eri_and_t3(Ca, need_t3=False)
    s8_mm = store.to_s8()

    from pyscf import ao2mo

    assert np.allclose(J_c, J_ref, rtol=1.0e-14, atol=1.0e-12)
    assert np.allclose(J_mm, J_ref, rtol=1.0e-14, atol=1.0e-12)
    assert np.allclose(K_mm, K_ref, rtol=1.0e-14, atol=1.0e-12)
    assert np.allclose(t3_mm, t3_ref, rtol=1.0e-14, atol=1.0e-12)
    assert np.allclose(eri_cas_mm, eri_cas_ref, rtol=1.0e-14, atol=1.0e-12)
    assert t3_empty.size == 0
    assert np.allclose(eri_cas_mm_no_t3, eri_cas_ref, rtol=1.0e-14, atol=1.0e-12)
    assert np.allclose(s8_mm, ao2mo.restore(8, eri_dense, nao), rtol=1.0e-14, atol=1.0e-12)

    store.close()
    assert store.closed
    assert not backing_path.exists()
    # User-supplied scratch_dir itself is preserved while files created inside are removed
    assert tmp_path.is_dir()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "deck_kind",
    ["h2o_dz", "eo_dz", "ts1_dz"],
)
def test_molecule_dz_memory_vs_memmap_exact_parity(tmp_path, deck_kind):
    """Where both memory and memmap fit (H2O, EO, TS1 DZ), results match to <= 1e-12 Ha."""
    if deck_kind == "h2o_dz":
        deck = build_block_a_deck("H2O", "DZ", 1.809)
    elif deck_kind == "eo_dz":
        deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_localized_vb.yaml")
        deck.control.default_basis = "DZ"
        for a in deck.geometry:
            a.basis = "DZ"
    else:
        deck = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml")
        deck.control.default_basis = "DZ"
        for a in deck.geometry:
            a.basis = "DZ"

    ref = _run_vb_and_pdft_grad_for_deck(
        deck,
        eri_storage="memory",
        with_oo=(deck_kind == "h2o_dz"),
    )
    mm = _run_vb_and_pdft_grad_for_deck(
        deck,
        eri_storage="memmap",
        scratch_dir=tmp_path,
        with_oo=(deck_kind == "h2o_dz"),
        x_fixed=ref["x_opt"],
    )
    assert ref["storage_mode"] == "memory"
    assert mm["storage_mode"] == "memmap"
    assert abs(ref["e_opt"] - mm["e_opt"]) <= 1.0e-12
    assert abs(ref["e_vb"] - mm["e_vb"]) <= 1.0e-12
    assert float(np.max(np.abs(ref["gx_vb"] - mm["gx_vb"]))) <= 1.0e-12
    assert abs(ref["e_pdft"] - mm["e_pdft"]) <= 1.0e-12
    assert abs(ref["g_pdft_norm"] - mm["g_pdft_norm"]) <= 1.0e-12
    assert float(np.max(np.abs(ref["g_pdft_proj_amb"] - mm["g_pdft_proj_amb"]))) <= 1.0e-12
    if deck_kind == "h2o_dz":
        assert abs(ref["e_oo"] - mm["e_oo"]) <= 1.0e-12
        assert abs(ref["g_oo"] - mm["g_oo"]) <= 1.0e-12
    assert list(tmp_path.iterdir()) == []


def test_embedded_direct_and_checkpoint_round_trip(tmp_path):
    """Test embed_from_full_integrals memmap parity + B4 state.py checkpointing."""
    deck = build_block_a_deck("H2O", "DZ", 1.809)
    specs = _specs_for_deck(deck)
    ab_ints, pyscf_ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True, build_eri=False)
    atoms = [a for a in deck.geometry if not a.virtual]
    # Freeze O 1s orbital on atom 0 as a minimal embedded core
    S = ab_ints.S
    C_env = np.zeros((ab_ints.nao, 1), dtype=float)
    C_env[0, 0] = 1.0

    emb_mem = embed_from_full_integrals(
        ab_ints,
        C_env,
        active_ao_idx=list(range(ab_ints.nao)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        eri_storage="memory",
    )
    emb_mm = embed_from_full_integrals(
        ab_ints,
        C_env,
        active_ao_idx=list(range(ab_ints.nao)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        eri_storage="memmap",
        scratch_dir=tmp_path / "emb_scratch",
    )
    try:
        assert emb_mem.eri is not None and emb_mm.eri is None
        roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
            atoms, emb_mem, "bond_local", "exact_backprojected", 0, 0, sto_ng_primitives=6
        )
        m_mem = MaskedVB(emb_mem, roles, masks, nelec_act)
        m_mm = MaskedVB(emb_mm, roles, masks, nelec_act)
        res_mem = m_mem.optimize(m_mem.pack(x0_orbs), maxiter=200, gtol=1.0e-8)
        res_mm = m_mm.optimize(m_mm.pack(x0_orbs), maxiter=200, gtol=1.0e-8)
        assert abs(float(res_mem.fun) - float(res_mm.fun)) <= 1.0e-12

        e_mem, g_mem = m_mem.energy_and_grad(res_mem.x)
        e_mm, g_mm = m_mm.energy_and_grad(res_mem.x)
        assert abs(e_mem - e_mm) <= 1.0e-12
        assert float(np.max(np.abs(g_mem - g_mm))) <= 1.0e-12

        # B4 state.py checkpoint round-trip (companion .eri_s4.dat)
        ckpt_path = tmp_path / "ckpt" / "h2o_emb.npz"
        Ge = float((C_env.T @ S @ C_env).item())
        C_env_orth = C_env / np.sqrt(Ge)
        saved_path = save_embedded_vb_checkpoint(
            ckpt_path,
            ints=emb_mm,
            roles=roles,
            masks=masks,
            nelec_act=nelec_act,
            x_opt=res_mem.x,
            energy_vb=e_mm,
            C_env_orth=C_env_orth,
            metadata={"system": "H2O_DZ_embedded"},
        )
        assert saved_path.is_file()
        assert saved_path.with_suffix(".eri_s4.dat").is_file()

        loaded: EmbeddedVBCheckpoint = load_embedded_vb_checkpoint(saved_path)
        assert loaded.metadata["system"] == "H2O_DZ_embedded"
        ints_re = loaded.to_embedded_integrals(eri_storage="memmap", scratch_dir=tmp_path / "reload_scratch")
        try:
            model_re = loaded.to_masked_vb(ints=ints_re)
            e_re, g_re = model_re.energy_and_grad(loaded.x_opt)
            assert abs(e_re - e_mm) <= 1.0e-12
            assert float(np.max(np.abs(g_re - g_mm))) <= 1.0e-12
        finally:
            ints_re.close()
        # Reload scratch cleaned, checkpoint companion file untouched
        assert list((tmp_path / "reload_scratch").iterdir()) == []
        assert saved_path.with_suffix(".eri_s4.dat").is_file()
    finally:
        emb_mm.close()
        emb_mem.close()
    assert list((tmp_path / "emb_scratch").iterdir()) == []


def test_zero_pyscf_ast_guard():
    """Production out-of-core, PDFT, trust-region, and PT2 modules must have zero PySCF imports."""
    for rel in (
        "phatpsy/eri_storage.py",
        "phatpsy/mc_pdft.py",
        "phatpsy/masked_trust_region.py",
        "phatpsy/pair_domain_pt2.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        bad: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pyscf" or alias.name.startswith("pyscf."):
                        bad.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "pyscf" or mod.startswith("pyscf."):
                    bad.append(mod)
        assert bad == [], f"{rel} imported PySCF: {bad}"


def test_yaml_python_cli_rest_parity_for_eri_storage(tmp_path):
    """YAML / Python / CLI / REST parity for eri_storage, eri_memory_limit_mb, scratch_dir."""
    # Default fields omitted from serialized YAML
    ctrl_def = ControlConfig.localized_vb(basis="SZ")
    d_def = ctrl_def.to_dict()
    assert "eri_storage" not in d_def
    assert "eri_memory_limit_mb" not in d_def
    assert "scratch_dir" not in d_def

    # Non-defaults round-trip through YAML cleanly
    deck = build_diatomic("H", "H", 1.401, basis="SZ", spins=["up", "down"], net_spin=0, units="bohr")
    deck.control = ControlConfig.localized_vb(basis="SZ")
    deck.control.integral_backend = "sto_ng"
    deck.control.core_embedding = "all_electron"
    deck.control.eri_storage = "memmap"
    deck.control.eri_memory_limit_mb = 0.05
    deck.control.scratch_dir = str(tmp_path / "yaml_rt")

    yaml_text = deck.to_yaml()
    assert "eri_storage: memmap" in yaml_text
    assert "eri_memory_limit_mb: 0.05" in yaml_text
    deck_rt = CalculationDeck.from_yaml(yaml_text)
    assert deck_rt.control.eri_storage == "memmap"
    assert deck_rt.control.eri_memory_limit_mb == pytest.approx(0.05)

    # Python API baseline (in-memory) vs YAML memmap
    deck_mem = build_diatomic("H", "H", 1.401, basis="SZ", spins=["up", "down"], net_spin=0, units="bohr")
    deck_mem.control = ControlConfig.localized_vb(basis="SZ")
    deck_mem.control.integral_backend = "sto_ng"
    deck_mem.control.core_embedding = "all_electron"
    deck_mem.control.eri_storage = "memory"
    st_mem = run_localized_vb(deck_mem, quiet=True)
    st_py_mm = run_localized_vb(deck_rt, quiet=True)
    assert st_mem["embedding_diagnostics"]["eri_storage"] == "memory"
    assert st_py_mm["embedding_diagnostics"]["eri_storage"] == "memmap"
    assert abs(float(st_mem["total_energy"]) - float(st_py_mm["total_energy"])) <= 1.0e-12
    assert list((tmp_path / "yaml_rt").iterdir()) == []

    # CLI parity
    in_yaml = tmp_path / "h2_in.yaml"
    out_json = tmp_path / "h2_out.json"
    cli_scratch = tmp_path / "cli_scratch"
    in_yaml.write_text(deck_mem.to_yaml(), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "phatpsy",
            "vb",
            str(in_yaml),
            "--eri-storage",
            "memmap",
            "--eri-memory-limit-mb",
            "0.05",
            "--scratch-dir",
            str(cli_scratch),
            "-o",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    cli_res = json.loads(out_json.read_text(encoding="utf-8"))
    assert abs(float(cli_res["total_energy"]) - float(st_mem["total_energy"])) <= 1.0e-12
    assert cli_scratch.exists() and list(cli_scratch.iterdir()) == []

    # REST API parity
    from phatpsy.api.storage import SQLiteJobStore

    store = SQLiteJobStore(tmp_path / "jobs.db")
    rest_scratch = tmp_path / "rest_scratch"
    try:
        app = create_app(job_store=store, data_dir=tmp_path / "api_data")
        with TestClient(app) as client:
            resp_bad = client.post(
                "/api/v1/vb",
                json={
                    "deck": deck_mem.to_yaml(),
                    "input_format": "yaml",
                    "eri_storage": "bogus_mode",
                },
            )
            assert resp_bad.status_code == 400

            resp = client.post(
                "/api/v1/vb",
                json={
                    "deck": deck_mem.to_yaml(),
                    "input_format": "yaml",
                    "eri_storage": "memmap",
                    "eri_memory_limit_mb": 0.05,
                    "scratch_dir": str(rest_scratch),
                },
            )
            assert resp.status_code == 202
            sub = resp.json()
            job = client.get(sub["status_url"]).json()
            assert job["status"] == "done"
            e_rest = float(job["result"]["total_energy"])
            assert abs(e_rest - float(st_mem["total_energy"])) <= 1.0e-12
    finally:
        store.close()
    assert rest_scratch.exists() and list(rest_scratch.iterdir()) == []


def test_pyscf_mean_field_linear_dependence_memmap_casscf(tmp_path):
    """pyscf_mean_field handles rank(S_eff) < nao cleanly under memmap storage for mcscf.CASSCF."""
    from pyscf import mcscf
    from phatpsy.localized_vb import pyscf_mean_field

    deck = build_block_a_deck("H2O", "DZ", 1.809)
    specs = _specs_for_deck(deck)
    ab_ints, pyscf_ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True, build_eri=False)
    C_env = np.zeros((ab_ints.nao, 1), dtype=float)
    C_env[0, 0] = 1.0

    emb_mem = embed_from_full_integrals(
        ab_ints,
        C_env,
        active_ao_idx=list(range(ab_ints.nao)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        eri_storage="memory",
    )
    emb_mm = embed_from_full_integrals(
        ab_ints,
        C_env,
        active_ao_idx=list(range(ab_ints.nao)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        eri_storage="memmap",
        scratch_dir=tmp_path / "mf_scratch",
    )
    try:
        evals_s = np.linalg.eigvalsh(0.5 * (emb_mm.S + emb_mm.S.T))
        assert int(np.sum(evals_s > 1.0e-6)) < emb_mm.nao
        mf_mem = pyscf_mean_field(emb_mem, (4, 4), kind="ROHF")
        mf_mm = pyscf_mean_field(emb_mm, (4, 4), kind="ROHF")
        assert int(mf_mm.mol.nao_nr()) == emb_mm.nao
        assert abs(float(mf_mem.e_tot) - float(mf_mm.e_tot)) <= 1.0e-12
        mc_mem = mcscf.CASSCF(mf_mem, 2, (1, 1))
        mc_mem.conv_tol = 1.0e-12
        mc_mem.conv_tol_grad = 1.0e-8
        e_cas_mem = float(mc_mem.kernel()[0])
        mc_mm = mcscf.CASSCF(mf_mm, 2, (1, 1))
        mc_mm.conv_tol = 1.0e-12
        mc_mm.conv_tol_grad = 1.0e-8
        e_cas_mm = float(mc_mm.kernel()[0])
        assert abs(e_cas_mem - e_cas_mm) <= 1.0e-12
    finally:
        emb_mm.close()
        emb_mem.close()
    assert list((tmp_path / "mf_scratch").iterdir()) == []


def test_quarter_transform_direct_parallel_exact_parity(tmp_path):
    """4-quarter streaming _pyscf_jk_and_ao2mo_direct_parallel matches ao2mo.incore.full and get_jk <= 1e-12."""
    from pyscf import ao2mo, scf
    from phatpsy.multicenter_integrals import _pyscf_jk_and_ao2mo_direct_parallel

    deck = build_block_a_deck("H2O", "DZ", 1.809)
    specs = _specs_for_deck(deck)
    ab_ints, ctx = sto_ng_ao_integrals(specs, n_prim=6, return_pyscf_context=True, build_eri=False)
    mol = ctx.mol
    nao = int(mol.nao_nr())
    rng = np.random.default_rng(17)
    D_raw = rng.normal(size=(nao, nao))
    D_py = 0.5 * (D_raw + D_raw.T)
    n_A = max(3, nao - 3)
    L_py = rng.normal(scale=0.35, size=(nao, n_A))

    vj_ref, vk_ref = scf.hf.get_jk(mol, D_py, hermi=1)
    eri_s4_ref = ao2mo.kernel(mol, L_py, aosym="s4", compact=True)

    store = MemmapERIStore(n_A, scratch_dir=tmp_path / "qt_scratch")
    try:
        vj_qt, vk_qt, _ = _pyscf_jk_and_ao2mo_direct_parallel(
            mol,
            D_py,
            mo_L_py=L_py,
            max_workers=4,
            eri_s4_out=store.s4,
            compute_jk=True,
        )
        assert float(np.max(np.abs(vj_qt - vj_ref))) <= 1.0e-12
        assert float(np.max(np.abs(vk_qt - vk_ref))) <= 1.0e-12
        assert float(np.max(np.abs(np.asarray(store.s4) - eri_s4_ref))) <= 1.0e-12
    finally:
        store.close()
    assert list((tmp_path / "qt_scratch").iterdir()) == []
