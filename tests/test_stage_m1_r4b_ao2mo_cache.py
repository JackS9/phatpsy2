"""Stage M1 (R4-B) tests: L-invariant ao2mo caching, MemmapERIStore(n_eff) fix, and bundled catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import phatpsy.embedding as emb_mod
import phatpsy.multicenter_integrals as mci_mod
from phatpsy.embedding import (
    embed_from_full_integrals,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.spectator_library_match import resolve_spectator_entry
from phatpsy.spectator_library_store import SpectatorLibrary
from phatpsy.vb_driver import _frozen_env_from_atom, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTI_CONFIG_DECK = REPO_ROOT / "examples" / "Ni13_bulk_multi_config_localized_vb.yaml"


def _make_ni2_ctx_and_ab(basis_name: str = "SZ"):
    b1 = atom_basis((0.0, 0.0, 0.0), "Ni", basis_name)
    b2 = atom_basis((4.71, 0.0, 0.0), "Ni", basis_name)
    ab_ints, pyscf_ctx = mci_mod.sto_ng_ao_integrals(
        [(28.0, [0.0, 0.0, 0.0], b1), (28.0, [4.71, 0.0, 0.0], b2)],
        n_prim=6,
        return_pyscf_context=True,
        build_eri=False,
    )
    return b1, b2, ab_ints, pyscf_ctx


def _make_ni2_env(b2):
    a2 = AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], basis="SZ")
    return _frozen_env_from_atom(a2, b2, "SZ")


def _pad_env_cols(C_local: np.ndarray, offset: int, n_total: int) -> np.ndarray:
    out = np.zeros((n_total, C_local.shape[1]), dtype=float)
    out[offset : offset + C_local.shape[0], :] = C_local
    return out


# ---------------------------------------------------------------------------
# 1. Cached vs. uncached parity on Ni1/Ni12 SZ oh_6orb super-cycle
# ---------------------------------------------------------------------------


def test_oh6orb_super_cycle_eri_L_cache_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    def _build_deck() -> CalculationDeck:
        dk = CalculationDeck.from_yaml(MULTI_CONFIG_DECK)
        for atom in dk.geometry:
            atom.basis = "SZ"
        dk.control.default_basis = "SZ"
        dk.control.sto_ng_primitives = 6
        dk.control.spectator_update = "auto"
        dk.control.super_cycle_basis_mismatch = "error"
        dk.control.max_super_cycles = 4
        dk.control.super_cycle_damping = 0.5
        dk.control.super_cycle_diis = True
        dk.control.spin_sector_scan = None
        dk.control.target_spin = 2
        dk.net_spin = 2
        dk.control.soc_mode = "none"
        return dk

    # Cached run (default Stage M1 behavior)
    res_cached = run_localized_vb(_build_deck(), quiet=True)
    ed_cached = res_cached["embedding_diagnostics"]
    assert ed_cached["eri_L_cache_misses"] == 1
    assert ed_cached["eri_L_cache_hits"] >= 3

    # Uncached run (disable cache lookups)
    monkeypatch.setattr(emb_mod, "_lookup_cached_eri_L", lambda *args, **kwargs: None)
    res_uncached = run_localized_vb(_build_deck(), quiet=True)
    ed_uncached = res_uncached["embedding_diagnostics"]
    assert ed_uncached["eri_L_cache_misses"] >= 4
    assert ed_uncached["eri_L_cache_hits"] == 0

    e_cached = float(res_cached["total_energy"])
    e_uncached = float(res_uncached["total_energy"])
    assert np.isclose(e_cached, e_uncached, rtol=1.0e-14, atol=1.0e-10), (
        f"Cached vs uncached mismatch: {e_cached!r} vs {e_uncached!r} (diff={abs(e_cached - e_uncached):.3e})"
    )
    assert np.allclose(
        np.asarray(res_cached["rdm1_ao"], dtype=float),
        np.asarray(res_uncached["rdm1_ao"], dtype=float),
        atol=1.0e-10,
        rtol=0.0,
    )


# ---------------------------------------------------------------------------
# 2. Direct (>220) streaming cache hit/miss + spin-resolved & spin-averaged paths
# ---------------------------------------------------------------------------


def test_direct_streaming_cache_hit_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(emb_mod, "_PYSCF_INCORE_AO_LIMIT", 0)
    calls: List[Dict[str, Any]] = []
    orig_fn = mci_mod._pyscf_jk_and_ao2mo_direct_parallel

    def _spy(mol, D_py, mo_L_py=None, max_workers=None, *, eri_s4_out=None, compute_jk=True):
        calls.append(
            {
                "has_mo_L": mo_L_py is not None,
                "has_s4_out": eri_s4_out is not None,
                "compute_jk": bool(compute_jk),
            }
        )
        return orig_fn(
            mol,
            D_py,
            mo_L_py=mo_L_py,
            max_workers=max_workers,
            eri_s4_out=eri_s4_out,
            compute_jk=compute_jk,
        )

    monkeypatch.setattr(mci_mod, "_pyscf_jk_and_ao2mo_direct_parallel", _spy)

    b1, b2, ab_ints, pyscf_ctx = _make_ni2_ctx_and_ab("SZ")
    try:
        n_a = len(b1)
        n_tot = n_a + len(b2)
        env2 = _make_ni2_env(b2)
        Ca_s, wa_s, Cb_s, wb_s = env2.spin_channels()
        C_proj = _pad_env_cols(env2.core_projector_orbitals(), n_a, n_tot)
        C_a = _pad_env_cols(Ca_s, n_a, n_tot)
        C_b = _pad_env_cols(Cb_s, n_a, n_tot)

        # Call 1 (miss): builds ao2mo for L only (compute_jk=False; J/K goes via scf.hf.get_jk)
        ints1 = embed_from_full_integrals(
            ab_ints,
            C_proj,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
            C_env_alpha=C_a,
            C_env_beta=C_b,
            occ_weights_alpha=wa_s,
            occ_weights_beta=wb_s,
            C_env_proj=C_proj,
            smooth_valence_pauli=True,
        )
        assert pyscf_ctx._eri_L_cache_misses == 1
        assert pyscf_ctx._eri_L_cache_hits == 0
        assert len(calls) == 1 and calls[0]["has_mo_L"] and not calls[0]["compute_jk"]

        # Call 2 (hit): identical L, perturbed valence occupations -> J/K via scf.hf.get_jk, zero ao2mo/direct_parallel
        calls.clear()
        wa_pert = np.clip(wa_s * 0.95, 0.0, 1.0)
        ints2 = embed_from_full_integrals(
            ab_ints,
            C_proj,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
            C_env_alpha=C_a,
            C_env_beta=C_b,
            occ_weights_alpha=wa_pert,
            occ_weights_beta=wb_s,
            C_env_proj=C_proj,
            smooth_valence_pauli=True,
        )
        assert pyscf_ctx._eri_L_cache_misses == 1
        assert pyscf_ctx._eri_L_cache_hits == 1
        assert len(calls) == 0
        assert np.allclose(ints1.eri, ints2.eri, atol=1.0e-12, rtol=0.0)
        # h must actually reflect the changed environment density
        assert float(np.max(np.abs(ints1.h - ints2.h))) > 1.0e-3

        # Compare Call 2 against uncached fresh context
        _, _, ab_fresh, ctx_fresh = _make_ni2_ctx_and_ab("SZ")
        try:
            ints2_ref = embed_from_full_integrals(
                ab_fresh,
                C_proj,
                active_ao_idx=list(range(n_a)),
                mode="exact_backprojected",
                pyscf_ctx=ctx_fresh,
                C_env_alpha=C_a,
                C_env_beta=C_b,
                occ_weights_alpha=wa_pert,
                occ_weights_beta=wb_s,
                C_env_proj=C_proj,
                smooth_valence_pauli=True,
            )
            assert np.allclose(ints2.h, ints2_ref.h, atol=1.0e-12, rtol=0.0)
            assert abs(float(ints2.vnn) - float(ints2_ref.vnn)) <= 1.0e-12
        finally:
            ctx_fresh.close()

        # Call 3 (invalidation): changing projector L triggers a cache miss
        calls.clear()
        C_proj_small = C_proj[:, :-1]
        embed_from_full_integrals(
            ab_ints,
            C_proj_small,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
            C_env_alpha=C_a,
            C_env_beta=C_b,
            occ_weights_alpha=wa_s,
            occ_weights_beta=wb_s,
            C_env_proj=C_proj_small,
            smooth_valence_pauli=True,
        )
        assert pyscf_ctx._eri_L_cache_misses == 2
        assert any(c["has_mo_L"] for c in calls)
    finally:
        pyscf_ctx.close()


def test_pyscf_direct_jk_incremental_parity() -> None:
    from pyscf import scf

    _, _, _, pyscf_ctx = _make_ni2_ctx_and_ab("SZ")
    try:
        nao = pyscf_ctx.ao_map.shape[0]
        rng = np.random.default_rng(7)
        A = rng.standard_normal((nao, nao))
        D0_a = 0.05 * (A + A.T)
        B = rng.standard_normal((nao, nao))
        D0_b = 0.04 * (B + B.T)

        # Stacked spin-resolved [D_a, D_b]: baseline, 3 incremental steps, exact 0-diff shortcut, refresh
        dms_base = np.array([D0_a, D0_b])
        vj_b, vk_b = mci_mod.pyscf_direct_jk(pyscf_ctx, dms_base, incremental_key="spin_env", max_incr_steps=2)
        vj_ref, vk_ref = scf.hf.get_jk(pyscf_ctx.mol, dms_base, hermi=1)
        assert np.allclose(vj_b, vj_ref, atol=1.0e-12, rtol=0.0)
        assert np.allclose(vk_b, vk_ref, atol=1.0e-12, rtol=0.0)

        # Exact 0-diff shortcut
        vj_0, vk_0 = mci_mod.pyscf_direct_jk(pyscf_ctx, dms_base, incremental_key="spin_env", max_incr_steps=2)
        assert np.allclose(vj_0, vj_ref, atol=1.0e-12, rtol=0.0)
        assert np.allclose(vk_0, vk_ref, atol=1.0e-12, rtol=0.0)

        cur = dms_base.copy()
        for step in range(3):
            P = rng.standard_normal((2, nao, nao))
            P = 0.01 * (P + P.transpose(0, 2, 1))
            cur = cur + P
            vj_i, vk_i = mci_mod.pyscf_direct_jk(pyscf_ctx, cur, incremental_key="spin_env", max_incr_steps=2)
            vj_r, vk_r = scf.hf.get_jk(pyscf_ctx.mol, cur, hermi=1)
            assert np.allclose(vj_i, vj_r, atol=1.0e-12, rtol=0.0), f"step {step} vj drift"
            assert np.allclose(vk_i, vk_r, atol=1.0e-12, rtol=0.0), f"step {step} vk drift"

        # Closed-shell single density matrix
        vj_c, vk_c = mci_mod.pyscf_direct_jk(pyscf_ctx, D0_a, incremental_key="closed_env")
        vj_c2, vk_c2 = mci_mod.pyscf_direct_jk(pyscf_ctx, D0_a + 0.01 * D0_b, incremental_key="closed_env")
        vj_cr, vk_cr = scf.hf.get_jk(pyscf_ctx.mol, D0_a + 0.01 * D0_b, hermi=1)
        assert np.allclose(vj_c2, vj_cr, atol=1.0e-12, rtol=0.0)
        assert np.allclose(vk_c2, vk_cr, atol=1.0e-12, rtol=0.0)
        assert vj_c.shape == (nao, nao)
    finally:
        pyscf_ctx.close()
        assert len(pyscf_ctx._direct_jk_incr_cache) == 0


def test_eri_L_disk_cache_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(emb_mod, "_PYSCF_INCORE_AO_LIMIT", 0)
    monkeypatch.setenv("PHATPSY_ERI_L_CACHE_DIR", str(tmp_path))

    b1, b2, ab_ints1, ctx1 = _make_ni2_ctx_and_ab("SZ")
    try:
        n_a = len(b1)
        n_tot = n_a + len(b2)
        env2 = _make_ni2_env(b2)
        C_env = _pad_env_cols(env2.core_projector_orbitals(), n_a, n_tot)
        i1 = embed_from_full_integrals(
            ab_ints1,
            C_env,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=ctx1,
        )
        assert ctx1._eri_L_cache_misses == 1
        assert list(tmp_path.glob("eri_L_*.npz"))
    finally:
        ctx1.close()

    # Fresh context must load from disk cache with 0 calls to _pyscf_jk_and_ao2mo_direct_parallel
    calls: List[int] = []
    orig_fn = mci_mod._pyscf_jk_and_ao2mo_direct_parallel

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(mci_mod, "_pyscf_jk_and_ao2mo_direct_parallel", _spy)
    _, _, ab_ints2, ctx2 = _make_ni2_ctx_and_ab("SZ")
    try:
        i2 = embed_from_full_integrals(
            ab_ints2,
            C_env,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=ctx2,
        )
        assert len(calls) == 0
        assert ctx2._eri_L_cache_hits == 1
        assert ctx2._eri_L_cache_misses == 0
        assert np.allclose(i1.eri, i2.eri, atol=0.0, rtol=0.0)
    finally:
        ctx2.close()


def test_direct_streaming_spin_averaged_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(emb_mod, "_PYSCF_INCORE_AO_LIMIT", 0)
    b1, b2, ab_ints, pyscf_ctx = _make_ni2_ctx_and_ab("SZ")
    try:
        n_a = len(b1)
        n_tot = n_a + len(b2)
        env2 = _make_ni2_env(b2)
        C_env = _pad_env_cols(env2.core_projector_orbitals(), n_a, n_tot)

        i1 = embed_from_full_integrals(
            ab_ints,
            C_env,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
        )
        i2 = embed_from_full_integrals(
            ab_ints,
            C_env,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
        )
        assert pyscf_ctx._eri_L_cache_misses == 1
        assert pyscf_ctx._eri_L_cache_hits == 1
        assert np.allclose(i1.eri, i2.eri, atol=1.0e-12, rtol=0.0)
        assert np.allclose(i1.h, i2.h, atol=1.0e-12, rtol=0.0)
    finally:
        pyscf_ctx.close()


# ---------------------------------------------------------------------------
# 3. MemmapERIStore(n_eff) fix (embedding.py:758) & store ownership lifecycle
# ---------------------------------------------------------------------------


def test_memmap_n_eff_with_bath_and_cache_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(emb_mod, "_PYSCF_INCORE_AO_LIMIT", 0)
    b1, b2, ab_ints, pyscf_ctx = _make_ni2_ctx_and_ab("SZ")
    n_a = len(b1)
    n_tot = n_a + len(b2)
    n_bath = 6
    env2 = _make_ni2_env(b2)
    Ca_s, wa_s, Cb_s, wb_s = env2.spin_channels()
    C_proj = _pad_env_cols(env2.core_projector_orbitals(), n_a, n_tot)
    C_a = _pad_env_cols(Ca_s, n_a, n_tot)
    C_b = _pad_env_cols(Cb_s, n_a, n_tot)
    # 6 valence AO columns on atom 2 serve as a synthetic bath of rank 6
    C_bath = _pad_env_cols(env2.C_occ[:, -n_bath:], n_a, n_tot)

    scratch_dir = tmp_path / "eri_scratch"
    ints1 = embed_from_full_integrals(
        ab_ints,
        C_proj,
        active_ao_idx=list(range(n_a)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        C_env_alpha=C_a,
        C_env_beta=C_b,
        occ_weights_alpha=wa_s,
        occ_weights_beta=wb_s,
        C_env_proj=C_proj,
        smooth_valence_pauli=True,
        C_bath=C_bath,
        eri_storage="memmap",
        scratch_dir=scratch_dir,
        cache_eri_L_memmap=True,
    )
    assert ints1.eri_store is not None
    assert ints1.eri_store.nao == n_a + n_bath
    store_path = Path(ints1.eri_store.path)
    assert store_path.is_file()

    # Closing ints1 must NOT delete the pyscf_ctx-owned cached memmap
    ints1.close()
    assert not ints1.eri_store.closed
    assert store_path.is_file()

    # Second call reuses the exact cached memmap store
    ints2 = embed_from_full_integrals(
        ab_ints,
        C_proj,
        active_ao_idx=list(range(n_a)),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx,
        C_env_alpha=C_a,
        C_env_beta=C_b,
        occ_weights_alpha=wa_s,
        occ_weights_beta=wb_s,
        C_env_proj=C_proj,
        smooth_valence_pauli=True,
        C_bath=C_bath,
        eri_storage="memmap",
        scratch_dir=scratch_dir,
        cache_eri_L_memmap=True,
    )
    assert pyscf_ctx._eri_L_cache_misses == 1
    assert pyscf_ctx._eri_L_cache_hits == 1
    assert ints2.eri_store is ints1.eri_store
    assert np.allclose(
        ints2.eri_store.to_dense(),
        ints1.eri_store.to_dense(),
        atol=0.0,
        rtol=0.0,
    )

    # Closing pyscf_ctx finally releases & cleans up the backing file
    pyscf_ctx.close()
    assert ints2.eri_store.closed
    assert not store_path.exists()

    # Default standalone memmap (cache_eri_L_memmap=False) deletes scratch immediately on ints.close()
    _, _, ab_sa, ctx_sa = _make_ni2_ctx_and_ab("SZ")
    sa_scratch = tmp_path / "eri_standalone"
    ints_sa = embed_from_full_integrals(
        ab_sa,
        C_proj,
        active_ao_idx=list(range(n_a)),
        mode="exact_backprojected",
        pyscf_ctx=ctx_sa,
        C_env_alpha=C_a,
        C_env_beta=C_b,
        occ_weights_alpha=wa_s,
        occ_weights_beta=wb_s,
        C_env_proj=C_proj,
        smooth_valence_pauli=True,
        C_bath=C_bath,
        eri_storage="memmap",
        scratch_dir=sa_scratch,
    )
    assert ints_sa.eri_store is not None
    sa_path = Path(ints_sa.eri_store.path)
    assert sa_path.is_file()
    ints_sa.close()
    assert ints_sa.eri_store.closed
    assert not sa_path.exists()
    assert list(sa_scratch.iterdir()) == []
    ctx_sa.close()


# ---------------------------------------------------------------------------
# 4. Multi-active-atom own_atom_character_by_shell attribution fix
# ---------------------------------------------------------------------------


def test_multi_active_atom_own_atom_character_by_shell_ni2() -> None:
    dk = CalculationDeck(
        title="Ni2 2-active OAC check",
        net_spin=4,
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            default_basis="SZ",
            sto_ng_primitives=6,
            vb_orbital_specs=[
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "active", "atoms": ["Ni1"]},
                {"role": "inactive", "atoms": ["Ni2"]},
                {"role": "inactive", "atoms": ["Ni2"]},
                {"role": "inactive", "atoms": ["Ni2"]},
                {"role": "inactive", "atoms": ["Ni2"]},
                {"role": "active", "atoms": ["Ni2"]},
                {"role": "active", "atoms": ["Ni2"]},
            ],
        ),
        geometry=[
            AtomConfig(id="Ni1", element="Ni", xyz=[0.0, 0.0, 0.0], active=True, clamped=True),
            AtomConfig(id="Ni2", element="Ni", xyz=[4.71, 0.0, 0.0], active=True, clamped=True),
        ],
    )
    res = run_localized_vb(dk, quiet=True)
    oac_ni1 = res["own_atom_character"]["Ni1"]
    assert len(oac_ni1) == 6
    assert min(oac_ni1) >= 0.9999
    oac_sh = res["own_atom_character_by_shell"]["Ni1"]
    assert len(oac_sh["core_3d"]) == 5
    assert min(oac_sh["core_3d"]) >= 0.9999
    assert len(oac_sh["diffuse_sp"]) == 1
    assert oac_sh["diffuse_sp"][0] >= 0.9999


# ---------------------------------------------------------------------------
# 5. Bundled curated spectator-atom library integrity
# ---------------------------------------------------------------------------


def test_bundled_curated_spectator_library_populated_and_valid() -> None:
    lib = SpectatorLibrary.in_memory(include_bundled=True)
    report = lib.verify_all(include_bundled=True)
    assert report["ok"] is True, report

    rows = lib.list_records(include_bundled=True)
    ids = {r.entry_id for r in rows}
    assert "Ni_bulk_fcc_oh6orb_SZ" in ids
    assert "Ni_bulk_fcc_single_config_SZ" in ids
    assert "Ni_surface_100_fcc_SZ" in ids

    ni_sz = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    for eid in ("Ni_bulk_fcc_oh6orb_SZ", "Ni_bulk_fcc_single_config_SZ", "Ni_surface_100_fcc_SZ"):
        _env_out, _match, st = resolve_spectator_entry(
            lib,
            f"library://{eid}",
            target_basis=ni_sz,
            target_center=[0.0, 0.0, 0.0],
            element="Ni",
            basis_name="SZ",
        )
        assert st.schema_version == "2.0"
        assert st.spin_channels is not None
        assert len(st.spin_channels.get("alpha", [])) > 0
        assert len(st.spin_channels.get("beta", [])) > 0


# ---------------------------------------------------------------------------
# 6. Bath Procrustes zero-drift alignment & exact L-gauge sync on cache hit
# ---------------------------------------------------------------------------


def test_oh_bath_ref_alignment_zero_drift_and_L_gauge_sync() -> None:
    from phatpsy.valence_config_ci import _align_bath_block_to_ref, build_oh_entangled_bath

    # (a) Repeated build_oh_entangled_bath with C_bath_ref yields exact 0.0 drift
    dk = CalculationDeck.from_yaml(MULTI_CONFIG_DECK)
    for a in dk.geometry:
        a.basis = "SZ"
    active_a = dk.geometry[0]
    spec_as = dk.geometry[1:]
    b_act = atom_basis(active_a.xyz, "Ni", "SZ")
    spec_bases = [atom_basis(a.xyz, "Ni", "SZ") for a in spec_as]
    spec_envs = [_frozen_env_from_atom(a, b, "SZ") for a, b in zip(spec_as, spec_bases)]
    atoms_tup = [(28.0, active_a.xyz, b_act)] + [
        (28.0, a.xyz, b) for a, b in zip(spec_as, spec_bases)
    ]
    ab_ints, pyscf_ctx_bath = mci_mod.sto_ng_ao_integrals(
        atoms_tup, n_prim=6, return_pyscf_context=True, build_eri=False
    )
    try:
        act_env = _frozen_env_from_atom(active_a, b_act, "SZ")
        C_core_active = act_env.core_projector_orbitals()
        C_bath0 = build_oh_entangled_bath(
            ab_ints,
            len(b_act),
            b_act,
            28.0,
            spec_bases,
            spec_envs,
            C_core_active,
            n_bath=6,
            pyscf_ctx=pyscf_ctx_bath,
            C_bath_ref=None,
        )["C_bath"]
        C_bath1 = build_oh_entangled_bath(
            ab_ints,
            len(b_act),
            b_act,
            28.0,
            spec_bases,
            spec_envs,
            C_core_active,
            n_bath=6,
            pyscf_ctx=pyscf_ctx_bath,
            C_bath_ref=C_bath0,
        )["C_bath"]
        assert float(np.max(np.abs(C_bath1 - C_bath0))) == 0.0

        # Direct sign-flip check on _align_bath_block_to_ref
        S_id = np.eye(4, dtype=float)
        Cb_ref = np.eye(4, 2, dtype=float)
        Cb_flip = Cb_ref * np.array([[1.0, -1.0]])
        aligned = _align_bath_block_to_ref(Cb_flip, Cb_ref, S_id)
        assert float(np.max(np.abs(aligned - Cb_ref))) == 0.0
    finally:
        pyscf_ctx_bath.close()

    # (b) Perturbing C_env within tol=1e-13 hits cache and synchronizes L_backproj to cached L
    b1, b2, ab_ni2, pyscf_ctx = _make_ni2_ctx_and_ab("SZ")
    try:
        n_a = len(b1)
        n_tot = n_a + len(b2)
        env2 = _make_ni2_env(b2)
        C_env = _pad_env_cols(env2.core_projector_orbitals(), n_a, n_tot)
        ints1 = embed_from_full_integrals(
            ab_ni2,
            C_env,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
        )
        assert pyscf_ctx._eri_L_cache_misses == 1
        assert pyscf_ctx._eri_L_cache_hits == 0

        rng = np.random.default_rng(123)
        C_env_pert = C_env + 1.0e-15 * rng.standard_normal(C_env.shape)
        ints2 = embed_from_full_integrals(
            ab_ni2,
            C_env_pert,
            active_ao_idx=list(range(n_a)),
            mode="exact_backprojected",
            pyscf_ctx=pyscf_ctx,
        )
        assert pyscf_ctx._eri_L_cache_hits == 1
        assert ints1.L_backproj is not None and ints2.L_backproj is not None
        assert float(np.max(np.abs(ints2.L_backproj - ints1.L_backproj))) == 0.0
    finally:
        pyscf_ctx.close()

