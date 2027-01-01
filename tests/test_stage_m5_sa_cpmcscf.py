"""Stage M5 (SA-CPMCSCF Phase C) oracle and integration tests.

Verifies exact coupled orbital + multi-root CI SA-CPMCSCF Lagrange multipliers,
analytical nuclear gradients (``dE_SA/dR`` and ``dE_I/dR``), Hellmann-Feynman
interstate derivative couplings (``h_IJ^R`` / ETF NACME), spin-resolved frozen
spectator compatibility (Stage M2 ``R9a``), geometry optimization, and Harvey MECP
compatibility against central finite differences and PySCF ``grad.sacasscf`` /
``nac.sacasscf`` independent oracles.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.localized_vb import MaskedVB, atom_basis, optimize_masked_vb
from phatpsy.mecp import HarveyMECPConfig, find_mecp, make_sa_casscf_mecp_evaluator
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.optimize import optimize_geometry
from phatpsy.sa_cpmcscf import build_sa_cpmcscf_cache, sa_cpmcscf_matvec
from phatpsy.schema import (
    ATOMIC_NUMBERS,
    AtomConfig,
    CalculationDeck,
    ControlConfig,
)
from phatpsy.vb_driver import LocalizedVBDriver, _core_shells_count, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
NO_NI2_DECK = REPO_ROOT / "examples" / "NO_Ni2_bridge_Ndown.yaml"
TS_DISS_DIAG = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_deloc_sa_deck(
    atoms: Sequence[AtomConfig],
    *,
    n_inact: int,
    n_act: int,
    weights: Sequence[float],
    target_root: Optional[int] = None,
    basis: str = "SZ",
    core_embedding: str = "all_electron",
    convergence: float = 1.0e-10,
    max_cycles: int = 300,
) -> CalculationDeck:
    all_ids = [str(a.id) for a in atoms]
    specs = [{"role": "inactive", "atoms": all_ids} for _ in range(n_inact)]
    specs += [{"role": "active", "atoms": all_ids} for _ in range(n_act)]
    ctrl = ControlConfig.localized_vb(
        basis=basis,
        method="masked_vb",
        domain_mode="bond_local",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        core_embedding=core_embedding,
        environment_embedding="none",
        vb_orbital_specs=specs,
        state_weights=list(weights),
        state_target_root=target_root,
        max_cycles=max_cycles,
        convergence=convergence,
        vb_orbital_grad_tol=convergence,
    )
    return CalculationDeck(geometry=[copy.deepcopy(a) for a in atoms], control=ctrl)


def _central_fd_sa_root_grads(
    deck: CalculationDeck,
    *,
    h: float = 1.0e-4,
    warm_orbitals=None,
    checked_coords: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Compute central FD gradients of E_SA and every SA root across ``checked_coords`` (or all free coords)."""
    drv = LocalizedVBDriver(quiet=True)
    n_atoms = len(deck.geometry)
    n_roots = len(deck.control.state_weights or [])
    g_sa = np.zeros((n_atoms, 3), dtype=float)
    g_roots = {r: np.zeros((n_atoms, 3), dtype=float) for r in range(n_roots)}
    coords_to_check = (
        list(checked_coords)
        if checked_coords is not None
        else [
            (ia, ax)
            for ia in range(n_atoms)
            if not (deck.geometry[ia].virtual or deck.geometry[ia].fixed)
            for ax in range(3)
        ]
    )
    for ia, ax in coords_to_check:
        dp = copy.deepcopy(deck)
        dm = copy.deepcopy(deck)
        dp.control.state_target_root = None
        dm.control.state_target_root = None
        dp.geometry[ia].xyz[ax] += h
        dm.geometry[ia].xyz[ax] -= h
        sp = drv.run_deck(dp, quiet=True, warm_orbitals=warm_orbitals)
        sm = drv.run_deck(dm, quiet=True, warm_orbitals=warm_orbitals)
        assert sp["converged"] and sm["converged"]
        sap = sp["state_average"]
        sam = sm["state_average"]
        g_sa[ia, ax] = (float(sap["sa_energy_ha"]) - float(sam["sa_energy_ha"])) / (2.0 * h)
        for r in range(n_roots):
            ep = float(sap["root_energies_ha"][r])
            em = float(sam["root_energies_ha"][r])
            g_roots[r][ia, ax] = (ep - em) / (2.0 * h)
    return g_sa, g_roots


def _pyscf_sa_grad_and_nac_oracle(
    deck: CalculationDeck,
    *,
    n_act: int,
    nelec_act: Tuple[int, int],
    weights: Sequence[float],
    state: Dict,
    fix_spin_ss: Optional[float] = None,
    nac_pair: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, List[np.ndarray], Optional[np.ndarray]]:
    """Build exact PySCF SA-CASSCF gradient & NAC oracle at PHATPSY's converged MOs."""
    from pyscf import ao2mo, mcscf, scf
    from pyscf.nac import sacasscf as nac_sa

    spec_list = [
        (float(ATOMIC_NUMBERS[a.element]), [float(v) for v in a.xyz], atom_basis(tuple(a.xyz), a.element, deck.control.default_basis))
        for a in deck.geometry
    ]
    ints, ctx = sto_ng_ao_integrals(spec_list, n_prim=6, return_pyscf_context=True, build_eri=True)
    try:
        nao = ints.nao
        orbs = [np.asarray(v, dtype=float) for v in state["localized_orbitals"]]
        roles = list(state["vb_roles"])
        Xi = np.column_stack([o for r, o in zip(roles, orbs) if r == "inactive"]) if "inactive" in roles else np.zeros((nao, 0))
        Xa = np.column_stack([o for r, o in zip(roles, orbs) if r == "active"])
        S = 0.5 * (ints.S + ints.S.T)
        if Xi.shape[1] > 0:
            wi, vi = np.linalg.eigh(0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T))
            Ci = Xi @ (vi @ np.diag(wi ** -0.5) @ vi.T)
            Dc = Ci @ Ci.T
            Y = Xa - Dc @ (S @ Xa)
        else:
            Ci = np.zeros((nao, 0))
            Y = Xa.copy()
        wa, va = np.linalg.eigh(0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T))
        Ca = Y @ (va @ np.diag(wa ** -0.5) @ va.T)
        C_occ = np.hstack([Ci, Ca]) if Ci.shape[1] > 0 else Ca
        # Complement virtual space (if any)
        if C_occ.shape[1] < nao:
            P_null = np.eye(nao) - C_occ @ (C_occ.T @ S)
            Q_v, _ = np.linalg.qr(P_null)
            # Filter S-independent vectors
            rem_cols = []
            for j in range(nao):
                v = P_null[:, j].copy()
                v -= C_occ @ (C_occ.T @ (S @ v))
                for u in rem_cols:
                    v -= u * float(u @ S @ v)
                nrm = float(np.sqrt(max(float(v @ S @ v), 0.0)))
                if nrm > 1.0e-6:
                    rem_cols.append(v / nrm)
                if len(rem_cols) == nao - C_occ.shape[1]:
                    break
            Cv = np.column_stack(rem_cols) if rem_cols else np.zeros((nao, 0))
            mo_phat = np.hstack([C_occ, Cv])
        else:
            mo_phat = C_occ
        mo_py = ctx.ao_map @ mo_phat

        mol = ctx.mol
        mf = scf.RHF(mol)
        mf.get_hcore = lambda *a: ctx.ao_map @ ints.h @ ctx.ao_map.T
        mf.get_ovlp = lambda *a: ctx.ao_map @ ints.S @ ctx.ao_map.T
        mf._eri = ao2mo.restore(8, np.einsum("ai,bj,ck,dl,ijkl->abcd", ctx.ao_map, ctx.ao_map, ctx.ao_map, ctx.ao_map, ints.eri, optimize=True), nao)
        mf.mo_coeff = mo_py
        mc = mcscf.CASSCF(mf, n_act, nelec_act).state_average_(list(weights))
        if fix_spin_ss is not None:
            mc.fix_spin_(ss=float(fix_spin_ss))
        elif nelec_act[0] == nelec_act[1]:
            mc.fix_spin_(ss=0.0)
        # Run exact CASCI on PHATPSY's converged MOs (no re-optimization basin hop)
        mc.mo_coeff = mo_py
        _, _, ci = mc.casci(mo_py)
        mc.ci = ci
        g_sa_obj = mc.Gradients()
        g_roots = [np.asarray(g_sa_obj.kernel(state=k, mo=mo_py, ci=ci), dtype=float) for k in range(len(weights))]
        g_sa = sum(float(w) * g for w, g in zip(weights, g_roots))
        h_nac = None
        if nac_pair is not None:
            nac_obj = nac_sa.NonAdiabaticCouplings(mc)
            h_nac = np.asarray(nac_obj.kernel(state=(nac_pair[0], nac_pair[1]), mult_ediff=True, use_etfs=True), dtype=float)
        return g_sa, g_roots, h_nac
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 1. Schema, YAML round-trip, deck_hash invariance & analytical gate
# ---------------------------------------------------------------------------


def test_state_target_root_schema_yaml_and_deck_hash_invariance(tmp_path: Path) -> None:
    dk = _make_deloc_sa_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0]),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.7, 0.3],
        target_root=1,
    )
    yml = tmp_path / "lif_sa2_root1.yaml"
    dk.to_yaml(yml)
    dk_rt = CalculationDeck.from_yaml(yml)
    assert dk_rt.control.state_target_root == 1
    assert dk_rt.control.state_weights == pytest.approx([0.7, 0.3], abs=1.0e-15)
    assert LocalizedVBDriver.has_analytical_gradient(dk_rt) is True

    # Default stripped when None (zero deck_hash drift)
    dk_none = _make_deloc_sa_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0]),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0]),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.5, 0.5],
    )
    assert "state_target_root" not in dk_none.to_dict()["control"]
    assert LocalizedVBDriver.has_analytical_gradient(dk_none) is True

    # Validation rejections
    with pytest.raises(ValueError, match="state_weights"):
        ControlConfig.localized_vb(basis="SZ", method="masked_vb", integral_backend="sto_ng", state_target_root=0)
    with pytest.raises(ValueError, match="state_target_root"):
        ControlConfig.localized_vb(basis="SZ", method="masked_vb", integral_backend="sto_ng", state_weights=[0.5, 0.5], state_target_root=2)
    with pytest.raises(ValueError, match="state_target_root"):
        ControlConfig.localized_vb(basis="SZ", method="masked_vb", integral_backend="sto_ng", state_weights=[0.5, 0.5], state_target_root=True)


# ---------------------------------------------------------------------------
# 2. Exact coupled SA-CPMCSCF Hessian symmetry & FD HVP verification
# ---------------------------------------------------------------------------


def test_sa_cpmcscf_hessian_symmetry_and_fd_hvp() -> None:
    atoms = [
        AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 1.82]),
        AtomConfig(id="H2", element="H", xyz=[1.35, 0.25, 2.75]),
    ]
    dk = _make_deloc_sa_deck(atoms, n_inact=3, n_act=4, weights=[0.6, 0.4], convergence=1.0e-10)
    # Build direct MaskedVB model on exact STO-6G ints
    spec_list = [
        (float(ATOMIC_NUMBERS[a.element]), [float(v) for v in a.xyz], atom_basis(tuple(a.xyz), a.element, "SZ"))
        for a in atoms
    ]
    ints, ctx = sto_ng_ao_integrals(spec_list, n_prim=6, return_pyscf_context=True, build_eri=True)
    try:
        st = run_localized_vb(dk, quiet=True)
        assert st["converged"] is True
        roles = list(st["vb_roles"])
        masks = [np.asarray(m, dtype=int) for m in st["vb_domain_masks"]]
        nelec = tuple(int(v) for v in st["vb_nelec_act"])
        ci_cfg = {"mode": "cas", "state_weights": [0.6, 0.4]}
        model = MaskedVB(ints, roles, masks, nelec, ci_solver_config=ci_cfg)
        x0 = model.pack([np.asarray(v, dtype=float) for v in st["localized_orbitals"]])
        opt = optimize_masked_vb(model, x0, maxiter=200, gtol=1.0e-10)
        cvs = [np.asarray(c, dtype=float) for c in st._sa_civecs]
        es = [float(e) for e in st["state_average"]["root_energies_ha"]]
        cache = build_sa_cpmcscf_cache(model, opt.x, [0.6, 0.4], cvs, es)

        # Build explicit matrix on a small system and verify exact symmetry
        n_dim = cache.n_orb + cache.n_roots * cache.n_det + len(cache.unequal_pairs)
        rng = np.random.default_rng(42)
        v1 = rng.standard_normal(n_dim)
        v2 = rng.standard_normal(n_dim)
        hv1 = sa_cpmcscf_matvec(cache, v1)
        hv2 = sa_cpmcscf_matvec(cache, v2)
        sym_err = abs(float(np.dot(v1, hv2) - np.dot(v2, hv1)))
        assert sym_err <= 1.0e-10 * max(1.0, float(np.linalg.norm(hv1)), float(np.linalg.norm(hv2)))

        # Verify pure orbital-orbital H_oo against central FD of projected gradient
        if cache.n_orb > 0:
            eps = 1.0e-6
            xi_d = rng.standard_normal(cache.n_orb)
            xi_d /= float(np.linalg.norm(xi_d))
            v_orb = np.zeros(n_dim, dtype=float)
            v_orb[:cache.n_orb] = xi_d
            hv_orb = sa_cpmcscf_matvec(cache, v_orb)[:cache.n_orb]
            # Fixed-RDM gradient FD along retracted orbital direction
            from phatpsy.sa_cpmcscf import _dG_to_xi, _orbital_grad_from_rdms, _xi_to_dX

            dXi, dXa = _xi_to_dX(cache, xi_d)
            x_opt_n = model.unpack_u(cache.ts.u_parts)
            Xi0, Xa0 = model.spaces(model.orbitals(x_opt_n))
            # Direct central FD of fixed-RDM SA energy gradient in tangent coords
            def _fixed_rdm_g(sign: float) -> np.ndarray:
                Xp_i = Xi0 + sign * eps * dXi
                Xp_a = Xa0 + sign * eps * dXa
                c_tmp = build_sa_cpmcscf_cache(
                    model, opt.x, [0.6, 0.4], cvs, es
                )
                # Override raw spaces and rebuild orbital intermediates cleanly
                from phatpsy.localized_vb import _spin_split_h
                S = cache.S
                h_a = cache.h_a
                if cache.n_inact > 0:
                    Gi = 0.5 * (Xp_i.T @ S @ Xp_i + (Xp_i.T @ S @ Xp_i).T)
                    wi, vi = np.linalg.eigh(Gi)
                    Ni = (vi * (1.0 / wi)[None, :]) @ vi.T
                    Dc = 0.5 * (Xp_i @ Ni @ Xp_i.T + (Xp_i @ Ni @ Xp_i.T).T)
                    Jc, Kc = cache.jk_fn(Dc)
                else:
                    Ni = np.zeros((0, 0))
                    Dc = np.zeros_like(S)
                    Jc = Kc = np.zeros_like(S)
                Fc = 0.5 * ((h_a + 2 * Jc - Kc) + (h_a + 2 * Jc - Kc).T)
                Y = Xp_a - Dc @ (S @ Xp_a)
                M = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
                w, V = np.linalg.eigh(M)
                sw = np.sqrt(w)
                den = (sw[:, None] * sw[None, :]) * (sw[:, None] + sw[None, :])
                Tm = (V / sw[None, :]) @ V.T
                Ca = Y @ Tm
                T3 = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, Ca, Ca, Ca, optimize=True)
                c_tmp.Xi, c_tmp.Xa, c_tmp.Dc, c_tmp.Ni = Xp_i, Xp_a, Dc, Ni
                c_tmp.Y, c_tmp.V_m, c_tmp.T_m, c_tmp.denom_loewner = Y, V, Tm, den
                c_tmp.Ca, c_tmp.Fc_a, c_tmp.Fc_b, c_tmp.Fc_avg, c_tmp.T3 = Ca, Fc, Fc, Fc, T3
                Gi_o, Ga_o = _orbital_grad_from_rdms(c_tmp, cache.dm1a_sa, cache.dm1b_sa, cache.dm2_sa, include_core=True)
                return _dG_to_xi(cache, Gi_o, Ga_o)

            hv_fd = (_fixed_rdm_g(1.0) - _fixed_rdm_g(-1.0)) / (2.0 * eps)
            assert float(np.max(np.abs(hv_orb - hv_fd))) <= 1.0e-7
    finally:
        ctx.close()


# ---------------------------------------------------------------------------
# 3. LiF SA(2) equal & unequal weights vs central FD & PySCF grad.sacasscf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights,r_bohr", [([0.5, 0.5], 3.0), ([0.7, 0.3], 3.0), ([0.5, 0.5], 6.0)])
def test_lif_sa2_analytical_gradients_vs_fd_and_pyscf_oracle(
    weights: List[float],
    r_bohr: float,
) -> None:
    atoms = [
        AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, r_bohr]),
    ]
    dk = _make_deloc_sa_deck(atoms, n_inact=5, n_act=2, weights=weights, convergence=1.0e-10)
    drv = LocalizedVBDriver(quiet=True)
    out = drv.sa_root_gradients_and_nacme(dk, roots=(0, 1), compute_nacme=False)
    st = out["state"]
    warm = st.get("localized_orbitals")

    # At stretched LiF R=6.0 Bohr, the initial C_inf_v-symmetric stationary point (-106.128 Ha)
    # is a saddle whose finite-difference perturbations break symmetry into the lower -106.173 Ha
    # open-shell basin; re-anchor on the displaced basin so FD compares identical orbital sheets.
    if r_bohr >= 5.5:
        dp_probe = copy.deepcopy(dk)
        dp_probe.geometry[0].xyz[2] += 1.0e-4
        sp_probe = drv.run_deck(dp_probe, quiet=True, warm_orbitals=warm)
        if float(sp_probe["state_average"]["sa_energy_ha"]) < float(out["sa_energy_ha"]) - 1.0e-3:
            warm = sp_probe.get("localized_orbitals")
            out = drv.sa_root_gradients_and_nacme(dk, roots=(0, 1), compute_nacme=False, warm_orbitals=warm)
            st = out["state"]
            warm = st.get("localized_orbitals")

    g_sa_fd, g_roots_fd = _central_fd_sa_root_grads(dk, h=1.0e-4, warm_orbitals=warm)
    assert float(np.max(np.abs(out["sa_gradient"] - g_sa_fd))) <= 1.0e-6
    for r in (0, 1):
        assert out["cpmcscf_diagnostics"][f"root_{r}"]["converged"] is True
        err_fd = float(np.max(np.abs(out["root_gradients"][r] - g_roots_fd[r])))
        assert err_fd <= 1.0e-6, f"LiF R={r_bohr} w={weights} root {r} FD err={err_fd:.3e}"
        # Translational invariance
        assert float(np.linalg.norm(np.sum(out["root_gradients"][r], axis=0))) <= 1.0e-10

    # Weighted sum rule: sum_K w_K g_K == g_SA
    g_sum = weights[0] * out["root_gradients"][0] + weights[1] * out["root_gradients"][1]
    assert float(np.max(np.abs(g_sum - out["sa_gradient"]))) <= 1.0e-9

    # Independent PySCF grad.sacasscf oracle (equal weights only; PySCF 2.15.1 raises
    # NotImplementedError for unequal weights in SA-CASSCF gradients)
    if max(weights) - min(weights) <= 1.0e-12:
        _, g_roots_py, _ = _pyscf_sa_grad_and_nac_oracle(
            dk, n_act=2, nelec_act=(1, 1), weights=weights, state=st
        )
        for r in (0, 1):
            err_py = float(np.max(np.abs(out["root_gradients"][r] - g_roots_py[r])))
            assert err_py <= 1.0e-5, f"LiF R={r_bohr} w={weights} root {r} PySCF err={err_py:.3e}"

    # Verify energy_and_gradient with state_target_root=1 matches batched result
    dk_t1 = copy.deepcopy(dk)
    dk_t1.control.state_target_root = 1
    st_t1, g_t1 = drv.energy_and_gradient(dk_t1, method="analytical", warm_orbitals=warm)
    assert st_t1["total_energy"] == pytest.approx(out["root_energies_ha"][1], abs=1.0e-10)
    assert float(np.max(np.abs(g_t1 - out["root_gradients"][1]))) <= 1.0e-9


# ---------------------------------------------------------------------------
# 4. Asymmetric 3D H2O SA(2) & SA(3) gradients + NACME vs FD & PySCF oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.7, 0.3], [0.5, 0.3, 0.2]])
def test_h2o_sa_analytical_gradients_and_nacme_vs_fd_and_pyscf_oracle(
    weights: List[float],
) -> None:
    atoms = [
        AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0]),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 1.82]),
        AtomConfig(id="H2", element="H", xyz=[1.35, 0.25, 2.75]),
    ]
    dk = _make_deloc_sa_deck(atoms, n_inact=3, n_act=4, weights=weights, convergence=1.0e-10)
    drv = LocalizedVBDriver(quiet=True)
    n_roots = len(weights)
    out = drv.sa_root_gradients_and_nacme(
        dk, roots=list(range(n_roots)), compute_nacme=(n_roots == 2),
    )
    st = out["state"]
    warm = st.get("localized_orbitals")

    g_sa_fd, g_roots_fd = _central_fd_sa_root_grads(dk, h=1.0e-4, warm_orbitals=warm)
    assert float(np.max(np.abs(out["sa_gradient"] - g_sa_fd))) <= 1.0e-6
    g_sum = np.zeros_like(out["sa_gradient"])
    for r in range(n_roots):
        assert out["cpmcscf_diagnostics"][f"root_{r}"]["converged"] is True
        err_fd = float(np.max(np.abs(out["root_gradients"][r] - g_roots_fd[r])))
        assert err_fd <= 1.0e-6, f"H2O w={weights} root {r} FD err={err_fd:.3e}"
        assert float(np.linalg.norm(np.sum(out["root_gradients"][r], axis=0))) <= 1.0e-10
        g_sum += weights[r] * out["root_gradients"][r]
    assert float(np.max(np.abs(g_sum - out["sa_gradient"]))) <= 1.0e-9

    # Independent PySCF grad.sacasscf & nac.sacasscf oracle (equal weights only; PySCF 2.15.1
    # raises NotImplementedError for unequal weights in SA-CASSCF gradients)
    if max(weights) - min(weights) <= 1.0e-12:
        _, g_roots_py, h_nac_py = _pyscf_sa_grad_and_nac_oracle(
            dk, n_act=4, nelec_act=(2, 2), weights=weights, state=st,
            nac_pair=((0, 1) if n_roots == 2 else None),
        )
        for r in range(n_roots):
            err_py = float(np.max(np.abs(out["root_gradients"][r] - g_roots_py[r])))
            assert err_py <= 1.0e-5, f"H2O w={weights} root {r} PySCF err={err_py:.3e}"

        if n_roots == 2 and h_nac_py is not None:
            h_01 = out["interstate_couplings"][(0, 1)]
            assert out["cpmcscf_diagnostics"]["nacme_0_1"]["converged"] is True
            assert float(np.linalg.norm(np.sum(h_01, axis=0))) <= 1.0e-10
            # Arbitrary global CI phase sign (+/- 1) between PHATPSY and PySCF eigenvectors
            err_pos = float(np.max(np.abs(h_01 - h_nac_py)))
            err_neg = float(np.max(np.abs(h_01 + h_nac_py)))
            assert min(err_pos, err_neg) <= 1.0e-5, f"H2O w={weights} h_01 PySCF err={min(err_pos, err_neg):.3e}"


# ---------------------------------------------------------------------------
# 5. Core-embedded NO/Ni2 SA(2) analytical gradients vs central FD
# ---------------------------------------------------------------------------


def test_no_ni2_embedded_sa2_analytical_gradients_vs_fd() -> None:
    with open(TS_DISS_DIAG) as fh:
        diag = json.load(fh)
    pt = next(p for p in diag["points"] if p["point_id"] == "probe3_r_3p0600")
    dk = CalculationDeck.from_yaml(NO_NI2_DECK)
    dk.geometry[2].xyz = list(pt["adsorbate_xyz_bohr"]["N1"])
    dk.geometry[3].xyz = list(pt["adsorbate_xyz_bohr"]["O1"])
    for a in dk.geometry:
        a.fixed = False
    dk.control.state_weights = [0.5, 0.5]
    dk.control.convergence = 1.0e-10
    dk.control.vb_orbital_grad_tol = 1.0e-10
    dk.control.max_cycles = 400

    drv = LocalizedVBDriver(quiet=True)
    out = drv.sa_root_gradients_and_nacme(dk, roots=(0, 1), compute_nacme=False)
    warm = out["state"].get("localized_orbitals_embedded", out["state"].get("localized_orbitals"))
    checked = [(0, 2), (1, 0), (2, 2), (3, 1)]
    g_sa_fd, g_roots_fd = _central_fd_sa_root_grads(
        dk, h=2.0e-4, warm_orbitals=warm, checked_coords=checked
    )

    err_sa = max(abs(float(out["sa_gradient"][ia, ax] - g_sa_fd[ia, ax])) for ia, ax in checked)
    assert err_sa <= 1.0e-6, f"NO/Ni2 SA FD err={err_sa:.3e}"
    g_sum = 0.5 * out["root_gradients"][0] + 0.5 * out["root_gradients"][1]
    assert float(np.max(np.abs(g_sum - out["sa_gradient"]))) <= 1.0e-8
    for r in (0, 1):
        assert out["cpmcscf_diagnostics"][f"root_{r}"]["converged"] is True
        err_fd = max(abs(float(out["root_gradients"][r][ia, ax] - g_roots_fd[r][ia, ax])) for ia, ax in checked)
        assert err_fd <= 1.0e-6, f"NO/Ni2 root {r} FD err={err_fd:.3e}"
        assert float(np.linalg.norm(np.sum(out["root_gradients"][r], axis=0))) <= 1.0e-10


# ---------------------------------------------------------------------------
# 6. Spin-resolved frozen spectator (R9a) + SA(2) analytical gradients vs FD
# ---------------------------------------------------------------------------


def test_spin_resolved_spectator_embedded_sa2_analytical_gradients_vs_fd() -> None:
    atoms = [
        AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 3.0], active=True, fixed=False),
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 5.2], active=True, fixed=False),
        AtomConfig(
            id="Ni2",
            element="Ni",
            xyz=[0.0, 0.0, 0.0],
            active=False,
            fixed=False,
            fixed_state=True,
            embedded_state="library://Ni_surface_100_fcc_SZ",
        ),
    ]
    specs = [
        {"role": "inactive", "atoms": ["N1"]},
        {"role": "inactive", "atoms": ["O1"]},
        {"role": "inactive", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
        {"role": "active", "atoms": ["N1", "O1"]},
    ]
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="custom",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        core_embedding="exact_backprojected",
        environment_embedding="exact_backprojected",
        spectator_update="frozen",
        vb_orbital_specs=specs,
        state_weights=[0.5, 0.5],
        max_cycles=300,
        convergence=1.0e-9,
        vb_orbital_grad_tol=1.0e-9,
    )
    dk = CalculationDeck(geometry=atoms, control=ctrl)
    assert LocalizedVBDriver.has_analytical_gradient(dk) is True

    drv = LocalizedVBDriver(quiet=True)
    out = drv.sa_root_gradients_and_nacme(dk, roots=(0, 1), compute_nacme=False)
    assert out["state"]["embedding_diagnostics"]["spin_resolved_spectators"] is True
    warm = out["state"].get("localized_orbitals_embedded", out["state"].get("localized_orbitals"))
    checked = [(0, 2), (1, 2), (2, 2)]
    g_sa_fd, g_roots_fd = _central_fd_sa_root_grads(
        dk, h=1.0e-4, warm_orbitals=warm, checked_coords=checked
    )

    err_sa = max(abs(float(out["sa_gradient"][ia, ax] - g_sa_fd[ia, ax])) for ia, ax in checked)
    assert err_sa <= 1.0e-6, f"Spin-resolved spectator SA FD err={err_sa:.3e}"
    assert float(np.linalg.norm(np.sum(out["sa_gradient"], axis=0))) <= 1.0e-10
    for r in (0, 1):
        assert out["cpmcscf_diagnostics"][f"root_{r}"]["converged"] is True
        err_fd = max(abs(float(out["root_gradients"][r][ia, ax] - g_roots_fd[r][ia, ax])) for ia, ax in checked)
        assert err_fd <= 1.0e-6, f"Spin-resolved spectator SA(2) root {r} FD err={err_fd:.3e}"
        assert float(np.linalg.norm(np.sum(out["root_gradients"][r], axis=0))) <= 1.0e-10


# ---------------------------------------------------------------------------
# 7. Geometry optimization on state_target_root=0 & Harvey MECP compatibility
# ---------------------------------------------------------------------------


def test_sa2_geometry_optimization_and_harvey_mecp_compatibility() -> None:
    # A. Analytical SA(2) root-0 geometry optimization on H2O (clean single minimum, 9 BFGS steps)
    dk_h2o = _make_deloc_sa_deck(
        [
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
            AtomConfig(id="H1", element="H", xyz=[0.0, 1.43, 1.11], active=True),
            AtomConfig(id="H2", element="H", xyz=[0.0, -1.43, 1.11], active=True),
        ],
        n_inact=3,
        n_act=4,
        weights=[0.5, 0.5],
        target_root=0,
        convergence=1.0e-9,
    )
    opt_res = optimize_geometry(dk_h2o, max_steps=20, grad_tol=5.0e-4, energy_tol=0.0, quiet=True)
    assert opt_res.converged is True
    assert opt_res.final_energy < opt_res.initial_energy
    assert opt_res.trajectory[-1].grad_norm <= 5.0e-4

    # B. Harvey MECP evaluator contract using single batched SA-CASSCF + SA-CPMCSCF call
    dk_mecp = _make_deloc_sa_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True, fixed=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 5.0], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.5, 0.5],
        convergence=1.0e-9,
    )
    ev = make_sa_casscf_mecp_evaluator(dk_mecp, root_i=0, root_j=1, compute_nacme=True)
    x0 = np.array([0.0, 0.0, 5.0], dtype=float)
    res_mecp = find_mecp(
        x0,
        ev,
        HarveyMECPConfig(max_iterations=3, max_step_bohr=0.25, energy_diff_tol_ha=1.0e-4, tangent_grad_tol_ha_bohr=1.0e-3),
    )
    assert res_mecp.n_iterations >= 1
    assert res_mecp.e2_ha >= res_mecp.e1_ha - 1.0e-12
    assert np.all(np.isfinite(res_mecp.g1)) and np.all(np.isfinite(res_mecp.g2))
    assert (0, 1) in ev.last_result[0]["interstate_couplings"]  # type: ignore[attr-defined]
