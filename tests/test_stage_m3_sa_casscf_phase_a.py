"""Stage M3 (SA-CASSCF Phase A) tests: fixed-weight state-averaged MaskedVB / CASSCF."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from phatpsy.localized_vb import (
    _fci_state_averaged,
    _get_fortran_fci_engine,
    cas_energy_and_gradient,
    MaskedVB,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import LocalizedVBDriver, run_localized_vb

REPO_ROOT = Path(__file__).resolve().parents[1]
EO_TS1_DECK = REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml"
NO_NI2_DECK = REPO_ROOT / "examples" / "NO_Ni2_bridge_Ndown.yaml"
TS_DISS_DIAG = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"


def _pyscf_sa_casscf_sto6g(
    atom_str: str,
    ncas: int,
    nelecas: tuple[int, int],
    weights: list[float],
    *,
    spin: int = 0,
    ss: float = 0.0,
):
    from pyscf import gto, mcscf, scf
    from phatpsy.multicenter_integrals import stewart_sto_expansion

    # Build exact Stewart STO-6G basis matching PHATPSY SZ
    from phatpsy.localized_vb import atom_basis
    from phatpsy.schema import ATOMIC_NUMBERS

    atoms = []
    basis_dict = {}
    for idx, part in enumerate(atom_str.split(";")):
        toks = part.strip().split()
        sym = toks[0]
        xyz = [float(toks[1]), float(toks[2]), float(toks[3])]
        lbl = f"{sym}@{idx + 1}"
        atoms.append([lbl, xyz])
        stos = atom_basis(xyz, sym, "SZ")
        seen = {}
        order = []
        for f in stos:
            key = (int(f.n), int(f.l), round(float(f.zeta), 12))
            if key not in seen:
                seen[key] = f
                order.append(key)
        order.sort(key=lambda k: k[1])
        blist = []
        for key in order:
            f0 = seen[key]
            a0, c0 = stewart_sto_expansion(int(f0.n), int(f0.l), n_prim=6)
            exps = a0 * (float(f0.zeta) ** 2)
            blist.append([int(f0.l)] + [[float(e), float(c)] for e, c in zip(exps, c0)])
        basis_dict[lbl] = blist

    mol = gto.Mole()
    mol.unit = "Bohr"
    mol.cart = False
    mol.charge = 0
    mol.spin = int(spin)
    mol.verbose = 0
    mol.atom = atoms
    mol.basis = basis_dict
    mol.build(dump_input=False, parse_arg=False)

    mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1.0e-12
    mf.kernel()
    mc = mcscf.CASSCF(mf, ncas, nelecas).state_average_(weights)
    mc.fix_spin_(shift=0.5, ss=ss)
    mc.conv_tol = 1.0e-12
    mc.conv_tol_grad = 1.0e-9
    mc.max_cycle_macro = 120
    mc.kernel()
    return mc, mol


def _make_deloc_deck(atoms: list[AtomConfig], n_inact: int, n_act: int, weights: list[float], net_spin: int = 0) -> CalculationDeck:
    specs = [{"role": "inactive", "atoms": [a.id for a in atoms]} for _ in range(n_inact)]
    specs += [{"role": "active", "atoms": [a.id for a in atoms]} for _ in range(n_act)]
    ctrl = ControlConfig.localized_vb(
        basis="SZ",
        method="masked_vb",
        domain_mode="delocalized",
        vb_wavefunction="cas",
        core_embedding="all_electron",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=specs,
        state_weights=weights,
        max_cycles=300,
        convergence=1.0e-9,
    )
    return CalculationDeck(geometry=atoms, net_spin=net_spin, control=ctrl)


# ---------------------------------------------------------------------------
# 1. Schema validation, YAML round-trip, deck_hash invariance, gradient gate
# ---------------------------------------------------------------------------


def test_state_weights_schema_validation_yaml_roundtrip_and_deck_hash_invariance(tmp_path: Path) -> None:
    # Normalization
    c = ControlConfig.localized_vb(basis="SZ", method="masked_vb", state_weights=[1, 3])
    assert c.state_weights == pytest.approx([0.25, 0.75], abs=1.0e-15)

    # Validation errors
    for bad in ([], [-0.5, 1.5], [0.0, 0.0], [True, False], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            ControlConfig(state_weights=bad)
    with pytest.raises(ValueError, match="vb_ci_state_average_degeneracy"):
        ControlConfig(state_weights=[0.5, 0.5], vb_ci_state_average_degeneracy=True)
    with pytest.raises(ValueError, match="vb_ci_mode='cas'"):
        ControlConfig(state_weights=[0.5, 0.5], vb_ci_mode="restricted_config")
    with pytest.raises(ValueError, match="entangled_bath"):
        ControlConfig(state_weights=[0.5, 0.5], entangled_bath="oh_6orb")

    # YAML round-trip
    dk = _make_deloc_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.7, 0.3],
    )
    yml_path = tmp_path / "lif_sa2.yaml"
    dk.to_yaml(yml_path)
    dk_rt = CalculationDeck.from_yaml(yml_path)
    assert dk_rt.control.state_weights == pytest.approx([0.7, 0.3], abs=1.0e-15)

    # Deck hash invariance when state_weights is None (default stripped in to_dict)
    dk_none = CalculationDeck(
        geometry=[AtomConfig(id="H1", element="H", xyz=[0.0, 0.0, 0.0]), AtomConfig(id="H2", element="H", xyz=[0.0, 0.0, 1.4])],
        control=ControlConfig.localized_vb(basis="SZ", method="masked_vb", integral_backend="sto_ng", core_embedding="all_electron"),
    )
    assert "state_weights" not in dk_none.to_dict()["control"]
    assert dk_none.control.state_weights is None

    # Analytical gradient gate: True for both multi-root SA-CASSCF (Stage M5 SA-CPMCSCF) and [1.0]
    assert LocalizedVBDriver.has_analytical_gradient(dk) is True
    dk_one = copy.deepcopy(dk)
    dk_one.control.state_weights = [1.0]
    assert LocalizedVBDriver.has_analytical_gradient(dk_one) is True


# ---------------------------------------------------------------------------
# 2. Exact PySCF SA-CASSCF oracle parity: LiF, H2O, N2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights", [[0.5, 0.5], [0.7, 0.3]])
def test_lif_sa2_cas22_exact_pyscf_oracle_parity(weights: list[float]) -> None:
    r_bohr = 3.0
    mc_ref, _ = _pyscf_sa_casscf_sto6g(f"Li 0 0 0; F 0 0 {r_bohr}", 2, (1, 1), weights)
    dk = _make_deloc_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, r_bohr], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=weights,
    )
    res = run_localized_vb(dk, quiet=True)
    assert res["converged"] is True
    sa = res["state_average"]
    assert sa["n_roots"] == 2
    assert sa["weights"] == pytest.approx(weights, abs=1.0e-12)
    assert abs(float(res["total_energy"]) - float(mc_ref.e_tot)) <= 1.0e-8
    for r in range(2):
        assert abs(float(sa["root_energies_ha"][r]) - float(mc_ref.e_states[r])) <= 1.0e-8
        rm = sa["roots"][r]
        assert rm["s_squared"] <= 1.0e-10
        assert len(rm["active_natural_occupations"]) == 2
        assert len(rm["dominant_determinants"]) >= 1
        assert set(rm["atom_lowdin_spins"].keys()) == {"Li1", "F1"}
        assert set(rm["atom_net_charges"].keys()) == {"Li1", "F1"}
    # Weighted sum of per-root net charges matches SA net charges
    for aid in ("Li1", "F1"):
        q_wsum = sum(float(sa["roots"][r]["weight"]) * float(sa["roots"][r]["atom_net_charges"][aid]) for r in range(2))
        assert q_wsum == pytest.approx(float(res["net_charges"][aid]), abs=1.0e-10)
    # Live _sa_civecs attached for Stage M4
    assert len(getattr(res, "_sa_civecs")) == 2


def test_h2o_and_n2_sa2_exact_pyscf_oracle_parity() -> None:
    # H2O SA(2)-CAS(4,4): deterministic PySCF stationary-point oracle (minimal SZ H2O has
    # 7 AOs, 0 virtuals, and two valid orbital basins at -75.498357 / -75.487316 Ha)
    from pyscf import mcscf, scf
    from phatpsy.localized_vb import atom_basis

    oh = 1.81
    ang = math.radians(104.5)
    hx = oh * math.sin(ang)
    hz = oh * math.cos(ang)
    dk_h2o = _make_deloc_deck(
        [
            AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="H1", element="H", xyz=[oh, 0.0, 0.0], active=True),
            AtomConfig(id="H2", element="H", xyz=[hz, 0.0, hx], active=True),
        ],
        n_inact=3,
        n_act=4,
        weights=[0.5, 0.5],
    )
    res_h2o = run_localized_vb(dk_h2o, quiet=True)
    assert res_h2o["converged"] is True
    _, ctx_h2o = sto_ng_ao_integrals(
        [
            (8.0, [0.0, 0.0, 0.0], atom_basis((0.0, 0.0, 0.0), "O", "SZ")),
            (1.0, [oh, 0.0, 0.0], atom_basis((oh, 0.0, 0.0), "H", "SZ")),
            (1.0, [hz, 0.0, hx], atom_basis((hz, 0.0, hx), "H", "SZ")),
        ],
        n_prim=6,
        return_pyscf_context=True,
    )
    try:
        mo_py_h2o = ctx_h2o.ao_map @ np.asarray(res_h2o["localized_orbitals"], dtype=float).T
        mf_h2o = scf.RHF(ctx_h2o.mol)
        mf_h2o.conv_tol = 1.0e-13
        mf_h2o.kernel()
        mc_h2o = mcscf.CASSCF(mf_h2o, 4, (2, 2)).state_average_([0.5, 0.5])
        mc_h2o.fix_spin_(shift=0.5, ss=0.0)
        e_tot_py, _, fcivec_py = mc_h2o.casci(mo_py_h2o)
        mc_h2o.mo_coeff = mo_py_h2o
        mc_h2o.ci = fcivec_py
        g_py = mc_h2o.get_grad()
    finally:
        ctx_h2o.close()
    assert abs(float(res_h2o["total_energy"]) - float(e_tot_py)) <= 1.0e-9
    for r in range(2):
        assert abs(float(res_h2o["state_average"]["root_energies_ha"][r]) - float(mc_h2o.e_states[r])) <= 1.0e-9
    assert float(np.linalg.norm(g_py)) <= 1.0e-6

    # N2 SA(2)-CAS(6,6)
    r_n2 = 2.07
    mc_n2, _ = _pyscf_sa_casscf_sto6g(f"N 0 0 0; N 0 0 {r_n2}", 6, (3, 3), [0.5, 0.5])
    dk_n2 = _make_deloc_deck(
        [
            AtomConfig(id="N1", element="N", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="N2", element="N", xyz=[0.0, 0.0, r_n2], active=True),
        ],
        n_inact=4,
        n_act=6,
        weights=[0.5, 0.5],
    )
    res_n2 = run_localized_vb(dk_n2, quiet=True)
    assert res_n2["converged"] is True
    assert abs(float(res_n2["total_energy"]) - float(mc_n2.e_tot)) <= 1.0e-8
    for r in range(2):
        assert abs(float(res_n2["state_average"]["root_energies_ha"][r]) - float(mc_n2.e_states[r])) <= 1.0e-8


# ---------------------------------------------------------------------------
# 3. Direct orbital gradient FD check (spin-symmetric + spin-split) & 1-hop
# ---------------------------------------------------------------------------


def test_sa2_orbital_gradient_fd_spin_symmetric_and_level_s1_spin_split_and_1hop() -> None:
    from phatpsy.localized_vb import atom_basis
    from phatpsy.embedding import EmbeddedAOIntegrals

    # (a) Spin-symmetric & Level S1 spin-split FD check on H2O SA(2)-CAS(4,4)
    oh = 1.81
    ang = math.radians(104.5)
    b_o = atom_basis((0.0, 0.0, 0.0), "O", "SZ")
    b_h1 = atom_basis((oh, 0.0, 0.0), "H", "SZ")
    b_h2 = atom_basis((oh * math.cos(ang), 0.0, oh * math.sin(ang)), "H", "SZ")
    ints = sto_ng_ao_integrals([(8.0, [0.0, 0.0, 0.0], b_o), (1.0, [oh, 0.0, 0.0], b_h1), (1.0, [oh * math.cos(ang), 0.0, oh * math.sin(ang)], b_h2)], n_prim=6)

    rng = np.random.default_rng(19)
    n = ints.nao
    Q, _ = np.linalg.qr(rng.standard_normal((n, 7)))
    Xi = Q[:, :3].copy()
    Xa = Q[:, 3:7].copy()
    cfg = {"mode": "cas", "state_weights": [0.6, 0.4]}
    eps = 1.0e-5

    for label, use_split in (("spin_sym", False), ("spin_split", True)):
        if use_split:
            P = rng.standard_normal((n, n))
            P = 0.02 * (P + P.T)
            ints_use = EmbeddedAOIntegrals(
                basis=ints.basis,
                atom_of=ints.atom_of,
                S=ints.S,
                h=ints.h,
                eri=ints.eri,
                vnn=float(ints.vnn),
                h_alpha=ints.h + P,
                h_beta=ints.h - P,
            )
        else:
            ints_use = ints
        _, g_xi, g_xa = cas_energy_and_gradient(Xi, Xa, ints_use, (2, 2), ci_solver_config=cfg)
        for mat, g_ana, is_xi in ((Xi, g_xi, True), (Xa, g_xa, False)):
            for i, j in ((0, 0), (2, 1), (4, 2)):
                if j >= mat.shape[1]:
                    continue
                mp = mat.copy(); mm = mat.copy()
                mp[i, j] += eps; mm[i, j] -= eps
                if is_xi:
                    ep, _, _ = cas_energy_and_gradient(mp, Xa, ints_use, (2, 2), ci_solver_config=cfg)
                    em, _, _ = cas_energy_and_gradient(mm, Xa, ints_use, (2, 2), ci_solver_config=cfg)
                else:
                    ep, _, _ = cas_energy_and_gradient(Xi, mp, ints_use, (2, 2), ci_solver_config=cfg)
                    em, _, _ = cas_energy_and_gradient(Xi, mm, ints_use, (2, 2), ci_solver_config=cfg)
                fd = (ep - em) / (2.0 * eps)
                assert abs(float(g_ana[i, j]) - fd) <= 1.0e-6, (
                    f"{label} ({'Xi' if is_xi else 'Xa'})[{i},{j}]: ana={g_ana[i,j]:.8f} fd={fd:.8f}"
                )

    # (b) mask_hops=1 variational lowering on LiF SA(2)
    atoms_lif = [
        AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
        AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
    ]
    specs_0 = [
        {"role": "inactive", "atoms": ["Li1"]},
        {"role": "inactive", "atoms": ["F1"]},
        {"role": "inactive", "atoms": ["F1"]},
        {"role": "inactive", "atoms": ["F1"]},
        {"role": "inactive", "atoms": ["F1"]},
        {"role": "active", "atoms": ["Li1"]},
        {"role": "active", "atoms": ["F1"]},
    ]
    c0 = ControlConfig.localized_vb(
        basis="SZ", method="masked_vb", domain_mode="custom", vb_wavefunction="cas",
        core_embedding="all_electron", environment_embedding="none", integral_backend="sto_ng",
        vb_orbital_specs=specs_0, state_weights=[0.5, 0.5], mask_hops=0, max_cycles=200, convergence=1.0e-8,
    )
    c1 = copy.deepcopy(c0)
    c1.mask_hops = 1
    r0 = run_localized_vb(CalculationDeck(geometry=atoms_lif, net_spin=0, control=c0), quiet=True)
    r1 = run_localized_vb(CalculationDeck(geometry=copy.deepcopy(atoms_lif), net_spin=0, control=c1), quiet=True)
    assert r0["converged"] is True and r1["converged"] is True
    assert float(r1["total_energy"]) <= float(r0["total_energy"]) + 1.0e-8


# ---------------------------------------------------------------------------
# 4. Fortran fci_apply_h_act_sym parity & multi-root Ritz warm-start
# ---------------------------------------------------------------------------


def test_sa2_fortran_fci_apply_h_act_sym_parity_and_ritz_warm_start() -> None:
    rng = np.random.default_rng(11)
    nact, na_el, nb_el = 6, 3, 3
    A = rng.standard_normal((nact, nact))
    h1 = 0.5 * (A + A.T)
    T = rng.standard_normal((nact, nact, nact, nact))
    eri = 0.125 * (
        T + T.transpose(1, 0, 2, 3) + T.transpose(0, 1, 3, 2) + T.transpose(1, 0, 3, 2)
        + T.transpose(2, 3, 0, 1) + T.transpose(3, 2, 0, 1) + T.transpose(2, 3, 1, 0) + T.transpose(3, 2, 1, 0)
    )
    # Force Davidson path (fortran_det_threshold=100) to compare Fortran vs PySCF
    eng = _get_fortran_fci_engine(nact, (na_el, nb_el))
    e_py, cvs_py, es_py, s2_py = _fci_state_averaged(
        h1, eri, nact, (na_el, nb_el), 0.0, [0.6, 0.4], use_fortran=False, fortran_det_threshold=100
    )
    if eng is not None:
        e_f, cvs_f, es_f, s2_f = _fci_state_averaged(
            h1, eri, nact, (na_el, nb_el), 0.0, [0.6, 0.4], use_fortran=True, fortran_det_threshold=100
        )
        assert abs(e_f - e_py) <= 1.0e-11
        for r in range(2):
            assert abs(es_f[r] - es_py[r]) <= 1.0e-11
            assert abs(s2_f[r] - s2_py[r]) <= 1.0e-10
            assert abs(float(np.sum(cvs_f[r] * cvs_py[r]))) >= 1.0 - 1.0e-10

    # Exercise num_dets > 512 (lib.davidson1 branch): nact=7, (3,3) -> 35*35 = 1225 dets
    nact7 = 7
    A7 = rng.standard_normal((nact7, nact7))
    h1_7 = 0.5 * (A7 + A7.T)
    T7 = rng.standard_normal((nact7, nact7, nact7, nact7))
    eri7 = 0.125 * (
        T7 + T7.transpose(1, 0, 2, 3) + T7.transpose(0, 1, 3, 2) + T7.transpose(1, 0, 3, 2)
        + T7.transpose(2, 3, 0, 1) + T7.transpose(3, 2, 0, 1) + T7.transpose(2, 3, 1, 0) + T7.transpose(3, 2, 1, 0)
    )
    eng7 = _get_fortran_fci_engine(nact7, (3, 3))
    e7_py, cvs7_py, es7_py, s27_py = _fci_state_averaged(
        h1_7, eri7, nact7, (3, 3), 0.0, [0.6, 0.4],
        use_fortran=False, fortran_det_threshold=512, conv_tol=1.0e-12,
    )
    if eng7 is not None:
        e7_f, cvs7_f, es7_f, s27_f = _fci_state_averaged(
            h1_7, eri7, nact7, (3, 3), 0.0, [0.6, 0.4],
            use_fortran=True, fortran_det_threshold=512, conv_tol=1.0e-12,
        )
        assert abs(e7_f - e7_py) <= 1.0e-11
        for r in range(2):
            assert abs(es7_f[r] - es7_py[r]) <= 1.0e-11
            assert abs(s27_f[r] - s27_py[r]) <= 1.0e-10
            assert abs(float(np.sum(cvs7_f[r] * cvs7_py[r]))) >= 1.0 - 1.0e-10
        # Warm-started call on the lib.davidson1 branch
        e7_w, cvs7_w, es7_w, s27_w = _fci_state_averaged(
            h1_7, eri7, nact7, (3, 3), 0.0, [0.6, 0.4],
            ci0_list_guess=cvs7_f, use_fortran=True, fortran_det_threshold=512, conv_tol=1.0e-12,
        )
        assert abs(e7_w - e7_py) <= 1.0e-11
        for r in range(2):
            assert abs(es7_w[r] - es7_py[r]) <= 1.0e-11
            assert abs(s27_w[r] - s27_py[r]) <= 1.0e-10
            assert abs(float(np.sum(cvs7_w[r] * cvs7_py[r]))) >= 1.0 - 1.0e-10

    # Verify multi-root Ritz warm-start persists list of N vectors in ci_state[0]
    dk = _make_deloc_deck(
        [
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, 3.0], active=True),
        ],
        n_inact=5,
        n_act=2,
        weights=[0.5, 0.5],
    )
    ints = sto_ng_ao_integrals(
        [(3.0, [0.0, 0.0, 0.0], __import__("phatpsy.localized_vb", fromlist=["atom_basis"]).atom_basis((0.0, 0.0, 0.0), "Li", "SZ")),
         (9.0, [0.0, 0.0, 3.0], __import__("phatpsy.localized_vb", fromlist=["atom_basis"]).atom_basis((0.0, 0.0, 3.0), "F", "SZ"))],
        n_prim=6,
    )
    roles = ["inactive"] * 5 + ["active"] * 2
    masks = [np.arange(ints.nao) for _ in range(7)]
    mdl = MaskedVB(ints, roles, masks, (1, 1), ci_solver_config={"mode": "cas", "state_weights": [0.5, 0.5]})
    Q, _ = np.linalg.qr(rng.standard_normal((ints.nao, 7)))
    x0 = mdl.pack([Q[:, k] for k in range(7)])
    ci_state = [None]
    res_opt = mdl.optimize(x0, maxiter=50, gtol=1.0e-8, ci_state=ci_state)
    assert res_opt.success is True
    assert isinstance(ci_state[0], list) and len(ci_state[0]) == 2


# ---------------------------------------------------------------------------
# 5. Smooth SA(2) scans on EO -> AA TS1 and NO/Ni2 TS_diss ridge
# ---------------------------------------------------------------------------


def test_eo_to_aa_ts1_and_no_ni_ts_diss_smooth_sa2_scans() -> None:
    # Scan A: EO -> AA TS1 C1-O1 stretch (4.20 .. 4.65 Bohr, SZ/STO-6G)
    base_ts1 = CalculationDeck.from_yaml(EO_TS1_DECK)
    base_ts1.control.integral_backend = "sto_ng"
    base_ts1.control.sto_ng_primitives = 6
    base_ts1.control.core_embedding = "all_electron"
    base_ts1.control.environment_embedding = "none"
    base_ts1.control.state_weights = [0.5, 0.5]
    base_ts1.control.max_cycles = 250
    base_ts1.control.convergence = 1.0e-7
    c1_xyz = np.asarray(base_ts1.geometry[0].xyz, dtype=float)
    o1_xyz = np.asarray(base_ts1.geometry[2].xyz, dtype=float)
    u_co = (o1_xyz - c1_xyz) / np.linalg.norm(o1_xyz - c1_xyz)

    ts1_e_sa = []
    ts1_e0 = []
    ts1_e1 = []
    warm_ts1 = None
    for r_co in (4.20, 4.35, 4.45, 4.55, 4.65):
        dk_p = copy.deepcopy(base_ts1)
        dk_p.geometry[2].xyz = (c1_xyz + r_co * u_co).tolist()
        res_p = run_localized_vb(dk_p, quiet=True, warm_orbitals=warm_ts1)
        assert res_p["converged"] is True, f"TS1 SA(2) did not converge at r_co={r_co}"
        warm_ts1 = res_p.get("localized_orbitals_embedded", res_p.get("localized_orbitals"))
        sa_p = res_p["state_average"]
        assert sa_p["root_energies_ha"][0] <= sa_p["root_energies_ha"][1]
        assert all(rm["s_squared"] <= 1.0e-8 for rm in sa_p["roots"])
        ts1_e_sa.append(float(res_p["total_energy"]))
        ts1_e0.append(float(sa_p["root_energies_ha"][0]))
        ts1_e1.append(float(sa_p["root_energies_ha"][1]))
    # Smoothness check: no discontinuous sheet jump (> 0.05 Ha between 0.10-0.15 Bohr steps)
    assert max(abs(ts1_e_sa[i + 1] - ts1_e_sa[i]) for i in range(len(ts1_e_sa) - 1)) < 0.05
    assert max(abs(ts1_e0[i + 1] - ts1_e0[i]) for i in range(len(ts1_e0) - 1)) < 0.05

    # Scan B: NO/Ni2 TS_diss 4-point avoided-crossing bracket (exact geometries from ts_diss_diagnostic.json;
    # projecting hollow-site slab path onto (+/-2.355, 0, 0) bridge dimer approaches d(N,Ni1)=1.854 Bohr wall)
    with open(TS_DISS_DIAG) as fh:
        diag = json.load(fh)
    base_no = CalculationDeck.from_yaml(NO_NI2_DECK)
    base_no.control.state_weights = [0.5, 0.5]
    base_no.control.max_cycles = 250
    base_no.control.convergence = 1.0e-7

    key_ids = ("idpp_image_1", "idpp_image_2", "probe3_r_3p0600", "probe3_r_3p1500")
    gaps_ev = {}
    warm_no = None
    for pt in diag["points"]:
        if pt["point_id"] not in key_ids:
            continue
        dk_n = copy.deepcopy(base_no)
        dk_n.geometry[2].xyz = list(pt["adsorbate_xyz_bohr"]["N1"])
        dk_n.geometry[3].xyz = list(pt["adsorbate_xyz_bohr"]["O1"])
        res_n = run_localized_vb(dk_n, quiet=True, warm_orbitals=warm_no)
        assert res_n["converged"] is True, f"NO/Ni2 SA(2) did not converge at {pt['point_id']}"
        warm_no = res_n.get("localized_orbitals_embedded", res_n.get("localized_orbitals"))
        sa_n = res_n["state_average"]
        e0_n = float(sa_n["root_energies_ha"][0])
        e1_n = float(sa_n["root_energies_ha"][1])
        assert e0_n <= e1_n
        assert all(abs(rm["s_squared"] - 3.75) <= 1.0e-6 for rm in sa_n["roots"])
        gaps_ev[pt["point_id"]] = (e1_n - e0_n) * 27.211386245988
    assert 0.0 < gaps_ev["idpp_image_2"] < 1.0
    assert gaps_ev["idpp_image_2"] < gaps_ev["idpp_image_1"]
    assert gaps_ev["idpp_image_2"] < gaps_ev["probe3_r_3p1500"]


def test_isolated_ni_atomic_seed_is_canonical_and_nondegenerate() -> None:
    """Verify isolated Ni seed breaks SO(3) 3d degeneracy canonically (t2g inactive, e_g active)."""
    from phatpsy.localized_vb import atom_basis
    from phatpsy.vb_driver import _ATOMIC_NI_SEED_CACHE, _build_setup_from_orbital_specs

    dk = CalculationDeck.from_yaml(NO_NI2_DECK)
    b_ni = atom_basis((0.0, 0.0, 0.0), "Ni", "SZ")
    ni_key = (
        tuple((int(f.n), int(f.l), int(f.m), round(float(f.zeta), 8)) for f in b_ni),
        int(dk.control.sto_ng_primitives),
    )
    _ATOMIC_NI_SEED_CACHE.pop(ni_key, None)

    ni_specs = [
        {"role": "inactive", "atoms": ["Ni1"]},
        {"role": "inactive", "atoms": ["Ni1"]},
        {"role": "inactive", "atoms": ["Ni1"]},
        {"role": "inactive", "atoms": ["Ni1"]},
        {"role": "active", "atoms": ["Ni1"]},
        {"role": "active", "atoms": ["Ni1"]},
    ]
    fi_ni = sto_ng_ao_integrals([(28.0, [0.0, 0.0, 0.0], b_ni)], n_prim=int(dk.control.sto_ng_primitives))
    _build_setup_from_orbital_specs(
        [dk.geometry[0]],
        fi_ni,
        ni_specs,
        core_embedding="exact_backprojected",
        net_spin_override=2,
        charge=0,
        sto_ng_primitives=int(dk.control.sto_ng_primitives),
    )

    assert ni_key in _ATOMIC_NI_SEED_CACHE
    C_ni = _ATOMIC_NI_SEED_CACHE[ni_key]
    expected_m = {1: -2, 2: -1, 3: 1, 4: 0, 5: 2}
    for col, m_exp in expected_m.items():
        vec = C_ni[:, col]
        w_m = float(sum(vec[i] ** 2 for i, f in enumerate(b_ni) if int(f.l) == 2 and int(f.m) == m_exp))
        assert w_m > 0.999999, f"col {col} expected pure 3d m={m_exp}, got weight {w_m}"
        lead = int(np.argmax(np.abs(vec)))
        assert vec[lead] > 0.0
