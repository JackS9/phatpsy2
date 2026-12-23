"""
Stage 3 Acceptance Gate Tests for Masked Orbital Optimization.

Verifies ROADMAP Acceptance Criteria 1 (seed independence) and 2 (variational lowering,
reported) across the baseline diatomic (equilibrium R_e and stretched 1.5 R_e) and
polyatomic (bent H2O, ethylene oxide C2H4O) model systems under restricted domains
(strict_1c, bond_local, and examples/EO_localized_vb.yaml).

Three distinct seed families are tested inside identical masks M_p:
  - Seed Family A: default MO-projected / bond-vector seeds (_build_general_vb_setup)
  - Seed Family B: isolated bare-atom one-center eigenfunctions/hybrids (zero molecular RHF)
  - Seed Family C: deterministic symmetry-preserving intra-domain orthogonal rotation
    exp(kappa_dom) (||kappa_dom||_inf = 0.30 rad) applied to Seed Family A.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh, expm

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.localized_vb import MaskedVB, atom_basis, cas_rdm1_and_natural_orbitals
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.presets import apply_preset
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import LocalizedVBDriver, _atomic_num, _build_general_vb_setup

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_sto6g_integrals(active_atoms, basis_name: str):
    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, basis_name),
        )
        for a in active_atoms
    ]
    return sto_ng_ao_integrals(specs, n_prim=6)


def _build_seed_b_bare_atom(atoms, ints, roles, masks, x0_a, tilt_rad: float = 0.35):
    """Seed Family B: strictly one-center bare-atom eigenfunctions/hybrids (zero molecular RHF).

    Diagonalizes each atom's isolated one-center (h_AA, S_AA) block, projects each orbital
    onto its dominant atom's bare-atom basis (zero neighbor-atom amplitude), and applies a
    deterministic intra-atom hybrid tilt on active valence orbitals so Seed B starts at a
    genuinely distinct CASCI energy even in strict_1c or minimal-basis domains.
    """
    S = ints.S
    h = ints.h
    nao = ints.nao
    atom_evecs = {}
    for ia in range(len(atoms)):
        idx = np.where(ints.atom_of == ia)[0]
        h_aa = 0.5 * (h[np.ix_(idx, idx)] + h[np.ix_(idx, idx)].T)
        s_aa = 0.5 * (S[np.ix_(idx, idx)] + S[np.ix_(idx, idx)].T)
        _, vecs = eigh(h_aa, s_aa)
        atom_evecs[ia] = (idx, vecs)

    seed_b = []
    for p, (orb_a, mask) in enumerate(zip(x0_a, masks)):
        weights = {}
        for ia in np.unique(ints.atom_of[mask]):
            idx_a = np.where(ints.atom_of == ia)[0]
            sub = orb_a[idx_a]
            weights[int(ia)] = float(sub @ S[np.ix_(idx_a, idx_a)] @ sub)
        dom_ia = max(weights, key=weights.get)
        idx_a, vecs_a = atom_evecs[dom_ia]
        s_aa = S[np.ix_(idx_a, idx_a)]
        c_bare = vecs_a.T @ (s_aa @ orb_a[idx_a])

        if roles[p] == "active" and vecs_a.shape[1] >= 2:
            active_idx = [j for j in range(vecs_a.shape[1]) if abs(c_bare[j]) > 1.0e-4]
            if len(active_idx) >= 2:
                i0, i1 = active_idx[0], active_idx[1]
            else:
                i0 = int(np.argmax(np.abs(c_bare)))
                i1 = 1 if i0 == 0 else (i0 - 1)
            th = tilt_rad if (p % 2 == 0) else -tilt_rad
            c0, c1 = c_bare[i0], c_bare[i1]
            c_bare[i0] = np.cos(th) * c0 - np.sin(th) * c1
            c_bare[i1] = np.sin(th) * c0 + np.cos(th) * c1

        v_1c = np.zeros(nao, dtype=float)
        v_1c[idx_a] = vecs_a @ c_bare
        nrm = float(np.sqrt(max(float(v_1c @ S @ v_1c), 1.0e-18)))
        seed_b.append(v_1c / nrm)
    return seed_b


def _build_seed_c_rotated(model: MaskedVB, x0_a_vec: np.ndarray, amp: float = 0.30, seed: int = 1234):
    """Seed Family C: deterministic symmetry-preserving intra-domain orthogonal rotation
    exp(kappa_dom) with ||kappa_dom||_inf == amp applied to Seed Family A."""
    rng = np.random.default_rng(seed)
    _, _, F_list, _ = model.domain_bases()
    ts = model.horizontal_tangent_space(x0_a_vec)
    if ts.total_dim == 0:
        return x0_a_vec.copy()
    S = model._metric()
    coords = np.array([f.center for f in model.ints.basis], dtype=float)
    is_linear_z = bool(np.max(np.abs(coords[:, :2])) < 1.0e-6)
    m_vals = np.array([int(f.m) for f in model.ints.basis], dtype=int)

    u_new_parts = []
    for up, Q_T, Fp in zip(ts.u_parts, ts.Q_T_list, F_list):
        if Q_T.shape[1] == 0:
            u_new_parts.append(up.copy())
            continue
        v0 = Fp @ up
        if is_linear_z:
            m_dom = int(m_vals[int(np.argmax(np.abs(v0)))])
            mask_m = m_vals == m_dom
            T_ao = Fp @ Q_T
            T_ao_m = np.where(mask_m[:, None], T_ao, 0.0)
            T_u_m = Q_T @ (Q_T.T @ (Fp.T @ (S @ T_ao_m)))
            w = rng.uniform(-1.0, 1.0, size=T_u_m.shape[1])
            v_t = T_u_m @ w
        else:
            w = rng.uniform(-1.0, 1.0, size=Q_T.shape[1])
            v_t = Q_T @ w
        v_nrm = float(np.linalg.norm(v_t))
        if v_nrm < 1.0e-10:
            u_new_parts.append(up.copy())
            continue
        v_t = v_t / v_nrm
        K = np.outer(v_t, up) - np.outer(up, v_t)
        K_max = float(np.max(np.abs(K)))
        if K_max > 1.0e-12:
            K = K * min(amp / K_max, amp)
        u_rot = expm(K) @ up
        u_rot /= float(np.linalg.norm(u_rot))
        u_new_parts.append(u_rot)
    return model.unpack_u(u_new_parts)


def _assert_seed_independence_and_lowering(
    name: str,
    atoms,
    ints,
    mode: str,
    *,
    maxiter: int = 300,
    gtol: float = 1.0e-6,
):
    roles, masks, nelec_act, x0_a = _build_general_vb_setup(
        atoms, ints, mode, "all_electron", 0, 0, sto_ng_primitives=6
    )
    model = MaskedVB(ints, roles, masks, nelec_act)
    xa = model.pack(x0_a)
    xb = model.pack(_build_seed_b_bare_atom(atoms, ints, roles, masks, x0_a))
    xc = _build_seed_c_rotated(model, xa, amp=0.30, seed=1234)

    ra = model.optimize(xa, maxiter=maxiter, gtol=gtol)
    rb = model.optimize(xb, maxiter=maxiter, gtol=gtol)
    rc = model.optimize(xc, maxiter=maxiter, gtol=gtol)

    assert ra.success, f"{name} ({mode}) Seed A failed: {ra.message}"
    assert rb.success, f"{name} ({mode}) Seed B failed: {rb.message}"
    assert rc.success, f"{name} ({mode}) Seed C failed: {rc.message}"

    # Anti-triviality: distinct seeds start at genuinely different CASCI energies
    assert abs(ra.seed_energy - rb.seed_energy) > 1.0e-4, (
        f"{name} ({mode}): Seed A and Seed B started too close ({abs(ra.seed_energy - rb.seed_energy):.3e} Ha)"
    )
    assert abs(ra.seed_energy - rc.seed_energy) > 1.0e-4, (
        f"{name} ({mode}): Seed A and Seed C started too close ({abs(ra.seed_energy - rc.seed_energy):.3e} Ha)"
    )

    # ROADMAP Criterion 2: variational lowering on every run
    for label, res in (("A", ra), ("B", rb), ("C", rc)):
        assert res.fun <= res.seed_energy + 1.0e-12, (
            f"{name} ({mode}) Seed {label}: E_opt ({res.fun:.10f}) > E_seed ({res.seed_energy:.10f})"
        )

    # ROADMAP Criterion 1: seed independence (< 1e-6 Ha energy, < 1e-4 Frobenius 1-RDM)
    assert abs(ra.fun - rb.fun) < 1.0e-6, (
        f"{name} ({mode}): |E_opt(A) - E_opt(B)| = {abs(ra.fun - rb.fun):.3e} >= 1e-6 Ha"
    )
    assert abs(ra.fun - rc.fun) < 1.0e-6, (
        f"{name} ({mode}): |E_opt(A) - E_opt(C)| = {abs(ra.fun - rc.fun):.3e} >= 1e-6 Ha"
    )
    dm_a = cas_rdm1_and_natural_orbitals(*model.spaces(model.orbitals(ra.x)), ints, nelec_act)["dm1_ao"]
    dm_b = cas_rdm1_and_natural_orbitals(*model.spaces(model.orbitals(rb.x)), ints, nelec_act)["dm1_ao"]
    dm_c = cas_rdm1_and_natural_orbitals(*model.spaces(model.orbitals(rc.x)), ints, nelec_act)["dm1_ao"]
    dd1_ab = float(np.linalg.norm(dm_a - dm_b, ord="fro"))
    dd1_ac = float(np.linalg.norm(dm_a - dm_c, ord="fro"))
    assert dd1_ab < 1.0e-4, f"{name} ({mode}): ||D1(A) - D1(B)||_F = {dd1_ab:.3e} >= 1e-4"
    assert dd1_ac < 1.0e-4, f"{name} ({mode}): ||D1(A) - D1(C)||_F = {dd1_ac:.3e} >= 1e-4"


@pytest.mark.parametrize(
    "name,e1,e2,r_bohr,basis",
    [
        ("H2_Re", "H", "H", 1.401, "DZP"),
        ("H2_1.5Re", "H", "H", 1.401 * 1.5, "DZP"),
        ("LiH_Re", "Li", "H", 3.015, "DZ"),
        ("LiH_1.5Re", "Li", "H", 3.015 * 1.5, "DZ"),
        ("HF_Re", "H", "F", 1.7328, "DZ"),
        ("HF_1.5Re", "H", "F", 1.7328 * 1.5, "DZ"),
        ("N2_Re", "N", "N", 2.0744, "DZ"),
        ("N2_1.5Re", "N", "N", 2.0744 * 1.5, "DZ"),
        ("CO_Re", "C", "O", 2.132, "DZ"),
        ("CO_1.5Re", "C", "O", 2.132 * 1.5, "DZ"),
    ],
)
@pytest.mark.parametrize("mode", ["strict_1c", "bond_local"])
def test_stage3_seed_independence_diatomics_re_and_stretched(name, e1, e2, r_bohr, basis, mode):
    """Stage 3 gate: Seed A, bare-atom Seed B, and 0.30-rad rotated Seed C converge
    to identical E_opt (< 1e-6 Ha) and 1-RDM (< 1e-4) under strict_1c and bond_local."""
    deck = build_diatomic(e1, e2, r_bohr, basis=basis, spins=["up", "down"], net_spin=0, units="bohr")
    atoms = list(deck.geometry)
    ints = _build_sto6g_integrals(atoms, basis)
    _assert_seed_independence_and_lowering(name, atoms, ints, mode)


def test_stage3_seed_independence_polyatomic_h2o_and_eo_driver_reporting():
    """Stage 3 gate: bent H2O (DZ, strict_1c & bond_local) and polyatomic ethylene oxide
    (examples/EO_localized_vb.yaml) satisfy seed independence (< 1e-6 Ha, ||dD1||_F < 1e-4)
    and expose seed_casci_energy / orbital_relaxation_lowering_ha in CalculationState."""
    # 1. Bent H2O (DZ) under strict_1c and bond_local
    dk_h2o = build_molecule(
        [("O", [0.0, 0.0, 0.0], "up"), ("H", [0.0, 1.43, 1.10], "down"), ("H", [0.0, -1.43, 1.10], "down")],
        basis="DZ",
        net_spin=-1,
        units="bohr",
    )
    atoms_w = list(dk_h2o.geometry)
    ints_w = _build_sto6g_integrals(atoms_w, "DZ")
    for mode in ("strict_1c", "bond_local"):
        _assert_seed_independence_and_lowering("H2O_DZ", atoms_w, ints_w, mode)

    # 2. Polyatomic ethylene oxide (examples/EO_localized_vb.yaml) through LocalizedVBDriver (SZ/STO-6G)
    dk_eo = apply_preset(
        CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_localized_vb.yaml"),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    drv = LocalizedVBDriver(quiet=True)
    st_a = drv.run_deck(dk_eo)
    assert st_a["converged"] is True
    assert "seed_casci_energy" in st_a
    assert "orbital_relaxation_lowering_ha" in st_a
    assert st_a["orbital_relaxation_lowering_ha"] == pytest.approx(
        st_a["total_energy"] - st_a["seed_casci_energy"], abs=1.0e-13
    )
    assert st_a["orbital_relaxation_lowering_ha"] < -0.10  # genuine variational lowering on EO

    # 3. Zero-iteration CASCI mode must report orbital_relaxation_lowering_ha == 0.0
    #    and expose the exact driver-built seed orbitals x0_a in EO's own AO basis.
    dk_eo_no_opt = CalculationDeck.from_yaml(dk_eo.to_yaml())
    dk_eo_no_opt.control.optimize_orbitals = False
    st_no_opt = drv.run_deck(dk_eo_no_opt)
    assert st_no_opt["cycles"] == 0
    assert st_no_opt["stop_reason"] == "casci_no_opt"
    assert st_no_opt["orbital_relaxation_lowering_ha"] == pytest.approx(0.0, abs=1.0e-14)
    assert st_a["total_energy"] < st_no_opt["total_energy"] - 0.10

    # Construct EO Seed B (strictly 1-center bare-atom projection + 0.35 rad tilt)
    # and Seed C (deterministic 0.30 rad intra-domain orthogonal rotation of Seed A)
    x0_eo_a = [np.asarray(v, dtype=float) for v in st_no_opt["localized_orbitals_embedded"]]
    S_eo = np.asarray(st_no_opt["ao_overlap"], dtype=float)
    roles_eo = list(st_no_opt["vb_roles"])
    masks_eo = [np.asarray(m, dtype=int) for m in st_no_opt["vb_domain_masks"]]
    atom_of_eo = np.asarray(st_no_opt["basis_info"]["iatomx"], dtype=int) - 1
    nao_eo = S_eo.shape[0]

    x0_eo_b = []
    for p, (orb_a, mask) in enumerate(zip(x0_eo_a, masks_eo)):
        if roles_eo[p] == "inactive":
            # Keep inactive C-H / core / lone-pair orbitals nonsingular inside their masks
            x0_eo_b.append(orb_a.copy())
            continue
        weights = {}
        for ia in np.unique(atom_of_eo[mask]):
            idx_a = np.where(atom_of_eo == ia)[0]
            sub = orb_a[idx_a]
            weights[int(ia)] = float(sub @ S_eo[np.ix_(idx_a, idx_a)] @ sub)
        dom_ia = max(weights, key=weights.get)
        idx_a = np.where(atom_of_eo == dom_ia)[0]
        v_1c = np.zeros(nao_eo, dtype=float)
        sub_c = orb_a[idx_a].copy()
        if sub_c.size >= 3:
            # Rotate strictly within valence AOs (index >= 1, avoiding 1s core at index 0)
            val_c = sub_c[1:]
            i0 = int(np.argmax(np.abs(val_c)))
            i1 = (i0 + 1) % val_c.size
            th = 0.35 if (p % 2 == 0) else -0.35
            c0, c1 = val_c[i0], val_c[i1]
            val_c[i0] = np.cos(th) * c0 - np.sin(th) * c1
            val_c[i1] = np.sin(th) * c0 + np.cos(th) * c1
            sub_c[1:] = val_c
        v_1c[idx_a] = sub_c
        v_1c /= float(np.sqrt(max(float(v_1c @ S_eo @ v_1c), 1.0e-18)))
        x0_eo_b.append(v_1c)

    rng_eo = np.random.default_rng(1234)
    x0_eo_c = []
    for p, (orb_a, mask) in enumerate(zip(x0_eo_a, masks_eo)):
        Sm = 0.5 * (S_eo[np.ix_(mask, mask)] + S_eo[np.ix_(mask, mask)].T)
        wm, vm = np.linalg.eigh(Sm)
        keep = wm > 1.0e-10
        Bm = vm[:, keep] * (wm[keep] ** -0.5)[None, :]
        Pm = vm[:, keep] * (wm[keep] ** 0.5)[None, :]
        up = Pm.T @ orb_a[mask]
        up /= float(np.linalg.norm(up))
        if up.size > 1:
            w_r = rng_eo.uniform(-1.0, 1.0, size=up.size)
            w_r = w_r - float(np.dot(up, w_r)) * up
            wn = float(np.linalg.norm(w_r))
            if wn > 1.0e-12:
                w_r /= wn
                K = np.outer(w_r, up) - np.outer(up, w_r)
                K *= min(0.30 / float(np.max(np.abs(K))), 0.30)
                up = expm(K) @ up
                up /= float(np.linalg.norm(up))
        v_c = np.zeros(nao_eo, dtype=float)
        v_c[mask] = Bm @ up
        x0_eo_c.append(v_c)

    dk_eo_b = CalculationDeck.from_yaml(dk_eo.to_yaml())
    dk_eo_c = CalculationDeck.from_yaml(dk_eo.to_yaml())
    st_b = drv.run_deck(dk_eo_b, warm_orbitals=x0_eo_b)
    st_c = drv.run_deck(dk_eo_c, warm_orbitals=x0_eo_c)

    assert st_b["converged"] is True
    assert st_c["converged"] is True
    assert abs(st_a["seed_casci_energy"] - st_b["seed_casci_energy"]) > 1.0e-4
    assert abs(st_a["seed_casci_energy"] - st_c["seed_casci_energy"]) > 1.0e-4
    assert st_b["orbital_relaxation_lowering_ha"] <= 1.0e-12
    assert st_c["orbital_relaxation_lowering_ha"] <= 1.0e-12
    assert abs(st_a["total_energy"] - st_b["total_energy"]) < 1.0e-6
    assert abs(st_a["total_energy"] - st_c["total_energy"]) < 1.0e-6
    assert float(np.linalg.norm(st_a["rdm1_ao"] - st_b["rdm1_ao"], ord="fro")) < 1.0e-4
    assert float(np.linalg.norm(st_a["rdm1_ao"] - st_c["rdm1_ao"], ord="fro")) < 1.0e-4


# ---------------------------------------------------------------------------
# Masked Orbital Optimization Stage 4 Acceptance Gate Tests (Stage 8 Re-Measurement)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("system", ["H2O", "N2", "CO", "HF", "LiH"])
def test_stage4_nested_domain_monotonicity_and_decomposition(system):
    """Stage 4 gate (ROADMAP Criterion 3 & Stage 8 re-measurement):
    Across the 5-rung nested domain ladder strict_1c <= bond_local_active <=
    bond_local_lp <= bond_local_h <= delocalized in DZ (STO-6G):
      1. Every rung converges cleanly (||g_proj||_inf <= 1e-6 Ha);
      2. Variational monotonicity holds: E_opt(wider) <= E_opt(narrower) + 1e-7 Ha;
      3. delocalized matches independent PySCF mcscf.CASSCF to < 1e-8 Ha;
      4. Cold-start vs warm-start basin consistency < 1e-6 Ha;
      5. Exact decomposition apparent = domain + seed with both >= 0."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from locality_analysis import evaluate_system_ladder

    res = evaluate_system_ladder(system, "DZ", maxiter=300, gtol=1.0e-6)
    rungs = res["rungs"]
    assert len(rungs) == 5

    for idx, row in enumerate(rungs):
        assert row["converged"] is True, f"{system} rung {row['rung']} did not converge"
        assert row["grad_norm_proj"] <= 1.0e-6
        assert row["delta_e_domain_ha"] >= -1.0e-7, (
            f"{system} rung {row['rung']}: E_opt below CASSCF by {row['delta_e_domain_ha']:.3e} Ha"
        )
        assert row["delta_e_seed_ha"] >= -1.0e-12, (
            f"{system} rung {row['rung']}: E_opt above seed CASCI by {-row['delta_e_seed_ha']:.3e} Ha"
        )
        assert row["delta_e_apparent_ha"] == pytest.approx(
            row["delta_e_domain_ha"] + row["delta_e_seed_ha"], abs=1.0e-12
        )
        assert row["cold_vs_warm_diff_ha"] < 1.0e-6, (
            f"{system} rung {row['rung']}: cold vs warm diff {row['cold_vs_warm_diff_ha']:.3e} >= 1e-6 Ha"
        )
        if idx > 0:
            prev = rungs[idx - 1]
            assert row["e_opt_ha"] <= prev["e_opt_ha"] + 1.0e-7, (
                f"{system}: monotonicity violation {row['rung']} ({row['e_opt_ha']:.10f}) "
                f"> {prev['rung']} ({prev['e_opt_ha']:.10f})"
            )

    # Delocalized rung matches independent PySCF mcscf.CASSCF to < 1e-8 Ha
    assert abs(rungs[-1]["e_opt_ha"] - res["e_casscf_ha"]) < 1.0e-8


def test_stage4_own_atom_character_gauge_invariance():
    """Stage 4 gate: own_atom_character is invariant to < 1e-12 under arbitrary
    nonsingular intra-inactive and intra-active basis transformations."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from locality_analysis import build_baseline_deck, build_nested_domain_ladder, build_sto6g_integrals
    from phatpsy.localized_vb import own_atom_character

    rng = np.random.default_rng(2026)
    for sys_name, rung in (("H2O", "bond_local_lp"), ("CO", "bond_local_active")):
        dk = build_baseline_deck(sys_name, "DZ")
        atoms = list(dk.geometry)
        ints = build_sto6g_integrals(atoms, "DZ")
        roles, nelec_act, x0_a, masks_by_rung = build_nested_domain_ladder(atoms, ints)
        model = MaskedVB(ints, roles, masks_by_rung[rung], nelec_act)
        res = model.optimize(model.pack(x0_a), maxiter=250, gtol=1.0e-6)
        assert res.success is True
        Xi, Xa = model.spaces(model.orbitals(res.x))

        # Arbitrary nonsingular (non-orthogonal!) intra-subspace transformations G_i, G_a
        G_i = np.eye(Xi.shape[1]) + 0.35 * rng.standard_normal((Xi.shape[1], Xi.shape[1]))
        G_a = np.eye(Xa.shape[1]) + 0.35 * rng.standard_normal((Xa.shape[1], Xa.shape[1]))
        assert abs(np.linalg.det(G_i)) > 0.1
        assert abs(np.linalg.det(G_a)) > 0.1

        for ia in range(len(atoms)):
            k_i = min(int(np.sum(ints.atom_of == ia)), Xi.shape[1])
            k_a = min(int(np.sum(ints.atom_of == ia)), Xa.shape[1])
            c_i_ref = own_atom_character(ints, Xi, ia, k_i)
            c_i_rot = own_atom_character(ints, Xi @ G_i, ia, k_i)
            assert np.max(np.abs(c_i_ref - c_i_rot)) < 1.0e-12

            c_a_ref = own_atom_character(ints, Xa, ia, k_a)
            c_a_rot = own_atom_character(ints, Xa @ G_a, ia, k_a)
            assert np.max(np.abs(c_a_ref - c_a_rot)) < 1.0e-12


# ---------------------------------------------------------------------------
# Masked Orbital Optimization Stage 5 Acceptance Gate Tests (Geometry Coupling)
# ---------------------------------------------------------------------------


def test_stage5_distorted_eo_analytical_nuclear_gradient_fd_parity():
    """Stage 5 gate 1: analytical nuclear gradients on non-equilibrium distorted
    ethylene oxide CAS(4,4) SZ/STO-6G match central finite differences (h = 1e-4 Bohr)
    to < 1e-6 Ha/Bohr with translational invariance < 1e-8 Ha/Bohr, and automatically
    enforce the tightened stationarity floor gtol_grad <= 1e-7 inside energy_and_gradient."""
    import copy

    dk_eo = apply_preset(
        CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_localized_vb.yaml"),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    # Distort away from equilibrium so forces are large and non-trivial
    dk_eo.geometry[0].xyz[0] += 0.12   # C1
    dk_eo.geometry[2].xyz[2] += 0.15   # O1 (stretching ring C-O bond)
    dk_eo.geometry[3].xyz[1] -= 0.08   # H1
    # Set a looser single-point convergence to verify energy_and_gradient tightens to <= 1e-7
    dk_eo.control.convergence = 1.0e-5
    dk_eo.control.vb_orbital_grad_tol = None

    drv = LocalizedVBDriver(quiet=True)
    assert drv.has_analytical_gradient(dk_eo) is True
    st_ref, g_ana = drv.energy_and_gradient(dk_eo, method="analytical")
    assert st_ref["converged"] is True
    assert st_ref["optimization_grad_norm"] <= 1.0e-7, (
        f"energy_and_gradient did not tighten orbital stationarity to <= 1e-7: "
        f"{st_ref['optimization_grad_norm']:.3e}"
    )

    # Exact translational invariance of analytical nuclear forces
    trans_err = float(np.linalg.norm(np.sum(g_ana, axis=0)))
    assert trans_err < 1.0e-8, f"Distorted EO translational invariance error {trans_err:.3e} >= 1e-8"
    assert float(np.max(np.abs(g_ana))) > 0.05, "Distorted EO geometry should have non-trivial forces"

    # Central finite differences (h = 1e-4 Bohr) across ring (C1, C2, O1) and H1 coordinates
    warm = st_ref.get("localized_orbitals_embedded", st_ref.get("localized_orbitals"))
    h = 1.0e-4
    checked_coords = [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2), (3, 1)]
    for ia, axis in checked_coords:
        dp = copy.deepcopy(dk_eo)
        dm = copy.deepcopy(dk_eo)
        dp.control.convergence = 1.0e-9
        dm.control.convergence = 1.0e-9
        dp.geometry[ia].xyz[axis] += h
        dm.geometry[ia].xyz[axis] -= h
        rp = drv.run_deck(dp, warm_orbitals=warm)
        rm = drv.run_deck(dm, warm_orbitals=warm)
        assert rp["converged"] is True and rm["converged"] is True
        g_fd = (float(rp["total_energy"]) - float(rm["total_energy"])) / (2.0 * h)
        err = abs(float(g_ana[ia, axis]) - g_fd)
        assert err < 1.0e-6, (
            f"Distorted EO atom {dk_eo.geometry[ia].id} axis {axis}: "
            f"|g_ana - g_fd| = {err:.3e} >= 1e-6 Ha/Bohr (ana={g_ana[ia, axis]:.8f}, fd={g_fd:.8f})"
        )


def test_stage5_zero_iteration_casci_analytical_gradient_guard():
    """Stage 5 gate 3 (Decision D1): energy_and_gradient(..., method='analytical')
    raises ValueError in zero-iteration CASCI mode (both optimize_orbitals=False and
    max_cycles=0), while method='finite_difference' remains callable."""
    dk_eo = apply_preset(
        CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_localized_vb.yaml"),
        "lvb_sz",
        extra_overrides={"core_embedding": "all_electron"},
    ).deck
    drv = LocalizedVBDriver(quiet=True)

    # 1. optimize_orbitals = False
    dk_off = CalculationDeck.from_yaml(dk_eo.to_yaml())
    dk_off.control.optimize_orbitals = False
    assert drv.has_analytical_gradient(dk_off) is False
    with pytest.raises(ValueError, match="zero-iteration CASCI"):
        drv.energy_and_gradient(dk_off, method="analytical")

    # 2. max_cycles == 0 alias
    dk_zero = CalculationDeck.from_yaml(dk_eo.to_yaml())
    dk_zero.control.optimize_orbitals = True
    dk_zero.control.max_cycles = 0
    assert drv.has_analytical_gradient(dk_zero) is False
    with pytest.raises(ValueError, match="zero-iteration CASCI"):
        drv.energy_and_gradient(dk_zero, method="analytical")


