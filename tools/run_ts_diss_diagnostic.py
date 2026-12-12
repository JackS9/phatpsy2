#!/usr/bin/env python3
"""D4 P1a: 6-point forward/reverse 1-hop OO-MC-PDFT (ftPBE) TS_diss diagnostic.

Executes Section 1.4 of ``docs/development/d4-flagship-scaling-plan.md``:
  - 3 Probe 3 ridge points: R(N-O) = 3.0600, 3.1500, 3.2509 Bohr
  - 3 IDPP interior images: Images 1, 2, 3 of the 5-image TS_diss band
    (NO_eta2_precursor -> N_hollow_O_bridge through the R = 3.0600 Bohr waypoint)
  - Evaluated under both forward seeding (NO_eta2_precursor) and reverse seeding
    (N_hollow_O_bridge) in SZ/STO-6G, CAS(11e, 11o), net_spin = 3, 1-hop OO-MC-PDFT (ftPBE).

Records per point: rev_delta_ev (bare VB and 1-hop OO-MC-PDFT), in_sig,
CAS(11,11) natural occupations, dominant determinant/structure weights,
per-atom Lowdin spins, Mayer BO(N1-O1), 1-hop tail weights, and PR #84 EDA
breakdown. Applies the Section 1.4 decision rule (Outcome P vs Outcome C)
without launching NEB or MECP.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. \\
    .venv/bin/python tools/run_ts_diss_diagnostic.py
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pin_single_thread_env() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


pin_single_thread_env()

from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
from phatpsy.energy_decomposition import decompose_corrected_vb_energy
from phatpsy.localized_vb import (
    MaskedVB,
    atom_basis,
    cas_rdm1_and_natural_orbitals,
)
from phatpsy.mask_expansion import (
    build_bonded_adjacency,
    compute_lowdin_tail_weights,
    expand_masks_by_hops,
    identify_core_orbitals,
)
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.mc_pdft import build_frozen_slab_pdft_context, optimize_mc_pdft_orbitals
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx, sto_ng_ao_integrals
from phatpsy.neb import interpolate_idpp_images
from phatpsy.schema import AtomConfig
from phatpsy.vb_driver import (
    _atomic_num,
    _build_general_vb_setup,
    _core_shells_count,
    build_surface_reaction_vb_specs,
    resolve_vb_orbital_specs,
)
from tools.run_no_ni100_dissociation import _ni4_ni9_geometry, _rxn_deck

LOCKED_STAGE3_CAS11 = REPO_ROOT / "data" / "no_ni100_dissociation" / "stage3_no_dissociation_cas11_11.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "ts_diss_diagnostic.json"

HA_TO_EV = 27.211386245988
BASIS = "SZ"
NET_SPIN = 3
GRID_LEVEL = 4

# Exact Probe 3 R = 3.0600 Bohr bridge-ridge waypoint (tools/run_no_ni100_dissociation.py:2512)
TS_DISS_WAYPOINT_BOHR: Dict[str, List[float]] = {
    "N1": [-0.440125, -0.018817, 0.313255],
    "O1": [2.110875, 0.080327, 2.000315],
}

PROBE3_DISTANCES_BOHR: Tuple[float, ...] = (3.0600, 3.1500, 3.2509)

# Section 1.4 decision-rule thresholds
REV_DELTA_THRESHOLD_EV = 0.05
IN_SIG_THRESHOLD = 0.50
SPIN_DISCONTINUITY_THRESHOLD = 0.50


def _make_adsorbate_atoms(xyz_map: Mapping[str, Sequence[float]]) -> List[AtomConfig]:
    return [
        AtomConfig(id="N1", element="N", xyz=[float(v) for v in xyz_map["N1"]], spin="down", basis=BASIS, fixed=False),
        AtomConfig(id="O1", element="O", xyz=[float(v) for v in xyz_map["O1"]], spin="down", basis=BASIS, fixed=False),
    ]


def build_diagnostic_geometries() -> Tuple[Dict[str, List[float]], Dict[str, List[float]], List[Dict[str, Any]]]:
    """Return (eta2_xyz, prod_xyz, six_diagnostic_points) verified from stage3_no_dissociation_cas11_11.json."""
    d11 = json.loads(LOCKED_STAGE3_CAS11.read_text(encoding="utf-8"))
    eta2_xyz = {
        "N1": [float(v) for v in d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"]["N1"]],
        "O1": [float(v) for v in d11["stationary_points"]["NO_eta2_precursor"]["adsorbate_xyz_bohr"]["O1"]],
    }
    prod_xyz = {
        "N1": [float(v) for v in d11["stationary_points"]["N_hollow_O_bridge"]["adsorbate_xyz_bohr"]["N1"]],
        "O1": [float(v) for v in d11["stationary_points"]["N_hollow_O_bridge"]["adsorbate_xyz_bohr"]["O1"]],
    }

    # 1. Exact 5-image IDPP band through the R = 3.0600 Bohr ridge waypoint -> Images 1, 2, 3
    dk_eta2 = _rxn_deck("NO_eta2_precursor", _make_adsorbate_atoms(eta2_xyz), "no_dissociation_cas11_11", net_spin=NET_SPIN, basis=BASIS)
    dk_prod = _rxn_deck("N_hollow_O_bridge", _make_adsorbate_atoms(prod_xyz), "no_dissociation_cas11_11", net_spin=NET_SPIN, basis=BASIS)
    idpp_imgs = interpolate_idpp_images(dk_eta2, dk_prod, num_images=5, waypoint_coords=TS_DISS_WAYPOINT_BOHR)

    points: List[Dict[str, Any]] = []
    for img_idx in (1, 2, 3):
        img = idpp_imgs[img_idx]
        n1 = [float(v) for v in next(a.xyz for a in img.geometry if a.id == "N1")]
        o1 = [float(v) for v in next(a.xyz for a in img.geometry if a.id == "O1")]
        r_no = float(np.linalg.norm(np.asarray(o1) - np.asarray(n1)))
        points.append(
            {
                "point_id": f"idpp_image_{img_idx}",
                "group": "idpp_band",
                "label": f"TS_diss IDPP Image {img_idx}",
                "r_no_bohr": r_no,
                "adsorbate_xyz_bohr": {"N1": n1, "O1": o1},
                "geometry_source": "interpolate_idpp_images(NO_eta2_precursor, N_hollow_O_bridge, num_images=5, waypoint=TS_DISS_WAYPOINT_BOHR)",
            }
        )

    # 2. 3 Probe 3 ridge points along the R = 3.0600 Bohr bridge-ridge N-O vector
    n_wp = np.asarray(TS_DISS_WAYPOINT_BOHR["N1"], dtype=float)
    o_wp = np.asarray(TS_DISS_WAYPOINT_BOHR["O1"], dtype=float)
    mid_wp = 0.5 * (n_wp + o_wp)
    u_wp = (o_wp - n_wp) / float(np.linalg.norm(o_wp - n_wp))
    for r_target in PROBE3_DISTANCES_BOHR:
        if abs(r_target - 3.0600) < 1e-6:
            n_pt = n_wp.copy()
            o_pt = o_wp.copy()
        else:
            n_pt = mid_wp - 0.5 * float(r_target) * u_wp
            o_pt = mid_wp + 0.5 * float(r_target) * u_wp
        r_actual = float(np.linalg.norm(o_pt - n_pt))
        points.append(
            {
                "point_id": f"probe3_r_{r_target:.4f}".replace(".", "p"),
                "group": "probe3_ridge",
                "label": f"Probe 3 Ridge R={r_target:.4f} Bohr",
                "r_no_bohr": r_actual,
                "adsorbate_xyz_bohr": {"N1": [float(v) for v in n_pt], "O1": [float(v) for v in o_pt]},
                "geometry_source": f"TS_DISS_WAYPOINT_BOHR stretched symmetrically along N1-O1 axis to R={r_target:.4f} Bohr",
            }
        )

    # Sort monotonically by R(N-O) for clean sequential forward/reverse diagnostics
    points.sort(key=lambda p: p["r_no_bohr"])
    return eta2_xyz, prod_xyz, points


def compute_in_sig_from_ci(Ci: np.ndarray, ints: Any, n_xyz: Sequence[float], o_xyz: Sequence[float]) -> float:
    """Compute max |C_inact^T S phi_sig| matching phatpsy/neb.py::compute_inactive_sigma_overlap."""
    S = np.asarray(ints.S, dtype=float)
    nao = S.shape[0]
    u = np.asarray(o_xyz, dtype=float) - np.asarray(n_xyz, dtype=float)
    uh = u / float(np.linalg.norm(u))

    # Active atoms are [Ni1, Ni2, Ni3, Ni4, N1, O1] -> atom indices 4 (N1) and 5 (O1)
    va = np.zeros(nao, dtype=float)
    vb = np.zeros(nao, dtype=float)
    for idx, bf in enumerate(ints.basis):
        if int(bf.l) != 1:
            continue
        m = int(bf.m)
        # Condon-Shortley real p phases: m=+1 -> -px, m=-1 -> -py, m=0 -> +pz
        val = -float(uh[0]) if m == 1 else (-float(uh[1]) if m == -1 else float(uh[2]))
        ia = int(ints.atom_of[idx])
        if ia == 4:
            va[idx] = val
        elif ia == 5:
            vb[idx] = val

    sgn = 1.0 if float(va @ S @ vb) >= 0.0 else -1.0
    phi_sig = va + sgn * vb
    phi_sig /= float(np.sqrt(max(float(phi_sig @ S @ phi_sig), 1e-18)))
    s_phi = S @ phi_sig
    return float(max(abs(float(Ci[:, k] @ s_phi)) for k in range(Ci.shape[1])))


def extract_wavefunction_diagnostics(
    Ci: np.ndarray,
    Ca: np.ndarray,
    ints: Any,
    nelec_act: Tuple[int, int],
    *,
    top_k_dets: int = 10,
) -> Dict[str, Any]:
    """Compute CAS(11,11) natural occupations, top-k determinant weights, Lowdin spins, and Mayer BO(N1-O1)."""
    from pyscf import ao2mo, fci

    rdm_info = cas_rdm1_and_natural_orbitals(Ci, Ca, ints, nelec_act)
    S = np.asarray(ints.S, dtype=float)
    dm1_a = np.asarray(rdm_info["dm1_a"], dtype=float)
    dm1_b = np.asarray(rdm_info["dm1_b"], dtype=float)
    dm1_act = np.asarray(rdm_info["dm1_act"], dtype=float)
    nat_occ_act = sorted([float(x) for x in np.linalg.eigvalsh(0.5 * (dm1_act + dm1_act.T))], reverse=True)

    # Per-atom Lowdin spin populations on active atoms [Ni1, Ni2, Ni3, Ni4, N1, O1]
    evals_s, evecs_s = np.linalg.eigh(0.5 * (S + S.T))
    s_half = evecs_s @ np.diag(np.sqrt(np.maximum(evals_s, 0.0))) @ evecs_s.T
    spin_lowdin_diag = np.diag(s_half @ (dm1_a - dm1_b) @ s_half)
    atom_labels = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"]
    atom_of = np.asarray(ints.atom_of, dtype=int)
    per_atom_spins: Dict[str, float] = {}
    for idx_a, name in enumerate(atom_labels):
        per_atom_spins[name] = float(np.sum(spin_lowdin_diag[atom_of == idx_a]))
    total_active_ni_spin = float(sum(per_atom_spins[f"Ni{i}"] for i in range(1, 5)))

    # Mayer bond order BO(N1-O1)
    ps_a = dm1_a @ S
    ps_b = dm1_b @ S
    idx_n = np.where(atom_of == 4)[0]
    idx_o = np.where(atom_of == 5)[0]
    bo_no = float(
        2.0
        * (
            np.sum(ps_a[np.ix_(idx_n, idx_o)] * ps_a[np.ix_(idx_o, idx_n)].T)
            + np.sum(ps_b[np.ix_(idx_n, idx_o)] * ps_b[np.ix_(idx_o, idx_n)].T)
        )
    )

    # Dominant CAS(11,11) determinant/structure weights from exact FCI ground-state vector
    Ci_o = np.asarray(rdm_info["Ci"], dtype=float)
    Ca_o = np.asarray(rdm_info["Ca"], dtype=float)
    Jm, Km = ints.jk_matrices()
    Dc = Ci_o @ Ci_o.T if Ci_o.shape[1] else np.zeros_like(S)
    Fc = ints.h + 2.0 * (Jm @ Dc.ravel()).reshape(S.shape) - (Km @ Dc.ravel()).reshape(S.shape)
    h1_act = Ca_o.T @ Fc @ Ca_o
    eri_s8_i = getattr(ints, "_eri_s8", None)
    if eri_s8_i is None:
        eri_s8_i = ao2mo.restore(8, ints.eri, ints.nao)
    eri_act = ao2mo.incore.full(eri_s8_i, Ca_o)
    nact = Ca_o.shape[1]
    solver = fci.direct_spin1.FCISolver()
    solver.conv_tol = 1.0e-10
    solver.max_cycle = 150
    solver.davidson_only = True
    e_fci, fcivec = solver.kernel(h1_act, eri_act, nact, nelec_act)
    na_str = fci.cistring.make_strings(range(nact), nelec_act[0])
    nb_str = fci.cistring.make_strings(range(nact), nelec_act[1])
    flat_w = np.asarray(fcivec, dtype=float).ravel() ** 2
    top_idx = np.argsort(flat_w)[::-1][:top_k_dets]
    nb_len = len(nb_str)
    dominant_weights: List[Dict[str, Any]] = []
    for k_idx in top_idx:
        ia = int(k_idx // nb_len)
        ib = int(k_idx % nb_len)
        a_bits = int(na_str[ia])
        b_bits = int(nb_str[ib])
        occ_str = "".join(
            "2" if ((a_bits >> o) & 1) and ((b_bits >> o) & 1)
            else ("a" if ((a_bits >> o) & 1) else ("b" if ((b_bits >> o) & 1) else "0"))
            for o in range(nact)
        )
        dominant_weights.append(
            {
                "weight": float(flat_w[k_idx]),
                "occ_string": occ_str,
                "alpha_occ": [o for o in range(nact) if (a_bits >> o) & 1],
                "beta_occ": [o for o in range(nact) if (b_bits >> o) & 1],
            }
        )

    return {
        "e_cas_check_ha": float(rdm_info["energy"]),
        "natural_occupations": nat_occ_act,
        "per_atom_lowdin_spins": per_atom_spins,
        "total_active_ni_spin": total_active_ni_spin,
        "mayer_bo_no": bo_no,
        "dominant_structure_weights": dominant_weights,
        "top_k_cumulative_weight": float(sum(w["weight"] for w in dominant_weights)),
    }


def build_slab_context_for_adsorbate(
    label: str,
    ads_xyz: Mapping[str, Sequence[float]],
    *,
    build_pdft_ctx: bool = True,
) -> Dict[str, Any]:
    """Build exact_backprojected SZ CAS(11,11) MaskedVB (strict + 1-hop) and optional Option J1 slab context."""
    t0 = time.perf_counter()
    a_ni, s_ni = _ni4_ni9_geometry(BASIS)
    active_atoms = a_ni + _make_adsorbate_atoms(ads_xyz)
    spectator_atoms = s_ni
    all_atoms = list(active_atoms) + list(spectator_atoms)

    # Guardrail logging via resolve_vb_orbital_specs (PR #86)
    dk_tmp = _rxn_deck(label, _make_adsorbate_atoms(ads_xyz), "no_dissociation_cas11_11", net_spin=NET_SPIN, basis=BASIS)
    vb_specs_full, specs_src = resolve_vb_orbital_specs(dk_tmp, None)
    vb_specs = build_surface_reaction_vb_specs(all_atoms, "no_dissociation_cas11_11", include_cores=False)
    logging.info(
        "[P1a guardrail] %s: vb_orbital_specs source=%s (n_full=%d, n_val=%d)",
        label, specs_src, len(vb_specs_full or []), len(vb_specs),
    )

    active_bases = [atom_basis(tuple(float(v) for v in a.xyz), a.element, BASIS) for a in active_atoms]
    spec_bases = [atom_basis(tuple(float(v) for v in s.xyz), s.element, BASIS) for s in spectator_atoms]
    n_act_ao = sum(len(b) for b in active_bases)
    all_specs = [
        (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
        for a, b in zip(active_atoms, active_bases)
    ] + [
        (float(_atomic_num(s)), tuple(float(v) for v in s.xyz), b)
        for s, b in zip(spectator_atoms, spec_bases)
    ]
    n_total_ao = sum(len(b) for b in active_bases) + sum(len(b) for b in spec_bases)

    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=(n_total_ao <= 30)
    )

    env_cols: List[np.ndarray] = []
    offset = 0
    for a, b_a in zip(active_atoms, active_bases):
        z_a = int(_atomic_num(a))
        nc_a = _core_shells_count(z_a)
        if nc_a > 0:
            f_env = FrozenEnvironmentAtom.from_atomic_rhf(
                float(z_a), tuple(float(v) for v in a.xyz), b_a, n_occ=nc_a
            )
            for ck in range(nc_a):
                v = np.zeros(n_total_ao, dtype=float)
                v[offset : offset + len(b_a)] = f_env.C_occ[:, ck]
                env_cols.append(v)
        offset += len(b_a)

    spec_offset = n_act_ao
    for s, b_s in zip(spectator_atoms, spec_bases):
        z_s = int(_atomic_num(s))
        se = FrozenEnvironmentAtom.from_atomic_rhf(
            float(z_s), tuple(float(v) for v in s.xyz), b_s, n_occ=z_s // 2
        )
        for ck in range(se.C_occ.shape[1]):
            v = np.zeros(n_total_ao, dtype=float)
            v[spec_offset : spec_offset + len(b_s)] = se.C_occ[:, ck]
            env_cols.append(v)
        spec_offset += len(b_s)

    C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao, 0), dtype=float)
    ints = embed_from_full_integrals(
        ab_ints,
        C_env_all,
        active_ao_idx=np.arange(n_act_ao, dtype=int),
        mode="exact_backprojected",
        pyscf_ctx=pyscf_ctx_ab,
    )

    roles, m_strict, nelec_act, x0_seed = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", NET_SPIN, 0,
        vb_orbital_specs=vb_specs, sto_ng_primitives=6,
    )
    vb_strict = MaskedVB(ints, roles, m_strict, nelec_act)

    atom_of = np.asarray(ints.atom_of, dtype=int)
    n_at = int(np.max(atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    atom_z = [28] * 4 + [7, 8]
    for ao_i, a_i in enumerate(atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
    adj = build_bonded_adjacency(atom_z, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
    is_core = identify_core_orbitals(m_strict, roles, atom_of, atom_z, all_valence=True)
    m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)
    vb_1hop = MaskedVB(ints, roles, m_1hop, nelec_act)

    slab_ctx = None
    if build_pdft_ctx:
        Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
        we, ve = np.linalg.eigh(Ge)
        C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
        all_z = [int(_atomic_num(a)) for a in all_atoms]
        all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
        coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx_ab, D_mat)[0]
        slab_ctx = build_frozen_slab_pdft_context(
            ab_ints,
            ints,
            C_env_orth,
            ints.L_backproj,
            all_z,
            all_xyz,
            coulomb_eval_fn=coul_fn,
            grid_level=GRID_LEVEL,
            grid_prune="nwchem_prune",
            radii_adjust="treutler",
            r2_cutoff_exp=50.0,
            cache_ao_grid=True,
        )

    setup_wall_s = float(time.perf_counter() - t0)
    print(f"  [setup] {label}: nao_full={n_total_ao}, nao_act={ints.nao}, wall={setup_wall_s:.1f}s", flush=True)
    return {
        "label": label,
        "active_atoms": active_atoms,
        "all_atoms": all_atoms,
        "ints": ints,
        "roles": roles,
        "m_strict": m_strict,
        "m_1hop": m_1hop,
        "is_core": is_core,
        "nelec_act": nelec_act,
        "x0_seed": x0_seed,
        "vb_strict": vb_strict,
        "vb_1hop": vb_1hop,
        "slab_ctx": slab_ctx,
        "setup_wall_s": setup_wall_s,
    }


def optimize_endpoint_seed(label: str, ads_xyz: Mapping[str, Sequence[float]]) -> List[np.ndarray]:
    """Converge CAS(11,11) strict MaskedVB orbitals at an endpoint (NO_eta2_precursor or N_hollow_O_bridge)."""
    ctx = build_slab_context_for_adsorbate(label, ads_xyz, build_pdft_ctx=False)
    ints = ctx["ints"]
    active_atoms = ctx["active_atoms"]
    all_atoms = ctx["all_atoms"]
    vb_strict = ctx["vb_strict"]

    specs_910 = build_surface_reaction_vb_specs(all_atoms, "no_dissociation", include_cores=False)
    r910, m910, n910, x910 = _build_general_vb_setup(
        active_atoms, ints, "custom", "exact_backprojected", NET_SPIN, 0,
        vb_orbital_specs=specs_910, sto_ng_primitives=6,
    )
    m_910 = MaskedVB(ints, r910, m910, n910)
    res910 = m_910.optimize(m_910.pack(x910), maxiter=250, gtol=1.0e-5)
    o910 = m_910.orbitals(res910.x)
    dom_rxn_set = {a.id for a in active_atoms}
    idx_prom = max(
        i for i, sp_i in enumerate(specs_910)
        if sp_i["role"] == "inactive" and set(sp_i["atoms"]) == dom_rxn_set
    )
    orbs_prom = [o910[i] for i in range(len(o910)) if i != idx_prom] + [o910[idx_prom]]
    x0_11 = vb_strict.pack(orbs_prom)
    res11 = vb_strict.optimize(x0_11, maxiter=350, gtol=1.0e-6)
    if res11.fun > -19000.0:
        raise RuntimeError(f"Endpoint seed {label} produced invalid energy E_vb={res11.fun}")
    print(
        f"  [endpoint seed] {label}: E_vb={res11.fun:.8f} Ha, conv={res11.success}, nit={res11.nit}",
        flush=True,
    )
    return vb_strict.orbitals(res11.x)


def run_seeded_branch(
    ctx: Dict[str, Any],
    ads_xyz: Mapping[str, Sequence[float]],
    seed_orbitals: List[np.ndarray],
    direction: str,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Run warm-seeded 1-hop MaskedVB + 1-hop OO-MC-PDFT (ftPBE) + EDA + wavefunction diagnostics."""
    t0 = time.perf_counter()
    vb_1hop: MaskedVB = ctx["vb_1hop"]
    ints = ctx["ints"]
    roles = ctx["roles"]
    m_strict = ctx["m_strict"]
    is_core = ctx["is_core"]
    nelec_act = ctx["nelec_act"]

    # 1. Converge 1-hop MaskedVB from projected seed orbitals
    x_init_1hop = vb_1hop.pack(seed_orbitals)
    res_vb = vb_1hop.optimize(x_init_1hop, maxiter=250, gtol=1.0e-6)
    if res_vb.fun > -19000.0:
        raise RuntimeError(f"1-hop MaskedVB {ctx['label']} [{direction}] produced invalid energy E_vb={res_vb.fun}")
    vb_orbs = vb_1hop.orbitals(res_vb.x)

    # 2. Run 1-hop OO-MC-PDFT (ftPBE) with approved slab defaults
    slab_cfg = MaskedTrustRegionConfig(
        max_iter=15,
        etol=1.0e-6,
        gtol=1.0e-4,
        ttol=1.0e-4,
        trust_radius=0.10,
        trust_radius_max=0.25,
        denom_min=0.0,
        t_max=1.0e9,
        max_ref_rise_ha=0.50,
        max_orb_rotation_rad=0.50,
        min_ci_overlap=0.70,
        use_diag_precond=True,
        diag_hess_floor=0.10,
        use_lbfgs=True,
        lbfgs_memory=8,
    )
    oo = optimize_mc_pdft_orbitals(
        vb_1hop,
        res_vb.x,
        functional="ftpbe",
        slab_ctx=ctx["slab_ctx"],
        trust_config=slab_cfg,
        is_slab=True,
        ci_tol=1.0e-6,
        z_tol=1.0e-4,
        r2_cutoff_exp=50.0,
    )
    oo_orbs = vb_1hop.orbitals(oo.x_opt)
    tw = compute_lowdin_tail_weights(ints.S, oo_orbs, m_strict, roles, is_core, mask_hops=1)

    # 3. PR #84 EDA decomposition
    mp_dict = oo.mc_pdft_result.to_dict()
    oo_sum = oo.summary_dict()
    oo_sum["tail_weights"] = tw
    mp_dict["orbital_optimization"] = oo_sum
    pseudo_state = {
        "title": f"{ctx['label']} [{direction}]",
        "total_energy": float(res_vb.fun),
        "mask_hops": 1,
        "tail_weights": tw,
        "mc_pdft": mp_dict,
    }
    n_tot_atoms = len(oo.e_ot_by_atom) if oo.e_ot_by_atom is not None else 15
    atom_ids = ["Ni1", "Ni2", "Ni3", "Ni4", "N1", "O1"] + [f"Ni_spec{i}" for i in range(1, n_tot_atoms - 5)]
    eda = decompose_corrected_vb_energy(
        pseudo_state,
        atom_ids=atom_ids,
        n_active_atoms=6,
        system_name=f"{ctx['label']} [{direction}]",
    )

    # 4. Wavefunction-occupation & spin diagnostics on converged OO-MC-PDFT orbitals
    in_sig_oo = compute_in_sig_from_ci(oo.Ci_opt, ints, ads_xyz["N1"], ads_xyz["O1"])
    Ci_vb = np.column_stack([vb_orbs[i] for i, r in enumerate(roles) if r == "inactive"])
    in_sig_vb = compute_in_sig_from_ci(Ci_vb, ints, ads_xyz["N1"], ads_xyz["O1"])
    wf_diag = extract_wavefunction_diagnostics(oo.Ci_opt, oo.Ca_opt, ints, nelec_act, top_k_dets=10)

    wall_s = float(time.perf_counter() - t0)
    record = {
        "direction": direction,
        "e_vb_1hop_ha": float(res_vb.fun),
        "vb_converged": bool(res_vb.success),
        "vb_nit": int(res_vb.nit),
        "in_sig_vb": float(in_sig_vb),
        "e_pdft_0_ha": float(oo.e_pdft_0_ha),
        "e_oo_pdft_ha": float(oo.e_pdft_final_ha),
        "delta_e_oo_mha": float(oo.delta_e_oo_mha),
        "oo_converged": bool(oo.converged),
        "oo_stop_reason": str(oo.stop_reason),
        "oo_n_iter": int(oo.n_iter),
        "oo_grad_final_norm_inf": float(oo.grad_final_norm_inf),
        "in_sig": float(in_sig_oo),
        "natural_occupations": wf_diag["natural_occupations"],
        "dominant_structure_weights": wf_diag["dominant_structure_weights"],
        "top_10_cumulative_weight": wf_diag["top_k_cumulative_weight"],
        "per_atom_lowdin_spins": wf_diag["per_atom_lowdin_spins"],
        "total_active_ni_spin": wf_diag["total_active_ni_spin"],
        "mayer_bo_no": wf_diag["mayer_bo_no"],
        "tail_weights": tw,
        "eda": eda,
        "wall_time_s": wall_s,
    }
    return record, oo_orbs


def evaluate_decision_rule(points_out: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Apply D4 plan Section 1.4 decision rule (Outcome P vs Outcome C) directly to measured points."""
    rev_deltas = [float(p["rev_delta_ev"]) for p in points_out]
    in_sigs_fwd = [float(p["forward"]["in_sig"]) for p in points_out]
    in_sigs_rev = [float(p["reverse"]["in_sig"]) for p in points_out]
    max_abs_rev_delta = max(abs(x) for x in rev_deltas)
    max_in_sig = max(max(in_sigs_fwd), max(in_sigs_rev))

    has_negative_sheet = any(x <= -REV_DELTA_THRESHOLD_EV for x in rev_deltas)
    has_positive_sheet = any(x >= REV_DELTA_THRESHOLD_EV for x in rev_deltas)
    sign_changing = bool(has_negative_sheet and has_positive_sheet)

    # Check per-atom spin difference between forward & reverse sheets at each geometry
    max_fwd_rev_spin_diff = 0.0
    for p in points_out:
        sf = p["forward"]["per_atom_lowdin_spins"]
        sr = p["reverse"]["per_atom_lowdin_spins"]
        diff_pt = max(abs(float(sf[k]) - float(sr[k])) for k in sf)
        max_fwd_rev_spin_diff = max(max_fwd_rev_spin_diff, diff_pt)

    # Check adjacent-point spin jump along the forward sweep
    max_adj_fwd_spin_jump = 0.0
    for i in range(len(points_out) - 1):
        s0 = points_out[i]["forward"]["per_atom_lowdin_spins"]
        s1 = points_out[i + 1]["forward"]["per_atom_lowdin_spins"]
        jump = max(abs(float(s1[k]) - float(s0[k])) for k in s0)
        max_adj_fwd_spin_jump = max(max_adj_fwd_spin_jump, jump)

    outcome_p = (
        max_abs_rev_delta < REV_DELTA_THRESHOLD_EV
        and max_in_sig < IN_SIG_THRESHOLD
        and max_fwd_rev_spin_diff < SPIN_DISCONTINUITY_THRESHOLD
    )
    if outcome_p:
        verdict = "Outcome P"
        recommended_action = "plain CI-NEB (sheet_guard ON) -> Baker P-RFO -> bidirectional IRC"
        rationale = (
            f"All 6 points satisfy |rev_delta_ev| < {REV_DELTA_THRESHOLD_EV} eV "
            f"(max {max_abs_rev_delta:.4f} eV), in_sig < {IN_SIG_THRESHOLD} "
            f"(max {max_in_sig:.4f}), and continuous forward/reverse spins "
            f"(max |d_spin| = {max_fwd_rev_spin_diff:.4f})."
        )
    else:
        verdict = "Outcome C"
        recommended_action = "MECP (Harvey projected-gradient crossing search on the two seeded sheets)"
        triggers: List[str] = []
        if max_abs_rev_delta >= REV_DELTA_THRESHOLD_EV:
            triggers.append(f"max |rev_delta_ev| = {max_abs_rev_delta:.4f} eV >= {REV_DELTA_THRESHOLD_EV} eV")
        if sign_changing:
            triggers.append("sign-changing rev_delta_ev crossing seam detected")
        if max_in_sig >= IN_SIG_THRESHOLD:
            triggers.append(f"max in_sig = {max_in_sig:.4f} >= {IN_SIG_THRESHOLD}")
        if max_fwd_rev_spin_diff >= SPIN_DISCONTINUITY_THRESHOLD:
            triggers.append(f"max fwd-vs-rev per-atom spin discontinuity = {max_fwd_rev_spin_diff:.4f} >= {SPIN_DISCONTINUITY_THRESHOLD}")
        rationale = "Two-sheet crossing / electronic discontinuity persists under 1-hop OO-MC-PDFT (ftPBE): " + "; ".join(triggers) + "."

    return {
        "verdict": verdict,
        "recommended_action": recommended_action,
        "neb_or_mecp_launched_in_this_pr": False,
        "thresholds": {
            "rev_delta_ev": REV_DELTA_THRESHOLD_EV,
            "in_sig": IN_SIG_THRESHOLD,
            "spin_discontinuity": SPIN_DISCONTINUITY_THRESHOLD,
        },
        "summary_metrics": {
            "max_abs_rev_delta_ev": float(max_abs_rev_delta),
            "min_rev_delta_ev": float(min(rev_deltas)),
            "max_rev_delta_ev": float(max(rev_deltas)),
            "sign_changing_rev_delta": sign_changing,
            "max_in_sig_forward": float(max(in_sigs_fwd)),
            "max_in_sig_reverse": float(max(in_sigs_rev)),
            "max_fwd_rev_atom_spin_diff": float(max_fwd_rev_spin_diff),
            "max_adjacent_fwd_spin_jump": float(max_adj_fwd_spin_jump),
        },
        "rationale": rationale,
    }


def _load_or_init() -> Dict[str, Any]:
    if DEFAULT_OUTPUT.is_file():
        return json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0",
        "stage": "D4 P1a TS_diss wavefunction-occupation diagnostic",
        "plan_ref": "docs/development/d4-flagship-scaling-plan.md#1.4",
        "method": "1-hop OO-MC-PDFT (ftPBE)",
        "basis": BASIS,
        "active_space": "CAS(11e, 11o)",
        "net_spin": NET_SPIN,
        "mask_hops": 1,
        "grid_level": GRID_LEVEL,
        "threads_pinned": 1,
        "guardrail_logging_enabled": True,
        "points": [],
    }


def _save(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pin_single_thread_env()
    t0 = time.perf_counter()

    eta2_xyz, prod_xyz, geom_points = build_diagnostic_geometries()
    payload = _load_or_init()
    done_ids = {p["point_id"] for p in payload["points"]}

    print("=== D4 P1a TS_diss Diagnostic: 6-point forward/reverse 1-hop OO-MC-PDFT (ftPBE) ===", flush=True)
    for gp in geom_points:
        print(f"  Planned point: {gp['point_id']:16s} R(N-O)={gp['r_no_bohr']:.4f} Bohr ({gp['group']})", flush=True)

    # Converge forward (NO_eta2_precursor) and reverse (N_hollow_O_bridge) endpoint seeds once
    print("\n--- Step 1/2: Endpoint seeds (NO_eta2_precursor & N_hollow_O_bridge) ---", flush=True)
    fwd_seed = optimize_endpoint_seed("NO_eta2_precursor", eta2_xyz)
    rev_seed = optimize_endpoint_seed("N_hollow_O_bridge", prod_xyz)

    print("\n--- Step 2/2: 6-point forward/reverse scan ---", flush=True)
    for idx, gp in enumerate(geom_points, start=1):
        pid = gp["point_id"]
        if pid in done_ids:
            print(f"  [{idx}/6] {pid}: already in checkpoint, skipping.", flush=True)
            continue
        print(f"\n[{idx}/6] Point {pid} (R={gp['r_no_bohr']:.4f} Bohr, {gp['label']})", flush=True)
        ctx = build_slab_context_for_adsorbate(gp["label"], gp["adsorbate_xyz_bohr"], build_pdft_ctx=True)
        rec_fwd, _ = run_seeded_branch(ctx, gp["adsorbate_xyz_bohr"], fwd_seed, "forward")
        print(
            f"  [fwd] E_oo={rec_fwd['e_oo_pdft_ha']:.8f} Ha, in_sig={rec_fwd['in_sig']:.4f}, "
            f"BO={rec_fwd['mayer_bo_no']:.3f}, Ni_spin={rec_fwd['total_active_ni_spin']:.3f}, "
            f"stop={rec_fwd['oo_stop_reason']} ({rec_fwd['wall_time_s']:.1f}s)",
            flush=True,
        )
        rec_rev, _ = run_seeded_branch(ctx, gp["adsorbate_xyz_bohr"], rev_seed, "reverse")
        rev_delta_ev = float((rec_rev["e_oo_pdft_ha"] - rec_fwd["e_oo_pdft_ha"]) * HA_TO_EV)
        rev_delta_vb_ev = float((rec_rev["e_vb_1hop_ha"] - rec_fwd["e_vb_1hop_ha"]) * HA_TO_EV)
        print(
            f"  [rev] E_oo={rec_rev['e_oo_pdft_ha']:.8f} Ha, in_sig={rec_rev['in_sig']:.4f}, "
            f"BO={rec_rev['mayer_bo_no']:.3f}, Ni_spin={rec_rev['total_active_ni_spin']:.3f}, "
            f"rev_delta_ev={rev_delta_ev:+.4f} eV (VB={rev_delta_vb_ev:+.4f} eV) ({rec_rev['wall_time_s']:.1f}s)",
            flush=True,
        )
        payload["points"].append(
            {
                "point_id": pid,
                "group": gp["group"],
                "label": gp["label"],
                "r_no_bohr": gp["r_no_bohr"],
                "adsorbate_xyz_bohr": gp["adsorbate_xyz_bohr"],
                "geometry_source": gp["geometry_source"],
                "setup_wall_time_s": ctx["setup_wall_s"],
                "rev_delta_ev": rev_delta_ev,
                "rev_delta_vb_1hop_ev": rev_delta_vb_ev,
                "forward": rec_fwd,
                "reverse": rec_rev,
            }
        )
        done_ids.add(pid)
        _save(payload)

    # Sort points by R(N-O) and evaluate final Section 1.4 decision rule
    payload["points"].sort(key=lambda p: p["r_no_bohr"])
    payload["decision"] = evaluate_decision_rule(payload["points"])
    payload["total_wall_time_s"] = float(time.perf_counter() - t0)
    _save(payload)

    print("\n=== D4 P1a Decision Verdict ===", flush=True)
    print(json.dumps(payload["decision"], indent=2), flush=True)
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['total_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
