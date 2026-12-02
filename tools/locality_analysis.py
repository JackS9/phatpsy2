#!/usr/bin/env python3
"""Reproducible Stage 8 / Masked Orbital Optimization Stage 4 Locality-Cost Driver.

Evaluates the nested orbital-domain hierarchy M^(1) <= M^(2) <= ... <= M^(deloc)
at variationally optimized orbitals across the baseline molecular set
(H2O, N2, CO, HF, LiH) in DZ and ADF-TZP (all-electron STO-6G), cleanly separating
pure domain-restriction cost from constructed-seed error:

    E_CASCI(seed, M) - E_CASSCF
      = [E_opt(M) - E_CASSCF]            (Delta E_domain >= 0: pure locality cost)
      + [E_CASCI(seed, M) - E_opt(M)]    (Delta E_seed   >= 0: seed error removed)

and reporting gauge-invariant principal-angle own-atom character
(phatpsy.localized_vb.own_atom_character) alongside independent PySCF mcscf.CASSCF
references on the identical integral tensor.

Zero /tmp scratch files are used.

Usage:
    PYTHONPATH=. .venv/bin/python tools/locality_analysis.py
    PYTHONPATH=. .venv/bin/python tools/locality_analysis.py --bases DZ ADF-TZP --json-out /tmp/locality.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from phatpsy.builder import build_diatomic, build_molecule
from phatpsy.localized_vb import (
    MaskedVB,
    atom_basis,
    orthonormal_mo_guess,
    own_atom_character,
    pyscf_mean_field,
)
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.vb_driver import _atomic_num, _build_general_vb_setup, _core_shells_count

HARTREE_TO_EV = 27.211386245988

LADDER_RUNGS: Tuple[str, ...] = (
    "strict_1c",
    "bond_local_active",
    "bond_local_lp",
    "bond_local_h",
    "delocalized",
)

DEFAULT_SYSTEMS: Tuple[str, ...] = ("H2O", "N2", "CO", "HF", "LiH")
DEFAULT_BASES: Tuple[str, ...] = ("DZ", "ADF-TZP")


def build_baseline_deck(system: str, basis: str):
    """Return the canonical baseline CalculationDeck for ``system`` in ``basis``."""
    sys_u = system.strip().upper()
    if sys_u == "H2O":
        # Experimental equilibrium geometry: R_OH = 1.8088 Bohr, theta = 104.52 deg
        r_oh = 1.8088
        half_ang = np.deg2rad(104.52 * 0.5)
        y_h = float(r_oh * np.sin(half_ang))
        z_h = float(r_oh * np.cos(half_ang))
        return build_molecule(
            [
                ("O", [0.0, 0.0, 0.0], "up"),
                ("H", [0.0, y_h, z_h], "down"),
                ("H", [0.0, -y_h, z_h], "down"),
            ],
            basis=basis,
            net_spin=-1,
            units="bohr",
        )
    diatomics = {
        "N2": ("N", "N", 2.0744),
        "CO": ("C", "O", 2.132),
        "HF": ("H", "F", 1.7328),
        "LIH": ("Li", "H", 3.015),
    }
    if sys_u not in diatomics:
        raise ValueError(f"Unknown baseline system {system!r}; expected one of {DEFAULT_SYSTEMS}")
    e1, e2, r_bohr = diatomics[sys_u]
    return build_diatomic(e1, e2, r_bohr, basis=basis, spins=["up", "down"], net_spin=0, units="bohr")


def build_sto6g_integrals(active_atoms, basis: str):
    """Build exact all-electron STO-6G MolecularAOIntegrals for ``active_atoms``."""
    specs = [
        (
            float(_atomic_num(a)),
            tuple(float(v) for v in a.xyz),
            atom_basis(tuple(float(v) for v in a.xyz), a.element, basis),
        )
        for a in active_atoms
    ]
    return sto_ng_ao_integrals(specs, n_prim=6)


def build_nested_domain_ladder(
    active_atoms,
    ints,
) -> Tuple[List[str], Tuple[int, int], List[np.ndarray], Dict[str, List[np.ndarray]]]:
    """Construct the strictly nested 5-rung AO domain ladder for ``active_atoms``.

    Returns ``(roles, nelec_act, x0_seed_a, masks_by_rung)`` where for every orbital ``p``:
        M^(strict_1c)_p <= M^(bond_local_active)_p <= M^(bond_local_lp)_p
                        <= M^(bond_local_h)_p      <= M^(delocalized)_p.
    """
    roles_1c, masks_1c, nelec_act, x0_1c = _build_general_vb_setup(
        active_atoms, ints, "strict_1c", "all_electron", 0, 0, sto_ng_primitives=6
    )
    roles_bl, masks_bl, nelec_bl, x0_bl = _build_general_vb_setup(
        active_atoms, ints, "bond_local", "all_electron", 0, 0, sto_ng_primitives=6
    )
    assert roles_1c == roles_bl and nelec_act == nelec_bl

    nao = int(ints.nao)
    all_ao = np.arange(nao, dtype=int)
    n_atoms = len(active_atoms)
    atom_of = np.asarray(ints.atom_of, dtype=int)
    idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_atoms)]
    n_core_by_atom = [_core_shells_count(_atomic_num(a)) for a in active_atoms]

    # Identify core vs valence lone-pair inactive orbitals by dominant atom and core count
    core_count_seen = [0] * n_atoms
    is_core_orb: List[bool] = []
    owner_atom: List[int] = []
    for p, (r, m_1c) in enumerate(zip(roles_1c, masks_1c)):
        ia = int(atom_of[int(m_1c[0])])
        owner_atom.append(ia)
        if r == "inactive" and core_count_seen[ia] < n_core_by_atom[ia]:
            is_core_orb.append(True)
            core_count_seen[ia] += 1
        else:
            is_core_orb.append(False)

    # Bonded-neighbor AO union for each atom (for H2O: O bonded to H1,H2; H_i bonded to O;
    # for diatomics: A bonded to B)
    coords = np.array([a.xyz for a in active_atoms], dtype=float)
    neigh_ao_by_atom: List[np.ndarray] = []
    for ia in range(n_atoms):
        bonded = [ia]
        for ja in range(n_atoms):
            if ja == ia:
                continue
            dist = float(np.linalg.norm(coords[ia] - coords[ja]))
            if dist < 4.5:
                bonded.append(ja)
        # Keep non-H-H direct bonds on H2O clean (O is bonded to both H; H is bonded to O)
        if _atomic_num(active_atoms[ia]) == 1 and n_atoms > 2:
            bonded = [ia] + [ja for ja in range(n_atoms) if _atomic_num(active_atoms[ja]) > 1]
        neigh_ao_by_atom.append(np.sort(np.concatenate([idx_by_atom[j] for j in sorted(set(bonded))])))

    # Rung 1: strict_1c (all orbitals strictly 1c)
    m_r1 = [np.asarray(m, dtype=int) for m in masks_1c]
    # Rung 2: bond_local_active (1c cores, 1c valence lone pairs, 2c bond-local active)
    m_r2 = [
        np.asarray(np.union1d(m_r1[p], masks_bl[p]), dtype=int)
        for p in range(len(roles_1c))
    ]
    # Rung 3: bond_local_lp (Option 1: 1c cores, bond-local valence lone pairs, 2c bond-local active)
    m_r3 = []
    for p, r in enumerate(roles_1c):
        if r == "inactive" and not is_core_orb[p]:
            m_r3.append(np.asarray(np.union1d(m_r2[p], neigh_ao_by_atom[owner_atom[p]]), dtype=int))
        else:
            m_r3.append(m_r2[p].copy())
    # Rung 4: bond_local_h (1c cores; all valence inactive + active orbitals widened to full valence region)
    m_r4 = []
    for p in range(len(roles_1c)):
        if is_core_orb[p]:
            m_r4.append(m_r3[p].copy())
        else:
            m_r4.append(all_ao.copy())
    # Rung 5: delocalized (all orbitals including cores on full molecule)
    m_r5 = [all_ao.copy() for _ in range(len(roles_1c))]

    masks_by_rung = {
        "strict_1c": m_r1,
        "bond_local_active": m_r2,
        "bond_local_lp": m_r3,
        "bond_local_h": m_r4,
        "delocalized": m_r5,
    }
    return roles_1c, nelec_act, x0_bl, masks_by_rung


def _compute_own_atom_character_summary(
    ints,
    model: MaskedVB,
    x_opt: np.ndarray,
    active_atoms,
) -> Dict[str, Dict[str, List[float]]]:
    """Compute gauge-invariant own_atom_character per subspace and atom."""
    Xi, Xa = model.spaces(model.orbitals(x_opt))
    out: Dict[str, Dict[str, List[float]]] = {"inactive": {}, "active": {}}
    for space_name, W in (("inactive", Xi), ("active", Xa)):
        if W.shape[1] == 0:
            continue
        for ia, atom in enumerate(active_atoms):
            aid = atom.id or f"{atom.element}{ia + 1}"
            k_max = min(int(np.sum(ints.atom_of == ia)), W.shape[1])
            vals = own_atom_character(ints, W, ia, k_max)
            out[space_name][aid] = [round(float(v), 6) for v in vals]
    return out


def evaluate_system_ladder(
    system: str,
    basis: str,
    *,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run the full 5-rung nested domain ladder for ``(system, basis)`` and compare
    against independent PySCF mcscf.CASSCF on the identical integral tensor."""
    from pyscf import mcscf

    deck = build_baseline_deck(system, basis)
    deck.ensure_atom_ids()
    active_atoms = list(deck.geometry)
    ints = build_sto6g_integrals(active_atoms, basis)
    roles, nelec_act, x0_seed_a, masks_by_rung = build_nested_domain_ladder(active_atoms, ints)

    # Independent PySCF mcscf.CASSCF oracle on the exact same integral tensor
    n_i = sum(1 for r in roles if r == "inactive")
    n_a = sum(1 for r in roles if r == "active")
    nelec_tot = (n_i + nelec_act[0], n_i + nelec_act[1])
    with contextlib.redirect_stdout(io.StringIO()):
        mf = pyscf_mean_field(ints, nelec_tot, "RHF")

    prev_orbs: Sequence[np.ndarray] | None = None
    rung_results: List[Dict[str, Any]] = []
    deloc_model: MaskedVB | None = None
    deloc_x: np.ndarray | None = None

    for rung in LADDER_RUNGS:
        masks = masks_by_rung[rung]
        model = MaskedVB(ints, roles, masks, nelec_act)

        # Cold-start from Seed A restricted to current rung masks
        x0_cold = model.pack(x0_seed_a)
        res_cold = model.optimize(x0_cold, maxiter=maxiter, gtol=gtol)
        e_seed_a = float(res_cold.seed_energy)

        if prev_orbs is not None:
            x0_warm = model.pack(prev_orbs)
            res_warm = model.optimize(x0_warm, maxiter=maxiter, gtol=gtol)
            basin_diff = abs(float(res_cold.fun) - float(res_warm.fun))
            # Pick the strictly lower converged stationary point (if both converged)
            if res_warm.success and (not res_cold.success or res_warm.fun <= res_cold.fun):
                res_best = res_warm
            else:
                res_best = res_cold
        else:
            res_best = res_cold
            basin_diff = 0.0

        prev_orbs = model.orbitals(res_best.x)
        if rung == "delocalized":
            deloc_model = model
            deloc_x = res_best.x

        oac = _compute_own_atom_character_summary(ints, model, res_best.x, active_atoms)
        rung_results.append(
            {
                "rung": rung,
                "e_seed_ha": e_seed_a,
                "e_opt_ha": float(res_best.fun),
                "grad_norm_proj": float(res_best.grad_norm_proj),
                "converged": bool(res_best.success),
                "nit": int(res_best.nit),
                "cold_vs_warm_diff_ha": float(basin_diff),
                "own_atom_character": oac,
            }
        )

    assert deloc_model is not None and deloc_x is not None
    Xi_d, Xa_d = deloc_model.spaces(deloc_model.orbitals(deloc_x))
    with contextlib.redirect_stdout(io.StringIO()):
        mc = mcscf.CASSCF(mf, n_a, nelec_act)
        mc.verbose = 0
        mc.conv_tol = 1.0e-10
        mc.conv_tol_grad = 1.0e-7
        mc.kernel(mo_coeff=orthonormal_mo_guess(Xi_d, Xa_d, ints.S))
    e_casscf = float(mc.e_tot)

    # Populate exact decomposition: apparent = domain + seed
    for row in rung_results:
        row["e_casscf_ha"] = e_casscf
        row["delta_e_apparent_ha"] = float(row["e_seed_ha"] - e_casscf)
        row["delta_e_domain_ha"] = float(row["e_opt_ha"] - e_casscf)
        row["delta_e_seed_ha"] = float(row["e_seed_ha"] - row["e_opt_ha"])
        row["delta_e_domain_ev"] = float(row["delta_e_domain_ha"] * HARTREE_TO_EV)
        row["delta_e_seed_ev"] = float(row["delta_e_seed_ha"] * HARTREE_TO_EV)

    return {
        "system": system,
        "basis": basis,
        "nao": int(ints.nao),
        "n_inactive": int(n_i),
        "n_active": int(n_a),
        "nelec_act": [int(nelec_act[0]), int(nelec_act[1])],
        "e_casscf_ha": e_casscf,
        "rungs": rung_results,
    }


def format_markdown_table(results: Sequence[Dict[str, Any]]) -> str:
    """Format Stage 4 locality-cost results as a GitHub-flavored Markdown table."""
    lines = [
        "| System (Basis) | Rung | $E_{\\text{CASCI}}(\\text{seed})$ (Ha) | $E_{\\text{opt}}$ (Ha) | $\\Delta E_{\\text{domain}}$ (eV) | $\\Delta E_{\\text{seed}}$ (eV) | $\\|\\mathbf{g}^{\\text{proj}}\\|_\\infty$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for entry in results:
        label = f"{entry['system']} (`{entry['basis']}`)"
        for r in entry["rungs"]:
            lines.append(
                f"| {label} | `{r['rung']}` | {r['e_seed_ha']:.7f} | {r['e_opt_ha']:.7f} "
                f"| {r['delta_e_domain_ev']:+.4f} | {r['delta_e_seed_ev']:+.4f} | {r['grad_norm_proj']:.2e} |"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 8 / Stage 4 nested-domain locality-cost benchmark")
    parser.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS), help="Baseline molecules to run")
    parser.add_argument("--bases", nargs="+", default=list(DEFAULT_BASES), help="STO basis sets to run")
    parser.add_argument("--maxiter", type=int, default=600, help="Max Riemannian L-BFGS iterations per rung")
    parser.add_argument("--gtol", type=float, default=1.0e-6, help="Projected gradient infinity-norm tolerance")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    args = parser.parse_args(argv)

    all_results: List[Dict[str, Any]] = []
    for basis in args.bases:
        for sys_name in args.systems:
            res = evaluate_system_ladder(sys_name, basis, maxiter=args.maxiter, gtol=args.gtol)
            all_results.append(res)
            if not args.markdown:
                print(f"\n=== {sys_name} ({basis}) | E_CASSCF = {res['e_casscf_ha']:.10f} Ha ===")
                for r in res["rungs"]:
                    print(
                        f"  {r['rung']:18s}: E_seed={r['e_seed_ha']:13.7f}  E_opt={r['e_opt_ha']:13.7f}  "
                        f"dE_dom={r['delta_e_domain_ev']:+7.4f} eV  dE_seed={r['delta_e_seed_ev']:+7.4f} eV  "
                        f"|g|={r['grad_norm_proj']:.2e}  nit={r['nit']:3d}  ok={r['converged']}"
                    )

    if args.markdown:
        print(format_markdown_table(all_results))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
