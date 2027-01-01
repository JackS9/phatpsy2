#!/usr/bin/env python3
"""Stage M4 (MS-PDFT Phase B) diagnostic 1D crossing scans.

Runs and records:
1. LiF ADF-DZ/STO-6G SA(2)-CMS-PDFT (ftPBE, grid 4) avoided-crossing curve (R = 3.0..15.0 Bohr)
   vs SA(2)-CAS and PySCF-forge CMS-PDFT oracle at key points.
2. EO -> AA TS1 C1-O1 stretch (4.20..4.65 Bohr, SZ/STO-6G, SA(2)-CMS-PDFT ftPBE, grid 4).
3. NO/Ni(100) TS_diss 7-point PR #127 stretch grid (Ni4/Ni9(100) CAS(11e,11o), mask_hops=1,
   SA(2)-MaskedVB + CMS-PDFT ftPBE, slab_mode='s1', grid 4, fci_n_threads=4) — use
   --bench-ni100 to time the single R=3.0600 Bohr point first.
"""

from __future__ import annotations

import argparse
import copy
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phatpsy.correlation_remainder import _orthonormalize_spaces
from phatpsy.localized_vb import MaskedVB
from phatpsy.mc_pdft import STO6GAOEvaluator, build_molecular_grid, evaluate_cms_pdft_embedded
from phatpsy.multicenter_integrals import pyscf_jk_from_ctx
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.vb_driver import _atomic_num, run_localized_vb

HARTREE_TO_EV = 27.211386245988


def _make_lif_adfdz_cms_deck(r_bohr: float, *, grid_level: int = 4) -> CalculationDeck:
    specs = [{"role": "inactive", "atoms": ["Li1", "F1"]} for _ in range(5)]
    specs += [{"role": "active", "atoms": ["Li1", "F1"]} for _ in range(2)]
    ctrl = ControlConfig.localized_vb(
        basis="ADF-DZ",
        method="masked_vb",
        domain_mode="delocalized",
        vb_wavefunction="cas",
        core_embedding="all_electron",
        environment_embedding="none",
        integral_backend="sto_ng",
        sto_ng_primitives=6,
        vb_orbital_specs=specs,
        state_weights=[0.5, 0.5],
        mc_pdft_functional="ftpbe",
        mc_pdft_ms_method="cms",
        mc_pdft_grid_level=grid_level,
        max_cycles=300,
        convergence=1.0e-8,
    )
    return CalculationDeck(
        geometry=[
            AtomConfig(id="Li1", element="Li", xyz=[0.0, 0.0, 0.0], active=True),
            AtomConfig(id="F1", element="F", xyz=[0.0, 0.0, float(r_bohr)], active=True),
        ],
        net_spin=0,
        control=ctrl,
    )


def _run_ni4_ni9_cms_point(
    pt: Dict[str, Any],
    *,
    fci_n_threads: int = 4,
    grid_level: int = 4,
    max_cycles: int = 80,
    gtol: float = 1.0e-4,
    warm_orbs: List[np.ndarray] | None = None,
    ci_state: List[Any] | None = None,
) -> Dict[str, Any]:
    from phatpsy.embedding import FrozenEnvironmentAtom, embed_from_full_integrals
    from phatpsy.localized_vb import atom_basis
    from phatpsy.mask_expansion import (
        build_bonded_adjacency,
        expand_masks_by_hops,
        identify_core_orbitals,
    )
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.vb_driver import (
        _build_general_vb_setup,
        _core_shells_count,
        build_surface_reaction_vb_specs,
    )
    from tools.run_no_ni100_dissociation import _ni4_ni9_geometry
    from tools.run_ts_diss_diagnostic import BASIS, NET_SPIN, _make_adsorbate_atoms

    t0 = time.perf_counter()
    a_ni, s_ni = _ni4_ni9_geometry(BASIS)
    active_atoms = a_ni + _make_adsorbate_atoms(pt["adsorbate_xyz_bohr"])
    spectator_atoms = s_ni
    all_atoms = list(active_atoms) + list(spectator_atoms)
    vb_specs = build_surface_reaction_vb_specs(all_atoms, "no_dissociation_cas11_11", include_cores=False)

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
        all_specs, n_prim=6, return_pyscf_context=True, build_eri=False
    )
    try:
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
        atom_of = np.asarray(ints.atom_of, dtype=int)
        n_at = int(np.max(atom_of)) + 1
        coords = np.zeros((n_at, 3), dtype=float)
        atom_z_act = [28] * 4 + [7, 8]
        for ao_i, a_i in enumerate(atom_of):
            coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)
        adj = build_bonded_adjacency(atom_z_act, coords.tolist(), m_strict, atom_of, bond_scale=1.35)
        is_core = identify_core_orbitals(m_strict, roles, atom_of, atom_z_act, all_valence=True)
        m_1hop = expand_masks_by_hops(m_strict, roles, atom_of, adj, 1, is_core_flags=is_core)
        t_setup = time.perf_counter() - t0
        print(f"  [phase] pt={pt['point_index']} R={pt['r_no_bohr']:.4f} setup done in {t_setup:.2f}s (masks={[len(m) for m in m_1hop]})", flush=True)

        ci_cfg = {
            "mode": "cas",
            "state_weights": [0.5, 0.5],
            "fci_n_threads": int(fci_n_threads),
            "use_fortran_kernel": True,
        }
        mdl = MaskedVB(ints, roles, m_1hop, nelec_act, ci_solver_config=ci_cfg)
        x0 = mdl.pack(x0_seed) if warm_orbs is None else mdl.pack(warm_orbs)
        ci_st = ci_state if ci_state is not None else [None]
        t_opt0 = time.perf_counter()
        opt_res = mdl.optimize(x0, maxiter=int(max_cycles), gtol=float(gtol), ci_state=ci_st)
        t_opt = time.perf_counter() - t_opt0
        print(
            f"  [phase] pt={pt['point_index']} R={pt['r_no_bohr']:.4f} opt done in {t_opt:.2f}s "
            f"(conv={opt_res.success} nit={getattr(opt_res, 'nit', -1)} g={opt_res.grad_norm_proj:.3e} E={opt_res.fun:.8f})",
            flush=True,
        )

        orbs_opt = mdl.orbitals(opt_res.x)
        Xi_opt, Xa_opt = mdl.spaces(orbs_opt)
        Ci_opt, Ca_opt = _orthonormalize_spaces(Xi_opt, Xa_opt, ints.S)
        civecs = list(ci_st[0]) if isinstance(ci_st[0], list) and len(ci_st[0]) == 2 else None
        if civecs is None:
            raise RuntimeError("SA(2)-MaskedVB did not return 2 CI vectors in ci_state[0].")

        all_z = [int(_atomic_num(a)) for a in all_atoms]
        all_xyz = [[float(c) for c in a.xyz] for a in all_atoms]
        Ge = 0.5 * (C_env_all.T @ ab_ints.S @ C_env_all + (C_env_all.T @ ab_ints.S @ C_env_all).T)
        we, ve = np.linalg.eigh(Ge)
        C_env_orth = C_env_all @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
        L_bp = ints.L_backproj
        coul_fn = lambda D_mat: pyscf_jk_from_ctx(pyscf_ctx_ab, D_mat)[0]
        ao_eval_ab = STO6GAOEvaluator(ab_ints.basis, n_prim=6)
        mol_grid_ab = build_molecular_grid(
            all_z, all_xyz, grid_level=grid_level, grid_prune="nwchem_prune", radii_adjust="treutler"
        )
        t_cms0 = time.perf_counter()
        cms = evaluate_cms_pdft_embedded(
            ab_ints, ints, C_env_orth, L_bp, all_z, all_xyz,
            Ci_opt, Ca_opt, nelec_act, civecs,
            coulomb_eval_fn=coul_fn,
            weights=[0.5, 0.5],
            functional="ftpbe",
            slab_mode="s1",
            grid_level=grid_level,
            evaluator=ao_eval_ab,
            grid=mol_grid_ab,
            fci_n_threads=int(fci_n_threads),
        )
        t_cms = time.perf_counter() - t_cms0
        print(
            f"  [phase] pt={pt['point_index']} R={pt['r_no_bohr']:.4f} cms done in {t_cms:.2f}s "
            f"(E0={cms.root_energies_ha[0]:.8f} E1={cms.root_energies_ha[1]:.8f} gap={cms.excitation_energies_ev[1]:.4f} eV diab_conv={cms.diabatize_converged})",
            flush=True,
        )
        ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_rss_mb = ru_max / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_max / 1024.0
        return {
            "point_index": int(pt["point_index"]),
            "r_no_bohr": float(pt["r_no_bohr"]),
            "sa_converged": bool(opt_res.success),
            "sa_nit": int(getattr(opt_res, "nit", -1)),
            "sa_stop_reason": str(getattr(opt_res, "stop_reason", "")),
            "sa_grad_norm_proj": float(opt_res.grad_norm_proj),
            "sa_e_ha": float(opt_res.fun),
            "cas_root_energies_ha": list(cms.cas_root_energies_ha),
            "cas_gap_ev": float((cms.cas_root_energies_ha[1] - cms.cas_root_energies_ha[0]) * HARTREE_TO_EV),
            "cms_e_sa_ha": float(cms.sa_energy_ha),
            "cms_e0_ha": float(cms.root_energies_ha[0]),
            "cms_e1_ha": float(cms.root_energies_ha[1]),
            "cms_gap_ev": float(cms.excitation_energies_ev[1]),
            "heff_cas_ha": cms.heff_cas_ha,
            "heff_pdft_ha": cms.heff_pdft_ha,
            "diabat_rotation": cms.diabat_rotation,
            "diabatize_converged": bool(cms.diabatize_converged),
            "diabatize_grad_norm": float(cms.diabatize_grad_norm),
            "q_aa_ha": float(cms.q_aa_ha),
            "mask_lens": [int(len(m)) for m in m_1hop],
            "peak_rss_mb": float(peak_rss_mb),
            "setup_time_s": float(t_setup),
            "opt_time_s": float(t_opt),
            "cms_time_s": float(t_cms),
            "wall_time_s": float(time.perf_counter() - t0),
            "_orbs_opt": [o.copy() for o in orbs_opt],
            "_ci_state": [c.copy() for c in civecs],
        }
    finally:
        pyscf_ctx_ab.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-ni100", action="store_true", help="Benchmark 1 Ni4/Ni9(100) CAS(11,11) point (R=3.06 Bohr).")
    parser.add_argument("--ni100-7pt-only", action="store_true", help="Run ONLY the 7-point Ni4/Ni9(100) CAS(11,11) SA(2)+CMS-PDFT scan.")
    parser.add_argument("--include-ni100-7pt", action="store_true", help="Include full 7-point Ni4/Ni9(100) CAS(11,11) grid.")
    parser.add_argument("--max-cycles", type=int, default=80, help="Max SA-CASSCF Riemannian L-BFGS cycles per point.")
    parser.add_argument("--max-cycles-init", type=int, default=150, help="Max SA-CASSCF cycles for cold anchor pt 1 (R=2.78 Bohr).")
    parser.add_argument("--gtol", type=float, default=1.0e-4, help="SA-CASSCF projected gradient tolerance.")
    parser.add_argument("--checkpoint-dir", type=str, default="", help="Optional directory to save/resume pt_{idx}.json/.npz checkpoints.")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "data" / "diagnostics" / "no_ni100_sa2_cms_pdft_7pt.json"), help="Output JSON path for --ni100-7pt-only.")
    parser.add_argument("--fci-threads", type=int, default=4)
    args = parser.parse_args()

    from tools.generate_no_ni100_diabatic_stretch import build_stretch_geometries

    if args.bench_ni100:
        geoms = build_stretch_geometries()
        pt = geoms[2]  # R = 3.0600 Bohr
        print(f"Benchmarking Ni4/Ni9(100) CAS(11,11) SA(2)+CMS-PDFT at R={pt['r_no_bohr']:.4f} Bohr (threads={args.fci_threads}, max_cycles={args.max_cycles}, gtol={args.gtol})...", flush=True)
        row = _run_ni4_ni9_cms_point(
            pt, fci_n_threads=args.fci_threads, grid_level=4, max_cycles=args.max_cycles, gtol=args.gtol
        )
        row_clean = {k: v for k, v in row.items() if not k.startswith("_")}
        print(json.dumps(row_clean, indent=2), flush=True)
        return

    if args.ni100_7pt_only:
        t0_7 = time.perf_counter()
        geoms = build_stretch_geometries()
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_7: Dict[str, Any] = {
            "schema_version": "1.0",
            "stage": "Track1_NO_Ni100_M_R5_SA2_CMS_PDFT_7pt",
            "method": "SA(2)-MaskedVB CAS(11e,11o) mask_hops=1 + CMS-PDFT (ftPBE, slab_mode=s1, grid=4)",
            "basis": "SZ/STO-6G",
            "net_spin": 3,
            "functional": "ftpbe",
            "slab_mode": "s1",
            "grid_level": 4,
            "weights": [0.5, 0.5],
            "fci_threads": int(args.fci_threads),
            "max_cycles_init": int(args.max_cycles_init),
            "max_cycles": int(args.max_cycles),
            "gtol": float(args.gtol),
            "schedule": "outward_from_pt1: [1,2,3,4,5,6] then [0] seeded from pt1",
            "diagnostic_only": True,
            "points": [],
        }

        def _run_or_resume(
            pt_idx: int,
            *,
            max_cyc: int,
            warm_orbs_in: List[np.ndarray] | None,
            ci_st_in: List[Any] | None,
        ) -> tuple[Dict[str, Any], List[np.ndarray], List[Any]]:
            pt = geoms[pt_idx]
            ckpt_json = ckpt_dir / f"pt_{pt_idx}.json" if ckpt_dir is not None else None
            ckpt_npz = ckpt_dir / f"pt_{pt_idx}.npz" if ckpt_dir is not None else None
            if ckpt_json is not None and ckpt_npz is not None and ckpt_json.exists() and ckpt_npz.exists():
                row_loaded = json.loads(ckpt_json.read_text())
                with np.load(ckpt_npz) as zf:
                    orbs_arr = np.asarray(zf["orbs_opt"], dtype=float)
                    orbs_loaded = [orbs_arr[k].copy() for k in range(orbs_arr.shape[0])]
                    ci_loaded = [np.asarray(zf["civec_0"], dtype=float), np.asarray(zf["civec_1"], dtype=float)]
                print(
                    f"[7pt] Resumed pt {pt_idx} R={row_loaded['r_no_bohr']:.4f} from {ckpt_json} "
                    f"(conv={row_loaded['sa_converged']} CMS_E0={row_loaded['cms_e0_ha']:.6f})",
                    flush=True,
                )
                return row_loaded, orbs_loaded, ci_loaded

            seed_tag = "cold" if warm_orbs_in is None else "warm"
            print(f"[7pt] Running pt {pt_idx} R={pt['r_no_bohr']:.4f} Bohr ({seed_tag}, max_cycles={max_cyc})...", flush=True)
            row_run = _run_ni4_ni9_cms_point(
                pt,
                fci_n_threads=args.fci_threads,
                grid_level=4,
                max_cycles=max_cyc,
                gtol=args.gtol,
                warm_orbs=warm_orbs_in,
                ci_state=ci_st_in,
            )
            orbs_out = row_run.pop("_orbs_opt")
            ci_out = row_run.pop("_ci_state")
            if ckpt_json is not None and ckpt_npz is not None:
                ckpt_json.write_text(json.dumps(row_run, indent=2) + "\n")
                np.savez_compressed(
                    ckpt_npz,
                    orbs_opt=np.asarray(orbs_out, dtype=float),
                    civec_0=np.asarray(ci_out[0], dtype=float),
                    civec_1=np.asarray(ci_out[1], dtype=float),
                )
            print(
                f"[7pt] Done pt {row_run['point_index']} R={row_run['r_no_bohr']:.4f} "
                f"conv={row_run['sa_converged']} nit={row_run['sa_nit']} g={row_run['sa_grad_norm_proj']:.3e} "
                f"CMS_E0={row_run['cms_e0_ha']:.6f} CMS_E1={row_run['cms_e1_ha']:.6f} "
                f"gap={row_run['cms_gap_ev']:.4f} eV diab_conv={row_run['diabatize_converged']} "
                f"t={row_run['wall_time_s']:.1f}s rss={row_run['peak_rss_mb']:.0f}MB",
                flush=True,
            )
            return row_run, orbs_out, ci_out

        def _flush(row_add: Dict[str, Any]) -> None:
            out_7["points"] = [p for p in out_7["points"] if int(p["point_index"]) != int(row_add["point_index"])]
            out_7["points"].append(row_add)
            out_7["points"].sort(key=lambda p: int(p["point_index"]))
            out_7["wall_time_s"] = float(time.perf_counter() - t0_7)
            out_path.write_text(json.dumps(out_7, indent=2) + "\n")

        # Branch A: outward stretch [1, 2, 3, 4, 5, 6] starting cold at pt 1 (R=2.78 Bohr)
        pt1_orbs: List[np.ndarray] | None = None
        pt1_ci: List[Any] | None = None
        warm_orbs: List[np.ndarray] | None = None
        ci_st: List[Any] | None = None
        for idx in (1, 2, 3, 4, 5, 6):
            mc = int(args.max_cycles_init) if idx == 1 else int(args.max_cycles)
            row_i, orbs_i, ci_i = _run_or_resume(idx, max_cyc=mc, warm_orbs_in=warm_orbs, ci_st_in=ci_st)
            _flush(row_i)
            if idx == 1:
                pt1_orbs = orbs_i
                pt1_ci = ci_i
            warm_orbs = orbs_i
            ci_st = [ci_i]

        # Branch B: inward compression [0] (R=2.50 Bohr) seeded from pt 1
        row_0, _, _ = _run_or_resume(0, max_cyc=int(args.max_cycles), warm_orbs_in=pt1_orbs, ci_st_in=([pt1_ci] if pt1_ci is not None else None))
        _flush(row_0)
        print(f"Wrote {out_path} in {out_7['wall_time_s']:.2f}s", flush=True)
        return

    t0 = time.perf_counter()
    out: Dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "M4_MS_PDFT_Phase_B_CMS_PDFT",
        "functional": "ftpbe",
        "grid_level": 4,
        "weights": [0.5, 0.5],
        "lif_adfdz_crossing_scan": [],
        "eo_to_aa_ts1_scan": [],
        "no_ni100_ts_diss_scan": [],
    }

    # 1. LiF ADF-DZ/STO-6G SA(2)-CMS-PDFT avoided-crossing curve
    warm_lif = None
    for r_bohr in (3.0, 5.0, 7.0, 8.0, 9.0, 11.0, 13.0, 15.0):
        dk = _make_lif_adfdz_cms_deck(r_bohr, grid_level=4)
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_lif)
        warm_lif = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        ms = res["ms_pdft"]
        out["lif_adfdz_crossing_scan"].append({
            "r_bohr": float(r_bohr),
            "converged": bool(res["converged"]),
            "sa_cas_e_ha": float(res["total_energy"]),
            "cas_e0_ha": float(ms["cas_root_energies_ha"][0]),
            "cas_e1_ha": float(ms["cas_root_energies_ha"][1]),
            "cms_e_sa_ha": float(ms["sa_energy_ha"]),
            "cms_e0_ha": float(ms["root_energies_ha"][0]),
            "cms_e1_ha": float(ms["root_energies_ha"][1]),
            "cms_gap_ev": float(ms["excitation_energies_ev"][1]),
            "diabatize_converged": bool(ms["diabatize_converged"]),
            "diabatize_grad_norm": float(ms["diabatize_grad_norm"]),
        })
        print("LiF:", out["lif_adfdz_crossing_scan"][-1], flush=True)

    # 2. EO -> AA TS1 (7 pts, SZ/STO-6G, SA(2)-CMS-PDFT ftPBE, grid 4)
    base_ts1 = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "EO_to_Biradical_TS1_localized_vb.yaml")
    base_ts1.control.integral_backend = "sto_ng"
    base_ts1.control.sto_ng_primitives = 6
    base_ts1.control.core_embedding = "all_electron"
    base_ts1.control.environment_embedding = "none"
    base_ts1.control.state_weights = [0.5, 0.5]
    base_ts1.control.mc_pdft_functional = "ftpbe"
    base_ts1.control.mc_pdft_ms_method = "cms"
    base_ts1.control.mc_pdft_grid_level = 4
    base_ts1.control.max_cycles = 250
    base_ts1.control.convergence = 1.0e-7
    c1_xyz = np.asarray(base_ts1.geometry[0].xyz, dtype=float)
    o1_xyz = np.asarray(base_ts1.geometry[2].xyz, dtype=float)
    u_co = (o1_xyz - c1_xyz) / np.linalg.norm(o1_xyz - c1_xyz)
    warm_ts1 = None
    for r_co in (4.20, 4.30, 4.40, 4.45, 4.50, 4.55, 4.65):
        dk = copy.deepcopy(base_ts1)
        dk.geometry[2].xyz = (c1_xyz + r_co * u_co).tolist()
        res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_ts1)
        warm_ts1 = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
        ms = res["ms_pdft"]
        out["eo_to_aa_ts1_scan"].append({
            "r_co_bohr": float(r_co),
            "converged": bool(res["converged"]),
            "sa_cas_e_ha": float(res["total_energy"]),
            "cms_e_sa_ha": float(ms["sa_energy_ha"]),
            "cms_e0_ha": float(ms["root_energies_ha"][0]),
            "cms_e1_ha": float(ms["root_energies_ha"][1]),
            "cms_gap_ev": float(ms["excitation_energies_ev"][1]),
            "diabatize_converged": bool(ms["diabatize_converged"]),
            "diabatize_grad_norm": float(ms["diabatize_grad_norm"]),
        })
        print("TS1:", out["eo_to_aa_ts1_scan"][-1], flush=True)

    # 3. NO/Ni(100) TS_diss 7-point PR #127 grid (optional full 9-atom Ni4/Ni9 or NO/Ni2 screening)
    if args.include_ni100_7pt:
        geoms = build_stretch_geometries()
        warm_orbs = None
        ci_st = None
        for pt in geoms:
            row = _run_ni4_ni9_cms_point(
                pt, fci_n_threads=args.fci_threads, grid_level=4, max_cycles=args.max_cycles, gtol=args.gtol,
                warm_orbs=warm_orbs, ci_state=ci_st,
            )
            warm_orbs = row.pop("_orbs_opt")
            ci_st = [row.pop("_ci_state")]
            out["no_ni100_ts_diss_scan"].append(row)
            print("Ni4/Ni9:", row, flush=True)
    else:
        geoms = build_stretch_geometries()
        base_no = CalculationDeck.from_yaml(REPO_ROOT / "examples" / "NO_Ni2_bridge_Ndown.yaml")
        base_no.control.state_weights = [0.5, 0.5]
        base_no.control.mc_pdft_functional = "ftpbe"
        base_no.control.mc_pdft_ms_method = "cms"
        base_no.control.mc_pdft_slab_mode = "s1"
        base_no.control.mc_pdft_grid_level = 4
        base_no.control.max_cycles = 250
        base_no.control.convergence = 1.0e-7
        warm_no = None
        for pt in geoms:
            dk = copy.deepcopy(base_no)
            dk.geometry[2].xyz = list(pt["adsorbate_xyz_bohr"]["N1"])
            dk.geometry[3].xyz = list(pt["adsorbate_xyz_bohr"]["O1"])
            res = run_localized_vb(dk, quiet=True, warm_orbitals=warm_no)
            warm_no = res.get("localized_orbitals_embedded", res.get("localized_orbitals"))
            ms = res["ms_pdft"]
            out["no_ni100_ts_diss_scan"].append({
                "model": "NO_Ni2_bridge_screening",
                "point_index": int(pt["point_index"]),
                "r_no_bohr": float(pt["r_no_bohr"]),
                "converged": bool(res["converged"]),
                "sa_cas_e_ha": float(res["total_energy"]),
                "cms_e_sa_ha": float(ms["sa_energy_ha"]),
                "cms_e0_ha": float(ms["root_energies_ha"][0]),
                "cms_e1_ha": float(ms["root_energies_ha"][1]),
                "cms_gap_ev": float(ms["excitation_energies_ev"][1]),
                "diabatize_converged": bool(ms["diabatize_converged"]),
                "diabatize_grad_norm": float(ms["diabatize_grad_norm"]),
            })
            print("NO/Ni2:", out["no_ni100_ts_diss_scan"][-1], flush=True)

    out["wall_time_s"] = float(time.perf_counter() - t0)
    out_path = REPO_ROOT / "data" / "diagnostics" / "stage_m4_cms_pdft_scans.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['wall_time_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
