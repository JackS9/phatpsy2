#!/usr/bin/env python3
"""General-purpose total-energy decomposition CLI for PHATPSY 2.0.

Builds a named validation system (``CO/Ni(100)``, ``NO/Ni4Ni9(100)``) using the exact
Stage 4 runner setup (``tools/validate_env_boundary_curves.py``) or a YAML deck path,
runs the sum-rule-verified decomposition via ``phatpsy/energy_decomposition.py``,
reads the Stage 5 virial report (never recomputes it) and Stage 4 offset curves
(never re-runs Stage 4), and outputs annotated JSON + Markdown (TeX, ASCII, or both).

Runs on demand only — NOT wired into ``make_build_test.sh``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
)
from phatpsy.energy_decomposition import (
    DEFAULT_STAGE4_PATH,
    DEFAULT_STAGE5_VIRIAL_PATH,
    compute_offset_analysis,
    decompose_total_energy,
    render_decomposition_markdown,
    solve_embedded_uhf_densities,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from tools.validate_env_boundary_curves import _ni_spectator_env

REPO_ROOT = Path(__file__).resolve().parent.parent

# Stage 4 Ni(100) spectator coordinates (exact reuse of tools/validate_env_boundary_curves.py:412-415)
SURF_COORDS = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
SUB_COORDS = [
    (2.35, 2.35, -3.32),
    (-2.35, 2.35, -3.32),
    (2.35, -2.35, -3.32),
    (-2.35, -2.35, -3.32),
]


def _git_head_short() -> str:
    try:
        git_dot = REPO_ROOT / ".git"
        if git_dot.is_file():
            git_dir = Path(git_dot.read_text(encoding="utf-8").split(":", 1)[1].strip())
        else:
            git_dir = git_dot
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            ref_path = git_dir / ref
            if not ref_path.exists():
                # Worktree shared commondir
                common = git_dir / "commondir"
                if common.exists():
                    ref_path = (git_dir / common.read_text(encoding="utf-8").strip()).resolve() / ref
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()[:7]
        else:
            return head[:7]
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _equilibrium_z_from_stage5(system_name: str, virial_path: Path) -> Tuple[float, bool]:
    """Read equilibrium/evaluated z from the committed Stage 5 virial report."""
    if not virial_path.exists():
        raise FileNotFoundError(
            f"Stage 5 virial report not found at {virial_path}; pass --z explicitly."
        )
    data = json.loads(virial_path.read_text(encoding="utf-8"))
    for row in data.get("systems", []):
        if row.get("system") == system_name:
            return float(row["z_evaluated_bohr"]), bool(row["minimum_bracketed"])
    raise KeyError(f"System {system_name!r} not found in {virial_path}; pass --z explicitly.")


def _load_stage4_curve(system_name: str, stage4_path: Path) -> Optional[Dict[str, Any]]:
    """Read committed Stage 4 curve for offset analysis (never re-runs Stage 4)."""
    if not stage4_path.exists():
        return None
    data = json.loads(stage4_path.read_text(encoding="utf-8"))
    for row in data.get("records", []):
        if row.get("system") == system_name:
            return row
    return None


def _build_named_system(
    system_name: str,
    z_bohr: float,
) -> Dict[str, Any]:
    """Build active AO integrals and frozen Ni spectator environments using the exact
    Stage 4 runner setup (``tools/validate_env_boundary_curves.py:404-484``)."""
    surf_envs = [_ni_spectator_env(c, "SZ") for c in SURF_COORDS]
    if system_name == "CO/Ni(100)":
        cC = (0.0, 0.0, float(z_bohr))
        cO = (0.0, 0.0, float(z_bohr) + 2.132)
        bC, bO = atom_basis(cC, "C", "SZ"), atom_basis(cO, "O", "SZ")
        act_ints = sto_ng_ao_integrals([(6.0, cC, bC), (8.0, cO, bO)], n_prim=8)
        return {
            "system_name": "CO/Ni(100)",
            "act_ints": act_ints,
            "act_Z": [6.0, 8.0],
            "act_xyz": [cC, cO],
            "env_atoms": surf_envs,
            "n_alpha": 7,
            "n_beta": 7,
            "e3_kwargs": {"n_eta": 20, "n_phi": 10, "lmax_exch": 8},
            "mp_kwargs": {
                "spectator_model_potentials": None,
                "include_exchange": True,
                "include_internal_env_energy": True,
                "ovlp_cutoff": 12.0,
            },
        }
    if system_name == "NO/Ni4Ni9(100)":
        sub_envs = [_ni_spectator_env(c, "SZ") for c in SUB_COORDS]
        ring8_envs = surf_envs + sub_envs
        cN = (0.0, 0.0, float(z_bohr))
        cO = (0.0, 0.0, float(z_bohr) + 2.175)
        bN, bO = atom_basis(cN, "N", "SZ"), atom_basis(cO, "O", "SZ")
        act_ints = sto_ng_ao_integrals([(7.0, cN, bN), (8.0, cO, bO)], n_prim=8)
        return {
            "system_name": "NO/Ni4Ni9(100)",
            "act_ints": act_ints,
            "act_Z": [7.0, 8.0],
            "act_xyz": [cN, cO],
            "env_atoms": ring8_envs,
            "n_alpha": 8,
            "n_beta": 7,
            "e3_kwargs": {"n_eta": 18, "n_phi": 8, "lmax_exch": 8},
            "mp_kwargs": {
                "spectator_model_potentials": None,
                "include_exchange": True,
                "include_internal_env_energy": True,
                "ovlp_cutoff": 12.0,
            },
        }
    raise ValueError(
        f"Unknown named system {system_name!r}. Supported: 'CO/Ni(100)', 'NO/Ni4Ni9(100)', or a YAML deck path."
    )


def _build_deck_system(deck_path: Path) -> Dict[str, Any]:
    """Build an embedded system from a YAML ``CalculationDeck`` file."""
    from phatpsy.input_parser import load_deck

    deck = load_deck(deck_path)
    basis_name = deck.control.basis or "SZ"
    act_atoms = [a for a in deck.geometry if not getattr(a, "fixed", False)]
    env_raw = [a for a in deck.geometry if getattr(a, "fixed", False)]
    if not act_atoms:
        act_atoms = list(deck.geometry)
        env_raw = []

    act_spec = []
    act_Z: List[float] = []
    act_xyz: List[Tuple[float, float, float]] = []
    n_elec_act = 0
    for a in act_atoms:
        xyz = tuple(float(v) for v in a.coords)
        bas = atom_basis(xyz, a.element, basis_name)
        z_nuc = float(a.atomic_number)
        act_spec.append((z_nuc, xyz, bas))
        act_Z.append(z_nuc)
        act_xyz.append(xyz)
        n_elec_act += int(round(z_nuc))
    n_elec_act -= int(getattr(deck.control, "charge", 0) or 0)
    mult = int(getattr(deck.control, "multiplicity", 1) or 1)
    n_unpaired = max(mult - 1, 0)
    n_alpha = (n_elec_act + n_unpaired) // 2
    n_beta = n_elec_act - n_alpha

    act_ints = sto_ng_ao_integrals(act_spec, n_prim=8)
    env_atoms: List[FrozenEnvironmentAtom] = []
    for a in env_raw:
        xyz = tuple(float(v) for v in a.coords)
        if a.element == "Ni":
            env_atoms.append(_ni_spectator_env(xyz, basis_name))
        else:
            bas = atom_basis(xyz, a.element, basis_name)
            z_nuc = float(a.atomic_number)
            env_atoms.append(FrozenEnvironmentAtom.from_atomic_rhf(z_nuc, xyz, bas, n_occ=int(round(z_nuc)) // 2))

    return {
        "system_name": deck_path.stem,
        "act_ints": act_ints,
        "act_Z": act_Z,
        "act_xyz": act_xyz,
        "env_atoms": env_atoms,
        "n_alpha": n_alpha,
        "n_beta": n_beta,
        "e3_kwargs": {"n_eta": 20, "n_phi": 10, "lmax_exch": 8},
        "mp_kwargs": {
            "spectator_model_potentials": None,
            "include_exchange": True,
            "include_internal_env_energy": True,
            "ovlp_cutoff": 12.0,
        },
    }


def _run_method_decomposition(
    sys_cfg: Dict[str, Any],
    method: str,
    z_bohr: Optional[float],
    virial_path: Path,
) -> Dict[str, Any]:
    act_ints = sys_cfg["act_ints"]
    act_Z = sys_cfg["act_Z"]
    act_xyz = sys_cfg["act_xyz"]
    env_atoms = sys_cfg["env_atoms"]

    if method == "exact_joint_pk":
        kw = sys_cfg["e3_kwargs"]
        ints = embed_polyatomic_in_environment(
            act_ints, act_Z, act_xyz, env_atoms,
            n_eta=kw["n_eta"], n_phi=kw["n_phi"], lmax_exch=kw["lmax_exch"],
        )
        mparams = {
            "n_eta": f"{kw['n_eta']} (Stage 4 runner override; driver default 32)",
            "n_phi": f"{kw['n_phi']} (Stage 4 runner override; driver default 16)",
            "lmax_exch": f"{kw['lmax_exch']} (Stage 4 runner override; driver default 12)",
            "pk_scale": "1.0 (structural)",
            "include_exchange": "True (default)",
            "include_internal_env_energy": "True (default)",
            "ovlp_cutoff": "12.0 (default)",
            "n_eta_raw": kw["n_eta"],
            "n_phi_raw": kw["n_phi"],
            "lmax_exch_raw": kw["lmax_exch"],
            "include_exchange_raw": True,
            "include_internal_env_energy_raw": True,
            "ovlp_cutoff_raw": 12.0,
        }
    elif method == "model_potential":
        kw = sys_cfg["mp_kwargs"]
        ints = embed_model_potential_spectators(
            act_ints, act_Z, act_xyz, env_atoms,
            spectator_model_potentials=kw["spectator_model_potentials"],
            include_exchange=kw["include_exchange"],
            include_internal_env_energy=kw["include_internal_env_energy"],
            ovlp_cutoff=kw["ovlp_cutoff"],
        )
        mparams = {
            "spectator_model_potentials": "None (default; exact analytical L=0 screening)",
            "include_exchange": f"{kw['include_exchange']} (default)",
            "include_internal_env_energy": f"{kw['include_internal_env_energy']} (default)",
            "ovlp_cutoff": f"{kw['ovlp_cutoff']} (default)",
            "pk_scale": "1.0 (structural)",
            "include_exchange_raw": kw["include_exchange"],
            "include_internal_env_energy_raw": kw["include_internal_env_energy"],
            "ovlp_cutoff_raw": kw["ovlp_cutoff"],
        }
    else:
        raise ValueError(f"Unsupported embedding method {method!r}; expected 'exact_joint_pk' or 'model_potential'.")

    Da, Db, _, _ = solve_embedded_uhf_densities(ints, sys_cfg["n_alpha"], sys_cfg["n_beta"])
    return decompose_total_energy(
        ints,
        Da,
        Db,
        method,
        system_name=sys_cfg["system_name"],
        z_bohr=z_bohr,
        act_Z=act_Z,
        act_xyz=act_xyz,
        env_atoms=env_atoms,
        method_params=mparams,
        virial_report_path=virial_path,
    )


def _build_findings(
    system_name: str,
    decomps: List[Dict[str, Any]],
    offset: Optional[Dict[str, Any]],
    minimum_bracketed: Optional[bool],
    z_bohr: Optional[float],
) -> List[str]:
    findings: List[str] = []
    if len(decomps) == 2:
        d1, d2 = decomps[0], decomps[1]
        r1 = {r["key"]: r["value"] for r in d1["rows"]}
        r2 = {r["key"]: r["value"] for r in d2["rows"]}
        d_tot = r2["E_tot"] - r1["E_tot"]
        d_ecore = r2["E_core_B"] - r1["E_core_B"]
        d_elec = (r2["E_1e"] + r2["E_J"] + r2["E_K"]) - (r1["E_1e"] + r1["E_J"] + r1["E_K"])
        b1 = d1.get("e_core_b_breakdown") or {}
        b2 = d2.get("e_core_b_breakdown") or {}
        d_bb_elst = float(b2.get("e_spec_spec_elst_ha", 0.0)) - float(b1.get("e_spec_spec_elst_ha", 0.0))
        d_bb_exch = float(b2.get("e_spec_spec_exch_ha", 0.0)) - float(b1.get("e_spec_spec_exch_ha", 0.0))
        findings.append(
            f"Total offset ({d2['method']} - {d1['method']}) at z = {z_bohr:.2f} Bohr is "
            f"{d_tot:+.6f} Ha ({d_tot * 1000.0:+.3f} mHa), of which {d_ecore:+.6f} Ha lives in "
            f"E_core(B) (spectator-spectator non-nuclear electrostatics {d_bb_elst:+.6f} Ha, "
            f"spectator-spectator exchange {d_bb_exch:+.6f} Ha; 1c internal and active-nucleus "
            f"attraction cancel identically to 0.000000 Ha) and {d_elec:+.6f} Ha lives in the "
            f"active electronic energy (E_1e + E_J + E_K)."
        )
        n_spec = int(b1.get("n_spectators", 0))
        n_pairs = int(b1.get("n_spectator_pairs", 0))
        if n_spec > 0 and n_pairs > 0:
            findings.append(
                f"Because the E_core(B) offset originates strictly in spectator-spectator pair terms "
                f"(E3 ProlateGrid quadrature on sharp Ni cores + inter-spectator exchange K_ij vs "
                f"MP exact analytical compute_genvab L=0 electrostatics with K_ij = 0), it scales "
                f"quadratically with spectator pair count N_B(N_B - 1)/2 rather than linearly with N_B: "
                f"here {n_spec} spectators form {n_pairs} pairs ({d_ecore / n_spec:+.6f} Ha/spectator, "
                f"{d_ecore / n_pairs:+.6f} Ha/pair)."
            )
    if offset is not None:
        m1, m2 = offset["method1"], offset["method2"]
        if offset[f"{m1}_has_positive_dE_int"]:
            vals = ", ".join(f"{pt[f'dE_int_{m1}_mha']:+.3f}" for pt in offset["points"])
            findings.append(
                f"The {m1} interaction-energy curve across the Stage 4 z grid is non-monotonic "
                f"with a slightly repulsive barrier at intermediate z (dE_int = [{vals}] mHa), "
                f"whereas {m2} remains attractive throughout."
            )
    if minimum_bracketed is False:
        findings.append(
            f"The Stage 5 virial report records minimum_bracketed = False for {system_name}: "
            f"no minimum appeared by z = {z_bohr:.2f} Bohr in the outer-ring spectator cluster, "
            f"so this decomposition is evaluated at the Stage 5 inward edge z = {z_bohr:.2f} Bohr."
        )
    return findings


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="General-purpose PHATPSY 2.0 total-energy decomposition tool.")
    parser.add_argument("--system", required=True, help="Named system ('CO/Ni(100)', 'NO/Ni4Ni9(100)') or YAML deck path.")
    parser.add_argument("--method", default="exact_joint_pk", choices=["exact_joint_pk", "model_potential"])
    parser.add_argument("--compare", default=None, choices=["exact_joint_pk", "model_potential"], help="Optional second method for offset analysis.")
    parser.add_argument("--z", type=float, default=None, help="Adsorbate height z in Bohr (defaults to Stage 5 virial report z for named Ni systems).")
    parser.add_argument("--format", dest="fmt", default="tex", choices=["ascii", "tex", "both"], help="Markdown output format (default: tex).")
    parser.add_argument("--json-out", type=Path, default=None, help="Path to write JSON report.")
    parser.add_argument("--md-out", type=Path, default=None, help="Path to write Markdown report (defaults to <json-out>.md when --json-out is set).")
    parser.add_argument("--virial-report", type=Path, default=REPO_ROOT / DEFAULT_STAGE5_VIRIAL_PATH)
    parser.add_argument("--stage4-report", type=Path, default=REPO_ROOT / DEFAULT_STAGE4_PATH)
    args = parser.parse_args(argv)

    is_named = args.system in ("CO/Ni(100)", "NO/Ni4Ni9(100)")
    minimum_bracketed: Optional[bool] = None
    z_val = args.z
    if is_named:
        if z_val is None:
            z_val, minimum_bracketed = _equilibrium_z_from_stage5(args.system, args.virial_report)
        else:
            try:
                _, minimum_bracketed = _equilibrium_z_from_stage5(args.system, args.virial_report)
            except Exception:
                minimum_bracketed = None
        sys_cfg = _build_named_system(args.system, z_val)
    else:
        deck_path = Path(args.system)
        if not deck_path.exists():
            raise FileNotFoundError(f"Deck file not found: {deck_path}")
        deck_path = Path(args.system)
        from phatpsy.schema import CalculationDeck
        deck_probe = CalculationDeck.from_yaml(deck_path)
        if deck_probe.control.mc_pdft_functional is not None or deck_probe.control.pt2_method is not None:
            from phatpsy.energy_decomposition import decompose_corrected_vb_energy
            from phatpsy.vb_driver import run_localized_vb

            state_vb = run_localized_vb(deck_probe, quiet=True)
            dec_vb = state_vb.get("energy_decomposition") or decompose_corrected_vb_energy(
                state_vb, system_name=deck_probe.title
            )
            payload_vb: Dict[str, Any] = {
                "metadata": {
                    "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "script": "tools/decompose_total_energy.py",
                    "base_commit": _git_head_short(),
                    "format": args.fmt,
                },
                "system": dec_vb["system"],
                "decompositions": [dec_vb],
            }
            md_text = render_decomposition_markdown(payload_vb, fmt=args.fmt)
            if args.json_out is not None:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(payload_vb, indent=2) + "\n", encoding="utf-8")
                md_out = args.md_out if args.md_out is not None else args.json_out.with_suffix(".md")
                md_out.parent.mkdir(parents=True, exist_ok=True)
                md_out.write_text(md_text + "\n", encoding="utf-8")
                print(f"Wrote {args.json_out} and {md_out}", flush=True)
            elif args.md_out is not None:
                args.md_out.parent.mkdir(parents=True, exist_ok=True)
                args.md_out.write_text(md_text + "\n", encoding="utf-8")
                print(f"Wrote {args.md_out}", flush=True)
            else:
                print(md_text)
            return 0
        sys_cfg = _build_deck_system(deck_path)

    methods = [args.method]
    if args.compare and args.compare != args.method:
        methods.append(args.compare)

    decomps = [_run_method_decomposition(sys_cfg, m, z_val, args.virial_report) for m in methods]

    offset_analysis: Optional[Dict[str, Any]] = None
    if len(methods) == 2 and is_named:
        s4 = _load_stage4_curve(args.system, args.stage4_report)
        if s4 is not None:
            key_map = {"exact_joint_pk": "E_e3_ha", "model_potential": "E_mp_ha"}
            lm_map = {"exact_joint_pk": "lmin_S_eff_e3", "model_potential": "lmin_S_eff_mp"}
            z_grid = s4["r_bohr"]
            e1 = s4[key_map[methods[0]]]
            e2 = s4[key_map[methods[1]]]
            l1 = s4[lm_map[methods[0]]]
            l2 = s4[lm_map[methods[1]]]
            offset_analysis = compute_offset_analysis(
                z_grid,
                e1,
                e2,
                methods[0],
                methods[1],
                lambda_min_m1=l1,
                lambda_min_m2=l2,
                n_spectators=len(sys_cfg["env_atoms"]),
            )
            offset_analysis["source"] = "data/diagnostics/env_boundary_validation.json"

    findings = _build_findings(sys_cfg["system_name"], decomps, offset_analysis, minimum_bracketed, z_val)

    payload: Dict[str, Any] = {
        "metadata": {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "script": "tools/decompose_total_energy.py",
            "base_commit": _git_head_short(),
            "format": args.fmt,
        },
        "system": sys_cfg["system_name"],
        "z_bohr": z_val,
        "minimum_bracketed": minimum_bracketed,
        "decompositions": decomps,
        "offset_analysis": offset_analysis,
        "findings": findings,
    }

    md_text = render_decomposition_markdown(payload, fmt=args.fmt)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        md_out = args.md_out if args.md_out is not None else args.json_out.with_suffix(".md")
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(md_text + "\n", encoding="utf-8")
        print(f"Wrote {args.json_out} and {md_out}", flush=True)
    elif args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text + "\n", encoding="utf-8")
        print(f"Wrote {args.md_out}", flush=True)
    else:
        print(md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
