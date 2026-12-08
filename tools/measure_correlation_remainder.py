#!/usr/bin/env python3
"""Measurement tool for the correlation-remainder dataset (ROADMAP:242).

Stage 1 produces Block (a): H2, LiH, HF, H2O, N2, CO, NO at DZ and DZP
(equilibrium + bond stretches), writing full-precision JSON to
``data/diagnostics/correlation_remainder.json``.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=. .venv/bin/python tools/measure_correlation_remainder.py --block a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from phatpsy.correlation_remainder import (
    BLOCK_A_BASES,
    BLOCK_A_SPECS,
    BLOCK_B_BASES,
    BLOCK_B_ORDER,
    BLOCK_C_BASES,
    BLOCK_C_FRAG_REFS,
    BLOCK_C_ORDER,
    BLOCK_C_SPECS,
    BLOCK_D_BASIS,
    BLOCK_D_ORDER,
    BLOCK_E_BASES,
    BLOCK_E_ORDER,
    THRESHOLDS,
    measure_block_b_entry,
    measure_block_c_entry,
    measure_block_c_fragment_ref,
    measure_block_d_cross_check,
    measure_block_d_entry,
    measure_block_e_entry,
    measure_entry,
    pin_single_thread_env,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "correlation_remainder.json"


def run_block_a(
    *,
    systems: Sequence[str] = tuple(BLOCK_A_SPECS.keys()),
    bases: Sequence[str] = BLOCK_A_BASES,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run all Block (a) systems and return the complete dataset payload."""
    pin_single_thread_env()
    entries: List[Dict[str, Any]] = []
    for basis in bases:
        for system in systems:
            r_grid = BLOCK_A_SPECS[system]["r_grid"]
            prev_vb_orbs = None
            for idx, r_bohr in enumerate(r_grid):
                r_label = "eq" if idx == 0 else f"stretch_{idx}"
                entry, prev_vb_orbs = measure_entry(
                    system,
                    basis,
                    float(r_bohr),
                    block="a",
                    r_label=r_label,
                    maxiter=maxiter,
                    gtol=gtol,
                    prev_vb_orbs=prev_vb_orbs,
                    return_vb_orbs=True,
                )
                entries.append(entry)
                print(
                    f"[block a] {system:3s} {basis:3s} R={r_bohr:6.4f} ({r_label:9s}) | "
                    f"ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
                    f"dE_corr={entry['delta_e_corr_mha']:7.4f} mHa ({entry['delta_e_corr_ev']:6.4f} eV) | "
                    f"oracle={entry['reference']['oracle_parity_ha']:.2e} | "
                    f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
                    f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
                    flush=True,
                )

    return {
        "schema_version": "1.0",
        "plan": "docs/development/correlation-remainder-measurement-plan.md",
        "generated_by": "tools/measure_correlation_remainder.py",
        "threads_pinned": 1,
        "thresholds": THRESHOLDS,
        "blocks": ["a"],
        "entries": entries,
    }


def run_block_a_erratum(
    *,
    systems: Sequence[str] = ("H2", "N2"),
    bases: Sequence[str] = BLOCK_A_BASES,
    existing_path: Path = DEFAULT_OUTPUT,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Re-measure affected Block (a) homonuclear entries (H2, N2) in place, preserving all others."""
    pin_single_thread_env()
    if not existing_path.is_file():
        raise FileNotFoundError(f"Existing dataset required for erratum mode: {existing_path}")
    existing = json.loads(existing_path.read_text(encoding="utf-8"))
    replacements: Dict[tuple, Dict[str, Any]] = {}
    for basis in bases:
        for system in systems:
            r_grid = BLOCK_A_SPECS[system]["r_grid"]
            prev_vb_orbs = None
            for idx, r_bohr in enumerate(r_grid):
                r_label = "eq" if idx == 0 else f"stretch_{idx}"
                entry, prev_vb_orbs = measure_entry(
                    system,
                    basis,
                    float(r_bohr),
                    block="a",
                    r_label=r_label,
                    maxiter=maxiter,
                    gtol=gtol,
                    prev_vb_orbs=prev_vb_orbs,
                    return_vb_orbs=True,
                )
                replacements[(system, basis, r_label)] = entry
                print(
                    f"[block a erratum] {system:3s} {basis:3s} R={r_bohr:6.4f} ({r_label:9s}) | "
                    f"ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
                    f"E_VB={entry['e_vb_ha']:12.6f} | "
                    f"dE_corr={entry['delta_e_corr_mha']:7.4f} mHa ({entry['delta_e_corr_ev']:6.4f} eV) | "
                    f"oracle={entry['reference']['oracle_parity_ha']:.2e} | "
                    f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
                    f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
                    flush=True,
                )

    updated_entries: List[Dict[str, Any]] = []
    replaced_count = 0
    for old_entry in existing["entries"]:
        key = (old_entry.get("system"), old_entry.get("basis"), old_entry.get("r_label"))
        if old_entry.get("block") == "a" and key in replacements:
            updated_entries.append(replacements[key])
            replaced_count += 1
        else:
            updated_entries.append(old_entry)
    assert replaced_count == len(replacements), (
        f"Expected to replace {len(replacements)} entries, replaced {replaced_count}"
    )

    return {
        "schema_version": existing.get("schema_version", "1.0"),
        "plan": existing.get("plan", "docs/development/correlation-remainder-measurement-plan.md"),
        "generated_by": existing.get("generated_by", "tools/measure_correlation_remainder.py"),
        "threads_pinned": 1,
        "thresholds": existing.get("thresholds", THRESHOLDS),
        "blocks": list(existing.get("blocks", ["a", "b", "c"])),
        "entries": updated_entries,
    }


def run_block_b(
    *,
    path_points: Sequence[str] = BLOCK_B_ORDER,
    bases: Sequence[str] = BLOCK_B_BASES,
    existing_path: Path = DEFAULT_OUTPUT,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run Block (b) EO->AA stationary points and append to existing Block (a) dataset."""
    pin_single_thread_env()
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        kept_entries = [e for e in existing.get("entries", []) if e.get("block") != "b"]
        blocks = list(existing.get("blocks", ["a"]))
        if "b" not in blocks:
            blocks.append("b")
    else:
        kept_entries = []
        blocks = ["b"]

    new_entries: List[Dict[str, Any]] = []
    for basis in bases:
        prev_vb_orbs = None
        for pt in path_points:
            entry, prev_vb_orbs = measure_block_b_entry(
                pt,
                basis,
                repo_root=REPO_ROOT,
                maxiter=maxiter,
                gtol=gtol,
                prev_vb_orbs=prev_vb_orbs,
                return_vb_orbs=True,
            )
            new_entries.append(entry)
            print(
                f"[block b] {pt:5s} {basis:3s} | "
                f"ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
                f"dE_corr={entry['delta_e_corr_mha']:7.4f} mHa ({entry['delta_e_corr_ev']:6.4f} eV) | "
                f"oracle={entry['reference']['oracle_parity_ha']:.2e} | "
                f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
                f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
                flush=True,
            )

    return {
        "schema_version": "1.0",
        "plan": "docs/development/correlation-remainder-measurement-plan.md",
        "generated_by": "tools/measure_correlation_remainder.py",
        "threads_pinned": 1,
        "thresholds": THRESHOLDS,
        "blocks": blocks,
        "entries": kept_entries + new_entries,
    }


def run_block_c(
    *,
    pairs: Sequence[str] = BLOCK_C_ORDER,
    bases: Sequence[str] = BLOCK_C_BASES,
    existing_path: Path = DEFAULT_OUTPUT,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run Block (c) weak-pair R-curves + isolated fragment refs and append to existing dataset."""
    pin_single_thread_env()
    pairs_set = set(pairs)
    bases_set = set(bases)
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        kept_non_c = [e for e in existing.get("entries", []) if e.get("block") != "c"]
        existing_c_pairs = [
            e
            for e in existing.get("entries", [])
            if e.get("block") == "c"
            and e.get("entry_kind") == "pair"
            and not (e.get("pair") in pairs_set and e.get("basis") in bases_set)
        ]
        blocks = list(existing.get("blocks", ["a", "b"]))
        if "c" not in blocks:
            blocks.append("c")
    else:
        kept_non_c = []
        existing_c_pairs = []
        blocks = ["c"]

    # Gather Block (a) equilibrium molecular fragment references (HF, H2O)
    frag_refs_by_basis: Dict[str, Dict[str, Dict[str, Any]]] = {b: {} for b in bases}
    for e in kept_non_c:
        if e.get("block") == "a" and e.get("r_label") == "eq" and e.get("basis") in frag_refs_by_basis:
            sys_name = e["system"]
            if sys_name in ("HF", "H2O"):
                frag_refs_by_basis[e["basis"]][sys_name] = {
                    "source": f"data/diagnostics/correlation_remainder.json::block=a,system={sys_name},basis={e['basis']},r_label=eq",
                    "e_vb_ha": float(e["e_vb_ha"]),
                    "e_casscf_ha": float(e["e_casscf_ha"]),
                }

    new_ref_entries: List[Dict[str, Any]] = []
    # 1. Isolated fragment CAS(2,2) references (He, Ne, Ar, H2 at true r_HH=1.401 Bohr)
    for basis in bases:
        for el in BLOCK_C_FRAG_REFS:
            ref_entry = measure_block_c_fragment_ref(el, basis, maxiter=maxiter, gtol=gtol)
            new_ref_entries.append(ref_entry)
            frag_refs_by_basis[basis][el] = {
                "source": f"data/diagnostics/correlation_remainder.json::block=c,entry_kind=fragment_reference,system={el},basis={basis}",
                "e_vb_ha": float(ref_entry["e_vb_ha"]),
                "e_casscf_ha": float(ref_entry["e_casscf_ha"]),
            }
            print(
                f"[block c ref] {el:7s} {basis:3s} | "
                f"ok={str(ref_entry['vb_converged']):5s} |g|={ref_entry['vb_grad_norm_proj']:.2e} | "
                f"E_CAS={ref_entry['e_casscf_ha']:12.6f} | "
                f"oracle={ref_entry['reference']['oracle_parity_ha']:.2e}",
                flush=True,
            )

    # 2. Weak-pair R-curves
    new_pair_entries: List[Dict[str, Any]] = []
    for basis in bases:
        for pair in pairs:
            r_grid = list(BLOCK_C_SPECS[pair]["r_grid"])
            prev_vb_orbs = None
            for r_bohr in r_grid:
                entry, prev_vb_orbs = measure_block_c_entry(
                    pair,
                    basis,
                    float(r_bohr),
                    frag_refs=frag_refs_by_basis[basis],
                    maxiter=maxiter,
                    gtol=gtol,
                    prev_vb_orbs=prev_vb_orbs,
                    return_vb_orbs=True,
                )
                new_pair_entries.append(entry)
                ie = entry["interaction_energy"]
                print(
                    f"[block c] {pair:7s} {basis:3s} R={r_bohr:4.1f} | "
                    f"ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
                    f"dE_corr={entry['delta_e_corr_mha']:7.4f} mHa | "
                    f"dE_corr_int={ie['delta_e_corr_int_mha']:+8.4f} mHa | "
                    f"oracle={entry['reference']['oracle_parity_ha']:.2e} | "
                    f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
                    f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
                    flush=True,
                )

    # Order all Block (c) pair entries canonically by (basis, pair order, r_bohr)
    all_c_pairs = existing_c_pairs + new_pair_entries
    pair_rank = {p: i for i, p in enumerate(BLOCK_C_ORDER)}
    basis_rank = {b: i for i, b in enumerate(BLOCK_C_BASES)}
    all_c_pairs.sort(
        key=lambda e: (basis_rank.get(e["basis"], 99), pair_rank.get(e["pair"], 99), float(e["r_bohr"]))
    )

    return {
        "schema_version": "1.0",
        "plan": "docs/development/correlation-remainder-measurement-plan.md",
        "generated_by": "tools/measure_correlation_remainder.py",
        "threads_pinned": 1,
        "thresholds": THRESHOLDS,
        "blocks": blocks,
        "entries": kept_non_c + new_ref_entries + all_c_pairs,
    }


def run_block_d(
    *,
    slab_systems: Sequence[str] = BLOCK_D_ORDER,
    basis: str = BLOCK_D_BASIS,
    existing_path: Path = DEFAULT_OUTPUT,
    maxiter: int = 350,
    gtol: float = 1.0e-6,
    cross_check_only: bool = False,
) -> Dict[str, Any]:
    """Run Block (d): Part 1 cross-check (N2, NO) first, then Part 2 slab entries."""
    pin_single_thread_env()
    print("=== [block d / Part 1] Engine CASSCF vs PySCF CASSCF cross-check (N2, NO) ===", flush=True)
    cross_check = measure_block_d_cross_check(maxiter=600, gtol=gtol)
    for rec in cross_check["records"]:
        print(
            f"[block d xchk] {rec['system']:2s} {rec['basis']:3s} ({rec['active_space']}) | "
            f"E_eng={rec['e_engine_casscf_ha']:12.6f} E_pyscf={rec['e_pyscf_casscf_ha']:12.6f} | "
            f"|diff|={rec['abs_diff_ha']:.2e} Ha ({rec['abs_diff_mha']:.2e} mHa) | "
            f"ok={rec['engine_converged']}",
            flush=True,
        )
    print(
        f"[block d xchk] Bound = {cross_check['bound_ha']:.3e} Ha ({cross_check['bound_mha']:.3e} mHa) | "
        f"within_1mha={cross_check['within_1mha']}",
        flush=True,
    )
    if not cross_check["within_1mha"]:
        raise RuntimeError(
            f"STOP GATE (plan §2): Block (d) Part 1 cross-check bound {cross_check['bound_mha']:.4f} mHa "
            f"> 1.0 mHa. Aborting before any slab entry is measured."
        )
    if cross_check_only:
        return {"block_d_cross_check": cross_check}

    if existing_path.is_file():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        kept_entries = [e for e in existing.get("entries", []) if e.get("block") != "d"]
        blocks = list(existing.get("blocks", ["a", "b", "c"]))
        if "d" not in blocks:
            blocks.append("d")
    else:
        kept_entries = []
        blocks = ["d"]

    print("=== [block d / Part 2] Slab remainder measurements (THREADS=1) ===", flush=True)
    new_entries: List[Dict[str, Any]] = []
    for slab_sys in slab_systems:
        entry = measure_block_d_entry(
            slab_sys,
            cross_check=cross_check,
            basis=basis,
            repo_root=REPO_ROOT,
            maxiter=maxiter,
            gtol=gtol,
            return_vb_orbs=False,
        )
        new_entries.append(entry)
        print(
            f"[block d] {slab_sys:18s} {basis:2s} ({entry['active_space']['label']}) | "
            f"vb_ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
            f"eng_ok={str(entry['engine_casscf_converged']):5s} | "
            f"dE_corr={entry['delta_e_corr_mha']:8.4f} mHa ({entry['delta_e_corr_per_pair_mha']:7.4f} mHa/pair) | "
            f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
            f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
            flush=True,
        )

    return {
        "schema_version": "1.0",
        "plan": "docs/development/correlation-remainder-measurement-plan.md",
        "generated_by": "tools/measure_correlation_remainder.py",
        "threads_pinned": 1,
        "thresholds": THRESHOLDS,
        "blocks": blocks,
        "block_d_cross_check": cross_check,
        "entries": kept_entries + new_entries,
    }


def run_block_e(
    *,
    pi_systems: Sequence[str] = BLOCK_E_ORDER,
    bases: Sequence[str] = BLOCK_E_BASES,
    existing_path: Path = DEFAULT_OUTPUT,
    maxiter: int = 600,
    gtol: float = 1.0e-6,
) -> Dict[str, Any]:
    """Run Block (e) conjugated-pi probe (butadiene, benzene) and append to existing dataset."""
    pin_single_thread_env()
    if existing_path.is_file():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        kept_entries = [e for e in existing.get("entries", []) if e.get("block") != "e"]
        blocks = list(existing.get("blocks", ["a", "b", "c", "d"]))
        if "e" not in blocks:
            blocks.append("e")
        block_d_cross_check = existing.get("block_d_cross_check")
    else:
        kept_entries = []
        blocks = ["e"]
        block_d_cross_check = None

    new_entries: List[Dict[str, Any]] = []
    for basis in bases:
        for sys_name in pi_systems:
            entry = measure_block_e_entry(
                sys_name,
                basis,
                maxiter=maxiter,
                gtol=gtol,
                return_vb_orbs=False,
            )
            new_entries.append(entry)
            print(
                f"[block e] {sys_name:9s} {basis:3s} ({entry['active_space']['label']}) | "
                f"ok={str(entry['vb_converged']):5s} |g|={entry['vb_grad_norm_proj']:.2e} | "
                f"dE_corr={entry['delta_e_corr_mha']:8.4f} mHa ({entry['delta_e_corr_per_pair_mha']:7.4f} mHa/pair) | "
                f"oracle={entry['reference']['oracle_parity_ha']:.2e} | "
                f"xchk={entry['decomposition']['cross_check_residual_ha']:.2e} | "
                f"abl_diff={entry['pair_attribution']['ablation']['agreement_with_2rdm_mha']:.2e} mHa",
                flush=True,
            )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "plan": "docs/development/correlation-remainder-measurement-plan.md",
        "generated_by": "tools/measure_correlation_remainder.py",
        "threads_pinned": 1,
        "thresholds": THRESHOLDS,
        "blocks": blocks,
    }
    if block_d_cross_check is not None:
        payload["block_d_cross_check"] = block_d_cross_check
    payload["entries"] = kept_entries + new_entries
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure correlation remainder Delta E_corr = E_CASSCF - E_VB (ROADMAP:242)"
    )
    parser.add_argument(
        "--block",
        choices=["a", "a-erratum", "b", "c", "d", "e", "bovb-leg"],
        default="a",
        help="Dataset block to run",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=list(BLOCK_A_SPECS.keys()),
        help="Block (a) systems to measure",
    )
    parser.add_argument(
        "--path-points",
        nargs="+",
        default=list(BLOCK_B_ORDER),
        help="Block (b) EO->AA stationary points to measure",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(BLOCK_C_ORDER),
        help="Block (c) weak pairs to measure",
    )
    parser.add_argument(
        "--slab-systems",
        nargs="+",
        default=list(BLOCK_D_ORDER),
        help="Block (d) slab systems to measure",
    )
    parser.add_argument(
        "--pi-systems",
        nargs="+",
        default=list(BLOCK_E_ORDER),
        help="Block (e) conjugated-pi systems to measure",
    )
    parser.add_argument(
        "--cross-check-only",
        action="store_true",
        help="Block (d) only: run Part 1 cross-check and print bound without running slab entries",
    )
    parser.add_argument(
        "--bases",
        nargs="+",
        default=list(BLOCK_A_BASES),
        help="Basis sets to measure",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: data/diagnostics/correlation_remainder.json)",
    )
    parser.add_argument("--maxiter", type=int, default=600)
    parser.add_argument("--gtol", type=float, default=1.0e-6)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Block bovb-leg only: reuse already-completed entries in the output file",
    )
    args = parser.parse_args(argv)

    if args.block == "a":
        payload = run_block_a(
            systems=args.systems,
            bases=args.bases,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    elif args.block == "a-erratum":
        err_systems = [s for s in args.systems if s in ("H2", "N2")] or ["H2", "N2"]
        payload = run_block_a_erratum(
            systems=err_systems,
            bases=args.bases,
            existing_path=args.output,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    elif args.block == "b":
        payload = run_block_b(
            path_points=args.path_points,
            bases=args.bases,
            existing_path=args.output,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    elif args.block == "c":
        payload = run_block_c(
            pairs=args.pairs,
            bases=args.bases,
            existing_path=args.output,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    elif args.block == "d":
        payload = run_block_d(
            slab_systems=args.slab_systems,
            basis=BLOCK_D_BASIS,
            existing_path=args.output,
            maxiter=min(args.maxiter, 350),
            gtol=args.gtol,
            cross_check_only=args.cross_check_only,
        )
        if args.cross_check_only:
            return 0
    elif args.block == "bovb-leg":
        from phatpsy.bovb_breathing_leg import DEFAULT_BOVB_LEG_OUTPUT, run_bovb_breathing_leg

        out_path = DEFAULT_BOVB_LEG_OUTPUT if args.output == DEFAULT_OUTPUT else args.output
        payload = run_bovb_breathing_leg(
            locked_dataset_path=DEFAULT_OUTPUT,
            output_path=out_path,
            resume=args.resume,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(payload['entries'])} entries to {out_path}")
        return 0
    else:
        payload = run_block_e(
            pi_systems=args.pi_systems,
            bases=args.bases,
            existing_path=args.output,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['entries'])} entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
