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
    THRESHOLDS,
    measure_block_b_entry,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure correlation remainder Delta E_corr = E_CASSCF - E_VB (ROADMAP:242)"
    )
    parser.add_argument("--block", choices=["a", "b"], default="a", help="Dataset block to run")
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
    args = parser.parse_args(argv)

    if args.block == "a":
        payload = run_block_a(
            systems=args.systems,
            bases=args.bases,
            maxiter=args.maxiter,
            gtol=args.gtol,
        )
    else:
        payload = run_block_b(
            path_points=args.path_points,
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
