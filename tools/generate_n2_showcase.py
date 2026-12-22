#!/usr/bin/env python3
"""Standalone generator for the N2 showcase methodological ladder dataset (Stage 1 PR 1B).

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python tools/generate_n2_showcase.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools._diatomic_showcase_common import DIATOMIC_LADDER_PRESETS, generate_diatomic_showcase


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate N2 unified showcase ladder dataset.")
    parser.add_argument("--output", default="data/showcase/n2_showcase.json", help="Output JSON path relative to repo root.")
    parser.add_argument("--no-pyscf", action="store_true", help="Skip PySCF external reference rungs.")
    parser.add_argument("--presets", nargs="+", default=None, help="Optional subset of preset names to run.")
    args = parser.parse_args(argv)

    generate_diatomic_showcase(
        system="N2",
        title="Dinitrogen (N2) Showcase Methodological Ladder (Strict 1c -> TZP -> OO-CAS -> OO-MC-PDFT / OO-PT2)",
        canonical_deck_rel="examples/N2_localized_vb.yaml",
        generator_rel="tools/generate_n2_showcase.py",
        output_rel=args.output,
        elem_a="N",
        elem_b="N",
        r_expt_bohr=2.0744,
        ncas=6,
        nelecas=(3, 3),
        spin2s=0,
        presets=tuple(args.presets) if args.presets else DIATOMIC_LADDER_PRESETS,
        include_pyscf=not args.no_pyscf,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
