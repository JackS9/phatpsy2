#!/usr/bin/env python3
"""Standalone generator for the CO showcase methodological ladder dataset (Stage 1 PR 1B).

Tracks CO dipole sign (C(-) O(+)) at every rung and fixes the stage3c R=5.0 Bohr
wrong-asymptote defect (+2.3 to +2.6 eV bias) using separated ground-state C(^3P) + O(^3P) atoms.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python tools/generate_co_showcase.py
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
    parser = argparse.ArgumentParser(description="Generate CO unified showcase ladder dataset.")
    parser.add_argument("--output", default="data/showcase/co_showcase.json", help="Output JSON path relative to repo root.")
    parser.add_argument("--no-pyscf", action="store_true", help="Skip PySCF external reference rungs.")
    parser.add_argument("--presets", nargs="+", default=None, help="Optional subset of preset names to run.")
    args = parser.parse_args(argv)

    generate_diatomic_showcase(
        system="CO",
        title="Carbon Monoxide (CO) Showcase Methodological Ladder (Strict 1c -> TZP -> OO-CAS -> OO-MC-PDFT / OO-PT2)",
        canonical_deck_rel="examples/CO_localized_vb.yaml",
        generator_rel="tools/generate_co_showcase.py",
        output_rel=args.output,
        elem_a="C",
        elem_b="O",
        r_expt_bohr=2.132,
        ncas=6,
        nelecas=(3, 3),
        spin2s=0,
        presets=tuple(args.presets) if args.presets else DIATOMIC_LADDER_PRESETS,
        include_pyscf=not args.no_pyscf,
        asymptote_before_stage3c={
            "source": "data/diagnostics/pair_domain_pt2_stage3c_validation.json (block_a CO DZP)",
            "before_r5_oo_pt2_energy_ha": -112.56600322,
            "before_eq_oo_pt2_energy_ha": -113.04185942,
            "before_r5_biased_dzp_oo_pt2_de_ev": 12.9487,
            "defect_summary": "Stretched R=5.0 Bohr converged to an excited state (+96.2 mHa / +2.62 eV above CAS-PT2), biasing D_e high.",
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
