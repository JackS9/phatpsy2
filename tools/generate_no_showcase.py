#!/usr/bin/env python3
"""Standalone generator for the NO (X^2Pi doublet) showcase methodological ladder dataset (Stage 1 PR 1B).

Tracks NO dipole polarity (N(-) O(+)), Lowdin atomic spins, and Mayer bond order at every rung,
and fixes the stage3c R=5.0 Bohr wrong-asymptote defect (+3.18 eV bias) using separated
ground-state N(^4S) + O(^3P) atoms.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python tools/generate_no_showcase.py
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
    parser = argparse.ArgumentParser(description="Generate NO unified showcase ladder dataset.")
    parser.add_argument("--output", default="data/showcase/no_showcase.json", help="Output JSON path relative to repo root.")
    parser.add_argument("--no-pyscf", action="store_true", help="Skip PySCF external reference rungs.")
    parser.add_argument("--presets", nargs="+", default=None, help="Optional subset of preset names to run.")
    args = parser.parse_args(argv)

    generate_diatomic_showcase(
        system="NO",
        title="Nitric Oxide (NO, X^2Pi) Showcase Methodological Ladder (Strict 1c -> TZP -> OO-CAS -> OO-MC-PDFT / OO-PT2)",
        canonical_deck_rel="examples/NO_localized_vb.yaml",
        generator_rel="tools/generate_no_showcase.py",
        output_rel=args.output,
        elem_a="N",
        elem_b="O",
        r_expt_bohr=2.1747,
        ncas=6,
        nelecas=(4, 3),
        spin2s=1,
        presets=tuple(args.presets) if args.presets else DIATOMIC_LADDER_PRESETS,
        include_pyscf=not args.no_pyscf,
        asymptote_before_stage3c={
            "source": "data/diagnostics/pair_domain_pt2_stage3c_validation.json (block_a NO DZP)",
            "before_r5_oo_pt2_energy_ha": -129.25967651,
            "before_eq_oo_pt2_energy_ha": -129.58641037,
            "before_r5_biased_dzp_oo_pt2_de_ev": 8.8909,
            "defect_summary": "Stretched R=5.0 Bohr converged to an excited state (+116.9 mHa / +3.18 eV above CAS-PT2), biasing D_e high.",
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
