#!/usr/bin/env python3
"""
Stage 3.2 provenance script: fit internal-reference screening exponents for Z = 1..36
strictly against exact analytical one-/two-center STO electrostatic integrals.

Zero experimental constants are used. Writes the committed opt-in preset table to
``data/diagnostics/internal_screening_exponents.json`` and a Markdown summary to
``data/diagnostics/internal_screening_exponents.md``.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from phatpsy.screening_fit import (
    DEFAULT_FIT_R_GRID,
    ELEMENTS_Z1_TO_36,
    fit_element_screening_exponents,
)


def render_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["metadata"]
    lines: List[str] = [
        "# Stage 3.2 Provenance: Internal-Reference Screening Exponents (Z = 1..36)",
        "",
        f"- **Generated:** `{meta['generated_utc']}`",
        f"- **Basis:** `{meta['basis']}`",
        f"- **R grid (Bohr):** `{meta['r_grid_bohr']}`",
        f"- **Max error (R >= 3.0 Bohr) across Z = 1..36:** `{meta['max_err_ge3bohr_ha'] * 1e3:.4f} mHa`",
        "- **Opt-in usage:** `ElementConfig(symbol=..., potential_exponents=..., potential_exponent_scale=1.0)` "
        "(does not alter any default of legacy `phatpsy_scf`).",
        "",
        "| Z | Elem | K | Max Err >= 3 Bohr (mHa) | RMS Err (mHa) | Exponents (Bohr^-1) |",
        "| ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for z, sym in ELEMENTS_Z1_TO_36:
        rec = payload["elements"][sym]
        exps_str = ", ".join(f"{x:.3f}" for x in rec["potential_exponents"])
        lines.append(
            f"| {z} | {sym} | {rec['n_terms']} | {rec['max_err_ge3bohr_ha'] * 1e3:.4f} | "
            f"{rec['rms_err_ha'] * 1e3:.4f} | `{exps_str}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="DZ", help="Atomic STO basis (default: DZ)")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("data/diagnostics/internal_screening_exponents.json"),
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("data/diagnostics/internal_screening_exponents.md"),
    )
    args = parser.parse_args(argv)

    elements: Dict[str, Any] = {}
    max_err_3 = 0.0
    for z, sym in ELEMENTS_Z1_TO_36:
        rec = fit_element_screening_exponents(sym, basis_name=args.basis, r_grid=DEFAULT_FIT_R_GRID)
        elements[sym] = rec
        max_err_3 = max(max_err_3, rec["max_err_ge3bohr_ha"])
        print(
            f"  [OK] Z={z:2d} {sym:2s} K={rec['n_terms']} "
            f"max_err(>=3B)={rec['max_err_ge3bohr_ha']*1e3:7.4f} mHa "
            f"exps={[round(x, 2) for x in rec['potential_exponents']]}",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "metadata": {
            "stage": "Stage 3.2 — Environment Model Exact Integrals Plan",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "basis": args.basis,
            "r_grid_bohr": list(DEFAULT_FIT_R_GRID),
            "experimental_constants_used": False,
            "max_err_ge3bohr_ha": float(max_err_3),
        },
        "elements": elements,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown(payload), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out} (max err >= 3 Bohr = {max_err_3*1e3:.4f} mHa)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
