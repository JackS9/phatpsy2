#!/usr/bin/env python3
"""
Stage 1 diagnostic CLI: channel-resolved model-vs-exact R-curves on the Calibration Set.

Implements Stage 1 of ``docs/development/env-model-exact-integrals-plan.md``:
evaluates all exact reference channels and all 4 model comparison channels on
identical frozen isolated-atom spin-orbitals across the strict Calibration Set
(He2, Ne2, LiH, HF, N2, CO in DZ and DZP across R in [1.8, 12.0] Bohr), verifies
the exact channel sum-rule identity (< 1e-7 Ha), and writes the committed JSON
and Markdown diagnostic reports.

Held-Out Set systems (H2...He, H2...Ne, Ar...HF, (H2O)2, (HF)2, CO/Ni(100),
NO/Ni(100)) are strictly excluded here and remain locked until Stage 4.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from phatpsy.env_diagnostics import (
    CALIBRATION_PAIRS,
    DEFAULT_R_GRID,
    scan_pair_r_curve,
)

ERROR_CHANNELS: tuple[str, ...] = (
    "err_tfexp_vs_L0",
    "err_tfexp_vs_exact",
    "err_coul_Lge1",
    "err_xpot2",
    "err_rr_backproj",
    "err_huzinaga",
    "err_pk_diag",
    "err_legacy_spectator_050",
)

CHANNEL_LABELS: Dict[str, str] = {
    "err_tfexp_vs_L0": "TFEXP vs L=0",
    "err_tfexp_vs_exact": "TFEXP vs exact",
    "err_coul_Lge1": "Omitted L>=1",
    "err_xpot2": "xpot2 vs K_inter",
    "err_rr_backproj": "Exact RR backproj",
    "err_huzinaga": "Sym. Huzinaga",
    "err_pk_diag": "Legacy diag PK",
    "err_legacy_spectator_050": "Legacy spec 0.50*P",
}


def _fmt_rcut(val: Optional[float], r_min: float, r_max: float) -> str:
    if val is None:
        return f">{r_max:.1f}"
    if val <= r_min + 1.0e-9:
        return f"<={r_min:.1f}"
    return f"{val:.2f}"


def render_markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = payload["metadata"]
    r_grid = meta["r_grid_bohr"]
    r_min, r_max = float(min(r_grid)), float(max(r_grid))

    lines.append("# Stage 1 Diagnostic: Channel-Resolved Model vs Exact R-Curves (Calibration Set)")
    lines.append("")
    lines.append(f"- **Generated:** `{meta['generated_utc']}`")
    lines.append(f"- **Calibration pairs:** `{', '.join(meta['calibration_pairs'])}`")
    lines.append(f"- **Bases:** `{', '.join(meta['bases'])}`")
    lines.append(f"- **R grid (Bohr):** `{r_grid}`")
    lines.append(f"- **Grid settings:** `n_eta={meta['n_eta']}`, `lmax={meta['lmax']}`")
    lines.append(
        f"- **Max sum-rule residual across all points:** `{meta['max_sum_rule_residual']:.3e} Ha` "
        f"(gate: `< 1.0e-7 Ha`)"
    )
    lines.append(
        f"- **Max exact RR back-projection residual:** `{meta['max_rr_backproj_residual']:.3e} Ha`"
    )
    lines.append("")
    lines.append(
        "Held-Out Set (`H2...He`, `H2...Ne`, `Ar...HF`, `(H2O)2`, `(HF)2`, `CO/Ni(100)`, `NO/Ni(100)`) "
        "is strictly excluded and locked until Stage 4."
    )
    lines.append("")

    for eps_key, eps_label in (("r_cut_1.0_mha", "1.0 mHa"), ("r_cut_0.2_mha", "0.2 mHa")):
        lines.append(f"## Crossover Radii $R_{{\\text{{cut}}}}({eps_label})$ (Bohr)")
        lines.append("")
        header = "| Pair | Basis | " + " | ".join(CHANNEL_LABELS[c] for c in ERROR_CHANNELS) + " |"
        sep = "| :--- | :--- | " + " | ".join("---:" for _ in ERROR_CHANNELS) + " |"
        lines.append(header)
        lines.append(sep)
        for rec in payload["records"]:
            rcuts = rec[eps_key]
            row = (
                f"| {rec['pair']} | {rec['basis']} | "
                + " | ".join(_fmt_rcut(rcuts[c], r_min, r_max) for c in ERROR_CHANNELS)
                + " |"
            )
            lines.append(row)
        lines.append("")

    lines.append("## Per-Pair Short-Range & Mid-Range Error Breakdown (DZ, R = 3.0 and 6.0 Bohr, mHa)")
    lines.append("")
    lines.append(
        "| Pair | R (Bohr) | Sum-Rule Res (Ha) | TFEXP vs L=0 | Omitted L>=1 | "
        "xpot2 | Sym. Huzinaga | Legacy diag PK | Legacy spec 0.50*P |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rec in payload["records"]:
        if rec["basis"] != "DZ":
            continue
        by_r = {round(p["R_bohr"], 3): p for p in rec["points"]}
        for r_pick in (3.0, 6.0):
            p = by_r.get(r_pick)
            if p is None:
                continue
            lines.append(
                f"| {rec['pair']} | {r_pick:.1f} | {p['sum_rule_residual']:.2e} | "
                f"{1e3 * p['err_tfexp_vs_L0']:+.3f} | {1e3 * p['err_coul_Lge1']:+.3f} | "
                f"{1e3 * p['err_xpot2']:+.3f} | {1e3 * p['err_huzinaga']:+.3f} | "
                f"{1e3 * p['err_pk_diag']:+.3f} | {1e3 * p['err_legacy_spectator_050']:+.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_calibration_diagnostics(
    bases: Sequence[str] = ("DZ", "DZP"),
    r_grid: Sequence[float] = DEFAULT_R_GRID,
    *,
    n_eta: int = 28,
    lmax: int = 14,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    max_sum_res = 0.0
    max_rr_res = 0.0

    for basis_name in bases:
        for elem_a, elem_b in CALIBRATION_PAIRS:
            rec = scan_pair_r_curve(
                elem_a,
                elem_b,
                basis_name=basis_name,
                r_grid=r_grid,
                n_eta=n_eta,
                lmax=lmax,
            )
            max_sum_res = max(max_sum_res, rec["max_sum_rule_residual"])
            pair_rr = max(abs(p["err_rr_backproj"]) for p in rec["points"])
            max_rr_res = max(max_rr_res, pair_rr)
            if rec["max_sum_rule_residual"] >= 1.0e-7:
                raise RuntimeError(
                    f"Stage 1 gate failed: {rec['pair']} ({basis_name}) sum_rule_residual "
                    f"{rec['max_sum_rule_residual']:.3e} >= 1e-7 Ha"
                )
            if pair_rr >= 1.0e-7:
                raise RuntimeError(
                    f"Stage 1 gate failed: {rec['pair']} ({basis_name}) err_rr_backproj "
                    f"{pair_rr:.3e} >= 1e-7 Ha"
                )
            records.append(rec)
            print(
                f"  [OK] {rec['pair']:5s} {basis_name:3s}  "
                f"max_sum_res={rec['max_sum_rule_residual']:.2e}  "
                f"max_rr_err={pair_rr:.2e}  "
                f"Rcut(1mHa) tfexp={_fmt_rcut(rec['r_cut_1.0_mha']['err_tfexp_vs_L0'], min(r_grid), max(r_grid))} "
                f"xpot2={_fmt_rcut(rec['r_cut_1.0_mha']['err_xpot2'], min(r_grid), max(r_grid))} "
                f"leg050={_fmt_rcut(rec['r_cut_1.0_mha']['err_legacy_spectator_050'], min(r_grid), max(r_grid))}",
                flush=True,
            )

    payload: Dict[str, Any] = {
        "metadata": {
            "stage": "Stage 1 — Environment Model Exact Integrals Plan",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "calibration_pairs": [f"{a}-{b}" for a, b in CALIBRATION_PAIRS],
            "held_out_excluded": True,
            "bases": list(bases),
            "r_grid_bohr": [float(r) for r in r_grid],
            "n_eta": int(n_eta),
            "lmax": int(lmax),
            "max_sum_rule_residual": float(max_sum_res),
            "max_rr_backproj_residual": float(max_rr_res),
        },
        "records": records,
    }
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases", nargs="+", default=["DZ", "DZP"], help="Basis sets to scan (default: DZ DZP)")
    parser.add_argument("--n-eta", type=int, default=28, help="ProlateGrid n_eta (default: 28)")
    parser.add_argument("--lmax", type=int, default=14, help="Neumann expansion lmax (default: 14)")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("data/diagnostics/env_terms_vs_exact.json"),
        help="Output JSON report path",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("data/diagnostics/env_terms_vs_exact.md"),
        help="Output Markdown summary path",
    )
    args = parser.parse_args(argv)

    print(
        f"Running Stage 1 Calibration Set diagnostics: bases={args.bases}, "
        f"n_eta={args.n_eta}, lmax={args.lmax}",
        flush=True,
    )
    payload = run_calibration_diagnostics(
        bases=args.bases,
        r_grid=DEFAULT_R_GRID,
        n_eta=args.n_eta,
        lmax=args.lmax,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown_report(payload), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
