#!/usr/bin/env python3
"""Generate a synthetic two-sheet ionic/covalent diabatic crossing fixture.

Computes an analytic 2x2 diabatic Hamiltonian along a diatomic Li--F stretch
coordinate ``q`` (in Bohr), diagonalizes each point independently via LAPACK
(``numpy.linalg.eigh``), extracts ground-state diabatic structure weights
``|c_{0,I}(q)|^2``, validates the resulting ``diabatic_series`` block against
:mod:`phatpsy.diabatic_series`, and writes a compact JSON test fixture.

This fixture is explicitly marked ``synthetic: true`` and is used to prototype
and test the diabatic crossing schema and scrubber without waiting on ab initio
path runs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from phatpsy.diabatic_series import (
    DIABATIC_SERIES_SCHEMA_VERSION,
    DiabaticSeries,
    DiabaticSeriesPoint,
    PointGeometry,
    validate_diabatic_series,
)

# Analytic 2x2 diabatic model parameters (atomic units: Hartrees, Bohrs)
E_REF_HA: float = -107.0
Q_MIN_BOHR: float = 2.5
Q_MAX_BOHR: float = 8.5
Q_CROSS_BOHR: float = 5.5
N_POINTS: int = 41
V_COUPLING_HA: float = 0.012

_COV_REP_AMP_HA: float = 0.08
_COV_REP_ALPHA: float = 0.9
_ION_REP_AMP_HA: float = 0.25
_ION_REP_BETA: float = 1.6


def diabatic_hamiltonian_2x2(q_bohr: float) -> Tuple[float, float, float]:
    """Return ``(H_ion, H_cov, V_12)`` in Hartrees at bond distance ``q_bohr``."""
    h_cov = E_REF_HA + _COV_REP_AMP_HA * math.exp(-_COV_REP_ALPHA * (q_bohr - Q_MIN_BOHR))

    def _ion_base(r: float) -> float:
        return -1.0 / r + _ION_REP_AMP_HA * math.exp(-_ION_REP_BETA * (r - Q_MIN_BOHR))

    h_cov_cross = E_REF_HA + _COV_REP_AMP_HA * math.exp(
        -_COV_REP_ALPHA * (Q_CROSS_BOHR - Q_MIN_BOHR)
    )
    delta_inf = h_cov_cross - (E_REF_HA + _ion_base(Q_CROSS_BOHR))
    h_ion = E_REF_HA + delta_inf + _ion_base(q_bohr)
    return float(h_ion), float(h_cov), float(V_COUPLING_HA)


def compute_crossing_point(point_index: int, q_bohr: float) -> DiabaticSeriesPoint:
    """Compute a single self-contained ``DiabaticSeriesPoint`` at ``q_bohr``."""
    h_ion, h_cov, v12 = diabatic_hamiltonian_2x2(q_bohr)
    h_mat = np.array([[h_ion, v12], [v12, h_cov]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(h_mat)

    c0 = evecs[:, 0]
    w_ion = float(c0[0] * c0[0])
    w_cov = float(c0[1] * c0[1])

    geom = PointGeometry(
        elements=("Li", "F"),
        coords_bohr=((0.0, 0.0, 0.0), (0.0, 0.0, float(q_bohr))),
        units="bohr",
        atom_labels=("Li1", "F1"),
    )
    return DiabaticSeriesPoint(
        point_index=point_index,
        coordinate=float(q_bohr),
        geometry=geom,
        sheet_energies={
            "ionic_sheet": h_ion,
            "covalent_sheet": h_cov,
        },
        structure_weights={
            "ionic_vb": w_ion,
            "covalent_vb": w_cov,
        },
        structure_energies={
            "ionic_vb": h_ion,
            "covalent_vb": h_cov,
        },
        adiabatic_eigenvalues=(float(evals[0]), float(evals[1])),
        character_tags={
            "ionic_sheet": "ionic",
            "covalent_sheet": "covalent",
            "ionic_vb": "ionic",
            "covalent_vb": "covalent",
        },
        label=f"R = {q_bohr:.2f} Bohr",
    )


def build_synthetic_crossing_payload(
    n_points: int = N_POINTS,
    q_min: float = Q_MIN_BOHR,
    q_max: float = Q_MAX_BOHR,
) -> Dict[str, Any]:
    """Build and validate the full synthetic crossing path JSON payload."""
    qs = np.linspace(q_min, q_max, n_points)
    points = tuple(compute_crossing_point(i, float(q)) for i, q in enumerate(qs))
    series = DiabaticSeries(
        points=points,
        schema_version=DIABATIC_SERIES_SCHEMA_VERSION,
        coordinate_label="R(Li-F) (bohr)",
        coordinate_units="bohr",
        energy_units="hartree",
        metadata={
            "synthetic": True,
            "model": "analytic_2x2_diabatic_crossing",
            "generator": "tools/generate_diabatic_crossing_fixture.py",
            "coupling_ha": V_COUPLING_HA,
            "crossing_coordinate_bohr": Q_CROSS_BOHR,
        },
    )
    # Round-trip validate to guarantee the emitted dict satisfies the strict schema.
    validated = validate_diabatic_series(series.to_dict())
    return {
        "title": "Synthetic Li-F Ionic/Covalent Avoided Crossing",
        "description": (
            "Synthetic two-sheet diabatic crossing generated from an analytic 2x2 "
            "Hamiltonian (not an ab initio calculation)."
        ),
        "synthetic": True,
        "coordinate_label": validated.coordinate_label,
        "coordinates": [pt.coordinate for pt in validated.points],
        "energies_hartree": [pt.adiabatic_eigenvalues[0] for pt in validated.points],
        "diabatic_series": validated.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic two-sheet diabatic crossing JSON fixture."
    )
    default_out = (
        Path(__file__).resolve().parent.parent
        / "tests"
        / "fixtures"
        / "diabatic_crossing_synthetic.json"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_out,
        help=f"Output JSON path (default: {default_out})",
    )
    args = parser.parse_args()

    payload = build_synthetic_crossing_payload()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote synthetic crossing fixture to {args.output}")


if __name__ == "__main__":
    main()
