"""Regression tests for SCF eigensolver bit-reproducibility and QR-NNLS screening fit parity.

Verifies the two numerical fixes motivated by AGENTS.md §4 item 6:
1. Degenerate-eigenspace bit-reproducibility across independent process invocations
   (ASLR heap-alignment variation) via 64-byte-aligned LAPACK DSPEV in
   ``solve_orthonormal_fock`` (``src/scf.f90``), ``run_lowdin`` (``src/lowdin.f90``),
   and ``regularize_pk_projector`` (``src/modelpot.f90``).
2. Well-conditioned QR least-squares (``DGELS``) passive-set solve in ``nnls_small``
   (``src/analys.f90``), reproducing independent ``scipy.optimize.nnls`` weights
   on C, N, O, F to ``< 1e-10``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.optimize

from phatpsy.builder import build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy


def _deterministic_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env


def test_degenerate_atomic_scf_bit_reproducible() -> None:
    """Isolated C and Ne DZ atoms (3-fold degenerate 2p) must be bit-identical across processes."""
    script = """
import json
import numpy as np
from phatpsy.builder import build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy

out = {}
for elem in ("C", "Ne"):
    deck = build_molecule([(elem, [0.0, 0.0, 0.0])], basis="DZ", units="bohr", spins=["up"], net_spin=1)
    deck.control.use_grid_fit = True
    deck.control.atomic_smearing = 1e-3
    deck.control.max_cycles = 1
    deck.control.convergence = 1e-10
    res = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False)).run_deck(deck)
    out[elem] = {
        "energy": float(res["total_energy"]),
        "mo": np.asarray(res["mo_coefficients"], dtype=np.float64).tolist(),
    }
print(json.dumps(out))
"""
    env = _deterministic_env()
    runs = [
        json.loads(
            subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            ).stdout
        )
        for _ in range(3)
    ]
    for elem in ("C", "Ne"):
        ref_e = runs[0][elem]["energy"]
        ref_c = np.asarray(runs[0][elem]["mo"], dtype=np.float64)
        for idx in range(1, len(runs)):
            assert runs[idx][elem]["energy"] == ref_e, (
                f"{elem} DZ energy drifted across processes: {runs[idx][elem]['energy']} vs {ref_e}"
            )
            c_cur = np.asarray(runs[idx][elem]["mo"], dtype=np.float64)
            assert np.array_equal(c_cur, ref_c), (
                f"{elem} DZ degenerate 2p eigenvectors rotated across processes "
                f"(max|dC|={np.max(np.abs(c_cur - ref_c)):.3e})"
            )


def test_diatomic_n2_scf_bit_reproducible() -> None:
    """N2 DZ (2-fold degenerate pi_x/pi_y + PK regularization) must be bit-identical across processes."""
    script = """
import json
import numpy as np
import _phatpsy_core as core
from phatpsy.builder import build_molecule
from phatpsy.driver import PhatpsyDriver
from phatpsy.scf_control import ScfExtensionPolicy

deck = build_molecule(
    [("N", [0.0, 0.0, -1.0372]), ("N", [0.0, 0.0, 1.0372])],
    basis="DZ",
    units="bohr",
    spins=["up", "down"],
    net_spin=0,
)
deck.control.use_grid_fit = True
deck.control.atomic_smearing = 1e-3
deck.control.max_cycles = 25
deck.control.convergence = 1e-10
res = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False)).run_deck(deck)
pk = core.state.get_atom_record_pkpot(1, 55, 6, 2).copy()
print(json.dumps({
    "energy": float(res["total_energy"]),
    "cycles": int(res["cycles"]),
    "history": [float(c["total_energy"]) for c in res.get("cycle_history", [])],
    "pk1_a": pk[:, 0, 0].tolist(),
    "pk2_b": pk[:, 1, 1].tolist(),
}))
"""
    env = _deterministic_env()
    runs = [
        json.loads(
            subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            ).stdout
        )
        for _ in range(2)
    ]
    assert runs[0] == runs[1], "N2 DZ SCF trajectory or PK projector drifted across process invocations"


def _independent_qr_screening_fit(atom, mo_coefficients: np.ndarray, occupations: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Independent 400-point log-grid Poisson integral + SciPy QR-NNLS screening fit."""
    ng, r0, rmax = 400, 1.0e-4, 40.0
    h = float(np.log(rmax / r0) / (ng - 1))
    rg = r0 * np.exp(h * np.arange(ng, dtype=np.float64))

    basis_fns = atom.basis_functions
    na = [int(bf["n"]) for bf in basis_fns]
    la = [int(bf["l"]) for bf in basis_fns]
    etaa = [float(bf["zeta"]) for bf in basis_fns]

    shell_offset: list[int] = []
    off = 0
    for li in la:
        shell_offset.append(off)
        off += 2 * li + 1

    c_arr = np.asarray(mo_coefficients, dtype=np.float64)
    occ_arr = np.asarray(occupations, dtype=np.float64)
    p_alpha = (c_arr[:, :, 0] * occ_arr[None, :, 0]) @ c_arr[:, :, 0].T
    p_beta = (c_arr[:, :, 1] * occ_arr[None, :, 1]) @ c_arr[:, :, 1].T
    # Mirror Fortran DENMAT SIGNIF = 1e-8 threshold per spin channel
    p_alpha = np.where(np.abs(p_alpha) < 1.0e-8, 0.0, p_alpha)
    p_beta = np.where(np.abs(p_beta) < 1.0e-8, 0.0, p_beta)
    p_tot = p_alpha + p_beta
    sumocc = float(np.sum(occ_arr))

    nsto = len(na)
    r_grid = np.zeros((nsto, ng), dtype=np.float64)
    for i in range(nsto):
        anorm = ((2.0 * etaa[i]) ** (na[i] + 0.5)) / math.sqrt(math.factorial(2 * na[i]))
        r_grid[i] = anorm * (rg ** (na[i] - 1)) * np.exp(-etaa[i] * rg)

    rtot = np.zeros(ng, dtype=np.float64)
    for i in range(nsto):
        li = la[i]
        for j in range(nsto):
            if la[j] != li:
                continue
            d_bar = sum(
                float(p_tot[shell_offset[i] + m + li, shell_offset[j] + m + li])
                for m in range(-li, li + 1)
            )
            if abs(d_bar) > 1e-16:
                rtot += (d_bar / (4.0 * np.pi)) * r_grid[i] * r_grid[j]

    f = 4.0 * np.pi * (rg ** 3) * rtot
    f2 = 4.0 * np.pi * (rg ** 2) * rtot
    qcum = np.zeros(ng, dtype=np.float64)
    qcum[0] = f[0] / 3.0
    qcum[1:] = np.cumsum(0.5 * h * (f[:-1] + f[1:])) + qcum[0]
    ucum = np.zeros(ng, dtype=np.float64)
    ucum[:-1] = np.cumsum(0.5 * h * (f2[:-1] + f2[1:])[::-1])[::-1]

    ngrid = float(qcum[-1])
    scale = sumocc / ngrid
    s_exact = 1.0 - scale * (qcum + rg * ucum) / sumocc

    vexp = np.asarray(atom.model_potential["vexp"], dtype=np.float64)
    nk = len(vexp) - 1
    wt = h * rg * np.exp(-rg / 10.0)
    sqw = np.sqrt(wt)

    a_mat = np.zeros((ng + 1 + nk, nk), dtype=np.float64)
    b_vec = np.zeros(ng + 1 + nk, dtype=np.float64)
    a_mat[:ng, :] = sqw[:, None] * np.exp(-rg[:, None] * vexp[1:][None, :])
    b_vec[:ng] = sqw * s_exact
    a_mat[ng, :] = 1.0e3
    b_vec[ng] = 1.0e3
    ridge = math.sqrt(1.0e-9 * float(np.sum(a_mat[:ng, :] ** 2)) / float(nk))
    for k in range(nk):
        a_mat[ng + 1 + k, k] = ridge
        b_vec[ng + 1 + k] = ridge / float(nk)

    x_nnls, _ = scipy.optimize.nnls(a_mat, b_vec)
    weights = x_nnls / float(np.sum(x_nnls))
    vcoef_py = np.empty(nk + 1, dtype=np.float64)
    vcoef_py[0] = sumocc
    vcoef_py[1:] = -sumocc * weights
    return sumocc, ngrid, vcoef_py


@pytest.mark.parametrize("element", ["C", "N", "O", "F"])
def test_screening_fit_qr_nnls_parity_cnof(element: str) -> None:
    """Fortran DGELS-based nnls_small must agree with independent SciPy QR-NNLS to < 1e-10."""
    deck = build_molecule(
        [(element, [0.0, 0.0, 0.0])],
        basis="DZ",
        units="bohr",
        spins=["up"],
        net_spin=1,
    )
    deck.control.use_grid_fit = True
    deck.control.atomic_smearing = 1.0e-3
    deck.control.max_cycles = 200
    deck.control.convergence = 1.0e-10

    res = PhatpsyDriver(quiet=True, scf_policy=ScfExtensionPolicy(enabled=False)).run_deck(deck)
    atom = list(res["embedded_atoms"].values())[0]
    vcoef_fortran = np.asarray(atom.model_potential["vcoef"], dtype=np.float64)

    sumocc, q_rmax, vcoef_py = _independent_qr_screening_fit(
        atom,
        res["mo_coefficients"],
        res["occupations"],
    )
    assert abs(q_rmax - sumocc) < 1.0e-6, f"{element}: Poisson charge error {abs(q_rmax - sumocc):.3e}"
    max_diff = float(np.max(np.abs(vcoef_fortran - vcoef_py)))
    assert max_diff < 1.0e-10, f"{element}: Fortran vs QR-NNLS max|dvcoef| = {max_diff:.3e}"
