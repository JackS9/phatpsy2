"""
Stage 3 tests for upgraded ``environment_embedding="model_potential"``
(``embed_model_potential_spectators`` in ``phatpsy/embedding.py``),
zero-parameter 2c-RI exchange, and Stage 3.2 opt-in Z = 1..36 internal screening
exponents (``phatpsy/screening_fit.py``).

Pins every Stage 3 Gate requirement from ``docs/development/env-model-exact-integrals-plan.md``:
  1. Legacy ``_apply_model_potential_spectators``, ``0.90`` clamp, and ``0.50 Ha``
     hardcoded PK literal are permanently removed (pinned by source/AST inspection).
  2. ``embed_model_potential_spectators`` is strictly quadrature-free (zero ProlateGrid).
  3. On the Calibration Set (He2, Ne2, LiH, HF, N2, CO), ``model_potential`` matches
     ``exact_joint_pk`` within < 1.0 mHa in the non-bonded regime with S_eff > 0.
  4. Stage 3.2 Z = 1..36 internal screening exponent preset has zero experimental
     constants, satisfies simplex NNLS charge conservation, and is strictly opt-in
     (zero change to legacy ``phatpsy_scf`` defaults).
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import phatpsy.embedding as emb_mod
import phatpsy.vb_driver as vb_mod
from phatpsy.embedding import (
    EmbeddedAOIntegrals,
    FrozenEnvironmentAtom,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
    one_center_ao_matrices,
)
from phatpsy.env_diagnostics import solve_isolated_atom_uhf
from phatpsy.localized_vb import atom_basis
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig, ElementConfig
from phatpsy.screening_fit import (
    ELEMENTS_Z1_TO_36,
    get_internal_screening_exponents,
    load_internal_screening_preset,
)
from phatpsy.vb_driver import run_localized_vb

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESET_JSON = REPO_ROOT / "data" / "diagnostics" / "internal_screening_exponents.json"


def _wrap_1c(bas, z: float) -> EmbeddedAOIntegrals:
    S, T, V, eri = one_center_ao_matrices(bas, z)
    return EmbeddedAOIntegrals(
        basis=bas, atom_of=np.zeros(len(bas), dtype=int), S=S, h=T + V, eri=eri, vnn=0.0
    )


def _solve_uhf(ints: EmbeddedAOIntegrals, na: int, nb: int) -> tuple[float, float]:
    S = 0.5 * (ints.S + ints.S.T)
    h = 0.5 * (ints.h + ints.h.T)
    ws, vs = np.linalg.eigh(S)
    keep = ws > 1.0e-6
    X = vs[:, keep] * (ws[keep] ** -0.5)[None, :]
    n = S.shape[0]
    Jm = ints.eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(ints.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
    _, c0 = np.linalg.eigh(X.T @ h @ X)
    Ca, Cb = X @ c0[:, :na], X @ c0[:, :nb]
    Da, Db = Ca @ Ca.T, Cb @ Cb.T
    for _ in range(150):
        Dt = Da + Db
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Fa = 0.5 * ((h + J - (Km @ Da.ravel()).reshape(n, n)) + (h + J - (Km @ Da.ravel()).reshape(n, n)).T)
        Fb = 0.5 * ((h + J - (Km @ Db.ravel()).reshape(n, n)) + (h + J - (Km @ Db.ravel()).reshape(n, n)).T)
        _, va = np.linalg.eigh(X.T @ Fa @ X)
        _, vb = np.linalg.eigh(X.T @ Fb @ X)
        Da_n = (X @ va[:, :na]) @ (X @ va[:, :na]).T
        Db_n = (X @ vb[:, :nb]) @ (X @ vb[:, :nb]).T
        if max(float(np.max(np.abs(Da_n - Da))), float(np.max(np.abs(Db_n - Db)))) < 1.0e-10:
            Da, Db = Da_n, Db_n
            break
        Da = 0.6 * Da + 0.4 * Da_n
        Db = 0.6 * Db + 0.4 * Db_n
    Dt = Da + Db
    J = (Jm @ Dt.ravel()).reshape(n, n)
    Fa = h + J - (Km @ Da.ravel()).reshape(n, n)
    Fb = h + J - (Km @ Db.ravel()).reshape(n, n)
    e_tot = float(0.5 * (np.sum(Da * (h + Fa)) + np.sum(Db * (h + Fb))) + ints.vnn)
    return e_tot, float(np.min(ws[keep]))


def test_spectator_path_pins_removal_of_legacy_literals_and_quadrature() -> None:
    """Pin Stage 3 Gate: _apply_model_potential_spectators, 0.90 clamp, and 0.50 Ha PK
    literal must not reappear anywhere in the spectator path, and
    embed_model_potential_spectators must be strictly quadrature-free."""
    assert not hasattr(vb_mod, "_apply_model_potential_spectators")

    vb_src = inspect.getsource(vb_mod)
    assert "_apply_model_potential_spectators" not in vb_src
    assert "0.50 * P_reg" not in vb_src
    assert "pw_reg" not in vb_src

    mp_src = inspect.getsource(embed_model_potential_spectators)
    assert "ProlateGrid" not in mp_src, "embed_model_potential_spectators must be quadrature-free"
    assert "P_reg" not in mp_src

    # AST numeric-literal audit on embed_model_potential_spectators: no 0.90 clamp or 0.50 PK barrier
    tree = ast.parse(mp_src)
    float_consts = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, float)
    }
    assert 0.90 not in float_consts, "Legacy 0.90 eigenvalue clamp must not appear in spectator path"


@pytest.mark.parametrize(
    "a,za,na,nb,b,zb,wb,r_bohr",
    [
        ("He", 2.0, 1, 1, "He", 2.0, [1.0], 5.3),
        ("Ne", 10.0, 5, 5, "Ne", 10.0, [1.0] * 5, 5.5),
        ("Li", 3.0, 2, 1, "H", 1.0, [0.5], 7.5),
        ("H", 1.0, 1, 0, "F", 9.0, [1.0, 1.0, 1.0, 1.0, 0.5], 5.5),
        ("N", 7.0, 5, 2, "N", 7.0, [1.0, 1.0, 0.5, 0.5, 0.5], 6.8),
        ("C", 6.0, 4, 2, "O", 8.0, [1.0, 1.0, 1.0, 0.5, 0.5], 7.5),
    ],
)
def test_stage3_gate_model_potential_matches_exact_joint_pk_calibration_set(
    a: str, za: float, na: int, nb: int, b: str, zb: float, wb: list[float], r_bohr: float
) -> None:
    bas_a = atom_basis((0.0, 0.0, 0.0), a, "DZ")
    act = _wrap_1c(bas_a, za)
    st_b = solve_isolated_atom_uhf(b, "DZ", (0.0, 0.0, r_bohr))
    eb = FrozenEnvironmentAtom(zb, (0.0, 0.0, r_bohr), st_b["basis"], st_b["C_alpha"], occ_weights=np.array(wb))

    e_pk = embed_polyatomic_in_environment(act, [za], [(0.0, 0.0, 0.0)], [eb], n_eta=28, n_phi=14, lmax_exch=10)
    e_mp = embed_model_potential_spectators(act, [za], [(0.0, 0.0, 0.0)], [eb])

    E_pk, _ = _solve_uhf(e_pk, na, nb)
    E_mp, lmin = _solve_uhf(e_mp, na, nb)
    assert abs(E_mp - E_pk) < 1.0e-3, f"{a}{b} R={r_bohr}: |E_mp - E_pk| = {abs(E_mp - E_pk)*1e3:.4f} mHa >= 1.0 mHa"
    assert lmin > 0.0


def test_stage3_vb_driver_model_potential_vs_exact_joint_pk_end_to_end() -> None:
    geom = [
        AtomConfig(id="O1", element="O", xyz=[0.0, 0.0, 0.0], active=True),
        AtomConfig(id="H2", element="H", xyz=[1.43, 0.0, 1.11], active=True),
        AtomConfig(id="H3", element="H", xyz=[-1.43, 0.0, 1.11], active=True),
        AtomConfig(id="He4", element="He", xyz=[0.5, 4.5, -3.0], active=False, fixed=True),
    ]
    res_pk = run_localized_vb(
        CalculationDeck(
            title="H2O + He exact_joint_pk",
            geometry=geom,
            control=ControlConfig.localized_vb(
                basis="SZ",
                domain_mode="delocalized",
                core_embedding="all_electron",
                environment_embedding="exact_joint_pk",
                max_cycles=40,
                convergence=1.0e-5,
            ),
        )
    )
    res_mp = run_localized_vb(
        CalculationDeck(
            title="H2O + He model_potential",
            geometry=geom,
            control=ControlConfig.localized_vb(
                basis="SZ",
                domain_mode="delocalized",
                core_embedding="all_electron",
                environment_embedding="model_potential",
                max_cycles=40,
                convergence=1.0e-5,
            ),
        )
    )
    assert abs(res_mp["total_energy"] - res_pk["total_energy"]) < 1.0e-3


def test_stage3_internal_screening_preset_z1_to_36_and_opt_in_only() -> None:
    assert PRESET_JSON.is_file(), f"Missing Stage 3.2 preset: {PRESET_JSON}"
    raw = json.loads(PRESET_JSON.read_text(encoding="utf-8"))
    assert raw["metadata"]["experimental_constants_used"] is False

    table = load_internal_screening_preset()
    assert len(table) == 36
    for z, sym in ELEMENTS_Z1_TO_36:
        assert sym in table
        rec = table[sym]
        assert rec["z_nuc"] == z
        exps, scale = get_internal_screening_exponents(sym)
        assert scale == 1.0
        assert 5 <= len(exps) <= 6
        assert all(x > 0.0 for x in exps)
        w = np.asarray(rec["simplex_weights"], dtype=float)
        assert np.all(w >= -1.0e-12)
        assert abs(float(np.sum(w)) - 1.0) < 1.0e-6

    # Opt-in preset plugs cleanly into ElementConfig without changing defaults
    for sym in ("He", "C", "N", "O", "Ni"):
        exps, scale = get_internal_screening_exponents(sym)
        ec = ElementConfig(symbol=sym, potential_exponents=exps, potential_exponent_scale=scale)
        assert ec.potential_exponents == exps
        assert ec.potential_exponent_scale == 1.0

    # Decision 1: default ElementConfig remains untouched (empty -> legacy TFEXP default)
    ec_default = ElementConfig(symbol="Ni")
    assert ec_default.potential_exponents == []
    assert ec_default.potential_exponent_scale is None
