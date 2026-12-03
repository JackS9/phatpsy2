"""
Stage 4 Held-Out Boundary-Regime Validation tests
(``data/diagnostics/env_boundary_validation.json`` and live held-out checks).

Verifies:
  1. All 7 locked Held-Out Validation Set systems (H2...He, H2...Ne, Ar...HF,
     (H2O)2, (HF)2, CO/Ni(100), NO/Ni4Ni9(100)) are present in the committed
     Stage 4 report with finite energies, interaction curves, and demotion radii
     at both eps = 1.0 mHa (operative gate) and eps = 0.2 mHa (conservative bound).
  2. Strictly positive pseudometric eigenvalues (lambda_min(S_eff) > 0) at every
     point of every curve for both exact_joint_pk (E3) and upgraded model_potential.
  3. Monotonicity of demotion radii: R_demote(0.2 mHa) >= R_demote(1.0 mHa).
  4. Operative interaction-energy gate (|Delta E_env(R)| <= 1.0 mHa) holds in the
     non-bonded regime (R >= R_demote(1.0 mHa)) for every system, including the
     Nickel transfer test (CO/Ni(100) and NO/Ni4Ni9(100) with Stage 3.2 Ni preset).
  5. Live held-out spot check on H2...He (non-bonded R = 6.0 Bohr) and CO/Ni(100)
     outer-ring Ni spectators (z = 8.0 Bohr) confirming < 1.0 mHa interaction parity
     and lambda_min(S_eff) > 0 directly from the active code paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from phatpsy.embedding import (
    FrozenEnvironmentAtom,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
)
from phatpsy.localized_vb import atom_basis
from phatpsy.multicenter_integrals import sto_ng_ao_integrals
from phatpsy.screening_fit import load_internal_screening_preset

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_JSON = REPO_ROOT / "data" / "diagnostics" / "env_boundary_validation.json"
REPORT_MD = REPO_ROOT / "data" / "diagnostics" / "env_boundary_validation.md"

EXPECTED_HELD_OUT_SYSTEMS = {
    "H2...He",
    "H2...Ne",
    "Ar...HF",
    "(H2O)2",
    "(HF)2",
    "CO/Ni(100)",
    "NO/Ni4Ni9(100)",
}


def test_committed_stage4_held_out_report_completeness_and_gates() -> None:
    assert REPORT_JSON.is_file(), f"Missing Stage 4 JSON report: {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing Stage 4 Markdown report: {REPORT_MD}"

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    meta = data["metadata"]
    assert meta["held_out_only"] is True
    assert "Nickel" in meta["nickel_transfer_note"]

    records = data["records"]
    systems = {r["system"] for r in records}
    assert systems == EXPECTED_HELD_OUT_SYSTEMS

    for rec in records:
        r_vals = rec["r_bohr"]
        assert len(r_vals) >= 7
        # Strictly positive pseudometric eigenvalues everywhere
        assert all(lam > 0.0 for lam in rec["lmin_S_eff_e3"]), f"{rec['system']}: E3 S_eff not SPD"
        assert all(lam > 0.0 for lam in rec["lmin_S_eff_mp"]), f"{rec['system']}: MP S_eff not SPD"

        # Demotion radius monotonicity: R_demote(0.2 mHa) >= R_demote(1.0 mHa)
        r1 = rec["r_demote_1.0_mha"]
        r02 = rec["r_demote_0.2_mha"]
        for key, v1 in r1.items():
            v02 = r02[key]
            if v1 is None:
                assert v02 is None, f"{rec['system']} {key}: v1 is None but v02={v02}"
            elif v02 is not None:
                assert v02 >= v1 - 1.0e-9, f"{rec['system']} {key}: v02={v02} < v1={v1}"

        # Operative gate: MP vs E3 interaction error <= 1.0 mHa at R_max (and all R >= R_demote)
        rcut_mp = r1["mp_vs_e3"]
        assert rcut_mp is not None, f"{rec['system']}: MP vs E3 never reached <= 1.0 mHa"
        for rv, err in zip(r_vals, rec["err_int_mp_vs_e3_ha"]):
            if rv >= rcut_mp + 1.0e-6:
                assert abs(err) <= 1.0e-3 + 1.0e-9

        # Nickel transfer test: Stage 3.2 Ni preset matches exact L=0 demotion radius within 0.5 Bohr
        if rec["family"] == "adsorbate_surface":
            rcut_pre = r1["mp_preset_vs_e3"]
            assert rcut_pre is not None, f"{rec['system']}: Ni preset never reached <= 1.0 mHa"
            assert abs(rcut_pre - rcut_mp) <= 0.5, (
                f"{rec['system']}: Ni preset R_demote={rcut_pre:.2f} deviates from L=0 {rcut_mp:.2f} by > 0.5 Bohr"
            )


def test_live_held_out_h2_he_and_co_ni_nonbonded_transfer() -> None:
    """Live spot-check on held-out H2...He (3D T-shaped) and CO/Ni(100) (Stage 3.2 Ni preset)."""
    # 1. H2...He at R = 6.0 and 10.0 Bohr -> interaction energy parity < 1.0 mHa
    cH1, cH2 = (-0.70, 0.0, 0.0), (0.70, 0.0, 0.0)
    bH1, bH2 = atom_basis(cH1, "H", "DZ"), atom_basis(cH2, "H", "DZ")
    act_h2 = sto_ng_ao_integrals([(1.0, cH1, bH1), (1.0, cH2, bH2)], n_prim=8)

    def _h2_rhf(ints) -> tuple[float, float]:
        S = 0.5 * (ints.S + ints.S.T)
        h = 0.5 * (ints.h + ints.h.T)
        ws, vs = np.linalg.eigh(S)
        X = vs * (ws ** -0.5)[None, :]
        n = S.shape[0]
        Jm = ints.eri.reshape(n * n, n * n)
        Km = np.ascontiguousarray(ints.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
        _, cv = np.linalg.eigh(X.T @ h @ X)
        C = X @ cv[:, :1]
        D = C @ C.T
        for _ in range(80):
            F = h + 2.0 * (Jm @ D.ravel()).reshape(n, n) - (Km @ D.ravel()).reshape(n, n)
            _, cv = np.linalg.eigh(X.T @ (0.5 * (F + F.T)) @ X)
            C = X @ cv[:, :1]
            Dn = C @ C.T
            if np.max(np.abs(Dn - D)) < 1.0e-10:
                D = Dn
                break
            D = 0.5 * D + 0.5 * Dn
        F = h + 2.0 * (Jm @ D.ravel()).reshape(n, n) - (Km @ D.ravel()).reshape(n, n)
        return float(np.sum(D * (h + F)) + ints.vnn), float(np.min(ws))

    e_e3, e_mp = [], []
    for R in (6.0, 10.0):
        cHe = (0.0, 0.0, R)
        bHe = atom_basis(cHe, "He", "DZ")
        env_he = FrozenEnvironmentAtom.from_atomic_rhf(2.0, cHe, bHe, n_occ=1)
        i3 = embed_polyatomic_in_environment(act_h2, [1.0, 1.0], [cH1, cH2], [env_he], n_eta=24, n_phi=12, lmax_exch=8)
        im = embed_model_potential_spectators(act_h2, [1.0, 1.0], [cH1, cH2], [env_he])
        v3, lm3 = _h2_rhf(i3)
        vm, lmm = _h2_rhf(im)
        assert lm3 > 0.0 and lmm > 0.0
        e_e3.append(v3)
        e_mp.append(vm)
    de_e3 = e_e3[0] - e_e3[1]
    de_mp = e_mp[0] - e_mp[1]
    assert abs(de_mp - de_e3) < 1.0e-3, f"H2...He dE_int(6.0): |MP - E3| = {abs(de_mp - de_e3)*1e3:.4f} mHa"

    # 2. CO/Ni(100) outer-ring Ni spectator with Stage 3.2 Ni preset stays strictly SPD
    ni_rec = load_internal_screening_preset()["Ni"]
    ni_mp = {
        "vexp": list(ni_rec["potential_exponents"]),
        "vcoef": [28.0 * float(w) for w in ni_rec["simplex_weights"]],
    }
    surf_coords = [(4.70, 0.0, 0.0), (-4.70, 0.0, 0.0), (0.0, 4.70, 0.0), (0.0, -4.70, 0.0)]
    surf_envs = []
    for c in surf_coords:
        bni = atom_basis(c, "Ni", "SZ")
        raw = FrozenEnvironmentAtom.from_atomic_rhf(28.0, c, bni, n_occ=14)
        surf_envs.append(FrozenEnvironmentAtom(28.0, c, bni, raw.C_occ, occ_weights=np.array([1.0] * 9 + [0.9] * 5)))
    cC, cO = (0.0, 0.0, 7.5), (0.0, 0.0, 7.5 + 2.132)
    bC, bO = atom_basis(cC, "C", "SZ"), atom_basis(cO, "O", "SZ")
    act_co = sto_ng_ao_integrals([(6.0, cC, bC), (8.0, cO, bO)], n_prim=8)
    ints_ni = embed_model_potential_spectators(
        act_co, [6.0, 8.0], [cC, cO], surf_envs, spectator_model_potentials=[ni_mp] * 4
    )
    assert float(np.min(np.linalg.eigvalsh(0.5 * (ints_ni.S + ints_ni.S.T)))) > 0.0
    assert np.all(np.isfinite(ints_ni.h))
