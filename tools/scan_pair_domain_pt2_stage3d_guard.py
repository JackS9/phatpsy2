"""Stage 3d Guard Scan: OO-PT2 Reference-Rise Guard (pt2_max_ref_rise_ha).

Measures what the approved Stage 3c ``pt2_max_ref_rise_ha = 0.05`` guard is
costing across:
  - Block (b): EO, TS1, BIRAD, TS2, AA at DZ and DZP
  - Block (e): butadiene and benzene at DZ (Stage 3c 0.05 baseline recorded for
    benzene DZP; relaxed guard values skipped due to 6480.6 s single-run wall time)
  - Block (d): NO_mol_tilted_S3 at SZ (CAS(11,11), large_cas_fast_koopmans=True)

Guard values scanned:
  - ``0.05`` (Stage 3c baseline reused verbatim for Block (b)/(e); also run at
    default ``max_iter=25`` on the slab alongside Stage 3c's ``max_iter=3`` baseline)
  - ``0.10``
  - ``0.20``
  - ``inf`` (guard disabled; all other §9 safeguards remain at approved defaults)

Generates ``data/diagnostics/pair_domain_pt2_stage3d_guard_scan.json`` with
``THREADS=1`` pinned and incremental checkpointing after every run.
Frozen datasets are read-only and never modified.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pin_single_thread_env() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


pin_single_thread_env()

from phatpsy.correlation_remainder import (
    BLOCK_B_SPECS,
    _build_block_e_system,
    build_sto6g_integrals,
    pyscf_mean_field,
)
from phatpsy.localized_vb import MaskedVB
from phatpsy.masked_trust_region import MaskedTrustRegionConfig
from phatpsy.pair_domain_pt2 import HA_TO_MHA
from phatpsy.pair_domain_pt2_grad import optimize_pair_domain_pt2_orbitals
from phatpsy.schema import CalculationDeck
from phatpsy.vb_driver import _build_general_vb_setup
from tools.validate_pair_domain_pt2 import (
    _infer_groups_from_masks,
    _solve_subspace_lowest,
)
from tools.validate_pair_domain_pt2_stage3c import _solve_slab_with_exact_model

HARTREE_TO_KCAL = 627.5094740631
LOCKED_STAGE3B = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_validation.json"
LOCKED_STAGE3C = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3c_validation.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "diagnostics" / "pair_domain_pt2_stage3d_guard_scan.json"

GUARD_GRID: List[Tuple[str, float]] = [
    ("0.05", 0.05),
    ("0.10", 0.10),
    ("0.20", 0.20),
    ("inf", float("inf")),
]


def _guard_value_json(val: float) -> Optional[float]:
    return None if math.isinf(val) else float(val)


def _load_or_init_payload() -> Dict[str, Any]:
    if DEFAULT_OUTPUT.exists():
        payload = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    else:
        payload = {}
    base_cfg = MaskedTrustRegionConfig().to_dict()
    payload.update(
        {
            "schema_version": "1.0",
            "plan": "docs/development/dynamic-correlation-build-plan.md (Stage 3d)",
            "design_note": "docs/development/pair-domain-pt2-stage3c-design-note.md",
            "generated_by": "tools/scan_pair_domain_pt2_stage3d_guard.py",
            "threads_pinned": 1,
            "zero_pyscf_production_path": True,
            "defaults_unchanged": True,
            "guard_values_scanned": ["0.05", "0.10", "0.20", "inf"],
            "other_safeguards_fixed": base_cfg,
            "benzene_dzp_policy": (
                "Reused Stage 3c 0.05 baseline only; relaxed guard values (0.10, 0.20, inf) "
                "skipped because a single 6-iteration benzene DZP run took 6480.6 s (~108 min) in Stage 3c."
            ),
        }
    )
    payload.setdefault("block_b", [])
    payload.setdefault("block_e", [])
    payload.setdefault("block_d_slab", [])
    return payload


def _save_payload(payload: Dict[str, Any]) -> None:
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _extract_row_from_fb(
    *,
    guard_label: str,
    guard_val: float,
    fb: Dict[str, Any],
    e_cas_pt2_tot_ha: float,
    reused_from_stage3c: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    d_loc_mha = abs(float(fb["e_tot_ha"]) - e_cas_pt2_tot_ha) * HA_TO_MHA
    signed_loc_mha = (float(fb["e_tot_ha"]) - e_cas_pt2_tot_ha) * HA_TO_MHA
    row: Dict[str, Any] = {}
    if extra:
        row.update(extra)
    row.update(
        {
            "guard_label": guard_label,
            "max_ref_rise_ha": _guard_value_json(guard_val),
            "reused_from_stage3c": bool(reused_from_stage3c),
            "e_vb_0_ha": float(fb["e_ref_0_ha"]),
            "e_pt2_unrelaxed_tot_ha": float(fb["e_tot_0_ha"]),
            "e_oo_pt2_tot_ha": float(fb["e_tot_ha"]),
            "e_cas_pt2_tot_ha": float(e_cas_pt2_tot_ha),
            "delta_e_feedback_mha": float(fb["delta_e_feedback_mha"]),
            "delta_e_ref_mha": float(fb["delta_e_ref_mha"]),
            "delta_e_oo_pt2_loc_mha": float(d_loc_mha),
            "delta_e_oo_pt2_loc_signed_mha": float(signed_loc_mha),
            "converged": bool(fb["converged"]),
            "n_iter": int(fb["n_iter"]),
            "stop_reason": str(fb["stop_reason"]),
            "min_denom_ha": float(fb["trust_result"].min_denom_ha),
            "max_amp": float(fb["trust_result"].max_amp),
            "min_ci_overlap_seen": float(fb["trust_result"].min_ci_overlap_seen),
            "grad_norm_l2_final": float(fb["grad_norm_l2"]),
            "drift_metrics": dict(fb["drift_metrics"]),
            "wall_time_s": float(fb["wall_time_s"]),
        }
    )
    return row


def run_block_b_scan(
    payload: Dict[str, Any],
    stage3b: Dict[str, Any],
    stage3c: Dict[str, Any],
) -> None:
    by_3b = {(r["path_point"], r["basis"]): r for r in stage3b["block_b"]}
    by_3c = {(r["path_point"], r["basis"]): r for r in stage3c["block_b"]}
    done_keys = {(r["path_point"], r["basis"], r["guard_label"]) for r in payload["block_b"]}

    for basis in ("DZ", "DZP"):
        for pt in ("EO", "TS1", "BIRAD", "TS2", "AA"):
            # 1. Reuse 0.05 baseline from Stage 3c verbatim
            if (pt, basis, "0.05") not in done_keys:
                r3c = by_3c[(pt, basis)]
                e_oo = float(r3c["e_oo_pt2_tot_ha"])
                e_cas = float(r3c["e_cas_pt2_tot_ha"])
                payload["block_b"].append(
                    {
                        "path_point": pt,
                        "basis": basis,
                        "guard_label": "0.05",
                        "max_ref_rise_ha": 0.05,
                        "reused_from_stage3c": True,
                        "e_vb_0_ha": float(r3c["e_vb_0_ha"]),
                        "e_pt2_unrelaxed_tot_ha": float(r3c["e_pt2_unrelaxed_tot_ha"]),
                        "e_oo_pt2_tot_ha": e_oo,
                        "e_cas_pt2_tot_ha": e_cas,
                        "delta_e_feedback_mha": float(r3c["delta_e_feedback_mha"]),
                        "delta_e_ref_mha": float(r3c["delta_e_ref_mha"]),
                        "delta_e_oo_pt2_loc_mha": float(r3c["delta_e_oo_pt2_loc_mha"]),
                        "delta_e_oo_pt2_loc_signed_mha": float((e_oo - e_cas) * HA_TO_MHA),
                        "converged": bool(r3c["stop_reason"] == "converged"),
                        "n_iter": int(r3c["n_iter"]),
                        "stop_reason": str(r3c["stop_reason"]),
                        "drift_metrics": dict(r3c["drift_metrics"]),
                        "wall_time_s": float(r3c["wall_time_s"]),
                    }
                )
                done_keys.add((pt, basis, "0.05"))
                _save_payload(payload)

            missing_guards = [
                (gl, gv) for gl, gv in GUARD_GRID if gl != "0.05" and (pt, basis, gl) not in done_keys
            ]
            if not missing_guards:
                continue

            # Solve MaskedVB once for this (pt, basis)
            spec = BLOCK_B_SPECS[pt]
            deck = CalculationDeck.from_yaml(REPO_ROOT / spec["deck_path"])
            deck.ensure_atom_ids()
            atoms = list(deck.geometry)
            ints = build_sto6g_integrals(atoms, basis)
            roles, m_vb, nelec_act, x0 = _build_general_vb_setup(
                atoms,
                ints,
                "bond_local",
                "all_electron",
                0,
                0,
                vb_orbital_specs=deck.control.vb_orbital_specs,
                sto_ng_primitives=6,
            )
            vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
            vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
            p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)
            e_cas_pt2 = float(by_3b[(pt, basis)]["tiers"]["tier_1"]["casscf"]["e_tot_ha"])

            for gl, gv in missing_guards:
                cfg = MaskedTrustRegionConfig(max_ref_rise_ha=gv)
                fb = optimize_pair_domain_pt2_orbitals(
                    vb_m,
                    vb_r.x,
                    e_vb_expected_ha=float(vb_r.fun),
                    pair_of_inact=p_in,
                    pair_of_act=p_ac,
                    pair_labels=p_lbls,
                    group_atoms=g_at,
                    domain_tier="tier_1",
                    domain_mode="fixed_path",
                    trust_config=cfg,
                )
                row = _extract_row_from_fb(
                    guard_label=gl,
                    guard_val=gv,
                    fb=fb,
                    e_cas_pt2_tot_ha=e_cas_pt2,
                    extra={"path_point": pt, "basis": basis},
                )
                payload["block_b"].append(row)
                done_keys.add((pt, basis, gl))
                _save_payload(payload)
                dm = row["drift_metrics"]
                print(
                    f"  [b] {pt:5s} {basis:3s} g={gl:4s}: stop={row['stop_reason']:28s} "
                    f"it={row['n_iter']:2d} dE_fb={row['delta_e_feedback_mha']:+7.2f} "
                    f"dE_ref={row['delta_e_ref_mha']:+7.2f} loc={row['delta_e_oo_pt2_loc_signed_mha']:+7.2f} "
                    f"rot={dm['max_orb_rotation_rad']:.3f} pop={dm['max_pop_drift_e']:.3f} "
                    f"jac={dm['top3_pair_jaccard']:.2f} ({row['wall_time_s']:.1f}s)",
                    flush=True,
                )


def run_block_e_scan(
    payload: Dict[str, Any],
    stage3b: Dict[str, Any],
    stage3c: Dict[str, Any],
) -> None:
    by_3b = {(r["system"], r["basis"]): r for r in stage3b["block_e"]}
    by_3c = {(r["system"], r["basis"]): r for r in stage3c["block_e"]}
    done_keys = {(r["system"], r["basis"], r["guard_label"]) for r in payload["block_e"]}

    # Record 0.05 baselines from Stage 3c for butadiene DZ, benzene DZ, and benzene DZP (reference only)
    for sys_name, basis in (("butadiene", "DZ"), ("benzene", "DZ"), ("benzene", "DZP")):
        if (sys_name, basis, "0.05") not in done_keys:
            r3c = by_3c[(sys_name, basis)]
            e_oo = float(r3c["e_oo_pt2_tot_ha"])
            e_cas = float(r3c["e_cas_pt2_tot_ha"])
            payload["block_e"].append(
                {
                    "system": sys_name,
                    "basis": basis,
                    "guard_label": "0.05",
                    "max_ref_rise_ha": 0.05,
                    "reused_from_stage3c": True,
                    "e_vb_0_ha": float(r3c["e_vb_0_ha"]),
                    "e_pt2_unrelaxed_tot_ha": float(r3c["e_pt2_unrelaxed_tot_ha"]),
                    "e_oo_pt2_tot_ha": e_oo,
                    "e_cas_pt2_tot_ha": e_cas,
                    "delta_e_feedback_mha": float(r3c["delta_e_feedback_mha"]),
                    "delta_e_ref_mha": None,  # not serialized in Stage 3c block_e (capped at <= 50.0 mHa)
                    "delta_e_oo_pt2_loc_mha": float(r3c["delta_e_oo_pt2_loc_mha"]),
                    "delta_e_oo_pt2_loc_signed_mha": float((e_oo - e_cas) * HA_TO_MHA),
                    "converged": bool(r3c["stop_reason"] == "converged"),
                    "n_iter": int(r3c["n_iter"]),
                    "stop_reason": str(r3c["stop_reason"]),
                    "drift_metrics": dict(r3c["drift_metrics"]),
                    "wall_time_s": float(r3c["wall_time_s"]),
                }
            )
            done_keys.add((sys_name, basis, "0.05"))
            _save_payload(payload)

    # Run relaxed guards on butadiene DZ and benzene DZ
    for sys_name in ("butadiene", "benzene"):
        basis = "DZ"
        missing_guards = [
            (gl, gv) for gl, gv in GUARD_GRID if gl != "0.05" and (sys_name, basis, gl) not in done_keys
        ]
        if not missing_guards:
            continue

        atoms, core_g, sigma_g, pi_g = _build_block_e_system(sys_name)
        ints = build_sto6g_integrals(atoms, basis)
        atom_of = np.asarray(ints.atom_of, dtype=int)
        id_to_ia = {a.id: ia for ia, a in enumerate(atoms)}
        is_pi = np.array([((int(bf.l) - abs(int(bf.m))) % 2 == 1) for bf in ints.basis], dtype=bool)
        n_i = len(core_g) + len(sigma_g)
        n_a = 2 * len(pi_g)
        nelec_act = (len(pi_g), len(pi_g))
        roles = ["inactive"] * n_i + ["active"] * n_a
        with contextlib.redirect_stdout(io.StringIO()):
            mf = pyscf_mean_field(ints, (n_i + nelec_act[0], n_i + nelec_act[1]), "RHF")
        F_ao = np.asarray(mf.get_fock(), dtype=float)
        m_vb, x0 = [], []
        cores_map: Dict[str, np.ndarray] = {}
        for grp in core_g:
            ia = id_to_ia[grp[0]]
            idx_s = np.where((atom_of == ia) & (~is_pi))[0]
            v = _solve_subspace_lowest(F_ao, ints.S, idx_s, 1)[0]
            m_vb.append(idx_s)
            x0.append(v)
            cores_map[grp[0]] = v
        for grp in sigma_g:
            ias = [id_to_ia[aid] for aid in grp]
            idx_s = np.where(np.isin(atom_of, ias) & (~is_pi))[0]
            cs = [cores_map[aid] for aid in grp if aid in cores_map]
            P_c = np.column_stack(cs) if cs else None
            v = _solve_subspace_lowest(F_ao, ints.S, idx_s, 1, project_out=P_c)[0]
            m_vb.append(idx_s)
            x0.append(v)
        for grp in pi_g:
            ias = [id_to_ia[aid] for aid in grp]
            idx_p = np.where(np.isin(atom_of, ias) & is_pi)[0]
            for v in _solve_subspace_lowest(F_ao, ints.S, idx_p, 2):
                m_vb.append(idx_p.copy())
                x0.append(v)

        vb_m = MaskedVB(ints, roles, m_vb, nelec_act)
        vb_r = vb_m.optimize(vb_m.pack(x0), maxiter=600, gtol=1.0e-6)
        p_in, p_ac, p_lbls, g_at = _infer_groups_from_masks(ints, atoms, roles, m_vb)
        e_cas_pt2 = float(by_3b[(sys_name, basis)]["tiers"]["tier_1"]["casscf"]["e_tot_ha"])

        for gl, gv in missing_guards:
            cfg = MaskedTrustRegionConfig(max_ref_rise_ha=gv)
            fb = optimize_pair_domain_pt2_orbitals(
                vb_m,
                vb_r.x,
                e_vb_expected_ha=float(vb_r.fun),
                pair_of_inact=p_in,
                pair_of_act=p_ac,
                pair_labels=p_lbls,
                group_atoms=g_at,
                domain_tier="tier_1",
                domain_mode="fixed_path",
                trust_config=cfg,
            )
            row = _extract_row_from_fb(
                guard_label=gl,
                guard_val=gv,
                fb=fb,
                e_cas_pt2_tot_ha=e_cas_pt2,
                extra={"system": sys_name, "basis": basis},
            )
            payload["block_e"].append(row)
            done_keys.add((sys_name, basis, gl))
            _save_payload(payload)
            dm = row["drift_metrics"]
            print(
                f"  [e] {sys_name:10s} {basis:3s} g={gl:4s}: stop={row['stop_reason']:28s} "
                f"it={row['n_iter']:2d} dE_fb={row['delta_e_feedback_mha']:+7.2f} "
                f"dE_ref={row['delta_e_ref_mha']:+7.2f} loc={row['delta_e_oo_pt2_loc_signed_mha']:+7.2f} "
                f"rot={dm['max_orb_rotation_rad']:.3f} pop={dm['max_pop_drift_e']:.3f} "
                f"jac={dm['top3_pair_jaccard']:.2f} ({row['wall_time_s']:.1f}s)",
                flush=True,
            )


def run_slab_scan(
    payload: Dict[str, Any],
    stage3b: Dict[str, Any],
    stage3c: Dict[str, Any],
) -> None:
    slab_sys = "NO_mol_tilted_S3"
    by_3b_d = {r["slab_system"]: r for r in stage3b["block_d"]}
    e_cas_pt2 = float(by_3b_d[slab_sys]["tier_1"]["casscf"]["e_tot_ha"])

    # Record Stage 3c max_iter=3 baseline for direct reference
    if "stage3c_slab_max_iter_3_baseline" not in payload:
        p3c = stage3c["slab_proof_of_fix"]
        d3c = [r for r in stage3c["block_d"] if r["slab_system"] == slab_sys][0]
        payload["stage3c_slab_max_iter_3_baseline"] = {
            "slab_system": slab_sys,
            "basis": "SZ",
            "guard_label": "0.05",
            "max_ref_rise_ha": 0.05,
            "max_iter_cap": 3,
            "reused_from_stage3c": True,
            "e_oo_pt2_tot_ha": float(d3c["oo_pt2_tot_ha"]),
            "e_cas_pt2_tot_ha": float(d3c["e_cas_pt2_tot_ha"]),
            "delta_e_feedback_mha": float(p3c["delta_e_feedback_mha"]),
            "delta_e_oo_pt2_loc_mha": float(d3c["delta_e_oo_pt2_loc_mha"]),
            "delta_e_oo_pt2_loc_signed_mha": float((float(d3c["oo_pt2_tot_ha"]) - float(d3c["e_cas_pt2_tot_ha"])) * HA_TO_MHA),
            "n_iter": int(p3c["n_iter"]),
            "stop_reason": str(p3c["stop_reason"]),
            "drift_metrics": dict(p3c["drift_metrics"]),
            "wall_time_s": float(p3c["feedback_wall_s"]),
        }
        _save_payload(payload)

    done_keys = {r["guard_label"] for r in payload["block_d_slab"]}
    missing_guards = [(gl, gv) for gl, gv in GUARD_GRID if gl not in done_keys]
    if not missing_guards:
        return

    ctx = _solve_slab_with_exact_model(slab_sys)
    ints = ctx["ints"]
    p_lbls = ["Ni1_NO", "Ni2_NO", "Ni3_NO", "Ni4_NO", "NO_rxn"]
    g_at = [{0, 4, 5}, {1, 4, 5}, {2, 4, 5}, {3, 4, 5}, {4, 5}]
    p_ac = [
        int(ints.atom_of[int(np.argmax(np.abs(ctx["Ca"][:, t])))])
        if int(ints.atom_of[int(np.argmax(np.abs(ctx["Ca"][:, t])))]) < 4
        else 4
        for t in range(ctx["Ca"].shape[1])
    ]
    p_in = [
        int(ints.atom_of[int(np.argmax(np.abs(ctx["Ci"][:, k])))])
        if int(ints.atom_of[int(np.argmax(np.abs(ctx["Ci"][:, k])))]) < 4
        else 4
        for k in range(ctx["Ci"].shape[1])
    ]

    for gl, gv in missing_guards:
        cfg = MaskedTrustRegionConfig(max_ref_rise_ha=gv)
        fb = optimize_pair_domain_pt2_orbitals(
            ctx["vb_model"],
            ctx["x_opt"],
            e_vb_expected_ha=ctx["e_vb_ha"],
            pair_of_inact=p_in,
            pair_of_act=p_ac,
            pair_labels=p_lbls,
            group_atoms=g_at,
            domain_tier="tier_1",
            domain_mode="fixed_path",
            embedded_slab=True,
            large_cas_fast_koopmans=True,
            trust_config=cfg,
        )
        row = _extract_row_from_fb(
            guard_label=gl,
            guard_val=gv,
            fb=fb,
            e_cas_pt2_tot_ha=e_cas_pt2,
            extra={
                "slab_system": slab_sys,
                "basis": "SZ",
                "large_cas_fast_koopmans": True,
                "max_iter_cap": int(cfg.max_iter),
            },
        )
        payload["block_d_slab"].append(row)
        done_keys.add(gl)
        _save_payload(payload)
        dm = row["drift_metrics"]
        print(
            f"  [d] {slab_sys} SZ g={gl:4s}: stop={row['stop_reason']:28s} "
            f"it={row['n_iter']:2d} dE_fb={row['delta_e_feedback_mha']:+7.2f} "
            f"dE_ref={row['delta_e_ref_mha']:+7.2f} loc={row['delta_e_oo_pt2_loc_signed_mha']:+7.2f} "
            f"rot={dm['max_orb_rotation_rad']:.3f} pop={dm['max_pop_drift_e']:.3f} "
            f"jac={dm['top3_pair_jaccard']:.2f} ({row['wall_time_s']:.1f}s)",
            flush=True,
        )


def _compute_summaries(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Compute barrier table and per-guard aggregates directly from recorded rows."""
    by_b = {(r["path_point"], r["basis"], r["guard_label"]): r for r in payload["block_b"]}
    barriers: Dict[str, Dict[str, Any]] = {}
    for basis in ("DZ", "DZP"):
        barriers[basis] = {}
        for gl, _ in GUARD_GRID:
            eo = by_b.get(("EO", basis, gl))
            ts1 = by_b.get(("TS1", basis, gl))
            if eo and ts1:
                b_oo = (ts1["e_oo_pt2_tot_ha"] - eo["e_oo_pt2_tot_ha"]) * HARTREE_TO_KCAL
                b_cas = (ts1["e_cas_pt2_tot_ha"] - eo["e_cas_pt2_tot_ha"]) * HARTREE_TO_KCAL
                gap = b_oo - b_cas
                barriers[basis][gl] = {
                    "barrier_oo_pt2_kcal": float(b_oo),
                    "barrier_cas_pt2_kcal": float(b_cas),
                    "barrier_gap_kcal": float(gap),
                    "abs_barrier_gap_kcal": float(abs(gap)),
                    "passes_2kcal_bar": bool(abs(gap) < 2.0),
                }
    return {"eo_to_ts1_barriers": barriers}


def main() -> None:
    pin_single_thread_env()
    t0 = time.perf_counter()
    stage3b = json.loads(LOCKED_STAGE3B.read_text(encoding="utf-8"))
    stage3c = json.loads(LOCKED_STAGE3C.read_text(encoding="utf-8"))
    payload = _load_or_init_payload()

    print("=== 1/3: Block (b) EO/TS1/BIRAD/TS2/AA (DZ & DZP) Guard Scan ===", flush=True)
    run_block_b_scan(payload, stage3b, stage3c)

    print("=== 2/3: Block (e) Butadiene & Benzene (DZ) Guard Scan ===", flush=True)
    run_block_e_scan(payload, stage3b, stage3c)

    print("=== 3/3: Block (d) NO_mol_tilted_S3 (SZ) Guard Scan ===", flush=True)
    run_slab_scan(payload, stage3b, stage3c)

    payload["summary"] = _compute_summaries(payload)
    payload["scan_session_wall_time_s"] = float(time.perf_counter() - t0)
    _save_payload(payload)
    print(f"Wrote {DEFAULT_OUTPUT} in {payload['scan_session_wall_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
