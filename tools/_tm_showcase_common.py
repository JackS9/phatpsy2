"""Shared helpers for Transition-Metal (TM) showcase dataset generators (Stages C–D).

Supports ``tools/generate_bulk_ni_showcase.py``, ``tools/generate_ni100_slab_showcase.py``,
and future Stage D ``CO/Ni(100)`` generators with:
- Single-thread BLAS pinning (``THREADS=1``) for deterministic cross-backend numerics.
- Uniform and mixed active/spectator basis configuration (``SZ``, ``SZP``, ``DZP_mixed``).
- R5-compliant :class:`phatpsy.showcase_dataset.ConvergenceRecord` extraction (guard-stopped
  or max-iter-stopped OO rungs always carry ``converged=False``, explicit ``stop_reason``,
  and numeric ``grad_norm``).
- Contract C1 enforcement (MC-PDFT and pair-domain PT2 are mutually exclusive, never summed).
- PR #84 :func:`phatpsy.energy_decomposition.decompose_corrected_vb_energy` wrapper with
  exact sum-rule verification (``<= 1e-8 Ha``) and active-vs-spectator ``E_ot`` partition.
- Approved TM compromise register (``TM-C1`` through ``TM-C7``) and Stage B benchmark loader.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Pin BLAS/OMP to 1 thread per process for deterministic cross-backend numerics.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_var] = "1"

from phatpsy.energy_decomposition import decompose_corrected_vb_energy
from phatpsy.presets import compute_canonical_deck_hash
from phatpsy.schema import AtomConfig, CalculationDeck, ControlConfig
from phatpsy.showcase_dataset import ConvergenceRecord, GUARD_STOP_REASONS
from phatpsy.vb_driver import (
    build_surface_plaquette_vb_specs,
    recommended_plaquette_net_spin,
    run_localized_vb,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_PATH = REPO_ROOT / "data" / "validation_baselines" / "experimental_benchmarks.json"

HARTREE_TO_EV: float = 27.211386245988
HARTREE_TO_KCAL: float = 627.5094740631
HARTREE_TO_MHA: float = 1000.0
BOHR_TO_ANGSTROM: float = 0.529177210903

# Standard FCC Ni geometry parameters matching canonical Stage B decks & NO/Ni(100) flagship
FCC_NI_R_NN_BOHR: float = 4.710
FCC_NI_A0_BOHR: float = FCC_NI_R_NN_BOHR * math.sqrt(2.0)  # 6.660946 Bohr
FCC_NI_D12_BOHR: float = FCC_NI_R_NN_BOHR / math.sqrt(2.0)  # 3.330473 Bohr

TM_SHOWCASE_TOLERANCES: Dict[str, float] = {
    "energy_ha": 1.0e-5,
    "binding_energy_ev": 1.0e-3,
    "virial_ratio": 1.0e-4,
    "spin_gap_mha": 0.05,
    "localization_price_mha": 0.05,
    "eda_sum_rule_ha": 1.0e-8,
    "tail_weight": 1.0e-3,
    "lattice_constant_bohr": 1.0e-3,
    "relaxation_percent": 0.1,
}


def git_short_sha() -> str:
    """Return short HEAD git SHA (falls back to reading .git/HEAD if git CLI is unavailable)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    try:
        dotgit = REPO_ROOT / ".git"
        gitdir = dotgit
        if dotgit.is_file():
            raw = dotgit.read_text(encoding="utf-8").strip()
            if raw.startswith("gitdir:"):
                gitdir = Path(raw.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (REPO_ROOT / gitdir).resolve()
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            for base in (gitdir, gitdir.parent.parent):
                ref_path = base / ref
                if ref_path.is_file():
                    return ref_path.read_text(encoding="utf-8").strip()[:7]
        elif len(head) >= 7:
            return head[:7]
    except Exception:
        pass
    return "unknown"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_stage_b_benchmark(system_key: str) -> Dict[str, Any]:
    """Load Stage B burned-down experimental benchmark entry from ``experimental_benchmarks.json``."""
    raw = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
    sys_entry = raw["systems"][system_key]
    values = {k: v for k, v in sys_entry.items() if k != "observables"}
    return {
        "source_file": "data/validation_baselines/experimental_benchmarks.json",
        "schema_version": raw.get("schema_version", "2.0"),
        "system_key": system_key,
        "values": values,
        "observables": copy.deepcopy(sys_entry.get("observables", {})),
    }


def apply_basis_label(deck: CalculationDeck, basis_label: str) -> CalculationDeck:
    """Configure uniform (``SZ``, ``SZP``, ``DZ``, ``DZP``) or mixed (``SZP_mixed``, ``DZP_mixed``) basis.

    ``SZP_mixed`` / ``DZP_mixed`` place ``SZP`` / ``DZP`` on active atoms and ``SZ`` on frozen
    spectator atoms, holding spectators fixed across ``SZ -> SZP_mixed -> DZP_mixed`` (one
    variable per rung) while keeping total AO counts locally tractable (Ruling 5 Option A / TM-C1).
    """
    d = copy.deepcopy(deck)
    lbl = str(basis_label).strip()
    if lbl == "SZP_mixed":
        d.control.default_basis = "SZ"
        for a in d.geometry:
            a.basis = "SZP" if a.is_active else "SZ"
    elif lbl == "DZP_mixed":
        d.control.default_basis = "SZ"
        for a in d.geometry:
            a.basis = "DZP" if a.is_active else "SZ"
    else:
        d.control.default_basis = lbl
        for a in d.geometry:
            a.basis = None
    return d


def active_and_spectator_basis(basis_label: str) -> Tuple[str, str]:
    """Return ``(active_basis, spectator_basis)`` for a TM basis label."""
    if basis_label == "SZP_mixed":
        return "SZP", "SZ"
    if basis_label == "DZP_mixed":
        return "DZP", "SZ"
    return basis_label, basis_label


def configure_tm_deck(
    base_deck: CalculationDeck,
    *,
    basis_label: str,
    correlation: str = "none",
    mask_hops: int = 0,
    domain_mode: Optional[str] = None,
    vb_orbital_specs: Optional[List[Dict[str, Any]]] = None,
    net_spin: Optional[int] = None,
    charge: Optional[int] = None,
    sto_ng_primitives: int = 6,
    mc_pdft_opt_max_iter: int = 25,
    pt2_opt_max_iter: int = 20,
    convergence: float = 1.0e-8,
    max_cycles: int = 400,
) -> CalculationDeck:
    """Return a configured copy of ``base_deck`` enforcing Contract C1 and Option A rulings."""
    d = apply_basis_label(base_deck, basis_label)
    c = d.control
    c.method = "masked_vb"
    c.core_embedding = "exact_backprojected"
    c.environment_embedding = "exact_backprojected"
    c.integral_backend = "sto_ng"
    c.sto_ng_primitives = int(sto_ng_primitives)
    c.spin_unrestricted = False
    c.max_cycles = max(int(getattr(c, "max_cycles", max_cycles) or max_cycles), int(max_cycles))
    c.convergence = float(convergence)

    if domain_mode is not None:
        c.domain_mode = domain_mode
    if vb_orbital_specs is not None:
        c.vb_orbital_specs = copy.deepcopy(vb_orbital_specs)
    if net_spin is not None:
        d.net_spin = int(net_spin)
    if charge is not None:
        # CalculationDeck stores formal charge per AtomConfig; place net charge on first active atom.
        active_atoms = [a for a in d.geometry if a.is_active]
        if active_atoms:
            active_atoms[0].charge = float(charge)

    # Clear both correlation channels before setting the selected one (Contract C1).
    c.mc_pdft_functional = None
    c.mc_pdft_optimize_orbitals = False
    c.pt2_method = None
    c.pt2_orbital_feedback = False
    c.mask_hops = int(mask_hops)

    corr = str(correlation).strip().lower()
    if corr == "none":
        pass
    elif corr == "mc_pdft":
        c.mc_pdft_functional = "ftpbe"
        c.mc_pdft_grid_level = 4
        c.mc_pdft_optimize_orbitals = False
    elif corr == "oo_mc_pdft":
        c.mc_pdft_functional = "ftpbe"
        c.mc_pdft_grid_level = 4
        c.mc_pdft_optimize_orbitals = True
        c.mc_pdft_opt_max_iter = int(mc_pdft_opt_max_iter)
    elif corr == "pt2":
        c.pt2_method = "pair_domain_pt2"
        c.pt2_domain_tier = "tier_1"
        c.pt2_orbital_feedback = False
    elif corr == "oo_pt2":
        if int(mask_hops) != 0:
            raise ValueError("Combination contract: mask_hops=1 with OO-PT2 is forbidden.")
        c.pt2_method = "pair_domain_pt2"
        c.pt2_domain_tier = "tier_1"
        c.pt2_orbital_feedback = True
        c.pt2_max_ref_rise_ha = 0.05
        c.pt2_opt_max_iter = int(pt2_opt_max_iter)
    else:
        raise ValueError(f"Unsupported correlation mode: {correlation!r}")

    return d


def extract_energy_and_conv(
    res: Mapping[str, Any],
    correlation: str,
) -> Tuple[float, ConvergenceRecord, Dict[str, Any]]:
    """Extract target energy, R5-compliant ConvergenceRecord, and OO drift metrics."""
    corr = str(correlation).strip().lower()
    drift: Dict[str, Any] = {}

    if corr == "oo_mc_pdft":
        mc_raw = res["mc_pdft"]
        mc = mc_raw if "energy_ha" in mc_raw else mc_raw["s1"]
        oo = mc["orbital_optimization"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_final_norm_l2", oo.get("grad_final_norm_inf", oo.get("grad_norm_l2")))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if sr.strip().lower() in GUARD_STOP_REASONS:
            conv_flag = False
        if not conv_flag and sr.strip().lower() == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters), drift

    if corr == "mc_pdft":
        mc_raw = res["mc_pdft"]
        mc = mc_raw if "energy_ha" in mc_raw else mc_raw["s1"]
        energy = float(mc["energy_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        if sr.strip().lower() in GUARD_STOP_REASONS:
            conv_flag = False
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters), drift

    if corr == "oo_pt2":
        pt2 = res["pair_domain_pt2"]
        oo = pt2["orbital_feedback"]
        energy = float(oo["e_tot_ha"])
        conv_flag = bool(oo.get("converged", False))
        sr = str(oo.get("stop_reason") or ("converged" if conv_flag else "not_converged"))
        gn = oo.get("grad_norm_l2", oo.get("grad_norm_inf"))
        gn_val = float(gn) if gn is not None else 0.0
        iters = int(oo.get("n_iter", 0))
        if sr.strip().lower() in GUARD_STOP_REASONS:
            conv_flag = False
        if not conv_flag and sr.strip().lower() == "converged":
            sr = "not_converged"
        dm = oo.get("drift_metrics") or {}
        if "max_orb_rotation_rad" in dm:
            drift["max_orb_rotation_rad"] = round(float(dm["max_orb_rotation_rad"]), 6)
        if "mask_leakage" in dm:
            drift["mask_leakage"] = round(float(dm["mask_leakage"]), 8)
        return energy, ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters), drift

    if corr == "pt2":
        pt2 = res["pair_domain_pt2"]
        energy = float(pt2["e_tot_ha"])
        conv_flag = bool(res.get("converged", False))
        sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
        if sr.strip().lower() in GUARD_STOP_REASONS:
            conv_flag = False
        gn = res.get("optimization_grad_norm")
        gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
        iters = int(res.get("cycles", 0))
        return energy, ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters), drift

    energy = float(res["total_energy"])
    conv_flag = bool(res.get("converged", False))
    sr = "converged" if conv_flag else str(res.get("stop_reason") or "not_converged")
    if sr.strip().lower() in GUARD_STOP_REASONS:
        conv_flag = False
    gn = res.get("optimization_grad_norm")
    gn_val = float(gn) if gn is not None else (0.0 if conv_flag else 1.0)
    iters = int(res.get("cycles", 0))
    return energy, ConvergenceRecord(conv_flag, sr, round(gn_val, 8), iters), drift


def compute_cas_determinants(deck: CalculationDeck) -> int:
    """Compute exact CAS determinant count from active orbital count and ``net_spin``."""
    specs = getattr(deck.control, "vb_orbital_specs", None) or []
    n_act_orb = sum(1 for s in specs if s.get("role") == "active")
    if n_act_orb <= 0:
        return 1
    # Each active Ni contributes 2 active electrons in 2 active orbitals (adjusted by net charge)
    n_act_elec = n_act_orb - int(getattr(deck, "charge", 0) or 0)
    two_s = abs(int(getattr(deck, "net_spin", 0) or 0))
    n_alpha = (n_act_elec + two_s) // 2
    n_beta = (n_act_elec - two_s) // 2
    if n_alpha < 0 or n_beta < 0 or n_alpha > n_act_orb or n_beta > n_act_orb:
        return 1
    return int(math.comb(n_act_orb, n_alpha) * math.comb(n_act_orb, n_beta))


def extract_interpretability(
    res: Mapping[str, Any],
    deck: CalculationDeck,
    *,
    drift: Optional[Mapping[str, Any]] = None,
    spin_ordering: str = "fm",
) -> Dict[str, Any]:
    """Extract standardized localized-VB interpretability metrics from ``run_localized_vb`` output."""
    n_active_ni = sum(1 for a in deck.geometry if a.is_active and a.element.strip().capitalize() == "Ni")
    interp: Dict[str, Any] = {
        "spin_ordering": spin_ordering,
        "n_active_ni": n_active_ni,
        "n_spectator_ni": sum(1 for a in deck.geometry if not a.is_active and a.element.strip().capitalize() == "Ni"),
        "net_spin_2s": int(deck.net_spin),
        "local_moment_mu_b_per_active_ni": round(float(deck.net_spin) / max(n_active_ni, 1), 4),
        "itinerant_moment_caveat": (
            "Localized integer-spin 3d^8 4s^2 VB fixes 2.0 mu_B/Ni in FM (net 0 in AFM), "
            "whereas bulk FCC Ni is an itinerant ferromagnet (0.616 +/- 0.002 mu_B/atom; TM-C6)."
        ),
        "mask_hops": int(res.get("mask_hops", getattr(deck.control, "mask_hops", 0) or 0)),
    }

    if res.get("own_atom_character") is not None:
        oac = res["own_atom_character"]
        if isinstance(oac, Mapping):
            arr = []
            for vals in oac.values():
                if isinstance(vals, (list, tuple, np.ndarray)):
                    arr.extend(float(x) for x in vals)
                elif isinstance(vals, (int, float)):
                    arr.append(float(vals))
            if arr:
                interp["own_atom_character_mean"] = round(float(np.mean(arr)), 6)
                interp["own_atom_character_min"] = round(float(np.min(arr)), 6)
        elif isinstance(oac, (list, tuple, np.ndarray)):
            arr = [float(x) for x in oac]
            interp["own_atom_character_mean"] = round(float(np.mean(arr)), 6) if arr else None
            interp["own_atom_character_min"] = round(float(np.min(arr)), 6) if arr else None
        elif isinstance(oac, (int, float)):
            interp["own_atom_character_mean"] = round(float(oac), 6)

    if res.get("active_natural_occupations") is not None:
        interp["active_natural_occupations"] = [round(float(x), 5) for x in res["active_natural_occupations"]]

    vb_as = res.get("vb_active_space")
    n_det_val = None
    if isinstance(vb_as, Mapping) and vb_as.get("n_determinants") is not None:
        n_det_val = int(vb_as["n_determinants"])
    elif res.get("n_determinants") is not None:
        n_det_val = int(res["n_determinants"])
    else:
        n_det_val = compute_cas_determinants(deck)
    interp["n_determinants"] = n_det_val

    tw = res.get("tail_weights")
    if isinstance(tw, Mapping):
        mean_val = tw.get("mean_tail_weight_valence")
        max_val = tw.get("max_tail_weight_valence")
        interp["tail_weights"] = {
            "mean_tail_weight_valence": round(float(mean_val), 6) if mean_val is not None else None,
            "max_tail_weight_valence": round(float(max_val), 6) if max_val is not None else None,
            "mean_tail_weight_active": (
                round(float(tw["mean_tail_weight_active"]), 6)
                if tw.get("mean_tail_weight_active") is not None
                else None
            ),
            "max_tail_weight_active": (
                round(float(tw["max_tail_weight_active"]), 6)
                if tw.get("max_tail_weight_active") is not None
                else None
            ),
            "exceeds_015_budget": bool(mean_val is not None and float(mean_val) > 0.15),
        }

    if drift:
        interp["oo_drift"] = dict(drift)

    return interp


def extract_eda_compact(
    res: Mapping[str, Any],
    deck: CalculationDeck,
    *,
    system_name: str,
) -> Dict[str, Any]:
    """Run PR #84 ``decompose_corrected_vb_energy`` and return a compact JSON-serializable summary."""
    atom_ids = [str(a.id) for a in deck.geometry]
    n_act = sum(1 for a in deck.geometry if a.is_active)
    eda = decompose_corrected_vb_energy(
        dict(res),
        atom_ids=atom_ids,
        n_active_atoms=n_act,
        system_name=system_name,
    )
    sr = eda["sum_rule"]
    if float(sr["residual_ha"]) > 1.0e-8:
        raise ValueError(
            f"EDA sum-rule violation on {system_name}: residual={sr['residual_ha']:.3e} Ha > 1e-8 Ha"
        )
    out: Dict[str, Any] = {
        "method": eda.get("method"),
        "total_ha": round(float(sr["total_ha"]), 8),
        "reconstructed_ha": round(float(sr["reconstructed_ha"]), 8),
        "sum_rule_residual_ha": float(sr["residual_ha"]),
        "sum_rule_passed": bool(sr.get("passed", True)),
        "rows": [
            {
                "key": r["key"],
                "label_ascii": r["label_ascii"],
                "value_ha": round(float(r["value"]), 8),
            }
            for r in eda.get("rows", [])
        ],
    }
    e_ot_by_atom = eda.get("e_ot_by_atom_ha")
    if isinstance(e_ot_by_atom, Mapping) and e_ot_by_atom:
        act_ids = {str(a.id) for a in deck.geometry if a.is_active}
        e_ot_act = sum(float(v) for k, v in e_ot_by_atom.items() if k in act_ids)
        e_ot_spec = sum(float(v) for k, v in e_ot_by_atom.items() if k not in act_ids)
        out["e_ot_active_ha"] = round(e_ot_act, 8)
        out["e_ot_spectator_ha"] = round(e_ot_spec, 8)
        out["e_ot_by_atom_ha"] = {str(k): round(float(v), 8) for k, v in e_ot_by_atom.items()}
    pair_e = eda.get("pair_energies_ha")
    if isinstance(pair_e, Mapping) and pair_e:
        out["pair_energies_mha"] = {str(k): round(float(v) * 1000.0, 5) for k, v in pair_e.items()}
    return out


def compute_isolated_ni_reference(
    basis: str,
    correlation: str,
    cache: Dict[str, Dict[str, Any]],
    *,
    sto_ng_primitives: int = 6,
) -> Dict[str, Any]:
    """Compute ground-state isolated Ni(3d^8 4s^2 ^3F) reference via separated Ni2 (R = 25 Bohr) / 2.

    Using separated Ni2 (R = 25.0 Bohr, FM) guarantees the exact ground-state 3d^8 4s^2 ^3F
    atomic asymptote across SZ, SZP, and DZP without single-atom 4p seed traps.
    """
    corr_key = str(correlation).strip().lower()
    key = f"Ni_iso|{basis}|{corr_key}|sto{sto_ng_primitives}g"
    if key in cache:
        return cache[key]

    base = make_ni2_deck(r_nn_bohr=25.0, spin_ordering="fm")
    dk = configure_tm_deck(
        base,
        basis_label=basis,
        correlation=corr_key,
        mask_hops=0,
        sto_ng_primitives=sto_ng_primitives,
    )
    t0 = time.perf_counter()
    res = run_localized_vb(dk, quiet=True)
    wt = round(time.perf_counter() - t0, 3)
    e_ha, conv, _ = extract_energy_and_conv(res, corr_key)
    rec = {
        "basis": basis,
        "correlation": corr_key,
        "sto_ng_primitives": int(sto_ng_primitives),
        "asymptote_method": "separated_Ni2_R25_bohr_over_2",
        "energy_ha": round(0.5 * e_ha, 8),
        "e_vb_ha": round(0.5 * float(res["total_energy"]), 8),
        "virial_ratio": round(float(res["virial_ratio"]), 6) if res.get("virial_ratio") is not None else None,
        "convergence": conv.to_dict(),
        "wall_time_s": wt,
    }
    cache[key] = rec
    return rec


def make_ni2_deck(
    *,
    r_nn_bohr: float = FCC_NI_R_NN_BOHR,
    spin_ordering: str = "fm",
    domain_mode: str = "custom",
) -> CalculationDeck:
    """Build a clean Ni2 dimer deck at FCC nearest-neighbor distance."""
    half = 0.5 * float(r_nn_bohr)
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[half, 0.0, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni2", element="Ni", xyz=[-half, 0.0, 0.0], active=True, fixed=True),
    ]
    specs = build_surface_plaquette_vb_specs(atoms, spin_ordering=spin_ordering)
    if domain_mode == "bond_local":
        # Allow active frontier orbitals to span the Ni1-Ni2 bond while keeping 4 inactive pairs atomic
        specs = [
            {"role": s["role"], "atoms": ["Ni1", "Ni2"] if s["role"] == "active" else list(s["atoms"])}
            for s in specs
        ]
    elif domain_mode == "delocalized":
        specs = [{"role": s["role"], "atoms": ["Ni1", "Ni2"]} for s in specs]

    return CalculationDeck(
        title=f"Ni2 Dimer ({spin_ordering.upper()}, {domain_mode}, R={r_nn_bohr:.3f} Bohr)",
        net_spin=recommended_plaquette_net_spin(atoms, spin_ordering=spin_ordering),
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=specs,
        ),
        geometry=atoms,
    )


def make_ni5_1978_deck(*, spin_ordering: str = "fm") -> CalculationDeck:
    """Build the 1978 5-atom Ni(100) pyramid (4 surface + 1 subsurface, all active)."""
    h = 0.5 * FCC_NI_R_NN_BOHR
    z_sub = -FCC_NI_D12_BOHR
    atoms = [
        AtomConfig(id="Ni1", element="Ni", xyz=[h, h, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni2", element="Ni", xyz=[-h, h, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni3", element="Ni", xyz=[-h, -h, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni4", element="Ni", xyz=[h, -h, 0.0], active=True, fixed=True),
        AtomConfig(id="Ni5", element="Ni", xyz=[0.0, 0.0, z_sub], active=True, fixed=True),
    ]
    specs = build_surface_plaquette_vb_specs(atoms, spin_ordering=spin_ordering)
    return CalculationDeck(
        title=f"Ni5(100) 1978 Pyramid ({spin_ordering.upper()})",
        net_spin=recommended_plaquette_net_spin(atoms, spin_ordering=spin_ordering),
        control=ControlConfig(
            method="masked_vb",
            domain_mode="custom",
            core_embedding="exact_backprojected",
            environment_embedding="exact_backprojected",
            integral_backend="sto_ng",
            spin_unrestricted=False,
            vb_orbital_specs=specs,
        ),
        geometry=atoms,
    )


def fit_parabola_minimum(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    """Fit a quadratic polynomial to ``(xs, ys)`` and return minimum + curvature diagnostics."""
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    coeffs = np.polyfit(x_arr, y_arr, 2)
    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    if a > 0.0:
        x_min = -b / (2.0 * a)
        y_min = a * x_min * x_min + b * x_min + c
        in_bracket = bool(float(np.min(x_arr)) <= x_min <= float(np.max(x_arr)))
    else:
        idx = int(np.argmin(y_arr))
        x_min = float(x_arr[idx])
        y_min = float(y_arr[idx])
        in_bracket = False
    return {
        "x_min": round(float(x_min), 6),
        "y_min_ha": round(float(y_min), 8),
        "curvature_a": round(a, 6),
        "convex": bool(a > 0.0),
        "minimum_in_bracket": in_bracket,
    }


def approved_tm_compromise_register(system: str) -> List[Dict[str, Any]]:
    """Return the approved TM-C1 through TM-C7 compromise register metadata (Option A rulings)."""
    return [
        {
            "id": "TM-C1",
            "status": "approved",
            "system": system,
            "compromise": (
                "Basis truncation: local ladders run SZ -> SZP -> DZP_mixed (DZP on active Ni, "
                "SZ on frozen spectator Ni); full DZ (390 AOs memmap) and full DZP (429 AOs) "
                "are gated on GCP or overnight Track B memmap runs."
            ),
            "expected_error_direction": (
                "SZ lacks Ni 4p polarization; DZP_mixed restores active 4p/3d flexibility while "
                "retaining minimal SZ spectator tails."
            ),
            "bound_in_dataset": "SZ -> SZP -> DZP_mixed basis ladder recorded directly in rungs.",
        },
        {
            "id": "TM-C2",
            "status": "approved",
            "system": system,
            "compromise": (
                "Finite embedded cluster (open boundary conditions, exact_backprojected) rather "
                "than periodic PBC bulk/slab with k-point sampling or Ewald summation. Additive "
                "spectator-atom equivalence super-cycle rungs (equivalent_to, non-variational "
                "outer fixed-point iteration) and clean-slab-seeded CO/Ni(100) frozen-spectator "
                "rungs eliminate the frozen atomic ROHF (3d^10 vs 3d^8 4s^2) electronic spectator "
                "mismatch and price DeltaE_super directly, while open BCs remain."
            ),
            "expected_error_direction": (
                "Omits metallic band dispersion and long-range screening; finite-cluster binding "
                "energy < periodic E_coh (N^(-1/3) deficit) and cluster IP differs from periodic "
                "work function Phi_(100) by the classical image-charge offset."
            ),
            "bound_in_dataset": (
                "Empirical size series Ni1 -> Ni2 -> Ni5 -> embedded 13-atom cluster; additive "
                "super-cycle / clean-slab-seeded rungs pricing DeltaE_super vs frozen baseline."
            ),
        },
        {
            "id": "TM-C3",
            "status": "approved",
            "system": system,
            "compromise": (
                "Active-space truncation: 2 active frontier orbitals + 4 localized inactive "
                "valence orbitals per active Ni (3d^8 4s^2), with [Ar] cores frozen via exact_backprojected."
            ),
            "expected_error_direction": (
                "Omits intra-atomic 3d-3d double-shell correlation and 3s/3p core-valence correlation "
                "in bare VB (partially recovered by MC-PDFT / PT2)."
            ),
            "bound_in_dataset": "Bare VB vs MC-PDFT (ftPBE) vs mutually exclusive PT2 cross-check.",
        },
        {
            "id": "TM-C4",
            "status": "approved",
            "system": system,
            "compromise": (
                "Correlation level and R5 guard-labeled OO: unrelaxed MC-PDFT (ftPBE, grid 4) "
                "alongside OO-MC-PDFT (strict & 1-hop) and mutually exclusive strict PT2/OO-PT2 "
                "(g=0.05; Contract C1 never summed)."
            ),
            "expected_error_direction": (
                "Guard-stopped OO energies are non-stationary upper bounds to unconstrained OO; "
                "every guard-stopped rung records converged=False, stop_reason, and numeric grad_norm."
            ),
            "bound_in_dataset": "Side-by-side bare VB, MC-PDFT, OO-MC-PDFT, and PT2/OO-PT2 rungs.",
        },
        {
            "id": "TM-C5",
            "status": "approved",
            "system": system,
            "compromise": (
                "Frozen FCC bulk substrate coordinates (R_NN = 4.710 Bohr, a_0 = 6.661 Bohr) "
                "on primary ladder rungs, bounded by 1D isotropic lattice scan (Bulk Ni) and "
                "1D top-layer z-relaxation scan (Ni(100))."
            ),
            "expected_error_direction": (
                "Freezing spectators omits full multi-layer elastic relaxation."
            ),
            "bound_in_dataset": "1D lattice scan (Bulk Ni) and 1D top-layer z-scan (Ni(100)) in provenance.",
        },
        {
            "id": "TM-C6",
            "status": "approved",
            "system": system,
            "compromise": (
                "Localized integer-spin FM 3d^8 4s^2 model (2.0 mu_B/active Ni) vs itinerant bulk "
                "FCC Ni ferromagnet (0.616 +/- 0.002 mu_B/atom) and AFM singlet (net_spin=0)."
            ),
            "expected_error_direction": (
                "Overestimates local magnetic moment by ~3.2x; high-spin exchange stabilization "
                "biases Ni-Ni bonding."
            ),
            "bound_in_dataset": "Explicit FM vs AFM spin-coupling rungs on Ni2 (CAS(4,4)) and Ni4/Ni9 (CAS(8,8)).",
        },
        {
            "id": "TM-C7",
            "status": "approved",
            "system": system,
            "compromise": (
                "STO-6G Gaussian expansion for multicenter integrals and non-relativistic Hamiltonian "
                "(no scalar relativistic ZORA/DKH or spin-orbit coupling)."
            ),
            "expected_error_direction": (
                "Omitting scalar relativity slightly expands Ni 4s and contracts 3d (~0.1-0.2 eV "
                "on 3d-4s promotion); STO-6G total energy shift largely cancels in energy differences."
            ),
            "bound_in_dataset": "STO-6G vs STO-8G check on Ni2 (SZP) recorded in provenance.",
        },
    ]


def load_cache(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def detect_blas_backend() -> str:
    """Best-effort detection of the active NumPy BLAS backend string."""
    try:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            np.show_config()
        cfg = buf.getvalue()
        low = cfg.lower()
        if "accelerate" in low or "veclib" in low:
            return "Accelerate"
        if "openblas" in low:
            return "OpenBLAS"
        if "mkl" in low:
            return "MKL"
        if "blis" in low:
            return "BLIS"
    except Exception:
        pass
    return "Accelerate" if sys.platform == "darwin" else "OpenBLAS"


def current_peak_rss_mb() -> float:
    """Return process peak RSS in MiB (bytes on macOS, KiB on Linux)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 * 1024.0), 2)
    return round(float(ru) / 1024.0, 2)


def build_where_ran_block(
    wall_time_s: float,
    *,
    peak_rss_mb: Optional[float] = None,
    venue: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a ``provenance.where_ran`` dict conforming to ``_validate_where_ran_block``."""
    os_tag = "macos" if sys.platform == "darwin" else sys.platform
    return {
        "venue": venue or f"local_{os_tag}_single_thread",
        "platform": platform.platform(),
        "arch": platform.machine() or "unknown",
        "blas_backend": detect_blas_backend(),
        "build_commit": git_short_sha(),
        "threads_env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "1"),
        },
        "peak_rss_mb": current_peak_rss_mb() if peak_rss_mb is None else round(float(peak_rss_mb), 2),
        "wall_time_s": round(max(0.0, float(wall_time_s)), 3),
    }


def extract_super_cycle_block(res: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract a JSON-safe ``spectator_super_cycle`` provenance block from ``run_localized_vb`` output."""
    sc = res.get("spectator_super_cycle")
    if not isinstance(sc, Mapping):
        return {}
    hist: List[Dict[str, Any]] = []
    for row in sc.get("history", []):
        if not isinstance(row, Mapping):
            continue
        hist.append(
            {
                "cycle": int(row.get("cycle", 0)),
                "energy_ha": round(float(row["energy_ha"]), 8) if row.get("energy_ha") is not None else None,
                "delta_e_ha": round(float(row["delta_e_ha"]), 10) if row.get("delta_e_ha") is not None else None,
                "delta_d_spec": round(float(row["delta_d_spec"]), 8) if row.get("delta_d_spec") is not None else None,
                "delta_p_b": round(float(row["delta_p_b"]), 8) if row.get("delta_p_b") is not None else None,
                "alpha": round(float(row["alpha"]), 4) if row.get("alpha") is not None else None,
                "diis": bool(row.get("diis", False)),
                "inner_converged": bool(row.get("inner_converged", True)),
            }
        )
    return {
        "mode": str(sc.get("mode", "")),
        "variational_status": str(sc.get("variational_status", "")),
        "spin_resolved_spectators": bool(sc.get("spin_resolved_spectators", False)),
        "basis_projection_used": bool(sc.get("basis_projection_used", False)),
        "min_projection_overlap": round(float(sc.get("min_projection_overlap", 1.0)), 10),
        "converged": bool(sc.get("converged", False)),
        "stop_reason": str(sc.get("stop_reason", "")),
        "outer_cycles": int(sc.get("outer_cycles", 0)),
        "final_delta_e_ha": round(float(sc["final_delta_e_ha"]), 10) if sc.get("final_delta_e_ha") is not None else None,
        "final_delta_d_spec": round(float(sc["final_delta_d_spec"]), 8) if sc.get("final_delta_d_spec") is not None else None,
        "final_delta_p_b": round(float(sc["final_delta_p_b"]), 8) if sc.get("final_delta_p_b") is not None else None,
        "polarization_warnings": [str(w) for w in sc.get("polarization_warnings", [])],
        "history": hist,
    }


def extract_active_atom_env_from_result(
    res: Mapping[str, Any],
    deck: CalculationDeck,
    atom_id: str,
    *,
    basis_name: str = "SZ",
) -> Any:
    """Extract a spin-resolved ``FrozenEnvironmentAtom`` for active ``atom_id`` from ``res``."""
    from phatpsy.localized_vb import atom_basis
    from phatpsy.schema import ATOMIC_NUMBERS
    from phatpsy.super_cycle import _metric_sqrt_inv_sqrt, frozen_env_from_spin_densities

    active_atoms = [a for a in deck.geometry if a.is_active]
    act_idx = next((i for i, a in enumerate(active_atoms) if a.id == atom_id), None)
    if act_idx is None:
        raise ValueError(f"Active atom {atom_id!r} not found in deck geometry.")

    act_bases = [
        atom_basis(tuple(float(v) for v in a.xyz), a.element, a.basis or basis_name)
        for a in active_atoms
    ]
    off_a = sum(len(act_bases[j]) for j in range(act_idx))
    basis_a = act_bases[act_idx]
    n_ao_a = len(basis_a)
    sl_a = slice(off_a, off_a + n_ao_a)

    dm_spin = np.asarray(res["rdm1_ao_spin"], dtype=float)
    D_a_full = 0.5 * (dm_spin[0] + dm_spin[0].T)
    D_b_full = 0.5 * (dm_spin[1] + dm_spin[1].T)
    S_act = np.asarray(res["ao_overlap"], dtype=float)
    S_act = 0.5 * (S_act + S_act.T)
    S_1c = 0.5 * (S_act[sl_a, sl_a] + S_act[sl_a, sl_a].T)

    if len(active_atoms) == 1:
        D_a_1c, D_b_1c = D_a_full, D_b_full
    else:
        S_act_half, _ = _metric_sqrt_inv_sqrt(S_act)
        _, S_1c_mhalf = _metric_sqrt_inv_sqrt(S_1c)
        M_a = (S_act_half @ D_a_full @ S_act_half)[sl_a, sl_a]
        M_b = (S_act_half @ D_b_full @ S_act_half)[sl_a, sl_a]
        D_a_1c = S_1c_mhalf @ (0.5 * (M_a + M_a.T)) @ S_1c_mhalf
        D_b_1c = S_1c_mhalf @ (0.5 * (M_b + M_b.T)) @ S_1c_mhalf

    atom = active_atoms[act_idx]
    z_nuc = float(ATOMIC_NUMBERS[str(atom.element).strip().capitalize()])
    env = frozen_env_from_spin_densities(
        z_nuc,
        tuple(float(v) for v in atom.xyz),
        basis_a,
        D_a_1c,
        D_b_1c,
        S_1c=S_1c,
    )
    # Match phatpsy.super_cycle.extract_active_atom_frozen_env: when res["rdm1_ao_spin"]
    # mixes S_exact-normalized C_core_active with S_6g-normalized valence density, a pure
    # single-determinant atom can show ~1e-4 core-metric deficit (0.99986 vs 1.0). Snap
    # only those near-unity core/valence eigenvalues back to exact integer 1.0.
    C_a, w_a, C_b, w_b = env.spin_channels()
    w_a_new = w_a.copy()
    w_b_new = w_b.copy()
    for w_arr in (w_a_new, w_b_new):
        maj = w_arr >= 0.5
        if np.any(maj) and np.all(w_arr[maj] >= 0.999):
            tr_maj = float(np.sum(w_arr[maj]))
            if abs(tr_maj - round(tr_maj)) < 2.0e-3 and int(round(tr_maj)) == int(np.sum(maj)):
                w_arr[maj] = 1.0
    env.occ_weights_alpha = w_a_new
    env.occ_weights_beta = w_b_new
    return env


def save_embedded_atom_state_json(
    env: Any,
    path: Path,
    *,
    element: str,
    atomic_number: int,
    basis_name: str,
    metadata: Optional[Mapping[str, Any]] = None,
    occ_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Serialize a spin-resolved ``FrozenEnvironmentAtom`` to an ``EmbeddedAtomState`` JSON file.

    Verifies round-trip loading through ``FrozenEnvironmentAtom.from_embedded_state`` so
    exported states are guaranteed compatible with ``_frozen_env_from_atom``.
    """
    from scipy.optimize import linear_sum_assignment
    from phatpsy.embedding import FrozenEnvironmentAtom, one_center_ao_matrices

    C_a, w_a, C_b, w_b = env.spin_channels()
    S_ee, _, _, _ = one_center_ao_matrices(list(env.basis), float(atomic_number))
    S_ee = 0.5 * (S_ee + S_ee.T)

    n_a_raw = int(C_a.shape[1])
    n_b_raw = int(C_b.shape[1])
    keep_a: List[int] = []
    keep_b: List[int] = []
    dropped_a = 0.0
    dropped_b = 0.0
    for k in range(n_a_raw):
        wk = float(w_a[k])
        if wk >= occ_threshold:
            keep_a.append(k)
        elif wk <= 1.0e-2:
            dropped_a += wk
        else:
            raise ValueError(
                f"Alpha orbital {k} has significant fractional occupation {wk:.6f} in (0.01, {occ_threshold}); "
                "cannot serialize losslessly for default from_embedded_state."
            )
    for k in range(n_b_raw):
        wk = float(w_b[k])
        if wk >= occ_threshold:
            keep_b.append(k)
        elif wk <= 1.0e-2:
            dropped_b += wk
        else:
            raise ValueError(
                f"Beta orbital {k} has significant fractional occupation {wk:.6f} in (0.01, {occ_threshold}); "
                "cannot serialize losslessly for default from_embedded_state."
            )
    C_a = C_a[:, keep_a]
    w_a = w_a[keep_a]
    C_b = C_b[:, keep_b]
    w_b = w_b[keep_b]
    n_a = len(keep_a)
    n_b = len(keep_b)

    # Build 1-based unique (n, l, zeta) basis_functions list matching from_embedded_state_dict
    bfs: List[Dict[str, Any]] = []
    ao_to_isto_ml: List[Tuple[int, int]] = []
    for f in env.basis:
        found = None
        for idx, bf in enumerate(bfs, start=1):
            if bf["n"] == int(f.n) and bf["l"] == int(f.l) and abs(float(bf["zeta"]) - float(f.zeta)) < 1e-4:
                found = idx
                break
        if found is None:
            bfs.append({"n": int(f.n), "l": int(f.l), "zeta": float(f.zeta)})
            found = len(bfs)
        ao_to_isto_ml.append((found, int(f.m)))

    # Pair alpha and beta orbitals by maximum |<alpha|S|beta>| overlap so that
    # EmbeddedAtomState carries max(n_a, n_b) <= n_ao spatial orbital entries and
    # C_occ stays full-rank for from_embedded_state_dict's Cholesky orthonormalization.
    paired_slots: List[Tuple[Optional[int], Optional[int]]] = []
    if n_a > 0 and n_b > 0:
        ov_abs = np.abs(C_a.T @ S_ee @ C_b)
        row_ind, col_ind = linear_sum_assignment(-ov_abs)
        used_a = set()
        used_b = set()
        for ia, ib in zip(row_ind, col_ind):
            paired_slots.append((int(ia), int(ib)))
            used_a.add(int(ia))
            used_b.add(int(ib))
        for ia in range(n_a):
            if ia not in used_a:
                paired_slots.append((ia, None))
        for ib in range(n_b):
            if ib not in used_b:
                paired_slots.append((None, ib))
    else:
        for ia in range(n_a):
            paired_slots.append((ia, None))
        for ib in range(n_b):
            paired_slots.append((None, ib))

    orbitals: List[Dict[str, Any]] = []
    for orb_idx, (ia, ib) in enumerate(paired_slots, start=1):
        oa = float(w_a[ia]) if ia is not None else 0.0
        ob = float(w_b[ib]) if ib is not None else 0.0
        # 4-element list [isto, ml, coeff_alpha, coeff_beta] required by BOTH
        # EmbeddedAtomState.to_initial_orbitals() and FrozenEnvironmentAtom.from_embedded_state_dict().
        coeffs = [
            [
                int(isto),
                int(ml),
                float(C_a[i, ia]) if ia is not None else 0.0,
                float(C_b[i, ib]) if ib is not None else 0.0,
            ]
            for i, (isto, ml) in enumerate(ao_to_isto_ml)
        ]
        orbitals.append(
            {
                "index": orb_idx,
                "occ_alpha": oa,
                "occ_beta": ob,
                "coefficients": coeffs,
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "artifact_role": "super_cycle_converged_embedded_state",
        "element": str(element),
        "atomic_number": int(atomic_number),
        "basis_name": str(basis_name),
        "n_alpha": round(float(np.sum(w_a)), 8),
        "n_beta": round(float(np.sum(w_b)), 8),
        "total_electrons": round(float(np.sum(w_a) + np.sum(w_b)), 8),
        "basis_functions": bfs,
        "orbitals": orbitals,
        "metadata": {
            **dict(metadata or {}),
            "dropped_tail_weight_alpha": round(float(dropped_a), 8),
            "dropped_tail_weight_beta": round(float(dropped_b), 8),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

    # Round-trip verification via BOTH production loaders
    from phatpsy.state import EmbeddedAtomState

    eas = EmbeddedAtomState.from_dict(payload)
    _ = eas.to_initial_orbitals()
    reloaded = FrozenEnvironmentAtom.from_embedded_state(str(path), env.center, basis_name=basis_name)
    _, rwa, _, rwb = reloaded.spin_channels()
    nelec_rt = float(np.sum(rwa) + np.sum(rwb))
    if abs(nelec_rt - float(atomic_number)) > 1.0e-5:
        raise RuntimeError(
            f"Round-trip electron count mismatch for {path}: got {nelec_rt:.6f}, expected {atomic_number}"
        )
    try:
        rel_path = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = str(path)
    return {
        "path": rel_path,
        "n_alpha": round(float(np.sum(rwa)), 6),
        "n_beta": round(float(np.sum(rwb)), 6),
        "total_electrons": round(nelec_rt, 6),
        "n_basis_ao": len(reloaded.basis),
    }
