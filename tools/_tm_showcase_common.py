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
import subprocess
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
                "than periodic PBC bulk/slab with k-point sampling or Ewald summation."
            ),
            "expected_error_direction": (
                "Omits metallic band dispersion and long-range screening; finite-cluster binding "
                "energy < periodic E_coh (N^(-1/3) deficit) and cluster IP differs from periodic "
                "work function Phi_(100) by the classical image-charge offset."
            ),
            "bound_in_dataset": "Empirical size series Ni1 -> Ni2 -> Ni5 -> embedded 13-atom cluster.",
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
