"""Named calculation-level presets for PHATPSY 2.0.

Implements Stage 1 Rulings R1, R2, and R5:
- Authoritative ``default_basis = "DZP"`` alignment.
- Each preset is a versioned, transparent diff over ``ControlConfig`` defaults.
- Enforces Combination Contract C1 (MC-PDFT and pair-domain PT2 are mutually
  exclusive alternatives and are never summed).
- Enforces the Dec 10 ruling prohibiting ``mask_hops=1`` with ``OO-PT2``.
- Sets ``mc_pdft_grid_level: 4`` explicitly in all ``mc_pdft_*`` and
  ``oo_mc_pdft_*`` presets (R5).
- Strips basis-locked ``vb_orbital_specs[*]["seed"]`` vectors when a preset
  changes ``default_basis``, allowing basis-agnostic seed regeneration (R2).
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from phatpsy.schema import CalculationDeck, ControlConfig

PRESETS_VERSION: str = "1.0.0"

# Keys belonging to each mutually exclusive post-VB correlation family (Contract C1).
_MC_PDFT_KEYS: Tuple[str, ...] = (
    "mc_pdft_functional",
    "mc_pdft_grid_level",
    "mc_pdft_grid_prune",
    "mc_pdft_radii_adjust",
    "mc_pdft_rho_floor",
    "mc_pdft_slab_mode",
    "mc_pdft_optimize_orbitals",
    "mc_pdft_opt_max_iter",
    "mc_pdft_opt_etol",
    "mc_pdft_opt_gtol",
    "mc_pdft_trust_radius",
    "mc_pdft_max_ref_rise_ha",
    "mc_pdft_max_orb_rotation_rad",
    "mc_pdft_min_ci_overlap",
    "mc_pdft_cache_ao_grid",
    "mc_pdft_skip_trial_grid_on_guard",
)

_PT2_KEYS: Tuple[str, ...] = (
    "pt2_method",
    "pt2_domain_tier",
    "pt2_domain_mode",
    "pt2_integral_mode",
    "pt2_tau_pair",
    "pt2_tau_weak",
    "pt2_tau_orth",
    "pt2_level_shift",
    "pt2_orbital_feedback",
    "pt2_grad_mode",
    "pt2_opt_max_iter",
    "pt2_opt_etol",
    "pt2_opt_gtol",
    "pt2_opt_ttol",
    "pt2_trust_radius",
    "pt2_denom_min",
    "pt2_t_max",
    "pt2_max_ref_rise_ha",
    "pt2_max_orb_rotation_rad",
    "pt2_large_cas_fast_koopmans",
)


@dataclass(frozen=True)
class CalculationPreset:
    """Immutable definition of a named PHATPSY 2.0 calculation-level preset."""

    name: str
    label: str
    rung: str
    description: str
    control_overrides: Dict[str, Any]
    correlation_family: str = "none"  # "none" | "mc_pdft" | "pt2"
    requires_oo_yaml_editor: bool = False
    diatomic_1hop_note: Optional[str] = None
    version: str = PRESETS_VERSION

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "rung": self.rung,
            "description": self.description,
            "control_overrides": copy.deepcopy(self.control_overrides),
            "correlation_family": self.correlation_family,
            "requires_oo_yaml_editor": self.requires_oo_yaml_editor,
            "diatomic_1hop_note": self.diatomic_1hop_note,
            "version": self.version,
        }


@dataclass
class PresetApplicationResult:
    """Result of applying a named preset to a ``CalculationDeck``."""

    deck: CalculationDeck
    preset: CalculationPreset
    applied_diff: Dict[str, Dict[str, Any]]
    non_default_fields: Dict[str, Any]
    yaml_text: str
    yaml_diff: str
    deck_hash: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preset": self.preset.to_metadata_dict(),
            "applied_diff": copy.deepcopy(self.applied_diff),
            "non_default_fields": copy.deepcopy(self.non_default_fields),
            "yaml": self.yaml_text,
            "yaml_diff": self.yaml_diff,
            "deck_hash": self.deck_hash,
            "notes": list(self.notes),
        }


# Ordered ladder of named presets (one methodological step per rung).
_PRESET_LIST: Tuple[CalculationPreset, ...] = (
    CalculationPreset(
        name="l0_strict_1c",
        label="L0: Strict 1-Center VB (SZ)",
        rung="L0",
        description="Minimal strictly one-center MaskedVB in SZ/STO-6G (zero interatomic orbital tails).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "strict_1c",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "SZ",
        },
    ),
    CalculationPreset(
        name="lvb_sz",
        label="L1a: Bond-Local VB (SZ)",
        rung="L1a",
        description="Bond-local MaskedVB in minimal SZ/STO-6G basis.",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "SZ",
        },
    ),
    CalculationPreset(
        name="lvb_dz",
        label="L1b: Bond-Local VB (DZ)",
        rung="L1b",
        description="Bond-local MaskedVB in unpolarized DZ/STO-6G basis.",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZ",
        },
    ),
    CalculationPreset(
        name="lvb_adf_dz",
        label="L1c: Bond-Local VB (ADF-DZ)",
        rung="L1c",
        description="Bond-local MaskedVB in diffuse ADF-DZ/STO-6G basis (binds anions such as F-).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "ADF-DZ",
        },
    ),
    CalculationPreset(
        name="lvb_dzp",
        label="L1d: Bond-Local VB (DZP, Default)",
        rung="L1d",
        description="Bond-local MaskedVB in polarized DZP/STO-6G basis (project default basis per R1).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
        },
    ),
    CalculationPreset(
        name="lvb_tzp",
        label="L1e: Bond-Local VB (ADF-TZP)",
        rung="L1e",
        description="Bond-local MaskedVB in polarized triple-zeta ADF-TZP/STO-6G basis.",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "ADF-TZP",
        },
    ),
    CalculationPreset(
        name="oo_cas_dzp",
        label="L2: Delocalized OO-CAS Reference (DZP)",
        rung="L2",
        description="Unconstrained delocalized OO-CAS in DZP/STO-6G for pricing orbital localization.",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "delocalized",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
        },
    ),
    CalculationPreset(
        name="mc_pdft_dzp",
        label="L3a: Unrelaxed MC-PDFT ftPBE (DZP, Grid 4)",
        rung="L3a",
        description="Unrelaxed ftPBE MC-PDFT (grid_level=4 per R5) atop bond-local MaskedVB/DZP.",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_grid_level": 4,
            "mc_pdft_optimize_orbitals": False,
        },
        correlation_family="mc_pdft",
    ),
    CalculationPreset(
        name="oo_mc_pdft_strict",
        label="L4a: OO-MC-PDFT ftPBE Strict (DZP, Grid 4, mask_hops=0)",
        rung="L4a",
        description="Orbital-optimized ftPBE MC-PDFT (grid_level=4 per R5) with strict bond-local domains (mask_hops=0).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_grid_level": 4,
            "mc_pdft_optimize_orbitals": True,
            "mask_hops": 0,
        },
        correlation_family="mc_pdft",
        requires_oo_yaml_editor=True,
    ),
    CalculationPreset(
        name="oo_mc_pdft_1hop",
        label="L4b: OO-MC-PDFT ftPBE 1-Hop (DZP, Grid 4, mask_hops=1)",
        rung="L4b",
        description="Orbital-optimized ftPBE MC-PDFT (grid_level=4 per R5) with 1-hop neighbor mask expansion (polyatomics).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
            "mc_pdft_functional": "ftpbe",
            "mc_pdft_grid_level": 4,
            "mc_pdft_optimize_orbitals": True,
            "mask_hops": 1,
        },
        correlation_family="mc_pdft",
        requires_oo_yaml_editor=True,
        diatomic_1hop_note=(
            "1-hop mask expansion is identical to bond_local on diatomics (no third atom exists); "
            "omitted from diatomic showcase ladders."
        ),
    ),
    CalculationPreset(
        name="pt2_dzp",
        label="L3b: Unrelaxed Pair-Domain PT2 Cross-Check (DZP)",
        rung="L3b",
        description="Unrelaxed pair-domain PT2 (tier_1) cross-check atop bond-local MaskedVB/DZP (Contract C1: mutually exclusive with MC-PDFT).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
            "pt2_method": "pair_domain_pt2",
            "pt2_domain_tier": "tier_1",
            "pt2_orbital_feedback": False,
        },
        correlation_family="pt2",
    ),
    CalculationPreset(
        name="oo_pt2",
        label="L4c: OO-PT2 Cross-Check (DZP, mask_hops=0)",
        rung="L4c",
        description="Orbital-optimized pair-domain PT2 (tier_1, strict mask_hops=0) cross-check (Contract C1: mutually exclusive with MC-PDFT; mask_hops=1 forbidden).",
        control_overrides={
            "method": "masked_vb",
            "domain_mode": "bond_local",
            "integral_backend": "sto_ng",
            "spin_unrestricted": False,
            "max_cycles": 400,
            "convergence": 1.0e-8,
            "default_basis": "DZP",
            "pt2_method": "pair_domain_pt2",
            "pt2_domain_tier": "tier_1",
            "pt2_orbital_feedback": True,
            "mask_hops": 0,
        },
        correlation_family="pt2",
        requires_oo_yaml_editor=True,
    ),
)

PRESET_REGISTRY: Dict[str, CalculationPreset] = {p.name: p for p in _PRESET_LIST}


def list_presets() -> List[CalculationPreset]:
    """Return all registered calculation-level presets in ladder order."""
    return list(_PRESET_LIST)


def get_preset(name: str) -> CalculationPreset:
    """Look up a registered preset by name, raising KeyError with valid names if absent."""
    key = str(name).strip()
    if key not in PRESET_REGISTRY:
        valid = ", ".join(PRESET_REGISTRY.keys())
        raise KeyError(f"Unknown calculation preset {name!r}. Valid presets: {valid}")
    return PRESET_REGISTRY[key]


def is_1hop_meaningful(deck: CalculationDeck) -> bool:
    """Return True iff the deck has >2 active atoms so 1-hop mask expansion differs from bond_local."""
    n_active = sum(1 for a in deck.geometry if a.is_active)
    return n_active > 2


def validate_control_combination(control_dict: Mapping[str, Any]) -> ControlConfig:
    """Validate a ControlConfig mapping against Contract C1 and mask_hops rules.

    Raises:
        ValueError: With an explicit explanation if Contract C1 (MC-PDFT + PT2)
            or ``mask_hops=1`` + ``OO-PT2`` is violated.
    """
    has_pdft = (
        control_dict.get("mc_pdft_functional") is not None
        or bool(control_dict.get("mc_pdft_optimize_orbitals", False))
    )
    has_pt2 = control_dict.get("pt2_method") is not None
    if has_pdft and has_pt2:
        raise ValueError(
            "Combination contract C1: MC-PDFT (mc_pdft_functional / mc_pdft_optimize_orbitals) "
            "and pair-domain PT2 (pt2_method) are mutually exclusive alternatives and must never be summed."
        )
    if bool(control_dict.get("pt2_orbital_feedback", False)) and control_dict.get("mask_hops") == 1:
        raise ValueError(
            "Invalid combination: mask_hops=1 is forbidden with OO-PT2 (pt2_orbital_feedback=True). "
            "Use mask_hops=0 for OO-PT2, or use oo_mc_pdft_1hop for 1-hop orbital optimization."
        )
    return ControlConfig.from_dict(dict(control_dict))


def strip_basis_locked_orbital_seeds(deck: CalculationDeck) -> int:
    """Remove basis-locked ``seed`` vectors from ``deck.control.vb_orbital_specs``.

    Returns the number of orbital specs whose ``seed`` vector was stripped so
    ``vb_driver`` regenerates seeds basis-agnostically via RHF domain projection.
    """
    specs = deck.control.vb_orbital_specs
    if not specs:
        return 0
    stripped = 0
    new_specs: List[Dict[str, Any]] = []
    for spec in specs:
        s_copy = copy.deepcopy(spec)
        if "seed" in s_copy:
            del s_copy["seed"]
            stripped += 1
        new_specs.append(s_copy)
    if stripped:
        deck.control.vb_orbital_specs = new_specs
    return stripped


def compute_canonical_deck_hash(deck: CalculationDeck) -> str:
    """Return a deterministic SHA-256 hex digest of the deck's canonical dict.

    Includes resolved ``embedded_state`` content hashes when present (closing the
    mutable-path aliasing hole per R5) while keeping all decks without
    ``embedded_state`` byte-for-byte hash-invariant.
    """
    from phatpsy.spectator_library import canonical_deck_dict_for_hash

    payload = json.dumps(
        canonical_deck_dict_for_hash(deck), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apply_preset(
    deck: CalculationDeck,
    preset_name: str,
    *,
    basis: Optional[str] = None,
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> PresetApplicationResult:
    """Apply a named calculation-level preset to a copy of ``deck``.

    The input ``deck`` is never mutated. Returns a ``PresetApplicationResult``
    containing the updated ``CalculationDeck``, explicit field-level diff
    against the input deck, non-default fields relative to ``ControlConfig()``,
    canonical YAML, unified YAML diff, and SHA-256 ``deck_hash``.
    """
    preset = get_preset(preset_name)
    before_yaml = deck.to_yaml()
    before_ctrl_full = asdict(deck.control)
    before_basis = deck.control.default_basis

    new_deck = copy.deepcopy(deck)
    ctrl_dict = asdict(new_deck.control)

    # Clear the opposite correlation family so switching between MC-PDFT and PT2
    # presets works cleanly, while explicit conflicting extra_overrides still fail C1.
    defaults_full = asdict(ControlConfig())
    if preset.correlation_family == "mc_pdft":
        for k in _PT2_KEYS:
            ctrl_dict[k] = defaults_full[k]
    elif preset.correlation_family == "pt2":
        for k in _MC_PDFT_KEYS:
            ctrl_dict[k] = defaults_full[k]
    elif preset.correlation_family == "none":
        for k in _MC_PDFT_KEYS + _PT2_KEYS:
            ctrl_dict[k] = defaults_full[k]
        ctrl_dict["mask_hops"] = defaults_full["mask_hops"]

    # Apply preset overrides
    for k, v in preset.control_overrides.items():
        ctrl_dict[k] = copy.deepcopy(v)

    # Apply optional basis override
    if basis is not None:
        ctrl_dict["default_basis"] = str(basis).strip()

    # Apply optional extra overrides (validated strictly against C1 & mask_hops)
    if extra_overrides:
        for k, v in extra_overrides.items():
            ctrl_dict[k] = copy.deepcopy(v)

    # Validate combined control settings (enforces C1 and mask_hops=1 + OO-PT2 ban)
    new_ctrl = validate_control_combination(ctrl_dict)
    new_deck.control = new_ctrl

    notes: List[str] = []

    # Clear per-atom basis overrides if they matched the old default_basis so the
    # new preset basis actually takes effect uniformly across active atoms.
    new_basis = new_deck.control.default_basis
    if new_basis and new_basis != before_basis:
        for atom in new_deck.geometry:
            if atom.basis is not None and (before_basis is None or atom.basis == before_basis):
                atom.basis = None
        if new_deck.basis is not None and (before_basis is None or new_deck.basis == before_basis):
            new_deck.basis = None
        stripped = strip_basis_locked_orbital_seeds(new_deck)
        if stripped:
            notes.append(
                f"Stripped {stripped} basis-locked vb_orbital_specs seed vector(s) after basis change "
                f"({before_basis or 'DZP'} -> {new_basis}); seeds will be regenerated basis-agnostically."
            )

    if preset.diatomic_1hop_note and not is_1hop_meaningful(new_deck):
        notes.append(preset.diatomic_1hop_note)

    after_ctrl_full = asdict(new_deck.control)
    applied_diff: Dict[str, Dict[str, Any]] = {}
    for k in sorted(set(before_ctrl_full.keys()) | set(after_ctrl_full.keys())):
        b_val = before_ctrl_full.get(k)
        a_val = after_ctrl_full.get(k)
        if b_val != a_val:
            applied_diff[k] = {"before": b_val, "after": a_val}

    after_yaml = new_deck.to_yaml()
    diff_lines = list(
        difflib.unified_diff(
            before_yaml.splitlines(),
            after_yaml.splitlines(),
            fromfile="before.yaml",
            tofile=f"after ({preset.name}).yaml",
            lineterm="",
        )
    )
    yaml_diff = "\n".join(diff_lines) if diff_lines else "(no YAML changes)"

    return PresetApplicationResult(
        deck=new_deck,
        preset=preset,
        applied_diff=applied_diff,
        non_default_fields=new_deck.control.to_dict(),
        yaml_text=after_yaml,
        yaml_diff=yaml_diff,
        deck_hash=compute_canonical_deck_hash(new_deck),
        notes=notes,
    )
