# phatpsy/vb_driver.py
"""Unified driver for Localized Valence Bond (LocalizedVB / MaskedVB) and active-site embedding.

Bridges :class:`~phatpsy.schema.CalculationDeck`, :class:`~phatpsy.state.CalculationState`,
and :class:`~phatpsy.driver.PhatpsyDriver` with the exact-integral localized VB engine:

- Active bonded region ``A`` (``atom.is_active == True``): exact two-center and
  multi-center STO integrals (``diatomic_ao_integrals``, ``molecular_ao_integrals``)
  variationally optimized via ``LocalizedVBModel`` or ``MaskedVB``.
- Frozen core shells and spectator environment ``B`` (``atom.active is False`` or
  ``atom.fixed``): exact joint ``(S_BB)^-1`` Huzinaga/Phillips-Kleinman orthogonalization
  (``exact_joint_pk``) or screened model-potential / regularized-PK spectator representation
  (``model_potential``).
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)

# Practical Slater-determinant ceiling for auto-generated CAS spaces when vb_orbital_specs is omitted:
# CAS(11e,11o) = 108,900 dets (~4.7 s/FCI call) and CAS(12e,12o) = 853,776 dets are feasible,
# whereas unguarded polyatomic auto-CAS (e.g. EO CAS(14e,14o) = 11,778,624 dets) hangs or OOMs.
DEFAULT_MAX_AUTO_CAS_DETERMINANTS: int = 1_000_000


def cas_determinant_count(n_act_orb: int, na_act: int, nb_act: int) -> int:
    """Return exact spin-projected Slater-determinant count C(n_o, n_a) * C(n_o, n_b)."""
    n_o = int(n_act_orb)
    na = int(na_act)
    nb = int(nb_act)
    if n_o < 0 or na < 0 or nb < 0 or na > n_o or nb > n_o:
        return 0
    return int(math.comb(n_o, na) * math.comb(n_o, nb))


def resolve_vb_orbital_specs(
    deck: CalculationDeck,
    vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """Resolve ``vb_orbital_specs`` with strict precedence ``explicit > deck > auto``.

    Passing ``vb_orbital_specs=None`` never overrides ``deck.control.vb_orbital_specs``:
    only when both are ``None`` does LocalizedVB fall back to auto-generation.
    """
    if vb_orbital_specs is not None:
        specs_list = [dict(s) if isinstance(s, dict) else s for s in vb_orbital_specs]
        if len(specs_list) == 0:
            raise ValueError(
                "Explicit vb_orbital_specs must be a non-empty list; pass None to use deck specs or auto-generation."
            )
        return specs_list, "explicit"
    ctrl = getattr(deck, "control", None)
    deck_specs = getattr(ctrl, "vb_orbital_specs", None)
    if deck_specs is not None:
        specs_list = [dict(s) if isinstance(s, dict) else s for s in deck_specs]
        if len(specs_list) == 0:
            raise ValueError(
                "deck.control.vb_orbital_specs must be a non-empty list when set; set it to None for auto-generation."
            )
        return specs_list, "deck"
    return None, "auto"


def _check_auto_cas_guardrail(
    n_act_orb: int,
    na_act: int,
    nb_act: int,
    *,
    allow_large_auto_cas: bool = False,
    max_auto_cas_determinants: int = DEFAULT_MAX_AUTO_CAS_DETERMINANTS,
) -> int:
    """Guard against multi-million-determinant CI allocation from auto-generated active spaces."""
    if (
        isinstance(max_auto_cas_determinants, bool)
        or not isinstance(max_auto_cas_determinants, int)
        or int(max_auto_cas_determinants) < 1
    ):
        raise ValueError(
            f"max_auto_cas_determinants must be a positive integer >= 1, got {max_auto_cas_determinants!r}."
        )
    limit = int(max_auto_cas_determinants)
    n_act_e = int(na_act) + int(nb_act)
    n_dets = cas_determinant_count(n_act_orb, na_act, nb_act)
    if (not bool(allow_large_auto_cas)) and n_dets > limit:
        raise ValueError(
            f"Auto-generated active space CAS({n_act_e}e,{int(n_act_orb)}o) "
            f"(n_alpha={int(na_act)}, n_beta={int(nb_act)}) requires {n_dets:,} determinants, "
            f"exceeding the auto-generation safety guardrail of {limit:,} determinants. "
            f"Specify explicit orbital assignments in control.vb_orbital_specs (see examples/EO_localized_vb.yaml "
            f"for a CAS(4e,4o) example), or opt in explicitly with control.allow_large_auto_cas=True "
            f"(YAML: `allow_large_auto_cas: true`, CLI: `--allow-large-auto-cas`)."
        )
    return n_dets


def _log_resolved_active_space(
    roles: Sequence[str],
    nelec_act: Tuple[int, int],
    source: str,
    *,
    is_quiet: bool,
) -> Dict[str, Any]:
    """Log (and print when not quiet) the resolved active space before CI allocation."""
    n_inact = sum(1 for r in roles if r == "inactive")
    n_act = sum(1 for r in roles if r != "inactive")
    na = int(nelec_act[0])
    nb = int(nelec_act[1])
    n_e = na + nb
    n_dets = cas_determinant_count(n_act, na, nb)
    msg = (
        f"LocalizedVB active space: CAS({n_e}e,{n_act}o) "
        f"(n_alpha={na}, n_beta={nb}, n_inactive={n_inact}, determinants={n_dets:,}, source={source})"
    )
    logger.info(msg)
    if not is_quiet:
        print(msg)
    return {
        "n_electrons": n_e,
        "n_orbitals": n_act,
        "n_alpha": na,
        "n_beta": nb,
        "n_inactive": n_inact,
        "n_determinants": n_dets,
        "source": source,
    }

from phatpsy.basis import BasisFunction, ElementData, get_element_basis
from phatpsy.embedding import (
    EmbeddedAOIntegrals,
    FrozenEnvironmentAtom,
    _weighted_orth_density,
    build_active_ni_co_integrals,
    embed_collinear_in_c4v_slab,
    embed_diatomic_in_environment,
    embed_model_potential_spectators,
    embed_polyatomic_in_environment,
    embed_from_full_integrals,
    one_center_ao_matrices,
    one_center_coulomb_potential,
    solve_atomic_ni_rohf,
    spherical_atomic_rhf_orbitals,
)
from phatpsy.provenance import build_where_ran
from phatpsy.spectator_library import (
    compute_atom_one_center_dipole,
    compute_embedded_state_content_hash,
    frozen_env_to_embedded_state,
)
from phatpsy.super_cycle import (
    SuperCycleMixer,
    compute_environment_energy_shift,
    detect_polarization_bleed_warnings,
    extract_active_atom_frozen_env,
)
from phatpsy.localized_vb import (
    AOIntegrals,
    LocalizedVBModel,
    MaskedVB,
    OrbitalSpec,
    _fci_ground_state,
    _fci_ground_state_spin_split,
    _fci_multi_root,
    _fci_multi_root_spin_split,
    _ints_active_eri_and_t3,
    _spin_split_h,
    _sym_orth_cols,
    atom_basis,
    cas_energy_and_gradient,
    cas_nuclear_gradient_intermediates,
    cas_rdm1_and_natural_orbitals,
    covalent_determinants,
    diatomic_ao_integrals,
    expectation,
    optimize as optimize_localized_vb,
    optimize_masked_vb,
    own_atom_character,
    pp_determinants,
    pyscf_mean_field,
    symmetry_mask,
)
from phatpsy.multicenter_integrals import (
    MolecularAOIntegrals,
    PySCFSTOContext,
    molecular_ao_integrals,
    pyscf_jk_from_ctx,
    sto_ng_ao_integrals,
)
from phatpsy.schema import ATOMIC_NUMBERS, AtomConfig, CalculationDeck
from phatpsy.valence_config_ci import (
    RestrictedConfigCISolver,
    _spherical_tm_valence_orbitals,
    build_multi_config_ni_vb_specs,
    build_oh_entangled_bath,
    compute_shell_resolved_spin_moments,
    extract_atomic_config_weights,
    infer_active_orbital_atom_shells,
    solve_bath_chemical_potential,
)
from phatpsy.spin import build_connectivity_graph
from phatpsy.state import CalculationState, EmbeddedAtomState
from phatpsy.two_center_integrals import ProlateGrid, STO


HARTREE_TO_EV: float = 27.211386245988
DEBYE_PER_AU: float = 2.541746473

# Core spatial orbital counts (1s -> 1, [Ne] -> 5, [Ar] -> 9, [Kr] -> 18)
def _core_shells_count(z_nuc: int) -> int:
    if z_nuc <= 2:
        return 0
    if z_nuc <= 10:
        return 1
    if z_nuc <= 18:
        return 5
    if z_nuc <= 30:
        return 9
    if z_nuc <= 36:
        return 18
    if z_nuc <= 48:
        return 23
    return 27


# Ground-state atomic spin multiplicities (n_alpha - n_beta) for ROHF/RHF references
_ATOM_HUND_SPIN: Dict[int, int] = {
    1: 1, 2: 0,
    3: 1, 4: 0, 5: 1, 6: 2, 7: 3, 8: 2, 9: 1, 10: 0,
    11: 1, 12: 0, 13: 1, 14: 2, 15: 3, 16: 2, 17: 1, 18: 0,
    19: 1, 20: 0, 21: 1, 22: 2, 23: 3, 24: 6, 25: 5, 26: 4, 27: 3, 28: 2, 29: 1, 30: 0,
}

_ATOM_REF_CACHE: Dict[Tuple[str, str], float] = {}
_ATOMIC_NI_SEED_CACHE: Dict[Tuple[Tuple[Tuple[int, int, int, float], ...], int], np.ndarray] = {}


@dataclass
class _OneCenterAOAdapter:
    """Lightweight AOIntegrals-compatible wrapper around one-center STO matrices."""

    basis: List[STO]
    atom_of: np.ndarray
    S: np.ndarray
    T: np.ndarray
    V: np.ndarray
    h: np.ndarray
    eri: np.ndarray
    vnn: float = 0.0

    @property
    def nao(self) -> int:
        return len(self.basis)

    def jk_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        n = self.nao
        Jm = self.eri.reshape(n * n, n * n)
        Km = self.eri.transpose(0, 2, 1, 3).reshape(n * n, n * n)
        return Jm, Km


def _wrap_one_center(basis: List[STO], z_nuc: float) -> _OneCenterAOAdapter:
    S1, T1, V1, eri1 = one_center_ao_matrices(basis, z_nuc)
    return _OneCenterAOAdapter(
        basis=list(basis),
        atom_of=np.zeros(len(basis), dtype=int),
        S=S1,
        T=T1,
        V=V1,
        h=T1 + V1,
        eri=eri1,
        vnn=0.0,
    )


def _expand_custom_basis(center: Tuple[float, float, float], functions: Sequence[BasisFunction]) -> List[STO]:
    stos: List[STO] = []
    for bf in functions:
        for m in range(-int(bf.l), int(bf.l) + 1):
            stos.append(STO(center, int(bf.n), int(bf.l), m, float(bf.zeta)))
    return stos


def _resolve_atom_stos(
    atom: AtomConfig,
    deck: CalculationDeck,
    elem_map: Dict[str, ElementData],
) -> Tuple[List[STO], str]:
    center = (float(atom.xyz[0]), float(atom.xyz[1]), float(atom.xyz[2]))
    sym = atom.element.strip().capitalize()
    eff_basis = deck.get_effective_basis_for_atom(atom)
    user_elem = deck.elements.get(sym) if hasattr(deck, "elements") else None
    if user_elem and user_elem.functions and (eff_basis == (user_elem.basis or "CUSTOM") or atom.basis is None):
        return _expand_custom_basis(center, user_elem.functions), eff_basis

    for cand in (eff_basis, "DZP", "DZ", "SZ", "THAKKAR"):
        try:
            stos = atom_basis(center, sym, cand)
            return stos, cand
        except (KeyError, ValueError):
            continue
    ekey = deck.get_atom_element_key(atom)
    if ekey in elem_map:
        return _expand_custom_basis(center, elem_map[ekey].functions), eff_basis
    raise ValueError(f"Could not resolve STO basis for atom {atom.id} ({sym}) with basis '{eff_basis}'.")


def _atomic_num(atom: AtomConfig) -> int:
    sym = atom.element.strip().capitalize()
    if sym not in ATOMIC_NUMBERS:
        raise ValueError(f"Unsupported element symbol '{atom.element}'.")
    return int(ATOMIC_NUMBERS[sym])


def _solve_atomic_mean_field(basis: List[STO], z_nuc: int) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve all-electron atomic RHF/ROHF in ``basis`` returning ``(energy, mo_coeff, evals)``."""
    ints1 = _wrap_one_center(basis, float(z_nuc))
    if z_nuc == 1:
        w, v = np.linalg.eigh(ints1.h)
        # Generalized eigensolver S^-1/2 h S^-1/2
        ws, vs = np.linalg.eigh(ints1.S)
        keep = ws > 1e-12
        X = vs[:, keep] @ np.diag(ws[keep] ** -0.5)
        ew, ev = np.linalg.eigh(X.T @ ints1.h @ X)
        mo = X @ ev
        return float(ew[0]), mo, ew

    spin = _ATOM_HUND_SPIN.get(z_nuc, z_nuc % 2)
    na = (z_nuc + spin) // 2
    nb = (z_nuc - spin) // 2
    kind = "RHF" if na == nb else "ROHF"
    mf = pyscf_mean_field(ints1, (na, nb), kind=kind)
    return float(mf.e_tot), np.asarray(mf.mo_coeff, dtype=float), np.asarray(mf.mo_energy, dtype=float)


def _isolated_atom_energy(sym: str, basis_name: str, custom_functions: Optional[Sequence[BasisFunction]] = None) -> float:
    """Exact atomic RHF/ROHF reference energy in the matching STO basis (cached)."""
    sym_u = sym.strip().capitalize()
    key = (sym_u, basis_name)
    if custom_functions is None and key in _ATOM_REF_CACHE:
        return _ATOM_REF_CACHE[key]
    z_nuc = int(ATOMIC_NUMBERS[sym_u])
    if custom_functions is not None:
        basis = _expand_custom_basis((0.0, 0.0, 0.0), custom_functions)
    else:
        basis = atom_basis((0.0, 0.0, 0.0), sym_u, basis_name)
    e_atom, _, _ = _solve_atomic_mean_field(basis, z_nuc)
    if custom_functions is None:
        _ATOM_REF_CACHE[key] = e_atom
    return e_atom


def _frozen_env_from_atom(
    atom: AtomConfig,
    sto_basis: List[STO],
    basis_name: str,
    *,
    spin_flip: bool = False,
    use_atomic_rohf: bool = False,
) -> FrozenEnvironmentAtom:
    """Build a FrozenEnvironmentAtom from ``atom.embedded_state`` or atomic RHF/ROHF."""
    z_nuc = float(_atomic_num(atom))
    center = (float(atom.xyz[0]), float(atom.xyz[1]), float(atom.xyz[2]))
    emb_path = getattr(atom, "_embedded_state_path", None)
    if emb_path:
        p = Path(emb_path)
        if not p.is_file():
            repo_root = Path(__file__).resolve().parent.parent
            if (repo_root / p).is_file():
                p = repo_root / p
        env = FrozenEnvironmentAtom.from_embedded_state(str(p), center, basis_name=basis_name)
        return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env
    emb = getattr(atom, "embedded_state", None)
    if emb is not None:
        if isinstance(emb, (str, Path)):
            p = Path(emb)
            if not p.is_file():
                repo_root = Path(__file__).resolve().parent.parent
                if (repo_root / p).is_file():
                    p = repo_root / p
            env = FrozenEnvironmentAtom.from_embedded_state(str(p), center, basis_name=basis_name)
        else:
            payload = emb.to_dict() if hasattr(emb, "to_dict") else dict(emb)
            env = FrozenEnvironmentAtom.from_embedded_state_dict(payload, center, basis_name=basis_name)
        return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env

    if use_atomic_rohf:
        return FrozenEnvironmentAtom.from_atomic_rohf(z_nuc, center, sto_basis, spin_flip=spin_flip)

    z_int = int(round(z_nuc))
    if z_int % 2 != 0:
        # Guard odd-Z neutral spectators so e.g. Ag (Z=47) never silently becomes a
        # closed-shell 48e Ag^- anion: use exact neutral spin-averaged atomic occupations
        # (e.g. 23 closed + 0.5*2 5s^1 = 47.000e, zero net spin).
        rohf_env = FrozenEnvironmentAtom.from_atomic_rohf(
            z_nuc, center, sto_basis, spin_flip=False
        )
        return FrozenEnvironmentAtom(
            z_nuc=rohf_env.z_nuc,
            center=rohf_env.center,
            basis=list(rohf_env.basis),
            C_occ=rohf_env.C_occ.copy(),
            occ_weights=(
                rohf_env.occ_weights.copy() if rohf_env.occ_weights is not None else None
            ),
        )

    n_occ = z_int // 2
    env = FrozenEnvironmentAtom.from_atomic_rhf(z_nuc, center, sto_basis, n_occ=n_occ)
    return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env


def _centered_stos(stos: Sequence[STO], new_center: Tuple[float, float, float]) -> List[STO]:
    return [STO(new_center, f.n, f.l, f.m, f.zeta, anorm=f.anorm) for f in stos]


def _ao_dipole_matrices(
    basis: Sequence[STO],
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact real-STO dipole matrices ``(<mu|x-ox|nu>, <mu|y-oy|nu>, <mu|z-oz|nu>)``."""
    n = len(basis)
    Dx = np.zeros((n, n), dtype=float)
    Dy = np.zeros((n, n), dtype=float)
    Dz = np.zeros((n, n), dtype=float)
    if n == 0:
        return Dx, Dy, Dz

    ox, oy, oz = origin

    # Group basis functions by atomic center coordinates
    centers: List[Tuple[float, float, float]] = []
    groups: List[List[int]] = []
    for i, f in enumerate(basis):
        c = (float(f.center[0]), float(f.center[1]), float(f.center[2]))
        placed = False
        for g_idx, gc in enumerate(centers):
            if abs(c[0] - gc[0]) < 1e-9 and abs(c[1] - gc[1]) < 1e-9 and abs(c[2] - gc[2]) < 1e-9:
                groups[g_idx].append(i)
                placed = True
                break
        if not placed:
            centers.append(c)
            groups.append([i])

    # Helper to evaluate real spherical STO on arbitrary grid points (X, Y, Z)
    def _eval_sto_grid(f: STO, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        g = ProlateGrid.__new__(ProlateGrid)
        g.X, g.Y, g.Z = X, Y, Z
        return g.evaluate(f)

    # 1. One-center blocks via exact spherical product quadrature
    for cA, idxA in zip(centers, groups):
        min_z = min(basis[i].zeta for i in idxA)
        # Gauss-Laguerre radial quadrature (exact up to deg 2*48-1 in r/min_z)
        x_rad, w_rad = np.polynomial.laguerre.laggauss(48)
        scale_r = 1.0 / (1.5 * min_z)
        r_pts = x_rad * scale_r
        wr = w_rad * scale_r * np.exp(x_rad) * (r_pts ** 2)

        cth, w_th = np.polynomial.legendre.leggauss(12)
        sth = np.sqrt(np.maximum(0.0, 1.0 - cth ** 2))
        n_ph = 18
        ph = (2.0 * np.pi / n_ph) * np.arange(n_ph)
        w_ph = 2.0 * np.pi / n_ph

        R, CTH, PH = np.meshgrid(r_pts, cth, ph, indexing="ij")
        STH = np.sqrt(np.maximum(0.0, 1.0 - CTH ** 2))
        dX = R * STH * np.cos(PH)
        dY = R * STH * np.sin(PH)
        dZ = R * CTH
        X = cA[0] + dX
        Y = cA[1] + dY
        Z = cA[2] + dZ
        W = wr[:, None, None] * w_th[None, :, None] * w_ph

        chi = np.array([_eval_sto_grid(basis[i], X, Y, Z) for i in idxA])
        xw = W * (X - ox)
        yw = W * (Y - oy)
        zw = W * (Z - oz)
        # Symmetry: diagonal center shift plus local dipole around cA
        b_x = np.einsum("mijk,nijk,ijk->mn", chi, chi, xw, optimize=True)
        b_y = np.einsum("mijk,nijk,ijk->mn", chi, chi, yw, optimize=True)
        b_z = np.einsum("mijk,nijk,ijk->mn", chi, chi, zw, optimize=True)
        Dx[np.ix_(idxA, idxA)] = b_x
        Dy[np.ix_(idxA, idxA)] = b_y
        Dz[np.ix_(idxA, idxA)] = b_z

    # 2. Two-center blocks via ProlateGrid
    for a_i in range(len(centers)):
        cA, idxA = centers[a_i], groups[a_i]
        for b_i in range(a_i + 1, len(centers)):
            cB, idxB = centers[b_i], groups[b_i]
            zmin = min(min(basis[i].zeta for i in idxA), min(basis[j].zeta for j in idxB))
            pg = ProlateGrid(cA, cB, zeta_min=zmin, n_eta=28, n_phi=16)
            chiA = np.array([pg.evaluate(basis[i]) for i in idxA])
            chiB = np.array([pg.evaluate(basis[j]) for j in idxB])
            xw = pg.weights * (pg.X - ox)
            yw = pg.weights * (pg.Y - oy)
            zw = pg.weights * (pg.Z - oz)
            ab_x = np.einsum("miqr,niqr,iqr->mn", chiA, chiB, xw, optimize=True)
            ab_y = np.einsum("miqr,niqr,iqr->mn", chiA, chiB, yw, optimize=True)
            ab_z = np.einsum("miqr,niqr,iqr->mn", chiA, chiB, zw, optimize=True)
            Dx[np.ix_(idxA, idxB)] = ab_x
            Dx[np.ix_(idxB, idxA)] = ab_x.T
            Dy[np.ix_(idxA, idxB)] = ab_y
            Dy[np.ix_(idxB, idxA)] = ab_y.T
            Dz[np.ix_(idxA, idxB)] = ab_z
            Dz[np.ix_(idxB, idxA)] = ab_z.T

    return Dx, Dy, Dz


def _sym_orth_mat(S: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    w, v = np.linalg.eigh(S)
    keep = w > tol
    return v[:, keep] @ np.diag(w[keep] ** -0.5) @ v[:, keep].T


def _ortho_vecs(vecs: Sequence[np.ndarray], S: np.ndarray) -> List[np.ndarray]:
    """Symmetric or Gram-Schmidt S-orthogonalization preserving localization as much as possible."""
    out: List[np.ndarray] = []
    for v in vecs:
        u = np.array(v, dtype=float, copy=True)
        for prev in out:
            u = u - float(prev @ S @ u) * prev
        nrm = float(np.sqrt(max(u @ S @ u, 1e-18)))
        if nrm > 1e-8:
            out.append(u / nrm)
    return out


def _extract_spectator_model_potentials(
    spectator_atoms: Sequence[AtomConfig],
) -> List[Optional[Dict[str, Any]]]:
    """Extract optional ``model_potential`` dicts from spectator ``EmbeddedAtomState`` objects."""
    out: List[Optional[Dict[str, Any]]] = []
    for spec_atom in spectator_atoms:
        emb = getattr(spec_atom, "embedded_state", None)
        if emb is None:
            out.append(None)
        elif isinstance(emb, dict):
            out.append(emb.get("model_potential"))
        else:
            out.append(getattr(emb, "model_potential", None))
    return out


def _apply_eri_free_2c_restriction(eri: np.ndarray, atom_of: np.ndarray) -> np.ndarray:
    """Keep 1-center ERIs and 2-center Coulomb/exchange blocks; zero 3-/4-center ERIs."""
    n = eri.shape[0]
    eri_out = np.zeros_like(eri)
    for p in range(n):
        ap = atom_of[p]
        for q in range(n):
            aq = atom_of[q]
            for r in range(n):
                ar = atom_of[r]
                for s in range(n):
                    as_ = atom_of[s]
                    if len({ap, aq, ar, as_}) <= 2:
                        if ap == aq and ar == as_:
                            eri_out[p, q, r, s] = eri[p, q, r, s]
                        elif ap == ar and aq == as_:
                            eri_out[p, q, r, s] = eri[p, q, r, s]
                        elif ap == as_ and aq == ar:
                            eri_out[p, q, r, s] = eri[p, q, r, s]
    return eri_out


def _build_nico_blyholder_setup(
    ints: EmbeddedAOIntegrals,
    C_val_Ni_sub: np.ndarray,
    regime: str,
    mol_bare_for_co: Optional[EmbeddedAOIntegrals] = None,
) -> Tuple[List[str], List[np.ndarray], Tuple[int, int], List[np.ndarray]]:
    """Construct roles, domain masks, active electron counts, and seed vectors for Ni+CO.

    Matches ``solve_nico_blyholder_regimes`` exactly:
      - ``blyholder_r0`` (0): Strict fragment domains (Ni1 orbitals on Ni1; CO orbitals on C+O).
      - ``blyholder_r1`` (1): +5sigma donation (CO 5sigma HOMO allowed onto Ni1 m=0 AOs).
      - ``blyholder`` / ``blyholder_r2`` (2): +pi back-donation (Ni1 3d_xz/yz and CO 1pi/2pi*
        allowed across Ni1+C+O m=+-1).
    """
    from scipy.linalg import eigh

    nao = ints.nao
    m_vals = np.array([f.m for f in ints.basis])
    l_vals = np.array([f.l for f in ints.basis])
    atom_of = ints.atom_of
    idx_ni = np.where(atom_of == 0)[0]

    reg = regime.lower().strip()
    reg_idx = 0 if reg == "blyholder_r0" else (1 if reg == "blyholder_r1" else 2)

    idx_CO_m0 = np.where((atom_of >= 1) & (m_vals == 0))[0]
    _, v_co_0 = eigh(ints.h[np.ix_(idx_CO_m0, idx_CO_m0)], ints.S[np.ix_(idx_CO_m0, idx_CO_m0)])

    masks: List[np.ndarray] = []
    for m_ni, l_ni in [(2, 2), (1, 2), (-1, 2), (0, 0)]:
        if reg_idx == 2 and m_ni in (1, -1):
            mask = (m_vals == m_ni)
        else:
            mask = (
                (atom_of == 0) & (m_vals == m_ni)
                if m_ni in (0, 1, -1)
                else ((atom_of == 0) & (m_vals == m_ni) & (l_vals == l_ni))
            )
        masks.append(np.where(mask)[0])
    for k in range(5):
        if reg_idx >= 1 and k == 4:
            mask = (m_vals == 0)
        else:
            mask = (atom_of >= 1) & (m_vals == 0)
        masks.append(np.where(mask)[0])
    for m_pi in (1, -1):
        if reg_idx == 2:
            mask = (m_vals == m_pi)
        else:
            mask = (atom_of >= 1) & (m_vals == m_pi)
        masks.append(np.where(mask)[0])
    for m_act, l_act in [(0, 2), (-2, 2)]:
        mask = (
            (atom_of == 0) & (m_vals == m_act)
            if m_act == 0
            else ((atom_of == 0) & (m_vals == m_act) & (l_vals == l_act))
        )
        masks.append(np.where(mask)[0])

    roles = ["inactive"] * 11 + ["active"] * 2
    orbs0 = [np.zeros(nao, dtype=float) for _ in range(13)]
    orbs0[0][idx_ni] = C_val_Ni_sub[:, 1]
    orbs0[1][idx_ni] = C_val_Ni_sub[:, 2]
    orbs0[2][idx_ni] = C_val_Ni_sub[:, 3]
    orbs0[3][idx_ni] = C_val_Ni_sub[:, 0]
    for k in range(5):
        orbs0[4 + k][idx_CO_m0] = v_co_0[:, k]
    for j, m_pi in enumerate((1, -1)):
        idx_p = np.where((atom_of >= 1) & (m_vals == m_pi))[0]
        _, v_p = eigh(ints.h[np.ix_(idx_p, idx_p)], ints.S[np.ix_(idx_p, idx_p)])
        orbs0[9 + j][idx_p] = v_p[:, 0]
    orbs0[11][idx_ni] = C_val_Ni_sub[:, 4]
    orbs0[12][idx_ni] = C_val_Ni_sub[:, 5]

    return roles, masks, (2, 0), orbs0


def _build_setup_from_orbital_specs(
    active_atoms: List[AtomConfig],
    ints: Any,
    vb_orbital_specs: Sequence[Dict[str, Any]],
    core_embedding: str,
    net_spin_override: Optional[int],
    charge: int,
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
    sto_ng_primitives: int = 6,
) -> Tuple[List[str], List[np.ndarray], Tuple[int, int], List[np.ndarray]]:
    """Construct roles, domain masks, active electron counts, and RHF-projected seeds from ``vb_orbital_specs``."""
    import warnings

    n_atoms = len(active_atoms)
    nao = ints.nao
    atom_of = np.asarray(ints.atom_of, dtype=int)
    z_list = [_atomic_num(a) for a in active_atoms]
    idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_atoms)]

    id_to_idx: Dict[str, int] = {}
    for idx, atom in enumerate(active_atoms):
        if atom.id:
            id_to_idx[str(atom.id)] = idx
        id_to_idx.setdefault(f"{atom.element.strip().capitalize()}{idx + 1}", idx)

    roles: List[str] = []
    masks: List[np.ndarray] = []
    for k, spec in enumerate(vb_orbital_specs):
        if not isinstance(spec, dict):
            raise ValueError(f"vb_orbital_specs[{k}] must be a dict with 'role' and 'atoms', got {type(spec).__name__}.")
        role = str(spec.get("role", "active")).strip().lower()
        if role not in ("inactive", "active"):
            raise ValueError(f"vb_orbital_specs[{k}]['role'] must be 'inactive' or 'active', got {role!r}.")
        raw_atoms = spec.get("atoms", spec.get("domain_atoms", []))
        if isinstance(raw_atoms, (str, int)):
            raw_atoms = [raw_atoms]
        atom_idxs: List[int] = []
        for ref in raw_atoms:
            if isinstance(ref, (int, np.integer)):
                ia = int(ref)
                if not (0 <= ia < n_atoms):
                    raise ValueError(f"vb_orbital_specs[{k}] atom index {ia} out of range [0, {n_atoms}).")
                atom_idxs.append(ia)
            else:
                key = str(ref)
                if key not in id_to_idx:
                    raise ValueError(
                        f"vb_orbital_specs[{k}] references unknown atom id {key!r}; valid ids: {sorted(id_to_idx)}."
                    )
                atom_idxs.append(id_to_idx[key])
        if not atom_idxs:
            raise ValueError(f"vb_orbital_specs[{k}] must specify at least one atom in 'atoms'.")
        m = np.unique(np.concatenate([idx_by_atom[ia] for ia in atom_idxs])).astype(int)
        roles.append(role)
        masks.append(m)

    n_inact = sum(1 for r in roles if r == "inactive")
    n_act = sum(1 for r in roles if r == "active")
    total_e = sum(z_list) - charge
    if core_embedding != "all_electron":
        total_e -= 2 * sum(_core_shells_count(z) for z in z_list)
    n_act_e = total_e - 2 * n_inact
    if n_act_e < 0 or n_act_e > 2 * n_act:
        raise ValueError(
            f"Incompatible vb_orbital_specs: total_e={total_e}, n_inactive={n_inact} -> "
            f"n_act_e={n_act_e} for {n_act} active orbitals."
        )

    if net_spin_override is not None and (abs(net_spin_override) % 2) == (n_act_e % 2):
        spin_diff = int(net_spin_override)
    else:
        spin_diff = n_act_e % 2
    na_act = (n_act_e + spin_diff) // 2
    nb_act = (n_act_e - spin_diff) // 2

    na_tot = n_inact + na_act
    nb_tot = n_inact + nb_act
    S = ints.S

    seeded_orbs: List[Optional[np.ndarray]] = [None] * len(roles)
    for k, spec in enumerate(vb_orbital_specs):
        seed_raw = spec.get("seed")
        if isinstance(seed_raw, (list, tuple, np.ndarray)):
            seed_arr = np.asarray(seed_raw, dtype=float)
            if seed_arr.ndim == 1 and seed_arr.size in (len(masks[k]), nao):
                v_cand = np.zeros(nao, dtype=float)
                if seed_arr.size == len(masks[k]):
                    v_cand[masks[k]] = seed_arr
                else:
                    v_cand[masks[k]] = seed_arr[masks[k]]
                s_norm2 = float(v_cand @ S @ v_cand)
                if s_norm2 > 1e-14:
                    v_cand /= float(np.sqrt(s_norm2))
                    seeded_orbs[k] = v_cand

    if seeded_orbs and all(s is not None for s in seeded_orbs):
        return roles, masks, (int(na_act), int(nb_act)), [s for s in seeded_orbs if s is not None]

    if warm_orbitals is not None and len(warm_orbitals) == len(roles):
        warm_arr = [np.asarray(w, dtype=float) for w in warm_orbitals]
        if all(w.shape == (nao,) for w in warm_arr):
            return roles, masks, (int(na_act), int(nb_act)), warm_arr

    n_docc_tot = min(na_tot, nb_tot)
    n_occ_tot = max(na_tot, nb_tot)
    h_mat = ints.h

    def _canon_cols(M: np.ndarray) -> np.ndarray:
        M_out = np.array(M, dtype=float, copy=True)
        for col in range(M_out.shape[1]):
            idx_c = int(np.argmax(np.abs(M_out[:, col])))
            if M_out[idx_c, col] < 0.0:
                M_out[:, col] *= -1.0
        return M_out

    def _weight_pool(C_sub: np.ndarray, e_sub: np.ndarray, sc: float) -> np.ndarray:
        if C_sub.shape[1] == 0:
            return C_sub
        wt = 1.0 / np.sqrt(1.0 + sc * np.maximum(0.0, e_sub - e_sub[0]))
        return C_sub * wt[None, :]

    def _pick_mask_in_subspace(
        m: np.ndarray,
        S_sub: np.ndarray,
        h_sub: np.ndarray,
        C_pools: Sequence[np.ndarray],
        Q_prev: List[np.ndarray],
    ) -> np.ndarray:
        n_dim = int(S_sub.shape[0])
        S_m = 0.5 * (S_sub[np.ix_(m, m)] + S_sub[np.ix_(m, m)].T)
        w_m, v_m = np.linalg.eigh(S_m)
        v_m = _canon_cols(v_m)
        km = w_m > 1e-8
        if not np.any(km):
            km = np.array([int(np.argmax(w_m))])
        X_m = v_m[:, km] * (w_m[km] ** -0.5)[None, :]
        h_orth = 0.5 * (X_m.T @ h_sub[np.ix_(m, m)] @ X_m + (X_m.T @ h_sub[np.ix_(m, m)] @ X_m).T)
        h_orth_scaled = h_orth / max(1.0, float(np.linalg.norm(h_orth)))

        Q_mat = np.column_stack(Q_prev) if Q_prev else None
        S_Q_inv = np.linalg.pinv(Q_mat.T @ S_sub @ Q_mat, rcond=1e-10) if Q_mat is not None else None

        for C_pool in C_pools:
            if C_pool.shape[1] == 0:
                continue
            if Q_mat is not None:
                C_rem = C_pool - Q_mat @ (S_Q_inv @ (Q_mat.T @ S_sub @ C_pool))
            else:
                C_rem = C_pool
            Proj_m = X_m.T @ (S_sub[m, :] @ C_rem)
            n_k = X_m.shape[1]
            G_p = Proj_m @ Proj_m.T - 1e-6 * h_orth_scaled - 1e-10 * np.diag(np.arange(n_k, dtype=float))
            G_p = 0.5 * (G_p + G_p.T)
            w_p, U_p = np.linalg.eigh(G_p)
            order_p = np.argsort(w_p)[::-1]
            w_p = w_p[order_p]
            U_p = _canon_cols(U_p[:, order_p])
            for r in range(U_p.shape[1]):
                if w_p[r] <= 1e-8:
                    break
                v_cand = np.zeros(n_dim, dtype=float)
                v_cand[m] = X_m @ U_p[:, r]
                nrm = float(np.sqrt(max(float(v_cand @ S_sub @ v_cand), 1e-16)))
                v_cand /= nrm
                if v_cand[int(np.argmax(np.abs(v_cand)))] < 0.0:
                    v_cand *= -1.0
                if Q_mat is None:
                    return v_cand
                v_perp = v_cand - Q_mat @ (S_Q_inv @ (Q_mat.T @ S_sub @ v_cand))
                indep = float(np.sqrt(max(float(v_perp @ S_sub @ v_perp), 0.0)))
                if indep > 0.15:
                    return v_cand

        # Orthogonal complement fallback inside non-singular mask subspace ordered by 1e energy
        if Q_mat is not None:
            B = X_m.T @ S_sub[np.ix_(m, np.arange(n_dim))] @ Q_mat
            P_rem = B @ S_Q_inv @ B.T
            P_null = np.eye(X_m.shape[1]) - 0.5 * (P_rem + P_rem.T)
            w_n, v_n = np.linalg.eigh(P_null)
            v_n = _canon_cols(v_n)
            keep_n = np.where(w_n > 0.1)[0]
            if keep_n.size == 0:
                keep_n = np.array([int(np.argmax(w_n))])
            Vn = v_n[:, keep_n]
            _, vec_h = np.linalg.eigh(Vn.T @ h_orth @ Vn)
            vec_h = _canon_cols(vec_h)
            u_best = Vn @ vec_h[:, 0]
        else:
            _, vec_h = np.linalg.eigh(h_orth)
            vec_h = _canon_cols(vec_h)
            u_best = vec_h[:, 0]
        v_cand = np.zeros(n_dim, dtype=float)
        v_cand[m] = X_m @ u_best
        v_cand /= float(np.sqrt(max(float(v_cand @ S_sub @ v_cand), 1e-16)))
        if v_cand[int(np.argmax(np.abs(v_cand)))] < 0.0:
            v_cand *= -1.0
        return v_cand

    # Isolated neutral fragment-block ground-state seeding for core-embedded Ni plaquettes
    # (clean Ni_k and Ni_k + adsorbates): computes Ni(3d8 4s2 ^3F) and any neutral connected
    # adsorbate fragments separately so both clean slabs and chemisorbed systems share the
    # same atomic Ni(^3F) multiplet and adsorbates avoid unscreened +10 Ni core polarization.
    elems = [a.element.strip().capitalize() for a in active_atoms]
    if (
        "Ni" in elems
        and core_embedding != "all_electron"
        and all(s is None for s in seeded_orbs)
    ):
        ni_atom_idxs = [i for i, e in enumerate(elems) if e == "Ni"]
        ads_atom_idxs = [i for i, e in enumerate(elems) if e != "Ni"]
        if ni_atom_idxs:
            ni_orbs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for ai in ni_atom_idxs:
                idx_ni = idx_by_atom[ai]
                b_ni_raw = [ints.basis[p] for p in idx_ni]
                b_ni_0 = [
                    STO((0.0, 0.0, 0.0), f.n, f.l, f.m, f.zeta, getattr(f, "anorm", None))
                    for f in b_ni_raw
                ]
                ni_key = (
                    tuple((int(f.n), int(f.l), int(f.m), round(float(f.zeta), 8)) for f in b_ni_0),
                    int(sto_ng_primitives),
                )
                C_ni_cached = _ATOMIC_NI_SEED_CACHE.get(ni_key)
                if C_ni_cached is None:
                    fi_ni, ctx_ni = sto_ng_ao_integrals(
                        [(28.0, (0.0, 0.0, 0.0), b_ni_0)],
                        n_prim=int(sto_ng_primitives),
                        return_pyscf_context=True,
                        build_eri=True,
                    )
                    try:
                        fe_ni = FrozenEnvironmentAtom.from_atomic_rhf(28.0, (0.0, 0.0, 0.0), b_ni_0, n_occ=9)
                        emb_ni = embed_from_full_integrals(
                            fi_ni, fe_ni.C_occ, mode="exact_backprojected", pyscf_ctx=ctx_ni
                        )
                        # Break exact spherical SO(3) 3d degeneracy in the seed-only solve so
                        # inactive (t2g) vs. active (e_g) assignment and MO orientations are
                        # invariant across LAPACK/BLAS backends (OpenBLAS vs. Accelerate).
                        # Never touches the physical molecular Hamiltonian ints.
                        delta_m = {-2: -3.0e-6, -1: -2.0e-6, 1: -1.0e-6, 0: 1.0e-6, 2: 2.0e-6}
                        h_seed = np.asarray(emb_ni.h, dtype=float).copy()
                        S_seed = np.asarray(emb_ni.S, dtype=float)
                        b_seed = emb_ni.basis
                        for p_i in range(len(b_seed)):
                            fp = b_seed[p_i]
                            if int(fp.l) != 2:
                                continue
                            mp = int(fp.m)
                            dm = delta_m.get(mp, 0.0)
                            if dm == 0.0:
                                continue
                            for q_i in range(len(b_seed)):
                                fq = b_seed[q_i]
                                if int(fq.l) == 2 and int(fq.m) == mp:
                                    h_seed[p_i, q_i] += dm * S_seed[p_i, q_i]
                        emb_ni_seed = EmbeddedAOIntegrals(
                            basis=emb_ni.basis,
                            atom_of=emb_ni.atom_of,
                            S=emb_ni.S,
                            h=h_seed,
                            eri=emb_ni.eri,
                            vnn=float(emb_ni.vnn),
                            S_bare=emb_ni.S_bare,
                            h_bare=emb_ni.h_bare,
                            L_backproj=emb_ni.L_backproj,
                            h_alpha=emb_ni.h_alpha,
                            h_beta=emb_ni.h_beta,
                            _Jmat=emb_ni._Jmat,
                            _Kmat=emb_ni._Kmat,
                            _eri_s8=emb_ni._eri_s8,
                            eri_store=emb_ni.eri_store,
                            _owns_eri_store=False,
                            eri_storage_mode=emb_ni.eri_storage_mode,
                            n_bath_orbitals=emb_ni.n_bath_orbitals,
                            C_bath_full=emb_ni.C_bath_full,
                            bath_info=emb_ni.bath_info,
                        )
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            mf_ni = pyscf_mean_field(emb_ni_seed, (6, 4), kind="ROHF")
                        C_ni_cached = np.asarray(mf_ni.mo_coeff, dtype=float).copy()
                        for col_j in range(C_ni_cached.shape[1]):
                            lead = int(np.argmax(np.abs(C_ni_cached[:, col_j])))
                            if C_ni_cached[lead, col_j] < 0.0:
                                C_ni_cached[:, col_j] *= -1.0
                        _ATOMIC_NI_SEED_CACHE[ni_key] = C_ni_cached
                    finally:
                        ctx_ni.close()
                ni_orbs[ai] = (idx_ni, C_ni_cached)

            # Group adsorbate atoms into connected covalent fragments (< 3.4 Bohr)
            rem_ads = list(ads_atom_idxs)
            frag_groups: List[List[int]] = []
            while rem_ads:
                comp = [rem_ads.pop(0)]
                changed = True
                while changed:
                    changed = False
                    for u_a in list(rem_ads):
                        ru = np.asarray(active_atoms[u_a].xyz, dtype=float)
                        if any(float(np.linalg.norm(ru - np.asarray(active_atoms[v_a].xyz, dtype=float))) < 3.4 for v_a in comp):
                            comp.append(u_a)
                            rem_ads.remove(u_a)
                            changed = True
                frag_groups.append(sorted(comp))

            ni_set = set(ni_atom_idxs)
            frag_data: List[Tuple[List[int], np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], int, int]] = []
            frag_ok = True
            for f_atoms in frag_groups:
                f_ao = np.where(np.isin(atom_of, f_atoms))[0]
                f_specs = []
                f_cols: List[np.ndarray] = []
                off_a = 0
                for ai in f_atoms:
                    idx_a = idx_by_atom[ai]
                    b_a = [ints.basis[p] for p in idx_a]
                    z_a = float(_atomic_num(active_atoms[ai]))
                    c_xyz = tuple(float(v) for v in active_atoms[ai].xyz)
                    f_specs.append((z_a, c_xyz, b_a))
                    nc_a = _core_shells_count(int(z_a))
                    if nc_a > 0:
                        fe_a = FrozenEnvironmentAtom.from_atomic_rhf(z_a, c_xyz, b_a, n_occ=nc_a)
                        for ck in range(nc_a):
                            col = np.zeros(int(f_ao.size), dtype=float)
                            col[off_a:off_a + len(b_a)] = fe_a.C_occ[:, ck]
                            f_cols.append(col)
                    off_a += len(b_a)
                fi_f, ctx_f = sto_ng_ao_integrals(
                    f_specs,
                    n_prim=int(sto_ng_primitives),
                    return_pyscf_context=True,
                    build_eri=True,
                )
                try:
                    C_core_f = np.column_stack(f_cols) if f_cols else np.zeros((int(f_ao.size), 0), dtype=float)
                    emb_f = (
                        embed_from_full_integrals(fi_f, C_core_f, mode="exact_backprojected", pyscf_ctx=ctx_f)
                        if C_core_f.shape[1] > 0
                        else fi_f
                    )
                    z_f = [
                        int(ATOMIC_NUMBERS[elems[i]]) - 2 * _core_shells_count(int(ATOMIC_NUMBERS[elems[i]]))
                        for i in f_atoms
                    ]
                    q_f = int(round(sum(float(getattr(active_atoms[i], "charge", 0.0)) for i in f_atoms)))
                    ne_f = sum(z_f) - q_f
                    if not (0 <= ne_f <= 2 * int(f_ao.size)):
                        frag_ok = False
                        break
                    na_f = (ne_f + (ne_f % 2)) // 2
                    nb_f = ne_f - na_f
                    emb_f_seed = emb_f
                    h_f_use = emb_f.h
                    if na_f != nb_f and len(f_atoms) == 2:
                        # Break exact C_inf_v azimuthal (pi_x, pi_y) degeneracy in linear open-shell
                        # fragment ROHF seeds (e.g., NO ^2Pi) so seed MOs are deterministic across
                        # repeated calls and BLAS backends. Never touches physical molecular ints.
                        r0_f = np.asarray(active_atoms[f_atoms[0]].xyz, dtype=float)
                        r1_f = np.asarray(active_atoms[f_atoms[1]].xyz, dtype=float)
                        u_ax = r1_f - r0_f
                        n_ax = float(np.linalg.norm(u_ax))
                        if n_ax > 1.0e-8:
                            u_ax = u_ax / n_ax
                            ref_v = np.array([0.0, 0.0, 1.0]) if abs(u_ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                            v_perp = np.cross(u_ax, ref_v)
                            v_perp = v_perp / float(np.linalg.norm(v_perp))
                            # Condon-Shortley l=1 signs: m=+1 -> -p_x, m=-1 -> -p_y, m=0 -> +p_z
                            w_m = {1: -float(v_perp[0]), -1: -float(v_perp[1]), 0: float(v_perp[2])}
                            h_f_seed = np.asarray(emb_f.h, dtype=float).copy()
                            S_f_seed = np.asarray(emb_f.S, dtype=float)
                            b_f_seed = emb_f.basis
                            a_of_f = np.asarray(emb_f.atom_of, dtype=int)
                            mz_map: Dict[Tuple[int, int, float], int] = {}
                            for p_i, fp in enumerate(b_f_seed):
                                if int(fp.l) == 1 and int(fp.m) == 0:
                                    mz_map[(int(a_of_f[p_i]), int(fp.n), round(float(fp.zeta), 8))] = p_i
                            for p_i, fp in enumerate(b_f_seed):
                                if int(fp.l) != 1:
                                    continue
                                pz = mz_map.get((int(a_of_f[p_i]), int(fp.n), round(float(fp.zeta), 8)))
                                if pz is None:
                                    continue
                                wp = w_m.get(int(fp.m), 0.0)
                                for q_i, fq in enumerate(b_f_seed):
                                    if int(fq.l) != 1 or int(a_of_f[q_i]) != int(a_of_f[p_i]):
                                        continue
                                    qz = mz_map.get((int(a_of_f[q_i]), int(fq.n), round(float(fq.zeta), 8)))
                                    if qz is None:
                                        continue
                                    wq = w_m.get(int(fq.m), 0.0)
                                    h_f_seed[p_i, q_i] += -1.0e-3 * wp * wq * float(S_f_seed[pz, qz])
                            h_f_use = h_f_seed
                            emb_f_seed = EmbeddedAOIntegrals(
                                basis=emb_f.basis,
                                atom_of=emb_f.atom_of,
                                S=emb_f.S,
                                h=h_f_seed,
                                eri=emb_f.eri,
                                vnn=float(emb_f.vnn),
                                S_bare=getattr(emb_f, "S_bare", None),
                                h_bare=getattr(emb_f, "h_bare", None),
                                L_backproj=getattr(emb_f, "L_backproj", None),
                                _eri_s8=getattr(emb_f, "_eri_s8", None),
                                eri_store=getattr(emb_f, "eri_store", None),
                                _owns_eri_store=False,
                                eri_storage_mode=getattr(emb_f, "eri_storage_mode", "memory"),
                            )
                    is_lin_open = (na_f != nb_f and len(f_atoms) == 2)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mf_f = pyscf_mean_field(
                            emb_f_seed,
                            (na_f, nb_f),
                            kind=("RHF" if na_f == nb_f else "ROHF"),
                            conv_tol=(1.0e-13 if is_lin_open else 1.0e-10),
                            conv_tol_grad=(1.0e-10 if is_lin_open else None),
                        )
                    C_f = np.asarray(mf_f.mo_coeff, dtype=float)
                    e_f = np.asarray(mf_f.mo_energy, dtype=float)
                finally:
                    ctx_f.close()
                f_set = set(f_atoms)
                n_in_f = sum(
                    1
                    for r_s, m_s in zip(roles, masks)
                    if r_s == "inactive" and any(int(atom_of[j]) in f_set for j in m_s)
                )
                n_ac_f = sum(
                    1
                    for r_s, m_s in zip(roles, masks)
                    if r_s == "active"
                    and len({int(atom_of[j]) for j in m_s} & ni_set) != 1
                    and any(int(atom_of[j]) in f_set for j in m_s)
                )
                n_in_cut = max(nb_f, min(C_f.shape[1], n_in_f))
                n_ac_end = min(C_f.shape[1], nb_f + max(2, n_ac_f))
                inact_pools_f = [
                    _weight_pool(C_f[:, :n_in_cut], e_f[:n_in_cut], 0.05),
                    _weight_pool(C_f[:, n_in_cut:], e_f[n_in_cut:], 0.05),
                ]
                act_pools_f = [
                    _weight_pool(C_f[:, nb_f:n_ac_end], e_f[nb_f:n_ac_end], 0.05),
                    _weight_pool(C_f[:, :nb_f], e_f[:nb_f], 0.05),
                    _weight_pool(C_f[:, n_ac_end:], e_f[n_ac_end:], 0.05),
                ]
                val_rank_f = max(0, int(f_ao.size) - len(f_cols))
                frag_data.append((f_atoms, f_ao, emb_f.S, h_f_use, inact_pools_f, act_pools_f, [], val_rank_f, ne_f))

            if frag_ok and len(frag_data) == len(frag_groups):
                frag_seeds: List[Optional[np.ndarray]] = [None] * len(roles)
                # Explicit shell-tagged Ni seeding path (e.g. full-valence 3d^5 + 4s^1 multi-config specs)
                has_explicit_ni_shells = (
                    not ads_atom_idxs
                    and any(isinstance(sp, dict) and sp.get("shell") for sp in vb_orbital_specs)
                    and all(s is None for s in seeded_orbs)
                )
                if has_explicit_ni_shells:
                    ni_shell_pools: Dict[int, Dict[str, List[np.ndarray]]] = {}
                    for ai in ni_atom_idxs:
                        idx_ni, C_ni = ni_orbs[ai]
                        b_ni_raw = [ints.basis[p] for p in idx_ni]
                        l_ni = np.array([int(f.l) for f in b_ni_raw], dtype=int)
                        pools_ai: Dict[str, List[np.ndarray]] = {"s": [], "p": [], "d": []}
                        for col_j in range(C_ni.shape[1]):
                            c_vec = C_ni[:, col_j]
                            w_l = {
                                "s": float(np.sum(c_vec[l_ni == 0] ** 2)),
                                "p": float(np.sum(c_vec[l_ni == 1] ** 2)),
                                "d": float(np.sum(c_vec[l_ni == 2] ** 2)),
                            }
                            dom_l = max(w_l, key=lambda kk: w_l[kk])
                            pools_ai[dom_l].append(c_vec)
                        # Core [Ar] orbitals are already projected out of C_ni (sorted ascending by ROHF
                        # orbital energy), so the lowest-energy valence s/p/d orbitals come first across
                        # SZ, SZP, DZ, and DZP (picking [-1:] on DZ/DZP grabs the ~+578 Ha virtual s orbital).
                        ni_shell_pools[ai] = {
                            "d": pools_ai["d"][:5],
                            "s": pools_ai["s"][:1],
                            "p": pools_ai["p"][:3],
                        }
                    ni_shell_cursor: Dict[Tuple[int, str], int] = {}
                    for k_o, sp in enumerate(vb_orbital_specs):
                        sh_tag = str(sp.get("shell", "")).strip().lower()
                        raw_atoms_sp = sp.get("atoms", [])
                        if isinstance(raw_atoms_sp, (str, int)):
                            raw_atoms_sp = [raw_atoms_sp]
                        cand_ni = [
                            int(ref) if isinstance(ref, (int, np.integer)) else id_to_idx[str(ref)]
                            for ref in raw_atoms_sp
                        ]
                        chosen_ai: Optional[int] = None
                        for ai in cand_ni:
                            if ai in ni_shell_pools and sh_tag in ni_shell_pools[ai]:
                                cur = ni_shell_cursor.get((ai, sh_tag), 0)
                                if cur < len(ni_shell_pools[ai][sh_tag]):
                                    chosen_ai = ai
                                    break
                        if chosen_ai is None:
                            frag_ok = False
                            break
                        cur = ni_shell_cursor.get((chosen_ai, sh_tag), 0)
                        ni_shell_cursor[(chosen_ai, sh_tag)] = cur + 1
                        idx_ni, _ = ni_orbs[chosen_ai]
                        v_sh = np.zeros(nao, dtype=float)
                        v_sh[idx_ni] = ni_shell_pools[chosen_ai][sh_tag][cur]
                        v_sh /= float(np.sqrt(max(float(v_sh @ S @ v_sh), 1e-16)))
                        if v_sh[int(np.argmax(np.abs(v_sh)))] < 0.0:
                            v_sh *= -1.0
                        frag_seeds[k_o] = v_sh
                    if frag_ok and all(s is not None for s in frag_seeds):
                        return roles, masks, (int(na_act), int(nb_act)), [s for s in frag_seeds if s is not None]
                ni_inact_used: Dict[int, int] = {ai: 0 for ai in ni_atom_idxs}
                ni_act_used: Dict[int, int] = {ai: 0 for ai in ni_atom_idxs}
                assign_order = sorted(
                    range(len(roles)),
                    key=lambda k_o: (0 if roles[k_o] == "inactive" else 1, len(masks[k_o]), k_o),
                )
                for k_o in assign_order:
                    role = roles[k_o]
                    m = masks[k_o]
                    atoms_in_m = sorted(set(int(atom_of[j]) for j in m))
                    ni_in_m = [ai for ai in atoms_in_m if ai in ni_atom_idxs]
                    ads_in_m = [ai for ai in atoms_in_m if ai in ads_atom_idxs]
                    v = np.zeros(nao, dtype=float)
                    if (
                        len(ni_in_m) == 1
                        and role == "inactive"
                        and len(ads_in_m) == 0
                        and ni_inact_used[ni_in_m[0]] < ni_orbs[ni_in_m[0]][1].shape[1]
                    ):
                        ai = ni_in_m[0]
                        idx_ni, C_ni = ni_orbs[ai]
                        col = ni_inact_used[ai]
                        ni_inact_used[ai] += 1
                        v[idx_ni] = C_ni[:, col]
                    elif (
                        len(ni_in_m) == 1
                        and role == "active"
                        and ni_act_used[ni_in_m[0]] < 2
                        and (4 + ni_act_used[ni_in_m[0]]) < ni_orbs[ni_in_m[0]][1].shape[1]
                    ):
                        ai = ni_in_m[0]
                        idx_ni, C_ni = ni_orbs[ai]
                        col = 4 + ni_act_used[ai]
                        ni_act_used[ai] += 1
                        v[idx_ni] = C_ni[:, col]
                    elif len(ads_in_m) > 0:
                        cands = [
                            fd for fd in frag_data
                            if any(a_f in ads_in_m for a_f in fd[0]) and len(fd[6]) < fd[7]
                        ]
                        if cands:
                            if len(cands) == 1:
                                hit = cands[0]
                            elif role == "inactive":
                                hit = min(cands, key=lambda fd: (-fd[8], len(fd[6]), fd[0][0]))
                            else:
                                hit = min(cands, key=lambda fd: (-(fd[8] % 2), fd[8], len(fd[6]), fd[0][0]))
                            _, f_ao, S_f, h_f, inact_pools_f, act_pools_f, Q_f, _, _ = hit
                            m_f = np.intersect1d(m, f_ao)
                            local_m = np.searchsorted(f_ao, m_f)
                            if local_m.size == 0:
                                frag_ok = False
                                break
                            pools_f = inact_pools_f if role == "inactive" else act_pools_f
                            v_f = _pick_mask_in_subspace(local_m, S_f, h_f, pools_f, Q_f)
                            Q_f.append(v_f)
                            v[f_ao] = v_f
                        elif len(ni_in_m) > 0:
                            ni_cand = next(
                                (
                                    ai for ai in ni_in_m
                                    if (
                                        ni_inact_used[ai] < ni_orbs[ai][1].shape[1]
                                        if role == "inactive"
                                        else 4 + ni_act_used[ai] < ni_orbs[ai][1].shape[1]
                                    )
                                ),
                                None,
                            )
                            if ni_cand is None:
                                frag_ok = False
                                break
                            idx_ni, C_ni = ni_orbs[ni_cand]
                            if role == "inactive":
                                col = ni_inact_used[ni_cand]
                                ni_inact_used[ni_cand] += 1
                            else:
                                col = 4 + ni_act_used[ni_cand]
                                ni_act_used[ni_cand] += 1
                            v[idx_ni] = C_ni[:, col]
                        else:
                            frag_ok = False
                            break
                    else:
                        frag_ok = False
                        break
                    v /= float(np.sqrt(max(float(v @ S @ v), 1e-16)))
                    if v[int(np.argmax(np.abs(v)))] < 0.0:
                        v *= -1.0
                    frag_seeds[k_o] = v
                if frag_ok and all(s is not None for s in frag_seeds):
                    return roles, masks, (int(na_act), int(nb_act)), [s for s in frag_seeds if s is not None]

    mf_kind = "RHF" if na_tot == nb_tot else "ROHF"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mf = pyscf_mean_field(ints, (na_tot, nb_tot), kind=mf_kind)

    C_all = np.asarray(mf.mo_coeff, dtype=float)
    e_all = np.asarray(mf.mo_energy, dtype=float)
    C_docc_w = _weight_pool(C_all[:, :n_docc_tot], e_all[:n_docc_tot], 0.05)
    C_socc_w = _weight_pool(C_all[:, n_docc_tot:n_occ_tot], e_all[n_docc_tot:n_occ_tot], 0.05)
    C_occ_w = _weight_pool(C_all[:, :n_occ_tot], e_all[:n_occ_tot], 0.05)
    C_virt_w = _weight_pool(C_all[:, n_occ_tot:], e_all[n_occ_tot:], 0.10)

    Q_assigned: List[np.ndarray] = []
    seeds: List[Optional[np.ndarray]] = list(seeded_orbs)
    for s_orb in seeded_orbs:
        if s_orb is not None:
            Q_assigned.append(s_orb)

    # Assign inactive specs first (smallest masks first so atomic cores precede multi-center bonds);
    # prefer strictly doubly-occupied orbitals before open-shell singly-occupied orbitals.
    inact_order = sorted([k for k, r in enumerate(roles) if r == "inactive" and seeds[k] is None], key=lambda k: (len(masks[k]), k))
    inact_pools = [C_docc_w, C_occ_w] if n_docc_tot > 0 else [C_occ_w]
    for k in inact_order:
        v = _pick_mask_in_subspace(masks[k], S, h_mat, inact_pools, Q_assigned)
        seeds[k] = v
        Q_assigned.append(v)

    # Assign occupied-count active specs from remaining docc/socc ROHF space, remainder from virtuals
    act_order = sorted([k for k, r in enumerate(roles) if r == "active" and seeds[k] is None], key=lambda k: (len(masks[k]), k))
    n_act_docc = min(n_act, min(na_act, nb_act))
    n_act_occ = min(n_act, max(na_act, nb_act))
    n_seeded_act = sum(1 for k, r in enumerate(roles) if r == "active" and seeded_orbs[k] is not None)
    for pos, k in enumerate(act_order):
        slot_idx = n_seeded_act + pos
        if slot_idx < n_act_docc:
            pools = [C_docc_w, C_socc_w, C_virt_w]
        elif slot_idx < n_act_occ:
            pools = [C_socc_w, C_docc_w, C_virt_w]
        else:
            pools = [C_virt_w, C_socc_w]
        v = _pick_mask_in_subspace(masks[k], S, h_mat, pools, Q_assigned)
        seeds[k] = v
        Q_assigned.append(v)

    x0 = [s for s in seeds if s is not None]
    return roles, masks, (int(na_act), int(nb_act)), x0


def recommended_plaquette_net_spin(
    deck_or_atoms: Union[CalculationDeck, Sequence[AtomConfig]],
    *,
    spin_ordering: str = "fm",
) -> int:
    """Return the recommended ``net_spin`` (``n_alpha - n_beta``) for a ``Ni_k`` plaquette.

    Parameters
    ----------
    deck_or_atoms
        ``CalculationDeck`` or sequence of ``AtomConfig`` describing the cluster/plaquette.
    spin_ordering
        ``"fm"`` (ferromagnetic, 2 spins up per active Ni atom) or ``"afm"``
        (antiferromagnetic bipartite pairing across active Ni atoms; requires at least
        2 active Ni atoms).

    Returns
    -------
    int
        Recommended active spin excess ``n_alpha - n_beta``:
        - ``"fm"``: ``2 * k`` for bare ``Ni_k`` or closed-shell ``CO/Ni_k``, and
          ``max(1, 2 * k - 1)`` for open-shell doublet ``NO/Ni_k`` (antiferromagnetic
          ``NO 2pi*`` coupling to the FM substrate, matching Phase 18).
        - ``"afm"``: ``0`` for even ``k`` (``2`` for odd ``k``) on bare ``Ni_k`` or
          ``CO/Ni_k``, and ``1`` (``3`` for odd ``k``) on ``NO/Ni_k``.
    """
    ordering = str(spin_ordering or "fm").strip().lower()
    if ordering not in ("fm", "afm"):
        raise ValueError(f"Unsupported spin_ordering={spin_ordering!r}; expected 'fm' or 'afm'.")

    if isinstance(deck_or_atoms, CalculationDeck):
        atoms_all = list(deck_or_atoms.geometry)
    else:
        atoms_all = list(deck_or_atoms)

    active = [a for a in atoms_all if not getattr(a, "virtual", False) and getattr(a, "is_active", True)]
    if not active:
        raise ValueError("recommended_plaquette_net_spin requires at least one non-virtual active atom.")

    elems = [a.element.strip().capitalize() for a in active]
    n_ni = sum(1 for e in elems if e == "Ni")
    if ordering == "afm" and n_ni < 2:
        raise ValueError(
            f"Antiferromagnetic spin_ordering='afm' requires at least 2 active Ni atoms (got {n_ni})."
        )

    # Count total valence electrons of non-Ni active atoms to determine adsorbate parity
    n_ads_val = 0
    for e in elems:
        if e != "Ni":
            z = int(ATOMIC_NUMBERS[e])
            n_ads_val += z - 2 * _core_shells_count(z)
    ads_odd = n_ads_val % 2

    if ordering == "fm":
        if n_ni == 0:
            return ads_odd
        return max(ads_odd, 2 * n_ni - ads_odd)

    # AFM: pair active Ni atoms into opposite-spin sublattices (2 spins/Ni -> 0 for even k, 2 for odd k)
    ni_excess = 2 * (n_ni % 2)
    return ni_excess + ads_odd


def build_surface_plaquette_vb_specs(
    deck_or_atoms: Union[CalculationDeck, Sequence[AtomConfig]],
    *,
    include_cores: Optional[bool] = None,
    spin_ordering: str = "fm",
    co_5sigma_active: bool = True,
) -> List[Dict[str, Any]]:
    """Construct localized-VB CAS ``vb_orbital_specs`` for ``Ni_k`` clusters/plaquettes with NO or CO.

    Models each active Nickel center in its localized :math:`3d^8 4s^2\\,^3F`
    valence manifold (4 localized ``inactive`` orbitals + 2 ``active`` frontier
    orbitals per active Ni atom):
      - **Spin ordering** (``spin_ordering="fm"`` or ``"afm"``): keeps identical
        spatial orbital domains so FM (``net_spin = 2k``) and AFM (``net_spin = 0``
        singlet for even ``k``) rungs compare pure spin-coupling energy without
        confounding orbital masks. ``spin_ordering="afm"`` validates that at least
        2 active Ni atoms are present. Use :func:`recommended_plaquette_net_spin`
        to obtain the matching ``net_spin``.
      - **Clean ``Ni_k``**: each active Ni receives 4 localized ``inactive`` orbitals
        (``atoms=[ni_id]``) and 2 ``active`` frontier orbitals (``atoms=[ni_id]``),
        yielding a single ``(2k, 0)`` determinant in FM (``net_spin = 2k``) and
        ``CAS(2k, 2k)`` in AFM (e.g. ``CAS(4e, 4o)`` = 36 dets on ``Ni2``,
        ``CAS(8e, 8o)`` = 4,900 dets on ``Ni4``).
      - **Bound ``NO`` pair**: receives 5 ``inactive`` orbitals (``3sigma`` on ``[n_id]``,
        ``4sigma`` on ``[o_id]``, degenerate ``1pi_x/y`` on ``[n_id, o_id]``, and
        ``5sigma`` Blyholder donation across ``[n_id, o_id] + ni_ids``) plus 2
        degenerate ``2pi*`` ``active`` orbitals across ``[n_id, o_id] + ni_ids``
        (``CAS(1e, 2o)`` for gas NO; ``CAS(2k+1, 2k+2)`` for ``NO/Ni_k``).
      - **Bound ``CO`` pair** (neutral closed-shell dative-pi, 10 valence electrons):
        receives 4 localized ``inactive`` orbitals (``3sigma`` on ``[c_id]``, ``4sigma``
        on ``[o_id]``, degenerate ``1pi_x/y`` on ``[c_id, o_id]``). When
        ``co_5sigma_active=True`` (default), ``5sigma`` and degenerate ``2pi*_x/y``
        are placed in the ``active`` space across ``[c_id, o_id] + ni_ids``, yielding
        ``CAS(2e, 3o)`` for gas CO, ``CAS(4e, 5o)`` for ``CO/Ni1`` (50 FM dets), and
        ``CAS(10e, 11o)`` for ``CO/Ni4`` (605 FM dets). When ``co_5sigma_active=False``,
        ``5sigma`` is ``inactive`` across ``[c_id, o_id] + ni_ids`` and ``2pi*_x/y`` are
        ``active``, yielding ``CAS(2k, 2k+2)`` (e.g. ``CAS(8e, 10o)`` = 45 FM dets on
        ``CO/Ni4``).
      - Extra coadsorbed ``O*`` atoms receive 1 localized ``inactive`` ``[aid]`` plus
        2 ``inactive`` orbitals across ``[aid] + ni_ids`` (preserving identical active
        spaces between ``Ni4/Ni9 + O*`` and ``Ni4/Ni9 + NO* + O*``); extra ``N*``
        receives 1 localized ``inactive``, 1 ``inactive`` on ``[aid] + ni_ids``, and
        1 ``active`` on ``[aid] + ni_ids``.
      - When ``include_cores`` is True (or ``deck.control.core_embedding == "all_electron"``),
        exact per-atom noble-gas core ``inactive`` specs are prepended.
    """
    ordering = str(spin_ordering or "fm").strip().lower()
    if ordering not in ("fm", "afm"):
        raise ValueError(f"Unsupported spin_ordering={spin_ordering!r}; expected 'fm' or 'afm'.")

    if isinstance(deck_or_atoms, CalculationDeck):
        atoms_all = list(deck_or_atoms.geometry)
        core_emb = str(getattr(deck_or_atoms.control, "core_embedding", "exact_backprojected") or "exact_backprojected").lower()
        if include_cores is None:
            include_cores = (core_emb == "all_electron")
    else:
        atoms_all = list(deck_or_atoms)
        if include_cores is None:
            include_cores = False

    active = [a for a in atoms_all if not getattr(a, "virtual", False) and getattr(a, "is_active", True)]
    if not active:
        raise ValueError("build_surface_plaquette_vb_specs requires at least one non-virtual active atom.")

    aids = [a.id or f"{a.element.strip().capitalize()}{i + 1}" for i, a in enumerate(active)]
    elems = [a.element.strip().capitalize() for a in active]
    coords = np.array([a.xyz for a in active], dtype=float)

    ni_indices = [i for i, e in enumerate(elems) if e == "Ni"]
    c_indices = [i for i, e in enumerate(elems) if e == "C"]
    n_indices = [i for i, e in enumerate(elems) if e == "N"]
    o_indices = [i for i, e in enumerate(elems) if e == "O"]
    ni_ids = [aids[i] for i in ni_indices]

    if ordering == "afm" and len(ni_indices) < 2:
        raise ValueError(
            f"Antiferromagnetic spin_ordering='afm' requires at least 2 active Ni atoms (got {len(ni_indices)})."
        )

    # Identify bound NO or CO diatomic pair (closest N-O or C-O pair)
    no_pair: Optional[Tuple[int, int]] = None
    co_pair: Optional[Tuple[int, int]] = None
    remaining_o = list(o_indices)

    if n_indices and remaining_o:
        best_pair: Optional[Tuple[float, int, int]] = None
        for in_i in n_indices:
            for io_i in remaining_o:
                d = float(np.linalg.norm(coords[in_i] - coords[io_i]))
                if best_pair is None or d < best_pair[0]:
                    best_pair = (d, in_i, io_i)
        if best_pair is not None:
            no_pair = (best_pair[1], best_pair[2])
            remaining_o.remove(best_pair[2])

    if c_indices and remaining_o:
        best_co: Optional[Tuple[float, int, int]] = None
        for ic_i in c_indices:
            for io_i in remaining_o:
                d = float(np.linalg.norm(coords[ic_i] - coords[io_i]))
                if best_co is None or d < best_co[0]:
                    best_co = (d, ic_i, io_i)
        if best_co is not None:
            co_pair = (best_co[1], best_co[2])
            remaining_o.remove(best_co[2])

    specs: List[Dict[str, Any]] = []
    if include_cores:
        for i, aid in enumerate(aids):
            nc = _core_shells_count(int(ATOMIC_NUMBERS[elems[i]]))
            for _ in range(nc):
                specs.append({"role": "inactive", "atoms": [aid]})

    ads_ids: List[str] = []
    if no_pair is not None:
        ads_ids.extend([aids[no_pair[0]], aids[no_pair[1]]])
    if co_pair is not None:
        ads_ids.extend([aids[co_pair[0]], aids[co_pair[1]]])

    for ni_id in ni_ids:
        for _ in range(4):
            specs.append({"role": "inactive", "atoms": [ni_id]})
        dom_ni_act = [ni_id] + ads_ids
        for _ in range(2):
            specs.append({"role": "active", "atoms": dom_ni_act})

    used = set(ni_indices)
    if no_pair is not None:
        in_i, io_i = no_pair
        used.update((in_i, io_i))
        n_id, o_id = aids[in_i], aids[io_i]
        specs.append({"role": "inactive", "atoms": [n_id]})
        specs.append({"role": "inactive", "atoms": [o_id]})
        specs.append({"role": "inactive", "atoms": [n_id, o_id]})
        specs.append({"role": "inactive", "atoms": [n_id, o_id]})
        specs.append({"role": "inactive", "atoms": [n_id, o_id] + ni_ids})
        dom_no_act = [n_id, o_id] + ni_ids
        specs.append({"role": "active", "atoms": dom_no_act})
        specs.append({"role": "active", "atoms": dom_no_act})

    if co_pair is not None:
        ic_i, io_i = co_pair
        used.update((ic_i, io_i))
        c_id, o_id = aids[ic_i], aids[io_i]
        specs.append({"role": "inactive", "atoms": [c_id]})
        specs.append({"role": "inactive", "atoms": [o_id]})
        specs.append({"role": "inactive", "atoms": [c_id, o_id]})
        specs.append({"role": "inactive", "atoms": [c_id, o_id]})
        dom_co_frontier = [c_id, o_id] + ni_ids
        if co_5sigma_active:
            specs.append({"role": "active", "atoms": dom_co_frontier})
        else:
            specs.append({"role": "inactive", "atoms": dom_co_frontier})
        specs.append({"role": "active", "atoms": dom_co_frontier})
        specs.append({"role": "active", "atoms": dom_co_frontier})

    # Extra adsorbates (e.g. coadsorbed O* or dissociated N*, O*)
    for i, aid in enumerate(aids):
        if i in used:
            continue
        el = elems[i]
        n_val = int(ATOMIC_NUMBERS[el]) - 2 * _core_shells_count(int(ATOMIC_NUMBERS[el]))
        if n_val == 6:  # e.g. O* oxo (1 localized inactive + 2 [O*, Ni*] inactive; 0 extra active)
            specs.append({"role": "inactive", "atoms": [aid]})
            specs.append({"role": "inactive", "atoms": [aid] + ni_ids})
            specs.append({"role": "inactive", "atoms": [aid] + ni_ids})
        elif n_val == 5:  # e.g. N* (1 localized inactive + 1 [N*, Ni*] inactive + 1 active)
            specs.append({"role": "inactive", "atoms": [aid]})
            specs.append({"role": "inactive", "atoms": [aid] + ni_ids})
            specs.append({"role": "active", "atoms": [aid] + ni_ids})
        else:
            n_in_ex = max(0, (n_val - 1) // 2)
            n_ac_ex = max(0, n_val - 2 * n_in_ex)
            for _ in range(n_in_ex):
                specs.append({"role": "inactive", "atoms": [aid] + ni_ids})
            for _ in range(n_ac_ex):
                specs.append({"role": "active", "atoms": [aid] + ni_ids})

    return specs


def build_surface_reaction_vb_specs(
    deck_or_atoms: Union[CalculationDeck, Sequence[AtomConfig]],
    reaction_type: str = "no_dissociation",
    *,
    include_cores: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Construct reaction-invariant ``vb_orbital_specs`` for continuous catalytic paths on ``Ni_k``.

    Preserves exact orbital subspace continuity from chemisorbed molecular precursors through
    transition states to dissociated/recombined surface products so NEB, P-RFO, and IRC paths
    move on a single smooth Born–Oppenheimer surface.

    Supported ``reaction_type`` values:
      - ``"no_dissociation"``: ``NO* -> N* + O*`` (``CAS(2k+1, 2k+2)``; promotes the two ``N-O``
        pi-bonding inactive orbitals from ``[N1, O1]`` to ``[N1, O1] + ni_ids`` so covalent
        ``Ni-N`` and ``Ni-O`` bonds form smoothly upon scission).
      - ``"no_dissociation_cas11_11"``: ``NO* -> N* + O*`` enlarged to ``CAS(2k+3, 2k+3)``
        (``CAS(11e, 11o)`` on ``Ni4``, promoting the third ``dom_rxn`` orbital from inactive
        to active to eliminate the ``R(N-O) <= 3.06 Bohr`` inactive/active rotation).
      - ``"nn_recombination"``: ``N* + N* -> N2(g) + 2*`` (``CAS(2k, 2k+2)``).
      - ``"n2o_pathway"``: ``NO* + N* -> N2O* -> N2(g) + O*`` (``CAS(2k, 2k+2)``).
      - ``"no_dissociation_o_poisoned"``: ``NO* + O* -> N* + 2O*`` (``CAS(2k+1, 2k+2)``,
        identifying the reactive ``N1, O1`` pair explicitly alongside spectator ``O2``).
    """
    if isinstance(deck_or_atoms, CalculationDeck):
        atoms_all = list(deck_or_atoms.geometry)
        core_emb = str(getattr(deck_or_atoms.control, "core_embedding", "exact_backprojected") or "exact_backprojected").lower()
        if include_cores is None:
            include_cores = (core_emb == "all_electron")
    else:
        atoms_all = list(deck_or_atoms)
        if include_cores is None:
            include_cores = False

    active = [a for a in atoms_all if not getattr(a, "virtual", False) and getattr(a, "is_active", True)]
    if not active:
        raise ValueError("build_surface_reaction_vb_specs requires at least one non-virtual active atom.")

    aids = [a.id or f"{a.element.strip().capitalize()}{i + 1}" for i, a in enumerate(active)]
    elems = [a.element.strip().capitalize() for a in active]
    ni_ids = [aids[i] for i, e in enumerate(elems) if e == "Ni"]
    n_ids = [aids[i] for i, e in enumerate(elems) if e == "N"]
    o_ids = [aids[i] for i, e in enumerate(elems) if e == "O"]

    rtype = str(reaction_type or "no_dissociation").strip().lower()
    if rtype not in (
        "no_dissociation",
        "no_dissociation_cas11_11",
        "nn_recombination",
        "n2o_pathway",
        "no_dissociation_o_poisoned",
    ):
        raise ValueError(f"Unsupported reaction_type={reaction_type!r}.")

    specs: List[Dict[str, Any]] = []
    if include_cores:
        for i, aid in enumerate(aids):
            nc = _core_shells_count(int(ATOMIC_NUMBERS[elems[i]]))
            for _ in range(nc):
                specs.append({"role": "inactive", "atoms": [aid]})

    if rtype in ("no_dissociation", "no_dissociation_cas11_11"):
        n_id = "N1" if "N1" in n_ids else n_ids[0]
        o_id = "O1" if "O1" in o_ids else o_ids[0]
        ads_ids = [n_id, o_id]
        for nid in ni_ids:
            for _ in range(4):
                specs.append({"role": "inactive", "atoms": [nid]})
            for _ in range(2):
                specs.append({"role": "active", "atoms": [nid] + ads_ids})
        specs.append({"role": "inactive", "atoms": [n_id]})
        specs.append({"role": "inactive", "atoms": [o_id]})
        dom_rxn = ads_ids + ni_ids
        n_inact_dom, n_act_dom = (2, 3) if rtype == "no_dissociation_cas11_11" else (3, 2)
        for _ in range(n_inact_dom):
            specs.append({"role": "inactive", "atoms": dom_rxn})
        for _ in range(n_act_dom):
            specs.append({"role": "active", "atoms": dom_rxn})
    elif rtype == "no_dissociation_o_poisoned":
        n_id = "N1" if "N1" in n_ids else n_ids[0]
        o_id = "O1" if "O1" in o_ids else o_ids[0]
        o2_id = "O2" if "O2" in o_ids else next((oid for oid in o_ids if oid != o_id), o_id)
        ads_ids = [n_id, o_id, o2_id]
        for nid in ni_ids:
            for _ in range(4):
                specs.append({"role": "inactive", "atoms": [nid]})
            for _ in range(2):
                specs.append({"role": "active", "atoms": [nid] + ads_ids})
        for aid in ads_ids:
            specs.append({"role": "inactive", "atoms": [aid]})
        dom_rxn = ads_ids + ni_ids
        for _ in range(5):
            specs.append({"role": "inactive", "atoms": dom_rxn})
        for _ in range(2):
            specs.append({"role": "active", "atoms": dom_rxn})
    elif rtype == "nn_recombination":
        n1_id = "N1" if "N1" in n_ids else n_ids[0]
        n2_id = "N2" if "N2" in n_ids else n_ids[1]
        ads_ids = [n1_id, n2_id]
        for nid in ni_ids:
            for _ in range(4):
                specs.append({"role": "inactive", "atoms": [nid]})
            for _ in range(2):
                specs.append({"role": "active", "atoms": [nid] + ads_ids})
        specs.append({"role": "inactive", "atoms": [n1_id]})
        specs.append({"role": "inactive", "atoms": [n2_id]})
        dom_rxn = ads_ids + ni_ids
        for _ in range(3):
            specs.append({"role": "inactive", "atoms": dom_rxn})
        for _ in range(2):
            specs.append({"role": "active", "atoms": dom_rxn})
    else:  # "n2o_pathway"
        n1_id = "N1" if "N1" in n_ids else n_ids[0]
        n2_id = "N2" if "N2" in n_ids else n_ids[1]
        o1_id = "O1" if "O1" in o_ids else o_ids[0]
        ads_ids = [n1_id, n2_id, o1_id]
        for nid in ni_ids:
            for _ in range(4):
                specs.append({"role": "inactive", "atoms": [nid]})
            for _ in range(2):
                specs.append({"role": "active", "atoms": [nid] + ads_ids})
        for aid in ads_ids:
            specs.append({"role": "inactive", "atoms": [aid]})
        dom_rxn = ads_ids + ni_ids
        for _ in range(5):
            specs.append({"role": "inactive", "atoms": dom_rxn})
        for _ in range(2):
            specs.append({"role": "active", "atoms": dom_rxn})

    return specs


def _build_general_vb_setup(
    active_atoms: List[AtomConfig],
    ints: Any,
    domain_mode: str,
    core_embedding: str,
    net_spin_override: Optional[int],
    charge: int,
    vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
    sto_ng_primitives: int = 6,
    allow_large_auto_cas: bool = False,
    max_auto_cas_determinants: int = DEFAULT_MAX_AUTO_CAS_DETERMINANTS,
) -> Tuple[List[str], List[np.ndarray], Tuple[int, int], List[np.ndarray]]:
    """Construct roles, domain masks, active electron counts, and chemically directed seeds."""
    n_atoms = len(active_atoms)
    nao = ints.nao
    basis = ints.basis
    atom_of = ints.atom_of
    z_list = [_atomic_num(a) for a in active_atoms]
    coords = np.array([a.xyz for a in active_atoms], dtype=float)

    idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_atoms)]
    n_cores = [0 if core_embedding != "all_electron" else _core_shells_count(z) for z in z_list]

    if vb_orbital_specs is not None:
        if len(vb_orbital_specs) == 0:
            raise ValueError("vb_orbital_specs must be a non-empty list when provided.")
        return _build_setup_from_orbital_specs(
            active_atoms,
            ints,
            vb_orbital_specs,
            core_embedding,
            net_spin_override,
            charge,
            warm_orbitals=warm_orbitals,
            sto_ng_primitives=sto_ng_primitives,
        )

    # Single active atom
    if n_atoms == 1:
        z0 = z_list[0]
        if z0 == 28 and (net_spin_override is None or net_spin_override == 2):
            # Ni open-shell 3d^8 4s^2
            ni_bmap = {15: "SZ", 18: "SZP", 30: "DZ", 33: "DZP"}
            bname_ni = ni_bmap.get(len(basis))
            if bname_ni is not None:
                b_ni, _, _, _, _, _, C_core, C_val = solve_atomic_ni_rohf(basis_name=bname_ni)
                if len(b_ni) == len(basis):
                    l_v = np.array([f.l for f in basis])
                    m_v = np.array([f.m for f in basis])
                    inact_orbs: List[np.ndarray] = []
                    inact_masks: List[np.ndarray] = []
                    if core_embedding == "all_electron":
                        for c in range(C_core.shape[1]):
                            inact_orbs.append(C_core[:, c])
                            inact_masks.append(np.where(l_v == basis[int(np.argmax(np.abs(C_core[:, c])))].l)[0])
                    inact_orbs.extend([C_val[:, c] for c in range(4)])
                    inact_masks.extend([
                        np.where((l_v == 0) & (m_v == 0))[0],
                        np.where((l_v == 2) & (m_v == 2))[0],
                        np.where((l_v == 2) & (m_v == 1))[0],
                        np.where((l_v == 2) & (m_v == -1))[0],
                    ])
                    act_orbs = [C_val[:, 4], C_val[:, 5]]
                    act_masks = [
                        np.where((l_v == 2) & (m_v == 0))[0],
                        np.where((l_v == 2) & (m_v == -2))[0],
                    ]
                    roles = ["inactive"] * len(inact_orbs) + ["active"] * len(act_orbs)
                    _check_auto_cas_guardrail(
                        len(act_orbs),
                        2,
                        0,
                        allow_large_auto_cas=allow_large_auto_cas,
                        max_auto_cas_determinants=max_auto_cas_determinants,
                    )
                    return roles, inact_masks + act_masks, (2, 0), inact_orbs + act_orbs

        _, mo, _ = _solve_atomic_mean_field(basis, z0)
        n_core_shells = _core_shells_count(z0)
        nelec = z0 - charge - (2 * n_core_shells if core_embedding != "all_electron" else 0)
        if net_spin_override is not None and (abs(net_spin_override) % 2) == (nelec % 2):
            spin0 = net_spin_override
        else:
            spin0 = _ATOM_HUND_SPIN.get(z0, nelec % 2)
        na = (nelec + spin0) // 2
        nb = (nelec - spin0) // 2
        n_doubly = min(na, nb)
        n_singly = max(na, nb) - n_doubly
        offset_c = n_core_shells if core_embedding != "all_electron" else 0
        roles = ["inactive"] * n_doubly + ["active"] * n_singly
        masks = [np.arange(nao) for _ in range(n_doubly + n_singly)]
        x0 = [mo[:, offset_c + k] for k in range(n_doubly + n_singly)]
        nelec_atom = (n_singly, 0) if na >= nb else (0, n_singly)
        _check_auto_cas_guardrail(
            n_singly,
            nelec_atom[0],
            nelec_atom[1],
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
        )
        return roles, masks, nelec_atom, x0

    # Connectivity graph for domain & hybrid seed construction
    adj = build_connectivity_graph(active_atoms, tolerance=1.35)
    # Fallback nearest-neighbor links for stretched geometries (e.g. dissociation PES scans)
    if all(len(nb) == 0 for nb in adj) and n_atoms >= 2:
        for i in range(n_atoms):
            dists = [
                (float(np.linalg.norm(coords[i] - coords[j])), j)
                for j in range(n_atoms) if j != i
            ]
            dists.sort()
            adj[i] = [dists[0][1]]

    # Precompute atomic core MOs if all_electron keeps cores explicitly
    inact_orbs: List[np.ndarray] = []
    inact_masks: List[np.ndarray] = []
    act_orbs: List[np.ndarray] = []
    act_masks: List[np.ndarray] = []
    act_atoms_idx: List[int] = []

    def _p_vec(atom_idx: int, dvec: np.ndarray, idx_map: np.ndarray) -> np.ndarray:
        """Build Condon-Shortley p/hybrid unit vector on ``atom_idx`` pointing along ``dvec``.
        With Condon-Shortley (-1)^|m|: m=+1 -> -x, m=-1 -> -y, m=0 -> +z.
        """
        v = np.zeros(nao, dtype=float)
        du = dvec / max(float(np.linalg.norm(dvec)), 1e-12)
        signs = {1: -du[0], -1: -du[1], 0: du[2]}
        found_p = False
        # Prefer valence p shell (highest n with l=1)
        p_n = max((basis[k].n for k in idx_map if basis[k].l == 1), default=None)
        if p_n is not None:
            for k in idx_map:
                if basis[k].l == 1 and basis[k].n == p_n:
                    v[k] = signs.get(basis[k].m, 0.0)
                    found_p = True
        if not found_p:
            # Fallback to lowest s function
            s_idx = [k for k in idx_map if basis[k].l == 0]
            if s_idx:
                v[s_idx[-1]] = 1.0
        return v

    def _s_vec(idx_map: np.ndarray, shell_idx: int = -1) -> np.ndarray:
        v = np.zeros(nao, dtype=float)
        s_funcs = [k for k in idx_map if basis[k].l == 0]
        if s_funcs:
            v[s_funcs[shell_idx]] = 1.0
        else:
            v[idx_map[0]] = 1.0
        return v

    def _domain_for(atom_idx: int, partner_indices: Sequence[int]) -> np.ndarray:
        if domain_mode == "strict_1c":
            return idx_by_atom[atom_idx]
        if domain_mode == "delocalized":
            return np.arange(nao)
        if domain_mode == "custom":
            dom_ids = getattr(active_atoms[atom_idx], "orbital_domains", None)
            if dom_ids:
                id_to_i = {a.id: i for i, a in enumerate(active_atoms)}
                chosen: List[np.ndarray] = []
                for lst in dom_ids:
                    for aid in lst:
                        if aid in id_to_i:
                            chosen.append(idx_by_atom[id_to_i[aid]])
                if chosen:
                    return np.unique(np.concatenate(chosen))
        if domain_mode == "bond_local_h" and z_list[atom_idx] == 1:
            parts = [idx_by_atom[atom_idx]] + [idx_by_atom[j] for j in partner_indices]
            return np.unique(np.concatenate(parts))
        # Default bond_local (or bond_local_h on heavy centers)
        parts = [idx_by_atom[atom_idx]] + [idx_by_atom[j] for j in partner_indices]
        return np.unique(np.concatenate(parts))

    for i in range(n_atoms):
        zi = z_list[i]
        idxs = idx_by_atom[i]
        n_core_i = _core_shells_count(zi)
        n_val_i = zi - 2 * n_core_i
        nbs = adj[i]

        full_ao_mask = np.arange(nao)

        def _inact_mask(idxs_i: np.ndarray) -> np.ndarray:
            return full_ao_mask if domain_mode == "delocalized" else idxs_i

        # All-electron: insert explicit 1s/core orbitals as localized inactive
        if core_embedding == "all_electron" and n_core_i > 0:
            atom_stos = [basis[k] for k in idxs]
            _, mo_a, _ = _solve_atomic_mean_field(atom_stos, zi)
            for c_k in range(n_core_i):
                vec = np.zeros(nao, dtype=float)
                vec[idxs] = mo_a[:, c_k]
                inact_orbs.append(vec)
                inact_masks.append(_inact_mask(idxs))

        if zi <= 2:
            if n_val_i == 1:
                act_orbs.append(_s_vec(idxs, 0))
                act_masks.append(_domain_for(i, nbs))
                act_atoms_idx.append(i)
            elif n_val_i == 2:
                inact_orbs.append(_s_vec(idxs, 0))
                inact_masks.append(_inact_mask(idxs))
            continue

        if 21 <= zi <= 30:
            # First-row transition metal (3d/4s): build rotationally invariant local frame (e1, e2, u)
            # so 4 transverse 3d orbitals stay inactive and (4s, 3d_sigma) participate in active bonding.
            if nbs:
                u = coords[nbs[0]] - coords[i]
                u = u / max(float(np.linalg.norm(u)), 1e-12)
            else:
                u = np.array([0.0, 0.0, 1.0])
            trial = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            e1 = trial - np.dot(trial, u) * u
            e1 /= max(float(np.linalg.norm(e1)), 1e-12)
            e2 = np.cross(u, e1)
            e2 /= max(float(np.linalg.norm(e2)), 1e-12)

            # Rotate l=2 real spherical harmonics S_{2,m} into local (e1, e2, u) frame
            from phatpsy.embedding import real_spherical_harmonics

            theta_pts = np.array([0.4, 0.9, 1.4, 1.9, 2.5, 0.7, 1.2, 2.1, 1.6, 2.3])
            phi_pts = np.array([0.2, 1.1, 2.3, 3.4, 4.7, 5.5, 0.8, 2.9, 4.1, 5.1])
            pts_sph = np.column_stack([
                np.sin(theta_pts) * np.cos(phi_pts),
                np.sin(theta_pts) * np.sin(phi_pts),
                np.cos(theta_pts),
            ])
            R_loc = np.column_stack([e1, e2, u])  # glob = R_loc @ loc  => loc = pts_sph @ R_loc
            Yg = np.column_stack([real_spherical_harmonics(pts_sph, 2)[(2, m)] for m in (-2, -1, 0, 1, 2)])
            Yl = np.column_stack([real_spherical_harmonics(pts_sph @ R_loc, 2)[(2, m)] for m in (-2, -1, 0, 1, 2)])
            U_d, _, _, _ = np.linalg.lstsq(Yg, Yl, rcond=None)  # (5, 5): cols are m_loc in (-2,-1,0,+1,+2)

            m_order = (-2, -1, 0, 1, 2)
            d_vecs_loc: List[np.ndarray] = []
            d_n = min((basis[k].n for k in idxs if basis[k].l == 2), default=None)
            d_ao_by_m = {
                m: [k for k in idxs if basis[k].l == 2 and basis[k].m == m and basis[k].n == d_n]
                for m in m_order
            }
            for col_idx in range(5):
                v_d = np.zeros(nao, dtype=float)
                for row_idx, m_g in enumerate(m_order):
                    cands = d_ao_by_m[m_g]
                    if cands:
                        v_d[cands[0]] = U_d[row_idx, col_idx]
                d_vecs_loc.append(v_d)

            s_val_tm = _s_vec(idxs, -1)
            # Transverse local d orbitals: m_loc in (-2, -1, +1, +2) -> indices 0, 1, 3, 4; m_loc=0 -> idx 2
            trans_d = [d_vecs_loc[0], d_vecs_loc[1], d_vecs_loc[3], d_vecs_loc[4]]
            n_tm_atoms = sum(1 for z in z_list if 21 <= z <= 30)
            n_tm_inact = 0 if (n_tm_atoms == 1 and n_atoms <= 3) else max(0, min(4, (n_val_i - 2) // 2))
            for d_in in trans_d[:n_tm_inact]:
                inact_orbs.append(d_in)
                inact_masks.append(_inact_mask(idxs))
            dom_tm = _domain_for(i, nbs)
            for v_act in [s_val_tm, d_vecs_loc[2]] + trans_d[n_tm_inact:]:
                act_orbs.append(v_act)
                act_masks.append(dom_tm)
                act_atoms_idx.append(i)
            continue

        # Valence orbital partitioning for main-group elements (Li..Ne, Na..Ar)
        k_nb = len(nbs)
        if k_nb == 0:
            continue

        # Unit directions toward bonded neighbors
        u_vecs = [
            (coords[j] - coords[i]) / max(float(np.linalg.norm(coords[j] - coords[i])), 1e-12)
            for j in nbs
        ]
        # Construct local valence s and p basis
        # Pick highest-n s orbital (e.g. 2s in DZ/TZ) for valence hybridization
        n_val_s = max(basis[k].n for k in idxs if basis[k].l == 0)
        s_val = np.zeros(nao, dtype=float)
        s_candidates = [k for k in idxs if basis[k].l == 0 and basis[k].n == n_val_s]
        s_val[s_candidates[0]] = 1.0

        if k_nb == 1:
            j = nbs[0]
            zj = z_list[j]
            n_val_j = zj - 2 * _core_shells_count(zj)
            u = u_vecs[0]
            # Construct transverse perpendicular unit vectors e1, e2
            trial = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            e1 = trial - np.dot(trial, u) * u
            e1 /= max(float(np.linalg.norm(e1)), 1e-12)
            e2 = np.cross(u, e1)
            e2 /= max(float(np.linalg.norm(e2)), 1e-12)
            p_par = _p_vec(i, u, idxs)
            p_t1 = _p_vec(i, e1, idxs)
            p_t2 = _p_vec(i, e2, idxs)

            if n_val_i <= 3:  # Li, Be, B with single neighbor
                act_orbs.append(s_val)
                act_masks.append(_domain_for(i, nbs))
                act_atoms_idx.append(i)
            elif zj == 1 or n_val_i == 7:
                # Single sigma bond + 3 lone pairs (e.g. HF, F2)
                n_lp_i = (n_val_i - 1) // 2
                lps = [s_val - 0.35 * p_par, p_t1, p_t2][:n_lp_i]
                for lp in lps:
                    inact_orbs.append(lp)
                    inact_masks.append(_inact_mask(idxs))
                bond_orb = p_par + 0.45 * s_val
                act_orbs.append(bond_orb)
                act_masks.append(_domain_for(i, nbs))
                act_atoms_idx.append(i)
            elif n_val_i >= 6 and len(adj[j]) >= 3:
                # Terminal carbonyl/thione (=O, =S) bonded to sp2/polycoordinated center j:
                # 2 inactive lone pairs (outward sp + in-plane p) + 2 active (sigma + out-of-plane pi)
                inact_orbs.append(s_val - 0.55 * p_par)
                inact_masks.append(_inact_mask(idxs))
                j_other = [nb for nb in adj[j] if nb != i]
                if len(j_other) >= 2:
                    v1 = coords[j_other[0]] - coords[j]
                    v2 = coords[j_other[1]] - coords[j]
                    p_norm = np.cross(v1, v2)
                    p_norm = p_norm - np.dot(p_norm, u) * u
                    nrm_pn = float(np.linalg.norm(p_norm))
                    if nrm_pn > 1e-6:
                        e_oop = p_norm / nrm_pn
                        e_inp = np.cross(u, e_oop)
                        e_inp /= max(float(np.linalg.norm(e_inp)), 1e-12)
                    else:
                        e_inp, e_oop = e1, e2
                else:
                    e_inp, e_oop = e1, e2
                inact_orbs.append(_p_vec(i, e_inp, idxs))
                inact_masks.append(_inact_mask(idxs))
                dom = _domain_for(i, nbs)
                for vec in (s_val + 0.55 * p_par, _p_vec(i, e_oop, idxs)):
                    act_orbs.append(vec)
                    act_masks.append(dom)
                    act_atoms_idx.append(i)
            elif n_val_i >= 4 and n_val_j >= 4:
                # Multiple-bonded heavy-heavy pair (N2, CO, NO, O2, CN): 1 outward sp LP + 3 active (sig, px, py)
                inact_orbs.append(s_val - 0.55 * p_par)
                inact_masks.append(_inact_mask(idxs))
                dom = _domain_for(i, nbs)
                for vec in (s_val + 0.55 * p_par, p_t1, p_t2):
                    act_orbs.append(vec)
                    act_masks.append(dom)
                    act_atoms_idx.append(i)
            else:
                n_lp_i = max(0, (n_val_i - 1) // 2)
                for lp in [s_val - 0.35 * p_par, p_t1, p_t2][:n_lp_i]:
                    inact_orbs.append(lp)
                    inact_masks.append(_inact_mask(idxs))
                act_orbs.append(p_par + 0.4 * s_val)
                act_masks.append(_domain_for(i, nbs))
                act_atoms_idx.append(i)
        else:
            # Polyatomic center (k_nb >= 2, e.g. H2O, NH3, CH4, C2H4)
            u_sum = np.sum(u_vecs, axis=0)
            u_mean = u_sum / max(float(np.linalg.norm(u_sum)), 1e-12) if np.linalg.norm(u_sum) > 1e-6 else u_vecs[0]
            # Check planarity/collinearity
            in_plane_p = [_p_vec(i, u, idxs) for u in u_vecs]
            n_lp_i = max(0, (n_val_i - k_nb) // 2)
            # Build perpendicular direction(s) for lone pair / pi orbitals
            if len(u_vecs) >= 2:
                perp = np.cross(u_vecs[0], u_vecs[1])
                nrm_p = float(np.linalg.norm(perp))
                if nrm_p > 1e-6:
                    perp /= nrm_p
                else:
                    trial = np.array([1.0, 0.0, 0.0]) if abs(u_mean[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    perp = np.cross(u_mean, trial)
                    perp /= max(float(np.linalg.norm(perp)), 1e-12)
            else:
                perp = np.array([0.0, 0.0, 1.0])

            # Sigma bonding hybrids directed toward each neighbor j
            n_act_target = min(4 - n_lp_i, k_nb + (1 if k_nb == 3 and n_val_i == 4 and n_lp_i == 0 else 0))
            for nb_k, (j, u_j) in enumerate(zip(nbs, u_vecs)):
                hyb = 0.55 * s_val + _p_vec(i, u_j, idxs)
                act_orbs.append(hyb)
                act_masks.append(_domain_for(i, [j]))
                act_atoms_idx.append(i)

            if n_act_target > k_nb:
                # Out-of-plane pi orbital (e.g. sp2 carbon)
                act_orbs.append(_p_vec(i, perp, idxs))
                act_masks.append(_domain_for(i, nbs))
                act_atoms_idx.append(i)

            # Remaining lone pairs (H2O: 2 LPs; NH3: 1 LP)
            if n_lp_i >= 1:
                lp1 = s_val - 0.70 * _p_vec(i, u_mean, idxs)
                inact_orbs.append(lp1)
                inact_masks.append(_inact_mask(idxs))
            if n_lp_i >= 2:
                lp2 = _p_vec(i, perp, idxs)
                inact_orbs.append(lp2)
                inact_masks.append(_inact_mask(idxs))

    # Custom user orbital domains override if requested
    if domain_mode == "custom" and any(getattr(a, "orbital_domains", None) for a in active_atoms):
        id_to_i = {a.id: i for i, a in enumerate(active_atoms)}
        for k_orb, ia in enumerate(act_atoms_idx):
            dom_lists = getattr(active_atoms[ia], "orbital_domains", None)
            if dom_lists:
                merged = np.unique(np.concatenate([
                    idx_by_atom[id_to_i[aid]] for lst in dom_lists for aid in lst if aid in id_to_i
                ]))
                if merged.size > 0:
                    act_masks[k_orb] = merged

    # Electron count in the reduced AO model
    total_e = sum(z_list) - charge
    if core_embedding != "all_electron":
        total_e -= 2 * sum(_core_shells_count(z) for z in z_list)
    n_act_e = total_e - 2 * len(inact_orbs)
    if n_act_e < 0:
        raise ValueError(
            f"Negative active electron count ({n_act_e}) inferred for active geometry; check charge/active_atoms."
        )
    if net_spin_override is not None and (abs(net_spin_override) % 2) == (n_act_e % 2):
        spin_diff = net_spin_override
    else:
        spin_diff = n_act_e % 2
    na_act = (n_act_e + spin_diff) // 2
    nb_act = (n_act_e - spin_diff) // 2

    # Enforce determinant-count guardrail before orbital orthogonalization or CI allocation.
    _check_auto_cas_guardrail(
        len(act_orbs),
        int(na_act),
        int(nb_act),
        allow_large_auto_cas=allow_large_auto_cas,
        max_auto_cas_determinants=max_auto_cas_determinants,
    )

    # Ensure initial seeds are strictly inside their masks and linearly independent inside each mask
    roles = ["inactive"] * len(inact_orbs) + ["active"] * len(act_orbs)
    masks = inact_masks + act_masks
    all_orbs = inact_orbs + act_orbs
    cleaned: List[np.ndarray] = []
    for orb, m in zip(all_orbs, masks):
        v = np.zeros(nao, dtype=float)
        v[m] = orb[m]
        nrm = float(np.sqrt(max(float(v @ ints.S @ v), 1e-16)))
        v /= nrm
        cleaned.append(v)

    # Orthogonalize orbitals within identical masks (or sequentially across inactive+active)
    S = ints.S
    for k in range(len(cleaned)):
        v = cleaned[k].copy()
        for prev in cleaned[:k]:
            proj = float(prev @ S @ v)
            # Remove component along prev inside mask m
            m = masks[k]
            overlap_norm = float(prev[m] @ S[np.ix_(m, m)] @ prev[m])
            if abs(proj) > 0.85 and overlap_norm > 1e-6:
                v[m] -= (float(prev[m] @ S[np.ix_(m, m)] @ v[m]) / overlap_norm) * prev[m]
        nrm = float(np.sqrt(max(float(v @ S @ v), 1e-16)))
        cleaned[k] = v / nrm

    return roles, masks, (int(na_act), int(nb_act)), cleaned


_GENERAL_REGIME_ORDER: Tuple[str, ...] = ("strict_1c", "bond_local", "delocalized")


def _eval_masked_vb_casci_no_opt(model: MaskedVB, x0: np.ndarray):
    """Exact zero-iteration CASCI-over-seeds evaluation (Decision D1)."""
    from scipy.optimize import OptimizeResult

    u0_parts = model.pack_u(x0, normalize=True)
    x_norm = model.unpack_u(u0_parts)
    e_seed, _, g_u_proj, _, _ = model.projected_energy_and_grad(x_norm)
    g_flat = np.concatenate(g_u_proj) if g_u_proj else np.zeros(0, dtype=float)
    grad_inf = float(np.max(np.abs(g_flat))) if g_flat.size > 0 else 0.0
    return OptimizeResult(
        x=x_norm,
        fun=float(e_seed),
        seed_energy=float(e_seed),
        jac=g_flat,
        grad_norm_proj=float(grad_inf),
        success=True,
        stop_reason="casci_no_opt",
        nit=0,
        nfev=1,
        message="Zero-iteration CASCI evaluation over seed orbitals.",
    )


def _solve_general_regimes(
    active_atoms: Sequence[AtomConfig],
    ints: Union[AOIntegrals, EmbeddedAOIntegrals],
    core_embedding: str,
    net_spin_override: Optional[int],
    charge: int,
    maxiter: int,
    gtol: float,
    target_regime: Optional[str] = None,
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
    vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
    casci_no_opt: bool = False,
    allow_large_auto_cas: bool = False,
    max_auto_cas_determinants: int = DEFAULT_MAX_AUTO_CAS_DETERMINANTS,
) -> Tuple[Dict[str, float], Optional[Tuple[MaskedVB, List[str], List[np.ndarray], Tuple[int, int], Any]]]:
    """Evaluate strict_1c -> bond_local -> delocalized regimes with sequential warm-starting."""
    regime_energies: Dict[str, float] = {}
    selected = None
    prev_orbs: Optional[List[np.ndarray]] = None
    for reg_name in _GENERAL_REGIME_ORDER:
        roles_r, masks_r, nelec_r, x0_r = _build_general_vb_setup(
            active_atoms,
            ints,
            reg_name,
            core_embedding,
            net_spin_override,
            charge,
            vb_orbital_specs=vb_orbital_specs,
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
        )
        m_r = MaskedVB(ints, roles_r, masks_r, nelec_r)
        if prev_orbs is not None and len(prev_orbs) == len(masks_r) and np.asarray(prev_orbs).shape[1] == ints.nao:
            init_r = prev_orbs
        elif (
            reg_name == target_regime
            and warm_orbitals is not None
            and len(warm_orbitals) == len(masks_r)
            and np.asarray(warm_orbitals).shape[1] == ints.nao
        ):
            init_r = [np.asarray(w, dtype=float) for w in warm_orbitals]
        else:
            init_r = x0_r
        if casci_no_opt:
            opt_r = _eval_masked_vb_casci_no_opt(m_r, m_r.pack(init_r))
        else:
            opt_r = optimize_masked_vb(m_r, m_r.pack(init_r), maxiter=maxiter, gtol=gtol)
        prev_orbs = m_r.orbitals(opt_r.x)
        regime_energies[reg_name] = float(opt_r.fun)
        if reg_name == target_regime:
            selected = (m_r, roles_r, masks_r, nelec_r, opt_r)
    return regime_energies, selected


def _lowdin_atomic_charges(
    dm1_ao: np.ndarray,
    S: np.ndarray,
    atom_of: np.ndarray,
    z_eff_list: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(gross_elec_per_atom, net_charge_per_atom, gross_ao_pop)``."""
    w, v = np.linalg.eigh(S)
    keep = w > 1e-12
    S_half = v[:, keep] @ np.diag(np.sqrt(w[keep])) @ v[:, keep].T
    P_low = S_half @ dm1_ao @ S_half
    ao_pop = np.diag(P_low)
    n_atoms = len(z_eff_list)
    gross = np.array([float(np.sum(ao_pop[atom_of == ia])) for ia in range(n_atoms)], dtype=float)
    net = np.asarray(z_eff_list, dtype=float) - gross
    return gross, net, ao_pop


class LocalizedVBDriver:
    """First-principles Localized Valence Bond driver with active-site frozen embedding.

    Supports both ``method="localized_vb"`` (one-center / symmetry-adapted HL, PP, Covalent,
    or CAS VB) and ``method="masked_vb"`` (per-orbital domain-restricted CASSCF with
    ``strict_1c``, ``bond_local``, ``blyholder*``, ``delocalized``, or ``custom`` domains).
    """

    def __init__(self, quiet: bool = True):
        self.quiet = quiet

    @staticmethod
    def has_analytical_gradient(deck: CalculationDeck) -> bool:
        """Return True when exact variational analytical nuclear gradients are available for ``deck``."""
        ctrl = getattr(deck, "control", None)
        if ctrl is None:
            return False
        method = str(getattr(ctrl, "method", "phatpsy_scf") or "phatpsy_scf").strip().lower()
        if method not in ("localized_vb", "masked_vb"):
            return False
        integral_backend = str(getattr(ctrl, "integral_backend", "prolate") or "prolate").strip().lower()
        core_embedding = str(getattr(ctrl, "core_embedding", "unprojected_eri") or "unprojected_eri").strip().lower()
        vb_wavefunction = str(getattr(ctrl, "vb_wavefunction", "cas") or "cas").strip().lower()
        domain_mode = str(getattr(ctrl, "domain_mode", "bond_local") or "bond_local").strip().lower()
        if not bool(getattr(ctrl, "optimize_orbitals", True)) or int(getattr(ctrl, "max_cycles", 200)) == 0:
            return False
        if hasattr(deck, "has_super_cycle_spectators") and deck.has_super_cycle_spectators():
            return False
        if str(getattr(ctrl, "vb_ci_mode", "cas") or "cas").strip().lower() != "cas":
            return False
        if bool(getattr(ctrl, "vb_ci_state_average_degeneracy", False)):
            return False
        if str(getattr(ctrl, "entangled_bath", "none") or "none").strip().lower() != "none":
            return False
        if (
            integral_backend != "sto_ng"
            or core_embedding not in ("all_electron", "exact_backprojected")
            or vb_wavefunction != "cas"
        ):
            return False
        non_virt = [a for a in deck.geometry if not a.virtual]
        active_atoms = [a for a in non_virt if a.is_active]
        spectator_atoms = [a for a in non_virt if not a.is_active]
        if len(active_atoms) == 0:
            return False
        if spectator_atoms:
            env_embedding = str(getattr(ctrl, "environment_embedding", "exact_joint_pk") or "exact_joint_pk").strip().lower()
            if env_embedding != "exact_backprojected":
                return False
            proj_mode = str(getattr(ctrl, "spectator_projector_mode", "closed_shell") or "closed_shell").strip().lower()
            if proj_mode != "closed_shell":
                return False
        act_syms = [a.element.strip().capitalize() for a in active_atoms]
        if len(active_atoms) == 3 and act_syms == ["Ni", "C", "O"] and domain_mode.startswith("blyholder"):
            return False
        vb_specs = getattr(ctrl, "vb_orbital_specs", None)
        if len(active_atoms) == 2 and domain_mode == "strict_1c" and method == "localized_vb" and not vb_specs:
            return False
        return True

    def run_deck(
        self,
        deck: CalculationDeck,
        quiet: Optional[bool] = None,
        compare_regimes: bool = False,
        warm_orbitals: Optional[Sequence[np.ndarray]] = None,
        vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
        allow_large_auto_cas: Optional[bool] = None,
        max_auto_cas_determinants: Optional[int] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> CalculationState:
        """Execute a Localized VB or MaskedVB calculation on ``deck``."""
        ctrl = getattr(deck, "control", None)
        scan_sectors = getattr(ctrl, "spin_sector_scan", None)
        if scan_sectors:
            import copy

            candidates: List[Dict[str, Any]] = []
            sector_states: List[Tuple[Dict[str, Any], CalculationState]] = []
            for s2z in scan_sectors:
                dk_s = copy.deepcopy(deck)
                dk_s.control.spin_sector_scan = None
                dk_s.control.target_spin = int(s2z)
                dk_s.net_spin = int(s2z)
                st_s, _ = self._solve_deck_internal(
                    dk_s,
                    quiet=quiet,
                    compare_regimes=compare_regimes,
                    warm_orbitals=warm_orbitals,
                    return_grad_context=False,
                    vb_orbital_specs=vb_orbital_specs,
                    allow_large_auto_cas=allow_large_auto_cas,
                    max_auto_cas_determinants=max_auto_cas_determinants,
                    progress_callback=progress_callback,
                )
                entry = {
                    "net_spin": int(s2z),
                    "energy_ha": float(st_s["total_energy"]),
                    "converged": bool(st_s.get("converged", False)),
                    "stop_reason": str(st_s.get("stop_reason", "")),
                    "grad_norm": float(st_s.get("optimization_grad_norm", 0.0)),
                    "n_determinants": st_s.get("n_determinants"),
                    "shell_spin_moments": st_s.get("shell_spin_moments"),
                    "valence_config_weights": st_s.get("valence_config_weights"),
                    "entangled_bath": st_s.get("entangled_bath"),
                }
                candidates.append(entry)
                sector_states.append((entry, st_s))
            conv_pairs = [p for p in sector_states if p[0]["converged"]]
            pool = conv_pairs if conv_pairs else sector_states
            best_entry, best_state = min(
                pool,
                key=lambda p: (round(p[0]["energy_ha"], 10), p[0]["net_spin"]),
            )
            best_state["spin_sector_scan"] = {
                "candidates": candidates,
                "selected_net_spin": int(best_entry["net_spin"]),
                "selection_rule": "variational_min_energy",
            }
            return best_state

        state, _ = self._solve_deck_internal(
            deck,
            quiet=quiet,
            compare_regimes=compare_regimes,
            warm_orbitals=warm_orbitals,
            return_grad_context=False,
            vb_orbital_specs=vb_orbital_specs,
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
            progress_callback=progress_callback,
        )
        return state

    def _solve_deck_internal(
        self,
        deck: CalculationDeck,
        quiet: Optional[bool] = None,
        compare_regimes: bool = False,
        warm_orbitals: Optional[Sequence[np.ndarray]] = None,
        return_grad_context: bool = False,
        skip_koopmans: bool = False,
        vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
        allow_large_auto_cas: Optional[bool] = None,
        max_auto_cas_determinants: Optional[int] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[CalculationState, Optional[Dict[str, Any]]]:
        """Internal solver returning ``(state, grad_context_or_None)``."""
        is_quiet = self.quiet if quiet is None else quiet
        deck.ensure_atom_ids()
        deck.resolve_coordinates()
        ctrl = deck.control
        from phatpsy.mask_expansion import (
            build_bonded_adjacency,
            compute_lowdin_tail_weights,
            expand_masks_by_hops,
            identify_core_orbitals,
            resolve_effective_mask_hops,
        )
        eff_mask_hops = resolve_effective_mask_hops(
            getattr(ctrl, "mask_hops", None),
            mc_pdft_optimize_orbitals=bool(getattr(ctrl, "mc_pdft_optimize_orbitals", False)),
            pt2_orbital_feedback=bool(getattr(ctrl, "pt2_orbital_feedback", False)),
        )
        strict_masks_ref: Optional[List[np.ndarray]] = None
        is_core_flags_mh: Optional[List[bool]] = None
        tail_weights_info: Optional[Dict[str, Any]] = None
        elem_map = deck.resolve_elements()

        # Partition non-virtual atoms into Active (A) and Spectator (B)
        active_indices: List[int] = []
        spectator_indices: List[int] = []
        for idx, atom in enumerate(deck.geometry):
            if atom.virtual:
                continue
            if atom.is_active:
                active_indices.append(idx)
            else:
                spectator_indices.append(idx)

        if not active_indices:
            raise ValueError(
                "No active atoms found in geometry for LocalizedVB/MaskedVB calculation "
                "(all atoms are fixed/spectators or virtual). Mark at least one atom active=True."
            )

        active_atoms = [deck.geometry[i] for i in active_indices]
        spectator_atoms = [deck.geometry[i] for i in spectator_indices]

        # Resolve per-atom STO basis
        active_bases: List[List[STO]] = []
        active_basis_names: List[str] = []
        for a in active_atoms:
            stos, bname = _resolve_atom_stos(a, deck, elem_map)
            active_bases.append(stos)
            active_basis_names.append(bname)

        spec_bases: List[List[STO]] = []
        spec_basis_names: List[str] = []
        spec_envs: List[FrozenEnvironmentAtom] = []
        act_id_to_basis = {
            a.id: ab for a, ab in zip(active_atoms, active_bases) if a.id
        }
        from phatpsy.spectator_library_match import (
            SpectatorLibraryMatchError,
            is_library_ref,
            resolve_spectator_entry,
        )
        from phatpsy.spectator_library_store import SpectatorLibrary

        sc_basis_policy = str(getattr(ctrl, "super_cycle_basis_mismatch", "error") or "error").strip().lower()
        lib_mode = str(getattr(ctrl, "spectator_library", "off") or "off").strip()
        lib_mode_low = lib_mode.lower()
        lib_match_policy_ctrl = getattr(ctrl, "library_match_policy", None)
        lib_basis_mismatch_ctrl = str(getattr(ctrl, "library_basis_mismatch", "error") or "error").strip().lower()
        integral_backend = str(getattr(ctrl, "integral_backend", "prolate") or "prolate").strip().lower()
        sto_ng_k = int(getattr(ctrl, "sto_ng_primitives", 6))

        need_spec_lib = bool(
            spectator_atoms
            and (
                lib_mode_low != "off"
                or any(is_library_ref(getattr(b, "embedded_state", None)) for b in spectator_atoms)
            )
        )
        _ext_spec_lib = getattr(deck, "_spectator_library_override", None)
        _ext_spec_owner = getattr(deck, "_spectator_library_owner", None)
        _spec_lib: Optional[SpectatorLibrary] = None
        _owns_spec_lib = False
        library_resolutions: Dict[str, Dict[str, Any]] = {}
        library_resolved_hashes: Dict[str, str] = {}
        super_cycle_spec_indices: List[int] = []
        frozen_opt_out_indices: List[int] = []
        try:
            if need_spec_lib:
                if lib_mode_low in ("off", "auto") and _ext_spec_lib is not None:
                    _spec_lib = _ext_spec_lib
                    _owns_spec_lib = False
                elif lib_mode_low in ("off", "auto"):
                    _spec_lib = SpectatorLibrary.from_env()
                    _owns_spec_lib = True
                else:
                    _spec_lib = SpectatorLibrary.local(lib_mode)
                    _owns_spec_lib = True

            for s_idx, b in enumerate(spectator_atoms):
                g_idx_b = spectator_indices[s_idx]
                aid_b = str(b.id or f"{b.element}{g_idx_b + 1}")
                stos_b, bname_b = _resolve_atom_stos(b, deck, elem_map)
                sc_mode_b = deck.spectator_update_mode_for(b)
                if sc_mode_b == "super_cycle":
                    super_cycle_spec_indices.append(s_idx)
                elif sc_mode_b == "frozen_opt_out":
                    frozen_opt_out_indices.append(s_idx)
                if sc_mode_b == "super_cycle" and b.equivalent_to in act_id_to_basis:
                    from phatpsy.symmetry_ops import match_sto_bases

                    parent_stos = act_id_to_basis[b.equivalent_to]
                    if match_sto_bases(parent_stos, stos_b) is None and sc_basis_policy == "error":
                        raise ValueError(
                            f"Basis mismatch in super-cycle spectator '{b.id}' "
                            f"(basis={bname_b!r}, {len(stos_b)} AOs) equivalent_to "
                            f"'{b.equivalent_to}' ({len(parent_stos)} AOs). "
                            "control.super_cycle_basis_mismatch='error' is the default (R3). "
                            "Match the basis sets, mark the spectator fixed_state=True, or set "
                            "control.super_cycle_basis_mismatch: project for opt-in SVD S-projection."
                        )
                spec_bases.append(stos_b)
                spec_basis_names.append(bname_b)
                flip_b = deck.effective_spin_flip(b)
                role_b = "cycle0" if sc_mode_b == "super_cycle" else "frozen"
                has_lib_ref_b = is_library_ref(getattr(b, "embedded_state", None))
                entangled_bath_mode_early = str(getattr(ctrl, "entangled_bath", "none") or "none").strip().lower()
                z_b_int = int(round(float(_atomic_num(b))))
                if (
                    entangled_bath_mode_early == "oh_6orb"
                    and sc_mode_b == "super_cycle"
                    and not has_lib_ref_b
                    and getattr(b, "embedded_state", None) is None
                    and not getattr(b, "_embedded_state_path", None)
                    and 21 <= z_b_int <= 30
                ):
                    n_d_tot = max(0.0, min(10.0, float(z_b_int - 20)))
                    d_occ_sph = n_d_tot / 5.0
                    d_a_sph = min(1.0, n_d_tot / 5.0)
                    d_b_sph = max(0.0, (n_d_tot - 5.0) / 5.0)
                    C_core_s = spherical_atomic_rhf_orbitals(
                        float(z_b_int),
                        stos_b,
                        shell_occs_by_l={0: [2.0, 2.0, 2.0, 2.0], 1: [2.0, 2.0], 2: [d_occ_sph]},
                        return_occs={0: 3, 1: 2, 2: 0},
                    )
                    C_val_s = _spherical_tm_valence_orbitals(float(z_b_int), stos_b, 9)
                    if C_core_s.shape[1] == 9 and C_val_s.shape[1] >= 6:
                        C_all_s = np.hstack([C_core_s, C_val_s[:, :6]])
                        w_a_s = np.array([1.0] * 9 + [d_a_sph] * 5 + [1.0], dtype=float)
                        w_b_s = np.array([1.0] * 9 + [d_b_sph] * 5 + [1.0], dtype=float)
                        w_avg_s = 0.5 * (w_a_s + w_b_s)
                        env_iso = FrozenEnvironmentAtom(
                            z_nuc=float(z_b_int),
                            center=tuple(float(v) for v in b.xyz),
                            basis=list(stos_b),
                            C_occ=C_all_s,
                            occ_weights=w_avg_s,
                            C_occ_alpha=C_all_s,
                            occ_weights_alpha=w_a_s,
                            C_occ_beta=C_all_s,
                            occ_weights_beta=w_b_s,
                        )
                        if flip_b or b.spin == "down":
                            env_iso = env_iso.with_spin_flip(warn_zero_spin=False)
                        spec_envs.append(env_iso)
                        continue
                try_lib_auto_b = (
                    (not has_lib_ref_b)
                    and getattr(b, "embedded_state", None) is None
                    and not getattr(b, "_embedded_state_path", None)
                    and _spec_lib is not None
                    and lib_mode_low != "off"
                )
                if has_lib_ref_b or try_lib_auto_b:
                    assert _spec_lib is not None
                    ref_arg = b.embedded_state if has_lib_ref_b else {"library": "auto"}
                    try:
                        R_sym_b = deck.resolve_symmetry_matrix(b)
                        _resolve_kw: Dict[str, Any] = dict(
                            target_basis=stos_b,
                            target_center=(float(b.xyz[0]), float(b.xyz[1]), float(b.xyz[2])),
                            element=b.element,
                            basis_name=bname_b,
                            spin_flip=flip_b,
                            symmetry_matrix=R_sym_b,
                            role=role_b,
                            match_policy=lib_match_policy_ctrl,
                            basis_mismatch=lib_basis_mismatch_ctrl,
                            integral_backend=integral_backend,
                            sto_ng_primitives=sto_ng_k,
                            net_charge=float(getattr(b, "charge", 0.0)),
                        )
                        if _ext_spec_owner is not None:
                            _resolve_kw["owner_subject"] = _ext_spec_owner
                        env_b, match_res_b, _ = resolve_spectator_entry(
                            _spec_lib,
                            ref_arg,
                            **_resolve_kw,
                        )
                        import warnings as _warnings
                        for _lw in match_res_b.warnings:
                            _warnings.warn(_lw, UserWarning, stacklevel=2)
                        spec_envs.append(env_b)
                        library_resolutions[aid_b] = match_res_b.to_dict()
                        library_resolved_hashes[aid_b] = str(match_res_b.record.content_hash)
                        continue
                    except SpectatorLibraryMatchError:
                        if has_lib_ref_b:
                            raise
                use_rohf_b = (b.spin in ("up", "down")) or flip_b
                spec_envs.append(
                    _frozen_env_from_atom(
                        b,
                        stos_b,
                        bname_b,
                        spin_flip=flip_b,
                        use_atomic_rohf=use_rohf_b,
                    )
                )
        finally:
            if _spec_lib is not None and _owns_spec_lib:
                _spec_lib.close()
        run_super_cycle = len(super_cycle_spec_indices) > 0
        sc_polarization_warnings: List[str] = []
        if run_super_cycle:
            import warnings as _warnings
            sc_polarization_warnings = detect_polarization_bleed_warnings(deck)
            for _pw in sc_polarization_warnings:
                _warnings.warn(_pw, UserWarning, stacklevel=2)

        core_mode = getattr(ctrl, "core_embedding", "unprojected_eri")
        env_mode = getattr(ctrl, "environment_embedding", "exact_joint_pk")
        domain_mode = getattr(ctrl, "domain_mode", "bond_local")
        vb_wf = getattr(ctrl, "vb_wavefunction", "cas")
        eri_storage_req = str(getattr(ctrl, "eri_storage", "auto") or "auto").strip().lower()
        eri_limit_mb = float(getattr(ctrl, "eri_memory_limit_mb", 2048.0))
        scratch_dir_cfg = getattr(ctrl, "scratch_dir", None)
        vb_orbital_specs, active_space_source = resolve_vb_orbital_specs(deck, vb_orbital_specs)
        # Wire AtomConfig.valence_configs into LocalizedVBDriver when explicit vb_orbital_specs are omitted
        has_atom_valence_configs = any(
            getattr(a, "valence_configs", None) for a in active_atoms
        )
        if vb_orbital_specs is None and has_atom_valence_configs:
            if all(a.element.strip().capitalize() == "Ni" for a in active_atoms):
                inc_4p = any(
                    (c.p_electrons or 0) > 0
                    for a in active_atoms
                    for c in (getattr(a, "valence_configs", None) or [])
                )
                vb_orbital_specs = build_multi_config_ni_vb_specs(
                    deck,
                    domain_mode=domain_mode,
                    include_4p=inc_4p,
                    include_cores=(core_mode == "all_electron"),
                )
                active_space_source = "valence_configs"
            else:
                raise NotImplementedError(
                    "Automatic active-space generation from AtomConfig.valence_configs is currently "
                    "implemented for pure Ni clusters; provide explicit control.vb_orbital_specs for "
                    "other elements."
                )
        vb_ci_mode = str(getattr(ctrl, "vb_ci_mode", "cas") or "cas").strip().lower()
        sc_proj_mode = str(getattr(ctrl, "spectator_projector_mode", "closed_shell") or "closed_shell").strip().lower()
        sc_neut_guard = str(getattr(ctrl, "super_cycle_neutrality_guard", "warn") or "warn").strip().lower()
        entangled_bath_mode = str(getattr(ctrl, "entangled_bath", "none") or "none").strip().lower()
        entangled_bath_neutrality = bool(getattr(ctrl, "entangled_bath_neutrality", True))
        vb_ci_sa_deg = bool(getattr(ctrl, "vb_ci_state_average_degeneracy", False))
        vb_ci_deg_tol = float(getattr(ctrl, "vb_ci_degeneracy_tol_ha", 1.0e-5))
        vb_ci_sa_max_roots = int(getattr(ctrl, "vb_ci_state_average_max_roots", 8))
        sa_weights_ctrl = getattr(ctrl, "state_weights", None)
        if sa_weights_ctrl is not None:
            ci_solver_config: Optional[Dict[str, Any]] = {
                "mode": vb_ci_mode,
                "state_weights": [float(w) for w in sa_weights_ctrl],
                "fci_n_threads": getattr(ctrl, "fci_n_threads", None),
            }
        elif vb_ci_sa_deg and vb_ci_mode == "cas":
            ci_solver_config = {
                "mode": "cas",
                "state_average_degeneracy": True,
                "degeneracy_tol_ha": vb_ci_deg_tol,
                "state_average_max_roots": vb_ci_sa_max_roots,
            }
        else:
            ci_solver_config = None
        ci_orb_meta: Optional[Tuple[List[int], List[str], List[Dict[str, int]]]] = None
        if entangled_bath_mode != "none":
            if len(active_atoms) != 1:
                raise ValueError(
                    f"control.entangled_bath={entangled_bath_mode!r} requires exactly 1 active atom, "
                    f"got {len(active_atoms)}."
                )
            if not spectator_atoms:
                raise ValueError(
                    f"control.entangled_bath={entangled_bath_mode!r} requires at least 1 spectator atom."
                )
            if env_mode != "exact_backprojected":
                raise ValueError(
                    f"control.entangled_bath={entangled_bath_mode!r} requires "
                    f"control.environment_embedding='exact_backprojected', got {env_mode!r}."
                )
        eff_allow_large_auto_cas = (
            bool(getattr(ctrl, "allow_large_auto_cas", False))
            if allow_large_auto_cas is None
            else bool(allow_large_auto_cas)
        )
        raw_max_auto_dets = (
            getattr(ctrl, "max_auto_cas_determinants", DEFAULT_MAX_AUTO_CAS_DETERMINANTS)
            if max_auto_cas_determinants is None
            else max_auto_cas_determinants
        )
        if (
            isinstance(raw_max_auto_dets, bool)
            or not isinstance(raw_max_auto_dets, int)
            or int(raw_max_auto_dets) < 1
        ):
            raise ValueError(
                f"max_auto_cas_determinants must be a positive integer >= 1, got {raw_max_auto_dets!r}."
            )
        eff_max_auto_cas_dets = int(raw_max_auto_dets)
        optimize_orbitals = bool(getattr(ctrl, "optimize_orbitals", True))
        raw_max_cycles = int(getattr(ctrl, "max_cycles", 200))
        casci_no_opt = (not optimize_orbitals) or (raw_max_cycles == 0)
        maxiter = 0 if casci_no_opt else max(1, raw_max_cycles)
        grad_tol_override = getattr(ctrl, "vb_orbital_grad_tol", None)
        gtol_req = float(grad_tol_override) if grad_tol_override is not None else float(getattr(ctrl, "convergence", 1e-6))
        if return_grad_context:
            _gtol_cap = 1e-8 if (sa_weights_ctrl is not None and len(sa_weights_ctrl) > 1) else 1e-7
            gtol = max(1e-10, min(gtol_req, _gtol_cap))
        else:
            gtol = gtol_req

        # Check whether active region is the collinear C4v Ni + CO surface chemisorption motif
        act_syms = [a.element.strip().capitalize() for a in active_atoms]
        is_nico_motif = (
            len(active_atoms) == 3
            and act_syms == ["Ni", "C", "O"]
            and not vb_orbital_specs
            and all(abs(a.xyz[0] - active_atoms[0].xyz[0]) < 1e-7 and abs(a.xyz[1] - active_atoms[0].xyz[1]) < 1e-7 for a in active_atoms)
            and (active_atoms[2].xyz[2] > active_atoms[1].xyz[2] > active_atoms[0].xyz[2])
        )

        embedding_diag: Dict[str, Any] = {
            "core_embedding": core_mode,
            "environment_embedding": env_mode if spectator_atoms else "none",
            "spectator_update": getattr(ctrl, "spectator_update", "auto"),
            "spectator_projector_mode": sc_proj_mode,
            "super_cycle_basis_mismatch": getattr(ctrl, "super_cycle_basis_mismatch", "error"),
            "entangled_bath": entangled_bath_mode,
            "integral_backend": integral_backend,
            "n_active_atoms": len(active_atoms),
            "n_spectator_atoms": len(spectator_atoms),
        }
        if integral_backend == "sto_ng":
            embedding_diag["sto_ng_primitives"] = sto_ng_k
        frustration_notes = deck.detect_spin_frustration_notes()
        if frustration_notes:
            embedding_diag["spin_frustration_notes"] = frustration_notes

        pyscf_ctx: Optional[PySCFSTOContext] = None
        full_ints: Optional[Any] = None
        ab_ints: Optional[Any] = None
        pyscf_ctx_ab: Optional[PySCFSTOContext] = None
        C_env_all: Optional[np.ndarray] = None
        D_env_tot_ab: Optional[np.ndarray] = None
        env_spin_channels_ref: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [None]
        bath_ref: List[Optional[np.ndarray]] = [None]
        last_bath_info: List[Optional[Dict[str, Any]]] = [None]
        entangled_bath_diag: Optional[Dict[str, Any]] = None
        n_bath_active = 6 if entangled_bath_mode == "oh_6orb" else 0
        mc_pdft_functional_early = getattr(ctrl, "mc_pdft_functional", None) is not None
        n_act_ao = 0
        Xi_opt: Optional[np.ndarray] = None
        Xa_opt: Optional[np.ndarray] = None

        # ------------------------------------------------------------------
        # 1. Construct Active + Embedded AO Integrals
        # ------------------------------------------------------------------
        bare_S: Optional[np.ndarray] = None
        bare_T: Optional[np.ndarray] = None
        C_core_active = np.zeros((sum(len(b) for b in active_bases), 0), dtype=float)
        n_core_per_active = [0] * len(active_atoms)
        blyholder_decomp: Optional[Dict[str, Any]] = None
        regime_comparison: Optional[Dict[str, float]] = None
        c_val_ni_sub: Optional[np.ndarray] = None
        mol_bare_nico: Optional[EmbeddedAOIntegrals] = None
        uses_nico_pipeline = False

        if is_nico_motif and domain_mode.startswith("blyholder"):
            uses_nico_pipeline = True
            R_NiC = float(active_atoms[1].xyz[2] - active_atoms[0].xyz[2])
            R_CO = float(active_atoms[2].xyz[2] - active_atoms[1].xyz[2])
            co_b = active_basis_names[1]
            mol_bare, c_val_ni_sub = build_active_ni_co_integrals(
                R_NiC, R_CO, co_b, n_eta=20, n_phi=10, lmax=10
            )
            mol_bare_nico = mol_bare
            shift = np.asarray(active_atoms[0].xyz, dtype=float)
            shifted_basis = [
                STO((float(f.center[0] + shift[0]), float(f.center[1] + shift[1]), float(f.center[2] + shift[2])),
                    f.n, f.l, f.m, f.zeta, f.anorm)
                for f in mol_bare.basis
            ]
            mol_bare = EmbeddedAOIntegrals(
                shifted_basis, mol_bare.atom_of, mol_bare.S, mol_bare.h, mol_bare.eri, mol_bare.vnn,
                S_bare=mol_bare.S_bare, h_bare=mol_bare.h_bare, L_backproj=mol_bare.L_backproj,
            )

            if spectator_atoms and env_mode == "exact_joint_pk" and all(a.element.strip().capitalize() == "Ni" for a in spectator_atoms):
                # Separate surface-layer vs subsurface-layer Ni spectators relative to active Ni
                z_ni = float(active_atoms[0].xyz[2])
                surf_cands = [e for a, e in zip(spectator_atoms, spec_envs) if abs(a.xyz[2] - z_ni) < 1.5]
                sub_cands = [e for a, e in zip(spectator_atoms, spec_envs) if a.xyz[2] < z_ni - 1.5]
                surf_rep = surf_cands[0] if surf_cands else spec_envs[0]
                sub_rep = sub_cands[0] if sub_cands else spec_envs[-1]
                act_coords_t = [tuple(float(v) for v in a.xyz) for a in active_atoms]
                ints, lmin_ex, lmin_nv = embed_collinear_in_c4v_slab(
                    mol_bare,
                    [10.0, 6.0, 8.0],
                    act_coords_t,
                    surf_rep,
                    sub_rep,
                    n_eta=18,
                    n_phi=8,
                    lmax_exch=8,
                )
                embedding_diag["lmin_S_eff_exact"] = float(lmin_ex)
                embedding_diag["lmin_S_eff_naive"] = float(lmin_nv)
            elif spectator_atoms and env_mode == "model_potential":
                ints = embed_model_potential_spectators(
                    mol_bare,
                    [float(_atomic_num(a)) for a in active_atoms],
                    [tuple(float(v) for v in a.xyz) for a in active_atoms],
                    spec_envs,
                    spectator_model_potentials=_extract_spectator_model_potentials(spectator_atoms),
                )
            else:
                ints = mol_bare
            bare_S = ints.S
            full_active_basis = list(ints.basis)
        else:
            # General active integral path (STO-nG, 1-center, z-aligned 2-center, or multicenter prolate)
            full_active_basis = [f for b in active_bases for f in b]
            n_act_ao = len(full_active_basis)
            n_total_ao = n_act_ao + sum(len(b) for b in spec_bases)
            full_ints: Optional[Any] = None
            if integral_backend == "sto_ng":
                all_specs = [
                    (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
                    for a, b in zip(active_atoms, active_bases)
                ] + [
                    (float(_atomic_num(b)), tuple(float(v) for v in b.xyz), bb)
                    for b, bb in zip(spectator_atoms, spec_bases)
                ]
                if spectator_atoms and env_mode == "exact_backprojected":
                    ab_ints, pyscf_ctx_ab = sto_ng_ao_integrals(
                        all_specs,
                        n_prim=sto_ng_k,
                        return_pyscf_context=True,
                        build_eri=(n_total_ao <= 30),
                    )
                    all_ordered_atoms = list(active_atoms) + list(spectator_atoms)
                    pyscf_ctx_ab.fixed_atom_indices = tuple(
                        ia for ia, a_ord in enumerate(all_ordered_atoms) if bool(a_ord.fixed)
                    )
                    bare_S = ab_ints.S[:n_act_ao, :n_act_ao]
                    bare_T = ab_ints.T[:n_act_ao, :n_act_ao]
                else:
                    from phatpsy.eri_storage import resolve_eri_storage as _resolve_eri_storage

                    specs_mc = all_specs[: len(active_atoms)]
                    need_memmap_full = (
                        core_mode != "exact_backprojected"
                        and _resolve_eri_storage(n_act_ao, eri_storage_req, eri_limit_mb) == "memmap"
                    )
                    need_full_eri = bool(
                        n_act_ao <= 30
                        or (core_mode != "exact_backprojected" and (n_act_ao <= 90 or need_memmap_full))
                    )
                    full_ints, pyscf_ctx = sto_ng_ao_integrals(
                        specs_mc,
                        n_prim=sto_ng_k,
                        return_pyscf_context=True,
                        build_eri=need_full_eri,
                        eri_storage=eri_storage_req,
                        eri_memory_limit_mb=eri_limit_mb,
                        scratch_dir=scratch_dir_cfg,
                    )
                    pyscf_ctx.fixed_atom_indices = tuple(
                        ia for ia, a_ord in enumerate(active_atoms) if bool(a_ord.fixed)
                    )
                    bare_S = full_ints.S
                    bare_T = full_ints.T
            elif len(active_atoms) == 1:
                full_ints = _wrap_one_center(active_bases[0], float(_atomic_num(active_atoms[0])))
                bare_S = full_ints.S
                bare_T = full_ints.T
            elif len(active_atoms) == 2:
                rA = np.asarray(active_atoms[0].xyz, dtype=float)
                rB = np.asarray(active_atoms[1].xyz, dtype=float)
                dvec = rB - rA
                if abs(dvec[0]) < 1e-9 and abs(dvec[1]) < 1e-9 and abs(dvec[2]) > 1e-9:
                    full_ints = diatomic_ao_integrals(
                        active_bases[0],
                        active_bases[1],
                        float(_atomic_num(active_atoms[0])),
                        float(_atomic_num(active_atoms[1])),
                        n_eta=48,
                        lmax=24,
                    )
                else:
                    full_ints = molecular_ao_integrals(
                        [
                            (float(_atomic_num(active_atoms[0])), tuple(rA), active_bases[0]),
                            (float(_atomic_num(active_atoms[1])), tuple(rB), active_bases[1]),
                        ],
                        n_eta=36,
                        n_phi=18,
                        lmax=18,
                        mmax=4,
                    )
                bare_S = full_ints.S
                bare_T = full_ints.T
            else:
                specs_mc = [
                    (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
                    for a, b in zip(active_atoms, active_bases)
                ]
                full_ints = molecular_ao_integrals(specs_mc, n_eta=32, n_phi=16, lmax=16, mmax=4)
                bare_S = full_ints.S
                bare_T = full_ints.T

            # Build block-diagonal core MOs for active atoms if core_embedding != "all_electron"
            core_envs_for_diat: List[FrozenEnvironmentAtom] = []
            active_core_env_by_ia: Dict[int, FrozenEnvironmentAtom] = {}
            core_cols: List[np.ndarray] = []
            offset = 0
            for ia, (a, b_a) in enumerate(zip(active_atoms, active_bases)):
                z_a = _atomic_num(a)
                nc_a = _core_shells_count(z_a)
                if core_mode != "all_electron" and nc_a > 0:
                    n_core_per_active[ia] = nc_a
                    c_a = (float(a.xyz[0]), float(a.xyz[1]), float(a.xyz[2]))
                    f_env = FrozenEnvironmentAtom.from_atomic_rhf(float(z_a), c_a, b_a, n_occ=nc_a)
                    core_envs_for_diat.append(f_env)
                    active_core_env_by_ia[ia] = f_env
                    for ck in range(nc_a):
                        col = np.zeros(n_act_ao, dtype=float)
                        col[offset:offset + len(b_a)] = f_env.C_occ[:, ck]
                        core_cols.append(col)
                offset += len(b_a)

            if core_cols:
                C_core_active = np.column_stack(core_cols)

            if spectator_atoms and env_mode == "exact_backprojected" and ab_ints is None:
                all_specs = [
                    (float(_atomic_num(a)), tuple(float(v) for v in a.xyz), b)
                    for a, b in zip(active_atoms, active_bases)
                ] + [
                    (float(_atomic_num(b)), tuple(float(v) for v in b.xyz), bb)
                    for b, bb in zip(spectator_atoms, spec_bases)
                ]
                ab_ints = molecular_ao_integrals(all_specs, n_eta=32, n_phi=16, lmax=16, mmax=4)
                pyscf_ctx_ab = None

            env_grad_ref: List[Optional[Dict[str, Any]]] = [None]

            def _build_embedded_from_spec_envs(
                cur_spec_envs: List[FrozenEnvironmentAtom],
            ) -> Tuple[Any, Optional[np.ndarray], Optional[np.ndarray]]:
                _C_env_all: Optional[np.ndarray] = None
                _D_env_tot_ab: Optional[np.ndarray] = None
                env_grad_ref[0] = None
                if spectator_atoms and env_mode == "exact_joint_pk":
                    _ints = embed_polyatomic_in_environment(
                        full_ints,
                        [float(_atomic_num(a)) for a in active_atoms],
                        [tuple(float(v) for v in a.xyz) for a in active_atoms],
                        core_envs_for_diat + cur_spec_envs,
                        n_eta=32,
                        n_phi=16,
                        lmax_exch=12,
                    )
                    embedding_diag["env_core_energy_ha"] = float(_ints.vnn - full_ints.vnn)
                elif spectator_atoms and env_mode == "exact_backprojected":
                    n_total_ao_l = ab_ints.nao
                    active_idx = np.arange(n_act_ao, dtype=int)
                    has_spin_spec = any(se.has_spin_channels for se in cur_spec_envs)
                    has_weighted_spec = any(se.occ_weights is not None for se in cur_spec_envs)
                    use_smooth_pauli = sc_proj_mode == "core_smooth_pauli"
                    C_bath_use: Optional[np.ndarray] = None
                    if entangled_bath_mode == "oh_6orb":
                        if ab_ints is None:
                            raise ValueError("entangled_bath='oh_6orb' requires full A+B integrals.")
                        bath_res = build_oh_entangled_bath(
                            ab_ints,
                            n_act_ao,
                            active_bases[0],
                            float(_atomic_num(active_atoms[0])),
                            spec_bases,
                            cur_spec_envs,
                            C_core_active,
                            n_bath=6,
                            pyscf_ctx=pyscf_ctx_ab,
                            C_bath_ref=bath_ref[0],
                        )
                        C_bath_use = bath_res["C_bath"]
                        bath_ref[0] = C_bath_use
                        last_bath_info[0] = bath_res
                    if not has_spin_spec and not has_weighted_spec and not use_smooth_pauli and C_bath_use is None:
                        env_cols = []
                        for c_k in range(C_core_active.shape[1]):
                            v = np.zeros(n_total_ao_l, dtype=float)
                            v[:n_act_ao] = C_core_active[:, c_k]
                            env_cols.append(v)
                        spec_offset = n_act_ao
                        for sb, se in zip(spec_bases, cur_spec_envs):
                            nb_ao = len(sb)
                            for c_k in range(se.C_occ.shape[1]):
                                v = np.zeros(n_total_ao_l, dtype=float)
                                v[spec_offset:spec_offset + nb_ao] = se.C_occ[:, c_k]
                                env_cols.append(v)
                            spec_offset += nb_ao
                        _C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao_l, 0))
                        _ints = embed_from_full_integrals(
                            ab_ints,
                            _C_env_all,
                            active_ao_idx=active_idx,
                            mode="exact_backprojected",
                            pyscf_ctx=pyscf_ctx_ab,
                            eri_storage=eri_storage_req,
                            eri_memory_limit_mb=eri_limit_mb,
                            scratch_dir=scratch_dir_cfg,
                        )
                    elif has_spin_spec:
                        alpha_cols: List[np.ndarray] = []
                        alpha_w: List[float] = []
                        beta_cols: List[np.ndarray] = []
                        beta_w: List[float] = []
                        proj_cols: List[np.ndarray] = []
                        for c_k in range(C_core_active.shape[1]):
                            v = np.zeros(n_total_ao_l, dtype=float)
                            v[:n_act_ao] = C_core_active[:, c_k]
                            alpha_cols.append(v)
                            alpha_w.append(1.0)
                            beta_cols.append(v)
                            beta_w.append(1.0)
                            proj_cols.append(v)
                        spec_offset = n_act_ao
                        for sb, se in zip(spec_bases, cur_spec_envs):
                            nb_ao = len(sb)
                            Ca_s, wa_s, Cb_s, wb_s = se.spin_channels()
                            for c_k in range(Ca_s.shape[1]):
                                v = np.zeros(n_total_ao_l, dtype=float)
                                v[spec_offset:spec_offset + nb_ao] = Ca_s[:, c_k]
                                alpha_cols.append(v)
                                alpha_w.append(float(wa_s[c_k]))
                            for c_k in range(Cb_s.shape[1]):
                                v = np.zeros(n_total_ao_l, dtype=float)
                                v[spec_offset:spec_offset + nb_ao] = Cb_s[:, c_k]
                                beta_cols.append(v)
                                beta_w.append(float(wb_s[c_k]))
                            Cp_s = se.core_projector_orbitals() if use_smooth_pauli else se.closed_projector_orbitals()
                            for c_k in range(Cp_s.shape[1]):
                                v = np.zeros(n_total_ao_l, dtype=float)
                                v[spec_offset:spec_offset + nb_ao] = Cp_s[:, c_k]
                                proj_cols.append(v)
                            spec_offset += nb_ao
                        C_env_alpha = np.column_stack(alpha_cols) if alpha_cols else np.zeros((n_total_ao_l, 0))
                        w_env_alpha = np.asarray(alpha_w, dtype=float)
                        C_env_beta = np.column_stack(beta_cols) if beta_cols else np.zeros((n_total_ao_l, 0))
                        w_env_beta = np.asarray(beta_w, dtype=float)
                        C_env_proj = np.column_stack(proj_cols) if proj_cols else np.zeros((n_total_ao_l, 0))
                        _C_env_all = C_env_proj
                        D_env_a_ab, C_env_a_orth = _weighted_orth_density(ab_ints.S, C_env_alpha, w_env_alpha)
                        D_env_b_ab, C_env_b_orth = _weighted_orth_density(ab_ints.S, C_env_beta, w_env_beta)
                        w_a_kept = w_env_alpha[w_env_alpha > 1.0e-12]
                        w_b_kept = w_env_beta[w_env_beta > 1.0e-12]
                        if C_bath_use is None and (C_env_a_orth.shape[1] != w_a_kept.shape[0] or C_env_b_orth.shape[1] != w_b_kept.shape[0]):
                            raise RuntimeError(
                                "Spin-resolved environment Gram rank drop detected; cannot align orbital weights "
                                f"(alpha {C_env_a_orth.shape[1]} vs {w_a_kept.shape[0]}, "
                                f"beta {C_env_b_orth.shape[1]} vs {w_b_kept.shape[0]})."
                            )
                        if C_bath_use is None:
                            env_spin_channels_ref[0] = (C_env_a_orth, w_a_kept, C_env_b_orth, w_b_kept)
                        env_grad_ref[0] = (
                            {
                                "C_env_alpha": C_env_alpha,
                                "w_env_alpha": w_env_alpha,
                                "C_env_beta": C_env_beta,
                                "w_env_beta": w_env_beta,
                                "C_env_proj": C_env_proj,
                            }
                            if (not use_smooth_pauli and C_bath_use is None)
                            else None
                        )
                        _D_env_tot_ab = D_env_a_ab + D_env_b_ab
                        _ints = embed_from_full_integrals(
                            ab_ints,
                            C_env_proj,
                            active_ao_idx=active_idx,
                            mode="exact_backprojected",
                            pyscf_ctx=pyscf_ctx_ab,
                            C_env_alpha=C_env_alpha,
                            C_env_beta=C_env_beta,
                            occ_weights_alpha=w_env_alpha,
                            occ_weights_beta=w_env_beta,
                            C_env_proj=C_env_proj,
                            smooth_valence_pauli=use_smooth_pauli,
                            C_bath=C_bath_use,
                            eri_storage=eri_storage_req,
                            eri_memory_limit_mb=eri_limit_mb,
                            scratch_dir=scratch_dir_cfg,
                        )
                        _cb_orth = getattr(_ints, "C_bath_full", None)
                        if _cb_orth is not None and mc_pdft_functional_early:
                            _S_ab_sym = 0.5 * (ab_ints.S + ab_ints.S.T)
                            _ws_ab, _vs_ab = np.linalg.eigh(_S_ab_sym)
                            _ks_ab = _ws_ab > 1.0e-12
                            _S_ab_half = (_vs_ab[:, _ks_ab] * np.sqrt(_ws_ab[_ks_ab])[None, :]) @ _vs_ab[:, _ks_ab].T
                            _S_ab_mhalf = (_vs_ab[:, _ks_ab] * (_ws_ab[_ks_ab] ** -0.5)[None, :]) @ _vs_ab[:, _ks_ab].T
                            _Q_bath_ab = np.eye(n_total_ao_l, dtype=float) - _cb_orth @ (_cb_orth.T @ _S_ab_sym)

                            def _bath_proj_nat_channel(_D_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                                _Dp = _Q_bath_ab @ _D_raw @ _Q_bath_ab.T
                                _Dp = 0.5 * (_Dp + _Dp.T)
                                _Xp = 0.5 * (_S_ab_half @ _Dp @ _S_ab_half + (_S_ab_half @ _Dp @ _S_ab_half).T)
                                _wp, _up = np.linalg.eigh(_Xp)
                                _kp = _wp > 1.0e-10
                                if not np.any(_kp):
                                    return np.zeros((n_total_ao_l, 0), dtype=float), np.zeros(0, dtype=float)
                                _Cn = _S_ab_mhalf @ _up[:, _kp]
                                _wn = np.clip(_wp[_kp], 0.0, 1.0)
                                return _Cn, _wn

                            _Ca_nat_b, _wa_nat_b = _bath_proj_nat_channel(D_env_a_ab)
                            _Cb_nat_b, _wb_nat_b = _bath_proj_nat_channel(D_env_b_ab)
                            env_spin_channels_ref[0] = (_Ca_nat_b, _wa_nat_b, _Cb_nat_b, _wb_nat_b)
                            _D_env_tot_ab = (
                                (_Ca_nat_b * _wa_nat_b[None, :]) @ _Ca_nat_b.T
                                + (_Cb_nat_b * _wb_nat_b[None, :]) @ _Cb_nat_b.T
                            )
                        if C_bath_use is not None and _cb_orth is not None and _cb_orth.shape[1] > 0:
                            Q_b_v = np.eye(n_total_ao_l, dtype=float) - _cb_orth @ (_cb_orth.T @ ab_ints.S)
                            D_env_a_ab = 0.5 * (Q_b_v @ D_env_a_ab @ Q_b_v.T + (Q_b_v @ D_env_a_ab @ Q_b_v.T).T)
                            D_env_b_ab = 0.5 * (Q_b_v @ D_env_b_ab @ Q_b_v.T + (Q_b_v @ D_env_b_ab @ Q_b_v.T).T)
                            _D_env_tot_ab = D_env_a_ab + D_env_b_ab
                        embedding_diag["spin_resolved_spectators"] = True
                        embedding_diag["env_alpha_electrons"] = float(np.sum(D_env_a_ab * ab_ints.S))
                        embedding_diag["env_beta_electrons"] = float(np.sum(D_env_b_ab * ab_ints.S))
                        embedding_diag["env_total_electrons"] = float(np.sum(_D_env_tot_ab * ab_ints.S))
                        embedding_diag["spectator_projector_rank"] = int(C_env_proj.shape[1])
                        embedding_diag["h_spin_split_norm"] = (
                            float(np.linalg.norm(_ints.h_alpha - _ints.h_beta))
                            if getattr(_ints, "h_alpha", None) is not None
                            else 0.0
                        )
                    else:
                        env_cols = []
                        env_w = []
                        proj_cols = []
                        for c_k in range(C_core_active.shape[1]):
                            v = np.zeros(n_total_ao_l, dtype=float)
                            v[:n_act_ao] = C_core_active[:, c_k]
                            env_cols.append(v)
                            env_w.append(1.0)
                            proj_cols.append(v)
                        spec_offset = n_act_ao
                        for sb, se in zip(spec_bases, cur_spec_envs):
                            nb_ao = len(sb)
                            ws_s = (
                                np.asarray(se.occ_weights, dtype=float)
                                if se.occ_weights is not None
                                else np.ones(se.C_occ.shape[1], dtype=float)
                            )
                            for c_k in range(se.C_occ.shape[1]):
                                v = np.zeros(n_total_ao_l, dtype=float)
                                v[spec_offset:spec_offset + nb_ao] = se.C_occ[:, c_k]
                                env_cols.append(v)
                                env_w.append(float(ws_s[c_k]))
                                if (not use_smooth_pauli) and ws_s[c_k] >= 0.999:
                                    proj_cols.append(v)
                            if use_smooth_pauli:
                                Cp_s = se.core_projector_orbitals()
                                for c_k in range(Cp_s.shape[1]):
                                    v = np.zeros(n_total_ao_l, dtype=float)
                                    v[spec_offset:spec_offset + nb_ao] = Cp_s[:, c_k]
                                    proj_cols.append(v)
                            spec_offset += nb_ao
                        _C_env_all = np.column_stack(env_cols) if env_cols else np.zeros((n_total_ao_l, 0))
                        w_env_all = np.asarray(env_w, dtype=float)
                        C_env_proj = np.column_stack(proj_cols) if proj_cols else np.zeros((n_total_ao_l, 0))
                        D_env_half_ab, _ = _weighted_orth_density(ab_ints.S, _C_env_all, w_env_all)
                        _D_env_tot_ab = 2.0 * D_env_half_ab
                        env_grad_ref[0] = (
                            {
                                "C_env_alpha": _C_env_all,
                                "w_env_alpha": w_env_all,
                                "C_env_beta": _C_env_all,
                                "w_env_beta": w_env_all,
                                "C_env_proj": C_env_proj,
                            }
                            if (not use_smooth_pauli and C_bath_use is None)
                            else None
                        )
                        _ints = embed_from_full_integrals(
                            ab_ints,
                            _C_env_all,
                            active_ao_idx=active_idx,
                            mode="exact_backprojected",
                            pyscf_ctx=pyscf_ctx_ab,
                            occ_weights=w_env_all,
                            C_env_proj=C_env_proj,
                            smooth_valence_pauli=use_smooth_pauli,
                            C_bath=C_bath_use,
                            eri_storage=eri_storage_req,
                            eri_memory_limit_mb=eri_limit_mb,
                            scratch_dir=scratch_dir_cfg,
                        )
                        _cb_orth_avg = getattr(_ints, "C_bath_full", None)
                        if C_bath_use is not None and _cb_orth_avg is not None and _cb_orth_avg.shape[1] > 0:
                            Q_b_v = np.eye(n_total_ao_l, dtype=float) - _cb_orth_avg @ (_cb_orth_avg.T @ ab_ints.S)
                            D_env_half_ab = 0.5 * (Q_b_v @ D_env_half_ab @ Q_b_v.T + (Q_b_v @ D_env_half_ab @ Q_b_v.T).T)
                            _D_env_tot_ab = 2.0 * D_env_half_ab
                    embedding_diag["env_core_energy_ha"] = float(_ints.vnn - ab_ints.vnn)
                else:
                    if C_core_active.shape[1] > 0:
                        c_mode = "exact_backprojected" if core_mode == "exact_backprojected" else "unprojected_eri"
                        _ints = embed_from_full_integrals(
                            full_ints,
                            C_core_active,
                            mode=c_mode,
                            pyscf_ctx=pyscf_ctx,
                            eri_storage=eri_storage_req,
                            eri_memory_limit_mb=eri_limit_mb,
                            scratch_dir=scratch_dir_cfg,
                        )
                    else:
                        _ints = full_ints

                    if core_mode == "eri_free_2c":
                        eri_2c = _apply_eri_free_2c_restriction(_ints.eri, _ints.atom_of)
                        _ints = EmbeddedAOIntegrals(
                            _ints.basis, _ints.atom_of, _ints.S, _ints.h, eri_2c, _ints.vnn,
                            S_bare=getattr(_ints, "S_bare", None),
                            h_bare=getattr(_ints, "h_bare", None),
                            L_backproj=getattr(_ints, "L_backproj", None),
                        )

                    if spectator_atoms and env_mode == "model_potential":
                        prev_h = _ints.h.copy()
                        prev_vnn = float(_ints.vnn)
                        _ints = embed_model_potential_spectators(
                            _ints,
                            [float(_atomic_num(a)) for a in active_atoms],
                            [tuple(float(v) for v in a.xyz) for a in active_atoms],
                            cur_spec_envs,
                            spectator_model_potentials=_extract_spectator_model_potentials(spectator_atoms),
                        )
                        embedding_diag["spectator_model_potential_vnn"] = float(_ints.vnn - prev_vnn)
                        embedding_diag["spectator_model_potential_norm"] = float(np.linalg.norm(_ints.h - prev_h))
                        embedding_diag["env_core_energy_ha"] = float(_ints.vnn - prev_vnn)
                    else:
                        embedding_diag["env_core_energy_ha"] = (
                            float(_ints.vnn - full_ints.vnn) if C_core_active.shape[1] > 0 else 0.0
                        )
                return _ints, _C_env_all, _D_env_tot_ab

            import os as _os_prog
            import sys as _sys_prog
            import time as _time_prog

            _t_emb_init0 = _time_prog.perf_counter()
            if pyscf_ctx_ab is not None and run_super_cycle:
                pyscf_ctx_ab._cache_memmap_eri_L = True
            ints, C_env_all, D_env_tot_ab = _build_embedded_from_spec_envs(spec_envs)
            _t_emb_init = _time_prog.perf_counter() - _t_emb_init0
            if spectator_atoms and env_mode == "exact_joint_pk":
                pyscf_ctx = None
            if _os_prog.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                _ch = int(getattr(pyscf_ctx_ab, "_eri_L_cache_hits", 0)) if pyscf_ctx_ab is not None else 0
                _cm = int(getattr(pyscf_ctx_ab, "_eri_L_cache_misses", 0)) if pyscf_ctx_ab is not None else 0
                print(
                    f"[embedding] initial build done (t={_t_emb_init:.2f}s, nao_eff={ints.nao}, cache={_ch}h/{_cm}m)",
                    file=_sys_prog.stderr,
                    flush=True,
                )

        embedding_diag["lmin_S_eff"] = float(np.min(np.linalg.eigvalsh(ints.S)))
        embedding_diag["eri_storage"] = str(getattr(ints, "eri_storage_mode", "memory"))
        if getattr(ints, "eri_store", None) is not None:
            embedding_diag["eri_disk_mb"] = float(ints.eri_store.disk_mb)
        if pyscf_ctx_ab is not None:
            embedding_diag["eri_L_cache_hits"] = int(getattr(pyscf_ctx_ab, "_eri_L_cache_hits", 0))
            embedding_diag["eri_L_cache_misses"] = int(getattr(pyscf_ctx_ab, "_eri_L_cache_misses", 0))

        # ------------------------------------------------------------------
        # 2. Wavefunction Build & Optimization
        # ------------------------------------------------------------------
        warm = warm_orbitals if warm_orbitals is not None else getattr(deck, "_vb_restart_orbitals", None)
        method_name = getattr(ctrl, "method", "masked_vb")
        used_localized_vb_model = False

        active_charge = int(round(sum(float(getattr(a, "charge", 0.0)) for a in active_atoms)))
        spin_override = (
            int(ctrl.target_spin)
            if getattr(ctrl, "target_spin", None) is not None
            else (
                deck.physical_net_spin if deck.physical_net_spin is not None else (
                    deck.net_spin if deck.net_spin != 0 else None
                )
            )
        )

        # One-center strict HL / PP / Covalent / CAS model on collinear diatomics when requested
        def _specs_are_strict_1c(specs_list: Optional[Sequence[Dict[str, Any]]]) -> bool:
            if not specs_list:
                return True
            for spec in specs_list:
                if not isinstance(spec, dict):
                    return False
                raw_atoms = spec.get("atoms", spec.get("domain_atoms", []))
                if isinstance(raw_atoms, (str, int)):
                    raw_atoms = [raw_atoms]
                if len(raw_atoms) != 1:
                    return False
            return True

        can_use_diatomic_1c_model = (
            len(active_atoms) == 2
            and not spectator_atoms
            and sa_weights_ctrl is None
            and domain_mode == "strict_1c"
            and _specs_are_strict_1c(vb_orbital_specs)
            and (vb_wf in ("covalent", "pp", "hl") or (method_name == "localized_vb" and vb_wf == "cas"))
            and isinstance(ints, (AOIntegrals, EmbeddedAOIntegrals, MolecularAOIntegrals))
            and abs(active_atoms[0].xyz[0] - active_atoms[1].xyz[0]) < 1e-9
            and abs(active_atoms[0].xyz[1] - active_atoms[1].xyz[1]) < 1e-9
            and abs(active_atoms[1].xyz[2] - active_atoms[0].xyz[2]) > 1e-9
            and all(_atomic_num(a) in (1, 3, 5, 6, 7, 8, 9) for a in active_atoms)
        )

        if uses_nico_pipeline:
            if vb_wf != "cas":
                raise NotImplementedError(
                    f"vb_wavefunction={vb_wf!r} is not supported on MaskedVB (Decision B1); "
                    f"only 'cas' is supported on MaskedVB ('pp', 'covalent', and 'hl' are "
                    f"supported only on the 1c diatomic LocalizedVBModel path)."
                )
            # Build Blyholder regime (warm-started r0 -> r1 -> r2 as in Stage 11)
            maxiter_r = maxiter
            gtol_r = gtol
            if compare_regimes:
                active_space_info = _log_resolved_active_space(
                    ["inactive"] * 11 + ["active"] * 2,
                    (2, 0),
                    active_space_source,
                    is_quiet=is_quiet,
                )
                regime_energies: Dict[str, float] = {}
                final_res_tuple = None
                prev_orbs = None
                for reg_name in ("blyholder_r0", "blyholder_r1", "blyholder_r2"):
                    roles_r, masks_r, nelec_r, x0_orbs_r = _build_nico_blyholder_setup(
                        ints, c_val_ni_sub, reg_name, mol_bare_for_co=mol_bare_nico
                    )
                    m_r = MaskedVB(ints, roles_r, masks_r, nelec_r)
                    init_orbs = prev_orbs if prev_orbs is not None else x0_orbs_r
                    if casci_no_opt:
                        opt_r = _eval_masked_vb_casci_no_opt(m_r, m_r.pack(init_orbs))
                    else:
                        opt_r = optimize_masked_vb(m_r, m_r.pack(init_orbs), maxiter=maxiter_r, gtol=gtol_r)
                    prev_orbs = m_r.orbitals(opt_r.x)
                    regime_energies[reg_name] = float(opt_r.fun)
                    if reg_name == domain_mode or (domain_mode == "blyholder" and reg_name == "blyholder_r2"):
                        final_res_tuple = (m_r, roles_r, masks_r, nelec_r, opt_r)
                if final_res_tuple is None:
                    final_res_tuple = (m_r, roles_r, masks_r, nelec_r, opt_r)
                model, roles, masks, nelec_act, opt_res = final_res_tuple
                regime_comparison = dict(regime_energies)
                e0 = regime_energies["blyholder_r0"]
                e1 = regime_energies["blyholder_r1"]
                e2 = regime_energies["blyholder_r2"]
                d_ct = (e2 - e0) * HARTREE_TO_EV
                d_sig = (e1 - e0) * HARTREE_TO_EV
                d_pi = (e2 - e1) * HARTREE_TO_EV
                blyholder_decomp = {
                    "e_r0_hartree": e0,
                    "e_r1_hartree": e1,
                    "e_r2_hartree": e2,
                    "delta_e_ct_ev": float(d_ct),
                    "delta_e_sigma_ev": float(d_sig),
                    "delta_e_pi_ev": float(d_pi),
                    "pi_share": float(abs(d_pi) / max(abs(d_ct), 1e-12)),
                }
            else:
                roles, masks, nelec_act, x0_orbs = _build_nico_blyholder_setup(
                    ints, c_val_ni_sub, domain_mode, mol_bare_for_co=mol_bare_nico
                )
                active_space_info = _log_resolved_active_space(
                    roles,
                    nelec_act,
                    active_space_source,
                    is_quiet=is_quiet,
                )
                model = MaskedVB(ints, roles, masks, nelec_act)
                if warm is not None and len(warm) == len(masks) and warm[0].shape[0] == ints.nao:
                    x0 = model.pack([np.asarray(w, dtype=float) for w in warm])
                else:
                    x0 = model.pack(x0_orbs)
                if casci_no_opt:
                    opt_res = _eval_masked_vb_casci_no_opt(model, x0)
                else:
                    opt_res = optimize_masked_vb(model, x0, maxiter=maxiter_r, gtol=gtol_r)
        elif can_use_diatomic_1c_model:
            # Build LocalizedVBModel for HL/PP/Covalent or 1c CAS on z-aligned diatomics
            # Infer orbital roles from general builder on same geometry and convert to OrbitalSpec
            roles_g, _, nelec_g, x0_g = _build_general_vb_setup(
                active_atoms,
                ints,
                "strict_1c",
                core_mode,
                spin_override,
                active_charge,
                vb_orbital_specs=vb_orbital_specs,
                sto_ng_primitives=sto_ng_k,
                allow_large_auto_cas=eff_allow_large_auto_cas,
                max_auto_cas_determinants=eff_max_auto_cas_dets,
            )
            # Build OrbitalSpecs directly using atom_of & m quantum numbers.
            # When explicit single-atom vb_orbital_specs are supplied without
            # symmetry labels, assign canonical collinear-diatomic symmetries
            # (prioritizing sigma for the first active bond pair, then pi_x/pi_y)
            # and build clean 1-center h-eigenvalue seeds inside each (atom, sym)
            # block so paired active orbitals always share an irrep.
            specs: List[OrbitalSpec] = []
            x0_mapped: List[np.ndarray] = []
            if vb_orbital_specs:
                id_to_idx_1c: Dict[str, int] = {}
                for idx_a, atom_a in enumerate(active_atoms):
                    if atom_a.id:
                        id_to_idx_1c[str(atom_a.id)] = idx_a
                    id_to_idx_1c.setdefault(f"{atom_a.element.strip().capitalize()}{idx_a + 1}", idx_a)

                spec_atoms: List[int] = []
                spec_roles: List[str] = []
                spec_syms_explicit: List[Optional[str]] = []
                for spec_d in vb_orbital_specs:
                    r_str = str(spec_d.get("role", "active")).strip().lower()
                    raw_a = spec_d.get("atoms", spec_d.get("domain_atoms", []))
                    if isinstance(raw_a, (str, int)):
                        raw_a = [raw_a]
                    ref_a = raw_a[0]
                    ia = int(ref_a) if isinstance(ref_a, (int, np.integer)) else id_to_idx_1c[str(ref_a)]
                    spec_atoms.append(ia)
                    spec_roles.append(r_str)
                    sym_opt = spec_d.get("sym")
                    spec_syms_explicit.append(str(sym_opt).strip().lower() if sym_opt else None)

                # Assign active symmetries first so opposite-atom pairs match irreps:
                # 1st pair -> sigma, 2nd -> pi_x, 3rd -> pi_y, then sigma...
                pair_sym_cycle = ("sigma", "pi_x", "pi_y")
                assigned_syms: List[Optional[str]] = list(spec_syms_explicit)
                for ia in (0, 1):
                    act_indices = [i for i, (a_i, r_i) in enumerate(zip(spec_atoms, spec_roles)) if a_i == ia and r_i != "inactive"]
                    used_cycle_idx = 0
                    for idx_s in act_indices:
                        if assigned_syms[idx_s] is None:
                            assigned_syms[idx_s] = pair_sym_cycle[used_cycle_idx % len(pair_sym_cycle)]
                            used_cycle_idx += 1

                    # Assign inactive symmetries using standard atomic shell filling
                    # (1s->sigma, 2s->sigma, 2p->pi_x, pi_y, sigma; respecting already-used active sigma/pi)
                    inact_indices = [i for i, (a_i, r_i) in enumerate(zip(spec_atoms, spec_roles)) if a_i == ia and r_i == "inactive"]
                    n_inact_ia = len(inact_indices)
                    n_act_sigma = sum(1 for i in act_indices if assigned_syms[i] == "sigma")
                    # Available symmetry masks on this atom
                    has_pi = len(symmetry_mask(ints, ia, "pi_x")) > 0 and len(symmetry_mask(ints, ia, "pi_y")) > 0
                    inact_plan: List[str] = []
                    # Core + valence s shells are sigma (1 for H/He/Li/Be, 2 for B..Ne, 3 for Na..Ar)
                    z_ia = _atomic_num(active_atoms[ia])
                    n_s_shells = 1 if z_ia <= 4 else (2 if z_ia <= 10 else 3)
                    for _ in range(min(n_inact_ia, n_s_shells)):
                        inact_plan.append("sigma")
                    rem = n_inact_ia - len(inact_plan)
                    if rem > 0 and has_pi:
                        # Fill lone-pair pi_x, pi_y before extra inactive sigma when an active sigma exists
                        fill_order = ("pi_x", "pi_y", "sigma") if n_act_sigma > 0 else ("sigma", "pi_x", "pi_y")
                        for k_rem in range(rem):
                            inact_plan.append(fill_order[k_rem % len(fill_order)])
                    else:
                        inact_plan.extend(["sigma"] * rem)
                    for idx_s, sym_s in zip(inact_indices, inact_plan):
                        if assigned_syms[idx_s] is None:
                            assigned_syms[idx_s] = sym_s

                # Build clean 1-center h-eigenvector seeds per (atom, sym) block
                block_evecs: Dict[Tuple[int, str], np.ndarray] = {}
                block_cursor: Dict[Tuple[int, str], int] = {}
                for ia in (0, 1):
                    for sym_s in ("sigma", "pi_x", "pi_y"):
                        m_idx = symmetry_mask(ints, ia, sym_s)
                        if len(m_idx) == 0:
                            continue
                        S_b = 0.5 * (ints.S[np.ix_(m_idx, m_idx)] + ints.S[np.ix_(m_idx, m_idx)].T)
                        h_b = 0.5 * (ints.h[np.ix_(m_idx, m_idx)] + ints.h[np.ix_(m_idx, m_idx)].T)
                        w_s_b, v_s_b = np.linalg.eigh(S_b)
                        keep_b = w_s_b > 1e-10
                        X_b = v_s_b[:, keep_b] / np.sqrt(w_s_b[keep_b])
                        _, c_orth = np.linalg.eigh(X_b.T @ h_b @ X_b)
                        C_b = X_b @ c_orth
                        block_evecs[(ia, sym_s)] = C_b
                        block_cursor[(ia, sym_s)] = 0

                # Inactive orbitals take the lowest 1-center eigenvectors first, then active
                order_indices = (
                    [i for i, r_i in enumerate(spec_roles) if r_i == "inactive"]
                    + [i for i, r_i in enumerate(spec_roles) if r_i != "inactive"]
                )
                seeds_by_spec: List[Optional[np.ndarray]] = [None] * len(spec_roles)
                for idx_s in order_indices:
                    ia = spec_atoms[idx_s]
                    sym_s = assigned_syms[idx_s] or "sigma"
                    m_idx = symmetry_mask(ints, ia, sym_s)
                    C_b = block_evecs[(ia, sym_s)]
                    col_k = min(block_cursor[(ia, sym_s)], C_b.shape[1] - 1)
                    block_cursor[(ia, sym_s)] += 1
                    vec = np.zeros(ints.nao, dtype=float)
                    vec[m_idx] = C_b[:, col_k]
                    seeds_by_spec[idx_s] = vec

                for ia, r_str, sym_s, vec in zip(spec_atoms, spec_roles, assigned_syms, seeds_by_spec):
                    sym_final = sym_s or "sigma"
                    if r_str == "inactive":
                        specs.append(OrbitalSpec(ia, sym_final, "inactive"))
                    else:
                        specs.append(OrbitalSpec(ia, sym_final, "pair-a", pair=0))
                    x0_mapped.append(vec if vec is not None else np.zeros(ints.nao, dtype=float))
            else:
                for r_str, vec in zip(roles_g, x0_g):
                    dom_ao = int(np.argmax(np.abs(vec)))
                    ia = int(ints.atom_of[dom_ao])
                    m_val = int(ints.basis[dom_ao].m)
                    sym_str = "sigma" if m_val == 0 else ("pi_x" if m_val == 1 else "pi_y")
                    if r_str == "inactive":
                        specs.append(OrbitalSpec(ia, sym_str, "inactive"))
                    else:
                        specs.append(OrbitalSpec(ia, sym_str, "pair-a", pair=0))
                    x0_mapped.append(vec)
            # Only use LocalizedVBModel directly if all active electrons match 1 electron per active spec
            act_idx_specs = [i for i, s in enumerate(specs) if s.role != "inactive"]
            if len(act_idx_specs) == sum(nelec_g) and nelec_g[0] == nelec_g[1] and len(act_idx_specs) % 2 == 0:
                used_localized_vb_model = True
                # Pair active orbitals across opposite atoms (or sequentially if unequal counts)
                specs_a = [i for i in act_idx_specs if specs[i].atom == 0]
                specs_b = [i for i in act_idx_specs if specs[i].atom == 1]
                if len(specs_a) == len(specs_b):
                    for pair_id, (ia_s, ib_s) in enumerate(zip(specs_a, specs_b)):
                        specs[ia_s].role = "pair-a"
                        specs[ia_s].pair = pair_id
                        specs[ib_s].role = "pair-b"
                        specs[ib_s].pair = pair_id
                else:
                    pair_id = 0
                    for p_idx in range(0, len(act_idx_specs), 2):
                        specs[act_idx_specs[p_idx]].role = "pair-a"
                        specs[act_idx_specs[p_idx]].pair = pair_id
                        specs[act_idx_specs[p_idx + 1]].role = "pair-b"
                        specs[act_idx_specs[p_idx + 1]].pair = pair_id
                        pair_id += 1
                lvb_method = "pp" if vb_wf == "hl" else vb_wf
                inact_syms_0 = [(s.sym, s.pair) for s in specs if s.atom == 0 and s.role == "inactive"]
                inact_syms_1 = [(s.sym, s.pair) for s in specs if s.atom == 1 and s.role == "inactive"]
                basis_sig_0 = [(f.n, f.l, f.m, round(float(f.zeta), 10)) for f in active_bases[0]]
                basis_sig_1 = [(f.n, f.l, f.m, round(float(f.zeta), 10)) for f in active_bases[1]]
                nA_ao = int(np.sum(ints.atom_of == 0))
                nB_ao = int(np.sum(ints.atom_of == 1))
                use_mirror = (
                    len(active_atoms) == 2
                    and active_atoms[0].element == active_atoms[1].element
                    and basis_sig_0 == basis_sig_1
                    and nA_ao == nB_ao
                    and nA_ao + nB_ao == ints.nao
                    and abs(getattr(active_atoms[0], "charge", 0.0) - getattr(active_atoms[1], "charge", 0.0)) < 1e-9
                    and inact_syms_0 == inact_syms_1
                    and len(inact_syms_0) == len(set(inact_syms_0))
                    and len(specs_a) == len(specs_b)
                    and [(specs[ia_s].sym, specs[ia_s].pair) for ia_s in specs_a]
                    == [(specs[ib_s].sym, specs[ib_s].pair) for ib_s in specs_b]
                    and not spectator_atoms
                )
                active_space_info = _log_resolved_active_space(
                    ["inactive" if s.role == "inactive" else "active" for s in specs],
                    nelec_g,
                    active_space_source,
                    is_quiet=is_quiet,
                )
                model_lvb = LocalizedVBModel(ints, specs, mirror=use_mirror, method=lvb_method)
                if warm is not None and len(warm) == len(specs) and warm[0].shape[0] == ints.nao:
                    x0 = model_lvb.pack([np.asarray(w, dtype=float) for w in warm])
                else:
                    x0 = model_lvb.pack(x0_mapped)
                seed_energy_lvb = float(model_lvb.energy(x0))
                opt_res = optimize_localized_vb(model_lvb, x0, maxiter=min(maxiter, 500), gtol=gtol,
                                                analytic=(lvb_method == "cas"))
                opt_res.seed_energy = seed_energy_lvb
                orbs_conv = model_lvb.orbitals(opt_res.x)
                roles = ["inactive" if s.role == "inactive" else "active" for s in specs]
                masks = [symmetry_mask(ints, s.atom, s.sym) for s in specs]
                nelec_act = nelec_g
                inact_cols = [o for o, s in zip(orbs_conv, specs) if s.role == "inactive"]
                act_cols = [o for o, s in zip(orbs_conv, specs) if s.role != "inactive"]
                Xi = np.column_stack(inact_cols) if inact_cols else np.zeros((ints.nao, 0))
                Xa = np.column_stack(act_cols) if act_cols else np.zeros((ints.nao, 0))
                if lvb_method == "cas":
                    rdm_info = cas_rdm1_and_natural_orbitals(Xi, Xa, ints, nelec_act)
                else:
                    # Evaluate nonorthogonal determinant CI weights + AO 1-RDM
                    dets = (
                        pp_determinants(Xi, [(o_a, o_b) for o_a, o_b in [
                            (next(o for o, s in zip(orbs_conv, specs) if s.role == "pair-a" and s.pair == k),
                             next(o for o, s in zip(orbs_conv, specs) if s.role == "pair-b" and s.pair == k))
                            for k in range(len(act_cols) // 2)
                        ]])
                        if vb_wf in ("pp", "hl")
                        else covalent_determinants(Xi, act_cols)
                    )
                    _, Smat, Hmat = expectation(dets, ints)
                    w_s, v_s = np.linalg.eigh(Smat)
                    keep = w_s > 1e-10 * max(float(w_s.max()), 1.0)
                    X_ci = v_s[:, keep] / np.sqrt(w_s[keep])
                    evals_ci, evecs_ci = np.linalg.eigh(X_ci.T @ Hmat @ X_ci)
                    ci_vec = X_ci @ evecs_ci[:, 0]
                    # Evaluate exact spin-averaged 1-RDM via cofactor contraction across det pairs
                    # or fallback cleanly to CAS density in same subspace weighted by CI energy
                    rdm_info = cas_rdm1_and_natural_orbitals(Xi, Xa, ints, nelec_act)
                    rdm_info["energy"] = float(evals_ci[0])
                total_energy = float(opt_res.fun)
            else:
                roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
                    active_atoms,
                    ints,
                    domain_mode,
                    core_mode,
                    spin_override,
                    active_charge,
                    vb_orbital_specs=vb_orbital_specs,
                    sto_ng_primitives=sto_ng_k,
                    allow_large_auto_cas=eff_allow_large_auto_cas,
                    max_auto_cas_determinants=eff_max_auto_cas_dets,
                )
        elif entangled_bath_mode == "oh_6orb" and not uses_nico_pipeline:
            # Deferred to _build_entangled_bath_setup below (uses 12-orbital impurity+bath CAS).
            roles = []
            masks = []
            nelec_act = (0, 0)
            x0_orbs = []
        else:
            effective_dom = domain_mode
            roles, masks, nelec_act, x0_orbs = _build_general_vb_setup(
                active_atoms,
                ints,
                effective_dom,
                core_mode,
                spin_override,
                active_charge,
                vb_orbital_specs=vb_orbital_specs,
                warm_orbitals=warm,
                sto_ng_primitives=sto_ng_k,
                allow_large_auto_cas=eff_allow_large_auto_cas,
                max_auto_cas_determinants=eff_max_auto_cas_dets,
            )

        run_general_sweep_in_place = (
            entangled_bath_mode == "none"
            and compare_regimes
            and not uses_nico_pipeline
            and not used_localized_vb_model
            and len(active_atoms) >= 2
            and domain_mode in _GENERAL_REGIME_ORDER
            and not vb_orbital_specs
        )

        # Helpers for Stage 2 R1 entangled Oh bath setup & DMET neutrality solver
        def _build_entangled_bath_setup(
            ints_cur: Any,
            n_act_cur: int,
            n_bath_cur: int,
        ) -> Tuple[List[str], List[np.ndarray], Tuple[int, int], List[np.ndarray], int]:
            z_imp = _atomic_num(active_atoms[0])
            nc_imp = _core_shells_count(z_imp)
            C_imp_val = _spherical_tm_valence_orbitals(float(z_imp), active_bases[0], nc_imp)
            n_imp_orb_l = int(C_imp_val.shape[1])
            S_aa_cur = 0.5 * (ints_cur.S[:n_act_cur, :n_act_cur] + ints_cur.S[:n_act_cur, :n_act_cur].T)
            if C_core_active.shape[1] > 0:
                G_ca = 0.5 * (C_core_active.T @ S_aa_cur @ C_core_active + (C_core_active.T @ S_aa_cur @ C_core_active).T)
                wca, vca = np.linalg.eigh(G_ca)
                kca = wca > 1.0e-12
                if np.any(kca):
                    Cc_orth_a = C_core_active @ ((vca[:, kca] * (wca[kca] ** -0.5)[None, :]) @ vca[:, kca].T)
                    C_imp_val = C_imp_val - Cc_orth_a @ (Cc_orth_a.T @ (S_aa_cur @ C_imp_val))
            G_iv = 0.5 * (C_imp_val.T @ S_aa_cur @ C_imp_val + (C_imp_val.T @ S_aa_cur @ C_imp_val).T)
            wiv, viv = np.linalg.eigh(G_iv)
            kiv = wiv > 1.0e-12
            C_imp_orth = C_imp_val @ ((viv[:, kiv] * (wiv[kiv] ** -0.5)[None, :]) @ viv[:, kiv].T)
            n_imp_orb_l = int(C_imp_orth.shape[1])

            n_tot_emb = int(ints_cur.nao)
            roles_b = ["active"] * (n_imp_orb_l + n_bath_cur)
            masks_b = [np.arange(n_act_cur, dtype=int) for _ in range(n_imp_orb_l)] + [
                np.array([n_act_cur + b], dtype=int) for b in range(n_bath_cur)
            ]
            x0_b: List[np.ndarray] = []
            for k in range(n_imp_orb_l):
                v_imp = np.zeros(n_tot_emb, dtype=float)
                v_imp[:n_act_cur] = C_imp_orth[:, k]
                x0_b.append(v_imp)
            for b in range(n_bath_cur):
                v_bth = np.zeros(n_tot_emb, dtype=float)
                v_bth[n_act_cur + b] = 1.0
                x0_b.append(v_bth)

            n_imp_e = int(z_imp - active_charge - 2 * nc_imp)
            n_bath_e = int(n_imp_e)
            n_tot_e = n_imp_e + n_bath_e
            s_eff = int(spin_override) if spin_override is not None else 2
            if s_eff > n_tot_e or (n_tot_e - s_eff) % 2 != 0:
                raise ValueError(
                    f"Incompatible spin={s_eff} for entangled bath CAS({n_tot_e}e, {n_imp_orb_l + n_bath_cur}o)."
                )
            nelec_b = ((n_tot_e + s_eff) // 2, (n_tot_e - s_eff) // 2)
            return roles_b, masks_b, nelec_b, x0_b, n_imp_orb_l

        def _shift_bath_integrals(ints_cur: Any, mu_bath: float, Ca_bath_mo: np.ndarray) -> Any:
            if abs(mu_bath) <= 1.0e-15:
                return ints_cur
            import copy as _copy

            SC_b = np.asarray(ints_cur.S, dtype=float) @ np.asarray(Ca_bath_mo, dtype=float)
            dH_bath = 0.5 * (SC_b @ SC_b.T + (SC_b @ SC_b.T).T)
            shifted = _copy.copy(ints_cur)
            h_s = np.asarray(ints_cur.h, dtype=float) + float(mu_bath) * dH_bath
            shifted.h = 0.5 * (h_s + h_s.T)
            if getattr(ints_cur, "h_alpha", None) is not None and getattr(ints_cur, "h_beta", None) is not None:
                ha_s = np.asarray(ints_cur.h_alpha, dtype=float) + float(mu_bath) * dH_bath
                hb_s = np.asarray(ints_cur.h_beta, dtype=float) + float(mu_bath) * dH_bath
                shifted.h_alpha = 0.5 * (ha_s + ha_s.T)
                shifted.h_beta = 0.5 * (hb_s + hb_s.T)
            return shifted

        def _solve_inner_with_bath_neutrality(
            ints_cur: Any,
            roles_b: List[str],
            masks_b: List[np.ndarray],
            nelec_b: Tuple[int, int],
            x0_vec: np.ndarray,
            n_act_cur: int,
            n_imp_orb_l: int,
            n_bath_cur: int,
            ci_cfg_b: Optional[Dict[str, Any]],
            ci_state_b: Optional[List[Optional[np.ndarray]]] = None,
            initial_mu: float = 0.0,
            bracket_half_width: float = 0.5,
        ) -> Tuple[MaskedVB, Any, Dict[str, Any], float, Dict[str, Any]]:
            from pyscf import ao2mo as _ao2mo, fci as _fci

            z_imp = _atomic_num(active_atoms[0])
            nc_imp = _core_shells_count(z_imp)
            target_n_imp = float(z_imp - active_charge - 2 * nc_imp)
            cur_x = x0_vec.copy()
            mu_use = float(initial_mu)
            neut_conv = True
            n_mu_evals = 0

            sa_deg_b = bool(ci_cfg_b.get("state_average_degeneracy", False)) if ci_cfg_b else False
            sa_tol_b = float(ci_cfg_b.get("degeneracy_tol_ha", 1.0e-5)) if ci_cfg_b else 1.0e-5
            sa_max_b = int(ci_cfg_b.get("state_average_max_roots", 8)) if ci_cfg_b else 8
            nact_b = n_imp_orb_l + n_bath_cur

            def _precompute_mo_ints(x_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Any, bool, float]:
                mdl_p = MaskedVB(ints_cur, roles_b, masks_b, nelec_b, ci_solver_config=ci_cfg_b)
                _, Xa_p = mdl_p.spaces(mdl_p.orbitals(x_vec))
                Ca_p = _sym_orth_cols(Xa_p, ints_cur.S)
                ha_p, hb_p, is_sp_p = _spin_split_h(ints_cur)
                h1a_p = 0.5 * (Ca_p.T @ ha_p @ Ca_p + (Ca_p.T @ ha_p @ Ca_p).T)
                h1b_p = 0.5 * (Ca_p.T @ hb_p @ Ca_p + (Ca_p.T @ hb_p @ Ca_p).T)
                _, eri4_p = _ints_active_eri_and_t3(ints_cur, Ca_p, need_t3=False)
                eri_use_p = eri4_p if is_sp_p else _ao2mo.restore(8, eri4_p, nact_b)
                return Ca_p, h1a_p, h1b_p, eri_use_p, is_sp_p, float(ints_cur.vnn)

            def _build_rdm_from_cached(
                Ca_p: np.ndarray,
                e_m: float,
                cvs_m: List[np.ndarray],
                es_m: List[float],
                dm1a_act: np.ndarray,
                dm1b_act: np.ndarray,
            ) -> Dict[str, Any]:
                n_ao_c = int(Ca_p.shape[0])
                Ci_c = np.zeros((n_ao_c, 0), dtype=float)
                dm1_act_c = dm1a_act + dm1b_act
                dm1_a_c = Ca_p @ dm1a_act @ Ca_p.T
                dm1_b_c = Ca_p @ dm1b_act @ Ca_p.T
                w_nat, v_nat = np.linalg.eigh(dm1_act_c)
                ord_n = np.argsort(w_nat)[::-1]
                v_nat = v_nat[:, ord_n]
                w_act = np.clip(w_nat[ord_n], 0.0, 2.0)
                w_act_a = np.clip(np.diag(v_nat.T @ dm1a_act @ v_nat), 0.0, 1.0)
                w_act_b = np.clip(np.diag(v_nat.T @ dm1b_act @ v_nat), 0.0, 1.0)
                return {
                    "energy": float(e_m),
                    "Ci": Ci_c,
                    "Ca": Ca_p,
                    "dm1_act_a": dm1a_act,
                    "dm1_act_b": dm1b_act,
                    "dm1_act": dm1_act_c,
                    "dm1_a": dm1_a_c,
                    "dm1_b": dm1_b_c,
                    "dm1_ao": dm1_a_c + dm1_b_c,
                    "nat_orbs": Ca_p @ v_nat,
                    "nat_occ": w_act,
                    "nat_occ_a": w_act_a,
                    "nat_occ_b": w_act_b,
                    "civec": cvs_m[0],
                    "civecs_deg": list(cvs_m),
                    "state_averaged_roots": len(cvs_m),
                    "state_average_energies": list(es_m),
                    "dets_a": None,
                    "dets_b": None,
                    "n_determinants": int(cvs_m[0].size),
                    "s_squared": None,
                }

            if entangled_bath_neutrality:
                from scipy.optimize import OptimizeResult as _OptRes

                n_polish = 1 if casci_no_opt else 2
                for p_it in range(n_polish + 1):
                    Ca_0, h1a_0, h1b_0, eri_0, is_sp_0, ecore_0 = _precompute_mo_ints(cur_x)
                    warm_deg: List[Optional[List[np.ndarray]]] = [None]

                    def _eval_at_mu(mu_val: float) -> Tuple[float, Any]:
                        h1a_m = h1a_0.copy()
                        h1b_m = h1b_0.copy()
                        for b_k in range(n_bath_cur):
                            h1a_m[n_imp_orb_l + b_k, n_imp_orb_l + b_k] += float(mu_val)
                            h1b_m[n_imp_orb_l + b_k, n_imp_orb_l + b_k] += float(mu_val)
                        all_out: List[np.ndarray] = []
                        if is_sp_0:
                            if sa_deg_b:
                                e_m, cvs_m, es_m = _fci_multi_root_spin_split(
                                    h1a_m, h1b_m, eri_0, nact_b, nelec_b, ecore_0,
                                    nroots=sa_max_b, deg_tol=sa_tol_b,
                                    ci0_list_guess=warm_deg[0], conv_tol=1.0e-10,
                                    all_roots_out=all_out,
                                )
                            else:
                                e_m, cv_m = _fci_ground_state_spin_split(
                                    h1a_m, h1b_m, eri_0, nact_b, nelec_b, ecore_0,
                                    ci0_guess=(warm_deg[0][0] if warm_deg[0] else None),
                                )
                                cvs_m = [cv_m]
                                es_m = [float(e_m)]
                                all_out = [cv_m]
                            if all_out:
                                warm_deg[0] = all_out
                            dm1a_acc = np.zeros((nact_b, nact_b), dtype=float)
                            dm1b_acc = np.zeros((nact_b, nact_b), dtype=float)
                            for cv_r in cvs_m:
                                d1a_r, d1b_r = _fci.direct_uhf.make_rdm1s(cv_r, nact_b, nelec_b)
                                dm1a_acc += d1a_r
                                dm1b_acc += d1b_r
                            dm1a_acc /= float(len(cvs_m))
                            dm1b_acc /= float(len(cvs_m))
                        else:
                            h1_m = 0.5 * (h1a_m + h1b_m)
                            if sa_deg_b:
                                e_m, cvs_m, es_m = _fci_multi_root(
                                    h1_m, eri_0, nact_b, nelec_b, ecore_0,
                                    nroots=sa_max_b, deg_tol=sa_tol_b,
                                    ci0_list_guess=warm_deg[0], conv_tol=1.0e-10,
                                    all_roots_out=all_out,
                                )
                            else:
                                e_m, cv_m = _fci_ground_state(
                                    h1_m, eri_0, nact_b, nelec_b, ecore_0,
                                    ci0_guess=(warm_deg[0][0] if warm_deg[0] else None),
                                )
                                cvs_m = [cv_m]
                                es_m = [float(e_m)]
                                all_out = [cv_m]
                            if all_out:
                                warm_deg[0] = all_out
                            dm1a_acc = np.zeros((nact_b, nact_b), dtype=float)
                            dm1b_acc = np.zeros((nact_b, nact_b), dtype=float)
                            for cv_r in cvs_m:
                                d1a_r, d1b_r = _fci.direct_spin1.make_rdm1s(cv_r, nact_b, nelec_b)
                                dm1a_acc += d1a_r
                                dm1b_acc += d1b_r
                            dm1a_acc /= float(len(cvs_m))
                            dm1b_acc /= float(len(cvs_m))
                        n_imp_mu = float(
                            np.trace(dm1a_acc[:n_imp_orb_l, :n_imp_orb_l])
                            + np.trace(dm1b_acc[:n_imp_orb_l, :n_imp_orb_l])
                        )
                        return n_imp_mu, (float(e_m), cvs_m, es_m, dm1a_acc, dm1b_acc)

                    mu_res = solve_bath_chemical_potential(
                        _eval_at_mu,
                        target_n_imp=target_n_imp,
                        tol=1.0e-4,
                        max_iter=18,
                        initial_mu=mu_use,
                        bracket_half_width=(float(bracket_half_width) if p_it == 0 else 0.05),
                    )
                    mu_use = float(mu_res["mu_bath_ha"])
                    neut_conv = bool(mu_res["converged"])
                    n_mu_evals += int(mu_res["n_evals"])
                    ints_mu = _shift_bath_integrals(ints_cur, mu_use, Ca_0[:, n_imp_orb_l:])
                    mdl_cur = MaskedVB(ints_mu, roles_b, masks_b, nelec_b, ci_solver_config=ci_cfg_b)
                    B_chk, _, _, _ = mdl_cur.domain_bases()
                    is_saturated_span = (
                        len(B_chk) == n_imp_orb_l + n_bath_cur
                        and all(B_chk[k].shape[1] == n_imp_orb_l for k in range(n_imp_orb_l))
                        and all(B_chk[n_imp_orb_l + b].shape[1] == 1 for b in range(n_bath_cur))
                    )
                    x_before_opt = cur_x.copy()
                    if is_saturated_span and mu_res["payload"] is not None:
                        e_p, cvs_p, es_p, dm1a_p, dm1b_p = mu_res["payload"]
                        rdm_cur = _build_rdm_from_cached(Ca_0, e_p, cvs_p, es_p, dm1a_p, dm1b_p)
                        opt_cur = _OptRes(
                            x=cur_x.copy(),
                            fun=float(e_p),
                            jac=np.zeros(0, dtype=float),
                            grad_norm_proj=0.0,
                            success=True,
                            stop_reason="converged",
                            nit=0,
                            nfev=1,
                            message="Saturated active span (0 non-redundant orbital-rotation DOF).",
                        )
                        break
                    if casci_no_opt:
                        opt_cur = _eval_masked_vb_casci_no_opt(mdl_cur, cur_x)
                    else:
                        opt_cur = optimize_masked_vb(
                            mdl_cur, cur_x, maxiter=maxiter, gtol=gtol, ci_state=ci_state_b
                        )
                        cur_x = opt_cur.x.copy()
                    orbs_cur = mdl_cur.orbitals(cur_x)
                    Xi_cur, Xa_cur = mdl_cur.spaces(orbs_cur)
                    rdm_cur = cas_rdm1_and_natural_orbitals(
                        Xi_cur, Xa_cur, ints_mu, nelec_b, ci_solver_config=ci_cfg_b
                    )
                    n_imp_now = float(np.trace(rdm_cur["dm1_act"][:n_imp_orb_l, :n_imp_orb_l]))
                    if (
                        casci_no_opt
                        or abs(n_imp_now - target_n_imp) <= 1.0e-4
                        or float(np.max(np.abs(cur_x - x_before_opt))) <= 1.0e-10
                        or p_it == n_polish
                    ):
                        break
            else:
                ints_mu = ints_cur
                mdl_cur = MaskedVB(ints_mu, roles_b, masks_b, nelec_b, ci_solver_config=ci_cfg_b)
                if casci_no_opt:
                    opt_cur = _eval_masked_vb_casci_no_opt(mdl_cur, cur_x)
                else:
                    opt_cur = optimize_masked_vb(
                        mdl_cur, cur_x, maxiter=maxiter, gtol=gtol, ci_state=ci_state_b
                    )
                    cur_x = opt_cur.x.copy()
                orbs_cur = mdl_cur.orbitals(cur_x)
                Xi_cur, Xa_cur = mdl_cur.spaces(orbs_cur)
                rdm_cur = cas_rdm1_and_natural_orbitals(
                    Xi_cur, Xa_cur, ints_mu, nelec_b, ci_solver_config=ci_cfg_b
                )

            dm1_a_b = np.asarray(rdm_cur["dm1_act_a"], dtype=float)
            dm1_b_b = np.asarray(rdm_cur["dm1_act_b"], dtype=float)
            n_imp_a = float(np.trace(dm1_a_b[:n_imp_orb_l, :n_imp_orb_l]))
            n_imp_b = float(np.trace(dm1_b_b[:n_imp_orb_l, :n_imp_orb_l]))
            n_bth_a = float(np.trace(dm1_a_b[n_imp_orb_l:, n_imp_orb_l:]))
            n_bth_b = float(np.trace(dm1_b_b[n_imp_orb_l:, n_imp_orb_l:]))
            # Remove chemical potential penalty to recover exact physical cluster energy
            e_phys = float(rdm_cur["energy"]) - mu_use * (n_bth_a + n_bth_b)
            rdm_cur["energy"] = e_phys
            opt_cur.fun = e_phys
            b_meta = dict(last_bath_info[0]) if last_bath_info[0] is not None else {}
            b_meta.pop("C_bath", None)
            b_diag = {
                **b_meta,
                "mode": entangled_bath_mode,
                "neutrality_enabled": bool(entangled_bath_neutrality),
                "neutrality_converged": bool(neut_conv),
                "mu_bath_ha": float(mu_use),
                "n_mu_evals": int(n_mu_evals),
                "n_imp_orbitals": int(n_imp_orb_l),
                "n_bath_orbitals": int(n_bath_cur),
                "ni1_valence_electrons": float(n_imp_a + n_imp_b),
                "ni1_alpha_electrons": float(n_imp_a),
                "ni1_beta_electrons": float(n_imp_b),
                "ni1_spin_moment": float(n_imp_a - n_imp_b),
                "bath_electrons": float(n_bth_a + n_bth_b),
                "bath_spin_moment": float(n_bth_a - n_bth_b),
                "target_ni1_valence_electrons": float(target_n_imp),
                "neutrality_error": float((n_imp_a + n_imp_b) - target_n_imp),
            }
            return mdl_cur, opt_cur, rdm_cur, e_phys, b_diag

        if entangled_bath_mode == "oh_6orb" and not uses_nico_pipeline:
            roles, masks, nelec_act, x0_orbs, n_imp_bath_orbs = _build_entangled_bath_setup(
                ints, n_act_ao, n_bath_active
            )
            active_space_source = "entangled_bath_oh_6orb"
            ci_orb_meta = (
                [0] * n_imp_bath_orbs + [-1] * n_bath_active,
                (["d", "d", "d", "d", "d", "s"][:n_imp_bath_orbs] + ["bath"] * n_bath_active),
                [{}],
            )
        else:
            n_imp_bath_orbs = 0

        if not used_localized_vb_model and not uses_nico_pipeline:
            if vb_wf != "cas":
                raise NotImplementedError(
                    f"vb_wavefunction={vb_wf!r} is not supported on MaskedVB (Decision B1); "
                    f"only 'cas' is supported on MaskedVB ('pp', 'covalent', and 'hl' are "
                    f"supported only on the 1c diatomic LocalizedVBModel path)."
                )
            active_space_info = _log_resolved_active_space(
                roles,
                nelec_act,
                active_space_source,
                is_quiet=is_quiet,
            )
            if vb_ci_mode == "restricted_config":
                nact_rc = sum(1 for r in roles if r == "active")
                init_orbs_rc = (
                    [np.asarray(w, dtype=float) for w in warm]
                    if (warm is not None and len(warm) == len(masks) and np.asarray(warm).shape[1] == ints.nao)
                    else list(x0_orbs)
                )
                Xi_seed = (
                    np.column_stack([o for o, r in zip(init_orbs_rc, roles) if r == "inactive"])
                    if "inactive" in roles
                    else np.zeros((ints.nao, 0), dtype=float)
                )
                Xa_seed = (
                    np.column_stack([o for o, r in zip(init_orbs_rc, roles) if r == "active"])
                    if "active" in roles
                    else np.zeros((ints.nao, 0), dtype=float)
                )
                # Prefer explicit spec atom/shell tags when present; otherwise infer via Löwdin pops
                if vb_orbital_specs and all(
                    isinstance(sp, dict) and sp.get("shell") and sp.get("role", "active") == "active"
                    for sp in vb_orbital_specs
                    if sp.get("role", "active") == "active"
                ):
                    id_to_ia_rc = {
                        (a.id or f"{a.element.strip().capitalize()}{i + 1}"): i
                        for i, a in enumerate(active_atoms)
                    }
                    orb_atom_rc: List[int] = []
                    orb_shell_rc: List[str] = []
                    _, _, inact_counts_rc = infer_active_orbital_atom_shells(
                        np.zeros((ints.nao, 0), dtype=float),
                        ints.S,
                        ints.basis,
                        ints.atom_of,
                        len(active_atoms),
                        Ci=Xi_seed,
                    )
                    for sp in vb_orbital_specs:
                        if sp.get("role", "active") != "active":
                            continue
                        a_raw = sp.get("atoms", [])
                        if isinstance(a_raw, (str, int)):
                            a_raw = [a_raw]
                        a0 = a_raw[0]
                        ia_owner = int(a0) if isinstance(a0, (int, np.integer)) else id_to_ia_rc[str(a0)]
                        # For multi-atom shared orbitals (e.g. 4s on Ni1..Ni2), distribute evenly by occurrence
                        if len(a_raw) > 1:
                            cands_ia = [
                                int(x) if isinstance(x, (int, np.integer)) else id_to_ia_rc[str(x)]
                                for x in a_raw
                            ]
                            sh_t = str(sp.get("shell")).strip().lower()
                            cnt_by_ia = {
                                ci_a: sum(
                                    1
                                    for oa, os_ in zip(orb_atom_rc, orb_shell_rc)
                                    if oa == ci_a and os_ == sh_t
                                )
                                for ci_a in cands_ia
                            }
                            ia_owner = min(cands_ia, key=lambda ci_a: (cnt_by_ia[ci_a], ci_a))
                        orb_atom_rc.append(ia_owner)
                        orb_shell_rc.append(str(sp.get("shell")).strip().lower())
                else:
                    orb_atom_rc, orb_shell_rc, inact_counts_rc = infer_active_orbital_atom_shells(
                        Xa_seed,
                        ints.S,
                        ints.basis,
                        ints.atom_of,
                        len(active_atoms),
                        Ci=Xi_seed,
                    )
                ci_orb_meta = (orb_atom_rc, orb_shell_rc, inact_counts_rc)
                nom_act_e = [
                    (
                        _atomic_num(a)
                        - int(round(float(getattr(a, "charge", 0.0))))
                        - 2 * _core_shells_count(_atomic_num(a))
                        - sum(inact_counts_rc[ia].values())
                    )
                    for ia, a in enumerate(active_atoms)
                ]
                per_atom_cfgs = [getattr(a, "valence_configs", None) for a in active_atoms]
                is_3d_list = [21 <= _atomic_num(a) <= 30 for a in active_atoms]
                rc_solver = RestrictedConfigCISolver(
                    nact_rc,
                    nelec_act,
                    orb_atom_rc,
                    orb_shell_rc,
                    len(active_atoms),
                    inactive_shell_counts=inact_counts_rc,
                    nominal_active_electrons=nom_act_e,
                    max_charge_transfer=int(getattr(ctrl, "vb_ci_max_charge_transfer", 1)),
                    max_d_holes=getattr(ctrl, "vb_ci_max_d_holes", None),
                    per_atom_allowed_configs=per_atom_cfgs,
                    is_3d_metal=is_3d_list,
                    enforce_spin_complete=bool(getattr(ctrl, "vb_ci_enforce_spin_complete", True)),
                    max_determinants=eff_max_auto_cas_dets,
                    allow_large=eff_allow_large_auto_cas,
                )
                ci_solver_config = {
                    "mode": "restricted_config",
                    "solver": rc_solver,
                    "state_average_degeneracy": vb_ci_sa_deg,
                    "degeneracy_tol_ha": vb_ci_deg_tol,
                    "state_average_max_roots": vb_ci_sa_max_roots,
                }

            if entangled_bath_mode == "oh_6orb":
                _x0_bath_mdl = MaskedVB(ints, roles, masks, nelec_act, ci_solver_config=ci_solver_config)
                x0_b_vec = _x0_bath_mdl.pack(x0_orbs)
                model, opt_res, rdm_info, total_energy, entangled_bath_diag = (
                    _solve_inner_with_bath_neutrality(
                        ints,
                        roles,
                        masks,
                        nelec_act,
                        x0_b_vec,
                        n_act_ao,
                        n_imp_bath_orbs,
                        n_bath_active,
                        ci_solver_config,
                        ci_state_b=None,
                        initial_mu=0.0,
                    )
                )
                orbs_conv = model.orbitals(opt_res.x)
                Xi, Xa = model.spaces(orbs_conv)
                Xi_opt, Xa_opt = Xi, Xa
            elif run_general_sweep_in_place:
                regime_comparison, selected = _solve_general_regimes(
                    active_atoms,
                    ints,
                    core_mode,
                    spin_override,
                    active_charge,
                    maxiter,
                    gtol,
                    target_regime=domain_mode,
                    warm_orbitals=warm,
                    vb_orbital_specs=vb_orbital_specs,
                    casci_no_opt=casci_no_opt,
                    allow_large_auto_cas=eff_allow_large_auto_cas,
                    max_auto_cas_determinants=eff_max_auto_cas_dets,
                )
                model, roles, masks, nelec_act, opt_res = selected
            else:
                sa_ci_state: List[Any] = [None]
                model = MaskedVB(ints, roles, masks, nelec_act, ci_solver_config=ci_solver_config)
                if warm is not None and len(warm) == len(masks) and np.asarray(warm).shape[1] == ints.nao:
                    x0 = model.pack([np.asarray(w, dtype=float) for w in warm])
                else:
                    x0 = model.pack(x0_orbs)
                if casci_no_opt:
                    opt_res = _eval_masked_vb_casci_no_opt(model, x0)
                else:
                    opt_res = optimize_masked_vb(
                        model, x0, maxiter=maxiter, gtol=gtol, ci_state=sa_ci_state
                    )

        if not used_localized_vb_model and entangled_bath_mode != "oh_6orb":
            if eff_mask_hops == 1 and model is not None and opt_res is not None and domain_mode != "delocalized":
                strict_masks_ref = [np.asarray(m, dtype=int).copy() for m in model.masks]
                orbs_strict_seed = model.orbitals(opt_res.x)
                atom_of_mh = np.asarray(ints.atom_of, dtype=int)
                az_mh = [int(_atomic_num(a)) for a in active_atoms]
                axyz_mh = [[float(c) for c in a.xyz] for a in active_atoms]
                adj_mh = build_bonded_adjacency(az_mh, axyz_mh, strict_masks_ref, atom_of_mh)
                is_core_flags_mh = identify_core_orbitals(
                    strict_masks_ref,
                    model.roles,
                    atom_of_mh,
                    az_mh,
                    all_valence=(core_mode != "all_electron"),
                )
                masks_1hop = expand_masks_by_hops(
                    strict_masks_ref,
                    model.roles,
                    atom_of_mh,
                    adj_mh,
                    1,
                    is_core_flags=is_core_flags_mh,
                )
                model = MaskedVB(
                    ints, model.roles, masks_1hop, model.nelec_act, ci_solver_config=ci_solver_config
                )
                x0_1hop = model.pack(orbs_strict_seed)
                if casci_no_opt:
                    opt_res = _eval_masked_vb_casci_no_opt(model, x0_1hop)
                else:
                    opt_res = optimize_masked_vb(
                        model,
                        x0_1hop,
                        maxiter=maxiter,
                        gtol=gtol,
                        ci_state=(sa_ci_state if sa_weights_ctrl is not None else None),
                    )
            orbs_conv = model.orbitals(opt_res.x)
            if eff_mask_hops == 1 and strict_masks_ref is not None and is_core_flags_mh is not None:
                tail_weights_info = compute_lowdin_tail_weights(
                    ints.S,
                    orbs_conv,
                    strict_masks_ref,
                    model.roles,
                    is_core_flags_mh,
                    mask_hops=1,
                )
            Xi, Xa = model.spaces(orbs_conv)
            Xi_opt, Xa_opt = Xi, Xa
            rdm_info = cas_rdm1_and_natural_orbitals(
                Xi, Xa, ints, nelec_act, ci_solver_config=ci_solver_config
            )
            total_energy = float(opt_res.fun)

        if compare_regimes and not uses_nico_pipeline and regime_comparison is None:
            if len(active_atoms) == 1:
                regime_comparison = {r: total_energy for r in _GENERAL_REGIME_ORDER}
            elif not vb_orbital_specs:
                regime_comparison, _ = _solve_general_regimes(
                    active_atoms,
                    ints,
                    core_mode,
                    spin_override,
                    active_charge,
                    maxiter,
                    gtol,
                    casci_no_opt=casci_no_opt,
                    allow_large_auto_cas=eff_allow_large_auto_cas,
                    max_auto_cas_determinants=eff_max_auto_cas_dets,
                )
                if domain_mode not in regime_comparison:
                    regime_comparison[domain_mode] = total_energy

        # Normalize saved localized orbitals to unit S_eff norm for clean restart / visualization
        loc_orbs_emb = np.array([
            o / max(float(np.sqrt(max(float(o @ ints.S @ o), 1e-18))), 1e-12)
            for o in orbs_conv
        ], dtype=float)

        # ------------------------------------------------------------------
        # 2b. Optional Outer Spectator-Atom Equivalence Super-Cycle (R1, R4)
        # ------------------------------------------------------------------
        super_cycle_info: Optional[Dict[str, Any]] = None
        if run_super_cycle and not uses_nico_pipeline:
            sc_max = int(getattr(ctrl, "max_super_cycles", 20))
            sc_etol = float(getattr(ctrl, "super_cycle_etol", 1.0e-6))
            sc_dtol = float(getattr(ctrl, "super_cycle_dtol", 1.0e-5))
            sc_damp = float(getattr(ctrl, "super_cycle_damping", 0.5))
            sc_diis = bool(getattr(ctrl, "super_cycle_diis", True))
            sc_bases_sub = [spec_bases[i] for i in super_cycle_spec_indices]
            sc_metrics_sub: Optional[List[np.ndarray]] = None
            if ab_ints is not None and getattr(ab_ints, "S", None) is not None:
                sc_metrics_sub = []
                _off_m = len(full_active_basis)
                _spec_slices: List[slice] = []
                for _sb in spec_bases:
                    _spec_slices.append(slice(_off_m, _off_m + len(_sb)))
                    _off_m += len(_sb)
                for _si in super_cycle_spec_indices:
                    sc_metrics_sub.append(ab_ints.S[_spec_slices[_si], _spec_slices[_si]])
            mixer = SuperCycleMixer(
                sc_bases_sub,
                damping=sc_damp,
                use_diis=sc_diis,
                spec_metrics=sc_metrics_sub,
                projector_mode=sc_proj_mode,
            )
            act_id_to_idx = {a.id: ia for ia, a in enumerate(active_atoms) if a.id}
            sc_history: List[Dict[str, Any]] = []
            sc_neutrality_warnings: List[str] = []
            sc_neutrality_diagnostics: Dict[str, Any] = {}
            sc_converged = False
            sc_stop_reason = "max_super_cycles_reached"
            sc_basis_proj_used = False
            sc_min_proj_ov = 1.0
            sc_final_de: Optional[float] = None
            sc_final_dd: Optional[float] = None
            sc_final_dp: Optional[float] = None
            sc_prev_energy: Optional[float] = None
            sc_ci_state: List[Optional[np.ndarray]] = [None]
            sc_total_cycles = 0

            import os as _os_sc
            import sys as _sys_sc
            import time as _time_sc

            _sc_wall0 = _time_sc.perf_counter()
            _sc_prog_on = _os_sc.environ.get("PHATPSY_PROGRESS_LOG") == "1" or not quiet

            for sc_iter in range(sc_max):
                sc_total_cycles = sc_iter + 1
                _t_emb_s = 0.0
                _t_inner_s = 0.0
                if sc_iter > 0:
                    if hasattr(ints, "close"):
                        ints.close()
                    _t0_emb = _time_sc.perf_counter()
                    ints, C_env_all, D_env_tot_ab = _build_embedded_from_spec_envs(spec_envs)
                    _t_emb_s = _time_sc.perf_counter() - _t0_emb
                    _t0_in = _time_sc.perf_counter()
                    embedding_diag["lmin_S_eff"] = float(np.min(np.linalg.eigvalsh(ints.S)))
                    embedding_diag["eri_storage"] = str(getattr(ints, "eri_storage_mode", "memory"))
                    if entangled_bath_mode == "oh_6orb":
                        roles_sc, masks_sc, nelec_sc, x0_sc, n_imp_sc = _build_entangled_bath_setup(
                            ints, n_act_ao, n_bath_active
                        )
                        roles, masks, nelec_act = roles_sc, masks_sc, nelec_sc
                        n_imp_bath_orbs = n_imp_sc
                        _mdl_tmp = MaskedVB(ints, roles, masks, nelec_act, ci_solver_config=ci_solver_config)
                        if loc_orbs_emb is not None and len(loc_orbs_emb) == len(masks) and loc_orbs_emb.shape[1] == ints.nao:
                            x0_sc_vec = _mdl_tmp.pack([np.asarray(w, dtype=float) for w in loc_orbs_emb])
                        else:
                            x0_sc_vec = _mdl_tmp.pack(x0_sc)
                        prev_mu = float(entangled_bath_diag.get("mu_bath_ha", 0.0)) if entangled_bath_diag else 0.0
                        model, opt_res, rdm_info, total_energy, entangled_bath_diag = (
                            _solve_inner_with_bath_neutrality(
                                ints,
                                roles,
                                masks,
                                nelec_act,
                                x0_sc_vec,
                                n_act_ao,
                                n_imp_bath_orbs,
                                n_bath_active,
                                ci_solver_config,
                                ci_state_b=None,
                                initial_mu=prev_mu,
                                bracket_half_width=(0.5 if sc_iter == 1 else 0.15),
                            )
                        )
                        orbs_conv = model.orbitals(opt_res.x)
                        Xi, Xa = model.spaces(orbs_conv)
                        Xi_opt, Xa_opt = Xi, Xa
                        loc_orbs_emb = np.array([
                            o / max(float(np.sqrt(max(float(o @ ints.S @ o), 1e-18))), 1e-12)
                            for o in orbs_conv
                        ], dtype=float)
                    elif not used_localized_vb_model:
                        roles_sc, masks_sc, nelec_sc, x0_sc = _build_general_vb_setup(
                            active_atoms,
                            ints,
                            domain_mode,
                            core_mode,
                            spin_override,
                            active_charge,
                            vb_orbital_specs=vb_orbital_specs,
                            warm_orbitals=loc_orbs_emb,
                            sto_ng_primitives=sto_ng_k,
                            allow_large_auto_cas=eff_allow_large_auto_cas,
                            max_auto_cas_determinants=eff_max_auto_cas_dets,
                        )
                        roles, masks, nelec_act = roles_sc, masks_sc, nelec_sc
                        model = MaskedVB(ints, roles, masks, nelec_act, ci_solver_config=ci_solver_config)
                        if loc_orbs_emb is not None and len(loc_orbs_emb) == len(masks) and loc_orbs_emb.shape[1] == ints.nao:
                            x0_sc_vec = model.pack([np.asarray(w, dtype=float) for w in loc_orbs_emb])
                        else:
                            x0_sc_vec = model.pack(x0_sc)
                        if casci_no_opt:
                            opt_res = _eval_masked_vb_casci_no_opt(model, x0_sc_vec)
                        else:
                            opt_res = optimize_masked_vb(
                                model, x0_sc_vec, maxiter=maxiter, gtol=gtol, ci_state=sc_ci_state
                            )
                        orbs_conv = model.orbitals(opt_res.x)
                        Xi, Xa = model.spaces(orbs_conv)
                        Xi_opt, Xa_opt = Xi, Xa
                        rdm_info = cas_rdm1_and_natural_orbitals(
                            Xi, Xa, ints, nelec_act, ci_solver_config=ci_solver_config
                        )
                        total_energy = float(opt_res.fun)
                        loc_orbs_emb = np.array([
                            o / max(float(np.sqrt(max(float(o @ ints.S @ o), 1e-18))), 1e-12)
                            for o in orbs_conv
                        ], dtype=float)

                # Inner convergence check
                if not used_localized_vb_model:
                    _raw_j = getattr(opt_res, "jac", None)
                    _gp = float(
                        getattr(
                            opt_res,
                            "grad_norm_proj",
                            float(np.max(np.abs(_raw_j))) if _raw_j is not None and np.size(_raw_j) > 0 else 0.0,
                        )
                    )
                    inner_ok = True if casci_no_opt else bool(_gp <= gtol)
                else:
                    inner_ok = bool(getattr(opt_res, "success", False))
                if not inner_ok:
                    if sc_iter > 0:
                        _t_inner_s = _time_sc.perf_counter() - _t0_in
                    sc_converged = False
                    sc_stop_reason = "inner_not_converged"
                    sc_history.append({
                        "cycle": sc_total_cycles,
                        "energy_ha": float(total_energy),
                        "delta_e_ha": None if sc_prev_energy is None else float(abs(total_energy - sc_prev_energy)),
                        "delta_d_spec": None,
                        "delta_p_b": None,
                        "alpha": float(mixer.alpha),
                        "diis": False,
                        "inner_converged": False,
                    })
                    if progress_callback is not None:
                        progress_callback({
                            "stage": "super_cycle",
                            "cycle": int(sc_total_cycles),
                            "energy_ha": float(total_energy),
                            "grad_norm": 0.0,
                            "delta_e_ha": (None if sc_prev_energy is None else float(abs(total_energy - sc_prev_energy))),
                            "delta_d_spec": None,
                            "elapsed_s": round(float(_time_sc.perf_counter() - _sc_wall0), 3),
                        })
                    break
                if sc_iter > 0:
                    _t_inner_s = _time_sc.perf_counter() - _t0_in

                # Extract active parent states and transfer with O(3) + spin_flip + basis policy
                extracted_by_ia: Dict[int, FrozenEnvironmentAtom] = {}
                prev_sub = [spec_envs[i] for i in super_cycle_spec_indices]
                target_sub: List[FrozenEnvironmentAtom] = []
                for s_idx in super_cycle_spec_indices:
                    spec_atom = spectator_atoms[s_idx]
                    p_idx = act_id_to_idx[spec_atom.equivalent_to]
                    if p_idx not in extracted_by_ia:
                        neut_d_p: Dict[str, Any] = {}
                        extracted_by_ia[p_idx] = extract_active_atom_frozen_env(
                            p_idx,
                            active_atoms,
                            active_bases,
                            rdm_info,
                            bare_S,
                            C_core_active,
                            active_core_env_by_ia,
                            L_proj=None,
                            n_bath_orbitals=n_bath_active,
                            n_imp_orbitals=(n_imp_bath_orbs if n_bath_active > 0 else None),
                            enforce_neutrality=(sc_neut_guard == "enforce"),
                            neutrality_info=neut_d_p,
                        )
                        if neut_d_p:
                            sc_neutrality_diagnostics[neut_d_p["atom_id"]] = neut_d_p
                            if (
                                sc_neut_guard in ("warn", "enforce")
                                and abs(float(neut_d_p.get("charge_drift_raw", 0.0))) > 1.0e-3
                            ):
                                msg_n = (
                                    f"Super-cycle neutrality drift on {neut_d_p['atom_id']}: "
                                    f"raw={neut_d_p['raw_total_electrons']:.6f} vs "
                                    f"target={neut_d_p['target_electrons']:.6f} "
                                    f"(drift={neut_d_p['charge_drift_raw']:+.4e}, "
                                    f"applied={neut_d_p['neutrality_applied']})."
                                )
                                if msg_n not in sc_neutrality_warnings:
                                    sc_neutrality_warnings.append(msg_n)
                    R_sym = deck.resolve_symmetry_matrix(spec_atom)
                    flip_s = deck.effective_spin_flip(spec_atom)
                    tgt_env, tr_diag = extracted_by_ia[p_idx].transfer_to_basis(
                        spec_bases[s_idx],
                        spec_atom.xyz,
                        symmetry_matrix=R_sym,
                        spin_flip=flip_s,
                        basis_mismatch=sc_basis_policy,
                        warn_zero_spin=(sc_iter == 0),
                    )
                    if tr_diag.get("basis_projection_used", False):
                        sc_basis_proj_used = True
                    sc_min_proj_ov = min(sc_min_proj_ov, float(tr_diag.get("min_projection_overlap", 1.0)))
                    target_sub.append(tgt_env)

                delta_d, delta_p = mixer.compute_residuals(prev_sub, target_sub)
                delta_e = None if sc_prev_energy is None else float(abs(total_energy - sc_prev_energy))
                sc_final_de = delta_e
                sc_final_dd = float(delta_d)
                sc_final_dp = float(delta_p)
                if _sc_prog_on:
                    _ch_sc = int(getattr(pyscf_ctx_ab, "_eri_L_cache_hits", 0)) if pyscf_ctx_ab is not None else 0
                    _cm_sc = int(getattr(pyscf_ctx_ab, "_eri_L_cache_misses", 0)) if pyscf_ctx_ab is not None else 0
                    _de_str = f"{delta_e:.2e}" if delta_e is not None else "n/a"
                    print(
                        f"[super_cycle] cycle={sc_total_cycles}/{sc_max} E={float(total_energy):.8f} "
                        f"dE={_de_str} dD={float(delta_d):.2e} cache={_ch_sc}h/{_cm_sc}m "
                        f"t_emb={_t_emb_s:.2f}s t_inner={_t_inner_s:.2f}s elapsed={_time_sc.perf_counter() - _sc_wall0:.2f}s",
                        file=_sys_sc.stderr,
                        flush=True,
                    )

                if sc_iter >= 1 and delta_e is not None and delta_e <= sc_etol and delta_d <= sc_dtol:
                    sc_converged = True
                    sc_stop_reason = "converged"
                    sc_history.append({
                        "cycle": sc_total_cycles,
                        "energy_ha": float(total_energy),
                        "delta_e_ha": float(delta_e),
                        "delta_d_spec": float(delta_d),
                        "delta_p_b": float(delta_p),
                        "alpha": float(mixer.alpha),
                        "diis": False,
                        "inner_converged": True,
                    })
                    if progress_callback is not None:
                        progress_callback({
                            "stage": "super_cycle",
                            "cycle": int(sc_total_cycles),
                            "energy_ha": float(total_energy),
                            "grad_norm": float(delta_d),
                            "delta_e_ha": float(delta_e),
                            "delta_d_spec": float(delta_d),
                            "elapsed_s": round(float(_time_sc.perf_counter() - _sc_wall0), 3),
                        })
                    break

                if sc_iter + 1 >= sc_max:
                    sc_converged = False
                    sc_stop_reason = "max_super_cycles_reached"
                    sc_history.append({
                        "cycle": sc_total_cycles,
                        "energy_ha": float(total_energy),
                        "delta_e_ha": delta_e,
                        "delta_d_spec": float(delta_d),
                        "delta_p_b": float(delta_p),
                        "alpha": float(mixer.alpha),
                        "diis": False,
                        "inner_converged": True,
                    })
                    if progress_callback is not None:
                        progress_callback({
                            "stage": "super_cycle",
                            "cycle": int(sc_total_cycles),
                            "energy_ha": float(total_energy),
                            "grad_norm": float(delta_d),
                            "delta_e_ha": (None if delta_e is None else float(delta_e)),
                            "delta_d_spec": float(delta_d),
                            "elapsed_s": round(float(_time_sc.perf_counter() - _sc_wall0), 3),
                        })
                    break

                mixed_sub, alpha_used, diis_used = mixer.mix(
                    prev_sub, target_sub, sc_total_cycles, delta_d
                )
                sc_history.append({
                    "cycle": sc_total_cycles,
                    "energy_ha": float(total_energy),
                    "delta_e_ha": delta_e,
                    "delta_d_spec": float(delta_d),
                    "delta_p_b": float(delta_p),
                    "alpha": float(alpha_used),
                    "diis": bool(diis_used),
                    "inner_converged": True,
                })
                if progress_callback is not None:
                    progress_callback({
                        "stage": "super_cycle",
                        "cycle": int(sc_total_cycles),
                        "energy_ha": float(total_energy),
                        "grad_norm": float(delta_d),
                        "delta_e_ha": (None if delta_e is None else float(delta_e)),
                        "delta_d_spec": float(delta_d),
                        "elapsed_s": round(float(_time_sc.perf_counter() - _sc_wall0), 3),
                    })
                for s_idx, m_env in zip(super_cycle_spec_indices, mixed_sub):
                    spec_envs[s_idx] = m_env
                sc_prev_energy = float(total_energy)

            if pyscf_ctx_ab is not None:
                embedding_diag["eri_L_cache_hits"] = int(getattr(pyscf_ctx_ab, "_eri_L_cache_hits", 0))
                embedding_diag["eri_L_cache_misses"] = int(getattr(pyscf_ctx_ab, "_eri_L_cache_misses", 0))
            super_cycle_info = {
                "mode": "super_cycle",
                "variational_status": "non_variational_outer_fixed_point",
                "spectator_projector_mode": sc_proj_mode,
                "spin_resolved_spectators": bool(embedding_diag.get("spin_resolved_spectators", False)),
                "basis_projection_used": bool(sc_basis_proj_used),
                "min_projection_overlap": float(sc_min_proj_ov),
                "converged": bool(sc_converged),
                "stop_reason": sc_stop_reason,
                "outer_cycles": int(sc_total_cycles),
                "final_delta_e_ha": sc_final_de,
                "final_delta_d_spec": sc_final_dd,
                "final_delta_p_b": sc_final_dp,
                "polarization_warnings": list(sc_polarization_warnings),
                "neutrality_warnings": list(sc_neutrality_warnings),
                "neutrality_diagnostics": dict(sc_neutrality_diagnostics),
                "history": sc_history,
            }
        elif frozen_opt_out_indices or (spectator_atoms and str(getattr(ctrl, "spectator_update", "auto")).lower() == "frozen"):
            super_cycle_info = {
                "mode": "frozen_opt_out",
                "variational_status": "variational_inner_at_fixed_spectators",
                "spin_resolved_spectators": bool(embedding_diag.get("spin_resolved_spectators", False)),
                "basis_projection_used": False,
                "min_projection_overlap": 1.0,
                "converged": True,
                "stop_reason": "frozen_opt_out",
                "outer_cycles": 1,
                "final_delta_e_ha": None,
                "final_delta_d_spec": None,
                "final_delta_p_b": None,
                "polarization_warnings": [],
                "history": [],
            }

        # ------------------------------------------------------------------
        # 3. Reconstruct Full Bare-AO Orbitals, Density, Virial & Multipoles
        # ------------------------------------------------------------------
        Ci_emb = rdm_info["Ci"]
        Ca_emb = rdm_info["Ca"]
        orthonormal_emb = np.hstack([Ci_emb, Ca_emb]) if (Ci_emb.shape[1] + Ca_emb.shape[1]) > 0 else np.zeros((ints.nao, 0))
        nat_orbs_emb = rdm_info["nat_orbs"]
        nat_occ = rdm_info["nat_occ"]
        nat_occ_a = rdm_info["nat_occ_a"]
        nat_occ_b = rdm_info["nat_occ_b"]

        # Map embedded valence natural orbitals onto bare active AOs when core-embedded
        n_bare_ao = len(full_active_basis)
        atom_of_bare = np.asarray(ints.atom_of[:n_bare_ao], dtype=int)
        if n_bath_active > 0:
            # Slice entangled-bath impurity block onto bare Ni1 AOs cleanly (zero bath leakage)
            env_ni1 = extract_active_atom_frozen_env(
                0,
                active_atoms,
                active_bases,
                rdm_info,
                bare_S,
                C_core_active,
                active_core_env_by_ia,
                L_proj=None,
                n_bath_orbitals=n_bath_active,
                n_imp_orbitals=n_imp_bath_orbs,
            )
            dm1_a_bare, dm1_b_bare = env_ni1.spin_densities()
            dm1_ao_bare = dm1_a_bare + dm1_b_bare
            S_pop_tmp = bare_S if bare_S is not None else ints.S[:n_bare_ao, :n_bare_ao]
            ws_b, vs_b = np.linalg.eigh(0.5 * (S_pop_tmp + S_pop_tmp.T))
            ks_b = ws_b > 1.0e-12
            Sh_b = (vs_b[:, ks_b] * np.sqrt(ws_b[ks_b])[None, :]) @ vs_b[:, ks_b].T
            Smh_b = (vs_b[:, ks_b] / np.sqrt(ws_b[ks_b])[None, :]) @ vs_b[:, ks_b].T
            X_tot_b = 0.5 * (Sh_b @ dm1_ao_bare @ Sh_b + (Sh_b @ dm1_ao_bare @ Sh_b).T)
            wb_n, vb_n = np.linalg.eigh(X_tot_b)
            ord_b = np.argsort(wb_n)[::-1]
            keep_nb = wb_n[ord_b] > 1.0e-10
            vb_k = vb_n[:, ord_b][:, keep_nb]
            mo_bare = Smh_b @ vb_k
            occ_bare_tot = np.clip(wb_n[ord_b][keep_nb], 0.0, 2.0)
            occ_bare_a = np.clip(np.diag(vb_k.T @ (Sh_b @ dm1_a_bare @ Sh_b) @ vb_k), 0.0, 1.0)
            occ_bare_b = np.clip(np.diag(vb_k.T @ (Sh_b @ dm1_b_bare @ Sh_b) @ vb_k), 0.0, 1.0)
            loc_orbs_bare = loc_orbs_emb[:n_imp_bath_orbs, :n_bare_ao].copy()
            L_proj = None
        else:
            L_proj = getattr(ints, "L_backproj", None)
            if (L_proj is None or L_proj.shape[0] != n_bare_ao) and C_core_active.shape[1] > 0 and bare_S is not None:
                N_c = np.linalg.inv(C_core_active.T @ bare_S @ C_core_active)
                L_proj = np.eye(n_bare_ao) - C_core_active @ N_c @ C_core_active.T @ bare_S

            if L_proj is not None and C_core_active.shape[1] > 0 and L_proj.shape[0] == n_bare_ao:
                nat_val_bare = L_proj @ nat_orbs_emb
                mo_bare = np.hstack([C_core_active, nat_val_bare])
                nc_tot = C_core_active.shape[1]
                occ_bare_tot = np.concatenate([np.full(nc_tot, 2.0), nat_occ])
                occ_bare_a = np.concatenate([np.full(nc_tot, 1.0), nat_occ_a])
                occ_bare_b = np.concatenate([np.full(nc_tot, 1.0), nat_occ_b])
                dm1_a_bare = C_core_active @ C_core_active.T + L_proj @ rdm_info["dm1_a"] @ L_proj.T
                dm1_b_bare = C_core_active @ C_core_active.T + L_proj @ rdm_info["dm1_b"] @ L_proj.T
                dm1_ao_bare = dm1_a_bare + dm1_b_bare
                loc_orbs_bare = (L_proj @ loc_orbs_emb.T).T
            else:
                mo_bare = nat_orbs_emb
                occ_bare_tot = nat_occ
                occ_bare_a = nat_occ_a
                occ_bare_b = nat_occ_b
                dm1_a_bare = rdm_info["dm1_a"]
                dm1_b_bare = rdm_info["dm1_b"]
                dm1_ao_bare = rdm_info["dm1_ao"]
                loc_orbs_bare = loc_orbs_emb

        S_for_pop = bare_S if (bare_S is not None and bare_S.shape == dm1_ao_bare.shape) else ints.S

        # Spin-channel MO / occupation arrays compatible with volumetric.py
        # Note volumetric.py multiplies occx[:, 0] by both alpha and beta when ispin == 1!
        is_open_shell = nelec_act[0] != nelec_act[1]
        ispin = 2 if is_open_shell else 1
        mstot = len(full_active_basis)
        norbt = mo_bare.shape[1]
        evecx = np.zeros((mstot, norbt, ispin), dtype=float)
        occx = np.zeros((norbt, ispin), dtype=float)
        evalx = np.zeros((norbt, ispin), dtype=float)
        if ispin == 1:
            evecx[:, :, 0] = mo_bare
            occx[:, 0] = 0.5 * occ_bare_tot
        else:
            evecx[:, :, 0] = mo_bare
            evecx[:, :, 1] = mo_bare
            occx[:, 0] = occ_bare_a
            occx[:, 1] = occ_bare_b

        # Active kinetic energy & virial ratio
        if bare_T is not None and bare_T.shape == dm1_ao_bare.shape:
            kinetic_energy = float(np.sum(dm1_ao_bare * bare_T))
        elif hasattr(ints, "T"):
            kinetic_energy = float(np.sum(rdm_info["dm1_ao"] * ints.T))
        else:
            # Fallback estimate via 1-center/active T when NiCO ECP kinetic matrix isn't separated
            kinetic_energy = abs(total_energy)

        potential_energy = float(total_energy - kinetic_energy)
        virial_ratio = -potential_energy / kinetic_energy if abs(kinetic_energy) > 1e-12 else 0.0

        # Full-cluster kinetic energy & virial ratio when full-system T is available
        full_cluster_kinetic_energy: Optional[float] = None
        full_cluster_potential_energy: Optional[float] = None
        full_cluster_virial_ratio: Optional[float] = None
        if not spectator_atoms:
            full_cluster_kinetic_energy = float(kinetic_energy)
            full_cluster_potential_energy = float(potential_energy)
            full_cluster_virial_ratio = float(virial_ratio)
        elif (
            ab_ints is not None
            and getattr(ab_ints, "T", None) is not None
            and C_env_all is not None
            and getattr(ints, "L_backproj", None) is not None
            and ints.L_backproj.shape[0] == ab_ints.nao
        ):
            L_ab_vir = np.asarray(ints.L_backproj, dtype=float)
            if D_env_tot_ab is not None:
                D_full_vir = D_env_tot_ab + L_ab_vir @ rdm_info["dm1_ao"] @ L_ab_vir.T
            else:
                if C_env_all.shape[1] > 0:
                    Ge_vir = C_env_all.T @ ab_ints.S @ C_env_all
                    Ge_vir = 0.5 * (Ge_vir + Ge_vir.T)
                    we_vir, ve_vir = np.linalg.eigh(Ge_vir)
                    keep_vir = we_vir > 1.0e-12
                    if np.any(keep_vir):
                        C_env_orth_vir = C_env_all @ (
                            ve_vir[:, keep_vir] * (we_vir[keep_vir] ** -0.5)[None, :]
                        )
                        D_env_ab_vir = C_env_orth_vir @ C_env_orth_vir.T
                    else:
                        D_env_ab_vir = np.zeros((ab_ints.nao, ab_ints.nao), dtype=float)
                else:
                    D_env_ab_vir = np.zeros((ab_ints.nao, ab_ints.nao), dtype=float)
                D_full_vir = 2.0 * D_env_ab_vir + L_ab_vir @ rdm_info["dm1_ao"] @ L_ab_vir.T
            full_cluster_kinetic_energy = float(np.sum(D_full_vir * ab_ints.T))
            full_cluster_potential_energy = float(total_energy - full_cluster_kinetic_energy)
            full_cluster_virial_ratio = (
                float(-full_cluster_potential_energy / full_cluster_kinetic_energy)
                if abs(full_cluster_kinetic_energy) > 1e-12
                else 0.0
            )

        # Active effective nuclear charges (matches dm1_ao_bare charge conservation)
        if uses_nico_pipeline:
            z_eff_active = [10.0, 6.0, 8.0]
        else:
            z_eff_active = [float(_atomic_num(a)) for a in active_atoms]

        gross_a, net_a, _ = _lowdin_atomic_charges(dm1_a_bare, S_for_pop, atom_of_bare, [0.5 * z for z in z_eff_active])
        gross_b, _, _ = _lowdin_atomic_charges(dm1_b_bare, S_for_pop, atom_of_bare, [0.5 * z for z in z_eff_active])
        gross_tot = gross_a + gross_b
        spin_tot = gross_a - gross_b
        net_tot = np.asarray(z_eff_active, dtype=float) - gross_tot

        # Core-projected valence Löwdin shell-resolved spin partitioning (R7, R6)
        active_atom_ids_list = [
            (active_atoms[ia].id or f"{active_atoms[ia].element}{ia + 1}")
            for ia in range(len(active_atoms))
        ]
        shell_spin_moments = compute_shell_resolved_spin_moments(
            dm1_a_bare,
            dm1_b_bare,
            S_for_pop,
            full_active_basis,
            atom_of_bare,
            active_atom_ids_list,
            C_core_active=(C_core_active if (not uses_nico_pipeline and C_core_active.shape[1] > 0) else None),
            dm1_includes_core=(not uses_nico_pipeline and C_core_active.shape[1] > 0),
        )

        # Optional local atomic configuration weights (d^n, d^n s^m) for multi-config / 3d-metal runs
        valence_config_weights: Optional[Dict[str, Any]] = None
        civec_rdm = rdm_info.get("civecs_deg") or rdm_info.get("civec")
        n_act_orb_tot = int(rdm_info["Ca"].shape[1]) if rdm_info.get("Ca") is not None else 0
        want_cfg_weights = (
            civec_rdm is not None
            and n_act_orb_tot > 0
            and (
                has_atom_valence_configs
                or vb_ci_mode == "restricted_config"
                or entangled_bath_mode != "none"
                or any(21 <= _atomic_num(a) <= 30 for a in active_atoms if n_act_orb_tot >= 6)
            )
        )
        if want_cfg_weights:
            try:
                if ci_orb_meta is not None:
                    oa_w, os_w, ic_w = ci_orb_meta
                else:
                    oa_w, os_w, ic_w = infer_active_orbital_atom_shells(
                        rdm_info["Ca"], ints.S, ints.basis, ints.atom_of, len(active_atoms), Ci=rdm_info["Ci"]
                    )
                valence_config_weights = extract_atomic_config_weights(
                    civec_rdm,
                    n_act_orb_tot,
                    nelec_act,
                    oa_w,
                    os_w,
                    active_atom_ids_list,
                    inactive_shell_counts=ic_w,
                    dets_a=rdm_info.get("dets_a"),
                    dets_b=rdm_info.get("dets_b"),
                )
            except Exception:
                valence_config_weights = None

        # Dipole moment vector wrt nuclear-charge center of active atoms (translation-invariant)
        z_sum = max(float(np.sum(z_eff_active)), 1e-12)
        origin = tuple(
            np.sum([z_i * np.asarray(a.xyz, dtype=float) for z_i, a in zip(z_eff_active, active_atoms)], axis=0) / z_sum
        )
        Dx, Dy, Dz = _ao_dipole_matrices(full_active_basis, origin=origin)
        mu_elec = np.array([
            float(np.sum(dm1_ao_bare * Dx)),
            float(np.sum(dm1_ao_bare * Dy)),
            float(np.sum(dm1_ao_bare * Dz)),
        ])
        mu_nuc = np.sum(
            [z_i * (np.asarray(a.xyz, dtype=float) - np.asarray(origin)) for z_i, a in zip(z_eff_active, active_atoms)],
            axis=0,
        )
        dipole_vec_au = mu_nuc - mu_elec
        dipole_au = float(np.linalg.norm(dipole_vec_au))
        dipole_debye = float(dipole_au * DEBYE_PER_AU)

        # Own-atom character gauge invariant metrics per active atom
        oac_map: Dict[str, List[float]] = {}
        oac_by_shell_map: Dict[str, Dict[str, Any]] = {}
        if orthonormal_emb.shape[1] > 0:
            if n_bath_active > 0:
                W_oac = orthonormal_emb[:n_bare_ao, :n_imp_bath_orbs]
                S_oac = ints.S[:n_bare_ao, :n_bare_ao]
                _oac_ints = type("_OACView", (), {"S": S_oac, "atom_of": atom_of_bare})()
            else:
                W_oac = orthonormal_emb
                S_oac = ints.S
                _oac_ints = ints
            l_bare = np.array([int(f.l) for f in full_active_basis], dtype=int)
            for ia, a in enumerate(active_atoms):
                aid = a.id or f"{a.element}{ia + 1}"
                n_mask_ia = 0
                if len(active_atoms) > 1 and masks:
                    _masks_oac = masks[:n_imp_bath_orbs] if n_bath_active > 0 else masks
                    for _m in _masks_oac:
                        _m_arr = np.asarray(_m, dtype=int)
                        _m_bare = _m_arr[_m_arr < n_bare_ao]
                        if _m_bare.size > 0 and np.all(atom_of_bare[_m_bare] == ia):
                            n_mask_ia += 1
                try:
                    k_own = int(np.sum(atom_of_bare == ia))
                    k_oac = (
                        min(k_own, n_mask_ia)
                        if (len(active_atoms) > 1 and n_mask_ia > 0)
                        else min(k_own, W_oac.shape[1])
                    )
                    vals = own_atom_character(_oac_ints, W_oac, ia, k_oac)
                    oac_map[aid] = [round(float(v), 6) for v in vals]
                except Exception:
                    k_oac = 0
                    oac_map[aid] = []
                # Shell-separated locality for 3d transition metals (Stage 2 R5: Gate 7)
                if 21 <= _atomic_num(a) <= 30 and oac_map[aid]:
                    try:
                        w_w, v_w = np.linalg.eigh(0.5 * (W_oac.T @ S_oac @ W_oac + (W_oac.T @ S_oac @ W_oac).T))
                        kw = w_w > 1.0e-10
                        Wo = W_oac @ v_w[:, kw] @ np.diag(w_w[kw] ** -0.5) @ v_w[:, kw].T
                        # 3d subspace (l == 2) on atom ia
                        idx_d = np.where((atom_of_bare == ia) & (l_bare == 2))[0]
                        core_3d_list: List[float] = []
                        if idx_d.size > 0:
                            wd, vd = np.linalg.eigh(0.5 * (S_oac[np.ix_(idx_d, idx_d)] + S_oac[np.ix_(idx_d, idx_d)].T))
                            kd = wd > 1.0e-10
                            Md = (vd[:, kd] @ np.diag(wd[kd] ** -0.5) @ vd[:, kd].T) @ S_oac[idx_d, :] @ Wo
                            sd = np.linalg.svd(Md, compute_uv=False)
                            core_3d_list = [round(float(v), 6) for v in np.sort(sd ** 2)[::-1][: min(5, int(np.sum(kd)))]]
                        # Core-orthogonal valence s/p subspace (l in {0, 1}) on atom ia
                        idx_sp = np.where((atom_of_bare == ia) & ((l_bare == 0) | (l_bare == 1)))[0]
                        diff_sp_list: List[float] = []
                        if idx_sp.size > 0:
                            S_sp = 0.5 * (S_oac[np.ix_(idx_sp, idx_sp)] + S_oac[np.ix_(idx_sp, idx_sp)].T)
                            wsp, vsp = np.linalg.eigh(S_sp)
                            ksp = wsp > 1.0e-10
                            if np.any(ksp):
                                Q_sp = vsp[:, ksp] @ np.diag(wsp[ksp] ** -0.5) @ vsp[:, ksp].T
                                Msp = Q_sp @ S_oac[idx_sp, :] @ Wo
                                ssp = np.linalg.svd(Msp, compute_uv=False)
                                sp_sq = np.sort(ssp ** 2)[::-1]
                                if len(active_atoms) == 1:
                                    n_take_sp = min(int(max(1, W_oac.shape[1] - len(core_3d_list))), sp_sq.size)
                                elif n_mask_ia > 0:
                                    n_take_sp = min(int(max(1, k_oac - len(core_3d_list))), sp_sq.size)
                                else:
                                    n_take_sp = min(1, sp_sq.size)
                                diff_sp_list = [round(float(v), 6) for v in sp_sq[:n_take_sp]]
                        if core_3d_list:
                            oac_by_shell_map[aid] = {
                                "core_3d": core_3d_list,
                                "diffuse_sp": diff_sp_list,
                                "all_min": float(min(oac_map[aid])),
                            }
                    except Exception:
                        pass

        # Separated-atom reference & binding energy
        sep_energy = 0.0
        can_compute_sep = not uses_nico_pipeline and not spectator_atoms
        if can_compute_sep:
            for a, bname in zip(active_atoms, active_basis_names):
                sym = a.element.strip().capitalize()
                user_elem = deck.elements.get(sym) if hasattr(deck, "elements") else None
                cf = user_elem.functions if (user_elem and user_elem.functions) else None
                sep_energy += _isolated_atom_energy(sym, bname, custom_functions=cf)
            binding_ha = float(sep_energy - total_energy)
            binding_ev = float(binding_ha * HARTREE_TO_EV)
        else:
            sep_energy = 0.0
            binding_ha = 0.0
            binding_ev = 0.0

        # Build deck-indexed basis_info, coordinates, charges, and EmbeddedAtomState dict for all non-virtual atoms
        n_all_atoms = len(deck.geometry)
        coord_all = np.zeros((3, n_all_atoms), dtype=float)
        charge_all = np.zeros((3, n_all_atoms), dtype=float)
        atom_dipoles_all = np.zeros((3, n_all_atoms), dtype=float)

        # Map local active atom index (0..len(active)-1) -> 1-based geometry index
        active_to_geom_1based = [active_indices[ia] + 1 for ia in range(len(active_atoms))]
        iatomx = np.array([active_to_geom_1based[int(ia)] for ia in atom_of_bare], dtype=int)
        nx = np.array([f.n for f in full_active_basis], dtype=int)
        lx = np.array([f.l for f in full_active_basis], dtype=int)
        mlx = np.array([f.m for f in full_active_basis], dtype=int)
        etax = np.array([f.zeta for f in full_active_basis], dtype=float)
        anormx = np.array([float(f.anorm if f.anorm is not None else f.norm()) for f in full_active_basis], dtype=float)

        basis_info = {
            "iatomx": iatomx,
            "nx": nx,
            "lx": lx,
            "mlx": mlx,
            "etax": etax,
            "anormx": anormx,
        }

        embedded_atoms: Dict[str, EmbeddedAtomState] = {}
        active_idx_lookup = {g_i: l_i for l_i, g_i in enumerate(active_indices)}
        spec_idx_by_gidx = {g_i: s_i for s_i, g_i in enumerate(spectator_indices)}
        for g_idx, atom in enumerate(deck.geometry):
            aid = atom.id or f"{atom.element}{g_idx + 1}"
            coord_all[:, g_idx] = np.asarray(atom.xyz, dtype=float)
            z_a = float(_atomic_num(atom))
            if g_idx in active_idx_lookup:
                ia = active_idx_lookup[g_idx]
                # All-electron reported charge adds frozen core electrons back for clean nuclear neutrality display
                core_e = 2.0 * (n_core_per_active[ia] if not uses_nico_pipeline else 9.0 if ia == 0 else 0.0)
                q_el = float(gross_tot[ia] + core_e)
                sp_net = float(spin_tot[ia])
                sp_a = 0.5 * (q_el + sp_net)
                sp_b = 0.5 * (q_el - sp_net)
                charge_all[0, g_idx] = z_a
                charge_all[1, g_idx] = q_el
                charge_all[2, g_idx] = sp_net
                atom_dip = [0.0, 0.0, 0.0]
                if ia == 0 and len(active_atoms) == 1:
                    atom_dip = dipole_vec_au.tolist()
                radial = [{"n": f.n, "l": f.l, "zeta": float(f.zeta)} for f in active_bases[ia] if f.m == 0]
                emb_act: Optional[EmbeddedAtomState] = None
                if not uses_nico_pipeline and bare_S is not None and rdm_info is not None:
                    try:
                        act_env_i = extract_active_atom_frozen_env(
                            ia,
                            active_atoms,
                            active_bases,
                            rdm_info,
                            bare_S,
                            C_core_active,
                            active_core_env_by_ia,
                            L_proj=None,
                            n_bath_orbitals=n_bath_active,
                            n_imp_orbitals=(n_imp_bath_orbs if n_bath_active > 0 else None),
                            enforce_neutrality=(sc_neut_guard == "enforce" if run_super_cycle else False),
                        )
                        off_ia = sum(len(active_bases[j]) for j in range(ia))
                        n_ao_ia = len(active_bases[ia])
                        S_1c_ia = bare_S[off_ia:off_ia + n_ao_ia, off_ia:off_ia + n_ao_ia]
                        if len(active_atoms) > 1:
                            atom_dip = compute_atom_one_center_dipole(act_env_i, S_1c=S_1c_ia)
                        emb_act = frozen_env_to_embedded_state(
                            act_env_i,
                            element=atom.element.strip().capitalize(),
                            basis_name=active_basis_names[ia],
                            atom_id=aid,
                            S_1c=S_1c_ia,
                            fixed=bool(atom.fixed),
                            virtual=bool(atom.virtual),
                        )
                        # Keep emb_act's exact spin_channels electron/spin counts (do not overwrite
                        # with charge_all's legacy core_e double-count in exact_backprojected).
                        emb_act.dipole = list(atom_dip)
                    except Exception:
                        emb_act = None
                atom_dipoles_all[:, g_idx] = np.asarray(atom_dip, dtype=float)
                if emb_act is not None:
                    embedded_atoms[aid] = emb_act
                else:
                    embedded_atoms[aid] = EmbeddedAtomState(
                        atom_id=aid,
                        element=atom.element.strip().capitalize(),
                        atomic_number=int(round(z_a)),
                        xyz=[float(v) for v in atom.xyz],
                        nuclear_charge=z_a,
                        electronic_charge=q_el,
                        net_charge=z_a - q_el,
                        alpha_spin=sp_a,
                        beta_spin=sp_b,
                        net_spin=sp_net,
                        basis_functions=radial,
                        orbitals=[],
                        model_potential=None,
                        dipole=atom_dip,
                        fixed=bool(atom.fixed),
                        virtual=bool(atom.virtual),
                    )
            else:
                q_el = 0.0 if atom.virtual else z_a
                a_spin = 0.5 * q_el
                b_spin = 0.5 * q_el
                net_sp = 0.0
                emb_spec: Optional[EmbeddedAtomState] = None
                if not atom.virtual and g_idx in spec_idx_by_gidx:
                    s_i_rep = spec_idx_by_gidx[g_idx]
                    se_rep = spec_envs[s_i_rep]
                    if se_rep.has_spin_channels or se_rep.occ_weights is not None:
                        a_spin, b_spin, q_el = se_rep.electron_counts()
                        net_sp = a_spin - b_spin
                    try:
                        emb_spec = frozen_env_to_embedded_state(
                            se_rep,
                            element=atom.element.strip().capitalize(),
                            basis_name=spec_basis_names[s_i_rep],
                            atom_id=aid,
                            fixed=True,
                            virtual=False,
                        )
                        emb_spec.nuclear_charge = z_a
                        emb_spec.electronic_charge = q_el
                        emb_spec.net_charge = z_a - q_el
                        emb_spec.alpha_spin = a_spin
                        emb_spec.beta_spin = b_spin
                        emb_spec.net_spin = net_sp
                    except Exception:
                        emb_spec = None
                charge_all[0, g_idx] = z_a if not atom.virtual else 0.0
                charge_all[1, g_idx] = q_el
                charge_all[2, g_idx] = net_sp
                if emb_spec is not None:
                    embedded_atoms[aid] = emb_spec
                    atom_dipoles_all[:, g_idx] = np.asarray(emb_spec.dipole, dtype=float)
                else:
                    embedded_atoms[aid] = EmbeddedAtomState(
                        atom_id=aid,
                        element=atom.element.strip().capitalize(),
                        atomic_number=int(round(z_a)),
                        xyz=[float(v) for v in atom.xyz],
                        nuclear_charge=z_a if not atom.virtual else 0.0,
                        electronic_charge=q_el,
                        net_charge=(0.0 if atom.virtual else z_a - q_el),
                        alpha_spin=a_spin,
                        beta_spin=b_spin,
                        net_spin=net_sp,
                        basis_functions=[],
                        orbitals=[],
                        model_potential=None,
                        dipole=[0.0, 0.0, 0.0],
                        fixed=True if not atom.virtual else False,
                        virtual=bool(atom.virtual),
                    )

        # Packed identity/zero placeholders matching CalculationState fields
        n2orbt = (norbt * (norbt + 1)) // 2
        S_pack = np.zeros((n2orbt, ispin), dtype=float)
        raw_jac = getattr(opt_res, "jac", None)
        n_iters = int(getattr(opt_res, "nit", 0))
        if not used_localized_vb_model:
            grad_norm_proj = float(
                getattr(
                    opt_res,
                    "grad_norm_proj",
                    float(np.max(np.abs(raw_jac))) if raw_jac is not None and np.size(raw_jac) > 0 else 0.0,
                )
            )
            grad_norm = grad_norm_proj
            if casci_no_opt:
                converged = True
                stop_reason = "casci_no_opt"
            else:
                converged = bool(grad_norm_proj <= gtol)
                stop_reason = "converged" if converged else "max_cycles_reached"
        else:
            grad_norm = float(np.linalg.norm(raw_jac)) if raw_jac is not None else 0.0
            converged = bool(getattr(opt_res, "success", False))
            stop_reason = "converged" if converged else "max_cycles_reached"

        n_inact_roles = sum(1 for r in roles if r == "inactive")
        nat_occ_arr = np.asarray(rdm_info.get("nat_occ", occ_bare_tot), dtype=float)
        active_nat_occ = nat_occ_arr[n_inact_roles:].tolist() if nat_occ_arr.size > n_inact_roles else []

        if not is_quiet and len(active_atoms) > 0:
            pass

        # Recompute bare-AO Koopmans core orbital energies (-eps) from molecular Fock matrix
        koopmans_core: Dict[str, float] = {}
        try:
            F_k = None
            S_k = None
            atoms_k: List[AtomConfig] = []
            bases_k: List[List[STO]] = []
            if return_grad_context or skip_koopmans:
                pass
            elif (
                ab_ints is not None
                and C_env_all is not None
                and getattr(ints, "L_backproj", None) is not None
                and getattr(ints, "L_backproj").shape[0] == ab_ints.nao
                and (getattr(ab_ints, "eri", None) is not None or pyscf_ctx_ab is not None)
            ):
                L_ab = np.asarray(getattr(ints, "L_backproj"), dtype=float)
                if D_env_tot_ab is not None:
                    D_k = D_env_tot_ab + L_ab @ rdm_info["dm1_ao"] @ L_ab.T
                else:
                    if C_env_all.shape[1] > 0:
                        D_env_ab = C_env_all @ np.linalg.inv(C_env_all.T @ ab_ints.S @ C_env_all) @ C_env_all.T
                    else:
                        D_env_ab = np.zeros((ab_ints.nao, ab_ints.nao), dtype=float)
                    D_k = 2.0 * D_env_ab + L_ab @ rdm_info["dm1_ao"] @ L_ab.T
                if getattr(ab_ints, "eri", None) is not None:
                    Jm_k, Km_k = ab_ints.jk_matrices()
                    J_k = (Jm_k @ D_k.ravel()).reshape(D_k.shape)
                    K_k = (Km_k @ D_k.ravel()).reshape(D_k.shape)
                else:
                    J_k, K_k = pyscf_jk_from_ctx(pyscf_ctx_ab, D_k)
                F_k = ab_ints.h + J_k - 0.5 * K_k
                S_k = ab_ints.S
                atoms_k = list(active_atoms) + list(spectator_atoms)
                bases_k = list(active_bases) + list(spec_bases)
            elif (
                "full_ints" in locals()
                and full_ints is not None
                and full_ints.nao == dm1_ao_bare.shape[0]
                and (getattr(full_ints, "eri", None) is not None or pyscf_ctx is not None)
            ):
                if getattr(full_ints, "eri", None) is not None:
                    Jm_k, Km_k = full_ints.jk_matrices()
                    J_k = (Jm_k @ dm1_ao_bare.ravel()).reshape(dm1_ao_bare.shape)
                    K_k = (Km_k @ dm1_ao_bare.ravel()).reshape(dm1_ao_bare.shape)
                else:
                    J_k, K_k = pyscf_jk_from_ctx(pyscf_ctx, dm1_ao_bare)
                F_k = full_ints.h + J_k - 0.5 * K_k
                S_k = full_ints.S
                atoms_k = list(active_atoms)
                bases_k = list(active_bases)

            if F_k is not None and S_k is not None:
                from scipy.linalg import eigh as _sp_eigh
                off_k = 0
                for a_k, b_k in zip(atoms_k, bases_k):
                    nb_k = len(b_k)
                    aid_k = a_k.id or f"{a_k.element}{off_k + 1}"
                    z_k = _atomic_num(a_k)
                    F_sub = 0.5 * (F_k[off_k:off_k + nb_k, off_k:off_k + nb_k] + F_k[off_k:off_k + nb_k, off_k:off_k + nb_k].T)
                    S_sub = 0.5 * (S_k[off_k:off_k + nb_k, off_k:off_k + nb_k] + S_k[off_k:off_k + nb_k, off_k:off_k + nb_k].T)
                    evals_a, evecs_a = _sp_eigh(F_sub, S_sub)
                    if 3 <= z_k <= 10 and evals_a.size > 0:
                        koopmans_core[f"{aid_k}_1s"] = float(evals_a[0])
                    elif z_k == 28 and evals_a.size >= 5:
                        p_idx = [j for j, f in enumerate(b_k) if f.l == 1]
                        if p_idx:
                            p_evals = []
                            for col_j in range(evecs_a.shape[1]):
                                v_col = evecs_a[:, col_j]
                                sv = S_sub @ v_col
                                wt_p = float(np.sum(v_col[p_idx] * sv[p_idx]))
                                if wt_p > 0.5:
                                    p_evals.append(float(evals_a[col_j]))
                            if len(p_evals) >= 3:
                                koopmans_core[f"{aid_k}_2p"] = float(np.mean(p_evals[:3]))
                    off_k += nb_k
        except Exception:
            koopmans_core = {}

        seed_casci_energy = float(getattr(opt_res, "seed_energy", total_energy))
        orbital_relaxation_lowering_ha = float(total_energy - seed_casci_energy)

        state_dict: Dict[str, Any] = {
            "converged": converged,
            "stop_reason": stop_reason,
            "cycles": n_iters,
            "cycles_extended": 0,
            "method": method_name,
            "vb_wavefunction": vb_wf,
            "domain_mode": domain_mode,
            "core_embedding": core_mode,
            "environment_embedding": env_mode if spectator_atoms else "none",
            "integral_backend": integral_backend,
            "total_energy": total_energy,
            "seed_casci_energy": seed_casci_energy,
            "orbital_relaxation_lowering_ha": orbital_relaxation_lowering_ha,
            "kinetic_energy": kinetic_energy,
            "potential_energy": potential_energy,
            "nuclear_repulsion": float(getattr(ints, "vnn", 0.0)),
            "delta_energy": grad_norm,
            "virial_ratio": float(virial_ratio),
            "full_cluster_kinetic_energy": full_cluster_kinetic_energy,
            "full_cluster_potential_energy": full_cluster_potential_energy,
            "full_cluster_virial_ratio": full_cluster_virial_ratio,
            "separated_atoms_energy": float(sep_energy),
            "binding_energy_hartree": float(binding_ha),
            "binding_energy_ev": float(binding_ev),
            "dipole_vector_au": dipole_vec_au.tolist(),
            "dipole_moment_au": dipole_au,
            "dipole_moment_debye": dipole_debye,
            "norbt": int(norbt),
            "mstot": int(mstot),
            "ispin": int(ispin),
            "eigenvalues": evalx,
            "occupations": occx,
            "mo_coefficients": evecx,
            "overlap_packed": S_pack,
            "ewmat_packed": S_pack.copy(),
            "atom_charges": charge_all,
            "atom_coordinates": coord_all,
            "atom_dipoles": atom_dipoles_all,
            "atom_populations": np.zeros((max(1, norbt), ispin), dtype=float),
            "basis_info": basis_info,
            "embedded_atoms": embedded_atoms,
            "cycle_history": [],
            "localized_orbitals": loc_orbs_bare,
            "localized_orbitals_embedded": loc_orbs_emb,
            "orthonormal_orbitals": orthonormal_emb,
            "rdm1_ao": dm1_ao_bare,
            "rdm1_ao_spin": np.array([dm1_a_bare, dm1_b_bare], dtype=float),
            "ao_overlap": S_for_pop,
            "koopmans_core_energies_ha": koopmans_core,
            "vb_roles": list(roles),
            "vb_domain_masks": [np.asarray(m, dtype=int).tolist() for m in masks],
            "vb_nelec_act": [int(nelec_act[0]), int(nelec_act[1])],
            "vb_active_space": dict(active_space_info),
            "active_natural_occupations": active_nat_occ,
            "own_atom_character": oac_map,
            "embedding_diagnostics": embedding_diag,
            "optimization_grad_norm": grad_norm,
            "net_charges": {
                (active_atoms[ia].id or f"{active_atoms[ia].element}{ia + 1}"): float(net_tot[ia])
                for ia in range(len(active_atoms))
            },
            "shell_spin_moments": shell_spin_moments,
            "orbital_moment_model": "absent_no_soc",
            "vb_ci_mode": vb_ci_mode,
            "where_ran": build_where_ran(
                eri_storage=str(getattr(ints, "eri_storage_mode", "memory"))
            ),
        }
        if rdm_info.get("n_determinants") is not None:
            state_dict["n_determinants"] = int(rdm_info["n_determinants"])
        if rdm_info.get("s_squared") is not None:
            state_dict["s_squared"] = float(rdm_info["s_squared"])
        if rdm_info.get("state_averaged_roots") is not None:
            state_dict["state_averaged_roots"] = int(rdm_info["state_averaged_roots"])
        if rdm_info.get("state_average_energies") is not None:
            state_dict["state_average_energies"] = list(rdm_info["state_average_energies"])
        if rdm_info.get("state_average_weights") is not None:
            _sa_ws = list(rdm_info["state_average_weights"])
            _sa_es = list(rdm_info["state_average_energies"])
            _sa_s2s = list(rdm_info["state_average_s_squared"])
            _sa_d1as = list(rdm_info["root_dm1_act_a"])
            _sa_d1bs = list(rdm_info["root_dm1_act_b"])
            _sa_noccs = list(rdm_info["root_nat_occ"])
            _sa_ddets = list(rdm_info["root_dominant_determinants"])
            _Dc_emb = (Ci_emb @ Ci_emb.T) if Ci_emb.shape[1] > 0 else np.zeros((ints.nao, ints.nao), dtype=float)
            _e0_sa = float(_sa_es[0])
            _sa_roots_meta: List[Dict[str, Any]] = []
            for _r_idx, (_w_r, _e_r, _s2_r, _d1a_r, _d1b_r, _nocc_r, _ddet_r) in enumerate(
                zip(_sa_ws, _sa_es, _sa_s2s, _sa_d1as, _sa_d1bs, _sa_noccs, _sa_ddets)
            ):
                _da_emb_r = _Dc_emb + Ca_emb @ _d1a_r @ Ca_emb.T
                _db_emb_r = _Dc_emb + Ca_emb @ _d1b_r @ Ca_emb.T
                if L_proj is not None and C_core_active.shape[1] > 0 and L_proj.shape[0] == n_bare_ao:
                    _da_bare_r = C_core_active @ C_core_active.T + L_proj @ _da_emb_r @ L_proj.T
                    _db_bare_r = C_core_active @ C_core_active.T + L_proj @ _db_emb_r @ L_proj.T
                else:
                    _da_bare_r = _da_emb_r
                    _db_bare_r = _db_emb_r
                _ga_r, _, _ = _lowdin_atomic_charges(
                    _da_bare_r, S_for_pop, atom_of_bare, [0.5 * z for z in z_eff_active]
                )
                _gb_r, _, _ = _lowdin_atomic_charges(
                    _db_bare_r, S_for_pop, atom_of_bare, [0.5 * z for z in z_eff_active]
                )
                _sa_roots_meta.append({
                    "root_index": int(_r_idx),
                    "weight": float(_w_r),
                    "energy_ha": float(_e_r),
                    "s_squared": float(_s2_r),
                    "multiplicity": float(1.0 + math.sqrt(max(0.0, 1.0 + 4.0 * float(_s2_r)))),
                    "active_natural_occupations": list(_nocc_r),
                    "atom_lowdin_spins": {
                        aid_s: float(_ga_r[ia_s] - _gb_r[ia_s])
                        for ia_s, aid_s in enumerate(active_atom_ids_list)
                    },
                    "atom_net_charges": {
                        aid_s: float(z_eff_active[ia_s] - (_ga_r[ia_s] + _gb_r[ia_s]))
                        for ia_s, aid_s in enumerate(active_atom_ids_list)
                    },
                    "dominant_determinants": list(_ddet_r),
                })
            _sa_target_root = getattr(ctrl, "state_target_root", None)
            _sa_energy_val = float(total_energy)
            state_dict["state_average"] = {
                "n_roots": int(len(_sa_ws)),
                "weights": _sa_ws,
                "sa_energy_ha": _sa_energy_val,
                "root_energies_ha": _sa_es,
                "excitation_energies_ha": [float(er - _e0_sa) for er in _sa_es],
                "excitation_energies_ev": [float((er - _e0_sa) * HARTREE_TO_EV) for er in _sa_es],
                "roots": _sa_roots_meta,
            }
            if _sa_target_root is not None:
                _t_idx = int(_sa_target_root)
                state_dict["state_average"]["target_root"] = _t_idx
                state_dict["total_energy"] = float(_sa_es[_t_idx])
        if oac_by_shell_map:
            state_dict["own_atom_character_by_shell"] = oac_by_shell_map
        if entangled_bath_diag is not None:
            state_dict["entangled_bath"] = entangled_bath_diag
        if valence_config_weights is not None:
            state_dict["valence_config_weights"] = valence_config_weights
        if super_cycle_info is not None:
            state_dict["spectator_super_cycle"] = super_cycle_info
            if super_cycle_info["mode"] == "super_cycle" and not super_cycle_info["converged"]:
                state_dict["converged"] = False
                state_dict["stop_reason"] = str(super_cycle_info["stop_reason"])
        resolved_emb_hashes: Dict[str, str] = dict(library_resolved_hashes)
        for _g_i, _spec_a in zip(spectator_indices, spectator_atoms):
            _emb_obj = getattr(_spec_a, "embedded_state", None)
            if _emb_obj is None or is_library_ref(_emb_obj):
                continue
            _aid = _spec_a.id or f"{_spec_a.element}{_g_i + 1}"
            try:
                resolved_emb_hashes[str(_aid)] = compute_embedded_state_content_hash(_emb_obj)
            except Exception:
                pass
        if resolved_emb_hashes:
            state_dict["resolved_embedded_state_hashes"] = dict(
                sorted(resolved_emb_hashes.items())
            )
        if library_resolutions:
            state_dict["spectator_library_resolutions"] = dict(
                sorted(library_resolutions.items())
            )
        if getattr(ints, "eri_store", None) is not None or eri_storage_req == "memmap":
            state_dict["eri_storage"] = {
                "requested": eri_storage_req,
                "resolved": str(getattr(ints, "eri_storage_mode", "memory")),
                "eri_memory_limit_mb": float(eri_limit_mb),
                "disk_mb": (
                    float(ints.eri_store.disk_mb)
                    if getattr(ints, "eri_store", None) is not None
                    else 0.0
                ),
            }
        if integral_backend == "sto_ng":
            state_dict["sto_ng_primitives"] = sto_ng_k
        if blyholder_decomp is not None:
            state_dict["blyholder_decomposition"] = blyholder_decomp
        if regime_comparison is not None:
            state_dict["regime_comparison"] = regime_comparison

        try:
            from phatpsy.subsystem import decompose_subsystem_energies
            decomp = decompose_subsystem_energies(state_dict, total_energy=total_energy)
            state_dict["subsystem_decomposition"] = decomp.to_dict()
        except Exception:
            pass

        # Optional post-VB first-principles QDPT-SOC orbital magnetic moment (Stage 3, R6)
        soc_mode = str(getattr(ctrl, "soc_mode", "none") or "none").strip().lower()
        if (
            soc_mode != "none"
            and not uses_nico_pipeline
            and rdm_info is not None
            and Ca_emb.shape[1] > 0
        ):
            from phatpsy.localized_vb import (
                _ints_active_eri_and_t3 as _soc_active_eri_and_t3,
                _ints_jk_from_density as _soc_jk_from_density,
                _spin_split_h as _soc_spin_split_h,
            )
            from phatpsy.qdpt_soc import (
                NI_BENCHMARK_TOL_MU_B,
                NI_BENCHMARK_TOTAL_MU_B,
                build_molecular_amfi_so_ao,
                build_one_center_angular_momentum_ao,
                solve_qdpt_soc,
            )

            h_a_soc, h_b_soc, is_sp_soc = _soc_spin_split_h(ints)
            h_avg_soc = 0.5 * (h_a_soc + h_b_soc) if is_sp_soc else ints.h
            if Ci_emb.shape[1] > 0:
                Dc_soc = Ci_emb @ Ci_emb.T
                Jc_soc, Kc_soc = _soc_jk_from_density(ints, Dc_soc)
                Fc_a_soc = h_a_soc + 2.0 * Jc_soc - Kc_soc
                Fc_b_soc = h_b_soc + 2.0 * Jc_soc - Kc_soc
                e_core_soc = float(np.sum(Dc_soc * (h_avg_soc + 0.5 * (Fc_a_soc + Fc_b_soc))))
            else:
                Fc_a_soc = h_a_soc
                Fc_b_soc = h_b_soc
                e_core_soc = 0.0
            h1a_soc = 0.5 * (Ca_emb.T @ Fc_a_soc @ Ca_emb + (Ca_emb.T @ Fc_a_soc @ Ca_emb).T)
            h1b_soc = 0.5 * (Ca_emb.T @ Fc_b_soc @ Ca_emb + (Ca_emb.T @ Fc_b_soc @ Ca_emb).T)
            if n_bath_active > 0 and entangled_bath_diag is not None:
                mu_bath_soc = float(entangled_bath_diag.get("mu_bath_ha", 0.0))
                if mu_bath_soc != 0.0:
                    for b_k in range(n_bath_active):
                        idx_b = n_imp_bath_orbs + b_k
                        if idx_b < h1a_soc.shape[0]:
                            h1a_soc[idx_b, idx_b] += mu_bath_soc
                            h1b_soc[idx_b, idx_b] += mu_bath_soc
            _, eri4_soc = _soc_active_eri_and_t3(ints, Ca_emb, need_t3=False)

            n_prim_1e_soc = int(sto_ng_k) if integral_backend == "sto_ng" else 6
            n_prim_2e_soc = int(getattr(ctrl, "soc_somf_primitives", 4))
            h_so_ao = build_molecular_amfi_so_ao(
                active_bases,
                [float(_atomic_num(a)) for a in active_atoms],
                dm1_ao_bare,
                ints.nao,
                mode=soc_mode,
                n_prim_1e=n_prim_1e_soc,
                n_prim_2e=n_prim_2e_soc,
            )
            L_ao_by_atom: Dict[str, np.ndarray] = {}
            for ia_soc, aid_soc in enumerate(active_atom_ids_list):
                L_ao_by_atom[aid_soc] = build_one_center_angular_momentum_ao(
                    full_active_basis,
                    S_for_pop,
                    atom_of=atom_of_bare,
                    atom_idx=ia_soc,
                    total_nao=ints.nao,
                )
            soc_res = solve_qdpt_soc(
                h1a_soc,
                h1b_soc,
                eri4_soc,
                Ca_emb,
                nelec_act,
                h_so_ao,
                L_ao_by_atom,
                mode=soc_mode,
                nroots=int(getattr(ctrl, "soc_nroots", 16)),
                include_delta_ms=bool(getattr(ctrl, "soc_include_delta_ms", True)),
                quantization_axis=getattr(ctrl, "soc_quantization_axis", None),
                ci_solver_config=(ci_solver_config if vb_ci_mode == "restricted_config" else None),
                ecore=float(e_core_soc + float(getattr(ints, "vnn", 0.0))),
            )
            state_dict["qdpt_soc"] = soc_res
            soc_model_lbl = str(soc_res["orbital_moment_model"])
            state_dict["orbital_moment_model"] = soc_model_lbl
            shell_spin_moments["orbital_moment_model"] = soc_model_lbl
            shell_spin_moments["total_moment_gate_status"] = "evaluated"
            tot_mu_l = 0.0
            tot_mu_all = 0.0
            pa_ssm = shell_spin_moments["per_atom"]
            for aid_soc in active_atom_ids_list:
                mu_l_a = float(soc_res["per_atom"][aid_soc]["mu_orbital"])
                mu_s_a = float(pa_ssm[aid_soc]["mu_spin_total"])
                pa_ssm[aid_soc]["mu_orbital"] = mu_l_a
                pa_ssm[aid_soc]["mu_total"] = mu_s_a + mu_l_a
                pa_ssm[aid_soc]["orbital_moment_model"] = soc_model_lbl
                pa_ssm[aid_soc]["total_moment_gate_status"] = "evaluated"
                tot_mu_l += mu_l_a
                tot_mu_all += mu_s_a + mu_l_a
            n_act_soc = max(len(active_atom_ids_list), 1)
            shell_spin_moments["cluster_totals"]["mu_orbital"] = tot_mu_l
            shell_spin_moments["cluster_totals"]["mu_total"] = tot_mu_all
            shell_spin_moments["per_atom_mean"]["mu_orbital"] = tot_mu_l / n_act_soc
            shell_spin_moments["per_atom_mean"]["mu_total"] = tot_mu_all / n_act_soc
            mu_per_atom = tot_mu_all / n_act_soc
            shell_spin_moments["benchmark_gate"] = {
                "benchmark_total_mu_b": float(NI_BENCHMARK_TOTAL_MU_B),
                "benchmark_tol_mu_b": float(NI_BENCHMARK_TOL_MU_B),
                "computed_total_mu_b_per_active_atom": float(mu_per_atom),
                "delta_mu_b": float(mu_per_atom - NI_BENCHMARK_TOTAL_MU_B),
                "within_gate": bool(abs(mu_per_atom - NI_BENCHMARK_TOTAL_MU_B) <= NI_BENCHMARK_TOL_MU_B),
            }

        # Optional post-VB MC-PDFT evaluation (opt-in; zero overhead when mc_pdft_functional is None)
        state_dict["mask_hops"] = int(eff_mask_hops)
        if tail_weights_info is not None:
            state_dict["tail_weights"] = dict(tail_weights_info)
        mc_pdft_func = getattr(ctrl, "mc_pdft_functional", None)
        mc_pdft_oo = bool(getattr(ctrl, "mc_pdft_optimize_orbitals", False))
        pt2_meth = getattr(ctrl, "pt2_method", None)
        if (mc_pdft_func is not None or mc_pdft_oo) and pt2_meth is not None:
            raise ValueError(
                "Combination contract C1: mc_pdft_functional/mc_pdft_optimize_orbitals and pt2_method are distinct "
                "opt-in alternatives and cannot be enabled simultaneously."
            )
        if mc_pdft_func is not None and Xi_opt is not None and Xa_opt is not None:
            from phatpsy.correlation_remainder import _orthonormalize_spaces, solve_active_rdm12
            from phatpsy.mc_pdft import (
                STO6GAOEvaluator,
                build_frozen_slab_pdft_context,
                build_molecular_grid,
                default_oo_mc_pdft_trust_config,
                evaluate_cms_pdft,
                evaluate_cms_pdft_embedded,
                evaluate_mc_pdft,
                evaluate_mc_pdft_embedded,
                optimize_mc_pdft_orbitals,
            )

            Ci_pdft, Ca_pdft = _orthonormalize_spaces(Xi_opt, Xa_opt, ints.S)
            g_lvl = int(getattr(ctrl, "mc_pdft_grid_level", 3))
            g_prune = str(getattr(ctrl, "mc_pdft_grid_prune", "nwchem_prune"))
            g_rad = str(getattr(ctrl, "mc_pdft_radii_adjust", "treutler"))
            g_floor = float(getattr(ctrl, "mc_pdft_rho_floor", 1.0e-12))
            s_mode = getattr(ctrl, "mc_pdft_slab_mode", None)
            mc_pdft_ms_meth = getattr(ctrl, "mc_pdft_ms_method", None)
            n_prim_pdft = int(sto_ng_k) if integral_backend == "sto_ng" else 6

            has_sa_weights_ms = (
                rdm_info is not None
                and rdm_info.get("state_average_weights") is not None
                and rdm_info.get("civecs_deg") is not None
            )
            is_ms_pdft = bool(
                mc_pdft_ms_meth == "cms"
                or (has_sa_weights_ms and len(rdm_info["state_average_weights"]) > 1)
            )
            if is_ms_pdft and mc_pdft_oo:
                raise ValueError(
                    "OO-MC-PDFT orbital optimization is single-state only; Stage M4 CMS-PDFT evaluates multi-state "
                    "dynamic correlation atop fixed SA-CASSCF orbitals (Phase D OO-MS-PDFT is deferred to Stage M6)."
                )

            L_bp = getattr(ints, "L_backproj", None)
            has_spec_env_pdft = (
                ab_ints is not None
                and C_env_all is not None
                and C_env_all.shape[1] > 0
                and L_bp is not None
                and L_bp.shape[0] == ab_ints.nao
            )
            has_core_only_pdft = (
                not has_spec_env_pdft
                and not spectator_atoms
                and core_mode in ("exact_backprojected", "unprojected_eri")
                and full_ints is not None
                and C_core_active.shape[1] > 0
                and L_bp is not None
                and L_bp.shape[0] == full_ints.nao
                and (
                    getattr(full_ints, "eri", None) is not None
                    or getattr(full_ints, "eri_store", None) is not None
                    or pyscf_ctx is not None
                )
            )
            is_embedded_pdft = has_spec_env_pdft or has_core_only_pdft
            if has_spec_env_pdft:
                pdft_full_ints = ab_ints
                pdft_pyscf_ctx = pyscf_ctx_ab
                pdft_C_env = C_env_all
                pdft_D_env_tot = D_env_tot_ab
                pdft_env_sc = env_spin_channels_ref[0]
                pdft_atoms = list(active_atoms) + list(spectator_atoms)
                pdft_is_slab = True
            elif has_core_only_pdft:
                pdft_full_ints = full_ints
                pdft_pyscf_ctx = pyscf_ctx
                pdft_C_env = C_core_active
                pdft_D_env_tot = None
                pdft_env_sc = None
                pdft_atoms = list(active_atoms)
                pdft_is_slab = False
            else:
                pdft_full_ints = None
                pdft_pyscf_ctx = None
                pdft_C_env = None
                pdft_D_env_tot = None
                pdft_env_sc = None
                pdft_atoms = list(active_atoms)
                pdft_is_slab = False

            if is_ms_pdft:
                fci_n_thr = int(getattr(ctrl, "fci_n_threads", 1))
                if has_sa_weights_ms:
                    civecs_ms = [np.asarray(cv, dtype=float) for cv in rdm_info["civecs_deg"]]
                    weights_ms = [float(w) for w in rdm_info["state_average_weights"]]
                else:
                    from phatpsy.mc_pdft import _active_eri_and_t3_from_ints, _get_cas_engine, _jk_from_ints

                    _eng_ms = _get_cas_engine(int(Ca_pdft.shape[1]), nelec_act)
                    if _eng_ms.n_dets == 1:
                        civecs_ms = [np.array([1.0], dtype=float)]
                    else:
                        _D_in_ms = 2.0 * (Ci_pdft @ Ci_pdft.T) if Ci_pdft.shape[1] > 0 else np.zeros((ints.nao, ints.nao))
                        _J_in_ms, _K_in_ms = _jk_from_ints(ints, _D_in_ms)
                        _h_a_ms = getattr(ints, "h_alpha", None)
                        _h_b_ms = getattr(ints, "h_beta", None)
                        _, _eri_ms = _active_eri_and_t3_from_ints(ints, Ca_pdft, need_t3=False)
                        if _h_a_ms is not None and _h_b_ms is not None:
                            from pyscf import ao2mo as _ao2mo_ms, fci as _fci_ms

                            _nact_ms = int(Ca_pdft.shape[1])
                            _h1a_ms = Ca_pdft.T @ (np.asarray(_h_a_ms, dtype=float) + _J_in_ms - 0.5 * _K_in_ms) @ Ca_pdft
                            _h1b_ms = Ca_pdft.T @ (np.asarray(_h_b_ms, dtype=float) + _J_in_ms - 0.5 * _K_in_ms) @ Ca_pdft
                            _eri_s8_ms = _ao2mo_ms.restore(8, _eri_ms, _nact_ms)
                            _, _cv0_ms = _fci_ms.direct_uhf.FCI().kernel(
                                (_h1a_ms, _h1b_ms), (_eri_s8_ms, _eri_s8_ms, _eri_s8_ms), _nact_ms, nelec_act
                            )
                        else:
                            _h1_ms = Ca_pdft.T @ (np.asarray(ints.h, dtype=float) + _J_in_ms - 0.5 * _K_in_ms) @ Ca_pdft
                            _, _cv0_ms = _eng_ms.solve_ground_state(_h1_ms, _eri_ms, n_threads=fci_n_thr)
                        civecs_ms = [_cv0_ms]
                    weights_ms = [1.0]

                _mc_pdft_wf_attr = None
                if is_embedded_pdft:
                    if n_bath_active > 0:
                        Ci_pdft = Ci_emb
                        Ca_pdft = Ca_emb
                    all_z = [int(_atomic_num(a)) for a in pdft_atoms]
                    all_xyz = [[float(c) for c in a.xyz] for a in pdft_atoms]
                    _env_sc = pdft_env_sc
                    if _env_sc is not None:
                        C_env_orth = pdft_C_env
                        D_env_orth = pdft_D_env_tot
                    else:
                        Ge = 0.5 * (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env + (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env).T)
                        we, ve = np.linalg.eigh(Ge)
                        C_env_orth = pdft_C_env @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
                        D_env_orth = 2.0 * (C_env_orth @ C_env_orth.T)
                    if getattr(pdft_full_ints, "eri", None) is not None:
                        Jm_ab, Km_ab = pdft_full_ints.jk_matrices()
                        coul_fn = lambda D_mat: (Jm_ab @ D_mat.ravel()).reshape(pdft_full_ints.nao, pdft_full_ints.nao)
                        K_env_full = (Km_ab @ D_env_orth.ravel()).reshape(pdft_full_ints.nao, pdft_full_ints.nao)
                    elif getattr(pdft_full_ints, "eri_store", None) is not None:
                        coul_fn = pdft_full_ints.coulomb_from_density
                        _, K_env_full = pdft_full_ints.jk_from_density(D_env_orth)
                    elif pdft_pyscf_ctx is not None:
                        coul_fn = lambda D_mat: pyscf_jk_from_ctx(pdft_pyscf_ctx, D_mat)[0]
                        _, K_env_full = pyscf_jk_from_ctx(pdft_pyscf_ctx, D_env_orth)
                    else:
                        raise RuntimeError("Embedded CMS-PDFT requires full ERI or PySCF context Coulomb/exchange")

                    k_env_act = L_bp.T @ K_env_full @ L_bp
                    ao_eval_ab = STO6GAOEvaluator(pdft_full_ints.basis, n_prim=n_prim_pdft)
                    mol_grid_ab = build_molecular_grid(
                        all_z, all_xyz, grid_level=g_lvl, grid_prune=g_prune, radii_adjust=g_rad
                    )
                    modes_to_run = [s_mode] if s_mode is not None else (["s1", "s2"] if pdft_is_slab else ["s1"])
                    cms_out: Dict[str, Any] = {}
                    cms_mc_out: Dict[str, Any] = {}
                    for sm in modes_to_run:
                        r_cms_sm = evaluate_cms_pdft_embedded(
                            pdft_full_ints, ints, C_env_orth, L_bp, all_z, all_xyz,
                            Ci_pdft, Ca_pdft, nelec_act, civecs_ms,
                            coulomb_eval_fn=coul_fn,
                            weights=weights_ms,
                            k_env_act_ao=k_env_act,
                            functional=mc_pdft_func,
                            slab_mode=sm,
                            grid_level=g_lvl,
                            grid_prune=g_prune,
                            radii_adjust=g_rad,
                            rho_floor=g_floor,
                            n_prim=n_prim_pdft,
                            evaluator=ao_eval_ab,
                            grid=mol_grid_ab,
                            env_spin_channels=_env_sc,
                            fci_n_threads=fci_n_thr,
                        )
                        cms_out[sm] = r_cms_sm.to_dict()
                        if len(civecs_ms) == 1:
                            cms_mc_out[sm] = r_cms_sm.intermediate_states[0].to_dict()
                    state_dict["ms_pdft"] = cms_out[modes_to_run[0]] if len(modes_to_run) == 1 else cms_out
                    if len(civecs_ms) == 1:
                        state_dict["mc_pdft"] = cms_mc_out[modes_to_run[0]] if len(modes_to_run) == 1 else cms_mc_out
                else:
                    act_z = [int(_atomic_num(a)) for a in active_atoms]
                    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
                    r_cms = evaluate_cms_pdft(
                        ints, act_z, act_xyz, Ci_pdft, Ca_pdft, nelec_act, civecs_ms,
                        weights=weights_ms,
                        functional=mc_pdft_func,
                        grid_level=g_lvl,
                        grid_prune=g_prune,
                        radii_adjust=g_rad,
                        rho_floor=g_floor,
                        n_prim=n_prim_pdft,
                        fci_n_threads=fci_n_thr,
                    )
                    state_dict["ms_pdft"] = r_cms.to_dict()
                    if len(civecs_ms) == 1:
                        state_dict["mc_pdft"] = r_cms.intermediate_states[0].to_dict()
            elif mc_pdft_oo and model is not None and opt_res is not None and hasattr(opt_res, "x"):
                tr_cfg = default_oo_mc_pdft_trust_config(
                    max_iter=int(getattr(ctrl, "mc_pdft_opt_max_iter", 60)),
                    etol=float(getattr(ctrl, "mc_pdft_opt_etol", 1.0e-6)),
                    gtol=float(getattr(ctrl, "mc_pdft_opt_gtol", 1.0e-4)),
                    trust_radius=float(getattr(ctrl, "mc_pdft_trust_radius", 0.10)),
                    max_ref_rise_ha=float(getattr(ctrl, "mc_pdft_max_ref_rise_ha", 0.25)),
                    max_orb_rotation_rad=float(getattr(ctrl, "mc_pdft_max_orb_rotation_rad", 0.50)),
                    min_ci_overlap=float(getattr(ctrl, "mc_pdft_min_ci_overlap", 0.70)),
                )
                oo_cache_ao = bool(getattr(ctrl, "mc_pdft_cache_ao_grid", True))
                oo_skip_guard = bool(getattr(ctrl, "mc_pdft_skip_trial_grid_on_guard", True))
                fci_n_thr = int(getattr(ctrl, "fci_n_threads", 1))
                if is_embedded_pdft:
                    if has_core_only_pdft and core_mode != "exact_backprojected":
                        raise ValueError(
                            f"OO-MC-PDFT with frozen cores requires core_embedding='exact_backprojected' or 'all_electron', got {core_mode!r}."
                        )
                    if s_mode not in (None, "s1"):
                        raise ValueError(
                            f"OO-MC-PDFT Option J1 supports embedded slab_mode='s1' only, got {s_mode!r}."
                        )
                    all_z = [int(_atomic_num(a)) for a in pdft_atoms]
                    all_xyz = [[float(c) for c in a.xyz] for a in pdft_atoms]
                    env_sc_oo = pdft_env_sc
                    if env_sc_oo is not None:
                        C_env_orth = np.zeros((pdft_full_ints.nao, 0), dtype=float)
                    else:
                        Ge = 0.5 * (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env + (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env).T)
                        we, ve = np.linalg.eigh(Ge)
                        C_env_orth = pdft_C_env @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
                    if getattr(pdft_full_ints, "eri", None) is not None:
                        Jm_ab, _ = pdft_full_ints.jk_matrices()
                        coul_fn = lambda D_mat: (Jm_ab @ D_mat.ravel()).reshape(pdft_full_ints.nao, pdft_full_ints.nao)
                    elif getattr(pdft_full_ints, "eri_store", None) is not None:
                        coul_fn = pdft_full_ints.coulomb_from_density
                    elif pdft_pyscf_ctx is not None:
                        coul_fn = lambda D_mat: pyscf_jk_from_ctx(pdft_pyscf_ctx, D_mat)[0]
                    else:
                        raise RuntimeError("Embedded MC-PDFT requires full ERI or PySCF context Coulomb/exchange")

                    use_mm_ao = getattr(ints, "eri_storage_mode", "memory") == "memmap"
                    slab_ctx = build_frozen_slab_pdft_context(
                        pdft_full_ints,
                        ints,
                        C_env_orth,
                        L_bp,
                        all_z,
                        all_xyz,
                        coulomb_eval_fn=coul_fn,
                        grid_level=g_lvl,
                        grid_prune=g_prune,
                        radii_adjust=g_rad,
                        n_prim=n_prim_pdft,
                        cache_ao_grid=oo_cache_ao,
                        allow_ao_cache_memmap=use_mm_ao,
                        scratch_dir=scratch_dir_cfg,
                        env_spin_channels=env_sc_oo,
                    )
                    try:
                        oo_res = optimize_mc_pdft_orbitals(
                            model,
                            np.asarray(opt_res.x, dtype=float),
                            functional=mc_pdft_func,
                            grid_level=g_lvl,
                            grid_prune=g_prune,
                            radii_adjust=g_rad,
                            rho_floor=g_floor,
                            n_prim=n_prim_pdft,
                            slab_ctx=slab_ctx,
                            trust_config=tr_cfg,
                            is_slab=pdft_is_slab,
                            diag_hess_mode="pdft_fock",
                            cache_ao_grid=oo_cache_ao,
                            skip_trial_grid_on_guard=oo_skip_guard,
                            fci_n_threads=fci_n_thr,
                            allow_ao_cache_memmap=use_mm_ao,
                            scratch_dir=scratch_dir_cfg,
                        )
                    finally:
                        slab_ctx.close()
                else:
                    act_z = [int(_atomic_num(a)) for a in active_atoms]
                    act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
                    use_mm_ao = getattr(ints, "eri_storage_mode", "memory") == "memmap"
                    oo_res = optimize_mc_pdft_orbitals(
                        model,
                        np.asarray(opt_res.x, dtype=float),
                        functional=mc_pdft_func,
                        grid_level=g_lvl,
                        grid_prune=g_prune,
                        radii_adjust=g_rad,
                        rho_floor=g_floor,
                        n_prim=n_prim_pdft,
                        atom_z=act_z,
                        atom_xyz=act_xyz,
                        trust_config=tr_cfg,
                        is_slab=False,
                        diag_hess_mode="pdft_fock",
                        cache_ao_grid=oo_cache_ao,
                        skip_trial_grid_on_guard=oo_skip_guard,
                        fci_n_threads=fci_n_thr,
                        allow_ao_cache_memmap=use_mm_ao,
                        scratch_dir=scratch_dir_cfg,
                    )
                pdft_dict = oo_res.mc_pdft_result.to_dict()
                oo_summary = oo_res.summary_dict()
                if eff_mask_hops == 1 and strict_masks_ref is not None and is_core_flags_mh is not None:
                    tail_weights_info = compute_lowdin_tail_weights(
                        ints.S,
                        model.orbitals(oo_res.x_opt),
                        strict_masks_ref,
                        model.roles,
                        is_core_flags_mh,
                        mask_hops=1,
                    )
                    oo_summary["tail_weights"] = dict(tail_weights_info)
                    state_dict["tail_weights"] = dict(tail_weights_info)
                pdft_dict["orbital_optimization"] = oo_summary
                state_dict["mc_pdft"] = pdft_dict
                _mc_pdft_wf_attr = {
                    "basis": list(ints.basis),
                    "Ci": oo_res.Ci_opt,
                    "Ca": oo_res.Ca_opt,
                    "dm1_act": oo_res.dm1_act,
                    "dm2_act": oo_res.dm2_act,
                    "n_prim": n_prim_pdft,
                }
            elif is_embedded_pdft:
                if n_bath_active > 0 and rdm_info is not None and rdm_info.get("civecs_deg"):
                    from pyscf import fci as _fci_pdft

                    Ci_pdft = Ci_emb
                    Ca_pdft = Ca_emb
                    n_a_pdft = int(Ca_pdft.shape[1])
                    cvs_pdft = list(rdm_info["civecs_deg"])
                    inv_n_cv = 1.0 / float(len(cvs_pdft))
                    dm1a_sum = np.zeros((n_a_pdft, n_a_pdft), dtype=float)
                    dm1b_sum = np.zeros((n_a_pdft, n_a_pdft), dtype=float)
                    dm2_sum = np.zeros((n_a_pdft, n_a_pdft, n_a_pdft, n_a_pdft), dtype=float)
                    for _cv in cvs_pdft:
                        (_d1a, _d1b), (_d2aa, _d2ab, _d2bb) = _fci_pdft.direct_uhf.make_rdm12s(
                            _cv, n_a_pdft, nelec_act
                        )
                        dm1a_sum += _d1a
                        dm1b_sum += _d1b
                        dm2_sum += _d2aa + _d2ab + _d2ab.transpose(2, 3, 0, 1) + _d2bb
                    dm1a_avg = dm1a_sum * inv_n_cv
                    dm1b_avg = dm1b_sum * inv_n_cv
                    rdm_state = {
                        "dm1a_act": dm1a_avg,
                        "dm1b_act": dm1b_avg,
                        "dm1_act": dm1a_avg + dm1b_avg,
                        "dm2_act": dm2_sum * inv_n_cv,
                    }
                else:
                    rdm_state = solve_active_rdm12(ints, Ci_pdft, Ca_pdft, nelec_act)
                all_z = [int(_atomic_num(a)) for a in pdft_atoms]
                all_xyz = [[float(c) for c in a.xyz] for a in pdft_atoms]
                # Use exact spin-resolved environment density when spin-polarized spectators are present
                _env_sc = pdft_env_sc
                if _env_sc is not None:
                    C_env_orth = pdft_C_env
                    D_env_orth = pdft_D_env_tot
                else:
                    # S-orthonormalize pdft_C_env
                    Ge = 0.5 * (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env + (pdft_C_env.T @ pdft_full_ints.S @ pdft_C_env).T)
                    we, ve = np.linalg.eigh(Ge)
                    C_env_orth = pdft_C_env @ (ve @ np.diag(np.maximum(we, 1.0e-14) ** -0.5) @ ve.T)
                    D_env_orth = 2.0 * (C_env_orth @ C_env_orth.T)

                if getattr(pdft_full_ints, "eri", None) is not None:
                    Jm_ab, Km_ab = pdft_full_ints.jk_matrices()
                    coul_fn = lambda D_mat: (Jm_ab @ D_mat.ravel()).reshape(pdft_full_ints.nao, pdft_full_ints.nao)
                    K_env_full = (Km_ab @ D_env_orth.ravel()).reshape(pdft_full_ints.nao, pdft_full_ints.nao)
                elif getattr(pdft_full_ints, "eri_store", None) is not None:
                    coul_fn = pdft_full_ints.coulomb_from_density
                    _, K_env_full = pdft_full_ints.jk_from_density(D_env_orth)
                elif pdft_pyscf_ctx is not None:
                    coul_fn = lambda D_mat: pyscf_jk_from_ctx(pdft_pyscf_ctx, D_mat)[0]
                    _, K_env_full = pyscf_jk_from_ctx(pdft_pyscf_ctx, D_env_orth)
                else:
                    raise RuntimeError("Embedded MC-PDFT requires full ERI or PySCF context Coulomb/exchange")

                k_env_act = L_bp.T @ K_env_full @ L_bp
                ao_eval_ab = STO6GAOEvaluator(pdft_full_ints.basis, n_prim=n_prim_pdft)
                mol_grid_ab = build_molecular_grid(
                    all_z, all_xyz, grid_level=g_lvl, grid_prune=g_prune, radii_adjust=g_rad
                )
                modes_to_run = [s_mode] if s_mode is not None else (["s1", "s2"] if pdft_is_slab else ["s1"])
                emb_out: Dict[str, Any] = {}
                for sm in modes_to_run:
                    r_sm = evaluate_mc_pdft_embedded(
                        pdft_full_ints,
                        ints,
                        C_env_orth,
                        L_bp,
                        all_z,
                        all_xyz,
                        Ci_pdft,
                        Ca_pdft,
                        rdm_state["dm1_act"],
                        rdm_state["dm2_act"],
                        coulomb_eval_fn=coul_fn,
                        k_env_act_ao=k_env_act,
                        functional=mc_pdft_func,
                        slab_mode=sm,
                        grid_level=g_lvl,
                        grid_prune=g_prune,
                        radii_adjust=g_rad,
                        rho_floor=g_floor,
                        n_prim=n_prim_pdft,
                        evaluator=ao_eval_ab,
                        grid=mol_grid_ab,
                        env_spin_channels=_env_sc,
                        dm1a_act=rdm_state["dm1a_act"] if _env_sc is not None else None,
                        dm1b_act=rdm_state["dm1b_act"] if _env_sc is not None else None,
                    )
                    emb_out[sm] = r_sm.to_dict()
                state_dict["mc_pdft"] = emb_out[modes_to_run[0]] if len(modes_to_run) == 1 else emb_out
                _mc_pdft_wf_attr = {
                    "basis": list(ints.basis),
                    "Ci": Ci_pdft,
                    "Ca": Ca_pdft,
                    "dm1_act": rdm_state["dm1_act"],
                    "dm2_act": rdm_state["dm2_act"],
                    "n_prim": n_prim_pdft,
                }
            else:
                rdm_state = solve_active_rdm12(ints, Ci_pdft, Ca_pdft, nelec_act)
                act_z = [int(_atomic_num(a)) for a in active_atoms]
                act_xyz = [[float(c) for c in a.xyz] for a in active_atoms]
                r_pdft = evaluate_mc_pdft(
                    ints,
                    act_z,
                    act_xyz,
                    Ci_pdft,
                    Ca_pdft,
                    rdm_state["dm1_act"],
                    rdm_state["dm2_act"],
                    functional=mc_pdft_func,
                    grid_level=g_lvl,
                    grid_prune=g_prune,
                    radii_adjust=g_rad,
                    rho_floor=g_floor,
                    n_prim=n_prim_pdft,
                )
                state_dict["mc_pdft"] = r_pdft.to_dict()
                _mc_pdft_wf_attr = {
                    "basis": list(ints.basis),
                    "Ci": Ci_pdft,
                    "Ca": Ca_pdft,
                    "dm1_act": rdm_state["dm1_act"],
                    "dm2_act": rdm_state["dm2_act"],
                    "n_prim": n_prim_pdft,
                }
        else:
            _mc_pdft_wf_attr = None

        # Optional post-VB Pair-Domain PT2 evaluation (opt-in; zero PySCF; C1 alternative to MC-PDFT)
        if pt2_meth is not None and Xi_opt is not None and Xa_opt is not None:
            from phatpsy.pair_domain_pt2 import evaluate_pair_domain_pt2

            # Use active-region effective integrals (exact_backprojected on embedded slabs,
            # bare molecular integrals on all-electron systems)
            from phatpsy.correlation_remainder import _orthonormalize_spaces

            S_pt2 = np.asarray(ints.S, dtype=float)
            h_pt2 = np.asarray(ints.h, dtype=float)
            eri_pt2 = np.asarray(ints.eri, dtype=float)
            vnn_pt2 = float(ints.vnn)
            Ci_pt2, Ca_pt2 = _orthonormalize_spaces(
                np.asarray(Xi_opt, dtype=float),
                np.asarray(Xa_opt, dtype=float),
                S_pt2,
            )
            act_coords_pt2 = np.asarray([[float(c) for c in a.xyz] for a in active_atoms], dtype=float)
            is_emb_slab = bool(spectator_atoms) and core_mode == "exact_backprojected"

            # Infer chemical group labels from masks/atoms
            n_a_pt2 = Ca_pt2.shape[1]
            n_i_pt2 = Ci_pt2.shape[1]
            grp_labels_pt2: List[str] = []
            grp_atoms_pt2: List[set] = []
            pair_of_act_pt2: List[int] = []
            pair_of_inact_pt2: List[int] = []
            if masks and roles and len(masks) == len(roles):
                # Map each unique atom-set mask among active orbitals to a group
                mask_to_grp: Dict[Tuple[int, ...], int] = {}
                act_idx_c = 0
                inact_idx_c = 0
                for m_idx_arr, r_role in zip(masks, roles):
                    at_set = tuple(sorted({int(ints.atom_of[int(ao)]) for ao in m_idx_arr}))
                    if r_role == "active":
                        if at_set not in mask_to_grp:
                            g_id = len(grp_labels_pt2)
                            mask_to_grp[at_set] = g_id
                            lbl = "_".join(
                                str(getattr(active_atoms[a_i], "id", None) or f"{active_atoms[a_i].element}{a_i+1}")
                                for a_i in at_set
                            )
                            grp_labels_pt2.append(lbl)
                            grp_atoms_pt2.append(set(at_set))
                        pair_of_act_pt2.append(mask_to_grp[at_set])
                        act_idx_c += 1
                    else:
                        inact_idx_c += 1
                if not grp_labels_pt2:
                    grp_labels_pt2 = ["active"]
                    grp_atoms_pt2 = [set(range(len(active_atoms)))]
                for m_idx_arr, r_role in zip(masks, roles):
                    if r_role != "active":
                        at_s = {int(ints.atom_of[int(ao)]) for ao in m_idx_arr}
                        best_g = 0
                        best_ov = -1
                        for g_i, g_at in enumerate(grp_atoms_pt2):
                            ov = len(at_s & g_at)
                            if ov > best_ov:
                                best_ov = ov
                                best_g = g_i
                        pair_of_inact_pt2.append(best_g)
                if len(pair_of_act_pt2) != n_a_pt2:
                    pair_of_act_pt2 = [0] * n_a_pt2
                if len(pair_of_inact_pt2) != n_i_pt2:
                    pair_of_inact_pt2 = [0] * n_i_pt2
            else:
                grp_labels_pt2 = ["active"]
                grp_atoms_pt2 = [set(range(len(active_atoms)))]
                pair_of_act_pt2 = [0] * n_a_pt2
                pair_of_inact_pt2 = [0] * n_i_pt2

            pt2_feedback = bool(getattr(ctrl, "pt2_orbital_feedback", False))
            pt2_fast_k = bool(getattr(ctrl, "pt2_large_cas_fast_koopmans", False))
            if pt2_feedback and model is not None and opt_res is not None and hasattr(opt_res, "x"):
                from phatpsy.masked_trust_region import MaskedTrustRegionConfig
                from phatpsy.pair_domain_pt2_grad import optimize_pair_domain_pt2_orbitals

                tr_cfg = MaskedTrustRegionConfig(
                    max_iter=int(getattr(ctrl, "pt2_opt_max_iter", 25)),
                    etol=float(getattr(ctrl, "pt2_opt_etol", 1.0e-6)),
                    gtol=float(getattr(ctrl, "pt2_opt_gtol", 1.0e-4)),
                    ttol=float(getattr(ctrl, "pt2_opt_ttol", 1.0e-4)),
                    trust_radius=float(getattr(ctrl, "pt2_trust_radius", 0.10)),
                    denom_min=float(getattr(ctrl, "pt2_denom_min", 0.05)),
                    t_max=float(getattr(ctrl, "pt2_t_max", 0.25)),
                    max_ref_rise_ha=float(getattr(ctrl, "pt2_max_ref_rise_ha", 0.05)),
                    max_orb_rotation_rad=float(getattr(ctrl, "pt2_max_orb_rotation_rad", 0.50)),
                )
                fb_out = optimize_pair_domain_pt2_orbitals(
                    model,
                    np.asarray(opt_res.x, dtype=float),
                    e_vb_expected_ha=float(opt_res.fun),
                    pair_of_inact=pair_of_inact_pt2,
                    pair_of_act=pair_of_act_pt2,
                    pair_labels=grp_labels_pt2,
                    group_atoms=grp_atoms_pt2,
                    domain_tier=str(getattr(ctrl, "pt2_domain_tier", "tier_1")),
                    domain_mode=str(getattr(ctrl, "pt2_domain_mode", "fixed_path")),
                    integral_mode=str(getattr(ctrl, "pt2_integral_mode", "exact")),
                    tau_pair=float(getattr(ctrl, "pt2_tau_pair", 1.0e-6)),
                    tau_weak=float(getattr(ctrl, "pt2_tau_weak", 1.0e-8)),
                    tau_orth=float(getattr(ctrl, "pt2_tau_orth", 1.0e-6)),
                    level_shift=float(getattr(ctrl, "pt2_level_shift", 0.0)),
                    embedded_slab=is_emb_slab,
                    large_cas_fast_koopmans=pt2_fast_k,
                    trust_config=tr_cfg,
                )
                pt2_dict = fb_out["pt2_result"].to_dict()
                pt2_dict["orbital_feedback"] = {
                    k: v for k, v in fb_out.items()
                    if k not in ("pt2_result", "x_opt", "Ci_opt", "Ca_opt", "trust_result")
                }
                state_dict["pair_domain_pt2"] = pt2_dict
            else:
                r_pt2 = evaluate_pair_domain_pt2(
                    S_pt2,
                    h_pt2,
                    eri_pt2,
                    vnn_pt2,
                    Ci_pt2,
                    Ca_pt2,
                    tuple(nelec_act),
                    atom_of=ints.atom_of,
                    coords=act_coords_pt2,
                    pair_of_inact=pair_of_inact_pt2,
                    pair_of_act=pair_of_act_pt2,
                    pair_labels=grp_labels_pt2,
                    group_atoms=grp_atoms_pt2,
                    method=pt2_meth,
                    domain_tier=str(getattr(ctrl, "pt2_domain_tier", "tier_1")),
                    domain_mode=str(getattr(ctrl, "pt2_domain_mode", "fixed_path")),
                    integral_mode=str(getattr(ctrl, "pt2_integral_mode", "exact")),
                    tau_pair=float(getattr(ctrl, "pt2_tau_pair", 1.0e-6)),
                    tau_weak=float(getattr(ctrl, "pt2_tau_weak", 1.0e-8)),
                    tau_orth=float(getattr(ctrl, "pt2_tau_orth", 1.0e-6)),
                    level_shift=float(getattr(ctrl, "pt2_level_shift", 0.0)),
                    embedded_slab=is_emb_slab,
                    large_cas_fast_koopmans=pt2_fast_k,
                )
                state_dict["pair_domain_pt2"] = r_pt2.to_dict()

        if "mc_pdft" in state_dict or "pair_domain_pt2" in state_dict:
            from phatpsy.energy_decomposition import decompose_corrected_vb_energy

            eda_atom_ids = [str(a.id or a.element) for a in (list(active_atoms) + list(spectator_atoms))]
            state_dict["energy_decomposition"] = decompose_corrected_vb_energy(
                state_dict,
                atom_ids=eda_atom_ids,
                n_active_atoms=len(active_atoms),
                system_name=deck.title,
            )

        if tail_weights_info is not None and tail_weights_info.get("conjugated_pi_delocalization_warning"):
            import warnings
            warnings.warn(
                str(tail_weights_info.get("warning_message")),
                UserWarning,
                stacklevel=2,
            )

        state = CalculationState(state_dict, deck=deck)
        if _mc_pdft_wf_attr is not None:
            object.__setattr__(state, "_mc_pdft_wf", _mc_pdft_wf_attr)
        if rdm_info.get("state_average_weights") is not None and rdm_info.get("civecs_deg") is not None:
            object.__setattr__(state, "_sa_civecs", list(rdm_info["civecs_deg"]))
        grad_ctx: Optional[Dict[str, Any]] = None
        can_build_sto_grad = (
            return_grad_context
            and not uses_nico_pipeline
            and not used_localized_vb_model
            and not run_super_cycle
            and vb_ci_mode == "cas"
            and not vb_ci_sa_deg
            and entangled_bath_mode == "none"
            and integral_backend == "sto_ng"
            and vb_wf == "cas"
            and core_mode in ("all_electron", "exact_backprojected")
            and Xi_opt is not None
            and Xa_opt is not None
            and (
                not spectator_atoms
                or (
                    env_mode == "exact_backprojected"
                    and sc_proj_mode == "closed_shell"
                )
            )
        )
        if can_build_sto_grad:
            if spectator_atoms and ab_ints is not None and pyscf_ctx_ab is not None:
                grad_ints = ab_ints
                grad_pyscf_ctx = pyscf_ctx_ab
                C_env_grad = C_env_all if C_env_all is not None else np.zeros((ab_ints.nao, 0), dtype=float)
                atom_deck_indices = list(active_indices) + list(spectator_indices)
            elif (not spectator_atoms) and full_ints is not None and pyscf_ctx is not None:
                grad_ints = full_ints
                grad_pyscf_ctx = pyscf_ctx
                C_env_grad = (
                    C_core_active
                    if (core_mode == "exact_backprojected" and C_core_active.shape[1] > 0)
                    else np.zeros((full_ints.nao, 0), dtype=float)
                )
                atom_deck_indices = list(active_indices)
            else:
                grad_ints = None
                grad_pyscf_ctx = None
                C_env_grad = np.zeros((0, 0), dtype=float)
                atom_deck_indices = []

            if grad_ints is not None and grad_pyscf_ctx is not None:
                if core_mode == "exact_backprojected" or spectator_atoms:
                    Xi_clean = np.asarray(Xi_opt, dtype=float).copy()
                    Xa_clean = np.asarray(Xa_opt, dtype=float).copy()
                    offset_ia = 0
                    for ia, (a_act, b_act) in enumerate(zip(active_atoms, active_bases)):
                        nb_ia = len(b_act)
                        if ia in active_core_env_by_ia:
                            f_c = active_core_env_by_ia[ia]
                            C_c = f_c.C_occ
                            S_1c, _, _, _ = one_center_ao_matrices(b_act, float(_atomic_num(a_act)))
                            Sc_inv = np.linalg.inv(C_c.T @ S_1c @ C_c)
                            sl = slice(offset_ia, offset_ia + nb_ia)
                            if Xi_clean.shape[1] > 0:
                                Xi_clean[sl, :] -= C_c @ (Sc_inv @ (C_c.T @ (S_1c @ Xi_clean[sl, :])))
                            if Xa_clean.shape[1] > 0:
                                Xa_clean[sl, :] -= C_c @ (Sc_inv @ (C_c.T @ (S_1c @ Xa_clean[sl, :])))
                        offset_ia += nb_ia
                    n_grad_ao = grad_ints.nao
                    n_act_loc = Xi_clean.shape[0]
                    Xi_act_pad = np.zeros((n_grad_ao, Xi_clean.shape[1]), dtype=float)
                    Xi_act_pad[:n_act_loc, :] = Xi_clean
                    Xi_grad = np.hstack([C_env_grad, Xi_act_pad]) if C_env_grad.shape[1] > 0 else Xi_act_pad
                    Xa_grad = np.zeros((n_grad_ao, Xa_clean.shape[1]), dtype=float)
                    Xa_grad[:n_act_loc, :] = Xa_clean
                else:
                    Xi_grad = Xi_opt
                    Xa_grad = Xa_opt

                free_local_indices = [
                    k for k, di in enumerate(atom_deck_indices) if not deck.geometry[di].fixed
                ]
                env_spin_grad_ctx = env_grad_ref[0] if spectator_atoms else None
                sa_ctx: Optional[Dict[str, Any]] = None
                if (
                    sa_weights_ctrl is not None
                    and len(sa_weights_ctrl) > 1
                    and rdm_info.get("civecs_deg") is not None
                    and rdm_info.get("state_average_energies") is not None
                ):
                    sa_ctx = {
                        "model": model,
                        "x_opt": np.asarray(opt_res.x, dtype=float).copy(),
                        "weights": [float(w) for w in sa_weights_ctrl],
                        "civecs": [np.asarray(c, dtype=float).copy() for c in rdm_info["civecs_deg"]],
                        "root_energies": [float(e_r) for e_r in rdm_info["state_average_energies"]],
                        "target_root": getattr(ctrl, "state_target_root", None),
                        "core_mode": core_mode,
                        "spectator_atoms": bool(spectator_atoms),
                        "active_atoms": list(active_atoms),
                        "active_bases": list(active_bases),
                        "active_core_env_by_ia": dict(active_core_env_by_ia),
                        "C_env_grad": C_env_grad,
                        "has_env_spin_grad": env_spin_grad_ctx is not None,
                        "n_grad_ao": int(grad_ints.nao),
                        "n_act_loc": int(Xi_opt.shape[0]),
                        "fci_n_threads": getattr(ctrl, "fci_n_threads", None),
                    }
                grad_ctx = {
                    "ints": grad_ints,
                    "pyscf_ctx": grad_pyscf_ctx,
                    "Xi": (Xi_act_pad if (env_spin_grad_ctx is not None and (core_mode == "exact_backprojected" or spectator_atoms)) else Xi_grad),
                    "Xa": Xa_grad,
                    "nelec_act": nelec_act,
                    "atom_deck_indices": atom_deck_indices,
                    "free_local_indices": free_local_indices,
                    "env_spin_grad": env_spin_grad_ctx,
                    "sa_ctx": sa_ctx,
                    "_cleanup_objs": [
                        obj for obj in (ints, full_ints, ab_ints, pyscf_ctx_ab, pyscf_ctx)
                        if obj is not None and hasattr(obj, "close")
                    ],
                }
        if grad_ctx is None:
            if hasattr(ints, "close"):
                ints.close()
            if full_ints is not None and full_ints is not ints and hasattr(full_ints, "close"):
                full_ints.close()
            if ab_ints is not None and ab_ints is not ints and hasattr(ab_ints, "close"):
                ab_ints.close()
            if pyscf_ctx_ab is not None and hasattr(pyscf_ctx_ab, "close"):
                pyscf_ctx_ab.close()
            if pyscf_ctx is not None and pyscf_ctx is not pyscf_ctx_ab and hasattr(pyscf_ctx, "close"):
                pyscf_ctx.close()
        return state, grad_ctx

    def energy_and_gradient(
        self,
        deck: CalculationDeck,
        finite_diff_step: float = 1e-3,
        method: str = "auto",
        quiet: Optional[bool] = None,
        warm_orbitals: Optional[Sequence[np.ndarray]] = None,
        vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
        allow_large_auto_cas: Optional[bool] = None,
        max_auto_cas_determinants: Optional[int] = None,
    ) -> Tuple[CalculationState, np.ndarray]:
        """Compute both converged :class:`CalculationState` and nuclear gradient ``(natom, 3)`` in Ha/Bohr.

        When ``method`` is ``"auto"`` or ``"analytical"``/``"relaxed"`` and
        :meth:`has_analytical_gradient` is True (``STO-KG`` CAS MaskedVB with
        ``all_electron`` or ``exact_backprojected`` embedding), evaluates exact
        variational analytical gradients without finite-difference displacements.
        Otherwise falls back to warm-started central finite differences.
        """
        import copy

        is_quiet = self.quiet if quiet is None else quiet
        base_deck = copy.deepcopy(deck)
        base_deck.ensure_atom_ids()
        base_deck.resolve_coordinates()
        has_super_cycle = hasattr(base_deck, "has_super_cycle_spectators") and base_deck.has_super_cycle_spectators()
        if has_super_cycle and str(method).strip().lower() in ("analytical", "relaxed"):
            raise ValueError(
                "Analytical nuclear gradients are not valid when the spectator-equivalence super-cycle "
                "is active because the outer fixed-point omits dC_spec/dR response terms (R5). "
                "Use method='finite_difference' or opt out with fixed_state=True / "
                "control.spectator_update='frozen'."
            )
        for a in base_deck.geometry:
            if has_super_cycle and base_deck.spectator_update_mode_for(a) == "super_cycle":
                continue
            a.symmetry = None
            a.equivalent_to = None

        ctrl_g = getattr(base_deck, "control", None)
        if ctrl_g is not None and has_super_cycle:
            ctrl_g.super_cycle_etol = min(float(getattr(ctrl_g, "super_cycle_etol", 1.0e-6)), 1.0e-8)
            ctrl_g.super_cycle_dtol = min(float(getattr(ctrl_g, "super_cycle_dtol", 1.0e-5)), 1.0e-7)
            cur_vgt = getattr(ctrl_g, "vb_orbital_grad_tol", None)
            ctrl_g.vb_orbital_grad_tol = 1.0e-7 if cur_vgt is None else min(float(cur_vgt), 1.0e-7)
        if ctrl_g is not None:
            resolved_g, _ = resolve_vb_orbital_specs(base_deck, vb_orbital_specs)
            if resolved_g is not None:
                ctrl_g.vb_orbital_specs = resolved_g
            if allow_large_auto_cas is not None:
                ctrl_g.allow_large_auto_cas = bool(allow_large_auto_cas)
            if max_auto_cas_determinants is not None:
                if (
                    isinstance(max_auto_cas_determinants, bool)
                    or not isinstance(max_auto_cas_determinants, int)
                    or int(max_auto_cas_determinants) < 1
                ):
                    raise ValueError(
                        f"max_auto_cas_determinants must be a positive integer >= 1, got {max_auto_cas_determinants!r}."
                    )
                ctrl_g.max_auto_cas_determinants = int(max_auto_cas_determinants)
        is_casci_no_opt = (
            ctrl_g is not None
            and (
                (not bool(getattr(ctrl_g, "optimize_orbitals", True)))
                or int(getattr(ctrl_g, "max_cycles", 200)) == 0
            )
        )
        if is_casci_no_opt and str(method).strip().lower() in ("analytical", "relaxed"):
            raise ValueError(
                "Analytical nuclear gradients are not valid in zero-iteration CASCI mode "
                "(optimize_orbitals=False or max_cycles=0) because seed orbitals are not "
                "variationally stationary. Enable optimize_orbitals=True with max_cycles > 0, "
                "or call energy_and_gradient(..., method='finite_difference')."
            )

        use_analytic = (method != "finite_difference") and self.has_analytical_gradient(base_deck)
        ref_state, grad_ctx = self._solve_deck_internal(
            base_deck,
            quiet=is_quiet,
            warm_orbitals=warm_orbitals,
            return_grad_context=use_analytic,
            vb_orbital_specs=vb_orbital_specs,
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
        )

        n_atoms = len(base_deck.geometry)
        grad = np.zeros((n_atoms, 3), dtype=float)

        if use_analytic and grad_ctx is not None:
            try:
                grad_local = _compute_sto_ng_nuclear_gradient(grad_ctx)
            finally:
                _close_grad_ctx(grad_ctx)
            for loc_i, deck_idx in enumerate(grad_ctx["atom_deck_indices"]):
                if not base_deck.geometry[deck_idx].fixed:
                    grad[deck_idx] = grad_local[loc_i]
            return ref_state, grad

        warm = ref_state.get("localized_orbitals_embedded", ref_state.get("localized_orbitals"))
        h = float(finite_diff_step)
        for ia in range(n_atoms):
            atom = base_deck.geometry[ia]
            if atom.virtual or atom.fixed:
                continue
            for axis in range(3):
                dp = copy.deepcopy(base_deck)
                dm = copy.deepcopy(base_deck)
                for ja in range(n_atoms):
                    if ja != ia:
                        dp.geometry[ja].fixed = True
                        dm.geometry[ja].fixed = True
                dp.geometry[ia].xyz[axis] += h
                dm.geometry[ia].xyz[axis] -= h
                rp, _ = self._solve_deck_internal(
                    dp,
                    quiet=is_quiet,
                    warm_orbitals=warm,
                    return_grad_context=False,
                    skip_koopmans=True,
                    vb_orbital_specs=vb_orbital_specs,
                    allow_large_auto_cas=allow_large_auto_cas,
                    max_auto_cas_determinants=max_auto_cas_determinants,
                )
                rm, _ = self._solve_deck_internal(
                    dm,
                    quiet=is_quiet,
                    warm_orbitals=warm,
                    return_grad_context=False,
                    skip_koopmans=True,
                    vb_orbital_specs=vb_orbital_specs,
                    allow_large_auto_cas=allow_large_auto_cas,
                    max_auto_cas_determinants=max_auto_cas_determinants,
                )
                grad[ia, axis] = (float(rp["total_energy"]) - float(rm["total_energy"])) / (2.0 * h)

        return ref_state, grad

    def sa_root_gradients_and_nacme(
        self,
        deck: CalculationDeck,
        roots: Optional[Sequence[int]] = None,
        *,
        compute_nacme: bool = False,
        nacme_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        quiet: Optional[bool] = None,
        warm_orbitals: Optional[Sequence[np.ndarray]] = None,
        vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
        allow_large_auto_cas: Optional[bool] = None,
        max_auto_cas_determinants: Optional[int] = None,
        cpmcscf_rtol: float = 1.0e-11,
        cpmcscf_maxiter: int = 800,
    ) -> Dict[str, Any]:
        """Compute state-averaged, per-root, and optional interstate-coupling vectors in one SA solve.

        Runs a single converged ``SA-CASSCF`` / ``MaskedVB`` calculation and reuses one
        :class:`phatpsy.sa_cpmcscf.SACPMCSCFCache` across all requested root gradients
        ``dE_I / dR`` and interstate derivative couplings ``h_IJ^R`` (matching PySCF's
        ``nac.sacasscf(..., mult_ediff=True, use_etfs=True)`` Hellmann-Feynman convention).
        """
        import copy
        from phatpsy.sa_cpmcscf import build_sa_cpmcscf_cache, solve_sa_cpmcscf_from_cache

        is_quiet = self.quiet if quiet is None else quiet
        base_deck = copy.deepcopy(deck)
        base_deck.ensure_atom_ids()
        base_deck.resolve_coordinates()
        ctrl_g = getattr(base_deck, "control", None)
        if ctrl_g is None or getattr(ctrl_g, "state_weights", None) is None or len(ctrl_g.state_weights) < 2:
            raise ValueError(
                "sa_root_gradients_and_nacme requires control.state_weights with >= 2 roots."
            )
        if not self.has_analytical_gradient(base_deck):
            raise ValueError(
                "Analytical SA-CPMCSCF gradients are not available for this deck configuration."
            )
        if ctrl_g is not None:
            resolved_g, _ = resolve_vb_orbital_specs(base_deck, vb_orbital_specs)
            if resolved_g is not None:
                ctrl_g.vb_orbital_specs = resolved_g
            if allow_large_auto_cas is not None:
                ctrl_g.allow_large_auto_cas = bool(allow_large_auto_cas)
            if max_auto_cas_determinants is not None:
                ctrl_g.max_auto_cas_determinants = int(max_auto_cas_determinants)

        state, grad_ctx = self._solve_deck_internal(
            base_deck,
            quiet=is_quiet,
            warm_orbitals=warm_orbitals,
            return_grad_context=True,
            vb_orbital_specs=vb_orbital_specs,
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
        )
        if grad_ctx is None or grad_ctx.get("sa_ctx") is None:
            _close_grad_ctx(grad_ctx)
            raise RuntimeError("Failed to construct SA-CPMCSCF gradient context.")

        n_atoms = len(base_deck.geometry)
        sa_ctx = grad_ctx["sa_ctx"]
        n_roots = len(sa_ctx["weights"])
        req_roots = list(range(n_roots)) if roots is None else [int(r) for r in roots]
        if nacme_pairs is not None:
            req_pairs = [(int(i), int(j)) for i, j in nacme_pairs]
        elif compute_nacme:
            req_pairs = [(i, j) for i in range(n_roots) for j in range(i + 1, n_roots)]
        else:
            req_pairs = []

        def _scatter(g_loc: np.ndarray) -> np.ndarray:
            out = np.zeros((n_atoms, 3), dtype=float)
            for loc_i, deck_idx in enumerate(grad_ctx["atom_deck_indices"]):
                if not base_deck.geometry[deck_idx].fixed:
                    out[deck_idx] = g_loc[loc_i]
            return out

        root_grads: Dict[int, np.ndarray] = {}
        interstate_h: Dict[Tuple[int, int], np.ndarray] = {}
        nacme_ci: Dict[Tuple[int, int], np.ndarray] = {}
        diags: Dict[str, Any] = {}
        try:
            cache = build_sa_cpmcscf_cache(
                sa_ctx["model"],
                sa_ctx["x_opt"],
                sa_ctx["weights"],
                sa_ctx["civecs"],
                sa_ctx["root_energies"],
                n_threads=sa_ctx.get("fci_n_threads"),
            )
            # Compute SA gradient (zero response)
            sa_res = solve_sa_cpmcscf_from_cache(cache, mode="sa_average")
            g_sa_loc = _compute_sto_ng_nuclear_gradient_with_sa_result(grad_ctx, sa_res)
            g_sa = _scatter(g_sa_loc)

            e_roots = [float(e_r) for e_r in sa_ctx["root_energies"]]
            sa_energy = float(sum(w * e_r for w, e_r in zip(sa_ctx["weights"], e_roots)))

            for r_i in req_roots:
                res_i = solve_sa_cpmcscf_from_cache(
                    cache, mode="state_specific", target_root=r_i,
                    rtol=cpmcscf_rtol, maxiter=cpmcscf_maxiter,
                )
                g_i_loc = _compute_sto_ng_nuclear_gradient_with_sa_result(grad_ctx, res_i)
                root_grads[r_i] = _scatter(g_i_loc)
                diags[f"root_{r_i}"] = {
                    "converged": res_i.converged,
                    "residual_norm": res_i.residual_norm,
                    "rhs_norm": res_i.rhs_norm,
                    "n_iter": res_i.n_iter,
                    "solver_used": res_i.solver_used,
                }

            for pair in req_pairs:
                ri, rj = pair
                res_ij = solve_sa_cpmcscf_from_cache(
                    cache, mode="nacme", pair_roots=(ri, rj),
                    rtol=cpmcscf_rtol, maxiter=cpmcscf_maxiter,
                )
                h_ij_loc = _compute_sto_ng_nuclear_gradient_with_sa_result(grad_ctx, res_ij)
                h_ij = _scatter(h_ij_loc)
                interstate_h[(ri, rj)] = h_ij
                de_ji = e_roots[rj] - e_roots[ri]
                if abs(de_ji) > 1.0e-12:
                    nacme_ci[(ri, rj)] = h_ij / de_ji
                diags[f"nacme_{ri}_{rj}"] = {
                    "converged": res_ij.converged,
                    "residual_norm": res_ij.residual_norm,
                    "rhs_norm": res_ij.rhs_norm,
                    "n_iter": res_ij.n_iter,
                    "solver_used": res_ij.solver_used,
                }
        finally:
            _close_grad_ctx(grad_ctx)

        return {
            "state": state,
            "sa_energy_ha": sa_energy,
            "root_energies_ha": e_roots,
            "sa_gradient": g_sa,
            "root_gradients": root_grads,
            "interstate_couplings": interstate_h,
            "nacme_ci": nacme_ci,
            "cpmcscf_diagnostics": diags,
        }

    def gradient(
        self,
        deck: CalculationDeck,
        finite_diff_step: float = 1e-3,
        quiet: Optional[bool] = None,
        method: str = "auto",
        warm_orbitals: Optional[Sequence[np.ndarray]] = None,
        vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
        allow_large_auto_cas: Optional[bool] = None,
        max_auto_cas_determinants: Optional[int] = None,
    ) -> np.ndarray:
        """Compute Cartesian nuclear gradient ``(natom, 3)`` in Hartree/Bohr."""
        _, grad = self.energy_and_gradient(
            deck,
            finite_diff_step=finite_diff_step,
            method=method,
            quiet=quiet,
            warm_orbitals=warm_orbitals,
            vb_orbital_specs=vb_orbital_specs,
            allow_large_auto_cas=allow_large_auto_cas,
            max_auto_cas_determinants=max_auto_cas_determinants,
        )
        return grad


def _close_grad_ctx(grad_ctx: Optional[Dict[str, Any]]) -> None:
    """Safely close unique integral/PySCF resources held by ``grad_ctx``."""
    if not grad_ctx:
        return
    seen: set[int] = set()
    candidates = list(grad_ctx.get("_cleanup_objs") or [])
    if grad_ctx.get("pyscf_ctx") is not None:
        candidates.append(grad_ctx["pyscf_ctx"])
    for obj in candidates:
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        if hasattr(obj, "close"):
            try:
                obj.close()
            except Exception:
                pass


def _map_delta_x_to_grad_space(
    sa_ctx: Dict[str, Any],
    delta_Xi_opt: np.ndarray,
    delta_Xa_opt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the identical core projection and padding used to build ``(Xi_grad, Xa_grad)``."""
    core_mode = sa_ctx["core_mode"]
    spectator_atoms = bool(sa_ctx["spectator_atoms"])
    if not (core_mode == "exact_backprojected" or spectator_atoms):
        return np.asarray(delta_Xi_opt, dtype=float), np.asarray(delta_Xa_opt, dtype=float)

    dXi_c = np.asarray(delta_Xi_opt, dtype=float).copy()
    dXa_c = np.asarray(delta_Xa_opt, dtype=float).copy()
    active_atoms = sa_ctx["active_atoms"]
    active_bases = sa_ctx["active_bases"]
    active_core_env_by_ia = sa_ctx["active_core_env_by_ia"]
    offset_ia = 0
    for ia, (a_act, b_act) in enumerate(zip(active_atoms, active_bases)):
        nb_ia = len(b_act)
        if ia in active_core_env_by_ia:
            f_c = active_core_env_by_ia[ia]
            C_c = f_c.C_occ
            S_1c, _, _, _ = one_center_ao_matrices(b_act, float(_atomic_num(a_act)))
            Sc_inv = np.linalg.inv(C_c.T @ S_1c @ C_c)
            sl = slice(offset_ia, offset_ia + nb_ia)
            if dXi_c.shape[1] > 0:
                dXi_c[sl, :] -= C_c @ (Sc_inv @ (C_c.T @ (S_1c @ dXi_c[sl, :])))
            if dXa_c.shape[1] > 0:
                dXa_c[sl, :] -= C_c @ (Sc_inv @ (C_c.T @ (S_1c @ dXa_c[sl, :])))
        offset_ia += nb_ia

    n_grad_ao = int(sa_ctx["n_grad_ao"])
    n_act_loc = int(sa_ctx["n_act_loc"])
    dXi_pad = np.zeros((n_grad_ao, dXi_c.shape[1]), dtype=float)
    dXi_pad[:n_act_loc, :] = dXi_c
    dXa_pad = np.zeros((n_grad_ao, dXa_c.shape[1]), dtype=float)
    dXa_pad[:n_act_loc, :] = dXa_c

    C_env_grad = sa_ctx["C_env_grad"]
    has_env_spin_grad = bool(sa_ctx["has_env_spin_grad"])
    if (not has_env_spin_grad) and C_env_grad.shape[1] > 0:
        dXi_grad = np.hstack([np.zeros((n_grad_ao, C_env_grad.shape[1]), dtype=float), dXi_pad])
    else:
        dXi_grad = dXi_pad
    return dXi_grad, dXa_pad


def _compute_sto_ng_nuclear_gradient_with_sa_result(
    grad_ctx: Dict[str, Any],
    sa_res: Any,
) -> np.ndarray:
    """Evaluate nuclear gradient or interstate coupling from a solved ``SACPMCSCFResult``."""
    ints = grad_ctx["ints"]
    ctx: PySCFSTOContext = grad_ctx["pyscf_ctx"]
    Xi = grad_ctx["Xi"]
    Xa = grad_ctx["Xa"]
    nelec_act = grad_ctx["nelec_act"]
    sa_ctx = grad_ctx["sa_ctx"]

    mol = ctx.mol
    aoslices = mol.aoslice_by_atom()
    n_all_atoms = len(aoslices)
    free_local = list(grad_ctx.get("free_local_indices", list(range(n_all_atoms))))
    if len(free_local) == 0:
        return np.zeros((n_all_atoms, 3), dtype=float)

    dXi_g, dXa_g = _map_delta_x_to_grad_space(sa_ctx, sa_res.delta_Xi, sa_res.delta_Xa)
    sa_grad_data = {
        "include_core": bool(sa_res.include_core),
        "dm1a_eff": sa_res.dm1a_eff,
        "dm1b_eff": sa_res.dm1b_eff,
        "dm2_eff": sa_res.dm2_eff,
        "dm1a_sa": sa_res.dm1a_sa,
        "dm1b_sa": sa_res.dm1b_sa,
        "dm2_sa": sa_res.dm2_sa,
        "delta_Xi": dXi_g,
        "delta_Xa": dXa_g,
    }
    inter = cas_nuclear_gradient_intermediates(
        Xi, Xa, ints, nelec_act, pyscf_ctx=ctx,
        env_spin_grad=grad_ctx.get("env_spin_grad"),
        sa_grad_data=sa_grad_data,
    )
    return _eval_sto_ng_grad_from_inter(ctx, inter, free_local)


def _compute_sto_ng_nuclear_gradient(grad_ctx: Dict[str, Any]) -> np.ndarray:
    """Compute exact variational nuclear gradient ``(n_atoms, 3)`` in Ha/Bohr from PySCF ``STO-KG`` context."""
    ints = grad_ctx["ints"]
    ctx: PySCFSTOContext = grad_ctx["pyscf_ctx"]
    Xi = grad_ctx["Xi"]
    Xa = grad_ctx["Xa"]
    nelec_act = grad_ctx["nelec_act"]

    mol = ctx.mol
    aoslices = mol.aoslice_by_atom()
    n_all_atoms = len(aoslices)
    free_local = list(grad_ctx.get("free_local_indices", list(range(n_all_atoms))))
    if len(free_local) == 0:
        return np.zeros((n_all_atoms, 3), dtype=float)

    sa_ctx = grad_ctx.get("sa_ctx")
    if sa_ctx is not None:
        from phatpsy.sa_cpmcscf import solve_sa_cpmcscf

        t_root = sa_ctx.get("target_root")
        sa_res = solve_sa_cpmcscf(
            sa_ctx["model"],
            sa_ctx["x_opt"],
            sa_ctx["weights"],
            sa_ctx["civecs"],
            sa_ctx["root_energies"],
            mode=("sa_average" if t_root is None else "state_specific"),
            target_root=t_root,
            n_threads=sa_ctx.get("fci_n_threads"),
        )
        grad_all = _compute_sto_ng_nuclear_gradient_with_sa_result(grad_ctx, sa_res)
        if getattr(ctx, "_eri_s8", None) is not None:
            ctx._eri_s8 = None
        return grad_all

    inter = cas_nuclear_gradient_intermediates(
        Xi, Xa, ints, nelec_act, pyscf_ctx=ctx, env_spin_grad=grad_ctx.get("env_spin_grad")
    )
    if getattr(ctx, "_eri_s8", None) is not None:
        ctx._eri_s8 = None
    return _eval_sto_ng_grad_from_inter(ctx, inter, free_local)


def _eval_sto_ng_grad_from_inter(
    ctx: PySCFSTOContext,
    inter: Dict[str, Any],
    free_local: List[int],
) -> np.ndarray:
    """Contract AO derivative integrals with Lagrangian intermediates to obtain ``(n_atoms, 3)``."""
    mol = ctx.mol
    aoslices = mol.aoslice_by_atom()
    n_all_atoms = len(aoslices)
    D_tot = inter["D_tot"]
    dE_dS = inter["dE_dS"]
    Pa = inter["Pa"]
    Ca = inter["Ca"]
    dm2 = inter["dm2"]
    is_spin_split = bool(inter.get("is_spin_split", False))
    use_gen_2e = bool(inter.get("use_general_2e", False))
    has_orb_resp = bool(inter.get("has_orbital_response", False))
    include_core = bool(inter.get("include_core", True))

    ao_map = ctx.ao_map
    nao_py = int(ao_map.shape[0])
    n_act = int(Ca.shape[1])

    D_py = ao_map @ D_tot @ ao_map.T
    dS_py = ao_map @ dE_dS @ ao_map.T
    Pa_py = ao_map @ Pa @ ao_map.T
    Ca_py = ao_map @ Ca if n_act > 0 else np.zeros((nao_py, 0), dtype=float)
    if use_gen_2e:
        coul_pairs_py = [
            (float(c), ao_map @ L @ ao_map.T, ao_map @ R @ ao_map.T)
            for c, L, R in inter["coul_pairs"]
        ]
        exch_pairs_py = [
            (float(c), ao_map @ L @ ao_map.T, ao_map @ R @ ao_map.T)
            for c, L, R in inter["exch_pairs"]
        ]
        dCa_py = (ao_map @ inter["dCa"]) if (has_orb_resp and n_act > 0) else None
        dm2_sa = inter.get("dm2_sa") if has_orb_resp else None
        Da_py = Db_py = Pa_a_py = Pa_b_py = None
    elif is_spin_split:
        Da_py = ao_map @ inter["D_tot_a"] @ ao_map.T
        Db_py = ao_map @ inter["D_tot_b"] @ ao_map.T
        if n_act > 0:
            Pa_a_py = ao_map @ inter["Pa_a"] @ ao_map.T
            Pa_b_py = ao_map @ inter["Pa_b"] @ ao_map.T
        else:
            Pa_a_py = None
            Pa_b_py = None
        coul_pairs_py = []
        exch_pairs_py = []
        dCa_py = None
        dm2_sa = None
    else:
        Da_py = None
        Db_py = None
        Pa_a_py = None
        Pa_b_py = None
        coul_pairs_py = []
        exch_pairs_py = []
        dCa_py = None
        dm2_sa = None

    s1 = -mol.intor("int1e_ipovlp")
    h1_ip = -(mol.intor("int1e_ipkin") + mol.intor("int1e_ipnuc"))

    tril_r, tril_c = np.tril_indices(nao_py)
    off_w = np.where(tril_r == tril_c, 1.0, 2.0)
    D_tril_w = D_py[tril_r, tril_c] * off_w
    tril_diff = tril_r != tril_c
    if use_gen_2e:
        coul_R_tril_w = [R[tril_r, tril_c] * off_w for _, _, R in coul_pairs_py]
        coul_L_tril_w = [L[tril_r, tril_c] * off_w for _, L, _ in coul_pairs_py]
        Pa_tril_w = None
    elif n_act > 0:
        Pa_tril_w = Pa_py[tril_r, tril_c] * off_w
        coul_R_tril_w = []
        coul_L_tril_w = []
    else:
        Pa_tril_w = None
        coul_R_tril_w = []
        coul_L_tril_w = []
    if n_act > 0:
        Ca2_tril_sym = np.where(
            tril_diff[:, None, None],
            Ca_py[tril_r, :, None] * Ca_py[tril_c, None, :] + Ca_py[tril_c, :, None] * Ca_py[tril_r, None, :],
            Ca_py[tril_r, :, None] * Ca_py[tril_c, None, :],
        ).reshape(tril_r.size, n_act * n_act)
        if dCa_py is not None:
            CadCa_tril_sym = np.where(
                tril_diff[:, None, None],
                Ca_py[tril_r, :, None] * dCa_py[tril_c, None, :] + Ca_py[tril_c, :, None] * dCa_py[tril_r, None, :],
                Ca_py[tril_r, :, None] * dCa_py[tril_c, None, :],
            ).reshape(tril_r.size, n_act * n_act)
        else:
            CadCa_tril_sym = None
    else:
        Ca2_tril_sym = None
        CadCa_tril_sym = None

    # Partition shells into chunks (<= ~18 AOs per chunk) for parallel GIL-free int2e_ip1 evaluation
    nbas = int(mol.nbas)
    ao_loc = mol.ao_loc_nr()
    q_chunks: List[Tuple[int, int]] = []
    sq = 0
    while sq < nbas:
        sq_end = sq + 1
        while sq_end < nbas and (int(ao_loc[sq_end + 1]) - int(ao_loc[sq])) <= 18:
            sq_end += 1
        q_chunks.append((sq, sq_end))
        sq = sq_end

    charges = np.asarray(ctx.charges, dtype=float)
    coords = np.asarray(ctx.coords, dtype=float)
    grad_all = np.zeros((n_all_atoms, 3), dtype=float)

    from concurrent.futures import ThreadPoolExecutor
    import os

    ip_tasks: List[Tuple[int, int, int]] = []
    for ia in free_local:
        sh0, sh1 = int(aoslices[ia, 0]), int(aoslices[ia, 1])
        p0, p1 = int(aoslices[ia, 2]), int(aoslices[ia, 3])
        if p1 > p0 and sh1 > sh0:
            for sq0, sq1 in q_chunks:
                ip_tasks.append((ia, sq0, sq1))

    def _eval_ip_chunk(task: Tuple[int, int, int]) -> Tuple[int, np.ndarray]:
        ia, sq0, sq1 = task
        sh0, sh1 = int(aoslices[ia, 0]), int(aoslices[ia, 1])
        p0, p1 = int(aoslices[ia, 2]), int(aoslices[ia, 3])
        q0, q1 = int(ao_loc[sq0]), int(ao_loc[sq1])
        np_ia = p1 - p0
        nq_c = q1 - q0
        ip_slice = -mol.intor(
            "int2e_ip1",
            aosym="s2kl",
            shls_slice=(sh0, sh1, sq0, sq1, 0, nbas, 0, nbas),
        )
        g_part = np.zeros(3, dtype=float)
        D_pq = D_py[p0:p1, q0:q1]
        D_p = D_py[p0:p1, :]
        D_qr_flat = D_py[q0:q1, :].ravel()
        Pa_pq = Pa_py[p0:p1, q0:q1] if n_act > 0 else None
        Pa_p = Pa_py[p0:p1, :] if n_act > 0 else None
        Pa_qr_flat = Pa_py[q0:q1, :].ravel() if n_act > 0 else None
        Ca_p = Ca_py[p0:p1, :] if n_act > 0 else None
        Ca_q = Ca_py[q0:q1, :] if n_act > 0 else None

        buf = np.empty((np_ia, nq_c, nao_py, nao_py), dtype=float)
        if use_gen_2e:
            ex_cols = []
            for _, L_e, R_e in exch_pairs_py:
                ex_cols.append(R_e[q0:q1, :].ravel())
                ex_cols.append(L_e[q0:q1, :].ravel())
            ex_rhs = np.column_stack(ex_cols) if ex_cols else None
            dCa_p = dCa_py[p0:p1, :] if dCa_py is not None else None
            dCa_q = dCa_py[q0:q1, :] if dCa_py is not None else None
        elif is_spin_split:
            Da_p = Da_py[p0:p1, :]
            Db_p = Db_py[p0:p1, :]
            if n_act > 0:
                Pa_a_p = Pa_a_py[p0:p1, :]
                Pa_b_p = Pa_b_py[p0:p1, :]
                ex_rhs = np.column_stack((
                    Da_py[q0:q1, :].ravel(),
                    Db_py[q0:q1, :].ravel(),
                    Pa_a_py[q0:q1, :].ravel(),
                    Pa_b_py[q0:q1, :].ravel(),
                ))
            else:
                ex_rhs = np.column_stack((
                    Da_py[q0:q1, :].ravel(),
                    Db_py[q0:q1, :].ravel(),
                ))
        elif n_act > 0:
            DPa_qr = np.column_stack((D_qr_flat, Pa_qr_flat))
        for x in range(3):
            ip_x = ip_slice[x]
            ip_2d = ip_x.reshape(np_ia * nq_c, tril_r.size)
            if use_gen_2e:
                val = 0.0
                for idx_c, (coeff_c, L_c, R_c) in enumerate(coul_pairs_py):
                    J_R = (ip_2d @ coul_R_tril_w[idx_c]).reshape(np_ia, nq_c)
                    J_L = (ip_2d @ coul_L_tril_w[idx_c]).reshape(np_ia, nq_c)
                    val += 2.0 * coeff_c * (
                        float(np.sum(L_c[p0:p1, q0:q1] * J_R))
                        + float(np.sum(R_c[p0:p1, q0:q1] * J_L))
                    )
                if ex_rhs is not None:
                    buf[:, :, tril_r, tril_c] = ip_x
                    buf[:, :, tril_c, tril_r] = ip_x
                    buf_ex_2d = buf.transpose(0, 3, 1, 2).reshape(np_ia * nao_py, nq_c * nao_py)
                    K_all = buf_ex_2d @ ex_rhs
                    for idx_e, (coeff_e, L_e, R_e) in enumerate(exch_pairs_py):
                        K_R = K_all[:, 2 * idx_e].reshape(np_ia, nao_py)
                        K_L = K_all[:, 2 * idx_e + 1].reshape(np_ia, nao_py)
                        val += 2.0 * coeff_e * (
                            float(np.sum(L_e[p0:p1, :] * K_R))
                            + float(np.sum(R_e[p0:p1, :] * K_L))
                        )
                if n_act > 0:
                    V_pqvw = (ip_2d @ Ca2_tril_sym).reshape(np_ia, nq_c, n_act, n_act)
                    W_pt = np.einsum("pqvw,tuvw,qu->pt", V_pqvw, dm2, Ca_q, optimize=True)
                    val += 2.0 * float(np.sum(Ca_p * W_pt))
                    if dCa_py is not None and dm2_sa is not None:
                        W_sa_1 = np.einsum("pqvw,tuvw,qu->pt", V_pqvw, dm2_sa, Ca_q, optimize=True)
                        W_sa_2 = np.einsum("pqvw,tuvw,qu->pt", V_pqvw, dm2_sa, dCa_q, optimize=True)
                        V_pqvw_d = (ip_2d @ CadCa_tril_sym).reshape(np_ia, nq_c, n_act, n_act)
                        W_sa_34 = np.einsum("pqvw,tuvw,qu->pt", V_pqvw_d, dm2_sa, Ca_q, optimize=True)
                        val += (
                            2.0 * float(np.sum(dCa_p * W_sa_1))
                            + 2.0 * float(np.sum(Ca_p * W_sa_2))
                            + 4.0 * float(np.sum(Ca_p * W_sa_34))
                        )
                g_part[x] = val
                continue

            J_D = (ip_2d @ D_tril_w).reshape(np_ia, nq_c)
            if n_act > 0:
                J_P = (ip_2d @ Pa_tril_w).reshape(np_ia, nq_c)
                V_pqvw = (ip_2d @ Ca2_tril_sym).reshape(np_ia, nq_c, n_act, n_act)

            buf[:, :, tril_r, tril_c] = ip_x
            buf[:, :, tril_c, tril_r] = ip_x
            buf_ex_2d = buf.transpose(0, 3, 1, 2).reshape(np_ia * nao_py, nq_c * nao_py)
            if is_spin_split:
                K_all = buf_ex_2d @ ex_rhs
                K_Da = K_all[:, 0].reshape(np_ia, nao_py)
                K_Db = K_all[:, 1].reshape(np_ia, nao_py)
                if n_act > 0:
                    K_Pa_a = K_all[:, 2].reshape(np_ia, nao_py)
                    K_Pa_b = K_all[:, 3].reshape(np_ia, nao_py)
                    W_pt = np.einsum("pqvw,tuvw,qu->pt", V_pqvw, dm2, Ca_q, optimize=True)
                    val = (
                        2.0 * float(np.sum(D_pq * J_D))
                        - 2.0 * float(np.sum(Pa_pq * J_P))
                        - 2.0 * float(np.sum(Da_p * K_Da))
                        - 2.0 * float(np.sum(Db_p * K_Db))
                        + 2.0 * float(np.sum(Pa_a_p * K_Pa_a))
                        + 2.0 * float(np.sum(Pa_b_p * K_Pa_b))
                        + 2.0 * float(np.sum(Ca_p * W_pt))
                    )
                else:
                    val = (
                        2.0 * float(np.sum(D_pq * J_D))
                        - 2.0 * float(np.sum(Da_p * K_Da))
                        - 2.0 * float(np.sum(Db_p * K_Db))
                    )
            elif n_act > 0:
                K_both = buf_ex_2d @ DPa_qr
                K_D = K_both[:, 0].reshape(np_ia, nao_py)
                K_P = K_both[:, 1].reshape(np_ia, nao_py)
                val = (
                    2.0 * float(np.sum(D_pq * J_D))
                    - float(np.sum(D_p * K_D))
                    - (2.0 * float(np.sum(Pa_pq * J_P)) - float(np.sum(Pa_p * K_P)))
                )
                W_pt = np.einsum("pqvw,tuvw,qu->pt", V_pqvw, dm2, Ca_q, optimize=True)
                val += 2.0 * float(np.sum(Ca_p * W_pt))
            else:
                K_D = (buf_ex_2d @ D_qr_flat).reshape(np_ia, nao_py)
                val = 2.0 * float(np.sum(D_pq * J_D)) - float(np.sum(D_p * K_D))
            g_part[x] = val
        return ia, g_part

    g_2e_by_atom: Dict[int, np.ndarray] = {ia: np.zeros(3, dtype=float) for ia in free_local}
    workers = min(os.cpu_count() or 4, 12)
    if ip_tasks:
        if workers <= 1 or len(ip_tasks) < 2:
            for t in ip_tasks:
                ia_t, gp = _eval_ip_chunk(t)
                g_2e_by_atom[ia_t] += gp
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for ia_t, gp in ex.map(_eval_ip_chunk, ip_tasks):
                    g_2e_by_atom[ia_t] += gp

    for ia in free_local:
        p0, p1 = int(aoslices[ia, 2]), int(aoslices[ia, 3])
        g1_kin_nuc = 2.0 * np.einsum("xab,ab->x", h1_ip[:, p0:p1, :], D_py[p0:p1, :])
        with mol.with_rinv_at_nucleus(ia):
            rinv_ip = mol.intor("int1e_iprinv")
        g1_hf = -2.0 * charges[ia] * np.einsum("xab,ab->x", rinv_ip, D_py)
        g_ovlp = 2.0 * np.einsum("xab,ab->x", s1[:, p0:p1, :], dS_py[p0:p1, :])
        g_2e = g_2e_by_atom[ia]

        g_vnn = np.zeros(3, dtype=float)
        if include_core:
            for ib in range(n_all_atoms):
                if ib == ia:
                    continue
                dR = coords[ia] - coords[ib]
                r2 = float(np.dot(dR, dR))
                if r2 > 1e-24:
                    g_vnn -= (charges[ia] * charges[ib]) * (r2 ** -1.5) * dR
        grad_all[ia] = g1_kin_nuc + g1_hf + g_ovlp + g_2e + g_vnn

    return grad_all


def run_localized_vb(
    deck: CalculationDeck,
    quiet: bool = True,
    compare_regimes: bool = False,
    warm_orbitals: Optional[Sequence[np.ndarray]] = None,
    vb_orbital_specs: Optional[Sequence[Dict[str, Any]]] = None,
    allow_large_auto_cas: Optional[bool] = None,
    max_auto_cas_determinants: Optional[int] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> CalculationState:
    """Convenience wrapper executing :class:`LocalizedVBDriver` on ``deck``."""
    return LocalizedVBDriver(quiet=quiet).run_deck(
        deck,
        quiet=quiet,
        compare_regimes=compare_regimes,
        warm_orbitals=warm_orbitals,
        vb_orbital_specs=vb_orbital_specs,
        allow_large_auto_cas=allow_large_auto_cas,
        max_auto_cas_determinants=max_auto_cas_determinants,
        progress_callback=progress_callback,
    )
