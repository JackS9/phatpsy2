"""
PHATPSY 2.0: Exact-integral localized-orbital valence bond for a bonded pair of atoms
(option B of the two-center plan; exploratory, branch ``two-center-wip``).

Wavefunction (perfect-pairing VB with strictly one-center orbitals)::

    Psi = A[ (inactive core / lone-pair orbitals, doubly occupied)
             x prod_k ( a_k(1) b_k(2) + b_k(1) a_k(2) ) (alpha beta - beta alpha) ]

* every orbital is expanded only in the STOs of its own atom (PHATPSY locality);
* a_k lives on atom A, b_k on atom B (one spin-coupled pair per bond);
* the energy is the exact expectation value of the bare-nucleus Hamiltonian, using
  exact one- and two-center integrals from :mod:`phatpsy.two_center_integrals`
  (no model potential, no Phillips-Kleinman projector, no fitted parameters).

Expanding the pair functions gives 2^n spin-separated determinants with coefficient +1;
matrix elements between nonorthogonal determinants follow the Loewdin rules with
transition density matrices gamma = C_I (M^-1)^T C_J^T,  M = C_I^T S C_J.

The same AO integrals can be handed to PySCF (:func:`pyscf_mean_field`) for RHF / UHF
/ CASSCF references in an identical basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from phatpsy.two_center_integrals import STO, ProlateGrid, eri_tensor


# ---------------------------------------------------------------------------
# AO integrals
# ---------------------------------------------------------------------------

@dataclass
class AOIntegrals:
    basis: List[STO]
    atom_of: np.ndarray          # atom index (0 = A, 1 = B) of each AO
    S: np.ndarray
    T: np.ndarray
    V_A: np.ndarray              # -Z_A / r_A
    V_B: np.ndarray              # -Z_B / r_B
    eri: Optional[np.ndarray]    # (pq|rs), chemists' notation (None when out-of-core memmap)
    z: Tuple[float, float]
    R: float
    _Jmat: Optional[np.ndarray] = field(default=None, repr=False)
    _Kmat: Optional[np.ndarray] = field(default=None, repr=False)
    eri_store: Optional[Any] = field(default=None, repr=False)
    eri_storage_mode: str = "memory"

    @property
    def h(self) -> np.ndarray:
        return self.T + self.V_A + self.V_B

    @property
    def vnn(self) -> float:
        return self.z[0] * self.z[1] / self.R

    @property
    def nao(self) -> int:
        return len(self.basis)

    def has_eri(self) -> bool:
        return self.eri is not None or self.eri_store is not None

    def jk_matrices(self):
        """Reshaped ERIs so that J(g) = Jmat @ g.ravel(), K(g) = Kmat @ g.ravel()."""
        if self.eri is None:
            raise ValueError("jk_matrices requires in-memory dense ERI tensor.")
        if self._Jmat is None:
            n = self.nao
            self._Jmat = self.eri.reshape(n * n, n * n)
            # K(g)_{m s} = sum_{n l} (m n | l s) g_{l n}
            self._Kmat = np.ascontiguousarray(self.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
        return self._Jmat, self._Kmat

    def coulomb_from_density(self, D: np.ndarray) -> np.ndarray:
        if self.eri is not None:
            Jm, _ = self.jk_matrices()
            n = self.nao
            J = (Jm @ np.asarray(D, dtype=float).ravel()).reshape(n, n)
            return 0.5 * (J + J.T)
        if self.eri_store is not None:
            return self.eri_store.coulomb_from_density(D)
        raise ValueError("coulomb_from_density requires materialized ERI or MemmapERIStore.")

    def jk_from_density(self, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.eri is not None:
            Jm, Km = self.jk_matrices()
            n = self.nao
            d_flat = np.asarray(D, dtype=float).ravel()
            return (Jm @ d_flat).reshape(n, n), (Km @ d_flat).reshape(n, n)
        if self.eri_store is not None:
            return self.eri_store.jk_from_density(D)
        raise ValueError("jk_from_density requires materialized ERI or MemmapERIStore.")

    def active_eri_and_t3(
        self,
        Ca: np.ndarray,
        *,
        need_t3: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.eri is not None:
            Ca_arr = np.asarray(Ca, dtype=float)
            n = self.nao
            nact = int(Ca_arr.shape[1])
            if nact == 0:
                return (
                    np.zeros((n, 0, 0, 0), dtype=float),
                    np.zeros((0, 0, 0, 0), dtype=float),
                )
            Jm, _ = self.jk_matrices()
            Ca2 = (Ca_arr[:, None, :, None] * Ca_arr[None, :, None, :]).reshape(n * n, nact * nact)
            V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
            t3 = np.einsum("mnk,nq->mqk", V4, Ca_arr, optimize=True).reshape(n, nact, nact, nact)
            eri_cas = np.tensordot(Ca_arr.T, t3, axes=(1, 0))
            if not need_t3:
                return np.zeros((n, 0, 0, 0), dtype=float), eri_cas
            return t3, eri_cas
        if self.eri_store is not None:
            return self.eri_store.active_eri_and_t3(Ca, need_t3=need_t3)
        raise ValueError("active_eri_and_t3 requires materialized ERI or MemmapERIStore.")


def _ints_jk_from_density(ints: Any, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()
        d_flat = np.asarray(D, dtype=float).ravel()
        return (Jm @ d_flat).reshape(D.shape), (Km @ d_flat).reshape(D.shape)
    if hasattr(ints, "jk_from_density"):
        return ints.jk_from_density(D)
    Jm, Km = ints.jk_matrices()
    d_flat = np.asarray(D, dtype=float).ravel()
    return (Jm @ d_flat).reshape(D.shape), (Km @ d_flat).reshape(D.shape)


def _ints_active_eri_and_t3(
    ints: Any,
    Ca: np.ndarray,
    *,
    need_t3: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(ints.nao)
    nact = int(Ca.shape[1])
    if nact == 0:
        return np.zeros((n, 0, 0, 0), dtype=float), np.zeros((0, 0, 0, 0), dtype=float)
    if getattr(ints, "eri", None) is not None:
        Jm, _ = ints.jk_matrices()
        Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
        V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
        t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
        eri4 = np.tensordot(Ca.T, t3, axes=(1, 0))
        if not need_t3:
            return np.zeros((n, 0, 0, 0), dtype=float), eri4
        return t3, eri4
    if hasattr(ints, "active_eri_and_t3"):
        return ints.active_eri_and_t3(Ca, need_t3=need_t3)
    Jm, _ = ints.jk_matrices()
    Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
    V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
    t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
    eri4 = np.tensordot(Ca.T, t3, axes=(1, 0))
    if not need_t3:
        return np.zeros((n, 0, 0, 0), dtype=float), eri4
    return t3, eri4


def atom_basis(center, element: str, basis_name: str) -> List[STO]:
    """STOs of one atom in Fortran-core order (shells; m = -l..l)."""
    from phatpsy.basis import get_element_basis

    out = []
    for f in get_element_basis(element, basis_name).functions:
        for m in range(-f.l, f.l + 1):
            out.append(STO(tuple(float(x) for x in center), f.n, f.l, m, f.zeta))
    return out


def diatomic_ao_integrals(
    basis_a: Sequence[STO], basis_b: Sequence[STO], z_a: float, z_b: float,
    n_eta: int = 64, lmax: int = 30, build_eri: bool = True,
) -> AOIntegrals:
    basis = list(basis_a) + list(basis_b)
    A, B = np.array(basis_a[0].center), np.array(basis_b[0].center)
    zmin = min(f.zeta for f in basis)
    g = ProlateGrid(A, B, zeta_min=min(zmin, 1.0), n_eta=n_eta)
    chi = np.array([g.evaluate(f) for f in basis])
    tchi = np.array([g.kinetic_applied(f) for f in basis])
    w = g.weights
    S = np.einsum("pijk,qijk,ijk->pq", chi, chi, w)
    T = np.einsum("pijk,qijk,ijk->pq", chi, tchi, w)
    T = 0.5 * (T + T.T)
    VA = np.einsum("pijk,qijk,ijk->pq", chi, chi, w * (-z_a / g.r_a))
    VB = np.einsum("pijk,qijk,ijk->pq", chi, chi, w * (-z_b / g.r_b))
    eri = eri_tensor(g, chi, lmax=lmax) if build_eri else None
    atom_of = np.array([0] * len(basis_a) + [1] * len(basis_b))
    return AOIntegrals(basis, atom_of, S, T, VA, VB, eri, (z_a, z_b), g.R)


# ---------------------------------------------------------------------------
# Nonorthogonal determinant matrix elements
# ---------------------------------------------------------------------------

def _corresponding(CI: np.ndarray, CJ: np.ndarray, S: np.ndarray, tol: float = 1e-10):
    """Loewdin corresponding orbitals for one spin block.

    Returns (sign, s_nonzero, W, Z_list) where W = sum_k cI_k cJ_k^T / s_k over non-zero
    singular values and Z_list holds cI_z cJ_z^T for (numerically) zero singular values.
    """
    n_ao = S.shape[0]
    if CI.shape[1] == 0:
        return 1.0, np.ones(0), np.zeros((n_ao, n_ao)), []
    M = CI.T @ S @ CJ
    U, s, Vt = np.linalg.svd(M)
    sign = float(np.sign(np.linalg.det(U) * np.linalg.det(Vt)))
    cI = CI @ U
    cJ = CJ @ Vt.T
    scale = max(1.0, float(s.max()))
    nz = s > tol * scale
    W = (cI[:, nz] / s[nz]) @ cJ[:, nz].T
    Z = [np.outer(cI[:, k], cJ[:, k]) for k in np.where(~nz)[0]]
    return sign, s[nz], W, Z


def determinant_pair(CaI, CbI, CaJ, CbJ, ints: AOIntegrals) -> Tuple[float, float]:
    """(S_IJ, H_IJ) for spin-separated nonorthogonal determinants I, J (H includes V_nn).

    Generalized Slater-Condon (Loewdin) rules via corresponding orbitals, valid for up
    to two vanishing singular values of the orbital overlap (beyond that H_IJ = 0).
    In transition-density form, with gamma = C_I (M^-1)^T C_J^T per spin,
        H_IJ / S_IJ = sum h gamma_t + 1/2 sum (mn|ls)[gt_mn gt_ls - sum_s g_ms g_ln] + V_nn.
    """
    S = ints.S
    sa, s_a, Wa, Za = _corresponding(CaI, CaJ, S)
    sb, s_b, Wb, Zb = _corresponding(CbI, CbJ, S)
    zeros = [(Z, 0) for Z in Za] + [(Z, 1) for Z in Zb]
    if len(zeros) > 2:
        return 0.0, 0.0
    red = sa * sb * float(np.prod(s_a) * np.prod(s_b))
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()

        def J(g):
            return (Jm @ g.ravel()).reshape(g.shape)

        def K(g):
            return (Km @ g.ravel()).reshape(g.shape)
    else:
        def J(g):
            return _ints_jk_from_density(ints, g)[0]

        def K(g):
            return _ints_jk_from_density(ints, g)[1]

    W = (Wa, Wb)
    if not zeros:
        gt = Wa + Wb
        j_gt, _ = _ints_jk_from_density(ints, gt)
        e = float(np.sum(ints.h * gt)) + 0.5 * float(np.sum(j_gt * gt))
        _, k_wa = _ints_jk_from_density(ints, Wa)
        _, k_wb = _ints_jk_from_density(ints, Wb)
        e -= 0.5 * (float(np.sum(k_wa * Wa)) + float(np.sum(k_wb * Wb)))
        return red, red * (e + ints.vnn)
    if len(zeros) == 1:
        Z, sz = zeros[0]
        e = float(np.sum(ints.h * Z)) + float(np.sum(J(Wa + Wb) * Z)) - float(np.sum(K(W[sz]) * Z))
        return 0.0, red * e
    (Z1, s1), (Z2, s2) = zeros
    e = float(np.sum(J(Z2) * Z1))
    if s1 == s2:
        e -= float(np.sum(K(Z2) * Z1))
    return 0.0, red * e


# ---------------------------------------------------------------------------
# Perfect-pairing localized VB energy
# ---------------------------------------------------------------------------

def pp_determinants(inactive: np.ndarray, pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
                    ionic: bool = False):
    """Spin-separated determinants (Ca, Cb, coefficient) of the perfect-pairing function.

    inactive: (nao, n_in) doubly occupied orbitals.  pairs: list of (a, b) AO vectors.
    Covalent pair function a b + b a  ->  dets (alpha a, beta b) and (alpha b, beta a).
    """
    dets = []
    for choice in product((0, 1), repeat=len(pairs)):
        ca = [inactive[:, i] for i in range(inactive.shape[1])]
        cb = list(ca)
        for (a, b), c in zip(pairs, choice):
            if c == 0:
                ca.append(a); cb.append(b)
            else:
                ca.append(b); cb.append(a)
        dets.append((np.array(ca).T, np.array(cb).T, 1.0))
    return dets


def expectation(dets, ints: AOIntegrals) -> Tuple[float, np.ndarray, np.ndarray]:
    n = len(dets)
    Smat = np.zeros((n, n))
    Hmat = np.zeros((n, n))
    for I in range(n):
        for J in range(I, n):
            s, h = determinant_pair(dets[I][0], dets[I][1], dets[J][0], dets[J][1], ints)
            Smat[I, J] = Smat[J, I] = s
            Hmat[I, J] = Hmat[J, I] = h
    c = np.array([d[2] for d in dets])
    return float(c @ Hmat @ c / (c @ Smat @ c)), Smat, Hmat


def pp_energy(inactive, pairs, ints: AOIntegrals) -> float:
    return expectation(pp_determinants(inactive, pairs), ints)[0]


def covalent_determinants(inactive: np.ndarray, active: Sequence[np.ndarray]):
    """All Sz = 0 determinants with every active orbital singly occupied (the full
    covalent spin-coupling space; its lowest root is the spin-coupled VB energy for
    these orbitals)."""
    from itertools import combinations

    n = len(active)
    ina = [inactive[:, i] for i in range(inactive.shape[1])]
    dets = []
    for alpha in combinations(range(n), n // 2):
        beta = [k for k in range(n) if k not in alpha]
        ca = ina + [active[k] for k in alpha]
        cb = ina + [active[k] for k in beta]
        dets.append((np.array(ca).T, np.array(cb).T, 1.0))
    return dets


def generalized_ci_energy(dets, ints: AOIntegrals) -> Tuple[float, np.ndarray]:
    _, Smat, Hmat = expectation(dets, ints)
    w, v = np.linalg.eigh(Smat)
    keep = w > 1e-10 * w.max()
    X = v[:, keep] / np.sqrt(w[keep])
    e, u = np.linalg.eigh(X.T @ Hmat @ X)
    return float(e[0]), X @ u[:, 0]


def _sym_orth_cols(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    if C.shape[1] == 0:
        return np.zeros((C.shape[0], 0))
    M = 0.5 * (C.T @ S @ C + (C.T @ S @ C).T)
    w, v = np.linalg.eigh(M)
    return C @ (v @ np.diag(np.maximum(w, 1e-14) ** -0.5) @ v.T)


def _fci_ground_state(
    h1: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    ci0_guess: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Deterministic PySCF direct_spin1 ground state avoiding degenerate pspace discard."""
    from pyscf import fci, lib
    from pyscf.fci import cistring

    solver = fci.direct_spin1.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = 1e-12
    solver.max_cycle = 200
    na = int(cistring.num_strings(nact, nelec_act[0]))
    nb = int(cistring.num_strings(nact, nelec_act[1]))
    num_dets = na * nb
    if num_dets <= 512:
        hdiag = solver.make_hdiag(h1, eri_act, nact, nelec_act)
        addr, h0 = solver.pspace(h1, eri_act, nact, nelec_act, hdiag, num_dets)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        v0 = pv[:, 0]
        if v0.size > 0 and v0[int(np.argmax(np.abs(v0)))] < 0.0:
            v0 = -v0
        civec = np.zeros(num_dets, dtype=float)
        civec[addr] = v0
        return float(pw[0] + ecore), civec.reshape(na, nb)
    if ci0_guess is not None and isinstance(ci0_guess, np.ndarray) and ci0_guess.shape == (na, nb):
        solver.davidson_only = True
        solver.max_space = 24
        e, civec = solver.kernel(h1, eri_act, nact, nelec_act, ecore=ecore, ci0=ci0_guess)
        return float(e), civec
    hdiag = solver.make_hdiag(h1, eri_act, nact, nelec_act)
    psize = min(num_dets, 1024)
    addr, h0 = solver.pspace(h1, eri_act, nact, nelec_act, hdiag, psize)
    pw, pv = solver.eig(h0)
    if psize == num_dets:
        civec = np.zeros(num_dets, dtype=float)
        civec[addr] = pv[:, 0]
        return float(pw[0] + ecore), civec.reshape(na, nb)
    ci0 = np.zeros(num_dets, dtype=float)
    ci0[addr] = pv[:, 0]
    e, civec = solver.kernel(h1, eri_act, nact, nelec_act, ecore=ecore, ci0=ci0.reshape(na, nb))
    return float(e), civec


def _spin_split_h(ints: Any) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(h_alpha, h_beta, is_spin_split)`` from an integral object."""
    h_a = getattr(ints, "h_alpha", None)
    h_b = getattr(ints, "h_beta", None)
    if h_a is not None and h_b is not None:
        return np.asarray(h_a, dtype=float), np.asarray(h_b, dtype=float), True
    return ints.h, ints.h, False


def _fci_ground_state_spin_split(
    h1a: np.ndarray,
    h1b: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    ci0_guess: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Deterministic PySCF ``direct_uhf`` ground state for spin-split ``(h1a, h1b)``."""
    from pyscf import ao2mo, fci, lib
    from pyscf.fci import cistring

    h1a_s = 0.5 * (h1a + h1a.T)
    h1b_s = 0.5 * (h1b + h1b.T)
    if eri_act.ndim == 4:
        eri4 = np.asarray(eri_act, dtype=float)
    else:
        eri4 = np.asarray(ao2mo.restore(1, eri_act, nact), dtype=float)
    eri_tup = (eri4, eri4, eri4)

    solver = fci.direct_uhf.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = 1e-12
    solver.max_cycle = 200
    na = int(cistring.num_strings(nact, nelec_act[0]))
    nb = int(cistring.num_strings(nact, nelec_act[1]))
    num_dets = na * nb
    if num_dets <= 512:
        hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
        addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, num_dets)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        v0 = pv[:, 0]
        if v0.size > 0 and v0[int(np.argmax(np.abs(v0)))] < 0.0:
            v0 = -v0
        civec = np.zeros(num_dets, dtype=float)
        civec[addr] = v0
        return float(pw[0] + ecore), civec.reshape(na, nb)
    if ci0_guess is not None and isinstance(ci0_guess, np.ndarray) and ci0_guess.shape == (na, nb):
        solver.davidson_only = True
        solver.max_space = 24
        e, civec = solver.kernel(
            (h1a_s, h1b_s), eri_tup, nact, nelec_act, ecore=ecore, ci0=ci0_guess
        )
        return float(e), civec
    hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
    psize = min(num_dets, 1024)
    addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, psize)
    pw, pv = solver.eig(h0)
    if psize == num_dets:
        civec = np.zeros(num_dets, dtype=float)
        civec[addr] = pv[:, 0]
        return float(pw[0] + ecore), civec.reshape(na, nb)
    ci0 = np.zeros(num_dets, dtype=float)
    ci0[addr] = pv[:, 0]
    e, civec = solver.kernel(
        (h1a_s, h1b_s), eri_tup, nact, nelec_act, ecore=ecore, ci0=ci0.reshape(na, nb)
    )
    return float(e), civec


def _canon_ci_sign_2d(v: np.ndarray) -> np.ndarray:
    if v.size > 0 and float(v.ravel()[int(np.argmax(np.abs(v.ravel())))]) < 0.0:
        return -v
    return v


_FORTRAN_SA_FCI_CACHE: Dict[Tuple[int, int, int], Any] = {}


def _normalize_state_weights(
    ci_solver_config: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    if not ci_solver_config:
        return None
    raw = ci_solver_config.get("state_weights")
    if raw is None:
        return None
    w_arr = np.asarray(raw, dtype=float).ravel()
    if w_arr.size == 0 or not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
        raise ValueError(f"Invalid state_weights: {raw!r}")
    total = float(np.sum(w_arr))
    if total <= 0.0:
        raise ValueError(f"state_weights must have positive sum, got {raw!r}")
    return w_arr / total


def _get_fortran_fci_engine(
    nact: int,
    nelec_act: Tuple[int, int],
    n_threads: Optional[int] = None,
) -> Optional[Any]:
    """Return a cached ``_ActiveCASCIZVectorEngine`` when Fortran ``fci_apply_h_act_sym`` is compiled."""
    try:
        from phatpsy.mc_pdft import _ActiveCASCIZVectorEngine, _FCI_KERNEL
    except Exception:
        return None
    if _FCI_KERNEL is None or not hasattr(_FCI_KERNEL, "fci_apply_h_act_sym"):
        return None
    key = (int(nact), int(nelec_act[0]), int(nelec_act[1]))
    eng = _FORTRAN_SA_FCI_CACHE.get(key)
    if eng is None:
        eng = _ActiveCASCIZVectorEngine(
            int(nact), (int(nelec_act[0]), int(nelec_act[1]))
        )
        _FORTRAN_SA_FCI_CACHE[key] = eng
    if n_threads is not None:
        eng.n_threads = max(1, int(n_threads))
    return eng


def _align_civecs_to_prev(
    civecs: List[np.ndarray],
    prev_list: Optional[Sequence[np.ndarray]],
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for r, cv in enumerate(civecs):
        if (
            prev_list is not None
            and r < len(prev_list)
            and isinstance(prev_list[r], np.ndarray)
            and prev_list[r].shape == cv.shape
        ):
            out.append(-cv if float(np.sum(cv * prev_list[r])) < 0.0 else cv)
        else:
            out.append(_canon_ci_sign_2d(cv))
    return out


def _dominant_determinants(
    civec: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    *,
    max_terms: int = 8,
    min_weight: float = 1.0e-4,
) -> List[Dict[str, Any]]:
    from pyscf.fci import cistring

    na_el, nb_el = int(nelec_act[0]), int(nelec_act[1])
    astrs = cistring.make_strings(range(nact), na_el)
    bstrs = cistring.make_strings(range(nact), nb_el)
    mat = np.asarray(civec, dtype=float).reshape(len(astrs), len(bstrs))
    weights = mat * mat
    flat_w = weights.ravel()
    order = np.argsort(flat_w)[::-1]
    terms: List[Dict[str, Any]] = []
    nb_s = len(bstrs)
    for idx in order[: max(1, int(max_terms))]:
        w_val = float(flat_w[int(idx)])
        if w_val < float(min_weight) and terms:
            break
        ia, ib = divmod(int(idx), nb_s)
        sa = int(astrs[ia])
        sb = int(bstrs[ib])
        alpha_occ = [p for p in range(nact) if (sa >> p) & 1]
        beta_occ = [p for p in range(nact) if (sb >> p) & 1]
        occ_chars = []
        for p in range(nact):
            ha = bool((sa >> p) & 1)
            hb = bool((sb >> p) & 1)
            occ_chars.append("2" if (ha and hb) else ("a" if ha else ("b" if hb else "0")))
        terms.append({
            "alpha_occ": alpha_occ,
            "beta_occ": beta_occ,
            "occ_str": "".join(occ_chars),
            "coeff": float(mat[ia, ib]),
            "weight": w_val,
        })
    return terms


def _fci_state_averaged(
    h1: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    weights: Sequence[float],
    *,
    ci0_list_guess: Optional[Sequence[np.ndarray]] = None,
    conv_tol: float = 1.0e-10,
    spin_shift: float = 0.5,
    use_fortran: bool = True,
    n_threads: Optional[int] = None,
    fortran_det_threshold: int = 2048,
) -> Tuple[float, List[np.ndarray], List[float], List[float]]:
    """Fixed-weight spin-pure state-averaged FCI solver (with optional Fortran ``fci_apply_h_act_sym``)."""
    from pyscf import ao2mo, fci, lib
    from pyscf.fci import cistring

    w_arr = np.asarray(weights, dtype=float).ravel()
    w_arr = w_arr / float(np.sum(w_arr))
    nroots = int(w_arr.size)
    na_el, nb_el = int(nelec_act[0]), int(nelec_act[1])
    na = int(cistring.num_strings(nact, na_el))
    nb = int(cistring.num_strings(nact, nb_el))
    num_dets = na * nb
    if nroots > num_dets:
        raise ValueError(
            f"Requested {nroots} state-averaged roots exceeds CAS determinant count ({num_dets})."
        )

    s_tgt = 0.5 * abs(na_el - nb_el)
    ss_tgt = s_tgt * (s_tgt + 1.0)
    h1_s = 0.5 * (np.asarray(h1, dtype=float) + np.asarray(h1, dtype=float).T)
    eri_s8 = (
        np.asarray(eri_act, dtype=float)
        if np.asarray(eri_act).ndim == 1
        else np.asarray(ao2mo.restore(8, eri_act, nact), dtype=float)
    )

    if num_dets <= 512:
        solver = fci.direct_spin1.FCI()
        hdiag = solver.make_hdiag(h1_s, eri_s8, nact, nelec_act)
        addr, h0 = solver.pspace(h1_s, eri_s8, nact, nelec_act, hdiag, num_dets)
        H = 0.5 * (h0 + h0.T)
        if spin_shift > 0.0 and num_dets > 1:
            S2 = np.empty((num_dets, num_dets), dtype=float)
            for j in range(num_dets):
                ej = np.zeros(num_dets, dtype=float)
                ej[addr[j]] = 1.0
                sj = fci.spin_op.contract_ss(ej.reshape(na, nb), nact, nelec_act).ravel()
                S2[:, j] = sj[addr]
            S2 = 0.5 * (S2 + S2.T)
            D_s = S2 - ss_tgt * np.eye(num_dets, dtype=float)
            H_eff = 0.5 * ((H + float(spin_shift) * (D_s @ D_s)) + (H + float(spin_shift) * (D_s @ D_s)).T)
        else:
            H_eff = H
        _, pv = np.linalg.eigh(H_eff)
        raw_vecs: List[np.ndarray] = []
        raw_e: List[float] = []
        raw_s2: List[float] = []
        for r in range(nroots):
            vr = pv[:, r]
            full_v = np.zeros(num_dets, dtype=float)
            full_v[addr] = vr
            cv = full_v.reshape(na, nb)
            raw_vecs.append(cv)
            raw_e.append(float(vr @ (H @ vr) + ecore))
            raw_s2.append(float(fci.spin_op.spin_square0(cv, nact, nelec_act)[0]))
        order = np.argsort(raw_e)
        civecs = _align_civecs_to_prev([raw_vecs[int(i)] for i in order], ci0_list_guess)
        energies = [raw_e[int(i)] for i in order]
        s2_vals = [raw_s2[int(i)] for i in order]
        return float(np.dot(w_arr, energies)), civecs, energies, s2_vals

    eng = (
        _get_fortran_fci_engine(nact, nelec_act, n_threads=n_threads)
        if (use_fortran and num_dets >= int(fortran_det_threshold))
        else None
    )
    use_warm = (
        ci0_list_guess is not None
        and len(ci0_list_guess) >= nroots
        and all(isinstance(c, np.ndarray) and c.shape == (na, nb) for c in ci0_list_guess[:nroots])
    )

    if eng is not None:
        n_thr = max(1, int(eng.n_threads if n_threads is None else n_threads))
        eri4 = np.asarray(ao2mo.restore(1, eri_s8, nact), dtype=float)
        eng._pack_h_and_eri(h1_s, eri4)
        h_eff_sym_ge, eri_sym_ge = eng._last_h_eff_sym_ge, eng._last_eri_sym_ge
        hdiag = np.asarray(eng._slater_condon_diag(h1_s, eri4), dtype=float)

        def _h_phys(v_flat: np.ndarray) -> np.ndarray:
            return eng._sigma_fortran_sym(v_flat, h_eff_sym_ge, eri_sym_ge, n_threads=n_thr)

        def _hop(v_flat: np.ndarray) -> np.ndarray:
            hv = _h_phys(v_flat)
            if spin_shift > 0.0:
                # Linear PSD spin penalty: S^2 >= S_min(S_min+1) on M_S = (na - nb)/2, vanishing iff S == S_min.
                s2v = fci.spin_op.contract_ss(v_flat.reshape(na, nb), nact, nelec_act).ravel() - ss_tgt * v_flat
                hv = hv + float(spin_shift) * s2v
            return hv

        if use_warm:
            x0_raw = [np.asarray(c, dtype=float).ravel().copy() for c in ci0_list_guess[:nroots]]
        else:
            solver_p = fci.direct_spin1.FCI()
            psize = max(min(num_dets, 256), nroots)
            addr, h0 = solver_p.pspace(h1_s, eri_s8, nact, nelec_act, hdiag, psize)
            Hp = 0.5 * (h0 + h0.T)
            if spin_shift > 0.0:
                S2p = np.empty((psize, psize), dtype=float)
                for j in range(psize):
                    ej = np.zeros(num_dets, dtype=float)
                    ej[addr[j]] = 1.0
                    sj = fci.spin_op.contract_ss(ej.reshape(na, nb), nact, nelec_act).ravel()
                    S2p[:, j] = sj[addr]
                S2p = 0.5 * (S2p + S2p.T)
                Dp = S2p - ss_tgt * np.eye(psize, dtype=float)
                Hp = 0.5 * ((Hp + float(spin_shift) * Dp) + (Hp + float(spin_shift) * Dp).T)
            _, pv = np.linalg.eigh(Hp)
            x0_raw = []
            for r in range(nroots):
                vr = np.zeros(num_dets, dtype=float)
                vr[addr] = pv[:, r]
                x0_raw.append(vr)

        # Orthonormalize initial guesses via modified Gram-Schmidt
        x0_list: List[np.ndarray] = []
        for vr in x0_raw:
            v_cur = vr.copy()
            for u in x0_list:
                v_cur -= float(np.dot(u, v_cur)) * u
            nrm = float(np.linalg.norm(v_cur))
            if nrm > 1.0e-12:
                x0_list.append(v_cur / nrm)
        if len(x0_list) < nroots:
            for idx_d in np.argsort(hdiag):
                if len(x0_list) >= nroots:
                    break
                v_cur = np.zeros(num_dets, dtype=float)
                v_cur[int(idx_d)] = 1.0
                for u in x0_list:
                    v_cur -= float(np.dot(u, v_cur)) * u
                nrm = float(np.linalg.norm(v_cur))
                if nrm > 1.0e-12:
                    x0_list.append(v_cur / nrm)

        def _precond(dx: np.ndarray, e: float, x0: np.ndarray) -> np.ndarray:
            denom = hdiag - float(e)
            denom = np.where(np.abs(denom) > 1.0e-4, denom, np.where(denom >= 0.0, 1.0e-4, -1.0e-4))
            return dx / denom

        _, _, cvs = lib.davidson1(
            lambda xs: [_hop(x) for x in xs],
            x0_list,
            _precond,
            tol=float(conv_tol),
            nroots=nroots,
            max_cycle=200,
            max_space=max(48, 8 * nroots),
        )
        cvs_list = list(cvs) if isinstance(cvs, (list, tuple)) else [cvs]
        raw_vecs = []
        raw_e = []
        raw_s2 = []
        for cv_raw in cvs_list[:nroots]:
            cv_f = np.asarray(cv_raw, dtype=float).ravel()
            cv_f = cv_f / float(np.linalg.norm(cv_f))
            cv = cv_f.reshape(na, nb)
            raw_vecs.append(cv)
            raw_e.append(float(np.dot(cv_f, _h_phys(cv_f)) + ecore))
            raw_s2.append(float(fci.spin_op.spin_square0(cv, nact, nelec_act)[0]))
        order = np.argsort(raw_e)
        civecs = _align_civecs_to_prev([raw_vecs[int(i)] for i in order], ci0_list_guess)
        energies = [raw_e[int(i)] for i in order]
        s2_vals = [raw_s2[int(i)] for i in order]
        return float(np.dot(w_arr, energies)), civecs, energies, s2_vals

    # PySCF direct_spin1 + fix_spin_ path
    solver = fci.direct_spin1.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = float(conv_tol)
    solver.max_cycle = 200
    solver.nroots = nroots
    solver.max_space = max(48, 8 * nroots)
    if spin_shift > 0.0:
        fci.addons.fix_spin_(solver, shift=float(spin_shift), ss=float(ss_tgt))

    if use_warm:
        ci0_list = [np.asarray(c, dtype=float) for c in ci0_list_guess[:nroots]]
    else:
        hdiag = solver.make_hdiag(h1_s, eri_s8, nact, nelec_act)
        psize = max(min(num_dets, 256), nroots)
        addr, h0 = solver.pspace(h1_s, eri_s8, nact, nelec_act, hdiag, psize)
        Hp = 0.5 * (h0 + h0.T)
        if spin_shift > 0.0:
            S2p = np.empty((psize, psize), dtype=float)
            for j in range(psize):
                ej = np.zeros(num_dets, dtype=float)
                ej[addr[j]] = 1.0
                sj = fci.spin_op.contract_ss(ej.reshape(na, nb), nact, nelec_act).ravel()
                S2p[:, j] = sj[addr]
            S2p = 0.5 * (S2p + S2p.T)
            Dp = S2p - ss_tgt * np.eye(psize, dtype=float)
            Hp = 0.5 * ((Hp + float(spin_shift) * (Dp @ Dp)) + (Hp + float(spin_shift) * (Dp @ Dp)).T)
        _, pv = np.linalg.eigh(Hp)
        ci0_list = []
        for r in range(nroots):
            vr = np.zeros(num_dets, dtype=float)
            vr[addr] = pv[:, r]
            ci0_list.append(vr.reshape(na, nb))

    _, cvs = solver.kernel(h1_s, eri_s8, nact, nelec_act, ecore=ecore, nroots=nroots, ci0=ci0_list)
    cvs_list = list(cvs) if isinstance(cvs, (list, tuple)) else [cvs]
    raw_vecs = []
    raw_e = []
    raw_s2 = []
    h2e_phys = fci.direct_spin1.absorb_h1e(h1_s, eri_s8, nact, nelec_act, 0.5)
    for cv_raw in cvs_list[:nroots]:
        cv = np.asarray(cv_raw, dtype=float).reshape(na, nb)
        cv = cv / float(np.linalg.norm(cv))
        hc = fci.direct_spin1.contract_2e(h2e_phys, cv, nact, nelec_act)
        raw_vecs.append(cv)
        raw_e.append(float(np.sum(cv * hc) + ecore))
        raw_s2.append(float(fci.spin_op.spin_square0(cv, nact, nelec_act)[0]))
    order = np.argsort(raw_e)
    civecs = _align_civecs_to_prev([raw_vecs[int(i)] for i in order], ci0_list_guess)
    energies = [raw_e[int(i)] for i in order]
    s2_vals = [raw_s2[int(i)] for i in order]
    return float(np.dot(w_arr, energies)), civecs, energies, s2_vals


def _fci_state_averaged_spin_split(
    h1a: np.ndarray,
    h1b: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    weights: Sequence[float],
    *,
    ci0_list_guess: Optional[Sequence[np.ndarray]] = None,
    conv_tol: float = 1.0e-10,
) -> Tuple[float, List[np.ndarray], List[float], List[float]]:
    """Fixed-weight Level S1 spin-split state-averaged FCI solver (``direct_uhf``)."""
    from pyscf import ao2mo, fci, lib
    from pyscf.fci import cistring

    w_arr = np.asarray(weights, dtype=float).ravel()
    w_arr = w_arr / float(np.sum(w_arr))
    nroots = int(w_arr.size)
    na = int(cistring.num_strings(nact, nelec_act[0]))
    nb = int(cistring.num_strings(nact, nelec_act[1]))
    num_dets = na * nb
    if nroots > num_dets:
        raise ValueError(
            f"Requested {nroots} state-averaged roots exceeds CAS determinant count ({num_dets})."
        )

    h1a_s = 0.5 * (np.asarray(h1a, dtype=float) + np.asarray(h1a, dtype=float).T)
    h1b_s = 0.5 * (np.asarray(h1b, dtype=float) + np.asarray(h1b, dtype=float).T)
    eri4 = (
        np.asarray(eri_act, dtype=float)
        if np.asarray(eri_act).ndim == 4
        else np.asarray(ao2mo.restore(1, eri_act, nact), dtype=float)
    )
    eri_tup = (eri4, eri4, eri4)

    solver = fci.direct_uhf.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = float(conv_tol)
    solver.max_cycle = 200
    solver.nroots = nroots

    if num_dets <= 512:
        hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
        addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, num_dets)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        raw_vecs: List[np.ndarray] = []
        raw_e: List[float] = []
        raw_s2: List[float] = []
        for r in range(nroots):
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            cv = vec.reshape(na, nb)
            raw_vecs.append(cv)
            raw_e.append(float(pw[r] + ecore))
            raw_s2.append(float(fci.spin_op.spin_square0(cv, nact, nelec_act)[0]))
        order = np.argsort(raw_e)
        civecs = _align_civecs_to_prev([raw_vecs[int(i)] for i in order], ci0_list_guess)
        energies = [raw_e[int(i)] for i in order]
        s2_vals = [raw_s2[int(i)] for i in order]
        return float(np.dot(w_arr, energies)), civecs, energies, s2_vals

    use_warm = (
        ci0_list_guess is not None
        and len(ci0_list_guess) >= nroots
        and all(isinstance(c, np.ndarray) and c.shape == (na, nb) for c in ci0_list_guess[:nroots])
    )
    if use_warm:
        ci0_list = [np.asarray(c, dtype=float) for c in ci0_list_guess[:nroots]]
    else:
        hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
        psize = max(min(num_dets, 256), nroots)
        addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, psize)
        _, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        ci0_list = []
        for r in range(nroots):
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            ci0_list.append(vec.reshape(na, nb))
    solver.max_space = max(48, 8 * nroots)
    es, cvs = solver.kernel(
        (h1a_s, h1b_s), eri_tup, nact, nelec_act, ecore=ecore, nroots=nroots, ci0=ci0_list
    )
    es_arr = np.atleast_1d(np.asarray(es, dtype=float))
    cvs_list = list(cvs) if isinstance(cvs, (list, tuple)) else [cvs]
    order = np.argsort(es_arr)
    raw_vecs = [np.asarray(cvs_list[int(r)], dtype=float).reshape(na, nb) for r in order[:nroots]]
    raw_e = [float(es_arr[int(r)]) for r in order[:nroots]]
    raw_s2 = [float(fci.spin_op.spin_square0(cv, nact, nelec_act)[0]) for cv in raw_vecs]
    civecs = _align_civecs_to_prev(raw_vecs, ci0_list_guess)
    return float(np.dot(w_arr, raw_e)), civecs, raw_e, raw_s2


def _fci_multi_root(
    h1: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    *,
    nroots: int = 8,
    deg_tol: float = 1.0e-5,
    ci0_list_guess: Optional[Sequence[np.ndarray]] = None,
    conv_tol: float = 1.0e-10,
    all_roots_out: Optional[List[np.ndarray]] = None,
) -> Tuple[float, List[np.ndarray], List[float]]:
    """Deterministic PySCF ``direct_spin1`` multi-root degenerate manifold solver."""
    from pyscf import fci, lib
    from pyscf.fci import cistring

    na = int(cistring.num_strings(nact, nelec_act[0]))
    nb = int(cistring.num_strings(nact, nelec_act[1]))
    num_dets = na * nb
    k = max(1, min(int(nroots), num_dets))
    if k == 1 or num_dets == 1:
        e0, c0 = _fci_ground_state(h1, eri_act, nact, nelec_act, ecore)
        return float(e0), [_canon_ci_sign_2d(c0)], [float(e0)]

    solver = fci.direct_spin1.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = float(conv_tol)
    solver.max_cycle = 200
    solver.nroots = k

    if num_dets <= 512:
        hdiag = solver.make_hdiag(h1, eri_act, nact, nelec_act)
        addr, h0 = solver.pspace(h1, eri_act, nact, nelec_act, hdiag, num_dets)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        deg_idx = [r for r in range(k) if float(pw[r] - pw[0]) <= float(deg_tol)]
        if not deg_idx:
            deg_idx = [0]
        civecs: List[np.ndarray] = []
        energies: List[float] = []
        for r in deg_idx:
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            civecs.append(_canon_ci_sign_2d(vec.reshape(na, nb)))
            energies.append(float(pw[r] + ecore))
        return float(np.mean(energies)), civecs, energies

    use_warm = (
        ci0_list_guess is not None
        and len(ci0_list_guess) >= k
        and all(
            isinstance(c, np.ndarray) and c.shape == (na, nb)
            for c in ci0_list_guess[:k]
        )
    )
    if use_warm:
        ci0_list = [np.asarray(c, dtype=float) for c in ci0_list_guess[:k]]
    else:
        hdiag = solver.make_hdiag(h1, eri_act, nact, nelec_act)
        psize = max(min(num_dets, 256), k)
        addr, h0 = solver.pspace(h1, eri_act, nact, nelec_act, hdiag, psize)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        if psize == num_dets:
            deg_idx = [r for r in range(k) if float(pw[r] - pw[0]) <= float(deg_tol)] or [0]
            civecs = []
            energies = []
            for r in deg_idx:
                vec = np.zeros(num_dets, dtype=float)
                vec[addr] = pv[:, r]
                civecs.append(_canon_ci_sign_2d(vec.reshape(na, nb)))
                energies.append(float(pw[r] + ecore))
            return float(np.mean(energies)), civecs, energies

        ci0_list = []
        for r in range(k):
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            ci0_list.append(vec.reshape(na, nb))
    solver.max_space = max(48, 8 * k)
    es, cvs = solver.kernel(h1, eri_act, nact, nelec_act, ecore=ecore, nroots=k, ci0=ci0_list)
    es_arr = np.atleast_1d(np.asarray(es, dtype=float))
    cvs_list = list(cvs) if isinstance(cvs, (list, tuple)) else [cvs]
    order = np.argsort(es_arr)
    if all_roots_out is not None:
        all_roots_out.clear()
        for r in order:
            all_roots_out.append(np.asarray(cvs_list[int(r)], dtype=float))
    e0 = float(es_arr[order[0]])
    deg_idx = [int(r) for r in order if float(es_arr[r] - e0) <= float(deg_tol)] or [int(order[0])]
    civecs = [_canon_ci_sign_2d(np.asarray(cvs_list[r], dtype=float)) for r in deg_idx]
    energies = [float(es_arr[r]) for r in deg_idx]
    return float(np.mean(energies)), civecs, energies


def _fci_multi_root_spin_split(
    h1a: np.ndarray,
    h1b: np.ndarray,
    eri_act: np.ndarray,
    nact: int,
    nelec_act: Tuple[int, int],
    ecore: float,
    *,
    nroots: int = 8,
    deg_tol: float = 1.0e-5,
    ci0_list_guess: Optional[Sequence[np.ndarray]] = None,
    conv_tol: float = 1.0e-10,
    all_roots_out: Optional[List[np.ndarray]] = None,
) -> Tuple[float, List[np.ndarray], List[float]]:
    """Deterministic PySCF ``direct_uhf`` multi-root degenerate manifold solver."""
    from pyscf import ao2mo, fci, lib
    from pyscf.fci import cistring

    na = int(cistring.num_strings(nact, nelec_act[0]))
    nb = int(cistring.num_strings(nact, nelec_act[1]))
    num_dets = na * nb
    k = max(1, min(int(nroots), num_dets))
    if k == 1 or num_dets == 1:
        e0, c0 = _fci_ground_state_spin_split(h1a, h1b, eri_act, nact, nelec_act, ecore)
        return float(e0), [_canon_ci_sign_2d(c0)], [float(e0)]

    h1a_s = 0.5 * (h1a + h1a.T)
    h1b_s = 0.5 * (h1b + h1b.T)
    eri4 = (
        np.asarray(eri_act, dtype=float)
        if eri_act.ndim == 4
        else np.asarray(ao2mo.restore(1, eri_act, nact), dtype=float)
    )
    eri_tup = (eri4, eri4, eri4)

    solver = fci.direct_uhf.FCI()
    solver.max_memory = max(int(solver.max_memory), int(lib.current_memory()[0]) + 4000)
    solver.conv_tol = float(conv_tol)
    solver.max_cycle = 200
    solver.nroots = k

    if num_dets <= 512:
        hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
        addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, num_dets)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        deg_idx = [r for r in range(k) if float(pw[r] - pw[0]) <= float(deg_tol)] or [0]
        civecs: List[np.ndarray] = []
        energies: List[float] = []
        for r in deg_idx:
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            civecs.append(_canon_ci_sign_2d(vec.reshape(na, nb)))
            energies.append(float(pw[r] + ecore))
        return float(np.mean(energies)), civecs, energies

    use_warm = (
        ci0_list_guess is not None
        and len(ci0_list_guess) >= k
        and all(
            isinstance(c, np.ndarray) and c.shape == (na, nb)
            for c in ci0_list_guess[:k]
        )
    )
    if use_warm:
        ci0_list = [np.asarray(c, dtype=float) for c in ci0_list_guess[:k]]
    else:
        hdiag = solver.make_hdiag((h1a_s, h1b_s), eri_tup, nact, nelec_act)
        psize = max(min(num_dets, 256), k)
        addr, h0 = solver.pspace((h1a_s, h1b_s), eri_tup, nact, nelec_act, hdiag, psize)
        pw, pv = np.linalg.eigh(0.5 * (h0 + h0.T))
        if psize == num_dets:
            deg_idx = [r for r in range(k) if float(pw[r] - pw[0]) <= float(deg_tol)] or [0]
            civecs = []
            energies = []
            for r in deg_idx:
                vec = np.zeros(num_dets, dtype=float)
                vec[addr] = pv[:, r]
                civecs.append(_canon_ci_sign_2d(vec.reshape(na, nb)))
                energies.append(float(pw[r] + ecore))
            return float(np.mean(energies)), civecs, energies

        ci0_list = []
        for r in range(k):
            vec = np.zeros(num_dets, dtype=float)
            vec[addr] = pv[:, r]
            ci0_list.append(vec.reshape(na, nb))
    solver.max_space = max(48, 8 * k)
    es, cvs = solver.kernel(
        (h1a_s, h1b_s), eri_tup, nact, nelec_act, ecore=ecore, nroots=k, ci0=ci0_list
    )
    es_arr = np.atleast_1d(np.asarray(es, dtype=float))
    cvs_list = list(cvs) if isinstance(cvs, (list, tuple)) else [cvs]
    order = np.argsort(es_arr)
    if all_roots_out is not None:
        all_roots_out.clear()
        for r in order:
            all_roots_out.append(np.asarray(cvs_list[int(r)], dtype=float))
    e0 = float(es_arr[order[0]])
    deg_idx = [int(r) for r in order if float(es_arr[r] - e0) <= float(deg_tol)] or [int(order[0])]
    civecs = [_canon_ci_sign_2d(np.asarray(cvs_list[r], dtype=float)) for r in deg_idx]
    energies = [float(es_arr[r]) for r in deg_idx]
    return float(np.mean(energies)), civecs, energies


def cas_energy(inactive: np.ndarray, active: Sequence[np.ndarray], ints: AOIntegrals,
               nelec_act: Optional[Tuple[int, int]] = None,
               *,
               ci_solver_config: Optional[Dict[str, Any]] = None) -> float:
    """Full CI (or spin-complete restricted-config CI) in the span of the active orbitals
    with doubly occupied inactive orbitals.  Evaluated in a Loewdin-orthonormalized basis."""
    from pyscf import ao2mo, fci

    S, h = ints.S, ints.h
    h_a, h_b, is_spin_split = _spin_split_h(ints)
    h_avg = 0.5 * (h_a + h_b) if is_spin_split else h
    Ci = _sym_orth_cols(inactive, S) if inactive.shape[1] else inactive
    if Ci.shape[1]:
        Dc = Ci @ Ci.T
        Jc, Kc = _ints_jk_from_density(ints, Dc)
        if is_spin_split:
            fc_a = h_a + 2 * Jc - Kc
            fc_b = h_b + 2 * Jc - Kc
            fock_core = 0.5 * (fc_a + fc_b)
        else:
            fock_core = h + 2 * Jc - Kc
            fc_a = fock_core
            fc_b = fock_core
        e_core = float(np.sum(Dc * (h_avg + fock_core)))
    else:
        fock_core = h_avg
        fc_a = h_a
        fc_b = h_b
        e_core = 0.0
    if len(active) == 0:
        return float(e_core + ints.vnn)
    Ca = np.array(active).T
    if Ci.shape[1]:
        Ca = Ca - Ci @ (Ci.T @ S @ Ca)
    Ca = _sym_orth_cols(Ca, S)
    nact = Ca.shape[1]
    if nelec_act is None:
        nelec_act = (nact // 2, nact - nact // 2)
    h1 = Ca.T @ fock_core @ Ca
    sa_deg = bool(ci_solver_config.get("state_average_degeneracy", False)) if ci_solver_config else False
    sa_tol = float(ci_solver_config.get("degeneracy_tol_ha", 1.0e-5)) if ci_solver_config else 1.0e-5
    sa_max = int(ci_solver_config.get("state_average_max_roots", 8)) if ci_solver_config else 8
    sa_weights = _normalize_state_weights(ci_solver_config)
    sa_n_thr = ci_solver_config.get("fci_n_threads") if ci_solver_config else None
    if ci_solver_config is not None and str(ci_solver_config.get("mode", "cas")).lower() == "restricted_config":
        h1a = Ca.T @ fc_a @ Ca
        h1b = Ca.T @ fc_b @ Ca
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        solver = ci_solver_config["solver"]
        ci_res = solver.solve(
            h1a,
            h1b,
            eri4,
            ecore=float(e_core + ints.vnn),
            return_rdm2=False,
            state_average_degeneracy=sa_deg,
            degeneracy_tol_ha=sa_tol,
            max_roots=sa_max,
        )
        return float(ci_res["energy"])
    if is_spin_split:
        h1a = Ca.T @ fc_a @ Ca
        h1b = Ca.T @ fc_b @ Ca
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        I_a = np.eye(nact)
        if nelec_act == (nact, nact):
            dm2 = 4.0 * np.einsum("pq,rs->pqrs", I_a, I_a) - 2.0 * np.einsum("ps,qr->pqrs", I_a, I_a)
            return float(e_core + ints.vnn + 2.0 * np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
        if nelec_act == (nact, 0):
            dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
            return float(e_core + ints.vnn + np.trace(h1a) + 0.5 * np.sum(eri4 * dm2))
        if nelec_act == (0, nact):
            dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
            return float(e_core + ints.vnn + np.trace(h1b) + 0.5 * np.sum(eri4 * dm2))
        if sa_weights is not None:
            e, _, _, _ = _fci_state_averaged_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), sa_weights
            )
            return float(e)
        if sa_deg:
            e, _, _ = _fci_multi_root_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
            )
            return float(e)
        e, _ = _fci_ground_state_spin_split(h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn))
        return float(e)
    if nelec_act == (nact, 0):
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        I_a = np.eye(nact)
        dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
        return float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
    if getattr(ints, "eri", None) is not None:
        eri = ao2mo.incore.full(ao2mo.restore(8, ints.eri, ints.nao), Ca)
    else:
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        eri = ao2mo.restore(8, eri4, nact)
    if sa_weights is not None:
        e, _, _, _ = _fci_state_averaged(
            h1, eri, nact, nelec_act, float(e_core + ints.vnn), sa_weights, n_threads=sa_n_thr
        )
        return float(e)
    if sa_deg:
        e, _, _ = _fci_multi_root(
            h1, eri, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
        )
        return float(e)
    e, _ = _fci_ground_state(h1, eri, nact, nelec_act, float(e_core + ints.vnn))
    return float(e)


def orthonormal_mo_guess(Xi: np.ndarray, Xa: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Orthonormal [inactive | active | virtual] MO matrix spanning the same inactive and
    active subspaces as the one-center orbitals (used to seed delocalized CASSCF so that
    its energy is guaranteed not to exceed the localized one)."""
    n = S.shape[0]
    Ci = _sym_orth_cols(Xi, S) if Xi.shape[1] else Xi
    Ya = Xa - Ci @ (Ci.T @ S @ Xa) if (Ci.shape[1] and Xa.shape[1]) else Xa
    Ca = _sym_orth_cols(Ya, S)
    occ = np.hstack([Ci, Ca])
    P = np.eye(n) - occ @ occ.T @ S
    w, v = np.linalg.eigh(P.T @ S @ P)
    Cv = P @ v[:, w > 1e-8]
    Cv = _sym_orth_cols(Cv, S)
    return np.hstack([occ, Cv])


def cas_rdm1_and_natural_orbitals(Xi: np.ndarray, Xa: np.ndarray, ints: AOIntegrals,
                                  nelec_act: Optional[Tuple[int, int]] = None,
                                  *,
                                  ci_solver_config: Optional[Dict[str, Any]] = None):
    """Evaluate exact CAS/CI energy, spin-resolved 1-RDMs, and natural orbitals.

    Returns a dictionary containing:
        energy: Total electronic + nuclear energy (Hartrees).
        Ci: Orthonormal inactive MO coefficients ``(nao, n_inact)``.
        Ca: Orthonormal active MO coefficients ``(nao, n_act)``.
        dm1_act_a: Alpha 1-RDM in the ``Ca`` basis ``(n_act, n_act)``.
        dm1_act_b: Beta 1-RDM in the ``Ca`` basis ``(n_act, n_act)``.
        dm1_act: Total active 1-RDM ``dm1_act_a + dm1_act_b``.
        dm1_a: Alpha 1-RDM in the AO basis ``(nao, nao)``.
        dm1_b: Beta 1-RDM in the AO basis ``(nao, nao)``.
        dm1_ao: Total spin-summed 1-RDM in the AO basis ``(nao, nao)``.
        nat_orbs: Natural orbitals ``[Ci | nat_Ca]`` sorted descending in occupation.
        nat_occ: Spin-summed natural occupation numbers matching ``nat_orbs``.
        nat_occ_a: Alpha occupation weights matching ``nat_orbs``.
        nat_occ_b: Beta occupation weights matching ``nat_orbs``.
    """
    from pyscf import ao2mo, fci

    S, h = ints.S, ints.h
    h_a, h_b, is_spin_split = _spin_split_h(ints)
    h_avg = 0.5 * (h_a + h_b) if is_spin_split else h
    n = ints.nao

    Ci = _sym_orth_cols(Xi, S) if Xi.shape[1] else np.zeros((n, 0))
    if Ci.shape[1]:
        Dc = Ci @ Ci.T
        Jc, Kc = _ints_jk_from_density(ints, Dc)
        if is_spin_split:
            Fc_a = h_a + 2 * Jc - Kc
            Fc_b = h_b + 2 * Jc - Kc
            Fc = 0.5 * (Fc_a + Fc_b)
        else:
            Fc = h + 2 * Jc - Kc
            Fc_a = Fc
            Fc_b = Fc
        e_core = float(np.sum(Dc * (h_avg + Fc)))
    else:
        Dc = np.zeros((n, n))
        Fc = h_avg
        Fc_a = h_a
        Fc_b = h_b
        e_core = 0.0

    Ya = Xa - Dc @ S @ Xa if (Ci.shape[1] and Xa.shape[1]) else Xa
    Ca = _sym_orth_cols(Ya, S) if Ya.shape[1] else np.zeros((n, 0))
    nact = Ca.shape[1]
    if nelec_act is None:
        nelec_act = (nact // 2, nact - nact // 2)

    civec_out: Optional[np.ndarray] = None
    civecs_deg_out: Optional[List[np.ndarray]] = None
    sa_energies_out: Optional[List[float]] = None
    sa_roots_out: int = 1
    dets_a_out: Optional[np.ndarray] = None
    dets_b_out: Optional[np.ndarray] = None
    n_dets_out: Optional[int] = None
    s_squared_out: Optional[float] = None
    sa_deg = bool(ci_solver_config.get("state_average_degeneracy", False)) if ci_solver_config else False
    sa_tol = float(ci_solver_config.get("degeneracy_tol_ha", 1.0e-5)) if ci_solver_config else 1.0e-5
    sa_max = int(ci_solver_config.get("state_average_max_roots", 8)) if ci_solver_config else 8
    sa_weights = _normalize_state_weights(ci_solver_config)
    sa_n_thr = ci_solver_config.get("fci_n_threads") if ci_solver_config else None
    sa_s2_out: Optional[List[float]] = None
    root_d1a_out: Optional[List[np.ndarray]] = None
    root_d1b_out: Optional[List[np.ndarray]] = None
    root_nat_occ_out: Optional[List[List[float]]] = None
    root_dom_dets_out: Optional[List[List[Dict[str, Any]]]] = None
    if nact == 0:
        dm1_act_a = np.zeros((0, 0))
        dm1_act_b = np.zeros((0, 0))
        e = float(e_core + ints.vnn)
        n_dets_out = 1
    elif ci_solver_config is not None and str(ci_solver_config.get("mode", "cas")).lower() == "restricted_config":
        h1a = Ca.T @ Fc_a @ Ca
        h1b = Ca.T @ Fc_b @ Ca
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        solver = ci_solver_config["solver"]
        ci_res = solver.solve(
            h1a,
            h1b,
            eri4,
            ecore=float(e_core + ints.vnn),
            return_rdm2=False,
            state_average_degeneracy=sa_deg,
            degeneracy_tol_ha=sa_tol,
            max_roots=sa_max,
        )
        e = float(ci_res["energy"])
        dm1_act_a = ci_res["dm1a"]
        dm1_act_b = ci_res["dm1b"]
        civec_out = ci_res["civec"]
        civecs_deg_out = list(ci_res.get("civecs_deg", [civec_out]))
        sa_roots_out = int(ci_res.get("state_averaged_roots", len(civecs_deg_out)))
        sa_energies_out = list(ci_res.get("state_average_energies", [e]))
        dets_a_out = ci_res["dets_a"]
        dets_b_out = ci_res["dets_b"]
        n_dets_out = int(ci_res["n_determinants"])
        s_squared_out = float(ci_res["s_squared"])
    elif is_spin_split:
        h1a = Ca.T @ Fc_a @ Ca
        h1b = Ca.T @ Fc_b @ Ca
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        I_a = np.eye(nact)
        if nelec_act == (nact, nact):
            dm1_act_a = I_a.copy()
            dm1_act_b = I_a.copy()
            dm2 = 4.0 * np.einsum("pq,rs->pqrs", I_a, I_a) - 2.0 * np.einsum("ps,qr->pqrs", I_a, I_a)
            e = float(e_core + ints.vnn + np.trace(h1a + h1b) + 0.5 * np.sum(eri4 * dm2))
            n_dets_out = 1
        elif nelec_act == (nact, 0):
            dm1_act_a = I_a.copy()
            dm1_act_b = np.zeros((nact, nact))
            dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
            e = float(e_core + ints.vnn + np.trace(h1a) + 0.5 * np.sum(eri4 * dm2))
            n_dets_out = 1
        elif nelec_act == (0, nact):
            dm1_act_a = np.zeros((nact, nact))
            dm1_act_b = I_a.copy()
            dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
            e = float(e_core + ints.vnn + np.trace(h1b) + 0.5 * np.sum(eri4 * dm2))
            n_dets_out = 1
        elif sa_weights is not None:
            e, civecs_deg_out, sa_energies_out, sa_s2_out = _fci_state_averaged_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), sa_weights
            )
            dm1_act_a = np.zeros((nact, nact), dtype=float)
            dm1_act_b = np.zeros((nact, nact), dtype=float)
            root_d1a_out = []
            root_d1b_out = []
            root_nat_occ_out = []
            root_dom_dets_out = []
            for w_r, cv_r in zip(sa_weights, civecs_deg_out):
                da_r, db_r = fci.direct_uhf.make_rdm1s(cv_r, nact, nelec_act)
                root_d1a_out.append(da_r)
                root_d1b_out.append(db_r)
                wr_n, _ = np.linalg.eigh(da_r + db_r)
                root_nat_occ_out.append([float(x) for x in np.clip(wr_n[::-1], 0.0, 2.0)])
                root_dom_dets_out.append(_dominant_determinants(cv_r, nact, nelec_act))
                dm1_act_a += float(w_r) * da_r
                dm1_act_b += float(w_r) * db_r
            civec_out = civecs_deg_out[0]
            sa_roots_out = len(civecs_deg_out)
            n_dets_out = int(civec_out.size)
            s_squared_out = float(sa_s2_out[0])
        elif sa_deg:
            e, civecs_deg_out, sa_energies_out = _fci_multi_root_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
            )
            dm1_act_a = np.zeros((nact, nact), dtype=float)
            dm1_act_b = np.zeros((nact, nact), dtype=float)
            for cv_r in civecs_deg_out:
                da_r, db_r = fci.direct_uhf.make_rdm1s(cv_r, nact, nelec_act)
                dm1_act_a += da_r
                dm1_act_b += db_r
            dm1_act_a /= float(len(civecs_deg_out))
            dm1_act_b /= float(len(civecs_deg_out))
            civec_out = civecs_deg_out[0]
            sa_roots_out = len(civecs_deg_out)
            n_dets_out = int(civec_out.size)
        else:
            e, civec = _fci_ground_state_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn)
            )
            dm1_act_a, dm1_act_b = fci.direct_uhf.make_rdm1s(civec, nact, nelec_act)
            civec_out = civec
            civecs_deg_out = [civec]
            sa_energies_out = [float(e)]
            n_dets_out = int(civec.size)
    elif nelec_act == (nact, 0):
        _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
        h1 = Ca.T @ Fc @ Ca
        dm1_act_a = np.eye(nact)
        dm1_act_b = np.zeros((nact, nact))
        dm2 = np.einsum("pq,rs->pqrs", dm1_act_a, dm1_act_a) - np.einsum("ps,qr->pqrs", dm1_act_a, dm1_act_a)
        e = float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
        n_dets_out = 1
    else:
        h1 = Ca.T @ Fc @ Ca
        if getattr(ints, "eri", None) is not None:
            eri_act = ao2mo.incore.full(ao2mo.restore(8, ints.eri, n), Ca)
        else:
            _, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=False)
            eri_act = ao2mo.restore(8, eri4, nact)
        if sa_weights is not None:
            e, civecs_deg_out, sa_energies_out, sa_s2_out = _fci_state_averaged(
                h1, eri_act, nact, nelec_act, float(e_core + ints.vnn), sa_weights, n_threads=sa_n_thr
            )
            dm1_act_a = np.zeros((nact, nact), dtype=float)
            dm1_act_b = np.zeros((nact, nact), dtype=float)
            root_d1a_out = []
            root_d1b_out = []
            root_nat_occ_out = []
            root_dom_dets_out = []
            for w_r, cv_r in zip(sa_weights, civecs_deg_out):
                da_r, db_r = fci.direct_spin1.make_rdm1s(cv_r, nact, nelec_act)
                root_d1a_out.append(da_r)
                root_d1b_out.append(db_r)
                wr_n, _ = np.linalg.eigh(da_r + db_r)
                root_nat_occ_out.append([float(x) for x in np.clip(wr_n[::-1], 0.0, 2.0)])
                root_dom_dets_out.append(_dominant_determinants(cv_r, nact, nelec_act))
                dm1_act_a += float(w_r) * da_r
                dm1_act_b += float(w_r) * db_r
            civec_out = civecs_deg_out[0]
            sa_roots_out = len(civecs_deg_out)
            n_dets_out = int(civec_out.size)
            s_squared_out = float(sa_s2_out[0])
        elif sa_deg:
            e, civecs_deg_out, sa_energies_out = _fci_multi_root(
                h1, eri_act, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
            )
            dm1_act_a = np.zeros((nact, nact), dtype=float)
            dm1_act_b = np.zeros((nact, nact), dtype=float)
            for cv_r in civecs_deg_out:
                da_r, db_r = fci.direct_spin1.make_rdm1s(cv_r, nact, nelec_act)
                dm1_act_a += da_r
                dm1_act_b += db_r
            dm1_act_a /= float(len(civecs_deg_out))
            dm1_act_b /= float(len(civecs_deg_out))
            civec_out = civecs_deg_out[0]
            sa_roots_out = len(civecs_deg_out)
            n_dets_out = int(civec_out.size)
        else:
            e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn))
            dm1_act_a, dm1_act_b = fci.direct_spin1.make_rdm1s(civec, nact, nelec_act)
            civec_out = civec
            civecs_deg_out = [civec]
            sa_energies_out = [float(e)]
            n_dets_out = int(civec.size)

    dm1_act = dm1_act_a + dm1_act_b
    dm1_a = Dc + Ca @ dm1_act_a @ Ca.T
    dm1_b = Dc + Ca @ dm1_act_b @ Ca.T
    dm1_ao = dm1_a + dm1_b

    if nact > 0:
        w_nat, v_nat = np.linalg.eigh(dm1_act)
        order = np.argsort(w_nat)[::-1]
        v_nat = v_nat[:, order]
        w_act = np.clip(w_nat[order], 0.0, 2.0)
        nat_Ca = Ca @ v_nat
        w_act_a = np.clip(np.diag(v_nat.T @ dm1_act_a @ v_nat), 0.0, 1.0)
        w_act_b = np.clip(np.diag(v_nat.T @ dm1_act_b @ v_nat), 0.0, 1.0)
    else:
        nat_Ca = np.zeros((n, 0))
        w_act = np.zeros(0)
        w_act_a = np.zeros(0)
        w_act_b = np.zeros(0)

    ni = Ci.shape[1]
    nat_orbs = np.hstack([Ci, nat_Ca])
    nat_occ = np.concatenate([np.full(ni, 2.0), w_act])
    nat_occ_a = np.concatenate([np.full(ni, 1.0), w_act_a])
    nat_occ_b = np.concatenate([np.full(ni, 1.0), w_act_b])
    return {
        "energy": float(e),
        "Ci": Ci,
        "Ca": Ca,
        "dm1_act_a": dm1_act_a,
        "dm1_act_b": dm1_act_b,
        "dm1_act": dm1_act,
        "dm1_a": dm1_a,
        "dm1_b": dm1_b,
        "dm1_ao": dm1_ao,
        "nat_orbs": nat_orbs,
        "nat_occ": nat_occ,
        "nat_occ_a": nat_occ_a,
        "nat_occ_b": nat_occ_b,
        "civec": civec_out,
        "civecs_deg": civecs_deg_out,
        "state_averaged_roots": int(sa_roots_out),
        "state_average_energies": (sa_energies_out if sa_energies_out is not None else [float(e)]),
        "state_average_weights": ([float(x) for x in sa_weights] if sa_weights is not None else None),
        "state_average_s_squared": sa_s2_out,
        "root_dm1_act_a": root_d1a_out,
        "root_dm1_act_b": root_d1b_out,
        "root_nat_occ": root_nat_occ_out,
        "root_dominant_determinants": root_dom_dets_out,
        "dets_a": dets_a_out,
        "dets_b": dets_b_out,
        "n_determinants": n_dets_out,
        "s_squared": s_squared_out,
    }


def cas_energy_and_gradient(
    Xi: np.ndarray,
    Xa: np.ndarray,
    ints: AOIntegrals,
    nelec_act: Optional[Tuple[int, int]] = None,
    *,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
    ci_solver_config: Optional[Dict[str, Any]] = None,
):
    """CI-in-active-span energy and its analytic gradient with respect to the raw
    (nonorthogonal, unnormalized) inactive and active orbital coefficients.

    Construction:
        D_c = X_i (X_i^T S X_i)^-1 X_i^T                  inactive projector density
        Y   = (1 - D_c S) X_a ,  C_a = Y (Y^T S Y)^-1/2   active orbitals
        E   = sum D_c (h + F_c) + sum_pq (C_a^T F_c C_a)_pq g_pq + 1/2 sum (pq|rs) G_pqrs + V_nn
    with F_c = h + 2J(D_c) - K(D_c) and (g, G) the FCI 1-/2-RDMs (Hellmann-Feynman: the
    CI vector is variational, so RDMs are held fixed).  E depends only on span(X_i) and
    span(X_i, X_a), which gives the projected gradients below.
    Returns (E, dE/dX_i, dE/dX_a).
    """
    from pyscf import ao2mo, fci

    S, h = ints.S, ints.h
    h_a, h_b, is_spin_split = _spin_split_h(ints)
    h_avg = 0.5 * (h_a + h_b) if is_spin_split else h
    n = ints.nao
    use_dense_jk = getattr(ints, "eri", None) is not None
    if use_dense_jk:
        Jm, Km = ints.jk_matrices()
        J = lambda g: (Jm @ g.ravel()).reshape(g.shape)
        K = lambda g: (Km @ g.ravel()).reshape(g.shape)
    else:
        def _jk_fn(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return _ints_jk_from_density(ints, g)

        J = lambda g: _jk_fn(g)[0]
        K = lambda g: _jk_fn(g)[1]
    I = np.eye(n)

    if Xi.shape[1]:
        Gi = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        wi, vi = np.linalg.eigh(Gi)
        if wi[0] < 1e-10 or not np.all(np.isfinite(wi)):
            return 1.0e8, np.zeros_like(Xi), np.zeros_like(Xa)
        Ni = (vi * (1.0 / wi)[None, :]) @ vi.T
        Dc = Xi @ Ni @ Xi.T
    else:
        Ni = np.zeros((0, 0))
        Dc = np.zeros((n, n))

    if Xa.shape[1] == 0:
        Jc, Kc = _ints_jk_from_density(ints, Dc) if not use_dense_jk else (J(Dc), K(Dc))
        Fc = h_avg + 2 * Jc - Kc
        e_core = float(np.sum(Dc * (h_avg + Fc)))
        G_Xi = 2 * (I - S @ Dc) @ (2 * Fc) @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e_core + ints.vnn), G_Xi, np.zeros((n, 0))

    Y = Xa - Dc @ S @ Xa
    Gy = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
    w, v = np.linalg.eigh(Gy)
    if w[0] < 1e-10 or not np.all(np.isfinite(w)):
        return 1.0e8, np.zeros_like(Xi), np.zeros_like(Xa)
    T = v @ np.diag(w ** -0.5) @ v.T
    Ca = Y @ T
    nact = Ca.shape[1]
    if nelec_act is None:
        nelec_act = (nact // 2, nact - nact // 2)
    sa_weights = _normalize_state_weights(ci_solver_config)
    sa_n_thr = ci_solver_config.get("fci_n_threads") if ci_solver_config else None
    if sa_weights is not None and sa_weights.size > 1 and nelec_act in ((nact, nact), (nact, 0), (0, nact)):
        raise ValueError(
            f"state_weights with {int(sa_weights.size)} roots requires >1 determinant in active space "
            f"(got nelec_act={nelec_act}, nact={nact})."
        )

    # Exact 1-determinant closed-shell fast path (zero 4-index einsum or FCI calls)
    if nelec_act == (nact, nact):
        D_tot_half = Dc + Ca @ Ca.T
        J_t, K_t = _ints_jk_from_density(ints, D_tot_half) if not use_dense_jk else (J(D_tot_half), K(D_tot_half))
        F_tot = h_avg + 2.0 * J_t - K_t
        e = float(np.sum(D_tot_half * (h_avg + F_tot)) + ints.vnn)
        G_Ca = 4.0 * (F_tot @ Ca)
        G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
        G_Xa = (I - S @ Dc) @ G_Y
        A = 2.0 * F_tot - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa

    Jc, Kc = _ints_jk_from_density(ints, Dc) if not use_dense_jk else (J(Dc), K(Dc))
    sa_deg = bool(ci_solver_config.get("state_average_degeneracy", False)) if ci_solver_config else False
    sa_tol = float(ci_solver_config.get("degeneracy_tol_ha", 1.0e-5)) if ci_solver_config else 1.0e-5
    sa_max = int(ci_solver_config.get("state_average_max_roots", 8)) if ci_solver_config else 8
    if ci_solver_config is not None and str(ci_solver_config.get("mode", "cas")).lower() == "restricted_config":
        Fc_a = h_a + 2 * Jc - Kc
        Fc_b = h_b + 2 * Jc - Kc
        Fc = 0.5 * (Fc_a + Fc_b)
        e_core = float(np.sum(Dc * (h_avg + Fc)))
        h1a = Ca.T @ Fc_a @ Ca
        h1b = Ca.T @ Fc_b @ Ca
        t3, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=True)
        ci0_prev = ci_state[0] if (ci_state is not None and len(ci_state) == 1 and not sa_deg) else None
        solver = ci_solver_config["solver"]
        ci_res = solver.solve(
            h1a,
            h1b,
            eri4,
            ecore=float(e_core + ints.vnn),
            ci0_guess=ci0_prev,
            return_rdm2=True,
            state_average_degeneracy=sa_deg,
            degeneracy_tol_ha=sa_tol,
            max_roots=sa_max,
        )
        e = float(ci_res["energy"])
        if ci_state is not None and len(ci_state) == 1:
            ci_state[0] = ci_res["civec"]
        dm1a = ci_res["dm1a"]
        dm1b = ci_res["dm1b"]
        dm2aa = ci_res["dm2aa"]
        dm2ab = ci_res["dm2ab"]
        dm2bb = ci_res["dm2bb"]
        dm1 = dm1a + dm1b
        dm2 = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb
        Q = np.einsum("mqrt,pqrt->mp", t3, dm2, optimize=True)
        G_Ca = 2.0 * (Fc_a @ Ca @ dm1a + Fc_b @ Ca @ dm1b) + 2.0 * Q
        # Exact symmetric Löwdin Fréchet derivative of Ca = Y (Y^T S Y)^{-1/2}
        # (unlike full CAS, restricted_config CI is not invariant to active-active rotations).
        B_V = v.T @ (Y.T @ G_Ca) @ v
        denom = np.sqrt(w[:, None] * w[None, :]) * (np.sqrt(w[:, None]) + np.sqrt(w[None, :]))
        W_M = v @ ((B_V + B_V.T) / denom) @ v.T
        G_Y = G_Ca @ T - S @ Y @ W_M
        G_Xa = (I - S @ Dc) @ G_Y
        Pa = Ca @ dm1 @ Ca.T
        Ja_p, Ka_p = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
        A = 2.0 * Fc + 2.0 * Ja_p - Ka_p - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa
    if is_spin_split:
        Fc_a = h_a + 2 * Jc - Kc
        Fc_b = h_b + 2 * Jc - Kc
        Fc = 0.5 * (Fc_a + Fc_b)
        e_core = float(np.sum(Dc * (h_avg + Fc)))

        if nelec_act == (nact, 0):
            Pa = Ca @ Ca.T
            Ja, Ka = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
            F_act = Fc_a + Ja - Ka
            e = float(e_core + ints.vnn + np.sum(Pa * (Fc_a + 0.5 * (Ja - Ka))))
            G_Ca = 2.0 * (F_act @ Ca)
            G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
            G_Xa = (I - S @ Dc) @ G_Y
            A = 2.0 * Fc + 2.0 * Ja - Ka - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
            G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
            return float(e), G_Xi, G_Xa

        if nelec_act == (0, nact):
            Pa = Ca @ Ca.T
            Ja, Ka = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
            F_act = Fc_b + Ja - Ka
            e = float(e_core + ints.vnn + np.sum(Pa * (Fc_b + 0.5 * (Ja - Ka))))
            G_Ca = 2.0 * (F_act @ Ca)
            G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
            G_Xa = (I - S @ Dc) @ G_Y
            A = 2.0 * Fc + 2.0 * Ja - Ka - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
            G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
            return float(e), G_Xi, G_Xa

        h1a = Ca.T @ Fc_a @ Ca
        h1b = Ca.T @ Fc_b @ Ca
        t3, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=True)
        ci0_list_prev = (
            ci_state[0]
            if (ci_state is not None and len(ci_state) == 1 and isinstance(ci_state[0], list))
            else None
        )
        ci0_prev = (
            ci_state[0]
            if (ci_state is not None and len(ci_state) == 1 and not sa_deg and sa_weights is None and not isinstance(ci_state[0], list))
            else None
        )
        if sa_weights is not None:
            e, cvs_sa, _, _ = _fci_state_averaged_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn),
                sa_weights, ci0_list_guess=ci0_list_prev,
            )
            if ci_state is not None and len(ci_state) == 1:
                ci_state[0] = list(cvs_sa)
            dm1a = np.zeros((nact, nact), dtype=float)
            dm1b = np.zeros((nact, nact), dtype=float)
            dm2aa = np.zeros((nact, nact, nact, nact), dtype=float)
            dm2ab = np.zeros((nact, nact, nact, nact), dtype=float)
            dm2bb = np.zeros((nact, nact, nact, nact), dtype=float)
            for w_r, cv_r in zip(sa_weights, cvs_sa):
                (d1a_r, d1b_r), (d2aa_r, d2ab_r, d2bb_r) = fci.direct_uhf.make_rdm12s(
                    cv_r, nact, nelec_act
                )
                wf = float(w_r)
                dm1a += wf * d1a_r
                dm1b += wf * d1b_r
                dm2aa += wf * d2aa_r
                dm2ab += wf * d2ab_r
                dm2bb += wf * d2bb_r
        elif sa_deg:
            e, cvs_deg, _ = _fci_multi_root_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
            )
            if ci_state is not None and len(ci_state) == 1:
                ci_state[0] = cvs_deg[0]
            dm1a = np.zeros((nact, nact), dtype=float)
            dm1b = np.zeros((nact, nact), dtype=float)
            dm2aa = np.zeros((nact, nact, nact, nact), dtype=float)
            dm2ab = np.zeros((nact, nact, nact, nact), dtype=float)
            dm2bb = np.zeros((nact, nact, nact, nact), dtype=float)
            for cv_r in cvs_deg:
                (d1a_r, d1b_r), (d2aa_r, d2ab_r, d2bb_r) = fci.direct_uhf.make_rdm12s(
                    cv_r, nact, nelec_act
                )
                dm1a += d1a_r
                dm1b += d1b_r
                dm2aa += d2aa_r
                dm2ab += d2ab_r
                dm2bb += d2bb_r
            inv_nd = 1.0 / float(len(cvs_deg))
            dm1a *= inv_nd
            dm1b *= inv_nd
            dm2aa *= inv_nd
            dm2ab *= inv_nd
            dm2bb *= inv_nd
        else:
            e, civec = _fci_ground_state_spin_split(
                h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn), ci0_guess=ci0_prev
            )
            if ci_state is not None and len(ci_state) == 1:
                ci_state[0] = civec
            (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_uhf.make_rdm12s(civec, nact, nelec_act)
        dm1 = dm1a + dm1b
        dm2 = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb
        Q = np.einsum("mqrt,pqrt->mp", t3, dm2, optimize=True)
        G_Ca = 2.0 * (Fc_a @ Ca @ dm1a + Fc_b @ Ca @ dm1b) + 2.0 * Q
        G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
        G_Xa = (I - S @ Dc) @ G_Y
        Pa = Ca @ dm1 @ Ca.T
        Ja_p, Ka_p = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
        A = 2.0 * Fc + 2.0 * Ja_p - Ka_p - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa

    Fc = h + 2 * Jc - Kc
    e_core = float(np.sum(Dc * (h + Fc)))

    # Exact 1-determinant high-spin fast path (zero 4-index ERI contraction or FCI calls)
    if nelec_act == (nact, 0):
        Pa = Ca @ Ca.T
        Ja, Ka = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
        F_act = Fc + Ja - Ka
        e = float(e_core + ints.vnn + np.sum(Pa * (Fc + 0.5 * (Ja - Ka))))
        G_Ca = 2.0 * (F_act @ Ca)
        G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
        G_Xa = (I - S @ Dc) @ G_Y
        A = 2.0 * Fc + 2.0 * Ja - Ka - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa

    h1 = Ca.T @ Fc @ Ca
    # Contiguous DGEMM / streaming s4 contraction: builds t3 (m,q,r,t) and 4-index ERI simultaneously
    t3, eri4 = _ints_active_eri_and_t3(ints, Ca, need_t3=True)
    eri_act = ao2mo.restore(8, eri4, nact)
    ci0_list_prev = (
        ci_state[0]
        if (ci_state is not None and len(ci_state) == 1 and isinstance(ci_state[0], list))
        else None
    )
    ci0_prev = (
        ci_state[0]
        if (ci_state is not None and len(ci_state) == 1 and not sa_deg and sa_weights is None and not isinstance(ci_state[0], list))
        else None
    )
    if sa_weights is not None:
        e, cvs_sa, _, _ = _fci_state_averaged(
            h1, eri_act, nact, nelec_act, float(e_core + ints.vnn),
            sa_weights, ci0_list_guess=ci0_list_prev, n_threads=sa_n_thr,
        )
        if ci_state is not None and len(ci_state) == 1:
            ci_state[0] = list(cvs_sa)
        dm1 = np.zeros((nact, nact), dtype=float)
        dm2 = np.zeros((nact, nact, nact, nact), dtype=float)
        for w_r, cv_r in zip(sa_weights, cvs_sa):
            d1_r, d2_r = fci.direct_spin1.make_rdm12(cv_r, nact, nelec_act)
            wf = float(w_r)
            dm1 += wf * d1_r
            dm2 += wf * d2_r
    elif sa_deg:
        e, cvs_deg, _ = _fci_multi_root(
            h1, eri_act, nact, nelec_act, float(e_core + ints.vnn), nroots=sa_max, deg_tol=sa_tol
        )
        if ci_state is not None and len(ci_state) == 1:
            ci_state[0] = cvs_deg[0]
        dm1 = np.zeros((nact, nact), dtype=float)
        dm2 = np.zeros((nact, nact, nact, nact), dtype=float)
        for cv_r in cvs_deg:
            d1_r, d2_r = fci.direct_spin1.make_rdm12(cv_r, nact, nelec_act)
            dm1 += d1_r
            dm2 += d2_r
        inv_nd = 1.0 / float(len(cvs_deg))
        dm1 *= inv_nd
        dm2 *= inv_nd
    else:
        e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn), ci0_guess=ci0_prev)
        if ci_state is not None and len(ci_state) == 1:
            ci_state[0] = civec
        dm1, dm2 = fci.direct_spin1.make_rdm12(civec, nact, nelec_act)

    # dE/dC_a (unconstrained, RDMs fixed)
    Q = np.einsum("mqrt,pqrt->mp", t3, dm2, optimize=True)
    G_Ca = 2 * Fc @ Ca @ dm1 + 2 * Q
    # through Loewdin (span-only dependence) and the inactive projection
    G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
    G_Xa = (I - S @ Dc) @ G_Y
    # dE/dD_c: explicit core terms + active energy through F_c + dependence of Y on D_c
    Pa = Ca @ dm1 @ Ca.T
    Ja_p, Ka_p = _ints_jk_from_density(ints, Pa) if not use_dense_jk else (J(Pa), K(Pa))
    A = 2 * Fc + 2 * Ja_p - Ka_p
    A -= 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
    G_Xi = 2 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
    return float(e), G_Xi, G_Xa


def cas_nuclear_gradient_intermediates(
    Xi: np.ndarray,
    Xa: np.ndarray,
    ints: Any,
    nelec_act: Optional[Tuple[int, int]] = None,
    pyscf_ctx: Optional[Any] = None,
    *,
    env_spin_grad: Optional[Dict[str, Any]] = None,
    sa_grad_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fixed-``(Xi, Xa)`` AO Lagrangian densities needed for exact analytical nuclear gradients.

    Because :class:`MaskedVB` minimizes ``E(x, c_CI)`` variationally with respect to both
    the domain-masked orbital parameters ``x`` and the CAS CI vector ``c_CI``, and raw
    columns ``(Xi, Xa)`` are independent of the AO metric ``S(R)`` when no frozen/CPHF-coupled
    orbital projector depends on nuclear coordinates (all-electron CAS), or when all frozen
    orbitals are explicitly included in ``Xi`` over the full system (``exact_backprojected``),
    the exact total nuclear gradient reduces to explicit differentiation of ``(S, h, eri)`` plus
    nuclear repulsion at fixed ``(Xi, Xa)`` (Pulay 1969).  When ``env_spin_grad`` is supplied
    (Stage M2 ``R9a``), spin-resolved and/or occupation-weighted frozen spectator densities
    (``dC_spec/dR == 0``) are differentiated directly via :func:`_weighted_orth_density_dS`.
    """
    from pyscf import ao2mo, fci, scf

    S, h = ints.S, ints.h
    n = ints.nao
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()
        J = lambda g: (Jm @ g.ravel()).reshape(g.shape)
        K = lambda g: (Km @ g.ravel()).reshape(g.shape)
    elif getattr(ints, "eri_store", None) is not None:
        def _jk_pair(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return ints.jk_from_density(g)

        J = lambda g: _jk_pair(g)[0]
        K = lambda g: _jk_pair(g)[1]
    elif pyscf_ctx is not None:
        from phatpsy.multicenter_integrals import pyscf_jk_from_ctx

        def _jk_pair(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return pyscf_jk_from_ctx(pyscf_ctx, g)

        J = lambda g: _jk_pair(g)[0]
        K = lambda g: _jk_pair(g)[1]
    else:
        raise ValueError("cas_nuclear_gradient_intermediates requires ints.eri, ints.eri_store, or pyscf_ctx.")

    if sa_grad_data is not None:
        return _cas_nuclear_gradient_intermediates_sa(
            Xi, Xa, ints, nelec_act, pyscf_ctx=pyscf_ctx,
            env_spin_grad=env_spin_grad, sa_grad_data=sa_grad_data,
        )

    if env_spin_grad is not None:
        from phatpsy.embedding import _weighted_orth_density, _weighted_orth_density_dS

        def _jk_of(D_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if getattr(ints, "eri", None) is not None:
                return J(D_mat), K(D_mat)
            return _jk_pair(D_mat)

        S_sym = 0.5 * (np.asarray(S, dtype=float) + np.asarray(S, dtype=float).T)
        h_sym = 0.5 * (np.asarray(h, dtype=float) + np.asarray(h, dtype=float).T)
        D_B_a, _ = _weighted_orth_density(
            S_sym, env_spin_grad["C_env_alpha"], env_spin_grad.get("w_env_alpha")
        )
        D_B_b, _ = _weighted_orth_density(
            S_sym, env_spin_grad["C_env_beta"], env_spin_grad.get("w_env_beta")
        )
        D_proj, _ = _weighted_orth_density(
            S_sym, env_spin_grad.get("C_env_proj"), None
        )

        if Xi.shape[1] > 0:
            Y_i = Xi - D_proj @ (S_sym @ Xi) if np.any(D_proj) else Xi.copy()
            G_i = 0.5 * (Y_i.T @ S_sym @ Y_i + (Y_i.T @ S_sym @ Y_i).T)
            wi, vi = np.linalg.eigh(G_i)
            ki = wi > 1.0e-12
            if np.any(ki):
                G_i_inv = (vi[:, ki] / wi[ki][None, :]) @ vi[:, ki].T
                D_i_act = 0.5 * (Y_i @ G_i_inv @ Y_i.T + (Y_i @ G_i_inv @ Y_i.T).T)
            else:
                D_i_act = np.zeros((n, n), dtype=float)
        else:
            D_i_act = np.zeros((n, n), dtype=float)
        D_occ = 0.5 * ((D_proj + D_i_act) + (D_proj + D_i_act).T)

        D_c_a = 0.5 * ((D_B_a + D_i_act) + (D_B_a + D_i_act).T)
        D_c_b = 0.5 * ((D_B_b + D_i_act) + (D_B_b + D_i_act).T)
        if float(np.max(np.abs(D_c_a - D_c_b))) <= 1.0e-14:
            if np.any(D_c_a):
                J_1, K_1 = _jk_of(D_c_a)
            else:
                J_1 = np.zeros((n, n), dtype=float)
                K_1 = np.zeros((n, n), dtype=float)
            J_tot_c = 2.0 * J_1
            K_ca = K_1
            K_cb = K_1
        else:
            if np.any(D_c_a):
                J_ca, K_ca = _jk_of(D_c_a)
            else:
                J_ca = np.zeros((n, n), dtype=float)
                K_ca = np.zeros((n, n), dtype=float)
            if np.any(D_c_b):
                J_cb, K_cb = _jk_of(D_c_b)
            else:
                J_cb = np.zeros((n, n), dtype=float)
                K_cb = np.zeros((n, n), dtype=float)
            J_tot_c = J_ca + J_cb
        Fc_a = 0.5 * ((h_sym + J_tot_c - K_ca) + (h_sym + J_tot_c - K_ca).T)
        Fc_b = 0.5 * ((h_sym + J_tot_c - K_cb) + (h_sym + J_tot_c - K_cb).T)
        e_core = 0.5 * (
            float(np.sum(D_c_a * (h_sym + Fc_a))) + float(np.sum(D_c_b * (h_sym + Fc_b)))
        )

        nact = int(Xa.shape[1])
        if nact == 0:
            Pa_a = np.zeros((n, n), dtype=float)
            Pa_b = np.zeros((n, n), dtype=float)
            Pa = np.zeros((n, n), dtype=float)
            Ca = np.zeros((n, 0), dtype=float)
            dm1a = np.zeros((0, 0), dtype=float)
            dm1b = np.zeros((0, 0), dtype=float)
            dm1 = np.zeros((0, 0), dtype=float)
            dm2 = np.zeros((0, 0, 0, 0), dtype=float)
            S_act_term = np.zeros((n, n), dtype=float)
            e = float(e_core + ints.vnn)
        else:
            Y = Xa - D_occ @ (S_sym @ Xa) if np.any(D_occ) else Xa.copy()
            M_ov = 0.5 * (Y.T @ S_sym @ Y + (Y.T @ S_sym @ Y).T)
            w, V = np.linalg.eigh(M_ov)
            w = np.maximum(w, 1e-14)
            inv_sqrt_w = 1.0 / np.sqrt(w)
            Tm = (V * inv_sqrt_w[None, :]) @ V.T
            Ca = Y @ Tm

            if nelec_act is None:
                nelec_act = (nact // 2, nact - nact // 2)
            h1a = 0.5 * (Ca.T @ Fc_a @ Ca + (Ca.T @ Fc_a @ Ca).T)
            h1b = 0.5 * (Ca.T @ Fc_b @ Ca + (Ca.T @ Fc_b @ Ca).T)
            is_spin_split_h = float(np.max(np.abs(h1a - h1b))) > 1.0e-14

            if getattr(ints, "eri", None) is not None:
                eri_s8_i = getattr(ints, "_eri_s8", None)
                if eri_s8_i is None:
                    eri_s8_i = ao2mo.restore(8, ints.eri, n)
                    setattr(ints, "_eri_s8", eri_s8_i)
                eri_act_s4 = ao2mo.incore.full(eri_s8_i, Ca, compact=True)
                eri4 = np.asarray(ao2mo.restore(1, eri_act_s4, nact), dtype=float)
                eri3_ca = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, Ca, Ca, Ca, optimize=True)
            elif getattr(ints, "eri_store", None) is not None:
                eri3_ca, eri4 = ints.active_eri_and_t3(Ca, need_t3=True)
                eri4 = np.asarray(eri4, dtype=float)
            else:
                Ca_py = pyscf_ctx.ao_map @ Ca
                eri_s8_ctx = getattr(pyscf_ctx, "_eri_s8", None)
                if eri_s8_ctx is not None:
                    eri_act_s4 = ao2mo.incore.full(eri_s8_ctx, Ca_py, compact=True)
                else:
                    eri_act_s4 = ao2mo.kernel(pyscf_ctx.mol, Ca_py, aosym="s4")
                eri4 = np.asarray(ao2mo.restore(1, eri_act_s4, nact), dtype=float)
                if eri_s8_ctx is not None:
                    eri3_ca = ao2mo.incore.general(
                        eri_s8_ctx, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
                    ).reshape(n, nact, nact, nact)
                else:
                    eri3_ca = ao2mo.general(
                        pyscf_ctx.mol, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
                    ).reshape(n, nact, nact, nact)

            I_a = np.eye(nact, dtype=float)
            if nelec_act == (nact, nact):
                dm1a = I_a.copy()
                dm1b = I_a.copy()
                dm2 = 4.0 * np.einsum("pq,rs->pqrs", I_a, I_a) - 2.0 * np.einsum("ps,qr->pqrs", I_a, I_a)
                e = float(e_core + ints.vnn + np.trace(h1a + h1b) + 0.5 * np.sum(eri4 * dm2))
            elif nelec_act == (nact, 0):
                dm1a = I_a.copy()
                dm1b = np.zeros((nact, nact), dtype=float)
                dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
                e = float(e_core + ints.vnn + np.trace(h1a) + 0.5 * np.sum(eri4 * dm2))
            elif nelec_act == (0, nact):
                dm1a = np.zeros((nact, nact), dtype=float)
                dm1b = I_a.copy()
                dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
                e = float(e_core + ints.vnn + np.trace(h1b) + 0.5 * np.sum(eri4 * dm2))
            elif is_spin_split_h:
                e, civec = _fci_ground_state_spin_split(
                    h1a, h1b, eri4, nact, nelec_act, float(e_core + ints.vnn)
                )
                (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_uhf.make_rdm12s(
                    civec, nact, nelec_act
                )
                dm2 = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb
            else:
                eri_act = ao2mo.restore(8, eri4, nact)
                e, civec = _fci_ground_state(
                    h1a, eri_act, nact, nelec_act, float(e_core + ints.vnn)
                )
                (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_spin1.make_rdm12s(
                    civec, nact, nelec_act
                )
                dm2 = dm2aa + dm2ab + dm2ab.transpose(2, 3, 0, 1) + dm2bb

            dm1 = dm1a + dm1b
            Pa_a = Ca @ dm1a @ Ca.T
            Pa_a = 0.5 * (Pa_a + Pa_a.T)
            Pa_b = Ca @ dm1b @ Ca.T
            Pa_b = 0.5 * (Pa_b + Pa_b.T)
            Pa = Pa_a + Pa_b
            Q_ca = np.einsum("mqrt,pqrt->mp", eri3_ca, dm2, optimize=True)
            G_Ca = 2.0 * (Fc_a @ Ca @ dm1a + Fc_b @ Ca @ dm1b) + 2.0 * Q_ca

            B_V = V.T @ (Y.T @ G_Ca) @ V
            denom = np.sqrt(w[:, None] * w[None, :]) * (np.sqrt(w[:, None]) + np.sqrt(w[None, :]))
            W_M = V @ (0.5 * (B_V + B_V.T) / denom) @ V.T
            S_act_term = -Y @ W_M @ Y.T - 0.5 * (D_occ @ G_Ca @ Ca.T + Ca @ G_Ca.T @ D_occ)

        if nact > 0:
            if float(np.max(np.abs(Pa_a - Pa_b))) <= 1.0e-14:
                J_Pa, K_Pa = _jk_of(Pa)
                K_Pa_a = 0.5 * K_Pa
                K_Pa_b = 0.5 * K_Pa
            else:
                if np.any(Pa_a):
                    J_Pa_a, K_Pa_a = _jk_of(Pa_a)
                else:
                    J_Pa_a = np.zeros((n, n), dtype=float)
                    K_Pa_a = np.zeros((n, n), dtype=float)
                if np.any(Pa_b):
                    J_Pa_b, K_Pa_b = _jk_of(Pa_b)
                else:
                    J_Pa_b = np.zeros((n, n), dtype=float)
                    K_Pa_b = np.zeros((n, n), dtype=float)
                J_Pa = J_Pa_a + J_Pa_b
        else:
            J_Pa = np.zeros((n, n), dtype=float)
            K_Pa_a = np.zeros((n, n), dtype=float)
            K_Pa_b = np.zeros((n, n), dtype=float)

        A_B_a = Fc_a + J_Pa - K_Pa_a
        A_B_b = Fc_b + J_Pa - K_Pa_b
        A_i = A_B_a + A_B_b
        dS_Ba = _weighted_orth_density_dS(
            S_sym, env_spin_grad["C_env_alpha"], env_spin_grad.get("w_env_alpha"), A_B_a
        )
        dS_Bb = _weighted_orth_density_dS(
            S_sym, env_spin_grad["C_env_beta"], env_spin_grad.get("w_env_beta"), A_B_b
        )
        dS_i = (
            (-D_occ @ A_i @ D_occ + D_proj @ A_i @ D_proj)
            if Xi.shape[1] > 0
            else np.zeros((n, n), dtype=float)
        )
        dE_dS_raw = dS_Ba + dS_Bb + dS_i + S_act_term
        dE_dS = 0.5 * (dE_dS_raw + dE_dS_raw.T)
        D_tot_a = D_c_a + Pa_a
        D_tot_b = D_c_b + Pa_b
        D_tot = D_tot_a + D_tot_b
        is_spin_split_out = bool(
            float(np.max(np.abs(D_tot_a - D_tot_b))) > 1.0e-14
            or float(np.max(np.abs(Pa_a - Pa_b))) > 1.0e-14
        )
        return {
            "energy": float(e),
            "D_tot": D_tot,
            "D_tot_a": D_tot_a,
            "D_tot_b": D_tot_b,
            "dE_dS": dE_dS,
            "Dc": 0.5 * (D_c_a + D_c_b),
            "Pa": Pa,
            "Pa_a": Pa_a,
            "Pa_b": Pa_b,
            "Ca": Ca,
            "dm1": dm1,
            "dm1a": dm1a,
            "dm1b": dm1b,
            "dm2": dm2,
            "is_spin_split": is_spin_split_out,
        }

    if Xi.shape[1]:
        Sc = 0.5 * (Xi.T @ S @ Xi + (Xi.T @ S @ Xi).T)
        Ni = np.linalg.inv(Sc)
        Dc = Xi @ Ni @ Xi.T
    else:
        Ni = np.zeros((0, 0))
        Dc = np.zeros((n, n))
    if getattr(ints, "eri", None) is None and pyscf_ctx is not None and Xi.shape[1]:
        J_Dc, K_Dc = _jk_pair(Dc)
        Fc = h + 2.0 * J_Dc - K_Dc
    else:
        Fc = h + 2.0 * J(Dc) - K(Dc)
    e_core = float(np.sum(Dc * (h + Fc)))

    nact = Xa.shape[1]
    if nact == 0:
        Pa = np.zeros((n, n))
        Ca = np.zeros((n, 0))
        dm1 = np.zeros((0, 0))
        dm2 = np.zeros((0, 0, 0, 0))
        S_act_term = np.zeros((n, n))
        e = float(e_core + ints.vnn)
    else:
        Y = Xa - Dc @ (S @ Xa) if Xi.shape[1] else Xa.copy()
        M_ov = 0.5 * (Y.T @ S @ Y + (Y.T @ S @ Y).T)
        w, V = np.linalg.eigh(M_ov)
        w = np.maximum(w, 1e-14)
        inv_sqrt_w = 1.0 / np.sqrt(w)
        Tm = (V * inv_sqrt_w[None, :]) @ V.T
        Ca = Y @ Tm

        if nelec_act is None:
            nelec_act = (nact // 2, nact - nact // 2)
        h1 = Ca.T @ Fc @ Ca
        if getattr(ints, "eri", None) is not None:
            if nelec_act == (nact, 0):
                eri4 = np.einsum("mnls,mp,nq,lr,st->pqrt", ints.eri, Ca, Ca, Ca, Ca, optimize=True)
                dm1 = np.eye(nact)
                dm2 = np.einsum("pq,rs->pqrs", dm1, dm1) - np.einsum("ps,qr->pqrs", dm1, dm1)
                e = float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
            else:
                eri_s8_i = getattr(ints, "_eri_s8", None)
                if eri_s8_i is None:
                    eri_s8_i = ao2mo.restore(8, ints.eri, n)
                    setattr(ints, "_eri_s8", eri_s8_i)
                eri_act = ao2mo.incore.full(eri_s8_i, Ca)
                e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn))
                dm1, dm2 = fci.direct_spin1.make_rdm12(civec, nact, nelec_act)
            eri3_ca = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, Ca, Ca, Ca, optimize=True)
        elif getattr(ints, "eri_store", None) is not None:
            t3_loc, eri4 = ints.active_eri_and_t3(Ca, need_t3=True)
            if nelec_act == (nact, 0):
                dm1 = np.eye(nact)
                dm2 = np.einsum("pq,rs->pqrs", dm1, dm1) - np.einsum("ps,qr->pqrs", dm1, dm1)
                e = float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
            else:
                eri_act = ao2mo.restore(8, eri4, nact)
                e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn))
                dm1, dm2 = fci.direct_spin1.make_rdm12(civec, nact, nelec_act)
            eri3_ca = t3_loc
        else:
            Ca_py = pyscf_ctx.ao_map @ Ca
            eri_s8_ctx = getattr(pyscf_ctx, "_eri_s8", None)
            if eri_s8_ctx is not None:
                eri_act_s4 = ao2mo.incore.full(eri_s8_ctx, Ca_py, compact=True)
            else:
                eri_act_s4 = ao2mo.kernel(pyscf_ctx.mol, Ca_py, aosym="s4")
            if nelec_act == (nact, 0):
                eri4 = np.asarray(ao2mo.restore(1, eri_act_s4, nact), dtype=float)
                dm1 = np.eye(nact)
                dm2 = np.einsum("pq,rs->pqrs", dm1, dm1) - np.einsum("ps,qr->pqrs", dm1, dm1)
                e = float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
            else:
                eri_act = ao2mo.restore(8, eri_act_s4, nact)
                e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn))
                dm1, dm2 = fci.direct_spin1.make_rdm12(civec, nact, nelec_act)
            if eri_s8_ctx is not None:
                eri3_ca = ao2mo.incore.general(
                    eri_s8_ctx, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
                ).reshape(n, nact, nact, nact)
            else:
                eri3_ca = ao2mo.general(
                    pyscf_ctx.mol, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
                ).reshape(n, nact, nact, nact)

        Pa = Ca @ dm1 @ Ca.T
        Q_ca = np.einsum("mqrt,pqrt->mp", eri3_ca, dm2, optimize=True)
        G_Ca = 2.0 * (Fc @ Ca @ dm1) + 2.0 * Q_ca

        B_V = V.T @ (Y.T @ G_Ca) @ V
        denom = np.sqrt(w[:, None] * w[None, :]) * (np.sqrt(w[:, None]) + np.sqrt(w[None, :]))
        W_M = V @ (0.5 * (B_V + B_V.T) / denom) @ V.T
        S_act_term = -Y @ W_M @ Y.T - 0.5 * (Dc @ G_Ca @ Ca.T + Ca @ G_Ca.T @ Dc)

    if getattr(ints, "eri", None) is None and pyscf_ctx is not None and nact > 0:
        Ja, Ka = _jk_pair(Pa)
    else:
        Ja = J(Pa) if nact > 0 else np.zeros((n, n))
        Ka = K(Pa) if nact > 0 else np.zeros((n, n))
    Ac = 2.0 * Fc + 2.0 * Ja - Ka
    dE_dS_raw = -Dc @ Ac @ Dc + S_act_term
    dE_dS = 0.5 * (dE_dS_raw + dE_dS_raw.T)
    D_tot = 2.0 * Dc + Pa
    return {
        "energy": float(e),
        "D_tot": D_tot,
        "D_tot_a": 0.5 * D_tot,
        "D_tot_b": 0.5 * D_tot,
        "dE_dS": dE_dS,
        "Dc": Dc,
        "Pa": Pa,
        "Pa_a": 0.5 * Pa,
        "Pa_b": 0.5 * Pa,
        "Ca": Ca,
        "dm1": dm1,
        "dm2": dm2,
        "is_spin_split": False,
    }


def _cas_nuclear_gradient_intermediates_sa(
    Xi: np.ndarray,
    Xa: np.ndarray,
    ints: Any,
    nelec_act: Optional[Tuple[int, int]] = None,
    pyscf_ctx: Optional[Any] = None,
    *,
    env_spin_grad: Optional[Dict[str, Any]] = None,
    sa_grad_data: Dict[str, Any],
) -> Dict[str, Any]:
    """SA-CPMCSCF Lagrangian AO densities (direct + CI response + orbital Z-vector response).

    Supports both ``env_spin_grad is None`` (all-electron or ``exact_backprojected`` with
    frozen core columns inside ``Xi``) and ``env_spin_grad is not None`` (spin-resolved
    and/or odd-Z frozen spectators differentiated via ``_weighted_orth_density_dS``).
    """
    from pyscf import ao2mo

    def _sym_m(M: np.ndarray) -> np.ndarray:
        return 0.5 * (M + M.T)

    S = _sym_m(np.asarray(ints.S, dtype=float))
    h = _sym_m(np.asarray(ints.h, dtype=float))
    n = int(ints.nao)

    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()

        def _jk_of(D_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            Ds = _sym_m(D_mat)
            f = Ds.ravel()
            return _sym_m((Jm @ f).reshape(Ds.shape)), _sym_m((Km @ f).reshape(Ds.shape))
    elif getattr(ints, "eri_store", None) is not None:
        def _jk_of(D_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            j_m, k_m = ints.jk_from_density(_sym_m(D_mat))
            return _sym_m(j_m), _sym_m(k_m)
    elif pyscf_ctx is not None:
        from phatpsy.multicenter_integrals import pyscf_jk_from_ctx

        def _jk_of(D_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            j_m, k_m = pyscf_jk_from_ctx(pyscf_ctx, _sym_m(D_mat))
            return _sym_m(j_m), _sym_m(k_m)
    else:
        raise ValueError("sa_grad_data requires ints.eri, ints.eri_store, or pyscf_ctx.")

    include_core = bool(sa_grad_data.get("include_core", True))
    dm1a_eff = np.asarray(sa_grad_data["dm1a_eff"], dtype=float)
    dm1b_eff = np.asarray(sa_grad_data["dm1b_eff"], dtype=float)
    dm1_eff = dm1a_eff + dm1b_eff
    dm2_eff = np.asarray(sa_grad_data["dm2_eff"], dtype=float)
    dm1a_sa = np.asarray(sa_grad_data["dm1a_sa"], dtype=float)
    dm1b_sa = np.asarray(sa_grad_data["dm1b_sa"], dtype=float)
    dm1_sa = dm1a_sa + dm1b_sa
    dm2_sa = np.asarray(sa_grad_data["dm2_sa"], dtype=float)
    dXi = sa_grad_data.get("delta_Xi")
    dXa = sa_grad_data.get("delta_Xa")
    has_orb = (
        dXi is not None
        and dXa is not None
        and (
            (np.size(dXi) > 0 and float(np.linalg.norm(dXi)) > 0.0)
            or (np.size(dXa) > 0 and float(np.linalg.norm(dXa)) > 0.0)
        )
    )
    if has_orb:
        dXi = np.asarray(dXi, dtype=float)
        dXa = np.asarray(dXa, dtype=float)
    else:
        dXi = np.zeros_like(Xi)
        dXa = np.zeros_like(Xa)

    nact = int(Xa.shape[1])
    I_n = np.eye(n, dtype=float)

    if env_spin_grad is not None:
        from phatpsy.embedding import _weighted_orth_density, _weighted_orth_density_dS

        D_B_a, _ = _weighted_orth_density(S, env_spin_grad["C_env_alpha"], env_spin_grad.get("w_env_alpha"))
        D_B_b, _ = _weighted_orth_density(S, env_spin_grad["C_env_beta"], env_spin_grad.get("w_env_beta"))
        D_proj, _ = _weighted_orth_density(S, env_spin_grad.get("C_env_proj"), None)
        if Xi.shape[1] > 0:
            Y_i = Xi - D_proj @ (S @ Xi) if np.any(D_proj) else Xi.copy()
            G_i = _sym_m(Y_i.T @ S @ Y_i)
            wi, vi = np.linalg.eigh(G_i)
            ki = wi > 1.0e-12
            G_i_inv = (vi[:, ki] / wi[ki][None, :]) @ vi[:, ki].T if np.any(ki) else np.zeros((Xi.shape[1], Xi.shape[1]))
            D_i_act = _sym_m(Y_i @ G_i_inv @ Y_i.T)
        else:
            Y_i = np.zeros((n, 0), dtype=float)
            G_i_inv = np.zeros((0, 0), dtype=float)
            D_i_act = np.zeros((n, n), dtype=float)
        D_occ = _sym_m(D_proj + D_i_act)
        D_c_a = _sym_m(D_B_a + D_i_act)
        D_c_b = _sym_m(D_B_b + D_i_act)
        if float(np.max(np.abs(D_c_a - D_c_b))) <= 1.0e-14:
            J_1, K_1 = _jk_of(D_c_a) if np.any(D_c_a) else (np.zeros((n, n)), np.zeros((n, n)))
            J_tot_c = 2.0 * J_1
            K_ca = K_1
            K_cb = K_1
        else:
            J_ca, K_ca = _jk_of(D_c_a) if np.any(D_c_a) else (np.zeros((n, n)), np.zeros((n, n)))
            J_cb, K_cb = _jk_of(D_c_b) if np.any(D_c_b) else (np.zeros((n, n)), np.zeros((n, n)))
            J_tot_c = J_ca + J_cb
        Fc_a = _sym_m(h + J_tot_c - K_ca)
        Fc_b = _sym_m(h + J_tot_c - K_cb)
        Fc_avg = 0.5 * (Fc_a + Fc_b)
        P_proj = D_occ
    else:
        if Xi.shape[1] > 0:
            G_i = _sym_m(Xi.T @ S @ Xi)
            wi, vi = np.linalg.eigh(G_i)
            G_i_inv = (vi / np.maximum(wi, 1.0e-14)[None, :]) @ vi.T
            D_c = _sym_m(Xi @ G_i_inv @ Xi.T)
        else:
            G_i_inv = np.zeros((0, 0), dtype=float)
            D_c = np.zeros((n, n), dtype=float)
        D_c_a = D_c
        D_c_b = D_c
        D_occ = D_c
        D_proj = np.zeros((n, n), dtype=float)
        Y_i = Xi
        if np.any(D_c):
            J_1, K_1 = _jk_of(D_c)
            Fc_a = _sym_m(h + 2.0 * J_1 - K_1)
        else:
            Fc_a = h.copy()
        Fc_b = Fc_a
        Fc_avg = Fc_a
        P_proj = D_c

    Y = Xa - P_proj @ (S @ Xa) if np.any(P_proj) else Xa.copy()
    M_ov = _sym_m(Y.T @ S @ Y)
    w, V = np.linalg.eigh(M_ov)
    w = np.maximum(w, 1.0e-14)
    sqrt_w = np.sqrt(w)
    sqrt_sum = sqrt_w[:, None] + sqrt_w[None, :]
    denom = (sqrt_w[:, None] * sqrt_w[None, :]) * sqrt_sum
    Tm = (V / sqrt_w[None, :]) @ V.T
    Ca = Y @ Tm

    if getattr(ints, "eri", None) is not None:
        eri3_ca = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, Ca, Ca, Ca, optimize=True)
    elif getattr(ints, "eri_store", None) is not None:
        eri3_ca, _ = ints.active_eri_and_t3(Ca, need_t3=True)
    else:
        Ca_py = pyscf_ctx.ao_map @ Ca
        eri_s8_ctx = getattr(pyscf_ctx, "_eri_s8", None)
        if eri_s8_ctx is not None:
            eri3_ca = ao2mo.incore.general(
                eri_s8_ctx, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
            ).reshape(n, nact, nact, nact)
        else:
            eri3_ca = ao2mo.general(
                pyscf_ctx.mol, (pyscf_ctx.ao_map, Ca_py, Ca_py, Ca_py), compact=False
            ).reshape(n, nact, nact, nact)

    # Effective (direct + CI-response) active densities & dE/dS
    Pa_a_eff = _sym_m(Ca @ dm1a_eff @ Ca.T)
    Pa_b_eff = _sym_m(Ca @ dm1b_eff @ Ca.T)
    Pa_eff = Pa_a_eff + Pa_b_eff
    Q_eff = np.einsum("mqrt,pqrt->mp", eri3_ca, dm2_eff, optimize=True)
    G_Ca_eff = 2.0 * (Fc_a @ Ca @ dm1a_eff + Fc_b @ Ca @ dm1b_eff) + 2.0 * Q_eff
    B_eff_sym = _sym_m(Y.T @ G_Ca_eff)
    W_M_eff = V @ ((V.T @ B_eff_sym @ V) / denom) @ V.T
    S_act_eff = -Y @ W_M_eff @ Y.T - 0.5 * (P_proj @ G_Ca_eff @ Ca.T + Ca @ G_Ca_eff.T @ P_proj)

    if float(np.max(np.abs(Pa_a_eff - Pa_b_eff))) <= 1.0e-14:
        J_Pe, K_Pe = _jk_of(Pa_eff) if np.any(Pa_eff) else (np.zeros((n, n)), np.zeros((n, n)))
        K_Pe_a = 0.5 * K_Pe
        K_Pe_b = 0.5 * K_Pe
    else:
        J_Pea, K_Pe_a = _jk_of(Pa_a_eff) if np.any(Pa_a_eff) else (np.zeros((n, n)), np.zeros((n, n)))
        J_Peb, K_Pe_b = _jk_of(Pa_b_eff) if np.any(Pa_b_eff) else (np.zeros((n, n)), np.zeros((n, n)))
        J_Pe = J_Pea + J_Peb

    if env_spin_grad is not None:
        A_Ba_eff = (Fc_a if include_core else 0.0) + J_Pe - K_Pe_a
        A_Bb_eff = (Fc_b if include_core else 0.0) + J_Pe - K_Pe_b
        A_i_eff = A_Ba_eff + A_Bb_eff
        dS_eff_raw = (
            _weighted_orth_density_dS(S, env_spin_grad["C_env_alpha"], env_spin_grad.get("w_env_alpha"), A_Ba_eff)
            + _weighted_orth_density_dS(S, env_spin_grad["C_env_beta"], env_spin_grad.get("w_env_beta"), A_Bb_eff)
            + ((-D_occ @ A_i_eff @ D_occ + D_proj @ A_i_eff @ D_proj) if Xi.shape[1] > 0 else np.zeros((n, n)))
            + S_act_eff
        )
    else:
        A_c_eff = (2.0 * Fc_avg if include_core else 0.0) + 2.0 * J_Pe - (K_Pe_a + K_Pe_b)
        dS_eff_raw = -D_c @ A_c_eff @ D_c + S_act_eff

    dE_dS = _sym_m(dS_eff_raw)
    D_1e = (D_c_a + D_c_b if include_core else np.zeros((n, n))) + Pa_eff

    # Orbital Z-vector response terms (directional derivative of SA energy along (dXi, dXa))
    if has_orb:
        if Xi.shape[1] > 0:
            tmp_d = (I_n - D_occ @ S) @ dXi @ G_i_inv @ Y_i.T
            dDc = tmp_d + tmp_d.T
            dJc, dKc = _jk_of(dDc)
            dFc = 2.0 * dJc - dKc
        else:
            dDc = np.zeros((n, n), dtype=float)
            dFc = np.zeros((n, n), dtype=float)
        dY = (I_n - P_proj @ S) @ dXa - dDc @ (S @ Xa)
        dM_raw = dY.T @ S @ Y
        dM = dM_raw + dM_raw.T
        dM_V = V.T @ dM @ V
        dT = -V @ (dM_V / denom) @ V.T
        dM_half = V @ (dM_V / sqrt_sum) @ V.T
        dCa = dY @ Tm + Y @ dT

        Pa_a_sa = _sym_m(Ca @ dm1a_sa @ Ca.T)
        Pa_b_sa = _sym_m(Ca @ dm1b_sa @ Ca.T)
        Pa_sa = Pa_a_sa + Pa_b_sa
        dPa_a_raw = dCa @ dm1a_sa @ Ca.T
        dPa_a_sa = dPa_a_raw + dPa_a_raw.T
        dPa_b_raw = dCa @ dm1b_sa @ Ca.T
        dPa_b_sa = dPa_b_raw + dPa_b_raw.T
        dPa_sa = dPa_a_sa + dPa_b_sa

        # dQ_sa = sum_{qrt} [(m dCa_q | r t) + 2 (m q | dCa_r t)] dm2_sa[p,q,r,t]
        if getattr(ints, "eri", None) is not None:
            t3_d1 = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, dCa, Ca, Ca, optimize=True)
            t3_d2 = np.einsum("mnls,nq,lr,st->mqrt", ints.eri, Ca, dCa, Ca, optimize=True)
        elif getattr(ints, "eri_store", None) is not None:
            eri_s8 = ints.eri_store.to_s8()
            eye_n = np.eye(n, dtype=float)
            t3_d1 = ao2mo.incore.general(eri_s8, (eye_n, dCa, Ca, Ca), compact=False).reshape(n, nact, nact, nact)
            t3_d2 = ao2mo.incore.general(eri_s8, (eye_n, Ca, dCa, Ca), compact=False).reshape(n, nact, nact, nact)
        else:
            ao_map = pyscf_ctx.ao_map
            Ca_py = ao_map @ Ca
            dCa_py = ao_map @ dCa
            eri_s8_ctx = getattr(pyscf_ctx, "_eri_s8", None)
            if eri_s8_ctx is not None:
                t3_d1 = ao2mo.incore.general(eri_s8_ctx, (ao_map, dCa_py, Ca_py, Ca_py), compact=False).reshape(n, nact, nact, nact)
                t3_d2 = ao2mo.incore.general(eri_s8_ctx, (ao_map, Ca_py, dCa_py, Ca_py), compact=False).reshape(n, nact, nact, nact)
            else:
                t3_d1 = ao2mo.general(pyscf_ctx.mol, (ao_map, dCa_py, Ca_py, Ca_py), compact=False).reshape(n, nact, nact, nact)
                t3_d2 = ao2mo.general(pyscf_ctx.mol, (ao_map, Ca_py, dCa_py, Ca_py), compact=False).reshape(n, nact, nact, nact)

        Q_sa = np.einsum("mqrt,pqrt->mp", eri3_ca, dm2_sa, optimize=True)
        dQ_sa = np.einsum("mqrt,pqrt->mp", t3_d1 + 2.0 * t3_d2, dm2_sa, optimize=True)
        G_Ca_sa = 2.0 * (Fc_a @ Ca @ dm1a_sa + Fc_b @ Ca @ dm1b_sa) + 2.0 * Q_sa
        dG_Ca_sa = 2.0 * (dFc @ Ca @ dm1_sa + Fc_a @ dCa @ dm1a_sa + Fc_b @ dCa @ dm1b_sa) + 2.0 * dQ_sa

        B_sa_sym = _sym_m(Y.T @ G_Ca_sa)
        W_M_sa = V @ ((V.T @ B_sa_sym @ V) / denom) @ V.T
        dB_raw = dY.T @ G_Ca_sa + Y.T @ dG_Ca_sa
        dB_sym = _sym_m(dB_raw)
        R_W = (
            dT @ B_sa_sym @ Tm
            + Tm @ dB_sym @ Tm
            + Tm @ B_sa_sym @ dT
            - (dM_half @ W_M_sa + W_M_sa @ dM_half)
        )
        dW_M_sa = V @ ((V.T @ _sym_m(R_W) @ V) / sqrt_sum) @ V.T

        dS_act_orb = (
            -(dY @ W_M_sa @ Y.T + Y @ dW_M_sa @ Y.T + Y @ W_M_sa @ dY.T)
            - 0.5 * (
                dDc @ G_Ca_sa @ Ca.T + P_proj @ dG_Ca_sa @ Ca.T + P_proj @ G_Ca_sa @ dCa.T
                + dCa @ G_Ca_sa.T @ P_proj + Ca @ dG_Ca_sa.T @ P_proj + Ca @ G_Ca_sa.T @ dDc
            )
        )
        if float(np.max(np.abs(Pa_a_sa - Pa_b_sa))) <= 1.0e-14:
            J_Ps, K_Ps = _jk_of(Pa_sa)
            K_Ps_a = K_Ps_b = 0.5 * K_Ps
        else:
            J_Psa, K_Ps_a = _jk_of(Pa_a_sa)
            J_Psb, K_Ps_b = _jk_of(Pa_b_sa)
            J_Ps = J_Psa + J_Psb
        if float(np.max(np.abs(dPa_a_sa - dPa_b_sa))) <= 1.0e-14:
            dJ_Ps, dK_Ps = _jk_of(dPa_sa)
            dK_Ps_a = dK_Ps_b = 0.5 * dK_Ps
        else:
            dJ_Psa, dK_Ps_a = _jk_of(dPa_a_sa)
            dJ_Psb, dK_Ps_b = _jk_of(dPa_b_sa)
            dJ_Ps = dJ_Psa + dJ_Psb

        if env_spin_grad is not None:
            A_Ba_sa = Fc_a + J_Ps - K_Ps_a
            A_Bb_sa = Fc_b + J_Ps - K_Ps_b
            A_i_sa = A_Ba_sa + A_Bb_sa
            dA_Ba_sa = dFc + dJ_Ps - dK_Ps_a
            dA_Bb_sa = dFc + dJ_Ps - dK_Ps_b
            dA_i_sa = dA_Ba_sa + dA_Bb_sa
            dS_i_orb = (
                -(dDc @ A_i_sa @ D_occ + D_occ @ dA_i_sa @ D_occ + D_occ @ A_i_sa @ dDc)
                + D_proj @ dA_i_sa @ D_proj
                if Xi.shape[1] > 0
                else np.zeros((n, n), dtype=float)
            )
            dS_orb_raw = (
                _weighted_orth_density_dS(S, env_spin_grad["C_env_alpha"], env_spin_grad.get("w_env_alpha"), dA_Ba_sa)
                + _weighted_orth_density_dS(S, env_spin_grad["C_env_beta"], env_spin_grad.get("w_env_beta"), dA_Bb_sa)
                + dS_i_orb
                + dS_act_orb
            )
        else:
            Ac_sa = 2.0 * Fc_avg + 2.0 * J_Ps - (K_Ps_a + K_Ps_b)
            dAc_sa = 2.0 * dFc + 2.0 * dJ_Ps - (dK_Ps_a + dK_Ps_b)
            dS_orb_raw = -(dDc @ Ac_sa @ D_c + D_c @ dAc_sa @ D_c + D_c @ Ac_sa @ dDc) + dS_act_orb

        dE_dS = _sym_m(dE_dS + dS_orb_raw)
        D_1e = D_1e + 2.0 * dDc + dPa_sa
    else:
        dDc = np.zeros((n, n), dtype=float)
        dCa = np.zeros((n, nact), dtype=float)
        Pa_a_sa = np.zeros((n, n), dtype=float)
        Pa_b_sa = np.zeros((n, n), dtype=float)
        Pa_sa = np.zeros((n, n), dtype=float)
        dPa_a_sa = np.zeros((n, n), dtype=float)
        dPa_b_sa = np.zeros((n, n), dtype=float)
        dPa_sa = np.zeros((n, n), dtype=float)

    # Assemble exact bilinear 2e pairs: E_2e = sum c (L J(R)) + sum c (La K(Ra))
    coul_pairs: List[Tuple[float, np.ndarray, np.ndarray]] = []
    exch_pairs: List[Tuple[float, np.ndarray, np.ndarray]] = []
    D_tot_a_eff = D_c_a + Pa_a_eff
    D_tot_b_eff = D_c_b + Pa_b_eff
    D_tot_eff = D_tot_a_eff + D_tot_b_eff
    Dc_tot = D_c_a + D_c_b
    if include_core:
        coul_pairs.append((0.5, D_tot_eff, D_tot_eff))
        if nact > 0:
            coul_pairs.append((-0.5, Pa_eff, Pa_eff))
        exch_pairs.append((-0.5, D_tot_a_eff, D_tot_a_eff))
        exch_pairs.append((-0.5, D_tot_b_eff, D_tot_b_eff))
        if nact > 0:
            exch_pairs.append((0.5, Pa_a_eff, Pa_a_eff))
            exch_pairs.append((0.5, Pa_b_eff, Pa_b_eff))
    elif nact > 0:
        coul_pairs.append((1.0, Dc_tot, Pa_eff))
        exch_pairs.append((-1.0, D_c_a, Pa_a_eff))
        exch_pairs.append((-1.0, D_c_b, Pa_b_eff))

    if has_orb:
        D_sa_a = D_c_a + Pa_a_sa
        D_sa_b = D_c_b + Pa_b_sa
        D_sa = D_sa_a + D_sa_b
        dD_sa_a = dDc + dPa_a_sa
        dD_sa_b = dDc + dPa_b_sa
        dD_sa = dD_sa_a + dD_sa_b
        coul_pairs.append((1.0, D_sa, dD_sa))
        if nact > 0:
            coul_pairs.append((-1.0, Pa_sa, dPa_sa))
        exch_pairs.append((-1.0, D_sa_a, dD_sa_a))
        exch_pairs.append((-1.0, D_sa_b, dD_sa_b))
        if nact > 0:
            exch_pairs.append((1.0, Pa_a_sa, dPa_a_sa))
            exch_pairs.append((1.0, Pa_b_sa, dPa_b_sa))

    return {
        "energy": 0.0,
        "D_tot": D_1e,
        "D_tot_a": D_tot_a_eff,
        "D_tot_b": D_tot_b_eff,
        "dE_dS": dE_dS,
        "Dc": 0.5 * Dc_tot,
        "Pa": Pa_eff,
        "Pa_a": Pa_a_eff,
        "Pa_b": Pa_b_eff,
        "Ca": Ca,
        "dCa": dCa,
        "dm1": dm1_eff,
        "dm1a": dm1a_eff,
        "dm1b": dm1b_eff,
        "dm2": dm2_eff,
        "dm2_sa": dm2_sa,
        "is_spin_split": True,
        "use_general_2e": True,
        "has_orbital_response": bool(has_orb),
        "include_core": include_core,
        "coul_pairs": coul_pairs,
        "exch_pairs": exch_pairs,
    }


def structure_ci_energy(inactive, pairs, ints: AOIntegrals) -> Tuple[float, np.ndarray]:
    """Variational mixing of the 2^n covalent determinant products is NOT used; instead
    this returns the lowest eigenvalue over the space spanned by the PP determinants
    (a cheap upper bound on full-valence spin-coupling within the same orbitals)."""
    dets = pp_determinants(inactive, pairs)
    _, Smat, Hmat = expectation(dets, ints)
    w, v = np.linalg.eigh(Smat)
    keep = w > 1e-10 * w.max()
    X = v[:, keep] / np.sqrt(w[keep])
    e, u = np.linalg.eigh(X.T @ Hmat @ X)
    return float(e[0]), X @ u[:, 0]


# ---------------------------------------------------------------------------
# One-center, symmetry-adapted orbital parametrization
# ---------------------------------------------------------------------------

def symmetry_mask(ints: AOIntegrals, atom: int, sym: str) -> np.ndarray:
    """AO indices on ``atom`` compatible with sigma / pi_x / pi_y symmetry about the
    bond axis (bond along z).  m = 0 -> sigma, m = +1 -> pi_x, m = -1 -> pi_y."""
    msel = {"sigma": 0, "pi_x": 1, "pi_y": -1}[sym]
    return np.array([i for i, f in enumerate(ints.basis) if ints.atom_of[i] == atom and f.m == msel])


@dataclass
class OrbitalSpec:
    atom: int
    sym: str
    role: str                    # "inactive" or "pair-a" / "pair-b"
    pair: int = -1


class LocalizedVBModel:
    """Maps a flat parameter vector to one-center orbitals and evaluates the PP energy.

    If ``mirror`` is True (homonuclear, bond along z, A at lower z), atom-B orbitals are
    the z -> -z mirror images of atom-A orbitals, halving the parameter count.
    """

    def __init__(self, ints: AOIntegrals, specs: Sequence[OrbitalSpec], mirror: bool = False,
                 method: str = "pp"):
        self.ints = ints
        self.specs = list(specs)
        self.mirror = mirror
        self.method = method
        self.masks = [symmetry_mask(ints, s.atom, s.sym) for s in self.specs]
        self.free = [i for i, s in enumerate(self.specs) if not (mirror and s.atom == 1)]
        self.offsets = np.cumsum([0] + [len(self.masks[i]) for i in self.free])
        if mirror:
            nA = int(np.sum(ints.atom_of == 0))
            self.parity = np.array([(-1) ** (f.l + f.m) for f in ints.basis[:nA]], dtype=float)
            self.partner = {}
            for i, s in enumerate(self.specs):
                if s.atom == 1:
                    j = next(j for j, t in enumerate(self.specs)
                             if t.atom == 0 and t.sym == s.sym and t.role.split("-")[0] == s.role.split("-")[0]
                             and (t.pair == s.pair))
                    self.partner[i] = j

    @property
    def nparam(self) -> int:
        return int(self.offsets[-1])

    def orbitals(self, x: np.ndarray) -> List[np.ndarray]:
        n = self.ints.nao
        orbs: List[Optional[np.ndarray]] = [None] * len(self.specs)
        for k, i in enumerate(self.free):
            v = np.zeros(n)
            v[self.masks[i]] = x[self.offsets[k]:self.offsets[k + 1]]
            orbs[i] = v
        if self.mirror:
            nA = int(np.sum(self.ints.atom_of == 0))
            for i, j in self.partner.items():
                v = np.zeros(n)
                v[nA:] = self.parity * orbs[j][:nA]
                orbs[i] = v
        return orbs

    def split(self, orbs):
        inactive = np.array([o for o, s in zip(orbs, self.specs) if s.role == "inactive"]).T
        npair = 1 + max([s.pair for s in self.specs] + [-1])
        pairs = []
        for k in range(npair):
            a = next(o for o, s in zip(orbs, self.specs) if s.role == "pair-a" and s.pair == k)
            b = next(o for o, s in zip(orbs, self.specs) if s.role == "pair-b" and s.pair == k)
            pairs.append((a, b))
        if inactive.size == 0:
            inactive = np.zeros((self.ints.nao, 0))
        return inactive, pairs

    def energy(self, x: np.ndarray) -> float:
        inactive, pairs = self.split(self.orbitals(x))
        if self.method == "pp":
            return pp_energy(inactive, pairs, self.ints)
        active = [a for a, _ in pairs] + [b for _, b in pairs]
        if self.method == "covalent":
            return generalized_ci_energy(covalent_determinants(inactive, active), self.ints)[0]
        if self.method == "cas":
            return cas_energy(inactive, active, self.ints)
        raise ValueError(self.method)

    def pack(self, orbs) -> np.ndarray:
        return np.concatenate([orbs[i][self.masks[i]] for i in self.free])

    def energy_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        """Analytic gradient (method 'cas' only)."""
        if self.method != "cas":
            raise NotImplementedError("analytic gradient implemented for method='cas'")
        orbs = self.orbitals(x)
        inactive_idx = [i for i, s in enumerate(self.specs) if s.role == "inactive"]
        npair = 1 + max([s.pair for s in self.specs] + [-1])
        a_idx = [next(i for i, s in enumerate(self.specs) if s.role == "pair-a" and s.pair == k) for k in range(npair)]
        b_idx = [next(i for i, s in enumerate(self.specs) if s.role == "pair-b" and s.pair == k) for k in range(npair)]
        act_idx = a_idx + b_idx
        Xi = np.array([orbs[i] for i in inactive_idx]).T if inactive_idx else np.zeros((self.ints.nao, 0))
        Xa = np.array([orbs[i] for i in act_idx]).T
        e, Gi, Ga = cas_energy_and_gradient(Xi, Xa, self.ints)
        gorb = {}
        for c, i in enumerate(inactive_idx):
            gorb[i] = Gi[:, c]
        for c, i in enumerate(act_idx):
            gorb[i] = Ga[:, c]
        if self.mirror:
            nA = int(np.sum(self.ints.atom_of == 0))
            for i, j in self.partner.items():
                g = np.zeros(self.ints.nao)
                g[:nA] = self.parity * gorb[i][nA:]
                gorb[j] = gorb[j] + g
        grad = np.concatenate([gorb[i][self.masks[i]] for i in self.free])
        return e, grad


# ---------------------------------------------------------------------------
# Masked (per-orbital AO-domain) models and a gauge-invariant locality measure
# ---------------------------------------------------------------------------

def build_subset_gauge_pairs(
    roles: Sequence[str],
    masks: Sequence[np.ndarray],
    B_list: Sequence[np.ndarray],
    P_list: Sequence[np.ndarray],
    S_metric: np.ndarray,
    u_init_parts: Sequence[np.ndarray],
    *,
    orthogonalize_init: bool = True,
) -> Tuple[List[np.ndarray], List[int], List[Tuple[int, int, np.ndarray]], List[np.ndarray]]:
    """Build exact span-preserving subset-gauge pairs and Gram-Schmidt clean initial vectors."""
    n_orb = len(roles)
    nao = int(S_metric.shape[0])
    F_list: List[np.ndarray] = []
    mask_sets: List[set] = []
    for m, Bk in zip(masks, B_list):
        m_arr = np.asarray(m, dtype=int)
        Fk = np.zeros((nao, Bk.shape[1]), dtype=float)
        Fk[m_arr, :] = Bk
        F_list.append(Fk)
        mask_sets.append(set(int(i) for i in m_arr))

    gs_order = sorted(
        range(n_orb),
        key=lambda k_o: (0 if roles[k_o] == "inactive" else 1, len(mask_sets[k_o]), k_o),
    )
    u_out = [np.array(u_k, dtype=float, copy=True) for u_k in u_init_parts]
    gauge_pairs: List[Tuple[int, int, np.ndarray]] = []
    if orthogonalize_init and n_orb > 1:
        v_gs = [F_list[k_o] @ u_out[k_o] for k_o in range(n_orb)]
        for pos, b_idx in enumerate(gs_order):
            rb = roles[b_idx]
            preds: List[int] = []
            for a_idx in gs_order[:pos]:
                ra = roles[a_idx]
                if mask_sets[a_idx] <= mask_sets[b_idx] and (
                    ra == rb or (ra == "inactive" and rb == "active")
                ):
                    preds.append(a_idx)
                    gauge_pairs.append((a_idx, b_idx, F_list[a_idx].T @ (S_metric @ F_list[b_idx])))
            if preds:
                Vp = np.column_stack([v_gs[a_idx] for a_idx in preds])
                Gp = 0.5 * (Vp.T @ S_metric @ Vp + (Vp.T @ S_metric @ Vp).T)
                vb = v_gs[b_idx] - Vp @ (
                    np.linalg.pinv(Gp, rcond=1e-10) @ (Vp.T @ S_metric @ v_gs[b_idx])
                )
                ub = P_list[b_idx].T @ vb[np.asarray(masks[b_idx], dtype=int)]
                nrm_b = float(np.linalg.norm(ub))
                if nrm_b > 1e-6:
                    u_out[b_idx] = ub / nrm_b
                    v_gs[b_idx] = F_list[b_idx] @ u_out[b_idx]
    return F_list, gs_order, gauge_pairs, u_out


def eval_orbital_gauge_and_hinge_penalty(
    u: np.ndarray,
    u_off: np.ndarray,
    B_list: Sequence[np.ndarray],
    F_list: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    S_metric: np.ndarray,
    gauge_pairs: Sequence[Tuple[int, int, np.ndarray]],
    *,
    c_pen: float,
    c_hinge: float = 1.0e-4,
    w_floor: float = 0.05,
    use_gauge_and_hinge: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate unit-norm, subset-gauge orthogonality, and C^2 log Gram-eigenvalue barrier penalties."""
    n_orb = len(B_list)
    nao = int(S_metric.shape[0])
    pen_e = 0.0
    pen_g = np.zeros_like(u)
    u_parts: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    for k_i in range(n_orb):
        u0_k, u1_k = int(u_off[k_i]), int(u_off[k_i + 1])
        uk = u[u0_k:u1_k]
        u_parts.append(uk)
        diff = float(np.dot(uk, uk)) - 1.0
        pen_e += c_pen * diff * diff
        pen_g[u0_k:u1_k] += (4.0 * c_pen * diff) * uk
        if use_gauge_and_hinge:
            cols_all.append(F_list[k_i] @ uk)

    if use_gauge_and_hinge:
        for a_idx, b_idx, Mab in gauge_pairs:
            ua, ub = u_parts[a_idx], u_parts[b_idx]
            v_ab = Mab @ ub
            ov = float(np.dot(ua, v_ab))
            pen_e += 2.0 * c_pen * (ov * ov)
            pen_g[int(u_off[a_idx]):int(u_off[a_idx + 1])] += (4.0 * c_pen * ov) * v_ab
            pen_g[int(u_off[b_idx]):int(u_off[b_idx + 1])] += (4.0 * c_pen * ov) * (Mab.T @ ua)

        if n_orb > 1:
            X_all = np.column_stack(cols_all) if cols_all else np.zeros((nao, 0), dtype=float)
            SX = S_metric @ X_all
            G_all = 0.5 * (X_all.T @ SX + (X_all.T @ SX).T)
            wg, vg = np.linalg.eigh(G_all)
            if wg.size > 0 and wg[0] <= 1e-11:
                x = np.concatenate([B_list[k_i] @ u_parts[k_i] for k_i in range(n_orb)])
                return 1.0e8, np.zeros_like(u), x
            low = wg < w_floor
            if np.any(low):
                t = wg[low] / w_floor
                phi = -np.log(t) + (t - 1.0) - 0.5 * ((t - 1.0) ** 2)
                pen_e += c_hinge * float(np.sum(phi))
                dpen_dw = (-c_hinge / w_floor) * (((1.0 - t) ** 2) / t)
                V_low = vg[:, low]
                M_h = (V_low * dpen_dw[None, :]) @ V_low.T
                G_Xall = 2.0 * (SX @ M_h)
                for k_i in range(n_orb):
                    u0_k, u1_k = int(u_off[k_i]), int(u_off[k_i + 1])
                    pen_g[u0_k:u1_k] += B_list[k_i].T @ G_Xall[masks[k_i], k_i]

    x = np.concatenate([B_list[k_i] @ u_parts[k_i] for k_i in range(n_orb)]) if n_orb else np.zeros(0, dtype=float)
    return float(pen_e), pen_g, x


def normalize_u_blocks(u: np.ndarray, u_off: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Unit-normalize each per-orbital reduced coordinate block in ``u``."""
    parts: List[np.ndarray] = []
    for k_i in range(len(u_off) - 1):
        u0_k, u1_k = int(u_off[k_i]), int(u_off[k_i + 1])
        uk = np.array(u[u0_k:u1_k], dtype=float, copy=True)
        nrm = float(np.linalg.norm(uk))
        if nrm > 1e-12:
            uk = uk / nrm
        parts.append(uk)
    u_cat = np.concatenate(parts) if parts else np.zeros(0, dtype=float)
    return u_cat, parts


def bfgs_with_reset_continuation(
    fg_fn,
    u0: np.ndarray,
    u_off: np.ndarray,
    *,
    maxiter: int,
    gtol: float,
    stat_tol: Optional[float] = None,
):
    """Run BFGS with one fresh-Hessian continuation on early status=2 line-search stall."""
    from scipy.optimize import minimize

    res = minimize(
        fg_fn,
        u0,
        jac=True,
        method="BFGS",
        options={"maxiter": int(maxiter), "gtol": float(gtol)},
    )
    nit_tot = int(getattr(res, "nit", 0))
    if not getattr(res, "success", False) and nit_tot < int(maxiter):
        u_restart = np.array(res.x, dtype=float, copy=True)
        rem_iter = max(50, int(maxiter) - nit_tot)
        res2 = minimize(
            fg_fn,
            u_restart,
            jac=True,
            method="BFGS",
            options={"maxiter": rem_iter, "gtol": float(gtol)},
        )
        nit_tot += int(getattr(res2, "nit", 0))
        if float(getattr(res2, "fun", res.fun)) <= float(res.fun) + 1e-10:
            res = res2
    res.nit = int(nit_tot)
    tol_eff = max(5e-4, float(gtol) * 50.0) if stat_tol is None else float(stat_tol)
    if not getattr(res, "success", False) and np.asarray(res.x).size > 0:
        _, gu_raw = fg_fn(np.asarray(res.x, dtype=float))
        if gu_raw.size > 0 and float(np.max(np.abs(gu_raw))) < tol_eff:
            res.success = True
    u_norm, parts = normalize_u_blocks(res.x, u_off)
    if not getattr(res, "success", False) and u_norm.size > 0:
        _, gu_chk = fg_fn(u_norm)
        if gu_chk.size > 0 and float(np.max(np.abs(gu_chk))) < tol_eff:
            res.success = True
    return res, parts


@dataclass
class HorizontalTangentSpace:
    """Metric-weighted intra-domain horizontal tangent space for :class:`MaskedVB`.

    For each orbital ``p`` with declared AO mask ``M_p`` and ``S``-orthonormal
    domain basis ``F_p`` (``F_p.T @ S @ F_p = I``), decomposes ``S(M_p)`` into
    the local redundant gauge subspace ``R_p`` (basis ``Q_R_list[p]``) and its
    ``S``-orthogonal horizontal complement ``T_p`` (basis ``Q_T_list[p]``).
    """

    u_parts: List[np.ndarray]
    Q_R_list: List[np.ndarray]
    Q_T_list: List[np.ndarray]
    dims_R: List[int]
    dims_T: List[int]
    total_dim: int
    C_i: np.ndarray
    C_a: np.ndarray
    xi_off: np.ndarray


def _riemannian_proj_T(
    v_flat: np.ndarray,
    Q_T_list: Sequence[np.ndarray],
    u_off: np.ndarray,
) -> np.ndarray:
    """Block-diagonal orthogonal projection of ambient ``F_p`` vector onto ``T(u)``."""
    out = np.zeros_like(v_flat)
    for p, Q_T in enumerate(Q_T_list):
        if Q_T.shape[1] > 0:
            s0, s1 = int(u_off[p]), int(u_off[p + 1])
            vp = v_flat[s0:s1]
            out[s0:s1] = Q_T @ (Q_T.T @ vp)
    return out


def _riemannian_retract_and_transport(
    u_parts: Sequence[np.ndarray],
    step_flat: np.ndarray,
    u_off: np.ndarray,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Exact per-orbital spherical geodesic retraction and sphere-transported step vector."""
    u_new_parts: List[np.ndarray] = []
    s_trans_parts: List[np.ndarray] = []
    for p, up in enumerate(u_parts):
        s0, s1 = int(u_off[p]), int(u_off[p + 1])
        dp = step_flat[s0:s1]
        # Ensure tangency to unit sphere up
        dp = dp - float(np.dot(up, dp)) * up
        theta = float(np.linalg.norm(dp))
        if theta > 1.0e-15:
            d_hat = dp / theta
            ct = math.cos(theta)
            st = math.sin(theta)
            u_new = ct * up + st * d_hat
            nrm = float(np.linalg.norm(u_new))
            if nrm > 1.0e-15:
                u_new = u_new / nrm
            s_tr = theta * (-st * up + ct * d_hat)
        else:
            u_new = up.copy()
            s_tr = np.zeros_like(up)
        u_new_parts.append(u_new)
        s_trans_parts.append(s_tr)
    return u_new_parts, (np.concatenate(s_trans_parts) if s_trans_parts else np.zeros(0, dtype=float))


def _lanczos_negative_curvature_dir(
    u_parts: Sequence[np.ndarray],
    g_k: np.ndarray,
    Q_T_k: Sequence[np.ndarray],
    u_off: np.ndarray,
    eval_fn,
    *,
    n_steps: int = 6,
    eps: float = 1.0e-5,
    neg_tol: float = -1.0e-4,
) -> Tuple[Optional[np.ndarray], int]:
    """On-demand finite-difference Hessian-vector Lanczos probe in ``T(u_k)`` (Decision A2).

    Returns ``(v_neg_or_None, n_extra_evals)``.
    """
    n_evals = 0
    total_dim = sum(Q_T.shape[1] for Q_T in Q_T_k)
    if total_dim == 0:
        return None, 0
    n_lanc = min(int(n_steps), int(total_dim))

    # Deterministic initial unit vector in T(u_k)
    v0 = g_k.copy()
    nrm0 = float(np.linalg.norm(v0))
    if nrm0 < 1.0e-12:
        # Fallback deterministic vector projected onto T(u_k)
        raw = np.cos(np.arange(1, g_k.size + 1, dtype=float))
        v0 = _riemannian_proj_T(raw, Q_T_k, u_off)
        nrm0 = float(np.linalg.norm(v0))
        if nrm0 < 1.0e-12:
            return None, 0
    v0 = v0 / nrm0

    V = np.zeros((g_k.size, n_lanc), dtype=float)
    alphas = np.zeros(n_lanc, dtype=float)
    betas = np.zeros(max(0, n_lanc - 1), dtype=float)
    v_prev = np.zeros_like(v0)
    v_curr = v0
    m_built = 0

    for j in range(n_lanc):
        V[:, j] = v_curr
        m_built = j + 1
        up_p, _ = _riemannian_retract_and_transport(u_parts, eps * v_curr, u_off)
        up_m, _ = _riemannian_retract_and_transport(u_parts, -eps * v_curr, u_off)
        ep, gp_parts, _ = eval_fn(up_p)
        em, gm_parts, _ = eval_fn(up_m)
        n_evals += 2
        if ep >= 1.0e7 or em >= 1.0e7:
            break
        gp = np.concatenate(gp_parts) if gp_parts else np.zeros(0, dtype=float)
        gm = np.concatenate(gm_parts) if gm_parts else np.zeros(0, dtype=float)
        hv = _riemannian_proj_T((gp - gm) / (2.0 * eps), Q_T_k, u_off)

        a_j = float(np.dot(v_curr, hv))
        alphas[j] = a_j
        w = hv - a_j * v_curr - (betas[j - 1] * v_prev if j > 0 else 0.0)
        # Reorthogonalize against prior Lanczos basis vectors
        for i_r in range(m_built):
            w = w - float(np.dot(V[:, i_r], w)) * V[:, i_r]
        w = _riemannian_proj_T(w, Q_T_k, u_off)
        b_j = float(np.linalg.norm(w))
        if j + 1 < n_lanc:
            if b_j < 1.0e-10:
                break
            betas[j] = b_j
            v_prev = v_curr
            v_curr = w / b_j

    if m_built == 0:
        return None, n_evals
    T_mat = np.diag(alphas[:m_built])
    if m_built > 1:
        off_d = betas[: m_built - 1]
        T_mat = T_mat + np.diag(off_d, 1) + np.diag(off_d, -1)
    evals, evecs = np.linalg.eigh(T_mat)
    if float(evals[0]) < neg_tol:
        v_neg = V[:, :m_built] @ evecs[:, 0]
        v_neg = _riemannian_proj_T(v_neg, Q_T_k, u_off)
        nrm_neg = float(np.linalg.norm(v_neg))
        if nrm_neg > 1.0e-12:
            return v_neg / nrm_neg, n_evals
    return None, n_evals


def riemannian_lbfgs_optimize(
    u0_parts: Sequence[np.ndarray],
    eval_fn,
    *,
    maxiter: int = 200,
    gtol: float = 1.0e-6,
    m_history: int = 50,
    theta_max: float = 0.6,
    enable_lanczos: bool = True,
    precond_apply=None,
    post_retract_fn=None,
):
    """Riemannian / projected L-BFGS optimizer on the horizontal tangent bundle ``T(u)``
    (Masked Orbital Optimization Plan, Decision A2).

    Parameters
    ----------
    u0_parts:
        Initial per-orbital unit-norm vectors in the ``S``-orthonormal domain bases ``F_p``.
    eval_fn:
        Callable ``u_parts -> (energy, g_u_proj_parts, Q_T_list)`` returning the exact
        unpenalized energy, projected horizontal gradient parts in ``F_p`` coordinates, and
        orthonormal horizontal tangent bases ``Q_T_list``.
    maxiter:
        Maximum number of macro-iterations (1:1 with ``ControlConfig.max_cycles``).
    gtol:
        Infinity-norm stationarity threshold on ``g_u_proj``.
    precond_apply:
        Optional symmetric positive-definite preconditioner callable ``v_flat -> H0_inv @ v_flat``
        (e.g., generalized-Fock diagonal inverse in ``F_p`` eigenbasis).
    """
    from scipy.optimize import OptimizeResult

    u_parts = [np.array(u, dtype=float, copy=True) for u in u0_parts]
    for p, up in enumerate(u_parts):
        nrm = float(np.linalg.norm(up))
        if nrm > 1.0e-15:
            u_parts[p] = up / nrm
    u_off = np.cumsum([0] + [u.size for u in u_parts])

    def _apply_h0(v_flat: np.ndarray, Q_T_list: Sequence[np.ndarray]) -> np.ndarray:
        if precond_apply is None:
            return v_flat
        return _riemannian_proj_T(precond_apply(v_flat), Q_T_list, u_off)

    n_evals = 0
    e_k, g_parts_k, Q_T_k = eval_fn(u_parts)
    n_evals += 1
    e_seed = float(e_k)
    g_k = np.concatenate(g_parts_k) if g_parts_k else np.zeros(0, dtype=float)
    grad_inf = float(np.max(np.abs(g_k))) if g_k.size > 0 else 0.0
    total_horiz_dim = sum(Q_T.shape[1] for Q_T in Q_T_k)

    if total_horiz_dim == 0 or grad_inf <= gtol:
        res = OptimizeResult(
            x=np.concatenate(u_parts) if u_parts else np.zeros(0, dtype=float),
            fun=float(e_k),
            seed_energy=float(e_seed),
            jac=g_k,
            grad_norm_proj=float(grad_inf),
            success=True,
            stop_reason="converged",
            nit=0,
            nfev=n_evals,
            message="Converged at initial point.",
        )
        return res, u_parts

    if maxiter <= 0:
        res = OptimizeResult(
            x=np.concatenate(u_parts) if u_parts else np.zeros(0, dtype=float),
            fun=float(e_k),
            seed_energy=float(e_seed),
            jac=g_k,
            grad_norm_proj=float(grad_inf),
            success=bool(grad_inf <= gtol),
            stop_reason="converged" if grad_inf <= gtol else "max_cycles_reached",
            nit=0,
            nfev=n_evals,
            message="Zero-iteration evaluation.",
        )
        return res, u_parts

    if post_retract_fn is not None:
        u_parts_orth = post_retract_fn(u_parts)
        e_o, g_parts_o, Q_T_o = eval_fn(u_parts_orth)
        n_evals += 1
        if abs(e_o - e_k) < max(1.0e-10, 1.0e-12 * abs(e_k)):
            u_parts = u_parts_orth
            e_k = e_o
            g_parts_k = g_parts_o
            Q_T_k = Q_T_o
            g_k = np.concatenate(g_parts_k) if g_parts_k else np.zeros(0, dtype=float)
            grad_inf = float(np.max(np.abs(g_k))) if g_k.size > 0 else 0.0
            if grad_inf <= gtol:
                res = OptimizeResult(
                    x=np.concatenate(u_parts) if u_parts else np.zeros(0, dtype=float),
                    fun=float(e_k),
                    seed_energy=float(e_seed),
                    jac=g_k,
                    grad_norm_proj=float(grad_inf),
                    success=True,
                    stop_reason="converged",
                    nit=0,
                    nfev=n_evals,
                    message="Converged at initial point.",
                )
                return res, u_parts

    history: List[Tuple[np.ndarray, np.ndarray, float]] = []
    nit = 0
    stall_count = 0
    lanczos_used = 0
    max_lanczos = 3

    for it in range(int(maxiter)):
        # 1. Compute L-BFGS search direction in T(u_k)
        q = g_k.copy()
        a_list: List[float] = []
        for s_j, y_j, rho_j in reversed(history):
            a_j = rho_j * float(np.dot(s_j, q))
            a_list.append(a_j)
            q = q - a_j * y_j
        if history:
            s_last, y_last, _ = history[-1]
            sy = float(np.dot(s_last, y_last))
            h0_y = _apply_h0(y_last, Q_T_k)
            y_h0_y = float(np.dot(y_last, h0_y))
            gamma = float(np.clip(sy / max(y_h0_y, 1.0e-30), 1.0e-4, 1.0e4))
            r = gamma * _apply_h0(q, Q_T_k)
        else:
            r0 = _apply_h0(q, Q_T_k)
            if precond_apply is None:
                g_nrm = float(np.linalg.norm(g_k))
                r = min(1.0, 0.25 / max(g_nrm, 1.0e-12)) * r0
            else:
                r = r0
        for (s_j, y_j, rho_j), a_j in zip(history, reversed(a_list)):
            b_j = rho_j * float(np.dot(y_j, r))
            r = r + s_j * (a_j - b_j)
        p_k = _riemannian_proj_T(-r, Q_T_k, u_off)

        d0 = float(np.dot(g_k, p_k))
        if d0 >= -1.0e-14 * float(np.linalg.norm(g_k)) * max(float(np.linalg.norm(p_k)), 1.0e-30):
            history.clear()
            r0 = _apply_h0(g_k, Q_T_k)
            if precond_apply is None:
                g_nrm = float(np.linalg.norm(g_k))
                p_k = -min(1.0, 0.25 / max(g_nrm, 1.0e-12)) * r0
            else:
                p_k = -r0
            d0 = float(np.dot(g_k, p_k))

        # 2. Cap maximum per-orbital rotation angle per step
        max_orb_step = 0.0
        for p in range(len(u_parts)):
            s0, s1 = int(u_off[p]), int(u_off[p + 1])
            max_orb_step = max(max_orb_step, float(np.linalg.norm(p_k[s0:s1])))
        alpha_init = min(1.0, theta_max / max_orb_step) if max_orb_step > theta_max else 1.0

        # 3. Safeguarded Armijo backtracking line search along spherical retraction
        accepted = False
        for attempt in range(2):
            alpha = alpha_init
            e_try = e_k
            g_try = g_k
            Q_T_try = Q_T_k
            u_try_parts = u_parts
            s_tr_raw = np.zeros_like(g_k)

            g_l2_k = float(np.linalg.norm(g_k))
            ulp_floor = max(1.0e-12, 2.0e-14 * abs(e_k))
            for ls in range(14):
                u_cand_parts, s_tr_cand = _riemannian_retract_and_transport(u_parts, alpha * p_k, u_off)
                if post_retract_fn is not None:
                    u_cand_parts = post_retract_fn(u_cand_parts)
                e_cand, g_cand_parts, Q_T_cand = eval_fn(u_cand_parts)
                n_evals += 1
                if e_cand < 1.0e7 and np.isfinite(e_cand):
                    g_cand = np.concatenate(g_cand_parts) if g_cand_parts else np.zeros(0, dtype=float)
                    grad_inf_cand = float(np.max(np.abs(g_cand))) if g_cand.size > 0 else 0.0
                    g_l2_cand = float(np.linalg.norm(g_cand))
                    armijo_rhs = e_k + 1.0e-4 * alpha * d0
                    at_ulp_floor = abs(1.0e-4 * alpha * d0) <= ulp_floor
                    if e_cand <= armijo_rhs or (
                        at_ulp_floor
                        and e_cand <= e_k + ulp_floor
                        and (grad_inf_cand < 0.995 * grad_inf or g_l2_cand < 0.995 * g_l2_k)
                    ):
                        e_try = e_cand
                        g_try = g_cand
                        Q_T_try = Q_T_cand
                        u_try_parts = u_cand_parts
                        s_tr_raw = s_tr_cand
                        accepted = True
                        break
                    # Safeguarded quadratic interpolation for next alpha
                    denom = 2.0 * (e_cand - e_k - alpha * d0)
                    if denom > 1.0e-20:
                        alpha_q = -(d0 * alpha * alpha) / denom
                        alpha = float(np.clip(alpha_q, 0.1 * alpha, 0.5 * alpha))
                    else:
                        alpha *= 0.5
                else:
                    alpha *= 0.5
                if alpha < 1.0e-11:
                    break

            if accepted:
                break
            # If L-BFGS direction failed line search, reset history and retry steepest descent once
            if attempt == 0 and history:
                history.clear()
                g_nrm = float(np.linalg.norm(g_k))
                p_k = -min(1.0, 0.25 / max(g_nrm, 1.0e-12)) * g_k
                d0 = float(np.dot(g_k, p_k))
                max_orb_step = max(
                    (float(np.linalg.norm(p_k[int(u_off[p]):int(u_off[p + 1])])) for p in range(len(u_parts))),
                    default=0.0,
                )
                alpha_init = min(1.0, theta_max / max_orb_step) if max_orb_step > theta_max else 1.0
            else:
                break

        if not accepted:
            # Try on-demand Lanczos negative-curvature escape if enabled
            if enable_lanczos and lanczos_used < max_lanczos:
                v_neg, n_l_evals = _lanczos_negative_curvature_dir(
                    u_parts, g_k, Q_T_k, u_off, eval_fn
                )
                n_evals += n_l_evals
                lanczos_used += 1
                if v_neg is not None:
                    best_esc = None
                    for sign in (1.0, -1.0):
                        for step_sz in (0.15, 0.05, 0.01):
                            u_esc, _ = _riemannian_retract_and_transport(
                                u_parts, (sign * step_sz) * v_neg, u_off
                            )
                            if post_retract_fn is not None:
                                u_esc = post_retract_fn(u_esc)
                            e_esc, g_esc_parts, Q_T_esc = eval_fn(u_esc)
                            n_evals += 1
                            if e_esc < e_k - 1.0e-12:
                                if best_esc is None or e_esc < best_esc[0]:
                                    best_esc = (e_esc, g_esc_parts, Q_T_esc, u_esc)
                                break
                    if best_esc is not None:
                        e_k, g_esc_parts, Q_T_k, u_parts = best_esc
                        g_k = np.concatenate(g_esc_parts) if g_esc_parts else np.zeros(0, dtype=float)
                        grad_inf = float(np.max(np.abs(g_k))) if g_k.size > 0 else 0.0
                        history.clear()
                        nit += 1
                        stall_count = 0
                        if grad_inf <= gtol:
                            break
                        continue
            break

        # 4. Accept step, transport L-BFGS history into T(u_{k+1}), and append (s_k, y_k)
        de = abs(e_k - e_try)
        s_k = _riemannian_proj_T(s_tr_raw, Q_T_try, u_off)
        g_k_tr = _riemannian_proj_T(g_k, Q_T_try, u_off)
        y_k = g_try - g_k_tr

        new_history: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for s_j, y_j, _ in history:
            s_jt = _riemannian_proj_T(s_j, Q_T_try, u_off)
            y_jt = _riemannian_proj_T(y_j, Q_T_try, u_off)
            sy_j = float(np.dot(s_jt, y_jt))
            if sy_j > 1.0e-14 * float(np.linalg.norm(s_jt)) * float(np.linalg.norm(y_jt)):
                new_history.append((s_jt, y_jt, 1.0 / sy_j))
        sy_k = float(np.dot(s_k, y_k))
        if sy_k > 1.0e-14 * float(np.linalg.norm(s_k)) * float(np.linalg.norm(y_k)):
            new_history.append((s_k, y_k, 1.0 / sy_k))
        if len(new_history) > int(m_history):
            new_history = new_history[-int(m_history):]
        history = new_history

        u_parts = u_try_parts
        e_k = e_try
        g_k = g_try
        Q_T_k = Q_T_try
        grad_inf = float(np.max(np.abs(g_k))) if g_k.size > 0 else 0.0
        nit += 1

        if grad_inf <= gtol:
            break

        if de < 1.0e-12 * max(1.0, abs(e_k)):
            stall_count += 1
        else:
            stall_count = 0

        if stall_count >= 4 and enable_lanczos and lanczos_used < max_lanczos:
            v_neg, n_l_evals = _lanczos_negative_curvature_dir(
                u_parts, g_k, Q_T_k, u_off, eval_fn
            )
            n_evals += n_l_evals
            lanczos_used += 1
            stall_count = 0
            if v_neg is not None:
                best_esc = None
                for sign in (1.0, -1.0):
                    for step_sz in (0.15, 0.05, 0.01):
                        u_esc, _ = _riemannian_retract_and_transport(
                            u_parts, (sign * step_sz) * v_neg, u_off
                        )
                        if post_retract_fn is not None:
                            u_esc = post_retract_fn(u_esc)
                        e_esc, g_esc_parts, Q_T_esc = eval_fn(u_esc)
                        n_evals += 1
                        if e_esc < e_k - 1.0e-12:
                            if best_esc is None or e_esc < best_esc[0]:
                                best_esc = (e_esc, g_esc_parts, Q_T_esc, u_esc)
                            break
                if best_esc is not None:
                    e_k, g_esc_parts, Q_T_k, u_parts = best_esc
                    g_k = np.concatenate(g_esc_parts) if g_esc_parts else np.zeros(0, dtype=float)
                    grad_inf = float(np.max(np.abs(g_k))) if g_k.size > 0 else 0.0
                    history.clear()
                    if grad_inf <= gtol:
                        break

    converged = bool(grad_inf <= gtol)
    res = OptimizeResult(
        x=np.concatenate(u_parts) if u_parts else np.zeros(0, dtype=float),
        fun=float(e_k),
        seed_energy=float(e_seed),
        jac=g_k,
        grad_norm_proj=float(grad_inf),
        success=converged,
        stop_reason="converged" if converged else "max_cycles_reached",
        nit=int(nit),
        nfev=int(n_evals),
        message=(
            f"Riemannian L-BFGS converged in {nit} iterations (||g_proj||_inf={grad_inf:.3e})."
            if converged
            else f"Riemannian L-BFGS stopped at {nit} iterations (||g_proj||_inf={grad_inf:.3e} > {gtol:.3e})."
        ),
    )
    return res, u_parts


class MaskedVB:
    """CI over the span of the active orbitals, with doubly occupied inactive orbitals;
    every orbital has an explicit AO domain (``masks[k]``): strictly one-center (its own
    atom's STOs), bond-local (own atom + bonded neighbours), or unrestricted.  Works with
    :class:`AOIntegrals` and :class:`phatpsy.multicenter_integrals.MolecularAOIntegrals`.
    """

    def __init__(
        self,
        ints,
        roles: Sequence[str],
        masks: Sequence[np.ndarray],
        nelec_act: Tuple[int, int],
        wavefunction: str = "cas",
        ci_solver_config: Optional[Dict[str, Any]] = None,
    ):
        wf = str(wavefunction).strip().lower()
        if wf != "cas":
            raise NotImplementedError(
                f"MaskedVB supports wavefunction='cas' only (Decision B1); got {wavefunction!r}. "
                f"'pp', 'covalent', and 'hl' are supported only on the 1c diatomic LocalizedVBModel path."
            )
        self.ints, self.roles, self.nelec_act = ints, list(roles), nelec_act
        self.wavefunction = wf
        self.ci_solver_config = ci_solver_config
        self.masks = [np.asarray(m, dtype=int) for m in masks]
        self.off = np.cumsum([0] + [len(m) for m in self.masks])
        self._domain_bases_cache: Optional[
            Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray]
        ] = None

    def orbitals(self, x: np.ndarray) -> List[np.ndarray]:
        out = []
        for k, m in enumerate(self.masks):
            v = np.zeros(self.ints.nao)
            v[m] = x[self.off[k]:self.off[k + 1]]
            out.append(v)
        return out

    def pack(self, orbs) -> np.ndarray:
        return np.concatenate([o[m] for o, m in zip(orbs, self.masks)])

    def spaces(self, orbs):
        n = self.ints.nao
        Xi = np.array([o for o, r in zip(orbs, self.roles) if r == "inactive"]).T if "inactive" in self.roles \
            else np.zeros((n, 0))
        Xa = np.array([o for o, r in zip(orbs, self.roles) if r == "active"]).T if "active" in self.roles \
            else np.zeros((n, 0))
        return Xi, Xa

    def energy(self, x: np.ndarray, *, ci_state: Optional[List[Optional[np.ndarray]]] = None) -> float:
        """Evaluate the exact CAS energy at packed AO mask vector ``x``."""
        e, _ = self.energy_and_grad(x, ci_state=ci_state)
        return float(e)

    def energy_and_grad(self, x: np.ndarray, *, ci_state: Optional[List[Optional[np.ndarray]]] = None) -> Tuple[float, np.ndarray]:
        Xi, Xa = self.spaces(self.orbitals(x))
        e, Gi, Ga = cas_energy_and_gradient(
            Xi, Xa, self.ints, self.nelec_act, ci_state=ci_state, ci_solver_config=self.ci_solver_config
        )
        gi, ga = iter(Gi.T), iter(Ga.T)
        grads = [next(gi) if r == "inactive" else next(ga) for r in self.roles]
        return e, np.concatenate([g[m] for g, m in zip(grads, self.masks)])

    def _metric(self) -> np.ndarray:
        S = getattr(self.ints, "S", None)
        if S is None:
            return np.eye(self.ints.nao, dtype=float)
        S_arr = np.asarray(S, dtype=float)
        return 0.5 * (S_arr + S_arr.T)

    def domain_bases(
        self,
        null_tol: float = 1.0e-10,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray]:
        """Build (and cache) ``S``-orthonormal domain bases ``(B_list, P_list, F_list, u_off)``.

        For each orbital ``p`` with declared AO mask ``M_p``:
          - ``B_p`` (``|M_p| x d_p``) maps domain coordinates ``u_p`` to mask entries ``x_p = B_p @ u_p``;
          - ``P_p`` (``|M_p| x d_p``) satisfies ``P_p.T @ B_p = I`` and ``u_p = P_p.T @ x_p``;
          - ``F_p`` (``nao x d_p``) embeds ``B_p`` on ``M_p`` with exact zeros outside ``M_p`` and
            ``F_p.T @ S @ F_p = I_{d_p}``.
        Modes with eigenvalue ``<= null_tol * max(w_max, 1.0)`` are removed once.
        """
        if self._domain_bases_cache is not None and null_tol == 1.0e-10:
            return self._domain_bases_cache

        S = self._metric()
        nao = int(self.ints.nao)
        B_list: List[np.ndarray] = []
        P_list: List[np.ndarray] = []
        F_list: List[np.ndarray] = []
        for m in self.masks:
            Sm = 0.5 * (S[np.ix_(m, m)] + S[np.ix_(m, m)].T)
            wm, vm = np.linalg.eigh(Sm)
            # Deterministic sign convention for bit-reproducibility
            for col in range(vm.shape[1]):
                idx_max = int(np.argmax(np.abs(vm[:, col])))
                if vm[idx_max, col] < 0.0:
                    vm[:, col] *= -1.0
            w_max = max(float(np.max(wm)), 1.0) if wm.size else 1.0
            keep = wm > (null_tol * w_max)
            if not np.any(keep):
                keep = np.array([int(np.argmax(wm))])
            w_k = np.maximum(wm[keep], 1.0e-14)
            Bk = vm[:, keep] * (w_k ** -0.5)[None, :]
            Pk = vm[:, keep] * (w_k ** 0.5)[None, :]
            Fk = np.zeros((nao, Bk.shape[1]), dtype=float)
            Fk[m, :] = Bk
            B_list.append(Bk)
            P_list.append(Pk)
            F_list.append(Fk)

        u_off = np.cumsum([0] + [b.shape[1] for b in B_list])
        result = (B_list, P_list, F_list, u_off)
        if null_tol == 1.0e-10:
            self._domain_bases_cache = result
        return result

    def pack_u(self, x: np.ndarray, *, normalize: bool = True) -> List[np.ndarray]:
        """Convert packed AO mask vector ``x`` into per-orbital ``S``-orthonormal coordinates ``u_p``."""
        _, P_list, _, _ = self.domain_bases()
        x_arr = np.asarray(x, dtype=float)
        u_parts: List[np.ndarray] = []
        for k, Pk in enumerate(P_list):
            s0, s1 = int(self.off[k]), int(self.off[k + 1])
            uk = Pk.T @ x_arr[s0:s1]
            if normalize:
                nrm = float(np.linalg.norm(uk))
                if nrm > 1.0e-14:
                    uk = uk / nrm
            u_parts.append(uk)
        return u_parts

    def unpack_u(self, u_parts: Sequence[np.ndarray]) -> np.ndarray:
        """Convert per-orbital ``S``-orthonormal coordinates ``u_p`` back into packed AO mask vector ``x``."""
        B_list, _, _, _ = self.domain_bases()
        return np.concatenate([Bk @ np.asarray(uk, dtype=float) for Bk, uk in zip(B_list, u_parts)])

    def horizontal_tangent_space(
        self,
        x: np.ndarray,
        *,
        gauge_tol: float = 1.0e-8,
    ) -> HorizontalTangentSpace:
        """Construct the exact metric-orthogonal horizontal tangent space ``T_p = S(M_p) (-) R_p``.

        For CAS, ``R_k = V_i cap S(M_k)`` (inactive ``k``) and ``R_a = (V_i + V_a) cap S(M_a)``
        (active ``a``), computed via the unit singular values (``sigma > 1 - gauge_tol``) of
        ``A_p = W_p.T @ S @ F_p``.
        """
        S = self._metric()
        _, _, F_list, _ = self.domain_bases()
        u_parts = self.pack_u(x, normalize=True)
        x_norm = self.unpack_u(u_parts)
        Xi, Xa = self.spaces(self.orbitals(x_norm))

        # S-orthonormal bases C_i of V_i and C_a of Proj_{V_i^perp}^S(V_a)
        nao = int(self.ints.nao)
        if Xi.shape[1] > 0:
            C_i = _sym_orth_cols(Xi, S)
        else:
            C_i = np.zeros((nao, 0), dtype=float)

        if Xa.shape[1] > 0:
            if C_i.shape[1] > 0:
                Xa_proj = Xa - C_i @ (C_i.T @ (S @ Xa))
            else:
                Xa_proj = Xa
            C_a = _sym_orth_cols(Xa_proj, S)
        else:
            C_a = np.zeros((nao, 0), dtype=float)

        C_occ = np.hstack([C_i, C_a]) if (C_i.shape[1] + C_a.shape[1]) > 0 else np.zeros((nao, 0), dtype=float)

        Q_R_list: List[np.ndarray] = []
        Q_T_list: List[np.ndarray] = []
        dims_R: List[int] = []
        dims_T: List[int] = []

        for p, (role, Fp) in enumerate(zip(self.roles, F_list)):
            dp = Fp.shape[1]
            Wp = C_i if role == "inactive" else C_occ
            if Wp.shape[1] == 0:
                Q_R = np.zeros((dp, 0), dtype=float)
                Q_T = np.eye(dp, dtype=float)
            else:
                Ap = Wp.T @ (S @ Fp)  # (n_W, d_p)
                _, s_vals, vt = np.linalg.svd(Ap, full_matrices=True)
                # Right singular vectors are rows of vt (shape d_p x d_p)
                n_s = len(s_vals)
                is_gauge = np.zeros(dp, dtype=bool)
                is_gauge[:n_s] = s_vals > (1.0 - gauge_tol)
                Q_R = vt[is_gauge, :].T.copy()
                Q_T = vt[~is_gauge, :].T.copy()
            Q_R_list.append(Q_R)
            Q_T_list.append(Q_T)
            dims_R.append(int(Q_R.shape[1]))
            dims_T.append(int(Q_T.shape[1]))

        xi_off = np.cumsum([0] + dims_T)
        return HorizontalTangentSpace(
            u_parts=u_parts,
            Q_R_list=Q_R_list,
            Q_T_list=Q_T_list,
            dims_R=dims_R,
            dims_T=dims_T,
            total_dim=int(xi_off[-1]),
            C_i=C_i,
            C_a=C_a,
            xi_off=xi_off,
        )

    def retract(
        self,
        x: np.ndarray,
        delta_u_parts: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Exact spherical geodesic retraction in each orbital's ``S``-orthonormal domain basis.

        For each orbital ``p``, maps ``(u_p, du_p)`` with ``||u_p||_2 = 1`` and ``u_p.T @ du_p = 0``
        to ``u_tilde_p = cos(theta) u_p + (sin(theta)/theta) du_p`` (``theta = ||du_p||_2``),
        preserving ``||v_p||_S = 1`` and ``[v_p]_mu = 0`` for all ``mu not in M_p`` identically.
        """
        u_parts = self.pack_u(x, normalize=True)
        u_new_parts: List[np.ndarray] = []
        for up, dup in zip(u_parts, delta_u_parts):
            du = np.asarray(dup, dtype=float)
            # Remove any numerical radial leakage along u_p before geodesic step
            du_tan = du - float(np.dot(up, du)) * up
            theta = float(np.linalg.norm(du_tan))
            if theta > 1.0e-12:
                u_new = math.cos(theta) * up + (math.sin(theta) / theta) * du_tan
            else:
                u_new = up + du_tan
            nrm = float(np.linalg.norm(u_new))
            if nrm > 1.0e-14:
                u_new = u_new / nrm
            u_new_parts.append(u_new)
        return self.unpack_u(u_new_parts)

    def retract_xi(
        self,
        x: np.ndarray,
        xi: np.ndarray,
        tangent: Optional[HorizontalTangentSpace] = None,
    ) -> np.ndarray:
        """Retract along a flat horizontal tangent coordinate vector ``xi`` (length ``tangent.total_dim``)."""
        ts = tangent if tangent is not None else self.horizontal_tangent_space(x)
        xi_arr = np.asarray(xi, dtype=float)
        if xi_arr.shape != (ts.total_dim,):
            raise ValueError(f"Expected xi of shape ({ts.total_dim},), got {xi_arr.shape}")
        du_parts = [
            ts.Q_T_list[p] @ xi_arr[int(ts.xi_off[p]):int(ts.xi_off[p + 1])]
            for p in range(len(self.roles))
        ]
        return self.retract(x, du_parts)

    def projected_energy_and_grad(
        self,
        x: np.ndarray,
        *,
        ci_state: Optional[List[Optional[np.ndarray]]] = None,
        gauge_tol: float = 1.0e-8,
    ) -> Tuple[float, np.ndarray, List[np.ndarray], HorizontalTangentSpace, float]:
        """Evaluate ``E_CAS`` and its metric-weighted horizontal projected orbital gradient.

        Returns ``(energy, g_xi, g_u_proj_parts, tangent, gauge_grad_inf_norm)`` where:
          - ``g_xi`` (length ``tangent.total_dim``): exact gradient in orthonormal ``T_p`` basis;
          - ``g_u_proj_parts[p] = Q_T_p @ g_xi_p``: projected gradient in ``F_p`` coordinates;
          - ``gauge_grad_inf_norm = max_p ||Q_R_p.T @ g_u_p||_inf``: residual along gauge space ``R_p``.
        """
        B_list, _, _, _ = self.domain_bases()
        ts = self.horizontal_tangent_space(x, gauge_tol=gauge_tol)
        # Evaluate at S-normalized x_norm so F_p^T dE/dv_p matches the unit-sphere retraction derivative
        x_norm = self.unpack_u(ts.u_parts)
        e, gx = self.energy_and_grad(x_norm, ci_state=ci_state)

        g_xi_parts: List[np.ndarray] = []
        g_u_proj_parts: List[np.ndarray] = []
        gauge_max = 0.0
        for p, Bp in enumerate(B_list):
            s0, s1 = int(self.off[p]), int(self.off[p + 1])
            gu_p = Bp.T @ gx[s0:s1]
            if ts.Q_R_list[p].shape[1] > 0:
                g_r = ts.Q_R_list[p].T @ gu_p
                gauge_max = max(gauge_max, float(np.max(np.abs(g_r))))
            if ts.Q_T_list[p].shape[1] > 0:
                g_xi_p = ts.Q_T_list[p].T @ gu_p
                g_u_proj_p = ts.Q_T_list[p] @ g_xi_p
            else:
                g_xi_p = np.zeros(0, dtype=float)
                g_u_proj_p = np.zeros_like(gu_p)
            g_xi_parts.append(g_xi_p)
            g_u_proj_parts.append(g_u_proj_p)

        g_xi = np.concatenate(g_xi_parts) if g_xi_parts else np.zeros(0, dtype=float)
        return float(e), g_xi, g_u_proj_parts, ts, float(gauge_max)

    def _build_fock_preconditioner(
        self,
        u0_parts: Sequence[np.ndarray],
        F_list: Sequence[np.ndarray],
    ):
        """Construct an O(N_AO^2) symmetric positive-definite generalized-Fock diagonal
        preconditioner in each ``F_p`` eigenbasis (Decision A2).

        Active whenever the intra-domain Fock eigenvalue spread exceeds 8.0 Ha
        (all-electron deep cores or DZP/TZP high-energy virtuals); compact
        valence-only minimal-basis embedded spaces converge faster with isotropic
        Barzilai-Borwein scaling.
        """
        try:
            S = self._metric()
            x0 = self.unpack_u(u0_parts)
            Xi, Xa = self.spaces(self.orbitals(x0))
            nao = int(self.ints.nao)
            D_tot = np.zeros((nao, nao), dtype=float)
            if Xi.shape[1] > 0:
                Ci = _sym_orth_cols(Xi, S)
                D_tot = D_tot + 2.0 * (Ci @ Ci.T)
            else:
                Ci = np.zeros((nao, 0), dtype=float)
            if Xa.shape[1] > 0:
                Xa_p = Xa - Ci @ (Ci.T @ (S @ Xa)) if Ci.shape[1] > 0 else Xa
                Ca = _sym_orth_cols(Xa_p, S)
                n_act_orb = Ca.shape[1]
                n_act_e = float(self.nelec_act[0] + self.nelec_act[1])
                occ_avg = n_act_e / max(float(n_act_orb), 1.0)
                D_tot = D_tot + occ_avg * (Ca @ Ca.T)
            else:
                occ_avg = 1.0

            if getattr(self.ints, "eri", None) is not None:
                Jm, Km = self.ints.jk_matrices()
                J_mat = (Jm @ D_tot.ravel()).reshape(nao, nao)
                K_mat = (Km @ D_tot.ravel()).reshape(nao, nao)
                F_ao = self.ints.h + J_mat - 0.5 * K_mat
            elif hasattr(self.ints, "jk_from_density"):
                J_mat, K_mat = self.ints.jk_from_density(D_tot)
                F_ao = self.ints.h + J_mat - 0.5 * K_mat
            else:
                # Without 2e J/K, bare 1e h has unscreened eigenvalues that harm conditioning.
                return None
            F_ao = 0.5 * (F_ao + F_ao.T)

            blocks: List[Tuple[np.ndarray, np.ndarray]] = []
            max_spread = 0.0
            u_off = np.cumsum([0] + [u.size for u in u0_parts])
            for p, (up, Fp) in enumerate(zip(u0_parts, F_list)):
                F_p = Fp.T @ F_ao @ Fp
                F_p = 0.5 * (F_p + F_p.T)
                eps_p = float(up @ (F_p @ up))
                evals, evecs = np.linalg.eigh(F_p)
                if evals.size > 0:
                    max_spread = max(max_spread, float(np.max(np.abs(evals - eps_p))))
                scale_occ = 4.0 if self.roles[p] == "inactive" else max(1.0, 2.0 * occ_avg)
                denom = np.maximum(0.25, scale_occ * np.abs(evals - eps_p))
                blocks.append((evecs, 1.0 / denom))
            if max_spread <= 8.0:
                return None

            def _apply(v_flat: np.ndarray) -> np.ndarray:
                out = np.empty_like(v_flat)
                for p, (U_p, inv_d_p) in enumerate(blocks):
                    s0, s1 = int(u_off[p]), int(u_off[p + 1])
                    vp = v_flat[s0:s1]
                    out[s0:s1] = U_p @ (inv_d_p * (U_p.T @ vp))
                return out

            return _apply
        except Exception:
            return None

    def _build_ordered_domain_retractor(self):
        """Build an exact span-preserving, zero-leakage ordered domain Gram-Schmidt
        post-retraction map ``u_parts -> u_orth_parts``.

        For each orbital ``b`` in ``(role_rank, |M_b|, b)`` order (inactive before active,
        smaller masks before larger masks), projects ``v_b = F_b u_b`` ``S``-orthogonally
        against all preceding orbitals ``a`` with ``M_a <= M_b`` and compatible role
        (``role[a] == role[b]`` or ``role[a] == 'inactive'`` and ``role[b] == 'active'``).
        Preserves ``supp(v_b) <= M_b`` identically, preserves ``(V_i, V_i + V_a)``
        identically, agrees with spherical retraction to first order, and prevents
        second-order ``O(alpha^2)`` Gram collapse within shared or nested domains.
        """
        # Exact span-preserving ordered domain retraction (symmetric Loewdin within
        # identical-mask blocks, ordered projection for strict subset masks)
        S = self._metric()
        _, P_list, F_list, _ = self.domain_bases()
        n_orb = len(self.roles)
        mask_tuples = [tuple(int(i) for i in m) for m in self.masks]
        mask_sets = [set(mt) for mt in mask_tuples]

        # Group orbitals by (role_rank, mask_tuple) ordered by (role_rank, |M|, first_idx)
        block_map: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
        for p in range(n_orb):
            key = (0 if self.roles[p] == "inactive" else 1, mask_tuples[p])
            block_map.setdefault(key, []).append(p)
        ordered_blocks = sorted(
            block_map.items(),
            key=lambda kv: (kv[0][0], len(kv[0][1]), kv[1][0]),
        )
        block_preds: List[List[int]] = []
        seen_blocks: List[Tuple[int, set, List[int]]] = []
        for (r_rank, mt), idxs in ordered_blocks:
            mset = set(mt)
            preds: List[int] = []
            for pr_rank, pr_mset, pr_idxs in seen_blocks:
                if pr_mset <= mset and (pr_rank == r_rank or (pr_rank == 0 and r_rank == 1)):
                    preds.extend(pr_idxs)
            block_preds.append(preds)
            seen_blocks.append((r_rank, mset, idxs))

        def _post_retract(u_parts: List[np.ndarray]) -> List[np.ndarray]:
            v_cur = [F_list[p] @ u_parts[p] for p in range(n_orb)]
            u_out = [np.array(u_parts[p], dtype=float, copy=True) for p in range(n_orb)]
            for ((_, _), idxs), preds in zip(ordered_blocks, block_preds):
                V_blk = np.column_stack([v_cur[p] for p in idxs])
                if preds:
                    Vp = np.column_stack([v_cur[a_idx] for a_idx in preds])
                    SVp = S @ Vp
                    Gp = 0.5 * (Vp.T @ SVp + (Vp.T @ SVp).T)
                    if np.max(np.abs(Gp - np.eye(len(preds)))) < 1.0e-10:
                        V_blk = V_blk - Vp @ (SVp.T @ V_blk)
                    else:
                        V_blk = V_blk - Vp @ np.linalg.lstsq(Gp, SVp.T @ V_blk, rcond=1.0e-12)[0]
                # Symmetric Loewdin orthonormalization within the identical-mask block
                G_blk = 0.5 * (V_blk.T @ S @ V_blk + (V_blk.T @ S @ V_blk).T)
                wb, vb = np.linalg.eigh(G_blk)
                if wb[0] > 1.0e-10:
                    V_orth = V_blk @ ((vb * (wb ** -0.5)[None, :]) @ vb.T)
                    for col_i, p in enumerate(idxs):
                        ub = P_list[p].T @ V_orth[self.masks[p], col_i]
                        nrm = float(np.linalg.norm(ub))
                        if nrm > 1.0e-10:
                            ub = ub / nrm
                            u_out[p] = ub
                            v_cur[p] = F_list[p] @ ub
            return u_out

        return _post_retract

    def optimize(
        self,
        x0: np.ndarray,
        maxiter: int = 200,
        gtol: float = 1e-6,
        *,
        m_history: int = 50,
        enable_lanczos: bool = True,
        ci_state: Optional[List[Optional[np.ndarray]]] = None,
    ):
        """Optimize intra-domain orbitals via Riemannian / projected L-BFGS on ``T(u)``
        (Masked Orbital Optimization Plan, Decision A2).

        Uses exact horizontal tangent-space projection (zero penalty terms, zero Gram
        barriers), exact span-preserving ordered domain retraction, and honest convergence
        reporting (``res.success == (res.grad_norm_proj <= gtol)``).
        """
        B_list, _, F_list, _ = self.domain_bases()
        u0_parts = self.pack_u(x0, normalize=True)
        ci_state = ci_state if ci_state is not None else [None]

        # Exact span-preserving ordered domain retraction prevents O(alpha^2) Gram collapse
        # (applied inside riemannian_lbfgs_optimize only when total_horiz_dim > 0).
        post_retract_fn = self._build_ordered_domain_retractor()

        # Build O(N_AO^2) generalized-Fock diagonal preconditioner in each F_p eigenbasis
        # (Decision A2: eliminates core-vs-valence Hessian conditioning spread).
        precond_apply = self._build_fock_preconditioner(u0_parts, F_list)
        _prog_log = os.environ.get("PHATPSY_PROGRESS_LOG") == "1"
        _eval_cnt = [0]
        _t_last = [time.perf_counter()]

        def _eval_u(u_parts: List[np.ndarray]):
            x_cur = self.unpack_u(u_parts)
            ts = self.horizontal_tangent_space(x_cur)
            e, gx = self.energy_and_grad(x_cur, ci_state=ci_state)
            if e >= 1.0e7 or not np.isfinite(e):
                zero_g = [np.zeros_like(u) for u in u_parts]
                if _prog_log:
                    now = time.perf_counter()
                    print(
                        f"  [masked_vb] eval={_eval_cnt[0]} E={float(e):.8e} |g_proj|_inf=0.000e+00 dt={now - _t_last[0]:.2f}s",
                        flush=True,
                    )
                    _t_last[0] = now
                    _eval_cnt[0] += 1
                return float(e), zero_g, ts.Q_T_list
            g_u_proj_parts: List[np.ndarray] = []
            for p, Bp in enumerate(B_list):
                s0, s1 = int(self.off[p]), int(self.off[p + 1])
                gu_p = Bp.T @ gx[s0:s1]
                Q_T = ts.Q_T_list[p]
                if Q_T.shape[1] > 0:
                    g_u_proj_parts.append(Q_T @ (Q_T.T @ gu_p))
                else:
                    g_u_proj_parts.append(np.zeros_like(gu_p))
            if _prog_log:
                now = time.perf_counter()
                g_inf = max(
                    (float(np.max(np.abs(g))) for g in g_u_proj_parts if g.size),
                    default=0.0,
                )
                print(
                    f"  [masked_vb] eval={_eval_cnt[0]} E={float(e):.8f} |g_proj|_inf={g_inf:.3e} dt={now - _t_last[0]:.2f}s",
                    flush=True,
                )
                _t_last[0] = now
                _eval_cnt[0] += 1
            return float(e), g_u_proj_parts, ts.Q_T_list

        res, u_opt_parts = riemannian_lbfgs_optimize(
            u0_parts,
            _eval_u,
            maxiter=int(maxiter),
            gtol=float(gtol),
            m_history=int(m_history),
            enable_lanczos=bool(enable_lanczos),
            precond_apply=precond_apply,
            post_retract_fn=post_retract_fn,
        )
        x_opt = self.unpack_u(u_opt_parts)
        e_final, g_xi_final, g_u_proj_final, _, _ = self.projected_energy_and_grad(
            x_opt, ci_state=ci_state
        )
        _, gx_final = self.energy_and_grad(x_opt, ci_state=ci_state)
        g_proj_flat = np.concatenate(g_u_proj_final) if g_u_proj_final else np.zeros(0, dtype=float)
        grad_inf_final = float(np.max(np.abs(g_proj_flat))) if g_proj_flat.size > 0 else 0.0
        converged = bool(grad_inf_final <= float(gtol))

        res.x = x_opt
        res.fun = float(e_final)
        res.jac = gx_final
        res.grad_norm_proj = float(grad_inf_final)
        res.success = converged
        res.stop_reason = "converged" if converged else "max_cycles_reached"
        return res


def optimize_masked_vb(
    model: MaskedVB,
    x0: np.ndarray,
    maxiter: int = 200,
    gtol: float = 1e-6,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
):
    """Optimize a :class:`MaskedVB` model using Riemannian / projected L-BFGS."""
    return model.optimize(x0, maxiter=maxiter, gtol=gtol, ci_state=ci_state)


def own_atom_character(ints, W: np.ndarray, atom: int, k: int) -> np.ndarray:
    """Gauge-invariant locality of a subspace.

    For the subspace spanned by the columns of W (any basis), returns the k largest
    squared principal cosines between span(W) and the span of ``atom``'s own STOs, i.e.
    the own-atom character of the k most atom-like orbitals contained in the subspace
    (1.0 = exactly representable by one-center orbitals on that atom).  Independent of
    rotations within the subspace, so it is meaningful for CI/CASSCF spaces.
    """
    S = ints.S
    w, v = np.linalg.eigh(W.T @ S @ W)
    kw = w > 1e-10
    Wo = W @ v[:, kw] @ np.diag(w[kw] ** -0.5) @ v[:, kw].T
    idx = np.where(np.asarray(ints.atom_of) == atom)[0]
    wa, va = np.linalg.eigh(S[np.ix_(idx, idx)])
    ka = wa > 1e-10
    M = (va[:, ka] @ np.diag(wa[ka] ** -0.5) @ va[:, ka].T) @ S[idx, :] @ Wo
    s = np.linalg.svd(M, compute_uv=False)
    return np.sort(s ** 2)[::-1][:k]


def optimize(model: LocalizedVBModel, x0: np.ndarray, maxiter: int = 400, gtol: float = 1e-6, verbose=False,
             analytic: Optional[bool] = None):
    """BFGS over one-center orbital parameters.  Uses the analytic gradient for
    method='cas' (unless analytic=False), central finite differences otherwise."""
    from scipy.optimize import minimize

    if analytic is None:
        analytic = model.method == "cas"
    if analytic:
        return minimize(model.energy_and_grad, x0, jac=True, method="BFGS",
                        options={"maxiter": maxiter, "gtol": gtol, "disp": verbose})
    return _optimize_fd(model, x0, maxiter, gtol, verbose)


def _optimize_fd(model: LocalizedVBModel, x0: np.ndarray, maxiter: int = 400, gtol: float = 1e-6, verbose=False):
    from scipy.optimize import minimize

    def f(x):
        return model.energy(x)

    def grad(x, h=1e-6):
        g = np.zeros_like(x)
        for i in range(x.size):
            xp = x.copy(); xp[i] += h
            xm = x.copy(); xm[i] -= h
            g[i] = (f(xp) - f(xm)) / (2 * h)
        return g

    res = minimize(f, x0, jac=grad, method="BFGS", options={"maxiter": maxiter, "gtol": gtol, "disp": verbose})
    return res


# ---------------------------------------------------------------------------
# PySCF references in the identical exact STO basis
# ---------------------------------------------------------------------------

def pyscf_mean_field(ints: AOIntegrals, nelec: Tuple[int, int], kind: str = "RHF", h: Optional[np.ndarray] = None,
                     dm0=None, conv_tol: float = 1e-10, conv_tol_grad: Optional[float] = None):
    import warnings
    from pyscf import ao2mo, gto, scf

    hh = ints.h if h is None else h
    S0 = 0.5 * (ints.S + ints.S.T)
    w_s, v_s = np.linalg.eigh(S0)
    keep = w_s > 1e-6
    if not np.all(keep) and np.any(keep):
        # Project out core/environment nullspace cleanly before PySCF SCF instead of
        # scf.addons.remove_linear_dep_ (which scales by diag(S)^-1/2 and amplifies noise).
        X = v_s[:, keep] * (w_s[keep] ** -0.5)[None, :]
        for j in range(X.shape[1]):
            if X[int(np.argmax(np.abs(X[:, j]))), j] < 0.0:
                X[:, j] *= -1.0

        class _ReducedAOIntegrals:
            pass

        red = _ReducedAOIntegrals()
        red.nao = int(X.shape[1])
        red.S = np.eye(red.nao, dtype=float)
        red.h = X.T @ hh @ X
        if getattr(ints, "eri", None) is not None:
            red.eri = np.einsum("mnls,mp,nq,lr,st->pqrt", ints.eri, X, X, X, X, optimize=True)
        elif getattr(ints, "eri_store", None) is not None:
            red.eri = None
            eri_s4_red = ao2mo.incore.full(ints.eri_store.to_s8(), X, compact=True)
            red._eri_s8 = ao2mo.restore(8, eri_s4_red, red.nao)
        else:
            raise ValueError("pyscf_mean_field requires ints.eri or ints.eri_store.")
        red.vnn = ints.vnn if h is None else 0.0
        mf_r = pyscf_mean_field(
            red, nelec, kind=kind, h=None, dm0=None, conv_tol=conv_tol, conv_tol_grad=conv_tol_grad
        )
        mo_r = np.asarray(mf_r.mo_coeff, dtype=float)
        mo_full = X @ mo_r if mo_r.ndim == 2 else np.einsum("ij,sjk->sik", X, mo_r)
        if mo_full.ndim == 2:
            for j in range(mo_full.shape[1]):
                idx = int(np.argmax(np.abs(mo_full[:, j])))
                if mo_full[idx, j] < 0.0:
                    mo_full[:, j] *= -1.0
        elif mo_full.ndim == 3:
            for sp in range(mo_full.shape[0]):
                for j in range(mo_full.shape[2]):
                    idx = int(np.argmax(np.abs(mo_full[sp, :, j])))
                    if mo_full[sp, idx, j] < 0.0:
                        mo_full[sp, :, j] *= -1.0

        mol_full = gto.M(verbose=0)
        mol_full.nelectron = int(sum(nelec))
        mol_full.spin = int(nelec[0] - nelec[1])
        mol_full.incore_anyway = True
        mol_full.nao_nr = lambda *a, **k: ints.nao
        mol_full.energy_nuc = lambda *a, **k: ints.vnn if h is None else 0.0
        mf_full = {"RHF": scf.RHF, "UHF": scf.UHF, "ROHF": scf.ROHF}[kind](mol_full)
        mf_full.get_hcore = lambda *a: hh
        mf_full.get_ovlp = lambda *a: ints.S
        if getattr(ints, "eri", None) is not None:
            mf_full._eri = ao2mo.restore(8, ints.eri, ints.nao)
        else:
            mf_full._eri = ints.eri_store.to_s8()
        mf_full.mo_coeff = mo_full
        mf_full.mo_occ = mf_r.mo_occ
        mf_full.mo_energy = mf_r.mo_energy
        mf_full.e_tot = mf_r.e_tot
        mf_full.converged = mf_r.converged
        return mf_full

    mol = gto.M(verbose=0)
    mol.nelectron = int(sum(nelec))
    mol.spin = int(nelec[0] - nelec[1])
    mol.incore_anyway = True
    mol.nao_nr = lambda *a, **k: ints.nao
    mol.energy_nuc = lambda *a, **k: ints.vnn if h is None else 0.0
    mf = {"RHF": scf.RHF, "UHF": scf.UHF, "ROHF": scf.ROHF}[kind](mol)
    mf.get_hcore = lambda *a: hh
    mf.get_ovlp = lambda *a: ints.S
    if getattr(ints, "eri", None) is not None:
        mf._eri = ao2mo.restore(8, ints.eri, ints.nao)
    elif getattr(ints, "_eri_s8", None) is not None:
        mf._eri = ints._eri_s8
    elif getattr(ints, "eri_store", None) is not None:
        mf._eri = ints.eri_store.to_s8()
    else:
        raise ValueError("pyscf_mean_field requires ints.eri, ints._eri_s8, or ints.eri_store.")
    mf.conv_tol = float(conv_tol)
    if conv_tol_grad is not None:
        mf.conv_tol_grad = float(conv_tol_grad)
    mf.max_cycle = 300
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Function mol.dumps drops attribute.*", category=UserWarning)
        mf.kernel(dm0=dm0)
    # Deterministic MO column sign canonicalization across platforms
    mo = np.asarray(mf.mo_coeff, dtype=float).copy()
    if mo.ndim == 2:
        for j in range(mo.shape[1]):
            idx = int(np.argmax(np.abs(mo[:, j])))
            if mo[idx, j] < 0.0:
                mo[:, j] *= -1.0
    elif mo.ndim == 3:
        for sp in range(mo.shape[0]):
            for j in range(mo.shape[2]):
                idx = int(np.argmax(np.abs(mo[sp, :, j])))
                if mo[sp, idx, j] < 0.0:
                    mo[sp, :, j] *= -1.0
    mf.mo_coeff = mo
    return mf
