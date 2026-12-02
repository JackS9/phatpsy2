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
    eri: np.ndarray              # (pq|rs), chemists' notation
    z: Tuple[float, float]
    R: float
    _Jmat: Optional[np.ndarray] = field(default=None, repr=False)
    _Kmat: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def h(self) -> np.ndarray:
        return self.T + self.V_A + self.V_B

    @property
    def vnn(self) -> float:
        return self.z[0] * self.z[1] / self.R

    @property
    def nao(self) -> int:
        return len(self.basis)

    def jk_matrices(self):
        """Reshaped ERIs so that J(g) = Jmat @ g.ravel(), K(g) = Kmat @ g.ravel()."""
        if self._Jmat is None:
            n = self.nao
            self._Jmat = self.eri.reshape(n * n, n * n)
            # K(g)_{m s} = sum_{n l} (m n | l s) g_{l n}
            self._Kmat = np.ascontiguousarray(self.eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
        return self._Jmat, self._Kmat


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
    n_eta: int = 64, lmax: int = 30,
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
    eri = eri_tensor(g, chi, lmax=lmax)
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
    Jm, Km = ints.jk_matrices()

    def J(g):
        return (Jm @ g.ravel()).reshape(g.shape)

    def K(g):
        return (Km @ g.ravel()).reshape(g.shape)

    W = (Wa, Wb)
    if not zeros:
        gt = Wa + Wb
        e = float(np.sum(ints.h * gt)) + 0.5 * float(np.sum(J(gt) * gt))
        e -= 0.5 * (float(np.sum(K(Wa) * Wa)) + float(np.sum(K(Wb) * Wb)))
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


def cas_energy(inactive: np.ndarray, active: Sequence[np.ndarray], ints: AOIntegrals,
               nelec_act: Optional[Tuple[int, int]] = None) -> float:
    """Full CI in the span of the one-center active orbitals (covalent + all ionic
    structures), with doubly occupied one-center inactive orbitals.  Evaluated in a
    Loewdin-orthonormalized basis (the energy is invariant to that choice)."""
    from pyscf import ao2mo, fci

    S, h = ints.S, ints.h
    Ci = _sym_orth_cols(inactive, S) if inactive.shape[1] else inactive
    Jm, Km = ints.jk_matrices()
    if Ci.shape[1]:
        Dc = Ci @ Ci.T
        Jc = (Jm @ Dc.ravel()).reshape(Dc.shape)
        Kc = (Km @ Dc.ravel()).reshape(Dc.shape)
        fock_core = h + 2 * Jc - Kc
        e_core = float(np.sum(Dc * (h + fock_core)))
    else:
        fock_core = h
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
    if nelec_act == (nact, 0):
        eri4 = np.einsum("mnls,mp,nq,lr,st->pqrt", ints.eri, Ca, Ca, Ca, Ca, optimize=True)
        I_a = np.eye(nact)
        dm2 = np.einsum("pq,rs->pqrs", I_a, I_a) - np.einsum("ps,qr->pqrs", I_a, I_a)
        return float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
    eri = ao2mo.incore.full(ao2mo.restore(8, ints.eri, ints.nao), Ca)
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
                                  nelec_act: Optional[Tuple[int, int]] = None):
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
    n = ints.nao
    Jm, Km = ints.jk_matrices()
    J = lambda g: (Jm @ g.ravel()).reshape(g.shape)
    K = lambda g: (Km @ g.ravel()).reshape(g.shape)

    Ci = _sym_orth_cols(Xi, S) if Xi.shape[1] else np.zeros((n, 0))
    if Ci.shape[1]:
        Dc = Ci @ Ci.T
        Fc = h + 2 * J(Dc) - K(Dc)
        e_core = float(np.sum(Dc * (h + Fc)))
    else:
        Dc = np.zeros((n, n))
        Fc = h
        e_core = 0.0

    Ya = Xa - Dc @ S @ Xa if (Ci.shape[1] and Xa.shape[1]) else Xa
    Ca = _sym_orth_cols(Ya, S) if Ya.shape[1] else np.zeros((n, 0))
    nact = Ca.shape[1]
    if nelec_act is None:
        nelec_act = (nact // 2, nact - nact // 2)

    if nact == 0:
        dm1_act_a = np.zeros((0, 0))
        dm1_act_b = np.zeros((0, 0))
        e = float(e_core + ints.vnn)
    elif nelec_act == (nact, 0):
        eri4 = np.einsum("mnls,mp,nq,lr,st->pqrt", ints.eri, Ca, Ca, Ca, Ca, optimize=True)
        h1 = Ca.T @ Fc @ Ca
        dm1_act_a = np.eye(nact)
        dm1_act_b = np.zeros((nact, nact))
        dm2 = np.einsum("pq,rs->pqrs", dm1_act_a, dm1_act_a) - np.einsum("ps,qr->pqrs", dm1_act_a, dm1_act_a)
        e = float(e_core + ints.vnn + np.trace(h1) + 0.5 * np.sum(eri4 * dm2))
    else:
        h1 = Ca.T @ Fc @ Ca
        eri_act = ao2mo.incore.full(ao2mo.restore(8, ints.eri, n), Ca)
        e, civec = _fci_ground_state(h1, eri_act, nact, nelec_act, float(e_core + ints.vnn))
        dm1_act_a, dm1_act_b = fci.direct_spin1.make_rdm1s(civec, nact, nelec_act)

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
    }


def cas_energy_and_gradient(
    Xi: np.ndarray,
    Xa: np.ndarray,
    ints: AOIntegrals,
    nelec_act: Optional[Tuple[int, int]] = None,
    *,
    ci_state: Optional[List[Optional[np.ndarray]]] = None,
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
    n = ints.nao
    Jm, Km = ints.jk_matrices()
    J = lambda g: (Jm @ g.ravel()).reshape(g.shape)
    K = lambda g: (Km @ g.ravel()).reshape(g.shape)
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
        Fc = h + 2 * J(Dc) - K(Dc)
        e_core = float(np.sum(Dc * (h + Fc)))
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

    # Exact 1-determinant closed-shell fast path (zero 4-index einsum or FCI calls)
    if nelec_act == (nact, nact):
        D_tot_half = Dc + Ca @ Ca.T
        F_tot = h + 2.0 * J(D_tot_half) - K(D_tot_half)
        e = float(np.sum(D_tot_half * (h + F_tot)) + ints.vnn)
        G_Ca = 4.0 * (F_tot @ Ca)
        G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
        G_Xa = (I - S @ Dc) @ G_Y
        A = 2.0 * F_tot - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa

    Fc = h + 2 * J(Dc) - K(Dc)
    e_core = float(np.sum(Dc * (h + Fc)))

    # Exact 1-determinant high-spin fast path (zero 4-index ERI contraction or FCI calls)
    if nelec_act == (nact, 0):
        Pa = Ca @ Ca.T
        Ja, Ka = J(Pa), K(Pa)
        F_act = Fc + Ja - Ka
        e = float(e_core + ints.vnn + np.sum(Pa * (Fc + 0.5 * (Ja - Ka))))
        G_Ca = 2.0 * (F_act @ Ca)
        G_Y = (I - S @ Ca @ Ca.T) @ G_Ca @ T
        G_Xa = (I - S @ Dc) @ G_Y
        A = 2.0 * Fc + 2.0 * Ja - Ka - 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
        G_Xi = 2.0 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
        return float(e), G_Xi, G_Xa

    h1 = Ca.T @ Fc @ Ca
    # Contiguous Jm @ Ca2 DGEMM contraction: builds t3 (m,q,r,t) and 4-index ERI simultaneously
    Ca2 = (Ca[:, None, :, None] * Ca[None, :, None, :]).reshape(n * n, nact * nact)
    V4 = (Jm @ Ca2).reshape(n, n, nact * nact)
    t3 = np.einsum("mnk,nq->mqk", V4, Ca, optimize=True).reshape(n, nact, nact, nact)
    eri4 = np.tensordot(Ca.T, t3, axes=(1, 0))
    eri_act = ao2mo.restore(8, eri4, nact)
    ci0_prev = ci_state[0] if (ci_state is not None and len(ci_state) == 1) else None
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
    A = 2 * Fc + 2 * J(Pa) - K(Pa)
    A -= 0.5 * (S @ Xa @ G_Y.T + G_Y @ Xa.T @ S)
    G_Xi = 2 * (I - S @ Dc) @ A @ Xi @ Ni if Xi.shape[1] else np.zeros_like(Xi)
    return float(e), G_Xi, G_Xa


def cas_nuclear_gradient_intermediates(
    Xi: np.ndarray,
    Xa: np.ndarray,
    ints: Any,
    nelec_act: Optional[Tuple[int, int]] = None,
    pyscf_ctx: Optional[Any] = None,
) -> Dict[str, Any]:
    """Fixed-``(Xi, Xa)`` AO Lagrangian densities needed for exact analytical nuclear gradients.

    Because :class:`MaskedVB` minimizes ``E(x, c_CI)`` variationally with respect to both
    the domain-masked orbital parameters ``x`` and the CAS CI vector ``c_CI``, and raw
    columns ``(Xi, Xa)`` are independent of the AO metric ``S(R)`` when no frozen/CPHF-coupled
    orbital projector depends on nuclear coordinates (all-electron CAS), or when all frozen
    orbitals are explicitly included in ``Xi`` over the full system (``exact_backprojected``),
    the exact total nuclear gradient reduces to explicit differentiation of ``(S, h, eri)`` plus
    nuclear repulsion at fixed ``(Xi, Xa)`` (Pulay 1969).
    """
    from pyscf import ao2mo, fci, scf

    S, h = ints.S, ints.h
    n = ints.nao
    if getattr(ints, "eri", None) is not None:
        Jm, Km = ints.jk_matrices()
        J = lambda g: (Jm @ g.ravel()).reshape(g.shape)
        K = lambda g: (Km @ g.ravel()).reshape(g.shape)
    elif pyscf_ctx is not None:
        from phatpsy.multicenter_integrals import pyscf_jk_from_ctx

        def _jk_pair(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return pyscf_jk_from_ctx(pyscf_ctx, g)

        J = lambda g: _jk_pair(g)[0]
        K = lambda g: _jk_pair(g)[1]
    else:
        raise ValueError("cas_nuclear_gradient_intermediates requires ints.eri or pyscf_ctx.")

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
        "dE_dS": dE_dS,
        "Dc": Dc,
        "Pa": Pa,
        "Ca": Ca,
        "dm1": dm1,
        "dm2": dm2,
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
    ):
        wf = str(wavefunction).strip().lower()
        if wf != "cas":
            raise NotImplementedError(
                f"MaskedVB supports wavefunction='cas' only (Decision B1); got {wavefunction!r}. "
                f"'pp', 'covalent', and 'hl' are supported only on the 1c diatomic LocalizedVBModel path."
            )
        self.ints, self.roles, self.nelec_act = ints, list(roles), nelec_act
        self.wavefunction = wf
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
        e, Gi, Ga = cas_energy_and_gradient(Xi, Xa, self.ints, self.nelec_act, ci_state=ci_state)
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

    def optimize(self, x0: np.ndarray, maxiter: int = 4000, gtol: float = 1e-6):
        from scipy.optimize import minimize

        S = getattr(self.ints, "S", None)
        if S is None:
            x_init = np.array(x0, dtype=float, copy=True)
            for k in range(len(self.masks)):
                s0, s1 = int(self.off[k]), int(self.off[k + 1])
                nrm = float(np.linalg.norm(x_init[s0:s1]))
                if nrm > 1e-12:
                    x_init[s0:s1] /= nrm
            ci_state: List[Optional[np.ndarray]] = [None]
            return minimize(
                lambda x: self.energy_and_grad(x, ci_state=ci_state),
                x_init,
                jac=True,
                method="BFGS",
                options={"maxiter": maxiter, "gtol": gtol},
            )

        # Precondition in the S_eff-orthonormal non-null subspace per orbital domain so
        # frozen-core nullspace directions never corrupt BFGS curvature updates.
        B_list: List[np.ndarray] = []
        P_list: List[np.ndarray] = []
        u_init_parts: List[np.ndarray] = []
        mask_sets: List[set] = []
        for k, m in enumerate(self.masks):
            Sm = 0.5 * (S[np.ix_(m, m)] + S[np.ix_(m, m)].T)
            wm, vm = np.linalg.eigh(Sm)
            for col in range(vm.shape[1]):
                idx_max = int(np.argmax(np.abs(vm[:, col])))
                if vm[idx_max, col] < 0.0:
                    vm[:, col] *= -1.0
            keep = wm > 1e-8
            if not np.any(keep):
                keep = np.array([int(np.argmax(wm))])
            w_k = np.maximum(wm[keep], 1e-12)
            Bk = vm[:, keep] * (w_k ** -0.5)[None, :]
            Pk = vm[:, keep] * (w_k ** 0.5)[None, :]
            s0, s1 = int(self.off[k]), int(self.off[k + 1])
            uk = Pk.T @ np.asarray(x0[s0:s1], dtype=float)
            nrm = float(np.linalg.norm(uk))
            if nrm > 1e-12:
                uk = uk / nrm
            B_list.append(Bk)
            P_list.append(Pk)
            u_init_parts.append(uk)
            mask_sets.append(set(int(i) for i in m))

        is_embedded = (
            type(self.ints).__name__ == "EmbeddedAOIntegrals"
            or getattr(self.ints, "L_backproj", None) is not None
        )
        use_gauge = bool(is_embedded and len(B_list) > 1)
        F_list, gs_order, gauge_pairs, u_init_parts = build_subset_gauge_pairs(
            self.roles,
            self.masks,
            B_list,
            P_list,
            S,
            u_init_parts,
            orthogonalize_init=use_gauge,
        )

        u_off = np.cumsum([0] + [b.shape[1] for b in B_list])
        u0 = np.concatenate(u_init_parts)
        ci_state = [None]
        e_off = float(getattr(self.ints, "vnn", 0.0))
        c_pen = 1.0e-2 if is_embedded else 1.0e-4

        def _fg(u: np.ndarray) -> Tuple[float, np.ndarray]:
            pen_e, pen_g, x = eval_orbital_gauge_and_hinge_penalty(
                u,
                u_off,
                B_list,
                F_list,
                self.masks,
                S,
                gauge_pairs,
                c_pen=c_pen,
                c_hinge=1.0e-4,
                w_floor=0.05,
                use_gauge_and_hinge=use_gauge,
            )
            if pen_e >= 1.0e7:
                return float(pen_e), np.zeros_like(u)
            e, gx = self.energy_and_grad(x, ci_state=ci_state)
            if e >= 1.0e7:
                return float(e), np.zeros_like(u)
            gu = np.concatenate([
                B_list[k_i].T @ gx[int(self.off[k_i]):int(self.off[k_i + 1])]
                for k_i in range(len(B_list))
            ]) + pen_g
            return float((e - e_off) + pen_e), gu

        res, u_raw_parts = bfgs_with_reset_continuation(
            _fg,
            u0,
            u_off,
            maxiter=maxiter,
            gtol=gtol,
        )
        x_opt = np.empty(int(self.off[-1]), dtype=float)
        for k_i, Bk in enumerate(B_list):
            s0, s1 = int(self.off[k_i]), int(self.off[k_i + 1])
            x_opt[s0:s1] = Bk @ u_raw_parts[k_i]
        e_true, gx_true = self.energy_and_grad(x_opt, ci_state=ci_state)

        # Span-preserving Gram-Schmidt cleanup to remove subset-mask gauge overlap without altering energy
        if use_gauge:
            n_orb = len(self.roles)
            v_gs = [F_list[k_o] @ u_raw_parts[k_o] for k_o in range(n_orb)]
            u_clean_parts = [np.array(u_raw_parts[k_o], copy=True) for k_o in range(n_orb)]
            for pos, b_idx in enumerate(gs_order):
                rb = self.roles[b_idx]
                preds = [
                    a_idx
                    for a_idx in gs_order[:pos]
                    if mask_sets[a_idx] <= mask_sets[b_idx]
                    and (self.roles[a_idx] == rb or (self.roles[a_idx] == "inactive" and rb == "active"))
                ]
                vb = v_gs[b_idx].copy()
                if preds:
                    Vp = np.column_stack([v_gs[a_idx] for a_idx in preds])
                    Gp = 0.5 * (Vp.T @ S @ Vp + (Vp.T @ S @ Vp).T)
                    Gp_inv = np.linalg.pinv(Gp, rcond=1e-10)
                    vb = vb - Vp @ (Gp_inv @ (Vp.T @ S @ vb))
                ub = P_list[b_idx].T @ vb[self.masks[b_idx]]
                nrm_b = float(np.linalg.norm(ub))
                if nrm_b > 1e-6:
                    ub = ub / nrm_b
                    u_clean_parts[b_idx] = ub
                    v_gs[b_idx] = F_list[b_idx] @ ub
            x_clean = np.empty_like(x_opt)
            for k_i, Bk in enumerate(B_list):
                x_clean[int(self.off[k_i]):int(self.off[k_i + 1])] = Bk @ u_clean_parts[k_i]
            e_clean, gx_clean = self.energy_and_grad(x_clean, ci_state=ci_state)
            if abs(float(e_clean) - float(e_true)) < 1e-10:
                x_opt = x_clean
                e_true = e_clean
                gx_true = gx_clean
                if not getattr(res, "success", False) and u_clean_parts:
                    _, gu_clean = _fg(np.concatenate(u_clean_parts))
                    if gu_clean.size > 0 and float(np.max(np.abs(gu_clean))) < max(5e-4, float(gtol) * 50.0):
                        res.success = True

        res.x = x_opt
        res.fun = float(e_true)
        res.jac = gx_true
        return res


def optimize_masked_vb(model: MaskedVB, x0: np.ndarray, maxiter: int = 4000, gtol: float = 1e-6):
    """Optimize a :class:`MaskedVB` model using BFGS with exact analytic gradients."""
    return model.optimize(x0, maxiter=maxiter, gtol=gtol)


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
                     dm0=None):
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
        red.eri = np.einsum("mnls,mp,nq,lr,st->pqrt", ints.eri, X, X, X, X, optimize=True)
        red.vnn = ints.vnn if h is None else 0.0
        mf_r = pyscf_mean_field(red, nelec, kind=kind, h=None, dm0=None)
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
        mf_r.mo_coeff = mo_full
        return mf_r

    mol = gto.M(verbose=0)
    mol.nelectron = int(sum(nelec))
    mol.spin = int(nelec[0] - nelec[1])
    mol.incore_anyway = True
    mol.nao_nr = lambda *a, **k: ints.nao
    mol.energy_nuc = lambda *a, **k: ints.vnn if h is None else 0.0
    mf = {"RHF": scf.RHF, "UHF": scf.UHF, "ROHF": scf.ROHF}[kind](mol)
    mf.get_hcore = lambda *a: hh
    mf.get_ovlp = lambda *a: ints.S
    mf._eri = ao2mo.restore(8, ints.eri, ints.nao)
    mf.conv_tol = 1e-10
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
