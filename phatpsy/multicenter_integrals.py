"""
PHATPSY 2.0: multi-center STO integrals from pair-density potentials (exploratory,
branch ``two-center-wip``).

Every integral over real STOs on any number of atoms is reduced to one local, exact
operation: the electrostatic potential of a *pair density* rho_mn = chi_m chi_n, computed
in that pair's own prolate-spheroidal frame (foci = the atoms of m and n) by the Neumann
expansion (see :mod:`phatpsy.two_center_integrals`), acting on

* a nucleus C:          <m| 1/r_C |n>  = V_mn(R_C)                (three-center attraction)
* another pair density: (mn|ls) = int V_mn rho_ls dV             (three-/four-center ERIs)

with every density integrated in a frame in which its own centers are foci (so nuclear
cusps are always handled exactly by the quadrature).  No fitting of any kind.

Cross-frame Coulomb integrals use the separable form of the Neumann potential:
    (s|t) = sum_LMT c_LM sum_nodes [ FP_s(node) K^A_t(node) + FQ_s(node) K^B_t(node) ]
where FP_s, FQ_s are the source-frame projections of rho_s (times P, Q on the source xi
nodes) and the target kernels K^A_t, K^B_t collect rho_t over its own quadrature points,
binned by the source-frame xi panel in which each target point falls.  Cost therefore
scales with (#target densities x #target points), independent of the number of sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial import legendre as npleg

from phatpsy.two_center_integrals import (STO, ProlateGrid, _assoc_legendre_table,
                                          _legendre_q_table)
from phatpsy.volumetric import evaluate_real_sto


@dataclass
class MolecularAOIntegrals:
    basis: List[STO]
    atom_of: np.ndarray
    charges: np.ndarray
    coords: np.ndarray
    S: np.ndarray
    T: np.ndarray
    V: np.ndarray                 # total nuclear attraction sum_C -Z_C/r_C
    eri: Optional[np.ndarray]
    _Jmat: Optional[np.ndarray] = field(default=None, repr=False)
    _Kmat: Optional[np.ndarray] = field(default=None, repr=False)
    eri_store: Optional[Any] = field(default=None, repr=False)
    eri_storage_mode: str = "memory"

    @property
    def h(self):
        return self.T + self.V

    @property
    def nao(self):
        return len(self.basis)

    @property
    def vnn(self):
        e = 0.0
        for i in range(len(self.charges)):
            for j in range(i):
                e += self.charges[i] * self.charges[j] / np.linalg.norm(self.coords[i] - self.coords[j])
        return float(e)

    def has_eri(self) -> bool:
        return self.eri is not None or self.eri_store is not None

    def jk_matrices(self):
        if self.eri is None:
            raise ValueError("jk_matrices requires materialized 4-index ERI tensor (build_eri=True).")
        if self._Jmat is None:
            n = self.nao
            self._Jmat = self.eri.reshape(n * n, n * n)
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

    def close(self) -> None:
        if self.eri_store is not None:
            self.eri_store.close()


def _eval(f: STO, X, Y, Z):
    return evaluate_real_sto(X, Y, Z, f.center, f.n, f.l, f.m, f.zeta, f.norm())


def _kin(f: STO, X, Y, Z):
    chi = _eval(f, X, Y, Z)
    r = np.sqrt((X - f.center[0]) ** 2 + (Y - f.center[1]) ** 2 + (Z - f.center[2]) ** 2)
    c2 = f.n * (f.n - 1) - f.l * (f.l + 1)
    lap = (c2 / (r * r) if c2 != 0 else 0.0) - 2.0 * f.n * f.zeta / r + f.zeta ** 2
    return -0.5 * lap * chi


class _Frame:
    def __init__(self, i, j, grid: ProlateGrid):
        self.i, self.j, self.grid = i, j, grid
        self.pairs: List[Tuple[int, int]] = []
        self.rho_meridian: Optional[np.ndarray] = None
        self.pts_nz: Optional[np.ndarray] = None
        self.w_nz: Optional[np.ndarray] = None
        self.chi_nz: Optional[np.ndarray] = None
        self.bfs_idx: Optional[Dict[int, int]] = None
        self._src_prep: Dict[Tuple[int, int], Any] = {}


def _is_same_axis(g1: ProlateGrid, g2: ProlateGrid) -> bool:
    if not np.allclose(g1.rot, g2.rot, atol=1e-12):
        return False
    return float(np.linalg.norm(np.cross(g2.mid - g1.mid, g1.rot[:, 2]))) < 1e-12


def _cross_coulomb_collinear(src: _Frame, proj, tgt: _Frame, lmax: int, mmax: int) -> np.ndarray:
    """Exact 2D meridian contraction for _cross_coulomb when src and tgt share the same bond axis."""
    g = src.grid
    tg = tgt.grid
    fc, fs = proj
    n_s = fc.shape[2]
    n_t = len(tgt.pairs)
    _, Pxi, Qxi = g._neumann_tables(lmax, mmax)
    npan = len(g.breaks) - 1
    order = g.panel_order
    pw = np.array([0.5 * (g.breaks[q + 1] - g.breaks[q]) * g._gl_w for q in range(npan)])

    X2, Y2, Z2 = tg.X[:, :, 0].ravel(), tg.Y[:, :, 0].ravel(), tg.Z[:, :, 0].ravel()
    pts2 = np.stack([X2, Y2, Z2], axis=1)
    xi_all, eta_all, _ = g.frame_coordinates(pts2)
    u_all = xi_all - 1.0
    kp_all = np.searchsorted(g.breaks, u_all, side="right") - 1
    beyond_all = u_all >= g.breaks[-1]
    kp_all = np.where(beyond_all, npan, np.clip(kp_all, 0, npan - 1))

    perm = np.argsort(kp_all, kind="stable")
    xi_all, eta_all, u_all, kp_all = xi_all[perm], eta_all[perm], u_all[perm], kp_all[perm]
    edges = np.searchsorted(kp_all, np.arange(npan + 2))
    rho_mer = tgt.rho_meridian[:, perm, :, :]  # (n_t, N2d, 2, mmax+1)

    Pp_all = _assoc_legendre_table(xi_all, lmax, mmax, outer=True)
    Qp_all = _legendre_q_table(xi_all, lmax, mmax)
    Pe_all = _assoc_legendre_table(eta_all, lmax, mmax, outer=False)

    N2d = xi_all.size
    Wa_all = np.zeros((N2d, order))
    Wb_all = np.zeros((N2d, order))
    for q in range(npan):
        s_q, e_q = int(edges[q]), int(edges[q + 1])
        if s_q == e_q:
            continue
        sl = slice(s_q, e_q)
        u = u_all[sl]
        a = g.breaks[q]
        hh = 0.5 * (g.breaks[q + 1] - a)
        tt = np.clip((u - a) / hh - 1.0, -1.0, 1.0)
        Pk = npleg.legvander(tt, order)
        IP = np.zeros((tt.size, order))
        IP[:, 0] = tt + 1.0
        for k in range(1, order):
            IP[:, k] = (Pk[:, k + 1] - Pk[:, k - 1]) / (2 * k + 1)
        Wa_all[sl] = hh * (IP @ g._lag_inv)
        Wb_all[sl] = pw[q][None, :] - Wa_all[sl]

    G_out = np.zeros((n_s, n_t))
    for M in range(mmax + 1):
        L_vals = np.arange(M, lmax + 1)
        K = L_vals.size
        c_vals = np.array([g._coef(int(L), M) for L in L_vals])
        Pxi_m = Pxi[L_vals, M]
        Qxi_m = Qxi[L_vals, M]
        ang = Pe_all[L_vals, M]
        PhiA_all = Qp_all[L_vals, M] * ang
        PhiB_all = Pp_all[L_vals, M] * ang

        for is_sin, F_M in ((0, fc[:, M]), (1, fs[:, M])):
            if not np.any(F_M):
                continue
            rho_M = rho_mer[:, :, is_sin, M]  # (n_t, N2d)
            if not np.any(rho_M):
                continue
            F_sub = F_M[L_vals]  # (K, n_s, nxi)
            FP_pan = (F_sub * (c_vals[:, None, None] * Pxi_m[:, None, :])).reshape(K, n_s, npan, order).transpose(1, 2, 0, 3)
            FQ_pan = (F_sub * (c_vals[:, None, None] * Qxi_m[:, None, :])).reshape(K, n_s, npan, order).transpose(1, 2, 0, 3)
            IP_src = np.sum(FP_pan * pw[None, :, None, :], axis=3)
            IQ_src = np.sum(FQ_pan * pw[None, :, None, :], axis=3)
            UA = np.zeros((n_s, npan + 1, K))
            UA[:, 1:, :] = np.cumsum(IP_src, axis=1)
            UB = np.zeros((n_s, npan + 1, K))
            UB[:, :npan - 1, :] = np.cumsum(IQ_src[:, ::-1, :], axis=1)[:, ::-1, :][:, 1:, :]

            V_M = np.zeros((n_s, N2d))
            for q in range(npan + 1):
                s_q, e_q = int(edges[q]), int(edges[q + 1])
                if s_q == e_q:
                    continue
                sl = slice(s_q, e_q)
                PhiA = PhiA_all[:, sl]
                PhiB = PhiB_all[:, sl]
                V_q = UA[:, q, :] @ PhiA + UB[:, q, :] @ PhiB
                if q < npan:
                    Wa = Wa_all[sl]
                    Wb = Wb_all[sl]
                    MA = (PhiA[:, None, :] * Wa.T[None, :, :]).reshape(K * order, -1)
                    MB = (PhiB[:, None, :] * Wb.T[None, :, :]).reshape(K * order, -1)
                    V_q += FP_pan[:, q].reshape(n_s, K * order) @ MA + FQ_pan[:, q].reshape(n_s, K * order) @ MB
                V_M[:, sl] = V_q
            G_out += V_M @ rho_M.T
    return G_out


def _prepare_neumann_source(src: _Frame, proj, lmax: int, mmax: int):
    """Precompute source-frame Neumann panel projections once per (src, lmax, mmax)."""
    cache_key = (int(lmax), int(mmax))
    if cache_key in src._src_prep:
        return src._src_prep[cache_key]

    g = src.grid
    fc, fs = proj                                   # (L, M, n_s, nxi)
    n_s = fc.shape[2]
    _, Pxi, Qxi = g._neumann_tables(lmax, mmax)
    npan = len(g.breaks) - 1
    order = g.panel_order
    pw = np.array([0.5 * (g.breaks[q + 1] - g.breaks[q]) * g._gl_w for q in range(npan)])

    modes_L, modes_M, modes_sin, modes_c, F_list = [], [], [], [], []
    for L in range(lmax + 1):
        for M in range(min(L, mmax) + 1):
            c = g._coef(L, M)
            for is_sin, Fsrc in ((0, fc[L, M]), (1, fs[L, M])):
                if not np.any(Fsrc):
                    continue
                modes_L.append(L)
                modes_M.append(M)
                modes_sin.append(is_sin)
                modes_c.append(c)
                F_list.append(Fsrc)

    if not F_list:
        src._src_prep[cache_key] = None
        return None

    modes_L_arr = np.array(modes_L)
    modes_M_arr = np.array(modes_M)
    modes_sin_arr = np.array(modes_sin)
    modes_c_arr = np.array(modes_c)
    F_all = np.stack(F_list, axis=0)                # (K, n_s, nxi)
    K = len(modes_L_arr)

    Pxi_m = Pxi[modes_L_arr, modes_M_arr]
    Qxi_m = Qxi[modes_L_arr, modes_M_arr]
    FP_pan = (F_all * (modes_c_arr[:, None, None] * Pxi_m[:, None, :])).reshape(K, n_s, npan, order).transpose(1, 2, 0, 3)
    FQ_pan = (F_all * (modes_c_arr[:, None, None] * Qxi_m[:, None, :])).reshape(K, n_s, npan, order).transpose(1, 2, 0, 3)
    IP_src = np.sum(FP_pan * pw[None, :, None, :], axis=3)
    IQ_src = np.sum(FQ_pan * pw[None, :, None, :], axis=3)
    UA = np.zeros((n_s, npan + 1, K))
    UA[:, 1:, :] = np.cumsum(IP_src, axis=1)
    UB = np.zeros((n_s, npan + 1, K))
    UB[:, :npan - 1, :] = np.cumsum(IQ_src[:, ::-1, :], axis=1)[:, ::-1, :][:, 1:, :]
    FP_flat = [np.ascontiguousarray(FP_pan[:, q, :, :].reshape(n_s, K * order)) for q in range(npan)]
    FQ_flat = [np.ascontiguousarray(FQ_pan[:, q, :, :].reshape(n_s, K * order)) for q in range(npan)]

    prep = (modes_L_arr, modes_M_arr, modes_sin_arr, K, npan, order, pw, UA, UB, FP_flat, FQ_flat)
    src._src_prep[cache_key] = prep
    return prep


def _cross_coulomb(src: _Frame, proj, tgt: _Frame, chi_fn, lmax, mmax, chunk=2048):
    """G[s, t] for densities s in src (given by projections) and t in tgt."""
    if tgt.rho_meridian is not None and _is_same_axis(src.grid, tgt.grid):
        return _cross_coulomb_collinear(src, proj, tgt, lmax, mmax)

    g = src.grid
    fc, _ = proj                                    # (L, M, n_s, nxi)
    n_s = fc.shape[2]
    n_t = len(tgt.pairs)
    prep = _prepare_neumann_source(src, proj, lmax, mmax)
    if prep is None:
        return np.zeros((n_s, n_t))
    modes_L, modes_M, modes_sin, K, npan, order, pw, UA, UB, FP_flat, FQ_flat = prep

    tg = tgt.grid
    if tgt.pts_nz is not None and tgt.w_nz is not None:
        pts_base = tgt.pts_nz
        W8_base = tgt.w_nz
        use_cached_chi = (tgt.chi_nz is not None and tgt.bfs_idx is not None)
    else:
        X, Y, Z, W8_raw = tg.X.ravel(), tg.Y.ravel(), tg.Z.ravel(), tg.weights.ravel()
        keep = W8_raw != 0.0
        pts_base = np.stack([X[keep], Y[keep], Z[keep]], axis=1)
        W8_base = W8_raw[keep]
        use_cached_chi = False

    xi_all, eta_all, phi_all = g.frame_coordinates(pts_base)
    u_all = xi_all - 1.0
    kp_all = np.searchsorted(g.breaks, u_all, side="right") - 1
    beyond_all = u_all >= g.breaks[-1]
    kp_all = np.where(beyond_all, npan, np.clip(kp_all, 0, npan - 1))

    perm = np.argsort(kp_all, kind="stable")
    W8 = W8_base[perm]
    xi_all = xi_all[perm]
    eta_all = eta_all[perm]
    phi_all = phi_all[perm]
    u_all = u_all[perm]
    kp_all = kp_all[perm]
    edges = np.searchsorted(kp_all, np.arange(npan + 2))

    if use_cached_chi:
        pa_arr = np.array([tgt.bfs_idx[p[0]] for p in tgt.pairs], dtype=int)
        pb_arr = np.array([tgt.bfs_idx[p[1]] for p in tgt.pairs], dtype=int)
        chi_all_perm = np.ascontiguousarray(tgt.chi_nz[:, perm])
    else:
        pts_all = pts_base[perm]
        pa = np.array([p[0] for p in tgt.pairs])
        pb = np.array([p[1] for p in tgt.pairs])

    m_vals = np.arange(mmax + 1)
    G_out = np.zeros((n_s, n_t))

    for q in range(npan + 1):
        s_q, e_q = int(edges[q]), int(edges[q + 1])
        if s_q == e_q:
            continue
        UA_q = UA[:, q, :]
        UB_q = UB[:, q, :]
        if q < npan:
            FP_q = FP_flat[q]
            FQ_q = FQ_flat[q]
            a_q = g.breaks[q]
            hh_q = 0.5 * (g.breaks[q + 1] - a_q)
        for s0 in range(s_q, e_q, chunk):
            s1 = min(s0 + chunk, e_q)
            sl = slice(s0, s1)
            if use_cached_chi:
                rho = chi_all_perm[pa_arr, sl] * (chi_all_perm[pb_arr, sl] * W8[sl][None, :])
            else:
                pts = pts_all[sl]
                chi, idx = chi_fn(pts)                  # (n_bf_t, np), map global -> row
                pa_idx = [idx[m] for m in pa]
                pb_idx = [idx[n] for n in pb]
                rho = chi[pa_idx] * (chi[pb_idx] * W8[sl][None, :])   # (n_t, m)

            xi = xi_all[sl]
            eta = eta_all[sl]
            phi = phi_all[sl]
            Pp = _assoc_legendre_table(xi, lmax, mmax, outer=True)
            Qp = _legendre_q_table(xi, lmax, mmax)
            Pe = _assoc_legendre_table(eta, lmax, mmax, outer=False)

            m_phi = m_vals[:, None] * phi[None, :]
            trig_table = np.stack([np.cos(m_phi), np.sin(m_phi)], axis=0)
            ang = Pe[modes_L, modes_M] * trig_table[modes_sin, modes_M]
            PhiA = np.ascontiguousarray(Qp[modes_L, modes_M] * ang)
            PhiB = np.ascontiguousarray(Pp[modes_L, modes_M] * ang)

            V_pts = UA_q @ PhiA + UB_q @ PhiB
            if q < npan:
                u = u_all[sl]
                tt = np.clip((u - a_q) / hh_q - 1.0, -1.0, 1.0)
                Pk = npleg.legvander(tt, order)
                IP = np.zeros((tt.size, order))
                IP[:, 0] = tt + 1.0
                for k in range(1, order):
                    IP[:, k] = (Pk[:, k + 1] - Pk[:, k - 1]) / (2 * k + 1)
                Wa = hh_q * (IP @ g._lag_inv)
                Wb = pw[q][None, :] - Wa
                MA = np.ascontiguousarray((PhiA[:, None, :] * Wa.T[None, :, :]).reshape(K * order, -1))
                MB = np.ascontiguousarray((PhiB[:, None, :] * Wb.T[None, :, :]).reshape(K * order, -1))
                V_pts += FP_q @ MA + FQ_q @ MB
            G_out += V_pts @ rho.T
    return G_out


def molecular_ao_integrals(atoms: Sequence[Tuple[float, Sequence[float], List[STO]]],
                           n_eta: int = 40, n_phi: int = 24, lmax: int = 24, mmax: int = 6,
                           verbose: bool = False,
                           build_eri: bool = True) -> MolecularAOIntegrals:
    """Exact multi-center integrals over real STOs.

    atoms: sequence of (Z, xyz, basis STO list centred on xyz).
    """
    import itertools
    import time

    natom = len(atoms)
    charges = np.array([float(a[0]) for a in atoms])
    coords = np.array([np.asarray(a[1], float) for a in atoms])
    basis: List[STO] = []
    atom_of = []
    for ia, a in enumerate(atoms):
        basis += list(a[2])
        atom_of += [ia] * len(a[2])
    atom_of = np.array(atom_of)
    nao = len(basis)
    zmin = {ia: min(f.zeta for f in atoms[ia][2]) for ia in range(natom)}

    frames: Dict[Tuple[int, int], _Frame] = {}
    for i, j in itertools.combinations(range(natom), 2):
        frames[(i, j)] = _Frame(i, j, ProlateGrid(coords[i], coords[j], zeta_min=min(zmin[i], zmin[j], 1.0),
                                                  n_eta=n_eta, n_phi=n_phi))
    nearest = {}
    for i in range(natom):
        d = [np.linalg.norm(coords[i] - coords[j]) if j != i else np.inf for j in range(natom)]
        nearest[i] = int(np.argmin(d))
    owner = {}
    for m in range(nao):
        for n in range(m + 1):
            i, j = atom_of[m], atom_of[n]
            key = (min(i, j), max(i, j)) if i != j else (min(i, nearest[i]), max(i, nearest[i]))
            frames[key].pairs.append((m, n))
            owner[(m, n)] = key

    def frame_bf(fr: _Frame):
        return [k for k in range(nao) if atom_of[k] in (fr.i, fr.j)]

    # --- per-frame basis values, one-electron integrals, projections, same-frame ERIs
    S = np.zeros((nao, nao)); T = np.zeros((nao, nao)); V = np.zeros((nao, nao))
    proj = {}
    G = {}
    t0 = time.time()
    for key, fr in frames.items():
        g = fr.grid
        bfs = frame_bf(fr)
        idx = {k: r for r, k in enumerate(bfs)}
        chi = np.array([_eval(basis[k], g.X, g.Y, g.Z) for k in bfs])
        tchi = np.array([_kin(basis[k], g.X, g.Y, g.Z) for k in bfs])
        w = g.weights
        w_flat = w.ravel()
        keep_nz = w_flat != 0.0
        fr.pts_nz = np.stack([g.X.ravel()[keep_nz], g.Y.ravel()[keep_nz], g.Z.ravel()[keep_nz]], axis=1)
        fr.w_nz = w_flat[keep_nz]
        fr.chi_nz = np.ascontiguousarray(chi.reshape(len(bfs), -1)[:, keep_nz])
        fr.bfs_idx = idx
        foci_v = -(charges[fr.i] / g.r_a + charges[fr.j] / g.r_b)
        dens = []
        for (m, n) in fr.pairs:
            rho = chi[idx[m]] * chi[idx[n]]
            S[m, n] = S[n, m] = np.sum(rho * w)
            tv = 0.5 * (np.sum(chi[idx[m]] * tchi[idx[n]] * w) + np.sum(chi[idx[n]] * tchi[idx[m]] * w))
            T[m, n] = T[n, m] = tv
            V[m, n] = V[n, m] = np.sum(rho * foci_v * w)
            dens.append(rho)
        dens = np.array(dens)
        others = [c for c in range(natom) if c not in (fr.i, fr.j)]
        mm = min(mmax, lmax, g.n_phi // 2 - 1)
        if build_eri or others:
            Peta, _, _ = g._neumann_tables(lmax, mm)
            proj[key] = g._project_batch(dens, Peta, lmax, mm)
        if build_eri and any(k2 != key and _is_same_axis(g, frames[k2].grid) for k2 in frames):
            h3 = (0.5 * g.R) ** 3
            jac2d = (g.xi[:, None] ** 2 - g.eta[None, :] ** 2) * (h3 * g.w_xi[:, None] * g.w_eta[None, :])
            csT = np.vstack([
                np.cos(np.outer(np.arange(mm + 1), g.phi)) * g.w_phi[None, :],
                np.sin(np.outer(np.arange(mm + 1), g.phi)) * g.w_phi[None, :],
            ]).T
            n_p = dens.shape[0]
            gcs = (dens.reshape(-1, g.n_phi) @ csT).reshape(n_p, g.xi.size, g.eta.size, 2, mm + 1)
            tol = (1e-13 * 2.0 * np.pi) * np.max(np.abs(dens), axis=3)[..., None, None]
            gcs[np.abs(gcs) <= tol] = 0.0
            gcs *= jac2d[None, :, :, None, None]
            fr.rho_meridian = gcs.reshape(n_p, g.xi.size * g.eta.size, 2, mm + 1)
        if others:
            Vc = g.potentials_at(dens, coords[others], lmax=lmax, mmax=mm, proj=proj[key])
            for k, (m, n) in enumerate(fr.pairs):
                v = -float(np.dot(charges[others], Vc[k]))
                V[m, n] += v
                if m != n:
                    V[n, m] += v
        if build_eri:
            G[(key, key)] = g.coulomb_matrix(dens, lmax=lmax, mmax=mm, proj=proj[key])
        del dens, chi, tchi
        if verbose:
            print(f"  frame {key}: {len(fr.pairs)} pair densities ({time.time()-t0:.0f}s)", flush=True)

    if not build_eri:
        return MolecularAOIntegrals(basis, atom_of, charges, coords, S, T, V, None)

    # --- cross-frame ERIs
    keys = list(frames)
    for a_i, ka in enumerate(keys):
        for kb in keys[a_i + 1:]:
            src, tgt = frames[ka], frames[kb]
            mm = min(mmax, lmax, src.grid.n_phi // 2 - 1)
            G[(ka, kb)] = _cross_coulomb(src, proj[ka], tgt, None, lmax, mm)
            if verbose:
                print(f"  cross {ka}->{kb} ({time.time()-t0:.0f}s)", flush=True)
        # Free per-source cached Neumann tables as soon as source frame ka finishes
        frames[ka]._src_prep.clear()

    # --- assemble ERI tensor
    pos = {key: {p: r for r, p in enumerate(frames[key].pairs)} for key in keys}
    eri = np.zeros((nao, nao, nao, nao))
    for (ka, kb), blk in G.items():
        for (m, n), r in pos[ka].items():
            for (l, s), c in pos[kb].items():
                v = blk[r, c]
                for p, q in ((m, n), (n, m)):
                    for x, y in ((l, s), (s, l)):
                        eri[p, q, x, y] = v
                        eri[x, y, p, q] = v
    return MolecularAOIntegrals(basis, atom_of, charges, coords, S, T, V, eri)


# Convenience alias matching multicenter naming in phase documentation
multicenter_ao_integrals = molecular_ao_integrals


# ---------------------------------------------------------------------------
# Stewart (1970) L2-optimal STO-KG analytic Gaussian representation
# ---------------------------------------------------------------------------

_STEWART_CACHE: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

# Precomputed IEEE-754 L2-optimal Stewart (1970) expansions for standard shells
# (1 <= n <= 4, 0 <= l < n, K in {3, 4, 6, 8}) obtained via reduced-QR Variable
# Projection with exact Golub-Pereyra analytical Jacobians. Tabulating standard
# shells eliminates BLAS/libm optimizer path differences across CPU/OS targets.
_STEWART_TABULATED: Dict[Tuple[int, int, int], Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    (1, 0, 3): ((
        0.10981750937567349, 0.40577114977042816, 2.2276605315094145,
    ), (
        0.4446345358647228, 0.5353281449100443, 0.1543289709041496,
    )),
    (1, 0, 4): ((
        0.08801862689933045, 0.26520340602638665, 0.9546182537112489, 5.216844367941977,
    ), (
        0.2916254345911361, 0.5328461137432163, 0.2601413595512105, 0.05675242275026748,
    )),
    (1, 0, 6): ((
        0.06510954017450822, 0.1580884174292812, 0.4070989062671859, 1.185056548374838, 4.2359156624714185, 23.103032311158298,
    ), (
        0.1303340880916898, 0.4164915341664037, 0.370562796993462, 0.16853830128607106, 0.04936149134564872, 0.009163595896956431,
    )),
    (1, 0, 8): ((
        0.052940633964914385, 0.11411094479798387, 0.2509528565520742, 0.586147510985127, 1.4960712948547796, 4.3439479444429585, 15.512965132620051, 84.5781729759865,
    ), (
        0.06159114936437505, 0.28926575960683387, 0.3777167805190561, 0.2522578363401453, 0.11338306948968166, 0.038690665466409285, 0.010166357287909876, 0.0018237083243798473,
    )),
    (2, 0, 3): ((
        0.060183322663161794, 0.1567622102782533, 2.58157840777903,
    ), (
        0.4581786282787323, 0.5960385405112001, -0.05994474927158796,
    )),
    (2, 0, 4): ((
        0.06125744534648636, 0.16072806881807397, 2.0002431021959555, 11.615255245023233,
    ), (
        0.4770079979788344, 0.5805587173159834, -0.054720525241105884, -0.011984117649004858,
    )),
    (2, 0, 6): ((
        0.04416183980553907, 0.09260298407584037, 0.20403357305411823, 1.4267860450396308, 5.077140575967911, 27.684961864731452,
    ), (
        0.1712994701052178, 0.5621061303452498, 0.33462711679484924, -0.05150303323517754, -0.020670241581938226, -0.0041512778997159945,
    )),
    (2, 0, 8): ((
        0.03406083284242161, 0.06279711939868601, 0.11723920919431066, 0.23151673012540894, 1.2207232966013382, 3.485333415492766, 12.399908781636379, 67.58364892507242,
    ), (
        0.04955008606839366, 0.3242061704275561, 0.47043676617443647, 0.22755540539922525, -0.046622190179446896, -0.024669511974868854, -0.007416931909927064, -0.0013823721877124738,
    )),
    (2, 1, 3): ((
        0.08009805817069672, 0.23591945362627753, 0.9192379187370487,
    ), (
        0.4223071823164882, 0.5661708834536082, 0.1623948511018804,
    )),
    (2, 1, 4): ((
        0.06543927105531522, 0.16437186357187314, 0.4662622290365279, 1.7982610237345602,
    ), (
        0.26323149664542056, 0.5517873114175589, 0.2857455479016867, 0.0571317010573523,
    )),
    (2, 1, 6): ((
        0.0494822019322023, 0.10466559897495263, 0.22889327930440878, 0.5475665419318311, 1.5303296979306502, 5.868286224240664,
    ), (
        0.10518552437257724, 0.4012362944982654, 0.40498631574619465, 0.1898399993036839, 0.051441045132676826, 0.007924232973801085,
    )),
    (2, 1, 8): ((
        0.04075185507877051, 0.0782823327373878, 0.1510814600018058, 0.30413323014721766, 0.6546898063059168, 1.5563682925216522, 4.337105238364374, 16.607711489600288,
    ), (
        0.04436024510940972, 0.25541953008832713, 0.3930840563497997, 0.28719719137414657, 0.12949517632858262, 0.04083923617056748, 0.009220135731774373, 0.0013183711220773693,
    )),
    (3, 0, 3): ((
        0.0326952912912096, 0.069244214117717, 0.5641487705722992,
    ), (
        0.22618420265758674, 0.86127616070862, -0.178257797394638,
    )),
    (3, 0, 4): ((
        0.037605450689980335, 0.0764332087379857, 0.42624974894195966, 1.5132655717442958,
    ), (
        0.35896273345726465, 0.7518511179816038, -0.17245169561339954, -0.03295496412498451,
    )),
    (3, 0, 6): ((
        0.02724741123315423, 0.047973737796886164, 0.08636686952418687, 0.35933497914549445, 0.9200611478967873, 3.2730320438146725,
    ), (
        0.07223633359761061, 0.5015350980563255, 0.5534527716221308, -0.15878560952220375, -0.05639325664728753, -0.006775596547632846,
    )),
    (3, 0, 8): ((
        0.017612038553957748, 0.031740586759737004, 0.05330766286756541, 0.09174551497417839, 0.32761430876978953, 0.7184440644860712, 1.857760769430785, 6.631277782385126,
    ), (
        0.002991047167720999, 0.1398695313600235, 0.5301379973045215, 0.4617266797555186, -0.1442887146792656, -0.06886044681722286, -0.014880103372724376, -0.0014784875550403922,
    )),
    (3, 1, 3): ((
        0.05739585034658854, 0.148935959074114, 2.692880350485527,
    ), (
        0.5450015133787047, 0.5218564273415661, -0.010619457856170033,
    )),
    (3, 1, 4): ((
        0.04184253873061267, 0.08655487965439311, 0.19150757239562113, 1.8531802271450146,
    ), (
        0.2144986534090308, 0.5846750878760927, 0.2755177570474164, -0.014342493953594531,
    )),
    (3, 1, 6): ((
        0.03315424284658269, 0.06076408936380016, 0.11317418571511623, 0.2248434863164828, 1.3407869206812242, 5.077973416001455,
    ), (
        0.07411456453822861, 0.3908813091496372, 0.4485358225548301, 0.1639395738215564, -0.01419488334839527, -0.0033299299874387975,
    )),
    (3, 1, 8): ((
        0.02714307087487428, 0.04584499471863949, 0.07720515855881102, 0.13438004741769877, 0.24802424869302694, 1.143714803211496, 3.140645187937419, 11.99470214981546,
    ), (
        0.021524700866833908, 0.19584134776771142, 0.41320747398774305, 0.3351923910985532, 0.11296803324289514, -0.013215027736219454, -0.004843452896069824, -0.0008104714875903286,
    )),
    (3, 2, 3): ((
        0.06386630049560549, 0.1639595886718329, 0.5229112272385814,
    ), (
        0.40567795619889385, 0.5847984803283809, 0.1686596035732886,
    )),
    (3, 2, 4): ((
        0.05286755864247115, 0.11875688798526582, 0.2920461074026051, 0.918584657281425,
    ), (
        0.24324232692261394, 0.5601358025621775, 0.30455813890945094, 0.057990578675227986,
    )),
    (3, 2, 6): ((
        0.04058484414837671, 0.07877734872590139, 0.1559114500031202, 0.33113275893441135, 0.7981488148262914, 2.488297030705572,
    ), (
        0.08902828052762414, 0.38431002987490026, 0.4266269064120536, 0.20721390737554496, 0.053867990154938164, 0.00728382746064413,
    )),
    (3, 2, 8): ((
        0.03371880108152618, 0.0602497980345211, 0.10728071383111257, 0.19714706031306553, 0.3823973843870193, 0.8047659288456942, 1.930668359075428, 6.003640875775423,
    ), (
        0.03426782922189298, 0.2279298877143574, 0.3963177272687814, 0.31285146373566786, 0.1438326240097824, 0.0434715711034384, 0.008839808231554683, 0.0010633977400070413,
    )),
    (4, 0, 3): ((
        0.021952946804967077, 0.04448178023974761, 0.22679387522780012,
    ), (
        0.12566617071542063, 1.0567446646117935, -0.334904832538419,
    )),
    (4, 0, 4): ((
        0.028290666007355716, 0.05081097451770038, 0.1663217175662325, 0.3242212829898812,
    ), (
        0.35178112076265844, 0.8909873786315412, -0.2845426860824948, -0.11206828260006228,
    )),
    (4, 0, 6): ((
        0.018740931598930834, 0.031634003192742524, 0.05277666505396369, 0.17179054849979344, 0.3605788797788711, 3.232838649697535,
    ), (
        0.024871792911316484, 0.4389248040003435, 0.7812787295873841, -0.31306273106061167, -0.08666390080724813, 0.0013748174858108013,
    )),
    (4, 0, 8): ((
        0.021845745237506077, 0.03522483640476271, 0.056354436562464076, 0.15280354341301974, 0.2592388971481135, 0.45762624122957507, 2.2119133556027504, 7.708228329307841,
    ), (
        0.07201343427485446, 0.5393064953309111, 0.6536043759085384, -0.2585616397143177, -0.13096832812939435, -0.030549205379813944, 0.001639828007215354, 0.0002512987333964065,
    )),
    (4, 1, 3): ((
        0.036533409209879936, 0.07430216915591793, 0.48596922250698904,
    ), (
        0.3932639490215395, 0.660417223844277, -0.061478234064791096,
    )),
    (4, 1, 4): ((
        0.03706272180613458, 0.0755315605673706, 0.43276193188205886, 1.49260798867507,
    ), (
        0.4117923811627317, 0.6451518205602921, -0.060133109103116936, -0.006035216188448785,
    )),
    (4, 1, 6): ((
        0.028169297788041305, 0.049582483230893884, 0.08847434509639682, 0.34155413976237387, 0.7960947971265062, 2.389722722042276,
    ), (
        0.12049704793983484, 0.5433958179284214, 0.4053115574817401, -0.05958513407907496, -0.016574649376753094, -0.0016659134281219038,
    )),
    (4, 1, 8): ((
        0.022775384849123954, 0.036798267425349585, 0.05904965148524065, 0.0970892878422029, 0.3044272920595265, 0.6071115156637771, 1.3856105644941037, 4.110392493106068,
    ), (
        0.029356529426673026, 0.26633792803308487, 0.4979813656716958, 0.28067797424367685, -0.0549136558266306, -0.023137610578580475, -0.004510340473002624, -0.00040175855212913966,
    )),
    (4, 2, 3): ((
        0.03949855551951926, 0.08040647351616798, 0.177771721936635,
    ), (
        0.2595768928142991, 0.6042409176760274, 0.23085527165580383,
    )),
    (4, 2, 4): ((
        0.040006349411381974, 0.08197240871290792, 0.18234612754019322, 1.995825439319509,
    ), (
        0.27178112345911326, 0.6058047352817892, 0.21770958880221203, -0.0028167025985190055,
    )),
    (4, 2, 6): ((
        0.032326288822916126, 0.05904190360618531, 0.11014679416268625, 0.22095930249771165, 1.3416482979839837, 4.634239438628019,
    ), (
        0.10812501885302205, 0.46216725089204536, 0.4159646940076226, 0.11086704859532559, -0.0035667778874502, -0.00047498428414763393,
    )),
    (4, 2, 8): ((
        0.021225734703640024, 0.033572783594106696, 0.052665144260788624, 0.08450863135404821, 0.1415253002147737, 0.253087380072861, 1.1554636375766565, 3.547112984170108,
    ), (
        0.005939904109273312, 0.09147516640465983, 0.30954883321492926, 0.39641374068405155, 0.2335676109135619, 0.060792321841760845, -0.0038050013093708602, -0.0007724202796404869,
    )),
    (4, 3, 3): ((
        0.05349995700829912, 0.12493805291169041, 0.3483826932039481,
    ), (
        0.39293955707528944, 0.5973380643230946, 0.17378567131864345,
    )),
    (4, 3, 4): ((
        0.04473508827473985, 0.09298346810725458, 0.2074585797018585, 0.56916701392241,
    ), (
        0.22847964934988, 0.5639423877251972, 0.3191828994188242, 0.05902730760650064,
    )),
    (4, 3, 6): ((
        0.03474556653651223, 0.06350097123209685, 0.11731468027986315, 0.22965650357661374, 0.5004907204175262, 1.3577180150485308,
    ), (
        0.07787514290313483, 0.36881125795144115, 0.4411388893440462, 0.2217065833706896, 0.05634263914460299, 0.0069302346796564175,
    )),
    (4, 3, 8): ((
        0.029063702736375048, 0.04935014803641281, 0.08309497019744257, 0.14339654330265444, 0.2589021599374259, 0.5011594666502731, 1.0854414333734883, 2.9339714049268384,
    ), (
        0.0277873509102484, 0.20618124526796372, 0.39428730221476416, 0.33230877563814315, 0.1565553076734799, 0.04623636766932739, 0.00872579213308278, 0.0009172182028933367,
    )),
}


def _compute_stewart_sto_varpro(n_i: int, l_i: int, k_i: int) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the Stewart (1970) L2 GTO expansion via bounded log-ratio Variable Projection.

    Parameterizes exponents strictly in increasing order via ``u[0] = log(alpha_0)`` and
    log-spacings ``u[j] = log(alpha_j / alpha_{j-1}) >= log(r_min)``, guaranteeing
    non-coalescing exponents, well-conditioned contraction coefficients (``max|c| ~ O(1)``),
    and deterministic cross-platform convergence for high primitive counts (``k <= 20+``).
    Uses mapped Gauss-Legendre radial quadrature (``r = 4 t^2 / (1-t)^2``) so both
    nuclear cusps and diffuse tails are resolved without floating-point cancellation.
    """
    from numpy.polynomial.legendre import leggauss
    from scipy.optimize import least_squares

    x_gl, w_gl = leggauss(220)
    t_gl = 0.5 * (x_gl + 1.0)
    wt_gl = 0.5 * w_gl
    r_gl = 4.0 * (t_gl ** 2) / ((1.0 - t_gl) ** 2)
    dr_gl = wt_gl * (8.0 * t_gl / ((1.0 - t_gl) ** 3))
    sqrt_w = np.sqrt(dr_gl) * r_gl
    r2 = r_gl ** 2

    sto_norm = (2.0 ** (n_i + 0.5)) / math.sqrt(math.factorial(2 * n_i))
    y = sqrt_w * sto_norm * (r_gl ** (n_i - 1)) * np.exp(-r_gl)
    gto_pref = math.sqrt(2.0 / math.gamma(l_i + 1.5))

    def _u_to_loga(u: np.ndarray) -> np.ndarray:
        out = np.empty(k_i, dtype=float)
        out[0] = u[0]
        if k_i > 1:
            out[1:] = u[0] + np.cumsum(u[1:])
        return out

    def _eval_A(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        log_a = np.clip(_u_to_loga(u), -20.0, 20.0)
        a = np.exp(log_a)
        nrm_g = gto_pref * ((2.0 * a) ** (0.5 * l_i + 0.75))
        arg = -r2[:, None] * a[None, :]
        A = (sqrt_w * (r_gl ** l_i))[:, None] * np.exp(np.clip(arg, -700.0, 0.0)) * nrm_g[None, :]
        return a, A

    def _res(u: np.ndarray) -> np.ndarray:
        _, A = _eval_A(u)
        Q, _ = np.linalg.qr(A, mode="reduced")
        return Q @ (Q.T @ y) - y

    min_gap = math.log(1.38 if k_i <= 12 else 1.28)
    lb = np.full(k_i, min_gap, dtype=float)
    ub = np.full(k_i, math.log(8.0), dtype=float)
    lb[0] = math.log(1e-4)
    ub[0] = math.log(2.0)

    starts_range = (
        (0.03 / max(n_i, 1), 80.0 / max(n_i, 1)),
        (0.015 / max(n_i * n_i, 1), 3000.0 if l_i == 0 else 400.0),
    )
    best: Optional[Tuple[float, np.ndarray, np.ndarray]] = None
    for a_lo, a_hi in starts_range:
        if k_i > 1:
            gaps = np.full(k_i - 1, max(min_gap + 0.05, math.log(a_hi / a_lo) / (k_i - 1)), dtype=float)
            gaps = np.clip(gaps, lb[1:], ub[1:])
            u0 = np.concatenate([[np.clip(math.log(a_lo), lb[0], ub[0])], gaps])
        else:
            u0 = np.array([np.clip(math.log(a_lo), lb[0], ub[0])], dtype=float)

        sol = least_squares(
            _res, u0, bounds=(lb, ub), method="trf",
            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400,
        )
        a_cand, A_cand = _eval_A(sol.x)
        Q_cand, R_cand = np.linalg.qr(A_cand, mode="reduced")
        c_cand = np.ascontiguousarray(np.linalg.solve(R_cand, Q_cand.T @ y), dtype=float)
        G_cand = (2.0 * np.sqrt(np.outer(a_cand, a_cand)) / (a_cand[:, None] + a_cand[None, :])) ** (l_i + 1.5)
        c_cand /= math.sqrt(max(float(c_cand @ G_cand @ c_cand), 1e-30))
        l2_err = float(np.sum(sol.fun ** 2))
        if best is None or l2_err < best[0]:
            best = (l2_err, np.ascontiguousarray(a_cand, dtype=float), c_cand)

    return best[1], best[2]


def stewart_sto_expansion(n: int, l: int, n_prim: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit-exponent (``zeta=1.0``) Stewart L2-optimal GTO expansion ``(exponents, coeffs)``.

    Minimizes the least-squares orbital residual

    .. math::
        1 - \\langle R_n | \\chi_{\\text{GTO}} \\rangle^2
        = 1 - \\mathbf{b}(\\boldsymbol{\\alpha})^T
              \\mathbf{G}(\\boldsymbol{\\alpha})^{-1}
              \\mathbf{b}(\\boldsymbol{\\alpha})

    in :math:`L^2(\\mathbb{R}^3)` with respect to :math:`\\log \\boldsymbol{\\alpha}`
    (R. F. Stewart, *J. Chem. Phys.* **52**, 431–438 (1970)).  For any physical STO
    exponent ``zeta``, scale exponents as ``zeta**2 * exponents``.
    """
    key = (int(n), int(l), int(n_prim))
    n_i, l_i, k_i = key
    if n_i < 1 or l_i < 0 or l_i >= n_i or k_i < 1:
        raise ValueError(f"Invalid STO parameters for Stewart expansion: n={n_i}, l={l_i}, n_prim={k_i}")

    if key in _STEWART_CACHE:
        return _STEWART_CACHE[key]

    tab = _STEWART_TABULATED.get(key)
    if tab is not None:
        a_opt = np.ascontiguousarray(tab[0], dtype=float)
        c_opt = np.ascontiguousarray(tab[1], dtype=float)
    else:
        a_opt, c_opt = _compute_stewart_sto_varpro(n_i, l_i, k_i)

    _STEWART_CACHE[key] = (a_opt, c_opt)
    return a_opt, c_opt


@dataclass
class PySCFSTOContext:
    """Mappings between PySCF spherical-harmonic AO integrals and PHATPSY real-STO order."""

    mol: Any
    ao_map: np.ndarray             # Shape (nao_pyscf, nao_phatpsy); O_ph = ao_map.T @ O_py @ ao_map
    charges: np.ndarray
    coords: np.ndarray
    is_perm: bool
    perm_idx: Optional[np.ndarray] = None
    perm_scale: Optional[np.ndarray] = None
    fixed_atom_indices: Optional[Tuple[int, ...]] = None
    _eri_s8: Optional[np.ndarray] = field(default=None, repr=False)
    _last_jk_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default=None, repr=False)
    _eri_L_cache: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _eri_L_cache_hits: int = field(default=0, repr=False)
    _eri_L_cache_misses: int = field(default=0, repr=False)
    _direct_jk_incr_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = field(
        default_factory=dict, repr=False
    )

    def close(self) -> None:
        """Release any cached back-projected memmap ERI store owned by this context."""
        self._direct_jk_incr_cache.clear()
        cache = self._eri_L_cache
        self._eri_L_cache = None
        if isinstance(cache, dict):
            store = cache.get("eri_store")
            if store is not None and hasattr(store, "close"):
                store.close()


# Single-entry module cache for fixed-substrate 8-fold symmetric ERI tensor: (key, eri_s8_fixed)
_FIXED_SUBSTRATE_S8_CACHE: Optional[Tuple[Any, np.ndarray]] = None


def _fixed_substrate_cache_key(mol: Any, fixed_sorted: Tuple[int, ...]) -> Any:
    items = []
    for ia in fixed_sorted:
        lbl, xyz = mol._atom[ia]
        bas_spec = mol._basis[lbl]
        bas_key = tuple(
            (int(sh[0]), tuple(tuple(float(v) for v in prim) for prim in sh[1:]))
            for sh in bas_spec
        )
        items.append((float(mol.atom_charge(ia)), tuple(float(c) for c in xyz), bas_key))
    return tuple(items)


def _partition_mol_shell_blocks(
    mol: Any,
    fixed_set: set,
    max_compact_shells: int = 7,
    diffuse_exp_cutoff: float = 0.35,
) -> Tuple[List[Tuple[int, int]], List[bool]]:
    """Group shell indices into blocks keeping fixed/moving sets and diffuse shells separate."""
    if fixed_set:
        aosl = mol.aoslice_by_atom()
        blocks = []
        block_is_fixed = []
        for ia in range(int(mol.natm)):
            sh0, sh1 = int(aosl[ia, 0]), int(aosl[ia, 1])
            if sh1 > sh0:
                blocks.append((sh0, sh1))
                block_is_fixed.append(ia in fixed_set)
        return blocks, block_is_fixed

    nbas = int(mol.nbas)
    blocks: List[Tuple[int, int]] = []
    block_is_fixed: List[bool] = []
    sh = 0
    while sh < nbas:
        sh_atom = int(mol.bas_atom(sh))
        is_fix = sh_atom in fixed_set
        is_diff = bool(np.min(mol.bas_exp(sh)) < diffuse_exp_cutoff)
        if is_diff:
            blocks.append((sh, sh + 1))
            block_is_fixed.append(is_fix)
            sh += 1
            continue
        sh_end = sh + 1
        while (
            sh_end < nbas
            and (sh_end - sh) < max_compact_shells
            and (int(mol.bas_atom(sh_end)) in fixed_set) == is_fix
            and not bool(np.min(mol.bas_exp(sh_end)) < diffuse_exp_cutoff)
        ):
            sh_end += 1
        blocks.append((sh, sh_end))
        block_is_fixed.append(is_fix)
        sh = sh_end
    return blocks, block_is_fixed


def build_pyscf_eri_s8_parallel(
    mol: Any,
    fixed_atom_indices: Optional[Sequence[int]] = None,
    max_workers: Optional[int] = None,
    schwarz_tol: float = 1e-14,
) -> np.ndarray:
    """Build exact 8-fold symmetric ERI array matching ``mol.intor("int2e", aosym="s8")``.

    Evaluates canonical shell-block quartets in parallel using GIL-releasing ``mol.intor``
    calls, writing strictly disjoint canonical elements with deterministic Schwarts
    prescreening, and reuses the cached fixed-substrate ``(F, F | F, F)`` subtensor
    when ``fixed_atom_indices`` are unchanged.
    """
    global _FIXED_SUBSTRATE_S8_CACHE
    from pyscf import gto
    from pyscf.scf import _vhf

    nao = int(mol.nao_nr())
    nbas = int(mol.nbas)
    n_pair = nao * (nao + 1) // 2
    n_s8 = n_pair * (n_pair + 1) // 2
    if nbas == 0 or nao == 0:
        return np.zeros(n_s8, dtype=float)

    workers = int(max_workers or min(os.cpu_count() or 4, 12))
    fixed_sorted = tuple(sorted({int(ia) for ia in (fixed_atom_indices or ()) if 0 <= int(ia) < int(mol.natm)}))
    fixed_set = set(fixed_sorted) if len(fixed_sorted) > 0 and nao <= 220 else set()

    eri_s8 = np.zeros(n_s8, dtype=float)
    use_fixed_cache = False
    if fixed_set:
        key = _fixed_substrate_cache_key(mol, fixed_sorted)
        cached = _FIXED_SUBSTRATE_S8_CACHE
        if cached is not None and cached[0] == key:
            eri_s8_fixed = cached[1]
        else:
            atoms_f = [mol._atom[ia] for ia in fixed_sorted]
            basis_f = {mol._atom[ia][0]: mol._basis[mol._atom[ia][0]] for ia in fixed_sorted}
            mol_fixed = gto.Mole(
                atom=atoms_f,
                basis=basis_f,
                unit="Bohr",
                cart=bool(mol.cart),
                spin=sum(int(round(mol.atom_charge(ia))) for ia in fixed_sorted) % 2,
                verbose=0,
            )
            mol_fixed.build(dump_input=False, parse_arg=False)
            eri_s8_fixed = build_pyscf_eri_s8_parallel(mol_fixed, fixed_atom_indices=None, max_workers=workers)
            eri_s8_fixed.setflags(write=False)
            _FIXED_SUBSTRATE_S8_CACHE = (key, eri_s8_fixed)

        if len(fixed_sorted) == int(mol.natm):
            return np.array(eri_s8_fixed, dtype=float, copy=True)

        # Scatter fixed-substrate (F, F | F, F) subtensor into full eri_s8 in bounded chunks
        ao_slices = mol.aoslice_by_atom()
        fixed_ao = np.concatenate([np.arange(int(ao_slices[ia, 2]), int(ao_slices[ia, 3])) for ia in fixed_sorted])
        trf, tcf = np.tril_indices(fixed_ao.size)
        p_g = fixed_ao[trf]
        q_g = fixed_ao[tcf]
        pq_map = p_g * (p_g + 1) // 2 + q_g
        row_chunk = 512
        off = 0
        n_pf = pq_map.size
        for r0_f in range(0, n_pf, row_chunk):
            r1_f = min(r0_f + row_chunk, n_pf)
            uv_parts = []
            len_chunk = 0
            for i_f in range(r0_f, r1_f):
                pqi = int(pq_map[i_f])
                uv_parts.append(pqi * (pqi + 1) // 2 + pq_map[: i_f + 1])
                len_chunk += i_f + 1
            uv_all = np.concatenate(uv_parts)
            eri_s8[uv_all] = eri_s8_fixed[off : off + len_chunk]
            off += len_chunk
        use_fixed_cache = True

    ao_loc = mol.ao_loc_nr()
    vhfopt = _vhf.VHFOpt(mol, "int2e", "CVHFnrs8_prescreen", "CVHFsetnr_direct_scf", "CVHFsetnr_direct_scf_dm")
    q_cond = np.asarray(vhfopt.q_cond, dtype=float)

    blocks, block_is_fixed = _partition_mol_shell_blocks(mol, fixed_set)
    nblk = len(blocks)
    q_blk = np.array(
        [
            [
                float(np.max(q_cond[blocks[i][0] : blocks[i][1], blocks[j][0] : blocks[j][1]]))
                for j in range(nblk)
            ]
            for i in range(nblk)
        ],
        dtype=float,
    )

    block_pairs = [(bp, bq) for bp in range(nblk) for bq in range(bp + 1)]
    quartets: List[Tuple[int, int, int, int]] = []
    for idx_i, (bp, bq) in enumerate(block_pairs):
        q_ij = q_blk[bp, bq]
        if q_ij * float(q_blk.max()) < schwarz_tol:
            continue
        fix_ij = use_fixed_cache and block_is_fixed[bp] and block_is_fixed[bq]
        for idx_j in range(idx_i + 1):
            br, bs = block_pairs[idx_j]
            if fix_ij and block_is_fixed[br] and block_is_fixed[bs]:
                continue
            if q_ij * q_blk[br, bs] < schwarz_tol:
                continue
            quartets.append((bp, bq, br, bs))

    def _compute_quartet(q: Tuple[int, int, int, int]) -> None:
        bp, bq, br, bs = q
        sp0, sp1 = blocks[bp]
        sq0, sq1 = blocks[bq]
        sr0, sr1 = blocks[br]
        ss0, ss1 = blocks[bs]
        p0, p1 = int(ao_loc[sp0]), int(ao_loc[sp1])
        q0, q1 = int(ao_loc[sq0]), int(ao_loc[sq1])
        r0, r1 = int(ao_loc[sr0]), int(ao_loc[sr1])
        s0, s1 = int(ao_loc[ss0]), int(ao_loc[ss1])
        raw = mol.intor("int2e", aosym="s1", shls_slice=(sp0, sp1, sq0, sq1, sr0, sr1, ss0, ss1))
        np_c, nq_c, nr_c, ns_c = raw.shape
        pp = np.arange(p0, p1)[:, None]
        qq = np.arange(q0, q1)[None, :]
        pq = pp * (pp + 1) // 2 + qq
        if bp == bq:
            ij_r, ij_c = np.where(pp >= qq)
            pq_flat = pq[ij_r, ij_c]
            raw_ij = raw[ij_r, ij_c, :, :]
        else:
            pq_flat = pq.ravel()
            raw_ij = raw.reshape(np_c * nq_c, nr_c, ns_c)
        rr = np.arange(r0, r1)[:, None]
        ss = np.arange(s0, s1)[None, :]
        rs = rr * (rr + 1) // 2 + ss
        if br == bs:
            kl_r, kl_c = np.where(rr >= ss)
            rs_flat = rs[kl_r, kl_c]
            raw_ijkl = raw_ij[:, kl_r, kl_c]
        else:
            rs_flat = rs.ravel()
            raw_ijkl = raw_ij.reshape(raw_ij.shape[0], nr_c * ns_c)
        if (bp, bq) == (br, bs):
            ii, jj = np.where(pq_flat[:, None] >= rs_flat[None, :])
            uv = pq_flat[ii] * (pq_flat[ii] + 1) // 2 + rs_flat[jj]
            eri_s8[uv] = raw_ijkl[ii, jj]
        elif bp == br:
            hi = np.maximum(pq_flat[:, None], rs_flat[None, :])
            lo = np.minimum(pq_flat[:, None], rs_flat[None, :])
            uv = (hi * (hi + 1) // 2 + lo).ravel()
            eri_s8[uv] = raw_ijkl.ravel()
        else:
            uv = (pq_flat[:, None] * (pq_flat[:, None] + 1) // 2 + rs_flat[None, :]).ravel()
            eri_s8[uv] = raw_ijkl.ravel()

    if quartets:
        if workers <= 1 or len(quartets) < 8:
            for q in quartets:
                _compute_quartet(q)
        else:
            n_batches = min(len(quartets), workers * 4)
            batches = [quartets[k::n_batches] for k in range(n_batches)]

            def _run_quartet_batch(batch: List[Tuple[int, int, int, int]]) -> None:
                for q in batch:
                    _compute_quartet(q)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                for _ in ex.map(_run_quartet_batch, batches):
                    pass
    return eri_s8


def _symmetrize_s4_inplace(arr: np.ndarray, tile: int = 1024) -> None:
    """Symmetrize an ``(n_pair, n_pair)`` matrix in-place without allocating a full copy."""
    n_p = int(arr.shape[0])
    t = max(1, int(tile))
    for i0 in range(0, n_p, t):
        i1 = min(i0 + t, n_p)
        dblk = np.asarray(arr[i0:i1, i0:i1], dtype=float)
        arr[i0:i1, i0:i1] = 0.5 * (dblk + dblk.T)
        for j0 in range(i1, n_p, t):
            j1 = min(j0 + t, n_p)
            a_blk = np.asarray(arr[i0:i1, j0:j1], dtype=float)
            b_blk = np.asarray(arr[j0:j1, i0:i1], dtype=float)
            sym = 0.5 * (a_blk + b_blk.T)
            arr[i0:i1, j0:j1] = sym
            arr[j0:j1, i0:i1] = sym.T
    if isinstance(arr, np.memmap):
        arr.flush()


def _pyscf_jk_and_ao2mo_direct_parallel(
    mol: Any,
    D_py: np.ndarray,
    mo_L_py: Optional[np.ndarray] = None,
    max_workers: Optional[int] = None,
    *,
    eri_s4_out: Optional[np.ndarray] = None,
    compute_jk: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Single-pass memory-bounded parallel ``(J, K)`` and optional 4-quarter ``ao2mo`` ``s4`` contraction.

    Used when ``nao_py > 220`` (e.g., ``DZ`` on embedded ``Ni13 + NO``) or when populating
    an out-of-core ``memmap`` ``s4`` buffer via ``eri_s4_out`` so no giant ``s8`` or dense
    4-index tensor is allocated, while evaluating GIL-releasing shell-pair blocks in
    parallel with Schwarz prescreening and reducing results in deterministic canonical order.
    """
    from pyscf.scf import _vhf

    nao = int(mol.nao_nr())
    nbas = int(mol.nbas)
    ao_loc = mol.ao_loc_nr()
    tril_r, tril_c = np.tril_indices(nao)

    if compute_jk:
        D_sym = 0.5 * (np.asarray(D_py, dtype=float) + np.asarray(D_py, dtype=float).T)
        D_tril_w = D_sym[tril_r, tril_c] * np.where(tril_r == tril_c, 1.0, 2.0)
    else:
        D_sym = np.zeros((0, 0), dtype=float)
        D_tril_w = np.zeros(0, dtype=float)

    has_mo = mo_L_py is not None
    if has_mo:
        L_py = np.ascontiguousarray(mo_L_py, dtype=float)
        n_A = int(L_py.shape[1])
        tril_a_r, tril_a_c = np.tril_indices(n_A)
        n_A_pair = int(tril_a_r.size)
        if eri_s4_out is not None:
            if eri_s4_out.shape != (n_A_pair, n_A_pair):
                raise ValueError(
                    f"eri_s4_out shape {eri_s4_out.shape} != expected {(n_A_pair, n_A_pair)}"
                )
            eri_s4_L = eri_s4_out
            eri_s4_L.fill(0.0)
        else:
            eri_s4_L = np.zeros((n_A_pair, n_A_pair), dtype=float)
        rows_by_b = [
            np.array([a * (a + 1) // 2 + b for a in range(b, n_A)], dtype=np.int64)
            for b in range(n_A)
        ]
    else:
        L_py = None
        n_A = 0
        tril_a_r = np.zeros(0, dtype=int)
        tril_a_c = np.zeros(0, dtype=int)
        n_A_pair = 0
        eri_s4_L = None
        rows_by_b = []

    # Build AO-bounded shell blocks (<= 6 AOs for nao > 300, else <= 9) to bound worker scratch
    max_ao_blk = 6 if nao > 300 else 9
    blocks: List[Tuple[int, int]] = []
    sh = 0
    while sh < nbas:
        sh_end = sh + 1
        while sh_end < nbas and (int(ao_loc[sh_end + 1]) - int(ao_loc[sh])) <= max_ao_blk:
            sh_end += 1
        blocks.append((sh, sh_end))
        sh = sh_end

    nblk = len(blocks)
    default_cap = 12 if nao > 300 else 8
    workers = int(max_workers or min(os.cpu_count() or 4, default_cap))

    if nbas > 0 and nblk > 0:
        vhfopt = _vhf.VHFOpt(
            mol,
            "int2e",
            "CVHFnrs8_prescreen",
            "CVHFsetnr_direct_scf",
            "CVHFsetnr_direct_scf_dm",
        )
        q_cond = np.asarray(vhfopt.q_cond, dtype=float)
        q_max = float(np.max(q_cond)) if q_cond.size > 0 else 0.0
        q_blk = np.array(
            [
                [
                    float(
                        np.max(
                            q_cond[
                                blocks[i][0] : blocks[i][1],
                                blocks[j][0] : blocks[j][1],
                            ]
                        )
                    )
                    for j in range(nblk)
                ]
                for i in range(nblk)
            ],
            dtype=float,
        )
    else:
        q_max = 0.0
        q_blk = np.zeros((nblk, nblk), dtype=float)

    def _run_pair(bp: int, bq: int):
        sp0, sp1 = blocks[bp]
        sq0, sq1 = blocks[bq]
        p0, p1 = int(ao_loc[sp0]), int(ao_loc[sp1])
        q0, q1 = int(ao_loc[sq0]), int(ao_loc[sq1])
        np_c, nq_c = p1 - p0, q1 - q0
        raw_s2kl = mol.intor(
            "int2e",
            aosym="s2kl",
            shls_slice=(sp0, sp1, sq0, sq1, 0, nbas, 0, nbas),
        )
        n_pq = np_c * nq_c
        j_blk = None
        if compute_jk:
            raw_2d = raw_s2kl.reshape(n_pq, -1)
            j_blk = (raw_2d @ D_tril_w).reshape(np_c, nq_c)

        buf4 = np.empty((np_c, nq_c, nao, nao), dtype=float)
        raw_3d = raw_s2kl.reshape(n_pq, -1)
        buf4_3d = buf4.reshape(n_pq, nao, nao)
        buf4_3d[:, tril_r, tril_c] = raw_3d
        buf4_3d[:, tril_c, tril_r] = raw_3d

        vk_p = None
        vk_q = None
        if compute_jk:
            vk_p = np.tensordot(buf4, D_sym[q0:q1, :], axes=([1, 3], [0, 1]))
            vk_q = np.tensordot(buf4, D_sym[p0:p1, :], axes=([0, 3], [0, 1])) if bp > bq else None

        m_pqk = None
        if L_py is not None:
            # Quarter 1 + 2 via BLAS dgemm over last two AO axes: sum_{r,s} buf4[pq,r,s] L_py[r,c] L_py[s,d]
            tmp = (buf4.reshape(n_pq * nao, nao) @ L_py).reshape(n_pq, nao, n_A)
            m_cd = np.matmul(L_py.T[None, :, :], tmp)
            m_pqk = np.ascontiguousarray(m_cd[:, tril_a_r, tril_a_c]).reshape(np_c, nq_c, n_A_pair)

        return bp, bq, p0, p1, q0, q1, j_blk, vk_p, vk_q, m_pqk

    vj = np.zeros((nao, nao), dtype=float)
    vk = np.zeros((nao, nao), dtype=float)

    def _accumulate_jk(bp: int, bq: int, p0: int, p1: int, q0: int, q1: int, j_blk, vk_p, vk_q):
        if compute_jk and j_blk is not None:
            vj[p0:p1, q0:q1] = j_blk
            if bp > bq:
                vj[q0:q1, p0:p1] = j_blk.T
            else:
                vj[p0:p1, p0:p1] = 0.5 * (j_blk + j_blk.T)
            vk[p0:p1, :] += vk_p
            if vk_q is not None:
                vk[q0:q1, :] += vk_q

    import sys as _sys_ao
    import time as _time_ao

    _ao_prog_on = os.environ.get("PHATPSY_PROGRESS_LOG") == "1" and nblk >= 10
    _t_ao0 = _time_ao.perf_counter()
    if q_max > 0.0:
        _bqs_by_bp = [[bq for bq in range(bp + 1) if q_blk[bp, bq] * q_max >= 1.0e-14] for bp in range(nblk)]
    else:
        _bqs_by_bp = [list(range(bp + 1)) for bp in range(nblk)]
    _total_pairs = sum(len(x) for x in _bqs_by_bp)
    _done_pairs = 0
    _next_pct = 10.0

    max_in_flight = max(2, workers * 2)
    ex = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for bp in range(nblk):
            bqs = _bqs_by_bp[bp]
            if not bqs:
                continue

            sp0, sp1 = blocks[bp]
            p0, p1 = int(ao_loc[sp0]), int(ao_loc[sp1])
            np_c = p1 - p0
            if L_py is not None:
                Q3_off = np.zeros((np_c, n_A, n_A_pair), dtype=float)
                Q3_diag = np.zeros((np_c, n_A, n_A_pair), dtype=float)
            else:
                Q3_off = None
                Q3_diag = None

            def _accum_bq(res):
                bp_i, bq_i, rp0, rp1, rq0, rq1, j_blk, vk_p, vk_q, m_pqk = res
                _accumulate_jk(bp_i, bq_i, rp0, rp1, rq0, rq1, j_blk, vk_p, vk_q)
                if L_py is not None and m_pqk is not None:
                    Lq_T = L_py[rq0:rq1, :].T
                    target = Q3_off if bq_i < bp_i else Q3_diag
                    for ip in range(np_c):
                        target[ip] += Lq_T @ m_pqk[ip]

            if ex is None or len(bqs) < 2:
                for bq in bqs:
                    _accum_bq(_run_pair(bp, bq))
            else:
                in_flight = deque()
                bq_iter = iter(bqs)
                for _ in range(min(max_in_flight, len(bqs))):
                    in_flight.append(ex.submit(_run_pair, bp, next(bq_iter)))
                while in_flight:
                    fut = in_flight.popleft()
                    try:
                        next_bq = next(bq_iter)
                    except StopIteration:
                        next_bq = None
                    if next_bq is not None:
                        in_flight.append(ex.submit(_run_pair, bp, next_bq))
                    _accum_bq(fut.result())

            if L_py is not None and eri_s4_L is not None:
                # Quarter 4 accumulated once per bp into s4 (memmap-friendly)
                Lp = L_py[p0:p1, :]
                Q3_sum = Q3_off + Q3_diag
                for b in range(n_A):
                    eri_s4_L[rows_by_b[b], :] += Lp[:, b:].T @ Q3_sum[:, b, :]
                for a in range(n_A):
                    r0 = a * (a + 1) // 2
                    eri_s4_L[r0 : r0 + a + 1, :] += Lp[:, : a + 1].T @ Q3_off[:, a, :]
                del Q3_off, Q3_diag, Q3_sum
            _done_pairs += len(bqs)
            if _ao_prog_on and _total_pairs > 0:
                _pct = 100.0 * float(_done_pairs) / float(_total_pairs)
                if _pct >= _next_pct or _done_pairs == _total_pairs:
                    _el = _time_ao.perf_counter() - _t_ao0
                    _eta = _el * (float(_total_pairs - _done_pairs) / max(float(_done_pairs), 1.0))
                    print(
                        f"[ao2mo] {_pct:5.1f}% (bp={bp + 1}/{nblk}, pairs={_done_pairs}/{_total_pairs}, "
                        f"elapsed={_el:.1f}s, eta={_eta:.1f}s)",
                        file=_sys_ao.stderr,
                        flush=True,
                    )
                    while _next_pct <= _pct:
                        _next_pct += 10.0
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    if compute_jk:
        vj = 0.5 * (vj + vj.T)
        vk = 0.5 * (vk + vk.T)
    if eri_s4_L is not None:
        if eri_s4_out is not None:
            _symmetrize_s4_inplace(eri_s4_L)
        else:
            eri_s4_L = 0.5 * (eri_s4_L + eri_s4_L.T)
    return vj, vk, eri_s4_L


def build_pyscf_eri_s4_memmap(
    mol: Any,
    ao_map: np.ndarray,
    store: Any,
    max_workers: Optional[int] = None,
) -> None:
    """Populate a :class:`MemmapERIStore` by streaming ``int2e`` shell-pair blocks."""
    _pyscf_jk_and_ao2mo_direct_parallel(
        mol,
        np.zeros((0, 0), dtype=float),
        mo_L_py=ao_map,
        max_workers=max_workers,
        eri_s4_out=store.s4,
        compute_jk=False,
    )


def pyscf_direct_jk(
    pyscf_ctx: PySCFSTOContext,
    dms_py: np.ndarray,
    *,
    incremental_key: Optional[str] = None,
    max_incr_steps: int = 8,
    max_dd_inf: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(J, K)`` in PySCF AO order via ``scf.hf.get_jk(..., hermi=1)`` with optional incremental ``dD``.

    Uses PySCF's 8-fold symmetric C direct driver with Schwarz ``dm_cond`` screening
    (and single-pass evaluation for stacked ``[D_a, D_b]``), reusing the previous
    ``(D, J, K)`` baseline across small density updates when ``incremental_key`` is given.
    """
    from pyscf import scf

    dms_arr = np.asarray(dms_py, dtype=float)
    cache_map = getattr(pyscf_ctx, "_direct_jk_incr_cache", None)
    if incremental_key is not None and isinstance(cache_map, dict):
        entry = cache_map.get(incremental_key)
        if entry is not None:
            prev_dm, prev_vj, prev_vk, n_incr = entry
            if prev_dm.shape == dms_arr.shape:
                dD = dms_arr - prev_dm
                dd_inf = float(np.max(np.abs(dD)))
                if dd_inf == 0.0:
                    return prev_vj.copy(), prev_vk.copy()
                if dd_inf <= float(max_dd_inf) and int(n_incr) < int(max_incr_steps):
                    dvj, dvk = scf.hf.get_jk(pyscf_ctx.mol, dD, hermi=1)
                    vj = prev_vj + np.asarray(dvj, dtype=float)
                    vk = prev_vk + np.asarray(dvk, dtype=float)
                    cache_map[incremental_key] = (
                        dms_arr.copy(),
                        vj.copy(),
                        vk.copy(),
                        int(n_incr) + 1,
                    )
                    return vj, vk

    vj_raw, vk_raw = scf.hf.get_jk(pyscf_ctx.mol, dms_arr, hermi=1)
    vj = np.asarray(vj_raw, dtype=float)
    vk = np.asarray(vk_raw, dtype=float)
    if incremental_key is not None and isinstance(cache_map, dict):
        cache_map[incremental_key] = (dms_arr.copy(), vj.copy(), vk.copy(), 0)
    return vj, vk


def pyscf_jk_from_ctx(
    pyscf_ctx: PySCFSTOContext,
    dm_ao: np.ndarray,
    max_workers: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(J(dm), K(dm))`` in PHATPSY AO order reusing cached ``s8`` when ``nao_py <= 220``."""
    from pyscf import scf

    dm_arr = np.asarray(dm_ao, dtype=float)
    cache = getattr(pyscf_ctx, "_last_jk_cache", None)
    if cache is not None:
        dm_cached, J_cached, K_cached = cache
        if dm_cached.shape == dm_arr.shape:
            if float(np.max(np.abs(dm_arr - dm_cached))) <= 1.0e-12:
                return J_cached.copy(), K_cached.copy()
            if float(np.max(np.abs(0.5 * dm_arr - dm_cached))) <= 1.0e-12:
                return 2.0 * J_cached, 2.0 * K_cached

    ao_map = pyscf_ctx.ao_map
    dm_py = ao_map @ dm_arr @ ao_map.T
    nao_py = int(ao_map.shape[0])
    if nao_py <= 220:
        eri_s8 = getattr(pyscf_ctx, "_eri_s8", None)
        if eri_s8 is None:
            eri_s8 = build_pyscf_eri_s8_parallel(
                pyscf_ctx.mol,
                fixed_atom_indices=pyscf_ctx.fixed_atom_indices,
                max_workers=max_workers,
            )
            pyscf_ctx._eri_s8 = eri_s8
        vj, vk = scf._vhf.incore(eri_s8, dm_py, 1, 1, 1)
    else:
        vj, vk = scf.hf.get_jk(pyscf_ctx.mol, dm_py, hermi=1)
    J_ao = ao_map.T @ np.asarray(vj, dtype=float) @ ao_map
    K_ao = ao_map.T @ np.asarray(vk, dtype=float) @ ao_map
    J_sym = 0.5 * (J_ao + J_ao.T)
    K_sym = 0.5 * (K_ao + K_ao.T)
    pyscf_ctx._last_jk_cache = (dm_arr.copy(), J_sym.copy(), K_sym.copy())
    return J_sym, K_sym


def sto_ng_ao_integrals(
    atoms: Sequence[Tuple[float, Sequence[float], List[STO]]],
    n_prim: int = 6,
    return_pyscf_context: bool = False,
    build_eri: bool = True,
    eri_storage: str = "memory",
    eri_memory_limit_mb: float = 2048.0,
    scratch_dir: Optional[Union[str, Any]] = None,
) -> Union[MolecularAOIntegrals, Tuple[MolecularAOIntegrals, PySCFSTOContext]]:
    """Analytic multi-center AO integrals via Stewart (1970) ``STO-KG`` expansions in PySCF.

    Every unique radial shell ``(atom_idx, n, l, zeta)`` is represented by a single
    Condon-Shortley-compatible PySCF spherical Gaussian shell (``cart=False``) using
    the L2-optimal exponents and contraction coefficients from :func:`stewart_sto_expansion`.
    Unique shells per atom are sorted by angular momentum ``l`` before ``mol.build()`` so
    PySCF shell indices match ``ao_shell_loc`` regardless of input shell ordering.
    Two-electron integrals are evaluated analytically with 8-fold permutation symmetry
    (``mol.intor("int2e", aosym="s8")`` or direct ``ao2mo`` when ``nao > 90``); passing
    ``build_eri=False`` skips dense 4-index ERI allocation when direct PySCF contractions
    are used downstream.
    """
    from pyscf import ao2mo, gto

    natom = len(atoms)
    charges = np.array([float(a[0]) for a in atoms], dtype=float)
    coords = np.array([np.asarray(a[1], float) for a in atoms], dtype=float)
    basis: List[STO] = []
    atom_of_list: List[int] = []
    for ia, a in enumerate(atoms):
        basis.extend(list(a[2]))
        atom_of_list.extend([ia] * len(a[2]))
    atom_of = np.asarray(atom_of_list, dtype=int)
    nao = len(basis)

    from phatpsy.schema import ATOMIC_NUMBERS

    num_to_sym = {v: k for k, v in ATOMIC_NUMBERS.items()}
    pyscf_atoms: List[List[Any]] = []
    mol_basis_final: Dict[str, Any] = {}
    ao_shell_loc: Dict[int, Tuple[int, int, int, int]] = {}  # ao_idx -> (sh_idx, l, m, atom_idx)

    global_sh_idx = 0
    z_int_sum = 0
    for ia in range(natom):
        z_int = int(round(charges[ia]))
        z_int_sum += z_int
        sym = num_to_sym.get(z_int, "H")
        lbl = f"{sym}@{ia + 1}"
        pyscf_atoms.append([lbl, [float(coords[ia, 0]), float(coords[ia, 1]), float(coords[ia, 2])]])
        # Collect unique shells per atom, then sort by (l, first_seen_pos) so shell order matches PySCF mol.build()
        atom_shell_aos: Dict[Tuple[int, int, float], List[int]] = {}
        first_pos: Dict[Tuple[int, int, float], int] = {}
        shell_sto: Dict[Tuple[int, int, float], STO] = {}
        for pos, ao_idx in enumerate(range(nao)):
            if atom_of[ao_idx] != ia:
                continue
            f = basis[ao_idx]
            sh_key = (int(f.n), int(f.l), round(float(f.zeta), 12))
            if sh_key not in atom_shell_aos:
                atom_shell_aos[sh_key] = []
                first_pos[sh_key] = pos
                shell_sto[sh_key] = f
            atom_shell_aos[sh_key].append(ao_idx)

        sorted_keys = sorted(atom_shell_aos.keys(), key=lambda k: (k[1], first_pos[k]))
        atom_bas_list: List[Any] = []
        for sh_key in sorted_keys:
            f0 = shell_sto[sh_key]
            a0, c0 = stewart_sto_expansion(int(f0.n), int(f0.l), n_prim=int(n_prim))
            exps = a0 * (float(f0.zeta) ** 2)
            atom_bas_list.append([int(f0.l)] + [[float(e), float(c)] for e, c in zip(exps, c0)])
            sh_idx = global_sh_idx
            global_sh_idx += 1
            for ao_idx in atom_shell_aos[sh_key]:
                f = basis[ao_idx]
                ao_shell_loc[ao_idx] = (sh_idx, int(f.l), int(f.m), ia)
        mol_basis_final[lbl] = atom_bas_list

    mol = gto.Mole()
    mol.unit = "Bohr"
    mol.cart = False
    mol.charge = 0
    mol.spin = z_int_sum % 2
    mol.verbose = 0
    mol.atom = pyscf_atoms
    mol.basis = mol_basis_final
    mol.build(dump_input=False, parse_arg=False)

    ao_loc = mol.ao_loc_nr()
    nao_py = int(mol.nao_nr())
    ao_map = np.zeros((nao_py, nao), dtype=float)
    for ao_idx in range(nao):
        sh_idx, l_val, m_val, _ = ao_shell_loc[ao_idx]
        if int(mol.bas_angular(sh_idx)) != l_val:
            raise AssertionError(
                f"PySCF shell {sh_idx} angular momentum {int(mol.bas_angular(sh_idx))} != STO l={l_val}"
            )
        ao0 = int(ao_loc[sh_idx])
        if l_val == 0:
            comp, phase = 0, 1.0
        elif l_val == 1:
            if m_val == 1:
                comp, phase = 0, -1.0
            elif m_val == -1:
                comp, phase = 1, -1.0
            elif m_val == 0:
                comp, phase = 2, 1.0
            else:
                raise ValueError(f"Unsupported p magnetic quantum number m={m_val}")
        else:
            comp = m_val + l_val
            phase = -1.0 if (abs(m_val) % 2) == 1 else 1.0
        ao_map[ao0 + comp, ao_idx] = phase

    S_py = np.asarray(mol.intor("int1e_ovlp"), dtype=float)
    T_py = np.asarray(mol.intor("int1e_kin"), dtype=float)
    V_py = np.asarray(mol.intor("int1e_nuc"), dtype=float)

    # Normalize each STO column so diag(S) == 1.0 to machine precision
    diag_raw = np.einsum("mi,mn,ni->i", ao_map, S_py, ao_map)
    col_scale = 1.0 / np.sqrt(np.maximum(diag_raw, 1e-30))
    ao_map = ao_map * col_scale[None, :]

    S = ao_map.T @ S_py @ ao_map
    S = 0.5 * (S + S.T)
    T = ao_map.T @ T_py @ ao_map
    T = 0.5 * (T + T.T)
    V = ao_map.T @ V_py @ ao_map
    V = 0.5 * (V + V.T)

    # Fast exact ERI index map when every column has 1 nonzero (standard complete subshells)
    nnz_per_col = np.sum(np.abs(ao_map) > 0.0, axis=0)
    is_perm = bool(nao_py == nao and np.all(nnz_per_col == 1))
    perm_idx: Optional[np.ndarray] = None
    perm_scale: Optional[np.ndarray] = None
    if np.all(nnz_per_col == 1):
        perm_idx = np.argmax(np.abs(ao_map), axis=0)
        perm_scale = ao_map[perm_idx, np.arange(nao)]

    eri: Optional[np.ndarray] = None
    eri_store: Optional[Any] = None
    eff_eri_mode = "memory"
    if build_eri:
        from phatpsy.eri_storage import MemmapERIStore, resolve_eri_storage

        eff_eri_mode = resolve_eri_storage(nao, eri_storage, eri_memory_limit_mb)
        if eff_eri_mode == "memmap":
            eri_store = MemmapERIStore(nao, scratch_dir=scratch_dir)
            build_pyscf_eri_s4_memmap(mol, ao_map, eri_store)
        elif nao > 90:
            eri_s4 = ao2mo.kernel(mol, ao_map, aosym="s4")
            eri = np.asarray(ao2mo.restore(1, eri_s4, nao), dtype=float)
            del eri_s4
        elif perm_idx is not None and perm_scale is not None:
            eri_py = np.asarray(ao2mo.restore(1, mol.intor("int2e", aosym="s8"), nao_py), dtype=float)
            eri = (
                eri_py[np.ix_(perm_idx, perm_idx, perm_idx, perm_idx)]
                * perm_scale[:, None, None, None]
                * perm_scale[None, :, None, None]
                * perm_scale[None, None, :, None]
                * perm_scale[None, None, None, :]
            )
            del eri_py
        else:
            eri_py = np.asarray(ao2mo.restore(1, mol.intor("int2e", aosym="s8"), nao_py), dtype=float)
            eri = np.einsum("ai,bj,ck,dl,abcd->ijkl", ao_map, ao_map, ao_map, ao_map, eri_py, optimize=True)
            del eri_py

    ints = MolecularAOIntegrals(
        basis,
        atom_of,
        charges,
        coords,
        S,
        T,
        V,
        eri,
        eri_store=eri_store,
        eri_storage_mode=eff_eri_mode,
    )
    if return_pyscf_context:
        ctx = PySCFSTOContext(
            mol=mol,
            ao_map=ao_map,
            charges=charges,
            coords=coords,
            is_perm=is_perm,
            perm_idx=perm_idx,
            perm_scale=perm_scale,
        )
        return ints, ctx
    return ints


