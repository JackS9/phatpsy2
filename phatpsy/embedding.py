"""
PHATPSY 2.0: Localized-VB Active-Site Embedding in a PHATPSY Environment.

Formulates the Phillips-Kleinman / Huzinaga / frozen-density embedding of an
exact-integral localized-VB active region A inside a frozen localized-orbital
environment B.

Any active-region orbital phi_i orthogonalized against the frozen doubly occupied
environment orbitals C_B (with metric S_BB^orb = C_B^T S_BB C_B and projector
D_B = C_B (S_BB^orb)^-1 C_B^T) has the Phillips-Kleinman form

    phi_i = (1 - P_B) tilde_phi_i ,    tilde_phi_i in span(A)

with AO coefficient vector c_i = L tilde_c_i, where the (N_A + N_B) x N_A
back-projection matrix is

    L = [ I_A          ]
        [ -P_BA        ],     P_BA = C_B (S_BB^orb)^-1 C_B^T S_BA .

Projecting the full Hamiltonian onto the image of L yields an effective active-region
AOIntegrals problem of dimension N_A with:
  * pseudometric        tilde_S = L^T S L = S_AA - S_AB D_B S_BA
  * effective 1e Fock   tilde_h = L^T F^B L,   F^B = h + 2 J(D_B) - K(D_B)
  * effective 2e ERIs   tilde_V = L^{x4} V     (Level E1: exact back-projected)
                        or V_AAAA              (Level E2: unprojected active ERIs)
  * scalar offset       tilde_vnn = E_core(B) + V_nn

For purely one-center environment atoms B (Level E3: ERI-free embedding), the
electrostatic potential V_Coul^B(r) of each environment atom's density D_B is
evaluated analytically in closed form via Laplace's multipole expansion and real
Gaunt coefficients (:func:`one_center_coulomb_potential`), and the one-electron
PK operator L^T (T + V_es) L + P_BA^T (-K_BB) P_BA requires zero multi-center
two-electron integrals involving the environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from numpy.polynomial import legendre as npleg

from phatpsy.two_center_integrals import STO, ProlateGrid, _assoc_legendre_table
from phatpsy.volumetric import evaluate_real_sto


# ---------------------------------------------------------------------------
# Analytic one-center real spherical harmonics, Gaunt coefficients & Coulomb
# ---------------------------------------------------------------------------

def real_spherical_harmonics(pts_rel: np.ndarray, lmax: int) -> Dict[Tuple[int, int], np.ndarray]:
    """Orthonormal real spherical harmonics S_{l,m}(r_hat) with the Fortran/volumetric
    Condon-Shortley phase (-1)^|m| at relative coordinates ``pts_rel`` of shape (N, 3)."""
    x, y, z = pts_rel[:, 0], pts_rel[:, 1], pts_rel[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    r_safe = np.where(r == 0.0, 1.0, r)
    cos_t = np.where(r == 0.0, 1.0, np.clip(z / r_safe, -1.0, 1.0))
    phi = np.arctan2(y, x)
    P = _assoc_legendre_table(cos_t, lmax, lmax, outer=False)
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            fac = math.sqrt((2 * l + 1) / (2.0 * math.pi * (2 if m == 0 else 1))
                            * math.factorial(l - am) / math.factorial(l + am))
            cs = -1.0 if (am % 2) == 1 else 1.0
            trig = np.ones_like(phi) if m == 0 else (np.cos(am * phi) if m > 0 else np.sin(am * phi))
            val = cs * fac * P[l, am] * trig
            if l > 0:
                val = np.where(r == 0.0, 0.0, val)
            out[(l, m)] = val
    return out


_GAUNT_CACHE: Dict[int, Dict[Tuple[int, int, int, int, int, int], float]] = {}


def _gaunt_table(lmax_orb: int) -> Dict[Tuple[int, int, int, int, int, int], float]:
    """Exact real Gaunt integrals G[(l1,m1,l2,m2,L,M)] = int S_{l1,m1} S_{l2,m2} S_{L,M} dOmega."""
    if lmax_orb in _GAUNT_CACHE:
        return _GAUNT_CACHE[lmax_orb]
    Lmax = 2 * lmax_orb
    ct, wt = npleg.leggauss(2 * Lmax + 4)
    st = np.sqrt(np.maximum(0.0, 1.0 - ct * ct))
    nphi = 4 * Lmax + 8
    phi = 2.0 * math.pi * np.arange(nphi) / nphi
    wphi = 2.0 * math.pi / nphi
    CT, PHI = np.meshgrid(ct, phi, indexing="ij")
    ST = np.sqrt(np.maximum(0.0, 1.0 - CT * CT))
    W = (wt[:, None] * np.ones((1, nphi)) * wphi).ravel()
    pts = np.stack([(ST * np.cos(PHI)).ravel(), (ST * np.sin(PHI)).ravel(), CT.ravel()], axis=1)
    Y = real_spherical_harmonics(pts, Lmax)
    tab: Dict[Tuple[int, int, int, int, int, int], float] = {}
    for l1 in range(lmax_orb + 1):
        for m1 in range(-l1, l1 + 1):
            y1 = Y[(l1, m1)]
            for l2 in range(lmax_orb + 1):
                for m2 in range(-l2, l2 + 1):
                    y12 = y1 * Y[(l2, m2)] * W
                    for L in range(abs(l1 - l2), l1 + l2 + 1):
                        if (l1 + l2 + L) % 2 != 0:
                            continue
                        for M in range(-L, L + 1):
                            g = float(np.dot(y12, Y[(L, M)]))
                            if abs(g) > 1e-14:
                                tab[(l1, m1, l2, m2, L, M)] = g
    _GAUNT_CACHE[lmax_orb] = tab
    return tab


def _radial_multipole_potential(N: int, zeta: float, L: int, r: np.ndarray) -> np.ndarray:
    """Exact radial integral
        I_{N,zeta,L}(r) = r^{-(L+1)} int_0^r r'^{N+L} e^{-zeta r'} dr'
                        + r^L       int_r^inf r'^{N-L-1} e^{-zeta r'} dr'
    with N = n1 + n2 >= L + 2.  Uses the power series for x = zeta * r < 0.5 to avoid
    catastrophic cancellation at small r."""
    x = zeta * r
    ex = np.exp(-x)
    k_in = N + L
    k_out = N - L - 1
    f_in = float(math.factorial(k_in))
    f_out = float(math.factorial(k_out))

    # Outer integral: (N-L-1)! * x^L * e^{-x} * sum_{j=0}^{N-L-1} x^j / j!
    s_out = np.zeros_like(x)
    xp = np.ones_like(x)
    for j in range(k_out + 1):
        s_out = s_out + xp / math.factorial(j)
        xp = xp * x
    outer = f_out * (x ** L) * ex * s_out

    # Inner integral: large x -> f_in / x^{L+1} * (1 - e^{-x} sum_{j=0}^{N+L} x^j / j!)
    #                 small x -> f_in * e^{-x} * sum_{m=0}^{32} x^{N+m} / (N+L+1+m)!
    small = x < 0.5
    inner = np.zeros_like(x)
    if np.any(~small):
        xl = x[~small]
        exl = ex[~small]
        s_in = np.zeros_like(xl)
        xpl = np.ones_like(xl)
        for j in range(k_in + 1):
            s_in = s_in + xpl / math.factorial(j)
            xpl = xpl * xl
        inner[~small] = f_in * (1.0 - exl * s_in) / (xl ** (L + 1))
    if np.any(small):
        xs = x[small]
        exs = ex[small]
        ser = np.zeros_like(xs)
        xps = xs ** N
        for m in range(32):
            ser = ser + xps / math.factorial(k_in + 1 + m)
            xps = xps * xs
        inner[small] = f_in * exs * ser
    return (zeta ** (-N)) * (inner + outer)


def one_center_coulomb_potential(basis: Sequence[STO], D: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Exact analytic electrostatic potential V(r) = sum_{mu,nu} D_{mu,nu} int chi_mu(r') chi_nu(r') / |r-r'| dr'
    of a one-center STO density matrix D at arbitrary 3D points ``pts`` of shape (N_p, 3)."""
    center = np.asarray(basis[0].center, dtype=float)
    pts_rel = np.asarray(pts, dtype=float) - center[None, :]
    r = np.linalg.norm(pts_rel, axis=1)
    lmax_orb = max(f.l for f in basis)
    Lmax = 2 * lmax_orb
    Y = real_spherical_harmonics(pts_rel, Lmax)
    gaunt = _gaunt_table(lmax_orb)

    rad_cache: Dict[Tuple[int, float, int], np.ndarray] = {}
    V = np.zeros(pts_rel.shape[0])
    n = len(basis)
    for mu in range(n):
        f1 = basis[mu]
        for nu in range(mu + 1):
            w = float(D[mu, nu]) if mu == nu else float(D[mu, nu] + D[nu, mu])
            if abs(w) < 1e-15:
                continue
            f2 = basis[nu]
            N = f1.n + f2.n
            zeta = round(float(f1.zeta + f2.zeta), 12)
            pref = w * f1.norm() * f2.norm()
            for L in range(abs(f1.l - f2.l), f1.l + f2.l + 1):
                if (f1.l + f2.l + L) % 2 != 0:
                    continue
                ang = np.zeros_like(r)
                any_m = False
                for M in range(-L, L + 1):
                    g = gaunt.get((f1.l, f1.m, f2.l, f2.m, L, M), 0.0)
                    if g != 0.0:
                        ang = ang + g * Y[(L, M)]
                        any_m = True
                if not any_m:
                    continue
                key = (N, zeta, L)
                if key not in rad_cache:
                    rad_cache[key] = _radial_multipole_potential(N, zeta, L, r)
                V = V + pref * (4.0 * math.pi / (2 * L + 1)) * rad_cache[key] * ang
    return V


def _slater_radial_rk(N1: int, z1: float, N2: int, z2: float, L: int) -> float:
    """Exact one-center two-electron radial integral
        R^L(N1,z1; N2,z2) = int_0^inf dr r^{N2-1} e^{-z2 r} I_{N1,z1,L}(r)."""
    z12 = z1 + z2
    k_in = N1 + L
    k_out = N1 - L - 1
    f_in = math.factorial(k_in)
    f_out = math.factorial(k_out)
    t1 = math.factorial(N2 - L - 1) / (z2 ** (N2 - L))
    for j in range(k_in + 1):
        t1 -= (z1 ** j / math.factorial(j)) * math.factorial(N2 - L - 1 + j) / (z12 ** (N2 - L + j))
    t1 *= f_in / (z1 ** (k_in + 1))
    t2 = 0.0
    for j in range(k_out + 1):
        t2 += (z1 ** j / math.factorial(j)) * math.factorial(N2 + L + j) / (z12 ** (N2 + L + 1 + j))
    t2 *= f_out / (z1 ** (k_out + 1))
    return float(t1 + t2)


def one_center_ao_matrices(basis: Sequence[STO], z_nuc: float):
    """Exact analytic one-center (S, T, V_nuc, eri) for a single atom's STO basis."""
    n = len(basis)
    S = np.zeros((n, n))
    T = np.zeros((n, n))
    V = np.zeros((n, n))
    for i, f1 in enumerate(basis):
        for j, f2 in enumerate(basis):
            if f1.l != f2.l or f1.m != f2.m:
                continue
            N = f1.n + f2.n
            z = f1.zeta + f2.zeta
            nn = f1.norm() * f2.norm()
            s_ij = nn * math.factorial(N) / (z ** (N + 1))
            v_ij = nn * math.factorial(N - 1) / (z ** N)
            S[i, j] = s_ij
            V[i, j] = -z_nuc * v_ij
            c2 = f2.n * (f2.n - 1) - f2.l * (f2.l + 1)
            r_m2 = nn * math.factorial(N - 2) / (z ** (N - 1)) if c2 != 0 else 0.0
            T[i, j] = -0.5 * (f2.zeta ** 2) * s_ij + f2.n * f2.zeta * v_ij - 0.5 * c2 * r_m2

    lmax_orb = max(f.l for f in basis)
    gaunt = _gaunt_table(lmax_orb)
    rk_cache: Dict[Tuple[int, float, int, float, int], float] = {}
    eri = np.zeros((n, n, n, n))
    for p in range(n):
        fp = basis[p]
        for q in range(p + 1):
            fq = basis[q]
            N1 = fp.n + fq.n
            z1 = round(float(fp.zeta + fq.zeta), 12)
            n12 = fp.norm() * fq.norm()
            for r in range(n):
                fr = basis[r]
                for s in range(r + 1):
                    fs = basis[s]
                    N2 = fr.n + fs.n
                    z2 = round(float(fr.zeta + fs.zeta), 12)
                    val = 0.0
                    Lmin = max(abs(fp.l - fq.l), abs(fr.l - fs.l))
                    Lmax = min(fp.l + fq.l, fr.l + fs.l)
                    for L in range(Lmin, Lmax + 1):
                        if (fp.l + fq.l + L) % 2 != 0 or (fr.l + fs.l + L) % 2 != 0:
                            continue
                        ang = 0.0
                        for M in range(-L, L + 1):
                            g1 = gaunt.get((fp.l, fp.m, fq.l, fq.m, L, M), 0.0)
                            if g1 != 0.0:
                                g2 = gaunt.get((fr.l, fr.m, fs.l, fs.m, L, M), 0.0)
                                ang += g1 * g2
                        if ang == 0.0:
                            continue
                        key = (N1, z1, N2, z2, L)
                        if key not in rk_cache:
                            rk_cache[key] = _slater_radial_rk(N1, z1, N2, z2, L)
                        val += (4.0 * math.pi / (2 * L + 1)) * rk_cache[key] * ang
                    val *= n12 * fr.norm() * fs.norm()
                    eri[p, q, r, s] = eri[q, p, r, s] = eri[p, q, s, r] = eri[q, p, s, r] = val
    return S, T, V, eri


# ---------------------------------------------------------------------------
# Embedded active-region AO integrals
# ---------------------------------------------------------------------------

_PYSCF_INCORE_AO_LIMIT: int = 220


def _mol_L_disk_key(pyscf_ctx: object, L: np.ndarray) -> Optional[str]:
    """Compute a SHA-256 hex digest identifying ``(mol, ao_map, L)`` for opt-in disk caching."""
    import hashlib

    mol = getattr(pyscf_ctx, "mol", None)
    ao_map = getattr(pyscf_ctx, "ao_map", None)
    if mol is None or ao_map is None:
        return None
    h = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(mol.atom_coords(), dtype=np.float64),
        np.ascontiguousarray(mol._atm, dtype=np.int64),
        np.ascontiguousarray(mol._bas, dtype=np.int64),
        np.ascontiguousarray(mol._env, dtype=np.float64),
        np.ascontiguousarray(ao_map, dtype=np.float64),
        np.ascontiguousarray(L.shape, dtype=np.int64),
        np.ascontiguousarray(L, dtype=np.float64),
    ):
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()[:24]


def _lookup_cached_eri_L(
    pyscf_ctx: object,
    L: np.ndarray,
    eff_eri_mode: str,
    tol: float = 1.0e-13,
) -> Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[object], np.ndarray]]:
    """Return cached ``(eri_eff, eri_eff_s8, eri_store, L_cached)`` when ``L`` and storage mode match."""
    import os
    import sys
    from pathlib import Path

    cache = getattr(pyscf_ctx, "_eri_L_cache", None)
    if isinstance(cache, dict) and cache.get("eff_eri_mode") == eff_eri_mode:
        cached_L = cache.get("L")
        if cached_L is not None and cached_L.shape == L.shape and float(np.max(np.abs(cached_L - L))) <= tol:
            store = cache.get("eri_store")
            if eff_eri_mode != "memmap" or (store is not None and not getattr(store, "closed", False)):
                return cache.get("eri_eff"), cache.get("eri_eff_s8"), store, cached_L

    cache_dir_str = os.environ.get("PHATPSY_ERI_L_CACHE_DIR", "").strip()
    if eff_eri_mode == "memory" and cache_dir_str:
        key = _mol_L_disk_key(pyscf_ctx, L)
        if key is not None:
            cache_path = Path(cache_dir_str) / f"eri_L_{key}.npz"
            if cache_path.is_file():
                try:
                    from pyscf import ao2mo

                    with np.load(cache_path, allow_pickle=False) as z:
                        L_disk = np.asarray(z["L"], dtype=float)
                        if L_disk.shape == L.shape and float(np.max(np.abs(L_disk - L))) <= tol:
                            eri_eff_s8 = np.asarray(z["eri_eff_s8"], dtype=float)
                            n_eff = int(L.shape[1])
                            eri_eff = np.asarray(ao2mo.restore(1, eri_eff_s8, n_eff), dtype=float)
                            pyscf_ctx._eri_L_cache = {
                                "L": np.array(L_disk, dtype=float, copy=True),
                                "eff_eri_mode": eff_eri_mode,
                                "eri_eff": eri_eff,
                                "eri_eff_s8": eri_eff_s8,
                                "eri_store": None,
                            }
                            if os.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                                print(
                                    f"[embedding] loaded eri_L from disk cache ({cache_path.name}, n_eff={n_eff})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            return eri_eff, eri_eff_s8, None, L_disk
                except Exception:
                    return None
    return None


def _store_cached_eri_L(
    pyscf_ctx: object,
    L: np.ndarray,
    eff_eri_mode: str,
    eri_eff: Optional[np.ndarray],
    eri_eff_s8: Optional[np.ndarray],
    eri_store: Optional[object],
) -> None:
    """Store back-projected ``(eri_eff, eri_eff_s8, eri_store)`` keyed by ``L`` on ``pyscf_ctx``."""
    import os
    import sys
    from pathlib import Path

    old_cache = getattr(pyscf_ctx, "_eri_L_cache", None)
    if isinstance(old_cache, dict):
        old_store = old_cache.get("eri_store")
        if old_store is not None and old_store is not eri_store and hasattr(old_store, "close"):
            old_store.close()
    pyscf_ctx._eri_L_cache = {
        "L": np.array(L, dtype=float, copy=True),
        "eff_eri_mode": eff_eri_mode,
        "eri_eff": eri_eff,
        "eri_eff_s8": eri_eff_s8,
        "eri_store": eri_store,
    }
    cache_dir_str = os.environ.get("PHATPSY_ERI_L_CACHE_DIR", "").strip()
    if eff_eri_mode == "memory" and eri_eff_s8 is not None and cache_dir_str:
        key = _mol_L_disk_key(pyscf_ctx, L)
        if key is not None:
            cache_dir = Path(cache_dir_str)
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"eri_L_{key}.npz"
            tmp_path = cache_dir / f".eri_L_{key}.{os.getpid()}.tmp.npz"
            try:
                with open(tmp_path, "wb") as fh:
                    np.savez(
                        fh,
                        L=np.asarray(L, dtype=np.float64),
                        eri_eff_s8=np.asarray(eri_eff_s8, dtype=np.float64),
                    )
                os.replace(tmp_path, cache_path)
                if os.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                    mb = cache_path.stat().st_size / (1024.0 * 1024.0)
                    print(
                        f"[embedding] saved eri_L to disk cache ({cache_path.name}, {mb:.2f} MB)",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)


@dataclass
class EmbeddedAOIntegrals:
    """Effective active-region integrals produced by embedding an active space A in a
    frozen localized-orbital environment B.  Duck-type compatible with
    :class:`phatpsy.localized_vb.AOIntegrals` and
    :class:`phatpsy.multicenter_integrals.MolecularAOIntegrals`."""
    basis: List[STO]
    atom_of: np.ndarray
    S: np.ndarray                # pseudometric tilde_S = L^T S L = S_AA - S_AB D_B S_BA
    h: np.ndarray                # effective 1e operator tilde_h on A
    eri: Optional[np.ndarray]    # effective 2e ERIs on A (None when out-of-core memmap)
    vnn: float                   # E_core(B) + V_nn(A-A) + V_nn(A-B) + V_nn(B-B)
    S_bare: np.ndarray = field(repr=False, default=None)
    h_bare: np.ndarray = field(repr=False, default=None)
    L_backproj: Optional[np.ndarray] = field(repr=False, default=None)
    h_alpha: Optional[np.ndarray] = field(repr=False, default=None)
    h_beta: Optional[np.ndarray] = field(repr=False, default=None)
    _Jmat: Optional[np.ndarray] = field(default=None, repr=False)
    _Kmat: Optional[np.ndarray] = field(default=None, repr=False)
    _eri_s8: Optional[np.ndarray] = field(default=None, repr=False)
    eri_store: Optional[object] = field(default=None, repr=False)
    _owns_eri_store: bool = field(default=True, repr=False)
    eri_storage_mode: str = "memory"
    n_bath_orbitals: int = 0
    C_bath_full: Optional[np.ndarray] = field(default=None, repr=False)
    bath_info: Optional[Dict[str, Any]] = field(default=None, repr=False)

    @property
    def nao(self) -> int:
        if self.S is not None:
            return int(self.S.shape[0])
        return len(self.basis)

    def has_eri(self) -> bool:
        return self.eri is not None or self.eri_store is not None

    def jk_matrices(self):
        if self.eri is None:
            raise ValueError(
                "jk_matrices requires in-memory dense ERI tensor; use coulomb_from_density / "
                "jk_from_density / active_eri_and_t3 for memmap storage."
            )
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
        if self.eri_store is not None and self._owns_eri_store:
            self.eri_store.close()


def _renormalize_active_eri(S_bare: np.ndarray, S_eff: np.ndarray, eri_bare: np.ndarray) -> np.ndarray:
    """Charge-conserving renormalization of active-region ERIs under the pseudometric S_eff
    (the subspace-invariant matrix form of PHATPSY's ``intnrm`` + ``NORMLZ`` sequence).

    Constructs W = S_bare^{-1/2} (S_bare^{-1/2} S_eff S_bare^{-1/2})^{1/2} S_bare^{1/2},
    which satisfies W^T S_bare W = S_eff (and W = I when S_eff = S_bare), so that any
    orbital orthonormalized in S_eff has exact unit norm in S_bare when contracted with
    W^{x4} eri_bare.
    """
    wb, vb = np.linalg.eigh(0.5 * (S_bare + S_bare.T))
    keep = wb > 1.0e-10
    Sb_half = (vb[:, keep] * np.sqrt(wb[keep])) @ vb[:, keep].T
    Sb_mhalf = (vb[:, keep] / np.sqrt(wb[keep])) @ vb[:, keep].T
    M = 0.5 * (Sb_mhalf @ S_eff @ Sb_mhalf + (Sb_mhalf @ S_eff @ Sb_mhalf).T)
    wm, vm = np.linalg.eigh(M)
    M_half = (vm * np.sqrt(np.maximum(wm, 0.0))) @ vm.T
    W = Sb_mhalf @ M_half @ Sb_half
    t = np.einsum("mnls,mp->pnls", eri_bare, W, optimize=True)
    t = np.einsum("pnls,nq->pqls", t, W, optimize=True)
    t = np.einsum("pqls,lr->pqrs", t, W, optimize=True)
    return np.einsum("pqrs,st->pqrt", t, W, optimize=True)


def _weighted_orth_density(
    S_full: np.ndarray,
    C_mat: Optional[np.ndarray],
    weights: Optional[Sequence[float]] = None,
    *,
    weight_tol: float = 1.0e-12,
    eig_tol: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a metric-orthonormal weighted density ``D = C_orth diag(w) C_orth^T``.

    Uses symmetric Löwdin orthonormalization via ``eigh`` of the Gram matrix
    ``G = C_use^T S_full C_use`` (no normal-equation inversion), guaranteeing
    ``C_orth^T S_full C_orth = I`` and ``Tr(D S_full) = sum(w_use)`` even for
    overlapping multi-center spectator orbitals.
    """
    n_full = int(S_full.shape[0])
    if C_mat is None or C_mat.shape[1] == 0:
        return np.zeros((n_full, n_full), dtype=float), np.zeros((n_full, 0), dtype=float)
    C_arr = np.asarray(C_mat, dtype=float)
    if weights is None:
        w_arr = np.ones(C_arr.shape[1], dtype=float)
    else:
        w_arr = np.asarray(weights, dtype=float)
        if w_arr.shape != (C_arr.shape[1],):
            raise ValueError(
                f"weights shape {w_arr.shape} does not match orbital count ({C_arr.shape[1]},)."
            )
    keep_w = w_arr > weight_tol
    if not np.any(keep_w):
        return np.zeros((n_full, n_full), dtype=float), np.zeros((n_full, 0), dtype=float)
    C_use = C_arr[:, keep_w]
    w_use = w_arr[keep_w]
    S_sym = 0.5 * (S_full + S_full.T)
    G = C_use.T @ S_sym @ C_use
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    keep_g = evals > eig_tol
    if not np.any(keep_g):
        return np.zeros((n_full, n_full), dtype=float), np.zeros((n_full, 0), dtype=float)
    G_mhalf = (evecs[:, keep_g] * (evals[keep_g] ** -0.5)[None, :]) @ evecs[:, keep_g].T
    C_orth = C_use @ G_mhalf
    D = (C_orth * w_use[None, :]) @ C_orth.T
    D = 0.5 * (D + D.T)
    return D, C_orth


def _weighted_orth_density_dS(
    S_full: np.ndarray,
    C_mat: Optional[np.ndarray],
    weights: Optional[Sequence[float]],
    A_mat: np.ndarray,
    *,
    weight_tol: float = 1.0e-12,
    eig_tol: float = 1.0e-12,
) -> np.ndarray:
    """Exact ``d/dS Tr(A_mat @ D(S))`` where ``D(S) = _weighted_orth_density(S, C_mat, weights)``.

    Uses the exact Daleckii-Krein / Sylvester derivative of ``G^{-1/2}`` in the eigenbasis
    of ``G = C_use^T S C_use`` (well-conditioned ``eigh``, no normal-equation inversion),
    handling arbitrary non-uniform occupation weights ``weights`` and reducing identically
    to ``-D @ A_mat @ D`` when ``weights == 1``.
    """
    n_full = int(S_full.shape[0])
    if C_mat is None or C_mat.shape[1] == 0:
        return np.zeros((n_full, n_full), dtype=float)
    C_arr = np.asarray(C_mat, dtype=float)
    if weights is None:
        w_arr = np.ones(C_arr.shape[1], dtype=float)
    else:
        w_arr = np.asarray(weights, dtype=float)
        if w_arr.shape != (C_arr.shape[1],):
            raise ValueError(
                f"weights shape {w_arr.shape} does not match orbital count ({C_arr.shape[1]},)."
            )
    keep_w = w_arr > weight_tol
    if not np.any(keep_w):
        return np.zeros((n_full, n_full), dtype=float)
    C_use = C_arr[:, keep_w]
    w_use = w_arr[keep_w]
    S_sym = 0.5 * (np.asarray(S_full, dtype=float) + np.asarray(S_full, dtype=float).T)
    A_sym = 0.5 * (np.asarray(A_mat, dtype=float) + np.asarray(A_mat, dtype=float).T)
    G = C_use.T @ S_sym @ C_use
    G = 0.5 * (G + G.T)
    evals, evecs = np.linalg.eigh(G)
    keep_g = evals > eig_tol
    if not np.any(keep_g):
        return np.zeros((n_full, n_full), dtype=float)
    ev = evals[keep_g]
    U = evecs[:, keep_g]
    G_mhalf = (U * (ev ** -0.5)[None, :]) @ U.T
    M = C_use.T @ A_sym @ C_use
    M = 0.5 * (M + M.T)
    WGM = (w_use[:, None] * G_mhalf) @ M
    K_sym = WGM + WGM.T
    K_eig = U.T @ K_sym @ U
    K_eig = 0.5 * (K_eig + K_eig.T)
    denom = np.sqrt(ev[:, None] * ev[None, :]) * (np.sqrt(ev[:, None]) + np.sqrt(ev[None, :]))
    R_mat = U @ (K_eig / denom) @ U.T
    dS = -(C_use @ R_mat @ C_use.T)
    return 0.5 * (dS + dS.T)


def _closed_projector_from_avg_density(
    S_full: np.ndarray,
    D_avg: np.ndarray,
    occ_tol: float = 0.95,
    eig_tol: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the gauge-invariant closed-shell projector subspace from ``D_avg``.

    Diagonalizes ``S^{1/2} D_avg S^{1/2}`` via ``eigh``, retains natural orbitals
    with occupation ``>= occ_tol``, and returns ``(D_proj, C_proj)``.
    """
    n_full = int(S_full.shape[0])
    S_sym = 0.5 * (S_full + S_full.T)
    ws, vs = np.linalg.eigh(S_sym)
    keep_s = ws > eig_tol
    if not np.any(keep_s):
        return np.zeros((n_full, n_full), dtype=float), np.zeros((n_full, 0), dtype=float)
    sqrt_w = np.sqrt(ws[keep_s])
    S_half = (vs[:, keep_s] * sqrt_w[None, :]) @ vs[:, keep_s].T
    S_mhalf = (vs[:, keep_s] / sqrt_w[None, :]) @ vs[:, keep_s].T
    M = S_half @ (0.5 * (D_avg + D_avg.T)) @ S_half
    M = 0.5 * (M + M.T)
    occ_vals, occ_vecs = np.linalg.eigh(M)
    keep_c = occ_vals >= occ_tol
    if not np.any(keep_c):
        return np.zeros((n_full, n_full), dtype=float), np.zeros((n_full, 0), dtype=float)
    order = np.argsort(occ_vals[keep_c])[::-1]
    C_proj = S_mhalf @ occ_vecs[:, keep_c][:, order]
    D_proj = C_proj @ C_proj.T
    D_proj = 0.5 * (D_proj + D_proj.T)
    return D_proj, C_proj


def _noble_gas_core_count(z_nuc: float) -> int:
    """Return the number of frozen noble-gas core spatial orbitals for atomic number ``z_nuc``."""
    z = int(round(float(z_nuc)))
    if z <= 2:
        return 0
    if z <= 10:
        return 1
    if z <= 18:
        return 5
    if z <= 36:
        return 9
    if z <= 54:
        return 18
    if z <= 86:
        return 27
    return 43


def _smooth_valence_pauli_operator(
    S_full: np.ndarray,
    F_sigma: np.ndarray,
    D_sigma: np.ndarray,
    D_proj: np.ndarray,
    *,
    eig_tol: float = 1.0e-12,
    softplus_delta: float = 1.0e-4,
) -> np.ndarray:
    """Smooth, parameter-free, positive-semidefinite valence Pauli repulsion operator.

    Eliminates the discontinuous ``occ_tol=0.95`` projector rank jump on mixed-valence
    metals (e.g. ``3d^9.35 4s^0.65`` Ni):

        D_val = P_perp D_sigma P_perp^T,     P_perp = I - D_proj S
        F_rep = S^{-1/2} f_+(S^{-1/2} F_sigma S^{-1/2}) S^{-1/2}
        V_pauli = S D_val F_rep D_val S

    where ``f_+(eps) = 0.5 * (-eps + sqrt(eps^2 + delta^2))`` is the smooth positive
    part of ``-eps`` (exact Huzinaga-PK repulsive limit at occupation 1, vanishes
    smoothly at occupation 0 so spin-selective Pauli exclusion into ``3d`` holes is
    preserved continuously across all occupations in ``[0, 1]``).
    """
    S_sym = 0.5 * (np.asarray(S_full, dtype=float) + np.asarray(S_full, dtype=float).T)
    n_full = int(S_sym.shape[0])
    if D_sigma is None or D_sigma.size == 0 or not np.any(D_sigma):
        return np.zeros((n_full, n_full), dtype=float)

    if D_proj is not None and D_proj.size > 0 and np.any(D_proj):
        P_perp = np.eye(n_full, dtype=float) - D_proj @ S_sym
        D_val = P_perp @ D_sigma @ P_perp.T
    else:
        D_val = np.asarray(D_sigma, dtype=float)
    D_val = 0.5 * (D_val + D_val.T)
    if float(np.max(np.abs(D_val))) <= 1.0e-14:
        return np.zeros((n_full, n_full), dtype=float)

    ws, vs = np.linalg.eigh(S_sym)
    keep_s = ws > eig_tol
    if not np.any(keep_s):
        return np.zeros((n_full, n_full), dtype=float)
    S_mhalf = (vs[:, keep_s] / np.sqrt(ws[keep_s])[None, :]) @ vs[:, keep_s].T
    S_mhalf = 0.5 * (S_mhalf + S_mhalf.T)

    F_sym = 0.5 * (np.asarray(F_sigma, dtype=float) + np.asarray(F_sigma, dtype=float).T)
    F_orth = S_mhalf @ F_sym @ S_mhalf
    F_orth = 0.5 * (F_orth + F_orth.T)
    ef, uf = np.linalg.eigh(F_orth)
    d = float(softplus_delta)
    f_pos = 0.5 * (-ef + np.sqrt(ef * ef + d * d))
    F_rep = S_mhalf @ ((uf * f_pos[None, :]) @ uf.T) @ S_mhalf
    F_rep = 0.5 * (F_rep + F_rep.T)

    SD = S_sym @ D_val
    V_pauli = SD @ F_rep @ SD.T
    return 0.5 * (V_pauli + V_pauli.T)


def _embed_from_full_integrals_weighted_or_spin(
    full_ints,
    C_env: np.ndarray,
    active_ao_idx: Sequence[int],
    mode: str,
    pyscf_ctx: Optional[object],
    *,
    occ_weights: Optional[Sequence[float]],
    C_env_alpha: Optional[np.ndarray],
    C_env_beta: Optional[np.ndarray],
    occ_weights_alpha: Optional[Sequence[float]],
    occ_weights_beta: Optional[Sequence[float]],
    C_env_proj: Optional[np.ndarray],
    smooth_valence_pauli: bool,
    C_bath: Optional[np.ndarray],
    eri_storage: str,
    eri_memory_limit_mb: float,
    scratch_dir: Optional[Union[str, object]],
    cache_eri_L_memmap: bool = False,
) -> EmbeddedAOIntegrals:
    """Level S1 spin-resolved or weighted spin-averaged embedding helper."""
    S, h = full_ints.S, full_ints.h
    n_full = full_ints.nao
    idx_A = np.asarray(active_ao_idx, dtype=int)
    n_A = idx_A.size
    is_spin_resolved = (C_env_alpha is not None) or (C_env_beta is not None)

    D_B_a = np.zeros((n_full, n_full), dtype=float)
    D_B_b = np.zeros((n_full, n_full), dtype=float)
    D_B = np.zeros((n_full, n_full), dtype=float)
    C_proj_use: np.ndarray = np.zeros((n_full, 0), dtype=float)
    D_proj = np.zeros((n_full, n_full), dtype=float)

    if is_spin_resolved:
        D_B_a, _ = _weighted_orth_density(S, C_env_alpha, occ_weights_alpha)
        D_B_b, _ = _weighted_orth_density(S, C_env_beta, occ_weights_beta)
        if C_env_proj is not None:
            D_proj, C_proj_use = _weighted_orth_density(S, C_env_proj, None)
        else:
            D_avg = 0.5 * (D_B_a + D_B_b)
            D_proj, C_proj_use = _closed_projector_from_avg_density(S, D_avg, occ_tol=0.95)
        has_env = bool(np.any(D_B_a) or np.any(D_B_b))
    else:
        D_B, _ = _weighted_orth_density(S, C_env, occ_weights)
        if C_env_proj is not None:
            D_proj, C_proj_use = _weighted_orth_density(S, C_env_proj, None)
        elif C_env is not None and C_env.shape[1] > 0:
            w_arr = np.asarray(occ_weights, dtype=float) if occ_weights is not None else np.ones(C_env.shape[1], dtype=float)
            keep_closed = w_arr >= 0.999
            if np.any(keep_closed):
                D_proj, C_proj_use = _weighted_orth_density(S, C_env[:, keep_closed], None)
        has_env = bool(np.any(D_B))

    I_A = np.zeros((n_full, n_A), dtype=float)
    I_A[idx_A, np.arange(n_A)] = 1.0
    if mode in ("exact_backprojected", "unprojected_eri", "huzinaga_pk") and np.any(D_proj):
        L_imp = I_A - D_proj @ (S @ I_A)
    else:
        L_imp = I_A.copy()

    # Optional entangled neighbor bath augmentation (Stage 2 R1: zero double counting, no I_A subtraction)
    C_bath_orth: Optional[np.ndarray] = None
    n_bath = 0
    if C_bath is not None and np.asarray(C_bath, dtype=float).size > 0 and np.asarray(C_bath).shape[1] > 0:
        S_sym_b = 0.5 * (S + S.T)
        B_raw = np.asarray(C_bath, dtype=float).copy()
        # Project out D_proj ONLY (preserves true inter-atomic S_{imp, bath} overlap
        # and avoids adding an I_A valence tail that creates a cluster monopole).
        if np.any(D_proj):
            B_raw = B_raw - D_proj @ (S_sym_b @ B_raw)
        G_bath = 0.5 * (B_raw.T @ S_sym_b @ B_raw + (B_raw.T @ S_sym_b @ B_raw).T)
        wb, vb = np.linalg.eigh(G_bath)
        kb = wb > 1.0e-12
        if not np.any(kb):
            raise ValueError("Provided C_bath has zero rank after core orthogonalization.")
        G_bath_mhalf = (vb[:, kb] * (wb[kb] ** -0.5)[None, :]) @ vb[:, kb].T
        C_bath_orth = B_raw @ G_bath_mhalf
        n_bath = int(C_bath_orth.shape[1])

        # Project bath density OUT of spectator densities before J/K/F_B/e_core_B/V_pauli
        # so the promoted bath orbitals are never double-counted. Because C_bath_orth^T S D_proj == 0,
        # Q_bath preserves D_proj identically and removes exact valence density in span(C_bath_orth).
        Q_bath = np.eye(n_full, dtype=float) - C_bath_orth @ (C_bath_orth.T @ S_sym_b)
        if is_spin_resolved:
            D_B_a = 0.5 * (Q_bath @ D_B_a @ Q_bath.T + (Q_bath @ D_B_a @ Q_bath.T).T)
            D_B_b = 0.5 * (Q_bath @ D_B_b @ Q_bath.T + (Q_bath @ D_B_b @ Q_bath.T).T)
            has_env = bool(np.any(D_B_a) or np.any(D_B_b))
        else:
            D_B = 0.5 * (Q_bath @ D_B @ Q_bath.T + (Q_bath @ D_B @ Q_bath.T).T)
            has_env = bool(np.any(D_B))
        L = np.hstack([L_imp, C_bath_orth])
    else:
        L = L_imp

    n_eff = int(L.shape[1])
    S_AA = S[np.ix_(idx_A, idx_A)]
    h_AA = h[np.ix_(idx_A, idx_A)]
    eri_eff: Optional[np.ndarray] = None
    eri_eff_s8: Optional[np.ndarray] = None
    eri_store: Optional[object] = None

    from phatpsy.eri_storage import MemmapERIStore, resolve_eri_storage

    eff_eri_mode = resolve_eri_storage(n_eff, eri_storage, eri_memory_limit_mb)
    F_B_a: Optional[np.ndarray] = None
    F_B_b: Optional[np.ndarray] = None
    F_B: Optional[np.ndarray] = None
    eri_AAAA: Optional[np.ndarray] = None

    if getattr(full_ints, "eri", None) is not None or getattr(full_ints, "eri_store", None) is not None:
        if is_spin_resolved:
            if getattr(full_ints, "eri", None) is not None:
                Jm, Km = full_ints.jk_matrices()
                da_f = D_B_a.ravel()
                db_f = D_B_b.ravel()
                J_a = (Jm @ da_f).reshape(D_B_a.shape)
                K_a = (Km @ da_f).reshape(D_B_a.shape)
                J_b = (Jm @ db_f).reshape(D_B_b.shape)
                K_b = (Km @ db_f).reshape(D_B_b.shape)
            else:
                J_a, K_a = full_ints.jk_from_density(D_B_a)
                J_b, K_b = full_ints.jk_from_density(D_B_b)
            J_tot = J_a + J_b
            F_B_a = h + J_tot - K_a
            F_B_b = h + J_tot - K_b
            e_core_B = 0.5 * (
                float(np.sum(D_B_a * (h + F_B_a))) + float(np.sum(D_B_b * (h + F_B_b)))
            )
            F_B = 0.5 * (F_B_a + F_B_b)
        else:
            if getattr(full_ints, "eri", None) is not None:
                Jm, Km = full_ints.jk_matrices()
                J_DB = (Jm @ D_B.ravel()).reshape(D_B.shape)
                K_DB = (Km @ D_B.ravel()).reshape(D_B.shape)
            else:
                J_DB, K_DB = full_ints.jk_from_density(D_B)
            F_B = h + 2.0 * J_DB - K_DB
            e_core_B = float(np.sum(D_B * (h + F_B)))

        dense_full_eri = (
            full_ints.eri
            if getattr(full_ints, "eri", None) is not None
            else full_ints.eri_store.to_dense()
        )
        if mode == "exact_backprojected":
            t = np.einsum("mnls,mp->pnls", dense_full_eri, L, optimize=True)
            t = np.einsum("pnls,nq->pqls", t, L, optimize=True)
            t = np.einsum("pqls,lr->pqrs", t, L, optimize=True)
            eri_eff = np.einsum("pqrs,st->pqrt", t, L, optimize=True)
        else:
            eri_AAAA = dense_full_eri[np.ix_(idx_A, idx_A, idx_A, idx_A)]
    elif pyscf_ctx is not None:
        from pyscf import ao2mo, scf
        from phatpsy.multicenter_integrals import (
            _pyscf_jk_and_ao2mo_direct_parallel,
            build_pyscf_eri_s8_parallel,
            pyscf_direct_jk,
        )

        ao_map = pyscf_ctx.ao_map
        nao_py = int(ao_map.shape[0])

        def _back_sym(mat_py: np.ndarray) -> np.ndarray:
            m = ao_map.T @ np.asarray(mat_py, dtype=float) @ ao_map
            return 0.5 * (m + m.T)

        if mode == "exact_backprojected":
            L_py = ao_map @ L
            allow_memmap_cache = bool(
                cache_eri_L_memmap or getattr(pyscf_ctx, "_cache_memmap_eri_L", False)
            )
            use_eri_L_cache = (eff_eri_mode != "memmap") or allow_memmap_cache
            cached_L_eri = (
                _lookup_cached_eri_L(pyscf_ctx, L, eff_eri_mode)
                if use_eri_L_cache
                else None
            )
            owns_eri_store = True
            if cached_L_eri is not None:
                eri_eff, eri_eff_s8, eri_store, L_cached = cached_L_eri
                L = L_cached
                owns_eri_store = eri_store is None
                pyscf_ctx._eri_L_cache_hits = int(getattr(pyscf_ctx, "_eri_L_cache_hits", 0)) + 1
                if nao_py <= _PYSCF_INCORE_AO_LIMIT:
                    eri_s8_full = getattr(pyscf_ctx, "_eri_s8", None)
                    if eri_s8_full is None and has_env:
                        eri_s8_full = build_pyscf_eri_s8_parallel(
                            pyscf_ctx.mol,
                            fixed_atom_indices=getattr(pyscf_ctx, "fixed_atom_indices", None),
                        )
                        pyscf_ctx._eri_s8 = eri_s8_full
                    if is_spin_resolved and has_env:
                        D_a_py = ao_map @ D_B_a @ ao_map.T
                        D_b_py = ao_map @ D_B_b @ ao_map.T
                        vj, vk = scf._vhf.incore(eri_s8_full, np.array([D_a_py, D_b_py]), 1, 1, 1)
                        J_tot = _back_sym(vj[0] + vj[1])
                        K_a = _back_sym(vk[0])
                        K_b = _back_sym(vk[1])
                    elif not is_spin_resolved and has_env:
                        D_B_py = ao_map @ D_B @ ao_map.T
                        vj, vk = scf._vhf.incore(eri_s8_full, D_B_py, 1, 1, 1)
                        J_DB = _back_sym(vj)
                        K_DB = _back_sym(vk)
                    else:
                        J_tot = np.zeros((n_full, n_full), dtype=float)
                        K_a = np.zeros((n_full, n_full), dtype=float)
                        K_b = np.zeros((n_full, n_full), dtype=float)
                        J_DB = np.zeros((n_full, n_full), dtype=float)
                        K_DB = np.zeros((n_full, n_full), dtype=float)
                else:
                    import os as _os_em
                    import sys as _sys_em
                    import time as _time_em

                    _t_jk0 = _time_em.perf_counter()
                    if is_spin_resolved and has_env:
                        D_a_py = ao_map @ D_B_a @ ao_map.T
                        D_b_py = ao_map @ D_B_b @ ao_map.T
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx,
                            np.array([D_a_py, D_b_py]),
                            incremental_key="spin_env",
                        )
                        J_tot = _back_sym(vj[0] + vj[1])
                        K_a = _back_sym(vk[0])
                        K_b = _back_sym(vk[1])
                    elif not is_spin_resolved and has_env:
                        D_B_py = ao_map @ D_B @ ao_map.T
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx,
                            D_B_py,
                            incremental_key="closed_env",
                        )
                        J_DB = _back_sym(vj)
                        K_DB = _back_sym(vk)
                    else:
                        J_tot = np.zeros((n_full, n_full), dtype=float)
                        K_a = np.zeros((n_full, n_full), dtype=float)
                        K_b = np.zeros((n_full, n_full), dtype=float)
                        J_DB = np.zeros((n_full, n_full), dtype=float)
                        K_DB = np.zeros((n_full, n_full), dtype=float)
                    if _os_em.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                        print(
                            f"[embedding] get_jk done t={_time_em.perf_counter() - _t_jk0:.2f}s (hit=True)",
                            file=_sys_em.stderr,
                            flush=True,
                        )
            else:
                pyscf_ctx._eri_L_cache_misses = int(getattr(pyscf_ctx, "_eri_L_cache_misses", 0)) + 1
                if nao_py <= _PYSCF_INCORE_AO_LIMIT:
                    eri_s8_full = getattr(pyscf_ctx, "_eri_s8", None)
                    if eri_s8_full is None:
                        eri_s8_full = build_pyscf_eri_s8_parallel(
                            pyscf_ctx.mol,
                            fixed_atom_indices=getattr(pyscf_ctx, "fixed_atom_indices", None),
                        )
                        pyscf_ctx._eri_s8 = eri_s8_full
                    if is_spin_resolved and has_env:
                        D_a_py = ao_map @ D_B_a @ ao_map.T
                        D_b_py = ao_map @ D_B_b @ ao_map.T
                        vj, vk = scf._vhf.incore(eri_s8_full, np.array([D_a_py, D_b_py]), 1, 1, 1)
                        J_tot = _back_sym(vj[0] + vj[1])
                        K_a = _back_sym(vk[0])
                        K_b = _back_sym(vk[1])
                    elif not is_spin_resolved and has_env:
                        D_B_py = ao_map @ D_B @ ao_map.T
                        vj, vk = scf._vhf.incore(eri_s8_full, D_B_py, 1, 1, 1)
                        J_DB = _back_sym(vj)
                        K_DB = _back_sym(vk)
                    else:
                        J_tot = np.zeros((n_full, n_full), dtype=float)
                        K_a = np.zeros((n_full, n_full), dtype=float)
                        K_b = np.zeros((n_full, n_full), dtype=float)
                        J_DB = np.zeros((n_full, n_full), dtype=float)
                        K_DB = np.zeros((n_full, n_full), dtype=float)
                    eri_s4_L = np.asarray(ao2mo.incore.full(eri_s8_full, L_py, compact=True), dtype=float)
                else:
                    import os as _os_em
                    import sys as _sys_em
                    import time as _time_em

                    if eff_eri_mode == "memmap":
                        eri_store = MemmapERIStore(n_eff, scratch_dir=scratch_dir)
                        s4_target = eri_store.s4
                    else:
                        s4_target = None
                    _t_ao0 = _time_em.perf_counter()
                    _, _, eri_s4_L = _pyscf_jk_and_ao2mo_direct_parallel(
                        pyscf_ctx.mol,
                        np.zeros((nao_py, nao_py), dtype=float),
                        mo_L_py=L_py,
                        eri_s4_out=s4_target,
                        compute_jk=False,
                    )
                    if _os_em.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                        print(
                            f"[embedding] ao2mo done t={_time_em.perf_counter() - _t_ao0:.2f}s (nao_py={nao_py}, n_eff={n_eff})",
                            file=_sys_em.stderr,
                            flush=True,
                        )
                    _t_jk0 = _time_em.perf_counter()
                    if is_spin_resolved and has_env:
                        D_a_py = ao_map @ D_B_a @ ao_map.T
                        D_b_py = ao_map @ D_B_b @ ao_map.T
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx,
                            np.array([D_a_py, D_b_py]),
                            incremental_key="spin_env",
                        )
                        J_tot = _back_sym(vj[0] + vj[1])
                        K_a = _back_sym(vk[0])
                        K_b = _back_sym(vk[1])
                    elif not is_spin_resolved and has_env:
                        D_B_py = ao_map @ D_B @ ao_map.T
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx,
                            D_B_py,
                            incremental_key="closed_env",
                        )
                        J_DB = _back_sym(vj)
                        K_DB = _back_sym(vk)
                    else:
                        J_tot = np.zeros((n_full, n_full), dtype=float)
                        K_a = np.zeros((n_full, n_full), dtype=float)
                        K_b = np.zeros((n_full, n_full), dtype=float)
                        J_DB = np.zeros((n_full, n_full), dtype=float)
                        K_DB = np.zeros((n_full, n_full), dtype=float)
                    if _os_em.environ.get("PHATPSY_PROGRESS_LOG") == "1":
                        print(
                            f"[embedding] get_jk done t={_time_em.perf_counter() - _t_jk0:.2f}s (hit=False)",
                            file=_sys_em.stderr,
                            flush=True,
                        )
                    if eff_eri_mode == "memmap":
                        eri_s4_L = None

                if eff_eri_mode == "memmap":
                    if eri_store is None:
                        eri_store = MemmapERIStore(n_eff, scratch_dir=scratch_dir)
                        eri_store.load_from_s4(eri_s4_L)
                        del eri_s4_L
                    eri_eff = None
                    eri_eff_s8 = None
                else:
                    eri_eff = np.asarray(ao2mo.restore(1, eri_s4_L, n_eff), dtype=float)
                    eri_eff_s8 = np.asarray(ao2mo.restore(8, eri_s4_L, n_eff), dtype=float)
                    del eri_s4_L
                if use_eri_L_cache:
                    _store_cached_eri_L(pyscf_ctx, L, eff_eri_mode, eri_eff, eri_eff_s8, eri_store)
                    owns_eri_store = eri_store is None
                else:
                    owns_eri_store = True

            if is_spin_resolved:
                if has_env:
                    pyscf_ctx._last_jk_cache = ((D_B_a + D_B_b).copy(), J_tot.copy(), (K_a + K_b).copy())
                F_B_a = h + J_tot - K_a
                F_B_b = h + J_tot - K_b
                e_core_B = 0.5 * (
                    float(np.sum(D_B_a * (h + F_B_a))) + float(np.sum(D_B_b * (h + F_B_b)))
                )
                F_B = 0.5 * (F_B_a + F_B_b)
            else:
                if has_env:
                    pyscf_ctx._last_jk_cache = (D_B.copy(), J_DB.copy(), K_DB.copy())
                F_B = h + 2.0 * J_DB - K_DB
                e_core_B = float(np.sum(D_B * (h + F_B)))
        else:
            if is_spin_resolved and has_env:
                D_a_py = ao_map @ D_B_a @ ao_map.T
                D_b_py = ao_map @ D_B_b @ ao_map.T
                vj, vk = scf.hf.get_jk(pyscf_ctx.mol, np.array([D_a_py, D_b_py]))
                J_tot = _back_sym(vj[0] + vj[1])
                K_a = _back_sym(vk[0])
                K_b = _back_sym(vk[1])
                F_B_a = h + J_tot - K_a
                F_B_b = h + J_tot - K_b
                e_core_B = 0.5 * (
                    float(np.sum(D_B_a * (h + F_B_a))) + float(np.sum(D_B_b * (h + F_B_b)))
                )
                F_B = 0.5 * (F_B_a + F_B_b)
            elif is_spin_resolved:
                F_B_a = h.copy()
                F_B_b = h.copy()
                F_B = h.copy()
                e_core_B = 0.0
            else:
                if has_env:
                    D_B_py = ao_map @ D_B @ ao_map.T
                    vj, vk = scf.hf.get_jk(pyscf_ctx.mol, D_B_py)
                    J_DB = _back_sym(vj)
                    K_DB = _back_sym(vk)
                else:
                    J_DB = np.zeros((n_full, n_full), dtype=float)
                    K_DB = np.zeros((n_full, n_full), dtype=float)
                F_B = h + 2.0 * J_DB - K_DB
                e_core_B = float(np.sum(D_B * (h + F_B)))
            eri_s4_A = ao2mo.kernel(pyscf_ctx.mol, ao_map[:, idx_A], aosym="s4")
            eri_AAAA = np.asarray(ao2mo.restore(1, eri_s4_A, n_A), dtype=float)
            del eri_s4_A
    else:
        raise ValueError("embed_from_full_integrals requires full_ints.eri or pyscf_ctx.")

    h_alpha: Optional[np.ndarray] = None
    h_beta: Optional[np.ndarray] = None
    if mode == "exact_backprojected":
        S_eff = L.T @ S @ L
        if is_spin_resolved and F_B_a is not None and F_B_b is not None:
            if smooth_valence_pauli:
                Vp_a = _smooth_valence_pauli_operator(S, F_B_a, D_B_a, D_proj)
                Vp_b = _smooth_valence_pauli_operator(S, F_B_b, D_B_b, D_proj)
                F_eff_a = F_B_a + Vp_a
                F_eff_b = F_B_b + Vp_b
            else:
                F_eff_a = F_B_a
                F_eff_b = F_B_b
            h_eff_a = 0.5 * (L.T @ F_eff_a @ L + (L.T @ F_eff_a @ L).T)
            h_eff_b = 0.5 * (L.T @ F_eff_b @ L + (L.T @ F_eff_b @ L).T)
            h_eff = 0.5 * (h_eff_a + h_eff_b)
            if float(np.max(np.abs(h_eff_a - h_eff_b))) > 1.0e-14:
                h_alpha = h_eff_a
                h_beta = h_eff_b
        else:
            if smooth_valence_pauli and F_B is not None:
                Vp = _smooth_valence_pauli_operator(S, F_B, D_B, D_proj)
                h_eff = L.T @ (F_B + Vp) @ L
            else:
                h_eff = L.T @ F_B @ L
    elif mode == "unprojected_eri":
        S_eff = L.T @ S @ L
        if is_spin_resolved and F_B_a is not None and F_B_b is not None:
            if smooth_valence_pauli:
                Vp_a = _smooth_valence_pauli_operator(S, F_B_a, D_B_a, D_proj)
                Vp_b = _smooth_valence_pauli_operator(S, F_B_b, D_B_b, D_proj)
                F_eff_a = F_B_a + Vp_a
                F_eff_b = F_B_b + Vp_b
            else:
                F_eff_a = F_B_a
                F_eff_b = F_B_b
            h_eff_a = 0.5 * (L.T @ F_eff_a @ L + (L.T @ F_eff_a @ L).T)
            h_eff_b = 0.5 * (L.T @ F_eff_b @ L + (L.T @ F_eff_b @ L).T)
            h_eff = 0.5 * (h_eff_a + h_eff_b)
            if float(np.max(np.abs(h_eff_a - h_eff_b))) > 1.0e-14:
                h_alpha = h_eff_a
                h_beta = h_eff_b
        else:
            if smooth_valence_pauli and F_B is not None:
                Vp = _smooth_valence_pauli_operator(S, F_B, D_B, D_proj)
                h_eff = L.T @ (F_B + Vp) @ L
            else:
                h_eff = L.T @ F_B @ L
        eri_eff = _renormalize_active_eri(S_AA, 0.5 * (S_eff + S_eff.T), eri_AAAA)
    elif mode == "huzinaga_pk":
        S_eff = L.T @ S @ L
        if C_proj_use.shape[1] > 0:
            Gp = 0.5 * (C_proj_use.T @ S @ C_proj_use + (C_proj_use.T @ S @ C_proj_use).T)
            wp, vp = np.linalg.eigh(Gp)
            kp = wp > 1.0e-12
            Gp_inv = (vp[:, kp] / wp[kp][None, :]) @ vp[:, kp].T
            S_AB = I_A.T @ S @ C_proj_use
            E_B = Gp_inv @ (C_proj_use.T @ F_B @ C_proj_use) @ Gp_inv
            h_eff = F_B[np.ix_(idx_A, idx_A)] - S_AB @ E_B @ S_AB.T
        else:
            h_eff = F_B[np.ix_(idx_A, idx_A)]
        eri_eff = _renormalize_active_eri(S_AA, 0.5 * (S_eff + S_eff.T), eri_AAAA)
    elif mode == "bare_fock_no_pk":
        S_eff = S_AA
        if is_spin_resolved and F_B_a is not None and F_B_b is not None:
            h_eff_a = 0.5 * (F_B_a[np.ix_(idx_A, idx_A)] + F_B_a[np.ix_(idx_A, idx_A)].T)
            h_eff_b = 0.5 * (F_B_b[np.ix_(idx_A, idx_A)] + F_B_b[np.ix_(idx_A, idx_A)].T)
            h_eff = 0.5 * (h_eff_a + h_eff_b)
            if float(np.max(np.abs(h_eff_a - h_eff_b))) > 1.0e-14:
                h_alpha = h_eff_a
                h_beta = h_eff_b
        else:
            h_eff = F_B[np.ix_(idx_A, idx_A)]
        eri_eff = eri_AAAA
    else:
        raise ValueError(f"Unknown embedding mode: {mode}")

    if eff_eri_mode == "memmap" and eri_store is None and eri_eff is not None:
        eri_store = MemmapERIStore(n_eff, scratch_dir=scratch_dir)
        eri_store.load_from_dense(eri_eff)
        eri_eff = None
        eri_eff_s8 = None

    S_eff = 0.5 * (S_eff + S_eff.T)
    ws, vs = np.linalg.eigh(S_eff)
    S_eff = (vs * np.maximum(ws, 0.0)) @ vs.T
    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)
    basis_A = [full_ints.basis[i] for i in idx_A]
    atom_of_A = np.asarray(full_ints.atom_of)[idx_A]
    if n_bath > 0:
        atom_of_out = np.concatenate([atom_of_A, np.full(n_bath, -1, dtype=int)])
    else:
        atom_of_out = atom_of_A
    return EmbeddedAOIntegrals(
        basis=basis_A,
        atom_of=atom_of_out,
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=e_core_B + float(full_ints.vnn),
        S_bare=S_AA,
        h_bare=h_AA,
        L_backproj=L,
        h_alpha=h_alpha,
        h_beta=h_beta,
        _eri_s8=eri_eff_s8,
        eri_store=eri_store,
        _owns_eri_store=(
            owns_eri_store
            if (pyscf_ctx is not None and mode == "exact_backprojected" and getattr(full_ints, "eri", None) is None and getattr(full_ints, "eri_store", None) is None)
            else True
        ),
        eri_storage_mode=eff_eri_mode,
        n_bath_orbitals=n_bath,
        C_bath_full=C_bath_orth,
    )


def embed_from_full_integrals(
    full_ints,
    C_env: np.ndarray,
    active_ao_idx: Optional[Sequence[int]] = None,
    mode: str = "exact_backprojected",
    pyscf_ctx: Optional[object] = None,
    *,
    occ_weights: Optional[Sequence[float]] = None,
    C_env_alpha: Optional[np.ndarray] = None,
    C_env_beta: Optional[np.ndarray] = None,
    occ_weights_alpha: Optional[Sequence[float]] = None,
    occ_weights_beta: Optional[Sequence[float]] = None,
    C_env_proj: Optional[np.ndarray] = None,
    smooth_valence_pauli: bool = False,
    C_bath: Optional[np.ndarray] = None,
    eri_storage: str = "auto",
    eri_memory_limit_mb: float = 2048.0,
    scratch_dir: Optional[Union[str, object]] = None,
    cache_eri_L_memmap: bool = False,
) -> EmbeddedAOIntegrals:
    """Construct :class:`EmbeddedAOIntegrals` on ``active_ao_idx`` from a full-system
    integral object ``full_ints`` and frozen doubly occupied environment orbitals ``C_env``
    (shape ``(nao_full, n_env)``).

    Modes:
      * ``"exact_backprojected"`` (Level E1):
            tilde_S = L^T S L,  tilde_h = L^T F^B L,  tilde_eri = L^{x4} eri_full.
        Mathematically isomorphic to running the full system with ``C_env`` frozen in
        ``Xi`` and active orbitals restricted to ``active_ao_idx``.
      * ``"unprojected_eri"`` (Level E2):
            tilde_S = L^T S L,  tilde_h = L^T F^B L,  tilde_eri = W^{x4} eri_AAAA.
        Uses only active-region ERIs ``eri_AAAA`` (renormalized by W so pseudometric-
        orthonormal orbitals conserve unit charge in S_AA) with zero environment ERIs in
        the active 2e tensor.
      * ``"huzinaga_pk"`` (Level E2b):
            tilde_S = L^T S L,
            tilde_h = F^B_AA - S_AB C_B (S_BB^orb)^-1 (C_B^T F^B C_B) (S_BB^orb)^-1 C_B^T S_BA,
            tilde_eri = W^{x4} eri_AAAA.
      * ``"bare_fock_no_pk"`` (Diagnostic control: electrostatic + exchange of B without
        orthogonality projection, demonstrating variational collapse onto B's core).
    """
    S, h = full_ints.S, full_ints.h
    n_full = full_ints.nao
    if active_ao_idx is None:
        active_ao_idx = list(range(n_full))
    if (
        occ_weights is not None
        or C_env_alpha is not None
        or C_env_beta is not None
        or occ_weights_alpha is not None
        or occ_weights_beta is not None
        or C_env_proj is not None
        or smooth_valence_pauli
        or C_bath is not None
    ):
        return _embed_from_full_integrals_weighted_or_spin(
            full_ints,
            C_env,
            active_ao_idx,
            mode,
            pyscf_ctx,
            occ_weights=occ_weights,
            C_env_alpha=C_env_alpha,
            C_env_beta=C_env_beta,
            occ_weights_alpha=occ_weights_alpha,
            occ_weights_beta=occ_weights_beta,
            C_env_proj=C_env_proj,
            smooth_valence_pauli=smooth_valence_pauli,
            C_bath=C_bath,
            eri_storage=eri_storage,
            eri_memory_limit_mb=eri_memory_limit_mb,
            scratch_dir=scratch_dir,
            cache_eri_L_memmap=cache_eri_L_memmap,
        )
    idx_A = np.asarray(active_ao_idx, dtype=int)
    n_A = idx_A.size

    if C_env.shape[1] > 0:
        S_orb = C_env.T @ S @ C_env
        S_orb_inv = np.linalg.inv(S_orb)
        D_B = C_env @ S_orb_inv @ C_env.T
    else:
        S_orb_inv = np.zeros((0, 0))
        D_B = np.zeros((n_full, n_full))

    # Back-projection matrix L: shape (n_full, n_A), mapping tilde_c on A to (1 - D_B S) tilde_c
    I_A = np.zeros((n_full, n_A))
    I_A[idx_A, np.arange(n_A)] = 1.0
    L = I_A - D_B @ (S @ I_A)

    S_AA = S[np.ix_(idx_A, idx_A)]
    h_AA = h[np.ix_(idx_A, idx_A)]
    eri_eff: Optional[np.ndarray] = None
    eri_eff_s8: Optional[np.ndarray] = None
    eri_store: Optional[object] = None

    from phatpsy.eri_storage import MemmapERIStore, resolve_eri_storage

    eff_eri_mode = resolve_eri_storage(n_A, eri_storage, eri_memory_limit_mb)

    if getattr(full_ints, "eri", None) is not None or getattr(full_ints, "eri_store", None) is not None:
        if getattr(full_ints, "eri", None) is not None:
            Jm, Km = full_ints.jk_matrices()
            J_DB = (Jm @ D_B.ravel()).reshape(D_B.shape)
            K_DB = (Km @ D_B.ravel()).reshape(D_B.shape)
        else:
            J_DB, K_DB = full_ints.jk_from_density(D_B)
        F_B = h + 2.0 * J_DB - K_DB
        e_core_B = float(np.sum(D_B * (h + F_B)))

        if mode == "exact_backprojected":
            S_eff = L.T @ S @ L
            h_eff = L.T @ F_B @ L
            dense_full_eri = (
                full_ints.eri
                if getattr(full_ints, "eri", None) is not None
                else full_ints.eri_store.to_dense()
            )
            t = np.einsum("mnls,mp->pnls", dense_full_eri, L, optimize=True)
            t = np.einsum("pnls,nq->pqls", t, L, optimize=True)
            t = np.einsum("pqls,lr->pqrs", t, L, optimize=True)
            eri_eff = np.einsum("pqrs,st->pqrt", t, L, optimize=True)
        else:
            dense_full_eri = (
                full_ints.eri
                if getattr(full_ints, "eri", None) is not None
                else full_ints.eri_store.to_dense()
            )
            eri_AAAA = dense_full_eri[np.ix_(idx_A, idx_A, idx_A, idx_A)]
    elif pyscf_ctx is not None:
        from pyscf import ao2mo, scf
        from phatpsy.multicenter_integrals import (
            _pyscf_jk_and_ao2mo_direct_parallel,
            build_pyscf_eri_s8_parallel,
            pyscf_direct_jk,
        )

        ao_map = pyscf_ctx.ao_map
        nao_py = int(ao_map.shape[0])
        D_B_py = ao_map @ D_B @ ao_map.T if C_env.shape[1] > 0 else np.zeros((nao_py, nao_py))

        if mode == "exact_backprojected":
            L_py = ao_map @ L
            allow_memmap_cache = bool(
                cache_eri_L_memmap or getattr(pyscf_ctx, "_cache_memmap_eri_L", False)
            )
            use_eri_L_cache = (eff_eri_mode != "memmap") or allow_memmap_cache
            cached_L_eri = (
                _lookup_cached_eri_L(pyscf_ctx, L, eff_eri_mode)
                if use_eri_L_cache
                else None
            )
            owns_eri_store = True
            if cached_L_eri is not None:
                eri_eff, eri_eff_s8, eri_store, L_cached = cached_L_eri
                L = L_cached
                owns_eri_store = eri_store is None
                pyscf_ctx._eri_L_cache_hits = int(getattr(pyscf_ctx, "_eri_L_cache_hits", 0)) + 1
                if C_env.shape[1] > 0:
                    if nao_py <= _PYSCF_INCORE_AO_LIMIT:
                        eri_s8_full = getattr(pyscf_ctx, "_eri_s8", None)
                        if eri_s8_full is None:
                            eri_s8_full = build_pyscf_eri_s8_parallel(
                                pyscf_ctx.mol,
                                fixed_atom_indices=getattr(pyscf_ctx, "fixed_atom_indices", None),
                            )
                            pyscf_ctx._eri_s8 = eri_s8_full
                        vj, vk = scf._vhf.incore(eri_s8_full, D_B_py, 1, 1, 1)
                    else:
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx, D_B_py, incremental_key="closed_env"
                        )
                else:
                    vj = np.zeros((nao_py, nao_py), dtype=float)
                    vk = np.zeros((nao_py, nao_py), dtype=float)
            else:
                pyscf_ctx._eri_L_cache_misses = int(getattr(pyscf_ctx, "_eri_L_cache_misses", 0)) + 1
                if nao_py <= _PYSCF_INCORE_AO_LIMIT:
                    eri_s8_full = getattr(pyscf_ctx, "_eri_s8", None)
                    if eri_s8_full is None:
                        eri_s8_full = build_pyscf_eri_s8_parallel(
                            pyscf_ctx.mol,
                            fixed_atom_indices=getattr(pyscf_ctx, "fixed_atom_indices", None),
                        )
                        pyscf_ctx._eri_s8 = eri_s8_full
                    if C_env.shape[1] > 0:
                        vj, vk = scf._vhf.incore(eri_s8_full, D_B_py, 1, 1, 1)
                    else:
                        vj = np.zeros((nao_py, nao_py), dtype=float)
                        vk = np.zeros((nao_py, nao_py), dtype=float)
                    eri_s4_L = np.asarray(ao2mo.incore.full(eri_s8_full, L_py, compact=True), dtype=float)
                else:
                    if eff_eri_mode == "memmap":
                        eri_store = MemmapERIStore(n_A, scratch_dir=scratch_dir)
                        _, _, _ = _pyscf_jk_and_ao2mo_direct_parallel(
                            pyscf_ctx.mol,
                            np.zeros((nao_py, nao_py), dtype=float),
                            mo_L_py=L_py,
                            eri_s4_out=eri_store.s4,
                            compute_jk=False,
                        )
                        eri_s4_L = None
                    else:
                        _, _, eri_s4_L = _pyscf_jk_and_ao2mo_direct_parallel(
                            pyscf_ctx.mol,
                            np.zeros((nao_py, nao_py), dtype=float),
                            mo_L_py=L_py,
                            compute_jk=False,
                        )
                    if C_env.shape[1] > 0:
                        vj, vk = pyscf_direct_jk(
                            pyscf_ctx, D_B_py, incremental_key="closed_env"
                        )
                    else:
                        vj = np.zeros((nao_py, nao_py), dtype=float)
                        vk = np.zeros((nao_py, nao_py), dtype=float)
                if eff_eri_mode == "memmap":
                    if eri_store is None:
                        eri_store = MemmapERIStore(n_A, scratch_dir=scratch_dir)
                        eri_store.load_from_s4(eri_s4_L)
                        del eri_s4_L
                    eri_eff = None
                    eri_eff_s8 = None
                else:
                    eri_eff = np.asarray(ao2mo.restore(1, eri_s4_L, n_A), dtype=float)
                    eri_eff_s8 = np.asarray(ao2mo.restore(8, eri_s4_L, n_A), dtype=float)
                    del eri_s4_L
                if use_eri_L_cache:
                    _store_cached_eri_L(pyscf_ctx, L, eff_eri_mode, eri_eff, eri_eff_s8, eri_store)
                    owns_eri_store = eri_store is None
                else:
                    owns_eri_store = True
            J_DB = (
                0.5 * ((ao_map.T @ np.asarray(vj, dtype=float) @ ao_map) + (ao_map.T @ np.asarray(vj, dtype=float) @ ao_map).T)
                if C_env.shape[1] > 0
                else np.zeros((n_full, n_full))
            )
            K_DB = (
                0.5 * ((ao_map.T @ np.asarray(vk, dtype=float) @ ao_map) + (ao_map.T @ np.asarray(vk, dtype=float) @ ao_map).T)
                if C_env.shape[1] > 0
                else np.zeros((n_full, n_full))
            )
            if C_env.shape[1] > 0:
                pyscf_ctx._last_jk_cache = (D_B.copy(), J_DB.copy(), K_DB.copy())
            F_B = h + 2.0 * J_DB - K_DB
            e_core_B = float(np.sum(D_B * (h + F_B)))
            S_eff = L.T @ S @ L
            h_eff = L.T @ F_B @ L
        else:
            if C_env.shape[1] > 0:
                vj, vk = scf.hf.get_jk(pyscf_ctx.mol, D_B_py)
                J_DB = ao_map.T @ vj @ ao_map
                K_DB = ao_map.T @ vk @ ao_map
            else:
                J_DB = np.zeros((n_full, n_full))
                K_DB = np.zeros((n_full, n_full))
            F_B = h + 2.0 * J_DB - K_DB
            e_core_B = float(np.sum(D_B * (h + F_B)))
            eri_s4_A = ao2mo.kernel(pyscf_ctx.mol, ao_map[:, idx_A], aosym="s4")
            eri_AAAA = np.asarray(ao2mo.restore(1, eri_s4_A, n_A), dtype=float)
            del eri_s4_A
    else:
        raise ValueError("embed_from_full_integrals requires full_ints.eri or pyscf_ctx.")

    if mode == "exact_backprojected":
        pass
    elif mode == "unprojected_eri":
        S_eff = L.T @ S @ L
        h_eff = L.T @ F_B @ L
        eri_eff = _renormalize_active_eri(S_AA, 0.5 * (S_eff + S_eff.T), eri_AAAA)
    elif mode == "huzinaga_pk":
        S_eff = L.T @ S @ L
        E_B = S_orb_inv @ (C_env.T @ F_B @ C_env) @ S_orb_inv
        S_AB = I_A.T @ S @ C_env
        h_eff = F_B[np.ix_(idx_A, idx_A)] - S_AB @ E_B @ S_AB.T
        eri_eff = _renormalize_active_eri(S_AA, 0.5 * (S_eff + S_eff.T), eri_AAAA)
    elif mode == "bare_fock_no_pk":
        S_eff = S_AA
        h_eff = F_B[np.ix_(idx_A, idx_A)]
        eri_eff = eri_AAAA
    else:
        raise ValueError(f"Unknown embedding mode: {mode}")

    if eff_eri_mode == "memmap" and eri_store is None and eri_eff is not None:
        eri_store = MemmapERIStore(n_A, scratch_dir=scratch_dir)
        eri_store.load_from_dense(eri_eff)
        eri_eff = None
        eri_eff_s8 = None

    S_eff = 0.5 * (S_eff + S_eff.T)
    ws, vs = np.linalg.eigh(S_eff)
    S_eff = (vs * np.maximum(ws, 0.0)) @ vs.T
    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)
    basis_A = [full_ints.basis[i] for i in idx_A]
    atom_of_A = np.asarray(full_ints.atom_of)[idx_A]
    return EmbeddedAOIntegrals(
        basis=basis_A,
        atom_of=atom_of_A,
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=e_core_B + float(full_ints.vnn),
        S_bare=S_AA,
        h_bare=h_AA,
        L_backproj=L,
        _eri_s8=eri_eff_s8,
        eri_store=eri_store,
        _owns_eri_store=(
            owns_eri_store
            if (pyscf_ctx is not None and mode == "exact_backprojected" and getattr(full_ints, "eri", None) is None and getattr(full_ints, "eri_store", None) is None)
            else True
        ),
        eri_storage_mode=eff_eri_mode,
    )


# ---------------------------------------------------------------------------
# ERI-free embedding of an active region in one-center PHATPSY environment atoms
# ---------------------------------------------------------------------------

def spherical_atomic_rhf_orbitals(
    z_nuc: float,
    basis: Sequence[STO],
    shell_occs_by_l: Dict[int, Sequence[float]],
    return_occs: Optional[Dict[int, int]] = None,
    max_iter: int = 160,
    tol: float = 1e-13,
) -> np.ndarray:
    """Solve spherically averaged atomic RHF/ROHF in symmetric ``(l, m)`` blocks.

    Each radial shell ``k`` within angular momentum ``l`` is populated equally across
    all ``2l + 1`` magnetic sublevels ``m`` with ``shell_occs_by_l[l][k]`` total electrons
    in ``[0, 2]``, keeping ``J(D) - 0.5 K(D)`` strictly rotationally invariant.
    """
    S, T, V, eri = one_center_ao_matrices(basis, z_nuc)
    h = T + V
    n = len(basis)
    Jm = eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)

    # Group AOs by (l, m) with canonical eigensolver X_lm
    channels: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    l_vals = sorted(set(int(f.l) for f in basis))
    for l_q in l_vals:
        for m_q in range(-l_q, l_q + 1):
            idx_lm = np.array(
                [i for i, f in enumerate(basis) if int(f.l) == l_q and int(f.m) == m_q],
                dtype=int,
            )
            if idx_lm.size == 0:
                continue
            S_lm = 0.5 * (S[np.ix_(idx_lm, idx_lm)] + S[np.ix_(idx_lm, idx_lm)].T)
            w_lm, v_lm = np.linalg.eigh(S_lm)
            keep = w_lm > 1e-12
            X_lm = (v_lm[:, keep] / np.sqrt(w_lm[keep])) @ v_lm[:, keep].T
            channels.append((l_q, m_q, idx_lm, X_lm))

    def _solve_fock(F_mat: np.ndarray) -> Tuple[np.ndarray, Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]]:
        D_tot = np.zeros((n, n), dtype=float)
        mos: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        for l_q, m_q, idx_lm, X_lm in channels:
            F_lm = 0.5 * (F_mat[np.ix_(idx_lm, idx_lm)] + F_mat[np.ix_(idx_lm, idx_lm)].T)
            eps_lm, U_lm = np.linalg.eigh(X_lm.T @ F_lm @ X_lm)
            C_lm = X_lm @ U_lm
            for k in range(C_lm.shape[1]):
                col = C_lm[:, k]
                if col[int(np.argmax(np.abs(col)))] < 0.0:
                    C_lm[:, k] = -col
            mos[(l_q, m_q)] = (eps_lm, C_lm)
            occs = shell_occs_by_l.get(l_q, ())
            for k, occ_val in enumerate(occs):
                if k < C_lm.shape[1] and occ_val > 0.0:
                    vec = np.zeros(n, dtype=float)
                    vec[idx_lm] = C_lm[:, k]
                    D_tot += float(occ_val) * np.outer(vec, vec)
        return D_tot, mos

    D, mos = _solve_fock(h)
    for _ in range(max_iter):
        F = h + (Jm @ D.ravel() - 0.5 * (Km @ D.ravel())).reshape(n, n)
        D_new, mos_new = _solve_fock(F)
        diff = float(np.linalg.norm(D_new - D))
        D = 0.5 * D + 0.5 * D_new
        mos = mos_new
        if diff < tol:
            break

    # Final diagonalization at converged density for clean orthogonal MOs
    F_fin = h + (Jm @ D.ravel() - 0.5 * (Km @ D.ravel())).reshape(n, n)
    _, mos = _solve_fock(F_fin)

    cols_with_eps: List[Tuple[float, np.ndarray]] = []
    for l_q, m_q, idx_lm, _ in channels:
        eps_lm, C_lm = mos[(l_q, m_q)]
        if return_occs is not None:
            n_take = int(return_occs.get(l_q, 0))
        else:
            n_take = sum(1 for v in shell_occs_by_l.get(l_q, ()) if v > 0.0)
        for k in range(min(n_take, C_lm.shape[1])):
            vec = np.zeros(n, dtype=float)
            vec[idx_lm] = C_lm[:, k]
            cols_with_eps.append((float(eps_lm[k]), vec))

    cols_with_eps.sort(key=lambda item: item[0])
    if not cols_with_eps:
        return np.zeros((n, 0), dtype=float)
    return np.column_stack([vec for _, vec in cols_with_eps])


@dataclass
class FrozenEnvironmentAtom:
    """A frozen environment atom/ion B (or frozen core shell on an atom),
    defined strictly by its one-center STO basis and occupied orbital coefficients.
    Supports both closed-shell (``occ_weights = None`` -> all columns weight 1.0, i.e., 2e per orbital)
    and spin-polarized/ROHF environment states (``occ_weights[b] = 0.5 * (n_alpha + n_beta)``)."""
    z_nuc: float
    center: Tuple[float, float, float]
    basis: List[STO]
    C_occ: np.ndarray            # shape (nao_B, n_occ_B), orthonormal one-center occupied orbitals
    occ_weights: Optional[np.ndarray] = None  # shape (n_occ_B,), 1.0 for doubly occupied, 0.5 for singly occupied
    C_occ_alpha: Optional[np.ndarray] = None  # optional spin-resolved alpha occupied orbitals (nao_B, n_alpha_B)
    C_occ_beta: Optional[np.ndarray] = None   # optional spin-resolved beta occupied orbitals (nao_B, n_beta_B)
    occ_weights_alpha: Optional[np.ndarray] = None  # optional per-orbital alpha occupations (n_alpha_B,)
    occ_weights_beta: Optional[np.ndarray] = None   # optional per-orbital beta occupations (n_beta_B,)

    @property
    def has_spin_channels(self) -> bool:
        """Return True when explicit spin-resolved alpha/beta orbital channels are attached."""
        return self.C_occ_alpha is not None or self.C_occ_beta is not None

    def spin_channels(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(C_alpha, w_alpha, C_beta, w_beta)`` for this environment atom."""
        n_ao = len(self.basis)
        if self.has_spin_channels:
            C_a = (
                np.asarray(self.C_occ_alpha, dtype=float)
                if self.C_occ_alpha is not None
                else np.zeros((n_ao, 0), dtype=float)
            )
            C_b = (
                np.asarray(self.C_occ_beta, dtype=float)
                if self.C_occ_beta is not None
                else np.zeros((n_ao, 0), dtype=float)
            )
            w_a = (
                np.asarray(self.occ_weights_alpha, dtype=float)
                if self.occ_weights_alpha is not None
                else np.ones(C_a.shape[1], dtype=float)
            )
            w_b = (
                np.asarray(self.occ_weights_beta, dtype=float)
                if self.occ_weights_beta is not None
                else np.ones(C_b.shape[1], dtype=float)
            )
            return C_a, w_a, C_b, w_b
        C_c = np.asarray(self.C_occ, dtype=float)
        w_c = (
            np.asarray(self.occ_weights, dtype=float)
            if self.occ_weights is not None
            else np.ones(C_c.shape[1], dtype=float)
        )
        return C_c, w_c, C_c, w_c

    def spin_densities(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return metric-orthonormal one-center ``(D_alpha, D_beta)`` matrices."""
        S_EE, _, _, _ = one_center_ao_matrices(self.basis, self.z_nuc)
        C_a, w_a, C_b, w_b = self.spin_channels()
        D_a, _ = _weighted_orth_density(S_EE, C_a, w_a)
        D_b, _ = _weighted_orth_density(S_EE, C_b, w_b)
        return D_a, D_b

    def electron_counts(self) -> Tuple[float, float, float]:
        """Return ``(n_alpha, n_beta, n_total)`` via ``Tr(D_sigma S_EE)``."""
        S_EE, _, _, _ = one_center_ao_matrices(self.basis, self.z_nuc)
        D_a, D_b = self.spin_densities()
        n_a = float(np.sum(D_a * S_EE))
        n_b = float(np.sum(D_b * S_EE))
        return n_a, n_b, n_a + n_b

    def spin_density_norm(self) -> float:
        """Gauge-invariant Löwdin-basis spin-density norm ``||S^{1/2}(D_a - D_b)S^{1/2}||_F``."""
        S_EE, _, _, _ = one_center_ao_matrices(self.basis, self.z_nuc)
        D_a, D_b = self.spin_densities()
        S_sym = 0.5 * (S_EE + S_EE.T)
        ws, vs = np.linalg.eigh(S_sym)
        keep = ws > 1.0e-12
        if not np.any(keep):
            return 0.0
        S_half = (vs[:, keep] * np.sqrt(ws[keep])[None, :]) @ vs[:, keep].T
        return float(np.linalg.norm(S_half @ (D_a - D_b) @ S_half, ord="fro"))

    def closed_projector_orbitals(self, occ_tol: float = 0.95) -> np.ndarray:
        """Return ``S_EE``-orthonormal closed-shell orbitals defining the common projector ``L``.

        For spin-restricted closed-shell atoms (no spin channels and no ``occ_weights``),
        returns ``C_occ`` directly. Otherwise diagonalizes ``S^{1/2} ((D_a + D_b)/2) S^{1/2}``
        and retains eigenvectors with average occupation ``>= occ_tol`` (strictly gauge-invariant).
        """
        if not self.has_spin_channels and self.occ_weights is None:
            return self.C_occ.copy()
        S_EE, _, _, _ = one_center_ao_matrices(self.basis, self.z_nuc)
        D_a, D_b = self.spin_densities()
        _, C_proj = _closed_projector_from_avg_density(S_EE, 0.5 * (D_a + D_b), occ_tol=occ_tol)
        return C_proj

    def core_projector_orbitals(self, n_core: Optional[int] = None) -> np.ndarray:
        """Return ``S_EE``-orthonormal frozen noble-gas core orbitals (constant rank).

        Strictly ``O(3)``-invariant and independent of valence occupations, eliminating the
        discontinuous ``occ_tol=0.95`` projector rank jump on mixed-valence metals.
        """
        nc = _noble_gas_core_count(self.z_nuc) if n_core is None else int(n_core)
        if nc <= 0:
            return np.zeros((len(self.basis), 0), dtype=float)
        if len(self.basis) < nc:
            raise ValueError(
                f"Cannot build {nc} core projector orbitals from basis of size {len(self.basis)}."
            )
        core_env = FrozenEnvironmentAtom.from_atomic_rhf(
            float(self.z_nuc), self.center, self.basis, n_occ=nc
        )
        return core_env.C_occ.copy()

    def with_spin_flip(
        self,
        warn_zero_spin: bool = True,
        tol: float = 1.0e-8,
    ) -> "FrozenEnvironmentAtom":
        """Return a copy with alpha and beta channels swapped (relative ``spin_flip``)."""
        sn = self.spin_density_norm()
        if warn_zero_spin and sn < tol:
            warnings.warn(
                f"spin_flip requested on spectator atom (Z={int(round(self.z_nuc))}) "
                f"with near-zero spin density (||S^(1/2)(D_a-D_b)S^(1/2)||_F = {sn:.3e} < {tol:.1e}); "
                "alpha<->beta swap is a no-op.",
                UserWarning,
                stacklevel=2,
            )
        C_a, w_a, C_b, w_b = self.spin_channels()
        return FrozenEnvironmentAtom(
            z_nuc=float(self.z_nuc),
            center=tuple(float(c) for c in self.center),
            basis=list(self.basis),
            C_occ=self.C_occ.copy(),
            occ_weights=(self.occ_weights.copy() if self.occ_weights is not None else None),
            C_occ_alpha=C_b.copy(),
            C_occ_beta=C_a.copy(),
            occ_weights_alpha=w_b.copy(),
            occ_weights_beta=w_a.copy(),
        )

    def transformed(
        self,
        target_center: Sequence[float],
        *,
        symmetry_op: Union[int, str, None] = None,
        symmetry_axis: Union[int, str, Sequence[float], None] = None,
        symmetry_matrix: Optional[Any] = None,
        spin_flip: bool = False,
        warn_zero_spin: bool = True,
    ) -> "FrozenEnvironmentAtom":
        """Return a parent-relative ``O(3)``-transformed copy on the same STO basis."""
        from phatpsy.symmetry_ops import transform_and_transfer_frozen_env

        env_out, _ = transform_and_transfer_frozen_env(
            self,
            self.basis,
            target_center,
            symmetry_op=symmetry_op,
            symmetry_axis=symmetry_axis,
            symmetry_matrix=symmetry_matrix,
            spin_flip=spin_flip,
            basis_mismatch="error",
            warn_zero_spin=warn_zero_spin,
        )
        return env_out

    def transfer_to_basis(
        self,
        target_basis: Sequence[STO],
        target_center: Sequence[float],
        *,
        symmetry_op: Union[int, str, None] = None,
        symmetry_axis: Union[int, str, Sequence[float], None] = None,
        symmetry_matrix: Optional[Any] = None,
        spin_flip: bool = False,
        basis_mismatch: str = "error",
        warn_zero_spin: bool = True,
        overlap_warn_threshold: float = 0.90,
    ) -> Tuple["FrozenEnvironmentAtom", Dict[str, Any]]:
        """Transform and transfer this environment atom onto ``target_basis`` at ``target_center``."""
        from phatpsy.symmetry_ops import transform_and_transfer_frozen_env

        return transform_and_transfer_frozen_env(
            self,
            target_basis,
            target_center,
            symmetry_op=symmetry_op,
            symmetry_axis=symmetry_axis,
            symmetry_matrix=symmetry_matrix,
            spin_flip=spin_flip,
            basis_mismatch=basis_mismatch,
            warn_zero_spin=warn_zero_spin,
            overlap_warn_threshold=overlap_warn_threshold,
        )

    @classmethod
    def from_atomic_rohf(
        cls,
        z_nuc: float,
        center: Sequence[float],
        basis: Sequence[STO],
        n_alpha: Optional[int] = None,
        n_beta: Optional[int] = None,
        *,
        spin_flip: bool = False,
    ) -> "FrozenEnvironmentAtom":
        """Solve a one-center spin-resolved atomic reference and freeze ``(C_alpha, C_beta)``.

        For neutral Ni (``Z=28``, default ``15 alpha / 13 beta``), solves the exact
        symmetry-preserving ``(l, m)``-block ROHF ``[Ar] 3d^8 4s^2`` (``^3F, M_S = +1``)
        configuration on any supplied STO basis (``SZ``, ``SZP``, ``DZ``, ``DZP``, ...),
        yielding exact ``15.0`` alpha, ``13.0`` beta, and ``28.000`` total electrons.
        """
        z_int = int(round(float(z_nuc)))
        default_counts: Dict[int, Tuple[int, int]] = {
            1: (1, 0),
            2: (1, 1),
            3: (2, 1),
            4: (2, 2),
            5: (3, 2),
            6: (4, 2),
            7: (5, 2),
            8: (5, 3),
            9: (5, 4),
            10: (5, 5),
            26: (15, 11),
            27: (15, 12),
            28: (15, 13),
            29: (15, 14),
            30: (15, 15),
        }
        if n_alpha is None or n_beta is None:
            def_a, def_b = default_counts.get(z_int, (z_int - z_int // 2, z_int // 2))
            if n_alpha is None:
                n_alpha = def_a
            if n_beta is None:
                n_beta = def_b
        na = int(n_alpha)
        nb = int(n_beta)
        n_ao = len(basis)
        if na < 0 or na > n_ao or nb < 0 or nb > n_ao:
            raise ValueError(
                f"Invalid atomic occupations (n_alpha={na}, n_beta={nb}) for Z={z_int} "
                f"with {n_ao} basis functions."
            )

        c_tup = tuple(float(c) for c in center)
        if na == nb:
            env = cls.from_atomic_rhf(z_nuc, c_tup, basis, n_occ=na)
            env = cls(
                z_nuc=env.z_nuc,
                center=env.center,
                basis=env.basis,
                C_occ=env.C_occ.copy(),
                occ_weights=np.ones(na, dtype=float),
                C_occ_alpha=env.C_occ.copy(),
                C_occ_beta=env.C_occ.copy(),
                occ_weights_alpha=np.ones(na, dtype=float),
                occ_weights_beta=np.ones(nb, dtype=float),
            )
            return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env

        S, T, V, eri = one_center_ao_matrices(basis, z_nuc)
        S_sym = 0.5 * (S + S.T)
        h = 0.5 * ((T + V) + (T + V).T)
        Jm = eri.reshape(n_ao * n_ao, n_ao * n_ao)
        Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n_ao * n_ao, n_ao * n_ao)

        def _jk_one(D_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            df = D_mat.ravel()
            return (Jm @ df).reshape(n_ao, n_ao), (Km @ df).reshape(n_ao, n_ao)

        def _canon_sign(C_mat: np.ndarray) -> np.ndarray:
            out = C_mat.copy()
            for k in range(out.shape[1]):
                if out[int(np.argmax(np.abs(out[:, k]))), k] < 0.0:
                    out[:, k] = -out[:, k]
            return out

        def _solve_lm_block(F_mat: np.ndarray, idxs: List[int], k_occ: int) -> np.ndarray:
            idx_arr = np.asarray(idxs, dtype=int)
            S_sub = 0.5 * (S_sym[np.ix_(idx_arr, idx_arr)] + S_sym[np.ix_(idx_arr, idx_arr)].T)
            F_sub = 0.5 * (F_mat[np.ix_(idx_arr, idx_arr)] + F_mat[np.ix_(idx_arr, idx_arr)].T)
            ws, vs = np.linalg.eigh(S_sub)
            X_sub = (vs * (ws ** -0.5)[None, :]) @ vs.T
            _, U_sub = np.linalg.eigh(0.5 * (X_sub.T @ F_sub @ X_sub + (X_sub.T @ F_sub @ X_sub).T))
            C_sub = X_sub @ U_sub[:, :k_occ]
            C_full = np.zeros((n_ao, k_occ), dtype=float)
            C_full[idx_arr, :] = C_sub
            return _canon_sign(C_full)

        if z_int == 28 and {na, nb} == {15, 13}:
            lm_groups: Dict[Tuple[int, int], List[int]] = {}
            for j, f in enumerate(basis):
                lm_groups.setdefault((int(f.l), int(f.m)), []).append(j)
            closed_spec: List[Tuple[Tuple[int, int], int]] = [
                ((0, 0), 4),
                ((1, -1), 2),
                ((1, 0), 2),
                ((1, 1), 2),
                ((2, 2), 1),
                ((2, 1), 1),
                ((2, -1), 1),
            ]
            open_spec: List[Tuple[Tuple[int, int], int]] = [
                ((2, 0), 1),
                ((2, -2), 1),
            ]
            for lm, k_req in closed_spec + open_spec:
                if len(lm_groups.get(lm, [])) < k_req:
                    raise ValueError(
                        f"Ni ROHF basis lacks sufficient functions in (l, m)={lm} "
                        f"(need {k_req}, have {len(lm_groups.get(lm, []))})."
                    )

            # Seed from bare 1e Hamiltonian in each symmetry block
            closed_cols = [_solve_lm_block(h, lm_groups[lm], k_req) for lm, k_req in closed_spec]
            open_cols = [_solve_lm_block(h, lm_groups[lm], k_req) for lm, k_req in open_spec]
            C_closed = np.column_stack(closed_cols)
            C_open = np.column_stack(open_cols)
            D_a = C_closed @ C_closed.T + C_open @ C_open.T
            D_b = C_closed @ C_closed.T

            for _ in range(200):
                J_t, K_a = _jk_one(D_a)
                J_b, K_b = _jk_one(D_b)
                J_tot = J_t + J_b
                F_a = 0.5 * ((h + J_tot - K_a) + (h + J_tot - K_a).T)
                F_b = 0.5 * ((h + J_tot - K_b) + (h + J_tot - K_b).T)
                F_closed = 0.5 * (F_a + F_b)
                closed_cols = [_solve_lm_block(F_closed, lm_groups[lm], k_req) for lm, k_req in closed_spec]
                open_cols = [_solve_lm_block(F_a, lm_groups[lm], k_req) for lm, k_req in open_spec]
                C_closed_new = np.column_stack(closed_cols)
                C_open_new = np.column_stack(open_cols)
                D_a_new = C_closed_new @ C_closed_new.T + C_open_new @ C_open_new.T
                D_b_new = C_closed_new @ C_closed_new.T
                diff = float(np.linalg.norm(D_a_new - D_a) + np.linalg.norm(D_b_new - D_b))
                C_closed, C_open = C_closed_new, C_open_new
                if diff < 1.0e-12:
                    D_a, D_b = D_a_new, D_b_new
                    break
                D_a = 0.5 * D_a + 0.5 * D_a_new
                D_b = 0.5 * D_b + 0.5 * D_b_new

            C_occ = np.column_stack([C_closed, C_open])
            occ_weights = np.array([1.0] * 13 + [0.5] * 2, dtype=float)
            C_a = C_occ.copy()
            w_a = np.ones(15, dtype=float)
            C_b = C_closed.copy()
            w_b = np.ones(13, dtype=float)
            if na == 13 and nb == 15:
                C_a, w_a, C_b, w_b = C_b, w_b, C_a, w_a
            env = cls(
                float(z_nuc),
                c_tup,
                list(basis),
                C_occ,
                occ_weights,
                C_occ_alpha=C_a,
                C_occ_beta=C_b,
                occ_weights_alpha=w_a,
                occ_weights_beta=w_b,
            )
            return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env

        # General open-shell one-center atomic UHF fallback
        ws, vs = np.linalg.eigh(S_sym)
        keep_s = ws > 1.0e-12
        X = (vs[:, keep_s] * (ws[keep_s] ** -0.5)[None, :]) @ vs[:, keep_s].T
        _, U0 = np.linalg.eigh(0.5 * (X.T @ h @ X + (X.T @ h @ X).T))
        C_a = _canon_sign(X @ U0[:, :na])
        C_b = _canon_sign(X @ U0[:, :nb])
        D_a = C_a @ C_a.T
        D_b = C_b @ C_b.T
        for _ in range(200):
            J_a, K_a = _jk_one(D_a)
            J_b, K_b = _jk_one(D_b)
            J_tot = J_a + J_b
            F_a = 0.5 * ((h + J_tot - K_a) + (h + J_tot - K_a).T)
            F_b = 0.5 * ((h + J_tot - K_b) + (h + J_tot - K_b).T)
            _, U_a = np.linalg.eigh(0.5 * (X.T @ F_a @ X + (X.T @ F_a @ X).T))
            _, U_b = np.linalg.eigh(0.5 * (X.T @ F_b @ X + (X.T @ F_b @ X).T))
            C_a_new = _canon_sign(X @ U_a[:, :na])
            C_b_new = _canon_sign(X @ U_b[:, :nb])
            D_a_new = C_a_new @ C_a_new.T
            D_b_new = C_b_new @ C_b_new.T
            diff = float(np.linalg.norm(D_a_new - D_a) + np.linalg.norm(D_b_new - D_b))
            C_a, C_b = C_a_new, C_b_new
            if diff < 1.0e-12:
                D_a, D_b = D_a_new, D_b_new
                break
            D_a = 0.5 * D_a + 0.5 * D_a_new
            D_b = 0.5 * D_b + 0.5 * D_b_new

        S_half = (vs[:, keep_s] * np.sqrt(ws[keep_s])[None, :]) @ vs[:, keep_s].T
        S_mhalf = (vs[:, keep_s] / np.sqrt(ws[keep_s])[None, :]) @ vs[:, keep_s].T
        M_avg = S_half @ (0.5 * (D_a + D_b)) @ S_half
        M_avg = 0.5 * (M_avg + M_avg.T)
        w_n, v_n = np.linalg.eigh(M_avg)
        keep_n = w_n > 1.0e-10
        order = np.argsort(w_n[keep_n])[::-1]
        C_occ = _canon_sign(S_mhalf @ v_n[:, keep_n][:, order]) if np.any(keep_n) else np.zeros((n_ao, 0), dtype=float)
        occ_weights = np.clip(w_n[keep_n][order], 0.0, 1.0) if np.any(keep_n) else np.zeros(0, dtype=float)
        env = cls(
            float(z_nuc),
            c_tup,
            list(basis),
            C_occ,
            occ_weights,
            C_occ_alpha=C_a,
            C_occ_beta=C_b,
            occ_weights_alpha=np.ones(na, dtype=float),
            occ_weights_beta=np.ones(nb, dtype=float),
        )
        return env.with_spin_flip(warn_zero_spin=True) if spin_flip else env

    @classmethod
    def from_atomic_rhf(cls, z_nuc: float, center: Sequence[float], basis: Sequence[STO], n_occ: int):
        """Solve the exact one-center atomic RHF problem on ``basis`` and freeze the
        lowest ``n_occ`` doubly occupied orbitals."""
        z_int = int(round(float(z_nuc)))
        if 21 <= z_int <= 30 and n_occ == 9:
            # Neutral [Ar] 3d^(Z-20) 4s^2 spherical screening for active transition-metal core
            d_occ = max(0.0, float(z_int - 20) / 5.0)
            C = spherical_atomic_rhf_orbitals(
                z_nuc,
                basis,
                shell_occs_by_l={0: [2.0, 2.0, 2.0, 2.0], 1: [2.0, 2.0], 2: [d_occ]},
                return_occs={0: 3, 1: 2, 2: 0},
            )
            return cls(float(z_nuc), tuple(float(c) for c in center), list(basis), C)
        if z_int == 28 and n_occ == 14:
            # Neutral closed-shell [Ar] 3d^10 spherical configuration for spectator Ni
            C = spherical_atomic_rhf_orbitals(
                z_nuc,
                basis,
                shell_occs_by_l={0: [2.0, 2.0, 2.0], 1: [2.0, 2.0], 2: [2.0]},
                return_occs={0: 3, 1: 2, 2: 1},
            )
            return cls(float(z_nuc), tuple(float(c) for c in center), list(basis), C)

        S, T, V, eri = one_center_ao_matrices(basis, z_nuc)
        h = T + V
        n = len(basis)
        Jm = eri.reshape(n * n, n * n)
        Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
        w, v = np.linalg.eigh(S)
        X = v @ np.diag(w ** -0.5) @ v.T
        _, U = np.linalg.eigh(X.T @ h @ X)
        C = X @ U[:, :n_occ]
        for _ in range(100):
            D = C @ C.T
            F = h + (2.0 * (Jm @ D.ravel()) - (Km @ D.ravel())).reshape(n, n)
            eps, U = np.linalg.eigh(X.T @ F @ X)
            C_new = X @ U[:, :n_occ]
            if np.linalg.norm(C_new @ C_new.T - D) < 1e-12:
                C = C_new
                break
            C = C_new
        for k in range(C.shape[1]):
            if C[int(np.argmax(np.abs(C[:, k]))), k] < 0.0:
                C[:, k] = -C[:, k]
        return cls(float(z_nuc), tuple(float(c) for c in center), list(basis), C)

    @classmethod
    def from_embedded_state_dict(
        cls,
        raw: Union[Mapping[str, Any], Any],
        center: Sequence[float],
        basis_name: Optional[str] = "DZP",
        occ_threshold: float = 0.5,
        *,
        basis_mismatch: str = "error",
    ) -> "FrozenEnvironmentAtom":
        """Build a spin-polarized or closed-shell :class:`FrozenEnvironmentAtom` directly
        from an in-memory ``EmbeddedAtomState`` or dict (zero temporary-file I/O).

        Supports:
        * **Lossless v2** payloads carrying ``spin_channels`` (``alpha``/``beta`` natural
          orbitals with arbitrary fractional occupations down to ``1e-12``; no ``occ_threshold``
          truncation and no Cholesky coupling).
        * **Legacy / Stage 5 v1** payloads carrying ``orbitals`` with ``[isto, ml, c_a, c_b]``
          or dict entries (preserving existing ``occ_threshold`` behavior).

        Basis matching compares the source ``basis_functions`` against ``target_basis``
        via :func:`phatpsy.symmetry_ops.match_sto_bases`. Under ``basis_mismatch="error"``
        (default) a descriptive ``ValueError`` is raised instead of a raw ``KeyError``;
        under ``basis_mismatch="project"`` SVD polar Löwdin S-projection transfers orbitals
        onto ``target_basis``.
        """
        from phatpsy.localized_vb import atom_basis
        from phatpsy.symmetry_ops import match_sto_bases

        if basis_mismatch not in ("error", "project"):
            raise ValueError(
                f"Invalid basis_mismatch policy {basis_mismatch!r}; expected 'error' or 'project'."
            )

        payload: Mapping[str, Any] = raw.to_dict() if hasattr(raw, "to_dict") else raw
        symbol = str(payload["element"]).strip().capitalize()
        z_nuc = float(payload["atomic_number"])
        c_tup = tuple(float(x) for x in center)
        eff_basis_name = basis_name if basis_name is not None else (payload.get("basis_name") or "DZP")
        target_basis = atom_basis(c_tup, symbol, eff_basis_name)

        bfs = payload["basis_functions"]
        src_basis: List[STO] = []
        sto_map_src: Dict[Tuple[int, int], int] = {}
        for isto, bf in enumerate(bfs, start=1):
            n_q, l_q, zeta_q = int(bf["n"]), int(bf["l"]), float(bf["zeta"])
            for m_q in range(-l_q, l_q + 1):
                sto_map_src[(isto, m_q)] = len(src_basis)
                src_basis.append(STO(c_tup, n_q, l_q, m_q, zeta_q))

        perm = match_sto_bases(src_basis, target_basis, zeta_tol=1.0e-4)
        needs_projection = perm is None
        if needs_projection and basis_mismatch == "error":
            src_label = payload.get("basis_name") or f"{len(src_basis)}-AO"
            raise ValueError(
                f"Basis mismatch loading embedded state for {symbol} (Z={int(round(z_nuc))}): "
                f"source basis {src_label!r} ({len(src_basis)} AOs) does not match target basis "
                f"{eff_basis_name!r} ({len(target_basis)} AOs). "
                "Match the basis sets or pass basis_mismatch='project' for opt-in SVD S-projection."
            )

        work_basis = src_basis if needs_projection else target_basis
        n_src = len(src_basis)
        n_ao = len(work_basis)
        inv_perm: Optional[np.ndarray] = None
        if perm is not None:
            inv_perm = np.empty(n_src, dtype=int)
            for dst_i, src_j in enumerate(perm):
                inv_perm[int(src_j)] = int(dst_i)

        def _map_idx(isto: int, ml: int) -> int:
            key = (isto, ml)
            if key not in sto_map_src:
                raise ValueError(
                    f"Embedded state orbital references unknown STO slot (isto={isto}, ml={ml}) "
                    f"for {symbol} ({len(bfs)} radial basis functions)."
                )
            src_i = sto_map_src[key]
            return int(inv_perm[src_i]) if inv_perm is not None else src_i

        # --- Lossless v2 branch (explicit spin_channels) ---
        raw_spin_channels = payload.get("spin_channels")
        if isinstance(raw_spin_channels, Mapping) and (
            "alpha" in raw_spin_channels or "beta" in raw_spin_channels
        ):
            S_EE, _, _, _ = one_center_ao_matrices(work_basis, z_nuc)
            S_EE_sym = 0.5 * (S_EE + S_EE.T)
            ws, vs = np.linalg.eigh(S_EE_sym)
            keep_s = ws > 1.0e-12
            if np.any(keep_s):
                S_half = (vs[:, keep_s] * np.sqrt(ws[keep_s])[None, :]) @ vs[:, keep_s].T
                S_mhalf = (vs[:, keep_s] / np.sqrt(ws[keep_s])[None, :]) @ vs[:, keep_s].T
            else:
                S_half = np.zeros((n_ao, n_ao), dtype=float)
                S_mhalf = np.zeros((n_ao, n_ao), dtype=float)
            S_half = 0.5 * (S_half + S_half.T)
            S_mhalf = 0.5 * (S_mhalf + S_mhalf.T)

            def _load_v2_channel(entries: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
                cols_ch: List[np.ndarray] = []
                w_ch: List[float] = []
                for orb in entries:
                    occ = float(orb.get("occ", 0.0))
                    if occ <= 1.0e-12:
                        continue
                    v = np.zeros(n_ao, dtype=float)
                    for c_entry in orb.get("coefficients", []):
                        if isinstance(c_entry, Mapping):
                            isto = int(c_entry["isto"])
                            ml = int(c_entry["ml"])
                            c_val = float(c_entry.get("coeff", c_entry.get("coeff_alpha", 0.0)))
                        else:
                            isto = int(c_entry[0])
                            ml = int(c_entry[1])
                            c_val = float(c_entry[2])
                        v[_map_idx(isto, ml)] = c_val
                    cols_ch.append(v)
                    w_ch.append(min(max(occ, 0.0), 1.0))
                if not cols_ch:
                    return np.zeros((n_ao, 0), dtype=float), np.zeros(0, dtype=float)
                C_raw = np.column_stack(cols_ch)
                w_arr = np.asarray(w_ch, dtype=float)
                # Preserve exact S_EE-orthonormal NOs verbatim; otherwise symmetric-orthonormalize
                # via eigh (never Cholesky / normal equations).
                G = 0.5 * (C_raw.T @ S_EE_sym @ C_raw + (C_raw.T @ S_EE_sym @ C_raw).T)
                eye_err = float(np.linalg.norm(G - np.eye(G.shape[0]), ord="fro"))
                if eye_err <= 1.0e-10:
                    return C_raw, w_arr
                wg, vg = np.linalg.eigh(G)
                keep_g = wg > 1.0e-12
                if not np.any(keep_g):
                    return np.zeros((n_ao, 0), dtype=float), np.zeros(0, dtype=float)
                inv_half = (vg[:, keep_g] * (wg[keep_g] ** -0.5)[None, :]) @ vg[:, keep_g].T
                C_orth = C_raw @ inv_half
                if int(np.sum(keep_g)) == len(w_arr):
                    return C_orth, w_arr
                D_ch = (C_raw * w_arr[None, :]) @ C_raw.T
                X_ch = 0.5 * (S_half @ D_ch @ S_half + (S_half @ D_ch @ S_half).T)
                ex, vx = np.linalg.eigh(X_ch)
                kx = ex > 1.0e-12
                if not np.any(kx):
                    return np.zeros((n_ao, 0), dtype=float), np.zeros(0, dtype=float)
                ord_x = np.argsort(ex[kx])[::-1]
                return S_mhalf @ vx[:, kx][:, ord_x], np.clip(ex[kx][ord_x], 0.0, 1.0)

            C_a, w_a = _load_v2_channel(raw_spin_channels.get("alpha") or [])
            C_b, w_b = _load_v2_channel(raw_spin_channels.get("beta") or [])
            D_a = (C_a * w_a[None, :]) @ C_a.T if C_a.shape[1] > 0 else np.zeros((n_ao, n_ao), dtype=float)
            D_b = (C_b * w_b[None, :]) @ C_b.T if C_b.shape[1] > 0 else np.zeros((n_ao, n_ao), dtype=float)
            X_avg = 0.5 * (S_half @ (D_a + D_b) @ S_half + (S_half @ (D_a + D_b) @ S_half).T) * 0.5
            ea, va_avg = np.linalg.eigh(X_avg)
            ka = ea > 1.0e-12
            if np.any(ka):
                ord_a = np.argsort(ea[ka])[::-1]
                C_occ = S_mhalf @ va_avg[:, ka][:, ord_a]
                w_occ = np.clip(ea[ka][ord_a], 0.0, 1.0)
            else:
                C_occ = np.zeros((n_ao, 0), dtype=float)
                w_occ = np.zeros(0, dtype=float)

            env_v2 = cls(
                z_nuc,
                c_tup,
                list(work_basis),
                C_occ,
                w_occ,
                C_occ_alpha=C_a,
                C_occ_beta=C_b,
                occ_weights_alpha=w_a,
                occ_weights_beta=w_b,
            )
            if needs_projection:
                env_proj, _ = env_v2.transfer_to_basis(
                    target_basis, c_tup, basis_mismatch="project"
                )
                return env_proj
            return env_v2

        # --- Legacy / Stage 5 v1 branch (orbitals list with occ_threshold) ---
        cols: List[np.ndarray] = []
        cols_a: List[np.ndarray] = []
        cols_b: List[np.ndarray] = []
        weights: List[float] = []
        weights_a: List[float] = []
        weights_b: List[float] = []
        for orb in payload["orbitals"]:
            occ_a_raw = float(orb.get("occ_alpha", 0.0))
            occ_b_raw = float(orb.get("occ_beta", occ_a_raw))
            oa = occ_a_raw if occ_a_raw >= occ_threshold else 0.0
            ob = occ_b_raw if occ_b_raw >= occ_threshold else 0.0
            if oa + ob < 0.5:
                continue
            va = np.zeros(n_ao, dtype=float)
            vb = np.zeros(n_ao, dtype=float)
            for c_entry in orb["coefficients"]:
                if isinstance(c_entry, dict):
                    isto = int(c_entry["isto"])
                    ml = int(c_entry["ml"])
                    ca = float(c_entry["coeff_alpha"])
                    cb = float(c_entry.get("coeff_beta", ca))
                else:
                    isto = int(c_entry[0])
                    ml = int(c_entry[1])
                    ca = float(c_entry[2])
                    cb = float(c_entry[3]) if len(c_entry) >= 4 else ca
                idx = _map_idx(isto, ml)
                va[idx] = ca
                vb[idx] = cb
            cols.append(va if oa >= occ_threshold else vb)
            weights.append(0.5 * (oa + ob))
            if oa >= occ_threshold:
                cols_a.append(va)
                weights_a.append(oa)
            if ob >= occ_threshold:
                cols_b.append(vb)
                weights_b.append(ob)

        S_EE, _, _, _ = one_center_ao_matrices(work_basis, z_nuc)
        S_EE_sym = 0.5 * (S_EE + S_EE.T)

        if cols:
            C_occ = np.column_stack(cols)
            # Preserve existing Cholesky orthonormalization for backward compatibility
            S_orb = 0.5 * (C_occ.T @ S_EE_sym @ C_occ + (C_occ.T @ S_EE_sym @ C_occ).T)
            C_occ = C_occ @ np.linalg.cholesky(np.linalg.inv(S_orb))
        else:
            C_occ = np.zeros((n_ao, 0), dtype=float)

        def _sym_orth_channel(col_list: List[np.ndarray]) -> np.ndarray:
            if not col_list:
                return np.zeros((n_ao, 0), dtype=float)
            C_ch = np.column_stack(col_list)
            G = 0.5 * (C_ch.T @ S_EE_sym @ C_ch + (C_ch.T @ S_EE_sym @ C_ch).T)
            w, v = np.linalg.eigh(G)
            keep = w > 1.0e-12
            if not np.any(keep):
                return np.zeros((n_ao, 0), dtype=float)
            inv_half = (v[:, keep] * (w[keep] ** -0.5)[None, :]) @ v[:, keep].T
            return C_ch @ inv_half

        C_occ_alpha = _sym_orth_channel(cols_a)
        C_occ_beta = _sym_orth_channel(cols_b)
        env_v1 = cls(
            z_nuc,
            c_tup,
            list(work_basis),
            C_occ,
            np.array(weights, dtype=float),
            C_occ_alpha=C_occ_alpha,
            C_occ_beta=C_occ_beta,
            occ_weights_alpha=(np.array(weights_a, dtype=float) if C_occ_alpha.shape[1] == len(weights_a) else None),
            occ_weights_beta=(np.array(weights_b, dtype=float) if C_occ_beta.shape[1] == len(weights_b) else None),
        )
        if needs_projection:
            env_proj, _ = env_v1.transfer_to_basis(
                target_basis, c_tup, basis_mismatch="project"
            )
            return env_proj
        return env_v1

    @classmethod
    def from_embedded_state(
        cls,
        state_path: str,
        center: Sequence[float],
        basis_name: Optional[str] = "DZP",
        occ_threshold: float = 0.5,
        *,
        basis_mismatch: str = "error",
    ) -> "FrozenEnvironmentAtom":
        """Load a spin-polarized or closed-shell :class:`FrozenEnvironmentAtom` from a
        saved PHATPSY :class:`phatpsy.state.EmbeddedAtomState` JSON file (e.g.
        ``data/ni_surf_embedded.json``, ``data/ni_sub_embedded.json``,
        ``data/ni_bulk_embedded.json``, or lossless v2 spectator-library entries)
        placed at ``center``."""
        import json

        with open(state_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls.from_embedded_state_dict(
            raw,
            center,
            basis_name=basis_name,
            occ_threshold=occ_threshold,
            basis_mismatch=basis_mismatch,
        )

    @classmethod
    def from_phatpsy_state(cls, state, atom_index: int, n_occ: Optional[int] = None, occ_threshold: float = 0.5):
        """Extract a :class:`FrozenEnvironmentAtom` for 1-based ``atom_index`` directly
        from a converged PHATPSY calculation state dictionary."""
        b = state["basis_info"]
        X = np.asarray(state["atom_coordinates"], dtype=float)
        chg = np.asarray(state["atom_charges"], dtype=float)
        mstot = int(state["mstot"])
        C_all = np.asarray(state["mo_coefficients"], dtype=float)[:mstot]
        occ = np.asarray(state["occupations"], dtype=float)
        iat = np.asarray(b["iatomx"])[:mstot]

        idx = np.where(iat == atom_index)[0]
        center = tuple(float(c) for c in X[:, atom_index - 1])
        z_nuc = float(chg[0, atom_index - 1])
        basis = [
            STO(center, int(b["nx"][i]), int(b["lx"][i]), int(b["mlx"][i]),
                float(b["etax"][i]), float(b["anormx"][i]))
            for i in idx
        ]
        cols = []
        for k in range(C_all.shape[1]):
            if np.max(np.abs(C_all[idx, k, 0])) > 1e-8 and np.max(np.abs(np.delete(C_all[:, k, 0], idx))) < 1e-8:
                if n_occ is not None or occ[k, 0] >= occ_threshold:
                    cols.append(C_all[idx, k, 0].copy())
                    if n_occ is not None and len(cols) >= n_occ:
                        break
        C_occ = np.column_stack(cols) if cols else np.zeros((len(basis), 0))
        return cls(z_nuc, center, basis, C_occ)



def embed_diatomic_in_environment(
    basis_a: Sequence[STO],
    basis_b: Sequence[STO],
    z_a: float,
    z_b: float,
    env_atoms: Sequence[FrozenEnvironmentAtom],
    n_eta: int = 64,
    lmax: int = 30,
    lmax_exch: int = 16,
    include_exchange: bool = True,
    include_internal_env_energy: bool = True,
) -> EmbeddedAOIntegrals:
    """Embed an active diatomic (A, B) in a collection of frozen environment atoms/cores
    using only one- and two-center integrals (Level E3).

    * Active-region 2e integrals are the bare diatomic ERIs on (A, B).
    * Electrostatic potential V_es^E(r) of each environment atom/core E is evaluated
      analytically in closed form on the active prolate grid via
      :func:`one_center_coulomb_potential` (exact 3-center Coulomb with zero fitting).
    * One-electron cross-integrals S_{A,E}, T_{A,E}, V_{es, A,E} and two-center
      core-valence exchange K(D_E) are evaluated on two-center prolate grids.
    """
    from phatpsy.localized_vb import diatomic_ao_integrals

    act_ints = diatomic_ao_integrals(basis_a, basis_b, z_a, z_b, n_eta=n_eta, lmax=lmax)
    basis_act = act_ints.basis
    n_act = act_ints.nao
    A_xyz = np.asarray(basis_a[0].center, dtype=float)
    B_xyz = np.asarray(basis_b[0].center, dtype=float)
    act_coords = [A_xyz, B_xyz]
    act_charges = [float(z_a), float(z_b)]

    # Active prolate grid for integrating V_es^env(r) over active AO pairs
    zmin_act = min(f.zeta for f in basis_act)
    g_act = ProlateGrid(A_xyz, B_xyz, zeta_min=min(zmin_act, 1.0), n_eta=n_eta)
    chi_act = np.array([g_act.evaluate(f) for f in basis_act])
    w_act = g_act.weights
    pts_act = np.stack([g_act.X.ravel(), g_act.Y.ravel(), g_act.Z.ravel()], axis=1)

    # Total electrostatic potential of all environment atoms on the active grid
    v_es_act = np.zeros(pts_act.shape[0])
    e_const = float(act_ints.vnn)

    env_data = []
    for E in env_atoms:
        R_E = np.asarray(E.center, dtype=float)
        d_A = float(np.linalg.norm(R_E - A_xyz))
        d_B = float(np.linalg.norm(R_E - B_xyz))
        same_center = (d_A < 1e-10) or (d_B < 1e-10)

        S_EE, T_EE, V_EE, eri_EE = one_center_ao_matrices(E.basis, E.z_nuc)
        n_E = len(E.basis)
        Jm_E = eri_EE.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_EE.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)
        S_orb = E.C_occ.T @ S_EE @ E.C_occ
        S_orb_inv = np.linalg.inv(S_orb)
        D_E = E.C_occ @ S_orb_inv @ E.C_occ.T
        J_EE = (Jm_E @ D_E.ravel()).reshape(n_E, n_E)
        K_EE = (Km_E @ D_E.ravel()).reshape(n_E, n_E)
        F_EE_es = T_EE + V_EE + 2.0 * J_EE
        F_EE_atom = F_EE_es - K_EE
        e_int_E = float(np.sum(D_E * (T_EE + V_EE + F_EE_atom)))
        if include_internal_env_energy:
            e_const += e_int_E

        # Analytic electrostatic potential of E on the active grid:
        # If E is a same-center core shell on A or B, its nuclear attraction -Z_E/r_E is
        # already in act_ints.h, so only the electronic screening +V_Coul^E(r) is added.
        v_coul_E = one_center_coulomb_potential(E.basis, 2.0 * D_E, pts_act)
        if same_center:
            v_es_act = v_es_act + v_coul_E
        else:
            r_E_act = np.linalg.norm(pts_act - R_E[None, :], axis=1)
            r_E_safe = np.where(r_E_act < 1e-12, 1e-12, r_E_act)
            v_es_act = v_es_act + (-E.z_nuc / r_E_safe + v_coul_E)

        # Interaction of active nuclei with environment E:
        for Z_c, R_c in zip(act_charges, act_coords):
            d_cE = float(np.linalg.norm(R_c - R_E))
            if d_cE > 1e-10:
                v_coul_at_c = float(one_center_coulomb_potential(E.basis, 2.0 * D_E, R_c[None, :])[0])
                if same_center:
                    # Z_A * Z_B / R is already in act_ints.vnn; add only Tr[2 D_E (-Z_c / r_c)]
                    e_const -= Z_c * v_coul_at_c
                else:
                    e_const += Z_c * (E.z_nuc / d_cE - v_coul_at_c)

        env_data.append(dict(
            E=E, R_E=R_E, same_center=same_center, d_A=d_A, d_B=d_B,
            S_EE=S_EE, F_EE_es=F_EE_es, K_EE=K_EE, D_E=D_E, S_orb_inv=S_orb_inv,
            v_coul_grid=v_coul_E.reshape(g_act.shape),
        ))

    # Environment-environment interaction if multiple environment centers exist
    for i in range(len(env_data)):
        for j in range(i):
            R_i, R_j = env_data[i]["R_E"], env_data[j]["R_E"]
            d_ij = float(np.linalg.norm(R_i - R_j))
            if d_ij > 1e-10:
                E_i, E_j = env_data[i]["E"], env_data[j]["E"]
                D_i, D_j = env_data[i]["D_E"], env_data[j]["D_E"]
                # Add nuclear-nuclear repulsion only if at least one is an external center
                # (when both are same_center on A and B, Z_A * Z_B / R is already in act_ints.vnn)
                if not (env_data[i]["same_center"] and env_data[j]["same_center"]):
                    if not env_data[i]["same_center"] and not env_data[j]["same_center"]:
                        e_const += E_i.z_nuc * E_j.z_nuc / d_ij
                    elif not env_data[i]["same_center"]:
                        e_const -= E_i.z_nuc * float(one_center_coulomb_potential(E_j.basis, 2.0 * D_j, R_i[None, :])[0])
                    elif not env_data[j]["same_center"]:
                        e_const -= E_j.z_nuc * float(one_center_coulomb_potential(E_i.basis, 2.0 * D_i, R_j[None, :])[0])
                # Core-core 2e Coulomb + exchange between E_i and E_j
                if env_data[i]["same_center"] and env_data[j]["same_center"]:
                    chi_i = np.array([g_act.evaluate(f) for f in E_i.basis])
                    rho_i = np.einsum("mn,mijk,nijk->ijk", 2.0 * D_i, chi_i, chi_i)
                    e_const += float(np.sum(w_act * rho_i * env_data[j]["v_coul_grid"]))
                    if include_exchange:
                        chi_j = np.array([g_act.evaluate(f) for f in E_j.basis])
                        Ci_orth = E_i.C_occ @ np.linalg.cholesky(env_data[i]["S_orb_inv"])
                        Cj_orth = E_j.C_occ @ np.linalg.cholesky(env_data[j]["S_orb_inv"])
                        pairs_ij = []
                        for bi in range(Ci_orth.shape[1]):
                            psi_i = np.tensordot(Ci_orth[:, bi], chi_i, axes=(0, 0))
                            for bj in range(Cj_orth.shape[1]):
                                psi_j = np.tensordot(Cj_orth[:, bj], chi_j, axes=(0, 0))
                                pairs_ij.append(psi_i * psi_j)
                        if pairs_ij:
                            K_ij = g_act.coulomb_matrix(np.array(pairs_ij), lmax=lmax_exch)
                            e_const -= float(np.trace(K_ij))

    V_es_AA = np.einsum("pijk,qijk,ijk->pq", chi_act, chi_act,
                        w_act * v_es_act.reshape(g_act.shape))
    S_eff = act_ints.S.copy()
    h_eff = act_ints.h + V_es_AA

    # Total electrostatic potential on the active grid (including active nuclei)
    v_tot_act_grid = -(z_a / g_act.r_a + z_b / g_act.r_b) + v_es_act.reshape(g_act.shape)

    # First Subtract K_AA from all environment atoms on h_eff so F_AA, F_AE, F_EE all share
    # the exact same total environment Fock operator F^B = T + V_tot - sum_E K(D_E).
    K_AA_tot = np.zeros((n_act, n_act))
    for ed in env_data:
        E = ed["E"]
        S_orb_inv = ed["S_orb_inv"]
        C_orth = E.C_occ @ np.linalg.cholesky(S_orb_inv)
        if ed["same_center"]:
            chi_E = np.array([g_act.evaluate(f) for f in E.basis])
            ed["chi_E_act"] = chi_E
            ed["C_orth"] = C_orth
            if include_exchange:
                n_E = len(E.basis)
                K_AA = np.zeros((n_act, n_act))
                K_AE = np.zeros((n_act, n_E))
                for b in range(C_orth.shape[1]):
                    psi_b = np.tensordot(C_orth[:, b], chi_E, axes=(0, 0))
                    rho_A = chi_act * psi_b[None, ...]
                    rho_E = chi_E * psi_b[None, ...]
                    rho_all = np.concatenate([rho_A, rho_E], axis=0)
                    K_all = g_act.coulomb_matrix(rho_all, lmax=lmax_exch)
                    K_AA += K_all[:n_act, :n_act]
                    K_AE += K_all[:n_act, n_act:]
                K_AA_tot += K_AA
                ed["K_AE_own"] = K_AE

    if include_exchange:
        h_eff = h_eff - K_AA_tot

    # Add Phillips-Kleinman orthogonality projection + exchange across the joint environment space
    S_AB_blocks = []
    F_AB_blocks = []
    F_BB_diag = []
    for idx_e, ed in enumerate(env_data):
        E = ed["E"]
        R_E = ed["R_E"]
        D_E = ed["D_E"]
        S_orb_inv = ed["S_orb_inv"]
        F_EE = ed["F_EE_es"].copy()
        n_E = len(E.basis)
        C_orth = E.C_occ @ np.linalg.cholesky(S_orb_inv)   # orthonormal occupied orbitals on E
        ed["C_orth"] = C_orth

        if ed["same_center"]:
            chi_E = ed["chi_E_act"]
            tchi_E = np.array([g_act.kinetic_applied(f) for f in E.basis])
            ed["tchi_E_act"] = tchi_E
            S_AE = np.einsum("pijk,qijk,ijk->pq", chi_act, chi_E, w_act)
            T_AE = np.einsum("pijk,qijk,ijk->pq", chi_act, tchi_E, w_act)
            own_vnuc = (-z_a / g_act.r_a) if ed["d_A"] < 1e-10 else (-z_b / g_act.r_b)
            v_other_on_E = v_tot_act_grid - own_vnuc - ed["v_coul_grid"]
            F_EE = F_EE + np.einsum("pijk,qijk,ijk->pq", chi_E, chi_E, w_act * v_other_on_E)
            V_AE = np.einsum("pijk,qijk,ijk->pq", chi_act, chi_E, w_act * v_tot_act_grid)
            F_AE = T_AE + V_AE
            if include_exchange:
                atom_id = 0 if ed["d_A"] < 1e-10 else 1
                idx_own = np.where(act_ints.atom_of == atom_id)[0]
                if len(idx_own) == n_E:
                    F_AE = F_AE - K_AA_tot[:, idx_own]
                    F_EE = F_EE - K_AA_tot[np.ix_(idx_own, idx_own)]
                else:
                    F_AE = F_AE - ed["K_AE_own"]
                    F_EE = F_EE - ed["K_EE"]
        else:
            S_AE = np.zeros((n_act, n_E))
            F_AE = np.zeros((n_act, n_E))
            K_AA = np.zeros((n_act, n_act))
            ia_near = 0 if ed["d_A"] <= ed["d_B"] else 1
            for ia, (R_c, Z_c) in enumerate(zip(act_coords, act_charges)):
                idx_c = np.where(act_ints.atom_of == ia)[0]
                n_c = idx_c.size
                zmin_pair = min(min(basis_act[i].zeta for i in idx_c), min(f.zeta for f in E.basis), 1.0)
                g_pair = ProlateGrid(R_c, R_E, zeta_min=zmin_pair, n_eta=n_eta)
                w_p = g_pair.weights
                pts_p = np.stack([g_pair.X.ravel(), g_pair.Y.ravel(), g_pair.Z.ravel()], axis=1)
                chi_c = np.array([g_pair.evaluate(basis_act[i]) for i in idx_c])
                chi_E = np.array([g_pair.evaluate(f) for f in E.basis])
                tchi_E = np.array([g_pair.kinetic_applied(f) for f in E.basis])
                S_AE[idx_c, :] = np.einsum("pijk,qijk,ijk->pq", chi_c, chi_E, w_p)
                T_cE = np.einsum("pijk,qijk,ijk->pq", chi_c, tchi_E, w_p)
                r_A_p = np.linalg.norm(pts_p - A_xyz[None, :], axis=1)
                r_B_p = np.linalg.norm(pts_p - B_xyz[None, :], axis=1)
                r_E_p = g_pair.r_b.ravel()
                v_p = (-z_a / np.maximum(r_A_p, 1e-12)
                       - z_b / np.maximum(r_B_p, 1e-12)
                       - E.z_nuc / np.maximum(r_E_p, 1e-12)
                       + one_center_coulomb_potential(E.basis, 2.0 * D_E, pts_p))
                V_cE = np.einsum("pijk,qijk,ijk->pq", chi_c, chi_E, w_p * v_p.reshape(g_pair.shape))
                F_cE = T_cE + V_cE
                if include_exchange:
                    K_cc = np.zeros((n_c, n_c))
                    K_cE = np.zeros((n_c, n_E))
                    if ia == ia_near:
                        chi_all_p = np.array([
                            evaluate_real_sto(g_pair.X, g_pair.Y, g_pair.Z, f.center, f.n, f.l, f.m, f.zeta, f.norm())
                            for f in basis_act
                        ])
                    for b in range(C_orth.shape[1]):
                        psi_b = np.tensordot(C_orth[:, b], chi_E, axes=(0, 0))
                        rho_c = chi_c * psi_b[None, ...]
                        rho_E = chi_E * psi_b[None, ...]
                        rho_all = np.concatenate([rho_c, rho_E], axis=0)
                        K_all = g_pair.coulomb_matrix(rho_all, lmax=lmax_exch)
                        K_cc += K_all[:n_c, :n_c]
                        K_cE += K_all[:n_c, n_c:]
                        if ia == ia_near:
                            K_full = g_pair.coulomb_matrix(chi_all_p * psi_b[None, ...], lmax=lmax_exch)
                            idx_o = np.where(act_ints.atom_of == (1 - ia))[0]
                            K_AA[np.ix_(idx_c, idx_o)] += K_full[np.ix_(idx_c, idx_o)]
                            K_AA[np.ix_(idx_o, idx_c)] += K_full[np.ix_(idx_o, idx_c)]
                    K_AA[np.ix_(idx_c, idx_c)] += K_cc
                    F_cE = F_cE - K_cE
                F_AE[idx_c, :] = F_cE
                if ia == ia_near:
                    vnuc_act_on_E = (-z_a / np.maximum(r_A_p, 1e-12)
                                     - z_b / np.maximum(r_B_p, 1e-12)).reshape(g_pair.shape)
                    F_EE = F_EE + np.einsum("pijk,qijk,ijk->pq", chi_E, chi_E, w_p * vnuc_act_on_E)
            if include_exchange:
                h_eff = h_eff - K_AA
                F_EE = F_EE - ed["K_EE"]

        S_AB_blocks.append(S_AE @ C_orth)
        F_AB_blocks.append(F_AE @ C_orth)
        F_BB_diag.append(C_orth.T @ F_EE @ C_orth)

    if S_AB_blocks:
        S_AB_orb = np.hstack(S_AB_blocks)
        F_AB_orb = np.hstack(F_AB_blocks)
        offsets = np.cumsum([0] + [b.shape[1] for b in S_AB_blocks])
        n_tot_orb = int(offsets[-1])
        S_BB_orb = np.eye(n_tot_orb)
        F_BB_orb = np.zeros((n_tot_orb, n_tot_orb))
        for i, fb in enumerate(F_BB_diag):
            sl_i = slice(offsets[i], offsets[i + 1])
            F_BB_orb[sl_i, sl_i] = fb
            for j in range(i):
                sl_j = slice(offsets[j], offsets[j + 1])
                ed_i, ed_j = env_data[i], env_data[j]
                Ci, Cj = ed_i["C_orth"], ed_j["C_orth"]
                if ed_i["same_center"] and ed_j["same_center"]:
                    chi_i, chi_j = ed_i["chi_E_act"], ed_j["chi_E_act"]
                    tchi_j = ed_j["tchi_E_act"]
                    s_ij = Ci.T @ np.einsum("pijk,qijk,ijk->pq", chi_i, chi_j, w_act) @ Cj
                    f_ij_ao = np.einsum("pijk,qijk,ijk->pq", chi_i, tchi_j, w_act) + \
                              np.einsum("pijk,qijk,ijk->pq", chi_i, chi_j, w_act * v_tot_act_grid)
                    if include_exchange:
                        ai = 0 if ed_i["d_A"] < 1e-10 else 1
                        aj = 0 if ed_j["d_A"] < 1e-10 else 1
                        idx_i = np.where(act_ints.atom_of == ai)[0]
                        idx_j = np.where(act_ints.atom_of == aj)[0]
                        if len(idx_i) == len(ed_i["E"].basis) and len(idx_j) == len(ed_j["E"].basis):
                            f_ij_ao = f_ij_ao - K_AA_tot[np.ix_(idx_i, idx_j)]
                    f_ij = Ci.T @ f_ij_ao @ Cj
                    S_BB_orb[sl_i, sl_j] = s_ij
                    S_BB_orb[sl_j, sl_i] = s_ij.T
                    F_BB_orb[sl_i, sl_j] = f_ij
                    F_BB_orb[sl_j, sl_i] = f_ij.T

        S_BB_inv = np.linalg.inv(S_BB_orb)
        P_BA_orb = S_BB_inv @ S_AB_orb.T
        S_eff = S_eff - S_AB_orb @ P_BA_orb
        h_eff = h_eff - F_AB_orb @ P_BA_orb - P_BA_orb.T @ F_AB_orb.T + P_BA_orb.T @ F_BB_orb @ P_BA_orb

    S_eff = 0.5 * (S_eff + S_eff.T)
    ws, vs = np.linalg.eigh(S_eff)
    S_eff = (vs * np.maximum(ws, 0.0)) @ vs.T
    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)
    eri_eff = _renormalize_active_eri(act_ints.S, S_eff, act_ints.eri)
    return EmbeddedAOIntegrals(
        basis=basis_act,
        atom_of=act_ints.atom_of.copy(),
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=e_const,
        S_bare=act_ints.S,
        h_bare=act_ints.h,
    )


def embed_polyatomic_in_environment(
    active_ints: Any,
    active_charges: Sequence[float],
    active_coords: Sequence[Sequence[float]],
    env_atoms: Sequence[FrozenEnvironmentAtom],
    *,
    n_eta: int = 32,
    n_phi: int = 16,
    lmax_exch: int = 12,
    include_exchange: bool = True,
    include_internal_env_energy: bool = True,
    ovlp_cutoff: float = 12.0,
) -> EmbeddedAOIntegrals:
    """General 3D ERI-free Joint-PK embedding (Level E3) of an arbitrary
    active region A (N_A >= 1 atoms in 3D) inside a collection of frozen closed-shell
    or spin-weighted/ROHF environment atoms B = B_core(A) U B_spec.

    Uses only one- and two-center integrals (zero 3-/4-center environment ERIs):
      1. Exact analytical all-multipole electrostatics via ``one_center_coulomb_potential``
         (exact through L = 2*l_max, zero fitting).
      2. Exact analytical two-center overlaps S_{AE} and S_{E_i E_j} via
         ``analytical_two_center_overlap`` (Fortran ``compute_gensab`` + ``compute_rotsab``).
      3. True joint (S_{BB}^orb)^{-1} across ALL overlapping environment pairs (E_i, E_j)
         with unit scaling (pk_scale = 1.0), guaranteeing S_eff > 0.
      4. Unified ``occ_weights`` convention (w_k in [0, 1], 2*w_k electrons per orbital)
         applied identically across Coulomb, PK, and exchange channels.
      5. Exact Rayleigh-Ritz back-projected 1e operator tilde_h = L^T F^B L paired with
         charge-conserving active ERI renormalization tilde_V = W^{x4} V_AAAA.
    """
    from phatpsy.exact_2c_potentials import analytical_two_center_overlap

    basis_act = list(active_ints.basis)
    atom_of = np.asarray(active_ints.atom_of, dtype=int)
    n_act = len(basis_act)
    act_xyz = [np.asarray(c, dtype=float) for c in active_coords]
    act_Z = [float(z) for z in active_charges]
    n_act_atoms = len(act_xyz)

    if not env_atoms:
        return EmbeddedAOIntegrals(
            basis=basis_act,
            atom_of=atom_of.copy(),
            S=active_ints.S.copy(),
            h=active_ints.h.copy(),
            eri=active_ints.eri.copy() if active_ints.eri is not None else None,
            vnn=float(active_ints.vnn),
            S_bare=active_ints.S.copy(),
            h_bare=active_ints.h.copy(),
        )

    act_idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_act_atoms)]
    act_basis_by_atom = [[basis_act[i] for i in idx] for idx in act_idx_by_atom]

    e_const = float(active_ints.vnn)
    env_data: List[Dict[str, Any]] = []

    def _orthonormalize(C_occ: np.ndarray, S_EE: np.ndarray) -> np.ndarray:
        if C_occ.shape[1] == 0:
            return C_occ.copy()
        S_orb = 0.5 * (C_occ.T @ S_EE @ C_occ + (C_occ.T @ S_EE @ C_occ).T)
        w, v = np.linalg.eigh(S_orb)
        inv_half = (v * (np.maximum(w, 1.0e-12) ** -0.5)[None, :]) @ v.T
        return C_occ @ inv_half

    def _basis_matches(b1: Sequence[STO], b2: Sequence[STO]) -> bool:
        if len(b1) != len(b2):
            return False
        for f1, f2 in zip(b1, b2):
            if (
                f1.n != f2.n
                or f1.l != f2.l
                or f1.m != f2.m
                or abs(f1.zeta - f2.zeta) > 1.0e-8
            ):
                return False
        return True

    # 1. Per-environment-atom 1-center setup (unified occ_weights convention)
    for E in env_atoms:
        R_E = np.asarray(E.center, dtype=float)
        dists = [float(np.linalg.norm(R_E - R_a)) for R_a in act_xyz]
        ia_same = -1
        for ia, d_a in enumerate(dists):
            if d_a < 1.0e-10:
                ia_same = ia
                break
        same_center = ia_same >= 0

        S_EE, T_EE, V_EE, eri_EE = one_center_ao_matrices(E.basis, E.z_nuc)
        n_E = len(E.basis)
        Jm_E = eri_EE.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_EE.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)

        C_orth = _orthonormalize(E.C_occ, S_EE)
        n_occ_E = C_orth.shape[1]
        if E.occ_weights is not None:
            w_occ = np.asarray(E.occ_weights, dtype=float).ravel()
        else:
            w_occ = np.ones(n_occ_E, dtype=float)
        # Unified convention: D_half = sum_k w_k |phi_k><phi_k|, D_tot = 2 * D_half
        D_half = (C_orth * w_occ[None, :]) @ C_orth.T
        D_tot = 2.0 * D_half

        J_EE = (Jm_E @ D_half.ravel()).reshape(n_E, n_E)
        K_EE = (Km_E @ D_half.ravel()).reshape(n_E, n_E)
        F_EE_es = T_EE + V_EE + 2.0 * J_EE
        F_EE_atom = F_EE_es - K_EE
        e_int_E = float(np.sum(D_half * (T_EE + V_EE + F_EE_atom)))
        if include_internal_env_energy:
            e_const += e_int_E

        # Active nuclei <-> environment E scalar electrostatic energy
        for ia, (Z_a, R_a) in enumerate(zip(act_Z, act_xyz)):
            d_aE = dists[ia]
            if d_aE > 1.0e-10:
                v_coul_at_a = float(one_center_coulomb_potential(E.basis, D_tot, R_a[None, :])[0])
                if same_center:
                    e_const -= Z_a * v_coul_at_a
                else:
                    e_const += Z_a * (E.z_nuc / d_aE - v_coul_at_a)

        env_data.append(
            dict(
                E=E,
                R_E=R_E,
                same_center=same_center,
                ia_same=ia_same,
                dists=dists,
                S_EE=S_EE,
                T_EE=T_EE,
                V_EE=V_EE,
                J_EE=J_EE,
                K_EE=K_EE,
                F_EE_es=F_EE_es,
                C_orth=C_orth,
                w_occ=w_occ,
                D_half=D_half,
                D_tot=D_tot,
                matches_act_basis=(same_center and _basis_matches(E.basis, act_basis_by_atom[ia_same])),
            )
        )

    def _v_mol_es(pts: np.ndarray, exclude_env: Optional[int] = None) -> np.ndarray:
        """Total molecular electrostatic potential V_nuc(A) + sum_E V_es^E(r) at ``pts``."""
        v = np.zeros(pts.shape[0], dtype=float)
        for Z_a, R_a in zip(act_Z, act_xyz):
            r_a = np.maximum(np.linalg.norm(pts - R_a[None, :], axis=1), 1.0e-12)
            v -= Z_a / r_a
        for idx_e, ed in enumerate(env_data):
            if exclude_env is not None and idx_e == exclude_env:
                continue
            v += one_center_coulomb_potential(ed["E"].basis, ed["D_tot"], pts)
            if not ed["same_center"]:
                r_e = np.maximum(np.linalg.norm(pts - ed["R_E"][None, :], axis=1), 1.0e-12)
                v -= ed["E"].z_nuc / r_e
        return v

    def _v_env_only_es(pts: np.ndarray) -> np.ndarray:
        """Sum of environment electrostatic potentials (excluding active-center nuclei)."""
        v = np.zeros(pts.shape[0], dtype=float)
        for ed in env_data:
            v += one_center_coulomb_potential(ed["E"].basis, ed["D_tot"], pts)
            if not ed["same_center"]:
                r_e = np.maximum(np.linalg.norm(pts - ed["R_E"][None, :], axis=1), 1.0e-12)
                v -= ed["E"].z_nuc / r_e
        return v

    # 2. Environment-environment scalar interaction energy (for all pairs j < i)
    for i in range(len(env_data)):
        ed_i = env_data[i]
        E_i = ed_i["E"]
        R_i = ed_i["R_E"]
        for j in range(i):
            ed_j = env_data[j]
            E_j = ed_j["E"]
            R_j = ed_j["R_E"]
            d_ij = float(np.linalg.norm(R_i - R_j))
            if d_ij <= 1.0e-10:
                continue
            if not (ed_i["same_center"] and ed_j["same_center"]):
                if not ed_i["same_center"] and not ed_j["same_center"]:
                    e_const += E_i.z_nuc * E_j.z_nuc / d_ij
                if not ed_i["same_center"]:
                    e_const -= E_i.z_nuc * float(
                        one_center_coulomb_potential(E_j.basis, ed_j["D_tot"], R_i[None, :])[0]
                    )
                if not ed_j["same_center"]:
                    e_const -= E_j.z_nuc * float(
                        one_center_coulomb_potential(E_i.basis, ed_i["D_tot"], R_j[None, :])[0]
                    )
            if include_internal_env_energy:
                zmin_ij = min(min(f.zeta for f in E_i.basis), min(f.zeta for f in E_j.basis), 1.0)
                g_ij = ProlateGrid(R_i, R_j, zeta_min=zmin_ij, n_eta=min(n_eta, 28), n_phi=min(n_phi, 14))
                pts_ij = np.stack([g_ij.X.ravel(), g_ij.Y.ravel(), g_ij.Z.ravel()], axis=1)
                chi_i = np.array([g_ij.evaluate(f) for f in E_i.basis])
                rho_i = np.einsum("mn,mijk,nijk->ijk", ed_i["D_tot"], chi_i, chi_i, optimize=True)
                v_coul_j = one_center_coulomb_potential(E_j.basis, ed_j["D_tot"], pts_ij).reshape(g_ij.shape)
                e_const += float(np.sum(g_ij.weights * rho_i * v_coul_j))
                if include_exchange and d_ij <= ovlp_cutoff:
                    s_ij_test = analytical_two_center_overlap(E_i.basis, E_j.basis)
                    if float(np.max(np.abs(s_ij_test))) > 1.0e-5:
                        chi_j = np.array([g_ij.evaluate(f) for f in E_j.basis])
                        Ci, Cj = ed_i["C_orth"], ed_j["C_orth"]
                        wi, wj = ed_i["w_occ"], ed_j["w_occ"]
                        pairs_ij = []
                        pair_wts = []
                        for bi in range(Ci.shape[1]):
                            psi_i = np.tensordot(Ci[:, bi], chi_i, axes=(0, 0))
                            for bj in range(Cj.shape[1]):
                                psi_j = np.tensordot(Cj[:, bj], chi_j, axes=(0, 0))
                                pairs_ij.append(psi_i * psi_j)
                                pair_wts.append(wi[bi] * wj[bj])
                        if pairs_ij:
                            K_ij = g_ij.coulomb_matrix(np.array(pairs_ij), lmax=min(lmax_exch, 10))
                            e_const -= float(np.sum(np.diag(K_ij) * np.asarray(pair_wts, dtype=float)))

    # 3. Active-region electrostatic potential V_es_AA, exchange K_AA, cross-Fock F_AE, and F_EE
    V_es_AA = np.zeros((n_act, n_act), dtype=float)
    K_AA_tot = np.zeros((n_act, n_act), dtype=float)

    # Active-active off-diagonal electrostatic blocks (ia < ib) on ProlateGrid(R_ia, R_ib)
    for ia in range(n_act_atoms):
        idx_a = act_idx_by_atom[ia]
        bas_a = act_basis_by_atom[ia]
        for ib in range(ia + 1, n_act_atoms):
            idx_b = act_idx_by_atom[ib]
            bas_b = act_basis_by_atom[ib]
            zmin_ab = min(min(f.zeta for f in bas_a), min(f.zeta for f in bas_b), 1.0)
            g_ab = ProlateGrid(act_xyz[ia], act_xyz[ib], zeta_min=zmin_ab, n_eta=n_eta, n_phi=n_phi)
            pts_ab = np.stack([g_ab.X.ravel(), g_ab.Y.ravel(), g_ab.Z.ravel()], axis=1)
            v_env_ab = _v_env_only_es(pts_ab).reshape(g_ab.shape)
            chi_a = np.array([g_ab.evaluate(f) for f in bas_a])
            chi_b = np.array([g_ab.evaluate(f) for f in bas_b])
            blk = np.einsum("pijk,qijk,ijk->pq", chi_a, chi_b, g_ab.weights * v_env_ab, optimize=True)
            V_es_AA[np.ix_(idx_a, idx_b)] += blk
            V_es_AA[np.ix_(idx_b, idx_a)] += blk.T

    S_AB_blocks: List[np.ndarray] = []
    F_AB_blocks: List[np.ndarray] = []
    F_BB_diag: List[np.ndarray] = []

    for idx_e, ed in enumerate(env_data):
        E = ed["E"]
        R_E = ed["R_E"]
        n_E = len(E.basis)
        C_orth = ed["C_orth"]
        w_occ = ed["w_occ"]
        sqrt_w = np.sqrt(np.maximum(w_occ, 0.0))

        S_AE = np.zeros((n_act, n_E), dtype=float)
        F_AE = np.zeros((n_act, n_E), dtype=float)
        F_EE = ed["F_EE_es"].copy()
        if include_exchange:
            F_EE = F_EE - ed["K_EE"]
        K_AA_E = np.zeros((n_act, n_act), dtype=float)

        # Exact analytical overlaps S_{AE} via Stage 2B for all active atoms
        for ia in range(n_act_atoms):
            idx_a = act_idx_by_atom[ia]
            S_AE[idx_a, :] = analytical_two_center_overlap(act_basis_by_atom[ia], E.basis)

        # Nearest external active atom (for cross-active exchange & F_EE external potential)
        ia_near = int(np.argmin(ed["dists"]))

        for ia in range(n_act_atoms):
            idx_a = act_idx_by_atom[ia]
            bas_a = act_basis_by_atom[ia]
            n_a = len(bas_a)

            if ed["same_center"] and ia == ed["ia_same"]:
                # Exact 1-center Coulomb & exchange on the shared atom
                if ed["matches_act_basis"]:
                    V_es_AA[np.ix_(idx_a, idx_a)] += 2.0 * ed["J_EE"]
                    if include_exchange:
                        K_AA_E[np.ix_(idx_a, idx_a)] += ed["K_EE"]
                    # T_AE + V_own_AE is T_EE + V_EE + 2*J_EE - K_EE
                    F_AE[idx_a, :] += ed["F_EE_es"] - (ed["K_EE"] if include_exchange else 0.0)
                else:
                    # Fallback 1-center grid if basis subset differs
                    partner = act_xyz[1 - ia] if n_act_atoms >= 2 else (R_E + np.array([0.0, 0.0, 1.5]))
                    zmin_1c = min(min(f.zeta for f in bas_a), min(f.zeta for f in E.basis), 1.0)
                    g_1c = ProlateGrid(R_E, partner, zeta_min=zmin_1c, n_eta=n_eta, n_phi=n_phi)
                    pts_1c = np.stack([g_1c.X.ravel(), g_1c.Y.ravel(), g_1c.Z.ravel()], axis=1)
                    chi_a = np.array([g_1c.evaluate(f) for f in bas_a])
                    chi_E = np.array([g_1c.evaluate(f) for f in E.basis])
                    tchi_E = np.array([g_1c.kinetic_applied(f) for f in E.basis])
                    vc_E = one_center_coulomb_potential(E.basis, ed["D_tot"], pts_1c).reshape(g_1c.shape)
                    V_es_AA[np.ix_(idx_a, idx_a)] += np.einsum("pijk,qijk,ijk->pq", chi_a, chi_a, g_1c.weights * vc_E, optimize=True)
                    v_own = (-act_Z[ia] / np.maximum(g_1c.r_a, 1.0e-12)) + vc_E
                    F_AE[idx_a, :] += (
                        np.einsum("pijk,qijk,ijk->pq", chi_a, tchi_E, g_1c.weights, optimize=True)
                        + np.einsum("pijk,qijk,ijk->pq", chi_a, chi_E, g_1c.weights * v_own, optimize=True)
                    )
                    if include_exchange:
                        for b in range(C_orth.shape[1]):
                            psi_b = np.tensordot(C_orth[:, b], chi_E, axes=(0, 0))
                            rho_all = np.concatenate([chi_a * psi_b[None, ...], chi_E * psi_b[None, ...]], axis=0)
                            K_all = g_1c.coulomb_matrix(rho_all, lmax=lmax_exch)
                            K_AA_E[np.ix_(idx_a, idx_a)] += w_occ[b] * K_all[:n_a, :n_a]
                            F_AE[idx_a, :] -= w_occ[b] * K_all[:n_a, n_a:]

                # Add external electrostatic potential of all OTHER centers onto (ia, E) and (E, E)
                other_centers: List[Tuple[np.ndarray, float, Optional[Dict[str, Any]]]] = []
                for ib in range(n_act_atoms):
                    if ib != ia:
                        other_centers.append((act_xyz[ib], act_Z[ib], None))
                for idx_e2, ed2 in enumerate(env_data):
                    if idx_e2 != idx_e:
                        other_centers.append((ed2["R_E"], 0.0 if ed2["same_center"] else ed2["E"].z_nuc, ed2))
                # Group by unique external center so each nuclear cusp sits at a prolate focus
                seen_other: List[np.ndarray] = []
                for R_o, _, _ in other_centers:
                    if float(np.linalg.norm(R_o - R_E)) < 1.0e-10:
                        continue
                    if any(float(np.linalg.norm(R_o - s)) < 1.0e-8 for s in seen_other):
                        continue
                    seen_other.append(R_o)
                    zmin_o = min(min(f.zeta for f in E.basis), 1.0)
                    g_o = ProlateGrid(R_E, R_o, zeta_min=zmin_o, n_eta=min(n_eta, 28), n_phi=min(n_phi, 14))
                    pts_o = np.stack([g_o.X.ravel(), g_o.Y.ravel(), g_o.Z.ravel()], axis=1)
                    v_o = np.zeros(pts_o.shape[0], dtype=float)
                    for ib in range(n_act_atoms):
                        if float(np.linalg.norm(act_xyz[ib] - R_o)) < 1.0e-8:
                            v_o -= act_Z[ib] / np.maximum(g_o.r_b.ravel(), 1.0e-12)
                    for idx_e2, ed2 in enumerate(env_data):
                        if idx_e2 != idx_e and float(np.linalg.norm(ed2["R_E"] - R_o)) < 1.0e-8:
                            v_o += one_center_coulomb_potential(ed2["E"].basis, ed2["D_tot"], pts_o)
                            if not ed2["same_center"]:
                                v_o -= ed2["E"].z_nuc / np.maximum(g_o.r_b.ravel(), 1.0e-12)
                    v_o_g = v_o.reshape(g_o.shape)
                    chi_E_o = np.array([g_o.evaluate(f) for f in E.basis])
                    V_EE_o = np.einsum("pijk,qijk,ijk->pq", chi_E_o, chi_E_o, g_o.weights * v_o_g, optimize=True)
                    F_EE = F_EE + V_EE_o
                    if ed["matches_act_basis"]:
                        F_AE[idx_a, :] += V_EE_o
                    else:
                        chi_a_o = np.array([g_o.evaluate(f) for f in bas_a])
                        F_AE[idx_a, :] += np.einsum("pijk,qijk,ijk->pq", chi_a_o, chi_E_o, g_o.weights * v_o_g, optimize=True)
                continue

            # External pair (ia, E): ProlateGrid(R_ia, R_E) places both nuclei at the foci
            zmin_pair = min(min(f.zeta for f in bas_a), min(f.zeta for f in E.basis), 1.0)
            g_pair = ProlateGrid(act_xyz[ia], R_E, zeta_min=zmin_pair, n_eta=n_eta, n_phi=n_phi)
            w_p = g_pair.weights
            pts_p = np.stack([g_pair.X.ravel(), g_pair.Y.ravel(), g_pair.Z.ravel()], axis=1)
            chi_a = np.array([g_pair.evaluate(f) for f in bas_a])
            chi_E = np.array([g_pair.evaluate(f) for f in E.basis])
            tchi_E = np.array([g_pair.kinetic_applied(f) for f in E.basis])

            # 1-center active block V_es^E on (ia, ia)
            v_coul_E_p = one_center_coulomb_potential(E.basis, ed["D_tot"], pts_p)
            v_es_E_p = v_coul_E_p if ed["same_center"] else (v_coul_E_p - E.z_nuc / np.maximum(g_pair.r_b.ravel(), 1.0e-12))
            V_es_AA[np.ix_(idx_a, idx_a)] += np.einsum(
                "pijk,qijk,ijk->pq", chi_a, chi_a, w_p * v_es_E_p.reshape(g_pair.shape), optimize=True
            )

            # Cross-Fock F_{ia, E} = T_{ia, E} + V_{tot, ia, E} - K_{ia, E}
            v_tot_p = _v_mol_es(pts_p).reshape(g_pair.shape)
            T_aE = np.einsum("pijk,qijk,ijk->pq", chi_a, tchi_E, w_p, optimize=True)
            V_aE = np.einsum("pijk,qijk,ijk->pq", chi_a, chi_E, w_p * v_tot_p, optimize=True)
            F_aE = T_aE + V_aE

            # External potential of active nucleus ia onto F_EE (only when E is external)
            if not ed["same_center"]:
                v_a_nuc_p = (-act_Z[ia] / np.maximum(g_pair.r_a, 1.0e-12))
                F_EE = F_EE + np.einsum("pijk,qijk,ijk->pq", chi_E, chi_E, w_p * v_a_nuc_p, optimize=True)

            if include_exchange and float(np.max(np.abs(S_AE[idx_a, :]))) > 1.0e-6:
                K_aa = np.zeros((n_a, n_a), dtype=float)
                K_aE = np.zeros((n_a, n_E), dtype=float)
                do_cross = (ia == ia_near and n_act_atoms > 1)
                if do_cross:
                    chi_all_p = np.array([
                        evaluate_real_sto(g_pair.X, g_pair.Y, g_pair.Z, f.center, f.n, f.l, f.m, f.zeta, f.norm())
                        for f in basis_act
                    ])
                for b in range(C_orth.shape[1]):
                    psi_b = np.tensordot(C_orth[:, b], chi_E, axes=(0, 0))
                    rho_all = np.concatenate([chi_a * psi_b[None, ...], chi_E * psi_b[None, ...]], axis=0)
                    K_all = g_pair.coulomb_matrix(rho_all, lmax=lmax_exch)
                    K_aa += w_occ[b] * K_all[:n_a, :n_a]
                    K_aE += w_occ[b] * K_all[:n_a, n_a:]
                    if do_cross:
                        K_full = g_pair.coulomb_matrix(chi_all_p * psi_b[None, ...], lmax=lmax_exch)
                        for ib in range(n_act_atoms):
                            idx_b = act_idx_by_atom[ib]
                            for ic in range(ib + 1, n_act_atoms):
                                idx_c = act_idx_by_atom[ic]
                                K_AA_E[np.ix_(idx_b, idx_c)] += w_occ[b] * K_full[np.ix_(idx_b, idx_c)]
                                K_AA_E[np.ix_(idx_c, idx_b)] += w_occ[b] * K_full[np.ix_(idx_c, idx_b)]
                K_AA_E[np.ix_(idx_a, idx_a)] += K_aa
                F_aE = F_aE - K_aE
                if ed["same_center"] and ed["matches_act_basis"]:
                    idx_same = act_idx_by_atom[ed["ia_same"]]
                    K_AA_E[np.ix_(idx_a, idx_same)] += K_aE
                    K_AA_E[np.ix_(idx_same, idx_a)] += K_aE.T

            F_AE[idx_a, :] = F_aE

        # For external E, also add external electrostatic potential of other environment atoms E' != E to F_EE
        if not ed["same_center"]:
            for idx_e2, ed2 in enumerate(env_data):
                if idx_e2 == idx_e:
                    continue
                d_12 = float(np.linalg.norm(R_E - ed2["R_E"]))
                if d_12 < 1.0e-10:
                    continue
                zmin_12 = min(min(f.zeta for f in E.basis), 1.0)
                g_12 = ProlateGrid(R_E, ed2["R_E"], zeta_min=zmin_12, n_eta=min(n_eta, 24), n_phi=min(n_phi, 12))
                pts_12 = np.stack([g_12.X.ravel(), g_12.Y.ravel(), g_12.Z.ravel()], axis=1)
                v_e2 = one_center_coulomb_potential(ed2["E"].basis, ed2["D_tot"], pts_12)
                if not ed2["same_center"]:
                    v_e2 = v_e2 - ed2["E"].z_nuc / np.maximum(g_12.r_b.ravel(), 1.0e-12)
                chi_E_12 = np.array([g_12.evaluate(f) for f in E.basis])
                F_EE = F_EE + np.einsum("pijk,qijk,ijk->pq", chi_E_12, chi_E_12, g_12.weights * v_e2.reshape(g_12.shape), optimize=True)

        if include_exchange:
            K_AA_tot += K_AA_E

        S_AB_blocks.append((S_AE @ C_orth) * sqrt_w[None, :])
        F_AB_blocks.append((F_AE @ C_orth) * sqrt_w[None, :])
        F_BB_diag.append((C_orth.T @ F_EE @ C_orth) * np.outer(sqrt_w, sqrt_w))

    S_eff = active_ints.S.copy()
    h_eff = active_ints.h + V_es_AA
    if include_exchange:
        h_eff = h_eff - K_AA_tot

    # 4. Joint (S_{BB}^orb)^{-1} across ALL overlapping environment pairs (E_i, E_j)
    if S_AB_blocks:
        S_AB_orb = np.hstack(S_AB_blocks)
        F_AB_orb = np.hstack(F_AB_blocks)
        offsets = np.cumsum([0] + [b.shape[1] for b in S_AB_blocks])
        n_tot_orb = int(offsets[-1])
        S_BB_orb = np.eye(n_tot_orb, dtype=float)
        F_BB_orb = np.zeros((n_tot_orb, n_tot_orb), dtype=float)

        for i, fb in enumerate(F_BB_diag):
            sl_i = slice(offsets[i], offsets[i + 1])
            F_BB_orb[sl_i, sl_i] = fb
            ed_i = env_data[i]
            Ci = ed_i["C_orth"]
            sw_i = np.sqrt(np.maximum(ed_i["w_occ"], 0.0))

            for j in range(i):
                ed_j = env_data[j]
                d_ij = float(np.linalg.norm(ed_i["R_E"] - ed_j["R_E"]))
                if d_ij > ovlp_cutoff:
                    continue
                S_ij_ao = analytical_two_center_overlap(ed_i["E"].basis, ed_j["E"].basis)
                if float(np.max(np.abs(S_ij_ao))) < 1.0e-7:
                    continue
                sl_j = slice(offsets[j], offsets[j + 1])
                Cj = ed_j["C_orth"]
                sw_j = np.sqrt(np.maximum(ed_j["w_occ"], 0.0))
                w_scale = np.outer(sw_i, sw_j)

                s_ij = (Ci.T @ S_ij_ao @ Cj) * w_scale

                zmin_ij = min(min(f.zeta for f in ed_i["E"].basis), min(f.zeta for f in ed_j["E"].basis), 1.0)
                g_ij = ProlateGrid(ed_i["R_E"], ed_j["R_E"], zeta_min=zmin_ij, n_eta=min(n_eta, 28), n_phi=min(n_phi, 14))
                pts_ij = np.stack([g_ij.X.ravel(), g_ij.Y.ravel(), g_ij.Z.ravel()], axis=1)
                chi_i = np.array([g_ij.evaluate(f) for f in ed_i["E"].basis])
                chi_j = np.array([g_ij.evaluate(f) for f in ed_j["E"].basis])
                tchi_j = np.array([g_ij.kinetic_applied(f) for f in ed_j["E"].basis])
                v_ij = _v_mol_es(pts_ij).reshape(g_ij.shape)
                F_ij_ao = (
                    np.einsum("pijk,qijk,ijk->pq", chi_i, tchi_j, g_ij.weights, optimize=True)
                    + np.einsum("pijk,qijk,ijk->pq", chi_i, chi_j, g_ij.weights * v_ij, optimize=True)
                )
                if include_exchange:
                    if ed_i["same_center"] and ed_j["same_center"] and ed_i["matches_act_basis"] and ed_j["matches_act_basis"]:
                        idx_i = act_idx_by_atom[ed_i["ia_same"]]
                        idx_j = act_idx_by_atom[ed_j["ia_same"]]
                        F_ij_ao = F_ij_ao - K_AA_tot[np.ix_(idx_i, idx_j)]
                    elif float(np.max(np.abs(S_ij_ao))) > 1.0e-5:
                        n_i, n_j = len(ed_i["E"].basis), len(ed_j["E"].basis)
                        K_ij_ao = np.zeros((n_i, n_j), dtype=float)
                        wi, wj = ed_i["w_occ"], ed_j["w_occ"]
                        for bi in range(Ci.shape[1]):
                            psi_i = np.tensordot(Ci[:, bi], chi_i, axes=(0, 0))
                            rho_all = np.concatenate([chi_i * psi_i[None, ...], chi_j * psi_i[None, ...]], axis=0)
                            K_all = g_ij.coulomb_matrix(rho_all, lmax=min(lmax_exch, 10))
                            K_ij_ao += wi[bi] * K_all[:n_i, n_i:]
                        for bj in range(Cj.shape[1]):
                            psi_j = np.tensordot(Cj[:, bj], chi_j, axes=(0, 0))
                            rho_all = np.concatenate([chi_i * psi_j[None, ...], chi_j * psi_j[None, ...]], axis=0)
                            K_all = g_ij.coulomb_matrix(rho_all, lmax=min(lmax_exch, 10))
                            K_ij_ao += wj[bj] * K_all[:n_i, n_i:]
                        F_ij_ao = F_ij_ao - K_ij_ao
                f_ij = (Ci.T @ F_ij_ao @ Cj) * w_scale

                S_BB_orb[sl_i, sl_j] = s_ij
                S_BB_orb[sl_j, sl_i] = s_ij.T
                F_BB_orb[sl_i, sl_j] = f_ij
                F_BB_orb[sl_j, sl_i] = f_ij.T

        S_BB_orb = 0.5 * (S_BB_orb + S_BB_orb.T)
        F_BB_orb = 0.5 * (F_BB_orb + F_BB_orb.T)
        if include_internal_env_energy and n_tot_orb > 1:
            S_BB_inv = np.linalg.inv(S_BB_orb)
            e_const += 2.0 * float(np.trace((S_BB_inv - np.eye(n_tot_orb)) @ F_BB_orb))
            P_BA_orb = S_BB_inv @ S_AB_orb.T
        else:
            P_BA_orb = np.linalg.solve(S_BB_orb, S_AB_orb.T)
        S_eff = S_eff - S_AB_orb @ P_BA_orb
        h_eff = h_eff - F_AB_orb @ P_BA_orb - P_BA_orb.T @ F_AB_orb.T + P_BA_orb.T @ F_BB_orb @ P_BA_orb

    S_eff = 0.5 * (S_eff + S_eff.T)
    ws, vs = np.linalg.eigh(S_eff)
    S_eff = (vs * np.maximum(ws, 0.0)) @ vs.T
    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)
    eri_eff = _renormalize_active_eri(active_ints.S, S_eff, active_ints.eri) if active_ints.eri is not None else None
    return EmbeddedAOIntegrals(
        basis=basis_act,
        atom_of=atom_of.copy(),
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=e_const,
        S_bare=active_ints.S,
        h_bare=active_ints.h,
    )


def embed_model_potential_spectators(
    active_ints: Any,
    active_charges: Sequence[float],
    active_coords: Sequence[Sequence[float]],
    spectator_envs: Sequence[FrozenEnvironmentAtom],
    *,
    spectator_model_potentials: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    include_exchange: bool = True,
    include_internal_env_energy: bool = True,
    ovlp_cutoff: float = 12.0,
) -> EmbeddedAOIntegrals:
    """Quadrature-free, closed-form analytical spectator embedding for
    ``environment_embedding="model_potential"``.

    Replaces the legacy unprojected-metric / hardcoded-PK / clamped heuristic with
    first-principles closed-form analytical two-center constructions (zero fitted
    parameters, zero empirical constants, zero numerical grid quadrature):
      1. Exact analytical two-center overlaps S_{AE} and S_{E_i E_j} via
         ``analytical_two_center_overlap`` (Fortran ``compute_gensab`` + ``compute_rotsab``).
      2. Exact joint (S_{BB}^orb)^{-1} projector across all spectators with unified
         ``occ_weights`` convention (w_k in [0, 1], 2*w_k electrons per orbital),
         producing pseudometric tilde_S = S_AA - S_AB (S_BB^orb)^{-1} S_BA > 0 at
         unit scaling paired with charge-conserving active ERI renormalization.
      3. Exact analytical L=0 electrostatic potential via ``compute_genvab``
         (exact Poisson sum ``analytical_l0_electrostatic_matrix`` or supplied
         screening potential ``analytical_model_potential_matrix``) plus exact
         L=1, 2 multipole asymptotics (``analytical_multipole_moments``).
      4. Zero-parameter symmetric Mulliken 2c-RI short-range exchange built strictly
         from analytical 1-center ERIs (K_EE, K_AA) and analytical 2-center overlaps
         S_{AE} + 1/R_{AE}.
      5. Analytical Huzinaga back-projected 1e coupling built from each spectator's
         exact 1-center Fock matrix F_EE plus analytical external nuclear/electrostatic
         potential shifts via ``compute_genvab``.

    Every term is closed-form in nuclear coordinates via ``compute_gensab`` /
    ``compute_genvab``, preserving differentiability for the §6 gradient follow-on.
    """
    from phatpsy.exact_2c_potentials import (
        analytical_genvab_matrix,
        analytical_l0_electrostatic_matrix,
        analytical_model_potential_matrix,
        analytical_multipole_moments,
        analytical_two_center_overlap,
    )

    basis_act = list(active_ints.basis)
    atom_of = np.asarray(active_ints.atom_of, dtype=int)
    n_act = len(basis_act)
    act_xyz = [np.asarray(c, dtype=float) for c in active_coords]
    act_Z = [float(z) for z in active_charges]
    n_act_atoms = len(act_xyz)

    if not spectator_envs:
        return EmbeddedAOIntegrals(
            basis=basis_act,
            atom_of=atom_of.copy(),
            S=active_ints.S.copy(),
            h=active_ints.h.copy(),
            eri=active_ints.eri.copy() if active_ints.eri is not None else None,
            vnn=float(active_ints.vnn),
            S_bare=getattr(active_ints, "S_bare", active_ints.S),
            h_bare=getattr(active_ints, "h_bare", active_ints.h),
            L_backproj=getattr(active_ints, "L_backproj", None),
        )

    act_idx_by_atom = [np.where(atom_of == ia)[0] for ia in range(n_act_atoms)]
    act_basis_by_atom = [[basis_act[i] for i in idx] for idx in act_idx_by_atom]

    # Precompute exact 1-center active atom overlaps, nuclear attraction, and exchange ERIs
    act_1c_data: List[Dict[str, Any]] = []
    for ia in range(n_act_atoms):
        bas_a = act_basis_by_atom[ia]
        n_a = len(bas_a)
        S_aa, _, V_aa, eri_aa = one_center_ao_matrices(bas_a, act_Z[ia])
        S_aa_inv = np.linalg.inv(0.5 * (S_aa + S_aa.T))
        Km_aa = np.ascontiguousarray(eri_aa.transpose(0, 3, 2, 1)).reshape(n_a * n_a, n_a * n_a)
        act_1c_data.append(dict(S_aa=S_aa, S_aa_inv=S_aa_inv, V_aa=V_aa, Km_aa=Km_aa))

    # Active-active overlap blocks S_{ab} (from bare active overlap)
    S_bare_act = getattr(active_ints, "S_bare", None)
    if S_bare_act is None:
        S_bare_act = active_ints.S

    def _orthonormalize_cols(C_occ: np.ndarray, S_EE: np.ndarray) -> np.ndarray:
        if C_occ.shape[1] == 0:
            return C_occ.copy()
        S_orb = 0.5 * (C_occ.T @ S_EE @ C_occ + (C_occ.T @ S_EE @ C_occ).T)
        w, v = np.linalg.eigh(S_orb)
        inv_half = (v * (np.maximum(w, 1.0e-12) ** -0.5)[None, :]) @ v.T
        return C_occ @ inv_half

    e_const = float(active_ints.vnn)
    spec_data: List[Dict[str, Any]] = []
    mod_pots = (
        list(spectator_model_potentials)
        if spectator_model_potentials is not None
        else [None] * len(spectator_envs)
    )

    # 1. Per-spectator 1-center setup (unified occ_weights convention)
    for E, mp in zip(spectator_envs, mod_pots):
        R_E = np.asarray(E.center, dtype=float)
        S_EE, T_EE, V_EE, eri_EE = one_center_ao_matrices(E.basis, E.z_nuc)
        S_EE_inv = np.linalg.inv(0.5 * (S_EE + S_EE.T))
        n_E = len(E.basis)
        Jm_E = eri_EE.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_EE.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)

        C_orth = _orthonormalize_cols(E.C_occ, S_EE)
        n_occ_E = C_orth.shape[1]
        w_occ = (
            np.asarray(E.occ_weights, dtype=float).ravel()
            if E.occ_weights is not None
            else np.ones(n_occ_E, dtype=float)
        )
        D_half = (C_orth * w_occ[None, :]) @ C_orth.T
        D_tot = 2.0 * D_half

        J_EE = (Jm_E @ D_half.ravel()).reshape(n_E, n_E)
        K_EE = (Km_E @ D_half.ravel()).reshape(n_E, n_E)
        F_EE_1c = T_EE + V_EE + 2.0 * J_EE - K_EE
        e_int_E = float(np.sum(D_half * (T_EE + V_EE + F_EE_1c)))
        if include_internal_env_energy:
            e_const += e_int_E

        # Active nuclei <-> spectator E exact electrostatic interaction
        for Z_a, R_a in zip(act_Z, act_xyz):
            d_aE = float(np.linalg.norm(R_a - R_E))
            if d_aE > 1.0e-10:
                v_coul_at_a = float(one_center_coulomb_potential(E.basis, D_tot, R_a[None, :])[0])
                e_const += Z_a * (E.z_nuc / d_aE - v_coul_at_a)

        Q_E = analytical_multipole_moments(E.basis, D_tot, lmax=2)
        spec_data.append(
            dict(
                E=E,
                R_E=R_E,
                mp=mp,
                S_EE=S_EE,
                S_EE_inv=S_EE_inv,
                K_EE=K_EE,
                F_EE_1c=F_EE_1c,
                C_orth=C_orth,
                w_occ=w_occ,
                D_half=D_half,
                D_tot=D_tot,
                Q_E=Q_E,
            )
        )

    # Spectator-spectator scalar electrostatic energy (analytical point-nucleus + exact 1c potential)
    if include_internal_env_energy:
        for i in range(len(spec_data)):
            sd_i = spec_data[i]
            E_i, R_i = sd_i["E"], sd_i["R_E"]
            for j in range(i):
                sd_j = spec_data[j]
                E_j, R_j = sd_j["E"], sd_j["R_E"]
                d_ij = float(np.linalg.norm(R_i - R_j))
                if d_ij <= 1.0e-10:
                    continue
                V_ij_l0 = analytical_l0_electrostatic_matrix(E_i.basis, E_j.basis, sd_j["D_tot"], E_j.z_nuc)
                v_coul_j_at_i = float(one_center_coulomb_potential(E_j.basis, sd_j["D_tot"], R_i[None, :])[0])
                # Z_i * (Z_j / d_ij - V_coul_j(R_i)) + Tr[D_tot_i * (-Z_j/r_j + V_coul_j)]
                e_const += E_i.z_nuc * (E_j.z_nuc / d_ij - v_coul_j_at_i) + float(np.sum(sd_i["D_tot"] * V_ij_l0))

    # 2. Analytical electrostatics V_es_AA, 2c-RI exchange K_AA, and joint PK blocks
    V_es_AA = np.zeros((n_act, n_act), dtype=float)
    K_AA_tot = np.zeros((n_act, n_act), dtype=float)
    S_AB_blocks: List[np.ndarray] = []
    F_AB_blocks: List[np.ndarray] = []
    F_BB_diag: List[np.ndarray] = []

    for idx_e, sd in enumerate(spec_data):
        E = sd["E"]
        R_E = sd["R_E"]
        mp = sd["mp"]
        n_E = len(E.basis)
        C_orth = sd["C_orth"]
        w_occ = sd["w_occ"]
        sqrt_w = np.sqrt(np.maximum(w_occ, 0.0))

        V_aa_blocks: List[np.ndarray] = []
        K_aa_blocks: List[np.ndarray] = []
        S_AE = np.zeros((n_act, n_E), dtype=float)
        F_AE = np.zeros((n_act, n_E), dtype=float)
        F_EE = sd["F_EE_1c"].copy()
        V_nuc_on_E_by_ia: List[np.ndarray] = []

        for ia in range(n_act_atoms):
            idx_a = act_idx_by_atom[ia]
            bas_a = act_basis_by_atom[ia]
            R_a = act_xyz[ia]
            d_aE = float(np.linalg.norm(R_a - R_E))
            if d_aE < 1.0e-10:
                V_aa_blocks.append(np.zeros((len(bas_a), len(bas_a)), dtype=float))
                K_aa_blocks.append(np.zeros((len(bas_a), len(bas_a)), dtype=float))
                continue

            # Exact analytical two-center overlap S_{ia, E}
            S_aE = analytical_two_center_overlap(bas_a, E.basis)
            S_AE[idx_a, :] = S_aE

            # Exact analytical electrostatic block V_{ia, ia}^{(E)} via compute_genvab
            if mp and mp.get("vexp") and mp.get("vcoef"):
                V_aa_E = analytical_model_potential_matrix(bas_a, R_E, mp["vexp"], mp["vcoef"])
            else:
                V_aa_E = analytical_l0_electrostatic_matrix(bas_a, E.basis, sd["D_tot"], E.z_nuc)

            # Exact analytical L=1, 2 far-field multipole shift for anisotropic spectators
            rel = (R_a - R_E)[None, :]
            Y_rel = real_spherical_harmonics(rel, 2)
            v_mult_shift = 0.0
            for L in (1, 2):
                pref_L = (4.0 * math.pi / (2 * L + 1)) / (d_aE ** (L + 1))
                for M in range(-L, L + 1):
                    q_lm = sd["Q_E"].get((L, M), 0.0)
                    if abs(q_lm) > 1.0e-12:
                        v_mult_shift += pref_L * q_lm * float(Y_rel[(L, M)][0])
            if abs(v_mult_shift) > 1.0e-15:
                V_aa_E = V_aa_E + v_mult_shift * act_1c_data[ia]["S_aa"]

            V_aa_blocks.append(V_aa_E)
            V_es_AA[np.ix_(idx_a, idx_a)] += V_aa_E

            # Zero-parameter symmetric Mulliken 2c-RI exchange (Decision 2 primary)
            if include_exchange and float(np.max(np.abs(S_aE))) > 1.0e-6:
                S_aa_inv = act_1c_data[ia]["S_aa_inv"]
                Km_aa = act_1c_data[ia]["Km_aa"]
                n_a = len(bas_a)
                M_aE = S_aE @ sd["S_EE_inv"]
                M_Ea = S_aE.T @ S_aa_inv
                K_E_side = M_aE @ sd["K_EE"] @ M_aE.T
                D_E_on_a = M_Ea.T @ sd["D_half"] @ M_Ea
                K_a_side = (Km_aa @ D_E_on_a.ravel()).reshape(n_a, n_a)
                K_cross = (S_aE @ sd["D_half"] @ S_aE.T) / d_aE
                K_aa_E = 0.25 * K_E_side + 0.25 * K_a_side + 0.50 * K_cross
            else:
                K_aa_E = np.zeros((len(bas_a), len(bas_a)), dtype=float)
            K_aa_blocks.append(K_aa_E)
            K_AA_tot[np.ix_(idx_a, idx_a)] += K_aa_E

            # Analytical nuclear attraction of active atom ia on spectator E via compute_genvab
            V_nuc_a_on_E = analytical_genvab_matrix(E.basis, R_a, [0], [0], [0.0], [-act_Z[ia]])
            V_nuc_on_E_by_ia.append(V_nuc_a_on_E)
            F_EE = F_EE + V_nuc_a_on_E

            # Analytical cross-Fock F_{ia, E} = <chi^A | (T + V_E + 2J_E - K_E) + V_nuc^A | chi^E>
            # Acting F_EE_1c to the right on E's eigenstates + symmetric Mulliken 2c-RI for V_nuc^A:
            F_AE[idx_a, :] = (
                S_aE @ sd["S_EE_inv"] @ sd["F_EE_1c"]
                + 0.5 * (
                    act_1c_data[ia]["V_aa"] @ act_1c_data[ia]["S_aa_inv"] @ S_aE
                    + S_aE @ sd["S_EE_inv"] @ V_nuc_a_on_E
                )
            )

        # Active cross-atom blocks (ia < ib) via closed-form symmetric overlap projection
        for ia in range(n_act_atoms):
            idx_a = act_idx_by_atom[ia]
            S_aa_inv = act_1c_data[ia]["S_aa_inv"]
            for ib in range(ia + 1, n_act_atoms):
                idx_b = act_idx_by_atom[ib]
                S_bb_inv = act_1c_data[ib]["S_aa_inv"]
                S_ab = S_bare_act[np.ix_(idx_a, idx_b)]
                V_ab = 0.5 * (V_aa_blocks[ia] @ S_aa_inv @ S_ab + S_ab @ S_bb_inv @ V_aa_blocks[ib])
                V_es_AA[np.ix_(idx_a, idx_b)] += V_ab
                V_es_AA[np.ix_(idx_b, idx_a)] += V_ab.T
                if include_exchange:
                    K_ab = 0.5 * (K_aa_blocks[ia] @ S_aa_inv @ S_ab + S_ab @ S_bb_inv @ K_aa_blocks[ib])
                    K_AA_tot[np.ix_(idx_a, idx_b)] += K_ab
                    K_AA_tot[np.ix_(idx_b, idx_a)] += K_ab.T

        # Analytical external electrostatic shift of other active nuclei & spectators on F_EE and F_AE
        V_ext_other_E = np.zeros((n_E, n_E), dtype=float)
        for idx_e2, sd2 in enumerate(spec_data):
            if idx_e2 == idx_e:
                continue
            d_12 = float(np.linalg.norm(R_E - sd2["R_E"]))
            if d_12 > 1.0e-10:
                V_e2 = analytical_l0_electrostatic_matrix(E.basis, sd2["E"].basis, sd2["D_tot"], sd2["E"].z_nuc)
                F_EE = F_EE + V_e2
                V_ext_other_E = V_ext_other_E + V_e2
        for ia in range(n_act_atoms):
            idx_a = act_idx_by_atom[ia]
            if float(np.max(np.abs(S_AE[idx_a, :]))) < 1.0e-12:
                continue
            V_other_nuc_ia = V_ext_other_E.copy()
            for ib in range(n_act_atoms):
                if ib != ia and ib < len(V_nuc_on_E_by_ia):
                    V_other_nuc_ia = V_other_nuc_ia + V_nuc_on_E_by_ia[ib]
            F_AE[idx_a, :] += S_AE[idx_a, :] @ sd["S_EE_inv"] @ V_other_nuc_ia

        S_AB_blocks.append((S_AE @ C_orth) * sqrt_w[None, :])
        F_AB_blocks.append((F_AE @ C_orth) * sqrt_w[None, :])
        F_BB_diag.append((C_orth.T @ F_EE @ C_orth) * np.outer(sqrt_w, sqrt_w))

    S_eff = active_ints.S.copy()
    h_eff = active_ints.h + V_es_AA
    if include_exchange:
        h_eff = h_eff - K_AA_tot

    # 3. Exact joint (S_{BB}^orb)^{-1} projector & analytical Rayleigh-Ritz back-projection
    if S_AB_blocks:
        S_AB_orb = np.hstack(S_AB_blocks)
        F_AB_orb = np.hstack(F_AB_blocks)
        offsets = np.cumsum([0] + [b.shape[1] for b in S_AB_blocks])
        n_tot_orb = int(offsets[-1])
        S_BB_orb = np.eye(n_tot_orb, dtype=float)
        F_BB_orb = np.zeros((n_tot_orb, n_tot_orb), dtype=float)

        for i, fb in enumerate(F_BB_diag):
            sl_i = slice(offsets[i], offsets[i + 1])
            F_BB_orb[sl_i, sl_i] = fb
            sd_i = spec_data[i]
            Ci = sd_i["C_orth"]
            sw_i = np.sqrt(np.maximum(sd_i["w_occ"], 0.0))
            for j in range(i):
                sd_j = spec_data[j]
                d_ij = float(np.linalg.norm(sd_i["R_E"] - sd_j["R_E"]))
                if d_ij > ovlp_cutoff:
                    continue
                S_ij_ao = analytical_two_center_overlap(sd_i["E"].basis, sd_j["E"].basis)
                if float(np.max(np.abs(S_ij_ao))) < 1.0e-7:
                    continue
                sl_j = slice(offsets[j], offsets[j + 1])
                Cj = sd_j["C_orth"]
                sw_j = np.sqrt(np.maximum(sd_j["w_occ"], 0.0))
                s_ij = (Ci.T @ S_ij_ao @ Cj) * np.outer(sw_i, sw_j)
                S_BB_orb[sl_i, sl_j] = s_ij
                S_BB_orb[sl_j, sl_i] = s_ij.T
                # Symmetric analytical Huzinaga off-diagonal coupling
                f_ij = 0.5 * (F_BB_diag[i] @ s_ij + s_ij @ F_BB_diag[j])
                F_BB_orb[sl_i, sl_j] = f_ij
                F_BB_orb[sl_j, sl_i] = f_ij.T

        S_BB_orb = 0.5 * (S_BB_orb + S_BB_orb.T)
        F_BB_orb = 0.5 * (F_BB_orb + F_BB_orb.T)
        P_BA_orb = np.linalg.solve(S_BB_orb, S_AB_orb.T)
        S_eff = S_eff - S_AB_orb @ P_BA_orb
        h_eff = h_eff - F_AB_orb @ P_BA_orb - P_BA_orb.T @ F_AB_orb.T + P_BA_orb.T @ F_BB_orb @ P_BA_orb

    S_eff = 0.5 * (S_eff + S_eff.T)
    ws, vs = np.linalg.eigh(S_eff)
    S_eff = (vs * np.maximum(ws, 0.0)) @ vs.T
    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)
    eri_eff = _renormalize_active_eri(active_ints.S, S_eff, active_ints.eri) if active_ints.eri is not None else None
    return EmbeddedAOIntegrals(
        basis=basis_act,
        atom_of=atom_of.copy(),
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=e_const,
        S_bare=S_bare_act,
        h_bare=getattr(active_ints, "h_bare", active_ints.h),
        L_backproj=getattr(active_ints, "L_backproj", None),
    )


# ---------------------------------------------------------------------------
# Stage 11: Transition-metal ROHF, C_4v slab embedding & CO/Ni(100) chemisorption
# ---------------------------------------------------------------------------

def rotate_z_sto_matrix(basis: Sequence[STO], phi: float) -> np.ndarray:
    """Exact orthogonal block-diagonal basis rotation matrix U(phi) for a rotation of
    the coordinate system by angle ``phi`` around the z-axis."""
    n = len(basis)
    U = np.zeros((n, n))
    for i, fi in enumerate(basis):
        if fi.m == 0:
            U[i, i] = 1.0
        elif fi.m > 0:
            m = fi.m
            j = next(
                k for k, fk in enumerate(basis)
                if fk.n == fi.n and fk.l == fi.l and fk.m == -m and abs(fk.zeta - fi.zeta) < 1e-8
            )
            c, s = math.cos(m * phi), math.sin(m * phi)
            U[i, i] = c
            U[i, j] = -s
            U[j, i] = s
            U[j, j] = c
    return U


def solve_atomic_ni_rohf(basis_name: str = "DZP", center: Sequence[float] = (0.0, 0.0, 0.0)):
    """Solve exact 1-center atomic ROHF for ground-state Ni (3d^8 4s^2, ^3F, M_S = 1)
    with holes in (l=2, m=0) and (l=2, m=-2).

    Returns ``(basis, S, T, V, eri, E_tot, C_core, C_val)`` where ``C_core`` has the
    9 doubly-occupied [Ar] core orbitals and ``C_val`` has the 6 valence orbitals
    ordered as ``[4s(0), 3d_{xy}(+2), 3d_{xz}(+1), 3d_{yz}(-1), 3d_{z^2}(0), 3d_{x^2-y^2}(-2)]``."""
    from scipy.linalg import eigh
    from phatpsy.localized_vb import atom_basis

    b = atom_basis(tuple(float(x) for x in center), "Ni", basis_name)
    S, T, V, eri = one_center_ao_matrices(b, 28.0)
    h = T + V
    n = len(b)
    Jm = eri.reshape(n * n, n * n)
    Km = np.ascontiguousarray(eri.transpose(0, 3, 2, 1)).reshape(n * n, n * n)
    docc_spec = {(0, 0): 4, (1, 0): 2, (1, 1): 2, (1, -1): 2, (2, 2): 1, (2, 1): 1, (2, -1): 1}
    socc_spec = {(2, 0): 1, (2, -2): 1}
    Da = np.zeros((n, n))
    Db = np.zeros((n, n))
    for l in range(3):
        for m in range(-l, l + 1):
            idx = [i for i, f in enumerate(b) if f.l == l and f.m == m]
            if not idx:
                continue
            _, v = eigh(h[np.ix_(idx, idx)], S[np.ix_(idx, idx)])
            nd, ns = docc_spec.get((l, m), 0), socc_spec.get((l, m), 0)
            C_lm = np.zeros((n, nd + ns))
            C_lm[idx, :] = v[:, :nd + ns]
            if nd:
                Da += C_lm[:, :nd] @ C_lm[:, :nd].T
                Db += C_lm[:, :nd] @ C_lm[:, :nd].T
            if ns:
                Da += C_lm[:, nd:] @ C_lm[:, nd:].T
    for _ in range(60):
        Dt = Da + Db
        J = (Jm @ Dt.ravel()).reshape(n, n)
        Ka = (Km @ Da.ravel()).reshape(n, n)
        Kb = (Km @ Db.ravel()).reshape(n, n)
        Fa = h + J - Ka
        Fb = h + J - Kb
        Fc = 0.5 * (Fa + Fb)
        Da_n = np.zeros((n, n))
        Db_n = np.zeros((n, n))
        orbs_c, orbs_v = [], []
        for (l, m), nd in docc_spec.items():
            idx = [i for i, f in enumerate(b) if f.l == l and f.m == m]
            _, v = eigh(Fc[np.ix_(idx, idx)], S[np.ix_(idx, idx)])
            C_lm = np.zeros((n, nd))
            C_lm[idx, :] = v[:, :nd]
            Da_n += C_lm @ C_lm.T
            Db_n += C_lm @ C_lm.T
            if l == 0:
                for k in range(3):
                    orbs_c.append(C_lm[:, k])
                orbs_v.append(C_lm[:, 3])
            elif l == 1:
                for k in range(2):
                    orbs_c.append(C_lm[:, k])
            elif l == 2:
                orbs_v.append(C_lm[:, 0])
        for (l, m), ns in socc_spec.items():
            idx = [i for i, f in enumerate(b) if f.l == l and f.m == m]
            _, v = eigh(Fa[np.ix_(idx, idx)], S[np.ix_(idx, idx)])
            C_lm = np.zeros((n, ns))
            C_lm[idx, :] = v[:, :ns]
            Da_n += C_lm @ C_lm.T
            orbs_v.append(C_lm[:, 0])
        if np.linalg.norm(Da_n - Da) + np.linalg.norm(Db_n - Db) < 1e-12:
            Da, Db = Da_n, Db_n
            break
        Da = 0.7 * Da_n + 0.3 * Da
        Db = 0.7 * Db_n + 0.3 * Db
    Dt = Da + Db
    J = (Jm @ Dt.ravel()).reshape(n, n)
    Ka = (Km @ Da.ravel()).reshape(n, n)
    Kb = (Km @ Db.ravel()).reshape(n, n)
    E_tot = float(np.sum(h * Dt) + 0.5 * np.sum(J * Dt) - 0.5 * (np.sum(Ka * Da) + np.sum(Kb * Db)))
    C_core = np.column_stack(orbs_c)
    C_val = np.column_stack(orbs_v)
    return b, S, T, V, eri, E_tot, C_core, C_val


def build_active_ni_co_integrals(
    R_NiC: float,
    R_CO: float = 2.132,
    basis_name: str = "DZP",
    n_eta: int = 28,
    n_phi: int = 12,
    lmax: int = 14,
    mmax: int = 4,
) -> Tuple[EmbeddedAOIntegrals, np.ndarray]:
    """Build the 45-AO active-complex integrals for collinear ``Ni1(0,0,0)--C(0,0,R_NiC)--O(0,0,R_NiC+R_CO)``
    with ``Ni1``'s 18-electron ``[Ar]`` core embedded consistently across all 45 AOs (including the
    exact two-center ``(Ni1, C)`` and ``(Ni1, O)`` core-projection blocks).

    Returns ``(mol_ints_embedded, C_val_Ni_sub)``."""
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import molecular_ao_integrals

    bNi_full, S_Ni, T_Ni, V_Ni, eri_Ni, _, C_core_Ni, C_val_Ni = solve_atomic_ni_rohf(basis_name, (0.0, 0.0, 0.0))
    n_Ni_full = len(bNi_full)
    val_idx_Ni = [i for i, f in enumerate(bNi_full) if (f.n == 3 and f.l == 2) or (f.n == 4)]
    bNi_val = [bNi_full[i] for i in val_idx_Ni]
    n_Ni = len(bNi_val)

    class _DummyNi:
        nao = n_Ni_full
        S = S_Ni
        h = T_Ni + V_Ni
        eri = eri_Ni
        vnn = 0.0
        basis = bNi_full
        atom_of = np.zeros(n_Ni_full, dtype=int)

        def jk_matrices(self):
            return (
                self.eri.reshape(n_Ni_full ** 2, n_Ni_full ** 2),
                np.ascontiguousarray(self.eri.transpose(0, 3, 2, 1)).reshape(n_Ni_full ** 2, n_Ni_full ** 2),
            )

    emb_Ni_1c = embed_from_full_integrals(_DummyNi(), C_core_Ni, val_idx_Ni, mode="exact_backprojected")
    D_core_Ni = C_core_Ni @ C_core_Ni.T
    Jm_Ni, Km_Ni = _DummyNi().jk_matrices()
    F_Ni_core = (T_Ni + V_Ni) + (
        2.0 * (Jm_Ni @ D_core_Ni.ravel()) - (Km_Ni @ D_core_Ni.ravel())
    ).reshape(n_Ni_full, n_Ni_full)
    L_Ni = np.eye(n_Ni_full)[:, val_idx_Ni] - D_core_Ni @ S_Ni[:, val_idx_Ni]

    R_C = (0.0, 0.0, float(R_NiC))
    R_O = (0.0, 0.0, float(R_NiC + R_CO))
    bC = atom_basis(R_C, "C", basis_name)
    bO = atom_basis(R_O, "O", basis_name)
    n_C = len(bC)

    mol_ints = molecular_ao_integrals(
        [(10.0, (0.0, 0.0, 0.0), bNi_val), (6.0, R_C, bC), (8.0, R_O, bO)],
        n_eta=n_eta, n_phi=n_phi, lmax=lmax, mmax=mmax,
    )
    nao = mol_ints.nao
    idx_Ni = np.arange(0, n_Ni)
    idx_C = np.arange(n_Ni, n_Ni + n_C)
    idx_O = np.arange(n_Ni + n_C, nao)

    T_Ni_val = T_Ni[np.ix_(val_idx_Ni, val_idx_Ni)]
    V_Ni_val_10 = V_Ni[np.ix_(val_idx_Ni, val_idx_Ni)] * (10.0 / 28.0)
    V_ext_on_Ni = mol_ints.h[np.ix_(idx_Ni, idx_Ni)] - (T_Ni_val + V_Ni_val_10)

    S_bare_all = mol_ints.S.copy()
    S_bare_all[np.ix_(idx_Ni, idx_Ni)] = S_Ni[np.ix_(val_idx_Ni, val_idx_Ni)]

    S_eff = S_bare_all.copy()
    S_eff[np.ix_(idx_Ni, idx_Ni)] = emb_Ni_1c.S

    v_ext_at_Ni = -(6.0 / R_NiC + 8.0 / (R_NiC + R_CO))
    S_Ni_val_core = S_Ni[val_idx_Ni, :] @ C_core_Ni
    h_eff = mol_ints.h.copy()
    h_eff[np.ix_(idx_Ni, idx_Ni)] = emb_Ni_1c.h + (
        V_ext_on_Ni - v_ext_at_Ni * (S_Ni_val_core @ S_Ni_val_core.T)
    )
    E_core_orb_Ni = C_core_Ni.T @ F_Ni_core @ C_core_Ni + v_ext_at_Ni * np.eye(9)
    F_core_Nif = C_core_Ni.T @ F_Ni_core + v_ext_at_Ni * (C_core_Ni.T @ S_Ni)

    S_CO_core = {}
    F_CO_core = {}
    for key, idx_sub, b_sub, R_sub, Z_sub in [("C", idx_C, bC, R_C, 6.0), ("O", idx_O, bO, R_O, 8.0)]:
        g_pair = ProlateGrid((0.0, 0.0, 0.0), R_sub, zeta_min=1.0, n_eta=n_eta, n_phi=n_phi)
        w_p = g_pair.weights
        pts_p = np.stack([g_pair.X.ravel(), g_pair.Y.ravel(), g_pair.Z.ravel()], axis=1)
        chi_sub = np.array([g_pair.evaluate(f) for f in b_sub])
        chi_Ni_f = np.array([g_pair.evaluate(f) for f in bNi_full])
        tchi_Ni_f = np.array([g_pair.kinetic_applied(f) for f in bNi_full])

        v_coul_core = one_center_coulomb_potential(bNi_full, 2.0 * D_core_Ni, pts_p).reshape(g_pair.shape)
        v_pen_grid = v_coul_core - 18.0 / np.maximum(g_pair.r_a, 1e-12)
        V_pen_sub = np.einsum("pijk,qijk,ijk->pq", chi_sub, chi_sub, w_p * v_pen_grid)

        S_sub_Nif = np.einsum("pijk,qijk,ijk->pq", chi_sub, chi_Ni_f, w_p)
        T_sub_Nif = np.einsum("pijk,qijk,ijk->pq", chi_sub, tchi_Ni_f, w_p)
        other_Z = 8.0 if Z_sub == 6.0 else 6.0
        other_R = R_O if Z_sub == 6.0 else R_C
        r_other = np.linalg.norm(pts_p - np.asarray(other_R)[None, :], axis=1).reshape(g_pair.shape)
        v_tot_pair = (
            -28.0 / np.maximum(g_pair.r_a, 1e-12)
            - Z_sub / np.maximum(g_pair.r_b, 1e-12)
            - other_Z / np.maximum(r_other, 1e-12)
            + v_coul_core
        )
        V_sub_Nif = np.einsum("pijk,qijk,ijk->pq", chi_sub, chi_Ni_f, w_p * v_tot_pair)

        S_sub_core = S_sub_Nif @ C_core_Ni
        n_sub = len(b_sub)
        K_sub_sub = np.zeros((n_sub, n_sub))
        K_sub_Nif = np.zeros((n_sub, n_Ni_full))
        for b in range(9):
            if np.linalg.norm(S_sub_core[:, b]) < 1e-3:
                continue
            psi_b = np.tensordot(C_core_Ni[:, b], chi_Ni_f, axes=(0, 0))
            rho_all = np.concatenate([chi_sub * psi_b[None, ...], chi_Ni_f * psi_b[None, ...]], axis=0)
            K_all = g_pair.coulomb_matrix(rho_all, lmax=min(lmax, 12))
            K_sub_sub += K_all[:n_sub, :n_sub]
            K_sub_Nif += K_all[:n_sub, n_sub:]

        F_sub_Nif = T_sub_Nif + V_sub_Nif - K_sub_Nif
        F_sub_core = F_sub_Nif @ C_core_Ni
        S_CO_core[key] = (idx_sub, S_sub_core)
        F_CO_core[key] = (idx_sub, F_sub_core)

        h_eff[np.ix_(idx_sub, idx_sub)] += V_pen_sub - K_sub_sub - (
            S_sub_core @ F_sub_core.T + F_sub_core @ S_sub_core.T - S_sub_core @ E_core_orb_Ni @ S_sub_core.T
        )
        S_eff[np.ix_(idx_sub, idx_sub)] -= S_sub_core @ S_sub_core.T

        S_sub_Ni_eff = S_sub_Nif @ L_Ni
        h_sub_Ni_eff = (F_sub_Nif - S_sub_core @ F_core_Nif) @ L_Ni
        S_eff[np.ix_(idx_sub, idx_Ni)] = S_sub_Ni_eff
        S_eff[np.ix_(idx_Ni, idx_sub)] = S_sub_Ni_eff.T
        h_eff[np.ix_(idx_sub, idx_Ni)] = h_sub_Ni_eff
        h_eff[np.ix_(idx_Ni, idx_sub)] = h_sub_Ni_eff.T

    idx_C_s, S_C_c = S_CO_core["C"]
    _, F_C_c = F_CO_core["C"]
    idx_O_s, S_O_c = S_CO_core["O"]
    _, F_O_c = F_CO_core["O"]
    dS_CO = S_C_c @ S_O_c.T
    dh_CO = S_C_c @ F_O_c.T + F_C_c @ S_O_c.T - S_C_c @ E_core_orb_Ni @ S_O_c.T
    S_eff[np.ix_(idx_C_s, idx_O_s)] -= dS_CO
    S_eff[np.ix_(idx_O_s, idx_C_s)] -= dS_CO.T
    h_eff[np.ix_(idx_C_s, idx_O_s)] -= dh_CO
    h_eff[np.ix_(idx_O_s, idx_C_s)] -= dh_CO.T

    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)

    eri_eff = _renormalize_active_eri(S_bare_all, S_eff, mol_ints.eri)
    eri_eff[np.ix_(idx_Ni, idx_Ni, idx_Ni, idx_Ni)] = emb_Ni_1c.eri

    v_pen_C = float(one_center_coulomb_potential(bNi_full, 2.0 * D_core_Ni, np.array([R_C]))[0]) - 18.0 / R_NiC
    v_pen_O = float(one_center_coulomb_potential(bNi_full, 2.0 * D_core_Ni, np.array([R_O]))[0]) - 18.0 / (R_NiC + R_CO)
    vnn_tot = float(mol_ints.vnn) + float(emb_Ni_1c.vnn) - 6.0 * v_pen_C - 8.0 * v_pen_O

    return EmbeddedAOIntegrals(
        basis=mol_ints.basis,
        atom_of=mol_ints.atom_of,
        S=S_eff,
        h=h_eff,
        eri=eri_eff,
        vnn=vnn_tot,
        S_bare=S_bare_all,
        h_bare=mol_ints.h,
    ), C_val_Ni[val_idx_Ni, :]


def embed_collinear_in_c4v_slab(
    mol_act: EmbeddedAOIntegrals,
    act_charges: Sequence[float],
    act_coords: Sequence[Sequence[float]],
    surf_rep: FrozenEnvironmentAtom,
    sub_rep: FrozenEnvironmentAtom,
    n_eta: int = 24,
    n_phi: int = 12,
    lmax_exch: int = 10,
    include_exchange: bool = True,
) -> Tuple[EmbeddedAOIntegrals, float, float]:
    """Embed a collinear active complex (on the z-axis) inside the 8-neighbor C_4v
    Ni(100) slab (4 surface neighbors rotated from ``surf_rep`` by k*pi/2 + 4 subsurface
    neighbors rotated from ``sub_rep`` by k*pi/2), using the exact joint environment
    overlap metric (S_BB)^-1 with zero empirical pk_scale damping.

    Returns ``(mol_slab_embedded, lambda_min_exact, lambda_min_naive)``."""
    from scipy.linalg import eigh

    nao = mol_act.nao
    basis_act = mol_act.basis
    atom_of = mol_act.atom_of
    n_centers = len(act_coords)
    act_xyz = [np.asarray(c, dtype=float) for c in act_coords]

    def _rep_fingerprint(rep: FrozenEnvironmentAtom) -> tuple:
        return (
            float(rep.z_nuc),
            tuple(round(float(x), 6) for x in rep.center),
            tuple((f.n, f.l, f.m, round(float(f.zeta), 6)) for f in rep.basis),
            round(float(np.sum(rep.C_occ ** 2)), 10),
            round(float(np.sum(rep.occ_weights)), 10) if rep.occ_weights is not None else None,
        )

    slab_cache_key = (_rep_fingerprint(surf_rep), _rep_fingerprint(sub_rep), n_eta, n_phi)
    if not hasattr(embed_collinear_in_c4v_slab, "_slab_cache"):
        embed_collinear_in_c4v_slab._slab_cache = {}
    if slab_cache_key not in embed_collinear_in_c4v_slab._slab_cache:
        S_E_1c, T_E_1c, V_E_1c, eri_E_1c = one_center_ao_matrices(surf_rep.basis, surf_rep.z_nuc)
        n_E = len(surf_rep.basis)
        Jm_E = eri_E_1c.reshape(n_E * n_E, n_E * n_E)
        Km_E = np.ascontiguousarray(eri_E_1c.transpose(0, 3, 2, 1)).reshape(n_E * n_E, n_E * n_E)

        env_atoms: List[FrozenEnvironmentAtom] = []
        rep_meta = []
        for rep in [surf_rep, sub_rep]:
            w_occ = rep.occ_weights if rep.occ_weights is not None else np.ones(rep.C_occ.shape[1])
            D_rep = (rep.C_occ * w_occ[None, :]) @ rep.C_occ.T
            J_EE = (Jm_E @ D_rep.ravel()).reshape(n_E, n_E)
            K_EE = (Km_E @ D_rep.ravel()).reshape(n_E, n_E)
            F_EE_1c = T_E_1c + V_E_1c + 2.0 * J_EE - K_EE
            F_orb_1c = rep.C_occ.T @ F_EE_1c @ rep.C_occ
            rep_meta.append((rep, w_occ, D_rep, F_orb_1c))
            x0, y0, z0 = rep.center
            for k in range(4):
                phi = k * (0.5 * math.pi)
                c, s = math.cos(phi), math.sin(phi)
                xyz_k = (c * x0 - s * y0, s * x0 + c * y0, z0)
                U_E = rotate_z_sto_matrix(rep.basis, phi)
                b_k = [STO(xyz_k, f.n, f.l, f.m, f.zeta, f.norm()) for f in rep.basis]
                env_atoms.append(FrozenEnvironmentAtom(rep.z_nuc, xyz_k, b_k, U_E @ rep.C_occ, w_occ.copy()))

        n_orb_per = surf_rep.C_occ.shape[1]
        n_tot_orb = 8 * n_orb_per
        S_BB_orb = np.eye(n_tot_orb)
        F_BB_base = np.zeros((n_tot_orb, n_tot_orb))
        pair_cache: Dict[Tuple[float, float, float], Tuple[np.ndarray, np.ndarray]] = {}
        for i in range(8):
            Ei = env_atoms[i]
            wi = Ei.occ_weights if Ei.occ_weights is not None else np.ones(n_orb_per)
            for j in range(i):
                Ej = env_atoms[j]
                wj = Ej.occ_weights if Ej.occ_weights is not None else np.ones(n_orb_per)
                d_ij = float(np.linalg.norm(np.asarray(Ei.center) - np.asarray(Ej.center)))
                if d_ij > 7.5:
                    continue
                key = tuple(round(float(Ei.center[a] - Ej.center[a]), 5) for a in range(3))
                if key not in pair_cache:
                    g_ij = ProlateGrid(Ei.center, Ej.center, zeta_min=0.95, n_eta=20, n_phi=10)
                    w_ij = g_ij.weights
                    chi_i = np.array([g_ij.evaluate(f) for f in Ei.basis])
                    chi_j = np.array([g_ij.evaluate(f) for f in Ej.basis])
                    tchi_j = np.array([g_ij.kinetic_applied(f) for f in Ej.basis])
                    pts_ij = np.stack([g_ij.X.ravel(), g_ij.Y.ravel(), g_ij.Z.ravel()], axis=1)
                    Di = (Ei.C_occ * wi[None, :]) @ Ei.C_occ.T
                    Dj = (Ej.C_occ * wj[None, :]) @ Ej.C_occ.T
                    vc_i = one_center_coulomb_potential(Ei.basis, 2.0 * Di, pts_ij).reshape(g_ij.shape)
                    vc_j = one_center_coulomb_potential(Ej.basis, 2.0 * Dj, pts_ij).reshape(g_ij.shape)
                    v_ij = (
                        -Ei.z_nuc / np.maximum(g_ij.r_a, 1e-12) + vc_i
                        - Ej.z_nuc / np.maximum(g_ij.r_b, 1e-12) + vc_j
                    )
                    S_ij_ao = np.einsum("pijk,qijk,ijk->pq", chi_i, chi_j, w_ij)
                    F_ij_ao = np.einsum("pijk,qijk,ijk->pq", chi_i, tchi_j, w_ij) + np.einsum(
                        "pijk,qijk,ijk->pq", chi_i, chi_j, w_ij * v_ij
                    )
                    pair_cache[key] = (S_ij_ao, F_ij_ao)
                S_ij_ao, F_ij_ao = pair_cache[key]
                w_scale = np.sqrt(np.outer(wi, wj))
                s_ij = (Ei.C_occ.T @ S_ij_ao @ Ej.C_occ) * w_scale
                f_ij = (Ei.C_occ.T @ F_ij_ao @ Ej.C_occ) * w_scale
                sl_i = slice(i * n_orb_per, (i + 1) * n_orb_per)
                sl_j = slice(j * n_orb_per, (j + 1) * n_orb_per)
                S_BB_orb[sl_i, sl_j] = s_ij
                S_BB_orb[sl_j, sl_i] = s_ij.T
                F_BB_base[sl_i, sl_j] = f_ij
                F_BB_base[sl_j, sl_i] = f_ij.T
        S_BB_inv = np.linalg.inv(S_BB_orb)
        embed_collinear_in_c4v_slab._slab_cache[slab_cache_key] = (
            env_atoms, rep_meta, S_BB_orb, S_BB_inv, F_BB_base
        )

    env_atoms, rep_meta, S_BB_orb, S_BB_inv, F_BB_base = embed_collinear_in_c4v_slab._slab_cache[slab_cache_key]

    # Precompute the slab embedding of the central substrate atom ia = 0 (Ni1 at (0,0,0)),
    # whose 15 valence AOs directly coordinate the 8 slab neighbors (Ni2..Ni9), and cache
    # its exact 15x15 slab-projected metric S_00_slab, Fock shift dh_00_slab, and L_0_slab!
    idx_0 = np.where(atom_of == 0)[0]
    n_0 = len(idx_0)
    b_0 = [basis_act[i] for i in idx_0]
    R_0 = act_xyz[0]
    U_0_list = [rotate_z_sto_matrix(b_0, k * (0.5 * math.pi)) for k in range(4)]

    ni1_cache_key = (slab_cache_key, n_0, tuple(round(f.zeta, 4) for f in b_0), lmax_exch, include_exchange)
    if not hasattr(embed_collinear_in_c4v_slab, "_ni1_cache"):
        embed_collinear_in_c4v_slab._ni1_cache = {}
    if ni1_cache_key not in embed_collinear_in_c4v_slab._ni1_cache:
        V_pen_00 = np.zeros((n_0, n_0))
        K_00_tot = np.zeros((n_0, n_0))
        S_0B_blocks = []
        F_0B_blocks = []
        F_BB_diag_0 = []

        for rep, w_occ, D_rep, F_orb_1c in rep_meta:
            R_rep = np.asarray(rep.center, dtype=float)
            g_pair = ProlateGrid(R_0, R_rep, zeta_min=0.95, n_eta=n_eta, n_phi=n_phi)
            w_p = g_pair.weights
            pts_p = np.stack([g_pair.X.ravel(), g_pair.Y.ravel(), g_pair.Z.ravel()], axis=1)
            chi_0 = np.array([g_pair.evaluate(f) for f in b_0])
            chi_E = np.array([g_pair.evaluate(f) for f in rep.basis])
            tchi_E = np.array([g_pair.kinetic_applied(f) for f in rep.basis])

            v_coul_E = one_center_coulomb_potential(rep.basis, 2.0 * D_rep, pts_p).reshape(g_pair.shape)
            v_pen_E = v_coul_E - rep.z_nuc / np.maximum(g_pair.r_b, 1e-12)
            V_pen_rep = np.einsum("pijk,qijk,ijk->pq", chi_0, chi_0, w_p * v_pen_E)

            S_0E = np.einsum("pijk,qijk,ijk->pq", chi_0, chi_E, w_p)
            T_0E = np.einsum("pijk,qijk,ijk->pq", chi_0, tchi_E, w_p)
            v_0_nuc = -float(act_charges[0]) / np.maximum(g_pair.r_a, 1e-12)
            v_tot_p = v_0_nuc - rep.z_nuc / np.maximum(g_pair.r_b, 1e-12) + v_coul_E
            V_0E = np.einsum("pijk,qijk,ijk->pq", chi_0, chi_E, w_p * v_tot_p)

            S_0_orb = S_0E @ rep.C_occ
            F_0_orb = (T_0E + V_0E) @ rep.C_occ
            K_00_rep = np.zeros((n_0, n_0))
            if include_exchange:
                K_0_orb = np.zeros((n_0, rep.C_occ.shape[1]))
                for b in range(rep.C_occ.shape[1]):
                    if np.linalg.norm(S_0_orb[:, b]) < 5e-3:
                        continue
                    psi_b = np.tensordot(rep.C_occ[:, b], chi_E, axes=(0, 0))
                    rho_all = np.concatenate([chi_0 * psi_b[None, ...], chi_E * psi_b[None, ...]], axis=0)
                    K_all = g_pair.coulomb_matrix(rho_all, lmax=lmax_exch)
                    K_00_rep += w_occ[b] * K_all[:n_0, :n_0]
                    K_0_orb[:, b] = w_occ[b] * (K_all[:n_0, n_0:] @ rep.C_occ[:, b])
                F_0_orb = F_0_orb - K_0_orb

            V_EE_ext = np.einsum("pijk,qijk,ijk->pq", chi_E, chi_E, w_p * v_0_nuc)
            F_orb_tot = F_orb_1c + (rep.C_occ.T @ V_EE_ext @ rep.C_occ)
            for k in range(4):
                U_0 = U_0_list[k]
                V_pen_00 += U_0 @ V_pen_rep @ U_0.T
                K_00_tot += U_0 @ K_00_rep @ U_0.T
                S_0B_blocks.append((U_0 @ S_0_orb) * np.sqrt(w_occ)[None, :])
                F_0B_blocks.append((U_0 @ F_0_orb) * np.sqrt(w_occ)[None, :])
                F_BB_diag_0.append(F_orb_tot * np.sqrt(np.outer(w_occ, w_occ)))

        n_orb_per = surf_rep.C_occ.shape[1]
        F_BB_0 = F_BB_base.copy()
        for i, fb in enumerate(F_BB_diag_0):
            sl_i = slice(i * n_orb_per, (i + 1) * n_orb_per)
            F_BB_0[sl_i, sl_i] = fb

        S_0B_orb = np.hstack(S_0B_blocks)
        F_0B_orb = np.hstack(F_0B_blocks)
        # Construct the exact 1-center Huzinaga shift on Ni1 (ia = 0):
        # First, transform S_00_act, mol_act.h[0,0], and S_0B_orb to an orthonormal basis X_0
        # of Ni1 (so X_0^T S_00_act X_0 = I):
        embed_collinear_in_c4v_slab._ni1_cache[ni1_cache_key] = (
            V_pen_00, K_00_tot, S_0B_orb, F_0B_orb, F_BB_0
        )

    V_pen_00, K_00_tot, S_0B_orb, F_0B_orb, F_BB_0 = embed_collinear_in_c4v_slab._ni1_cache[ni1_cache_key]

    S_00_bare = mol_act.S_bare[np.ix_(idx_0, idx_0)]
    S_00_act = mol_act.S[np.ix_(idx_0, idx_0)]
    P_B0_orb = S_BB_inv @ S_0B_orb.T
    dS_00_slab = S_0B_orb @ P_B0_orb

    S_00_naive = S_00_act - S_0B_orb @ S_0B_orb.T
    lmin_naive = float(np.min(eigh(0.5 * (S_00_naive + S_00_naive.T), S_00_bare, eigvals_only=True)))

    S_00_slab = 0.5 * ((S_00_act - dS_00_slab) + (S_00_act - dS_00_slab).T)
    lmin_exact = float(np.min(eigh(S_00_slab, S_00_bare, eigvals_only=True)))

    # Express the slab embedding of Ni1 in the charge-conserving renormalized metric S_eff = mol_act.S!
    # Why? In the fixed metric S_eff = mol_act.S (where <\phi_i | S_act | \phi_j> = \delta_{ij}),
    # any vector v in Ni1 with fractional overlap d_k = v^T dS_00_slab v onto the frozen slab
    # neighbors experiences the positive-definite Huzinaga / Pauli kinetic repulsion:
    #   V_Pauli_00 = |\varepsilon_{slab}| dS_00_slab + V_pen_00 - K_00_tot,
    # where |\varepsilon_{slab}| is the Huzinaga level-shift energy determined directly from
    # P_B0_orb^T |F_BB_0| P_B0_orb!
    # Because S_eff remains equal to mol_act.S, the 2-center (Ni1, C) and (Ni1, O) blocks of S and h
    # require ZERO basis rescaling and have ZERO metric mismatch!
    F_BB_abs = 0.5 * (F_BB_0 + F_BB_0.T)
    w_fb, v_fb = np.linalg.eigh(F_BB_abs)
    F_BB_pos = (v_fb * np.abs(w_fb)) @ v_fb.T
    V_Pauli_00 = P_B0_orb.T @ F_BB_pos @ P_B0_orb
    dh_00_slab = V_pen_00 - (K_00_tot if include_exchange else 0.0) + V_Pauli_00

    S_eff = mol_act.S.copy()
    h_eff = mol_act.h.copy()
    h_eff[np.ix_(idx_0, idx_0)] += 0.5 * (dh_00_slab + dh_00_slab.T)

    # Note: the 8 slab neighbors (Ni2..Ni9) carry a small net Mulliken charge in their
    # embedded JSON states (+0.072 e on surface Ni, -0.023 e on subsurface Ni), whereas in a
    # neutral macroscopic slab their long-range monopole fields cancel by electroneutrality
    # while their short-range Pauli and penetration fields act on the primary surface site Ni1 (ia = 0).
    # Applying only the short-range penetration/Pauli embedding on Ni1 (ia = 0) preserves
    # translational invariance of the neutral CO molecule at large R_NiC and eliminates
    # artificial unscreened monopole fields along the C--O bond axis.

    S_eff = 0.5 * (S_eff + S_eff.T)
    h_eff = 0.5 * (h_eff + h_eff.T)

    e_pen_nuc = 0.0
    for E in env_atoms:
        w_e = E.occ_weights if E.occ_weights is not None else np.ones(E.C_occ.shape[1])
        D_e = (E.C_occ * w_e[None, :]) @ E.C_occ.T
        R_E = np.asarray(E.center, dtype=float)
        Z_0 = float(act_charges[0])
        R_0 = act_xyz[0]
        d_0E = float(np.linalg.norm(R_0 - R_E))
        v_coul_0 = float(one_center_coulomb_potential(E.basis, 2.0 * D_e, R_0[None, :])[0])
        e_pen_nuc += Z_0 * (E.z_nuc / d_0E - v_coul_0)

    eri_eff = mol_act.eri.copy()

    return (
        EmbeddedAOIntegrals(
            basis=basis_act,
            atom_of=atom_of.copy(),
            S=S_eff,
            h=h_eff,
            eri=eri_eff,
            vnn=float(mol_act.vnn) + e_pen_nuc,
            S_bare=mol_act.S_bare,
            h_bare=mol_act.h_bare,
        ),
        lmin_exact,
        lmin_naive,
    )
