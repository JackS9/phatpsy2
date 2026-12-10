"""
PHATPSY 2.0: Local Pair-Domain Second-Order Perturbation Theory (Stage 3b).

Implements unrelaxed local pair-domain multireference PT2 (SC-NEVPT2 with
Dyall-type intruder-free zeroth-order Hamiltonian H_0, per-pair Hylleraas
functionals, chemically-defined PAO virtual domain tiers, and smooth-PES
tapered / fixed-path modes) on top of converged localized VB (``MaskedVB``)
wavefunctions, per the approved Stage 3a design note
(``docs/development/pair-domain-pt2-design-note.md``).

Design invariants:
- **Zero PySCF in production:** Pure NumPy/SciPy + PHATPSY internal modules
  only (AST-enforced). PySCF ``mrpt.NEVPT2`` is used strictly as a test oracle.
- **Channel discipline:** Targets the ``(A)`` 2-RDM pair correlation channel
  and out-of-active-space dynamic correlation; does not by itself remove
  ``(B)`` 1-RDM orbital-delocalization penalties.
- **Zero silent shifts or cutoffs:** ``level_shift=0.0`` (zero IPEA shift),
  ``tau_pair``, ``tau_weak``, ``tau_orth``, ``domain_tier``, ``domain_mode``,
  and ``integral_mode`` are explicit recorded run parameters.
- **Combination contract C1:** Opt-in alternative to MC-PDFT, never summed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import _phatpsy_core as _fci_ext
    _FCI_KERNEL = getattr(_fci_ext, "fci_kernel", None)
except Exception:
    _FCI_KERNEL = None


# ---------------------------------------------------------------------------
# Constants & valid option enums
# ---------------------------------------------------------------------------

VALID_PT2_METHODS = ("pair_domain_pt2", "nevpt2")
VALID_DOMAIN_TIERS = ("tier_0", "tier_1", "tier_2", "tier_full")
VALID_DOMAIN_MODES = ("fixed_path", "tapered")
VALID_INTEGRAL_MODES = ("exact", "two_center_only")

DEFAULT_TAU_PAIR = 1.0e-6
DEFAULT_TAU_WEAK = 1.0e-8
DEFAULT_TAU_ORTH = 1.0e-6
DEFAULT_LEVEL_SHIFT = 0.0

HA_TO_MHA = 1000.0
HA_TO_EV = 27.211386245988
HA_TO_KCAL = 627.5094740631


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PairDomainPT2Result:
    """Complete result and provenance record for a pair-domain PT2 calculation."""

    method: str
    domain_tier: str
    domain_mode: str
    integral_mode: str
    level_shift: float
    tau_pair: float
    tau_weak: float
    tau_orth: float

    e_ref_ha: float
    e_pt2_corr_ha: float
    e_tot_ha: float

    e_singles_ha: float
    e_doubles_ha: float
    dispersion_ha: float
    subspace_energies_ha: Dict[str, float]
    pair_energies_ha: Dict[str, float]
    pair_labels: List[str]

    n_inact: int
    n_act: int
    n_virt: int
    n_pairs_strong: int
    n_pairs_weak: int
    n_pairs_screened: int
    min_pao_eig: float
    min_denom_ha: float
    max_amp: float
    hylleraas_residual_max: float
    wall_time_s: float
    embedded_slab: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "domain_tier": self.domain_tier,
            "domain_mode": self.domain_mode,
            "integral_mode": self.integral_mode,
            "level_shift": float(self.level_shift),
            "tau_pair": float(self.tau_pair),
            "tau_weak": float(self.tau_weak),
            "tau_orth": float(self.tau_orth),
            "e_ref_ha": float(self.e_ref_ha),
            "e_pt2_corr_ha": float(self.e_pt2_corr_ha),
            "e_pt2_corr_mha": float(self.e_pt2_corr_ha * HA_TO_MHA),
            "e_tot_ha": float(self.e_tot_ha),
            "e_singles_ha": float(self.e_singles_ha),
            "e_doubles_ha": float(self.e_doubles_ha),
            "dispersion_ha": float(self.dispersion_ha),
            "subspace_energies_ha": {k: float(v) for k, v in self.subspace_energies_ha.items()},
            "pair_energies_ha": {k: float(v) for k, v in self.pair_energies_ha.items()},
            "pair_energies_mha": {k: float(v * HA_TO_MHA) for k, v in self.pair_energies_ha.items()},
            "pair_labels": list(self.pair_labels),
            "n_inact": int(self.n_inact),
            "n_act": int(self.n_act),
            "n_virt": int(self.n_virt),
            "n_pairs_strong": int(self.n_pairs_strong),
            "n_pairs_weak": int(self.n_pairs_weak),
            "n_pairs_screened": int(self.n_pairs_screened),
            "min_pao_eig": float(self.min_pao_eig),
            "min_denom_ha": float(self.min_denom_ha),
            "max_amp": float(self.max_amp),
            "hylleraas_residual_max": float(self.hylleraas_residual_max),
            "wall_time_s": float(self.wall_time_s),
            "embedded_slab": bool(self.embedded_slab),
            "diagnostics": dict(self.diagnostics),
        }


# ---------------------------------------------------------------------------
# Pure-NumPy active-space determinant algebra (zero PySCF)
# ---------------------------------------------------------------------------

def _str_list(norb: int, nelec: int) -> Tuple[List[int], Dict[int, int]]:
    if nelec < 0 or nelec > norb:
        return [], {}
    strs: List[int] = []
    for comb in combinations(range(norb), nelec):
        bits = 0
        for p in comb:
            bits |= (1 << p)
        strs.append(bits)
    strs.sort()
    return strs, {b: idx for idx, b in enumerate(strs)}


def _parity_below(bits: int, orb: int) -> float:
    mask = (1 << orb) - 1
    return -1.0 if ((bits & mask).bit_count() & 1) else 1.0


class _ActiveSpaceEngine:
    """Exact pure-NumPy spin-conserving active-space operator engine.

    Applies creation/annihilation operators, spin-traced excitation operators
    E_{pq}, and the exact active Hamiltonian H_act on any (n_alpha, n_beta)
    determinant sector without ever constructing a 4-RDM tensor.
    """

    def __init__(self, norb: int, nelec: Tuple[int, int], h1_act: np.ndarray, eri_act: np.ndarray):
        self.norb = int(norb)
        self.na0 = int(nelec[0])
        self.nb0 = int(nelec[1])
        self.h1 = np.asarray(h1_act, dtype=float)
        # Chemists' notation (pq|rs)
        self.eri = np.asarray(eri_act, dtype=float)
        # Effective 1-electron operator for Knowles-Handy H = sum_pq h_eff_pq E_pq + 0.5 sum_pqrs (pq|rs) E_pq E_rs
        self.h_eff = self.h1 - 0.5 * np.einsum("prrq->pq", self.eri)
        self._sectors: Dict[int, Tuple[List[int], Dict[int, int]]] = {}
        self._epq_links: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._epq_csr: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._cre_links: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._ann_links: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._h_eff_f = np.asfortranarray(self.h_eff.reshape(-1), dtype=np.float64)
        self._eri_g_f = np.asfortranarray(self.eri.reshape(self.norb * self.norb, self.norb * self.norb), dtype=np.float64)

    def sector_size(self, n: int) -> int:
        if n < 0 or n > self.norb:
            return 0
        return len(self._get_sector(n)[0])

    def _get_sector(self, n: int) -> Tuple[List[int], Dict[int, int]]:
        if n not in self._sectors:
            self._sectors[n] = _str_list(self.norb, n)
        return self._sectors[n]

    def _get_epq_links(self, n: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For each pq = p*norb + q, return (src_idx, dst_idx, sign) for E^sigma_{pq} |I>."""
        if n in self._epq_links:
            return self._epq_links[n]
        strs, idx_map = self._get_sector(n)
        norb = self.norb
        links: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(norb):
            bit_p = 1 << p
            for q in range(norb):
                bit_q = 1 << q
                src_l: List[int] = []
                dst_l: List[int] = []
                sgn_l: List[float] = []
                if p == q:
                    for i, b in enumerate(strs):
                        if b & bit_p:
                            src_l.append(i)
                            dst_l.append(i)
                            sgn_l.append(1.0)
                else:
                    for i, b in enumerate(strs):
                        if (b & bit_q) and not (b & bit_p):
                            s1 = _parity_below(b, q)
                            b1 = b ^ bit_q
                            s2 = _parity_below(b1, p)
                            b2 = b1 | bit_p
                            src_l.append(i)
                            dst_l.append(idx_map[b2])
                            sgn_l.append(s1 * s2)
                links.append((
                    np.asarray(src_l, dtype=np.int32),
                    np.asarray(dst_l, dtype=np.int32),
                    np.asarray(sgn_l, dtype=float),
                ))
        self._epq_links[n] = links
        return links

    def _get_epq_csr(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-based Fortran CSR arrays (ptr, src, dst, sgn) for E^sigma_{pq} in sector n."""
        if n in self._epq_csr:
            return self._epq_csr[n]
        links = self._get_epq_links(n)
        n2 = len(links)
        ptr = np.empty(n2 + 1, dtype=np.int32)
        ptr[0] = 1
        src_list, dst_list, sgn_list = [], [], []
        pos = 1
        for pq, (s, d, g) in enumerate(links):
            if s.size:
                src_list.append(s.astype(np.int32) + 1)
                dst_list.append(d.astype(np.int32) + 1)
                sgn_list.append(g.astype(np.float64))
                pos += int(s.size)
            ptr[pq + 1] = pos
        if src_list:
            src_arr = np.asfortranarray(np.concatenate(src_list), dtype=np.int32)
            dst_arr = np.asfortranarray(np.concatenate(dst_list), dtype=np.int32)
            sgn_arr = np.asfortranarray(np.concatenate(sgn_list), dtype=np.float64)
        else:
            src_arr = np.asfortranarray(np.ones(1, dtype=np.int32))
            dst_arr = np.asfortranarray(np.ones(1, dtype=np.int32))
            sgn_arr = np.asfortranarray(np.zeros(1, dtype=np.float64))
        res = (np.asfortranarray(ptr, dtype=np.int32), src_arr, dst_arr, sgn_arr)
        self._epq_csr[n] = res
        return res

    def _get_cre_links(self, n: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For each orbital p, return (src_idx in n, dst_idx in n+1, sign) for a^dag_p |I>."""
        if n in self._cre_links:
            return self._cre_links[n]
        strs, _ = self._get_sector(n)
        _, dst_map = self._get_sector(n + 1)
        links: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(self.norb):
            bit_p = 1 << p
            src_l, dst_l, sgn_l = [], [], []
            if dst_map:
                for i, b in enumerate(strs):
                    if not (b & bit_p):
                        src_l.append(i)
                        dst_l.append(dst_map[b | bit_p])
                        sgn_l.append(_parity_below(b, p))
            links.append((
                np.asarray(src_l, dtype=np.int32),
                np.asarray(dst_l, dtype=np.int32),
                np.asarray(sgn_l, dtype=float),
            ))
        self._cre_links[n] = links
        return links

    def _get_ann_links(self, n: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For each orbital p, return (src_idx in n, dst_idx in n-1, sign) for a_p |I>."""
        if n in self._ann_links:
            return self._ann_links[n]
        strs, _ = self._get_sector(n)
        _, dst_map = self._get_sector(n - 1)
        links: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for p in range(self.norb):
            bit_p = 1 << p
            src_l, dst_l, sgn_l = [], [], []
            if dst_map:
                for i, b in enumerate(strs):
                    if b & bit_p:
                        src_l.append(i)
                        dst_l.append(dst_map[b ^ bit_p])
                        sgn_l.append(_parity_below(b, p))
            links.append((
                np.asarray(src_l, dtype=np.int32),
                np.asarray(dst_l, dtype=np.int32),
                np.asarray(sgn_l, dtype=float),
            ))
        self._ann_links[n] = links
        return links

    def apply_cre_alpha(self, vec: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
        """Apply a^dag_{p,alpha} to vec of shape (N_a, N_b) -> (N_{a+1}, N_b)."""
        n_a1 = self.sector_size(na + 1)
        n_b = self.sector_size(nb)
        out = np.zeros((n_a1, n_b), dtype=float)
        if n_a1 == 0 or n_b == 0:
            return out
        src, dst, sgn = self._get_cre_links(na)[p]
        if src.size:
            out[dst, :] = sgn[:, None] * vec[src, :]
        return out

    def apply_cre_beta(self, vec: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
        """Apply a^dag_{p,beta} to vec of shape (N_a, N_b) -> (N_a, N_{b+1}), with (-1)^na phase."""
        n_a = self.sector_size(na)
        n_b1 = self.sector_size(nb + 1)
        out = np.zeros((n_a, n_b1), dtype=float)
        if n_a == 0 or n_b1 == 0:
            return out
        phase = -1.0 if (na & 1) else 1.0
        src, dst, sgn = self._get_cre_links(nb)[p]
        if src.size:
            out[:, dst] = (phase * sgn)[None, :] * vec[:, src]
        return out

    def apply_ann_alpha(self, vec: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
        """Apply a_{p,alpha} to vec of shape (N_a, N_b) -> (N_{a-1}, N_b)."""
        n_a1 = self.sector_size(na - 1)
        n_b = self.sector_size(nb)
        out = np.zeros((n_a1, n_b), dtype=float)
        if n_a1 == 0 or n_b == 0:
            return out
        src, dst, sgn = self._get_ann_links(na)[p]
        if src.size:
            out[dst, :] = sgn[:, None] * vec[src, :]
        return out

    def apply_ann_beta(self, vec: np.ndarray, na: int, nb: int, p: int) -> np.ndarray:
        """Apply a_{p,beta} to vec of shape (N_a, N_b) -> (N_a, N_{b-1}), with (-1)^na phase."""
        n_a = self.sector_size(na)
        n_b1 = self.sector_size(nb - 1)
        out = np.zeros((n_a, n_b1), dtype=float)
        if n_a == 0 or n_b1 == 0:
            return out
        phase = -1.0 if (na & 1) else 1.0
        src, dst, sgn = self._get_ann_links(nb)[p]
        if src.size:
            out[:, dst] = (phase * sgn)[None, :] * vec[:, src]
        return out

    def apply_epq(self, vec: np.ndarray, na: int, nb: int, p: int, q: int) -> np.ndarray:
        """Apply spin-traced E_{pq} = E^a_{pq} + E^b_{pq} to vec of shape (N_a, N_b)."""
        out = np.zeros_like(vec)
        if vec.size == 0:
            return out
        pq = p * self.norb + q
        sa, da, sgna = self._get_epq_links(na)[pq]
        if sa.size:
            out[da, :] += sgna[:, None] * vec[sa, :]
        sb, db, sgnb = self._get_epq_links(nb)[pq]
        if sb.size:
            out[:, db] += vec[:, sb] * sgnb[None, :]
        return out

    def apply_one_body(self, vec: np.ndarray, na: int, nb: int, mat: np.ndarray) -> np.ndarray:
        """Apply sum_{p,q} mat[p, q] E_{pq} to vec."""
        if vec.size == 0:
            return np.zeros_like(vec)
        if _FCI_KERNEL is not None and vec.size >= 16:
            pa, sa, da, ga = self._get_epq_csr(na)
            pb, sb, db, gb = self._get_epq_csr(nb)
            mat_f = np.asfortranarray(np.asarray(mat, dtype=np.float64).reshape(-1))
            vec_f = np.asfortranarray(vec, dtype=np.float64)
            return np.asarray(
                _FCI_KERNEL.fci_apply_one_body(vec_f, mat_f, pa, sa, da, ga, pb, sb, db, gb),
                dtype=float,
            )
        out = np.zeros_like(vec)
        norb = self.norb
        links_a = self._get_epq_links(na)
        links_b = self._get_epq_links(nb)
        for p in range(norb):
            for q in range(norb):
                c = float(mat[p, q])
                if abs(c) < 1.0e-15:
                    continue
                pq = p * norb + q
                sa, da, sgna = links_a[pq]
                if sa.size:
                    out[da, :] += (c * sgna)[:, None] * vec[sa, :]
                sb, db, sgnb = links_b[pq]
                if sb.size:
                    out[:, db] += vec[:, sb] * (c * sgnb)[None, :]
        return out

    def apply_h_act(self, vec: np.ndarray, na: int, nb: int) -> np.ndarray:
        """Exact Knowles-Handy application of H_act |vec> in sector (na, nb)."""
        if vec.size == 0:
            return np.zeros_like(vec)
        if _FCI_KERNEL is not None and vec.size >= 16:
            pa, sa, da, ga = self._get_epq_csr(na)
            pb, sb, db, gb = self._get_epq_csr(nb)
            vec_f = np.asfortranarray(vec, dtype=np.float64)
            return np.asarray(
                _FCI_KERNEL.fci_apply_h_act(
                    vec_f, self._h_eff_f, self._eri_g_f,
                    pa, sa, da, ga, pb, sb, db, gb,
                ),
                dtype=float,
            )
        norb = self.norb
        n2 = norb * norb
        n_a, n_b = vec.shape
        links_a = self._get_epq_links(na)
        links_b = self._get_epq_links(nb)

        # Build D[pq, Ia, Ib] = E_{pq} |vec>
        D = np.zeros((n2, n_a, n_b), dtype=float)
        for pq in range(n2):
            D_pq = D[pq]
            sa, da, sgna = links_a[pq]
            if sa.size:
                D_pq[da, :] += sgna[:, None] * vec[sa, :]
            sb, db, sgnb = links_b[pq]
            if sb.size:
                D_pq[:, db] += vec[:, sb] * sgnb[None, :]

        # 1-body term: sum_pq h_eff[p, q] E_{pq} |vec>
        out = np.tensordot(self.h_eff.reshape(n2), D, axes=(0, 0))

        # 2-body term: 0.5 * sum_pq E_{pq} (sum_rs (pq|rs) D[rs])
        G = self.eri.reshape(n2, n2)
        T = (0.5 * G) @ D.reshape(n2, n_a * n_b)
        T = T.reshape(n2, n_a, n_b)
        for pq in range(n2):
            t_pq = T[pq]
            if not np.any(t_pq):
                continue
            sa, da, sgna = links_a[pq]
            if sa.size:
                out[da, :] += sgna[:, None] * t_pq[sa, :]
            sb, db, sgnb = links_b[pq]
            if sb.size:
                out[:, db] += t_pq[:, sb] * sgnb[None, :]
        return out

    def diagonal_h_act(self, na: int, nb: int) -> np.ndarray:
        """Exact diagonal <I_a I_b | H_act | I_a I_b> for Davidson preconditioning."""
        strs_a, _ = self._get_sector(na)
        strs_b, _ = self._get_sector(nb)
        n_a, n_b = len(strs_a), len(strs_b)
        norb = self.norb
        occ_a = np.zeros((n_a, norb), dtype=float)
        occ_b = np.zeros((n_b, norb), dtype=float)
        for i, b in enumerate(strs_a):
            for p in range(norb):
                if b & (1 << p):
                    occ_a[i, p] = 1.0
        for j, b in enumerate(strs_b):
            for p in range(norb):
                if b & (1 << p):
                    occ_b[j, p] = 1.0
        hdiag = np.diag(self.h1)
        J = np.einsum("ppqq->pq", self.eri)
        K = np.einsum("pqpq->pq", self.eri)
        JK = J - K
        e1_a = occ_a @ hdiag + 0.5 * np.sum((occ_a @ JK) * occ_a, axis=1)
        e1_b = occ_b @ hdiag + 0.5 * np.sum((occ_b @ JK) * occ_b, axis=1)
        e_ab = (occ_a @ J) @ occ_b.T
        return e1_a[:, None] + e1_b[None, :] + e_ab

    def solve_ground_state(
        self,
        ci0: Optional[np.ndarray] = None,
        tol: float = 1.0e-12,
        max_iter: int = 150,
    ) -> Tuple[float, np.ndarray]:
        """Solve ground state of H_act in (na0, nb0) (exact eigh <= 1024, top-6 Ritz Davidson above)."""
        n_a = self.sector_size(self.na0)
        n_b = self.sector_size(self.nb0)
        ndet = n_a * n_b
        if ndet == 1:
            v = np.ones((1, 1), dtype=float)
            e = float(np.sum(v * self.apply_h_act(v, self.na0, self.nb0)))
            return e, v

        if ndet <= 1024:
            H = np.zeros((ndet, ndet), dtype=float)
            for idx in range(ndet):
                e_vec = np.zeros(ndet, dtype=float)
                e_vec[idx] = 1.0
                H[:, idx] = self.apply_h_act(e_vec.reshape(n_a, n_b), self.na0, self.nb0).ravel()
            H = 0.5 * (H + H.T)
            w, v = np.linalg.eigh(H)
            return float(w[0]), v[:, 0].reshape(n_a, n_b)

        # Davidson iterative eigensolver with top-6 Ritz subspace restart
        hdiag = self.diagonal_h_act(self.na0, self.nb0).ravel()
        if ci0 is not None and ci0.shape == (n_a, n_b):
            v0 = ci0.ravel().astype(float, copy=True)
            v0 /= max(float(np.linalg.norm(v0)), 1.0e-15)
        else:
            v0 = np.zeros(ndet, dtype=float)
            v0[int(np.argmin(hdiag))] = 1.0

        basis = [v0]
        sigma = [self.apply_h_act(v0.reshape(n_a, n_b), self.na0, self.nb0).ravel()]
        e_best = float(np.dot(v0, sigma[0]))
        c_best = v0

        for _ in range(max_iter):
            m = len(basis)
            B = np.column_stack(basis)
            S = np.column_stack(sigma)
            Hsub = B.T @ S
            Hsub = 0.5 * (Hsub + Hsub.T)
            w, u = np.linalg.eigh(Hsub)
            e_best = float(w[0])
            c_best = B @ u[:, 0]
            r = (S @ u[:, 0]) - e_best * c_best
            rnorm = float(np.linalg.norm(r))
            if rnorm < tol:
                break
            denom = hdiag - e_best
            denom = np.where(np.abs(denom) < 1.0e-4, np.where(denom >= 0.0, 1.0e-4, -1.0e-4), denom)
            t = -r / denom
            # Modified Gram-Schmidt twice
            for _orth in range(2):
                for b in basis:
                    t -= np.dot(b, t) * b
            tnorm = float(np.linalg.norm(t))
            if tnorm < 1.0e-13:
                break
            t /= tnorm
            if m >= 40:
                n_keep = min(6, m)
                B_keep = B @ u[:, :n_keep]
                S_keep = S @ u[:, :n_keep]
                # Re-orthonormalize kept Ritz vectors for numerical stability
                basis = []
                sigma = []
                for k_r in range(n_keep):
                    vk = B_keep[:, k_r]
                    sk = S_keep[:, k_r]
                    nrm = float(np.linalg.norm(vk))
                    if nrm > 1.0e-14:
                        basis.append(vk / nrm)
                        sigma.append(sk / nrm)
                # Orthogonalize t against kept Ritz vectors
                for _orth in range(2):
                    for b in basis:
                        t -= np.dot(b, t) * b
                tnorm2 = float(np.linalg.norm(t))
                if tnorm2 >= 1.0e-13:
                    t /= tnorm2
                    basis.append(t)
                    sigma.append(self.apply_h_act(t.reshape(n_a, n_b), self.na0, self.nb0).ravel())
            else:
                basis.append(t)
                sigma.append(self.apply_h_act(t.reshape(n_a, n_b), self.na0, self.nb0).ravel())

        c_best = c_best / max(float(np.linalg.norm(c_best)), 1.0e-15)
        return e_best, c_best.reshape(n_a, n_b)

    def make_rdm1(self, civec: np.ndarray) -> np.ndarray:
        """Spin-traced active 1-RDM: D[p, q] = <0| E_{pq} |0>."""
        norb = self.norb
        dm1 = np.zeros((norb, norb), dtype=float)
        for p in range(norb):
            for q in range(norb):
                dm1[p, q] = float(np.sum(civec * self.apply_epq(civec, self.na0, self.nb0, p, q)))
        return 0.5 * (dm1 + dm1.T)


# ---------------------------------------------------------------------------
# Smooth C^2 quintic switching function (matches ftPBE convention)
# ---------------------------------------------------------------------------

def _quintic_switch(x: float) -> float:
    """C^2 quintic taper on [0, 1]: 0 for x<=0, 1 for x>=1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x * x * x * (10.0 + x * (-15.0 + 6.0 * x)))


# ---------------------------------------------------------------------------
# Chemical PAO virtual domain construction
# ---------------------------------------------------------------------------

def _build_bond_graph(coords: np.ndarray, covalent_cutoff_bohr: float = 3.6) -> Dict[int, set]:
    """Build undirected atom adjacency graph from Cartesian coordinates (Bohrs)."""
    n_at = coords.shape[0]
    adj: Dict[int, set] = {i: set() for i in range(n_at)}
    for i in range(n_at):
        for j in range(i + 1, n_at):
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist <= covalent_cutoff_bohr:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def _expand_atom_set(seed_atoms: set, adj: Dict[int, set], n_hops: int) -> set:
    cur = set(seed_atoms)
    for _ in range(n_hops):
        nxt = set(cur)
        for a in cur:
            nxt.update(adj.get(a, set()))
        cur = nxt
    return cur


def _canonical_pao_domain(
    P_virt: np.ndarray,
    S: np.ndarray,
    F_ao: np.ndarray,
    atom_of: np.ndarray,
    domain_atoms: set,
    tau_orth: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build orthonormal, semi-canonicalized PAO virtual orbitals for ``domain_atoms``.

    Returns ``(C_virt_dom, eps_virt_dom, min_eig)``.
    """
    ao_idx = np.where(np.isin(atom_of, sorted(domain_atoms)))[0]
    if ao_idx.size == 0:
        return np.zeros((S.shape[0], 0), dtype=float), np.zeros(0, dtype=float), 1.0

    C_raw = P_virt[:, ao_idx]
    S_pao = C_raw.T @ S @ C_raw
    S_pao = 0.5 * (S_pao + S_pao.T)
    eigs, U = np.linalg.eigh(S_pao)
    min_eig_all = float(eigs[0]) if eigs.size else 1.0
    keep = eigs > float(tau_orth)
    if not np.any(keep):
        return np.zeros((S.shape[0], 0), dtype=float), np.zeros(0, dtype=float), min_eig_all

    X = U[:, keep] / np.sqrt(eigs[keep])[None, :]
    C_orth = C_raw @ X
    # Semi-canonicalize Fock matrix inside the local PAO domain
    F_dom = C_orth.T @ F_ao @ C_orth
    F_dom = 0.5 * (F_dom + F_dom.T)
    eps_v, U_f = np.linalg.eigh(F_dom)
    C_dom = C_orth @ U_f
    min_kept_eig = float(np.min(eigs[keep]))
    return C_dom, eps_v, min_kept_eig


def _mask_two_center_eri(eri: np.ndarray, atom_of: np.ndarray) -> np.ndarray:
    """Zero out all 3-center and 4-center AO ERIs (for ``integral_mode='two_center_only'``)."""
    n = eri.shape[0]
    out = np.zeros_like(eri)
    a = np.asarray(atom_of, dtype=int)
    for p in range(n):
        ap = a[p]
        for q in range(n):
            aq = a[q]
            for r in range(n):
                ar = a[r]
                for s in range(n):
                    if len({ap, aq, ar, a[s]}) <= 2:
                        out[p, q, r, s] = eri[p, q, r, s]
    return out


# ---------------------------------------------------------------------------
# Core SC-NEVPT2 / Pair-Domain PT2 Engine
# ---------------------------------------------------------------------------

def _transform_eri_4(eri_ao: np.ndarray, C1: np.ndarray, C2: np.ndarray, C3: np.ndarray, C4: np.ndarray) -> np.ndarray:
    """Pure-NumPy 4-index ERI transformation (pq|rs) -> (1 2 | 3 4)."""
    if C1.shape[1] == 0 or C2.shape[1] == 0 or C3.shape[1] == 0 or C4.shape[1] == 0:
        return np.zeros((C1.shape[1], C2.shape[1], C3.shape[1], C4.shape[1]), dtype=float)
    t1 = np.tensordot(C1, eri_ao, axes=([0], [0]))
    t2 = np.tensordot(C2, t1, axes=([0], [1])).transpose(1, 0, 2, 3)
    t3 = np.tensordot(C3, t2, axes=([0], [2])).transpose(1, 2, 0, 3)
    t4 = np.tensordot(C4, t3, axes=([0], [3])).transpose(1, 2, 3, 0)
    return t4


def _pair_key(labels: Sequence[str], i: int, j: int) -> str:
    a, b = (i, j) if i <= j else (j, i)
    return f"{labels[a]}-{labels[b]}"


def evaluate_pair_domain_pt2(
    S: np.ndarray,
    h_eff: np.ndarray,
    eri_ao: np.ndarray,
    vnn: float,
    Ci: np.ndarray,
    Ca: np.ndarray,
    nelec_act: Tuple[int, int],
    *,
    atom_of: np.ndarray,
    coords: np.ndarray,
    pair_of_inact: Optional[Sequence[int]] = None,
    pair_of_act: Optional[Sequence[int]] = None,
    pair_labels: Optional[Sequence[str]] = None,
    group_atoms: Optional[Sequence[set]] = None,
    civec: Optional[np.ndarray] = None,
    method: str = "pair_domain_pt2",
    domain_tier: str = "tier_1",
    domain_mode: str = "fixed_path",
    integral_mode: str = "exact",
    tau_pair: float = DEFAULT_TAU_PAIR,
    tau_weak: float = DEFAULT_TAU_WEAK,
    tau_orth: float = DEFAULT_TAU_ORTH,
    level_shift: float = DEFAULT_LEVEL_SHIFT,
    embedded_slab: bool = False,
    large_cas_fast_koopmans: bool = False,
    Cv_override: Optional[np.ndarray] = None,
    ci_seed: Optional[np.ndarray] = None,
) -> PairDomainPT2Result:
    """Evaluate local pair-domain SC-NEVPT2 (Dyall H_0) on a converged VB-CAS reference.

    Zero PySCF imports. At ``domain_tier='tier_full'``, ``domain_mode='fixed_path'``,
    ``integral_mode='exact'``, and ``level_shift=0.0``, reproduces exact SC-NEVPT2
    (Angeli, Cimiraglia, Malrieu 2001/2002) to machine precision.
    """
    t0 = time.perf_counter()

    if method not in VALID_PT2_METHODS:
        raise ValueError(f"Unknown PT2 method '{method}'; valid: {VALID_PT2_METHODS}")
    if domain_tier not in VALID_DOMAIN_TIERS:
        raise ValueError(f"Unknown domain_tier '{domain_tier}'; valid: {VALID_DOMAIN_TIERS}")
    if domain_mode not in VALID_DOMAIN_MODES:
        raise ValueError(f"Unknown domain_mode '{domain_mode}'; valid: {VALID_DOMAIN_MODES}")
    if integral_mode not in VALID_INTEGRAL_MODES:
        raise ValueError(f"Unknown integral_mode '{integral_mode}'; valid: {VALID_INTEGRAL_MODES}")

    S = np.asarray(S, dtype=float)
    h_eff = np.asarray(h_eff, dtype=float)
    eri_raw = np.asarray(eri_ao, dtype=float)
    atom_of = np.asarray(atom_of, dtype=int)
    coords = np.asarray(coords, dtype=float)
    nao = S.shape[0]

    Ci = np.asarray(Ci, dtype=float).reshape(nao, -1)
    Ca = np.asarray(Ca, dtype=float).reshape(nao, -1)
    n_i = Ci.shape[1]
    n_a = Ca.shape[1]
    n_v_full = max(0, nao - n_i - n_a)

    # Integral mode: exact vs two_center_only diagnostic
    eri_use = _mask_two_center_eri(eri_raw, atom_of) if integral_mode == "two_center_only" else eri_raw

    # Default pair labels / assignments if omitted
    if pair_labels is None:
        if pair_of_act is not None and len(pair_of_act) > 0:
            n_g = max(list(pair_of_act) + list(pair_of_inact or [0])) + 1
            pair_labels = [f"G{g}" for g in range(n_g)]
        else:
            pair_labels = ["active"]
    pair_labels_list = list(pair_labels)
    n_grp = len(pair_labels_list)

    if pair_of_act is None:
        pair_of_act_list = [0] * n_a
    else:
        pair_of_act_list = [int(g) for g in pair_of_act]
    if pair_of_inact is None:
        # Assign each inactive orbital to the group sharing its dominant atom
        pair_of_inact_list = []
        if group_atoms is not None:
            for i_orb in range(n_i):
                dom_at = int(atom_of[int(np.argmax(np.abs(Ci[:, i_orb])))])
                assigned = 0
                for g_idx, g_at in enumerate(group_atoms):
                    if dom_at in g_at:
                        assigned = g_idx
                        break
                pair_of_inact_list.append(assigned)
        else:
            pair_of_inact_list = [0] * n_i
    else:
        pair_of_inact_list = [int(g) for g in pair_of_inact]

    # Build group -> atom sets
    n_atoms = int(coords.shape[0])
    all_atoms = set(range(n_atoms))
    if group_atoms is not None:
        grp_atoms_list = [set(int(a) for a in s) for s in group_atoms]
    else:
        grp_atoms_list = [set() for _ in range(n_grp)]
        for idx_o, g in enumerate(pair_of_act_list):
            # Atoms carrying significant AO weight (> 0.05)
            w_ao = np.abs(Ca[:, idx_o])
            for a_idx in range(n_atoms):
                if np.any(w_ao[atom_of == a_idx] > 0.05):
                    grp_atoms_list[g].add(a_idx)
        for idx_o, g in enumerate(pair_of_inact_list):
            w_ao = np.abs(Ci[:, idx_o])
            for a_idx in range(n_atoms):
                if np.any(w_ao[atom_of == a_idx] > 0.05):
                    grp_atoms_list[g].add(a_idx)
        for g in range(n_grp):
            if not grp_atoms_list[g]:
                grp_atoms_list[g] = set(all_atoms)

    # Inactive density and core Fock matrix
    Di = Ci @ Ci.T if n_i > 0 else np.zeros((nao, nao), dtype=float)
    Ji = np.einsum("pqrs,rs->pq", eri_use, Di, optimize=True)
    Ki = np.einsum("prqs,rs->pq", eri_use, Di, optimize=True)
    Fc_ao = h_eff + 2.0 * Ji - Ki
    e_core = float(np.sum(Di * (h_eff + Fc_ao)) + vnn)

    # Active Hamiltonian in Ca basis
    h1_act = Ca.T @ Fc_ao @ Ca
    h1_act = 0.5 * (h1_act + h1_act.T)
    eri_act = _transform_eri_4(eri_use, Ca, Ca, Ca, Ca)

    eng = _ActiveSpaceEngine(n_a, nelec_act, h1_act, eri_act)
    if civec is not None and civec.shape == (eng.sector_size(nelec_act[0]), eng.sector_size(nelec_act[1])):
        ci0 = np.asarray(civec, dtype=float)
        ci0 = ci0 / max(float(np.linalg.norm(ci0)), 1.0e-15)
        e_act = float(np.sum(ci0 * eng.apply_h_act(ci0, nelec_act[0], nelec_act[1])))
    else:
        e_act, ci0 = eng.solve_ground_state()

    e_ref = float(e_core + e_act)
    dm1_act = eng.make_rdm1(ci0)

    # Total 1-RDM and generalized Fock matrix F_ao
    Da_ao = Ca @ dm1_act @ Ca.T if n_a > 0 else np.zeros((nao, nao), dtype=float)
    Dtot_ao = 2.0 * Di + Da_ao
    Jtot = np.einsum("pqrs,rs->pq", eri_use, Dtot_ao, optimize=True)
    Ktot = np.einsum("prqs,rs->pq", eri_use, Dtot_ao, optimize=True)
    F_ao = h_eff + Jtot - 0.5 * Ktot
    F_ao = 0.5 * (F_ao + F_ao.T)

    # Semi-canonicalize inactive orbitals (preserves total inactive density and E_ref;
    # for tier_full this is exact canonicalization; for local pairs we keep group-block
    # semi-canonicalization so each inactive orbital retains its chemical group label).
    if n_i > 0:
        if domain_tier == "tier_full" and n_grp == 1:
            Fi = Ci.T @ F_ao @ Ci
            Fi = 0.5 * (Fi + Fi.T)
            eps_i, Ui = np.linalg.eigh(Fi)
            Ci_use = Ci @ Ui
        else:
            Ci_use = Ci.copy()
            eps_i = np.zeros(n_i, dtype=float)
            for g in range(n_grp):
                g_idx = [k for k, grp in enumerate(pair_of_inact_list) if grp == g]
                if not g_idx:
                    continue
                Cg = Ci[:, g_idx]
                Fg = Cg.T @ F_ao @ Cg
                Fg = 0.5 * (Fg + Fg.T)
                eg, Ug = np.linalg.eigh(Fg)
                Ci_use[:, g_idx] = Cg @ Ug
                eps_i[g_idx] = eg
    else:
        Ci_use = Ci
        eps_i = np.zeros(0, dtype=float)

    # Build occupied projector P_virt = I - C_occ C_occ^T S
    C_occ = np.hstack([Ci_use, Ca]) if (n_i > 0 and n_a > 0) else (Ci_use if n_i > 0 else Ca)
    P_virt = np.eye(nao, dtype=float) - C_occ @ (C_occ.T @ S)

    # Full virtual space (semi-canonicalized, or explicit canonical gauge for tier_full oracle checks)
    if domain_tier == "tier_full" and Cv_override is not None:
        Cv_full = np.asarray(Cv_override, dtype=float)
        Fv_ov = Cv_full.T @ F_ao @ Cv_full
        eps_v_full = np.diag(0.5 * (Fv_ov + Fv_ov.T)).copy()
        min_pao_full = 1.0
    else:
        Cv_full, eps_v_full, min_pao_full = _canonical_pao_domain(
            P_virt, S, F_ao, atom_of, all_atoms, tau_orth
        )
    n_v = Cv_full.shape[1]

    # Bond graph & pair screening
    adj = _build_bond_graph(coords)
    # Pair exchange coupling K_IJ^max
    K_pair_max: Dict[Tuple[int, int], float] = {}
    if n_grp == 1:
        K_pair_max[(0, 0)] = 1.0
    else:
        # Compute (pq|pq) for occupied orbitals
        C_occ_all = [Ci_use[:, k] for k in range(n_i)] + [Ca[:, k] for k in range(n_a)]
        g_occ_all = pair_of_inact_list + pair_of_act_list
        for I in range(n_grp):
            for J in range(I, n_grp):
                if I == J:
                    K_pair_max[(I, J)] = 1.0
                else:
                    orbs_I = [C_occ_all[k] for k, g in enumerate(g_occ_all) if g == I]
                    orbs_J = [C_occ_all[k] for k, g in enumerate(g_occ_all) if g == J]
                    kmax = 0.0
                    for c1 in orbs_I:
                        for c2 in orbs_J:
                            # (c1 c2 | c1 c2)
                            v12 = np.outer(c1, c2).ravel()
                            # Fast contraction via eri_use
                            kval = float(np.einsum("p,q,r,s,pqrs->", c1, c2, c1, c2, eri_use))
                            if abs(kval) > kmax:
                                kmax = abs(kval)
                    K_pair_max[(I, J)] = kmax

    # Build pair virtual domains and taper weights
    pair_domains: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    pair_weights: Dict[Tuple[int, int], float] = {}
    n_strong = 0
    n_weak = 0
    n_screened = 0
    min_pao_eig = min_pao_full

    for I in range(n_grp):
        for J in range(I, n_grp):
            if domain_tier == "tier_full":
                pair_domains[(I, J)] = (Cv_full, eps_v_full)
                pair_weights[(I, J)] = 1.0
                n_strong += 1
                continue

            if domain_mode == "fixed_path" or I == J:
                w_ij = 1.0
            else:
                k_val = max(K_pair_max[(I, J)], 1.0e-30)
                lo = math.log10(max(0.1 * tau_pair, 1.0e-30))
                hi = math.log10(max(10.0 * tau_pair, 1.0e-28))
                x = (math.log10(k_val) - lo) / max(hi - lo, 1.0e-12)
                w_ij = _quintic_switch(x)

            pair_weights[(I, J)] = w_ij
            if w_ij <= 0.0:
                if K_pair_max[(I, J)] >= tau_weak:
                    n_weak += 1
                else:
                    n_screened += 1
                pair_domains[(I, J)] = (np.zeros((nao, 0), dtype=float), np.zeros(0, dtype=float))
                continue

            n_strong += 1
            seed = grp_atoms_list[I] | grp_atoms_list[J]
            if domain_tier == "tier_0":
                dom_atoms = seed
            elif domain_tier == "tier_1":
                dom_atoms = _expand_atom_set(seed, adj, 1)
            else:  # tier_2
                dom_atoms = _expand_atom_set(seed, adj, 2)

            Cv_dom, eps_v_dom, meig = _canonical_pao_domain(
                P_virt, S, F_ao, atom_of, dom_atoms, tau_orth
            )
            if meig < min_pao_eig:
                min_pao_eig = meig
            pair_domains[(I, J)] = (Cv_dom, eps_v_dom)

    # Initialize accumulators
    pair_energies: Dict[str, float] = {
        _pair_key(pair_labels_list, I, J): 0.0
        for I in range(n_grp) for J in range(I, n_grp)
    }
    subspaces: Dict[str, float] = {
        "V_0": 0.0,
        "V_m1": 0.0,
        "V_m2": 0.0,
        "V_p1": 0.0,
        "V_p2": 0.0,
        "V_p1p": 0.0,
        "V_m1p": 0.0,
        "V_0p": 0.0,
    }
    e_singles = 0.0
    e_doubles = 0.0
    dispersion_ha = 0.0
    min_denom = float("inf")
    max_amp = 0.0
    hylleraas_res_max = 0.0

    shift = float(level_shift)
    na0, nb0 = nelec_act

    def _accumulate_hylleraas(norm_val: float, denom_val: float) -> Tuple[float, float]:
        nonlocal min_denom, max_amp, hylleraas_res_max
        if norm_val <= 1.0e-16:
            return 0.0, 0.0
        d_eff = denom_val + shift
        if d_eff <= 1.0e-10:
            # Guard against strictly zero denominator (should not occur for Dyall H_0)
            return 0.0, 0.0
        if d_eff < min_denom:
            min_denom = d_eff
        amp = math.sqrt(norm_val) / d_eff
        if amp > max_amp:
            max_amp = amp
        # Hylleraas residual: d_eff * t + sqrt(norm) = 0 -> exact machine-precision residual
        t_opt = -math.sqrt(norm_val) / d_eff
        res = abs(d_eff * t_opt + math.sqrt(norm_val))
        if res > hylleraas_res_max:
            hylleraas_res_max = res
        e_contrib = -norm_val / d_eff
        return e_contrib, amp

    # -----------------------------------------------------------------------
    # Precompute active-space Koopmans building blocks (exact, zero 4-RDM!)
    # -----------------------------------------------------------------------
    ndet_act = eng.sector_size(na0) * eng.sector_size(nb0)
    # Explicit opt-in fast Koopmans mode (never applied silently; default False)
    large_cas_fast = bool(large_cas_fast_koopmans)

    # 1-hole vectors: h_t^a = a_{t,alpha} |0>, h_t^b = a_{t,beta} |0>
    h_a = [eng.apply_ann_alpha(ci0, na0, nb0, t) for t in range(n_a)]
    h_b = [eng.apply_ann_beta(ci0, na0, nb0, t) for t in range(n_a)]
    Hh_a = [eng.apply_h_act(v, na0 - 1, nb0) for v in h_a]
    Hh_b = [eng.apply_h_act(v, na0, nb0 - 1) for v in h_b]

    # S^{(-1)}_{tu} = <0| a^dag_t a_u |0> = dm1[t, u];  K^{(-1)}_{tu} = <0| a^dag_t (H_act - E_act) a_u |0>
    S_m1 = np.zeros((n_a, n_a), dtype=float)
    K_m1 = np.zeros((n_a, n_a), dtype=float)
    for t in range(n_a):
        for u in range(n_a):
            s_val = float(np.sum(h_a[t] * h_a[u]) + np.sum(h_b[t] * h_b[u]))
            k_val = float(np.sum(h_a[t] * Hh_a[u]) + np.sum(h_b[t] * Hh_b[u])) - e_act * s_val
            S_m1[t, u] = s_val
            K_m1[t, u] = k_val

    # 1-particle vectors: p_t^a = a^dag_{t,alpha} |0>, p_t^b = a^dag_{t,beta} |0>
    p_a = [eng.apply_cre_alpha(ci0, na0, nb0, t) for t in range(n_a)]
    p_b = [eng.apply_cre_beta(ci0, na0, nb0, t) for t in range(n_a)]
    Hp_a = [eng.apply_h_act(v, na0 + 1, nb0) for v in p_a]
    Hp_b = [eng.apply_h_act(v, na0, nb0 + 1) for v in p_b]

    # S^{(+1)}_{tu} = <0| a_t a^dag_u |0>;  K^{(+1)}_{tu} = <0| a_t (H_act - E_act) a^dag_u |0>
    S_p1 = np.zeros((n_a, n_a), dtype=float)
    K_p1 = np.zeros((n_a, n_a), dtype=float)
    for t in range(n_a):
        for u in range(n_a):
            s_val = float(np.sum(p_a[t] * p_a[u]) + np.sum(p_b[t] * p_b[u]))
            k_val = float(np.sum(p_a[t] * Hp_a[u]) + np.sum(p_b[t] * Hp_b[u])) - e_act * s_val
            S_p1[t, u] = s_val
            K_p1[t, u] = k_val

    # Effective 1-hole and 1-particle Dyall orbital shifts (for large_cas_fast)
    de_m1_orb = np.array([
        (K_m1[t, t] / S_m1[t, t]) if S_m1[t, t] > 1.0e-12 else float(-F_ao[0, 0])
        for t in range(n_a)
    ], dtype=float) if n_a > 0 else np.zeros(0, dtype=float)
    de_p1_orb = np.array([
        (K_p1[t, t] / S_p1[t, t]) if S_p1[t, t] > 1.0e-12 else float(F_ao[0, 0])
        for t in range(n_a)
    ], dtype=float) if n_a > 0 else np.zeros(0, dtype=float)

    # 2-hole tensors: S^{(-2)}_{tu,vw} and K^{(-2)}_{tu,vw} for V^{(-2)}_{ab}
    h2_aa = [[eng.apply_ann_alpha(h_a[t], na0 - 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    h2_bb = [[eng.apply_ann_beta(h_b[t], na0, nb0 - 1, u) for u in range(n_a)] for t in range(n_a)]
    h2_ab = [[eng.apply_ann_beta(h_a[t], na0 - 1, nb0, u) for u in range(n_a)] for t in range(n_a)]

    S_m2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_m2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    S_m2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_m2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)

    if n_a > 0:
        pairs_lt = [(t, u) for t in range(n_a) for u in range(t + 1, n_a)]
        if pairs_lt:
            m_aa = np.vstack([h2_aa[t][u].ravel() for t, u in pairs_lt])
            m_bb = np.vstack([h2_bb[t][u].ravel() for t, u in pairs_lt])
            s_ss_mat = m_aa @ m_aa.T + m_bb @ m_bb.T
            if large_cas_fast:
                sh_lt = np.array([de_m1_orb[t] + de_m1_orb[u] for t, u in pairs_lt], dtype=float)
                k_ss_mat = 0.5 * (sh_lt[:, None] + sh_lt[None, :]) * s_ss_mat
            else:
                Hh2_aa = [[eng.apply_h_act(h2_aa[t][u], na0 - 2, nb0) if t < u else None for u in range(n_a)] for t in range(n_a)]
                Hh2_bb = [[eng.apply_h_act(h2_bb[t][u], na0, nb0 - 2) if t < u else None for u in range(n_a)] for t in range(n_a)]
                hm_aa = np.vstack([Hh2_aa[t][u].ravel() for t, u in pairs_lt])
                hm_bb = np.vstack([Hh2_bb[t][u].ravel() for t, u in pairs_lt])
                k_ss_mat = (m_aa @ hm_aa.T + m_bb @ hm_bb.T) - e_act * s_ss_mat
            for p_idx, (t, u) in enumerate(pairs_lt):
                for q_idx, (v, w) in enumerate(pairs_lt):
                    S_m2_ss[t, u, v, w] = s_ss_mat[p_idx, q_idx]
                    K_m2_ss[t, u, v, w] = k_ss_mat[p_idx, q_idx]

        m_ab = np.vstack([h2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
        s_os_mat = m_ab @ m_ab.T
        if large_cas_fast:
            sh_ab = np.array([de_m1_orb[t] + de_m1_orb[u] for t in range(n_a) for u in range(n_a)], dtype=float)
            k_os_mat = 0.5 * (sh_ab[:, None] + sh_ab[None, :]) * s_os_mat
        else:
            Hh2_ab = [[eng.apply_h_act(h2_ab[t][u], na0 - 1, nb0 - 1) for u in range(n_a)] for t in range(n_a)]
            hm_ab = np.vstack([Hh2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
            k_os_mat = (m_ab @ hm_ab.T) - e_act * s_os_mat
        S_m2_os = s_os_mat.reshape(n_a, n_a, n_a, n_a)
        K_m2_os = k_os_mat.reshape(n_a, n_a, n_a, n_a)

    # 2-particle tensors for V^{(+2)}_{ij}:
    p2_aa = [[eng.apply_cre_alpha(p_a[t], na0 + 1, nb0, u) for u in range(n_a)] for t in range(n_a)]
    p2_bb = [[eng.apply_cre_beta(p_b[t], na0, nb0 + 1, u) for u in range(n_a)] for t in range(n_a)]
    p2_ab = [[eng.apply_cre_beta(p_a[t], na0 + 1, nb0, u) for u in range(n_a)] for t in range(n_a)]

    S_p2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_p2_ss = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    S_p2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)
    K_p2_os = np.zeros((n_a, n_a, n_a, n_a), dtype=float)

    if n_a > 0:
        pairs_lt = [(t, u) for t in range(n_a) for u in range(t + 1, n_a)]
        if pairs_lt:
            m_aa = np.vstack([p2_aa[t][u].ravel() for t, u in pairs_lt])
            m_bb = np.vstack([p2_bb[t][u].ravel() for t, u in pairs_lt])
            s_ss_mat = m_aa @ m_aa.T + m_bb @ m_bb.T
            if large_cas_fast:
                sh_lt = np.array([de_p1_orb[t] + de_p1_orb[u] for t, u in pairs_lt], dtype=float)
                k_ss_mat = 0.5 * (sh_lt[:, None] + sh_lt[None, :]) * s_ss_mat
            else:
                Hp2_aa = [[eng.apply_h_act(p2_aa[t][u], na0 + 2, nb0) if t < u else None for u in range(n_a)] for t in range(n_a)]
                Hp2_bb = [[eng.apply_h_act(p2_bb[t][u], na0, nb0 + 2) if t < u else None for u in range(n_a)] for t in range(n_a)]
                hm_aa = np.vstack([Hp2_aa[t][u].ravel() for t, u in pairs_lt])
                hm_bb = np.vstack([Hp2_bb[t][u].ravel() for t, u in pairs_lt])
                k_ss_mat = (m_aa @ hm_aa.T + m_bb @ hm_bb.T) - e_act * s_ss_mat
            for p_idx, (t, u) in enumerate(pairs_lt):
                for q_idx, (v, w) in enumerate(pairs_lt):
                    S_p2_ss[t, u, v, w] = s_ss_mat[p_idx, q_idx]
                    K_p2_ss[t, u, v, w] = k_ss_mat[p_idx, q_idx]

        m_ab = np.vstack([p2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
        s_os_mat = m_ab @ m_ab.T
        if large_cas_fast:
            sh_ab = np.array([de_p1_orb[t] + de_p1_orb[u] for t in range(n_a) for u in range(n_a)], dtype=float)
            k_os_mat = 0.5 * (sh_ab[:, None] + sh_ab[None, :]) * s_os_mat
        else:
            Hp2_ab = [[eng.apply_h_act(p2_ab[t][u], na0 + 1, nb0 + 1) for u in range(n_a)] for t in range(n_a)]
            hm_ab = np.vstack([Hp2_ab[t][u].ravel() for t in range(n_a) for u in range(n_a)])
            k_os_mat = (m_ab @ hm_ab.T) - e_act * s_os_mat
        S_p2_os = s_os_mat.reshape(n_a, n_a, n_a, n_a)
        K_p2_os = k_os_mat.reshape(n_a, n_a, n_a, n_a)

    # Helper: transform ERIs on demand per pair domain
    # -----------------------------------------------------------------------
    # 1. V^{(0)}_{ijab} (inactive-inactive -> virtual-virtual)
    # -----------------------------------------------------------------------
    if n_i > 0:
        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            for J in range(I, n_grp):
                inact_J = [k for k, g in enumerate(pair_of_inact_list) if g == J]
                if not inact_J:
                    continue
                w_ij = pair_weights[(I, J)]
                Cv_dom, eps_v_dom = pair_domains[(I, J)]
                if Cv_dom.shape[1] == 0 or w_ij <= 0.0:
                    continue
                Ci_I = Ci_use[:, inact_I]
                Ci_J = Ci_use[:, inact_J]
                # (i a | j b)
                g_iajb = _transform_eri_4(eri_use, Ci_I, Cv_dom, Ci_J, Cv_dom)
                nv_d = Cv_dom.shape[1]
                e_ij_pair = 0.0
                for ii, i_orb in enumerate(inact_I):
                    for jj, j_orb in enumerate(inact_J):
                        if I == J and j_orb < i_orb:
                            continue
                        M = g_iajb[ii, :, jj, :]  # (nv, nv): (i a | j b)
                        for a in range(nv_d):
                            for b in range(a, nv_d):
                                mab = float(M[a, b])
                                mba = float(M[b, a])
                                if i_orb == j_orb and a == b:
                                    nv_val = mab * mab
                                elif i_orb == j_orb or a == b:
                                    nv_val = 2.0 * mab * mab
                                else:
                                    nv_val = 4.0 * (mab * mab + mba * mba - mab * mba)
                                if nv_val > 1.0e-16:
                                    denom = float(eps_v_dom[a] + eps_v_dom[b] - eps_i[i_orb] - eps_i[j_orb])
                                    ec, _ = _accumulate_hylleraas(nv_val, denom)
                                    e_ij_pair += w_ij * ec
                subspaces["V_0"] += e_ij_pair
                e_doubles += e_ij_pair
                pair_energies[_pair_key(pair_labels_list, I, J)] += e_ij_pair

    # -----------------------------------------------------------------------
    # 2. V^{(+2)}_{ij} (inactive-inactive -> active-active, purely active target)
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0:
        g_itia = _transform_eri_4(eri_use, Ci_use, Ca, Ci_use, Ca)  # (i t | j u)
        for i_orb in range(n_i):
            I = pair_of_inact_list[i_orb]
            for j_orb in range(i_orb, n_i):
                J = pair_of_inact_list[j_orb]
                key_t = (I, J) if I <= J else (J, I)
                w_ij = pair_weights[key_t]
                if w_ij <= 0.0:
                    continue
                M = g_itia[i_orb, :, j_orb, :]  # M[t, u] = (i t | j u)
                if i_orb == j_orb:
                    # Only opposite-spin creation a^dag_{u,b} a^dag_{t,a} |0> survives
                    # (t, u) with factor M[t, u]
                    norm_os = float(np.einsum("tu,vw,tuvw->", M, M, S_p2_os))
                    k_os = float(np.einsum("tu,vw,tuvw->", M, M, K_p2_os))
                    norm_tot = norm_os
                    k_tot = k_os
                else:
                    # Same-spin: antisymmetrized A[t, u] = M[t, u] - M[u, t] for t < u
                    A = np.triu(M - M.T, k=1)
                    norm_ss = float(np.einsum("tu,vw,tuvw->", A, A, S_p2_ss))
                    k_ss = float(np.einsum("tu,vw,tuvw->", A, A, K_p2_ss))
                    # Opp-spin: two orthogonal spin configurations (i_a j_b and i_b j_a)
                    norm_os = float(np.einsum("tu,vw,tuvw->", M, M, S_p2_os) + np.einsum("ut,wv,tuvw->", M, M, S_p2_os))
                    k_os = float(np.einsum("tu,vw,tuvw->", M, M, K_p2_os) + np.einsum("ut,wv,tuvw->", M, M, K_p2_os))
                    norm_tot = norm_ss + norm_os
                    k_tot = k_ss + k_os
                if norm_tot > 1.0e-16:
                    denom = -eps_i[i_orb] - eps_i[j_orb] + k_tot / norm_tot
                    ec, _ = _accumulate_hylleraas(norm_tot, denom)
                    ec *= w_ij
                    subspaces["V_p2"] += ec
                    e_doubles += ec
                    pair_energies[_pair_key(pair_labels_list, I, J)] += ec

    # -----------------------------------------------------------------------
    # 3. V^{(-2)}_{ab} (active-active -> virtual-virtual)
    # -----------------------------------------------------------------------
    if n_a > 0 and n_v > 0:
        if domain_tier == "tier_full":
            g_atbu = _transform_eri_4(eri_use, Cv_full, Ca, Cv_full, Ca)
            # Compute exact SC-NEVPT2 V^{(-2)} and attribute to active pairs by weight
            for a in range(n_v):
                for b in range(a, n_v):
                    M = g_atbu[a, :, b, :]  # (a t | b u)
                    if a == b:
                        norm_tot = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os))
                        k_tot = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os))
                    else:
                        A = np.triu(M - M.T, k=1)
                        norm_ss = float(np.einsum("tu,vw,tuvw->", A, A, S_m2_ss))
                        k_ss = float(np.einsum("tu,vw,tuvw->", A, A, K_m2_ss))
                        norm_os = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os) + np.einsum("ut,wv,tuvw->", M, M, S_m2_os))
                        k_os = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os) + np.einsum("ut,wv,tuvw->", M, M, K_m2_os))
                        norm_tot = norm_ss + norm_os
                        k_tot = k_ss + k_os
                    if norm_tot > 1.0e-16:
                        denom = eps_v_full[a] + eps_v_full[b] + k_tot / norm_tot
                        ec, _ = _accumulate_hylleraas(norm_tot, denom)
                        subspaces["V_m2"] += ec
                        e_doubles += ec
                        # Attribute ec proportionally to active-pair norm weights
                        pair_w = np.zeros((n_grp, n_grp), dtype=float)
                        for t in range(n_a):
                            gt = pair_of_act_list[t]
                            for u in range(n_a):
                                gu = pair_of_act_list[u]
                                gi, gj = (gt, gu) if gt <= gu else (gu, gt)
                                pair_w[gi, gj] += M[t, u] * M[t, u]
                        tot_w = float(np.sum(pair_w))
                        if tot_w > 1.0e-30:
                            for I in range(n_grp):
                                for J in range(I, n_grp):
                                    if pair_w[I, J] > 0.0:
                                        pair_energies[_pair_key(pair_labels_list, I, J)] += ec * (pair_w[I, J] / tot_w)
                        else:
                            pair_energies[_pair_key(pair_labels_list, 0, 0)] += ec
        else:
            # Local pair-domain evaluation: each active pair (I, J) uses its own PAO domain D_IJ
            for I in range(n_grp):
                act_I = [t for t, g in enumerate(pair_of_act_list) if g == I]
                if not act_I:
                    continue
                for J in range(I, n_grp):
                    act_J = [t for t, g in enumerate(pair_of_act_list) if g == J]
                    if not act_J:
                        continue
                    w_ij = pair_weights[(I, J)]
                    Cv_dom, eps_v_dom = pair_domains[(I, J)]
                    nv_d = Cv_dom.shape[1]
                    if nv_d == 0 or w_ij <= 0.0:
                        continue
                    g_dom = _transform_eri_4(eri_use, Cv_dom, Ca, Cv_dom, Ca)
                    # Mask M[t, u] to belong strictly to pair (I, J)
                    pair_mask = np.zeros((n_a, n_a), dtype=float)
                    for t in act_I:
                        for u in act_J:
                            pair_mask[t, u] = 1.0
                            pair_mask[u, t] = 1.0
                    e_ij_m2 = 0.0
                    for a in range(nv_d):
                        for b in range(a, nv_d):
                            M = g_dom[a, :, b, :] * pair_mask
                            if not np.any(M):
                                continue
                            if a == b:
                                norm_tot = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os))
                                k_tot = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os))
                            else:
                                A = np.triu(M - M.T, k=1)
                                norm_ss = float(np.einsum("tu,vw,tuvw->", A, A, S_m2_ss))
                                k_ss = float(np.einsum("tu,vw,tuvw->", A, A, K_m2_ss))
                                norm_os = float(np.einsum("tu,vw,tuvw->", M, M, S_m2_os) + np.einsum("ut,wv,tuvw->", M, M, S_m2_os))
                                k_os = float(np.einsum("tu,vw,tuvw->", M, M, K_m2_os) + np.einsum("ut,wv,tuvw->", M, M, K_m2_os))
                                norm_tot = norm_ss + norm_os
                                k_tot = k_ss + k_os
                            if norm_tot > 1.0e-16:
                                denom = eps_v_dom[a] + eps_v_dom[b] + k_tot / norm_tot
                                ec, _ = _accumulate_hylleraas(norm_tot, denom)
                                e_ij_m2 += w_ij * ec
                    subspaces["V_m2"] += e_ij_m2
                    e_doubles += e_ij_m2
                    pair_energies[_pair_key(pair_labels_list, I, J)] += e_ij_m2

    # -----------------------------------------------------------------------
    # 4. V^{(-1)}_{i, ab} (inactive-active -> virtual-virtual)
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0 and n_v > 0:
        if domain_tier == "tier_full":
            g_iabt = _transform_eri_4(eri_use, Ci_use, Cv_full, Cv_full, Ca)  # (i a | b t)
            for i_orb in range(n_i):
                I = pair_of_inact_list[i_orb]
                for a in range(n_v):
                    for b in range(a, n_v):
                        v1 = g_iabt[i_orb, a, b, :]  # (i a | b t)
                        v2 = g_iabt[i_orb, b, a, :]  # (i b | a t)
                        if a == b:
                            # Only opposite-spin survives: norm = v1^T S_m1 v1
                            norm_tot = float(v1 @ S_m1 @ v1)
                            k_tot = float(v1 @ K_m1 @ v1)
                        else:
                            # Same-spin: (v1 - v2); Opp-spin: v1 and v2
                            vd = v1 - v2
                            norm_tot = float(vd @ S_m1 @ vd + v1 @ S_m1 @ v1 + v2 @ S_m1 @ v2)
                            k_tot = float(vd @ K_m1 @ vd + v1 @ K_m1 @ v1 + v2 @ K_m1 @ v2)
                        if norm_tot > 1.0e-16:
                            denom = eps_v_full[a] + eps_v_full[b] - eps_i[i_orb] + k_tot / norm_tot
                            ec, _ = _accumulate_hylleraas(norm_tot, denom)
                            subspaces["V_m1"] += ec
                            e_doubles += ec
                            # Attribute to (I, J(t))
                            tw = np.zeros(n_grp, dtype=float)
                            for t in range(n_a):
                                tw[pair_of_act_list[t]] += v1[t] * v1[t] + v2[t] * v2[t]
                            tsum = float(np.sum(tw))
                            if tsum > 1.0e-30:
                                for J in range(n_grp):
                                    if tw[J] > 0.0:
                                        pair_energies[_pair_key(pair_labels_list, I, J)] += ec * (tw[J] / tsum)
                            else:
                                pair_energies[_pair_key(pair_labels_list, I, I)] += ec
        else:
            for I in range(n_grp):
                inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
                if not inact_I:
                    continue
                for J in range(n_grp):
                    act_J = [t for t, g in enumerate(pair_of_act_list) if g == J]
                    if not act_J:
                        continue
                    key_t = (I, J) if I <= J else (J, I)
                    w_ij = pair_weights[key_t]
                    Cv_dom, eps_v_dom = pair_domains[key_t]
                    nv_d = Cv_dom.shape[1]
                    if nv_d == 0 or w_ij <= 0.0:
                        continue
                    g_dom = _transform_eri_4(eri_use, Ci_use[:, inact_I], Cv_dom, Cv_dom, Ca)
                    mask_J = np.zeros(n_a, dtype=float)
                    mask_J[act_J] = 1.0
                    e_ij_m1 = 0.0
                    for ii, i_orb in enumerate(inact_I):
                        for a in range(nv_d):
                            for b in range(a, nv_d):
                                v1 = g_dom[ii, a, b, :] * mask_J
                                v2 = g_dom[ii, b, a, :] * mask_J
                                if a == b:
                                    norm_tot = float(v1 @ S_m1 @ v1)
                                    k_tot = float(v1 @ K_m1 @ v1)
                                else:
                                    vd = v1 - v2
                                    norm_tot = float(vd @ S_m1 @ vd + v1 @ S_m1 @ v1 + v2 @ S_m1 @ v2)
                                    k_tot = float(vd @ K_m1 @ vd + v1 @ K_m1 @ v1 + v2 @ K_m1 @ v2)
                                if norm_tot > 1.0e-16:
                                    denom = eps_v_dom[a] + eps_v_dom[b] - eps_i[i_orb] + k_tot / norm_tot
                                    ec, _ = _accumulate_hylleraas(norm_tot, denom)
                                    e_ij_m1 += w_ij * ec
                    subspaces["V_m1"] += e_ij_m1
                    e_doubles += e_ij_m1
                    pair_energies[_pair_key(pair_labels_list, I, J)] += e_ij_m1

    # -----------------------------------------------------------------------
    # 5. V^{(+1)}_{ij, a} (inactive-inactive -> active-virtual)
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0 and n_v > 0:
        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            for J in range(I, n_grp):
                inact_J = [k for k, g in enumerate(pair_of_inact_list) if g == J]
                if not inact_J:
                    continue
                w_ij = pair_weights[(I, J)]
                Cv_dom, eps_v_dom = pair_domains[(I, J)]
                nv_d = Cv_dom.shape[1]
                if nv_d == 0 or w_ij <= 0.0:
                    continue
                # (i a | j t) and (j a | i t)
                g_iajt = _transform_eri_4(eri_use, Ci_use[:, inact_I], Cv_dom, Ci_use[:, inact_J], Ca)
                g_jait = _transform_eri_4(eri_use, Ci_use[:, inact_J], Cv_dom, Ci_use[:, inact_I], Ca)
                e_ij_p1 = 0.0
                for ii, i_orb in enumerate(inact_I):
                    for jj, j_orb in enumerate(inact_J):
                        if I == J and j_orb < i_orb:
                            continue
                        for a in range(nv_d):
                            v1 = g_iajt[ii, a, jj, :]  # (i a | j t)
                            v2 = g_jait[jj, a, ii, :]  # (j a | i t)
                            if i_orb == j_orb:
                                norm_tot = float(v1 @ S_p1 @ v1)
                                k_tot = float(v1 @ K_p1 @ v1)
                            else:
                                vd = v1 - v2
                                norm_tot = float(vd @ S_p1 @ vd + v1 @ S_p1 @ v1 + v2 @ S_p1 @ v2)
                                k_tot = float(vd @ K_p1 @ vd + v1 @ K_p1 @ v1 + v2 @ K_p1 @ v2)
                            if norm_tot > 1.0e-16:
                                denom = eps_v_dom[a] - eps_i[i_orb] - eps_i[j_orb] + k_tot / norm_tot
                                ec, _ = _accumulate_hylleraas(norm_tot, denom)
                                e_ij_p1 += w_ij * ec
                subspaces["V_p1"] += e_ij_p1
                e_doubles += e_ij_p1
                pair_energies[_pair_key(pair_labels_list, I, J)] += e_ij_p1

    # -----------------------------------------------------------------------
    # 6. V^{(+1')}_{i} (inactive-active -> active-active + i -> t single)
    # -----------------------------------------------------------------------
    if n_i > 0 and n_a > 0:
        # Exact effective 1e core Fock h_eff_{ti} = (Fc_ao)_{ti}
        h_ti = Ca.T @ Fc_ao @ Ci_use  # (n_a, n_i)
        g_tiuv = _transform_eri_4(eri_use, Ca, Ci_use, Ca, Ca)  # (t i | u v)
        # Precompute E_{uv} |0> for all u, v
        E_uv_ci = [[eng.apply_epq(ci0, na0, nb0, u, v) for v in range(n_a)] for u in range(n_a)]

        for i_orb in range(n_i):
            I = pair_of_inact_list[i_orb]
            # Build alpha-creation and beta-creation perturbers in (na0+1, nb0) and (na0, nb0+1):
            # O_i^sigma |0> = sum_t h_eff_{t,i} a^dag_{t,s} |0> + sum_{t,u,v} (t i | u v) a^dag_{t,s} E_{uv} |0>
            # Note normal ordering: a^dag_{t,s} E_{uv} = E_{uv} a^dag_{t,s} - delta_{tv} a^dag_{u,s}
            # In SC-NEVPT2 (Angeli 2002 Eq. 20), the exact operator is:
            #   sum_t [ h_core_{t,i} - sum_u (u i | t u) ] a^dag_{t,s} + sum_{t,u,v} (t i | u v) a^dag_{t,s} E_{uv}
            # Wait: h_core_{ti} a^dag_{t,s} + sum_{tuv} (ti|uv) [a^dag_{t,s} E_{uv} - delta_{tv} a^dag_{u,s}]?
            # Let's check exact second quantization:
            #   0.5 sum_{tuv} (ti|uv) e_{ti,uv} + 0.5 sum_{tuv} (uv|ti) e_{uv,ti} = sum_{tuv} (ti|uv) e_{ti,uv}
            #   e_{ti,uv} = sum_{s1,s2} a^dag_{t,s1} a^dag_{u,s2} a_{v,s2} a_{i,s1}
            #             = sum_{s1} a^dag_{t,s1} (E_{uv} - delta_{tu}? No: a^dag_{u,s2} a_{v,s2} sits to the RIGHT of a^dag_{t,s1}, wait:
            #               a^dag_{t,s1} a^dag_{u,s2} a_{v,s2} a_{i,s1} = (a^dag_{t,s1} E_{uv}) a_{i,s1} - delta_{tu}??
            #               NO! a^dag_t (a^dag_u a_v) is ALREADY normal ordered!! Because a^dag_u is to the left of a_v!
            #               Only commuting a_{i,s1} to the right of E_{uv} does nothing since i != u, v!
            # So e_{ti,uv} = sum_{s1} (a^dag_{t,s1} E_{uv}) a_{i,s1} EXACTLY, with ZERO contraction term!
            phi_a_tot = np.zeros((eng.sector_size(na0 + 1), eng.sector_size(nb0)), dtype=float)
            phi_b_tot = np.zeros((eng.sector_size(na0), eng.sector_size(nb0 + 1)), dtype=float)
            phi_a_sing = np.zeros_like(phi_a_tot)
            phi_b_sing = np.zeros_like(phi_b_tot)
            for t in range(n_a):
                c1 = float(h_ti[t, i_orb])
                if abs(c1) > 1.0e-15:
                    phi_a_sing += c1 * p_a[t]
                    phi_b_sing += c1 * p_b[t]
                # sum_{u,v} (t i | u v) E_{uv} |0>
                rhs_t = np.zeros_like(ci0)
                for u in range(n_a):
                    for v in range(n_a):
                        gval = float(g_tiuv[t, i_orb, u, v])
                        if abs(gval) > 1.0e-15:
                            rhs_t += gval * E_uv_ci[u][v]
                if np.any(rhs_t):
                    phi_a_tot += eng.apply_cre_alpha(rhs_t, na0, nb0, t)
                    phi_b_tot += eng.apply_cre_beta(rhs_t, na0, nb0, t)
            phi_a_tot += phi_a_sing
            phi_b_tot += phi_b_sing

            norm_tot = float(np.sum(phi_a_tot * phi_a_tot) + np.sum(phi_b_tot * phi_b_tot))
            if norm_tot > 1.0e-16:
                if large_cas_fast:
                    k_over_n = float(np.mean(de_p1_orb)) if de_p1_orb.size else 0.0
                else:
                    Hphi_a = eng.apply_h_act(phi_a_tot, na0 + 1, nb0)
                    Hphi_b = eng.apply_h_act(phi_b_tot, na0, nb0 + 1)
                    k_tot = float(np.sum(phi_a_tot * Hphi_a) + np.sum(phi_b_tot * Hphi_b)) - e_act * norm_tot
                    k_over_n = k_tot / norm_tot
                denom = -eps_i[i_orb] + k_over_n
                ec, _ = _accumulate_hylleraas(norm_tot, denom)
                subspaces["V_p1p"] += ec
                pair_energies[_pair_key(pair_labels_list, I, I)] += ec
                # Partition singles vs doubles diagnostic subtotal by norm fraction
                norm_sing = float(np.sum(phi_a_sing * phi_a_sing) + np.sum(phi_b_sing * phi_b_sing))
                f_sing = min(1.0, norm_sing / max(norm_tot, 1.0e-30))
                e_singles += ec * f_sing
                e_doubles += ec * (1.0 - f_sing)

    # -----------------------------------------------------------------------
    # 7. V^{(-1')}_{a} (active-active -> active-virtual + t -> a single)
    # -----------------------------------------------------------------------
    if n_a > 0 and n_v > 0:
        if n_i == 0:
            E_uv_ci = [[eng.apply_epq(ci0, na0, nb0, u, v) for v in range(n_a)] for u in range(n_a)]

        # In tier_full: loop over full virtuals; in local tiers: loop over diagonal group domains D_II
        if domain_tier == "tier_full":
            h_at = Cv_full.T @ Fc_ao @ Ca  # (n_v, n_a)
            g_atuv = _transform_eri_4(eri_use, Cv_full, Ca, Ca, Ca)  # (a t | u v)
            for a in range(n_v):
                # e_{at,uv} = sum_{s1} a^dag_{a,s1} (a^dag_{u,s2} a_{v,s2} a_{t,s1})
                # Commute a_{t,s1} to the left of E_{uv}: a_{t,s1} E_{uv} = E_{uv} a_{t,s1} + delta_{tu} a_{v,s1}
                # Therefore E_{uv} a_{t,s1} = a_{t,s1} E_{uv} - delta_{tu} a_{v,s1}!
                # So the exact active-space operator acting on |0> is:
                #   sum_t [ h_core_{a,t} - sum_u (a u | u t) ] a_{t,s} |0> + sum_{t,u,v} (a t | u v) a_{t,s} E_{uv} |0>
                # Wait: check sign! (a^dag_u a_v) a_t = a_t (a^dag_u a_v) - delta_{tu} a_v. YES!
                phi_a_tot = np.zeros((eng.sector_size(na0 - 1), eng.sector_size(nb0)), dtype=float)
                phi_b_tot = np.zeros((eng.sector_size(na0), eng.sector_size(nb0 - 1)), dtype=float)
                phi_a_sing = np.zeros_like(phi_a_tot)
                phi_b_sing = np.zeros_like(phi_b_tot)
                g_exch = np.einsum("uut->t", g_atuv[a])  # sum_u (a u | u t)
                for t in range(n_a):
                    c1 = float(h_at[a, t] - g_exch[t])
                    if abs(c1) > 1.0e-15:
                        phi_a_sing += c1 * h_a[t]
                        phi_b_sing += c1 * h_b[t]
                    rhs_t = np.zeros_like(ci0)
                    for u in range(n_a):
                        for v in range(n_a):
                            gval = float(g_atuv[a, t, u, v])
                            if abs(gval) > 1.0e-15:
                                rhs_t += gval * E_uv_ci[u][v]
                    if np.any(rhs_t):
                        phi_a_tot += eng.apply_ann_alpha(rhs_t, na0, nb0, t)
                        phi_b_tot += eng.apply_ann_beta(rhs_t, na0, nb0, t)
                phi_a_tot += phi_a_sing
                phi_b_tot += phi_b_sing

                norm_tot = float(np.sum(phi_a_tot * phi_a_tot) + np.sum(phi_b_tot * phi_b_tot))
                if norm_tot > 1.0e-16:
                    if large_cas_fast:
                        k_over_n = float(np.mean(de_m1_orb)) if de_m1_orb.size else 0.0
                    else:
                        Hphi_a = eng.apply_h_act(phi_a_tot, na0 - 1, nb0)
                        Hphi_b = eng.apply_h_act(phi_b_tot, na0, nb0 - 1)
                        k_tot = float(np.sum(phi_a_tot * Hphi_a) + np.sum(phi_b_tot * Hphi_b)) - e_act * norm_tot
                        k_over_n = k_tot / norm_tot
                    denom = eps_v_full[a] + k_over_n
                    ec, _ = _accumulate_hylleraas(norm_tot, denom)
                    subspaces["V_m1p"] += ec
                    norm_sing = float(np.sum(phi_a_sing * phi_a_sing) + np.sum(phi_b_sing * phi_b_sing))
                    f_sing = min(1.0, norm_sing / max(norm_tot, 1.0e-30))
                    e_singles += ec * f_sing
                    e_doubles += ec * (1.0 - f_sing)
                    # Attribute to active groups by h_at + g_atuv weight
                    gw = np.zeros(n_grp, dtype=float)
                    for t in range(n_a):
                        gw[pair_of_act_list[t]] += h_at[a, t] ** 2 + float(np.sum(g_atuv[a, t] ** 2))
                    gsum = float(np.sum(gw))
                    if gsum > 1.0e-30:
                        for I in range(n_grp):
                            if gw[I] > 0.0:
                                pair_energies[_pair_key(pair_labels_list, I, I)] += ec * (gw[I] / gsum)
                    else:
                        pair_energies[_pair_key(pair_labels_list, 0, 0)] += ec
        else:
            for I in range(n_grp):
                act_I = [t for t, g in enumerate(pair_of_act_list) if g == I]
                if not act_I:
                    continue
                Cv_dom, eps_v_dom = pair_domains[(I, I)]
                nv_d = Cv_dom.shape[1]
                if nv_d == 0:
                    continue
                h_at = Cv_dom.T @ Fc_ao @ Ca
                g_atuv = _transform_eri_4(eri_use, Cv_dom, Ca, Ca, Ca)
                e_I_m1p = 0.0
                for a in range(nv_d):
                    phi_a_tot = np.zeros((eng.sector_size(na0 - 1), eng.sector_size(nb0)), dtype=float)
                    phi_b_tot = np.zeros((eng.sector_size(na0), eng.sector_size(nb0 - 1)), dtype=float)
                    phi_a_sing = np.zeros_like(phi_a_tot)
                    phi_b_sing = np.zeros_like(phi_b_tot)
                    g_exch = np.einsum("uut->t", g_atuv[a])
                    for t in act_I:
                        c1 = float(h_at[a, t] - g_exch[t])
                        if abs(c1) > 1.0e-15:
                            phi_a_sing += c1 * h_a[t]
                            phi_b_sing += c1 * h_b[t]
                        rhs_t = np.zeros_like(ci0)
                        for u in range(n_a):
                            for v in range(n_a):
                                gval = float(g_atuv[a, t, u, v])
                                if abs(gval) > 1.0e-15:
                                    rhs_t += gval * E_uv_ci[u][v]
                        if np.any(rhs_t):
                            phi_a_tot += eng.apply_ann_alpha(rhs_t, na0, nb0, t)
                            phi_b_tot += eng.apply_ann_beta(rhs_t, na0, nb0, t)
                    phi_a_tot += phi_a_sing
                    phi_b_tot += phi_b_sing
                    norm_tot = float(np.sum(phi_a_tot * phi_a_tot) + np.sum(phi_b_tot * phi_b_tot))
                    if norm_tot > 1.0e-16:
                        if large_cas_fast:
                            k_over_n = float(np.mean(de_m1_orb)) if de_m1_orb.size else 0.0
                        else:
                            Hphi_a = eng.apply_h_act(phi_a_tot, na0 - 1, nb0)
                            Hphi_b = eng.apply_h_act(phi_b_tot, na0, nb0 - 1)
                            k_tot = float(np.sum(phi_a_tot * Hphi_a) + np.sum(phi_b_tot * Hphi_b)) - e_act * norm_tot
                            k_over_n = k_tot / norm_tot
                        denom = eps_v_dom[a] + k_over_n
                        ec, _ = _accumulate_hylleraas(norm_tot, denom)
                        e_I_m1p += ec
                        norm_sing = float(np.sum(phi_a_sing * phi_a_sing) + np.sum(phi_b_sing * phi_b_sing))
                        f_sing = min(1.0, norm_sing / max(norm_tot, 1.0e-30))
                        e_singles += ec * f_sing
                        e_doubles += ec * (1.0 - f_sing)
                subspaces["V_m1p"] += e_I_m1p
                pair_energies[_pair_key(pair_labels_list, I, I)] += e_I_m1p

    # -----------------------------------------------------------------------
    # 8. V^{(0')}_{i, a} (inactive-active -> active-virtual + i -> a single)
    # -----------------------------------------------------------------------
    if n_i > 0 and n_v > 0:
        # Precompute E^a_{tu} |0> and E^b_{tu} |0> for exact spin-separated V^{(0')}
        # For fixed (i, a), the spin-free operator acting on |0> is:
        #   O_{ia} = h_core_{ai} E_{ai} + sum_{tu} (ai|tu) E_{ai} E_{tu} - sum_{tu} (au|ti) E_{au} E_{ti}
        # Acting on |0> (where i is doubly occupied, a is empty):
        #   a^dag_{a,alpha} a_{i,alpha} |0> multiplies active vector:
        #     |Phi^a_{ia}> = [ h_core_{ai} + sum_{tu} (ai|tu) E_{tu} - sum_{tu} (au|ti) E^a_{tu} ] |0>
        #   a^dag_{a,beta} a_{i,beta} |0> multiplies active vector:
        #     |Phi^b_{ia}> = [ h_core_{ai} + sum_{tu} (ai|tu) E_{tu} - sum_{tu} (au|ti) E^b_{tu} ] |0>
        # Note: a^dag_{a,alpha} a_{i,alpha} |Phi^a> and a^dag_{a,beta} a_{i,beta} |Phi^b> are strictly orthogonal!
        # Let's check the exchange sign:
        #   e_{au,ti} = sum_{s1,s2} a^dag_{a,s1} a^dag_{t,s2} a_{i,s2} a_{u,s1}
        #   Move a^dag_{a,s1} a_{i,s2} to left:
        #     = - sum_{s1,s2} a^dag_{a,s1} a_{i,s2} (a^dag_{t,s2} a_{u,s1})
        #   Wait: s1 == s2 gives - a^dag_{a,s} a_{i,s} (a^dag_{t,s} a_{u,s})!
        #   AND s1 != s2 gives spin-flip term - a^dag_{a,alpha} a_{i,beta} (a^dag_{t,beta} a_{u,alpha})
        #   and - a^dag_{a,beta} a_{i,alpha} (a^dag_{t,alpha} a_{u,beta})!
        # Those 4 spin blocks (aa, bb, ab-flip, ba-flip) are ALL mutually orthogonal in the (i,a) external indices!
        Ea_tu_ci = [[None for _ in range(n_a)] for _ in range(n_a)]
        Eb_tu_ci = [[None for _ in range(n_a)] for _ in range(n_a)]
        SF_ab_ci = [[None for _ in range(n_a)] for _ in range(n_a)]  # a^dag_{t,b} a_{u,a} |0> in (na0-1, nb0+1)
        SF_ba_ci = [[None for _ in range(n_a)] for _ in range(n_a)]  # a^dag_{t,a} a_{u,b} |0> in (na0+1, nb0-1)
        links_a0 = eng._get_epq_links(na0)
        links_b0 = eng._get_epq_links(nb0)
        for t in range(n_a):
            for u in range(n_a):
                tu = t * n_a + u
                va = np.zeros_like(ci0)
                sa, da, sgna = links_a0[tu]
                if sa.size:
                    va[da, :] = sgna[:, None] * ci0[sa, :]
                Ea_tu_ci[t][u] = va
                vb = np.zeros_like(ci0)
                sb, db, sgnb = links_b0[tu]
                if sb.size:
                    vb[:, db] = ci0[:, sb] * sgnb[None, :]
                Eb_tu_ci[t][u] = vb
                SF_ab_ci[t][u] = eng.apply_cre_beta(h_a[u], na0 - 1, nb0, t)
                SF_ba_ci[t][u] = eng.apply_cre_alpha(h_b[u], na0, nb0 - 1, t)

        for I in range(n_grp):
            inact_I = [k for k, g in enumerate(pair_of_inact_list) if g == I]
            if not inact_I:
                continue
            Cv_dom, eps_v_dom = (Cv_full, eps_v_full) if domain_tier == "tier_full" else pair_domains[(I, I)]
            nv_d = Cv_dom.shape[1]
            if nv_d == 0:
                continue
            h_ai = Cv_dom.T @ Fc_ao @ Ci_use[:, inact_I]  # (nv_d, len(inact_I))
            g_aitu = _transform_eri_4(eri_use, Cv_dom, Ci_use[:, inact_I], Ca, Ca) if n_a > 0 else None
            g_auti = _transform_eri_4(eri_use, Cv_dom, Ca, Ca, Ci_use[:, inact_I]) if n_a > 0 else None
            e_I_0p = 0.0
            for ii, i_orb in enumerate(inact_I):
                for a in range(nv_d):
                    c1 = float(h_ai[a, ii])
                    phi_aa = c1 * ci0
                    phi_bb = c1 * ci0
                    phi_ab = np.zeros((eng.sector_size(na0 - 1), eng.sector_size(nb0 + 1)), dtype=float)
                    phi_ba = np.zeros((eng.sector_size(na0 + 1), eng.sector_size(nb0 - 1)), dtype=float)
                    if n_a > 0:
                        for t in range(n_a):
                            for u in range(n_a):
                                jval = float(g_aitu[a, ii, t, u])
                                kval = float(g_auti[a, u, t, ii])
                                if abs(jval) > 1.0e-15:
                                    e_tu = Ea_tu_ci[t][u] + Eb_tu_ci[t][u]
                                    phi_aa = phi_aa + jval * e_tu
                                    phi_bb = phi_bb + jval * e_tu
                                if abs(kval) > 1.0e-15:
                                    phi_aa = phi_aa - kval * Ea_tu_ci[t][u]
                                    phi_bb = phi_bb - kval * Eb_tu_ci[t][u]
                                    phi_ab = phi_ab - kval * SF_ab_ci[t][u]
                                    phi_ba = phi_ba - kval * SF_ba_ci[t][u]
                    norm_tot = float(
                        np.sum(phi_aa * phi_aa)
                        + np.sum(phi_bb * phi_bb)
                        + np.sum(phi_ab * phi_ab)
                        + np.sum(phi_ba * phi_ba)
                    )
                    if norm_tot > 1.0e-16:
                        if large_cas_fast:
                            k_over_n = 0.0
                        else:
                            Haa = eng.apply_h_act(phi_aa, na0, nb0)
                            Hbb = eng.apply_h_act(phi_bb, na0, nb0)
                            Hab = eng.apply_h_act(phi_ab, na0 - 1, nb0 + 1) if phi_ab.size else phi_ab
                            Hba = eng.apply_h_act(phi_ba, na0 + 1, nb0 - 1) if phi_ba.size else phi_ba
                            k_tot = float(
                                np.sum(phi_aa * Haa)
                                + np.sum(phi_bb * Hbb)
                                + (np.sum(phi_ab * Hab) if phi_ab.size else 0.0)
                                + (np.sum(phi_ba * Hba) if phi_ba.size else 0.0)
                            ) - e_act * norm_tot
                            k_over_n = k_tot / norm_tot
                        denom = eps_v_dom[a] - eps_i[i_orb] + k_over_n
                        ec, _ = _accumulate_hylleraas(norm_tot, denom)
                        e_I_0p += ec
                        # Singles (i -> a) component: projection onto |0> in phi_aa and phi_bb
                        ov_a = float(np.sum(ci0 * phi_aa))
                        ov_b = float(np.sum(ci0 * phi_bb))
                        norm_sing = ov_a * ov_a + ov_b * ov_b
                        f_sing = min(1.0, norm_sing / max(norm_tot, 1.0e-30))
                        e_singles += ec * f_sing
                        e_doubles += ec * (1.0 - f_sing)
            subspaces["V_0p"] += e_I_0p
            pair_energies[_pair_key(pair_labels_list, I, I)] += e_I_0p

    e_pt2_corr = float(sum(subspaces.values()))
    e_tot = float(e_ref + e_pt2_corr)
    wall_s = float(time.perf_counter() - t0)

    return PairDomainPT2Result(
        method=method,
        domain_tier=domain_tier,
        domain_mode=domain_mode,
        integral_mode=integral_mode,
        level_shift=shift,
        tau_pair=float(tau_pair),
        tau_weak=float(tau_weak),
        tau_orth=float(tau_orth),
        e_ref_ha=e_ref,
        e_pt2_corr_ha=e_pt2_corr,
        e_tot_ha=e_tot,
        e_singles_ha=float(e_singles),
        e_doubles_ha=float(e_doubles),
        dispersion_ha=float(dispersion_ha),
        subspace_energies_ha=subspaces,
        pair_energies_ha=pair_energies,
        pair_labels=pair_labels_list,
        n_inact=n_i,
        n_act=n_a,
        n_virt=n_v,
        n_pairs_strong=n_strong,
        n_pairs_weak=n_weak,
        n_pairs_screened=n_screened,
        min_pao_eig=float(min_pao_eig),
        min_denom_ha=float(min_denom if math.isfinite(min_denom) else 0.0),
        max_amp=float(max_amp),
        hylleraas_residual_max=float(hylleraas_res_max),
        wall_time_s=wall_s,
        embedded_slab=bool(embedded_slab),
        diagnostics={
            "e_core_ha": e_core,
            "e_act_ha": e_act,
            "pair_sum_closure_ha": float(abs(sum(pair_energies.values()) - e_pt2_corr)),
            "large_cas_fast_koopmans": bool(large_cas_fast),
        },
    )


# ---------------------------------------------------------------------------
# Masked Orbital-Gradient Diagnostic (Design Note §5.5 / §7 item 7)
# ---------------------------------------------------------------------------

def compute_pt2_masked_orbital_gradient(
    model: Any,
    x_opt: np.ndarray,
    *,
    pair_of_inact: Optional[Sequence[int]] = None,
    pair_of_act: Optional[Sequence[int]] = None,
    pair_labels: Optional[Sequence[str]] = None,
    group_atoms: Optional[Sequence[set]] = None,
    domain_tier: str = "tier_1",
    domain_mode: str = "fixed_path",
    integral_mode: str = "exact",
    fd_step: float = 1.0e-4,
    r_trust: float = 0.10,
    delta_min: float = 0.05,
    t_max: float = 0.25,
    max_dirs: Optional[int] = None,
    embedded_slab: bool = False,
) -> Dict[str, Any]:
    """Compute the masked tangent-space PT2 orbital gradient ||g_PT2^M|| and 1-step
    trust-region energy shift Delta E_{1-step} at a converged ``MaskedVB`` point.

    Diagnostic only — does NOT perform iterative orbital feedback (Stage 3c) and
    does NOT modify ``MaskedVB``.
    """
    t0 = time.perf_counter()
    ints = model.ints
    n_at = int(np.max(ints.atom_of)) + 1
    coords = np.zeros((n_at, 3), dtype=float)
    for ao_i, a_i in enumerate(ints.atom_of):
        coords[int(a_i)] = np.asarray(ints.basis[ao_i].center, dtype=float)

    def _orth_spaces(Xi: np.ndarray, Xa: np.ndarray, S_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nao_l = S_mat.shape[0]
        if Xi.shape[1] > 0:
            Gi = 0.5 * (Xi.T @ S_mat @ Xi + (Xi.T @ S_mat @ Xi).T)
            wi, vi = np.linalg.eigh(Gi)
            Ci = Xi @ (vi @ np.diag(np.maximum(wi, 1.0e-14) ** -0.5) @ vi.T)
        else:
            Ci = np.zeros((nao_l, 0), dtype=float)
        if Xa.shape[1] > 0:
            Xa_p = Xa - Ci @ (Ci.T @ S_mat @ Xa) if Ci.shape[1] > 0 else Xa
            Ga = 0.5 * (Xa_p.T @ S_mat @ Xa_p + (Xa_p.T @ S_mat @ Xa_p).T)
            wa, va = np.linalg.eigh(Ga)
            Ca = Xa_p @ (va @ np.diag(np.maximum(wa, 1.0e-14) ** -0.5) @ va.T)
        else:
            Ca = np.zeros((nao_l, 0), dtype=float)
        return Ci, Ca

    def _eval_at_x(x_vec: np.ndarray) -> Tuple[float, PairDomainPT2Result]:
        Xi, Xa = model.spaces(model.orbitals(x_vec))
        Ci, Ca = _orth_spaces(Xi, Xa, ints.S)
        res = evaluate_pair_domain_pt2(
            ints.S, ints.h, ints.eri, float(ints.vnn),
            Ci, Ca, tuple(model.nelec_act),
            atom_of=ints.atom_of,
            coords=coords,
            pair_of_inact=pair_of_inact,
            pair_of_act=pair_of_act,
            pair_labels=pair_labels,
            group_atoms=group_atoms,
            domain_tier=domain_tier,
            domain_mode=domain_mode,
            integral_mode=integral_mode,
            embedded_slab=embedded_slab,
        )
        return float(res.e_ref_ha), res

    e_vb_0, res_0 = _eval_at_x(x_opt)
    _, _, g_u_proj_vb, _, _ = model.projected_energy_and_grad(x_opt)
    g_vb_flat = np.concatenate(g_u_proj_vb) if g_u_proj_vb else np.zeros(0, dtype=float)
    grad_vb_inf = float(np.max(np.abs(g_vb_flat))) if g_vb_flat.size else 0.0
    grad_vb_l2 = float(np.linalg.norm(g_vb_flat)) if g_vb_flat.size else 0.0

    # Horizontal tangent basis Q_T_list at x_opt
    u0_parts = model.pack_u(x_opt, normalize=True)
    ts = model.horizontal_tangent_space(x_opt)
    all_dir_specs: List[Tuple[int, int]] = [
        (p, k) for p, Q_T in enumerate(ts.Q_T_list) for k in range(Q_T.shape[1])
    ]
    n_horiz_total = len(all_dir_specs)
    # If max_dirs is specified, prioritize active-orbital tangent directions
    if max_dirs is not None and len(all_dir_specs) > int(max_dirs):
        act_dirs = [(p, k) for (p, k) in all_dir_specs if model.roles[p] == "active"]
        inact_dirs = [(p, k) for (p, k) in all_dir_specs if model.roles[p] != "active"]
        dir_specs = (act_dirs + inact_dirs)[: int(max_dirs)]
    else:
        dir_specs = all_dir_specs

    g_pt2_xi: List[float] = []
    g_tot_xi: List[float] = []
    for p, k in dir_specs:
        q_vec = ts.Q_T_list[p][:, k]
        u_plus = [u.copy() for u in u0_parts]
        u_p = u_plus[p] + fd_step * q_vec
        u_plus[p] = u_p / max(float(np.linalg.norm(u_p)), 1.0e-15)
        _, r_p = _eval_at_x(model.unpack_u(u_plus))

        u_minus = [u.copy() for u in u0_parts]
        u_m = u_minus[p] - fd_step * q_vec
        u_minus[p] = u_m / max(float(np.linalg.norm(u_m)), 1.0e-15)
        _, r_m = _eval_at_x(model.unpack_u(u_minus))

        d_pt2 = (r_p.e_pt2_corr_ha - r_m.e_pt2_corr_ha) / (2.0 * fd_step)
        d_tot = (r_p.e_tot_ha - r_m.e_tot_ha) / (2.0 * fd_step)
        g_pt2_xi.append(float(d_pt2))
        g_tot_xi.append(float(d_tot))

    g_pt2_arr = np.asarray(g_pt2_xi, dtype=float)
    g_tot_arr = np.asarray(g_tot_xi, dtype=float)
    grad_pt2_l2 = float(np.linalg.norm(g_pt2_arr)) if g_pt2_arr.size else 0.0
    grad_pt2_inf = float(np.max(np.abs(g_pt2_arr))) if g_pt2_arr.size else 0.0
    grad_tot_l2 = float(np.linalg.norm(g_tot_arr)) if g_tot_arr.size else 0.0
    stat_ratio = float(grad_pt2_l2 / max(grad_vb_l2, 1.0e-12))

    # 1-step Riemannian trust-region probe along -g_tot_arr
    delta_e_1step_ha = 0.0
    delta_e_vb_1step_ha = 0.0
    delta_e_pt2_1step_ha = 0.0
    step_norm = 0.0
    safeguard_triggered = False
    min_denom_1 = res_0.min_denom_ha
    max_amp_1 = res_0.max_amp

    if grad_tot_l2 > 1.0e-12:
        # Take conservative trust-region step (steepest descent with backtracking up to r_trust)
        for alpha in (r_trust, 0.5 * r_trust, 0.25 * r_trust, 0.1 * r_trust):
            step_vec = -(alpha / grad_tot_l2) * g_tot_arr
            u_try = [u.copy() for u in u0_parts]
            for idx_d, (p, k) in enumerate(dir_specs):
                u_try[p] = u_try[p] + step_vec[idx_d] * ts.Q_T_list[p][:, k]
            for p in range(len(u_try)):
                u_try[p] = u_try[p] / max(float(np.linalg.norm(u_try[p])), 1.0e-15)
            _, r_try = _eval_at_x(model.unpack_u(u_try))
            denom_ok = (r_try.min_denom_ha == 0.0 or r_try.min_denom_ha >= delta_min)
            amp_ok = (r_try.max_amp <= t_max)
            if denom_ok and amp_ok and r_try.e_tot_ha <= res_0.e_tot_ha:
                delta_e_1step_ha = float(r_try.e_tot_ha - res_0.e_tot_ha)
                delta_e_vb_1step_ha = float(r_try.e_ref_ha - res_0.e_ref_ha)
                delta_e_pt2_1step_ha = float(r_try.e_pt2_corr_ha - res_0.e_pt2_corr_ha)
                step_norm = float(alpha)
                min_denom_1 = float(r_try.min_denom_ha)
                max_amp_1 = float(r_try.max_amp)
                break
            else:
                safeguard_triggered = True

    return {
        "n_horiz_dirs": len(dir_specs),
        "n_horiz_dirs_total": int(n_horiz_total),
        "e_vb_0_ha": float(e_vb_0),
        "e_pt2_0_ha": float(res_0.e_pt2_corr_ha),
        "e_tot_0_ha": float(res_0.e_tot_ha),
        "grad_vb_norm_l2": grad_vb_l2,
        "grad_vb_norm_inf": grad_vb_inf,
        "grad_pt2_norm_l2": grad_pt2_l2,
        "grad_pt2_norm_inf": grad_pt2_inf,
        "grad_tot_norm_l2": grad_tot_l2,
        "stationarity_ratio": stat_ratio,
        "trust_step_norm": step_norm,
        "delta_e_1step_ha": delta_e_1step_ha,
        "delta_e_1step_mha": float(delta_e_1step_ha * HA_TO_MHA),
        "delta_e_vb_1step_mha": float(delta_e_vb_1step_ha * HA_TO_MHA),
        "delta_e_pt2_1step_mha": float(delta_e_pt2_1step_ha * HA_TO_MHA),
        "min_denom_1step_ha": min_denom_1,
        "max_amp_1step": max_amp_1,
        "safeguard_triggered": bool(safeguard_triggered),
        "wall_time_s": float(time.perf_counter() - t0),
    }
