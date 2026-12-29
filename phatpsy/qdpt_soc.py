"""First-principles QDPT-SOC and orbital magnetic moment engine (Stage 3, Ruling R6).

Implements exact one-center Breit–Pauli 1e and atomic mean-field spin-orbit coupling
(AMFI/SOMF: 1e + 2e spin-same-orbit + 2e spin-other-orbit) and exact angular momentum
integrals in PHATPSY's Condon–Shortley real spherical harmonic basis.

Key invariants:
- Zero empirical tuning, zero fitted ``Z_eff``, zero stored orbital moments
  (``AGENTS.md`` §1.5–§1.6).
- Exact complex Hermitian operator assembly and ``eigh`` diagonalization
  (cross-BLAS safe; ``AGENTS.md`` §4.6).
- Uses the exact same AO overlap matrix ``S_ao`` as the MO orthonormalization so
  ``M_J`` and angular momentum expectation values stay exact to machine precision.
- Verified sign convention against NIST ASD C ``2p^2``, O ``2p^4``, and Ni ``3d^8``
  (``^3F_4 < ^3F_3 < ^3F_2`` inverted multiplet ordering, ``mu_L > 0`` parallel to
  majority-spin ``mu_S > 0`` for more-than-half-filled ``3d`` shells).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pyscf import fci
from pyscf.fci import cistring
from pyscf.scf import jk as scf_jk

# CODATA 2018 fundamental constants (no empirical calibration)
ALPHA_FS: float = 1.0 / 137.035999084
HA_TO_CM: float = 219474.63136320

# External NIST ASD atomic fine-structure oracle (diagnostic comparison only)
NIST_NI_3F_ORACLE_CM: Dict[str, float] = {
    "3F4": 0.0,
    "3F3": 1332.16,
    "3F2": 2216.55,
}

# Fixed experimental Ni benchmark contract (diagnostic comparison only; never tuned)
NI_BENCHMARK_TOTAL_MU_B: float = 0.61
NI_BENCHMARK_TOL_MU_B: float = 0.01

VALID_SOC_MODES: Tuple[str, ...] = ("none", "qdpt_somf", "qdpt_1e")


def _orbital_model_label(mode: str) -> str:
    m = str(mode).strip().lower()
    if m == "qdpt_somf":
        return "qdpt_soc_somf"
    if m == "qdpt_1e":
        return "qdpt_soc_1e"
    raise ValueError(f"Unsupported active SOC mode {mode!r}; expected 'qdpt_somf' or 'qdpt_1e'.")


def _normalize_axis(axis: Optional[Sequence[float]]) -> np.ndarray:
    if axis is None:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    arr = np.asarray(axis, dtype=float).ravel()
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"quantization_axis must be a finite 3-vector, got {axis!r}.")
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1.0e-12:
        raise ValueError(f"quantization_axis must be non-zero, got {axis!r}.")
    return arr / nrm


# ---------------------------------------------------------------------------
# 1. Exact Real-STO Angular Momentum Matrices
# ---------------------------------------------------------------------------


def complex_to_real_spherical_transform(l: int) -> np.ndarray:
    """Return unitary ``U`` mapping complex Condon–Shortley ``Y_l^{m_c}`` to PHATPSY ``S_{l,m}``.

    Both row index (real ``m``) and column index (complex ``m_c``) run over
    ``[-l, -l+1, ..., +l]``. Matches :func:`phatpsy.embedding.real_spherical_harmonics`
    which includes the Condon–Shortley phase ``(-1)^|m|``:
    - ``S_{l,0} = Y_l^0``
    - ``S_{l,+m} = (Y_l^m + (-1)^m Y_l^{-m}) / sqrt(2)`` for ``m > 0``
    - ``S_{l,-k} = (Y_l^k - (-1)^k Y_l^{-k}) / (i sqrt(2))`` for ``k > 0``
    """
    l_int = int(l)
    if l_int < 0:
        raise ValueError(f"Angular momentum l must be >= 0, got {l!r}.")
    dim = 2 * l_int + 1
    ms = list(range(-l_int, l_int + 1))
    U = np.zeros((dim, dim), dtype=complex)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i, m in enumerate(ms):
        if m == 0:
            U[i, l_int] = 1.0
        elif m > 0:
            U[i, ms.index(m)] = inv_sqrt2
            U[i, ms.index(-m)] = ((-1) ** m) * inv_sqrt2
        else:
            k = -m
            U[i, ms.index(k)] = -1j * inv_sqrt2
            U[i, ms.index(-k)] = 1j * ((-1) ** k) * inv_sqrt2
    return U


def real_spherical_angular_momentum(l: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact Hermitian ``(L_x, L_y, L_z)`` matrices in PHATPSY's real spherical basis.

    Each matrix has shape ``(2l+1, 2l+1)``, ordered by ``m in [-l, ..., +l]``,
    and is purely imaginary antisymmetric (exact ``[L_x, L_y] = i L_z`` and
    ``L_x^2 + L_y^2 + L_z^2 = l(l+1) I``).
    """
    l_int = int(l)
    dim = 2 * l_int + 1
    ms = list(range(-l_int, l_int + 1))
    Lz_c = np.diag([float(m) for m in ms]).astype(complex)
    Lp_c = np.zeros((dim, dim), dtype=complex)
    Lm_c = np.zeros((dim, dim), dtype=complex)
    for j, m in enumerate(ms):
        if m + 1 <= l_int:
            Lp_c[ms.index(m + 1), j] = math.sqrt(float(l_int * (l_int + 1) - m * (m + 1)))
        if m - 1 >= -l_int:
            Lm_c[ms.index(m - 1), j] = math.sqrt(float(l_int * (l_int + 1) - m * (m - 1)))
    Lx_c = 0.5 * (Lp_c + Lm_c)
    Ly_c = -0.5j * (Lp_c - Lm_c)
    U = complex_to_real_spherical_transform(l_int)
    Lx = U.conj() @ Lx_c @ U.T
    Ly = U.conj() @ Ly_c @ U.T
    Lz = U.conj() @ Lz_c @ U.T
    # Enforce exact purely imaginary antisymmetry against rounding noise
    Lx = 1j * 0.5 * (Lx.imag - Lx.imag.T)
    Ly = 1j * 0.5 * (Ly.imag - Ly.imag.T)
    Lz = 1j * 0.5 * (Lz.imag - Lz.imag.T)
    return Lx, Ly, Lz


def build_one_center_angular_momentum_ao(
    basis: Sequence[Any],
    S_ao: np.ndarray,
    *,
    atom_of: Optional[Sequence[int]] = None,
    atom_idx: int = 0,
    total_nao: Optional[int] = None,
) -> np.ndarray:
    """Build one-center Hermitian angular momentum AO matrices ``(3, nao_out, nao_out)``.

    Uses radial overlaps directly from ``S_ao`` (the exact AO overlap matrix used to
    orthonormalize the MOs) so ``<chi_i | L_alpha | chi_j> = S_rad(i, j) * L_l[alpha, m_i, m_j]``
    with zero mismatch between analytic and STO-kG radial metrics.
    """
    n_basis = len(basis)
    n_out = int(total_nao) if total_nao is not None else n_basis
    if n_out < n_basis:
        raise ValueError(f"total_nao={n_out} cannot be smaller than len(basis)={n_basis}.")
    L_ao = np.zeros((3, n_out, n_out), dtype=complex)
    S_mat = np.asarray(S_ao, dtype=float)

    if atom_of is None:
        idxs_atom = list(range(n_basis))
    else:
        idxs_atom = [i for i, ia in enumerate(atom_of) if int(ia) == int(atom_idx)]

    by_l: Dict[int, List[int]] = {}
    for i in idxs_atom:
        l_q = int(basis[i].l)
        if l_q >= 1:
            by_l.setdefault(l_q, []).append(i)

    for l_q, idxs_l in by_l.items():
        Lx, Ly, Lz = real_spherical_angular_momentum(l_q)
        L_mats = (Lx, Ly, Lz)
        m_pos = {m: k for k, m in enumerate(range(-l_q, l_q + 1))}
        # Map each radial shell (n, rounded zeta) to a representative m-index (prefer m=0)
        shell_rep: Dict[Tuple[int, float], Tuple[int, int]] = {}
        for i in idxs_l:
            key = (int(basis[i].n), round(float(basis[i].zeta), 10))
            if key not in shell_rep or int(basis[i].m) == 0:
                shell_rep[key] = (i, int(basis[i].m))
        # Precompute exact radial overlap matrix between shells of same l
        # Check same-m radial overlap when m=0 is absent (defensive for partial shells)
        shell_by_m: Dict[Tuple[Tuple[int, float], int], int] = {
            ((int(basis[i].n), round(float(basis[i].zeta), 10)), int(basis[i].m)): i
            for i in idxs_l
        }
        rad_ov: Dict[Tuple[Tuple[int, float], Tuple[int, float]], float] = {}
        keys = list(shell_rep.keys())
        for ki in keys:
            for kj in keys:
                if (ki, 0) in shell_by_m and (kj, 0) in shell_by_m:
                    rad_ov[(ki, kj)] = float(S_mat[shell_by_m[(ki, 0)], shell_by_m[(kj, 0)]])
                else:
                    s_vals = [
                        float(S_mat[shell_by_m[(ki, m)], shell_by_m[(kj, m)]])
                        for m in range(-l_q, l_q + 1)
                        if (ki, m) in shell_by_m and (kj, m) in shell_by_m
                    ]
                    rad_ov[(ki, kj)] = float(np.mean(s_vals)) if s_vals else 0.0

        for i in idxs_l:
            ki = (int(basis[i].n), round(float(basis[i].zeta), 10))
            mi = m_pos[int(basis[i].m)]
            for j in idxs_l:
                kj = (int(basis[j].n), round(float(basis[j].zeta), 10))
                mj = m_pos[int(basis[j].m)]
                s_rad = rad_ov[(ki, kj)]
                if s_rad == 0.0:
                    continue
                for c in range(3):
                    L_ao[c, i, j] = s_rad * L_mats[c][mi, mj]

    # Enforce strict Hermiticity / purely imaginary antisymmetry
    for c in range(3):
        L_ao[c] = 1j * 0.5 * (L_ao[c].imag - L_ao[c].imag.T)
    return L_ao


# ---------------------------------------------------------------------------
# 2. Exact One-Center Breit–Pauli 1e & Atomic Mean-Field SOMF (AMFI)
# ---------------------------------------------------------------------------


def _contiguous_shell_ranges(mol: Any, l_filter: Optional[Sequence[int]] = None) -> List[Tuple[int, int]]:
    allowed = None if l_filter is None else {int(x) for x in l_filter}
    target = [
        s
        for s in range(int(mol.nbas))
        if int(mol.bas_angular(s)) >= 1
        and (allowed is None or int(mol.bas_angular(s)) in allowed)
    ]
    ranges: List[Tuple[int, int]] = []
    for s in target:
        if ranges and ranges[-1][1] == s:
            ranges[-1] = (ranges[-1][0], s + 1)
        else:
            ranges.append((s, s + 1))
    return ranges


def _sphericalize_atomic_density(dm_sym: np.ndarray, basis: Sequence[Any]) -> np.ndarray:
    """Average an atomic AO density over magnetic sublevels ``m`` per ``(n1, n2, l)`` block.

    Guarantees exact ``SO(3)`` rotational invariance of the one-center atomic mean-field
    (AMFI) Breit–Pauli screening operator regardless of which root of a degenerate
    multiplet was returned by the spin-free CI solver (Heß et al. 1996, Neese 2005).
    """
    n_ao = int(dm_sym.shape[0])
    out = np.zeros((n_ao, n_ao), dtype=float)
    shells: Dict[Tuple[int, int, float], Dict[int, int]] = {}
    for i, f in enumerate(basis):
        key = (int(f.n), int(f.l), round(float(f.zeta), 10))
        shells.setdefault(key, {})[int(f.m)] = i
    keys = list(shells.keys())
    for k1 in keys:
        l1 = k1[1]
        m1_map = shells[k1]
        for k2 in keys:
            if k2[1] != l1:
                continue
            m2_map = shells[k2]
            common_m = [m for m in range(-l1, l1 + 1) if m in m1_map and m in m2_map]
            if not common_m:
                continue
            avg_val = float(np.mean([dm_sym[m1_map[m], m2_map[m]] for m in common_m]))
            for m in common_m:
                out[m1_map[m], m2_map[m]] = avg_val
    return 0.5 * (out + out.T)


def build_atomic_breit_pauli_so_ao(
    atom_basis_list: Sequence[Any],
    z_nuc: float,
    dm1_atom_ao: Optional[np.ndarray],
    *,
    mode: str = "qdpt_somf",
    n_prim_1e: int = 6,
    n_prim_2e: int = 4,
    l_filter: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Compute exact one-center Breit–Pauli 1e or SOMF (1e + 2e SSO/SOO) AO matrices.

    Returns complex Hermitian ``h_so_ao`` of shape ``(3, n_ao, n_ao)`` in Hartrees,
    representing the spatial vector operator ``h_SO`` in ``H_SO = sum_i h_SO(i) . s(i)``.

    Exact ``libcint`` sign convention verified against NIST ASD C ``2p^2``, O ``2p^4``,
    and Ni ``3d^8``:
        h_somf_py = int1e_pnucxp + J_so - 1.5 * (K1_so + K2_so),   K2_so = -K1_so^T
        h_so_ao   = (alpha^2 / 2) * (+i) * h_somf_ao
    """
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals

    m = str(mode).strip().lower()
    if m not in ("qdpt_somf", "qdpt_1e"):
        raise ValueError(f"Unsupported SOC mode {mode!r}; expected 'qdpt_somf' or 'qdpt_1e'.")
    n_ao = len(atom_basis_list)
    if n_ao == 0 or not any(int(f.l) >= 1 for f in atom_basis_list):
        return np.zeros((3, n_ao, n_ao), dtype=complex)

    # 1e nuclear Breit–Pauli spin-orbit integral
    _, ctx_1e = sto_ng_ao_integrals(
        [(float(z_nuc), (0.0, 0.0, 0.0), list(atom_basis_list))],
        n_prim=int(n_prim_1e),
        build_eri=False,
        return_pyscf_context=True,
    )
    mol_1e = ctx_1e.mol
    ao_map_1e = ctx_1e.ao_map
    h1_py = np.asarray(mol_1e.intor("int1e_pnucxp"), dtype=float)
    h_real_ao = np.array([ao_map_1e.T @ h1_py[c] @ ao_map_1e for c in range(3)], dtype=float)

    # 2e atomic mean-field screening (SSO + SOO)
    if m == "qdpt_somf" and dm1_atom_ao is not None:
        dm_sym = 0.5 * (
            np.asarray(dm1_atom_ao, dtype=float) + np.asarray(dm1_atom_ao, dtype=float).T
        )
        dm_sym = _sphericalize_atomic_density(dm_sym, atom_basis_list)
        if int(n_prim_2e) == int(n_prim_1e):
            mol_2e = mol_1e
            ao_map_2e = ao_map_1e
        else:
            _, ctx_2e = sto_ng_ao_integrals(
                [(float(z_nuc), (0.0, 0.0, 0.0), list(atom_basis_list))],
                n_prim=int(n_prim_2e),
                build_eri=False,
                return_pyscf_context=True,
            )
            mol_2e = ctx_2e.mol
            ao_map_2e = ctx_2e.ao_map

        nao_py = int(mol_2e.nao)
        nbas = int(mol_2e.nbas)
        ao_loc = mol_2e.ao_loc_nr()
        D_py = ao_map_2e @ dm_sym @ ao_map_2e.T
        D_py = 0.5 * (D_py + D_py.T)

        ranges = _contiguous_shell_ranges(mol_2e, l_filter=l_filter)
        vj = np.zeros((3, nao_py, nao_py), dtype=float)
        vk1 = np.zeros((3, nao_py, nao_py), dtype=float)
        for i0, i1 in ranges:
            p0, p1 = int(ao_loc[i0]), int(ao_loc[i1])
            for j0, j1 in ranges:
                q0, q1 = int(ao_loc[j0]), int(ao_loc[j1])
                j_script = "a2ij,lk->ij" if (i0 == j0 and i1 == j1) else "s1,lk->ij"
                vj[:, p0:p1, q0:q1] = scf_jk.get_jk(
                    mol_2e,
                    D_py,
                    scripts=j_script,
                    intor="int2e_p1vxp1_sph",
                    comp=3,
                    shls_slice=(i0, i1, j0, j1, 0, nbas, 0, nbas),
                )
                vk1[:, p0:p1, q0:q1] = scf_jk.get_jk(
                    mol_2e,
                    D_py,
                    scripts="s1,jk->il",
                    intor="int2e_p1vxp1_sph",
                    comp=3,
                    shls_slice=(i0, i1, 0, nbas, 0, nbas, j0, j1),
                )
        vk2 = -vk1.transpose(0, 2, 1)
        h2_py = vj - 1.5 * (vk1 + vk2)
        for c in range(3):
            h_real_ao[c] += ao_map_2e.T @ h2_py[c] @ ao_map_2e

    prefac = 0.5 * (ALPHA_FS ** 2)
    h_so_ao = np.zeros((3, n_ao, n_ao), dtype=complex)
    for c in range(3):
        h_asym = 0.5 * (h_real_ao[c] - h_real_ao[c].T)
        h_so_ao[c] = (1j * prefac) * h_asym
    return h_so_ao


def build_molecular_amfi_so_ao(
    active_bases: Sequence[Sequence[Any]],
    active_z: Sequence[float],
    dm1_ao_bare: Optional[np.ndarray],
    total_nao: int,
    *,
    mode: str = "qdpt_somf",
    n_prim_1e: int = 6,
    n_prim_2e: int = 4,
    l_filter: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Assemble block-diagonal atomic mean-field (AMFI) Breit–Pauli SO matrices."""
    n_tot = int(total_nao)
    h_so = np.zeros((3, n_tot, n_tot), dtype=complex)
    offset = 0
    for b_atom, z_a in zip(active_bases, active_z):
        n_a = len(b_atom)
        sl = slice(offset, offset + n_a)
        dm_a = None
        if dm1_ao_bare is not None and dm1_ao_bare.shape[0] >= offset + n_a:
            dm_a = np.asarray(dm1_ao_bare[sl, sl], dtype=float)
        h_a = build_atomic_breit_pauli_so_ao(
            b_atom,
            float(z_a),
            dm_a,
            mode=mode,
            n_prim_1e=n_prim_1e,
            n_prim_2e=n_prim_2e,
            l_filter=l_filter,
        )
        h_so[:, sl, sl] = h_a
        offset += n_a
    return h_so


# ---------------------------------------------------------------------------
# 3. Exact Spin-Transition 1-RDMs (Full CAS & Restricted Bitmask CI)
# ---------------------------------------------------------------------------


def fci_trans_rdm1_same(
    ci_bra: np.ndarray,
    ci_ket: np.ndarray,
    norb: int,
    nelec: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(gamma_a, gamma_b)`` with ``gamma[p, q] = <bra | c^+_p c_q | ket>``.

    Transposes PySCF ``fci.direct_spin1.trans_rdm1s`` output, which stores
    ``dm1[q, p] = <bra | c^+_p c_q | ket>``.
    """
    ga_t, gb_t = fci.direct_spin1.trans_rdm1s(ci_bra, ci_ket, int(norb), (int(nelec[0]), int(nelec[1])))
    return np.asarray(ga_t, dtype=float).T.copy(), np.asarray(gb_t, dtype=float).T.copy()


def fci_trans_rdm1_ab(
    ci_bra: np.ndarray,
    ci_ket: np.ndarray,
    norb: int,
    nelec_ket: Tuple[int, int],
) -> np.ndarray:
    """Return ``gamma_ab[p, q] = <bra(na+1, nb-1) | a^+_{p,a} a_{q,b} | ket(na, nb)>``.

    Note PySCF ``cistring`` column order:
    - ``gen_cre_str_index`` entry is ``(orb_p, 0, addr_dst, sign)`` (``p`` is col 0).
    - ``gen_des_str_index`` entry is ``(0, orb_q, addr_dst, sign)`` (``q`` is col 1).
    """
    na, nb = int(nelec_ket[0]), int(nelec_ket[1])
    norb_i = int(norb)
    if na + 1 > norb_i or nb - 1 < 0:
        return np.zeros((norb_i, norb_i), dtype=float)
    nstra_bra = math.comb(norb_i, na + 1)
    nstrb_bra = math.comb(norb_i, nb - 1)
    nstra_ket = math.comb(norb_i, na)
    nstrb_ket = math.comb(norb_i, nb)
    cb = np.asarray(ci_bra, dtype=float).reshape(nstra_bra, nstrb_bra)
    ck = np.asarray(ci_ket, dtype=float).reshape(nstra_ket, nstrb_ket)

    cre_a = cistring.gen_cre_str_index(range(norb_i), na)
    des_b = cistring.gen_des_str_index(range(norb_i), nb)
    phase = -1.0 if (na & 1) else 1.0

    A = np.zeros((norb_i, nstra_ket, nstrb_bra), dtype=float)
    for ik in range(nstra_ket):
        for p, _, ib, sgn in cre_a[ik]:
            A[int(p), ik, :] += float(sgn) * cb[int(ib), :]
    B = np.zeros((norb_i, nstra_ket, nstrb_bra), dtype=float)
    for jk in range(nstrb_ket):
        for _, q, jb, sgn in des_b[jk]:
            B[int(q), :, int(jb)] += float(sgn) * ck[:, jk]
    return phase * np.einsum("pik,qik->pq", A, B)


def _bit_positions(mask: int) -> Tuple[int, ...]:
    out: List[int] = []
    m = int(mask)
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return tuple(out)


def _single_exc_sign(state: int, p_ann: int, q_cre: int) -> float:
    lo = p_ann if p_ann < q_cre else q_cre
    hi = q_cre if q_cre > p_ann else p_ann
    mask_between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    return -1.0 if ((state & mask_between).bit_count() & 1) else 1.0


def restricted_trans_rdm1_same(
    ci_bra: np.ndarray,
    ci_ket: np.ndarray,
    dets_a: np.ndarray,
    dets_b: np.ndarray,
    norb: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(gamma_a, gamma_b)`` with ``gamma[p, q] = <bra | c^+_p c_q | ket>`` on bitmasks."""
    norb_i = int(norb)
    cb = np.asarray(ci_bra, dtype=float).ravel()
    ck = np.asarray(ci_ket, dtype=float).ravel()
    da = [int(x) for x in dets_a]
    db = [int(x) for x in dets_b]
    det_to_idx: Dict[Tuple[int, int], int] = {(da[i], db[i]): i for i in range(len(da))}
    full_mask = (1 << norb_i) - 1

    ga = np.zeros((norb_i, norb_i), dtype=float)
    gb = np.zeros((norb_i, norb_i), dtype=float)
    for k in range(len(da)):
        ck_v = float(ck[k])
        if abs(ck_v) < 1.0e-18:
            continue
        sa = da[k]
        sb = db[k]
        cb_diag = float(cb[k])
        if abs(cb_diag) >= 1.0e-18:
            w = cb_diag * ck_v
            for p in _bit_positions(sa):
                ga[p, p] += w
            for p in _bit_positions(sb):
                gb[p, p] += w
        # Alpha single excitations: c^+_p c_q |sa, sb>
        for q in _bit_positions(sa):
            sa_rm = sa ^ (1 << q)
            for p in _bit_positions(full_mask ^ sa):
                j = det_to_idx.get((sa_rm | (1 << p), sb))
                if j is not None:
                    ga[p, q] += float(cb[j]) * ck_v * _single_exc_sign(sa, q, p)
        # Beta single excitations
        for q in _bit_positions(sb):
            sb_rm = sb ^ (1 << q)
            for p in _bit_positions(full_mask ^ sb):
                j = det_to_idx.get((sa, sb_rm | (1 << p)))
                if j is not None:
                    gb[p, q] += float(cb[j]) * ck_v * _single_exc_sign(sb, q, p)
    return ga, gb


def restricted_trans_rdm1_ab(
    ci_bra: np.ndarray,
    dets_a_bra: np.ndarray,
    dets_b_bra: np.ndarray,
    ci_ket: np.ndarray,
    dets_a_ket: np.ndarray,
    dets_b_ket: np.ndarray,
    norb: int,
) -> np.ndarray:
    """Return ``gamma_ab[p, q] = <bra | a^+_{p,a} a_{q,b} | ket>`` on bitmask determinants."""
    norb_i = int(norb)
    cb = np.asarray(ci_bra, dtype=float).ravel()
    ck = np.asarray(ci_ket, dtype=float).ravel()
    dab = [int(x) for x in dets_a_bra]
    dbb = [int(x) for x in dets_b_bra]
    dak = [int(x) for x in dets_a_ket]
    dbk = [int(x) for x in dets_b_ket]
    if not dak or not dab:
        return np.zeros((norb_i, norb_i), dtype=float)
    na_ket = int(dak[0]).bit_count()
    phase = -1.0 if (na_ket & 1) else 1.0
    bra_idx: Dict[Tuple[int, int], int] = {(dab[i], dbb[i]): i for i in range(len(dab))}
    full_mask = (1 << norb_i) - 1

    gab = np.zeros((norb_i, norb_i), dtype=float)
    for k in range(len(dak)):
        ck_v = float(ck[k])
        if abs(ck_v) < 1.0e-18:
            continue
        sa = dak[k]
        sb = dbk[k]
        for q in _bit_positions(sb):
            sb_dst = sb ^ (1 << q)
            par_b = (sb & ((1 << q) - 1)).bit_count()
            for p in _bit_positions(full_mask ^ sa):
                j = bra_idx.get((sa | (1 << p), sb_dst))
                if j is None:
                    continue
                par_a = (sa & ((1 << p) - 1)).bit_count()
                sgn = phase * (-1.0 if ((par_a + par_b) & 1) else 1.0)
                gab[p, q] += float(cb[j]) * ck_v * sgn
    return gab


# ---------------------------------------------------------------------------
# 4. QDPT-SOC State-Interaction Solver
# ---------------------------------------------------------------------------


def _select_spin_sectors(
    nelec_act: Tuple[int, int],
    nact: int,
    *,
    include_delta_ms: bool,
    is_spin_sym: bool,
) -> List[Tuple[int, int]]:
    na0, nb0 = int(nelec_act[0]), int(nelec_act[1])
    n_e = na0 + nb0
    if not include_delta_ms:
        return [(na0, nb0)]
    if is_spin_sym:
        ms2_max = max(abs(na0 - nb0), 2 if (n_e % 2 == 0) else 1)
        sectors: List[Tuple[int, int]] = []
        for ms2 in range(ms2_max, -ms2_max - 1, -2):
            if (n_e + ms2) % 2 != 0:
                continue
            na = (n_e + ms2) // 2
            nb = (n_e - ms2) // 2
            if 0 <= na <= nact and 0 <= nb <= nact:
                sectors.append((na, nb))
        return sectors if sectors else [(na0, nb0)]
    # Spin-split Level S1 Hamiltonian: ground sector + Delta M_S = +/-1
    out: List[Tuple[int, int]] = []
    for dms in (0, 1, -1):
        na = na0 + dms
        nb = nb0 - dms
        if 0 <= na <= nact and 0 <= nb <= nact:
            out.append((na, nb))
    return out


def _group_levels_cm(evals_ha: np.ndarray, tol_cm: float = 1.0e-2) -> List[Dict[str, Any]]:
    e0 = float(evals_ha[0])
    levels: List[Dict[str, Any]] = []
    for ev in evals_ha:
        ev_f = float(ev)
        rel_cm = (ev_f - e0) * HA_TO_CM
        if levels and abs(rel_cm - levels[-1]["energy_cm"]) <= tol_cm:
            levels[-1]["degeneracy"] += 1
        else:
            levels.append(
                {
                    "energy_cm": float(rel_cm),
                    "energy_ha": ev_f,
                    "degeneracy": 1,
                }
            )
    return levels


def solve_qdpt_soc(
    h1a: np.ndarray,
    h1b: np.ndarray,
    eri_mo: np.ndarray,
    Ca: np.ndarray,
    nelec_act: Tuple[int, int],
    h_so_ao: np.ndarray,
    L_ao_by_atom: Mapping[str, np.ndarray],
    *,
    mode: str = "qdpt_somf",
    nroots: int = 16,
    include_delta_ms: bool = True,
    quantization_axis: Optional[Sequence[float]] = None,
    ci_solver_config: Optional[Mapping[str, Any]] = None,
    deg_tol_ha: float = 1.0e-7,
    ecore: float = 0.0,
) -> Dict[str, Any]:
    """Run first-principles QDPT-SOC state interaction and return orbital/total moments."""
    from phatpsy.valence_config_ci import (
        enumerate_restricted_determinants,
        solve_restricted_ci,
    )

    m = str(mode).strip().lower()
    model_lbl = _orbital_model_label(m)
    n_hat = _normalize_axis(quantization_axis)

    h1a_m = 0.5 * (np.asarray(h1a, dtype=float) + np.asarray(h1a, dtype=float).T)
    h1b_m = 0.5 * (np.asarray(h1b, dtype=float) + np.asarray(h1b, dtype=float).T)
    eri = np.asarray(eri_mo, dtype=float)
    Ca_m = np.asarray(Ca, dtype=float)
    nact = int(Ca_m.shape[1])
    na0, nb0 = int(nelec_act[0]), int(nelec_act[1])
    atom_ids = list(L_ao_by_atom.keys())

    if nact == 0 or (na0 + nb0) == 0:
        return {
            "mode": m,
            "orbital_moment_model": model_lbl,
            "total_moment_gate_status": "evaluated",
            "quantization_axis": n_hat.tolist(),
            "n_spin_free_states": 1,
            "sectors": [[na0, nb0]],
            "ground_energy_ha": float(ecore),
            "spin_free_min_energy_ha": float(ecore),
            "soc_energy_lowering_ha": 0.0,
            "ground_degeneracy": 1,
            "hermiticity_err": 0.0,
            "levels_cm": [{"energy_cm": 0.0, "energy_ha": float(ecore), "degeneracy": 1}],
            "total_L_vector": [0.0, 0.0, 0.0],
            "total_S_vector": [0.0, 0.0, 0.0],
            "mu_spin_so": 0.0,
            "mu_orbital_total": 0.0,
            "mu_total_so": 0.0,
            "per_atom": {
                str(aid): {
                    "L_vector": [0.0, 0.0, 0.0],
                    "mu_orbital": 0.0,
                    "mu_orbital_multiplet_avg": 0.0,
                }
                for aid in atom_ids
            },
        }

    # Transform SO and angular momentum operators to active MO basis
    h_so_mo = np.array([Ca_m.T @ np.asarray(h_so_ao[c], dtype=complex) @ Ca_m for c in range(3)])
    for c in range(3):
        h_so_mo[c] = 0.5 * (h_so_mo[c] + h_so_mo[c].conj().T)
    L_mo_by_atom: Dict[str, np.ndarray] = {}
    for aid, L_ao in L_ao_by_atom.items():
        Lm = np.array([Ca_m.T @ np.asarray(L_ao[c], dtype=complex) @ Ca_m for c in range(3)])
        for c in range(3):
            Lm[c] = 0.5 * (Lm[c] + Lm[c].conj().T)
        L_mo_by_atom[str(aid)] = Lm

    is_spin_sym = float(np.max(np.abs(h1a_m - h1b_m))) <= 1.0e-12
    sectors = _select_spin_sectors(
        (na0, nb0), nact, include_delta_ms=bool(include_delta_ms), is_spin_sym=is_spin_sym
    )

    use_restricted = bool(
        ci_solver_config is not None
        and str(ci_solver_config.get("mode", "cas")).strip().lower() == "restricted_config"
    )

    # Solve spin-free roots in each sector
    # Each entry: dict(energy, na, nb, civec, dets_a=None, dets_b=None)
    sf_states: List[Dict[str, Any]] = []
    used_sectors: List[List[int]] = []
    for na, nb in sectors:
        if use_restricted:
            assert ci_solver_config is not None
            try:
                rc_solver = ci_solver_config.get("solver")
                if rc_solver is not None:
                    ek = getattr(rc_solver, "enum_kwargs", {})
                    dets_a, dets_b = enumerate_restricted_determinants(
                        nact,
                        (na, nb),
                        rc_solver.orb_atom,
                        rc_solver.orb_shell,
                        int(rc_solver.n_atoms),
                        inactive_shell_counts=ek.get("inactive_shell_counts"),
                        nominal_active_electrons=ek.get("nominal_active_electrons"),
                        max_charge_transfer=ek.get("max_charge_transfer", 1),
                        max_d_holes=ek.get("max_d_holes"),
                        per_atom_allowed_configs=ek.get("per_atom_allowed_configs"),
                        is_3d_metal=ek.get("is_3d_metal"),
                        enforce_spin_complete=bool(ek.get("enforce_spin_complete", True)),
                        allow_large=bool(ek.get("allow_large", False)),
                    )
                else:
                    dets_a, dets_b = enumerate_restricted_determinants(
                        nact,
                        (na, nb),
                        ci_solver_config["orb_atom"],
                        ci_solver_config["orb_shell"],
                        int(ci_solver_config["n_atoms"]),
                        inactive_shell_counts=ci_solver_config.get("inactive_shell_counts"),
                        nominal_active_electrons=ci_solver_config.get("nominal_active_electrons"),
                        max_charge_transfer=ci_solver_config.get("max_charge_transfer", 1),
                        max_d_holes=ci_solver_config.get("max_d_holes"),
                        per_atom_allowed_configs=ci_solver_config.get("per_atom_allowed_configs"),
                        is_3d_metal=ci_solver_config.get("is_3d_metal"),
                        enforce_spin_complete=bool(ci_solver_config.get("enforce_spin_complete", True)),
                        allow_large=bool(ci_solver_config.get("allow_large", False)),
                    )
            except ValueError:
                if (na, nb) == (na0, nb0):
                    raise
                continue
            k_sec = min(max(1, int(nroots)), int(dets_a.shape[0]))
            res_r = solve_restricted_ci(
                h1a_m,
                h1b_m,
                eri,
                dets_a,
                dets_b,
                nact,
                ecore=float(ecore),
                return_rdm2=False,
                nroots=k_sec,
            )
            es_sec = res_r.get("evals_nroots", [float(res_r["energy"])])
            cs_sec = res_r.get("civecs_nroots", [res_r["civec"]])
            for e_i, c_i in zip(es_sec, cs_sec):
                sf_states.append(
                    {
                        "energy": float(e_i),
                        "na": na,
                        "nb": nb,
                        "civec": np.asarray(c_i, dtype=float),
                        "dets_a": dets_a,
                        "dets_b": dets_b,
                    }
                )
            used_sectors.append([na, nb])
        else:
            n_det = math.comb(nact, na) * math.comb(nact, nb)
            if n_det <= 0:
                continue
            k_sec = min(max(1, int(nroots)), n_det)
            if is_spin_sym:
                es_sec, cs_sec = fci.direct_spin1.kernel(
                    h1a_m,
                    eri,
                    nact,
                    (na, nb),
                    ecore=float(ecore),
                    nroots=k_sec,
                    max_space=max(30, k_sec + 12),
                )
            else:
                es_sec, cs_sec = fci.direct_uhf.kernel(
                    (h1a_m, h1b_m),
                    (eri, eri, eri),
                    nact,
                    (na, nb),
                    ecore=float(ecore),
                    nroots=k_sec,
                    max_space=max(30, k_sec + 12),
                )
            if k_sec == 1 and np.ndim(es_sec) == 0:
                es_list = [float(es_sec)]
                cs_list = [np.asarray(cs_sec, dtype=float)]
            else:
                es_list = [float(x) for x in es_sec]
                cs_list = [np.asarray(x, dtype=float) for x in cs_sec]
            for e_i, c_i in zip(es_list, cs_list):
                sf_states.append(
                    {
                        "energy": float(e_i),
                        "na": na,
                        "nb": nb,
                        "civec": c_i,
                        "dets_a": None,
                        "dets_b": None,
                    }
                )
            used_sectors.append([na, nb])

    n_st = len(sf_states)
    H_qdpt = np.zeros((n_st, n_st), dtype=complex)
    S_plus = np.zeros((n_st, n_st), dtype=complex)
    S_z = np.zeros((n_st, n_st), dtype=complex)
    L_state_by_atom: Dict[str, np.ndarray] = {
        str(aid): np.zeros((3, n_st, n_st), dtype=complex) for aid in atom_ids
    }
    h_minus = 0.5 * (h_so_mo[0] - 1j * h_so_mo[1])

    for I in range(n_st):
        stI = sf_states[I]
        naI, nbI = stI["na"], stI["nb"]
        H_qdpt[I, I] += stI["energy"]
        S_z[I, I] = 0.5 * float(naI - nbI)
        for J in range(I, n_st):
            stJ = sf_states[J]
            naJ, nbJ = stJ["na"], stJ["nb"]
            if naI == naJ and nbI == nbJ:
                if use_restricted:
                    ga, gb = restricted_trans_rdm1_same(
                        stI["civec"], stJ["civec"], stI["dets_a"], stI["dets_b"], nact
                    )
                else:
                    ga, gb = fci_trans_rdm1_same(
                        stI["civec"], stJ["civec"], nact, (naI, nbI)
                    )
                v_so = 0.5 * np.sum(h_so_mo[2] * (ga - gb))
                H_qdpt[I, J] += v_so
                if J != I:
                    H_qdpt[J, I] += np.conj(v_so)
                g_tot = ga + gb
                for aid in atom_ids:
                    Lm = L_mo_by_atom[str(aid)]
                    for c in range(3):
                        lv = np.sum(Lm[c] * g_tot)
                        L_state_by_atom[str(aid)][c, I, J] += lv
                        if J != I:
                            L_state_by_atom[str(aid)][c, J, I] += np.conj(lv)
            elif naI == naJ + 1 and nbI == nbJ - 1:
                if use_restricted:
                    gab = restricted_trans_rdm1_ab(
                        stI["civec"],
                        stI["dets_a"],
                        stI["dets_b"],
                        stJ["civec"],
                        stJ["dets_a"],
                        stJ["dets_b"],
                        nact,
                    )
                else:
                    gab = fci_trans_rdm1_ab(stI["civec"], stJ["civec"], nact, (naJ, nbJ))
                v_so = np.sum(h_minus * gab)
                H_qdpt[I, J] += v_so
                H_qdpt[J, I] += np.conj(v_so)
                S_plus[I, J] += float(np.trace(gab))
            elif naI == naJ - 1 and nbI == nbJ + 1:
                if use_restricted:
                    gab_ji = restricted_trans_rdm1_ab(
                        stJ["civec"],
                        stJ["dets_a"],
                        stJ["dets_b"],
                        stI["civec"],
                        stI["dets_a"],
                        stI["dets_b"],
                        nact,
                    )
                else:
                    gab_ji = fci_trans_rdm1_ab(stJ["civec"], stI["civec"], nact, (naI, nbI))
                v_so = np.sum(h_minus * gab_ji)
                H_qdpt[J, I] += v_so
                H_qdpt[I, J] += np.conj(v_so)
                S_plus[J, I] += float(np.trace(gab_ji))

    herm_err = float(np.max(np.abs(H_qdpt - H_qdpt.conj().T)))
    H_qdpt_h = 0.5 * (H_qdpt + H_qdpt.conj().T)
    evals, evecs = np.linalg.eigh(H_qdpt_h)

    S_minus = S_plus.conj().T
    S_x = 0.5 * (S_plus + S_minus)
    S_y = -0.5j * (S_plus - S_minus)
    S_ops = (S_x, S_y, S_z)

    L_tot_ops = np.zeros((3, n_st, n_st), dtype=complex)
    for aid in atom_ids:
        L_tot_ops += L_state_by_atom[str(aid)]

    # Ground-state (or degenerate ground-multiplet) canonical magnetization-axis resolution
    rel_ha = evals - evals[0]
    g_idx = np.where(rel_ha <= float(deg_tol_ha))[0]
    if g_idx.size == 0:
        g_idx = np.array([0], dtype=int)
    V0 = evecs[:, g_idx]
    dim0 = int(V0.shape[1])

    L_n_op = n_hat[0] * L_tot_ops[0] + n_hat[1] * L_tot_ops[1] + n_hat[2] * L_tot_ops[2]
    S_n_op = n_hat[0] * S_ops[0] + n_hat[1] * S_ops[1] + n_hat[2] * S_ops[2]
    mu_n_0 = V0.conj().T @ (2.0 * S_n_op + L_n_op) @ V0
    mu_n_0 = 0.5 * (mu_n_0 + mu_n_0.conj().T)
    _, u_mu = np.linalg.eigh(mu_n_0)
    pick_col = -1 if na0 >= nb0 else 0
    v_gs = V0 @ u_mu[:, pick_col]

    S_vec = [float(np.real(v_gs.conj() @ S_ops[c] @ v_gs)) for c in range(3)]
    L_tot_vec = [float(np.real(v_gs.conj() @ L_tot_ops[c] @ v_gs)) for c in range(3)]

    per_atom: Dict[str, Dict[str, Any]] = {}
    mu_l_tot = 0.0
    for aid in atom_ids:
        Ls = L_state_by_atom[str(aid)]
        lv = [float(np.real(v_gs.conj() @ Ls[c] @ v_gs)) for c in range(3)]
        mu_l_a = float(np.dot(lv, n_hat))
        Ls_n = n_hat[0] * Ls[0] + n_hat[1] * Ls[1] + n_hat[2] * Ls[2]
        mu_l_avg = float(np.real(np.trace(V0.conj().T @ Ls_n @ V0))) / float(dim0)
        per_atom[str(aid)] = {
            "L_vector": lv,
            "mu_orbital": mu_l_a,
            "mu_orbital_multiplet_avg": mu_l_avg,
        }
        mu_l_tot += mu_l_a

    mu_s_so = float(2.0 * np.dot(S_vec, n_hat))
    mu_tot_so = mu_s_so + mu_l_tot
    e_sf_min = float(min(s["energy"] for s in sf_states))
    e_so_gs = float(evals[0])

    return {
        "mode": m,
        "orbital_moment_model": model_lbl,
        "total_moment_gate_status": "evaluated",
        "quantization_axis": n_hat.tolist(),
        "n_spin_free_states": int(n_st),
        "sectors": used_sectors,
        "ground_energy_ha": e_so_gs,
        "spin_free_min_energy_ha": e_sf_min,
        "soc_energy_lowering_ha": float(e_so_gs - e_sf_min),
        "ground_degeneracy": dim0,
        "hermiticity_err": herm_err,
        "levels_cm": _group_levels_cm(evals),
        "total_L_vector": L_tot_vec,
        "total_S_vector": S_vec,
        "mu_spin_so": mu_s_so,
        "mu_orbital_total": mu_l_tot,
        "mu_total_so": mu_tot_so,
        "per_atom": per_atom,
    }


# ---------------------------------------------------------------------------
# 5. Standalone NIST ASD Atomic Ni ^3F_{4,3,2} Fine-Structure Oracle
# ---------------------------------------------------------------------------


def evaluate_atomic_ni_3f_oracle(
    basis_name: str = "DZ",
    *,
    mode: str = "qdpt_somf",
    n_prim_1e: int = 6,
    n_prim_2e: int = 4,
) -> Dict[str, Any]:
    """Evaluate isolated Ni ``3d^8 4s^2`` (45-state ``CAS(8e,5o)``) QDPT-SOC vs NIST ASD."""
    from phatpsy.embedding import spherical_atomic_rhf_orbitals
    from phatpsy.localized_vb import atom_basis
    from phatpsy.multicenter_integrals import sto_ng_ao_integrals
    from phatpsy.valence_config_ci import _spherical_tm_valence_orbitals

    b = atom_basis((0.0, 0.0, 0.0), "Ni", str(basis_name))
    ints, _ = sto_ng_ao_integrals(
        [(28.0, (0.0, 0.0, 0.0), b)],
        n_prim=int(n_prim_1e),
        build_eri=True,
        return_pyscf_context=True,
    )
    C_core = spherical_atomic_rhf_orbitals(
        28.0,
        b,
        shell_occs_by_l={0: [2, 2, 2, 2], 1: [2, 2], 2: [1.6]},
        return_occs={0: 3, 1: 2, 2: 0},
    )
    C_val = _spherical_tm_valence_orbitals(28.0, b, 9)
    C_d_raw = C_val[:, :5]
    C_s_raw = C_val[:, 5:6]

    # Orthonormalize (C_core, C_s, C_d) in the exact STO-kG overlap metric ints.S
    def _s_orth(C: np.ndarray, S: np.ndarray) -> np.ndarray:
        G = 0.5 * (C.T @ S @ C + (C.T @ S @ C).T)
        w, v = np.linalg.eigh(G)
        return C @ ((v * (w ** -0.5)[None, :]) @ v.T)

    C_core_o = _s_orth(C_core, ints.S)
    D_c = C_core_o @ C_core_o.T
    C_s_o = _s_orth(C_s_raw - D_c @ (ints.S @ C_s_raw), ints.S)
    C_inact = np.hstack([C_core_o, C_s_o])
    D_inact = 2.0 * (C_inact @ C_inact.T)
    C_d_proj = C_d_raw - 0.5 * D_inact @ (ints.S @ C_d_raw)
    C_d = _s_orth(C_d_proj, ints.S)
    D_tot = D_inact + 1.6 * (C_d @ C_d.T)

    J_i = np.einsum("pqrs,rs->pq", ints.eri, D_inact)
    K_i = np.einsum("prqs,rs->pq", ints.eri, D_inact)
    h1_eff = C_d.T @ (ints.h + J_i - 0.5 * K_i) @ C_d
    eri_mo = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, C_d, C_d, C_d, C_d, optimize=True)

    h_so_ao = build_atomic_breit_pauli_so_ao(
        b,
        28.0,
        D_tot,
        mode=mode,
        n_prim_1e=n_prim_1e,
        n_prim_2e=n_prim_2e,
        l_filter=(2,),
    )
    L_ao = build_one_center_angular_momentum_ao(b, ints.S)
    soc = solve_qdpt_soc(
        h1_eff,
        h1_eff,
        eri_mo,
        C_d,
        (5, 3),
        h_so_ao,
        {"Ni1": L_ao},
        mode=mode,
        nroots=25,
        include_delta_ms=True,
        quantization_axis=[0.0, 0.0, 1.0],
        deg_tol_ha=1.0e-7,
    )
    # Extract effective xi_3d from the 3d subblock of h_so_mo
    h_so_d = C_d.T @ h_so_ao[2] @ C_d
    eig_d = np.linalg.eigvalsh(h_so_d)
    xi_3d_cm = float(np.max(np.abs(eig_d)) / 2.0) * HA_TO_CM

    levels = soc["levels_cm"]
    e_3f4 = levels[0]["energy_cm"] if len(levels) >= 1 else 0.0
    e_3f3 = levels[1]["energy_cm"] if len(levels) >= 2 else None
    e_3f2 = levels[2]["energy_cm"] if len(levels) >= 3 else None
    lande_ratio = (
        float(e_3f2 / e_3f3) if (e_3f3 is not None and e_3f2 is not None and abs(e_3f3) > 1.0e-6) else None
    )
    return {
        "basis": str(basis_name),
        "mode": str(mode),
        "xi_3d_cm": xi_3d_cm,
        "levels_cm": levels[:6],
        "degeneracies": [int(lv["degeneracy"]) for lv in levels[:3]],
        "e_3f4_cm": float(e_3f4),
        "e_3f3_cm": float(e_3f3) if e_3f3 is not None else None,
        "e_3f2_cm": float(e_3f2) if e_3f2 is not None else None,
        "lande_ratio_3f2_3f3": lande_ratio,
        "nist_oracle_cm": dict(NIST_NI_3F_ORACLE_CM),
        "mu_orbital_mj4": float(soc["per_atom"]["Ni1"]["mu_orbital"]),
        "mu_spin_mj4": float(soc["mu_spin_so"]),
        "mu_total_mj4": float(soc["mu_total_so"]),
        "hermiticity_err": float(soc["hermiticity_err"]),
        "soc_result": soc,
    }
