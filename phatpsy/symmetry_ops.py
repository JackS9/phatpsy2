"""Exact O(3) Condon-Shortley real-STO symmetry transforms and SVD basis projection.

Implements Stage 3 of the spectator-atom equivalence super-cycle (rulings R8 and R3):

* **R8 (Symmetry orbital transforms):** Parent-relative exact ``O(3)`` transformation
  matrices for real spherical-harmonic Slater-type orbitals (``s, p, d, f, ...``) in the
  Fortran/volumetric Condon-Shortley phase convention ``(-1)^|m|`` (matching
  :func:`phatpsy.embedding.real_spherical_harmonics`). Handles translation (identity),
  reflection, inversion, proper rotations ``C_n``, improper rotations ``S_n``, arbitrary
  3D vector axes, and general ``3x3`` ``O(3)`` matrices without wrapping legacy ``SYMOP``
  (which ignores ``GAMMA``). Spatial improper operations (``det(R) = -1``) leave
  collinear spin channels invariant (axial-vector spin); spin reversal is always an
  explicit ``spin_flip=True``.

* **R3 (Basis-mismatch policy):** Default ``basis_mismatch="error"`` raises an explicit
  ``ValueError`` when a super-cycle spectator carries a different basis from its parent.
  Opt-in ``basis_mismatch="project"`` maps occupied orbitals via exact one-center STO
  cross-overlap and thin SVD polar Löwdin orthonormalization (never normal equations),
  preserving exact electron counts and reporting ``min_projection_overlap``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from numpy.polynomial import legendre as npleg

from phatpsy.embedding import real_spherical_harmonics
from phatpsy.two_center_integrals import STO


_SPHERE_QUAD_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], np.ndarray]]] = {}


def validate_o3_matrix(matrix: Any, tol: float = 1.0e-10) -> np.ndarray:
    """Validate and return a finite ``3x3`` orthogonal matrix ``R`` in ``O(3)``."""
    arr = np.asarray(matrix, dtype=float)
    if arr.shape != (3, 3):
        raise ValueError(f"symmetry_matrix must have shape (3, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("symmetry_matrix must contain only finite numbers.")
    orth_err = float(np.linalg.norm(arr.T @ arr - np.eye(3), ord="fro"))
    if orth_err > tol:
        raise ValueError(
            f"symmetry_matrix is not orthogonal: ||R^T R - I||_F = {orth_err:.3e} > {tol:.1e}."
        )
    det_val = float(np.linalg.det(arr))
    if abs(abs(det_val) - 1.0) > tol:
        raise ValueError(
            f"symmetry_matrix must satisfy |det(R)| = 1, got det(R) = {det_val:.12f}."
        )
    return arr.copy()


def _resolve_unit_axis(axis: Union[int, str, Sequence[float], None]) -> np.ndarray:
    """Resolve an axis identifier (int/str mnemonic or 3D vector) into a unit vector."""
    if isinstance(axis, (list, tuple, np.ndarray)):
        vec = np.asarray(axis, dtype=float)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise ValueError(f"3D symmetry_axis must be 3 finite numbers, got {axis!r}.")
        nrm = float(np.linalg.norm(vec))
        if nrm <= 1.0e-12:
            raise ValueError(f"3D symmetry_axis vector must be non-zero, got {axis!r}.")
        return vec / nrm

    from phatpsy.schema import normalize_symmetry_axis

    ax_code = normalize_symmetry_axis(axis)
    if ax_code == 100:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    if ax_code == 10:
        return np.array([0.0, 1.0, 0.0], dtype=float)
    return np.array([0.0, 0.0, 1.0], dtype=float)


def _rodrigues_rotation(u: np.ndarray, angle: float) -> np.ndarray:
    """Proper 3D rotation matrix ``R(u, angle)`` via Rodrigues' formula."""
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=float,
    )
    return np.eye(3, dtype=float) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def symmetry_op_to_matrix(
    op: Union[int, str, None] = None,
    axis: Union[int, str, Sequence[float], None] = None,
    matrix: Optional[Any] = None,
) -> np.ndarray:
    """Construct an exact ``3x3`` Cartesian ``O(3)`` matrix from symmetry descriptors.

    Convention (matching :func:`phatpsy.schema.apply_symmetry_operation`):
    - ``matrix`` supplied directly: validated as ``O(3)`` and returned.
    - ``op`` in ``{None, 0, 1}`` (or ``"identity"``): identity (pure translation).
    - ``op == -2`` (or ``"inversion"``): inversion ``-I_3``.
    - ``op == -1`` (or ``"reflection"``): Householder reflection across the plane normal to ``axis``.
    - ``op == n >= 2`` (or ``"Cn"``): proper rotation ``C_n`` by ``2*pi/n`` about ``axis``.
    - ``op == -n <= -3`` (or ``"Sn"``): improper roto-reflection ``sigma_perp @ C_n``.
    """
    if matrix is not None:
        return validate_o3_matrix(matrix)

    from phatpsy.schema import normalize_symmetry_op

    op_norm = normalize_symmetry_op(op)
    if op_norm is None or op_norm in (0, 1):
        return np.eye(3, dtype=float)
    if op_norm == -2:
        return -np.eye(3, dtype=float)

    u = _resolve_unit_axis(axis)
    H = np.eye(3, dtype=float) - 2.0 * np.outer(u, u)
    if op_norm == -1:
        return H

    nfold = abs(int(op_norm))
    if nfold < 2:
        return np.eye(3, dtype=float)
    angle = 2.0 * math.pi / float(nfold)
    R_rot = _rodrigues_rotation(u, angle)
    if op_norm < -2:
        return H @ R_rot
    return R_rot


def _sphere_quad_for_l(
    l: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
    """Cached exact Gauss-Legendre x trapezoidal quadrature on ``S^2`` for degree ``2l``."""
    if l in _SPHERE_QUAD_CACHE:
        return _SPHERE_QUAD_CACHE[l]
    n_theta = l + 3
    n_phi = 2 * l + 5
    ct, wt = npleg.leggauss(n_theta)
    phi = (2.0 * math.pi / float(n_phi)) * np.arange(n_phi, dtype=float)
    w_phi = 2.0 * math.pi / float(n_phi)
    CT, PHI = np.meshgrid(ct, phi, indexing="ij")
    ST = np.sqrt(np.maximum(0.0, 1.0 - CT * CT))
    W = (wt[:, None] * np.ones((1, n_phi), dtype=float) * w_phi).ravel()
    pts = np.stack(
        [(ST * np.cos(PHI)).ravel(), (ST * np.sin(PHI)).ravel(), CT.ravel()],
        axis=1,
    )
    Y_l = real_spherical_harmonics(pts, l)
    _SPHERE_QUAD_CACHE[l] = (pts, W, Y_l)
    return _SPHERE_QUAD_CACHE[l]


def real_sh_o3_matrix(
    l: int,
    R: np.ndarray,
    m_order: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Exact active ``O(3)`` transformation matrix for Condon-Shortley real harmonics ``S_{l,m}``.

    Satisfies ``sum_m (U(R) c)_m S_{l,m}(r_hat) == sum_m' c_m' S_{l,m'}(R^T r_hat)``.
    Default ``m_order`` is ``[-l, -l+1, ..., +l]``.
    """
    l_int = int(l)
    if l_int < 0:
        raise ValueError(f"Angular momentum l must be >= 0, got {l!r}.")
    R_mat = validate_o3_matrix(R)
    m_list = list(range(-l_int, l_int + 1)) if m_order is None else [int(m) for m in m_order]
    if len(m_list) == 0:
        return np.zeros((0, 0), dtype=float)
    if l_int == 0:
        return np.ones((len(m_list), len(m_list)), dtype=float)

    pts, W, Y_l = _sphere_quad_for_l(l_int)
    # Row vector r_hat^T transformed by R^T is (R^T r_hat)^T = r_hat^T R = pts @ R
    pts_rot = pts @ R_mat
    Y_rot = real_spherical_harmonics(pts_rot, l_int)
    dim = len(m_list)
    U = np.zeros((dim, dim), dtype=float)
    for i, mi in enumerate(m_list):
        wy_i = W * Y_l[(l_int, mi)]
        for j, mj in enumerate(m_list):
            U[i, j] = float(np.dot(wy_i, Y_rot[(l_int, mj)]))
    return U


def sto_basis_o3_matrix(basis: Sequence[STO], R: np.ndarray) -> np.ndarray:
    """Build the exact block-diagonal ``O(3)`` coefficient transform for a one-center STO basis."""
    R_mat = validate_o3_matrix(R)
    n_ao = len(basis)
    if n_ao == 0:
        return np.zeros((0, 0), dtype=float)
    if float(np.linalg.norm(R_mat - np.eye(3), ord="fro")) <= 1.0e-14:
        return np.eye(n_ao, dtype=float)

    shells: Dict[Tuple[int, int, float], List[Tuple[int, int]]] = {}
    for idx, f in enumerate(basis):
        key = (int(f.n), int(f.l), round(float(f.zeta), 10))
        shells.setdefault(key, []).append((idx, int(f.m)))

    U_full = np.zeros((n_ao, n_ao), dtype=float)
    for (_, l_q, _), entries in shells.items():
        idxs = [e[0] for e in entries]
        ms = [e[1] for e in entries]
        expected = set(range(-l_q, l_q + 1))
        if set(ms) != expected or len(ms) != len(expected):
            raise ValueError(
                f"Incomplete STO angular shell (l={l_q}) for O(3) transformation: "
                f"expected m in {sorted(expected)}, got {sorted(ms)}."
            )
        U_sh = real_sh_o3_matrix(l_q, R_mat, m_order=ms)
        idx_arr = np.asarray(idxs, dtype=int)
        U_full[np.ix_(idx_arr, idx_arr)] = U_sh
    return U_full


def one_center_cross_overlap(
    basis_dst: Sequence[STO],
    basis_src: Sequence[STO],
) -> np.ndarray:
    """Exact analytical one-center STO cross-overlap matrix ``<dst_i | src_j>``."""
    n_dst = len(basis_dst)
    n_src = len(basis_src)
    S_ds = np.zeros((n_dst, n_src), dtype=float)
    for i, fi in enumerate(basis_dst):
        ni = fi.norm()
        for j, fj in enumerate(basis_src):
            if fi.l != fj.l or fi.m != fj.m:
                continue
            nj = fj.norm()
            ntot = int(fi.n) + int(fj.n)
            zsum = float(fi.zeta) + float(fj.zeta)
            S_ds[i, j] = ni * nj * math.exp(math.lgamma(ntot + 1) - (ntot + 1) * math.log(zsum))
    return S_ds


def match_sto_bases(
    basis_src: Sequence[STO],
    basis_dst: Sequence[STO],
    zeta_tol: float = 1.0e-6,
) -> Optional[np.ndarray]:
    """Return permutation ``perm`` with ``src[perm[i]] == dst[i]`` (ignoring center), or ``None``."""
    if len(basis_src) != len(basis_dst):
        return None
    n = len(basis_src)
    used = [False] * n
    perm = np.empty(n, dtype=int)
    for i, fd in enumerate(basis_dst):
        found = -1
        for j, fs in enumerate(basis_src):
            if used[j]:
                continue
            if (
                int(fs.n) == int(fd.n)
                and int(fs.l) == int(fd.l)
                and int(fs.m) == int(fd.m)
                and abs(float(fs.zeta) - float(fd.zeta)) <= zeta_tol
            ):
                found = j
                break
        if found < 0:
            return None
        used[found] = True
        perm[i] = found
    return perm


def project_orbitals_s_svd(
    C_src: np.ndarray,
    basis_src: Sequence[STO],
    basis_dst: Sequence[STO],
    *,
    min_overlap_floor: float = 1.0e-6,
) -> Tuple[np.ndarray, float]:
    """Project one-center occupied orbitals onto ``basis_dst`` via SVD polar Löwdin S-projection.

    Uses ``eigh`` and thin ``svd`` (no normal-equation inversion), returning
    ``(C_dst, min_projection_overlap)`` where ``C_dst.T @ S_dst @ C_dst == I_k``.
    """
    n_dst = len(basis_dst)
    C_arr = np.asarray(C_src, dtype=float)
    if C_arr.ndim != 2 or C_arr.shape[0] != len(basis_src):
        raise ValueError(
            f"C_src shape {C_arr.shape} does not match source basis size ({len(basis_src)}, k)."
        )
    k = int(C_arr.shape[1])
    if k == 0:
        return np.zeros((n_dst, 0), dtype=float), 1.0
    if k > n_dst:
        raise ValueError(
            f"Cannot S-project {k} occupied orbitals into a target basis of size {n_dst} "
            f"(target basis rank too small)."
        )

    S_src = one_center_cross_overlap(basis_src, basis_src)
    S_src = 0.5 * (S_src + S_src.T)
    S_dst = one_center_cross_overlap(basis_dst, basis_dst)
    S_dst = 0.5 * (S_dst + S_dst.T)
    S_ds = one_center_cross_overlap(basis_dst, basis_src)

    # Metric-orthonormalize source columns so singular values lie strictly in [0, 1]
    Gs = C_arr.T @ S_src @ C_arr
    Gs = 0.5 * (Gs + Gs.T)
    ws, vs = np.linalg.eigh(Gs)
    if ws[0] <= 1.0e-12:
        raise ValueError(
            f"Source orbitals are linearly dependent under S_src (min Gram eigenvalue = {ws[0]:.3e})."
        )
    C_src_orth = C_arr @ ((vs * (ws ** -0.5)[None, :]) @ vs.T)

    # Target inverse square-root metric via eigh
    wd, vd = np.linalg.eigh(S_dst)
    keep_d = wd > 1.0e-12
    if int(np.sum(keep_d)) < k:
        raise ValueError(
            f"Target basis effective rank ({int(np.sum(keep_d))}) is smaller than occupied count ({k})."
        )
    S_dst_mhalf = (vd[:, keep_d] * (wd[keep_d] ** -0.5)[None, :]) @ vd[:, keep_d].T

    M = S_dst_mhalf @ S_ds @ C_src_orth
    U_svd, s_vals, Vt_svd = np.linalg.svd(M, full_matrices=False)
    min_overlap = float(np.clip(s_vals[-1], 0.0, 1.0))
    if min_overlap < min_overlap_floor:
        raise ValueError(
            f"Basis projection overlap collapsed (min singular value = {min_overlap:.3e} < {min_overlap_floor:.1e})."
        )
    C_dst = S_dst_mhalf @ (U_svd @ Vt_svd)
    return C_dst, min_overlap


def transform_and_transfer_frozen_env(
    parent_env: Any,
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
) -> Tuple[Any, Dict[str, Any]]:
    """Apply parent-relative ``O(3)`` transform, optional ``spin_flip``, and basis transfer.

    Returns ``(transferred_env, diagnostics)``.
    """
    from phatpsy.embedding import FrozenEnvironmentAtom

    if basis_mismatch not in ("error", "project"):
        raise ValueError(
            f"Invalid basis_mismatch policy {basis_mismatch!r}; expected 'error' or 'project'."
        )

    R = symmetry_op_to_matrix(op=symmetry_op, axis=symmetry_axis, matrix=symmetry_matrix)
    U = sto_basis_o3_matrix(parent_env.basis, R)
    det_R = float(np.linalg.det(R))

    # Apply spatial transform to all channels (axial-vector spin is NOT flipped by det(R) == -1)
    C_occ_t = U @ np.asarray(parent_env.C_occ, dtype=float)
    w_occ_t = parent_env.occ_weights.copy() if parent_env.occ_weights is not None else None
    C_a_t = (
        U @ np.asarray(parent_env.C_occ_alpha, dtype=float)
        if parent_env.C_occ_alpha is not None
        else None
    )
    C_b_t = (
        U @ np.asarray(parent_env.C_occ_beta, dtype=float)
        if parent_env.C_occ_beta is not None
        else None
    )
    w_a_t = parent_env.occ_weights_alpha.copy() if parent_env.occ_weights_alpha is not None else None
    w_b_t = parent_env.occ_weights_beta.copy() if parent_env.occ_weights_beta is not None else None

    env_rot = FrozenEnvironmentAtom(
        z_nuc=float(parent_env.z_nuc),
        center=tuple(float(c) for c in parent_env.center),
        basis=list(parent_env.basis),
        C_occ=C_occ_t,
        occ_weights=w_occ_t,
        C_occ_alpha=C_a_t,
        C_occ_beta=C_b_t,
        occ_weights_alpha=w_a_t,
        occ_weights_beta=w_b_t,
    )
    if spin_flip:
        env_rot = env_rot.with_spin_flip(warn_zero_spin=warn_zero_spin)

    c_dst = tuple(float(c) for c in target_center)
    dst_basis_list = [
        STO(c_dst, f.n, f.l, f.m, f.zeta, anorm=f.anorm) for f in target_basis
    ]
    perm = match_sto_bases(env_rot.basis, dst_basis_list)

    if perm is not None:
        env_out = FrozenEnvironmentAtom(
            z_nuc=float(env_rot.z_nuc),
            center=c_dst,
            basis=dst_basis_list,
            C_occ=env_rot.C_occ[perm, :].copy(),
            occ_weights=(env_rot.occ_weights.copy() if env_rot.occ_weights is not None else None),
            C_occ_alpha=(env_rot.C_occ_alpha[perm, :].copy() if env_rot.C_occ_alpha is not None else None),
            C_occ_beta=(env_rot.C_occ_beta[perm, :].copy() if env_rot.C_occ_beta is not None else None),
            occ_weights_alpha=(
                env_rot.occ_weights_alpha.copy() if env_rot.occ_weights_alpha is not None else None
            ),
            occ_weights_beta=(
                env_rot.occ_weights_beta.copy() if env_rot.occ_weights_beta is not None else None
            ),
        )
        diag: Dict[str, Any] = {
            "basis_projection_used": False,
            "min_projection_overlap": 1.0,
            "symmetry_det": det_R,
            "n_src_ao": len(env_rot.basis),
            "n_dst_ao": len(dst_basis_list),
        }
        return env_out, diag

    # Basis mismatch (R3)
    if basis_mismatch == "error":
        raise ValueError(
            f"Basis mismatch in super-cycle spectator transfer (Z={int(round(env_rot.z_nuc))}): "
            f"parent has {len(env_rot.basis)} AOs, target spectator has {len(dst_basis_list)} AOs. "
            "super_cycle_basis_mismatch='error' is the default (R3). Match the basis sets or set "
            "control.super_cycle_basis_mismatch: project for opt-in SVD S-projection."
        )

    C_occ_p, ov_occ = project_orbitals_s_svd(env_rot.C_occ, env_rot.basis, dst_basis_list)
    ov_list = [ov_occ] if env_rot.C_occ.shape[1] > 0 else []
    C_a_p: Optional[np.ndarray] = None
    C_b_p: Optional[np.ndarray] = None
    ov_a = 1.0
    ov_b = 1.0
    if env_rot.C_occ_alpha is not None:
        C_a_p, ov_a = project_orbitals_s_svd(env_rot.C_occ_alpha, env_rot.basis, dst_basis_list)
        if env_rot.C_occ_alpha.shape[1] > 0:
            ov_list.append(ov_a)
    if env_rot.C_occ_beta is not None:
        C_b_p, ov_b = project_orbitals_s_svd(env_rot.C_occ_beta, env_rot.basis, dst_basis_list)
        if env_rot.C_occ_beta.shape[1] > 0:
            ov_list.append(ov_b)

    min_ov = min(ov_list) if ov_list else 1.0
    if min_ov < overlap_warn_threshold:
        warnings.warn(
            f"Low SVD basis-projection overlap on spectator atom (Z={int(round(env_rot.z_nuc))}): "
            f"min_projection_overlap = {min_ov:.4f} < {overlap_warn_threshold:.2f} "
            f"({len(env_rot.basis)} -> {len(dst_basis_list)} AOs).",
            UserWarning,
            stacklevel=2,
        )

    env_proj = FrozenEnvironmentAtom(
        z_nuc=float(env_rot.z_nuc),
        center=c_dst,
        basis=dst_basis_list,
        C_occ=C_occ_p,
        occ_weights=(env_rot.occ_weights.copy() if env_rot.occ_weights is not None else None),
        C_occ_alpha=C_a_p,
        C_occ_beta=C_b_p,
        occ_weights_alpha=(
            env_rot.occ_weights_alpha.copy() if env_rot.occ_weights_alpha is not None else None
        ),
        occ_weights_beta=(
            env_rot.occ_weights_beta.copy() if env_rot.occ_weights_beta is not None else None
        ),
    )
    diag = {
        "basis_projection_used": True,
        "min_projection_overlap": float(min_ov),
        "min_alpha_overlap": float(ov_a),
        "min_beta_overlap": float(ov_b),
        "symmetry_det": det_R,
        "n_src_ao": len(env_rot.basis),
        "n_dst_ao": len(dst_basis_list),
    }
    return env_proj, diag
