"""Out-of-core symmetric 4-fold (s4) memmap ERI storage and streaming contractions.

Stage B-1 of Track B (docs/development/d4-flagship-scaling-plan.md): preserves
the zero-scratch-file in-memory policy of docs/development/architecture.md §2
when integrals fit within ``eri_memory_limit_mb`` (or ``eri_storage="memory"``),
and provides deterministic disk-backed ``np.memmap`` storage + streaming BLAS
contractions for large active blocks (e.g. DZ NO/Ni(100) with ``nao_act = 140``).

Pure NumPy + stdlib only: must NEVER import PySCF (AST-guarded).
"""

from __future__ import annotations

import math
import os
import resource
import shutil
import sys
import tempfile
import uuid
import weakref
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

VALID_ERI_STORAGE: Tuple[str, ...] = ("memory", "memmap", "auto")
DEFAULT_ERI_MEMORY_LIMIT_MB: float = 2048.0


def validate_eri_storage(eri_storage: Optional[str]) -> str:
    """Validate and normalize an ``eri_storage`` policy string."""
    if eri_storage is None:
        return "auto"
    val = str(eri_storage).strip().lower()
    if val not in VALID_ERI_STORAGE:
        raise ValueError(
            f"eri_storage must be one of {VALID_ERI_STORAGE}, got {eri_storage!r}"
        )
    return val


def validate_eri_memory_limit_mb(limit_mb: float) -> float:
    """Validate ``eri_memory_limit_mb`` (positive finite float, non-bool)."""
    if isinstance(limit_mb, bool):
        raise ValueError(
            f"eri_memory_limit_mb must be a positive finite float, got {limit_mb!r}"
        )
    val = float(limit_mb)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"eri_memory_limit_mb must be a positive finite float, got {limit_mb!r}"
        )
    return val


def estimate_dense_eri_mb(nao: int, *, include_jk_cache: bool = True) -> float:
    """Estimate memory (MiB) required by in-memory dense ERI + optional J/K caches."""
    n = int(nao)
    if n <= 0:
        return 0.0
    dense_mb = (float(n) ** 4 * 8.0) / (1024.0 * 1024.0)
    # In-memory _Jmat + _Kmat doubles the dense ERI footprint (plus the base eri ref)
    return 2.0 * dense_mb if include_jk_cache else dense_mb


def estimate_s4_eri_mb(nao: int) -> float:
    """Estimate disk/array size (MiB) of a packed symmetric s4 (n_pair, n_pair) tensor."""
    n = int(nao)
    if n <= 0:
        return 0.0
    n_pair = n * (n + 1) // 2
    return (float(n_pair) ** 2 * 8.0) / (1024.0 * 1024.0)


def resolve_eri_storage(
    nao: int,
    eri_storage: Optional[str] = "auto",
    eri_memory_limit_mb: float = DEFAULT_ERI_MEMORY_LIMIT_MB,
    *,
    include_jk_cache: bool = True,
) -> str:
    """Resolve effective ERI storage backend (``'memory'`` or ``'memmap'``)."""
    mode = validate_eri_storage(eri_storage)
    limit = validate_eri_memory_limit_mb(eri_memory_limit_mb)
    if mode in ("memory", "memmap"):
        return mode
    est_mb = estimate_dense_eri_mb(nao, include_jk_cache=include_jk_cache)
    return "memmap" if est_mb > limit else "memory"


def get_peak_rss_mb() -> float:
    """Return process peak resident set size (MiB), portable across macOS and Linux."""
    usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _cleanup_paths(file_path: Optional[str], managed_dir: Optional[str], delete_on_close: bool) -> None:
    """Best-effort cleanup invoked by close() or weakref.finalize."""
    if delete_on_close and file_path:
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
        except OSError:
            pass
    if managed_dir:
        try:
            if os.path.isdir(managed_dir):
                shutil.rmtree(managed_dir, ignore_errors=True)
        except OSError:
            pass


class MemmapERIStore:
    """Disk-backed symmetric 4-fold packed ERI store with streaming contractions.

    Stores ``s4[p, q] = (ij|kl)`` where ``p = i*(i+1)//2 + j`` (``0 <= j <= i < nao``)
    and ``q = k*(k+1)//2 + l`` (``0 <= l <= k < nao``) in a float64 ``np.memmap``
    file of shape ``(n_pair, n_pair)``. Contractions stream sequentially in small
    row blocks so active scratch RAM remains ``< 100 MB`` even at ``nao = 140+``.
    """

    def __init__(
        self,
        nao: int,
        *,
        scratch_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
        mode: str = "w+",
        delete_on_close: bool = True,
        block_rows: int = 256,
        existing_path: Optional[Union[str, Path]] = None,
    ) -> None:
        n = int(nao)
        if n <= 0:
            raise ValueError(f"nao must be positive, got {nao!r}")
        if int(block_rows) <= 0:
            raise ValueError(f"block_rows must be positive, got {block_rows!r}")

        self.nao: int = n
        self.n_pair: int = n * (n + 1) // 2
        self.block_rows: int = int(block_rows)
        self.delete_on_close: bool = bool(delete_on_close)
        self.is_memmap: bool = True
        self._closed: bool = False
        self._managed_dir: Optional[str] = None

        if existing_path is not None:
            path_obj = Path(existing_path)
            if not path_obj.is_file():
                raise FileNotFoundError(f"Existing memmap ERI file not found: {path_obj}")
            self.path: Path = path_obj
            open_mode = mode if mode in ("r", "r+") else "r+"
        else:
            if scratch_dir is not None:
                base_dir = Path(scratch_dir)
                base_dir.mkdir(parents=True, exist_ok=True)
            else:
                self._managed_dir = tempfile.mkdtemp(prefix="phatpsy_eri_")
                base_dir = Path(self._managed_dir)
            fname = filename or f"eri_s4_{n}_{uuid.uuid4().hex[:8]}.dat"
            self.path = base_dir / fname
            open_mode = mode

        expected_bytes = self.n_pair * self.n_pair * 8
        if open_mode == "r" and self.path.stat().st_size < expected_bytes:
            raise ValueError(
                f"Existing memmap file {self.path} is smaller than expected "
                f"({self.path.stat().st_size} < {expected_bytes} bytes)"
            )

        self._s4: Optional[np.memmap] = np.memmap(
            str(self.path),
            dtype=np.float64,
            mode=open_mode,
            shape=(self.n_pair, self.n_pair),
        )
        if open_mode == "w+":
            self._s4.fill(0.0)

        tril_i, tril_j = np.tril_indices(n)
        self._tril_i: np.ndarray = tril_i.astype(np.int64, copy=False)
        self._tril_j: np.ndarray = tril_j.astype(np.int64, copy=False)
        self._w_tril: np.ndarray = np.where(self._tril_i == self._tril_j, 1.0, 2.0)

        self._finalizer = weakref.finalize(
            self,
            _cleanup_paths,
            str(self.path) if self.delete_on_close else None,
            self._managed_dir,
            self.delete_on_close,
        )

    @property
    def s4(self) -> np.memmap:
        """Return the underlying ``(n_pair, n_pair)`` float64 ``np.memmap``."""
        if self._closed or self._s4 is None:
            raise RuntimeError("MemmapERIStore is closed")
        return self._s4

    @property
    def nbytes(self) -> int:
        """Total backing byte size of the s4 array."""
        return self.n_pair * self.n_pair * 8

    @property
    def disk_mb(self) -> float:
        """Backing file size in MiB."""
        return float(self.nbytes) / (1024.0 * 1024.0)

    @property
    def closed(self) -> bool:
        """Whether the store has been closed."""
        return self._closed

    def flush(self) -> None:
        """Flush buffered writes to the backing file."""
        if not self._closed and self._s4 is not None:
            self._s4.flush()

    def close(self) -> None:
        """Close the memmap handle and delete managed scratch files (if configured)."""
        if self._closed:
            return
        self._closed = True
        arr = self._s4
        self._s4 = None
        if arr is not None:
            try:
                arr.flush()
            except Exception:
                pass
            mmap_obj = getattr(arr, "_mmap", None)
            del arr
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()

    def __enter__(self) -> "MemmapERIStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def symmetrize_inplace(self, tile: int = 1024) -> None:
        """Symmetrize ``s4`` in-place tile-by-tile without allocating an extra copy."""
        s4 = self.s4
        n_p = self.n_pair
        t = max(1, int(tile))
        for i0 in range(0, n_p, t):
            i1 = min(i0 + t, n_p)
            diag_blk = np.asarray(s4[i0:i1, i0:i1], dtype=np.float64)
            s4[i0:i1, i0:i1] = 0.5 * (diag_blk + diag_blk.T)
            for j0 in range(i1, n_p, t):
                j1 = min(j0 + t, n_p)
                a_blk = np.asarray(s4[i0:i1, j0:j1], dtype=np.float64)
                b_blk = np.asarray(s4[j0:j1, i0:i1], dtype=np.float64)
                sym = 0.5 * (a_blk + b_blk.T)
                s4[i0:i1, j0:j1] = sym
                s4[j0:j1, i0:i1] = sym.T
        self.flush()

    def load_from_dense(self, eri_dense: np.ndarray, *, block_rows: Optional[int] = None) -> None:
        """Populate ``s4`` from a dense ``(nao, nao, nao, nao)`` tensor in row blocks."""
        arr = np.asarray(eri_dense, dtype=np.float64)
        n = self.nao
        if arr.shape != (n, n, n, n):
            raise ValueError(f"Expected dense ERI shape {(n, n, n, n)}, got {arr.shape}")
        s4 = self.s4
        ti = self._tril_i
        tj = self._tril_j
        br = int(block_rows or max(self.block_rows, 512))
        for p0 in range(0, self.n_pair, br):
            p1 = min(p0 + br, self.n_pair)
            blk = arr[ti[p0:p1], tj[p0:p1], :, :][:, ti, tj]
            s4[p0:p1, :] = blk
        self.flush()

    def load_from_s4(self, eri_s4: np.ndarray, *, block_rows: Optional[int] = None) -> None:
        """Copy packed ``(n_pair, n_pair)`` data into ``s4`` in sequential row blocks."""
        src = np.asarray(eri_s4, dtype=np.float64) if not isinstance(eri_s4, np.memmap) else eri_s4
        if src.shape != (self.n_pair, self.n_pair):
            raise ValueError(
                f"Expected s4 shape {(self.n_pair, self.n_pair)}, got {src.shape}"
            )
        s4 = self.s4
        br = int(block_rows or max(self.block_rows, 512))
        for p0 in range(0, self.n_pair, br):
            p1 = min(p0 + br, self.n_pair)
            s4[p0:p1, :] = np.asarray(src[p0:p1, :], dtype=np.float64)
        self.flush()

    def copy_s4_to_file(
        self,
        dest_path: Union[str, Path],
        *,
        block_rows: Optional[int] = None,
    ) -> None:
        """Stream ``s4`` directly to another flat binary float64 file on disk."""
        s4 = self.s4
        dst_path = Path(dest_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst = np.memmap(
            str(dst_path),
            dtype=np.float64,
            mode="w+",
            shape=(self.n_pair, self.n_pair),
        )
        try:
            br = int(block_rows or max(self.block_rows, 512))
            for p0 in range(0, self.n_pair, br):
                p1 = min(p0 + br, self.n_pair)
                dst[p0:p1, :] = np.asarray(s4[p0:p1, :], dtype=np.float64)
            dst.flush()
        finally:
            mmap_obj = getattr(dst, "_mmap", None)
            del dst
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass

    def to_dense(self) -> np.ndarray:
        """Unpack ``s4`` to a dense ``(nao, nao, nao, nao)`` tensor (small systems/tests)."""
        n = self.nao
        n_p = self.n_pair
        ti = self._tril_i
        tj = self._tril_j
        s4 = self.s4
        half = np.empty((n_p, n, n), dtype=np.float64)
        br = max(self.block_rows, 256)
        for p0 in range(0, n_p, br):
            p1 = min(p0 + br, n_p)
            blk = np.asarray(s4[p0:p1, :], dtype=np.float64)
            half[p0:p1, ti, tj] = blk
            half[p0:p1, tj, ti] = blk
        out = np.empty((n, n, n, n), dtype=np.float64)
        out[ti, tj, :, :] = half
        out[tj, ti, :, :] = half
        return out

    def to_s8(self, *, block_rows: int = 256) -> np.ndarray:
        """Stream lower triangle of ``s4`` into a PySCF-compatible 1D ``s8`` array."""
        n_p = self.n_pair
        n_s8 = n_p * (n_p + 1) // 2
        out = np.empty(n_s8, dtype=np.float64)
        s4 = self.s4
        br = max(1, int(block_rows))
        for p0 in range(0, n_p, br):
            p1 = min(p0 + br, n_p)
            blk = np.asarray(s4[p0:p1, :p1], dtype=np.float64)
            for idx, p in enumerate(range(p0, p1)):
                start = p * (p + 1) // 2
                out[start : start + p + 1] = blk[idx, : p + 1]
        return out

    def coulomb_from_density(self, D: np.ndarray) -> np.ndarray:
        """Compute exact Coulomb matrix ``J[D]_{mn} = sum_{rs} (mn|rs) D_{rs}``."""
        s4 = self.s4
        n = self.nao
        n_p = self.n_pair
        ti = self._tril_i
        tj = self._tril_j
        D_arr = np.asarray(D, dtype=np.float64)
        D_s = 0.5 * (D_arr + D_arr.T)
        D_pair = D_s[ti, tj] * self._w_tril

        J_pair = np.empty(n_p, dtype=np.float64)
        br = max(self.block_rows, 512)
        for p0 in range(0, n_p, br):
            p1 = min(p0 + br, n_p)
            blk = np.asarray(s4[p0:p1, :], dtype=np.float64)
            J_pair[p0:p1] = blk @ D_pair

        J = np.empty((n, n), dtype=np.float64)
        J[ti, tj] = J_pair
        J[tj, ti] = J_pair
        return 0.5 * (J + J.T)

    def jk_from_density(self, D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact ``(J[D], K[D])`` in one sequential pass over ``s4``."""
        s4 = self.s4
        n = self.nao
        n_p = self.n_pair
        ti = self._tril_i
        tj = self._tril_j

        D_arr = np.asarray(D, dtype=np.float64)
        D_s = 0.5 * (D_arr + D_arr.T)
        D_pair = D_s[ti, tj] * self._w_tril

        J_pair = np.empty(n_p, dtype=np.float64)
        K = np.zeros((n, n), dtype=np.float64)
        br = self.block_rows

        for p0 in range(0, n_p, br):
            p1 = min(p0 + br, n_p)
            nb = p1 - p0
            blk = np.asarray(s4[p0:p1, :], dtype=np.float64)
            J_pair[p0:p1] = blk @ D_pair

            U = np.empty((nb, n, n), dtype=np.float64)
            U[:, ti, tj] = blk
            U[:, tj, ti] = blk

            ms = ti[p0:p1]
            ns = tj[p0:p1]
            # K[m, r] += sum_s (mn|rs) D_s[n, s]
            v_mn = np.matmul(U, D_s[ns, :, None])[:, :, 0]
            np.add.at(K, ms, v_mn)

            off = ms != ns
            if np.any(off):
                v_nm = np.matmul(U[off], D_s[ms[off], :, None])[:, :, 0]
                np.add.at(K, ns[off], v_nm)

        J = np.empty((n, n), dtype=np.float64)
        J[ti, tj] = J_pair
        J[tj, ti] = J_pair
        return 0.5 * (J + J.T), 0.5 * (K + K.T)

    def active_eri_and_t3(
        self,
        Ca: np.ndarray,
        *,
        need_t3: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute ``t3[m, q, r, t] = sum_{n,l,s} (mn|ls) Ca[n,q] Ca[l,r] Ca[s,t]`` and ``eri_cas``.

        Matches the exact in-memory contraction of ``cas_energy_and_gradient`` and
        ``_prepare_cas_and_grid_state`` while keeping scratch RAM ``< 80 MB``.
        """
        Ca_arr = np.asarray(Ca, dtype=np.float64)
        n = self.nao
        if Ca_arr.ndim != 2 or Ca_arr.shape[0] != n:
            raise ValueError(f"Expected Ca shape ({n}, nact), got {Ca_arr.shape}")
        nact = int(Ca_arr.shape[1])
        if nact == 0:
            return (
                np.zeros((n, 0, 0, 0), dtype=np.float64),
                np.zeros((0, 0, 0, 0), dtype=np.float64),
            )

        n_p = self.n_pair
        ti = self._tril_i
        tj = self._tril_j

        a_r, a_t = np.tril_indices(nact)
        nact_pair = len(a_r)
        Ca_r = Ca_arr[:, a_r]
        Ca_t = Ca_arr[:, a_t]
        Ca_pair = Ca_r[ti] * Ca_t[tj]
        off = ti != tj
        Ca_pair[off] += Ca_r[tj[off]] * Ca_t[ti[off]]

        s4 = self.s4
        V_pair = np.empty((n_p, nact_pair), dtype=np.float64)
        br = max(self.block_rows, 512)
        for p0 in range(0, n_p, br):
            p1 = min(p0 + br, n_p)
            blk = np.asarray(s4[p0:p1, :], dtype=np.float64)
            V_pair[p0:p1, :] = blk @ Ca_pair

        V_p_ab = np.empty((n_p, nact, nact), dtype=np.float64)
        V_p_ab[:, a_r, a_t] = V_pair
        V_p_ab[:, a_t, a_r] = V_pair
        del V_pair

        V4 = np.empty((n, n, nact, nact), dtype=np.float64)
        V4[ti, tj] = V_p_ab
        V4[tj, ti] = V_p_ab
        del V_p_ab

        # t3[m, q, r, t] = sum_n V4[m, n, r, t] * Ca[n, q]
        t3_full = np.tensordot(V4, Ca_arr, axes=([1], [0])).transpose(0, 3, 1, 2)
        del V4
        eri_cas = np.tensordot(Ca_arr.T, t3_full, axes=(1, 0))
        if not need_t3:
            return np.zeros((n, 0, 0, 0), dtype=np.float64), eri_cas
        return t3_full, eri_cas


__all__ = [
    "DEFAULT_ERI_MEMORY_LIMIT_MB",
    "MemmapERIStore",
    "VALID_ERI_STORAGE",
    "estimate_dense_eri_mb",
    "estimate_s4_eri_mb",
    "get_peak_rss_mb",
    "resolve_eri_storage",
    "validate_eri_memory_limit_mb",
    "validate_eri_storage",
]
