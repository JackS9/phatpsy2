module fci_kernel
    use, intrinsic :: iso_fortran_env, only: real64, int32
    implicit none
    private
    public :: fci_apply_h_act, fci_apply_one_body, fci_openmp_info, fci_build_d_sym, fci_apply_h_act_sym

    interface
        subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            use, intrinsic :: iso_fortran_env, only: real64, int32
            character(len=1), intent(in) :: transa, transb
            integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
            real(real64), intent(in) :: alpha, beta
            real(real64), intent(in) :: a(lda, *), b(ldb, *)
            real(real64), intent(inout) :: c(ldc, *)
        end subroutine dgemm

        subroutine dgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
            use, intrinsic :: iso_fortran_env, only: real64, int32
            character(len=1), intent(in) :: trans
            integer(int32), intent(in) :: m, n, lda, incx, incy
            real(real64), intent(in) :: alpha, beta
            real(real64), intent(in) :: a(lda, *), x(*)
            real(real64), intent(inout) :: y(*)
        end subroutine dgemv
    end interface

contains

    !> Exact Knowles-Handy H_act |vec> in sector (n_a, n_b) using 1-based CSR links.
    subroutine fci_apply_h_act( &
        n_a, n_b, n2, vec, h_eff, eri_g, &
        ptr_a, src_a, dst_a, sgn_a, nlink_a, &
        ptr_b, src_b, dst_b, sgn_b, nlink_b, &
        out_vec)
        integer(int32), intent(in) :: n_a, n_b, n2, nlink_a, nlink_b
        real(real64), intent(in) :: vec(n_a, n_b)
        real(real64), intent(in) :: h_eff(n2)
        real(real64), intent(in) :: eri_g(n2, n2)
        integer(int32), intent(in) :: ptr_a(n2 + 1), ptr_b(n2 + 1)
        integer(int32), intent(in) :: src_a(nlink_a), dst_a(nlink_a)
        real(real64), intent(in) :: sgn_a(nlink_a)
        integer(int32), intent(in) :: src_b(nlink_b), dst_b(nlink_b)
        real(real64), intent(in) :: sgn_b(nlink_b)
        real(real64), intent(out) :: out_vec(n_a, n_b)

        real(real64), allocatable :: D(:, :, :), T(:, :, :)
        integer(int32) :: pq, k, i_s, i_d, j, ndet
        real(real64) :: s

        ndet = n_a * n_b
        out_vec = 0.0_real64
        if (ndet == 0 .or. n2 == 0) return

        allocate(D(n_a, n_b, n2))
        allocate(T(n_a, n_b, n2))
        D = 0.0_real64

        ! Build D(:, :, pq) = E_{pq} |vec>
        do pq = 1, n2
            ! Alpha excitations: E^a_{pq} acts on first index (column-wise)
            do j = 1, n_b
                do k = ptr_a(pq), ptr_a(pq + 1) - 1
                    i_s = src_a(k)
                    i_d = dst_a(k)
                    s = sgn_a(k)
                    D(i_d, j, pq) = D(i_d, j, pq) + s * vec(i_s, j)
                end do
            end do
            ! Beta excitations: E^b_{pq} acts on second index (contiguous column copy)
            do k = ptr_b(pq), ptr_b(pq + 1) - 1
                i_s = src_b(k)
                i_d = dst_b(k)
                s = sgn_b(k)
                D(:, i_d, pq) = D(:, i_d, pq) + s * vec(:, i_s)
            end do
        end do

        ! 1-body term: out_vec = sum_pq h_eff(pq) * D(:, :, pq)
        call dgemv('N', ndet, n2, 1.0_real64, D, ndet, h_eff, 1_int32, 0.0_real64, out_vec, 1_int32)

        ! 2-body contraction: T(:, :, pq) = 0.5 * sum_rs D(:, :, rs) * eri_g(rs, pq)
        call dgemm('N', 'N', ndet, n2, n2, 0.5_real64, D, ndet, eri_g, n2, 0.0_real64, T, ndet)

        ! Final scatter: out_vec += sum_pq E_{pq} T(:, :, pq)
        do pq = 1, n2
            do j = 1, n_b
                do k = ptr_a(pq), ptr_a(pq + 1) - 1
                    i_s = src_a(k)
                    i_d = dst_a(k)
                    s = sgn_a(k)
                    out_vec(i_d, j) = out_vec(i_d, j) + s * T(i_s, j, pq)
                end do
            end do
            do k = ptr_b(pq), ptr_b(pq + 1) - 1
                i_s = src_b(k)
                i_d = dst_b(k)
                s = sgn_b(k)
                out_vec(:, i_d) = out_vec(:, i_d) + s * T(:, i_s, pq)
            end do
        end do

        deallocate(D, T)
    end subroutine fci_apply_h_act

    !> Apply general spin-traced one-body operator sum_{pq} mat_flat(pq) E_{pq} |vec>.
    subroutine fci_apply_one_body( &
        n_a, n_b, n2, vec, mat_flat, &
        ptr_a, src_a, dst_a, sgn_a, nlink_a, &
        ptr_b, src_b, dst_b, sgn_b, nlink_b, &
        out_vec)
        integer(int32), intent(in) :: n_a, n_b, n2, nlink_a, nlink_b
        real(real64), intent(in) :: vec(n_a, n_b)
        real(real64), intent(in) :: mat_flat(n2)
        integer(int32), intent(in) :: ptr_a(n2 + 1), ptr_b(n2 + 1)
        integer(int32), intent(in) :: src_a(nlink_a), dst_a(nlink_a)
        real(real64), intent(in) :: sgn_a(nlink_a)
        integer(int32), intent(in) :: src_b(nlink_b), dst_b(nlink_b)
        real(real64), intent(in) :: sgn_b(nlink_b)
        real(real64), intent(out) :: out_vec(n_a, n_b)

        integer(int32) :: pq, k, i_s, i_d, j
        real(real64) :: c, s

        out_vec = 0.0_real64
        if (n_a == 0 .or. n_b == 0 .or. n2 == 0) return

        do pq = 1, n2
            c = mat_flat(pq)
            if (abs(c) < 1.0e-15_real64) cycle
            do j = 1, n_b
                do k = ptr_a(pq), ptr_a(pq + 1) - 1
                    i_s = src_a(k)
                    i_d = dst_a(k)
                    s = c * sgn_a(k)
                    out_vec(i_d, j) = out_vec(i_d, j) + s * vec(i_s, j)
                end do
            end do
            do k = ptr_b(pq), ptr_b(pq + 1) - 1
                i_s = src_b(k)
                i_d = dst_b(k)
                s = c * sgn_b(k)
                out_vec(:, i_d) = out_vec(:, i_d) + s * vec(:, i_s)
            end do
        end do
    end subroutine fci_apply_one_body

    !> Report compile-time OpenMP availability and runtime max threads.
    subroutine fci_openmp_info(omp_enabled, max_threads)
        !$ use omp_lib, only: omp_get_max_threads
        integer(int32), intent(out) :: omp_enabled, max_threads

        omp_enabled = 0_int32
        max_threads = 1_int32
        !$ omp_enabled = 1_int32
        !$ max_threads = int(omp_get_max_threads(), int32)
    end subroutine fci_openmp_info

    !> Build symmetric D(:, :, k) = E_sym[k] |vec> for p >= q packed pairs into work_d.
    recursive subroutine fci_build_d_sym( &
        n_a, n_b, n_pair, vec, is_diag, &
        ptr_a, src_a, dst_a, sgn_a, nlink_a, &
        ptr_b, src_b, dst_b, sgn_b, nlink_b, &
        n_threads, work_d)
        integer(int32), intent(in) :: n_a, n_b, n_pair, nlink_a, nlink_b, n_threads
        real(real64), intent(in) :: vec(n_a, n_b)
        integer(int32), intent(in) :: is_diag(n_pair)
        integer(int32), intent(in) :: ptr_a(n_pair + 1), ptr_b(n_pair + 1)
        integer(int32), intent(in) :: src_a(nlink_a), dst_a(nlink_a)
        real(real64), intent(in) :: sgn_a(nlink_a)
        integer(int32), intent(in) :: src_b(nlink_b), dst_b(nlink_b)
        real(real64), intent(in) :: sgn_b(nlink_b)
        real(real64), intent(inout) :: work_d(n_a, n_b, n_pair)

        integer(int32) :: n_thr, k, j, m, i_s, i_d
        real(real64) :: s
        logical :: use_omp

        if (n_a <= 0 .or. n_b <= 0 .or. n_pair <= 0) return

        n_thr = max(1_int32, n_threads)
        use_omp = (n_thr > 1_int32)

        !$omp parallel do schedule(static) private(k, j, m, i_s, i_d, s) if(use_omp) num_threads(n_thr)
        do k = 1, n_pair
            work_d(:, :, k) = 0.0_real64
            if (is_diag(k) == 1_int32) then
                do j = 1, n_b
                    do m = ptr_a(k), ptr_a(k + 1) - 1
                        i_s = src_a(m)
                        work_d(i_s, j, k) = vec(i_s, j)
                    end do
                end do
                do m = ptr_b(k), ptr_b(k + 1) - 1
                    i_s = src_b(m)
                    work_d(:, i_s, k) = work_d(:, i_s, k) + vec(:, i_s)
                end do
            else
                do j = 1, n_b
                    do m = ptr_a(k), ptr_a(k + 1) - 1
                        i_s = src_a(m)
                        i_d = dst_a(m)
                        s = sgn_a(m)
                        work_d(i_d, j, k) = work_d(i_d, j, k) + s * vec(i_s, j)
                        work_d(i_s, j, k) = work_d(i_s, j, k) + s * vec(i_d, j)
                    end do
                end do
                do m = ptr_b(k), ptr_b(k + 1) - 1
                    i_s = src_b(m)
                    i_d = dst_b(m)
                    s = sgn_b(m)
                    work_d(:, i_d, k) = work_d(:, i_d, k) + s * vec(:, i_s)
                    work_d(:, i_s, k) = work_d(:, i_s, k) + s * vec(:, i_d)
                end do
            end if
        end do
        !$omp end parallel do
    end subroutine fci_build_d_sym

    !> Symmetric p >= q packed Knowles-Handy H_act |vec> with persistent workspace and opt-in OpenMP.
    recursive subroutine fci_apply_h_act_sym( &
        n_a, n_b, n_pair, vec, h_eff_sym, eri_sym, is_diag, &
        ptr_a, src_a, dst_a, sgn_a, nlink_a, &
        ptr_b, src_b, dst_b, sgn_b, nlink_b, &
        n_threads, work_d, work_t, out_vec)
        integer(int32), intent(in) :: n_a, n_b, n_pair, nlink_a, nlink_b, n_threads
        real(real64), intent(in) :: vec(n_a, n_b)
        real(real64), intent(in) :: h_eff_sym(n_pair)
        real(real64), intent(in) :: eri_sym(n_pair, n_pair)
        integer(int32), intent(in) :: is_diag(n_pair)
        integer(int32), intent(in) :: ptr_a(n_pair + 1), ptr_b(n_pair + 1)
        integer(int32), intent(in) :: src_a(nlink_a), dst_a(nlink_a)
        real(real64), intent(in) :: sgn_a(nlink_a)
        integer(int32), intent(in) :: src_b(nlink_b), dst_b(nlink_b)
        real(real64), intent(in) :: sgn_b(nlink_b)
        real(real64), intent(inout) :: work_d(n_a, n_b, n_pair), work_t(n_a, n_b, n_pair)
        real(real64), intent(out) :: out_vec(n_a, n_b)

        integer(int32) :: ndet, n_thr, jb, j0, j1, m_len, k, j, m, i_s, i_d
        integer(int32) :: i_step, i0, i1
        real(real64) :: s
        logical :: use_omp

        ndet = n_a * n_b
        out_vec = 0.0_real64
        if (ndet == 0 .or. n_pair == 0) return

        n_thr = max(1_int32, n_threads)
        use_omp = (n_thr > 1_int32)

        ! Step 1: Build symmetric excitation intermediate D(:, :, k) = E_sym[k] |vec>
        call fci_build_d_sym( &
            n_a, n_b, n_pair, vec, is_diag, &
            ptr_a, src_a, dst_a, sgn_a, nlink_a, &
            ptr_b, src_b, dst_b, sgn_b, nlink_b, &
            n_thr, work_d)

        ! Step 2: Cache-blocked 1-body + 2-body contraction and fused alpha scatter
        jb = max(1_int32, min(n_b, 8192_int32 / max(1_int32, n_a)))

        !$omp parallel do schedule(static) private(j0, j1, m_len, k, j, m, i_s, i_d, s) if(use_omp) num_threads(n_thr)
        do j0 = 1, n_b, jb
            j1 = min(j0 + jb - 1_int32, n_b)
            m_len = n_a * (j1 - j0 + 1_int32)
            call dgemv('N', m_len, n_pair, 1.0_real64, work_d(1, j0, 1), ndet, h_eff_sym, 1_int32, 0.0_real64, out_vec(1, j0), 1_int32)
            call dgemm('N', 'N', m_len, n_pair, n_pair, 0.5_real64, work_d(1, j0, 1), ndet, eri_sym, n_pair, 0.0_real64, work_t(1, j0, 1), ndet)
            do k = 1, n_pair
                if (is_diag(k) == 1_int32) then
                    do j = j0, j1
                        do m = ptr_a(k), ptr_a(k + 1) - 1
                            i_s = src_a(m)
                            out_vec(i_s, j) = out_vec(i_s, j) + work_t(i_s, j, k)
                        end do
                    end do
                else
                    do j = j0, j1
                        do m = ptr_a(k), ptr_a(k + 1) - 1
                            i_s = src_a(m)
                            i_d = dst_a(m)
                            s = sgn_a(m)
                            out_vec(i_d, j) = out_vec(i_d, j) + s * work_t(i_s, j, k)
                            out_vec(i_s, j) = out_vec(i_s, j) + s * work_t(i_d, j, k)
                        end do
                    end do
                end if
            end do
        end do
        !$omp end parallel do

        ! Step 3: SIMD-friendly row-stripped beta scatter in fixed k order
        i_step = 64_int32
        !$omp parallel do schedule(static) private(i0, i1, k, m, i_s, i_d, s) if(use_omp) num_threads(n_thr)
        do i0 = 1, n_a, i_step
            i1 = min(i0 + i_step - 1_int32, n_a)
            do k = 1, n_pair
                if (is_diag(k) == 1_int32) then
                    do m = ptr_b(k), ptr_b(k + 1) - 1
                        i_s = src_b(m)
                        out_vec(i0:i1, i_s) = out_vec(i0:i1, i_s) + work_t(i0:i1, i_s, k)
                    end do
                else
                    do m = ptr_b(k), ptr_b(k + 1) - 1
                        i_s = src_b(m)
                        i_d = dst_b(m)
                        s = sgn_b(m)
                        out_vec(i0:i1, i_d) = out_vec(i0:i1, i_d) + s * work_t(i0:i1, i_s, k)
                        out_vec(i0:i1, i_s) = out_vec(i0:i1, i_s) + s * work_t(i0:i1, i_d, k)
                    end do
                end if
            end do
        end do
        !$omp end parallel do
    end subroutine fci_apply_h_act_sym

end module fci_kernel
