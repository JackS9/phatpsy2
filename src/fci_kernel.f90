module fci_kernel
    use, intrinsic :: iso_fortran_env, only: real64, int32
    implicit none
    private
    public :: fci_apply_h_act, fci_apply_one_body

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

end module fci_kernel
