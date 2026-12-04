# Matrix inverse from the factorizations: LU with partial pivoting (general A) or Cholesky (symmetric positive
# definite A). Built only on factor/ and products/.

"""
    inv_ozaki(A; posdef=false) -> X

Inverse of a square matrix (BigFloat or MultiFloat); A is not modified.

- `posdef = false`: `lu_ozaki!` and `lu_solve!` on the identity. Throws `SingularException` at a zero pivot.
- `posdef = true` (A symmetric positive definite): L = chol(A), Y = L⁻¹ (`trsm_lower_ozaki!`), X = Yᵀ Y (`mul_ozaki`).
  Throws `PosDefException` if the Cholesky factorization fails. The result is symmetric up to rounding.

The error of X is about cond(A) times the working precision, as for any inverse; solving A x = b with the
factorization (`lu_solve!`, `llt_solve!`) is cheaper and at least as accurate.
"""
function inv_ozaki(A::AbstractMatrix{T}; posdef::Bool=false) where {T}
    n = LinearAlgebra.checksquare(A)
    if posdef
        L = fresh(Matrix(A))
        chol_lower_ozaki!(L) || throw(PosDefException(0))
        Y = fresh(Matrix{T}(I, n, n))
        trsm_lower_ozaki!(Y, L)
        return mul_ozaki(Matrix(transpose(Y)), Y)
    end
    F = fresh(Matrix(A))
    ipiv, info = lu_ozaki!(F)
    info == 0 || throw(SingularException(info))
    lu_solve!(fresh(Matrix{T}(I, n, n)), F, ipiv)
end
