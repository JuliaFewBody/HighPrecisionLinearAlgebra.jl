# Matrix inverse from the factorizations: LU with partial pivoting (general A) or Cholesky (symmetric positive
# definite A). Built only on factor/ and products/.

"""
    inv_ozaki(A; posdef=false) -> X

Inverse of a square matrix (BigFloat or MultiFloat); A is not modified.

- `posdef = false`: `lu_ozaki!` and `lu_solve!` on the identity. Throws `SingularException` at a zero pivot.
- `posdef = true` (A symmetric positive definite): L = chol(A), Y = L⁻¹ (`trsm_lower_ozaki!`), X = Yᵀ Y (`mul_ozaki`).
  Throws `PosDefException(j)` if the Cholesky factorization fails (j: the column where it stopped, `_chol_info`). The result is symmetric up to rounding.

BigFloat: computed at, and the result has, the precision `precision(BigFloat)` (as `inv`; A is copied at that precision:
`fresh` keeps the elements' precision since 2026-12-12 15:28).
The error of X is about cond(A) times the working precision, as for any inverse; solving A x = b with the
factorization (`lu_solve!`, `llt_solve!`) is cheaper and at least as accurate.
"""
function inv_ozaki(A::AbstractMatrix{T}; posdef::Bool=false) where {T}
    n = LinearAlgebra.checksquare(A)
    # the arrays below are new (`fresh`): their elements need not be renewed again (2026-12-12 review: 1.5× the bytes)
    _bf_inside(() -> _inv_ozaki(A, n, posdef))
end

# new arrays of new elements; BigFloat: at precision(BigFloat)
_fresh_cur(A::AbstractMatrix) = fresh(Matrix(A))
_fresh_cur(A::AbstractMatrix{BigFloat}) = (p = precision(BigFloat); BigFloat[_bf_copy(a, p) for a in Matrix(A)])

function _inv_ozaki(A::AbstractMatrix{T}, n, posdef) where {T}
    if posdef
        L = _fresh_cur(A)
        chol_lower_ozaki!(L) || throw(PosDefException(_chol_info(L)))      # (2026-12-12 review 8: was 0)
        Y = fresh(Matrix{T}(I, n, n))
        trsm_lower_ozaki!(Y, L)
        return mul_ozaki(Matrix(transpose(Y)), Y)
    end
    F = _fresh_cur(A)
    ipiv, info = lu_ozaki!(F)
    info == 0 || throw(SingularException(info))
    lu_solve!(fresh(Matrix{T}(I, n, n)), F, ipiv)
end
