# Cholesky factorization A = L Lᴴ and triangular solves of complex matrices on the blocks of lu_complex.jl. The rows c1 right of a finished
# diagonal block keep Lᴴ, so that the updates have the form C −= A B of `_l_gemm!`. Only the lower triangle of A is used.

"B[rs, js] ← L⁻¹ B[rs, js], L the lower triangle of A[rs, rs] with its diagonal."
function _l_lower_div!(B::_Lanes{T}, A::_Lanes{T}, rs, js) where {T<:_LReal}
    n = length(rs)
    if n <= 8
        b = (first(rs) - 1) >> 3 + 1
        f(cols) = @inbounds for j in cols, k in 1:n
            y = _cdiv(_lget(B, rs[k], j), _lget(A, rs[k], rs[k])); _lset!(B, y, rs[k], j)
            k == n && continue
            x = _vget(B, b, j)
            _vset!(B, _vpick(_V8I > k, _vsub(x, _vmul(_vget(A, b, rs[k]), _vsame(y))), x), b, j)
        end
        _nthreads() == 1 || 64 * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
        return nothing
    end
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_lower_div!(B, A, r1, js); _l_gemm!(B, A, B, r2, r1, js); _l_lower_div!(B, A, r2, js)
end

"The lower triangle of A[rs, rs] −= A[rs, ks] A[ks, rs]."
function _l_herk!(A::_Lanes, rs, ks)
    n = length(rs); n <= 32 && return _l_gemm!(A, A, A, rs, ks, rs)
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_herk!(A, r1, ks); _l_gemm!(A, A, A, r2, ks, r1); _l_herk!(A, r2, ks)
end

"A[is, js] ← A[js, is]ᴴ."
_l_adjoint!(A::_Lanes, is, js) = _par_rows(js, length(is)) do cols
    @inbounds for j in cols, i in is; _lset!(A, conj(_lget(A, j, i)), i, j); end
end

"L of A[cs, cs] in place; 0, or the first column whose pivot is not positive."
function _l_chol!(A::_Lanes{T}, cs) where {T<:_LReal}
    n = length(cs)
    if n <= 8
        X = [i >= j ? @inbounds(_lget(A, cs[i], cs[j])) : zero(Complex{T}) for i in 1:n, j in 1:n]
        for j in 1:n
            d = real(X[j, j]); for k in 1:j-1; d -= _re(conj(X[j, k]) * X[j, k]); end
            d > 0 && isfinite(d) || return cs[j]
            d = sqrt(d); X[j, j] = d
            for i in j+1:n; x = X[i, j]; for k in 1:j-1; x -= X[i, k] * conj(X[j, k]); end; X[i, j] = x / d; end
        end
        for j in 1:n, i in 1:n; _lset!(A, i >= j ? X[i, j] : conj(X[j, i]), cs[i], cs[j]); end
        return 0
    end
    h = 8 * cld(n, 16); c1 = cs[1:h]; c2 = cs[h+1:end]
    info = _l_chol!(A, c1); info > 0 && return info
    _l_adjoint!(A, c1, c2)
    _l_lower_div!(A, A, c1, c2)
    _l_adjoint!(A, c2, c1)
    _l_herk!(A, c2, c1)
    _l_chol!(A, c2)
end
_re(x) = x
_re(z::Complex) = real(z)

"""
L (lower triangle) of the Hermitian positive definite complex A = L Lᴴ in place, from the lower triangle; the strict upper triangle gets Lᴴ.
Returns 0, or the column where A was found not to be positive definite.
"""
function chol_lower!(A::AbstractMatrix{Complex{T}}, ::Val{:info}) where {T<:_LReal}
    n = LinearAlgebra.checksquare(A); n == 0 && return 0
    _with_tmp() do
        L = _lanes(A); info = _l_chol!(L, 1:n); _unlanes!(A, L); info
    end
end

"X with A X = B (A upper or lower triangular), in B."
function _cx_tri_solve!(B::AbstractMatrix{Complex{T}}, get::G, n::Int, lower::Bool) where {T<:_LReal,G}
    (n == 0 || isempty(B)) && return B
    _with_tmp() do
        L = _lzeros(T, n, n); X = _lanes(B); js = 1:size(B, 2)
        _par_rows(1:n, n) do cs
            @inbounds for j in cs, i in (lower ? (j:n) : (1:j)); _lset!(L, get(i, j), i, j); end
        end
        lower ? _l_lower_div!(X, L, 1:n, js) : _l_upper!(X, L, 1:n, js)
        _unlanes!(B, X)
    end
    B
end
