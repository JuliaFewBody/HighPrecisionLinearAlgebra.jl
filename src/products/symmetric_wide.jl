# `symv!` and `shifted_lower!` for WideFloat matrices, eight elements of a column at a time. The column products are also used by
# the triangular solves (factor/triangular.jl).

const _WideMat{D} = StridedMatrix{WideFloat{D}}
@inline _lanes8(A, i::Int, j...) = (@inbounds WideFloats.WideVec(WideFloats.join_lanes(ntuple(l -> (@inline; @inbounds A[i+l-1, j...].c), Val(8)))))
@inline function _lanes8!(A, x, i::Int, j...)
    for l in 1:8; @inbounds A[i+l-1, j...] = x[l]; end
end
"Σ A[i, j] x[i] over the rows i of r."
@inline function _wide_coldot(A::_WideMat{D}, j::Int, x, r) where {D}
    v = WideFloats.WideVec(zero(WideFloat{D})); i = first(r)
    while i + 7 <= last(r)
        v += _lanes8(A, i, j) * _lanes8(x, i); i += 8
    end
    s = sum(v)
    @inbounds for k in i:last(r); s += A[k, j] * x[k]; end
    s
end

"y = A x for symmetric A: the columns are read in place of the rows."
function symv!(y::AbstractVector{WideFloat{D}}, A::_WideMat{D}, x::AbstractVector{WideFloat{D}}) where {D}
    M = LinearAlgebra.checksquare(A)
    length(x) == M == length(y) || throw(DimensionMismatch("y has length $(length(y)), A is $M × $M, x has length $(length(x))"))
    f = js -> (for j in js; @inbounds y[j] = _wide_coldot(A, j, x, 1:M); end)
    Threads.nthreads() == 1 || M * M < _MIN_WORK ? f(1:M) : _foreach_chunk(f, 1:M)
    y
end

function shifted_lower!(A::_WideMat{D}, H::_WideMat{D}, S::_WideMat{D}, σ::WideFloat{D}) where {D}
    M = LinearAlgebra.checksquare(H)
    size(S) == (M, M) && size(A) == (M, M) || throw(DimensionMismatch("A is $(size(A)), H is $M × $M, S is $(size(S))"))
    _foreach_tri_cols(M) do cols
        v = WideFloats.WideVec(σ)
        for j in cols
            i = j
            while i + 7 <= M; _lanes8!(A, _lanes8(H, i, j) - v * _lanes8(S, i, j), i, j); i += 8; end
            @inbounds for k in i:M; A[k, j] = H[k, j] - σ * S[k, j]; end
        end
    end
    A
end
