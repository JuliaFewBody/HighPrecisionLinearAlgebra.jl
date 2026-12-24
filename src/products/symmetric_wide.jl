# `symv!` and `shifted_lower!` for WideFloat matrices, eight elements of a column at a time. The column products are also used by
# the triangular solves (factor/triangular.jl).

const _WideMat{D} = StridedMatrix{WideFloat{D}}
const _WideLower{D} = Union{_WideMat{D},WidePacked{D}}           # read at and below the diagonal
@inline _lanes8(A, i::Int, j...) = (@inbounds WideFloats.WideVec(WideFloats.join_lanes(ntuple(l -> (@inline; @inbounds A[i+l-1, j...].c), Val(8)))))
@inline function _lanes8!(A, x, i::Int, j...)
    for l in 1:8; @inbounds A[i+l-1, j...] = x[l]; end
end
"Σ A[i, j] x[i] over the rows i of r."
@inline function _wide_coldot(A::_WideLower{D}, j::Int, x, r) where {D}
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

# --- packed storage ---

"y = A x, as for a `SymPacked`: every block of columns gives the products of both triangles; the sums do not depend on the threads."
function symv!(y::AbstractVector{WideFloat{D}}, A::WidePacked{D}, x::AbstractVector{WideFloat{D}}) where {D}
    M = size(A, 1); T = WideFloat{D}
    length(x) == M == length(y) || throw(DimensionMismatch("y has length $(length(y)), A is $M × $M, x has length $(length(x))"))
    M == 0 && return y
    nb = min(_SYMV_NBLK, M); cuts = [_wsplit(1, M, M, nb, b) for b in 1:nb]
    parts = [zeros(T, c2 < c1 ? 0 : M - c1 + 1) for (c1, c2) in cuts]
    pf = _prefetch(A, [c1:c2 for (c1, c2) in cuts]); next = Threads.Atomic{Int}(1)
    @sync for _ in 1:min(Threads.nthreads(), nb)
        Threads.@spawn while (b = Threads.atomic_add!(next, 1)) <= nb
            _await(pf, b)
            _wide_symv_cols!(parts[b], A, x, cuts[b]...)
            _used!(pf)
        end
    end
    _finish(pf)
    _foreach_chunk(1:M) do rows
        for i in rows
            s = zero(T)
            for b in 1:nb; c1, c2 = cuts[b]; c1 <= min(i, c2) && (s += parts[b][i-c1+1]); end
            y[i] = s
        end
    end
    _after_pass!(A)
    y
end
function _wide_symv_cols!(z, A::WidePacked{D}, x, c1::Int, c2::Int) where {D}
    M = size(A, 1); o = c1 - 1
    @inbounds for j in c1:c2
        GC.safepoint()
        xj = x[j]; X = WideFloats.WideVec(xj); s = A[j, j] * xj; v = WideFloats.WideVec(zero(xj)); i = j + 1
        while i + 7 <= M
            a = _lanes8(A, i, j); v += a * _lanes8(x, i)
            _lanes8!(z, _lanes8(z, i - o) + a * X, i - o); i += 8
        end
        for k in i:M; a = A[k, j]; s += a * x[k]; z[k-o] += a * xj; end
        z[j-o] += s + sum(v)
    end
end

# The rest works on the BigFloat storage as it is, at its precision.
_bf(A::WidePacked, x) = BigFloat(x; precision=A.P.prec)
shifted_lower!(A::WidePacked{D}, H::WidePacked{D}, S::WidePacked{D}, σ::WideFloat{D}) where {D} = (shifted_lower!(A.P, H.P, S.P, _bf(A, σ)); A)
shifted_lower(H::WidePacked{D}, S::WidePacked{D}, σ::WideFloat{D}) where {D} = shifted_lower!(WidePacked{D}(size(H, 1)), H, S, σ)
diagonal_scale!(H::WidePacked{D}, S::WidePacked{D}) where {D} = WideFloat{D}.(_at_prec(() -> diagonal_scale!(H.P, S.P), H.P))
add_lowrank_lower!(A::WidePacked{D}, V::AbstractMatrix{WideFloat{D}}, c) where {D} =
    (_at_prec(() -> add_lowrank_lower!(A.P, [_bf(A, v) for v in V], _bf(A, c)), A.P); A)
