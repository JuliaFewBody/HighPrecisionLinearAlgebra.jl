# `WidePacked`: a symmetric WideFloat matrix in the storage of a `SymPacked`.

"""
    WidePacked{D}(M; dir=nothing, evict=false)
    WidePacked(A::AbstractMatrix{WideFloat{D}})

A symmetric matrix of `WideFloat{D}` elements that stores only the lower triangle, with the words of a [`SymPacked`](@ref) (field
`P`) at the precision of the type: 48 bytes per element for `Wide256` and 80 for `Wide512`, so 3/8 of a dense matrix. The values are
rounded to that precision (a WideFloat can carry some bits more). `A[i, j]` with i < j returns `A[j, i]`. The Cholesky routines overwrite the lower triangle with the factor. `dir`,
`evict`, `spill!` and the rest are as for `SymPacked`.
"""
struct WidePacked{D} <: AbstractMatrix{WideFloat{D}}
    P::SymPacked
    WidePacked{D}(P::SymPacked) where {D} = P.prec == precision(WideFloat{D}) ? new{D}(P) : throw(ArgumentError("the precision is $(P.prec), not that of WideFloat{$D}"))
end
WidePacked{D}(M::Int; kw...) where {D} = WidePacked{D}(SymPacked(M; precision=precision(WideFloat{D}), kw...))
function WidePacked(A::AbstractMatrix{WideFloat{D}}) where {D}
    M = LinearAlgebra.checksquare(A); W = WidePacked{D}(M)
    _foreach_tri_cols(cols -> (for j in cols, i in j:M; @inbounds W[i, j] = A[i, j]; end), M)
    W
end
Base.size(A::WidePacked) = size(A.P)
Base.IndexStyle(::Type{<:WidePacked}) = IndexCartesian()
Base.@propagate_inbounds function Base.getindex(A::WidePacked{D}, i::Int, j::Int) where {D}
    @boundscheck checkbounds(A, i, j)
    P = A.P; GC.@preserve P _get(WideFloat{D}, _el(P, i, j))
end
Base.@propagate_inbounds function Base.setindex!(A::WidePacked{D}, v, i::Int, j::Int) where {D}
    @boundscheck checkbounds(A, i, j)
    P = A.P; GC.@preserve P _put!(_el(P, i, j), convert(WideFloat{D}, v))
    v
end
Base.copy(A::WidePacked{D}) where {D} = WidePacked{D}(copy(A.P))
Base.copyto!(A::WidePacked{D}, B::WidePacked{D}) where {D} = (copyto!(A.P, B.P); A)
function Base.Matrix(A::WidePacked{D}) where {D}
    M = size(A, 1); B = Matrix{WideFloat{D}}(undef, M, M)
    _foreach_tri_cols(cols -> (for j in cols, i in j:M; @inbounds B[j, i] = B[i, j] = A[i, j]; end), M)
    B
end
LinearAlgebra.tril!(A::WidePacked) = A
fresh(A::WidePacked) = copy(A)
copy_leading!(A::WidePacked{D}, L::WidePacked{D}) where {D} = (copy_leading!(A.P, L.P); A)

# on disk
spilled(A::WidePacked) = spilled(A.P)
for f in (:spill!, :release_pages!, :evict!); @eval $f(A::WidePacked, args...; kw...) = ($f(A.P, args...; kw...); A); end
_after_pass!(A::WidePacked) = _after_pass!(A.P)
_prefetch(A::WidePacked, ranges) = _prefetch(A.P, ranges)
_stream_chunks(A::WidePacked, nb::Int) = _stream_chunks(A.P, nb)

# Eight consecutive elements of a column at once: the words of the storage are transposed, cut into digits at the same bit positions, and
# shifted by the exponent of each number. The precision of a `WidePacked{D}` fits D digits with any exponent, so nothing is rounded.
@inline function _wide_eight(::Val{D}, A::WidePacked{D}, i0::Int, n::Int, j::Int) where {D}
    P = A.P
    n == 8 && i0 + 1 >= j || return WideFloats.join_lanes(ntuple(l -> (@inline; l <= n ? (@inbounds A[i0+l, j]).c : zero(WideFloat{D}).c), Val(8)))
    GC.@preserve P _eight_packed(Val(D), Val(cld(WideFloats.BITS * (D - 1) + 1, 64)), pointer(P.buf) + 8 * P.stride * _pidx(P.M, i0 + 1, j))
end
@inline _lanes8(A::WidePacked{D}, i::Int, j::Int) where {D} = WideFloats.WideVec{D}(_wide_eight(Val(D), A, i - 1, 8, j))
@inline function _eight_packed(::Val{D}, ::Val{N}, p::Ptr{UInt64}) where {D,N}
    B = WideFloats.BITS; st = 8 * (N + 1)
    head = ntuple(l -> (@inline; _dec(unsafe_load(p + st * (l - 1)))), Val(8))
    if any(h -> (@inline; abs(h[2]) >= 1 << 24), head)                                               # zero, Inf, NaN, or beyond `_fld52`
        return WideFloats.join_lanes(ntuple(l -> _get(WideFloat{D}, PElem(p + st * (l - 1), B * (D - 1) + 1)).c, Val(8)))
    end
    ex = _WI(map(h -> Int64(h[2]), head)); s = _WI(map(h -> Int64(h[1] < 0 ? -1 : 0), head))
    w = _eight_words(p + 8, st, Val(N))
    e = -_fld52(-ex); r = reinterpret(_WU, 52e - ex); up = _WU(B) - r                                # 0 ≤ r < 52
    d = ntuple(k -> (@inline; _word_digit(w, 64N - B * (D - k + 1))), Val(D))
    _WCore8{D}(ntuple(k -> (@inline; k == D ? d[D] >> r : (d[k] >> r) | ((d[min(k + 1, D)] << up) & _WMASK)), Val(D)), e, s)
end
@inline function _wide_read!(P::_WidePanel{D}, A::SymPacked, i0::Int, g::Int, c::Int, j::Int, last::Int) where {D}
    if A.prec == WideFloats.BITS * (D - 1) + 1 && 8g <= last && i0 + 8g - 7 >= j
        GC.@preserve A _wstore!(P, _eight_packed(Val(D), Val(cld(WideFloats.BITS * (D - 1) + 1, 64)), pointer(A.buf) + 8 * A.stride * _pidx(A.M, i0 + 8g - 7, j)), g, c)
    else
        for i in max(c, 8g - 7):8g; @inbounds P[i, c] = i <= last ? _wide_get(WideFloat{D}, A, i0 + i, j) : zero(WideFloat{D}); end
    end
    nothing
end
"52 bits of the numbers with the words w, from bit `pos` ≥ -52 on."
@inline function _word_digit(w::NTuple{N,_WU}, pos::Int) where {N}
    q = pos >> 6; sh = pos & 63
    lo = 0 <= q < N ? w[q+1] : _WU(0); hi = 0 <= q + 1 < N ? w[q+2] : _WU(0)
    ((lo >> sh) | ((hi << 1) << (63 - sh))) & _WMASK
end
"Words 1:N at p, p + st, ..., p + 7st: word k of the eight numbers as one vector."
@generated function _eight_words(p::Ptr{UInt64}, st::Int, ::Val{N}) where {N}
    q = quote; Base.@_inline_meta; end; w = Any[]
    for b in 0:8:N-1
        if N - b >= 8
            v = Symbol(:v, b); push!(q.args, :($v = _transposed8(($([:(vload(_WU, p + st * $l + $(8b))) for l in 0:7]...),))))
            append!(w, [:($v[$k]) for k in 1:8])
        else
            append!(w, [:(_WU(($([:(unsafe_load(p + st * $l, $(b + k))) for l in 0:7]...),))) for k in 1:N-b])
        end
    end
    push!(q.args, Expr(:tuple, w...)); q
end
@inline function _transposed8(a::NTuple{8,_WU})
    lo = Val((0, 8, 2, 10, 4, 12, 6, 14)); hi = Val((1, 9, 3, 11, 5, 13, 7, 15))
    b = ntuple(k -> (@inline; j = 2((k - 1) >> 1); shufflevector(a[j+1], a[j+2], isodd(k) ? lo : hi)), Val(8))
    lo2 = Val((0, 1, 8, 9, 4, 5, 12, 13)); hi2 = Val((2, 3, 10, 11, 6, 7, 14, 15))
    c = (shufflevector(b[1], b[3], lo2), shufflevector(b[2], b[4], lo2), shufflevector(b[1], b[3], hi2), shufflevector(b[2], b[4], hi2),
         shufflevector(b[5], b[7], lo2), shufflevector(b[6], b[8], lo2), shufflevector(b[5], b[7], hi2), shufflevector(b[6], b[8], hi2))
    lo4 = Val((0, 1, 2, 3, 8, 9, 10, 11)); hi4 = Val((4, 5, 6, 7, 12, 13, 14, 15))
    ntuple(k -> (@inline; k <= 4 ? shufflevector(c[k], c[k+4], lo4) : shufflevector(c[k-4], c[k], hi4)), Val(8))
end
