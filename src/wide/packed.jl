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
