# LinearAlgebra integration for structured matrices: `Symmetric`, `Hermitian` (real elements: the same as `Symmetric`),
# `UpperTriangular`, `LowerTriangular`, `UnitUpperTriangular` and `UnitLowerTriangular` wrapping a dense strided matrix of
# MultiFloat (Float64x2 … x8) or BigFloat elements, in `A * B`, `mul!(C, A, B, α, β)`, `A * x` and `mul!(y, A, x, α, β)`.
#
# - Matrix × matrix: the structured factor is written out as a dense matrix (in parallel, O(n²)) and multiplied by the
#   dense method (Ozaki or the plain product, `matmul_method`): its O(n³) cost dominates, and the Ozaki scheme is much
#   faster than LinearAlgebra's triangular or symmetric loops even though it also multiplies the zero half.
# - Matrix × vector: read in place (writing A out would cost as much as the product), by the blocks of matvec.jl;
#   a triangular A skips its zero half, a unit diagonal adds x[k] in the place of the term k.
#
# LinearAlgebra (Julia 1.13) has no 5-argument `mul!` methods of its own for these wrappers (they go through the generic
# `mul!` and internal `_mul!`), so these methods do not create ambiguities with it. Design notes: docs/design/api.md.

const _HPStruct{T} = Union{Symmetric{T,<:StridedMatrix{T}},Hermitian{T,<:StridedMatrix{T}},
                           UpperTriangular{T,<:StridedMatrix{T}},LowerTriangular{T,<:StridedMatrix{T}},
                           UnitUpperTriangular{T,<:StridedMatrix{T}},UnitLowerTriangular{T,<:StridedMatrix{T}}}

const _HPAny{T} = Union{_HPMat{T},_HPStruct{T}}

_hp_dense(A::_HPMat) = A
function _hp_dense(A::_HPStruct{T}) where {T}
    z = zero(T); o = one(T)                 # BigFloat: one object each, at the current precision (inputs are only read)
    _hp_setall!((i, j) -> _st_el(A, i, j, z, o), Matrix{T}(undef, size(A)))
end

# element (i, j) of a structured matrix, read from its parent (no allocation; z and o stand for 0 and 1)
@inline _st_el(A::Union{Symmetric,Hermitian}, i, j, z, o) =
    (P = parent(A); (A.uplo == 'U') == (i <= j) ? P[i, j] : P[j, i])
@inline _st_el(A::UpperTriangular, i, j, z, o) = i <= j ? parent(A)[i, j] : z
@inline _st_el(A::LowerTriangular, i, j, z, o) = i >= j ? parent(A)[i, j] : z
@inline _st_el(A::UnitUpperTriangular, i, j, z, o) = i < j ? parent(A)[i, j] : i == j ? o : z
@inline _st_el(A::UnitLowerTriangular, i, j, z, o) = i > j ? parent(A)[i, j] : i == j ? o : z

function _hp_struct_mul!(C::StridedMatrix{T}, A, B, α, β) where {T}
    _MATMUL[] === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractMatrix,AbstractVecOrMat,AbstractVecOrMat,Number,Number},
                                            C, A, B, α, β)
    size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch(lazy"C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    !isempty(C) && (Base.mightalias(C, parent(A)) || Base.mightalias(C, parent(B))) &&
        throw(ArgumentError("output matrix must not be aliased with input matrix"))
    mul!(C, _hp_dense(A), _hp_dense(B), α, β)
end

LinearAlgebra.mul!(C::StridedMatrix{T}, A::_HPStruct{T}, B::_HPAny{T}, α::Number, β::Number) where {T<:_HPReal} =
    _hp_struct_mul!(C, A, B, α, β)
LinearAlgebra.mul!(C::StridedMatrix{T}, A::_HPMat{T}, B::_HPStruct{T}, α::Number, β::Number) where {T<:_HPReal} =
    _hp_struct_mul!(C, A, B, α, β)

function LinearAlgebra.mul!(y::StridedVector{T}, A::_HPStruct{T}, x::StridedVector{T}, α::Number, β::Number) where {T<:_HPReal}
    _MATMUL[] === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractVector,AbstractVecOrMat,AbstractVector,Number,Number},
                                            y, A, x, α, β)
    M, K = size(A)
    length(x) == K && length(y) == M ||
        throw(DimensionMismatch(lazy"y has length $(length(y)), A has size $(size(A)), x has length $(length(x))"))
    !isempty(y) && (Base.mightalias(y, parent(A)) || Base.mightalias(y, x)) &&
        throw(ArgumentError("output vector must not be aliased with input"))
    _hp_mv!(y, A, x, α, β)
end

# rows lo:hi of column k (within the block is) that hold stored elements, and whether the unit diagonal adds x[k]
@inline _st_rows(A::Union{Symmetric,Hermitian}, k, i0, i1) = (i0, i1, false)
@inline _st_rows(A::UpperTriangular, k, i0, i1) = (i0, min(i1, k), false)
@inline _st_rows(A::LowerTriangular, k, i0, i1) = (max(i0, k), i1, false)
@inline _st_rows(A::UnitUpperTriangular, k, i0, i1) = (i0, min(i1, k - 1), i0 <= k <= i1)
@inline _st_rows(A::UnitLowerTriangular, k, i0, i1) = (max(i0, k + 1), i1, i0 <= k <= i1)

# s[i - i0 + 1] += Σ_{k ∈ ks} A[i, k] x[k] (axpy order: each row adds its terms in increasing k)
@inline function _mv_acc!(s, A::_HPStruct, x, is, ks)
    i0 = first(is); i1 = last(is); z = nothing
    @inbounds for k in ks
        xk = x[k]; lo, hi, d = _st_rows(A, k, i0, i1)
        for i in lo:hi
            s[i - i0 + 1] += _st_el(A, i, k, z, z) * xk
        end
        d && (s[k - i0 + 1] += xk)
    end
end

@inline function _mv_acc!(s::Vector{BigFloat}, A::_HPStruct{BigFloat}, x, is, ks)
    i0 = first(is); i1 = last(is); z = nothing
    @inbounds for k in ks
        xk = x[k]; lo, hi, d = _st_rows(A, k, i0, i1)
        for i in lo:hi
            t = s[i - i0 + 1]; mpfr_fma!(t, _st_el(A, i, k, z, z), xk, t)
        end
        d && (t = s[k - i0 + 1]; mpfr_add!(t, t, xk))
    end
end
