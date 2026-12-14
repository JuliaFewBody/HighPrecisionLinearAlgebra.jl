# LinearAlgebra integration, matrix × vector: after `using HighPrecisionLinearAlgebra`, `A * x` and `mul!(y, A, x[, α, β])`
# for MultiFloat (Float64x2 … Float64x8) or BigFloat elements (A dense strided, or the transpose/adjoint of one) run the
# plain product in parallel. Every element of A is used once, so the Ozaki scheme, which first turns each element of A
# into one residue per modulus, cannot be faster here. Design notes: docs/design/api.md.
#
# The work is cut into blocks of rows and, when there are few rows, of the K terms. The blocks depend only on the sizes
# and partial sums are added in a fixed order, so the result does not depend on the number of threads.
# `set_matmul!(:generic)` restores LinearAlgebra's own method, as for matrix products.

function LinearAlgebra.mul!(y::StridedVector{T}, A::_HPMat{T}, x::StridedVector{T}, α::Number, β::Number) where {T<:_HPReal}
    _MATMUL[] === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractVector,AbstractVecOrMat,AbstractVector,Number,Number},
                                            y, A, x, α, β)
    M, K = size(A)
    length(x) == K && length(y) == M ||
        throw(DimensionMismatch(lazy"y has length $(length(y)), A has size $(size(A)), x has length $(length(x))"))
    !isempty(y) && (Base.mightalias(y, A) || Base.mightalias(y, x)) && throw(ArgumentError("output vector must not be aliased with input"))
    _hp_mv!(y, A, x, α, β)
end

const _MV_RB = 256      # rows per block
const _MV_KMIN = 512    # fewest terms per block when the K terms are split

"Row-block size, number of row blocks and number of K blocks for an M×K matrix (fixed by the sizes alone)."
function _mv_blocks(M::Int, K::Int)
    nrb = cld(M, _MV_RB)
    nkb = nrb >= 32 ? 1 : clamp(fld(32, nrb), 1, max(1, fld(K, _MV_KMIN)))
    nrb, nkb
end

_mv_zero(::Type{T}, prec) where {T} = zero(T)
_mv_zero(::Type{BigFloat}, prec) = BigFloat(0; precision=prec)

# s[t] += Σ_{k ∈ ks} A[is[t], k] x[k]: a column-major A is read down its columns (axpy order),
# a transposed one along the columns of its parent (dot order). Both add the terms in increasing k.
@inline function _mv_acc!(s, A::StridedMatrix, x, is, ks)
    @inbounds for k in ks
        xk = x[k]
        for t in eachindex(is)
            s[t] += A[is[t], k] * xk
        end
    end
end

# Four rows at a time: four independent chains of additions (each row still adds its terms in increasing k).
@inline function _mv_acc!(s, A::Union{Transpose,Adjoint}, x, is, ks)   # real elements: adjoint = transpose
    P = parent(A)
    n = length(is); t = 1
    @inbounds while t + 3 <= n
        i = is[t]; a1 = s[t]; a2 = s[t+1]; a3 = s[t+2]; a4 = s[t+3]
        for k in ks
            xk = x[k]
            a1 += P[k, i] * xk; a2 += P[k, i+1] * xk; a3 += P[k, i+2] * xk; a4 += P[k, i+3] * xk
        end
        s[t] = a1; s[t+1] = a2; s[t+2] = a3; s[t+3] = a4
        t += 4
    end
    @inbounds while t <= n
        i = is[t]; a = s[t]
        for k in ks; a += P[k, i] * x[k]; end
        s[t] = a; t += 1
    end
end

# BigFloat: one correctly rounded fused multiply-add per term, into the accumulator (no allocation per term).
@inline function _mv_acc!(s::Vector{BigFloat}, A::StridedMatrix{BigFloat}, x, is, ks)
    @inbounds for k in ks
        xk = x[k]
        for t in eachindex(is)
            mpfr_fma!(s[t], A[is[t], k], xk, s[t])
        end
    end
end

@inline function _mv_acc!(s::Vector{BigFloat}, A::Union{Transpose{BigFloat},Adjoint{BigFloat}}, x, is, ks)
    P = parent(A)
    @inbounds for t in eachindex(is)
        i = is[t]; a = s[t]
        for k in ks; mpfr_fma!(a, P[k, i], x[k], a); end
    end
end

# y[i] = α s + β y[i] (β = 0: y[i] is not read). BigFloat: always a new object at the current precision.
@inline function _mv_out(::Type{T}, s, yi, α, β) where {T}
    r = isone(α) ? s : α == -1 ? -s : T(α) * s
    iszero(β) ? r : isone(β) ? r + yi : r + T(β) * yi
end

@inline function _mv_out(::Type{BigFloat}, s, yi, α, β)
    r = isone(α) ? s : α == -1 ? -s : BigFloat(α) * s        # s is a new accumulator at the current precision
    iszero(β) ? r : isone(β) ? r + yi : r + BigFloat(β) * yi
end

"Run f(b) for b = 1:n, in parallel when `par` (blocks taken in turn by nthreads tasks)."
function _mv_foreach(f::F, n::Int, par::Bool) where {F}
    nt = min(Threads.nthreads(), n)
    if !par || nt <= 1
        for b in 1:n; f(b); end
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:nt
        Threads.@spawn while (b = Threads.atomic_add!(next, 1)) <= n
            f(b)
        end
    end
    nothing
end

function _hp_mv!(y::StridedVector{T}, A, x, α, β) where {T}
    M, K = size(A)
    M == 0 && return y
    prec = T === BigFloat ? precision(BigFloat) : 0
    if iszero(α)                                  # LinearAlgebra's convention: A and x are not used
        for i in eachindex(y)
            y[i] = iszero(β) ? _mv_zero(T, prec) : _mv_out(T, _mv_zero(T, prec), y[i], 1, β)
        end
        return y
    end
    nrb, nkb = _mv_blocks(M, K)
    kc = cld(K, nkb)
    par = Threads.nthreads() > 1 && Float64(M) * K * (T === BigFloat ? 8 : 1) >= _MIN_WORK
    rows(r) = (r - 1) * _MV_RB + 1 : min(r * _MV_RB, M)
    if nkb == 1
        _mv_foreach(nrb, par) do r
            is = rows(r)
            s = T[_mv_zero(T, prec) for _ in is]
            _mv_acc!(s, A, x, is, 1:K)
            @inbounds for t in eachindex(is)
                i = is[t]; y[i] = _mv_out(T, s[t], iszero(β) ? s[t] : y[i], α, β)
            end
        end
    else
        S = Matrix{T}(undef, M, nkb)              # partial sums over the K blocks
        _mv_foreach(nrb * nkb, par) do j
            r, b = divrem(j - 1, nkb) .+ 1
            is = rows(r); ks = (b - 1) * kc + 1 : min(b * kc, K)
            s = T[_mv_zero(T, prec) for _ in is]
            isempty(ks) || _mv_acc!(s, A, x, is, ks)
            @inbounds for t in eachindex(is); S[is[t], b] = s[t]; end
        end
        _mv_foreach(nrb, par) do r
            @inbounds for i in rows(r)
                s = S[i, 1]
                for b in 2:nkb; s += S[i, b]; end          # fixed order: independent of the threads
                y[i] = _mv_out(T, s, iszero(β) ? s : y[i], α, β)
            end
        end
    end
    y
end
