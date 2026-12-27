# LinearAlgebra integration: after `using HighPrecisionLinearAlgebra`, `A * B` and `mul!(C, A, B[, α, β])` for matrices of
# MultiFloat (Float64x2 … Float64x4) or BigFloat elements use the Ozaki scheme, or the threaded plain product when that is
# faster (`matmul_method`).
#
# This adds methods to LinearAlgebra.mul! for element types defined elsewhere (type piracy), restricted to dense strided
# matrices (and their transposes) of one element type; `set_matmul!(:generic)` restores LinearAlgebra's own method.

const _HPReal = Union{BigFloat,MultiFloat{Float64,2},MultiFloat{Float64,3},MultiFloat{Float64,4}}

const _HPMat{T} = Union{StridedMatrix{T},Transpose{T,<:StridedMatrix{T}},Adjoint{T,<:StridedMatrix{T}}}

const _MATMUL = Ref(:auto)

"""
    set_matmul!(mode) -> previous mode

How `mul!` and `*` multiply MultiFloat and BigFloat matrices: `:auto` (default; `matmul_method` chooses), `:ozaki`
(always `gemm_ozaki!`), `:naive` (always the threaded plain product `gemm_mt!`), or `:generic` (LinearAlgebra's own
method, as without this package). The environment variable `HPLA_MATMUL` sets the mode when the package is loaded.
"""
function set_matmul!(mode::Symbol)
    mode in (:auto, :ozaki, :naive, :generic) || throw(ArgumentError("unknown matmul mode $mode (:auto, :ozaki, :naive, :generic)"))
    old = _MATMUL[]; _MATMUL[] = mode
    old
end

"""
    matmul_method(T, M, N, K) -> :ozaki or :naive

The method `mul!` uses in the mode `:auto` for an M×K times K×N product with elements of type T (BigFloat: at the
current `precision(BigFloat)`): the Ozaki scheme (`gemm_ozaki!`) or the threaded plain product (`gemm_mt!`), whichever a
calibrated time model (`matmul_time`) predicts to be faster. With 8 threads and SME (Apple M6) the Ozaki scheme wins
from n ≈ 150 (Float64x2), 85 (Float64x3), 60 (Float64x4) and 32–40 (BigFloat) for square matrices.
"""
function matmul_method(::Type{T}, M::Integer, N::Integer, K::Integer; bits::Integer=_matmul_bits(T)) where {T}
    min(M, N, K) == 0 && return :naive
    Float64(M) * N * K < 4096 && return :naive                    # below 16³ the plain product takes microseconds
    matmul_time(T, M, N, K, :ozaki; bits) < matmul_time(T, M, N, K, :naive; bits) ? :ozaki : :naive
end

"""
    matmul_time(T, M, N, K, method) -> seconds

Predicted time of an M×K times K×N product with `gemm_ozaki!` (`:ozaki`) or `gemm_mt!` (`:naive`), from a model
calibrated on Apple M6 with 8 threads (benchmark/gemm/crossover.jl): the plain product does
M N K multiply-adds at a rate per thread that depends on the type; one Ozaki II call costs a fixed `_OZ_T0`, then
c(bits)·nm·(M K + K N + M N) for the residues and the reconstruction, and nm M N K / r for the exact products (nm moduli).
Only meant for choosing a method: errors of ±30% near the crossover cost little.
`bits` (both functions): the precision; for BigFloat by default the current `precision(BigFloat)`.
"""
function matmul_time(::Type{T}, M::Integer, N::Integer, K::Integer, method::Symbol; bits::Integer=_matmul_bits(T)) where {T}
    nt = _nthreads(); w = Float64(M) * N * K
    method === :naive && return w / (_naive_rate(T, bits) * nt)
    method === :ozaki || throw(ArgumentError("unknown method $method"))
    sme = has_sme(); nm = _crt_nprimes(bits, K; pbits=sme ? 16 : 0)
    r = sme ? 0.6e12 : 0.02e12 * nt                                # SME int16 products / FP64 dgemm on the CPU
    c = (0.6 + 0.0006bits) * 1e-9 * 8 / nt                         # residues and reconstruction per element and modulus
    _OZ_T0 + c * nm * (Float64(M) * K + Float64(K) * N + Float64(M) * N) + nm * w / r
end

const _OZ_T0 = 1.8e-4      # fixed cost of one gemm_ozaki! call (s): task switches, BLAS threads, SME start

_matmul_bits(::Type{BigFloat}) = precision(BigFloat)
_matmul_bits(::Type{T}) where {T} = nbits_of(T)

"""
C ← C ± A B for the factorizations (LU, QR, triangular solves): elements updated in place (BigFloat: C's elements must be
distinct objects), the method chosen by the same time model as `mul!` (`matmul_method`, BigFloat at the precision of A);
other element types use `gemm_ozaki!` for long inner products and `gemm_mt!` otherwise.
"""
function _gemm!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}; sub::Bool=false) where {T}
    M, K = size(A); N = size(B, 2)
    if _gemm_ozaki(A, M, N, K)
        _late(gemm_ozaki!, _block(C), _block(A), _block(B); sub)
    else
        _crt_plain(() -> _late(gemm_mt!, _block(C), _block(A), _block(B); sub), C)
    end
    C
end

"Whether `_gemm!` multiplies an M×K block like A (BigFloat: at the precision of A) by a K×N block with `gemm_ozaki!`."
function _gemm_ozaki(A::AbstractMatrix{T}, M::Int, N::Int, K::Int) where {T}
    if T <: Union{_HPReal,WideFloat}
        _MATMUL[] === :naive ? false : _MATMUL[] === :ozaki ? true :
            matmul_method(T <: WideFloat ? BigFloat : T, M, N, K; bits=T === BigFloat ? _prec(A) : nbits_of(T)) === :ozaki
    else
        T <: MultiFloat && K >= 32 && M * N >= 1024
    end
end

"""
    mul_ozaki(A, B)

A B as a new matrix (Ozaki scheme when it pays). For BigFloat the result has the precision of A[1, 1] (`A * B` uses
`precision(BigFloat)`).
"""
# The output is made here with new element objects, so the entry of gemm_ozaki!/gemm_mt! need not renew them again
# (2026-12-12 review: +64% bytes per product in eigen_refine, svd_refine and inv_ozaki).
mul_ozaki(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T} =
    _bf_inside(() -> _gemm!(_zeros_like(A, size(A, 1), size(B, 2)), A, B))

# multiply-adds per second per thread of gemm_mt!: MultiFloat (Float64x2 0.53·10^9, x3 0.13·10^9, x4 0.053·10^9) and
# MPFR (one fma: 57 ns at 216 bits, 85 ns at 512, 178 ns at 1024)
_naive_rate(::Type{MultiFloat{Float64,N}}, bits) where {N} = 0.525e9 * (2 / N)^3.3
function _naive_rate(::Type{BigFloat}, bits)
    t = bits <= 512 ? 57 + (bits - 216) * 0.0946 : 85 + (bits - 512) * 0.182
    1 / (max(t, 40) * 1e-9)
end

"""
The start of the methods of `mul!(C, A, B, α, β)`, B and C matrices or vectors. true: LinearAlgebra's method has done the work
(`set_matmul!(:generic)`); false: the sizes are right, C shares no memory with A and B, and the work is still to do.
"""
function _mul_generic!(C, A, B, α, β)
    if _MATMUL[] === :generic
        Ts = C isa AbstractVector ? Tuple{AbstractVector,AbstractVecOrMat,AbstractVector,Number,Number} :
             Tuple{AbstractMatrix,AbstractVecOrMat,AbstractVecOrMat,Number,Number}
        _generic(LinearAlgebra.mul!, Ts, C, A, B, α, β)
        return true
    end
    size(A, 2) == size(B, 1) && size(C, 1) == size(A, 1) && size(C, 2) == size(B, 2) ||
        throw(DimensionMismatch(lazy"output of size $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    !isempty(C) && (Base.mightalias(C, _stored(A)) || Base.mightalias(C, _stored(B))) &&
        throw(ArgumentError("the output must not share memory with A or B"))
    false
end
_stored(A) = A                      # the array with the elements of a structured matrix: products/structured.jl

function LinearAlgebra.mul!(C::StridedMatrix{T}, A::_HPMat{T}, B::_HPMat{T}, α::Number, β::Number) where {T<:_HPReal}
    _mul_generic!(C, A, B, α, β) || _hp_mul!(C, A, B, α, β, _mul_method(T, C, A))
    C
end
"The method of `mul!` for C = A B: as set, or by the time model."
_mul_method(::Type{T}, C, A; kw...) where {T} = _MATMUL[] === :auto ? matmul_method(T, size(C)..., size(A, 2); kw...) : _MATMUL[]

_hp_gemm!(C, A, B, sub, meth) = meth === :ozaki ? _late(gemm_ozaki!, C, A, B; sub) : gemm_mt!(C, A, B; sub)

# MultiFloat and WideFloat: bits types, computed in place.
function _hp_mul!(C::StridedMatrix{T}, A, B, α, β, meth) where {T}
    iszero(β) ? fill!(C, zero(T)) : isone(β) || (C .*= T(β))
    if isone(α) || α == -1
        _hp_gemm!(C, A, B, α == -1, meth)
    elseif !iszero(α)
        P = zeros(T, size(C)); _hp_gemm!(P, A, B, false, meth)
        C .+= T(α) .* P
    end
    C
end

"C[i, j] = f(i, j) for all elements, by columns: in parallel chunks when C is large."
function _hp_setall!(f::F, C) where {F}
    cols(js) = (@inbounds for j in js, i in axes(C, 1)
                    C[i, j] = f(i, j)
                end)
    if length(C) < _MIN_WORK
        size(C, 2) > 0 && cols(axes(C, 2))
    else
        _foreach_chunk(cols, axes(C, 2))
    end
    C
end

# BigFloat: values are treated as immutable in Julia, so C gets new element objects (references to the old ones elsewhere
# keep their values), at the current `precision(BigFloat)` like LinearAlgebra's generic method.
function _hp_mul!(C::StridedMatrix{BigFloat}, A, B, α, β, meth)
    prec = precision(BigFloat)
    if iszero(β)
        _hp_setall!((i, j) -> BigFloat(0; precision=prec), C)
    else
        b = BigFloat(β; precision=prec)
        _hp_setall!((i, j) -> b * C[i, j], C)
    end
    if isone(α) || α == -1
        _bf_inside(() -> _hp_gemm!(C, A, B, α == -1, meth))          # C's elements are new objects already
    elseif !iszero(α)
        P = _hp_setall!((i, j) -> BigFloat(0; precision=prec), Matrix{BigFloat}(undef, size(C)))
        _bf_inside(() -> _hp_gemm!(P, A, B, false, meth))
        a = BigFloat(α; precision=prec)
        _hp_setall!((i, j) -> C[i, j] + a * P[i, j], C)
    end
    C
end

"""
Forget what was found at run time: the SME kernel library and its function pointers, the IFMA test, the scratch pools.
Called by `__init__` and after the precompile workload (src/precompile.jl), so that nothing found while the package
image was generated is used in another process.
"""
function _reset_runtime_state!()
    _SME_STATE[] = 0; _SME_FPTR[] = C_NULL; _SME_START[] = C_NULL; _SME_WAIT[] = C_NULL
    _HAS_IFMA[] = nothing
    empty!(_SME_RT_POOL)
    nothing
end

function __init__()
    _reset_runtime_state!()                  # nothing found while the package image was generated is valid here
    m = get(ENV, "HPLA_MATMUL", "")
    if !isempty(m)                           # a wrong value warns instead of stopping the package from loading
        try
            set_matmul!(Symbol(m))
        catch e
            e isa ArgumentError || rethrow()
            @warn "HPLA_MATMUL=$m is not a matmul mode; using :auto" exception = e
        end
    end
    nothing
end
