# Products of complex matrices (2026-12-25) as real ones:
#     [Re C, Im C] ± = [Re A, Im A] · [Re B, Im B; −Im B, Re B],
# one real product with twice the inner and outer dimension, so each part of an element of C is rounded once. The Ozaki
# product takes one scale per row of A and per column of B: when the real and imaginary parts of a row or a column differ
# in size by more than `_CX_SPREAD` bits, the four products of the parts are done one by one, each with its own scales
# (a small imaginary part keeps its digits).

const _HPAnyReal = Union{_HPReal,WideFloat}
const _CX_SPREAD = 8

_cx_expo(x::MultiFloat) = (y = x._limbs[1]; iszero(y) || !isfinite(y) ? typemin(Int) : exponent(y))
_cx_expo(x) = iszero(x) || !isfinite(x) ? typemin(Int) : Int(exponent(x))

_cx_setall!(f::F, X) where {F} = (_par_rows(js -> _cx_cols!(f, X, js), 1:size(X, 2), size(X, 1)); X)
_cx_cols!(f::F, X, js) where {F} = @inbounds for j in js, i in axes(X, 1); X[i, j] = f(i, j); end

"[Re A, Im A]; `own`: with new BigFloat elements."
function _cx_parts(A::AbstractMatrix{Complex{T}}; own::Bool=false) where {T}
    M, N = size(A); R = _tmp(T, M, 2N); new(x) = own && T === BigFloat ? _bf_copy(x, precision(x)) : x
    _par_rows(1:N, M) do js
        @inbounds for j in js, i in 1:M; z = A[i, j]; R[i, j] = new(real(z)); R[i, N+j] = new(imag(z)); end
    end
    R
end
function _cx_unparts!(A::AbstractMatrix{Complex{T}}, R::Matrix{T}) where {T}
    M, N = size(A)
    _par_rows(1:N, M) do js
        @inbounds for j in js, i in 1:M; A[i, j] = Complex(R[i, j], R[i, N+j]); end
    end
    A
end

"Whether the largest real and imaginary parts in some row of [Re, Im] (dims = 1) or column (dims = 2) differ by more than `_CX_SPREAD` bits."
function _cx_apart(e::Matrix{Int}, dims::Int)
    if dims == 1
        n = size(e, 2) ÷ 2
        a = maximum(view(e, :, 1:n); dims=2); b = maximum(view(e, :, n+1:2n); dims=2)
    else
        n = size(e, 2) ÷ 2
        a = maximum(view(e, :, 1:n); dims=1); b = maximum(view(e, :, n+1:2n); dims=1)
    end
    any(((x, y),) -> x != typemin(Int) && y != typemin(Int) && abs(x - y) > _CX_SPREAD, zip(a, b))
end
_cx_expos(X::Matrix) = _cx_setall!((i, j) -> (@inbounds _cx_expo(X[i, j])), _tmp(Int, size(X)...))

"""
Exponents e_k of the rows of B, given by the exponents e of [Re B, Im B], when they spread over more than `_CX_BALANCE` bits,
else nothing: the product is then taken as (A D)(D⁻¹ B) with D = diag(2^e_k), which is exact. In the products of an LU of a
badly scaled matrix the small rows of B would lose their digits next to the large ones (as `_lu_gemm!` for real matrices).
"""
function _cx_balance(e::Matrix{Int}, ::Type{T}) where {T}
    r = vec(maximum(e; dims=2)); fin = filter(!=(typemin(Int)), r)
    isempty(fin) && return nothing
    lo, hi = extrema(fin)
    (hi - lo <= _CX_BALANCE || T <: MultiFloat && (lo < -800 || hi > 800)) && return nothing
    replace!(r, typemin(Int) => 0)
end
const _CX_BALANCE = 8
_cx_ldexp(x::MultiFloat, e::Int) = typeof(x)(map(l -> ldexp(l, e), x._limbs))
_cx_ldexp(x::BigFloat, e::Int) = (y = _bf_copy(x, precision(x)); mpfr_mul_2si!(y, y, e); y)
_cx_ldexp(x, e::Int) = ldexp(x, e)

"C ± A B on the parts C = [Re C, Im C], A = [Re A, Im A], B = [Re B, Im B]; A and B may be overwritten, the elements of C are updated in place."
function _cx_gemm!(C::Matrix{T}, A::Matrix{T}, B::Matrix{T}, sub::Bool) where {T}
    M = size(C, 1); N = size(C, 2) ÷ 2; K = size(B, 1); eB = _cx_expos(B); r = _cx_balance(eB, T)
    if r !== nothing
        _cx_setall!((i, k) -> (@inbounds _cx_ldexp(A[i, k], r[k > K ? k - K : k])), A)
        _cx_setall!((k, j) -> (@inbounds _cx_ldexp(B[k, j], -r[k])), B)
        _cx_setall!((k, j) -> (@inbounds x = eB[k, j]; x == typemin(Int) ? x : x - r[k]), eB)
    end
    re = 1:N; im = N+1:2N
    if _cx_apart(_cx_expos(A), 1) || _cx_apart(eB, 2)
        _bf_inside() do
            for (c, a, b, s) in ((re, 1:K, re, sub), (re, K+1:2K, im, !sub), (im, 1:K, im, sub), (im, K+1:2K, re, sub))
                _gemm!(view(C, :, c), view(A, :, a), view(B, :, b); sub=s)
            end
        end
    elseif _2m_ok(T, _nbits(C)) && _allfinite(A) && _allfinite(B)
        _bf_inside(() -> _auto_backend() === :ifma ? _ifma_call(_gemm_2m_ifma!, C, A, B, sub) : _gemm_2m!(C, A, B, sub))
    else
        B2 = _cx_setall!((k, j) -> (@inbounds k <= K ? B[k, j] : j <= N ? -B[k-K, N+j] : B[k-K, j-N]), _tmp(T, 2K, 2N))
        _bf_inside(() -> _gemm!(C, A, B2; sub))
    end
    C
end

function gemm_ozaki!(C::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}};
                     sub::Bool=false) where {T<:_HPAnyReal}
    M, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M, N) || throw(DimensionMismatch("C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    (M == 0 || N == 0 || K == 0) && return C
    _check_alias(C, A, B)
    _cx_small!(C, A, B, sub) && return C
    _with_tmp(() -> _cx_unparts!(C, _cx_gemm!(_cx_parts(C; own=true), _cx_parts(A), _cx_parts(B), sub)))
end
_gemm!(C::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}}; sub::Bool=false) where {T<:_HPAnyReal} =
    gemm_ozaki!(C, A, B; sub)
_cx_small!(C, A, B, sub) = false                              # MultiFloat: eight rows at a time (factor/lu_complex.jl)

_prec(A::AbstractMatrix{Complex{BigFloat}}) = isempty(A) ? precision(BigFloat) : precision(real(@inbounds A[1, 1]))
_zeros_like(A::AbstractMatrix{Complex{BigFloat}}, m, n) =
    (p = _prec(A); [Complex(BigFloat(0; precision=p), BigFloat(0; precision=p)) for _ in 1:m, _ in 1:n])

mul_ozaki(A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}}) where {T<:_HPAnyReal} = gemm_ozaki!(_zeros_like(A, size(A, 1), size(B, 2)), A, B)

function LinearAlgebra.mul!(C::StridedMatrix{Complex{T}}, A::_HPMat{Complex{T}}, B::_HPMat{Complex{T}}, α::Number, β::Number) where {T<:_HPAnyReal}
    _MATMUL[] === :generic && return invoke(LinearAlgebra.mul!, Tuple{AbstractMatrix,AbstractVecOrMat,AbstractVecOrMat,Number,Number},
                                            C, A, B, α, β)
    M, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M, N) || throw(DimensionMismatch(lazy"C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    !isempty(C) && (Base.mightalias(C, A) || Base.mightalias(C, B)) && throw(ArgumentError("output matrix must not be aliased with input matrix"))
    z() = zero(Complex{T})                                    # BigFloat: new elements at the current precision
    if iszero(β); for i in eachindex(C); C[i] = z(); end
    elseif !isone(β) || T === BigFloat; C .= C .* β; end
    iszero(α) && return C
    if isone(α) || α == -1
        gemm_ozaki!(C, A, B; sub=α == -1)
    else
        P = [z() for _ in 1:M, _ in 1:N]; gemm_ozaki!(P, A, B); C .+= P .* α
    end
    C
end
