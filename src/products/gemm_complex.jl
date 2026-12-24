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

"Whether the largest real and imaginary parts of some row (f(i, k), k ≤ K) differ by more than `_CX_SPREAD` bits."
function _cx_apart(f::F, M::Int, K::Int) where {F}
    for i in 1:M
        a = b = typemin(Int)
        for k in 1:K; z = f(i, k); a = max(a, _cx_expo(real(z))); b = max(b, _cx_expo(imag(z))); end
        a == typemin(Int) || b == typemin(Int) || abs(a - b) > _CX_SPREAD && return true
    end
    false
end

"""
Exponents e_k of the rows of B when they spread over more than `_CX_BALANCE` bits, else nothing: the product is then taken as
(A D)(D⁻¹ B) with D = diag(2^e_k), which is exact. In the products of an LU of a badly scaled matrix the small rows of B would
lose their digits next to the large ones (as `_lu_gemm!` for real matrices).
"""
function _cx_balance(getB::F, ::Type{T}, K::Int, N::Int) where {F,T}
    e = [maximum(j -> (z = getB(k, j); max(_cx_expo(real(z)), _cx_expo(imag(z)))), 1:N) for k in 1:K]
    fin = filter(!=(typemin(Int)), e)
    isempty(fin) && return nothing
    lo, hi = extrema(fin)
    (hi - lo <= _CX_BALANCE || T <: MultiFloat && (lo < -800 || hi > 800)) && return nothing
    replace!(e, typemin(Int) => 0)
end
const _CX_BALANCE = 8
_cx_scale(z, ::Nothing, k, s) = z
_cx_scale(z, e::Vector{Int}, k, s) = Complex(_cx_ldexp(real(z), s * e[k]), _cx_ldexp(imag(z), s * e[k]))
_cx_ldexp(x::MultiFloat, e::Int) = typeof(x)(map(l -> ldexp(l, e), x._limbs))
_cx_ldexp(x::BigFloat, e::Int) = (y = _bf_copy(x, precision(x)); mpfr_mul_2si!(y, y, e); y)
_cx_ldexp(x, e::Int) = ldexp(x, e)

_cx_new(x) = x
_cx_new(x::BigFloat) = _bf_copy(x, precision(x))              # the products update the elements of C in place
_cx_setall!(f::F, X) where {F} = (_par_rows(js -> _cx_cols!(f, X, js), 1:size(X, 2), size(X, 1)); X)
_cx_cols!(f::F, X, js) where {F} = @inbounds for j in js, i in axes(X, 1); X[i, j] = f(i, j); end

"C ± A B, with the elements of the complex M×N, M×K and K×N matrices read by getC, getA, getB and written by setC(i, j, z)."
function _cx_gemm!(::Type{T}, getC::FC, setC::FS, getA0::FA, getB0::FB, M::Int, N::Int, K::Int, sub::Bool) where {T,FC,FS,FA,FB}
    e = _cx_balance(getB0, T, K, N)
    getA = (i, k) -> _cx_scale(getA0(i, k), e, k, 1); getB = (k, j) -> _cx_scale(getB0(k, j), e, k, -1)
    apart = _cx_apart(getA, M, K) || _cx_apart((j, k) -> getB(k, j), N, K)
    Cr = _cx_setall!((i, j) -> _cx_new(j <= N ? real(getC(i, j)) : imag(getC(i, j - N))), Matrix{T}(undef, M, 2N))
    Ar = _cx_setall!((i, k) -> k <= K ? real(getA(i, k)) : imag(getA(i, k - K)), Matrix{T}(undef, M, 2K))
    if apart
        Br = _cx_setall!((k, j) -> j <= N ? real(getB(k, j)) : imag(getB(k, j - N)), Matrix{T}(undef, K, 2N))
        re = 1:N; im = N+1:2N
        _bf_inside() do
            for (c, a, b, s) in ((re, 1:K, re, sub), (re, K+1:2K, im, !sub), (im, 1:K, im, sub), (im, K+1:2K, re, sub))
                _gemm!(view(Cr, :, c), view(Ar, :, a), view(Br, :, b); sub=s)
            end
        end
    else
        Br = _cx_setall!(Matrix{T}(undef, 2K, 2N)) do k, j
            k <= K ? (j <= N ? real(getB(k, j)) : imag(getB(k, j - N))) :
                     (j <= N ? -imag(getB(k - K, j)) : real(getB(k - K, j - N)))
        end
        _bf_inside(() -> _gemm!(Cr, Ar, Br; sub))
    end
    _par_rows(js -> (for j in js, i in 1:M; setC(i, j, Complex(Cr[i, j], Cr[i, N+j])); end), 1:N, M)
    nothing
end

function gemm_ozaki!(C::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}};
                     sub::Bool=false) where {T<:_HPAnyReal}
    M, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M, N) || throw(DimensionMismatch("C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    (M == 0 || N == 0 || K == 0) && return C
    _check_alias(C, A, B)
    _cx_small!(C, A, B, sub) && return C
    _cx_gemm!(T, (i, j) -> (@inbounds C[i, j]), (i, j, z) -> (@inbounds C[i, j] = z), (i, k) -> (@inbounds A[i, k]),
              (k, j) -> (@inbounds B[k, j]), M, N, K, sub)
    C
end
_gemm!(C::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}}; sub::Bool=false) where {T<:_HPAnyReal} =
    gemm_ozaki!(C, A, B; sub)
_cx_small!(C, A, B, sub) = false                              # MultiFloat: eight rows at a time (factor/lu_complex.jl)

_prec(A::AbstractMatrix{Complex{BigFloat}}) = isempty(A) ? precision(BigFloat) : precision(real(@inbounds A[1, 1]))
_zeros_like(A::AbstractMatrix{Complex{BigFloat}}, m, n) =
    (p = _prec(A); [Complex(BigFloat(0; precision=p), BigFloat(0; precision=p)) for _ in 1:m, _ in 1:n])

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
