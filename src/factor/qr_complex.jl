# Householder QR of complex matrices, eight rows at a time on the blocks of lu_complex.jl, for MultiFloat and WideFloat elements; BigFloat goes
# through WideFloat. The conventions are LinearAlgebra's: Hⱼ = I − τⱼ vⱼ vⱼᴴ, A = H₁ H₂ ⋯ R with a real diagonal of R. For a block of
# columns Q = I − V T Vᴴ. V is kept with its ones and zeros, and T as S = −Tᴴ (lower triangular), so that every update has the form
# C −= A B of `_l_gemm!`: Qᴴ C = C − V (−S (Vᴴ C)).

function _lzeros(::Type{T}, m::Int, n::Int) where {T}
    L = _Lanes{T}(m, n); z = zero(Complex{T})
    @inbounds for j in 1:n, i in 1:8cld(m, 8); _lset!(L, z, i, j); end
    L
end
_lclear!(L::_Lanes{T}, rs, js) where {T} = (z = zero(Complex{T}); @inbounds(for j in js, i in rs; _lset!(L, z, i, j); end); L)

@inline _vconjmul(x, y) = (x[1] * y[1] + x[2] * y[2], x[1] * y[2] - x[2] * y[1])
@inline _vadd2(x, y) = (x[1] + y[1], x[2] + y[2])
@inline _vscale(x::_MV{N}, s::Float64) where {N} = _MV{N}(map(l -> l * s, x._limbs))
@inline _vscale(x::WideVec, s::Float64) = x
"The sum of the eight numbers; t: a block for them."
_lanesum(x, t::_Lanes) = (_vset!(t, x, 1, 1); s = @inbounds(_lget(t, 1, 1)); (@inbounds for i in 2:8; s += _lget(t, i, 1); end); s)
"Σ conj(A[bs, i]) B[bs, j]."
@inline function _ldot(A, B, bs, i::Int, j::Int, t)
    b1 = first(bs); s = _vconjmul(_vget(A, b1, i), _vget(B, b1, j))
    @inbounds for b in b1+1:last(bs); s = _vadd2(s, _vconjmul(_vget(A, b, i), _vget(B, b, j))); end
    _lanesum(s, t)
end

"W[ks, js] ← V[rs, ks]ᴴ C[rs, js]; rs starts a block and ends the matrix, or ends a block."
function _l_dot!(W::_Lanes{T}, V::_Lanes{T}, C::_Lanes{T}, rs, ks, js) where {T<:_LReal}
    (isempty(ks) || isempty(js)) && return nothing
    if _clu_ozaki(T, length(ks), length(js), length(rs))
        _with_tmp() do
            k = length(ks); n = length(js); m = length(rs)
            P = _tmp(T, k, 2m)
            _par_rows(1:m, k) do cs
                @inbounds for c in cs, i in 1:k; z = _lget(V, rs[c], ks[i]); P[i, c] = real(z); P[i, m+c] = -imag(z); end
            end
            X = _tmp(T, k, 2n); fill!(X, zero(T))
            _lunparts!(W, _cx_gemm!(X, P, _lparts(C, rs, js), false), ks, js)
        end
        return nothing
    end
    if length(ks) >= 8 && length(js) >= 4                       # −Vᴴ by rows, eight at a time
        _with_tmp() do
            P = _Lanes{T}(last(ks), last(rs)); k8 = first(ks):8cld(last(ks), 8)
            _par_rows(rs, length(ks)) do cs
                @inbounds for c in cs, i in k8; _lset!(P, i <= last(ks) ? -conj(_lget(V, c, i)) : zero(Complex{T}), i, c); end
            end
            _lclear!(W, k8, js); _lv_gemm!(W, P, C, _lblocks(ks), rs, js)
        end
        return nothing
    end
    bs = _lblocks(rs)
    f(cols) = (t = _Lanes{T}(8, 1); for j in cols, i in ks; @inbounds _lset!(W, _ldot(V, C, bs, i, j, t), i, j); end)
    _nthreads() == 1 || 8 * length(bs) * length(ks) * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
    nothing
end

"""
The reflectors of the columns cs .+ o (≤ 8, from a multiple of 8, plus 1) of A, from row first(cs) + o on: R stays in A; V (rows as A, columns of the
block) and S = −Tᴴ get their columns cs.
"""
function _lqr_panel!(A::_Lanes{T}, V::_Lanes{T}, S::_Lanes{T}, cs, o::Int) where {T<:_LReal}
    nb = _lblockcount(A); b0 = (first(cs) + o - 1) >> 3 + 1; bs = b0:nb; t = _Lanes{T}(8, 1); one_ = one(Complex{T}); z0 = _vsame(zero(Complex{T}))
    for c0 in cs
        j = c0 + o; r = (j - 1) & 7 + 1; s = _lnormscale(A, bs, j, r); α = @inbounds _lget(A, j, j)
        ν = _lqr_norm(A, bs, j, r, s, t)
        if iszero(ν)
            τ = d = zero(Complex{T}); R = α
        else
            sν = real(α) < 0 ? -ν : ν; β = α * s + sν; τ = β / sν; d = _cdiv(one_, β) * s; R = Complex(-sν / s, zero(T))
        end
        dv = _vsame(d); u = _vpick(_V8I == r, _vsame(one_), z0)
        @inbounds for b in bs
            x = _vmul(_vget(A, b, j), dv)
            _vset!(V, b == b0 ? _vpick(_V8I > r, x, u) : x, b, c0)
        end
        @inbounds _lset!(A, R, j, j); @inbounds _lset!(S, -conj(τ), c0, c0)
        for c in c0+1:last(cs)
            _lreflect!(A, V, bs, c0, c + o, conj(τ), t)
        end
    end
    _ls_fill!(S, V, cs, bs, t)
end
function _lreflect!(A, V, bs, c0::Int, j::Int, τc, t)
    w = _vsame(τc * _ldot(V, A, bs, c0, j, t))
    @inbounds for b in bs; _vset!(A, _vsub(_vget(A, b, j), _vmul(_vget(V, b, c0), w)), b, j); end
end
"s times the norm of column j from row r of the first block on."
function _lqr_norm(A::_Lanes{T}, bs, j::Int, r::Int, s::Float64, t) where {T}
    z = _vsame(zero(Complex{T})); x = _vpick(_V8I >= r, @inbounds(_vget(A, first(bs), j)), z); a = z[1]
    y1 = _vscale(x[1], s); y2 = _vscale(x[2], s); a += y1 * y1 + y2 * y2
    @inbounds for b in first(bs)+1:last(bs)
        x = _vget(A, b, j); y1 = _vscale(x[1], s); y2 = _vscale(x[2], s); a += y1 * y1 + y2 * y2
    end
    sqrt(real(_lanesum((a, z[2]), t)))
end
"The power of 2 that brings the largest element from row r of the first block on to about 1 (WideFloat: 1, no overflow)."
function _lnormscale(A::_Lanes{T}, bs, j::Int, r::Int) where {N,T<:MultiFloat{Float64,N}}
    m = 0.0
    @inbounds for b in bs, i in (b == first(bs) ? r : 1):8; m = max(m, abs(A.P[i, 1, b, j]), abs(A.P[i, N+1, b, j])); end
    iszero(m) || !isfinite(m) ? 1.0 : ldexp(1.0, -clamp(exponent(m), -1000, 1000))
end
_lnormscale(::_Lanes{<:WideFloat}, bs, j::Int, r::Int) = 1.0

"The elements below the diagonal of S for the columns cs (≤ 8) from its diagonal, row by row: S₂₁ = S₂₂ (V₂ᴴ V₁) S₁₁."
function _ls_fill!(S::_Lanes{T}, V::_Lanes{T}, cs, bs, t) where {T}
    @inbounds for j in first(cs)+1:last(cs)
        d = _lget(S, j, j); g = [_ldot(V, V, bs, j, i, t) for i in first(cs):j-1]
        for i in first(cs):j-1
            x = zero(Complex{T}); for k in i:j-1; x += g[k-first(cs)+1] * _lget(S, k, i); end
            _lset!(S, d * x, j, i)
        end
    end
end
"S₂₁ = S₂₂ (V₂ᴴ V₁) S₁₁."
function _ls_join!(S::_Lanes, V::_Lanes, W::_Lanes, W2::_Lanes, c1, c2, o::Int)
    _l_dot!(W, V, V, first(c2)+o:V.m, c2, c1); _lclear!(W2, c2, c1); _l_gemm!(W2, S, W, c2, c2, c1)
    _lclear!(S, c2, c1); _l_gemm!(S, W2, S, c2, c1, c1)
end
"C[:, js] ← Qᴴ C[:, js] for the reflectors cs of a block; with −T in place of S: Q C."
function _lq_apply!(C::_Lanes, V::_Lanes, S::_Lanes, W::_Lanes, W2::_Lanes, cs, o::Int, js)
    isempty(js) && return nothing
    rs = first(cs)+o:C.m
    _l_dot!(W, V, C, rs, cs, js); _lclear!(W2, cs, js); _l_gemm!(W2, S, W, cs, cs, js); _l_gemm!(C, V, W2, rs, cs, js)
end
function _lqr!(A::_Lanes{T}, V::_Lanes{T}, S::_Lanes{T}, W::_Lanes{T}, W2::_Lanes{T}, cs, o::Int) where {T<:_LReal}
    n = length(cs)
    n <= 8 && return _lqr_panel!(A, V, S, cs, o)
    h = 8 * cld(n, 16); c1 = cs[1:h]; c2 = cs[h+1:end]
    _lqr!(A, V, S, W, W2, c1, o)
    _lq_apply!(A, V, S, W, W2, c1, o, c2 .+ o)
    _lqr!(A, V, S, W, W2, c2, o)
    _ls_join!(S, V, W, W2, c1, c2, o)
end
"S of a block from its diagonal."
function _ls_all!(S::_Lanes{T}, V::_Lanes{T}, W::_Lanes{T}, W2::_Lanes{T}, cs, o::Int) where {T}
    n = length(cs); n <= 8 && return _ls_fill!(S, V, cs, (first(cs) + o - 1) >> 3 + 1:_lblockcount(V), _Lanes{T}(8, 1))
    h = 8 * cld(n, 16); c1 = cs[1:h]; c2 = cs[h+1:end]
    _ls_all!(S, V, W, W2, c1, o); _ls_all!(S, V, W, W2, c2, o); _ls_join!(S, V, W, W2, c1, c2, o)
end

const _CQR_NB = Ref(64)             # columns of a block, a multiple of 8

"Q R = A in place, as `qr_ozaki!` of a real matrix: R on and above the diagonal, the reflectors below, and T (nb × min(m, n)) of the blocks."
function qr_ozaki!(A::AbstractMatrix{Complex{T}}; nb::Int=0, kw...) where {T<:_LReal}
    m, n = size(A); k = min(m, n); nb = min(8cld(nb > 0 ? nb : _CQR_NB[], 8), max(k, 1)); Tm = zeros(Complex{T}, nb, k)
    k == 0 && return Tm
    _with_tmp() do
        L = _lanes(A); V = _lzeros(T, m, nb); S = _lzeros(T, nb, nb); W = _lzeros(T, nb, n); W2 = _lzeros(T, nb, n)
        for o in 0:nb:k-1
            w = min(nb, k - o); cs = 1:w
            o > 0 && _lclear!(V, o+1:min(m, o + w), 1:nb)
            _lqr!(L, V, S, W, W2, cs, o); _lq_apply!(L, V, S, W, W2, cs, o, o+w+1:n)
            _par_rows(cs, m) do c
                @inbounds for j in c
                    for i in o+1:m; A[i, o+j] = i > o + j ? _lget(V, i, j) : _lget(L, i, o + j); end
                    for i in 1:o; A[i, o+j] = _lget(L, i, o + j); end
                    for i in 1:j; Tm[i, o+j] = -conj(_lget(S, j, i)); end
                end
            end
        end
        n > k && _par_rows(k+1:n, m) do js
            @inbounds for j in js, i in 1:m; A[i, j] = _lget(L, i, j); end
        end
    end
    Tm
end

"B ← Q B, or Qᴴ B with `trans`; diag(o, w, S): fills S for the w reflectors after o, whose V is made first."
function _cq_apply!(B::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, nb::Int, trans::Bool, fill_S!::F) where {T<:_LReal,F}
    m, n = size(A); k = min(m, n); nc = size(B, 2)
    _with_tmp() do
        C = _lanes(B); V = _lzeros(T, m, nb); S = _lzeros(T, nb, nb); X = _lzeros(T, nb, nb); W = _lzeros(T, nb, max(nc, nb)); W2 = _lzeros(T, nb, max(nc, nb))
        for o in (trans ? (0:nb:k-1) : reverse(0:nb:k-1))
            w = min(nb, k - o)
            _par_rows(1:w, m) do js
                @inbounds for j in js
                    for i in 1:min(m, o + j - 1); _lset!(V, zero(Complex{T}), i, j); end
                    _lset!(V, one(Complex{T}), o + j, j)
                    for i in o+j+1:m; _lset!(V, A[i, o+j], i, j); end
                end
            end
            fill_S!(S, V, W, W2, 1:w, o)
            if !trans                                                         # −T = Sᴴ
                @inbounds for j in 1:w, i in 1:w; _lset!(X, i <= j ? conj(_lget(S, j, i)) : zero(Complex{T}), i, j); end
            end
            _lq_apply!(C, V, trans ? S : X, W, W2, 1:w, o, 1:nc)
        end
        _unlanes!(B, C)
    end
    B
end

function qr_mulQ!(B::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, Tm::AbstractMatrix{Complex{T}}; trans::Bool=false) where {T<:_LReal}
    m, n = size(A); k = min(m, n); nb = size(Tm, 1)
    size(B, 1) == m || throw(DimensionMismatch("B has $(size(B, 1)) rows, Q is $m × $m"))
    size(Tm, 2) == k && (k == 0 || 1 <= nb <= k) || throw(DimensionMismatch("T is $(size(Tm)), the factorization of a $m × $n matrix has $k reflectors"))
    (k == 0 || isempty(B)) && return B
    nb % 8 == 0 || nb == k || throw(ArgumentError("T has $nb rows, not a multiple of 8"))
    _cq_apply!(B, A, nb, trans, (S, V, W, W2, cs, o) -> @inbounds(for j in cs, i in cs; _lset!(S, i >= j ? -conj(Tm[j, o+i]) : zero(Complex{T}), i, j); end))
end
"As `qr_mulQ!` from τ alone, as LinearAlgebra's `QR` keeps it."
function _cq_from_tau!(B::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, τ::AbstractVector{Complex{T}}, trans::Bool) where {T<:_LReal}
    k = min(size(A)...); (k == 0 || isempty(B)) && return B
    _cq_apply!(B, A, min(size(B, 2) < 16 ? 8 : _CQR_NB[], k), trans, function (S, V, W, W2, cs, o)
        @inbounds for j in cs, i in cs; _lset!(S, i == j ? -conj(τ[o+i]) : zero(Complex{T}), i, j); end
        _ls_all!(S, V, W, W2, cs, o)
    end)
end

# BigFloat through WideFloat when there is a size for its precision.
_cqr_wide(A, p::Int) = (i = _wide_size(p); i === nothing || !_allfinite(A) ? nothing : WideFloat{_WIDE_SIZES[i]})
function qr_ozaki!(A::AbstractMatrix{Complex{BigFloat}}; kw...)
    isempty(A) && return similar(A, min(size(A)...), min(size(A)...))
    T = _cqr_wide(A, _prec(A)); T === nothing && throw(ArgumentError("complex QR: elements with at most $(_wide_max_bits()) bits, all finite"))
    W = _cx_to(T, A); Tm = qr_ozaki!(W; kw...); _cx_back!(A, W, _prec(A))
    _cx_back!(Matrix{Complex{BigFloat}}(undef, size(Tm)), Tm, _prec(A))
end
function qr_mulQ!(B::AbstractMatrix{Complex{BigFloat}}, A::AbstractMatrix{Complex{BigFloat}}, Tm::AbstractMatrix{Complex{BigFloat}}; trans::Bool=false)
    (isempty(A) || isempty(B)) && return B
    T = _cqr_wide(A, _prec(A)); T === nothing && throw(ArgumentError("complex QR: elements with at most $(_wide_max_bits()) bits, all finite"))
    W = _cx_to(T, B); qr_mulQ!(W, _cx_to(T, A), _cx_to(T, Tm); trans); _cx_back!(B, W, _prec(B))
end
_wide_max_bits() = WideFloats.BITS * (_WIDE_SIZES[end] - 1) + 1
function qr_Q(A::AbstractMatrix{Complex{T}}, Tm::AbstractMatrix{Complex{T}}; thin::Bool=true) where {T<:_HPAnyReal}
    m, n = size(A); c = thin ? min(m, n) : m; z, o = _zero_one(A)
    qr_mulQ!(T === BigFloat ? [_cx_setel(i == j ? o : z) for i in 1:m, j in 1:c] : [i == j ? o : z for i in 1:m, j in 1:c], A, Tm)
end
_cx_setel(z::Complex{BigFloat}) = Complex(_bf_copy(real(z), precision(real(z))), _bf_copy(imag(z), precision(imag(z))))
_zero_one(A::AbstractMatrix{Complex{BigFloat}}) = (p = _prec(A); z = BigFloat(0; precision=p); (Complex(z, z), Complex(BigFloat(1; precision=p), z)))
