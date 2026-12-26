# LU, solves and products of complex matrices, eight rows at a time (2026-12-25), for MultiFloat and WideFloat elements.
# LinearAlgebra's elimination works on one element at a time: a complex multiply-subtract of Float64x4 numbers took 446 ns
# there and 38 ns here, of Wide256 numbers 107 and 29 ns (one AVX-512 core).
#
# The matrix is copied to blocks of 8 rows, digit by digit (`_Lanes`); rows beyond the last are zero. Row ranges start at a
# multiple of 8, except in the 8 × 8 diagonal blocks, whose finished rows are kept by a mask.

const _LReal = Union{MultiFloat{Float64},WideFloat}
const _V8 = Vec{8,Float64}
const _MV{N} = MultiFloatVec{8,Float64,N}

"m rows of complex numbers with parts of type T. S: storage of the parts, for MultiFloat P[row, limb, block, column], the
imaginary part after the limbs of the real one; for WideFloat two `_WidePanel`s."
struct _Lanes{T,S}
    P::S
    m::Int
end
_Lanes{T}(m::Int, n::Int) where {N,T<:MultiFloat{Float64,N}} = (P = _tmp(Float64, 8, 2N, cld(m, 8), n); _Lanes{T,typeof(P)}(P, m))
_lblockcount(A::_Lanes) = cld(A.m, 8)

Base.@propagate_inbounds _lget(A::_Lanes{T}, i::Int, j::Int) where {N,T<:MultiFloat{Float64,N}} =
    (r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1;
     Complex(T(ntuple(l -> A.P[r, l, b, j], Val(N))), T(ntuple(l -> A.P[r, N+l, b, j], Val(N)))))
Base.@propagate_inbounds function _lset!(A::_Lanes{T}, z::Complex{T}, i::Int, j::Int) where {N,T<:MultiFloat{Float64,N}}
    r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1
    for l in 1:N; A.P[r, l, b, j] = real(z)._limbs[l]; A.P[r, N+l, b, j] = imag(z)._limbs[l]; end
end

# the 8 numbers of block b, column j; the same number 8 times
@inline function _vget(A::_Lanes{T}, b::Int, j::Int) where {N,T<:MultiFloat{Float64,N}}
    o = 16N * ((b - 1) + size(A.P, 3) * (j - 1))
    (_MV{N}(ntuple(l -> vload(_V8, A.P, o + 8l - 7), Val(N))), _MV{N}(ntuple(l -> vload(_V8, A.P, o + 8(N + l) - 7), Val(N))))
end
@inline function _vset!(A::_Lanes{T}, z, b::Int, j::Int) where {N,T<:MultiFloat{Float64,N}}
    o = 16N * ((b - 1) + size(A.P, 3) * (j - 1))
    for l in 1:N; vstore(z[1]._limbs[l], A.P, o + 8l - 7); vstore(z[2]._limbs[l], A.P, o + 8(N + l) - 7); end
end
@inline _vsame(z::Complex{MultiFloat{Float64,N}}) where {N} = (_MV{N}(map(_V8, real(z)._limbs)), _MV{N}(map(_V8, imag(z)._limbs)))
@inline _vpick(k::Vec{8,Bool}, x::_MV{N}, y::_MV{N}) where {N} = _MV{N}(ntuple(l -> vifelse(k, x._limbs[l], y._limbs[l]), Val(N)))

# WideFloat{D}: arrays of digits, exponents and signs, [lane, digit, part, block, column] and [lane, part, block, column]
struct _WideParts
    d::Array{UInt64,5}
    e::Array{Int64,4}
    s::Array{Int64,4}
end
_Lanes{T}(m::Int, n::Int) where {D,T<:WideFloat{D}} =
    (g = cld(m, 8); _Lanes{T,_WideParts}(_WideParts(_tmp(UInt64, 8, D, 2, g, n), _tmp(Int64, 8, 2, g, n), _tmp(Int64, 8, 2, g, n)), m))
Base.@propagate_inbounds function _lget(A::_Lanes{T}, i::Int, j::Int) where {D,T<:WideFloat{D}}
    r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1; P = A.P
    f(q) = (@inline; @inbounds T(WideFloats.Core1{D}(ntuple(k -> (@inline; @inbounds P.d[r, k, q, b, j]), Val(D)), P.e[r, q, b, j], P.s[r, q, b, j])))
    Complex(f(1), f(2))
end
Base.@propagate_inbounds function _lset!(A::_Lanes{T}, z::Complex{T}, i::Int, j::Int) where {D,T<:WideFloat{D}}
    r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1; P = A.P
    for (q, x) in ((1, real(z).c), (2, imag(z).c))
        for k in 1:D; P.d[r, k, q, b, j] = x.d[k]; end
        P.e[r, q, b, j] = x.e; P.s[r, q, b, j] = x.s
    end
end
@inline function _vget(A::_Lanes{T}, b::Int, j::Int) where {D,T<:WideFloat{D}}
    P = A.P; o = (b - 1) + size(P.d, 4) * (j - 1)
    f(q) = (u = 2o + q - 1; WideVec{D}(_WCore8{D}(ntuple(k -> vload(Vec{8,UInt64}, P.d, 8(k - 1 + D * u) + 1), Val(D)),
                                                 vload(Vec{8,Int64}, P.e, 8u + 1), vload(Vec{8,Int64}, P.s, 8u + 1))))
    (f(1), f(2))
end
@inline function _vset!(A::_Lanes{T}, z, b::Int, j::Int) where {D,T<:WideFloat{D}}
    P = A.P; o = (b - 1) + size(P.d, 4) * (j - 1)
    for q in 1:2
        x = z[q].c; u = 2o + q - 1
        ntuple(k -> (vstore(x.d[k], P.d, 8(k - 1 + D * u) + 1); nothing), Val(D))
        vstore(x.e, P.e, 8u + 1); vstore(x.s, P.s, 8u + 1)
    end
end
@inline _vsame(z::Complex{<:WideFloat}) = (WideVec(real(z)), WideVec(imag(z)))
@inline _vpick(k::Vec{8,Bool}, x::WideVec, y::WideVec) = ifelse(k, x, y)

@inline _vpick(k::Vec{8,Bool}, x::Tuple, y::Tuple) = (_vpick(k, x[1], y[1]), _vpick(k, x[2], y[2]))
@inline _vmul(x, y) = (x[1] * y[1] - x[2] * y[2], x[1] * y[2] + x[2] * y[1])
@inline _vsub(x, y) = (x[1] - y[1], x[2] - y[2])
const _V8I = Vec{8,Int}(ntuple(identity, 8))

"[Re, Im] of the rows rs and columns js as a matrix, and back."
function _lparts(A::_Lanes{T}, rs, js) where {T}
    m = length(rs); n = length(js); R = _tmp(T, m, 2n)
    _par_rows(1:n, m) do cs
        @inbounds for c in cs, i in 1:m; z = _lget(A, rs[i], js[c]); R[i, c] = real(z); R[i, n+c] = imag(z); end
    end
    R
end
function _lunparts!(A::_Lanes{T}, R::Matrix{T}, rs, js) where {T}
    m = length(rs); n = length(js)
    _par_rows(1:n, m) do cs
        @inbounds for c in cs, i in 1:m; _lset!(A, Complex(R[i, c], R[i, n+c]), rs[i], js[c]); end
    end
    nothing
end

function _lanes(A::AbstractMatrix{Complex{T}}) where {T}
    L = _Lanes{T}(size(A)...)
    _par_rows(1:size(A, 2), size(A, 1)) do js
        @inbounds for j in js
            for i in axes(A, 1); _lset!(L, A[i, j], i, j); end
            for i in size(A, 1)+1:8cld(size(A, 1), 8); _lset!(L, zero(Complex{T}), i, j); end
        end
    end
    L
end
function _unlanes!(A::AbstractMatrix{Complex{T}}, L::_Lanes{T}) where {T}
    _par_rows(1:size(A, 2), size(A, 1)) do js
        @inbounds for j in js, i in axes(A, 1); A[i, j] = _lget(L, i, j); end
    end
    A
end

"C[bs, j] −= A[bs, ks] B[ks, j] for j ∈ js (bs: blocks of 8 rows)."
function _lv_gemm!(C::_Lanes{T}, A::_Lanes{T}, B::_Lanes{T}, bs, ks, js, par::Bool=true) where {T}
    (isempty(bs) || isempty(ks) || isempty(js)) && return nothing
    T <: WideFloat && length(ks) >= _LV_FIXED_MIN[] && _with_tmp(() -> _lv_gemm_fixed!(C, A, B, bs, ks, js, par)) && return nothing
    f(cols) = @inbounds for j in cols, k0 in first(ks):8:last(ks)
        k1 = min(k0 + 7, last(ks))
        for b in bs
            x = _vget(C, b, j)
            for k in k0:k1; x = _vsub(x, _vmul(_vget(A, b, k), _vsame(_lget(B, k, j)))); end
            _vset!(C, x, b, j)
        end
    end
    !par || _nthreads() == 1 || 8 * length(bs) * length(ks) * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
    nothing
end
const _LV_FIXED_MIN = Ref(4)
const _LV_APART = 20               # the scales leave about 40 bits below the last digit

"Exponents E of eight numbers, |x| < 2^E, below -2^40 for zero."
@inline function _vexpo(x::_WCore8{D}) where {D}
    f = reinterpret(_WF, x.d[D] | _WU(0x4330000000000000)) - _WF(2.0^52)
    52 * x.e - 52 + ((reinterpret(_WI, f) >> 52) - 1022)
end
"""
`_lv_gemm!` for WideFloat: the numbers of a row of A and of a column of B get one scale, and the products are summed as fixed-point
columns that are carried and rounded once (fixed.jl). The rows k of B are first scaled to the same size, and those of the columns
k of A inversely. The error is a rounding error of the largest product of a row and a column. False, with C unchanged, if an
element is not finite or has a huge exponent, or if the real and imaginary parts of a row of A or a column of B differ by more than
`_LV_APART` bits: the small part would lose digits.
"""
function _lv_gemm_fixed!(C::_Lanes{T}, A::_Lanes{T}, B::_Lanes{T}, bs, ks, js, par::Bool=true) where {D,T<:WideFloat{D}}
    (first(ks) - 1) & 7 == 0 || return false
    K = length(ks); nb = length(bs); nj = length(js); k0 = first(ks) - 1; kb = k0 >> 3; nk = cld(K, 8); lim = 1 << 23; none = -(1 << 40)
    rB = fill(none, 8nk); eB = fill(none, nj); eA = fill(none, 8nb); apart = false; hi = none; lo = -none
    XB = _tmp(Int, 8nk, 2, nj); far(a, b) = (a > -(1 << 39)) & (b > -(1 << 39)) & (abs(a - b) > _LV_APART)
    keep(g) = 8g <= K ? _WI(-1) : _WI(ntuple(l -> 8(g - 1) + l <= K ? -1 : 0, Val(8)))          # rows of B after the last k do not count
    @inbounds for j in 1:nj, g in 1:nk
        x = _vget(B, kb + g, js[j]); m = keep(g)
        for q in 1:2
            e = (_vexpo(x[q].c) & m) + (none & ~m); vstore(e, XB, 8(g - 1) + 1 + 8nk * (q - 1 + 2(j - 1)))
            vstore(max(vload(_WI, rB, 8(g - 1) + 1), e), rB, 8(g - 1) + 1)
        end
    end
    @inbounds for k in eachindex(rB); r = rB[k]; r > -(1 << 39) && (hi = max(hi, r); lo = min(lo, r)); end       # rows of zeros keep `none`
    @inbounds for j in 1:nj
        a = b = none
        for k in 1:8nk
            XB[k, 1, j] > -(1 << 39) && (a = max(a, XB[k, 1, j] - rB[k])); XB[k, 2, j] > -(1 << 39) && (b = max(b, XB[k, 2, j] - rB[k]))
        end
        eB[j] = max(a, b); apart |= far(a, b)
    end
    @inbounds for b in 1:nb
        u = v = _WI(none)
        for k in 1:K                                                       # a row of zeros in B does not count
            x = _vget(A, bs[b], k0 + k); u = max(u, _vexpo(x[1].c) + rB[k]); v = max(v, _vexpo(x[2].c) + rB[k])
        end
        vstore(max(u, v), eA, 8b - 7); apart |= any((u > -(1 << 39)) & (v > -(1 << 39)) & (abs(u - v) > _LV_APART))
    end
    for v in (eB, eA), i in eachindex(v)
        r = v[i]; r > -(1 << 39) ? (hi = max(hi, r); lo = min(lo, r)) : (v[i] = 0)
    end
    hi < lim && lo > -lim && !apart || return false
    eB .+= 1; eA .+= 1 + ndigits(K; base=2)
    FA = _tmp(Float64, 16D * K * nb); FB = _tmp(Float64, 16D * nk * nj); H = Val(D)
    GC.@preserve FA FB eA rB begin
        pA(b, k) = pointer(FA) + 128D * (k - 1 + K * (b - 1)); pB(j, k) = pointer(FB) + 128D * ((k - 1) >> 3 + nk * (j - 1)) + 8 * ((k - 1) & 7)
        put!(p, x, e) = (@inline; for q in 1:2
            y = _balance(_to_fixed(x[q].c, e, H)); ntuple(d -> (@inline; vstore(y[d], p + 64 * (d - 1 + D * (q - 1))); nothing), H)
        end)
        @inbounds for j in 1:nj, g in 1:nk
            x = _vget(B, kb + g, js[j]); e = vload(_WI, rB, 8g - 7) + eB[j]
            put!(pB(j, 8g - 7), x, max(e, max(_vexpo(x[1].c), _vexpo(x[2].c)) + 1))        # larger only for rows after the last k
        end
        zero_ = ntuple(_ -> _WI(0), Val(D + 1)); ST = Val(8)
        f(qs) = @inbounds for q in qs
            j0, b = divrem(q - 1, nb) .+ 1; e = vload(_WI, eA, 8b - 7)
            for j in 8j0-7:min(8j0, nj)
                re = zero_; im = zero_
                for k in 1:K
                    a = pA(b, k); y = pB(j, k); x = _load_digits(a, H); z = _load_digits(a + 64D, H)
                    re = _addmul(re, x, y, H, Val(1), ST); re = _addmul(re, z, y + 64D, H, Val(-1), ST)
                    im = _addmul(im, x, y + 64D, H, Val(1), ST); im = _addmul(im, z, y, H, Val(1), ST)
                    k & 15 == 0 && (re = _carry_columns(re); im = _carry_columns(im))
                end
                c = _vget(C, bs[b], js[j]); ej = e + eB[j]
                _vset!(C, _vsub(c, (WideVec{D}(_from_fixed(_balance(re), ej, H)), WideVec{D}(_from_fixed(_balance(im), ej, H)))), bs[b], js[j])
            end
        end
        # the digits of A, then the products
        ga(r) = @inbounds for b in r, k in 1:K; put!(pA(b, k), _vget(A, bs[b], k0 + k), vload(_WI, eA, 8b - 7) - rB[k]); end
        if !par || _nthreads() == 1 || 8nb * K * nj < _CLU_PAR
            ga(1:nb); f(1:nb*cld(nj, 8))
        else
            _foreach_chunk(ga, 1:nb); _foreach_chunk(f, 1:nb*cld(nj, 8))
        end
    end
    true
end
const _CLU_PAR = 4096          # complex multiply-adds from which threads are used

_lblocks(r) = isempty(r) ? (1:0) : ((first(r) - 1) >> 3 + 1:(last(r) - 1) >> 3 + 1)

"""
C[rs, js] −= A[rs, ks] B[ks, js]: eight rows at a time, or for large blocks as real Ozaki products (`_cx_gemm!`).
"""
function _l_gemm!(C::_Lanes{T}, A::_Lanes{T}, B::_Lanes{T}, rs, ks, js, par::Bool=true) where {T<:_LReal}
    par && _clu_ozaki(T, length(rs), length(js), length(ks)) || return _lv_gemm!(C, A, B, _lblocks(rs), ks, js, par)
    _with_tmp(() -> _lunparts!(C, _cx_gemm!(_lparts(C, rs, js), _lparts(A, rs, ks), _lparts(B, ks, js), true), rs, js))
    nothing
end
# Complex multiply-adds from which the Ozaki product is faster (one AVX-512 core: Float64x2 160³, x3 45³, x4 30³); more
# threads help the plain product more. Both products are correct at any size.
_clu_ozaki(::Type{T}, m, n, k) where {T} = min(m, n, k) >= 8 &&
    m * n * k >= _clu_ozaki_from(T) * (1 + 0.7 * (min(_nthreads(), 8) - 1))
_clu_ozaki_from(::Type{MultiFloat{Float64,N}}) where {N} = N == 2 ? 4.0e6 : N == 3 ? 9.0e4 : 2.7e4
_clu_ozaki_from(::Type{WideFloat{D}}) where {D} = D <= 6 ? 2.0e5 : D <= 8 ? 1.0e5 : 4.0e4

# Triangular solves with up to `_CLU_SOLVE` rows: `_CLU_COLS` columns of B at a time, each group by one task from the first row to the last
const _CLU_SOLVE = 64
const _CLU_COLS = 16
_l_columns(js, n::Int) = _nthreads() > 1 && length(js) > _CLU_COLS && 4n^2 * length(js) >= _CLU_PAR
_l_columns(js, c::Int, ::Int) = js[_CLU_COLS*(c-1)+1:min(_CLU_COLS * c, length(js))]

"B[rs, js] ← L⁻¹ B[rs, js], L the unit lower triangle of A[rs, rs]; the length of rs is a multiple of 8 or rs ends the matrix."
function _l_lower!(B::_Lanes{T}, A::_Lanes{T}, rs, js, par::Bool=true) where {T<:_LReal}
    n = length(rs)
    par && 8 < n <= _CLU_SOLVE && _l_columns(js, n) && return _foreach_chunk(q -> foreach(c -> _l_lower!(B, A, rs, _l_columns(js, c, n), false), q), 1:cld(length(js), _CLU_COLS))
    if n <= 8
        b = (first(rs) - 1) >> 3 + 1
        f(cols) = @inbounds for j in cols
            x = _vget(B, b, j)
            for k in 1:n-1
                _vset!(B, x, b, j); y = _vsame(_lget(B, rs[k], j))
                x = _vpick(_V8I > k, _vsub(x, _vmul(_vget(A, b, rs[k]), y)), x)
            end
            _vset!(B, x, b, j)
        end
        !par || _nthreads() == 1 || 64 * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
        return nothing
    end
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_lower!(B, A, r1, js, par); _l_gemm!(B, A, B, r2, r1, js, par); _l_lower!(B, A, r2, js, par)
end

"B[rs, js] ← U⁻¹ B[rs, js], U the upper triangle of A[rs, rs]."
function _l_upper!(B::_Lanes{T}, A::_Lanes{T}, rs, js, par::Bool=true) where {T<:_LReal}
    n = length(rs)
    par && 8 < n <= _CLU_SOLVE && _l_columns(js, n) && return _foreach_chunk(q -> foreach(c -> _l_upper!(B, A, rs, _l_columns(js, c, n), false), q), 1:cld(length(js), _CLU_COLS))
    if n <= 8
        b = (first(rs) - 1) >> 3 + 1
        f(cols) = @inbounds for j in cols, k in n:-1:1
            y = _cdiv(_lget(B, rs[k], j), _lget(A, rs[k], rs[k])); _lset!(B, y, rs[k], j)
            k == 1 && continue
            x = _vget(B, b, j)
            _vset!(B, _vpick(_V8I < k, _vsub(x, _vmul(_vget(A, b, rs[k]), _vsame(y))), x), b, j)
        end
        !par || _nthreads() == 1 || 64 * length(js) < _CLU_PAR ? f(js) : _foreach_chunk(f, js)
        return nothing
    end
    h = 8 * cld(n, 16); r1 = rs[1:h]; r2 = rs[h+1:end]
    _l_upper!(B, A, r2, js, par); _l_gemm!(B, A, B, r1, r2, js, par); _l_upper!(B, A, r1, js, par)
end

"a / b, with b scaled by a power of 2 so that |b|² neither overflows nor underflows."
function _cdiv(a::Complex{T}, b::Complex{T}) where {T<:MultiFloat{Float64}}
    m = max(abs(real(b)._limbs[1]), abs(imag(b)._limbs[1]))
    (iszero(m) || !isfinite(m)) && return a / b
    s = ldexp(1.0, -clamp(exponent(m), -1000, 1000)); c = conj(b) * s
    (a * (c / real(c * conj(c)))) * s
end

_cdiv(a::Complex{T}, b::Complex{T}) where {T<:WideFloat} = (s = conj(b); a * (s / real(b * s)))     # no overflow: 2^(±2^40)

"Exchange rows i and p in the columns js."
function _l_swap!(A::_Lanes{T}, i::Int, p::Int, js) where {T<:_LReal}
    i == p && return nothing
    @inbounds for j in js; x = _lget(A, i, j); _lset!(A, _lget(A, p, j), i, j); _lset!(A, x, p, j); end
end

"The exchanges i <-> ipiv[i], i in cs, in the columns js."
function _l_swaps!(A::_Lanes, cs, ipiv::Vector{Int}, js)
    f(c) = for j in c, i in cs; i <= A.m && _l_swap!(A, i, ipiv[i], j:j); end
    _nthreads() == 1 || length(cs) * length(js) < _CLU_PAR ÷ 4 ? f(js) : _foreach_chunk(f, js)
    nothing
end

"|Re| + |Im| of an element, as LAPACK's izamax compares them (MultiFloat: of the leading limbs)."
Base.@propagate_inbounds _lsize(A::_Lanes{T}, i, j) where {N,T<:MultiFloat{Float64,N}} =
    (r = (i - 1) & 7 + 1; b = (i - 1) >> 3 + 1; abs(A.P[r, 1, b, j]) + abs(A.P[r, N+1, b, j]))
Base.@propagate_inbounds _lsize(A::_Lanes{T}, i, j) where {T<:WideFloat} = (z = _lget(A, i, j); abs(real(z)) + abs(imag(z)))

"""
Partial pivoting on |Re| + |Im| in the columns cs (≤ 8, first at a multiple of 8, plus 1). With enough rows a team of tasks splits them and meets
once per column; the last task to arrive exchanges the rows. The operations are the same.
"""
function _l_panel!(A::_Lanes{T}, cs0, ipiv::Vector{Int}, team::Int=clamp((_lblockcount(A) - (first(cs0) - 1) >> 3) ÷ _clu_team(T), 1, _nthreads())) where {T<:_LReal}
    first(cs0) > A.m && return 0
    bs = (first(cs0) - 1) >> 3 + 1:_lblockcount(A); cs = first(cs0):min(last(cs0), A.m)
    parts = collect(Iterators.partition(bs, cld(length(bs), team))); nt = length(parts)
    z = @inbounds _lsize(A, first(cs), first(cs)); big = fill(z, nt); at = zeros(Int, nt)
    d = Ref(zero(Complex{T})); u = Vector{Complex{T}}(undef, length(cs)); info = Ref(0)
    function pivot!(q)                                               # the largest element of column q and the exchange
        q > length(cs) && return nothing
        j = cs[q]; p = at[1]; best = big[1]
        for t in 2:nt; at[t] > 0 && big[t] > best && (best = big[t]; p = at[t]); end
        ipiv[j] = p; _l_swap!(A, j, p, cs)
        x = @inbounds _lget(A, j, j); d[] = iszero(x) ? x : _cdiv(one(x), x)
        iszero(x) && info[] == 0 && (info[] = j)
        for c in q+1:length(cs); u[c] = @inbounds _lget(A, j, cs[c]); end
        nothing
    end
    function work(t, bar)
        for q in 1:length(cs)+1
            q > 1 && !iszero(d[]) && _l_panel_step!(A, parts[t], cs, q - 1, d[], u)
            q <= length(cs) && ((at[t], big[t]) = _l_panel_max(A, parts[t], cs[q], t == 1, z))
            bar === nothing ? pivot!(q) : _lu_bwait(() -> pivot!(q), bar)
        end
    end
    if nt == 1
        work(1, nothing)
    else
        bar = _Barrier(nt)
        @sync for t in 1:nt; @_spawn work(t, bar); end
    end
    info[]
end
_clu_team(::Type{MultiFloat{Float64,N}}) where {N} = N == 2 ? 64 : N == 3 ? 32 : 16     # blocks of eight rows for a task
_clu_team(::Type{<:WideFloat}) = 6

"Position and size of the largest element of column j in the blocks bs, from row j on; the first part starts with row j."
function _l_panel_max(A::_Lanes, bs, j::Int, first_::Bool, z)
    i1 = max(j, 8 * (first(bs) - 1) + 1); i2 = min(A.m, 8last(bs)); p = 0; best = -one(z)
    first_ && (p = j; best = @inbounds _lsize(A, j, j))
    @inbounds for i in i1:i2; v = _lsize(A, i, j); v > best && (best = v; p = i); end
    p, best
end
"Column q of L in the blocks bs, and its products with row q of U subtracted from the columns after it."
function _l_panel_step!(A::_Lanes, bs, cs, q::Int, d0, u)
    j = cs[q]; d = _vsame(d0); b0 = (j - 1) >> 3 + 1; keep = _V8I > (j - 1) & 7 + 1
    @inbounds for b in bs
        x = _vget(A, b, j); y = _vmul(x, d)
        b == b0 && (y = _vpick(keep, y, x)); _vset!(A, y, b, j)
    end
    @inbounds for c in q+1:length(cs)
        v = _vsame(u[c])
        for b in bs
            x = _vget(A, b, cs[c]); y = _vsub(x, _vmul(_vget(A, b, j), v))
            b == b0 && (y = _vpick(keep, y, x)); _vset!(A, y, b, cs[c])
        end
    end
end

function _l_lu!(A::_Lanes{T}, cs, ipiv::Vector{Int}) where {T<:_LReal}
    n = length(cs)
    n <= 8 && return _l_panel!(A, cs, ipiv)
    h = 8 * cld(n, 16); c1 = cs[1:h]; c2 = cs[h+1:end]
    info = _l_lu!(A, c1, ipiv)
    _l_swaps!(A, c1, ipiv, c2)
    _l_lower!(A, A, c1, c2)
    last(c1) < A.m || return info
    _l_gemm!(A, A, A, last(c1)+1:A.m, c1, c2)
    info2 = _l_lu!(A, c2, ipiv)
    _l_swaps!(A, c2, ipiv, c1)
    info != 0 ? info : info2
end

lu_ozaki!(A::AbstractMatrix{Complex{T}}; kw...) where {T<:_LReal} = _with_tmp(() -> _lu_lanes!(A))
function _lu_lanes!(A::AbstractMatrix{Complex{T}}) where {T<:_LReal}
    m, n = size(A); k = min(m, n); ipiv = collect(1:k)
    k == 0 && return ipiv, 0
    L = _lanes(A); info = _l_lu!(L, 1:k, ipiv)
    if n > k
        _l_swaps!(L, 1:k, ipiv, k+1:n)
        _l_lower!(L, L, 1:k, k+1:n)
    end
    _unlanes!(A, L)
    ipiv, info
end

function lu_solve!(B::AbstractVecOrMat{Complex{T}}, LU::AbstractMatrix{Complex{T}}, ipiv::Vector{Int}) where {T<:_LReal}
    n = LinearAlgebra.checksquare(LU)
    size(B, 1) == n == length(ipiv) ||
        throw(DimensionMismatch("B has $(size(B, 1)) rows, the factorization $n × $n with $(length(ipiv)) pivots"))
    all(p -> 1 <= p <= n, ipiv) || throw(ArgumentError("ipiv has entries outside 1:$n"))
    (n == 0 || isempty(B)) && return B
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B
    _with_tmp() do
        L = _lanes(LU); X = _lanes(Bm); js = 1:size(Bm, 2)
        _l_swaps!(X, 1:n, ipiv, js)
        _l_lower!(X, L, 1:n, js); _l_upper!(X, L, 1:n, js)
        _unlanes!(Bm, X)
    end
    B
end

"C ± A B eight rows at a time, for blocks too small for the Ozaki product."
function _cx_small!(C::AbstractMatrix{Complex{T}}, A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}}, sub::Bool) where {T<:_LReal}
    M, K = size(A); n = size(B, 2)
    _MATMUL[] === :ozaki && return false
    _MATMUL[] !== :naive && _clu_ozaki(T, M, n, K) && return false
    _with_tmp() do
        X = _lanes(C)
        _lv_gemm!(X, _lanes(A), _lanes(sub ? B : _cx_setall!((k, j) -> -B[k, j], _tmp(Complex{T}, K, n))), _lblocks(1:M), 1:K, 1:n)
        _unlanes!(C, X)
    end
    true
end

# BigFloat goes through WideFloat when there is a size for its precision, else through the recursion of lu.jl.
_absgt(x::Complex{T}, y::Complex{T}) where {T<:_HPAnyReal} = abs(real(x)) + abs(imag(x)) > abs(real(y)) + abs(imag(y))

_cx_wide(A) = (k = _wide_size(_prec(A)); k === nothing ? nothing : WideFloat{_WIDE_SIZES[k]})
_cx_to(::Type{T}, A) where {T} = _cx_setall!((i, j) -> (z = A[i, j]; Complex(T(real(z)), T(imag(z)))), Matrix{Complex{T}}(undef, size(A, 1), size(A, 2)))
_cx_back!(A, W, prec) = _cx_setall!((i, j) -> (z = W[i, j]; Complex(BigFloat(real(z); precision=prec), BigFloat(imag(z); precision=prec))), A)

function lu_ozaki!(A::AbstractMatrix{Complex{BigFloat}}; leaf::Int=16)
    k = min(size(A)...); T = _cx_wide(A)
    k == 0 && return collect(1:0), 0
    if T === nothing || !_allfinite(A)
        ipiv = collect(1:k); info = _lu_rec!(A, 1, k, ipiv, leaf)
        size(A, 2) > k && (_swaprows!(A, ipiv, 1:k, k+1:size(A, 2)); trsm_lower_unit!(view(A, 1:k, k+1:size(A, 2)), view(A, 1:k, 1:k)))
        return ipiv, info
    end
    W = _cx_to(T, A); ipiv, info = lu_ozaki!(W)
    _cx_back!(A, W, _prec(A))
    ipiv, info
end

function lu_solve!(B::AbstractVecOrMat{Complex{BigFloat}}, LU::AbstractMatrix{Complex{BigFloat}}, ipiv::Vector{Int})
    n = LinearAlgebra.checksquare(LU)
    size(B, 1) == n == length(ipiv) ||
        throw(DimensionMismatch("B has $(size(B, 1)) rows, the factorization $n × $n with $(length(ipiv)) pivots"))
    (n == 0 || isempty(B)) && return B
    Bm = B isa AbstractVector ? reshape(B, :, 1) : B; T = _cx_wide(LU)
    if T === nothing || !_allfinite(LU) || !_allfinite(Bm)
        return invoke(lu_solve!, Tuple{AbstractVecOrMat{S},AbstractMatrix{S},Vector{Int}} where {S}, B, LU, ipiv)
    end
    W = _cx_to(T, Bm); lu_solve!(W, _cx_to(T, LU), ipiv)
    _cx_back!(Bm, W, _prec(Bm))
    B
end

# LinearAlgebra: `lu(A)`, `A \ B`, `inv(A)`, `det(A)` of dense complex matrices.
function LinearAlgebra.lu!(A::StridedMatrix{Complex{T}}, ::LinearAlgebra.RowMaximum; check::Bool=true,
                           allowsingular::Bool=false) where {T<:_HPAnyReal}
    _MATMUL[] === :generic && return LinearAlgebra.generic_lufact!(A, LinearAlgebra.RowMaximum(); check, allowsingular)
    check && LinearAlgebra.LAPACK.chkfinite(A)
    T === BigFloat && (p = precision(BigFloat); map!(z -> Complex(_bf_copy(real(z), p), _bf_copy(imag(z), p)), A, A))
    ipiv, info = lu_ozaki!(A)
    check && info > 0 && !allowsingular && throw(SingularException(info))
    LinearAlgebra.LU{Complex{T},typeof(A),typeof(ipiv)}(A, ipiv, info)
end
function LinearAlgebra.ldiv!(F::LinearAlgebra.LU{Complex{T},<:StridedMatrix{Complex{T}}}, B::StridedVecOrMat{Complex{T}}) where {T<:_HPAnyReal}
    LinearAlgebra.checksquare(F.factors)
    F.info > 0 && throw(SingularException(F.info))
    lu_solve!(B, F.factors, convert(Vector{Int}, F.ipiv))
end
