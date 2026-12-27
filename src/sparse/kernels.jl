# Arithmetic for sparse elimination: eight numbers at a time, one from each of eight matrices.
#
# In a very sparse elimination an entry receives few products (about ten), so residues and reconstruction do not pay, but it is also not
# necessary to finish every sum. An accumulator takes products in a redundant form and is rounded once, when the entry is used.
#
# An arithmetic `b` has these operations; values and accumulators are tuples of vectors that take `_nval(b)` and `_nacc(b)` of them in memory:
#   _acc_zero(b), _acc_mul(b, a, x, y) = a + x y, _acc_round(b, a) -> value, _neg_inv(b, x) = -1/x, _value(b, c) of an integer c,
#   _is_unit(b, x): all eight numbers are 1 or -1; then _acc_unit(b, a, x, y) is a cheaper a + x y,
#   _is_real(b, x): x are complex numbers and all eight imaginary parts are 0; then _acc_real(b, a, x, y) is a cheaper a + x y,
#   _acc_carry(b, a): the same number, ready for `_max_terms(b)` more products.
abstract type _LazyArith end

@inline _load_vec(::Type{V}, p::Ptr, ::Val{N}) where {V,N} = ntuple(k -> (@inline; vload(V, Ptr{eltype(V)}(p) + 64(k - 1))), Val(N))
@inline _store_vec(p::Ptr, x::Tuple{V,Vararg{V,M}}) where {V,M} = (ntuple(k -> (@inline; vstore(x[k], Ptr{eltype(V)}(p) + 64(k - 1)); nothing), Val(M + 1)); nothing)
@inline _load_acc(b, p) = _load_vec(_acc_type(b), p, Val(_nacc(b)))
@inline _load_val(b, p) = _load_vec(_val_type(b), p, Val(_nval(b)))
@inline _is_unit(b, x) = false
@inline _acc_unit(b, a, x, y) = _acc_mul(b, a, x, y)
@inline _is_real(b, x) = false
@inline _acc_carry(b, a) = a
_max_terms(b) = typemax(Int)
@inline _value_mul(b, x, y) = _acc_round(b, _acc_mul(b, _acc_zero(b), x, y))

# ---- MultiFloats: N Float64, summed with the errors passed on to the next one ------------------------------------------------------
struct _LazyMF{N} <: _LazyArith end
_nacc(::_LazyMF{N}) where {N} = N
_nval(::_LazyMF{N}) where {N} = N
_acc_type(::_LazyMF) = _WF
_val_type(::_LazyMF) = _WF
@inline _two_sum(a, b) = (s = a + b; t = s - a; (s, (a - (s - t)) + (b - t)))
@inline _two_prod(a, b) = (p = a * b; (p, fma(a, b, -p)))
@inline _acc_zero(::_LazyMF{N}) where {N} = ntuple(_ -> _WF(0.0), Val(N))
@inline _value(::_LazyMF{N}, c::Float64) where {N} = ntuple(k -> _WF(k == 1 ? c : 0.0), Val(N))

# terms[k] of size 2^(-53(k-1)) added to number k of the accumulator; the errors belong to number k + 1
function _mf_sums!(q, terms, N)
    for k in 1:N-1, t in terms[k]
        e = gensym(); push!(q.args, :(($(Symbol(:w, k)), $e) = _two_sum($(Symbol(:w, k)), $t))); push!(terms[k+1], e)
    end
    isempty(terms[N]) || push!(q.args, :($(Symbol(:w, N)) += $(foldl((s, t) -> :($s + $t), terms[N]))))
    push!(q.args, Expr(:tuple, [Symbol(:w, k) for k in 1:N]...))
    q
end
@generated function _acc_mul(::_LazyMF{N}, w::NTuple{N,_WF}, x::NTuple{N,_WF}, y::NTuple{N,_WF}) where {N}
    q = quote; Base.@_inline_meta; $([:($(Symbol(:w, k)) = w[$k]) for k in 1:N]...); end; terms = [Any[] for _ in 1:N]
    for k in 1:N-1, i in 1:k
        p, e = gensym(), gensym(); push!(q.args, :(($p, $e) = _two_prod(x[$i], y[$(k - i + 1)]))); push!(terms[k], p); push!(terms[k+1], e)
    end
    s = terms[N][1]; for t in terms[N][2:end]; s = :($s + $t); end
    for i in 1:N; s = :(fma(x[$i], y[$(N - i + 1)], $s)); end
    terms[N] = Any[s]
    _mf_sums!(q, terms, N)
end
@inline _is_unit(::_LazyMF{N}, x) where {N} = N > 2 && all(abs(x[1]) == _WF(1.0)) && all(ntuple(k -> (@inline; all(x[k+1] == _WF(0.0))), Val(N - 1)))
@inline _is_zero(::_LazyMF, x) = all(x[1] == _WF(0.0))
@generated function _acc_unit(::_LazyMF{N}, w::NTuple{N,_WF}, x::NTuple{N,_WF}, y::NTuple{N,_WF}) where {N}
    q = quote; Base.@_inline_meta; $([:($(Symbol(:w, k)) = w[$k]) for k in 1:N]...); end
    _mf_sums!(q, [Any[:(x[1] * y[$k])] for k in 1:N], N)
end
# After sweep r, number r is the rounded sum of all that is below it, so that cancelled leading numbers do not stay in the way.
@generated function _acc_round(::_LazyMF{N}, w::NTuple{N,_WF}) where {N}
    q = quote; Base.@_inline_meta; $([:($(Symbol(:w, k)) = w[$k]) for k in 1:N]...); end
    step(k) = push!(q.args, :(($(Symbol(:w, k)), $(Symbol(:w, k + 1))) = _two_sum($(Symbol(:w, k)), $(Symbol(:w, k + 1)))))
    for r in 1:N-1, k in N-1:-1:r; step(k); end
    for k in 2:N-1; step(k); end
    push!(q.args, Expr(:tuple, [Symbol(:w, k) for k in 1:N]...))
    q
end
@inline _value_neg(::_LazyMF, x) = map(-, x)
function _neg_inv(b::_LazyMF{N}, x) where {N}
    y = _value(b, 0.0); y = Base.setindex(y, 1 / x[1], 1); o = _value(b, 1.0); m = _value_neg(b, x)
    for _ in 1:ndigits(N - 1; base=2)                           # 53 -> 106 -> 212 bits
        r = _acc_round(b, _acc_mul(b, o, m, y)); y = _acc_round(b, _acc_mul(b, y, y, r))
    end
    _value_neg(b, y)
end
@inline _from_lanes(::_LazyMF{N}, x::NTuple{8,MultiFloat{Float64,N}}) where {N} = ntuple(k -> _WF(ntuple(l -> x[l]._limbs[k], Val(8))), Val(N))
@inline _to_lane(::_LazyMF{N}, x, l) where {N} = MultiFloat{Float64,N}(ntuple(k -> x[k][l], Val(N)))

# ---- WideFloats: D digits in base 2^52 and an exponent -----------------------------------------------------------------------------
# An accumulator has the upper D + 1 columns of a product as signed integers, and the exponent of the largest term so far. A value has
# signed digits |d| <= 2^51 as Float64 (products by fused multiply-adds), or the digits of WideFloats.jl with the sign in the free
# highest bit of the top digit (products by the IFMA instructions).
struct _LazyWide{D,IFMA} <: _LazyArith end
_nacc(::_LazyWide{D}) where {D} = D + 2
_nval(::_LazyWide{D}) where {D} = D + 1
_acc_type(::_LazyWide) = _WI
_val_type(::_LazyWide{D,false}) where {D} = _WF
_val_type(::_LazyWide{D,true}) where {D} = _WU
_max_terms(::_LazyWide{D}) where {D} = 2^9 ÷ D
const _SIGN = UInt64(1) << 63
@inline _bits(x) = reinterpret(_WU, x)
@inline _ints(x) = reinterpret(_WI, x)
@inline _acc_zero(::_LazyWide{D}) where {D} = ntuple(k -> _WI(k <= D + 1 ? 0 : WideFloats.EZERO), Val(D + 2))

"Columns D-1 ... 2D-1 of the product of two values with D digits; the part left out is below D units of the lowest one."
@generated function _product_columns(::_LazyWide{D,false}, x, y) where {D}
    q = quote; Base.@_inline_meta; $([:($(Symbol(:t, k)) = _WI(0)) for k in 1:D+1]...); end; off = zeros(Int64, D + 1)
    for s in D-2:2D-2, i in max(0, s - D + 1):min(s, D - 1)
        k = s - D + 2
        push!(q.args, :(h = fma(x[$(i + 1)], y[$(s - i + 1)], _WF(_PMAG))), :($(Symbol(:t, k + 1)) += _ints(h))); off[k+1] += _IPMAG
        k > 0 && (push!(q.args, :($(Symbol(:t, k)) += _ints(fma(x[$(i + 1)], y[$(s - i + 1)], (_PMAG - h) + _DMAG)))); off[k] += _IDMAG)
    end
    push!(q.args, Expr(:tuple, [:($(Symbol(:t, k)) - $(off[k])) for k in 1:D+1]...))
    q
end
@generated function _product_columns(::_LazyWide{D,true}, x, y) where {D}
    q = quote; Base.@_inline_meta; $([:($(Symbol(:t, k)) = _V0) for k in 1:D+1]...); end
    for s in D-2:2D-2, i in max(0, s - D + 1):min(s, D - 1)
        k = s - D + 2; a = :(x[$(i + 1)].data, y[$(s - i + 1)].data)
        push!(q.args, :($(Symbol(:t, k + 1)) = _mhi($(Symbol(:t, k + 1)), $a...)))
        k > 0 && push!(q.args, :($(Symbol(:t, k)) = _mlo($(Symbol(:t, k)), $a...)))
    end
    push!(q.args, :(m = _ints(x[$D] ⊻ y[$D]) >> 63), Expr(:tuple, [:((_ints(_WU($(Symbol(:t, k)))) ⊻ m) - m) for k in 1:D+1]...))
    q
end
@inline _shift_columns(t::NTuple, n) = map(_ints, WideFloats.shiftdown(map(_bits, t), n))
"a + t, where t has the exponent f: mostly that of the sum or one less, or the sum is still empty."
@inline function _acc_add(b::_LazyWide{D}, a, t::NTuple{L,_WI}, f::_WI) where {D,L}
    e = a[D+2]; w = _columns(b, a); n = e - f
    if all(_bits(n) <= _WU(1))
        m = n == _WI(1)
        return (ntuple(k -> (@inline; w[k] + vifelse(m, k < L ? t[min(k + 1, L)] : _WI(0), t[k])), Val(L))..., e)
    end
    all(e == _WI(WideFloats.EZERO)) && return (t..., f)
    E = max(e, f)
    (_add_columns(_shift_columns(w, E - e), _shift_columns(t, E - f))..., E)
end
@inline _add_columns(w::NTuple{L}, t::NTuple{L}) where {L} = ntuple(k -> (@inline; w[k] + t[k]), Val(L))
@inline _columns(::_LazyWide{D}, a) where {D} = ntuple(k -> a[k], Val(D + 1))
@inline _acc_mul(b::_LazyWide{D}, a, x, y) where {D} =
    _acc_add(b, a, _product_columns(b, x, y), _ints(x[D+1]) + _ints(y[D+1]))

@inline _is_unit(::_LazyWide{D,false}, x) where {D} =
    all(_ints(x[D+1]) == _WI(1)) && all(abs(x[D]) == _WF(1.0)) && all(foldl(|, ntuple(k -> (@inline; _bits(abs(x[k]))), Val(D - 1))) == _WU(0))
@inline _is_unit(::_LazyWide{D,true}, x) where {D} =
    all(_ints(x[D+1]) == _WI(1)) && all((x[D] & ~_SIGN) == _WU(1)) && all(foldl(|, ntuple(k -> (@inline; x[k]), Val(D - 1))) == _WU(0))
@inline _is_zero(::_LazyWide{D,false}, x) where {D} = all(foldl(|, ntuple(k -> (@inline; _bits(abs(x[k]))), Val(D))) == _WU(0)) && all(_ints(x[D+1]) <= _WI(WideFloats.ELIM))
@inline _is_zero(::_LazyWide{D,true}, x) where {D} = all(foldl(|, ntuple(k -> (@inline; x[k]), Val(D))) & ~_SIGN == _WU(0)) && all(_ints(x[D+1]) <= _WI(WideFloats.ELIM))
@inline _acc_unit(b::_LazyWide{D,false}, a, x, y) where {D} =
    _acc_add(b, a, ntuple(k -> (@inline; k == 1 ? _WI(0) : _digit_int(x[D] * y[max(k - 1, 1)])), Val(D + 1)), _ints(y[D+1]))
@inline function _acc_unit(b::_LazyWide{D,true}, a, x, y) where {D}
    m = _ints(x[D] ⊻ y[D]) >> 63
    _acc_add(b, a, ntuple(k -> (@inline; k == 1 ? _WI(0) : (_ints(y[max(k - 1, 1)] & ~_SIGN) ⊻ m) - m), Val(D + 1)), _ints(y[D+1]))
end

"Signed columns -> digits in [-2^51, 2^51) and the rest above them."
@generated function _balanced_carry(t::NTuple{L,_WI}) where {L}
    q = quote; Base.@_inline_meta; c = _WI(0); end
    for k in 1:L; push!(q.args, :(v = t[$k] + c; c = (v + $(1 << 51)) >> 52; $(Symbol(:d, k)) = v - (c << 52))); end
    push!(q.args, Expr(:tuple, [Symbol(:d, k) for k in 1:L]..., :c))
    q
end
@inline function _acc_carry(b::_LazyWide{D}, a) where {D}       # one place down where the sum has outgrown its columns
    d = _balanced_carry(_columns(b, a)); up = d[D+2] != _WI(0)
    (ntuple(k -> (@inline; vifelse(up, d[k+1], d[k])), Val(D + 1))..., vifelse(up, a[D+2] + 1, a[D+2]))
end
@inline function _acc_round(b::_LazyWide{D,false}, a) where {D}
    d, e, _ = WideFloats.normalize_digits(map(_bits, _balanced_carry(_columns(b, a))), a[D+2] + 1, _WI(0))
    (ntuple(k -> (@inline; _digit_float(_ints(d[k+2]))), Val(D))..., reinterpret(_WF, min(e, WideFloats.ENAN)))
end
@inline _with_sign(t::NTuple, m) = map(x -> (_ints(x) ⊻ m) - m, t)
@inline function _acc_round(b::_LazyWide{D,true}, a) where {D}
    c, top = WideFloats.carry(_columns(b, a), _WU); m = top >> 63; t = (c..., _bits(top))
    any(m != _WI(0)) && (t = WideFloats.carry(_with_sign(t, m), _WU)[1])
    d, e, s = WideFloats.normalize_digits(t, a[D+2] + 1, m)
    r = WideFloats.rounded(ntuple(k -> (@inline; d[k+2]), Val(D)), d[2])
    (ntuple(k -> (@inline; k == D ? r[k] | (_bits(s) & _SIGN) : r[k]), Val(D))..., _bits(min(e, WideFloats.ENAN)))
end

# conversions: Core8 holds the digits, exponents and signs of eight WideFloats
@inline _from_core(b::_LazyWide{D,false}, c::_WCore8{D}) where {D} = _acc_round(b, (_WI(0), _with_sign(c.d, c.s)..., c.e))
@inline _from_core(::_LazyWide{D,true}, c::_WCore8{D}) where {D} = (ntuple(k -> (@inline; k == D ? c.d[k] | (_bits(c.s) & _SIGN) : c.d[k]), Val(D))..., _bits(c.e))
@inline function _to_core(::_LazyWide{D,false}, x) where {D}
    c, t = WideFloats.carry(ntuple(k -> (@inline; _digit_int(x[k])), Val(D)), _WU); m = t >> 63
    c2, _ = WideFloats.carry(_with_sign(c, m), _WU)
    WideFloats.canonical(_WCore8{D}(WideFloats.normalize_digits(c2, _ints(x[D+1]), m)...))
end
@inline _to_core(::_LazyWide{D,true}, x) where {D} =
    WideFloats.canonical(_WCore8{D}(ntuple(k -> (@inline; x[k] & _WMASK), Val(D)), _ints(x[D+1]), _ints(x[D]) >> 63))
_neg_inv(b::_LazyWide{D}, x) where {D} = _from_core(b, (-1 / WideVec{D}(_to_core(b, x))).c)
@inline _value(b::_LazyWide{D}, c::Float64) where {D} = _from_core(b, WideVec(WideFloat{D}(c)).c)
@inline _value_neg(::_LazyWide{D,false}, x) where {D} = ntuple(k -> (@inline; k <= D ? -x[k] : x[k]), Val(D + 1))
@inline _value_neg(::_LazyWide{D,true}, x) where {D} = ntuple(k -> (@inline; k == D ? x[k] ⊻ _SIGN : x[k]), Val(D + 1))
@inline _from_lanes(b::_LazyWide{D}, x::NTuple{8,WideFloat{D}}) where {D} =
    _from_core(b, _WCore8{D}(ntuple(k -> _WU(ntuple(l -> x[l].c.d[k], Val(8))), Val(D)), _WI(ntuple(l -> x[l].c.e, Val(8))), _WI(ntuple(l -> x[l].c.s, Val(8)))))
@inline _to_lane(b::_LazyWide{D}, x, l) where {D} = WideVec{D}(_to_core(b, x))[l]

# ---- complex numbers: real and imaginary part --------------------------------------------------------------------------------------
struct _LazyComplex{B<:_LazyArith} <: _LazyArith
    b::B
    _LazyComplex(b::B) where {B<:_LazyArith} = new{B}(b)
end
_nacc(b::_LazyComplex) = 2_nacc(b.b)
_nval(b::_LazyComplex) = 2_nval(b.b)
_acc_type(b::_LazyComplex) = _acc_type(b.b)
_val_type(b::_LazyComplex) = _val_type(b.b)
_max_terms(b::_LazyComplex) = _max_terms(b.b) ÷ 2
@inline _halves(x::NTuple{N}) where {N} = (ntuple(k -> x[k], Val(N ÷ 2)), ntuple(k -> x[k+N÷2], Val(N ÷ 2)))
@inline _acc_zero(b::_LazyComplex) = (_acc_zero(b.b)..., _acc_zero(b.b)...)
@inline _value(b::_LazyComplex, c::Float64) = (_value(b.b, c)..., _value(b.b, 0.0)...)
@inline function _acc_mul(b::_LazyComplex, a, x, y)
    ar, ai = _halves(a); xr, xi = _halves(x); yr, yi = _halves(y); r = b.b
    (_acc_mul(r, _acc_mul(r, ar, xr, yr), _value_neg(r, xi), yi)..., _acc_mul(r, _acc_mul(r, ai, xr, yi), xi, yr)...)
end
@inline _is_real(b::_LazyComplex, x) = _is_zero(b.b, _halves(x)[2])
@inline _is_unit(b::_LazyComplex, x) = _is_real(b, x) && _is_unit(b.b, _halves(x)[1])
@inline function _acc_real(b::_LazyComplex, a, x, y)
    ar, ai = _halves(a); xr = _halves(x)[1]; yr, yi = _halves(y)
    (_acc_mul(b.b, ar, xr, yr)..., _acc_mul(b.b, ai, xr, yi)...)
end
@inline function _acc_unit(b::_LazyComplex, a, x, y)
    ar, ai = _halves(a); xr = _halves(x)[1]; yr, yi = _halves(y)
    (_acc_unit(b.b, ar, xr, yr)..., _acc_unit(b.b, ai, xr, yi)...)
end
@inline _acc_round(b::_LazyComplex, a) = (h = _halves(a); (_acc_round(b.b, h[1])..., _acc_round(b.b, h[2])...))
@inline _acc_carry(b::_LazyComplex, a) = (h = _halves(a); (_acc_carry(b.b, h[1])..., _acc_carry(b.b, h[2])...))
function _neg_inv(b::_LazyComplex, x)
    r = b.b; xr, xi = _halves(x)
    s = _neg_inv(r, _acc_round(r, _acc_mul(r, _acc_mul(r, _acc_zero(r), xr, xr), xi, xi)))
    (_value_mul(r, xr, s)..., _value_mul(r, _value_neg(r, xi), s)...)
end
@inline _from_lanes(b::_LazyComplex, x::NTuple{8,<:Complex}) = (_from_lanes(b.b, map(real, x))..., _from_lanes(b.b, map(imag, x))...)
@inline _to_lane(b::_LazyComplex, x, l) = (h = _halves(x); complex(_to_lane(b.b, h[1], l), _to_lane(b.b, h[2], l)))

# ---- any of these with the digits lost in the pivots ----------------------------------------------------------------------------------
# One more number in every accumulator: the size of its largest term, as an exponent of 2.
struct _LazyLoss{B<:_LazyArith} <: _LazyArith
    b::B
    _LazyLoss(b::B) where {B<:_LazyArith} = new{B}(b)
end
const _SIZE_ZERO = -(1 << 55)
const _SIZE_INF = 1 << 47                  # Inf and NaN are above it, all finite numbers below
_nacc(b::_LazyLoss) = _nacc(b.b) + 1
_nval(b::_LazyLoss) = _nval(b.b)
_acc_type(b::_LazyLoss) = _acc_type(b.b)
_val_type(b::_LazyLoss) = _val_type(b.b)
_max_terms(b::_LazyLoss) = _max_terms(b.b)
@inline function _float_size(x::_WF)
    n = ((_ints(x) >> 52) & _WI(0x7ff)) - 1023
    vifelse(x == _WF(0.0), _WI(_SIZE_ZERO), vifelse(n == _WI(1024), _WI(2_SIZE_INF), n))
end
"log2 |x|, rounded down or one less"
@inline _size(::_LazyMF, x) = _float_size(x[1])
@inline _size(::_LazyWide{D,false}, x) where {D} = _float_size(x[D]) + 52(_ints(x[D+1]) - 1)
@inline _size(::_LazyWide{D,true}, x) where {D} = _float_size(WideFloats.tofloat(x[D] & ~_SIGN)) + 52(_ints(x[D+1]) - 1)
@inline _size(b::_LazyComplex, x) = (h = _halves(x); max(_size(b.b, h[1]), _size(b.b, h[2])))
@inline _sums(::_LazyLoss, a::NTuple{L}) where {L} = ntuple(k -> a[k], Val(L - 1))
@inline _with_size(b::_LazyLoss, a, n::_WI) = (a..., reinterpret(_acc_type(b), n))
@inline _term_size(b::_LazyLoss, a, x, y) = max(_ints(a[end]), _size(b.b, x) + _size(b.b, y))
@inline _acc_zero(b::_LazyLoss) = _with_size(b, _acc_zero(b.b), _WI(4_SIZE_ZERO))
@inline _acc_mul(b::_LazyLoss, a, x, y) = _with_size(b, _acc_mul(b.b, _sums(b, a), x, y), _term_size(b, a, x, y))
@inline _acc_unit(b::_LazyLoss, a, x, y) = _with_size(b, _acc_unit(b.b, _sums(b, a), x, y), _term_size(b, a, x, y))
@inline _acc_carry(b::_LazyLoss, a) = _with_size(b, _acc_carry(b.b, _sums(b, a)), _ints(a[end]))
@inline _acc_round(b::_LazyLoss, a) = _acc_round(b.b, _sums(b, a))
@inline _value_mul(b::_LazyLoss, x, y) = _value_mul(b.b, x, y)
@inline _is_unit(b::_LazyLoss, x) = _is_unit(b.b, x)
@inline _is_real(b::_LazyLoss, x) = _is_real(b.b, x)
@inline _acc_real(b::_LazyLoss, a, x, y) = _with_size(b, _acc_real(b.b, _sums(b, a), x, y), _term_size(b, a, x, y))
@inline _value(b::_LazyLoss, c::Float64) = _value(b.b, c)
@inline _from_lanes(b::_LazyLoss, x::NTuple{8,Any}) = _from_lanes(b.b, x)
@inline _to_lane(b::_LazyLoss, x, l) = _to_lane(b.b, x, l)
_neg_inv(b::_LazyLoss, x) = _neg_inv(b.b, x)

# What is noted about the pivots: lanes in which one was zero (integers modulo primes), or the digits lost. a: the accumulator, x: its value
@inline _note_none(::_LazyArith) = Vec{8,Bool}(false)
@inline _note_none(::_LazyLoss) = _WI(0)
@inline _note_pivot(::_LazyArith, note, a, x) = note
@inline _note_pivot(b::_LazyLoss, note, a, x) = (n = _size(b.b, x); max(note, vifelse(n > _WI(_SIZE_INF), _WI(-_SIZE_ZERO), _ints(a[end]) - n)))
_note_join(m::Vec{8,Bool}, n::Vec{8,Bool}) = m | n
_note_join(m::_WI, n::_WI) = max(m, n)

# ---- integers modulo eight primes below 2^50 (Montgomery form with R = 2^52) --------------------------------------------------------
# An accumulator (lo, hi) stands for (lo + 2^52 hi) / R. Pivot rows are kept times R, all other values as they are, so that the sum of the
# products x (v R) is rounded to the plain number.
struct _LazyMod{IFMA} <: _LazyArith
    p::_WI
    ninv::_WU                   # -1/p mod 2^52
    r2::_WU                     # R^2 mod p
    pinv::_WF
end
function _LazyMod{IFMA}(p::NTuple{8,UInt64}) where {IFMA}
    all(q -> 2 < q < UInt64(1) << 50 && isodd(q), p) || throw(ArgumentError("the primes must be odd and below 2^50"))
    _LazyMod{IFMA}(_WI(Int64.(p)), _WU(_mont_ninv.(p) .& _M52), _WU(ntuple(l -> UInt64(powermod(big(2), 104, p[l])), Val(8))), _WF(1 ./ Float64.(p)))
end
_nacc(::_LazyMod) = 2
_nval(::_LazyMod) = 1
_acc_type(::_LazyMod) = _WI
_val_type(::_LazyMod{false}) = _WF
_val_type(::_LazyMod{true}) = _WU
_max_terms(::_LazyMod) = 1 << 10
@inline _acc_zero(::_LazyMod) = (_WI(0), _WI(0))
const _HMAG = 2.0^104           # for products of two numbers in [0, 2^52)
const _IHMAG = reinterpret(Int64, _HMAG)
@inline _mod_value(::_LazyMod{true}, x::_WU) = x
@inline _mod_value(::_LazyMod{false}, x::_WU) = WideFloats.tofloat(x)
@inline _mod_int(::_LazyMod{true}, x::_WU) = x
@inline _mod_int(::_LazyMod{false}, x::_WF) = WideFloats.touint(_WU, x)
"(lo, hi) + x y"
@inline function _acc_mul(::_LazyMod{false}, a, x::Tuple{_WF}, y::Tuple{_WF})
    h = fma(x[1], y[1], _WF(_HMAG))
    (a[1] + (_ints(fma(x[1], y[1], (_HMAG - h) + _DMAG)) - _IDMAG), a[2] + (_ints(h) - _IHMAG))
end
@inline _acc_mul(::_LazyMod{true}, a, x::Tuple{_WU}, y::Tuple{_WU}) =
    (_ints(_WU(_mlo(_bits(a[1]).data, x[1].data, y[1].data))), _ints(_WU(_mhi(_bits(a[2]).data, x[1].data, y[1].data))))
@inline function _acc_round(b::_LazyMod, a)
    m(x) = (_mod_value(b, x),); z = _acc_zero(b)
    l = _bits(a[1]) & _WMASK; hi = a[2] + (a[1] >> 52)
    q = _bits(_acc_mul(b, z, m(l), m(b.ninv))[1]) & _WMASK
    u = _acc_mul(b, z, m(q), m(_bits(b.p)))
    (_mod_value(b, _reduce(b, hi + u[2] + ((_ints(l) + u[1]) >> 52))),)
end
"t mod p for |t| < 2^62."
@inline function _reduce(b::_LazyMod, t::_WI)
    t -= convert(_WI, convert(_WF, t) * b.pinv) * b.p
    t = vifelse(t < _WI(0), t + b.p, t)
    _bits(vifelse(t >= b.p, t - b.p, t))
end
@inline _acc_carry(b::_LazyMod, a) = (_WI(0), _ints(_mod_int(b, _acc_round(b, a)[1])))
@inline _value(b::_LazyMod, c::Float64) = (_mod_value(b, _reduce(b, _WI(Int64(c)))),)
"R^2 / x mod p by Fermat's theorem; 0 for x = 0."
function _mod_inv(b::_LazyMod, x)
    e = _bits(b.p - 2); r = _value_mul(b, (_mod_value(b, b.r2),), (_mod_value(b, _WU(1)),))
    for i in 49:-1:0
        r = _value_mul(b, r, r); r = (vifelse(((e >> i) & 1) != _WU(0), _value_mul(b, r, x)[1], r[1]),)
    end
    r
end
