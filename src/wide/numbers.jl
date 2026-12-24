# One element into BigFloat storage and back. Types with a faster way add methods.
_put!(y::MPFRArg, x::Real) = mpfr_set!(y, BigFloat(x; precision=_mpfr_parts(y)[1]))
_get(::Type{X}, y::MPFRArg) where {X} = X(mpfr_set!(BigFloat(; precision=_mpfr_parts(y)[1]), y))

# WideFloats.jl numbers: accepted as matrix elements (numbertypes.jl), with the digits copied to and from the words of BigFloat
# storage directly.

function _put!(y::MPFRArg, a::WideFloat{D}) where {D}
    (!isfinite(a) || iszero(a)) && return mpfr_set!(y, BigFloat(Float64(a)))
    sh = leading_zeros(a.c.d[D]) - (64 - WideFloats.BITS)
    w = Ref(WideFloats.to_words(a.c.d, sh))
    GC.@preserve w begin
        h = Ref(_MPFRHdr(64 * length(w[]), signbit(a) ? -1 : 1, WideFloats.BITS * a.c.e - sh, Ptr{UInt64}(Base.unsafe_convert(Ptr{eltype(w)}, w))))
        GC.@preserve h mpfr_set!(y, Ptr{BigFloat}(Base.unsafe_convert(Ptr{_MPFRHdr}, h)))
    end
    return y
end

function _get(::Type{WideFloat{D}}, y::MPFRArg) where {D}
    GC.@preserve y begin
        prec, s, ex, d = _mpfr_parts(y)
        abs(ex) < Int64(1) << 40 || return WideFloat{D}(copysign(ex == _EZERO ? 0.0 : ex == _EINF ? Inf : NaN, s))
        n = cld(prec, 64); e = cld(ex, WideFloats.BITS)
        low = 64n - ex + WideFloats.BITS * (e - D)                         # bits of the number below the last digit
        up = low > 0 && isodd(WideFloats.word_bits(d, n, low - 1))
        c, over = WideFloats.carry(ntuple(k -> (@inline; reinterpret(Int64, WideFloats.word_bits(d, n, low + WideFloats.BITS * (k - 1))) + (k == 1 && up)), Val(D)), UInt64)
        C = WideFloats.Core1{D}
        return WideFloat{D}(over == 0 ? C(c, e, s < 0 ? -1 : 0) : C(WideFloats.one_digit(C, 1).d, e + 1, s < 0 ? -1 : 0))
    end
end

@inline _mpfr_exp(x::WideFloat) = iszero(x) ? _EZERO : isfinite(x) ? exponent(x) + 1 : isnan(x) ? _ENAN : _EINF
