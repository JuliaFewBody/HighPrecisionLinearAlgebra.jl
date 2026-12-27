# Residues, reconstruction and the arithmetic of a factorization panel for eight numbers at a time, on the digits of
# WideFloats.jl (base 2^52).
#
# Inside a panel, row i is held in fixed point: x·2^{-e_i} = Σ_k d_k 2^{52(k-1-H)}, k = 1..H, with signed digits
# |d_k| ≤ 2^51 stored as Float64. All terms of a sum then have their digits in the same places: products are accumulated
# in Int64 columns and carried once. The product of an entry of row i and one of row j has the scale 2^{e_i + e_j}, which is
# also the scale of the reconstructed integers of the Ozaki scheme, so these are subtracted column by column as well.
const _WU = WideFloats.VU
const _WI = WideFloats.VI
const _WF = WideFloats.VF
const _WCore1 = WideFloats.Core1
const _WCore8 = WideFloats.Core8
const _WMASK = WideFloats.MASK
const _M26 = Int64(2)^26 - 1

# Digits <-> Float64 and exact sums of products by bit patterns: x + _DMAG has the integer |x| ≤ 2^51 in its low bits
const _DMAG = 1.5 * 2.0^52
const _IDMAG = reinterpret(Int64, _DMAG)
const _PMAG = 1.5 * 2.0^104
const _IPMAG = reinterpret(Int64, _PMAG)
@inline _digit_float(d::_WI) = reinterpret(_WF, d + _IDMAG) - _DMAG
@inline _digit_int(x::_WF) = reinterpret(_WI, x + _DMAG) - _IDMAG
@inline _fld52(u::_WI) = (((u + 52 * 2^20) * 2643056798) >> 37) - 2^20                      # floor(u/52) for |u| < 2^25

const _WIDE_TERMS = 32          # residues: 32 · 2^25 · 2^23 = 2^53 (pieces below 2^25, powers below 2^(bp-1), primes below 2^24)
const _WIDE_CHUNK = 7           # reconstruction: 7 · 2^23 · 2^25 < 2^51 between additions into Int64

"""
Constants of `_CrtParams` for H fixed-point digits (52H ≥ B + up + 2, primes below 2^24). The integers are round(x·2^{B + up}) for numbers x
in fixed point, |x| < 1/2, and the reconstructed columns are those of Z·2^{-2B - head}.
"""
struct _WideCrt{H}
    B::Int
    p::Vector{Float64}
    pinv::Vector{Float64}
    f::Vector{Float64}
    pw::Matrix{Float64}         # pw[2k-1, m], pw[2k, m]: symmetric residues that belong to the low and high half of digit k
    rnd::Vector{Float64}        # rnd[k]: (d + rnd) - rnd rounds digit k to the last bit kept (0: nothing to round)
    C::Matrix{Float64}          # signed 26-bit digits of c_m from the guard digit upwards; last columns: P and 2^13 P
end
function _WideCrt{H}(cp::_CrtParams; up::Int=0, head::Int=0) where {H}
    ps = Int.(cp.p); nm = length(ps); P = prod(BigInt, ps); B = cp.B; s = 52H - B - up
    s >= 2 && maximum(ps) < 2^24 || throw(ArgumentError("$H digits are too few for $B bits, or the primes are too large"))
    sym(r, p) = r > p ÷ 2 ? r - p : r
    drop = s ÷ 52                                               # whole digits below the last bit kept
    pw = zeros(2H, nm)
    for (m, p) in enumerate(ps), k in drop+1:H
        q(e) = Float64(sym(Int(powermod(big(2), e, big(p))), p))
        pw[2k-1, m] = q(52(k - 1) - s); pw[2k, m] = q(52(k - 1) + 26 - s) * 2.0^-26
    end
    rnd = [k == drop + 1 ? 1.5 * 2.0^(52 + s - 52drop) : 0.0 for k in 1:H]
    # Z·2^{-2B-head} has its digit k (k = 0: guard) at the bits 52(k-1) + 2B + head - 52H of Z; a shift by g moves them to multiples of 52
    L = 2B + head - 52H; g = mod(-L, 52); o = (L + g) ÷ 52; C = zeros(2(H + 1), nm + 2)
    for m in 1:nm+2
        x = (m > nm ? P << (13 * (m - nm - 1)) : (Pm = P ÷ ps[m]; Pm * invmod(Pm % ps[m], ps[m]))) << g
        k = 0
        while x != 0
            r = Int(mod(x, big(2)^26)); r >= 2^25 && (r -= 2^26)
            j = k - 2(o - 1) + 1
            1 <= j <= 2(H + 1) && (C[j, m] = r)
            x = (x - r) >> 26; k += 1
        end
    end
    _WideCrt{H}(B, cp.p, cp.pinv, cp.f, pw, rnd, C)
end

const _WIDECRT_CACHE = Dict{Tuple{_CrtParams,Int,Int,Int},Any}()
"`_WideCrt{H}(cp; up, head)`, cached: building it takes up to a millisecond."
function _wide_crt(::Val{H}, cp::_CrtParams, up::Int=0, head::Int=0) where {H}
    lock(_CRTP_LOCK) do
        length(_WIDECRT_CACHE) < 2_CRTP_MAX || empty!(_WIDECRT_CACHE)
        get!(() -> _WideCrt{H}(cp; up, head), _WIDECRT_CACHE, (cp, H, up, head))::_WideCrt{H}
    end
end

"""
Signed columns 0..H (0: guard) -> digits 1..H in [-2^51, 2^51]; the last column counts modulo 2^52. The number the digits stand for is
in (-1/2, 1/2). Just below 1/2 the last digit rounds up to 2^51, which is -2^51 modulo 2^52: `_top_digit` finds its sign from
what is below it, down to the part of the guard digit that is rounded away.
"""
@generated function _balance(t::NTuple{L,_WI}) where {L}
    q = quote
        Base.@_inline_meta
        c = (t[1] + $(1 << 51)) >> 52; g = t[1] - (c << 52)
    end
    for k in 2:L
        push!(q.args, :(v = t[$k] + c; c = (v + $(1 << 51)) >> 52; $(Symbol(:d, k)) = _digit_float(v - (c << 52))))
    end
    d = Expr(:tuple, [Symbol(:d, k) for k in 2:L]...)
    push!(q.args, :(any($(Symbol(:d, L)) == _WF(-2.0^51)) ? _top_digit($d, g) : $d))
    q
end
"The digits d with the last one, where it is -2^51, turned into 2^51 if the rest is negative; g: the rounded guard digit."
@noinline function _top_digit(d::NTuple{H,_WF}, g::_WI) where {H}
    r = _digit_float(g); for k in 1:H-1; r = muladd(r, _WF(2.0^-52), d[k]); end            # the sum has the sign of the rest
    ntuple(k -> (@inline; k == H ? vifelse((d[H] == _WF(-2.0^51)) & (r < _WF(0.0)), _WF(2.0^51), d[H]) : d[k]), Val(H))
end

"""
Columns t ± x·l, cut below the guard digit; l: J digits in memory for all eight numbers (`ST` apart), J = H, or H + 1 with an integer digit.
Each product is split exactly into its high and low parts, whose bit patterns are summed as integers.
"""
@generated function _addmul(t::NTuple{L,_WI}, x::NTuple{H,_WF}, l::Ptr{Float64}, ::Val{J}, ::Val{SG}, ::Val{ST}=Val(1)) where {L,H,J,SG,ST}
    q = quote; Base.@_inline_meta; end
    off = zeros(Int64, L); op = SG > 0 ? :+ : :-; s(k) = Symbol(:t, k)
    for k in 1:L; push!(q.args, :($(s(k)) = t[$k])); end
    for j in 0:J-1
        push!(q.args, :(y = _WF(unsafe_load(l, $(ST * j + 1)))))
        for i in max(0, H - 2 - j):H-1
            k = i + j - H + 2                                   # column of the low part
            push!(q.args, :(h = fma(x[$(i + 1)], y, _PMAG)))
            k + 1 <= L && (push!(q.args, :($(s(k + 1)) = $op($(s(k + 1)), reinterpret(_WI, h)))); off[k+1] += _IPMAG)
            k >= 1 && (push!(q.args, :($(s(k)) = $op($(s(k)), reinterpret(_WI, fma(x[$(i + 1)], y, (_PMAG - h) + _DMAG))))); off[k] += _IDMAG)
        end
    end
    push!(q.args, Expr(:tuple, [:($(s(k)) - $(SG * off[k])) for k in 1:L]...))
    q
end

"Move the carries of the columns up, so that further products can be added; the top column keeps everything."
@generated function _carry_columns(t::NTuple{L,_WI}) where {L}
    q = quote; Base.@_inline_meta; c = _WI(0); end
    for k in 1:L-1; push!(q.args, :(v = t[$k] + c; c = (v + $(1 << 51)) >> 52; $(Symbol(:d, k)) = v - (c << 52))); end
    push!(q.args, :($(Symbol(:d, L)) = t[$L] + c)); push!(q.args, Expr(:tuple, [Symbol(:d, k) for k in 1:L]...))
    q
end
@inline _load_digits(p::Ptr{Float64}, ::Val{D}) where {D} = ntuple(k -> (@inline; vload(_WF, p + 64(k - 1))), Val(D))
"The numbers x·2^{-e} (|x| < 2^{e-1}) as columns 0..H."
@inline function _to_fixed(x::_WCore8{D}, e::_WI, ::Val{H}) where {D,H}
    u = max(52 * x.e - e, -2^24); n = -_fld52(u); t = reinterpret(_WU, u + 52n)
    d = WideFloats.shiftdown(WideFloats.topdigits(x.d, Val(H + 2)), n)
    ntuple(k -> (@inline; (reinterpret(_WI, WideFloats.shift_left(d[k+1], d[k], t)) ⊻ x.s) - x.s), Val(H + 1))
end
"The number with the digits x and scale 2^e, as a floating number of D digits."
@inline function _from_fixed(x::NTuple{H,_WF}, e::_WI, ::Val{D}) where {H,D}
    d0, c = WideFloats.carry(ntuple(k -> (@inline; _digit_int(x[k])), Val(H)), _WU)
    neg = c < _WI(0)
    d = WideFloats.pick(neg, WideFloats.carry(WideFloats.negated(d0), _WU)[1], d0)
    r = _fld52(e + 51); sh = reinterpret(_WU, 52r - e); up = _WU(52) - sh
    y = ntuple(k -> (@inline; k == 1 ? (d[1] << up) & _WMASK : k == H + 1 ? d[H] >> sh : (d[k-1] >> sh) | ((d[min(k, H)] << up) & _WMASK)), Val(H + 1))
    z, ez, s = WideFloats.normalize_digits(y, r, vifelse(neg, _WI(-1), _WI(0)))
    _WCore8{D}(WideFloats.topdigits(z, Val(D)), ez, s)
end

# J digit sums Σ_m z[1:8, m] C[k0 + j, m]
@generated function _digit_sums(z::Ptr{Float64}, C::Ptr{Float64}, nm::Int, ld::Int, ::Val{J}) where {J}
    s(j) = Symbol(:s, j); t(j) = Symbol(:t, j)
    quote
        Base.@_noinline_meta
        mag = _WF(_DMAG); $([:($(t(j)) = _WI(0)) for j in 1:J]...)
        m = 0; n = 0
        while m < nm
            e = min(m + _WIDE_CHUNK, nm); $([:($(s(j)) = mag) for j in 1:J]...)
            while m < e
                x = vload(_WF, z + 64m); c = C + 8ld * m
                $([:($(s(j)) = muladd(x, _WF(unsafe_load(c, $j)), $(s(j)))) for j in 1:J]...)
                m += 1
            end
            $([:($(t(j)) += reinterpret(_WI, $(s(j)))) for j in 1:J]...); n += 1
        end
        off = n * _IDMAG
        $(Expr(:tuple, [:($(t(j)) - off) for j in 1:J]...))
    end
end
@generated function _all_digit_sums(z, C, nm, ::Val{N}) where {N}
    q = quote; Base.@_inline_meta; end; r = Symbol[]
    for g in 0:6:N-1
        J = min(6, N - g); v = [Symbol(:v, g + j) for j in 1:J]; append!(r, v)
        push!(q.args, :($(Expr(:tuple, v...)) = _digit_sums(z, C + $(8g), nm, $N, Val($J))))
    end
    push!(q.args, Expr(:tuple, r...))
    q
end

"""
Columns t - Z·2^{-2B}, where Z are the eight integers with the residues at Z, Z + st, ... (st in bytes; multiples of the primes
allowed). pz: scratch for 8(nm + 2) numbers. Z = Σ z_m c_m - qP with q = round(Σ z_m f_m) up to nm·p/2, so q is split in two.
"""
@inline function _sub_reconstructed(t::NTuple{L,_WI}, Z::Ptr{Float64}, st::Int, w::_WideCrt, pz::Ptr{Float64}) where {L}
    nm = length(w.p); s = _WF(0.0)
    for m in 1:nm
        x = vload(_WF, Z + st * (m - 1))
        r = muladd(-round(x * _WF(unsafe_load(pointer(w.pinv), m))), _WF(unsafe_load(pointer(w.p), m)), x)
        s = muladd(r, _WF(unsafe_load(pointer(w.f), m)), s)
        vstore(r, pz + 64(m - 1))
    end
    q = -round(s); h = round(q * 2.0^-13)
    vstore(muladd(h, _WF(-2.0^13), q), pz + 64nm); vstore(h, pz + 64(nm + 1))
    c = _all_digit_sums(pz, pointer(w.C), nm + 2, Val(2L))
    ntuple(k -> (@inline; t[k] - c[2k-1] - ((c[2k] & _M26) << 26) - (k > 1 ? c[max(2k - 2, 1)] >> 26 : _WI(0))), Val(L))
end

@generated function _dot_powers(q::NTuple{N,_WF}, pw::Ptr{Float64}, p::NTuple{J,_WF}, pinv::NTuple{J,_WF}) where {N,J}
    b = quote; Base.@_inline_meta; end; s(j) = Symbol(:s, j)
    for j in 1:J; push!(b.args, :($(s(j)) = q[1] * _WF(unsafe_load(pw, $(1 + N * (j - 1)))))); end
    for k in 2:N, j in 1:J
        push!(b.args, :($(s(j)) = muladd(q[$k], _WF(unsafe_load(pw, $(k + N * (j - 1)))), $(s(j)))))
        k % (_WIDE_TERMS - 1) == 0 && k < N && push!(b.args, :($(s(j)) = muladd(-round($(s(j)) * pinv[$j]), p[$j], $(s(j)))))
    end
    push!(b.args, Expr(:tuple, [s(j) for j in 1:J]...))
    b
end
@inline function _symmetric_mod(x::_WF, p::_WF, pinv::_WF)
    r = muladd(-round(x * pinv), p, x); h = 0.5p
    r = vifelse(r > h, r - p, r)
    vifelse(r < -h, r + p, r)
end
@inline function _store_residues!(buf, q::NTuple{N}, w::_WideCrt, m, ::Val{J}) where {N,J}
    p = ntuple(j -> (@inline; _WF(unsafe_load(pointer(w.p), m + j))), Val(J))
    pinv = ntuple(j -> (@inline; _WF(unsafe_load(pointer(w.pinv), m + j))), Val(J))
    s = _dot_powers(q, pointer(w.pw) + 8N * m, p, pinv)
    ntuple(j -> (@inline; vstore(_symmetric_mod(s[j], p[j], pinv[j]), buf + 64(m + j - 1)); nothing), Val(J))
    nothing
end
"buf[1:8, m] = round(x·2^B) mod p_m (symmetric) for the eight numbers x with these digits."
@inline function _fixed_residues!(buf::Ptr{Float64}, x::NTuple{H,_WF}, w::_WideCrt{H}) where {H}
    y = ntuple(k -> (@inline; r = unsafe_load(pointer(w.rnd), k); (x[k] + r) - r), Val(H))
    q = ntuple(k -> (@inline; d = y[(k+1)>>1]; h = (d + 1.5 * 2.0^78) - 1.5 * 2.0^78; isodd(k) ? d - h : h), Val(2H))
    nm = length(w.p); m = 0
    while m + 4 <= nm; _store_residues!(buf, q, w, m, Val(4)); m += 4; end
    while m < nm; _store_residues!(buf, q, w, m, Val(1)); m += 1; end
    nothing
end

"Transpose of 8 × 8 numbers given by columns."
@inline function _transpose8(a::NTuple{8,Vec{8,T}}) where {T}
    lo = Val((0, 8, 2, 10, 4, 12, 6, 14)); hi = Val((1, 9, 3, 11, 5, 13, 7, 15))
    b = ntuple(k -> (@inline; j = 2((k - 1) >> 1); shufflevector(a[j+1], a[j+2], isodd(k) ? lo : hi)), Val(8))
    lo2 = Val((0, 1, 8, 9, 4, 5, 12, 13)); hi2 = Val((2, 3, 10, 11, 6, 7, 14, 15))
    c = (shufflevector(b[1], b[3], lo2), shufflevector(b[2], b[4], lo2), shufflevector(b[1], b[3], hi2), shufflevector(b[2], b[4], hi2),
         shufflevector(b[5], b[7], lo2), shufflevector(b[6], b[8], lo2), shufflevector(b[5], b[7], hi2), shufflevector(b[6], b[8], hi2))
    lo4 = Val((0, 1, 2, 3, 8, 9, 10, 11)); hi4 = Val((4, 5, 6, 7, 12, 13, 14, 15))
    ntuple(k -> (@inline; k <= 4 ? shufflevector(c[k], c[k+4], lo4) : shufflevector(c[k-4], c[k], hi4)), Val(8))
end
"In memory, distances between columns in bytes."
@inline function _transpose8!(dst::Ptr{Float64}, ds::Int, src::Ptr{Float64}, ss::Int)
    b = _transpose8(ntuple(k -> (@inline; vload(_WF, src + ss * (k - 1))), Val(8)))
    ntuple(k -> (@inline; vstore(b[k], dst + ds * (k - 1)); nothing), Val(8))
    nothing
end

@inline function _wide_put_residues!(Fp, pb, sb, w, nm, s1, i0)
    ld = size(Fp, 1); GC.@preserve Fp for m in 1:nm
        dst = pointer(Fp, s1 + ld * (i0 + size(Fp, 2) * (m - 1))); src = pb + 64(m - 1); k = 0
        while k + 8 <= w; _transpose8!(dst + 8k, 8ld, src + sb * k, sb); k += 8; end
        for c in k+1:w, l in 1:8; unsafe_store!(dst + 8ld * (l - 1), unsafe_load(src + sb * (c - 1), l), c); end
    end
    nothing
end


"f(slot, range) on the threads, taking `chunk` items of r at a time."
function _wide_parallel(f::F, r::UnitRange{Int}, chunk::Int) where {F}
    isempty(r) && return nothing
    n = min(_nthreads(), cld(length(r), chunk))
    n == 1 && return f(1, r)
    next = Threads.Atomic{Int}(first(r))
    @sync for slot in 1:n
        @_spawn while true
            a = Threads.atomic_add!(next, chunk)
            a > last(r) && break
            f(slot, a:min(a + chunk - 1, last(r)))
        end
    end
    nothing
end

"Digits (`WideFloat{D}`) used inside for numbers of `bits` bits: few sizes, so that they can be compiled with the package."
const _WIDE_SIZES = (6, 8, 11, 16, 21)
_wide_size(bits::Int) = findfirst(D -> WideFloats.BITS * (D - 1) + 1 >= bits, _WIDE_SIZES)
_wide_val(bits::Int) = Val(_WIDE_SIZES[_wide_size(bits)])
# Float64x2 is as fast with its own arithmetic
const _WideElem = Union{BigFloat,WideFloat,MultiFloat{Float64,3},MultiFloat{Float64,4}}

# --- a block of numbers, eight rows at a time ---
"Rows 1:8g and n columns of numbers with D digits: digits [lane, digit, group, column], exponents and signs [lane, group, column]."
struct _WidePanel{D}
    d::Array{UInt64,4}
    e::Array{Int64,3}
    s::Array{Int64,3}
end
_WidePanel{D}(g::Int, n::Int) where {D} = _WidePanel{D}(zeros(UInt64, 8, D, g, n), fill(WideFloats.EZERO, 8, g, n), zeros(Int64, 8, g, n))
"A panel in working memory (`_with_work`), not cleared, and the numbers it takes there."
_work_panel(::Val{D}, w, o, g::Int, n::Int) where {D} = _WidePanel{D}(_take!(w, o, UInt64, 8, D, g, n), _take!(w, o, Int64, 8, g, n), _take!(w, o, Int64, 8, g, n))
_panel_size(::Val{D}, g::Int, n::Int) where {D} = _work_size(8, D, g, n) + 2_work_size(8, g, n)
@inline function _wload(A::_WidePanel{D}, g, c) where {D}
    o = 64 * (g - 1 + size(A.d, 3) * (c - 1))
    _WCore8{D}(ntuple(k -> (@inline; vload(_WU, pointer(A.d) + D * o + 64(k - 1))), Val(D)), vload(_WI, pointer(A.e) + o), vload(_WI, pointer(A.s) + o))
end
@inline function _wstore!(A::_WidePanel{D}, v::_WCore8{D}, g, c) where {D}
    o = 64 * (g - 1 + size(A.d, 3) * (c - 1))
    ntuple(k -> (@inline; vstore(v.d[k], pointer(A.d) + D * o + 64(k - 1)); nothing), Val(D))
    vstore(v.e, pointer(A.e) + o); vstore(v.s, pointer(A.s) + o)
    nothing
end
Base.@propagate_inbounds function Base.getindex(A::_WidePanel{D}, i::Int, c::Int) where {D}
    g = (i - 1) >> 3 + 1; l = (i - 1) & 7 + 1
    WideFloat{D}(_WCore1{D}(ntuple(k -> (@inline; A.d[l, k, g, c]), Val(D)), A.e[l, g, c], A.s[l, g, c]))
end
Base.@propagate_inbounds function Base.setindex!(A::_WidePanel{D}, x::WideFloat{D}, i::Int, c::Int) where {D}
    g = (i - 1) >> 3 + 1; l = (i - 1) & 7 + 1
    for k in 1:D; A.d[l, k, g, c] = x.c.d[k]; end
    A.e[l, g, c] = x.c.e; A.s[l, g, c] = x.c.s
    A
end
