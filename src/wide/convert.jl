# Copies between matrices of BigFloat, MultiFloat or WideFloat elements and panels of digits (`_WidePanel`).

@inline _wide_get(::Type{X}, A::AbstractMatrix{BigFloat}, i, j) where {X} = _get(X, _el(A, i, j))
@inline _wide_get(::Type{WideFloat{D}}, A::AbstractMatrix{<:WideFloat}, i, j) where {D} = @inbounds WideFloat{D}(WideFloats.resize(A[i, j].c, Val(D)))
@inline _wide_get(::Type{X}, A::AbstractMatrix{<:MultiFloat}, i, j) where {X<:WideFloat} = @inbounds X(WideFloats.lane(_from_limbs(map(_WF, A[i, j]._limbs), X), 1))
@inline _wide_set!(A::AbstractMatrix{BigFloat}, i, j, x) = (_put!(_el(A, i, j), x); nothing)
@inline _wide_set!(A::AbstractMatrix{WideFloat{E}}, i, j, x) where {E} = (@inbounds A[i, j] = WideFloat{E}(WideFloats.resize(x.c, Val(E))); nothing)
@inline function _wide_set!(A::AbstractMatrix{MultiFloat{Float64,N}}, i, j, x) where {N}
    y = _to_limbs(WideFloats.WideVec(x).c, Val(N))
    @inbounds A[i, j] = MultiFloat{Float64,N}(map(v -> v[1], y)); nothing
end

"2^n for the eight integers n (|n| ≤ 1022)."
@inline _pow2(n::_WI) = reinterpret(_WF, (n + 1023) << 52)

"Eight numbers given by their limbs (Float64, decreasing) as floating numbers of D digits."
@inline function _from_limbs(x::NTuple{N,_WF}, ::Type{WideFloat{D}}) where {N,D}
    e = ((reinterpret(_WI, x[1]) >> 52) & 2047) - 1021                         # |x| < 2^{e-1}
    a = e >> 1; r = map(v -> v * _pow2(-a) * _pow2(a - e), x)
    _from_fixed(_balance(_limb_digits(r, Val(D + 1))), e, Val(D))
end
# columns 0..L-1 of Σ x, |x| < 1/2: from each limb the digits are taken from the top, exactly
@generated function _limb_digits(x::NTuple{N,_WF}, ::Val{L}) where {N,L}
    q = quote; Base.@_inline_meta; end
    for k in 1:L; push!(q.args, :($(Symbol(:t, k)) = _WI(0))); end
    for n in 1:N
        push!(q.args, :(r = x[$n]))
        for k in L:-1:1
            push!(q.args, :(r = r * 2.0^52; d = round(r); r = r - d; $(Symbol(:t, k)) += _digit_int(d)))
        end
    end
    push!(q.args, Expr(:tuple, [Symbol(:t, k) for k in 1:L]...))
    q
end

@inline function _two_sum(a::_WF, b::_WF)
    s = a + b; t = s - a
    s, (a - (s - t)) + (b - t)
end
"Eight numbers as N limbs: |x_{n+1}| at most half a unit in the last place of x_n."
@inline function _to_limbs(x::_WCore8{D}, ::Val{N}) where {D,N}
    e = 52 * x.e + 1
    y = _digit_limbs(_balance(_to_fixed(x, e, Val(D))), Val(N))
    f = max(min(e, _WI(2000)), _WI(-2000)); a = _pow2(f >> 1); b = _pow2(f - (f >> 1))
    map(v -> v * a * b, y)
end
@generated function _digit_limbs(d::NTuple{D,_WF}, ::Val{N}) where {D,N}
    q = quote; Base.@_inline_meta; end; v(k) = Symbol(:v, k)
    for k in 1:D; push!(q.args, :($(v(k)) = d[$k] * $(2.0^(52 * (k - 1 - D))))); end
    # each pass from the last digit upwards leaves the rounded sum of what remains on top and its errors below
    for n in 0:min(N, D - 1)-1, k in 1:D-1-n
        push!(q.args, :(($(v(k + 1)), $(v(k))) = _two_sum($(v(k + 1)), $(v(k)))))
    end
    for _ in 1:2, k in D:-1:max(D - N + 1, 2)
        push!(q.args, :(($(v(k)), $(v(k - 1))) = _two_sum($(v(k)), $(v(k - 1)))))
    end
    push!(q.args, Expr(:tuple, [k >= 1 ? v(k) : :(_WF(0.0)) for k in D:-1:D-N+1]...))
    q
end

# rows 8g-7:8g of column c of the panel, which are the rows i0 + 8g-7, ... of column j of A (only the rows up to `last`; written from `first` on)
@inline function _wide_read!(P::_WidePanel{D}, A, i0::Int, g::Int, c::Int, j::Int, last::Int) where {D}
    for i in max(c, 8g - 7):8g; @inbounds P[i, c] = i <= last ? _wide_get(WideFloat{D}, A, i0 + i, j) : zero(WideFloat{D}); end
end
@inline function _wide_read!(P::_WidePanel{D}, A::StridedMatrix{MultiFloat{Float64,N}}, i0::Int, g::Int, c::Int, j::Int, last::Int) where {D,N}
    if 8g <= last
        x = ntuple(n -> (@inline; _WF(ntuple(l -> (@inline; @inbounds A[i0+8g-8+l, j]._limbs[n]), Val(8)))), Val(N))
        _wstore!(P, _from_limbs(x, WideFloat{D}), g, c)
    else
        for i in 8g-7:8g; @inbounds P[i, c] = i <= last ? _wide_get(WideFloat{D}, A, i0 + i, j) : zero(WideFloat{D}); end
    end
    nothing
end
@inline function _wide_write!(A, P::_WidePanel, i0::Int, g::Int, c::Int, j::Int, first::Int, last::Int)
    for i in max(first, 8g - 7):min(8g, last); @inbounds _wide_set!(A, i0 + i, j, P[i, c]); end
end
@inline function _wide_write!(A::StridedMatrix{MultiFloat{Float64,N}}, P::_WidePanel, i0::Int, g::Int, c::Int, j::Int, first::Int, last::Int) where {N}
    y = Ref(_to_limbs(_wload(P, g, c), Val(N)))                       # [lane, limb]
    GC.@preserve y begin
        p = Ptr{Float64}(pointer_from_objref(y))
        for i in max(first, 8g - 7):min(8g, last)
            l = i - 8g + 8
            @inbounds A[i0+i, j] = MultiFloat{Float64,N}(ntuple(n -> (@inline; unsafe_load(p, l + 8(n - 1))), Val(N)))
        end
    end
end

# Eight numbers at once: the rows i0 + 1:i0 + n (n ≤ 8, the others are zero) of column j
@inline _wide_eight(::Val{D}, A, i0::Int, n::Int, j::Int) where {D} =
    WideFloats.join_lanes(ntuple(l -> (@inline; l <= n ? _wide_get(WideFloat{D}, A, i0 + l, j).c : zero(WideFloat{D}).c), Val(8)))
@inline function _wide_eight(::Val{D}, A::StridedMatrix{MultiFloat{Float64,N}}, i0::Int, n::Int, j::Int) where {D,N}
    _from_limbs(ntuple(k -> (@inline; _WF(ntuple(l -> (@inline; l <= n ? (@inbounds A[i0+l, j]._limbs[k]) : 0.0), Val(8)))), Val(N)), WideFloat{D})
end
@inline function _wide_put_eight!(A, i0::Int, n::Int, j::Int, x::_WCore8{D}) where {D}
    for l in 1:n; _wide_set!(A, i0 + l, j, WideFloat{D}(WideFloats.lane(x, l))); end
end
@inline function _wide_put_eight!(A::StridedMatrix{MultiFloat{Float64,N}}, i0::Int, n::Int, j::Int, x::_WCore8) where {N}
    y = Ref(_to_limbs(x, Val(N)))
    GC.@preserve y begin
        p = Ptr{Float64}(pointer_from_objref(y))
        for l in 1:n; @inbounds A[i0+l, j] = MultiFloat{Float64,N}(ntuple(k -> (@inline; unsafe_load(p, l + 8(k - 1))), Val(N))); end
    end
end

# Columns 0..H of the numbers x·2^{-e} (|x| < 2^{e-1}) directly from their storage, without the floating form in between.
# st: scratch for 8(H + 1) Int64.
"Columns 0..H of one BigFloat at st[l], st[l + 8], ..."
@inline function _fixed_columns!(st::Ptr{Int64}, l::Int, x, e::Int, ::Val{H}) where {H}
    GC.@preserve x begin
        prec, sg, ex, d = _mpfr_parts(x); n = (prec + 63) >> 6; z = ex < -(Int64(1) << 40); m = Int64(sg < 0 ? -1 : 0)
        p0 = e - ex + 64n - 52(H + 1)                                # bit of the mantissa at the bottom of column 0
        for k in 0:H
            pos = p0 + 52k; w = pos >> 6; sh = pos & 63
            lo = !z && 0 <= w < n ? unsafe_load(d, w + 1) : UInt64(0); hi = !z && 0 <= w + 1 < n ? unsafe_load(d, w + 2) : UInt64(0)
            v = reinterpret(Int64, ((lo >> sh) | ((hi << 1) << (63 - sh))) & WideFloats.MASK)
            unsafe_store!(st, (v ⊻ m) - m, l + 8k)
        end
    end
    nothing
end
@inline _load_columns(st::Ptr{Int64}, ::Val{H}) where {H} = ntuple(k -> (@inline; vload(_WI, st + 64(k - 1))), Val(H + 1))
"The eight numbers get(l), l = 1..n (zero for l > n), in columns with the scales e."
@inline _fixed_eight(get::G, ::Type{T}, n::Int, e::_WI, h::Val{H}, st) where {G,T<:WideFloat,H} =
    _to_fixed(WideFloats.join_lanes(ntuple(l -> (@inline; l <= n ? get(l).c : zero(T).c), Val(8))), e, h)
@inline function _fixed_eight(get::G, ::Type{BigFloat}, n::Int, e::_WI, h::Val{H}, st) where {G,H}
    for l in 1:n; _fixed_columns!(st, l, get(l), e[l], h); end
    for l in n+1:8, k in 0:H; unsafe_store!(st, 0, l + 8k); end
    _load_columns(st, h)
end
@inline function _fixed_eight(get::G, ::Type{MultiFloat{Float64,N}}, n::Int, e::_WI, ::Val{H}, st) where {G,N,H}
    a = _pow2(-(e >> 1)); b = _pow2((e >> 1) - e)
    x = ntuple(k -> (@inline; _WF(ntuple(l -> (@inline; l <= n ? get(l)._limbs[k] : 0.0), Val(8)))), Val(N))
    _limb_digits(map(v -> v * a * b, x), Val(H + 1))
end
