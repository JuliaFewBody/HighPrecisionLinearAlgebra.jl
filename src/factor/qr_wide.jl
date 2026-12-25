# Columns of a QR panel factored one by one on the digits of WideFloats.jl, eight rows at a time (src/wide/fixed.jl): the work of
# `_geqr2_team!`. Column c is held in fixed point with a scale from its norm, which the reflections keep, so nothing can overflow.

const _WIDE_QR_MIN = Ref(48)         # shortest one

"Columns t + x·y (numbers eight by eight), cut below the guard digit as in `_addmul`."
@generated function _addmul_eight(t::NTuple{L,_WI}, x::NTuple{H,_WF}, y::NTuple{H,_WF}) where {L,H}
    q = quote; Base.@_inline_meta; end; off = zeros(Int64, L); s(k) = Symbol(:t, k)
    for k in 1:L; push!(q.args, :($(s(k)) = t[$k])); end
    for j in 0:H-1, i in max(0, L - 3 - j):H-1
        k = i + j - H + 2                                           # column of the low part
        push!(q.args, :(h = fma(x[$(i + 1)], y[$(j + 1)], _PMAG)))
        k + 1 <= L && (push!(q.args, :($(s(k + 1)) += reinterpret(_WI, h))); off[k+1] += _IPMAG)
        k >= 1 && (push!(q.args, :($(s(k)) += reinterpret(_WI, fma(x[$(i + 1)], y[$(j + 1)], (_PMAG - h) + _DMAG)))); off[k] += _IDMAG)
    end
    push!(q.args, Expr(:tuple, [:($(s(k)) - $(off[k])) for k in 1:L]...))
    q
end
"All 2H columns of x·x added to t."
@generated function _addsquare(t::NTuple{L,_WI}, x::NTuple{H,_WF}) where {L,H}
    @assert L == 2H
    q = quote; Base.@_inline_meta; end; off = zeros(Int64, L); s(k) = Symbol(:t, k)
    for k in 1:L; push!(q.args, :($(s(k)) = t[$k])); end
    for j in 1:H, i in 1:H
        push!(q.args, :(h = fma(x[$i], x[$j], _PMAG); $(s(i + j)) += reinterpret(_WI, h); $(s(i + j - 1)) += reinterpret(_WI, fma(x[$i], x[$j], (_PMAG - h) + _DMAG))))
        off[i+j] += _IPMAG; off[i+j-1] += _IDMAG
    end
    push!(q.args, Expr(:tuple, [:($(s(k)) - $(off[k])) for k in 1:L]...))
    q
end
const _CARRY_EVERY = 32              # products between carries: 32 · H (2^50 + 2^51) < 2^61 for H ≤ 21

"The lanes of several column tuples (columns [8, L, q] at p) added up, to r[k, q]: every task for its own sums."
function _fold_lanes!(r::Ptr{Int64}, p::Ptr{Int64}, L::Int, nq::Int)
    for i in 0:L*nq-1; unsafe_store!(r, sum(vload(_WI, p + 64i)), i + 1); end
end
"Σ_k c[k] 2^{52(k - 1 - F)} · 2^e as a number of E digits; k = 1 has the weight 2^{-52F}."
function _wide_from_columns(c::AbstractVector{Int64}, F::Int, e::Int, ::Val{E}) where {E}
    x = zero(WideFloat{E})
    for k in length(c):-1:1; x += ldexp(WideFloat{E}(c[k]), 52(k - 1 - F) + e); end
    x
end

"Householder QR of the panel A (m × n, n ≤ `_WIDE_QR_LEAF`) with its T; the layout of `_geqr2_team!`."
_geqr2_wide!(A, Tm) = _geqr2_wide!(A, Tm, Val(_WIDE_SIZES[_wide_size(_nbits(A))]))
function _geqr2_wide!(A, Tm, ::Val{D}) where {D}
    m, n = size(A); T = eltype(A); E = D + 1; X = WideFloat{E}; ng = cld(m, 8); hD = Val(D)
    ec = zeros(Int, n); GC.@preserve A _wide_parallel((_, r) -> for j in r; ec[j] = _row_scale((c, i) -> _el(A, i, c), j, m, Val(T <: MultiFloat)); end, 1:n, max(1, 2048 ÷ m))
    for j in 1:n; ec[j] = (ec[j] == typemin(Int) ? 0 : ec[j]) + ndigits(m; base=2) ÷ 2 + 5; end          # 16 times the norm
    dg = Vector{Float64}(undef, 8 * D * n * ng)                                                            # [8, digit, column, g]
    rng = collect(Iterators.partition(1:ng, cld(ng, clamp(ng * n ÷ 64, 1, Threads.nthreads())))); nt = length(rng)      # (assigned once: the closures use it)
    Lq = 2D; st = 8 * (max(Lq, (D + 1) * n) + 8); acc = zeros(Int64, st * nt)                               # sums of the tasks
    Lr = max(Lq, (D + 1) * n) + 8; red = zeros(Int64, Lr, nt); sums = zeros(Int64, Lr)                       # their lanes added, and the totals
    Rd = zeros(D + 1); qR = Ref(0); wd = zeros(D, n); β = zeros(X, n); R = zeros(WideFloat{D}, n, n); Tx = zeros(X, n, n); U = zeros(X, n, n); skip = Ref(false)
    dig(c, g) = pointer(dg) + 64D * (c - 1 + n * (g - 1)); ap(t) = pointer(acc) + 8st * (t - 1)
    zero_ = ntuple(_ -> _WI(0), Val(D + 1)); zq = ntuple(_ -> _WI(0), Val(2D)); lanes = _WI((1, 2, 3, 4, 5, 6, 7, 8))
    one_ = ntuple(k -> _WF(k == D ? 2.0^50 : 0.0), hD)                                                     # 1·2^{-2}
    mask(x, keep) = map(v -> (@inline; vifelse(keep, v, _WF(0.0))), x)
    function square!(gs, t, j)                                        # Σ_{i > j} of the squares of column j, exactly
        s = zq; c = 0
        for g in gs
            8g <= j && continue
            s = _addsquare(s, mask(_load_digits(dig(j, g), hD), lanes + 8(g - 1) > _WI(j)))
            (c += 1) % _CARRY_EVERY == 0 && (s = _carry_columns(s))
        end
        _store_columns!(ap(t), _carry_columns(s)); _fold_lanes!(pointer(red, Lr * (t - 1) + 1), ap(t), Lq, 1)
    end
    total!(L) = (fill!(sums, 0); for t in 1:nt; @simd for i in 1:L; @inbounds sums[i] += red[i, t]; end; end)
    function chunk!(k, t)
        gs = rng[t]
        GC.@preserve dg acc red Rd wd if k == 0
            buf = Vector{Int64}(undef, 8 * (D + 2))
            GC.@preserve A buf for g in gs, c in 1:n
                i0 = 8(g - 1); nl = min(8, m - i0)
                _store_columns!(dig(c, g), _balance(_fixed_eight(l -> (@inline; _el(A, i0 + l, c)), T, nl, _WI(ec[c]), hD, pointer(buf))))
            end
            square!(gs, t, 1)
        elseif isodd(k)                                               # v = x / (α - β), and the products of v with all columns
            j = (k + 1) >> 1
            for c in 1:n; _store_columns!(ap(t) + 64 * (D + 1) * (c - 1), zero_); end
            q = qR[]; cnt = 0
            for g in gs
                8g < j && (_store_columns!(dig(j, g), map(_ -> _WF(0.0), one_)); continue)
                i = lanes + 8(g - 1); x = _load_digits(dig(j, g), hD)
                y0 = _balance(_addmul(zero_, x, pointer(Rd), Val(D + 1), Val(1)))
                y = skip[] ? map(_ -> _WF(0.0), y0) : q > 0 ? ntuple(d -> d > q ? y0[d-q] : _WF(0.0), hD) : y0
                eq = i == _WI(j); gt = i > _WI(j)
                v = map((a, o) -> (@inline; vifelse(eq, o, vifelse(gt, a, _WF(0.0)))), y, one_)
                _store_columns!(dig(j, g), v)
                carry = (cnt += 1) % _CARRY_EVERY == 0 || g == last(gs)
                for c in 1:n
                    pc = ap(t) + 64 * (D + 1) * (c - 1)
                    s = _addmul_eight(_load_columns(pc, hD), v, _load_digits(dig(c, g), hD))
                    _store_columns!(pc, carry ? _carry_columns(s) : s)
                end
            end
            _fold_lanes!(pointer(red, Lr * (t - 1) + 1), ap(t), D + 1, n)
        else                                                          # the update by column j, and the squares of column j + 1
            j = k >> 1
            j < n || return nothing
            for g in gs
                8g < j && continue
                v = _load_digits(dig(j, g), hD)
                skip[] || for c in j+1:n
                    pc = dig(c, g)
                    _store_columns!(pc, _balance(_addmul(_columns(_load_digits(pc, hD)), v, pointer(wd) + 8D * (c - 1), hD, Val(-1))))
                end
            end
            square!(gs, t, j + 1)
        end
        nothing
    end
    elem(i, c) = (g = (i - 1) >> 3; l = (i - 1) & 7; x = zero(X); for d in 1:D; x += ldexp(X(dg[l+1+8*(d-1+D*(c-1+n*g))]), 52(d - 1 - D) + ec[c]); end; x)
    function reflector!(j)                                            # β and 1 / (α - β) of column j
        total!(Lq); σ = _wide_from_columns(view(sums, 1:Lq), 2D, 2ec[j], Val(E)); α = elem(j, j)
        skip[] = iszero(σ)
        if skip[]; β[j] = α; return nothing; end
        b = sqrt(α * α + σ); signbit(α) || (b = -b); β[j] = b; r = inv(α - b)
        q = max(0, fld(exponent(r) + ec[j] - 2 + 2, 52)); qR[] = q                                          # v·2^{-2} = (x·2^{-e}) · (r 2^{e-2})
        Rd .= _fixed_digits(WideFloat{D}(WideFloats.resize(r.c, hD)), 52 + 52q - (ec[j] - 2), hD)
        nothing
    end
    function row!(j)                                                  # τ, the multipliers of the update, and the products of v with the columns before it
        skip[] && return nothing
        total!((D + 1) * n); τ = 2 / _wide_from_columns(view(sums, (D+1)*(j-1)+1:(D+1)*j), D + 1, 4, Val(E)); Tx[j, j] = τ; τ8 = WideFloats.WideVec{E}(WideFloats.WideVec(τ).c)
        for c0 in 0:8:n-1                                             # eight columns at a time
            t = ntuple(k -> (@inline; k == 1 ? _WI(0) : _WI(ntuple(l -> (@inline; c0 + l <= n ? (@inbounds sums[(D+1)*(c0+l-1)+k-1]) : 0), Val(8)))), Val(D + 2))
            ev = _WI(ntuple(l -> (@inline; j < c0 + l <= n ? (@inbounds ec[c0+l]) : 2), Val(8)))
            z = _from_fixed(_balance(t), ev + 2, Val(E))
            for l in 1:min(8, j - 1 - c0); U[c0+l, j] = X(WideFloats.lane(z, l)); end
            c0 + 8 > j || continue
            y = _balance(_to_fixed(WideFloats.resize((τ8 * WideFloats.WideVec{E}(z)).c, hD), vifelse(_WI((1, 2, 3, 4, 5, 6, 7, 8)) + c0 > j, ev - 2, _WI(1 << 20)), hD))
            for l in max(1, j + 1 - c0):min(8, n - c0), d in 1:D; wd[d, c0+l] = y[d][l]; end
        end
        nothing
    end
    trow!(p) = for j in p+1:n                                         # row p of T from its diagonal and U = VᵀV
        x = zero(X); for q in p:j-1; x += Tx[p, q] * U[q, j]; end
        Tx[p, j] = -Tx[j, j] * x
    end
    function serial!(k)
        if k == 0
            reflector!(1)
        elseif isodd(k)                                               # rows above j of column j are V's zeros from now on: they are kept in R
            row!((k + 1) >> 1)
        else
            j = (k >> 1) + 1
            j <= n || return nothing
            GC.@preserve dg for g in 1:cld(j - 1, 8)              # rows 1:j-1 of column j are final
                x = _from_fixed(_load_digits(dig(j, g), hD), _WI(ec[j]), hD); for l in 1:min(8, j - 1 - 8(g - 1)); R[8(g-1)+l, j] = WideFloat{D}(WideFloats.lane(x, l)); end
            end
            reflector!(j)
        end
        nothing
    end
    _team_phases(chunk!, serial!, 2n, nt); _wide_parallel((_, r) -> foreach(trow!, r), 1:n, 1)
    # V, R and T
    GC.@preserve A dg _wide_parallel(1:ng, 16) do _, gs
        for g in gs, c in 1:n
            8g <= c && continue
            v = _from_fixed(_load_digits(dig(c, g), hD), _WI(2), hD); i0 = 8(g - 1)
            for l in 1:min(8, m - i0); i0 + l > c && _wide_set!(A, i0 + l, c, WideFloat{D}(WideFloats.lane(v, l))); end
        end
    end
    less(x) = WideFloat{D}(WideFloats.resize(x.c, hD))
    GC.@preserve A for c in 1:n
        for p in 1:c-1; _wide_set!(A, p, c, R[p, c]); end
        _wide_set!(A, c, c, less(β[c]))
    end
    for c in 1:n, p in 1:c; _setel!(Tm, p, c, _wide_value(T, less(Tx[p, c]), A)); end
    nothing
end
@inline _columns(x::NTuple{D,_WF}) where {D} = (_WI(0), map(_digit_int, x)...)
_wide_value(::Type{BigFloat}, x, A) = BigFloat(x; precision=_prec(A))
_wide_value(::Type{T}, x, A) where {T<:MultiFloat} = (B = Matrix{T}(undef, 1, 1); _wide_set!(B, 1, 1, x); B[1, 1])
_wide_value(::Type{T}, x, A) where {T<:WideFloat} = T(x)

_wide_qr(A) = _WIDE_QR[] && eltype(A) <: _WideElem && size(A, 1) >= max(_WIDE_QR_MIN[], size(A, 2)) && _wide_size(_nbits(A)) !== nothing && _allfinite(A)
