# `llt_solve!` and `lt_solve!` for WideFloat matrices in memory: sums of up to `_SWEEP_TERMS` products as integers, eight rows at a time, by
# one team of tasks that meet at a barrier once per block of columns. The results do not depend on the number of threads.

const _SWEEP_TERMS = 32          # products in one sum
const _SWEEP_MIN = 32            # smallest matrix

"""
t[k], the digits of Σ x[i] y[i] (i = 1:n), lowest first, not carried, with the exponents `top` of the eight sums: the largest exponent of a
product, or with `one` the largest of all eight. false instead of true if a number is not finite or far too large.
"""
@inline function _sum_digits(x::Vector{_WCore8{D}}, y::F, n::Int, ::Val{L}, one::Bool) where {D,F,L}
    top = _WI(typemin(Int64) >> 1)
    @inbounds for i in 1:n; top = max(top, x[i].e + y(i).e); end
    one && (top = _WI(maximum(top)))
    t = ntuple(_ -> _WI(0), Val(L))
    maximum(top) < 1 << 38 || return t, top, false
    @inbounds for i in 1:n
        a = x[i]; b = y(i); s = a.s ⊻ b.s
        d = WideFloats.shiftdown(_product_digits(a.d, b.d), top - (a.e + b.e))
        t = _add_signed(t, d, s)
    end
    t, top, true
end
"The digits of a product. `muldigits` adds half a unit for rounding to the lowest one, also to a product that is zero: taken away here."
@inline function _product_digits(a::NTuple{D}, b::NTuple{D}) where {D}
    d = WideFloats.muldigits(a, b); z = (a[D] == zero(a[D])) | (b[D] == zero(b[D]))
    ntuple(k -> (@inline; k == 1 ? vifelse(z, zero(d[1]), d[1]) : d[k]), Val(D + 2))
end
@inline _add_signed(t::NTuple{L}, d, s) where {L} = ntuple(k -> (@inline; t[k] + ((reinterpret(_WI, d[k]) ⊻ s) - s)), Val(L))
"The eight sums as floating numbers."
@inline function _sum_core(t::NTuple{L,_WI}, top::_WI, ::Val{D}) where {L,D}
    d, c = WideFloats.carry(t, _WU); neg = c < _WI(0); u = (d..., reinterpret(_WU, c))
    u = WideFloats.pick(neg, WideFloats.carry(WideFloats.negated(u), _WU)[1], u)
    z, e, s = WideFloats.normalize_digits(u, top + 1, vifelse(neg, _WI(-1), _WI(0)))
    _WCore8{D}(WideFloats.topdigits(z, Val(D)), e, s)
end
"x - Σ_k y_k z_k for eight rows; the terms are in a[k] and z(k)."
@inline function _sub_products(x::_WCore8{D}, a::Vector{_WCore8{D}}, z::F, n::Int) where {D,F}
    t, top, ok = _sum_digits(a, z, n, Val(D + 2), false)
    ok && return WideFloats.add(x, WideFloats.negcore(_sum_core(t, top, Val(D))))
    v = WideFloats.WideVec{D}(x)
    for k in 1:n; v -= WideFloats.WideVec{D}(@inbounds a[k]) * WideFloats.WideVec{D}(z(k)); end
    v.c
end
"The sum over all eight rows and the n terms."
@inline function _dot_products(a::Vector{_WCore8{D}}, z::F, n::Int) where {D,F}
    t, top, ok = _sum_digits(a, z, n, Val(D + 2), true)
    if ok
        d, c = WideFloats.carry(t, _WU)
        s = ntuple(k -> (@inline; k > D + 2 ? sum(c) : sum(reinterpret(_WI, d[min(k, D + 2)]))), Val(D + 3))
        return WideFloats.fromfixed(WideFloat{D}, WideFloats.carryfixed(s), top[1] + 1)
    end
    v = WideFloats.WideVec(zero(WideFloat{D}))
    for k in 1:n; v += WideFloats.WideVec{D}(@inbounds a[k]) * WideFloats.WideVec{D}(z(k)); end
    sum(v)
end

_wide_sweeps!(b, L, nb::Int, forward::Bool) = false
"""
Both sweeps of `llt_solve!` (`forward`), or the backward one of `lt_solve!`. b is held in groups of eight rows. While the tasks use the
numbers of one block, one of them already solves the diagonal block of the next. false: not taken here (small or on disk, or nb is not a
multiple of 8 up to `_SWEEP_TERMS`).
"""
function _wide_sweeps!(b::AbstractVector{WideFloat{D}}, L::_WideLower{D}, nb::Int, forward::Bool) where {D}
    M = length(b)
    M >= _SWEEP_MIN && nb % 8 == 0 && nb <= _SWEEP_TERMS && !(L isa WidePacked && spilled(L)) || return false
    G = cld(M, 8); w = nb >> 3; B = cld(G, w); nt = clamp(M * M ÷ 2_MIN_WORK, 1, min(Threads.nthreads(), cld(G, 8)))
    zero_ = zero(WideFloat{D}).c; rows(g) = min(8, M - 8(g - 1)); eight(g, j) = _wide_eight(Val(D), L, 8(g - 1), rows(g), j)
    X = [WideFloats.join_lanes(ntuple(l -> 8(g - 1) + l <= M ? b[8(g-1)+l].c : zero_, Val(8))) for g in 1:G]
    dinv = Vector{WideFloat{D}}(undef, M); bufs = [Vector{_WCore8{D}}(undef, _SWEEP_TERMS + 8) for _ in 1:nt]
    s = [zeros(WideFloat{D}, cld(G, 8 * _SWEEP_TERMS), nb) for _ in 1:2]                               # sums over the rows below, by column
    xs = Vector{WideFloat{D}}(undef, 8); bk = [Vector{_WCore8{D}}(undef, nb) for _ in 1:2]             # numbers of two blocks
    get8!(g) = for l in 1:8; @inbounds xs[l] = WideFloat{D}(WideFloats.lane(X[g], l)); end
    put8!(g) = (@inbounds X[g] = WideFloats.join_lanes(ntuple(l -> (@inbounds xs[l].c), Val(8))))
    last_(q) = min(w * q, G)                                         # block q: groups w(q - 1) + 1 : last_(q)
    function update!(g, q, a)                                        # rows of group g -= L (numbers of block q)
        k0 = nb * (q - 1); z = bk[q&1+1]
        @inbounds for k in 1:nb; a[k] = eight(g, k0 + k); end
        @inbounds X[g] = _sub_products(X[g], a, k -> (@inline; @inbounds z[k]), nb)
    end
    function lower!(q, a)                                            # L y = b in the diagonal block q
        z = bk[q&1+1]; g1 = w * (q - 1) + 1
        @inbounds for g in g1:last_(q)
            q > 1 && update!(g, q - 1, a)
        end
        @inbounds for g in g1:last_(q)
            o = 8(g - 1); n = rows(g); get8!(g)
            for l in 1:n
                x = xs[l] *= dinv[o+l]; z[8(g-g1)+l] = WideFloats.WideVec(x).c
                for i in l+1:n; xs[i] -= L[o+i, o+l] * x; end
            end
            put8!(g)
            for h in g+1:last_(q)
                for l in 1:8; a[l] = eight(h, o + l); end
                X[h] = _sub_products(X[h], a, l -> (@inline; @inbounds z[8(g-g1)+l]), 8)
            end
        end
    end
    halves(q) = max(1, cld(G - last_(q + 1), 8 * _SWEEP_TERMS))      # parts of the rows below block q + 1
    function sums!(q, u, a)                                          # part of a column of block q: rows below block q + 1
        c, h = fldmod1(u, halves(q)); j = nb * (q - 1) + c; g0 = last_(q + 1) + 8 * _SWEEP_TERMS * (h - 1); v = zero(WideFloat{D})
        for r in g0:_SWEEP_TERMS:min(G, g0 + 8 * _SWEEP_TERMS)-1
            n = min(_SWEEP_TERMS, G - r)
            @inbounds for i in 1:n; a[i] = eight(r + i, j); end
            v += _dot_products(a, i -> (@inline; @inbounds X[r+i]), n)
        end
        @inbounds s[q&1+1][h, c] = v
        nothing
    end
    function upper!(q, a)                                            # Lᵀ x = y in the diagonal block q, with the rows of block q + 1
        g1 = w * (q - 1) + 1; g2 = last_(q + 1)
        @inbounds for g in last_(q):-1:g1
            o = 8(g - 1); n = rows(g); get8!(g)
            for l in n:-1:1
                q < B - 1 && for h in 1:halves(q); xs[l] -= s[q&1+1][h, 8(g-g1)+l]; end
                if g < g2
                    for h in g+1:g2; a[h-g] = eight(h, o + l); end
                    xs[l] -= _dot_products(a, i -> (@inline; @inbounds X[g+i]), g2 - g)
                end
                for i in l+1:n; xs[l] -= L[o+i, o+l] * xs[i]; end
                xs[l] *= dinv[o+l]
            end
            put8!(g)
        end
    end
    bar = _Barrier(nt); next = Threads.Atomic{Int}(1); lead = Threads.Atomic{Int}(1); reset!() = (next[] = 1; lead[] = 1)
    leads() = Threads.atomic_xchg!(lead, 0) == 1                     # the first task to come takes the diagonal block
    function each(f, r, chunk)                                       # f(i) for i of r, `chunk` at a time
        while (c = Threads.atomic_add!(next, 1) - 1; (i0 = first(r) + chunk * c) <= last(r))
            for i in i0:min(i0 + chunk - 1, last(r)); f(i); end
            GC.safepoint()
        end
    end
    function work(t)
        a = bufs[t]
        each(g -> (for l in 1:rows(g); @inbounds dinv[8(g-1)+l] = inv(L[8(g-1)+l, 8(g-1)+l]); end), 1:G, 4)
        _lu_bwait(reset!, bar)
        if forward
            leads() && lower!(1, a)
            _lu_bwait(reset!, bar)
            for q in 1:B-1
                leads() && lower!(q + 1, a)
                each(g -> update!(g, q, a), last_(q + 1)+1:G, 4)
                _lu_bwait(reset!, bar)
            end
        end
        for q in B:-1:1
            leads() && upper!(q, a)
            q > 1 && q < B && each(u -> sums!(q - 1, u, a), 1:nb*halves(q - 1), 2)
            _lu_bwait(reset!, bar)
        end
    end
    nt == 1 ? work(1) : (@sync for t in 1:nt; Threads.@spawn work(t); end)
    for g in 1:G, l in 1:rows(g); @inbounds b[8(g-1)+l] = WideFloat{D}(WideFloats.lane(X[g], l)); end
    true
end

# The diagonal blocks of `trsm_lower_ozaki!` for WideFloat matrices: eight right sides at a time, each number of the solution from one sum of
# products (`_sub_products`).

const _WIDE_LEAF = Ref(128)         # rows of a block

"The rows k1:k2 of L⁻¹Y with the block L[k1:k2, k1:k2]."
function _trsm_leaf_wide!(Y, L, k1::Int, k2::Int, ::Val{D}) where {D}
    n = k2 - k1 + 1; N = size(Y, 2); G = cld(N, 8)
    l8 = Matrix{_WCore8{D}}(undef, n, n)                            # l8[k, i]: L[i, k] in eight lanes; on the diagonal its inverse
    _leaf_lanes!(l8, L, k1, n, i -> @inbounds inv(L[i, i]))
    nt = clamp(n * n * N ÷ 2_MIN_WORK, 1, min(Threads.nthreads(), G)); next = Threads.Atomic{Int}(1); chunk = max(1, G ÷ 8nt)
    function work()
        x = Vector{_WCore8{D}}(undef, n)
        while (g0 = Threads.atomic_add!(next, chunk)) <= G
            for g in g0:min(g0 + chunk - 1, G)
                _leaf_solve!(Y, x, l8, k1, n, 8(g - 1), min(8, N - 8(g - 1)))
            end
            GC.safepoint()
        end
    end
    nt == 1 ? work() : (@sync for _ in 1:nt; Threads.@spawn work(); end)
    nothing
end
"l8[k, i]: L[k1 - 1 + i, k1 - 1 + k] in eight lanes, k < i <= n, and dinv(i) on the diagonal."
function _leaf_lanes!(l8, L, k1::Int, n::Int, dinv::F) where {F}
    @inbounds for i in 1:n
        for k in 1:i-1; l8[k, i] = WideFloats.WideVec(L[k1-1+i, k1-1+k]).c; end
        l8[i, i] = WideFloats.WideVec(dinv(k1 - 1 + i)).c
    end
end
"The rows k1:k1+n-1 of the columns j0+1:j0+m, m <= 8, by forward substitution."
function _leaf_solve!(Y, x::Vector{_WCore8{D}}, l8, k1::Int, n::Int, j0::Int, m::Int) where {D}
    zero_ = zero(WideFloat{D}).c
    @inbounds for i in 1:n
        y = WideFloats.join_lanes(ntuple(l -> l <= m ? (@inbounds Y[k1-1+i, j0+l]).c : zero_, Val(8)))
        i > 1 && (y = _sub_products(y, x, k -> (@inline; @inbounds l8[k, i]), i - 1))
        y = x[i] = (WideFloats.WideVec{D}(y) * WideFloats.WideVec{D}(l8[i, i])).c
        for l in 1:m; Y[k1-1+i, j0+l] = WideFloat{D}(WideFloats.lane(y, l)); end
    end
end

"Whether solves with unit lower and with upper triangles go through `_trsm_rec!`, as `trsm_lower_ozaki!`: from four columns on, for WideFloat."
_wide_tri(B) = eltype(B) <: WideFloat && size(B, 2) >= 4 && _WIDE_TRI[]
const _WIDE_TRI = Ref(true)
"A as a lower triangle: with rows and columns in reverse order (`flip`: A is an upper triangle), and with ones on the diagonal (`unit`)."
struct _Triangle{T,S<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::S
    n::Int
    flip::Bool
    unit::Bool
end
_Triangle(A::AbstractMatrix{T}, flip::Bool, unit::Bool) where {T} = _Triangle{T,typeof(A)}(A, size(A, 1), flip, unit)
Base.size(t::_Triangle) = (t.n, t.n)
Base.@propagate_inbounds Base.getindex(t::_Triangle{T}, i::Int, j::Int) where {T} = t.unit && i == j ? one(T) : t.flip ? t.A[t.n+1-i, t.n+1-j] : t.A[i, j]
