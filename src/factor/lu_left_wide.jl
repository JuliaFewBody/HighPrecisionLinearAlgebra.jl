# Left-looking LU with partial pivoting (Crout order) with dgemm residue products and the digits of WideFloats.jl, eight numbers at
# a time (src/wide/fixed.jl). The residues of L and U are kept, and every element of the factors is reconstructed once.
#
# Column c of U has the fixed scale 2^{eU[c]}, 2^6 times the largest element of column c of A, and L has the scale 2^2: the errors
# are normwise per column, as on the SME path (lu_left_sme.jl). Sums have h more bits on top, so that they cannot overflow before a
# growth beyond 2^6 is noticed. A is only written at the end: if an element grows too much or a pivot is zero, nothing is
# changed and the caller takes the recursive method.

const _WIDE_LU_MIN = Ref(96)
_wide_lu(A, k::Int) = _WIDE_LU[] && eltype(A) <: _WideElem && k >= _WIDE_LU_MIN[] && _wide_size(_nbits(A)) !== nothing
const _WIDE_LU_SW = 16               # columns factored at a time, a multiple of 8

# The residues of the factors and of the sums, for products with dgemm; with IFMA `_LuIfma` (lu_left_wide_ifma.jl).
struct _LuDgemm{D}
    FL::Array{Float64,3}             # FL[k, i, m], FU[k, j, m]: residues of L[i, k], U[k, j]
    FU::Array{Float64,3}
    G::Array{Float64,3}              # residues of the sums for a panel, and for a sub-panel's rows of U inside the panel
    Gu::Array{Float64,3}
    wL::_WideCrt{D}                  # residues of L; reconstruction
    wU::_WideCrt{D}                  # residues of U
end

struct _LuWide{D,B}
    m::Int; n::Int; h::Int           # A is m × n, m ≥ n; h: bits above the factors in the sums
    eU::Vector{Int}                  # scales of the columns of U, 0 after the last one
    prow::Vector{Int}                # position -> row of A
    bk::B                            # residues
    L::_WidePanel{D}                 # rows in groups of eight; row i of column c is row Lrow[i, sub-panel] of A
    Lrow::Matrix{Int}
    U::_WidePanel{D}                 # columns in groups of eight: U.d[lane, digit, group of columns, row]
    T::Vector{Int64}                 # sub-panel: sums [8, D + 1, c, g] and digits of L [8, D, c, g]
    X::Vector{Float64}
    Ld::Array{Float64,3}             # digits of L[r, p] of the triangle (Ld[:, p, r]) and of U[p, c] (Ud[:, p, c])
    Ud::Array{Float64,3}
    R::Matrix{Float64}               # digits of 2^{eU + h} / pivot · 2^{-52q}
    q::Vector{Int}
    bufs::Vector{Vector{Float64}}
end

_zero_panel(::Val{D}, g::Int, n::Int) where {D} = _WidePanel{D}(_calloc_array(UInt64, 8, D, g, n), _calloc_array(Int64, 8, g, n), _calloc_array(Int64, 8, g, n))
_free_panel!(P::_WidePanel) = (_free_array!(P.d); _free_array!(P.e); _free_array!(P.s); nothing)

"The state for A with the residues bk(h) of nm primes, where the sums have h more bits on top."
function _LuWide(bk::F, A, ::Val{D}, nm::Int, h::Int) where {D,F}
    m, n = size(A); Mp = 8cld(m, 8); Np = 8cld(n, 8); sw = _WIDE_LU_SW; eU = zeros(Int, Np)
    GC.@preserve A _row_scales!(eU, (j, i) -> _el(A, i, j), 1:n, m, 0)
    for j in 1:n; eU[j] = eU[j] == typemin(Int) ? 0 : eU[j] + 7; end
    b = bk(h)
    _LuWide{D,typeof(b)}(m, n, h, eU, collect(1:m), b, _zero_panel(Val(D), Mp >> 3, n), zeros(Int, m, cld(n, sw)), _zero_panel(Val(D), Np >> 3, n),
               zeros(Int64, 8 * (D + 1) * sw * (Mp >> 3)), zeros(8 * D * sw * (Mp >> 3)), zeros(D, sw, sw), zeros(D, sw, sw), zeros(D + 1, sw), zeros(Int, sw),
               [zeros(8 * (nm * sw + D * sw + nm + D + 4)) for _ in 1:Threads.nthreads()])
end
function _LuDgemm(::Val{D}, cp, m::Int, n::Int, nb::Int, h::Int) where {D}
    Mp = 8cld(m, 8); Np = 8cld(n, 8); nm = length(cp.p)
    _LuDgemm{D}(_calloc_array(Float64, n, Mp, nm), _calloc_array(Float64, n, Np, nm), _calloc_array(Float64, max(Mp, Np), nb, nm), _calloc_array(Float64, nb, _WIDE_LU_SW, nm),
                _wide_crt(Val(D), cp, 0, h), _wide_crt(Val(D), cp, h, h))
end
_lu_primes(b::_LuDgemm) = length(b.wL.p)
_free!(b::_LuDgemm) = foreach(_free_array!, (b.FL, b.FU, b.G, b.Gu))
_free!(w::_LuWide) = (_free!(w.bk); _free_panel!(w.L); _free_panel!(w.U); nothing)

"""
Residues of the sums over ks of L[rows, ks]·U[ks, cols] (`lower`), or of U[ks, rows]ᵀ·L[cols, ks]ᵀ, to the rows from g0 + 1 and the columns
from c0 + 1 on of G, or of the smaller Gu (`inner`); `add`: to what is there.
"""
function _lu_wide_products!(b::_LuDgemm, lower::Bool, inner::Bool, rows, cols, ks, add::Bool, g0::Int, c0::Int)
    (isempty(ks) || isempty(rows) || isempty(cols)) && return nothing
    Fa, Fb = lower ? (b.FL, b.FU) : (b.FU, b.FL); G = inner ? b.Gu : b.G
    nm = size(G, 3); nr = length(rows)
    @sync for m in 1:nm, rb in Iterators.partition(1:nr, 8cld(nr, 8 * _gemm_split(nm, Threads.nthreads(), nr)))
        Threads.@spawn _residue_gemm!(view(G, g0 .+ rb, c0 .+ (1:length(cols)), m), view(Fa, ks, first(rows) - 1 .+ rb, m), view(Fb, ks, cols, m), add ? 1.0 : 0.0)
    end
    nothing
end
"The columns t minus the sums in the eight rows after i0 of column j of G or Gu."
@inline function _lu_sub_sums(t, b::_LuDgemm, inner::Bool, i0::Int, j::Int, pz)
    G = inner ? b.Gu : b.G; ld = size(G, 1)
    GC.@preserve G _sub_reconstructed(t, pointer(G, i0 + 1 + ld * (j - 1)), 8 * ld * size(G, 2), b.wL, pz)
end
"Residues of the digits x: group g of the rows of L (`lower`) or of the columns of U, number c of the sub-panel from s1 on; `_lu_put!` after the last one."
@inline _lu_keep!(b::_LuDgemm, lower::Bool, pb, x, g::Int, s1::Int, c::Int) = _fixed_residues!(pb + 64length(b.wL.p) * (c - 1), x, lower ? b.wL : b.wU)
@inline _lu_put!(b::_LuDgemm, lower::Bool, pb, sw::Int, g::Int, s1::Int) = (nm = length(b.wL.p); F = lower ? b.FL : b.FU; GC.@preserve F _wide_put_residues!(F, pb, 64nm, sw, nm, s1, 8(g - 1)))
"The swaps of the sub-panel s1:s2 in the residues of L and in the columns of G that the panel j1:j2 still needs."
function _lu_swap!(b::_LuDgemm, ipiv, s1::Int, s2::Int, j1::Int, j2::Int)
    FL = b.FL; G = b.G
    _wide_parallel(1:length(b.wL.p), 1) do _, ms
        @inbounds for m in ms, j in s1:s2
            p = ipiv[j]; p == j && continue
            @simd ivdep for k in 1:s1-1; FL[k, j, m], FL[k, p, m] = FL[k, p, m], FL[k, j, m]; end
            j1 > 1 && for c in s2-j1+2:j2-j1+1; G[j, c, m], G[p, c, m] = G[p, c, m], G[j, c, m]; end
        end
    end
end

@inline _tptr(w::_LuWide{D}, c, g) where {D} = pointer(w.T) + 64 * (D + 1) * (c - 1 + _WIDE_LU_SW * (g - 1))
@inline _xptr(w::_LuWide{D}, c, g) where {D} = pointer(w.X) + 64 * D * (c - 1 + _WIDE_LU_SW * (g - 1))
@inline _store_columns!(p, x::NTuple{L}) where {L} = (ntuple(k -> (@inline; vstore(x[k], p + 64(k - 1)); nothing), Val(L)); nothing)
"Σ x_k 2^{52(k - H)}: the numbers in units of the last place of the top digit, rounded."
@inline function _fixed_float(x::NTuple{H,_WF}) where {H}
    foldl((s, d) -> (@inline; muladd(s, 2.0^-52, d)), x)
end
@inline _lu_limit(w::_LuWide) = 2.0^(52 - 3 - w.h)              # |u| ≥ 2^{eU - 1}

"The sums of the sub-panel s1:s2 (rows from s1 on) from A and the residues G."
function _lu_wide_load!(w::_LuWide{D}, A, s1::Int, s2::Int, j1::Int) where {D}
    Mg = cld(w.m, 8); E = eltype(A); T = w.T; prow = w.prow
    GC.@preserve A T _wide_parallel((s1-1)>>3+1:Mg, 2) do slot, gs
        buf = w.bufs[slot]
        GC.@preserve buf w for g in gs, c in s1:s2
            i0 = 8(g - 1); n = min(8, w.m - i0); pz = pointer(buf)
            t = _fixed_eight(l -> (@inline; @inbounds _el(A, prow[i0+l], c)), E, n, _WI(w.eU[c] + 2 + w.h), Val(D), Ptr{Int64}(pz))
            s1 > 1 && (t = _lu_sub_sums(t, w.bk, false, i0, c - j1 + 1, pz))
            _store_columns!(_tptr(w, c - s1 + 1, g), t)
        end
    end
    nothing
end

"""
Rows of the groups gs in step c: finish column c - 1 of L, subtract its predecessors from column c, and find the largest element
of column c among the positions pmin:m. Returns (position, size).
"""
function _lu_wide_step!(w::_LuWide{D}, gs, c::Int, sw::Int, pmin::Int) where {D}
    best = 0; big = -1.0; zero_ = ntuple(_ -> _WI(0), Val(D + 1)); GC.@preserve w for g in gs
        if c > 1
            y = _balance(_addmul(zero_, _balance(_load_columns(Ptr{Int64}(_tptr(w, c - 1, g)), Val(D))), pointer(w.R) + 8(D + 1) * (c - 2), Val(D + 1), Val(1)))
            q = w.q[c-1]
            _store_columns!(_xptr(w, c - 1, g), q > 0 ? ntuple(k -> k > q ? y[k-q] : _WF(0.0), Val(D)) : y)
        end
        c > sw && continue
        t = _load_columns(Ptr{Int64}(_tptr(w, c, g)), Val(D))
        for p in 1:c-1; t = _addmul(t, _load_digits(_xptr(w, p, g), Val(D)), pointer(w.Ud) + 8D * (p - 1 + _WIDE_LU_SW * (c - 1)), Val(D), Val(-1)); end
        _store_columns!(_tptr(w, c, g), t)
        a = abs(_fixed_float(_balance(t))); i0 = 8(g - 1)
        if maximum(a) > big
            for l in 1:8
                i = i0 + l
                pmin <= i <= w.m && a[l] > big && (big = a[l]; best = i)
            end
        end
    end
    best, big
end

@inline function _swap_lanes!(p::Ptr, i::Int, j::Int, len::Int, stride::Int)       # [8, len, w, g]: rows i and j
    a = p + 8 * ((i - 1) & 7) + stride * ((i - 1) >> 3); b = p + 8 * ((j - 1) & 7) + stride * ((j - 1) >> 3)
    for k in 0:len-1
        x = unsafe_load(a + 64k); unsafe_store!(a + 64k, unsafe_load(b + 64k)); unsafe_store!(b + 64k, x)
    end
end
"After step c: the pivot in position j = s1 + c - 1, the swap, and row c of U in the sub-panel. False if the pivot is zero or too large."
function _lu_wide_pivot!(w::_LuWide{D}, ipiv, s1::Int, c::Int, sw::Int, p::Int, big::Float64) where {D}
    0 < big < _lu_limit(w) || return false                          # also NaN
    j = s1 + c - 1; ipiv[j] = p; S = _WIDE_LU_SW; g = (j - 1) >> 3 + 1; l = (j - 1) & 7 + 1
    GC.@preserve w begin
        if p != j
            w.prow[j], w.prow[p] = w.prow[p], w.prow[j]
            _swap_lanes!(pointer(w.T), j, p, (D + 1) * S, 64 * (D + 1) * S); _swap_lanes!(pointer(w.X), j, p, D * S, 64D * S)
        end
        for cc in c:sw
            t = _load_columns(Ptr{Int64}(_tptr(w, cc, g)), Val(D))
            cc > c && for q in 1:c-1; t = _addmul(t, _load_digits(_xptr(w, q, g), Val(D)), pointer(w.Ud) + 8D * (q - 1 + S * (cc - 1)), Val(D), Val(-1)); end
            b = _balance(t); e = w.eU[s1+cc-1]
            abs(_fixed_float(b)[l]) < _lu_limit(w) || return false
            u = WideFloat{D}(WideFloats.lane(_from_fixed(b, _WI(e + 2 + w.h), Val(D)), l)); w.U[s1+cc-1, j] = u
            w.Ud[:, c, cc] .= Base.tail(_fixed_digits(u, e + w.h, Val(D)))
            if cc == c
                v = inv(u); q = max(0, fld(exponent(v) + e + w.h + 2, 52)); w.q[c] = q
                w.R[:, c] .= _fixed_digits(v, 52 + 52q - e - w.h, Val(D))
            end
        end
    end
    true
end

"Factor the sub-panel s1:s2 (rows from s1 on) with partial pivoting."
function _lu_wide_factor!(w::_LuWide{D}, ipiv, s1::Int, s2::Int) where {D}
    sw = s2 - s1 + 1; gr = (s1-1)>>3+1:cld(w.m, 8)
    parts = collect(Iterators.partition(gr, cld(length(gr), clamp(length(gr) ÷ 4, 1, Threads.nthreads())))); nt = length(parts)      # (assigned once: the closures use it)
    res = fill((0, -1.0), nt); ok = Ref(true)
    function step!(c)                                                # the last task to arrive
        c > sw && return nothing
        p, big = res[1]
        for t in 2:nt; res[t][2] > big && ((p, big) = res[t]); end
        ok[] = p > 0 && _lu_wide_pivot!(w, ipiv, s1, c, sw, p, big)
        nothing
    end
    function work(t, bar)
        for c in 1:sw+1
            res[t] = _lu_wide_step!(w, parts[t], c, sw, s1 + c - 1)
            bar === nothing ? step!(c) : _lu_bwait(() -> step!(c), bar)
            ok[] || return nothing
        end
    end
    if nt == 1
        work(1, nothing)
    else
        bar = _Barrier(nt)
        @sync for t in 1:nt; Threads.@spawn work(t, bar); end
    end
    ok[]
end
"Digits of the unit triangle s1:s2 of L, for the rows of U."
function _lu_wide_triangle!(w::_LuWide{D}, s1::Int, s2::Int) where {D}
    for r in 2:s2-s1+1, p in 1:r-1; w.Ld[:, p, r] .= Base.tail(_fixed_digits(w.L[s1+r-1, s1+p-1], 2, Val(D))); end
end

"Swaps of the sub-panel in the residues of L and of G; numbers and residues of the new columns of L."
function _lu_wide_store!(w::_LuWide{D}, ipiv, s1::Int, s2::Int, j1::Int, j2::Int) where {D}
    sw = s2 - s1 + 1; bk = w.bk
    any(j -> ipiv[j] != j, s1:s2) && _lu_swap!(bk, ipiv, s1, s2, j1, j2)
    b = (s1 - 1) ÷ _WIDE_LU_SW + 1; for i in s1:w.m; w.Lrow[i, b] = w.prow[i]; end
    GC.@preserve w _wide_parallel((s1-1)>>3+1:cld(w.m, 8), 4) do slot, gs
        buf = w.bufs[slot]
        GC.@preserve buf for g in gs
            for c in 1:sw
                x = _load_digits(_xptr(w, c, g), Val(D))
                _wstore!(w.L, _from_fixed(x, _WI(2), Val(D)), g, s1 + c - 1)
                8g > s2 && _lu_keep!(bk, true, pointer(buf), x, g, s1, c)
            end
            8g > s2 && _lu_put!(bk, true, pointer(buf), sw, g, s1)
        end
    end
    nothing
end

"""
Rows s1:s2 of U in the columns cols (from a multiple of 8, plus 1, on): row c - g0, column r0 + r of G (or Gu) holds the residues of the sums. False if an
element is too large.
"""
function _lu_wide_urows!(w::_LuWide{D}, A, inner::Bool, s1::Int, s2::Int, cols, g0::Int, r0::Int) where {D}
    sw = s2 - s1 + 1; bk = w.bk; E = eltype(A); prow = w.prow
    bad = Threads.Atomic{Bool}(false); lim = _lu_limit(w); cn = last(cols)
    GC.@preserve A w _wide_parallel((first(cols)-1)>>3+1:cld(cn, 8), 2) do slot, gs
        buf = w.bufs[slot]; pb = pointer(buf); px = pb + 64 * _lu_primes(bk) * sw; pz = px + 64D * sw
        GC.@preserve buf for g in gs
            c0 = 8(g - 1); n = min(8, cn - c0); e = vload(_WI, pointer(w.eU, c0 + 1)) + w.h
            for r in 1:sw
                i = prow[s1+r-1]
                t = _fixed_eight(l -> (@inline; @inbounds _el(A, i, c0 + l)), E, n, e + 2, Val(D), Ptr{Int64}(pz))
                s1 > 1 && (t = _lu_sub_sums(t, bk, inner, c0 - g0, r0 + r, pz))
                for p in 1:r-1; t = _addmul(t, _load_digits(px + 64D * (p - 1), Val(D)), pointer(w.Ld) + 8D * (p - 1 + _WIDE_LU_SW * (r - 1)), Val(D), Val(-1)); end
                b = _balance(t); maximum(abs(_fixed_float(b))) < lim || (bad[] = true)
                v = _from_fixed(b, e + 2, Val(D)); _wstore!(w.U, v, g, s1 + r - 1)
                x = _balance(_to_fixed(v, e, Val(D))); _store_columns!(px + 64D * (r - 1), x)
                _lu_keep!(bk, false, pb, x, g, s1, r)
            end
            _lu_put!(bk, false, pb, sw, g, s1)
        end
    end
    !bad[]
end

"The factors into A, rows in the final order."
function _lu_wide_out!(A, w::_LuWide{D}) where {D}
    pos = invperm(w.prow); S = _WIDE_LU_SW
    GC.@preserve A w _wide_parallel(1:w.n, 4) do _, cs
        for c in cs
            b = (c - 1) ÷ S + 1
            for i in S*(b-1)+1:w.m; f = pos[w.Lrow[i, b]]; f > c && _wide_set!(A, f, c, @inbounds w.L[i, c]); end
        end
    end
    GC.@preserve A w _wide_parallel(1:w.n, 4) do _, cs
        for c in cs, i in 1:c; _wide_set!(A, i, c, @inbounds w.U[c, i]); end
    end
    nothing
end

"""
LU of A (m × n, m ≥ n) with partial pivoting: true, with the factors in A and the pivots in ipiv, or false with A unchanged (zero pivot, or an element
that grew beyond 2^6 times its column).
"""
_lu_left_wide!(A, ipiv; nb::Int=_WIDE_LU_NB[], times=nothing) = _lu_left_wide!(A, ipiv, Val(_WIDE_SIZES[_wide_size(_nbits(A))]), nb, times)
function _lu_left_wide!(A, ipiv, w::_LuWide{D}, nb::Int, times) where {D}
    sw = _WIDE_LU_SW; m, n = w.m, w.n; bk = w.bk
    try
        _with_blas_threads(1) do
            for j1 in 1:nb:n
                j2 = min(j1 + nb - 1, n)
                _timed(() -> _lu_wide_products!(bk, true, false, j1:8cld(m, 8), j1:j2, 1:j1-1, false, j1 - 1, 0), times, :products)
                for s1 in j1:sw:j2
                    s2 = min(s1 + sw - 1, j2)
                    _timed(() -> _lu_wide_products!(bk, true, false, s1:8cld(m, 8), s1:s2, j1:s1-1, j1 > 1, s1 - 1, s1 - j1), times, :products_panel)
                    _timed(() -> _lu_wide_load!(w, A, s1, s2, j1), times, :reconstruction)
                    _timed(() -> _lu_wide_factor!(w, ipiv, s1, s2), times, :panel) || return false
                    _timed(() -> _lu_wide_store!(w, ipiv, s1, s2, j1, j2), times, :residues)
                    s2 == n && break
                    _lu_wide_triangle!(w, s1, s2)
                    if s2 < j2                                       # these rows of U inside the panel
                        _timed(() -> _lu_wide_products!(bk, false, true, s2+1:8cld(j2, 8), s1:s2, 1:s1-1, false, 0, 0), times, :products_panel)
                        _timed(() -> _lu_wide_urows!(w, A, true, s1, s2, s2+1:j2, s2, 0), times, :rows) || return false
                    end
                end
                if j2 < n
                    cols = j2+1:8cld(n, 8)
                    _timed(() -> _lu_wide_products!(bk, false, false, cols, j1:j2, 1:j1-1, false, 0, 0), times, :products)
                    for s1 in j1:sw:j2
                        s2 = min(s1 + sw - 1, j2)
                        _timed(() -> _lu_wide_products!(bk, false, false, cols, s1:s2, j1:s1-1, j1 > 1, 0, s1 - j1), times, :products_panel)
                        _lu_wide_triangle!(w, s1, s2)
                        _timed(() -> _lu_wide_urows!(w, A, false, s1, s2, j2+1:n, j2, s1 - j1), times, :rows) || return false
                    end
                end
            end
            _timed(() -> _lu_wide_out!(A, w), times, :copy)
            true
        end
    finally
        _free!(w)
    end
end

# The pivots, with the factors of a WideFloat matrix in A (`_nt_lu!`, which has checked that A is finite); nothing: not taken here, A unchanged
function _wide_lu_direct!(A::AbstractMatrix{<:WideFloat})
    m, n = size(A); ipiv = collect(1:n)
    m >= n && !has_sme() && _wide_lu(A, n) && _lu_rows_close(A) && _lu_left_wide!(A, ipiv) ? ipiv : nothing
end
