# Left-looking LU with partial pivoting whose products keep residues (Crout order), with SME int16 products
# (`lu_ozaki!(A; method=:left)`), modelled on the residue Cholesky of cholesky_left_sme.jl.
#
# The recursive `lu_ozaki!` (Toledo) makes the residues of its operands and reconstructs its outputs in every Ozaki
# product, and most of its products have a short inner length K (the rate of one product is about min(R_p/n, K/c),
# docs/design/factor_theory.md). Here the residues of L (by rows) and of U (by columns) are kept as Int16 in the packed
# layout of the SME kernel (`_ResStore`, the layout of `_LeftSme`), and each element of L and U is reconstructed once,
# from exact sums over all earlier columns:
#   - panel j1:j2 (nb columns), column part: G0 = Σ_{p<j1} L[i,p] U[p,c] for all rows i ≥ j1 and c ∈ j1:j2 (P0: A = L,
#     B = U, in Gc). Its part p < j1 − nb (all but the previous panel's columns) was made in the background of the
#     previous panel (below); of the part over the previous panel's nb columns, the first 16 columns wait and the others
#     run in the background of the first sub-panel;
#   - inside the panel, sub-panels s1:s2 of sw = 8 or 16 columns as in the Cholesky: G1 = Σ_{p ∈ j1:s1−1} L[i,p] U[p,c]
#     (in GP) in two parts (P′ over the columns before the previous sub-panel runs on the SME unit while the CPU threads
#     work on the previous sub-panel, P″ over its columns follows; with sw = 8 one P′ serves two sub-panels, `_lu_pr`,
#     and P″ of the second covers two), the candidate rows are reconstructed once from
#     G0 + G1, the sw columns are factored with partial pivoting in extended precision (the pivot search sees the fully
#     updated column; `_lu_subpanel!`), and the residues of their L entries are kept;
#   - the rows of U of a sub-panel for the later columns of the panel: A[r,c] − G0[r,c] (reconstructed once) minus the
#     sum over the panel's earlier rows in extended precision (sw rows × nb columns × at most nb terms; about M nb²/6
#     multiply-adds in all), then the unit lower solve; their residues are kept;
#   - after the panel, the rows of U for the columns c > j2 (the row part, `_lu_rowpart!`): G_B = Σ_{p<j1} U[p,c] L[r,p]
#     for the panel's rows r (A = U, B = L: the transposed shape, so the 16-column B panels are L's rows; in Gc), then
#     sub-blocks of sw rows with P′/P″ as above (in GP), each reconstructed once, solved with the unit lower sw×sw block
#     and its residues kept.
# The products add up to M³/3 multiply-adds per prime with long K; the conversions are O(M²): each element of L and U is
# reconstructed once and its residues made once.
#
# Background products. The SME unit runs one batch at a time; while the CPU threads work on a sub-panel or a sub-block
# the batch holds P′ and a share of the long products that are not needed yet (`_bg_take!`):
#   - during the column part of panel j1:j2, the part p < j1 of the next panel's P0 for its first `_LU_P0COL` B panels
#     (rows j1:m in this panel's order, in Gn; its rows get the panel's transpositions at its end, `_lu_swap_G!`), the
#     columns of P0 over the previous panel that did not wait (above), and G_B of the row part's first 32 rows (in Gb0,
#     started when the sub-panel that chooses the 32nd pivot is done);
#   - during the row part, G_B for the later rows by pairs of groups of 16 (two B panels per product: the long A
#     operand, the residues of U, is read half as often), and the rest of the next panel's P0 (rows j2+1:m, after the
#     swaps). Splitting the next P0 evens out the SME work of the two parts (at M = 2000 the column part had the more).
# Gc and Gn change roles after each panel. Without that (all long products waiting) Float64x2 at M = 2000 took 0.205 s.
# The B panels of these products are packed by all threads (`_lj_pack_vs!`; one thread took 0.015 s of 0.158 s).
#
# Rows within a panel. The swaps of partial pivoting would move rows of A, of the kept residues of L and of the Int64
# sums G0, G1 while P′ runs on the SME unit. So inside a panel nothing moves: the rows keep their order of the panel's
# start (physical rows), `prow[k]` is the physical row at logical position k (`pos` its inverse), and the transpositions
# ipiv[j1:j2] are applied at the panel's end to all columns of A and to the residues of L (rows j1:m, columns 1:j2). The
# products for the column part cover all rows of the panel; rows already chosen as pivots get sums that are not used. The
# residues of L of a pivot row r at position k are zero for columns p ≥ k (there it holds U), so products never see U
# through L.
#
# Scales. The residues are N = round(x·2^{B−e}) with one scale e per vector (row i of L, column c of U), fixed when the
# first residues of the vector are made, since the integers of all its columns are summed exactly (`_crt_params` with
# inner length k: B = bits + ⌈log2 k⌉ + 8 and |N| < 2^B). The maximum of a row of L or a column of U is not known then
# (the row of L is finished only when it becomes a pivot row, the column of U only at its own panel):
#   - L: partial pivoting gives |L[i,p]| ≤ 1, so every row has the scale 1 (|L| < 2^1);
#   - U: U[:, c] = L⁻¹(PA)[:, c], so the column of U is bounded by ‖L⁻¹‖_∞ times the column of A. The scale is that of
#     max_i |A[i,c]| plus `_LU_UHEAD` = 8 bits. With 8 + ⌈log2 k⌉ spare bits in B the error of the exact sums stays about
#     u·max|A[:,c]| per element (u = 2^−bits), as for an Ozaki product with the scales of the data.
#   An entry of U above its column's scale (‖L⁻¹‖ above 2^8 for that column: not seen on random matrices, possible for
#   matrices with large growth) is detected when its residues would be made: from that row on, the column's sums over the
#   rows of U that follow are done in extended precision for the rest of the panel (its residues there are zero), and
#   after the row part of a panel the column gets a new scale (that of its largest entry of U + 8 bits) and its residues
#   are made again; a column of the next panel keeps its mark instead (the part of the next P0 made in the background
#   has its earlier rows with the old scale), and its column part adds the rows from the mark on in extended precision
#   (`_lu_bad_col!`). The result stays correct; only such columns are slower.
# With scale 1 for all rows of L the errors are normwise (about u·max|U[:,c]|, as above); rows of L whose entries are all
# much smaller than 1 (strongly graded rows) get a larger relative error than on the recursive path, whose products take
# their scales from the data.
#
# Memory: the residues of L and U (about (m k + n k)/2 × (number of primes) × 2 bytes; 17 primes for Float64x2, 31 for
# Float64x4) and three Int64 sums Gc, Gn, GP of max(m, n) × (nb + 16) × (number of primes) (and Gb0, 32 columns).

const _LU_UHEAD = 8             # bits of the column scales of U above the column maxima of A

const _LU_NB = 64               # panel width
const _LU_GB0 = 32              # rows of a panel whose G_B is made in the background of its column part
const _LU_P0COL = 2             # B panels (16 columns) of the next panel's P0 made in the column part; the rest in the row part
const _LU_DEFER = Ref(true)    # swaps of the L columns before the previous panel in one sweep at the end (false: at each panel)
const _LU_ONEG_COL = Ref(true)  # column part reconstructed from one G (P0 + G1 in GP; false: Gc + GP, for comparisons)
const _LU_SME_HALF = Ref(true)  # jobs whose last B panel has ≤ 8 used columns compute and store only its left half (P″ of
                                # sub-panels of 8: half the ZA loads and stores; false: the full panel, for comparisons)

"""
Sub-panel width (columns factored with partial pivoting at a time, a multiple of 8). 16 fills the 16-column B panels of
the products inside a panel (half as many SME blocks as with 8) but doubles the extended-precision work of the
sub-panels and of the unit lower solves (M²·sw/4 multiply-adds each): 16 for Float64x2 and Float64x3, 8 for more bits
(Float64x2 at M = 2000: 0.158 s with 16, 0.177 s with 8; Float64x4 0.42 s with 8, 0.45 s with 16; 2026-12-11, 8 threads).
"""
_lu_sw(A) = eltype(A) <: MultiFloat && _nbits(A) <= 160 ? 16 : 8
"""
Sub-panels served by one product P′: with sw = 8 one P′ covers two sub-panels, its B panel of 16 columns full instead
of half, so the SME unit makes half as many of these short products (Float64x4 at M = 2000: −0.3 %, BigFloat 512 bits
at 1000: −0.9 %).
"""
_lu_pr(sw) = sw < _SME_NR && _SME_NR % sw == 0 ? _SME_NR ÷ sw : 1

"""
First inner index of P″ of sub-panel b0 (0-based) of a panel from j1 (sub-panels of sw, r per P′): P′ of the unit
u = b0 ÷ r (sub-panels ur … ur + r − 1) starts with sub-panel ur − 1 and covers j1 up to the sub-panel before that; P″
covers the rest up to sub-panel b0 − 1. A unit's P′ starts with the sub-panel b0 where (b0 + 1) % r == 0.
"""
_lu_pkp(j1, sw, r, b0) = b0 < r ? j1 : j1 + (r * (b0 ÷ r) - 1) * sw

"""
Residues of the vectors of one factor (rows of L, or columns of U) for all primes, as Int16 in the packed layout of
`_LeftSme`: vectors are grouped in tiles of 32 and the tiles in blocks of `_SL_TILES`; block β holds, for each of its
tiles and each prime, the inner indices 1:4cap[β]. Has the fields that `_sl_res!`, `_sl_res_rows!` and `_sl_packB!`
read (Bp and rts are shared by the two stores of an `_LuLeft`).
"""
struct _ResStore
    cp::_CrtParams
    LB::Vector{Array{Int16,3}}
    cap::Vector{Int}
    Bp::Vector{Vector{Int16}}
    rts::Vector{_ResTmp}
end

"A store for nv vectors; capf(t) is the capacity in groups of 4 inner indices of a block whose last tile is t (1-based)."
function _ResStore(cp::_CrtParams, nv::Int, capf, Bp, rts; alloc=_calloc_array)
    T = cld(nv, _SME_MR); nm = length(cp.p)
    LB = Array{Int16,3}[]; cap = Int[]
    for β in 1:cld(T, _SL_TILES)
        nτ = min(_SL_TILES, T - _SL_TILES * (β - 1)); c = max(1, capf(_SL_TILES * (β - 1) + nτ))
        push!(cap, c); push!(LB, alloc(Int16, 4_SME_MR * c, nτ, nm))
    end
    _ResStore(cp, LB, cap, Bp, rts)
end

mutable struct _LuLeft
    cp::_CrtParams
    L::_ResStore                        # rows of L (physical rows; inner index: column of L)
    U::_ResStore                        # columns of U (inner index: row of U)
    Gc::Array{Int64,3}                  # P0 of the panel, Gc[i, c − j1 + 1, m]; then G_B of its row part, Gc[c, r − j1 + 1, m]
    Gn::Array{Int64,3}                  # the part p < j1 of the next panel's P0, made in the background of this panel
    GP::Array{Int64,3}                  # P′ + P″ (column part: GP[i, c − j1 + 1, m]; row part: GP[c, r − j1 + 1, m])
    Bp2::Vector{Vector{Int16}}          # B panels of the background products (packed once per panel)
    Gb0::Array{Int64,3}                 # G_B of the first 32 rows of a panel, made in the background of its column part
                                        # (16 more columns: P″ of the row part over 8 rows writes a B panel of 16)
    Bp3::Vector{Vector{Int16}}          # their B panel; in the row part, those of the rest of the next panel's P0
    jobs::Vector{_SmeJob}               # the synchronous batches
    batch::Vector{_SmeJob}              # the batch running in the background
    bg::Vector{_SmeJob}                 # background jobs of the panel, in the order they are due
    bgdl::Vector{Int}                   # bg[q] is started with batch bgdl[q] at the latest
    bgi::Int                            # bg[1:bgi] have been started
    tmps::Vector{_CrtTmp}
end

function _LuLeft(bits::Int, nb::Int, m::Int, n::Int, k::Int)
    has_sme() || throw(ArgumentError("SME residue products are not available (see has_sme)"))   # also loads the kernel
    max(m, n) < 2^22 || throw(ArgumentError("matrix too large for the SME path"))     # |Σ| < k·2^30 < 2^53 (`_umod`)
    cp = _crt_params(bits, k; pbits=16); nm = length(cp.p); nt = Threads.nthreads()
    nbp = _SME_NR * cld(nb, _SME_NR)
    Bp = [_calloc_array(Int16, nbp * 4(cld(k, 4) + 1)) for _ in 1:nm]
    Bp2 = [_calloc_array(Int16, nbp * 4(cld(k, 4) + 1)) for _ in 1:nm]
    rts = [_ResTmp(cp, max(nb, 64)) for _ in 1:nt]
    # a row of L holds columns up to the end of the panel of its first candidate step (≤ its row + nb − 1, the rows do not
    # move inside a panel); a column c of U holds the rows p < c
    Ls = _ResStore(cp, m, t -> cld(min(k, _SME_MR * t + nb), 4), Bp, rts)
    Us = _ResStore(cp, n, t -> cld(min(k, _SME_MR * t), 4), Bp, rts)
    R = _SME_MR * cld(max(m, n), _SME_MR) + _SME_MR           # G rows: the physical row i, or the column c
    G() = _calloc_array(Int64, R, nbp + _SME_NR, nm)
    Bp3 = [_calloc_array(Int16, nbp * 4(cld(k, 4) + 1)) for _ in 1:nm]
    _LuLeft(cp, Ls, Us, G(), G(), G(), Bp2, _calloc_array(Int64, R, _LU_GB0 + _SME_NR, nm), Bp3, _SmeJob[], _SmeJob[], _SmeJob[], Int[], 0,
            [_CrtTmp(cp, bits) for _ in 1:nt])
end

function _free!(lk::_LuLeft)
    for st in (lk.L, lk.U); foreach(_free_array!, st.LB); empty!(st.LB); end
    foreach(_free_array!, lk.L.Bp); empty!(lk.L.Bp); foreach(_free_array!, lk.Bp2); empty!(lk.Bp2)
    foreach(_free_array!, lk.Bp3); empty!(lk.Bp3)
    _free_array!(lk.Gc); _free_array!(lk.Gn); _free_array!(lk.GP); _free_array!(lk.Gb0)
    empty!(lk.jobs); empty!(lk.batch); empty!(lk.bg)
    nothing
end

"Pack the vectors cs:ce of Bs (inner indices ka:kb) into Bp as B panels of 16 (`_lj_pack_vs!`); return the groups (g0, kg)."
_lj_pack!(Bs::_ResStore, Bp::Vector{Vector{Int16}}, cs, ce, ka, kb) = _lj_pack_vs!(Bs, Bp, h -> cs + h, ce - cs + 1, ka, kb)

"Pack the vectors vs (any order) of Bs, inner indices ka:kb, into B panels of Bp; return (g0, kg)."
_lj_pack_list!(Bs::_ResStore, Bp::Vector{Vector{Int16}}, vs::AbstractVector{Int}, ka, kb) =
    _lj_pack_vs!(Bs, Bp, h -> @inbounds(vs[h + 1]), length(vs), ka, kb)

"""
Pack nv vectors of Bs, lane h (0-based) holding vector vec(h), inner indices ka:kb, into Bp as B panels of 16 (the layout
of `_sl_packB!`: B[jp][g][h], 4 Int16, is word 16kg·jp + 16g + h; lanes past nv are zero); return the groups (g0, kg).
The panels and primes are split among the threads.
"""
function _lj_pack_vs!(Bs::_ResStore, Bp::Vector{Vector{Int16}}, vec::F, nv::Int, ka, kb) where {F}
    g0 = (ka - 1) >> 2; kg = (kb - 1) >> 2 - g0 + 1; np = cld(nv, _SME_NR); nm = length(Bs.cp.p)
    mask(g) = (x = UInt64(0); for q in 0:3; ka <= 4g + q + 1 <= kb && (x |= UInt64(0xffff) << 16q); end; x)
    mlo = mask(g0); mhi = mask(g0 + kg - 1)
    function pack(q)                                          # item q: panel jp, prime m
        jp = (q - 1) % np; m = (q - 1) ÷ np + 1
        pb = Ptr{UInt64}(pointer(Bp[m])) + 8 * 16kg * jp
        src = ntuple(Val(_SME_NR)) do h
            hh = _SME_NR * jp + h - 1
            hh >= nv && return Ptr{UInt64}(0)
            β, τ, ri = _sl_loc(vec(hh)); L = Bs.LB[β]
            Ptr{UInt64}(pointer(L)) + 8 * (32Bs.cap[β] * (τ + size(L, 2) * (m - 1)) + ri + 32g0)
        end
        @inbounds for g in 0:kg-1
            mk = (g == 0 ? mlo : typemax(UInt64)) & (g == kg - 1 ? mhi : typemax(UInt64))
            for h in 1:_SME_NR
                p = src[h]
                unsafe_store!(pb, p == Ptr{UInt64}(0) ? UInt64(0) : unsafe_load(p, 32g + 1) & mk, 16g + h)
            end
        end
    end
    nq = np * nm; nt = min(Threads.nthreads(), nq, max(1, (nq * kg) >> 11))
    if nt > 1
        @sync for t in 1:nt
            Threads.@spawn for q in t:nt:nq; pack(q); end
        end
    else
        foreach(pack, 1:nq)
    end
    g0, kg
end

"""
Append to jobs the SME jobs for G[i − gr0, c − gc0 + 1] (+)= Σ_p a(i, p) b(c, p) over the groups g0:g0+kg−1 of inner
indices (packed by `_lj_pack!` into Bp from the vector cs): a = the vectors of the store As in the tiles of rows rs:re,
b = the B panels q0:q0+np−1 (c = cs + 16q0, …). One job per block of tiles and prime, as `_sl_jobs!`. With src (an array of
G's size, acc), G = src + Σ at the same places: src is read, not changed. With half, only the left 8 columns of the last
B panel are computed and written (its other lanes must be unused).
"""
function _lj_push!(jobs::Vector{_SmeJob}, As::_ResStore, Bp::Vector{Vector{Int16}}, g0, kg, q0, np, G::Array{Int64,3}, cs, rs, re,
                   gr0, gc0, acc::Bool; src::Union{Nothing,Array{Int64,3}}=nothing, half::Bool=false)
    src === nothing || (acc && size(src) == size(G)) || throw(ArgumentError("src needs acc and G's size"))
    nm = length(As.cp.p); ldg = size(G, 1); fl = Int64(acc) | (half ? _SME_HALF : 0)
    t1 = (rs - 1) ÷ _SME_MR; t2 = (re - 1) ÷ _SME_MR
    for m in 1:nm, β in t1 ÷ _SL_TILES + 1:min(t2 ÷ _SL_TILES + 1, length(As.LB))
        L = As.LB[β]; nτ = size(L, 2); cap = As.cap[β]
        τ1 = max(t1 - _SL_TILES * (β - 1), 0); τ2 = min(t2 - _SL_TILES * (β - 1), nτ - 1); t = _SL_TILES * (β - 1) + τ1
        τ2 < τ1 && continue
        pa = pointer(L) + 2 * (4_SME_MR * cap * (τ1 + nτ * (m - 1)) + 4_SME_MR * g0)
        pc = pointer(G) + 8 * ((_SME_MR * t - gr0) + ldg * ((cs + _SME_NR * q0 - gc0) + size(G, 2) * (m - 1)))
        pb = pointer(Bp[m]) + 2 * 4_SME_NR * kg * q0
        ps = src === nothing ? Ptr{Int64}(0) : pointer(src) + (pc - pointer(G))
        push!(jobs, _SmeJob(pc, ldg, pa, 4_SME_MR * cap, pb, 4_SME_NR * kg, τ2 - τ1 + 1, np, kg, fl, ps))
    end
    jobs
end

"""
Jobs (in `jobs`, emptied first) for G (+)= Σ_{p ∈ ka:kb} a(i, p) b(c, p) on the SME unit: a = the vectors of the store
As from the tile of vector rs to the last, b = the vectors cs:ce of Bs (packed first into Bs.Bp); G row i − gr0 and
column c − gc0 + 1 (gr0 a multiple of 32 below rs). As `_sl_jobs!` with two stores and the offsets of G given; src as in
`_lj_push!`.
"""
function _lj_jobs!(jobs::Vector{_SmeJob}, As::_ResStore, Bs::_ResStore, G::Array{Int64,3}, ka, kb, cs, ce, rs, gr0, gc0, acc::Bool;
                   src=nothing)
    g0, kg = _lj_pack!(Bs, Bs.Bp, cs, ce, ka, kb)
    empty!(jobs)
    half = _LU_SME_HALF[] && (ce - cs) % _SME_NR < _SME_NR ÷ 2      # the last B panel has ≤ 8 vectors
    _lj_push!(jobs, As, Bs.Bp, g0, kg, 0, cld(ce - cs + 1, _SME_NR), G, cs, rs, typemax(Int) ÷ 2, gr0, gc0, acc; src, half)
end

"""
Append to batch the background jobs to start with batch b of nbt: those due by b, and at least an even share of the
rest over the batches b:nbt (none with share = false).
"""
function _bg_take!(batch::Vector{_SmeJob}, lk::_LuLeft, b::Int, nbt::Int; share::Bool=true)
    i = lk.bgi; N = length(lk.bg); j = i
    while j < N && lk.bgdl[j + 1] <= b; j += 1; end
    share && (j = max(j, min(N, i + cld(N - i, max(nbt - b + 1, 1)))))
    append!(batch, view(lk.bg, i+1:j)); lk.bgi = j
    batch
end

"Reset the background queue."
_bg_reset!(lk::_LuLeft) = (empty!(lk.bg); empty!(lk.bgdl); lk.bgi = 0; nothing)

"""
Apply the transpositions ipiv[j1:j2] to the rows of G[:, 1:ncol, :] (G row = physical row). Columns outer, the swaps of
each column in order (the same result as rows outer).
"""
function _lu_swap_G!(G::Array{Int64,3}, ipiv::Vector{Int}, j1::Int, j2::Int, ncol::Int)
    function swp(m)
        @inbounds for c in 1:ncol
            for j in j1:j2
                q = ipiv[j]; q == j && continue
                G[j, c, m], G[q, c, m] = G[q, c, m], G[j, c, m]
            end
        end
    end
    nm = size(G, 3)
    if Threads.nthreads() > 1 && (j2 - j1 + 1) * ncol * nm >= 1 << 14
        @sync for m in 1:nm; Threads.@spawn swp(m); end
    else
        foreach(swp, 1:nm)
    end
    nothing
end

"""
Swap the residues of rows j and ipiv[j] of L (columns 1:j2) for j ∈ j1:j2, in order (as `_swaprows!` on A). The groups
of 4 columns (one UInt64 word per row) are outer: for one group the rows j1:j2 of a tile are 32 consecutive words, so
one pass reads each cache line of them once instead of once per group (rows outer read 8 B of a line, 256 B apart). The
swaps of each group are in the order of j, so the result is that of rows outer.
"""
function _lu_swap_res!(st::_ResStore, ipiv::Vector{Int}, j1::Int, j2::Int)
    ng = cld(j2, 4); nm = length(st.cp.p)
    word(i, m) = (β = (i - 1) ÷ _SME_MR; τ = β % _SL_TILES; β = β ÷ _SL_TILES + 1; L = st.LB[β];
                  Ptr{UInt64}(pointer(L)) + 8 * (32st.cap[β] * (τ + size(L, 2) * (m - 1)) + (i - 1) % _SME_MR))
    js = Int[j for j in j1:j2 if ipiv[j] != j]
    isempty(js) && return nothing
    function swp(m)
        p1 = Ptr{UInt64}[word(j, m) for j in js]; p2 = Ptr{UInt64}[word(ipiv[j], m) for j in js]
        @inbounds for g in 0:ng-1
            o = 32g + 1
            for t in eachindex(p1)
                a = p1[t]; b = p2[t]
                x = unsafe_load(a, o); unsafe_store!(a, unsafe_load(b, o), o); unsafe_store!(b, x, o)
            end
        end
    end
    if Threads.nthreads() > 1 && (j2 - j1 + 1) * ng * nm >= 1 << 14
        @sync for m in 1:nm; Threads.@spawn swp(m); end
    else
        foreach(swp, 1:nm)
    end
    nothing
end

"""
Run f(slot) for slot ∈ 1:ns, one task each; with ns = 1 (always so with one thread) f(1) runs here, without a task and
`@sync` (the same work with the same scratch `slot`, so the same result).
"""
@inline function _lu_par(f::F, ns::Int) where {F}
    if ns == 1
        f(1)
    elseif ns > 1
        @sync for slot in 1:ns; Threads.@spawn f(slot); end
    end
    nothing
end

"Add the duration dt (seconds) of an SME batch to times[key]."
_sme_add!(times::Nothing, key, dt) = nothing
_sme_add!(times, key, dt) = (times[key] = get(times, key, 0.0) + dt; nothing)

# --- matrices seen through the row order of a panel (residues and reconstruction read and write through them) ---

"L for the residues of the columns of a sub-panel: A[i, p] where p < pos[i] (an L entry), else zero."
struct _LMask{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::M; pos::Vector{Int}; z::T
end
Base.size(W::_LMask) = size(W.A)
@inline Base.getindex(W::_LMask, i::Int, p::Int) = @inbounds W.pos[i] > p ? W.A[i, p] : W.z

"Columns of U as vectors: W[c, p] = A[prow[p], c] (U at logical row p, physical row prow[p])."
struct _URows{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::M; prow::Vector{Int}
end
Base.size(W::_URows) = (size(W.A, 2), size(W.A, 1))
@inline Base.getindex(W::_URows, c::Int, p::Int) = @inbounds W.A[W.prow[p], c]
@inline Base.setindex!(W::_URows, x, c::Int, p::Int) = (@inbounds W.A[W.prow[p], c] = x; W)

"The sums of the column part: Z[i, m] = G0[r0 + i, c, m] (if u0) + G1[r0 + i, c, m] (if u1), for `_crt_sub_block!`."
struct _ZSum <: AbstractMatrix{Int64}
    G0::Array{Int64,3}; G1::Array{Int64,3}; r0::Int; c::Int; u0::Bool; u1::Bool
end
Base.size(Z::_ZSum) = (_CRT_RB, size(Z.G0, 3))
@inline Base.getindex(Z::_ZSum, i::Int, m::Int) =
    @inbounds (Z.u0 ? Z.G0[Z.r0 + i, Z.c, m] : Int64(0)) + (Z.u1 ? Z.G1[Z.r0 + i, Z.c, m] : Int64(0))

_lu_zero(A::AbstractMatrix{BigFloat}) = BigFloat(0; precision=_prec(A))
_lu_zero(A::AbstractMatrix{T}) where {T} = zero(T)

"Exponent s with |x| < 2^s, as `_row_scale` counts it (typemin for zero)."
@inline function _lu_scale1(x::BigFloat)
    ex = _mpfr_exp(x)
    ex < -(Int64(1) << 40) ? typemin(Int) : Int(ex)
end
@inline function _lu_scale1(x::MultiFloat)
    x0 = x._limbs[1]
    iszero(x0) || !isfinite(x0) ? typemin(Int) : exponent(x0) + 2
end

# --- extended-precision kernels ---

"""
A[w(k), c] −= Σ_{p ∈ pa:k−1} A[w(k), p] A[w(p), c] for k ∈ s1:s2 in order (w(k) = prow[k], or k): the forward solve with
the unit lower block of rows s1:s2 (pa = s1), with the sums over the earlier rows pa:s1−1 in extended precision first.
"""
function _lu_fwd_col!(A::AbstractMatrix{T}, prow, c, pa, s1, s2, acc) where {T}
    @inbounds for k in s1:s2
        i = prow === nothing ? k : prow[k]
        pa > k - 1 && continue
        s = zero(T)
        for p in pa:k-1; s += A[i, p] * A[prow === nothing ? p : prow[p], c]; end
        A[i, c] -= s
    end
end

function _lu_fwd_col!(A::AbstractMatrix{BigFloat}, prow, c, pa, s1, s2, acc::BigFloat)
    @inbounds for k in s1:s2
        i = prow === nothing ? k : prow[k]
        pa > k - 1 && continue
        mpfr_set!(acc, zero(BigFloat))
        for p in pa:k-1; mpfr_fma!(acc, A[i, p], A[prow === nothing ? p : prow[p], c], acc); end
        x = A[i, c]; mpfr_sub!(x, x, acc)
    end
end

"""
`_lu_fwd_col!` with pa = j1 for the columns cols of the rows prow[s1:s2] (MultiFloat): the rows of L (columns j1:s2−1)
are copied once, and each column of U (rows prow[j1:s2]) before its solve, to contiguous buffers, and the columns go by
pairs (an odd last column is solved twice, the same values): the sums of a column are one chain of dependent MultiFloat
additions, two chains overlap. The same sums in the same order. Columns with pa < j1 (`bad`) take `_lu_fwd_col!`.
(Float64x4, M = 2000, 1 thread: these solves 41.3 → 34.5 ms; the buffers alone gave 1–7 %.)
"""
function _lu_fwd_buf!(A::AbstractMatrix{T}, prow, cols, j1, s1, s2, bad, badfrom) where {T}
    w = s2 - s1 + 1; nu = s2 - j1 + 1; Lb = Matrix{T}(undef, max(s2 - j1, 1), w); u = Matrix{T}(undef, nu, 2)
    @inbounds for k in s1:s2, p in j1:k-1; Lb[p - j1 + 1, k - s1 + 1] = A[prow[k], p]; end
    ok(c) = !(bad[c] && badfrom[c] < j1)
    cs = [c for c in cols if ok(c)]
    @inbounds for c in cols
        ok(c) || _lu_fwd_col!(A, prow, c, badfrom[c], s1, s2, nothing)
    end
    # two columns at a time: their sums are independent chains (the latency of the MultiFloat additions overlaps)
    @inbounds for q in 1:2:length(cs)
        ca = cs[q]; cb = cs[min(q + 1, length(cs))]
        for p in j1:s2; u[p - j1 + 1, 1] = A[prow[p], ca]; u[p - j1 + 1, 2] = A[prow[p], cb]; end
        for k in max(s1, j1 + 1):s2                           # (k = j1: no sum, as in `_lu_fwd_col!`)
            kk = k - j1 + 1; kc = k - s1 + 1; sa = zero(T); sb = zero(T)
            for p in 1:kk-1; l = Lb[p, kc]; sa += l * u[p, 1]; sb += l * u[p, 2]; end
            u[kk, 1] -= sa; u[kk, 2] -= sb
        end
        for k in s1:s2; A[prow[k], ca] = u[k - j1 + 1, 1]; A[prow[k], cb] = u[k - j1 + 1, 2]; end
    end
    nothing
end

"""
Whether `_lu_rowpart_panel!` uses `_lu_fwd_buf!` for MultiFloat (false: `_lu_fwd_col!` per column; for comparisons).
2026-12-12 22:59 (M6, quiet, with `_SL_RES_WORDS`, M = 1000 / 2000): `lu!` 1 thread x2 0.953 / 0.957, x4 0.930 / 0.923,
BigFloat 512 0.961 / 0.962 the time; 4 threads 0.951–0.984.
"""
const _LU_FWD_BUF = Ref(true)

_lu_acc(A::AbstractMatrix{BigFloat}) = BigFloat(; precision=_prec(A) + 64)
_lu_acc(A::AbstractMatrix) = nothing

"""
Rows at positions s1:s2 of U (physical rows prow[s1:s2]) for the columns c ∈ s2+1:j2 of the panel: A[r,c] − G0[r,c]
(reconstructed once; none for the first panel), minus Σ_{p ∈ j1:k−1} L[r,p] U[p,c] in extended precision (the earlier
rows of the panel, then the unit lower solve; from badfrom[c] for a column whose residues are zero from there); entries
above their column's scale mark the column (`bad`); then the residues of U[s1:s2, c].
"""
function _lu_rowpart_panel!(A, lk::_LuLeft, G0, prow, s1, s2, j1, j2, fU, eU, bad, badfrom, use0::Bool)
    cp = lk.cp; nt = Threads.nthreads(); c1 = s2 + 1; nc = j2 - s2; w = s2 - s1 + 1
    W = _URows(A, prow)                                       # W[c, k] = A[prow[k], c]
    if use0
        nb64 = cld(nc, _CRT_RB); njobs = w * nb64; next = Threads.Atomic{Int}(1)
        _lu_par(min(nt, njobs)) do slot
            tmp = lk.tmps[slot]
            while (q = Threads.atomic_add!(next, 1)) <= njobs
                k = s1 + (q - 1) ÷ nb64; cs = c1 + _CRT_RB * ((q - 1) % nb64); ce = min(cs + _CRT_RB - 1, j2)
                _crt_sub_block!(W, cs - 1, k, ce - cs + 1, view(fU, cs:ce), 1, cp, tmp,
                                view(G0, prow[k], cs - j1 + 1:ce - j1 + 1, :))
            end
        end
    end
    v = Val(A[1, 1] isa MultiFloat)
    chunks = collect(Iterators.partition(c1:j2, max(8, cld(nc, nt))))
    _lu_par(length(chunks)) do slot
        ch = chunks[slot]
        begin
            acc = _lu_acc(A); buf = v isa Val{true} && _LU_FWD_BUF[]
            buf && _lu_fwd_buf!(A, prow, ch, j1, s1, s2, bad, badfrom)
            for c in ch
                buf || _lu_fwd_col!(A, prow, c, bad[c] ? min(badfrom[c], j1) : j1, s1, s2, acc)
                if !bad[c]
                    for k in s1:s2
                        if _lu_scale1(@inbounds A[prow[k], c]) > fU[c]
                            bad[c] = true; badfrom[c] = s1; eU[c] = typemin(Int); break
                        end
                    end
                end
            end
            _sl_res_rows!(lk.U, W, ch, s1, w, eU, lk.U.rts[slot], v)
        end
    end
    nothing
end

"""
Row part after panel j1:j2 (rows in their final order): U[j1:j2, c] for c ∈ j2+1:n, in sub-blocks of sw rows as the
sub-panels of the Cholesky (`_sl_loop!`): G_B = Σ_{p<j1} U[p,c] L[r,p] (in Gc, by pairs of groups of 16 rows r, each in
the background of the sub-blocks before its own; the first 32 rows in Gb0 from the column part if gb0, else waited for;
two B panels per product read the long A operand, the residues of U, half as often as one), the rest of the next
panel's P0 (columns cr:cn, rows j2+1:m after the swaps) in the background, P′/P″ over the rows of the panel (in GP),
reconstruction, the unit lower solve with the sub-block's diagonal block, residues of U. Columns whose entries exceed
their scale are finished in extended precision for the rest of the panel; those after the next panel (columns > cn) get
a new scale at the end, those of the next panel stay marked (the part of its P0 made in the background has their
earlier rows with the old scale).
"""
function _lu_rowpart!(A, lk::_LuLeft, j1, j2, sw, cn, cr, gb0::Bool, fU, eU, bad, badfrom, pend, times)
    m, n = size(A); nt = Threads.nthreads(); cp = lk.cp; jobs = lk.jobs; GB = lk.Gc; GP = lk.GP
    Us = lk.U; Ls = lk.L; c1 = j2 + 1; nsb = cld(j2 - j1 + 1, sw); pr = _lu_pr(sw)
    run!(jobs, key) = (isempty(jobs) || (_sme_start!(jobs); _sme_add!(times, key, _sme_wait!())); nothing)
    At = transpose(A); v = Val(A[1, 1] isa MultiFloat)
    _bg_reset!(lk)
    if j1 > 1
        qa = gb0 ? _LU_GB0 ÷ _SME_NR : 0; ja = j1 + _SME_NR * qa; nq = cld(j2 - j1 + 1, _SME_NR)
        if ja <= j2
            g0, kg = _timed(() -> _lj_pack!(Ls, lk.Bp2, ja, j2, 1, j1 - 1), times, :pack)
            for q in qa:2:nq-1                                # rows j1 + 16q + (0:31): due before the sub-block of the first
                nj = length(lk.bg)
                _lj_push!(lk.bg, Us, lk.Bp2, g0, kg, q - qa, min(2, nq - q), GB, ja, c1, n, 0, j1, false)
                append!(lk.bgdl, fill((_SME_NR * q) ÷ sw, length(lk.bg) - nj))
            end
        end
        _timed(times, :products) do; run!(_bg_take!(empty!(jobs), lk, 0, nsb; share=false), :sme_products); end
    end
    if cr <= cn                                               # the rest of the next panel's P0 (rows j2+1:m, swapped)
        g0, kg = _timed(() -> _lj_pack!(Us, lk.Bp3, cr, cn, 1, j1 - 1), times, :pack)
        nj = length(lk.bg)
        _lj_push!(lk.bg, Ls, lk.Bp3, g0, kg, 0, cld(cn - cr + 1, _SME_NR), lk.Gn, cr, j2 + 1, m, 0, j2 + 1, false)
        append!(lk.bgdl, fill(nsb, length(lk.bg) - nj))
    end
    # column chunks aligned to tiles: at most 64 columns (one reconstruction block), at least 4 per thread
    cw = clamp(_SME_MR * cld(cld(n - j2, 4nt), _SME_MR), _SME_MR, _CRT_RB)
    chunks = [max(c, c1):min(c + cw - 1, n) for c in _SME_MR * (j2 ÷ _SME_MR) + 1:cw:n]
    # One G (j1 > 1): P′ and P″ are added on the SME unit into the G_B of their rows (Gb0 for the first 32, else GB), so
    # the reconstruction reads one sum Σ_{p<s1} instead of G_B + GP. The G_B of a row is done before its P′ starts: it is
    # due with the batch of P′ at the latest and comes before P′ in that batch, whose jobs one SME worker takes in order
    # (with the E unit too, `HPLA_SME_E=1`, two workers would race on the same G: there the two sums are kept apart).
    # The integers are the same exact sums (|Σ| < k·2^30 < 2^53, as one product of inner length k), so the result is too.
    one = j1 > 1 && gb0 && !_sme_use_e()
    Gr(r) = !one ? GP : r < j1 + _LU_GB0 ? lk.Gb0 : GB          # where the P′/P″ of row r go
    for (b, s1) in enumerate(j1:sw:j2)
        s2 = min(s1 + sw - 1, j2); w = s2 - s1 + 1
        batch = empty!(lk.batch); pn = 0; n1 = 0; g0p = 0; kgp = 0
        if s1 > j1
            _timed(times, :products_panel) do
                pend[] && (_sme_add!(times, :sme_panel, _sme_wait!()); pend[] = false)      # P′ of this sub-block
                kp = _lu_pkp(j1, sw, pr, b - 1)
                run!(_lj_jobs!(jobs, Us, Ls, Gr(s1), kp, s1 - 1, s1, s2, c1, 0, j1, one || kp > j1), :sme_panel)   # P″
                if s2 < j2 && b % pr == 0                                                  # P′ of the next unit
                    n1 = s2 + 1; n2 = min(n1 + pr * sw - 1, j2)
                    if one                                    # after the background jobs (below)
                        g0p, kgp = _lj_pack!(Ls, Ls.Bp, n1, n2, j1, s1 - 1); pn = cld(n2 - n1 + 1, _SME_NR)
                    else
                        _lj_jobs!(batch, Us, Ls, GP, j1, s1 - 1, n1, n2, c1, 0, j1, false)
                    end
                end
            end
        end
        _bg_take!(batch, lk, b, nsb)
        pn > 0 && _lj_push!(batch, Us, Ls.Bp, g0p, kgp, 0, pn, Gr(n1), n1, c1, typemax(Int) ÷ 2, 0, j1, true)
        isempty(batch) || (_sme_start!(batch); pend[] = true)
        u0 = j1 > 1; u1 = s1 > j1 && !one
        _timed(times, :row_part) do
            next = Threads.Atomic{Int}(1)
            _lu_par(min(nt, length(chunks))) do slot
                begin
                    tmp = lk.tmps[slot]; rt = Us.rts[slot]; acc = _lu_acc(A)
                    while (q = Threads.atomic_add!(next, 1)) <= length(chunks)
                        ch = chunks[q]; cs = first(ch); ce = last(ch)
                        if u0 || u1
                            for r in s1:s2
                                _crt_sub_block!(At, cs - 1, r, ce - cs + 1, view(fU, cs:ce), 1, cp, tmp,
                                                one ? view(Gr(r), cs:ce, r - j1 + 1, :) :
                                                _ZSum(gb0 && r < j1 + _LU_GB0 ? lk.Gb0 : GB, GP, cs - 1, r - j1 + 1, u0, u1))
                            end
                        end
                        for c in ch
                            _lu_fwd_col!(A, nothing, c, bad[c] ? badfrom[c] : s1, s1, s2, acc)
                            if !bad[c]
                                for r in s1:s2
                                    if _lu_scale1(@inbounds A[r, c]) > fU[c]
                                        bad[c] = true; badfrom[c] = s1; eU[c] = typemin(Int); break
                                    end
                                end
                            end
                        end
                        _sl_res_rows!(Us, At, ch, s1, w, eU, rt, v)
                    end
                end
            end
        end
    end
    _timed(times, :products_panel) do; pend[] && (_sme_add!(times, :sme_panel, _sme_wait!()); pend[] = false); end
    # new scales for the columns after the next panel that exceeded theirs, and their residues again (rows 1:j2)
    nr = size(lk.U.rts[1].PC, 1)
    for c in cn+1:n
        bad[c] || continue
        s = typemin(Int)
        for p in 1:j2; s = max(s, _lu_scale1(@inbounds A[p, c])); end
        fU[c] = max(fU[c], s == typemin(Int) ? s : s + _LU_UHEAD); eU[c] = fU[c]; bad[c] = false
        _timed(times, :residues) do
            for p0 in 1:nr:j2; _sl_res!(Us, At, c:c, p0, min(nr, j2 - p0 + 1), eU); end
        end
    end
    nothing
end

"Column part of a sub-panel: A[i, c] −= G0 + G1 for the candidate rows i (e[i] ≠ typemin) and c ∈ s1:s2."
function _lu_recon_cols!(A, lk::_LuLeft, G0, G1, e, fU, s1, s2, j1, m, use0::Bool, use1::Bool)
    if use0 && use1 || !_LU_ONEG_COL[]
        _lu_recon_cols!(A, lk, e, fU, s1, s2, j1, m, (i1, i2, c) -> _ZSum(G0, G1, i1 - 1, c - j1 + 1, use0, use1))
    else                                                      # one sum: read through a view
        G = use0 ? G0 : G1
        _lu_recon_cols!(A, lk, e, fU, s1, s2, j1, m, (i1, i2, c) -> view(G, i1:i2, c - j1 + 1, :))
    end
end

function _lu_recon_cols!(A, lk::_LuLeft, e, fU, s1, s2, j1, m, zs::F) where {F}
    w = s2 - s1 + 1; nrb = cld(m - j1 + 1, _CRT_RB); njobs = w * nrb
    next = Threads.Atomic{Int}(1)
    _lu_par(min(Threads.nthreads(), njobs)) do slot
        begin
            tmp = lk.tmps[slot]
            while (q = Threads.atomic_add!(next, 1)) <= njobs
                c = s1 + (q - 1) % w; i1 = j1 + _CRT_RB * ((q - 1) ÷ w); i2 = min(i1 + _CRT_RB - 1, m)
                _crt_sub_block!(A, i1 - 1, c, i2 - i1 + 1, view(e, i1:i2), fU[c], lk.cp, tmp, zs(i1, i2, c))
            end
        end
    end
    nothing
end

"""
The left-looking residue LU (see the top of this file; `lu_ozaki!(A; method=:left)`): A is m×n, ipiv has min(m, n)
entries; return info. nb (panel width) is rounded up to a multiple of sw (`_lu_sw`). `times` receives, in seconds:
`:products` (the long products that wait), `:products_panel` (waiting for P′ and the background batch, and P″),
`:reconstruction` and `:residues` (column part), `:panel` (`_lu_subpanel!`), `:row_part_panel` (rows of U inside a
panel), `:row_part` (rows of U after it), `:swaps`, `:pack` (B panels of the background products), and the durations
of the SME batches `:sme_products` and `:sme_panel` (these overlap the CPU phases).
"""
function _lu_left_sme!(A::AbstractMatrix{T}, ipiv::Vector{Int}; nb::Int=_LU_NB, sw::Int=_lu_sw(A),
                       times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    m, n = size(A); k = min(m, n)
    sw % 8 == 0 || throw(ArgumentError("sw must be a multiple of 8"))
    k == 0 && return 0
    nb = clamp(sw * cld(nb, sw), sw, sw * cld(k, sw))
    lk = _LuLeft(_nbits(A), nb, m, n, k)
    try
        _with_blas_threads(1) do
            lock(_SME_RUNLOCK) do
                _sl_low_qos(A, length(lk.cp.p) * (Float64(m) * n * k - (m + n) * Float64(k)^2 / 2 + Float64(k)^3 / 3)) ?
                    _with_low_qos(() -> _lu_left_loop!(A, ipiv, lk, nb, sw, times)) : _lu_left_loop!(A, ipiv, lk, nb, sw, times)
            end
        end
    finally
        _free!(lk)
    end
end

function _lu_left_loop!(A, ipiv, lk::_LuLeft, nb, sw, times)
    m, n = size(A); k = min(m, n)
    Ls = lk.L; Us = lk.U; jobs = lk.jobs; pr = _lu_pr(sw)
    eC = Vector{Int}(undef, m)                                # 1 (|L| < 2) for the candidate rows of a step, else typemin
    fU = Vector{Int}(undef, n)                                # column scales of U
    _row_scales!(fU, (c, i) -> _el(A, i, c), 1:n, m, _LU_UHEAD)
    eU = copy(fU)                                             # as fU, typemin where the residues are zero (`bad`)
    bad = zeros(Bool, n); badfrom = zeros(Int, n)
    prow = collect(1:m); pos = collect(1:m)
    zr = _lu_zero(A); info = 0
    pend = Ref(false)                                         # a batch runs in the background
    run!(jobs, key) = (isempty(jobs) || (_sme_start!(jobs); _sme_add!(times, key, _sme_wait!())); nothing)
    jp = 1                                                    # P0 of this panel has the inner indices 1:jp−1 already
    try
        for j1 in 1:nb:k
            j2 = min(j1 + nb - 1, k); nsb = cld(j2 - j1 + 1, sw)
            for i in 1:m; prow[i] = i; pos[i] = i; end
            Gc = lk.Gc; GP = lk.GP; cn = min(j2 + nb, k)
            _bg_reset!(lk); defer = false
            # P0 = Σ_{p<j1} L[i,p] U[p,c]: the part p < jp was made in the background of the previous panel. Of the rest, the
            # first 16 columns wait; the others run in the background of the first sub-panel, whose rows of U for the later
            # columns of the panel (`_lu_rowpart_panel!`, which reads them) are then made at the start of the second
            if j1 > 1
                np0 = cld(j2 - j1 + 1, _SME_NR)
                _timed(times, :products) do
                    g0, kg = _lj_pack!(Us, Us.Bp, j1, j2, jp, j1 - 1)
                    _sme_start!(_lj_push!(empty!(jobs), Ls, Us.Bp, g0, kg, 0, 1, Gc, j1, j1, m, 0, j1, jp > 1)); pend[] = true
                    if np0 > 1 && nsb > 1
                        _lj_push!(lk.bg, Ls, Us.Bp, g0, kg, 1, np0 - 1, Gc, j1, j1, m, 0, j1, jp > 1)
                        append!(lk.bgdl, fill(1, length(lk.bg))); defer = true
                    end
                end
            end
            # the part p < j1 of the next panel's P0 (rows j1:m in this panel's order), in the background of the sub-panels
            # (its first B panels; the others in the row part, after the swaps, `_lu_rowpart!`)
            cr = min(j2 + _SME_NR * _LU_P0COL, cn) + 1              # the columns cr:cn are left to the row part
            if j2 < k && j1 > 1 && cr > j2 + 1
                g0, kg = _timed(() -> _lj_pack!(Us, lk.Bp2, j2 + 1, cr - 1, 1, j1 - 1), times, :pack)
                nj = length(lk.bg)
                _lj_push!(lk.bg, Ls, lk.Bp2, g0, kg, 0, cld(cr - 1 - j2, _SME_NR), lk.Gn, j2 + 1, j1, m, 0, j2 + 1, false)
                append!(lk.bgdl, fill(nsb, length(lk.bg) - nj))
            end
            pend[] && _timed(times, :products) do; _sme_add!(times, :sme_products, _sme_wait!()); pend[] = false; end
            gb0 = j1 > 1 && j2 < n; gq = min(j1 + _LU_GB0 - 1, j2)     # G_B of the row part's first 32 rows: below
            # One G (j1 > 1): the first product of G1 for a column (P′, or P″ where there is no P′) is G1 + P0 on the SME
            # unit, read from Gc and written to GP, so the reconstruction reads one sum (GP) instead of Gc + GP. Gc keeps P0
            # for the rows of U inside the panel (`_lu_rowpart_panel!` reads it for the later columns while P′ runs); P0 of
            # the columns is complete before the first P′ (its jobs are due with the first batch). The same exact sums.
            one = j1 > 1 && _LU_ONEG_COL[]
            for (b, s1) in enumerate(j1:sw:j2)
                s2 = min(s1 + sw - 1, j2)
                batch = empty!(lk.batch)
                if s1 > j1
                    _timed(times, :products_panel) do; pend[] && (_sme_add!(times, :sme_panel, _sme_wait!()); pend[] = false); end
                    defer && b == 2 && _timed(times, :row_part_panel) do      # of the first sub-panel (see above)
                        _lu_rowpart_panel!(A, lk, Gc, prow, j1, s1 - 1, j1, j2, fU, eU, bad, badfrom, true)
                    end
                    _timed(times, :products_panel) do
                        kp = _lu_pkp(j1, sw, pr, b - 1)
                        src = one && kp == j1 ? Gc : nothing                                   # (one G: below)
                        run!(_lj_jobs!(jobs, Ls, Us, GP, kp, s1 - 1, s1, s2, j1, 0, j1, kp > j1 || one; src), :sme_panel)   # P″
                        if s2 < j2 && b % pr == 0                                              # P′ of the next unit
                            n1 = s2 + 1; n2 = min(n1 + pr * sw - 1, j2)
                            _lj_jobs!(batch, Ls, Us, GP, j1, s1 - 1, n1, n2, j1, 0, j1, one; src=one ? Gc : nothing)
                        end
                    end
                end
                _bg_take!(batch, lk, b, nsb)
                isempty(batch) || (_sme_start!(batch); pend[] = true)
                for i in j1:m; eC[i] = pos[i] >= s1 ? 1 : typemin(Int); end
                (j1 > 1 || s1 > j1) && _timed(times, :reconstruction) do
                    _lu_recon_cols!(A, lk, Gc, GP, eC, fU, s1, s2, j1, m, j1 > 1 && !(one && s1 > j1), s1 > j1)
                end
                for c in s1:s2                                # columns whose later rows of U were not in the products
                    (bad[c] && badfrom[c] < s1) || continue
                    _timed(times, :panel) do; _lu_bad_col!(A, prow, pos, c, badfrom[c], s1, j1, m); end
                end
                i2 = _timed(() -> _lu_subpanel!(A, prow, pos, s1, s2, m, ipiv), times, :panel)
                info == 0 && i2 != 0 && (info = i2)
                if gb0 && s1 <= gq <= s2                      # the first 32 pivot rows are known: their G_B in the background
                    g0, kg = _timed(() -> _lj_pack_list!(Ls, lk.Bp3, view(prow, j1:gq), 1, j1 - 1), times, :pack)
                    nj = length(lk.bg)
                    _lj_push!(lk.bg, Us, lk.Bp3, g0, kg, 0, cld(gq - j1 + 1, _SME_NR), lk.Gb0, j1, j2 + 1, n, 0, j1, false)
                    append!(lk.bgdl, fill(nsb, length(lk.bg) - nj))
                end
                _timed(times, :residues) do; _sl_res!(Ls, _LMask(A, pos, zr), j1:m, s1, s2 - s1 + 1, eC); end
                s2 < j2 && !(defer && b == 1) && _timed(times, :row_part_panel) do
                    _lu_rowpart_panel!(A, lk, Gc, prow, s1, s2, j1, j2, fU, eU, bad, badfrom, j1 > 1)
                end
            end
            _timed(times, :products_panel) do; pend[] && (_sme_add!(times, :sme_panel, _sme_wait!()); pend[] = false); end
            lk.bgi < length(lk.bg) && _timed(times, :products) do                # left over (the last sub-panel added them)
                run!(_bg_take!(empty!(jobs), lk, nsb + 1, nsb), :sme_products)
            end
            for c in j1:j2; bad[c] && (bad[c] = false; eU[c] = fU[c]); end     # these columns are finished
            _timed(times, :swaps) do
                # the columns of L before the previous panel are not read again: their swaps wait for one sweep at the end
                _swaprows!(A, ipiv, j1:j2, (_LU_DEFER[] ? jp : 1):n)
                _lu_swap_res!(Ls, ipiv, j1, j2)
                j2 < k && j1 > 1 && _lu_swap_G!(lk.Gn, ipiv, j1, j2, cr - 1 - j2)
            end
            j2 < n && _lu_rowpart!(A, lk, j1, j2, sw, j2 < k ? cn : j2, j2 < k && j1 > 1 ? cr : cn + 1, gb0, fU, eU, bad, badfrom,
                                   pend, times)
            lk.Gc, lk.Gn = lk.Gn, lk.Gc
            jp = j1
        end
        # the swaps of the panels from j1 + 2nb on, for the columns of panel j1 (each column once, its swaps in order)
        _LU_DEFER[] && _timed(times, :swaps) do
            for j1 in 1:nb:k
                j1 + 2nb <= k && _swaprows!(A, ipiv, j1 + 2nb:k, j1:min(j1 + nb - 1, k))
            end
        end
    finally
        pend[] && _sme_wait!()                                # before the arrays are freed (also on error)
    end
    info
end

"Candidate rows of column c: A[i, c] −= Σ_{p ∈ pa:s1−1} L[i,p] U[p,c] (U[p, c] at physical row prow[p])."
function _lu_bad_col!(A::AbstractMatrix{T}, prow, pos, c, pa, s1, j1, m) where {T}
    _par_rows(j1:m, s1 - pa) do rows
        acc = _lu_acc(A)
        for i in rows
            pos[i] >= s1 || continue
            if T === BigFloat
                mpfr_set!(acc, zero(BigFloat))
                for p in pa:s1-1; mpfr_fma!(acc, A[i, p], A[prow[p], c], acc); end
                x = A[i, c]; mpfr_sub!(x, x, acc)
            else
                s = zero(T)
                for p in pa:s1-1; s += A[i, p] * A[prow[p], c]; end
                A[i, c] -= s
            end
        end
    end
    nothing
end
