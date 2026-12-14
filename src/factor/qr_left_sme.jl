# Left-looking Householder QR whose products keep residues, with SME int16 products (`qr_ozaki!(A; method=:left)`),
# built from the parts of the residue LU (lu_left_sme.jl: `_ResStore`, `_lj_pack!`, the SME batches).
#
# The blocked `qr_ozaki!` is right-looking: each panel applies its block reflector to the whole trailing matrix C with
# Ozaki products (W = VᵀC, C −= V W), so the residues of C are made again for every panel, and the products have K = nb or
# outputs of nb rows (their rate is limited by the conversions, docs/design/factor_theory.md). Here the reflectors of all
# earlier panels are kept as one compact WY pair Q = I − V T Vᵀ (V m×j unit lower trapezoidal, T j×j upper triangular),
# with the residues of V and T kept as Int16 in the packed layout of the SME kernel, and a panel p (columns j+1:j+w, still
# the original columns of A) gets all earlier reflectors at once:
#   X = Vᵀ A_p          (A = columns of V, B = columns of A_p; inner index: rows; column c of V is zero above row c),
#   Y = Tᵀ X            (A = columns of T, B = columns of X; inner index: rows of T, column c of T is zero below row c),
#   A_p −= V Y          (A = rows of V, B = columns of Y; inner index: columns of V, row i of V is zero after column i),
# each a residue product with exact sums, reconstructed once (X and Y are j×w; A_p is updated in one rounding per
# element). The panel is then factored (`_qr_panel!`: R, V_p, T_p; Float64x2 by `_geqrt3!` at once, wider types in
# sub-panels of 16 columns that get the panel's earlier reflectors by the same residue products, so that only the narrow
# `_geqrt3!` calls run in extended precision), and T grows by
#   S = Vᵀ V_p          (inner index: rows j+1:m, where V_p is not zero),
#   Z = T S             (A = rows of T, B = columns of S; row r of T is zero before column r),
#   T₁₂ = −Z T_p        (j×w times the upper triangle of T_p, `_qr_trmm_sub!`).
# Y does not wait for T₁₂: with the columns 1:a before panel p − 1 and those of panel p − 1,
#   Y = [T_oldᵀ X_old; T_{p−1}ᵀ (X_new − Sᵀ Y_old)]
# (the block form of T₁₂ = −T_old S T_{p−1}), which needs only S. The background batches run in pieces of `_QR_CHUNK`
# jobs and let the panel's batches go first (then the update of the next panel and S, then Z, then the lookahead below).
# The products X, Y_old and V Y run in two parts of rows, the first part reconstructed while the second runs on the SME
# unit. The task that makes T (S, Z, T₁₂, the residues of T) need not end with its step: its block column of T goes
# first to the Y_old of the next step's update, so that task and the next T task wait for it there, and it runs on while
# the next panel starts. The last two steps make only S (no later update uses their block columns of T). X = Vᵀ A needs only V and the columns of A as they were, so X is made ahead (the lookahead, a fourth task, on
# the SME unit only when no other batch waits): the residues of A's columns are made once (from step 1 into step 2 on
# half the threads, panel 3's columns first, so that the first panel keeps the cores), and at step p the
# rows of panel p − 1 of X are made for all the columns from panel p + 2 on, one product V_{p−1}ᵀ A (as in a blocked
# update, but on the original A), kept transposed in extended precision (XT). The update of panel p + 1 at step p
# only adds the rows of panel p − 1 (the lookahead of step p does the columns after it). The steps early in the
# factorization, whose panels are long and whose SME products are short, so do the X products of the late steps.
# Multiply-adds per prime with the zeros of V and T skipped (by blocks of 256 vectors): X M³/3, Y M³/6, V Y M³/3, S M³/6,
# Z M³/6, about 7/6 M³ in all for a square matrix, all with long inner products; the conversions are O(M²): every
# element of V, T, X, Y, S and Z gets its residues once, and A's columns once.
#
# Scales. The residues are N = round(x·2^{B−e}) with one scale e per vector (B = bits + ⌈log2 m⌉ + 8):
#   - V: |V| ≤ 1 (v = x/(α − β) with |α − β| ≥ ‖x‖, `_larfg!`), so every row and column of V has the scale 1. The errors
#     of the products with V are then normwise (about u per entry of V times the other factor), as the backward error
#     of Householder QR is anyway (columnwise normwise).
#   - columns of A_p, X, Y, S and T: the scale of their largest entry (they are complete when their residues are made).
#   - rows of T: a row r gets entries in every later panel, so its scale is fixed when the row starts (largest entry
#     of the row in its own diagonal block T_p, which holds τ_r ≤ 2) plus `_QR_THEAD` = 8 bits; with 8 + ⌈log2 m⌉ spare bits
#     in B the products stay accurate to about u·2^e. A later entry above the scale (not seen on test matrices) makes the
#     row's scale larger, and its residues are made again from T (kept in extended precision).
#
# Memory (pages count once written; calloc memory): the residues of V by columns and those of A's columns as they were
# share one store (column c holds A's residues until its panel is factored, then V's; from step p on no product reads
# the rows above panel p − 2, and their pages go back to the system, `_qr_release!`), residues of V by rows (about
# m k − k²/2) and of T by columns and by rows (k²/2 each; the rows go back after the last Z), times the number of primes
# (17 for Float64x2, 30 for Float64x4 at m = 2000) times 2 bytes; T and X from the lookahead share one k×k matrix in
# extended precision (T on and above the diagonal, XT below it, whose rows of finished updates go back too). The peak,
# at the end: about (2mk − k²/2)·primes·2 bytes, k² elements and the products' sums (`_qr_left_bytes`).

const _QR_THEAD = 8             # bits of the row scales of T above the largest entry of the row's diagonal block
const _QR_KRES = 256            # longest inner range whose residues one task makes at once

"The upper triangle of T (zero below the diagonal, never read there): by rows W[r, c] = T[r, c], or by columns (`tr`) W[c, r] = T[r, c]."
struct _QrU{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    T::M; z::T; tr::Bool
end
Base.size(W::_QrU) = size(W.T)
@inline function Base.getindex(W::_QrU, i::Int, k::Int)
    r, c = W.tr ? (k, i) : (i, k)
    @inbounds r <= c ? W.T[r, c] : W.z
end

mutable struct _QrLeft
    cp::_CrtParams
    Vc::_ResStore                       # columns of V (inner index: row)
    Vr::_ResStore                       # rows of V (inner index: column)
    Tc::_ResStore                       # columns of T (inner index: row)
    Tr::_ResStore                       # rows of T (inner index: column)
    W::_ResStore                        # the B operand of a product: columns of A_p, X, Y or S (inner index: row)
    W2::_ResStore                       # the columns of the next panel after the update by the earlier panels
    Bp::Vector{Vector{Int16}}           # packed B panels per prime
    G::Array{Int64,3}                   # sums G[v, q, m]: A vector v, B vector q
    jobs::Vector{_SmeJob}
    tmps::Vector{_CrtTmp}
    # the same for the products that make T (S and Z, a second background task; Tc and Tr share its residue scratch)
    Ws::_ResStore
    Bps::Vector{Vector{Int16}}
    Gs::Array{Int64,3}
    jobs_s::Vector{_SmeJob}
    tmps_s::Vector{_CrtTmp}
    # the panel's own products (main task, `_qr_panel!`): residues of the panel's columns and of Y, scratch
    WP::_ResStore
    WY::_ResStore
    Bpp::Vector{Vector{Int16}}
    Gp::Array{Int64,3}
    jobs_p::Vector{_SmeJob}
    tmps_p::Vector{_CrtTmp}
    rts_p::Vector{_ResTmp}
    lv::Vector{Threads.Atomic{Int}}     # SME batches waiting or running, by priority level (`_qr_run!`)
    gate::Threads.Condition             # notified when a count of lv returns to 0
    # the lookahead of X (a fourth task, lowest priority on the SME unit): residues of A's columns as they were (vectors:
    # columns, inner index: rows), V_{p−1} packed, sums G[column of A, column of V]
    WA::_ResStore
    BpA::Vector{Vector{Int16}}
    GA::Array{Int64,3}
    jobsA::Vector{_SmeJob}
    tmpsA::Vector{_CrtTmp}
    rtsA::Vector{_ResTmp}
end

function _QrLeft(bits::Int, nb::Int, m::Int, k::Int)
    has_sme() || throw(ArgumentError("SME residue products are not available (see has_sme)"))   # also loads the kernel
    m < 2^22 || throw(ArgumentError("matrix too large for the SME path"))         # |Σ| < m·2^30 < 2^53 (`_umod`)
    cp = _crt_params(bits, m; pbits=16); nm = length(cp.p); nt = Threads.nthreads()
    nbp = _SME_NR * cld(nb, _SME_NR)
    Bp = [_calloc_array(Int16, nbp * 4(cld(m, 4) + 1)) for _ in 1:nm]
    rts = [_ResTmp(cp, _QR_KRES) for _ in 1:nt]
    # capacities (groups of 4 inner indices) of a block whose last tile is t: a row of V or a column of T made with
    # its panel holds inner indices up to the panel's end (≤ its own index + nb − 1)
    Vc = _ResStore(cp, k, t -> cld(m, 4), Bp, rts; alloc=_mmap_array)          # (pages mapped anew: `_qr_release!`)
    Vr = _ResStore(cp, m, t -> cld(min(k, _SME_MR * t + nb), 4), Bp, rts)
    rts_s = [_ResTmp(cp, _QR_KRES) for _ in 1:nt]
    Bps = [_calloc_array(Int16, nbp * 4(cld(m, 4) + 1)) for _ in 1:nm]       # also V_p (inner rows) for S
    Tc = _ResStore(cp, k, t -> cld(min(k, _SME_MR * t + nb), 4), Bps, rts_s)
    Tr = _ResStore(cp, k, t -> cld(k, 4), Bps, rts_s; alloc=_mmap_array)
    W = _ResStore(cp, nb, t -> cld(m, 4), Bp, rts)
    W2 = _ResStore(cp, nb, t -> cld(m, 4), Bp, rts)
    Ws = _ResStore(cp, nb, t -> cld(k, 4), Bps, rts_s)
    G = _calloc_array(Int64, _SME_MR * cld(m, _SME_MR) + _SME_MR, nbp, nm)
    Gs = _calloc_array(Int64, _SME_MR * cld(k, _SME_MR) + _SME_MR, nbp, nm)
    rts_p = [_ResTmp(cp, _QR_KRES) for _ in 1:nt]
    Bpp = [_calloc_array(Int16, _SME_NR * 4(cld(m, 4) + 1)) for _ in 1:nm]
    WP = _ResStore(cp, nb, t -> cld(m, 4), Bpp, rts_p)
    WY = _ResStore(cp, _SME_NR, t -> cld(k, 4), Bpp, rts_p)
    Gp = _calloc_array(Int64, _SME_MR * cld(m, _SME_MR) + _SME_MR, _SME_NR, nm)
    ntA = max(1, nt ÷ 2)                                      # (the lookahead's reconstruction: half the threads)
    rtsA = [_ResTmp(cp, _QR_KRES) for _ in 1:nt]
    BpA = [_mmap_array(Int16, nbp * 4(cld(m, 4) + 1)) for _ in 1:nm]
    WA = _ResStore(cp, Vc.LB, Vc.cap, BpA, rtsA)              # (the same blocks as Vc: column c holds A's residues until
                                                              # its panel, then V's; see `_qr_left_loop!`)
    GA = _mmap_array(Int64, _SME_MR * cld(k, _SME_MR) + _SME_MR, nbp, nm)
    _QrLeft(cp, Vc, Vr, Tc, Tr, W, W2, Bp, G, _SmeJob[], [_CrtTmp(cp, bits) for _ in 1:nt],
            Ws, Bps, Gs, _SmeJob[], [_CrtTmp(cp, bits) for _ in 1:nt],
            WP, WY, Bpp, Gp, _SmeJob[], [_CrtTmp(cp, bits) for _ in 1:nt], rts_p, [Threads.Atomic{Int}(0) for _ in 1:4], Threads.Condition(), WA, BpA, GA, _SmeJob[], [_CrtTmp(cp, bits) for _ in 1:ntA], rtsA)
end

function _free!(qk::_QrLeft)
    for st in (qk.Vc, qk.Vr, qk.Tc, qk.Tr, qk.W, qk.W2, qk.Ws, qk.WP, qk.WY); foreach(_free_array!, st.LB); empty!(st.LB); end
    foreach(_free_array!, qk.Bpp); empty!(qk.Bpp); _free_array!(qk.Gp); empty!(qk.jobs_p)
    empty!(qk.WA.LB)                                          # (Vc's blocks, freed above)
    foreach(_free_array!, qk.BpA); empty!(qk.BpA); _free_array!(qk.GA); empty!(qk.jobsA)
    foreach(_free_array!, qk.Bp); empty!(qk.Bp); _free_array!(qk.G); empty!(qk.jobs)
    foreach(_free_array!, qk.Bps); empty!(qk.Bps); _free_array!(qk.Gs); empty!(qk.jobs_s)
    nothing
end

"Check that the blocks of the vectors vs of st hold the inner indices up to kb (the residue writers do not check)."
function _qr_capchk(st::_ResStore, vs::UnitRange{Int}, kb::Int)
    for β in (first(vs) - 1) ÷ (_SME_MR * _SL_TILES) + 1:(last(vs) - 1) ÷ (_SME_MR * _SL_TILES) + 1
        4st.cap[β] >= kb || error("internal error: residue store too small ($β, $(st.cap[β]), $kb)")
    end
end

"""
Residues of M[v, p] for the vectors v ∈ vs and inner indices p ∈ ka:kb with the fixed scales e[v], into st (as
`_sl_res!`); the work is split among the threads by groups of vectors and pieces of at most `_QR_KRES` inner indices.
"""
function _qr_res!(st::_ResStore, M::AbstractMatrix, vs::UnitRange{Int}, ka::Int, kb::Int, e::AbstractVector{Int};
                 rts::Vector{_ResTmp}=st.rts)
    (isempty(vs) || kb < ka) && return nothing
    _qr_capchk(st, vs, kb)
    nk = cld(kb - ka + 1, _QR_KRES); kc = cld(kb - ka + 1, nk)        # inner pieces
    nt = length(rts); nv = length(vs)
    vc = 8cld(cld(nv, max(1, cld(4nt, nk))), 8)                     # vectors per item: about 4 items per thread
    items = [(v1, k1) for v1 in first(vs):vc:last(vs) for k1 in ka:kc:kb]
    v = Val(eltype(M) <: MultiFloat)
    if length(items) == 1
        _sl_res_rows!(st, M, vs, ka, kb - ka + 1, e, rts[1], v)
        return nothing
    end
    if _qr_seq()                                                   # one thread: the same items in order, no tasks
        for (v1, k1) in items
            _sl_res_rows!(st, M, v1:min(v1 + vc - 1, last(vs)), k1, min(kc, kb - k1 + 1), e, rts[1], v)
        end
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for slot in 1:min(nt, length(items))
        Threads.@spawn begin
            rt = rts[slot]
            while (q = Threads.atomic_add!(next, 1)) <= length(items)
                v1, k1 = items[q]
                _sl_res_rows!(st, M, v1:min(v1 + vc - 1, last(vs)), k1, min(kc, kb - k1 + 1), e, rt, v)
            end
        end
    end
    nothing
end

"e[v] = scale of M[v, 1:K] (`_row_scales!` + off), 0 for zero vectors (their residues are zero for any scale)."
function _qr_scales!(e::AbstractVector{Int}, M::AbstractMatrix, vs::UnitRange{Int}, K::Int, off::Int)
    isempty(vs) && return e
    K == 0 && (e[vs] .= 0; return e)
    _row_scales!(e, (v, p) -> @inbounds(M[v, p]), vs, K, off)
    for v in vs; e[v] == typemin(Int) && (e[v] = 0); end
    e
end

"""
Append to jobs the SME jobs for G[v, q] = Σ_p a(v, p) b(q, p) over the groups g0:g0+kg−1 of inner indices (B packed into
Bp, np panels of 16 vectors from the first), a = the vectors vs:ve of As (whole tiles; G row = vector). With `tri` the
vectors of As are zero before their own index (columns of V, rows of T), and a block of tiles starts at its first
vector's group. Overwrites G.
"""
function _qr_push!(jobs::Vector{_SmeJob}, As::_ResStore, Bp::Vector{Vector{Int16}}, g0::Int, kg::Int, np::Int, G::Array{Int64,3},
                   vs::Int, ve::Int, tri::Bool)
    nm = length(As.cp.p); ldg = size(G, 1); nc = size(G, 2)
    t1 = (vs - 1) ÷ _SME_MR; t2 = (ve - 1) ÷ _SME_MR
    for m in 1:nm, β in t1 ÷ _SL_TILES + 1:t2 ÷ _SL_TILES + 1
        L = As.LB[β]; nτ = size(L, 2); cap = As.cap[β]
        τ1 = max(t1 - _SL_TILES * (β - 1), 0); τ2 = min(t2 - _SL_TILES * (β - 1), nτ - 1); t = _SL_TILES * (β - 1) + τ1
        ga = tri ? max(g0, (_SME_MR * t) >> 2) : g0
        gb = min(g0 + kg - 1, cap - 1)
        if gb < ga                                            # no inner index in common: zero sums
            for q in 1:_SME_NR*np, i in _SME_MR*t+1:_SME_MR*(t+τ2-τ1+1); G[i, q, m] = 0; end
            continue
        end
        pa = pointer(L) + 2 * (4_SME_MR * cap * (τ1 + nτ * (m - 1)) + 4_SME_MR * ga)
        pc = pointer(G) + 8 * (_SME_MR * t + ldg * nc * (m - 1))
        pb = pointer(Bp[m]) + 2 * 4_SME_NR * (ga - g0)
        push!(jobs, _SmeJob(pc, ldg, pa, 4_SME_MR * cap, pb, 4_SME_NR * kg, τ2 - τ1 + 1, np, gb - ga + 1, 0))
    end
    jobs
end

"D[v, q] −= G[v, q]·2^{e[v] + f[q] − 2B} for v ∈ vs, q ∈ 1:w (one rounding per element), split among the threads."
function _qr_recon!(D::AbstractMatrix, G::Array{Int64,3}, vs::UnitRange{Int}, w::Int, e::AbstractVector{Int},
                    f::AbstractVector{Int}, cp::_CrtParams, tmps::Vector{_CrtTmp})
    nb64 = cld(length(vs), _CRT_RB); nj = nb64 * w
    nj <= 0 && return nothing
    if _qr_seq()                                                     # one thread: the same blocks in order, no tasks
        for q in 1:nj                                                # (no `tmp` here: the tasks below assign their own)
            c = (q - 1) ÷ nb64 + 1; v1 = first(vs) + _CRT_RB * ((q - 1) % nb64); v2 = min(v1 + _CRT_RB - 1, last(vs))
            _crt_sub_block!(D, v1 - 1, c, v2 - v1 + 1, view(e, v1:v2), f[c], cp, tmps[1], view(G, v1:v2, c, :))
        end
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    @sync for slot in 1:min(length(tmps), nj)
        Threads.@spawn begin
            tmp = tmps[slot]
            while (q = Threads.atomic_add!(next, 1)) <= nj
                c = (q - 1) ÷ nb64 + 1; v1 = first(vs) + _CRT_RB * ((q - 1) % nb64); v2 = min(v1 + _CRT_RB - 1, last(vs))
                _crt_sub_block!(D, v1 - 1, c, v2 - v1 + 1, view(e, v1:v2), f[c], cp, tmp, view(G, v1:v2, c, :))
            end
        end
    end
    nothing
end

"""
Give the inner indices 4·g0 … 4·g − 1 (rows of V and of A's columns: groups g0:g−1) of every vector of `st` back to the
system: their whole pages in each (tile, prime) segment are mapped anew (fresh zero pages, `mmap` with MAP_FIXED), so they
leave the resident memory. Only for rows that no product reads any more (macOS; elsewhere nothing is done).
"""
function _qr_release!(st::_ResStore, g::Int, g0::Int)
    Sys.isapple() || return nothing
    pg = Int(ccall(:getpagesize, Cint, ()))
    for (β, L) in enumerate(st.LB)
        seg = 256 * st.cap[β]; base = Int(UInt(pointer(L))); gb = min(g, st.cap[β])
        for sgm in 0:size(L, 2) * size(L, 3) - 1                 # segments (tile, prime): 4·32 Int16 per group
            a = base + sgm * seg
            _qr_unmap!(max(a, fld(a + 256g0, pg) * pg), a + 256gb, pg)
        end
    end
    nothing
end

"Map fresh zero pages over the whole pages in the bytes [lo, hi) (`_qr_release!`). Only in arrays from `_mmap_array`."
@inline function _qr_unmap!(lo::Int, hi::Int, pg::Int)
    lo = cld(lo, pg) * pg; hi = fld(hi, pg) * pg
    if hi > lo                                                # PROT_READ|WRITE, MAP_FIXED|MAP_ANON|MAP_PRIVATE (macOS)
        r = ccall(:mmap, Ptr{Cvoid}, (Ptr{Cvoid}, Csize_t, Cint, Cint, Cint, Int64), Ptr{Cvoid}(lo), hi - lo,
                  3, 0x0010 | 0x1000 | 0x0002, -1, 0)
        r == Ptr{Cvoid}(lo) || error("mmap (MAP_FIXED) failed: ", Libc.strerror(Libc.errno()))
    end
    nothing
end

"The same for all of the arrays `As` (no longer used; freed with the rest at the end)."
function _qr_release_all!(As)
    Sys.isapple() || return nothing
    pg = Int(ccall(:getpagesize, Cint, ()))
    for L in As; a = Int(UInt(pointer(L))); _qr_unmap!(a, a + sizeof(L), pg); end
    nothing
end

"""
The same for the rows r + 1 : rd − 1 below the diagonal of the columns r of X (calloc memory, isbits elements), which
were r + 1 : rd0 − 1 at the call before.
"""
function _qr_release!(X::Matrix, rd::Int, rd0::Int)
    Sys.isapple() || return nothing
    pg = Int(ccall(:getpagesize, Cint, ())); k = size(X, 1); el = sizeof(eltype(X)); base = Int(UInt(pointer(X)))
    for r in 1:min(rd - 2, size(X, 2))
        a = base + (r - 1) * k * el
        _qr_unmap!(max(a + r * el, fld(a + (max(rd0, r + 1) - 1) * el, pg) * pg), a + (rd - 1) * el, pg)
    end
    nothing
end

"Set X[1:r, 1:w] (or X[rows, 1:w]) to zero in place (BigFloat elements keep their objects)."
_qr_zero!(X::AbstractMatrix{T}, r::Int, w::Int, z::T) where {T} = _qr_zero!(X, 1:r, w, z)

function _qr_zero!(X::AbstractMatrix{T}, rows::UnitRange{Int}, w::Int, z::T) where {T}
    if T === BigFloat
        Threads.@threads for q in 1:w
            for i in rows; mpfr_set!(X[i, q], z); end
        end
    else
        fill!(view(X, rows, 1:w), z)
    end
    nothing
end

"""
The left-looking residue QR (see the top of this file; `qr_ozaki!(A; method=:left)`), A m×n with m ≥ n: A is
overwritten as by the blocked `qr_ozaki!` (R in the upper triangle, V below it) and the triangular factors of the
blocks of nb columns are written into Tm (nb × n).

Order. While the CPU threads factor panel p (`_qr_panel!`), two background tasks run: one finishes T for the previous
panel's reflectors (S, Z, T₁₂ and the residues of T), the other applies all reflectors before panel p to the next panel
p+1 (X, then Y once T is finished, A_{p+1} −= V Y; then the residues of A_{p+1}'s rows j+1:m). Their SME batches
alternate with their reconstructions and with each other (one task's CPU work runs while the other's batch runs;
Float64x2 at M = 2000: 0.585 s with everything in order, 0.503 s with one background task, 0.466 s with two). After the panel, the next panel gets panel p's reflectors alone
(X = V_pᵀ A_{p+1} with inner rows j+1:m, Y = T_pᵀ X in extended precision, A_{p+1} −= V_p Y in two parts of rows, the
first reconstructed while the second runs) before it is factored.
The SME batches take `_SME_RUNLOCK` one at a time, so the Ozaki products inside `_geqrt3!` can use the SME unit too.
With one thread (`_qr_seq()` and `_QR_FUSE[]`) nothing overlaps, and the steps run in order without tasks: after panel p,
T's block column p, then panel p + 1 gets the reflectors of panels 1:p at once (X = Vᵀ A as it was, Y = Tᵀ X, A_{p+1} −= V Y;
one product and one reconstruction each), without the residues of the panel after the earlier panels and without its
second reconstruction (other roundings than the tasks' path, the same errors; design/t1_qr.md, 21:02).

`times` receives, in seconds: `:panel` (`_qr_panel!`, with its parts `:panel_geqrt`, `:panel_res`, `:panel_recon`,
`:panel_sme` (waiting for and running its SME batches)), `:wait_bg` (waiting for the background tasks after the panel),
`:next` (the update of the next panel by panel p's reflectors; in the path in order, by all earlier panels), and, summed over the background tasks (keys `bg_…`):
`:bg_residues`, `:bg_scales`, `:bg_pack`, `:bg_reconstruction`, `:bg_products` (waiting for their SME batches), `:bg_t12`
(T₁₂ = −Z T_p), `:bg_wait_s` (Y waiting for the residues of S), `:bg_wait_t` (Y_old waiting for the T task of the step
before), `:bg_wait_tprev` (a T task waiting for the one before), `:bg_wait_res` (step 2 waiting for the residues of
panel 3's columns), `:bg_wait_rec` (waiting for the reconstruction of a part), `:bg_xcopy` (X from the lookahead), the
lookahead's `:la_residues` (A's columns, steps 1 and 2), `:la_wait_residues`, `:la_pack`, `:la_products`,
`:la_reconstruction`, `:wait_t_last` (the end waiting for the last T task), and the SME batch durations `:sme_x`, `:sme_y`, `:sme_sy`, `:sme_vy`, `:sme_s`,
`:sme_z`, `:sme_next`, `:sme_la`, `:sme_px`, `:sme_pvy`, `:sme_ps` (the panel's).
"""
function _qr_left_sme!(A::AbstractMatrix{T}, Tm::AbstractMatrix{T}; nb::Int=_QR_NB, times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    m, n = size(A)
    m >= n || throw(ArgumentError("method=:left needs m ≥ n"))
    n == 0 && return Tm
    qk = _QrLeft(_nbits(A), nb, m, n)
    try
        _with_blas_threads(1) do
            _sl_low_qos(A, length(qk.cp.p) * 7 / 6 * Float64(m) * n * n) ?
                _with_low_qos(() -> _qr_left_loop!(A, Tm, qk, nb, times)) : _qr_left_loop!(A, Tm, qk, nb, times)
        end
    finally
        _free!(qk)
    end
    Tm
end

"Run the SME jobs (taking `_SME_RUNLOCK` for this batch) and add the batch's duration to times[key]."
function _qr_run!(jobs::Vector{_SmeJob}, times, key::Symbol)
    isempty(jobs) && return nothing
    dt = lock(_SME_RUNLOCK) do
        GC.@preserve jobs (_sme_start!(jobs); _sme_wait!())
    end
    _sme_add!(times, key, dt)
    nothing
end

const _QR_RELN = Ref(16)  # times the pages of rows no product reads go back, per m rows of progress (0: never; tests)
const _QR_PARTS = 2             # parts of a background product whose reconstruction overlaps the next part's SME batch
const _QR_CHUNK = 8  # SME jobs per piece of a background batch (the panel's batches go in between)
# MultiFloat: the products in `_geqrt3!` of the panels split as with `_CHUNK_HELP[]` (false: as elsewhere; A/B, tests).
# 2026-12-12 22:39 (M6, 4 threads, load 5–6, sleeping wait `_HELP_WAIT[] = 2`): `qr!` M = 1000 / 2000 x2 1.09 / 1.08,
# x4 1.04 / 1.03 times as fast, its `_geqrt3!` 1.2–1.7 times; spinning instead 0.92–1.06. Again at 22:44 (load 11–12):
# x2 1.01 / 0.91, x4 1.17 / 1.32. BigFloat stays off (0.93 and 0.99, its panels have the team). One thread: unchanged.
# Quiet, 23:00 (load 2–3, alternating, 3 each): `qr!` M = 1000 / 2000 x2 0.892 / 0.947, x4 0.968 / 0.944 the time.
const _PANEL_HELP = Ref(true)
const _QR_SEQ = Ref(false)  # true: run as with one thread (tests: the same bits as with the tasks)
const _QR_LATE_A = Ref(0.0)  # seconds task 4 (`residuesA!`) sleeps before it starts (tests: a late task 4)
const _QR_LATE_T = Ref(0.0)  # seconds task 1 (`bgT!`) sleeps before it starts (tests: a late task 1)
const _QR_LATE_REL = Ref(0.0)  # seconds the task of `_qr_release!` sleeps before it starts (tests: a late release)
"One Julia thread (or `_QR_SEQ[]`): the residues and reconstructions run in order on the calling task, the background
batches in one piece, and the reconstruction of a part right after its SME batch (nothing overlaps with one thread)."
_qr_seq() = Threads.nthreads() == 1 || _QR_SEQ[]
const _QR_FUSE = Ref(true)  # with `_qr_seq()`: the next panel gets all earlier panels at once (false: as with the tasks; tests)

"""
`_qr_run!` by priority `level` (1 the panel, 2 the update of the next panel and S, 3 Z, 4 the lookahead):
a batch counts itself in `lv[level]` while it waits and runs; a batch of level > 1 runs in pieces of `_QR_CHUNK` jobs and,
before each piece, waits (parked) while a batch of a smaller level is counted. The SME unit runs one piece at a time,
so a waiting batch of a higher priority starts after at most one piece.
"""
function _qr_run!(jobs::Vector{_SmeJob}, times, key::Symbol, lv::Vector{Threads.Atomic{Int}}, gate::Threads.Condition,
                  level::Int)
    isempty(jobs) && return nothing
    Threads.atomic_add!(lv[level], 1)
    try
        level == 1 && return _qr_run!(jobs, times, key)
        busy() = any(i -> lv[i][] > 0, 1:level-1)
        nj = length(jobs); dt = 0.0; use_e = Int32(_sme_use_e())
        ch = _qr_seq() ? nj : _QR_CHUNK                       # (one thread: no panel batch can come in between)
        for r1 in 1:ch:nj
            busy() && lock(gate) do                           # (parked, not spinning: the SME driver threads need the cores)
                while busy(); wait(gate); end
            end
            n = min(ch, nj - r1 + 1)
            dt += lock(_SME_RUNLOCK) do
                GC.@preserve jobs begin
                    rc = ccall(_SME_START[], Int32, (Ptr{_SmeJob}, Int64, Int32, Int32), pointer(jobs, r1), n, Int32(1), use_e)
                    rc == 0 || error("SME worker threads could not be started")
                    _sme_wait!()
                end
            end
        end
        _sme_add!(times, key, dt)
    finally
        Threads.atomic_sub!(lv[level], 1) == 1 && lock(() -> notify(gate), gate)
    end
    nothing
end

"""
C −= Z · triu(Tp) (Tp square; only its upper triangle is read): half the multiply-adds of the dense product. Float64x2
on the CPU threads (rows split among them); wider types, whose CPU arithmetic is 10 or more times slower, use the dense
`_gemm!` (Ozaki products) with the triangle's zeros. Float64x2 at M = 2000: 0.023 s in all (dense `_gemm!` 0.032 s);
Float64x4: 0.217 s on the CPU threads, 0.229 s with the off-diagonal halves to `_gemm!`, 0.067 s dense.
"""
function _qr_trmm_sub!(C::AbstractMatrix{T}, Z::AbstractMatrix{T}, Tp::AbstractMatrix{T}) where {T}
    n = size(Tp, 1); M1 = size(C, 1)
    if T <: MultiFloat{Float64,2}
        f(rows) = _qr_trmm_rows!(view(C, rows, :), view(Z, rows, :), Tp)
        M1 * n * n >= 2_MIN_WORK && M1 >= 2Threads.nthreads() ? _foreach_chunk(f, 1:M1) : f(1:M1)
    else
        _gemm!(C, Z, _triu_copy(Tp); sub=true)
    end
    C
end

function _qr_trmm_rows!(C::AbstractMatrix{T}, Z::AbstractMatrix{T}, Tp::AbstractMatrix{T}) where {T}
    @inbounds for j in axes(Tp, 2), k in 1:j
        b = -Tp[k, j]
        for i in axes(Z, 1); C[i, j] += Z[i, k] * b; end
    end
end

function _qr_trmm_rows!(C::AbstractMatrix{BigFloat}, Z::AbstractMatrix{BigFloat}, Tp::AbstractMatrix{BigFloat})
    b = BigFloat(; precision=_prec(C))
    @inbounds for j in axes(Tp, 2), k in 1:j
        mpfr_neg!(b, Tp[k, j])
        for i in axes(Z, 1); c = C[i, j]; mpfr_fma!(c, Z[i, k], b, c); end
    end
end

const _QR_SW = Ref(16)          # columns of a sub-panel of `_qr_panel!` (types whose panel is product-bound)

"Columns of a sub-panel of `_qr_panel!` for element type T (`nb`: the whole panel at once)."
_qr_sw(::Type{MultiFloat{Float64,N}}, nb::Int) where {N} = N <= 2 ? nb : min(_QR_SW[], _SME_NR, nb)
_qr_sw(::Type, nb::Int) = min(_QR_SW[], _SME_NR, nb)

"""
Factor the panel j1:j2 (rows j1:m) of the left-looking QR, T_p into Tb, left-looking over sub-panels of `_QR_SW`
columns: sub-panel s gets the reflectors of the panel's earlier columns j1:s1−1 by SME residue products (X = V_<ᵀ A_s
from the residues of the panel's columns made at its start, Y = T_<ᵀ X, A_s −= V_< Y), is factored by `_geqrt3!`
(R, V_s, T_s), and T_p grows by T₁₂ = −T_< (V_<ᵀ V_s) T_s. The residues of V_s by columns and by rows are made as each
sub-panel is done (they serve the products of the later sub-panels and of the next panels). Only the narrow
`_geqrt3!` calls do arithmetic in extended precision over the panel's height: about 4/9 of its multiply-adds at 64
columns, and they are the cheap ones (inner lengths below 16).
"""
function _qr_panel!(A::AbstractMatrix{T}, Tb::AbstractMatrix{T}, qk::_QrLeft, j1::Int, j2::Int, bufs, z::T, one_::T,
                    times) where {T}
    m = size(A, 1); j = j1 - 1; w = j2 - j1 + 1; cp = qk.cp; sw = _qr_sw(T, w)
    Xp, Yp, Sp, Zp, fP, fY, eV, gws = bufs
    rts = qk.rts_p; G = qk.Gp; Bp = qk.Bpp; jobs = qk.jobs_p; tmps = qk.tmps_p
    Ap = view(A, :, j1:j2)
    if w > sw                                                 # the residues of the panel's columns after the first sub-panel
        _timed(times, :panel_res) do
            _qr_scales!(fP, view(_QrCols(Ap), :, j1:m), sw+1:w, m - j, 0)
            _qr_res!(qk.WP, _QrCols(Ap), sw+1:w, j1, m, fP; rts)
        end
    end
    run!(key) = _timed(times, :panel_sme) do; _qr_run!(jobs, times, key, qk.lv, qk.gate, 1); end
    recon!(D, vs, ws, e, f) = _timed(times, :panel_recon) do; _qr_recon!(D, G, vs, ws, e, f, cp, tmps); end
    for s1 in j1:sw:j2
        s2 = min(s1 + sw - 1, j2); ws = s2 - s1 + 1; o = s1 - j1; lo = j1:s1-1
        if o > 0
            # X = V_<ᵀ A_s (rows j1:s1−1 of G and Xp; Xp = −X)
            g0, kg = _lj_pack!(qk.WP, Bp, o + 1, o + ws, j1, m)
            empty!(jobs); _qr_push!(jobs, qk.Vc, Bp, g0, kg, cld(ws, _SME_NR), G, j1, s1 - 1, true)
            run!(:sme_px)
            _qr_zero!(Xp, lo, ws, z); recon!(Xp, lo, ws, eV, view(fP, o+1:o+ws))
            # Y = T_<ᵀ X, then A_s −= V_< Y (rows j1:m)
            _qr_zero!(Yp, lo, ws, z)
            Tl = view(Tb, 1:o, 1:o)
            gemm_mt!(view(Yp, lo, 1:ws), _triu_t(Tl), view(Xp, lo, 1:ws); sub=true)
            _timed(times, :panel_res) do
                _qr_scales!(fY, view(_QrCols(view(Yp, :, 1:ws)), :, lo), 1:ws, o, 0)
                _qr_res!(qk.WY, _QrCols(view(Yp, :, 1:ws)), 1:ws, j1, s1 - 1, fY; rts)
            end
            g0, kg = _lj_pack!(qk.WY, Bp, 1, ws, j1, s1 - 1)
            empty!(jobs); _qr_push!(jobs, qk.Vr, Bp, g0, kg, cld(ws, _SME_NR), G, j1, m, false)
            run!(:sme_pvy)
            recon!(view(A, :, s1:s2), j1:m, ws, eV, fY)
        end
        _timed(times, :panel_geqrt) do
            help = _PANEL_HELP[] && eltype(A) <: MultiFloat && Threads.nthreads() > 1
            Base.ScopedValues.with(_CHUNK_SCOPE => help) do
                _geqrt3!(view(A, s1:m, s1:s2), view(Tb, o+1:o+ws, o+1:o+ws), gws; leaf=_qr_leaf_left(eltype(A)))
            end
        end
        _timed(times, :panel_res) do                         # V_s by columns and by rows
            _qr_res!(qk.Vc, _QrVc(A, z, one_), s1:s2, j1, m, eV; rts)
            _qr_res!(qk.Vr, _QrVr(A, z, one_), j1:m, s1, s2, eV; rts)
        end
        o > 0 || continue
        # S = V_<ᵀ V_s (Sp = −S), Z = T_< S, T₁₂ = −Z T_s
        g0, kg = _lj_pack!(qk.Vc, Bp, s1, s2, s1, m)
        empty!(jobs); _qr_push!(jobs, qk.Vc, Bp, g0, kg, cld(ws, _SME_NR), G, j1, s1 - 1, true)
        run!(:sme_ps)
        _qr_zero!(Sp, lo, ws, z); recon!(Sp, lo, ws, eV, view(eV, 1:ws))
        _qr_zero!(Zp, 1:o, ws, z)
        gemm_mt!(view(Zp, 1:o, 1:ws), _triu_copy(view(Tb, 1:o, 1:o)), view(Sp, lo, 1:ws); sub=true)
        T12 = view(Tb, 1:o, o+1:o+ws)
        _set_zero!(T12)
        _qr_trmm_sub!(T12, view(Zp, 1:o, 1:ws), view(Tb, o+1:o+ws, o+1:o+ws))
    end
    nothing
end

"D[i, q] = S[q, i] (BigFloat: values set into D's own elements)."
function _qr_copy_t!(D::AbstractMatrix{T}, S::AbstractMatrix{T}) where {T}
    if T === BigFloat
        Threads.@threads for q in axes(D, 2)
            for i in axes(D, 1); mpfr_set!(D[i, q], S[q, i]); end
        end
    else
        @inbounds for q in axes(D, 2), i in axes(D, 1); D[i, q] = S[q, i]; end
    end
    D
end

function _qr_left_loop!(A::AbstractMatrix{T}, Tm::AbstractMatrix{T}, qk::_QrLeft, nb::Int, times) where {T}
    m, k = size(A)
    cp = qk.cp
    z = _lu_zero(A); o = T === BigFloat ? BigFloat(1; precision=_prec(A)) : one(T)
    # T in its upper triangle, XT below it; calloc memory (pages resident once written, the rows of XT that no update
    # reads any more given back by `_qr_release!`) unless BigFloat
    TX = T === BigFloat ? _zeros_like(A, k, k) : _mmap_array(T, k, k)      # (freed at the end, also on error)
    Tf = TX                                                   # T (upper triangle, r ≤ c)
    Xb = _zeros_like(A, k, nb); Yb = _zeros_like(A, k, nb)                   # X, Y
    XT = TX                                                   # XT[c, r] = −X[r, c] = −(Vᵀ A)[r, c] from the lookahead (r < c − nb)
    fAo = zeros(Int, k)                                       # scales of A's columns as they were (residues in qk.WA)
    Sb = _zeros_like(A, k, nb); Zb = _zeros_like(A, k, nb)                   # S, Z
    Eb = _zeros_like(A, nb, nb)                                                # Sᵀ Y_old
    eV = ones(Int, m)                                         # scale of V (|V| ≤ 1 < 2^1)
    fTc = zeros(Int, k); eTr = zeros(Int, k); sc = zeros(Int, k)
    fW = zeros(Int, nb); fWs = zeros(Int, nb)                 # scales of the B vectors (columns of A_p, X, Y; of S)
    fA2 = zeros(Int, nb)                                      # scales of the next panel's columns in W2
    sw = min(_qr_sw(T, nb), _SME_NR)                           # (columns of a sub-panel: at most one B panel)
    pbufs = (_zeros_like(A, k, sw), _zeros_like(A, k, sw), _zeros_like(A, k, sw), _zeros_like(A, nb, sw),
             zeros(Int, nb), zeros(Int, sw), eV, T[])          # the panel's X, Y, S, Z, scales and `_geqrt3!`'s work
                                                                              # vector (`_qr_panel!`)
    np = cld(k, nb); bounds(p) = ((p - 1) * nb + 1, min(p * nb, k))
    tbx = times === nothing ? nothing : empty(times)           # the background tasks' times (merged at the end)
    tbt = times === nothing ? nothing : empty(times)
    tbr = times === nothing ? nothing : empty(times)           # (the reconstructions that overlap task 2's SME batches)
    tba = times === nothing ? nothing : empty(times)           # (the lookahead)
    tbr2 = times === nothing ? nothing : empty(times)          # (the reconstructions that overlap task 1's SME batches)
    evA = Threads.Event()                                     # (the residues of panel 3's columns of A are made)
    # residues of the w columns of M (W[q, p] = M[p, q], p ∈ 1:K) as the B operand (store Ws, packed into Bp, scales f),
    # then G = (vectors 1:ve of As) × B
    function prod!(Ws, Bp, G, jobs, f, tb, As, M, K, w, ve, tri, key, rec=nothing)
        _timed(tb, :bg_scales) do; _qr_scales!(f, _QrCols(M), 1:w, K, 0); end
        _timed(tb, :bg_residues) do; _qr_res!(Ws, _QrCols(M), 1:w, 1, K, f); end
        g0, kg = _timed(() -> _lj_pack!(Ws, Bp, 1, w, 1, K), tb, :bg_pack)
        if rec === nothing
            empty!(jobs); _qr_push!(jobs, As, Bp, g0, kg, cld(w, _SME_NR), G, 1, ve, tri)
            _timed(tb, :bg_products) do; _qr_run!(jobs, tb, key, qk.lv, qk.gate, 2); end
            rec === nothing || rec(1:ve)
        else
            piped!(jobs, tb, As, Bp, g0, kg, cld(w, _SME_NR), G, ve, tri, key, rec, _QR_PARTS)
        end
    end
    # G = (vectors 1:ve of As) × B in P parts of whole tiles: the CPU reconstructs part i (`rec(rows)`, in a task of its
    # own) while the SME unit runs part i + 1
    function piped!(jobs, tb, As, Bp, g0, kg, npb, G, ve, tri, key, rec, P, level=2)
        nt = cld(ve, _SME_MR); P = min(P, nt); t = nothing
        try
            for i in 1:P
                a = _SME_MR * ((i - 1) * nt ÷ P) + 1; b = min(ve, _SME_MR * (i * nt ÷ P))
                empty!(jobs); _qr_push!(jobs, As, Bp, g0, kg, npb, G, a, b, tri)
                _timed(tb, :bg_products) do; _qr_run!(jobs, tb, key, qk.lv, qk.gate, level); end
                t === nothing || _timed(() -> wait(t), tb, :bg_wait_rec)
                _qr_seq() ? rec(a:b) : (t = Threads.@spawn rec(a:b))
            end
        finally
            t === nothing || _timed(() -> wait(t), tb, :bg_wait_rec)
        end
    end

    recon!(tb, D, G, vs, w, e, f, tmps) = _timed(tb, :bg_reconstruction) do; _qr_recon!(D, G, vs, w, e, f, cp, tmps); end
    # background of panel p, task 1: T of the reflectors of panel p − 1 (S, Z, T₁₂ and the residues of T). The residues
    # of S are ready for task 2 when `sready` is notified.
    # `full` (the path in order, `fused`): the whole block column p − 1 of T at every step up to np (its residues serve
    # the update of panel p at step p − 1)
    function bgT!(p, sready, tprev, full=false)
        try
            _QR_LATE_T[] > 0 && Libc.systemsleep(_QR_LATE_T[])
            tprev === nothing || _timed(() -> wait(tprev), tbt, :bg_wait_tprev)   # (the T task of the step before)
            !full && p == np - 1 && _QR_RELN[] > 0 && _qr_release_all!(qk.Tr.LB)  # (Z of step np − 2 was the last use of Tr)
            2 <= p <= np - !full || return nothing            # (S goes to the chain of step p, if there is one)
            local tb = tbt; local G = qk.Gs; local tmps = qk.tmps_s; local jobs = qk.jobs_s
            a1, a2 = bounds(p - 1); w = a2 - a1 + 1; a = a1 - 1; Tb = view(Tm, 1:w, a1:a2)
            for c in a1:a2, r in a1:c; Tf[r, c] = Tb[r - a, c - a]; end
            if a > 0
                g0, kg = _timed(() -> _lj_pack!(qk.Vc, qk.Bps, a1, a2, a1, m), tb, :bg_pack)
                fill!(view(fWs, 1:w), 1); _qr_zero!(Sb, a, w, z)
                piped!(jobs, tb, qk.Vc, qk.Bps, g0, kg, cld(w, _SME_NR), G, a, true, :sme_s,   # G = Vᵀ V_p
                       rs -> recon!(tbr2, Sb, G, rs, w, eV, fWs, tmps), _QR_PARTS, 2)  # Sb = −S
                _timed(tb, :bg_scales) do; _qr_scales!(fWs, _QrCols(view(Sb, 1:a, 1:w)), 1:w, a, 0); end
                _timed(tb, :bg_residues) do; _qr_res!(qk.Ws, _QrCols(view(Sb, 1:a, 1:w)), 1:w, 1, a, fWs); end
                notify(sready)
                full || p <= np - 2 || return nothing         # (T's block column p − 1 goes only to chains of steps > p)
                g0, kg = _timed(() -> _lj_pack!(qk.Ws, qk.Bps, 1, w, 1, a), tb, :bg_pack)
                _qr_zero!(Zb, a, w, z)
                if T === BigFloat
                    pr = _prec(A)
                    for c in a1:a2, r in 1:a; Tf[r, c] = BigFloat(0; precision=pr); end
                end
                # G = T(−S); a part's rows of Zb = T S, then of T₁₂ = −Z T_p, while the SME unit runs the next part
                piped!(jobs, tb, qk.Tr, qk.Bps, g0, kg, cld(w, _SME_NR), G, a, true, :sme_z, rs -> begin
                           recon!(tbr2, Zb, G, rs, w, eTr, fWs, tmps)
                           _timed(tbr2, :bg_t12) do; _qr_trmm_sub!(view(Tf, rs, a1:a2), view(Zb, rs, 1:w), Tb); end
                       end, _QR_PARTS, 3)
            end
            full || p <= np - 2 || return nothing
            # residues of T's new block column: by columns (exact scales) and by rows (rows 1:a keep their scales)
            _timed(tb, :bg_residues) do
                U = _QrU(Tf, z, false); Ut = _QrU(Tf, z, true)
                _qr_scales!(fTc, Ut, a1:a2, a2, 0)
                _qr_res!(qk.Tc, Ut, a1:a2, 1, a2, fTc)
                _qr_scales!(eTr, view(U, :, a1:a2), a1:a2, w, _QR_THEAD)
                if a > 0
                    _qr_scales!(sc, view(U, :, a1:a2), 1:a, w, 0)
                    for r in 1:a
                        sc[r] > eTr[r] || continue                    # an entry above the row's scale: new scale, residues again
                        eTr[r] = sc[r] + _QR_THEAD
                        _qr_res!(qk.Tr, U, r:r, r, a, eTr)
                    end
                end
                _qr_res!(qk.Tr, U, 1:a2, a1, a2, eTr)
            end
        finally
            notify(sready)                                    # (also when there is no S, or on error)
        end
        nothing
    end
    # task 2: panel p + 1 updated by the reflectors before panel p, and its residues (W2). With the columns before panel
    # p − 1 (1:a) and those of panel p − 1 (a+1:j): Y = [T_oldᵀ X_old; T_{p−1}ᵀ (X_new − Sᵀ Y_old)] (the block form of
    # T₁₂ = −T_old S T_{p−1}), so Y does not wait for T₁₂ (task 1), only for the residues of S.
    function bgX!(p, sready, tprev)
        local tb = tbx; local G = qk.G; local tmps = qk.tmps; local Bp = qk.Bp; local jobs = qk.jobs
        j1, j2 = bounds(p); j = j1 - 1
        p < np || return nothing
        n1, n2 = bounds(p + 1); w2 = n2 - n1 + 1; An = view(A, :, n1:n2)
        if j > 0
            # X = Vᵀ A_{p+1} (A_{p+1} as it was): rows 1:a from the lookahead, the rows of panel p − 1 here
            xa = first(bounds(p - 1)) - 1
            xa > 0 && _timed(tb, :bg_xcopy) do; _qr_copy_t!(view(Xb, 1:xa, 1:w2), view(XT, n1:n2, 1:xa)); end
            p == 2 && _timed(() -> wait(evA), tb, :bg_wait_res)
            # (after the wait: task 4 writes fAo; copied before it, a late task 4 left stale scales and panel 3 came out
            # wrong at 4 threads, 2026-12-13 01:06)
            copyto!(fW, 1, fAo, n1, w2)
            g0, kg = _timed(() -> _lj_pack!(qk.WA, Bp, n1, n2, xa + 1, m), tb, :bg_pack)
            _qr_zero!(view(Xb, xa+1:j, :), j - xa, w2, z)
            empty!(jobs); _qr_push!(jobs, qk.Vc, Bp, g0, kg, cld(w2, _SME_NR), G, xa + 1, j, true)
            _timed(tb, :bg_products) do; _qr_run!(jobs, tb, :sme_x, qk.lv, qk.gate, 2); end   # G = V_{p−1}ᵀ A_{p+1}
            recon!(tb, Xb, G, xa+1:j, w2, eV, fW, tmps)                                       # Xb = −X
        end
        if j > 0
            a1, a2 = bounds(p - 1); a = a1 - 1; wp = a2 - a1 + 1; Tq = view(Tm, 1:wp, a1:a2)
            _qr_zero!(Yb, j, w2, z)
            if a > 0
                tprev === nothing || _timed(() -> wait(tprev), tb, :bg_wait_t)        # T up to panel p − 2 (task 1 of step p − 1)
                prod!(qk.W, Bp, G, jobs, fW, tb, qk.Tc, view(Xb, 1:a, 1:w2), a, w2, a, false, :sme_y,   # G = T_oldᵀ(−X_old)
                      rs -> recon!(tbr, Yb, G, rs, w2, fTc, fW, tmps))                       # Yb[1:a] = Y_old
                _timed(tb, :bg_scales) do; _qr_scales!(fW, _QrCols(view(Yb, 1:a, 1:w2)), 1:w2, a, 0); end
                _timed(tb, :bg_residues) do; _qr_res!(qk.W, _QrCols(view(Yb, 1:a, 1:w2)), 1:w2, 1, a, fW); end
                _timed(tb, :bg_wait_s) do; wait(sready); end
                g0, kg = _timed(() -> _lj_pack!(qk.W, Bp, 1, w2, 1, a), tb, :bg_pack)
                empty!(jobs); _qr_push!(jobs, qk.Ws, Bp, g0, kg, cld(w2, _SME_NR), G, 1, wp, false)
                _timed(tb, :bg_products) do; _qr_run!(jobs, tb, :sme_sy, qk.lv, qk.gate, 2); end            # G = (−S)ᵀ Y_old
                _qr_zero!(Eb, wp, w2, z); recon!(tb, Eb, G, 1:wp, w2, fWs, fW, tmps)       # Eb = Sᵀ Y_old
                _addto!(view(Eb, 1:wp, 1:w2), view(Xb, a+1:a+wp, 1:w2), false)             # Sᵀ Y_old − X_new
                # (in place: `Eb[i, q] + Xb[a + i, q]` made new BigFloats at precision(BigFloat), 2026-12-12 13:28)
                gemm_mt!(view(Yb, a1:j, 1:w2), _triu_t(Tq), view(Eb, 1:wp, 1:w2); sub=true)   # Y_new
            else
                gemm_mt!(view(Yb, 1:j, 1:w2), _triu_t(Tq), view(Xb, 1:j, 1:w2); sub=true)    # one earlier panel: Y = T_1ᵀ X
            end
            prod!(qk.W, Bp, G, jobs, fW, tb, qk.Vr, view(Yb, 1:j, 1:w2), j, w2, m, false, :sme_vy,  # G = V Y
                  rs -> recon!(tbr, An, G, rs, w2, eV, fW, tmps))                             # A_{p+1} −= V Y
        end
        _timed(tb, :bg_scales) do; _qr_scales!(fA2, view(_QrCols(An), :, j1:m), 1:w2, m - j, 0); end
        _timed(tb, :bg_residues) do; _qr_res!(qk.W2, _QrCols(An), 1:w2, j1, m, fA2); end
        nothing
    end
    # task 4 at step 1: the residues of A's columns from panel 3 on (as they are before any update)
    function residuesA!()
        local tb = tba; c3, c3e = bounds(3)
        try
            _QR_LATE_A[] > 0 && Libc.systemsleep(_QR_LATE_A[])
            _timed(tb, :la_residues) do
                _qr_scales!(fAo, _QrCols(A), c3:k, m, 0)
                _qr_res!(qk.WA, _QrCols(A), c3:c3e, 1, m, fAo; rts=qk.rtsA)
            end
        finally
            notify(evA)
        end
        _timed(tb, :la_residues) do; _qr_res!(qk.WA, _QrCols(A), c3e+1:k, 1, m, fAo; rts=qk.rtsA[1:max(1, end ÷ 2)]); end
        nothing
    end
    # task 4 at step p ≥ 2: the rows of panel p − 1 of X for the columns from panel p + 2 on, XT[c, a1:a2] =
    # −(V_{p−1}ᵀ A)[:, c] (one SME product: the columns of A as the A operand, V_{p−1} packed as B)
    function lookahead!(p, tA)
        local tb = tba
        tA === nothing || _timed(() -> wait(tA), tb, :la_wait_residues)
        a1, a2 = bounds(p - 1); wv = a2 - a1 + 1; c1 = first(bounds(p + 2))
        g0, kg = _timed(() -> _lj_pack!(qk.Vc, qk.BpA, a1, a2, a1, m), tb, :la_pack)
        empty!(qk.jobsA); _qr_push!(qk.jobsA, qk.WA, qk.BpA, g0, kg, cld(wv, _SME_NR), qk.GA, c1, k, false)
        _timed(tb, :la_products) do; _qr_run!(qk.jobsA, tb, :sme_la, qk.lv, qk.gate, 4); end
        _timed(tb, :la_reconstruction) do
            _qr_recon!(view(XT, :, a1:a2), qk.GA, c1:k, wv, fAo, view(eV, 1:wv), cp, qk.tmpsA)
        end
        p + 3 > np && _QR_RELN[] > 0 && _qr_release_all!((qk.GA, qk.BpA...))   # (the last lookahead)
        nothing
    end
    # the path in order (`fused`), after panel p and `bgT!(p + 1)`: panel p + 1 gets the reflectors of panels 1:p at once,
    # X = Vᵀ A_{p+1} (A_{p+1} as it was: rows 1:xa from the lookahead, the rows of panels p − 1 and p from the residues of
    # A's columns), Y = Tᵀ X, A_{p+1} −= V Y: one product and one reconstruction each
    function fused!(p)
        local tb = tbx; local G = qk.G; local tmps = qk.tmps; local Bp = qk.Bp; local jobs = qk.jobs
        j2 = last(bounds(p)); n1, n2 = bounds(p + 1); w2 = n2 - n1 + 1; An = view(A, :, n1:n2)
        xa = p >= 2 ? first(bounds(p - 1)) - 1 : 0
        copyto!(fW, 1, fAo, n1, w2)
        xa > 0 && _timed(tb, :bg_xcopy) do; _qr_copy_t!(view(Xb, 1:xa, 1:w2), view(XT, n1:n2, 1:xa)); end
        # (the columns of panel p still hold A's residues in the rows of panel p − 1, which this product reads: zeros there)
        p >= 2 && _timed(tb, :bg_residues) do; _qr_res!(qk.Vc, _QrVc(A, z, o), first(bounds(p)):j2, xa + 1, xa + nb, eV); end
        g0, kg = _timed(() -> _lj_pack!(qk.WA, Bp, n1, n2, xa + 1, m), tb, :bg_pack)
        _qr_zero!(view(Xb, xa+1:j2, :), j2 - xa, w2, z)
        empty!(jobs); _qr_push!(jobs, qk.Vc, Bp, g0, kg, cld(w2, _SME_NR), G, xa + 1, j2, true)
        _timed(tb, :bg_products) do; _qr_run!(jobs, tb, :sme_x, qk.lv, qk.gate, 2); end     # G = V_{p−1:p}ᵀ A_{p+1}
        recon!(tb, Xb, G, xa+1:j2, w2, eV, fW, tmps)                                       # Xb = −X
        _qr_zero!(Yb, j2, w2, z)
        prod!(qk.W, Bp, G, jobs, fW, tb, qk.Tc, view(Xb, 1:j2, 1:w2), j2, w2, j2, false, :sme_y,   # G = Tᵀ(−X)
              rs -> recon!(tb, Yb, G, rs, w2, fTc, fW, tmps))                                      # Yb = Y
        prod!(qk.W, Bp, G, jobs, fW, tb, qk.Vr, view(Yb, 1:j2, 1:w2), j2, w2, m, false, :sme_vy,   # G = V Y
              rs -> recon!(tb, An, G, rs, w2, eV, fW, tmps))                                        # A_{p+1} −= V Y
        nothing
    end
    jobs = qk.jobs; G = qk.G; tmps = qk.tmps                  # (the background tasks have their own `local`s)
    tprev = nothing                                           # task 1 of the step before (it may run into this step)
    tA = nothing                                              # the residues of A (from step 1 into step 2)
    trel = nothing; grel = 0; xrel = 0                        # giving back the rows of Vc (and WA), XT, no product reads
    relstep = _QR_RELN[] > 0 ? max(1, cld(m, 4 * _QR_RELN[])) : 0
    t1 = t2 = t3 = nothing                                    # the tasks of the current step (waited for at the end, also on
    fused = _qr_seq() && _QR_FUSE[]
    try                                                       # an error before the step's own wait)
    if fused
        # one thread: no tasks. The residues of A's columns from panel 2 on first; at step p the lookahead, the panel,
        # T's block column p (`bgT!(p + 1)`, which the tasks make one step later), then the update of panel p + 1 by
        # panels 1:p at once (`fused!`): no residues of the updated panel (W2) and no second reconstruction (`next`)
        if np >= 2
            _timed(tba, :la_residues) do
                c2 = first(bounds(2))
                _qr_scales!(fAo, _QrCols(A), c2:k, m, 0)
                _qr_res!(qk.WA, _QrCols(A), c2:k, 1, m, fAo; rts=qk.rtsA)
            end
        end
        for p in 1:np
            j1, j2 = bounds(p); w = j2 - j1 + 1
            Tb = view(Tm, 1:w, j1:j2)
            if p >= 4 && _QR_RELN[] > 0                       # (the same rows as below)
                gd = (first(bounds(p - 2)) - 1) >> 2; xd = T === BigFloat ? 0 : min(first(bounds(p + 1)), k + 1)
                if gd - grel >= relstep
                    _qr_release!(qk.Vc, gd, grel)
                    xd > 0 && _qr_release!(TX, xd, xrel)
                    grel = gd; xrel = xd
                end
            end
            p >= 2 && p + 2 <= np && lookahead!(p, nothing)
            _timed(times, :panel) do; _qr_panel!(A, Tb, qk, j1, j2, pbufs, z, o, times); end
            p == np && break
            bgT!(p + 1, Threads.Event(), nothing, true)
            p + 1 == np && _QR_RELN[] > 0 && _qr_release_all!(qk.Tr.LB)   # (that Z was the last use of Tr)
            _timed(times, :next) do; fused!(p); end
        end
    else
    for p in 1:np
        j1, j2 = bounds(p); w = j2 - j1 + 1
        Tb = view(Tm, 1:w, j1:j2)
        sready = Threads.Event()
        t1 = Threads.@spawn bgT!(p, sready, $tprev)            # ($: the task of the step before, not the variable)
        t2 = Threads.@spawn bgX!(p, sready, $tprev)
        p == 1 && np >= 3 && (tA = Threads.@spawn residuesA!())
        # from step p on no product reads the rows 1:r−1 of Vc and WA, r = the first row of panel p − 2 (S, X and the
        # lookahead start at panel p − 1, the T task of step p − 1 at panel p − 2; the residues of A ended at step 2)
        # (and the rows c < r′ of XT, r′ = the first row of panel p + 1: the updates of the panels before it are done)
        if p >= 4 && _QR_RELN[] > 0
            gd = (first(bounds(p - 2)) - 1) >> 2; xd = T === BigFloat ? 0 : min(first(bounds(p + 1)), k + 1)
            if gd - grel >= relstep
                trel === nothing || wait(trel)
                trel = Threads.@spawn begin
                    _QR_LATE_REL[] > 0 && Libc.systemsleep(_QR_LATE_REL[])
                    _qr_release!(qk.Vc, $gd, $grel)
                    $xd > 0 && _qr_release!(TX, $xd, $xrel)
                end
                grel = gd; xrel = xd
            end
        end
        t3 = p >= 2 && p + 2 <= np ? Threads.@spawn(lookahead!(p, p == 2 ? $tA : nothing)) : nothing
        try
            _timed(times, :panel) do; _qr_panel!(A, Tb, qk, j1, j2, pbufs, z, o, times); end
        finally                                               # tasks 2 to 4 end with the step (task 1 by the next one)
            tprev = t1
            _timed(times, :wait_bg) do
                err = nothing
                for t in (t2, t3); t === nothing && continue; try wait(t) catch e; err === nothing && (err = e) end; end
                err === nothing || throw(err)
            end
        end
        p == np && break
        # the next panel gets this panel's reflectors: X = V_pᵀ A_{p+1} (rows j1:m), Y = T_pᵀ X, A_{p+1} −= V_p Y
        _timed(times, :next) do
            n1, n2 = bounds(p + 1); w2 = n2 - n1 + 1; An = view(A, :, n1:n2)
            g0, kg = _lj_pack!(qk.W2, qk.Bp, 1, w2, j1, m)
            empty!(jobs); _qr_push!(jobs, qk.Vc, qk.Bp, g0, kg, cld(w2, _SME_NR), G, j1, j2, true)
            _qr_run!(jobs, times, :sme_next)
            Xn = Xb                                                                 # (scratch: task 2 is done)
            _qr_zero!(view(Xn, j1:j2, :), w, w2, z)
            _qr_recon!(Xn, G, j1:j2, w2, eV, fA2, cp, tmps)                        # Xn[j1:j2] = −X
            Yn = view(Yb, j1:j2, 1:w2); _qr_zero!(Yb, j1:j2, w2, z)
            gemm_mt!(Yn, _triu_t(Tb), view(Xn, j1:j2, 1:w2); sub=true)             # Y = T_pᵀ X
            _qr_scales!(fW, view(_QrCols(view(Yb, :, 1:w2)), :, j1:j2), 1:w2, w, 0)
            _qr_res!(qk.W, _QrCols(view(Yb, :, 1:w2)), 1:w2, j1, j2, fW)
            g0, kg = _lj_pack!(qk.W, qk.Bp, 1, w2, j1, j2)
            # A_{p+1} −= V_p Y in parts of whole tiles (rows from v0 + 1, where V_p is zero before j1): the CPU
            # reconstructs part i while the SME unit runs part i + 1
            v0 = _SME_MR * ((j1 - 1) ÷ _SME_MR); nt = cld(m - v0, _SME_MR); P = min(_QR_PARTS, nt); t = nothing
            try
                for i in 1:P
                    a = v0 + _SME_MR * ((i - 1) * nt ÷ P) + 1; b = min(m, v0 + _SME_MR * (i * nt ÷ P))
                    empty!(jobs); _qr_push!(jobs, qk.Vr, qk.Bp, g0, kg, cld(w2, _SME_NR), G, a, b, false)
                    _qr_run!(jobs, times, :sme_next)
                    t === nothing || wait(t)
                    _qr_seq() ? _qr_recon!(An, G, a:b, w2, eV, fW, cp, tmps) :
                        (t = Threads.@spawn _qr_recon!(An, G, a:b, w2, eV, fW, cp, tmps))
                end
            finally
                t === nothing || wait(t)
            end
        end
    end
    end
    finally                                                   # (task 1 of the last step and the residues of A, also on error:
        err = nothing                                         # both are waited for even if one of them failed)
        for t in unique((tprev, tA, trel, t1, t2, t3))
            t === nothing && continue
            try
                if t === tprev
                    _timed(times, :wait_t_last) do; wait(t); end
                else
                    wait(t)
                end
            catch e
                err === nothing && (err = e)
            end
        end
        T === BigFloat || _free_array!(TX)                    # (no task uses it any more)
        err === nothing || throw(err)
    end
    times === nothing || (mergewith!(+, times, tbx); mergewith!(+, times, tbt); mergewith!(+, times, tbr); mergewith!(+, times, tba); mergewith!(+, times, tbr2))
    Tm
end
