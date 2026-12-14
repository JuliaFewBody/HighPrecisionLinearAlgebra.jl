# Left-looking residue Cholesky (`chol_lower_crt_left!`) with SME residue products (src/ozaki/sme.jl): the residues of L
# are kept as Int16 (primes below 2^16) in the packed layout of the SME kernel, and the products over the previous
# columns run on the SME unit (int16 → int64 outer products, about six times the rate of the Float64 dgemms of
# `_LeftDgemm`). The panels, the sub-panels, the row scales and the reconstruction are those of the dgemm path, and the
# integers N = round(L[i,p]·2^{B−e[i]}) are the same (B does not depend on the primes), so the exact sums and the one
# rounding of each element give the same bits.
#
# Layout: rows are grouped in tiles of 32 (one A panel of the kernel, `_SME_MR`), and the tiles in blocks of `_SL_TILES`.
# Block β holds, for each of its tiles and each prime, the residues of columns 1:32·(last tile of the block):
#   LB[β][128g + 32v + 4r + q + 1, τ + 1, m] = residue of L[32t + 8v + r + 1, 4g + q + 1] modulo p_m, t = _SL_TILES(β − 1) + τ
# (v = 0..3, r = 0..7, q = 0..3). The tiles of a block are A panels at a constant stride (one kernel call covers them, at
# any offset of whole groups of 4 columns), and the four residues of a row in a group are one UInt64, so packing rows of
# L as B panels (`_sl_packB!`) moves UInt64s. The residues take about M²/2 × (number of primes) × 2 bytes: a quarter of
# the dgemm path's per prime, about a third in all (17 primes against 13 for Float64x2).

const _SL_TILES = 8             # tiles of 32 rows per block (one kernel call per block and prime)
const _CH_SME_HALF = Ref(true)  # jobs whose last B panel has ≤ 8 used columns compute and store only its left half (P′ and
                                # P″ of sub-panels of 8: half the ZA loads and stores; false: the full panel, for comparisons)

struct _LeftSme
    cp::_CrtParams
    G::Array{Int64,3}                   # G[i − r0, jj, m]: row i, column j1 + jj − 1 of the panel j1 (r0 = 32⌊(j1 − 1)/32⌋)
    LB::Vector{Array{Int16,3}}          # LB[β][128g + 32v + 4r + q + 1, τ + 1, m] (above)
    cap::Vector{Int}                    # groups of 4 columns per tile in block β
    Bp::Vector{Vector{Int16}}           # packed B per prime (panels of 16 rows of L)
    jobs::Vector{_SmeJob}               # the batch of kernel calls (read by the SME workers while it runs)
    tmps::Vector{_CrtTmp}
    rts::Vector{_ResTmp}
end

function _LeftSme(bits, nb, M; kres=nb)                   # kres: longest column block whose residues are made at once
    has_sme() || throw(ArgumentError("SME residue products are not available (see has_sme)"))   # also loads the kernel
    M < 2^22 || throw(ArgumentError("matrix too large for the SME path"))   # |Σ| < M·2^30 < 2^53 (`_umod`)
    cp = _crt_params(bits, M; pbits=16); nm = length(cp.p); nt = Threads.nthreads()
    T = cld(M, _SME_MR); nbp = _SME_NR * cld(nb, _SME_NR)
    LB = Array{Int16,3}[]; cap = Int[]
    for β in 1:cld(T, _SL_TILES)
        nτ = min(_SL_TILES, T - _SL_TILES * (β - 1)); c = (_SME_MR ÷ 4) * (_SL_TILES * (β - 1) + nτ)
        push!(cap, c); push!(LB, _calloc_array(Int16, 4_SME_MR * c, nτ, nm))
    end
    # G: whole tiles of rows and B panels of 16 columns from any column of the panel (`_sl_jobs!`)
    _LeftSme(cp, _calloc_array(Int64, _SME_MR * T, nbp + _SME_NR, nm), LB, cap,
             [_calloc_array(Int16, nbp * 4(cld(M, 4) + 1)) for _ in 1:nm], _SmeJob[], [_CrtTmp(cp, bits) for _ in 1:nt],
             [_ResTmp(cp, kres) for _ in 1:nt])
end

_free!(bk::_LeftSme) = (_free_array!(bk.G); foreach(_free_array!, bk.LB); foreach(_free_array!, bk.Bp); empty!(bk.LB);
                        empty!(bk.Bp); empty!(bk.jobs); nothing)

"Block, tile in the block and row in the tile (0-based) of row i."
@inline _sl_loc(i::Int) = (t = (i - 1) ÷ _SME_MR; (t ÷ _SL_TILES + 1, t % _SL_TILES, (i - 1) % _SME_MR))

"""
Residues of L[i, p] for i ∈ rows, p ∈ p0:p0+K−1 with the fixed row scales e[i] into the blocks: the symmetric residues
of `_gres!` with `fixed = true` (the same integers as the dgemm path), as Int16. The rows are split among the threads
in multiples of 8.
"""
function _sl_res!(bk, A, rows::UnitRange{Int}, p0::Int, K::Int, e)
    isempty(rows) && return nothing
    n = min(length(bk.rts), cld(length(rows), 8))
    h = 8cld(cld(length(rows), n), 8)
    v = Val(_el(A, first(rows), p0) isa MultiFloat)
    n == 1 && return (_sl_res_rows!(bk, A, rows, p0, K, e, bk.rts[1], v); nothing)    # no task for one slot (same work)
    @sync for (slot, r1) in enumerate(first(rows):h:last(rows))
        Threads.@spawn _sl_res_rows!(bk, A, r1:min(r1 + h - 1, last(rows)), p0, K, e, bk.rts[slot], v)
    end
    nothing
end

"""
Whether `_sl_res_rows!` writes whole 8-byte words of the blocks where it can (false: one Int16 at a time; for comparisons).
2026-12-12 22:59 (M6, quiet, with `_LU_FWD_BUF`, M = 1000 / 2000): `cholesky!` 1 thread x2 0.841 / 0.873, x4 0.891 / 0.910,
BigFloat 512 0.926 / 0.929 the time; 4 threads 0.911–0.958.
"""
const _SL_RES_WORDS = Ref(true)

"""
Whether the word stores of `_sl_res_rows!` run with the primes outside the rows (`_sl_res_words!`: R read along its
columns, `_smod16` on 4 columns as one vector) instead of the primes inside each row (for comparisons).
2026-12-12 23:29 (M6, quiet, alternating, full-limb input, M = 1000 / 2000): 1 thread `lu!` x2 0.965 / 0.967,
x4 0.968 / 0.966, BigFloat 512 0.977 / 0.977, `cholesky!` 0.937–0.968 the time; 4 threads 0.983–0.992.
"""
const _SL_RES_PRIME_OUTER = Ref(true)

const _V4 = NTuple{4,VecElement{Float64}}

"""
`_smod16` of 4 residues as one vector, times the signs s, as 4 Int16 in one word (first column in the low bits).
Plain Julia: LLVM keeps the 4 lanes as one `<4 x double>` (fmul, `llvm.rint`, fused multiply-subtract, fmul, fptosi to
`<4 x i16>`, bitcast), the instructions of the `Base.llvmcall` IR it replaced (12-13 00:34, quiet: the same bits and
time for `lu!` and `cholesky!`, design/t1_lu.md); per lane it is `unsafe_trunc(Int16, s * _smod16(x, p, pinv))`.
"""
@inline function _smod16_w(x::_V4, s::_V4, p::Float64, pinv::Float64)
    y = ntuple(h -> (@inbounds xh = x[h].value;
        VecElement(unsafe_trunc(Int16, s[h].value * muladd(-round(xh * pinv), p, xh)))), Val(4))
    reinterpret(UInt64, y)
end

"""
The word stores of `_sl_res_rows!` for the rows grp (R and sg of `rt`, K a multiple of 4, p0 − 1 too): primes outside,
then rows, so R is read down its columns and the stores of one prime run along consecutive rows of a tile.
"""
function _sl_res_words!(bk, grp, p0, K, rt::_ResTmp, cp, w4::F = _smod16_w) where {F}
    R = rt.R; sg = rt.sg; ld = size(R, 1); nm = length(cp.p)
    GC.@preserve R sg bk begin
        pR = Ptr{_V4}(pointer(R)); ps = Ptr{_V4}(pointer(sg))
        @inbounds for m in 1:nm
            pm = cp.p[m]; pi = cp.pinv[m]; pRm = pR + 8ld * (m - 1)
            for (r, i) in enumerate(grp)
                β, τ, ri = _sl_loc(i); L = bk.LB[β]; o = (r - 1) * K; c32 = 32bk.cap[β]
                pw = Ptr{UInt64}(pointer(L)) + 8 * (c32 * size(L, 2) * (m - 1) + c32 * τ + ri + 8(p0 - 1))
                for q in 0:(K >> 2) - 1
                    w = w4(unsafe_load(pRm + 8(o + 4q)), unsafe_load(ps + 8(o + 4q)), pm, pi)
                    unsafe_store!(pw, w, 32q + 1)
                end
            end
        end
    end
    nothing
end

"One thread of `_sl_res!`: as `_gres_rows!` (digits and a small dgemm, or the limbs of MultiFloat rows), then Int16."
function _sl_res_rows!(bk, A, rows, p0, K, e, rt::_ResTmp, v::Val)
    cp = bk.cp; nm = length(cp.p); sg = rt.sg
    get = (i, k) -> _el(A, i, p0 + k - 1)
    # p0 − 1 and K multiples of 4: the Int16 of a row and prime are whole words of the blocks (calloc arrays, as in
    # `_sl_packB!`); 8-column calls (the LU's sub-panels) paid a set-up per row and prime in the loop below
    fast = _SL_RES_WORDS[] && (p0 - 1) & 3 == 0 && K & 3 == 0
    rb = max(1, size(rt.PC, 1) ÷ K)                       # rows per dgemm
    for grp in Iterators.partition(rows, rb)
        n = length(grp) * K
        PC = view(rt.PC, 1:n, :); R = view(rt.R, 1:n, :)
        if v isa Val{true} && _LIMB_RES[]
            _limb_res!(R, sg, view(e, grp), (r, k) -> get(grp[r], k), length(grp), K, cp)
        else
            _digit_rows!(PC, sg, e, get, grp, K, cp.B, cp.nin, rt.pcs, v, true)
            BLAS.gemm!('N', 'N', 1.0, PC, cp.pw, 0.0, R)
        end
        fast && _SL_RES_PRIME_OUTER[] && (_sl_res_words!(bk, grp, p0, K, rt, cp); continue)
        @inbounds for (r, i) in enumerate(grp)
            β, τ, ri = _sl_loc(i); L = bk.LB[β]; o = (r - 1) * K
            if fast                                           # whole groups of 4 columns: one 8-byte store each
                ws = 32bk.cap[β] * size(L, 2)                 # words per prime
                pb = Ptr{UInt64}(pointer(L)) + 8 * (32bk.cap[β] * τ + ri + 8(p0 - 1))   # tile word 32g + ri
                GC.@preserve L for m in 1:nm
                    pm = cp.p[m]; pi = cp.pinv[m]; pw = pb + 8ws * (m - 1)
                    for q in 0:(K >> 2) - 1
                        x = UInt64(0)
                        for h in 1:4
                            y = unsafe_trunc(Int16, sg[o+4q+h] * _smod16(R[o+4q+h, m], pm, pi))
                            x |= UInt64(reinterpret(UInt16, y)) << (16(h - 1))
                        end
                        unsafe_store!(pw, x, 32q + 1)
                    end
                end
                continue
            end
            b0 = 32(ri >> 3) + 4(ri & 7) + 1                  # row ri in a group of 4 columns
            for m in 1:nm
                pm = cp.p[m]; pi = cp.pinv[m]
                for k in 1:K
                    c = p0 + k - 2                            # column, 0-based
                    L[128(c >> 2) + b0 + (c & 3), τ + 1, m] = unsafe_trunc(Int16, sg[o+k] * _smod16(R[o+k, m], pm, pi))
                end
            end
        end
    end
    nothing
end

"""
Pack rows cs:ce of L as np B panels of 16 per prime (`Bp`, rows past ce zero), groups g0:g0+kg−1 of columns, keeping
only the columns ka:kb (the first and last group are masked).
"""
function _sl_packB!(bk, cs, ce, g0, kg, ka, kb, np)
    nm = length(bk.cp.p)
    mask(g) = (x = UInt64(0); for q in 0:3; ka <= 4g + q + 1 <= kb && (x |= UInt64(0xffff) << 16q); end; x)
    mlo = mask(g0); mhi = mask(g0 + kg - 1)
    function pack(m)
        pb = Ptr{UInt64}(pointer(bk.Bp[m]))                  # calloc arrays (`_LeftSme`): no GC.@preserve needed
        @inbounds for jp in 0:np-1, h in 0:_SME_NR-1
            c = cs + _SME_NR * jp + h; o = 16kg * jp + h + 1     # B[jp][g][h] (4 Int16) is word 16kg·jp + 16g + h
            if c > ce
                for g in 0:kg-1; unsafe_store!(pb, UInt64(0), o + 16g); end
            else
                β, τ, ri = _sl_loc(c); L = bk.LB[β]
                pl = Ptr{UInt64}(pointer(L)) + 8 * (32bk.cap[β] * (τ + size(L, 2) * (m - 1)) + ri)   # tile word 32g + ri
                for g in 0:kg-1
                    x = unsafe_load(pl, 32(g0 + g) + 1)
                    g == 0 && (x &= mlo); g == kg - 1 && (x &= mhi)
                    unsafe_store!(pb, x, o + 16g)
                end
            end
        end
    end
    if np * kg >= 4096 && Threads.nthreads() > 1
        @sync for m in 1:nm; Threads.@spawn pack(m); end
    else
        foreach(pack, 1:nm)
    end
    nothing
end

"""
Jobs (in `jobs`, emptied first) for G (+)= Σ_{p ∈ ka:kb} L[i, p] L[c, p] on the SME unit, for rows i from the tile of
row rs to M and columns c ∈ cs:ce of the panel j1 (row i − r0 and column c − j1 + 1 of G), in whole tiles of 32 rows and
panels of 16 columns (columns past ce receive zero sums, rows of the first tile above rs sums that are not used); packs
B first. `acc = false` overwrites. With `_CH_SME_HALF`, a last B panel with ≤ 8 columns in cs:ce is a half panel: its
columns past the left 8 are not written (no column past ce is read). The caller holds `_SME_RUNLOCK` and runs them
(`_sme_start!`, `_sme_wait!`).
"""
function _sl_jobs!(jobs::Vector{_SmeJob}, bk::_LeftSme, ka, kb, cs, ce, rs, j1, r0, acc::Bool)
    nm = length(bk.cp.p); G = bk.G; ldg = size(G, 1)
    g0 = (ka - 1) >> 2; kg = (kb - 1) >> 2 - g0 + 1; np = cld(ce - cs + 1, _SME_NR)
    _sl_packB!(bk, cs, ce, g0, kg, ka, kb, np)
    t1 = (rs - 1) ÷ _SME_MR                                 # first tile, 0-based
    half = _CH_SME_HALF[] && (ce - cs) % _SME_NR < _SME_NR ÷ 2      # the last B panel has ≤ 8 columns
    fl = Int64(acc) | (half ? _SME_HALF : 0)
    empty!(jobs)
    for m in 1:nm, β in t1 ÷ _SL_TILES + 1:length(bk.LB)
        L = bk.LB[β]; nτ = size(L, 2); cap = bk.cap[β]
        τ1 = max(t1 - _SL_TILES * (β - 1), 0); t = _SL_TILES * (β - 1) + τ1
        pa = pointer(L) + 2 * (4_SME_MR * cap * (τ1 + nτ * (m - 1)) + 4_SME_MR * g0)
        pc = pointer(G) + 8 * ((_SME_MR * t - r0) + ldg * ((cs - j1) + size(G, 2) * (m - 1)))
        push!(jobs, _SmeJob(pc, ldg, pa, 4_SME_MR * cap, pointer(bk.Bp[m]), 4_SME_NR * kg, nτ - τ1, np, kg, fl))
    end
    jobs
end

"""
SME path of `chol_lower_crt_left!` (residues and products of `_LeftSme`): the loop of the dgemm path (`_sl_loop!`). Rows
1:done of the first done columns hold L already (`_left_rows!`); only their residues are made.
"""
function _chol_left_sme!(A, eL, bits::Int, nb::Int; sw::Int=8, done::Int=0, times=nothing)
    M = size(A, 1)
    bk = _LeftSme(bits, nb, M; kres=max(nb, done))
    try
        lock(_SME_RUNLOCK) do                                 # the SME batches of this call (none run inside the loop)
            _sl_low_qos(A, length(bk.cp.p) * Float64(M)^3 / 6) ? _with_low_qos(() -> _sl_loop!(A, eL, bk, nb, sw, done, times)) :
                                                        _sl_loop!(A, eL, bk, nb, sw, done, times)
        end
    finally
        _free!(bk)                                            # after `_sl_loop!` has waited for its last batch
    end
end

"""
Whether `_chol_left_sme!` runs the Julia threads at QoS class utility (`_with_low_qos`): for long products (work in
multiply-adds above `_SME_QOS_WORK`, as `_sme_pipeline`) of Float64x2, Float64x3 and Float64x4; also used by the left
LU (lu_left_sme.jl). The products inside a panel overlap the CPU work of the sub-panels, and with the Julia threads at
the SME worker's class it lost its core. Kept / lowered, best of 3–6 runs, 8 threads, 2026-12-11 18:00:
- Float64x2: Cholesky 1.26 (M = 1000), 1.17 (2000); LU 1.16, 1.02;
- Float64x4: Cholesky 1.09–1.10 (1000), 0.99–1.00 (2000); LU 1.06 (1000), 1.02 (2000);
- BigFloat: Cholesky 1.05 (212 bits, M = 1000), 0.96 (212 bits, 2000), 0.93 (512 bits, 1000), 0.98 (1024 bits, 1000);
  LU 1.00–1.01. Its CPU phases (MPFR) are slowed more than the products gain, so BigFloat keeps its class.
(Until 18:00 Float64x4 kept its class too, after a single comparison at M = 2000, 0.203 → 0.208 s.)
"""
_sl_low_qos(A, work) = work > _SME_QOS_WORK && eltype(A) <: MultiFloat && _nbits(A) <= 212

"""
The loop of `_chol_left_sme!`. Sub-panel s of a panel needs the sums over the earlier columns of the panel. They are made
in two parts: P′ over the columns before sub-panel s − 1 runs on the SME unit while the CPU threads reconstruct, factor
and make the residues of sub-panel s − 1; P″ over the 8 columns of sub-panel s − 1 follows. Both add the same exact
integers as one product (the bits are the same); only P″ (short) waits. The batch running at a time writes other
columns of G than the CPU threads read, and reads residues of other columns than they write (within a group of 4 columns
these lanes are multiplied by zero).
"""
function _sl_loop!(A, eL, bk::_LeftSme, nb, sw, done, times)
    M = size(A, 1); nt = Threads.nthreads()
    panels = [(k1, min(k1 + nb - 1, M)) for k1 in done+1:nb:M]
    done > 0 && pushfirst!(panels, (1, done))
    jobs = bk.jobs; pend = Ref(false)                          # pend: a batch with `jobs` is running
    run!(jobs) = (_sme_start!(jobs); _sme_wait!())
    try
        for (b, (j1, j2)) in enumerate(panels)
            Mr = M - j1 + 1; ev = view(eL, j1:M)
            if b == 1 && done > 0                             # the given columns: keep their residues only
                _timed(times, :residues) do; _sl_res!(bk, A, j2+1:M, j1, j2 - j1 + 1, eL); end
                continue
            end
            r0 = _SME_MR * ((j1 - 1) ÷ _SME_MR)
            b > 1 && _timed(times, :products) do; run!(_sl_jobs!(jobs, bk, 1, j1 - 1, j1, j2, j1, j1, r0, false)); end
            for s1 in j1:sw:j2                            # sub-panels, as on the dgemm path
                s2 = min(s1 + sw - 1, j2); jA = s1 - j1 + 1; jB = s2 - j1 + 1
                s1 > j1 && _timed(times, :products_panel) do
                    pend[] && (_sme_wait!(); pend[] = false)        # P′ of this sub-panel (columns j1:s1−sw−1)
                    run!(_sl_jobs!(jobs, bk, s1 - sw, s1 - 1, s1, s2, s1, j1, r0, b > 1 || s1 - sw > j1))   # P″
                    if s2 < j2                                       # P′ of the next sub-panel, during the CPU work below
                        n1 = s2 + 1; n2 = min(n1 + sw - 1, j2)
                        _sme_start!(_sl_jobs!(jobs, bk, j1, s1 - 1, n1, n2, n1, j1, r0, b > 1)); pend[] = true
                    end
                end
                if s1 > 1
                    Gv = view(bk.G, j1-r0:size(bk.G, 1), jA:jB, :)  # row 1: row j1
                    njobs = sum(j -> cld(Mr - j + 1, _CRT_RB), jA:jB)
                    next = Threads.Atomic{Int}(1)
                    nw = min(nt, njobs)                          # 1: on this task (no spawn and wait per sub-panel)
                    _timed(times, :reconstruction) do
                        nw == 1 ? _crt_recon_worker!(A, Gv, ev, bk.cp, bk.tmps[1], next, jA, jB, Mr, j1 - 1, 1, 1) :
                        @sync for slot in 1:nw
                            Threads.@spawn _crt_recon_worker!(A, Gv, ev, bk.cp, bk.tmps[slot], next, jA, jB, Mr, j1 - 1, 1, 1)
                        end
                    end
                end
                _timed(() -> _chol_subpanel!(A, s1, s2, M, eL, sw), times, :panel) || return false
                s2 < M && _timed(times, :residues) do; _sl_res!(bk, A, s2+1:M, s1, s2 - s1 + 1, eL); end
            end
        end
        true
    finally
        pend[] && _sme_wait!()                                 # before the arrays are freed (also on error)
    end
end
