# Triangular solves with many right-hand sides in residue form (`trsm_lower_unit!`, `trsm_upper!` when B has many
# columns), modelled on the left-looking LU (lu_left_sme.jl).
#
# The recursive solves convert their M-column operands in every off-diagonal product (each level about n·M elements in
# and out, docs/design/t1_lu.md 02:02). Here the solve is left-looking in block rows of nb:
#   - the residues of X (columns, inner index: row of X) are kept as Int16 B panels of the SME kernel; the residues of
#     each solved block row are made once;
#   - for block row k, G = T[rows of k, solved rows] · X[solved rows, :] (exact Int64 sums per prime, one SME batch; the
#     rows of T are converted once, each in the one product that reads it);
#   - B[rows of k, :] −= G is reconstructed once per element, then the diagonal block is solved (`trsm_*` on nb rows).
# Inner indices: the solved rows in solve order (lower: row q; upper: row n + 1 − q), so every product starts at inner
# index 1 and the block rows are multiples of 4 apart.
# Scales. The column scales of X follow the solved rows: set by the first solved part (its largest value plus
# `_TRSM_RES_HEAD` bits). A column whose solved values exceed its scale gets a new scale (its largest solved value plus
# the headroom) and the residues of all its solved rows are made again; G is rebuilt for every block row, so nothing
# else changes (`_TRSM_RES_RESCALED` counts such columns). So the scale is never far above the rows G updates when the
# rows grow in the solve direction (graded B in an upper solve), as in the recursion's products. When B's rows grow
# that way, the X integers get E extra bits and the scales E more headroom (`_trsm_res_extra`), so the rescales and
# their remaking mostly vanish (docs/design/t1_lu.md, 06:28).

# Off by default (docs/design/t1_lu.md, 07:28). It was on from 06:58 to 07:28: with the scales following the solved
# rows (`_TRSM_RES_ROWS`, 05:58) and extra bits for growing rows (`_TRSM_RES_EXTRA`, 06:28) the direct solves of random,
# graded and growing B matched the recursion's accuracy at 0.540–0.868 of its time (M = 1000). But X is rounded at its
# column scale, so rows of X far below it lose low bits when they stay small: the LU of A with spread rows (L graded
# like A12) had row errors 9.6–163× the recursion's (M = 500), and `lu_solve!` with many right-hand sides on A with
# graded columns 4.6–6.5×. The LU's own solves now check B (`_TRSM_RES_DROP`); `lu_solve!` has no check yet.
"Residue-form solve for many right-hand sides (default false: the recursion; true for tests and comparisons)."
const _TRSM_RES = Ref(false)
"Fewest columns of B for the residue form."
const _TRSM_RES_MIN_COLS = Ref(64)
"Rows per block row of the residue form (a multiple of 4)."
const _TRSM_RES_NB = Ref(32)
"Bits of the column scales of X above B's column maxima."
const _TRSM_RES_HEAD = 8
"""
Column scales of X from the rows solved so far (true), not from B's column maxima (false: the 05:28 form, for
comparisons). With B's maxima, rows of X far below them kept only their top bits in G (graded B, upper solve).
"""
const _TRSM_RES_ROWS = Ref(true)
"""
Rows of X whose residues may be made again after rescales, as a fraction of n·M (`_TRSM_RES_ROWS`). A part that would
exceed it ends the residue form: the rows not yet solved are updated by one product (`_gemm!`) and solved by
`trsm_*` (again in residue form, with new scales), as in the recursion.
"""
const _TRSM_RES_REMAKE = Ref(0.25)
"""
Extra bits of the X residues (`_TRSM_RES_ROWS`), chosen from B (`_trsm_res_extra`): the column scales get E more bits of
headroom and the X integers E more bits (`lo`: the T integers keep theirs, so about E/16 more primes), so rows that grow
in the solve direction cross their scale E/(E + 8) less often. false: E = 0 (the 05:58 form, for comparisons).
"""
const _TRSM_RES_EXTRA = Ref(true)
"Largest extra bits (a multiple of 16)."
const _TRSM_RES_EXTRA_MAX = Ref(128)
"Columns given a new scale (rescaled) by the residue form since load (for tests)."
const _TRSM_RES_RESCALED = Threads.Atomic{Int}(0)
"""
Largest drop (bits) of a part of B below the parts before it, per column in solve order (`_TRSM_RES_ROWS`,
`_trsm_res_drops`). X is rounded at its column scale, so rows far below the column's largest solved row lose their low
bits (07:28: LU of A with spread rows, where L is graded too, row errors 9.6–163× the recursion's, up to 1e15× at
n = 200 with one row 2^60). Such A12 is solved as in the recursion (split in halves). −1: no check (the 06:58 form).
"""
const _TRSM_RES_DROP = Ref(4)
"Solves sent to the recursion by `_TRSM_RES_DROP` since load (for tests)."
const _TRSM_RES_DROPS = Threads.Atomic{Int}(0)

# Element types (docs/design/t1_lu.md, 03:28–04:58): every MultiFloat and BigFloat. Float64x2 and Float64x3: residual
# and forward error clearly smaller than the recursion's, 0.65–0.94 of its time at M = 1000. Float64x4 and BigFloat
# with the diagonal blocks in parts (below; with whole 32-row blocks the residual was 1.02–1.06 times the
# recursion's): residual and forward error medians 0.76–0.99 of the recursion's (5 seeds, n = 400), 0.56–0.89 of its
# time at M = 1000. `_TRSM_RES_ALL[] = false`: Float64x2 and Float64x3 only (the 04:28 default, for comparisons).
"Residue form for every element type (false: Float64x2 and Float64x3 only)."
const _TRSM_RES_ALL = Ref(true)
_trsm_res_type(::Type) = false
_trsm_res_type(::Type{BigFloat}) = _TRSM_RES_ALL[]
_trsm_res_type(::Type{MultiFloat{Float64,N}}) where {N} = N <= 3 || _TRSM_RES_ALL[]

# Diagonal blocks. Each nb-row diagonal block is solved in parts of `_trsm_res_part(T)` rows (scalar sweeps). The
# update of the later parts by the earlier ones goes into the exact sums G (the T residues of block row s reach through
# its diagonal block, the entries not yet solved at zero), so every element is still reconstructed once and the sweeps
# are no longer than a part (docs/design/t1_lu.md, 04:28). A part of nb rows or more: the whole block in one sweep.
# Parts: BigFloat 8 rows, Float64x4 16 (n = 400: residual median 0.76–0.86 and 0.99 of the recursion's; x4 with 8 rows
# was slower at 4 threads); Float64x2 and Float64x3 the whole block (already more accurate than the recursion).
"Rows per part of a diagonal block (a multiple of 4) for every element type; 0: by type (`_trsm_res_part`)."
const _TRSM_RES_PART = Ref(0)
_trsm_res_part(::Type) = _TRSM_RES_PART[] > 0 ? _TRSM_RES_PART[] : 8
_trsm_res_part(::Type{MultiFloat{Float64,N}}) where {N} =
    _TRSM_RES_PART[] > 0 ? _TRSM_RES_PART[] : N <= 3 ? typemax(Int) : 16

"""
Extra bits E for the X residues of `_trsm_res!` (a multiple of 16, ≤ `_TRSM_RES_EXTRA_MAX`). The rescales are simulated
on B's rows in solve order (parts of ps rows, as for X): a part above its column scale makes the earlier rows again.
E minimizes (E/16)/nm (more primes in every product) + rows made again / (n·M), with 1 more if they exceed the cap
(`_TRSM_RES_REMAKE`). Only the time depends on it: X's own rescales still keep the scales above the rows.
"""
function _trsm_res_extra(B::AbstractMatrix, upper::Bool, ps::Int, nm::Int)
    (_TRSM_RES_EXTRA[] && _TRSM_RES_ROWS[]) || return 0
    n, M = size(B); np = cld(n, ps); v = Val(_el(B, 1, 1) isa MultiFloat)
    ex = Matrix{Int}(undef, np, M)                             # largest exponent of part p of column c
    Threads.@threads for c in 1:M
        for p in 1:np
            q1 = (p - 1) * ps + 1; q2 = min(p * ps, n)
            ex[p, c] = _row_scale((c, k) -> (q = q1 - 1 + k; _el(B, upper ? n + 1 - q : q, c)), c, q2 - q1 + 1, v)
        end
    end
    best = 0; bcost = Inf
    for E in 0:16:_TRSM_RES_EXTRA_MAX[]
        rem = 0
        for c in 1:M
            f = typemin(Int)
            for p in 1:np
                e = ex[p, c]; e == typemin(Int) && continue
                if f == typemin(Int) || e > f
                    f == typemin(Int) || (rem += (p - 1) * ps)
                    f = e + _TRSM_RES_HEAD + E
                end
            end
        end
        r = rem / (n * M); cost = E / 16 / nm + r + (r > _TRSM_RES_REMAKE[] ? 1 : 0)
        cost < bcost - 1e-9 && (best = E; bcost = cost)
    end
    best
end

"""
Whether a part of B (ps rows, solve order) lies more than `_TRSM_RES_DROP` bits below the parts before it in some column
(07:28). Only for the LU's own solves (`trsm_lower_unit!(…; drops=true)` in `_lu_rec!`): there L is graded as A12 is,
so X's rows lie as far apart as B's. Such a solve is split as in the recursion; the halves are checked again.
"""
function _trsm_res_drops(B::AbstractMatrix{T}, upper::Bool) where {T}
    _TRSM_RES_DROP[] >= 0 && _TRSM_RES_ROWS[] || return false
    n, M = size(B); ps = min(_trsm_res_part(T), _TRSM_RES_NB[]); np = cld(n, ps); v = Val(_el(B, 1, 1) isa MultiFloat)
    d = _TRSM_RES_DROP[]; hit = Threads.Atomic{Bool}(false)
    Threads.@threads for c in 1:M
        f = typemin(Int)
        for p in 1:np
            hit[] && break
            q1 = (p - 1) * ps + 1; q2 = min(p * ps, n)
            e = _row_scale((c, k) -> (q = q1 - 1 + k; _el(B, upper ? n + 1 - q : q, c)), c, q2 - q1 + 1, v)
            e == typemin(Int) && continue
            f != typemin(Int) && f - e > d && (hit[] = true; Threads.atomic_add!(_TRSM_RES_DROPS, 1); break)
            f = max(f, e)
        end
    end
    hit[]
end

"Whether a solve of n rows with B uses the residue form."
_trsm_res_use(B::AbstractMatrix{T}, n::Int) where {T} =
    _TRSM_RES[] && _trsm_res_type(T) && size(B, 2) >= _TRSM_RES_MIN_COLS[] && n > _TRSM_RES_NB[] && n < 2^22 && has_sme()

"""
Residues of rows q1:q2 (inner indices, q1 − 1 a multiple of 4) of the columns of panel pnl (0-based, 16 columns) with
the fixed scales fX, into the packed B panels P (kgmax groups of 4 per panel); get(c, q) is X at column c, inner index q.
As `_sme_res_panel!` with fixed scales and an inner offset.
"""
function _trsm_xres_panel!(P::Vector{Vector{Int16}}, pnl::Int, fX, get::G, M::Int, q1::Int, q2::Int, kgmax::Int,
                           cp::_CrtParams, rt::_ResTmp, v::Val, wide::Bool, T16::Vector{Int16}) where {G}
    w = _SME_NR; nm = length(cp.p); i0 = pnl * w; nr = min(w, M - i0); off = pnl * kgmax * 4w
    ep = view(fX, i0+1:i0+nr)
    pw = wide ? cp.pw2 : cp.pw; nw = size(pw, 1); W = wide ? 2_CRT_PIECE : _CRT_PIECE
    for k0 in q1-1:_SME_KC:q2-1
        kn = min(_SME_KC, q2 - k0); nn = nr * kn
        PC = view(rt.PC, 1:nn, 1:nw); R = view(rt.R, 1:nn, :)
        g = (r, k) -> get(i0 + r, k0 + k)
        if v isa Val{true} && _LIMB_RES[]
            _limb_res!(R, rt.sg, ep, g, nr, kn, cp)
        else
            _digit_rows!(PC, rt.sg, ep, g, 1:nr, kn, cp.B, nw, rt.pcs, v, true, W)
            BLAS.gemm!('N', 'N', 1.0, PC, pw, 0.0, R)
        end
        g0 = k0 >> 2; sgv = rt.sg; kn4 = 4cld(kn, 4)
        @inbounds for m in 1:nm
            Pm = P[m]; pm = cp.p[m]; pi = cp.pinv[m]
            for r in 1:nr
                o = (r - 1) * kn; t = (r - 1) * kn4
                @simd for k in 1:kn
                    T16[t + k] = unsafe_trunc(Int16, sgv[o+k] * _smod16(R[o+k, m], pm, pi))
                end
                for k in kn+1:kn4; T16[t + k] = Int16(0); end
            end
            GC.@preserve Pm T16 begin
                p64 = Ptr{UInt64}(pointer(Pm)); t64 = Ptr{UInt64}(pointer(T16))
                for gl in 0:(kn4 >> 2)-1
                    pos = (off + (g0 + gl) * 4w) >> 2
                    for r in 1:nr
                        unsafe_store!(p64, unsafe_load(t64, ((r - 1) * kn4 + 4gl) >> 2 + 1), pos + r)
                    end
                end
            end
        end
    end
    nothing
end

"""
Kernel calls for G (acc 0: =, 1: +=) the product of the T residues PA (kgA groups of 4 per panel, mp panels) and the X
residues PX (kgmax groups per panel, npan panels) over the kg groups of inner indices from group g0, for every prime.
"""
function _trsm_res_jobs!(jobs::Vector{_SmeJob}, G::Array{Int64,3}, PA::Vector{Vector{Int16}}, kgA::Int,
                         PX::Vector{Vector{Int16}}, kgmax::Int, mp::Int, npan::Int, g0::Int, kg::Int, acc::Int)
    ldg = size(G, 1); mcp = _sme_mc_panels(kg); astride = kgA * 4_SME_MR; bstride = kgmax * 4_SME_NR
    for m in eachindex(PA)
        pg = pointer(G) + 8 * ldg * size(G, 2) * (m - 1)
        pa = pointer(PA[m]) + 2 * g0 * 4_SME_MR; pb = pointer(PX[m]) + 2 * g0 * 4_SME_NR
        for i0 in 0:mcp:mp-1
            push!(jobs, _SmeJob(pg + 8 * i0 * _SME_MR, ldg, pa + 2 * i0 * astride, astride, pb, bstride,
                                min(mcp, mp - i0), npan, kg, acc))
        end
    end
    jobs
end

"""
B ← T⁻¹ B in residue form (see the top of this file): T unit lower (upper = false) or upper triangular, n rows, B with
many columns; `leaf` is passed to the solves of the diagonal blocks' parts.
"""
function _trsm_res!(B::AbstractMatrix{T}, Tm::AbstractMatrix{T}, upper::Bool, leaf::Int) where {T}
    n, M = size(B); nb = _TRSM_RES_NB[]; ps = min(_trsm_res_part(T), nb)
    nb % 4 == 0 || throw(ArgumentError("_TRSM_RES_NB must be a multiple of 4"))
    ps % 4 == 0 || ps == nb || throw(ArgumentError("_TRSM_RES_PART must be a multiple of 4"))
    split = ps < nb                                            # diagonal blocks in parts, updated through G
    bits = _nbits(B); E = _trsm_res_extra(B, upper, ps, length(_crt_params(bits, n; pbits=16).p))
    cp = _crt_params(bits + E, n; pbits=16, lo=bits); nm = length(cp.p); nt = Threads.nthreads()
    head = _TRSM_RES_HEAD + E                                  # X: E more bits above and below the scale; T: scales + E
    nbk = cld(n, nb); npan = cld(M, _SME_NR); kgmax = cld(n, 4)
    rowof(q) = upper ? n + 1 - q : q                          # row of X at inner index q
    blk(s) = upper ? (max(1, n - s * nb - nb + 1), n - s * nb) : (s * nb + 1, min(s * nb + nb, n))   # rows of block row s
    kA(s) = split ? min(s * nb + nb, n) : s * nb               # inner indices of the T residues of block row s
    sA = split ? (0:nbk-1) : (1:nbk-1)
    fX = fill(typemin(Int), M)                                 # set by the first solved part (`_TRSM_RES_ROWS`)
    _TRSM_RES_ROWS[] || _row_scales!(fX, (c, i) -> _el(B, i, c), 1:M, n, _TRSM_RES_HEAD)
    PX = [_calloc_array(Int16, npan * kgmax * 4_SME_NR) for _ in 1:nm]
    PA = [s in sA ? [_calloc_array(Int16, cld(nb, _SME_MR) * cld(kA(s), 4) * 4_SME_MR) for _ in 1:nm] : Vector{Int16}[]
          for s in 0:nbk-1]
    eL = [Vector{Int}(undef, nb) for _ in 0:nbk-1]
    G = _calloc_array(Int64, _SME_MR * cld(nb, _SME_MR), _SME_NR * npan, nm)
    tmps = [_CrtTmp(cp, _nbits(B)) for _ in 1:nt]
    jobs = _SmeJob[]
    remade = 0; stop = 0                                       # rows made again; inner index where the residue form ended
    x1 = _el(B, 1, 1); v = Val(x1 isa MultiFloat); wide = _wide_pieces(cp, _digit_limbs(x1)); zT = zero(_el(Tm, 1, 1))
    try
        _with_blas_threads(1) do
            # residues of the rows of T that the products read, once: block row s, inner indices 1:kA(s) (in the
            # diagonal block only the entries of rows solved before the row, the others zero)
            @sync for s in sA
                Threads.@spawn begin
                    j1, j2 = blk(s); nr = j2 - j1 + 1; K = s * nb
                    tget = (i, k) -> (k <= K || (upper ? k - K < nr + 1 - i : k - K < i)) ? _el(Tm, j1 - 1 + i, rowof(k)) : zT
                    _sme_residues!(PA[s+1], eL[s+1], tget, nr, kA(s), cp, _SME_MR; eoff=E)
                end
            end
            for s in 0:nbk-1
                j1, j2 = blk(s); nr = j2 - j1 + 1; K = s * nb; npt = cld(nr, ps)
                PAs = PA[s+1]; kgA = cld(kA(s), 4); mp = cld(nr, _SME_MR); e = eL[s+1]
                if s > 0
                    empty!(jobs); _trsm_res_jobs!(jobs, G, PAs, kgA, PX, kgmax, mp, npan, 0, K >> 2, 0)
                    GC.@preserve G PAs PX _sme_run!(jobs)
                end
                for p in 1:npt
                    pr1 = (p - 1) * ps + 1; pr2 = min(p * ps, nr)       # inner indices K + pr1 : K + pr2
                    a1, a2 = upper ? (nr + 1 - pr2, nr + 1 - pr1) : (pr1, pr2)   # their rows in the block
                    if s > 0 || p > 1
                        # B[rows a1:a2 of the block, c] −= G[a1:a2, c] (one reconstruction per element)
                        nrb = cld(a2 - a1 + 1, _CRT_RB); njobs = M * nrb; next = Threads.Atomic{Int}(1)
                        _lu_par(min(nt, njobs)) do slot
                            tmp = tmps[slot]
                            while (q = Threads.atomic_add!(next, 1)) <= njobs
                                c = (q - 1) ÷ nrb + 1; i1 = a1 + _CRT_RB * ((q - 1) % nrb); i2 = min(i1 + _CRT_RB - 1, a2)
                                _crt_sub_block!(B, j1 + i1 - 2, c, i2 - i1 + 1, view(e, i1:i2), fX[c], cp, tmp, view(G, i1:i2, c, :))
                            end
                        end
                    end
                    rows = j1 - 1 + a1:j1 - 1 + a2
                    Bk = view(B, rows, :); Tk = view(Tm, rows, rows)
                    upper ? _trsm_upper!(Bk, Tk, leaf) : trsm_lower_unit!(Bk, Tk; leaf)
                    s == nbk - 1 && p == npt && break
                    # residues of the solved part (inner indices q1:q2); a column that reaches its scale is rescaled
                    q1 = K + pr1; q2 = K + pr2
                    getX = (c, q) -> _el(B, rowof(q), c)
                    if _TRSM_RES_ROWS[] && q1 > 1
                        nre = 0
                        for c in 1:M
                            fX[c] == typemin(Int) && continue
                            _row_scale((c, k) -> getX(c, q1 - 1 + k), c, q2 - q1 + 1, v) > fX[c] && (nre += q1 - 1)
                        end
                        remade + nre > _TRSM_RES_REMAKE[] * n * M && (stop = q2; break)
                        remade += nre
                    end
                    next = Threads.Atomic{Int}(0); nresc = Threads.Atomic{Int}(0)
                    @sync for _ in 1:min(nt, npan)
                        Threads.@spawn begin
                            rt, T16 = _sme_rt_take(cp, _SME_NR)
                            while (pq = Threads.atomic_add!(next, 1)) < npan
                                full = false
                                for c in pq * _SME_NR + 1:min(pq * _SME_NR + _SME_NR, M)
                                    eb = _row_scale((c, k) -> getX(c, q1 - 1 + k), c, q2 - q1 + 1, v)
                                    if eb != typemin(Int) && (fX[c] == typemin(Int) || eb > fX[c])
                                        ea = _row_scale(getX, c, q2, v)
                                        first = fX[c] == typemin(Int)          # earlier rows of c all zero: residues 0
                                        fX[c] = ea + head
                                        first || (full = true; Threads.atomic_add!(_TRSM_RES_RESCALED, 1); Threads.atomic_add!(nresc, 1))
                                    end
                                end
                                _trsm_xres_panel!(PX, pq, fX, getX, M, full ? 1 : q1, q2, kgmax, cp, rt, v, wide, T16)
                            end
                            _sme_rt_give!(cp, _SME_NR, rt, T16)
                        end
                    end
                    p == npt && continue
                    # G[:, c] += T[block, part p] · X[part p, c] (exact); after a rescale G is made again from inner index 1
                    empty!(jobs)
                    if nresc[] > 0
                        _trsm_res_jobs!(jobs, G, PAs, kgA, PX, kgmax, mp, npan, 0, q2 >> 2, 0)
                    else
                        _trsm_res_jobs!(jobs, G, PAs, kgA, PX, kgmax, mp, npan, (q1 - 1) >> 2, (q2 - q1 + 1) >> 2, s > 0 || p > 1 ? 1 : 0)
                    end
                    GC.@preserve G PAs PX _sme_run!(jobs)
                end
                stop > 0 && break
            end
        end
    finally
        foreach(_free_array!, PX); foreach(P -> foreach(_free_array!, P), PA); _free_array!(G)
    end
    if stop > 0                                                # rows of inner indices stop+1:n, as in the recursion
        if upper
            R = 1:n-stop; S = n-stop+1:n; B1 = view(B, R, :)
            _gemm!(B1, view(Tm, R, S), view(B, S, :); sub=true); _trsm_upper!(B1, view(Tm, R, R), leaf)
        else
            R = stop+1:n; S = 1:stop; B1 = view(B, R, :)
            _gemm!(B1, view(Tm, R, S), view(B, S, :); sub=true); trsm_lower_unit!(B1, view(Tm, R, R); leaf)
        end
    end
    B
end
