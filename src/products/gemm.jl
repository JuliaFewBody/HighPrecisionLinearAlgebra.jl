# General matrix product C ← C ± A B with the Ozaki scheme (residues modulo primes),
# and a plain threaded extended-precision version. LU, QR and the eigen/SVD refinement are built on these.
#
# Error: only the rounding of the inputs to ⌈log2 K⌉ + 8 extra bits (relative to the row/column maxima) is inexact;
# the integer sums are exact and the result is rounded once.

"""
Whether every element of A is finite and, for BigFloat and WideFloat, has an exponent within ±2^24 (`_isfin`), threaded for large arrays
(2026-12-12 review: the Ozaki paths treated NaN and ±Inf as 0, BigFloat exponents far below as 0, and wrote exponents
beyond MPFR's range; such inputs now go to `gemm_mt!`, which computes as the generic product does).
"""
_allfinite(A::AbstractMatrix) = _all_of(_isfin, A)

"Whether f holds for every element of A, threaded over columns for large arrays."
function _all_of(f, A::AbstractMatrix)
    n = size(A, 2); nt = _nthreads()
    (nt == 1 || length(A) < 1 << 16) && return all(f, A)
    ok = Threads.Atomic{Bool}(true)
    @_threads for j in 1:n
        ok[] || continue
        all(f, view(A, :, j)) || (ok[] = false)
    end
    ok[]
end
_isfin(x) = isfinite(x)
# MPFR marks zero, NaN and ±Inf by the exponents MPFR_EXP_MIN + 1, + 2 and + 3: one load instead of two ccalls. The
# scaled integers of the Ozaki paths need |exponent| < 2^40 (`_row_scale`), those on the digits of WideFloats.jl 2^25 (`_fld52`); zero is fine.
const _EXPLIM = 1 << 24
_isfin(x::WideFloat) = _fincode(x) == 0
_isfin(x::BigFloat) = (e = x.exp; e == typemin(Clong) + 1 || -_EXPLIM < e < _EXPLIM)
_isfin(x::Union{PElem,Ptr{BigFloat}}) = (e = _mpfr_exp(x); e == _EZERO || -_EXPLIM < e < _EXPLIM)  # SymPacked, PackedMatrix

# 0: finite with |exponent| < 2^24 (or zero); 1: NaN or ±Inf; 2: finite, exponent beyond ±2^24 (review 2026-12-12
# afternoon R1: the Cholesky entries returned false, "not positive definite", for such finite matrices).
_fincode(x) = isfinite(x) ? 0 : 1
_fincode(x::BigFloat) = _fincode_exp(x.exp)
_fincode(x::WideFloat) = _fincode_exp(_mpfr_exp(x))
_fincode(x::Union{PElem,Ptr{BigFloat}}) = _fincode_exp(_mpfr_exp(x))
_fincode_exp(e) = e == _EZERO || -_EXPLIM < e < _EXPLIM ? 0 : e <= _EZERO + 2 ? 1 : 2

"`C` must not be `A` or `B` (2026-12-12 review: wrong results, depending on the size)."
_check_dense_out(C) = C isa SymPacked && throw(ArgumentError(   # (i, j) and (j, i) are one element: updated twice
    "the output C must be a dense matrix or a view of one, not SymPacked"))
_check_alias(C, A, B) = (C === A || C === B) &&
    throw(ArgumentError("the output C must not be the same array as A or B (use a copy)"))

"""
    gemm_ozaki!(C, A, B; sub=false, wc=256, backend=:auto, times=nothing) -> C

C ← C + A B (C − A B with `sub=true`) with the Ozaki scheme. A is M×K, B is K×N; views are fine.
BigFloat and MultiFloat; BigFloat C gets new element objects first unless `set_bigfloat_entry!(:shared)`.
Each element's error is at most max_k|A_ik|·max_k|B_kj|·2^{−bits−6} plus the final rounding to C (|C_ij|·2^{−bits}),
where bits is 53N for Float64xN and the precision of C[1, 1] for BigFloat (give C one precision). B is processed wc
columns at a time (a hint for backends other than `:blas`). C must not be the same array as A or B (ArgumentError), nor
share memory with them. With a NaN or ±Inf in A or B the product is computed by `gemm_mt!` (NaN and Inf propagate as in
the generic product), and so are BigFloat inputs with exponents beyond ±2^40. C must be a dense matrix or a view of
one (`SymPacked` would get its off-diagonal elements twice: ArgumentError).

`backend` chooses the exact residue products: `:blas` (Float64 dgemm, primes below about 2^21), `:sme` (Arm SME
int16 → int64 outer products, primes below 2^16; see `has_sme`), `:ifma` (x86 AVX-512 IFMA, primes below 2^52; see
`has_ifma`), or `:auto` (`:sme`, else `:ifma`, else `:blas`, by availability). `:int8` computes the products of GPU INT8
tensor cores (Int8 residues for pairwise coprime moduli ≤ 256, exact Int32 sums) on the CPU as a reference, up to about
150–165 bits (fewer for longer K); `:int8_mixed` adds primes below 2^14 split into two Int8 digits (3 Int8 products each,
Karatsuba) for any precision; `:int8_cuda` runs the Int8 products with cuBLAS after `using CUDA` (not run on a GPU yet; the
mixed moduli with `HighPrecisionLinearAlgebra._INT8_MIXED[] = true`). See src/ozaki/int8.jl.
`times = Dict{Symbol,Float64}()` receives the seconds of each phase (`:residues`, `:products`, `:reconstruction`). With
`:sme` the products overlap the other phases (their sum exceeds the total); `:stall` is the time the CPU threads waited
for the SME products.
"""
function gemm_ozaki!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T};
                     sub::Bool=false, wc::Int=256, backend::Symbol=:auto, times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    _gemm_ozaki_any!(_Factors(C, A, B), sub, wc, backend, times)
    C
end

"""
The matrices of a product C ± A B, of any types. Matrices, views and transposes in the places of C, A and B make many combinations. The functions
that take this struct are compiled once for all of them, and call those that read A or B or write C (compiled for each type alone) by `_late`.
"""
struct _Factors; C::AbstractMatrix; A::AbstractMatrix; B::AbstractMatrix; end

function _gemm_ozaki_any!(X0::_Factors, sub::Bool, wc::Int, backend::Symbol, times)
    C0 = X0.C; A0 = X0.A; B0 = X0.B
    _bf_outer(C0) && return _bf_entry(() -> _gemm_ozaki_any!(X0, sub, wc, backend, times), C0)
    M1, K = size(A0)::Tuple{Int,Int}; K2, N = size(B0)::Tuple{Int,Int}
    K == K2 && size(C0) == (M1, N) || throw(DimensionMismatch("C $(size(C0)) ≠ A $(size(A0)) × B $(size(B0))"))
    _check_alias(C0, A0, B0); _check_dense_out(C0)
    wc > 0 || throw(ArgumentError("wc = $wc: the column block must be positive"))
    (M1 == 0 || N == 0 || K == 0) && return _late(_crt_init!, C0)
    X = _Factors(_block(C0), _block(A0), _block(B0)); (; C, A, B) = X
    plain(f, args...; kw...) = _crt_plain(() -> _late(f, args...; kw...), C)        # paths that add into C
    _late(_allfinite, A)::Bool && _late(_allfinite, B)::Bool || return plain(gemm_mt!, C, A, B; sub)
    backend === :auto && (backend = _auto_backend(); backend === :sme && K >= 2^22 && (backend = :blas))   # SME: K < 2^22
    if backend === :sme
        has_sme() || throw(ArgumentError("SME residue products are not available (see has_sme)"))
        _late(_gemm_ozaki_sme!, C, A, B, sub, wc, times)
    elseif backend === :ifma
        _ifma_ok() || throw(ArgumentError("IFMA residue products are not available (see has_ifma)"))
        plain(_wide_ifma_gemm(C, A, B, K) ? _gemm_wide_ifma! : _gemm_ozaki_ifma!, C, A, B, sub, wc, times)
    elseif backend in (:int8, :int8_mixed, :int8_cuda)
        plain(_gemm_ozaki_int8!, C, A, B, sub, wc, times, Val(backend === :int8_cuda ? :cuda : :cpu); mixed=backend === :int8_mixed || _INT8_MIXED[])
    elseif backend === :blas
        bits = _late(_nbits, C)::Int
        _wide_gemm(C, bits) ? _late(_gemm_ozaki_wide!, X, sub, wc, times, _wide_val(bits)) : _late(_gemm_ozaki_blas!, C, A, B, sub, wc, times)
    else
        throw(ArgumentError("unknown backend $backend"))
    end
    nothing
end

"`gemm_ozaki!` with dgemm products and the reconstruction of ozaki/reconstruct.jl."
function _gemm_ozaki_blas!(C, A, B, sub::Bool, wc::Int, times)
    M1, K = size(A); N = size(B, 2); bits = _nbits(C)
    cp, offA, offB = _crt_offsets(_input_bits(A, B, bits, K), K); nm = length(cp.p); nt = _nthreads()
    rts = [_ResTmp(cp, K) for _ in 1:nt]; tmps = [_CrtTmp(cp, bits) for _ in 1:nt]
    wc = min(wc, N)
    FA = _calloc_array(Float64, K, M1, nm); FB = _calloc_array(Float64, K, wc, nm); G = _calloc_array(Float64, M1, wc, nm)
    eA = zeros(Int, M1); eB = zeros(Int, wc)
    try
        _with_blas_threads(1) do
            _timed(times, :residues) do                    # offA, offB > 0: scales raised for inputs with fewer bits
                getA = (i, k) -> _el(A, i, k)
                offA > 0 && _row_scales!(eA, getA, 1:M1, K, offA)
                _gres!(FA, eA, getA, 1:M1, K, cp, rts; fixed=offA > 0)
            end
            rbs = collect(Iterators.partition(1:M1, cld(M1, _gemm_split(nm, nt, M1))))
            for j0 in 1:wc:N
                j1 = min(j0 + wc - 1, N); nc = j1 - j0 + 1
                _timed(times, :residues) do
                    getB = (j, k) -> _el(B, k, j0 + j - 1)
                    offB > 0 && _row_scales!(eB, getB, 1:nc, K, offB)
                    _gres!(FB, eB, getB, 1:nc, K, cp, rts; fixed=offB > 0)
                    if !sub                                    # reconstruction subtracts, so flip B's residues to add
                        @inbounds for m in 1:nm, j in 1:nc
                            @simd for k in 1:K; FB[k, j, m] = -FB[k, j, m]; end
                        end
                    end
                end
                _timed(times, :products) do
                    @sync for m in 1:nm, rb in rbs
                        @_spawn _residue_gemm!(view(G, rb, 1:nc, m), view(FA, :, rb, m), view(FB, :, 1:nc, m))
                    end
                end
                _timed(times, :reconstruction) do
                    _recon_blocks!(tmps, M1, nc) do tmp, i1, i2, j
                        _crt_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j], cp, tmp, view(G, i1:i2, j, :))
                    end
                end
            end
        end
    finally
        _free_array!(FA); _free_array!(FB); _free_array!(G)
    end
    C
end

"""
Memory budget of one SME product besides A, B and C (`_sme_bytes`: A's and B's packed residues and the Int64 sums G), as
a fraction of `Sys.total_memory()`: above it the product runs over blocks of rows of A (`_gemm_ozaki_sme!`). An eighth
(4.3 GB on a 32 GB machine) leaves Float64x4 products up to M = K = N ≈ 7200 and Float64x2 up to ≈ 9400 in one block.
"""
const _SME_MEMFRAC = Ref(0.125)

"""
If positive, also a bound on A's packed residues (nm · M · K · 2 bytes) of one block of rows; tests set it small to
exercise the blocks (benchmark/gemm/row_blocks.jl to time them).
"""
const _SME_A_BYTES = Ref(0)
_sme_mem_budget() = floor(Int, _SME_MEMFRAC[] * Sys.total_memory())

"""
Bytes that `_gemm_ozaki_sme_rows!` allocates for M rows of A, N columns of B and inner length K with nm primes (as it
sizes them): A's residues nm·⌈M/32⌉·32·⌈K/4⌉·4·2, B's residues for nbuf blocks of w columns nbuf·nm·w·⌈K/4⌉·4·2, the
sums G nbuf·⌈M/32⌉·32·w·nm·8 (w = `_sme_wc`, nbuf = 3 when A's residues are made in steps and B has three blocks or
more, else 2). The reconstruction's scratch (per thread, a few rows) and the scales (8(M + N)) are left out.
"""
function _sme_bytes(M::Int, N::Int, K::Int, nm::Int, wc::Int)
    kg = cld(K, 4); mp = cld(M, _SME_MR); w = _sme_wc(wc, M, N, nm)
    nbuf = M >= 1536 && cld(N, w) >= 3 ? 3 : 2
    pa = nm * mp * kg * 4_SME_MR * 2
    pb = nbuf * nm * (w ÷ _SME_NR) * kg * 4_SME_NR * 2
    g = nbuf * _SME_MR * mp * w * nm * 8
    pa + pb + g
end

"""
Rows of A per block of `_gemm_ozaki_sme!` (whole panels of 32 rows, equal blocks): all M rows when `_sme_bytes` stays
within the budget (and A's residues within `_SME_A_BYTES`), else the fewest blocks that do, down to one panel per block.
Also the most columns of B per pipeline block (`wc`): narrower blocks (128, 64) only when even one panel per block of rows
does not fit (long inner products: B's residues nbuf·nm·w·K·2 bytes).
"""
function _sme_blocks(M::Int, N::Int, K::Int, nm::Int, wc::Int)
    budget = _sme_mem_budget(); acap = _SME_A_BYTES[]; h1 = min(M, _SME_MR)
    fa(h) = acap <= 0 || nm * cld(h, _SME_MR) * _SME_MR * cld(K, 4) * 4 * 2 <= acap
    for w in (wc, 128, 64)
        w <= wc || continue
        for nb in 1:cld(M, _SME_MR)
            h = nb == 1 ? M : cld(cld(M, nb), _SME_MR) * _SME_MR
            fa(h) && _sme_bytes(h, N, K, nm, w) <= budget && return (h, w)
        end
        fa(h1) || return (h1, wc)                     # (only A's bound not met: one panel per block)
    end
    (h1, min(wc, 64))
end

"""
SME residue products for C ± A B. A's residues (nm · M · K · 2 bytes, 15 GiB for Float64x4 at M = K = 16000 with 31
primes) are kept whole for all column blocks of B; with B's residues and the sums G they take memory besides A, B and C
(`_sme_bytes`: 5.0 GB for Float64x4 at M = K = N = 8000). Above the budget (`_SME_MEMFRAC`) they are made for blocks
of rows of A instead: each block is one call of `_gemm_ozaki_sme_rows!`, which recomputes B's residues (at M = 8000 in
3 or 5 blocks that extra work stays hidden behind the SME products: 8.1–8.5 s either way).
The input bits, and so the primes and the raise of the scales, come from the whole A and B (`_input_bits`), and row and
column scales depend only on the row of A and the column of B, so the result is the same bits as without blocks.
"""
function _gemm_ozaki_sme!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool, wc::Int, times=nothing) where {T}
    M1, K = size(A); N = size(B, 2)
    K < 2^22 || throw(ArgumentError("inner length $K too long for the SME path"))
    ibits = _input_bits(A, B, _nbits(C), K)
    nm = length(_crt_offsets(ibits, K; pbits=16)[1].p)
    h, wc = _sme_blocks(M1, N, K, nm, wc)                             # rows per block: whole panels of A
    h >= M1 && return _gemm_ozaki_sme_rows!(C, A, B, sub, wc, times, ibits)
    from = _CRT_FROM[]                                                  # a matrix: the same rows of it
    for r0 in 1:h:M1
        r = r0:min(M1, r0 + h - 1)
        f = () -> _gemm_ozaki_sme_rows!(view(C, r, :), view(A, r, :), B, sub, wc, times, ibits)
        from isa AbstractMatrix ? Base.ScopedValues.with(f, _CRT_FROM => view(from, r, :)) : f()
    end
    C
end

"""
`gemm_ozaki!` with SME residue products, in a pipeline of steps (`_sme_pipeline`): the SME products of one step (Int64
sums in G) run while the CPU threads reconstruct the previous step and compute the residues of the next one. B is
processed w columns at a time (two or three buffers for its residues and for G). The first one or two blocks of columns
are split by rows of A into `na` steps, so that the residues of A (packed as Int16 panels, all kept for the rows of this call) are computed while
the first products run; the last block is split likewise, so that little reconstruction follows the last products.
"""
function _gemm_ozaki_sme_rows!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool, wc::Int, times=nothing,
                               ibits::Tuple{Int,Int}=(_nbits(C), _nbits(C))) where {T}
    M1, K = size(A); N = size(B, 2)
    K < 2^22 || throw(ArgumentError("inner length $K too long for the SME path"))   # |Σ| < K·2^30 < 2^53 (exact in Float64)
    bits = _nbits(C); cp, offA, offB = _crt_offsets(ibits, K; pbits=16); nm = length(cp.p)  # ibits: `_input_bits`
    tmps = [_CrtTmp(cp, bits) for _ in 1:_nthreads()]
    kg = cld(K, 4); mp = cld(M1, _SME_MR); astride = kg * 4_SME_MR; bstride = kg * 4_SME_NR
    w = _sme_wc(wc, M1, N, nm); j0s = 1:w:N; nb = length(j0s); ncol(b) = min(w, N - j0s[b] + 1)
    na = M1 >= 1536 ? 4 : 1                                # A's residues in steps: 1–4% faster at M = 2000, slower when small
    # Steps (tiles of G, chunk of A's rows and blocks of B whose residues are prepared during the previous step). While
    # A's residues are computed (the first na steps) the products of one block of B were shorter than that CPU work and
    # the SME unit idled; with `dual` those steps also multiply by the second block of B (a third buffer for G and B's
    # residues). The last block is split by rows too, so that only a quarter of its reconstruction follows the last
    # products.
    dual = na > 1 && nb >= 3
    nbuf = dual ? 3 : 2
    pas = [((a - 1) * mp) ÷ na:(a * mp) ÷ na - 1 for a in 1:na]    # panels of A in step a ≤ na
    steps = Tuple{Vector{Tuple{UnitRange{Int},Int}},Int,Vector{Int}}[]
    for a in 1:na
        tiles = dual ? [(pas[a], 1), (pas[a], 2)] : [(pas[a], 1)]
        push!(steps, (tiles, a, a > 1 ? Int[] : dual ? [1, 2] : [1]))   # B's second block later: SME idles in step 1
    end
    for b in (dual ? 3 : 2):nb
        if b == nb && na > 1
            for a in 1:na; push!(steps, ([(pas[a], b)], 0, a == 1 ? [b] : Int[])); end
        else
            push!(steps, ([(0:mp-1, b)], 0, [b]))
        end
    end
    # The work arrays (about 1.7 GiB for 1024 bits at M = N = K = 2000) come from calloc and are freed at the end: as GC
    # allocations they triggered a full collection in most calls, which costs 0.05–0.15 s when A, B and C hold millions of
    # BigFloats.
    PA = [_calloc_array(Int16, mp * astride) for _ in 1:nm]
    PB = [[_calloc_array(Int16, (w ÷ _SME_NR) * bstride) for _ in 1:nm] for _ in 1:nbuf]
    G = [_calloc_array(Int64, _SME_MR * mp, w, nm) for _ in 1:nbuf]
    eA = zeros(Int, M1); eB = zeros(Int, N)
    buf(b) = 1 + (b - 1) % nbuf                            # steps running at the same time never share a buffer
    resA(a) = _sme_residues!(PA, eA, (i, k) -> _el(A, i, k), M1, K, cp, _SME_MR; panels=pas[a], eoff=offA)
    function resB(b)                                       # residues of B's blocks; reconstruction subtracts: flip to add
        j0 = j0s[b]
        _sme_residues!(PB[buf(b)], view(eB, j0:j0+ncol(b)-1), (j, k) -> _el(B, k, j0 + j - 1), ncol(b), K,
                       cp, _SME_NR; sg=sub ? 1.0 : -1.0, eoff=offB)
    end
    function prep!(s)
        _, a, bs = steps[s]
        if a > 0 && !isempty(bs) && length(pas[a]) < _nthreads()
            # few panels of A (small products) leave threads idle: A's and B's residues at the same time
            @sync begin
                @_spawn resA(a)
                for b in bs; @_spawn resB(b); end
            end
        else
            a > 0 && resA(a)
            foreach(resB, bs)
        end
    end
    function jobs!(s)
        jobs = _SmeJob[]
        for (ps, b) in steps[s][1]
            np = cld(ncol(b), _SME_NR); u = buf(b); p0 = first(ps)
            for m in 1:nm
                Gm = view(G[u], :, :, m)
                _sme_jobs!(jobs, pointer(Gm) + 8 * p0 * _SME_MR, stride(Gm, 2), pointer(PA[m]) + 2 * p0 * astride, astride,
                           pointer(PB[u][m]), bstride, length(ps), np, kg)
            end
        end
        jobs
    end
    function post!(s)
        for (ps, b) in steps[s][1]
            r0 = first(ps) * _SME_MR; nr = min(M1, (last(ps) + 1) * _SME_MR) - r0
            j0 = j0s[b]; Gu = G[buf(b)]
            _recon_blocks!(tmps, nr, ncol(b)) do tmp, i1, i2, j
                i1 += r0; i2 += r0
                _crt_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j0 + j - 1], cp, tmp,
                                view(Gu, i1:i2, j, :))
            end
        end
    end
    try
        _with_blas_threads(1) do
            _sme_pipeline(prep!, jobs!, post!, length(steps), times, Float64(nm) * M1 * N * K)
        end
    finally                                                # the pipeline has waited for all SME jobs (also on error)
        foreach(_free_array!, PA); foreach(v -> foreach(_free_array!, v), PB); foreach(_free_array!, G)
    end
    C
end

"""
`gemm_ozaki!` with IFMA residue products (primes below 2^52, src/ozaki/ifma.jl): residues of A in tiles of 16 rows and
of B (wc columns at a time) in packs of 6 columns, the 16×6 kernel `_ifma_k16x6!` accumulating the low and high 52 bits
of the products (reduced modulo p every `_IFMA_KMAX` terms), and the reconstruction of the IFMA Cholesky path.
About 2.5 times fewer primes than the dgemm path (52 against about 21 bits each).
"""
function _gemm_ozaki_ifma!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool, wc::Int, times=nothing) where {T}
    M1, K = size(A); N = size(B, 2)
    bits = _nbits(C); ib = _input_bits(A, B, bits, K); hi = max(ib...)     # primes by the input bits (`_crt_offsets`)
    cp = _ifma_params(hi, K; lo=min(ib...)); offA = hi - ib[1]; offB = hi - ib[2]; nm = length(cp.p); nt = _nthreads()
    nT = cld(M1, 16); w = min(6cld(wc, 6), 6cld(N, 6)); nct = w ÷ 6
    v = Val(A[1, 1] isa MultiFloat)
    AT = [zeros(UInt64, 16, K, nm) for _ in 1:nT]; BT = [zeros(UInt64, 16, K, nm) for _ in 1:cld(w, 16)]
    Bp = [zeros(UInt64, 6K * nct) for _ in 1:nm]
    Gl = zeros(UInt64, 16nT, w, nm); Gh = zeros(UInt64, 16nT, w, nm)
    tmps = [_IfmaTmp(cp, bits) for _ in 1:nt]
    up(x, off) = x == typemin(Int) ? x : x + off              # scales raised for inputs with fewer bits
    eA = [up(_row_scale((i, k) -> _el(A, i, k), i, K, v), offA) for i in 1:M1]
    nz(e) = [x == typemin(Int) ? 0 : x for x in e]           # zero rows: any scale (their residues are 0)
    km = _IFMA_KMAX[]; kc = _ifma_kc(K, km)
    chunks = collect(Iterators.partition(1:nT, cld(nT, clamp(cld(_IFMA_TASKS[] * nt, nm), 1, nT))))
    _with_blas_threads(1) do
        _timed(times, :residues) do; _ifma_res!((; LT=AT), A, 1, 1:K, nz(eA), cp); end
        for j0 in 1:w:N
            nc = min(w, N - j0 + 1)
            Bv = transpose(view(B, :, j0:j0+nc-1))
            eB = [up(_row_scale((j, k) -> @inbounds(Bv[j, k]), j, K, v), offB) for j in 1:nc]
            _timed(times, :residues) do
                for t in BT; fill!(t, 0); end
                _ifma_res!((; LT=BT), Bv, 1, 1:K, nz(eB), cp)
                @sync for m in 1:nm                            # pack B; reconstruction subtracts, so negate unless sub
                    @_spawn begin
                        P = Bp[m]; p = cp.p[m]
                        @inbounds for jt in 1:nct, jj in 1:6
                            c = 6(jt - 1) + jj; o = jj + 6K * (jt - 1)
                            if c <= nc
                                L = BT[(c - 1) >> 4 + 1]; r = (c - 1) & 15 + 1
                                for k in 1:K
                                    x = L[r, k, m]
                                    P[o + 6(k - 1)] = sub || x == 0 ? x : p - x
                                end
                            else
                                for k in 1:K; P[o + 6(k - 1)] = 0; end
                            end
                        end
                    end
                end
            end
            _timed(times, :products) do
                @sync for m in 1:nm, ch in chunks
                    @_spawn _ifma_gemm_chunk!(Gl, Gh, AT, Bp[m], m, ch, K, nct, kc, km, cp)
                end
            end
            _timed(times, :reconstruction) do
                _recon_blocks!(tmps, M1, nc) do tmp, i1, i2, j
                    _ifma_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j], cp, tmp, Gl, Gh, i1 - 1, j)
                end
            end
        end
    end
    C
end

"Products of prime m for the row tiles `ch` and all packs of 6 columns, over K in blocks of kc, reducing every km terms."
function _ifma_gemm_chunk!(Gl, Gh, AT, Bpm, m, ch, K, nct, kc, km, cp, k1::Int=0)     # the columns k1+1:k1+K of A
    ldg = size(Gl, 1); w = size(Gl, 2)
    GC.@preserve Gl Gh Bpm begin
        pG0 = 8 * (m - 1) * ldg * w; cnt = 0
        for k0 in 0:kc:K-1
            kn = min(kc, K - k0)
            if cnt + kn > km                                   # reduce before lo/hi can overflow
                @inbounds for t in ch, jj in 1:w, ii in 16(t-1)+1:16t; _ifma_norm!(Gl, Gh, ii, jj, m, cp); end
                cnt = 1
            end
            for t in ch
                L = AT[t]
                GC.@preserve L begin
                    pA0 = pointer(L) + 128 * ((m - 1) * size(L, 2) + k1 + k0)
                    for jt in 1:nct
                        off = 8 * (16(t - 1) + 6(jt - 1) * ldg)
                        _ifma_k16x6!(pointer(Gl) + pG0 + off, pointer(Gh) + pG0 + off, ldg, pA0,
                                     pointer(Bpm) + 8 * (6K * (jt - 1) + 6k0), kn, k0 > 0)
                    end
                end
            end
            cnt += kn
        end
    end
    nothing
end

"""
    gemm_ozaki1!(C, A, B; sub=false, wc=256, backend=:auto, exact=false, times=nothing) -> C

C ← C + A B (C − A B with `sub=true`) with Ozaki scheme I (splitting into slices; see `src/ozaki/slices.jl`). The inputs
are scaled to the same integers as in `gemm_ozaki!` and split into s slices of β bits; the products of slices with
a + b = d are one exact product each. `exact=true` computes all s² slice products (bit-identical to `gemm_ozaki!`),
otherwise the s(s+1)/2 with a + b ≤ s + 1 (same error bound up to a factor of about 2). `backend`: `:blas` (Float64
dgemm, β ≈ (53 − log2 K − log2 s)/2), `:sme` (int16 slices, β = 16) or `:auto`. Provided for comparison: the residue
scheme `gemm_ozaki!` needs O(bits) products against O(bits²) here.
"""
function gemm_ozaki1!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T};
                      sub::Bool=false, wc::Int=256, backend::Symbol=:auto, exact::Bool=false, times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    _bf_outer(C) && return _bf_entry(() -> gemm_ozaki1!(C, A, B; sub, wc, backend, exact, times), C)
    M1, K = size(A); K2, N = size(B)
    K == K2 && size(C) == (M1, N) || throw(DimensionMismatch("C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    _check_alias(C, A, B); _check_dense_out(C)
    wc > 0 || throw(ArgumentError("wc = $wc: the column block must be positive"))
    (M1 == 0 || N == 0 || K == 0) && return C
    _allfinite(A) && _allfinite(B) || return gemm_mt!(C, A, B; sub)     # NaN and ±Inf propagate (see gemm_ozaki!)
    bits = _nbits(C); nt = _nthreads()
    # SME needs K·s < 2^22 (s slices of 16 bits): longer products go to :blas (2026-12-12 review)
    backend === :auto && (backend = has_sme() && K * _SliceParams(bits, K; β=16, exact).s < 2^22 ? :sme : :blas)
    if backend === :sme
        has_sme() || throw(ArgumentError("SME products are not available (see has_sme)"))
        sp = _SliceParams(bits, K; β=16, exact)
        return _late(_gemm_ozaki1_sme!, C, A, B, sub, wc, sp, times)
    end
    backend === :blas || throw(ArgumentError("unknown backend $backend"))
    sp = _SliceParams(bits, K; exact); s = sp.s; nd = sp.dmax - 1
    rts = [_ResTmp(sp, K) for _ in 1:nt]; tmps = [_CrtTmp(0, sp.nq, bits) for _ in 1:nt]
    wc = min(wc, N)
    FA = _calloc_array(Float64, s * K, M1); FB = _calloc_array(Float64, s * K, wc); S = _calloc_array(Float64, M1, wc, nd)
    eA = zeros(Int, M1); eB = zeros(Int, wc)
    try
        _with_blas_threads(1) do
            _timed(times, :residues) do; _slices!(FA, eA, (i, k) -> _el(A, i, k), 1:M1, K, sp, rts); end
            rbs = collect(Iterators.partition(1:M1, cld(M1, _gemm_split(nd, nt, M1))))
            for j0 in 1:wc:N
                j1 = min(j0 + wc - 1, N); nc = j1 - j0 + 1
                _timed(times, :residues) do         # B's slices in the order s … 1; negated: reconstruction subtracts
                    _slices!(FB, eB, (j, k) -> _el(B, k, j0 + j - 1), 1:nc, K, sp, rts; rev=true, neg=!sub)
                end
                _timed(times, :products) do
                    @sync for d in 2:sp.dmax, rb in rbs
                        a0 = _alo(sp, d); n = _npairs(sp, d); b0 = s - (d - a0)    # stacked index of b = d − a0 in FB
                        @_spawn BLAS.gemm!('T', 'N', 1.0, view(FA, a0*K-K+1:(a0+n-1)*K, rb), view(FB, b0*K+1:(b0+n)*K, 1:nc),
                                                  0.0, view(S, rb, 1:nc, d - 1))
                    end
                end
                _timed(times, :reconstruction) do
                    _recon_blocks!(tmps, M1, nc) do tmp, i1, i2, j
                        _slice_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j], sp, tmp, view(S, i1:i2, j, :))
                    end
                end
            end
        end
    finally
        _free_array!(FA); _free_array!(FB); _free_array!(S)
    end
    C
end

"""
`gemm_ozaki1!` with SME int16 slices (β = 16): one SME product per d over the stacked slice blocks; B's blocks of columns
in a pipeline as in `_gemm_ozaki_sme!`.
"""
function _gemm_ozaki1_sme!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool, wc::Int,
                           sp::_SliceParams, times=nothing) where {T}
    M1, K = size(A); N = size(B, 2); s = sp.s; nd = sp.dmax - 1
    K * s < 2^22 || throw(ArgumentError("inner length $K too long for the SME path"))
    bits = _nbits(C)
    tmps = [_CrtTmp(0, sp.nq, bits) for _ in 1:_nthreads()]
    kg = cld(K, 4); mp = cld(M1, _SME_MR)
    w = _sme_wc(wc, M1, N, nd); j0s = 1:w:N; ncol(b) = min(w, N - j0s[b] + 1)
    PA = Vector{Int16}(undef, mp * s * kg * 4_SME_MR)
    PB = [Vector{Int16}(undef, (w ÷ _SME_NR) * s * kg * 4_SME_NR) for _ in 1:2]
    S = [Array{Int64,3}(undef, _SME_MR * mp, w, nd) for _ in 1:2]
    eA = zeros(Int, M1); eB = zeros(Int, N)
    astride = s * kg * 4_SME_MR; bstride = s * kg * 4_SME_NR
    # Data-dependent: slices below the last nonzero one of A (sa) or of B's block (sb[b]) are zero, so the products are
    # computed only for a ≤ sa, b ≤ sb[b] and d = a + b ≤ dl(b) (the same result bits: the skipped products are zero).
    sa = Ref(s); sb = fill(s, length(j0s))
    dl(b) = sa[] == 0 || sb[b] == 0 ? 1 : min(sp.dmax, sa[] + sb[b])      # 1: no products (A or the block of B is zero)
    function prep!(b)                          # B's slices in the order s … 1; negated: reconstruction subtracts
        j0 = j0s[b]; u = 1 + (b - 1) % 2
        _sme_slices!(PB[u], view(eB, j0:j0+ncol(b)-1), (j, k) -> _el(B, k, j0 + j - 1), ncol(b), K, sp, _SME_NR;
                     rev=true, neg=!sub)
        sb[b] = _top_slice(PB[u], cld(ncol(b), _SME_NR), s, kg * 4_SME_NR, true)
    end
    function jobs!(b)
        jobs = _SmeJob[]; np = cld(ncol(b), _SME_NR); u = 1 + (b - 1) % 2
        for d in 2:dl(b)
            a0 = _alo(sp, d); n = _npairs(sp, d)
            lo = max(a0, d - sb[b]); hi = min(a0 + n - 1, sa[])        # nonempty for d ≤ dl(b)
            Sd = view(S[u], :, :, d - 1)
            _sme_jobs!(jobs, pointer(Sd), stride(Sd, 2), pointer(PA) + 2 * (lo - 1) * kg * 4_SME_MR, astride,
                       pointer(PB[u]) + 2 * (s - (d - lo)) * kg * 4_SME_NR, bstride, mp, np, (hi - lo + 1) * kg)
        end
        jobs
    end
    function post!(b)
        j0 = j0s[b]; Su = S[1 + (b - 1) % 2]; dlb = dl(b)
        _recon_blocks!(tmps, M1, ncol(b)) do tmp, i1, i2, j
            _slice_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j0 + j - 1], sp, tmp,
                              view(Su, i1:i2, j, :), dlb)
        end
    end
    _with_blas_threads(1) do
        _timed(times, :residues) do
            _sme_slices!(PA, eA, (i, k) -> _el(A, i, k), M1, K, sp, _SME_MR)
            sa[] = _top_slice(PA, mp, s, kg * 4_SME_MR, false)
        end
        GC.@preserve PA PB S _sme_pipeline(prep!, jobs!, post!, length(j0s), times,
                                                   Float64(sum(d -> _npairs(sp, d), 2:sp.dmax)) * M1 * N * K)
    end
    C
end

"""
    gemm_mt!(C, A, B; sub=false) -> C

C ← C ± A B in extended precision (BigFloat via mpfr_fma). Threads split the columns of C, or the rows, or (small C, long
inner products) the inner dimension with partial sums (then M×N partial sums per thread are allocated). C must be a dense
matrix or a view of one (not `SymPacked` or `PackedMatrix`), and not the same array as A or B.
"""
function gemm_mt!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}; sub::Bool=false) where {T}
    _bf_outer(C) && return _bf_entry(() -> gemm_mt!(C, A, B; sub), C)
    M1, K = size(A); N = size(B, 2)
    size(B, 1) == K && size(C) == (M1, N) || throw(DimensionMismatch("C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    _check_alias(C, A, B)
    C isa PackedMatrix && throw(ArgumentError(   # getindex returns copies: nothing would be written
        "gemm_mt!: C must be a dense matrix or a view of one, not $(nameof(typeof(C)))"))
    _check_dense_out(C)
    nt = _nthreads()
    if nt == 1 || M1 * N * K < _MIN_WORK
        _gemm_part!(C, A, B, 1:M1, 1:K, 1:N, sub)
    elseif N >= nt || M1 >= 4nt
        _foreach_chunk(r -> N >= nt ? _gemm_part!(C, A, B, 1:M1, 1:K, r, sub) : _gemm_part!(C, A, B, r, 1:K, 1:N, sub), 1:(N >= nt ? N : M1))
    else
        parts = collect(Iterators.partition(1:K, cld(K, nt)))
        Ps = [_zeros_like(C, M1, N) for _ in parts]
        @sync for (q, ks) in enumerate(parts)
            @_spawn _late(_gemm_part!, Ps[q], A, B, 1:M1, ks, 1:N, false)
        end
        for P in Ps; _addto!(C, P, sub); end
    end
    C
end

"The terms k in `ks` of the elements (i, j), i in `is` and j in `js`, of C ± A B."
function _gemm_part!(C, A, B, is, ks, js, sub)
    @inbounds for j in js, k in ks
        b = sub ? -B[k, j] : B[k, j]
        for i in is; C[i, j] += A[i, k] * b; end
    end
end

function _gemm_part!(C::AbstractMatrix{BigFloat}, A::AbstractMatrix{BigFloat}, B::AbstractMatrix{BigFloat}, is, ks, js, sub)
    nb = BigFloat(; precision=_prec(C))
    @inbounds for j in js, k in ks
        sub ? mpfr_neg!(nb, B[k, j]) : mpfr_set!(nb, B[k, j])
        for i in is; c = C[i, j]; mpfr_fma!(c, A[i, k], nb, c); end
    end
end

_addto!(C, P, sub) = (sub ? (C .-= P) : (C .+= P); nothing)

function _addto!(C::AbstractMatrix{BigFloat}, P::AbstractMatrix{BigFloat}, sub)
    @inbounds for j in axes(C, 2), i in axes(C, 1)
        c = C[i, j]; sub ? mpfr_sub!(c, c, P[i, j]) : mpfr_add!(c, c, P[i, j])
    end
    nothing
end

_zeros_like(A::AbstractMatrix{T}, m, n) where {T} = zeros(T, m, n)

_zeros_like(A::AbstractMatrix{BigFloat}, m, n) = (p = _prec(A); BigFloat[BigFloat(0; precision=p) for _ in 1:m, _ in 1:n])

"""
    gemm_ozaki_batch!(Cs, As, Bs; sub=false, backend=:auto, times=nothing) -> Cs
    gemm_ozaki_batch!(Cs, As, B; ...)

C_i ← C_i + A_i B_i (C_i − A_i B_i with `sub=true`) for i = 1:length(As), by the Ozaki scheme II as in `gemm_ozaki!`,
with the same result bits as calling `gemm_ozaki!` once per product.

- With one shared right factor `B`, the A_i are stacked into one tall product, so B's residues are made once
  (1.8–3.7 times faster than one call per product for 32 products of M = 100–200).
- With independent B_i on the SME path, products of equal sizes run as the steps of one pipeline: the residues of the next
  product and the reconstruction of the previous one overlap the SME products of the current one (one call of the
  pipeline instead of three stages in a row per product). Without SME many products run at the same time, one thread each.

WideFloat and complex matrices are taken too.
"""
function gemm_ozaki_batch!(Cs::AbstractVector{<:AbstractMatrix{T}}, As::AbstractVector{<:AbstractMatrix{T}},
                           Bs::AbstractVector{<:AbstractMatrix{T}}; sub::Bool=false, backend::Symbol=:auto,
                           times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    _bf_outer(Cs) && return _bf_entry(() -> gemm_ozaki_batch!(Cs, As, Bs; sub, backend, times), Cs...)
    _check_batch(Cs, As, Bs); n = length(As)
    n == 0 && return Cs
    be = backend === :auto ? _auto_backend() : backend
    M1, K = size(As[1]); N = size(Bs[1], 2)
    uniform = all(size(A) == (M1, K) for A in As) && all(size(B) == (K, N) for B in Bs)
    # The pipeline computes all products at the precision of Cs[1] and treats NaN/Inf as 0: only for one precision and
    # finite inputs (2026-12-12 review); otherwise one `gemm_ozaki!` per product.
    same = T !== BigFloat || all(C -> isempty(C) || precision(first(C)) == precision(first(Cs[1])), Cs)
    # one column block per product (G for M1 × N per prime, two buffers); larger products gain little from overlapping
    if be === :sme && has_sme() && n > 1 && uniform && M1 * N <= 1 << 20 && 0 < K < 2^22 && M1 > 0 && N > 0 && same &&
       all(_allfinite, As) && all(_allfinite, Bs)
        return _late(_gemm_ozaki_sme_batch!, Cs, As, Bs, sub, times)
    end
    be in (:sme, :int8) || times !== nothing || return _gemm_each!(Cs, As, Bs; sub, backend=be)
    for i in 1:n
        gemm_ozaki!(Cs[i], As[i], Bs[i]; sub, backend=be, times)
    end
    Cs
end

function _check_batch(Cs, As, Bs)
    n = length(As)
    length(Bs) == n == length(Cs) || throw(DimensionMismatch("$(length(Cs)) C, $n A and $(length(Bs)) B"))
    for (i, (C, A, B)) in enumerate(zip(Cs, As, Bs))
        size(A, 2) == size(B, 1) && size(C) == (size(A, 1), size(B, 2)) ||
            throw(DimensionMismatch("product $i: C $(size(C)) ≠ A $(size(A)) × B $(size(B))"))
    end
end

"One `gemm_ozaki!` per product, at the same time with one thread each unless a C may share memory with another matrix."
function _gemm_each!(Cs, As, Bs; kw...)
    cost = Float64[length(A) * size(B, 2) for (A, B) in zip(As, Bs)]; cs = collect(Cs); as = collect(As); bs = collect(Bs)
    if _batch_apart(cs, as, bs)
        _batch_run(i -> gemm_ozaki!(cs[i], as[i], bs[i]; kw...), cost)
    else
        foreach((C, A, B) -> gemm_ozaki!(C, A, B; kw...), cs, as, bs)
    end
    Cs
end
function _batch_apart(Cs, As, Bs)
    seen = Set{UInt}(); known = true
    for C in Cs, d in Base.dataids(C); known &= !(d in seen); push!(seen, d); end
    known && !any(X -> any(in(seen), Base.dataids(X)), Iterators.flatten((As, Bs))) && return true
    all(i -> !any(j -> i != j && Base.mightalias(Cs[i], Cs[j]), eachindex(Cs)) && !any(X -> Base.mightalias(Cs[i], X), Iterators.flatten((As, Bs))), eachindex(Cs))
end

function gemm_ozaki_batch!(Cs::AbstractVector{<:AbstractMatrix{T}}, As::AbstractVector{<:AbstractMatrix{T}},
                           B::AbstractMatrix{T}; sub::Bool=false, backend::Symbol=:auto,
                           times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    _bf_outer(Cs) && return _bf_entry(() -> gemm_ozaki_batch!(Cs, As, B; sub, backend, times), Cs...)
    n = length(As); K, N = size(B)
    length(Cs) == n || throw(DimensionMismatch("$(length(Cs)) C and $n A"))
    for i in 1:n
        size(As[i], 2) == K && size(Cs[i]) == (size(As[i], 1), N) ||
            throw(DimensionMismatch("product $i: C $(size(Cs[i])) ≠ A $(size(As[i])) × B $(size(B))"))
    end
    n == 0 && return Cs
    # One product of the stacked matrices, unless a C appears twice (then only its last product would survive) or the
    # Cs differ in precision (the stack is computed at the first one's): then one `gemm_ozaki!` per product (2026-12-12 review).
    if !allunique(objectid.(Cs)) || (T === BigFloat && !all(C -> isempty(C) || precision(first(C)) == precision(first(Cs[1])), Cs))
        for i in 1:n; gemm_ozaki!(Cs[i], As[i], B; sub, backend, times); end
        return Cs
    end
    A = reduce(vcat, As); C = reduce(vcat, Cs)            # BigFloat: the same element objects, written back below
    gemm_ozaki!(C, A, B; sub, backend, times)
    r = 0
    for i in 1:n
        m = size(Cs[i], 1); copyto!(Cs[i], view(C, r+1:r+m, :)); r += m
    end
    Cs
end

"Independent products of equal sizes as the steps of one SME pipeline (two buffers of residues and of G)."
function _gemm_ozaki_sme_batch!(Cs, As, Bs, sub::Bool, times)
    n = length(As); M1, K = size(As[1]); N = size(Bs[1], 2)
    bits = _nbits(Cs[1])
    # Primes common to all products, from the input bits of each (`_input_bits`): they cover the largest b_A + b_B, and
    # product s raises A's scales by hi − b_A and B's by hi − b_B (then its integers have at most B_hi + B_lo bits).
    ibs = Vector{Tuple{Int,Int}}(undef, n)                 # one task per product: threaded scans of small matrices cost more
    @_threads for s in 1:n; ibs[s] = _input_bits(As[s], Bs[s], bits, K; threaded=false); end
    hi = maximum(max(ib...) for ib in ibs); lo = min(hi, maximum(sum(ib) for ib in ibs) - hi)
    cp = _crt_params(hi, K; pbits=16, lo); nm = length(cp.p)
    offA = [hi - ib[1] for ib in ibs]; offB = [hi - ib[2] for ib in ibs]
    tmps = [_CrtTmp(cp, bits) for _ in 1:_nthreads()]
    kg = cld(K, 4); mp = cld(M1, _SME_MR); np = cld(N, _SME_NR); astride = kg * 4_SME_MR; bstride = kg * 4_SME_NR
    eAs = [zeros(Int, M1) for _ in 1:n]; eBs = [zeros(Int, N) for _ in 1:n]
    PA = [[_calloc_array(Int16, mp * astride) for _ in 1:nm] for _ in 1:2]
    PB = [[_calloc_array(Int16, np * bstride) for _ in 1:nm] for _ in 1:2]
    G = [_calloc_array(Int64, _SME_MR * mp, np * _SME_NR, nm) for _ in 1:2]
    buf(s) = 1 + (s - 1) % 2               # products s run while post!(s − 1) and then prep!(s + 1) use the other buffer
    # Small products have few panels (A: M1/32, B: N/16), too few for 8 threads: A's and B's residues are made at the
    # same time, and the reconstruction of product s − 1 runs as a task beside them (prep! waits for it, the last post!
    # runs in place). The pipeline's `times` then counts that reconstruction under :residues.
    pending = Ref{Union{Nothing,Task}}(nothing)
    function prep!(s)
        A = As[s]; B = Bs[s]; u = buf(s)
        try
            @sync begin
                @_spawn _sme_residues!(PA[u], eAs[s], (i, k) -> _el(A, i, k), M1, K, cp, _SME_MR; eoff=offA[s])
                _sme_residues!(PB[u], eBs[s], (j, k) -> _el(B, k, j), N, K, cp, _SME_NR; sg=sub ? 1.0 : -1.0, eoff=offB[s])
            end
        finally
            t = pending[]; pending[] = nothing; t === nothing || wait(t)
        end
    end
    function jobs!(s)
        jobs = _SmeJob[]; u = buf(s)
        for m in 1:nm
            Gm = view(G[u], :, :, m)
            _sme_jobs!(jobs, pointer(Gm), stride(Gm, 2), pointer(PA[u][m]), astride, pointer(PB[u][m]), bstride, mp, np, kg)
        end
        jobs
    end
    function recon!(s)
        C = Cs[s]; Gu = G[buf(s)]; eA = eAs[s]; eB = eBs[s]
        _recon_blocks!(tmps, M1, N) do tmp, i1, i2, j
            _crt_sub_block!(C, i1 - 1, j, i2 - i1 + 1, view(eA, i1:i2), eB[j], cp, tmp, view(Gu, i1:i2, j, :))
        end
    end
    function post!(s)
        if s + 1 < n                                       # prep!(s + 2) follows in this step and waits for it
            pending[] = Threads.@spawn recon!(s)
        else
            t = pending[]; pending[] = nothing; t === nothing || wait(t)
            recon!(s)
        end
    end
    try
        _with_blas_threads(1) do
            _sme_pipeline(prep!, jobs!, post!, n, times, Float64(nm) * M1 * N * K * n)
        end
    finally                                                # the pipeline has waited for all SME jobs (also on error)
        foreach(v -> foreach(_free_array!, v), PA); foreach(v -> foreach(_free_array!, v), PB); foreach(_free_array!, G)
    end
    Cs
end

# On the digits of WideFloats.jl: methods in gemm_wide.jl and gemm_wide_ifma.jl.
function _wide_gemm end
function _gemm_ozaki_wide! end
function _wide_ifma_gemm end
function _gemm_wide_ifma! end
