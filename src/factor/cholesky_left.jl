# Left-looking residue Cholesky. The residues of the finished columns of L are kept, and each panel receives the
# contribution of all previous columns as exact per-prime sums, so every element is reconstructed and rounded once.
#
# The right-looking `chol_lower_ozaki!` reconstructs the whole trailing matrix after every panel (about M³/(6nb)
# element reconstructions). Here:
#   - the scale of row i is fixed from the diagonal (|L[i,p]| ≤ √A[i,i] < 2^{e[i]}), so the residues of L[i,p] are
#     computed once, when the column is finished;
#   - the update A[i,c] −= Σ_{p<j1} L[i,p] L[c,p] of panel j1:j2 is one exact residue product per prime over all
#     previous columns (the primes are chosen for inner length K = M), reconstructed and subtracted with one rounding.
# Since there are fewer roundings the result is not bit-identical to `chol_lower_ozaki!` (the error is the same or
# smaller). The residues of L take about M²/2 × (number of primes) × 8 bytes.

"""
    chol_lower_crt_left!(A; nb=256, leaf=16, ozmin=16, wc=128, ifma=has_ifma(), sme=has_sme(), done=0, times=nothing) -> Bool

Left-looking blocked Cholesky with Ozaki scheme II for BigFloat (also `SymPacked`) and MultiFloat; overwrites the
lower triangle with L (same contract as `chol_lower!`) and returns false if A is not positive definite. The residues
of the finished columns of L are kept and every element of L is reconstructed from them once.

The residue products: with `ifma = true` (the default on CPUs with AVX-512 IFMA) 52-bit integer multiply-add with
primes below 2^52; else with `sme = true` (the default on Apple M4 and later, see `has_sme`; `HPLA_SME=0` turns it off)
Arm SME int16 → int64 outer products with primes below 2^16, the residues of L kept as Int16; otherwise Float64 dgemms
with primes below about 2^23. On the IFMA and dgemm paths, matrices of Float64x3, Float64x4, WideFloat or BigFloat up to 1041 bits
from M = 96 on are factored with the digits of WideFloats.jl, eight rows at a time (at `done = 0`; panels of at most 96
columns). On all other paths each panel is factored left-looking in sub-panels of 8 columns, and all agree up
to a small part of the last place. `leaf`, `ozmin` and `wc` are accepted for compatibility and unused.

If a diagonal element is not positive (zero, negative, NaN or ±Inf) before any work, false is returned and A is left
unchanged; a failure found later leaves A partly overwritten, as `chol_lower!`.

Restart (`done = m`): if the leading m×m block holds the factor of A's leading m×m block and rows m+1:M are untouched
(`copy_leading!`), rows m+1:M of the first m columns are computed as A₂₁L₁₁⁻ᵀ (`trsm_lower_ozaki!`) and the remaining
columns are factored left-looking; the work is about ∝ M³ − m³. The result agrees with a full factorization up to
rounding (it is not bit-identical).

`times = Dict{Symbol,Float64}()` receives the seconds spent in each phase: `:products` (residue products over the
previous panels), `:products_panel` (inside a panel; on the SME path most of them run during the other phases and this
is the time the CPU threads wait for them), `:reconstruction`, `:panel` (extended-precision factorization of the
sub-panels) and `:residues`. With the digits of WideFloats.jl: `:copy`, `:products`, `:products_panel`, `:panel` (triangles on
the diagonal) and `:rows` (reconstruction, solve and residues of the rows below, in one pass).

Extra memory (kept for the next call until a full garbage collection, unless it is over 1/32 of the machine's memory): about M²/2 × (number of primes) × 8 bytes for the residues of L (14 primes on the IFMA path and 34 on
the dgemm path for 320 bits), × 2 bytes on the SME path (44 primes).
"""
function chol_lower_crt_left!(A::AbstractMatrix{T}; nb::Int=256, leaf::Int=16, ozmin::Int=16, wc::Int=128,
                              ifma::Bool=has_ifma(), sme::Bool=has_sme(), done::Int=0,
                              times=nothing) where {T<:Union{BigFloat,MultiFloat}}
    _bf_outer(A) && return _bf_entry(() -> chol_lower_crt_left!(A; nb, leaf, ozmin, wc, ifma, sme, done, times), A)
    M = LinearAlgebra.checksquare(A); bits = _nbits(A)
    0 <= done <= M || throw(ArgumentError("done must be in 0:M"))
    done == M && return true
    (c = _lower_code(A, done + 1)) == 0 || return _chol_bad(A, c, done)       # NaN, ±Inf, large exponents: see chol_lower_ozaki!
    nb = max(1, min(nb, M))
    eL = Vector{Int}(undef, M)                    # row scales from the diagonal (rows ≤ done: unused)
    _diag_scales!(eL, A) || return false
    ifma && _ifma_ok() && _wide_chol(A, bits, M, done) && return _late(_chol_left_wide_ifma!, A, eL, bits, nb, times)::Int == 0
    ifma && (bk = _LeftIfma(bits, 16cld(nb, 16), M))    # checks for IFMA before any work
    sme &= !ifma                                         # IFMA first, then SME, then dgemm
    sme && !has_sme() && throw(ArgumentError("SME residue products are not available (see has_sme)"))
    done > 0 && _left_rows!(A, done)
    if ifma
        try
            return _with_blas_threads(() -> _late(_chol_left_ifma!, A, eL, bk, 16cld(nb, 16); sw=_IFMA_SW[], done, times), 1)
        finally
            _free!(bk)
        end
    end
    sme && return _with_blas_threads(() -> _late(_chol_left_sme!, A, eL, bits, nb; sw=_IFMA_SW[], done, times), 1)
    _wide_chol(A, bits, M, done) && return _late(_chol_left_wide!, _block(A), eL, bits, nb; times)::Int == 0
    _late(_chol_left_dgemm!, A, eL, bits, nb, done, times)::Bool
end
function _chol_left_dgemm!(A, eL, bits::Int, nb::Int, done::Int, times)
    M = size(A, 1)
    nt = _nthreads(); sw = _IFMA_SW[]
    bk = _LeftDgemm(bits, nb, M; kres=max(nb, done))
    panels = [(k1, min(k1 + nb - 1, M)) for k1 in done+1:nb:M]
    done > 0 && pushfirst!(panels, (1, done))
    try
        _with_blas_threads(1) do
            for (b, (j1, j2)) in enumerate(panels)
                w = j2 - j1 + 1; Mr = M - j1 + 1; ev = view(eL, j1:M)
                if b == 1 && done > 0                     # the given columns: keep their residues only
                    _timed(times, :residues) do; _left_store!(bk, A, j1, j2, view(eL, j2+1:M)); end
                    continue
                end
                # residues of G[ii, jj] = Σ_{p<j1} L[i,p] L[c,p] (i = j1+ii−1, c = j1+jj−1)
                b > 1 && _timed(times, :products) do; _left_products!(bk, b, j1, w, Mr, panels); end
                Fp = _calloc_array(Float64, w, Mr, length(bk.cp.p))   # residues of this panel: Fp[k, i − j1 + 1, m]
                push!(bk.F, Fp); push!(bk.F0, j1 - 1)
                for s1 in j1:sw:j2                        # sub-panels, left-looking inside the panel as on the IFMA path
                    s2 = min(s1 + sw - 1, j2); jA = s1 - j1 + 1; jB = s2 - j1 + 1
                    s1 > j1 && _timed(times, :products_panel) do; _left_products_panel!(bk, Fp, jA, jB, Mr, b > 1); end
                    if s1 > 1
                        njobs = sum(j -> cld(Mr - j + 1, _CRT_RB), jA:jB)
                        next = Threads.Atomic{Int}(1)
                        _timed(times, :reconstruction) do
                            @sync for slot in 1:min(nt, njobs)
                                @_spawn _crt_recon_worker!(A, view(bk.G, :, jA:jB, :), ev, bk.cp, bk.tmps[slot], next, jA, jB, Mr, j1 - 1, 1, 1)
                            end
                        end
                    end
                    _timed(() -> _chol_subpanel!(A, s1, s2, M, eL, sw), times, :panel) || return false
                    s2 < M && _timed(times, :residues) do
                        _gres!(view(Fp, jA:jB, jB+1:Mr, :), view(eL, s2+1:M), (i, k) -> _el(A, s2 + i, s1 + k - 1),
                               1:M-s2, s2 - s1 + 1, bk.cp, bk.rts; fixed=true)
                    end
                end
            end
            true
        end
    finally
        _free!(bk)
    end
end

# SME path: methods in cholesky_left_sme.jl (`_chol_left_sme!(A, eL, bits, nb; sw, done, times)`).
function _chol_left_sme! end

# Panels with the digits of WideFloats.jl: methods in cholesky_left_wide.jl.
function _chol_left_wide! end
function _chol_left_wide_ifma! end
function _wide_chol end

"Whether the dgemm path factors its panels with `_chol_left_wide!` where it applies (switch for comparisons and tests)."
const _WIDE = Ref(true)

"Rows m+1:M of columns 1:m of L from the factored leading block L₁₁ (rows m+1:M hold A₂₁): L₂₁ = A₂₁L₁₁⁻ᵀ."
function _left_rows!(A::AbstractMatrix{T}, m::Int) where {T}
    M = size(A, 1)
    Y = fresh(Matrix(transpose(view(A, m+1:M, 1:m))))           # m × (M − m)
    _trsm_rec!(Y, A, 1, m, 32)                                   # reads only L[1:m, 1:m] (lower triangle)
    _foreach_chunk(1:m) do cols
        @inbounds for c in cols, i in m+1:M
            _assign!(A, i, c, Y[c, i - m])
        end
    end
    nothing
end

@inline _assign!(A::AbstractMatrix{BigFloat}, i, j, x::BigFloat) = (mpfr_set!(_el(A, i, j), x); nothing)   # in place (also SymPacked)

@inline _assign!(A::AbstractMatrix, i, j, x) = (@inbounds A[i, j] = x; nothing)

"Row scales from the diagonal: |L[i,p]| ≤ √A[i,i] < 2^{e[i]}. Return false if a diagonal element is not positive."
function _diag_scales!(eL, A::AbstractMatrix{BigFloat})
    GC.@preserve A for i in eachindex(eL)
        x = _el(A, i, i); ex = _mpfr_exp(x)                       # A[i,i] < 2^ex
        (ex > -(Int64(1) << 40) && _sgn(x) > 0) || return false   # zero, NaN and Inf have special exponents
        eL[i] = cld(ex, 2) + 1
    end
    true
end

function _diag_scales!(eL, A::AbstractMatrix{<:MultiFloat})
    @inbounds for i in eachindex(eL)
        x0 = A[i, i]._limbs[1]                                    # A[i,i] < 2^{exponent(x0)+2}
        (x0 > 0 && isfinite(x0)) || return false
        eL[i] = cld(exponent(x0) + 2, 2) + 1
    end
    true
end

# --- dgemm path (Float64 symmetric residues, primes below ~2^23) ---
struct _LeftDgemm
    cp::_CrtParams
    G::Array{Float64,3}                 # G[ii, jj, m]
    F::Vector{Array{Float64,3}}         # F[b][k, i − F0[b], m]: column k of panel b, row i > F0[b]
    F0::Vector{Int}
    tmps::Vector{_CrtTmp}
    rts::Vector{_ResTmp}
end

function _LeftDgemm(bits, nb, M; kres=nb)                 # kres: longest column block whose residues are kept
    cp = _crt_params(bits, M); nm = length(cp.p); nt = _nthreads()
    _LeftDgemm(cp, _calloc_array(Float64, M, nb, nm), Array{Float64,3}[], Int[], [_CrtTmp(cp, bits) for _ in 1:nt],
               [_ResTmp(cp, kres) for _ in 1:nt])
end

_free!(bk::_LeftDgemm) = (_free_array!(bk.G); foreach(_free_array!, bk.F); empty!(bk.F); empty!(bk.F0); nothing)

function _left_products!(bk::_LeftDgemm, b, j1, w, Mr, panels)
    nm = length(bk.cp.p); G = bk.G
    rbs = collect(Iterators.partition(1:Mr, cld(Mr, _gemm_split(nm, _nthreads(), Mr))))
    @sync for m in 1:nm, rb in rbs
        @_spawn begin
            Gv = view(G, rb, 1:w, m)
            for bb in 1:b-1
                Fb = bk.F[bb]; off = j1 - bk.F0[bb]              # row i is column i − F0[bb] of Fb
                _residue_gemm!(Gv, view(Fb, :, off - 1 .+ rb, m), view(Fb, :, off:off+w-1, m), bb == 1 ? 0.0 : 1.0)
            end
        end
    end
    nothing
end

"G[ii, jj] (+)= Σ_{k<jA} Fp[k, ii] Fp[k, jj] for rows ii ∈ jA:Mr and columns jj ∈ jA:jB of the current panel."
function _left_products_panel!(bk::_LeftDgemm, Fp, jA, jB, Mr, acc::Bool)
    nm = length(bk.cp.p); G = bk.G; K = jA - 1; nr = Mr - jA + 1
    rbs = collect(Iterators.partition(jA:Mr, cld(nr, _gemm_split(nm, _nthreads(), nr))))
    @sync for m in 1:nm, rb in rbs
        @_spawn _residue_gemm!(view(G, rb, jA:jB, m), view(Fp, 1:K, rb, m), view(Fp, 1:K, jA:jB, m), acc ? 1.0 : 0.0)
    end
    nothing
end

"Keep the residues of the finished columns j1:j2, rows j2+1:M, with the fixed row scales e."
function _left_store!(bk::_LeftDgemm, A, j1, j2, e)
    Mr = size(A, 1) - j2; K = j2 - j1 + 1
    Fn = _calloc_array(Float64, K, Mr, length(bk.cp.p)); push!(bk.F, Fn); push!(bk.F0, j2)
    _gres!(Fn, e, (i, k) -> _el(A, j2 + i, j1 + k - 1), 1:Mr, K, bk.cp, bk.rts; fixed=true)
end

# --- IFMA path (residues in [0, p) as UInt64, primes below 2^52, ifma.jl) ---
# The residues of L are kept per tile of 16 rows: LT[t][r, p, m] holds row i = 16(t−1) + r, column p ≤ 16t. The product
# for a panel runs over all previous columns in one kernel call (reducing every 4096 terms). nb is a multiple of 16.
const _IF_PAD = 32

const _IF_GOFF = 16              # row i of the panel j1 is row i − j1 + 1 + _IF_GOFF of G (tiles may start above j1)

const _IFMA_SW = Ref(8)          # sub-panel width (columns factored in extended precision at a time)

struct _LeftIfma
    cp::_IfmaParams
    Gl::Array{UInt64,3}                 # Gl/Gh[ii, jj, m] (M + 32 rows, nb + 8 columns: the kernel reads past the edges)
    Gh::Array{UInt64,3}
    LT::Vector{Array{UInt64,3}}         # LT[t][r, p, m]
    Bp::Vector{Vector{UInt64}}          # packed B per prime (6 columns × K × column blocks)
    tmps::Vector{_IfmaTmp}
end

function _LeftIfma(bits, nb, M)
    has_ifma() || throw(ArgumentError("this CPU has no AVX-512 IFMA (use ifma = false)"))
    nb % 16 == 0 || throw(ArgumentError("the IFMA path needs nb to be a multiple of 16"))
    cp = _ifma_params(bits, M); nm = length(cp.p)
    T = cld(M, 16)
    _LeftIfma(cp, _calloc_array(UInt64, M + _IF_PAD + _IF_GOFF, nb + 8, nm), _calloc_array(UInt64, M + _IF_PAD + _IF_GOFF, nb + 8, nm),
              [_calloc_array(UInt64, 16, 16t, nm) for t in 1:T], [_calloc_array(UInt64, 6 * M * cld(nb, 6)) for _ in 1:nm],
              [_IfmaTmp(cp, bits) for _ in 1:_nthreads()])
end

_free!(bk::_LeftIfma) = (_free_array!(bk.Gl); _free_array!(bk.Gh); foreach(_free_array!, bk.LT); foreach(_free_array!, bk.Bp);
                         empty!(bk.LT); empty!(bk.Bp); nothing)

"""
Add the contribution of columns ka:kb to (lo, hi) of columns cs:ce, rows rs:M (rows and columns of G are counted from
the panel start j1, rows with the offset _IF_GOFF). `load = false` overwrites in the first block. Longer sums are
reduced every KMAX terms. Whole tiles of 16 rows are computed, starting with the tile that holds row rs.
"""
function _ifma_prod!(bk::_LeftIfma, ka, kb, cs, ce, rs, M, j1, load::Bool)
    nm = length(bk.cp.p); nt = _nthreads()
    K = kb - ka + 1; w = ce - cs + 1; nct = cld(w, 6)
    K <= 0 && return nothing
    # pack B: Bp[m][jj + 6(k−1) + 6K(jt−1)] = residue of L[c, ka+k−1] (c = cs + 6(jt−1) + jj − 1; 0 for c > ce)
    @sync for m in 1:nm, jt in 1:nct
        @_spawn begin
            Bp = bk.Bp[m]
            @inbounds for jj in 1:6
                c = cs + 6(jt - 1) + jj - 1
                o = jj + 6K * (jt - 1)
                if c <= ce
                    L = bk.LT[(c - 1) >> 4 + 1]; r = (c - 1) & 15 + 1
                    for k in 1:K; Bp[o + 6(k - 1)] = L[r, ka + k - 1, m]; end
                else
                    for k in 1:K; Bp[o + 6(k - 1)] = 0; end
                end
            end
        end
    end
    t1 = (rs - 1) >> 4 + 1; T = cld(M, 16); ntr = T - t1 + 1
    nch = clamp(cld(_IFMA_TASKS[] * nt, nm), 1, ntr)
    chunks = collect(Iterators.partition(t1:T, cld(ntr, nch)))
    @sync for m in 1:nm, ch in chunks
        @_spawn _ifma_prod_chunk!(bk, m, ch, ka, K, cs, w, j1, load)
    end
    nothing
end

function _ifma_prod_chunk!(bk::_LeftIfma, m, ch, ka, K, cs, w, j1, load)
    cp = bk.cp; Gl = bk.Gl; Gh = bk.Gh; ldg = size(Gl, 1); nbg = size(Gl, 2)
    nct = cld(w, 6); Bp = bk.Bp[m]; km = _IFMA_KMAX[]; kc = _ifma_kc(K, km)
    GC.@preserve Gl Gh Bp begin
        pG0 = 8 * (m - 1) * ldg * nbg
        cnt = load ? 1 : 0                                     # terms in lo/hi since the last reduction (bound)
        for k0 in 0:kc:K-1                                     # K blocks: the A tile block stays in L1, B in L2
            kn = min(kc, K - k0)
            if cnt + kn > km                                   # reduce before lo/hi can overflow
                _ifma_norm_tiles!(bk, m, ch, cs, nct, j1)
                cnt = 1
            end
            for t in ch
                L = bk.LT[t]
                i0 = 16(t - 1) + 1 - (j1 - 1) + _IF_GOFF       # row of G (≥ 1 since rs ≥ j1)
                GC.@preserve L begin
                    pA0 = pointer(L) + 8 * ((m - 1) * 16 * size(L, 2) + 16 * (ka - 1 + k0))
                    for jt in 1:nct
                        c0 = cs + 6(jt - 1)                    # column of A
                        16t < c0 && continue                   # tile entirely above the diagonal
                        j0 = c0 - j1 + 1                       # column of G
                        pGl = pointer(Gl) + pG0 + 8 * ((i0 - 1) + (j0 - 1) * ldg)
                        pGh = pointer(Gh) + pG0 + 8 * ((i0 - 1) + (j0 - 1) * ldg)
                        pB0 = pointer(Bp) + 8 * (6K * (jt - 1) + 6k0)
                        _ifma_k16x6!(pGl, pGh, ldg, pA0, pB0, kn, load || k0 > 0)
                    end
                end
            end
            cnt += kn
        end
    end
    nothing
end

function _ifma_norm_tiles!(bk::_LeftIfma, m, ch, cs, nct, j1)
    for t in ch
        i0 = 16(t - 1) + 1 - (j1 - 1) + _IF_GOFF
        for jt in 1:nct
            c0 = cs + 6(jt - 1); 16t < c0 && continue; j0 = c0 - j1 + 1
            @inbounds for jj in j0:j0+5, ii in i0:i0+15; _ifma_norm!(bk.Gl, bk.Gh, ii, jj, m, bk.cp); end
        end
    end
end

"Bound on the terms in lo/hi after a product over K terms without `load` (as `_ifma_prod_chunk!` counts them)."
function _ifma_nterms(K, km)
    kc = _ifma_kc(K, km); cnt = 0; k = 0
    while k < K; kn = min(kc, K - k); cnt + kn > km && (cnt = 1); cnt += kn; k += kn; end
    cnt
end

"Reduce rows rs:M, columns cs:ce of the panel's (lo, hi) to lo = value mod p, hi = 0."
function _ifma_norm_region!(bk::_LeftIfma, rs, M, cs, ce, j1)
    cp = bk.cp
    @sync for m in 1:length(cp.p)
        @_spawn @inbounds for jj in cs-j1+1:ce-j1+1, ii in rs-j1+1+_IF_GOFF:M-j1+1+_IF_GOFF
            _ifma_norm!(bk.Gl, bk.Gh, ii, jj, m, cp)
        end
    end
end

"Reconstruction worker: column c0+j (j = 1..w), rows c0+i (j ≤ i ≤ Mr); row and column of G are gr+i and go+j."
function _ifma_recon_worker!(bk::_LeftIfma, A, ev, slot, next, w, Mr, c0, gr, go)
    tmp = bk.tmps[slot]; cp = bk.cp
    j = 1; base = 0; nj = cld(Mr - j + 1, _CRT_RB)
    while true
        q0 = Threads.atomic_add!(next, _CRT_GRAB)
        for q in q0:q0+_CRT_GRAB-1
            while q > base + nj
                base += nj; j += 1
                j > w && return nothing
                nj = cld(Mr - j + 1, _CRT_RB)
            end
            i1 = j + _CRT_RB * (q - base - 1); i2 = min(i1 + _CRT_RB - 1, Mr)
            _ifma_sub_block!(A, c0 + i1 - 1, c0 + j, i2 - i1 + 1, view(ev, i1:i2), ev[j], cp, tmp, bk.Gl, bk.Gh, gr + i1 - 1, go + j)
        end
    end
end

"""
IFMA path. For each panel (width nb) the contribution of all previous columns is accumulated in one pass (the product
efficiency is set by nb). Inside the panel, sub-panels of width sw are processed left-looking: add the contribution of
the earlier columns of the panel, reconstruct (once per element), factor in extended precision, and keep the residues.
"""
function _chol_left_ifma!(A, eL, bk::_LeftIfma, nb; sw::Int=8, done::Int=0, times=nothing)
    M = size(A, 1); km = _IFMA_KMAX[]; nt = _nthreads()
    nb < km || throw(ArgumentError("nb must be below $km"))
    done > 0 && _timed(times, :residues) do                                         # the given columns
        _ifma_res!(bk, A, done + 1, 1:done, view(eL, done+1:M), bk.cp)
    end
    for j1 in done+1:nb:M
        j2 = min(j1 + nb - 1, M)
        if j1 > 1
            _timed(times, :products) do
                _ifma_prod!(bk, 1, j1 - 1, j1, j2, j1, M, j1, false)
                _ifma_nterms(j1 - 1, km) + nb > km && _ifma_norm_region!(bk, j1, M, j1, j2, j1)
            end
        end
        for s1 in j1:sw:j2
            s2 = min(s1 + sw - 1, j2); w = s2 - s1 + 1; Mr = M - s1 + 1
            s1 > j1 && _timed(times, :products_panel) do; _ifma_prod!(bk, j1, s1 - 1, s1, s2, s1, M, j1, j1 > 1); end
            if s1 > 1
                ev = view(eL, s1:M)
                njobs = sum(j -> cld(Mr - j + 1, _CRT_RB), 1:w)
                next = Threads.Atomic{Int}(1)
                _timed(times, :reconstruction) do
                    @sync for slot in 1:min(nt, njobs)
                        @_spawn _ifma_recon_worker!(bk, A, ev, slot, next, w, Mr, s1 - 1, s1 - j1 + _IF_GOFF, s1 - j1)
                    end
                end
            end
            _timed(() -> _chol_subpanel!(A, s1, s2, M, eL, sw), times, :panel) || return false
            s2 < M && _timed(times, :residues) do; _ifma_res!(bk, A, s2 + 1, s1:s2, view(eL, s2+1:M), bk.cp); end
        end
    end
    true
end

# --- sub-panels: diagonal block in extended precision, the rows below in fixed point (BigFloat) ---
"""
Factor the sub-panel s1:s2: the diagonal block with MPFR operations (`_chol_panel!`), then rows s2+1:M. For BigFloat
the rows are computed in fixed point: row i is held as integers X = round(x·2^{F−e[i]}) (|L[i,p]| < 2^{e[i]}), the
sums A[i,c]·2^{2F−e[i]−e[c]} − Σ_{p<c} X_p·round(L[c,p]·2^{F−e[c]}) are exact (GMP mpn), the division by L[c,c] is a
product with its reciprocal, and each L[i,c] is rounded to the precision of A once. F ≥ prec + 62, so the error is
far below the rounding of the residues to B bits relative to the same row scale.
"""
function _chol_subpanel!(A::AbstractMatrix{T}, s1, s2, M, eL, sw) where {T}
    (T === BigFloat && _FIXED_ROWS[]) || return _chol_panel!(A, s1, s2, M; leaf=sw)
    _chol_panel!(A, s1, s2, s2; leaf=sw) || return false
    s2 < M || return true
    fc = _FixConsts(A, s1, s2, eL)
    if fc === nothing                                         # extreme scales: extended precision as before
        _par_rows(rows -> _panel_rows!(A, rows, s1, s2), s2+1:M, (s2 - s1 + 1)^2)
    else
        _par_rows(rows -> _subpanel_rows_fixed!(A, rows, s1, s2, eL, fc), s2+1:M, (s2 - s1 + 1)^2)
    end
    true
end

const _libgmp = Base.GMP.libgmp

const _FIXED_ROWS = Ref(true)    # false: the rows of a sub-panel in extended precision (for comparison)

@inline _mpn_mul_n!(r, a, b, n) = ccall((:__gmpn_mul_n, _libgmp), Cvoid, (Ptr{UInt64}, Ptr{UInt64}, Ptr{UInt64}, Clong), r, a, b, n)

@inline _mpn_mul!(r, a, an, b, bn) = ccall((:__gmpn_mul, _libgmp), UInt64, (Ptr{UInt64}, Ptr{UInt64}, Clong, Ptr{UInt64}, Clong), r, a, an, b, bn)

@inline _mpn_add_n!(r, a, b, n) = ccall((:__gmpn_add_n, _libgmp), UInt64, (Ptr{UInt64}, Ptr{UInt64}, Ptr{UInt64}, Clong), r, a, b, n)

@inline _mpn_sub_n!(r, a, b, n) = ccall((:__gmpn_sub_n, _libgmp), UInt64, (Ptr{UInt64}, Ptr{UInt64}, Ptr{UInt64}, Clong), r, a, b, n)

"Two's complement negation of the n limbs at d."
@inline function _limbs_neg!(d::Ptr{UInt64}, n::Int)
    c = true
    for q in 1:n
        v = ~unsafe_load(d, q)
        c && (v += 1; c = v == 0)
        unsafe_store!(d, v, q)
    end
end

"""
round(|x|·2^s) into the nd limbs at dst. Return the sign of x (0 for zero), or 2 if the result needs more than
64nd − 2 bits.
"""
@inline function _fix_read!(dst::Ptr{UInt64}, nd::Int, x, s::Int)
    GC.@preserve x begin
        prec, sg, ex, d = _mpfr_parts(x)
        for q in 1:nd; unsafe_store!(dst, UInt64(0), q); end
        ex < -(Int64(1) << 40) && return 0
        ex + s > 64nd - 2 && return 2
        nl = cld(prec, 64); r = 64nl - (ex + s)                # |x|·2^s = mantissa·2^{−r}
        for q in 1:nd
            pos = 64(q - 1) + r
            v = pos >= 0 ? _getbits(d, nl, pos, 64) : pos > -64 ? _getbits(d, nl, 0, 64 + pos) << (-pos) : UInt64(0)
            unsafe_store!(dst, v, q)
        end
        if r >= 1 && r <= 64nl && _getbits(d, nl, r - 1, 1) == 1    # round half up
            for q in 1:nd
                v = unsafe_load(dst, q) + 1; unsafe_store!(dst, v, q); v == 0 || break
            end
        end
        sg < 0 ? -1 : 1
    end
end

"round(P·2^{−sh}) (P: np limbs) into the n limbs at dst; 0 if it is zero, 2 if it needs more than 64n − 2 bits, else 1."
@inline function _fix_extract!(dst::Ptr{UInt64}, n::Int, P::Ptr{UInt64}, np::Int, sh::Int)
    t = np
    while t >= 1 && unsafe_load(P, t) == 0; t -= 1; end
    t == 0 && (for q in 1:n; unsafe_store!(dst, UInt64(0), q); end; return 0)
    64t - leading_zeros(unsafe_load(P, t)) - sh > 64n - 2 && return 2
    for q in 1:n
        unsafe_store!(dst, _getbits(P, np, sh + 64(q - 1), 64), q)
    end
    if sh >= 1 && _getbits(P, np, sh - 1, 1) == 1
        for q in 1:n
            v = unsafe_load(dst, q) + 1; unsafe_store!(dst, v, q); v == 0 || break
        end
    end
    1
end

"Integers of the diagonal block of a sub-panel: L[c,p]·2^{F−e[c]} (p < c) and 2^Q/L[c,c] with the shifts."
struct _FixConsts
    n::Int; F::Int
    Lt::Array{UInt64,3}; Ls::Matrix{Int}                    # Lt[:, p, c], Ls[c, p]: magnitude limbs and sign
    R::Matrix{UInt64}; sh::Vector{Int}                      # X_c = round(S·R[:, c]·2^{−sh[c]})
end

function _FixConsts(A, s1, s2, eL)
    w = s2 - s1 + 1; prec = _prec(A)
    n = cld(prec + 66, 64); F = 64n - 2; nr = n + 1
    Lt = zeros(UInt64, n, w, w); Ls = zeros(Int, w, w); R = zeros(UInt64, nr, w); sh = zeros(Int, w)
    t = BigFloat(; precision=64nr); one_ = BigFloat(1; precision=64)
    GC.@preserve Lt R t one_ begin
        for c in 1:w
            ec = eL[s1+c-1]
            for p in 1:c-1
                Ls[c, p] = _fix_read!(pointer(Lt, 1 + n * ((p - 1) + w * (c - 1))), n, _el(A, s1 + c - 1, s1 + p - 1), F - ec)
                Ls[c, p] == 2 && return nothing
            end
            lcc = _el(A, s1 + c - 1, s1 + c - 1); k = _mpfr_exp(lcc)
            mpfr_div!(t, one_, lcc)                             # 1/L[c,c] ∈ (2^{−k}, 2^{1−k}]
            Q = 64nr - 4 + k                                   # 2^Q/L[c,c] < 2^{64nr−3}
            _fix_read!(pointer(R, 1 + nr * (c - 1)), nr, t, Q) == 1 || return nothing
            sh[c] = Q + F - ec
            sh[c] >= 1 || return nothing
        end
    end
    _FixConsts(n, F, Lt, Ls, R, sh)
end

function _subpanel_rows_fixed!(A::AbstractMatrix{BigFloat}, rows, s1, s2, eL, fc::_FixConsts)
    w = s2 - s1 + 1; n = fc.n; F = fc.F; na = 2n + 1; nr = n + 1
    X = zeros(UInt64, n, w); Xs = zeros(Int, w); acc = zeros(UInt64, na); prod = zeros(UInt64, na)
    P = zeros(UInt64, na + nr); t = BigFloat(; precision=64n)
    Lt = fc.Lt; R = fc.R
    GC.@preserve X acc prod P t Lt R begin
        pX = pointer(X); pacc = pointer(acc); pprod = pointer(prod); pP = pointer(P)
        @inbounds for i in rows
            ei = eL[i]; ok = true
            for c in 1:w
                ec = eL[s1+c-1]
                sA = _fix_read!(pacc, na, _el(A, i, s1 + c - 1), 2F - ei - ec)
                sA == 2 && (ok = false; break)
                sA < 0 && _limbs_neg!(pacc, na)
                for p in 1:c-1
                    sp = Xs[p] * fc.Ls[c, p]
                    sp == 0 && continue
                    _mpn_mul_n!(pprod, pX + 8n * (p - 1), pointer(Lt, 1 + n * ((p - 1) + w * (c - 1))), n)
                    sp > 0 ? _mpn_sub_n!(pacc, pacc, pprod, na) : _mpn_add_n!(pacc, pacc, pprod, na)
                end
                neg = acc[na] >> 63 == 1
                neg && _limbs_neg!(pacc, na)
                _mpn_mul!(pP, pacc, na, pointer(R, 1 + nr * (c - 1)), nr)
                r = _fix_extract!(pX + 8n * (c - 1), n, pP, na + nr, fc.sh[c])
                r == 2 && (ok = false; break)
                Xs[c] = r == 0 ? 0 : neg ? -1 : 1
            end
            if !ok                                              # out of range: extended precision for this row
                _panel_rows!(A, i:i, s1, s2); continue
            end
            for c in 1:w
                x = _el(A, i, s1 + c - 1)
                if Xs[c] == 0
                    mpfr_set!(x, zero(BigFloat))
                else
                    nn = n; while X[nn, c] == 0; nn -= 1; end
                    _set_words!(t, pX + 8n * (c - 1), nn, Xs[c] < 0, ei - F)
                    mpfr_set!(x, t)
                end
            end
        end
    end
    nothing
end
