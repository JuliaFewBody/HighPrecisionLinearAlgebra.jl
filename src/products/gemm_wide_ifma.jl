# `gemm_ozaki!` with IFMA products and the numbers in digits of base 2^52 (wide/ifma.jl), eight at a time.

"Whether the IFMA path of `gemm_ozaki!` goes through `_gemm_wide_ifma!`: not for inputs of few bits, which need fewer primes there."
_wide_ifma_gemm(C, A, B, K::Int) = _WIDE_GEMM[] && eltype(C) <: _WideElem && _wide_size(_nbits(C)) !== nothing && sum(_input_bits(A, B, _nbits(C), K)) > 1.6 * _nbits(C)

"Residues of x(i, k), i in 1:M and k in 1:K, with the scales e[i], in tiles of 16 rows."
function _wide_ifma_res!(tiles, e, x, M::Int, K::Int, wc::_WideIfma{D}, bufs) where {D}
    T = eltype(x.A); X = x.A; F = _IfmaFactor(tiles, 0); el = _el_bytes(_at(x, 1, 1)); ahead = x isa _WideRows ? 4 : 8
    GC.@preserve X _wide_parallel(1:cld(M, 8), max(1, 512 ÷ K)) do slot, gs
        buf = bufs[slot]
        GC.@preserve buf for g in gs
            i0 = 8(g - 1); n = min(8, M - i0); st = Ptr{Int64}(pointer(buf))
            ev = _WI(ntuple(l -> (@inline; l <= n && (@inbounds e[i0+l]) != typemin(Int) ? (@inbounds e[i0+l]) + 1 : 0), Val(8)))
            for k in 1:K
                el > 0 && k + ahead <= K && for l in 1:n; _prefetch_el(_at(x, i0 + l, k + ahead), el); end
                _keep_residues!(F, nothing, _balance(_fixed_eight(l -> (@inline; _at(x, i0 + l, k)), T, n, ev, Val(D), st)), g, k, wc)
            end
        end
    end
    nothing
end

"C[:, j0 + j] ∓ the sums G (or as `_CRT_FROM` asks), in the scales eA[i] and eB[j]."
function _wide_ifma_recon!(C, G::_IfmaSums, eA, eB, j0::Int, nc::Int, neg::Bool, wc::_WideIfma{D}, from) where {D}
    M = size(C, 1); ng = cld(M, 8); nb = cld(ng, 8)                  # tiles of 64 rows
    GC.@preserve C from _wide_parallel(1:nb*nc, 4) do slot, r
        zero_ = ntuple(_ -> _WI(0), Val(D + 2))
        for q in r
            j, b = divrem(q - 1, nb) .+ 1; eb = @inbounds eB[j]
            for g in 8b-7:min(8b, ng)
                i0 = 8(g - 1); n = min(8, M - i0); has = l -> l <= n && (@inbounds eA[i0+l]) != typemin(Int) && eb != typemin(Int)
                ev = _WI(ntuple(l -> (@inline; has(l) ? (@inbounds eA[i0+l]) + eb + 54 : 0), Val(8)))
                x = _from_fixed(_balance(_sub_sums(zero_, G, g, j, wc, nothing)), ev, Val(D))       # minus the sums
                _wide_combine!(C, from, i0, n, j0 + j, neg ? x : WideFloats.negcore(x))
            end
        end
    end
    nothing
end

function _gemm_wide_ifma!(C, A, B, sub::Bool, wc::Int, times)
    D = Val(_WIDE_SIZES[_wide_size(_nbits(C))])
    times === nothing && _CRT_FROM[] === nothing && _wide_inner(size(A)..., size(B, 2)) && return _gemm_wide_inner!(C, A, B, sub, D)
    times === nothing && _CRT_FROM[] === nothing && _wide_slabs(size(A)..., size(B, 2)) ? _gemm_wide_slabs!(C, A, B, sub, D) : _gemm_wide_ifma!(C, A, B, sub, wc, times, D)
end
function _gemm_wide_ifma!(C, A, B, sub::Bool, wc::Int, times, ::Val{D}) where {D}
    M, K = size(A); N = size(B, 2); nt = Threads.nthreads(); from = _CRT_FROM[]; w = _wide_ifma(Val(D), K); cp = w.cp; nm = length(cp.p)
    nT = cld(M, 16); wc = min(6cld(wc, 6), 6cld(N, 6)); nct = wc ÷ 6; km = _IFMA_KMAX[]; kc = _ifma_kc(K, km)
    bufs = [zeros(8 * (D + 3)) for _ in 1:nt]; eA = zeros(Int, M); eB = zeros(Int, wc)
    chunks = collect(Iterators.partition(1:nT, cld(nT, clamp(cld(_IFMA_TASKS[] * nt, nm), 1, nT))))
    _with_work(nT * _work_size(16, K, nm) + cld(wc, 16) * _work_size(16, K, nm) + nm * _work_size(6K * nct) + 2_work_size(16nT, wc, nm)) do work
        o = Ref(0); AT = [_take!(work, o, UInt64, 16, K, nm) for _ in 1:nT]; BT = [_take!(work, o, UInt64, 16, K, nm) for _ in 1:cld(wc, 16)]
        Bp = [_take!(work, o, UInt64, 6K * nct) for _ in 1:nm]; Gl, Gh = (_take!(work, o, UInt64, 16nT, wc, nm) for _ in 1:2)
        _with_blas_threads(1) do
            _timed(times, :residues) do
                GC.@preserve A _row_scales!(eA, (i, k) -> _el(A, i, k), 1:M, K, 0)
                _wide_ifma_res!(AT, eA, _WideRows(A), M, K, w, bufs)
                M % 16 in 1:8 && fill!(view(AT[nT], 9:16, :, :), 0)
            end
            for j0 in 0:wc:N-1
                nc = min(wc, N - j0)
                _timed(times, :residues) do
                    GC.@preserve B _row_scales!(eB, (j, k) -> _el(B, k, j0 + j), 1:nc, K, 0)
                    _wide_ifma_res!(BT, eB, _WideCols(B, j0), nc, K, w, bufs)
                    _wide_parallel(1:nm*nct, 4) do _, r; for q in r; m, jt = divrem(q - 1, nct) .+ 1; _wide_ifma_pack!(Bp[m], BT, m, jt, nc, K); end; end
                end
                _timed(times, :products) do
                    @sync for m in 1:nm, ch in chunks; Threads.@spawn _ifma_gemm_chunk!(Gl, Gh, AT, Bp[m], m, ch, K, nct, kc, km, cp); end
                end
                _timed(() -> _wide_ifma_recon!(C, _IfmaSums(Gl, Gh, 0), eA, eB, j0, nc, sub, w, from), times, :reconstruction)
            end
        end
    end
    C
end
"Pack jt (six columns) of the residues k1+1:k1+K in the tiles BT; zeros in columns after nc."
function _wide_ifma_pack!(P, BT, m::Int, jt::Int, nc::Int, K::Int, k1::Int=0)
    o = 6K * (jt - 1)
    @inbounds for jj in 1:6
        c = 6(jt - 1) + jj; L = BT[(c - 1) >> 4 + 1]; r = (c - 1) & 15 + 1
        if c <= nc; @simd ivdep for k in 1:K; P[o+jj+6(k-1)] = L[r, k1+k, m]; end
        else; for k in 1:K; P[o+jj+6(k-1)] = 0; end; end
    end
end

# Products with one short side: converting the numbers takes as long as the products, and the steps above end with a wait for all threads
# each. Here a task takes a few columns of B through all steps, and its rows of C a few at a time, so that the sums stay in its cache.
const _WIDE_SLABS = Ref(true)
const _SLAB_W = Ref(48)              # columns of a task, a multiple of 24
const _SLAB_ROWS = 64                # rows at a time, a multiple of 16
const _SLAB_MAX = Ref(512)
_wide_slabs(M::Int, K::Int, N::Int) = _WIDE_SLABS[] && Threads.nthreads() > 1 && (K <= _SLAB_MAX[] || M <= _SLAB_MAX[] ÷ 2) && N >= 24

function _gemm_wide_slabs!(C, A, B, sub::Bool, ::Val{D}) where {D}
    M, K = size(A); N = size(B, 2); nt = Threads.nthreads(); w = _wide_ifma(Val(D), K); nm = length(w.p); nb = _SLAB_ROWS; nT = cld(M, 16)
    W = N >= 3nt * _SLAB_W[] ? _SLAB_W[] : 24; ns = cld(N, W); own = 2ns >= 3nt                      # own: every task converts its columns of B
    rows = collect(Iterators.partition(1:M, own ? M : nb * cld(M, nb * clamp(cld(3nt, ns), 1, cld(M, nb))))); nr = length(rows); nk = own ? nt : ns
    v = Val(eltype(A) <: MultiFloat); bufs = [zeros(8 * (D + 3)) for _ in 1:nt]; eA = zeros(Int, 16nT); eB = [zeros(Int, W) for _ in 1:nk]
    _with_work(nT * _work_size(16, K, nm) + nk * _work_size(6, K, W ÷ 6, nm) + nt * (2_work_size(nb, W, nm) + _work_size(16, nb, nm))) do work
        o = Ref(0); AT = [_take!(work, o, UInt64, 16, K, nm) for _ in 1:nT]; Bp = [_take!(work, o, UInt64, 6, K, W ÷ 6, nm) for _ in 1:nk]
        mem = [(_take!(work, o, UInt64, nb, W, nm), _take!(work, o, UInt64, nb, W, nm), _take!(work, o, UInt64, 16, nb, nm)) for _ in 1:nt]
        GC.@preserve A _row_scales!(eA, (i, k) -> _el(A, i, k), 1:M, K, 0)
        _wide_ifma_res!(AT, eA, _WideRows(A), M, K, w, bufs)
        M % 16 in 1:8 && fill!(view(AT[nT], 9:16, :, :), 0)
        columns(s) = (j0 = W * (s - 1); (j0, min(W, N - j0)))
        function convert_!(q, s, slot)
            j0, nc = columns(s)
            GC.@preserve B for j in 1:nc; eB[q][j] = _row_scale((j, k) -> _el(B, k, j), j0 + j, K, v); end
            for k1 in 1:nb:K; _slab_keep!(Bp[q], mem[slot][3], B, eB[q], k1, min(nb, K - k1 + 1), j0, nc, w, bufs[slot]); end
        end
        own || _wide_parallel((slot, r) -> for s in r; convert_!(s, s, slot); end, 1:ns, 1)
        _wide_parallel(1:ns*nr, 1) do slot, r
            Gl, Gh, _ = mem[slot]
            for t in r
                s, i = divrem(t - 1, nr) .+ 1; j0, nc = columns(s); q = own ? slot : s
                own && convert_!(q, s, slot)
                for k1 in first(rows[i]):nb:last(rows[i])
                    k2 = min(k1 + nb - 1, last(rows[i]))
                    _slab_products!(Gl, Gh, AT, Bp[q], k1, k2, 1, K, nc, K, w); _slab_combine!(C, _IfmaSums(Gl, Gh, 0), eA, eB[q], k1, k2, j0, nc, sub, w)
                    GC.safepoint()
                end
            end
        end
    end
    C
end

# Long inner products (short matrices with many columns times ones with many rows): every task takes a range of k through the conversion and
# the products, and the sums of the tasks are added at the end.
_wide_inner(M::Int, K::Int, N::Int) = _WIDE_SLABS[] && Threads.nthreads() > 1 && max(M, N) <= 192 && K >= max(256, 4 * max(M, N))
function _gemm_wide_inner!(C, A, B, sub::Bool, ::Val{D}) where {D}
    M, K = size(A); N = size(B, 2); w = _wide_ifma(Val(D), K); nm = length(w.p); nb = _SLAB_ROWS; W = 24cld(N, 24); nT = cld(M, 16)
    parts = collect(Iterators.partition(1:K, nb * cld(K, nb * min(Threads.nthreads(), cld(K, nb))))); np = length(parts); v = Val(eltype(A) <: MultiFloat)
    eA = fill(typemin(Int), M, np); eB = fill(typemin(Int), N, np); one_by_one(f) = _wide_parallel((_, r) -> foreach(f, r), 1:np, 1)
    _with_work(np * (2_work_size(16nT, W, nm) + nT * _work_size(16, nb, nm) + _work_size(6, nb, W ÷ 6, nm) + _work_size(16, nb, nm))) do work
        o = Ref(0); u(dims...) = _take!(work, o, UInt64, dims...)
        mem = [(u(16nT, W, nm), u(16nT, W, nm), [u(16, nb, nm) for _ in 1:nT], u(6, nb, W ÷ 6, nm), u(16, nb, nm), zeros(8 * (D + 3))) for _ in 1:np]
        one_by_one() do t
            k0 = first(parts[t]) - 1; n = length(parts[t])
            GC.@preserve A B begin
                for i in 1:M; eA[i, t] = _row_scale((i, k) -> _el(A, i, k0 + k), i, n, v); end
                for j in 1:N; eB[j, t] = _row_scale((j, k) -> _el(B, k0 + k, j), j, n, v); end
            end
        end
        ea = vec(maximum(eA; dims=2)); eb = vec(maximum(eB; dims=2))
        one_by_one() do t
            Gl, Gh, LT, Bp, R, buf = mem[t]; cnt = 0
            for k1 in first(parts[t]):nb:last(parts[t])
                n = min(nb, last(parts[t]) - k1 + 1)
                _inner_rows!(LT, A, ea, k1 - 1, n, w, buf); _slab_keep!(Bp, R, B, eb, k1, n, 0, N, w, buf, k1 - 1)
                cnt = _slab_products!(Gl, Gh, LT, Bp, 1, M, 1, n, N, nb, w, cnt); GC.safepoint()
            end
            K > _IFMA_KMAX[] && for m in 1:nm, j in 1:W, i in 1:16nT; _ifma_norm!(Gl, Gh, i, j, m, w.cp); end
        end
        lo, hi = mem[1]
        _wide_parallel(1:nm*W, 8) do _, r
            for q in r, t in 2:np
                Hl, Hh = mem[t]; q0 = 16nT * (q - 1)
                @inbounds @simd ivdep for i in 1:16nT; lo[q0+i] += Hl[q0+i]; hi[q0+i] += Hh[q0+i]; end
            end
        end
        _wide_ifma_recon!(C, _IfmaSums(lo, hi, 0), ea, eb, 0, N, sub, w, nothing)
    end
    C
end
"Residues of the columns k0+1:k0+n of A in tiles of 16 rows."
function _inner_rows!(LT, A, eA, k0::Int, n::Int, w::_WideIfma{H}, buf) where {H}
    M = size(A, 1); F = _IfmaFactor(LT, 0); st = Ptr{Int64}(pointer(buf))
    GC.@preserve buf A for g in 1:2length(LT)
        i0 = 8(g - 1); nl = min(8, M - i0)
        nl <= 0 && (fill!(view(LT[(g+1)>>1], 9:16, :, :), 0); continue)
        ev = _WI(ntuple(l -> (@inline; l <= nl && (@inbounds eA[i0+l]) != typemin(Int) ? (@inbounds eA[i0+l]) + 1 : 0), Val(8)))
        for k in 1:n; _keep_residues!(F, nothing, _balance(_fixed_eight(l -> (@inline; _el(A, i0 + l, k0 + k)), eltype(A), nl, ev, Val(H), st)), g, k, w); end
    end
end

"G ← L[k1:k2, a:b]·X[a:b, :] in residues, added to G if it holds sums of cnt > 0 terms; returns the number of terms since a reduction."
function _slab_products!(Gl, Gh, LT, Bp, k1::Int, k2::Int, a::Int, b::Int, nc::Int, M::Int, w, cnt0::Int=0)
    done = cnt0
    ld, nw, nm = size(Gl); K = b - a + 1; km = _IFMA_KMAX[]; kc = _ifma_kc(K, km); ts = (k1 - 1) >> 4 + 1:(k2 - 1) >> 4 + 1
    GC.@preserve Gl Gh Bp for m in 1:nm, t in ts
        A = LT[t]; i0 = 16(t - first(ts)); pA = pointer(A) + 128 * ((m - 1) * size(A, 2) + a - 1); cnt = cnt0
        GC.@preserve A for q in 0:kc:K-1
            kn = min(kc, K - q)
            if cnt + kn > km                                                     # reduce before the sums can overflow
                for j in 1:6cld(nc, 6), i in i0+1:i0+16; _ifma_norm!(Gl, Gh, i, j, m, w.cp); end
                cnt = 1
            end
            for jt in 1:cld(nc, 6)
                off = 8 * (i0 + ld * (6(jt - 1) + nw * (m - 1)))
                _ifma_k16x6!(pointer(Gl) + off, pointer(Gh) + off, ld, pA + 128q, pointer(Bp) + 48 * (M * (jt - 1 + (nw ÷ 6) * (m - 1)) + a - 1 + q), kn, q > 0 || cnt0 > 0)
            end
            cnt += kn
        end
        done = cnt
    end
    done
end

"Y[k1:k2, j0+1:j0+nc] ∓= G, in the scales eL[i] and eX[j]."
function _slab_combine!(Y, G::_IfmaSums, eL, eX, k1::Int, k2::Int, j0::Int, nc::Int, neg::Bool, w::_WideIfma{H}) where {H}
    zero_ = ntuple(_ -> _WI(0), Val(H + 2))
    GC.@preserve Y for j in 1:nc
        eb = @inbounds eX[j]; eb == typemin(Int) && continue
        for g in 1:cld(k2 - k1 + 1, 8)
            i0 = k1 - 1 + 8(g - 1); n = min(8, k2 - i0); has = l -> l <= n && (@inbounds eL[i0+l]) != typemin(Int)
            ev = _WI(ntuple(l -> (@inline; has(l) ? (@inbounds eL[i0+l]) + eb + 54 : 0), Val(8)))
            x = _from_fixed(_balance(_sub_sums(zero_, G, g, j, w, nothing)), ev, Val(H)); _wide_combine!(Y, nothing, i0, n, j0 + j, neg ? x : WideFloats.negcore(x))
        end
    end
end

"The residues of the rows k1:k1+n-1 of X, packed for the products."
function _slab_keep!(Bp, R, Y, eX, k1::Int, n::Int, j0::Int, nc::Int, w::_WideIfma{H}, buf, k0::Int=0) where {H}      # from row k1 - k0 of Bp on
    st = Ptr{Int64}(pointer(buf)); F = _IfmaFactor([R], 0); nm = length(w.p)
    GC.@preserve buf Y Bp R for g in 1:cld(nc, 8)
        c0 = 8(g - 1); l1 = min(8, nc - c0)
        ev = _WI(ntuple(l -> (@inline; l <= l1 && (@inbounds eX[c0+l]) != typemin(Int) ? (@inbounds eX[c0+l]) + 1 : 0), Val(8)))
        for k in 1:n; _keep_residues!(F, nothing, _balance(_fixed_eight(l -> (@inline; _el(Y, k1 - 1 + k, j0 + c0 + l)), eltype(Y), l1, ev, Val(H), st)), 1, k, w); end
        @inbounds for m in 1:nm, l in 1:8
            jt, r = fldmod1(c0 + l, 6)
            @simd ivdep for k in 1:n; Bp[r, k1-1-k0+k, jt, m] = R[l, k, m]; end
        end
    end
end
