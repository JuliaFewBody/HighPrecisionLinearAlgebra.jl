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

_gemm_wide_ifma!(C, A, B, sub::Bool, wc::Int, times) = _gemm_wide_ifma!(C, A, B, sub, wc, times, Val(_WIDE_SIZES[_wide_size(_nbits(C))]))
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
