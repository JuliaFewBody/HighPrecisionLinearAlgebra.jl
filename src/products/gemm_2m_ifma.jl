# The 2M product of gemm_2m.jl with IFMA products and the digits of wide/ifma.jl: primes p ≡ 1 mod 4 below 2^52, residues from 0 to p - 1.

struct _Ifma2M{D}
    w::_WideIfma{D}
    iota::Vector{UInt64}        # ι·2^52 mod p, ι² ≡ -1
    iinv::Vector{UInt64}        # 2^52/ι mod p
    half::Matrix{UInt64}        # half[1:3, m]: 2^52, 2^104 and 2^156 halves mod p, the weights of the parts of a sum
end
const _IFMA2M_CACHE = Dict{Tuple{Int,Int},Any}()
"Constants for complex inner products of length ≤ K (2K real terms)."
_ifma_2m(::Val{D}, K::Int) where {D} = (k = nextpow(2, max(2K, 2)); (@lock _WIFMA_LOCK get!(() -> _Ifma2M{D}(k), _IFMA2M_CACHE, (D, k)))::_Ifma2M{D})
function _Ifma2M{D}(K2::Int) where {D}
    w = _WideIfma{D}(K2, _IfmaParams(_wide_ifma_bits(D, K2), K2; i=true)); r(x, p) = UInt64(mod(big(x), p))
    io = map(w.p) do p                              # a^((p-1)/4) for the first a that is no square
        a = 2; while powermod(big(a), (p - 1) ÷ 2, p) == 1; a += 1; end
        powermod(big(a), (p - 1) ÷ 4, p)
    end
    _Ifma2M{D}(w, r.(io .* big(2)^52, w.p), r.(invmod.(io, w.p) .* big(2)^52, w.p), [r(big(2)^(52i - 1), p) for i in 1:3, p in w.p])
end

@inline _addmod52(a, b, p) = (s = _vadd(a, b); _vumin(s, _vsub(s, p)))
@inline _submod52(a, b, p) = (s = _vsub(a, b); _vumin(s, _vadd(s, p)))
@inline _mulmod52(a, b, p, ninv) = _vredc52(_mlo(_V0, a, b), _mhi(_V0, a, b), p, ninv, 1)

"L[:, 1:K, m], L[:, K+1:2K, m]: residues of x and y -> x + ιy and x - ιy."
function _2m_split_ifma!(L::Array{UInt64,3}, K::Int, c::_Ifma2M)
    w = c.w; ld = 128 * size(L, 2)
    GC.@preserve L for m in eachindex(w.p)
        p = _ld52(w.p, m); ni = _ld52(w.ninv, m); io = _ld52(c.iota, m)
        for o in 0:64:128K-64
            q = pointer(L) + ld * (m - 1) + o; x = _vld(q); y = _mulmod52(_vld(q + 128K), io, p, ni)
            _vst(q, _addmod52(x, y, p)); _vst(q + 128K, _submod52(x, y, p))
        end
    end
end
"The sums of the products of the parts x + ιy (Gl, Gh) and x - ιy (Hl, Hh) -> residues of the real and imaginary part."
function _2m_join_ifma!(Gl, Gh, Hl, Hh, nc::Int, c::_Ifma2M)
    w = c.w; ld = size(Gl, 1); m52 = _vb(_M52); s52 = _vb(UInt64(52))
    _wide_parallel(1:nc*length(w.p), 8) do _, r
        GC.@preserve Gl Gh Hl Hh for q in r
            m, j = divrem(q - 1, nc) .+ 1; p = _ld52(w.p, m); ni = _ld52(w.ninv, m); ii = _ld52(c.iinv, m)
            h1 = _ld52(c.half, 1, m); h2 = _ld52(c.half, 2, m); h3 = _ld52(c.half, 3, m)
            half(l, h) = (@inline; h = _vadd(h, _vshr(l, s52)); l = _vand(l, m52); t = _vshr(h, s52); h = _vand(h, m52);
                          _vredc52(_mlo(_mlo(_mlo(_V0, l, h1), h, h2), t, h3), _mhi(_mhi(_mhi(_V0, l, h1), h, h2), t, h3), p, ni, 3))
            for i in 1:8:ld
                o = 8 * (i - 1 + ld * (j - 1 + size(Gl, 2) * (m - 1)))
                a = half(_vld(pointer(Gl) + o), _vld(pointer(Gh) + o)); b = half(_vld(pointer(Hl) + o), _vld(pointer(Hh) + o))
                _vst(pointer(Gl) + o, _addmod52(a, b, p)); _vst(pointer(Hl) + o, _mulmod52(_submod52(a, b, p), ii, p, ni))
                _vst(pointer(Gh) + o, _V0); _vst(pointer(Hh) + o, _V0)
            end
        end
    end
end

"As `_gemm_2m!`: C = [Re, Im] (M × 2N) ± the complex product of A = [Re, Im] (M × 2K) and B = [Re, Im] (K × 2N)."
_gemm_2m_ifma!(C::Matrix, A::Matrix, B::Matrix, sub::Bool) = _gemm_2m_ifma!(C, A, B, sub, Val(_WIDE_SIZES[_wide_size(_nbits(C))]))
function _gemm_2m_ifma!(C::Matrix, A::Matrix, B::Matrix, sub::Bool, ::Val{D}) where {D}
    M = size(C, 1); N = size(C, 2) ÷ 2; K = size(B, 1); nt = Threads.nthreads(); c = _ifma_2m(Val(D), K); w = c.w; nm = length(w.p)
    nT = cld(M, 16); wc = min(192, 6cld(N, 6)); nct = wc ÷ 6; nB = cld(wc, 16); km = _IFMA_KMAX[]; kc = _ifma_kc(K, km)
    bufs = [zeros(8 * (D + 3)) for _ in 1:nt]; eA = zeros(Int, M); eB = zeros(Int, wc)
    chunks = collect(Iterators.partition(1:nT, cld(nT, clamp(cld(_IFMA_TASKS[] * nt, 2nm), 1, nT))))
    _with_work((nT + nB) * _work_size(16, 2K, nm) + 2nm * _work_size(6K * nct) + 4_work_size(16nT, wc, nm)) do work
        o = Ref(0); AT = [_take!(work, o, UInt64, 16, 2K, nm) for _ in 1:nT]; BT = [_take!(work, o, UInt64, 16, 2K, nm) for _ in 1:nB]
        Bp = [_take!(work, o, UInt64, 6K * nct) for _ in 1:nm, _ in 1:2]; Gl, Gh, Hl, Hh = (_take!(work, o, UInt64, 16nT, wc, nm) for _ in 1:4)
        residues!(tiles, e, x, n) = (_wide_ifma_res!(tiles, e, x, n, 2K, w, bufs); n % 16 in 1:8 && fill!(view(tiles[cld(n, 16)], 9:16, :, :), 0);
                                     _wide_parallel((_, r) -> for t in r; _2m_split_ifma!(tiles[t], K, c); end, 1:cld(n, 16), 1))
        _with_blas_threads(1) do
            GC.@preserve A _row_scales!(eA, (i, k) -> _el(A, i, k), 1:M, 2K, 0)
            residues!(AT, eA, _WideRows(A), M)
            for j0 in 0:wc:N-1
                nc = min(wc, N - j0); x = _Wide2MCols(B, j0, K, N)
                GC.@preserve B _row_scales!(eB, (j, k) -> _at(x, j, k), 1:nc, 2K, 0)
                residues!(BT, eB, x, nc)
                _wide_parallel(1:2nm*nct, 4) do _, r
                    for q in r; ms, jt = divrem(q - 1, nct) .+ 1; s, m = divrem(ms - 1, nm) .+ 1; _wide_ifma_pack!(Bp[m, s], BT, m, jt, nc, K, (s - 1) * K); end
                end
                @sync for m in 1:nm, ch in chunks, (s, L, H) in ((1, Gl, Gh), (2, Hl, Hh))
                    Threads.@spawn _ifma_gemm_chunk!(L, H, AT, Bp[m, s], m, ch, K, nct, kc, km, w.cp, (s - 1) * K)
                end
                _2m_join_ifma!(Gl, Gh, Hl, Hh, nc, c)
                _wide_ifma_recon!(C, _IfmaSums(Gl, Gh, 0), eA, eB, j0, nc, sub, w, nothing)
                _wide_ifma_recon!(C, _IfmaSums(Hl, Hh, 0), eA, eB, N + j0, nc, sub, w, nothing)
            end
        end
    end
    C
end
