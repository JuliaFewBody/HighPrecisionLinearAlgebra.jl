# Left-looking Cholesky with IFMA products (primes below 2^52, ozaki/ifma.jl) and the numbers in digits of base 2^52, eight rows at a time:
# as `_chol_left_wide!`, with other residues. A number x (|x| < 1/2 in the scale of its row) stands for the integer x·2^{52D}, its D digits.

"Constants for the sums and residues of D-digit numbers with the primes of cp (B = 52D)."
struct _WideIfma{D}
    cp::_IfmaParams
    p::Vector{UInt64}
    ninv::Vector{UInt64}        # -1/p mod 2^52
    pinv::Vector{Float64}
    u::Matrix{UInt64}           # u[1:3, m]: 2^52, 2^104 and 2^156 times (P/p)^{-1} mod p (weights of the digits of a sum, times 2^52)
    C::Matrix{UInt64}           # C[k + 1, m]: digit k = 0..D+2 of (P/p)·2^{-2B}, digit 0 being the integer part
    P::Vector{UInt64}           # digits 0..D+1 of P·2^{-2B}; digit 0 modulo 2^64
    w::Matrix{UInt64}           # w[k, m]: 2^{52(k - 1)}·2^52 mod p, the weight of digit k (lowest first)
    bias::Vector{UInt64}        # the number with all digits 2^51, mod p
end
function _WideIfma{D}(K::Int) where {D}
    lk = ceil(Int, log2(nextpow(2, max(K, 2)))); cp = _ifma_params(52D - lk - 8, K); B = 52D
    cp.B == B || throw(ArgumentError("scale 2^$(cp.B) in place of 2^$B"))
    P = prod(BigInt, cp.p); digit(x, k) = UInt64(((x << (52k)) >> 2B) & (k == 0 ? typemax(UInt64) : _M52))
    C = [digit(P ÷ p, k) for k in 0:D+2, p in cp.p]
    u = [(Pm = P ÷ p; UInt64(mod(BigInt(invmod(Pm % p, p)) << (52i), p))) for i in 1:3, p in cp.p]
    w = [UInt64(mod(BigInt(1) << (52k), p)) for k in 1:D, p in cp.p]; bias = sum(BigInt(1) << (52k + 51) for k in 0:D-1)
    _WideIfma{D}(cp, cp.p, cp.ninv .& _M52, 1 ./ Float64.(cp.p), u, C, [digit(P, k) for k in 0:D+1], w, [UInt64(mod(bias, p)) for p in cp.p])
end
const _WIFMA_CACHE = Dict{Tuple{Int,Int},Any}()
const _WIFMA_LOCK = ReentrantLock()
_wide_ifma(::Val{D}, K::Int) where {D} = (k = nextpow(2, max(K, 2)); (@lock _WIFMA_LOCK get!(() -> _WideIfma{D}(k), _WIFMA_CACHE, (D, k)))::_WideIfma{D})

"Residues of the sums (lo, hi) of a panel, and the residues of the factor from its first column j0 + 1 on."
struct _IfmaSums; lo::Array{UInt64,3}; hi::Array{UInt64,3}; end
struct _IfmaFactor; LT::Vector{Array{UInt64,3}}; j0::Int; end

@inline _ld52(A, i...) = _vb(unsafe_load(pointer(A, LinearIndices(A)[i...])))
"""
t - Z·2^{-2B} for eight rows, t[k] counting 2^{-52(D + 2 - k)}, Z ≡ lo + 2^52 hi (mod every p): with r = Z (P/p)^{-1} mod p, Z = Σ r P/p - qP,
q = round(Σ r/p). The top column holds the value modulo 2^64, and the digits of P/p are cut one place below the last column.
"""
@inline function _sub_sums(t::NTuple{N,_WI}, G::_IfmaSums, g::Int, j::Int, wc::_WideIfma{D}, pz) where {N,D}
    lo = G.lo; hi = G.hi; ld = size(lo, 1); st = 8 * ld * size(lo, 2); o = 8 * (_IF_GOFF + 8(g - 1) + ld * (j - 1))
    m52 = _vb(_M52); s52 = _vb(UInt64(52)); col = ntuple(_ -> _V0, Val(D + 2)); s = _WF(0.0)       # digits 0..D+1
    GC.@preserve lo hi wc @inbounds for m in eachindex(wc.p)
        p = _ld52(wc.p, m); l = _vld(pointer(lo) + o + st * (m - 1)); h = _vadd(_vld(pointer(hi) + o + st * (m - 1)), _vshr(l, s52))
        l = _vand(l, m52); h1 = _vshr(h, s52); h = _vand(h, m52)
        u1 = _ld52(wc.u, 1, m); u2 = _ld52(wc.u, 2, m); u3 = _ld52(wc.u, 3, m)
        r = _vredc52(_mlo(_mlo(_mlo(_V0, l, u1), h, u2), h1, u3), _mhi(_mhi(_mhi(_V0, l, u1), h, u2), h1, u3), p, _ld52(wc.ninv, m), 3)
        s += convert(_WF, _WU(r)) * _WF(wc.pinv[m])
        col = _add_scaled(col, r, pointer(wc.C, 1 + (D + 3) * (m - 1)))
    end
    q = convert(_WI, round(s))
    _sub_columns(t, col, q, wc)
end
@inline function _sub_columns(t::NTuple{N,_WI}, col::NTuple{L,_NT8}, q::_WI, wc::_WideIfma) where {N,L}
    c = ntuple(k -> (@inline; reinterpret(_WI, _WU(col[k])) - q * _WI(reinterpret(Int64, @inbounds wc.P[k]))), Val(L))
    ntuple(k -> (@inline; k == N ? t[k] - c[2] - (c[1] << 52) : t[k] - c[N+2-k]), Val(N))
end
"col[k] += the parts of r·Σ c[i + 1] 2^{-52 i} at the digit k - 1."
@inline _add_scaled(col::NTuple{L,_NT8}, r::_NT8, c::Ptr{UInt64}) where {L} =
    ntuple(k -> (@inline; _mlo(_mhi(col[k], r, _vb(unsafe_load(c, k + 1))), r, _vb(unsafe_load(c, k)))), Val(L))

"The residues of eight numbers with the digits x (from -2^51 to 2^51 - 1, the top one to 2^51), stored in the tiles of the factor."
@inline function _keep_residues!(F::_IfmaFactor, pb, x::NTuple{D,_WF}, g::Int, j::Int, wc::_WideIfma{D}) where {D}
    i = F.j0 + 8(g - 1); L = @inbounds F.LT[i>>4+1]; ld = 128 * size(L, 2); o = 8 * (i & 15) + 128 * (F.j0 + j - 1)
    y = ntuple(k -> (@inline; reinterpret(_WU, _digit_int(x[k]) + _WI(1 << 51)).data), Val(D)); nsub = wc.cp.nsub
    GC.@preserve L wc @inbounds for m in eachindex(wc.p)
        p = _ld52(wc.p, m); lo, hi = _digit_sums52(y, pointer(wc.w, 1 + D * (m - 1)))
        r = _vsub(_vredc52(lo, hi, p, _ld52(wc.ninv, m), nsub), _ld52(wc.bias, m))
        _vst(Ptr{UInt64}(pointer(L)) + o + ld * (m - 1), _vumin(r, _vadd(r, p)))
    end
    any(x[D] == _WF(2.0^51)) && _add_top!(L, o, x[D] == _WF(2.0^51), wc)
    nothing
end
# Just below 1/2 the top digit is 2^51 (`_balance`), and 2^51 more does not fit in the 52 bits that the products read: 2^{52D} is missing in those rows
@noinline function _add_top!(L, o::Int, top, wc::_WideIfma{D}) where {D}
    ld = 128 * size(L, 2); ones = reinterpret(_WU, vifelse(top, _WI(-1), _WI(0))).data
    GC.@preserve L @inbounds for m in eachindex(wc.p)
        q = Ptr{UInt64}(pointer(L)) + o + ld * (m - 1); r = _vadd(_vld(q), _vand(ones, _ld52(wc.w, D, m)))
        _vst(q, _vumin(r, _vsub(r, _ld52(wc.p, m))))
    end
end
@generated function _digit_sums52(y::NTuple{D,_NT8}, w::Ptr{UInt64}) where {D}
    q = quote; Base.@_inline_meta; lo = _V0; hi = _V0; end
    for k in 1:D; push!(q.args, :(b = _vb(unsafe_load(w, $k)); lo = _mlo(lo, y[$k], b); hi = _mhi(hi, y[$k], b))); end
    push!(q.args, :((lo, hi))); q
end

"As `_chol_left_wide!`, with IFMA products."
function _chol_left_wide_ifma!(A, eL, bits::Int, nb::Int, times)
    D = _WIDE_SIZES[_wide_size(bits)]; _chol_left_wide_ifma!(A, eL, nb, _wide_ifma(Val(D), max(size(A, 1), _WIDE_MIN[])), times)
end
function _chol_left_wide_ifma!(A, eL, nb::Int, wc::_WideIfma{D}, times) where {D}
    M = size(A, 1); nm = length(wc.p); nb = 16cld(min(nb, _WIFMA_NB[]), 16); T = cld(M, 16)
    n = 2_work_size(M + _IF_PAD + _IF_GOFF, nb + 8, nm) + sum(t -> _work_size(16, 16t, nm), 1:T) + nm * _work_size(6 * M * cld(nb, 6)) + _panel_size(Val(D), cld(M, 8), nb)
    _with_work(w -> _with_blas_threads(() -> _chol_left_wide_ifma!(A, eL, nb, wc, w, times), 1), n)
end
function _chol_left_wide_ifma!(A, eL, nb::Int, wc::_WideIfma{D}, work::Vector{Float64}, times) where {D}
    M = size(A, 1); Mp = 8cld(M, 8); nm = length(wc.p); sw = _WIFMA_SW[]; o = Ref(0); km = _IFMA_KMAX[]; T = cld(M, 16)
    lo, hi = (_take!(work, o, UInt64, M + _IF_PAD + _IF_GOFF, nb + 8, nm) for _ in 1:2)
    op = o[]; o[] += _panel_size(Val(D), Mp >> 3, nb)
    bk = _LeftIfma(wc.cp, lo, hi, [_take!(work, o, UInt64, 16, 16t, nm) for t in 1:T], [_take!(work, o, UInt64, 6 * M * cld(nb, 6)) for _ in 1:nm], _IfmaTmp[])
    G = _IfmaSums(lo, hi); bufs = [_wide_scratch(D, nm, sw) for _ in 1:Threads.nthreads()]; tr = _WideTriangle{D}(sw); ev = zeros(Int, Mp)
    for j1 in 1:nb:M
        j2 = min(j1 + nb - 1, M); w = j2 - j1 + 1; ng = (Mp - j1 + 1) >> 3; F = _IfmaFactor(bk.LT, j1 - 1)
        copyto!(fill!(ev, 0), 1, eL, j1, M - j1 + 1)
        P = _work_panel(Val(D), work, Ref(op), ng, w)
        _timed(times, :copy) do; _wide_copy_in!(P, A, j1, j2); end
        j1 > 1 && _timed(times, :products) do
            _ifma_prod!(bk, 1, j1 - 1, j1, j2, j1, M, j1, false)
            _ifma_nterms(j1 - 1, km) + nb > km && _ifma_norm_region!(bk, j1, M, j1, j2, j1)
        end
        for s1 in 1:sw:w
            s2 = min(s1 + sw - 1, w); recon = j1 + s1 > 2
            s1 > 1 && _timed(times, :products_panel) do; _ifma_prod!(bk, j1, j1 + s1 - 2, j1 + s1 - 1, j1 + s2 - 1, j1 + s1 - 1, M, j1, j1 > 1); end
            bad = _timed(() -> _wide_triangle!(tr, P, G, s1, s2, ev, recon, wc, bufs[1]), times, :panel)
            if bad > 0
                GC.@preserve A _wide_set!(A, j1 + bad - 1, j1 + bad - 1, P[bad, bad])
                return j1 + bad - 1
            end
            _timed(times, :rows) do
                _wide_parallel((s2-1)>>3+2:ng, 4) do slot, gs
                    j1 + s2 - 1 == M ? _wide_rows!(P, G, nothing, gs, s1, s2, ev, recon, tr, wc, bufs[slot]) :
                                       _wide_rows!(P, G, F, gs, s1, s2, ev, recon, tr, wc, bufs[slot])
                end
            end
        end
        _timed(times, :copy) do; _wide_copy_out!(A, P, j1, j2); end
    end
    0
end
const _WIFMA_NB = Ref(96)            # panel, a multiple of 16
const _WIFMA_SW = Ref(16)            # sub-panel, a multiple of 8
