# The left-looking LU of lu_left_wide.jl with IFMA products: residues with primes below 2^52 (wide/ifma.jl), in tiles of 16 rows of L and of 16
# columns of U, half as many as with dgemm and without the zeros of the triangles.

struct _LuIfma{D}
    w::_WideIfma{D}
    LT::Vector{Array{UInt64,3}}      # LT[t][r, k, m]: residue of L[16(t - 1) + r, k]; UT[t][r, k, m]: of U[k, 16(t - 1) + r]
    UT::Vector{Array{UInt64,3}}
    lo::Array{UInt64,3}              # the sums G and Gu of `_LuDgemm`: lo + 2^52 hi
    hi::Array{UInt64,3}
    ulo::Array{UInt64,3}
    uhi::Array{UInt64,3}
    Bp::Vector{UInt64}               # the second factor of a product, packed six columns at a time
end
_lu_primes(b::_LuIfma) = length(b.w.p)
_free!(::_LuIfma) = nothing          # (its memory belongs to `_with_work`)

# The entry: with IFMA where the CPU has it
function _lu_left_wide!(A, ipiv, vd::Val{D}, nb::Int, times) where {D}
    m, n = size(A); nb = _WIDE_LU_SW * cld(nb, _WIDE_LU_SW); K = max(n, 128); cp = _crt_params(_nbits(A), K); h = ndigits(K; base=2)
    52D >= cp.B + h + 2 || return false
    has_ifma() && _WIDE_LU_IFMA[] && return _ifma_call(_lu_left_wide_ifma!, A, ipiv, vd, nb, h, times)::Bool
    _lu_left_wide!(A, ipiv, _LuWide(h -> _LuDgemm(vd, cp, m, n, nb, h), A, vd, length(cp.p), h), nb, times)
end

function _lu_left_wide_ifma!(A, ipiv, vd::Val{D}, nb::Int, h::Int, times) where {D}
    m, n = size(A); w = _wide_ifma(vd, max(n, _WIDE_MIN[])); nm = length(w.p); r = 16cld(m, 16); c = 6cld(nb, 6) + 2; ci = 6cld(_WIDE_LU_SW, 6)
    tiles(m) = [(16, min(16t, n), nm) for t in 1:cld(m, 16)]; arrays = ((r, c, nm), (16cld(nb, 16), ci, nm)); packed = 6n * cld(nb, 6) * nm
    size_ = sum(x -> _work_size(x...), tiles(m)) + sum(x -> _work_size(x...), tiles(n)) + 2sum(x -> _work_size(x...), arrays) + _work_size(packed)
    _with_work(size_) do work
        o = Ref(0); take(x) = _take!(work, o, UInt64, x...)
        b = _LuIfma{D}(w, map(take, tiles(m)), map(take, tiles(n)), take(arrays[1]), take(arrays[1]), take(arrays[2]), take(arrays[2]), take((packed,)))
        _lu_left_wide!(A, ipiv, _LuWide(_ -> b, A, vd, nm, h), nb, times)
    end
end

function _lu_wide_products!(b::_LuIfma, lower::Bool, inner::Bool, rows, cols, ks, add::Bool, g0::Int, c0::Int)
    (isempty(ks) || isempty(rows) || isempty(cols)) && return nothing
    RT, CT = lower ? (b.LT, b.UT) : (b.UT, b.LT); lo, hi = inner ? (b.ulo, b.uhi) : (b.lo, b.hi); Bp = b.Bp; cp = b.w.cp
    K = length(ks); k0 = first(ks) - 1; nm = length(cp.p); nct = cld(length(cols), 6); cl = last(cols); km = _IFMA_KMAX[]; kc = _ifma_kc(K, km)
    _wide_parallel(1:nm*nct, max(1, 1024 ÷ K)) do _, r
        for q in r
            m, jt = divrem(q - 1, nct) .+ 1; o = 6K * (q - 1)
            @inbounds for jj in 1:6
                c = first(cols) + 6(jt - 1) + jj - 1
                if c <= cl; F = CT[(c-1)>>4+1]; i = (c - 1) & 15 + 1; @simd ivdep for k in 1:K; Bp[o+jj+6(k-1)] = F[i, k0+k, m]; end
                else; for k in 1:K; Bp[o+jj+6(k-1)] = 0; end; end
            end
        end
    end
    t1 = (first(rows) - 1) >> 4 + 1; tiles = t1:cld(last(rows), 16); nt = length(tiles)              # (rows start with a tile)
    chunks = collect(Iterators.partition(tiles, cld(nt, clamp(cld(_IFMA_TASKS[] * Threads.nthreads(), nm), 1, nt)))); cnt0 = add ? _ifma_nterms(k0, km) : 0
    _wide_parallel(1:nm*length(chunks), max(1, 65536 ÷ (K * length(cols) * length(first(chunks))))) do _, r
        for q in r
            c, m = divrem(q - 1, nm) .+ 1; _lu_ifma_chunk!(lo, hi, RT, pointer(Bp) + 48K * nct * (m - 1), chunks[c], g0 - 16(t1 - 1), c0, nct, k0, K, kc, km, m, cnt0, cp)
        end
    end
    nothing
end
function _lu_ifma_chunk!(lo, hi, RT, pB::Ptr{UInt64}, ts, di::Int, c0::Int, nct::Int, k0::Int, K::Int, kc::Int, km::Int, m::Int, cnt::Int, cp)
    ld = size(lo, 1); o = ld * size(lo, 2) * (m - 1); add = cnt > 0
    GC.@preserve lo hi for kb in 0:kc:K-1
        kn = min(kc, K - kb)
        if cnt + kn > km                                             # before the sums can overflow
            @inbounds for j in c0+1:c0+6nct, t in ts, i in 1:16; _ifma_norm!(lo, hi, di + 16(t - 1) + i, j, m, cp); end
            cnt = 1
        end
        for t in ts
            F = RT[t]
            GC.@preserve F for jt in 1:nct
                q = 8 * (o + di + 16(t - 1) + ld * (c0 + 6(jt - 1)))
                _ifma_k16x6!(pointer(lo) + q, pointer(hi) + q, ld, pointer(F) + 128 * (size(F, 2) * (m - 1) + k0 + kb), pB + 48 * (K * (jt - 1) + kb), kn, add || kb > 0)
            end
        end
        cnt += kn
    end
    nothing
end

@inline _lu_sub_sums(t, b::_LuIfma, inner::Bool, i0::Int, j::Int, pz) = _sub_sums(t, _IfmaSums(inner ? b.ulo : b.lo, inner ? b.uhi : b.hi, i0), 1, j, b.w, pz)
@inline _lu_keep!(b::_LuIfma, lower::Bool, pb, x, g::Int, s1::Int, c::Int) = _keep_residues!(_IfmaFactor(lower ? b.LT : b.UT, s1 - 1, 0), nothing, x, g, c, b.w)
@inline _lu_put!(::_LuIfma, lower::Bool, pb, sw::Int, g::Int, s1::Int) = nothing
function _lu_swap!(b::_LuIfma, ipiv, s1::Int, s2::Int, j1::Int, j2::Int)
    LT, lo, hi = b.LT, b.lo, b.hi
    _wide_parallel(1:length(b.w.p), 1) do _, ms
        @inbounds for m in ms, j in s1:s2
            p = ipiv[j]; p == j && continue
            F = LT[(j-1)>>4+1]; H = LT[(p-1)>>4+1]; f = (j - 1) & 15 + 1; h = (p - 1) & 15 + 1
            for k in 1:s1-1; F[f, k, m], H[h, k, m] = H[h, k, m], F[f, k, m]; end
            j1 > 1 && for c in s2-j1+2:j2-j1+1; lo[j, c, m], lo[p, c, m] = lo[p, c, m], lo[j, c, m]; hi[j, c, m], hi[p, c, m] = hi[p, c, m], hi[j, c, m]; end
        end
    end
end
