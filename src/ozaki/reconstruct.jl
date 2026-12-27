# Ozaki scheme with residues, part 3: reconstruction. From the residues of Z modulo each prime: z_m and q, the
# 16-bit digit sums Σ z_m c_m − qP (exact in Float64, one small dgemm per 64 elements), carries, and one rounding
# into the target element (BigFloat: mpfr_set_z_2exp; MultiFloat: limbs).

"Per-thread scratch for reconstruction."
struct _CrtTmp
    zb::Matrix{Float64}      # residues of a row block (and −q in column nm+1)
    acc::Matrix{Float64}     # 16-bit digit sums (zb · Cᵀ)
    s::Vector{Float64}
    big::BigInt
    t::BigFloat
end

_CrtTmp(cp::_CrtParams, prec::Int) = _CrtTmp(length(cp.p), cp.nq, prec)

"Scratch for nm residues and nq 16-bit output digits, target precision prec."
function _CrtTmp(nm::Int, nq::Int, prec::Int)
    nl = cld(nq, 4)
    _CrtTmp(zeros(_CRT_RB, nm + 1), zeros(_CRT_RB, nq), zeros(_CRT_RB), Base.GMP.MPZ.realloc2(64(nl + 1)), BigFloat(; precision=64cld(prec + 64, 64)))
end

"""
A[r0 + i, c] −= Z_i · 2^{e[i]+fj−2B} for i = 1..nr, where Z[i, :] holds the residues of Z_i (multiples of p allowed).
z_m and q first, then the 16-bit digit sums Σ z_m c_m − qP (exact, |·| < 2^46) for all nr rows in one dgemm.
"""
function _crt_sub_block!(A, r0, c, nr, e, fj, cp::_CrtParams, tmp::_CrtTmp, Z=tmp.zb)
    fj == typemin(Int) && return _crt_keep_rows!(A, r0, c, nr, _CRT_FROM[])
    nm = length(cp.p); nq = cp.nq; zb = tmp.zb; acc = tmp.acc
    s = tmp.s; fill!(s, 0.0)
    @inbounds for m in 1:nm
        pm = cp.p[m]; pi = cp.pinv[m]; fm = cp.f[m]
        @simd for i in 1:nr
            zm = _umod(Z[i, m], pm, pi)
            zb[i, m] = zm; s[i] = muladd(zm, fm, s[i])
        end
    end
    @inbounds for i in 1:nr; zb[i, nm+1] = -round(s[i]); end
    if cp.nqw > 0 && _CRT32[]                      # wider digits: fewer columns in the dgemm and the carries
        nq4 = size(cp.Cw, 1)
        if _CRT_KERNEL[] && nq4 <= size(acc, 2) && size(zb, 1) == _CRT_RB
            _crt_kernel!(acc, zb, cp.Cw, nm + 1, cp.nqw, nr)
        else
            BLAS.gemm!('N', 'T', 1.0, view(zb, 1:nr, :), view(cp.Cw, 1:cp.nqw, :), 0.0, view(acc, 1:nr, 1:cp.nqw))
        end
        _crt_store!(A, r0, c, nr, e, fj, cp, tmp, _crt_digitsw!(acc, s, reinterpret(Int64, zb), nr, cp.nqw, cp.wbits)...)
    else
        BLAS.gemm!('N', 'T', 1.0, view(zb, 1:nr, :), cp.C, 0.0, view(acc, 1:nr, :))
        _crt_store!(A, r0, c, nr, e, fj, cp, tmp, _crt_digits!(acc, s, nr, nq)...)
    end
    nothing
end

"""
Output of the BigFloat reconstruction (`_crt_store!`): `nothing`, C ← C − t (the default); `0`, C ← −t; a matrix X of C's
shape, C ← X − t (elements without a term: +0, or X's). The same bits as filling C with +0 (or a copy of X) and
subtracting: MPFR computes 0 − t as −t rounded to C's precision, and +0 keeps its sign; without the pass over C (22:28).
Set only around the refinement's products into work arrays (`_mul_into!`, `_bf_step!`); the `gemm_ozaki!` paths that do
not reconstruct each element once here fill C first (`_crt_plain`).
"""
const _CRT_FROM = Base.ScopedValues.ScopedValue{Any}(nothing)

_crt_zero!(x) = _mpcall(px -> ccall((:mpfr_set_zero, :libmpfr), Cvoid, (_PB, Cint), px, 1), x)   # +0
"An element of C without a term: unchanged (`nothing`), +0 (`0`), or X[i, j] (a matrix X)."
@inline _crt_keep!(x, ::Nothing, i, j) = nothing
@inline _crt_keep!(x, ::Integer, i, j) = _crt_zero!(x)
@inline _crt_keep!(x, X::AbstractMatrix, i, j) = mpfr_set!(x, @inbounds X[i, j])
_crt_keep_rows!(A, r0, c, nr, ::Nothing) = nothing
_crt_keep_rows!(A, r0, c, nr, from) = (for i in 1:nr; _crt_keep!(_el(A, r0 + i, c), from, r0 + i, c); end; nothing)

"C as `_CRT_FROM` asks before C ← C ± A B by a path that adds into C (nothing to do in the default mode)."
function _crt_init!(C)
    from = _CRT_FROM[]
    from === nothing && return C
    @_threads for j in axes(C, 2)
        for i in axes(C, 1); _crt_keep!(_el(C, i, j), from, i, j); end
    end
    C
end

"f() for a product path that adds into C: C prepared by `_crt_init!`, then f in the default mode."
_crt_plain(f, C) = _CRT_FROM[] === nothing ? f() : (_crt_init!(C); Base.ScopedValues.with(f, _CRT_FROM => nothing))

"Whether `_crt_sub_block!` uses the wider digits `cp.Cw` when they exist (switch for comparisons and tests)."
const _CRT32 = Ref(true)

"Whether the wider digits use `_crt_kernel!` instead of OpenBLAS (switch for comparisons and tests)."
const _CRT_KERNEL = Ref(true)

"""
acc[i, k] = Σ_{m ≤ nm} a[i, m] c[k, m] for the rows i ≤ nr (rounded up to 8) of a and k ≤ nq, in blocks of 8 rows × 4 digits kept in
registers and a last block of nq mod 4 digits (only the digits needed: 9 for Float64x2, where blocks of 4 computed 12;
the kernel 19% faster there, benchmark/gemm/crt_kernel_tail.jl, 2026-12-11). Replaces OpenBLAS for these small products (64 × 31 × 16 for Float64x4): 1.3 times faster
on one thread and 1.6 times with 8 threads at once, where each OpenBLAS call slowed 2.3 times.
The sums are integers below 2^53, exact in any order, so the result equals the dgemm's.
"""
function _crt_kernel!(acc::Matrix{Float64}, a::Matrix{Float64}, c::Matrix{Float64}, nm::Int, nq::Int, nr::Int=_CRT_RB)
    k0 = 0; n8 = min(8cld(nr, 8), _CRT_RB)        # rows 1:nr (in blocks of 8; the rows after nr are not read)
    while k0 + 4 <= nq; _crt_kernel_block!(acc, a, c, nm, k0, Val(4), n8); k0 += 4; end
    r = nq - k0
    r == 3 ? _crt_kernel_block!(acc, a, c, nm, k0, Val(3), n8) : r == 2 ? _crt_kernel_block!(acc, a, c, nm, k0, Val(2), n8) :
    r == 1 ? _crt_kernel_block!(acc, a, c, nm, k0, Val(1), n8) : nothing
    acc
end

# digits k0 + 1 … k0 + J of rows 1:n8 (a multiple of 8, at most _CRT_RB), 8 rows × J digits in registers
for J in 1:4
    @eval function _crt_kernel_block!(acc::Matrix{Float64}, a::Matrix{Float64}, c::Matrix{Float64}, nm::Int, k0::Int, ::Val{$J},
                                      n8::Int=_CRT_RB)
        @inbounds for i0 in 0:8:n8-1
            Base.Cartesian.@nexprs $J j -> Base.Cartesian.@nexprs 8 i -> s_i_j = 0.0
            for m in 1:nm
                Base.Cartesian.@nexprs 8 i -> a_i = a[i0 + i, m]
                Base.Cartesian.@nexprs $J j -> c_j = c[k0 + j, m]
                Base.Cartesian.@nexprs $J j -> Base.Cartesian.@nexprs 8 i -> s_i_j = muladd(a_i, c_j, s_i_j)
            end
            Base.Cartesian.@nexprs $J j -> Base.Cartesian.@nexprs 8 i -> acc[i0 + i, k0 + j] = s_i_j
        end
        nothing
    end
end

"""
As `_crt_digits!` for W-bit digit sums (17 ≤ W ≤ 32, |·| < 2^53): carried into W-bit digits, which are packed into
64-bit words in `wd` (the residue scratch, free after the dgemm; at most one word more than with 16-bit digits).
"""
function _crt_digitsw!(acc::Matrix{Float64}, s::Vector{Float64}, wd::AbstractMatrix{Int64}, nr::Int, nq::Int, W::Int)
    nl = cld(W * nq, 64); top = W * nq - 64(nl - 1); msk = (Int64(1) << W) - 1
    cyv = reinterpret(Int64, s)
    @inbounds begin
        @simd for i in 1:nr; cyv[i] = 0; end
        for l in 1:nl; @simd for i in 1:nr; wd[i, l] = 0; end; end
        for k in 1:nq
            pos = W * (k - 1); l = pos >> 6 + 1; sh = pos & 63
            if sh + W <= 64
                @simd for i in 1:nr
                    v = unsafe_trunc(Int64, acc[i, k]) + cyv[i]
                    wd[i, l] |= (v & msk) << sh; cyv[i] = v >> W
                end
            else                                                    # the digit runs into the next word
                @simd for i in 1:nr
                    v = unsafe_trunc(Int64, acc[i, k]) + cyv[i]
                    d = v & msk; cyv[i] = v >> W
                    wd[i, l] |= d << sh; wd[i, l+1] |= d >>> (64 - sh)
                end
            end
        end
    end
    (wd, cyv, nl, top)
end

"""
Carry the digit sums acc[i, k] (exact integers, |·| < 2^47) of rows i = 1..nr into 16-bit digits and pack them four to a
64-bit word. Return (ai, cyv, nl, top): word l of row i in ai[i, l] (two's complement), the final carry (0 or −1) in
cyv[i], nl words, and `top` bits used in the last word. ai and cyv reuse the storage of acc and s.
"""
function _crt_digits!(acc::Matrix{Float64}, s::Vector{Float64}, nr::Int, nq::Int)
    nl = cld(nq, 4); top = nq - 4(nl - 1)
    # normalize to [0, 2^16) with carries, vectorized across rows (|Z| < P/2, so the final carry is 0 or −1)
    ai = reinterpret(Int64, acc); cyv = reinterpret(Int64, s)
    @inbounds begin
        @simd for i in 1:nr; cyv[i] = 0; end
        for k in 1:nq
            @simd for i in 1:nr
                v = unsafe_trunc(Int64, acc[i, k]) + cyv[i]
                ai[i, k] = v & 0xffff; cyv[i] = v >> 16
            end
        end
    end
    @inbounds for l in 1:nl                                         # pack 4 digits per 64-bit word (word l in column l)
        k = 4(l - 1)
        if k + 4 <= nq
            @simd for i in 1:nr; ai[i, l] = ai[i, k+1] | (ai[i, k+2] << 16) | (ai[i, k+3] << 32) | (ai[i, k+4] << 48); end
        else
            for i in 1:nr
                w = ai[i, k+1]
                for q in 1:nq-k-1; w |= ai[i, k+q+1] << (16q); end
                ai[i, l] = w
            end
        end
    end
    (ai, cyv, nl, 16top)
end

"Two's complement words of row i → magnitude in d[1:nl]; return (number of words, negative?) (0 words if zero)."
@inline function _crt_words!(d, ai, cyv, i, nl, top)
    nz = UInt64(0)
    @inbounds for l in 1:nl; w = reinterpret(UInt64, ai[i, l]); unsafe_store!(d, w, l); nz |= w; end
    neg = @inbounds cyv[i] < 0
    if neg
        top < 64 && unsafe_store!(d, unsafe_load(d, nl) | ~((UInt64(1) << top) - 1), nl)
        cy = UInt64(1)
        for l in 1:nl
            x = ~unsafe_load(d, l) + cy
            cy = (cy == 1 && x == 0) ? UInt64(1) : UInt64(0)
            unsafe_store!(d, x, l)
        end
    elseif nz == 0
        return 0, false
    end
    n = nl
    while n > 0 && unsafe_load(d, n) == 0; n -= 1; end
    n, neg
end

# MultiFloat: the integer from its top 53-bit fields (exact Float64 each, disjoint bits, truncated below
# nbits + 12 bits). The fields are already a non-overlapping expansion: the lowest ones are summed into the last limb
# and one renormalization gives the MultiFloat.
_nfields(::Type{MultiFloat{Float64,N}}) where {N} = cld(53N + 12, 53)

@inline function _crt_field(d, n, tb, f, sc)
    pos = tb - 53f
    pos <= -53 && return 0.0
    ldexp(Float64(pos >= 0 ? _getbits(d, n, pos, 53) : _getbits(d, n, 0, 53 + pos)), max(pos, 0) + sc)
end

# The same fields scaled by multiplying with powers of two (exact while all of them stay normal).
@inline function _crt_field_fast(d, n, tb, f, sc0)
    pos = tb - 53f
    pos <= -53 && return 0.0
    pos >= 0 ? Float64(_getbits(d, n, pos, 53)) * sc0 * _POW2M53[f] : Float64(_getbits(d, n, 0, 53 + pos)) * sc0 * _POW2M53[f] * exp2(-pos)
end

const _POW2M53 = ntuple(f -> exp2(-53(f - 1)), 16)

function _crt_store!(A::AbstractMatrix{MultiFloat{Float64,N}}, r0, c, nr, e, fj, cp, tmp, ai, cyv, nl, top) where {N}   # cp has B; tmp has big
    T = MultiFloat{Float64,N}; d = tmp.big.d
    @inbounds for i in 1:nr
        e[i] == typemin(Int) && continue
        n, neg = _crt_words!(d, ai, cyv, i, nl, top)
        n == 0 && continue
        sc = e[i] + fj - 2cp.B; tb = 64n - leading_zeros(unsafe_load(d, n))
        k0 = tb - 53 + sc                                       # the top field is an integer < 2^53 times 2^k0
        fs = -960 < k0 - 53 * _nfields(T) && k0 < 960 ?
             (sc0 = exp2(k0); ntuple(f -> _crt_field_fast(d, n, tb, f, sc0), Val(_nfields(T)))) :
             ntuple(f -> _crt_field(d, n, tb, f, sc), Val(_nfields(T)))
        v = T(MultiFloats.renormalize(ntuple(l -> l < N ? fs[l] : +(fs[N:end]...), Val(N))))
        # a zero target (a fresh product, a zeroed buffer) takes ±v as it is: the same bits as 0 ∓ v for v ≠ 0, without the
        # MultiFloat addition (7 ns per element for Float64x4, benchmark/gemm/recon_store.jl, 2026-12-11)
        a = A[r0 + i, c]
        A[r0 + i, c] = iszero(a._limbs[1]) && !iszero(v._limbs[1]) ? (neg ? v : -v) : (neg ? a + v : a - v)
    end
    nothing
end

_crt_store!(A, r0, c, nr, e, fj, cp, tmp, ai, cyv, nl, top) =   # cp has B; tmp has big and t
    _crt_store_bf!(A, r0, c, nr, e, fj, cp, tmp, ai, cyv, nl, top, _CRT_FROM[])

function _crt_store_bf!(A, r0, c, nr, e, fj, cp, tmp, ai, cyv, nl, top, from::F) where {F}   # from: `_CRT_FROM`
    d = tmp.big.d; t = tmp.t
    @inbounds for i in 1:nr
        n, neg = e[i] == typemin(Int) ? (0, false) : _crt_words!(d, ai, cyv, i, nl, top)
        if n == 0
            from === nothing || _crt_keep!(_el(A, r0 + i, c), from, r0 + i, c)
            continue
        end
        _set_words!(t, d, n, neg, e[i] + fj - 2cp.B)
        x = _el(A, r0 + i, c)
        from === nothing ? mpfr_sub!(x, x, t) : from isa Integer ? mpfr_neg!(x, t) : mpfr_sub!(x, from[r0 + i, c], t)
    end
    nothing
end

"""
t ← ±(the integer in the n limbs at d)·2^sc, written directly into t's limbs and truncated to its precision (a multiple
of 64 bits and at least 64 bits more than the target, so the truncation lies below the final rounding of x − t).
"""
@inline function _set_words!(t::BigFloat, d::Ptr{UInt64}, n::Int, neg::Bool, sc::Int)
    GC.@preserve t begin
        p = Ptr{UInt8}(_p(t))
        tl = unsafe_load(Ptr{Clong}(p)) >> 6; td = unsafe_load(Ptr{Ptr{UInt64}}(p + 24))
        lz = leading_zeros(unsafe_load(d, n))
        for k in 0:tl-1                                   # limb tl − k of t from limbs n − k and n − k − 1
            l = n - k
            hi = l >= 1 ? unsafe_load(d, l) : UInt64(0)
            lo = l >= 2 ? unsafe_load(d, l - 1) : UInt64(0)
            unsafe_store!(td, lz == 0 ? hi : (hi << lz) | (lo >> (64 - lz)), tl - k)
        end
        unsafe_store!(Ptr{Cint}(p + 8), neg ? Cint(-1) : Cint(1))
        unsafe_store!(Ptr{Clong}(p + 16), Clong(64n - lz + sc))
    end
    t
end

# Job q (1-based) is (column j, row block starting at i1): columns j0..j1 in order, each with blocks s, s+64, … (s = max(j, rl)).
function _crt_recon_worker!(A, G, e, cp, tmp::_CrtTmp, next, j0, j1, Mr, c0, rl::Int=1, i0::Int=j0)
    j = j0; base = 0; s = max(j, rl); nj = cld(Mr - s + 1, _CRT_RB)
    while true
        q0 = Threads.atomic_add!(next, _CRT_GRAB)
        for q in q0:q0+_CRT_GRAB-1
            while q > base + nj
                base += nj; j += 1
                j > j1 && return nothing
                s = max(j, rl); nj = cld(Mr - s + 1, _CRT_RB)
            end
            i1 = s + _CRT_RB * (q - base - 1); i2 = min(i1 + _CRT_RB - 1, Mr); gj = j - j0 + 1
            _crt_sub_block!(A, c0 + i1 - 1, c0 + j, i2 - i1 + 1, view(e, i1:i2), e[j], cp, tmp,
                            view(G, i1 - i0 + 1:i2 - i0 + 1, gj, :))
        end
    end
end

"""
Run f(tmp, i1, i2, j) on the blocks of rows i1:i2 (at most `_CRT_RB` rows) of column j ∈ 1:nc of an M1 × nc block, in
parallel; each task has its own scratch tmps[slot].
"""
function _recon_blocks!(f::F, tmps, M1::Int, nc::Int) where {F}
    nrj = cld(M1, _CRT_RB); njobs = nc * nrj
    next = Threads.Atomic{Int}(1)
    @sync for slot in 1:min(length(tmps), njobs)
        @_spawn begin
            tmp = tmps[slot]
            while (q = Threads.atomic_add!(next, 1)) <= njobs
                j = (q - 1) ÷ nrj + 1; i1 = ((q - 1) % nrj) * _CRT_RB + 1
                f(tmp, i1, min(i1 + _CRT_RB - 1, M1), j)
            end
        end
    end
    nothing
end
