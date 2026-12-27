# Ozaki scheme with residues (Ozaki scheme II), part 1: primes and input residues.
#
# Row i of A gets a scale 2^{e_i} and N_ki = round(A[i, p_k]·2^{B−e_i}) (|N| < 2^B). The integer Σ_k N_ki N_kj
# (|Z| ≤ K 2^{2B}) is recovered from its residues z_m = Σ_k (N_ki mod p_m)(N_kj mod p_m) mod p_m, one exact dgemm
# per prime p_m (K((p−1)/2)² < 2^53). With P = Π p_m > 4K 2^{2B}: Z = Σ z_m c_m − qP, c_m = (P/p_m)((P/p_m)⁻¹ mod p_m),
# q = round(Σ z_m c_m / P). Only the rounding of the inputs to B = bits + ⌈log2 K⌉ + 8 bits is inexact.
#
# The three parts are independent: residues (this file) → products of residues, one dgemm per prime
# (residue_products.jl; or the IFMA kernel in ifma.jl) → reconstruction (reconstruct.jl).

const _CRT_PIECE = 16

const _CRT_RB = 64          # rows per reconstruction block

const _CRT_GRAB = 8         # reconstruction jobs taken per atomic increment

"Primes below 2^bp, largest first, until their product exceeds 2^need."
function _crt_primes(bp::Int, need::Int)
    ps = Int[]; lg = 0.0
    c = 2^bp - 1
    while lg < need
        _isprime_td(c) && (push!(ps, c); lg += log2(c))
        c -= 1
    end
    ps
end

"Trial division (a loop: the generator over a reassigned `c` boxed it and allocated at every division, 2026-12-12)."
function _isprime_td(c::Int)
    c < 2 && return false
    d = 2
    while d * d <= c
        c % d == 0 && return false
        d += 1
    end
    true
end

"Constants of Ozaki scheme II for `bits` bits and inner products of length ≤ K."
struct _CrtParams
    B::Int                    # bits of the input integers
    p::Vector{Float64}        # primes
    pinv::Vector{Float64}
    f::Vector{Float64}        # ((P/p_m)⁻¹ mod p_m)/p_m, so q = round(Σ z_m f_m)
    pw::Matrix{Float64}       # pw[k, m] = 2^{16(k−1)} mod p_m
    pw2::Matrix{Float64}      # pw2[k, m] = 2^{32(k−1)} mod p_m, symmetric (pbits = 16 only: pieces of 32 bits; else empty)
    C::Matrix{Float64}        # C[k, m] = 16-bit digit k of c_m; C[k, nm+1] = digit k of P
    nin::Int                  # input digits
    nq::Int                   # output digits
    pt::Matrix{Float64}       # pt[m, s+1] = 2^s mod p_m, symmetric, s = 0..max(B, 37) (`_limb_res!`)
    Cw::Matrix{Float64}       # as C with wbits-bit digits, the widest (≤ 32) for which the sums stay exact, if wider than 16
    nqw::Int                  # its output digits (0 if not used; `_crt_sub_block!`)
    wbits::Int
end

"(lk, B, Blo, bp) of `_CrtParams`: log2 K, the bits of the long and short input integers, the bits of the primes."
function _crt_layout(bits::Int, K::Int, pbits::Int, lo::Int)
    lk = ceil(Int, log2(max(K, 2)))
    B = bits + lk + 8; Blo = min(lo, bits) + lk + 8
    if pbits > 0
        bp = pbits
        K * Float64(2^(bp - 1))^2 < 2.0^62 || throw(ArgumentError("inner length $K too long for primes below 2^$bp"))
    else
        bp = (53 - lk) ÷ 2 + 1
        while K * ((2^bp - 2) ÷ 2)^2 >= 2^53; bp -= 1; end
    end
    lk, B, Blo, bp
end

"""
Primes below 2^bp: by default the largest bp with K((p−1)/2)² < 2^53 (exact Float64 dgemm sums); `pbits = 16` gives
primes below 2^16 whose symmetric residues fit in Int16 (SME int16 → int64 products, exact for any practical K).
With `lo` < `bits` one factor's integers have only lo + ⌈log2 K⌉ + 8 bits (its scales raised by bits − lo, see
`_input_bits` and `_crt_offsets`), and the primes cover only that smaller product.
`moduli` (non-empty) replaces the primes by the given pairwise coprime moduli, in that order (prime powers and primes
of the INT8 path, int8.jl; nothing here needs them prime: `invmod` and the residue tables work for coprime moduli);
the caller checks that their product covers B + B_lo + ⌈log2 K⌉ + 3 bits.
"""
function _CrtParams(bits::Int, K::Int; pbits::Int=0, lo::Int=bits, moduli::Vector{Int}=Int[])
    lk, B, Blo, bp = _crt_layout(bits, K, pbits, lo)
    ps = isempty(moduli) ? _crt_primes(bp, B + Blo + lk + 3) : moduli
    P = prod(BigInt, ps)
    nm = length(ps)
    nin = cld(B, _CRT_PIECE)
    nq = cld(ndigits(P; base=2) + 1, _CRT_PIECE)
    pw = [Float64(powermod(BigInt(2), _CRT_PIECE * (k - 1), p)) for k in 1:nin, p in ps]
    sym(r, p) = r > p ÷ 2 ? r - p : r
    pw2 = pbits == 16 ? [Float64(sym(powermod(BigInt(2), 2_CRT_PIECE * (k - 1), p), p)) for k in 1:cld(nin, 2), p in ps] :
                        zeros(0, nm)
    C = zeros(nq, nm + 1); f = zeros(nm)
    piece(x, k) = Float64((x >> (_CRT_PIECE * (k - 1))) & (2^_CRT_PIECE - 1))
    for (m, p) in enumerate(ps)
        Pm = P ÷ p; inv = invmod(Pm % p, p)
        f[m] = Float64(inv) / Float64(p)
        for k in 1:nq; C[k, m] = piece(Pm * inv, k); end
    end
    for k in 1:nq; C[k, nm+1] = piece(P, k); end
    pt = [Float64(sym(powermod(BigInt(2), s, p), p)) for p in ps, s in 0:max(B, 37)]
    # Wider output digits: Σ_m z_m·digit − q·digit(P) with 0 ≤ z_m < p_m, |q| ≤ nm stays below nm·(max p + 1)·2^W < 2^53
    # (W = 32 for up to 31 primes below 2^16, 31 for up to 62; about 22 for the dgemm primes below 2^27).
    W = 32
    while W > 16 && !(nm * (Float64(maximum(ps)) + 1) * (2.0^W - 1) < 2.0^53); W -= 1; end
    nqw = W > 16 ? cld(ndigits(P; base=2) + 1, W) : 0
    piecew(x, k) = Float64((x >> (W * (k - 1))) & (big(2)^W - 1))
    Cw = zeros(4cld(nqw, 4), nm + 1)                 # rows padded with zeros to a multiple of 4 (`_crt_kernel!`)
    if nqw > 0
        for (m, p) in enumerate(ps)
            Pm = P ÷ p; inv = invmod(Pm % p, p)
            for k in 1:nqw; Cw[k, m] = piecew(Pm * inv, k); end
        end
        for k in 1:nqw; Cw[k, nm+1] = piecew(P, k); end
    end
    _CrtParams(B, Float64.(ps), 1 ./ Float64.(ps), f, pw, pw2, C, nin, nq, pt, Cw, nqw, W)
end

const _CRTP_CACHE = Dict{Tuple{Int,Int,Int,Int},_CrtParams}()

const _CRTP_LOCK = ReentrantLock()

"""
`_CrtParams` cached by (bits, K rounded up to a power of 2, pbits, lo); building them takes milliseconds. lo comes from the
input values (`_input_bits`), so the cache is emptied when it reaches `_CRTP_MAX` entries (2026-12-12 review: it grew
without bound, about 0.9 MB per entry at 1024 bits).
"""
function _crt_params(bits::Int, K::Int; pbits::Int=0, lo::Int=bits)
    K2 = nextpow(2, max(K, 2)); lo = min(lo, bits); key = (bits, K2, pbits, lo)
    lock(_CRTP_LOCK) do
        haskey(_CRTP_CACHE, key) || length(_CRTP_CACHE) < _CRTP_MAX || empty!(_CRTP_CACHE)
        get!(() -> _CrtParams(bits, K2; pbits, lo), _CRTP_CACHE, key)
    end
end

const _CRTP_MAX = 32
const _NPRIMES_CACHE = Dict{Tuple{Int,Int,Int},Int}()

"""
Number of primes of `_crt_params(bits, K; pbits)` without building its tables (2026-12-12 review: `matmul_time` built
them, 0.7 s and 20 MB at 4000 bits, only to count the primes).
"""
function _crt_nprimes(bits::Int, K::Int; pbits::Int=0)
    K2 = nextpow(2, max(K, 2))
    lock(_CRTP_LOCK) do
        cp = get(_CRTP_CACHE, (bits, K2, pbits, bits), nothing)
        cp === nothing || return length(cp.p)
        get!(_NPRIMES_CACHE, (bits, K2, pbits)) do
            lk, B, Blo, bp = _crt_layout(bits, K2, pbits, bits)
            length(_crt_primes(bp, B + Blo + lk + 3))
        end
    end
end

"Per-thread scratch for computing residues (inner length ≤ nb)."
struct _ResTmp
    pcs::Vector{Float64}; PC::Matrix{Float64}; R::Matrix{Float64}; sg::Vector{Float64}
end

_ResTmp(cp::_CrtParams, nb::Int) = _ResTmp(zeros(cp.nin), zeros(nb, cp.nin), zeros(nb + 8, length(cp.p)), zeros(nb))   # R: + 8, see `_limb_res!`

# x mod p as the symmetric representative in [−(p−1)/2, (p−1)/2] (|x| < 2^52)
@inline function _smod(x::Float64, p::Float64, pinv::Float64)
    r = muladd(-round(x * pinv), p, x)
    r > p / 2 ? r - p : r < -p / 2 ? r + p : r
end

"""
x mod p for the Int16 residues of the SME path, without the corrections of `_smod` (x an integer, |x| < 2^52; p odd,
2^15 < p < 2^16): r = x − round(x/p)·p is exact, and round() is off by one only when x/p lies within the error of
x·pinv (far below 1/2) of a half integer, where r = ±(p+1)/2. So |r| ≤ (p+1)/2 ≤ 32761, which fits Int16 and the bounds
of the SME sums (they assume |r| ≤ 2^15). Any representative works for the reconstruction (`_umod`). The dgemm path keeps
`_smod`: its bound K((p−1)/2)² < 2^53 has no room. The residue stage of `_sme_residues!` is 1.17–1.19 times faster on
one thread (benchmark/gemm/smod_near.jl, 2026-12-11).
"""
@inline _smod16(x::Float64, p::Float64, pinv::Float64) = muladd(-round(x * pinv), p, x)

# x mod p in [0, p)
@inline function _umod(x::Float64, p::Float64, pinv::Float64)
    r = muladd(-floor(x * pinv), p, x)
    r < 0 ? r + p : r >= p ? r - p : r
end

# exact Int64 sums of residue products (SME path; |x| < 2^53 by the choice of K)
@inline _umod(x::Int64, p::Float64, pinv::Float64) = _umod(Float64(x), p, pinv)

"""
The W-bit digits (W = 16, or 32 for `_sme_res_panel!`) of N = round(|x| 2^{B−e}) read directly from the limbs into
pcs[1:nin] (digit 1 may reach 2^W after rounding). Return the sign (±1.0). Requires |x| < 2^e.
"""
@inline function _crt_pieces!(pcs::AbstractVector{Float64}, x::MPFRArg, B::Int, e::Int, nin::Int, W::Int=_CRT_PIECE)
    GC.@preserve x begin
        prec, sg, ex, d = _mpfr_parts(x)
        if ex < -(Int64(1) << 40)                                  # zero (or NaN, Inf)
            fill!(pcs, 0.0); return 1.0
        end
        nl = cld(prec, 64)
        r = 64nl - (ex + B - e)                                    # |x| 2^{B−e} = (mantissa integer) · 2^{−r}
        @inbounds for q in 1:nin
            pos = W * (q - 1) + r
            pcs[q] = pos >= 0 ? Float64(_getbits(d, nl, pos, W)) :
                     pos > -W ? Float64(_getbits(d, nl, 0, W + pos) << (-pos)) : 0.0
        end
        r >= 1 && (@inbounds pcs[1] += Float64(_getbits(d, nl, r - 1, 1)))   # round half up
        sg < 0 ? -1.0 : 1.0
    end
end

"""
F[k, i, m] = round(x(i, k)·2^{B−e[i]}) mod p_m (symmetric residue) for i ∈ rows, k ∈ 1:K, where x(i, k) = get(i, k) and
e[i] is set to the scale max_k |x(i,k)| < 2^{e[i]} (typemin if the row is zero). With `fixed = true` the given e[i] are
used instead (they must bound the row). Residues come from the 16-bit digits times 2^{16(q−1)} mod p_m (one small dgemm
per group of rows, sums < 2^45 are exact).
"""
function _gres!(F::AbstractArray{Float64,3}, e::AbstractVector{Int}, get::G, rows, K::Int, cp::_CrtParams, rts;
                fixed::Bool=false) where {G}
    n = min(length(rts), length(rows))
    n == 0 && return nothing
    @sync for (slot, rr) in enumerate(Iterators.partition(rows, cld(length(rows), n)))
        @_spawn _gres_rows!(F, e, get, rr, K, cp, rts[slot], Val(get(first(rows), 1) isa MultiFloat), fixed)
    end
    nothing
end

"Scale of row i of x(i, k) = get(i, k), k ∈ 1:K: max_k |x| < 2^e (typemin(Int) if the row is zero)."
function _row_scale(get::G, i, K, ::Val{true}) where {G}
    ei = typemin(Int)
    @inbounds for k in 1:K
        x0 = get(i, k)._limbs[1]
        iszero(x0) || isfinite(x0) && (ex = exponent(x0) + 2; ex > ei && (ei = ex))
    end
    ei
end

function _row_scale(get::G, i, K, ::Val{false}) where {G}
    ei = typemin(Int)
    @inbounds for k in 1:K
        ex = _mpfr_exp(get(i, k)); ex > ei && (ei = ex)
    end
    ei < -(Int64(1) << 40) ? typemin(Int) : ei
end

"Exponent l of the lowest set bit of x (x = odd · 2^l); typemax(Int) for zero or non-finite x, −2^40 for subnormal limbs."
@inline function _lowbit(x::MultiFloat{Float64,N}) where {N}
    @inbounds for t in N:-1:1
        l = x._limbs[t]
        (iszero(l) || !isfinite(l)) && continue
        u = reinterpret(UInt64, l); ex = Int((u >> 52) & 0x7ff)
        ex == 0 && return -(Int64(1) << 40)
        return ex - 1075 + trailing_zeros((u & 0x000fffffffffffff) | 0x0010000000000000)
    end
    typemax(Int)
end

_lowbit(x) = -(Int64(1) << 40)                                 # other types: all bits

@inline function _lowbit(x::BigFloat)
    GC.@preserve x _lowbit_mpfr(_mpfr_parts(x)...)
end

# SymPacked (PElem) and PackedMatrix (Ptr{BigFloat}) elements (review 2026-12-12 afternoon N1: before, all bits)
@inline _lowbit(x::Union{PElem,Ptr{BigFloat}}) = _lowbit_mpfr(_mpfr_parts(x)...)

@inline function _lowbit_mpfr(prec, _, ex, d)
    ex < -(Int64(1) << 40) && return typemax(Int)              # zero, NaN, Inf
    nl = cld(prec, 64)
    for k in 1:nl
        v = unsafe_load(d, k)
        v == 0 || return ex - 64nl + 64(k - 1) + trailing_zeros(v)
    end
    typemax(Int)
end

"""
Bits B such that every x = get(i, k) (i ∈ 1:n, k ∈ 1:K) times 2^{B − e_i} is an integer, e_i being the row scale of
`_row_scale` (as the residues use it), or `cap` if that many or more are needed (the scan stops early then: inputs that
use all their bits cost one row). With B bits the inputs are exact, so fewer primes give the same exact products
(Float64 values or small integers stored in a wider type).
"""
function _needed_bits(get::G, n::Int, K::Int, v::Val, cap::Int; threaded::Bool=true) where {G}
    need = Threads.Atomic{Int}(0)
    function row(i)
        need[] >= cap && return
        ei = _row_scale(get, i, K, v)
        ei == typemin(Int) && return
        nb = 0; eb = _el_bytes(get(i, 1))
        for k in 1:K
            k + 16 <= K && _prefetch_el(get(i, k + 16), eb)
            l = _lowbit(get(i, k))
            l == typemax(Int) && continue
            nb = max(nb, ei - l)
            nb >= cap && break
        end
        Threads.atomic_max!(need, nb)
    end
    if threaded
        @_threads for i in 1:n; row(i); end
    else
        for i in 1:n; row(i); end
    end
    min(need[], cap)
end

"Whether `gemm_ozaki!` chooses the primes by the bits the inputs use (tests and benchmarks switch it off to compare)."
const _DATA_BITS = Ref(true)

"The vectors of a factor of a product, x(i, k): the rows of A, or the columns of A after column j0."
struct _Rows{X}; A::X; _Rows(A::AbstractMatrix) = new{typeof(A)}(A); end      # (the default constructor is ambiguous with MultiFloats')
struct _Cols{X}; A::X; j0::Int; end
@inline _at(r::_Rows, i, k) = _el(r.A, i, k)
@inline _at(r::_Cols, i, k) = _el(r.A, k, r.j0 + i)

"""
Input bits (ba, bb) of A and of B: `bits` (those of C), or fewer for a factor whose entries are all exact with at least
24 bits fewer (`_needed_bits`; about 1.5 primes fewer each). The scan stops at the first row that needs more, so inputs
that use all their bits cost one row: scanning all of a BigFloat matrix to save one prime was slower than the prime (6%
at M = 2000). `_crt_offsets` turns (ba, bb) into the primes and the raise of each factor's scales.
"""
function _input_bits(A::AbstractMatrix, B::AbstractMatrix, bits::Int, K::Int; threaded::Bool=true)
    (_DATA_BITS[] && !isempty(A) && !isempty(B)) || return (bits, bits)
    lk = ceil(Int, log2(nextpow(2, max(K, 2)))); cap = bits + lk + 8 - 24     # B of `_CrtParams`, less 24 bits
    needed(x, n) = (b = _needed_bits((i, k) -> _at(x, i, k), n, K, Val(_at(x, 1, 1) isa MultiFloat), cap; threaded); b < cap ? max(1, b - lk - 8) : bits)
    (needed(_Rows(A), size(A, 1)), needed(_Cols(B, 0), size(B, 2)))
end

"""
(params, raise of A's scales, raise of B's scales) for the input bits (ba, bb) of `_input_bits`: the primes cover
integers of max(ba, bb) + ⌈log2 K⌉ + 8 and min(ba, bb) + ⌈log2 K⌉ + 8 bits; the factor with fewer bits gets its row
scales raised by |ba − bb|, so its integers N = x·2^{B − e − raise} stay exact and short.
"""
_crt_offsets(ib::Tuple{Int,Int}, K::Int; pbits::Int=0) =
    (hi = max(ib...); (_crt_params(hi, K; pbits, lo=min(ib...)), hi - ib[1], hi - ib[2]))

"e[i] = row scale (`_row_scale`) + off for i ∈ rows (residues with `fixed=true` then use these scales)."
function _row_scales!(e::AbstractVector{Int}, get::G, rows, K::Int, off::Int) where {G}
    v = Val(get(first(rows), 1) isa MultiFloat)
    @_threads for i in rows
        x = _row_scale(get, i, K, v); e[i] = x == typemin(Int) ? x : x + off
    end
    e
end

"""
Digits of MultiFloat rows: each limb y = x_l 2^{B−e} is rounded to an integer on its own (the limbs do not overlap,
so the total differs from round(x 2^{B−e}) by at most N/2), and its W-bit digits (W = 16 or 32) are added with its sign
into the digit slots PC[(r−1)K + k, q] of row r of grp (|slot| < N·2^W); sg ← 1. e[i] is set to the scale unless `fixed`.
"""
function _digit_rows!(PC, sg, e, get::G, grp, K, B, nin, pcs, v::Val{true}, fixed::Bool, W::Int=_CRT_PIECE) where {G}
    msk = (UInt64(1) << W) - 1
    fill!(PC, 0.0)
    @inbounds for (r, i) in enumerate(grp)
        o = (r - 1) * K
        for k in 1:K; sg[o+k] = 1.0; end
        ei = fixed ? e[i] : (e[i] = _row_scale(get, i, K, v))
        ei == typemin(Int) && continue                 # zero row: zero digits
        d = B - ei; fast = -1022 <= d <= 1023          # y0·2^d by one multiplication (as exact as ldexp)
        sc = fast ? reinterpret(Float64, UInt64(d + 1023) << 52) : 1.0
        for k in 1:K
            for y0 in get(i, k)._limbs
                t = round(fast ? y0 * sc : ldexp(y0, d))
                iszero(t) && continue
                # |t| ≥ 1 is an integer: its 53-bit significand mt and shift sh with |t| = mt·2^sh (sh = 0 below 2^53)
                ub = reinterpret(UInt64, abs(t)); ex = Int(ub >> 52) - 1023
                sh = max(ex - 52, 0)
                mt = ex <= 52 ? unsafe_trunc(UInt64, abs(t)) : (ub & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
                s = t < 0 ? -1.0 : 1.0
                for q in sh ÷ W:min((sh + 52) ÷ W, nin - 1)
                    lo = W * q - sh
                    PC[o+k, q+1] += s * Float64((lo >= 0 ? mt >> lo : mt << -lo) & msk)
                end
            end
        end
    end
    nothing
end

"""
Digits of MPFR rows: PC[(r−1)K + k, q] = W-bit digits (W = 16 or 32) of round(|x| 2^{B−e}) read from the limbs,
sg[(r−1)K + k] = sign. e[i] is set to the scale unless `fixed`.
"""
function _digit_rows!(PC, sg, e, get::G, grp, K, B, nin, pcs, v::Val{false}, fixed::Bool, W::Int=_CRT_PIECE) where {G}
    @inbounds for (r, i) in enumerate(grp)
        o = (r - 1) * K
        ei = fixed ? e[i] : (e[i] = _row_scale(get, i, K, v))
        if ei == typemin(Int)                          # zero row
            for k in 1:K; sg[o+k] = 1.0; for q in 1:nin; PC[o+k, q] = 0.0; end; end
            continue
        end
        nb = _el_bytes(get(i, 1)); inext = r < length(grp) ? grp[r+1] : i
        for k in 1:K
            # the element 16 ahead in this order (into the next row: the SME rows are only 32 long): scattered BigFloats
            # 2–5 times faster
            kp = k + 16
            kp <= K ? _prefetch_el(get(i, kp), nb) : inext != i && kp - K <= K && _prefetch_el(get(inext, kp - K), nb)
            sg[o+k] = _crt_pieces!(pcs, get(i, k), B, ei, nin, W)
            for q in 1:nin; PC[o+k, q] = pcs[q]; end
        end
    end
    nothing
end

"Whether MultiFloat residues (SME and dgemm paths) use `_limb_res!` (else digits and a dgemm, as for BigFloat; for comparisons)."
const _LIMB_RES = Ref(true)

"""
Residues of MultiFloat rows straight from the limbs (SME primes < 2^16, or dgemm primes < 2^27 with m in 3 parts of
18 bits): each limb y is rounded on its own to
t = round(y·2^{B−e}) = m·2^sh (m < 2^53, as `_digit_rows!` does), and m = mh·2^26 + ml gives
R[(r−1)kn + k, p] = Σ_limbs ± (mh·(2^{sh+26} mod p) + ml·(2^{sh} mod p)) with the symmetric powers of `cp.pt`: products
below 2^42 and sums below 2^46, exact in Float64, ≡ the integer mod p (`_smod` then gives the same residues as the digits
and the dgemm). The primes are the inner loop, so each sum stays in a register; R's rows must not be 2^k apart (29
stores 8 KiB apart share two cache sets). 2.5 and 1.8 times faster than digits + dgemm for Float64x2 and x4
(docs/worklog/2026-12-11_0958.md). sg ← 1; e is given (`fixed`); non-finite limbs add nothing, as in `_digit_rows!`.
"""
function _limb_res!(R, sg, ep, get::G, nr::Int, kn::Int, cp::_CrtParams) where {G}
    N = Val(length(get(1, 1)._limbs))       # primes < 2^16 (SME): m = mh·2^26 + ml; else (< 2^26, dgemm): 3 parts of 18 bits
    maximum(cp.p) < 65536 ? _limb_res!(R, sg, ep, get, nr, kn, cp, N, Val(2)) : _limb_res!(R, sg, ep, get, nr, kn, cp, N, Val(3))
end

@inline function _limb_parts(y::Float64, d::Int, fast::Bool, sc::Float64, smax::Int, ::Val{S}) where {S}
    t = round(fast ? y * sc : ldexp(y, d))
    a = abs(t); ub = reinterpret(UInt64, a); ex = Int(ub >> 52) - 1023
    sh = min(max(ex - 52, 0), smax)
    mt = (iszero(t) || !isfinite(t)) ? UInt64(0) :
         ex <= 52 ? unsafe_trunc(UInt64, a) : (ub & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
    s = t < 0 ? -1.0 : 1.0
    S == 2 ? (s * Float64(mt >> 26), s * Float64(mt & 0x3ffffff), 0.0, sh) :      # parts at 2^{sh+26}, 2^sh
             (s * Float64(mt >> 36), s * Float64((mt >> 18) & 0x3ffff), s * Float64(mt & 0x3ffff), sh)  # 2^{sh+36}, 2^{sh+18}, 2^sh
end

# S = 2: products < 2^15·2^27, S = 3: < 2^25·2^18; sums of N·S of them < 2^47 for N ≤ 4 (and < 2^53 for any MultiFloat)
function _limb_res!(R, sg, ep, get::G, nr::Int, kn::Int, cp::_CrtParams, ::Val{N}, ::Val{S}) where {G,N,S}
    nm = length(cp.p); pt = cp.pt; smax = size(pt, 2) - 38       # sh + 36 ≤ max(B, 37) (|t| < 2^B for finite limbs)
    @inbounds for r in 1:nr
        o = (r - 1) * kn; ei = ep[r]
        for k in 1:kn; sg[o+k] = 1.0; end
        if ei == typemin(Int)                                  # zero row
            for m in 1:nm, k in 1:kn; R[o+k, m] = 0.0; end
            continue
        end
        d = cp.B - ei; fast = -1022 <= d <= 1023
        sc = fast ? reinterpret(Float64, UInt64(d + 1023) << 52) : 1.0
        if S == 2
            # Two elements × two primes per step (4 sums in registers), the last prime alone when their number is odd:
            # 13% (x2) / 18% (x4) faster on one thread than one element per vectorized prime loop, whose set-up and
            # remainder were paid per element (benchmark/gemm/limb_even.jl, 2026-12-11). Same sums in the same order.
            for k in 1:2:kn
                k2 = min(k + 1, kn)                            # (odd kn: the last element twice)
                L1 = get(r, k)._limbs; L2 = get(r, k2)._limbs
                p1 = ntuple(l -> _limb_parts(L1[l], d, fast, sc, smax, Val(2)), Val(N))
                p2 = ntuple(l -> _limb_parts(L2[l], d, fast, sc, smax, Val(2)), Val(N))
                for m in 1:2:nm-1
                    a0 = 0.0; a1 = 0.0; b0 = 0.0; b1 = 0.0
                    for l in 1:N
                        c1 = p1[l][4] + 27; c0 = p1[l][4] + 1; e1 = p2[l][4] + 27; e0 = p2[l][4] + 1
                        a0 = muladd(p1[l][1], pt[m, c1], muladd(p1[l][2], pt[m, c0], a0))
                        a1 = muladd(p1[l][1], pt[m+1, c1], muladd(p1[l][2], pt[m+1, c0], a1))
                        b0 = muladd(p2[l][1], pt[m, e1], muladd(p2[l][2], pt[m, e0], b0))
                        b1 = muladd(p2[l][1], pt[m+1, e1], muladd(p2[l][2], pt[m+1, e0], b1))
                    end
                    R[o+k, m] = a0; R[o+k, m+1] = a1; R[o+k2, m] = b0; R[o+k2, m+1] = b1
                end
                if isodd(nm)
                    a = 0.0; b = 0.0
                    for l in 1:N
                        a = muladd(p1[l][1], pt[nm, p1[l][4] + 27], muladd(p1[l][2], pt[nm, p1[l][4] + 1], a))
                        b = muladd(p2[l][1], pt[nm, p2[l][4] + 27], muladd(p2[l][2], pt[nm, p2[l][4] + 1], b))
                    end
                    R[o+k, nm] = a; R[o+k2, nm] = b
                end
            end
            continue
        end
        for k in 1:kn
            L = get(r, k)._limbs
            ps = ntuple(l -> _limb_parts(L[l], d, fast, sc, smax, Val(S)), Val(N))
            # ivdep: R (scratch) and the table pt are different arrays (no run-time alias checks per element).
            @simd ivdep for m in 1:nm
                a = 0.0
                for l in 1:N
                    a = muladd(ps[l][1], pt[m, ps[l][4] + 37],
                               muladd(ps[l][2], pt[m, ps[l][4] + 19], muladd(ps[l][3], pt[m, ps[l][4] + 1], a)))
                end
                R[o+k, m] = a
            end
        end
    end
    nothing
end

"""
Residues of rows: the 16-bit digits (`_digit_rows!`) times 2^{16(q−1)} mod p_m in one small dgemm per group of rows
(sums < 2^45 are exact), then the symmetric residue, times the sign.
"""
function _gres_rows!(F, e, get::G, rows, K, cp::_CrtParams, rt::_ResTmp, v::Val, fixed::Bool) where {G}
    nm = length(cp.p); B = cp.B; nin = cp.nin; sg = rt.sg
    rb = max(1, size(rt.PC, 1) ÷ K)                       # rows per dgemm (short rows are batched)
    @inbounds for grp in Iterators.partition(rows, rb)
        n = length(grp) * K
        PC = view(rt.PC, 1:n, :); R = view(rt.R, 1:n, :)
        if v isa Val{true} && _LIMB_RES[]                     # MultiFloat: residues from the limbs (dgemm primes: 3 parts)
            fixed || for i in grp; e[i] = _row_scale(get, i, K, v); end
            _limb_res!(R, sg, view(e, grp), (r, k) -> get(grp[r], k), length(grp), K, cp)
        else
            _digit_rows!(PC, sg, e, get, grp, K, B, nin, rt.pcs, v, fixed)
            BLAS.gemm!('N', 'N', 1.0, PC, cp.pw, 0.0, R)
        end
        for m in 1:nm
            pm = cp.p[m]; pi = cp.pinv[m]
            for (r, i) in enumerate(grp)
                o = (r - 1) * K
                @simd for k in 1:K
                    F[k, i, m] = sg[o+k] * _smod(R[o+k, m], pm, pi)
                end
            end
        end
    end
    nothing
end
