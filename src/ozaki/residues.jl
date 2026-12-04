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
        isp = c > 1 && all(c % d != 0 for d in 2:isqrt(c))
        isp && (push!(ps, c); lg += log2(c))
        c -= 1
    end
    ps
end

"Constants of Ozaki scheme II for `bits` bits and inner products of length ≤ K."
struct _CrtParams
    B::Int                    # bits of the input integers
    p::Vector{Float64}        # primes
    pinv::Vector{Float64}
    f::Vector{Float64}        # ((P/p_m)⁻¹ mod p_m)/p_m, so q = round(Σ z_m f_m)
    pw::Matrix{Float64}       # pw[k, m] = 2^{16(k−1)} mod p_m
    C::Matrix{Float64}        # C[k, m] = 16-bit digit k of c_m; C[k, nm+1] = digit k of P
    nin::Int                  # input digits
    nq::Int                   # output digits
end

function _CrtParams(bits::Int, K::Int)
    lk = ceil(Int, log2(max(K, 2)))
    B = bits + lk + 8
    bp = (53 - lk) ÷ 2 + 1
    while K * ((2^bp - 2) ÷ 2)^2 >= 2^53; bp -= 1; end
    ps = _crt_primes(bp, 2B + lk + 3)
    P = prod(BigInt, ps)
    nm = length(ps)
    nin = cld(B, _CRT_PIECE)
    nq = cld(ndigits(P; base=2) + 1, _CRT_PIECE)
    pw = [Float64(powermod(BigInt(2), _CRT_PIECE * (k - 1), p)) for k in 1:nin, p in ps]
    C = zeros(nq, nm + 1); f = zeros(nm)
    piece(x, k) = Float64((x >> (_CRT_PIECE * (k - 1))) & (2^_CRT_PIECE - 1))
    for (m, p) in enumerate(ps)
        Pm = P ÷ p; inv = invmod(Pm % p, p)
        f[m] = Float64(inv) / Float64(p)
        for k in 1:nq; C[k, m] = piece(Pm * inv, k); end
    end
    for k in 1:nq; C[k, nm+1] = piece(P, k); end
    _CrtParams(B, Float64.(ps), 1 ./ Float64.(ps), f, pw, C, nin, nq)
end

const _CRTP_CACHE = Dict{Tuple{Int,Int},_CrtParams}()

const _CRTP_LOCK = ReentrantLock()

"`_CrtParams` cached by (bits, K rounded up to a power of 2); building them takes milliseconds."
_crt_params(bits::Int, K::Int) = (K2 = nextpow(2, max(K, 2)); lock(() -> get!(() -> _CrtParams(bits, K2), _CRTP_CACHE, (bits, K2)), _CRTP_LOCK))

"Per-thread scratch for computing residues (inner length ≤ nb)."
struct _ResTmp
    pcs::Vector{Float64}; PC::Matrix{Float64}; R::Matrix{Float64}; sg::Vector{Float64}
end

_ResTmp(cp::_CrtParams, nb::Int) = _ResTmp(zeros(cp.nin), zeros(nb, cp.nin), zeros(nb, length(cp.p)), zeros(nb))

# x mod p as the symmetric representative in [−(p−1)/2, (p−1)/2] (|x| < 2^52)
@inline function _smod(x::Float64, p::Float64, pinv::Float64)
    r = muladd(-round(x * pinv), p, x)
    r > p / 2 ? r - p : r < -p / 2 ? r + p : r
end

# x mod p in [0, p)
@inline function _umod(x::Float64, p::Float64, pinv::Float64)
    r = muladd(-floor(x * pinv), p, x)
    r < 0 ? r + p : r >= p ? r - p : r
end

"""
The 16-bit digits of N = round(|x| 2^{B−e}) read directly from the limbs into pcs[1:nin] (digit 1 may reach 2^16
after rounding). Return the sign (±1.0). Requires |x| < 2^e.
"""
@inline function _crt_pieces!(pcs::Vector{Float64}, x::MPFRArg, B::Int, e::Int, nin::Int)
    GC.@preserve x begin
        prec, sg, ex, d = _mpfr_parts(x)
        if ex < -(Int64(1) << 40)                                  # zero (or NaN, Inf)
            fill!(pcs, 0.0); return 1.0
        end
        nl = cld(prec, 64)
        r = 64nl - (ex + B - e)                                    # |x| 2^{B−e} = (mantissa integer) · 2^{−r}
        @inbounds for q in 1:nin
            pos = _CRT_PIECE * (q - 1) + r
            pcs[q] = pos >= 0 ? Float64(_getbits(d, nl, pos, _CRT_PIECE)) :
                     pos > -_CRT_PIECE ? Float64(_getbits(d, nl, 0, _CRT_PIECE + pos) << (-pos)) : 0.0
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
        Threads.@spawn _gres_rows!(F, e, get, rr, K, cp, rts[slot], Val(get(first(rows), 1) isa MultiFloat), fixed)
    end
    nothing
end

"""
Residues of MultiFloat rows: each limb y = x_l 2^{B−e} is rounded to an integer on its own (the limbs do not overlap,
so the total differs from round(x 2^{B−e}) by at most N/2), and its 16-bit digits are added with its sign into the
digit slots; the residues are then one small dgemm per row, as for MPFR (|slot| < N·2^16, sums < 2^45 are exact).
"""
function _gres_rows!(F, e, get::G, rows, K, cp::_CrtParams, rt::_ResTmp, ::Val{true}, fixed::Bool) where {G}
    nm = length(cp.p); B = cp.B; nin = cp.nin
    rb = max(1, size(rt.PC, 1) ÷ K)                       # rows per dgemm (short rows are batched)
    @inbounds for grp in Iterators.partition(rows, rb)
        n = length(grp) * K
        PC = view(rt.PC, 1:n, :); R = view(rt.R, 1:n, :); fill!(PC, 0.0)
        for (r, i) in enumerate(grp)
            o = (r - 1) * K
            if fixed
                ei = e[i]
            else
                ei = typemin(Int)
                for k in 1:K
                    x0 = get(i, k)._limbs[1]
                    iszero(x0) || isfinite(x0) && (ex = exponent(x0) + 2; ex > ei && (ei = ex))
                end
                e[i] = ei
            end
            ei == typemin(Int) && continue                 # zero row: zero digits
            for k in 1:K
                for y0 in get(i, k)._limbs
                    t = round(ldexp(y0, B - ei))
                    iszero(t) && continue
                    a = abs(t); sh = max(exponent(a) - 52, 0)
                    mt = unsafe_trunc(UInt64, ldexp(a, -sh)); sg = t < 0 ? -1.0 : 1.0
                    for q in sh >> 4:min((sh + 52) >> 4, nin - 1)
                        lo = 16q - sh
                        PC[o+k, q+1] += sg * Float64((lo >= 0 ? mt >> lo : mt << -lo) & 0xffff)
                    end
                end
            end
        end
        BLAS.gemm!('N', 'N', 1.0, PC, cp.pw, 0.0, R)
        for m in 1:nm
            pm = cp.p[m]; pi = cp.pinv[m]
            for (r, i) in enumerate(grp)
                o = (r - 1) * K
                @simd for k in 1:K
                    F[k, i, m] = _smod(R[o+k, m], pm, pi)
                end
            end
        end
    end
    nothing
end

function _gres_rows!(F, e, get::G, rows, K, cp::_CrtParams, rt::_ResTmp, ::Val{false}, fixed::Bool) where {G}
    nm = length(cp.p); B = cp.B; nin = cp.nin; pcs = rt.pcs; sg = rt.sg
    rb = max(1, size(rt.PC, 1) ÷ K)                       # rows per dgemm (short rows are batched)
    @inbounds for grp in Iterators.partition(rows, rb)
        n = length(grp) * K
        PC = view(rt.PC, 1:n, :); R = view(rt.R, 1:n, :)
        for (r, i) in enumerate(grp)
            o = (r - 1) * K
            if fixed
                ei = e[i]
            else
                ei = typemin(Int)
                for k in 1:K
                    ex = _mpfr_exp(get(i, k)); ex > ei && (ei = ex)
                end
                ei < -(Int64(1) << 40) && (ei = typemin(Int))
                e[i] = ei
            end
            if ei == typemin(Int)                          # zero row
                for k in 1:K; sg[o+k] = 1.0; for q in 1:nin; PC[o+k, q] = 0.0; end; end
                continue
            end
            for k in 1:K
                sg[o+k] = _crt_pieces!(pcs, get(i, k), B, ei, nin)
                for q in 1:nin; PC[o+k, q] = pcs[q]; end
            end
        end
        BLAS.gemm!('N', 'N', 1.0, PC, cp.pw, 0.0, R)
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
