# Residue products with AVX-512 IFMA (52-bit integer multiply-add, vpmadd52luq / vpmadd52huq).
#
# With primes just below 2^52 Ozaki scheme II needs about half as many primes as with the Float64 dgemm (primes
# below ~2^23). The product ab < 2^104 of residues a, b < p < 2^52 is accumulated as its low and high 52 bits in two
# 64-bit lanes, so up to 4096 terms can be summed (K·2^52 ≤ 2^64) before (lo, hi) is reduced modulo p again.
# Reductions use Montgomery's REDC in UInt128. For the reconstruction, t_m = Z·(P/p_m)⁻¹ mod p_m is split into 26-bit
# halves whose 16-bit digit sums are exact in Float64, followed by the same carry as crt.jl.
#
# Used only on CPUs that report avx512ifma (`has_ifma()`); the instructions are not compiled unless called.

const _NT8 = NTuple{8,VecElement{UInt64}}

@inline _mlo(c::_NT8, a::_NT8, b::_NT8) = ccall("llvm.x86.avx512.vpmadd52l.uq.512", llvmcall, _NT8, (_NT8, _NT8, _NT8), c, a, b)

@inline _mhi(c::_NT8, a::_NT8, b::_NT8) = ccall("llvm.x86.avx512.vpmadd52h.uq.512", llvmcall, _NT8, (_NT8, _NT8, _NT8), c, a, b)

@inline _vld(p::Ptr{UInt64}) = unsafe_load(Ptr{_NT8}(p))            # unaligned load

@inline _vst(p::Ptr{UInt64}, v::_NT8) = unsafe_store!(Ptr{_NT8}(p), v)

@inline _vb(x::UInt64) = ntuple(_ -> VecElement(x), Val(8))

const _V0 = ntuple(_ -> VecElement(UInt64(0)), Val(8))

const _HAS_IFMA = Ref{Union{Nothing,Bool}}(nothing)

"""
    has_ifma() -> Bool

Whether the CPU has AVX-512 IFMA (`avx512ifma` in /proc/cpuinfo on Linux). The environment variable `HPLA_IFMA=0`
makes it return false.
"""
function has_ifma()
    get(ENV, "HPLA_IFMA", "1") == "0" && return false
    if _HAS_IFMA[] === nothing
        _HAS_IFMA[] = try
            occursin(r"\bavx512ifma\b", read("/proc/cpuinfo", String))
        catch
            false
        end
    end
    _HAS_IFMA[]::Bool
end

# --- modular arithmetic (UInt64 / UInt128) ---
"Miller–Rabin test (deterministic bases for n < 2^64)."
function _isprime64(n::UInt64)
    n < 2 && return false
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        n % q == 0 && return n == q
    end
    d = n - 1; s = 0
    while iseven(d); d >>= 1; s += 1; end
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        x = UInt64(powermod(UInt128(a), d, UInt128(n)))
        (x == 1 || x == n - 1) && continue
        comp = true
        for _ in 1:s-1
            x = UInt64(UInt128(x) * x % n)
            x == n - 1 && (comp = false; break)
        end
        comp && return false
    end
    true
end

"−p⁻¹ mod 2^64 for odd p."
function _mont_ninv(p::UInt64)
    x = p                                  # p·p ≡ 1 mod 8
    for _ in 1:6; x *= 2 - p * x; end      # Newton: doubles the correct bits
    -x
end

"a·2^{−64} mod p (Montgomery reduction; p < 2^52, a up to a few p·2^64)."
@inline function _redc(a::UInt128, p::UInt64, ninv::UInt64)
    m = (a % UInt64) * ninv
    t = UInt64((a + UInt128(m) * p) >> 64)
    while t >= p; t -= p; end
    t
end

_mont(x::Integer, p::UInt64) = UInt64(mod(BigInt(x) << 64, p))     # x·2^64 mod p (constant in Montgomery form)

"""
Constants of the Ozaki scheme II with IFMA for `bits` bits and inner products of length ≤ K. The input integers have
B = bits + ⌈log2 K⌉ + 8 bits as in crt.jl, and the product of the primes is P > 4K·2^{2B}.
"""
struct _IfmaParams
    B::Int
    nin::Int                   # 16-bit digits of an input integer
    p::Vector{UInt64}
    ninv::Vector{UInt64}
    pinvf::Vector{Float64}     # 1/p (for rounding q)
    pwm::Matrix{UInt64}        # pwm[q, m] = 2^{16(q−1)}·2^64 mod p
    n52::Int                   # 52-bit limbs of an input integer
    pw52::Matrix{UInt64}       # pw52[l, m] = 2^{52(l−1)}·2^64 mod p
    pw2::Matrix{UInt64}        # pw2[s+1, m] = 2^s·2^64 mod p (s = 0..B; MultiFloat inputs)
    c1::Vector{UInt64}         # reconstruction: (2^52·u_m)·2^64 mod p (weight of hi), u_m = (P/p_m)⁻¹ mod p_m
    c2::Vector{UInt64}         # u_m·2^64 mod p (weight of lo)
    n1::Vector{UInt64}         # reduction of (lo, hi): 2^52·2^64 mod p
    n2::Vector{UInt64}         # 2^64 mod p
    C::Matrix{Float64}         # C[k, :]: digit k of P/p_m (m = 1..nm), of (P/p_m)·2^26 (nm+m), and of P (2nm+1)
    nq::Int
end

function _IfmaParams(bits::Int, K::Int)
    lk = ceil(Int, log2(max(K, 2)))
    B = bits + lk + 8
    need = 2B + lk + 3
    ps = UInt64[]; lg = 0.0; c = (UInt64(1) << 52) - 1
    while lg < need
        _isprime64(c) && (push!(ps, c); lg += log2(Float64(c)))
        c -= 2
    end
    P = prod(BigInt, ps); nm = length(ps)
    nin = cld(B, _CRT_PIECE)
    nq = cld(ndigits(P; base=2) + 27, _CRT_PIECE)
    piece(x, k) = Float64((x >> (_CRT_PIECE * (k - 1))) & (2^_CRT_PIECE - 1))
    C = zeros(nq, 2nm + 1)
    c1 = similar(ps); c2 = similar(ps)
    for (m, p) in enumerate(ps)
        Pm = P ÷ p; u = invmod(Pm % p, p)
        c1[m] = _mont(BigInt(u) << 52, p); c2[m] = _mont(u, p)
        for k in 1:nq; C[k, m] = piece(Pm, k); C[k, nm+m] = piece(Pm << 26, k); end
    end
    for k in 1:nq; C[k, 2nm+1] = piece(P, k); end
    pwm = [_mont(BigInt(2)^(_CRT_PIECE * (q - 1)), p) for q in 1:nin, p in ps]
    n52 = cld(B, 52)
    pw52 = [_mont(BigInt(2)^(52 * (l - 1)), p) for l in 1:n52, p in ps]
    pw2 = [_mont(BigInt(2)^s, p) for s in 0:B, p in ps]
    _IfmaParams(B, nin, ps, _mont_ninv.(ps), 1 ./ Float64.(ps), pwm, n52, pw52, pw2, c1, c2,
                [_mont(BigInt(1) << 52, p) for p in ps], [_mont(1, p) for p in ps], C, nq)
end

const _IFP_CACHE = Dict{Tuple{Int,Int},_IfmaParams}()

const _IFP_LOCK = ReentrantLock()

"`_IfmaParams` cached by (bits, K rounded up to a power of 2)."
_ifma_params(bits::Int, K::Int) = (K2 = nextpow(2, max(K, 2)); lock(() -> get!(() -> _IfmaParams(bits, K2), _IFP_CACHE, (bits, K2)), _IFP_LOCK))

# --- product kernel: 16 rows × 6 columns, K terms accumulated into lo/hi ---
# A[i, k] = pA[i + 16(k−1)] (16-row tiles), B[k, j] = pB[j + 6(k−1)] (packed 6 columns), G column major with leading dimension ldg.
@inline function _ifma_k16x6!(pGl::Ptr{UInt64}, pGh::Ptr{UInt64}, ldg::Int, pA::Ptr{UInt64}, pB::Ptr{UInt64}, K::Int, load::Bool)
    l11 = l12 = l13 = l14 = l15 = l16 = l21 = l22 = l23 = l24 = l25 = l26 = _V0
    h11 = h12 = h13 = h14 = h15 = h16 = h21 = h22 = h23 = h24 = h25 = h26 = _V0
    if load
        l11 = _vld(pGl); l21 = _vld(pGl + 64); h11 = _vld(pGh); h21 = _vld(pGh + 64)
        l12 = _vld(pGl + 8ldg); l22 = _vld(pGl + 8ldg + 64); h12 = _vld(pGh + 8ldg); h22 = _vld(pGh + 8ldg + 64)
        l13 = _vld(pGl + 16ldg); l23 = _vld(pGl + 16ldg + 64); h13 = _vld(pGh + 16ldg); h23 = _vld(pGh + 16ldg + 64)
        l14 = _vld(pGl + 24ldg); l24 = _vld(pGl + 24ldg + 64); h14 = _vld(pGh + 24ldg); h24 = _vld(pGh + 24ldg + 64)
        l15 = _vld(pGl + 32ldg); l25 = _vld(pGl + 32ldg + 64); h15 = _vld(pGh + 32ldg); h25 = _vld(pGh + 32ldg + 64)
        l16 = _vld(pGl + 40ldg); l26 = _vld(pGl + 40ldg + 64); h16 = _vld(pGh + 40ldg); h26 = _vld(pGh + 40ldg + 64)
    end
    for k in 0:K-1
        o = 128k; ob = 48k
        a1 = _vld(pA + o); a2 = _vld(pA + o + 64)
        b = _vb(unsafe_load(pB + ob));      l11 = _mlo(l11, a1, b); h11 = _mhi(h11, a1, b); l21 = _mlo(l21, a2, b); h21 = _mhi(h21, a2, b)
        b = _vb(unsafe_load(pB + ob + 8));  l12 = _mlo(l12, a1, b); h12 = _mhi(h12, a1, b); l22 = _mlo(l22, a2, b); h22 = _mhi(h22, a2, b)
        b = _vb(unsafe_load(pB + ob + 16)); l13 = _mlo(l13, a1, b); h13 = _mhi(h13, a1, b); l23 = _mlo(l23, a2, b); h23 = _mhi(h23, a2, b)
        b = _vb(unsafe_load(pB + ob + 24)); l14 = _mlo(l14, a1, b); h14 = _mhi(h14, a1, b); l24 = _mlo(l24, a2, b); h24 = _mhi(h24, a2, b)
        b = _vb(unsafe_load(pB + ob + 32)); l15 = _mlo(l15, a1, b); h15 = _mhi(h15, a1, b); l25 = _mlo(l25, a2, b); h25 = _mhi(h25, a2, b)
        b = _vb(unsafe_load(pB + ob + 40)); l16 = _mlo(l16, a1, b); h16 = _mhi(h16, a1, b); l26 = _mlo(l26, a2, b); h26 = _mhi(h26, a2, b)
    end
    _vst(pGl, l11); _vst(pGl + 64, l21); _vst(pGh, h11); _vst(pGh + 64, h21)
    _vst(pGl + 8ldg, l12); _vst(pGl + 8ldg + 64, l22); _vst(pGh + 8ldg, h12); _vst(pGh + 8ldg + 64, h22)
    _vst(pGl + 16ldg, l13); _vst(pGl + 16ldg + 64, l23); _vst(pGh + 16ldg, h13); _vst(pGh + 16ldg + 64, h23)
    _vst(pGl + 24ldg, l14); _vst(pGl + 24ldg + 64, l24); _vst(pGh + 24ldg, h14); _vst(pGh + 24ldg + 64, h24)
    _vst(pGl + 32ldg, l15); _vst(pGl + 32ldg + 64, l25); _vst(pGh + 32ldg, h15); _vst(pGh + 32ldg + 64, h25)
    _vst(pGl + 40ldg, l16); _vst(pGl + 40ldg + 64, l26); _vst(pGh + 40ldg, h16); _vst(pGh + 40ldg + 64, h26)
    nothing
end

"Reduce (lo, hi) to lo = (hi·2^52 + lo) mod p, hi = 0, so that accumulation can continue."
@inline function _ifma_norm!(Gl, Gh, i, j, m, cp::_IfmaParams)
    @inbounds begin
        p = cp.p[m]
        a = UInt128(Gl[i, j, m]) * cp.n2[m] + UInt128(Gh[i, j, m]) * cp.n1[m]
        Gl[i, j, m] = _redc(a, p, cp.ninv[m]); Gh[i, j, m] = 0
    end
end

# --- input residues (representatives in [0, p)) ---
"""
The 52-bit limbs of N = round(|x| 2^{B−e}) read from the mantissa into lm[1:n52] (limb 1 may reach 2^52 after
rounding). Return the sign (±1). Requires |x| < 2^e (as `_crt_pieces!`).
"""
@inline function _limbs52!(lm::Vector{UInt64}, x::MPFRArg, B::Int, e::Int, n52::Int)
    GC.@preserve x begin
        prec, sg, ex, d = _mpfr_parts(x)
        if ex < -(Int64(1) << 40)
            fill!(lm, 0); return 1
        end
        nl = cld(prec, 64)
        r = 64nl - (ex + B - e)
        @inbounds for q in 1:n52
            pos = 52 * (q - 1) + r
            lm[q] = pos >= 0 ? _getbits(d, nl, pos, 52) :
                    pos > -52 ? (_getbits(d, nl, 0, 52 + pos) << (-pos)) : UInt64(0)
        end
        r >= 1 && (@inbounds lm[1] += _getbits(d, nl, r - 1, 1))
        sg < 0 ? -1 : 1
    end
end

"Residues in [0, p) of the elements in rows lo+ii−1 (ii ∈ rows) and columns P, scaled by e[ii], into bk.LT (crt_left.jl)."
function _ifma_res_rows!(bk, A, lo, P::UnitRange{Int}, e, cp::_IfmaParams, rows, lm::Vector{UInt64})
    nm = length(cp.p); B = cp.B; n52 = cp.n52
    @inbounds for ii in rows
        i = lo + ii - 1; ei = e[ii]; L = bk.LT[(i - 1) >> 4 + 1]; r16 = (i - 1) & 15 + 1
        for pk in P
            sg = _limbs52!(lm, _el(A, i, pk), B, ei, n52)
            for m in 1:nm
                a = UInt128(0)                                   # < n52·2^105 < p·2^64
                for q in 1:n52
                    a += UInt128(lm[q]) * cp.pw52[q, m]
                end
                r = _redc(a, cp.p[m], cp.ninv[m])
                L[r16, pk, m] = (sg < 0 && r != 0) ? cp.p[m] - r : r
            end
        end
    end
    nothing
end

"""
MultiFloat rows: each limb y is rounded to an integer t = round(y·2^{B−e}) on its own (as in `_gres!`), t = m·2^s with
m < 2^53, and t mod p = REDC(m · (2^s·2^64 mod p)); the residues of the limbs are added modulo p.
"""
function _ifma_res_rows!(bk, A::AbstractMatrix{<:MultiFloat}, lo, P::UnitRange{Int}, e, cp::_IfmaParams, rows, lm::Vector{UInt64})
    nm = length(cp.p); B = cp.B
    @inbounds for ii in rows
        i = lo + ii - 1; ei = e[ii]; L = bk.LT[(i - 1) >> 4 + 1]; r16 = (i - 1) & 15 + 1
        for pk in P
            for m in 1:nm; L[r16, pk, m] = 0; end
            for y0 in A[i, pk]._limbs
                t = round(ldexp(y0, B - ei))
                (iszero(t) || !isfinite(t)) && continue
                a = abs(t); s = max(exponent(a) - 52, 0)
                mt = unsafe_trunc(UInt64, ldexp(a, -s))
                for m in 1:nm
                    p = cp.p[m]
                    r = _redc(UInt128(mt) * cp.pw2[s+1, m], p, cp.ninv[m])
                    v = L[r16, pk, m]
                    L[r16, pk, m] = t < 0 ? (v >= r ? v - r : v + (p - r)) : (v >= p - r ? v - (p - r) : v + r)
                end
            end
        end
    end
    nothing
end

function _ifma_res!(bk, A, lo, P, e, cp::_IfmaParams)
    Mr = size(A, 1) - lo + 1
    n = min(Threads.nthreads(), Mr)
    @sync for rows in Iterators.partition(1:Mr, cld(Mr, n))
        Threads.@spawn _ifma_res_rows!(bk, A, lo, P, e, cp, rows, zeros(UInt64, cp.n52))
    end
    nothing
end

# --- reconstruction ---
struct _IfmaTmp
    zb::Matrix{Float64}      # [low 26 bits of t | high 26 bits of t | −q]
    acc::Matrix{Float64}
    s::Vector{Float64}
    big::BigInt
    t::BigFloat
end

function _IfmaTmp(cp::_IfmaParams, prec::Int)
    nm = length(cp.p); nl = cld(cp.nq, 4)
    _IfmaTmp(zeros(_CRT_RB, 2nm + 1), zeros(_CRT_RB, cp.nq), zeros(_CRT_RB), Base.GMP.MPZ.realloc2(64nl), BigFloat(; precision=64cld(prec + 64, 64)))
end

"""
A[r0 + i, c] −= Z_i · 2^{e[i]+fj−2B} for i = 1..nr, where Z_i ≡ hi·2^52 + lo with (lo, hi) = (Gl, Gh)[gi0+i, gj, m].
With t_m = Z u_m mod p_m: Z = Σ t_m (P/p_m) − qP, q = round(Σ t_m/p_m).
"""
function _ifma_sub_block!(A, r0, c, nr, e, fj, cp::_IfmaParams, tmp::_IfmaTmp, Gl, Gh, gi0, gj)
    fj == typemin(Int) && return nothing
    nm = length(cp.p); nq = cp.nq; zb = tmp.zb; acc = tmp.acc; s = tmp.s
    fill!(s, 0.0)
    m26 = (UInt64(1) << 26) - 1
    @inbounds for m in 1:nm
        p = cp.p[m]; ni = cp.ninv[m]; c1 = cp.c1[m]; c2 = cp.c2[m]; pf = cp.pinvf[m]
        for i in 1:nr
            a = UInt128(Gl[gi0+i, gj, m]) * c2 + UInt128(Gh[gi0+i, gj, m]) * c1
            t = _redc(a, p, ni)
            zb[i, m] = Float64(t & m26); zb[i, nm+m] = Float64(t >> 26)
            s[i] = muladd(Float64(t), pf, s[i])
        end
    end
    @inbounds for i in 1:nr; zb[i, 2nm+1] = -round(s[i]); end
    BLAS.gemm!('N', 'T', 1.0, view(zb, 1:nr, :), cp.C, 0.0, view(acc, 1:nr, :))
    _crt_store!(A, r0, c, nr, e, fj, cp, tmp, _crt_digits!(acc, s, nr, nq)...)
    nothing
end
