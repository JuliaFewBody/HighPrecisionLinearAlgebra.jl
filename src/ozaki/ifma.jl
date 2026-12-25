# Residue products with AVX-512 IFMA (52-bit integer multiply-add, vpmadd52luq / vpmadd52huq).
#
# With primes just below 2^52 Ozaki scheme II needs about half as many primes as with the Float64 dgemm (primes
# below ~2^23). The product ab < 2^104 of residues a, b < p < 2^52 is accumulated as its low and high 52 bits in two
# 64-bit lanes, so up to 4096 terms can be summed (K·2^52 ≤ 2^64) before (lo, hi) is reduced modulo p again.
# Reductions use Montgomery's REDC in UInt128. For the reconstruction, t_m = Z·(P/p_m)⁻¹ mod p_m is split into 26-bit
# halves whose 16-bit digit sums are exact in Float64, followed by the same carry as crt.jl.
#
# Used only on CPUs that report avx512ifma (`has_ifma()`); the instructions are not compiled unless called. On other
# architectures the two instructions are emulated in plain Julia (`_mlo`, `_mhi` below), so that the IFMA code paths
# can be tested for exactness there (`HPLA_IFMA_EMULATE=1`, see `_ifma_ok`); that is slow and only for testing.

const _NT8 = NTuple{8,VecElement{UInt64}}

const _M52 = (UInt64(1) << 52) - 1

@static if Sys.ARCH === :x86_64
    @inline _mlo(c::_NT8, a::_NT8, b::_NT8) = ccall("llvm.x86.avx512.vpmadd52l.uq.512", llvmcall, _NT8, (_NT8, _NT8, _NT8), c, a, b)
    @inline _mhi(c::_NT8, a::_NT8, b::_NT8) = ccall("llvm.x86.avx512.vpmadd52h.uq.512", llvmcall, _NT8, (_NT8, _NT8, _NT8), c, a, b)
else
    # c + low (high) 52 bits of the 104-bit product of the low 52 bits of a and b, lane by lane (vpmadd52luq / vpmadd52huq)
    @inline _mlo(c::_NT8, a::_NT8, b::_NT8) =
        ntuple(i -> VecElement(c[i].value + ((UInt128(a[i].value & _M52) * (b[i].value & _M52)) % UInt64) & _M52), Val(8))
    @inline _mhi(c::_NT8, a::_NT8, b::_NT8) =
        ntuple(i -> VecElement(c[i].value + ((UInt128(a[i].value & _M52) * (b[i].value & _M52)) >> 52) % UInt64), Val(8))
end

@inline _vld(p::Ptr{UInt64}) = unsafe_load(Ptr{_NT8}(p))            # unaligned load

@inline _vst(p::Ptr{UInt64}, v::_NT8) = unsafe_store!(Ptr{_NT8}(p), v)

@inline _vb(x::UInt64) = ntuple(_ -> VecElement(x), Val(8))

const _V0 = ntuple(_ -> VecElement(UInt64(0)), Val(8))

@inline _vadd(a::_NT8, b::_NT8) = Base.llvmcall("%3 = add <8 x i64> %0, %1\nret <8 x i64> %3", _NT8, Tuple{_NT8,_NT8}, a, b)

@inline _vsub(a::_NT8, b::_NT8) = Base.llvmcall("%3 = sub <8 x i64> %0, %1\nret <8 x i64> %3", _NT8, Tuple{_NT8,_NT8}, a, b)

@inline _vand(a::_NT8, b::_NT8) = Base.llvmcall("%3 = and <8 x i64> %0, %1\nret <8 x i64> %3", _NT8, Tuple{_NT8,_NT8}, a, b)

@inline _vshr(a::_NT8, b::_NT8) = Base.llvmcall("%3 = lshr <8 x i64> %0, %1\nret <8 x i64> %3", _NT8, Tuple{_NT8,_NT8}, a, b)

@inline _vshl(a::_NT8, b::_NT8) = Base.llvmcall("%3 = shl <8 x i64> %0, %1\nret <8 x i64> %3", _NT8, Tuple{_NT8,_NT8}, a, b)

@inline _vumin(a::_NT8, b::_NT8) = ccall("llvm.umin.v8i64", llvmcall, _NT8, (_NT8, _NT8), a, b)

"(lo + hi·2^52)·2^{−52} mod p in each lane (lo, hi < 2^63; Montgomery reduction with R = 2^52, then nsub conditional subtractions)."
@inline function _vredc52(lo::_NT8, hi::_NT8, p::_NT8, ninv::_NT8, nsub::Int)
    m52 = _vb(_M52); s52 = _vb(UInt64(52))
    l0 = _vand(lo, m52)
    q = _mlo(_V0, l0, ninv)                                  # low 52 bits of l0·(−p⁻¹)
    qpl = _mlo(_V0, q, p); qph = _mhi(_V0, q, p)
    t = _vadd(_vadd(hi, _vshr(lo, s52)), _vadd(_vshr(_vadd(l0, qpl), s52), qph))
    for j in nsub-1:-1:0                                     # t < 2^nsub·p
        t = _vumin(t, _vsub(t, _vshl(p, _vb(UInt64(j)))))
    end
    t
end

"""
f(args...), hidden from the compiler: Julia may compile a call that it can resolve although it is never made, as in the image of a package,
and LLVM stops with an error at an IFMA instruction the CPU does not have. For every way into functions whose types lead to `_mlo` and `_mhi`.
"""
_ifma_call(f, args...) = Base.inferencebarrier(f)(args...)

const _HAS_IFMA = Ref{Union{Nothing,Bool}}(nothing)

"""
Whether the IFMA code paths may run: on a CPU with IFMA (`has_ifma()`), or emulated on a CPU that is not x86
(`HPLA_IFMA_EMULATE=1`; for tests of exactness only, far slower than the dgemm path).
"""
_ifma_ok() = has_ifma() || (Sys.ARCH !== :x86_64 && get(ENV, "HPLA_IFMA_EMULATE", "0") == "1")

"""
    has_ifma() -> Bool

Whether the CPU has AVX-512 IFMA: Julia's own CPU feature test on x86-64 (any operating system), else `avx512ifma` in
/proc/cpuinfo (Linux). The environment variable `HPLA_IFMA=0` makes it return false.
"""
function has_ifma()
    get(ENV, "HPLA_IFMA", "1") == "0" && return false
    if _HAS_IFMA[] === nothing
        _HAS_IFMA[] = Sys.ARCH === :x86_64 && (_cpuid_test(:JL_X86_avx512ifma) || _proc_cpuinfo_has("avx512ifma"))
    end
    _HAS_IFMA[]::Bool
end

"x86 feature `name` (a `JL_X86_*` constant of Base.BinaryPlatforms.CPUID, an internal module) on this CPU; false if unknown."
function _cpuid_test(name::Symbol)
    Sys.ARCH === :x86_64 || return false
    try
        C = Base.BinaryPlatforms.CPUID
        isdefined(C, name) && C.test_cpu_feature(getfield(C, name))
    catch
        false
    end
end
_proc_cpuinfo_has(flag) = try occursin(Regex("\\b" * flag * "\\b"), read("/proc/cpuinfo", String)) catch; false end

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
    # vectorized residues (8 primes per AVX-512 register, nm padded to nmv with copies of the last prime)
    nmv::Int
    pv::Vector{UInt64}         # p (padded)
    ninv52::Vector{UInt64}     # −p⁻¹ mod 2^52
    w52::Matrix{UInt64}        # w52[m, l] = 2^{52l} mod p = 2^{52(l−1)}·2^52 mod p (Montgomery form with R = 2^52)
    nsub::Int                  # conditional subtractions of 2^j·p (j = nsub−1..0) after the reduction
    w2::Matrix{UInt64}         # w2[m, s+1] = 2^s·2^52 mod p (s = 0..B+52; MultiFloat inputs)
end

function _IfmaParams(bits::Int, K::Int; lo::Int=bits, i::Bool=false)      # lo: as in `_CrtParams` (one factor with fewer bits); i: primes ≡ 1 mod 4
    lk = ceil(Int, log2(max(K, 2)))
    B = bits + lk + 8
    need = B + min(lo, bits) + lk + 8 + lk + 3
    ps = UInt64[]; lg = 0.0; c = (UInt64(1) << 52) - (i ? 3 : 1)
    while lg < need
        _isprime64(c) && (push!(ps, c); lg += log2(Float64(c)))
        c -= i ? 4 : 2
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
    nmv = 8cld(nm, 8); pv = [ps; fill(ps[end], nmv - nm)]
    w52 = [UInt64(mod(BigInt(2)^(52l), p)) for p in pv, l in 1:n52]
    _IfmaParams(B, nin, ps, _mont_ninv.(ps), 1 ./ Float64.(ps), pwm, n52, pw52, pw2, c1, c2,
                [_mont(BigInt(1) << 52, p) for p in ps], [_mont(1, p) for p in ps], C, nq,
                nmv, pv, _mont_ninv.(pv) .& _M52, w52, ceil(Int, log2(n52 + 2)),
                [UInt64(mod(BigInt(2)^(s + 52), p)) for p in pv, s in 0:B+52])
end

const _IFP_CACHE = Dict{Tuple{Int,Int,Int},_IfmaParams}()

const _IFP_LOCK = ReentrantLock()

"`_IfmaParams` cached by (bits, K rounded up to a power of 2, lo)."
_ifma_params(bits::Int, K::Int; lo::Int=bits) =
    (K2 = nextpow(2, max(K, 2)); lo = min(lo, bits);
     lock(() -> get!(() -> _IfmaParams(bits, K2; lo), _IFP_CACHE, (bits, K2, lo)), _IFP_LOCK))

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
    nm = length(cp.p); B = cp.B; n52 = cp.n52; nmv = cp.nmv; nsub = cp.nsub
    pv = cp.pv; nv = cp.ninv52; w52 = cp.w52
    GC.@preserve pv nv w52 @inbounds for ii in rows
        i = lo + ii - 1; ei = e[ii]; L = bk.LT[(i - 1) >> 4 + 1]; r16 = (i - 1) & 15 + 1
        ldl = 16 * size(L, 2)                                   # stride of m in L
        for pk in P
            sg = _limbs52!(lm, _el(A, i, pk), B, ei, n52)
            for q in 1:n52-1                                    # limb 1 may be 2^52 after rounding: carry
                lm[q] > _M52 || break
                lm[q] -= UInt64(1) << 52; lm[q+1] += 1
            end
            for g in 0:8:nmv-1
                l = _V0; h = _V0
                for q in 1:n52
                    b = _vb(lm[q]); w = _vld(pointer(w52, g + 1 + nmv * (q - 1)))
                    l = _mlo(l, b, w); h = _mhi(h, b, w)
                end
                p = _vld(pointer(pv, g + 1))
                t = _vredc52(l, h, p, _vld(pointer(nv, g + 1)), nsub)
                if sg < 0                                       # p − t, and 0 for t = 0
                    u = _vsub(p, t); t = _vumin(u, _vsub(u, p))
                end
                for j in 1:min(8, nm - g)
                    L[r16 + 16 * (pk - 1) + ldl * (g + j - 1)] = t[j].value
                end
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
    nm = length(cp.p); B = cp.B; nmv = cp.nmv; pv = cp.pv; nv = cp.ninv52; w2 = cp.w2
    GC.@preserve pv nv w2 @inbounds for ii in rows
        i = lo + ii - 1; ei = e[ii]; L = bk.LT[(i - 1) >> 4 + 1]; r16 = (i - 1) & 15 + 1
        ldl = 16 * size(L, 2)
        for pk in P
            x = A[i, pk]._limbs; nl = 0
            for y0 in x                                          # t = ±mt·2^sh per limb (mt < 2^53)
                t = round(ldexp(y0, B - ei))
                (iszero(t) || !isfinite(t)) && continue
                a = abs(t); sh = max(exponent(a) - 52, 0); nl += 1
                lm[3nl-2] = unsafe_trunc(UInt64, ldexp(a, -sh)); lm[3nl-1] = sh; lm[3nl] = t > 0
            end
            for g in 0:8:nmv-1
                p = _vld(pointer(pv, g + 1)); nvg = _vld(pointer(nv, g + 1)); acc = _V0
                for k in 1:nl
                    mt = lm[3k-2]; sh = Int(lm[3k-1])
                    b0 = _vb(mt & _M52); w = _vld(pointer(w2, g + 1 + nmv * sh))
                    l = _mlo(_V0, b0, w); h = _mhi(_V0, b0, w)
                    if mt > _M52                                 # bit 52: weight 2^{sh+52}
                        b1 = _vb(mt >> 52); w = _vld(pointer(w2, g + 1 + nmv * (sh + 52)))
                        l = _mlo(l, b1, w); h = _mhi(h, b1, w)
                    end
                    r = _vredc52(l, h, p, nvg, 2)                # (mt·2^sh) mod p
                    if lm[3k] == 1
                        u = _vadd(acc, r); acc = _vumin(u, _vsub(u, p))
                    else
                        u = _vsub(acc, r); acc = _vumin(u, _vadd(u, p))
                    end
                end
                for j in 1:min(8, nm - g)
                    L[r16 + 16 * (pk - 1) + ldl * (g + j - 1)] = acc[j].value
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
        Threads.@spawn _ifma_res_rows!(bk, A, lo, P, e, cp, rows, zeros(UInt64, max(cp.n52, 3 * 16)))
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

# Settings of the IFMA residue products (shared by `gemm_ozaki!` and the left-looking Cholesky)

const _IFMA_KMAX = Ref(4096)     # terms accumulated in lo/hi before a reduction (K·2^52 ≤ 2^64); smaller for testing

const _IFMA_KC = Ref(512)        # inner (K) block of the products (A tile in L1, B in L2); 0: no blocking

const _IFMA_TASKS = Ref(4)       # product tasks per thread (row chunks × primes)

"Number of terms accumulated since the last reduction after `_ifma_prod!(…, load = false)` with K terms."
_ifma_kc(K, km) = min(_IFMA_KC[] > 0 ? _IFMA_KC[] : K, km - 1)
