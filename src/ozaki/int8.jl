# Ozaki scheme II with Int8 residues: the arithmetic of the INT8 tensor cores of GPUs (and of other Int8 dot-product
# units), with the products computed on the CPU as a reference that the tests compare with the dgemm path.
#
# - Moduli: pairwise coprime integers ≤ 256, one Int8 gemm each: a prefix of the prime powers `_INT8_PP` (256, 251, 243,
#   241, …, 17; lcm(1, …, 256) = 2^362.8) or of the greedy set `_INT8_GR` (256, 255, 253, 251, 247, …), whichever is
#   shorter. With `mixed` (`_INT8_MIXED`, the mixed CRT of docs/design/gpu_methods.md) also primes p < 2^14
#   (`_INT8_WIDE`), three Int8 gemms each: their residues r = 128h + l are split into Int8 digits and Σ r_a r_b comes from
#   Σ h_a h_b, Σ l_a l_b and Σ (h_a + l_a)(h_b + l_b) (Karatsuba). The moduli are those of fewest gemms (`_int8_moduli`).
# - Residues: the symmetric residues of residues.jl (`_gres!`) for those moduli (|r| ≤ 127 below 256, −128 … 127 for 256,
#   |r| ≤ 8190 for the wide primes), stored as Int8 arrays (one slice per modulus ≤ 256, three per wide prime) padded with
#   zeros to multiples of 4 in K, M and the columns (cuBLAS Int8 gemms need m, n, k ≡ 0 mod 4).
# - Products: G[i, j, s] = Σ_k a_ki b_kj for every slice s as an Int8 × Int8 → Int32 gemm returns it. Every Int8 value has
#   |x| ≤ 128, so |Σ| ≤ K·128² and K is split into chunks of at most `_INT8_KMAX` (= 131068) terms whose sums fit in
#   Int32; the chunks (and the three digit products of a wide prime) are added in Float64 (exact).
#   `_int8_gemm!(dev, …)` is the only device-specific step: `Val(:cpu)` here (exact Float64 dgemms, converted to Int32
#   with a range check), `Val(:cuda)` in the package extension ext/HighPrecisionLinearAlgebraCUDAExt.jl (cuBLAS).
# - Reconstruction: that of reconstruct.jl (`_crt_sub_block!`; nothing there needs prime moduli). The input bits, scales
#   and B are those of the dgemm path (`_input_bits`, as `_crt_offsets`), so the integers Z and hence the results are the
#   same bits as `backend=:blas`, whichever moduli recover Z.
#
# Precision ceiling: the moduli must cover hi + lo + 3⌈log2 K⌉ + 19 bits (B + B_lo + lk + 3 of `_CrtParams`). The moduli
# ≤ 256 cover 362.8 bits, so inputs that use all their bits are limited to `_int8_maxbits(K)`: 165 bits at K = 16, 156 at
# K = 1024, 150 at K = 16384 (docs/design/gpu_port.md). The mixed CRT covers 23479 bits (about 11700-bit inputs), and its
# Float64 sums of wide products need K·8190² < 2^53. Above either limit `_int8_params` throws.

"Whether n is prime (trial division; the moduli here are below 2^14)."
_int8_isprime(n::Int) = n >= 2 && all(n % d != 0 for d in 2:isqrt(n))

"""
The 54 prime powers ≤ 256, largest first (256, 251, 243, 241, …, 169, …, 125, 121, …, 49, …, 19, 17): the largest power
≤ 256 of each prime below 2^8. Pairwise coprime with product lcm(1, …, 256) = 2^362.83, the most that any pairwise
coprime moduli ≤ 256 reach (docs/design/gpu_methods.md).
"""
const _INT8_PP = sort([maximum(p^k for k in 1:8 if p^k <= 256) for p in 2:256 if _int8_isprime(p)]; rev=true)

"""
The greedy pairwise coprime moduli ≤ 256, largest first: 256, 255, 253, 251, 247, 241, … (49 moduli, 341.9 bits). They
stop below `_INT8_PP` (255 = 3·5·17 uses up three primes) but start with larger moduli, so a short prefix can cover the
same bits with one modulus fewer.
"""
const _INT8_GR = let g = Int[]
    for c in 256:-1:2
        all(m -> gcd(c, m) == 1, g) && push!(g, c)
    end
    g
end

"Primes below 2^14 and above 256, largest first (16381, 16369, …; 1846 primes, 23116 bits): the wide moduli of the mixed CRT."
const _INT8_WIDE = filter(_int8_isprime, 2^14-1:-1:257)

"Sum of log2 m over `_INT8_PP` (362.83): the most that Int8 moduli ≤ 256 can cover."
const _INT8_LOG2P = sum(log2, _INT8_PP)

"Sum of log2 m over `_INT8_PP` and `_INT8_WIDE` (23479.08): the most that the mixed CRT can cover."
const _INT8_LOG2P_MIXED = _INT8_LOG2P + sum(log2, _INT8_WIDE)

"""
Most terms of K per Int8 product: K·128² < 2^31, so that every sum of products of Int8 values (|a|, |b| ≤ 128) fits the
Int32 accumulator; a multiple of 4 (cuBLAS Int8 gemms need k ≡ 0 mod 4). Tests set it small to exercise the split of K.
"""
const _INT8_KMAX = Ref(4fld((2^31 - 1) ÷ 128^2, 4))

"""
Whether `backend=:int8` and `:int8_cuda` use the mixed CRT (moduli ≤ 256 and primes below 2^14 in Int8 digits, ceiling
`_int8_maxbits(K; mixed=true)`) instead of the moduli ≤ 256 alone (`_int8_maxbits(K)`). The keyword `mixed` of
`_gemm_ozaki_int8!` overrides it for one call. Off by default.
"""
const _INT8_MIXED = Ref(false)

"Bits the moduli must cover for input bits hi and lo and inner length K (B + B_lo + lk + 3 of `_CrtParams`)."
function _int8_need(hi::Int, lo::Int, K::Int)
    lk = ceil(Int, log2(nextpow(2, max(K, 2))))            # as `_crt_params`: K rounded up to a power of 2
    (hi + lk + 8) + (min(lo, hi) + lk + 8) + lk + 3
end

"""
    _int8_maxbits(K; mixed=false) -> Int

The most bits that `backend=:int8` (and `:int8_cuda`) supports at inner length K when both factors use all their bits:
the largest b with 2b + 3⌈log2 K⌉ + 19 ≤ 362 (the moduli ≤ 256), or ≤ 23479 with `mixed` (also the primes below 2^14;
then also K·8190² < 2^53 once wide primes are used, `_int8_params`). Inputs with fewer bits (`_input_bits`) go further.
"""
_int8_maxbits(K::Int; mixed::Bool=false) =
    fld(floor(Int, mixed ? _INT8_LOG2P_MIXED : _INT8_LOG2P) - _int8_need(0, 0, K), 2)

"""
    _int8_moduli(need; mixed=false) -> (direct, wide) or nothing

Moduli whose product reaches 2^need (`nothing` if all of them do not): `direct` ≤ 256 (one Int8 gemm each), `wide`
primes below 2^14 (three Int8 gemms each), pairwise coprime (the wide primes exceed 256).
- `mixed = false`: the shorter prefix of `_INT8_GR` and `_INT8_PP` (the greedy set on a tie), no wide primes; the counts
  of `int8_moduli` in benchmark/theory/theory_table.jl.
- `mixed = true`: a prefix of `_INT8_PP` or `_INT8_GR` and the first nw primes of `_INT8_WIDE` with the fewest gemms
  nd + 3nw, the first such found (`_INT8_PP` first, fewer direct moduli first); the counts of `hybrid` in
  benchmark/theory/gpu_methods.jl.
"""
function _int8_moduli(need::Int; mixed::Bool=false)
    best = nothing
    if !mixed
        for ms in (_INT8_GR, _INT8_PP)
            lg = 0.0
            for (i, m) in enumerate(ms)
                lg += log2(m)
                if lg >= need
                    (best === nothing || i < length(best[1])) && (best = (ms[1:i], Int[]))
                    break
                end
            end
        end
        return best
    end
    gb = typemax(Int)
    for ms in (_INT8_PP, _INT8_GR)
        lg = 0.0
        for nd in 0:length(ms)
            nd > 0 && (lg += log2(ms[nd]))
            nw = 0; c = lg
            while c < need && nw < length(_INT8_WIDE); nw += 1; c += log2(_INT8_WIDE[nw]); end
            c >= need && nd + 3nw < gb && (gb = nd + 3nw; best = (ms[1:nd], _INT8_WIDE[1:nw]))
            lg >= need && break
        end
    end
    best
end

const _INT8_CRTP_CACHE = Dict{Tuple{Int,Int,Int,Bool},Tuple{_CrtParams,Int}}()

"""
(params, nd, raise of A's scales, raise of B's scales) as `_crt_offsets` for the moduli of `_int8_moduli` and the input
bits ib = (bits of A, bits of B) at inner length K: `cp.p` holds the nd moduli ≤ 256 first, then the wide primes; B and
the raises are those of `_crt_offsets`, so the integers are those of the dgemm path. Cached as `_crt_params`. An
ArgumentError that names the ceiling if the moduli do not cover the bits (`_crt_primes` would not stop), or if K is so
long that the Float64 sums of wide products (|·| ≤ K·8190²) could pass 2^53.
"""
function _int8_params(ib::Tuple{Int,Int}, K::Int; mixed::Bool=false)
    hi = max(ib...); lo = min(ib...); need = _int8_need(hi, lo, K)
    mixed || need <= _INT8_LOG2P || throw(ArgumentError(
        "INT8 Ozaki II: the coprime moduli ≤ 256 cover 362 bits, but $hi- and $lo-bit inputs at inner length K = $K need " *
        "$need (at most $(_int8_maxbits(K)) bits when both factors use all their bits); use the mixed CRT " *
        "(HighPrecisionLinearAlgebra._INT8_MIXED[] = true) or backend=:blas, :sme or :ifma"))
    !mixed || need <= _INT8_LOG2P_MIXED || throw(ArgumentError(
        "INT8 mixed CRT: the moduli ≤ 256 and the primes below 2^14 cover 23479 bits, but $hi- and $lo-bit inputs at inner " *
        "length K = $K need $need (at most $(_int8_maxbits(K; mixed=true)) bits when both factors use all their bits)"))
    K2 = nextpow(2, max(K, 2))
    cp, nd = lock(_CRTP_LOCK) do
        get!(_INT8_CRTP_CACHE, (hi, lo, K2, mixed)) do
            d, w = _int8_moduli(need; mixed)
            (_CrtParams(hi, K2; lo, moduli=vcat(d, w)), length(d))
        end
    end
    nd == length(cp.p) || K * Float64((_INT8_WIDE[1] - 1) ÷ 2)^2 < 2.0^53 || throw(ArgumentError(
        "INT8 mixed CRT: inner length K = $K too long for exact Float64 sums of the products of residues below 2^13"))
    (cp, nd, hi - ib[1], hi - ib[2])
end

"Whether the Int8 products can run on device `dev`: `Val(:cpu)` always, `Val(:cuda)` with the CUDA extension and a GPU."
_int8_device_ok(::Val) = false

_int8_device_ok(::Val{:cpu}) = true

"The device's copy of a host Int8 array of residues (on the CPU the array itself)."
_int8_device_array(::Val{:cpu}, X::Array{Int8,3}) = X

"""
    _int8_gemm!(dev, G, dA, dB, kr) -> G

G[i, j, m] = Σ_{k ∈ kr} A8[k, i, m]·B8[k, j, m] for every slice m (one per modulus ≤ 256, three per wide prime of the
mixed CRT), the Int32 sums of an Int8 × Int8 → Int32 gemm (G on the host, Mp × Np × ns; dA and dB the device copies of
A8, Kp × Mp × ns, and B8, Kp × Np × ns). The caller keeps length(kr)·128² < 2^31. On the CPU: one Float64 dgemm per
(slice, block of rows), exact since the sums stay below 2^31 < 2^53, converted to Int32 with a range check (an
InexactError if a sum would leave the Int32 accumulator).
"""
function _int8_gemm!(::Val{:cpu}, G::Array{Int32,3}, dA::Array{Int8,3}, dB::Array{Int8,3}, kr::UnitRange{Int})
    Mp = size(dA, 2); Np = size(dB, 2); nm = size(dA, 3)
    rbs = collect(Iterators.partition(1:Mp, cld(Mp, _gemm_split(nm, Threads.nthreads(), Mp))))
    @sync for m in 1:nm, rb in rbs
        Threads.@spawn begin
            g = BLAS.gemm('T', 'N', Float64.(view(dA, kr, rb, m)), Float64.(view(dB, kr, :, m)))
            @inbounds for j in 1:Np, (r, i) in enumerate(rb)
                G[i, j, m] = Int32(g[r, j])
            end
        end
    end
    G
end

"""
X8[1:K, j, :] = the Int8 residues of ±F[1:K, j, m] for j ≤ n, zero in the columns j > n (Int8(x) checks that x fits).
ps are the moduli, the first nd of them ≤ 256:
- m ≤ nd: slice m holds r; r = 128, which `_gres!` gives only for the even modulus 256, is stored as −128 (≡ 128).
- m > nd (a prime p < 2^14, |r| ≤ 8190): slices t, t + 1, t + 2 (t = nd + 3(m − nd) − 2) hold the digits h and l of
  r = 128h + l (l ∈ [−64, 63], h ∈ [−64, 64]) and h + l ∈ [−127, 126], the factors of the products of `_int8_gather!`.
"""
function _int8_pack!(X8::Array{Int8,3}, F::AbstractArray{Float64,3}, n::Int, K::Int, ps::Vector{Float64}, nd::Int;
                     neg::Bool=false)
    s = neg ? -1.0 : 1.0
    Threads.@threads for m in 1:length(ps)
        t = m <= nd ? m : nd + 3(m - nd) - 2; pm = ps[m]
        @inbounds for j in 1:size(X8, 2)
            if j > n
                for q in t:(m <= nd ? t : t + 2), k in 1:K; X8[k, j, q] = 0; end
            elseif m <= nd
                for k in 1:K
                    v = s * F[k, j, m]
                    X8[k, j, t] = Int8(v > 127 ? v - pm : v)
                end
            else
                for k in 1:K
                    r = Int(s * F[k, j, m]); l = ((r + 64) & 127) - 64; h = (r - l) >> 7
                    X8[k, j, t] = Int8(h); X8[k, j, t+1] = Int8(l); X8[k, j, t+2] = Int8(h + l)
                end
            end
        end
    end
    X8
end

"""
G[:, :, m] = (or += with `add`) the products of modulus m from the Int32 sums G32 of one chunk of K: slice m for the nd
moduli ≤ 256; for a wide prime Σ r_a r_b = 2^14·HH + 2^7·(SS − HH − LL) + LL from its slices t, t + 1, t + 2
(`_int8_pack!`): HH = Σ h_a h_b, LL = Σ l_a l_b, SS = Σ (h_a + l_a)(h_b + l_b), so SS − HH − LL = Σ (h_a l_b + l_a h_b)
(Karatsuba). In Float64, exact: |·| ≤ K·8190² < 2^53 over all chunks (`_int8_params`).
"""
function _int8_gather!(G::Array{Float64,3}, G32::Array{Int32,3}, nd::Int, add::Bool)
    Threads.@threads for m in 1:size(G, 3)
        g = view(G, :, :, m)
        if m <= nd
            x = view(G32, :, :, m)
            add ? (g .+= x) : (g .= x)
        else
            t = nd + 3(m - nd) - 2
            hh = view(G32, :, :, t); ll = view(G32, :, :, t + 1); ss = view(G32, :, :, t + 2)
            if add
                @. g += 16384.0 * hh + 128.0 * (Float64(ss) - hh - ll) + ll
            else
                @. g = 16384.0 * hh + 128.0 * (Float64(ss) - hh - ll) + ll
            end
        end
    end
    G
end

"""
Run f(tmp, i1, i2, j) on the blocks of rows i1:i2 (at most `_CRT_RB` rows) of column j ∈ 1:nc of an M1 × nc block, in
parallel, each task with its own scratch tmps[slot] (as `_recon_blocks!` of products/gemm.jl, which is included later).
"""
function _int8_blocks!(f::F, tmps, M1::Int, nc::Int) where {F}
    nrj = cld(M1, _CRT_RB); njobs = nc * nrj
    next = Threads.Atomic{Int}(1)
    @sync for slot in 1:min(length(tmps), njobs)
        Threads.@spawn begin
            tmp = tmps[slot]
            while (q = Threads.atomic_add!(next, 1)) <= njobs
                j = (q - 1) ÷ nrj + 1; i1 = ((q - 1) % nrj) * _CRT_RB + 1
                f(tmp, i1, min(i1 + _CRT_RB - 1, M1), j)
            end
        end
    end
    nothing
end

"""
`gemm_ozaki!` with Int8 residue products (`backend=:int8`: `dev = Val(:cpu)`; `:int8_cuda`: `Val(:cuda)`, CUDA
extension), with the moduli ≤ 256 or, with `mixed`, the mixed CRT (`_int8_moduli`). A's residues are made once and
copied to the device; B's wc columns at a time. The products of each block of columns (one Int8 gemm per modulus ≤ 256,
three per wide prime, all in one `_int8_gemm!`) run in chunks of at most `_INT8_KMAX[]` terms of K (Int32 sums), added
up per modulus in Float64 G (`_int8_gather!`; exact integers), which the reconstruction of the dgemm path reads.
`times[:products]` includes the copies to and from the device.
"""
function _gemm_ozaki_int8!(C::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T}, sub::Bool, wc::Int, times,
                           dev::Val; mixed::Bool=_INT8_MIXED[]) where {T}
    _int8_device_ok(dev) || throw(ArgumentError("Int8 residue products on $(typeof(dev).parameters[1]) are not " *
        "available (backend=:int8_cuda needs `using CUDA`, which loads HighPrecisionLinearAlgebraCUDAExt, and a GPU)"))
    M1, K = size(A); N = size(B, 2)
    bits = _nbits(C); cp, nd, offA, offB = _int8_params(_input_bits(A, B, bits, K), K; mixed)
    nm = length(cp.p); ns = 3nm - 2nd                                  # Int8 gemms: nd + 3(nm − nd)
    nt = Threads.nthreads(); wc = min(wc, N)
    rts = [_ResTmp(cp, K) for _ in 1:nt]; tmps = [_CrtTmp(cp, bits) for _ in 1:nt]
    Kp = 4cld(K, 4); Mp = 4cld(M1, 4); Np = 4cld(wc, 4)                  # padded with zero residues
    kmax = _INT8_KMAX[]; kchunks = [k0+1:min(k0 + kmax, Kp) for k0 in 0:kmax:Kp-1]
    F = _calloc_array(Float64, K, max(M1, wc), nm)                      # residues from `_gres!` (A, then blocks of B)
    A8 = zeros(Int8, Kp, Mp, ns); B8 = zeros(Int8, Kp, Np, ns)
    G32 = zeros(Int32, Mp, Np, ns); G = zeros(Float64, Mp, Np, nm)
    eA = zeros(Int, M1); eB = zeros(Int, wc)
    try
        _with_blas_threads(1) do
            _timed(times, :residues) do                    # offA, offB > 0: scales raised for inputs with fewer bits
                getA = (i, k) -> _el(A, i, k)
                offA > 0 && _row_scales!(eA, getA, 1:M1, K, offA)
                _gres!(F, eA, getA, 1:M1, K, cp, rts; fixed=offA > 0)
                _int8_pack!(A8, F, M1, K, cp.p, nd)
            end
            dA = _timed(() -> _int8_device_array(dev, A8), times, :products)
            for j0 in 1:wc:N
                j1 = min(j0 + wc - 1, N); nc = j1 - j0 + 1
                _timed(times, :residues) do                # reconstruction subtracts, so flip B's residues to add
                    getB = (j, k) -> _el(B, k, j0 + j - 1)
                    offB > 0 && _row_scales!(eB, getB, 1:nc, K, offB)
                    _gres!(F, eB, getB, 1:nc, K, cp, rts; fixed=offB > 0)
                    _int8_pack!(B8, F, nc, K, cp.p, nd; neg=!sub)
                end
                _timed(times, :products) do
                    dB = _int8_device_array(dev, B8)
                    for (c, kr) in enumerate(kchunks)
                        _int8_gemm!(dev, G32, dA, dB, kr)
                        _int8_gather!(G, G32, nd, c > 1)
                    end
                end
                _timed(times, :reconstruction) do
                    _int8_blocks!(tmps, M1, nc) do tmp, i1, i2, j
                        _crt_sub_block!(C, i1 - 1, j0 + j - 1, i2 - i1 + 1, view(eA, i1:i2), eB[j], cp, tmp, view(G, i1:i2, j, :))
                    end
                end
            end
        end
    finally
        _free_array!(F)
    end
    C
end
