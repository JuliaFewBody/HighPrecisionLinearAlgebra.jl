# INT8 Ozaki II (src/ozaki/int8.jl): Int8 residues for pairwise coprime moduli ≤ 256 (and, in the mixed CRT, primes
# below 2^14 split into Int8 digits) and Int8 × Int8 → Int32 products, the arithmetic of GPU INT8 tensor cores, computed
# on the CPU (backend=:int8) and compared with the dgemm path; and the code of the CUDA extension
# (ext/HighPrecisionLinearAlgebraCUDAExt.jl) run against a CPU mock of CUDA.jl (no GPU here).
# Included from runtests.jl (uses HP and fresh).

"Random m × n inputs that use all the bits of T (MultiFloat: every limb filled; BigFloat: rand at the current precision)."
int8_full(T, m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
    (X = T.(randn(m, n)); r = 53; while r < HP.nbits_of(T); X .+= T.(randn(m, n)) .* T(2.0)^-r; r += 53; end; X)

HP._WIDE_GEMM[] = false      # the dgemm path with its own rounding, which the Int8 path shares
@testset "INT8 Ozaki II: CPU reference of the GPU Int8 products" begin
    mk(T, m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
                                   T.(randn(m, n)) .+ T.(randn(m, n)) .* eps(Float64)
    # the same input bits, scales and B as backend=:blas: the same integers, so the same bits
    for (T, bits) in ((Float64x2, 106), (BigFloat, 64), (BigFloat, 140)), (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 129, 45), (40, 37, 200))
        setprecision(BigFloat, T === BigFloat ? bits : 256) do
            A = mk(T, M, K); B = mk(T, K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)    # zero row and column
            C0 = T.(randn(M, N))
            for sub in (false, true)
                ref = gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub)
                @test gemm_ozaki!(fresh(C0), A, B; backend=:int8, sub) == ref
                @test gemm_ozaki!(fresh(C0), A, B; backend=:int8, sub, wc=12) == ref             # several blocks of B
            end
            R = setprecision(() -> big.(C0) .+ big.(A) * big.(B), BigFloat, 2bits + 100)
            C = gemm_ozaki!(fresh(C0), A, B; backend=:int8)
            @test all(abs(big(C[i, j]) - R[i, j]) <= BigFloat(2)^(-bits + 1) * (abs(R[i, j]) + abs(C0[i, j]) +
                      maximum(abs, A[i, :]) * maximum(abs, B[:, j])) for i in 1:M, j in 1:N)
        end
    end
    # K split into chunks (views of the leading dimension; Int32 sums per chunk, added in Float64): the same bits
    km = HP._INT8_KMAX[]
    try
        for kmax in (4, 8, 52), (M, K, N) in ((33, 5, 17), (70, 129, 45))
            HP._INT8_KMAX[] = kmax
            A = mk(Float64x2, M, K); B = mk(Float64x2, K, N); C0 = Float64x2.(randn(M, N))
            @test gemm_ozaki!(fresh(C0), A, B; backend=:int8, wc=20) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
        end
    finally
        HP._INT8_KMAX[] = km
    end
    # the Int32 limit: K·128² < 2^31 per chunk; one chunk of 4 more terms of −128·−128 overflows the accumulator
    @test km % 4 == 0 && km * 128^2 < 2^31 <= (km + 4) * 128^2
    A8 = fill(Int8(-128), km + 4, 4, 1); G = zeros(Int32, 4, 4, 1)
    @test all(==(km * 128^2), HP._int8_gemm!(Val(:cpu), G, A8, A8, 1:km))
    cause(e) = e isa CompositeException ? cause(e.exceptions[1]) : e isa TaskFailedException ? cause(e.task.exception) : e
    @test cause(try HP._int8_gemm!(Val(:cpu), G, A8, A8, 1:km+4); nothing catch e; e end) isa InexactError
    A8 = rand(Int8, 12, 8, 3); B8 = rand(Int8, 12, 4, 3)
    @test HP._int8_gemm!(Val(:cpu), zeros(Int32, 8, 4, 3), A8, B8, 5:12) ==
          [sum(Int32(A8[k, i, m]) * B8[k, j, m] for k in 5:12) for i in 1:8, j in 1:4, m in 1:3]
    # moduli: pairwise coprime ≤ 256, the prime powers (product lcm(1, …, 256) = 2^362.8) or the greedy set
    PP = HP._INT8_PP; GR = HP._INT8_GR
    @test length(PP) == 54 && prod(BigInt, PP) == foldl(lcm, big.(1:256)) && [256, 243, 125, 49, 121, 169] ⊆ PP
    @test GR[1:5] == [256, 255, 253, 251, 247] && length(GR) == 49
    @test all(gcd(a, b) == 1 for ms in (PP, GR) for a in ms, b in ms if a < b)
    cp, nd = HP._int8_params((106, 106), 1024)
    @test nd == length(cp.p) == 36 && all(<=(256), cp.p) && cp.B == 106 + 10 + 8
    # the counts of docs/design/gpu_methods.md (`int8_moduli`) at K = 1000 and 16000
    @test [length(HP._int8_moduli(HP._int8_need(b, b, K))[1]) for b in (53, 64, 106), K in (1000, 16000)] == [20 22; 23 25; 36 37]
    # residues of 256 lie in −128 … 128 (`_smod`); 128 ≡ −128 is stored as −128, also after the sign flip of B
    F = reshape([128.0, -128.0, 127.0, -5.0], 4, 1, 1); X8 = ones(Int8, 4, 3, 1)
    @test HP._int8_pack!(X8, F, 1, 4, [256.0], 1)[:, 1, 1] == [-128, -128, 127, -5] && all(iszero, X8[:, 2:3, 1])
    @test HP._int8_pack!(X8, F, 1, 4, [256.0], 1; neg=true)[:, 1, 1] == [-128, -128, -127, 5]
    # precision ceiling: 2b + 3⌈log2 K⌉ + 19 ≤ 362
    @test [HP._int8_maxbits(K) for K in (1, 16, 1024, 16384)] == [170, 165, 156, 150]
    for K in (16, 200, 1024)
        b = HP._int8_maxbits(K)
        A = setprecision(() -> rand(BigFloat, 6, K) .- 0.5, BigFloat, b + 1); B = setprecision(() -> rand(BigFloat, K, 5) .- 0.5, BigFloat, b + 1)
        setprecision(BigFloat, b) do                                    # at the ceiling: works, the same bits
            A1 = BigFloat.(A); B1 = BigFloat.(B); C0 = zeros(BigFloat, 6, 5)
            @test HP._input_bits(A1, B1, b, K) == (b, b)
            @test gemm_ozaki!(fresh(C0), A1, B1; backend=:int8) == gemm_ozaki!(fresh(C0), A1, B1; backend=:blas)
        end
        setprecision(BigFloat, b + 1) do                                # one bit more: a clear error
            @test_throws ArgumentError gemm_ozaki!(zeros(BigFloat, 6, 5), A, B; backend=:int8)
        end
    end
    # Float64x3 with all its bits fits up to K = 256 (`_int8_maxbits` = 159) and stops at K = 257; Float64x4 stops at any K
    # (the mixed CRT below goes on), but inputs with fewer bits (`_input_bits`) fit: Float64 values in Float64x4
    A = int8_full(Float64x3, 6, 256); B = int8_full(Float64x3, 256, 5); C0 = Float64x3.(randn(6, 5))
    @test gemm_ozaki!(fresh(C0), A, B; backend=:int8) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
    @test_throws ArgumentError gemm_ozaki!(fresh(C0), int8_full(Float64x3, 6, 257), int8_full(Float64x3, 257, 5); backend=:int8)
    A = Float64x4.(randn(30, 40)); B = Float64x4.(randn(40, 20)); C0 = Float64x4.(randn(30, 20))
    @test gemm_ozaki!(fresh(C0), A, B; backend=:int8) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
    @test_throws ArgumentError gemm_ozaki!(fresh(C0), int8_full(Float64x4, 30, 40), int8_full(Float64x4, 40, 20); backend=:int8)
    # batched products go through gemm_ozaki! with the backend
    As = [mk(Float64x2, 20, 30) for _ in 1:3]; Bs = [mk(Float64x2, 30, 10) for _ in 1:3]; Cs = [Float64x2.(randn(20, 10)) for _ in 1:3]
    @test gemm_ozaki_batch!(fresh.(Cs), As, Bs; backend=:int8) == gemm_ozaki_batch!(fresh.(Cs), As, Bs; backend=:blas)
    # without CUDA.jl the GPU backend is not available
    @test !HP._int8_device_ok(Val(:cuda))
    @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:int8_cuda)
end

@testset "INT8 mixed CRT: moduli ≤ 256 and primes below 2^14 in Int8 digits" begin
    mixed!(C, A, B; sub=false, wc=256) = HP._gemm_ozaki_int8!(C, A, B, sub, wc, nothing, Val(:cpu); mixed=true)
    # moduli of fewest Int8 gemms nd + 3nw: the counts of docs/design/gpu_methods.md (`hybrid`) at K = 1000 and 16000
    cnt(b, K) = (m = HP._int8_moduli(HP._int8_need(b, b, K); mixed=true); (length(m[1]), length(m[2])))
    @test [cnt(b, K) for b in (53, 106, 159, 212, 1024), K in (1000, 16000)] ==
          [(20, 0) (22, 0); (36, 0) (37, 0); (49, 2) (48, 3); (48, 10) (50, 10); (49, 126) (49, 127)]
    let A = rand(Float64x4, 9, 11), B = rand(Float64x4, 11, 6)        # the backend name: as the keyword, the same bits as :blas
        C1 = zeros(Float64x4, 9, 6); C2 = zeros(Float64x4, 9, 6); C3 = zeros(Float64x4, 9, 6)
        gemm_ozaki!(C1, A, B; backend=:int8_mixed); mixed!(C2, A, B); gemm_ozaki!(C3, A, B; backend=:blas)
        @test C1 == C2 == C3
    end
    cp, nd = HP._int8_params((212, 212), 1024; mixed=true)
    @test nd == 48 && length(cp.p) == 58 && all(<=(256), cp.p[1:nd]) && all(p -> 256 < p < 2^14, cp.p[nd+1:end])
    @test all(gcd(Int(a), Int(b)) == 1 for a in cp.p, b in cp.p if a < b)
    # the digits of a wide residue: r = 128h + l with h ∈ [−64, 64], l ∈ [−64, 63] and h + l in Int8, for every |r| ≤ 8190
    r = collect(-8190:8190); X8 = HP._int8_pack!(zeros(Int8, length(r), 1, 3), reshape(Float64.(r), :, 1, 1), 1, length(r), [16381.0], 0)
    h = Int.(X8[:, 1, 1]); l = Int.(X8[:, 1, 2])
    @test 128h .+ l == r && all(x -> -64 <= x <= 64, h) && all(x -> -64 <= x <= 63, l) && X8[:, 1, 3] == h .+ l
    # one full chunk of K at the largest digit sum |h + l| = 127 (r = −8128): Int32 sums stay exact, Karatsuba gives Σ r_a r_b
    km = HP._INT8_KMAX[]
    X8 = HP._int8_pack!(zeros(Int8, km, 4, 3), fill(-8128.0, km, 4, 1), 4, km, [16381.0], 0)
    @test X8[1, 1, :] == [-63, -64, -127]
    G32 = HP._int8_gemm!(Val(:cpu), zeros(Int32, 4, 4, 3), X8, X8, 1:km)
    @test all(==(km * 8128^2), HP._int8_gather!(zeros(4, 4, 1), G32, 0, false))
    # residues of both kinds in chunks of K (as the driver: one gemm per chunk, then gather and add) ≡ Σ r_a r_b mod m,
    # equal for the wide primes
    ps = [256.0, 243.0, 16381.0, 16369.0]; nd = 2; K = 50; Kp = 52
    FA = cat([rand(-fld(Int(p), 2):fld(Int(p), 2), K, 7) for p in ps]...; dims=3); FB = cat([rand(-fld(Int(p), 2):fld(Int(p), 2), K, 5) for p in ps]...; dims=3)
    A8 = HP._int8_pack!(zeros(Int8, Kp, 8, 8), Float64.(FA), 7, K, ps, nd); B8 = HP._int8_pack!(zeros(Int8, Kp, 8, 8), Float64.(FB), 5, K, ps, nd)
    G = zeros(8, 8, 4); G32 = zeros(Int32, 8, 8, 8)
    for (c, kr) in enumerate((1:24, 25:48, 49:52))
        HP._int8_gather!(G, HP._int8_gemm!(Val(:cpu), G32, A8, B8, kr), nd, c > 1)
    end
    ref = [sum(FA[k, i, m] * FB[k, j, m] for k in 1:K) for i in 1:7, j in 1:5, m in 1:4]
    @test all(mod(G[i, j, m] - ref[i, j, m], ps[m]) == 0 for i in 1:7, j in 1:5, m in 1:4) && G[1:7, 1:5, 3:4] == ref[:, :, 3:4]
    @test all(iszero, G[8, :, :]) && all(iszero, G[:, 6:8, :])
    # the same bits as backend=:blas: Float64x2, x3, x4 and BigFloat 212, 512, 1024 with all their bits, zero row and
    # column, sub, several blocks of B
    for (T, bits) in ((Float64x2, 106), (Float64x3, 159), (Float64x4, 212), (BigFloat, 212), (BigFloat, 512), (BigFloat, 1024)),
        (M, K, N) in ((1, 1, 1), (23, 37, 13))
        setprecision(BigFloat, T === BigFloat ? bits : 256) do
            A = int8_full(T, M, K); B = int8_full(T, K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)
            C0 = T.(randn(M, N))
            M > 1 && @test HP._input_bits(A, B, bits, K) == (bits, bits)
            for sub in (false, true)
                ref = gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub)
                @test mixed!(fresh(C0), A, B; sub) == ref
                @test mixed!(fresh(C0), A, B; sub, wc=5) == ref
            end
        end
    end
    # K split into chunks of 4 and 8 terms (Int32 sums of the digit products per chunk, added in Float64): the same bits
    km = HP._INT8_KMAX[]
    try
        for kmax in (4, 8)
            HP._INT8_KMAX[] = kmax
            A = int8_full(Float64x4, 21, 29); B = int8_full(Float64x4, 29, 11); C0 = Float64x4.(randn(21, 11))
            @test mixed!(fresh(C0), A, B; wc=6) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
        end
    finally
        HP._INT8_KMAX[] = km
    end
    # one factor with fewer bits (`_input_bits`: Float64 values, scales raised), either side
    A = Float64x4.(randn(20, 30)); B = int8_full(Float64x4, 30, 10); C0 = Float64x4.(randn(20, 10))
    @test mixed!(fresh(C0), A, B) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
    At = permutedims(B); Bt = permutedims(A); Ct = permutedims(C0)
    @test mixed!(fresh(Ct), At, Bt; sub=true) == gemm_ozaki!(fresh(Ct), At, Bt; backend=:blas, sub=true)
    # the switch: backend=:int8 (and the batched products) with _INT8_MIXED[] = true
    As = [int8_full(Float64x4, 12, 20) for _ in 1:2]; Bs = [int8_full(Float64x4, 20, 6) for _ in 1:2]; Cs = [Float64x4.(randn(12, 6)) for _ in 1:2]
    HP._INT8_MIXED[] = true
    try
        @test gemm_ozaki_batch!(fresh.(Cs), As, Bs; backend=:int8) == gemm_ozaki_batch!(fresh.(Cs), As, Bs; backend=:blas)
    finally
        HP._INT8_MIXED[] = false
    end
    @test_throws ArgumentError gemm_ozaki!(fresh(Cs[1]), As[1], Bs[1]; backend=:int8)
    # ceilings: all the moduli (23479 bits) at 2b + 3⌈log2 K⌉ + 19 ≤ 23479; and K·8190² < 2^53 when wide primes are used
    @test [HP._int8_maxbits(K; mixed=true) for K in (1, 16, 1024, 16384)] == [11728, 11724, 11715, 11709]
    b = HP._int8_maxbits(1024; mixed=true)
    @test map(length, HP._int8_moduli(HP._int8_need(b, b, 1024); mixed=true)) == (54, 1846)
    @test HP._int8_moduli(HP._int8_need(b + 1, b + 1, 1024); mixed=true) === nothing
    @test_throws ArgumentError HP._int8_params((b + 1, b + 1), 1024; mixed=true)
    kw = fld(2^53 - 1, 8190^2)                                                 # 134283288 (> 2^27)
    @test HP._int8_params((212, 212), kw; mixed=true)[2] < length(HP._int8_params((212, 212), kw; mixed=true)[1].p)
    @test_throws ArgumentError HP._int8_params((212, 212), kw + 1; mixed=true)
    cp, nd = HP._int8_params((53, 53), kw + 1; mixed=true)                     # moduli ≤ 256 only: no limit on K
    @test nd == length(cp.p)
end

# A CPU stand-in for the parts of CUDA.jl 6 the extension uses: device arrays are host arrays, and
# cuBLAS.gemm_strided_batched! does what its documentation describes for Int8 × Int8 → Int32 (CUBLAS_COMPUTE_32I, chosen
# only for m, n, k ≡ 0 mod 4), with sums that must fit in Int32. It checks the extension's Julia code, not cuBLAS.
module Int8MockHost
module CUDA
export CuArray
const CuArray = Array
functional() = true
module cuBLAS
function gemm_strided_batched!(tA::Char, tB::Char, alpha::Int32, A::AbstractArray{Int8,3}, B::AbstractArray{Int8,3},
                               beta::Int32, C::AbstractArray{Int32,3})
    (tA, tB) == ('T', 'N') || error("mock: only the TN layout is implemented")
    k, m = size(A, 1), size(A, 2); n = size(B, 2)
    size(B, 1) == k && size(C) == (m, n, size(A, 3)) == (m, n, size(B, 3)) || throw(DimensionMismatch("mock gemm"))
    m % 4 == 0 && n % 4 == 0 && k % 4 == 0 || throw(ArgumentError("cuBLAS does not support this Int8 GEMM (m, n, k mod 4)"))
    for b in axes(C, 3), j in 1:n, i in 1:m
        s = Int64(0)
        for l in 1:k; s += Int64(A[l, i, b]) * B[l, j, b]; end
        C[i, j, b] = alpha * Int32(s) + beta * C[i, j, b]               # Int32(s) throws if the accumulator overflows
    end
    C
end
end
end
end

@testset "INT8 Ozaki II: CUDA extension code against a CPU mock of CUDA.jl" begin
    file = joinpath(pkgdir(HighPrecisionLinearAlgebra), "ext", "HighPrecisionLinearAlgebraCUDAExt.jl")
    top = Meta.parseall(read(file, String); filename=file)
    mods = [e for e in top.args if e isa Expr && e.head === :module]
    @test length(mods) == 1
    body = mods[1].args[3].args                                         # `using CUDA` → the mock (`using ..CUDA`)
    k = findfirst(e -> e == Expr(:using, Expr(:., :CUDA)), body)
    @test k !== nothing
    body[k] = Expr(:using, Expr(:., :., :., :CUDA))
    latest = Base.invokelatest                                          # the eval'd (and deleted) methods are newer
    try
        Core.eval(Int8MockHost, mods[1])
        @test latest(HP._int8_device_ok, Val(:cuda))
        km = HP._INT8_KMAX[]
        try
            for kmax in (km, 8), (T, bits) in ((Float64x2, 106), (BigFloat, 120)), (M, K, N) in ((1, 1, 1), (33, 37, 17), (70, 129, 45))
                HP._INT8_KMAX[] = kmax                                  # 8: views of the leading dimension
                setprecision(BigFloat, T === BigFloat ? bits : 256) do
                    A = T.(randn(M, K)) .+ T.(randn(M, K)) .* eps(Float64); B = T.(randn(K, N)); C0 = T.(randn(M, N))
                    for sub in (false, true)
                        @test latest(gemm_ozaki!, fresh(C0), A, B; backend=:int8_cuda, sub, wc=24) == gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub)
                    end
                end
            end
            for kmax in (km, 8)                                         # the mixed CRT: three slices per wide prime
                HP._INT8_KMAX[] = kmax
                A = int8_full(Float64x4, 33, 37); B = int8_full(Float64x4, 37, 17); C0 = Float64x4.(randn(33, 17))
                @test latest(HP._gemm_ozaki_int8!, fresh(C0), A, B, true, 12, nothing, Val(:cuda); mixed=true) ==
                      gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub=true)
            end
        finally
            HP._INT8_KMAX[] = km
        end
    finally                                                             # remove the mock's methods again
        for f in (HP._int8_device_ok, HP._int8_device_array, HP._int8_gemm!), m in collect(methods(f))
            parentmodule(m) === HP || Base.delete_method(m)
        end
    end
    @test !latest(HP._int8_device_ok, Val(:cuda))
end
HP._WIDE_GEMM[] = true
