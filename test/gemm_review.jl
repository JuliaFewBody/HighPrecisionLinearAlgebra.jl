# Findings of the 2026-12-12 review of the product entry points.
@testset "product entry points: review 2026-12-12" begin
    setprecision(BigFloat, 256) do
        for T in (Float64x2, Float64x4, BigFloat)
            Random.seed!(5); A = T.(rand(40, 30)); B = T.(rand(30, 20))
            # 1: NaN and ±Inf propagate as in the generic product (they were treated as 0)
            for (v, i, k) in ((T(NaN), 3, 7), (T(Inf), 5, 2), (T(-Inf), 9, 30))
                A2 = copy(A); A2[i, k] = v
                for f in (C -> gemm_ozaki!(C, A2, B), C -> gemm_ozaki1!(C, A2, B), C -> gemm_mt!(C, A2, B))
                    C = zeros(T, 40, 20); f(C)
                    @test all(isnan, C[i, :]) == isnan(v) || isinf(v)
                    @test all(!isfinite, C[i, :]) && all(isfinite, C[setdiff(1:40, i), :])
                end
                # the same non-finite pattern as the generic product (for MultiFloat, Inf times a number is NaN there)
                C = zeros(T, 40, 20); gemm_ozaki!(C, A2, B)
                old = set_matmul!(:generic)
                ref = try A2 * B finally set_matmul!(old) end
                @test isnan.(C) == isnan.(ref) && isinf.(C) == isinf.(ref)
                # through mul! with the Ozaki scheme chosen
                old = set_matmul!(:ozaki)
                try
                    @test all(!isfinite, (A2 * B)[i, :])
                finally
                    set_matmul!(old)
                end
            end
            B2 = copy(B); B2[4, 6] = T(NaN)
            C = zeros(T, 40, 20); gemm_ozaki!(C, A, B2); @test all(isnan, C[:, 6]) && all(isfinite, C[:, 1:5])
            # batch with a NaN: per product
            Cs = [zeros(T, 40, 20), zeros(T, 40, 20)]; A2 = copy(A); A2[1, 1] = T(NaN)
            gemm_ozaki_batch!(Cs, [A, A2], [B, B])
            @test all(isfinite, Cs[1]) && all(isnan, Cs[2][1, :]) && all(isfinite, Cs[2][2:end, :])
            # 4: the same C twice with a shared B: both products are added
            A1 = T.(rand(40, 30)); C0 = T.(rand(40, 20)); C = copy(C0)
            gemm_ozaki_batch!([C, C], [A, A1], B)
            @test norm(C - (C0 + A * B + A1 * B)) <= 1e3 * eps(T) * norm(C)
            # 6: the output must not be an input
            S = T.(rand(30, 30))
            @test_throws ArgumentError gemm_ozaki!(S, S, T.(rand(30, 30)))
            @test_throws ArgumentError gemm_mt!(S, T.(rand(30, 30)), S)
            @test_throws ArgumentError gemm_ozaki1!(S, S, S)
        end
        for x in (BigFloat(NaN), BigFloat(Inf), BigFloat(-Inf), BigFloat(0), BigFloat(-0.0), BigFloat(1), BigFloat(2)^-10^7, BigFloat(2)^10^7)
            @test HighPrecisionLinearAlgebra._isfin(x) == isfinite(x)
        end
        # 8: exponents beyond the limit, ±2^24 (were 0, or an exponent outside MPFR's range)
        @test !HighPrecisionLinearAlgebra._isfin(BigFloat(2)^(2^25)) && !HighPrecisionLinearAlgebra._isfin(BigFloat(2)^(-2^25))
        @test !HighPrecisionLinearAlgebra._isfin(BigFloat(2)^(2^41)) && !HighPrecisionLinearAlgebra._isfin(BigFloat(2)^(-2^41))
        for f in (gemm_ozaki!, gemm_ozaki1!)
            C = zeros(BigFloat, 1, 1); f(C, fill(BigFloat(2)^(-2^41), 1, 1), fill(BigFloat(2)^(2^41), 1, 1)); @test C[1, 1] == 1
            C = zeros(BigFloat, 1, 1); f(C, fill(BigFloat(2)^(2^61), 1, 1), fill(BigFloat(2)^(2^61), 1, 1)); @test C[1, 1] == Inf
        end
        # 14: the prime count of matmul_time without the tables; 16: the cache is bounded; 18: wc > 0
        HPr = HighPrecisionLinearAlgebra
        for (b, K, pb) in ((2000, 32, 16), (1024, 1000, 0), (212, 77, 16))
            @test HPr._crt_nprimes(b, K; pbits=pb) == length(HPr._CrtParams(b, nextpow(2, K); pbits=pb).p)
        end
        matmul_time(BigFloat, 100, 100, 100, :ozaki; bits=3001)
        @test (@allocated matmul_time(BigFloat, 100, 100, 100, :ozaki; bits=3999)) < 2_000_000
        for l in 1:40; HPr._crt_params(256, 64; lo=l); end
        @test length(HPr._CRTP_CACHE) <= HPr._CRTP_MAX
        A8 = BigFloat.(rand(8, 8)); C8 = zeros(BigFloat, 8, 8)
        for f in (gemm_ozaki!, gemm_ozaki1!), be in (:auto, :blas)
            @test_throws ArgumentError f(C8, A8, copy(A8); wc=0, backend=be)
        end
        # 5b: SymPacked output is refused (the off-diagonal elements were added twice)
        S = SymPacked(4); for j in 1:4, i in j:4; S[i, j] = BigFloat(0); end; X = BigFloat.(rand(4, 3))
        @test_throws ArgumentError gemm_ozaki!(S, X, permutedims(X))
        @test_throws ArgumentError gemm_ozaki1!(S, X, permutedims(X))
        # 7: the QoS is restored when another task is inside `@threads` at the end, and overlapping calls nest
        HP = HighPrecisionLinearAlgebra
        r = HP._with_low_qos() do
            t = Threads.@spawn Threads.@threads :static for i in 1:Threads.nthreads(); sleep(0.2); end
            sleep(0.05); r2 = HP._with_low_qos(() -> 7); wait(t); r2 + 35
        end
        @test r == 42 && HP._QOS_USERS[] == 0 && isempty(HP._QOS_OLD)
        r = HP._with_low_qos() do
            Threads.@spawn Threads.@threads :static for i in 1:Threads.nthreads(); sleep(0.2); end
            sleep(0.05); 42
        end
        @test r == 42 && HP._QOS_USERS[] == 0 && isempty(HP._QOS_OLD)
        # 5: gemm_mt! into packed storage is refused (it wrote nothing)
        P = SymPacked(4); for j in 1:4, i in j:4; P[i, j] = BigFloat(0); end
        @test_throws ArgumentError gemm_mt!(P, BigFloat.(rand(4, 3)), BigFloat.(rand(3, 4)))
        # 3: batch with Cs of different precisions: each product at its own C's precision
        A = BigFloat.(rand(8, 8)); B = BigFloat.(rand(8, 8))
        C1 = [BigFloat(0; precision=64) for _ in 1:8, _ in 1:8]; C2 = [BigFloat(0; precision=256) for _ in 1:8, _ in 1:8]
        gemm_ozaki_batch!([C1, C2], [A, A], [B, B])
        ref = setprecision(() -> BigFloat.(A) * BigFloat.(B), BigFloat, 1024)
        @test maximum(abs.(C2 - ref) ./ abs.(ref)) <= 2.0^-240
        C1 = [BigFloat(0; precision=64) for _ in 1:8, _ in 1:8]; C2 = [BigFloat(0; precision=256) for _ in 1:8, _ in 1:8]
        gemm_ozaki_batch!([C1, C2], [A, A], B)
        @test maximum(abs.(C2 - ref) ./ abs.(ref)) <= 2.0^-240
        # 13: mul_ozaki renews its fresh output only once
        A = BigFloat.(rand(40, 40)); B = BigFloat.(rand(40, 40)); mul_ozaki(A, B)
        a1 = minimum(@allocated(mul_ozaki(A, B)) for _ in 1:3)     # min: a call may rebuild evicted CRT tables
        a2 = minimum(@allocated(HighPrecisionLinearAlgebra._bf_inside(() -> mul_ozaki(A, B))) for _ in 1:3)
        @test a1 <= 1.1 * a2
    end
end

@testset "mul_ozaki: direct" begin
    setprecision(BigFloat, 256) do
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 256))
            full(X) = T.(X) .* (one(T) .+ T.(rand(size(X)...)) ./ T(3))       # every bit of the inputs used
            for (M, K, N) in ((5, 7, 3), (60, 80, 50), (1, 1, 1), (33, 200, 40))   # the plain and the Ozaki paths
                Random.seed!(M + K + N); A = full(rand(M, K) .- 0.5); B = full(rand(K, N) .- 0.5)
                C = mul_ozaki(A, B)
                @test C isa Matrix{T} && size(C) == (M, N)
                ref = setprecision(() -> big.(A) * big.(B), BigFloat, 1024)
                S = abs.(big.(A)) * abs.(big.(B))
                @test all(abs(big(C[i, j]) - ref[i, j]) <= (K + 1) * S[i, j] * big(2.0)^(1 - bits) for i in 1:M, j in 1:N)
                T === BigFloat && M * N > 1 && @test C[1, 1] !== C[end, end] && C[1, 1] !== C[1, end]
            end
            @test size(mul_ozaki(zeros(T, 0, 3), zeros(T, 3, 4))) == (0, 4)
            @test mul_ozaki(zeros(T, 2, 0), zeros(T, 0, 3)) == zeros(T, 2, 3)
            @test_throws DimensionMismatch mul_ozaki(zeros(T, 4, 3), zeros(T, 4, 3))
            A = T.(rand(40, 40)); A[2, 3] = T(NaN); C = mul_ozaki(A, T.(rand(40, 40)))
            @test all(isnan, C[2, :]) && all(isfinite, C[[1; 3:40], :])
        end
        # BigFloat: the precision of A[1, 1] (documented), not precision(BigFloat)
        A = [BigFloat(rand(); precision=128) for _ in 1:40, _ in 1:40]
        @test precision(mul_ozaki(A, copy(A))[7, 9]) == 128
    end
end

# The job pool takes jobs from a relaxed counter (deps/sme/hpla_sme.c): many one-block jobs, on the P worker and on both
# workers, give the same Int64 blocks as one direct call.
has_sme() && @testset "SME job pool: one-block jobs" begin
    Random.seed!(11)
    mp, np, kg = 24, 5, 3
    PA = rand(Int16(-2^14):Int16(2^14), kg * 4 * 32 * mp); PB = rand(Int16(-2^14):Int16(2^14), kg * 4 * 16 * np)
    ref = zeros(Int64, 32mp, 16np)
    GC.@preserve ref PA PB HP._sme_gemm!(pointer(ref), 32mp, pointer(PA), kg * 128, pointer(PB), kg * 64, mp, np, kg, false)
    for use_e in (false, true), acc in (0, 1)
        G = acc == 1 ? copy(ref) : fill(Int64(7), 32mp, 16np)
        jobs = [HP._SmeJob(pointer(G, 32i + 1 + 16j * 32mp), 32mp, pointer(PA) + 2 * i * kg * 128, kg * 128,
                           pointer(PB) + 2 * j * kg * 64, kg * 64, 1, 1, kg, acc) for i in 0:mp-1 for j in 0:np-1]
        GC.@preserve G PA PB HP._sme_run!(jobs; use_e)
        @test G == (acc == 1 ? 2ref : ref)
    end
end
