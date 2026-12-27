@testset "matrix products (Ozaki scheme)" begin
    for bits in (256, 1024), (M, K, N) in ((50, 40, 30), (150, 200, 130))
        setprecision(BigFloat, bits) do
            A = (rand(BigFloat, M, K) .- 0.5) .* BigFloat(2) .^ rand(-30:30, M)
            B = (rand(BigFloat, K, N) .- 0.5) .* BigFloat(2) .^ rand(-30:30, N)'
            C0 = [BigFloat(rand()) for _ in 1:M, _ in 1:N]
            for sub in (false, true)
                R = setprecision(bits + 200) do; sub ? big.(C0) .- big.(A) * big.(B) : big.(C0) .+ big.(A) * big.(B); end
                C = fresh(C0); gemm_ozaki!(C, A, B; sub)
                @test all(abs(C[i, j] - R[i, j]) <= 2.0^(-bits + 1) * (abs(R[i, j]) + maximum(abs, A[i, :]) * maximum(abs, B[:, j])) for i in 1:M, j in 1:N)
                C2 = fresh(C0); gemm_mt!(C2, A, B; sub)
                @test maximum(abs, C2 - R) <= 2.0^(-bits) * K * maximum(abs, R)
            end
        end
    end
    for T in (Float64x2, Float64x4)
        A = T.(randn(120, 90)); B = T.(randn(90, 70)); C = T.(randn(120, 70))
        R = setprecision(400) do; big.(C) .+ big.(A) * big.(B); end
        gemm_ozaki!(C, A, B)
        @test maximum(abs.(big.(C) - R)) <= 100 * eps(T) * maximum(abs.(R))
    end
end

HP._WIDE_GEMM[] = false      # the dgemm path with its own rounding, which these paths share

@testset "matrix products: SME backend and Ozaki scheme I" begin
    # residue products on SME (if available) and Ozaki scheme I give the same integers as the dgemm residue scheme
    backends = has_sme() ? (:blas, :sme) : (:blas,)
    # sizes: tiny, partial panels, several column blocks in the SME pipeline (N = 200); 2200 bits: 16-bit pieces only
    for (T, bits) in ((Float64x2, 106), (Float64x3, 159), (Float64x4, 212), (BigFloat, 300), (BigFloat, 700), (BigFloat, 2200)),
        (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 129, 45), (40, 37, 200))
        setprecision(BigFloat, T === BigFloat ? bits : 256) do
            mk(m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
                                        T.(randn(m, n)) .+ T.(randn(m, n)) .* eps(Float64)
            A = mk(M, K); B = mk(K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)    # zero row and column
            C0 = HP._zeros_like(A, M, N)
            ref = gemm_ozaki!(fresh(C0), A, B; backend=:blas)
            refsub = gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub=true)
            R = setprecision(() -> big.(A) * big.(B), BigFloat, 2bits + 100)
            bnd = [BigFloat(2)^(-bits + 1) * (abs(R[i, j]) + maximum(abs, A[i, :]) * maximum(abs, B[:, j])) for i in 1:M, j in 1:N]
            @test all(abs.(big.(ref) - R) .<= bnd)
            for be in backends
                @test gemm_ozaki!(fresh(C0), A, B; backend=be) == ref
                @test gemm_ozaki!(fresh(C0), A, B; backend=be, sub=true) == refsub
                @test gemm_ozaki1!(fresh(C0), A, B; backend=be, exact=true) == ref
                C1 = gemm_ozaki1!(fresh(C0), A, B; backend=be)
                @test all(abs.(big.(C1) - R) .<= bnd)
                C2 = gemm_ozaki1!(fresh(C0), A, B; backend=be, sub=true)
                @test all(abs.(big.(C2) + R) .<= bnd)
            end
        end
    end
    if has_sme()                       # Ozaki I skips the products of zero slices (inputs with few bits): the same bits
        for U in (Float64x4, BigFloat)
            for (A, B) in ((U.(randn(70, 90)), U.(randn(90, 50))), (U.(rand(-5:5, 70, 90)), U.(randn(90, 50)) .+ U.(randn(90, 50)) ./ U(2)^60),
                           (zeros(U, 70, 90), U.(randn(90, 50))))
                C0 = U.(randn(70, 50))
                for sub in (false, true)
                    @test gemm_ozaki1!(fresh(C0), A, B; backend=:sme, exact=true, sub) == gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub)
                end
            end
        end
    end
    if has_sme()                       # A's residues made for blocks of rows (large M): the same bits as all at once
        for U in (Float64x2, BigFloat)
            A = U.(randn(150, 70)); B = U.(randn(70, 90)); C0 = U.(randn(150, 90))
            ref = gemm_ozaki!(fresh(C0), A, B; backend=:sme); refs = gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub=true)
            try
                for budget in (1, 70 * 70 * 2 * 4)                     # one panel of A per block; a few panels
                    HP._SME_A_BYTES[] = budget
                    @test gemm_ozaki!(fresh(C0), A, B; backend=:sme) == ref
                    @test gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub=true) == refs
                end
            finally
                HP._SME_A_BYTES[] = 0
            end
        end
    end
    @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:nope)
    withenv("HPLA_SME" => "0") do
        @test !has_sme()
        @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:sme)
    end
end

HP._WIDE_GEMM[] = true

@testset "Ozaki II: primes chosen by the bits the inputs use" begin
    for U in (Float64x4, BigFloat)
        A1 = U.(randn(60, 80)); B1 = U.(randn(80, 40))                           # Float64 values: 53 bits
        A2 = U.(rand(-9:9, 60, 80)); B2 = U.(rand(-9:9, 80, 40))
        A3 = copy(A1); r = 53                                                        # all bits of the type used
        while r < HP._nbits(A1); A3 .+= U.(randn(60, 80)) .* U(2.0)^-r; r += 53; end
        nb = HP._nbits(A1)
        @test all(<(80), HP._input_bits(A1, B1, nb, 80))                            # fewer primes
        @test HP._input_bits(A2, B2, nb, 80) == (1, 1)
        @test HP._input_bits(A3, B1, nb, 80)[1] == nb                               # all bits used: unchanged
        @test HP._input_bits(A3, B1, nb, 80)[2] < 80                                # the other factor: fewer
        np(ib) = length(HP._crt_offsets(ib, 80; pbits=16)[1].p)
        @test np(HP._input_bits(A3, B1, nb, 80)) < np((nb, nb))                     # one factor with fewer bits: fewer primes
        @test np(HP._input_bits(A1, A3', nb, 80)) == np(HP._input_bits(A3, B1, nb, 80))
        for (A, B) in ((A1, B1), (A2, B2), (A3, B1), (A1, collect(A3')), (A2, collect(A3')), (zeros(U, 60, 80), B1)), sub in (false, true),
            be in (has_sme() ? (:sme, :blas) : (:blas,))
            C0 = U.(randn(size(A, 1), size(B, 2)))
            HP._DATA_BITS[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; sub, backend=be)
            HP._DATA_BITS[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; sub, backend=be)
            @test r1 == r0                                                           # exact inputs: the same bits
        end
    end
end

@testset "SME: MultiFloat residues from the limbs (_limb_res!) = digits + dgemm" begin
    if has_sme()
        fullx(U, m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        try
            for U in (Float64x2, Float64x3, Float64x4), (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 90, 50))
                for (A, B) in ((fullx(U, M, K), fullx(U, K, N)), (U.(rand(-9:9, M, K)), U.(rand(-9:9, K, N))),
                               (fullx(U, M, K) .* U(2.0)^-900, fullx(U, K, N) .* U(2.0)^700)), sub in (false, true)
                    M > 1 && (A[2, :] .= 0)
                    C0 = U.(randn(M, N))
                    HP._LIMB_RES[] = false; r0 = gemm_ozaki!(copy(C0), A, B; backend=:sme, sub)
                    HP._LIMB_RES[] = true;  r1 = gemm_ozaki!(copy(C0), A, B; backend=:sme, sub)
                    @test r1 == r0
                    HP._LIMB_RES[] = false; r2 = gemm_ozaki!(copy(C0), A, B; backend=:blas, sub)   # dgemm primes: 3 parts
                    HP._LIMB_RES[] = true;  r3 = gemm_ozaki!(copy(C0), A, B; backend=:blas, sub)
                    @test r3 == r2 == r0
                end
            end
        finally
            HP._LIMB_RES[] = true
        end
    end
end

@testset "SME residue scratch reused between calls (pool) changes nothing" begin
    if has_sme()
        fullx(U, m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        for U in (Float64x2, Float64x4)
            As = [fullx(U, m, k) for (m, k) in ((5, 7), (64, 64), (33, 90), (1, 1))]; Bs = [fullx(U, k, n) for (k, n) in ((7, 3), (64, 64), (90, 17), (1, 1))]
            ref = [gemm_ozaki!(zeros(U, size(A, 1), size(B, 2)), A, B; backend=:sme) for (A, B) in zip(As, Bs)]
            empty!(HP._SME_RT_POOL)                    # fresh scratch, then scratch left by other sizes and types
            fresh1 = [gemm_ozaki!(zeros(U, size(A, 1), size(B, 2)), A, B; backend=:sme) for (A, B) in zip(As, Bs)]
            Cs = [zeros(U, size(A, 1), size(B, 2)) for (A, B) in zip(As, Bs)]
            gemm_ozaki_batch!(Cs, As, Bs; backend=:sme)
            @test fresh1 == ref && Cs == ref
            @test length(HP._SME_RT_POOL) <= 4Threads.nthreads()
        end
    end
end

@testset "BigFloat limb prefetch changes nothing (scattered elements)" begin
    setprecision(BigFloat, 400) do
        mk(m, n) = [begin x = BigFloat(randn()); for r in 53:53:350; x += BigFloat(randn()) * BigFloat(2)^-r; end; x end for _ in 1:m, _ in 1:n]
        A = mk(40, 70); B = mk(70, 30); A[3, :] .= 0; A[5, 9] = BigFloat(2)^-300
        @test HP._prefetch_el(A[1, 1], HP._el_bytes(A[1, 1])) === nothing && HP._prefetch_el(1.0, HP._el_bytes(1.0)) === nothing
        for bk in (has_sme() ? (:sme, :blas) : (:blas,))
            @test gemm_ozaki!(zeros(BigFloat, 40, 30), A, B; backend=bk) == gemm_ozaki!(zeros(BigFloat, 40, 30), deepcopy(A), deepcopy(B); backend=bk)
        end
    end
end

@testset "reconstruction with wider digits (Cw, 17–32 bits) = 16-bit digits" begin
    try
        for bk in (has_sme() ? (:sme, :blas) : (:blas,)), (U, prec) in ((Float64x2, 0), (Float64x4, 0), (BigFloat, 212), (BigFloat, 400))
            setprecision(BigFloat, prec == 0 ? 256 : prec) do
                fullx(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
                cp = bk === :sme ? HP._crt_params(HP._nbits(zeros(U, 1, 1)), 90; pbits=16) : HP._crt_params(HP._nbits(zeros(U, 1, 1)), 90)
                @test cp.nqw > 0 && 17 <= cp.wbits <= 32 && cp.nqw < cp.nq
                for (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 90, 50)), sub in (false, true)
                    A = fullx(M, K); B = fullx(K, N); M > 1 && (A[2, :] .= 0); C0 = U.(randn(M, N))
                    HP._CRT32[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub)
                    HP._CRT32[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub)
                    HP._CRT_KERNEL[] = false; r2 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub); HP._CRT_KERNEL[] = true
                    @test r1 == r0 && r2 == r0
                end
            end
        end
    finally
        HP._CRT32[] = true; HP._CRT_KERNEL[] = true
    end
end

@testset "batched products (gemm_ozaki_batch!)" begin
    for U in (Float64x2, BigFloat), (M, K, N) in ((40, 30, 50), (100, 64, 16))
        As = [U.(randn(M, K)) for _ in 1:4]; Bs = [U.(randn(K, N)) for _ in 1:4]; C0 = [U.(randn(M, N)) for _ in 1:4]
        for sub in (false, true), be in (has_sme() ? (:auto, :blas) : (:auto,))
            ref = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[i]; sub, backend=be) for i in 1:4]
            @test gemm_ozaki_batch!(fresh.(C0), As, Bs; sub, backend=be) == ref           # independent B_i
            refB = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[2]; sub, backend=be) for i in 1:4]
            @test gemm_ozaki_batch!(fresh.(C0), As, Bs[2]; sub, backend=be) == refB       # shared B (stacked)
        end
    end
    for U in (Float64x4, BigFloat)                          # input bits differing between the products (common primes)
        full(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        As = [U.(rand(-9:9, 40, 30)), U.(randn(40, 30)), full(40, 30), U.(randn(40, 30)), full(40, 30)]
        Bs = [full(30, 20), U.(randn(30, 20)), U.(rand(-9:9, 30, 20)), U.(rand(-9:9, 30, 20)), full(30, 20)]
        C0 = [U.(randn(40, 20)) for _ in 1:5]
        for sub in (false, true), idx in (1:5, 1:4, 2:4, [4, 2])
            HP._DATA_BITS[] = false
            ref = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[i]; sub) for i in idx]
            HP._DATA_BITS[] = true
            R = gemm_ozaki_batch!(fresh.(C0[idx]), As[idx], Bs[idx]; sub)
            # with IFMA the bits of the inputs also choose the conversion of the numbers, so the last bits may differ
            @test R == ref || (has_ifma() && all(maximum(abs.(R[s] - ref[s])) <= 4 * eps(U) * (30 * maximum(abs, As[i]) * maximum(abs, Bs[i]) + 10) for (s, i) in enumerate(idx)))
        end
    end
    As = [Float64x2.(randn(m, 20)) for m in (10, 33)]; Bs = [Float64x2.(randn(20, n)) for n in (7, 40)]   # unequal sizes
    Cs = [zeros(Float64x2, 10, 7), zeros(Float64x2, 33, 40)]
    @test gemm_ozaki_batch!(deepcopy(Cs), As, Bs) == [gemm_ozaki!(copy(Cs[i]), As[i], Bs[i]) for i in 1:2]
    @test gemm_ozaki_batch!(Matrix{Float64x2}[], Matrix{Float64x2}[], Matrix{Float64x2}[]) == Matrix{Float64x2}[]
    @test_throws DimensionMismatch gemm_ozaki_batch!(Cs, As, reverse(Bs))
    @test_throws DimensionMismatch gemm_ozaki_batch!(Cs[1:1], As, Bs)
end

@testset "backend detection and the fallback path" begin
    f = cpu_features()
    @test f.sme == has_sme() && f.ifma == has_ifma() && f.neon == (Sys.ARCH === :aarch64)
    @test f.backend === (has_sme() ? :sme : has_ifma() ? :ifma : :blas)
    Sys.ARCH === :aarch64 && @test !f.ifma && !f.avx2
    # with SME and IFMA turned off, :auto falls back to the Float64 dgemm residue products (same result as backend=:blas)
    withenv("HPLA_SME" => "0", "HPLA_IFMA" => "0") do
        g = cpu_features()
        @test !g.sme && !g.ifma && g.backend === :blas
        A = Float64x2.(rand(30, 20) .- 0.5); B = Float64x2.(rand(20, 25) .- 0.5)
        C1 = gemm_ozaki!(zeros(Float64x2, 30, 25), A, B); C2 = gemm_ozaki!(zeros(Float64x2, 30, 25), A, B; backend=:blas)
        @test C1 == C2
        @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 30, 25), A, B; backend=:sme)
    end
end

HP._WIDE_GEMM[] = false      # the dgemm path with its own rounding, which the IFMA path shares

@testset "matrix products: IFMA backend (emulated off x86)" begin
    # the IFMA residue products give the same integers as the dgemm ones; off x86 the two instructions are emulated
    withenv("HPLA_IFMA_EMULATE" => "1") do
        if HP._ifma_ok()
            km = HP._IFMA_KMAX[]
            try
                for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300), (BigFloat, 1100)),
                    (M, K, N) in ((1, 1, 1), (33, 5, 17), (40, 150, 20)), kmax in (4096, 40)   # kmax: reductions inside K
                    HP._IFMA_KMAX[] = kmax
                    setprecision(BigFloat, T === BigFloat ? bits : 256) do
                        mk(m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
                                                    T.(randn(m, n)) .+ T.(randn(m, n)) .* eps(Float64)
                        A = mk(M, K); B = mk(K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)
                        C0 = HP._zeros_like(A, M, N)
                        @test gemm_ozaki!(fresh(C0), A, B; backend=:ifma, wc=12) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
                        @test gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub=true) == gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub=true)
                    end
                end
            finally
                HP._IFMA_KMAX[] = km
            end
            for U in (Float64x4, BigFloat)                     # primes chosen by the input bits (as on the other paths)
                full(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
                for (A, B) in ((U.(randn(30, 40)), U.(randn(40, 20))), (U.(rand(-9:9, 30, 40)), full(40, 20)),
                               (full(30, 40), U.(randn(40, 20)))), sub in (false, true)
                    C0 = U.(randn(30, 20))
                    HP._DATA_BITS[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub, wc=12)
                    HP._DATA_BITS[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub, wc=12)
                    @test r1 == r0
                    ib = HP._input_bits(A, B, HP._nbits(C0), 40)
                    @test length(HP._ifma_params(max(ib...), 40; lo=min(ib...)).p) < length(HP._ifma_params(HP._nbits(C0), 40).p)
                end
            end
        end
    end
    withenv("HPLA_IFMA_EMULATE" => "0") do
        HP.has_ifma() || @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:ifma)
    end
end

HP._WIDE_GEMM[] = true
