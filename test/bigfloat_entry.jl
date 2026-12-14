# The functions ending in `!` give the BigFloat array they overwrite new element objects first (default `:fresh`,
# src/core/storage.jl, 2026-12-12), so arrays that share objects with it are left unchanged; `:shared` skips that.
@testset "BigFloat arguments of ! functions: new objects at entry" begin
    HP = HighPrecisionLinearAlgebra
    setprecision(BigFloat, 212) do
        @test HP._BF_ENTRY[] === :fresh
        n = 70; Random.seed!(11)
        X = BigFloat.(rand(n, n) .- 0.5); S = X * X' + n * I; A = X + n * I; b = BigFloat.(rand(n)); Bm = BigFloat.(rand(n, 5))
        snap(x) = deepcopy(x)
        A0, S0, b0, B0 = snap(A), snap(S), snap(b), snap(Bm)
        unchanged() = A == A0 && S == S0 && b == b0 && Bm == B0
        F = copy(A); ipiv = lu_ozaki!(F)[1]; @test unchanged()
        L = copy(S); chol_lower!(L); @test unchanged()
        L2 = copy(S); chol_lower_ozaki!(L2); @test unchanged() && tril(L2) == tril(L2)
        L3 = copy(S); chol_lower_crt_left!(L3); @test unchanged()
        Q = copy(A); Tm = qr_ozaki!(Q); @test unchanged()
        x = copy(b); lu_solve!(x, F, ipiv); @test unchanged() && norm(A * x - b) <= 1e-55
        Y = copy(Bm); trsm_upper!(Y, triu(F)); @test unchanged()
        Y = copy(Bm); trsm_lower_unit!(Y, F); @test unchanged()
        Lc = tril(L)
        Y = copy(Bm); trsm_lower_ozaki!(Y, Lc); @test unchanged()
        Y = copy(Bm); ltri_solve!(Y, Lc); @test unchanged()
        y = copy(b); llt_solve!(y, Lc); @test unchanged() && norm(S * y - b) <= 1e-55
        y = copy(b); lt_solve!(y, Lc); @test unchanged()
        Y = copy(Bm); qr_mulQ!(Y, Q, Tm); @test unchanged()
        # an output with one repeated object (zeros) and an output aliasing an input
        C = zeros(BigFloat, n, 5); gemm_ozaki!(C, A, Bm); @test unchanged() && norm(C - A * Bm) <= 1e-55
        @test C[1, 1] !== C[2, 1]
        C = copy(Bm); gemm_ozaki!(C, A, Bm; sub=true); @test unchanged() && norm(C - (Bm - A * Bm)) <= 1e-55
        C = zeros(BigFloat, n, 5); gemm_mt!(C, A, Bm); @test unchanged() && norm(C - A * Bm) <= 1e-55
        C = zeros(BigFloat, n, 5); gemm_ozaki1!(C, A, Bm); @test unchanged() && norm(C - A * Bm) <= 1e-55
        Cs = [zeros(BigFloat, n, 5), zeros(BigFloat, n, 5)]; gemm_ozaki_batch!(Cs, [A, A], [Bm, Bm])
        @test unchanged() && norm(Cs[2] - A * Bm) <= 1e-55
        W = copy(S); add_lowrank_lower!(W, Bm, BigFloat(2)); @test unchanged()
        @test norm(tril(W - (S + 2 * Bm * Bm'))) <= 1e-50
        L4 = copy(S); chol_lower_persist!(L4); @test unchanged() && norm(tril(L4) - tril(L)) <= 1e-55
        C = zeros(BigFloat, n, 5); mul!(C, A, Bm); @test unchanged() && norm(C - A * Bm) <= 1e-55
        # the same results as with distinct objects under :shared
        old = set_bigfloat_entry!(:shared)
        try
            @test old === :fresh && HP._BF_ENTRY[] === :shared
            Fs = fresh(A); ips = lu_ozaki!(Fs)[1]; @test Fs == F && ips == ipiv
            Ls = fresh(S); chol_lower_crt_left!(Ls); @test Ls == L3
        finally
            set_bigfloat_entry!(old)
        end
        @test_throws ArgumentError set_bigfloat_entry!(:copy)
        # the renewal keeps values and precisions and leaves unassigned entries alone
        P = [BigFloat(i; precision=300) for i in 1:3, j in 1:3]; P[2, 2] = P[1, 1]
        q = P[3, 3]; HP._bf_renew!(P)
        @test P[3, 3] == q && P[3, 3] !== q && precision(P[3, 3]) == 300 && P[2, 2] !== P[1, 1]
        U = Matrix{BigFloat}(undef, 3, 3); U[1, 1] = BigFloat(2); HP._bf_renew!(U)
        @test U[1, 1] == 2 && !isassigned(U, 2)
    end
end
