# LinearAlgebra's eigen/eigvals (Symmetric) and svd/svdvals on MultiFloat and BigFloat matrices go to the refinements
# (src/eigen/refine.jl, 2026-12-12) instead of GenericLinearAlgebra's direct methods.
@testset "LinearAlgebra eigen and svd through the refinements" begin
    setprecision(BigFloat, 212) do
        for T in (Float64x2, Float64x4, BigFloat), n in (8, 60, 320), uplo in (:L, :U)
            n == 320 && (T === BigFloat || uplo === :U) && continue        # (the large size: 16 s for each type)
            Random.seed!(n); X = T.(rand(n, n) .- 0.5); S = Matrix(Symmetric(X + X'))
            S0 = T === BigFloat ? deepcopy(S) : copy(S)
            F = eigen(Symmetric(S, uplo))
            @test S == S0
            tol = 100 * n * eps(T)
            @test issorted(F.values)
            @test opnorm(S * F.vectors - F.vectors * Diagonal(F.values), 1) <= tol * opnorm(S, 1)
            @test opnorm(F.vectors' * F.vectors - I, 1) <= tol
            λ = eigvals(Symmetric(S, uplo)); @test norm(λ - F.values, Inf) <= tol * opnorm(S, 1)
            G = eigen(Symmetric(S, uplo); sortby = x -> -x); @test G.values ≈ reverse(F.values) && issorted(G.values; rev=true)
            old = set_matmul!(:generic); Fg = try eigen(Symmetric(S, uplo)) finally set_matmul!(old) end
            @test norm(Fg.values - F.values, Inf) <= tol * opnorm(S, 1) * 10
            # svd of a square, a tall and a wide matrix
            for A in (X, T.(rand(n + 7, n) .- 0.5), T.(rand(n, n + 5) .- 0.5))
                A0 = T === BigFloat ? deepcopy(A) : copy(A)
                P = svd(A)
                @test A == A0
                @test issorted(P.S; rev=true) && length(P.S) == minimum(size(A))
                @test opnorm(P.U * Diagonal(P.S) * P.Vt - A, 1) <= tol * opnorm(A, 1)
                @test opnorm(P.U' * P.U - I, 1) <= tol && opnorm(P.Vt * P.Vt' - I, 1) <= tol
                @test norm(svdvals(A) - P.S, Inf) <= tol * opnorm(A, 1)
            end
        end
        # a repeated eigenvalue (a cluster the refinement solves as a small problem)
        for T in (Float64x2, BigFloat)
            Q = Matrix(qr(T.(rand(40, 40) .- 0.5)).Q); d = T.(vcat(fill(1, 5), 2:36))
            S = Q * Diagonal(d) * Q'; S = Matrix(Symmetric(S))
            F = eigen(Symmetric(S))
            @test norm(F.values - sort(d), Inf) <= 1e4 * eps(T)
            @test opnorm(S * F.vectors - F.vectors * Diagonal(F.values), 1) <= 1e4 * eps(T) * opnorm(S, 1)
        end
        F = svd(Float64x2.(rand(30, 20)); full=true)                 # full = true: GenericLinearAlgebra's method
        @test size(F.U) == (30, 30)
    end
end
