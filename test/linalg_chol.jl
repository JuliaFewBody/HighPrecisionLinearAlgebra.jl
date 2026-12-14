# LinearAlgebra's cholesky!/cholesky on MultiFloat and BigFloat matrices go to the package's Cholesky factorizations
# (src/factor/ldiv.jl, 2026-12-12).
@testset "LinearAlgebra cholesky through the package" begin
    setprecision(BigFloat, 212) do
        for T in (Float64x2, Float64x4, BigFloat), n in (12, 40, 150, 700), uplo in (:L, :U)
            T === BigFloat && n == 700 && continue
            X = T.(rand(n, n) .- 0.5); S = X * X' + n * I; S = Matrix(S); for j in 1:n, i in 1:n; S[i, j] = S[j, i]; end
            S0 = T === BigFloat ? deepcopy(S) : copy(S)
            F = cholesky(Symmetric(S, uplo))
            @test F isa Cholesky{T} && F.uplo == (uplo === :U ? 'U' : 'L') && issuccess(F)
            @test S == S0                                     # the input (and its BigFloat elements) unchanged
            tol = 50 * n * eps(T)
            @test opnorm(Matrix(F.L * F.U) - S, 1) <= tol * opnorm(S, 1)
            @test istril(F.L) && F.U == F.L'
            b = T.(rand(n)); x = F \ b
            @test norm(S * x - b, Inf) <= tol * opnorm(S, Inf) * norm(x, Inf) * 10
            G = cholesky(S)                                   # a dense symmetric matrix (ishermitian), as the generic path
            @test opnorm(Matrix(G.L * G.U) - S, 1) <= tol * opnorm(S, 1)
            if n <= 40                                        # the generic method's factor
                old = set_matmul!(:generic); Fg = try cholesky(Symmetric(S, uplo)) finally set_matmul!(old) end
                @test norm(Matrix(F.L) - Matrix(Fg.L), Inf) <= tol * norm(Matrix(Fg.L), Inf)
            end
        end
        for T in (Float64x2, BigFloat), n in (40, 150, 700)  # not positive definite
            T === BigFloat && n == 700 && continue
            S = T.(Matrix(Symmetric(rand(n, n) .- 0.5)))
            @test_throws PosDefException cholesky(Symmetric(S))
            F = cholesky(Symmetric(S); check=false)
            @test !issuccess(F) && 1 <= F.info <= n
        end
        S = Float64x2.([1 2; 2 1.0]); @test_throws PosDefException cholesky(S)   # (below _LA_LU_MIN: generic)
    end
end
