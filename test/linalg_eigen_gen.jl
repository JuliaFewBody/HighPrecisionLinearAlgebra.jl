# eigen(A, B) and eigvals(A, B) for symmetric A and symmetric positive definite B (2026-12-12; a MethodError before).
@testset "LinearAlgebra generalized symmetric eigen" begin
    setprecision(BigFloat, 212) do
        for T in (Float64x2, Float64x4, BigFloat), n in (5, 30, 80)
            Random.seed!(n); X = T.(rand(n, n) .- 0.5); Y = T.(rand(n, n) .- 0.5)
            A0 = X + X'; B0 = Y * Y' + n * I
            u = Float64(eps(T)); tol = 100 * n * u
            for uplo in (:U, :L)
                A = Symmetric(A0, uplo); B = Symmetric(B0, uplo)
                F = eigen(A, B)
                @test eltype(F.values) == T && eltype(F.vectors) == T
                @test issorted(F.values)
                @test opnorm(A0 * F.vectors - B0 * F.vectors * Diagonal(F.values), 1) <= tol * opnorm(B0, 1) * opnorm(F.vectors, 1)
                @test opnorm(F.vectors' * B0 * F.vectors - I, 1) <= tol
                @test eigvals(A, B) == F.values
            end
            # the same values from the Cholesky reduction C = L⁻¹ A L⁻ᵀ
            L = cholesky(Symmetric(B0)).L
            C = Symmetric(Matrix(L \ (L \ A0)'))
            @test maximum(abs.(eigvals(C) - eigvals(Symmetric(A0), Symmetric(B0)))) <= tol * opnorm(A0, 1)
            # plain matrices: symmetric ones are routed, others are an ArgumentError
            F2 = eigen(Matrix(A0), Matrix(B0))
            @test F2.values ≈ sort(F2.values; by=LinearAlgebra.eigsortby) && maximum(abs.(sort(F2.values) - eigvals(Symmetric(A0), Symmetric(B0)))) <= tol * opnorm(A0, 1)
            @test_throws ArgumentError eigen(X, B0)
            # the inputs are not changed
            @test A0 == X + X'
        end
    end
end
