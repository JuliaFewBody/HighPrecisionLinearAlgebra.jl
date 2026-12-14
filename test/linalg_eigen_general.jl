# LinearAlgebra's `eigen` of a general (nonsymmetric) MultiFloat/BigFloat matrix: refined from LAPACK's Float64 `geev`
# (src/eigen/refine.jl, 2026-12-12; GenericLinearAlgebra has no `eigen` for these, a MethodError before).
@testset "LinearAlgebra eigen of nonsymmetric matrices" begin
    setprecision(BigFloat, 212) do
        res(A, F) = opnorm(A * F.vectors - F.vectors * Diagonal(F.values), 1) / opnorm(A, 1)
        for T in (Float64x2, Float64x4, BigFloat), n in (5, 40, 120)
            T === BigFloat && n == 120 && continue
            Random.seed!(n); A = T.(rand(n, n) .- 0.5)
            A0 = T === BigFloat ? deepcopy(A) : copy(A)
            F = eigen(A)
            @test A == A0
            tol = 100 * n * eps(T)
            @test eltype(F.values) == Complex{T} && size(F.vectors) == (n, n)
            @test res(A, F) <= tol
            @test maximum(abs.(sum(abs2, F.vectors; dims=1) .- 1)) <= tol
            @test issorted(F.values; by=LinearAlgebra.eigsortby)
            @test sort(conj.(F.values); by=LinearAlgebra.eigsortby) == F.values           # exact conjugate pairs
            λ64 = sort(eigvals(Float64.(A)); by=LinearAlgebra.eigsortby)
            @test maximum(abs.(Complex{Float64}.(F.values) - λ64)) <= 1e-10
            @test eigvecs(A) == F.vectors
            G = eigen(A; sortby=nothing); @test res(A, G) <= tol && Set(G.values) == Set(F.values)
        end
        # real eigenvalues only: real results
        for T in (Float64x2, BigFloat)
            Random.seed!(3); P = T.(rand(30, 30) .- 0.5); A = P * Diagonal(T.(1:30)) / P
            F = eigen(A)
            @test eltype(F.values) == T && eltype(F.vectors) == T
            @test res(A, F) <= 1e4 * eps(T) * cond(Float64.(P))
            @test maximum(abs.(F.values - T.(1:30))) <= 1e4 * eps(T) * cond(Float64.(P))^2
        end
        # symmetric input goes to the symmetric refinement
        Random.seed!(4); X = Float64x2.(rand(25, 25)); S = X + X'
        F = eigen(S); @test eltype(F.values) == Float64x2 && res(S, F) <= 1e3 * eps(Float64x2)
        # eigenvalues Float64 cannot separate: an ArgumentError, not wrong vectors
        @test_throws ArgumentError eigen(Float64x2.([2 1 0; 0 2 1; 0 0 2.0]))
    end
end
