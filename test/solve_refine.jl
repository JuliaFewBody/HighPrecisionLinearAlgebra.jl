# Dense systems by refinement of a Float64 factorization (src/factor/solve_refine.jl).
using WideFloats: WideFloat, Wide256
@testset "solve_refine" begin
    rnd(::Type{T}, m, n) where {T<:Real} = T.(randn(m, n))
    rnd(::Type{Complex{T}}, m, n) where {T} = Complex{T}.(randn(ComplexF64, m, n))
    unit(::Type{T}) where {T} = T <: Union{BigFloat,Complex{BigFloat}} ? 2.0^-319 : Float64(eps(real(T)))
    berr(A, X, B) = Float64(maximum(abs, big.(B) - big.(A) * big.(X)) / (maximum(sum(abs, big.(A); dims=2)) * maximum(abs, big.(X))))
    setprecision(BigFloat, 320) do
        for T in (Float64x2, Float64x4, Wide256, WideFloat{11}, BigFloat, Complex{Float64x2}, Complex{Float64x4}, Complex{Wide256}, Complex{BigFloat}), n in (1, 7, 90)
            A = rnd(T, n, n) + 2I; X0 = rnd(T, n, 3); B = A * X0; A1 = deepcopy(A); B1 = deepcopy(B)
            setprecision(BigFloat, 1200) do
                X, info = solve_refine(A, B)
                @test !info.fallback && 1 <= info.iterations < 60
                @test berr(A, X, B) <= 4 * sqrt(n) * unit(T)
                @test A == A1 && B == B1
                x, _ = solve_refine(A, B[:, 1]); @test x isa Vector{T} && berr(A, x, B[:, 1]) <= 4 * sqrt(n) * unit(T)
            end
        end
    end
    setprecision(BigFloat, 1200) do
        # condition number 1e10: fewer digits per step, the residual still reaches full precision
        U = Matrix(qr(randn(60, 60)).Q); V = Matrix(qr(randn(60, 60)).Q); A = Wide256.(U) * Diagonal(Wide256.(10.0 .^ range(0, -10, 60))) * Wide256.(V); b = Wide256.(randn(60))
        x, info = solve_refine(A, b); @test !info.fallback && berr(A, x, b) <= 60 * unit(Wide256)
        # too ill-conditioned for Float64, and elements outside its range
        H = [Wide256(1) / (i + j - 1) for i in 1:16, j in 1:16]; b = Wide256.(1:16); x, info = solve_refine(H, b)
        @test info.fallback && berr(H, x, b) <= 100 * unit(Wide256)
        D = BigFloat[i == j ? big(2.0)^(-3000i) : 0 for i in 1:3, j in 1:3]; x, info = solve_refine(D, BigFloat[1, 1, 1])
        @test info.fallback && x == [big(2.0)^(3000i) for i in 1:3]
    end
    # precision whose eps is below the range of Float64
    setprecision(BigFloat, 1500) do
        A = rnd(BigFloat, 30, 30) + 2I; b = rnd(BigFloat, 30, 1)[:, 1]; x, info = solve_refine(A, b)
        @test !info.fallback && info.iterations > 20
        @test setprecision(() -> maximum(abs, b - A * x) < big(2.0)^-1480, BigFloat, 3200)
    end
    @test_throws SingularException solve_refine(Wide256[1 1; 1 1], Wide256[1, 2])
    @test_throws DimensionMismatch solve_refine(Wide256[1 2; 3 4], Wide256.(1:3))
    @test_throws DimensionMismatch solve_refine(Wide256[1 2 3; 3 4 5], Wide256.(1:2))
    @test solve_refine(rand(Float64x4, 0, 0), Float64x4[])[1] == Float64x4[]
    @test solve_refine(Float64x4[2 0; 0 4], Float64x4[0, 0])[1] == [0, 0]
end
