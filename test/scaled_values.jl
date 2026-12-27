# Eigenvalues and singular values for all number types: elements far from 1, small matrices.
using WideFloats
@testset "eigen and svd of large and small elements: $T" for T in (Wide256, Wide512, Float64x2, Float64x4, BigFloat, Complex{Wide256}, Complex{Float64x4})
    Random.seed!(5); R = real(T); err(X) = Float64(maximum(abs, X; init=zero(R))); u = Float64(eps(R)); rnd(m, n) = T.(T <: Complex ? randn(ComplexF64, m, n) : randn(m, n))
    scales = R <: MultiFloat ? (0, 330, -330) : (0, 520, 2000, -700, -2000)
    for n in (1, 2, 4, 9, 24), e in scales
        s = R <: MultiFloat ? R(2.0^e) : ldexp(one(R), e); A = rnd(n, n) * s; H = Matrix(Hermitian(A + A')); tol = 1e4 * n * u
        λ, V = eigen(Hermitian(copy(H))); @test err((H * V - V * Diagonal(λ)) / s) < tol && err((eigvals(Hermitian(copy(H))) - λ) / s) < tol
        F = svd(A); @test err((F.U * Diagonal(F.S) * F.Vt - A) / s) < tol && err((svdvals(A) - F.S) / s) < tol
        λ, V = eigen(A); μ = eigvals(A); @test err((A * V - V * Diagonal(λ)) / s) < tol && length(μ) == n && maximum(x -> Float64(minimum(abs, (λ .- x) / s)), μ) < 1e4tol
        P = A * A' / s + n * s * I; P = Matrix(Hermitian(P)); λ, V = eigen(Hermitian(copy(H)), Hermitian(copy(P)))
        HV = H * V; @test err((HV - P * V * Diagonal(λ)) / maximum(abs, HV)) < 1e3tol && err(V' * P * V - I) < 1e3tol
    end
    if T <: Union{Wide256,Complex{Wide256},BigFloat}
        J = T[2 1 0; 0 2 1; 0 0 2]; @test maximum(abs.(eigvals(J) .- 2)) < 1e-20                                  # defective: the generic method
    end
    @test_throws ArgumentError eigvals(T[1 NaN; 1 1])
end
