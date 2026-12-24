# Matrices of other number types give results of their own type, with the accuracy of the type.
using WideFloats
@testset "number types: $X" for X in (Wide256, WideFloat{12})
    n = 90; rng = MersenneTwister(3); u = Float64(eps(X)); err(A, B) = Float64(norm(A - B) / norm(B))
    A = X.(randn(rng, n, n)) ./ 3; B = X.(randn(rng, n, 40)) ./ 7; S = A * A' + I
    big_(M) = BigFloat.(M; precision=precision(X) + 100)
    @test all(HighPrecisionLinearAlgebra._get(X, HighPrecisionLinearAlgebra._put!(BigFloat(; precision=52 * 14), x)) == x for x in (A[1], -A[1] * X(2)^-700, zero(X), one(X), eps(X)))
    @test isnan(HighPrecisionLinearAlgebra._get(X, HighPrecisionLinearAlgebra._put!(BigFloat(; precision=700), X(NaN))))
    setprecision(BigFloat, precision(X) + 100) do
        C = A * B
        @test C isa Matrix{X} && err(big_(C), big_(A) * big_(B)) < 4u
        @test err(big_(mul!(copy(C), A', B, X(2), X(3))), 2 * big_(A)' * big_(B) + 3 * big_(C)) < 8u
        @test err(big_(Symmetric(S) * B), big_(S) * big_(B)) < 4u && err(big_(A * B[:, 1]), big_(A) * big_(B[:, 1])) < 20u
    end
    for W in (Symmetric(S), Symmetric(S, :L), Hermitian(S))
        F = cholesky(W)
        @test F isa Cholesky{X} && err(F.L * F.L', S) < 50u && err(S * (F \ B), B) < 1e4u
    end
    @test_throws PosDefException cholesky(Symmetric(S - 5I))
    @test !issuccess(cholesky(Symmetric(S - 5I); check=false))
    for f! in (chol_lower_ozaki!, chol_lower_crt_left!)
        L = copy(S); @test f!(L) && err(tril(L) * tril(L)', S) < 50u && triu(L, 1) == triu(S, 1)
        T = S - 5I; @test !f!(T) && T == S - 5I
        Y = trsm_lower_ozaki!(copy(B), tril(L)); @test err(tril(L) * Y, B) < 1e4u
    end
    F = lu(A); @test F isa LU{X} && err(F.L * F.U, A[F.p, :]) < 1e3u && err(A * (F \ B), B) < 1e6u && err(A * inv(A), Matrix{X}(I, n, n)) < 1e6u
    @test err(A * (A \ B), B) < 1e6u
    R = A[:, 1:40]; F = qr(R); @test err(F.Q * F.R, R) < 1e3u && err(R' * (R * (F \ B)), R' * B) < 1e6u
    F = qr(R, ColumnNorm()); @test err(F.Q * F.R, R[:, F.p]) < 1e3u
    F = eigen(Symmetric(S)); @test F.vectors isa Matrix{X} && err(S * F.vectors, F.vectors * Diagonal(F.values)) < 1e3u && err(eigvals(Symmetric(S)), F.values) < 1e3u
    F = eigen(Symmetric(A + A'), Symmetric(S)); @test err((A + A') * F.vectors, S * F.vectors * Diagonal(F.values)) < 1e6u
    F = svd(R); @test F isa SVD{X} && err(F.U * Diagonal(F.S) * F.Vt, R) < 1e3u && err(svdvals(R), F.S) < 1e3u
    @test all(isfinite, A[1:5, 1:5] * A[1:5, 1:5]) && err(lu(A[1:5, 1:5]).L * lu(A[1:5, 1:5]).U, A[lu(A[1:5, 1:5]).p, 1:5]) < 1e3u     # small: generic methods
end
