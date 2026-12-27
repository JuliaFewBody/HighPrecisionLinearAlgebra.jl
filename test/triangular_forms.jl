# Triangular solves with every form of a triangle, on the left and on the right.
using WideFloats
@testset "triangular solves in every form: $T" for T in (Wide256, Float64x4, BigFloat, Complex{Wide256}, Complex{Float64x4}, Complex{BigFloat})
    Random.seed!(6); R = real(T); err(X) = Float64(maximum(abs, X)); rnd(m, n) = T.(T <: Complex ? randn(ComplexF64, m, n) : randn(m, n))
    for n in (3, 20, 45), m in (1, 7, 30)
        A = rnd(n, n) / (2n) + I; B = rnd(n, m); C = rnd(m, n); b = B[:, 1]; tol = 1e4 * n * Float64(eps(R)); A0 = deepcopy(A); B0 = deepcopy(B); C0 = deepcopy(C)
        for W in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular), t in (identity, adjoint, transpose)
            M = W(t(A)); D = Matrix(M)
            @test err(D * (M \ B) - B) < tol && err(D * (M \ b) - b) < tol && err((C / M) * D - C) < tol
            @test ldiv!(M, copy(B)) == ldiv!(similar(B), M, B) == M \ B && rdiv!(copy(C), M) == C / M
        end
        @test A == A0 && B == B0 && C == C0
        @test_throws DimensionMismatch UpperTriangular(A) \ rnd(n + 1, 2)
        @test_throws DimensionMismatch rnd(2, n + 1) / UpperTriangular(A')
        for up in (true, false)                              # the other half of the storage may be anything
            Z = Matrix{T}(undef, n, n); isbitstype(T) && fill!(Z, T(NaN)); for j in 1:n, i in (up ? (1:j) : (j:n)); Z[i, j] = A[i, j]; end
            M, D = up ? (UpperTriangular(Z), UpperTriangular(A)) : (LowerTriangular(Z), LowerTriangular(A))
            @test M \ B == D \ B && M' \ B == D' \ B && C / M == C / D && C / M' == C / D'
        end
        A[2, 2] = 0; @test_throws SingularException UpperTriangular(A) \ B; @test_throws SingularException C / LowerTriangular(A')
    end
end
