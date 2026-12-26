# QR, Cholesky, triangular solves, eigenvalues and SVD of complex matrices (src/factor/qr_complex.jl, cholesky_complex.jl, src/eigen/complex.jl).
using WideFloats: WideFloat
_cxerr(X) = isempty(X) ? 0.0 : Float64(maximum(abs, X))
_cxrand(T, m, n) = Complex{T}.(randn(ComplexF64, m, n))

@testset "complex factorizations ($T)" for T in (Float64x2, Float64x4, WideFloat{6}, BigFloat)
    setprecision(BigFloat, 256) do
        Random.seed!(21); C = Complex{T}; u = Float64(eps(T)); rnd(m, n) = _cxrand(T, m, n)
        @testset "QR" begin
            for (m, n) in ((8, 8), (3, 3), (1, 1), (17, 9), (30, 75), (75, 30), (130, 100), (100, 130))
                A = rnd(m, n); F = copy(A); Tm = qr_ozaki!(F); k = min(m, n); Q = qr_Q(F, Tm)
                R = [i <= j ? F[i, j] : zero(C) for i in 1:k, j in 1:n]
                @test _cxerr(Q * R - A) < 200u && _cxerr(Q' * Q - I) < 100u && all(i -> iszero(imag(R[i, i])), 1:k)
                X = rnd(m, 5); Y = qr_mulQ!(copy(X), F, Tm; trans=true)
                @test _cxerr(qr_mulQ!(copy(Y), F, Tm) - X) < 200u && _cxerr(Y[1:k, :] - Q' * X) < 200u
                G = qr(A)
                @test _cxerr(Matrix(G.Q) * G.R - A) < 200u && _cxerr((G.Q' * X) - qr_mulQ!(copy(X), G.factors, qr_ozaki!(copy(A)); trans=true)) < 500u
                P = qr(A, ColumnNorm()); d = [Float64(abs(P.R[i, i])) for i in 1:k]
                @test _cxerr(Matrix(P.Q) * P.R - A[:, P.p]) < 200u && all(i -> d[i+1] <= d[i] * 1.0001, 1:k-1)
            end
            for (m, n) in ((60, 25), (25, 60))
                A = rnd(m, n); b = rnd(m, 1)[:, 1]; x = A \ b
                @test _cxerr(A' * (A * x - b)) < 1e5u
                m < n && @test _cxerr(A * x - b) < 1e4u && _cxerr(x - A' * ((A * A') \ b)) < 1e5u        # the solution with the smallest norm
            end
            A = rnd(50, 20) * rnd(20, 40); P = qr(A, ColumnNorm())
            @test _cxerr(Matrix(P.Q) * P.R - A[:, P.p]) < 1e4u && _cxerr(P.R[21:end, 21:end]) < 1e4u
            A = zeros(C, 30, 20); G = qr(A); @test _cxerr(G.R) == 0 && _cxerr(Matrix(G.Q)' * Matrix(G.Q) - I) < 100u       # zero columns
            @test_throws DimensionMismatch qr_mulQ!(rnd(5, 5), qr(rnd(20, 20)).factors, zeros(C, 20, 20))
        end
        @testset "Cholesky and triangular solves" begin
            for n in (20, 57, 120), up in (:L, :U)
                A = rnd(n, n); P = A * A' + I; X = rnd(n, 4); F = cholesky(Hermitian(copy(P), up))
                @test _cxerr(F.L * F.L' - P) < 1e3u && _cxerr(F.U' * F.U - P) < 1e3u && _cxerr(P * (F \ X) - X) < 1e6u && issuccess(F)
                R = UpperTriangular(A + 20I); L = LowerTriangular(A + 20I)
                @test _cxerr(R * (R \ X) - X) < 1e4u && _cxerr(L * (L \ X) - X) < 1e4u && _cxerr(R' * (R' \ X) - X) < 1e4u && _cxerr(L' * (L' \ X) - X) < 1e4u
                @test _cxerr(R * (R \ X[:, 1]) - X[:, 1]) < 1e4u
            end
            A = rnd(40, 40); P = A * A' + I; P[30, 30] = -1
            @test_throws PosDefException cholesky(Hermitian(P)); @test cholesky(Hermitian(P); check=false).info > 0
            R = UpperTriangular(rnd(30, 30) + 9I); R[7, 7] = 0; @test_throws SingularException R \ rnd(30, 2)
        end
        @testset "Hermitian eigenvalues" begin
            for n in (5, 20, 70)
                A = rnd(n, n); A = (A + A') / 2; λ, V = eigen(Hermitian(A))
                @test eltype(λ) == T && issorted(λ) && _cxerr(A * V - V * Diagonal(λ)) < 1e3u && _cxerr(V' * V - I) < 1e3u
                @test _cxerr(eigvals(Hermitian(A, :L)) - λ) < 1e3u && _cxerr(eigen(A).values - λ) < 1e3u
            end
            Q = Matrix(qr(rnd(40, 40)).Q); d = T.([ones(5); 2ones(3); 1:30; 1; 1]); d[39] += T(10)^-20; d[40] += 2T(10)^-20       # equal and close values
            A = Q * Diagonal(d) * Q'; A = (A + A') / 2; λ, V = eigen(Hermitian(A))
            @test _cxerr(λ - sort(d)) < 1e3u && _cxerr(A * V - V * Diagonal(λ)) < 1e3u && _cxerr(V' * V - I) < 1e3u
            A = rnd(30, 30); A = A + A'; B = rnd(30, 30); B = B * B' + I; λ, V = eigen(Hermitian(A), Hermitian(B))
            @test _cxerr(A * V - B * V * Diagonal(λ)) < 1e5u && _cxerr(V' * B * V - I) < 1e5u
            S = rnd(24, 24); S = real.(S) + transpose(real.(S)); @test _cxerr(eigvals(Hermitian(C.(S))) - eigvals(Symmetric(S))) < 1e3u      # as the real problem
        end
        @testset "SVD" begin
            for (m, n) in ((40, 40), (60, 25), (25, 60))
                A = rnd(m, n); F = svd(A)
                @test eltype(F.S) == T && issorted(F.S; rev=true) && _cxerr(F.U * Diagonal(F.S) * F.Vt - A) < 1e3u
                @test _cxerr(F.U' * F.U - I) < 1e3u && _cxerr(F.Vt * F.Vt' - I) < 1e3u && _cxerr(svdvals(A) - F.S) < 1e3u
            end
            Q = Matrix(qr(rnd(40, 40)).Q); W = Matrix(qr(rnd(40, 40)).Q); d = sort(T[ones(4); 2ones(3); 1:30; T(10)^-20; T(10)^-20; 0]; rev=true)
            A = Q * Diagonal(d) * W; F = svd(A)
            @test _cxerr(F.S - d) < 1e3u && _cxerr(F.U * Diagonal(F.S) * F.Vt - A) < 1e3u && _cxerr(F.U' * F.U - I) < 1e4u && _cxerr(F.Vt * F.Vt' - I) < 1e4u
        end
        @testset "generic methods (n = $n)" for n in (6, 24)                              # small matrices, and `set_matmul!(:generic)`
            A = rnd(n, n); P = A * A' + I; S = A + A'; X = rnd(n, 2); old = HighPrecisionLinearAlgebra._MATMUL[]; set_matmul!(n == 6 ? :auto : :generic)
            try
                F = cholesky(Hermitian(P)); @test _cxerr(F.L * F.L' - P) < 1e3u; F = cholesky(Hermitian(P, :L)); @test _cxerr(F.L * F.L' - P) < 1e3u
                F = qr(A); @test _cxerr(Matrix(F.Q) * F.R - A) < 1e3u; F = qr(A, ColumnNorm()); @test _cxerr(Matrix(F.Q) * F.R - A[:, F.p]) < 1e3u
                λ, V = eigen(Hermitian(S)); @test _cxerr(S * V - V * Diagonal(λ)) < 1e4u && _cxerr(eigvals(Hermitian(S)) - λ) < 1e4u
                F = svd(A); @test _cxerr(F.U * Diagonal(F.S) * F.Vt - A) < 1e4u && _cxerr(svdvals(A) - F.S) < 1e4u
                @test _cxerr(A * (A \ X) - X) < 1e6u && _cxerr(UpperTriangular(P) * (UpperTriangular(P) \ X) - X) < 1e6u
                @test length(eigvals(A)) == n
            finally
                set_matmul!(old)
            end
        end
        @testset "eigenvalues of general matrices" begin
            for n in (1, 20, 50)
                A = rnd(n, n); λ, V = eigen(A)
                @test _cxerr(A * V - V * Diagonal(λ)) < 1e5u && all(j -> abs(Float64(sum(abs2, V[:, j])) - 1) < 1e-15, 1:n) && _cxerr(eigvals(A) - λ) < 1e6u
            end
            X = rnd(30, 30); d = C.([fill(1 + 2im, 4); 1 + 2im; fill(3 - im, 2); 1:23]); d[5] += T(10)^-25                # equal and close values
            A = X * Diagonal(d) / X; λ, V = eigen(A)
            @test _cxerr(A * V - V * Diagonal(λ)) < 1e8u && _cxerr(sort(λ; by=x -> round.(Float64.(reim(x)); digits=6)) - sort(d; by=x -> round.(Float64.(reim(x)); digits=6))) < 1e8u
        end
    end
end
