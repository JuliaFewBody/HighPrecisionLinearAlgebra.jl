# Complex matrices (2026-12-25): products, LU and solves against BigFloat arithmetic of much higher precision.
@testset "complex products, LU and solves ($T)" for (T, bits) in ((Float64x2, 256), (Float64x3, 256), (Float64x4, 256),
                                                                 (HP.WideFloat{6}, 256), (HP.WideFloat{11}, 512), (BigFloat, 256), (BigFloat, 1200))
    setprecision(BigFloat, bits) do
        Random.seed!(12); u = Float64(eps(T))
        rnd(m, n) = T.(sum(BigFloat.(randn(m, n)) .* big(2.0)^(-50k) for k in 0:(bits ÷ 50)))
        crnd(m, n) = complex.(rnd(m, n), rnd(m, n))
        hi(f) = setprecision(f, BigFloat, 2bits + 200)
        up(X) = hi(() -> Complex{BigFloat}.(X))
        err(X, Y) = hi(() -> Float64(maximum(abs.(up(X) - Y)) / maximum(abs.(Y))))
        old = set_matmul!(:auto)
        try
            for (m, k, n) in ((1, 1, 1), (7, 5, 3), (9, 17, 8), (40, 33, 47)), mode in (:auto, :ozaki, :naive)
                set_matmul!(mode)
                A = crnd(m, k); B = crnd(k, n); C = crnd(m, n); R = hi(() -> up(A) * up(B)); C0 = up(C)
                tol = 20k * u
                @test err(A * B, R) <= tol
                @test err(B' * A', hi(() -> Matrix(R'))) <= tol && err(transpose(B) * transpose(A), hi(() -> permutedims(R))) <= tol
                P = copy(C); @test mul!(P, A, B, -1, 1) === P && err(P, hi(() -> C0 - R)) <= tol
                P = copy(C); mul!(P, A, B, T(2), T(3)); @test err(P, hi(() -> 2R + 3C0)) <= tol
                @test up(C) == C0                                          # the copies shared elements with C
                # a small imaginary part keeps its digits
                As = complex.(real.(A), imag.(A) .* T(2)^-60); Bs = complex.(real.(B), imag.(B) .* T(2)^-70)
                Q = As * Bs; Rs = hi(() -> up(As) * up(Bs))
                @test err(real.(Q), real.(Rs)) <= tol && err(imag.(Q), imag.(Rs)) <= tol
            end
            set_matmul!(:auto)
            @test_throws DimensionMismatch crnd(3, 4) * crnd(3, 4)
            for n in (1, 2, 7, 8, 9, 16, 31, 60)
                A = crnd(n, n); A0 = up(A); B = crnd(n, 3); b = B[:, 1]; F = lu(A)
                @test up(A) == A0 && err(F.L * F.U, up(A[F.p, :])) <= 50n * u
                @test maximum(abs.(up(F.L))) <= 1.5                        # pivoting on |Re| + |Im|
                for (X, Y) in ((F \ B, B), (A \ b, b), (F \ b, b))
                    @test hi(() -> Float64(norm(A0 * up(X) - up(Y)) / (norm(A0) * norm(up(X))))) <= 50 * u
                end
                @test up(b) == up(B[:, 1])
                M = fresh(A); ip, info = lu_ozaki!(M)
                @test info == 0 && up(M) == up(F.factors) && ip == F.ipiv
                x = fresh(b); @test lu_solve!(x, M, ip) === x && up(x) == up(F \ b)
            end
            for (m, n) in ((20, 9), (9, 20), (17, 40))                     # not square
                A = crnd(m, n); F = lu(A)
                @test err(F.L * F.U, up(A[F.p, :])) <= 50 * max(m, n) * u
            end
            Z = crnd(12, 12); Z[:, 5] .= Z[:, 3]; Z[:, 5] .-= Z[:, 3]; Z[:, 5] .= 0    # a zero column
            @test_throws SingularException lu(Z)
            @test lu(Z; check=false).info == 5
            N = crnd(9, 9); N[3, 4] = complex(T(NaN), zero(T)); @test_throws ArgumentError lu(N)
            @test_throws DimensionMismatch lu(crnd(9, 9)) \ crnd(8, 1)
            # rows and columns of very different size: the backward error of each row stays small
            for (n, q) in ((30, 10), (90, 4))
                s = T(2) .^ (-q .* (0:n-1)); A = s .* crnd(n, n) .* s'; A0 = up(A); B = crnd(n, 40); X = lu(A) \ B; x = lu(A) \ B[:, 1]
                for (Y, C) in ((X[:, 1], B[:, 1]), (X[:, 40], B[:, 40]), (x, B[:, 1]))
                    @test hi(() -> Float64(maximum(abs.(A0 * up(Y) - up(C)) ./ (abs.(A0) * abs.(up(Y)) + abs.(up(C)))))) <= 1e4 * u
                end
                d = T(2) .^ (rand(-30:30, n)); G = crnd(n, n); H = crnd(n, n); R = hi(() -> up(G) * up(H))
                @test err((G .* d') * (inv.(d) .* H), R) <= 20n * u
            end
            set_matmul!(:generic); G = crnd(20, 20); @test err(G * G, hi(() -> up(G) * up(G))) <= 400u
        finally
            set_matmul!(old)
        end
    end
end
