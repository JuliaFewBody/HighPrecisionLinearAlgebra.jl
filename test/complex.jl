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

@testset "complex kernels: 2M and fixed-point sums ($T)" for T in (HP.WideFloat{3}, HP.WideFloat{6}, HP.WideFloat{8}, HP.WideFloat{11}, HP.WideFloat{21},
                                                                    Float64x4)
    p = precision(T); setprecision(BigFloat, 2p + 200) do
        Random.seed!(5); up(X) = Complex{BigFloat}.(X)
        rnd(m, n) = T.(sum(BigFloat.(randn(m, n)) .* big(2.0)^(-50k) for k in 0:(p ÷ 50))); crnd(m, n) = complex.(rnd(m, n), rnd(m, n))
        parts(X) = [real.(X) imag.(X)]
        # elementwise: |error| ≤ q u (|A||B| + |C|)
        good(X, C, A, B, s, q) = all(abs.(up(X) - (up(C) + s * up(A) * up(B))) .<= q * big(2.0)^-p * (abs.(up(A)) * abs.(up(B)) + abs.(up(C)) .+ big(2.0)^-9000))
        for (m, K, n) in ((1, 1, 1), (13, 5, 7), (24, 40, 17), (9, 70, 135)), sub in (false, true)
            A = crnd(m, K); B = crnd(K, n); C = crnd(m, n); P = HP._gemm_2m!(parts(C), parts(A), parts(B), sub)
            @test good(complex.(P[:, 1:n], P[:, n+1:end]), C, A, B, sub ? -1 : 1, 8 * sqrt(K) + 8)
            HP.has_ifma() && for km in (60, 4096)                  # a small limit: the sums are reduced on the way
                old = HP._IFMA_KMAX[]
                try
                    HP._IFMA_KMAX[] = km; HP._with_work(w -> fill!(w, NaN), 10^6); P = HP._ifma_call(HP._gemm_2m_ifma!, parts(C), parts(A), parts(B), sub)
                finally
                    HP._IFMA_KMAX[] = old
                end
                @test good(complex.(P[:, 1:n], P[:, n+1:end]), C, A, B, sub ? -1 : 1, 8 * sqrt(K) + 8)
            end
        end
        A = fill(complex(prevfloat(one(T)), -prevfloat(one(T))), 9, 64); B = fill(complex(-prevfloat(one(T)), prevfloat(one(T))), 64, 9); C = zero(A[:, 1:9])
        P = HP._gemm_2m!(parts(C), parts(A), parts(B), false); @test good(complex.(P[:, 1:9], P[:, 10:end]), C, A, B, 1, 8)
        HP.has_ifma() && (P = HP._ifma_call(HP._gemm_2m_ifma!, parts(C), parts(A), parts(B), false); @test good(complex.(P[:, 1:9], P[:, 10:end]), C, A, B, 1, 8))
        if T <: HP.WideFloat
            fixed(C, A, B) = (L = HP._lanes(C); ok = HP._lv_gemm_fixed!(L, HP._lanes(A), HP._lanes(B), 1:cld(size(C, 1), 8), 1:size(A, 2), 1:size(C, 2)); (ok, HP._unlanes!(copy(C), L)))
            ok, X = fixed(C, A, B); @test ok && good(X, C, A, B, -1, 4)
            for (m, K, n) in ((1, 1, 1), (8, 4, 3), (13, 9, 7), (24, 40, 17)), q in (0, 300)
                d = T(2) .^ rand(-q:q, K); A = crnd(m, K) .* transpose(d); B = crnd(K, n) ./ d; C = crnd(m, n)
                K > 5 && (B[3, :] .= 0; A[1, :] .= 0; B[:, 2] .= 0)
                ok, X = fixed(C, A, B); @test ok && good(X, C, A, B, -1, 4)
            end
            A = crnd(8, 5); B = crnd(5, 2); C = crnd(8, 2)
            for x in (T(NaN), T(Inf), T(2)^(1 << 24))
                Y = copy(A); Y[2, 3] = x; ok, X = fixed(C, Y, B); @test !ok && X == C
                Y = copy(B); Y[4, 1] = x; ok, X = fixed(C, A, Y); @test !ok && X == C
            end
            for Y in (copy(A), zero(A)); Y[2, 3] = T(2)^-(1 << 24); ok, X = fixed(C, Y, B); @test ok ? good(X, C, Y, B, -1, 4) : X == C; end
            # small real or imaginary parts keep their digits, whichever way they are computed
            for sh in (15, 30, 60, 200), im_ in (false, true), wh in 1:3
                sm(X) = im_ ? complex.(real.(X), imag.(X) .* T(2)^-sh) : complex.(real.(X) .* T(2)^-sh, imag.(X))
                Y = wh == 2 ? A : sm(A); Z = wh == 1 ? B : sm(B); L = HP._lanes(zero(C)); HP._lv_gemm!(L, HP._lanes(Y), HP._lanes(Z), 1:1, 1:5, 1:2)
                X = HP._unlanes!(copy(C), L); R = -up(Y) * up(Z); a = (abs.(real.(up(Y))), abs.(imag.(up(Y)))); b = (abs.(real.(up(Z))), abs.(imag.(up(Z))))
                @test all(abs.(real.(up(X) - R)) .<= 16 * big(2.0)^-p * (a[1] * b[1] + a[2] * b[2])) && all(abs.(imag.(up(X) - R)) .<= 16 * big(2.0)^-p * (a[1] * b[2] + a[2] * b[1]))
            end
            Y = copy(A); Y[2, 3] = T(2)^(1 << 24); L = HP._lanes(C); HP._lv_gemm!(L, HP._lanes(Y), HP._lanes(B), 1:1, 1:5, 1:2)
            @test isapprox(HP._unlanes!(copy(C), L), C - Y * B; rtol=1e-30)
        end
        n = 130; A = crnd(n, n); F = lu(A); R = up(A[F.p, :]); @test Float64(maximum(abs.(up(F.L) * up(F.U) - R)) / maximum(abs.(R))) <= 500 * Float64(big(2.0)^-min(p, 1000))
    end
end

@testset "complex LU: teams of tasks ($T)" for T in (Float64x2, Float64x4, HP.WideFloat{6}, HP.WideFloat{11})
    p = precision(T); setprecision(BigFloat, 2p + 200) do
        Random.seed!(9); up(X) = Complex{BigFloat}.(X); rnd(m, n) = T.(sum(BigFloat.(randn(m, n)) .* big(2.0)^(-50k) for k in 0:(p ÷ 50))); crnd(m, n) = complex.(rnd(m, n), rnd(m, n))
        for (m, cs) in ((61, 1:8), (64, 9:16), (100, 17:21), (20, 17:24), (9, 9:9))          # a panel by one task and by several: the same bits
            A = crnd(m, last(cs)); m == 61 && (A[:, 3] .= 0); m == 100 && (A[40, 18] = A[90, 18] = 9)
            r = map((1, 2, 3, 5)) do nt; L = HP._lanes(A); ip = collect(1:last(cs)); info = HP._l_panel!(L, cs, ip, nt); (HP._unlanes!(copy(A), L), ip, info); end
            @test all(x -> x[1] == r[1][1] && x[2:3] == r[1][2:3], r); @test r[1][3] == (m == 61 ? 3 : 0)
        end
        n = 72; A = crnd(n, n); B = crnd(n, 37); L = HP._lanes(A); u = Float64(big(2.0)^-p)
        for (f, M) in ((HP._l_lower!, tril(up(A), -1) + I), (HP._l_upper!, triu(up(A)) + 9I)), par in (false, true)     # columns apart or not
            f === HP._l_upper! && (L = HP._lanes(A + 9I)); X = HP._lanes(B); f(X, L, 1:n, 1:37, par); Y = up(HP._unlanes!(copy(B), X))
            @test all(abs.(M * Y - up(B)) .<= 100n * u * (abs.(M) * abs.(Y)))
        end
    end
end
