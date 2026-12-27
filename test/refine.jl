@testset "lowest eigenpair by shifted inverse iteration" begin
    for U in (Float64x4, BigFloat)
        U === BigFloat && setprecision(BigFloat, 320)
        M = 200
        X = U.(randn(M, M)) ./ M; S = X'X + I; H = U.(randn(M, M)) ./ 10; H = H + H'
        L = fresh(S); chol_lower!(L); tril!(L)
        Y = fresh(H); ltri_solve!(Y, L); Z = permutedims(Y); ltri_solve!(Z, L)
        P64 = Float64.(Z); E1 = eigen(Symmetric((P64 + P64') / 2)).values[1]
        r = lowest_eig_si(H, S, U(E1) - U(1e-3); maxit=200)
        @test r !== nothing && r[4]
        E, x = r
        @test abs(Float64(E) - E1) < 1e-10
        @test maximum(abs, H * x - E * (S * x)) < 1e4 * eps(U) * M
        @test abs(dot(x, S * x) - 1) < 1e3 * eps(U)
        @test lowest_eig_si(H, S, U(E1) + U(1e-3)) === nothing
        for kw in ((; maxit=200), (; maxit=3, rounds=4))
            r0 = lowest_eig_si(H, S, U(E1) - U(1e-1); kw...)
            r1 = lowest_eig_si(H, S, U(E1) - U(1e-1); work=fresh(L), kw...)
            @test r0[1] == r1[1] && r0[2] == r1[2] && r0[3] == r1[3] && r0[5] == r1[5]
        end
    end
    let U = Float64x4, M = 60                                       # nearly degenerate E₂: the shift moves up by itself, also with a lift
        d = U[k == 1 ? 1 : k == 2 ? U(1) + U(1) / 1000 : U(k) for k in 1:M]
        Q = U.(randn(M, M)) ./ M + I; H = Q' * (d .* Q); S = Q'Q; H = (H + H') / 2; S = (S + S') / 2
        r = lowest_eig_si(H, S, U(0); maxit=400)
        @test r[4] && r[3] < 80 && abs(r[1] - 1) < 1e-55 && r[5] < r[1]                       # plain iteration: > 10⁴ steps
        q = lowest_eig_si(H, S, U(1) / 2; maxit=400, lift=(reshape(r[2], M, 1), U(10)))
        @test q[4] && abs(q[1] - d[2]) < 1e-55
    end
    setprecision(BigFloat, 320) do                                 # etol and prods
        M = 150
        X = BigFloat.(randn(M, M)) ./ M; S = SymPacked(X'X + I); H = BigFloat.(randn(M, M)) ./ 10; H = SymPacked(H + H')
        r0 = lowest_eig_si(H, S, BigFloat(-10); maxit=200)
        σ = r0[1] - BigFloat(1e-30)
        a = lowest_eig_si(H, S, σ)
        pr = Ref{Any}(nothing)
        b = lowest_eig_si(H, S, σ; prods=pr)
        @test a[1] == b[1] && a[2] == b[2] && a[3] == b[3]
        Hx, Sx = pr[]
        @test Hx == symv!(Vector{BigFloat}(undef, M), H, b[2])
        @test maximum(abs, Sx - symv!(Vector{BigFloat}(undef, M), S, b[2])) < 1e-90
        c = lowest_eig_si(H, S, σ; etol=BigFloat(1e-40), etol_dx=1e-33)
        @test c[4] && c[3] <= 3 && c[3] < a[3]
        @test abs(c[1] - a[1]) < 1e-80
        # ported from the old private version (runtests.jl:278-281): the residual after stopping on etol, and etol_dx = 0
        # (a strict test on the change of x) runs as far as the default stopping rule and gives the same result
        @test maximum(abs, Matrix(H) * c[2] - c[1] * (Matrix(S) * c[2])) < 1e-30
        d = lowest_eig_si(H, S, σ; etol=BigFloat(1e-40), etol_dx=0.0)
        @test d[1] == a[1] && d[3] == a[3]
    end
    setprecision(BigFloat, 256) do                                 # excited states (lift)
        M = 40
        Q = [sin(BigFloat(3i + 7j) / 5) for i in 1:M, j in 1:M]; S = Q'Q / M + I; S = (S + S') / 2
        R = [cos(BigFloat(i * j) / 3) + BigFloat(i == j ? i : 0) / 4 for i in 1:M, j in 1:M]; H = (R + R') / 2
        L = cholesky(Symmetric(S)).L; P = L \ (L \ H)'; ev = eigen_mt(Symmetric((P + P') / 2)).values
        for (Hm, Sm) in ((H, S), (SymPacked(H), SymPacked(S)))
            X = zeros(BigFloat, M, 0)
            for k in 1:4
                σ = ev[k] - (ev[k+1] - ev[k]) / 10
                r = lowest_eig_si(Hm, Sm, σ; lift=k == 1 ? nothing : (X, 3 * (σ - ev[1]) + 1))
                @test r !== nothing && abs(r[1] - ev[k]) < 1e-70 && r[4]
                X = hcat(X, r[2])
            end
            @test lowest_eig_si(Hm, Sm, (ev[2] + ev[3]) / 2) === nothing
            # ported from the old private version (runtests.jl:300-301): a shift below E₂ still gives E₃ when E₁ and E₂ are lifted
            σ = (ev[1] + ev[2]) / 2
            @test abs(lowest_eig_si(Hm, Sm, σ; lift=(X[:, 1:2], 3 * (σ - ev[1]) + 1))[1] - ev[3]) < 1e-70
        end
    end
end

@testset "eigen_mt and eigen_proj" begin
    A = Float64x4.(randn(80, 80)); A = A + A'
    # GenericLinearAlgebra's eigen multiplies by Symmetric matrices, which HPLA's mul! rounds in another order (as accurate):
    # bit-identical with LinearAlgebra's own products, close otherwise
    old = HP.set_matmul!(:generic)
    @test eigen_mt(Symmetric(A)).values == eigen(Symmetric(A)).values
    HP.set_matmul!(old)
    @test isapprox(eigen_mt(Symmetric(A)).values, eigen(Symmetric(A)).values; rtol=1e-55)
    for uplo in (:U, :L)
        B = BigFloat.(randn(60, 60)); A = Symmetric(B + B', uplo); Y = BigFloat.(randn(60, 2))
        e = eigen_mt(A); r = eigen_proj(A, Y)
        @test r.values == e.values
        @test maximum(abs.(r.P .- e.vectors' * Y)) < 1e-60
    end
    X = BigFloat.(randn(30, 5)); Hs = BigFloat.(randn(30, 30)); Hs = Hs + Hs'
    @test xtHx_mt(X, Hs) == X' * Hs * X
end

@testset "eigen_refine and svd_refine" begin
    setprecision(BigFloat, 320) do
        u = 2.0^-320
        orth(n) = (F = rand(BigFloat, n, n) .- 0.5; Tm = qr_ozaki!(F); qr_Q(F, Tm))
        A = rand(BigFloat, 120, 120) .- 0.5; A = (A + A') / 2
        λ, X, info = eigen_refine(A)
        @test fro(A * X - X * Diagonal(λ)) <= 1e3 * u * fro(A) && fro(X' * X - I) <= 1e4 * u && info.iters <= 4
        Y = rand(BigFloat, 120, 120) .- 0.5; B = Y * Y' / 120 + I
        λ, X, _ = eigen_refine(A, B)
        @test fro(A * X - B * X * Diagonal(λ)) <= 1e3 * u * fro(A) && fro(X' * B * X - I) <= 1e4 * u
        n = 60; Q = orth(n)                                        # eigenvalues 1e-30 and 1e-60 apart, and an exact double
        d = BigFloat.(collect(1:n)) ./ n
        d[2] = d[1] + big"1e-30"; d[3] = d[1] + big"2e-30"; d[11] = d[10] + big"1e-60"; d[21] = d[20]
        A = Q * Diagonal(d) * Q'; A = (A + A') / 2
        λ, X, info = eigen_refine(A)
        @test info.clusters > 0 && maximum(abs, λ - sort(d)) <= 1e3 * u
        @test fro(A * X - X * Diagonal(λ)) <= 1e3 * u * fro(A) && fro(X' * X - I) <= 1e4 * u
        A4 = Float64x4.(randn(80, 80)); A4 = (A4 + A4') / 2
        λ, X, _ = eigen_refine(A4)
        @test fro(A4 * X - X * Diagonal(λ)) <= 1e3 * eps(Float64x4) * fro(A4)
        for (m, k) in ((80, 80), (150, 60), (60, 150))
            A = rand(BigFloat, m, k) .- 0.5
            U, σ, V, _ = svd_refine(A)
            @test fro(A - U * Diagonal(σ) * V') <= 1e3 * u * fro(A)
            @test fro(U' * U - I) <= 1e4 * u && fro(V' * V - I) <= 1e4 * u && issorted(σ; rev=true)
        end
        n = 40; U0 = orth(n); V0 = orth(n)                         # singular values from 1 down to 1e-40
        s0 = BigFloat(10) .^ (-collect(0:n-1) .* (40 / (n - 1)))
        A = U0 * Diagonal(s0) * V0'
        U, σ, V, _ = svd_refine(A)
        @test maximum(abs.(σ - s0) ./ s0) <= 1e-50
        @test fro(A - U * Diagonal(σ) * V') <= 1e4 * u * fro(A)
        # Float64x4, eigenvalues from 1 down to 1e-40: S must be symmetrized or X loses orthogonality and oscillates.
        # Seeded here (alone the testset drew another Q). Both product methods: `mul_ozaki` takes the plain product
        # (`gemm_mt!`) for n = 40 with 4 threads; its rounding (u‖H‖) divided by gaps of 1e-40 left corrections of 1e-28
        # and orthogonality 4e7 u after 30 iterations before the final step of eigen_refine (T8, 2026-12-12).
        Random.seed!(8); Q = Float64x4.(orth(n)); Q = Float64x4.(BigFloat.(qr_Q(Q, qr_ozaki!(Q))))
        H = Q * Diagonal(Float64x4.(s0)) * Q'; H = (H + H') / 2
        ux = Float64(eps(Float64x4))
        for mm in (:ozaki, :naive)
            λ, X, info = try HP._MATMUL[] = mm; eigen_refine(H) finally HP._MATMUL[] = :auto end
            @test info.iters <= 8 && fro(X' * X - I) <= 1e3 * ux && fro(H * X - X * Diagonal(λ)) <= 1e3 * ux * fro(H)
        end
        # Float64x2, the same eigenvalues (below u‖H‖ from 1e−32 on): with plain products the 6th correction is noise of
        # 2e−4, which left orthogonality 3e24 u before eigen_refine re-orthogonalized after it (design/t1_eigen.md 19:58).
        for seed in (8, 1, 2)
            Random.seed!(seed); Q = Float64x2.(orth(n)); Q = Float64x2.(BigFloat.(qr_Q(Q, qr_ozaki!(Q))))
            H = Q * Diagonal(Float64x2.(s0)) * Q'; H = (H + H') / 2
            ux = Float64(eps(Float64x2))
            for mm in (:ozaki, :naive)
                λ, X, info = try HP._MATMUL[] = mm; eigen_refine(H) finally HP._MATMUL[] = :auto end
                @test info.iters <= 8 && fro(X' * X - I) <= 1e3 * ux && fro(H * X - X * Diagonal(λ)) <= 1e3 * ux * fro(H)
            end
        end
    end
end

@testset "inverse" begin
    for (U, n, tol) in ((BigFloat, 80, 1e-85), (Float64x4, 80, 1e-55))
        U === BigFloat && setprecision(BigFloat, 320)
        A = U.(randn(n, n)) + 4I
        X = inv_ozaki(A)
        @test fro(A * X - I) <= tol
        S = A' * A
        Xs = inv_ozaki(S; posdef=true)
        @test fro(S * Xs - I) <= 100tol
        @test fro(Xs - Xs') <= 100tol
    end
    setprecision(BigFloat, 320) do
        A = BigFloat.(randn(20, 20)); A[:, 3] .= 0
        @test_throws SingularException inv_ozaki(A)
        @test_throws PosDefException inv_ozaki(-Matrix{BigFloat}(I, 20, 20); posdef=true)
    end
end
