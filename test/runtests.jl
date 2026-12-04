using Test
using HighPrecisionLinearAlgebra
using LinearAlgebra
using MultiFloats
using Random
using Serialization
using GenericLinearAlgebra

const HP = HighPrecisionLinearAlgebra
Random.seed!(1)
fro(X) = sqrt(sum(x -> Float64(x)^2, X))

@testset "Cholesky and triangular solves (Float64x4, BigFloat)" begin
    for (U, M, tol) in ((Float64x4, 200, 1e-60), (BigFloat, 200, 1e-120))
        U === BigFloat && setprecision(BigFloat, 424)
        X = U.(randn(M, M)) ./ M; S = X'X + I; H = U.(randn(M, M)); H = H + H'
        L1 = fresh(S); @test chol_lower!(L1); tril!(L1)
        L3 = fresh(S); @test chol_lower_persist!(L3); tril!(L3)
        @test L3 == L1
        nblas = BLAS.get_num_threads()
        L2 = fresh(S); @test chol_lower_ozaki!(L2; nb=64); tril!(L2)
        @test BLAS.get_num_threads() == nblas
        @test maximum(abs, L1 - L2) <= tol * maximum(abs, L1)
        L4 = fresh(S); @test chol_lower_ozaki!(L4; nb=128, leaf=8, ozmin=8); tril!(L4)
        @test maximum(abs, L1 - L4) <= tol * maximum(abs, L1)
        @test !chol_lower_ozaki!(fresh(H)) && !chol_lower_persist!(fresh(H))
        Y1 = fresh(H); ltri_solve!(Y1, L1); Y2 = fresh(H); trsm_lower_ozaki!(Y2, L2; leaf=16)
        @test maximum(abs, Y1 - Y2) <= tol * maximum(abs, Y1)
        b = U.(randn(M)); x = fresh(b); llt_solve!(x, L1)
        @test maximum(abs, S * x - b) <= 1e3 * tol * maximum(abs, b) * M
        y = similar(b); symv!(y, H, b)
        @test maximum(abs, y - H * b) <= 10 * tol * maximum(abs, H * b) * M
    end
end

@testset "Ozaki scheme II: Cholesky, digits and reconstruction" begin
    setprecision(BigFloat, 320) do
        M = 260
        X = BigFloat.(randn(M, M)) ./ M; S = fresh(X'X + I)
        L1 = fresh(S); chol_lower!(L1); tril!(L1)
        for nb in (64, 128)
            Lc = fresh(S); @test chol_lower_ozaki!(Lc; nb=nb); tril!(Lc)
            @test maximum(abs, Lc - L1) <= 1e-94 * maximum(abs, L1)
            Lw = fresh(S); chol_lower_ozaki!(Lw; nb=nb, wc=32); tril!(Lw)
            @test Lw == Lc                                         # exact integer sums: independent of wc
        end
        Lp = fresh(SymPacked(S)); chol_lower_ozaki!(Lp); Ld = fresh(S); chol_lower_ozaki!(Ld)
        @test all(Ld[i, j] == Lp[i, j] for j in 1:M for i in j:M)
        cp = HP._CrtParams(320, 128); tmp = HP._CrtTmp(cp, 320); nm = length(cp.p)
        @test prod(BigInt.(cp.p)) > 4 * 128 * big(2)^(2cp.B)
        @test 128 * ((maximum(cp.p) - 1) / 2)^2 < 2.0^53
        for trial in 1:300
            Z = rand(-(big(2)^(2cp.B + 7) - 1):(big(2)^(2cp.B + 7) - 1)) >> rand(0:650)
            trial % 7 == 0 && (Z = big(0)); trial % 11 == 0 && (Z = big(-1))
            for m in 1:nm; tmp.zb[1, m] = Float64(mod(Z, Int(cp.p[m])) - rand(0:3) * Int(cp.p[m])); end
            x0 = BigFloat(rand()); A = fill(x0 + 0, 1, 1); ei, fj = rand(-40:40), rand(-40:40)
            HP._crt_sub_block!(A, 0, 1, 1, [ei], fj, cp, tmp)
            ref = setprecision(() -> x0 - BigFloat(Z) * BigFloat(2)^(ei + fj - 2cp.B), BigFloat, 4000)
            @test abs(A[1, 1] - ref) <= 2eps(BigFloat(abs(ref); precision=320))
        end
    end
    for bits in (320, 424, 200)                                    # digits read directly from the MPFR mantissa
        setprecision(BigFloat, bits) do
            cp = HP._CrtParams(bits, 256); pcs = zeros(cp.nin); ok = true
            for trial in 1:1000
                e = rand(-60:60); x = BigFloat(rand() * (rand(Bool) ? 1 : -1)) * BigFloat(2)^(e - rand(0:300))
                trial % 13 == 0 && (x = BigFloat(0))
                trial % 17 == 0 && (x = prevfloat(BigFloat(2)^e))
                sg = HP._crt_pieces!(pcs, x, cp.B, e, cp.nin)
                N = sum(BigInt(pcs[q]) << (16(q - 1)) for q in 1:cp.nin)
                ok &= abs(BigFloat(N; precision=4000) - BigFloat(abs(x) * BigFloat(2)^(cp.B - e); precision=4000)) <= 0.5 && (x == 0 || sg == sign(x))
            end
            @test ok
        end
    end
    for (bits, K) in ((320, 128), (424, 256), (424, 100), (256, 64))   # nq mod 4 = 0, 1, 2, 3
        setprecision(BigFloat, bits) do
            cp = HP._CrtParams(bits, K); tmp = HP._CrtTmp(cp, bits); nm = length(cp.p); N = 64
            Zs = [rand(-(big(2)^(2cp.B + 7) - 1):(big(2)^(2cp.B + 7) - 1)) >> rand(0:2cp.B) for _ in 1:N]
            Zs[5] = 0; Zs[6] = -1; Zs[7] = 1
            for r in 1:N, m in 1:nm; tmp.zb[r, m] = Float64(mod(Zs[r], Int(cp.p[m])) + rand(-3:3) * Int(cp.p[m])); end
            e = rand(-40:40, N); e[9] = typemin(Int); fj = rand(-40:40)
            x0 = [BigFloat(rand()) for _ in 1:N]; A = reshape(x0 .+ 0, N, 1)
            HP._crt_sub_block!(A, 0, 1, N, e, fj, cp, tmp)
            ok = true
            for r in 1:N
                ref = e[r] == typemin(Int) ? x0[r] : setprecision(() -> x0[r] - BigFloat(Zs[r]) * BigFloat(2)^(e[r] + fj - 2cp.B), BigFloat, 4000)
                ok &= abs(A[r, 1] - ref) <= 2eps(BigFloat(abs(ref); precision=bits))
            end
            @test ok
        end
    end
end

@testset "Cholesky restart (done, split, copy_leading!)" begin
    setprecision(BigFloat, 256) do
        M = 260; m = 150
        X = BigFloat.(randn(M, M)) ./ M; A = fresh(X'X + I)
        for nb in (64, 128)
            Lf = fresh(A); @test chol_lower_ozaki!(Lf; split=m, nb)
            L0 = fresh(A); @test chol_lower_ozaki!(L0; nb)
            Lm = fresh(A[1:m, 1:m]); @test chol_lower_ozaki!(Lm; nb)
            B = fresh(A); copy_leading!(B, Lm); @test chol_lower_ozaki!(B; done=m, nb)
            @test all(B[i, j] == Lf[i, j] for j in 1:M for i in j:M)
            @test maximum(abs(B[i, j] - L0[i, j]) for j in 1:M for i in j:M) <= 1e-70
        end
        P = SymPacked(A); Pm = SymPacked(A[1:m, 1:m]); @test chol_lower_ozaki!(Pm; nb=64)
        Pf = fresh(P); @test chol_lower_ozaki!(Pf; nb=64, split=m)
        Q = fresh(P); copy_leading!(Q, Pm); @test chol_lower_ozaki!(Q; nb=64, done=m)
        @test all(Q[i, j] == Pf[i, j] for j in 1:M for i in j:M)
        Lm = fresh(A[1:m, 1:m]); chol_lower_ozaki!(Lm; nb=64)
        C = fresh(A); C[M, M] = -one(BigFloat); copy_leading!(C, Lm)
        @test !chol_lower_ozaki!(C; nb=64, done=m)
    end
end

@testset "SymPacked" begin
    setprecision(BigFloat, 320) do
        M = 150
        X = BigFloat.(randn(M, M)) ./ M; S = fresh(X'X + I); H = BigFloat.(randn(M, M)) ./ 10; H = fresh(H + H')
        Sp = SymPacked(S); Hp = SymPacked(H)
        @test Matrix(Sp) == S && Sp[3, 7] == S[3, 7] && size(Sp) == (M, M)
        @test sizeof(Sp.buf) < Base.summarysize(S) / 2.5
        for f in (chol_lower!, chol_lower_persist!, A -> chol_lower_ozaki!(A; nb=64))
            L = fresh(S); f(L); Lp = fresh(Sp); f(Lp)
            @test all(L[i, j] == Lp[i, j] for j in 1:M for i in j:M)
        end
        L = fresh(S); chol_lower!(L); Lp = fresh(Sp); chol_lower!(Lp)
        b = BigFloat.(randn(M))
        @test llt_solve!(fresh(b), L) == llt_solve!(fresh(b), Lp)
        @test lt_solve!(fresh(b), L) == lt_solve!(fresh(b), Lp)
        @test symv!(similar(b), H, b) == symv!(similar(b), Hp, b)
        E1 = eigen(Symmetric(Float64.(H)), Symmetric(Float64.(S))).values[1]; σ = BigFloat(E1 - 1e-3)
        @test lowest_eig_si(H, S, σ)[1] == lowest_eig_si(Hp, Sp, σ)[1]
        io = IOBuffer(); serialize(io, Sp); seekstart(io); Sq = deserialize(io)
        @test Sq == Sp
        Sq[2, 1] = 5; @test Sp[2, 1] == S[2, 1] && Sq[1, 2] == 5
        Sc = copy(Sp); D = diagonal_scale!(fresh(Hp), Sc)
        @test Sc[5, 3] == D[5] * S[5, 3] * D[3]
    end
    setprecision(BigFloat, 576) do                                # sign and exponent word: special values, aliasing
        @test sympacked_elbytes(576) == 80 && sympacked_elbytes(320) == 48
        P = SymPacked(4)
        @test all(iszero(P[i, j]) && !signbit(P[i, j]) for j in 1:4 for i in j:4)
        for v in (BigFloat(-0.0), BigFloat(NaN), BigFloat(Inf), BigFloat(-Inf), BigFloat(1) / 3, -BigFloat(2)^-100000, BigFloat(7)^5000)
            P[2, 1] = v; w = P[2, 1]
            @test isequal(w, v) && signbit(w) == signbit(v)
        end
        a = BigFloat(5) / 7; y = BigFloat(3) / 11
        P[2, 2] = a; x = HP._el(P, 2, 2)
        z = copy(a); mpfr_fma!(z, z, y, z)
        mpfr_fma!(x, x, y, x); @test P[2, 2] == z
        mpfr_div!(x, x, x); @test P[2, 2] == 1
        @test_throws OverflowError (P[3, 3] = BigFloat(2)^(big(2)^61 + 5))
    end
end

@testset "PackedMatrix and allocation-free MPFR operations" begin
    setprecision(BigFloat, 320) do
        A = PackedMatrix(5, 3)
        @test size(A) == (5, 3) && A[4, 2] == 0
        for j in 1:3, i in 1:5; A[i, j] = BigFloat(i) / (j + 6); end
        B = copy(A); B[1, 1] = 7
        @test A[1, 1] == BigFloat(1) / 7 && B[1, 1] == 7 && B[5, 3] == A[5, 3]
        x = BigFloat(3) / 11; z = BigFloat(); w = BigFloat()
        g() = GC.@preserve A x z begin
            pz = mpfr_ptr(z)
            for j in 1:3, i in 1:5; mpfr_mul!(pz, HP._el(A, i, j), mpfr_ptr(x)); end
        end
        g(); @test @allocated(g()) == 0
        @test z == A[5, 3] * x
        y = BigFloat(5) / 11
        f() = (for _ in 1:100; mpfr_mul!(z, x, y); mpfr_add!(z, z, x); mpfr_powi!(z, x, 13, w); end)
        f(); @test @allocated(f()) == 0
        mpfr_powi!(z, x, 23, w); @test abs(z - x^23) <= 30eps(BigFloat) * x^23
    end
end

@testset "release_task_refs" begin
    function grab()
        X = zeros(UInt8, 200_000_000)
        Threads.@threads :static for t in 1:Threads.nthreads(); X[t] = 1; end
        nothing
    end
    grab(); release_task_refs(); GC.gc(); GC.gc()
    @test Base.gc_live_bytes() < 150_000_000
end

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
        end
    end
end

@testset "eigen_mt and eigen_proj" begin
    A = Float64x4.(randn(80, 80)); A = A + A'
    @test eigen_mt(Symmetric(A)).values == eigen(Symmetric(A)).values
    for uplo in (:U, :L)
        B = BigFloat.(randn(60, 60)); A = Symmetric(B + B', uplo); Y = BigFloat.(randn(60, 2))
        e = eigen_mt(A); r = eigen_proj(A, Y)
        @test r.values == e.values
        @test maximum(abs.(r.P .- e.vectors' * Y)) < 1e-60
    end
    X = BigFloat.(randn(30, 5)); Hs = BigFloat.(randn(30, 30)); Hs = Hs + Hs'
    @test xtHx_mt(X, Hs) == X' * Hs * X
end

@testset "matrix products (Ozaki scheme)" begin
    for bits in (256, 1024), (M, K, N) in ((50, 40, 30), (150, 200, 130))
        setprecision(BigFloat, bits) do
            A = (rand(BigFloat, M, K) .- 0.5) .* BigFloat(2) .^ rand(-30:30, M)
            B = (rand(BigFloat, K, N) .- 0.5) .* BigFloat(2) .^ rand(-30:30, N)'
            C0 = [BigFloat(rand()) for _ in 1:M, _ in 1:N]
            for sub in (false, true)
                R = setprecision(bits + 200) do; sub ? big.(C0) .- big.(A) * big.(B) : big.(C0) .+ big.(A) * big.(B); end
                C = fresh(C0); gemm_ozaki!(C, A, B; sub)
                @test all(abs(C[i, j] - R[i, j]) <= 2.0^(-bits + 1) * (abs(R[i, j]) + maximum(abs, A[i, :]) * maximum(abs, B[:, j])) for i in 1:M, j in 1:N)
                C2 = fresh(C0); gemm_mt!(C2, A, B; sub)
                @test maximum(abs, C2 - R) <= 2.0^(-bits) * K * maximum(abs, R)
            end
        end
    end
    for T in (Float64x2, Float64x4)
        A = T.(randn(120, 90)); B = T.(randn(90, 70)); C = T.(randn(120, 70))
        R = setprecision(400) do; big.(C) .+ big.(A) * big.(B); end
        gemm_ozaki!(C, A, B)
        @test maximum(abs.(big.(C) - R)) <= 100 * eps(T) * maximum(abs.(R))
    end
end

@testset "LU and QR" begin
    for T in (BigFloat, Float64x4)
        T === BigFloat && setprecision(BigFloat, 320)
        n = 200
        A0 = T === BigFloat ? rand(BigFloat, n, n) .- 0.5 : T.(randn(n, n))
        F = fresh(A0); ipiv, info = lu_ozaki!(F)
        @test info == 0 && ipiv == lu(A0).ipiv
        p = collect(1:n); for j in 1:n; p[j], p[ipiv[j]] = p[ipiv[j]], p[j]; end
        @test fro(A0[p, :] - Matrix(UnitLowerTriangular(F)) * Matrix(UpperTriangular(F))) <= 100n * eps(T) * fro(A0)
        b = A0[:, 1] .+ 1; x = lu_solve!(fresh(b), F, ipiv)
        @test fro(A0 * x - b) <= 1e4 * eps(T) * fro(b)
        for (m, k) in ((n, n), (250, 120))
            A1 = A0[1:min(m, n), 1:k]; m > n && (A1 = vcat(A1, A0[1:m-n, 1:k]))
            G = fresh(A1); Tm = qr_ozaki!(G)
            Q = qr_Q(G, Tm); R = triu(G[1:k, :])
            @test fro(A1 - Q * R) <= 100k * eps(T) * fro(A1)
            @test fro(Q' * Q - I) <= 100k * eps(T)
            @test maximum(abs, abs.(qr(A1).R) - abs.(R)) <= 1e3 * eps(T) * fro(A1)
        end
    end
    setprecision(BigFloat, 320)
    S = rand(BigFloat, 5, 5) .- 0.5; S[:, 3] .= 0
    @test lu_ozaki!(fresh(S))[2] == 3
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
        # Float64x4, eigenvalues from 1 down to 1e-40: S must be symmetrized or X loses orthogonality and oscillates
        Q = Float64x4.(orth(n)); Q = Float64x4.(BigFloat.(qr_Q(Q, qr_ozaki!(Q))))
        H = Q * Diagonal(Float64x4.(s0)) * Q'; H = (H + H') / 2
        λ, X, info = eigen_refine(H)
        ux = Float64(eps(Float64x4))
        @test info.iters <= 8 && fro(X' * X - I) <= 1e3 * ux && fro(H * X - X * Diagonal(λ)) <= 1e3 * ux * fro(H)
    end
end

@testset "SymPacked on disk (spill!, SymPacked(M; dir))" begin
    setprecision(BigFloat, 320) do
        M = 120
        A = BigFloat[1 / (i + j - 1) + (i == j ? 1 : 0) for i in 1:M, j in 1:M]
        P = SymPacked(A); Q = spill!(copy(P), tempdir())
        @test !spilled(P) && spilled(Q) && !spilled(copy(Q))
        @test all(P[i, j] == Q[i, j] for j in 1:M for i in j:M)
        x = BigFloat[sin(k) for k in 1:M]
        @test symv!(similar(x), P, x) == symv!(similar(x), Q, x)
        L1 = copy(P); chol_lower_ozaki!(L1); release_pages!(Q); chol_lower_ozaki!(Q)
        @test all(L1[i, j] == Q[i, j] for j in 1:M for i in j:M)
        R = SymPacked(M; dir=tempdir()); @test spilled(R) && iszero(R[3, 2])
        copyto!(R, P); release_pages!(R); @test all(R[i, j] == P[i, j] for j in 1:M for i in j:M)
        E = SymPacked(M; precision=320); copyto!(E, R); @test all(E[i, j] == P[i, j] for j in 1:M for i in j:M)
        io = IOBuffer(); serialize(io, R); seekstart(io); Rs = deserialize(io)
        @test !spilled(Rs) && Rs.buf == P.buf
        Sm = SymPacked(Matrix{BigFloat}(I, M, M))
        E0 = lowest_eig_si(P, Sm, big"0.5")[1]
        @test E0 == lowest_eig_si(spill!(copy(P), tempdir()), spill!(copy(Sm), tempdir()), big"0.5")[1]
        @test E0 == lowest_eig_si(spill!(copy(P), tempdir(); evict=true), spill!(copy(Sm), tempdir(); evict=true), big"0.5")[1]
        Qe = spill!(copy(P), tempdir(); evict=true)
        @test Qe.evict && symv!(similar(x), P, x) == symv!(similar(x), Qe, x) == symv!(similar(x), Qe, x)
    end
    setprecision(BigFloat, 576) do                                # reading storage with whole MPFR structs per element
        M = 9; A = SymPacked(M)
        for j in 1:M, i in j:M; A[i, j] = (i + j) % 3 == 0 ? BigFloat(0) : BigFloat(sin(i - 2j)) / (i + j); end
        nl = A.stride - 1; old = zeros(UInt64, (4 + nl) * (M * (M + 1) ÷ 2))
        GC.@preserve old for k in 0:M*(M+1)÷2-1
            po = pointer(old) + 8 * (4 + nl) * k; s, ex = HP._dec(A.buf[A.stride*k+1])
            unsafe_store!(Ptr{Clong}(po), 576); unsafe_store!(Ptr{Cint}(po + 8), s); unsafe_store!(Ptr{Clong}(po + 16), ex)
            unsafe_store!(Ptr{Ptr{UInt64}}(po + 24), Ptr{UInt64}(po + 32))
            for l in 1:nl; unsafe_store!(Ptr{UInt64}(po + 32), A.buf[A.stride*k+1+l], l); end
        end
        io = IOBuffer(); serialize(io, SymPacked(M, 576, 4 + nl, old)); seekstart(io); B = deserialize(io)
        @test B.stride == A.stride && B.buf == A.buf
    end
end

@testset "read-ahead of matrices on disk" begin
    setprecision(BigFloat, 320) do
        M = 300
        H = SymPacked(M; precision=320); S = SymPacked(M; precision=320)
        for j in 1:M, i in j:M
            H[i, j] = BigFloat(cos(i + 2j)) / M + (i == j ? i : 0)
            S[i, j] = BigFloat(sin(i + 3j)) / M + (i == j ? 2 : 0)
        end
        L = copy(S); @test chol_lower_ozaki!(L)
        x = BigFloat[sin(k) for k in 1:M]
        old = HP._PF_BYTES[]
        try
            for bytes in (old, 8 * 1024)                          # one block, and dozens of blocks
                HP._PF_BYTES[] = bytes
                He = spill!(copy(H), tempdir(); evict=true); Se = spill!(copy(S), tempdir(); evict=true)
                Le = spill!(copy(L), tempdir(); evict=true)
                @test symv!(similar(x), Se, x) == symv!(similar(x), S, x)
                @test llt_solve!(fresh(x), Le) == llt_solve!(fresh(x), L)
                @test lt_solve!(fresh(x), Le) == lt_solve!(fresh(x), L)
                σ = big"-0.25"
                A = shifted_lower!(SymPacked(M; precision=320), H, S, σ)
                Ae = spill!(copy(L), tempdir(); evict=true)      # old contents are discarded and overwritten
                shifted_lower!(Ae, He, Se, σ)
                @test all(A[i, j] == Ae[i, j] for j in 1:M for i in j:M)
                evict!(Ae); @test all(A[i, j] == Ae[i, j] for j in 1:M for i in j:M)
            end
        finally
            HP._PF_BYTES[] = old
        end
    end
end

@testset "out-of-core Cholesky" begin
    setprecision(BigFloat, 320) do
        M = 600; nb = 64
        A = SymPacked(M; precision=320)
        for j in 1:M, i in j:M; A[i, j] = i == j ? BigFloat(2) + sin(BigFloat(i)) / 3 : BigFloat(sin(i + 3j)) / M; end
        L1 = copy(A); @test chol_lower_ozaki!(L1; nb=nb)
        elb = 8A.stride
        # budgets: smallest wide panels (nb columns), a few panels, everything; M is not a multiple of nb
        for (budget, evict, private) in ((1.0, :cache, true), (8 * M * nb * elb, :rss, true), (8 * M * nb * elb, :cache, true),
                                         (1e12, :cache, true), (1.0, :cache, false), (8 * M * nb * elb, :rss, false))
            D = spill!(copy(A), tempdir()); evict!(D)
            @test chol_lower_ozaki_ooc!(D; budget=budget, nb=nb, evict=evict, private=private)
            @test all(L1[i, j] == D[i, j] for j in 1:M for i in j:M)
        end
        R = copy(A); @test chol_lower_ozaki_ooc!(R; budget=8 * M * nb * elb, nb=nb)   # a matrix in RAM
        @test all(L1[i, j] == R[i, j] for j in 1:M for i in j:M)
        B = copy(A); B[400, 400] = -1                                               # not positive definite
        @test !chol_lower_ozaki!(copy(B); nb=nb)
        Bs = spill!(copy(B), tempdir()); @test !chol_lower_ozaki_ooc!(Bs; budget=8 * M * nb * elb, nb=nb)
        Bs[1, 1] = BigFloat(7); evict!(Bs); @test Bs[1, 1] == 7                     # the mapping is shared again
    end
end

@testset "left-looking residue Cholesky (dgemm and IFMA)" begin
    setprecision(BigFloat, 320) do
        M = 300; X = BigFloat.(randn(M, M)) ./ M; S = X'X + I
        d = [BigFloat(2)^rand(-30:30) for _ in 1:M]; Sd = [S[i, j] * d[i] * d[j] for i in 1:M, j in 1:M]   # graded rows
        for A in (S, Sd)
            L1 = fresh(A); @test chol_lower!(L1); tril!(L1)
            rel(L) = maximum(abs(L[i, j] - L1[i, j]) / sqrt(A[i, i] * A[j, j]) for j in 1:M for i in j:M)
            Lr = fresh(A); @test chol_lower_ozaki!(Lr; nb=64); tril!(Lr)
            L2 = fresh(A); @test chol_lower_crt_left!(L2; nb=64, ifma=false); tril!(L2)
            @test rel(L2) <= 4 * rel(Lr) + 1e-94                   # same accuracy as the right-looking Ozaki scheme II
            Lp = SymPacked(A); @test chol_lower_crt_left!(Lp; nb=64, ifma=false)
            @test all(Lp[i, j] == L2[i, j] for j in 1:M for i in j:M)
            if has_ifma()
                L3 = fresh(A); @test chol_lower_crt_left!(L3; nb=64, ifma=true); tril!(L3)
                @test rel(L3) <= 4 * rel(Lr) + 1e-94
                @test L3 == L2                                     # both paths: the same sums, rounded once
                old = HP._IFMA_KMAX[]
                try
                    HP._IFMA_KMAX[] = 100                          # reductions in the middle of the sums: exact, same result
                    L4 = fresh(A); @test chol_lower_crt_left!(L4; nb=64, ifma=true); tril!(L4)
                    @test L4 == L3
                finally
                    HP._IFMA_KMAX[] = old
                end
            else
                @test_throws ArgumentError chol_lower_crt_left!(fresh(A); ifma=true)
            end
        end
        H2 = BigFloat.(randn(M, M)); H2 = H2 + H2'
        @test !chol_lower_crt_left!(fresh(H2); nb=64, ifma=false)
        @test !has_ifma() || !chol_lower_crt_left!(fresh(H2); nb=64, ifma=true)
    end
end

@testset "left-looking residue Cholesky (Float64x4)" begin
    M = 300; X = Float64x4.(randn(M, M)) ./ M; S = X'X + I
    d = [Float64x4(2.0^rand(-30:30)) for _ in 1:M]; Sd = [S[i, j] * d[i] * d[j] for i in 1:M, j in 1:M]
    for A in (S, Sd)
        L1 = fresh(A); @test chol_lower!(L1); tril!(L1)
        rel(L) = maximum(Float64(abs(L[i, j] - L1[i, j]) / sqrt(A[i, i] * A[j, j])) for j in 1:M for i in j:M)
        Lr = fresh(A); @test chol_lower_ozaki!(Lr; nb=64); tril!(Lr)
        L2 = fresh(A); @test chol_lower_crt_left!(L2; nb=64, ifma=false); tril!(L2)
        @test rel(L2) <= 4 * rel(Lr) + 1e-60
        if has_ifma()
            L3 = fresh(A); @test chol_lower_crt_left!(L3; nb=64, ifma=true); tril!(L3)
            @test rel(L3) <= 4 * rel(Lr) + 1e-60
            @test L3 == L2
        end
    end
    H2 = Float64x4.(randn(M, M)); H2 = H2 + H2'
    @test !chol_lower_crt_left!(fresh(H2); nb=64, ifma=false)
    @test !has_ifma() || !chol_lower_crt_left!(fresh(H2); nb=64, ifma=true)
end

@testset "left-looking residue Cholesky: restart (done)" begin
    setprecision(BigFloat, 320) do
        M = 260; m = 150                                   # m is not a multiple of 16 or of nb
        for U in (BigFloat, Float64x4), ifma in (has_ifma() ? (false, true) : (false,))
            X = U.(randn(M, M)) ./ M; A = fresh(X'X + I); tol = U === BigFloat ? 1e-94 : 1e-60
            L0 = fresh(A); @test chol_lower_crt_left!(L0; nb=64, ifma)
            Lm = fresh(A[1:m, 1:m]); @test chol_lower_crt_left!(Lm; nb=64, ifma)
            B = fresh(A); copy_leading!(B, Lm); @test chol_lower_crt_left!(B; done=m, nb=64, ifma)
            @test all(B[i, j] == Lm[i, j] for j in 1:m for i in j:m)
            @test maximum(Float64(abs(B[i, j] - L0[i, j]) / sqrt(A[i, i] * A[j, j])) for j in 1:M for i in j:M) <= tol
            U === BigFloat || continue
            P = SymPacked(A); Pm = SymPacked(A[1:m, 1:m]); @test chol_lower_crt_left!(Pm; nb=64, ifma)
            copy_leading!(P, Pm); @test chol_lower_crt_left!(P; done=m, nb=64, ifma)
            @test maximum(Float64(abs(P[i, j] - L0[i, j])) for j in 1:M for i in j:M) <= tol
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

@testset "source layers" begin
    # Each source file may use only names defined in itself or in files included before it.
    src = joinpath(pkgdir(HighPrecisionLinearAlgebra), "src")
    files = [m.captures[1] for m in eachmatch(r"^include\(\"(.+)\"\)"m, read(joinpath(src, "HighPrecisionLinearAlgebra.jl"), String))]
    exprs = [Meta.parseall(read(joinpath(src, f), String); filename=f) for f in files]
    defname(e) = e isa Symbol ? e :
                 !(e isa Expr) ? nothing :
                 e.head in (:call, :where, :(::), :curly, :<:) ? defname(e.args[1]) : nothing
    function topdefs!(s, e)
        e isa Expr || return s
        if e.head in (:toplevel, :block); foreach(x -> topdefs!(s, x), e.args)
        elseif e.head === :macrocall; foreach(x -> topdefs!(s, x), e.args[2:end])
        elseif e.head in (:function, :(=)) && (n = defname(e.args[1])) isa Symbol && (e.head === :function || e.args[1] isa Expr); push!(s, n)
        elseif e.head === :struct; (n = defname(e.args[2])) isa Symbol && push!(s, n)
        elseif e.head === :const; topdefs!(s, e.args[1])
        elseif e.head === :(=) && e.args[1] isa Symbol; push!(s, e.args[1])
        end
        s
    end
    syms!(s, e) = (e isa Symbol ? push!(s, e) : e isa Expr && e.head !== :. && foreach(x -> syms!(s, x), e.args); s)
    owner = Dict{Symbol,Int}()
    for (i, e) in enumerate(exprs), n in topdefs!(Set{Symbol}(), e); get!(owner, n, i); end
    bad = String[]
    for (i, e) in enumerate(exprs), n in syms!(Set{Symbol}(), e)
        j = get(owner, n, 0)
        j > i && push!(bad, "$(files[i]) uses $n from $(files[j])")
    end
    isempty(bad) || foreach(println, bad)
    @test isempty(bad)
end
