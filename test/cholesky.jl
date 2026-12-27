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
        # ported from the old private version (runtests.jl:76-78): packed and dense give the same bits; nothing left to do
        Lf = fresh(A); chol_lower_ozaki!(Lf; nb=64, split=m)
        @test all(Q[i, j] == Lf[i, j] for j in 1:M for i in j:M)
        @test chol_lower_ozaki!(fresh(Pf); done=M)
        Lm = fresh(A[1:m, 1:m]); chol_lower_ozaki!(Lm; nb=64)
        C = fresh(A); C[M, M] = -one(BigFloat); copy_leading!(C, Lm)
        @test !chol_lower_ozaki!(C; nb=64, done=m)
    end
end

function own_digits(A; ifma=false)
    HP._WIDE[] = false
    try L = fresh(A); @test chol_lower_crt_left!(L; nb=64, ifma, sme=false); return tril!(L) finally HP._WIDE[] = true end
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
                Lo = own_digits(A); @test own_digits(A; ifma=true) == Lo     # both paths: the same sums, rounded once
                @test rel(L3) <= rel(Lo) + 1e-94 && maximum(abs(L3[i, j] - L2[i, j]) / sqrt(A[i, i]) for j in 1:M for i in j:M) <= 1e-94
                old = HP._IFMA_KMAX[]
                try
                    HP._IFMA_KMAX[] = 100                          # reductions in the middle of the sums: exact, same result
                    L4 = fresh(A); @test chol_lower_crt_left!(L4; nb=64, ifma=true); tril!(L4)
                    @test L4 == L3 && own_digits(A; ifma=true) == Lo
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
        big_(x) = sum(BigFloat, x._limbs)                    # the reference in 512 bits: `chol_lower!` in Float64x4 is less accurate
        L1 = setprecision(() -> (B = big_.(A); @test chol_lower!(B); B), BigFloat, 512)
        rel(L) = setprecision(() -> maximum(Float64(abs(big_(L[i, j]) - L1[i, j]) / sqrt(big_(A[i, i]) * big_(A[j, j]))) for j in 1:M for i in j:M), BigFloat, 512)
        Lr = fresh(A); @test chol_lower_ozaki!(Lr; nb=64); tril!(Lr)
        L2 = fresh(A); @test chol_lower_crt_left!(L2; nb=64, ifma=false); tril!(L2)
        @test rel(L2) <= 4 * rel(Lr) + 1e-60
        if has_ifma()
            L3 = fresh(A); @test chol_lower_crt_left!(L3; nb=64, ifma=true); tril!(L3)
            @test rel(L3) <= 4 * rel(Lr) + 1e-60
            @test own_digits(A; ifma=true) == own_digits(A)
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
