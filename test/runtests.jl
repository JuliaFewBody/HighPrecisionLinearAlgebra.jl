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
        # ported from the old private version (runtests.jl:76-78): packed and dense give the same bits; nothing left to do
        Lf = fresh(A); chol_lower_ozaki!(Lf; nb=64, split=m)
        @test all(Q[i, j] == Lf[i, j] for j in 1:M for i in j:M)
        @test chol_lower_ozaki!(fresh(Pf); done=M)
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
    GC.gc(); GC.gc(); before = Base.gc_live_bytes()
    grab(); release_task_refs(); GC.gc(); GC.gc()
    @test Base.gc_live_bytes() - before < 100_000_000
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

HP._WIDE_GEMM[] = false      # the dgemm path with its own rounding, which these paths share
@testset "matrix products: SME backend and Ozaki scheme I" begin
    # residue products on SME (if available) and Ozaki scheme I give the same integers as the dgemm residue scheme
    backends = has_sme() ? (:blas, :sme) : (:blas,)
    # sizes: tiny, partial panels, several column blocks in the SME pipeline (N = 200); 2200 bits: 16-bit pieces only
    for (T, bits) in ((Float64x2, 106), (Float64x3, 159), (Float64x4, 212), (BigFloat, 300), (BigFloat, 700), (BigFloat, 2200)),
        (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 129, 45), (40, 37, 200))
        setprecision(BigFloat, T === BigFloat ? bits : 256) do
            mk(m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
                                        T.(randn(m, n)) .+ T.(randn(m, n)) .* eps(Float64)
            A = mk(M, K); B = mk(K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)    # zero row and column
            C0 = HP._zeros_like(A, M, N)
            ref = gemm_ozaki!(fresh(C0), A, B; backend=:blas)
            refsub = gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub=true)
            R = setprecision(() -> big.(A) * big.(B), BigFloat, 2bits + 100)
            bnd = [BigFloat(2)^(-bits + 1) * (abs(R[i, j]) + maximum(abs, A[i, :]) * maximum(abs, B[:, j])) for i in 1:M, j in 1:N]
            @test all(abs.(big.(ref) - R) .<= bnd)
            for be in backends
                @test gemm_ozaki!(fresh(C0), A, B; backend=be) == ref
                @test gemm_ozaki!(fresh(C0), A, B; backend=be, sub=true) == refsub
                @test gemm_ozaki1!(fresh(C0), A, B; backend=be, exact=true) == ref
                C1 = gemm_ozaki1!(fresh(C0), A, B; backend=be)
                @test all(abs.(big.(C1) - R) .<= bnd)
                C2 = gemm_ozaki1!(fresh(C0), A, B; backend=be, sub=true)
                @test all(abs.(big.(C2) + R) .<= bnd)
            end
        end
    end
    if has_sme()                       # Ozaki I skips the products of zero slices (inputs with few bits): the same bits
        for U in (Float64x4, BigFloat)
            for (A, B) in ((U.(randn(70, 90)), U.(randn(90, 50))), (U.(rand(-5:5, 70, 90)), U.(randn(90, 50)) .+ U.(randn(90, 50)) ./ U(2)^60),
                           (zeros(U, 70, 90), U.(randn(90, 50))))
                C0 = U.(randn(70, 50))
                for sub in (false, true)
                    @test gemm_ozaki1!(fresh(C0), A, B; backend=:sme, exact=true, sub) == gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub)
                end
            end
        end
    end
    if has_sme()                       # A's residues made for blocks of rows (large M): the same bits as all at once
        for U in (Float64x2, BigFloat)
            A = U.(randn(150, 70)); B = U.(randn(70, 90)); C0 = U.(randn(150, 90))
            ref = gemm_ozaki!(fresh(C0), A, B; backend=:sme); refs = gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub=true)
            try
                for budget in (1, 70 * 70 * 2 * 4)                     # one panel of A per block; a few panels
                    HP._SME_A_BYTES[] = budget
                    @test gemm_ozaki!(fresh(C0), A, B; backend=:sme) == ref
                    @test gemm_ozaki!(fresh(C0), A, B; backend=:sme, sub=true) == refs
                end
            finally
                HP._SME_A_BYTES[] = 0
            end
        end
    end
    @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:nope)
    withenv("HPLA_SME" => "0") do
        @test !has_sme()
        @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:sme)
    end
end
HP._WIDE_GEMM[] = true

@testset "Ozaki II: primes chosen by the bits the inputs use" begin
    for U in (Float64x4, BigFloat)
        A1 = U.(randn(60, 80)); B1 = U.(randn(80, 40))                           # Float64 values: 53 bits
        A2 = U.(rand(-9:9, 60, 80)); B2 = U.(rand(-9:9, 80, 40))
        A3 = copy(A1); r = 53                                                        # all bits of the type used
        while r < HP._nbits(A1); A3 .+= U.(randn(60, 80)) .* U(2.0)^-r; r += 53; end
        nb = HP._nbits(A1)
        @test all(<(80), HP._input_bits(A1, B1, nb, 80))                            # fewer primes
        @test HP._input_bits(A2, B2, nb, 80) == (1, 1)
        @test HP._input_bits(A3, B1, nb, 80)[1] == nb                               # all bits used: unchanged
        @test HP._input_bits(A3, B1, nb, 80)[2] < 80                                # the other factor: fewer
        np(ib) = length(HP._crt_offsets(ib, 80; pbits=16)[1].p)
        @test np(HP._input_bits(A3, B1, nb, 80)) < np((nb, nb))                     # one factor with fewer bits: fewer primes
        @test np(HP._input_bits(A1, A3', nb, 80)) == np(HP._input_bits(A3, B1, nb, 80))
        for (A, B) in ((A1, B1), (A2, B2), (A3, B1), (A1, collect(A3')), (A2, collect(A3')), (zeros(U, 60, 80), B1)), sub in (false, true),
            be in (has_sme() ? (:sme, :blas) : (:blas,))
            C0 = U.(randn(size(A, 1), size(B, 2)))
            HP._DATA_BITS[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; sub, backend=be)
            HP._DATA_BITS[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; sub, backend=be)
            @test r1 == r0                                                           # exact inputs: the same bits
        end
    end
end

@testset "SME: MultiFloat residues from the limbs (_limb_res!) = digits + dgemm" begin
    if has_sme()
        fullx(U, m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        try
            for U in (Float64x2, Float64x3, Float64x4), (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 90, 50))
                for (A, B) in ((fullx(U, M, K), fullx(U, K, N)), (U.(rand(-9:9, M, K)), U.(rand(-9:9, K, N))),
                               (fullx(U, M, K) .* U(2.0)^-900, fullx(U, K, N) .* U(2.0)^700)), sub in (false, true)
                    M > 1 && (A[2, :] .= 0)
                    C0 = U.(randn(M, N))
                    HP._LIMB_RES[] = false; r0 = gemm_ozaki!(copy(C0), A, B; backend=:sme, sub)
                    HP._LIMB_RES[] = true;  r1 = gemm_ozaki!(copy(C0), A, B; backend=:sme, sub)
                    @test r1 == r0
                    HP._LIMB_RES[] = false; r2 = gemm_ozaki!(copy(C0), A, B; backend=:blas, sub)   # dgemm primes: 3 parts
                    HP._LIMB_RES[] = true;  r3 = gemm_ozaki!(copy(C0), A, B; backend=:blas, sub)
                    @test r3 == r2 == r0
                end
            end
        finally
            HP._LIMB_RES[] = true
        end
    end
end

@testset "SME residue scratch reused between calls (pool) changes nothing" begin
    if has_sme()
        fullx(U, m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        for U in (Float64x2, Float64x4)
            As = [fullx(U, m, k) for (m, k) in ((5, 7), (64, 64), (33, 90), (1, 1))]; Bs = [fullx(U, k, n) for (k, n) in ((7, 3), (64, 64), (90, 17), (1, 1))]
            ref = [gemm_ozaki!(zeros(U, size(A, 1), size(B, 2)), A, B; backend=:sme) for (A, B) in zip(As, Bs)]
            empty!(HP._SME_RT_POOL)                    # fresh scratch, then scratch left by other sizes and types
            fresh1 = [gemm_ozaki!(zeros(U, size(A, 1), size(B, 2)), A, B; backend=:sme) for (A, B) in zip(As, Bs)]
            Cs = [zeros(U, size(A, 1), size(B, 2)) for (A, B) in zip(As, Bs)]
            gemm_ozaki_batch!(Cs, As, Bs; backend=:sme)
            @test fresh1 == ref && Cs == ref
            @test length(HP._SME_RT_POOL) <= 4Threads.nthreads()
        end
    end
end

@testset "BigFloat limb prefetch changes nothing (scattered elements)" begin
    setprecision(BigFloat, 400) do
        mk(m, n) = [begin x = BigFloat(randn()); for r in 53:53:350; x += BigFloat(randn()) * BigFloat(2)^-r; end; x end for _ in 1:m, _ in 1:n]
        A = mk(40, 70); B = mk(70, 30); A[3, :] .= 0; A[5, 9] = BigFloat(2)^-300
        @test HP._prefetch_el(A[1, 1], HP._el_bytes(A[1, 1])) === nothing && HP._prefetch_el(1.0, HP._el_bytes(1.0)) === nothing
        for bk in (has_sme() ? (:sme, :blas) : (:blas,))
            @test gemm_ozaki!(zeros(BigFloat, 40, 30), A, B; backend=bk) == gemm_ozaki!(zeros(BigFloat, 40, 30), deepcopy(A), deepcopy(B); backend=bk)
        end
    end
end

@testset "reconstruction with wider digits (Cw, 17–32 bits) = 16-bit digits" begin
    try
        for bk in (has_sme() ? (:sme, :blas) : (:blas,)), (U, prec) in ((Float64x2, 0), (Float64x4, 0), (BigFloat, 212), (BigFloat, 400))
            setprecision(BigFloat, prec == 0 ? 256 : prec) do
                fullx(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
                cp = bk === :sme ? HP._crt_params(HP._nbits(zeros(U, 1, 1)), 90; pbits=16) : HP._crt_params(HP._nbits(zeros(U, 1, 1)), 90)
                @test cp.nqw > 0 && 17 <= cp.wbits <= 32 && cp.nqw < cp.nq
                for (M, K, N) in ((1, 1, 1), (33, 5, 17), (70, 90, 50)), sub in (false, true)
                    A = fullx(M, K); B = fullx(K, N); M > 1 && (A[2, :] .= 0); C0 = U.(randn(M, N))
                    HP._CRT32[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub)
                    HP._CRT32[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub)
                    HP._CRT_KERNEL[] = false; r2 = gemm_ozaki!(fresh(C0), A, B; backend=bk, sub); HP._CRT_KERNEL[] = true
                    @test r1 == r0 && r2 == r0
                end
            end
        end
    finally
        HP._CRT32[] = true; HP._CRT_KERNEL[] = true
    end
end

@testset "batched products (gemm_ozaki_batch!)" begin
    for U in (Float64x2, BigFloat), (M, K, N) in ((40, 30, 50), (100, 64, 16))
        As = [U.(randn(M, K)) for _ in 1:4]; Bs = [U.(randn(K, N)) for _ in 1:4]; C0 = [U.(randn(M, N)) for _ in 1:4]
        for sub in (false, true), be in (has_sme() ? (:auto, :blas) : (:auto,))
            ref = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[i]; sub, backend=be) for i in 1:4]
            @test gemm_ozaki_batch!(fresh.(C0), As, Bs; sub, backend=be) == ref           # independent B_i
            refB = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[2]; sub, backend=be) for i in 1:4]
            @test gemm_ozaki_batch!(fresh.(C0), As, Bs[2]; sub, backend=be) == refB       # shared B (stacked)
        end
    end
    for U in (Float64x4, BigFloat)                          # input bits differing between the products (common primes)
        full(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
        As = [U.(rand(-9:9, 40, 30)), U.(randn(40, 30)), full(40, 30), U.(randn(40, 30)), full(40, 30)]
        Bs = [full(30, 20), U.(randn(30, 20)), U.(rand(-9:9, 30, 20)), U.(rand(-9:9, 30, 20)), full(30, 20)]
        C0 = [U.(randn(40, 20)) for _ in 1:5]
        for sub in (false, true), idx in (1:5, 1:4, 2:4, [4, 2])
            HP._DATA_BITS[] = false
            ref = [gemm_ozaki!(fresh(C0[i]), As[i], Bs[i]; sub) for i in idx]
            HP._DATA_BITS[] = true
            R = gemm_ozaki_batch!(fresh.(C0[idx]), As[idx], Bs[idx]; sub)
            # with IFMA the bits of the inputs also choose the conversion of the numbers, so the last bits may differ
            @test R == ref || (has_ifma() && all(maximum(abs.(R[s] - ref[s])) <= 4 * eps(U) * (30 * maximum(abs, As[i]) * maximum(abs, Bs[i]) + 10) for (s, i) in enumerate(idx)))
        end
    end
    As = [Float64x2.(randn(m, 20)) for m in (10, 33)]; Bs = [Float64x2.(randn(20, n)) for n in (7, 40)]   # unequal sizes
    Cs = [zeros(Float64x2, 10, 7), zeros(Float64x2, 33, 40)]
    @test gemm_ozaki_batch!(deepcopy(Cs), As, Bs) == [gemm_ozaki!(copy(Cs[i]), As[i], Bs[i]) for i in 1:2]
    @test gemm_ozaki_batch!(Matrix{Float64x2}[], Matrix{Float64x2}[], Matrix{Float64x2}[]) == Matrix{Float64x2}[]
    @test_throws DimensionMismatch gemm_ozaki_batch!(Cs, As, reverse(Bs))
    @test_throws DimensionMismatch gemm_ozaki_batch!(Cs[1:1], As, Bs)
end

@testset "backend detection and the fallback path" begin
    f = cpu_features()
    @test f.sme == has_sme() && f.ifma == has_ifma() && f.neon == (Sys.ARCH === :aarch64)
    @test f.backend === (has_sme() ? :sme : has_ifma() ? :ifma : :blas)
    Sys.ARCH === :aarch64 && @test !f.ifma && !f.avx2
    # with SME and IFMA turned off, :auto falls back to the Float64 dgemm residue products (same result as backend=:blas)
    withenv("HPLA_SME" => "0", "HPLA_IFMA" => "0") do
        g = cpu_features()
        @test !g.sme && !g.ifma && g.backend === :blas
        A = Float64x2.(rand(30, 20) .- 0.5); B = Float64x2.(rand(20, 25) .- 0.5)
        C1 = gemm_ozaki!(zeros(Float64x2, 30, 25), A, B); C2 = gemm_ozaki!(zeros(Float64x2, 30, 25), A, B; backend=:blas)
        @test C1 == C2
        @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 30, 25), A, B; backend=:sme)
    end
end

HP._WIDE_GEMM[] = false      # the dgemm path with its own rounding, which the IFMA path shares
@testset "matrix products: IFMA backend (emulated off x86)" begin
    # the IFMA residue products give the same integers as the dgemm ones; off x86 the two instructions are emulated
    withenv("HPLA_IFMA_EMULATE" => "1") do
        if HP._ifma_ok()
            km = HP._IFMA_KMAX[]
            try
                for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300), (BigFloat, 1100)),
                    (M, K, N) in ((1, 1, 1), (33, 5, 17), (40, 150, 20)), kmax in (4096, 40)   # kmax: reductions inside K
                    HP._IFMA_KMAX[] = kmax
                    setprecision(BigFloat, T === BigFloat ? bits : 256) do
                        mk(m, n) = T === BigFloat ? (rand(BigFloat, m, n) .- 0.5) .* BigFloat(2) .^ rand(-300:300, m) :
                                                    T.(randn(m, n)) .+ T.(randn(m, n)) .* eps(Float64)
                        A = mk(M, K); B = mk(K, N); M > 1 && (A[2, :] .= 0); N > 2 && (B[:, 3] .= 0)
                        C0 = HP._zeros_like(A, M, N)
                        @test gemm_ozaki!(fresh(C0), A, B; backend=:ifma, wc=12) == gemm_ozaki!(fresh(C0), A, B; backend=:blas)
                        @test gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub=true) == gemm_ozaki!(fresh(C0), A, B; backend=:blas, sub=true)
                    end
                end
            finally
                HP._IFMA_KMAX[] = km
            end
            for U in (Float64x4, BigFloat)                     # primes chosen by the input bits (as on the other paths)
                full(m, n) = (X = U.(randn(m, n)); r = 53; while r < HP._nbits(X); X .+= U.(randn(m, n)) .* U(2.0)^-r; r += 53; end; X)
                for (A, B) in ((U.(randn(30, 40)), U.(randn(40, 20))), (U.(rand(-9:9, 30, 40)), full(40, 20)),
                               (full(30, 40), U.(randn(40, 20)))), sub in (false, true)
                    C0 = U.(randn(30, 20))
                    HP._DATA_BITS[] = false; r0 = gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub, wc=12)
                    HP._DATA_BITS[] = true;  r1 = gemm_ozaki!(fresh(C0), A, B; backend=:ifma, sub, wc=12)
                    @test r1 == r0
                    ib = HP._input_bits(A, B, HP._nbits(C0), 40)
                    @test length(HP._ifma_params(max(ib...), 40; lo=min(ib...)).p) < length(HP._ifma_params(HP._nbits(C0), 40).p)
                end
            end
        end
    end
    withenv("HPLA_IFMA_EMULATE" => "0") do
        HP.has_ifma() || @test_throws ArgumentError gemm_ozaki!(zeros(Float64x2, 2, 2), ones(Float64x2, 2, 2), ones(Float64x2, 2, 2); backend=:ifma)
    end
end
HP._WIDE_GEMM[] = true

include("int8.jl")

@testset "LinearAlgebra integration: mul! and *" begin
    # reference: the products of the exact values, summed in BigFloat at 4·bits (plain loops, not mul!)
    function exact(A, B, bits)
        setprecision(BigFloat, 4bits) do
            Ab = BigFloat.(A); Bb = BigFloat.(B); M, K = size(Ab); N = size(Bb, 2)
            [sum(Ab[i, k] * Bb[k, j] for k in 1:K) for i in 1:M, j in 1:N]
        end
    end
    # error relative to the row and column maxima, in units of 2^-bits
    function relerr(C, R, A, B, bits)
        setprecision(BigFloat, 4bits) do
            ma = [maximum(abs, BigFloat.(A[i, :])) for i in axes(A, 1)]; mb = [maximum(abs, BigFloat.(B[:, j])) for j in axes(B, 2)]
            maximum(abs(BigFloat(C[i, j]) - R[i, j]) / (ma[i] * mb[j] * size(A, 2)) for i in axes(C, 1), j in axes(C, 2)) * BigFloat(2)^bits
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for (M, K, N) in ((1, 1, 1), (3, 5, 4), (40, 70, 50), (64, 33, 64))
                    A = T.(randn(M, K)); B = T.(randn(K, N))
                    R = exact(A, B, bits)
                    @test HP.matmul_method(T, M, N, K) in (:ozaki, :naive)
                    C = A * B
                    @test C isa Matrix{T} && size(C) == (M, N)
                    @test relerr(C, R, A, B, bits) < 8
                    # transposes and views
                    At = Matrix(transpose(A)); Bt = Matrix(transpose(B))
                    @test relerr(transpose(At) * B, R, A, B, bits) < 8
                    @test relerr(A * Bt', R, A, B, bits) < 8
                    @test relerr(view(A, :, :) * view(B, :, :), R, A, B, bits) < 8
                    # 5-argument mul!: C ← α A B + β C
                    C0 = T.(randn(M, N))
                    for (α, β) in ((1, 0), (-1, 1), (2.5, -0.5), (0, 3))
                        C1 = T === BigFloat ? [BigFloat(x) for x in C0] : copy(C0)
                        mul!(C1, A, B, α, β)
                        R1 = setprecision(() -> [α * R[i, j] + β * BigFloat(C0[i, j]) for i in 1:M, j in 1:N], BigFloat, 4bits)
                        @test relerr(C1, R1, A, B, bits) < 8 + 4abs(β)
                    end
                    for mode in (:ozaki, :naive, :generic)
                        HP.set_matmul!(mode)
                        @test relerr(A * B, R, A, B, bits) < (mode === :ozaki ? 8 : 4K + 8)
                    end
                    HP.set_matmul!(:auto)
                end
            end
        end
        # BigFloat: new element objects at the current precision; references to old elements keep their values
        setprecision(BigFloat, 200) do
            A = BigFloat.(randn(40, 40)); B = BigFloat.(randn(40, 40)); C = BigFloat.(ones(40, 40))
            x = C[1, 1]; mul!(C, A, B)
            @test x == 1 && C[1, 1] !== x
            @test precision(C[2, 3]) == 200
            C2 = setprecision(() -> A * B, BigFloat, 120)
            @test precision(C2[1, 1]) == 120
            u = BigFloat(7); D = fill(u, 40, 40)       # one object in every element
            mul!(D, A, B, 1, 1)
            @test u == 7 && D[1, 1] !== D[1, 2]
        end
        # the time model: plain products for tiny matrices, Ozaki for large ones, and a crossover in between
        for T in (Float64x2, Float64x4, BigFloat)
            @test matmul_method(T, 8, 8, 8) === :naive && matmul_method(T, 1000, 1000, 1000) === :ozaki
            @test matmul_method(T, 0, 10, 10) === :naive
            @test matmul_time(T, 500, 500, 500, :ozaki) > 0 && matmul_time(T, 500, 500, 500, :naive) > 0
        end
        @test_throws ArgumentError matmul_time(Float64x2, 10, 10, 10, :fast)
        A = Float64x2.(randn(40, 40))
        @test_throws ArgumentError mul!(A, A, A)
        @test_throws DimensionMismatch mul!(zeros(Float64x2, 3, 3), Float64x2.(randn(3, 4)), Float64x2.(randn(3, 3)))
        @test_throws ArgumentError HP.set_matmul!(:fast)
        # no method ambiguities introduced in LinearAlgebra.mul!
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
    end
end

@testset "LinearAlgebra integration: matrix × vector" begin
    # reference: Σ_k A[i,k] x[k] of the exact values at 4·bits; error relative to Σ_k |A[i,k]| |x[k]|, in units of 2^-bits
    exact(A, x, bits) = setprecision(() -> [sum(BigFloat(A[i, k]) * BigFloat(x[k]) for k in axes(A, 2); init=BigFloat(0)) for i in axes(A, 1)], BigFloat, 4bits)
    function relerr(y, r, A, x, bits)
        isempty(y) && return 0.0
        setprecision(BigFloat, 4bits) do
            Float64(maximum(abs(BigFloat(y[i]) - r[i]) / max(sum(abs(BigFloat(A[i, k]) * BigFloat(x[k])) for k in axes(A, 2); init=BigFloat(0)), floatmin(Float64))
                            for i in eachindex(y)) * BigFloat(2)^bits)
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                # sizes cover: one block, several row blocks, few rows with the K terms split, and empty dimensions
                for (M, K) in ((1, 1), (5, 3), (300, 40), (40, 3000), (600, 1100), (0, 5), (5, 0))
                    A = T.(randn(M, K)); x = T.(randn(K))
                    r = exact(A, x, bits); tol = 2K + 8
                    y = A * x
                    @test y isa Vector{T} && length(y) == M
                    @test relerr(y, r, A, x, bits) < tol
                    At = Matrix(transpose(A))
                    @test relerr(transpose(At) * x, r, A, x, bits) < tol
                    @test relerr(At' * x, r, A, x, bits) < tol
                    @test relerr((x' * At)', r, A, x, bits) < tol
                    # strided views of A, x and y
                    xx = T.(randn(2K)); xx[1:2:end] .= x
                    yy = T === BigFloat ? [BigFloat(0) for _ in 1:3M] : zeros(T, 3M)
                    mul!(view(yy, 1:3:3M), view(A, :, :), view(xx, 1:2:2K))
                    @test relerr(yy[1:3:end], r, A, x, bits) < tol
                    # y ← α A x + β y
                    y0 = T.(randn(M))
                    for (α, β) in ((1, 0), (-1, 1), (2.5, -0.5), (0, 3), (-1, 0))
                        y1 = T === BigFloat ? [BigFloat(v) for v in y0] : copy(y0)
                        mul!(y1, A, x, α, β)
                        r1 = setprecision(() -> [α * r[i] + β * BigFloat(y0[i]) for i in 1:M], BigFloat, 4bits)
                        @test relerr(y1, r1, A, x, bits) < abs(α) * tol + 4abs(β) + 4
                    end
                    # the same result as LinearAlgebra's generic method (to its own rounding error)
                    HP.set_matmul!(:generic)
                    yg = A * x
                    HP.set_matmul!(:auto)
                    @test relerr(yg, r, A, x, bits) < tol
                end
            end
        end
        # BigFloat: new element objects at the current precision
        setprecision(BigFloat, 200) do
            A = BigFloat.(randn(30, 20)); x = BigFloat.(randn(20)); u = BigFloat(7); y = fill(u, 30)
            mul!(y, A, x, 1, 1)
            @test u == 7 && y[1] !== y[2] && precision(y[3]) == 200
            y2 = setprecision(() -> A * x, BigFloat, 120)
            @test precision(y2[1]) == 120
        end
        # errors
        A = Float64x2.(randn(20, 20)); x = Float64x2.(randn(20))
        @test_throws ArgumentError mul!(x, A, x)
        @test_throws DimensionMismatch mul!(zeros(Float64x2, 3), Float64x2.(randn(3, 4)), Float64x2.(randn(3)))
        # the K-split is fixed by the sizes: the same bits as a serial evaluation of the same blocks
        B = Float64x2.(randn(40, 4000)); z = Float64x2.(randn(4000))
        nrb, nkb = HP._mv_blocks(40, 4000); kc = cld(4000, nkb)
        ref = [sum(sum((B[i, k] * z[k] for k in (b - 1) * kc + 1 : min(b * kc, 4000)); init=zero(Float64x2)) for b in 1:nkb) for i in 1:40]
        @test nkb > 1 && B * z == ref
    finally
        HP.set_matmul!(old)
    end
end

@testset "LinearAlgebra integration: symmetric and triangular" begin
    wraps = (A -> Symmetric(A, :U), A -> Symmetric(A, :L), A -> Hermitian(A, :L), UpperTriangular, LowerTriangular,
             UnitUpperTriangular, UnitLowerTriangular)
    # reference at 4·bits from the dense matrices (structural zeros and unit diagonals written out)
    ex(A, B, bits) = setprecision(() -> BigFloat.(Matrix(A)) * BigFloat.(Matrix(B)), BigFloat, 4bits)
    function err(C, R, bits)        # largest error relative to the largest reference element, in units of 2^-bits
        setprecision(BigFloat, 4bits) do
            Float64(maximum(abs.(BigFloat.(C) .- R)) / max(maximum(abs.(R)), floatmin(Float64)) * BigFloat(2)^bits)
        end
    end
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for n in (1, 7, 90, 300)
                    P = T.(randn(n, n)); B = T.(randn(n, 5)); x = T.(randn(n)); D = T.(randn(n, n))
                    for w in wraps
                        S = w(P)
                        @test err(S * B, ex(S, B, bits), bits) < 8n
                        @test err(S * D, ex(S, D, bits), bits) < 8n
                        @test err(D * S, ex(D, S, bits), bits) < 8n
                        @test err(S * S, ex(S, S, bits), bits) < 8n
                        @test err(transpose(D) * S, ex(transpose(D), S, bits), bits) < 8n
                        y = S * x
                        @test y isa Vector{T} && err(y, vec(ex(S, reshape(x, n, 1), bits)), bits) < 8n
                        y0 = T.(randn(n)); y1 = T === BigFloat ? [BigFloat(v) for v in y0] : copy(y0)
                        mul!(y1, S, x, 2.5, -0.5)
                        r = setprecision(() -> 2.5 .* vec(ex(S, reshape(x, n, 1), bits)) .- 0.5 .* BigFloat.(y0), BigFloat, 4bits)
                        @test err(y1, r, bits) < 16n
                        C0 = T.(randn(n, 5)); C1 = T === BigFloat ? [BigFloat(v) for v in C0] : copy(C0)
                        mul!(C1, S, B, -1, 1)
                        @test err(C1, setprecision(() -> BigFloat.(C0) .- ex(S, B, bits), BigFloat, 4bits), bits) < 16n
                    end
                end
            end
        end
        # the vector product adds each row's terms in increasing k (the same bits as a plain left-to-right sum)
        P = Float64x2.(randn(40, 40)); x = Float64x2.(randn(40))
        for w in wraps
            S = w(P)
            @test S * x == Float64x2[sum((HP._st_el(S, i, k, zero(Float64x2), one(Float64x2)) * x[k] for k in 1:40); init=zero(Float64x2)) for i in 1:40]
        end
        A = Float64x2.(randn(20, 20))
        @test_throws ArgumentError mul!(A, Symmetric(A), Float64x2.(randn(20, 20)))
        @test_throws DimensionMismatch Symmetric(A) * Float64x2.(randn(3, 3))
        HP.set_matmul!(:generic)
        @test Symmetric(A) * A ≈ Matrix(Symmetric(A)) * A
        HP.set_matmul!(:auto)
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
    end
end

@testset "LinearAlgebra integration: triangular solves" begin
    # normwise backward error ‖A x − b‖ / (‖A‖ ‖x‖) in units of 2^-bits, at 4·bits
    function berr(A, x, b, bits)
        setprecision(BigFloat, 4bits) do
            Ab = BigFloat.(Matrix(A)); xb = reshape(BigFloat.(x), size(x, 1), :); bb = reshape(BigFloat.(b), size(b, 1), :)
            Float64(opnorm(Ab * xb - bb, Inf) / (opnorm(Ab, Inf) * opnorm(xb, Inf)) * BigFloat(2)^bits)
        end
    end
    wraps = (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
    old = HP.set_matmul!(:auto)
    try
        for (T, bits) in ((Float64x2, 106), (Float64x4, 212), (BigFloat, 300))
            setprecision(BigFloat, T === BigFloat ? bits : 256) do
                for n in (1, 7, 90, 300)
                    P = T.(randn(n, n) ./ sqrt(n)) + 2I          # well conditioned triangles
                    b = T.(randn(n)); B = T.(randn(n, 5))
                    for w in wraps
                        A = w(P)
                        x = A \ b
                        @test x isa Vector{T} && berr(A, x, b, bits) < 4n + 8
                        X = A \ B
                        @test X isa Matrix{T} && berr(A, X, B, bits) < 4n + 8
                        b1 = T === BigFloat ? [BigFloat(v) for v in b] : copy(b)
                        ldiv!(A, b1)
                        @test berr(A, b1, b, bits) < 4n + 8
                        bb = T.(randn(2n)); bb[1:2:end] .= b; C = similar(B)
                        @test berr(A, ldiv!(view(similar(bb), 1:2:2n), A, view(bb, 1:2:2n)), b, bits) < 4n + 8
                        @test berr(A, ldiv!(C, A, B), B, bits) < 4n + 8
                        HP.set_matmul!(:generic); xg = A \ b; HP.set_matmul!(:auto)
                        @test berr(A, xg, b, bits) < 4n + 8
                    end
                end
            end
        end
        setprecision(BigFloat, 200) do                     # BigFloat: new objects, the old ones keep their values
            P = BigFloat.(randn(40, 40) ./ sqrt(40)) + 2I; u = BigFloat(7); b = fill(u, 40)
            x = UpperTriangular(P) \ b
            @test u == 7 && x[1] !== x[2] && precision(x[3]) == 200
            ldiv!(LowerTriangular(P), b)
            @test u == 7 && b[1] !== b[2]
        end
        P = Float64x2.(randn(20, 20)); P[5, 5] = 0
        @test_throws SingularException UpperTriangular(P) \ Float64x2.(randn(20))
        @test_throws SingularException ldiv!(LowerTriangular(P), Float64x2.(randn(20, 3)))
        @test UnitUpperTriangular(P) \ ones(Float64x2, 20) isa Vector{Float64x2}
        @test_throws DimensionMismatch UpperTriangular(P) \ Float64x2.(randn(3))
        amb = filter(p -> any(m -> m.module === HighPrecisionLinearAlgebra, p), Test.detect_ambiguities(HighPrecisionLinearAlgebra, LinearAlgebra))
        isempty(amb) || foreach(println, amb)
        @test isempty(amb)
    finally
        HP.set_matmul!(old)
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

@testset "page cache of matrices on disk (evict!, evict = :cache)" begin
    # residency in the page cache (mincore), not time. Linux is unchanged by the macOS fix and its tempdir() may be
    # a tmpfs (nothing is ever dropped there), so the residency is checked on macOS only; the values everywhere.
    setprecision(BigFloat, 320) do
        M = 600; nb = 64
        A = SymPacked(M; precision=320)
        for j in 1:M, i in j:M; A[i, j] = i == j ? BigFloat(2) + sin(BigFloat(i)) / 3 : BigFloat(sin(i + 3j)) / M; end
        L1 = copy(A); @test chol_lower_ozaki!(L1; nb=nb)
        res(P) = HP._resident_fraction(P.buf)
        D = spill!(copy(A), tempdir())                        # written through the mapping: cached and dirty
        @test res(D) > 0.9
        evict!(D)
        Sys.isapple() && @test res(D) < 0.05                  # written back and dropped
        @test all(A[i, j] == D[i, j] for j in 1:M for i in j:M)                    # read back from the file
        evict!(D)
        @test chol_lower_ozaki_ooc!(D; budget=8 * M * nb * 8D.stride, nb=nb, evict=:cache)
        Sys.isapple() && @test res(D) < 0.05                  # every panel dropped after use
        @test all(L1[i, j] == D[i, j] for j in 1:M for i in j:M)
        evict!(D); HP._read_cols!(Vector{UInt8}(undef, 1 << 20), D, 1, M, 1)
        @test res(D) > 0.9                                    # pread fills the page cache
        HP._drop_cols!(D, 1, M ÷ 2, :cache)                   # columns 1:300 hold 3/4 of the lower triangle
        Sys.isapple() && @test 0.15 < res(D) < 0.35
        D[M, 1] = BigFloat(5); D[M ÷ 2, M ÷ 2] = BigFloat(6)  # dirty pages are written before they are dropped
        HP._sync_cols!(D, 1, M ÷ 2); HP._drop_cols!(D, 1, M ÷ 2, :cache)
        Sys.isapple() && @test res(D) < 0.35
        @test D[M, 1] == 5 && D[M ÷ 2, M ÷ 2] == 6
        evict!(D); @test D[M, 1] == 5 && D[M ÷ 2, M ÷ 2] == 6
    end
end

"L without WideFloats digits, as for sizes they do not cover and for restarts. There the IFMA and dgemm paths round alike."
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

include("cholesky_left_sme.jl")
include("lu_left.jl")
include("qr_left.jl")
include("linalg_lu.jl")
include("linalg_qr.jl")
include("linalg_chol.jl")
include("linalg_eigen.jl")
include("linalg_qrcp.jl")
include("linalg_eigen_general.jl")
include("bigfloat_entry.jl")
include("eigen_cluster.jl")
include("linalg_eigen_gen.jl")
include("gemm_review.jl")
include("factor_review.jl")
include("threads_paths.jl")
include("gemm_memory.jl")
include("numbertypes.jl")
include("cholesky_wide.jl")
include("wide_products.jl")
include("wide_packed.jl")
include("parallel_wide.jl")
include("complex.jl")
include("complex_factor.jl")
include("sparse.jl")
include("batch.jl")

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
