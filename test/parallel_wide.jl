# Triangular solves, packed reading, working memory and the IFMA path of WideFloat matrices
using WideFloats: WideFloats, WideFloat, Wide256, Wide512, WideVec

@testset "wide: packed elements eight at a time ($T)" for T in (WideFloat{3}, Wide256, WideFloat{8}, Wide512, WideFloat{16}, WideFloat{21})
    D = T.parameters[1]; n = 19; W = WidePacked{D}(n)
    full = prevfloat(one(T))                                        # every digit used
    for (r, ex) in enumerate((-60:60, -3000:3000, -2^26:2^20:2^26)), special in (false, true)
        for j in 1:n, i in j:n
            x = T(rand((-1, 1))) * (rand() < 0.3 ? full : T(rand()) + T(rand()) * T(2)^-60) * T(2)^rand(ex)
            special && rand() < 0.1 && (x = T(rand((0.0, Inf, -Inf, NaN))))
            W[i, j] = x
        end
        @test all(isequal(WideVec{D}(HP._wide_eight(Val(D), W, i0, 8, j))[l], W[i0+l, j]) for j in 1:n for i0 in 0:n-8 for l in 1:8)
    end
end

@testset "wide: triangular solves of vectors ($T)" for T in (Wide256, Wide512)
    prec = 2 * precision(T)
    for n in (31, 32, 33, 96, 217, 520), graded in (false, true)
        L = tril(T.(randn(n, n))) / T(2n) + I; graded && (d = [T(2)^rand(-200:200) for _ in 1:n]; L = d .* L)
        b = T.(randn(n)); LB, bB = setprecision(() -> (BigFloat.(L), BigFloat.(b)), BigFloat, prec)
        x = llt_solve!(copy(b), L); z = lt_solve!(copy(b), L)
        setprecision(BigFloat, prec) do
            y = LowerTriangular(LB) \ bB; X = transpose(LowerTriangular(LB)) \ y; Z = transpose(LowerTriangular(LB)) \ bB
            s = graded ? BigFloat.(d) : ones(BigFloat, n); err(u, v) = Float64(maximum(abs.(s .* (BigFloat.(u) - v))) / maximum(abs.(s .* v)))
            @test err(x, X) <= 100n * Float64(eps(T)) && err(z, Z) <= 100n * Float64(eps(T))
        end
        P = WidePacked(L); Q = [i >= j ? P[i, j] : zero(T) for i in 1:n, j in 1:n]                   # (packing rounds)
        @test llt_solve!(copy(b), P) == llt_solve!(copy(b), Q) && lt_solve!(copy(b), P) == lt_solve!(copy(b), Q)
        for k in (1, n ÷ 2, n)                                      # zeros stay exact zeros
            e = zeros(T, n); e[k] = 1; @test iszero(lt_solve!(copy(e), L)[k+1:n]) && !iszero(lt_solve!(e, L)[k])
        end
        @test iszero(llt_solve!(zeros(T, n), L)) && iszero(lt_solve!(zeros(T, n), P))
        v = zeros(T, n + 3); v[2:n+1] = b; @test llt_solve!(view(v, 2:n+1), L) == x && iszero(v[1]) && iszero(v[n+2])
    end
    n = 100; L = Matrix{T}(I, n, n) + tril(T.(randn(n, n)), -1) / T(n); b = ones(T, n)
    for bad in (T(NaN), T(Inf)); c = copy(b); c[40] = bad; @test !all(isfinite, llt_solve!(c, L)); end
    @test llt_solve!(copy(b), L; nb=12) ≈ llt_solve!(copy(b), L)
end

@testset "wide: triangular solves with many right sides ($T)" for T in (Wide256, Wide512)
    prec = 2 * precision(T)
    for (n, N) in ((40, 33), (128, 64), (129, 50), (150, 37), (300, 90)), graded in (false, true)
        L = tril(T.(randn(n, n))) / T(2n) + I; Y = T.(randn(n, N)); s = ones(T, n)
        graded && (s = [T(2)^rand(-200:200) for _ in 1:n]; L = s .* L; Y = s .* Y .* [T(2)^rand(-200:200) for _ in 1:N]')
        X = setprecision(() -> LowerTriangular(BigFloat.(L)) \ BigFloat.(Y), BigFloat, prec)
        for i in 1:n, j in i+1:n; L[i, j] = T(NaN); end                     # not read
        for leaf in (0, 24)
            Z = trsm_lower_ozaki!(copy(Y), L; leaf)
            @test setprecision(() -> all(maximum(abs.(BigFloat.(Z[:, j]) - X[:, j])) <= n * eps(T) * maximum(abs.(X[:, j])) for j in 1:N), BigFloat, prec)
        end
        Z = copy(Y); Z[:, 3] .= 0; Z[n÷2, 5] = T(NaN); W = trsm_lower_ozaki!(copy(Z), L)
        @test iszero(W[:, 3]) && all(isfinite, W[1:n÷2-1, 5]) && all(isnan, W[n÷2:n, 5]) && all(isfinite, W[:, [1:4; 6:N]])
        V = trsm_lower_ozaki!(copy(Y), L); @test all(maximum(abs.(W[:, j] - V[:, j])) <= n * eps(T) * maximum(abs.(V[:, j])) for j in (1, 2, 20))
    end
end

@testset "wide: products in memory that is used again ($T)" for T in (Wide512, Float64x4, BigFloat)
    A = T.(randn(97, 33)); B = T.(randn(33, 90)); C = T.(randn(97, 90)); cx(X) = complex.(X, reverse(X; dims=1)); old = set_matmul!(:auto)
    R = map((NaN, 1e300)) do x
        HP._with_work(w -> fill!(w, x), 10^6); r = gemm_ozaki!(fresh(C), A, B; sub=true, backend=:blas)
        HP._with_work(w -> fill!(w, x), 10^6); r, cx(A) * cx(B)
    end
    set_matmul!(old)
    @test R[1] == R[2] && all(isfinite, R[1][1]) && maximum(abs.(R[1][1] - (C - A * B))) <= 1e3 * eps(T)
    @test all(isfinite, R[1][2])
end

@testset "wide: solves do not depend on the number of threads" begin
    f = tempname() * ".jl"
    write(f, """
        using HighPrecisionLinearAlgebra, WideFloats
        n = 700; L = Wide256[i == j ? 2 + 1 / Wide256(i) : i > j ? Wide256((7i + 13j) % 101 - 50) / (100n) : 0 for i in 1:n, j in 1:n]
        print(hash(BigFloat.(llt_solve!([1 / Wide256(i) for i in 1:n], WidePacked(L)))))
        """)
    out = map(t -> read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t$t $f`, String), (1, 3))
    @test out[1] == out[2] && !isempty(out[1])
end

@testset "working memory" begin
    a = HP._with_work(w -> (w[1] = 1; HP._with_work(v -> (@test pointer(v) != pointer(w); v[1] = 2), 100); (w[1], length(w) >= 1000)), 1000)
    @test a == (1.0, true)
    @test_throws ErrorException HP._with_work(w -> error("x"), 10)
    o = Ref(0); HP._with_work(w -> (HP._take!(w, o, Float64, 3, 3); @test o[] == 16; @test_throws ArgumentError HP._take!(w, o, Float64, length(w) - 15)), 32)   # (w may be longer than asked for)
    part = HP._WORK_PART[]                                          # blocks that are given back at once: the same factor
    try
        A = Wide256.(randn(150, 150)); A = A * A' + 150I; L = copy(A); @test chol_lower_crt_left!(L)
        HP._WORK_PART[] = typemax(Int); L2 = copy(A); @test chol_lower_crt_left!(L2); @test tril(L) == tril(L2)
    finally
        HP._WORK_PART[] = part
    end
    HP._with_work(w -> fill!(w, NaN), 10^6)                         # dirty memory
    for T in (Wide256, Float64x4, BigFloat)
        A = T.(randn(150, 150)); A = A * A' + 150I; L = fresh(A); @test chol_lower_crt_left!(L); HP._with_work(w -> fill!(w, NaN), 10^7)
        L2 = fresh(A); @test chol_lower_crt_left!(L2); @test tril(L) == tril(L2)
    end
end

HP.has_ifma() && @testset "wide: Cholesky with IFMA products and digits ($T)" for T in (WideFloat{3}, Wide256, WideFloat{8}, Wide512, WideFloat{21}, Float64x4, BigFloat)
    for n in (96, 97, 200, 333), graded in (false, true)
        X = T.(randn(n, n)); A = X * X' + T(n) / 1000 * I
        graded && (d = [T(2)^rand(-100:100) for _ in 1:n]; A = d .* A .* d')
        s = [sqrt(A[i, i]) for i in 1:n]
        B = fresh(A); C = fresh(A); @test chol_lower_crt_left!(B; ifma=false) && chol_lower_crt_left!(C; ifma=true)
        @test all(abs(B[i, j] - C[i, j]) <= 4 * eps(T) * s[i] for j in 1:n for i in j:n)
        old = HP._IFMA_KMAX[]
        try
            HP._IFMA_KMAX[] = 120; E = fresh(A); @test chol_lower_crt_left!(E; ifma=true); @test tril(E) == tril(C)
        finally
            HP._IFMA_KMAX[] = old
        end
        B = fresh(A); B[n-5, n-5] = -B[n-5, n-5]; @test !chol_lower_crt_left!(B; ifma=true)
    end
end

HP.has_ifma() && @testset "wide: products with IFMA and digits ($T)" for T in (WideFloat{3}, Wide256, WideFloat{8}, Wide512, WideFloat{21}, Float64x4, BigFloat)
    for (m, k, n) in ((17, 9, 7), (33, 20, 40), (24, 50, 13), (48, 200, 30), (30, 1500, 5)), graded in (false, true)
        A = T.(randn(m, k)) ./ T(3); B = T.(randn(k, n)) ./ T(7); C = T.(randn(m, n))
        if graded
            A .*= [T(2)^rand(-300:300) for _ in 1:m]; B .*= [T(2)^rand(-300:300) for _ in 1:n]'; A[2, :] .= 0; B[:, 3] .= 0
        end
        for i in 3:7:m; A[i, :] ./= T(2)^60; A[i, i%k+1] = 1 - T(2)^-90; end                  # the top digit of 1 - 2^-90 is 2^51 there
        for j in 2:5:n; B[:, j] ./= T(2)^60; B[j%k+1, j] = T(2)^-70 - 1; end
        a = [maximum(abs, A[i, :]) for i in 1:m]; b = [maximum(abs, B[:, j]) for j in 1:n]
        @test HP._wide_ifma_gemm(C, A, B, k)
        HP._with_work(w -> fill!(w, NaN), 10^6)
        for sub in (true, false), wc in (16, 256)
            X = gemm_ozaki!(fresh(C), A, B; sub, wc, backend=:ifma); Y = gemm_ozaki!(fresh(C), A, B; sub, wc, backend=:blas)
            @test all(abs(X[i, j] - Y[i, j]) <= 2 * eps(T) * (k * a[i] * b[j] + abs(Y[i, j])) for i in 1:m, j in 1:n)
        end
        old = HP._IFMA_KMAX[]
        try
            X = gemm_ozaki!(fresh(C), A, B; backend=:ifma); HP._IFMA_KMAX[] = 60; @test gemm_ozaki!(fresh(C), A, B; backend=:ifma) == X
        finally
            HP._IFMA_KMAX[] = old
        end
    end
end

HP.has_ifma() && @testset "wide: triangular solves with IFMA, columns apart ($T)" for T in (Wide256, WideFloat{9}, Wide512)
    ex(x) = BigFloat(x)
    for (m, n, kind) in ((128, 24, :plain), (150, 30, :plain), (200, 100, :plain), (150, 60, :growth), (200, 50, :identity), (150, 50, :graded), (131, 49, :next)), nb in (48, 64)
        L = T.(tril(randn(m, m))) ./ T(3); for i in 1:m; L[i, i] = 3 + abs(L[i, i]); end; Y = T.(randn(m, n)) ./ T(7)
        kind === :growth && for i in 1:m; L[i, i] = T(1) / 8; end                       # X grows by many orders of magnitude
        kind === :identity && (Y = Matrix{T}(I, m, n))
        kind === :graded && (L = [T(2)^rand(-200:200) for _ in 1:m] .* L; Y = Y .* [T(2)^rand(-200:200) for _ in 1:n]'; Y[:, 3] .= 0)
        kind === :next && (Y .= 0; Y[1, :] .= 1 - T(2)^-90; L .= 0; for i in 1:m; L[i, i] = 1; i > 1 && (L[i, 1] = 1 - T(2)^-80; L[i, i-1] = T(2)^-60); end)
        old = HP._WIDE_TRSM_NB[]
        try
            HP._WIDE_TRSM_NB[] = nb; HP._with_work(w -> fill!(w, NaN), 10^6)
            X = copy(Y); @test HP._ifma_call(HP._trsm_wide_ifma!, X, L, 1, m)
            kind === :graded && @test all(iszero, X[:, 3])
            setprecision(BigFloat, 1300) do
                D = abs.(ex.(L) * ex.(X) - ex.(Y)); W = abs.(ex.(L)) * abs.(ex.(X)); @test all(D .<= 4 * ex(eps(T)) .* W)
            end
        finally
            HP._WIDE_TRSM_NB[] = old
        end
        F = copy(L); F[5, 5] = 0; X = copy(Y); @test !HP._ifma_call(HP._trsm_wide_ifma!, X, F, 1, m) && X == Y      # left to the other method
        X[2, 1] = NaN; @test !HP._ifma_call(HP._trsm_wide_ifma!, X, L, 1, m)
    end
end

HP.has_ifma() && @testset "wide: products with IFMA by column groups and by ranges of k ($T)" for T in (Wide256, WideFloat{9}, Wide512, Float64x4, BigFloat)
    setprecision(BigFloat, 256) do
        fresh_(X) = T === BigFloat ? map(x -> x + 0, X) : copy(X); D = Val(HP._WIDE_SIZES[HP._wide_size(HP._nbits(zeros(T, 1, 1)))]); u = Float64(eps(T)); old = HP._IFMA_KMAX[]
        for (f!, sizes) in ((HP._gemm_wide_slabs!, ((1, 1, 24), (17, 9, 31), (200, 33, 60), (40, 150, 250))), (HP._gemm_wide_inner!, ((1, 300, 1), (17, 260, 31), (64, 300, 25)))),
            (m, k, n) in sizes, sub in (false, true), km in (60, 4096)

            rnd(p, q) = T.(randn(p, q)) ./ T(3); A = rnd(m, k); B = rnd(k, n); C = rnd(m, n)
            m > 5 && (A[3, 2] = 1 - T(2)^-90; A[5, :] ./= T(2)^100; A[7, :] .= T(0); B[:, 4] .= T(0); B[2, :] .= -1 + T(2)^-100)
            X = try
                HP._IFMA_KMAX[] = km; HP._with_work(w -> fill!(w, NaN), 10^6); HP._ifma_call(f!, fresh_(C), fresh_(A), fresh_(B), sub, D)
            finally
                HP._IFMA_KMAX[] = old
            end
            setprecision(BigFloat, 1300) do
                b(x) = BigFloat.(x); P = b(A) * b(B); R = sub ? b(C) - P : b(C) + P; s = maximum(abs, b(A); dims=2) * maximum(abs, b(B); dims=1)
                @test all(abs.(b(X) - R) .<= 2u .* (abs.(b(C)) .+ abs.(P) .+ s))
            end
        end
    end
end

@testset "wide: solves with unit and with upper triangles ($T)" for T in (Wide256, Wide512)
    for (n, r) in ((20, 5), (150, 7), (200, 60)), kind in (:plain, :rows, :cols, :both)
        x() = T(randn()) + T(randn()) * T(2)^-60 + T(randn()) * eps(T); A = [x() for _ in 1:n, _ in 1:n]
        kind in (:rows, :both) && (A = [T(2)^rand(-100:100) for _ in 1:n] .* A); kind in (:cols, :both) && (A = A .* [T(2)^rand(-100:100) for _ in 1:n]')
        B = r == 60 ? Matrix{T}(I, n, r) : [x() for _ in 1:n, _ in 1:r]; F = lu(A); X = F \ B; V = UnitUpperTriangular(F.factors') \ B; W = UpperTriangular(F.factors) \ B
        setprecision(BigFloat, 2600) do
            b(z) = BigFloat.(z); u = big(eps(T)); L = b(Matrix(F.L)); U = b(Matrix(F.U))
            @test all(abs.(b(A) * b(X) - b(B))[F.p, :] .<= 2u .* (abs.(L) * (abs.(U) * abs.(b(X)))) .+ big(2.0)^-9000)
            @test all(abs.(U * b(W) - b(B)) .<= 4u .* (abs.(U) * abs.(b(W)) + abs.(b(B))))
            kind in (:plain, :cols) && (M = L'; @test all(abs.(M * b(V) - b(B)) .<= 4u .* (abs.(M) * abs.(b(V)) + abs.(b(B)))))
        end
        G = copy(F.factors); G[3, 3] = 0; @test_throws SingularException UpperTriangular(G) \ B
        A[2, :] .= 0; @test_throws SingularException lu(A) \ B
    end
end

@testset "no boxed variables in the inner loops" begin                 # a variable assigned twice and used in a closure: slow, more so with more threads
    for f in (HP._geqr2_wide!, HP._geqr2_team!, HP._lu_wide_factor!, HP._l_panel!, HP._lu_wide_urows!, HP._lu_wide_store!, HP._lu_wide_products!, HP._lu_ifma_chunk!, HP._gemm_wide_slabs!, HP._gemm_wide_inner!, HP._gemm_2m_ifma!, HP._trsm_wide_ifma!, HP._gemm_wide_ifma!), m in methods(f)
        @test !any(x -> occursin("Core.Box", string(x)), Base.uncompressed_ast(m).code)
    end
end

@testset "wide: left-looking LU with dgemm and with IFMA ($T)" for T in (Wide256, WideFloat{9}, Wide512, Float64x4, BigFloat)
    setprecision(BigFloat, 256) do
        fresh_(X) = T === BigFloat ? map(x -> x + 0, X) : copy(X); u = big(Float64(eps(T))); old = HP._IFMA_KMAX[]
        for (m, n) in ((97, 97), (130, 130), (201, 170)), km in (60, 4096)
            A = T.(randn(m, n)) ./ T(3) .+ T.(randn(m, n)) .* T(2)^-70; m == 130 && (A = A .* [T(2)^(7j % 60) for j in 1:n]')
            piv = map((false, true)) do ifma
                F = fresh_(A); p = collect(1:n)
                ok = try
                    HP._WIDE_LU_IFMA[] = ifma; HP._IFMA_KMAX[] = km; HP._with_work(w -> fill!(w, NaN), 10^6); HP._lu_left_wide!(F, p)
                finally
                    HP._WIDE_LU_IFMA[] = true; HP._IFMA_KMAX[] = old
                end
                @test ok
                setprecision(BigFloat, 1300) do
                    f = BigFloat.(F); a = BigFloat.(A); L = tril(f, -1)[:, 1:n]; for i in 1:n; L[i, i] = 1; end
                    for j in 1:n; p[j] == j || (a[[j, p[j]], :] = a[[p[j], j], :]); end
                    @test all(maximum(abs, L * triu(f[1:n, :]) - a; dims=1) .<= 20u .* maximum(abs, a; dims=1))
                end
                p
            end
            @test piv[1] == piv[2]
            Z = fresh_(A); Z[:, 40] = fresh_(Z[:, 3:3])[:, 1]; Z[:, 41] .= T(0); Y = fresh_(Z)                 # a zero pivot: A stays as it is
            @test !HP._lu_left_wide!(Z, collect(1:n)) && Z == Y
        end
    end
end
