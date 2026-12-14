# Findings of the 2026-12-12 review of the factorization entry points (docs/design/review_2026-12-12_factor.md).
@testset "factorization entry points: review 2026-12-12" begin
    HP = HighPrecisionLinearAlgebra
    meths = has_sme() ? (:blocked, :left) : (:blocked,)
    for T in (Float64x2, Float64x4)
        # 1: QR of very large and very small entries (the sums of squares overflowed or vanished)
        for s in (1e160, 1e200, 1e-170, 1e-200), meth in meths
            Random.seed!(3); A0 = T.(randn(40, 40)) .* T(s); A = copy(A0)
            Tm = qr_ozaki!(A; method=meth, nb=16)
            Q = qr_Q(A, Tm); R = triu(A)
            @test all(isfinite, R) && maximum(abs.(Q * R - A0)) <= 1e3 * eps(T) * maximum(abs.(A0))
        end
        for s in (1e160, 1e-170)
            Random.seed!(4); A = T.(randn(40, 20)) .* T(s); b = T.(randn(40)) .* T(s)
            x = A \ b; xr = setprecision(() -> big.(A) \ big.(b), BigFloat, 512)
            @test maximum(abs.(big.(x) - xr)) <= 1e6 * eps(T) * maximum(abs.(xr))
            F = qr(copy(A)); @test maximum(abs.(Matrix(F.Q) * F.R - A)) <= 1e3 * eps(T) * maximum(abs.(A))
        end
        # 2: NaN, Inf on the left-looking paths: the same non-finite pattern as the recursive / blocked paths
        if has_sme()
            for (v, i, j) in ((T(NaN), 30, 5), (T(Inf), 20, 3))
                Random.seed!(5); A = T.(randn(48, 48)); A[i, j] = v
                Al = copy(A); pl, _ = lu_ozaki!(Al; method=:left, nb=16)
                Ar = copy(A); pr, _ = lu_ozaki!(Ar; method=:recursive)
                @test isnan.(Al) == isnan.(Ar) && isinf.(Al) == isinf.(Ar) && count(!isfinite, Al) > 100
                Ql = copy(A); qr_ozaki!(Ql; method=:left, nb=16); Qb = copy(A); qr_ozaki!(Qb; method=:blocked, nb=16)
                @test isnan.(Ql) == isnan.(Qb) && count(!isfinite, Ql) > 100
            end
        end
        # 3: sizes are checked (a short B was written outside the array)
        Random.seed!(6); A = T.(randn(40, 40)); F = copy(A); p, _ = lu_ozaki!(F)
        @test_throws DimensionMismatch lu_solve!(T.(randn(30)), F, p)
        @test_throws DimensionMismatch lu_solve!(T.(randn(50, 2)), F, p)
        X = T.(randn(8, 3)); X0 = copy(X)
        @test_throws DimensionMismatch trsm_upper!(view(X, 1:3, :), T.(triu(randn(5, 5)) + 5I))
        @test X == X0                                     # nothing outside the view written
        @test_throws DimensionMismatch trsm_lower_unit!(T.(randn(4, 2)), T.(randn(6, 6)))
        @test_throws DimensionMismatch trsm_upper!(T.(randn(6, 2)), T.(randn(6, 4)))
        W = T.(randn(10, 6)); pw, _ = lu_ozaki!(W)
        @test_throws DimensionMismatch lu_solve!(T.(randn(10)), W, pw)
        Aq = T.(randn(10, 6)); Tq = qr_ozaki!(Aq)
        @test_throws DimensionMismatch qr_mulQ!(T.(randn(9, 2)), Aq, Tq)
        # 7: arguments
        @test_throws ArgumentError lu_ozaki!(T.(randn(4, 4)); leaf=0, method=:recursive)
        @test_throws ArgumentError trsm_upper!(T.(randn(4, 2)), T.(triu(randn(4, 4)) + 4I); leaf=-1)
        @test_throws ArgumentError lu_ozaki!(T.(randn(20, 20)); nb=-5)
        # leaf by type and width (0: auto); every leaf gives the solution to rounding
        for m in (1, 4, 64, 500)
            B = T.(randn(40, m)); X = trsm_upper!(copy(B), F); Y = trsm_upper!(copy(B), F; leaf=32)
            @test maximum(abs.(X - Y)) <= 1e6 * eps(T) * maximum(abs.(Y))
            @test HP._trsm_leaf(T, m) >= 1
        end
        # the Cholesky-side lower solve with the same rule (leaf 0 = auto)
        Lc = T.(tril(randn(40, 40))) + T(8) * I
        for m in (1, 4, 64, 500)
            B = T.(randn(40, m)); X = trsm_lower_ozaki!(copy(B), Lc); Y = trsm_lower_ozaki!(copy(B), Lc; leaf=32)
            @test maximum(abs.(X - Y)) <= 1e6 * eps(T) * maximum(abs.(Y))
        end
        # the right answers are unchanged
        b = T.(randn(40)); x = lu_solve!(copy(b), F, p); @test maximum(abs.(A * x - b)) <= 1e4 * eps(T) * maximum(abs.(b))
    end
    setprecision(BigFloat, 128) do
        # 2: BigFloat exponents below −2^40 on the left paths: the same pivots and factors as :recursive
        if has_sme()
            Random.seed!(7); A = BigFloat.(randn(48, 48)); A[3, 4] = BigFloat(2)^(-2^41)
            Al = deepcopy(A); pl, _ = lu_ozaki!(Al; method=:left, nb=16)
            Ar = deepcopy(A); pr, _ = lu_ozaki!(Ar; method=:recursive)
            @test pl == pr && Al == Ar
        end
        @test (HP._trsm_leaf(BigFloat, 1), HP._trsm_leaf(BigFloat, 8), HP._trsm_leaf(BigFloat, 100), HP._trsm_leaf(BigFloat, 1000)) == (32, 64, 32, 24)
        # 6: inv_ozaki renews the elements once
        A = BigFloat.(randn(40, 40)) + 40I; inv_ozaki(A)
        S = A * A'; inv_ozaki(S; posdef=true)
        a1 = minimum(@allocated(inv_ozaki(A)) for _ in 1:3); a2 = minimum(@allocated(HP._bf_inside(() -> inv_ozaki(A))) for _ in 1:3)
        @test a1 <= 1.1 * a2
        X = inv_ozaki(A); @test maximum(abs.(X * A - I)) <= 1e-30
    end
end

# The recursive LU's leaf as a team of tasks with a barrier per column (2026-12-12 11:28): the same factors, pivots and
# first zero pivot as the fork-join leaf (now `_lu_leaf_fj!`), bit for bit.
@testset "recursive LU leaf: team = fork-join" begin
    HP = HighPrecisionLinearAlgebra
    for T in (Float64x2, Float64x4, BigFloat, Float64), (m, w, z) in ((300, 16, 0), (300, 16, 1), (60, 16, 5), (40, 16, 0), (10, 16, 0))
        Random.seed!(m + w + z); P = Matrix{T}(undef, m, w)
        for j in 1:w, i in 1:m; P[i, j] = j == z ? T(0) : T(randn()); end     # fresh elements (BigFloat is mutated in place)
        if z > 1; for i in 1:m; P[i, z] = P[i, 1] * 3; end; end              # dependent on the first: a pivot of rounding size
        A1 = deepcopy(P); A2 = deepcopy(P); i1 = zeros(Int, w); i2 = zeros(Int, w)
        r1 = HP._bf_inside(() -> HP._lu_leaf!(A1, 1, w, i1)); r2 = HP._bf_inside(() -> HP._lu_leaf_fj!(A2, 1, w, i2))
        @test r1 == r2 && i1 == i2 && all(A1 .== A2)
        z == 1 && @test r1 == 1                                              # an exact zero column
    end
    # the whole LU (square, tall, wide) through the new leaf
    for T in (Float64x2, BigFloat), (m, n) in ((120, 120), (200, 70), (70, 200))
        Random.seed!(m * n); A0 = T.(randn(m, n)); A = copy(A0)
        ip, info = lu_ozaki!(A; method=:recursive)
        k = min(m, n); L = tril(A[:, 1:k], -1) + Matrix{T}(I, m, k); U = triu(A[1:k, :])
        PA = copy(A0); for j in 1:k; PA[j, :], PA[ip[j], :] = PA[ip[j], :], PA[j, :]; end
        @test info == 0 && maximum(abs.(L * U - PA)) <= 1e3 * eps(T) * maximum(abs.(A0))
    end
end

# The blocked QR's column-by-column leaf (`_geqr2_team!`, panels of ≤ 8 columns, 2026-12-12 11:58): the same R, V and T
# as the recursive panel within rounding, and the reflectors of zero and very large or small columns.
@testset "QR leaf: team of tasks" begin
    HP = HighPrecisionLinearAlgebra
    for T in (Float64x2, Float64x4), (m, w) in ((300, 8), (40, 8), (8, 8), (9, 5), (2000, 8))
        Random.seed!(m + w); P = T.(randn(m, w)); w >= 3 && (P[:, 3] .= 0)
        m >= 40 && (P[:, 2] .*= T(1e200); P[:, 4] .*= T(1e-200))
        A1 = copy(P); A2 = copy(P); T1 = zeros(T, w, w); T2 = zeros(T, w, w)
        HP._geqr2_team!(A1, T1); HP._geqrt3!(A2, T2)
        R1 = triu(A1[1:w, :]); R2 = triu(A2[1:w, :])
        @test all(isfinite, A1) && all(isfinite, T1)
        @test maximum(abs.(R1 - R2) ./ max.(abs.(R2), maximum(abs.(R2)) * 1e-250)) <= 1e3 * eps(T) || maximum(abs.(R1 - R2)) <= 1e3 * eps(T) * maximum(abs.(R2))
        @test maximum(abs.(tril(A1, -1) - tril(A2, -1))) <= 1e3 * eps(T) * max(1, maximum(abs.(tril(A2, -1))))
        @test maximum(abs.(triu(T1) - triu(T2))) <= 1e3 * eps(T) * max(1, maximum(abs.(triu(T2))))
    end
    for T in (Float64x2, Float64x3), (m, n) in ((300, 300), (120, 40), (40, 120), (10, 10))
        Random.seed!(m * n); A0 = T.(randn(m, n)); A = copy(A0)
        Tm = qr_ozaki!(A; method=:blocked); k = min(m, n)
        Q = qr_Q(A, Tm); R = triu(A[1:k, :])
        @test maximum(abs.(Q * R - A0)) <= 1e3 * eps(T) * maximum(abs.(A0)) && maximum(abs.(Q' * Q - I)) <= 1e3 * eps(T)
    end
end

# The BigFloat QR leaf (in-place MPFR, 2026-12-12 12:28): R, V, T as the recursive panel within rounding; QR residuals.
@testset "QR leaf: BigFloat" begin
    HP = HighPrecisionLinearAlgebra
    for pr in (212, 512), (m, w) in ((300, 8), (40, 8), (8, 8), (9, 5))
        setprecision(BigFloat, pr) do
            Random.seed!(m + w); P = Matrix{BigFloat}(undef, m, w)
            for j in 1:w, i in 1:m; P[i, j] = j == 3 ? BigFloat(0) : BigFloat(randn()) * (j == 2 ? BigFloat(2)^3000 : 1); end
            A1 = deepcopy(P); A2 = deepcopy(P); T1 = HP._zeros_like(P, w, w); T2 = HP._zeros_like(P, w, w)
            HP._bf_inside(() -> HP._geqr2_team!(A1, T1)); HP._bf_inside(() -> HP._geqrt3!(A2, T2))
            e = BigFloat(2)^(-pr + 12)
            @test maximum(abs.(triu(A1[1:w, :]) - triu(A2[1:w, :]))) <= e * maximum(abs.(A2))
            @test maximum(abs.(tril(A1, -1) - tril(A2, -1))) <= e * max(1, maximum(abs.(tril(A2, -1))))
            @test maximum(abs.(triu(T1) - triu(T2))) <= e * max(1, maximum(abs.(triu(T2))))
            @test all(x -> precision(x) == pr, A1) && all(x -> precision(x) == pr, triu(T1))
        end
    end
    setprecision(BigFloat, 212) do
        for (m, n) in ((300, 300), (120, 40), (40, 120)), meth in (has_sme() ? (:blocked, :left) : (:blocked,))
            Random.seed!(m * n); A0 = BigFloat.(randn(m, n)); A = deepcopy(A0)
            Tm = qr_ozaki!(A; method=meth); k = min(m, n)
            Q = qr_Q(A, Tm); R = triu(A[1:k, :])
            @test maximum(abs.(Q * R - A0)) <= 1e3 * eps(BigFloat) * maximum(abs.(A0)) && maximum(abs.(Q' * Q - I)) <= 1e3 * eps(BigFloat)
        end
    end
end

# The rest of the review (2026-12-12 12:58): 4 the reflectors at the elements' precision (blocked QR), 7 `:left` without
# SME or for other element types is `:recursive` (as `qr_ozaki!`), 8 the column in `PosDefException`.
@testset "factor review: 4, 7, 8" begin
    HP = HighPrecisionLinearAlgebra
    for (m, n) in ((120, 120), (60, 20))
        Random.seed!(m + n); A0 = setprecision(() -> BigFloat.(randn(m, n)) .+ BigFloat(1) / 3, BigFloat, 256)
        A = deepcopy(A0); k = min(m, n)
        Tm = setprecision(() -> qr_ozaki!(A; method=:blocked), BigFloat, 128)
        # (not `triu(Tm)`: its zeros below the diagonal have the current precision(BigFloat), which other files change)
        @test all(x -> precision(x) == 256, A) && all(precision(Tm[i, j]) == 256 for j in axes(Tm, 2) for i in 1:min(j, size(Tm, 1)))
        r = setprecision(BigFloat, 256) do
            Q = qr_Q(A, Tm); maximum(abs.(Q * triu(A[1:k, :]) - A0)) / maximum(abs.(A0))
        end
        @test r <= BigFloat(2)^-240
    end
    # `:left` (4 panels or more: its Sᵀ Y_old − X_new step rounded at precision(BigFloat) until 2026-12-12 13:28)
    if has_sme()
        Random.seed!(1); A0 = setprecision(() -> BigFloat.(randn(300, 300)) .+ BigFloat(1) / 3, BigFloat, 256); A = deepcopy(A0)
        Tm = setprecision(() -> qr_ozaki!(A; method=:left), BigFloat, 128)
        @test all(x -> precision(x) == 256, A) && all(precision(Tm[i, j]) == 256 for j in axes(Tm, 2) for i in 1:min(j, size(Tm, 1)))
        r = setprecision(BigFloat, 256) do
            Q = qr_Q(A, Tm); maximum(abs.(Q * triu(A) - A0)) / maximum(abs.(A0))
        end
        @test r <= BigFloat(2)^-240
    end
    x = setprecision(() -> BigFloat.([3, 4, 12]), BigFloat, 300)
    τ = setprecision(() -> HP._larfg!(x), BigFloat, 64)
    @test precision(τ) == 300 && precision(x[1]) == 300 && x[1] == -13
    @test setprecision(() -> abs(τ - BigFloat(16) / 13), BigFloat, 300) <= BigFloat(2)^-295
    B = randn(40, 40); F1 = copy(B); F2 = copy(B)
    @test lu_ozaki!(F1; method=:left) == lu_ozaki!(F2; method=:recursive) && F1 == F2
    for T in (Float64x2, BigFloat)
        A = Matrix{T}(I, 30, 30); A[5, 5] = -1
        err = try inv_ozaki(A; posdef=true); nothing catch e; e end
        @test err isa PosDefException && err.info == 5
    end
end

# BigFloat results at the precision of the elements, whatever precision(BigFloat) is (2026-12-12 13:58; before: 128-bit
# λ and X from 256-bit elements under precision(BigFloat) = 128).
@testset "eigen, SVD, shifted_lower: the elements' precision" begin
    Random.seed!(2); n = 40
    A0 = setprecision(BigFloat, 256) do; R = BigFloat.(randn(n, n)) .+ BigFloat(1) / 3; Matrix(Symmetric(R + R')); end
    λ, X, _ = setprecision(() -> eigen_refine(A0), BigFloat, 128)
    @test all(x -> precision(x) == 256, λ) && all(x -> precision(x) == 256, X)
    @test setprecision(() -> maximum(abs.(A0 * X - X * Diagonal(λ))) / maximum(abs.(A0)), BigFloat, 256) <= BigFloat(2)^-240
    G0 = setprecision(() -> BigFloat.(randn(n, n - 10)) .+ BigFloat(1) / 3, BigFloat, 256)
    U, σ, V, _ = setprecision(() -> svd_refine(G0), BigFloat, 128)
    @test all(x -> precision(x) == 256, σ) && all(x -> precision(x) == 256, U) && all(x -> precision(x) == 256, V)
    @test setprecision(() -> maximum(abs.(U * Diagonal(σ) * V' - G0)) / maximum(abs.(G0)), BigFloat, 256) <= BigFloat(2)^-240
    H = setprecision(() -> BigFloat.(randn(6, 6)) .+ BigFloat(1) / 3, BigFloat, 256)
    S = setprecision(() -> BigFloat.(randn(6, 6)), BigFloat, 256); s0 = setprecision(() -> BigFloat(1) / 7, BigFloat, 256)
    Al = setprecision(() -> shifted_lower(H, S, s0), BigFloat, 128)
    @test all(precision(Al[i, j]) == 256 for j in 1:6 for i in j:6)
    @test setprecision(() -> maximum(abs(Al[i, j] - (H[i, j] - s0 * S[i, j])) for j in 1:6 for i in j:6), BigFloat, 256) <= BigFloat(2)^-250
end

# A SymPacked L in the triangular solve: the products read its blocks in place (2026-12-12 14:28; before, every read made
# a new BigFloat: 3.5× the allocation of a dense L at n = 200, 1.6× after).
@testset "trsm with a SymPacked L: no BigFloat per read" begin
    Random.seed!(5); n = 200
    setprecision(BigFloat, 256) do
        G = BigFloat.(randn(n, n)); L = Matrix(cholesky(Symmetric(G * G' + n * I)).L); P = SymPacked(L)
        Y0 = BigFloat.(randn(n, 64))
        Yd = deepcopy(Y0); trsm_lower_ozaki!(Yd, L); Yp = deepcopy(Y0); trsm_lower_ozaki!(Yp, P)
        @test Yd == Yp
        Yd = deepcopy(Y0); ad = @allocated trsm_lower_ozaki!(Yd, L)
        Yp = deepcopy(Y0); ap = @allocated trsm_lower_ozaki!(Yp, P)
        @test ap <= 2.5ad
    end
end

# NaN or ±Inf in the lower triangle: the Ozaki Cholesky entries fail like the plain algorithm (review 2026-12-12 14:28 #1;
# before, the residue products read them as 0: true, info = 0, NaN left in L).
@testset "Cholesky: NaN and Inf are not read as 0" begin
    Random.seed!(6); n = 100
    G = randn(n, n); A0 = G * G' + n * I
    for T in (Float64x2, BigFloat)
        A = T.(A0); A[30, 1] = A[1, 30] = T(NaN)
        P = copy(A); @test !chol_lower!(P)
        info0 = HighPrecisionLinearAlgebra._chol_info(P)
        @test !chol_lower_ozaki!(copy(A))
        @test !chol_lower_crt_left!(copy(A))
        @test !chol_lower_ozaki!(copy(A); done=0, nb=16)
        @test cholesky(Symmetric(A, :L); check=false).info == info0
        B = T.(A0); B[70, 40] = B[40, 70] = T(Inf)
        @test !chol_lower_ozaki!(copy(B)) && !chol_lower_crt_left!(copy(B))
        C = T.(A0); L = copy(C); @test chol_lower_ozaki!(L)                 # finite: unchanged
    end
    setprecision(BigFloat, 256) do
        A = BigFloat.(A0); A[30, 1] = A[1, 30] = BigFloat(NaN)
        @test !chol_lower_ozaki_ooc!(SymPacked(A); budget=1 << 20, nb=16)
    end
end

# The elements' precision in the restarted left-looking Cholesky (`fresh` rounded to precision(BigFloat)) and in
# lowest_eig_si (review 2026-12-12 #2, #3; 2026-12-12 15:28).
@testset "restart and lowest_eig_si: the elements' precision" begin
    Random.seed!(2); n = 80; m = 40
    G = randn(n, n); A0 = G * G' + n * I
    A = setprecision(() -> BigFloat.(A0), BigFloat, 256)
    Lr = setprecision(() -> Matrix(cholesky(Symmetric(BigFloat.(A0))).L), BigFloat, 512)
    relerr(L) = setprecision(() -> maximum(abs((L[i, j] - Lr[i, j]) / Lr[i, i]) for j in 1:n for i in j:n), BigFloat, 512)
    setprecision(BigFloat, 128) do
        @test all(x -> precision(x) == 256, fresh(A))
        L = copy(A); @test chol_lower_crt_left!(L; nb=16, sme=false)
        for sme in (false, true)
            sme && !has_sme() && continue
            A2 = copy(A); for j in 1:m, i in j:m; A2[i, j] = copy(L[i, j]); end
            @test chol_lower_crt_left!(A2; nb=16, done=m, sme)
            @test precision(A2[n, 1]) == 256 && relerr(A2) <= BigFloat(2)^-240
        end
        S = setprecision(() -> BigFloat.(Matrix(1.0I, n, n)), BigFloat, 256)
        r = lowest_eig_si(A, S, setprecision(() -> BigFloat(n / 2), BigFloat, 256))
        Eref = setprecision(() -> minimum(eigvals(Symmetric(BigFloat.(A0)))), BigFloat, 512)
        @test r !== nothing && precision(r[1]) == 256 && all(x -> precision(x) == 256, r[2])
        @test setprecision(() -> abs(r[1] - Eref) / Eref, BigFloat, 512) <= BigFloat(2)^-230
    end
end

# eigen_mt with NaN: an ArgumentError (before: the QL iteration never ended; review 2026-12-12 #6).
@testset "eigen_mt: NaN is an error" begin
    Random.seed!(3); B = randn(20, 20); A = Float64x2.(B + B'); A[3, 7] = A[7, 3] = Float64x2(NaN)
    @test_throws ArgumentError eigen_mt(Symmetric(A))
    @test_throws ArgumentError eigen_proj(Symmetric(A), Float64x2.(randn(20, 2)))
    C = Float64x2.(B + B'); @test eigen_mt(Symmetric(C)).values ≈ eigvals(Symmetric(B + B'))
end

# LinearAlgebra's eigen, eigvals, svd and inv_ozaki with BigFloat compute at the current precision(BigFloat), for every n
# (before: the refined path, n ≥ 16, kept the elements' precision; review 2026-12-12 risk 1; 2026-12-12 15:58).
@testset "LinearAlgebra eigen, svd, inv: the current precision" begin
    Random.seed!(5)
    for n in (8, 40)
        G = randn(n, n); S0 = G + G'; P0 = G * G' + n * I
        A = setprecision(() -> BigFloat.(S0), BigFloat, 256); B = setprecision(() -> BigFloat.(P0), BigFloat, 256)
        Ag = setprecision(() -> BigFloat.(G), BigFloat, 256)
        λr = setprecision(() -> eigvals(Symmetric(BigFloat.(S0))), BigFloat, 512)
        σr = setprecision(() -> svdvals(BigFloat.(G)), BigFloat, 512)
        setprecision(BigFloat, 128) do
            F = eigen(Symmetric(A)); s = svd(Ag); E = eigen(Symmetric(A), Symmetric(B))
            @test precision(F.values[1]) == 128 && precision(F.vectors[1, 1]) == 128
            @test precision(s.S[1]) == 128 && precision(E.values[1]) == 128
            @test maximum(abs.(Float64.(F.values .- λr))) <= 1e-30 * maximum(abs.(Float64.(λr)))
            @test maximum(abs.(Float64.(s.S .- σr))) <= 1e-30 * Float64(σr[1])
            @test all(x -> precision(x) == 256, A) && all(x -> precision(x) == 256, Ag)       # the inputs are not changed
            X = inv_ozaki(B); @test precision(X[1, 1]) == 128
            Xp = inv_ozaki(B; posdef=true); @test precision(Xp[1, 1]) == 128
        end
    end
end

# Sizes and arguments checked at the entries (review 2026-12-12 risk 2; docs/design/review_risk2_sizes.md, E1–E21;
# 2026-12-12 16:28). Before: a wrong size reached @inbounds code or raw pointers (reads and writes outside the arrays).
using HighPrecisionLinearAlgebra: chol_lower!, chol_lower_persist!, chol_lower_ozaki!, chol_lower_crt_left!, llt_solve!,
    lt_solve!, ltri_solve!, trsm_lower_ozaki!, copy_leading!, symv!, shifted_lower!, shifted_lower, diagonal_scale!,
    add_lowrank_lower!, qr_ozaki!, qr_mulQ!, lowest_eig_si, eigen_refine, lu_ozaki!, lu_solve!
@testset "entries check sizes and arguments" begin
    Random.seed!(7)
    for T in (Float64x2, Float64x4)
        @test_throws DimensionMismatch chol_lower!(T.(randn(5, 3)))
        @test_throws DimensionMismatch chol_lower_persist!(T.(randn(5, 3)))
        B6 = T.(randn(6, 6)); B6 = B6 * B6' + 6I; B60 = copy(B6); @test_throws DimensionMismatch chol_lower_ozaki!(view(B6, 1:5, 1:3)); @test B6 == B60
        @test_throws DimensionMismatch chol_lower_crt_left!(T.(randn(5, 3)); ifma=false, sme=false)
        @test_throws ArgumentError chol_lower_ozaki!(T.(Matrix(4.0I, 8, 8)); leaf=0)
        L12 = T.(tril(randn(12, 12)) + 12I); @test_throws DimensionMismatch llt_solve!(T.(ones(12)), view(L12, 1:10, 1:10))
        L10 = T.(tril(randn(10, 10)) + 10I); @test_throws DimensionMismatch llt_solve!(T.(ones(8)), L10)
        @test_throws ArgumentError llt_solve!(T.(ones(10)), L10; nb=-1)
        @test_throws ArgumentError llt_solve!(T.(ones(10)), L10; nb=0)
        @test_throws DimensionMismatch lt_solve!(T.(ones(8)), L10)
        @test_throws ArgumentError lt_solve!(T.(ones(10)), L10; nb=-1)
        @test_throws DimensionMismatch ltri_solve!(T.(randn(12, 2)), L10)
        @test_throws DimensionMismatch trsm_lower_ozaki!(T.(randn(10, 2)), view(L12, 1:10, 1:9))
        @test_throws DimensionMismatch copy_leading!(zeros(T, 10, 4), L10[1:6, 1:6])
        @test_throws DimensionMismatch copy_leading!(zeros(T, 10, 10), T.(randn(6, 4)))
        S10 = T.(Matrix(2.0I, 10, 10)); @test_throws DimensionMismatch symv!(zeros(T, 10), S10, T.(ones(8)))
        @test_throws DimensionMismatch symv!(zeros(T, 8), S10, T.(ones(10)))
        @test_throws DimensionMismatch symv!(zeros(T, 10), S10[:, 1:8], T.(ones(10)))
        @test_throws DimensionMismatch symv!(BigFloat.(zeros(10)), BigFloat.(Matrix(2.0I, 10, 10)), BigFloat.(ones(8)))
        @test_throws DimensionMismatch shifted_lower!(zeros(T, 9, 9), S10, S10, T(1))
        @test_throws DimensionMismatch shifted_lower(S10, S10[1:8, 1:8], T(1))
        @test_throws DimensionMismatch shifted_lower!(SymPacked(10; precision=128), SymPacked(10; precision=128), SymPacked(8; precision=128), BigFloat(1))
        @test_throws DimensionMismatch diagonal_scale!(SymPacked(8; precision=128), SymPacked(10; precision=128))
        @test_throws DimensionMismatch add_lowrank_lower!(zeros(T, 8, 8), T.(randn(10, 2)), 1)
        @test_throws DimensionMismatch add_lowrank_lower!(SymPacked(8; precision=128), BigFloat.(randn(10, 2)), 1)
        Aq5 = T.(randn(9, 5)); Tq5 = qr_ozaki!(Aq5; method=:blocked); @test_throws DimensionMismatch qr_mulQ!(T.(randn(9, 2)), Aq5, Tq5[:, 1:4])
        @test_throws DimensionMismatch lowest_eig_si(S10, S10[1:8, 1:8], T(0))
        @test_throws DimensionMismatch lowest_eig_si(S10, S10, T(0); x0=ones(8))
        @test_throws DimensionMismatch lowest_eig_si(S10, S10, T(0); work=zeros(T, 8, 8))
        A6 = T.(randn(6, 6)); A6 = A6 + A6'; @test_throws DimensionMismatch eigen_refine(A6; X0=T.(randn(6, 7)))
        @test_throws DimensionMismatch eigen_refine(A6, T.(Matrix(1.0I, 5, 5)))
        @test_throws DimensionMismatch eigen_refine(T.(randn(6, 5)))
        F6 = T.(randn(6, 6)); p6, _ = lu_ozaki!(F6); p6[2] = 9; @test_throws ArgumentError lu_solve!(T.(randn(6)), F6, p6)
    end
end

# eigen_refine with a start X0 of lower precision than A (review 2026-12-12 afternoon B1; 2026-12-12 17:28): X0 is taken
# at A's precision (before: `fresh` kept X0's 64 bits, the iteration ran to maxit and X stayed at 64 bits).
@testset "eigen_refine: X0 at A's precision" begin
    Random.seed!(11); n = 40; G = randn(n, n); S0 = G + G'
    A = setprecision(() -> BigFloat.(S0), BigFloat, 256)
    X0 = setprecision(() -> BigFloat.(eigvecs(Symmetric(S0))), BigFloat, 64)
    λr = setprecision(() -> eigvals(Symmetric(BigFloat.(S0))), BigFloat, 512)
    for g in (128, 256)
        setprecision(BigFloat, g) do
            λ, X, info = eigen_refine(A; X0)
            @test precision(X[1, 1]) == 256 && precision(λ[1]) == 256 && info.iters < 10
            @test setprecision(() -> maximum(abs.(λ .- λr)) / maximum(abs.(λr)), BigFloat, 512) <= BigFloat(2)^-240
        end
    end
end

# Finite BigFloat elements with exponents beyond ±2^40 (review 2026-12-12 afternoon R1, R2, N2; 2026-12-12 17:58):
# eigen_mt accepts them (before: "Infs or NaNs"); the Ozaki Cholesky entries use the plain algorithm when done = 0 and
# throw when done > 0 (before: false, "not positive definite"); the disk Cholesky checks each wide panel as it is read.
@testset "finite BigFloat with exponents beyond ±2^40" begin
    H = HighPrecisionLinearAlgebra
    setprecision(BigFloat, 256) do
        t = ldexp(BigFloat(1), -(1 << 41))
        @test !H._isfin(t) && H._fincode(t) == 2 && H._fincode(ldexp(BigFloat(1), 1 << 41)) == 2
        @test H._fincode(BigFloat(NaN)) == 1 && H._fincode(BigFloat(-Inf)) == 1
        @test H._fincode(BigFloat(0)) == 0 && H._fincode(BigFloat(-3)) == 0 && H._fincode(Float64x2(NaN)) == 1
        n = 20; A = Matrix{BigFloat}(I, n, n) .* 2; A[2, 1] = A[1, 2] = t
        @test all(λ -> abs(λ - 2) <= BigFloat(2)^-240, eigen_mt(Symmetric(A)).values)
        A10 = A[1:10, 1:10]; @test all(λ -> abs(λ - 2) <= BigFloat(2)^-240, eigvals(Symmetric(A10)))
        P = copy(A); @test chol_lower!(P)
        for f in (chol_lower_ozaki!, chol_lower_crt_left!)
            L = copy(A); @test f(L)
            @test all(L[i, j] == P[i, j] for j in 1:n for i in j:n)
        end
        # restart (done = 10): the leading block holds its factor, t below it
        B = Matrix{BigFloat}(I, n, n) .* 2; B[15, 12] = B[12, 15] = t
        for j in 1:10; B[j, j] = sqrt(BigFloat(2)); end
        @test_throws ArgumentError chol_lower_ozaki!(copy(B); done=10, nb=16)
        @test_throws ArgumentError chol_lower_crt_left!(copy(B); done=10, nb=16)
        C = copy(B); C[15, 12] = C[12, 15] = BigFloat(NaN)
        @test !chol_lower_ozaki!(copy(C); done=10, nb=16) && !chol_lower_crt_left!(copy(C); done=10, nb=16)
        # disk layout, several wide panels (small budget)
        @test_throws ArgumentError chol_lower_ozaki_ooc!(SymPacked(A); budget=1 << 16, nb=8)
        Random.seed!(7); m = 60; G = randn(m, m); D0 = BigFloat.(G * G' + m * I)
        Lr = copy(D0); @test chol_lower_ozaki!(Lr; nb=8)
        S = SymPacked(D0); @test chol_lower_ozaki_ooc!(S; budget=1 << 16, nb=8)
        @test all(S[i, j] == Lr[i, j] for j in 1:m for i in j:m)
        D = copy(D0); D[55, 50] = D[50, 55] = BigFloat(NaN)
        @test !chol_lower_ozaki_ooc!(SymPacked(D); budget=1 << 16, nb=8)
    end
end

# The arrays whose pages the SME QR maps anew come from their own mapping, not malloc, and are
# all released (munmap) at the end, also after an error in a step; `_free_array!` frees calloc arrays as before.
@testset "SME QR: arrays mapped anew are not malloc's, and are released" begin
    H = HighPrecisionLinearAlgebra
    a = H._calloc_array(Int16, 1000); b = H._mmap_array(Int64, 300, 7)
    @test all(iszero, a) && all(iszero, b) && size(b) == (300, 7)
    @test (UInt(pointer(b)) in keys(H._MMAPPED)) == Sys.isapple()
    b[end] = 5; H._free_array!(a); H._free_array!(b)
    @test isempty(H._MMAPPED)
    Random.seed!(12)
    for T in (Float64x2, Float64x4), m in (400, 700)
        n0 = H._MMAP_N[]; A = T.(randn(m, m)); F = qr(A)
        @test isempty(H._MMAPPED) && (H._MMAP_N[] > n0) == (Sys.isapple() && has_sme())
        @test Float64(maximum(abs.(Matrix(F.Q) * F.R .- A))) <= 1e-25 * m
    end
end

# svd_refine had `Core.Box`es (σ assigned in two branches, U and V reassigned, all captured by threaded closures): the
# F, G loop ran with dynamic dispatch per element (design/t1_svd.md, 2026-12-12 18:28). The body must have none.
@testset "svd_refine: no boxed variables" begin
    H = HighPrecisionLinearAlgebra
    nbox(f) = count(x -> x isa Expr && x.head === :call && occursin("Core.Box", string(x)),
                    Iterators.flatten(ci.code for ci in code_lowered(f)))
    bodies = [m for m in methods(H.svd_refine) if true]
    kw = [getfield(H, s) for s in names(H; all=true) if occursin("svd_refine", string(s)) && startswith(string(s), "#")]
    total = sum(f -> sum(ci -> count(x -> occursin("Core.Box", string(x)), ci.code), code_lowered(f); init=0), kw; init=0)
    @test !isempty(kw) && total == 0
    Random.seed!(13); A = Float64x2.(randn(60, 60)); U, σ, V, info = H.svd_refine(A)
    @test Float64(maximum(abs.(U * Diagonal(σ) * V' .- A))) <= 1e-28
end

# The left-looking Cholesky from n ≈ 128 with 1 thread (design/t1_chol.md, 2026-12-12 18:45); 2–4 threads use
# `_LA_CHOL_LEFT4` (19:58), more `_LA_CHOL_LEFT`. Run with 1 thread, `cholesky` of n = 200 must equal `chol_lower_crt_left!` (checked in a subprocess).
@testset "cholesky: the left-looking routine from n ≈ 128 with 1 thread" begin
    H = HighPrecisionLinearAlgebra
    nt = Threads.nthreads()
    @test H._chol_left_from() == (nt == 1 ? H._LA_CHOL_LEFT1[] : nt <= 4 ? H._LA_CHOL_LEFT4[] : H._LA_CHOL_LEFT[])
    code = """
        using HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Random
        Random.seed!(4); G = randn(200, 200); A = Float64x2.(G * G' + 200I)
        L = copy(A); chol_lower_crt_left!(L)
        C = cholesky(Symmetric(A, :L))
        print(HighPrecisionLinearAlgebra._chol_left_from(), " ", all(C.L[i, j] == L[i, j] for j in 1:200 for i in j:200))
    """
    out = read(`$(Base.julia_cmd()) -t 1 --project=$(Base.active_project()) --startup-file=no -e $code`, String)
    @test out == "128 true"
end

# `_with_low_qos` lowers the Julia threads' QoS only with many threads (design/t1_product.md, 2026-12-12 18:58): with 1
# (and 4) threads lowering made the products and factorizations slower. `_QOS_LOWER[]` overrides the rule.
@testset "QoS: lowered only with many threads; results the same" begin
    H = HighPrecisionLinearAlgebra
    @test H._QOS_LOWER[] === nothing
    m = H._qos_min_threads()
    @test H._QOS_MIN_THREADS[] == 0 && m == H._fast_cores() >= 2      # the fast (non-efficiency) cores; 6 here
    @test !H._qos_lowers(1) && H._qos_lowers(m) && !H._qos_lowers(m - 1)
    @test all(H._qos_lowers(n) == (n >= m) for n in 1:32)
    on = Sys.isapple() && get(ENV, "HPLA_SME_QOS", "1") != "0"
    qd() = fetch(Threads.@spawn :default H._qos_get())       # a default-pool thread (`_qos_each!` lowers those)
    q = qd()
    Random.seed!(21); A = Float64x2.(randn(500, 500)); B = Float64x2.(randn(500, 500))   # 17 · 500³ > _SME_QOS_WORK
    C = Dict{Bool,Matrix{Float64x2}}()
    try
        for low in (true, false)
            H._QOS_LOWER[] = low
            @test H._qos_lowers(1) == low && H._qos_lowers(64) == low
            on && @test H._with_low_qos(qd) == (low ? H._QOS_UTILITY : q)
            C[low] = mul!(similar(A), A, B)
        end
    finally
        H._QOS_LOWER[] = nothing
    end
    @test C[true] == C[false]
    @test qd() == q && H._QOS_USERS[] == 0 && isempty(H._QOS_OLD)
end

# The left-looking SME LU with the swaps columns outer and no tasks with one slot (design/t1_lu.md, 2026-12-12 18:58):
# the swaps equal rows outer, and `lu!` with 1 thread (inline path) gives the same bits as with this process's threads.
@testset "lu: swaps columns outer, 1-thread inline path same bits" begin
    H = HighPrecisionLinearAlgebra
    Random.seed!(21); A = randn(70, 50); ipiv = [rand(j:70) for j in 1:40]
    for rev in (false, true), cols in (1:50, 3:9)
        R = copy(A)
        for j in (rev ? reverse(5:36) : 5:36), c in cols; p = ipiv[j]; R[j, c], R[p, c] = R[p, c], R[j, c]; end
        B = copy(A); H._swaprows!(B, ipiv, 5:36, cols; rev=rev); @test B == R
    end
    G = rand(Int64, 80, 5, 3); R = copy(G); ip = [rand(j:80) for j in 1:20]
    for m in 1:3, j in 3:20, c in 1:4; q = ip[j]; R[j, c, m], R[q, c, m] = R[q, c, m], R[j, c, m]; end
    H._lu_swap_G!(G, ip, 3, 20, 4); @test G == R
    seen = zeros(Int, 3); H._lu_par(s -> (seen[s] += 1), 3); @test seen == [1, 1, 1]
    seen1 = zeros(Int, 1); H._lu_par(s -> (seen1[s] += 1), 1); @test seen1 == [1]
    H._lu_par(s -> error("not called"), 0)
    if H.has_sme()
        code = """
            using HighPrecisionLinearAlgebra, MultiFloats, LinearAlgebra, Random
            Random.seed!(5); A = Float64x2.(randn(300, 300)) .+ Float64x2.(randn(300, 300)) .* 2.0^-60
            F = lu!(copy(A)); print(hash((map(x -> x._limbs, F.factors), F.ipiv)))
        """
        h1 = read(`$(Base.julia_cmd()) -t 1 --project=$(Base.active_project()) --startup-file=no -e $code`, String)
        Random.seed!(5); A = Float64x2.(randn(300, 300)) .+ Float64x2.(randn(300, 300)) .* 2.0^-60
        F = lu!(copy(A))
        @test h1 == string(hash((map(x -> x._limbs, F.factors), F.ipiv)))
    end
end

# The left-looking SME QR with one thread runs its residues and reconstructions in order, without tasks, and the
# background SME batches in one piece (design/t1_qr.md, 2026-12-12 18:58). `_QR_SEQ[]` forces that path with more
# threads: with `_QR_FUSE[] = false` it must give the same bits as the path with the tasks. With `_QR_FUSE[]` (the
# default; 21:02) the next panel gets all earlier panels in one product and one reconstruction: other roundings, the
# same errors.
@testset "QR left: the one-thread path (in order) gives the same bits" begin
    H = HighPrecisionLinearAlgebra
    if has_sme()
        @test H._qr_seq() == (Threads.nthreads() == 1) && H._QR_FUSE[]
        fr(X) = sqrt(sum(x -> Float64(x)^2, X))
        qrerr(A, F, Tm) = (Q = qr_Q(F, Tm); R = triu(F[1:size(F, 2), :]); (fr(Q * R - A) / fr(A), fr(Q' * Q - I)))
        for (U, prec, m, n) in ((Float64x2, 0, 300, 260), (Float64x3, 0, 280, 280), (BigFloat, 212, 270, 200))
            setprecision(BigFloat, prec > 0 ? prec : precision(BigFloat)) do
                Random.seed!(21); A = U.(randn(m, n)) .+ U.(randn(m, n)) .* U(2.0^-60); u = Float64(eps(U))
                F1 = copy(A); T1 = try H._QR_FUSE[] = false; qr_ozaki!(F1; method=:left) finally H._QR_FUSE[] = true end
                F2 = copy(A); T2 = try H._QR_SEQ[] = true; H._QR_FUSE[] = false; qr_ozaki!(F2; method=:left) finally H._QR_SEQ[] = false; H._QR_FUSE[] = true end
                @test isequal(F1, F2) && isequal(T1, T2)
                F3 = copy(A); T3 = try H._QR_SEQ[] = true; qr_ozaki!(F3; method=:left) finally H._QR_SEQ[] = false end
                e1 = qrerr(A, F1, T1); e3 = qrerr(A, F3, T3)
                @test e3[1] <= 2 * e1[1] + 4u && e3[2] <= 2 * e1[2] + 4u
                @test maximum(abs.(triu(F3) - triu(F1))) <= 64 * u * m * maximum(abs.(A))   # (the same R)
            end
        end
    end
end

@testset "cholesky: the right/left boundary by thread count" begin
    H = HighPrecisionLinearAlgebra
    @test H._chol_left_from(1) == 128 && H._chol_left_from(2) == 300 && H._chol_left_from(4) == 300
    @test H._chol_left_from(5) == H._LA_CHOL_LEFT[] && H._chol_left_from(8) == 600
    @test H._chol_left_from() == H._chol_left_from(Threads.nthreads())
end

# Review 2026-12-12 afternoon N1, N4, N7 (2026-12-13 02:58): the lowest bit of SymPacked (PElem) and PackedMatrix
# (Ptr{BigFloat}) elements is read from their limbs, as for BigFloat (before: "all bits", so no prime was saved for
# packed inputs with short values); one copy of the triangle rounding; msync's flag per system.
@testset "packed elements: lowest bit and needed bits" begin
    H = HighPrecisionLinearAlgebra
    setprecision(BigFloat, 512) do
        Random.seed!(1); n = 24
        A = BigFloat.(randn(n, n)); A = A * A' + n * I
        for X in (A, BigFloat.(Float64.(A)))
            P = SymPacked(X); M = PackedMatrix(n, n); for j in 1:n, i in 1:n; M[i, j] = X[i, j]; end
            @test all(H._lowbit(H._el(P, i, k)) == H._lowbit(X[i, k]) for i in 1:n for k in 1:i)
            @test all(H._lowbit(H._el(M, i, k)) == H._lowbit(X[i, k]) for i in 1:n for k in 1:n)
            nd = H._needed_bits((i, k) -> X[i, k], n, n, Val(false), 512; threaded=false)
            @test H._needed_bits((i, k) -> H._el(P, max(i, k), min(i, k)), n, n, Val(false), 512; threaded=false) == nd
        end
        @test H._needed_bits((i, k) -> H._el(SymPacked(BigFloat.(Float64.(A))), max(i, k), min(i, k)), n, n, Val(false), 512; threaded=false) < 100
        @test H._lowbit(H._el(SymPacked(zeros(BigFloat, 3, 3)), 2, 1)) == typemax(Int)
        B = BigFloat.(randn(6, 6))
        for (u, l) in (('L', true), ('U', false))
            B1 = copy(B); B2 = copy(B); H._round_tri!(B1, u); H._fresh_tri!(B2, l); @test isequal(B1, B2)
        end
    end
    @test H._MS_SYNC == (Sys.isapple() ? 0x10 : Sys.isfreebsd() ? 0 : 4)
end

# Review 2026-12-12 #7, #12, #13 (2026-12-13 02:58): the disk Cholesky with budget=Inf (before: InexactError), the
# rows of the 'U' reflectors of `lmulQ_mt!` for a non-square B, and `eigmin` / `eigmax` / `eigvals(A, irange)` /
# `eigvals(A, vl, vu)` for BigFloat and MultiFloat (before: MethodError).
@testset "review 2026-12-12 #7, #12, #13" begin
    H = HighPrecisionLinearAlgebra
    @test H._ooc_width(Inf, 100, 80, 16) > 10^15 && H._ooc_width(1e30, 100, 80, 16) % 16 == 0
    setprecision(BigFloat, 128) do
        Random.seed!(2); n = 40; A = BigFloat.(randn(n, n)); A = A * A' + I
        L1 = SymPacked(A); L2 = copy(A)
        @test chol_lower_ozaki_ooc!(L1; budget=Inf) && chol_lower_ozaki!(L2)
        @test all(L1[i, j] == L2[i, j] for j in 1:n for i in j:n)
    end
    for T in (Float64x2, BigFloat)
        Random.seed!(3); n = 30; A = T.(randn(n, n)); A = A + A'
        λ = eigvals(Symmetric(A))
        @test issorted(λ) && eigmin(Symmetric(A)) == λ[1] && eigmax(Symmetric(A)) == λ[end]
        @test eigvals(Symmetric(A), 3:5) == λ[3:5]
        @test eigvals(Symmetric(A), λ[2], λ[6]) == λ[3:6]
    end
    Random.seed!(4); m = 12; A = Float64x2.(randn(m, m)); A = A + A'
    Q = H.symtri_mt!(Symmetric(copy(A), :U)).reflectors
    Qm = H.lmulQ_mt!(Q, Matrix{Float64x2}(I, m, m)); B = Float64x2.(randn(m, 3))
    @test maximum(abs.(H.lmulQ_mt!(Q, copy(B)) - Qm * B)) <= 1e3 * eps(Float64x2)
end
