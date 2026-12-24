# Multiple and nearly equal eigenvalues and singular values (instruction answer-audit, item 6; 2026-12-12): the
# refinements keep residual and orthogonality at the rounding level and the eigenvectors within u‖S‖/gap. Before the
# stopping rule took the gaps into account, eigenvalues 1e−10 apart gave orthogonality 6e−60 in Float64x4.
@testset "eigen and svd with multiple and close values" begin
    setprecision(BigFloat, 212) do
        n = 60
        for T in (Float64x2, Float64x4, BigFloat)
            Random.seed!(21); Q = Matrix(qr(T.(rand(n, n) .- 0.5)).Q); P = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
            u = Float64(eps(T)); tol = 50 * n * u
            for (d, gap) in ((vcat(fill(T(1), 6), T.(range(1.5, 2, length=n - 6))), 0.0),
                             (vcat(fill(T(1), 3), fill(T(1.25), 4), T.(range(1.5, 2, length=n - 7))), 0.0),
                             (vcat(T(1) .+ T(1e-6) .* (0:5), T.(range(1.5, 2, length=n - 6))), 1e-6),
                             (vcat(T(1) .+ T(1e-10) .* (0:5), T.(range(1.5, 2, length=n - 6))), 1e-10),
                             (vcat(T(1) .+ T(1e-20) .* (0:5), T.(range(1.5, 2, length=n - 6))), 1e-20))
                gap > 0 && gap < 1e4 * u && continue
                S = Matrix(Symmetric(Q * Diagonal(d) * Q')); nS = opnorm(S, 1)
                F = eigen(Symmetric(S))
                @test opnorm(S * F.vectors - F.vectors * Diagonal(F.values), 1) <= tol * nS
                @test opnorm(F.vectors' * F.vectors - I, 1) <= tol
                p = sortperm(d)
                @test maximum(abs.(F.values - d[p])) <= tol * nS
                if gap > 0
                    C = abs.(F.vectors' * Q[:, p])
                    @test maximum(1 .- [C[i, i] for i in 1:n]) <= 100 * u * Float64(nS) / gap + tol
                end
                # the same values as singular values (A = P diag(d) Qᵀ)
                A = P * Diagonal(d) * Q'
                G = svd(A)
                @test opnorm(G.U * Diagonal(G.S) * G.Vt - A, 1) <= tol * opnorm(A, 1)
                @test opnorm(G.U' * G.U - I, 1) <= tol && opnorm(G.Vt * G.Vt' - I, 1) <= tol
                @test maximum(abs.(G.S - sort(d; rev=true))) <= tol * opnorm(A, 1)
            end
        end
    end
end

# Nonsymmetric eigen with multiple and close real eigenvalues (2026-12-12): before, the corrections between 1×1 blocks
# divided by λᵢ − λⱼ ≈ 1e−15 and a double eigenvalue threw ArgumentError.
@testset "nonsymmetric eigen with multiple and close values" begin
    setprecision(BigFloat, 212) do
        n = 40
        for T in (Float64x2, Float64x4, BigFloat)
            Random.seed!(3); X = T.(rand(n, n) .- 0.5); u = Float64(eps(T)); tol = 50 * n * u
            rot(a, b) = T[a -b; b a]
            for (name, d, gap) in (("double", vcat(T(1), T(1), T.(range(1.5, 2, length=n - 2))), 0.0),
                                   ("triple", vcat(fill(T(1), 3), T.(range(1.5, 2, length=n - 3))), 0.0),
                                   ("2x3", vcat(fill(T(1), 3), fill(T(1.25), 3), T.(range(1.5, 2, length=n - 6))), 0.0),
                                   ("near_1e-12", vcat(T(1), T(1) + T(1e-12), T.(range(1.5, 2, length=n - 2))), 1e-12),
                                   ("near_1e-20", vcat(T(1), T(1) + T(1e-20), T(1) + 2 * T(1e-20), T.(range(1.5, 2, length=n - 3))), 1e-20))
                gap > 0 && gap < 1e4 * u && continue
                A = X * Diagonal(d) / X; nA = opnorm(A, 1)
                F = eigen(A)
                @test eltype(F.values) == T
                @test opnorm(A * F.vectors - F.vectors * Diagonal(F.values), 1) <= tol * nA
                @test maximum(abs.(sort(F.values) - sort(d))) <= tol * nA
            end
            # complex pairs and a double real value together
            B = zeros(T, n, n)
            B[1:2, 1:2] = rot(T(1), T(1) / 2); B[3:4, 3:4] = rot(T(-1), T(2))
            B[5, 5] = B[6, 6] = T(3) / 4
            for i in 7:n; B[i, i] = T(1) + T(i) / n; end
            A = X * B / X; nA = opnorm(A, 1)
            F = eigen(A)
            @test eltype(F.values) == Complex{T}
            @test opnorm(A * F.vectors - F.vectors * Diagonal(F.values), 1) <= tol * nA
            @test count(λ -> abs(λ - T(3) / 4) <= tol * nA, F.values) == 2
            @test count(λ -> abs(λ - complex(T(1), T(1) / 2)) <= tol * nA, F.values) == 1
        end
    end
end

# E of eigen_refine and (C + Cᵀ)/2 by 32 × 32 tiles (2026-12-12 21:33, design/t1_eigen.md): the same bits as the
# formulas entry by entry, for sizes at and around the tile edges, with separated and clustered values.
@testset "eigen_refine: E and _sym by tiles, same bits" begin
    Hm = HighPrecisionLinearAlgebra
    setprecision(BigFloat, 256) do
        for T in (Float64x4, BigFloat), n in (1, 2, 31, 32, 33, 64, 70)
            Random.seed!(n); S = T.(rand(n, n) .- 0.5); R = T.((rand(n, n) .- 0.5) .* 1e-10)
            λ = T.(sort(rand(n))); n > 3 && (λ[2] = λ[3])          # one pair inside δ
            δ = 1e-12
            Eref = Matrix{T}(undef, n, n)
            for j in 1:n, i in 1:j
                if i != j && abs(Float64(λ[j]) - Float64(λ[i])) > δ
                    e = (S[i, j] + λ[j] * R[i, j]) / (λ[j] - λ[i])
                    Eref[i, j] = e; Eref[j, i] = R[i, j] - e
                else
                    Eref[i, j] = Hm._half(R[i, j]); i == j || (Eref[j, i] = Hm._half(R[j, i]))
                end
            end
            E, m = T === BigFloat ? Hm._eig_E!(Hm._bf_mat(256, n, n), S, R, λ, δ, n, true) : Hm._eig_E(S, R, λ, δ, n, true)
            @test all(isequal.(E, Eref))
            @test m === Hm._maxabs(Eref)                    # max|E| from the tiles (22:05)
            if T === BigFloat                               # Float64 of the limbs, and ‖I − G‖ in the pass of I − G
                @test all(x -> Hm._f64(x) === Float64(x), S) && all(x -> Hm._f64(x) === Float64(x), E)
                G = deepcopy(S); nG = Hm._I_minus_frob!(G, zeros(n))
                @test all(isequal.(G, Hm._I_minus(S))) && nG === Hm._frob(Float64, G)
            end
            Sref = [i == j ? S[i, i] : Hm._half(S[min(i, j), max(i, j)] + S[max(i, j), min(i, j)]) for i in 1:n, j in 1:n]
            @test all(isequal.(Hm._sym(S, Hm._half), Sref))
            T === BigFloat && @test all(isequal.(Hm._sym!(deepcopy(S)), Sref))
        end
    end
end

# Four equal singular values and three of 1e−12 (n = 100, Float64 entries, so gaps of ~1e−16 at full precision)
# (2026-12-12 21:33): corr stayed at ~2e−17 to maxit = 30 in Float64x2 and `svd!` fell back to GenericLinearAlgebra.
# Float64x4 and BigFloat went to maxit as well until gaps were also taken at the values' precision above √(nu)‖A‖
# (two values 1.25e−16 apart round to one Float64; design/t1_svd.md 21:33, 22:05).
@testset "svd of a clustered matrix with tiny values: no fallback ($T)" for T in (Float64x2, Float64x4, BigFloat)
    setprecision(BigFloat, 512) do
        Random.seed!(5); n = 100
        Q1 = Matrix(qr(randn(n, n)).Q); Q2 = Matrix(qr(randn(n, n)).Q)
        s = [range(2.0, 1.0; length=n)...]; s[10:13] .= 1.5; s[end-2:end] .= [1e-12, 2e-12, 3e-12]
        A = T.(Q1 * Diagonal(s) * Q2'); u = Float64(eps(T)); nA = Float64(opnorm(A, 1)); tol = 50 * n * u
        U, σ, V, info = svd_refine(A)
        @test info.iters < 30
        @test opnorm(U' * U - I, 1) <= tol && opnorm(V' * V - I, 1) <= tol
        @test opnorm(U * Diagonal(σ) * V' - A, 1) <= tol * nA
        G = svd(A)
        @test sort(G.S) == sort(σ)                  # the refined values, not GenericLinearAlgebra's
    end
end

# Four ones and three equal values 1e−12 built in the working type (A = P diag(d) Qᵀ, design/t1_svd.md 23:28): U_J = A V_J / σ
# for the equal small values kept ‖UᵀU − I‖ at ~1e12 u, so maxit = 30 and `svd!` fell back (Float64x2, x4, BigFloat 512).
@testset "svd of equal tiny values built in the type: no fallback ($T)" for T in (Float64x2, Float64x4, BigFloat)
    setprecision(BigFloat, 512) do
        n = 60
        Random.seed!(21); Q = Matrix(qr(T.(rand(n, n) .- 0.5)).Q); P = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
        d = vcat(fill(T(1), 4), fill(T(1e-12), 3), T.(range(1.5, 2, length=n - 7)))
        A = P * Diagonal(d) * Q'; u = Float64(eps(T)); nA = Float64(opnorm(A, 1)); tol = 50 * n * u
        U, σ, V, info = svd_refine(A)
        @test info.iters <= 8
        @test opnorm(U' * U - I, 1) <= tol && opnorm(V' * V - I, 1) <= tol
        @test opnorm(U * Diagonal(σ) * V' - A, 1) <= tol * nA
        @test maximum(abs.(σ - sort(d; rev=true))) <= tol * nA
        G = svd(A)
        @test sort(G.S) == sort(σ)                  # the refined values, not GenericLinearAlgebra's
        @test HP._SVD_SMALL[]
    end
end

# The edges of the cluster rules of svd_refine (design/t1_svd.md 23:58), A = P diag(d) Qᵀ built in each type, n = 60.
# Two values at σ = 1 that are 0.3τ and τ apart (τ = √(nu)‖A‖, so they stay a cluster): s_c² = μ0² + μ_c·sc unscaled the
# cluster eigenvalues with the Float64 rounding of 1/sc and kept ‖UᵀU − I‖ at ~1e16 u (Float64x4) and ~1e61 u (BigFloat 512)
# to maxit = 30 (`_SVD_UNSCALE`). Three equal values at 0.1, 1 and 2 times ‖A‖/n, on both sides of the `_SVD_SMALL` threshold.
# Values s, s, s + g with s = 0.01 (rotation branch) and g = 0.3 and 1 times the τ of the scaled 3 × 3 problem: the same
# rounding in that depth-1 problem kept ‖UᵀU − I‖ at ~1e15 u (x4) and ~1e60 u (BigFloat) to maxit = 30 (`_SVD_UNSCALE_ALL`).
# Float64x2 (gaps at the Float64 rounding of the 3 × 3 problem): 30 iterations before, 12 now on Apple M6 (29 on an x86
# CPU with AVX-512 IFMA, at the same accuracy, so only the bound of maxit = 30 is tested for this type). svd_refine returns σ sorted at
# full precision (`_SVD_SORTFULL`, 01:06): the pairs, equal in Float64, came back in the wrong order before.
@testset "svd at the edges of the cluster rules ($T)" for T in (Float64x2, Float64x4, BigFloat)
    setprecision(BigFloat, 512) do
        n = 60; u = Float64(eps(T)); tol = 50 * n * u
        Random.seed!(21); Q = Matrix(qr(T.(rand(n, n) .- 0.5)).Q); P = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
        rest2 = T.(range(1.5, 2, length=n - 2)); rest3 = T.(range(1.5, 2, length=n - 3))
        τ = sqrt(n * u) * sqrt(sum(x -> Float64(x)^2, rest2) + 2); r3 = sqrt(sum(x -> Float64(x)^2, rest3))
        g1 = 0.01 * sqrt(3) * sqrt(3 * u)        # τ of the 3 × 3 problem, in A's units
        for (d, itmax) in ((vcat(T(1), T(1) + T(0.3τ), rest2), 8), (vcat(T(1), T(1) + T(τ), rest2), 8),
                           ((vcat(fill(T(f * r3 / n), 3), rest3), 8) for f in (0.1, 1.0, 2.0))...,
                           ((vcat(T(0.01), T(0.01), T(0.01) + T(f * g1), rest3), T === Float64x2 ? 30 : 8) for f in (0.3, 1.0))...)
            A = P * Diagonal(d) * Q'; nA = Float64(opnorm(A, 1))
            U, σ, V, info = svd_refine(A)
            @test info.iters <= itmax
            @test opnorm(U' * U - I, 1) <= tol && opnorm(V' * V - I, 1) <= tol
            @test opnorm(U * Diagonal(σ) * V' - A, 1) <= tol * nA
            @test maximum(abs.(sort(σ; rev=true) - sort(d; rev=true))) <= tol * nA
            @test issorted(σ; rev=true)             # at full precision (`_SVD_SORTFULL`; the pairs tie in Float64)
            G = svd(A)
            # the refined values, not GenericLinearAlgebra's, which `svd` uses after maxit = 30 iterations
            @test info.iters < 30 ? G.S == σ : maximum(abs.(G.S - σ)) <= tol * nA
        end
        @test HP._SVD_UNSCALE[] && HP._SVD_UNSCALE_ALL[] && HP._SVD_SMALL[] && HP._SVD_FULLGAP[] && HP._SVD_SORTFULL[]
    end
end

# eigen_refine returns λ sorted at full precision (`_EIG_SORTFULL`, design/t1_svd.md 01:36). Values equal in Float64 came
# back in the order of their columns: three ones and four values 1.25 (rounding-level differences; Float64x2, BigFloat),
# and two values 0.3τ apart from an X0 with their columns swapped (Float64x4, BigFloat). eigen gives the same values.
@testset "eigen_refine sorts λ at full precision ($T)" for T in (Float64x2, Float64x4, BigFloat)
    setprecision(BigFloat, 512) do
        n = 60; u = Float64(eps(T)); tol = 50 * n * u
        Random.seed!(21); Q = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
        rest2 = T.(range(1.5, 2, length=n - 2)); τ = sqrt(n * u) * sqrt(sum(x -> Float64(x)^2, rest2) + 2)
        for d in (vcat(fill(T(1), 3), fill(T(1.25), 4), T.(range(1.5, 2, length=n - 7))), vcat(T(1), T(1) + T(0.3τ), rest2))
            A = Matrix(Symmetric(Q * Diagonal(d) * Q')); nA = Float64(opnorm(A, 1))
            λ, X, info = eigen_refine(A)
            @test issorted(λ)
            @test eigen(Symmetric(A)).values == λ
            X0 = copy(X); X0[:, [1, 2]] = X[:, [2, 1]]            # the two smallest swapped
            λ2, X2, _ = eigen_refine(A; X0)
            @test issorted(λ2)
            @test opnorm(A * X2 - X2 * Diagonal(λ2), 1) <= tol * nA && opnorm(X2' * X2 - I, 1) <= tol
            @test maximum(abs.(λ2 - sort(d))) <= tol * nA
        end
        @test HP._EIG_SORTFULL[]
    end
end

# The refinement's products write their work arrays (`_CRT_FROM`: C ← −t, C ← X − t) instead of filling them with +0 or a
# copy of X first: the same bits, also with exact zeros, −0 and zero rows in the products (design/t1_eigen.md 22:28).
@testset "BigFloat refinement without filling the product outputs: same bits" begin
    same(a, b) = all(isequal(x, y) && precision(x) == precision(y) for (x, y) in zip(a, b))
    function both(f)
        HP._BF_NOFILL[] = false; r0 = try f() finally HP._BF_NOFILL[] = true end
        r1 = f()
        all(x isa AbstractArray{BigFloat} ? same(x, y) : isequal(x, y) for (x, y) in zip(r0, r1))
    end
    setprecision(BigFloat, 256) do
        Random.seed!(7); n = 260; h = n ÷ 2
        A = BigFloat.(randn(n, n)); A = (A + A') / 2
        Z = copy(A); Z[1:h, h+1:end] .= BigFloat(-0.0); Z[h+1:end, 1:h] .= BigFloat(-0.0); Z[1:h, 1:h] .*= 3
        D = copy(Z); D[:, 1:3] .= 0; D[1:3, :] .= 0
        X0 = Matrix{BigFloat}(eigen(Symmetric(Float64.(Z))).vectors); X0[iszero.(X0)] .= BigFloat(-0.0)
        for M in (A, Z, D)
            @test both(() -> eigen_refine(M))
            @test both(() -> svd_refine(M))
        end
        @test both(() -> eigen_refine(Z; X0))
        @test both(() -> eigen_refine(A, A * A' / n + I))
        @test HP._BF_NOFILL[] && HP._CRT_FROM[] === nothing
    end
end

# svd_refine folds max|F|, max|G| into the F, G tiles and (MultiFloat) forms I − UᵀU, I − VᵀV in the products' arrays with
# their norms in the same pass (`_SVD_FOLD`, design/t1_svd.md 22:58): the same bits and iteration counts.
@testset "svd_refine with the O(n²) passes folded: same bits" begin
    key(a::AbstractArray{BigFloat}) = [(precision(x), x) for x in a]
    key(a::AbstractArray{<:MultiFloat}) = [x._limbs for x in a]
    key(x) = x
    function both(A)
        HP._SVD_FOLD[] = false; r0 = try svd_refine(A) finally HP._SVD_FOLD[] = true end
        r1 = svd_refine(A)
        all(isequal(key(x), key(y)) for (x, y) in zip(r0, r1))
    end
    for T in (Float64x2, Float64x4, BigFloat)
        setprecision(BigFloat, 256) do
            Random.seed!(11); n = 150
            A = T.(rand(n, n) .- 0.5)
            Q = Matrix(qr(T.(rand(n, n) .- 0.5)).Q)
            d = vcat(fill(T(1), 4), fill(T(1e-12), 3), T(1) .+ T(1e-10) .* (1:5), T.(range(1.5, 2, length=n - 12)))
            @test both(A)
            @test both(Q * Diagonal(d) * A')
            # the maximum from the tiles is `_maxabs`'s
            Fm = T.(randn(n, n)); Gm = T.(randn(n, n)); R = T.(randn(n, n)) / 1000; S = T.(randn(n, n)) / 1000
            σ = T.(sort(rand(n); rev=true)); Tt = T.(randn(n, n)) / 1000
            _, _, m = HP._svd_fg!(Fm, Gm, Tt, R, S, σ, 1e-3, Inf, true)
            @test isequal(m, max(HP._maxabs(Fm), HP._maxabs(Gm)))
        end
    end
    @test HP._SVD_FOLD[]
end

# Spectra clustered at many scales (2026-12-25): every iteration solved the nested clusters again, more than 1000 problems
# at n = 60. `eigen_refine` now starts again from the direct method after `_EIG_MAX_NESTED` of them.
@testset "eigen and svd of spectra clustered at many scales" begin
    n = 60
    for (T, bits) in ((BigFloat, 256), (HP.WideFloat{6}, 256), (Float64x4, 212))
        setprecision(BigFloat, bits) do
            u = Float64(eps(T)); tol = 50 * n * u
            H = [one(BigFloat) / (i + j - 1) for i in 1:n, j in 1:n] + 5I
            A = T.(H)
            λ, X, info = eigen_refine(A)
            @test info.iters <= 6 && issorted(λ)
            @test opnorm(A * X - X * Diagonal(λ), 1) <= tol * opnorm(A, 1) && opnorm(X' * X - I, 1) <= tol
            F = svd(A)
            @test opnorm(F.U * Diagonal(F.S) * F.Vt - A, 1) <= tol * opnorm(A, 1) && opnorm(F.U' * F.U - I, 1) <= tol
            # A x = λ B x with the same values
            L = LowerTriangular([i == j ? one(BigFloat) + i : BigFloat(1) / (i + 2j) for i in 1:n, j in 1:n])
            sym(M) = Matrix(Symmetric(M, :L))
            B = T.(sym(L * L')); C = T.(sym(L * H * L'))
            μ, Y, info = eigen_refine(C, B)
            @test info.iters <= 8 && issorted(μ)
            @test opnorm(C * Y - B * Y * Diagonal(μ), 1) <= tol * opnorm(C, 1) * opnorm(Y, 1) && opnorm(Y' * B * Y - I, 1) <= 100 * tol
        end
    end
end
