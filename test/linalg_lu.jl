# LinearAlgebra's lu!/lu/\\/det/inv on MultiFloat and BigFloat matrices go to lu_ozaki! (src/factor/ldiv.jl, 2026-12-12).
@testset "LinearAlgebra lu through lu_ozaki!" begin
    setprecision(BigFloat, 212) do
        for T in (Float64x2, Float64x4, BigFloat), (m, n) in ((40, 40), (300, 300), (120, 70), (70, 120), (8, 8))
            A = T.(rand(m, n) .- 0.5); A0 = T === BigFloat ? deepcopy(A) : copy(A)
            F = lu(A)
            @test F isa LU{T}
            @test A == A0                                     # the input (and, for BigFloat, its element objects) unchanged
            tol = 200 * max(m, n) * eps(T)
            @test opnorm(Matrix(F.L * F.U - A[F.p, :]), 1) <= tol * opnorm(A, 1)
            G = LinearAlgebra.generic_lufact!(T === BigFloat ? deepcopy(A) : copy(A))
            @test opnorm(Matrix(G.L * G.U - A[G.p, :]), 1) <= tol * opnorm(A, 1)
            if m == n
                b = T.(rand(n)); x = A \ b
                @test norm(A * x - b, Inf) <= tol * opnorm(A, Inf) * norm(x, Inf)
                @test abs(det(A) - det(G)) <= tol * abs(det(G)) * n
                @test opnorm(Matrix(A * inv(A) - I), 1) <= tol * cond(Float64.(A), 1) * 10
            end
        end
        for T in (Float64x2, Float64x4, BigFloat)              # lu! on a strided view, factors in place
            B = T.(rand(600, 300) .- 0.5); V = view(B, 1:2:600, :); A = copy(V)
            F = lu!(V)
            @test F.factors === V
            @test opnorm(Matrix(F.L * F.U - A[F.p, :]), 1) <= 200 * 300 * eps(T) * opnorm(A, 1)
        end
        for T in (Float64x2, BigFloat), n in (40, 300)        # a zero column: SingularException, or info with check = false
            A = T.(rand(n, n) .- 0.5); A[:, 7] .= 0
            @test_throws SingularException lu(A)
            F = lu(A; check=false)
            @test !issuccess(F)
            @test F.info > 0
        end
        A = Float64x2.(rand(40, 40)); A[3, 5] = Float64x2(NaN)
        @test_throws ArgumentError lu(A)
    end
end

# Residue-form solves with many right-hand sides (src/factor/trsm_res.jl): against the recursion (`_TRSM_RES` off),
# shapes not a multiple of the block row, 1, few and many columns, and a column that is rescaled.
@testset "residue-form many-RHS triangular solves" begin
    H = HighPrecisionLinearAlgebra
    if H.has_sme()
        setprecision(BigFloat, 212) do
            old = (H._TRSM_RES[], H._TRSM_RES_NB[], H._TRSM_RES_ALL[], H._TRSM_RES_PART[], H._TRSM_RES_DROP[])
            try
                # off by default (07:28: rows far below X's column scale); on for this testset
                @test !old[1] && !H._trsm_res_use(Float64x3.(rand(100, 70)), 100)
                H._TRSM_RES[] = true
                # the element types: all MultiFloat and BigFloat when on; Float64x2 and Float64x3 only with
                # `_TRSM_RES_ALL[] = false`
                @test old[3] && H._trsm_res_type(Float64x4) && H._trsm_res_type(BigFloat) && !H._trsm_res_type(Float64)
                H._TRSM_RES_ALL[] = false
                @test H._trsm_res_type(Float64x2) && H._trsm_res_type(Float64x3)
                @test !H._trsm_res_type(Float64x4) && !H._trsm_res_type(BigFloat) && !H._trsm_res_type(Float64)
                Bx = Float64x4.(rand(100, 70)); @test !H._trsm_res_use(Bx, 100)
                Bx = Float64x3.(rand(100, 70)); @test H._trsm_res_use(Bx, 100)
                H._TRSM_RES_ALL[] = true                      # the residue form for every type below
                for T in (Float64x2, Float64x4, BigFloat), n in (203, 64), m in (1, 3, 70), nb in (32, 8)
                    H._TRSM_RES_NB[] = nb
                    A = T.(rand(n, n) .- 0.5); F = copy(A); H.lu_ozaki!(F)
                    B = T.(rand(n, m) .- 0.5)
                    @test H._trsm_res_use(B, n) == (m >= H._TRSM_RES_MIN_COLS[] && n > nb)
                    for up in (false, true)
                        Tm = up ? UpperTriangular(F) : UnitLowerTriangular(F)
                        X = Dict{Bool,Any}()
                        for r in (false, true)
                            H._TRSM_RES[] = r; Y = T === BigFloat ? deepcopy(B) : copy(B)
                            up ? H.trsm_upper!(Y, F) : H.trsm_lower_unit!(Y, F); X[r] = Y
                            @test maximum(abs, Tm * Y - B) <= 50 * n * eps(T) * opnorm(Matrix(Tm), Inf) * maximum(abs, Y)
                        end
                        @test maximum(abs, X[true] - X[false]) <= 1e4 * n * eps(T) * maximum(abs, X[false])
                    end
                end
                # a column whose solution exceeds its scale (B's column maximum + 8 bits): rescaled, still accurate
                for T in (Float64x4, BigFloat)
                    H._TRSM_RES[] = true; H._TRSM_RES_NB[] = 32
                    n = 160; L = T.(Matrix(1.0I, n, n)); for i in 2:n; L[i, i-1] = T(-2); end   # X = 2^(i−1) growth
                    B = T.(rand(n, 80) .- 0.5); B[1, 5] = T(1); B[2:end, 5] .= 0
                    c0 = H._TRSM_RES_RESCALED[]
                    Y = T === BigFloat ? deepcopy(B) : copy(B); H.trsm_lower_unit!(Y, L)
                    @test H._TRSM_RES_RESCALED[] > c0
                    @test all(i -> Y[i, 5] == T(2)^(i - 1), 1:n)
                    @test maximum(abs, UnitLowerTriangular(L) * Y - B) <= 50 * n * eps(T) * 3 * maximum(abs, Y)
                end
                # graded B (row i scaled by 2^(∓i/8)), rows growing in the solve direction (upper: B decreasing downward;
                # lower: increasing): the error of every row relative to the row, against the recursion (docs/design/t1_lu.md
                # 05:28 and 05:58; with the column scales from B's maxima the first solved rows lost about n/8 bits)
                H._TRSM_RES_NB[] = 32
                for T in (Float64x2, Float64x4, BigFloat), up in (true, false)
                    n = 300; A = T.(rand(n, n) .- 0.5); F = copy(A); H.lu_ozaki!(F)
                    B = T.(rand(n, 64) .- 0.5) .* T.(2.0 .^ ((up ? -1 : 1) .* (0:n-1) ./ 8))
                    H._TRSM_RES[] = false; Y0 = T === BigFloat ? deepcopy(B) : copy(B)
                    up ? H.trsm_upper!(Y0, F) : H.trsm_lower_unit!(Y0, F)
                    H._TRSM_RES[] = true; Y = T === BigFloat ? deepcopy(B) : copy(B)
                    up ? H.trsm_upper!(Y, F) : H.trsm_lower_unit!(Y, F)
                    @test all(i -> maximum(abs, Y[i, :] - Y0[i, :]) <= 1e3 * n * eps(T) * maximum(abs, Y0[i, :]), 1:n)
                    # extra bits of the X residues (`_TRSM_RES_EXTRA`, 06:28): chosen for these B, none for random B; the
                    # form without them (rescales only) as accurate
                    ps = min(H._trsm_res_part(T), 32)
                    E = H._trsm_res_extra(B, up, ps, 30)
                    @test E > 0 && E % 16 == 0 && E <= H._TRSM_RES_EXTRA_MAX[]
                    @test H._trsm_res_extra(T.(rand(n, 64) .- 0.5), up, ps, 30) == 0
                    H._TRSM_RES_EXTRA[] = false
                    @test H._trsm_res_extra(B, up, ps, 30) == 0
                    Y = T === BigFloat ? deepcopy(B) : copy(B); up ? H.trsm_upper!(Y, F) : H.trsm_lower_unit!(Y, F)
                    H._TRSM_RES_EXTRA[] = true
                    @test all(i -> maximum(abs, Y[i, :] - Y0[i, :]) <= 1e3 * n * eps(T) * maximum(abs, Y0[i, :]), 1:n)
                end
                # diagonal blocks in parts updated through the exact sums (`_TRSM_RES_PART`): Float64x2 and Float64x3 in one
                # part; parts of 4, 8, 12 (12, 12, 8) and 16 rows against the recursion; 32 rows: the whole block
                H._TRSM_RES_PART[] = 0
                @test H._trsm_res_part(Float64x2) >= 32 && H._trsm_res_part(Float64x3) >= 32
                @test H._trsm_res_part(Float64x4) == 16 && H._trsm_res_part(BigFloat) == 8
                H._TRSM_RES_NB[] = 32
                for T in (Float64x4, BigFloat), (n, m) in ((203, 70), (100, 64)), up in (false, true)
                    A = T.(rand(n, n) .- 0.5); F = copy(A); H.lu_ozaki!(F)
                    B = T.(rand(n, m) .- 0.5); Tm = up ? UpperTriangular(F) : UnitLowerTriangular(F)
                    H._TRSM_RES[] = false; Y0 = T === BigFloat ? deepcopy(B) : copy(B)
                    up ? H.trsm_upper!(Y0, F) : H.trsm_lower_unit!(Y0, F)
                    H._TRSM_RES[] = true
                    for ps in (4, 8, 12, 16, 32)
                        H._TRSM_RES_PART[] = ps; Y = T === BigFloat ? deepcopy(B) : copy(B)
                        up ? H.trsm_upper!(Y, F) : H.trsm_lower_unit!(Y, F)
                        @test maximum(abs, Tm * Y - B) <= 50 * n * eps(T) * opnorm(Matrix(Tm), Inf) * maximum(abs, Y)
                        @test maximum(abs, Y - Y0) <= 1e4 * n * eps(T) * maximum(abs, Y0)
                    end
                    @test_throws ArgumentError (H._TRSM_RES_PART[] = 6; up ? H.trsm_upper!(copy(B), F) : H.trsm_lower_unit!(copy(B), F))
                    H._TRSM_RES_PART[] = 0
                end
                # recursive LU of A with spread rows (one row 2^60, rows 2^(−i/8)): L is graded too, so A12 with parts far
                # below the rows before them is split as in the recursion (`_TRSM_RES_DROP`, 07:28); every row of P A − L U
                # as small as with the recursion (06:58 form: 9.6–163×). Random A: no drop, the bits of the 06:58 form.
                @test old[5] >= 0
                H._TRSM_RES_NB[] = 32; H._TRSM_RES_PART[] = 0; H._TRSM_RES[] = true
                for T in (Float64x2, BigFloat), kind in (:huge, :graded)
                    n = 200; A = T.(rand(n, n) .- 0.5)
                    kind === :huge ? (A[70, :] .*= T(2)^60) : (A .*= T.(2.0 .^ (-(0:n-1) ./ 8)))
                    rerr = Dict{Bool,Vector{Float64}}()
                    for r in (false, true)
                        H._TRSM_RES[] = r; H._TRSM_RES_DROP[] = old[5]; d0 = H._TRSM_RES_DROPS[]
                        F = copy(A); p, _ = H.lu_ozaki!(F; method=:recursive)
                        r && @test H._TRSM_RES_DROPS[] > d0
                        P = collect(1:n); for j in 1:n; P[j], P[p[j]] = P[p[j]], P[j]; end
                        R = A[P, :] - UnitLowerTriangular(F) * UpperTriangular(F)
                        rerr[r] = [Float64(maximum(abs, R[i, :]) / maximum(abs, A[P[i], :])) for i in 1:n]
                    end
                    @test all(rerr[true] .<= 4 .* rerr[false] .+ 10 * n * Float64(eps(T)))
                end
                for T in (Float64x4, BigFloat)
                    A = T.(rand(200, 200) .- 0.5); d0 = H._TRSM_RES_DROPS[]
                    F = Dict(d => (H._TRSM_RES_DROP[] = d; F = copy(A); H.lu_ozaki!(F; method=:recursive); F) for d in (-1, old[5]))
                    @test H._TRSM_RES_DROPS[] == d0 && isequal(F[-1], F[old[5]])
                end
                H._TRSM_RES_DROP[] = old[5]
                # lu_solve! and inv_ozaki with many columns, the switch on and off
                for T in (Float64x4, BigFloat)
                    A = T.(rand(150, 150) .- 0.5)
                    Z = Dict(r => (H._TRSM_RES[] = r; H.inv_ozaki(A)) for r in (false, true))
                    @test maximum(abs, Z[true] - Z[false]) <= 1e6 * eps(T) * maximum(abs, Z[false])
                    @test opnorm(Matrix(A * Z[true] - I), Inf) <= 1e5 * eps(T) * opnorm(A, Inf) * opnorm(Z[true], Inf)
                end
            finally
                H._TRSM_RES[], H._TRSM_RES_NB[], H._TRSM_RES_ALL[], H._TRSM_RES_PART[], H._TRSM_RES_DROP[] = old
            end
        end
    end
end

# lu_solve! with many right-hand sides on A whose columns span 2^±40 (07:58): the upper solve scales U's columns by
# powers of 2 (`_LU_SOLVE_SCALE`), so the residue products see well-scaled rows of X. Rows of X close to the one-RHS
# solves; well-scaled A keeps the bits.
@testset "lu_solve! many RHS, column-graded A" begin
    H = HighPrecisionLinearAlgebra
    old = (H._LU_SOLVE_SCALE[], H._MATMUL[], H._TRSM_RES[])
    try
        setprecision(BigFloat, 212) do
            for T in (Float64x2, BigFloat), res in (false, true)
                n = 160; m = 64; rng = Xoshiro(3)
                A = T.((rand(rng, n, n) .- 0.5) .* exp2.(rand(rng, -40:40, n))'); B = T.(rand(rng, n, m) .- 0.5)
                F = copy(A); p, _ = H.lu_ozaki!(F; method=:recursive)
                X1 = similar(B, n, 8)                  # one right-hand side at a time (scalar products)
                for c in 1:8; x = B[:, c]; T === BigFloat && (x = map(y -> y + 0, x)); H.lu_solve!(x, F, p); X1[:, c] = x; end
                H._TRSM_RES[] = res; H._MATMUL[] = :ozaki
                d = Dict{Bool,Float64}()
                for sc in (false, true)
                    H._LU_SOLVE_SCALE[] = sc
                    X = H.lu_solve!(T === BigFloat ? map(y -> y + 0, B) : copy(B), F, p)
                    d[sc] = maximum(Float64(maximum(abs, X[i, 1:8] - X1[i, :]) / maximum(abs, X1[i, :])) for i in 1:n)
                end
                H._MATMUL[] = old[2]; H._TRSM_RES[] = old[3]; H._LU_SOLVE_SCALE[] = old[1]
                @test d[true] <= 100 * n * Float64(eps(T))
                # the products without D lose bits here; with IFMA they keep about 50 bits more than the 212 of BigFloat
                @test d[false] >= 1e3 * d[true] || (H.has_ifma() && T === BigFloat && d[false] <= 100 * n * Float64(eps(T)))
            end
            # 08:58: the scaling sits in `trsm_upper!`, so direct calls and `ldiv!(UpperTriangular(U), B)` get it too
            for T in (Float64x2, BigFloat)
                n = 160; m = 64; rng = Xoshiro(6)
                U = T.(triu(rand(rng, n, n) .- 0.5) .* exp2.(rand(rng, -40:40, n))'); for j in 1:n; U[j, j] += sign(U[j, j]) * abs(U[j, j]) * 2; end
                B = T.(rand(rng, n, m) .- 0.5)
                X1 = similar(B, n, 8)
                for c in 1:8; x = B[:, c:c]; T === BigFloat && (x = map(y -> y + 0, x)); H.trsm_upper!(x, U); X1[:, c] = x; end
                H._MATMUL[] = :ozaki
                d = Dict{Bool,Float64}()
                for sc in (false, true)
                    H._LU_SOLVE_SCALE[] = sc
                    X = H.trsm_upper!(T === BigFloat ? map(y -> y + 0, B) : copy(B), U)
                    d[sc] = maximum(Float64(maximum(abs, X[i, 1:8] - X1[i, :]) / maximum(abs, X1[i, :])) for i in 1:n)
                    sc && @test isequal(X, ldiv!(UpperTriangular(U), T === BigFloat ? map(y -> y + 0, B) : copy(B)))
                end
                H._MATMUL[] = old[2]; H._LU_SOLVE_SCALE[] = old[1]
                @test d[true] <= 100 * n * Float64(eps(T))
                @test d[false] >= 1e3 * d[true]
            end
            for T in (Float64x4, BigFloat)              # well-scaled A: D = I, the same bits
                A = T.(rand(Xoshiro(4), 200, 200) .- 0.5); B = T.(rand(Xoshiro(5), 200, 80) .- 0.5)
                F = copy(A); p, _ = H.lu_ozaki!(F)
                X = Dict(sc => (H._LU_SOLVE_SCALE[] = sc; H.lu_solve!(T === BigFloat ? map(y -> y + 0, B) : copy(B), F, p)) for sc in (false, true))
                @test isequal(X[false], X[true])
                X = Dict(sc => (H._LU_SOLVE_SCALE[] = sc; H.trsm_upper!(T === BigFloat ? map(y -> y + 0, B) : copy(B), F)) for sc in (false, true))
                @test isequal(X[false], X[true])
            end
            # 09:28: U is scanned only when some product can be an Ozaki product or the residue form is used
            # (`_trsm_upper_ozaki`); with plain products D changes nothing, so the gate keeps the bits
            H._LU_SOLVE_SCALE[] = true
            for T in (Float64x2, BigFloat), mm in (:naive, :ozaki, :auto), m in (2, 8, 64)
                n = 160; rng = Xoshiro(7)
                U = T.(triu(rand(rng, n, n) .- 0.5) .* exp2.(rand(rng, -40:40, n))'); for j in 1:n; U[j, j] += sign(U[j, j]) * abs(U[j, j]) * 2; end
                B = T.(rand(rng, n, m) .- 0.5); leaf = H._trsm_leaf(T, m)
                H._MATMUL[] = mm
                g = H._trsm_upper_ozaki(B, U, leaf)
                mm === :naive && !H._TRSM_RES[] && @test !g
                mm === :ozaki && @test g == (n > leaf)
                X = Dict(gt => (H._LU_SOLVE_SCALE_GATE[] = gt; H.trsm_upper!(T === BigFloat ? map(y -> y + 0, B) : copy(B), U)) for gt in (false, true))
                H._LU_SOLVE_SCALE_GATE[] = true
                @test isequal(X[false], X[true])
            end
            H._MATMUL[] = old[2]
        end
    finally
        H._LU_SOLVE_SCALE[], H._MATMUL[], H._TRSM_RES[] = old
        H._LU_SOLVE_SCALE_GATE[] = true
    end
end

# inv_ozaki on A whose rows span 2^±40 (09:28): column k of L⁻¹ P below its 1 is r_i/r_k smaller, and the products
# rounded those rows at the scale of the 1. The lower solve of lu_solve! scales by the row maxima of U
# (`_LU_SOLVE_ROWS`). Columns close to the one-RHS solves (scalar); well-scaled A keeps the bits.
@testset "inv_ozaki, row-graded A" begin
    H = HighPrecisionLinearAlgebra
    old = (H._LU_SOLVE_ROWS[], H._MATMUL[], H._TRSM_RES[])
    try
        setprecision(BigFloat, 212) do
            for T in (Float64x2, BigFloat), res in (false, true)
                n = 160; rng = Xoshiro(3)
                A = T.((rand(rng, n, n) .- 0.5) .* exp2.(rand(rng, -40:40, n)))
                H._TRSM_RES[] = res; H._MATMUL[] = :ozaki           # the products at this n
                F = copy(A); p, _ = H.lu_ozaki!(F)
                @test H._lu_row_expos(F) !== nothing
                H._MATMUL[] = old[2]
                X1 = Matrix{T}(undef, n, 8)            # one right-hand side at a time (scalar products)
                for c in 1:8; x = T.(1:n .== c); H.lu_solve!(x, F, p); X1[:, c] = x; end
                H._MATMUL[] = :ozaki
                d = Dict{Bool,Float64}()
                for r in (false, true)
                    H._LU_SOLVE_ROWS[] = r
                    X = H.inv_ozaki(A)
                    d[r] = maximum(Float64(maximum(abs, X[:, c] - X1[:, c]) / maximum(abs, X1[:, c])) for c in 1:8)
                end
                H._LU_SOLVE_ROWS[], H._MATMUL[], H._TRSM_RES[] = old
                @test d[true] <= 100 * n * Float64(eps(T))
                @test d[false] >= 1e3 * d[true] || (H.has_ifma() && T === BigFloat && d[false] <= 100 * n * Float64(eps(T)))    # as above
            end
            for T in (Float64x4, BigFloat)              # well-scaled A: D = I, the same bits
                A = T.(rand(Xoshiro(4), 200, 200) .- 0.5); B = T.(rand(Xoshiro(5), 200, 80) .- 0.5)
                F = copy(A); p, _ = H.lu_ozaki!(F)
                @test H._lu_row_expos(F) === nothing
                X = Dict(r => (H._LU_SOLVE_ROWS[] = r; H.lu_solve!(T === BigFloat ? map(y -> y + 0, B) : copy(B), F, p)) for r in (false, true))
                @test isequal(X[false], X[true])
                Z = Dict(r => (H._LU_SOLVE_ROWS[] = r; H.inv_ozaki(A)) for r in (false, true))
                @test isequal(Z[false], Z[true])
            end
        end
    finally
        H._LU_SOLVE_ROWS[], H._MATMUL[], H._TRSM_RES[] = old
    end
end

# Lower solve of lu_solve! (09:58): the row scan runs only when the recursion can use an Ozaki product or the residue form
# (`_trsm_lower_ozaki`, gate `_LU_SOLVE_SCALE_GATE`); otherwise D changes nothing, so the gate keeps the bits. The row
# sizes come from L and U (`_LU_SOLVE_ROWS_L`): with rows and columns of A both graded, U's row maxima also carry the
# column sizes and D⁻¹ L D got entries up to 2^80 (residue form, x4 n = 1000: 3e4× the error); the estimate keeps them small.
@testset "lu_solve! lower solve: gate and row sizes" begin
    H = HighPrecisionLinearAlgebra
    old = (H._LU_SOLVE_SCALE_GATE[], H._MATMUL[], H._LU_SOLVE_ROWS_L[])
    try
        setprecision(BigFloat, 212) do
            n = 160; rng = Xoshiro(11)
            r = rand(rng, -40:40, n); c = rand(rng, -40:40, n)
            for T in (Float64x2, BigFloat)
                A = T.((rand(rng, n, n) .- 0.5) .* exp2.(r) .* exp2.(c'))
                F = copy(A); p, _ = H.lu_ozaki!(F)
                dld(e) = maximum(H._lu_expo(F[i, k]) + e[k] - e[i] for k in 1:n for i in k+1:n)
                H._LU_SOLVE_ROWS_L[] = false; eU = H._lu_row_expos(F)
                H._LU_SOLVE_ROWS_L[] = true; eL = H._lu_row_expos(F)
                @test eU !== nothing && eL !== nothing
                @test dld(eU) >= 16                      # U's row maxima: D⁻¹ L D carries the column sizes (22 here)
                @test dld(eL) <= 8                       # from L and U: near the L of the unscaled A
                # column-graded A only: no row spread, D = I
                Ac = T.((rand(rng, n, n) .- 0.5) .* exp2.(c')); Fc = copy(Ac); H.lu_ozaki!(Fc)
                @test H._lu_row_expos(Fc) === nothing
                for M in (2, 8, 64), mm in (:naive, :ozaki, :auto)
                    H._MATMUL[] = mm
                    B = T.(randn(rng, n, M))
                    g = H._trsm_lower_ozaki(B, F, H._trsm_leaf(T, M))
                    mm === :naive && !H._TRSM_RES[] && @test !g
                    mm === :ozaki && @test g
                    X = Dict(gt => (H._LU_SOLVE_SCALE_GATE[] = gt; H.lu_solve!(T === BigFloat ? map(y -> y + 0, B) : copy(B), F, p)) for gt in (false, true))
                    H._LU_SOLVE_SCALE_GATE[] = old[1]; H._MATMUL[] = old[2]
                    @test isequal(X[false], X[true])
                end
                H._MATMUL[] = :ozaki                     # inv_ozaki: columns close to the one-RHS solves (as above)
                F2 = copy(A); p2, _ = H.lu_ozaki!(F2)
                X = H.inv_ozaki(A); H._MATMUL[] = old[2]
                d = maximum(1:8) do k
                    x = T.(1:n .== k); H.lu_solve!(x, F2, p2)
                    Float64(maximum(abs, X[:, k] - x) / maximum(abs, x))
                end
                @test d <= 100 * n * Float64(eps(T))
            end
        end
    finally
        H._LU_SOLVE_SCALE_GATE[], H._MATMUL[], H._LU_SOLVE_ROWS_L[] = old
    end
end

# Recursive LU of A with one row ×2^60 (07:58): the Ozaki products take one scale per column of A12 (a row of U) and per
# row of A21 (a row of L), so the rows of U far below the huge one lost up to 60 bits (row-wise backward error 5.1e-18
# for Float64x2, M = 500). With the inner dimension balanced (`_LU_BALANCE`) every row of P A − L U is within a small
# factor of n u of its row of A. A with close rows: not balanced, the same bits.
@testset "recursive LU: inner dimension of the products balanced" begin
    H = HighPrecisionLinearAlgebra
    old = (H._MATMUL[], H._LU_BALANCE[])
    try
        H._MATMUL[] = :ozaki                                  # Ozaki products also at n = 200
        setprecision(BigFloat, 212) do
            for T in (Float64x2, Float64x4, BigFloat)
                n = 200; A = T.(rand(n, n) .- 0.5); A[70, :] .*= T(2)^60
                err = Dict{Int,Float64}()
                for b in (0, 3)
                    H._LU_BALANCE[] = b; c0 = H._LU_BALANCED[]
                    F = T === BigFloat ? deepcopy(A) : copy(A); p, info = H.lu_ozaki!(F; method=:recursive)
                    @test info == 0 && (b == 0 ? H._LU_BALANCED[] == c0 : H._LU_BALANCED[] > c0)
                    P = collect(1:n); for j in 1:n; P[j], P[p[j]] = P[p[j]], P[j]; end
                    R = setprecision(BigFloat, 2 * (T === BigFloat ? 212 : H.nbits_of(T))) do
                        Ab = BigFloat.(A); Fb = BigFloat.(F)
                        Ab[P, :] - UnitLowerTriangular(Fb) * UpperTriangular(Fb)
                    end
                    err[b] = maximum(Float64(maximum(abs, R[i, :]) / maximum(abs, BigFloat.(A[P[i], :]))) for i in 1:n)
                end
                @test err[3] <= 4 * n * Float64(eps(T))
                # without it: far above n u; not with IFMA and 212 bits, where the products keep about 50 bits more
                @test err[0] > 100 * err[3] || (H.has_ifma() && T !== Float64x2 && err[0] <= 4 * n * Float64(eps(T)))
                # close rows: no product balanced, the bits without it
                A = T.(rand(n, n) .- 0.5); c0 = H._LU_BALANCED[]
                F = Dict(b => (H._LU_BALANCE[] = b; F = T === BigFloat ? deepcopy(A) : copy(A); H.lu_ozaki!(F; method=:recursive); F) for b in (0, 3))
                @test H._LU_BALANCED[] == c0 && isequal(F[0], F[3])
            end
        end
    finally
        H._MATMUL[], H._LU_BALANCE[] = old
    end
end
