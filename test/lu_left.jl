# Left-looking LU with partial pivoting whose products keep residues, with SME int16 products
# (`lu_ozaki!(A; method=:left)`, src/factor/lu_left_sme.jl): the same pivots as the recursive `lu_ozaki!` and factors
# equal to rounding. Without SME (other CPUs, HPLA_SME=0) only the fallback is checked.

@testset "left-looking residue LU (SME products)" begin
    # well conditioned, with a pivot in every column away from the diagonal: rows of 2I + R (R in (−1, 1)/√M) permuted
    function permdom(U, m, n)
        S = [U(i == j ? 2 : 0) + U(2rand(BigFloat) - 1) / U(isqrt(max(m, n)) + 1) for i in 1:m, j in 1:n]
        S[randperm(m), :]
    end
    perm(ipiv, m) = (p = collect(1:m); for j in eachindex(ipiv); p[j], p[ipiv[j]] = p[ipiv[j]], p[j]; end; p)
    function lufactors(F)
        m, n = size(F); k = min(m, n)
        [i > j ? F[i, j] : i == j ? one(F[1, 1]) : zero(F[1, 1]) for i in 1:m, j in 1:k],
        [i <= j ? F[i, j] : zero(F[1, 1]) for i in 1:k, j in 1:n]
    end
    maxabs(X) = maximum(x -> abs(Float64(x)), X; init=0.0)
    ueps(A) = Float64(eps(eltype(A)))             # BigFloat: at the current precision
    # left and recursive on A: pivots, info, factors and the residual of P A = L U within c·max(m,n)·u·max(|A|, |LU|)
    function check(A; nb=64, sw=0, c=64)
        m, n = size(A); u = ueps(A); k = min(m, n)
        F1 = fresh(A); p1, i1 = lu_ozaki!(F1; method=:recursive)
        F2 = fresh(A)
        if sw == 0
            p2, i2 = lu_ozaki!(F2; method=:left, nb)
        else
            p2 = collect(1:k); i2 = HP._lu_left_sme!(F2, p2; nb, sw)
        end
        @test p1 == p2
        @test i1 == i2
        tol = c * max(m, n) * u * max(maxabs(A), maxabs(F1))
        @test maxabs(F1 - F2) <= tol
        L, R = lufactors(F2)
        @test maxabs(A[perm(p2, m), :] - L * R) <= tol
        F2, p2
    end
    if !has_sme()
        A = permdom(Float64x2, 40, 40)
        # without SME `:left` is `:recursive` (2026-12-12 review 7; it was an ArgumentError, while `qr_ozaki!` took `:blocked`)
        G1 = fresh(A); G2 = fresh(A)
        @test lu_ozaki!(G1; method=:left) == lu_ozaki!(G2; method=:recursive) && G1 == G2
        F1 = fresh(A); F2 = fresh(A)
        @test lu_ozaki!(F1; method=:recursive) == lu_ozaki!(F2)
        @test F1 == F2
    else
        Random.seed!(7)
        for (U, prec) in ((Float64x2, 0), (Float64x3, 0), (Float64x4, 0), (BigFloat, 212), (BigFloat, 512))
            setprecision(BigFloat, prec > 0 ? prec : precision(BigFloat)) do
                for M in (1, 7, 100, 300), nb in (M < 100 ? (8, 64) : M == 100 ? (16, 64) : (16, 100))
                    check(permdom(U, M, M); nb)
                end
                for (m, n) in ((300, 200), (200, 300), (130, 57), (57, 130))
                    check(permdom(U, m, n); nb=32)
                end
                M = 200; A = U.(randn(M, M))                                  # not dominant: larger growth of U
                F, p = check(A; nb=32, c=4096)
                b = A[:, 1] .+ 1; x = lu_solve!(fresh(b), F, p)
                @test fro(A * x - b) <= 1e4 * ueps(A) * fro(b) * M
                # many swaps: row i scaled by 2^i, so the pivots go from the last row up
                check(U.(randn(80, 80)) .* U.(2.0 .^ (1:80)); nb=16)
                # zero pivots: info is the first, as in the recursive LU
                S = permdom(U, 60, 60); S[:, 3] .= 0; F, _ = check(S; nb=16); @test lu_ozaki!(fresh(S); method=:left)[2] == 3
                S = permdom(U, 60, 60); S[:, 21:30] .= 0; check(S; nb=8)
            end
        end
        # entries of U above their column's scale (growth 2^(i−1) in the last columns): exact, as the recursive LU
        for U in (Float64x2, BigFloat), (n, nb) in ((60, 16), (100, 8))
            setprecision(BigFloat, 212) do
                W = [U(i == j ? 1 : i > j ? -1 : 0) for i in 1:n, j in 1:n]; W[:, n-20:n] .= U(1)
                F1 = fresh(W); r1 = lu_ozaki!(F1; method=:recursive)
                F2 = fresh(W); r2 = lu_ozaki!(F2; method=:left, nb)
                @test r1 == r2 && F1 == F2
                W .+= U.(1e-3 .* randn(n, n))
                check(W; nb)
            end
        end
        # both sub-panel widths (8 and 16), and a size whose products lower the threads' QoS
        check(permdom(Float64x2, 150, 150); nb=48, sw=8)
        check(permdom(Float64x4, 150, 150); nb=48, sw=16)
        # panels that are not multiples of 32 or 16: one P′ for two sub-panels of 8 with a unit of one at the end, G_B
        # of the rows after the first 32 as a single group or none, the rest of the next panel's P0 in the row part
        # (8 columns, or none)
        check(permdom(Float64x2, 170, 150); nb=40, sw=8)
        check(permdom(Float64x4, 130, 130); nb=24, sw=8)
        setprecision(BigFloat, 212) do; check(permdom(BigFloat, 150, 170); nb=40, sw=8); end
        A = permdom(Float64x2, 800, 800); F, p = check(A; nb=64)
        F3 = fresh(A); @test lu_ozaki!(F3) == (p, 0) && F3 == F            # :auto takes the left path here
        # rows spread over more than 2^12: :auto takes the recursive path (the rows of L have one fixed scale)
        B = fresh(A); for i in 401:800, j in 1:800; B[i, j] *= Float64x2(2.0^-20); end
        F3 = fresh(B); F4 = fresh(B)
        @test lu_ozaki!(F3) == lu_ozaki!(F4; method=:recursive) && F3 == F4
        @test HighPrecisionLinearAlgebra._lu_rows_close(A) && !HighPrecisionLinearAlgebra._lu_rows_close(B)
        b = A[:, 2] .- 1; x = lu_solve!(fresh(b), F, p)
        @test fro(A * x - b) <= 1e4 * eps(Float64x2) * fro(b)
        @test_throws ArgumentError lu_ozaki!(fresh(A); method=:other)
        # P′ and P″ added on the SME unit into the G_B of their rows (one G; the one SME worker takes a batch in order) and
        # the two sums kept apart (`HPLA_SME_E=1`: two workers): the same exact integer sums, so the same bits
        function with_sme_e(f, v)
            old = get(ENV, "HPLA_SME_E", nothing); ENV["HPLA_SME_E"] = v
            try f() finally old === nothing ? delete!(ENV, "HPLA_SME_E") : (ENV["HPLA_SME_E"] = old) end
        end
        limbs(x::BigFloat) = (precision(x), x)
        limbs(x) = getfield(x, :_limbs)
        function same_bits(B; nb)
            F5 = fresh(B); F6 = fresh(B)
            r5 = with_sme_e(() -> lu_ozaki!(F5; method=:left, nb), "0")
            r6 = with_sme_e(() -> lu_ozaki!(F6; method=:left, nb), "1")
            @test r5 == r6
            @test all(i -> isequal(limbs(F5[i]), limbs(F6[i])), eachindex(F5))
        end
        same_bits(A; nb=64)
        same_bits(permdom(Float64x4, 170, 150); nb=40)
        setprecision(BigFloat, 212) do; same_bits(permdom(BigFloat, 150, 170); nb=40); end
        # the swaps of the old L columns in one sweep at the end (`_LU_DEFER`) and at every panel end: the same bits
        function same_defer(B; nb)
            F = Dict{Bool,Any}()
            for d in (false, true)
                HighPrecisionLinearAlgebra._LU_DEFER[] = d
                X = fresh(B)
                try F[d] = (X, lu_ozaki!(X; method=:left, nb)) finally HighPrecisionLinearAlgebra._LU_DEFER[] = true end
            end
            @test F[false][2] == F[true][2]
            @test all(i -> isequal(limbs(F[false][1][i]), limbs(F[true][1][i])), eachindex(B))
        end
        same_defer(permdom(Float64x2, 200, 200); nb=16)
        same_defer(permdom(Float64x4, 170, 120); nb=24)
        setprecision(BigFloat, 212) do; same_defer(permdom(BigFloat, 110, 170); nb=16); end
        # residues written as whole words (`_SL_RES_WORDS`) or one Int16 at a time, the words with the primes outside
        # (`_SL_RES_PRIME_OUTER`) or inside, and the rows of U
        # inside a panel through buffers (`_LU_FWD_BUF`) or not: the same bits (118 columns: a last sub-panel of 6,
        # written the old way)
        function same_words(B; nb)
            F = Dict{Int,Any}(); H = HighPrecisionLinearAlgebra
            for d in 0:2
                H._SL_RES_WORDS[] = d > 0; H._LU_FWD_BUF[] = d > 0; H._SL_RES_PRIME_OUTER[] = d > 1
                X = fresh(B)
                try F[d] = (X, lu_ozaki!(X; method=:left, nb))
                finally
                    H._SL_RES_WORDS[] = true; H._LU_FWD_BUF[] = true; H._SL_RES_PRIME_OUTER[] = true
                end
            end
            for d in (0, 1)
                @test F[d][2] == F[2][2]
                @test all(i -> isequal(limbs(F[d][1][i]), limbs(F[2][1][i])), eachindex(B))
            end
        end
        same_words(permdom(Float64x2, 200, 200); nb=16)
        same_words(permdom(Float64x4, 170, 118); nb=24)
        setprecision(BigFloat, 212) do; same_words(permdom(BigFloat, 110, 170); nb=16); end
        # the column part reconstructed from one G (P0 + G1 made in GP, `_LU_ONEG_COL`) or from Gc + GP: the same bits
        # (panels of 4 sub-panels or more, so that P′ runs; also with the E unit's worker)
        function same_oneg(B; nb, e="0")
            F = Dict{Bool,Any}(); H = HighPrecisionLinearAlgebra
            for d in (false, true)
                H._LU_ONEG_COL[] = d
                X = fresh(B)
                try F[d] = (X, with_sme_e(() -> lu_ozaki!(X; method=:left, nb), e)) finally H._LU_ONEG_COL[] = true end
            end
            @test F[false][2] == F[true][2]
            @test all(i -> isequal(limbs(F[false][1][i]), limbs(F[true][1][i])), eachindex(B))
        end
        same_oneg(permdom(Float64x2, 260, 240); nb=64)
        same_oneg(permdom(Float64x4, 230, 200); nb=40)
        same_oneg(permdom(Float64x4, 200, 230); nb=32, e="1")
        setprecision(BigFloat, 212) do; same_oneg(permdom(BigFloat, 170, 200); nb=32); end
        # jobs whose last B panel has ≤ 8 used columns computed and stored as half panels (`_LU_SME_HALF`): the same bits
        # (sub-panels of 8: x4 and BigFloat; rectangular and nb not a multiple of 16; also with the E unit's worker)
        function same_half(B; nb, e="0")
            F = Dict{Bool,Any}(); H = HighPrecisionLinearAlgebra
            for d in (false, true)
                H._LU_SME_HALF[] = d
                X = fresh(B)
                try F[d] = (X, with_sme_e(() -> lu_ozaki!(X; method=:left, nb), e)) finally H._LU_SME_HALF[] = true end
            end
            @test F[false][2] == F[true][2]
            @test all(i -> isequal(limbs(F[false][1][i]), limbs(F[true][1][i])), eachindex(B))
        end
        same_half(permdom(Float64x2, 200, 180); nb=48)
        same_half(permdom(Float64x4, 230, 200); nb=40)
        same_half(permdom(Float64x4, 190, 237); nb=24)
        same_half(permdom(Float64x4, 200, 230); nb=32, e="1")
        setprecision(BigFloat, 212) do; same_half(permdom(BigFloat, 170, 200); nb=32); end
    end
end
